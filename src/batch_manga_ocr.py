"""CPT v2의 글자 조각 묶음 판독."""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import cv2
import numpy as np
import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers import AutoTokenizer, VisionEncoderDecoderModel
from transformers.models.vit.image_processing_pil_vit import ViTImageProcessorPil

from src import config
from src.ocr_spaces import preserve_latin_word_spaces

logger = logging.getLogger(__name__)
CPT_MODEL = ("muscgab/manga-ocr-base-CPT", "783a691a35530dd6d09ca6331b5d58ba9e17bc39")


class BatchMangaOcr:
    def __init__(self, model_name=CPT_MODEL[0], device=None, batch_size=64, *, revision=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.num_beams = max(1, int(config.OCR_NUM_BEAMS))
        if model_name == CPT_MODEL[0] and revision is None:
            revision = CPT_MODEL[1]

        self.processor, self.tokenizer, self.model = self._load_pretrained_components(model_name, revision)
        self._rgb_lut = None
        self.model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model.half()
            if (model_name, revision) == CPT_MODEL:
                # 원래 처리기로 채널별 256가지 입력의 정규화 결과를 그대로 구한다.
                ramp = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).convert("RGB")
                values = self.processor(images=[ramp], do_resize=False, return_tensors="np").pixel_values
                self._rgb_lut = values.reshape(3, 256).T.copy().reshape(256, 1, 3)
        logger.info("CPT: device=%s batch_size=%s num_beams=%s", self.device, self.batch_size, self.num_beams)

    @staticmethod
    def _load_pretrained_components(model_name, revision):
        # 학습 때와 같은 PIL 리사이즈를 유지한다.
        for local_only in (True, False):
            kwargs = dict(revision=revision, local_files_only=local_only)
            try:
                processor = ViTImageProcessorPil.from_pretrained(model_name, **kwargs)
                tokenizer = AutoTokenizer.from_pretrained(model_name, do_word_tokenize=False, **kwargs)
                model = VisionEncoderDecoderModel.from_pretrained(model_name, **kwargs)
                return processor, tokenizer, model
            except OSError:
                if not local_only:
                    raise

    def _autocast_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def __call__(self, image_list):
        """PIL 그림 목록 → 판독 목록."""
        return self.ocr_batch(image_list)

    def ocr_batch(self, image_list, max_length=128, *, hints=None):
        results = []
        size = self.batch_size
        overlap = self.device.type == "cuda" and len(image_list) > size
        order = None
        if overlap and hints is not None and len(image_list) >= 2 * size:
            # 첫 판독 길이가 비슷한 조각끼리 읽는다. 크기가 다른 마지막 잔여 묶음은 그대로 둔다.
            end = len(image_list) // size * size
            order = sorted(range(end), key=lambda i: len(hints[i]))
            order.extend(range(end, len(image_list)))
            image_list = [image_list[i] for i in order]
        with ThreadPoolExecutor(max_workers=1) if overlap else nullcontext() as worker:
            pending = None
            for i in range(0, len(image_list), size):
                end = i + size
                inputs = pending.result() if pending else self._prepare(image_list[i:end])
                inputs = inputs.to(self.device)
                # 다음 묶음의 그림만 미리 처리하고 전송과 생성은 호출 스레드에서 한다.
                if worker and end < len(image_list):
                    pending = worker.submit(self._prepare, image_list[end:end + size])
                results.extend(self._generate(inputs, max_length))
        if order is not None:
            restored = [None] * len(order)
            for i, text in zip(order, results, strict=True):
                restored[i] = text
            return restored
        return results

    def _prepare(self, images):
        if self._rgb_lut is not None and all(isinstance(im, Image.Image) and im.mode == "RGB" for im in images):
            # 원래 보간법으로 크기를 맞춘 뒤 채널별 변환 결과를 연속 배열에 채운다.
            width, height = self.processor.size["width"], self.processor.size["height"]
            pixels = np.empty((len(images), 3, height, width), dtype=np.float32)
            for i, image in enumerate(images):
                resized = image.resize((width, height), self.processor.resample)
                pixels[i] = cv2.LUT(np.asarray(resized), self._rgb_lut).transpose(2, 0, 1)
            return BatchFeature({"pixel_values": torch.from_numpy(pixels)})
        return self.processor(images=images, return_tensors="pt")

    def _generate(self, inputs, max_length):
        with torch.inference_mode():
            with self._autocast_context():
                generated_ids = self.model.generate(
                    inputs.pixel_values,
                    max_length=max_length,
                    num_beams=self.num_beams,
                    early_stopping=True,
                )

        texts = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        texts = [preserve_latin_word_spaces(text) for text in texts]
        return texts
