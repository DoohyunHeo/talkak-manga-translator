"""CPT v2의 글자 조각 묶음 판독."""

import logging
import re
from contextlib import nullcontext

import torch
from transformers import AutoTokenizer, VisionEncoderDecoderModel
from transformers.models.vit.image_processing_pil_vit import ViTImageProcessorPil

from src import config

logger = logging.getLogger(__name__)
CPT_MODEL = ("muscgab/manga-ocr-base-CPT", "783a691a35530dd6d09ca6331b5d58ba9e17bc39")
_SPACE = re.compile(r"\s+")


class BatchMangaOcr:
    def __init__(self, model_name=CPT_MODEL[0], device=None, batch_size=64, *, revision=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.num_beams = max(1, int(config.OCR_NUM_BEAMS))
        if model_name == CPT_MODEL[0] and revision is None:
            revision = CPT_MODEL[1]

        self.processor, self.tokenizer, self.model = self._load_pretrained_components(model_name, revision)
        self.model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model.half()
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

    def ocr_batch(self, image_list, max_length=128):
        results = []
        for i in range(0, len(image_list), self.batch_size):
            batch_images = image_list[i:i + self.batch_size]
            inputs = self.processor(images=batch_images, return_tensors="pt").to(self.device)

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
            texts = [_SPACE.sub("", text) for text in texts]
            results.extend(texts)

        return results
