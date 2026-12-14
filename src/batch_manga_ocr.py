import logging
from contextlib import nullcontext

import torch
from manga_ocr.ocr import MangaOcr, MangaOcrModel
from tqdm import tqdm
from transformers import AutoTokenizer, ViTImageProcessor
from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor

from src import config

logger = logging.getLogger(__name__)



class _DeviceNGram(NoRepeatNGramLogitsProcessor):
    """Mark only completed n-grams whose prefix matches the current suffix."""

    def __call__(self, input_ids, scores):
        n = self.ngram_size
        if not (input_ids.is_cuda and scores.device == input_ids.device and input_ids.ndim == scores.ndim == 2
                and input_ids.dtype == torch.long and len(input_ids) == len(scores)):
            return super().__call__(input_ids, scores)
        length = input_ids.shape[1]
        if length < n:
            return scores.clone()
        if n == 1:
            return scores.scatter(1, input_ids, -float("inf"))
        history = input_ids.unfold(1, n, 1)
        matches = (history[:, :, :-1] == input_ids[:, None, 1-n:]).all(dim=-1)
        # All updates set the same bit; unseen prefixes map to a discarded column.
        selected = torch.where(matches, history[:, :, -1], scores.shape[1])
        banned = torch.zeros((len(scores), scores.shape[1] + 1), dtype=torch.bool, device=scores.device)
        banned.scatter_(1, selected, True)
        return scores.masked_fill(banned[:, :-1], -float("inf"))


class _BatchReaderModel(MangaOcrModel):
    def _get_logits_processor(self, *args, **kwargs):
        processors = super()._get_logits_processor(*args, **kwargs)
        for index, processor in enumerate(processors):
            if type(processor) is NoRepeatNGramLogitsProcessor:
                processors[index] = _DeviceNGram(processor.ngram_size)
        return processors


class BatchMangaOcr(MangaOcr):
    # manga-ocr 모델로 글자 조각을 묶어 읽는다.
    def __init__(self, model_name="kha-white/manga-ocr-base", device=None, batch_size=64):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.num_beams = max(1, int(config.OCR_NUM_BEAMS))

        self.processor, self.tokenizer, self.model, local_only = self._load_pretrained_components(model_name)
        self.model.to(self.device)

        if self.device.type == "cuda":
            logger.info("BatchMangaOcr: FP16 mixed-precision inference enabled.")
            self.model = self.model.half()

        # generate를 직접 호출하며 torch.compile은 사용하지 않는다.

        logger.info(
            "BatchMangaOcr ready. device=%s batch_size=%s num_beams=%s local_only=%s",
            self.device,
            self.batch_size,
            self.num_beams,
            local_only,
        )

    def _load_pretrained_components(self, model_name):
        # 받아 둔 파일을 먼저 쓰고, 없으면 Hugging Face에서 내려받는다
        last_error = None
        for local_only in (True, False):
            load_kwargs = {"local_files_only": True} if local_only else {}
            try:
                processor = ViTImageProcessor.from_pretrained(model_name, **load_kwargs)
                tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
                model = _BatchReaderModel.from_pretrained(model_name, **load_kwargs)
                if local_only:
                    logger.info("BatchMangaOcr: OCR artifacts loaded from local cache only.")
                return processor, tokenizer, model, local_only
            except Exception as exc:
                last_error = exc
                if local_only:
                    logger.warning(
                        "BatchMangaOcr: local cache load failed, retrying default Hugging Face resolution -> %s",
                        exc,
                    )

        raise last_error

    def _autocast_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def __call__(self, image_list):
        """PIL 그림 목록 → 판독 목록."""
        return self.ocr_batch(image_list)

    def ocr_batch(self, image_list, max_length=128):
        results = []
        for i in tqdm(range(0, len(image_list), self.batch_size), desc="OCR"):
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
            texts = [text.replace(" ", "") for text in texts]
            results.extend(texts)

        return results
