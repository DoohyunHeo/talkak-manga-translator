"""Supernova의 판독을 CPT와 대조하고 닮음 구간에 따라 VL로 다시 읽는다."""

import difflib
import itertools
import logging
import os
import re
import unicodedata
import zlib
from pathlib import Path

import torch

from src import config
from src.batch_manga_ocr import BatchMangaOcr, CPT_MODEL

logger = logging.getLogger(__name__)

HAYAI_MODEL = ("JustANormalTinkerer/hayai-ocr-v2.7-supernova", "90fc61482c33858ee9ea227cd797f6fdff33345c")
HAYAI_VISION = ("google/siglip2-base-patch16-naflex", "b53b807d3a2d5e2b3911292f2d69e5341cdc064c")
VL_MODEL = ("sorryhyun/paddleocr-vl-1.8-manga-ft", "f5dd948d65cc616b2f19ceb039a4b7a0c7bfa049")
VL_SUBFOLDER = "v1.1"

_RUBY = re.compile(r"<rt>.*?</rt>", re.DOTALL)
_SPACE = re.compile(r"\s+")
_DOTS = re.compile(r"[.・･‥…︙︰⋯]+")
_DASH = re.compile(r"[ー―—─‐‑–－━-]+")
_WAVE = re.compile(r"[〜~～]+")


def agreement_key(text):
    """두 판독이 같은지 볼 때 쓰는 모양 — 전각/반각·공백·말줄임표·줄표 모양과 길이 차이는 무시한다."""
    text = _SPACE.sub("", unicodedata.normalize("NFKC", text or ""))
    return _WAVE.sub("〜", _DASH.sub("ー", _DOTS.sub("…", text)))


# 세 판독 가운데 어느 둘도 글자 배열이 이만큼 닮지 않아야 '모두 엇갈림' — 손글씨·작은 인쇄 글자는 판독마다 한두 글자만
# 다르고, 그림 선·낙서는 서로 전혀 다른 글자로 읽힌다
_SPLIT_MAX_SIMILARITY = 0.6


def readings_split(*texts):
    """판독들이 모두 엇갈렸는지 — 어느 둘도 같거나 _SPLIT_MAX_SIMILARITY 이상 닮지 않았다."""
    keys = [agreement_key(text) for text in texts]
    return all(difflib.SequenceMatcher(None, a, b).ratio() < _SPLIT_MAX_SIMILARITY
               for a, b in itertools.combinations(keys, 2))


# 판독기가 끝을 내지 못하고 같은 글자를 길이 한도까지 되풀이한 판독 — 글자 수가 _RUNAWAY_MIN_CHARS 이상이고 압축하면 원래
# 크기의 _RUNAWAY_PACKED배 밑으로 줄어든다 (보통 글은 0.5배를 넘고, 되풀이한 판독은 0.1배에 못 미친다). 그대로 쓰면 번역이
# 빠지거나 엉뚱한 번역이 붙는다
_RUNAWAY_MIN_CHARS = 60
_RUNAWAY_PACKED = 0.25


def is_runaway(text):
    """판독이 같은 글자를 끝없이 되풀이한 것인가."""
    data = (text or "").encode("utf-8")
    return len(text or "") >= _RUNAWAY_MIN_CHARS and len(zlib.compress(data)) < _RUNAWAY_PACKED * len(data)


def _from_pretrained(loader, repo, revision, **kwargs):
    """받아 둔 파일을 먼저 쓰고, 빠진 파일은 같은 판에서 받는다."""
    try:
        return loader(repo, revision=revision, local_files_only=True, **kwargs)
    except OSError:
        return loader(repo, revision=revision, **kwargs)


def _hayai_files():
    """처리기 안쪽의 토크나이저도 같은 판의 로컬 파일을 사용한다."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo, revision = HAYAI_MODEL
    files = ("config.json", "configuration_hayai.py", "modeling_hayai.py", "processing_hayai.py",
             "preprocessor_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
             "model.safetensors")
    for filename in files:
        try:
            path = hf_hub_download(repo, filename, revision=revision, local_files_only=True)
        except LocalEntryNotFoundError:
            path = hf_hub_download(repo, filename, revision=revision)
    return Path(path).parent


class HayaiOcr:
    """Supernova가 그림 크기에 맞춰 패치 수와 묶음을 정한다."""

    def __init__(self, device):
        os.environ["HAYAI_DISABLE_COMPILE"] = "1"
        from transformers import AutoConfig, AutoModel, AutoProcessor, Siglip2VisionConfig

        folder = _hayai_files()
        local = dict(trust_remote_code=True, local_files_only=True)
        config = AutoConfig.from_pretrained(folder, **local)
        # 설정을 생략하면 모델 코드가 고정되지 않은 최신 설정을 다시 요청한다.
        config.vision_config = _from_pretrained(Siglip2VisionConfig.from_pretrained, *HAYAI_VISION)
        self.processor = AutoProcessor.from_pretrained(folder, **local)
        self.model = AutoModel.from_pretrained(folder, config=config, use_safetensors=True, **local).to(device).eval()

    def __call__(self, images):
        if not images:
            return []
        texts = self.model.ocr(images, self.processor, max_patches="auto", batch_size=64,
                               escalate=False, max_new_tokens=128)
        return [_SPACE.sub("", text) for text in texts]


class _GreedyConfidence:
    """탐욕 선택의 최고 로그 확률만 남겨 전체 어휘 점수를 보관하지 않는다."""

    def __init__(self):
        self.chosen = []

    def __call__(self, input_ids, scores):
        self.chosen.append(scores.float().log_softmax(-1).amax(-1))
        return scores

    def means(self, tokens, eos):
        # 첫 종료 기호부터 뒤의 패딩까지 제외한다.
        length = tokens.shape[1]
        if not length:
            return [None] * len(tokens)
        chosen = torch.stack(self.chosen[:length], dim=1)
        valid = tokens.eq(eos).cumsum(dim=1) == 0
        counts = valid.sum(dim=1)
        means = chosen.masked_fill(~valid, 0).sum(dim=1) / counts.clamp_min(1)
        return [v if n else None for v, n in zip(means.tolist(), counts.tolist())]


class VlMangaOcr:
    """PaddleOCR-VL 1.8 만화판으로 넓이순으로 묶어 읽은 뒤 원래 순서를 복원한다."""

    BATCH = 64
    MAX_NEW_TOKENS = 256

    def __init__(self, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = _from_pretrained(AutoModelForImageTextToText.from_pretrained, *VL_MODEL,
                                      subfolder=VL_SUBFOLDER, dtype=dtype, attn_implementation="sdpa")
        self.model.eval()
        if not self._save_memory():
            self.model.to(self.device)
        self.processor = _from_pretrained(AutoProcessor.from_pretrained, *VL_MODEL, subfolder=VL_SUBFOLDER)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        self.size = {"shortest_edge": self.processor.image_processor.size["shortest_edge"],
                     "longest_edge": 1280 * 28 * 28}

    def __call__(self, images):
        return [text for text, _ in self.read(images)]

    def _save_memory(self):
        return self.device.type == "cuda" and config.BATCH_SCALE == 25

    def read(self, images):
        """조각마다 (판독, 선택한 토큰의 평균 로그 확률)."""
        if not images:
            return []
        # 가장 작은 배치에서는 다시 읽을 때만 그래픽 메모리를 쓴다.
        offload = self._save_memory()
        if next(self.model.parameters()).device.type != self.device.type:
            self.model.to(self.device)
        try:
            return self._read_ordered(images)
        finally:
            if offload:
                self.model.cpu()

    @torch.inference_mode()
    def _read_ordered(self, images):
        order = sorted(range(len(images)), key=lambda i: images[i].width * images[i].height)
        readings = [None] * len(images)
        for start in range(0, len(order), self.BATCH):
            indices = order[start:start + self.BATCH]
            batch = [images[i] for i in indices]
            for i, result in zip(indices, self._read_batch(batch), strict=True):
                readings[i] = result
        return readings

    def _read_batch(self, images):
        inputs = self.processor(text=[self.prompt] * len(images), images=images, padding=True,
                                padding_side="left", return_tensors="pt", images_kwargs={"size": self.size})
        inputs = inputs.to(self.device)
        confidence = _GreedyConfidence()
        generated = self.model.generate(**inputs, max_new_tokens=self.MAX_NEW_TOKENS, do_sample=False,
                                        num_beams=1, use_cache=True, logits_processor=[confidence])
        tokens = generated[:, inputs["input_ids"].shape[1]:]
        means = confidence.means(tokens, self.model.generation_config.eos_token_id)
        texts = self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)
        return [(_SPACE.sub("", _RUBY.sub("", text)), mean) for text, mean in zip(texts, means, strict=True)]


class CascadeOcr:
    """원문 판독, 세 판독의 엇갈림 여부, 채택한 재판독의 확신을 함께 돌려준다."""

    def __init__(self, device, batch_size):
        self.hayai = HayaiOcr(device)
        self.manga = BatchMangaOcr(model_name=CPT_MODEL[0], revision=CPT_MODEL[1], device=device, batch_size=batch_size)
        self.vl = VlMangaOcr(device)

    def __call__(self, images):
        return self.read(images)[0]

    def read(self, images):
        images = [image.convert("RGB") for image in images]
        results = list(self.hayai(images))
        checks = self.manga(images)
        split = [False] * len(images)
        confidence = [None] * len(images)
        disputed = []
        if len(results) != len(images):
            raise ValueError("주 판독 결과 수가 그림 수와 다릅니다.")
        for i, (check, primary) in enumerate(zip(checks, results, strict=True)):
            x, s = agreement_key(check), agreement_key(primary)
            if x == s:
                continue
            similarity = difflib.SequenceMatcher(None, x, s).ratio()
            if similarity < 0.4 or 0.8 <= similarity < 1.0:
                disputed.append(i)
        if disputed:
            reread = self.vl.read([images[i] for i in disputed])
            for i, (text, sure) in zip(disputed, reread, strict=True):
                split[i] = readings_split(checks[i], results[i], text)
                if text and not is_runaway(text):
                    results[i], confidence[i] = text, sure
        logger.info("겹쳐 읽기: %d조각 중 %d조각을 한 번 더 읽었습니다.", len(images), len(disputed))
        return results, split, confidence
