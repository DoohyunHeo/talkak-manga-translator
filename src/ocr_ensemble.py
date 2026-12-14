"""겹쳐 읽기 OCR — 원조 manga-ocr와 Hayai가 같게 읽으면 그대로 쓰고, 다르게 읽은 조각만 VL-For-Manga로 다시 읽는다.

두 판독은 전각·반각, 공백, 말줄임표·줄표·물결표를 정규화한 값으로 비교한다.
같으면 manga-ocr 판독을 유지하고, 다르면 VL-For-Manga 판독으로 바꾼다. 재판독이 비어 있으면 원래 판독을 유지한다.
재판독이 같은 글자를 끝없이 되풀이한 것이면(is_runaway) 되풀이하지 않은 앞선 판독 가운데 긴 쪽을 쓴다.
세 판독이 모두 엇갈린 조각과 다시 읽은 판독의 확신은 따로 알린다 — 글자 속성 추출(extractor)이 탐지 점수와 함께 그림 판정에 쓴다.
Hayai와 VL-For-Manga의 원격 코드 및 처리기는 지정한 모델 이름과 revision으로 불러온다.
"""
import difflib
import itertools
import logging
import re
import unicodedata
import zlib

import torch

from src.batch_manga_ocr import BatchMangaOcr
from src.hayai_steps import HayaiSteps

logger = logging.getLogger(__name__)

MANGA_OCR_MODEL = "kha-white/manga-ocr-base"
HAYAI_MODEL = ("JustANormalTinkerer/hayai-ocr-v2.5-nova", "e34d7755ed11e626c5ba39544af5d66f20ee57cc")
HAYAI_PROCESSOR = ("google/siglip2-base-patch16-naflex", "b53b807d3a2d5e2b3911292f2d69e5341cdc064c")
VL_MODEL = ("jzhang533/PaddleOCR-VL-For-Manga", "1e8aa5f1dd90cc86fe9137c9c0b26ebde613cfe8")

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
    """받아 둔 파일을 먼저 쓰고, 없으면 내려받는다."""
    try:
        return loader(repo, revision=revision, local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001 — 받아 둔 파일이 없으면 아래에서 내려받는다
        pass
    return loader(repo, revision=revision, **kwargs)


class HayaiOcr:
    """Hayai OCR v2.5 — BATCH개씩 묶어 읽고 판독의 공백을 제거한다."""

    BATCH = 16
    MAX_PATCHES = 512

    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModel, PreTrainedTokenizerFast
        self.device = device
        self.model = _from_pretrained(AutoModel.from_pretrained, *HAYAI_MODEL, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        if str(device).startswith("cuda"):
            # CUDA에서는 가중치를 fp16으로 두어 generate의 혼합 정밀도 연산에 맞춘다.
            self.model = self.model.half()
        self._steps = HayaiSteps()
        self.tokenizer = _from_pretrained(PreTrainedTokenizerFast.from_pretrained, *HAYAI_MODEL)
        # Hayai already supplies its own tokenizer. Only the image side of SigLIP2 is used.
        self.processor = _from_pretrained(AutoImageProcessor.from_pretrained, *HAYAI_PROCESSOR)

    def __call__(self, images):
        texts = []
        for start in range(0, len(images), self.BATCH):
            inputs = self.processor(images=images[start:start + self.BATCH], patch_size=16, max_num_patches=self.MAX_PATCHES,
                                    return_tensors="pt").to(self.device)
            with torch.inference_mode():
                texts += self._steps.generate(
                    self.model,
                    pixel_values=inputs["pixel_values"], pixel_attention_mask=inputs["pixel_attention_mask"],
                    spatial_shapes=inputs["spatial_shapes"], tokenizer=self.tokenizer,
                    max_new_tokens=128, repetition_penalty=1.0,
                )
        return [_SPACE.sub("", text) for text in texts]


def _token_confidence(logits, token):
    """한 걸음의 점수(어휘 크기 벡터)에서 고른 토큰의 로그 확률 (텐서 — 다음 걸음이 점수를 덮어써도 남는다)."""
    return torch.log_softmax(logits.reshape(-1).float(), dim=-1)[token]


def _mean_confidence(chosen):
    """고른 토큰들의 로그 확률 평균 (없으면 None)."""
    return float(torch.stack(chosen).mean()) if chosen else None


class VlMangaOcr:
    """PaddleOCR-VL-For-Manga로 글자 조각을 하나씩 읽는다.

    CUDA에서는 그림과 질문을 먼저 계산한 뒤, 후속 토큰의 언어 모델·출력층 계산을 CUDA 그래프로 재생한다.
    토큰마다 가장 높은 점수를 고르고 종료 토큰 또는 생성 길이 상한에서 멈춘다.
    캐시를 쓸 수 없거나 입력이 캐시 길이를 넘거나 그래프 실행이 실패하면 generate로 읽는다.
    """

    MAX_NEW_TOKENS = 256
    CACHE_LEN = 2048  # 질문(그림 포함)과 판독을 합친 최대 길이 — 넘는 큰 조각은 generate로 읽는다

    def __init__(self, device):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.device = device
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = _from_pretrained(AutoModelForCausalLM.from_pretrained, *VL_MODEL, trust_remote_code=True,
                                      torch_dtype=dtype)
        self.model = self.model.to(device).eval()
        self.processor = _from_pretrained(AutoProcessor.from_pretrained, *VL_MODEL, trust_remote_code=True)
        self._eos = self.processor.tokenizer.eos_token_id
        self._graph = None
        self._cache = None
        if str(device).startswith("cuda"):
            from transformers.cache_utils import StaticCache
            self._cache = StaticCache(config=self.model.config, max_cache_len=self.CACHE_LEN)
            self._step_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
            self._step_cache_position = torch.zeros((1,), dtype=torch.long, device=device)
            self._step_position_ids = torch.zeros((3, 1, 1), dtype=torch.long, device=device)

    def __call__(self, images):
        return [text for text, _ in self.read(images)]

    def read(self, images):
        """조각마다 (판독, 확신) — 확신은 고른 토큰들의 로그 확률 평균이고(0에 가까울수록 확신), 토큰을 하나도 내지 않았으면 None."""
        readings = []
        for image in images:
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "OCR:"}]}]
            inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        return_dict=True, return_tensors="pt").to(self.device)
            reading = self._read_with_graph(inputs) if self._cache is not None else None
            if reading is None:
                reading = self._read_with_generate(inputs)
            readings.append((_SPACE.sub("", reading[0]), reading[1]))
        return readings

    def _read_with_generate(self, inputs):
        """generate로 읽은 (판독, 확신)."""
        with torch.inference_mode():
            # 후속 토큰을 생성할 때 앞선 계산의 캐시를 재사용한다.
            out = self.model.generate(**inputs, max_new_tokens=self.MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                                      output_scores=True, return_dict_in_generate=True)
            tokens = out.sequences[0, inputs["input_ids"].shape[1]:]
            chosen = []
            for token, logits in zip(tokens, out.scores):
                if int(token) == self._eos:
                    break
                chosen.append(_token_confidence(logits, int(token)))
        return self.processor.decode(tokens, skip_special_tokens=True), _mean_confidence(chosen)

    def _decode_step(self):
        """이미 읽은 글자 뒤에 한 글자 — 언어 모델과 출력층만 (그림은 첫 계산에서 캐시에 들어가 있다)."""
        out = self.model.model(input_ids=self._step_ids, position_ids=self._step_position_ids,
                               past_key_values=self._cache, cache_position=self._step_cache_position, use_cache=True)
        return self.model.lm_head(out.last_hidden_state[:, -1])

    def _capture(self):
        """한 글자 걸음을 CUDA 그래프로 녹화한다 — 캐시 자리가 잡힌 뒤 한 번만 (녹화 중 쓴 캐시는 곧 덮어쓴다)."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step_logits = self._decode_step()
        self._graph = graph

    def _read_with_graph(self, inputs):
        """generate(do_sample=False)와 같은 욕심 디코딩을 CUDA 그래프로 읽은 (판독, 확신). 쓸 수 없으면 None (generate로 읽는다)."""
        length = inputs["input_ids"].shape[1]
        if length + self.MAX_NEW_TOKENS > self.CACHE_LEN:
            return None
        try:
            with torch.inference_mode():
                self._cache.reset()
                self.model.rope_deltas = None
                out = self.model(**inputs, past_key_values=self._cache, use_cache=True,
                                 cache_position=torch.arange(length, device=self.device))
                deltas = self.model.rope_deltas.view(-1)[:1]  # 그림 뒤 글자 위치 = 캐시 위치 + 이 값
                logits = out.logits[:, -1]
                token = logits.argmax(-1)
                if self._graph is None:
                    self._capture()
                tokens, chosen = [], []
                for step in range(self.MAX_NEW_TOKENS):
                    value = int(token)
                    if value == self._eos:
                        break
                    tokens.append(value)
                    chosen.append(_token_confidence(logits[0], value))
                    if step == self.MAX_NEW_TOKENS - 1:
                        break
                    position = length + step
                    self._step_ids.copy_(token.view(1, 1))
                    self._step_cache_position.fill_(position)
                    self._step_position_ids.copy_((deltas + position).view(1, 1, 1).expand(3, 1, 1))
                    self._graph.replay()
                    logits = self._step_logits
                    token = logits.argmax(-1)
                confidence = _mean_confidence(chosen)
        except Exception as exc:  # noqa: BLE001 — 그래프를 쓸 수 없으면 generate로 계속 읽는다
            logger.warning(f"VL-For-Manga 빠른 읽기를 쓰지 못해 예전 방식으로 읽습니다: {exc}")
            self._cache = self._graph = None
            return None
        return self.processor.decode(tokens, skip_special_tokens=True), confidence


class CascadeOcr:
    """겹쳐 읽기 — BatchMangaOcr와 같은 방식으로 부른다: ocr(PIL 목록) → 판독 목록."""

    def __init__(self, device, batch_size):
        self.manga = BatchMangaOcr(model_name=MANGA_OCR_MODEL, batch_size=batch_size)
        self.hayai = HayaiOcr(device)
        self.vl = VlMangaOcr(device)

    def __call__(self, images):
        return self.read(images)[0]

    def read(self, images):
        """(판독 목록, 세 판독이 모두 엇갈렸는지 목록, 다시 읽은 판독의 확신 목록) — manga-ocr·Hayai가 다르게 읽은 조각을
        VL-For-Manga로 다시 읽어, 세 판독 가운데 어느 둘도 닮지 않았으면 True (readings_split). 확신은 다시 읽은 판독을 쓴
        조각에만 있고(VlMangaOcr.read), 다시 읽지 않았거나 앞선 판독을 쓴 조각은 None이다."""
        images = [image.convert("RGB") for image in images]
        results = list(self.manga(images))
        second = self.hayai(images)
        split = [False] * len(images)
        confidence = [None] * len(images)
        disputed = [i for i, (a, b) in enumerate(zip(results, second)) if agreement_key(a) != agreement_key(b)]
        if disputed:
            for i, (text, sure) in zip(disputed, self.vl.read([images[i] for i in disputed])):
                split[i] = readings_split(results[i], second[i], text)
                if is_runaway(text):  # 끝없이 되풀이한 재판독은 버리고, 되풀이하지 않은 앞선 판독 가운데 긴 쪽을 쓴다
                    kept = [read for read in (results[i], second[i]) if read and not is_runaway(read)]
                    text, sure = (max(kept, key=len), None) if kept else (text, sure)
                if text:
                    results[i], confidence[i] = text, sure
        logger.info(f"겹쳐 읽기: {len(images)}조각 중 서로 다르게 읽은 {len(disputed)}조각을 한 번 더 읽었습니다.")
        return results, split, confidence
