"""Supernova의 판독을 CPT와 대조하고 불일치하거나 짧은 조각을 VL로 다시 읽는다 — 두 판독이 함께 읽은 글자는 지킨다."""

import bisect
import difflib
import itertools
import logging
import os
import re
import threading
import unicodedata
import weakref
import zlib
from contextlib import contextmanager
from pathlib import Path

import torch

from src.batch_manga_ocr import BatchMangaOcr
from src.model_files import CPT_MODEL, HAYAI_MODEL, VL_MODEL, VL_SUBFOLDER
from src.ocr_spaces import preserve_latin_word_spaces
from src.word_readings import KANJI

logger = logging.getLogger(__name__)

HAYAI_VISION = ("google/siglip2-base-patch16-naflex", "b53b807d3a2d5e2b3911292f2d69e5341cdc064c")

_RUBY = re.compile(r"<rt>(.*?)</rt>", re.DOTALL)
_RUBY_TAG = re.compile(r"</?rt>")   # 짝 없이 남은 읽기 꼬리표
_RUBY_BASE = re.compile(f"[{KANJI}A-Za-zＡ-Ｚａ-ｚ]")   # 읽기 글자가 달리는 글자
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
    # 견주는 순서에 따라 값이 달라질 수 있어 두 방향 가운데 높은 쪽을 쓰고, 되풀이한 글자도 닮은 것으로 센다
    return all(a != b and max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(),
                              difflib.SequenceMatcher(None, b, a, autojunk=False).ratio()) < _SPLIT_MAX_SIMILARITY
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


# 두 판독이 이만큼 이어서 같게 읽은 글자만 함께 읽은 글자로 본다 — 한 글자씩 우연히 맞은 것은 세지 않는다
_AGREED_MIN_CHARS = 2
_LETTER = re.compile("[0-9A-Za-z%s%s-%s%s-%s%s-%s]" % tuple(
    chr(code) for code in (0x3005, 0x3041, 0x3096, 0x30A1, 0x30FA, 0x3400, 0x9FFF)))


# 앞의 두 판독은 작게 쓴 모음을 큰 글자로 읽는 일이 잦다 — 작은 모음과 큰 모음은 같은 글자로 보고 다시 읽은 값을 따른다
_SMALL_VOWELS = str.maketrans("ぁぃぅぇぉァィゥェォ", "あいうえおアイウエオ")


_VOICE_MARKS = "\u3099\u309a\uff9e\uff9f"


def _letters(text):
    """부호와 장음을 뺀 글자들의 (시작 포함, 끝 제외, 글자) — 전각과 반각, 작은 모음과 큰 모음은 같게 보고, 따로 떨어진 탁점은 앞
    글자와 한 글자로 본다."""
    text = text or ""
    letters = []
    at = 0
    while at < len(text):
        start = at
        at += 1
        key = unicodedata.normalize("NFKC", text[start])
        if _LETTER.fullmatch(key):
            while at < len(text) and text[at] in _VOICE_MARKS:
                at += 1
            if at > start + 1:
                key = unicodedata.normalize("NFKC", text[start:at])
        key = key.translate(_SMALL_VOWELS)
        if _LETTER.fullmatch(key):
            letters.append((start, at, key))
    return letters


def _occurrences(keys, word, spans=None):
    """word가 서로 겹치지 않게 나온 횟수 — spans를 주면 한 구간 안에 온전히 든 것만 센다."""
    total = 0
    size = len(word)
    for at, stop in ((0, len(keys)),) if spans is None else spans:
        while at + size <= stop:
            if keys[at:at + size] == word:
                total += 1
                at += size
            else:
                at += 1
    return total


def keep_agreed(primary, check, reread):
    """다시 읽은 값에서 두 판독이 함께 읽은 글자를 지킨 판독 — 두 판독이 같거나 함께 읽은 글자를 다시 읽은 값이 건너뛰었으면
    주 판독, 낱자만 다르게 읽었으면 그 글자만 되돌린 값. 두 판독이 서로 닮지 않으면(_SPLIT_MAX_SIMILARITY) 다시 읽은 값 그대로."""
    first, second, third = (agreement_key(text).translate(_SMALL_VOWELS) for text in (primary, check, reread))
    if first == second:
        return reread if third == first or not primary else primary
    mine, last = _letters(primary), _letters(reread)
    a, b, v = (tuple(ch for _, _, ch in part) for part in (mine, _letters(check), last))
    shared = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if not a or not b or shared.ratio() < _SPLIT_MAX_SIMILARITY:
        return reread
    agreed_spans = [(m.a, m.a + m.size) for m in shared.get_matching_blocks() if m.size >= _AGREED_MIN_CHARS]
    agreed = {i for start, end in agreed_spans for i in range(start, end)}
    kept = []
    copied = 0
    for tag, start, end, v_start, v_end in difflib.SequenceMatcher(None, a, v, autojunk=False).get_opcodes():
        fewer = (end - start) - (v_end - v_start)
        if fewer >= _AGREED_MIN_CHARS:
            for both, run in itertools.groupby(range(start, end), key=agreed.__contains__):
                if not both:
                    continue
                word = tuple(a[i] for i in run)
                if len(word) < _AGREED_MIN_CHARS:
                    continue
                present = _occurrences(v, word)
                if not present or present < _occurrences(a, word, agreed_spans):
                    return primary
        elif tag == "replace" and fewer == 0:
            for i, j in zip(range(start, end), range(v_start, v_end)):
                if i in agreed:
                    p_start, p_end, _ = mine[i]
                    r_start, r_end, _ = last[j]
                    kept.extend((reread[copied:r_start], primary[p_start:p_end]))
                    copied = r_end
    return "".join((*kept, reread[copied:])) if kept else reread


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


def _inference_batch_limit(base):
    from src.config import scaled_model_batch

    return scaled_model_batch(base)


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
        model = AutoModel.from_pretrained(folder, config=config, use_safetensors=True, **local)
        if torch.device(device).type == "cuda":
            # 읽기 엔진이 쓰는 정밀도로 미리 바꿔 두면 가중치 사본이 따로 생기지 않는다.
            model.half()
        self.model = model.to(device).eval()

    def __call__(self, images):
        if not images:
            return []
        texts = self.model.ocr(images, self.processor, max_patches="auto", batch_size=_inference_batch_limit(64),
                               escalate=False, max_new_tokens=128)
        return [preserve_latin_word_spaces(text) for text in texts]

    def release_buffers(self):
        """묶음 모양마다 만들어 둔 글자 생성용 메모리를 돌려준다. 다음에 읽을 때 다시 만든다."""
        self.model.reset_inference_cache()
        if torch.cuda.is_available():
            # 읽기 엔진은 만들 때마다 새 스트림을 쓰고, 행렬 곱셈용 작업 공간은 버린 스트림마다 남는다. 하던 계산을 마친 뒤 함께 놓는다.
            torch.cuda.synchronize()
            if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):   # PyTorch 내부 함수라 판이 바뀌면 없을 수 있다
                torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()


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


def _marked_ruby(text, tokens, chosen, decode):
    """판독에 표시된 읽기 글자마다 (바로 앞 글, 읽기, 읽기를 이룬 토큰의 가장 낮은 로그 확률) — 앞 글은 앞선 읽기의 뒤부터다."""
    def length(count):
        return len(decode(tokens[:count], skip_special_tokens=True))

    marks, start, counts = [], 0, range(len(tokens) + 1)
    for match in _RUBY.finditer(text):
        first = bisect.bisect_right(counts, match.start(1), key=length) - 1
        last = bisect.bisect_left(counts, match.end(1), key=length)
        marks.append((text[start:match.start()], match[1], min(chosen[first:last], default=float("-inf"))))
        start = match.end()
    return marks


def _vision_lengths(encoder, args, kwargs):
    """한 포워드의 경계를 CPU에서 한 번 구해 모든 층의 Q·K·V 분할에 함께 쓴다."""
    grid = kwargs.get("grid_thw")
    if ("cu_seqlens" in kwargs or not isinstance(grid, torch.Tensor) or not grid.is_cuda
            or encoder.config._attn_implementation != "sdpa" or encoder.training):
        return
    from transformers.vision_utils import get_vision_cu_seqlens

    # 원래 모듈이 층마다 길이를 목록으로 바꿀 때 CUDA 대기가 생기지 않게 한다.
    kwargs["cu_seqlens"] = get_vision_cu_seqlens(grid.cpu())


def _prepare_vl_metadata(model):
    """검증한 구현에서만 정수 위치와 분할 경계를 미리 구한다. 다른 구현은 그대로 둔다."""
    import inspect
    import transformers

    if transformers.__version__ != "5.26.0":
        return False
    try:
        from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
            PaddleOCRVisionEncoder, PaddleOCRVLForConditionalGeneration,
        )
        from transformers.vision_utils import get_vision_cu_seqlens

        if type(model) is not PaddleOCRVLForConditionalGeneration:
            return False
        encoder = model.model.visual.vision_model.encoder
        if type(encoder) is not PaddleOCRVisionEncoder or encoder.config._attn_implementation != "sdpa":
            return False
        inspect.signature(get_vision_cu_seqlens).bind(None)
        inspect.signature(encoder.forward).bind(inputs_embeds=None, grid_thw=None, cu_seqlens=None)
        if tuple(inspect.signature(model._prepare_position_ids_for_generation).parameters) != (
                "inputs_tensor", "model_kwargs"):
            return False
        if "position_ids" not in inspect.signature(model.forward).parameters:
            return False
        encoder.register_forward_pre_hook(_vision_lengths, with_kwargs=True)
        return True
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


class VlMangaOcr:
    """PaddleOCR-VL 1.8 만화판으로 넓이순으로 묶어 읽은 뒤 원래 순서를 복원한다."""

    BATCH = 64
    # 둘레까지 넓혀 자른 그림은 한 장이 커서 장수만으로 묶으면 그래픽카드 메모리가 모자란다 — 묶음의 (장수 × 가장 큰 그림의 화소) 한도
    WIDE_PIXELS = 3_000_000
    MAX_NEW_TOKENS = 256
    _idle = weakref.WeakSet()
    _idle_lock = threading.Lock()

    def __init__(self, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = _from_pretrained(AutoModelForImageTextToText.from_pretrained, *VL_MODEL,
                                      subfolder=VL_SUBFOLDER, dtype=dtype, attn_implementation="sdpa")
        self.model.eval()
        self._prepare_metadata = self.device.type == "cuda" and _prepare_vl_metadata(self.model)
        self._keep_weights = False
        self._resident = False
        self.host_weights = [(weight, weight.data) for weight in self.model.parameters()]  # 메모리에 둔 원본
        self.processor = _from_pretrained(AutoProcessor.from_pretrained, *VL_MODEL, subfolder=VL_SUBFOLDER)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        self.size = {"shortest_edge": self.processor.image_processor.size["shortest_edge"],
                     "longest_edge": 1280 * 28 * 28}

    def __call__(self, images):
        return [text for text, _, _ in self.read(images)]

    def _offload(self):
        self._resident = False
        for weight, host in self.host_weights:
            weight.data = host
        self.model.cpu()

    def _has_room(self, *, between_books=True):
        # 책 보정과 지우기에 쓸 3GB와 다른 프로그램이 쓸 2GB를 남긴다. 할당기가 잡아 둔 캐시는 여유에 더하지 않는다.
        try:
            free, _ = torch.cuda.mem_get_info(self.device)
            required = sum(host.nbytes for _, host in self.host_weights)
            return free >= (max(5 * 1024**3, required) if between_books else required)
        except RuntimeError:
            return False

    @classmethod
    def release_idle(cls, *, force=True):
        """메모리 정리 요청이나 다음 작업을 시작할 때 쉬고 있는 모델만 내린다."""
        released = False
        with cls._idle_lock:
            for vl in list(cls._idle):
                if force or not vl._has_room():
                    cls._idle.discard(vl)
                    vl._offload()
                    released = True
        return released

    @contextmanager
    def keep_weights(self):
        """여러 묶음이 함께 쓴 가중치는 정상 종료하고 여유가 있을 때만 다음 권까지 둔다."""
        with self._idle_lock:
            self._idle.discard(self)
        self._keep_weights = self.device.type == "cuda"
        keep = False
        try:
            if self._resident and not self._has_room():
                self._offload()
            yield
            keep = self._resident and self._has_room()
        finally:
            self._keep_weights = False
            if keep:
                with self._idle_lock:
                    self._idle.add(self)
            elif self._resident:
                self._offload()

    def read(self, images, max_new_tokens=None, pixels=None):
        """조각마다 (판독, 선택한 토큰의 평균 로그 확률, 작게 달린 읽기 글자 — _marked_ruby). max_new_tokens를 주면 판독의 첫머리
        그만큼만 만들고, pixels를 주면 한 묶음의 (장수 × 가장 큰 그림의 화소)를 그 안으로 줄인다."""
        if not images:
            return []
        if not self._keep_weights:
            with self._idle_lock:
                self._idle.discard(self)
                if self._resident:
                    self._offload()
        try:
            if not self._resident:
                self.model.to(self.device, non_blocking=self.device.type == "cuda")
                if self._keep_weights:
                    # 다음 탐지와 판독에도 충분한 여유가 있을 때만 유지한다.
                    self._resident = self._has_room(between_books=False)
            return self._read_ordered(images, max_new_tokens or self.MAX_NEW_TOKENS, pixels)
        except BaseException:
            self._resident = False
            raise
        finally:
            if not self._resident:
                self._offload()

    @torch.inference_mode()
    def _read_ordered(self, images, max_new_tokens, pixels):
        order = sorted(range(len(images)), key=lambda i: images[i].width * images[i].height)
        readings = [None] * len(images)
        for indices in self._groups(images, order, pixels):
            batch = [images[i] for i in indices]
            for i, result in zip(indices, self._read_batch(batch, max_new_tokens), strict=True):
                readings[i] = result
        return readings

    def _groups(self, images, order, pixels):
        """넓이순 번호를 한 번에 읽을 묶음으로 나눈다. 넓이는 판독기가 그림을 줄이거나 키운 뒤의 값으로 센다."""
        batch_size = _inference_batch_limit(self.BATCH) if order else self.BATCH
        if pixels is None:
            return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        pixels, groups = _inference_batch_limit(pixels), []
        for i in order:
            area = min(max(images[i].width * images[i].height, self.size["shortest_edge"]), self.size["longest_edge"])
            if groups and len(groups[-1]) < batch_size and (len(groups[-1]) + 1) * area <= pixels:
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def _read_batch(self, images, max_new_tokens):
        inputs = self.processor(text=[self.prompt] * len(images), images=images, padding=True,
                                padding_side="left", return_tensors="pt", images_kwargs={"size": self.size})
        if (self._prepare_metadata and "position_ids" not in inputs
                and {"input_ids", "mm_token_type_ids", "image_grid_thw", "attention_mask"} <= inputs.keys()):
            # 원래 생성기가 쓰는 정수 위치 계산만 전송 전에 한다. 조각마다 마스크와 격자를 회수하지 않는다.
            inputs["position_ids"] = self.model._prepare_position_ids_for_generation(inputs["input_ids"], dict(inputs))
            core = self.model.model
            core.rope_deltas = core.rope_deltas.to(self.device)
        inputs = inputs.to(self.device)
        confidence = _GreedyConfidence()
        generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        num_beams=1, use_cache=True, logits_processor=[confidence])
        tokens = generated[:, inputs["input_ids"].shape[1]:]
        means = confidence.means(tokens, self.model.generation_config.eos_token_id)
        texts = self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)
        rubies = [[] for _ in texts]
        ruby_rows = [i for i, text in enumerate(texts) if _RUBY.search(text)]
        if ruby_rows:
            chosen = torch.stack(confidence.chosen[:tokens.shape[1]], dim=1)[ruby_rows].tolist()
            for i, row in zip(ruby_rows, chosen, strict=True):
                rubies[i] = _marked_ruby(texts[i], tokens[i].tolist(), row, self.processor.tokenizer.decode)
        # 후리가나를 지운 자리는 경계로 취급해 라틴 문자 사이 공백으로 남기지 않는다.
        return [(preserve_latin_word_spaces(_RUBY_TAG.sub("", _RUBY.sub("\n", text))), mean, ruby)
                for text, mean, ruby in zip(texts, means, rubies, strict=True)]


class CascadeOcr:
    """원문 판독, 세 판독이 모두 엇갈렸는지, 다시 읽은 값의 확신, 세 판독이 모두 같은지, 작게 달린 읽기 글자를 함께 돌려준다."""

    def __init__(self, device, batch_size):
        self.hayai = HayaiOcr(device)
        self.manga = BatchMangaOcr(model_name=CPT_MODEL[0], revision=CPT_MODEL[1], device=device, batch_size=batch_size)
        self.vl = VlMangaOcr(device)

    def __call__(self, images):
        return self.read(images)[0]

    def sees_no_text(self, views):
        """조각마다 넓이를 달리해 자른 그림들(views)을 다시 읽혀, 하나라도 글자가 없다고 답한 조각인지 돌려준다."""
        # 글자가 있는지만 알면 되므로 판독의 첫머리만 만든다
        answers = iter(self.vl.read([view.convert("RGB") for group in views for view in group], max_new_tokens=4,
                                    pixels=self.vl.WIDE_PIXELS))
        return [any([not (text or "").strip() for text, _, _ in itertools.islice(answers, len(group))]) for group in views]

    def read(self, images, ruby=False):
        """ruby면 두 판독이 같은 조각도 한자나 로마자가 있으면 다시 읽어 작게 달린 읽기만 받는다 — 본문 판독과 확신은 그대로다."""
        from src.page_structure import short_reading

        images = [image.convert("RGB") for image in images]
        results = list(self.hayai(images))
        split = [False] * len(images)
        confidence = [None] * len(images)
        agreed = [False] * len(images)
        rubies = [[] for _ in images]
        disputed = []
        if len(results) != len(images):
            raise ValueError("주 판독 결과 수가 그림 수와 다릅니다.")
        checks = self.manga.ocr_batch(images, hints=results)
        for i, (check, primary) in enumerate(zip(checks, results, strict=True)):
            x, s = agreement_key(check), agreement_key(primary)
            if x != s or short_reading(check) or short_reading(primary):
                disputed.append(i)
        if disputed:
            reread = self.vl.read([images[i] for i in disputed])
            for i, (text, sure, marks) in zip(disputed, reread, strict=True):
                rubies[i] = marks
                split[i] = readings_split(checks[i], results[i], text)
                agreed[i] = agreement_key(checks[i]) == agreement_key(results[i]) == agreement_key(text)
                if text and not is_runaway(_SPACE.sub("", text)):
                    reading = keep_agreed(results[i], checks[i], text)
                    results[i], confidence[i] = preserve_latin_word_spaces(reading), sure
        if ruby:
            seen = set(disputed)
            rest = [i for i, text in enumerate(results) if i not in seen and _RUBY_BASE.search(text)]
            for i, (_, _, marks) in zip(rest, self.vl.read([images[i] for i in rest]), strict=True):
                rubies[i] = marks
        logger.info("겹쳐 읽기: %d조각 중 %d조각을 한 번 더 읽었습니다.", len(images), len(disputed))
        return results, split, confidence, agreed, rubies
