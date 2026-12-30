import copy
import json
import logging
import math
import os
import re
import shutil
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from enum import Enum
from threading import RLock
from types import MappingProxyType
from typing import Dict, List, Optional, Tuple

from src import system_fonts
from src.font_family import BoldFont, bold_partner, chosen_bold, chosen_middle, standard_bold
from src.utils import read_json_to_rewrite, set_aside_broken

logger = logging.getLogger(__name__)

# CUDA를 처음 사용하기 전에 커널 디스크 캐시의 기본 한도를 4GB로 정한다.
# 환경 변수에 이미 정한 값은 유지하며, 아래 DEVICE 판정보다 먼저 설정한다.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
PROMPT_PATH = os.path.join(os.path.dirname(CONFIG_PATH), "prompt.txt")
# 사람이 넣은 사전 (원문 → 표기) — 모든 책의 번역 요청에 그 원문이 나오면 붙는다 (src/glossary.py)
DICTIONARY_PATH = os.path.join(os.path.dirname(CONFIG_PATH), "dictionary.json")

# 화면에 있는 것만 설정이다 — config.json에 저장하고 다시 읽는 값은 웹 화면에서 바꿀 수 있는 이것뿐이다.
# 나머지 필드는 모두 코드 고정값이라 저장하지 않고, 예전 config.json에 남은 값도 읽지 않는다
# (저장해 두면 코드 기본값을 고쳐도 반영되지 않는다). 실험 스크립트는 실행 중에 바꿔 쓰면 된다.
USER_SETTINGS = {
    "AGY_PATH",              # 번역 CLI(agy) 위치 — 자동으로 못 찾을 때만 적는다
    "TRANSLATION_BACKEND",   # 번역에 쓸 CLI: auto / antigravity / claude / codex
    "TRANSLATION_MODELS",    # CLI마다 고른 모델 (빈 값 = CLI 기본)
    "TRANSLATION_EFFORTS",   # CLI마다 고른 생각 깊이 (예전 AGY_EFFORT '번역 품질'을 대신한다)
    "AGY_SESSIONS",          # 번역 동시 진행: 번역 요청을 동시에 몇 묶음까지 보낼지 (1~8)
    "FONT_MAP",              # 원문 글씨 모양별 글꼴
    "PLAIN_STYLES",          # 따로 글꼴을 쓰지 않고 평범한 대사처럼 쓸 글씨체 칸
    "BOLD_FONT_CHOICE",      # 굵은 대사 글꼴 (빈 값 = 평범한 대사 글꼴의 같은 가족 굵은 글꼴)
    "MIDDLE_FONT_CHOICE",    # 중간 굵기 대사 글꼴 (빈 값 = 평범한 대사 글꼴에서 굵기만 키우기)
    "BOLD_FROM_STANDARD",    # 굵은 대사를 평범한 대사 글꼴로 그리고 굵기만 합성으로 키우기
    "BOLD_EMBOLDEN",         # 굵은 대사에 더하는 합성 굵기 (음수 = 자동)
    "FREEFORM_RIM_SCALE",    # 말풍선 밖 글자 테두리 굵기 배율
    "FREEFORM_FIT_MODE",     # 말풍선 밖 글이 자리보다 길 때 먼저 할 일: 글자 줄이기·자리 넓히기
    "FREEFORM_SHRINK_MIN",   # 말풍선 밖 글을 먼저 줄일 때 줄일 수 있는 한도 (원문 크기의 %)
    "FREEFORM_WIDEN_MAX",    # 말풍선 밖 글 자리를 넓힐 수 있는 한도 (원래 상자 폭의 배)
    "DIALOGUE_WIDTH",        # 평범한·굵은 대사의 장평(글자 가로 폭 %)
    "ENABLE_VERTICAL_TEXT",  # 좁고 긴 말풍선은 세로로 쓰기
    "BATCH_SCALE",           # 배치 크기 (기본 크기의 %, 낮출수록 그래픽카드 메모리를 덜 쓴다)
    "NARRATION_AS_STANDARD", # 나레이션체(명조)도 평문체로 쓰기
    "ENABLE_FIT_TRANSLATION",  # 좁은 말풍선은 짧은 번역을 한 번 더 받기
    "POLISH_TRANSLATION",    # 번역한 티가 나는 대사를 한 번 더 다듬기
    "TRANSLATE_SFX",         # 효과음·의태어도 번역하기
    "SLANT_EXCLAMATIONS",    # 외침(느낌표 대사)은 기울여 쓰기
    "PAIR_SIZE_MODE",        # 맞닿은 말풍선의 글자 크기 맞추기 방식: 작은 쪽·큰 쪽·보정 안 함
    "ARTWORK_FILTER",        # 그림을 글자로 잡은 상자 거르기 세기
    "TRANSLATION_GUIDE",     # 번역 지침(문체·말투·표기) — 빈 값이면 기본 지침(prompt.txt)
}
# INPUT_DIR·OUTPUT_DIR은 설정이 아니다 — 웹 화면은 책장(library.json)에서 책마다 폴더를 기억하고
# 실행할 때 프로세스 안에서만 바꾼다. 스크립트도 실행 중에 바꿔 쓴다.
AGY_SESSIONS_RANGE = (1, 8)
# 따로 글꼴을 쓰지 않게 끌 수 있는 글씨체 칸 (PLAIN_STYLES에 넣을 수 있는 값) — 해설 칸은 NARRATION_AS_STANDARD로 끈다
PLAIN_STYLE_CHOICES = ("handwriting", "pop", "angry", "scared", "round", "brush")
# 굵은 대사 합성 굵기의 최대 배율 (1 = 글꼴 그리기 엔진의 기본 합성 굵게)
BOLD_EMBOLDEN_MAX = 2.0
# 말풍선 밖 글자 테두리 굵기 배율의 최대값 (1 = 자동으로 정한 두께 그대로)
FREEFORM_RIM_SCALE_MAX = 2.0
# 말풍선 밖 가로 글이 원래 자리에 원문 크기로 안 들어갈 때 먼저 할 일 — shrink: 글자를 FREEFORM_SHRINK_MIN%까지 줄여 보고
# 더 작아져야 하면 자리를 넓힌다, widen: 원문 크기로 들어갈 때까지 자리를 먼저 넓힌다. 자리는 원래 상자 폭의
# FREEFORM_WIDEN_MAX배까지, 칸 테두리 안에서만 넓히고, 넓혀도 안 들어가면 글자를 더 줄인다 (text_layout.FreeformFit)
FREEFORM_FIT_MODES = ("shrink", "widen")
# 맞닿은 말풍선의 글자 크기 맞추기 방식 — small: 작은 쪽에 맞춤(기본), large: 큰 쪽에 맞춤, none: 보정 안 함
PAIR_SIZE_MODES = ("small", "large", "none")
FREEFORM_SHRINK_RANGE = (50, 100)
FREEFORM_WIDEN_RANGE = (1.0, 3.0)
# 평범한·굵은 대사 장평(%)으로 고를 수 있는 범위
DIALOGUE_WIDTH_RANGE = (70, 100)
# 그림을 글자로 잡은 상자 거르기 세기 → 탐지 점수 문턱. 점수가 문턱보다 낮고 세 판독이 모두 엇갈린 상자를 그림으로 본다
ARTWORK_FILTER_LEVELS = {"off": 0.0, "weak": 0.2, "normal": 0.35, "strong": 0.5}
# 같은 설정이 고르는 또 하나의 문턱 — 말풍선 밖의 한두 글자 조각은 판독이 엇갈리지 않아도 탐지 점수가 이보다 낮으면 그림으로 본다
STRAY_FRAGMENT_LEVELS = {"off": 0.0, "weak": 0.1, "normal": 0.15, "strong": 0.2}
# 같은 설정이 고르는 셋째 문턱 — 다시 읽은 조각은 채택한 판독의 확신(낱자 로그 확률의 평균)이 이보다 낮으면
# 미덥지 않은 판독으로 표시한다: (어느 조각에나 쓰는 문턱, 세 판독이 모두 엇갈리고 탐지 점수도 높지 않은 조각에 쓰는 문턱).
# 표시한 조각 가운데 말풍선 밖의 짧은 가나 조각을 글로 치지 않는다 (extractor · page_structure)
UNSURE_READING_LEVELS = {"off": (float("-inf"), float("-inf")), "weak": (-0.8, -0.8), "normal": (-0.7, -0.4),
                         "strong": (-0.4, -0.3)}
# 같은 설정이 고르는 넷째 문턱 — 부호를 빼면 가나 한 글자뿐인 판독은 (탐지 점수, 다시 읽은 확신)이 둘 다 이보다 낮으면 그림으로
# 본다. 같은 점수대에 한 글자 대사도 있어 확신을 함께 보고, 세기를 올려도 더 넓히지 않는다 (extractor). 셋째 값은 부호 없이
# 홀로 남은 한 글자가 쪽의 대사보다 작기까지 할 때 쓰는 확신 문턱이다 (text_filters.faint_mark)
LONE_KANA_LEVELS = {"off": (0.0, float("-inf"), float("-inf")), "weak": (0.2, -0.5, -0.3),
                    "normal": (0.3, -0.3, -0.1), "strong": (0.3, -0.3, -0.1)}
# 쪽의 대사보다 훨씬 크게 그린 가나 한두 글자는 탐지 점수가 이보다 낮으면 번역하지 않고 원문을 둔다 (text_filters.torn_lettering)
TORN_LETTERING_LEVELS = {"off": 0.0, "weak": 0.2, "normal": 0.3, "strong": 0.35}
# 화면에서 고친 번역 지침의 최대 글자 수
TRANSLATION_GUIDE_MAX = 30000
# 번역 CLI — auto면 설치된 것 중 이 순서로 고른다 (src/translation_cli.resolve_backend)
TRANSLATION_BACKENDS = ("antigravity", "claude", "codex")
TRANSLATION_BACKEND_CHOICES = ("auto",) + TRANSLATION_BACKENDS
# CLI마다 받는 생각 깊이 — agy는 기본 모델이 받는 값(--help에는 max도 있지만 기본 모델은 거절한다), claude는 --help에
# 적힌 값, Codex는 모델 목록(codex debug models)의 모델별 값을 합친 것.
# 모델마다 받는 값이 다를 수 있어 화면은 translation_cli.backend_options로 고르게 한다
TRANSLATION_EFFORT_LEVELS = {
    "antigravity": ("low", "medium", "high", "xhigh"),
    "claude": ("low", "medium", "high", "xhigh", "max"),
    "codex": ("low", "medium", "high", "xhigh", "max", "ultra"),
}
# 번역 생각 깊이의 기본값. 화면에서 CLI·모델이 지원하는 다른 값으로 바꿀 수 있다.
DEFAULT_TRANSLATION_EFFORT = "medium"
# CLI에 넘기는 모델 이름 모양 (gemini-3.8-flash-high, opus, sonnet[1m], gpt-5.5 …)
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/\[\]-]{0,99}$")


def valid_model_name(name: str) -> bool:
    """CLI에 넘길 수 있는 모델 이름 모양인지 (빈 값 = CLI 기본은 따로 본다)."""
    return bool(_MODEL_NAME.match(str(name or "")))

# 기본 배치 크기 — 그래픽카드 메모리 16GB(RTX 5070 Ti)에 맞춘 값. 설정의 배치 크기(BATCH_SCALE %)만큼 줄여 쓴다
_BATCH_SIZES = {
    "OCR_BATCH_SIZE": 16,
    "FONT_MODEL_BATCH_SIZE": 16,
    "INPAINT_BATCH_SIZE": 8,
    "PASS2_MICROBATCH_SIZE": 4,
}
# 고를 수 있는 배치 크기 (기본 크기의 %)
BATCH_SCALES = (100, 75, 50, 25)


_CONFIG_LOCK = RLock()


class _DeviceDefault(Enum):
    DEFERRED = 1


def _default_device():
    """실제 장치 기본값이 필요할 때만 Torch로 확인한다."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class _DeviceField:
    """설정 싱글톤의 장치 기본값만 지연한다. 명시 장치와 일반 필드는 그대로 둔다."""

    def __get__(self, instance, owner=None):
        if instance is None:
            raise AttributeError("type object 'PipelineConfig' has no attribute 'DEVICE'")
        values = vars(instance)
        if "DEVICE" not in values:
            raise AttributeError("'PipelineConfig' object has no attribute 'DEVICE'")
        current = values["DEVICE"]
        if current is _DeviceDefault.DEFERRED:
            with _CONFIG_LOCK:
                if "DEVICE" not in values:
                    raise AttributeError("'PipelineConfig' object has no attribute 'DEVICE'")
                current = values["DEVICE"]
                if current is _DeviceDefault.DEFERRED:
                    current = _default_device()
                    values["DEVICE"] = current
        return current

    def __set__(self, instance, value):
        with _CONFIG_LOCK:
            vars(instance)["DEVICE"] = value

    def __delete__(self, instance):
        with _CONFIG_LOCK:
            try:
                del vars(instance)["DEVICE"]
            except KeyError:
                raise AttributeError("'PipelineConfig' object has no attribute 'DEVICE'") from None


@dataclass
class PipelineConfig:
    """파이프라인 전체 설정을 관리하는 데이터 클래스"""

    # ── 번역 (Antigravity CLI · Claude Code · Codex CLI) ──
    # agy 실행 파일 경로 — 비우면 PATH와 기본 설치 위치(%LOCALAPPDATA%\agy\bin)에서 찾는다.
    # Claude Code·Codex는 PATH와 기본 설치 위치(홈 폴더의 .local\bin, %APPDATA%\npm)에서 찾는다
    AGY_PATH: str = ""
    # 번역에 쓸 CLI — auto면 설치된 것 중 agy → Claude Code → Codex 순 (TRANSLATION_BACKENDS)
    TRANSLATION_BACKEND: str = "auto"
    # CLI마다 고른 모델 — 빈 값이면 CLI 기본 모델. CLI를 바꿔도 각자 고른 값이 남는다
    TRANSLATION_MODELS: Dict[str, str] = field(default_factory=lambda: {b: "" for b in TRANSLATION_BACKENDS})
    # CLI마다 고른 생각 깊이 (TRANSLATION_EFFORT_LEVELS 가운데, 기본 medium). 짧은 번역·확인 같은 곁가지 요청은
    # 이 값과 상관없이 low다 (translator.SIDE_EFFORT)
    TRANSLATION_EFFORTS: Dict[str, str] = field(
        default_factory=lambda: {b: DEFAULT_TRANSLATION_EFFORT for b in TRANSLATION_BACKENDS})
    # 번역 요청을 동시에 몇 개까지 돌릴지 — 쪽을 읽는 동안 뒤에서 번역하고, 번역이 밀리면 함께 돌린다.
    # 요청마다 새 대화를 열고 지침·해당 묶음·사전을 전달한다.
    AGY_SESSIONS: int = 4
    # 식자를 한 번 맞춰 보고 좁은 말풍선(원문보다 한참 작아지거나 어절이 끊기는 곳)만 번역기에 짧은 번역을 한 번 더
    # 받는다 (src/fit_translation.py). 기본은 끔이며, 처리 이력에 없는 후보만 요청한다.
    ENABLE_FIT_TRANSLATION: bool = False
    # 묶음의 번역을 받은 바로 뒤 그 묶음을 번역기에 한 번 더 읽혀 번역한 티가 나는 대사만 고친다 (translator.polish_items).
    # 기본은 끔 — 묶음마다 요청이 하나 더 든다
    POLISH_TRANSLATION: bool = False
    # 효과음·의태어도 번역한다 — 번역 지침에 효과음 번역 지침(translator.SFX_INSTRUCTION)을 덧붙이고, 말풍선 밖 가타카나
    # 효과음 거르기(text_filters.exclusion_reason)도 하지 않는다. 기본은 끔 — 글자 찾기 모델은 손글씨 크기를 넘는 큰
    # 효과음을 찾지 않아, 번역되는 효과음과 원문으로 남는 효과음이 섞인다
    TRANSLATE_SFX: bool = False
    # 번역 요청 한 번을 기다리는 최대 시간 (초) — 생각을 오래 하는 모델은 한 번에 몇 분씩 걸리기도 한다
    AGY_TIMEOUT_SEC: int = 1800
    # 번역 지침(문체·말투·표기) — 화면에서 고친 지침, 빈 값이면 기본 지침(저장소의 prompt.txt)을 쓴다.
    # 빠짐없이 번역·번역하지 않을 글자·사전 표기·답 형식 같은 고정 규칙은 translator가 따로 붙인다
    TRANSLATION_GUIDE: str = ""
    DEFAULT_TRANSLATION_GUIDE: str = ""  # prompt.txt — _load_config가 읽고 저장하지 않는다

    # ── 디렉토리 ──
    INPUT_DIR: str = "data/inputs/"
    OUTPUT_DIR: str = "data/outputs"
    # ── 모델 경로 ──
    MODEL_PATH: str = "data/models/MangaTextDetector-RFDETR.pt"
    # 원문 글씨를 생김새로 나누는 모양 6분류 모델 — 식자 직전에 책 단위로 글씨체를 정한다 (src/font_relative.py)
    FONT_STYLE6_MODEL_PATH: str = "data/models/font_style8_analyzer_v3.pth"
    # 원문 글자 칸 크기·획 굵기 모델 — 1단계 측정과 책 단위 굵기 판정에 필요하며, 없거나 읽지 못하면 오류로 중단한다.
    FONT_SIZE_MODEL_PATH: str = "data/models/font_size_weight.pth"
    # 말풍선 대사의 획 굵기를 글자 내용에 흔들리지 않게 재는 모델 — 책 단위 굵기 판정에 필요하며, 없거나 읽지 못하면 오류로 중단한다.
    FONT_WEIGHT_MODEL_PATH: str = "data/models/font_weight.pth"
    # 말풍선 안팎 원문 글자 모양을 화소 단위로 가르는 마스크 모델 (src/text_mask.py)
    TEXT_MASK_MODEL_PATH: str = "data/models/comic_text_mask_manga_v2.pt"

    # ── 디바이스 (런타임, JSON 제외) ──
    DEVICE: str = field(default_factory=_default_device)

    # ── 탐지 설정 ──
    # 점수가 이보다 낮은 상자는 버린다 — 말풍선 밖 손글씨 목소리는 점수가 낮게 나오는 일이 많아 낮게 둔다
    DETECTION_CONF_THRESHOLD: float = 0.10
    TEXT_MERGE_OVERLAP_THRESHOLD: float = 0.2
    # 그림 선·낙서를 글자로 잡은 상자 거르기 세기 (ARTWORK_FILTER_LEVELS의 키, src/extractor.py)
    ARTWORK_FILTER: str = "normal"

    # ── 배치 크기 ──
    # 배치 크기 — _BATCH_SIZES의 몇 %로 쓸지 (BATCH_SCALES 가운데 하나, 낮출수록 그래픽카드 메모리를 덜 쓰고 조금 느려짐)
    BATCH_SCALE: int = 100
    # 쪽을 이만큼씩 읽고, 읽은 묶음은 번역에 넘긴 뒤 바로 다음 묶음을 읽는다 (번역은 뒤에서 돈다).
    # 작을수록 첫 번역이 일찍 시작하고, 다 읽은 뒤 번역만 기다리는 시간이 짧다
    TRANSLATION_BATCH_SIZE: int = 12
    OCR_BATCH_SIZE: int = 16
    OCR_NUM_BEAMS: int = 2
    FONT_MODEL_BATCH_SIZE: int = 16
    INPAINT_BATCH_SIZE: int = 8
    PASS1_IMAGE_LOAD_WORKERS: int = 4
    PASS2_MICROBATCH_SIZE: int = 4
    PASS2_IMAGE_LOAD_WORKERS: int = 4

    # ── 말풍선 레이아웃 ──
    BUBBLE_EDGE_SAFE_MARGIN: int = 10
    # 말풍선 가로·세로 크기에 이 비율을 곱한 여백을 각 변에서 뺀다.
    BUBBLE_PADDING_RATIO: float = 0.10

    # ── 후리가나 컬럼 제거 (세로 일본어 전용) ──
    # 메인 한자 옆 좁은 후리가나(읽기용 작은 글자) 컬럼을 글자 폭 측정 크롭에서만 잘라낸다
    # (src/font_analysis.strip_furigana_column). 글자 읽기와 크기·굵기 모델은 원래 크롭을 쓴다.
    VERTICAL_FURIGANA_MIN_GAP_RATIO: float = 0.08

    # ── 인페인팅 ──
    # 만화/애니메이션 특화 LaMa — 읽지 못하면 범용 big-lama로 지운다 (model_loader.load_inpainting_model)
    INPAINT_MANGA_MODEL_PATH: str = "data/models/anime_lama/lama_large_512px.ckpt"
    # 지우기 모델에 보여 줄 주변 범위와 말풍선 안팎 마스크의 확장 폭.
    INPAINT_CONTEXT_PADDING: int = 20
    # 말풍선 밖 글자 지울 영역 확장 (px)
    INPAINT_MASK_PADDING: int = 2
    # 말풍선 안 글자 지울 영역 확장 (px) — 말풍선 테두리는 침범하지 않도록 자동 보호된다.
    # 확장 범위는 지우기 단계에서 말풍선 테두리 안쪽으로 제한한다.
    INPAINT_BUBBLE_MASK_PADDING: int = 3

    # ── 텍스트 렌더링 ──
    ENABLE_VERTICAL_TEXT: bool = True
    # 원문이 명조(나레이션체)여도 평문체 글꼴로 쓴다 (굵기 판정도 평문체와 같이 한다)
    NARRATION_AS_STANDARD: bool = False
    # 원문이 이 글씨체여도 따로 글꼴을 쓰지 않는 칸(PLAIN_STYLE_CHOICES 가운데) — 평범한 대사처럼 굵기 판정으로 글꼴을 정한다
    PLAIN_STYLES: List[str] = field(default_factory=list)
    # 굵게 쓰는 글씨체(중간 굵기 대사·굵은 대사·굵은 꾸밈 글꼴)의 뾰족한 말풍선 느낌표 대사를 가로쓰기일 때 기울여 쓴다
    # (bubble_jobs._slanted_bubbles). 기본은 끔.
    SLANT_EXCLAMATIONS: bool = False
    # 맞닿은 말풍선의 글자 크기 맞추기 방식 (PAIR_SIZE_MODES: "small"=작은 쪽에 맞춤(기본), "large"=큰 쪽에 맞춤,
    # "none"=보정 안 함) — page_drawer.py · drawn_cap.cap_bubbles.
    PAIR_SIZE_MODE: str = "small"
    MIN_ROTATION_ANGLE: int = 2

    # ── 원문 크기 따라가기 ──
    # 글씨 크기는 크기·굵기 모델(src/size_model.py)이 잰다.
    # 번역문 크기는 원문 크기의 FLOOR_RATIO~CEILING_RATIO배 안에서 맞춘다 (상한은 넘지 않고, 하한 아래는 벌점 —
    # src/text_fitting.py)
    MODEL_FONT_SIZE_FLOOR_RATIO: float = 0.8
    MODEL_FONT_SIZE_CEILING_RATIO: float = 1.2
    MIN_READABLE_TEXT_SIZE: int = 16

    # ── 말풍선 밖 텍스트 ──
    FREEFORM_PADDING_RATIO: float = 0.05
    # 가로쓰기 프리텍스트가 탐지 박스보다 이 비율만큼 더 넓게/높게 퍼지는 것을 허용
    # (탐지 박스가 빠듯해 한국어 번역문이 들어가며 글씨가 너무 작아지는 것 방지)
    FREEFORM_BOX_OVERFLOW_RATIO: float = 0.2
    # 원래 자리에 안 들어갈 때 먼저 할 일·줄이는 한도(%)·넓히는 한도(배) — 기본은 원문 크기의 80%까지 줄여 보고,
    # 더 작아져야 하면 자리를 1.5배까지 넓힌다 (FREEFORM_FIT_MODES)
    FREEFORM_FIT_MODE: str = "shrink"
    FREEFORM_SHRINK_MIN: int = 80
    FREEFORM_WIDEN_MAX: float = 1.5
    FREEFORM_FONT_COLOR: Tuple[int, int, int] = (0, 0, 0)
    FREEFORM_STROKE_COLOR: Tuple[int, int, int] = (255, 255, 255)
    FREEFORM_STROKE_WIDTH: int = 2

    # ── 폰트 ──
    FONT_DIR: str = "data/fonts"
    FONT_MAP: Dict[str, str] = field(default_factory=lambda: {
        "pop": "data/fonts/SDSamliphopangcheTTFOutline.ttf",
        "angry": "data/fonts/a몬스터.ttf",  # 각진 글씨
        "handwriting": "data/fonts/NanumPen.ttf",
        "narration": "data/fonts/GowunBatang-Regular.ttf",  # 말풍선 밖 평문·가는명조 원문 (src/font_relative.py)
        "scared": "data/fonts/흔적체.ttf",  # 호러 글씨
        "round": "data/fonts/Cafe24Ssurround-v2.0.ttf",  # 둥근 글씨
        "brush": "data/fonts/JejuHallasan.ttf",  # 붓글씨
        "shouting": "data/fonts/Pretendard-ExtraBold.otf",  # 저장하지 않는다 — normalize_settings가 정한다
        "semibold": "data/fonts/Pretendard-SemiBold.otf",  # 저장하지 않는다 — normalize_settings가 정한다
        "standard": "data/fonts/Pretendard-SemiBold.otf"
    })
    # 굵은 대사 글꼴: 화면에서 고른 글꼴 파일 경로, 빈 값이면 평범한 대사 글꼴의 같은 가족 굵은 글꼴. 실제로 그릴 글꼴
    # (FONT_MAP["shouting"]·BOLD_FONT)은 설정을 읽거나 바꿀 때마다 normalize_settings가 다시 정하고(src/font_family.py)
    # 저장하지 않는다. 자동인데 같은 가족 굵은 파일이 없으면 평범한 대사 글꼴 그대로 두고 합성 굵게로 그린다 (synthetic=True)
    BOLD_FONT_CHOICE: str = ""
    BOLD_FONT: Optional[BoldFont] = None
    # 중간 굵기 대사 글꼴: 화면에서 고른 글꼴 파일 경로, 빈 값이면 따로 글꼴을 쓰지 않고 평범한 대사 글꼴에 합성 굵게를
    # 더해 그린다 (font_strokes.middle_embolden_amount). 실제로 그릴 글꼴(FONT_MAP["semibold"]·MIDDLE_FONT)은 굵은 대사
    # 글꼴과 함께 다시 정하고 저장하지 않는다
    MIDDLE_FONT_CHOICE: str = ""
    MIDDLE_FONT: Optional[BoldFont] = None
    # 글꼴 파일이 없어 다른 글꼴로 대신하는 칸 → 없는 파일의 경로. 다른 글꼴을 고르기 전에는 config.json에 고른 값을
    # 그대로 저장하고, 파일이 돌아오면 다시 그 글꼴을 쓴다
    LOST_FONTS = MappingProxyType({})
    # 설정 파일이 깨져 있어 기본 설정으로 시작했는지 (저장하지 않는다)
    STARTED_FROM_BROKEN_FILE: bool = False
    # 굵은 대사를 평범한 대사 글꼴 파일로 그리고 굵기만 합성 굵게(BOLD_EMBOLDEN, 자동이면 1)로 키운다 — 켜면
    # BOLD_FONT_CHOICE는 쓰지 않고, 평범한 대사 글꼴을 바꾸면 함께 따라간다
    BOLD_FROM_STANDARD: bool = False
    # 굵은 대사에 더하는 합성 굵기 배율 — 0이면 글꼴 파일 그대로, 1이면 기본 합성 굵게, BOLD_EMBOLDEN_MAX까지.
    # 음수면 자동: 굵은 대사 글꼴이 평범한 대사 글꼴보다 충분히 굵으면 0, 아니면 1 (font_strokes.bold_embolden_amount)
    BOLD_EMBOLDEN: float = -1.0
    # 말풍선 밖 글자 테두리 굵기 배율 — 원문 테두리·큰 제목·복잡한 바탕에 맞춰 정한 두께에 곱한다 (0이면 테두리 없음)
    FREEFORM_RIM_SCALE: float = 1.0
    # 평범한·굵은 대사의 장평(글자 가로 폭 %, 100 = 글꼴 그대로). 좁은 말풍선·작은 글자에도 그대로 쓰고,
    # 글이 많은 세로로 긴 말풍선만 90%를 넘지 않게 한다 (text_layout.resolve_bubble_style)
    DIALOGUE_WIDTH: int = 90

    # ── 폰트 설정 ──
    MIN_FONT_SIZE: int = 5
    # 원문이 100px 넘는 붓글씨·큰 제목도 따라가게 넉넉히 둔다.
    # 크기의 실제 상한은 원문 크기 × MODEL_FONT_SIZE_CEILING_RATIO와 상자 크기다
    MAX_FONT_SIZE: int = 160
    # 글자가 상자 넓이를 채울 최소 비율 — 목표 채움의 하한이고, 이보다 덜 채운 후보는 맞춤 점수를 깎는다
    FONT_AREA_FILL_RATIO: float = 0.15


    @property
    def DEFAULT_FONT_PATH(self) -> str:
        return self.FONT_MAP.get("standard", "")

    def __post_init__(self):
        if self.MIN_FONT_SIZE >= self.MAX_FONT_SIZE:
            raise ValueError(f"MIN_FONT_SIZE({self.MIN_FONT_SIZE}) must be < MAX_FONT_SIZE({self.MAX_FONT_SIZE})")
        self.normalize_settings()

    def normalize_settings(self):
        """사용자 설정에서 정해지는 값을 다시 맞춘다 — 번역 CLI 값 정리, 숫자 설정의 범위, 배치 크기,
        굵은 대사 글꼴, 번역 지침 글. 설정을 읽거나 바꿀 때마다 부른다."""
        self._normalize_translation()
        guide = self.TRANSLATION_GUIDE if isinstance(self.TRANSLATION_GUIDE, str) else ""
        self.TRANSLATION_GUIDE = guide.replace("\r\n", "\n").strip()[:TRANSLATION_GUIDE_MAX]
        embolden = _number(self.BOLD_EMBOLDEN, float, PipelineConfig.BOLD_EMBOLDEN)
        self.BOLD_EMBOLDEN = -1.0 if embolden < 0 else round(min(embolden, BOLD_EMBOLDEN_MAX), 2)
        rim = _number(self.FREEFORM_RIM_SCALE, float, PipelineConfig.FREEFORM_RIM_SCALE)
        self.FREEFORM_RIM_SCALE = round(min(max(rim, 0.0), FREEFORM_RIM_SCALE_MAX), 2)
        if self.FREEFORM_FIT_MODE not in FREEFORM_FIT_MODES:
            self.FREEFORM_FIT_MODE = PipelineConfig.FREEFORM_FIT_MODE
        if self.PAIR_SIZE_MODE not in PAIR_SIZE_MODES:
            self.PAIR_SIZE_MODE = PipelineConfig.PAIR_SIZE_MODE
        shrink = _number(self.FREEFORM_SHRINK_MIN, int, PipelineConfig.FREEFORM_SHRINK_MIN)
        self.FREEFORM_SHRINK_MIN = min(max(shrink, FREEFORM_SHRINK_RANGE[0]), FREEFORM_SHRINK_RANGE[1])
        widen = _number(self.FREEFORM_WIDEN_MAX, float, PipelineConfig.FREEFORM_WIDEN_MAX)
        self.FREEFORM_WIDEN_MAX = round(min(max(widen, FREEFORM_WIDEN_RANGE[0]), FREEFORM_WIDEN_RANGE[1]), 2)
        width = _number(self.DIALOGUE_WIDTH, int, PipelineConfig.DIALOGUE_WIDTH)
        self.DIALOGUE_WIDTH = min(max(width, DIALOGUE_WIDTH_RANGE[0]), DIALOGUE_WIDTH_RANGE[1])
        if self.ARTWORK_FILTER not in ARTWORK_FILTER_LEVELS:
            self.ARTWORK_FILTER = PipelineConfig.ARTWORK_FILTER
        chosen = self.PLAIN_STYLES if isinstance(self.PLAIN_STYLES, (list, tuple, set)) else ()
        self.PLAIN_STYLES = [style for style in PLAIN_STYLE_CHOICES if style in chosen]
        scale = _number(self.BATCH_SCALE, int, PipelineConfig.BATCH_SCALE)
        self.BATCH_SCALE = scale if scale in BATCH_SCALES else PipelineConfig.BATCH_SCALE
        for name, size in _BATCH_SIZES.items():
            setattr(self, name, max(1, size * self.BATCH_SCALE // 100))
        self._replace_missing_fonts()
        self._resolve_bold_font()

    def _replace_missing_fonts(self):
        """글씨체 칸의 글꼴 파일이 없으면 Windows에 설치된 한글 글꼴로 바꾼다 — 글꼴을 아직 넣지 않은 컴퓨터에서도 한글이
        그려지게. 없는 글꼴은 LOST_FONTS에 적어 파일을 넣으면 다시 쓴다. 굵은 대사·중간 굵기 대사 칸은 _resolve_bold_font가
        정한다."""
        for style, path in list(self.FONT_MAP.items()):
            if style in _RESOLVED_FONT_SLOTS:
                continue
            chosen = self.LOST_FONTS.get(style) or str(path or "")
            found = self._find_font(chosen)
            self.note_lost_font(style, "" if found else chosen)
            self.FONT_MAP[style] = found or system_fonts.fallback(style) or chosen

    def _find_font(self, path: str) -> str:
        """글꼴 파일의 경로 — 그 자리에 없으면 글꼴 폴더와 설치된 글꼴에서 같은 이름의 파일을 찾고, 그것도 없으면 빈 글."""
        if not path or os.path.isfile(path):
            return path
        elsewhere = system_fonts.resolve(self.FONT_DIR, os.path.basename(path))
        return elsewhere if os.path.isfile(elsewhere) else ""

    def _find_choice(self, style: str, choice) -> str:
        """따로 고른 글꼴(BOLD_FONT_CHOICE·MIDDLE_FONT_CHOICE)의 경로 — 고르지 않았거나 파일이 없으면 빈 글. 없어진 파일은
        LOST_FONTS에 적는다."""
        chosen = str(choice or "") or self.LOST_FONTS.get(style, "")
        found = self._find_font(chosen)
        self.note_lost_font(style, "" if found else chosen)
        return found

    def note_lost_font(self, style: str, path: str = ""):
        """style 칸에 고른 글꼴 파일이 없어졌다고 LOST_FONTS에 적는다 — path가 빈 글이면 적어 둔 것을 지운다."""
        others = {k: v for k, v in self.LOST_FONTS.items() if k != style}
        self.LOST_FONTS = {**others, style: path} if path else others

    def lost_choices(self) -> Dict[str, str]:
        """LOST_FONTS 가운데 사용자가 고른 글꼴만 — 처음부터 정해져 있던 글꼴은 뺀다."""
        defaults = PipelineConfig.__dataclass_fields__["FONT_MAP"].default_factory()
        return {style: path for style, path in self.LOST_FONTS.items()
                if style in _RESOLVED_FONT_SLOTS or os.path.normpath(path) != os.path.normpath(defaults.get(style, ""))}

    def _normalize_translation(self):
        """번역 CLI·모델·생각 깊이·동시 요청 수 — CLI가 받지 않는 값은 남겨 두지 않는다 (모델은 이름 모양만 본다)."""
        if self.TRANSLATION_BACKEND not in TRANSLATION_BACKEND_CHOICES:
            self.TRANSLATION_BACKEND = "auto"
        models = self.TRANSLATION_MODELS if isinstance(self.TRANSLATION_MODELS, dict) else {}
        efforts = self.TRANSLATION_EFFORTS if isinstance(self.TRANSLATION_EFFORTS, dict) else {}
        self.TRANSLATION_MODELS, self.TRANSLATION_EFFORTS = {}, {}
        for backend in TRANSLATION_BACKENDS:
            model = str(models.get(backend) or "").strip()
            effort = str(efforts.get(backend) or "").strip().lower()
            self.TRANSLATION_MODELS[backend] = model if valid_model_name(model) else ""
            self.TRANSLATION_EFFORTS[backend] = (effort if effort in TRANSLATION_EFFORT_LEVELS[backend]
                                                 else DEFAULT_TRANSLATION_EFFORT)
        sessions = _number(self.AGY_SESSIONS, int, PipelineConfig.AGY_SESSIONS)
        self.AGY_SESSIONS = min(max(sessions, AGY_SESSIONS_RANGE[0]), AGY_SESSIONS_RANGE[1])

    def _resolve_bold_font(self):
        """굵은 대사 글꼴 = 따로 글꼴을 쓰지 않기로 했으면(BOLD_FROM_STANDARD) 평범한 대사 글꼴(합성 굵게), 아니면 고른 글꼴,
        고르지 않았거나 그 파일이 없어졌으면 평범한 대사 글꼴의 같은 가족 굵은 글꼴 (저장된 shouting 값은 쓰지 않는다)."""
        standard = self.FONT_MAP.get("standard")
        self.BOLD_FONT_CHOICE = self._find_choice("shouting", self.BOLD_FONT_CHOICE)
        if self.BOLD_FROM_STANDARD and standard:
            self.BOLD_FONT = standard_bold(standard)
            self.FONT_MAP["shouting"] = self.BOLD_FONT.path
        elif self.BOLD_FONT_CHOICE:
            self.BOLD_FONT = chosen_bold(self.BOLD_FONT_CHOICE, standard)
            self.FONT_MAP["shouting"] = self.BOLD_FONT.path
        elif standard:
            self.BOLD_FONT = bold_partner(standard, self.FONT_DIR)
            self.FONT_MAP["shouting"] = self.BOLD_FONT.path
        self._resolve_middle_font(standard)

    def _resolve_middle_font(self, standard):
        """중간 굵기 대사 글꼴 = 고른 글꼴, 고르지 않았거나 그 파일이 없어졌으면 평범한 대사 글꼴(합성 굵게)."""
        self.MIDDLE_FONT_CHOICE = self._find_choice("semibold", self.MIDDLE_FONT_CHOICE)
        if not standard:
            return
        if self.MIDDLE_FONT_CHOICE:
            self.MIDDLE_FONT = chosen_middle(self.MIDDLE_FONT_CHOICE, standard, self.BOLD_FONT)
        else:
            self.MIDDLE_FONT = standard_bold(standard)
        self.FONT_MAP["semibold"] = self.MIDDLE_FONT.path

    # ── JSON 저장/로드 ──

    def to_dict(self) -> dict:
        """JSON에 저장할 사용자 설정(USER_SETTINGS)만 딕셔너리로. 파일이 없어진 글꼴은 대신 쓰는 글꼴이 아니라 고른 글꼴로 적는다."""
        d = {}
        for f in fields(self):
            if f.name in _EXCLUDED_FIELDS:
                continue
            val = getattr(self, f.name)
            if f.name == "FONT_MAP":  # 굵은·중간 굵기 대사 글꼴은 고른 값(…_FONT_CHOICE)으로 저장한다 — 이 칸은 그때그때 정하는 값
                val = {style: self.LOST_FONTS.get(style, path) for style, path in val.items() if style not in _RESOLVED_FONT_SLOTS}
            elif f.name in _FONT_CHOICES:
                val = self.LOST_FONTS.get(_FONT_CHOICES[f.name], val)
            d[f.name] = val
        return d

    def save(self, path: str = None):
        """설정을 JSON 파일로 저장합니다. 예전처럼 모든 값을 담은 파일은 처음 한 번 .bak으로 남긴다."""
        path = path or CONFIG_PATH
        _backup_full_config(path)
        tmp_path = path + ".tmp"
        with _CONFIG_LOCK:  # 다 쓴 뒤에 바꿔치기한다 — 쓰는 도중에 멈춰도 있던 설정이 깨지지 않게
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            for left in range(19, -1, -1):
                try:
                    os.replace(tmp_path, path)
                    break
                except PermissionError:  # 다른 프로그램이 설정 파일을 잠깐 열어 둔 때
                    if not left:
                        raise
                    time.sleep(0.05)

    def update_from_dict(self, d: dict):
        """딕셔너리에서 사용자 설정만 읽어 현재 설정에 반영합니다 (그 밖의 값은 코드 고정값). 종류가 다른 값(글이 와야 할 자리의 목록
        등)은 읽지 않고, 없어진 글꼴은 그 칸의 글꼴을 새로 읽었을 때만 잊는다."""
        read = set()
        for f in fields(self):
            if f.name in d and f.name not in _EXCLUDED_FIELDS and _same_kind(d[f.name], getattr(self, f.name)):
                setattr(self, f.name, d[f.name])
                read.add(f.name)
        self.LOST_FONTS = {style: path for style, path in self.LOST_FONTS.items()
                           if next((name for name, slot in _FONT_CHOICES.items() if slot == style), "FONT_MAP") not in read}
        # 예전 설정의 번역 품질(AGY_EFFORT)은 Antigravity의 생각 깊이로 옮긴다 (다음 저장부터는 새 이름으로)
        if "TRANSLATION_EFFORTS" not in d and d.get("AGY_EFFORT"):
            self.TRANSLATION_EFFORTS = {**self.TRANSLATION_EFFORTS, "antigravity": str(d["AGY_EFFORT"])}
        # 예전 설정의 켜고 끄는 값(LOW_VRAM_MODE)은 배치 크기 절반으로 옮긴다
        if "BATCH_SCALE" not in d and d.get("LOW_VRAM_MODE"):
            self.BATCH_SCALE = 50
        # 글꼴은 기본 FONT_MAP에 있는 칸만 쓴다 — 저장된 설정에 그 밖의 칸이 있으면 버리고, 저장된 설정에 없는 칸(나중에
        # 생긴 글씨체 칸)은 기본 글꼴로 채운다
        self.FONT_MAP = {style: path for style, path in self.FONT_MAP.items() if style in _FONT_SLOTS}
        for style, path in PipelineConfig.__dataclass_fields__["FONT_MAP"].default_factory().items():
            self.FONT_MAP.setdefault(style, path)
        # 굵은 대사 글꼴·묶음 크기 같은 정해지는 값은 읽은 설정으로 다시 맞춘다
        self.normalize_settings()


# dataclass의 공개 필드·생성자 기본 팩토리는 유지하고 장치를 읽는 순간만 구분한다.
PipelineConfig.DEVICE = _DeviceField()


# 사용자 설정이 아닌 필드 전부 — 저장하지도 읽지도 않는다
_EXCLUDED_FIELDS = {f.name for f in fields(PipelineConfig)} - USER_SETTINGS
# 글꼴 칸 — 기본 FONT_MAP의 키 (shouting·semibold는 normalize_settings가 고른 글꼴이나 standard에서 정한다)
_FONT_SLOTS = frozenset(PipelineConfig.__dataclass_fields__["FONT_MAP"].default_factory())
_RESOLVED_FONT_SLOTS = ("shouting", "semibold")
_FONT_CHOICES = {"BOLD_FONT_CHOICE": "shouting", "MIDDLE_FONT_CHOICE": "semibold"}  # 따로 고르는 글꼴의 필드 → 글꼴 칸


def _number(value, cast, default):
    """설정 값을 숫자로 — 읽지 못하거나 셀 수 없는 값(무한대 등)이면 기본값."""
    try:
        number = cast(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _same_kind(value, now) -> bool:
    """파일에서 읽은 value가 지금 값(now)과 같은 종류인지. 숫자는 _number가 읽으므로 가리지 않는다."""
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        return True
    return isinstance(value, type(now))


def _backup_full_config(path: str):
    """사용자 설정 밖의 값이 든 예전 config.json을 처음 한 번 config.json.bak으로 남긴다."""
    backup = path + ".bak"
    if not os.path.exists(path) or os.path.exists(backup):
        return
    try:
        with open(path, 'r', encoding='utf-8') as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return
    if isinstance(stored, dict) and set(stored) - USER_SETTINGS:
        shutil.copy2(path, backup)


def _load_config() -> PipelineConfig:
    """config.json이 있으면 사용자 설정을 읽고, 없으면 기본값으로 만든다. 깨진 파일은 옆에 옮겨 두고 기본값으로 시작한다. 기본 번역
    지침은 늘 prompt.txt."""
    cfg = PipelineConfig(DEVICE=_DeviceDefault.DEFERRED)
    if os.path.exists(CONFIG_PATH):
        data = read_json_to_rewrite(CONFIG_PATH)
        if isinstance(data, dict):
            cfg.update_from_dict(data)
        else:
            logger.warning("설정 파일(config.json)이 깨져 기본 설정으로 시작합니다.")
            if os.path.exists(CONFIG_PATH):  # JSON이지만 설정이 아닌 파일 — 읽지 못한 파일처럼 옆에 남긴다
                set_aside_broken(CONFIG_PATH)
            cfg.STARTED_FROM_BROKEN_FILE = True
    else:
        cfg.save()
    if os.path.exists(PROMPT_PATH):
        with open(PROMPT_PATH, 'r', encoding='utf-8') as f:
            cfg.DEFAULT_TRANSLATION_GUIDE = f.read().replace("\r\n", "\n").strip()
    return cfg


# reload 때 예전 설정 객체를 유지하지 않고 다음 명시 사용에서 다시 읽는다.
globals().pop("_config", None)


def _get_config() -> PipelineConfig:
    """설정을 처음 실제 사용하는 시점에만 원래 로더로 싱글톤을 생성한다."""
    global _config
    try:
        return _config
    except NameError:
        with _CONFIG_LOCK:
            if "_config" not in globals():
                _config = _load_config()
            return _config


# ── 화면에서 고른 설정 ──
# 작업은 시작할 때의 설정으로 끝까지 간다. 그동안 화면에서 바꾼 설정은 _chosen에 따로 두고, 그 작업이 끝나면 _config가 된다.
# 화면의 요청(for_screen 안)에서는 설정을 읽는 모든 코드가 고른 설정을 본다

_chosen: Optional[PipelineConfig] = None
_on_screen = ContextVar("settings_on_screen", default=False)


@contextmanager
def for_screen():
    """이 안에서는 작업이 쓰는 설정이 아니라 화면에서 고른 설정을 읽는다. 여기서 시작한 스레드에는 이어지지 않는다."""
    token = _on_screen.set(True)
    try:
        yield
    finally:
        _on_screen.reset(token)


def current() -> PipelineConfig:
    """지금 읽을 설정 — 화면의 요청에서는 고른 설정, 그 밖에서는 작업이 쓰는 설정."""
    chosen = _chosen
    return chosen if chosen is not None and _on_screen.get() else _get_config()


def draft() -> PipelineConfig:
    """고쳐서 choose로 넘길 사본 — 마지막으로 고른 설정에서 시작한다."""
    chosen = _chosen
    return copy.deepcopy(chosen if chosen is not None else _get_config())


def choose(settings: PipelineConfig):
    """고른 설정을 저장한다. 작업이 쓰는 설정은 apply_chosen을 부를 때까지 그대로다."""
    global _chosen
    settings.save()
    _chosen = settings


def apply_chosen():
    """고른 설정을 쓰기 시작한다 — 작업이 도는 동안에는 부르지 않는다."""
    global _config, _chosen
    with _CONFIG_LOCK:
        if _chosen is not None:
            _config, _chosen = _chosen, None


def scaled_model_batch(base: int) -> int:
    """기존 배율을 고정 모델 묶음의 상한에도 적용한다."""
    if type(base) is not int or base < 1:
        raise ValueError("모델 묶음의 상한은 양의 정수여야 합니다")
    settings = globals()
    chosen = settings["BATCH_SCALE"] if "BATCH_SCALE" in settings else _get_config().BATCH_SCALE
    try:
        scale = int(chosen)
    except (TypeError, ValueError, OverflowError):
        scale = PipelineConfig.BATCH_SCALE
    if scale not in BATCH_SCALES:
        scale = PipelineConfig.BATCH_SCALE
    return max(1, base * scale // 100)


def typeset_settings():
    """식자에 필요한 현재 설정과 모듈에 직접 지정한 값을 복사한다. 번역 지침과 CLI 설정은 제외한다."""
    cfg = copy.copy(_get_config())
    for key in list(vars(cfg)):
        if key.startswith(("TRANSLATION_", "AGY_", "DEFAULT_TRANSLATION_")):
            delattr(cfg, key)
    return cfg, {key: globals()[key] for key in vars(cfg) if key in globals()}


def install_typeset_settings(cfg, overrides):
    """독립 식자 작업자 전용. 다른 모듈이 설정을 조회하기 전에 부모의 값을 설치한다."""
    global _config
    _config = cfg
    globals().update(overrides)


def translation_guide() -> str:
    """번역에 쓸 지침 — 화면에서 고친 지침, 없으면 기본 지침(prompt.txt)."""
    cfg = current()
    return cfg.TRANSLATION_GUIDE or cfg.DEFAULT_TRANSLATION_GUIDE


def __getattr__(name):
    """모듈의 설정 위임과 기존 싱글톤 직접 접근을 유지한다."""
    if name == "_config":
        return _get_config()
    if name == "torch":
        import torch

        return torch
    try:
        settings = _config if _chosen is None else current()
    except NameError:
        if (name.startswith("__") or (name not in PipelineConfig.__dataclass_fields__
                                     and not hasattr(PipelineConfig, name))):
            raise AttributeError(f"module 'src.config' has no attribute '{name}'")
        settings = _get_config()
    try:
        return getattr(settings, name)
    except AttributeError:
        raise AttributeError(f"module 'src.config' has no attribute '{name}'")
