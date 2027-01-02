"""
skia-python 기반 텍스트 렌더링 엔진.
만화 식자 품질의 텍스트 렌더링을 제공합니다.
- 자간 (letter spacing)
- 평체 (horizontal scale, 가로 90% = 세로로 길쭉)
- 행간 (line spacing)
- 스트로크 (외곽선) — 전체 줄 외곽선 → 전체 줄 본체 2-pass로 줄 간 침범 없음
- 글리프 폴백 — 지정 폰트에 없는 문자(♪★♡ 등)는 다른 폰트로 자동 대체
- 세로쓰기 다단(multi-column) — 한 단에 안 들어가면 우→좌로 단을 나눔
- 서브픽셀 안티앨리어싱

글자마다 skia의 textToGlyphs로 글리프를 고르고 allocRunPosH로 줄 위에 놓는다 (셰이핑 엔진은 쓰지 않는다).
"""
import contextlib
import contextvars
import functools
import logging
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import skia
from PIL import Image

from src import config

logger = logging.getLogger(__name__)

# 한국어 조판 금칙 (text_wrapping에서 re-export하여 사용)
# 행두 금지: 닫는 괄호류·문장 부호·말줄임표·장식 기호는 줄(또는 세로 단)의 머리에 올 수 없다.
LINE_HEAD_FORBIDDEN = frozenset(")）]}〉》」』】〕’”.．。,，、!！?？…⋯‥·:;~〜～‼⁉♪♬♡♥☆★―—–")
# 행말 금지: 여는 괄호류는 줄 끝에 올 수 없다.
LINE_TAIL_FORBIDDEN = frozenset("([{〈《「『【〔‘“")

# 세로쓰기에서 다음 한 글자 기호는 시계 방향으로 90도 돌린다.
# 느낌표·물음표가 이어진 여러 글자 토큰은 돌리지 않는다.
VERTICAL_ROTATE_CHARS = frozenset({
    # 줄표와 물결표 (전각 포함)
    '~', '〜', '～', '〰', '-', '－', '—', '―', '─', 'ー', '−', '–',
    # 괄호류 (전각 포함)
    '(', ')', '[', ']', '{', '}',
    '（', '）', '［', '］', '｛', '｝', '〈', '〉', '《', '》',
    '「', '」', '『', '』', '【', '】', '〔', '〕',
    # 말줄임표는 회전해 점을 세로로 나열한다.
    '⋯', '…',
})

# 세로쓰기에서 쉼표·마침표는 글자 칸의 오른쪽 위에 놓는다 — 앞 글자 바로 아래 오른쪽에 붙어 그 글자에 딸린 부호로 읽힌다.
# 가로쓰기 자리(칸 아래쪽 가운데)에 두면 앞 글자와 멀어져 다음 글자에 붙고, 마침표가 가운뎃점과 구별되지 않는다.
# 그렇게 놓을 부호는 세로 단을 짤 때 전각 꼴로 바꿔 표시해 두고(_vertical_forms) 그 글꼴의 쉼표·마침표로 그린다.
# 수의 자릿점·소수점, 로마자·숫자 바로 뒤의 점(머리글자·약어)과 점을 이어 쓴 말줄임표는 표시하지 않는다
_VERTICAL_COMMA = re.compile(r",(?![0-9０-９])")
_VERTICAL_PERIOD = re.compile(r"(?<![.A-Za-z0-9０-９])\.(?![.0-9０-９])")
VERTICAL_CORNER_MARKS = frozenset("，．、。")
_CORNER_MARK_GLYPHS = {"，": ",", "．": "."}
# 그 부호 한 칸의 높이와 칸 위 끝에서 부호까지의 틈 (글자 크기 대비), 단 가운데에서 오른쪽으로 옮기는 폭 (단 폭 대비)
_VERTICAL_MARK_ADVANCE = 0.5
_VERTICAL_MARK_TOP = 0.10
_VERTICAL_MARK_SHIFT = 0.30
# 세로쓰기에서 짝이 맞는 따옴표는 낫표로 그린다 — 가로쓰기용 따옴표는 글자에서 떨어진 자리에 작게 떠서 쉼표나 점처럼 보인다.
# 로마자·숫자에 붙은 작은따옴표(줄임표·연도)는 따옴표로 치지 않는다
_VERTICAL_QUOTES = (
    re.compile(r"(?<![A-Za-z0-9])(?:‘([^‘’]+)’|'([^']+)')(?![A-Za-z0-9])"),
    re.compile(r'[“”]([^“”]+)”|"([^"]+)"'),
)
# 낫표는 반 칸만 쓰고 안쪽 글에 붙인다 — 글리프가 한 칸의 절반에만 그려져 있어 한 칸을 다 주면 바깥쪽이 띄어 쓴 것처럼 빈다
_VERTICAL_OPENERS, _VERTICAL_CLOSERS = frozenset("「『"), frozenset("」』")
_VERTICAL_BRACKET_ADVANCE = 0.5
_FULL_CELL_MARKS = contextvars.ContextVar("full_cell_marks", default=False)
_VERTICAL_WORK = contextvars.ContextVar("vertical_work", default=None)
_LAYER_WORK = contextvars.ContextVar("layer_work", default=None)
# 한 쪽에서 다시 쓰려고 들고 있을 글자 층의 화소 수 (RGBA로 16MB) — 넘으면 오래 안 쓴 것부터 버린다
_LAYER_WORK_PIXELS = 4 << 20


class _LayerWork(OrderedDict):
    """한 쪽에서 그린 글자 층과 그 화소 수의 합"""
    pixels = 0


@contextlib.contextmanager
def page_render_work():
    """한 쪽의 세로 토큰과 글자 치수, 그린 글자 층을 재사용한다. 쪽이 끝나면 모두 버린다."""
    words, layers = _VERTICAL_WORK.set(({}, {})), _LAYER_WORK.set(_LayerWork())
    try:
        yield
    finally:
        _VERTICAL_WORK.reset(words)
        _LAYER_WORK.reset(layers)

# 세로쓰기에서 공백 한 칸이 차지하는 높이 (글자 크기 대비)
_VERTICAL_SPACE_RATIO = 0.35
_VERTICAL_ADVANCE = 0.98
# 세로쓰기 단(컬럼) 사이 간격 (글자 크기 대비)
_VERTICAL_COLUMN_GAP_RATIO = 0.18

# 지정 폰트에 글리프가 없을 때 시도할 시스템 폰트 (음표·하트·별 등 기호 보강)
_FALLBACK_SYSTEM_FAMILIES = ("Malgun Gothic", "Segoe UI Symbol", "Yu Gothic", "MS Gothic")


@dataclass
class TextStyle:
    """텍스트 스타일 프리셋."""
    color: Tuple[int, int, int] = (0, 0, 0)
    letter_spacing: float = -0.6       # px, 음수=좁게
    horizontal_scale: float = 0.94     # 장평. 1.0보다 작을수록 세로로 길쭉한 인상
    line_spacing: float = 1.18         # 행간 배율
    stroke_width: float = 0.0          # 외곽선 두께 (0=없음)
    stroke_color: Tuple[int, int, int] = (255, 255, 255)
    embolden: bool = False
    # 합성 굵게의 굵기 배율 (embolden일 때만) — 1이면 skia 기본 합성 굵게, 아니면 같은 색 획을 그만큼 덧칠한다
    embolden_amount: float = 1.0
    oversample_scale: int = 2
    # 가로쓰기 기울임 (tan 각도, + = 윗부분이 오른쪽으로) — 설정 '외침은 기울여 쓰기'가 느낌표 대사에만 준다.
    # 글꼴에 넣어 글자마다 제자리에서 기울인다 — 줄마다 놓인 자리와 정렬은 그대로다
    slant: float = 0.0
    # 획 폭 하한 px (0=없음) — 그릴 획 폭(stroke_per_em × 글자 크기 + 합성 굵게)이 이보다 가늘면 모자란 만큼 같은 색 획을
    # 덧칠한다. stroke_per_em은 그 글꼴의 획 폭 ÷ 글자 크기 (0이면 하한을 쓰지 않는다)
    min_stroke_px: float = 0.0
    stroke_per_em: float = 0.0
    item_colors: Tuple = ()  # 항목마다 원래 번역 줄과 글자색, 테두리색
    outer_color: Optional[Tuple[int, int, int]] = None
    inner_share: float = 1.0
    hollow_body: bool = False
    ink_gap: float = 0.0  # 이웃한 글자 본획 사이에 확보할 최소 간격


# 스타일별 프리셋 (만화 식자 표준)
DEFAULT_STYLES: Dict[str, TextStyle] = {
    # 글씨체별 기본 색·자간·장평·행간·합성 굵기를 정한다.
    # 실제 배치에서는 text_layout이 사용자 설정과 글자·목표 영역 크기를 반영한다.
    "standard": TextStyle(color=(0, 0, 0), letter_spacing=-0.6, horizontal_scale=0.90, line_spacing=1.27),
    # 중간 굵기 대사는 평범한 대사와 같은 자간·행간에 글꼴 굵기만 다르다
    "semibold": TextStyle(color=(0, 0, 0), letter_spacing=-0.6, horizontal_scale=0.90, line_spacing=1.27),
    "shouting": TextStyle(
        color=(0, 0, 0), letter_spacing=-0.35, horizontal_scale=0.90, line_spacing=1.33,
        embolden=True, oversample_scale=3
    ),
    "narration": TextStyle(color=(12, 12, 12), letter_spacing=-0.15, horizontal_scale=0.96, line_spacing=1.22),
    "handwriting": TextStyle(color=(10, 10, 10), letter_spacing=0.0, horizontal_scale=0.98, line_spacing=1.12),
    "pop": TextStyle(
        color=(0, 0, 0), letter_spacing=-0.4, horizontal_scale=0.91, line_spacing=1.05,
        embolden=True, oversample_scale=3
    ),
    "angry": TextStyle(
        color=(0, 0, 0), letter_spacing=-0.35, horizontal_scale=0.89, line_spacing=1.06,
        embolden=True, oversample_scale=3
    ),
    "scared": TextStyle(color=(0, 0, 0), letter_spacing=-0.1, horizontal_scale=0.98, line_spacing=1.12),
    # 둥근 글씨·붓글씨는 글꼴이 이미 굵다 — 굵은 대사의 행간에 합성 굵기만 뺀다
    "round": TextStyle(color=(0, 0, 0), letter_spacing=-0.35, horizontal_scale=0.90, line_spacing=1.33, oversample_scale=3),
    "brush": TextStyle(color=(0, 0, 0), letter_spacing=-0.1, horizontal_scale=0.98, line_spacing=1.33, oversample_scale=3),
}

# 말풍선 밖 텍스트 기본 스타일 (외곽선 포함). 줄 간격은 식자된 결과에서 잰 줄 윗선 사이 ÷ 줄 잉크 높이가 정식 한국어판의
# 말풍선 밖 글(가운데 값 1.36)과 같아지는 값이다
FREEFORM_STYLE = TextStyle(
    color=(0, 0, 0), letter_spacing=-0.25, horizontal_scale=0.94,
    line_spacing=1.20, stroke_width=2.0, stroke_color=(255, 255, 255),
    embolden=True, oversample_scale=3,
)


@functools.lru_cache(maxsize=64)
def _load_typeface(font_path: str) -> skia.Typeface:
    """폰트 로드 (캐시됨). "system:<패밀리명>" 형식은 시스템 설치 폰트를 사용."""
    if font_path.startswith("system:"):
        return skia.Typeface(font_path[len("system:"):])
    tf = skia.Typeface.MakeFromFile(font_path)
    if tf is None:
        logger.warning(f"폰트 로드 실패: {font_path}, 기본 폰트 사용")
        tf = skia.Typeface()
    return tf


@functools.lru_cache(maxsize=8192)
def _has_glyph(font_path: str, char: str) -> bool:
    """폰트가 특정 문자의 글리프를 가지고 있는지 확인합니다 (캐시됨).

    글리프 번호가 없거나 공백이 아닌 글자의 윤곽이 비어 있으면 없는 것으로 본다.
    이런 글자는 폴백 글꼴을 찾으며, 공백은 윤곽이 없어도 지원하는 것으로 본다.
    """
    typeface = _load_typeface(font_path)
    font = skia.Font(typeface, 12)
    glyphs = font.textToGlyphs(char)
    if len(glyphs) == 0 or glyphs[0] == 0:
        return False
    if char.isspace():
        return True
    path = font.getPath(glyphs[0])
    return path is not None and not path.isEmpty()


def _fallback_font_paths(primary_path: str) -> Tuple[str, ...]:
    """글리프 폴백 후보: FONT_MAP의 다른 폰트 → 시스템 기호 폰트 순."""
    candidates: List[str] = []
    font_map = config.FONT_MAP or {}
    for key in ("standard", "narration"):
        path = font_map.get(key)
        if path:
            candidates.append(path)
    candidates.extend(path for path in font_map.values() if path)
    candidates.extend(f"system:{family}" for family in _FALLBACK_SYSTEM_FAMILIES)

    seen = {primary_path}
    ordered = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            ordered.append(cand)
    return tuple(ordered)


@functools.lru_cache(maxsize=4096)
def _resolve_char_font(char: str, primary_path: str) -> str:
    """문자를 그릴 폰트를 결정합니다. 지정 폰트 우선, 없으면 폴백 체인."""
    if char.isspace() or _has_glyph(primary_path, char):
        return primary_path
    for cand in _fallback_font_paths(primary_path):
        if _has_glyph(cand, char):
            return cand
    return primary_path


def _any_font_has_glyph(char: str, primary_path: str) -> bool:
    return _resolve_char_font(char, primary_path) != primary_path or _has_glyph(primary_path, char)


def _style_cache_key(style: TextStyle) -> Tuple:
    """스타일별 측정·렌더 캐시에 사용할 해시 가능한 키를 만든다."""
    if style is None:
        style = DEFAULT_STYLES["standard"]
    return (
        style.color,
        style.letter_spacing,
        style.horizontal_scale,
        style.line_spacing,
        style.stroke_width,
        style.stroke_color,
        style.embolden,
        style.oversample_scale,
        style.slant,
        style.embolden_amount,
        style.min_stroke_px,
        style.stroke_per_em,
        style.ink_gap,
    )


def _style_from_cache_key(style_key: Tuple) -> TextStyle:
    return TextStyle(
        color=style_key[0],
        letter_spacing=style_key[1],
        horizontal_scale=style_key[2],
        line_spacing=style_key[3],
        stroke_width=style_key[4],
        stroke_color=style_key[5],
        embolden=style_key[6],
        oversample_scale=style_key[7],
        slant=style_key[8],
        embolden_amount=style_key[9],
        min_stroke_px=style_key[10],
        stroke_per_em=style_key[11],
        ink_gap=style_key[12],
    )


# 한글을 글자 크기(em)에 견줘 작게 그리는 글꼴(손글씨 글꼴)은 그만큼 키워 그린다 — 같은 글자 크기 값이 글꼴이 달라도 비슷한
# 보이는 크기가 되게. 잣대는 받침 있는 글자가 많은 표본(_HANGUL_BODY_SAMPLE)의 윤곽 높이 가운데 값이고, 그 값이 글자 크기의
# _NORMAL_HANGUL_BODY배에 못 미치는 만큼만 키운다: 가장 큰 글자들이 보통 글꼴의 글자만 해지는 데까지라, 줄 사이와 세로 칸에서
# 글자끼리 닿지 않는다. 받침 없는 글자가 여전히 작은 몫은 식자 기준 크기 보정이 메운다 (font_relative._hangul_body_ratio)
_NORMAL_HANGUL_BODY = 0.85
_HANGUL_BODY_SAMPLE = "한글식자기준본문"


@functools.lru_cache(maxsize=64)
def font_em_scale(font_path: str) -> float:
    """그 글꼴을 키워 그릴 배율 (1 이상) — 한글이 없는 글꼴은 1."""
    font = skia.Font(_load_typeface(font_path), 100)
    glyphs = font.textToGlyphs(_HANGUL_BODY_SAMPLE)
    _, bounds = font.getWidthsBounds(glyphs, None)
    heights = [float(rect.height()) for glyph, rect in zip(glyphs, bounds) if glyph and rect.height() > 0]
    if len(heights) < len(_HANGUL_BODY_SAMPLE):
        return 1.0
    return max(1.0, _NORMAL_HANGUL_BODY * 100.0 / float(np.median(heights)))


@functools.lru_cache(maxsize=256)
def _make_font_cached(font_path: str, font_size: int, style_key: Tuple) -> skia.Font:
    """측정과 렌더링에 사용할 skia.Font를 스타일별로 캐시해 돌려준다 (글꼴마다 font_em_scale배로 키운 크기)."""
    style = _style_from_cache_key(style_key)
    typeface = _load_typeface(font_path)
    font = skia.Font(typeface, font_size * font_em_scale(font_path))
    font.setScaleX(style.horizontal_scale)
    font.setSubpixel(True)
    font.setBaselineSnap(True)
    font.setLinearMetrics(True)
    font.setEmbolden(style.embolden and style.embolden_amount == 1.0)  # 다른 배율은 _embolden_width로 덧칠한다
    if style.slant:
        font.setSkewX(-style.slant)  # skia는 음수가 윗부분을 오른쪽으로 민다
    font.setEdging(skia.Font.Edging.kSubpixelAntiAlias)
    font.setHinting(skia.FontHinting.kFull)
    return font


def replace_unsupported_chars(text: str, font_path: str) -> str:
    """어느 폰트로도 그릴 수 없는 특수문자만 대체합니다.
    ⋯(U+22EF) → ・・・(U+30FB) → ...(ASCII) 순으로 폴백.
    (지정 폰트에 없어도 폴백 폰트가 그릴 수 있으면 그대로 둔다.)"""
    if "⋯" in text and not _any_font_has_glyph("⋯", font_path):
        if _any_font_has_glyph("・", font_path):
            text = text.replace("⋯", "・・・")
        else:
            text = text.replace("⋯", "...")
    if "︙" in text and not _any_font_has_glyph("︙", font_path):
        text = text.replace("︙", "⋮" if _any_font_has_glyph("⋮", font_path) else ":")
    return text


# 한글 음절 바로 뒤에 오는 느낌표 앞에는, 그 글꼴·장평·자간에서 기준 음절(_BANG_REFERENCE)과 느낌표의 글자 사이 빈틈이
# 글자 크기의 _BANG_CLEARANCE배가 되도록 모자란 만큼을 자간에 더 둔다 — 어느 음절 뒤든 같은 양, 글자 크기의
# _BANG_GAP_MAX배까지. 느낌표는 세로 막대 꼴이라 좁은 장평·자간에서는 앞 음절의 오른쪽 세로획에 붙어 그 모음의 획처럼
# 읽힌다 ('ㅏ' 뒤에서는 'ㅐ', 'ㅓ' 뒤에서는 'ㅔ'처럼). 빈틈이 이미 넉넉한 글꼴에는 더하지 않는다. 그 느낌표부터 줄 끝까지
# 부호만 있으면 이 간격은 줄 폭에 넣지 않는다 (_compute_line_runs_cached)
_BANG_CLEARANCE = 0.12
_BANG_GAP_MAX = 0.12
_BANG_REFERENCE = "아"  # 오른쪽 곁줄기가 가장 바깥으로 나오는 흔한 음절
_BANGS = frozenset("!！")


def _ink_sides(font_path: str, font_size: int, style_key: Tuple, char: str) -> Optional[Tuple[float, float]]:
    """글자 윤곽선 바깥의 (왼쪽 여백, 오른쪽 여백) px — 윤곽선이 없으면 None."""
    font = _make_font_cached(font_path, font_size, style_key)
    glyphs = font.textToGlyphs(char)
    if len(glyphs) == 0 or glyphs[0] == 0:
        return None
    path = font.getPath(glyphs[0])
    if path is None or path.isEmpty():
        return None
    bounds = path.computeTightBounds()
    return float(bounds.left()), float(font.getWidths(glyphs)[0]) - float(bounds.right())


@functools.lru_cache(maxsize=1024)
def _bang_gap(primary_font_path: str, font_size: int, style_key: Tuple, bang: str) -> float:
    """한글 음절 뒤의 느낌표(bang) 앞에 자간 말고 더 둘 간격 px — 그 글꼴·크기·모양에서 (잴 수 없으면 0)."""
    style = _style_from_cache_key(style_key)
    reference_font = _resolve_char_font(_BANG_REFERENCE, primary_font_path)
    syllable = _ink_sides(reference_font, font_size, style_key, _BANG_REFERENCE)
    mark = _ink_sides(_resolve_char_font(bang, primary_font_path), font_size, style_key, bang)
    if syllable is None or mark is None:
        return 0.0
    # 덧칠하는 획(합성 굵게·획 폭 하한)은 윤곽선 양쪽으로 반씩 나온다 — 두 글자가 마주 보는 쪽을 합치면 그 폭만큼 좁아진다
    clearance = syllable[1] + style.letter_spacing + mark[0] - _embolden_width(style, font_size)
    return min(max(0.0, _BANG_CLEARANCE * font_size - clearance), _BANG_GAP_MAX * font_size)


def _mark_gap(previous: str, char: str, primary_font_path: str, font_size: int, style_key: Tuple) -> float:
    """앞 글자와 이 글자 사이에 자간 말고 더 두는 간격 px — 한글 음절 바로 뒤의 느낌표 앞에만."""
    if char not in _BANGS or not previous or not "가" <= previous <= "힣":
        return 0.0
    return _bang_gap(primary_font_path, font_size, style_key, char)


# 가로쓰기에서 한쪽으로 치우친 전각 꼴 여닫는 부호(따옴표·낫표·꺾쇠)는 빈 쪽 여백을 글자가 있는 쪽 여백만큼으로 줄여 그린다.
# 전각 꼴은 빈 쪽이 글자 크기의 절반을 넘어, 닫는 부호 뒤의 조사나 여는 부호 앞의 말이 낱말 사이보다 멀리 떨어진다.
# 빈 쪽 여백이 글자 크기의 _SIDE_TRIM_MIN배를 넘는 글꼴에서만 줄인다 (부호를 좁게 그린 글꼴은 그대로). 한 글자뿐인 줄은
# 줄이지 않는다 — 세로쓰기는 부호를 한 칸씩 따로 그린다. 줄 폭을 잴 때는 줄이지 않은 폭을 쓴다 — 글자 크기와 줄바꿈은
# 그대로 두고, 그릴 때만 줄을 좁혀 잰 폭의 자리 안에 놓는다 (_build_text_layout_cached).
_OPENING_MARKS = frozenset("“‘「『〈《（【〔")
_CLOSING_MARKS = frozenset("”’」』〉》）】〕")
_SIDE_TRIM_MIN = 0.3


@functools.lru_cache(maxsize=4096)
def _side_trim(font_path: str, font_size: int, style_key: Tuple, char: str) -> Tuple[float, float]:
    """한쪽으로 치우친 전각 꼴 부호의 (왼쪽, 오른쪽)에서 덜어 낼 폭 px — 그런 부호가 아니면 (0, 0)."""
    opening = char in _OPENING_MARKS
    if not opening and char not in _CLOSING_MARKS:
        return 0.0, 0.0
    sides = _ink_sides(font_path, font_size, style_key, char)
    if sides is None:
        return 0.0, 0.0
    empty, inked = (sides[0], sides[1]) if opening else (sides[1], sides[0])
    if empty <= _SIDE_TRIM_MIN * font_size:
        return 0.0, 0.0
    cut = empty - max(inked, 0.0)
    return (cut, 0.0) if opening else (0.0, cut)


@functools.lru_cache(maxsize=512)
def _profiles(font_path, font_size, style_key, char):
    """본획을 같은 기준선에 그려 높이별 좌우 빈 폭을 잰다."""
    font = _make_font_cached(font_path, font_size, style_key)
    glyphs = font.textToGlyphs(char)
    if not glyphs or not glyphs[0]:
        return None
    style = _style_from_cache_key(style_key)
    side = math.ceil(font_size)
    surface = skia.Surface(2 * side, 2 * side)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorTRANSPARENT)
    origin = side // 2
    _paint_line_runs(canvas, [(font_path, glyphs, [0])], origin, font_size, font_size, style_key, style, "fill")
    mask = surface.makeImageSnapshot().toarray()[:, :, 3] >= 128
    if not mask.any():
        return None
    left = np.argmax(mask, axis=1) - origin
    right = font.getWidths(glyphs)[0] + origin - mask.shape[1] + np.argmax(mask[:, ::-1], axis=1)
    empty = ~mask.any(axis=1)
    left[empty] = right[empty] = font_size
    return left, right


@functools.lru_cache(maxsize=8192)
def _compute_line_runs_cached(line: str, primary_font_path: str, font_size: int, style_key: Tuple, hung: bool = True,
                              trim: bool = False):
    """한 줄을 폰트 폴백 런(run) 단위로 분해해 글리프·x좌표·총폭을 계산합니다.

    반환값: (런 목록, 전체 폭, 줄 끝 부호가 줄 폭 밖으로 한쪽에 나간 폭).
        각 런은 (글꼴 경로, 글리프 번호 튜플, 가로 위치 튜플)이다.
    줄 끝 부호 앞에 더 둔 간격은 전체 폭에 넣지 않는다. hung이면 그 간격만큼 부호를 줄 폭 밖으로 내밀어 놓고(그릴 때),
    아니면 간격 없이 줄 폭 안에 놓는다 (맞출 때 잰 폭 그대로의 모양 — 안전 영역 검사용).
    trim이면 한쪽으로 치우친 전각 꼴 부호의 빈 쪽을 줄여 놓는다 (_side_trim) — 줄 머리의 여는 부호는 글리프 원점이 0보다
    왼쪽에 온다.
    """
    style = _style_from_cache_key(style_key)
    if not line:
        return (), 0.0, 0.0

    # 문자 → 폰트 매핑 후 연속 구간으로 묶기
    segments: List[Tuple[str, List[str]]] = []
    for char in line:
        resolved = _resolve_char_font(char, primary_font_path)
        if segments and segments[-1][0] == resolved:
            segments[-1][1].append(char)
        else:
            segments.append((resolved, [char]))

    runs = []
    x = 0.0
    glyph_count = 0
    previous = ""
    last_side = None
    hang, hang_from = 0.0, 0.0  # 줄 끝 부호들 앞에 더 둔 간격과 그 부호들이 시작하는 자리 — 뒤에 부호 아닌 글자가 오면 0으로
    for font_path, chars in segments:
        seg_text = "".join(chars)
        font = _make_font_cached(font_path, font_size, style_key)
        glyphs = font.textToGlyphs(seg_text)
        if len(glyphs) == 0:
            continue
        widths = font.getWidths(glyphs)
        paired = len(widths) == len(chars)  # 글자와 글리프가 하나씩 맞을 때만 글자를 보고 간격을 더 두거나 줄인다
        x_positions = []
        for at, w in enumerate(widths):
            lead = trail = 0.0
            if paired:
                if style.ink_gap:
                    sides = _profiles(font_path, font_size, style_key, chars[at])
                    if sides and last_side is not None:
                        clearance = float(np.min(last_side + sides[0])) + style.letter_spacing
                        x += max(0., style.ink_gap - clearance)
                    last_side = sides[1] if sides else None
                gap = _mark_gap(previous, chars[at], primary_font_path, font_size, style_key)
                if gap:
                    x += gap
                    hang, hang_from = gap, x
                elif chars[at] not in LINE_HEAD_FORBIDDEN:
                    hang = 0.0
                previous = chars[at]
                if trim and len(line) > 1:
                    lead, trail = _side_trim(font_path, font_size, style_key, chars[at])
            x -= lead
            x_positions.append(x)
            x += w - trail + style.letter_spacing
        if not paired:
            previous, hang = "", 0.0
            last_side = None
        glyph_count += len(glyphs)
        runs.append((font_path, tuple(glyphs), tuple(x_positions)))

    total_width = max(0.0, x - style.letter_spacing) if glyph_count else 0.0
    out = 0.0
    if hang:
        # 줄 끝 부호 앞의 간격은 줄 폭에 넣지 않는다 — 폭에 넣으면 폭이 꽉 찬 줄마다 글씨가 한 단계 줄어든다.
        # 그릴 때는 줄을 간격의 절반만큼 왼쪽으로 옮겨 부호가 양쪽 여백으로 반씩 나가게 하고, 아니면 부호를 간격만큼 당긴다
        if hung:
            runs = [(font_path, glyphs, tuple(position - hang / 2 for position in positions))
                    for font_path, glyphs, positions in runs]
            out = hang / 2
        else:
            runs = [(font_path, glyphs, tuple(position - hang if position >= hang_from else position
                                              for position in positions))
                    for font_path, glyphs, positions in runs]
        total_width = max(0.0, total_width - hang)
    return tuple(runs), total_width, out


@functools.lru_cache(maxsize=4096)
def _measure_line_cached(text: str, font_path: str, font_size: int, style_key: Tuple) -> float:
    _, width, _ = _compute_line_runs_cached(text, font_path, font_size, style_key)
    return width


@functools.lru_cache(maxsize=4096)
def _measure_text_cached(text: str, font_path: str, font_size: int, style_key: Tuple) -> Tuple[float, float]:
    style = _style_from_cache_key(style_key)
    lines = text.split('\n')
    max_width = 0.0
    for line in lines:
        _, w, _ = _compute_line_runs_cached(line, font_path, font_size, style_key)
        max_width = max(max_width, w)

    line_height = font_size * style.line_spacing
    total_height = line_height * len(lines)
    return max_width, total_height


@functools.lru_cache(maxsize=2048)
def _build_text_layout_cached(text: str, font_path: str, font_size: int, style_key: Tuple, hung: bool = True):
    style = _style_from_cache_key(style_key)
    line_height = font_size * style.line_spacing
    lines_data = []
    max_width = 0.0

    for line in text.split('\n'):
        # 그리는 줄은 전각 꼴 부호의 빈 쪽을 줄인 모양, 글 폭은 줄이기 전에 잰 폭 — 좁아진 줄은 그 폭 안에서 맞춘다
        runs, line_width, _ = _compute_line_runs_cached(line, font_path, font_size, style_key, hung, True)
        lines_data.append((runs, line_width))
        max_width = max(max_width, _compute_line_runs_cached(line, font_path, font_size, style_key, hung)[1])

    return {
        "font_size": font_size,
        "style_key": style_key,
        "line_height": line_height,
        "text_width": max_width,
        "text_height": line_height * len(lines_data),
        "lines_data": tuple(lines_data),
    }


def line_end_hang(text: str, font_path: str, font_size: int, style: TextStyle = None) -> float:
    """가로쓰기 글의 줄 끝 부호가 잰 줄 폭 밖으로 한쪽에 나가는 폭 px (그런 줄이 없으면 0) — 줄 끝 느낌표 앞 간격의
    절반이며, 여러 줄이면 가장 큰 값."""
    if style is None:
        style = DEFAULT_STYLES["standard"]
    style_key = _style_cache_key(style)
    hang = 0.0
    for line in text.split('\n'):
        hang = max(hang, _compute_line_runs_cached(line, font_path, font_size, style_key)[2])
    return hang


def measure_line(text: str, font_path: str, font_size: int, style: TextStyle = None) -> float:
    """한 줄 텍스트의 너비를 측정합니다 (자간 + 평체 + 글리프 폴백 적용)."""
    if style is None:
        style = DEFAULT_STYLES["standard"]
    return _measure_line_cached(text, font_path, font_size, _style_cache_key(style))


def measure_text(text: str, font_path: str, font_size: int, style: TextStyle = None) -> Tuple[float, float]:
    """멀티라인 텍스트의 (width, height)를 측정합니다. 기울임(style.slant)이 있으면 기울어 늘어나는 폭까지 —
    글자마다 기울이므로 줄마다 글자 높이(크기)만큼만 늘어난다."""
    if style is None:
        style = DEFAULT_STYLES["standard"]
    width, height = _measure_text_cached(text, font_path, font_size, _style_cache_key(style))
    if style.slant:
        width += abs(style.slant) * font_size
    return width, height


@functools.lru_cache(maxsize=4096)
def _measure_character_body_cached(text: str, font_path: str, font_size: int, style_key: Tuple) -> Tuple[float, float]:
    normalized_text = replace_unsupported_chars(text, font_path)
    body_widths = []
    body_heights = []

    for char in normalized_text:
        if char.isspace():
            continue
        resolved_path = _resolve_char_font(char, font_path)
        font = _make_font_cached(resolved_path, font_size, style_key)
        glyphs = font.textToGlyphs(char)
        if len(glyphs) == 0:
            continue
        _, bounds = font.getWidthsBounds(glyphs, None)
        for rect in bounds:
            width = float(rect.width())
            height = float(rect.height())
            if width <= 0.0 or height <= 0.0:
                continue
            body_widths.append(width)
            body_heights.append(height)

    if not body_widths or not body_heights:
        return 0.0, 0.0

    return float(np.median(body_widths)), float(np.median(body_heights))


def measure_character_body_size(text: str, font_path: str, font_size: int, style: TextStyle = None) -> Tuple[float, float]:
    if style is None:
        style = DEFAULT_STYLES["standard"]
    return _measure_character_body_cached(text, font_path, font_size, _style_cache_key(style))


def measure_character_body_height_ratio(
    text: str,
    font_path: str,
    font_size: int,
    style: TextStyle = None,
    reference_height: float = 1.0,
) -> float:
    resolved_reference = max(float(reference_height), 1.0)
    _, body_height = measure_character_body_size(text, font_path, font_size, style)
    return body_height / resolved_reference


def _synthetic_width(font_size: float, amount: float) -> float:
    """합성 굵게가 획에 더하는 두께 — skia 기본 합성 굵게와 같은 비율(글자 크기 9px 이하 1/24, 36px 이상 1/32,
    사이는 직선)에 배율을 곱한다."""
    t = min(1.0, max(0.0, (float(font_size) - 9.0) / 27.0))
    return float(font_size) * (1.0 / 24 + (1.0 / 32 - 1.0 / 24) * t) * max(0.0, amount)


def _embolden_width(style: TextStyle, font_size: float) -> float:
    """글자 윤곽에 같은 색으로 덧칠할 획 두께 — 기본이 아닌 배율의 합성 굵게 몫(기본 배율은 글꼴이 그린다)과, 그렇게
    그린 획 폭이 하한(min_stroke_px)에 모자란 몫. 덧칠할 것이 없으면 0."""
    synthetic = _synthetic_width(font_size, style.embolden_amount) if style.embolden else 0.0
    painted = 0.0 if style.embolden_amount == 1.0 else synthetic
    if style.min_stroke_px > 0 and style.stroke_per_em > 0:
        painted += max(0.0, style.min_stroke_px - style.stroke_per_em * float(font_size) - synthetic)
    return painted


@functools.lru_cache(maxsize=4096)
def _loses_strokes_when_bold(font_path: str, glyph: int) -> bool:
    """덧칠과 채우기를 한 번에 하면 제 획이 지워지는 글자인지. 윤곽선의 방향이 뒤섞인 글자는 덧칠한 테두리와 채운 속이
    서로 지워 획 가운데가 빈다."""
    path = skia.Font(_load_typeface(font_path), 100).getPath(glyph)
    if path is None or path.isEmpty():
        return False
    width = 100.0 * config.BOLD_EMBOLDEN_MAX / 32
    box = path.getBounds().makeOutset(width, width)

    def coverage(paint_style):
        surface = skia.Surface(math.ceil(box.width()), math.ceil(box.height()))
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorBLACK)
        canvas.translate(-box.left(), -box.top())
        canvas.drawPath(path, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=paint_style, StrokeWidth=width,
                                         StrokeJoin=skia.Paint.kRound_Join))
        return surface.toarray()[:, :, 0]

    plain, bold = coverage(skia.Paint.kFill_Style), coverage(skia.Paint.kStrokeAndFill_Style)
    return bool(np.any((plain == 255) & (bold < 128)))


_DASHES = "—―─–"


@functools.lru_cache(maxsize=1024)
def _bar_thickness(font_path: str, char: str) -> float:
    """글꼴이 그리는 가로 막대 글자(줄표, ㅡ)의 한가운데 두께 (글자 크기에 견준 비율). 그 글자가 없으면 0."""
    font = skia.Font(_load_typeface(font_path), 100)
    glyph = font.unicharToGlyph(ord(char))
    path = font.getPath(glyph) if glyph else None
    if path is None or path.isEmpty():
        return 0.0
    box = path.computeTightBounds()
    rows = np.arange(box.top(), box.bottom(), 0.1)
    return sum(path.contains(box.centerX(), float(y)) for y in rows) / 1000.0


@functools.lru_cache(maxsize=1024)
def _dash_glyphs(font_path: str) -> dict:
    """글꼴의 줄표 글리프 번호 → 그 두께 (글자 크기에 견준 비율)."""
    font = skia.Font(_load_typeface(font_path), 100)
    return {glyph: _bar_thickness(font_path, char) for char in _DASHES if (glyph := font.unicharToGlyph(ord(char)))}


_NATIVE_ELLIPSIS = re.compile(r"(?<![.\d])\.{3,}(?![.\d])|(?<!・)・{3}(?!・)|[⋯…‥]")
_CENTER_NATIVE_ELLIPSIS = contextvars.ContextVar("center_native_ellipsis", default=False)


@contextlib.contextmanager
def center_native_ellipsis():
    """완성 직전의 검수용 렌더에서만 말줄임표 안의 점을 가운데에 그린다."""
    token = _CENTER_NATIVE_ELLIPSIS.set(True)
    try:
        yield
    finally:
        _CENTER_NATIVE_ELLIPSIS.reset(token)


def _native_ellipsis_shape(left, right, old_height, waist, scale):
    """기존 본획 가로 폭과 높이 이내에서 분리된 점 세 개를 만든다."""
    width = right - left
    radius = min(old_height / 2, width / 8)
    if radius < scale / 2 or width <= 6 * radius:
        return None
    return (left + radius, (left + right) / 2, right - radius), waist, radius


def _native_marks(line, runs, primary_font, font_size, style_key, style, scale):
    spans = tuple(_NATIVE_ELLIPSIS.finditer(line))
    if not spans or style.hollow_body or style.outer_color is not None or style.item_colors:
        return {}
    reference = _make_font_cached(primary_font, font_size, style_key)
    refs = reference.textToGlyphs(_HANGUL_BODY_SAMPLE)
    mid = []
    for glyph in refs:
        if not glyph:
            continue
        path = reference.getPath(glyph)
        if path is not None and not path.isEmpty():
            box = path.computeTightBounds()
            if box.height() > 0:
                mid.append((box.top() + box.bottom()) / 2)
    if not mid:
        return {}
    waist = float(np.median(mid))
    spans_by_run = {}
    at = 0
    for run_i, (font_path, glyphs, positions) in enumerate(runs):
        end = at + len(glyphs)
        sub = line[at:end]
        if len(sub) != len(glyphs):
            return {}
        font = _make_font_cached(font_path, font_size, style_key)
        if tuple(font.textToGlyphs(sub)) != glyphs:
            return {}
        picked = []
        for m in spans:
            if not at <= m.start() < m.end() <= end:
                continue
            i, j = m.start() - at, m.end() - at
            boxes = []
            for glyph, pos in zip(glyphs[i:j], positions[i:j], strict=True):
                path = font.getPath(glyph) if glyph else None
                if path is None or path.isEmpty():
                    break
                box = path.computeTightBounds()
                boxes.append((pos + box.left(), pos + box.right(), box.height(),
                              (box.top() + box.bottom()) / 2))
            if len(boxes) != j - i:
                continue
            shape = _native_ellipsis_shape(min(b[0] for b in boxes), max(b[1] for b in boxes),
                                           max(b[2] for b in boxes), waist, scale)
            if (j-i == 3 or sub[i:j] in ("…", "⋯")) and (
                    shape is not None and abs(float(np.median([b[3] for b in boxes])) - waist) >= scale / 2
                    and shape[0][1] - shape[0][0] > 2 * shape[2] + _embolden_width(style, font_size) + style.stroke_width):
                picked.append((i, j, shape))
            else:
                # 테가 두껍거나 점 수가 다른 경우 글리프 전체를 정수 화소만큼 옮긴다.
                delta = round((waist-float(np.median([b[3] for b in boxes])))/scale)*scale
                if delta:
                    picked.append((i, j, ((), delta, 0)))
        if picked:
            spans_by_run[run_i] = picked
        at = end
    return spans_by_run if at == len(line) else {}


def _paint_line_runs(canvas: skia.Canvas, runs, x_offset: float, baseline_y: float,
                     font_size: int, style_key: Tuple, style: TextStyle, kind: str, markers=None, primary_font=None):
    """한 줄의 모든 런을 stroke 또는 fill 단일 패스로 그립니다.

    primary_font(대사의 글꼴)를 주면 그 글꼴의 가로획보다 가는 줄표를 가로획 두께로 그린다."""
    bolder = _embolden_width(style, font_size)
    bar = 0.0
    if primary_font and not style.hollow_body:
        bar = _bar_thickness(primary_font, "ㅡ") * _make_font_cached(primary_font, font_size, style_key).getSize()
    if kind == "stroke":
        paint = skia.Paint(
            Color=skia.Color(*style.stroke_color),
            AntiAlias=True,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=style.stroke_width + bolder,  # 덧칠한 만큼 테두리도 바깥으로
            StrokeJoin=skia.Paint.kRound_Join,
        )
    elif bolder > 0:
        paint = skia.Paint(Color=skia.Color(*style.color), AntiAlias=True, Style=skia.Paint.kStrokeAndFill_Style,
                           StrokeWidth=bolder, StrokeJoin=skia.Paint.kRound_Join)
    else:
        paint = skia.Paint(Color=skia.Color(*style.color), AntiAlias=True)

    def draw_glyphs(font, placed, y, paint):
        if placed:
            builder = skia.TextBlobBuilder()
            builder.allocRunPosH(font, [glyph for glyph, _ in placed], [x for _, x in placed], y)
            canvas.drawTextBlob(builder.make(), 0, 0, paint)

    for run_i, (font_path, glyphs, x_positions) in enumerate(runs):
        if not glyphs:
            continue
        font = _make_font_cached(font_path, font_size, style_key)
        points = markers.get(run_i) if markers else None
        broken = frozenset(g for g in set(glyphs) if _loses_strokes_when_bold(font_path, g)) if (
            kind == "fill" and (bolder > 0 or font.isEmbolden())) else frozenset()
        thin = {}
        if bar:
            dashes = _dash_glyphs(font_path)
            thin = {g: bar / (dashes[g] * font.getSize()) for g in set(glyphs)
                    if 0 < dashes.get(g, 0.0) * font.getSize() < bar}

        def draw_span(first, last, dy=0):
            placed = [(g, x + x_offset) for g, x in zip(glyphs[first:last], x_positions[first:last], strict=True)]
            for glyph, x in placed if thin else ():
                if glyph in thin:  # 길이는 그대로 두고 위아래로만 두껍게
                    path = font.getPath(glyph)
                    middle = path.computeTightBounds().centerY()
                    path.transform(skia.Matrix.Scale(1, thin[glyph]).preTranslate(0, -middle))
                    path.offset(x, baseline_y + dy + middle)
                    canvas.drawPath(path, paint)
            placed = [p for p in placed if p[0] not in thin]
            draw_glyphs(font, [p for p in placed if p[0] not in broken], baseline_y + dy, paint)
            if broken:
                # 획이 지워지는 글자는 덧칠과 채우기를 따로 그린다
                plain = _make_font_cached(font_path, font_size, _style_cache_key(replace(style, embolden=False)))
                width = bolder + (_synthetic_width(plain.getSize(), 1.0) if font.isEmbolden() else 0.0)
                split = [p for p in placed if p[0] in broken]
                color = skia.Color(*style.color)
                draw_glyphs(plain, split, baseline_y + dy, skia.Paint(
                    Color=color, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                    StrokeJoin=skia.Paint.kRound_Join))
                draw_glyphs(plain, split, baseline_y + dy, skia.Paint(Color=color, AntiAlias=True))

        if not points:
            draw_span(0, len(glyphs))
            continue

        at = 0
        for first, last, (centers, middle, radius) in points:
            draw_span(at, first)
            if not centers:
                draw_span(first, last, middle)
            for center in centers:
                canvas.drawCircle(x_offset + center, baseline_y + middle, radius, paint)
            at = last
        draw_span(at, len(glyphs))


def _item_line_colors(text, items):
    """항목 안에서 더 감긴 줄도 같은 색을 쓰고, 항목 경계가 섞였으면 원래 색을 쓴다."""
    colors = []
    index, used = 0, 0
    for line in text.split("\n"):
        if index >= len(items):
            return ()
        item, fill, rim = items[index]
        source, part = "".join(item.split()), "".join(line.split())
        if not part or not source.startswith(part, used):
            return ()
        colors.append((fill, rim))
        used += len(part)
        if used == len(source):
            index, used = index + 1, 0
    return colors if index == len(items) else ()


def _body_mask(alpha):
    """속 빈 글꼴에서 윤곽 안의 획을 채우고 닫힌 획의 가운데는 비워 둔다."""
    contours, tree = cv2.findContours((alpha >= 128).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return alpha
    mask = np.zeros_like(alpha)
    for i, (_, _, child, parent) in enumerate(tree[0]):
        if parent < 0:
            if child < 0:
                cv2.drawContours(mask, contours, i, 255, cv2.FILLED)
        elif tree[0, parent, 3] < 0:
            cv2.drawContours(mask, contours, i, 255, cv2.FILLED)
        elif tree[0, tree[0, parent, 3], 3] < 0:
            cv2.drawContours(mask, contours, i, 0, cv2.FILLED)
    return mask


def _layered_ink(sheets, style, passes, scale):
    """확대된 획에서 바깥 테, 안쪽 테, 채움 순으로 합성한다. sheets는 {(글자색, 테두리색): 그 색의 줄들만 그린 판} — 모든 줄의 테를
    먼저 두르고 채움을 나중에 얹어, 색이 다른 줄의 테가 옆 줄의 글자를 덮지 않는다."""
    bodies = {}
    for ink, sheet in sheets.items():
        alpha = np.asarray(sheet.getchannel("A"))
        bodies[ink] = _body_mask(alpha) if style.hollow_body else alpha
    image = Image.new("RGBA", next(iter(sheets.values())).size)
    if style.stroke_width and (passes is None or "stroke" in passes or "outer" in passes):
        distances = {ink: cv2.distanceTransform((body < 128).astype(np.uint8), cv2.DIST_L2, 5) for ink, body in bodies.items()}
        radius = style.stroke_width * scale / 2
        if style.outer_color is not None and (passes is None or "outer" in passes):
            for distance in distances.values():
                image.paste((*style.outer_color, 255), mask=Image.fromarray(distance <= radius))
        if passes is None or "stroke" in passes:
            for (_, rim), distance in distances.items():
                image.paste((*rim, 255), mask=Image.fromarray(distance <= radius * style.inner_share))
    if passes is None or "fill" in passes:
        for (fill, _), body in bodies.items():
            image.paste((*fill, 255), mask=Image.fromarray(body))
    return image


def _shrunk(surface, width, height):
    """확대해 그린 판을 (width, height)로 줄인 RGBA 이미지.

    RGBA 이미지를 줄이면 색에 알파를 곱해 줄인 뒤 다시 나눈다. 판의 화소는 이미 알파를 곱한 값이라 그대로 꺼내 줄이고 끝에서 한 번만
    나눈다. 값이 모두 같은 채널은 한 번만 줄인다 — 흰색·검은색 글은 색 채널이 서로 같다."""
    pixels = np.empty((surface.height(), surface.width(), 4), np.uint8)
    info = skia.ImageInfo.Make(surface.width(), surface.height(), skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    if not surface.readPixels(info, pixels, pixels.strides[0], 0, 0):
        raise RuntimeError("글자 층의 화소를 읽지 못했습니다")
    channels, small = cv2.split(pixels), []
    for at, channel in enumerate(channels):
        twin = next((i for i in range(at) if np.array_equal(channels[i], channel)), None)
        small.append(Image.fromarray(channel).resize((width, height), resample=Image.Resampling.LANCZOS)
                     if twin is None else small[twin])
    return Image.merge("RGBa", small).convert("RGBA")


def _render_text_layer(text, font_path, font_size, style, align="center", hung=True, passes=None, lead_offset=(0, 0)):
    """_draw_text_layer의 결과 — 같은 쪽에서 똑같이 그린 층이 있으면 그 사본을 돌려준다."""
    work = _LAYER_WORK.get()
    key = (text, font_path, font_size, tuple(vars(style).values()), align, hung, passes, lead_offset,
           _CENTER_NATIVE_ELLIPSIS.get())
    try:
        drawn = work.get(key) if work is not None else None
    except TypeError:  # 모양에 목록이 든 글은 기억하지 않는다
        work = drawn = None
    if drawn is not None:
        work.move_to_end(key)
        return (drawn[0].copy(), *drawn[1:])
    drawn = _draw_text_layer(text, font_path, font_size, style, align, hung, passes, lead_offset)
    if work is not None:
        work[key] = (drawn[0].copy(), *drawn[1:])
        work.pixels += drawn[1] * drawn[2]
        while work.pixels > _LAYER_WORK_PIXELS:
            _, width, height, _ = work.popitem(last=False)[1]
            work.pixels -= width * height
    return drawn


def _draw_text_layer(
    text: str,
    font_path: str,
    font_size: int,
    style: TextStyle,
    align: str = "center",
    hung: bool = True,
    passes: Optional[Tuple[str, ...]] = None,
    lead_offset=(0, 0),
):
    """텍스트만 들어간 투명 레이어를 생성합니다.

    외곽선이 있으면 모든 줄의 외곽선을 먼저 그리고 본체를 나중에 그려,
    줄 간격이 좁을 때 다음 줄 외곽선이 앞 줄 본체를 깎는 문제를 방지한다.
    hung이 아니면 줄 끝 부호를 줄 폭 밖으로 내밀지 않고 그린다 (_compute_line_runs_cached).
    passes를 주면 그 패스("stroke"·"fill")만 그린다 — 레이어 크기와 글자 자리는 같다.
    """
    oversample = max(1, style.oversample_scale)
    oversampled_style = TextStyle(
        color=style.color,
        letter_spacing=style.letter_spacing * oversample,
        horizontal_scale=style.horizontal_scale,
        line_spacing=style.line_spacing,
        stroke_width=style.stroke_width * oversample,
        stroke_color=style.stroke_color,
        embolden=style.embolden,
        embolden_amount=style.embolden_amount,
        oversample_scale=1,
        slant=style.slant,
        min_stroke_px=style.min_stroke_px * oversample,
        stroke_per_em=style.stroke_per_em,
        ink_gap=style.ink_gap * oversample,
    )
    oversampled_key = _style_cache_key(oversampled_style)
    oversampled_size = font_size * oversample
    layout = _build_text_layout_cached(text, font_path, oversampled_size, oversampled_key, hung)
    # 테두리는 글자 윤곽선 양쪽으로 그려지므로 그 절반만큼 더 비워야 레이어 가장자리에서 잘리지 않는다
    padding = max(4, int(round(font_size * 0.35)), int(np.ceil(style.stroke_width / 2)) + 2)
    layer_width = max(1, int(np.ceil(layout["text_width"] / oversample)) + padding * 2)
    layer_height = max(1, int(np.ceil(layout["text_height"] / oversample)) + padding * 2)

    right, up = lead_offset
    layer_width += right
    layer_height += up
    surfaces = {}

    def surface_of(ink):
        """그 (글자색, 테두리색)의 줄을 그릴 판 — 획을 겹쳐 합성하는 글만 색마다 나눈다 (_layered_ink)."""
        if ink not in surfaces:
            surfaces[ink] = skia.Surface(layer_width * oversample, layer_height * oversample)
            surfaces[ink].getCanvas().clear(skia.ColorTRANSPARENT)
        return surfaces[ink]

    start_x = padding * oversample
    start_y = padding * oversample
    max_width = layout["text_width"]

    colors = _item_line_colors(text, style.item_colors) if style.item_colors else ()
    paint_passes = passes or (("stroke", "fill") if oversampled_style.stroke_width > 0 else ("fill",))
    layered = style.hollow_body or style.outer_color is not None
    base = tuple(style.color), tuple(style.stroke_color)
    if layered:
        paint_passes = ("fill",)
    markers = ()
    if _CENTER_NATIVE_ELLIPSIS.get() and not layered and not style.item_colors:
        markers = tuple(_native_marks(line, runs, font_path, layout["font_size"], layout["style_key"],
                                      oversampled_style, oversample)
                        for line, (runs, _) in zip(text.split("\n"), layout["lines_data"], strict=True))
    for kind in paint_passes:
        for line_index, (runs, line_width) in enumerate(layout["lines_data"]):
            if not runs:
                continue
            if align == "left":
                x_offset = start_x
            elif align == "right":
                x_offset = start_x + (max_width - line_width)
            else:
                x_offset = start_x + (max_width - line_width) / 2

            baseline_y = start_y + layout["line_height"] * (line_index + 0.82)
            if line_index == 0:
                x_offset += right * oversample
            else:
                baseline_y += up * oversample
            paint_style = oversampled_style
            if colors and colors[line_index][0] is not None:
                fill, rim = colors[line_index]
                paint_style = replace(paint_style, color=fill, stroke_color=rim)
            ink = (tuple(paint_style.color), tuple(paint_style.stroke_color)) if layered else base
            _paint_line_runs(
                surface_of(ink).getCanvas(), runs, x_offset, baseline_y,
                layout["font_size"], layout["style_key"], paint_style, kind,
                markers[line_index] if markers else None, font_path,
            )

    if not surfaces:  # 그릴 글자가 없는 글
        surface_of(base)
    if oversample > 1 and not layered:
        return _shrunk(surfaces[base], layer_width, layer_height), layer_width, layer_height, padding
    # 글자 층의 기본 채널 차례는 기기마다 다르다 — 빨강·파랑이 바뀌지 않게 차례를 정해서 받는다
    sheets = {ink: Image.fromarray(surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType), mode="RGBA")
              for ink, surface in surfaces.items()}
    snapshot = _layered_ink(sheets, style, passes, oversample) if layered else sheets[base]
    if oversample > 1:
        snapshot = snapshot.resize((layer_width, layer_height), resample=Image.Resampling.LANCZOS)

    return snapshot, layer_width, layer_height, padding

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
render_text_layer = _render_text_layer


def compose_text_layer(
    text: str,
    center_x: float,
    center_y: float,
    font_path: str,
    font_size: int,
    style: TextStyle = None,
    align: str = 'center',
    anchor: str = 'mm',
    hung: bool = True,
    lead_offset=(0, 0),
):
    """가로쓰기 텍스트를 투명 레이어로 그린다. 페이지 이미지에는 합성하지 않는다.

    (center_x, center_y)는 anchor가 가리키는 기준점이다. 식자 검수(typeset_qa)가
    합성 전에 이 레이어로 실제 잉크 범위를 재고, 확정된 레이어를 그대로 합성한다.
    hung이 아니면 줄 끝 부호를 줄 폭 밖으로 내밀지 않고 그린다 — 레이어 크기와 붙일 자리는 같다.

    반환값:
        (RGBA 레이어, 붙일 x, 붙일 y, bbox) — bbox는 측정 기준 (x1, y1, x2, y2)
    """
    if style is None:
        style = DEFAULT_STYLES["standard"]
    text_width, text_height = measure_text(text, font_path, font_size, style)

    # 앵커 기준 좌표 → 좌상단 좌표 변환
    if 'l' in anchor:
        start_x = center_x
    elif 'r' in anchor:
        start_x = center_x - text_width
    else:  # 'm' 또는 가운데 기준
        start_x = center_x - text_width / 2

    if anchor.endswith('t') or anchor[0] == 't':
        start_y = center_y
    elif anchor.endswith('b') or anchor[0] == 'b':
        start_y = center_y - text_height
    else:  # 'm'
        start_y = center_y - text_height / 2
    text_layer, _, _, padding = _render_text_layer(text, font_path, font_size, style, align, hung,
                                                   lead_offset=lead_offset)
    right, up = lead_offset
    paste_x = int(round(start_x)) - padding
    paste_y = int(round(start_y)) - padding - up
    bbox = (int(start_x), int(start_y) - up, int(start_x + text_width) + right, int(start_y + text_height))
    return text_layer, paste_x, paste_y, bbox


def _tokenize_vertical_text(text: str) -> list:
    """텍스트를 세로쓰기의 글자 칸으로 나눈다.

    연속된 느낌표·물음표는 한 칸에 가로로 함께 놓고, 나머지는 글자마다 별도 칸을 만든다.
    """
    if not text:
        return []
    return re.findall(r'[!?]+|.', text, flags=re.DOTALL)


def _corner_quotes(match):
    inner = next(filter(None, match.groups()))
    left, right = "『』" if "「" in inner else "「」"
    return left + inner + right


def _vertical_forms(text: str) -> str:
    """세로 단을 짤 꼴 — 글자 칸의 오른쪽 위에 놓을 쉼표·마침표는 전각 꼴로, 짝이 맞는 따옴표는 낫표로 바꾼다. 글자 수는 그대로다."""
    text = text.replace("，", ",").replace("．", ".")
    for quotes in _VERTICAL_QUOTES:
        text = quotes.sub(_corner_quotes, text)
    return _VERTICAL_PERIOD.sub("．", _VERTICAL_COMMA.sub("，", text))


@contextlib.contextmanager
def full_cell_marks():
    """이 안에서 재는 세로 글은 쉼표·마침표·낫표가 글자 한 칸을 다 쓴다. 말풍선 밖 글을 세로로 쓸지 고를 때의 잣대다 — 넘쳐도 되는
    자리라, 부호 칸을 줄여 얻는 크기로는 세로를 고르지 않는다. 그릴 글을 맞출 때는 쓰지 않는다."""
    token = _FULL_CELL_MARKS.set(True)
    try:
        yield
    finally:
        _FULL_CELL_MARKS.reset(token)


_VERTICAL_CENTERED_ELLIPSES = frozenset("…⋯⋮︙‥")


def _vertical_ellipsis_slots(column):
    """단 안의 말줄임 기호와 연속된 세 개 이상 점의 슬롯만 찾는다."""
    found = set()
    start = 0
    while start < len(column):
        token = column[start][0]
        if token in _VERTICAL_CENTERED_ELLIPSES:
            found.add(start)
        if token != ".":
            start += 1
            continue
        end = start + 1
        while end < len(column) and column[end][0] == ".":
            end += 1
        if end - start >= 3:
            found.update(range(start, end))
        start = end
    return found


def _center_vertical_ellipsis_x(layers, col_center_x, col_w, paste_x):
    """회전한 본획의 중심을 열에 맞추고 본획과 테를 한 번에 움직인다."""
    alpha = layers[-1].getchannel("A")
    painted = alpha.getbbox()
    strong = alpha.point(lambda a: 255 if a >= 128 else 0).getbbox()
    if not painted or not strong:
        return paste_x
    middle = (painted[0] + painted[2]) / 2.0
    strong_middle = (strong[0] + strong[2]) / 2.0
    if abs(middle - strong_middle) > 1.0:
        return paste_x
    moved = int(round(col_center_x - middle))
    if abs(moved + middle - col_center_x) >= abs(paste_x + middle - col_center_x):
        return paste_x
    # 원래 열 폭을 넘어가는 테는 건드리지 않는다.
    left = int(math.floor(col_center_x - col_w / 2.0))
    right = int(math.ceil(col_center_x + col_w / 2.0))
    for layer in layers:
        bounds = layer.getchannel("A").getbbox()
        if bounds and (moved + bounds[0] < left or moved + bounds[2] > right):
            return paste_x
    return moved


def _should_rotate_token(token: str) -> bool:
    return len(token) == 1 and token in VERTICAL_ROTATE_CHARS


def _vertical_token_size(token: str, font_path: str, font_size: int, style: TextStyle) -> Tuple[float, float, bool]:
    """세로 슬롯 하나의 (width, height, rotate)를 계산합니다. 공백은 갭으로 처리."""
    if token.isspace():
        return 0.0, font_size * _VERTICAL_SPACE_RATIO, False
    w, h = measure_text(token, font_path, font_size, style)
    if token in _VERTICAL_OPENERS or token in _VERTICAL_CLOSERS:
        return h, font_size * _VERTICAL_ADVANCE if _FULL_CELL_MARKS.get() else min(w, font_size * _VERTICAL_BRACKET_ADVANCE), True
    if _should_rotate_token(token):
        return h, w, True
    if token in VERTICAL_CORNER_MARKS:
        # 폭은 단 폭에 넣지 않는다 (전각 부호가 한글보다 넓은 글꼴에서도 단이 넓어지지 않게)
        return 0.0, font_size * (_VERTICAL_ADVANCE if _FULL_CELL_MARKS.get() else _VERTICAL_MARK_ADVANCE), False
    # 세로 글자 한 칸은 행간(line_spacing)이 아니라 글자 크기의 _VERTICAL_ADVANCE배 — 행간을 쓰면 글자 사이가 벌어진다
    return w, min(h, font_size * _VERTICAL_ADVANCE), False


def _vertical_inputs(text, font_path, font_size, style):
    local = _VERTICAL_WORK.get()
    if local is None:
        return (_tokenize_vertical_text(_vertical_forms(p)) for p in text.split('\n')), None
    words, sizes = local
    if type(text) is str and len(text) <= 1024:
        paragraphs = words.get(text)
        if paragraphs is None:
            paragraphs = tuple(tuple(_tokenize_vertical_text(_vertical_forms(p))) for p in text.split('\n'))
            if len(words) < 192:
                words[text] = paragraphs
    else:
        paragraphs = (_tokenize_vertical_text(_vertical_forms(p)) for p in text.split('\n'))
    slots = None
    if type(font_path) is str and type(font_size) is int and type(style) is TextStyle:
        key = font_path, font_size, _style_cache_key(style), _FULL_CELL_MARKS.get()
        try:
            slots = sizes.get(key)
            if slots is None and len(sizes) < 192:
                slots = sizes.setdefault(key, {})
        except TypeError:
            pass
    return paragraphs, slots


def _vertical_slot(token, font_path, font_size, style, slots):
    if slots is None:
        return _vertical_token_size(token, font_path, font_size, style)
    value = slots.get(token)
    if value is None:
        value = _vertical_token_size(token, font_path, font_size, style)
        if len(slots) < 96:
            slots[token] = value
    return value


def _layout_vertical_columns(text: str, font_path: str, font_size: int, style: TextStyle):
    """세로쓰기 단(컬럼) 레이아웃 — (단 목록, 단별 폭, 단별 높이, 단 사이 간격). 각 단은 (토큰, 폭, 높이, 회전 여부)의 목록이다.

    세로 글은 한 단이다. 자리에 안 들어가면 부르는 쪽이 크기를 줄이거나 가로로 쓴다 — 줄바꿈이 든 글(번역 고치기에서
    나눈 줄)만 그 자리에서 단을 나눠 오른쪽에서 왼쪽으로 놓는다 (renderer가 처리)."""
    paragraphs, slots = _vertical_inputs(text, font_path, font_size, style)
    columns = [[(token, *_vertical_slot(token, font_path, font_size, style, slots)) for token in tokens]
               for tokens in paragraphs if tokens]
    col_widths = [max((w for _, w, _, _ in col if w > 0), default=font_size) for col in columns]
    col_heights = [sum(h for _, _, h, _ in col) for col in columns]
    return columns, col_widths, col_heights, font_size * _VERTICAL_COLUMN_GAP_RATIO

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
layout_vertical_columns = _layout_vertical_columns


def measure_vertical_text(text: str, font_path: str, font_size: int, style: TextStyle = None) -> Tuple[float, float]:
    """세로쓰기 블록의 (width, height)를 측정합니다. 쓸 글자가 없으면 (0, 0)."""
    columns, col_widths, col_heights, gap = _layout_vertical_columns(
        text, font_path, font_size, style or DEFAULT_STYLES["standard"])
    if not columns:
        return 0.0, 0.0
    return sum(col_widths) + gap * (len(columns) - 1), max(col_heights)


def compose_vertical_text_layer(
    text: str,
    center_x: float,
    center_y: float,
    font_path: str,
    font_size: int,
    style: TextStyle = None,
    angle: float = 0.0,
    stop=None,
):
    """세로쓰기 블록 전체를 하나의 투명 레이어로 그린다. 페이지 이미지에는 합성하지 않는다.

    단은 오른쪽에서 왼쪽으로, 위를 맞춰 놓고 블록 가운데를 (center_x, center_y)에 둔다. 글자 슬롯마다
    레이어를 그려 정수 좌표에 놓고 한 장으로 합친다 (회전 대상 글자는 시계 방향 90도로 돌린다).
    외곽선이 있으면 슬롯마다 외곽선과 본체를 따로 그려 모든 외곽선을 먼저 놓고 본체를 그 위에 놓는다 — 슬롯을
    통째로 차례로 놓으면 다음 슬롯의 외곽선이 앞 슬롯의 본체를 깎는다.
    angle(°, 양수 = 반시계)을 주면 블록 가운데를 축으로 블록째 돌린다 — 그때 bbox는 돌린 레이어 전체 사각형.
    stop(레이어, 붙일 x, 붙일 y)을 주면 슬롯을 놓을 때마다 물어보고, 참이면 남은 슬롯을 그리지 않고 None을 돌려준다.

    반환값:
        (RGBA 레이어 또는 None, 붙일 x, 붙일 y, bbox)
    """
    if style is None:
        style = DEFAULT_STYLES["standard"]

    columns, col_widths, col_heights, gap = _layout_vertical_columns(text, font_path, font_size, style)
    if not columns:
        cx, cy = int(center_x), int(center_y)
        return None, cx, cy, (cx, cy, cx, cy)

    total_w = sum(col_widths) + gap * (len(columns) - 1)
    total_h = max(col_heights)
    top_y = center_y - total_h / 2.0
    cursor_right = center_x + total_w / 2.0

    kinds = (("stroke",), ("fill",)) if style.stroke_width > 0 else (("fill",),)
    if style.outer_color is not None and style.stroke_width > 0:
        kinds = (("outer",), *kinds)
    pieces_by_pass = [[] for _ in kinds]
    for col, col_w in zip(columns, col_widths):
        col_center_x = cursor_right - col_w / 2.0
        cur_y = top_y
        align_marks = not style.hollow_body and (not angle or _CENTER_NATIVE_ELLIPSIS.get())
        centered = _vertical_ellipsis_slots(col) if align_marks else set()
        for slot_index, (token, slot_w, slot_h, rotate) in enumerate(col):
            if token.isspace():
                cur_y += slot_h
                continue
            glyphs = _CORNER_MARK_GLYPHS.get(token, token)
            layers = [_render_text_layer(glyphs, font_path, font_size, style, align="center", passes=kind)[0]
                      for kind in kinds]
            if rotate:
                layers = [layer.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC) for layer in layers]
            body = layers[-1]
            paste_x = int(round(col_center_x - body.width / 2))
            paste_y = int(round(cur_y + slot_h / 2 - body.height / 2))
            painted = body.getchannel("A").getbbox() if token in VERTICAL_CORNER_MARKS else None
            if painted:
                # 본체가 칠해진 범위로 맞춘다 — 부호 글리프가 제 칸 어디에 그려져 있든, 외곽선이 얼마나 두껍든 같은 자리에 온다
                paste_x = int(round(col_center_x + _VERTICAL_MARK_SHIFT * col_w - (painted[0] + painted[2]) / 2))
                paste_y = int(round(cur_y + _VERTICAL_MARK_TOP * font_size - painted[1]))
            elif token in _VERTICAL_OPENERS or token in _VERTICAL_CLOSERS:
                # 줄어든 칸만큼 글리프의 빈 쪽을 바깥으로 내보낸다
                spare = max(0.0, measure_text(token, font_path, font_size, style)[0] - slot_h) / 2
                paste_y += int(round(-spare if token in _VERTICAL_OPENERS else spare))
            elif slot_index in centered:
                paste_x = _center_vertical_ellipsis_x(layers, col_center_x, col_w, paste_x)
                if _CENTER_NATIVE_ELLIPSIS.get():
                    bounds = body.getchannel("A").getbbox()
                    if bounds:
                        paste_y = round(cur_y + (slot_h-bounds[1]-bounds[3])/2)
            if stop and any(stop(layer, paste_x, paste_y) for layer in layers):
                return None
            for pieces, layer in zip(pieces_by_pass, layers, strict=True):
                pieces.append((layer, paste_x, paste_y))
            cur_y += slot_h
        cursor_right -= col_w + gap
    pieces = [piece for group in pieces_by_pass for piece in group]

    x1 = int(round(center_x - total_w / 2))
    y1 = int(round(top_y))
    x2 = int(round(center_x + total_w / 2))
    y2 = int(round(top_y + total_h))
    bbox = (x1, y1, x2, y2)
    if not pieces:
        return None, x1, y1, bbox

    origin_x = min(px for _, px, _ in pieces)
    origin_y = min(py for _, _, py in pieces)
    end_x = max(px + layer.width for layer, px, _ in pieces)
    end_y = max(py + layer.height for layer, _, py in pieces)
    canvas = Image.new("RGBA", (max(1, end_x - origin_x), max(1, end_y - origin_y)), (0, 0, 0, 0))
    for layer, px, py in pieces:
        canvas.alpha_composite(layer, dest=(px - origin_x, py - origin_y))
    if angle:
        # 블록 가운데가 레이어 가운데에 오게 넓힌 뒤 돌린다 — 돌린 레이어의 가운데가 그대로 블록 가운데다
        half_w = int(math.ceil(max(center_x - origin_x, end_x - center_x)))
        half_h = int(math.ceil(max(center_y - origin_y, end_y - center_y)))
        centered = Image.new("RGBA", (2 * half_w, 2 * half_h), (0, 0, 0, 0))
        centered.alpha_composite(canvas, dest=(int(round(half_w - (center_x - origin_x))),
                                               int(round(half_h - (center_y - origin_y)))))
        rotated = centered.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        paste_x = int(center_x - rotated.width / 2)
        paste_y = int(center_y - rotated.height / 2)
        return rotated, paste_x, paste_y, (paste_x, paste_y, paste_x + rotated.width, paste_y + rotated.height)
    return canvas, origin_x, origin_y, bbox


def compose_rotated_text_layer(
    text: str,
    center_x: float,
    center_y: float,
    angle: float,
    font_path: str,
    font_size: int,
    style: TextStyle = None,
    align: str = 'center',
    hung: bool = True,
):
    """회전 텍스트를 투명 레이어로 그린다. 페이지 이미지에는 합성하지 않는다.
    hung이 아니면 줄 끝 부호를 줄 폭 밖으로 내밀지 않고 그린다 — 레이어 크기와 붙일 자리는 같다.

    반환값:
        (RGBA 레이어, 붙일 x, 붙일 y, bbox) — bbox는 회전 레이어 전체 사각형
    """
    if style is None:
        style = DEFAULT_STYLES["standard"]
    text_layer, text_w, text_h, _ = _render_text_layer(text, font_path, font_size, style, align, hung)
    rotated = text_layer.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    paste_x = int(center_x - rotated.width / 2)
    paste_y = int(center_y - rotated.height / 2)
    bbox = (paste_x, paste_y, paste_x + rotated.width, paste_y + rotated.height)
    return rotated, paste_x, paste_y, bbox
