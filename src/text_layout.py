"""번역문의 글꼴 스타일·목표 영역·방향·정렬을 정하고 렌더 계획을 만든다.

말풍선과 말풍선 밖 글자의 스타일을 선택하고, 줄바꿈·글자 크기는 text_wrapping과 text_fitting으로 구한다.
말풍선 방향은 page_drawer가 가로·세로 계획을 bubble_vertical_rescue로 비교해 선택한다.
말풍선 밖 글자도 가로가 기본이며, 세로로 길쭉한 상자의 글만 가로 계획이 안 될 때 한 단 세로로 쓴다. 칸 경계·붙음 방향·겹침을
반영해 배치한다.
결과는 렌더러가 사용하는 TextRenderPlan이다.
"""
import logging
import math
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Optional

import cv2
import numpy as np

from src import config
from src.text_fitting import (
    FitRequest,
    find_best_fit_font,
    fits_target,
    find_best_fit_font_vertical,
    get_char_ratio_target,
    rank_wraps_for_size,
    score_wrap_for_size,
    seam_wrap_for_size,
    select_wrap_for_size,
)
from src.text_renderer import (
    DEFAULT_STYLES, FREEFORM_STYLE, TextStyle, full_cell_marks, measure_text, measure_vertical_text,
)
from src.text_wrapping import (
    TALL_BUBBLE_MIN_CHARS, TALL_BUBBLE_RATIO, count_midword_breaks, subject_down_rewraps, text_density, visible_len,
    whole_word_rewraps,
)
from src.utils import rects_intersect
from src.font_strokes import with_font_stroke_floor, synthetic_bold_amount

logger = logging.getLogger(__name__)

# 사용자 설정과 구분되는 내부 배치 기준.
_VERTICAL_TOLERANCE_RATIO = 0.05
_FREEFORM_MAX_WIDTH_RATIO = 1.1
_FREEFORM_END_MARGIN = 0.35  # 해설 상자 좌우 끝에 붙지 않게
# 가로가 세로의 이 배 이상인 말풍선 밖 상자의 가로 글은 원래 상자 가운데에 놓는다 (place_freeform_plan)
_WIDE_FREEFORM_ASPECT = 2.0
# 말풍선 밖 글자도 가로가 기본이다. 세로로 길쭉한 상자(세로 ÷ 가로가 _COLUMN_ASPECT 이상 — 원문이 세로 한 단이던 자리)의 글은
# 가로로 맞춰 원래 단 안에서 놓을 자리를 찾고(_settle_block), 그 가로 계획이 안 될 때만 한 단 세로로 쓴다(_upright_column).
# 여러 줄이 되거나 원래 상자 밖으로 퍼지는 것만으로는 세로로 바꾸지 않는다
_COLUMN_ASPECT = 1.5
# 가로로는 안 되는 글 — 낱말 중간에서 _COLUMN_MIN_BREAKS번 이상 끊기거나, 단 안 어디에 놓아도 다른 글·말풍선에 닿거나 쪽
# 밖으로 나가는 글, 나란히 선 한 묶음의 다른 단이 세로로 쓰이는 글 — 은 세로가 가로 크기의 이 배 이상일 때 세로로 쓴다
_COLUMN_MIN_BREAKS = 2
_COLUMN_FAIL_RATIO = 0.6
# 가로가 세로의 이 배 미만이면 세로로 쓴다 — 칸 벽·옆 글에 막혀 가로로는 글씨가 눈에 띄게 작아지는 자리다
_COLUMN_SIZE_RATIO = 0.8
# 짧은 말이 가로로는 한 줄에 안 들어가 갈렸을 때(short_word_split)는 세로가 가로 크기의 이 배 이상이면 세로로 쓴다
_COLUMN_SHORT_WORD_RATIO = 0.85
# 가로가 이 줄 수 이상으로 쌓이는데 세로 한 단이 가로 크기 이상으로 들어가면 세로로 쓴다 — 한 줄로 쓰게 만든 긴 띠다
_COLUMN_STACK_LINES = 5
# 가로 덩어리와 옆 글 사이에 남길 틈 (글자 크기의 배) — 옆의 말풍선 밖 글도 가로로 퍼질 수 있어 사이 빈틈을 반씩 쓴다
_BLOCK_GAP_EM = 0.5
# 옆 상자와 세로로 겹치는 높이가 글자 크기의 이 배(나란한 단끼리는 짧은 단 높이의 이 배)를 넘어야 옆에 있는 것으로 친다
_BESIDE_MIN_SHARE = 0.25
# 가로 덩어리가 덮는 그림은 덩어리가 원래 상자 밖에서 덮는 곳 가운데, 같은 높이의 상자 안 바탕(글자를 지운 자리)과 밝기가
# _ART_LUMA_GAP 넘게 다른 화소의 몫으로 잰다 (_art_share). 망점이 뭉개지게 글자 크기의 _ART_BLUR_EM배(_ART_BLUR_MIN_PX 이상)
# 폭으로 흐린 뒤 재므로, 같은 톤이 옆으로 이어지는 자리는 0에 가깝고 흰 종이 곁의 인물·제목 글자·효과음은 높다. 덮는 곳이
# 덩어리 넓이의 _ART_MIN_AREA배에 못 미치면 재지 않는다. 그 몫이 _ART_CLEAN을 넘으면 세로가 가로 크기 이상일 때, _ART_HEAVY를
# 넘으면 세로가 가로 크기의 _COLUMN_ART_RATIO배 이상일 때 세로로 쓴다. 낱말 하나씩 _COLUMN_TOWER_LINES줄 이상으로 높이 쌓인
# 가로 덩어리가 덮는 곳의 _ART_COVERED 넘게가 그림이면(바깥 여백의 긴 글이 옆 칸의 그림 위로 퍼진 꼴) 세로가 가로 크기의
# _COLUMN_COVERED_RATIO배 이상일 때 세로로 쓴다 — 그런 덩어리는 가로로 쓴 것이 아니라 낱말을 세로로 늘어놓은 것이다
_ART_LUMA_GAP = 40.0
_ART_BLUR_EM = 0.125
_ART_BLUR_MIN_PX = 2.0
_ART_MIN_AREA = 0.08
_ART_CLEAN = 0.10
_ART_HEAVY = 0.25
_ART_COVERED = 0.5
_COLUMN_ART_RATIO = 0.75
_COLUMN_COVERED_RATIO = 0.5
_COLUMN_TOWER_LINES = 8
# 가로 덩어리를 단 안에서 내려 보는 간격 (글자 크기의 배, _SLIDE_MIN_STEP_PX 이상). 그림을 피해 내릴 자리는 덩어리 둘레로 글자
# 크기의 _SLIDE_PAD_EM배까지 그림이 없는 곳만이다 — 인물의 흰 살갗·옷 속은 바탕과 밝기가 같아도 둘레에 선이 있다
_SLIDE_STEP_EM = 0.25
_SLIDE_MIN_STEP_PX = 4.0
_SLIDE_PAD_EM = 0.5
_DEFAULT_TEXT_OVERSAMPLE = 2
_SMALL_TEXT_OVERSAMPLE = 3


@dataclass(frozen=True)
class TextRenderPlan:
    text: str
    font_path: str
    font_size: int
    style: TextStyle
    center_x: float
    center_y: float
    angle: float = 0.0
    align: str = "center"
    anchor: str = "mm"
    vertical: bool = False
    # 세로쓰기 단 나눔 기준 높이 — 피팅과 렌더링이 같은 값을 써야 배치가 일치한다.
    # (말풍선 세로쓰기는 한 단 — 여러 단은 말풍선 밖 긴 세로 캡션만 vertical_columns로 쓴다)
    vertical_column_height: Optional[float] = None
    initial_bbox: Optional[tuple] = None
    # 세로쓰기 단 수 — 1이 기본(세로는 한 단). 말풍선 밖 긴 세로 캡션을 살릴 때만 원문처럼 여러 단 (page_drawer)
    vertical_columns: int = 1


class Attachment(StrEnum):
    """말풍선 밖 글 덩어리를 붙여 놓는 쪽."""
    LEFT = 'left'
    RIGHT = 'right'
    NONE = 'none'


@dataclass(frozen=True)
class FreeformGeometry:
    """프리텍스트의 목표 영역과 붙는 쪽 (resolve_freeform_geometry).

    초기 계획과 식자 검수가 같은 목표 영역·붙는 쪽으로 줄바꿈·크기 대안을 배치할 때 사용한다.
    """
    target_width: float
    target_height: float
    attachment: Attachment  # 글 덩어리를 붙여 놓는 쪽 — 그쪽 끝은 원문 상자 끝에 두고 반대쪽으로만 넓힌다
    flush: bool = False  # 줄도 붙은 쪽 끝에 맞춰 쓴다 (칸 벽·채팅 한 줄) — 아니면 덩어리 안에서 가운데 정렬
    wall_gap: Optional[tuple] = None  # 원문 상자 왼쪽·오른쪽 끝에서 칸 테두리까지 빈 픽셀 (잴 그림이 없으면 None)
    screen_row: bool = False  # 화면 글줄 묶음(채팅 목록 등)에 든 줄 — 가로로 긴 상자여도 가운데로 옮기지 않는다
    max_width: Optional[float] = None  # 자리를 넓혀도 되는 가장 넓은 폭 (FreeformFit.widen_max·칸 테두리) — None이면 넓히지 않는다
    # 가운데에 놓고는 자리가 모자랄 때 대신 써 볼 자리 — 좁은 쪽에 붙여 넓은 쪽으로만 넓힌다 (_fit_freeform이 고른다)
    one_sided: Optional["FreeformGeometry"] = None
    # 세로로 쓰는 단이 놓일 수 있는 (위 끝, 아래 끝) — 칸 벽이나 쪽 끝이 가까워 원래 상자를 위아래로 똑같이 넘길 수 없을 때만
    # (_column_span). None이면 원래 상자 가운데에 놓고 위아래로 똑같이 넘긴다
    column_span: Optional[tuple] = None
    # 세로로 길쭉한 상자에 놓는 가로 덩어리를 원래 단의 위 끝에서 아래로 내리는 폭 (_settle_block) — 검수가 줄바꿈·크기 대안을
    # 다시 놓을 때도 같은 자리에서 시작한다
    drop: float = 0.0


@dataclass(frozen=True)
class FreeformFit:
    """말풍선 밖 가로 글이 원래 자리에 원문 크기로 안 들어갈 때의 설정 (config.FREEFORM_FIT_MODES) — 먼저 할 일, 먼저 줄일 때
    줄일 수 있는 한도(원문 크기의 %), 자리를 넓힐 수 있는 한도(원래 상자 폭의 배)."""
    mode: str
    shrink_min: int
    widen_max: float

    @classmethod
    def from_config(cls) -> "FreeformFit":
        return cls(config.FREEFORM_FIT_MODE, int(config.FREEFORM_SHRINK_MIN), float(config.FREEFORM_WIDEN_MAX))

    def goal_size(self, source_size) -> int:
        """자리를 넓히지 않고 줄여도 되는 가장 작은 크기 — 이보다 작아져야 들어가면 자리를 넓힌다."""
        ratio = 1.0 if self.mode == "widen" else self.shrink_min / 100.0
        return max(1, math.ceil(float(source_size) * ratio - 1e-6))


_DIALOGUE_WIDTH_STYLES = ("standard", "semibold", "shouting")


def base_bubble_style(font_style):
    """말풍선 대사의 기본 글자 모양 — 평범한·중간 굵기·굵은 대사는 설정의 장평(DIALOGUE_WIDTH %)을 쓴다."""
    style = DEFAULT_STYLES.get(font_style, DEFAULT_STYLES["standard"])
    if font_style in _DIALOGUE_WIDTH_STYLES:
        style = replace(style, horizontal_scale=int(config.DIALOGUE_WIDTH) / 100.0)
    return style


def resolve_bubble_style(element, bubble_box, target_width, target_height, font_path=None):
    """말풍선 글의 모양. font_path(그 글을 그릴 글꼴)를 주면 획 폭 하한을 싣는다."""
    base_style = base_bubble_style(element.font_style)
    bubble_width = max(1, bubble_box[2] - bubble_box[0])
    bubble_height = max(1, bubble_box[3] - bubble_box[1])
    bubble_ratio = bubble_height / bubble_width
    density = text_density(element.translated_text)

    style = replace(base_style, oversample_scale=max(base_style.oversample_scale, _DEFAULT_TEXT_OVERSAMPLE))
    target_scale = style.horizontal_scale
    target_letter_spacing = style.letter_spacing
    target_line_spacing = style.line_spacing
    synthetic = synthetic_bold_amount(element.font_style, getattr(element, "stroke_gain", None))
    amount = 1.0 if synthetic is None else synthetic
    embolden = style.embolden if synthetic is None else synthetic > 0
    oversample = style.oversample_scale

    if bubble_ratio >= TALL_BUBBLE_RATIO and density >= TALL_BUBBLE_MIN_CHARS:
        target_scale = min(target_scale, 0.90)
        target_letter_spacing = min(target_letter_spacing, -0.8)
        target_line_spacing = max(target_line_spacing, 1.22)
        oversample = max(oversample, _DEFAULT_TEXT_OVERSAMPLE)

    # 좁은 말풍선·작은 글자는 자간·행간만 넉넉히 잡는다 — 장평은 설정한 값 그대로
    if min(target_width, target_height) <= 70 or element.font_size <= config.MIN_READABLE_TEXT_SIZE:
        target_letter_spacing = max(target_letter_spacing, -0.25)
        target_line_spacing = max(target_line_spacing, 1.16)
        oversample = max(oversample, _SMALL_TEXT_OVERSAMPLE)

    return with_font_stroke_floor(replace(
        style,
        horizontal_scale=target_scale,
        letter_spacing=target_letter_spacing,
        line_spacing=target_line_spacing,
        embolden=embolden,
        embolden_amount=amount if embolden else 1.0,
        oversample_scale=oversample,
    ), font_path)


_LOOK_MAX_OUTLINE_PX = 8        # 원문 외곽선을 따라 그릴 최대 두께 (글자 바깥으로 보이는 폭)
_LOOK_MAX_OUTLINE_RATIO = 0.12  # 글자 크기 대비 최대 두께 — 두꺼우면 말줄임표가 뭉치고 스티커처럼 보인다


# 원문 글자색 따르기 — 한 가지 색으로 칠한 글(look["tint"], font_attributes.measure_text_tint)은 몸통을 그 색으로 그린다.
# 테두리는 몸통이 글자 둘레보다 어두우면 흰색, 밝으면 검은색 — 글자를 둘레에서 떼어 주는 쪽이다. 원문에서 외곽선을 확인한
# 글은 흑백 실측이 정한 테두리색이 몸통색과 밝기 차 _TINT_RIM_CONTRAST 이상일 때 그 색을 그대로 둔다
_TINT_RIM_CONTRAST = 25.0


def color_lightness(color) -> float:
    """색의 밝기 0(검정)~100(흰색)."""
    r, g, b = (float(v) for v in color[:3])
    return (0.299 * r + 0.587 * g + 0.114 * b) / 2.55


def apply_text_look(style, look, freeform, font_size=None, stroke_px=None):
    """원문 글자 모양 실측(look)을 스타일에 반영한다. 반영할 게 없으면 None — 부르는 쪽이 기본 규칙을 쓴다.

    흑백 실측(_shade_look)을 먼저 반영하고, 한 가지 색으로 칠한 글이면 그 위에 몸통색과 테두리색을 정한다.
    """
    shaded = _shade_look(style, look, freeform, font_size, stroke_px)
    tint = (look or {}).get("tint")
    if not tint:
        return shaded
    rim = (255, 255, 255) if tint["lightness"] < tint["ground"] else (0, 0, 0)
    if (shaded is not None and look.get("outline")
            and abs(tint["lightness"] - color_lightness(shaded.stroke_color)) >= _TINT_RIM_CONTRAST):
        rim = tuple(int(v) for v in shaded.stroke_color[:3])
    return replace(shaded or style, color=tuple(int(v) for v in tint["rgb"]), stroke_color=rim)


def _shade_look(style, look, freeform, font_size, stroke_px):
    """흑백 실측을 반영한 모양, 반영할 게 없으면 None.

    흰 글자면 글자색과 테두리색을 맞바꾸고, 원문에 외곽선이 있으면 그 두께로 두른다(skia 테두리는 윤곽선 양쪽에
    그려지므로 두 배). 검은 글자에 외곽선이 없는 말풍선 글자는 그대로 둔다. 극성을 '글자 영역에 많은 색'으로만
    짐작한 경우(basis="ink")는 쓰지 않고, plain·outline·halo 근거만 반영한다 (halo는 글자색만 알려 준다).
    stroke_px(그리는 글꼴의 획 폭)가 오고 원문 채움의 획 두께(look["fill_px"])를 알면, 그리는 획이 원문 획보다 가는
    만큼 외곽선도 줄인다 — 원문 폭 그대로 두르면 가는 글꼴에서는 테두리가 글자를 덮는다.
    """
    if not look or not look.get("polarity"):
        return None
    if look.get("basis") not in ("plain", "outline", "halo"):
        return None
    dark = look["polarity"] == "dark"
    outline = bool(look.get("outline"))
    if not freeform and dark and not outline:
        return None
    if freeform:
        ink = tuple(int(v) for v in config.FREEFORM_FONT_COLOR)
        rim = tuple(int(v) for v in config.FREEFORM_STROKE_COLOR)
    else:
        ink, rim = style.color, (255, 255, 255)
    if not dark:
        ink, rim = rim, ink
    width = style.stroke_width
    if outline:
        visible = min(float(look.get("outline_px") or 0.0), _LOOK_MAX_OUTLINE_PX)
        fill_px = float(look.get("fill_px") or 0.0)
        if stroke_px and fill_px > 0:
            visible *= min(1.0, float(stroke_px) / fill_px)
        if font_size:
            visible = min(visible, _LOOK_MAX_OUTLINE_RATIO * float(font_size))
        width = max(style.stroke_width, 2.0 * visible)
    elif not freeform:
        width = 0.0  # 검은 말풍선 속 흰 글자 — 원문처럼 테두리 없이
    return replace(style, color=ink, stroke_color=rim, stroke_width=width)


def resolve_freeform_style(element, box_width, box_height, font_path=None):
    # 글자색·테두리색·테두리 두께는 코드 고정값(FREEFORM_FONT_COLOR·FREEFORM_STROKE_COLOR·FREEFORM_STROKE_WIDTH)
    # 합성 굵게는 말풍선과 같게 중간 굵기·굵은 대사에만(설정한 굵기, 자동이면 글꼴 파일이 모자랄 때) — 해설·곁말은 보통
    # 굵기로. font_path(그 글을 그릴 글꼴)를 주면 획 폭 하한을 싣는다
    amount = synthetic_bold_amount(element.font_style, getattr(element, "stroke_gain", None)) or 0.0
    style = with_font_stroke_floor(replace(
        FREEFORM_STYLE,
        color=tuple(int(v) for v in config.FREEFORM_FONT_COLOR),
        stroke_color=tuple(int(v) for v in config.FREEFORM_STROKE_COLOR),
        stroke_width=float(max(0, int(config.FREEFORM_STROKE_WIDTH))),
        embolden=amount > 0,
        embolden_amount=amount if amount > 0 else 1.0,
    ), font_path)
    if min(box_width, box_height) <= 60 or element.font_size <= config.MIN_READABLE_TEXT_SIZE:
        return replace(
            style,
            horizontal_scale=max(style.horizontal_scale, 0.95),
            letter_spacing=max(style.letter_spacing, -0.1),
            oversample_scale=max(style.oversample_scale, _SMALL_TEXT_OVERSAMPLE),
        )
    return style


def _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble=True):
    box_height = element.text_box[3] - element.text_box[1]
    return FitRequest(
        text=element.translated_text,
        font_path=font_path,
        style=style,
        target_width=target_width,
        target_height=target_height,
        initial_font_size=element.font_size,
        char_ratio_target=get_char_ratio_target(element),
        char_ratio_reference_height=max(box_height, 1),
        in_bubble=in_bubble,
        room=getattr(element, "room", None) if in_bubble else None,  # 말풍선 모양 (page_drawer가 붙인다)
    )


def rewrap_horizontal_at_size(element, target_width, target_height, font_path, style, font_size, in_bubble=True,
                              names=None):
    """고정 크기에서 가장 좋은 가로 줄바꿈을 골라 (wrapped_text, fits)를 돌려준다.

    글자·공백은 그대로, 줄바꿈 위치만 달라진다. fits는 측정 블록이 목표 영역
    안에 들어가는지 여부 (페이지 통일이 키운 크기를 채택할지 판단하는 데 쓴다).
    names는 글자 단위 줄바꿈이 이름·지명을 다루는 방식 (FitRequest.names) — 주지 않으면 이름을 따로 다루지 않는다.
    """
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    if names:
        req = replace(req, names=names)
    wrapped = select_wrap_for_size(req, font_size)
    return wrapped, fits_target(req, wrapped, font_size)


def seam_wrap_at_size(element, target_width, target_height, font_path, style, font_size):
    """고정 크기에서 말풍선 글의 어절을 형태소 경계에서만 가른 가로 줄바꿈 (text_fitting.seam_wrap_for_size) — 목표 영역에
    들어가는 것이 없으면 None."""
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style)
    return seam_wrap_for_size(req, font_size)


def horizontal_wrap_alternatives(element, target_width, target_height, font_path, style, font_size, limit,
                                 in_bubble=True):
    """같은 크기에서 시도할 수 있는 서로 다른 줄바꿈 텍스트를 점수순으로 최대 limit개."""
    if limit <= 0:
        return []
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    return [text for _, text in rank_wraps_for_size(req, font_size)][:limit]


# 외톨이 끝줄 대안은 피팅 점수가 기준(현재 줄바꿈)보다 이 이상 낮으면 채택하지 않는다.
# (스코어러의 외톨이 벌점 6점보다 작게 잡아, 채움·균형을 크게 해치는 대안은 걸러진다)
_ORPHAN_SCORE_TOLERANCE = 4.0
# 끝줄에 보이는 글자가 이 수 이하일 때만 외톨이로 본다. 두 글자 이상인 끝줄은 제외한다.
_ORPHAN_MAX_CHARS = 1


def has_orphan_last_line(wrapped_text):
    """끝줄이 한 글자만 홀로 남은 줄바꿈인지 (2줄 이상일 때)."""
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    return len(lines) >= 2 and visible_len(lines[-1]) <= _ORPHAN_MAX_CHARS


def orphan_free_wrap_alternatives(element, target_width, target_height, font_path, style,
                                  font_size, current_text, limit, in_bubble=True):
    """외톨이 끝줄을 없애는 같은 크기 줄바꿈 대안 (점수순, 목표 영역 안에 들어가는 것만).

    원문 번역에 의도된 줄바꿈('\\n')이 있으면 손대지 않는다. 현재 줄바꿈이
    외톨이 끝줄이 아니면 빈 목록.
    """
    if limit <= 0 or not has_orphan_last_line(current_text):
        return []
    if "\n" in (element.translated_text or ""):
        return []
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    base_score = score_wrap_for_size(req, current_text, font_size)
    out = []
    for score, text in rank_wraps_for_size(req, font_size):
        if text == current_text or has_orphan_last_line(text):
            continue
        if score < base_score - _ORPHAN_SCORE_TOLERANCE:
            break  # 점수 내림차순이므로 이후는 모두 기준 미달
        if fits_target(req, text, font_size):
            out.append(text)
        if len(out) >= limit:
            break
    return out


# 다른 낱말과 줄을 같이 쓰다가 갈린 낱말을 통째로 한 줄에 두려고 줄여도 되는 크기의 하한 (지금 크기에 대한 비율)
_WHOLE_WORD_SHRINK_RATIO = 0.9


def kinder_wrap_alternatives(element, target_width, target_height, font_path, style, font_size, current_text, limit,
                             in_bubble=True):
    """읽기 편하게 고친 줄바꿈 대안 (줄바꿈, 크기) — 목표 영역 안에 들어가는 것만, 큰 크기부터. 다른 낱말과 줄을 같이
    쓰다가 줄 끝에서 갈린 낱말을 통째로 한 줄에 둔 배치(크기를 _WHOLE_WORD_SHRINK_RATIO배까지 줄여서도 본다)와, 꾸밈절과
    갈린 주어를 다음 줄로 내린 배치(같은 크기에서만)다."""
    if limit <= 0 or "\n" not in (current_text or ""):
        return []
    source = element.translated_text or ""
    broken = count_midword_breaks(source, current_text)
    whole = [text for text in whole_word_rewraps(source, current_text)
             if count_midword_breaks(source, text) < broken] if broken else []
    down = subject_down_rewraps(source, current_text)
    if not whole and not down:
        return []
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    size = int(font_size)
    out = [(text, size) for text in whole + down if fits_target(req, text, size)]
    low = max(math.ceil(size * _WHOLE_WORD_SHRINK_RATIO), config.MIN_FONT_SIZE)
    for smaller in range(size - 1, low - 1, -1):
        out += [(text, smaller) for text in whole if fits_target(req, text, smaller)]
    return out[:limit]


# 화면 속 채팅·슈퍼챗 한 줄 — 원문이 가로 한 줄(상자 폭이 높이의 3배 이상, 높이가 글자 크기의 1.8배 미만)이고 흰 글자면
# 한국어도 한 줄로, 왼쪽 정렬로 쓴다 (여러 줄로 흩으면 띠 밖으로 나간다). 줄여서 한 줄에 들어갈 때만(원문 크기의 0.6배 이상)
_CHAT_MIN_ASPECT = 3.0
_CHAT_MAX_LINE_RATIO = 1.8
_CHAT_MIN_SIZE_RATIO = 0.6
_CHAT_END_MARGIN = 0.35


def is_chat_line(element):
    x1, y1, x2, y2 = element.text_box[:4]
    look = getattr(element, "look", None) or {}
    text = element.translated_text or ""
    return (look.get("polarity") == "light" and "\n" not in text and element.font_size
            and (x2 - x1) >= _CHAT_MIN_ASPECT * (y2 - y1) and (y2 - y1) < _CHAT_MAX_LINE_RATIO * element.font_size)


def _single_line_fit(element, target_width, font_path, style):
    """한 줄로 들어가는 가장 큰 크기 (원문 크기·최대 글자 크기 이하), 너무 작아지면 None.

    폭은 원래 상자 폭에서 끝 여백(글자 크기의 _CHAT_END_MARGIN배)을 뺀 만큼까지만 — 띠 끝에 붙지 않게.
    """
    box_width = element.text_box[2] - element.text_box[0]
    size = int(min(element.font_size, config.MAX_FONT_SIZE))

    def room(px):
        return min(target_width, box_width) - _CHAT_END_MARGIN * px

    width, _ = measure_text(element.translated_text, font_path, size, style)
    if width > room(size):
        size = int(size * room(size) / max(width, 1.0))
        while size > 1 and measure_text(element.translated_text, font_path, size, style)[0] > room(size):
            size -= 1
    return size if size >= max(config.MIN_READABLE_TEXT_SIZE, _CHAT_MIN_SIZE_RATIO * element.font_size) else None


# 말풍선은 가로가 기본이며 page_drawer가 가로·한 단 세로의 최종 계획 크기를 비교한다.
# 가로가 세로의 _BUBBLE_VERTICAL_RESCUE_RATIO배 미만이거나, 가로가 가독성·원문 기준 문턱보다 작고
# 세로가 _FLOOR_RESCUE_GAIN배 이상 클 때 세로를 선택한다. 세로쓰기 설정이 꺼져 있으면 전환하지 않는다.
_BUBBLE_VERTICAL_RESCUE_RATIO = 0.6
_FLOOR_RESCUE_GAIN = 1.1
_FLOOR_RESCUE_OF_SOURCE = 0.65
# 짧은 말(문자·숫자 이만큼 이하, 띄어쓰기는 있어도 된다)이 가로로는 그 크기에서 한 줄에 안 들어가 낱말 중간에서 끊겨 한
# 글자짜리 줄이 생기는 좁은 말풍선은, 세로가 가로 크기의 _SHORT_WORD_RESCUE_RATIO배 이상이면 한 글자씩 세로로 쓴다 — 짧은
# 이름·외침을 낱말 중간에서 끊지 않게. 띄어쓰기가 아닌 자리에서 줄이 바뀌어 앞줄이나 뒷줄에 글자가 하나만 남은 것도 같은
# 끊김으로 본다 (붙여 쓴 보조용언·활용 꼬리 앞처럼 긴 말에서는 끊어도 되는 자리여도, 짧은 말에서는 글자 하나가 떨어져 보인다).
# 긴 말은 가로이고, 한 줄에 들어가는 말이 배치 점수 때문에 나뉜 경우는 강제 끊김으로 보지 않는다.
_SHORT_WORD_MAX_LETTERS = 6
_SHORT_WORD_RESCUE_RATIO = 0.9
# 글 전체가 이만큼 이하의 한글 낱말 하나면, 글자를 하나만 떼어 놓지 않았어도 낱말 가운데의 줄바꿈을 같은 끊김으로 본다
# (반으로 갈라 쓰는 네 글자 이름은 빼고)
_LONE_WORD_MAX_LETTERS = 5
# 가로가 이름·지명 안에서 줄을 바꾼 말풍선은 한 단 세로가 가로 크기의 이 배 이상이면 세로로 쓴다 — 이름을 끊지 않으려고
# 글씨를 이만큼까지는 내준다 (더 내주면 곁 말풍선의 크기까지 따라 줄어든다)
_NAME_RESCUE_RATIO = 0.9


def _splits_off_a_letter(word, horizontal_text):
    """두 줄 이상으로 나뉜 낱말에서 문자·숫자가 한 개 이하인 줄이 있는지 검사한다.
    ASCII 낱말은 두 줄 이상으로 나뉘기만 해도 분리된 것으로 본다."""
    lines = [line for line in (horizontal_text or "").split("\n") if line.strip()]
    if len(lines) < 2:
        return False
    if word.isascii():
        return True
    return min(sum(1 for ch in line if ch.isalnum()) for line in lines) <= 1


def _lone_letter_inside_word(word, horizontal_text):
    """줄이 띄어쓰기가 아닌 자리에서 바뀌고 그 앞줄이나 뒷줄의 문자·숫자가 하나 이하인 곳이 있는지."""
    rows = [row for row in (horizontal_text or "").split("\n") if row.strip()]
    if len(rows) < 2:
        return False
    seams, count = set(), 0
    for ch in word:
        if ch.isspace():
            seams.add(count)
        else:
            count += 1
    at = 0
    for before, after in zip(rows, rows[1:]):
        at += len(before.replace(" ", ""))
        if at not in seams and min(sum(1 for ch in row if ch.isalnum()) for row in (before, after)) <= 1:
            return True
    return False


def short_word_split(element, horizontal_text):
    """가로 계획이 짧은 말을 낱말 중간에서 끊어 글자를 떼어 놓았거나 어절 안에서 줄을 바꿔 글자 하나만 남겼으면 그 말, 아니면
    None. 띄어쓰기는 있어도 되고, 줄바꿈을 정해 둔 글은 짧은 말로 보지 않는다."""
    word = (element.translated_text or "").strip()
    if not word or "\n" in word or sum(1 for ch in word if ch.isalnum()) > _SHORT_WORD_MAX_LETTERS:
        return None
    if count_midword_breaks(word, horizontal_text or "") and _splits_off_a_letter(word, horizontal_text):
        return word
    if _lone_word(word) and count_midword_breaks(word, horizontal_text or "", halved_names=True):
        return word
    return word if _lone_letter_inside_word(word, horizontal_text) else None


def _lone_word(word):
    """글 전체가 띄어쓰기 없는 짧은 한글 낱말 하나인지 — 이런 말은 가운데를 갈라 두 줄로 쓰면 다른 두 낱말처럼 읽힌다."""
    letters = [ch for ch in word if ch.isalnum()]
    return (" " not in word and 2 <= len(letters) <= _LONE_WORD_MAX_LETTERS
            and all("가" <= ch <= "힣" for ch in letters))


def short_word_forced_break(element, horizontal_text, target_width, target_height, font_path, style, font_size,
                            in_bubble=True):
    """가로 계획이 짧은 말을 끊어 글자를 떼어 놓았고(short_word_split), 그 크기로는 한 줄에 안 들어가 끊을 수밖에
    없었는지."""
    word = short_word_split(element, horizontal_text)
    if word is None:
        return False
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    return not fits_target(req, word, font_size)


def largest_fitting_size(element, text, target_width, target_height, font_path, style, low, high):
    """줄바꿈을 정한 글(text)이 목표 영역(말풍선 모양이 있으면 그 높이의 폭)에 들어가는 가장 큰 크기 — low 초과 high 이하에서 찾고,
    없으면 None."""
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style)
    for size in range(int(high), int(low), -1):
        if fits_target(req, text, size):
            return size
    return None


def bubble_vertical_rescue(element, horizontal_size, vertical_size, short_word_forced=False, name_cut=False):
    """말풍선 세로 구제 시험 — 두 크기는 가로·세로로 실제로 그릴 최종 크기, element는 키우기 전 원래 요소,
    short_word_forced는 가로가 짧은 말을 어쩔 수 없이 낱말 중간에서 끊었는지 (short_word_forced_break), name_cut은 가로가
    이름·지명 안에서 줄을 바꿨는지."""
    if not config.ENABLE_VERTICAL_TEXT:
        return False
    if short_word_forced and vertical_size >= _SHORT_WORD_RESCUE_RATIO * horizontal_size:
        return True
    if name_cut and vertical_size >= _NAME_RESCUE_RATIO * horizontal_size:
        return True
    if vertical_size <= horizontal_size:
        return False
    floor = max(config.MIN_READABLE_TEXT_SIZE, _FLOOR_RESCUE_OF_SOURCE * float(element.font_size or 0))
    return (horizontal_size < _BUBBLE_VERTICAL_RESCUE_RATIO * vertical_size
            or (horizontal_size < floor and vertical_size >= _FLOOR_RESCUE_GAIN * horizontal_size))


def _bubble_vertical_fit(element, target_width, target_height, font_path, style):
    """한 단 세로 (글, 크기, 단 높이) — 말풍선 목표 영역과 원문 글자 상자 모양 중 크게 들어가는 쪽, 안 들어가면 None."""
    if not (element.translated_text or "").strip():
        return None
    request = replace(_horizontal_fit_request(element, target_width, target_height, font_path, style, True),
                      room=None)  # 말풍선 모양 따라 쓰기는 가로 줄만
    x1, y1, x2, y2 = element.text_box[:4]
    best = None
    for width, height in ((target_width, target_height), (x2 - x1, (y2 - y1) * (1 + _VERTICAL_TOLERANCE_RATIO))):
        text, size, fits = find_best_fit_font_vertical(replace(request, target_width=width, target_height=height))
        if fits and (best is None or size > best[1]):
            best = (text, size, height)
    return best


def _fit_bubble_text(element, target_width, target_height, font_path, style, vertical=False, names=None):
    """말풍선: 가로, vertical이면 한 단 세로 (안 들어가면 가로). 어느 쪽을 쓸지는 page_drawer가 정한다.
    names는 가로 맞춤이 이름·지명을 다루는 방식 (FitRequest.names)."""
    if vertical:
        fit = _bubble_vertical_fit(element, target_width, target_height, font_path, style)
        if fit is not None:
            return fit[0], fit[1], True, fit[2]
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, True)
    wrapped_text, font_size = find_best_fit_font(req if names is None else replace(req, names=names))
    return wrapped_text, font_size, False, None


def _fit_across(element, target_width, target_height, font_path, style):
    """말풍선 밖 글의 가로 (줄바꿈 텍스트, 글자 크기) — 화면 속 채팅 한 줄은 한 줄 그대로."""
    if is_chat_line(element):
        single = _single_line_fit(element, target_width, font_path, style)
        if single is not None:
            return element.translated_text, single
    return find_best_fit_font(_horizontal_fit_request(element, target_width, target_height, font_path, style,
                                                      in_bubble=False))


def _horizontal_clearance(page_gray, text_box, max_reach, dark_background=False):
    """박스 좌/우로 '막히기 전까지'의 여유 픽셀 수를 잽니다.

    막히는 조건: ① 컷 경계 — 박스 세로 범위의 70% 이상을 덮는
    어두운 세로줄(=만화의 다른 칸 시작) ② 이미지 끝.
    가로쓰기 확장이 옆 칸을 침범하거나 페이지 밖으로 나가는 것을 막는다.
    dark_background면 어두운 바탕 위 글이라 반대로 밝은 세로줄(칸 사이 흰 여백·밝은 그림)에서 막힌다.
    """
    height, width = page_gray.shape
    x1, y1, x2, y2 = [int(v) for v in text_box]
    y1c, y2c = max(0, y1), min(height, max(y1 + 1, y2))
    band_height = max(1, y2c - y1c)

    def scan(start, step):
        distance = 0
        x = start
        while 0 <= x < width and distance < max_reach:
            column = page_gray[y1c:y2c, x]
            blocking = column > _LIGHT_LUMA if dark_background else column < 96
            if int(blocking.sum()) >= band_height * 0.7:
                break  # 컷 테두리/다른 칸
            distance += 1
            x += step
        return distance

    return scan(x1 - 1, -1), scan(x2, 1)


# 넓힐 폭을 잴 때 원래 자리 안 픽셀의 이 비율 이상이 어두우면(밝기 96 미만) 어두운 바탕 위 글로 보고, 밝기가 _LIGHT_LUMA를
# 넘는 세로줄에서 막는다
_DARK_BOX_SHARE = 0.6
_LIGHT_LUMA = 160


def _on_dark_background(page_gray, text_box):
    x1, y1, x2, y2 = (max(0, int(v)) for v in text_box[:4])
    region = page_gray[y1:y2, x1:x2]
    return region.size > 0 and float((region < 96).mean()) >= _DARK_BOX_SHARE


# 테두리로 둘러싸인 판(간판·팻말·명패·쪽지) 위의 글은 양옆 테두리 앞까지만 넓힌다 (_plate_gaps). 글 상자 양옆 가까이에 상자
# 높이를 따라 곧게 내려가는 어두운 줄이 있고, 위나 아래 끝도 상자 폭을 가로지르는 줄로 막혀 있으면 판이다. 가는 줄·기운 줄은
# 세로줄 하나가 통째로 어두운지(_horizontal_clearance)로는 잡히지 않아 가로줄마다 줄까지의 거리를 재서 곧은 선에 놓이는지
# 본다. 줄은 판 바탕 밝기(상자 안의 가운데 값)보다 _PLATE_DROP 넘게 어두운 자리 — 줄 방향으로 뭉갠 그림에서 찾아 톤의 점은
# 지우고 줄은 남긴다. 줄무늬·빗금 바탕은 상자 가운데로도 같은 줄이 지나므로 판이 아니다. 한쪽 옆만 칸 벽(_wall_sides)이면
# 칸 모서리가 옆줄 하나와 끝줄 하나를 대 줄 수 있다 — 위아래 한쪽만 막혀 있고 벽 쪽 줄이 상자에서 떨어져 있으면 칸 모서리에
# 놓인 글이지 판이 아니다 (판의 테두리는 글에 바짝 붙어 있다).
_PLATE_SIDE_REACH = (0.5, 6)   # 양옆 줄을 찾는 폭 (원문 글자 크기의 배, 최소 px)
_PLATE_END_REACH = (1.2, 8)    # 위아래 줄을 찾는 폭
_PLATE_INSET_PX = 3            # 상자 끝에서 이만큼 안쪽부터 훑는다 (탐지 상자가 테두리를 품는 일이 있다)
_PLATE_SMOOTH = 0.35           # 줄 방향으로 뭉개는 길이 (원문 글자 크기의 배, 최소 5px)
_PLATE_CROSS_SMOOTH = 0.15     # 위아래 줄은 기울어 있는 일이 많아 덜 뭉갠다 (최소 3px)
_PLATE_DROP = 40
_PLATE_FOUND_SHARE = 0.85      # 줄이 잡혀야 하는 가로줄(위아래 끝은 세로줄)의 비율
_PLATE_STRAIGHT = (2.0, 0.8)   # 곧은 선에서 이 px 안에 드는 가로줄이 이 비율 이상이어야 한다
_PLATE_MAX_LEAN = 0.2          # 양옆 줄이 기울 수 있는 한도 (세로 1px에 가로 몇 px)
_PLATE_END_STEP = (1.0, 3.0, 0.1)  # 위아래 줄: 이웃한 세로줄 사이 단차의 가운데 값 한도, 큰 단차의 기준과 그 비율 한도
_PLATE_CORE_EDGE = (0.2, 7)    # 가운데로 지나는 줄을 볼 때 양 끝에서 빼는 폭 (상자 폭의 배, 최소 px)
_PLATE_CORE_LINE = 0.6         # 가운데의 세로줄이 상자 높이의 이 비율 넘게 어두우면 줄무늬 바탕
_PLATE_WALL_GAP = 0.1          # 칸 벽 쪽 줄이 상자에서 이보다 멀면 칸 모서리에 놓인 글 (원문 글자 크기의 배)


def _plate_span(size, ratio, least):
    return max(int(least), int(ratio * float(size or 0))) | 1


def _plate_side(page_gray, box, tone, reach, smooth, right):
    """상자 한쪽 옆의 곧은 줄까지 가장 가까운 거리 (상자 안쪽에 있으면 0) — 그런 줄이 없으면 None."""
    x1, y1, x2, y2 = box
    width = page_gray.shape[1]
    if right:
        strip = page_gray[y1:y2, max(0, x2 - _PLATE_INSET_PX):min(width, x2 + reach)]
    else:
        strip = page_gray[y1:y2, max(0, x1 - reach):min(width, x1 + _PLATE_INSET_PX)][:, ::-1]
    if strip.shape[1] < _PLATE_INSET_PX + 3:
        return None
    dark = cv2.blur(strip.astype(np.float32), (1, smooth)) < tone - _PLATE_DROP
    found = dark.any(axis=1)
    if found.mean() < _PLATE_FOUND_SHARE:
        return None
    first = dark.argmax(axis=1).astype(np.float32) - _PLATE_INSET_PX
    rows = np.arange(len(first), dtype=np.float32)
    near, share = _PLATE_STRAIGHT
    keep, lean, start = found, 0.0, 0.0
    for _ in range(2):
        lean, start = np.polyfit(rows[keep], first[keep], 1)
        keep = found & (np.abs(first - (lean * rows + start)) <= near)
        if keep.sum() < 8:
            return None
    if keep.mean() < share or abs(lean) > _PLATE_MAX_LEAN:
        return None
    return max(0.0, float(min(start, start + lean * (len(rows) - 1))))


def _plate_end(page_gray, box, tone, reach, smooth, below):
    """상자 위(아래) 끝 가까이에 상자 폭을 가로지르는 줄이 끊기지 않고 이어져 있는가."""
    x1, y1, x2, y2 = box
    height = page_gray.shape[0]
    if below:
        strip = page_gray[max(0, y2 - _PLATE_INSET_PX):min(height, y2 + reach), x1 + 2:x2 - 2]
    else:
        strip = page_gray[max(0, y1 - reach):min(height, y1 + _PLATE_INSET_PX), x1 + 2:x2 - 2][::-1]
    if strip.shape[0] < _PLATE_INSET_PX + 3 or strip.shape[1] < 6:
        return False
    dark = cv2.blur(strip.astype(np.float32), (smooth, 1)) < tone - _PLATE_DROP
    found = dark.any(axis=0)
    if found.mean() < _PLATE_FOUND_SHARE:
        return False
    steps = np.abs(np.diff(dark.argmax(axis=0)[found].astype(np.float32)))
    typical, big, big_share = _PLATE_END_STEP
    return bool(steps.size and np.median(steps) <= typical and (steps > big).mean() <= big_share)


def _plate_gaps(page_gray, text_box, font_size):
    """(왼쪽 테두리까지의 폭, 오른쪽 테두리까지의 폭) — 글 상자가 테두리로 둘러싸인 판 위에 있지 않으면 None."""
    height, width = page_gray.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in text_box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if y2 - y1 < 12 or x2 - x1 < 6 or not font_size or _on_dark_background(page_gray, (x1, y1, x2, y2)):
        return None
    box = (x1, y1, x2, y2)
    smooth = _plate_span(font_size, _PLATE_SMOOTH, 5)
    inside = cv2.blur(page_gray[y1:y2, x1:x2].astype(np.float32), (1, smooth))
    tone = float(np.median(inside))
    reach = max(_PLATE_SIDE_REACH[1], int(_PLATE_SIDE_REACH[0] * float(font_size)))
    left = _plate_side(page_gray, box, tone, reach, smooth, right=False)
    right = _plate_side(page_gray, box, tone, reach, smooth, right=True) if left is not None else None
    if left is None or right is None:
        return None
    edge = max(_PLATE_CORE_EDGE[1], int(_PLATE_CORE_EDGE[0] * inside.shape[1]))
    core = (inside[:, edge:-edge] < tone - _PLATE_DROP).astype(np.uint8)
    if core.shape[1] >= 3 and float(cv2.dilate(core, np.ones((1, 3), np.uint8)).mean(axis=0).max()) >= _PLATE_CORE_LINE:
        return None
    reach = max(_PLATE_END_REACH[1], int(_PLATE_END_REACH[0] * float(font_size)))
    cross = _plate_span(font_size, _PLATE_CROSS_SMOOTH, 3)
    closed = sum(_plate_end(page_gray, box, tone, reach, cross, below) for below in (False, True))
    if not closed:
        return None
    if closed == 1:
        left_wall, right_wall = _wall_sides(page_gray, box, font_size)
        if left_wall != right_wall and (left if left_wall else right) > _PLATE_WALL_GAP * float(font_size):
            return None
    return left, right


# 칸 벽 — 말풍선 밖 글의 줄을 한쪽 끝에 맞춰 쓰는 것은 그쪽이 칸 벽일 때만이다. 상자 옆으로 글자 크기의 _WALL_NEAR배 안에서
# 쪽 끝에 닿거나, 어두운 세로줄(칸 테두리·검게 칠한 칸의 끝)이 끝난 바로 너머가 곧은 밝은 띠(칸 사이 여백)면 벽이다. 어두운
# 그림·먹칠·옆 글자는 너머에 그런 띠가 없다
_WALL_NEAR = 0.65
_WALL_NEAR_MIN_PX = 8
_WALL_GUTTER_PX = 3        # 여백으로 볼 밝은 세로줄이 잇따르는 폭
_WALL_GUTTER_SHARE = 0.85  # 그 세로줄에서 밝은 픽셀(_LIGHT_LUMA 이상)의 비율
_WALL_BLUR_PX = 3          # 어두운 줄이 끝나고 밝은 띠가 시작하기까지 봐주는 흐린 가장자리


def _wall_sides(page_gray, text_box, font_size):
    """(왼쪽이 칸 벽인가, 오른쪽이 칸 벽인가) — 상자 세로 범위의 띠를 양옆으로 훑는다."""
    height, width = page_gray.shape
    x1, y1, x2, y2 = [int(v) for v in text_box[:4]]
    y1c, y2c = max(0, y1), min(height, max(y1 + 1, y2))
    if y2c <= y1c:
        return False, False
    near = max(_WALL_NEAR_MIN_PX, int(_WALL_NEAR * float(font_size or 0)))
    limit = near + _WALL_BLUR_PX + _WALL_GUTTER_PX

    def is_wall(strip):
        """strip: 상자 끝에서 바깥으로 나가는 순서의 세로줄들 — limit보다 짧으면 쪽 끝에서 잘린 것이다.
        어두운 세로줄의 기준은 _horizontal_clearance와 같다."""
        cut = strip.shape[1] < limit
        dark = np.flatnonzero((strip < 96).mean(axis=0) >= 0.7)
        if dark.size == 0 or dark[0] > near:
            return cut and strip.shape[1] <= near  # 막는 줄 없이 쪽 끝이 가깝다
        clear = np.flatnonzero((strip[:, dark[0]:] < 96).mean(axis=0) < 0.7)
        if clear.size == 0:
            return cut and strip.shape[1] <= near  # 검게 칠한 칸이 쪽 끝까지 간다
        end = int(dark[0] + clear[0])
        if end > near:
            return False
        light = (strip[:, end:] >= _LIGHT_LUMA).mean(axis=0) >= _WALL_GUTTER_SHARE
        if light.size < _WALL_BLUR_PX + _WALL_GUTTER_PX:
            return cut  # 테두리 바로 밖이 쪽 끝이다
        return any(light[skip:skip + _WALL_GUTTER_PX].all() for skip in range(_WALL_BLUR_PX + 1))

    band = page_gray[y1c:y2c]
    left = band[:, max(0, x1 - limit):max(0, x1)][:, ::-1]
    right = band[:, min(width, max(0, x2)):min(width, max(0, x2) + limit)]
    return is_wall(left), is_wall(right)


def _adjust_freeform_position(freeform_bbox, anchor_x, anchor_y, bubble_text_rects, img_size=None):
    """말풍선 글자와 겹치는 프리텍스트를 이동하고 페이지 안으로 제한한다.

    freeform_bbox는 기준점을 반영한 초기 사각형이다. 기준점과 사각형 사이의 상대 거리를 유지하며
    기준점을 이동하므로 왼쪽·오른쪽 정렬 관계가 보존된다.
    """
    adj_x, adj_y = anchor_x, anchor_y
    dx = freeform_bbox[0] - anchor_x
    dy = freeform_bbox[1] - anchor_y
    w = freeform_bbox[2] - freeform_bbox[0]
    h = freeform_bbox[3] - freeform_bbox[1]

    for _ in range(3):
        moved = False
        for bubble_text_rect in bubble_text_rects:
            current_bbox = (adj_x + dx, adj_y + dy, adj_x + dx + w, adj_y + dy + h)
            if rects_intersect(current_bbox, bubble_text_rect):
                moves = {
                    'up': current_bbox[3] - bubble_text_rect[1],
                    'down': bubble_text_rect[3] - current_bbox[1],
                    'left': current_bbox[2] - bubble_text_rect[0],
                    'right': bubble_text_rect[2] - current_bbox[0]
                }
                min_move_dir = min(moves, key=moves.get)
                if min_move_dir == 'up':
                    adj_y -= moves['up']
                elif min_move_dir == 'down':
                    adj_y += moves['down']
                elif min_move_dir == 'left':
                    adj_x -= moves['left']
                elif min_move_dir == 'right':
                    adj_x += moves['right']
                moved = True
        if not moved:
            break

    if img_size:
        img_w, img_h = img_size
        adj_x = max(-dx, min(adj_x, img_w - dx - w))
        adj_y = max(-dy, min(adj_y, img_h - dy - h))

    return adj_x, adj_y


def horizontal_candidate(element, target_width, target_height, font_path, style):
    """말풍선 목표 영역 안 가로 배치 (wrapped_text, size) — 식자 쪽에서 세로와 맞출 때 쓴다."""
    return find_best_fit_font(_horizontal_fit_request(element, target_width, target_height, font_path, style))


def vertical_candidate(element, target_width, target_height, font_path, style, max_columns=None):
    """목표 영역 안 세로 (text, size, fits) — 기본은 1단, max_columns를 주면 그 단 수까지 (말밖 긴 세로 캡션)."""
    req = replace(_horizontal_fit_request(element, target_width, target_height, font_path, style),
                  target_width=target_width, target_height=target_height, room=None)
    return find_best_fit_font_vertical(req, max_columns=max_columns)


def plan_bubble_text(element, anchor, target_width, target_height, font_path, style, vertical=False, names=None):
    """말풍선 글자를 기준점 anchor (x, y)에 가운데 정렬로 놓은 계획 — 가로와 세로가 같은 기준점을 쓴다 (원문 상자는 한쪽으로
    치우친 일이 많다). vertical이면 한 단 세로로 (안 들어가면 가로) — 말풍선 방향은 page_drawer가 두 계획을 견줘 정한다.
    names는 가로 맞춤이 이름·지명을 다루는 방식 (FitRequest.names)."""
    wrapped_text, font_size, vertical, column_height = _fit_bubble_text(
        element, target_width, target_height, font_path, style, vertical, names)
    return TextRenderPlan(
        text=wrapped_text,
        font_path=font_path,
        font_size=font_size,
        style=style,
        center_x=anchor[0],
        center_y=anchor[1],
        angle=0,
        vertical=vertical,
        vertical_column_height=column_height if vertical else None,
    )


def resolve_freeform_geometry(element, page_gray=None, fit: Optional[FreeformFit] = None,
                              neighbors=(), screen_row=False) -> FreeformGeometry:
    """프리텍스트의 목표 영역(폭·높이)과 붙는 쪽, 넓혀도 되는 가장 넓은 폭을 정한다 (피팅 전 단계). fit이 없으면 설정값,
    neighbors는 넓힐 때 피할 같은 쪽의 다른 상자(_widest_freeform), screen_row는 화면 글줄 묶음에 든 줄인지."""
    box_width = element.text_box[2] - element.text_box[0]
    box_height = element.text_box[3] - element.text_box[1]
    # 가로쓰기는 탐지 박스가 빠듯한 경우가 많아 일정 비율 넘침을 허용한다
    # (중앙 기준으로 양쪽에 고르게 퍼짐).
    if box_width >= box_height:
        overflow_scale = 1.0 + max(0.0, float(config.FREEFORM_BOX_OVERFLOW_RATIO))
    else:
        overflow_scale = 1.0
    target_width = box_width * (1.0 - (config.FREEFORM_PADDING_RATIO * 2)) * overflow_scale
    # 세로형 박스(원본 세로 컬럼 자리)도 가로쓰기가 원칙이므로 줄 폭이
    # 최소 3자는 담도록 보장한다 — 없으면 짧은 어절이 1~2자씩 조각난다.
    # 박스의 2.4배까지만 (옆 그림 침범 가드).
    min_capacity = min(element.font_size * 3.4, box_width * 2.4)
    target_width = max(target_width, min_capacity)
    if box_width > box_height:
        # 가로 상자는 폭도 원래 상자의 1.1배 안으로 — 높이 제한(아래)과 함께 못 맞추면 크기를 줄인다
        target_width = min(target_width, box_width * _FREEFORM_MAX_WIDTH_RATIO
                           - 2 * _FREEFORM_END_MARGIN * float(element.font_size or 0))

    # 붙는 쪽 — 글 덩어리의 그쪽 끝을 원문 상자 끝에 두고 반대쪽으로만 넓힌다.
    # - 화면 글줄(채팅 한 줄·화면 글줄 묶음)은 원문처럼 왼쪽에서 시작한다
    # - 한쪽만 칸 벽이면 그 벽에 줄을 맞춰 쓴다 (양쪽이 다 벽인 좁은 칸은 가운데)
    # - 가로로 넓힐 때 한쪽만 그림에 막혔으면(칸 벽이 아니어도) 막힌 쪽에 붙여 열린 쪽으로만 넓힌다 — 줄은 덩어리 안에서
    #   가운데로 쓴다. 벽의 반대쪽이 막혔을 때도 막힌 쪽에 붙여 벽 앞까지 넓힌다. 양쪽이 다 막혔으면 넓히지 않는다
    # - 테두리로 둘러싸인 판 위의 글은 양옆 테두리 사이 가운데에 두고 테두리 앞까지만 넓힌다 (_plate_gaps)
    starts_left = bool(is_chat_line(element) or (screen_row and is_light_text(element)))
    plate = _plate_gaps(page_gray, element.text_box, element.font_size) if page_gray is not None else None
    wall = Attachment.LEFT if starts_left else Attachment.NONE
    if not starts_left and page_gray is not None and plate is None:
        left_wall, right_wall = _wall_sides(page_gray, element.text_box, element.font_size)
        if left_wall != right_wall:
            wall = Attachment.LEFT if left_wall else Attachment.RIGHT
    attachment, flush = wall, wall != Attachment.NONE
    wanted_width, clear = target_width, None
    if page_gray is not None and target_width > box_width:
        margin = _CLEAR_MARGIN_PX
        max_reach = int(target_width - box_width) + margin
        left_clear, right_clear = clear = _within_plate(_horizontal_clearance(page_gray, element.text_box, max_reach), plate)
        left_open = left_clear >= margin + 2
        right_open = right_clear >= margin + 2
        if left_open != right_open and not starts_left:
            blocked = Attachment.LEFT if right_open else Attachment.RIGHT
            if blocked != wall:
                attachment, flush = blocked, False
        if attachment == Attachment.LEFT:
            width_cap = box_width + max(0, right_clear - margin)
        elif attachment == Attachment.RIGHT:
            width_cap = box_width + max(0, left_clear - margin)
        elif left_open and right_open:
            width_cap = box_width + 2 * max(0, min(left_clear, right_clear) - margin)
        else:
            width_cap = box_width
        target_width = min(target_width, max(width_cap, box_width * (1.0 - config.FREEFORM_PADDING_RATIO * 2)))

    if box_width <= box_height:
        target_height = box_height * (1 + _VERTICAL_TOLERANCE_RATIO)
    else:
        # 가로 상자는 옆으로만 넘침을 허용하고 높이는 원래 상자 안으로 — 위아래로 넘치면 옆 칸 글자와 겹친다
        target_height = box_height
    wall_gap = column_span = None
    if page_gray is not None:
        wall_gap = _horizontal_clearance(page_gray, element.text_box, int(_WALL_RIM_PX[1]) + 2)
        column_span = _column_span(page_gray, element.text_box, element.font_size)
    rooms = _widen_rooms(element, page_gray, fit or FreeformFit.from_config(), neighbors, plate)
    geometry = FreeformGeometry(target_width=target_width, target_height=target_height, attachment=attachment,
                                flush=flush, wall_gap=wall_gap, screen_row=screen_row,
                                max_width=_widest_freeform(box_width, target_width, attachment, rooms),
                                column_span=column_span)
    if attachment == Attachment.NONE and not starts_left:
        geometry = replace(geometry, one_sided=_one_sided(geometry, box_width, wanted_width, clear, rooms))
    return geometry


# 가로로 넓힐 때 막는 것(칸 테두리·옆 글) 앞에 남기는 폭
_CLEAR_MARGIN_PX = 6


def is_light_text(element):
    """어두운 바탕의 흰 글자인가 — 글자 모양을 못 쟀으면 글씨체 판정 때 뒤집어 쟀는지로 본다."""
    polarity = (getattr(element, "look", None) or {}).get("polarity")
    return polarity == "light" or (polarity is None and bool(getattr(element, "style_inverted", False)))


def _within_plate(clear, plate):
    """양옆 빈 폭 clear를 판 테두리 앞까지로 줄인다 (_plate_gaps) — 판 위의 글이 아니면(plate가 None) 그대로."""
    if plate is None:
        return clear
    return min(clear[0], int(plate[0])), min(clear[1], int(plate[1]))


def _widen_rooms(element, page_gray, fit: FreeformFit, neighbors=(), plate=None):
    """(넓혀도 되는 가장 넓은 폭, 왼쪽으로 넓힐 수 있는 폭, 오른쪽으로 넓힐 수 있는 폭) — 넓히지 않는 설정이면 None.

    가장 넓은 폭은 원래 상자 폭의 fit.widen_max배, 양옆으로는 칸 테두리 앞까지 (어두운 바탕 위 글은 밝은 곳 앞까지, 판 위의
    글은 판 테두리 앞까지 — plate). 같은 높이에 놓인 옆 상자(neighbors) 쪽으로는 사이 빈틈의 절반 앞까지만 — 옆 글도 넓힐 수
    있어 서로 반씩 쓴다."""
    x1, y1, x2, y2 = element.text_box[:4]
    box_width = x2 - x1
    widest = box_width * fit.widen_max
    if fit.widen_max <= 1.0:
        return None
    margin = _CLEAR_MARGIN_PX
    left_room = right_room = widest - box_width
    if page_gray is not None:
        left_clear, right_clear = _within_plate(
            _horizontal_clearance(page_gray, element.text_box, int(widest - box_width) + margin,
                                  dark_background=_on_dark_background(page_gray, element.text_box)), plate)
        left_room, right_room = min(left_room, left_clear - margin), min(right_room, right_clear - margin)
    for nx1, ny1, nx2, ny2 in (box[:4] for box in neighbors):
        if ny2 <= y1 or ny1 >= y2:
            continue
        if nx1 >= x2:
            right_room = min(right_room, (nx1 - x2) / 2 - margin)
        elif nx2 <= x1:
            left_room = min(left_room, (x1 - nx2) / 2 - margin)
    return widest, max(0.0, left_room), max(0.0, right_room)


def _widest_freeform(box_width, target_width, attachment, rooms):
    """자리를 넓혀도 되는 가장 넓은 폭 — 붙은 쪽은 그대로 두고 반대쪽으로만, 붙은 쪽이 없으면 양쪽으로 똑같이
    (rooms: _widen_rooms). 넓힐 수 없으면 None."""
    if rooms is None:
        return None
    widest, left_room, right_room = rooms
    if attachment == Attachment.LEFT:
        room = box_width + right_room
    elif attachment == Attachment.RIGHT:
        room = box_width + left_room
    else:
        room = box_width + 2 * min(left_room, right_room)
    widest = min(widest, room)
    return widest if widest > target_width else None


def _one_sided(geometry, box_width, wanted_width, clear, rooms):
    """가운데에 놓은 자리(geometry) 대신 좁은 쪽에 붙여 넓은 쪽으로만 넓히는 자리 — 그래도 더 넓어지지 않으면 None.

    wanted_width는 막힌 데가 없을 때의 목표 폭, clear는 그 폭까지 넓히며 잰 양옆 빈 폭(안 쟀으면 None), rooms는 _widen_rooms."""
    left, right = rooms[1:] if rooms is not None else (clear or (0, 0))
    if left == right:
        return None
    side = Attachment.LEFT if left < right else Attachment.RIGHT
    target_width = geometry.target_width
    if clear is not None:
        open_clear = clear[1] if side == Attachment.LEFT else clear[0]
        target_width = max(target_width, min(wanted_width, box_width + max(0, open_clear - _CLEAR_MARGIN_PX)))
    max_width = _widest_freeform(box_width, target_width, side, rooms)
    if target_width <= geometry.target_width + 1 and (max_width or 0) <= (geometry.max_width or geometry.target_width) + 1:
        return None
    return replace(geometry, attachment=side, flush=False, target_width=target_width, max_width=max_width)


# 붙은 쪽 끝은 원문 상자 끝에 맞추고, 칸 테두리가 가까우면 흰 테두리가 보일 수 있는 가장 넓은 폭(글자 크기의 0.12배를
# 3~8px로 — freeform_jobs._rim_floor 최대 3px, follow_rim 상한 0.12배·8px)에 1px을 더 남기고 안쪽으로 당긴다
_WALL_RIM_RATIO = 0.12
_WALL_RIM_PX = (3.0, 8.0)


def _wall_rim(font_size):
    """칸 벽 앞에 남길 폭 — 흰 테두리가 보일 수 있는 가장 넓은 폭에 1px."""
    return min(_WALL_RIM_PX[1], max(_WALL_RIM_PX[0], _WALL_RIM_RATIO * float(font_size or 0))) + 1.0


def _attached_margin(geometry, side, font_size):
    """붙은 쪽(0 = 왼쪽, 1 = 오른쪽) 끝을 원문 상자 밖으로 낼 폭 — 0이거나, 칸 테두리가 가까우면 음수(안쪽으로 당김)."""
    gap = getattr(geometry, "wall_gap", None)
    if gap is None:
        return 0.0
    return min(0.0, float(gap[side]) - _wall_rim(font_size))


# 세로로 쓰는 말풍선 밖 글은 원래 상자 높이의 _VERTICAL_TOLERANCE_RATIO배를 위아래로 똑같이 나눠 넘길 수 있지만, 칸 벽과 쪽
# 끝은 넘지 않는다 — 벽 앞에는 _wall_rim만큼 남긴다. 벽은 상자 폭의 가로줄을 상자 끝 조금 안쪽(탐지 상자가 칸 테두리를 품는
# 일이 있다)부터 넘길 수 있는 폭 너머까지 훑어 찾는다: 어두운 줄 무리(칸 테두리·검게 칠한 칸의 끝) 바로 너머가 곧은 밝은
# 띠(칸 사이 여백)인 자리. 밝은 바탕의 글은 그 무리가 시작하는 줄에서, 어두운 바탕의 글은 무리가 끝나는 줄에서 막힌다
_SPAN_INSET_RATIO = 0.05   # 상자 끝에서 안쪽으로 들어가 훑기 시작하는 폭 (원문 글자 크기의 배)
_SPAN_INSET_MIN_PX = 4
_SPAN_MIN_SHARE = 0.7      # 벽 사이가 원래 상자 높이의 이 배에 못 미치면 벽을 잘못 본 것으로 치고 따르지 않는다


def _edge_wall(rows, dark_background):
    """rows(상자 끝 안쪽에서 바깥으로 나가는 순서의 가로줄들)에서 칸 벽에 막히는 줄 번호 — 벽이 없으면 None.
    어두운 줄·밝은 띠의 기준은 _wall_sides와 같다."""
    dark = (rows < 96).mean(axis=1) >= 0.7
    light = (rows >= _LIGHT_LUMA).mean(axis=1) >= _WALL_GUTTER_SHARE
    start = None
    for at in range(len(dark)):
        if dark[at]:
            start = at if start is None else start
            continue
        if start is None:
            continue
        for skip in range(_WALL_BLUR_PX + 1):
            band = light[at + skip:at + skip + _WALL_GUTTER_PX]
            if len(band) == _WALL_GUTTER_PX and band.all():
                return at if dark_background else start
        start = None
    return None


def _column_span(page_gray, text_box, font_size):
    """세로로 쓰는 단이 놓일 수 있는 (위 끝, 아래 끝) — 위아래 어느 쪽에도 가까운 칸 벽·쪽 끝이 없으면 None."""
    height, width = page_gray.shape
    x1, y1, x2, y2 = (float(v) for v in text_box[:4])
    left, right = max(0, int(x1)), min(width, max(int(x1) + 1, int(x2)))
    if right <= left or y2 <= y1:
        return None
    half = (y2 - y1) * _VERTICAL_TOLERANCE_RATIO / 2
    margin = _wall_rim(font_size)
    inset = int(max(_SPAN_INSET_MIN_PX, _SPAN_INSET_RATIO * float(font_size or 0)))
    reach = inset + int(math.ceil(half + margin)) + _WALL_BLUR_PX + _WALL_GUTTER_PX
    dark = _on_dark_background(page_gray, text_box)
    band = page_gray[:, left:right]

    def blocked(rows):
        """rows에서 막히는 줄 번호 — 벽이 없어도 쪽 끝에서 잘렸으면 그 끝."""
        at = _edge_wall(rows, dark)
        return len(rows) if at is None and len(rows) < reach else at

    above = min(height, max(0, int(y1) + inset))  # 이 줄 바로 위부터 위로 훑는다
    below = min(height, max(0, int(math.ceil(y2)) - inset))  # 이 줄부터 아래로 훑는다
    up, down = blocked(band[max(0, above - reach):above][::-1]), blocked(band[below:below + reach])
    if up is None and down is None:
        return None
    top = y1 - half if up is None else max(y1 - half, above - up + margin)
    bottom = y2 + half if down is None else min(y2 + half, below + down - margin)
    return (top, bottom) if bottom - top >= _SPAN_MIN_SHARE * (y2 - y1) else None


def plan_freeform_text(element, bubble_text_rects, img_size, font_path, style, page_gray=None, screen_row=False,
                       fit: Optional[FreeformFit] = None, neighbors=(), bubbles=(), follow: Optional[float] = None):
    """(계획, 목표 영역) — 자리를 넓혔으면 목표 영역 폭은 넓힌 폭이다. screen_row: 화면 글줄 묶음에 든 줄인지
    (FreeformGeometry.screen_row), fit이 없으면 설정값. neighbors는 그 쪽의 다른 말풍선 밖 글 상자, bubbles는 말풍선 상자 —
    자리를 넓힐 때와 세로로 길쭉한 상자의 가로 덩어리를 놓을 때 피한다. follow: 같은 칸의 다른 글이 세로로 쓰일 때, 이 글도
    세로가 가로 크기의 이 배 이상이면 따라 세로로 쓴다."""
    fit = fit or FreeformFit.from_config()
    geometry = resolve_freeform_geometry(element, page_gray=page_gray, fit=fit, neighbors=(*neighbors, *bubbles),
                                         screen_row=screen_row)
    geometry, (wrapped_text, font_size) = _fit_freeform(element, geometry, font_path, style, fit)

    def across(geometry):
        return place_freeform_plan(element, geometry, wrapped_text, font_size, False, None, font_path, style,
                                   bubble_text_rects, img_size)

    plan = across(geometry)
    if screen_row or not is_column_box(element.text_box) or not (element.translated_text or "").strip():
        return plan, geometry
    drop, yield_ratio = _settle_block(element, plan, page_gray, bubble_text_rects, neighbors, bubbles, img_size)
    if follow is not None:
        yield_ratio = follow if yield_ratio is None else min(yield_ratio, follow)
    column = _upright_column(element, geometry, plan, font_path, style, yield_ratio)
    if column is not None:
        return place_freeform_plan(element, geometry, column[0], column[1], True, column[2], font_path, style,
                                   bubble_text_rects, img_size), geometry
    if drop > 0:
        geometry = replace(geometry, drop=drop)
        plan = across(geometry)
    return plan, geometry


def is_column_box(box):
    """세로로 길쭉한 상자인가 — 원문이 세로 한 단이던 자리 (_COLUMN_ASPECT)."""
    x1, y1, x2, y2 = box[:4]
    return x2 > x1 and (y2 - y1) >= _COLUMN_ASPECT * (x2 - x1)


def _beside_column(box, rect, neighbors, gap):
    """가로 덩어리(rect)가 나란히 선 옆 단 — 세로로 길쭉한 다른 말풍선 밖 글 상자 — 쪽으로 사이 틈의 절반 넘게 퍼지는지.
    덩어리를 단 안 어디에 놓아도 답이 같다: 옆 단의 글과 한 덩어리처럼 섞여 읽힌다."""
    x1, y1, x2, y2 = box
    for other in neighbors:
        nx1, ny1, nx2, ny2 = (float(v) for v in other[:4])
        if not is_column_box(other) or rects_intersect(box, (nx1, ny1, nx2, ny2)):
            continue
        if min(y2, ny2) - max(y1, ny1) <= _BESIDE_MIN_SHARE * min(y2 - y1, ny2 - ny1):
            continue
        if nx1 >= x2 and rect[2] - x2 > max(0.0, (nx1 - x2 - gap) / 2):
            return True
        if nx2 <= x1 and x1 - rect[0] > max(0.0, (x1 - nx2 - gap) / 2):
            return True
    return False


def _block_clash(box, rect, occupied, neighbors, bubbles, img_size, gap, size):
    """그 자리의 가로 덩어리(rect)가 쪽 밖으로 나가거나 이미 그린 글(occupied)·옆 글 상자(neighbors)·옆 말풍선
    상자(bubbles)에 닿는지. 옆 글 쪽으로는 사이 틈의 절반 앞까지, 말풍선 쪽으로는 틈에서 gap의 절반을 남긴 데까지 퍼질 수
    있다. 원래 상자(box)와 이미 겹쳐 있는 상자는, 원래 상자의 가운데를 품은 것(글이 그 안에 든 말풍선)이 아니면 덩어리가 원래
    상자보다 gap의 절반 넘게 더 파고들 때 닿는 것으로 친다."""
    x1, y1, x2, y2 = box
    left, top, right, bottom = rect
    if left < 0 or top < 0 or right > img_size[0] or bottom > img_size[1]:
        return True
    if any(rects_intersect((left - gap / 2, top, right + gap / 2, bottom), other) for other in occupied):
        return True
    for others, shared in ((neighbors, True), (bubbles, False)):
        for other in others:
            nx1, ny1, nx2, ny2 = (float(v) for v in other[:4])
            if min(ny2, bottom) - max(ny1, top) <= _BESIDE_MIN_SHARE * size:
                continue
            if rects_intersect(box, (nx1, ny1, nx2, ny2)):
                holds = nx1 <= (x1 + x2) / 2 <= nx2 and ny1 <= (y1 + y2) / 2 <= ny2
                deeper = (min(right, nx2) - max(left, nx1)) - max(0.0, min(x2, nx2) - max(x1, nx1))
                if not holds and deeper > gap / 2:
                    return True
                continue
            if nx1 >= x2:
                room = (nx1 - x2 - gap) / 2 if shared else nx1 - x2 - gap / 2
                if right - x2 > max(0.0, room):
                    return True
            elif nx2 <= x1:
                room = (x1 - nx2 - gap) / 2 if shared else x1 - nx2 - gap / 2
                if x1 - left > max(0.0, room):
                    return True
            elif rects_intersect(rect, (nx1, ny1, nx2, ny2)):
                return True
    return False


def _art_share(page_gray, rect, box, size):
    """가로 덩어리(rect)가 원래 상자(box) 밖에서 덮는 곳 가운데 같은 높이의 상자 안 바탕과 밝기가 다른 화소의 몫
    (_ART_LUMA_GAP) — 잴 그림이 없거나 덮는 곳이 덩어리 넓이의 _ART_MIN_AREA배에 못 미치면 0."""
    if page_gray is None:
        return 0.0
    page_height, page_width = page_gray.shape
    bx1, by1, bx2, by2 = (int(round(v)) for v in box)
    top, bottom = max(0, int(rect[1]), by1), min(page_height, int(math.ceil(rect[3])), by2)
    left, right = max(0, min(int(rect[0]), bx1)), min(page_width, max(int(math.ceil(rect[2])), bx2))
    if bottom - top < 4 or right - left < 4:
        return 0.0
    sigma = max(_ART_BLUR_MIN_PX, _ART_BLUR_EM * size)
    pad = int(3 * sigma)
    y0, x0 = max(0, top - pad), max(0, left - pad)
    patch = page_gray[y0:min(page_height, bottom + pad), x0:min(page_width, right + pad)].astype(np.float32)
    blurred = cv2.GaussianBlur(patch, (0, 0), sigma)[top - y0:bottom - y0, left - x0:right - x0]
    inside = blurred[:, max(0, bx1 + 2 - left):max(0, bx2 - 2 - left)]
    if inside.size == 0:
        return 0.0
    outside = np.zeros(blurred.shape, dtype=bool)
    outside[:, max(0, int(rect[0]) - left):max(0, int(math.ceil(rect[2])) - left)] = True
    outside[:, max(0, bx1 - 2 - left):max(0, bx2 + 2 - left)] = False
    if int(outside.sum()) < _ART_MIN_AREA * (rect[2] - rect[0]) * (rect[3] - rect[1]):
        return 0.0
    return float((np.abs(blurred[outside] - float(np.median(inside))) > _ART_LUMA_GAP).mean())


def _settle_block(element, plan, page_gray, occupied, neighbors, bubbles, img_size):
    """(내릴 폭, 세로에 자리를 내줄 크기 비율) — 세로로 길쭉한 상자에 놓은 가로 계획의 덩어리를 원래 단의 위 끝에서 아래로
    내릴 폭과, 가로로 놓을 자리가 마땅치 않을 때 세로가 가로 크기의 몇 배 이상이면 세로로 쓸지 (자리가 있으면 None).

    나란히 선 옆 단 쪽으로 퍼지는 덩어리는 놓을 자리가 없다 (_beside_column). 그 밖에는 위 끝부터 내려가며 다른 글·말풍선에
    닿지 않고 쪽 안에 드는 자리(_block_clash)를 모아, 그 가운데 가장 위 자리에 놓는다. 그 자리가 그림을 덮으면(_art_share가
    _ART_CLEAN 초과) 더 아래에서 덩어리 둘레까지 그림이 없는 가장 위 자리를 찾아 내리고, 그런 자리가 없으면 덮는 몫에 따라
    세로에 자리를 내준다. 기울어진 덩어리는 위 끝이 상자 위로 올라가 있어 상자 위 끝에서부터 본다. 상자보다 긴 덩어리는
    가운데에 놓여 있어 내리지 않는다."""
    box = tuple(float(v) for v in element.text_box[:4])
    rect = plan.initial_bbox
    if rect is None:
        return 0.0, None
    size = float(plan.font_size)
    gap = _BLOCK_GAP_EM * size
    if _beside_column(box, rect, neighbors, gap):
        return 0.0, _COLUMN_FAIL_RATIO
    first = max(0.0, box[1] - rect[1])
    last = first + max(0.0, (box[3] - box[1]) - (rect[3] - rect[1]))
    step = max(_SLIDE_MIN_STEP_PX, _SLIDE_STEP_EM * size)
    drops = [first]
    if rect[1] <= box[1] + 1:
        while drops[-1] + step < last:
            drops.append(drops[-1] + step)
        if last > drops[-1]:
            drops.append(last)

    def at(drop, pad=0.0):
        return rect[0] - pad, rect[1] + drop - pad, rect[2] + pad, rect[3] + drop + pad

    free = [drop for drop in drops if not _block_clash(box, at(drop), occupied, neighbors, bubbles, img_size, gap, size)]
    if not free:
        return 0.0, _COLUMN_FAIL_RATIO
    share = _art_share(page_gray, at(free[0]), box, size)
    if share <= _ART_CLEAN:
        return free[0], None
    pad = _SLIDE_PAD_EM * size
    for drop in free[1:]:
        if max(_art_share(page_gray, at(drop), box, size), _art_share(page_gray, at(drop, pad), box, size)) <= _ART_CLEAN:
            return drop, None
    if share > _ART_COVERED and plan.text.count("\n") + 1 >= _COLUMN_TOWER_LINES:
        return free[0], _COLUMN_COVERED_RATIO
    return free[0], _COLUMN_ART_RATIO if share > _ART_HEAVY else 1.0


def _upright_column(element, geometry, plan, font_path, style, yield_ratio):
    """(세로 글, 크기, 단 높이) — 세로로 길쭉한 상자의 가로 계획 대신 쓸 한 단 세로, 가로 그대로 두면 None.

    세로로 쓰는 때: 가로가 낱말 중간에서 여러 번 끊기거나(_COLUMN_MIN_BREAKS) 짧은 말을 어쩔 수 없이 끊었을 때, 가로가
    세로보다 눈에 띄게 작을 때(_COLUMN_SIZE_RATIO, 말풍선의 원문 기준 문턱 — bubble_vertical_rescue), 가로가 여러 줄로
    쌓이는데 세로 한 단이 그 크기로 들어갈 때(_COLUMN_STACK_LINES), 가로로 놓을 자리가 마땅치 않을 때(yield_ratio —
    _settle_block, 한 묶음의 다른 단이 세로일 때). 세로가 읽을 수 있는 크기로 들어가지 않으면 가로 그대로다."""
    if not config.ENABLE_VERTICAL_TEXT:
        return None
    x1, y1, x2, y2 = element.text_box[:4]
    span = geometry.column_span
    column_height = span[1] - span[0] if span is not None else (y2 - y1) * (1 + _VERTICAL_TOLERANCE_RATIO)
    across = _horizontal_fit_request(element, geometry.target_width, geometry.target_height, font_path, style,
                                     in_bubble=False)
    request = replace(across, target_width=x2 - x1, target_height=column_height)
    # 세로로 쓸지는 쉼표·마침표를 한 칸으로 친 세로 크기로 견주고, 쓰기로 하면 제 칸으로 다시 맞춘다
    with full_cell_marks():
        _, size, fits = find_best_fit_font_vertical(request)
    if not fits or size < config.MIN_READABLE_TEXT_SIZE:
        return None
    flat = plan.font_size
    word = short_word_split(element, plan.text)
    if not ((count_midword_breaks(element.translated_text, plan.text) >= _COLUMN_MIN_BREAKS
             and size >= _COLUMN_FAIL_RATIO * flat)
            or (word is not None and not fits_target(across, word, flat) and size >= _COLUMN_SHORT_WORD_RATIO * flat)
            or flat < _COLUMN_SIZE_RATIO * size
            or bubble_vertical_rescue(element, flat, size)
            or (plan.text.count("\n") + 1 >= _COLUMN_STACK_LINES and size >= flat)
            or (yield_ratio is not None and size >= yield_ratio * flat)):
        return None
    text, size, _ = find_best_fit_font_vertical(request)
    return text, size, column_height


# 넓힐 폭은 원래 폭과 넓혀도 되는 가장 넓은 폭 사이에서 이분 탐색으로 찾되, 범위가 이 픽셀 안으로 좁혀지면 멈춘다
_WIDEN_PRECISION_PX = 4.0


def _fit_freeform(element, geometry, font_path, style, fit: FreeformFit):
    """(목표 영역, (줄바꿈 텍스트, 글자 크기)) — 가로 글이 원래 자리에서 fit.goal_size보다 작아지거나 낱말 중간에서 끊기면
    자리를 넓혀, 그 크기로 끊김 없이 들어가는 가장 좁은 폭으로 다시 맞춘다. 가장 넓게 넓혀도 안 되면 가장 넓은 폭의 결과,
    넓혀도 나아지지 않으면(끊김이 줄지 않고 커지지도 않으면) 원래 결과. 가운데에 놓고는 그렇게 안 되면 한쪽으로만 넓히는 자리
    (geometry.one_sided)로도 맞춰 보고, 낱말 중간 끊김이 줄거나 줄 수를 줄이지 않고도 더 커질 때 그쪽을 쓴다 (여러 줄을 긴
    한 줄로 펴서 원문 자리를 멀리 벗어나지 않게)."""
    goal = fit.goal_size(element.font_size)

    def settled(result):
        return result[1] >= goal and not count_midword_breaks(element.translated_text, result[0])

    def rank(result):
        return count_midword_breaks(element.translated_text, result[0]), -result[1]

    def fit_at(width):
        return _fit_across(element, width, geometry.target_height, font_path, style)

    def widened(geometry):
        fitted = fit_at(geometry.target_width)
        if geometry.max_width is None or geometry.screen_row or settled(fitted):
            return geometry, fitted
        widest = fit_at(geometry.max_width)
        if rank(widest) >= rank(fitted):
            return geometry, fitted
        if not settled(widest):
            return replace(geometry, target_width=geometry.max_width), widest
        narrow, wide, best = geometry.target_width, geometry.max_width, widest
        while wide - narrow > _WIDEN_PRECISION_PX:
            width = (narrow + wide) / 2
            trial = fit_at(width)
            if settled(trial):
                wide, best = width, trial
            else:
                narrow = width
        return replace(geometry, target_width=wide), best

    centred = widened(geometry)
    if geometry.one_sided is None or settled(centred[1]):
        return centred
    other = widened(geometry.one_sided)
    breaks, other_breaks = (count_midword_breaks(element.translated_text, result[0]) for result in (centred[1], other[1]))
    bigger = (other_breaks == breaks and other[1][1] > centred[1][1]
              and other[1][0].count("\n") >= centred[1][0].count("\n"))
    return other if other_breaks < breaks or bigger else centred


def place_freeform_plan(element, geometry, wrapped_text, font_size, vertical, column_height,
                        font_path, style, bubble_text_rects, img_size, columns=1):
    """이미 정해진 줄바꿈/크기/방향으로 프리텍스트 계획을 배치한다.

    plan_freeform_text의 배치 단계이자, 식자 검수가 줄바꿈·크기 대안을 같은
    규칙(붙는 쪽·겹침 회피·페이지 클램프)으로 다시 놓을 때 쓰는 진입점.
    """
    attachment = geometry.attachment

    # 세로 배치는 피팅과 같은 단 높이·단 수로 측정하고, 가로 배치는 가로 측정 함수를 사용한다.
    if vertical:
        text_w, text_h = measure_vertical_text(
            wrapped_text, font_path, font_size, style,
            max_column_height=column_height,
            max_columns=columns,
        )
    else:
        text_w, text_h = measure_text(wrapped_text, font_path, font_size, style)

    x1, y1, x2, y2 = element.text_box
    # 가로로 긴 상자의 가로 글은 위아래·좌우 모두 원래 상자 가운데에 (화면 글줄 묶음에 든 줄은 빼고), 줄을 벽에 맞추지 않는
    # 글도 좌우로는 상자 가운데에 놓는다 — 이런 글의 붙는 쪽은 글이 상자 폭을 넘칠 때 어느 쪽으로 넘칠지만 정한다
    wide = not vertical and (x2 - x1) >= _WIDE_FREEFORM_ASPECT * (y2 - y1) and not geometry.screen_row
    if (wide or not geometry.flush) and text_w <= x2 - x1:
        attachment = Attachment.NONE
    if vertical:
        center_y = (y1 + y2) / 2
        if geometry.column_span is not None:
            # 칸 벽·쪽 끝이 가까운 쪽으로는 넘기지 않는다 — 단이 그 범위보다 길면 범위 가운데에
            top, bottom = geometry.column_span
            center_y = (min(max(center_y, top + text_h / 2), bottom - text_h / 2) if text_h <= bottom - top
                        else (top + bottom) / 2)
    else:
        box_h = y2 - y1
        if text_h > box_h or wide:
            # 번역문이 박스보다 길면 위아래로 균등하게 넘치게 (top-anchor면
            # 아래로만 넘쳐 페이지 하단 안내문 등이 가장자리에 밀착/잘림)
            center_y = (y1 + y2) / 2
        else:
            # 위 끝에 놓는다 — 세로로 길쭉한 상자에서는 단 안의 빈 자리를 찾아 내린 만큼 아래에 (geometry.drop)
            center_y = y1 + min(geometry.drop, box_h - text_h) + text_h / 2

    # 세로 배치는 자체 중심을 쓰고, 가로 배치는 붙는 쪽 끝에 덩어리를 놓는다 — 줄은 그쪽이 칸 벽일 때만(geometry.flush) 그
    # 끝에 맞춰 쓴다
    if vertical or attachment == Attachment.NONE:
        align, anchor = "center", "mm"
        anchor_x = (x1 + x2) / 2
        initial_bbox = (
            anchor_x - text_w / 2,
            center_y - text_h / 2,
            anchor_x + text_w / 2,
            center_y + text_h / 2,
        )
    elif attachment == Attachment.LEFT:
        align, anchor = ("left" if geometry.flush else "center"), "lm"
        anchor_x = x1 - _attached_margin(geometry, 0, font_size)
        initial_bbox = (anchor_x, center_y - text_h / 2, anchor_x + text_w, center_y + text_h / 2)
    else:  # Attachment.RIGHT
        align, anchor = ("right" if geometry.flush else "center"), "rm"
        anchor_x = x2 + _attached_margin(geometry, 1, font_size)
        initial_bbox = (anchor_x - text_w, center_y - text_h / 2, anchor_x, center_y + text_h / 2)

    if abs(element.angle) > config.MIN_ROTATION_ANGLE:
        # 기울어진 글은 렌더러가 글 덩어리 가운데를 중심으로 돌려 그린다(compose_rotated_text_layer, 세로는
        # compose_vertical_text_layer) — 붙는 쪽 끝을 유지하도록 회전 뒤 덩어리의 가운데 기준점으로 옮긴다.
        # 겹침 회피와 페이지 경계 제한에도 회전 뒤 덩어리 크기를 사용한다.
        rad = math.radians(abs(element.angle))
        block_w = text_w * math.cos(rad) + text_h * math.sin(rad)
        block_h = text_w * math.sin(rad) + text_h * math.cos(rad)
        if anchor == "lm":
            left = anchor_x
        elif anchor == "rm":
            left = anchor_x - block_w
        else:
            left = anchor_x - block_w / 2
        anchor = "mm"
        anchor_x = left + block_w / 2
        initial_bbox = (left, center_y - block_h / 2, left + block_w, center_y + block_h / 2)

    adj_x, adj_y = _adjust_freeform_position(initial_bbox, anchor_x, center_y, bubble_text_rects, img_size)

    return TextRenderPlan(
        text=wrapped_text,
        font_path=font_path,
        font_size=font_size,
        style=style,
        center_x=adj_x,
        center_y=adj_y,
        angle=element.angle,
        align=align,
        anchor=anchor,
        vertical=vertical,
        vertical_column_height=column_height,
        initial_bbox=initial_bbox,
        vertical_columns=columns if vertical else 1,
    )
