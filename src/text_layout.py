"""번역문의 글꼴 스타일·목표 영역·방향·정렬을 정하고 렌더 계획을 만든다.

말풍선과 말풍선 밖 글자의 스타일을 선택하고, 줄바꿈·글자 크기는 text_wrapping과 text_fitting으로 구한다.
가로가 기본이고, 한 단 세로로 쓸지는 말풍선과 말풍선 밖 글 모두 stands_upright 하나로 정한다.
말풍선 밖 글자도 가로가 기본이며, 세로로 길쭉한 상자의 글만 가로 계획이 안 될 때 한 단 세로로 쓴다. 칸 경계·붙음 방향·겹침을
반영해 배치한다.
결과는 렌더러가 사용하는 TextRenderPlan이다.
"""
import logging
import math
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Optional

import cv2
import numpy as np

from src import config, phrase_rules
from src.freeform_frame import Frame, find_frame, narrow_slat, source_strip
from src.text_fitting import (
    FitRequest,
    count_attached_breaks,
    find_best_fit_font,
    fits_target,
    find_best_fit_font_vertical,
    get_char_ratio_target,
    policy_floor_size,
    rank_wraps_for_size,
    score_wrap_for_size,
    seam_wrap_for_size,
    select_wrap_for_size,
)
from src.fit_boundaries import worsens_breaks
from src.text_renderer import (
    DEFAULT_STYLES, FREEFORM_STYLE, TextStyle, compose_rotated_text_layer, compose_text_layer, full_cell_marks, measure_text,
    measure_vertical_text,
)
from src.text_wrapping import (
    TALL_BUBBLE_MIN_CHARS, TALL_BUBBLE_RATIO, count_lone_tail_breaks, count_midword_breaks,
    count_name_breaks, count_tail_breaks,
    join_predicate_end,
    subject_down_rewraps, count_single_char_lines, is_layout_equivalent, text_density, visible_len, whole_word_rewraps,
    is_stretched_call,
)
from src.utils import rects_intersect
from src.font_strokes import full_embolden_amount, with_font_stroke_floor, synthetic_bold_amount

from src.layout_boundaries import (
    horizontal_clearance as _horizontal_clearance,
    LIGHT_LUMA as _LIGHT_LUMA,
    on_dark_background as _on_dark_background,
    plate_gaps as _plate_gaps,
    WALL_GUTTER_PX as _WALL_GUTTER_PX,
    WALL_GUTTER_SHARE as _WALL_GUTTER_SHARE,
    WALL_BLUR_PX as _WALL_BLUR_PX,
    wall_sides as _wall_sides,
)

logger = logging.getLogger(__name__)

# 사용자 설정과 구분되는 내부 배치 기준.
_VERTICAL_TOLERANCE_RATIO = 0.05
_FREEFORM_MAX_WIDTH_RATIO = 1.1
_FREEFORM_END_MARGIN = 0.35  # 해설 상자 좌우 끝에 붙지 않게
# 가로가 세로의 이 배 이상인 말풍선 밖 상자의 가로 글은 원래 상자 가운데에 놓는다 (place_freeform_plan)
_WIDE_FREEFORM_ASPECT = 2.0
# 다른 말풍선 밖 글의 상자와 이 몫 넘게 겹친 상자에서는 지워진 글자가 누구 것인지 가릴 수 없어 원문 높이를 쓰지 않는다
_SOURCE_MAX_SHARED = 0.05
# 말풍선 밖 글자도 가로가 기본이다. 세로로 길쭉한 상자(세로 ÷ 가로가 _COLUMN_ASPECT 이상 — 원문이 세로 한 단이던 자리)의 글은
# 가로로 맞춰 원래 단 안에서 놓을 자리를 찾고(_settle_block), 그 가로 계획이 안 될 때만 한 단 세로로 쓴다(_upright_column).
# 여러 줄이 되거나 원래 상자 밖으로 퍼지는 것만으로는 세로로 바꾸지 않는다
_COLUMN_ASPECT = 1.5
# 좁은 판의 글은 가로로 쓰면 판 밖으로 나간다 — 세로가 가로 크기의 이 배 이상이면 세로로 쓴다
_SLAT_MIN_RATIO = 0.6
# 높이가 폭의 _STRIP_ASPECT배 이상인 한 단(폭이 글자 크기의 _STRIP_COLUMN_EM배 미만 — 두 단은 글자 둘과 사이 틈이 든다)이 쪽의
# 옆 끝까지 글자 크기의 _STRIP_EDGE_EM배 안에 놓이면 쪽 끝의 긴 띠다 — 가로로 놓을 자리가 없는 글로 본다
_STRIP_ASPECT = 5.0
_STRIP_COLUMN_EM = 2.25
_STRIP_EDGE_EM = 1.0
# 가로가 이 줄 수 이상으로 쌓이는데 세로 한 단이 더 크게 들어가면 세로로 쓴다 — 한 줄로 쓰게 만든 긴 띠다
_COLUMN_STACK_LINES = 5
# 가로 덩어리와 옆 글 사이에 남길 틈 (글자 크기의 배) — 옆의 말풍선 밖 글도 가로로 퍼질 수 있어 사이 빈틈을 반씩 쓴다
_BLOCK_GAP_EM = 0.5
# 옆 상자와 세로로 겹치는 높이가 글자 크기의 이 배(나란한 단끼리는 짧은 단 높이의 이 배)를 넘어야 옆에 있는 것으로 친다
_BESIDE_MIN_SHARE = 0.25
# 가로 덩어리가 덮는 그림은 덩어리가 원래 상자 밖에서 덮는 곳 가운데, 같은 높이의 상자 안 바탕(글자를 지운 자리)과 밝기가
# _ART_LUMA_GAP 넘게 다른 화소의 몫으로 잰다 (_art_share). 망점이 뭉개지게 글자 크기의 _ART_BLUR_EM배(_ART_BLUR_MIN_PX 이상)
# 폭으로 흐린 뒤 재므로, 같은 톤이 옆으로 이어지는 자리는 0에 가깝고 흰 종이 곁의 인물·제목 글자·효과음은 높다. 덮는 곳이
# 덩어리 넓이의 _ART_MIN_AREA배에 못 미치면 재지 않는다. 그 몫이 _ART_CLEAN을 넘으면 더 아래에서 그림이 없는 자리를 찾는다
_ART_LUMA_GAP = 40.0

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
ART_LUMA_GAP = _ART_LUMA_GAP
_ART_BLUR_EM = 0.125

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
ART_BLUR_EM = _ART_BLUR_EM
_ART_BLUR_MIN_PX = 2.0

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
ART_BLUR_MIN_PX = _ART_BLUR_MIN_PX
_ART_MIN_AREA = 0.08
_ART_CLEAN = 0.10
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
    vertical: bool = False  # 세로쓰기는 늘 한 단이다 (text_renderer.layout_vertical_columns)
    initial_bbox: Optional[tuple] = None
    opening: Optional[tuple[int, float]] = None  # 독립 첫 줄의 크기와 본획 폭 하한
    lead_offset: tuple[int, int] = (0, 0)  # 첫 줄의 오른쪽·위 이동; 본문은 고정
    # 크기 통일에는 원래 계획을 쓰고 검수에서만 두 계획을 견준다.
    line_join: Optional[tuple["TextRenderPlan", "TextRenderPlan"]] = None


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
    line_piece: bool = False  # 한 줄에서 갈라 낸 조각 — 제 상자 왼쪽 끝에서 시작해 한 줄로, 위아래는 줄 가운데에 쓴다
    max_width: Optional[float] = None  # 자리를 넓혀도 되는 가장 넓은 폭 (FreeformFit.widen_max·칸 테두리) — None이면 넓히지 않는다
    # 가운데에 놓고는 자리가 모자랄 때 대신 써 볼 자리 — 좁은 쪽에 붙여 넓은 쪽으로만 넓힌다 (_fit_freeform이 고른다)
    one_sided: Optional["FreeformGeometry"] = None
    # 세로로 쓰는 단이 놓일 수 있는 (위 끝, 아래 끝) — 칸 벽이나 쪽 끝이 가까워 원래 상자를 위아래로 똑같이 넘길 수 없을 때만
    # (_column_span). None이면 원래 상자 가운데에 놓고 위아래로 똑같이 넘긴다
    column_span: Optional[tuple] = None
    # 세로로 길쭉한 상자에 놓는 가로 덩어리를 원래 단의 위 끝에서 아래로 내리는 폭 (_settle_block) — 검수가 줄바꿈·크기 대안을
    # 다시 놓을 때도 같은 자리에서 시작한다
    drop: float = 0.0
    # 원문 글자의 세로 가운데 (쪽 y, glyph_metrics.source_ink_middle) — 세로로 길쭉하지 않은 상자에서만. 가로로 넓은 상자의 글과
    # 한 줄로 끝나는 글을 위 끝 대신 이 높이에 놓는다
    source_middle: Optional[float] = None
    # 원문이 한 줄인 기운 화면 글줄이 시작하던 자리 (쪽 x, y — glyph_metrics.slanted_row_start) — 이 자리를 지나는 원문 줄 위에 놓는다
    row_start: Optional[tuple] = None
    frame: Optional[Frame] = None
    grown_from: int = 0  # 빈 바탕으로 더 넓혀 키운 글의 키우기 전 크기 (_grown_on_plain) — 키우지 않았으면 0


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
# 글은 흑백 실측이 정한 테두리색이 몸통색과 밝기 차 _TINT_RIM_CONTRAST 이상일 때 그 색을 그대로 두고, 지운 그림으로 글자에 닿은
# 희거나 검은 테두리를 확인한 글은(look["tint"]["rim"]) 그 색으로 두른다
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
    return replace(shaded or style, color=tuple(int(v) for v in tint["rgb"]), stroke_color=tint.get("rim") or rim,
                   hollow_body=bool(look.get("filled")))


def _shade_look(style, look, freeform, font_size, stroke_px):
    """흑백 실측을 반영한 모양, 반영할 게 없으면 None.

    흰 글자면 글자색과 테두리색을 맞바꾸고, 원문에 외곽선이 있으면 그 두께로 두른다(skia 테두리는 윤곽선 양쪽에
    그려지므로 두 배). 검은 글자에 외곽선이 없는 말풍선 글자는 그대로 둔다. 극성을 '글자 영역에 많은 색'으로만
    짐작한 경우(basis="ink")는 쓰지 않고, plain·outline·halo·model·erased 근거만 반영한다 (halo·model·erased는 글자색만 알려 준다).
    stroke_px(그리는 글꼴의 획 폭)가 오고 원문 채움의 획 두께(look["fill_px"])를 알면, 그리는 획이 원문 획보다 가는
    만큼 외곽선도 줄인다 — 원문 폭 그대로 두르면 가는 글꼴에서는 테두리가 글자를 덮는다.
    """
    if not look or not look.get("polarity"):
        return None
    if look.get("basis") not in ("plain", "outline", "halo", "model", "erased"):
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
    # 가로획이 가는 해설체는 글꼴을 유지하고 굵기 점수에 따라 획을 키운다.
    amount = synthetic_bold_amount(element.font_style, getattr(element, "stroke_gain", None)) or 0.0
    if element.font_style == "narration" and element.plain_style == "narration" and element.stroke_gain:
        amount = round(element.stroke_gain * full_embolden_amount(element.font_style), 2)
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
        keep_lines=element.keeps_breaks,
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


# 갈린 낱말이나 한 음절로 남은 용언 끝줄을 붙이려고 줄여도 되는 크기의 하한 (지금 크기에 대한 비율)
WHOLE_WORD_SHRINK_RATIO = 0.9


def kinder_wrap_alternatives(element, target_width, target_height, font_path, style, font_size, current_text, limit,
                             in_bubble=True):
    """읽기 편하게 고친 줄바꿈 대안 (줄바꿈, 크기) — 목표 영역 안에 들어가는 것만, 큰 크기부터. 다른 낱말과 줄을 같이
    쓰다가 갈린 낱말을 통째로 놓거나 말풍선의 한 음절 용언 끝줄을 붙여 본다(WHOLE_WORD_SHRINK_RATIO배까지).
    꾸밈절과 갈린 주어를 내리는 배치는 같은 크기에서만 본다."""
    if limit <= 0 or "\n" not in (current_text or ""):
        return []
    source = element.translated_text or ""

    def cuts(text):
        return count_midword_breaks(source, text) + count_lone_tail_breaks(source, text)

    broken = cuts(current_text)
    whole = [text for text in whole_word_rewraps(source, current_text) if cuts(text) < broken] if broken else []
    ending = join_predicate_end(source, current_text) if in_bubble else None
    if ending:
        whole.append(ending)
    down = subject_down_rewraps(source, current_text)
    if not whole and not down:
        return []
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    size = int(font_size)
    out = [(text, size) for text in whole + down if fits_target(req, text, size)]
    low = max(math.ceil(size * WHOLE_WORD_SHRINK_RATIO), config.MIN_FONT_SIZE)
    for smaller in range(size - 1, low - 1, -1):
        out += [(text, smaller) for text in whole if fits_target(req, text, smaller)]
    return out[:limit]


# 화면 속 채팅·슈퍼챗 한 줄 — 원문이 가로 한 줄(상자 폭이 높이의 3배 이상, 높이가 글자 크기의 1.8배 미만)이고 흰 글자면
# 한국어도 한 줄로, 왼쪽 정렬로 쓴다 (여러 줄로 흩으면 띠 밖으로 나간다). 검은 윤곽을 두른 흰 글은 띠 위의 글이 아니라 뺀다. 줄여서 한 줄에 들어갈 때만(원문 크기의 0.6배 이상)
_CHAT_MIN_ASPECT = 3.0
_CHAT_MAX_LINE_RATIO = 1.8
_CHAT_MIN_SIZE_RATIO = 0.6
_CHAT_END_MARGIN = 0.35


def is_chat_line(element):
    x1, y1, x2, y2 = element.text_box[:4]
    look = getattr(element, "look", None) or {}
    text = element.translated_text or ""
    outlined = look.get("outline") or (look.get("white") or {}).get("ringed")
    return (look.get("polarity") == "light" and not outlined and "\n" not in text and element.font_size
            and (x2 - x1) >= _CHAT_MIN_ASPECT * (y2 - y1) and (y2 - y1) < _CHAT_MAX_LINE_RATIO * element.font_size)


def _single_line_fit(element, target_width, font_path, style, within_box=True):
    """한 줄로 들어가는 가장 큰 크기 (원문 크기·최대 글자 크기 이하), 너무 작아지면 None. 위아래에 원고 줄을 남긴 한 줄은 줄을 바꾸면
    남긴 줄을 덮으므로 읽을 수 있는 크기까지 줄인다.

    폭은 원래 상자 폭에서 끝 여백(글자 크기의 _CHAT_END_MARGIN배)을 뺀 만큼까지만 — 띠 끝에 붙지 않게. within_box가
    거짓이면 목표 폭을 그대로 쓴다 (한 줄에서 갈라 낸 조각 — 목표 폭이 다음 조각 앞까지다).
    """
    box_width = element.text_box[2] - element.text_box[0]
    size = int(min(element.font_size, config.MAX_FONT_SIZE))

    def room(px):
        return min(target_width, box_width) - _CHAT_END_MARGIN * px if within_box else target_width

    width, _ = measure_text(element.translated_text, font_path, size, style)
    if width > room(size):
        size = int(size * room(size) / max(width, 1.0))
        while size > 1 and measure_text(element.translated_text, font_path, size, style)[0] > room(size):
            size -= 1
    least = 0 if element.bounded_piece and element.style_source_box else _CHAT_MIN_SIZE_RATIO * element.font_size
    return size if size >= max(config.MIN_READABLE_TEXT_SIZE, least) else None


# 글은 가로가 기본이다. 한 단 세로는 가로로 쓰느라 글씨가 작아 보이거나 놓을 자리가 마땅치 않을 때만 쓴다 — 가로가 원문 크기와 세로
# 한 단 크기 가운데 작은 쪽의 _ACROSS_MIN_RATIO배에 못 미치거나, 그 크기까지 줄여도 낱말이 망가지거나(ruins_word), 놓을 자리가 없거나,
# 그림을 덮는데 비킬 자리가 없을 때다. 뒤의 세 경우에도 세로로 쓰느라 글씨가 크게 작아지면 가로로 둔다 — 낱말이 망가지거나 그림을
# 덮을 때는 _RUINED_MIN_RATIO배, 자리가 없을 때는 DIRECTION_MIN_RATIO배 이상이어야 세로로 쓴다. 말풍선 밖 글의 가로는 원래 상자
# 밖으로 넓혀 크게 맞춘 것이라, 낱말이 망가지면 _DIRECTION_LOW_RATIO배까지 봐준다. 세로가 원문보다 크게 들어간다거나 원문이
# 세로였다는 것은 까닭이 아니다
DIRECTION_MIN_RATIO = 0.75
_ACROSS_MIN_RATIO = 0.82
_DIRECTION_LOW_RATIO = 0.7
_RUINED_MIN_RATIO = 0.9
_RUINED_MIN_BREAKS = 2
_DRAWN_OUT_CRY = re.compile(r"([가-힣])\1{2,}")
# 낱말을 온전히 두는 줄바꿈을 찾을 때 크기마다 점수순으로 살필 줄바꿈 수
_WHOLE_WORD_WRAPS = 8
# 짧은 말로 보는 문자·숫자 수. 짧은 말은 띄어쓰기가 아닌 자리에서 줄이 바뀌어 앞줄이나 뒷줄에 글자가 하나만 남은 것도 낱말
# 끊김으로 본다 (긴 말에서는 끊어도 되는 활용 꼬리 앞이어도, 짧은 말에서는 글자 하나가 떨어져 보인다)
_SHORT_WORD_MAX_LETTERS = 6
# 글 전체가 이만큼 이하의 한글 낱말 하나면, 글자를 하나만 떼어 놓지 않았어도 낱말 가운데의 줄바꿈을 같은 끊김으로 본다
# (반으로 갈라 쓰는 네 글자 이름은 빼고)
_LONE_WORD_MAX_LETTERS = 5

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
    """글 전체가 띄어쓰기 없는 짧은 한글 낱말 하나인지 — 이런 말은 가운데를 갈라 두 줄로 쓰면 다른 두 낱말처럼 읽힌다.
    한 글자를 길게 되풀이한 비명은 그렇지 않아 뺀다."""
    letters = [ch for ch in word if ch.isalnum()]
    return (" " not in word and 2 <= len(letters) <= _LONE_WORD_MAX_LETTERS
            and all("가" <= ch <= "힣" for ch in letters) and not phrase_rules.cry_middles(word))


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


def ruins_word(element, horizontal_text):
    """가로 줄바꿈이 낱말을 망가뜨리는지 — 짧은 말에서 글자 하나가 떨어졌거나, 낱말이 _RUINED_MIN_BREAKS번 이상 갈렸거나,
    이름·지명 안에서 줄이 바뀌었다. 네 글자를 반으로 가른 두 줄은 이름이어도 망가뜨린 것이 아니다."""
    source = element.translated_text or ""
    letters = [sum(map(str.isalnum, line)) for line in (horizontal_text or "").split("\n")]
    if letters == [2, 2]:
        return False
    if count_name_breaks(source, horizontal_text or "") > 0:
        return True
    if _DRAWN_OUT_CRY.search(source):
        # 한 글자를 되풀이해 늘인 비명은 어디서 갈라도 다른 낱말로 읽히지 않는다 — 한 글자짜리 줄로 쌓이지만 않으면 된다
        return letters.count(1) > 1
    if count_midword_breaks(source, horizontal_text or "") >= _RUINED_MIN_BREAKS:
        return True
    word = short_word_split(element, horizontal_text)
    return word is not None and _lone_letter_inside_word(word, horizontal_text)


def whole_word_fit(element, target_width, target_height, font_path, style, low, high, in_bubble=True):
    """낱말을 망가뜨리지 않는 줄바꿈으로 목표 영역에 들어가는 가장 큰 가로 (글, 크기) — low 이상 high 이하에서 찾고, 없으면
    None. 조금 더 줄여(WHOLE_WORD_SHRINK_RATIO배까지) 낱말을 하나도 안 끊을 수 있으면 그쪽을 쓴다."""
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, in_bubble)
    source, best = element.translated_text or "", None
    for size in range(int(high), max(math.ceil(low), config.MIN_FONT_SIZE) - 1, -1):
        if best is not None and size < WHOLE_WORD_SHRINK_RATIO * best[1]:
            break
        for _, text in rank_wraps_for_size(req, size)[:_WHOLE_WORD_WRAPS]:
            if not fits_target(req, text, size) or ruins_word(element, text):
                continue
            if not count_midword_breaks(source, text):
                return text, size
            best = best or (text, size)
    return best


def least_across(column_size, source_size):
    """이보다 작게 들어가는 가로는 쓰지 않는 크기 — 원문 크기와 세로 한 단 크기 가운데 작은 쪽의 _ACROSS_MIN_RATIO배."""
    return _ACROSS_MIN_RATIO * min(float(column_size), float(source_size or column_size))


def least_whole(across_size, column_size, source_size):
    """낱말을 망가뜨린 가로 대신 쓸, 낱말을 온전히 둔 가로의 가장 작은 크기 — 그대로 두면 세로가 될 글은 가로로 쓸 수 있는 가장
    작은 크기(least_across)까지, 가로로 남을 글은 조금만(WHOLE_WORD_SHRINK_RATIO배) 줄인다."""
    if column_size >= _RUINED_MIN_RATIO * across_size:
        return least_across(column_size, source_size)
    return WHOLE_WORD_SHRINK_RATIO * across_size


def stands_upright(element, text, across_size, column_size, source_size, ruined=None):
    """가로(text) 대신 한 단 세로로 쓸지. across_size와 column_size는 가로와 세로로 실제로 그릴 크기, source_size는 식자에 들어온
    원문 크기, ruined는 그 가로가 낱말을 망가뜨렸는지 (안 주면 ruins_word). 가로가 _COLUMN_STACK_LINES줄 이상으로 쌓이는 글은 세로가
    더 크면, 부호로 길게 늘여 부른 한 낱말은 가로가 조금(WHOLE_WORD_SHRINK_RATIO배) 넘게 작아지면 세로로 쓴다."""
    if not config.ENABLE_VERTICAL_TEXT:
        return False
    if ruins_word(element, text) if ruined is None else ruined:
        return column_size >= _RUINED_MIN_RATIO * across_size
    if column_size <= across_size:
        return False
    return (across_size < least_across(column_size, source_size)
            or text.count("\n") + 1 >= _COLUMN_STACK_LINES
            or (is_stretched_call(element.translated_text) and across_size < WHOLE_WORD_SHRINK_RATIO * column_size))


def _bubble_vertical_fit(element, target_width, target_height, font_path, style):
    """한 단 세로 (글, 크기) — 말풍선 목표 영역과 원문 글자 상자 모양 중 크게 들어가는 쪽, 안 들어가면 None."""
    if not (element.translated_text or "").strip():
        return None
    request = replace(_horizontal_fit_request(element, target_width, target_height, font_path, style, True),
                      room=None)  # 말풍선 모양 따라 쓰기는 가로 줄만
    x1, y1, x2, y2 = element.text_box[:4]
    best = None
    for width, height in ((target_width, target_height), (x2 - x1, (y2 - y1) * (1 + _VERTICAL_TOLERANCE_RATIO))):
        text, size, fits = find_best_fit_font_vertical(replace(request, target_width=width, target_height=height))
        if fits and (best is None or size > best[1]):
            best = (text, size)
    return best


def _fit_bubble_text(element, target_width, target_height, font_path, style, vertical=False, names=None):
    """말풍선: 가로, vertical이면 한 단 세로 (안 들어가면 가로). 어느 쪽을 쓸지는 page_drawer가 정한다.
    names는 가로 맞춤이 이름·지명을 다루는 방식 (FitRequest.names)."""
    if vertical:
        fit = _bubble_vertical_fit(element, target_width, target_height, font_path, style)
        if fit is not None:
            return *fit, True
    req = _horizontal_fit_request(element, target_width, target_height, font_path, style, True)
    wrapped_text, font_size = find_best_fit_font(req if names is None else replace(req, names=names))
    return wrapped_text, font_size, False


def _fit_across(element, target_width, target_height, font_path, style):
    """말풍선 밖 글의 가로 (줄바꿈 텍스트, 글자 크기) — 화면 속 채팅 한 줄과 한 줄에서 갈라 낸 조각은 한 줄 그대로."""
    piece = bool(element.line_box or element.bounded_piece) and "\n" not in (element.translated_text or "")
    if piece or is_chat_line(element):
        single = _single_line_fit(element, target_width, font_path, style, within_box=not piece)
        if single is not None:
            if element.bounded_piece and not element.line_box:
                # 독립 줄은 위아래의 보존 영역 앞에서 외곽선까지 끝나도록 한다.
                single = min(single, max(1, int(target_height - 2 * style.stroke_width)))
            return element.translated_text, single
    return find_best_fit_font(_horizontal_fit_request(element, target_width, target_height, font_path, style,
                                                      in_bubble=False))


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


def plan_bubble_text(element, anchor, target_width, target_height, font_path, style, vertical=False, names=None):
    """말풍선 글자를 기준점 anchor (x, y)에 가운데 정렬로 놓은 계획 — 가로와 세로가 같은 기준점을 쓴다 (원문 상자는 한쪽으로
    치우친 일이 많다). vertical이면 한 단 세로로 (안 들어가면 가로) — 말풍선 방향은 page_drawer가 두 계획을 견줘 정한다.
    names는 가로 맞춤이 이름·지명을 다루는 방식 (FitRequest.names)."""
    wrapped_text, font_size, vertical = _fit_bubble_text(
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
    )


# 한 줄에서 갈라 낸 조각이 같은 줄의 다음 조각 앞에 남기는 폭 (글자 크기의 배)
PIECE_GAP_RATIO = 0.5


def piece_line_end(line_box):
    """한 줄에서 갈라 낸 조각들이 쓸 수 있는 오른쪽 끝 — 줄 상자가 넘칠 수 있는 폭(_FREEFORM_MAX_WIDTH_RATIO)의 한쪽 몫까지."""
    return line_box[2] + (_FREEFORM_MAX_WIDTH_RATIO - 1) / 2 * (line_box[2] - line_box[0])


def _piece_reach(element, neighbors):
    """한 줄에서 갈라 낸 조각이 오른쪽으로 쓸 수 있는 끝 — 같은 줄의 다음 조각 앞(PIECE_GAP_RATIO)까지, 마지막 조각은 줄
    끝(piece_line_end)까지. 조각이 아니면 None."""
    if element.bounded_piece:
        return element.text_box[2]
    line = element.line_box
    if not line:
        return None
    _, y1, x2, y2 = element.text_box[:4]
    after = [float(other[0]) for other in neighbors
             if x2 - 1 <= float(other[0]) <= line[2]
             and min(y2, float(other[3])) - max(y1, float(other[1])) > 0.5 * (y2 - y1)]
    if after:
        return min(after) - PIECE_GAP_RATIO * float(element.font_size or 0)
    return piece_line_end(line)


def resolve_freeform_geometry(element, page_gray=None, fit: Optional[FreeformFit] = None,
                              neighbors=(), screen_row=False, frame_gray=None) -> FreeformGeometry:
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
    # - 한 줄에서 갈라 낸 조각은 제 상자 왼쪽 끝에서 시작하고, 다음 조각 앞까지만 쓴다 (_piece_reach)
    if element.bounded_piece and not element.line_box:
        # 위아래로 갈린 독립 줄은 띠나 옆 칸의 벽 대신 자기 줄의 중심에 맞추고, 갈리기 전 글의 폭까지 양옆으로 고르게 쓴다.
        if element.style_source_box:
            middle = (element.text_box[0] + element.text_box[2]) / 2
            box_width = max(box_width, 2 * min(middle - element.style_source_box[0], element.style_source_box[2] - middle))
        return FreeformGeometry(box_width, box_height, Attachment.NONE)
    reach = _piece_reach(element, neighbors)
    if reach is not None:
        target_width = max(box_width, reach - element.text_box[0])
    starts_left = bool(reach is not None or is_chat_line(element) or (screen_row and is_light_text(element)))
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
                                flush=flush, wall_gap=wall_gap, screen_row=screen_row, line_piece=reach is not None,
                                max_width=_widest_freeform(box_width, target_width, attachment, rooms),
                                column_span=column_span)
    if attachment == Attachment.NONE and not starts_left:
        geometry = replace(geometry, one_sided=_one_sided(geometry, box_width, wanted_width, clear, rooms))
    return _resolve_freeform_frame(element, geometry, page_gray, frame_gray, screen_row, starts_left,
                                   target_width, target_height, box_width, rooms)


def _resolve_freeform_frame(element, geometry, page_gray, frame_gray, screen_row, starts_left,
                            target_width, target_height, box_width, rooms):
    """실제 틀을 찾되 찾지 못했을 때의 기존 배치 기하는 바꾸지 않는다."""
    # 판과 띠는 식자 전 바탕에서 찾고, 여백과 충돌은 합성판에서 확인한다.
    if frame_gray is None:
        frame_gray = page_gray
    if (frame_gray is not None and not screen_row and not starts_left and not element.line_box
            and not element.look_chosen):
        if abs(element.angle) > config.MIN_ROTATION_ANGLE:
            frame = find_frame(frame_gray, element.text_box, element.font_size, element.angle)
            if frame is None:
                frame = source_strip(frame_gray, element.text_box, element.angle)
            if frame and _holds_source(element, frame):
                return FreeformGeometry(frame.width, frame.height, Attachment.NONE, frame=frame)
            return geometry
        frame = find_frame(frame_gray, element.text_box, element.font_size)
        if frame and _holds_source(element, frame):
            width = min(target_width, frame.width)
            widest = min(frame.width, rooms[0], box_width + rooms[1] + rooms[2]) if rooms else width
            return FreeformGeometry(width, min(target_height, frame.height), Attachment.NONE,
                                    max_width=widest if widest > width else None,
                                    column_span=(frame.rect[1], frame.rect[3]), frame=frame)
    return geometry


_FRAME_GLYPH_RATIO = 0.9  # 찾은 가로 판의 높이가 원문 글자 크기의 이 배보다 낮으면 원문이 들어 있던 판이 아니다


def _holds_source(element, frame):
    """찾은 판에 원문 글자가 들어가는지 — 세로 판은 긴 쪽이 글 길이를 정하므로 그대로 쓴다."""
    return (frame.height > frame.width
            or frame.height >= _FRAME_GLYPH_RATIO * float(element.judged_size or element.font_size or 0))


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


def _shared_part(box, others):
    """상자에서 다른 상자 하나와 겹친 몫 가운데 가장 큰 값."""
    x1, y1, x2, y2 = box
    return max((max(0, min(x2, right) - max(x1, left)) * max(0, min(y2, bottom) - max(y1, top))
                for left, top, right, bottom in others), default=0) / max(1, (x2 - x1) * (y2 - y1))


def plan_freeform_text(element, bubble_text_rects, img_size, font_path, style, page_gray=None, screen_row=False,
                       fit: Optional[FreeformFit] = None, neighbors=(), bubbles=(), follow: Optional[float] = None,
                       frame_gray=None, source_middle: Optional[float] = None, row_start: Optional[tuple] = None,
                       grow=False):
    """(계획, 목표 영역) — 자리를 넓혔으면 목표 영역 폭은 넓힌 폭이다. screen_row: 화면 글줄 묶음에 든 줄인지
    (FreeformGeometry.screen_row), fit이 없으면 설정값. neighbors는 그 쪽의 다른 말풍선 밖 글 상자, bubbles는 말풍선 상자 —
    자리를 넓힐 때와 세로로 길쭉한 상자의 가로 덩어리를 놓을 때 피한다. follow: 같은 칸의 다른 글이 세로로 쓰일 때, 이 글도
    세로가 가로 크기의 이 배 이상이면 따라 세로로 쓴다. source_middle: 원문 글자의 세로 가운데
    (FreeformGeometry.source_middle 값). row_start: 기운 화면 글줄 한 줄이 시작하던 자리 (FreeformGeometry.row_start 값).
    grow: 빈 바탕으로 더 넓혀 키우는 글인지 (_grown_on_plain — 누가 커질지는 panel_freeform_sizes가 고른다)."""
    fit = fit or FreeformFit.from_config()
    geometry = resolve_freeform_geometry(element, page_gray=page_gray, fit=fit, neighbors=(*neighbors, *bubbles),
                                         screen_row=screen_row, frame_gray=frame_gray)
    if (source_middle is not None and not screen_row and not is_column_box(element.text_box)
            and _shared_part(element.text_box, neighbors) <= _SOURCE_MAX_SHARED):
        geometry = replace(geometry, source_middle=source_middle)
    if row_start is not None and screen_row:
        geometry = replace(geometry, row_start=row_start)
    frame = geometry.frame
    if (frame and frame.angle and frame.height > frame.width and config.ENABLE_VERTICAL_TEXT
            and element.font_size and element.translated_text and not element.size_choice
            and not element.keeps_breaks and not style.item_colors and not style.hollow_body
            and style.outer_color is None):
        # 기울여 세운 판은 판 높이에 한 단으로 들어가는 가장 큰 크기로 쓴다.
        text = element.translated_text.strip()
        ink = style if (element.look or {}).get("outline") else replace(style, stroke_width=0.0)
        minimum = max(config.MIN_FONT_SIZE, math.ceil(0.65 * (element.judged_size or element.font_size)))
        for size in range(int(element.font_size), minimum - 1, -1):
            width, height = measure_vertical_text(text, font_path, size, ink)
            if width <= frame.width and height <= frame.height:
                return place_freeform_plan(element, geometry, text, size, True, font_path, ink, bubble_text_rects,
                                           img_size), geometry
    geometry, (wrapped_text, font_size) = _fit_freeform(element, geometry, font_path, style, fit)
    if grow:
        geometry, (wrapped_text, font_size) = _grown_on_plain(
            element, geometry, (wrapped_text, font_size), font_path, style, page_gray, bubble_text_rects, neighbors,
            bubbles, img_size)

    def across(geometry, text=element):
        return place_freeform_plan(text, geometry, wrapped_text, font_size, False, font_path, style,
                                   bubble_text_rects, img_size)

    plan = across(geometry)
    # 머리말 양끝에 걸친 말풍선을 빼고도 한 줄이 들어가면 남은 폭의 가운데에 놓는다.
    if getattr(element, "split_size_aux", False) and not element.look_chosen and "\n" not in wrapped_text:
        x, y, r, b = element.text_box
        left, right = x, r
        for bx, by, br, bb in bubbles:
            if by >= b or bb <= y:
                continue
            if bx <= x < br:
                left = max(left, br)
            if bx < r <= br:
                right = min(right, bx)
        if (left, right) != (x, r) and right - left >= measure_text(wrapped_text, font_path, font_size, style)[0]:
            plan = across(geometry, element.copy_with(text_box=[left, y, right, b]))
    if screen_row or not (element.translated_text or "").strip():
        return plan, geometry
    backdrop = page_gray if frame_gray is None else frame_gray
    if not is_column_box(element.text_box):
        column = _slat_column(element, geometry, plan, font_path, style, backdrop)
        if column is not None:
            plan = place_freeform_plan(element, geometry, column[0], column[1], True, font_path, style,
                                       bubble_text_rects, img_size)
        return plan, geometry
    # 무테로 확인한 글을 넓혀 놓은 자리가 원래 바탕과 다르면 원문 폭 가까이에서 다시 맞춘다.
    if (not style.stroke_width and (element.look or {}).get("white_band") is False
            and not element.line_box and not element.look_chosen and plan.anchor == "mm"):
        box = element.text_box
        width = box[2] - box[0] + 2 * _CLEAR_MARGIN_PX
        left, top, right, bottom = plan.initial_bbox
        dx = plan.center_x - (left + right) / 2
        dy = plan.center_y - (top + bottom) / 2
        rect = (left + dx, top + dy, right + dx, bottom + dy)
        if geometry.target_width > width and _art_share(page_gray, rect, box, font_size) > _ART_CLEAN:
            geometry = replace(geometry, target_width=width, max_width=None, one_sided=None)
            geometry, (wrapped_text, font_size) = _fit_freeform(element, geometry, font_path, style, fit)
            plan = across(geometry)
    if ruins_word(element, wrapped_text):
        # 조금 줄여 낱말을 온전히 둘 수 있으면 그 가로를 쓴다
        whole = whole_word_fit(element, geometry.target_width, geometry.target_height, font_path, style,
                               least_across(font_size, element.font_size), font_size,
                               in_bubble=False)
        if whole is not None:
            wrapped_text, font_size = whole
            plan = across(geometry)
    # 가로로 쓸지 세로로 쓸지와 단 안의 자리는 원문에서 잰 기울기로 정한다 — 번역 고치기에서 정한 각도는 놓을 때만 쓴다
    level, flat = element, plan
    if element.source_angle is not None:
        level = element.copy_with(angle=element.source_angle)
        level.source_angle = None
        flat = across(geometry, level)
    # 판에 맞춘 글은 판 안에 놓이므로 자리를 찾지 않는다
    drop, yield_ratio = (0.0, None) if frame else _settle_block(level, flat, page_gray, bubble_text_rects, neighbors,
                                                                bubbles, img_size)
    if _edge_strip(element, img_size):
        yield_ratio = DIRECTION_MIN_RATIO
    if follow is not None:
        yield_ratio = follow if yield_ratio is None else min(yield_ratio, follow)
    column = (_upright_column(level, geometry, flat, font_path, style, yield_ratio)
              or _slat_column(level, geometry, flat, font_path, style, backdrop, DIRECTION_MIN_RATIO))
    if column is not None:
        return place_freeform_plan(element, geometry, column[0], column[1], True, font_path, style,
                                   bubble_text_rects, img_size), geometry
    if drop > 0:
        geometry = replace(geometry, drop=drop)
        plan = across(geometry)
    return _join_freeform_lines(element, plan, geometry, bubble_text_rects, img_size, page_gray, neighbors, bubbles)


def _join_freeform_lines(element, plan, geometry, occupied, img_size, page_gray, neighbors, bubbles):
    """자동 가로 식자에서 어절을 가르거나 한 글자를 남긴 줄 경계만 없애 본다."""
    source = element.translated_text or ""
    if (element.user_edited or element.size_choice or element.keeps_breaks or element.line_box or geometry.line_piece
            or geometry.screen_row or is_chat_line(element) or geometry.frame or "\n" in source
            or any(not line or line.strip() != line for line in plan.text.split("\n"))
            or "\n" not in plan.text or sum("가" <= c <= "힣" for c in source) < 3
            or " ".join(source.split()) != source or not is_layout_equivalent(source, plan.text)):
        return plan, geometry

    if not (count_midword_breaks(source, plan.text) or count_single_char_lines(plan.text)):
        return plan, geometry

    lines = plan.text.split("\n")
    seams = []
    offset = 0
    for left, right in zip(lines, lines[1:]):
        offset += len(left)
        if offset >= len(source):
            return plan, geometry
        if source[offset] != " ":
            seams.append("")
        else:
            seams.append(" " if min(visible_len(left), visible_len(right)) == 1 else None)
            offset += 1

    size = int(plan.font_size)
    low = max(size - 2, math.ceil(size * WHOLE_WORD_SHRINK_RATIO), policy_floor_size(element.font_size),
              min(config.MIN_READABLE_TEXT_SIZE, int(element.font_size)))
    limit = geometry.max_width or geometry.target_width
    box = element.text_box

    def overlap(area, bubble):
        return (max(0, min(area[2], bubble[2]) - max(area[0], bubble[0]))
                * max(0, min(area[3], bubble[3]) - max(area[1], bubble[1])))

    best = None
    for px in range(size, low - 1, -1):
        rows = [lines[0]]
        for seam, line in zip(seams, lines[1:]):
            if seam is not None:
                joined = rows[-1] + seam + line
                if measure_text(joined, plan.font_path, px, plan.style)[0] <= limit:
                    rows[-1] = joined
                    continue
            rows.append(line)
        if len(rows) == len(lines):
            continue
        text = "\n".join(rows)
        width, height = measure_text(text, plan.font_path, px, plan.style)
        if width > limit or height > geometry.target_height:
            continue
        trial = place_freeform_plan(element, geometry, text, px, False, plan.font_path, plan.style,
                                    occupied, img_size)
        rect = trial.initial_bbox
        if trial.anchor == "mm" and trial.angle:
            # 회전으로 넓어진 모서리는 기존 상자와 겹친 말풍선의 실제 잉크로 판정한다.
            dx = max(-2, min(2, trial.center_x - (rect[0] + rect[2]) / 2))
            rect = rect[0] + dx, rect[1], rect[2] + dx, rect[3]
            trial = replace(trial, initial_bbox=rect, center_x=(rect[0] + rect[2]) / 2,
                            center_y=(rect[1] + rect[3]) / 2)
        elif any(rects_intersect(rect, other) for other in occupied):
            continue
        # 기존 배치에 걸쳐 있던 말풍선은 겹치는 넓이가 늘 때만 다시 검사한다.
        nearby = [b for b in bubbles if not overlap(plan.initial_bbox, b)
                  or overlap(rect, b) > overlap(plan.initial_bbox, b)]
        if (_block_clash(box, rect, (), neighbors, nearby, img_size, _CLEAR_MARGIN_PX, px)
                or _art_share(page_gray, rect, box, px) > _ART_CLEAN):
            continue
        rank = (count_midword_breaks(source, text), count_single_char_lines(text), len(rows), -px)
        if best is None or rank < best[0]:
            best = rank, trial
    if best:
        return replace(plan, line_join=(plan, best[1])), geometry
    whole = _whole_words_beside(element, plan, geometry, occupied, img_size, page_gray, neighbors, bubbles)
    return (whole or plan), geometry


_BESIDE_MAX_EM = 2.0  # 갈린 낱말을 붙이려고 지금 덩어리보다 더 넓힐 수 있는 폭 (글자 크기의 배)


def _whole_words_beside(element, plan, geometry, occupied, img_size, page_gray, neighbors, bubbles):
    """정한 폭에 막혀 갈린 낱말을, 글자 크기를 그대로 두고 옆으로 더 넓혀 붙인 계획 — 그럴 자리가 없으면 None.

    낱말 가운데의 줄 경계만 없애고, 지금 덩어리보다 글자 크기의 _BESIDE_MAX_EM배 넘게 넓어지면 쓰지 않는다. 칸 테두리와
    다른 글·말풍선에 닿지 않고, 새로 덮는 곳이 원래 바탕과 같거나 지금 자리보다 그림을 더 덮지 않을 때만 쓴다."""
    source = element.translated_text or ""
    if page_gray is None or plan.angle or not count_midword_breaks(source, plan.text):
        return None
    rows, offset = [], 0
    for line in plan.text.split("\n"):
        offset += offset < len(source) and source[offset] == " "
        if rows and offset and source[offset - 1] != " ":
            rows[-1] += line
        else:
            rows.append(line)
        offset += len(line)
    text = "\n".join(rows)
    if not is_layout_equivalent(source, text) or count_midword_breaks(source, text):
        return None
    size = plan.font_size
    trial = place_freeform_plan(element, geometry, text, size, False, plan.font_path, plan.style, occupied, img_size)
    box, now, rect = element.text_box, _block_rect(plan), _block_rect(trial)
    if (rect[2] - rect[0]) - (now[2] - now[0]) > _BESIDE_MAX_EM * size:
        return None
    left, right = box[0] - rect[0], rect[2] - box[2]
    clear = _horizontal_clearance(page_gray, box, int(max(left, right, 0)) + _CLEAR_MARGIN_PX + 1,
                                  dark_background=_on_dark_background(page_gray, box))
    if left > clear[0] - _CLEAR_MARGIN_PX or right > clear[1] - _CLEAR_MARGIN_PX:
        return None
    if (_block_clash(box, rect, occupied, neighbors, bubbles, img_size, _CLEAR_MARGIN_PX, size)
            or _art_share(page_gray, rect, box, size) > max(_ART_CLEAN, _art_share(page_gray, now, box, size))):
        return None
    return trial


def is_column_box(box):
    """세로로 길쭉한 상자인가 — 원문이 세로 한 단이던 자리 (_COLUMN_ASPECT)."""
    x1, y1, x2, y2 = box[:4]
    return x2 > x1 and (y2 - y1) >= _COLUMN_ASPECT * (x2 - x1)


def _edge_strip(element, img_size):
    """쪽의 옆 끝에 붙은 길쭉한 한 단 띠인가 (_STRIP_ASPECT) — 가로로 펼치면 쪽 안의 그림 위로 나간다."""
    x1, y1, x2, y2 = element.text_box[:4]
    size = float(element.font_size or 0)
    return (x2 - x1 < _STRIP_COLUMN_EM * size and y2 - y1 >= _STRIP_ASPECT * max(1.0, x2 - x1)
            and min(x1, img_size[0] - x2) <= _STRIP_EDGE_EM * size)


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
    """(내릴 폭, 세로가 가로 크기의 몇 배 이상이면 세로로 쓸지) — 세로로 길쭉한 상자에 놓은 가로 계획의 덩어리를 원래 단의 위
    끝에서 아래로 내릴 폭. 가로로 놓기에 좋은 자리가 있으면 세로와 견주지 않는다(None).

    나란히 선 옆 단 쪽으로 퍼지는 덩어리는 놓을 자리가 없다 (_beside_column). 그 밖에는 위 끝부터 내려가며 다른 글·말풍선에
    닿지 않고 쪽 안에 드는 자리(_block_clash)를 모아, 그 가운데 가장 위 자리에 놓는다. 그 자리가 그림을 덮으면(_art_share가
    _ART_CLEAN 초과) 더 아래에서 덩어리 둘레까지 그림이 없는 가장 위 자리를 찾아 내린다 — 그런 자리가 없으면 세로와 견준다.
    기울어진 덩어리는 위 끝이 상자 위로 올라가 있어 상자 위 끝에서부터 본다. 상자보다 긴 덩어리는 가운데에 놓여 있어 내리지
    않는다."""
    box = tuple(float(v) for v in element.text_box[:4])
    rect = plan.initial_bbox
    if rect is None:
        return 0.0, None
    size = float(plan.font_size)
    gap = _BLOCK_GAP_EM * size
    if _beside_column(box, rect, neighbors, gap):
        return 0.0, DIRECTION_MIN_RATIO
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
        return 0.0, DIRECTION_MIN_RATIO
    if _art_share(page_gray, at(free[0]), box, size) <= _ART_CLEAN:
        return free[0], None
    pad = _SLIDE_PAD_EM * size
    for drop in free[1:]:
        if max(_art_share(page_gray, at(drop), box, size), _art_share(page_gray, at(drop, pad), box, size)) <= _ART_CLEAN:
            return drop, None
    return free[0], _RUINED_MIN_RATIO


def _slat_column(element, geometry, plan, font_path, style, gray, yield_ratio=_SLAT_MIN_RATIO):
    """좁은 판의 세로 한 줄을 가로로 놓아 판 밖으로 나갈 때 쓸 한 단 세로 (_upright_column 값) — 아니면 None."""
    if gray is None or geometry.frame or element.line_box or element.look_chosen or element.keeps_breaks:
        return None
    if sum(ch.isalnum() for ch in element.translated_text or "") < 2:
        return None  # 한 글자는 세워도 부호만 아래로 떨어진다
    angle = element.angle if element.source_angle is None else element.source_angle
    slat = narrow_slat(gray, element.text_box, element.font_size, angle)
    if slat is None or measure_text(plan.text, font_path, plan.font_size, style)[0] <= slat[0]:
        return None
    return _upright_column(element, replace(geometry, column_span=None), plan, font_path, style, yield_ratio, slat)


def _upright_column(element, geometry, plan, font_path, style, yield_ratio, extent=None):
    """(세로 글, 크기) — 세로로 길쭉한 상자의 가로 계획 대신 쓸 한 단 세로, 가로 그대로 두면 None.

    세로로 쓰는 때: 가로가 안 될 때(stands_upright, 낱말을 망가뜨린 가로는 세로가 _DIRECTION_LOW_RATIO배 이상일 때), 가로로 놓을
    자리가 없거나 그림을 덮거나 한 묶음의 다른 단이 세로인데 세로가 가로 크기의 yield_ratio배 이상일 때 (_settle_block). 세로가
    읽을 수 있는 크기로 들어가지 않으면 가로 그대로다.
    extent는 기운 글을 바로 세워 잰 (폭, 높이) — 없으면 글 상자의 폭과 높이."""
    if not config.ENABLE_VERTICAL_TEXT:
        return None
    x1, y1, x2, y2 = element.text_box[:4]
    width, height = extent or (x2 - x1, y2 - y1)
    span = geometry.column_span
    column_height = span[1] - span[0] if span is not None else height * (1 + _VERTICAL_TOLERANCE_RATIO)
    across = _horizontal_fit_request(element, geometry.target_width, geometry.target_height, font_path, style,
                                     in_bubble=False)
    request = replace(across, target_width=width, target_height=column_height)
    # 세로로 쓸지는 쉼표·마침표를 한 칸으로 친 세로 크기로 견주고, 쓰기로 하면 제 칸으로 다시 맞춘다
    with full_cell_marks():
        _, size, fits = find_best_fit_font_vertical(request)
    if not fits or size < config.MIN_READABLE_TEXT_SIZE:
        return None
    flat = plan.font_size
    if ruins_word(element, plan.text):
        yield_ratio = _DIRECTION_LOW_RATIO
    if not (stands_upright(element, plan.text, flat, size, element.font_size)
            or (yield_ratio is not None and size >= yield_ratio * flat)):
        return None
    text, size, _ = find_best_fit_font_vertical(request)
    return text, size


# 넓힐 폭은 원래 폭과 넓혀도 되는 가장 넓은 폭 사이에서 이분 탐색으로 찾되, 범위가 이 픽셀 안으로 좁혀지면 멈춘다
_WIDEN_PRECISION_PX = 4.0


_TAIL_WIDEN_STEP_PX = 2   # 활용 꼬리를 붙이려고 자리를 넓혀 볼 간격
_TAIL_WIDEN_WRAPS = 6     # 폭마다 점수순으로 살필 줄바꿈 수


def _tail_splits(source, text):
    """낱말 안 활용 꼬리 앞과 붙여 쓴 보조용언 앞에서 줄이 갈린 곳의 수."""
    return count_tail_breaks(source, text) + count_attached_breaks(source, text)


def _widened_for_tails(element, geometry, fitted, font_path, style):
    """낱말 안 활용 꼬리나 붙여 쓴 보조용언 앞에서 줄이 갈렸으면, 글자 크기는 그대로 두고 그 낱말이 한 줄에 놓이는 가장
    좁은 폭으로 자리를 넓힌다. 넓혀도 되는 폭(max_width) 안에서 붙일 수 없거나 다른 줄바꿈이 나빠지면 그대로 둔다."""
    source, (text, size) = element.translated_text or "", fitted
    splits = _tail_splits(source, text)
    if not splits or geometry.max_width is None or geometry.screen_row or geometry.line_piece:
        return geometry, fitted
    for width in range(math.floor(geometry.target_width) + 1, math.floor(geometry.max_width) + 1, _TAIL_WIDEN_STEP_PX):
        req = _horizontal_fit_request(element, width, geometry.target_height, font_path, style, in_bubble=False)
        for _, option in rank_wraps_for_size(req, size)[:_TAIL_WIDEN_WRAPS]:
            if (_tail_splits(source, option) < splits and fits_target(req, option, size)
                    and not worsens_breaks(source, text, option)):
                return replace(geometry, target_width=width), (option, size)
    return geometry, fitted


def _fit_freeform(element, geometry, font_path, style, fit: FreeformFit):
    """자리와 글자 크기를 정한 뒤(_fit_widened) 활용 꼬리 앞에서 갈린 낱말을 붙일 만큼만 자리를 더 넓힌다."""
    return _widened_for_tails(element, *_fit_widened(element, geometry, font_path, style, fit), font_path, style)


def _fit_widened(element, geometry, font_path, style, fit: FreeformFit):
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
        if geometry.max_width is None or geometry.screen_row or geometry.line_piece or settled(fitted):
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


_GROW_STEP_EM = 0.5  # 빈 바탕으로 더 넓혀 볼 때 폭을 줄여 가는 간격 (원문 글자 크기의 배)
GROW_MIN_GAIN = 1.05  # 더 넓혀도 글자가 이 배보다 덜 커지면 눈에 띄지 않으므로 자리와 줄바꿈을 바꾸지 않는다


def _block_rect(plan):
    """겹침을 피해 옮긴 자리까지 넣은 가로 글 덩어리의 사각형."""
    left, top, right, bottom = plan.initial_bbox
    if plan.anchor != "mm":
        return left, top, right, bottom
    dx, dy = plan.center_x - (left + right) / 2, plan.center_y - (top + bottom) / 2
    return left + dx, top + dy, right + dx, bottom + dy


def reads_no_worse(source, before, after):
    """줄을 다시 나눈 글(after)이 앞의 줄바꿈(before)보다 읽기 나빠지지 않는지 — 줄 수는 그대로이고, 활용 꼬리 앞에서 더 끊지
    않으며, 줄바꿈이 나빠지지(worsens_breaks) 않아야 한다."""
    return (after.count("\n") == before.count("\n") and _tail_splits(source, after) <= _tail_splits(source, before)
            and not worsens_breaks(source, before, after))


def _grows_on_plain(page_gray, before, after, size):
    """덩어리를 before에서 after로 키우며 새로 덮는 띠(왼쪽 · 오른쪽 · 위 · 아래)가 저마다 빈 바탕인지 — 띠에서 앞 자리의 바탕과
    밝기가 다른(_ART_LUMA_GAP) 화소의 몫이 _ART_CLEAN 이하. 망점을 뭉개느라 흐리게 한 폭보다 얇은 띠는 곁의 선이 번진 것과 가를
    수 없어 재지 않는다."""
    height, width = page_gray.shape
    sigma = max(_ART_BLUR_MIN_PX, _ART_BLUR_EM * size)
    pad = int(3 * sigma)
    left, top = max(0, int(min(before[0], after[0]))), max(0, int(min(before[1], after[1])))
    right, bottom = min(width, math.ceil(max(before[2], after[2]))), min(height, math.ceil(max(before[3], after[3])))
    if left >= right or top >= bottom:
        return False
    x0, y0 = max(0, left - pad), max(0, top - pad)
    patch = page_gray[y0:min(height, bottom + pad), x0:min(width, right + pad)].astype(np.float32)
    blurred = cv2.GaussianBlur(patch, (0, 0), sigma)[top - y0:bottom - y0, left - x0:right - x0]
    x1, y1, x2, y2 = (max(0, round(v)) for v in (before[0] - left, before[1] - top, before[2] - left, before[3] - top))
    ground = blurred[y1:y2, x1:x2]
    if not ground.size:
        return False
    art = np.abs(blurred - float(np.median(ground))) > _ART_LUMA_GAP
    bands = art[:, :x1], art[:, x2:], art[:y1].T, art[y2:].T
    return all(band.mean() <= _ART_CLEAN for band in bands if band.size and band.shape[1] > sigma)


def _grown_on_plain(element, geometry, fitted, font_path, style, page_gray, occupied, neighbors, bubbles, img_size):
    """원문보다 작게 들어간 가로 글을 빈 바탕 쪽으로 더 넓혀 원문 크기에 가깝게 키운다 — (목표 영역, (줄바꿈 텍스트, 크기)).

    먼저 줄이고 나서 넓히는 한도(FreeformFit.goal_size)는 넓힌 글이 그림을 덮지 않게 하려는 것이라, 키우며 새로 덮는 자리가 빈
    바탕이면(_grows_on_plain) 거기서 멈출 까닭이 없다. 넓혀도 되는 폭(max_width) 안에서 다른 글 · 말풍선에 닿지 않는 폭 가운데
    글자가 가장 커지는, 그 가운데 가장 좁은 폭을 쓴다. 이미 원문 글자만 하게 보이거나(visible_size) 줄바꿈이 나빠지면 쓰지
    않고, 기운 글은 상자가 글보다 커서 덮는 자리를 잴 수 없어 그대로 둔다."""
    text, size = fitted
    if (page_gray is None or size >= int(element.font_size) or size >= (element.visible_size or math.inf)
            or geometry.frame or geometry.screen_row or geometry.line_piece or element.line_box
            or element.bounded_piece or element.size_choice or element.look_chosen
            or abs(element.angle) > config.MIN_ROTATION_ANGLE):
        return geometry, fitted
    source = element.translated_text or ""
    box = tuple(float(v) for v in element.text_box[:4])

    def placed(room, option, px):
        plan = place_freeform_plan(element, room, option, px, False, font_path, style, occupied, img_size)
        return _block_rect(plan)

    start = placed(geometry, text, size)
    best = geometry, fitted
    for room in (geometry, geometry.one_sided):
        width = (room.max_width or 0.0) if room is not None else 0.0
        while width > geometry.target_width:
            option, px = _fit_across(element, width, room.target_height, font_path, style)
            if px < GROW_MIN_GAIN * size or px < best[1][1]:
                break
            wide = replace(room, target_width=width, one_sided=None, grown_from=int(size))
            if (px > best[1][1] or width < best[0].target_width) and reads_no_worse(source, text, option):
                rect = placed(wide, option, px)
                if (not _block_clash(box, rect, occupied, neighbors, bubbles, img_size, _CLEAR_MARGIN_PX, px)
                        and _grows_on_plain(page_gray, start, rect, px)):
                    best = wide, (option, px)
            width -= max(2.0, _GROW_STEP_EM * float(element.font_size))
    return best


def _reads_across(box, angle):
    """원문이 가로로 긴 글인지 — 기운 글의 상자는 기운 만큼 키가 크므로, 기운 만큼 펴서 본 가로 · 세로로 가린다."""
    lean = math.radians(min(abs(angle), 45.0)) if abs(angle) > config.MIN_ROTATION_ANGLE else 0.0
    cos, sin = math.cos(lean), math.sin(lean)
    width, height = box[2] - box[0], box[3] - box[1]
    return width * cos - height * sin >= _WIDE_FREEFORM_ASPECT * (height * cos - width * sin)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
reads_across = _reads_across


# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
FREEFORM_MAX_WIDTH_RATIO = _FREEFORM_MAX_WIDTH_RATIO


def _turned_extent(width, height, angle):
    """글 덩어리를 angle도 돌려 그렸을 때 차지하는 (가로, 세로)."""
    cos, sin = math.cos(math.radians(abs(angle))), math.sin(math.radians(abs(angle)))
    return width * cos + height * sin, width * sin + height * cos


def _freeform_plan_geometry(element, geometry, text_w, text_h, vertical, attachment, font_size, one_line=False):
    """패널과 회전을 고려해 글의 기준점과 겹침 검사 범위를 정한다."""
    x1, y1, x2, y2 = element.text_box
    # 가로로 긴 상자의 가로 글은 위아래·좌우 모두 원래 상자 가운데에 (화면 글줄 묶음에 든 줄은 빼고), 줄을 벽에 맞추지 않는
    # 글도 좌우로는 상자 가운데에 놓는다 — 이런 글의 붙는 쪽은 글이 상자 폭을 넘칠 때 어느 쪽으로 넘칠지만 정한다
    # 자리는 원문에서 잰 기울기(MIN_ROTATION_ANGLE 이하면 0)로 잡는다 — 번역 고치기에서 정한 각도는 작아도 그대로, 그 자리에서
    # 돌려 그리기만 한다
    chosen = element.source_angle is not None
    source_angle = element.source_angle if chosen else element.angle
    if abs(source_angle) <= config.MIN_ROTATION_ANGLE:
        source_angle = 0.0
    angle = element.angle if chosen else source_angle
    wide = (not vertical and _reads_across((x1, y1, x2, y2), source_angle) and not geometry.screen_row
            and not geometry.line_piece)
    seat_w, seat_h = _turned_extent(text_w, text_h, source_angle)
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
        if seat_h > box_h or wide or geometry.line_piece:
            # 번역문이 박스보다 길면 위아래로 균등하게 넘치게 (top-anchor면
            # 아래로만 넘쳐 페이지 하단 안내문 등이 가장자리에 밀착/잘림)
            center_y = (y1 + y2) / 2
        elif geometry.source_middle is not None and (one_line or x2 - x1 >= box_h):
            # 원문 글자가 있던 높이에 — 상자 밖으로는 나가지 않게
            center_y = min(max(geometry.source_middle, y1 + seat_h / 2), y2 - seat_h / 2)
        else:
            # 위 끝에 놓는다 — 세로로 길쭉한 상자에서는 단 안의 빈 자리를 찾아 내린 만큼 아래에 (geometry.drop)
            center_y = y1 + min(geometry.drop, box_h - seat_h) + seat_h / 2

    # 세로 배치는 자체 중심을 쓰고, 가로 배치는 붙는 쪽 끝에 덩어리를 놓는다 — 줄은 그쪽이 칸 벽일 때만(geometry.flush) 그
    # 끝에 맞춰 쓴다
    item_edge = None if vertical else (element.look or {}).get("item_edge")
    if geometry.frame:
        frame = geometry.frame
        angle = frame.angle
        align, anchor = "center", "mm"
        if frame.center:
            anchor_x, center_y = frame.center
        else:
            left, top, right, bottom = frame.rect
            anchor_x = (x1 + x2) / 2
            anchor_x = (min(max(anchor_x, left + text_w / 2), right - text_w / 2)
                        if text_w <= frame.width else (left + right) / 2)
            center_y = (min(max(center_y, top + text_h / 2), bottom - text_h / 2)
                        if text_h <= frame.height else (top + bottom) / 2)
        initial_bbox = (anchor_x - text_w / 2, center_y - text_h / 2, anchor_x + text_w / 2, center_y + text_h / 2)
    elif item_edge:
        # 줄마다 다른 항목을 적은 글은 원문이 맞춰 쓴 끝에 줄을 맞춘다 (item_lines)
        align, anchor_x = item_edge
        anchor = "lm" if align == "left" else "rm"
        left = anchor_x if align == "left" else anchor_x - text_w
        initial_bbox = (left, center_y - text_h / 2, left + text_w, center_y + text_h / 2)
    elif vertical or attachment == Attachment.NONE:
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

    if angle or source_angle:
        # 기울어진 글은 렌더러가 글 덩어리 가운데를 중심으로 돌려 그린다(compose_rotated_text_layer, 세로는
        # compose_vertical_text_layer) — 붙는 쪽 끝을 유지하도록 회전 뒤 덩어리의 가운데 기준점으로 옮긴다.
        # 겹침 회피와 페이지 경계 제한에도 회전 뒤 덩어리 크기를 사용한다.
        if anchor == "lm":
            anchor_x += seat_w / 2
        elif anchor == "rm":
            anchor_x -= seat_w / 2
        if geometry.row_start is not None and not vertical:
            # 왼쪽에서 시작하는 줄은 상자에 걸친 그림을 비켜 원문 첫 글자 자리에서 시작한다 — 줄 끝이 상자를 넘지 않는 만큼만
            lean, (start_x, start_y) = math.radians(source_angle), geometry.row_start
            if attachment == Attachment.LEFT:
                anchor_x = max(anchor_x, min(start_x + text_w / 2 * math.cos(lean), x2 - seat_w / 2))
            center_y = min(max(start_y - (anchor_x - start_x) * math.tan(lean), y1), y2)
        anchor = "mm"
        block_w, block_h = _turned_extent(text_w, text_h, angle)
        initial_bbox = (anchor_x - block_w / 2, center_y - block_h / 2, anchor_x + block_w / 2, center_y + block_h / 2)
    return initial_bbox, anchor_x, center_y, angle, align, anchor


_INK_ALPHA = 128  # 글자의 끝을 잴 때 이보다 옅은 화소(번진 가장자리)는 세지 않는다


def _seated_anchor(seat, angle, text, font_path, font_size, style):
    """줄마다 나눈 번역의 조각을 원문 줄의 자리(TextElement.row_seat)에 놓는 (x, y, 줄 맞춤, 앵커).

    글꼴이 차지하는 칸이 아니라 실제로 찍히는 글자(테두리 빼고)의 끝과 높이의 가운데를 원문 글자의 끝과 가운데에 맞춘다. 기운 글은
    글 덩어리의 가운데를 축으로 돌려 그리므로 글줄을 따라 옮긴 가운데를 돌려준다."""
    side, x, y = seat
    anchor = "mm" if angle or side == "center" else {"left": "lm", "right": "rm"}[side]
    bare = replace(style, stroke_width=0.0, outer_color=None)
    if angle:
        layer, left, top, _ = compose_rotated_text_layer(text, 0.0, 0.0, angle, font_path, font_size, bare, side)
    else:
        layer, left, top, _ = compose_text_layer(text, 0.0, 0.0, font_path, font_size, bare, side, anchor)
    rows, columns = np.nonzero(np.asarray(layer.getchannel("A")) >= _INK_ALPHA)
    if not len(rows):
        return x, y, side, anchor
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    right, below = columns + left + 0.5, rows + top + 0.5
    along, down = right * cos - below * sin, right * sin + below * cos
    first, last = along.min() - 0.5, along.max() + 0.5
    along = {"left": first, "center": (first + last) / 2, "right": last}[side]
    down = (down.min() + down.max()) / 2
    return x - along * cos - down * sin, y + along * sin - down * cos, side, anchor


def place_freeform_plan(element, geometry, wrapped_text, font_size, vertical, font_path, style, bubble_text_rects, img_size):
    """이미 정해진 줄바꿈/크기/방향으로 프리텍스트 계획을 배치한다.

    plan_freeform_text의 배치 단계이자, 식자 검수가 줄바꿈·크기 대안을 같은
    규칙(붙는 쪽·겹침 회피·페이지 클램프)으로 다시 놓을 때 쓰는 진입점.
    """
    attachment = geometry.attachment

    text_w, text_h = (measure_vertical_text if vertical else measure_text)(wrapped_text, font_path, font_size, style)

    initial_bbox, anchor_x, center_y, angle, align, anchor = _freeform_plan_geometry(
        element, geometry, text_w, text_h, vertical, attachment, font_size, one_line="\n" not in wrapped_text,
    )
    if element.row_seat and not vertical and not geometry.frame:
        anchor_x, center_y, align, anchor = _seated_anchor(element.row_seat, angle, wrapped_text, font_path, font_size, style)
        block_w, block_h = _turned_extent(text_w, text_h, angle)
        left = anchor_x - {"lm": 0.0, "mm": block_w / 2, "rm": block_w}[anchor]
        initial_bbox = (left, center_y - block_h / 2, left + block_w, center_y + block_h / 2)

    # 회전한 줄의 빈 모서리끼리 겹쳐도 원문 자리를 지키고 실제 잉크 충돌은 검수에서 고친다.
    if geometry.frame and abs(element.angle) > config.MIN_ROTATION_ANGLE:
        adj_x, adj_y = anchor_x, center_y
    else:
        adj_x, adj_y = _adjust_freeform_position(initial_bbox, anchor_x, center_y, bubble_text_rects, img_size)

    return TextRenderPlan(
        text=wrapped_text,
        font_path=font_path,
        font_size=font_size,
        style=style,
        center_x=adj_x,
        center_y=adj_y,
        angle=angle,
        align=align,
        anchor=anchor,
        vertical=vertical,
        initial_bbox=initial_bbox,
    )
