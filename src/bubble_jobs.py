"""말풍선 대사의 첫 식자 계획을 고른다. 뒤 검수에서 크기나 방향이 달라질 수 있다."""
import functools
import logging
import math
import os
import re
from dataclasses import replace
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np
from src import bubble_shape, config, system_fonts, typeset_qa
from src.text_fitting import BubbleRoom, keeps_name_whole
from src.text_layout import (
    FreeformGeometry, TextRenderPlan, bubble_vertical_rescue, plan_bubble_text, apply_text_look,
    resolve_bubble_style, rewrap_horizontal_at_size, largest_fitting_size, short_word_forced_break,
    short_word_split, split_column,
)
from src.font_strokes import hollow_font, with_stroke_floor
from src.text_filters import dialogue_size
from src.text_renderer import (
    full_cell_marks, has_corner_marks, measure_text, measure_vertical_text, replace_unsupported_chars,
)
from src.break_marks import remember_break_marks
from src.text_wrapping import (
    count_inside_breaks, count_midword_breaks, count_name_breaks, count_name_halvings, has_halvable_names,
    has_names,
)
from src.speech_groups import attached_boxes, bubble_panels, panel_sides, same_size_px, speech_px
from src.speech_weights import unify_speech_styles
from src.bubble_geometry import (
    bubble_anchor as _bubble_anchor, outward_rect as _outward_rect, bubble_target_rect as _bubble_target_rect, TARGET_MIN_WIDTH as _TARGET_MIN_WIDTH,
    own_room, paper_interior as _paper_interior, TONED_PAPER_LUMA as _TONED_PAPER_LUMA, box_around_text as _box_around_text,
    flat_ends as _flat_ends,
)

logger = logging.getLogger(__name__)
# 설정 '외침은 기울여 쓰기'가 적용될 때 글리프에 주는 가로 기울임: 10도의 탄젠트.
EXCLAMATION_SLANT = math.tan(math.radians(10))


def page_dialogue_px(page_data):
    """쪽 대사 중앙 크기 — 말풍선이 적은 쪽은 책 전체 대사 중앙(글씨체 판정 때 붙임)으로 (말풍선이 하나뿐인 쪽은
    크기 맞추기·키우기의 기준이 없다)."""
    return dialogue_size(page_data.speech_bubbles, getattr(page_data, "book_dialogue_px", None))


@dataclass
class TextJob:
    """요소 하나의 계획과, 검수·보정이 대안을 만들 때 필요한 문맥."""
    kind: str                       # "bubble" | "freeform"
    index: int
    element: object
    font_path: str
    style: object
    plan: TextRenderPlan
    target_width: float
    target_height: float
    safe_rect: Optional[Tuple[int, int, int, int]] = None
    target_rect: Optional[Tuple[int, int, int, int]] = None
    geometry: Optional[FreeformGeometry] = None   # 프리텍스트만
    occupied_rects: Tuple[tuple, ...] = ()        # 프리텍스트 배치 시 피할 사각형들
    img_size: Tuple[int, int] = (0, 0)
    rendered: Optional[typeset_qa.RenderedText] = None  # 계획을 이미 렌더한 캐시 (plan과 일치할 때만 사용)
    emphasis: bool = False  # 큰 말풍선에 맞춰 키운 외침 — 쪽 안 크기 맞추기에서 뺀다
    interior: Optional[tuple] = field(default=None, compare=False)  # 말풍선만: 안쪽 흰 영역의 테두리까지 거리 (bubble_shape.bubble_interior)
    bubble_box: Optional[Tuple[float, float, float, float]] = None
    ref_size: float = 0.0    # 키우기 상한의 기준 원문 크기 (_reference_size) — 키운 사본이 덮어쓰지 않는다
    entry_size: float = 0.0  # 식자에 들어온 크기 (키우기 전) — 쪽 안 크기 맞추기·줄이기 하한은 이 값을 본다
    fixed_size: bool = False  # 번역 고치기에서 크기를 정한 줄 — 키우기·쪽 안 크기 맞추기·검수 줄이기에서 뺀다
    margin_ratio: float = 0.0  # 말풍선만: 이 계획을 맞출 때 테두리에서 띄운 여백(글자 크기의 배) — 검수도 같은 여백으로 본다
    choice_size: float = 0.0  # 말풍선의 세로 계획만: 가로와 견줄 때 쓴 세로 크기 (쉼표·마침표를 한 칸으로 친 크기)
    # 맞닿은 말풍선 크기 맞추기(unify_attached_sizes)가 무리에 든 일감에 적어 두는 값 — 검수 뒤 다시 맞출 때 쓴다
    natural_size: Optional[int] = field(default=None, compare=False)   # 맞추기 전 크기 — 줄이는 한도의 기준 (match_attached_finals)
    natural_plan: Optional[TextRenderPlan] = field(default=None, compare=False)  # 맞추기 전 계획 (regrow_after_upright)
    shrink_floor: Optional[float] = field(default=None, compare=False)  # 무리를 맞출 때 쓴 줄이기 한도 — 없으면 _SPEECH_SHRINK_FLOOR
    # 말풍선만: 이름·지명을 끊어도 되게 맞춘 예비 계획을 만드는 함수 — 이름을 지킨 계획이 검수를 못 넘었을 때만 부른다
    name_cut_plan: Optional[Callable[[], TextRenderPlan]] = field(default=None, compare=False)
    # 말풍선만: 이름을 반으로 가를 수 있게 맞춘 예비 계획을 만드는 함수 — 이름을 통째로 둔 계획을 검수가 줄였거나 못
    # 고쳤거나 반으로 갈랐을 때만 부른다
    halved_name_plan: Optional[Callable[[], TextRenderPlan]] = field(default=None, compare=False)
    # 말풍선의 가로 계획만: 같은 글을 한 단 세로로 쓴 예비 일감 — 검수가 짧은 말을 끊어 글자 하나를 떼어 놓았을 때만 쓴다
    upright: Optional["TextJob"] = field(default=None, compare=False)
    # 말풍선만: 키우느라 낱말을 형태소 경계에서 가른 계획 — 뒤 단계가 크기를 바꿀 때 줄바꿈을 다른 방식으로 다시 고르지 않는다
    seam_wrapped: bool = False
    # 말풍선만: 글 덩어리를 벽 쪽으로 옮긴 일감의 (옮긴 거리, 옮기기 전 목표 영역) — 옮긴 자리에서 검수가 글을 줄이거나 줄바꿈을
    # 나쁘게 고치면 옮기기 전 자리로 되돌린다 (job_finalize.finalize_bubble)
    wall_pull: Optional[tuple] = field(default=None, compare=False)
    # 말풍선만: 말풍선 안쪽 모양으로 키운 글의 키우기 전 크기 — 검수를 거친 결과가 키우기 전 크기로 검수한 결과보다 크지 않거나
    # 줄바꿈이 나빠지면 키우기 전 크기로 되돌린다 (job_finalize.finalize_bubble)
    grown_from: Optional[int] = field(default=None, compare=False)
    # 말풍선만: 키우느라 온전하던 낱말을 가른 글의 키우기 전 (줄바꿈한 글, 크기) — 마지막 손질이 낱말을 다시 붙일 때 쓴다
    whole_words: Optional[Tuple[str, int]] = field(default=None, compare=False)


_HANGUL = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
# 한글 대사의 연속 늘임표는 렌더용 사본에서 하나로 합친다.
_DASH_RUN = re.compile("[—―─]{2,}")
_KOREAN_MARKS = str.maketrans({"ー": "—", "ｰ": "—", "ㅡ": "—", "～": "~", "〝": "“", "〟": "”", "〞": "”"})


def _korean_marks(text):
    """한국어 번역문에 남은 일본어 조판 부호를 한글 사이에 쓰는 부호로 바꾼다.

    - 장음 'ー'(ｰ)와 늘임표로 쓴 자모 'ㅡ'는 '—'로, 겹쳐 쓴 늘임표('——', '―――')는 하나로. 자모 'ㅡ'는 글자를
      이루지 못하고 홀로 쓰인 것이라 늘임표('했다ㅡ!!')로 본다.
    - 전각 물결표 '～'는 반각 '~'로 (전각은 글꼴에 따라 작은 물결이 넓은 칸 가운데 놓여 앞뒤가 벌어진다).
    - 세로쓰기용 겹따옴표 '〝 〟'(〞)는 큰따옴표 '“ ”'로 — 가로줄에서는 여는 쪽이 위, 닫는 쪽이 아래에 놓여 짝으로
      읽히지 않고, 전각 칸이라 닫는 부호 뒤가 벌어진다. 큰따옴표는 줄 머리·줄 끝 금칙과 짧은 인용 묶기도 받는다.
    """
    if not text or not _HANGUL.search(text):
        return text
    return _DASH_RUN.sub("—", text.translate(_KOREAN_MARKS))


def element_font_path(element):
    """대사를 그릴 글꼴 — 번역 고치기에서 고른 글꼴 파일(글꼴 폴더나 설치된 글꼴)이 있으면 그것, 아니면 글씨체 칸(FONT_MAP)의 글꼴."""
    if element.font_choice:
        path = system_fonts.resolve(config.FONT_DIR, element.font_choice)
        if os.path.isfile(path):
            return path
    return config.FONT_MAP.get(element.font_style, config.DEFAULT_FONT_PATH)


def _fixed_size_plan(element, plan, target_width, target_height, font_path, style, size):
    """번역 고치기에서 정한 크기의 계획 — 가로는 그 크기로 다시 줄바꿈하고, 세로는 크기만 바꾼다 (자리를 넘어도 그대로)."""
    if plan.vertical or not rewrap_allowed(element):
        return replace(plan, font_size=size)
    wrapped, _ = rewrap_horizontal_at_size(element, target_width, target_height, font_path, style, size)
    return replace(plan, text=wrapped, font_size=size)


def prepare_element(element, font_path):
    """그릴 수 없는 특수문자를 대체한 '작업용 복사본'을 만든다.

    page_data에 저장된 번역 원문은 바꾸지 않는다 (체크포인트·재실행 시 원본 유지). 사본은 책 단위 판정이 붙인 실행 중 값도
    이어받는다.
    """
    prepared = replace_unsupported_chars(_korean_marks(element.translated_text), font_path)
    remember_break_marks(prepared, element.break_marks, element.translated_text)
    if prepared == element.translated_text:
        return element
    return element.copy_with(translated_text=prepared)


def rewrap_allowed(element) -> bool:
    """줄바꿈 대안을 만들어도 되는 텍스트인지.

    기존 줄바꿈 전략은 연속 공백/탭을 한 칸으로 정리하므로, 원문 번역에 의도된
    연속 공백·탭이 있으면 보존을 증명할 수 없어 줄바꿈 대안을 만들지 않는다. 사용자가 줄을 나눠 적은 글도 만들지 않는다.
    """
    text = element.translated_text or ""
    return "\t" not in text and "  " not in text and not element.keeps_breaks


def _bubble_safe_rect(bubble_box, target_width, target_height):
    """말풍선 사각 안전 영역 — 기존 배치 규칙이 허용하는 가장 바깥 경계.

    피팅 여백(BUBBLE_PADDING_RATIO)과 BUBBLE_EDGE_SAFE_MARGIN 중 더 관대한
    쪽으로 안쪽 여백을 잡는다. 사각형 탐지 박스 기준이므로 타원형
    말풍선의 모서리 안쪽은 보장하지 못한다 (문서 참고).
    """
    x1, y1, x2, y2 = (float(v) for v in bubble_box[:4])
    pad_x = max(0.0, ((x2 - x1) - target_width) / 2)
    pad_y = max(0.0, ((y2 - y1) - target_height) / 2)
    inset_x = min(float(config.BUBBLE_EDGE_SAFE_MARGIN), pad_x)
    inset_y = min(float(config.BUBBLE_EDGE_SAFE_MARGIN), pad_y)
    rect = _outward_rect(x1 + inset_x, y1 + inset_y, x2 - inset_x, y2 - inset_y)
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return _outward_rect(x1, y1, x2, y2)
    return rect


# 식자 검수는 글자 잉크를 말풍선 안쪽 흰 모양(bubble_shape.bubble_interior)의 테두리에서 글자 크기의 이 배 안쪽에 둔다 —
# 사각 안전 영역만 볼 때는 가시 말풍선의 가시, 둥근 말풍선 아래 곡선, 말풍선 안으로 들어온 그림에 글자가 닿는다
OUTLINE_MARGIN_RATIO = 0.2
# 큰 말풍선의 짧은 외침 — 글자 덩어리가 말풍선 목표 영역 넓이의 20%에 못 미치면, 원문 크기의 1.27배
# (원문 글자 폭의 약 1.4배)와 쪽 대사 중앙 크기의 1.6배 가운데 작은 값까지 키워 다시 맞춘다 (1단 세로 후보 포함).
# 원문 크기가 쪽 대사 중앙 이상이거나 굵기·모양으로 외침인 대사만 — 보통 대사는 쪽 안 크기 맞추기가 맡는다
# (원문 크기를 작게 잰 외침도 굵기로 알아본다)
_SHOUT_SHAPE_STYLES = ("angry", "pop", "round", "brush")  # 굵기를 재지 않아도 모양만으로 외침으로 보는 굵은 꾸밈 글꼴
_SHOUT_FILL_AREA = 0.2  # 글자 덩어리가 목표 영역 넓이의 이 비율에 못 미칠 때 (가로·세로 절반씩이면 0.25)
_DIALOGUE_FILL_AREA = 0.25
_DECORATED_FILL_AREA = 0.35
_DIALOGUE_GROW_SOURCE = 1.23
_DIALOGUE_GROW_PAGE = 1.4
_SHOUT_GROW_SOURCE = 1.27
_SHOUT_GROW_PAGE = 1.6
# 키우기 상한 — 키우기 단계(짧은 외침·보통 대사 12%·강조·쪽 안 크기 맞추기)는 원문 기준 크기의 이 배를 넘지 않는다.
# 기준 = 식자에 들어온 크기와, 원문 글자 폭으로 잰 보이는 크기(font_relative._match_visible_size가 붙이는 visible_size)
# 가운데 큰 것 — 원문을 작게 잰 줄도 글자 폭만큼은 키울 수 있다. 상한이 없으면 강조 키우기가
# 원문의 두 배 가까이 키운다
_GROW_REF_CAP = 1.27


def _reference_size(element):
    """키우기 상한의 기준 원문 크기 — 식자에 들어온 크기와 원문 글자 폭 기준 보이는 크기 중 큰 것."""
    return max(float(element.font_size or 0), float(getattr(element, "visible_size", 0) or 0))


def ref_cap(ref_size):
    return int(_GROW_REF_CAP * float(ref_size)) if ref_size else None


def text_extent(plan):
    if plan.vertical:
        return measure_vertical_text(plan.text, plan.font_path, int(plan.font_size), plan.style,
                                     max_column_height=plan.vertical_column_height,
                                     max_columns=plan.vertical_columns)
    return measure_text(plan.text, plan.font_path, int(plan.font_size), plan.style)


def _grow_to_fill_bubble(element, plan, anchor, target_width, target_height, font_path, style, dialogue_px,
                         ref_size=None):
    """(키운 요소, 키운 계획) 또는 None.

    외침은 말풍선 넓이의 20% 미만일 때 (원문 크기 1.27배·쪽 중앙 1.6배까지), 보통 대사도 25% 미만이면 원문 글자 상자에
    묶인 크기를 풀고 말풍선 안쪽 영역 기준으로 다시 맞춘다 (원문 크기 1.23배 — 원문 글자 폭의 약 1.35배 — 와 쪽 중앙
    1.4배까지). 원본은 말풍선을 채우는 세로 글씨인데 한국어가 작은 가로 몇 줄로 남아 말풍선이 비었다. 어절 끊김이
    늘면 쓰지 않는다. 원문 기준 크기(ref_size, 없으면 식자에 들어온 크기)의 _GROW_REF_CAP배는 넘지 않는다
    """
    ref = float(ref_size or element.font_size or 0)
    if not dialogue_px or not element.font_size or not ref:
        return None
    shout = element.font_style_reason == "bold_weight" or element.font_style in _SHOUT_SHAPE_STYLES
    shout = shout or ref >= dialogue_px
    fill, grow_source, grow_page = ((_SHOUT_FILL_AREA, _SHOUT_GROW_SOURCE, _SHOUT_GROW_PAGE) if shout
                                    else (_DIALOGUE_FILL_AREA, _DIALOGUE_GROW_SOURCE, _DIALOGUE_GROW_PAGE))
    if element.font_style in ("pop", "angry"):
        fill = _DECORATED_FILL_AREA  # 장식 글꼴은 획이 속이 비거나 거칠어 같은 넓이라도 작아 보인다
    width, height = text_extent(plan)
    if width * height >= fill * target_width * target_height:
        return None
    # 원문 크기를 작게 잰 대사는 원문 기준 배수로는 거의 못 키워 — 쪽 대사 중앙까지는 허용하되,
    # 그것도 원문 기준 크기의 _GROW_REF_CAP배 안에서만. 원문부터 쪽 기준 상한보다 큰 외침은 쪽 기준 상한으로는 키울 수
    # 없으므로 원문 기준 상한만 본다 — 원문의 큰 글씨 여러 자가 짧은 번역 한두 마디가 되어 덩어리가 줄어든 외침이다
    page_top = grow_page * dialogue_px
    if shout and ref > page_top:
        page_top = _GROW_REF_CAP * ref
    grown = int(min(page_top, max(grow_source * ref, dialogue_px), _GROW_REF_CAP * ref))
    if grown <= element.font_size:
        return None
    ratio = grown / float(element.font_size)
    bigger = element.copy_with(font_size=grown,
                               font_char_ratio=element.font_char_ratio * ratio if element.font_char_ratio else None)
    grown_plan = plan_bubble_text(bigger, anchor, target_width, target_height, font_path, style,
                                  vertical=plan.vertical)
    if grown_plan.vertical != plan.vertical:
        return None  # 키우기는 가로·세로를 바꾸지 않는다 (키운 크기로 한 단 세로가 안 들어가면 안 키운다)
    source = element.translated_text or ""
    if (count_midword_breaks(source, grown_plan.text) > count_midword_breaks(source, plan.text)
            or count_name_breaks(source, grown_plan.text) > count_name_breaks(source, plan.text)):
        return None
    return (bigger, grown_plan) if grown_plan.font_size > plan.font_size else None


def _final_bubble_plan(element, anchor, target_width, target_height, font_path, style, dialogue_px, vertical,
                       ref_size=None, names=None):
    """(요소, 계획, 키웠나) — 한 방향으로 맞추고 짧은 대사는 같은 방향으로 키운, 실제로 그릴 말풍선 계획.
    vertical인데 한 단 세로가 안 들어가면 None. names는 가로 맞춤이 이름·지명을 다루는 방식 (FitRequest.names)."""
    plan = plan_bubble_text(element, anchor, target_width, target_height, font_path, style, vertical=vertical,
                            names=names)
    if plan.vertical != vertical:
        return None
    if names == "cut":
        return element, plan, False  # 이름을 끊어도 되는 예비 계획 — 키우지 않고 맞춘 그대로
    grown = _grow_to_fill_bubble(element, plan, anchor, target_width, target_height, font_path, style, dialogue_px,
                                 ref_size=ref_size)
    return (grown[0], grown[1], True) if grown is not None else (element, plan, False)


def _bubble_target_size(bubble, element, page_gray, *, raw_interior=None, inner_width=None):
    """(목표 폭, 목표 높이, 다시 맞춰 볼 넓은 줄 폭) — 말풍선 상자에서 여백을 빼고, 안쪽 흰 폭을 잴 수 있으면 그 안으로 줄인다."""
    bubble_width = bubble.bubble_box[2] - bubble.bubble_box[0]
    bubble_height = bubble.bubble_box[3] - bubble.bubble_box[1]
    target_width = bubble_width * (1.0 - (config.BUBBLE_PADDING_RATIO * 2))
    target_height = bubble_height * (1.0 - (config.BUBBLE_PADDING_RATIO * 2))
    wide_width = target_width
    inner = (inner_width or bubble_shape.inner_width)(page_gray, bubble.bubble_box)
    margin = 2 * _TEXT_MARGIN_RATIO * float(element.font_size or 0)
    if inner is not None and inner - margin < _TARGET_MIN_WIDTH * bubble_width:
        get_interior = raw_interior or bubble_shape.bubble_interior
        filled = bubble_shape.interior_width(get_interior(page_gray, bubble.bubble_box, element.text_box, bridged=True))
        if filled is not None and filled - margin >= _TARGET_MIN_WIDTH * bubble_width:
            inner = max(inner, filled)
        elif not bubble_shape.is_paper_middle(page_gray, bubble.bubble_box):
            inner = None
    if inner is not None:
        # 안쪽 흰 폭에서 양쪽 여백(글자 크기의 _TEXT_MARGIN_RATIO배)을 뺀 만큼까지만 — 타원 말풍선은 거의 그대로
        box_width = target_width
        target_width = max(bubble_width * _TARGET_MIN_WIDTH, min(target_width, inner - margin))
        # 다시 맞춰 볼 넓은 줄 폭 — 여백을 테두리 검수 여백(OUTLINE_MARGIN_RATIO)까지만 뺀다 (_WIDE_RETRY_RATIO)
        wide_width = max(target_width, min(box_width, inner - 2 * OUTLINE_MARGIN_RATIO * float(element.font_size or 0)))
    return target_width, target_height, wide_width


def _horizontal_bubble_plan(original, anchor, target_width, target_height, font_path, style, dialogue_px, ref_size,
                            interior):
    """말풍선 가로 계획 (요소, 계획, 키웠는지, 짧은 말을 어쩔 수 없이 끊었는지) — 짧은 말은 그린 말풍선에 한 줄로 들어가면
    한 줄로 둔다."""
    element, plan, grown = _final_bubble_plan(original, anchor, target_width, target_height, font_path, style,
                                              dialogue_px, vertical=False, ref_size=ref_size)
    forced = False
    word = short_word_split(original, plan.text)
    if word is not None:
        # 한 줄이 들어가는지는 그린 말풍선 안쪽 폭으로 본다 — 탐지 상자가 말풍선 일부만 잡아 목표 폭이 좁아도 검수가 안쪽
        # 흰 영역에 한 줄로 다시 맞춘다
        probe = original
        if probe.room is None and interior is not None:
            probe = original.copy_with(room=BubbleRoom(*interior, cx=anchor[0], cy=anchor[1],
                                                       margin_ratio=OUTLINE_MARGIN_RATIO))
        forced = short_word_forced_break(probe, plan.text, target_width, target_height, font_path, style,
                                         plan.font_size)
        if not forced:
            # 그린 말풍선에는 한 줄로 들어간다 — 뾰족한 말풍선은 좁은 네모 목표 영역으로 맞추느라 짧은 말도 끊고, 끊긴 배치는
            # 테두리를 넘지 않아 검수도 고치지 않는다
            plan = replace(plan, text=word)
    return element, plan, grown, forced


def cuts_name(element, plan):
    """계획이 이름·지명 안에서 줄을 바꿨는지 — 이름을 반으로 가른 것은 치지 않는다 (count_name_breaks)."""
    return count_name_breaks(element.translated_text or "", plan.text) > 0


def halves_name(element, plan):
    """계획이 이름을 반으로 갈랐는지 (count_name_halvings)."""
    return count_name_halvings(element.translated_text or "", plan.text) > 0


# 설정 '외침은 기울여 쓰기'로 기울이는 글씨체 — 굵게 쓰는 대사(중간 굵기 대사·굵은 대사)와 굵은 꾸밈 글꼴.
# 평범한 대사처럼 가는 글씨는 기울이면 힘없이 누워 보인다
_SLANT_STYLES = ("semibold", "shouting", "angry", "pop")


def _slanted_bubbles(page_data, interiors, page_gray):
    """설정 '외침은 기울여 쓰기'로 기울일 말풍선 번호들 (interiors: {말풍선 번호: bubble_shape.bubble_interior}).

    굵게 쓰는 글씨체(_SLANT_STYLES)의 뾰족한 말풍선 느낌표 대사와, 거기 맞닿은 말풍선의 굵게 쓰는 대사를 함께 기울인다 —
    겹쳐 그린 말풍선은 한 번에 지르는 외침이라 한쪽만 기울면 어색하다. 맞닿은 뾰족한 말풍선 가운데 굵게 쓰지 않는 대사가
    있으면 그 무리는 모두 똑바로 쓴다. 그렇게 기울이는 외침과 같은 칸의 굵은 느낌표 대사도 함께 기울인다 (_panel_shouts).
    번역 고치기에서 기울여 쓰기를 정한 대사는 여기서 다루지 않는다 (정한 대로 쓴다)."""
    if not config.SLANT_EXCLAMATIONS:
        return set()
    bubbles = page_data.speech_bubbles
    keys = [i for i, bubble in enumerate(bubbles)
            if bubble.text_element.translated_text and bubble.text_element.slant_choice is None]
    heavy = {i for i in keys if bubbles[i].text_element.font_style in _SLANT_STYLES}
    spiky = {}

    def is_spiky(i):
        if i not in spiky:
            spiky[i] = bool(bubble_shape.is_spiky_shape(interiors.get(i), page_gray, bubbles[i].text_element.text_box))
        return spiky[i]

    slanted, grouped = set(), set()
    for start in keys:
        if (start in grouped or start not in heavy
                or not re.search("[!！]", bubbles[start].text_element.translated_text) or not is_spiky(start)):
            continue
        group, queue, mixed = {start}, [start], False
        while queue:
            current = queue.pop()
            for other in keys:
                if other in group or not attached_boxes(bubbles[current].bubble_box, bubbles[other].bubble_box):
                    continue
                if other in heavy:
                    group.add(other)
                    queue.append(other)
                elif is_spiky(other):
                    mixed = True
        grouped |= group
        if not mixed:
            slanted |= group
    return slanted | _panel_shouts(page_data, page_gray, slanted, heavy)


def _panel_shouts(page_data, page_gray, slanted, heavy):
    """기울일 말풍선(slanted)과 같은 칸에 있고 원문 글자 크기가 비슷한, 굵게 쓰는 느낌표 대사의 말풍선 번호들 (heavy 가운데).

    한 사람이 잇따라 지르는 말은 말풍선 모양이 달라도 한 모양으로 쓴다 — 뾰족한 말풍선의 외침만 기울면 한 칸 안에서 글씨가
    갈린다. 느낌표가 없는 굵은 말(차분한 말·해설)은 외침이 아니어서 그대로 둔다. 칸을 나눌 수 없는 쪽은 더하지 않는다."""
    bubbles = page_data.speech_bubbles
    rest = [i for i in sorted(heavy - slanted) if re.search("[!！]", bubbles[i].text_element.translated_text)]
    if not slanted or not rest:
        return set()
    where = bubble_panels(page_data, page_gray, (*rest, *slanted))
    return {i for i in rest
            if where and any(where[j] == where[i]
                             and same_size_px(bubbles[j].text_element, bubbles[i].text_element, source=speech_px)
                             for j in slanted)}


# 말풍선 속이 흰 종이가 아니면(톤·선 톤·비치는 그림) 테두리 없는 검은 글자는 바탕에 묻힌다. 지운 글 자리에서 흰 종이가 아닌
# 화소가 _TONED_SHARE 이상이고 어두운 화소가 _TONED_MAX_DARK 미만이면(먹칠 바탕은 글자색을 따로 정한다) 흰 테두리를 두른다.
# 원문 글자 모양을 재서 테두리나 흰 글자색을 이미 정한 글, 속 빈 글꼴은 그대로 둔다. 테두리 전체 두께는 원문 글자 크기의
# _TONED_RIM_RATIO배(_TONED_RIM_PX 사이) — 글자 밖으로 보이는 폭은 그 절반
_TONED_SHARE = 0.2
_TONED_MAX_DARK = 0.5
_TONED_RIM_RATIO = 0.14
_TONED_RIM_PX = (2.0, 8.0)


def _toned_bubble_rim(page_gray, element, style, font_path):
    if page_gray is None or style.stroke_width > 0 or sum(style.color[:3]) > 3 * 128 or hollow_font(font_path)[0]:
        return style
    x1, y1, x2, y2 = (max(0, int(v)) for v in element.text_box[:4])
    region = page_gray[y1:y2, x1:x2]
    if region.size == 0:
        return style
    band = (element.look or {}).get("white_band")
    if band is False or (band is None and (
            float((region < _TONED_PAPER_LUMA).mean()) < _TONED_SHARE
            or float((region < DARK_BACKGROUND_LUMA).mean()) >= _TONED_MAX_DARK)):
        return style
    width = min(_TONED_RIM_PX[1], max(_TONED_RIM_PX[0], _TONED_RIM_RATIO * float(element.font_size or 0)))
    return replace(style, stroke_width=width, stroke_color=(255, 255, 255))


# 흰 종이가 아닌 바탕에서 흰 테두리를 두르는 검은 말풍선 글은 테두리를 원문 폭에 맞춘다. 원문 폭은 글마다 잰 값이고
# (_source_rim), 못 잰 글은 같은 칸의 비슷한 크기 글에서 잰 값을 따른다 — 한 칸 안에서 테두리 굵기가 갈리지 않게.
# 잰 폭은 1px 남짓 두껍게 나와 _RIM_BIAS_PX를 빼고, 글자 크기의 _RIM_MAX_RATIO배와 _RIM_MAX_PX를 넘지 않게 한다.
# 가는 글꼴의 획은 두꺼운 테두리에 묻히므로 획 폭을 테두리 폭의 _RIM_STROKE_SHARE배까지 받쳐 준다
_RIM_BIAS_PX = 1.0
_RIM_MAX_RATIO = 0.18
_RIM_MAX_PX = 8.0
_RIM_STROKE_SHARE = 0.6


def _source_rim(look):
    """검은 글자에 두른 원문 흰 테두리의 잰 폭 px — 못 쟀거나 테두리 없이 쓴 것이 확인됐으면 0."""
    if not look or "dark" in (look.get("bare") or ()):
        return 0.0
    if look.get("rim_px") and look.get("rim_polarity") == "dark":
        return float(look["rim_px"])
    return float(look.get("outline_px") or 0.0) if look.get("outline") and look.get("polarity") == "dark" else 0.0


def _bubble_rims(page_data, page_gray):
    """{말풍선 번호: 맞출 원문 테두리 폭 px} — 테두리 없이 쓴 것이 확인된 글(look["bare"])과 흰 글자는 이웃을 따르지 않는다."""
    texts = {i: bubble.text_element for i, bubble in enumerate(page_data.speech_bubbles) if bubble.text_element.translated_text}
    rims = {i: px for i, px in ((i, _source_rim(text.look)) for i, text in texts.items()) if px > 0}
    followers = [i for i, text in texts.items() if i not in rims and (text.look or {}).get("polarity") != "light"
                 and "dark" not in ((text.look or {}).get("bare") or ())]
    if not rims or not followers:
        return rims
    panels = bubble_panels(page_data, page_gray, [*rims, *followers])
    followed = {}
    for i in followers:
        near = [px for j, px in rims.items() if panels.get(i) is not None and panels.get(j) == panels[i]
                and same_size_px(texts[j], texts[i], source=speech_px)]
        if near:
            followed[i] = float(np.median(near))
    return {**rims, **followed}


def _follow_bubble_rim(element, style, font_path, rim_px):
    if (not rim_px or not element.font_size or style.stroke_width <= 0 or sum(style.color[:3]) > 3 * 128
            or min(style.stroke_color[:3]) < 200 or hollow_font(font_path)[0]):
        return style
    visible = min(_RIM_MAX_PX, _RIM_MAX_RATIO * float(element.font_size), float(rim_px) - _RIM_BIAS_PX)
    if 2.0 * visible <= style.stroke_width:
        return style
    return with_stroke_floor(replace(style, stroke_width=2.0 * visible),
                             max(style.min_stroke_px, _RIM_STROKE_SHARE * visible))


def _speech_geometry_cache(page_gray):
    # 같은 지운 바탕과 상자로 잰 내부·폭만 이 쪽에서 다시 쓴다.
    raw_shapes, widths = {}, {}

    def raw_interior(gray, box, text_box, *, bridged):
        if gray is not page_gray or gray is None:
            return bubble_shape.bubble_interior(gray, box, text_box, bridged=bridged)
        key = (tuple(box[:4]), tuple(text_box[:4]), bridged)
        if key not in raw_shapes:
            raw_shapes[key] = bubble_shape.bubble_interior(gray, box, text_box, bridged=bridged)
        return raw_shapes[key]

    def inner_width(gray, box):
        if gray is not page_gray or gray is None:
            return bubble_shape.inner_width(gray, box)
        key = tuple(box[:4])
        if key not in widths:
            widths[key] = bubble_shape.inner_width(gray, box)
        return widths[key]

    return raw_interior, inner_width


def _page_speech_geometry(page_data, page_gray):
    boxes = {index: _box_around_text(page_gray, bubble)
             for index, bubble in enumerate(page_data.speech_bubbles) if bubble.text_element.translated_text}
    rooms = {index: own_room(page_gray, page_data.speech_bubbles[index], page_data.speech_bubbles) for index in boxes}
    boxes.update({index: room[0] for index, room in rooms.items() if room})
    raw_interior, inner_width = _speech_geometry_cache(page_gray)

    interiors = {}
    for index, box in boxes.items():
        detected = page_data.speech_bubbles[index]
        interiors[index] = (_paper_interior(page_gray, box, detected.text_element.text_box,
                                             raw_interior=raw_interior, inner_width=inner_width)
                            if box is detected.bubble_box else rooms[index][1] if rooms[index] else None)
    return boxes, interiors, raw_interior, inner_width


def plan_speech_bubbles(page_data, page_gray=None, skip_steps=(), trace=None, joined=None) -> List[TextJob]:
    """쪽 말풍선마다 글씨체와 목표 영역을 정해 초기 방향을 고른다. 맞닿은 말풍선의 글씨체도 맞춘다.
    skip_steps·trace는 글씨 모양·굵기 맞추기 단계를 끄고 지켜볼 때 쓴다 (unify_speech_styles). joined는 이 쪽에서 이미 잰
    붙은 말풍선 무리 — 주지 않으면 글씨체를 맞출 때 잰다."""
    jobs = []
    dialogue_px = page_dialogue_px(page_data)
    unify_speech_styles(page_data, page_gray, skip_steps, trace, joined)
    boxes, interiors, raw_interior, inner_width = _page_speech_geometry(page_data, page_gray)
    slanted_bubbles = _slanted_bubbles(page_data, interiors, page_gray)
    bubble_rims = _bubble_rims(page_data, page_gray)
    page_height = page_data.image_rgb.shape[0] if page_data.image_rgb is not None else math.inf
    for index, bubble in enumerate(page_data.speech_bubbles):
        element = bubble.text_element
        if not element.translated_text:
            continue

        font_path = element_font_path(element)
        ref_size, entry_size = _reference_size(element), float(element.font_size or 0)  # 키운 사본이 크기를 덮어쓰기 전에
        element = prepare_element(element, font_path)

        stretched = boxes[index] is not bubble.bubble_box
        if stretched:
            bubble = replace(bubble, bubble_box=boxes[index])
        interior = interiors[index]
        if interior is None:
            # 검게 칠한 상자는 탐지 상자가 실제 상자보다 좁을 수 있다 — 그림에서 잰 테두리까지를 말풍선 상자로 쓴다
            bubble = replace(bubble, bubble_box=bubble_shape.dark_box(page_gray, bubble.bubble_box) or bubble.bubble_box)
        anchor = _bubble_anchor(bubble.bubble_box, interior)
        center = anchor if interior is not None else None
        target_width, target_height, wide_width = _bubble_target_size(
            bubble, element, None if stretched else page_gray, raw_interior=raw_interior, inner_width=inner_width)
        logger.debug(
            f"[bubble] 글자 {len(element.translated_text)}개 "
            f"bubble=({bubble.bubble_box[2] - bubble.bubble_box[0]}x{bubble.bubble_box[3] - bubble.bubble_box[1]}) "
            f"text_box=({element.text_box[2] - element.text_box[0]:.0f}x{element.text_box[3] - element.text_box[1]:.0f}) "
            f"target=({target_width:.0f}x{target_height:.0f}) pred_font={element.font_size}"
        )

        style = resolve_bubble_style(element, bubble.bubble_box, target_width, target_height, font_path)
        style = apply_text_look(style, look_for_font(element.look, font_path, element.font_size), freeform=False,
                                font_size=element.font_size) or style
        style = _toned_bubble_rim(page_gray, element, style, font_path)
        style = _follow_bubble_rim(element, style, font_path, bubble_rims.get(index))
        # 기울여 쓰기 — 번역 고치기에서 정했으면 그대로, 아니면 설정 '외침은 기울여 쓰기'가 고른 말풍선만
        # (_slanted_bubbles). 가로 계획만 기울인다 (세로 후보는 똑바로)
        slanted = element.slant_choice if element.slant_choice is not None else index in slanted_bubbles
        across = replace(style, slant=EXCLAMATION_SLANT) if slanted else style
        if interior is not None and bubble_shape.is_smooth_shape(interior):
            # 매끈한 말풍선은 줄마다 그 높이의 말풍선 안쪽 폭으로 맞춘다 (가시 말풍선은 사각 목표 영역 그대로 — 테두리는
            # 식자 검수가 지킨다)
            element = element.copy_with(room=BubbleRoom(*interior, cx=anchor[0], cy=anchor[1],
                                                        margin_ratio=OUTLINE_MARGIN_RATIO))
        # 가로와 한 단 세로를 각각 실제로 그릴 계획(맞춤·키우기까지)으로 만들어 구제 시험으로 고른다 — 가로가 기본
        original = element
        element, plan, grown, forced = _horizontal_bubble_plan(original, anchor, target_width, target_height,
                                                               font_path, across, dialogue_px, ref_size, interior)
        upright_args = (original, anchor, target_width, target_height, font_path, style, dialogue_px)
        upright = (_final_bubble_plan(*upright_args, vertical=True, ref_size=ref_size)
                   if config.ENABLE_VERTICAL_TEXT else None)
        if upright is not None:
            # 원문 상자가 말풍선보다 길면 세로 단도 그만큼 길어진다 — 기준점에 놓았을 때 쪽 밖으로 나가는 단은 쓰지 않는다
            half = text_extent(upright[1])[1] / 2
            if anchor[1] < half or anchor[1] + half > page_height:
                upright = None
        # 세로로 넘길지는 쉼표·마침표를 한 칸으로 친 세로 계획의 크기로 견준다 — 그렇게는 들어가지 않는 세로는 고르지 않는다
        upright_size = upright[1].font_size if upright is not None else 0
        if upright is not None and has_corner_marks(original.translated_text):
            with full_cell_marks():
                measured = _final_bubble_plan(*upright_args, vertical=True, ref_size=ref_size)
            upright, upright_size = (upright, measured[1].font_size) if measured is not None else (None, 0)
        first_width, margin_ratio = target_width, _TEXT_MARGIN_RATIO
        if halves_name(original, plan) and original.room is None and wide_width > target_width + 1:
            # 이름을 반으로 가른 가로 — 넓은 줄 폭(_WIDE_RETRY_RATIO의 그 폭)에서는 이름을 통째로 두고도 쓸 만큼 크게
            # 들어가면 그 계획을 쓴다. 세로 구제보다 먼저 본다 (가르지 않아도 되는 이름 때문에 세로로 넘기지 않게)
            wide = _final_bubble_plan(original, anchor, wide_width, target_height, font_path, across, dialogue_px,
                                      vertical=False, ref_size=ref_size)
            if (not cuts_name(original, wide[1]) and not halves_name(original, wide[1])
                    and short_word_split(original, wide[1].text) is None
                    and keeps_name_whole(wide[1].font_size, plan.font_size, entry_size)):
                (element, plan, grown), forced = wide, False
                target_width, margin_ratio = wide_width, OUTLINE_MARGIN_RATIO
        # 이름을 반으로 가른 가로는 짧은 말을 끊은 가로처럼, 세로가 글씨를 줄이지 않을 때만 세로로 넘긴다
        if (upright is not None and across is not style and original.slant_choice is None
                and bubble_vertical_rescue(original, plan.font_size, upright_size,
                                           forced or halves_name(original, plan), cuts_name(original, plan))):
            # 기울여 넓어진 가로가 세로에 지면 기울이지 않은 가로로 다시 견준다 — 기울임 때문에 세로로 넘기지 않는다
            # (번역 고치기에서 기울여 쓰기를 켠 대사는 기울임을 지킨다)
            flat = _horizontal_bubble_plan(original, anchor, target_width, target_height, font_path, style,
                                           dialogue_px, ref_size, interior)
            if not bubble_vertical_rescue(original, flat[1].font_size, upright_size,
                                          flat[3] or halves_name(original, flat[1]), cuts_name(original, flat[1])):
                (element, plan, grown, forced), across = flat, style
        choice_size = 0.0
        if upright is not None and bubble_vertical_rescue(original, plan.font_size, upright_size,
                                                          forced or halves_name(original, plan),
                                                          cuts_name(original, plan)):
            element, plan, grown = upright
            choice_size = float(upright_size)
            target_width, margin_ratio = first_width, _TEXT_MARGIN_RATIO  # 세로 계획은 처음 줄 폭으로 맞춘 것이다
        elif original.room is None and wide_width > target_width + 1 and plan.font_size < _WIDE_RETRY_RATIO * entry_size:
            wide = _final_bubble_plan(original, anchor, wide_width, target_height, font_path, across, dialogue_px,
                                      vertical=False, ref_size=ref_size)
            source = original.translated_text or ""
            if (wide[1].font_size > plan.font_size and short_word_split(original, wide[1].text) is None
                    and count_midword_breaks(source, wide[1].text) <= count_midword_breaks(source, plan.text)
                    and count_name_breaks(source, wide[1].text) <= count_name_breaks(source, plan.text)):
                element, plan, grown = wide
                target_width = wide_width
                margin_ratio = OUTLINE_MARGIN_RATIO
        fixed = bool(original.size_choice)
        if fixed:  # 번역 고치기에서 정한 크기 — 키운 사본 대신 고친 그대로, 그 크기로만
            element, grown = original, False
            plan = _fixed_size_plan(original, plan, target_width, target_height, font_path,
                                    style if plan.vertical else across, int(original.size_choice))
        x1, y1, x2, y2 = original.text_box[:4]
        split = None if fixed else split_column(original, plan, (
            (target_width, target_height), (x2 - x1, y2 - y1)))
        if split is not None:
            columns, size, text, column_height = split
            plan = replace(plan, font_size=size, text=text, vertical_columns=columns, vertical_column_height=column_height)
            choice_size = float(size)
        name_cut_plan = halved_name_plan = None
        if not fixed and not plan.vertical and has_names(original.translated_text) and not cuts_name(original, plan):
            def spare_plan(names, original=original, anchor=anchor, width=target_width, height=target_height,
                           font_path=font_path, style=across, dialogue_px=dialogue_px, ref_size=ref_size):
                return _final_bubble_plan(original, anchor, width, height, font_path, style, dialogue_px,
                                          vertical=False, ref_size=ref_size, names=names)[1]
            name_cut_plan = functools.partial(spare_plan, "cut")
            if has_halvable_names(original.translated_text) and not halves_name(original, plan):
                halved_name_plan = functools.partial(spare_plan, "halves")
        spare = None
        if upright is not None and not plan.vertical and not fixed:
            # 가로로 정한 글의 한 단 세로 예비 일감 — 처음 줄 폭으로 맞춘 세로 계획 그대로 (finalize_bubble이 쓴다)
            spare = TextJob(
                kind="bubble", index=index, element=upright[0], font_path=font_path, style=style, plan=upright[1],
                target_width=first_width, target_height=target_height, emphasis=upright[2], interior=interior,
                bubble_box=bubble.bubble_box, ref_size=ref_size, entry_size=entry_size,
                safe_rect=_bubble_safe_rect(bubble.bubble_box, first_width, target_height),
                target_rect=_bubble_target_rect(bubble.bubble_box, first_width, target_height, center),
                margin_ratio=_TEXT_MARGIN_RATIO, choice_size=float(upright_size),
            )
        jobs.append(TextJob(
            kind="bubble", index=index, element=element, font_path=font_path, style=style if plan.vertical else across,
            plan=plan,
            target_width=target_width, target_height=target_height, emphasis=grown,
            interior=interior,
            bubble_box=bubble.bubble_box, ref_size=ref_size, entry_size=entry_size,
            safe_rect=_bubble_safe_rect(bubble.bubble_box, target_width, target_height),
            target_rect=_bubble_target_rect(bubble.bubble_box, target_width, target_height, center),
            fixed_size=fixed, margin_ratio=margin_ratio, choice_size=choice_size if plan.vertical else 0.0,
            name_cut_plan=name_cut_plan, halved_name_plan=halved_name_plan, upright=spare,
            seam_wrapped=_split_at_seams(element, plan),
        ))
    _restore_short_lines(jobs)
    _restore_wrapped_lines(jobs)
    _stand_single_words(page_data, jobs, page_gray)
    _pull_to_walls(page_data, jobs, page_gray)
    return jobs


def _split_at_seams(element, plan):
    """가로 계획이 낱말을 갈랐고, 가른 자리가 모두 형태소 경계인가 — 처음 맞출 때 형태소 경계에서 가른 배치
    (text_fitting._seam_word_layout)."""
    source = element.translated_text or ""
    return (not plan.vertical and count_midword_breaks(source, plan.text) > 0
            and count_inside_breaks(source, plan.text) == 0)


# 모양 따라 맞추지 않는 말풍선(뾰족한 말풍선 등)은 네모 목표 영역으로 맞춘다 — 짧은 한 줄 글이 그 폭 때문에 식자에 들어온
# 크기보다 줄었으면, 말풍선 안쪽 흰 모양의 그 높이 폭에 한 줄로 들어가는 가장 큰 크기(들어온 크기까지)로 되돌린다. 방향을
# 고른 뒤에 한다 — 가로 계획을 먼저 키우면 세로 구제 판단이 달라져 방향이 바뀐다. 테두리에 닿는지는 식자 검수가 본다
_SHORT_LINE_MAX_LETTERS = 6


def _restore_short_lines(jobs):
    """네모 목표 폭 때문에 줄어든 가로 한 줄 짧은 글(문자·숫자 _SHORT_LINE_MAX_LETTERS자 이하)을 말풍선 안쪽 폭에 들어가는
    데까지 키운다 (식자에 들어온 크기까지). 크기를 정한 줄과 모양 따라 맞춘 말풍선은 그대로 둔다."""
    for job in jobs:
        plan = job.plan
        text = (plan.text or "").strip()
        entry = int(job.entry_size or 0)
        if (job.fixed_size or plan.vertical or job.interior is None or getattr(job.element, "room", None) is not None
                or not text or "\n" in text or int(plan.font_size) >= entry
                or sum(1 for ch in text if ch.isalnum()) > _SHORT_LINE_MAX_LETTERS):
            continue
        anchor = _bubble_anchor(job.bubble_box, job.interior)
        probe = job.element.copy_with(room=BubbleRoom(*job.interior, cx=anchor[0], cy=anchor[1],
                                                      margin_ratio=OUTLINE_MARGIN_RATIO))
        size = largest_fitting_size(probe, text, job.target_width, job.target_height, job.font_path, job.style,
                                        int(plan.font_size), entry)
        if size:
            job.plan, job.rendered = replace(plan, font_size=size), None


# 여러 줄 글과 긴 한 줄 글도 네모 목표 폭 때문에 들어온 크기보다 줄어든다 — 말풍선 안쪽 흰 모양에는 자리가 남는다. 지금
# 줄바꿈 그대로 안쪽 모양에 들어가는 가장 큰 크기(들어온 크기까지)로 되돌리되, 테두리와는 계획을 맞출 때와 같은 여백
# (_TEXT_MARGIN_RATIO)을 두고 _RESTORE_MIN_GAIN배 넘게 커질 때만 바꾼다
_RESTORE_MIN_GAIN = 1.08


def _restore_wrapped_lines(jobs):
    """네모 목표 폭 때문에 줄어든 가로 글을 지금 줄바꿈 그대로 말풍선 안쪽 모양에 들어가는 데까지 키운다 (식자에 들어온
    크기까지). 크기를 정한 줄과 모양 따라 맞춘 말풍선은 그대로 둔다."""
    for job in jobs:
        plan = job.plan
        entry, now = int(job.entry_size or 0), int(plan.font_size)
        if (job.fixed_size or plan.vertical or job.interior is None or getattr(job.element, "room", None) is not None
                or not (plan.text or "").strip() or now >= entry):
            continue
        anchor = _bubble_anchor(job.bubble_box, job.interior)
        probe = job.element.copy_with(room=BubbleRoom(*job.interior, cx=anchor[0], cy=anchor[1],
                                                      margin_ratio=_TEXT_MARGIN_RATIO))
        size = largest_fitting_size(probe, plan.text, job.target_width, job.target_height, job.font_path, job.style,
                                        now, entry)
        if size and size >= _RESTORE_MIN_GAIN * now:
            job.plan, job.rendered, job.grown_from = replace(plan, font_size=size), None, now


# 띄어쓰기 없는 한 낱말은 줄을 나눌 수 없어, 좁고 긴 말풍선에서는 가로 크기가 말풍선 폭에 묶인다. 방향과 크기를 다 정한 뒤에도
# 가로 크기가 한 단 세로 예비 계획 크기의 이 배에 못 미치는 한 낱말은 세로 예비 일감으로 바꾼다 — 세로 구제 시험
# (bubble_vertical_rescue)의 문턱보다 느슨한 문턱을 한 낱말에만 둔다. 두 크기가 이보다 가까운 글은 가로가 기본이다
_SINGLE_WORD_UPRIGHT_RATIO = 0.75


def _single_word(text):
    """띄어쓰기 없는 한 낱말인가 — 부호는 붙어 있어도 되고, 문자는 모두 한글 음절이어야 한다 (로마자·숫자가 든 말은 세로로
    세우지 않는다)."""
    word = (text or "").strip()
    letters = [ch for ch in word if ch.isalnum()]
    return bool(letters) and not any(ch.isspace() for ch in word) and all("가" <= ch <= "힣" for ch in letters)


# 원문이 한 단 세로로 크게 쓴 한 낱말은 문턱을 느슨하게 둔다 — 원문 기준 크기가 쪽 대사 크기의 _BIG_WORD_MIN_SIZE배 이상이고
# 원문 글 상자의 높이가 폭의 _BIG_WORD_MIN_COLUMN배 이상인 글. 길쭉한 말풍선을 채우던 큰 글은 가로가 조금만 작아도 말풍선이
# 빈다. 손글씨 글꼴로 쓸 글은 빼고, 기울여 쓴 가로는 식자에 들어온 크기를 지킨 것만 넘긴다
_BIG_WORD_UPRIGHT_RATIO = 0.87
_BIG_WORD_MIN_SIZE = 1.25
_BIG_WORD_MIN_COLUMN = 2.0


def _big_column_word(page_data, job, element):
    """원문이 한 단 세로로 크게 쓴 글인가."""
    dialogue = float(page_dialogue_px(page_data) or 0)
    if dialogue <= 0 or element.text_box is None:
        return False
    x1, y1, x2, y2 = element.text_box[:4]
    return job.ref_size >= _BIG_WORD_MIN_SIZE * dialogue and (y2 - y1) >= _BIG_WORD_MIN_COLUMN * max(1.0, x2 - x1)


# 세로로 넘기기 전에 가로 한 줄을 먼저 키워 본다 — 네모 목표 폭은 뾰족한 말풍선에서 좁게 재져, 세로 예비 계획만 키워지고 가로는
# 자리가 있어도 못 큰다. 말풍선 안쪽 흰 모양의 그 줄 높이 폭에 들어가는 데까지 세로 예비 크기로 키우고, 테두리와는 계획을
# 맞출 때와 같은 여백(_TEXT_MARGIN_RATIO)을 둔다. 문자가 _SHORT_WORD_MAX_LETTERS자 이하인 낱말은 느슨한 문턱을 쓰지 않는다
# (짧은 말은 세로로 세우는 것보다 가로 한 줄이 읽기 쉽다). 세로로 긴 네모 글 상자에 원문 한 단이 상자 높이의
# _TALL_BOX_TEXT_SHARE 넘게 쓰인 글은 상자의 높이를 쓰는 글이라 짧아도 느슨한 문턱을 그대로 쓴다
_SHORT_WORD_MAX_LETTERS = 2
_TALL_BOX_RATIO = 1.5
_TALL_BOX_TEXT_SHARE = 0.5


def _widen_single_line(job, size):
    """가로 한 줄 계획을 말풍선 안쪽 흰 모양의 그 줄 높이 폭에 들어가는 데까지 size로 키운다 (못 키우면 그대로)."""
    plan = job.plan
    text = (plan.text or "").strip()
    if not text or "\n" in text or float(plan.font_size) >= size:
        return
    probe = job.element
    if getattr(probe, "room", None) is None:
        if job.interior is None:
            return
        anchor = _bubble_anchor(job.bubble_box, job.interior)
        probe = probe.copy_with(room=BubbleRoom(*job.interior, cx=anchor[0], cy=anchor[1], margin_ratio=_TEXT_MARGIN_RATIO))
    found = largest_fitting_size(probe, text, job.target_width, job.target_height, job.font_path, job.style,
                                     int(plan.font_size), int(size))
    if found:
        job.plan, job.rendered, job.grown_from = replace(plan, font_size=found), None, job.grown_from or int(plan.font_size)


def _tall_text_box(job, element, page_gray):
    """세로로 긴 네모 글 상자(흰 해설 상자·검은 상자)에 원문 한 단이 상자 높이의 _TALL_BOX_TEXT_SHARE 넘게 쓰인 글인가."""
    x1, y1, x2, y2 = job.bubble_box[:4]
    if page_gray is None or element.text_box is None or (y2 - y1) < _TALL_BOX_RATIO * (x2 - x1):
        return False
    if (element.text_box[3] - element.text_box[1]) < _TALL_BOX_TEXT_SHARE * (y2 - y1):
        return False
    return bool(bubble_shape.is_dark_bubble(page_gray, job.bubble_box)
                or bubble_shape.is_caption_box(page_gray, job.bubble_box, element.text_box, job.interior))


def _stand_single_words(page_data, jobs, page_gray=None):
    """가로로 정한 한 낱말 대사를 한 단 세로 예비 계획과 견준다. 세로 예비가 더 크면 먼저 가로 한 줄을 말풍선 안쪽 모양에
    들어가는 데까지 그 크기로 키우고(_widen_single_line), 그래도 가로가 한참 작으면 세로 예비 일감으로 바꾼다. 크기를 정한
    줄은 그대로 둔다. 기울여 쓴 가로도 그대로 두되 (기울임 때문에 좁아진 가로를 세로로 넘기지 않는다), 원문이 한 단 세로로 크게
    쓴 글은 느슨한 문턱으로 한 번 더 본다 — 짧은 낱말은 세로로 긴 네모 글 상자에 쓴 것만."""
    for at, job in enumerate(jobs):
        spare = job.upright
        if spare is None or job.plan.vertical or job.fixed_size:
            continue
        element = page_data.speech_bubbles[job.index].text_element
        word = (element.translated_text or "").strip()
        if not _single_word(word):
            continue
        upright = float(spare.choice_size or spare.plan.font_size)
        _widen_single_line(job, upright)
        across, slanted = float(job.plan.font_size), bool(getattr(job.style, "slant", 0))
        if not slanted and across < _SINGLE_WORD_UPRIGHT_RATIO * upright:
            jobs[at] = spare
        elif (across < _BIG_WORD_UPRIGHT_RATIO * upright and element.font_style != "handwriting"
              and (sum(1 for ch in word if ch.isalnum()) > _SHORT_WORD_MAX_LETTERS
                   or _tall_text_box(job, element, page_gray))
              and (not slanted or across >= job.entry_size) and _big_column_word(page_data, job, element)):
            jobs[at] = spare


# 칸 벽이나 쪽 가장자리에 잘린 말풍선 —보이는 흰 자리의 가운데에 놓은 글 덩어리가 원문 글 자리보다 벽에서 한참 멀면 벽 쪽으로
# 옮긴다 (원문은 잘린 말풍선의 글을 벽 가까이에 두는 일이 많다). 원문 글 상자의 가운데와 벽 쪽 끝은 넘지 않고, 벽에서는
# 테두리 검수 여백(OUTLINE_MARGIN_RATIO)을 지킨다. 조금 옮겨지는 글은 그대로 둔다 — 원문보다 넓은 번역이 테두리에 붙는다
_WALL_NEAR_PX = 6       # 그 곧은 끝과 칸의 변·쪽 가장자리 사이로 허용하는 거리
_WALL_PULL_MIN = 0.5    # 글자 크기의 이 배 이상 옮겨질 때만


def _wall_pull(job, sides, page_width):
    """벽에 잘린 말풍선의 글 덩어리를 벽 쪽으로 옮길 폭 (왼쪽이 음수) — 한쪽만 벽에 잘린 가운데 정렬 계획이 아니면 0."""
    plan = job.plan
    if job.interior is None or plan.anchor != "mm" or job.element.text_box is None:
        return 0.0
    ends = _flat_ends(job.interior)
    if ends is None:
        return 0.0

    def at_wall(x):
        return (x <= _WALL_NEAR_PX or x >= page_width - _WALL_NEAR_PX
                or any(abs(x - side) <= _WALL_NEAR_PX for side in sides()))

    flat_left, flat_right, left, right = ends
    walled_left, walled_right = flat_left and at_wall(left), flat_right and at_wall(right)
    if walled_left == walled_right:
        return 0.0
    width, _ = text_extent(plan)
    reach = OUTLINE_MARGIN_RATIO * float(plan.font_size) + width / 2.0
    source_left, source_right = float(job.element.text_box[0]), float(job.element.text_box[2])
    source_middle = (source_left + source_right) / 2.0
    if walled_left:
        return min(0.0, max(source_middle, source_left + width / 2.0, left + reach) - plan.center_x)
    return max(0.0, min(source_middle, source_right - width / 2.0, right - reach) - plan.center_x)


def _pull_to_walls(page_data, jobs, page_gray):
    """칸 벽에 잘린 말풍선의 글 덩어리를 원문 글 자리까지 벽 쪽으로 옮긴다 (크기를 정한 줄은 그대로)."""
    if page_gray is None:
        return
    sides = functools.lru_cache(maxsize=None)(lambda: tuple(panel_sides(page_data, page_gray)))
    for job in jobs:
        if job.fixed_size:
            continue
        pull = _wall_pull(job, sides, page_gray.shape[1])
        if abs(pull) < max(1.0, _WALL_PULL_MIN * float(job.plan.font_size)):
            continue
        job.wall_pull = (pull, job.target_rect)
        job.plan, job.rendered = replace(job.plan, center_x=job.plan.center_x + pull), None
        if job.target_rect is not None:
            x1, y1, x2, y2 = job.target_rect
            job.target_rect = (int(round(x1 + pull)), y1, int(round(x2 + pull)), y2)


# 강조 대사 —원문이 쪽 대사 중앙 크기의 1.25배 이상이거나 굵은 외침·장식 글씨로 판정된 말풍선은 한국어도 쪽 대사 중앙의
# 1.25~1.5배를 목표로 키운다(들어가는 데까지). 강조가 보통 대사와 같은 크기로 들어가 원문의 크기 차이가 사라졌다
_EMPHASIS_SOURCE_RATIO = 1.25


def is_emphasis(element, dialogue_px, ref=None):
    """원문 기준 크기(ref, 없으면 _reference_size)가 쪽 대사 중앙의 1.25배 이상이거나, 굵기·모양으로 강조이면서 기준 크기가
    쪽 대사 이상인 줄. 굵기·모양만으로 강조인 작은 줄(기준 크기 < 쪽 대사)은 쪽 대사 1.25~1.5배 목표를 쓰지 않는다."""
    if not dialogue_px:
        return False
    size = float(ref) if ref else _reference_size(element)
    if size >= _EMPHASIS_SOURCE_RATIO * dialogue_px:
        return True
    styled = (element.font_style_reason in ("bold_weight", "shape_threshold_bold")
              or element.font_style in _SHOUT_SHAPE_STYLES)
    return styled and size >= dialogue_px


# 말풍선 글자와 테두리 사이에 두는 여백 — 글자 크기의 이 배. 처음 맞출 때 안쪽 폭에서 양쪽으로 빼고, 식자 검수도 사각 안전
# 영역을 같은 폭까지 좁혀 본다 (어기면 위치 조정 → 줄바꿈 → 축소 순으로 고친다). 맞출 때와 검수가 같은 여백을 써야 맞춰 둔
# 줄을 검수가 다시 좁히거나 줄이지 않는다. 값을 키우면 좁은 말풍선이 한두 글자 폭이 되어 어절이 쪼개진다
_TEXT_MARGIN_RATIO = 0.35
# 말풍선 모양대로 맞추지 않는(네모 목표 영역) 말풍선의 가로 계획이 원문 크기의 이 배 아래로 들어가면, 안쪽 폭에서 여백을
# 테두리 검수 여백(OUTLINE_MARGIN_RATIO)만큼만 뺀 줄 폭으로 한 번 더 맞춰 더 크면 그 계획과 줄 폭을 쓴다 — 처음 여백은
# 글자 크기에 비례해 큰 글자일수록 말풍선을 좁게 보고, 어절을 지키느라 원문보다 한참 작게 넣는다. 세로 구제는 처음 줄 폭의
# 계획으로 먼저 판단하고, 짧은 말을 끊거나 어절 중간 끊김이 늘어나는 넓은 계획은 쓰지 않는다. 이렇게 맞춘 계획은 검수도
# 그 여백으로 본다
_WIDE_RETRY_RATIO = 0.9
DARK_BACKGROUND_LUMA = 100  # 이보다 어두운 픽셀을 먹칠로 본다


def look_for_font(look, font_path, font_size):
    """그 글꼴로 그릴 때 따를 원문 글자 모양. 속 빈(외곽선) 글꼴은 테두리가 글자 몸통을 채우므로, 외곽선을 확인한 글이면
    글자색과 테두리색을 맞바꾸고 테두리 폭을 획 속을 메울 만큼으로 둔다 — 몸통과 외곽선의 색이 원문과 같아진다.
    속 빈 글꼴은 원문 글자색(tint)과 색 테두리(rim_tint)를 따르지 않는다. 그 밖의 글꼴·모양은 그대로."""
    if look and (look.get("tint") or look.get("rim_tint")) and hollow_font(font_path)[0]:
        look = {key: value for key, value in look.items() if key not in ("tint", "rim_tint")}
    if not look or not look.get("outline") or not look.get("polarity"):
        return look
    hollow, half_width = hollow_font(font_path)
    if not hollow:
        return look
    return {**look, "polarity": "light" if look["polarity"] == "dark" else "dark",
            "outline_px": half_width * float(font_size or 0), "fill_px": None}
