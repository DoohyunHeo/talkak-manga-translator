"""가로·세로 배치의 글자 크기와 줄바꿈을 찾는다.

진입점:
    find_best_fit_font(req: FitRequest) -> (wrapped_text, font_size)
    find_best_fit_font_vertical(req: FitRequest) -> (text, font_size, fits)

가로는 줄바꿈 전략과 폭 비율을 조합하고, 세로는 큰 크기부터 작은 크기 순으로 검사한다.
크기 탐색 상한은 기준 크기 × MODEL_FONT_SIZE_CEILING_RATIO이며,
기준 크기 × MODEL_FONT_SIZE_FLOOR_RATIO보다 작은 후보에는 감점을 더한다.
기준 크기는 호출자가 FitRequest.initial_font_size에 넘긴 원문 기준 크기다.
"""
import logging
import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np

from src import config
from src.text_renderer import (
    measure_character_body_height_ratio,
    measure_line,
    measure_text,
    measure_vertical_block,
)
from src import phrase_rules
from src.break_marks import carries_phrases, tight_boundaries
from src.text_wrapping import (
    FORBIDDEN_LINE_PENALTY,
    LINE_HEAD_FORBIDDEN,
    LINE_TAIL_FORBIDDEN,
    PHRASE_END_MARKS,
    TALL_BUBBLE_RATIO,
    attached_seam_offsets,
    break_tokens,
    build_wrap_candidates,
    is_determiner,
    count_lone_middle_lines,
    count_midword_breaks,
    count_name_breaks,
    count_name_halvings,
    count_tail_breaks,
    count_unnatural_breaks,
    has_halvable_names,
    is_layout_equivalent,
    visible_len,
    word_break_offsets,
    wrap_keep_determiners,
    wrap_keep_phrases,
    wrap_text_korean,
    wrap_text_seams,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitRequest:
    """한 텍스트 요소의 피팅 입력 묶음.

    가로/세로 피팅과 스코어링 전반을 관통하는 공통 인자를 한 번에 전달한다.
    target_*는 텍스트가 들어가야 할 영역 크기 — 가로/세로 피팅이 서로 다른
    영역을 쓸 수 있다 (text_layout._fit_bubble_text·_upright_column 참고).
    """
    text: str
    font_path: str
    style: object  # TextStyle (text_renderer) — measure_* 함수에 그대로 전달
    target_width: float
    target_height: float
    initial_font_size: float
    char_ratio_target: Optional[float] = None
    char_ratio_reference_height: Optional[float] = None
    in_bubble: bool = True  # 말풍선 밖 글자는 세로 채움 점수를 쓰지 않고, 좁은 말풍선 줄 줄이기도 하지 않는다
    room: Optional["BubbleRoom"] = None  # 말풍선 모양 — 있으면 줄마다 그 높이의 폭으로 들어가는지 본다
    # 이름·지명 다루기 — "whole"이면 글자 단위 줄바꿈이 이름 안에서는 줄을 바꾸지 않고, "halves"면 반으로 가를 수 있는
    # 이름만 한가운데에서 바꿀 수 있으며 그 자리를 활용 꼬리 앞과 같은 급으로 친다. None이면 말풍선 글의 이름을 그 둘로
    # 다시 맞춰 고르고(find_best_fit_font), "cut"이면 다시 맞추지 않는다
    names: Optional[str] = None

    @property
    def bubble_ratio(self) -> float:
        return self.target_height / max(self.target_width, 1)


# 말풍선 모양 따라 쓰기 — 줄마다 쓸 수 있는 폭을 그 줄이 놓일 높이에서 말풍선 안쪽이 실제로 넓은 만큼으로 잡는다. 둥근
# 말풍선은 가운데 줄이 넓고 위아래 줄이 좁다. 거리 지도는 bubble_shape.bubble_interior가
# 지운 쪽에서 재고, 테두리에서 글자 크기의 margin_ratio배를 뗀 곳까지 쓴다. 글자 덩어리는 (cx, cy)를 가운데로 둔다.
# 한글 잉크는 줄 칸 높이의 가운데 _SHAPE_INK_BAND에만 찍힌다 — 줄 칸 전체에서 가장 좁은 곳을 잡으면 가시 끝·곡선이 칸
# 위아래에만 걸려도 폭을 좁게 잡아 가시 말풍선·납작한 말풍선에서 글자가 작아진다
# 줄 폭은 잉크 띠 높이들의 폭 가운데 하위 _SHAPE_ROW_PERCENTILE% — 가장 좁은 곳을 쓰면 가시 말풍선에서 가시 끝이 한 높이만
# 파고들어도 줄 전체가 좁아진다. 실제 잉크가 테두리에 닿는지는 식자 검수(말풍선 안쪽 흰 모양)가 픽셀로 가린다
_SHAPE_MAX_LINES = 8
_SHAPE_INK_BAND = 0.65
_SHAPE_ROW_PERCENTILE = 15


@dataclass(frozen=True, eq=False)
class BubbleRoom:
    dist: np.ndarray      # 안쪽 흰 영역의 테두리까지 거리
    x0: int               # 거리 지도의 쪽 좌표
    y0: int
    cx: float             # 글자 덩어리 가운데
    cy: float
    margin_ratio: float
    _extents: dict = field(default_factory=dict, repr=False)
    _widths: dict = field(default_factory=dict, repr=False)

    def _reach(self, margin: float):
        """행마다 cx에서 왼쪽·오른쪽으로 테두리 여백 안에 머무는 거리 (px) — 여백 값마다 한 번 잰다."""
        key = max(1, int(round(margin)))
        if key not in self._extents:
            ok = self.dist >= key
            c = int(round(self.cx)) - self.x0
            if not 0 <= c < ok.shape[1]:
                zero = np.zeros(ok.shape[0])
                self._extents[key] = (zero, zero)
            else:
                left, right = ok[:, :c + 1][:, ::-1], ok[:, c:]
                self._extents[key] = (np.where(left.all(axis=1), left.shape[1], np.argmin(left, axis=1)).astype(float),
                                      np.where(right.all(axis=1), right.shape[1], np.argmin(right, axis=1)).astype(float))
        return self._extents[key]

    def widths(self, n_lines: int, block_height: float, font_size: float):
        """덩어리를 n_lines줄·높이 block_height로 cy에 두었을 때 줄마다 쓸 수 있는 폭 (줄 칸 가운데 잉크 띠의 좁은 쪽).
        같은 줄 수·높이·크기는 한 번만 잰다 — 줄바꿈 후보마다 같은 값을 다시 묻는다."""
        key = (n_lines, float(block_height), float(font_size))
        found = self._widths.get(key)
        if found is not None:
            return found
        left, right = self._reach(self.margin_ratio * float(font_size))
        top = self.cy - block_height / 2.0 - self.y0
        slot = block_height / max(1, n_lines)
        pad = slot * (1.0 - _SHAPE_INK_BAND) / 2.0
        out = []
        for i in range(n_lines):
            a, b = int(math.floor(top + i * slot + pad)), int(math.ceil(top + (i + 1) * slot - pad))
            if a < 0 or b > len(left) or b <= a:
                out.append(0.0)
                continue
            # 보간할 두 행의 폭이 같으면 백분위가 바로 그 폭이다. 다를 때는 기존 보간과 반올림을 그대로 쓴다.
            widths = np.minimum(left[a:b], right[a:b])
            rank = (len(widths) - 1) * (_SHAPE_ROW_PERCENTILE / 100.0)
            low, high = math.floor(rank), math.ceil(rank)
            widths.partition((low, high))
            width = widths[low] if widths[low] == widths[high] else np.percentile(widths, _SHAPE_ROW_PERCENTILE)
            out.append(2.0 * float(width))
        self._widths[key] = tuple(out)
        return self._widths[key]


def _line_overflow(req: FitRequest, wrapped_text: str, font_size, text_h: float) -> float:
    """말풍선 모양에서 줄마다 쓸 수 있는 폭을 넘은 픽셀의 합."""
    lines = [line for line in wrapped_text.split("\n") if line.strip()]
    if not lines:
        return 0.0
    rooms = req.room.widths(len(lines), text_h, font_size)
    return sum(max(0.0, measure_line(line, req.font_path, font_size, req.style) - room) for line, room in zip(lines, rooms))


def fit_overflow_px(req: FitRequest, wrapped_text: str, font_size, text_w: float, text_h: float,
                    width: Optional[float] = None) -> float:
    """목표 영역을 넘은 픽셀 — 말풍선 모양이 있으면 줄마다 그 높이의 폭, 없으면 사각형(폭 width, 기본은 목표 폭)."""
    over_h = max(0.0, text_h - req.target_height)
    if req.room is not None:
        return _line_overflow(req, wrapped_text, font_size, text_h) + over_h
    return max(0.0, text_w - (req.target_width if width is None else width)) + over_h


def fits_target(req: FitRequest, wrapped_text: str, font_size) -> bool:
    """그 크기의 줄바꿈이 목표 영역(말풍선 모양이 있으면 그 모양)에 들어가는지."""
    text_w, text_h = measure_text(wrapped_text, req.font_path, int(font_size), req.style)
    return fit_overflow_px(req, wrapped_text, int(font_size), text_w, text_h) <= 0.0


def _shape_wrap(req: FitRequest):
    """말풍선 모양 따라 줄바꿈 — 줄 수를 늘려 가며 줄마다 그 높이의 폭까지 어절을 채워, 어절이 모두 들어가는 가장 적은
    줄 수. 원문에 정한 줄바꿈이 있거나 끝내 안 들어가면 보통 줄바꿈으로."""
    def shape_wrap(text, font_path, font_size, style, max_width):
        tokens = break_tokens(text.split())
        if not tokens or "\n" in text.strip():
            return wrap_text_korean(text, font_path, font_size, style, max_width)
        for n in range(1, min(len(tokens), _SHAPE_MAX_LINES) + 1):
            block_h = measure_text("\n".join(["가"] * n), font_path, font_size, style)[1]
            lines, i = [], 0
            for room in req.room.widths(n, block_h, font_size):
                line = tokens[i][1]
                i += 1
                while i < len(tokens) and measure_line(line + "".join(tokens[i]), font_path, font_size, style) <= room:
                    line += "".join(tokens[i])
                    i += 1
                lines.append(line)
                if i >= len(tokens):
                    break
            if i >= len(tokens):
                return "\n".join(lines)
        return wrap_text_korean(text, font_path, font_size, style, max_width)
    return shape_wrap


def _wrap_candidates(req: FitRequest):
    """줄바꿈 전략들 — 말풍선 모양이 있으면 모양 따라 줄바꿈을 더한다."""
    candidates = build_wrap_candidates(req.text, req.bubble_ratio, req.names)
    return candidates + [_shape_wrap(req)] if req.room is not None else candidates


class FitCandidate(NamedTuple):
    """피팅 탐색이 낳은 후보 하나 — 스코어 비교와 로그에 쓰인다."""
    score: float
    wrapped_text: str
    font_size: int
    wrap_name: str
    width_ratio: float
    fits: bool


def get_char_ratio_target(element):
    """요소의 글자 높이 비율 목표값을 돌려준다. 값이 없거나 유효하지 않으면 None."""
    char_ratio = getattr(element, "font_char_ratio", None)
    if char_ratio is None:
        return None
    try:
        char_ratio = float(char_ratio)
    except (TypeError, ValueError):
        return None
    return char_ratio if char_ratio > 0 else None


def _get_font_search_start(initial_font_size):
    # 시작점 = 원문 측정 크기 (가독성 하한만 보장). 측정값이 곧 원문 글자
    # 크기이므로 그대로 시작해야 번역문이 원문과 같은 크기로 식자된다.
    return max(
        config.MIN_FONT_SIZE,
        min(
            config.MAX_FONT_SIZE,
            max(int(round(initial_font_size)), config.MIN_READABLE_TEXT_SIZE + 2),
        ),
    )


def _get_model_font_upper_bound(initial_font_size):
    predicted_size = max(1, int(round(initial_font_size)))
    growth_ratio = max(1.0, float(config.MODEL_FONT_SIZE_CEILING_RATIO))
    capped_size = int(math.floor(predicted_size * growth_ratio))
    return max(
        config.MIN_FONT_SIZE,
        min(config.MAX_FONT_SIZE, max(predicted_size, capped_size)),
    )


def _find_best_font_size(req: FitRequest, start_size, candidate_width, wrap_fn, min_size=None, *, overflows=None):
    """가장 큰 '들어가는' 크기를 이분 탐색으로 찾습니다.

    크기가 작아질수록 줄당 단어가 늘어 줄 수·폭·높이가 같이 줄어들므로
    fits(size)는 단조: 한 번 들어가면 더 작은 크기도 들어간다. 선형 1px
    감소 스캔 대비 측정 횟수를 O(범위) → O(log 범위)로 줄인다.
    """
    minimum_size = max(config.MIN_FONT_SIZE, min_size or config.MIN_FONT_SIZE)
    start_size = max(int(start_size), minimum_size)

    if overflows is None:
        overflows = {}
    # 모양이 있으면 줄마다 실제 폭을 쓰므로 후보 폭은 줄바꿈만 바꾼다. 사각 영역은 넘침도 후보 폭에 따라 달라진다.
    width_key = candidate_width if req.room is None else None

    def _attempt(size):
        wrapped = wrap_fn(req.text, req.font_path, size, req.style, candidate_width)
        key = (wrapped, size, width_key)
        if key not in overflows:
            text_w, text_h = measure_text(wrapped, req.font_path, size, req.style)
            overflows[key] = fit_overflow_px(req, wrapped, size, text_w, text_h, width=candidate_width)
        return wrapped, overflows[key]

    wrapped_hi, overflow_hi = _attempt(start_size)
    if overflow_hi <= 0.0:
        return wrapped_hi, start_size, True

    wrapped_lo, overflow_lo = _attempt(minimum_size)
    if overflow_lo > 0.0:
        # 최소 크기로도 안 들어감 → 오버플로가 가장 작은 최소 크기를 반환.
        return wrapped_lo, minimum_size, False

    lo, hi = minimum_size, start_size  # 불변식: fits(lo)=True, fits(hi)=False
    best_wrapped = wrapped_lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        wrapped_mid, overflow_mid = _attempt(mid)
        if overflow_mid <= 0.0:
            lo, best_wrapped = mid, wrapped_mid
        else:
            hi = mid
    return best_wrapped, lo, True


# 원문에서 잰 글자 비율과 렌더 측정치의 상대 오차에 곱하는 감점
FONT_CHAR_SCORE_WEIGHT = 42.0


def _char_ratio_penalty(req: FitRequest, text_for_measure, font_size):
    """원문에서 잰 글자 비율과 렌더 측정치의 상대 오차 페널티 (가로/세로 공통)."""
    reference_height = (
        max(float(req.char_ratio_reference_height), 1.0)
        if req.char_ratio_reference_height is not None
        else req.target_height
    )
    measured_char_ratio = measure_character_body_height_ratio(
        text_for_measure,
        req.font_path,
        font_size,
        req.style,
        reference_height=reference_height,
    )
    char_rel_error = abs(measured_char_ratio - req.char_ratio_target) / max(req.char_ratio_target, 1e-4)
    return char_rel_error * FONT_CHAR_SCORE_WEIGHT


MIDWORD_BREAK_PENALTY = 40.0
# 활용 꼬리 앞 줄바꿈은 일반 어절 중간 끊김과 구분해 TAIL_BREAK_PENALTY만큼 감점한다.
TAIL_BREAK_PENALTY = 12.0
# 띄어쓰기 자리라도 붙여 두어야 읽히는 짝 — 한 글자 관형사·부사+다음 어절(두 분·이 거·안 되는), 숫자+단위
# (스무 살·3번), 이름+호칭(○○ 짱), 앞말+한 글자 의존명사(방금 거). 끊으면 한 번에 크기 5px만큼 깎는다
GLUED_BREAK_PENALTY = 20.0
# 붙여 읽는 자리(품사 규칙이 찾은 자리, 끊어 읽기 표시를 받은 글은 표시가 없던 띄어쓰기)에서 줄을 바꾸면 그 자리의
# 세기(0~1)에 이 값을 곱해 깎는다 — 가장 센 자리가 크기 2.5px 몫이라, 그 자리를 피하느라 글씨가 그보다 더 작아지면 크기가
# 이긴다
TIGHT_BREAK_PENALTY = 10.0
# 짧은 본용언과 거기 붙여 쓴 보조용언 사이('해/줘')에서 줄을 바꾸면 붙여 읽는 자리 감점에 이만큼 더 깎는다 — 합치면 붙여
# 두어야 읽히는 짝을 끊은 것(GLUED_BREAK_PENALTY)과 같은 급이다. 사람이 식자한 책은 이 자리에서 줄을 거의 바꾸지 않는다
ATTACHED_BREAK_PENALTY = 10.0
# 뒤 어절과 붙여 읽는 한 글자 부사. 그 밖의 한 글자 어절은 일반 어절 경계로 다룬다.
_CLINGING_ADVERBS = ("안", "못", "잘", "다", "더", "또", "꼭", "좀", "참", "막", "딱", "쭉", "늘", "곧", "꽤", "확", "푹", "싹")
_UNITS = ("살", "번", "개", "명", "원", "권", "화", "회", "시", "분", "초", "년", "월", "일", "장", "층", "등", "배", "킬로", "미터")
_NUMBER_WORDS = ("다섯", "여섯", "일곱", "여덟", "아홉", "스무", "서른", "마흔", "예순", "일흔", "여든", "아흔")
_HONORIFICS = ("짱", "쨩", "씨", "군", "님", "선배", "양", "공")
# 앞말에 붙어 읽히는 한 글자 명사 — 의존명사와 때를 가리키는 말(하루 전·다음 날). '걸·건·게'는 '거'에
# 조사가 줄어 붙은 꼴이다 (거를·거는·것이)
_BOUND_NOUNS = ("거", "것", "걸", "건", "게", "수", "때", "적", "줄", "데", "뿐", "전", "후", "날", "뒤", "쯤", "째")
# 관형사처럼 뒷말을 꾸미는 한 글자 대명사 (내 꿈·제 일)
_POSSESSIVES = ("내", "제", "니")
_EDGE_MARKS = re.compile(r"^[^0-9A-Za-z가-힣]+|[^0-9A-Za-z가-힣]+$")
_KO_PARTICLE_TAIL = re.compile(r"(이|가|은|는|을|를|의|도|만|야|아|이야|한테|에게|랑|이랑|과|와)?[^0-9A-Za-z가-힣]*$")
_PHRASE_END = re.compile(r"[^0-9A-Za-z가-힣]$")
# 말풍선에서 문장 부호로 끝난 어절 뒤에 같은 줄로 뒷말을 이으면 PHRASE_JOIN_PENALTY만큼 감점한다.
PHRASE_JOIN_PENALTY = 8.0
# 세 줄 이상인 덩어리에서 SHORT_RUN_CHARS 글자 이하 짧은 줄이 잇따르면 한 쌍마다 깎는다 — 부호 뒤에서 거푸 끊어 짧은 줄이
# 쌓이지 않게 (부호 뒤에 이어 붙이는 감점보다 조금 크게 잡아, 이어 붙인 한 줄이 짧은 두 줄을 이긴다)
SHORT_RUN_CHARS = 3
SHORT_RUN_PENALTY = 10.0
# 말풍선보다 한참 납작한 글자 덩어리를 깎는 기준 — 덩어리 세로/가로가 말풍선 세로/가로의 ASPECT_MIN배(정사각형까지)보다
# 낮으면 모자란 비율의 로그에 ASPECT_PENALTY를 곱해 감점한다.
ASPECT_MIN = 0.5
ASPECT_CAP = 1.0
ASPECT_PENALTY = 15.0


def count_phrase_joins(wrapped_text):
    """문장 부호로 끝난 어절 조각 뒤에서 줄을 바꾸지 않고 같은 줄에 뒷말을 이은 곳의 수 (띄어쓰기 없이 이은 곳도)."""
    return sum(1 for line in (wrapped_text or "").split("\n") for _, word in break_tokens(line.split())[:-1]
               if word[-1] in PHRASE_END_MARKS)


_SENTENCE_END_MARKS = ".!?！？"


def count_sentence_joins(wrapped_text):
    """문장을 끝내는 부호(.!?)로 끝난 어절 뒤에서 줄을 바꾸지 않고 같은 줄에 다음 문장의 첫말을 이은 곳의 수."""
    return sum(1 for line in (wrapped_text or "").split("\n") for _, word in break_tokens(line.split())[:-1]
               if word[-1] in _SENTENCE_END_MARKS)


def _clings_forward(word):
    """한 글자 관형사·부사가 뒤 어절에 붙어 읽히는지('두 분'·'이 거'·'안 되는'). 쉼표·문장 부호로 끝나면('응,'·
    '어?') 거기서 말이 끊겨 아니다 — 그러지 않으면 부호 뒤에서 바꾼 줄이 붙일 짝 끊김으로 깎인다."""
    core = _EDGE_MARKS.sub("", word)
    return len(core) == 1 and not _PHRASE_END.search(word) and (_modifies_next(core) or core in _CLINGING_ADVERBS)


def _modifies_next(core):
    """뒷말을 꾸미는 한 글자 관형사·대명사인지."""
    return is_determiner(core) or core in _POSSESSIVES


def _keep_together(left, right):
    """공백으로 나뉜 두 어절을 한 줄에 두어야 하는지."""
    a, b = _EDGE_MARKS.sub("", left), _EDGE_MARKS.sub("", right)
    if not a or not b:
        return False
    if _clings_forward(left):
        return True
    if (a[-1].isdigit() or a in _NUMBER_WORDS) and b.startswith(_UNITS):
        return True
    core = _KO_PARTICLE_TAIL.sub("", b) or b
    if core in _HONORIFICS:
        return True
    return core in _BOUND_NOUNS


def _breaks_at(boundaries, wrapped_text):
    """줄 경계 가운데 boundaries(공백을 뺀 누적 글자 수)에 든 곳의 수."""
    count, cum = 0, 0
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(" ", ""))
        count += cum in boundaries
    return count


# 아래 세 가지 자리는 원문만으로 정해진다 — 줄바꿈 후보마다 다시 묻기 때문에 글마다 한 번만 찾는다

@lru_cache(maxsize=4096)
def _glued_boundaries(source_text):
    """붙여 두어야 할 두 어절 사이의 자리들."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            if left and right and _keep_together(left, right):
                boundaries.add(cum)
    return frozenset(boundaries)


@lru_cache(maxsize=4096)
def _single_word_boundaries(source_text):
    """한 글자 관형사 바로 뒤, 또는 한 글자 의존명사 바로 앞의 자리들."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            right_core = _KO_PARTICLE_TAIL.sub("", _EDGE_MARKS.sub("", right)) or right
            if right and ((_clings_forward(left) and _modifies_next(_EDGE_MARKS.sub("", left)))
                          or right_core in _BOUND_NOUNS):
                boundaries.add(cum)  # 한 글자 관형사 뒤, 또는 의존명사 앞('먹은 / 거')
    return frozenset(boundaries)


@lru_cache(maxsize=4096)
def _determiner_boundaries(source_text):
    """한 글자 관형사와 꾸미는 말 사이, 수와 단위 사이의 자리들."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            head = _EDGE_MARKS.sub("", right)
            if not head or not ("가" <= head[0] <= "힣" or head[0].isdigit()):
                continue
            core = _EDGE_MARKS.sub("", left)
            if is_determiner(left) or ((core[-1:].isdigit() or core in _NUMBER_WORDS) and head.startswith(_UNITS)):
                boundaries.add(cum)
    return frozenset(boundaries)


def count_glued_breaks(source_text, wrapped_text):
    """줄 경계 가운데 붙여 두어야 할 두 어절 사이에서 끊은 곳의 수."""
    return _breaks_at(_glued_boundaries(source_text or ""), wrapped_text)


def count_single_word_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사 바로 뒤, 또는 한 글자 의존명사 바로 앞에서 끊은 곳의 수."""
    return _breaks_at(_single_word_boundaries(source_text or ""), wrapped_text)


def count_attached_breaks(source_text, wrapped_text):
    """줄 경계 가운데 짧은 본용언과 거기 붙여 쓴 보조용언 사이에서 끊은 곳의 수."""
    return _breaks_at(attached_seam_offsets(source_text or ""), wrapped_text)


def tight_break_weight(source_text, wrapped_text, minimum=0.0):
    """줄 경계가 놓인 붙여 읽는 자리들의 세기 합 (minimum보다 약한 자리는 세지 않는다). 한 글자 관형사·단위처럼 따로 더
    크게 깎는 자리(_glued_boundaries)는 겹쳐 깎지 않는다."""
    tight = tight_boundaries(source_text or "")
    if not tight:
        return 0.0
    glued = _glued_boundaries(source_text or "")
    total, cum = 0.0, 0
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(" ", ""))
        weight = tight.get(cum, 0.0)
        if cum not in glued and weight >= minimum:
            total += weight
    return total


def worsens_phrasing(source_text, base_text, candidate_text):
    """candidate가 base보다 세게 묶인 말(phrase_rules.GUARD_MIN_WEIGHT 이상)을 더 가르거나, 끝난 문장 뒤에 다음 문장의
    첫말을 더 이어 붙이는지 — 크기를 키우거나 맞추려고 다시 나눈 줄이 읽기를 해치지 않게 한다. 약하게 묶인 자리는 크기를
    위해 갈라도 된다."""
    least = phrase_rules.GUARD_MIN_WEIGHT
    return (tight_break_weight(source_text, candidate_text, least) > tight_break_weight(source_text, base_text, least) + 1e-6
            or count_sentence_joins(candidate_text) > count_sentence_joins(base_text))


def count_determiner_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사와 꾸미는 말 사이, 또는 수와 단위 사이에서 끊은 곳의 수."""
    return _breaks_at(_determiner_boundaries(source_text or ""), wrapped_text)


def _paragraph_offsets(text):
    offset = 0
    for paragraph in text.split("\n"):
        yield offset, paragraph
        offset += len(paragraph.replace(" ", ""))


@lru_cache(maxsize=4096)
def _word_edges(source_text):
    """원문의 어절 경계와 글의 처음·끝 자리."""
    return word_break_offsets(source_text) | {0, len(source_text.replace(" ", "").replace("\n", ""))}


@lru_cache(maxsize=4096)
def _space_boundaries(source_text):
    """원문의 띄어쓰기·줄바꿈 자리들 — 공백을 뺀 누적 글자 수."""
    boundaries, count = set(), 0
    for ch in source_text:
        if ch in (" ", "\n"):
            boundaries.add(count)
        else:
            count += 1
    return frozenset(boundaries)


def _letters(text):
    return "".join(ch for ch in text if ch.isalnum())


def _lead_stands_alone(source_text, lines):
    """첫 줄이 그것만으로 한 줄에 서는 말인지 — 문장 부호로 끝난 낱말('아!'·'응,')이고, 낱말 안의 부호 뒤에서 끊긴 것('농~/담')도
    다음 말의 첫머리를 되풀이한 더듬는 말('그, / 그게')도 아닐 때."""
    first = lines[0].strip()
    if first[-1] not in PHRASE_END_MARKS or len(first.replace(" ", "")) not in _space_boundaries(source_text or ""):
        return False
    head = _letters(first)
    return not (head and _letters(lines[1]).startswith(head))


def _whole_word_lines(source_text, lines):
    """원문의 어절을 통째로 담은 줄 번호 — 줄 앞뒤가 모두 원문 어절 경계·끝과 맞는 줄."""
    boundaries = _word_edges(source_text or "")
    out, cum = set(), 0
    for idx, line in enumerate(lines):
        start, cum = cum, cum + len(line.replace(" ", ""))
        if start in boundaries and cum in boundaries:
            out.add(idx)
    return out


def _score_wrapped_candidate(req: FitRequest, wrapped_text, font_size, predicted_size=None):
    text_w, text_h = measure_text(wrapped_text, req.font_path, font_size, req.style)
    lines = [line for line in wrapped_text.split('\n') if line.strip()]
    if not lines:
        return float("-inf")

    target_width, target_height = req.target_width, req.target_height
    bubble_ratio = req.bubble_ratio
    line_widths = [measure_line(line, req.font_path, font_size, req.style) for line in lines]
    fit_overflow = fit_overflow_px(req, wrapped_text, font_size, text_w, text_h)
    fill_ratio = (text_w * text_h) / max(target_width * target_height, 1)
    vertical_fill = text_h / max(target_height, 1)
    horizontal_fill = max(line_widths) / max(target_width, 1)
    target_fill_floor = 0.52 if bubble_ratio <= 0.9 else 0.46
    target_fill = min(0.76, max(config.FONT_AREA_FILL_RATIO, target_fill_floor))
    # 원문 기준 크기가 주어지면 그 크기까지만 크기 보상에 반영한다.
    rewarded_size = min(font_size, predicted_size) if predicted_size else font_size
    score = rewarded_size * 4.0
    score -= fit_overflow * 2.5

    if fill_ratio < target_fill:
        score -= (target_fill - fill_ratio) * 26.0
    else:
        score -= (fill_ratio - target_fill) * 12.0

    if font_size < config.MIN_READABLE_TEXT_SIZE:
        score -= (config.MIN_READABLE_TEXT_SIZE - font_size) * 5.0

    # 세로 채움은 말풍선만 — 말풍선 밖 가로 글자는 줄을 늘려 원래 상자보다 높아지면 옆 칸과 겹친다
    if bubble_ratio <= 0.9:
        if req.in_bubble:
            score -= max(0.0, 0.72 - vertical_fill) * 16.0
        score -= max(0.0, 0.78 - horizontal_fill) * 10.0
        if len(lines) == 1 and visible_len(lines[0]) >= 12:
            score -= 10.0
    elif req.in_bubble:
        score -= max(0.0, 0.58 - vertical_fill) * 8.0

    # 글자 덩어리의 종횡비가 말풍선 기준 목표보다 작으면 감점한다.
    if req.in_bubble and text_w > 0 and text_h > 0:
        wanted_aspect = min(ASPECT_MIN * bubble_ratio, ASPECT_CAP)
        if text_h / text_w < wanted_aspect:
            score -= math.log(wanted_aspect / (text_h / text_w)) * ASPECT_PENALTY

    if len(lines) > 1:
        edge_avg = (line_widths[0] + line_widths[-1]) / 2
        middle_max = max(line_widths[1:-1], default=max(line_widths))
        if bubble_ratio >= TALL_BUBBLE_RATIO:
            score -= max(0.0, edge_avg - middle_max) / max(target_width, 1) * 12.0
        else:
            score -= np.std(line_widths) / max(target_width, 1) * 4.0

    whole_word_lines = _whole_word_lines(req.text, lines)
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if idx > 0 and stripped[0] in LINE_HEAD_FORBIDDEN:
            score -= FORBIDDEN_LINE_PENALTY
        if idx < len(lines) - 1 and stripped[-1] in LINE_TAIL_FORBIDDEN:
            score -= FORBIDDEN_LINE_PENALTY
        if idx in (0, len(lines) - 1) and visible_len(stripped) <= 2 and len(lines) >= 3:
            if idx or not _lead_stands_alone(req.text, lines):
                score -= 6.0
        elif 0 < idx < len(lines) - 1 and visible_len(stripped) <= 1 and idx in whole_word_lines:
            score -= MIDWORD_BREAK_PENALTY  # 가운데 한 글자 어절 줄('이')은 어절 중간 끊김과 같은 급

    if len(lines) >= 3:
        score -= SHORT_RUN_PENALTY * sum(1 for a, b in zip(lines, lines[1:])
                                         if visible_len(a) <= SHORT_RUN_CHARS and visible_len(b) <= SHORT_RUN_CHARS)

    # 2줄 레이아웃의 외톨이 끝줄(3+1 분할): 끝줄이 첫 줄의 절반에 한참
    # 못 미치면 균등 분할(2+2) 후보가 이기도록 패널티
    if len(lines) == 2:
        first_len, last_len = visible_len(lines[0]), visible_len(lines[1])
        if last_len <= 2 and last_len * 2 < first_len:
            score -= 6.0

    # 어절 중간 끊김·활용 꼬리 앞 끊김·붙일 어절 사이 끊김을 각각 감점한다.
    # 선택 뒤에도 어절 중간 끊김이 남으면 _whole_word_fallback에서 작은 크기의 대안을 찾는다.
    if req.text:
        score -= _midword_breaks(req, wrapped_text) * MIDWORD_BREAK_PENALTY
        score -= count_tail_breaks(req.text, wrapped_text, req.names == "halves") * TAIL_BREAK_PENALTY
        score -= count_glued_breaks(req.text, wrapped_text) * GLUED_BREAK_PENALTY
        score -= tight_break_weight(req.text, wrapped_text) * TIGHT_BREAK_PENALTY
        score -= count_attached_breaks(req.text, wrapped_text) * ATTACHED_BREAK_PENALTY
        # 한 글자 어절이 뒤 어절과 떨어진 줄바꿈('두 / 분은'·'이 / 사람')은 어절 중간 끊김과 같은 급으로 더 깎는다
        score -= count_single_word_breaks(req.text, wrapped_text) * (MIDWORD_BREAK_PENALTY - GLUED_BREAK_PENALTY)
        # 활용 꼬리 안(어미 앞)에서 끊은 줄바꿈은 한 번 더 깎는다: '수고/했어!'가
        # '수고했/어!'를 이기되, 꼬리를 지키느라 글씨가 2px 이상 작아지면 크기가 이긴다.
        score -= count_unnatural_breaks(req.text, wrapped_text) * 6.0
        if req.in_bubble:
            score -= count_phrase_joins(wrapped_text) * PHRASE_JOIN_PENALTY

    if req.char_ratio_target is not None:
        score -= _char_ratio_penalty(req, wrapped_text, font_size)

    return score


def _evaluate_fit_candidates(
    req: FitRequest,
    start_size,
    width_ratios,
    wrap_fns,
    minimum_size,
    preferred_minimum_size,
    predicted_size=None,
):
    best_fit_candidate = None
    best_relaxed_candidate = None
    overflows = {}  # 이 요청 안에서만 전략·폭 사이의 중복 측정을 피한다
    scores = {}  # (줄바꿈, 크기) → 점수 — 전략·폭이 달라도 같은 배치가 자주 나온다

    for ratio_index, width_ratio in enumerate(width_ratios):
        candidate_width = max(1.0, req.target_width * width_ratio)
        for wrap_fn in wrap_fns:
            if ratio_index and wrap_fn.__name__ == "shape_wrap":
                continue  # 모양 따라 줄바꿈은 폭 비율과 상관없다
            wrapped_text, found_size, fits = _find_best_font_size(
                req,
                start_size,
                candidate_width,
                wrap_fn,
                min_size=minimum_size,
                overflows=overflows,
            )
            if (wrapped_text, found_size) not in scores:
                scores[wrapped_text, found_size] = _score_wrapped_candidate(
                    req,
                    wrapped_text,
                    found_size,
                    predicted_size=predicted_size,
                )
            score = scores[wrapped_text, found_size]
            if found_size < preferred_minimum_size:
                score -= (preferred_minimum_size - found_size) * 12.0

            candidate = FitCandidate(score, wrapped_text, found_size, wrap_fn.__name__, width_ratio, fits)
            if fits:
                if best_fit_candidate is None or candidate.score > best_fit_candidate.score:
                    best_fit_candidate = candidate
            elif best_relaxed_candidate is None or candidate.score > best_relaxed_candidate.score:
                best_relaxed_candidate = candidate

    return best_fit_candidate, best_relaxed_candidate


def _width_ratios_for(bubble_ratio):
    width_ratios = [1.0, 0.9]
    if bubble_ratio <= 0.9:
        width_ratios.extend([0.82, 0.72])
    elif bubble_ratio >= TALL_BUBBLE_RATIO:
        width_ratios.extend([0.78, 0.66, 0.56])
    elif bubble_ratio >= 1.2:
        width_ratios.extend([0.84, 0.74])
    return list(dict.fromkeys(width_ratios))


# 말풍선에서 한 줄 평균 2자 이하로 5줄 이상 쪼개지면 크기를 한 단계(8%) 줄여 줄 수가 줄어드는 배치를 찾는다.
# 원문 크기의 정책 하한(0.8배) 아래로는 내려가지 않고, 어절 중간 끊김이 늘어나는 배치는 고르지 않는다
_NARROW_MAX_CHARS_PER_LINE = 2.0
_NARROW_MIN_LINES = 5
_NARROW_SIZE_STEPS = (0.92,)


def _chars_per_line(wrapped_text):
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    return sum(visible_len(line) for line in lines) / max(len(lines), 1), len(lines)


def _fewer_lines_in_narrow_bubble(req: FitRequest, candidate: FitCandidate, floor_size) -> FitCandidate:
    per_line, line_count = _chars_per_line(candidate.wrapped_text)
    if line_count < _NARROW_MIN_LINES or per_line > _NARROW_MAX_CHARS_PER_LINE:
        return candidate
    midword = _midword_breaks(req, candidate.wrapped_text)
    for step in _NARROW_SIZE_STEPS:
        size = int(round(candidate.font_size * step))
        if size < max(floor_size, config.MIN_FONT_SIZE) or size >= candidate.font_size:
            continue
        # 이 크기에서 들어가면서 줄이 줄어드는 배치 가운데 점수가 가장 높은 것 (점수 내림차순)
        for score, text in rank_wraps_for_size(req, size):
            if _chars_per_line(text)[1] >= line_count or _midword_breaks(req, text) > midword:
                continue
            text_w, text_h = measure_text(text, req.font_path, size, req.style)
            if fit_overflow_px(req, text, size, text_w, text_h) <= 0.0:
                return FitCandidate(score, text, size, "narrow_fewer_lines", candidate.width_ratio, True)
    return candidate


# 어절 중간을 끊어야만 들어가는 크기라면, 원문 크기의 이 배까지 줄여서라도 어절 경계만 쓰는 배치를 찾는다.
# 들어가는 후보 중 어절 경계만 쓰는 가장 큰 크기를 택한다.
WHOLE_WORD_MIN_SIZE_RATIO = 0.65
# 다만 말풍선 글은, 어절 경계만 쓰는 배치보다 이 배 이상 큰 크기에서 어절을 형태소 경계에서만 가른 배치가 들어가면 그것을
# 쓴다 (_seam_word_layout) — 좁은 말풍선의 글만 같은 쪽의 다른 대사보다 눈에 띄게 작아지는 것보다, 말의 마디에서 한 번 가르고
# 크기를 지키는 쪽이 낫다. 글자가 하나뿐인 줄이 생기거나 이름·지명을 가르는 배치는 쓰지 않는다
SEAM_WORD_GAIN = 1.15


def _whole_word_fallback(req: FitRequest, candidate: FitCandidate) -> FitCandidate:
    """어절 중간 끊김이 있는 배치 대신, 더 작은 크기에서 어절 경계만 쓰는 가장 큰 배치 (없으면 그대로). 말풍선 글은 그
    배치보다 SEAM_WORD_GAIN배 이상 큰, 형태소 경계에서만 가른 배치가 있으면 그것."""
    low = max(config.MIN_FONT_SIZE, math.ceil(req.initial_font_size * WHOLE_WORD_MIN_SIZE_RATIO))
    for size in range(int(candidate.font_size) - 1, low - 1, -1):
        for score, text in rank_wraps_for_size(req, size):
            if _midword_breaks(req, text):
                continue
            text_w, text_h = measure_text(text, req.font_path, size, req.style)
            if fit_overflow_px(req, text, size, text_w, text_h) <= 0.0:
                whole = FitCandidate(score, text, size, "whole_word", candidate.width_ratio, True)
                return (_seam_word_layout(req, candidate, whole) if req.in_bubble else None) or whole
    return candidate


def _seam_word_layout(req: FitRequest, candidate: FitCandidate, whole: FitCandidate) -> Optional[FitCandidate]:
    """어절 경계만 쓰는 배치(whole)보다 SEAM_WORD_GAIN배 이상 큰 크기에서, 어절을 형태소 경계에서만 가르고(wrap_text_seams)
    글자가 하나 이하인 줄이 없으며 이름·지명을 가르지 않는 가장 큰 배치 — 처음 배치(candidate)의 크기부터 내려가며 찾는다.
    없으면 None."""
    low = max(config.MIN_FONT_SIZE, math.ceil(SEAM_WORD_GAIN * whole.font_size))
    for size in range(int(candidate.font_size), low - 1, -1):
        text = seam_wrap_for_size(req, size)
        if text is not None:
            score = _score_wrapped_candidate(req, text, size, predicted_size=req.initial_font_size)
            return FitCandidate(score, text, size, "seam_word", candidate.width_ratio, True)
    return None


def seam_wrap_for_size(req: FitRequest, size) -> Optional[str]:
    """그 크기에서 어절을 형태소 경계에서만 가른 줄바꿈(wrap_text_seams) 가운데, 글자가 하나 이하인 줄이 없고 이름·지명을
    가르지 않으며 목표 영역에 들어가는 것 — 갈라야 하는 어절을 새 줄에서 시작한 배치를 먼저 본다. 없으면 None."""
    for fresh in (True, False):
        text = wrap_text_seams(req.text, req.font_path, size, req.style, max(1.0, req.target_width), fresh)
        if not text.strip() or not is_layout_equivalent(req.text, text):
            continue
        if any(sum(ch.isalnum() for ch in line) <= 1 for line in text.split("\n") if line.strip()):
            continue
        if count_name_breaks(req.text, text) or count_name_halvings(req.text, text) or not fits_target(req, text, size):
            continue
        return text
    return None


# 한 글자 관형사와 꾸미는 말('두 / 분은'·'한 / 명'), 수와 단위를 가르는 배치라면, 그 크기의 이 배까지 줄여서라도 가르지 않는
# 배치를 찾는다 — 크기를 먼저 고르고 줄바꿈을 나중에 고르면 한 단계 작은 크기의 깔끔한 배치를 놓친다
UNGLUED_MIN_SIZE_RATIO = 0.88


def _unglued_fallback(req: FitRequest, candidate: FitCandidate) -> FitCandidate:
    """관형사·단위를 가르는 배치 대신, 조금 작은 크기에서 가르지 않는 가장 큰 배치 (없으면 그대로)."""
    low = max(config.MIN_FONT_SIZE, math.ceil(candidate.font_size * UNGLUED_MIN_SIZE_RATIO))
    midword = _midword_breaks(req, candidate.wrapped_text)
    for size in range(int(candidate.font_size) - 1, low - 1, -1):
        for score, text in rank_wraps_for_size(req, size):
            if count_determiner_breaks(req.text, text) or _midword_breaks(req, text) > midword:
                continue
            text_w, text_h = measure_text(text, req.font_path, size, req.style)
            if fit_overflow_px(req, text, size, text_w, text_h) <= 0.0:
                return FitCandidate(score, text, size, "unglued", candidate.width_ratio, True)
    return candidate


# 가운데 줄에 한 글자만 남는 배치라면, 그 크기의 이 배까지 줄여서라도
# 그런 줄이 없는 배치를 찾는다 — 점수는 이런 줄을 어절 중간 끊김만큼 깎지만, 줄바꿈 방식마다 가장 크게 들어가는 크기만
# 견주므로 더 작은 크기도 추가 검사한다. 첫 줄·끝줄은 이 보정의 대상이 아니다.
LONE_LINE_MIN_SIZE_RATIO = 0.88


def _lone_line_fallback(req: FitRequest, candidate: FitCandidate, floor_size) -> FitCandidate:
    """가운데 한 글자 줄이 있는 배치 대신, 조금 작은 크기에서 그런 줄이 없는 가장 큰 배치 (없으면 그대로)."""
    low = max(int(floor_size), config.MIN_FONT_SIZE, math.ceil(candidate.font_size * LONE_LINE_MIN_SIZE_RATIO))
    base = (_midword_breaks(req, candidate.wrapped_text), count_glued_breaks(req.text, candidate.wrapped_text),
            count_determiner_breaks(req.text, candidate.wrapped_text))
    for size in range(int(candidate.font_size), low - 1, -1):
        for score, text in rank_wraps_for_size(req, size):
            if count_lone_middle_lines(text):
                continue
            counts = (_midword_breaks(req, text), count_glued_breaks(req.text, text),
                      count_determiner_breaks(req.text, text))
            if any(new > old for new, old in zip(counts, base)):
                continue
            text_w, text_h = measure_text(text, req.font_path, size, req.style)
            if fit_overflow_px(req, text, size, text_w, text_h) <= 0.0:
                return FitCandidate(score, text, size, "no_lone_line", candidate.width_ratio, True)
    return candidate


# 줄마다 글 수를 고르게 — 같은 크기·같은 줄 수에서 줄 폭을 지금 덩어리 폭부터 그 _EVEN_MIN_WIDTH_RATIO배까지 이분 탐색
# (_EVEN_STEPS번)으로 좁혀, 줄 수가 늘지 않는 가장 좁은 폭에서 띄어쓰기로 다시 나눈 배치를 후보로 더한다. 점수가 더 높을
# 때만 쓴다 — 앞줄부터 꽉 채우느라 가운데에 짧은 줄이 홀로 남는 배치를 고친다
_EVEN_STEPS = 8
_EVEN_MIN_WIDTH_RATIO = 0.4
# 가장 짧은 줄이 가장 긴 줄 폭의 이 배 이상이면 이미 고른 배치로 보고 다시 나누지 않는다
_EVEN_SKIP_RATIO = 0.75


def _even_lines(req: FitRequest, wrapped_text, font_size):
    """wrapped_text와 같은 크기·같은 줄 수로 줄 폭을 고르게 다시 나눈 배치 (이미 고르거나, 같거나, 만들 수 없으면 None)."""
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    if len(lines) < 2 or not req.text:
        return None
    size = max(1, int(font_size))
    widths = [measure_line(line, req.font_path, size, req.style) for line in lines]
    hi = max(widths)
    if min(widths) >= _EVEN_SKIP_RATIO * hi:
        return None
    lo = hi * _EVEN_MIN_WIDTH_RATIO
    best = None
    for _ in range(_EVEN_STEPS):
        mid = (lo + hi) / 2
        keep = wrap_keep_phrases if carries_phrases(req.text) else wrap_keep_determiners
        text = keep(req.text, req.font_path, size, req.style, mid)
        if len([line for line in text.split("\n") if line.strip()]) <= len(lines):
            best, hi = text, mid
        else:
            lo = mid
    if (best is None or best == wrapped_text or len([line for line in best.split("\n") if line.strip()]) != len(lines)
            or not is_layout_equivalent(req.text, best)):
        return None
    return best


def _even_fallback(req: FitRequest, candidate: FitCandidate) -> FitCandidate:
    """같은 크기에서 줄마다 글 수가 더 고른 배치가 들어가고 점수도 높으면 그 배치 (아니면 그대로)."""
    text = _even_lines(req, candidate.wrapped_text, candidate.font_size)
    if text is None or not fits_target(req, text, candidate.font_size):
        return candidate
    size = candidate.font_size
    score = _score_wrapped_candidate(req, text, size, predicted_size=req.initial_font_size)
    if score <= _score_wrapped_candidate(req, candidate.wrapped_text, size, predicted_size=req.initial_font_size):
        return candidate
    return FitCandidate(score, text, size, "even_lines", candidate.width_ratio, True)


def find_best_fit_font(req: FitRequest):
    candidate = _best_fit_candidate(req)
    if candidate is None:
        return req.text, max(config.MIN_FONT_SIZE, min(req.initial_font_size, config.MAX_FONT_SIZE))
    # 말풍선 밖 글은 상자를 넘겨 쓸 수 있어, 이름을 통째로 둔 배치가 옆 그림을 덮어도 걸러 낼 검수가 없다 — 말풍선만 다시 맞춘다
    if req.text and req.in_bubble and req.names is None:
        candidate = _kept_name_fallback(req, candidate)
    logger.debug(
        f"[font-fit] text='{req.text[:20]}...' target=({req.target_width:.0f}x{req.target_height:.0f}) "
        f"best={candidate.font_size}, wrap={candidate.wrap_name}, width_ratio={candidate.width_ratio:.2f}, "
        f"score={candidate.score:.2f}, fits={candidate.fits}"
    )
    return candidate.wrapped_text, candidate.font_size


def _midword_breaks(req: FitRequest, wrapped_text) -> int:
    """wrapped_text가 낱말 중간에서 끊은 곳의 수 — 이름을 반으로 가를 수 있게 맞추는 중이면(names "halves") 그 자리는
    세지 않는다."""
    return count_midword_breaks(req.text, wrapped_text, req.names == "halves")


# 이름·지명을 통째로 둔 배치는 반으로 가른 배치 크기의 이 배 이상일 때만 쓴다 — 이름을 지키느라 글씨가 한참 작아지는
# 것보다는 이름을 반으로 가르는 쪽이 낫다. 가른 배치가 원문 기준 크기보다 크면 원문 기준 크기와 견준다 (가르면 원문보다
# 더 키울 수 있다는 것만으로는 가르지 않는다)
NAME_KEEP_SIZE_RATIO = 0.88


def keeps_name_whole(whole_size, halved_size, source_size=0) -> bool:
    """이름을 통째로 둔 배치(whole_size)가 반으로 가른 배치(halved_size) 대신 쓸 만큼 큰지 — source_size는 원문 기준
    크기 (모르면 0)."""
    bar = min(halved_size, source_size) if source_size else halved_size
    return whole_size >= NAME_KEEP_SIZE_RATIO * bar


def _kept_name_fallback(req: FitRequest, candidate: FitCandidate) -> FitCandidate:
    """이름·지명을 지켜 다시 찾은 배치 (다시 볼 것이 없거나 쓸 만한 것이 없으면 그대로).

    처음 배치가 이름을 끊었거나 글에 반으로 가를 수 있는 이름이 있을 때 본다. 이름을 통째로 둔 배치와, 반으로 가를 수 있는
    이름을 가른 배치를 맞춘다 — 들어가고 원문 크기의 WHOLE_WORD_MIN_SIZE_RATIO배(어절 경계만 쓰는 배치를 찾을 때의 하한)
    이상인 것만. 처음 배치가 이름을 반으로만 갈랐고 다시 맞춘 것보다 크면 처음 배치를 가른 배치로 삼는다 (다시 맞춘 배치는
    다른 낱말을 끊지 않으려고 글씨를 더 줄인 것이다). 통째로 둔 배치가 쓸 만큼 크면(keeps_name_whole) 그것을, 아니면 가른
    배치를 쓴다."""
    cut = count_name_breaks(req.text, candidate.wrapped_text)
    split = count_name_halvings(req.text, candidate.wrapped_text)
    halvable = has_halvable_names(req.text)
    if not cut and not split and not halvable:
        return candidate
    low = max(config.MIN_FONT_SIZE, math.ceil(req.initial_font_size * WHOLE_WORD_MIN_SIZE_RATIO))

    def refit(names):
        found = _best_fit_candidate(replace(req, names=names))
        return found if found is not None and found.fits and found.font_size >= low else None

    whole = refit("whole") if cut or split else candidate
    halved = refit("halves") if halvable else None
    if halved is not None and not count_name_halvings(req.text, halved.wrapped_text):
        halved = None  # 가르지 않고도 들어갔다 — 통째로 둔 배치와 같은 것
    if split and not cut and (halved is None or candidate.font_size > halved.font_size):
        halved = candidate
    if whole is not None and (
            halved is None or keeps_name_whole(whole.font_size, halved.font_size, req.initial_font_size)):
        return whole
    return halved or candidate


def _best_fit_candidate(req: FitRequest) -> Optional[FitCandidate]:
    """크기 탐색과 그 뒤의 보정들을 거친 배치 하나 (후보가 하나도 없으면 None)."""
    max_allowed_size = _get_model_font_upper_bound(req.initial_font_size)
    start_size = min(_get_font_search_start(req.initial_font_size), max_allowed_size)
    preferred_minimum_size = max(
        config.MIN_FONT_SIZE,
        min(config.MAX_FONT_SIZE, math.ceil(req.initial_font_size * config.MODEL_FONT_SIZE_FLOOR_RATIO)),
    )
    width_ratios = _width_ratios_for(req.bubble_ratio)
    wrap_fns = _wrap_candidates(req)

    best_candidate, relaxed_candidate = _evaluate_fit_candidates(
        req,
        start_size,
        width_ratios,
        wrap_fns,
        preferred_minimum_size,
        preferred_minimum_size,
        predicted_size=req.initial_font_size,
    )

    if best_candidate is None:
        best_candidate, fallback_candidate = _evaluate_fit_candidates(
            req,
            start_size,
            width_ratios,
            wrap_fns,
            config.MIN_FONT_SIZE,
            preferred_minimum_size,
            predicted_size=req.initial_font_size,
        )
        if best_candidate is None:
            best_candidate = fallback_candidate or relaxed_candidate

    if best_candidate is None:
        return None

    if best_candidate.fits and req.text and _midword_breaks(req, best_candidate.wrapped_text):
        best_candidate = _whole_word_fallback(req, best_candidate)
    if best_candidate.fits and req.text and count_determiner_breaks(req.text, best_candidate.wrapped_text):
        best_candidate = _unglued_fallback(req, best_candidate)
    if req.in_bubble and best_candidate.fits:
        best_candidate = _fewer_lines_in_narrow_bubble(req, best_candidate, preferred_minimum_size)
    if req.in_bubble and best_candidate.fits and count_lone_middle_lines(best_candidate.wrapped_text):
        best_candidate = _lone_line_fallback(req, best_candidate, preferred_minimum_size)
    if best_candidate.fits:
        best_candidate = _even_fallback(req, best_candidate)
    return best_candidate


def find_best_fit_font_vertical(req: FitRequest, max_columns=None):
    """세로 배치의 (텍스트, 글자 크기, 들어가는지)를 돌려준다.

    기본은 한 단이며 max_columns를 주면 그 단 수까지 허용한다.
    fits=False는 탐색한 크기 중 목표 영역에 들어가는 배치가 없다는 뜻이다.
    """
    max_columns = 1 if max_columns is None else max(1, int(max_columns))

    max_allowed_size = _get_model_font_upper_bound(req.initial_font_size)
    min_allowed_size = max(
        config.MIN_FONT_SIZE,
        min(max_allowed_size, math.ceil(req.initial_font_size * config.MODEL_FONT_SIZE_FLOOR_RATIO)),
    )

    best_score = None
    best_size = None

    # 가로 피팅과 동일: 시작점 = 원문 측정 크기 (가독성 하한 보장, 상한 캡)
    vertical_start_size = max(
        config.MIN_FONT_SIZE,
        min(max_allowed_size, max(int(round(req.initial_font_size)), config.MIN_READABLE_TEXT_SIZE + 2)),
    )

    reference_size = max(1, int(round(req.initial_font_size)))
    for current_size in range(vertical_start_size, config.MIN_FONT_SIZE - 1, -1):
        # 채움·단 수·글자 비율은 감점만 한다. 더 작은 크기는 이 상한을 넘지 못하고 동점도 앞선 크기가 이긴다.
        score = min(current_size, reference_size) * 4.0
        floor_penalty = max(0, min_allowed_size - current_size) * 12.0
        if best_score is not None and score - floor_penalty <= best_score:
            break
        text_w, text_h, n_columns = measure_vertical_block(
            req.text, req.font_path, current_size, req.style,
            max_column_height=req.target_height,
            max_columns=max_columns,
        )
        if n_columns == 0:
            continue
        if text_h > req.target_height or text_w > req.target_width:
            continue

        fill_ratio = (text_w * text_h) / max(req.target_width * req.target_height, 1.0)
        if fill_ratio < config.FONT_AREA_FILL_RATIO:
            score -= (config.FONT_AREA_FILL_RATIO - fill_ratio) * 18.0
        score -= floor_penalty
        # 같은 값이면 단 수가 적은 쪽(읽기 쉬운 쪽)을 선호
        score -= (n_columns - 1) * 2.0

        if req.char_ratio_target is not None:
            score -= _char_ratio_penalty(req, req.text, current_size)

        if best_score is None or score > best_score:
            best_score, best_size = score, current_size

    if best_size is not None:
        return req.text, best_size, True

    return req.text, max(config.MIN_FONT_SIZE, min(req.initial_font_size, max_allowed_size)), False


# ── 검수/통일 단계가 쓰는 고정 크기 보조 함수 ──────────────────────────────

def policy_floor_size(initial_font_size) -> int:
    """정책상 글자 크기 하한: 원문 크기 x MODEL_FONT_SIZE_FLOOR_RATIO.

    식자 검수(typeset_qa)의 크기 축소와 페이지 통일(page_consistency)은 이 값
    아래로는 내려가지 않는다 — 경고를 없애려고 정책보다 작게 쓰지 않는다.
    """
    floor_ratio = float(config.MODEL_FONT_SIZE_FLOOR_RATIO)
    floor_size = math.ceil(max(1.0, float(initial_font_size)) * floor_ratio)
    return max(config.MIN_FONT_SIZE, min(config.MAX_FONT_SIZE, floor_size))


def rank_wraps_for_size(req: FitRequest, font_size):
    """고정 글자 크기에서 가능한 줄바꿈 결과를 점수 내림차순 (점수, 텍스트)로 돌려준다.

    크기 탐색은 하지 않고, 기존 줄바꿈 전략 x 폭 비율 조합만 돈다 (중복 제거).
    원문의 글자·어절 경계를 보존하지 않는 결과(공백 삭제 등)는 버린다.
    동점은 텍스트 사전순으로 고정해 결정적이다.
    """
    fixed_size = max(1, int(font_size))
    scored = {}
    seen = set()
    wrap_fns = _wrap_candidates(req)
    for ratio_index, width_ratio in enumerate(_width_ratios_for(req.bubble_ratio)):
        candidate_width = max(1.0, req.target_width * width_ratio)
        for wrap_fn in wrap_fns:
            if ratio_index and wrap_fn.__name__ == "shape_wrap":
                continue  # 모양 따라 줄바꿈은 폭 비율과 상관없다
            wrapped = wrap_fn(req.text, req.font_path, fixed_size, req.style, candidate_width)
            if wrapped in seen:
                continue  # 다른 전략·폭이 같은 줄바꿈을 냈다 — 같은 크기에서는 판정도 점수도 같다
            seen.add(wrapped)
            if not wrapped.strip() or not is_layout_equivalent(req.text, wrapped):
                continue
            scored[wrapped] = _score_wrapped_candidate(req, wrapped, fixed_size, predicted_size=req.initial_font_size)
    return sorted(((score, text) for text, score in scored.items()), key=lambda item: (-item[0], item[1]))


def select_wrap_for_size(req: FitRequest, font_size) -> str:
    """고정 글자 크기에서 점수가 가장 높은 줄바꿈 텍스트 하나를 고른다 — 그 배치를 줄마다 글 수가 고르게 다시 나눈
    배치(_even_lines)의 점수가 더 높으면 그것."""
    ranked = rank_wraps_for_size(req, font_size)
    if not ranked:
        return req.text
    score, text = ranked[0]
    even = _even_lines(req, text, font_size)
    if even is not None and _score_wrapped_candidate(req, even, max(1, int(font_size)),
                                                     predicted_size=req.initial_font_size) > score:
        return even
    return text


def score_wrap_for_size(req: FitRequest, wrapped_text: str, font_size) -> float:
    """주어진 줄바꿈 텍스트를 고정 크기에서 피팅 스코어러로 채점한다 (후보 비교용)."""
    return _score_wrapped_candidate(req, wrapped_text, max(1, int(font_size)), predicted_size=req.initial_font_size)
