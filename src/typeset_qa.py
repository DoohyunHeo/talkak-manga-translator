"""식자 결과 검수(QA)와 범위가 정해진 자동 보정.

합성 직전의 실제 글자 레이어(외곽선 포함, 회전·세로쓰기 반영)의 알파 채널을 재서
다음 세 가지 '확정 위반'을 픽셀 단위로 센다. 레이어의 투명 여백(padding)은
잉크로 세지 않는다.

- clipped   : 이미지 밖으로 잘리는 잉크
- outside   : 말풍선의 사각 안전 영역 밖이거나, 말풍선 안쪽 흰 영역의 테두리까지 거리 지도에서 테두리에
              글자 크기의 interior_margin_ratio배보다 가까운(흰 영역 밖 포함) 잉크 (말풍선 텍스트만)
- collision : 먼저 확정된 다른 글자 잉크와 실제로 겹치는 잉크

줄 끝 부호를 줄 폭 밖으로 내밀어 그린 가로쓰기는 clipped·outside를 내밀지 않고 그린 모양으로 센다 — 맞출 때 잰 줄 폭과
같은 모양이라, 부호를 내민 것만으로 위반이 생기지 않는다 (collision은 실제로 그린 잉크로 센다).

보정은 합성 전에 후보 계획(TextRenderPlan) 단위로만 시도하므로, 기각된 후보가
이미지에 흔적(ghost)을 남기지 않는다. 시도 순서와 상한:

1. 배치 이동   — 재렌더 없이 오프셋만 바꿔 평가 (붙은 쪽 정렬은 안쪽 이동만 허용)
2. 줄바꿈 대안 — 같은 크기에서 서로 다른 줄바꿈 최대 MAX_WRAP_ALTERNATIVES개
3. 크기 축소   — 정책 하한(원문 크기 x 허용 오차) 위에서 최대 MAX_SIZE_STEPS단계

후보는 세 위반 항목 중 어느 것도 늘지 않으면서 합이 '엄격히 줄어들 때만' 채택한다
(겹침을 줄이려고 잘림을 새로 만드는 맞바꿈 금지). 확정 위반이 없어진 뒤에만
같은 크기의 '보기 좋게' 단계가 따라온다: 외톨이 끝줄 제거(줄바꿈 대안),
사각 목표 영역 안 잉크 여백 균형(시각적 중앙 정렬, 이동만). 둘 다 확정 위반을
새로 만들면 채택하지 않는다.

말풍선의 실제 모양은 안쪽 흰 영역을 잴 수 있을 때만 본다 (가시·곡선 테두리와 말풍선 안으로 들어온 그림 포함) —
흰 영역을 못 잰 말풍선(검은·톤 말풍선)은 사각 경계만 본다.
해결되지 않은 위반은 구조화된 리포트와 로그로 남긴다.
"""
import logging
import math
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.fit_boundaries import PLACING, worsens_breaks
from src.text_layout import TextRenderPlan
from src.text_renderer import (
    compose_rotated_text_layer,
    compose_text_layer,
    compose_vertical_text_layer,
    line_end_hang,
)
from src.text_wrapping import (
    adds_abbreviation_break,
    count_midword_breaks,
    count_single_char_lines,
    is_layout_equivalent,
)

logger = logging.getLogger(__name__)

# 리샘플(LANCZOS/BICUBIC) 번짐으로 생기는 옅은 알파는 잉크로 세지 않는다.
INK_ALPHA_THRESHOLD = 24
# repair의 후보 렌더 상한: 기준 1 + MAX_WRAP_ALTERNATIVES + MAX_SIZE_STEPS + MAX_SOFT_ALTERNATIVES.
# base_rendered를 재사용하면 기준 계획을 다시 렌더하지 않지만 진단의 renders는 1부터 센다.
MAX_WRAP_ALTERNATIVES = 6
MAX_SIZE_STEPS = 4
# 마지막 대안(줄 폭을 좁혀 다시 나누기)의 상한, 그 대안을 볼 만한 남은 위반(글자 크기의 이 배 px — 테두리에 살짝 닿는
# 정도로는 낱말을 쪼개지 않는다), 대안이 남겨도 되는 위반의 몫
MAX_SQUEEZE_ALTERNATIVES = 18
SQUEEZE_MIN_PX_PER_SIZE = 1.5
SQUEEZE_KEEP_SHARE = 0.25
# 확정 위반이 없을 때 시도하는 '보기 좋게' 단계 상한
MAX_SOFT_ALTERNATIVES = 3
# 시각적 중앙 정렬 이동 상한 (글자 크기 대비) — 그 이상 치우쳐 보이면 배치 문제이므로 손대지 않음
OPTICAL_CENTER_MAX_RATIO = 0.25
# 시각적 중앙 정렬 최소 이동 (글자 크기 대비) — 이보다 작은 치우침은 건드리지 않음
OPTICAL_CENTER_DEADBAND_RATIO = 0.06
# 배치 이동 후보를 만들 때 고려하는 충돌 상대 수 (렌더 없음, 평가만)
MAX_COLLIDERS_FOR_SHIFT = 2

Rect = Tuple[int, int, int, int]
PlanFactory = Callable[[TextRenderPlan], Iterable[TextRenderPlan]]


@dataclass(frozen=True)
class RenderedText:
    """계획 하나를 실제로 렌더한 결과 — 합성용 레이어와 잉크 마스크를 함께 든다."""
    plan: TextRenderPlan
    layer: Optional[Image.Image] = field(compare=False, repr=False)
    paste_x: int = 0
    paste_y: int = 0
    bbox: Rect = (0, 0, 0, 0)
    ink_mask: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    ink_offset: Tuple[int, int] = (0, 0)  # 레이어 좌표계 안에서 잉크 마스크의 원점
    # 줄 끝 부호를 줄 폭 밖으로 내밀지 않고 그린 잉크 마스크와 그 원점 (내민 줄이 없으면 None) — 이미지 밖·안전 영역
    # 검사는 맞출 때 잰 폭 그대로인 이 모양으로 본다
    fit_mask: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    fit_offset: Tuple[int, int] = (0, 0)

    @property
    def ink_bbox(self) -> Optional[Rect]:
        """실제 잉크(알파 임계 이상)의 페이지 좌표 사각형. 잉크가 없으면 None."""
        if self.ink_mask is None:
            return None
        ox, oy = self.ink_offset
        h, w = self.ink_mask.shape
        x = self.paste_x + ox
        y = self.paste_y + oy
        return (x, y, x + w, y + h)

    def shifted(self, dx: int, dy: int) -> "RenderedText":
        """정수 픽셀만큼 옮긴 사본 (재렌더 없음 — 정수 이동이라 결과 픽셀이 같다)."""
        dx, dy = int(dx), int(dy)
        if dx == 0 and dy == 0:
            return self
        x1, y1, x2, y2 = self.bbox
        return replace(
            self,
            plan=replace(self.plan, center_x=self.plan.center_x + dx, center_y=self.plan.center_y + dy),
            paste_x=self.paste_x + dx,
            paste_y=self.paste_y + dy,
            bbox=(x1 + dx, y1 + dy, x2 + dx, y2 + dy),
        )


def _ink_mask(layer: Image.Image):
    alpha = np.asarray(layer.getchannel("A"))
    ink = alpha >= INK_ALPHA_THRESHOLD
    if not ink.any():
        return None, (0, 0)
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return np.ascontiguousarray(ink[y0:y1, x0:x1]), (x0, y0)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
ink_mask = _ink_mask


def _opening_layer(plan):
    """첫 줄 자리만 비운 본문과 별도로 그린 첫 줄을 쪽 좌표로 합친다."""
    first, _, rest = plan.text.partition("\n")
    size, floor = plan.opening
    style = replace(plan.style, min_stroke_px=floor)
    step = plan.font_size * plan.style.line_spacing
    bottom = plan.center_y - rest.count("\n") * step / 2 - (size - plan.font_size) / 4
    head, hx, hy, hb = compose_text_layer(first, plan.center_x, bottom, plan.font_path, size, style, anchor="mb")
    body, bx, by, bb = compose_text_layer("\n" + rest, plan.center_x, plan.center_y,
                                          plan.font_path, plan.font_size, plan.style)
    # 머리 글자 레이어만 움직여 본문 레이어 안쪽과 원축의 화소는 그대로 둔다.
    right, up = plan.lead_offset
    hx, hy = hx + right, hy - up
    x, y = min(hx, bx), min(hy, by)
    layer = Image.new("RGBA", (max(hx + head.width, bx + body.width) - x,
                               max(hy + head.height, by + body.height) - y))
    layer.paste(body, (bx - x, by - y))
    layer.alpha_composite(head, (hx - x, hy - y))
    hb = (hb[0] + right, hb[1] - up, hb[2] + right, hb[3] - up)
    return layer, x, y, (min(hb[0], bb[0]), min(hb[1], bb[1]), max(hb[2], bb[2]), max(hb[3], bb[3]))


def _horizontal_fit_layer(plan):
    return compose_text_layer(
        plan.text, plan.center_x, plan.center_y,
        plan.font_path, plan.font_size, plan.style, plan.align, plan.anchor, hung=False,
        lead_offset=plan.lead_offset,
    )[0]


def with_horizontal_fit_mask(rendered: RenderedText) -> RenderedText:
    """실제 레이어를 그대로 두고, 가로 줄 끝을 내밀지 않은 검수 마스크만 보탠다."""
    plan = rendered.plan
    if (plan.opening or plan.vertical or plan.angle
            or not line_end_hang(plan.text, plan.font_path, plan.font_size, plan.style)):
        return rendered
    fit, offset = _ink_mask(_horizontal_fit_layer(plan))
    return replace(rendered, fit_mask=fit, fit_offset=offset)


def render_plan(plan: TextRenderPlan, *, include_fit: bool = True) -> RenderedText:
    """계획을 합성 없이 렌더한다 (page_drawer의 그리기 분기와 같은 규약)."""
    fit_layer = None  # 가로쓰기에서 줄 끝 부호를 줄 폭 밖으로 내민 줄이 있으면, 내밀지 않고 그린 레이어
    if plan.opening:
        layer, paste_x, paste_y, bbox = _opening_layer(plan)
    elif plan.vertical:
        layer, paste_x, paste_y, bbox = compose_vertical_text_layer(
            plan.text, plan.center_x, plan.center_y, plan.font_path, plan.font_size, plan.style,
            angle=plan.angle,
        )
    elif plan.angle:
        layer, paste_x, paste_y, bbox = compose_rotated_text_layer(
            plan.text, plan.center_x, plan.center_y, plan.angle,
            plan.font_path, plan.font_size, plan.style, plan.align,
        )
        if include_fit and line_end_hang(plan.text, plan.font_path, plan.font_size, plan.style):
            fit_layer = compose_rotated_text_layer(
                plan.text, plan.center_x, plan.center_y, plan.angle,
                plan.font_path, plan.font_size, plan.style, plan.align, hung=False,
            )[0]
    else:
        layer, paste_x, paste_y, bbox = compose_text_layer(
            plan.text, plan.center_x, plan.center_y,
            plan.font_path, plan.font_size, plan.style, plan.align, plan.anchor, lead_offset=plan.lead_offset,
        )
        if include_fit and line_end_hang(plan.text, plan.font_path, plan.font_size, plan.style):
            fit_layer = _horizontal_fit_layer(plan)
    mask, offset = (None, (0, 0))
    if layer is not None:
        mask, offset = _ink_mask(layer)
    fit_mask, fit_offset = _ink_mask(fit_layer) if fit_layer is not None else (None, (0, 0))
    return RenderedText(plan=plan, layer=layer, paste_x=paste_x, paste_y=paste_y, bbox=bbox,
                        ink_mask=mask, ink_offset=offset, fit_mask=fit_mask, fit_offset=fit_offset)


def moved(rendered: RenderedText, offset) -> RenderedText:
    """렌더 결과를 (가로, 세로) 화소만큼 옮긴 결과 — 옮길 것이 없으면 그대로 돌려준다."""
    if not offset or not any(offset):
        return rendered
    dx, dy = int(round(offset[0])), int(round(offset[1]))
    x1, y1, x2, y2 = rendered.bbox
    plan = replace(rendered.plan, center_x=rendered.plan.center_x + dx, center_y=rendered.plan.center_y + dy)
    return replace(rendered, plan=plan, paste_x=rendered.paste_x + dx, paste_y=rendered.paste_y + dy,
                   bbox=(x1 + dx, y1 + dy, x2 + dx, y2 + dy))


def turned(pieces, angle) -> list:
    """똑바로 놓은 렌더 결과들을 한 덩어리로 보고, 그 가운데를 축으로 angle도 돌려 그린 결과 — angle이 없으면 그대로."""
    if not angle:
        return list(pieces)
    x1, y1, x2, y2 = zip(*(piece.bbox for piece in pieces))
    middle_x, middle_y = (min(x1) + max(x2)) / 2, (min(y1) + max(y2)) / 2
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    made = []
    for piece in pieces:
        x, y = (piece.bbox[0] + piece.bbox[2]) / 2 - middle_x, (piece.bbox[1] + piece.bbox[3]) / 2 - middle_y
        made.append(render_plan(replace(piece.plan, angle=float(angle), anchor="mm",
                                        center_x=middle_x + x * cos + y * sin, center_y=middle_y - x * sin + y * cos)))
    return made


# 다른 글을 피해 밀려난 글을 처음 자리 쪽으로 되돌릴 때 먼저 그린 글의 글자와 두는 틈 (그릴 글자 크기의 배, 최소 px)
_HOME_GAP_RATIO = 0.2
_HOME_GAP_MIN_PX = 3
_HOME_MAX_LEFT = 0.5  # 밀려난 거리가 이 배 이하로 줄 때만 옮긴다 — 조금 나은 자리를 찾아 옆 칸으로 건너가지 않게


def nearer_home(rendered: RenderedText, rects, drawn, img_size) -> RenderedText:
    """다른 글을 피해 밀려난 글을, 글자끼리 닿지 않는 자리 가운데 처음 놓으려던 자리에서 가장 가까운 곳으로 옮긴 결과.

    배치는 글의 바깥 사각형끼리 겹치면 한쪽 끝까지 통째로 밀어내므로, 기울거나 짧은 줄이 섞인 글은 글자가 닿지 않아도
    원래 자리를 벗어난다. rects는 글자 모양을 보지 않고 피할 사각형(말풍선 글), drawn은 먼저 그린 말풍선 밖 글이다.
    밀려난 거리가 절반 이하로 줄지 않으면 그대로 돌려준다.
    """
    home, ink = rendered.plan.initial_bbox, rendered.ink_bbox
    if home is None or ink is None:
        return rendered
    x1, y1, x2, y2 = rendered.bbox
    back_x, back_y = round((home[0] + home[2] - x1 - x2) / 2), round((home[1] + home[3] - y1 - y2) / 2)
    gap = max(_HOME_GAP_MIN_PX, round(_HOME_GAP_RATIO * rendered.plan.font_size))
    reach = math.hypot(back_x, back_y)
    if reach <= gap:
        return rendered
    # 처음 자리에서 옮길 만한 거리 안의 모든 자리를 한 번에 본다 — taken은 그 범위와 둘레(gap)에서 이미 글자가 놓인 곳
    span = int(_HOME_MAX_LEFT * reach)
    height, width = rendered.ink_mask.shape
    left, top = ink[0] + back_x - span - gap, ink[1] + back_y - span - gap
    taken = np.zeros((height + 2 * (span + gap), width + 2 * (span + gap)), np.uint8)

    def window(box):
        a, b, c, d = (int(round(v)) for v in box)
        return max(0, a - left), max(0, b - top), min(taken.shape[1], c - left), min(taken.shape[0], d - top)

    for other in drawn:
        if other.ink_bbox is None:
            continue
        a, b, c, d = window(other.ink_bbox)
        if a < c and b < d:
            ox, oy = other.ink_bbox[0] - left, other.ink_bbox[1] - top
            taken[b:d, a:c] |= other.ink_mask[b - oy:d - oy, a - ox:c - ox].astype(np.uint8)
    taken = cv2.dilate(taken, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)))
    for rect in rects:
        a, b, c, d = window(rect)
        if a < c and b < d:
            taken[b:d, a:c] = 1
    taken = taken[gap:-gap, gap:-gap]
    touched = cv2.matchTemplate(taken.astype(np.float32), rendered.ink_mask.astype(np.float32), cv2.TM_CCORR)
    steps_y, steps_x = np.mgrid[-span:span + 1, -span:span + 1]
    far = np.hypot(steps_x, steps_y)
    page_w, page_h = img_size
    at_x, at_y = ink[0] + back_x + steps_x, ink[1] + back_y + steps_y
    free = (touched < 0.5) & (at_x >= 0) & (at_x + width <= page_w) & (at_y >= 0) & (at_y + height <= page_h)
    far[~free] = np.inf
    best = np.unravel_index(int(np.argmin(far)), far.shape)
    if far[best] > _HOME_MAX_LEFT * reach:
        return rendered
    return rendered.shifted(back_x + int(steps_x[best]), back_y + int(steps_y[best]))


def composite(img_pil: Image.Image, rendered: RenderedText) -> None:
    """확정된 렌더 결과를 이미지에 합성한다."""
    if rendered.layer is not None:
        img_pil.paste(rendered.layer, (rendered.paste_x, rendered.paste_y), rendered.layer)


def replay_ordered_layers(ground, layers, make_image, apply_layer):
    """호출자가 넘긴 이미지 생성·레이어 적용 함수를 쓰며 정렬·합성 방식을 바꾸지 않는다."""
    image = make_image(ground)
    for _, _, rendered in layers:
        apply_layer(image, rendered)
    return image


# 글자색과 밑 바탕의 밝기 차가 이보다 작은 잉크는 바탕에 묻힌 것으로 본다
_BURIED_LUMA_GAP = 70
# 테두리 없는 글의 잉크 가운데 묻힌 몫이 이보다 크면 글자색을 뒤집는다
_BURIED_SHARE = 0.5
# 글자색의 채널 차가 이보다 크면 원문에서 잰 색으로 그린 글 — 잰 색이 곧 원문의 색이라 뒤집지 않는다
_TINTED_CHANNEL_GAP = 24


def _luma(color) -> float:
    r, g, b = (float(v) for v in color[:3])
    return 0.299 * r + 0.587 * g + 0.114 * b


def buried(values: np.ndarray, color) -> bool:
    """이 밝기들(글자 밑 바탕) 위에 테두리 없이 그린 글자색이 바탕에 묻히는가."""
    return float((np.abs(values - _luma(color)) < _BURIED_LUMA_GAP).mean()) > _BURIED_SHARE


def legible(img_pil: Image.Image, rendered: RenderedText) -> RenderedText:
    """글자색이 밑 바탕에 묻히는 글을 반대색으로 다시 그린 결과 — 읽히는 글은 그대로 돌려준다.

    글자색은 원문 글자 모양 실측을 따르고 실측이 '모름'이면 기본색(검은 글자)으로 그린다 — 그래서 검은 말풍선·검은 띠 위의
    글이 검은 글자로 그려져 사라질 수 있다. 합성 직전의 실제 바탕을 보고 그런 글만 뒤집는다. 테두리를 두른 글은 테두리가
    글자를 바탕에서 떼어 주므로 보지 않고, 원문에서 잰 색으로 그린 글도 보지 않는다.
    """
    style = rendered.plan.style
    box = rendered.ink_bbox
    if rendered.layer is None or box is None or style.stroke_width > 0:
        return rendered
    if max(style.color[:3]) - min(style.color[:3]) > _TINTED_CHANNEL_GAP:
        return rendered
    x1, y1, x2, y2 = box
    left, top, right, bottom = max(0, x1), max(0, y1), min(img_pil.width, x2), min(img_pil.height, y2)
    if right <= left or bottom <= top:
        return rendered
    under = np.asarray(img_pil.crop((left, top, right, bottom)).convert("L"), dtype=np.float32)
    values = under[rendered.ink_mask[top - y1:bottom - y1, left - x1:right - x1]]
    if not values.size:
        return rendered
    if not buried(values, style.color):
        return rendered
    flipped = (255, 255, 255) if float(np.median(values)) < 128 else (0, 0, 0)
    if abs(_luma(flipped) - _luma(style.color)) < _BURIED_LUMA_GAP:  # 뒤집어도 같은 쪽 색이면 (얼룩덜룩한 바탕) 그대로 둔다
        return rendered
    return render_plan(replace(rendered.plan, style=replace(style, color=flipped)))


# ── 검사 ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QAContext:
    img_size: Tuple[int, int]
    safe_rect: Optional[Rect] = None      # 말풍선 사각 안전 영역 — 벗어나면 확정 위반
    optical_rect: Optional[Rect] = None   # 잉크 여백 균형을 맞출 사각 영역 (None이면 안 함)
    occupied: Tuple[RenderedText, ...] = ()
    # 말풍선 안쪽 흰 영역의 테두리까지 거리 지도 (거리, 지도의 쪽 좌표 x, y) — 테두리에서 글자 크기의
    # interior_margin_ratio배보다 가까운 잉크도 안전 영역을 벗어난 것으로 센다 (None이면 사각 영역만)
    interior: Optional[tuple] = field(default=None, compare=False, hash=False)
    interior_margin_ratio: float = 0.0
    full_ink: bool = False  # 판·컷 경계는 줄 밖으로 내민 부호도 실제 알파로 검사한다


@dataclass(frozen=True)
class QAResult:
    clipped_px: int = 0
    outside_px: int = 0
    collision_px: int = 0

    @property
    def hard(self) -> int:
        return self.clipped_px + self.outside_px + self.collision_px

    @property
    def ok(self) -> bool:
        return self.hard == 0


def improves(new: "QAResult", old: "QAResult") -> bool:
    """항목별로 하나도 늘지 않고 합이 줄어들 때만 '개선'. (겹침->잘림 맞바꿈 금지)"""
    return (
        new.clipped_px <= old.clipped_px
        and new.outside_px <= old.outside_px
        and new.collision_px <= old.collision_px
        and new.hard < old.hard
    )


def _pixels_outside(mask: np.ndarray, ox: int, oy: int, rect: Rect) -> int:
    h, w = mask.shape
    if (type(mask) is np.ndarray and mask.dtype == np.bool_ and rect[0] <= ox and rect[1] <= oy
            and ox + w <= rect[2] and oy + h <= rect[3]):
        return 0
    total = int(mask.sum())
    x1 = max(0, rect[0] - ox)
    y1 = max(0, rect[1] - oy)
    x2 = min(w, rect[2] - ox)
    y2 = min(h, rect[3] - oy)
    if x2 <= x1 or y2 <= y1:
        return total
    return total - int(mask[y1:y2, x1:x2].sum())

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
pixels_outside = _pixels_outside


def _pixels_off_shape(mask: np.ndarray, ox: int, oy: int, rect: Optional[Rect], interior, margin: float) -> int:
    """사각 영역 밖이거나 안쪽 흰 영역의 테두리에서 margin보다 가까운(영역 밖 포함) 잉크 픽셀 수."""
    dist, x0, y0 = interior
    # 정수 좌표의 불리언 마스크는 원축 점 목록 대신 공통 사각형의 유효 잉크만 세면 된다.
    bounds = (ox, oy, x0, y0) + (() if rect is None else tuple(rect))
    if (type(mask) is np.ndarray and mask.dtype == np.bool_ and mask.ndim == 2
            and type(dist) is np.ndarray and dist.ndim == 2 and dist.dtype.kind in "fiu"
            and all(type(v) is int and -2**30 < v < 2**30 for v in bounds)):
        h, w = mask.shape
        left, top = max(ox, x0), max(oy, y0)
        right, bottom = min(ox + w, x0 + dist.shape[1]), min(oy + h, y0 + dist.shape[0])
        if rect is not None:
            left, top = max(left, rect[0]), max(top, rect[1])
            right, bottom = min(right, rect[2]), min(bottom, rect[3])
        total = int(np.count_nonzero(mask))
        if right <= left or bottom <= top:
            return total
        fragment = mask[top - oy:bottom - oy, left - ox:right - ox]
        ground = dist[top - y0:bottom - y0, left - x0:right - x0]
        # 원래의 '가깝지 않음' 판정이다. NaN에서 '이상'으로 바꾸면 다른 뜻이다.
        return total - int(np.count_nonzero(fragment & ~(ground < margin)))
    ys, xs = np.nonzero(mask)
    px, py = xs + ox, ys + oy
    off = np.zeros(len(xs), dtype=bool)
    if rect is not None:
        off |= (px < rect[0]) | (px >= rect[2]) | (py < rect[1]) | (py >= rect[3])
    dist, x0, y0 = interior
    qx, qy = px - x0, py - y0
    inside = (qx >= 0) & (qx < dist.shape[1]) & (qy >= 0) & (qy < dist.shape[0])
    near = np.ones(len(xs), dtype=bool)
    near[inside] = dist[qy[inside], qx[inside]] < margin
    return int((off | near).sum())

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
pixels_off_shape = _pixels_off_shape


def overlap_pixels(a: RenderedText, b: RenderedText) -> int:
    """두 렌더 결과의 잉크가 실제로 겹치는 픽셀 수 (사각형 교차 후 마스크 AND)."""
    ra, rb = a.ink_bbox, b.ink_bbox
    if ra is None or rb is None:
        return 0
    x1, y1 = max(ra[0], rb[0]), max(ra[1], rb[1])
    x2, y2 = min(ra[2], rb[2]), min(ra[3], rb[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    ma = a.ink_mask[y1 - ra[1]:y2 - ra[1], x1 - ra[0]:x2 - ra[0]]
    mb = b.ink_mask[y1 - rb[1]:y2 - rb[1], x1 - rb[0]:x2 - rb[0]]
    return int(np.logical_and(ma, mb).sum())


def evaluate(rendered: RenderedText, ctx: QAContext) -> QAResult:
    if rendered.ink_mask is None:
        return QAResult()
    ox, oy = rendered.ink_bbox[:2]
    mask = rendered.ink_mask
    if rendered.fit_mask is not None and not ctx.full_ink:
        # 줄 끝 부호는 잰 줄 폭 밖으로 내밀어 그린 것이다 — 이미지 밖·안전 영역은 맞출 때 잰 폭 그대로의 모양으로 본다
        mask = rendered.fit_mask
        ox, oy = rendered.paste_x + rendered.fit_offset[0], rendered.paste_y + rendered.fit_offset[1]
    width, height = ctx.img_size
    clipped = _pixels_outside(mask, ox, oy, (0, 0, int(width), int(height)))
    if ctx.interior is not None:
        margin = max(1.0, ctx.interior_margin_ratio * float(rendered.plan.font_size or 0))
        outside = _pixels_off_shape(mask, ox, oy, ctx.safe_rect, ctx.interior, margin)
    else:
        outside = _pixels_outside(mask, ox, oy, ctx.safe_rect) if ctx.safe_rect else 0
    collision = sum(overlap_pixels(rendered, other) for other in ctx.occupied)
    return QAResult(clipped_px=clipped, outside_px=outside, collision_px=collision)


def blocked_map(ctx: QAContext, area: Rect, font_size) -> np.ndarray:
    """area(쪽 좌표) 안에서 잉크가 한 화소라도 놓이면 evaluate를 통과하지 못하는 자리의 지도.

    크기가 font_size인 같은 글을 여러 자리로 옮겨 볼 때, 자리마다 evaluate를 부르는 대신 이 지도와 겹치는지만 보면 된다.
    evaluate와 같은 기준이라 한쪽을 고치면 다른 쪽도 고친다. 줄 끝 부호를 따로 재는 글(fit_mask)에는 쓸 수 없다."""
    left, top, right, bottom = area
    blocked = np.ones((bottom - top, right - left), dtype=bool)
    x1, y1, x2, y2 = 0, 0, int(ctx.img_size[0]), int(ctx.img_size[1])
    if ctx.safe_rect is not None:
        a, b, c, d = (math.ceil(v) for v in ctx.safe_rect)
        x1, y1, x2, y2 = max(x1, a), max(y1, b), min(x2, c), min(y2, d)
    if ctx.interior is not None:
        dist, u, v = ctx.interior
        x1, y1, x2, y2 = max(x1, u), max(y1, v), min(x2, u + dist.shape[1]), min(y2, v + dist.shape[0])
    x1, y1, x2, y2 = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
    if x1 < x2 and y1 < y2:
        blocked[y1 - top:y2 - top, x1 - left:x2 - left] = False if ctx.interior is None else (
            dist[y1 - v:y2 - v, x1 - u:x2 - u] < max(1.0, ctx.interior_margin_ratio * float(font_size or 0)))
    for other in ctx.occupied:
        if other.ink_bbox is None:
            continue
        u, v, end, floor = other.ink_bbox
        x1, y1, x2, y2 = max(left, u), max(top, v), min(right, end), min(bottom, floor)
        if x1 < x2 and y1 < y2:
            blocked[y1 - top:y2 - top, x1 - left:x2 - left] |= other.ink_mask[y1 - v:y2 - v, x1 - u:x2 - u]
    return blocked


# ── 배치 이동 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ShiftPolicy:
    """배치 이동 허용 규칙 — 칸 벽에 줄을 맞춰 쓴 글은 벽 쪽으로 옮기지 않는다. 위아래 이동은 늘 허용한다.

    horizontal: free | inward-left (오른쪽으로만) | inward-right (왼쪽으로만)
    """
    horizontal: str = "free"

    @classmethod
    def for_alignment(cls, align: str) -> "ShiftPolicy":
        if align == "left":
            return cls(horizontal="inward-left")
        if align == "right":
            return cls(horizontal="inward-right")
        return cls()

    def clamp(self, dx: int, dy: int, cap: int) -> Tuple[int, int]:
        if self.horizontal == "inward-left" and dx < 0:
            dx = 0
        elif self.horizontal == "inward-right" and dx > 0:
            dx = 0
        dx = max(-cap, min(cap, int(dx)))
        dy = max(-cap, min(cap, int(dy)))
        return dx, dy


def _bound_fix(ink: Rect, bound: Rect) -> Tuple[int, int]:
    """잉크 사각형을 경계 안으로 넣는 최소 이동. 경계보다 크면 중앙 정렬."""
    def axis(i1, i2, b1, b2):
        if i2 - i1 > b2 - b1:
            return int(round(((b1 + b2) - (i1 + i2)) / 2))
        if i1 < b1:
            return b1 - i1
        if i2 > b2:
            return b2 - i2
        return 0

    return axis(ink[0], ink[2], bound[0], bound[2]), axis(ink[1], ink[3], bound[1], bound[3])


def _bound_rect(ctx: QAContext) -> Rect:
    width, height = ctx.img_size
    rect = (0, 0, int(width), int(height))
    if ctx.safe_rect:
        s = ctx.safe_rect
        rect = (max(rect[0], s[0]), max(rect[1], s[1]), min(rect[2], s[2]), min(rect[3], s[3]))
    return rect


def placement_candidates(rendered: RenderedText, ctx: QAContext, result: QAResult,
                         policy: ShiftPolicy) -> List[RenderedText]:
    """재렌더 없이 시도할 배치 이동 후보들 (결정적 순서, 중복 제거)."""
    ink = rendered.ink_bbox
    if ink is None:
        return []
    cap = max(ink[2] - ink[0], ink[3] - ink[1], 1)
    bound = _bound_rect(ctx)
    shifts: List[Tuple[int, int]] = []

    def add(dx, dy):
        dx, dy = policy.clamp(dx, dy, cap)
        if (dx, dy) != (0, 0) and (dx, dy) not in shifts:
            shifts.append((dx, dy))

    if result.clipped_px or result.outside_px:
        add(*_bound_fix(ink, bound))

    if result.collision_px:
        colliders = sorted(
            ((overlap_pixels(rendered, other), idx, other) for idx, other in enumerate(ctx.occupied)),
            key=lambda item: (-item[0], item[1]),
        )
        for pixels, _, other in colliders[:MAX_COLLIDERS_FOR_SHIFT]:
            if pixels <= 0:
                continue
            ob = other.ink_bbox
            moves = [
                (0, ob[1] - ink[3]),  # 위로
                (0, ob[3] - ink[1]),  # 아래로
                (ob[0] - ink[2], 0),  # 왼쪽으로
                (ob[2] - ink[0], 0),  # 오른쪽으로
            ]
            for dx, dy in sorted(moves, key=lambda m: abs(m[0]) + abs(m[1])):
                add(dx, dy)
                moved = (ink[0] + dx, ink[1] + dy, ink[2] + dx, ink[3] + dy)
                fx, fy = _bound_fix(moved, bound)
                if fx or fy:
                    add(dx + fx, dy + fy)

    return [rendered.shifted(dx, dy) for dx, dy in shifts]


def _best_placement(rendered: RenderedText, result: QAResult, ctx: QAContext, policy: ShiftPolicy):
    """현 위치와 이동 후보 중 확정 위반이 가장 적은 것 (동점이면 앞선 후보 유지)."""
    best, best_result = rendered, result
    if result.ok:
        return best, best_result
    for candidate in placement_candidates(rendered, ctx, result, policy):
        candidate_result = evaluate(candidate, ctx)
        if improves(candidate_result, best_result):
            best, best_result = candidate, candidate_result
            if best_result.ok:
                break
    return best, best_result


def is_safe_alternative(base: TextRenderPlan, alternative: TextRenderPlan, source_text: str, keeps=PLACING) -> bool:
    """대안 계획이 글자·어절 경계·글꼴·스타일·세로쓰기·회전을 그대로 두고
    줄바꿈/크기/위치만 바꿨는지.

    source_text(번역 원문)를 기준으로 단락 줄바꿈까지 보존을 요구한다. 어절 공백
    삭제·삽입과 글자 변경은 거절한다. base보다 줄바꿈이 나빠지는 대안도 거절한다
    (fit_boundaries.worsens_breaks — keeps는 줄을 다시 나누는 까닭에 맞는 기준).
    """
    return (keeps_text_and_look(base, alternative, source_text)
            and not worsens_breaks(source_text, base.text, alternative.text, keeps))


def keeps_text_and_look(base: TextRenderPlan, alternative: TextRenderPlan, source_text: str) -> bool:
    """대안 계획이 글자·글꼴·스타일·세로쓰기·회전을 그대로 두었는지 — 줄바꿈이 나빠지는지는 보지 않는다."""
    return (
        is_layout_equivalent(source_text, alternative.text)
        and not adds_abbreviation_break(source_text, base.text, alternative.text)
        and alternative.font_path == base.font_path
        # 말풍선 밖 글자의 테두리 두께와 그 테두리를 받치는 획 폭 하한은 배치 크기마다 다시 정하므로
        # (freeform_jobs.follow_rim) 비교에서 뺀다
        and replace(alternative.style, stroke_width=base.style.stroke_width,
                    min_stroke_px=base.style.min_stroke_px) == base.style
        and alternative.vertical == base.vertical
        and alternative.angle == base.angle
        and alternative.align == base.align
        and alternative.anchor == base.anchor
    )


def optical_center_shift(rendered: RenderedText, rect: Rect, policy: ShiftPolicy) -> RenderedText:
    """사각 영역 안에서 잉크 좌우/상하 여백이 같아지도록 정수 이동한 사본 (상한 안에서만).

    붙은 쪽 정렬(policy)이 막는 축은 움직이지 않는다. 이동량이 상한을 넘으면
    배치 자체의 문제로 보고 손대지 않는다 (0 이동).
    """
    ink = rendered.ink_bbox
    if ink is None:
        return rendered
    cap = max(1, int(round(rendered.plan.font_size * OPTICAL_CENTER_MAX_RATIO)))
    deadband = max(1, int(round(rendered.plan.font_size * OPTICAL_CENTER_DEADBAND_RATIO)))
    dx = int(round(((rect[0] + rect[2]) - (ink[0] + ink[2])) / 2))
    dy = int(round(((rect[1] + rect[3]) - (ink[1] + ink[3])) / 2))
    if abs(dx) > cap or abs(dx) <= deadband:
        dx = 0
    if abs(dy) > cap or abs(dy) <= deadband:
        dy = 0
    dx, dy = policy.clamp(dx, dy, cap)
    return rendered.shifted(dx, dy)


# ── 보정 ────────────────────────────────────────────────────────────────────

@dataclass
class RepairOutcome:
    rendered: RenderedText
    baseline: QAResult
    final: QAResult
    renders: int
    strategy: str  # none | 적용 단계들을 '+'로 이은 문자열 (placement/wrap/size/orphan/optical)


def _clear_join(rendered, ctx):
    """줄 합치기는 희미한 테두리까지 쪽 안에 있고 이웃과 떨어졌을 때만 쓴다."""
    def full(item):
        mask = np.asarray(item.layer.getchannel("A")) > 0
        return replace(item, ink_mask=mask, ink_offset=(0, 0))

    if rendered.layer is None or rendered.ink_mask is None:
        return False
    ink = full(rendered)
    if _pixels_outside(ink.ink_mask, ink.paste_x, ink.paste_y, (0, 0, *ctx.img_size)):
        return False
    return not any(overlap_pixels(ink, full(other)) for other in ctx.occupied if other.layer is not None)


def _accepts_squeeze(result, best_result, allowed):
    """확정 위반이 항목별로 나빠지지 않고 합계가 줄면서 허용 한도 이내인지 판정한다."""
    return improves(result, best_result) and result.hard <= allowed


def repair(
    plan: TextRenderPlan,
    ctx: QAContext,
    source_text: str,
    policy: ShiftPolicy = ShiftPolicy(),
    wrap_alternatives: Optional[PlanFactory] = None,
    size_alternatives: Optional[PlanFactory] = None,
    soft_wrap_alternatives: Optional[PlanFactory] = None,
    base_rendered: Optional[RenderedText] = None,
    squeeze_alternatives: Optional[PlanFactory] = None,
) -> RepairOutcome:
    """계획을 검수하고 제한된 순서로 보정 후보를 시도한다. source_text는 번역 원문 — 줄바꿈·크기 대안은
    그 글자·어절 경계·단락 줄바꿈을 그대로 지킬 때만 쓴다 (is_safe_alternative).

    렌더 횟수 상한: 1 + MAX_WRAP_ALTERNATIVES + MAX_SIZE_STEPS + MAX_SQUEEZE_ALTERNATIVES + MAX_SOFT_ALTERNATIVES.
    확정 위반 단계는 0이 되는 첫 후보에서 멈추고, 끝까지 0이 안 되면 항목별로
    나빠지지 않은 최선 후보를 남긴다. 확정 위반이 없을 때만 같은 크기의
    '보기 좋게' 단계(외톨이 끝줄 -> 시각적 중앙)를 한 번씩 시도한다.

    squeeze_alternatives는 위치·줄바꿈·크기로도 뚜렷한 위반(글자 크기의 SQUEEZE_MIN_PX_PER_SIZE배 px 이상)이 남았을 때만
    보는 마지막 대안 — 줄 폭을 좁혀 다시 나눈 계획이라 낱말을 가른 줄바꿈도 있다. 글이 테두리 밖으로 나가는 것보다는
    낫지만 줄바꿈이 나빠지므로, 남은 위반을 SQUEEZE_KEEP_SHARE 아래로 줄이는 대안만 받아 그 가운데 가장 나은 것을 쓴다.
    """
    base = base_rendered if (base_rendered is not None and base_rendered.plan == plan) else render_plan(plan)
    base_result = evaluate(base, ctx)
    renders = 1
    best, best_result = base, base_result
    strategies: List[str] = []

    if not best_result.ok:
        placed, placed_result = _best_placement(base, base_result, ctx, policy)
        if improves(placed_result, best_result):
            best, best_result = placed, placed_result
            strategies.append("placement")

        stages = (
            ("wrap", wrap_alternatives, MAX_WRAP_ALTERNATIVES),
            ("size", size_alternatives, MAX_SIZE_STEPS),
        )
        for stage_name, factory, limit in stages:
            if best_result.ok:
                break
            if factory is None:
                continue
            # 처음 통과한 뒤에는 남은 크기의 줄바꿈과 배치를 만들지 않는다.
            for alternative in islice(factory(plan), limit):
                if not is_safe_alternative(plan, alternative, source_text):
                    continue
                rendered = render_plan(alternative)
                renders += 1
                rendered, result = _best_placement(rendered, evaluate(rendered, ctx), ctx, policy)
                if improves(result, best_result):
                    best, best_result = rendered, result
                    if stage_name not in strategies:
                        strategies.append(stage_name)
                if best_result.ok:
                    break

        if squeeze_alternatives is not None and best_result.hard >= SQUEEZE_MIN_PX_PER_SIZE * best.plan.font_size:
            allowed = SQUEEZE_KEEP_SHARE * best_result.hard
            passed = []
            for order, alternative in enumerate(islice(squeeze_alternatives(plan), MAX_SQUEEZE_ALTERNATIVES)):
                if not keeps_text_and_look(plan, alternative, source_text):
                    continue
                rendered = render_plan(alternative)
                renders += 1
                rendered, result = _best_placement(rendered, evaluate(rendered, ctx), ctx, policy)
                if _accepts_squeeze(result, best_result, allowed):
                    # 남은 위반이 적은 것 → 낱말을 덜 가른 것 → 한 글자 줄이 적은 것 → 큰 것 → 앞선 것
                    rank = (result.hard, count_midword_breaks(source_text, alternative.text),
                            count_single_char_lines(alternative.text), -alternative.font_size, order)
                    passed.append((rank, rendered, result))
            if passed:
                _, best, best_result = min(passed, key=lambda item: item[0])
                strategies.append("squeeze")

    if best_result.ok:
        # 보기 좋게 1: 외톨이 끝줄 — 같은 크기 줄바꿈 대안 (확정 위반이 생기면 기각)
        if soft_wrap_alternatives is not None:
            for alternative in islice(soft_wrap_alternatives(best.plan), MAX_SOFT_ALTERNATIVES):
                if not is_safe_alternative(best.plan, alternative, source_text):
                    continue
                rendered = render_plan(alternative)
                renders += 1
                result = evaluate(rendered, ctx)
                if result.ok:
                    best, best_result = rendered, result
                    strategies.append("orphan")
                    break
        # 크기 통일이나 재배치로 기준이 바뀌었으면 미리 잰 대안은 쓰지 않는다.
        if plan.line_join and best is base and base_result.ok:
            before, joined = plan.line_join
            alternative = replace(joined, style=plan.style)
            if (replace(plan, line_join=None, style=before.style) == before
                    and is_safe_alternative(plan, alternative, source_text)):
                rendered = render_plan(alternative)
                renders += 1
                result = evaluate(rendered, ctx)
                if result.ok and _clear_join(rendered, ctx):
                    best, best_result = rendered, result
                    strategies.append("join")
        # 보기 좋게 2: 사각 영역 안 잉크 여백 균형 (이동만, 재렌더 없음)
        if ctx.optical_rect is not None:
            centered = optical_center_shift(best, ctx.optical_rect, policy)
            if centered is not best:
                result = evaluate(centered, ctx)
                if result.ok:
                    best, best_result = centered, result
                    strategies.append("optical")

    return RepairOutcome(best, base_result, best_result, renders, "+".join(strategies) or "none")


# ── 리포트 ──────────────────────────────────────────────────────────────────

@dataclass
class ElementReport:
    kind: str            # bubble | freeform
    index: int
    text_preview: str
    strategy: str
    renders: int
    baseline: QAResult
    final: QAResult
    plan_before: TextRenderPlan
    plan_after: TextRenderPlan

    @property
    def unresolved(self) -> bool:
        return not self.final.ok

    @property
    def shift(self) -> Tuple[int, int]:
        return (
            int(round(self.plan_after.center_x - self.plan_before.center_x)),
            int(round(self.plan_after.center_y - self.plan_before.center_y)),
        )


@dataclass
class PageTypesetReport:
    """render_page_text가 이미지와 함께 돌려주는 페이지 한 장의 검수·보정·통일 결과."""
    elements: List[ElementReport] = field(default_factory=list)
    consistency: list = field(default_factory=list)  # page_consistency.ConsistencyAdjustment
    # 식자한 쪽 자료 — 받은 쪽 자료의 작업 사본(PageData.working_copy)에 글씨체 맞추기와 안팎 재분류가 끝난 상태.
    # elements의 kind·index는 이 자료의 목록을 가리킨다
    page: Optional[object] = None
    # {대사 번호(page의 line_keys): 글씨체 칸} — 번역 고치기에서 정한 것이 없을 때 그 글을 그리는 글씨체
    auto_styles: Dict[str, str] = field(default_factory=dict)

    # {대사 번호: {"drawn": 글자가 놓인 쪽 좌표 상자, "vertical": 세로로 썼는지, "color"·"rim": 글자색과 테두리색(없으면 None)}}
    drawn: dict = field(default_factory=dict)
    # 원래 대사 번호별로 조각의 순서·크기·위치·검수 수치와 분리 판단을 남긴다.
    pieces: dict = field(default_factory=dict)
    row_decisions: dict = field(default_factory=dict)

    def log(self, page_name: str = ""):
        """원자료 식별자나 글 내용 없이 보정 수치만 기록한다."""
        for adj in self.consistency:
            logger.info(
                "[page-consistency] bubble#%d 크기 %d->%d (글자몸통 %.1f->%.1f, 기준 %.1f)",
                adj.key, adj.size_before, adj.size_after,
                adj.body_before, adj.body_after, adj.cluster_center,
            )
        public_strategies = (
            "none", "placement", "wrap", "size", "squeeze", "orphan", "optical",
            "recover", "separate_rows", "body_size", "inside_wall", "center_inside", "whole_words", "recover_stems",
            "opening_lead", "opening_emphasis", "speech_lead", "placement",
        )
        for e in self.elements:
            if e.strategy == "none" and e.final.ok:
                continue
            kind = e.kind if e.kind in ("bubble", "freeform") else "text"
            steps = e.strategy.split("+") if isinstance(e.strategy, str) else ()
            strategy = "+".join(steps) if steps and all(s in public_strategies for s in steps) else "other"
            if strategy == "separate_rows" and not e.unresolved:
                logger.info("[typeset-qa] %s#%d size=%d hard=%d",
                            kind, e.index, e.plan_after.font_size, e.final.hard)
                continue
            dx, dy = e.shift
            if e.unresolved:
                logger.warning(
                    "[typeset-qa] %s#%d 미해결: 잘림=%dpx 말풍선밖=%dpx 겹침=%dpx "
                    "(처음 %dpx -> 최선 %dpx, 렌더 %d회, 전략=%s, 크기 %d->%d, 이동 (%d,%d))",
                    kind, e.index, e.final.clipped_px, e.final.outside_px, e.final.collision_px,
                    e.baseline.hard, e.final.hard, e.renders, strategy,
                    e.plan_before.font_size, e.plan_after.font_size, dx, dy,
                )
            else:
                logger.info(
                    "[typeset-qa] %s#%d 보정=%s: 위반 %dpx -> 0 (렌더 %d회, 크기 %d->%d, 이동 (%d,%d))",
                    kind, e.index, strategy, e.baseline.hard, e.renders,
                    e.plan_before.font_size, e.plan_after.font_size, dx, dy,
                )
