"""한 글씨로 볼 대사를 묶는 데 쓰는 공통 잣대 — 원문 글자 크기가 비슷한가, 말풍선이 맞닿았는가, 한 말풍선의 글 덩어리들인가,
같은 칸에 있는가."""
import math

import cv2
import numpy as np

from src.page_block_geometry import area as _box_area
from src.reading_order import find_panels, find_panels_gray, panel_of

# 이어진 말풍선(탐지가 한 말풍선을 맞닿은 두 상자로 나눈 것)은 한 사람의 말이다 — 굵기는 한 조각이라도 굵으면 모두
# 굵게(보통·굵은 대사끼리), 가로·세로는 글자 상자가 가장 큰 조각을 따른다
_JOINED_GAP_PX = 4
_JOINED_MAX_X_OVERLAP = 0.2
# 맞닿은 두 상자가 탐지가 한 말풍선을 둘로 나눈 것인지 — 지운 그림에서 두 글자 자리가 같은 흰 바탕 덩어리에 있으면 한
# 말풍선, 사이에 테두리가 있어 흰 바탕이 끊기면 서로 다른 말풍선이다 (옆 사람 말풍선에 살짝 닿은 말풍선을 묶지 않게).
# 그림이 없거나 글자 자리가 흰 바탕이 아니면(검은 말풍선) 넓이가 _JOINED_MAX_AREA_RATIO배 안으로 비슷할 때만 묶는다
_JOINED_LIGHT = 200
_JOINED_MAX_AREA_RATIO = 3.0


def _one_interior(page_gray, a, b):
    """두 말풍선 상자를 합친 영역에서 두 글자 자리가 같은 흰 바탕 덩어리(4-연결)인가. 판단 못 하면 None."""
    h, w = page_gray.shape[:2]
    boxes = (a.bubble_box, b.bubble_box)
    x1, y1 = max(0, int(min(bx[0] for bx in boxes))), max(0, int(min(bx[1] for bx in boxes)))
    x2 = min(w, int(math.ceil(max(bx[2] for bx in boxes))))
    y2 = min(h, int(math.ceil(max(bx[3] for bx in boxes))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    light = (np.asarray(page_gray)[y1:y2, x1:x2] >= _JOINED_LIGHT).astype(np.uint8)
    _, labels = cv2.connectedComponents(light, connectivity=4)

    def seed(bubble):
        tx1, ty1, tx2, ty2 = bubble.text_element.text_box[:4]
        sx1, sy1 = max(0, int(tx1) - x1), max(0, int(ty1) - y1)
        sx2, sy2 = min(x2 - x1, int(math.ceil(tx2)) - x1), min(y2 - y1, int(math.ceil(ty2)) - y1)
        if sx2 <= sx1 or sy2 <= sy1:
            return 0
        found = labels[sy1:sy2, sx1:sx2]
        found = found[found > 0]
        return int(np.bincount(found).argmax()) if found.size else 0

    la, lb = seed(a), seed(b)
    if not la or not lb:
        return None
    return la == lb

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
one_interior = _one_interior


def _same_bubble(a, b, page_gray):
    if page_gray is not None:
        one = _one_interior(page_gray, a, b)
        if one is not None:
            return one
    area_a, area_b = box_area(a.bubble_box), box_area(b.bubble_box)
    return max(area_a, area_b) <= _JOINED_MAX_AREA_RATIO * max(1.0, min(area_a, area_b))


def joined_bubble_groups(bubbles, page_gray=None):
    """맞닿거나 겹치는 말풍선 상자끼리 묶은 번호 목록들 (둘 이상인 무리만)."""
    def joined(i, j):
        ab, b = bubbles[i].bubble_box, bubbles[j].bubble_box
        # 옆으로 맞붙은 두 상자만 — 가로로 거의 겹치지 않고 맞닿으며(틈 4px 이하, 겹침 폭 20% 이하), 세로로는
        # 낮은 쪽 높이의 절반 넘게 겹친다. 그냥 가까이 있는 다른 사람 말풍선까지 묶지 않게
        x_overlap = min(ab[2], b[2]) - max(ab[0], b[0])
        y_overlap = min(ab[3], b[3]) - max(ab[1], b[1])
        narrow = min(ab[2] - ab[0], b[2] - b[0])
        low = min(ab[3] - ab[1], b[3] - b[1])
        return (-_JOINED_GAP_PX <= x_overlap <= _JOINED_MAX_X_OVERLAP * narrow and y_overlap >= 0.5 * low
                and _same_bubble(bubbles[i], bubbles[j], page_gray))

    return linked_groups(list(range(len(bubbles))), joined)


def box_area(box):
    return _box_area(box)


def _page_panels(page_data, page_gray):
    """글 자리를 지우고 나눈 쪽의 칸들 (reading_order.find_panels)."""
    erase = ([bubble.bubble_box for bubble in page_data.speech_bubbles]
             + [text.text_box for text in page_data.freeform_texts])
    if type(page_gray) is np.ndarray and page_gray.dtype == np.uint8 and page_gray.ndim == 2 and page_gray.size:
        # uint8 R=G=B의 회색조는 원래 값과 같다.
        return find_panels_gray(page_gray, erase)
    return find_panels(np.dstack([page_gray] * 3), erase)


def bubble_panels(page_data, page_gray, indexes):
    """{말풍선 번호: 그 말풍선이 든 칸 번호} (indexes의 말풍선만) — 칸을 나눌 수 없는 쪽은 빈 dict."""
    if page_gray is None:
        return {}
    bubbles = page_data.speech_bubbles
    panels = _page_panels(page_data, page_gray)
    return {i: panel_of(bubbles[i].bubble_box, panels) for i in indexes} if panels else {}


def panel_sides(page_data, page_gray):
    """쪽 안 칸들의 왼쪽·오른쪽 변 x좌표 — 칸을 나눌 수 없는 쪽은 빈 list."""
    if page_gray is None:
        return []
    return [side for panel in _page_panels(page_data, page_gray) for side in (panel.box[0], panel.box[2])]


# 굵기만 다른 대사 글씨체 — 가는 것부터 (평범한 대사·중간 굵기 대사·굵은 대사)
WEIGHT_STYLES = ("standard", "semibold", "shouting")
# 굵기 칸을 정한 까닭 (대사의 font_style_reason — 책 단위 판정이 붙인다). 굵게 쓰는 모든 까닭, 그 가운데 원문 굵기를 재서
# 정한 까닭(모양만 보고 굵게 쓰는 꾸밈 글씨는 가는 글씨일 수 있다), 맞추기 규칙이 칸을 옮길 때 붙이는 까닭
MEASURED_BOLD = ("medium_weight", "bold_weight", "shape_threshold_bold")
PAGE_BOLD_REASONS = ("medium_weight", "bold_weight")
CHAIN_REASONS = {"standard": "shape_model", "semibold": "medium_weight", "shouting": "bold_weight"}
# 맞닿은 말풍선끼리, 같은 칸의 말풍선 밖 평문끼리는 같은 크기로 쓴다. 글씨체(보통·해설·중간 굵기·굵은 대사)가 다르거나 원문 글자 크기가
# _SAME_SIZE_RATIO배 넘게 다른 글은 묶지 않는다
_ATTACHED_GAP_PX = 6     # 말풍선 상자끼리 이 틈 안으로 맞닿거나 겹치고
_ATTACHED_FACE = 0.3     # 마주 보는 길이가 작은 쪽 높이(옆으로 붙음)나 폭(위아래로 붙음)의 이 배 이상 — 모서리만 닿은 것은 빼고
_SAME_SIZE_RATIO = 1.2   # 한 무리 안 원문 글자 크기의 최대 ÷ 최소
SAME_SIZE_STYLES = ("standard", "narration", "semibold", "shouting")


def source_px(element):
    """원문 글자 크기 — 원문 글자 폭으로 잰 보이는 크기(font_relative._match_visible_size), 못 쟀으면 1단계 크기."""
    return float(getattr(element, "visible_size", 0) or element.font_size or 0)


# 말풍선 대사를 이어지는 말로 묶을 때는, 보이는 크기가 식자에 들어온 크기보다 이 배 넘게 작으면 믿지 않는다 — 짧은 조각은 좁은
# 글자·부호 때문에 글자 폭이 작게 재지고, 식자에 들어오는 크기는 보이는 크기 쪽으로 줄이지 않는다
# (font_relative._VISIBLE_CHANGE). 그보다 덜 작게 재진 값은 실제로 작게 쓴 글일 수 있어 그대로 믿는다. 말풍선 밖 글은 묶는
# 기준이 달라 보이는 크기 그대로 견준다 (source_px)
_VISIBLE_TRUST_RATIO = 1.3


def speech_px(element):
    """말풍선 대사의 원문 글자 크기 — 보이는 크기. 못 쟀거나 식자에 들어온 크기보다 _VISIBLE_TRUST_RATIO배 넘게 작게 재졌으면
    식자에 들어온 크기."""
    size = float(element.font_size or 0)
    visible = float(getattr(element, "visible_size", 0) or 0)
    return visible if visible and _VISIBLE_TRUST_RATIO * visible >= size else size


def same_size_px(a, b, ratio=_SAME_SIZE_RATIO, source=source_px):
    """두 원문 글자 크기(source가 잰 값)가 ratio배 안인가."""
    sa, sb = source(a), source(b)
    return sa > 0 and sb > 0 and max(sa, sb) <= ratio * min(sa, sb)


def same_size_source(a, b, source=source_px):
    """두 원문이 같은 글씨체의 대사·평문이고 글자 크기(source가 잰 값)가 _SAME_SIZE_RATIO배 안인가."""
    return (a.font_style in SAME_SIZE_STYLES and a.font_style == b.font_style
            and same_size_px(a, b, source=source))


def attached_boxes(a, b):
    """두 말풍선 상자가 옆이나 위아래로 맞닿거나 겹치는가."""
    x_overlap = min(a[2], b[2]) - max(a[0], b[0])
    y_overlap = min(a[3], b[3]) - max(a[1], b[1])
    if x_overlap < -_ATTACHED_GAP_PX or y_overlap < -_ATTACHED_GAP_PX:
        return False
    return (y_overlap >= _ATTACHED_FACE * min(a[3] - a[1], b[3] - b[1])
            or x_overlap >= _ATTACHED_FACE * min(a[2] - a[0], b[2] - b[0]))


def linked_groups(keys, linked):
    """linked(a, b)로 이어지는 키 무리들 (둘 이상인 것만)."""
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if linked(keys[i], keys[j]):
                parent[find(i)] = find(j)
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(find(i), []).append(key)
    return [g for g in groups.values() if len(g) > 1]


def size_clusters(groups, source, ratio=_SAME_SIZE_RATIO):
    """무리마다 원문 크기(source) 순으로 놓고 가장 작은 글의 ratio배 안까지만 한 무리로 나눈다 — 이웃끼리만 비슷해도
    이어져 작은 글과 큰 글이 한 무리가 되지 않게 (둘 이상인 것만)."""
    clusters = []
    for group in groups:
        run = []
        for key in sorted(group, key=source):
            if run and source(key) > ratio * source(run[0]):
                clusters.append(run)
                run = []
            run.append(key)
        clusters.append(run)
    return [c for c in clusters if len(c) > 1]
