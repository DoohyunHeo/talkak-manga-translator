"""쪽 글 상자의 범위, 근접 묶음과 읽는 순서를 계산한다."""

import numpy as np

# 한 말풍선 안 두 블록 사이가 글자 크기의 이 배수보다 멀면 합치지 않고 따로 살린다 —
# 탐지가 말풍선 두 개를 하나로 잡았을 때 서로 다른 대사를 한 덩어리로 식자하지 않도록.
MERGE_MAX_GAP_FONT_RATIO = 1.5

def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _assign_bubble(text_box, bubbles):
    """글자 블록이 속할 말풍선 번호 — 블록의 중심이 안에 든 말풍선 중 가장 작은 것 (없으면 None).

    중심이 말풍선 상자 밖에 놓인 블록은 가까워도 그 말풍선의 글이 아니다 — 말풍선 옆에 쓰인 손글씨·효과음이
    대사에 섞이지 않게 한다. 말풍선마다 가장 가까운 글자를 고르면 OCR 필터로 비어버린 말풍선이 옆 말풍선의
    글자를 훔쳐가므로, 글자 쪽에서 자기 말풍선을 고른다.
    """
    cx, cy = _center(text_box)
    inside = [(_area(b), i) for i, b in enumerate(bubbles) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
    return min(inside)[1] if inside else None


def _box_gap(a, b):
    """두 박스 사이의 빈 거리 (겹치면 0)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def _proximity_groups(elements):
    """서로 가까운 블록끼리 묶은 무리들 (넓이가 큰 무리부터)."""
    parent = list(range(len(elements)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            limit = MERGE_MAX_GAP_FONT_RATIO * max(elements[i].font_size, elements[j].font_size, 1)
            if _box_gap(elements[i].text_box, elements[j].text_box) <= limit:
                parent[find(i)] = find(j)
    groups = {}
    for i, element in enumerate(elements):
        groups.setdefault(find(i), []).append(element)
    return sorted(groups.values(), key=lambda group: -sum(_area(e.text_box) for e in group))

def _reading_order(elements):
    """한 말풍선 안 블록의 읽는 순서: 윗줄부터, 같은 줄(세로 범위가 반 이상 겹침)은 오른쪽부터."""
    rows = []
    for element in sorted(elements, key=lambda e: e.text_box[1]):
        top, bottom = element.text_box[1], element.text_box[3]
        for row in rows:
            overlap = min(bottom, row["bottom"]) - max(top, row["top"])
            if overlap > 0.5 * min(bottom - top, row["bottom"] - row["top"]):
                row["items"].append(element)
                row["top"], row["bottom"] = min(top, row["top"]), max(bottom, row["bottom"])
                break
        else:
            rows.append({"top": top, "bottom": bottom, "items": [element]})
    ordered = []
    for row in sorted(rows, key=lambda r: r["top"]):
        ordered.extend(sorted(row["items"], key=lambda e: -e.text_box[2]))
    return ordered

def _overlap_of_smaller(a, b):
    """교집합 ÷ 두 박스 중 작은 쪽 넓이."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min(_area(a), _area(b))
    return ix * iy / smaller if smaller > 0 else 0.0


area = _area
assign_bubble = _assign_bubble
box_gap = _box_gap
proximity_groups = _proximity_groups
reading_order = _reading_order
overlap_of_smaller = _overlap_of_smaller
