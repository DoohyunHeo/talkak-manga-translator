"""화면 글줄의 인접 기하와 묶음 증거를 계산한다."""

_SCREEN_SIZE_RATIO = 1.5    # 묶음 안 원문 글자 크기가 이 배 안으로 고르다
_SCREEN_MIN_LINES = 3
_SCREEN_PAIR_RATIO = 1.25   # 둘뿐인 묶음은 원문 글자 크기와 글 상자 높이가 모두 이 배 넘게 다르면 묶지 않는다
_SCREEN_GAP = 1.2           # 위아래 틈이 상자 높이의 이 배 이하
_SCREEN_ALIGN = 1.0         # 왼쪽·가운데·오른쪽 끝 가운데 하나가 상자 높이의 이 배 안으로 맞아야 쌓인 것
_SCREEN_ROW_GAP = 1.0       # 한 줄에 나란한 두 상자의 옆 틈 (상자 높이 배)


def screen_pair_geometry(a_box, b_box):
    """두 줄이 위아래로 가지런히 놓이거나 옆으로 이어지는지 본다."""
    ax1, ay1, ax2, ay2 = a_box
    bx1, by1, bx2, by2 = b_box
    h = max(ay2 - ay1, by2 - by1)
    v_gap = max(ay1, by1) - min(ay2, by2)
    h_gap = max(ax1, bx1) - min(ax2, bx2)
    stacked = (0 <= v_gap <= _SCREEN_GAP * h and h_gap < 0
               and min(abs(ax1 - bx1), abs(ax2 - bx2), abs((ax1 + ax2 - bx1 - bx2) / 2)) <= _SCREEN_ALIGN * h)
    row = -v_gap >= 0.5 * min(ay2 - ay1, by2 - by1) and 0 <= h_gap <= _SCREEN_ROW_GAP * h
    return stacked or row


def filter_screen_groups(groups, boxes, sizes, heights, light, page_data):
    """모인 줄의 크기 비율과 번호·표시를 기준으로 화면 묶음을 고른다."""
    def rows(g):
        return len({boxes[k] for k in g})

    def has_numbered_row(g):
        """두 줄과 왼쪽이 맞는 이웃 줄에 번호와 날짜가 따로 남았는지 본다."""
        if not page_data.label_boxes or not all(kind == "freeform" for kind, _ in g):
            return False
        first, last = sorted({boxes[k] for k in g}, key=lambda b: b[1])
        h = max(heights[k] for k in g)
        if first[3] > last[1] or abs(first[0] - last[0]) > _SCREEN_ALIGN * h:
            return False
        for x, y, r, b in page_data.label_boxes:
            gap = max(y - last[3], first[1] - b)
            if (0 <= gap <= _SCREEN_GAP * h and abs(x - last[0]) <= _SCREEN_ALIGN * h
                    and any(t == y and bottom == b and left > r + h
                            for left, t, _, bottom in page_data.label_boxes)):
                return True
        return False

    def uneven_pair(g):
        """제목과 그 밑의 작은 줄처럼 크기가 실제로 다른 두 줄인가."""
        return (rows(g) == 2
                and max(sizes[k] for k in g) > _SCREEN_PAIR_RATIO * min(sizes[k] for k in g)
                and max(heights[k] for k in g) > _SCREEN_PAIR_RATIO * min(heights[k] for k in g))

    return [tuple(g) for g in groups
            if (rows(g) >= _SCREEN_MIN_LINES
                or (rows(g) == 2 and (all(k in light for k in g) or has_numbered_row(g))))
            and max(sizes[k] for k in g) <= _SCREEN_SIZE_RATIO * min(sizes[k] for k in g)
            and not uneven_pair(g)]


SCREEN_SIZE_RATIO = _SCREEN_SIZE_RATIO
