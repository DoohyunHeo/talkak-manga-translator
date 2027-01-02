"""칸막이로 나뉜 상자를 칸마다의 글과 말풍선으로 가른다.

제목 띠나 이름표처럼 닫힌 칸 여럿이 나란히 붙은 상자는 말풍선 하나, 글 하나로 잡히곤 한다. 그대로 두면 칸마다의 글이 한
문장으로 번역되고, 지울 때 칸막이까지 종이색으로 칠해지고, 칸마다 다른 글자색이 하나로 합쳐진다. 글자를 읽기 전에 칸을 경계로
갈라 두면 칸마다 따로 읽고 번역해 제 칸에 놓고, 칸막이는 어느 칸에도 들지 않아 원고 그대로 남는다.

칸은 바탕이 고르고 사방이 막힌 네모(둥근 모서리 포함)만 센다. 줄 그은 편지지(선이 테두리에 닿지 않아 바탕이 이어진다), 창살
너머의 간판(글자가 선에 걸려 네모꼴이 깨진다), 한 글자씩 네모에 넣은 이름은 가르지 않는다.
"""
import cv2
import numpy as np

from src.page_block_geometry import assign_bubble, overlap_of_smaller

# 칸의 바탕(글자 자리를 메운 넓이)이 둘러싼 네모와 볼록한 테두리를 이 비율 이상 채워야 한다 — 말풍선의 곡선, 선에 걸린 글자,
# 글자 속의 빈 곳은 채우지 못한다
_MIN_RECT_SHARE = 0.85
_MIN_CONVEX_SHARE = 0.95
# 칸에서 글자를 뺀 바탕이 이 비율보다 적으면 칸이 아니라 칸을 두른 테두리다
_MIN_GROUND_SHARE = 0.3
# 칸은 글 상자의 높이(세로 칸막이일 때)를 이만큼 덮고, 제 너비의 이만큼이 글 상자에 들어야 한다
_MIN_CROSS_COVER = 0.7
_MIN_ALONG_COVER = 0.5
# 칸의 높이는 글 상자 높이의 이 배를 넘지 않는다 — 넘으면 글을 둘러싼 칸이 아니라 만화 컷이나 건물의 창이다
_MAX_CROSS_RATIO = 2.5
# 나란한 칸은 위아래 끝이 가장 높은 칸의 이 비율 안에서 맞는다
_ALIGN_TOLERANCE = 0.15
# 바탕 밝기가 같은 두 칸 사이는 칸 높이의 이 비율과 이 화소 수는 되어야 칸막이다 — 더 가는 것은 편지지나 표의 줄이다
_MIN_WALL_RATIO = 0.04
_MIN_WALL_WIDTH = 2
# 칸 사이가 칸 높이의 이 비율보다 좁으면 칸막이다. 그보다 넓으면 글이 놓일 수 있는 자리로 본다
_MAX_WALL_RATIO = 0.3
# 글 상자가 양 끝 칸 밖으로 칸 높이의 이 비율보다 더 나가면 칸에 들지 않은 글이 있는 것으로 보고 가르지 않는다
_MAX_END_RATIO = 0.5
# 칸과 칸 사이의 넓은 자리가 이 비율 이상 양옆 칸과 반대 밝기이고 너비가 높이의 이 비율 이상이면 그 자리도 한 칸이다
_MIN_BETWEEN_TONE = 0.55
_MIN_BETWEEN_LENGTH = 0.5
# 그 칸의 양 끝은 글자가 닿지 않아 바탕이 이 비율 이상 찬 줄이 이어지는 곳이다 — 옆 칸의 테두리와 틈은 들지 않는다
_SOLID_EDGE = 0.9
# 칸에 두 글자 이상이 들었는지는 글의 긴 쪽이 짧은 쪽의 이 배 이상이거나, 가장 큰 획이 글의 너비와 높이의 이 비율을 넘지 않는
# 것으로 가린다 — 한 글자씩 네모에 넣은 이름과 표의 숫자는 칸마다 따로인 글이 아니다
_MIN_TEXT_ASPECT = 1.5
_MAX_STROKE_SHARE = 0.55
_MIN_CELL_SIDE = 8
_MIN_MARK_AREA = 4
# 칸의 끝 화소에는 테두리가 번져 있어 글자 획으로 잘못 읽힌다 — 글 상자는 이만큼 안으로, 말풍선은 테두리를 담게 이만큼 밖으로 잡는다
_EDGE_BLUR = 2


def _shapes(side):
    """한 밝기(0·1)에서 창 끝에 닿지 않은 네모꼴 조각들 [(상자, 안에 든 글자 자리)]. 종이의 잡티를 타고 바깥과 이어진 칸은 가는
    이음을 끊고 다시 본다 (이미 찾은 칸의 한 조각은 세지 않는다)."""
    height, width = side.shape
    found = []
    for mask in (side, cv2.morphologyEx(side, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if (min(w, h) < _MIN_CELL_SIDE or x == 0 or y == 0 or x + w == width or y + h == height
                    or area < _MIN_GROUND_SHARE * _MIN_RECT_SHARE * w * h):
                continue
            ground = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            outline = max(cv2.findContours(ground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            filled, convex = np.zeros_like(ground), np.zeros_like(ground)
            cv2.drawContours(filled, [outline], -1, 1, cv2.FILLED)
            cv2.drawContours(convex, [cv2.convexHull(outline)], -1, 1, cv2.FILLED)
            full = int(filled.sum())
            if (full < _MIN_RECT_SHARE * w * h or full < _MIN_CONVEX_SHARE * int(convex.sum())
                    or area < _MIN_GROUND_SHARE * full):
                continue
            box = (x, y, x + w, y + h)
            if not any(_holds(other, box) for other, _ in found):
                found.append((box, (filled > 0) & (side[y:y + h, x:x + w] == 0)))
    return found


def _holds(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _holds_words(marks):
    """글자 자리(marks)에 두 글자 이상이 들었는가."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    parts = [stats[i] for i in range(1, count) if stats[i][4] >= _MIN_MARK_AREA]
    if not parts:
        return False
    w = max(p[0] + p[2] for p in parts) - min(p[0] for p in parts)
    h = max(p[1] + p[3] for p in parts) - min(p[1] for p in parts)
    return (max(w, h) >= _MIN_TEXT_ASPECT * min(w, h)
            or max(max(p[2] / w, p[3] / h) for p in parts) <= _MAX_STROKE_SHARE)


def find_cells(gray, box):
    """(글 상자에 나란히 든 칸들의 상자, 칸이 놓인 방향) — 상자는 쪽 좌표로 왼쪽이나 위쪽부터, 방향은 0이면 옆으로 1이면 아래로.
    둘 이상의 칸으로 나뉜 상자가 아니면 빈 목록."""
    height, width = gray.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    reach = min(x2 - x1, y2 - y1)
    if reach < _MIN_CELL_SIDE:
        return [], 0
    left, top = max(0, x1 - reach), max(0, y1 - reach)
    view = gray[top:y2 + reach, left:x2 + reach]
    level, _ = cv2.threshold(gray[y1:y2, x1:x2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light = (view > level).astype(np.uint8)
    shapes = [(shape, marks, tone) for tone, side in ((1, light), (0, 1 - light)) for shape, marks in _shapes(side)]
    area = (x1 - left, y1 - top, x2 - left, y2 - top)
    for axis in (0, 1):
        cells = _row_of_cells(light, shapes, area, axis)
        if cells:
            return [(a + left, b + top, c + left, d + top) for a, b, c, d in cells], axis
    return [], 0


def _spans(shape, axis):
    """상자가 축을 따라 차지한 범위와 축을 가로질러 차지한 범위."""
    return (shape[axis], shape[axis + 2]), (shape[1 - axis], shape[3 - axis])


def _row_of_cells(light, shapes, area, axis):
    """축(0: 옆으로, 1: 아래로)을 따라 글 상자를 빠짐없이 나누는 칸들 — 조건을 하나라도 못 지키면 빈 목록."""
    (start, end), (low, high) = _spans(area, axis)
    row = []
    for shape, marks, tone in shapes:
        (a, b), (c, d) = _spans(shape, axis)
        if (min(d, high) - max(c, low) >= _MIN_CROSS_COVER * (high - low) and d - c <= _MAX_CROSS_RATIO * (high - low)
                and min(b, end) - max(a, start) >= _MIN_ALONG_COVER * (b - a)):
            row.append((shape, _holds_words(marks), tone))
    # 글이 든 칸을 품은 것은 바깥 테두리이고, 글이 든 칸 안의 빈 네모는 획으로 둘러싸인 글자 속이다
    row = [cell for cell in row if not any(other is not cell and other[1] and (
        _holds(cell[0], other[0]) or (not cell[1] and _holds(other[0], cell[0]))) for other in row)]
    row.sort(key=lambda cell: cell[0][axis])
    if len(row) < 2 or not all(worded for _, worded, _ in row):
        return []
    along, across = zip(*(_spans(shape, axis) for shape, _, _ in row))
    lows, highs = zip(*across)
    tallest = max(d - c for c, d in across)
    if (max(max(lows) - min(lows), max(highs) - min(highs)) > _ALIGN_TOLERANCE * tallest
            or max(along[0][0] - start, end - along[-1][1]) > _MAX_END_RATIO * tallest):
        return []
    cells = [row[0][0]]
    for (before, _, tone), (after, _, next_tone) in zip(row, row[1:]):
        gap = after[axis] - before[axis + 2]
        if gap < 0 or (tone == next_tone and gap < max(_MIN_WALL_WIDTH, _MIN_WALL_RATIO * tallest)):
            return []
        if gap > _MAX_WALL_RATIO * tallest:
            between = _cell_between(light, before, after, axis, 1 - tone) if tone == next_tone else None
            if between is None:
                return []
            cells.append(between)
        cells.append(after)
    return cells


def _cell_between(light, before, after, axis, tone):
    """바탕 밝기가 같은 두 칸(before, after) 사이에 반대 밝기(tone)로 칠한 칸의 상자 (그런 칸이 아니면 None) — 두 칸의 테두리가 이 칸의
    끝이라 저 혼자서는 닫힌 모양으로 잡히지 않는다."""
    (_, start), (low, high) = _spans(before, axis)
    (end, _), (other_low, other_high) = _spans(after, axis)
    low, high = max(low, other_low), min(high, other_high)
    patch = light[low:high, start:end] if axis == 0 else light[start:end, low:high]
    ground = (patch == tone).mean(axis=axis)
    solid = ground >= _SOLID_EDGE
    edges = np.flatnonzero(solid[:-2] & solid[1:-1] & solid[2:])
    if not len(edges) or ground.mean() < _MIN_BETWEEN_TONE or not _holds_words(patch != tone):
        return None
    start, end = start + int(edges[0]), start + int(edges[-1]) + 3
    if end - start < _MIN_BETWEEN_LENGTH * (high - low):
        return None
    return (start, low, end, high) if axis == 0 else (low, start, high, end)


def split_partitioned_texts(text_items, batch_images_rgb, bubbles_by_page, scores_by_page):
    """칸막이로 나뉜 상자에 든 글자 상자를 칸마다의 상자로 바꾼 목록. 칸은 저마다 말풍선이 되어 쪽별 말풍선과 점수 목록에 들고, 칸들을
    하나로 잡은 말풍선은 빠진다 — 지우기와 식자가 제 칸을 넘지 않는다. 한 말풍선의 글자 상자들은 한데 모아 재고, 이미 한 칸에만 든
    상자는 그대로 둔다."""
    grays, groups = {}, {}
    for number, item in enumerate(text_items):
        bubble = assign_bubble(item["box"], bubbles_by_page[item["page_idx"]])
        groups.setdefault((item["page_idx"], bubble, number if bubble is None else None), []).append(number)
    pieces, found = {}, {}
    for (page, bubble, _), members in groups.items():
        if page not in grays:
            grays[page] = cv2.cvtColor(batch_images_rgb[page], cv2.COLOR_RGB2GRAY)
        boxes = np.asarray([text_items[i]["box"][:4] for i in members], dtype=np.float32)
        cells, axis = find_cells(grays[page], [*boxes[:, :2].min(0), *boxes[:, 2:].max(0)])
        if not cells:
            continue
        pieces.update((i, _pieces(text_items[i], cells, axis)) for i in members)
        found.setdefault(page, []).append((bubble, _framed(cells, axis)))
    for page, rows in found.items():
        gone = {bubble for bubble, _ in rows}
        kept = [(box, score) for i, (box, score) in enumerate(zip(bubbles_by_page[page], scores_by_page[page])) if i not in gone]
        for _, cells in rows:
            fresh = [cell for cell in cells if not any(overlap_of_smaller(cell, box) > 0.5 for box, _ in kept)]
            kept.extend((np.array(cell, dtype=int), 1.0) for cell in fresh)
        bubbles_by_page[page][:], scores_by_page[page][:] = [box for box, _ in kept], [score for _, score in kept]
    return [piece for i, item in enumerate(text_items) for piece in pieces.get(i, [item])]


def _pieces(item, cells, axis):
    """글자 상자를 칸마다 자른 항목들 — 칸막이를 따라서는 칸에 맞추고, 상자가 놓인 방향으로는 걸친 칸을 끝까지 담는다. 한 칸에만 든
    상자는 그대로 돌려준다."""
    box = np.asarray(item["box"][:4], dtype=np.float32)
    parts = []
    for cell in cells:
        if min(box[axis + 2], cell[axis + 2]) - max(box[axis], cell[axis]) < _MIN_CELL_SIDE:
            continue
        inner = np.array(cell, dtype=np.float32) + (_EDGE_BLUR, _EDGE_BLUR, -_EDGE_BLUR, -_EDGE_BLUR)
        part = np.concatenate([np.maximum(box[:2], inner[:2]), np.minimum(box[2:], inner[2:])]).astype(np.float32)
        part[[axis, axis + 2]] = inner[[axis, axis + 2]]
        parts.append({**item, "box": part})
    return parts if len(parts) > 1 else [item]


def _framed(cells, axis):
    """칸마다 테두리를 조금 담은 상자 — 이웃 칸과는 칸막이 가운데에서 나눈다."""
    result = [[max(0, cell[0] - _EDGE_BLUR), max(0, cell[1] - _EDGE_BLUR), cell[2] + _EDGE_BLUR, cell[3] + _EDGE_BLUR]
              for cell in cells]
    for i, (before, after) in enumerate(zip(cells, cells[1:])):
        middle = (before[axis + 2] + after[axis]) // 2
        result[i][axis + 2] = min(result[i][axis + 2], middle)
        result[i + 1][axis] = max(result[i + 1][axis], middle)
    return result
