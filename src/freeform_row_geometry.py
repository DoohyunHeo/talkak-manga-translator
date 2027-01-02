"""원고 행 영역에서 경계에 닿지 않는 획과 독립 기호 자리를 찾고, 읽은 줄의 상자를 실제로 지운 글자에 맞춘다."""
import math
from itertools import pairwise

import cv2
import numpy as np

from src.apart_texts import TextSlot, MIN_LINE_HEIGHT as _MIN_LINE_HEIGHT, runs as _runs, text_cells
from src.glyph_metrics import ink_mask


def _stacked_slots(page, x, y, right, bottom, *, _reads_across):
    """이미지에서 행 상자와 기호 목록을 읽고, 조건을 넘지 못하면 None을 돌려준다."""
    if not (0 <= x < right <= page.image_rgb.shape[1] and 0 <= y < bottom <= page.image_rgb.shape[0]):
        return
    # 옆 그림이나 아래 상자에 걸친 획은 줄을 잇지 않도록 뺀다.
    ink = ink_mask(cv2.cvtColor(page.image_rgb[y:bottom, x:right], cv2.COLOR_RGB2GRAY))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    a, t, w, h, _ = stats.T
    inside = (a > 0) & (a + w < right - x) & (t > 0) & (t + h < bottom - y)
    ink[~inside[labels]] = 0
    slots, marks = [], []
    for top, stop in _runs(ink.any(axis=1)):
        if stop - top < _MIN_LINE_HEIGHT:
            return
        start, last = np.flatnonzero(ink[top:stop].any(axis=0))[[0, -1]]
        left, end = int(start), int(last) + 1
        box = x + left, y + top, x + end, y + stop
        if _reads_across((0, 0, stop - top, end - left), 0):
            return
        if not _reads_across(box, 0):
            marks.append(len(slots))
        slots.append(TextSlot(box, len(slots), ink[top:stop, left:end]))
    return slots, marks

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
stacked_slots = _stacked_slots


_WRITTEN_MIN = 24        # 원고와 지운 그림의 밝기 차가 이보다 작으면 지운 글자가 아니다
_WRITTEN_SHARE = 0.35    # 그 줄에서 가장 크게 바뀐 화소들의 이 비율보다 적게 바뀐 화소도 세지 않는다 (written_row)
_WRITTEN_BLUR = 0.05     # 스크린톤 점이 글자로 세지지 않게 흐리는 폭 (줄 높이의 배)
_COLUMN_INK = 0.1        # 세로줄에서 글자로 볼 최소 높이 (줄 높이의 배)
_RULE_LENGTH = 2.0       # 줄의 위아래 가장자리에서 이보다 길게 이어진 가로획은 밑줄이다 (줄 높이의 배)
_RULE_BAND = 0.25        # 밑줄이 들어 있는 가장자리 (줄 높이의 배)
_GLYPH_GAP = 0.3         # 이보다 좁은 틈은 한 글자 안이나 이웃한 글자 사이다 (줄 높이의 배)
_STRAY_GAP = 2.0         # 글자들 사이의 가장 넓은 틈보다 이 배 넘게 떨어진 끝 조각은 글이 아니다
_FULL_CELL = 0.9         # 글자 한 칸이 차지하는 최소 폭 (줄 높이의 배)
_CUT_PX = 2              # 줄의 끝이 글 상자의 끝에서 이 안이면, 글자가 아니라 상자에서 끊긴 끝이다
_CUT_REACH = 1.5         # 글 상자의 끝에 걸려 줄 상자에서 빠진 글자를 찾을 거리 (줄 높이의 배)
_STRIP_MARGIN = 0.15     # 줄 위아래로 뻗은 그림 선을 가리려고 함께 보는 여백 (줄 높이의 배)
_BODY_INK = 0.15         # 글자가 짙은 가로줄의 이 비율보다 옅은 위아래 가로줄은 글자 높이에 넣지 않는다


def _upright_strip(image, row, left, width, margin):
    """기울기를 편 줄 그림 — 왼쪽 끝은 쪽 좌표 left, 높이는 줄 높이와 위아래 여백(margin)."""
    (x1, y1, x2, y2), height, slope = row["box"], row["height"], row["slope"]
    top = (y1 + y2 - height) / 2 - margin
    level = np.array([[1.0, 0.0, -left], [-slope, 1.0, slope * (x1 + x2) / 2 - top]])
    strip = cv2.warpAffine(image, level, (width, max(1, round(height)) + 2 * margin), borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(strip.astype(np.float32), (0, 0), max(0.6, _WRITTEN_BLUR * height))


def _without_rules(mask, height, margin):
    """위아래 가장자리의 밑줄을 뺀 글자 화소 — mask는 위아래에 여백(margin)이 붙은 줄 그림(_upright_strip)."""
    rules = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, math.ceil(_RULE_LENGTH * height)), np.uint8))
    edge = margin + math.ceil(_RULE_BAND * height)
    rules[edge:-edge] = 0
    return mask & (rules == 0)


def _left_letters(before, after, ink):
    """원고에서 글자색이고 줄 위아래로 뻗지 않은 획의 화소 — 지우다 남은 글자도 든다. 줄 밖까지 이어진 획은 뒤의 그림이다."""
    letters, ground = (np.median(image[ink], axis=0) for image in (before, after))
    near = np.abs(before - letters).max(axis=2) < np.abs(before - ground).max(axis=2)
    _, labels = cv2.connectedComponents(near.astype(np.uint8))
    return near & ~np.isin(labels, np.union1d(labels[0], labels[-1]))


def _without_strays(parts, room, height, cut_left, cut_right):
    """글자가 모두 들어가는 폭(room)이 되는 쪽만 남긴 조각들 — 상자에서 끊긴 쪽의 끝에 다른 틈보다 훨씬 멀리 떨어져 붙은 조각은
    뒤의 그림이 함께 바뀐 것이다."""
    gaps = [after[0] - before[1] for before, after in pairwise(parts)]
    for at in sorted(range(len(gaps)), key=gaps.__getitem__, reverse=True):
        for kept, inner, cut in ((parts[:at + 1], gaps[:at], cut_right), (parts[at + 1:], gaps[at + 1:], cut_left)):
            if (cut and gaps[at] >= max(height, _STRAY_GAP * max(inner, default=0))
                    and kept[-1][1] - kept[0][0] >= room):
                return kept
    return parts


def written_row(source, erased, row, box, others=()):
    """읽은 줄(TextElement.read_rows)의 상자를 실제로 지운 글자 — 원고(source)와 지운 그림(erased)이 다른 자리 — 에 맞춘 줄.

    줄의 상자에는 글자에 이어진 뒤의 그림이 함께 잡히거나 글 상자(box)에서 끊긴 글자가 빠진다. 끝이 글 상자에서 끊겼으면 지운
    글자의 끝으로 바꾸고, 빈 바탕을 두고 끝났으면 그 안쪽에 글자가 남아 있는 동안은 그대로 두되 글 상자의 끝에 걸려 빠진 글자가
    가까이 있으면 거기까지 넓힌다. 다른 글의 상자(others)에 든 자리는 보지 않는다. 지운 글자가 없으면 받은 줄 그대로 돌려준다."""
    (x1, y1, x2, y2), height, slope = row["box"], row["height"], row["slope"]
    side, margin = math.ceil((_CUT_REACH + 1) * height), math.ceil(_STRIP_MARGIN * height)
    left = max(0, int(x1) - side)
    width = min(source.shape[1], int(x2) + side + 1) - left
    start, stop = round(x1) - left, round(x2) - left
    if stop <= start or width <= 0:
        return row
    before, after = (_upright_strip(image, row, left, width, margin) for image in (source, erased))
    change = np.abs(before - after).max(axis=2)
    body = np.zeros(change.shape, bool)
    body[margin:-margin] = True
    # 반투명한 글자는 바탕의 밝기에 따라 바뀐 폭이 한 줄 안에서도 다르므로, 줄 높이만큼의 둘레에서 가장 크게 바뀐 화소와도 견준다
    around = cv2.dilate(change[margin:-margin].max(axis=0)[None], np.ones((1, 2 * round(height) + 1), np.uint8))[0]
    strong = np.minimum(around, np.percentile(change[margin:-margin, start:stop], 97))
    ink = body & (change > np.maximum(_WRITTEN_MIN, _WRITTEN_SHARE * strong))
    ink = _without_rules(ink, height, margin)
    least = max(2, _COLUMN_INK * height)
    columns = ink.sum(axis=0) >= least
    for a, t, c, b in others:
        if min(b, y2) > max(t, y1):
            if c <= (x1 + x2) / 2:
                columns[:max(0, min(round(c) - left, start))] = False
            elif a >= (x1 + x2) / 2:
                columns[max(int(a) - left, stop):] = False
    parts = []
    for a, c in _runs(columns):
        if parts and a - parts[-1][1] <= _GLYPH_GAP * height:
            parts[-1] = (parts[-1][0], c)
        else:
            parts.append((a, c))
    inside = [(a, c) for a, c in parts if min(c, stop) > max(a, start)]
    if not inside:
        return row
    cut_left, cut_right = x1 - box[0] <= _CUT_PX, box[2] - x2 <= _CUT_PX
    inside = _without_strays(inside, _FULL_CELL * height * text_cells(row["text"]), height, cut_left, cut_right)
    first, last = inside[0][0], inside[-1][1]
    lettered = _without_rules(_left_letters(before, after, ink), height, margin).sum(axis=0) >= least
    bleed = math.ceil(_WRITTEN_BLUR * height) + 1  # 획의 가장자리가 흐려져 번진 폭은 남은 글자가 아니다
    edges, near = (round(box[0]) - left, round(box[2]) - left), _CUT_REACH * height
    if not cut_left:
        first = next((a for a, c in parts if a < edges[0] < c <= start and start - c <= near),
                     start if first < start or lettered[start:max(start, first - bleed)].any() else first)
    if not cut_right:
        last = next((c for a, c in parts if stop <= a < edges[1] < c and a - stop <= near),
                    stop if last > stop or lettered[last + bleed:stop].any() else last)
    bands = ink[margin:-margin, first:last].mean(axis=1)
    bands = np.flatnonzero(bands >= _BODY_INK * max(np.percentile(bands, 90), 1e-6))
    top, tall = float(bands[0]), float(bands[-1] + 1 - bands[0])
    ends = float(left + first), float(left + last)
    middle = (y1 + y2 - height) / 2 + top + tall / 2 + slope * (sum(ends) - x1 - x2) / 2
    reach = (tall + abs(slope) * (ends[1] - ends[0])) / 2
    return {**row, "box": [ends[0], middle - reach, ends[1], middle + reach], "height": tall}
