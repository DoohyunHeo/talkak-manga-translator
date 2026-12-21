"""원고 행 영역에서 경계에 닿지 않는 획과 독립 기호 자리를 찾는다."""

import cv2
import numpy as np

from src.apart_texts import TextSlot, MIN_LINE_HEIGHT as _MIN_LINE_HEIGHT, runs as _runs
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
