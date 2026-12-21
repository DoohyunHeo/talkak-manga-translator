"""식자와 번역이 함께 쓰는 숫자 행의 원문 슬롯 계산."""

from itertools import pairwise
import re
import unicodedata

import cv2

from src import config
from src.apart_texts import separate_slots
from src.item_lines import char_width as _char_width, row_starts as _row_starts
from src.text_filters import numeric_label
from src.text_layout import reads_across as _reads_across

_TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)|\d+|[a-zA-Z]+")


def _source_parts(source, slots):
    """행마다 글자 높이로 나눈 폭에 원문 누적 폭을 맞춘다. 기존 구분·숫자·영문을 자르지 않는다."""
    compact = "".join(source.split())
    if not compact or "\r" in source:
        return
    boxes = [(0, 0, (r-x)/(b-y), 1) for x, y, r, b in (slot.box for slot in slots)]
    starts = _row_starts(compact, boxes)
    parts = [compact[a:b] for a, b in pairwise([*starts, len(compact)])]
    if len(source.split()) == len(slots) and parts != source.split():
        return
    normalized = unicodedata.normalize("NFKC", compact)
    if len(normalized) != len(compact) or any(
            m.start() < c < m.end() for m in _TOKEN.finditer(normalized) for c in starts):
        return
    if "\n" in source and source.splitlines() != [
            "".join(p for p, s in zip(parts, slots) if s.row == i) for i in range(slots[-1].row + 1)]:
        return
    for part, (_, _, width, _) in zip(parts, boxes):
        if not part or width < sum(map(_char_width, part)) - 1:
            return
    return parts


def numeric_parts(rgb, element):
    """지우기 전에는 원고 명암으로 행을 찾고, 독립된 숫자 자리가 확인된 글만 나눈다."""
    from src.font_attributes import text_rows
    from src.glyph_metrics import ink_mask

    source = element.original_text or ""
    if (rgb is None or element.line_box or element.unsure_reading or element.user_edited
            or element.furigana or abs(element.angle) > config.MIN_ROTATION_ANGLE
            or not _reads_across(element.text_box, element.angle)):
        return
    x, y, r, b = map(int, element.text_box)
    if not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0]):
        return
    gray = cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2GRAY)
    rows = [[x+a, y+t, x+c, y+u] for a, t, c, u in text_rows(ink_mask(gray))]
    looks = [element.look]
    if rows:
        looks.append({"rows": rows})
    looks.extend({"rows": rows, "basis": "tone", "polarity": p} for p in ("light", "dark"))
    for look in looks:
        slots = separate_slots(rgb, element.copy_with(look=look))
        if not slots:
            continue
        parts = _source_parts(source, slots)
        if parts and {numeric_label(part) for part in parts} == {True, False}:
            return parts


# 기존 식자 모듈에도 같은 정규식과 함수를 노출한다.
token_pattern = _TOKEN
source_parts = _source_parts
