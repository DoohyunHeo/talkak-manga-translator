"""한 상자로 잡힌 가로 한 줄에서 서로 멀리 떨어진 글을 가른다.

채팅 화면의 이름과 댓글, 표의 칸처럼 한 줄에 놓였을 뿐 따로인 글이 한 상자로 잡히면 한 문장으로 번역되어 한 덩어리로
식자된다. 글자를 읽기 전에 상자를 갈라 두면 조각마다 따로 읽고 번역해 제자리에 놓는다. 조각에는 줄 전체의 상자를 남겨
(line_box) 크기를 줄 전체에서 재게 한다 — 좁은 조각만으로는 작게 재진다. 글씨체와 굵기는 조각마다 따로 재고, 같은 줄에서 눈에 띄게
작은 글씨로 쓴 조각은 그만큼 작게 쓴다.
"""
import re
from typing import NamedTuple

import cv2
import numpy as np

from src.glyph_metrics import glyph_ink as _glyph_ink
from src.text_filters import numeric_label

MARKS_ONLY = re.compile(r"[\d\s\.\-\+\*/=@#%&:;,!?\(\)\[\]{}<>\"\'`~^|\\/_]+")

# 한 줄 안의 빈칸이 줄 높이(글자 한 자의 크기)보다 넓으면 그 자리에서 가른다 — 낱말 사이 빈칸은 글자 한 자보다 좁다
APART_GAP_RATIO = 1.0
# 가르는 빈칸은 그 줄의 다른 빈칸보다 이 배 넘게 넓어야 한다 — 글자 사이를 고르게 벌려 쓴 제목·해설은 가르지 않는다
APART_GAP_LEAD = 2.0
# 가른 조각은 잉크 폭이 줄 높이의 이 배 이상이어야 한다 — 떨어져 찍힌 부호와 상자 끝에 걸린 그림 조각은 곁에 붙여 둔다
PIECE_MIN_WIDTH_RATIO = 1.5
# 빈칸 바로 앞 잉크의 높이가 줄 높이의 이 배보다 낮으면 쉼표·마침표 뒤의 빈자리로 보고 가르지 않는다
MARK_MAX_HEIGHT_RATIO = 0.5
# 줄 높이는 잉크가 가장 짙은 가로줄의 이 비율 이상인 가로줄들로 잰다 — 바탕 무늬의 점과 삐져나온 획은 세지 않는다
_LINE_DENSITY_SHARE = 0.2
# 빈칸 자리의 화소 가운데 글자 쪽 밝기인 것이 이 비율을 넘으면 빈칸이 아니다 — 글자 조각을 못 찾아 비어 보이는 자리
_GAP_MAX_INK_SHARE = 0.01
_GLYPH_MIN_WIDTH_RATIO = 0.25
# 조각의 판독에 든 글자(문자·숫자)가 이보다 적으면 가르지 않고 한 줄로 다시 읽는다 — 짧은 조각은 뒤 단계에서 글로 치지 않고
# 빠지는 일이 있고, 그러면 곁의 조각을 지울 때 함께 지워진 채 번역은 얹히지 않는다. 숫자 표기는 따로 두어 번역에서 뺀다
PIECE_MIN_LETTERS = 3
_PIECE_MARGIN_RATIO = 0.06
# 조각의 글자 높이가 같은 줄에서 가장 큰 조각의 이 배보다 낮으면 더 작은 글씨로 쓴 조각이다
PIECE_SMALL_RATIO = 0.8
# 조각의 글자 높이로 삼는 글자 조각 높이의 순위(낮은 쪽부터의 비율) — 덧말이 붙어 높게 재진 글자 조각 몇은 넘긴다
_TALL_GLYPH_RANK = 0.8


def _lone_piece(text):
    """따로 번역할 만한 조각이 못 되는 판독인가."""
    if numeric_label(text):
        return False
    return sum(ch.isalnum() for ch in text) < PIECE_MIN_LETTERS or not any(ch.isalpha() for ch in text)
_MIN_LINE_HEIGHT = 8

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
MIN_LINE_HEIGHT = _MIN_LINE_HEIGHT


def _runs(flags):
    """참인 칸이 이어진 구간 [(시작, 끝)] — 끝은 포함하지 않는다."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


# 다른 모듈도 쓰는 기존 계산을 정식 이름으로 노출한다.
runs = _runs


def _ink_height(ink, start, end):
    rows = np.flatnonzero(ink[:, start:end].any(axis=1))
    return rows[-1] - rows[0] + 1


def _is_glyph(ink, column, line):
    """부호가 아닌 글자 조각인가 — 느낌표·쉼표·점 곁의 빈자리는 낱말 사이 빈칸으로 치지 않는다."""
    return (column[1] - column[0] >= _GLYPH_MIN_WIDTH_RATIO * line
            and _ink_height(ink, *column) >= MARK_MAX_HEIGHT_RATIO * line)


def apart_spans(gray):
    """가로 한 줄에 떨어져 놓인 두 글의 잉크 가로 구간 [(시작, 끝), (시작, 끝)] — 가를 데가 없으면 빈 목록."""
    return _apart(gray)[0]


def _apart(gray):
    """(apart_spans의 구간 목록, 줄 높이, 줄의 글자 가운데 높이, 조각마다의 _piece_shapes) — 줄 높이는 잉크가 짙은
    가로줄들의 높이."""
    measured = _measure_line(gray)
    if not measured:
        return [], 0, 0, []
    ink, top, bottom = measured
    spans = _line_spans(gray, ink, top, bottom)
    return spans, bottom - top, (top + bottom) / 2, _piece_shapes(ink, spans, top, bottom)


def _measure_line(gray):
    if gray.shape[0] < _MIN_LINE_HEIGHT:
        return
    ink, _ = _glyph_ink(gray)
    if ink is None:
        return
    density = (ink > 0).sum(axis=1)
    rows = _runs(density >= _LINE_DENSITY_SHARE * density.max())
    if len(rows) != 1:
        return
    top, bottom = rows[0]
    if bottom - top >= _MIN_LINE_HEIGHT:
        return ink, top, bottom


def _tall_height(ink, columns):
    heights = sorted(_ink_height(ink, *column) for column in columns)
    return heights[int(_TALL_GLYPH_RANK * (len(heights) - 1))]


def _piece_shapes(ink, spans, top, bottom):
    """조각마다 (같은 줄의 가장 큰 조각에 견준 글자 크기 비, 글자 가운데 높이). 글자 높이는 짙은 가로줄들의 높이와 글자
    조각의 높이 두 가지로 재서, 둘 다 PIECE_SMALL_RATIO보다 낮은 조각만 작은 글씨로 본다 — 가나만 든 조각은 짙은 가로줄이
    낮게, 덧말이 붙은 조각은 글자 조각이 높게 재진다. 작은 글씨가 아닌 조각의 비는 1, 가운데 높이는 줄의 것."""
    bands, talls = [], []
    for start, end in spans:
        piece = ink[:, start:end] > 0
        density = piece.sum(axis=1)
        bands.append(max(_runs(density >= _LINE_DENSITY_SHARE * density.max()), key=lambda run: run[1] - run[0]))
        talls.append(_tall_height(piece, _runs(piece.any(axis=0))))
    shapes = []
    for (first, last), tall in zip(bands, talls):
        ratio = max((last - first) / max(b - a for a, b in bands), tall / max(talls))
        shapes.append((ratio, (first + last) / 2) if ratio < PIECE_SMALL_RATIO else (1.0, (top + bottom) / 2))
    return shapes


def _line_spans(gray, ink, top, bottom):
    line = bottom - top
    columns = _runs(ink.any(axis=0))
    # 좁은 끝 조각(상자 끝에 걸린 그림, 떨어져 찍힌 부호)은 빈칸을 재는 데서 뺀다
    while len(columns) > 1 and columns[0][1] - columns[0][0] < 0.5 * line and columns[1][0] - columns[0][1] > 0.5 * line:
        columns = columns[1:]
    gaps = [start - before_end for (_, before_end), (start, _) in zip(columns, columns[1:])]
    if not gaps:
        return []
    at = int(np.argmax(gaps))
    widest = gaps[at]
    others = [gap for i, gap in enumerate(gaps) if i != at and _is_glyph(ink, columns[i], line)
              and _is_glyph(ink, columns[i + 1], line)]
    if widest <= APART_GAP_RATIO * line or widest < APART_GAP_LEAD * max(others, default=0):
        return []
    left, right = (columns[0][0], columns[at][1]), (columns[at + 1][0], columns[-1][1])
    if min(left[1] - left[0], right[1] - right[0]) < PIECE_MIN_WIDTH_RATIO * line:
        return []
    if _ink_height(ink, *columns[at]) < MARK_MAX_HEIGHT_RATIO * line:
        return []
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    glyph_side = dark if dark[ink > 0].mean() > 127 else 255 - dark
    if (glyph_side[top:bottom, left[1]:right[0]] > 0).mean() > _GAP_MAX_INK_SHARE:
        return []
    return [left, right]

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
line_spans = _line_spans


def _tone_ink(gray, polarity):
    """망점 위에 놓인 글은 짙은 획만 남기고 양옆에 걸린 그림을 뺀다."""
    strength = gray if polarity == "light" else 255 - gray
    _, labels, stats, _ = cv2.connectedComponentsWithStats((strength >= 200).astype(np.uint8))
    inside = (stats[:, 0] > 0) & (stats[:, 0] + stats[:, 2] < gray.shape[1])
    inside &= stats[:, 4] >= max(12, 0.0004 * gray.size)
    return inside[labels].astype(np.uint8) * 255


class TextSlot(NamedTuple):
    box: tuple
    row: int
    mask: np.ndarray


def separate_slots(rgb, element):
    """기존 줄 안에서 높이 차이와 독립된 빈칸을 잰다. 줄이 없으면 한 줄만 검사한다."""
    look = element.look or {}
    rows = look.get("rows") or [element.text_box]
    slots, heights = [], []
    for i, row in enumerate(rows):
        x, y, right, bottom = map(int, row)
        if (not (0 <= x < right <= rgb.shape[1] and 0 <= y < bottom <= rgb.shape[0])
                or right - x <= bottom - y or (i and rows[i-1][3] > y)):
            return
        gray = cv2.cvtColor(rgb[y:bottom, x:right], cv2.COLOR_RGB2GRAY)
        if look.get("basis") == "tone" and look.get("polarity") in ("light", "dark"):
            gray = _tone_ink(gray, look["polarity"])
        measured = _measure_line(gray)
        if not measured:
            return
        ink, top, end = measured
        columns = _runs(ink.any(axis=0))
        heights.append((end - top, _tall_height(ink, columns)))
        spans = _line_spans(gray, ink, top, end)
        gaps = [b - a for (_, a), (b, _) in zip(columns, columns[1:]) if b - a > APART_GAP_RATIO * (end - top)]
        if len(gaps) != int(bool(spans)):
            return
        if not spans:
            spans = [(columns[0][0], columns[-1][1])]
        for (a, b), (scale, mid) in zip(spans, _piece_shapes(ink, spans, top, end)):
            half = scale * (end - top) / 2
            start, stop = round(mid - half), round(mid + half)
            if start < 0 or stop > bottom - y or stop - start < _MIN_LINE_HEIGHT:
                return
            box = x + a, y + start, x + b, y + stop
            slots.append(TextSlot(box, i, ink[start:stop, a:b]))
    if len(slots) > len(rows) or any(
            h < PIECE_SMALL_RATIO * other and tall < PIECE_SMALL_RATIO * other_tall
            for h, tall in heights for other, other_tall in heights):
        return slots


def _in_bubble(box, bubbles):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in bubbles)


def piece_boxes(box, spans, left, width):
    """조각마다의 상자 — 좌우 모두 글자 끝에서 원래 상자의 바깥 여백 가운데 좁은 쪽만큼만 두되 줄 높이의
    _PIECE_MARGIN_RATIO배를 넘기지 않는다 (조각이 제 글자 자리에서 시작한다). left는 조각 자리(spans)를 잰 그림의 왼쪽 끝 x,
    width는 그 그림의 폭."""
    margin = max(1, min(spans[0][0], width - spans[-1][1], round(_PIECE_MARGIN_RATIO * (box[3] - box[1]))))
    pieces = []
    for index, (start, end) in enumerate(spans):
        piece = np.array(box, dtype=np.float32)
        piece[0] = left + (start - margin if index == 0 else max(start - margin, (spans[index - 1][1] + start) / 2))
        piece[2] = left + (end + margin if index == len(spans) - 1 else min(end + margin, (end + spans[index + 1][0]) / 2))
        pieces.append(piece)
    return pieces


def split_apart_texts(text_items, batch_images_rgb, bubbles_by_page):
    """말풍선 밖 글자 상자 가운데 멀리 떨어진 조각이 든 가로 한 줄을 조각별 상자로 바꾼 목록."""
    result = []
    for item in text_items:
        image = batch_images_rgb[item["page_idx"]]
        x1, y1, x2, y2 = (int(v) for v in item["box"][:4])
        x1, y1 = max(0, x1), max(0, y1)
        crop = image[y1:y2, x1:x2]
        spans = []
        if crop.size and not _in_bubble(item["box"], bubbles_by_page[item["page_idx"]]):
            spans, line, middle, shapes = _apart(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
            if not spans and item.get("class_name") == "free_text":
                item = {**item, "check_labels": True}
        if not spans:
            result.append(item)
            continue
        box = np.asarray(item["box"], dtype=np.float32)
        for piece, (scale, own_middle) in zip(piece_boxes(box, spans, x1, crop.shape[1]), shapes):
            result.append({**item, "box": piece, "line_box": box.copy(), "line_ink": float(line),
                           "line_mid": float(y1 + middle), "piece_scale": float(scale), "piece_mid": float(y1 + own_middle)})
    return result


PIECE_KEYS = ("line_box", "line_ink", "line_mid", "piece_scale", "piece_mid", "marks_only", "crop")


def rejoin_broken_lines(text_items, read_items):
    """(남길 판독 항목, 한 줄로 다시 읽을 상자 항목) — 갈라 읽은 줄 가운데 조각이 판독에서 빠졌거나, 판독이 미덥지 않거나,
    글자가 PIECE_MIN_LETTERS자보다 적은 조각이 든 줄은 조각을 버리고 줄 전체를 한 글로 되돌린다. 숫자·부호뿐이라 판독에서
    빠진 조각(marks_only)은 원문 그대로 둘 글이므로 빠진 조각으로 세지 않는다."""
    def line_of(page_idx, line_box):
        return page_idx, tuple(round(float(v), 2) for v in line_box[:4])

    lines = {}
    for item in text_items:
        if item.get("line_box") is not None:
            lines.setdefault(line_of(item["page_idx"], item["line_box"]), []).append(item)
    read = {}
    for entry in read_items:
        if entry["element"].line_box:
            read.setdefault(line_of(entry["page_idx"], entry["element"].line_box), []).append(entry["element"])
    broken = {line for line, pieces in lines.items()
              if len(read.get(line, ())) < len(pieces) - sum(bool(item.get("marks_only")) for item in pieces)
              or any(element.unsure_reading or _lone_piece(element.original_text or "") for element in read.get(line, ()))}
    kept = [entry for entry in read_items
            if not entry["element"].line_box or line_of(entry["page_idx"], entry["element"].line_box) not in broken]
    whole = [{key: value for key, value in {**lines[line][0], "box": lines[line][0]["line_box"]}.items()
              if key not in PIECE_KEYS} for line in sorted(broken)]
    return kept, whole
