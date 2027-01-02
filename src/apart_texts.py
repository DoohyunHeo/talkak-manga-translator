"""한 상자로 잡힌 가로 한 줄에서 서로 멀리 떨어진 글을 가른다.

채팅 화면의 이름과 댓글, 표의 칸처럼 한 줄에 놓였을 뿐 따로인 글이 한 상자로 잡히면 한 문장으로 번역되어 한 덩어리로
식자된다. 글자를 읽기 전에 상자를 갈라 두면 조각마다 따로 읽고 번역해 제자리에 놓는다. 조각에는 줄 전체의 상자를 남겨
(line_box) 크기를 줄 전체에서 재게 한다 — 좁은 조각만으로는 작게 재진다. 글씨체와 굵기는 조각마다 따로 재고, 같은 줄에서 눈에 띄게
작은 글씨로 쓴 조각은 그만큼 작게 쓴다.
"""
import re
import unicodedata
from difflib import SequenceMatcher
from typing import NamedTuple

import cv2
import numpy as np

from src.data_models import letters_of
from src.glyph_metrics import glyph_ink as _glyph_ink
from src.text_filters import JAPANESE, foreign_text, numeric_label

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


def _apart(gray):
    """(가로 한 줄에 떨어져 놓인 두 글의 잉크 가로 구간 [(시작, 끝), (시작, 끝)] — 가를 데가 없으면 빈 목록, 줄 높이, 줄의 글자
    가운데 높이, 조각마다의 _piece_shapes) — 줄 높이는 잉크가 짙은 가로줄들의 높이."""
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
        if look.get("basis") in ("tone", "model"):  # 바탕이 고르지 않은 곳에 놓인, 글자색을 아는 글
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


def _aligned_ink(gray):
    """배경과 잉크의 행별 비율이 가장 뚜렷한 기울기를 찾는다."""
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = np.inf
    mean = binary.mean()
    for angle in range(-15, 16):
        slope = np.tan(np.radians(angle))
        matrix = np.array([[1., 0., 0.], [-slope, 1., slope*w/2+h]])
        view = cv2.warpAffine(binary, matrix, (w, 3*h), flags=cv2.INTER_NEAREST, borderValue=2)
        count = np.maximum(1, (view != 2).sum(1))
        share = (view == 1).sum(1) / count
        score = -np.square((share-mean)*count).sum()
        if score < best:
            best, chosen, tilt = score, view[h:2*h], slope
    count = np.maximum(1, (chosen != 2).sum(1))
    share = (chosen == 1).sum(1) / count
    light = np.median(share[h//3:2*h//3]) < .5
    ink = chosen == int(light)
    density = ink.sum(1)/count
    return ink, density, tilt, light


def _bands(gray):
    ink, density, tilt, light = _aligned_ink(gray)
    result = []
    for top, bottom in runs((density > .035) & (density < .85)):
        h = bottom - top
        if h < 7:
            continue
        strip = ink[top:bottom]
        cols = runs(strip.any(0))
        # 원고 가장자리에 걸린 좁은 그림 조각은 폭에서 뺀다.
        while len(cols) > 1 and cols[0][0] == 0 and cols[0][1] < h and cols[1][0] - cols[0][1] > .4*h:
            cols.pop(0)
        while (len(cols) > 1 and cols[-1][1] == gray.shape[1] and cols[-1][1] - cols[-1][0] < h
               and cols[-1][0] - cols[-2][1] > .5*h):
            cols.pop()
        gaps = sorted(((b-a, a, b) for (_, a), (b, _) in zip(cols, cols[1:])), reverse=True)
        result.append((top, bottom, cols[0][0], cols[-1][1], gaps))
    return result, tilt, ink


_JAPANESE = r"[ぁ-ゖァ-ヺ一-鿿々ー]"
_LATIN = r"[A-Za-z]{5,}"


def _compact(text):
    return "".join(unicodedata.normalize("NFKC", text or "").split())


def _latin_side(text):
    if not re.search("[一-鿿ァ-ヺ]", text):
        return
    for i in (0, 1):
        patterns = [_LATIN, _JAPANESE + "{2,}"]
        if re.fullmatch("".join(patterns[i:] + patterns[:i]), text):
            return i


class Division(NamedTuple):
    kind: str
    latin: int | None
    slope: float
    boxes: list
    polygons: list
    crops: list
    height: int
    gap: int


def _repeated_mark(rgb, box, h, slope):
    """줄 끝의 가는 획과 점이 바로 옆에 같은 간격과 높이로 반복될 때만 상자를 넓힌다."""
    x, y, r, b = box
    left, end = max(x, r-h), min(rgb.shape[1], r+2*h)
    gray = cv2.cvtColor(rgb[y:b, left:end], cv2.COLOR_RGB2GRAY)
    if not gray.size or np.mean(gray < 64) < .8:
        return
    stats = cv2.connectedComponentsWithStats((gray > 105).astype(np.uint8))[2][1:]
    marks = []
    for u, v, w, n, area in stats:
        if not (.45*h <= n <= .8*h and w <= .3*h and n <= area <= n*w):
            continue
        if any(abs(a+c/2-u-w/2) < .15*h and 0 <= t-v-n <= .22*h
               and max(c, d) <= .25*h and size >= 2 for a, t, c, d, size in stats):
            marks.append((left+int(u), int(v), int(w), int(n)))
    for a, t, c, d in marks:
        for u, v, w, n in marks:
            if (a < r <= u and .8*h <= u-a <= 1.6*h and abs(w-c) <= 1 and abs(n-d) <= 1
                    and abs(v-t-slope*(u-a)) <= .15*h and u+w < end):
                box[2] = min(end, u+w+2)
                return


def division(rgb, element, outside):
    """한 축에서 두 구간만 뚜렷할 때 재판독할 원고 조각과 역변환 좌표를 구한다."""
    text = _compact(element.original_text)
    latin = _latin_side(text)
    x, y, r, b = map(int, element.text_box[:4])
    if (element.line_box or element.unsure_reading or min(x, y) < 0 or b-y < 12
            or r > rgb.shape[1] or b > rgb.shape[0] or r-x <= b-y):
        return
    if latin is None and (not outside or r-x < 3*(b-y) or len(text) < 6
                          or re.search("[A-Za-z]", text) or not re.search(_JAPANESE, text)):
        return
    if latin == 0 and re.match(_LATIN + "[がをはにでとのもへ]", text):
        return
    source = rgb[y:b, x:r]
    height, width = source.shape[:2]
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    rows, slope, ink = _bands(gray)
    if len(rows) == 2 and latin is not None:
        kind = "A1"
        gap = rows[1][0] - rows[0][1]
        h = min(q-p for p, q, *_ in rows)
        slots = [(a, p, z, q) for p, q, a, z, _ in rows]
        if gap < max(2, .15*h):
            # 양끝 테두리가 줄 사이를 잇는 경우 중앙부에서 같은 골의 폭만 다시 잰다.

            edge = width // 6
            clear = ink[:, edge:width-edge].mean(axis=1) <= .05
            valley = [(u, v) for u, v in runs(clear) if u <= rows[0][1] and v >= rows[1][0]]
            if not valley:
                return
            u, v = valley[0]
            gap = v - u
            slots = [(*slots[0][:3], u), (slots[1][0], v, *slots[1][2:])]
            if gap < max(2, .15*h) or gap > .5*h:
                return
        if any(q-p < 7 or z-a < 2*(q-p) for a, p, z, q in slots):
            return
    elif len(rows) == 1:
        kind = "A2" if latin is not None else "B"
        top, end, left, right, gaps = rows[0]
        h = end-top
        if not gaps:
            return
        gap, u, v = gaps[0]
        if (gap <= h or min(u-left, right-v) < 2*h
                or any(size*2 > gap for size, a, z in gaps[1:] if a-left >= h and right-z >= h)):
            return
        slots = [(left, top, u, end), (v, top, right, end)]
    else:
        return

    boxes, polygons, crops = [], [], []
    for i, (a, p, z, q) in enumerate(slots):
        pad = min(max(2, round(.2*(q-p))), max(1, gap//2))
        a, z = max(0, a-pad), min(width, z+pad)
        p, q = max(0, p-pad), min(height, q+pad)
        transform = np.array([[1., 0., -a], [-slope, 1., slope*width/2-p]])
        crops.append(cv2.warpAffine(source, transform, (z-a, q-p), borderMode=cv2.BORDER_REPLICATE))
        # 작은 꼬리획은 투영 문턱 아래에 남을 수 있어 반대쪽 여백까지 보존한다.
        if i == latin and kind == "A1":
            a, z = 0, width
            if i == 0:
                p = 0
            else:
                q = height
        polygon = [[x+j, y+round(k+slope*(j-width/2))] for j, k in ((a, p), (z, p), (z, q), (a, q))]
        if i == latin and kind == "A1":
            for j in ((0, 1) if i == 0 else (2, 3)):
                polygon[j][1] = y if i == 0 else b - 1
        polygons.append(polygon)
        boxes.append([x+a, max(y, min(pt[1] for pt in polygon)), x+z, min(b, max(pt[1] for pt in polygon))])
        if boxes[-1][1] >= boxes[-1][3]:
            return
    if kind == "B" and text.endswith("!"):
        _repeated_mark(rgb, boxes[1], h, slope)
    return Division(kind, latin, slope, boxes, polygons, crops, h, gap)


def _peer(first, second):
    """비슷한 크기와 기울기의 이웃 줄에서 같은 열이 비는지 확인한다."""
    a, b = first.boxes
    c, d = second.boxes
    h = first.height
    return (second.kind == "B" and abs(first.slope-second.slope) < .06
            and .75*h <= second.height <= 1.3*h and h < abs(a[1]-c[1]) < 10*h
            and abs(a[0]-c[0]) < 2*h and abs(b[0]-d[0]) < 2*h)


def _verified(element, plan, texts):
    parts = [_compact(t) for t in texts]
    if "".join(parts) != _compact(element.original_text):
        return False
    if plan.latin is not None:
        return (re.fullmatch(_LATIN, parts[plan.latin]) is not None
                and re.fullmatch(_JAPANESE + "{2,}", parts[1-plan.latin]) is not None)
    return (all(len(re.findall(_JAPANESE, part)) >= 3 for part in parts)
            and parts[0][-1].isalnum() and parts[1][0].isalnum())


def _confirmed_boundary(element, plan, first, second):
    """독립된 영문 줄을 두 번 똑같이 읽고 한자 한 자만 다르면 경계만 채택한다."""
    if plan.kind != "A1":
        return
    i = plan.latin
    latin = _compact(first[i])
    source = _compact(element.original_text)
    if not re.fullmatch(_LATIN, latin) or latin != _compact(second[i]):
        return
    rest = source.removeprefix(latin) if i == 0 else source.removesuffix(latin)
    if not re.fullmatch(r"[一-鿿]{3,}", rest):
        return
    readings = [_compact(pair[1-i]) for pair in (first, second)]
    if any(len(s) != len(rest) or not re.fullmatch(r"[一-鿿]+", s) for s in readings):
        return
    if sum(a != b for a, b in zip(rest, readings[1])) != 1:
        return
    # 한자 줄 자체도 두 번 읽은 결과가 한 자리 넘게 흔들리면 경계를 확정하지 않는다.
    if sum(a != b for a, b in zip(*readings)) > 1:
        return
    return rest


def _uncertain(flags, scores, threshold):
    return any(flags) or any(v is not None and v < threshold for v in scores)


def divide_readings(page, read, threshold):
    """구조화한 원문과 조각 판독을 대조해 경계가 확인된 경우만 번역 단위를 바꾼다."""
    if read is None or page.image_rgb is None:
        return
    outside = {id(e) for e in page.freeform_texts}
    plans = []
    for element in page.text_elements():
        if not element.needs_translation or element.user_edited or element.translated_text:
            continue
        plan = division(page.image_rgb, element, id(element) in outside)
        if plan:
            plans.append((element, plan))
    plans = [(e, p) for e, p in plans if p.kind != "B" or p.gap >= 1.5*p.height
             or any(_peer(p, other) for _, other in plans)]
    if not plans:
        return
    from PIL import Image
    crops = [Image.fromarray(c) for _, plan in plans for c in plan.crops]
    texts, flags, levels, *_ = read(crops)
    if not len(texts) == len(flags) == len(levels) == len(crops):
        return
    # 가장자리에 붙은 글은 바탕색 여백을 두고 한 번 더 읽는다. 같은 쌍의 두 판독을 섞지 않는다.
    children = {}
    for index, (element, plan) in enumerate(plans):
        pair = slice(2*index, 2*index+2)
        words, unsure, scores = texts[pair], flags[pair], levels[pair]
        first = None
        if plan.latin is not None and _uncertain(unsure, scores, threshold):
            if not _uncertain([unsure[plan.latin]], [scores[plan.latin]], threshold):
                first = words
            padded = []
            for crop in plan.crops:
                margin = max(2, round(crop.shape[0] * .15))
                bg = 255 if np.median(crop) > 127 else 0
                padded.append(Image.fromarray(np.pad(crop, ((margin, margin), (margin, margin), (0, 0)),
                                                     constant_values=bg)))
            words, unsure, scores, *_ = read(padded)
            if not len(words) == len(unsure) == len(scores) == 2:
                continue
        if _uncertain(unsure, scores, threshold):
            continue
        retained = None
        if not _verified(element, plan, words):
            retained = _confirmed_boundary(element, plan, first, words) if first else None
            if not retained:
                continue
        pieces = []
        for i, box in enumerate(plan.boxes):
            if i == plan.latin:
                page.protected_polygons.append(plan.polygons[i])
                continue
            size = min(element.font_size, round(plan.crops[i].shape[0]))
            pieces.append(element.copy_with(
                original_text=retained or words[i], text_box=box, font_size=size, freeform_raw_size=size,
                style_source_box=list(element.text_box) if plan.latin is not None else None,
                line_box=None if plan.kind == "A1" else list(element.text_box),
                line_mid=(box[1]+box[3])/2, line_ink=plan.height,
                angle=-round(np.degrees(np.arctan(plan.slope))), furigana=None, piece_scale=1.,
                bounded_piece=True))
        if plan.kind == "B":
            # 원래 상자 왼쪽에 걸린 그림은 팽창 마스크와 합성에서 뺀다.
            x, y, _, b = map(int, element.text_box)
            end = plan.boxes[0][0] - 1
            if end-x > .5*plan.height:
                # 기울어진 줄은 앞 그림의 위아래가 탐지 상자 밖까지 이어질 수 있다.
                y = max(0, y - plan.height)
                b = min(page.image_rgb.shape[0]-1, b + plan.height)
                page.protected_polygons.append([[x, y], [end, y], [end, b], [x, b]])
        children[id(element)] = pieces
    if not children:
        return
    # 독립 표기가 든 판은 풍선 폭을 다시 쓰지 않도록 바깥글로 옮긴다.
    free = [child for e in page.freeform_texts for child in children.get(id(e), [e])]
    for bubble in page.speech_bubbles:
        free.extend(children.get(id(bubble.text_element), []))
    page.speech_bubbles = [b for b in page.speech_bubbles if id(b.text_element) not in children]
    page.freeform_texts = free


# 줄로 볼 가장 납작한 모양(폭 ÷ 높이) — 이만한 줄이 둘은 있어야 여러 줄 글로 본다
_ROW_MIN_ASPECT = 1.5
_ROW_PAD_RATIO = 0.2        # 줄을 다시 읽을 때 글자 둘레에 두는 여백 (줄 높이의 배, 이웃 줄과의 가운데까지만)
_RUBY_ROW_RATIO = 0.62      # 가나뿐이고 아래 줄 높이의 이 배보다 낮은 줄은 아래 줄에 붙은 덧말이다
# 글자 수로 어림한 폭(전각은 줄 높이 하나, 반각은 절반)의 _ROW_LOOSE배보다 넓은 줄은 옆의 그림 선까지 잡힌 것일 수 있어 _ROW_WINDOW배로 좁혀 본다
_ROW_LOOSE, _ROW_WINDOW = 1.9, 1.6
_RULE_COLUMN_SHARE = 0.9    # 글 상자 높이의 이 비율이 넘게 이어진 세로줄은 글자가 아니라 칸 선이다
_KANA_ONLY = re.compile(r"[ぁ-ゖァ-ヺー\s]+")


class _RowStrip(NamedTuple):
    """가로 글의 한 줄 — 왼쪽·오른쪽은 바로 세운 그림(image)의 왼쪽 끝부터 잰 글자의 양 끝, 나머지 자리는 쪽 좌표."""
    image: np.ndarray
    inked: np.ndarray       # 세로줄마다의 잉크 화소 수
    left: int
    right: int
    top: int
    bottom: int
    start: int              # image의 왼쪽 끝
    slope: float
    middle: float           # 기울기를 돌린 가운데

    def record(self, text):
        """원문 줄의 기록 — 상자는 기울어진 줄을 모두 담는다 (TextElement.read_rows)."""
        x1, x2 = self.start + self.left, self.start + self.right
        ends = [self.slope * (at - self.middle) for at in (x1, x2)]
        return {"text": text, "box": [float(x1), float(self.top + min(ends)), float(x2), float(self.bottom + max(ends))],
                "height": float(self.bottom - self.top), "slope": float(self.slope)}


def _row_strips(rgb, element, others=()):
    """여러 줄로 쓴 가로 글의 줄들 [_RowStrip, ...] — 줄이 하나뿐이면 빈 목록. others는 다른 글의 상자들 — 이 글의 상자에 폭의 반이 안
    되게 걸친 옆 글의 글자는 줄의 폭에 넣지 않는다."""
    x, y, r, b = (int(round(v)) for v in element.text_box[:4])
    x, y = max(0, x), max(0, y)
    source = rgb[y:b, x:r]
    if not source.size or r - x <= b - y or b - y < 2 * _MIN_LINE_HEIGHT:
        return []
    height, width = source.shape[:2]
    bands, slope, ink = _bands(cv2.cvtColor(source, cv2.COLOR_RGB2GRAY))
    bands = [band[:4] for band in bands
             if band[1] - band[0] >= _MIN_LINE_HEIGHT and band[3] - band[2] >= band[1] - band[0]]
    if sum(right - left >= _ROW_MIN_ASPECT * (end - top) for top, end, left, right in bands) < 2:
        return []
    ink = ink & (ink.mean(axis=0) <= _RULE_COLUMN_SHARE)
    for box in others:
        left, top, right, bottom = (int(round(v)) for v in box[:4])
        left, right = max(0, left - x), min(width, right - x)
        if 0 < right - left < width / 2:
            rise = round(slope * ((left + right) - width) / 2)
            ink[max(0, top - y - rise):max(0, bottom - y - rise), left:right] = False
    strips = []
    for i, (top, end, left, right) in enumerate(bands):
        pad = max(2, round(_ROW_PAD_RATIO * (end - top)))
        above = bands[i - 1][1] if i else -height
        below = bands[i + 1][0] if i + 1 < len(bands) else 2 * height
        first = max(0, top - min(pad, max(1, (top - above) // 2)))
        last = min(height, end + min(pad, max(1, (below - end) // 2)))
        columns = np.flatnonzero(ink[top:end, left:right].any(axis=0))
        if len(columns):
            left, right = left + int(columns[0]), left + int(columns[-1]) + 1
        start, stop = max(0, left - pad), min(width, right + pad)
        upright = np.array([[1., 0., -start], [-slope, 1., slope * width / 2 - first]])
        image = cv2.warpAffine(source, upright, (stop - start, last - first), borderMode=cv2.BORDER_REPLICATE)
        strips.append(_RowStrip(image, ink[top:end, start:stop].sum(axis=0), left - start, right - start, y + top, y + end,
                                x + start, slope, x + width / 2))
    return strips


def _spoken_rows(strips, texts):
    """[(줄, 읽은 글), ...] — 글자가 없는 줄과 아래 줄에 붙은 덧말 줄은 뺀다."""
    tall = [strip.bottom - strip.top for strip in strips]
    return [(strip, text) for i, (strip, text) in enumerate(zip(strips, texts)) if letters_of(text) and not (
        i + 1 < len(strips) and tall[i] < _RUBY_ROW_RATIO * tall[i + 1] and _KANA_ONLY.fullmatch(text))]


def text_cells(text):
    """글이 차지하는 전각 글자 칸의 수 — 반각과, 한쪽이 비어 있는 괄호·쉼표·마침표는 반 칸."""
    return sum(1.0 if unicodedata.east_asian_width(ch) in "WF" and unicodedata.category(ch) not in ("Ps", "Pe")
               and ch not in "、。，．" else 0.5 for ch in text if not ch.isspace())


def _text_window(strip, text):
    """글자 수에 견줘 지나치게 넓은 줄에서 잉크가 가장 많이 모인 구간 (왼쪽, 오른쪽) — 넓지 않은 줄과, 옆 글의 글자를 빼면 잉크가
    남지 않는 줄은 None."""
    width = (strip.bottom - strip.top) * text_cells(text)
    span = round(_ROW_WINDOW * width)
    if strip.right - strip.left <= max(_ROW_LOOSE * width, span):
        return None
    total = np.concatenate(([0], np.cumsum(strip.inked)))
    first = int(np.argmax(total[span:] - total[:-span]))
    columns = np.flatnonzero(strip.inked[first:first + span])
    if not len(columns):
        return None
    return first + int(columns[0]), first + int(columns[-1]) + 1


def _read_strips(images, read):
    from PIL import Image
    return [str(text or "").strip() for text in read(list(map(Image.fromarray, images)))[0]] if images else []


# 원문의 일본어 가운데 줄마다 읽은 글에서도 같은 차례로 나온 글자가 이 비율은 되어야 줄의 경계를 믿는다
_ROW_AGREEMENT = 0.6
# 한 문장이 줄을 넘어 이어지는 자리 — 앞줄이 조사나 쉼표로 끝나거나 뒷줄이 조사나 부호로 시작한다
_SENTENCE_OPEN = re.compile(r"[がをはにでとのもへ、,]$")
_SENTENCE_REST = re.compile(r"[がをはにでとのもへ、。,]")


def _source_parts(source, texts):
    """원문을 줄마다 읽은 글(texts)에 맞춰 나눈 글들 — 원문에 없는 줄은 빈 글."""
    plain, texts = list(map(_compact, source)), list(map(_compact, texts))
    blocks = SequenceMatcher(None, "".join(texts), "".join(plain), autojunk=False).get_matching_blocks()
    ends = np.cumsum([0, *map(len, plain)])  # 원문의 글자마다 모양을 맞춘 글에서 시작하는 자리
    cuts, end = [0], 0
    for text in texts[:-1]:
        end += len(text)
        cut = next(at + max(0, end - start) for start, at, size in blocks if end <= start + size)
        cuts.append(int(np.searchsorted(ends, cut)))
    return [source[start:stop].strip() for start, stop in zip(cuts, [*cuts[1:], len(source)])]


def _rows_agree(source, texts):
    """원문의 일본어가 줄마다 읽은 글에도 같은 차례로 들어 있는가."""
    own, read = ("".join(JAPANESE.findall(text)) for text in (source, "".join(texts)))
    same = sum(block.size for block in SequenceMatcher(None, own, read, autojunk=False).get_matching_blocks())
    return same >= _ROW_AGREEMENT * len(own)


def _row_kinds(strips, texts, parts):
    """줄마다 일본어 줄(True)·외국어 줄(False)·덧말(None) — 원문에 없고 아래 줄보다 눈에 띄게 작은 외국어 줄은 일본어 줄에 딸린 것으로 본다."""
    spoken = {id(strip) for strip, _ in _spoken_rows(strips, texts)}
    tall = [strip.bottom - strip.top for strip in strips]
    return [None if id(strip) not in spoken else not foreign_text(text) or (
                not part and i + 1 < len(strips) and tall[i] < _RUBY_ROW_RATIO * tall[i + 1])
            for i, (strip, text, part) in enumerate(zip(strips, texts, parts))]


def _slanted(strip, left, top, right, bottom):
    """바로 세운 자리를 줄의 기울기로 되돌린 네 꼭짓점 (쪽 좌표)."""
    return [[round(x), round(y + strip.slope * (x - strip.middle))]
            for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))]


def _japanese_rows(page, element, strips, texts):
    """숫자나 로마자로만 쓴 줄이 섞인 글에서 일본어 줄만 남긴 글들 [(글, [(줄, 읽은 글), ...]), ...]. 뺀 줄은 원고 그대로 두는 영역
    (PageData.protected_polygons)에 넣는다. 뺄 줄이 없거나, 줄 판독이 원문과 어긋나거나, 한 문장이 그 줄을 거쳐 이어지면 None."""
    rows = [(strip, text) for strip, text in zip(strips, texts) if letters_of(text)]
    if not JAPANESE.search(element.original_text) or not any(foreign_text(text) for _, text in rows):
        return None
    strips, texts = zip(*rows)
    parts = _source_parts(element.original_text, texts)
    kinds = _row_kinds(strips, texts, parts)
    if False not in kinds or not _rows_agree(element.original_text, texts):
        return None
    if any(kind is False and JAPANESE.search(part) for kind, part in zip(kinds, parts)):
        return None
    if True not in kinds:  # 로마자로 쓴 글에 읽는 법만 일본어로 달았다
        foreign = "".join(part for kind, part in zip(kinds, parts) if kind is False)
        return [(element.copy_with(original_text=foreign), [])] if foreign else None
    order = [i for i, kind in enumerate(kinds) if kind is not None]
    for i, j in zip(order, order[1:]):
        if kinds[i] != kinds[j] and (_SENTENCE_REST.match(parts[j]) if kinds[j] else _SENTENCE_OPEN.search(parts[i])):
            return None
    x, y, r, b = (int(round(v)) for v in element.text_box[:4])
    lean = abs(strips[0].slope) * (r - x) / 2  # 기울어진 줄이 글 상자의 위아래 모서리까지 덮게 한다
    pieces, edge = [], y - lean
    while order:
        count = next((n for n, i in enumerate(order) if kinds[i] != kinds[order[0]]), len(order))
        run, order = order[:count], order[count:]
        last = strips[run[-1]]
        gap = strips[order[0]].top - last.bottom if order else 0
        # 글 상자는 이웃 줄과의 가운데에서 나누고, 원고 그대로 두는 영역은 외국어 줄의 글자에만 바짝 두른다
        pad = min(max(2, round(_ROW_PAD_RATIO * (last.bottom - last.top))), max(1, gap // 2))
        stop = last.bottom + pad if order else b + lean
        if not kinds[run[0]]:
            for strip in (strips[i] for i in run):
                page.protected_polygons.append(_slanted(strip, max(x, strip.start + strip.left - pad), strip.top - pad,
                                                        min(r, strip.start + strip.right + pad), strip.bottom + pad))
            edge = stop
            continue
        own = [strips[i] for i in run]
        side = max(2, round(_ROW_PAD_RATIO * max(strip.bottom - strip.top for strip in own)))
        corners = np.array(_slanted(last, max(x, min(s.start + s.left for s in own) - side), edge,
                                    min(r, max(s.start + s.right for s in own) + side), stop))
        (left, top), (right, bottom) = corners.min(axis=0).tolist(), corners.max(axis=0).tolist()
        edge = stop
        single = len(run) == 1
        size = min(element.font_size, own[0].image.shape[0]) if single else element.font_size
        piece = element.copy_with(
            original_text="".join(parts[i] for i in run), text_box=[left, max(y, top), right, min(b, bottom)],
            font_size=size, freeform_raw_size=size, style_source_box=list(element.text_box),
            angle=-round(np.degrees(np.arctan(last.slope))), bounded_piece=single,
            line_mid=(own[0].top + own[0].bottom) / 2 + last.slope * ((left + right) / 2 - last.middle) if single else None,
            line_ink=float(own[0].bottom - own[0].top) if single else None)
        pieces.append((piece, [(strips[i], texts[i]) for i in run]))
    return pieces


def measure_rows(page, read):
    """여러 줄로 쓴 말풍선 밖 가로 글을 줄마다 다시 읽어, 숫자나 로마자로만 쓴 줄은 글에서 빼고(_japanese_rows), 이은 글자가 원문과 같은
    글에만 그 줄들을 적는다 (TextElement.read_rows). 줄마다 따로인 글인지는 번역이 정하고, 줄의 자리는 식자가 쓴다."""
    if read is None or page.image_rgb is None:
        return
    found = []
    for element in page.freeform_texts:
        if (not element.needs_translation or element.user_edited or element.translated_text or element.line_box
                or element.bounded_piece or not element.original_text):
            continue
        strips = _row_strips(page.image_rgb, element, [other.text_box for other in page.text_elements()
                                                      if other is not element and other.text_box is not None])
        if strips:
            found.append((element, strips))
    texts = iter(_read_strips([strip.image for _, strips in found for strip in strips], read))
    parted, measured, rows = {}, [], []
    for element, strips in found:
        own = [next(texts, "") for _ in strips]
        pieces = _japanese_rows(page, element, strips, own)
        if pieces is None:
            measured.append((element, _spoken_rows(strips, own)))
        else:
            parted[id(element)] = [piece for piece, _ in pieces]
            measured.extend(pieces)
    if parted:
        page.freeform_texts = [piece for text in page.freeform_texts for piece in parted.get(id(text), [text])]
    for element, spoken in measured:
        element.read_rows = [strip.record(text) for strip, text in spoken]
        element.read_rows = element.source_rows or None
        if element.read_rows or element.bounded_piece:
            rows.extend((element, i, *row) for i, row in enumerate(spoken))
    # 옆의 그림 선까지 잡힌 줄은 글자가 모인 구간만 잘라 읽어도 같은 글자일 때 그 구간으로 좁힌다.
    windows = [(*row, window) for row in rows if (window := _text_window(*row[2:]))]
    pads = [max(2, round(_ROW_PAD_RATIO * (strip.bottom - strip.top))) for _, _, strip, _, _ in windows]
    again = _read_strips([strip.image[:, max(0, left - pad):right + pad]
                          for (_, _, strip, _, (left, right)), pad in zip(windows, pads)], read)
    for (element, i, strip, text, (left, right)), reading in zip(windows, again):
        if letters_of(reading) == letters_of(text):
            row = strip._replace(left=left, right=right).record(text)
            if element.bounded_piece:  # 글에서 떼어 낸 한 줄은 글 상자를 좁힌다
                (x1, y1, x2, y2), (x, y, r, b), pad = row["box"], element.text_box, max(2, round(_ROW_PAD_RATIO * row["height"]))
                element.text_box = [max(x, x1 - pad), max(y, y1 - pad), min(r, x2 + pad), min(b, y2 + pad)]
            else:
                element.read_rows[i] = row


def fill_protected(page, mask, origin=(0, 0)):
    """원고 그대로 두는 영역(PageData.protected_polygons)을 mask에 1로 칠한다 — origin은 mask 왼쪽 위의 쪽 좌표. 점이 없는 도형은
    건너뛴다."""
    for polygon in page.protected_polygons:
        points = np.asarray(polygon, np.int32)
        if points.size:
            cv2.fillConvexPoly(mask, points - origin, 1)


def _protection_mask(page, shape):
    if page.protected_polygons:
        mask = np.zeros(shape[:2], np.uint8)
        fill_protected(page, mask)
        return mask.astype(bool)


def reserve_original(page, erase, fills):
    """지우기와 직접 칠하기 양쪽에서 보존 영역을 뺀다."""
    mask = _protection_mask(page, erase.shape)
    if mask is not None:
        erase[mask] = 0
        for fill, _ in fills:
            fill[mask] = False


def restore_original(page, result, source):
    """후처리와 합성이 끝나면 보존 영역을 원래 픽셀로 고정한다."""
    mask = _protection_mask(page, result.shape)
    if mask is not None:
        result[mask] = source[mask]


# 남긴 글의 획은 원고와 지운 그림의 밝기 차이가 이보다 클 때 지워졌다고 보고, 새 글자와 짧은 변의 이 비율만큼 떨어져야 되돌린다
_KEPT_LOST = 40
_KEPT_LOST_MIN = 12
_KEPT_CLEARANCE = 0.04


def _kept_strokes(dark, corner, box, texts):
    """남긴 글 상자(box) 안에 통째로 들어 있고, 지우는 글 상자(texts) 어디에도 통째로 들지 않는 먹 조각."""
    count, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    left, top = corner

    def within(area):
        outside = np.ones(labels.shape, bool)
        x1, y1, x2, y2 = area
        outside[max(0, y1 - top):max(0, y2 - top), max(0, x1 - left):max(0, x2 - left)] = False
        return np.bincount(labels[outside], minlength=count) == 0

    own = within(box)
    own[0] = False
    for text in texts:
        if not own.any():
            break
        own &= ~within(text)
    return own[labels]


def restore_kept_strokes(page, result, erased):
    """번역하지 않고 남긴 글이 옆 글을 지우며 함께 깎였으면, 그 획을 원고의 화소로 되돌린다. 새로 그린 글자가 깎인 획에
    닿거나 바짝 붙는 상자는 그대로 둔다."""
    source = page.image_rgb
    if not page.untouched_boxes or source is None or source.shape != result.shape:
        return
    height, width = result.shape[:2]
    texts = [tuple(int(round(v)) for v in e.text_box[:4]) for e in page.text_elements() if e.text_box]
    kept = []
    for box in page.untouched_boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            continue
        gap = max(2, round(_KEPT_CLEARANCE * min(x2 - x1, y2 - y1)))
        pad = gap + 2
        area = np.s_[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        corner = area[1].start, area[0].start
        gray = cv2.cvtColor(source[area], cv2.COLOR_RGB2GRAY)
        lost = cv2.absdiff(source[area], erased[area]).max(axis=2) > _KEPT_LOST
        if int((lost & (gray < 128)).sum()) < _KEPT_LOST_MIN:
            continue
        strokes = _kept_strokes(gray < 128, corner, (x1, y1, x2, y2), texts)
        if int((lost & strokes).sum()) < _KEPT_LOST_MIN:
            continue
        rim = cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        back = strokes | (rim & (gray >= 128))
        back &= cv2.dilate((lost & back).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        drawn = np.any(result[area] != erased[area], axis=2).astype(np.uint8)
        near = cv2.dilate(drawn, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)) > 0
        if not np.any(back & near):
            kept.append((area, back))
    for area, back in kept:
        result[area][back] = source[area][back]
