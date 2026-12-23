"""줄마다 다른 항목을 적은 가로 목록(메뉴·가격표)을 원문의 줄 자리에 한 항목씩 나눠 놓는다.

글자 찾기가 목록을 한 상자로 묶으면 판독문에는 줄 경계가 없고, 번역문에는 항목 사이에 원문에 없던 빗금이 들어온다. 그 빗금 수가
원문에서 다시 잰 가로줄 수보다 하나 적을 때만 빗금 하나를 줄 경계 하나로 보고 나눈다 — 줄 수가 다르면 손대지 않는다.
나눈 줄은 처음부터 따로 잡힌 화면 글줄처럼 크기와 글씨체를 함께 맞춘다.
"""
import re
import unicodedata

import cv2
import numpy as np

from src import config
from src.apart_texts import runs
from src.text_filters import numeric_label

_SEPARATOR = re.compile(r"\s+[/／|｜]\s+")
_ANY_SEPARATOR = re.compile(r"[/／|｜]")
_MAX_ITEMS = 12
_VALUE = re.compile(r"\d+")
_VALUE_WORD = re.compile(r"\d[\d,.]*\s?[A-Za-z가-힣%￥¥円]{0,4}(?=[\s・·•]|$)")   # 수와 뒤에 붙은 단위
_MIN_VALUES = 3
_BULLETS = " ・·•"
_BULLET = re.compile(r"[・·•]")
_MIN_ROW_PX = 8
_ROW_DENSITY = 0.02       # 가로줄에 든 잉크 몫이 이보다 크면 글자가 지나는 줄
_EVEN_ROWS = 1.6          # 가장 높은 줄이 가운데 높이의 이 배를 넘으면 고른 목록이 아니다
_INK_SHARE = (0.03, 0.55)  # 잉크로 볼 쪽의 넓이 몫
_FRAME_SHARE = 0.25        # 상자 끝에 닿은 선이 상자 폭이나 높이의 이 몫보다 길면 창 테두리
_VALUE_GAP = 0.5          # 이름과 값 사이의 빈칸은 줄 높이의 이 배보다 넓다
_CUT_MARK = 0.8            # 상자 끝에 걸린 조각의 폭이 줄 높이의 이 배보다 좁으면 글자로 보지 않는다
_INSIDE_SHARE = 0.8        # 줄 상자는 넓이의 이 몫 이상이 합친 상자 안에 든다
_ROW_MAX_SHARE = 0.55      # 줄 상자의 높이는 합친 상자 높이의 이 몫 이하
_ROW_MIN_ASPECT = 1.5      # 줄 상자의 폭은 높이의 이 배 이상
_ROW_OVERLAP = 0.3         # 이웃한 줄 상자끼리 위아래로 겹쳐도 되는 몫
_LIST_MIN_ROWS = 3         # 두 줄짜리는 한 문장을 나눠 쓴 글과 가를 수 없다
_LIST_GAP = 0.3            # 목록의 줄 사이는 줄 높이의 이 배 이상
_LIST_EVEN = 1.5           # 목록의 가장 높은 줄은 가장 낮은 줄의 이 배 이하
_ROW_MARGIN = 0.25         # 나눈 줄 상자의 여백 — 줄 높이의 이 배
_CURSOR_REACH = 1.5        # 고른 줄을 가리키는 커서는 줄의 첫 글자에서 줄 높이의 이 배 안에 있다
_CURSOR_SIDES = (0.2, 0.4)  # 커서로 볼 조각의 가장 작은 폭과 높이 — 줄 높이의 이 배
_CURSOR_CONTRAST = 48      # 바탕과 밝기가 이보다 더 다른 화소를 조각으로 본다
_SHAPE_KEYS = ("polarity", "outline", "outline_px", "basis", "fill_px", "rim_px", "rim_polarity")   # look에서 외곽선을 정하는 값
_EDGE_DRIFT = 0.35        # 줄 첫머리가 가운데 값에서 줄 높이의 이 배 안이면 맞춰 쓴 줄


def _valued_items(source, translated):
    """값으로 끝나는 항목이 되풀이되는 목록("사과 10원 배 20원 …")의 항목들 — 값의 수와 차례가 원문과 번역문에서 같을 때만."""
    marks = [_VALUE.findall(unicodedata.normalize("NFKC", text or "").replace(",", "")) for text in (source, translated)]
    if len(marks[0]) < _MIN_VALUES or marks[0] != marks[1]:
        return []
    items, start = [], 0
    for match in _VALUE_WORD.finditer(translated):
        items.append(translated[start:match.end()].strip(_BULLETS))
        start = match.end()
    named = all(any(ch.isalpha() for ch in _VALUE_WORD.sub("", item)) for item in items)
    return items if len(items) == len(marks[0]) and named and not translated[start:].strip(_BULLETS) else []


def listed_items(source, translated):
    """번역문의 항목들 — 원문에 없던 빗금으로 둘 이상을 이었거나 값으로 끝나는 항목이 되풀이될 때만, 아니면 빈 목록."""
    if "\n" in (translated or ""):
        return []
    valued = _valued_items(source, translated)
    if valued and not _SEPARATOR.search(translated):
        return valued
    marked = [[part.strip() for part in _BULLET.split(text or "")] for text in (source, translated)]
    if len(marked[1]) == len(marked[0]) > _MIN_VALUES and not marked[0][0] and not marked[1][0] and all(marked[1][1:]):
        return [f"·{part}" for part in marked[1][1:]]     # 항목마다 머리점을 찍은 목록
    if _ANY_SEPARATOR.search(source or ""):
        return []
    items = [part.strip() for part in _SEPARATOR.split((translated or "").strip())]
    return items if 2 <= len(items) <= _MAX_ITEMS and all(items) else []


def _without_frames(ink):
    """상자 끝에 걸친 창 테두리처럼 긴 선을 뺀 잉크."""
    height, width = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, w, h, _ = stats.T
    touching = (x == 0) | (y == 0) | (x + w == width) | (y + h == height)
    keep = ~(touching & ((w > _FRAME_SHARE * width) | (h > _FRAME_SHARE * height)))
    keep[0] = False
    return keep[labels]


def _find_rows(gray, fits):
    """줄 수가 맞는(fits) 잉크의 가로줄들 [(위, 아래, 글자 구간들)] — 밝은 쪽과 어두운 쪽을 모두 본다."""
    level, _ = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for ink in (gray > level, gray <= level):
        if not _INK_SHARE[0] < ink.mean() < _INK_SHARE[1]:
            continue
        ink = _without_frames(ink)
        bands = [band for band in runs(ink.mean(axis=1) > _ROW_DENSITY) if band[1] - band[0] >= _MIN_ROW_PX]
        if len(bands) < 2 or not fits(bands):
            continue
        heights = np.array([bottom - top for top, bottom in bands])
        if heights.max() > _EVEN_ROWS * np.median(heights):
            continue
        rows = []
        for top, bottom in bands:
            columns = runs(ink[top:bottom].any(axis=0))
            # 상자 왼쪽 끝에 잘려 걸린 커서 표시와 창 테두리 조각은 줄의 첫 글자가 아니다
            while len(columns) > 1 and columns[0][0] == 0 and columns[0][1] < _CUT_MARK * (bottom - top):
                columns = columns[1:]
            rows.append((top, bottom, columns))
        if all(columns[-1][1] - columns[0][0] > bottom - top for top, bottom, columns in rows):
            return rows
    return []


def _value_split(columns, height):
    """이름과 값 사이의 가장 넓은 빈칸 (왼쪽 끝, 오른쪽 시작) — 넓은 빈칸이 없으면 None."""
    gaps = [(after[0] - before[1], before[1], after[0]) for before, after in zip(columns, columns[1:])]
    widest = max(gaps, default=(0, 0, 0))
    return widest[1:] if widest[0] > _VALUE_GAP * height else None


def _row_pieces(items, rows, origin):
    """[(글, 조각 상자, 줄 상자)] — 끝이 수인 항목은 원문의 빈칸 자리에서 이름과 값을 나눈다."""
    left, top_edge = origin
    height = float(np.median([bottom - top for top, bottom, _ in rows]))
    starts = np.array([columns[0][0] for *_, columns in rows], float)
    common = float(np.median(starts))
    aligned = (np.abs(starts - common) <= _EDGE_DRIFT * height).sum() * 2 > len(rows)
    words = [item.rsplit(None, 1) for item in items]
    values = [len(pair) == 2 and numeric_label(pair[1]) for pair in words]
    splits = [_value_split(columns, height) if value else None for value, (*_, columns) in zip(values, rows)]
    ends = [columns[-1][1] for *_, columns in rows]
    pieces = []
    for item, pair, value, split, end, (top, bottom, columns) in zip(items, words, values, splits, ends, rows):
        start = columns[0][0]
        if aligned and start < common - _EDGE_DRIFT * height:
            start = round(common)   # 줄 앞의 커서 표시는 글이 아니다
        line = (left + start, top_edge + top, left + end, top_edge + bottom)
        if value and split is None:
            # 빈칸이 좁은 줄의 값은 글자 수가 같거나 가장 가까운 줄의 값 폭으로 자리를 잡는다
            others = [(abs(len(w[1]) - len(pair[1])), e - s[1]) for w, s, e in zip(words, splits, ends) if s]
            split = (end - min(others)[1],) * 2 if others else None
        if not value or split is None or split[1] <= start:
            pieces.append((item, line, line))
            continue
        pieces.append((pair[0], (line[0], line[1], left + split[0], line[3]), line))
        pieces.append((pair[1], (left + split[1], line[1], line[2], line[3]), line))
    return pieces


def _pieces(page_data, element):
    if (element.user_edited or element.size_choice or element.line_box or element.style_choice
            or element.angle_choice is not None or abs(element.angle) > config.MIN_ROTATION_ANGLE):
        return []
    items = listed_items(element.original_text, element.translated_text)
    if not items:
        return []
    height, width = page_data.image_rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in element.text_box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < _MIN_ROW_PX or y2 - y1 < _MIN_ROW_PX * len(items):
        return []
    rows = _find_rows(cv2.cvtColor(page_data.image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY),
                      lambda bands: len(bands) == len(items))
    if not rows:
        return []
    look = {key: value for key, value in (element.look or {}).items() if key not in ("rows", "row_looks")}
    return [element.copy_with(text_box=[float(v) for v in box], line_box=[float(v) for v in line],
                              line_ink=float(line[3] - line[1]), line_mid=(line[1] + line[3]) / 2.0,
                              translated_text=text, break_marks=None, look=look)
            for text, box, line in _row_pieces(items, rows, (x1, y1))]


def split_listed_texts(page_data):
    """목록으로 확인된 글을 줄마다 나눈다. page_data는 식자용 사본 — 말풍선으로 잡힌 메뉴 창의 글도 말풍선 밖 글줄로 옮긴다."""
    if page_data.image_rgb is None:
        return

    def expand(element):
        pieces = _pieces(page_data, element)
        if pieces:
            for table in (page_data.line_keys, page_data.copied_from):
                if id(element) in table:
                    kept = table.pop(id(element))
                    table.update({id(piece): kept for piece in pieces})
        return pieces

    added, bubbles = [], []
    for bubble in page_data.speech_bubbles:
        pieces = expand(bubble.text_element)
        added.extend(pieces)
        if not pieces:
            bubbles.append(bubble)
    texts = []
    for element in page_data.freeform_texts:
        pieces = expand(element)
        texts.append(pieces[0] if pieces else element)
        added.extend(pieces[1:])
    if added:
        page_data.speech_bubbles, page_data.freeform_texts = bubbles, texts + added


def match_listed_rows(page_data, groups):
    """줄마다 따로 놓는 목록의 글자 모양과 크기를 맞춘다 — 같은 창의 글씨인데 줄마다 외곽선이 있고 없음이 갈리게 재지면 크기도
    줄마다 갈리고, 묶음 전체가 가장 작은 줄로 줄어든다. 외곽선은 다수를 따르고, 반반이면 재지 못한 쪽(바탕에 맞춘 기본 모양)을
    따른다. 글자색은 줄마다 잰 대로 두고, 크기는 판정 크기와 원문에서 잰 크기 모두 줄들의 가운데 값."""
    for group in groups:
        rows = [text for text in (page_data.freeform_texts[i] for kind, i in group if kind == "freeform")
                if text.line_box and text.font_size and text.look
                and not (text.user_edited or text.style_choice or text.size_choice)]
        if len({tuple(text.line_box) for text in rows}) < _LIST_MIN_ROWS:
            continue
        shapes = [(text.look.get("polarity"), bool(text.look.get("outline")), text.look.get("rim_polarity")) for text in rows]
        common = max(sorted(set(shapes), key=str), key=lambda shape: (shapes.count(shape), shape[0] is None))
        same = [text for text, shape in zip(rows, shapes) if shape == common]
        lead = max(same, key=lambda text: len(text.original_text or ""))
        size = int(np.median([text.font_size for text in rows]))
        measured = [text.visible_size for text in rows if text.visible_size]
        shape_look = {key: value for key, value in lead.look.items() if key in _SHAPE_KEYS}
        for text, shape in zip(rows, shapes):
            text.font_size = size
            if measured:
                text.visible_size = float(np.median(measured))
            if shape != common:
                text.look = {**{key: value for key, value in text.look.items() if key not in _SHAPE_KEYS}, **shape_look}


def _share_inside(box, whole):
    """상자의 넓이 가운데 whole에 든 몫."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    width = max(0.0, min(whole[2], x2) - max(whole[0], x1))
    height = max(0.0, min(whole[3], y2) - max(whole[1], y1))
    return width * height / max(1.0, (x2 - x1) * (y2 - y1))


def _row_boxes(whole, boxes):
    """whole 안에 위아래로 쌓인 한 줄짜리 상자들."""
    rows = []
    for box in sorted(boxes, key=lambda b: b[3]):
        x1, y1, x2, y2 = box
        if (_share_inside(box, whole) < _INSIDE_SHARE or y2 - y1 > _ROW_MAX_SHARE * (whole[3] - whole[1])
                or x2 - x1 < _ROW_MIN_ASPECT * (y2 - y1)):
            continue
        if not rows or y1 >= rows[-1][3] - _ROW_OVERLAP * min(y2 - y1, rows[-1][3] - rows[-1][1]):
            rows.append(box)
    return rows


def _listed(bands):
    """목록처럼 높이가 고르고 줄 사이를 넓게 띄운 줄들인가 — 한 문장을 여러 줄로 쓴 글은 줄 사이가 좁다."""
    if len(bands) < _LIST_MIN_ROWS:
        return False
    heights = [bottom - top for top, bottom in bands]
    gaps = [after[0] - before[1] for before, after in zip(bands, bands[1:])]
    return max(heights) <= _LIST_EVEN * min(heights) and min(gaps) >= _LIST_GAP * float(np.median(heights))


def _one_row_each(row_boxes, top):
    """목록다운 줄들이고, 줄 상자마다 가운데가 든 잉크 줄이 꼭 하나씩이며 서로 다른가를 보는 함수."""
    def fits(bands):
        if not _listed(bands):
            return False
        hits = [[i for i, (start, end) in enumerate(bands) if box[1] - top <= (start + end) / 2 <= box[3] - top]
                for box in row_boxes]
        return all(len(hit) == 1 for hit in hits) and len({hit[0] for hit in hits}) == len(hits)
    return fits


def _without_cursors(rows, height):
    """맞춰 쓴 왼쪽 끝보다 앞에 놓인 조각(고른 줄을 가리키는 커서)을 뺀 줄들 — 왼쪽 끝이 고르지 않으면 그대로."""
    starts = np.array([columns[0][0] for *_, columns in rows], float)
    edge = float(np.median(starts)) - _EDGE_DRIFT * height
    if (np.abs(starts - np.median(starts)) <= _EDGE_DRIFT * height).sum() * 2 <= len(rows):
        return rows
    return [(top, bottom, [column for column in columns if column[0] >= edge] or columns) for top, bottom, columns in rows]


def _marks_ahead(gray, rows, origin, height):
    """줄마다 첫 글자 앞에 홀로 선 표시의 상자(쪽 좌표) 또는 None — 왼쪽 끝을 맞춰 쓴 목록에서 절반이 안 되는 줄에만 있을 때만.

    모든 줄에 있는 조각은 머리점이거나 상자가 놓친 첫 글자이고, 살펴본 자리의 끝에 닿는 조각은 창 테두리나 그림이다.
    """
    none = [None] * len(rows)
    starts = np.array([columns[0][0] for *_, columns in rows], float)
    if (np.abs(starts - np.median(starts)) <= _EDGE_DRIFT * height).sum() * 2 <= len(rows):
        return none
    slack = max(2, round(_ROW_MARGIN * height))
    marks = []
    for top, bottom, columns in rows:
        x2, y1 = origin[0] + columns[0][0] - 1, max(0, origin[1] + top - slack)
        x1 = max(0, x2 - round(_CURSOR_REACH * height))
        area = gray[y1:origin[1] + bottom + slack, x1:max(x1, x2)]
        if min(area.shape) < 3:
            marks.append(None)
            continue
        ink = np.abs(area.astype(np.int16) - int(np.median(area))) > _CURSOR_CONTRAST
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        alone = [(x, y, w, h) for x, y, w, h, _ in stats[1:].tolist()
                 if x > 0 and y > 0 and x + w < area.shape[1] and y + h < area.shape[0]
                 and w >= _CURSOR_SIDES[0] * height and h >= _CURSOR_SIDES[1] * height]
        if not alone:
            marks.append(None)
            continue
        left, right = min(x for x, *_ in alone), max(x + w for x, _, w, _ in alone)
        # 표시보다 바탕이 넓게 들도록 왼쪽을 표시의 폭만큼 넓힌다
        marks.append([float(v) for v in (x1 + max(0, 2 * left - right), y1 + min(y for _, y, _, _ in alone) - 1, x1 + right + 1,
                                         y1 + max(y + h for _, y, _, h in alone) + 1)])
    return marks if sum(mark is not None for mark in marks) * 2 < len(rows) else none


def _column_split(rows, height):
    """줄마다의 이름·값 경계 [(이름 끝, 값 시작) 또는 None] — 값의 오른쪽 끝을 맞춰 쓴 표일 때만, 아니면 모두 None."""
    ends = np.array([columns[-1][1] for *_, columns in rows], float)
    splits = [_value_split(columns, height) for *_, columns in rows]
    found = [i for i, split in enumerate(splits) if split]
    even = np.abs(ends - np.median(ends)) <= _EDGE_DRIFT * height
    if len(found) * 3 < len(rows) * 2 or even.sum() * 3 < len(rows) * 2:
        return [None] * len(rows)
    first = min(splits[i][1] for i in found)     # 값 칸이 시작하는 자리
    for i, (*_, columns) in enumerate(rows):
        gaps = [(abs(after[0] - first), before[1], after[0]) for before, after in zip(columns, columns[1:])]
        nearest = min(gaps, default=(height, 0, 0))
        if splits[i] is None and nearest[0] <= _EDGE_DRIFT * height:
            splits[i] = nearest[1:]
    return splits


def holds_list(box, texts):
    """줄마다 나눈 목록이 든 창인가 — 줄 상자가 서로 다른 글이 _LIST_MIN_ROWS줄 이상 box 안에 있다."""
    return len({tuple(text.line_box) for text in texts
                if text.line_box and _share_inside(text.line_box, box) >= _INSIDE_SHARE}) >= _LIST_MIN_ROWS


def split_listed_boxes(merged_items, found_items, batch_images_rgb):
    """여러 줄이 한 상자에 든 글 가운데, 찾기 단계에서 한 줄짜리 상자가 둘 이상 쌓여 있던 목록을 줄마다 나눈 상자 목록.

    줄 상자가 빠진 줄도 있으므로 줄 자리는 잉크의 가로줄로 다시 재고, 줄 상자마다 잉크 줄이 하나씩 맞을 때만 나눈다. 나눈 줄은
    따로 읽고 번역해 제자리에 놓인다. 이름과 값을 두 칸으로 맞춰 쓴 표는 칸도 나눈다. 창을 말풍선으로 잡은 목록도 줄마다
    따로 놓도록 말풍선 밖 글로 바꾼다. 줄 앞의 커서는 원문 그대로 둘 자리(label_boxes)로 넘긴다 — 글자에 바짝 붙은 커서는
    지우기 단계가 남은 글자 조각으로 보고 함께 지운다.
    """
    result, lists = [], []
    for item in merged_items:
        image = batch_images_rgb[item["page_idx"]]
        x1, y1, x2, y2 = (int(round(float(v))) for v in item["box"][:4])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(image.shape[1], x2), min(image.shape[0], y2)
        row_boxes = _row_boxes((x1, y1, x2, y2), [
            [float(v) for v in other["box"][:4]] for other in found_items
            if other["page_idx"] == item["page_idx"]])
        rows = []
        if len(row_boxes) >= 2:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            rows = _find_rows(gray[y1:y2, x1:x2], _one_row_each(row_boxes, y1))
        if not rows:
            result.append(item)
            continue
        lists.append((item["page_idx"], (x1, y1, x2, y2)))
        height = float(np.median([bottom - top for top, bottom, _ in rows]))
        rows = _without_cursors(rows, height)
        cursors = _marks_ahead(gray, rows, (x1, y1), height)
        tight = min(after[0] - before[1] for before, after in zip(rows, rows[1:]))
        pad = max(1, min(round(_ROW_MARGIN * height), tight // 2))
        for (top, bottom, columns), split, cursor in zip(rows, _column_split(rows, height), cursors):
            start, end = columns[0][0], columns[-1][1]
            spans = [(start, end)] if split is None else [(start, split[0]), (split[1], end)]
            for i, (first, last) in enumerate(spans):
                ahead = cursor if i == 0 else None
                lead = pad if ahead is None else min(pad, int(x1 + first - ahead[2]) + 1)     # 왼쪽 여백은 커서 앞에서 멈춘다
                box = np.array([x1 + first - lead, y1 + top - pad, x1 + last + pad, y1 + bottom + pad], np.float32)
                line = box.copy()
                if i + 1 < len(spans):
                    # 이름은 값 앞의 빈자리까지 쓸 수 있다
                    line[2] = max(box[2], min(x1 + spans[i + 1][0] - pad - _VALUE_GAP * height / 2, box[2] + height))
                piece = {key: value for key, value in item.items() if key != "source_boxes"}
                piece.update(class_name="free_text", box=box, line_box=line, line_ink=float(bottom - top), piece_scale=1.0,
                             line_mid=float(y1 + (top + bottom) / 2), piece_mid=float(y1 + (top + bottom) / 2))
                if ahead is not None:
                    piece["label_boxes"] = [ahead]
                piece["listed"] = True
                result.append(piece)
    return [item for item in result if item.pop("listed", False) or not any(
        page == item["page_idx"] and _share_inside(item["box"], whole) >= _INSIDE_SHARE for page, whole in lists)]
