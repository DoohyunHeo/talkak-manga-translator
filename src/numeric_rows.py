"""판독한 글과 획 배치가 맞는 밖글에서 번호와 머리글을 나눈다."""
import re

import cv2
import numpy as np

from src.apart_texts import runs as _runs
from src.text_filters import numeric_label

_HEADER = re.compile(r"(\d{1,6})([^\d]{2,24})(\d{4}[/／.-]\d{1,2}(?:[/／.-]\d{0,2})?)([>＞]{2}\d+)?(.*)", re.S)
_LABEL = re.compile(r"([^\d]{2,})(\d+(?:[-ー－–/／]\d+)*)")


def _bands(gray):
    ink = gray < 120
    density = ink.mean(axis=1)
    rows = [(a, b) for a, b in _runs((density > 0.06) & (density < 0.85)) if b - a >= 8]
    return ink, rows


def _row_gap(rows, sources):
    """두 줄의 획 사이에 원래 상자의 경계가 있으면 그 자리에서 나눈다."""
    a, b = rows[0]
    c, d = rows[1]
    if c - b < 0.35 * min(b - a, d - c):
        return
    for _, y, _, t in sources:
        if y <= a and b <= t < c:
            return t
        if b < y <= c and t >= d:
            return y
    return (b + c) // 2


def _header_parts(gray, match, sources):
    number, name, date, quote, body = match.groups()
    h, w = gray.shape
    ink, rows = _bands(gray)
    if not rows or numeric_label(body) or bool(body) != (len(rows) > 1) or (quote and not body):
        return
    y, t = rows[0]
    em = t - y
    cols = _runs(ink[y:t].any(axis=0))
    n = len(number)
    if len(cols) < n + 3:
        return
    end, start = cols[n - 1][1], cols[n][0]
    gaps = [(b - a, a, b) for (_, a), (b, _) in zip(cols[n:], cols[n + 1:])]
    gap, right, left = max(gaps)
    if (start - end < 0.35 * em or gap < 0.8 * em
            or end - cols[0][0] > n * em or not 0.65 <= (right - start) / (len(name) * em) <= 1.6
            or not 0.35 <= (w - left) / (len(date) * em) <= 1.1):
        return
    bottom = _row_gap(rows, sources) if body else h
    if bottom is None:
        return
    parts = [(number, (0, 0, end + 1, bottom)), (name, (start - 1, 0, right + 1, bottom)),
             (date, (left - 1, 0, w, bottom))]
    if body:
        x = 0
        if quote:
            a, b = rows[1]
            cols = _runs(ink[a:b].any(axis=0))
            k = len(quote)
            if len(cols) <= k or cols[k][0] - cols[k - 1][1] < 0.35 * (b - a):
                return
            x = cols[k][0] - 1
            if not 0.45 <= (x - cols[0][0]) / (k * (b - a)) <= 1.1:
                return
            for top, end in rows[2:]:
                x = min(x, int(np.flatnonzero(ink[top:end].any(axis=0))[0]) - 1)
            if x <= cols[k - 1][1] + 1:
                return
            parts.append((quote, (0, bottom, cols[k - 1][1] + 1, h if len(rows) == 2 else b + 1)))
        parts.append((body, (x, bottom, w, h)))
    return parts



# 날짜 오른쪽의 표기를 아래쪽 본문과 구분한다.
_HEADER_NOTE = re.compile(r"([^\W\d_]{2,8}[:：]\d{2,8})(?!\d)(.+)", re.S)


def _header_with_note(gray, match, sources):
    """판독 문자열과 원고 획의 경계가 하나로 정해질 때만 머리말을 네 칸으로 나눈다."""
    number, name, date, quote, body = match.groups()
    head = _HEADER_NOTE.fullmatch(body)
    if quote or not head:
        return
    note, rest = head.groups()
    if numeric_label(note) or numeric_label(rest) or sum(c.isalpha() for c in rest) < 2:
        return
    ink, rows = _bands(gray)
    if len(rows) < 2:
        return
    a, b = rows[0]
    c, d = rows[1]
    height, width = gray.shape
    em = b - a
    if c - b < 0.35 * min(em, d - c):
        return
    boundaries = {t for x, y, r, t in sources if y <= a and b <= t < c}
    boundaries.update(y for x, y, r, t in sources if b < y <= c and t >= d)
    if len(boundaries) > 1:
        return
    bottom = next(iter(boundaries), (b + c) // 2)
    cols = _runs(ink[a:b].any(axis=0))
    n = len(number)
    if len(cols) < n + 4:
        return
    end, start = cols[n - 1][1], cols[n][0]
    if start-end < 0.35*em or end-cols[0][0] > n*em:
        return
    gaps = [(right, left) for (_, right), (left, _) in zip(cols[n:], cols[n+1:])
            if left-right >= 0.8*em]
    found = []
    for name_end, date_start in gaps:
        if not 0.65 <= (name_end-start)/(len(name)*em) <= 1.6:
            continue
        for date_end, note_start in gaps:
            if date_end <= date_start:
                continue
            if not 0.35 <= (date_end-date_start)/(len(date)*em) <= 1.1:
                continue
            if not 0.35 <= (cols[-1][1]-note_start)/(len(note)*em) <= 1.6:
                continue
            spans = [(0, end+1), (start-1, name_end+1),
                     (date_start-1, date_end+1), (note_start-1, width)]
            if any(r-l < 4 for l,r in spans) or any(r > l for (_,r),(l,_) in zip(spans,spans[1:])):
                continue
            owned = np.zeros(width,dtype=bool)
            for l,r in spans:
                owned[l:r] = True
            if ink[:bottom, ~owned].any() or not all(ink[a:b,l:r].any() for l,r in spans):
                continue
            found.append([(s,(l,0,r,bottom)) for s,(l,r) in zip((number,name,date,note),spans)]
                         + [(rest,(0,bottom,width,height))])
    if len(found) == 1:
        return found[0]


def _slanted_rows(gray, sources, title, label):
    """첫 줄의 탐지 범위를 확인한 뒤 기울어진 빈 띠를 따라 두 줄을 나눈다."""
    h, w = gray.shape
    if not any(y < 0.15 * h and 0.3 * h < t < 0.75 * h and r - x > 0.65 * w
               for x, y, r, t in sources):
        return
    if not re.fullmatch(r"\d{2,4}(?:[-ー－–]\d{2,6}){1,3}", label) or gray.mean() < 190:
        return
    _, ids, stats, _ = cv2.connectedComponentsWithStats((gray < 200).astype(np.uint8))
    x, y, a, b, area = stats.T
    inner = (x > 0) & (y > 0) & (x + a < w) & (y + b < h) & (area >= 3)
    ys, xs = np.where(inner[ids])
    if not xs.size or xs.size > 50_000:
        return
    best, upper = 0, None
    for angle in range(-30, 31, 2):
        projected = ys - np.tan(np.radians(angle)) * (xs - w / 2)
        ordered = np.sort(projected)
        gaps = np.diff(ordered)
        for i in np.flatnonzero(gaps > max(best, 0.07 * h)):
            cut = (ordered[i] + ordered[i + 1]) / 2
            mask = projected < cut
            if (gaps[i] > best and 0.25 * h < cut < 0.6 * h and 0.25 < mask.mean() < 0.8
                    and min(np.ptp(xs[mask]), np.ptp(xs[~mask])) > 0.55 * w
                    and 0.12 * h < np.ptp(projected[mask]) < 0.4 * h):
                best, upper = gaps[i], mask
    if upper is None:
        return
    left, right = xs[upper].min(), xs[upper].max() + 1
    top, bottom = ys[upper].min(), ys[upper].max() + 1
    overlap = ~upper & (xs >= left) & (xs < right) & (ys < bottom)
    counts = np.bincount(ids[ys[overlap], xs[overlap]], minlength=len(stats))
    if overlap.sum() > upper.sum() / 6 or np.any(inner & (counts == area)):
        return
    return [(title, (left, top, right, bottom)), (label, (0, ys[~upper].min(), w, h))]


def _label_parts(gray, match, sources):
    title, label = match.groups()
    h, w = gray.shape
    if h < 20 or w < 20:
        return
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray >= 210).astype(np.uint8))
    for x, y, width, height, area in stats[1:]:
        if (width < 0.45 * w or height < 10 or width < 2 * height or area < 0.6 * width * height
                or y < max(10, 0.4 * h) or y + height < 0.8 * h):
            continue
        plate = gray[y:y + height, x:x + width]
        if (plate.mean() - gray[:y].mean() >= 65 and (plate < 120).mean() > 0.05
                and gray[y - 2:y, x:x + width].mean() < 130):
            return [(title, (0, 0, w, y)), (label, (x, y, x + width, y + height))]
    if sources and len(label) >= 4:
        ink, rows = _bands(gray)
        if len(rows) == 2:
            cut = _row_gap(rows, sources)
            if cut and any(cut in (y, t) for x, y, r, t in sources) and ink[cut - 1:cut + 1].mean() < 0.02:
                return [(title, (0, 0, w, cut)), (label, (0, cut, w, h))]

        return _slanted_rows(gray, sources, title, label)


def label_pieces(item, text):
    """숫자 사이의 구분 기호를 남기고 조각별 글과 원고 좌표를 돌려준다."""
    if not item.get("check_labels") or not any(c.isdecimal() for c in text):
        return
    text = text.strip()
    header = _HEADER.fullmatch(text)
    match = header or _LABEL.fullmatch(text)
    if not match:
        return
    gray = cv2.cvtColor(np.asarray(item["crop"]), cv2.COLOR_RGB2GRAY)
    x, y = map(int, item["box"][:2])
    offset = np.array([x, y, x, y], dtype=np.float32)
    sources = [(b - offset).astype(int) for b in item.get("source_boxes", ())]
    parts = (_header_parts if header else _label_parts)(gray, match, sources)
    exact = False
    if header and not parts:
        parts = _header_with_note(gray, match, sources)
        exact = bool(parts)
    if not parts or "".join(s for s, _ in parts) != text:
        return
    result = []
    for s, box in parts:
        if re.fullmatch(r"\d+(?:[-ー－–/／]\d+)*", s):
            s = s.replace("ー", "-")
        if min(box[2] - box[0], box[3] - box[1]) < 4:
            return
        if not numeric_label(s) and (sum(c.isalpha() for c in s) < 2
                                     or min(box[2] - box[0], box[3] - box[1]) < 10):
            return
        result.append((s, np.asarray(box, dtype=np.float32) + offset))
    if any(not numeric_label(s) for s, _ in result):
        if exact:
            item["exact_label_parts"] = True
        return result


def reversed_number(item, text, image):
    """가로 구분선 위의 한 줄 제목에서 앞뒤 한쪽에만 붙은 독립 반전 번호판을 찾는다."""
    if not item.get("check_labels") or item.get("class_name") != "free_text":
        return
    match = re.fullmatch(r"(\d{1,2})?([^\W\d_]{2,}[!！]?)(\d{1,2})?", text.strip())
    if not match:
        return
    first, title, last = match.groups()
    if bool(first) == bool(last) or not all(c.isalpha() for c in title.rstrip("!！")):
        return
    if first and re.match(r"(?:年|月|日|時|分|秒|個|本|枚|人|円|万|億|回|歳|キロ|センチ|ミリ|kg|km|cm|mm)", title, re.I):
        return
    x, y, r, b = map(int, item["box"][:4])
    h = b - y
    if h < 12 or r - x < 2 * h or x < 0 or y < 0 or r > image.shape[1] or b >= image.shape[0]:
        return
    # 탐지 상자가 판 가장자리를 자른 경우에도 닫힌 테와 바깥 종이를 확인한다.
    pad = h // 3
    left = max(0, x - pad)
    gray = cv2.cvtColor(image[y:b + h, left:r + pad], cv2.COLOR_RGB2GRAY)
    if len(gray) <= h or not ((gray[h:, x - left:r - left] < 128).mean(axis=1) > .7).any():
        return
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray[:h] < 64).astype(np.uint8))
    panels = [(int(a), int(c), int(w), int(d)) for a, c, w, d, area in stats[1:]
              if .45 * h <= d <= .95 * h and .8 * d <= w <= 1.2 * d and area >= .8 * w * d]
    if len(panels) != 1:
        return
    a, c, w, d = panels[0]
    u, v = a + w, c + d
    if min(a, c, gray.shape[1] - u, h - v) < 2:
        return
    panel = gray[c:v, a:u]
    if (max(edge.mean() for edge in (panel[0], panel[-1], panel[:, 0], panel[:, -1])) > 120
            or min(gray[c - 2, a:u].mean(), gray[v + 1, a:u].mean()) < 210):
        return
    if max(panel[1, 1:-1].max(), panel[-2, 1:-1].max(),
           panel[1:-1, 1].max(), panel[1:-1, -2].max()) >= 120:
        return
    # 밝은 획이 테 안쪽에 닫혀 있고 숫자 높이만큼 이어져야 한다.
    _, _, strokes, _ = cv2.connectedComponentsWithStats((panel >= 210).astype(np.uint8))
    strokes = [(i, j, p, q) for i, j, p, q, size in strokes[1:] if size >= 3]
    if len(strokes) != len(first or last) or any(
            i < 1 or j < 1 or i + p >= w or j + q >= d or q < .35 * d for i, j, p, q in strokes):
        return
    if first:
        edge, gap = x - left - a, gray[c:v, u:u + 2]
        start, end = u + 1, r - left
        outside = gray[c:v, min(x - left, a - 2):a - 1]
    else:
        edge, gap = u + left - r, gray[c:v, a - 2:a]
        start, end = x - left, a - 1
        outside = gray[c:v, u + 1:max(r - left, u + 2)]
    if (not -.5 * d <= edge <= .2 * d or outside.min() < 150
            or gap.min(axis=0).max() < 200 or gap.mean(axis=0).max() < 230):
        return
    # 제목의 위아래와 양옆까지 흰 종이로 둘러싸인 경우에만 나눈다.
    paper = gray[:h, start:end]
    if (paper[0].min() < 225 or paper[-1].min() < 225 or paper[:, 0].mean() < 230
            or paper[:, -1].mean() < 230 or np.median(paper) < 240):
        return
    ys, xs = np.where(paper < 120)
    if (not xs.size or not .65 * d <= np.ptp(ys) + 1 <= 1.25 * d
            or abs(ys.min() + ys.max() + 1 - c - v) > .35 * d
            or not .45 * d <= (np.ptp(xs) + 1) / len(title) <= 1.4 * d):
        return
    box = np.array([left + start, y, left + end, b], dtype=np.float32)
    plate = np.array([left + a - 1, y + c - 1, left + u + 1, y + v + 1], dtype=np.float32)
    parts = [(title, box), (first or last, plate)]
    return parts[::-1] if first else parts
