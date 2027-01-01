"""끊었다가 되풀이한 첫마디가 독립된 큰 세로 단일 때 가로 첫 줄의 강세를 살린다."""
import re
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import config, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO
from src.data_models import TranslationStatus
from src.freeform_rows import replay as _replay
from src.job_finalize import with_text_margin as _with_text_margin

_CONTRAST = 1.4
_COLUMN_GAP = 0.5
_MAX_WEIGHT = 2.0


def _echo(source, plan):
    """두 언어에서 각자 첫마디를 다시 시작하고 저장 답의 첫 어절이 첫 줄을 채웠는지 본다."""
    if (source.user_edited or source.translation_status != TranslationStatus.TRANSLATED
            or source.unsure_reading or source.line_box is not None or not source.translated_text):
        return None
    original = re.match(r"([ぁ-ゖァ-ヺー]+)[、，,]\s*\1[ぁ-ゖァ-ヺー一-鿿]", source.original_text or "")
    answer = re.match(r"([가-힣]+)[,，]\s+\1[가-힣]", source.translated_text)
    first, _, rest = plan.text.partition("\n")
    if (not original or not answer or not rest or first != source.translated_text.split()[0]
            or plan.text.split() != source.translated_text.split()):
        return None
    return len(original[1])


def _width(mask):
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return 2 * np.count_nonzero(mask) / max(1, sum(cv2.arcLength(c, True) for c in contours))


def _columns(original, ground, box, count):
    """지운 본획을 가로 빈틈에서 두 단으로 가르고 몸통 높이와 획 폭을 비교한다."""
    x, y, r, b = map(int, box[:4])
    if not (0 <= x < r <= ground.shape[1] and 0 <= y < b <= ground.shape[0]):
        return None
    src = cv2.cvtColor(original[y:b, x:r], cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(ground[y:b, x:r], cv2.COLOR_RGB2GRAY)
    ink = (src < paper // 2).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    if len(stats) < 2:
        return None
    min_area = stats[1:, 4].max() / 6
    bodies = []
    for i, (left, top, w, h, area) in enumerate(stats[1:], 1):
        if area < min_area:
            continue
        if (min(left, top) == 0 or left + w == ink.shape[1] or top + h == ink.shape[0]
                or min(w, h) < 0.6 * max(w, h) or not 0.15 <= area / (w * h) <= 0.8):
            return None
        part = labels[top:top + h, left:left + w] == i
        bodies.append((left, top, left + w, top + h, h, _width(part.astype(np.uint8))))
    if len(bodies) < count + 2:
        return None
    bodies.sort(key=lambda c: c[0], reverse=True)
    lead, main = bodies[:count], bodies[count:]
    for band in (lead, main):
        band.sort(key=lambda c: c[1])
        if (max(c[0] for c in band) >= min(c[2] for c in band)
                or any(a[3] >= b[1] for a, b in zip(band, band[1:]))):
            return None
    height = np.median([c[4] for c in main])
    gap = min(c[0] for c in lead) - max(c[2] for c in main)
    if (gap < _COLUMN_GAP * height or lead[-1][3] >= main[0][1]
            or min(c[4] for c in lead) < _CONTRAST * height
            or min(c[5] for c in lead) < _CONTRAST * np.median([c[5] for c in main])):
        return None
    return int(min(c[4] for c in lead)), float(min(c[5] for c in lead)), height


def _native_pass(rendered, ctx):
    # 원축에서 알파가 0보다 큰 화소를 보아, 옅은 가장자리도 검수와 별도로 확인한다.
    a = rendered.layer.getchannel("A")
    box = a.getbbox()
    if box is None:
        return False
    x, y = rendered.paste_x, rendered.paste_y
    l, t, r, b = box
    left, top = x + l, y + t
    mask = np.asarray(a)[t:b, l:r] > 0
    if qa.pixels_outside(mask, left, top, (0, 0, *ctx.img_size)):
        return False
    if ctx.interior is None or qa.pixels_off_shape(mask, left, top, ctx.safe_rect, ctx.interior, 1.0):
        return False
    for other in ctx.occupied:
        if other.layer is None:
            continue
        m = other.layer.getchannel("A")
        q = m.getbbox()
        if q is None:
            continue
        px, py = other.paste_x, other.paste_y
        ax, ay = max(left, px + q[0]), max(top, py + q[1])
        bx, by = min(x + r, px + q[2]), min(y + b, py + q[3])
        if (ax < bx and ay < by and np.any(mask[ay-top:by-top, ax-left:bx-left] &
                (np.asarray(m)[ay-py:by-py, ax-px:bx-px] > 0))):
            return False
    return True


def _ink_width(mask):
    """잉크 넓이의 두 배를 가로·세로 경계 길이의 합으로 나눈다."""
    padded = np.pad(mask, 1)
    edge = sum(np.count_nonzero(np.diff(padded, axis=axis)) for axis in (0, 1))
    return 2 * np.count_nonzero(mask) / max(1, edge)


def _separated(old, new):
    """첫 행 아래에 빈 띠가 있고 그 아래의 모든 화소가 그대로인지 확인한다."""
    p = old.plan
    split = round(p.center_y - (p.text.count("\n") - 1) * p.font_size * p.style.line_spacing / 2)
    tails = []
    heads = []
    for layer in (old, new):
        cut = split - layer.paste_y
        alpha = np.asarray(layer.layer.getchannel("A"))
        if not 0 < cut < len(alpha) or alpha[cut].any():
            return False
        top, bottom = alpha[:cut], alpha[cut:]
        rows = np.flatnonzero((top >= 128).any(axis=1))
        following = np.flatnonzero((bottom >= 128).any(axis=1))
        if not rows.size or not following.size:
            return False
        h = int(rows[-1] - rows[0] + 1)
        heads.append((h, cut + following[0] - rows[-1], _ink_width(top >= 128) / h))
        box = layer.layer.getchannel("A").crop((0, cut, layer.layer.width, layer.layer.height)).getbbox()
        l, t, r, b = box
        tails.append((layer.paste_x + l, t, r - l, b - t, layer.layer.crop((l, cut + t, r, cut + b)).tobytes()))
    before, after = heads
    return (tails[0] == tails[1] and after[0] >= before[0] * _CONTRAST
            and after[1] >= before[1] and after[2] > before[2])


def emphasize_openings(ground, image, report, drawn, jobs, excluded):
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    counts = Counter(page.line_keys.values())
    rows = {e.index: e for e in report.elements if e.kind == "bubble"}
    result = drawn.copy()
    changed = False
    bubbles = {j.index: j for j in jobs}
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "bubble":
            continue
        job = bubbles[index]
        plan, row = old.plan, rows[index]
        style = plan.style
        if (index in excluded or job.fixed_size or job.interior is None or not old.ink_bbox or row.unresolved
                or plan.angle or plan.vertical or plan.align != "center" or plan.anchor != "mm" or "\n" not in plan.text
                or style.stroke_width or style.item_colors or style.embolden or style.hollow_body
                or style.outer_color or not style.stroke_per_em or max(style.color) >= 128):
            continue
        item = page.speech_bubbles[index].text_element
        source = page.copied_from.get(id(item))
        if (not source or source.text_box is None or counts[page.line_keys[id(item)]] != 1
                or item.translated_text != source.translated_text):
            continue
        count = _echo(source, plan)
        contrast = _columns(page.image_rgb, ground, source.text_box, count) if count else None
        if not contrast:
            continue
        height, stroke, body = contrast
        # 본문은 두고 첫 줄만 원고의 높이와 두 단의 실측 비율 안에서 키운다.
        size = min(height, round(plan.font_size * height / body), config.MAX_FONT_SIZE)
        if size <= plan.font_size:
            continue
        floor = min(stroke, size * style.stroke_per_em * _MAX_WEIGHT)
        candidate = replace(plan, opening=(size, floor), initial_bbox=None)
        row.renders += 1
        larger = qa.render_plan(candidate)
        bound = _with_text_margin(job.safe_rect, size, job.margin_ratio)
        ctx = qa.QAContext(image.size, bound, interior=job.interior, full_ink=True,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO * size / plan.font_size,
                           occupied=tuple(layer for n, (_, _, layer) in enumerate(result) if n != at))
        final = qa.evaluate(larger, ctx)
        if not larger.ink_bbox or not final.ok or not _native_pass(larger, ctx) or not _separated(old, larger):
            continue
        # 검수 문턱보다 옅은 알파도 쪽 경계와 지운 바탕의 별도 검사에 넣는다.
        al = larger.layer.getchannel("A")
        ax, ay, ar, ab = al.getbbox()
        x, y, r, b = larger.paste_x + ax, larger.paste_y + ay, larger.paste_x + ar, larger.paste_y + ab
        if any(other.ink_bbox and other.ink_bbox[0] <= r and x <= other.ink_bbox[2]
               and other.ink_bbox[1] <= b and y <= other.ink_bbox[3] for other in ctx.occupied):
            continue
        if x <= 0 or y <= 0 or b >= ground.shape[0] or r >= ground.shape[1]:
            continue
        gray = cv2.cvtColor(ground[y - 1:b + 1, x - 1:r + 1], cv2.COLOR_RGB2GRAY)
        if np.any(cv2.erode(gray, np.ones((3, 3), np.uint8))[1:-1, 1:-1][np.asarray(al)[ay:ab, ax:ar] > 0] < 224):
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        result[at] = ("bubble", index, larger)
        row.final, row.plan_after, row.strategy = final, larger.plan, "opening_emphasis"
        changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)
