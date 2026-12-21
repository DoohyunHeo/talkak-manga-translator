"""말풍선 안에서 글 구획과 독립된 숫자 행의 자리를 복원한다."""
from collections import Counter
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image

from src import config, phrase_rules, typeset_qa as qa
from src.apart_texts import PIECE_SMALL_RATIO, TextSlot, MIN_LINE_HEIGHT as _MIN_LINE_HEIGHT, line_spans as _line_spans, runs as _runs
from src.break_marks import tight_boundaries
from src.data_models import TranslationStatus
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.freeform_rows import (
    MAX_ROWS as _MAX_ROWS, inside as _inside, matched_parts as _matched_parts, overlaps as _overlaps, replay as _replay, source_parts as _source_parts, support as _support, surface as _surface, tokens as _tokens,
)
from src.text_filters import numeric_label
from src.text_fitting import policy_floor_size
from src.text_layout import reads_across as _reads_across
from src.text_wrapping import count_name_breaks, count_name_halvings


def _cells(original, ground, box):
    """지운 검은 획만 남기고 상자 끝에 걸친 선과 작은 점을 뺀다."""
    x, y, r, b = map(round, box)
    if not (0 <= x < r <= ground.shape[1] and 0 <= y < b <= ground.shape[0] and r-x > b-y):
        return
    gray = cv2.cvtColor(original[y:b, x:r], cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(ground[y:b, x:r], cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < paper // 2).astype(np.uint8))
    a, t, w, h, area = stats.T
    keep = (a > 0) & (a+w < r-x) & (t > 0) & (t+h < b-y) & (area >= max(12, 0.0004 * gray.size))
    ink = keep[labels].astype(np.uint8)
    bands = _runs(ink.any(axis=1))
    if not 2 <= len(bands) <= _MAX_ROWS:
        return
    cells = []
    for i, (top, end) in enumerate(bands):
        strip = ink[top:end]
        left, _, width, height = cv2.boundingRect(strip)
        if height < _MIN_LINE_HEIGHT or not _reads_across((0, 0, width, height), 0):
            return
        spans = []
        if i < len(bands)-1:
            # 테 안의 흰 부분이 줄을 가로지르면 그 높이로 글자 사이의 빈칸을 잰다.
            filled = np.pad(strip, 1)
            cv2.floodFill(filled, None, (0, 0), 1)
            _, start, inner, body = cv2.boundingRect(1-filled)
            if inner >= PIECE_SMALL_RATIO * width and body >= PIECE_SMALL_RATIO * height:
                top += start-1
                end = top + body
            spans = _line_spans(gray[top:end], ink[top:end] * 255, 0, end-top)
        for lo, hi in spans or [(left, left+width)]:
            cells.append(TextSlot((x+lo, y+top, x+hi, y+end), i, ink[top:end, lo:hi]))
    # 다른 줄보다 큰 숫자 행과 좌우로 갈라진 줄이 함께 있거나 모든 행이 멀리 떨어져야 한다.
    last = cells[-1].box
    if len(cells) > len(bands):
        if max(s.box[3]-s.box[1] for s in cells[:-1]) >= PIECE_SMALL_RATIO * (last[3]-last[1]):
            return
    elif any(b[1]-a[3] <= max(a[3]-a[1], b[3]-b[1]) for a, b in pairwise(s.box for s in cells)):
        return
    return cells


def _parts(source, text, plan, slots):
    """원문과 번역에서 숫자 표기를 대조하고 나머지 구획은 기존 어절 경계를 지킨다."""
    parts, _ = _matched_parts(source, text, slots)
    if parts and " ".join(parts) == text and not any(numeric_label(p) for p in parts):
        return parts
    if len({s.row for s in slots}) == len(slots):
        return
    lines = plan.text.splitlines()
    tail = text.split()[-1]
    if (not lines or not numeric_label(tail) or not source.endswith(tail) or not lines[-1].endswith(" " + tail)
            or _tokens(source) != _tokens(tail) or _tokens(text) != _tokens(tail)):
        return
    # 숫자 행의 독립된 획 묶음과 표기의 길이를 대조한다.
    columns = _runs(slots[-1].mask.any(axis=0))
    if not sum(c.isdecimal() for c in tail) <= len(columns) <= len(tail):
        return
    lines[-1] = lines[-1][:-len(tail)].rstrip()
    if len(lines) != len(slots)-1 or not _source_parts(source[:-len(tail)], slots[:-1]):
        return
    parts = [*lines, tail]
    if " ".join(parts) != text or not all(any(c.isalpha() for c in p) for p in lines):
        return
    tight = tight_boundaries(text)
    cuts = np.cumsum([len("".join(line.split())) for line in lines])
    wrapped = "\n".join(parts)
    if (any(tight.get(pos, 0) >= phrase_rules.GUARD_MIN_WEIGHT for pos in cuts)
            or count_name_breaks(text, wrapped) or count_name_halvings(text, wrapped)):
        return
    return parts


def _fit(plan, text, box, bounds):
    """기존 글꼴과 장평으로 한 줄을 그리고 본획 중심을 원문에 맞춘다."""
    x, y, r, b = box
    floor = max(config.MIN_READABLE_TEXT_SIZE, policy_floor_size(b-y))
    for size in range(min(int(plan.font_size), b-y), floor-1, -1):
        layer = qa.render_plan(replace(plan, text=text, font_size=size, center_x=(x+r)/2,
                                       center_y=(y+b)/2, initial_bbox=None))
        if not layer.ink_bbox:
            return
        a, t, c, u = layer.ink_bbox
        layer = layer.shifted((x+r-a-c)//2, (y+b-t-u)//2)
        if u-t <= b-y and _inside(_support(layer), bounds):
            return layer, min(int(plan.font_size), b-y)-size+1


def _compose(page, ground, previous, slots, parts, ctx, occupied):
    """구획마다 검수한 뒤 원래 말풍선 한 레이어로 합친다."""
    plan = previous.plan
    gray = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
    layers, details, renders = [], [], 0
    for i, (slot, part) in enumerate(zip(slots, parts, strict=True)):
        x, y, r, b = slot.box
        pad = (b-y)//2
        left, right = max(ctx.safe_rect[0], x-pad), min(ctx.safe_rect[2], r+pad)
        if i and slots[i-1].row == slot.row:
            left = max(left, (slots[i-1].box[2]+x)//2)
        if i+1 < len(slots) and slots[i+1].row == slot.row:
            right = min(right, (r+slots[i+1].box[0])//2)
        margin = round((b-y) * max(0, plan.style.line_spacing-1) / 2)
        bounds = left, max(y-margin, ctx.safe_rect[1]), right, min(b+margin, ctx.safe_rect[3])
        if numeric_label(part):
            if not i or i != len(slots) - 1 or slots[i-1].row == slot.row:
                return
            # 번역이 같은 숫자는 행간 안에서 원고의 망점과 가장자리까지 되살린다.
            margin = min(y-slots[i-1].box[3], pad)//2
            bounds = x-margin, y-margin, r+margin, b+margin
            if not _inside(bounds, ctx.safe_rect):
                return
            a, t, c, u = bounds
            crop = page.image_rgb[t:u, a:c]
            if not (ground[t:u, a:c] == 255).all() or not (crop == crop[:, :, :1]).all():
                return
            alpha = Image.fromarray(255-crop[:, :, 0])
            image = Image.new("RGBA", alpha.size)
            image.putalpha(alpha)
            kept = replace(plan, text=part, font_size=b-y, center_x=(x+r)/2, center_y=(y+b)/2, initial_bbox=None)
            layer = qa.RenderedText(kept, image, a, t, bounds, *qa.ink_mask(image))
        else:
            fit = _fit(plan, part, slot.box, bounds)
            if not fit:
                return
            layer, attempts = fit
            renders += attempts
        if not layer.ink_bbox:
            return
        support = _support(layer)
        check = qa.evaluate(layer, ctx)
        l, t, r, b = support
        lx, ly = l-layer.paste_x, t-layer.paste_y
        native = np.asarray(layer.layer.getchannel("A"))[ly:ly+b-t,lx:lx+r-l] > 0
        if (not check.ok or not _inside(support, bounds)
                or qa.pixels_off_shape(native, l, t, ctx.safe_rect, ctx.interior, 1.0)
                or any(_overlaps(support, rect) for rect in occupied)
                or not _surface(gray, bounds, layer, previous)):
            return
        occupied.append(support)
        layers.append(layer)
        details.append(dict(index=i, size=layer.plan.font_size, box=slot.box, safe=bounds, support=support,
                            ink=layer.ink_bbox, clipped=check.clipped_px, outside=check.outside_px,
                            collision=check.collision_px))
    x, y, r, b = ctx.safe_rect
    canvas = Image.new("RGBA", (r-x, b-y))
    for layer in layers:
        canvas.alpha_composite(layer.layer, (layer.paste_x-x, layer.paste_y-y))
    rows = [" ".join(p for s, p in zip(slots, parts) if s.row == i) for i in range(slots[-1].row+1)]
    combined = replace(plan, text="\n".join(rows), font_size=max(d["size"] for d in details), initial_bbox=None)
    result = qa.RenderedText(combined, canvas, x, y, ctx.safe_rect, *qa.ink_mask(canvas))
    check = qa.evaluate(result, ctx)
    if check.ok:
        return result, check, details, renders


def place_bubble_rows(ground, image, report, drawn, jobs, skip):
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    jobs = {job.index: job for job in jobs}
    counts = Counter(page.line_keys.values())
    result = drawn.copy()
    changed = False
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "bubble" or index in skip:
            continue
        job, plan = jobs[index], old.plan
        e = page.speech_bubbles[index].text_element
        key = page.line_keys[id(e)]
        source = page.copied_from.get(id(e))
        text = e.translated_text or ""
        if (source is None or source.translation_status != TranslationStatus.TRANSLATED
                or not key.startswith("b") or counts[key] != 1 or source.user_edited or e.unsure_reading
                or e.user_edited or e.line_box or e.furigana or e.break_marks or not rewrap_allowed(e) or job.fixed_size
                or source.translated_text != text or not old.ink_bbox or plan.vertical or plan.angle
                or abs(e.angle) > config.MIN_ROTATION_ANGLE or job.interior is None
                or job.element.room is None or not job.safe_rect
                or plan.style.item_colors or max(plan.style.color[:3]) >= 128 or plan.anchor != "mm"
                or len(text.split()) < 2 or plan.text.split() != text.split()
                or not _tokens(text)):
            continue
        slots = _cells(page.image_rgb, ground, e.text_box)
        if not slots:
            continue
        parts = _parts(e.original_text or "", text, plan, slots)
        if not parts:
            continue
        others = tuple(layer for n, (_, _, layer) in enumerate(result) if n != at)
        occupied = [b.bubble_box for i, b in enumerate(page.speech_bubbles) if i != index]
        occupied.extend(page.untouched_boxes)
        occupied.extend(t.text_box for t in page.freeform_texts)
        occupied.extend(filter(None, map(_support, others)))
        if not _inside(job.safe_rect, (0, 0, *image.size)):
            continue
        ctx = qa.QAContext(image.size, job.safe_rect, occupied=others, interior=job.interior,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO, full_ink=True)
        placed = _compose(page, ground, old, slots, parts, ctx, occupied)
        if not placed:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        layer, check, details, renders = placed
        row = next(r for r in report.elements if (r.kind, r.index) == (kind, index))
        row.renders += renders
        row.plan_after, row.final, row.strategy = layer.plan, check, "separate_rows"
        report.pieces[key], report.row_decisions[key] = details, "placed"
        result[at] = (kind, index, layer)
        changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)
