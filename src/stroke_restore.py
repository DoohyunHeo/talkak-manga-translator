"""배치를 다시 맞추지 않고 원고와 결과의 본획을 비교해 굵기를 조금 늘린다."""
from dataclasses import replace

import cv2
import numpy as np

from src import typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO
from src.font_strokes import glyph_stroke_px, with_stroke_floor
from src.freeform_rows import replay as _replay


def _width(mask):
    ink = mask.astype(np.uint8)
    area = int(ink.sum())
    if area < 64:
        return 0.
    edged = area - int(cv2.erode(np.pad(ink, 1), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).sum())
    return 2. * area / max(1, edged)


def _topology(mask):
    """잉크 연결 성분과 둘러싸인 빈 영역을 세고, 면적 2픽셀 이하인 조각의 크기도 기록한다."""
    pad = np.pad(mask.astype(np.uint8), 1)
    fg, _, fs, _ = cv2.connectedComponentsWithStats(pad, connectivity=8)
    bg, _, bs, _ = cv2.connectedComponentsWithStats(1 - pad, connectivity=4)
    return fg - 1, bg - 2, tuple(sorted(int(a) for a in fs[1:, 4] if a <= 2)), tuple(sorted(int(a) for a in bs[2:, 4] if a <= 2))


def _colored(ink, color, threshold):
    return (ink[..., 3] >= threshold) & (np.abs(ink[..., :3].astype(np.int16) - color).max(axis=2) <= 18)


def _extents(draw, threshold):
    y, x = np.nonzero(np.asarray(draw.layer.getchannel("A")) >= threshold)
    return x + draw.paste_x, y + draw.paste_y


def _source_width(original, paper, element):
    h, w = paper.shape
    l, t, r, b = (int(round(x)) for x in element.text_box[:4])
    if not (1 <= l < r < w - 1 and 1 <= t < b < h - 1):
        return ()
    o, e = original[t:b, l:r], paper[t:b, l:r]
    if min(o.shape) < 12 or o.size > 1000000 or np.mean(e >= 222) < .95:
        return ()
    delta = e.astype(np.int16) - o
    thick = []
    for threshold in (100, 140):
        m = (o <= threshold) & (delta >= 45)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        for j, (x, y, cw, ch, area) in enumerate(stats[1:], 1):
            keep[j] = (area >= 5 and x > 0 and y > 0 and x + cw < r - l and y + ch < b - t)
        body = keep[ids]
        if sum(keep) < 3 or int(body.sum()) < .70 * int(m.sum()):
            return ()
        thick.append(_width(body))
    return tuple(thick)


def restore_source_strokes(ground, image, report, drawn, jobs, fixed):
    """지운 바탕의 밝기, 새 잉크 위치와 본획의 연결 성분 및 빈 영역을 확인해 굵기만 바꾼 후보를 고른다."""
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    if any(e.look_chosen or e.user_edited for e in page.text_elements()):
        return image, drawn
    jmap = {j.index: j for j in jobs}
    rows = {r.index: r for r in report.elements if r.kind == "bubble"}
    keys = tuple(page.line_keys.values())
    og = cv2.cvtColor(page.image_rgb, cv2.COLOR_RGB2GRAY)
    eg = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
    h, w = eg.shape
    result = list(drawn)
    changed = False
    for at, (kind, idx, old) in enumerate(drawn):
        if kind != "bubble" or idx in fixed or idx not in jmap or idx not in rows or old.layer is None:
            continue
        job, row = jmap[idx], rows[idx]
        element, p = page.speech_bubbles[idx].text_element, old.plan
        source = page.copied_from.get(id(element))
        key = page.line_keys.get(id(element))
        if (not source or not key or keys.count(key) != 1 or not source.text_box or source.line_box or
                job.interior is None or not row.final.ok or not old.ink_bbox or p.vertical or p.angle or p.opening or
                p.style.stroke_width != 0 or p.style.item_colors or p.style.min_stroke_px <= 0 or
                max(p.style.color[:3]) > 40 or p.style.hollow_body or any(getattr(element,k,None) for k in
                    ("manual_size", "style_choice", "weight_choice", "size_choice", "font_choice", "offset_choice"))):
            continue
        handwriting = element.font_style == "handwriting" and not p.style.embolden
        # 보통체에서 저장된 획 굵기가 있고 느낌표가 두 개 이상이면 강조 후보로 본다.
        emphatic = (element.font_style == "standard" and bool(element.stroke_weight)
                    and sum(c in "!！" for c in (element.original_text or "")) >= 2)
        if not (handwriting or emphatic):
            continue
        src = _source_width(og, eg, source)
        if not src:
            continue
        color = np.array(p.style.color[:3], np.int16)
        old_a = np.asarray(old.layer)
        body = tuple(_colored(old_a, color, a) for a in (128, 192))
        widths = tuple(map(_width, body))
        minimum = p.style.min_stroke_px if not handwriting else 1.
        if not all(x > 0 and y - x >= minimum for x, y in zip(widths, src)):
            continue
        others = tuple(d for j, (_, _, d) in enumerate(result) if j != at)
        ctx = qa.QAContext((w, h), job.safe_rect, interior=job.interior,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO, occupied=others, full_ink=True)
        if not qa.evaluate(old, ctx).ok:
            continue
        cleared = np.zeros((h, w), np.uint8)
        for d in others:
            if d.layer is None:
                continue
            x, y = _extents(d, 1)
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            cleared[y[valid], x[valid]] = 1
        x, y = _extents(old, 1)
        if (not len(x) or np.any(x < 0) or np.any(x >= w) or np.any(y < 0) or np.any(y >= h)):
            continue
        before = np.zeros_like(cleared); before[y, x] = 1
        close = cv2.dilate(cleared, np.ones((3, 3), np.uint8))
        need = tuple(_topology(x) for x in body)
        current = glyph_stroke_px(p.font_path,p.font_size,p.style)
        if not current:
            continue
        winner = None
        for inc in (.25, .50, .75):
            trial = replace(p, style=with_stroke_floor(p.style, current + inc))
            new = qa.render_plan(trial)
            if new.layer is None or not qa.evaluate(new, ctx).ok:
                continue
            x, y = _extents(new, 1)
            if (not len(x) or np.any(x < 0) or np.any(x >= w) or np.any(y < 0) or np.any(y >= h)):
                continue
            added = before[y, x] == 0
            if np.any((eg[y, x] < 222)[added]) or np.any(close[y, x][added]):
                continue
            raw = np.asarray(new.layer)
            masks = tuple(_colored(raw, color, a) for a in (128, 192))
            sizes = tuple(map(_width, masks))
            if (tuple(_topology(x) for x in masks) != need
                    or min(v-u for u,v in zip(widths,sizes)) < .06
                    or any(q > goal for q,goal in zip(sizes,src))):
                continue
            winner = new
            break
        if winner is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        changed = True
        result[at] = kind,idx,winner
        row.plan_after, row.strategy = winner.plan,"conservative_source_stroke"
        row.final = qa.evaluate(winner,ctx)
    return (_replay(ground,result), result) if changed else (image,drawn)
