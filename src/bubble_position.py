"""말풍선에서 선에 닿은 대사를 원문 본획 쪽으로 옮겨 본다."""
from collections import Counter
from dataclasses import replace
from itertools import permutations

import cv2
import numpy as np

from src.alpha_contact import alpha_mask, touches
from src.text_renderer import measure_text
from src import bubble_shape, config, job_finalize, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.freeform_rows import replay as _replay
from src.page_consistency import DIALOGUE_STYLES


_AXIS_STEPS = 32
_BODY_ALPHA = 160
_BODY_LUMA = 80
_DARK_LINE = 100


def _offsets(dx, dy, box):
    """각 축에서 글 폭·높이의 절반 안으로 옮겨 원고 중심에 가까운 순서로 검사한다."""
    def axis(delta, span):
        limit = min(abs(round(delta)), span // 2)
        step = max(1, (limit + _AXIS_STEPS - 1) // _AXIS_STEPS)
        return [n if delta >= 0 else -n for n in range(limit, -1, -step)] + [0]

    x, y, r, b = box
    moves = {(i, j) for i in axis(dx, r - x) for j in axis(dy, b - y) if i or j}
    return sorted(moves, key=lambda p: ((p[0] - dx) ** 2 + (p[1] - dy) ** 2, p))


def _near_other(layer, others):
    x, y = layer.paste_x, layer.paste_y
    for other in others:
        if other.layer is None:
            continue
        u, v = other.paste_x, other.paste_y
        if (x <= u + other.layer.width and u <= x + layer.layer.width
                and y <= v + other.layer.height and v <= y + layer.layer.height):
            return True
    return False


def _relieve(old, job, ctx, original, gray, before):
    dist, left, top = job.interior
    h, w = dist.shape
    paper = gray[top:top + h, left:left + w]
    source = cv2.cvtColor(original[top:top + h, left:left + w], cv2.COLOR_RGB2GRAY)
    tx, ty, tr, tb = job.element.text_box[:4]
    x, y, r, b = map(round, (tx, ty, tr, tb))
    x, y, r, b = x - left, y - top, r - left, b - top
    if not (0 < x < r < w and 0 < y < b < h):
        return None
    # 원고 글 상자 밖까지 이어진 선은 지운 바탕에서 사라졌어도 경계에 넣는다.
    dark = source < bubble_shape.INNER_WHITE
    _, labels = cv2.connectedComponents(dark.astype(np.uint8))
    dark[y:b, x:r] = False
    lines = np.isin(labels, np.unique(labels[dark]))
    erased = (source < paper // 2) & ~lines
    sy, sx = np.nonzero(erased[y:b, x:r])
    alpha = np.asarray(old.layer.getchannel("A"))
    ink = alpha >= qa.INK_ALPHA_THRESHOLD
    body = (alpha >= _BODY_ALPHA) & (np.asarray(old.layer.convert("L")) < _BODY_LUMA)
    by, bx = np.nonzero(body)
    if not bx.size or sx.size < max(1, old.plan.font_size) or not np.ptp(sx) or not np.ptp(sy):
        return None
    ox, oy = old.paste_x - left, old.paste_y - top
    dx, dy = x + sx.mean() - ox - bx.mean(), y + sy.mean() - oy - by.mean()
    walls = paper < bubble_shape.INNER_WHITE
    ay, ax = np.nonzero(alpha)
    xmin, xmax, ymin, ymax = ax.min(), ax.max(), ay.min(), ay.max()
    if (ox + xmin < 0 or oy + ymin < 0 or ox + xmax >= w or oy + ymax >= h
            or not walls[oy + by, ox + bx].any()):
        return None

    # 본획과 테가 새로 다른 선에 닿지 않게 기존 접점까지의 거리도 잰다.
    lost = lines & ~walls
    clear = ~(walls | lines)
    gap = cv2.distanceTransform(clear.astype(np.uint8), cv2.DIST_L2, 5)
    _, parts = cv2.connectedComponents((~clear).astype(np.uint8))
    touched = np.unique(parts[oy + ay, ox + ax])
    new_part = ~np.isin(parts, touched) & ~clear
    prior = np.ones_like(paper)
    prior[oy + ay, ox + ax] = clear[oy + ay, ox + ax]
    reach = cv2.distanceTransform(prior, cv2.DIST_L2, 5)
    margin = max(1., old.plan.font_size * OUTLINE_MARGIN_RATIO)
    outside = dist < margin
    if ctx.safe_rect is not None:
        l, t, right, bottom = ctx.safe_rect
        yy, xx = np.ogrid[top:top + h, left:left + w]
        outside |= (xx < l) | (xx >= right) | (yy < t) | (yy >= bottom)
    masks = [(by, bx), np.nonzero(ink), (ay, ax)]
    if (ink & ~body).any():
        masks.append(np.nonzero(ink & ~body))

    def contacts(u, v):
        counts = []
        for ys, xs in masks:
            at = (ys + v, xs + u)
            counts.extend((walls[at].sum(), (paper[at] < _DARK_LINE).sum(), lines[at].sum(),
                           lost[at].sum(), outside[at].sum(), -gap[at].min()))
        return np.asarray(counts)

    base = contacts(ox, oy)
    full = replace(ctx, full_ink=True)
    visible = qa.evaluate(old, full)
    best = score = None
    x1, y1, x2, y2 = old.ink_bbox
    rx, ry = (tx + tr - x1 - x2) / 2, (ty + tb - y1 - y2) / 2
    cx, cy = round(old.plan.center_x) - left, round(old.plan.center_y) - top
    for i, j in _offsets(dx, dy, old.ink_bbox):
        if (rx - i) ** 2 + (ry - j) ** 2 > rx ** 2 + ry ** 2:
            continue
        u, v = ox + i, oy + j
        if u + xmin < 0 or v + ymin < 0 or u + xmax >= w or v + ymax >= h:
            continue
        if not (0 <= cx + i < w and 0 <= cy + j < h and dist[cy + j, cx + i] >= margin):
            continue
        if walls[v + by, u + bx].sum() >= base[0]:
            continue
        at = (v + ay, u + ax)
        if ((reach[at] > old.plan.font_size) & ~clear[at]).any() or new_part[at].any():
            continue
        hits = contacts(u, v)
        if (hits > base).any():
            continue
        new = old.shifted(i, j)
        final = qa.evaluate(new, ctx)
        if not qa.improves(final, before) or not qa.improves(qa.evaluate(new, full), visible):
            continue
        if _near_other(new, ctx.occupied):
            continue
        # 본획 접촉이 적고 흐린 가장자리까지 선을 비우는 후보를 먼저 쓴다.
        rank = (hits[0], hits[1], np.count_nonzero(~clear[at]), final.outside_px)
        if score is None or rank < score:
            score, best = rank, (new, final)
            if not any(rank):
                break
    return best


def ease_contacts(ground, gray, image, report, drawn, jobs, groups, screens):
    """검수 여백을 벗어나고 지운 그림의 선에 닿은 자동 대사만 같은 레이어로 다시 놓는다."""
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    fixed = screens | {i for group in groups for i in group}
    rows = {row.index: row for row in report.elements if row.kind == "bubble" and row.final.outside_px}
    if not rows:
        return image, drawn
    counts = Counter(page.line_keys.values())
    result = drawn.copy()
    changed = False
    by_index = {j.index: j for j in jobs}
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "bubble" or index not in rows or index in fixed:
            continue
        job = by_index[index]
        e = job.element
        if (e.text_box is None or job.interior is None or not old.ink_bbox
                or job.fixed_size or job.emphasis or job.displaced or e.user_edited
                or e.font_style not in DIALOGUE_STYLES or old.plan.vertical
                or old.plan.align != "center" or old.plan.anchor != "mm" or old.plan.style.item_colors):
            continue
        element = page.speech_bubbles[index].text_element
        if counts[page.line_keys[id(element)]] != 1:
            continue
        safe = job.safe_rect
        if e.room is None:
            safe = job_finalize.with_text_margin(safe, old.plan.font_size, job.margin_ratio)
        ctx = qa.QAContext(image.size, safe, interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO,
                           occupied=tuple(layer for n, (_, _, layer) in enumerate(result) if n != at))
        row = rows[index]
        if row.final.clipped_px or row.final.collision_px or qa.evaluate(old, ctx) != row.final:
            continue
        found = _relieve(old, job, ctx, page.image_rgb, gray, row.final)
        if found is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        new, row.final = found
        row.plan_after = new.plan
        if "placement" not in row.strategy:
            row.strategy = "placement" if row.strategy == "none" else row.strategy + "+placement"
        result[at] = kind, index, new
        changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)


def _rim_span(original, paper, cx, cy, size):
    """글 중심을 지나는 좁은 세로 띠에서 원고와 지운 그림 모두에 있는 말풍선 위아래 테를 찾는다."""
    h, w = paper.shape
    radius = max(3, min(5, round(size * .12)))
    aperture = range(cx - radius, cx + radius + 1)
    if not (radius <= cx < w - radius and 3 <= cy < h - 3):
        return None
    tops, lows = [], []
    for x in aperture:
        white = paper[:, x] >= 220
        if not white[cy]:
            return None
        upper = np.flatnonzero(~white[:cy])
        lower = np.flatnonzero(~white[cy:])
        if not len(upper) or not len(lower):
            return None
        u, d = int(upper[-1]) + 1, int(lower[0]) + cy
        if u < 3 or d > h - 3 or not (u < cy < d):
            return None
        for p, q in ((u - 3, u), (d, d + 3)):
            if not np.any((original[p:q, x] <= 155) & (paper[p:q, x] <= 155)):
                return None
        tops.append(u)
        lows.append(d)
    u, d = int(np.median(tops)), int(np.median(lows))
    if max(max(tops) - min(tops), max(lows) - min(lows)) > max(2, round(.035 * (d - u))):
        return None
    if d - u < 3 * size:
        return None
    return u, d


def _source_glyph_span(original, paper, box, bound, size):
    """지워진 원고 글자의 세로 범위를 재고, 원고 글 상자 밖으로 이어진 덩어리는 뺀다."""
    h, w = paper.shape
    l, t, r, b = map(round, box[:4])
    upper, lower = bound
    if not (3 <= l < r <= w - 3 and 3 <= t < b <= h - 3
            and upper <= t < b <= lower and b - t >= (r - l) * 1.4):
        return None
    source = original[t - 3:b + 3, l - 3:r + 3]
    ground = paper[t - 3:b + 3, l - 3:r + 3]
    ink = (source <= 140) & ((ground.astype(np.int16) - source) >= 45)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    src_gray_dark = source <= 140
    m, original_parts = cv2.connectedComponents(src_gray_dark.astype(np.uint8), connectivity=8)
    pad = np.ones_like(ink)
    pad[3:-3, 3:-3] = False
    outside = np.zeros(m, dtype=bool)
    outside[original_parts[pad]] = True
    outside[0] = False
    touches = np.zeros(n, dtype=bool)
    touches[labels[outside[original_parts]]] = True
    # 원고에서 상자 밖과 이어진 잉크 조각을 한 번에 표시한다.
    x, y, width, height, area = stats.T
    valid = ((area >= max(4, size // 3)) & (x >= 3) & (y >= 3)
             & (x + width <= r - l + 3) & (y + height <= b - t + 3) & ~touches)
    valid[0] = False
    selected = valid[labels]
    if not valid.any() or selected.sum() < max(12, size * 2):
        return None
    ys = np.flatnonzero(np.count_nonzero(selected, axis=1) >= 2)
    if len(ys) < max(5, size):
        return None
    return int(ys[0]) + t - 3, int(ys[-1]) + t - 2


def _center_proposal(old, job, source, ctx, original, paper, row, peer):
    if old.layer is None or old.plan.vertical or old.plan.angle or old.plan.anchor != "mm" or old.plan.align != "center":
        return None
    if job.interior is None or not row.final.ok or qa.evaluate(old, ctx) != row.final:
        return None
    l, t, r, b = old.ink_bbox
    s = old.plan.font_size
    cx, cy = round((l + r) / 2), round((t + b) / 2)
    if abs((source.text_box[0] + source.text_box[2]) / 2 - cx) > s:
        return None
    bounds = _rim_span(original, paper, cx, cy, s)
    if bounds is None:
        return None
    upper, lower = bounds
    span = lower - upper
    ref = _source_glyph_span(original, paper, source.text_box, bounds, s)
    if ref is None:
        return None
    goal = (upper + lower) / 2
    src_center = (ref[0] + ref[1]) / 2
    # 원고 글이 눈에 띄게 위에 있으면 그 배치를 따른다.
    if abs(src_center - goal) > .075 * span or ref[1] - ref[0] < (b - t) + .12 * span:
        return None
    delta = round(goal - (t + b) / 2)
    min_delta = max(6, round(.34 * s), round(.06 * span))
    if not min_delta <= delta <= 2 * s:
        return None
    dist, rx, ry = job.interior
    alpha = np.asarray(old.layer.getchannel("A"))
    ys, xs = np.nonzero(alpha)
    if not len(xs):
        return None
    gx, gy = xs + old.paste_x, ys + old.paste_y
    xx, yy = gx - rx, gy - ry
    if xx.min() < 0 or yy.min() < 0 or xx.max() >= dist.shape[1] or yy.max() >= dist.shape[0]:
        return None
    full_ctx = replace(ctx, full_ink=True)
    before_full = qa.evaluate(old, full_ctx)
    e_before = paper[gy, gx]
    for dy in range(delta, min_delta - 1, -1):
        shifted = yy + dy
        if (shifted.max() >= dist.shape[0] or gy.max() + dy >= lower
                or np.any(dist[shifted, xx] < max(1, s * OUTLINE_MARGIN_RATIO))):
            continue
        e_after = paper[gy + dy, gx]
        if (e_after < 175).any() or np.count_nonzero(e_after < 220) > np.count_nonzero(e_before < 220):
            continue
        moved = old.shifted(0, dy)
        post = qa.evaluate(moved, ctx)
        after_full = qa.evaluate(moved, full_ctx)
        if (not post.ok or any(getattr(after_full, k) > getattr(before_full, k)
                               for k in ("clipped_px", "outside_px", "collision_px"))
                or _near_other(moved, tuple(x for x in ctx.occupied if x is not peer))):
            continue
        return moved, post
    return None


def balance_source_center(ground, gray, image, report, drawn, jobs, groups, fixed):
    """글꼴·줄바꿈·레이어는 그대로 두고, 원고에서 가운데에 놓인 것이 확인된 대사만 세로로 옮긴다."""
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    locked = set(fixed)
    peers = {i: {j for group in groups if i in group for j in group if j != i}
             for group in groups for i in group}
    paired_done = set()
    rows = {row.index: row for row in report.elements if row.kind == "bubble" and row.final.ok}
    by_index = {job.index: job for job in jobs}
    counts = Counter(page.line_keys.values())
    original = cv2.cvtColor(page.image_rgb, cv2.COLOR_RGB2GRAY)
    layers = drawn.copy()
    changed = False
    for at, (kind, i, old) in enumerate(drawn):
        if kind != "bubble" or i in locked or i not in rows or i not in by_index or not old.ink_bbox:
            continue
        job, row = by_index[i], rows[i]
        e = job.element
        element = page.speech_bubbles[i].text_element
        key = page.line_keys.get(id(element))
        source = page.copied_from.get(id(element))
        if (source is None or source.text_box is None or source.line_box is not None or source.user_edited
                or e.user_edited or e.font_style not in DIALOGUE_STYLES
                or job.fixed_size or job.displaced or job.emphasis or key is None or counts[key] != 1
                or source.translated_text != e.translated_text or old.plan.style.item_colors):
            continue
        safe = job.safe_rect
        if e.room is None:
            safe = job_finalize.with_text_margin(safe, old.plan.font_size, job.margin_ratio)
        ctx = qa.QAContext(image.size, safe, interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO,
                           occupied=tuple(L for j, (_, _, L) in enumerate(layers) if j != at))
        peer = None
        if i in peers:
            # 한 말풍선 안에 쌓이거나 겹친 글은 옮기지 않는다. 좌우로 뚜렷이 떨어진
            # 한 쌍의 한쪽만 옮기며, 세로로만 옮기므로 가로 간격은 그대로다.
            if i in paired_done or len(peers[i]) != 1:
                continue
            partner, = peers[i]
            if partner in locked or len(peers.get(partner, ())) != 1:
                continue
            pair = [L for k, j, L in layers if k == "bubble" and j == partner]
            if len(pair) != 1 or not pair[0].ink_bbox or pair[0].plan.angle or pair[0].plan.vertical:
                continue
            a, b = old.ink_bbox, pair[0].ink_bbox
            if max(a[0] - b[2], b[0] - a[2]) < max(3, round(.25 * old.plan.font_size)):
                continue
            peer = pair[0]
        candidate = _center_proposal(old, job, source, ctx, original, gray, row, peer)
        if candidate is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        shifted, row.final = candidate
        layers[at] = kind, i, shifted
        row.plan_after = shifted.plan
        row.strategy = "source_center_balance"
        if peer is not None:
            paired_done.update((i, partner))
        changed = True
    return (_replay(ground, layers), layers) if changed else (image, drawn)


_ASIDE_INSIDE = 0.9    # 글 상자가 말풍선 상자에 이 비율 이상 들어 있으면 말풍선 속에 덧붙인 말로 본다
_ASIDE_GAP = 0.15      # 덧붙인 말과 대사 사이에 둘 틈 ÷ 덧붙인 말의 글자 크기
_ASIDE_REACH = 0.8     # 자리를 내주려고 대사를 옮기는 한도 ÷ 대사의 글자 크기


def _on_lines(layer, gray, dx=0, dy=0):
    """글을 (dx, dy)만큼 옮겼을 때 지운 그림의 진한 선에 겹치는 화소 수. 쪽 밖으로 나가면 모두 겹친 것으로 센다."""
    y, x = np.nonzero(alpha_mask(layer))
    x, y = x + layer.paste_x + dx, y + layer.paste_y + dy
    if not len(x) or min(x.min(), y.min()) < 0 or x.max() >= gray.shape[1] or y.max() >= gray.shape[0]:
        return max(1, len(x))
    return int(np.count_nonzero(gray[y, x] < _DARK_LINE))


def _aside_host(box, jobs):
    """글 상자가 들어 있는 말풍선 — 둘 이상이면 가장 작은 것, 없으면 None."""
    x, y, r, b = box[:4]
    held = []
    for job in jobs:
        u, v, s, t = job.bubble_box[:4]
        inside = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
        if job.interior is not None and inside >= _ASIDE_INSIDE * max(1, (r - x) * (b - y)):
            held.append(((s - u) * (t - v), job.index, job))
    return min(held, key=lambda z: z[:2])[2] if held else None


def _give_way(aside, host, home, ctx, gray):
    """덧붙인 말을 원고 자리 home 쪽으로 옮기고 대사를 반대쪽으로 비킨 (덧붙인 말, 대사) — 자리가 없으면 None."""
    x, y, r, b = aside.ink_bbox
    dx, dy = home[0] - (x + r) / 2, home[1] - (y + b) / 2
    gap = max(2, round(_ASIDE_GAP * aside.plan.font_size))
    reach = round(_ASIDE_REACH * host.plan.font_size)
    across = abs(dx) >= abs(dy)
    sign = 1 if (dx if across else dy) >= 0 else -1
    lines = cv2.erode(gray, np.ones((3, 3), np.uint8))
    for i, j in _offsets(dx, dy, aside.ink_bbox):
        if _on_lines(aside, lines, i, j):
            continue
        moved = aside.shifted(i, j)
        if touches(moved, ctx.occupied):
            continue
        a, h = moved.ink_bbox, host.ink_bbox
        near, far = ((a[2], h[0]) if sign > 0 else (h[2], a[0])) if across else ((a[3], h[1]) if sign > 0 else (h[3], a[1]))
        # 흰 테두리까지 떨어지도록 조금씩 더 비켜 본다.
        for step in range(max(0, near + gap - far), reach + 1):
            away = host.shifted(sign * step if across else 0, 0 if across else sign * step)
            if not qa.evaluate(away, ctx).ok:
                break
            if not touches(away, (*ctx.occupied, moved)):
                return moved, away
    return None


def settle_asides(ground, gray, image, report, drawn, jobs, fixed, fixed_free):
    """말풍선 속에 덧붙인 말이 대사에 밀려 테두리에 걸렸으면 원고 자리 쪽으로 되돌리고, 대사를 그만큼 반대쪽으로 비킨다.
    글씨 모양·크기·줄바꿈은 그대로 두고, 둘 다 선과 다른 글에 닿지 않을 때만 옮긴다."""
    texts = report.page.freeform_texts
    rows = {(row.kind, row.index): row for row in report.elements}
    at_bubble = {i: at for at, (kind, i, _) in enumerate(drawn) if kind == "bubble"}
    layers, changed = drawn.copy(), False
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "freeform" or index in fixed_free or not old.ink_bbox or (kind, index) not in rows:
            continue
        element = texts[index]
        if element.user_edited or element.line_box or not _on_lines(old, gray):
            continue
        job = _aside_host(element.text_box, jobs)
        if job is None or job.index in fixed or job.fixed_size or job.element.user_edited:
            continue
        spot, row = at_bubble.get(job.index), rows.get(("bubble", job.index))
        if spot is None or row is None or not row.final.ok or not layers[spot][2].ink_bbox:
            continue
        host = layers[spot][2]
        safe = job.safe_rect
        if job.element.room is None:
            safe = job_finalize.with_text_margin(safe, host.plan.font_size, job.margin_ratio)
        others = tuple(layer for n, (_, _, layer) in enumerate(layers) if n not in (at, spot))
        ctx = qa.QAContext(image.size, safe, occupied=others, interior=job.interior,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO)
        x, y, r, b = element.text_box[:4]
        found = _give_way(old, host, ((x + r) / 2, (y + b) / 2), ctx, gray)
        if found is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        for n, layer in zip((at, spot), found):
            layers[n] = (*layers[n][:2], layer)
            rows[layers[n][:2]].plan_after = layer.plan
        rows[kind, index].strategy = "aside_home"
        changed = True
    return (_replay(ground, layers), layers) if changed else (image, drawn)


_SIDE_TIGHT = 0.45     # 나란한 두 대사의 줄이 이보다 가까우면 한 줄로 읽힌다 ÷ 작은 쪽 글자 크기
_SIDE_GAP = 0.8        # 그때 벌려 둘 틈 ÷ 작은 쪽 글자 크기
_SIDE_REACH = 0.7      # 한 대사를 바깥쪽으로 옮기는 한도 ÷ 그 대사의 글자 크기
_SIDE_GAIN = 0.15      # 이만큼도 못 벌리면 그대로 둔다 ÷ 작은 쪽 글자 크기
_SIDE_SLACK = 0.2      # 같은 높이의 줄로 볼 위아래 차이 ÷ 작은 쪽 글자 크기


def _side_gap(left, right, slack):
    """왼쪽 글의 오른 끝과 오른쪽 글의 왼 끝이 같은 높이에서 가장 가까운 (틈, 줄 위, 줄 아래) — 같은 높이의 줄이 없으면 None."""
    top, bottom = max(left.ink_bbox[1], right.ink_bbox[1]), min(left.ink_bbox[3], right.ink_bbox[3])
    if bottom <= top:
        return None
    a, b = (layer.ink_mask[top - layer.ink_bbox[1]:bottom - layer.ink_bbox[1]] for layer in (left, right))
    ends = np.where(a.any(1), left.ink_bbox[2] - a[:, ::-1].argmax(1), -np.inf).astype(np.float32)
    starts = np.where(b.any(1), right.ink_bbox[0] + b.argmax(1), np.inf)
    gaps = starts - cv2.dilate(ends[:, None], np.ones((2 * slack + 1, 1), np.uint8))[:, 0]
    row = int(np.argmin(gaps))
    if not np.isfinite(gaps[row]):
        return None
    return float(gaps[row]), top + max(0, row - slack), min(bottom, top + row + slack + 1)


def _side_room(layer, ctx, step, tight):
    """글을 step(-1 왼쪽, 1 오른쪽)으로 옮길 수 있는 거리 — 안전 영역을 지키고 그쪽 이웃과 tight보다 가까워지지 않는 데까지."""
    room = 0
    for n in range(1, round(_SIDE_REACH * layer.plan.font_size) + 1):
        moved = layer.shifted(step * n, 0)
        x, y, r, b = moved.ink_bbox
        near = any(max(y, o.ink_bbox[1]) < min(b, o.ink_bbox[3])
                   and 0 <= (x - o.ink_bbox[2] if step < 0 else o.ink_bbox[0] - r) < tight for o in ctx.occupied)
        if near or touches(moved, ctx.occupied) or not qa.evaluate(moved, ctx).ok:
            break
        room = n
    return room


def part_side_texts(ground, gray, image, report, drawn, jobs, fixed):
    """한 말풍선 속에 나란히 놓인 두 대사가 띄어쓰기만큼 붙어 한 줄로 읽히면, 바깥쪽에 남은 자리만큼 서로 벌린다. 글씨 모양과
    크기, 줄바꿈, 높이는 그대로 두고, 사이에 말풍선 테두리나 칸 선이 있으면 옮기지 않는다."""
    rows = {row.index: row for row in report.elements if row.kind == "bubble"}
    by_index = {job.index: job for job in jobs}
    layers, changed = drawn.copy(), False
    spots = [at for at, (kind, i, layer) in enumerate(drawn) if kind == "bubble" and i in by_index and i in rows
             and layer.ink_bbox and not layer.plan.vertical and not layer.plan.angle]

    def middle(layer):
        return (layer.ink_bbox[0] + layer.ink_bbox[2]) // 2

    def room(at, partner, step, tight):
        job, layer = by_index[drawn[at][1]], layers[at][2]
        if (job.index in fixed or job.fixed_size or job.element.user_edited or job.element.offset_choice
                or job.interior is None or not rows[job.index].final.ok):
            return 0
        safe = job.safe_rect
        if job.element.room is None:
            safe = job_finalize.with_text_margin(safe, layer.plan.font_size, job.margin_ratio)
        others = tuple(other for n, (_, _, other) in enumerate(layers) if n not in (at, partner) and other.ink_bbox)
        ctx = qa.QAContext(image.size, safe, occupied=others, interior=job.interior,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO)
        return _side_room(layer, ctx, step, tight)

    for a, b in permutations(spots, 2):
        left, right = layers[a][2], layers[b][2]
        em = min(left.plan.font_size, right.plan.font_size)
        if middle(left) >= middle(right) or right.ink_bbox[0] - left.ink_bbox[2] >= _SIDE_TIGHT * em:
            continue
        near = _side_gap(left, right, max(1, round(_SIDE_SLACK * em)))
        if near is None or not 0 <= near[0] < _SIDE_TIGHT * em:
            continue
        gap, top, bottom = near
        if (gray[top:bottom, middle(left):middle(right)] < _DARK_LINE).any():
            continue
        first, second = room(a, b, -1, _SIDE_GAP * em), room(b, a, 1, _SIDE_GAP * em)
        need = round(_SIDE_GAP * em - gap)
        if min(need, first + second) < _SIDE_GAIN * em:
            continue
        # 남은 자리에 비례해 나눠 옮기고, 한쪽이 모자라면 다른 쪽이 더 옮긴다.
        share = min(first, round(need * first / (first + second)))
        second = min(second, need - share)
        first = min(first, need - second)
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        for at, dx in ((a, -first), (b, second)):
            layers[at] = (*layers[at][:2], layers[at][2].shifted(dx, 0))
            rows[layers[at][1]].plan_after = layers[at][2].plan
        changed = True
    return (_replay(ground, layers), layers) if changed else (image, drawn)


def _clear_position(layer, gray, ctx, center, reach):
    # 실제 알파와 진한 선 사이에 빈틈이 남는 모든 정수 이동을 한꺼번에 찾는다.
    left, top, right, bottom = ctx.safe_rect
    alpha = alpha_mask(layer)
    y, x = np.nonzero(alpha)
    if not len(x):
        return
    l, t = x.min(), y.min()
    ink = alpha[t:y.max()+1, l:x.max()+1].astype(np.uint8)
    h, w = ink.shape
    if h > bottom-top or w > right-left:
        return
    paper = gray[top:bottom, left:right]
    side = 3 if layer.plan.font_size < config.MIN_READABLE_TEXT_SIZE else 5
    wall = cv2.dilate((paper < 165).astype(np.uint8), np.ones((side, side), np.uint8))
    hits = cv2.matchTemplate(wall, ink, cv2.TM_CCORR)
    penalty = np.zeros_like(hits)
    if ctx.interior is not None:
        dist, ox, oy = ctx.interior
        allowed = np.zeros_like(wall)
        a, b = max(left, ox), max(top, oy)
        r, d = min(right, ox+dist.shape[1]), min(bottom, oy+dist.shape[0])
        if a >= r or b >= d:
            return
        allowed[b-top:d-top, a-left:r-left] = (
            dist[b-oy:d-oy, a-ox:r-ox] >= layer.plan.font_size * OUTLINE_MARGIN_RATIO)
        penalty = cv2.matchTemplate(1-allowed, ink, cv2.TM_CCORR)
    ys, xs = np.nonzero(hits < 0.5)
    cost = (xs + left + w/2 - center[0])**2 + (ys + top + h/2 - center[1])**2
    near = np.flatnonzero(cost <= reach**2)
    for i in near[np.lexsort((cost[near], np.rint(penalty[ys[near], xs[near]])))[:32]]:
        if wall[ys[i]+y-t, xs[i]+x-l].any():
            continue
        moved = layer.shifted(xs[i]+left-l-layer.paste_x, ys[i]+top-t-layer.paste_y)
        if not touches(moved, ctx.occupied):
            return moved


def avoid_ink(ground, gray, image, report, drawn, jobs, skip, skip_free):
    # 테두리 없는 검은 본획이 밝은 바탕의 원화와 실제로 겹칠 때만 다시 놓는다.
    result = drawn.copy()
    rows = {(row.kind, row.index): row for row in report.elements}
    bubbles = {j.index: j for j in jobs}
    changed = False
    for at, (kind, index, old) in enumerate(drawn):
        bubble = kind == "bubble"
        if index in (skip if bubble else skip_free) or (kind, index) not in rows or not old.ink_bbox:
            continue
        job = bubbles[index] if bubble else None
        e = job.element if bubble else report.page.freeform_texts[index]
        plan, row = old.plan, rows[kind, index]
        style = plan.style
        if (e.user_edited or e.line_box
                or plan.angle or plan.opening or plan.anchor != "mm" or style.stroke_width or style.item_colors
                or style.outer_color or style.hollow_body or max(style.color[:3]) >= 100
                or row.final.clipped_px or row.final.collision_px or (job and job.fixed_size)
                or plan.text.split() != (e.translated_text or "").split()):
            continue
        y, x = np.nonzero(alpha_mask(old))
        y += old.paste_y
        x += old.paste_x
        height, width = gray.shape
        if x.min() < 0 or y.min() < 0 or x.max() >= width or y.max() >= height:
            continue
        under = gray[y, x]
        if np.mean(under >= 210) < 0.7 or np.count_nonzero(under < _DARK_LINE) < max(4, len(x)*0.003):
            continue
        rect = job.safe_rect if bubble else e.text_box
        if rect is None:
            continue
        l, t, r, b = map(round, rect)
        if not bubble:
            # 원문 바깥글 상자는 획에 꼭 맞으므로 작은 여백까지 살핀다.
            pad = round(plan.font_size * 0.12)
            l, t, r, b = max(0, l-pad), max(0, t-pad), min(width, r+pad), min(height, b+pad)
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            continue
        others = tuple(layer for n, (_, _, layer) in enumerate(result) if n != at)
        center = plan.center_x, plan.center_y
        size = plan.font_size
        floor = max(round(size * 0.72), int(np.ceil((e.judged_size or size) * 0.65)),
                    config.MIN_READABLE_TEXT_SIZE, config.MIN_FONT_SIZE)
        # 같은 크기로 줄 수를 먼저 줄여 보고, 기존 검수에서도 벗어난 말풍선만 축소한다.
        variants = []
        for n in range(size, min(size, floor)-1, -1):
            smaller = replace(plan, font_size=n)
            if bubble and not plan.vertical and "\n" in plan.text and rewrap_allowed(e):
                lines = []
                for word in plan.text.split():
                    merged = lines[-1] + " " + word if lines else word
                    if lines and measure_text(merged, plan.font_path, n, style)[0] <= r-l:
                        lines[-1] = merged
                    else:
                        lines.append(word)
                if len(lines) <= plan.text.count("\n"):
                    variants.append(replace(smaller, text="\n".join(lines)))
            variants.append(smaller)
            if not bubble or not row.final.outside_px:
                break
            if size >= config.MIN_READABLE_TEXT_SIZE and (plan.vertical or x.max()-x.min() > (r-l)*0.85):
                narrow = replace(style, horizontal_scale=style.horizontal_scale * 0.8)
                variants.append(replace(smaller, style=narrow))
        best = None
        for variant in variants:
            safe = (l, t, r, b)
            if bubble and e.room is None:
                safe = job_finalize.with_text_margin(safe, variant.font_size, job.margin_ratio)
            ctx = qa.QAContext(image.size, safe, occupied=others, interior=job.interior if bubble else None,
                               interior_margin_ratio=OUTLINE_MARGIN_RATIO, full_ink=True)
            layer = old
            if variant != plan:
                layer = qa.render_plan(variant)
                row.renders += 1
            if not layer.ink_bbox:
                continue
            found = _clear_position(layer, gray, ctx, center, size*1.5 if bubble else size*0.6)
            if found is None:
                continue
            check = qa.evaluate(found, ctx)
            # 원화와 이웃을 모두 비웠어도 검수 여백 위반이 크게 줄어야 채택한다.
            if check.ok or (check.hard < row.final.hard * 0.25 and (best is None or check.hard < best[1].hard)):
                best = found, check
                if check.ok:
                    break
        if best:
            found, check = best
            if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
                return image, drawn
            result[at] = kind, index, found
            row.plan_after, row.final, row.strategy = found.plan, check, "avoid_ink"
            changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)
