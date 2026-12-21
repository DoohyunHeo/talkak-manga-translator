"""말풍선에서 선에 닿은 대사를 원문 본획 쪽으로 옮겨 본다."""
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import bubble_shape, job_finalize, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO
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
                or job.fixed_size or job.emphasis or job.wall_pull or e.user_edited or e.look_chosen
                or e.keeps_breaks or e.font_style not in DIALOGUE_STYLES or old.plan.vertical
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
                or e.user_edited or e.look_chosen or e.keeps_breaks or e.font_style not in DIALOGUE_STYLES
                or job.fixed_size or job.wall_pull or job.emphasis or key is None or counts[key] != 1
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
