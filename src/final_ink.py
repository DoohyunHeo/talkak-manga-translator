"""최종 레이어의 실제 알파와 원고 경계를 비교해 안전한 대안을 고른다."""
from collections import Counter
import math
from dataclasses import replace

import cv2
import numpy as np

from src import bubble_shape, config, typeset_qa as qa
from src.alpha_contact import alpha_mask as _alpha, touches as _touches
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.freeform_rows import replay as _replay
from src.job_finalize import with_text_margin as _with_text_margin


def _clear(layer, ctx, paper, minimum=200):
    if layer.layer is None or not qa.evaluate(layer, ctx).ok:
        return False
    if layer.fit_mask is not None and not ctx.full_ink and not qa.evaluate(replace(layer, fit_mask=None), ctx).ok:
        return False
    y, x = np.nonzero(_alpha(layer))
    x += layer.paste_x
    y += layer.paste_y
    if not len(x) or x.min() < 0 or y.min() < 0 or x.max() >= paper.shape[1] or y.max() >= paper.shape[0]:
        return False
    return np.all(paper[y, x] >= minimum)


def _context(job, size, image, others):
    if job is None:
        return qa.QAContext(image.size, None, occupied=others)
    bound = job.safe_rect
    if job.element.room is None:
        bound = _with_text_margin(bound, size, job.margin_ratio)
    return qa.QAContext(image.size, bound, occupied=others, interior=job.interior,
                        interior_margin_ratio=OUTLINE_MARGIN_RATIO)


def _closed(gray, rect, text_box, pad):
    x, y, r, b = rect[:4]
    interior = bubble_shape.bubble_interior(gray, (x - pad, y - pad, r + pad, b + pad), text_box)
    if interior is None:
        return None
    dist = interior[0]
    if dist[0].any() or dist[-1].any() or dist[:, 0].any() or dist[:, -1].any():
        return None
    return interior


def _source_wall(gray, job, size):
    x, y, r, b = map(round, job.bubble_box[:4])
    pad = round(size / 2)
    left, top = max(0, x - pad), max(0, y - pad)
    crop = gray[top:b + pad, left:r + pad]
    # 밝기 문턱 두 곳에서 같은 크기로 닫히는 종이 안쪽만 쓴다.
    masks = []
    for level in (240, 245):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((crop >= level).astype(np.uint8), connectivity=4)
        regions = []
        for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
            if not u or not v or u + w >= crop.shape[1] or v + h >= crop.shape[0]:
                continue
            if (area < (r - x) * (b - y) / 4 or abs(u + left - x) > pad or abs(v + top - y) > pad
                    or abs(u + left + w - r) > pad or abs(v + top + h - b) > pad):
                continue
            mask = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, contours, -1, 1, -1)
            regions.append(mask)
        if len(regions) != 1:
            return None
        masks.extend(regions)
    if (masks[0] != masks[1]).sum() > masks[0].sum() * 0.02:
        return None
    return cv2.distanceTransform(masks[0] & masks[1], cv2.DIST_L2, 5), left, top


def _inside_wall(old, source, job, ctx, original, paper, row):
    plan = old.plan
    if not job or not row.final.outside_px or not plan.vertical or row.final.clipped_px or row.final.collision_px:
        return None
    wall = _source_wall(original, job, plan.font_size)
    if wall is None or not bubble_shape.is_spiky_shape(wall, original, source.text_box):
        return None
    dist, x, y = wall
    alpha = _alpha(old)
    yy, xx = np.nonzero(alpha)
    ink = alpha[yy.min():yy.max() + 1, xx.min():xx.max() + 1].astype(np.uint8)
    left, top = old.paste_x + int(xx.min()) - x, old.paste_y + int(yy.min()) - y
    if left < 0 or top < 0 or left + ink.shape[1] > dist.shape[1] or top + ink.shape[0] > dist.shape[0]:
        return None
    if not np.any(dist[yy + old.paste_y - y, xx + old.paste_x - x] == 0):
        return None
    # 원고 테를 피한 자리 중 지운 바탕의 어두운 선에 가장 적게 걸리는 곳을 찾는다.
    margin = max(3, round(plan.font_size * 0.04))
    hits = cv2.matchTemplate((dist < margin).astype(np.uint8), ink, cv2.TM_CCORR)
    iy, ix = np.nonzero(hits < 0.5)
    if not len(ix):
        return None
    crop = paper[y:y + dist.shape[0], x:x + dist.shape[1]]
    dark = np.rint(cv2.matchTemplate((crop < 200).astype(np.uint8), ink, cv2.TM_CCORR))
    travel = (ix - left) ** 2 + (iy - top) ** 2
    for i in np.lexsort((travel, dark[iy, ix]))[:32]:
        if travel[i] > plan.font_size ** 2 or dark[iy[i], ix[i]] > dark[top, left]:
            continue
        moved = old.shifted(ix[i] - left, iy[i] - top)
        after = qa.evaluate(moved, ctx)
        if (not after.clipped_px and not after.collision_px and after.outside_px < row.final.outside_px
                and np.all(dist[yy + moved.paste_y - y, xx + moved.paste_x - x] >= margin)):
            return moved, ctx


def _tuck_line_end(old, source, job, ctx, original, paper, row):
    """줄 끝 부호가 말풍선 벽을 넘으면 가로 글 전체를 크기 그대로 안쪽으로 옮긴다."""
    if not job or old.fit_mask is None or old.plan.angle or old.plan.vertical:
        return None
    x, y, right, _ = old.ink_bbox
    half = (right - x) // 2
    if not qa.pixels_off_shape(old.ink_mask[:, half:], x + half, y, None, job.interior, 0.5):
        return None
    full = replace(ctx, full_ink=True)
    before = qa.evaluate(old, full)
    check = replace(full, interior_margin_ratio=ctx.interior_margin_ratio / 2)
    for step in range(1, old.plan.font_size // 4 + 1):
        moved = old.shifted(-step, 0)
        if not _clear(moved, check, paper):
            continue
        after = qa.evaluate(moved, ctx)
        if (not after.clipped_px and not after.collision_px and after.outside_px <= row.final.outside_px
                and qa.evaluate(moved, full).outside_px < before.outside_px):
            return moved, ctx


def _center_inside(old, source, job, ctx, original, paper, row):
    if not job or row.unresolved or old.plan.vertical or old.plan.angle:
        return None
    box, size = source.text_box, old.plan.font_size
    x, y, r, b = job.bubble_box[:4]
    if box[3] - b < size or box[1] < y or box[0] < x or box[2] > r:
        return None
    # 글 상자가 아래로 길게 이어질 때 두 그림의 닫힌 흰 성분을 대조한다.
    rect = (x, y, r, box[3])
    inside = _closed(paper, rect, box, size)
    before = _closed(original, rect, box, size)
    if inside is None or before is None or not np.array_equal(inside[0], before[0]):
        return None
    dist, left, top = inside
    yy, xx = np.nonzero(dist)
    bottom = int(yy.max() + top + 1)
    if (xx.min() + left < x - size / 2 or xx.max() + left > r + size / 2 or yy.min() + top < y - size / 2
            or not box[3] <= bottom <= box[3] + size or bottom - y > 2 * (b - y)):
        return None
    for other in ctx.occupied:
        if other.ink_bbox:
            u, v, right, lower = other.ink_bbox
            if u < r and right > x and v < bottom and lower > y:
                return None
    cy = (old.ink_bbox[1] + old.ink_bbox[3]) / 2
    target = yy.mean() + top
    if target - cy < 1.5 * size or abs(target - (box[1] + box[3]) / 2) > size / 2:
        return None
    x1, y1, x2, y2 = ctx.safe_rect
    check = replace(ctx, interior=inside, safe_rect=(x1, y1, x2, int(y2 + bottom - b)))
    # 같은 후보의 알파는 한 번 읽고, 기존 지원 영역과 검수 잉크 문턱은 그대로 둔다.
    alpha = np.asarray(old.layer.getchannel("A"))
    support = alpha > 0
    oy, ox = np.nonzero(support)
    ox += old.paste_x - left
    oy += old.paste_y - top
    if ox.min() < 0 or ox.max() >= dist.shape[1] or oy.min() < 0 or oy.max() >= dist.shape[0]:
        return None
    gap = dist[oy, ox].min()
    if gap <= 0:
        return None
    ink = alpha[support] >= qa.INK_ALPHA_THRESHOLD
    ink_gap = dist[oy[ink], ox[ink]].min()
    for dy in range(round(target - cy), size - 1, -1):
        if oy.max() + dy >= dist.shape[0] or dist[oy + dy, ox].min() < gap:
            continue
        if dist[oy[ink] + dy, ox[ink]].min() < ink_gap:
            continue
        moved = old.shifted(0, dy)
        if _clear(moved, check, paper):
            return moved, check


def _whole_words(old, source, job, ctx, original, paper, row):
    from src.body_size import body_height as _body_height
    from src.fit_boundaries import worsens_breaks
    from src.text_fitting import policy_floor_size
    from src.text_wrapping import count_midword_breaks, count_name_halvings

    p, text = old.plan, source.translated_text
    lines = p.text.splitlines()
    if (p.vertical or p.angle or row.unresolved or not rewrap_allowed(source) or p.style.hollow_body
            or p.style.outer_color or len(set(p.style.color[:3])) > 1
            or not text or not any("가" <= c <= "힣" for c in text) or " ".join(text.split()) != text or len(lines) != 3
            or any(c.isalnum() and not "가" <= c <= "힣" for c in text)):
        return None
    if job:
        if (job.seam_wrapped or len(text.split()) != 2 or count_midword_breaks(text, p.text) != 1
                or not (len(lines[1]) == 1 or count_name_halvings(text, p.text))):
            return None
        choices = [text.replace(" ", "\n")]
        floor = max(config.MIN_READABLE_TEXT_SIZE, policy_floor_size(job.entry_size), p.font_size - qa.MAX_SIZE_STEPS)
    else:
        if (len(lines[1]) != 1 or min(len(lines[0]), len(lines[2])) < 3 or p.anchor != "lm"
                or " ".join(lines) != text or source.font_choice):
            return None
        choices = [lines[0] + "\n" + " ".join(lines[1:]), " ".join(lines[:2]) + "\n" + lines[2]]
        floor = p.font_size
    # 줄 경계가 원래 공백인 두 줄만 비교한다. 기본 장평 다음에 대사 설정 폭까지 시험한다.
    scales = [p.style.horizontal_scale]
    if scales[0] * 0.75 <= config.DIALOGUE_WIDTH / 100 < scales[0]:
        scales.append(config.DIALOGUE_WIDTH / 100)
    height = _body_height(p)
    for size in range(p.font_size, min(p.font_size, floor) - 1, -1):
        for scale in scales:
            for wrapped in choices:
                if (worsens_breaks(text, p.text, wrapped)
                        or min(len(s.strip()) for s in wrapped.splitlines()) < 2):
                    continue
                style = replace(p.style, horizontal_scale=scale)
                if scale < p.style.horizontal_scale:
                    # 가로로 좁힌 만큼 획 폭 하한을 보정하되 증가분은 1/4로 제한한다.
                    gain = min(1.25, p.style.horizontal_scale / scale)
                    style = replace(style, min_stroke_px=style.min_stroke_px * gain)
                trial = replace(p, text=wrapped, font_size=size, style=style, initial_bbox=None)
                if not height or _body_height(trial) < height:
                    continue
                row.renders += 1
                layer = qa.render_plan(trial)
                if not layer.ink_bbox:
                    continue
                x, y, r, b = layer.ink_bbox
                if job:
                    check = replace(ctx, safe_rect=job.safe_rect if job.element.room is not None else
                                    _with_text_margin(job.safe_rect, size, job.margin_ratio))
                    left, top, right, bottom = check.safe_rect
                    if r - x > right - left or b - y > bottom - top:
                        continue
                    deltas = [(dx, dy) for dx in range(-(size // 4), size // 4 + 1)
                              for dy in range(-(size // 2), size // 2 + 1)
                              if left <= x + dx and r + dx <= right and top <= y + dy and b + dy <= bottom]
                    for dx, dy in sorted(deltas, key=lambda d: d[0] ** 2 + d[1] ** 2):
                        moved = layer.shifted(dx, dy)
                        if _clear(moved, check, paper):
                            return moved, check
                else:
                    left, top, right, bottom = old.ink_bbox
                    check = replace(ctx, safe_rect=(left, top, right, bottom), full_ink=True)
                    for dy in range(0, bottom - b + 1):
                        moved = layer.shifted(0, dy)
                        if _clear(moved, check, paper, 230):
                            return moved, check


def _width(ink):
    a = np.pad(ink.astype(np.int16), 1)
    edge = np.abs(np.diff(a, axis=0)).sum() + np.abs(np.diff(a, axis=1)).sum()
    return 4 * ink.sum() / edge if edge else 0


def _stems(ink, size):
    height = max(3, round(size * 0.3))
    mask = cv2.erode(ink.astype(np.uint8), np.ones((height, 1), np.uint8), borderValue=0)
    _, x = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    widths = x[1::2] - x[::2]
    narrow = widths[widths <= size * 0.3]
    return narrow.mean() if len(narrow) >= size else 0


def _recover_stems(old, source, job, ctx, original, paper, row):
    p, style = old.plan, old.plan.style
    if (not job or row.unresolved or p.angle or style.embolden or style.stroke_width or style.hollow_body
            or style.outer_color or style.slant or job.element.stroke_gain is not None
            or max(style.color[:3]) > 32 or len(set(style.color[:3])) > 1
            or not source.judged_size or source.font_style_raw != "standard"
            or sum("가" <= c <= "힣" for c in p.text) < 3):
        return None
    x, y, r, b = (max(0, int(v)) for v in source.text_box[:4])
    # 네모 판은 장축과 쓰기 방향이 일치할 때, 일반 대사는 세로 원고를 여러 가로 줄로 바꿀 때만 비교한다.
    if job.element.font_style == "narration":
        if p.vertical != (b - y > r - x) or not bubble_shape.is_caption_box(original, job.bubble_box, source.text_box):
            return None
    elif (job.element.font_style != "standard" or (source.stroke_per_em or 0) < 0.15
          or b - y < 2 * (r - x) or p.vertical or len(p.text.splitlines()) < 3):
        return None
    crop, erased = original[y:b, x:r], paper[y:b, x:r]
    if r > paper.shape[1] or b > paper.shape[0] or not crop.size or np.mean(erased >= 230) < 0.98:
        return None
    # 지운 어두운 획에서 가로·세로 평균 길이와 길게 이어진 세로획 너비를 함께 잰다.
    alpha = np.asarray(old.layer.getchannel("A"))
    size = source.judged_size
    ink = crop < erased // 2
    width = _width(ink)
    current = _width(alpha >= 128)
    stems = _stems(alpha >= 128, p.font_size)
    if not stems or _stems(ink, size) < 1.1 * stems or width < 1.5 * current:
        return None
    for level in (96, 160):
        ref = _width((crop < level) & (erased >= 220))
        if ref / size < 1.4 * _width(alpha > 255 - level) / p.font_size:
            return None
    trial = replace(p, style=replace(style, embolden=True, embolden_amount=0.65), initial_bbox=None)
    row.renders += 1
    layer = qa.render_plan(trial)
    if not _clear(layer, ctx, paper):
        return None
    result = _width(np.asarray(layer.layer.getchannel("A")) >= 128)
    if current < result <= width:
        return layer, ctx


def refine(ground, image, report, drawn, jobs, joined, groups, screens, fixed_rows):
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    attached = {i for group in [*joined, *groups] for i in group}
    bubbles = {j.index: j for j in jobs}
    rows = {(row.kind, row.index): row for row in report.elements}
    counts = Counter(page.line_keys.values())
    original = paper = None
    result = drawn.copy()
    changed = False
    for at, (kind, index, old) in enumerate(drawn):
        job = bubbles[index] if kind == "bubble" else None
        if job:
            if (index in attached or index in screens or job.displaced or job.fixed_size
                    or job.interior is None or old.plan.anchor != "mm" or old.plan.align != "center"):
                continue
            element = page.speech_bubbles[index].text_element
        else:
            if index in fixed_rows:
                continue
            element = page.freeform_texts[index]
        source = page.copied_from.get(id(element))
        if (source is None or source.user_edited or element.user_edited or not old.ink_bbox
                or source.text_box is None or source.keeps_breaks or source.line_box is not None
                or counts[page.line_keys[id(element)]] != 1
                or source.translated_text != element.translated_text
                or old.plan.style.item_colors):
            continue
        row = rows[kind, index]
        others = tuple(layer for i, (_, _, layer) in enumerate(result) if i != at)
        ctx = _context(job, old.plan.font_size, image, others)
        if original is None:
            original = cv2.cvtColor(page.image_rgb, cv2.COLOR_RGB2GRAY)
            paper = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
        for attempt in (_inside_wall, _center_inside, _whole_words, _recover_stems, _tuck_line_end):
            proposal = attempt(old, source, job, ctx, original, paper, row)
            if proposal is None:
                continue
            new, check = proposal
            if _touches(new, others):
                continue
            if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
                return image, drawn
            result[at] = (kind, index, new)
            row.final = qa.evaluate(new, check)
            row.plan_after, row.strategy = new.plan, attempt.__name__.lstrip("_")
            changed = True
            break
    return (_replay(ground, result), result) if changed else (image, drawn)


def _shout_goal(source, plan, book):
    """기존 배치를 하한으로 두고, 강조한 말의 별도 후보만 책 보정 전 크기로 시작한다."""
    judged, matched = source.judged_size, source.unpressed_size
    text = (source.original_text or "") + (source.translated_text or "")
    if (not book or not judged or not matched or source.outside_score is not None
            or source.font_style not in {"semibold", "shouting"}
            or not any(c in text for c in "!！")
            or plan.style.horizontal_scale != int(config.DIALOGUE_WIDTH) / 100.0
            or judged < book or (judged < 1.15 * book and judged < 1.3 * plan.font_size)):
        return 0
    return int(min(judged, matched, source.drawn_cap or judged))


def _shout_layouts(plan, text, width):
    """현재 줄을 먼저 쓴다. 긴 말은 형태소 경계, 짧은 외침은 늘인 끝소리 앞도 살핀다."""
    from src.fit_boundaries import SHOUTING, worsens_breaks
    from src.text_wrapping import is_layout_equivalent, wrap_text_seams

    yield plan
    if "\n" in text or plan.angle:
        return
    across = replace(plan, vertical=False)
    choices = [wrap_text_seams(text, plan.font_path, plan.font_size, plan.style, width)]
    word = text.rstrip("!！?")
    # 끝 두 음절의 중성과 종성이 같고 끝이 늘임 모음인 짧은 말. 한 초성은 21 × 28자다.
    if (4 <= len(word) <= 6 and all("가" <= c <= "힣" for c in word)
            and word[-1] in "아어오우으이" and (ord(word[-2]) - ord(word[-1])) % (21 * 28) == 0):
        cut = len(word) // 2
        choices.append(text[:cut] + "\n" + text[cut:])
    if len(text) - len(word) >= 3 and len(word.split()) == 2:
        choices.append("\n".join(word.split() + [text[len(word):]]))
    for wrapped in dict.fromkeys(choices):
        if (wrapped != plan.text and is_layout_equivalent(text, wrapped)
                and not worsens_breaks(text, plan.text, wrapped, SHOUTING)):
            yield replace(across, text=wrapped)


def _larger_body(before, after, limit):
    """글자별로 가로글은 본획 높이, 세로글은 폭을 잰다. 한 글자도 줄지 않고 중앙값이 커져야 한다."""
    from src.text_renderer import render_text_layer as _render_text_layer

    def body(p, ch):
        layer = _render_text_layer(ch, p.font_path, p.font_size, p.style, passes=("fill",))[0]
        ink = np.asarray(layer.getchannel("A")) >= 128
        band = np.flatnonzero(ink.any(axis=0 if p.vertical else 1))
        return int(band[-1] - band[0] + 1) if len(band) else 0

    chars = sorted({ch for ch in before.text if "가" <= ch <= "힣"})
    a, b = ([body(p, ch) for ch in chars] for p in (before, after))
    return all(y >= x > 0 for x, y in zip(a, b)) and np.median(a) < np.median(b) <= limit


def _shout_fit(job, old, size, others, image, paper, row):
    """실제 테까지 한 픽셀도 안 벗어나는 위치 중 현재 중심에 가장 가까운 곳을 찾는다."""
    ctx = _context(job, size, image, others)
    dist, x, y = job.interior
    l, t, r, b = ctx.safe_rect
    l, t = max(l, x, 0), max(t, y, 0)
    r, b = min(r, x + dist.shape[1], image.width), min(b, y + dist.shape[0], image.height)
    if l >= r or t >= b:
        return
    clear = (dist[t-y:b-y, l-x:r-x] >= OUTLINE_MARGIN_RATIO * size) & (paper[t:b, l:r] >= 220)
    gap = max(2, round(size * OUTLINE_MARGIN_RATIO))
    occupied = np.zeros((b - t + 2 * gap, r - l + 2 * gap), np.uint8)
    for other in others:
        if other.layer is None:
            continue
        u, v = other.paste_x, other.paste_y
        left, top = max(l - gap, u), max(t - gap, v)
        right, bottom = min(r + gap, u + other.layer.width), min(b + gap, v + other.layer.height)
        if left < right and top < bottom:
            ink = _alpha(other)[top-v:bottom-v, left-u:right-u]
            occupied[top-t+gap:bottom-t+gap, left-l+gap:right-l+gap] |= ink
    side = 2 * gap + 1
    clear &= cv2.dilate(occupied, np.ones((side, side), np.uint8))[gap:-gap, gap:-gap] == 0
    blocked = (~clear).astype(np.uint8)
    base = replace(old.plan, font_size=size, initial_bbox=None)
    radius = math.ceil(0.6 * size)
    for plan in _shout_layouts(base, job.element.translated_text, r - l):
        # 실제 레이어로 위치를 통과한 후보만 줄 끝 검수용 그림도 그린다.
        trial = qa.render_plan(plan, include_fit=False)
        row.renders += 1
        if not trial.ink_bbox:
            continue
        channel = trial.layer.getchannel("A")
        alpha = np.asarray(channel) > 0
        ax, ay, right, bottom = channel.getbbox()
        mask = alpha[ay:bottom, ax:right].astype(np.uint8)
        if mask.shape[0] > b - t or mask.shape[1] > r - l:
            continue
        # 0과 1의 상관값은 겹친 픽셀 수다. 반올림 오차에 대비해 채택 전 마스크로 다시 확인한다.
        ref_x, ref_y = ax + trial.paste_x - l, ay + trial.paste_y - t
        u0, v0 = max(0, ref_x - radius), max(0, ref_y - radius)
        u1 = min(blocked.shape[1] - mask.shape[1] + 1, ref_x + radius + 1)
        v1 = min(blocked.shape[0] - mask.shape[0] + 1, ref_y + radius + 1)
        if u0 >= u1 or v0 >= v1:
            continue
        # 상관 계산은 원래 전체 배열 그대로. 허용 거리 밖의 후보만 열거에서 생략한다.
        correlation = cv2.matchTemplate(blocked, mask, cv2.TM_CCORR)
        dy, dx = np.where(correlation[v0:v1, u0:u1] < 0.5)
        if not len(dx):
            continue
        dx += u0 - ref_x
        dy += v0 - ref_y
        delta = dx * dx + dy * dy
        at = int(np.argmin(delta))
        if delta[at] > (0.6 * size) ** 2:
            continue
        new = trial.shifted(int(dx[at]), int(dy[at]))
        yy, xx = np.nonzero(alpha)
        if (not clear[yy + new.paste_y - t, xx + new.paste_x - l].all()
                or not _clear(new, ctx, paper, 220) or _touches(new, others)):
            continue
        settled = qa.with_horizontal_fit_mask(trial)
        if settled is not trial:
            new = settled.shifted(int(dx[at]), int(dy[at]))
        check = qa.evaluate(new, ctx)
        if check.ok and _larger_body(old.plan, plan, job.element.source_glyph_px):
            return new, check


def restore_shouts(ground, paper, image, report, drawn, jobs, groups, locked):
    """다른 배치를 바꾸지 않고 실제 여백을 통과한 큰 외침만 바꿔 다시 합성한다."""
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    counts = Counter(page.line_keys.values())
    rows = {row.index: row for row in report.elements if row.kind == "bubble"}
    slots = {i: at for at, (kind, i, _) in enumerate(drawn) if kind == "bubble"}
    by_index = {j.index: j for j in jobs}
    goals = {}
    for j in jobs:
        i = j.index
        element = page.speech_bubbles[i].text_element
        source = page.copied_from.get(id(element))
        old = drawn[slots[i]][2]
        p = old.plan
        if (source is None or i in locked or j.fixed_size or j.interior is None or not j.safe_rect
                or not j.element.source_glyph_px or not source.translated_text or not j.element.judged_size
                or source.user_edited or element.user_edited or source.line_box is not None
                or counts[page.line_keys[id(element)]] != 1 or not old.ink_bbox
                or not rewrap_allowed(source) or source.translated_text != j.element.translated_text
                or (p.angle and not p.vertical) or p.opening or p.style.item_colors
                or p.anchor != "mm" or p.align != "center"
                or not any("가" <= ch <= "힣" for ch in p.text)):
            continue
        goal = _shout_goal(source, p, page.book_dialogue_px)
        if goal > p.font_size:
            goals[i] = goal

    # 붙은 같은 크기 대사 중 판정도 비슷한 글은 함께 키우거나 전부 유지한다.
    result = drawn.copy()
    changed = False
    peers = {i: group for group in groups for i in group}
    if not goals:
        return image, drawn
    # 밝은 바탕에만 놓고 지운 그림의 남은 선과도 최소 두 픽셀을 띄운다.
    clear_paper = cv2.erode(paper, np.ones((5, 5), np.uint8))
    seen = set()
    for i in sorted(goals, key=lambda n: by_index[n].element.judged_size, reverse=True):
        if i in seen:
            continue
        size = drawn[slots[i]][2].plan.font_size
        judge = by_index[i].element.judged_size
        group = [n for n in peers.get(i, [i]) if n not in seen and drawn[slots[n]][2].plan.font_size == size
                 and (by_index[n].element.judged_size or judge) >= judge / 1.2]
        seen.update(group)
        if not all(n in goals for n in group):
            continue
        for candidate in range(min(goals[n] for n in group), size, -1):
            pending = {}
            for n in group:
                others = [pending[k][0] if kind == "bubble" and k in pending else layer
                          for kind, k, layer in result if kind != "bubble" or k not in group or k in pending]
                hit = _shout_fit(by_index[n], result[slots[n]][2], candidate, others, image, clear_paper, rows[n])
                if hit is None:
                    break
                pending[n] = hit
            else:
                if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
                    return image, drawn
                for n, (new, check) in pending.items():
                    result[slots[n]] = "bubble", n, new
                    rows[n].plan_after, rows[n].final = new.plan, check
                    rows[n].strategy += "+large"
                changed = True
                break
    return (_replay(ground, result), result) if changed else (image, drawn)
