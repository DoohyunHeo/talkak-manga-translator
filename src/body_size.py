"""식자가 끝난 글의 한글 본획 높이를 원고에서 지운 글자의 높이와 비교한다."""
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import config, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.freeform_rows import replay as _replay
from src.page_consistency import DIALOGUE_STYLES
from src.fit_boundaries import worsens_breaks
from src.text_renderer import compose_vertical_text_layer, render_text_layer as _render_text_layer
from src.text_wrapping import wrap_text_korean


# 원고와 한글의 몸통 차이가 이 배 이상인 글만 다시 맞춘다.
_BODY_GAP = 1.25


def _source_height(original, ground, box, size):
    """지운 검은 획에서 낱자에 가까운 크기의 덩어리를 잰다. 낱자가 부족하면 끊긴 획을 한 칸씩 넓혀 잇는다."""
    x, y, r, b = (max(0, int(v)) for v in box[:4])
    if r <= x or b <= y or r > ground.shape[1] or b > ground.shape[0]:
        return None
    gray = cv2.cvtColor(original[y:b, x:r], cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(ground[y:b, x:r], cv2.COLOR_RGB2GRAY)
    ink = (gray < paper // 2).astype(np.uint8)
    for pad in (0, 1):
        mask = cv2.dilate(ink, np.ones((3, 3), np.uint8)) if pad else ink
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        areas = np.bincount(labels[ink > 0], minlength=len(stats))
        heights = []
        for i, (left, top, w, h, _) in enumerate(stats[1:], 1):
            if min(left, top) == 0 or left + w >= r - x or top + h >= b - y:
                continue
            w, h = int(w) - 2 * pad, int(h) - 2 * pad
            if (0.5 * size <= min(w, h) and max(w, h) <= 1.1 * size
                    and min(w, h) >= 0.6 * max(w, h) and 0.15 * w * h <= areas[i] <= 0.8 * w * h):
                heights.append(h)
        if len(heights) >= 2:
            # 두 글자뿐이면 작은 글자에 끌려 내려가지 않게 큰 쪽을 쓴다.
            height = max(heights) if len(heights) == 2 else float(np.median(heights))
            if sum(abs(h - height) <= 0.2 * height for h in heights) >= max(2, len(heights) * 0.7):
                return height
    return None


def _letter_heights(plan, chars):
    """테와 회전을 뺀 글자별 본획 높이를 입력 순서로 잰다."""
    heights = []
    for char in chars:
        layer = _render_text_layer(char, plan.font_path, plan.font_size, plan.style, passes=("fill",))[0]
        rows = np.flatnonzero((np.asarray(layer.getchannel("A")) >= 128).any(axis=1))
        if rows.size:
            heights.append(int(rows[-1] - rows[0] + 1))
    return heights

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
letter_heights = _letter_heights


def _body_height(plan, minimum=3):
    """테와 회전을 뺀 한글 본획 높이의 상위 사분위값. 낮은 자형과 부호의 영향을 줄인다."""
    letters = [c for c in plan.text if c.isalnum()]
    hangul = [c for c in letters if "가" <= c <= "힣"]
    if len(hangul) * 2 <= len(letters):
        return 0
    heights = _letter_heights(plan, hangul[:12])
    return sorted(heights)[3 * len(heights) // 4] if len(heights) >= minimum else 0

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
body_height = _body_height


def _wraps(job, plan):
    """번역의 공백에서만 줄을 나누고 기존 어구 보호 규칙을 따른다."""
    source = job.element.translated_text
    if plan.text.split() == source.split():
        yield plan.text
    text = wrap_text_korean(source, plan.font_path, plan.font_size, plan.style, job.target_width)
    if text != plan.text and text.split() == source.split() and not worsens_breaks(source, plan.text, text):
        yield text


def _plans(job, plan, size, shrink):
    base = replace(plan, font_size=size, initial_bbox=None)
    if not job or shrink:
        yield base
        return
    # 기본 장평이 대사 설정보다 넓으면 설정한 폭까지 좁힌 배치도 시도한다.
    width = config.DIALOGUE_WIDTH / 100.0
    styles = [plan.style]
    if width < plan.style.horizontal_scale:
        styles.append(replace(plan.style, horizontal_scale=width))
    for style in styles:
        trial = replace(base, style=style)
        for text in _wraps(job, trial):
            candidate = replace(trial, text=text)
            if qa.keeps_text_and_look(trial, candidate, job.element.translated_text):
                yield candidate


def _walls(paper):
    """어두운 선과 그 둘레 한 칸"""
    return cv2.erode(cv2.cvtColor(paper, cv2.COLOR_RGB2GRAY), np.ones((3, 3), np.uint8)) < 128


def _column_blocked(plan, blocked):
    """똑바로 선 세로 글의 어느 글자든 쪽 밖이나 막힌 자리(쪽 크기의 blocked)에 닿는가. 닿는 글자가 나오면 나머지는 그리지 않는다."""
    def hits(layer, x, y):
        ink, (left, top) = qa.ink_mask(layer)
        if ink is None:
            return False
        x, y, (h, w) = x + left, y + top, ink.shape
        return (min(x, y) < 0 or x + w > blocked.shape[1] or y + h > blocked.shape[0]
                or bool((blocked[y:y + h, x:x + w] & ink).any()))

    return compose_vertical_text_layer(plan.text, plan.center_x, plan.center_y, plan.font_path, plan.font_size,
                                       plan.style, stop=hits) is None


def _clear_place(layer, ctx, ground, reach):
    """기존 자리 안에서 어두운 선과 한 칸 떨어지는 가장 가까운 위치를 찾는다. 내민 부호와 테도 검사한다."""
    if layer.ink_mask is None:
        return None
    x, y, r, b = layer.ink_bbox
    left, top = max(0, x - reach - 1), max(0, y - reach - 1)
    paper = ground[top:b + reach + 1, left:r + reach + 1]
    if paper.shape[0] < b - y or paper.shape[1] < r - x:
        return None
    walls = _walls(paper)
    hits = cv2.matchTemplate(walls.astype(np.uint8), layer.ink_mask.astype(np.uint8), cv2.TM_CCORR)
    dy, dx = np.nonzero(hits < 0.5)
    dx, dy = dx + left - x, dy + top - y
    distance = dx * dx + dy * dy
    for i in np.argsort(distance):
        if distance[i] > reach * reach:
            break
        moved = layer.shifted(int(dx[i]), int(dy[i]))
        if qa.evaluate(moved, ctx).ok and qa.evaluate(replace(moved, fit_mask=None), ctx).ok:
            return moved
    return None


def _fit(source, plan, job, ctx, original, ground, row):
    judged = source.judged_size or source.font_size
    size = plan.font_size
    if (not judged or source.text_box is None or source.user_edited or source.line_box is not None
            or plan.style.item_colors or max(plan.style.color[:3]) >= 128):
        return None
    # 글꼴 보정으로 키운 글만 줄이고, 쪽 안에서 크기를 맞추는 일반 대사는 유지한다.
    shrink = (size > judged and (source.font_size or 0) > judged and not plan.vertical
              and not (job and job.element.font_style in DIALOGUE_STYLES))
    if not shrink and (size * _BODY_GAP >= judged or not (job or plan.vertical)):
        return None
    target = _source_height(original, ground, source.text_box, judged)
    if not target:
        return None
    height = _body_height(plan)
    if not height:
        return None
    ratio = height / target if shrink else target / height
    if ratio < _BODY_GAP:
        return None
    limit = size - 2 if shrink else min(int(judged), config.MAX_FONT_SIZE)
    wanted = round(size * target / height)
    wanted = max(config.MIN_READABLE_TEXT_SIZE, wanted) if shrink else min(limit, wanted)
    # 한 단계 큰 글자도 실제로 그려 본획이 원고에 더 가까운 쪽부터 시도한다.
    if wanted < limit:
        here = _body_height(replace(plan, font_size=wanted))
        larger = _body_height(replace(plan, font_size=wanted + 1))
        if abs(larger - target) < abs(here - target):
            wanted += 1
    sizes = range(wanted, limit + 1) if shrink else range(wanted, size, -1)
    reach = size // 3 if shrink and not job else 0
    floor = round(judged)
    if shrink and wanted < floor:
        # 원고에서 잰 크기까지만 줄인다. 지금 글이 어두운 선에 닿아 있을 때만 그 아래를 큰 크기부터 본다.
        touching = _clear_place(qa.render_plan(plan), ctx, ground, 0) is None
        sizes = [*range(floor, limit + 1), *(range(min(floor - 1, limit), wanted - 1, -1) if touching else ())]
    blocked = None
    if plan.vertical and not plan.angle and not plan.opening and not reach and ctx.interior is None:
        # 제자리에만 놓아 보는 세로 글은 글자 하나만 막혀도 안 되는 크기다
        blocked = _walls(ground) | qa.blocked_map(ctx, (0, 0, ground.shape[1], ground.shape[0]), size)
    for px in sizes:
        for candidate in _plans(job, plan, px, shrink):
            if row is not None:
                row.renders += 1
            if blocked is not None and _column_blocked(candidate, blocked):
                continue
            layer = _clear_place(qa.render_plan(candidate), ctx, ground, reach)
            if layer and abs(_body_height(candidate) - target) < abs(height - target):
                return layer
    return None


def calibrated_freeform(source, plan, original, ground, occupied):
    """폭 기준으로 키운 밖글은 이웃의 자리를 정하기 전에 원고 본획과 대조한다."""
    if (source.look_chosen or source.user_edited or not source.judged_size or not source.drawn_cap
            or not source.visible_size or source.visible_size <= source.judged_size
            or not source.judged_size < plan.font_size <= source.drawn_cap
            or (source.font_size or 0) <= source.judged_size or original.shape != ground.shape
            or plan.anchor != "mm" or plan.vertical):
        return plan
    # 각도와 상한이 이미 맞는 계획에서 줄과 중심을 유지하고 본획을 검증한다.
    old = qa.render_plan(plan)
    if not old.ink_bbox:
        return plan
    ctx = qa.QAContext((ground.shape[1], ground.shape[0]), old.ink_bbox, occupied=tuple(occupied))
    layer = _fit(source, plan, None, ctx, original, ground, None)
    return layer.plan if layer else plan


def _narrow_rows(source, plan, job, ctx, original, ground, row):
    """세로로 긴 칸에서 진입 크기의 절반 이하가 된 가로 글을 어절 단위로 다시 맞춘다."""
    from src.alpha_contact import touches as _touches

    size, judged = plan.font_size, source.judged_size
    if (not judged or not job.entry_size or size * 2 > job.entry_size or size >= judged
            or job.target_height < 2 * job.target_width or job.displaced or plan.align != "center"
            or source.user_edited or source.look_chosen or source.line_box is not None or source.text_box is None
            or plan.opening or plan.style.item_colors or plan.style.stroke_width or plan.style.slant
            or max(plan.style.color[:3]) >= 128):
        return None
    target = _source_height(original, ground, source.text_box, judged)
    height = _body_height(plan)
    if not height or not target or target <= height:
        return None
    style = replace(plan.style, horizontal_scale=min(plan.style.horizontal_scale, config.DIALOGUE_WIDTH / 100),
                    line_spacing=min(plan.style.line_spacing, 1.0))
    # 원래 중심에서 한 글자 이내로만 옮기고 가까운 자리부터 검사한다.
    reach = min(size, config.BUBBLE_EDGE_SAFE_MARGIN)
    offsets = range(-reach, reach + 1)
    shifts = sorted((x*x + y*y, x, y) for x in offsets for y in offsets if x*x + y*y <= reach*reach)
    limit = min(int(judged), int(source.drawn_cap or judged), round(size * target / height) + 1)
    for px in range(limit, size, -1):
        base = replace(plan, font_size=px, style=style, initial_bbox=None)
        if not height < _body_height(base) <= target:
            continue
        for text in _wraps(job, base):
            trial = replace(base, text=text)
            if not qa.keeps_text_and_look(base, trial, source.translated_text):
                continue
            row.renders += 1
            layer = qa.render_plan(trial)
            if not layer.ink_bbox:
                continue
            # 회전으로 번진 옅은 화소와 내민 부호까지 흰 종이 안에 둔다.
            alpha = np.asarray(layer.layer.getchannel("A")) > 0
            full = replace(layer, ink_mask=alpha, ink_offset=(0, 0), fit_mask=None)
            ys, xs = np.nonzero(alpha)
            for _, dx, dy in shifts:
                if not qa.evaluate(full.shifted(dx, dy), ctx).ok:
                    continue
                moved = layer.shifted(dx, dy)
                paper = ground[ys + moved.paste_y, xs + moved.paste_x]
                if np.all(paper >= 220) and qa.evaluate(moved, ctx).ok and not _touches(moved, ctx.occupied):
                    return moved
    return None


def _ink_runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _confirmed_body(gray, glyph, inverted):
    # 본문보다 가는 후리가나와 점을 빼고 줄 두께와 낱자 잉크를 함께 확인한다.
    if gray.size == 0:
        return False
    ink = gray > 150 if inverted else gray < 145
    if glyph < 12:
        # 작은 글은 테두리에서 떨어진 낱자 넷의 높이가 일치해야 한다.
        stats = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2]
        heights = [h for x, y, w, h, area in stats[1:]
                   if min(x, y) > 0 and x + w < gray.shape[1] and y + h < gray.shape[0]
                   and 0.65 * glyph <= w <= 1.3 * glyph and glyph <= h <= 1.4 * glyph
                   and 0.15 <= area / (w * h) <= 0.75]
        return len(heights) >= 4 and max(heights) - min(heights) <= 2
    if gray.shape[0] > gray.shape[1]:
        ink = ink.T
    lines = _ink_runs(ink.mean(axis=1) > 0.035)
    if not len(lines) or max(end - start for start, end in lines) > 1.2 * glyph:
        return False
    count = 0
    for start, end in lines:
        if end - start < 0.8 * glyph:
            continue
        line = ink[start:end]
        for left, right in _ink_runs(line.any(axis=0)):
            if not 0.55 * glyph <= right - left <= 1.7 * glyph:
                continue
            piece = line[:, left:right]
            rows = np.flatnonzero(piece.any(axis=1))
            if rows[-1] - rows[0] + 1 >= 0.7 * glyph and 0.1 <= piece.mean() <= 0.75:
                count += 1
    return count >= 3


def restore_small_captions(page):
    # 좁고 긴 원문은 줄을 나누기 전에 식자 사본만 키우고 판 안쪽 맞춤과 상한은 그대로 둔다.
    if page.image_rgb is None:
        return
    for element in page.freeform_texts:
        glyph, size = element.outlier_glyph, element.font_size
        if (not glyph or not size or size > 0.7 * glyph or element.look_chosen or element.user_edited
                or element.keeps_breaks or element.text_box is None):
            continue
        x, y, r, b = (max(0, round(v)) for v in element.text_box[:4])
        crop = page.image_rgb[y:b, x:r]
        if not crop.size or b - y < 4 * (r - x):
            continue
        if _confirmed_body(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), glyph, element.style_inverted):
            element.font_size = round(min(1.3 * size, glyph))
            if element.font_char_ratio:
                element.font_char_ratio *= element.font_size / size


def _match_outlier(source, old, ctx, original, row):
    # 책과 쪽의 크기 맞춤이 끝난 뒤 해당 글만 고쳐 이웃 대사와 지우기 크기를 유지한다.
    plan, glyph = old.plan, source.outlier_glyph
    if (not glyph or not source.judged_size or source.look_chosen or source.user_edited
            or plan.angle or plan.style.item_colors or source.text_box is None):
        return None
    x, y, r, b = (max(0, round(v)) for v in source.text_box[:4])
    crop = original[y:b, x:r]
    if not crop.size or not _confirmed_body(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), glyph, source.style_inverted):
        return None
    height = _body_height(plan, minimum=1)
    size = plan.font_size
    if not height:
        return None
    if source.judged_size >= 1.5 * glyph:
        if height < 1.15 * glyph:
            return None
        wanted = max(config.MIN_READABLE_TEXT_SIZE, round(0.95 * glyph * size / height), int(np.ceil(size * 0.75)))
        if wanted >= size:
            return None
    else:
        if source.judged_size > 0.7 * glyph or height >= 0.8 * glyph or not source.drawn_cap:
            return None
        wanted = min(source.drawn_cap, round(glyph * size / height))
        if wanted <= size:
            return None
    trial = replace(plan, font_size=wanted, initial_bbox=None)
    adjusted = _body_height(trial, minimum=1)
    if adjusted < 0.9 * glyph or abs(adjusted - glyph) >= abs(height - glyph):
        return None
    row.renders += 1
    layer = qa.render_plan(trial)
    if not layer.ink_bbox or not qa.evaluate(replace(layer, fit_mask=None), ctx).ok:
        return None
    return layer


def _clear_caption(old, source, ground, others):
    # 큰 가로 자막이 흰 여백의 선에 닿을 때만 글자 크기를 유지한 채 빈 자리로 옮긴다.
    plan = old.plan
    if ((source.judged_size or 0) < 64 or source.look_chosen or source.user_edited
            or source.line_box is not None or plan.vertical or plan.angle or "\n" in plan.text
            or max(plan.style.color[:3]) >= 128 or plan.style.item_colors):
        return None
    x, y, r, b = old.ink_bbox
    if r - x < 3 * (b - y) or min(x, y) < 0 or r > ground.shape[1] or b > ground.shape[0]:
        return None
    if np.mean(ground[y:b, x:r] >= 220) < 0.95:
        return None
    gap = max(2, plan.font_size // 12)
    reach = plan.font_size // 2
    left, top = max(0, x - reach - gap), max(0, y - reach - gap)
    paper = ground[top:b + reach + gap, left:r + reach + gap]
    shade = cv2.cvtColor(paper, cv2.COLOR_RGB2GRAY)
    walls = cv2.erode(shade, np.ones((2 * gap + 1,) * 2, np.uint8), borderValue=0)
    hits = cv2.matchTemplate((walls < 150).astype(np.uint8), old.ink_mask.astype(np.uint8), cv2.TM_CCORR)
    if hits[y - top, x - left] < 0.5:
        return None
    dy, dx = np.nonzero(hits < 0.5)
    dx, dy = dx + left - x, dy + top - y
    distance = dx * dx + dy * dy
    ctx = qa.QAContext((ground.shape[1], ground.shape[0]), occupied=others)
    for i in np.argsort(distance):
        if distance[i] > reach * reach:
            break
        moved = old.shifted(int(dx[i]), int(dy[i]))
        if qa.evaluate(replace(moved, fit_mask=None), ctx).ok:
            return moved
    return None


def match_bodies(ground, image, report, drawn, jobs, groups, screen_bubbles, fixed_rows):
    """글마다 쓰기 방향과 가용 영역을 유지하고 실제 잉크가 들어가는 대안만 합성한다."""
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    attached = {i for group in groups for i in group}
    bubbles = {j.index: j for j in jobs}
    rows = {(row.kind, row.index): row for row in report.elements}
    counts = Counter(page.line_keys.values())
    result = drawn.copy()
    changed = False
    for at, (kind, index, old) in enumerate(drawn):
        row, plan = rows[kind, index], old.plan
        if row.unresolved or not old.ink_bbox or plan.anchor != "mm":
            continue
        job = bubbles[index] if kind == "bubble" else None
        if job:
            if (index in attached or index in screen_bubbles or job.fixed_size or plan.vertical
                    or job.interior is None or not rewrap_allowed(job.element)):
                continue
            element = page.speech_bubbles[index].text_element
            ctx = qa.QAContext(image.size, job.safe_rect, interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO)
        else:
            if index in fixed_rows:
                continue
            element = page.freeform_texts[index]
            bound = tuple(map(int, element.text_box[:4])) if plan.vertical else old.ink_bbox
            ctx = qa.QAContext(image.size, bound)
        key = page.line_keys[id(element)]
        source = page.copied_from.get(id(element))
        if not source or counts[key] != 1 or source.translated_text != element.translated_text:
            continue
        others = tuple(r for n, (_, _, r) in enumerate(result) if n != at)
        ctx = replace(ctx, occupied=others)
        room = not job or job.element.room is not None
        new = _fit(source, plan, job, ctx, page.image_rgb, ground, row) if room else None
        if new is None:
            new = _match_outlier(source, old, ctx, page.image_rgb, row)
        if new is None and not job:
            new = _clear_caption(old, source, ground, others)
            if new is not None:
                ctx = replace(ctx, safe_rect=None)
        if new is None and job and room:
            new = _narrow_rows(source, plan, job, ctx, page.image_rgb, ground, row)
        if new is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        result[at] = (kind, index, new)
        row.final = qa.evaluate(new, ctx)
        row.plan_after, row.strategy = new.plan, "body_size"
        changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)
