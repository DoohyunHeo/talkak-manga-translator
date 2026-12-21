"""식자가 끝난 글의 한글 본획 높이를 원고에서 지운 글자의 높이와 비교한다."""
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import config, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.freeform_rows import replay as _replay
from src.page_consistency import DIALOGUE_STYLES
from src.text_fitting import count_determiner_breaks, count_glued_breaks, worsens_phrasing
from src.text_renderer import render_text_layer as _render_text_layer
from src.text_wrapping import wrap_text_korean, worsens_line_breaks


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


def _body_height(plan):
    """테와 회전을 뺀 한글 본획 높이의 상위 사분위값. 낮은 자형과 부호의 영향을 줄인다."""
    letters = [c for c in plan.text if c.isalnum()]
    hangul = [c for c in letters if "가" <= c <= "힣"]
    if len(hangul) * 2 <= len(letters):
        return 0
    heights = _letter_heights(plan, hangul[:12])
    return sorted(heights)[3 * len(heights) // 4] if len(heights) >= 3 else 0

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
body_height = _body_height


def _wraps(job, plan):
    """번역의 공백에서만 줄을 나누고 기존 어구 보호 규칙을 따른다."""
    source = job.element.translated_text
    if plan.text.split() == source.split():
        yield plan.text
    text = wrap_text_korean(source, plan.font_path, plan.font_size, plan.style, job.target_width)
    if (text != plan.text and text.split() == source.split()
            and not worsens_line_breaks(source, plan.text, text)
            and count_determiner_breaks(source, text) <= count_determiner_breaks(source, plan.text)
            and count_glued_breaks(source, text) <= count_glued_breaks(source, plan.text)
            and not worsens_phrasing(source, plan.text, text)):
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


def _clear_place(layer, ctx, ground, reach):
    """기존 자리 안에서 어두운 선과 한 칸 떨어지는 가장 가까운 위치를 찾는다. 내민 부호와 테도 검사한다."""
    if layer.ink_mask is None:
        return None
    x, y, r, b = layer.ink_bbox
    left, top = max(0, x - reach - 1), max(0, y - reach - 1)
    paper = ground[top:b + reach + 1, left:r + reach + 1]
    if paper.shape[0] < b - y or paper.shape[1] < r - x:
        return None
    walls = cv2.erode(cv2.cvtColor(paper, cv2.COLOR_RGB2GRAY), np.ones((3, 3), np.uint8)) < 128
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
    for px in sizes:
        for candidate in _plans(job, plan, px, shrink):
            if row is not None:
                row.renders += 1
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
            or job.target_height < 2 * job.target_width or job.wall_pull or plan.align != "center"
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
                    or job.interior is None or job.element.room is None or not rewrap_allowed(job.element)):
                continue
            element = page.speech_bubbles[index].text_element
            ctx = qa.QAContext(image.size, job.safe_rect, interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO)
        else:
            if index in fixed_rows or plan.vertical_columns != 1:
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
        new = _fit(source, plan, job, ctx, page.image_rgb, ground, row)
        if new is None and job:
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
