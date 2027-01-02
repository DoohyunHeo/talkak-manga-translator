"""배치를 검사한 뒤 같은 칸의 말풍선 밖 팝 글꼴을 함께 조정하고, 칸 밖이나 옆 말풍선으로 넘친 글을 줄여 넣는다."""
from dataclasses import replace

import cv2
import numpy as np

from src import config, typeset_qa as qa
from src.alpha_contact import alpha_mask, touches
from src.body_size import letter_heights as _letter_heights
from src.bubble_shape import bubble_interior as _bubble_interior
from src.font_attributes import is_hollow_lettering_wide
from src.font_relative import SHAPE_MIN_PROB
from src.font_strokes import hollow_font, synthetic_bold_amount, with_font_stroke_floor
from src.freeform_rows import inside as _inside, replay as _replay
from src.reading_order import find_panels, panel_of
from src.text_renderer import render_text_layer as _render_text_layer


def _cell(box, panels):
    if box is None or len(panels) < 2:
        return None
    hits = [p.cell for p in panels if _inside(box[:4], p.cell)]
    return hits[0] if len(hits) == 1 else None


def _same_cut(a, b):
    if not a or not b:
        return False
    x, y, r, s = a
    u, v, w, z = b
    common = max(0, min(r, w) - max(x, u)) * max(0, min(s, z) - max(y, v))
    return common > 0 and common >= .9 * ((r - x) * (s - y) + (w - u) * (z - v) - common)


def _decorated(original, members):
    lines = {tuple(round(x) for x in (e.line_box or e.text_box)[:4]) for e in members}
    return len(lines) >= 2 and all(
        e.font_style_raw == "pop" and (e.font_style_scores or {}).get("pop", 0) >= SHAPE_MIN_PROB["pop"]
        and is_hollow_lettering_wide(original, e.text_box, round(e.visible_size or e.font_size))
        for e in members)


def _groups(page, ground, screen_groups, indices):
    texts = page.freeform_texts
    boxes = [e.text_box for e in page.text_elements() if e.text_box is not None]
    before, after = (find_panels(image, boxes) for image in (page.image_rgb, ground))
    groups = {}
    for i in indices:
        box = texts[i].text_box
        a, b = _cell(box, before), _cell(box, after)
        if not _same_cut(a, b):
            return
        groups.setdefault((a, b), set()).add(i)
    for cells, group in groups.items():
        if any(texts[i].user_edited for i in group):
            continue
        for screen in screen_groups:
            ids = {i for kind, i in screen if kind == "freeform"}
            if not group.intersection(ids):
                continue
            if len(ids) != len(screen) or not ids <= group or _decorated(page.image_rgb, [texts[i] for i in ids]):
                break
        else:
            yield cells, sorted(group)


def _hollow_centers(gray, size):
    """검은 테로 둘러싸인 흰 획을 낱자마다 하나씩 센다."""
    contours, tree = cv2.findContours((gray < 128).astype(np.uint8), cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    centers = []
    for i, (_, _, child, parent) in enumerate(tree[0]):
        if parent >= 0 or child < 0:
            continue
        x, y, w, h = cv2.boundingRect(contours[i])
        if not (.5 * size <= min(w, h) and max(w, h) <= 1.5 * size):
            continue
        if not x or not y or x + w >= gray.shape[1] or y + h >= gray.shape[0]:
            continue
        while child >= 0:
            hole = contours[child]
            _, _, a, b = cv2.boundingRect(hole)
            area = cv2.contourArea(hole)
            # 작은 글자 구멍과 단순한 네모·동그라미를 거른다.
            if (max(a, b) >= .75 * max(w, h) and area >= .15 * w * h
                    and area < .75 * a * b):
                centers.append((x + w / 2, y + h / 2))
                break
            child = tree[0, child, 0]
    return centers


def _repeated(gray, size):
    """나란한 두 열이나 두 줄에 속 빈 낱자가 두 개씩 이어지는지 본다."""
    centers = _hollow_centers(gray, size)
    if len(centers) < 4:
        return False
    for points in (centers, [(y, x) for x, y in centers]):
        pairs = [(x, y, u, v) for x, y in points for u, v in points
                 if abs(x - u) <= .5 * size and .7 * size <= v - y <= 1.6 * size]
        for x, y, u, v in pairs:
            for a, b, c, d in pairs:
                if (.8 * size <= a - x <= 2 * size and abs(y - b) <= .5 * size
                        and abs((c - u) - (a - x)) <= .4 * size and abs(v - d) <= .5 * size):
                    return True
    return False


def _sections(gray, paper, size):
    """어두운 본획 양옆에 지움판보다 밝은 가는 테가 보이는 단면을 센다."""
    rows, cuts = np.where(np.diff(gray >= 128, axis=1))
    if len(cuts) < 4:
        return 0
    edges = np.lib.stride_tricks.sliding_window_view(cuts + 1, 4)
    left, width, right = np.diff(edges, axis=1).T
    rim = np.maximum(left, right)
    keep = ((rows[:-3] == rows[3:]) & (width >= .08 * size) & (width <= .5 * size)
            & (rim < width) & (rim <= .2 * size))
    y = rows[:-3][keep, None]
    x = (edges[keep, :-1] + edges[keep, 1:]) // 2
    bands = gray[y, x].astype(np.int16)
    gain = bands - paper[y, x]
    return int(((bands[:, 1] <= 64) & (bands[:, ::2].min(axis=1) >= 180)
                & (gain[:, ::2].min(axis=1) > 32)).sum())


def _solid_style(old, element, original, ground):
    """원문 단면과 속 빈 글꼴의 실제 채움을 대조해 굵은 글자의 색을 정한다."""
    plan = old.plan
    style = plan.style
    size = plan.font_size
    x, y, r, b = (max(0, int(v)) for v in element.text_box[:4])
    if r <= x or b <= y or x >= original.shape[1] or y >= original.shape[0]:
        return None
    gray, paper = (cv2.cvtColor(im[y:b, x:r], cv2.COLOR_RGB2GRAY) for im in (original, ground))
    if _repeated(gray, size) or hollow_font(config.FONT_MAP["shouting"])[0]:
        return None
    if not hollow_font(plan.font_path)[0]:
        return None
    if style.hollow_body:
        # 분리테와 바깥테는 이미 채운 몸통을 기준으로 그린다.
        return style
    look = element.look or {}
    if (style.outer_color is not None or style.stroke_width <= 0 or look.get("tint") or look.get("rim_tint")
            or any(max(c) - min(c) > 24 for c in (style.color, style.stroke_color))):
        return None
    dark = max(style.stroke_color) < 128
    if dark == (max(style.color) < 128):
        return None
    if look.get("polarity") and (look["polarity"] == "dark") != dark:
        return None
    if not dark:
        gray, paper = 255 - gray, 255 - paper
    agree = _sections(gray, paper, size) + _sections(gray.T, paper.T, size)
    other = _sections(255 - gray, 255 - paper, size) + _sections(255 - gray.T, 255 - paper.T, size)
    if agree < size or agree <= 2 * other:
        return None
    pixels = np.asarray(old.layer)
    body = (pixels[:, :, 0] < 128) == dark
    # 외곽선을 통과하지 않고 가장자리로 나갈 수 없는 채움만 본획으로 센다.
    free = body | (pixels[:, :, 3] < 128)
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    inside = body & (pixels[:, :, 3] >= 192) & (labels != labels[0, 0])
    if int(inside.sum()) < size:
        return None
    return replace(style, color=style.stroke_color, stroke_color=style.color)


def _bold_plans(plan):
    """한글 낱자의 본획 높이가 유지되는 굵은 대사체 계획을 만든다."""
    chars = tuple(dict.fromkeys(c for c in plan.text if "가" <= c <= "힣"))
    if not chars or plan.vertical or plan.opening or plan.style.item_colors:
        return
    target = _letter_heights(plan, chars)
    if len(target) != len(chars):
        return
    path = config.FONT_MAP["shouting"]
    amount = synthetic_bold_amount("shouting") or 0
    rim = plan.style.stroke_width
    if plan.style.hollow_body and plan.style.outer_color is not None:
        amount = max(amount, 1.)
        rim = max(0., rim - 1.)
    style = with_font_stroke_floor(replace(
        plan.style, horizontal_scale=config.DIALOGUE_WIDTH / 100, hollow_body=False,
        embolden=amount > 0, embolden_amount=amount or 1., stroke_width=rim), path)
    step = plan.font_size * style.line_spacing
    first = None
    for size in range(plan.font_size, min(config.MAX_FONT_SIZE, int(1.3 * plan.font_size)) + 1):
        trial = replace(plan, font_path=path, font_size=size, initial_bbox=None,
                        style=replace(style, line_spacing=step / size))
        heights = _letter_heights(trial, chars)
        if len(heights) == len(target) and all(h >= old for h, old in zip(heights, target)):
            if first is None:
                first = size
            yield trial
            if size >= first + 1:
                break


def _body(plan):
    """회전 전 줄별 본획 높이와 전체 평균 획 폭을 잰다."""
    layer = _render_text_layer(plan.text, plan.font_path, plan.font_size, plan.style,
                               align=plan.align, passes=("fill",), lead_offset=plan.lead_offset)[0]
    alpha = np.asarray(layer.getchannel("A"))
    mask = (alpha >= 128).astype(np.uint8)
    edge = mask - cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    heights = []
    breaks = plan.text.count("\n")
    for threshold in (250, 255):
        rows = np.flatnonzero((alpha >= threshold).any(axis=1))
        gaps = np.flatnonzero(np.diff(rows) >= 4) + 1
        if not rows.size or (breaks and len(gaps) != breaks):
            return ()
        for run in np.split(rows, gaps if breaks else []):
            heights.append(int(run[-1] - run[0] + 1))
    return (*heights, 2 * int(mask.sum()) / max(1, int(edge.sum())))


def _bounds(old, cells, box):
    """원문과 기존 잉크에 인접하고 두 컷에 모두 속하는 범위만 탐색한다."""
    x, y, r, b = old.ink_bbox
    size = old.plan.font_size
    margin = max(2, round(size / 20))
    reach = round(.6 * size) if "\n" in old.plan.text else 0
    return (max(x - reach, max(c[0] for c in cells) + margin),
            max(y - size, int(box[1]) - reach, max(c[1] for c in cells) + margin),
            min(r + reach, min(c[2] for c in cells) - margin),
            min(b + size, int(box[3]) + reach, min(c[3] for c in cells) - margin))


def _lines(original, ground, old, rect):
    """원고와 지움판에 공통인 선과 강한 명암점을 망점에서 분리한다."""
    x, y, r, b = rect
    u, v, w, z = old.ink_bbox
    left, top = max(0, x - 8), max(0, y - 8)
    region = np.s_[top:b + 8, left:r + 8]
    crop = np.s_[y - top:b - top, x - left:r - left]
    a, g = (cv2.cvtColor(im[region], cv2.COLOR_RGB2GRAY) for im in (original, ground))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    contrast = np.maximum(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel),
                          cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel))
    thin = (contrast >= 28) & (cv2.absdiff(a, g) <= 8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8))
    extended = stats[:, 2:4].max(axis=1)[labels] >= 12
    art = thin & (extended | (contrast >= 64))
    covered = np.zeros_like(thin[crop])
    covered[v-y:z-y, u-x:w-x] = old.ink_mask
    edges = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return art[crop], thin[crop], covered, edges[crop] >= 64


def _crosses_outline(original, ground, element, style, size):
    """테가 있는 원문을 지운 자리에 뚜렷한 윤곽이 이어지는지 확인한다."""
    if not (element.look or {}).get("outline") or style.stroke_width <= 0:
        return False
    if abs(sum(style.color) - sum(style.stroke_color)) < 3 * 128:
        return False
    x, y, r, b = (max(0, int(v)) for v in element.text_box[:4])
    if r <= x or b <= y or x >= original.shape[1] or y >= original.shape[0]:
        return False
    a, g = (cv2.cvtColor(im[y:b, x:r], cv2.COLOR_RGB2GRAY) for im in (original, ground))
    edges = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    changed = (edges >= 64) & (cv2.absdiff(a, g) >= 28)
    _, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8))
    return np.any(stats[1:, 2:4] >= max(12, size / 4))


def _row_gap(layer):
    """테를 포함한 수평 글줄 사이의 최소 공백을 잰다."""
    if layer.plan.angle or layer.layer is None:
        return 0
    alpha = np.asarray(layer.layer.getchannel("A"))
    rows = np.flatnonzero((alpha >= 128).any(axis=1))
    gaps = np.diff(rows) - 1
    gaps = gaps[gaps > 0]
    return int(gaps.min()) if gaps.size and gaps.size == layer.plan.text.count("\n") else 0


def _at_source(layer, ctx, box):
    """안전 범위 안에서 잉크 중심을 원문 상자 중심에 맞춘다."""
    x, y, r, b = layer.ink_bbox
    left, top, right, bottom = ctx.safe_rect
    dx = min(right - r, max(left - x, round((box[0] + box[2] - x - r) / 2)))
    dy = min(bottom - b, max(top - y, round((box[1] + box[3] - y - b) / 2)))
    moved = layer.shifted(dx, dy)
    return (0, moved) if qa.evaluate(moved, ctx).ok else None


def _offset(layer, lines, ctx, split):
    """선에 새로 닿지 않는 이동 중 잔점과 겹치는 면적과 이동 거리를 줄인다."""
    art, thin, covered, edges = lines
    mask = layer.ink_mask.astype(np.uint8)

    def hits(area):
        return cv2.matchTemplate(area.astype(np.uint8), mask, cv2.TM_CCORR).round()

    blocked = art if split else thin & ~covered
    keep = hits(blocked) == 0
    if not keep.any():
        return None
    keep &= hits(thin) <= int((thin & covered).sum())
    iy, ix = np.where(keep)
    if not ix.size:
        return None
    dx = ix + ctx.safe_rect[0] - layer.ink_bbox[0]
    dy = iy + ctx.safe_rect[1] - layer.ink_bbox[1]
    added = hits(thin & ~covered)[iy, ix]
    cost = dx * dx + dy * dy + (dy - layer.plan.lead_offset[1]) ** 2
    if split:
        cost += hits(edges)[iy, ix].astype(int) * layer.plan.font_size ** 2
    for i in np.argsort(cost + added * layer.plan.font_size, kind="stable")[:32]:
        moved = layer.shifted(int(dx[i]), int(dy[i]))
        if qa.evaluate(moved, ctx).ok:
            return float(cost[i] + added[i] * layer.plan.font_size), moved
    return None


def _fit(plan, old, lines, ctx, row, geometry, source=None):
    """본획 크기와 목표 폭을 지키면서 필요한 경우 첫 줄과 나머지 줄 사이에 그림선을 둔다."""
    x, _, r, _ = old.ink_bbox
    original = _body(old.plan)
    if not original:
        return None
    split = "\n" in plan.text
    size = plan.font_size
    width = min(r - x, geometry.target_width)
    height = min(ctx.safe_rect[3] - ctx.safe_rect[1], geometry.target_height)
    choices = [(0, 0), (.5, 0), (-.5, 0), (1, 0), (-1, 0)]
    if source is None and split and not plan.angle and plan.lead_offset == (0, 0):
        choices.extend((extra, round(size * gap)) for gap in (.5, .75, 1.)
                       for extra in (0, 1, -1, -size / 8))
    gap = _row_gap(old) if split and source is not None else 0
    best = result = None
    chars = tuple(dict.fromkeys(c for c in plan.text if "가" <= c <= "힣"))
    target = _letter_heights(old.plan, chars)
    trims = range(7) if plan.text.count("\n") > 1 else (0,)
    for extra, up, trim in ((a, h, t) for a, h in choices for t in (trims if h else (0,))):
        if trim and plan.style.line_spacing * size - trim < .95 * size:
            continue
        style = replace(plan.style, letter_spacing=plan.style.letter_spacing + extra,
                        line_spacing=plan.style.line_spacing - trim / size)
        if extra < -1:
            if any(not ("가" <= c <= "힣" or c in ".,!?\n") for c in plan.text):
                continue
            # 줄 폭을 더 줄일 때는 실제로 마주 보는 낱자 획 사이에 틈을 남긴다.
            style = replace(style, ink_gap=max(1.25, size / 40))
        if up and style.outer_color is None:
            style = replace(style, stroke_width=min(style.stroke_width, max(3., .065 * size)))
        layer = qa.render_plan(replace(plan, style=style, lead_offset=(plan.lead_offset[0], plan.lead_offset[1] + up)))
        row.renders += 1
        if gap:
            # 굵은 테로 줄어든 공백만 모든 줄에 고르게 돌려준다.
            actual = _row_gap(layer)
            if 0 < actual < gap:
                style = replace(style, line_spacing=style.line_spacing + (gap - actual) / size)
                layer = qa.render_plan(replace(plan, style=style))
                row.renders += 1
        if not layer.ink_bbox:
            continue
        u, v, w, z = layer.ink_bbox
        if w - u > width or z - v > height:
            continue
        placement = _at_source(layer, ctx, source) if source is not None else _offset(layer, lines, ctx, split)
        if placement is None:
            continue
        cost, moved = placement
        score = (extra < -1, cost + up * up + abs(extra) * size)
        if best is not None and score >= best:
            continue
        current = _body(layer.plan)
        if len(current) != len(original) or any(a < b for a, b in zip(current, original)):
            continue
        # 행간에 따라 글자 기준선의 반올림도 달라져 최종 계획으로 다시 잰다.
        heights = _letter_heights(moved.plan, chars)
        if len(heights) != len(target) or any(h < t for h, t in zip(heights, target)):
            continue
        best, result = score, moved
    return result


def settle_outside_pop(ground, image, report, drawn, screen_groups, geometries):
    page = report.page
    texts = page.freeform_texts
    positions = {i: at for at, (kind, i, _) in enumerate(drawn)
                 if kind == "freeform" and texts[i].font_style == "pop"}
    if (not positions or "pop" in config.PLAIN_STYLES or page.image_rgb is None
            or page.image_rgb.shape != ground.shape):
        return image, drawn
    rows = {row.index: row for row in report.elements if row.kind == "freeform"}
    result = drawn.copy()
    changes = {}
    for cells, group in _groups(page, ground, screen_groups, positions):
        if any(kind == "bubble" and layer.plan.font_path == config.FONT_MAP["pop"]
               and any(_inside(page.speech_bubbles[i].text_element.text_box, cell) for cell in cells)
               for kind, i, layer in drawn):
            continue
        pending = {}
        for i in group:
            at = positions[i]
            old = drawn[at][2]
            if (i not in geometries or geometries[i].frame or rows[i].unresolved or not old.ink_bbox
                    or texts[i].size_choice or old.plan.font_path != config.FONT_MAP["pop"]
                    or page.line_keys[id(texts[i])] in report.pieces
                    or not all(_inside(old.ink_bbox, cell) for cell in cells)):
                break
            others = tuple(pending.get(j, layer) for j, (_, _, layer) in enumerate(result) if j != at)
            bounds = _bounds(old, cells, texts[i].text_box)
            if not _inside(old.ink_bbox, bounds):
                break
            ctx = qa.QAContext(image.size, bounds, occupied=others, full_ink=True)
            style = _solid_style(old, texts[i], page.image_rgb, ground)
            if style is None:
                break
            source = None
            if (old.plan.lead_offset == (0, 0)
                    and _crosses_outline(page.image_rgb, ground, texts[i], style, old.plan.font_size)):
                source = texts[i].text_box
            lines = None if source is not None else _lines(page.image_rgb, ground, old, bounds)
            new = None
            for plan in _bold_plans(replace(old.plan, style=style)):
                new = _fit(plan, old, lines, ctx, rows[i], geometries[i], source)
                if new is not None:
                    break
            if new is None:
                break
            pending[at] = new
        else:
            for at, layer in pending.items():
                result[at] = (*drawn[at][:2], layer)
            changes.update({at: (layer, cells) for at, layer in pending.items()})
    if not changes or not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
        return image, drawn
    for at, (layer, cells) in changes.items():
        i = drawn[at][1]
        texts[i].font_style, texts[i].font_style_reason = "shouting", "pop_without_group_shape"
        report.auto_styles[page.line_keys[id(texts[i])]] = "shouting"
        rows[i].plan_after, rows[i].strategy = layer.plan, "outside_pop"
        others = tuple(r for j, (_, _, r) in enumerate(result) if j != at)
        bounds = _bounds(drawn[at][2], cells, texts[i].text_box)
        ctx = qa.QAContext(image.size, bounds, occupied=others, full_ink=True)
        rows[i].final = qa.evaluate(layer, ctx)
    return _replay(ground, result), result


_SPILL_SHARE = 0.05      # 글자 화소 가운데 넘친 몫이 이 이상일 때만 다시 맞춘다 (원고의 획이 말풍선에 닿았는지도 이 몫으로 본다)
_LINE_MAX = 8            # 말풍선을 두른 선으로 볼 굵기의 상한 (px)
_SHAPE_MARGIN = 2 * _LINE_MAX  # 말풍선 모양과 두른 선을 담으려고 말풍선 상자 밖으로 더 보는 폭 (px)
_ERASED_CHANGE = 40      # 원고와 지운 그림의 채널 차이가 이보다 크면 지워진 획
_SPILL_FLOOR = 0.6       # 넘친 글을 줄이는 한도 ÷ 원문 글자 크기
_SPILL_FLOOR_GROUND = 0.85  # 칸이나 말풍선은 넘지 않고 어두운 바탕 옆의 흰 곳에만 걸친 글의 한도
_SPILL_FLOOR_LINE = 0.85  # 말풍선 선에만 길게 걸친 글의 한도 ÷ 지금 크기
_SPILL_EASY = 0.7        # 진한 그림을 덜 덮으려고 더 줄여 보는 한도 ÷ 지금 크기
_SPILL_REACH = 1.0       # 넘친 글을 옮기는 한도 ÷ 지금 글자 크기
_SPILL_GAP = 0.06        # 다시 놓을 때 넘으면 안 되는 곳과 둘 틈 ÷ 원문 글자 크기
_SPILL_GROUND = 60, 225  # 바탕 전체가 앞 값보다 어두우면, 뒤 값보다 밝은 곳은 그 바탕의 밖이다
_SHEET_TONE = 32         # 종이 바탕으로 볼 밝기 차이의 한도
_SHEET_FILL = 0.4        # 글 상자에서 종이 바탕이 차지해야 하는 비율
_SHEET_SOLID = 0.85      # 종이로 볼 모양의 넓이 ÷ 볼록하게 두른 넓이
_SHEET_SIZE = 14, 0.3    # 종이를 두른 상자의 상한 (글 상자 넓이의 배, 쪽 넓이의 비율)
_SHEET_FLOOR = 0.9       # 종이 안에 넣으려고 줄이는 한도 ÷ 지금 크기
_SHEET_HOLD = 0.85       # 원고 글자가 이 비율 이상 안에 있어야 그 글이 놓인 종이로 본다
_SHEET_LEFT = 0.01       # 옮긴 글이 원고 글보다 더 나가 있어도 되는 몫
_SCENE_SIDES = 2         # 칸 선에 이만큼의 변이 닿은 바탕은 종이가 아니라 칸의 빈 배경으로 본다
_SCENE_NEAR = 0.008      # 칸 선에 닿은 것으로 볼 거리 ÷ 쪽의 긴 변
_SCENE_TOUCH = 0.1       # 칸의 빈 배경에 얹은 글이 옆 그림에 살짝 닿은 것으로 볼 몫의 한도
_SCENE_REACH = 1.0       # 살짝 닿은 글을 옮기는 한도 ÷ 지금 글자 크기


def _source_strokes(erased, home, bubble):
    """원고의 글 상자(home) 안에서 지워진 획(erased) — 말풍선 bubble의 대사가 지워진 자리는 뺀다. 지워진 획이 없으면 상자 전체."""
    top, left = home[0].start, home[1].start
    u, v, s, t = (max(0, round(n)) for n in np.subtract(bubble.text_element.text_box[:4], (left, top, left, top)))
    strokes = erased.copy()
    strokes[v:t, u:s] = False
    return strokes if strokes.any() else ~strokes


def _bubble_shapes(bubble, gray):
    """(쪽에서 말풍선 둘레를 잘라 낸 자리, 그 안에서 말풍선 안쪽, 안쪽에 두른 선을 더한 것). 흰 안쪽을 잴 수 없으면 둘 다 말풍선
    상자에 꼭 맞는 타원이고, 끊긴 테두리로 흰 바탕이 새면 그 타원 안의 흰 안쪽이다. 선은 안쪽에서 한 화소씩 넓혀 어두운 동안만
    더하고, 끝이 보이지 않는 검은 배경이면 더하지 않는다."""
    u, v, s, t = bubble.bubble_box[:4]
    x, y = max(0, int(u) - _SHAPE_MARGIN), max(0, int(v) - _SHAPE_MARGIN)
    window = np.s_[y:int(t) + _SHAPE_MARGIN, x:int(s) + _SHAPE_MARGIN]
    gray_near = gray[window]
    if not gray_near.size:  # 쪽 밖의 말풍선
        return window, gray_near, gray_near
    center = round((u + s) / 2) - x, round((v + t) / 2) - y
    oval = cv2.ellipse(np.zeros(gray_near.shape, np.uint8), center, (max(1, round((s - u) / 2)), max(1, round((t - v) / 2))), 0, 0, 360, 1, -1)
    room = _bubble_interior(gray, bubble.bubble_box, bubble.text_element.text_box)
    if room is None:
        return window, oval, oval
    shape, left, top = (room[0] > 0).astype(np.uint8), room[1] - x, room[2] - y
    inside = np.zeros_like(oval)
    inside[top:top + shape.shape[0], left:left + shape.shape[1]] = shape
    if shape[0].any() or shape[-1].any() or shape[:, 0].any() or shape[:, -1].any():
        return window, inside & oval, inside & oval
    lined = inside
    for _ in range(_LINE_MAX):
        wider = cv2.dilate(lined, np.ones((3, 3), np.uint8))
        if np.median(gray_near[wider > lined]) >= 128:
            return window, inside, lined
        lined = wider
    return window, inside, inside


def _is_scene(sheet, element, panels, bubbles):
    """닫힌 바탕(sheet)이 종이가 아니라 칸의 빈 배경인가 — 말풍선이 아니면서 칸 선에 두 변 이상 닿아 있다."""
    if not panels or any(2 * sheet[max(0, int(v)):max(0, round(t)), max(0, int(u)):max(0, round(s))].sum() > sheet.sum()
                         for u, v, s, t in (bubble.bubble_box[:4] for bubble in bubbles)):
        return False
    left, top, width, height = cv2.boundingRect(sheet)
    sides = zip((left, top, left + width, top + height), panels[panel_of(element.text_box, panels)].box)
    return sum(abs(a - b) <= _SCENE_NEAR * max(sheet.shape) for a, b in sides) >= _SCENE_SIDES


def _own_sheet(element, original, ground, gray):
    """(원고 글이 놓여 있던 닫힌 바탕(종이·팻말·말풍선)의 안쪽, 원고 글자가 그 밖으로 나가 있던 비율) —
    테두리가 트였거나 너무 넓거나 울퉁불퉁하면 None."""
    height, width = gray.shape
    x, y, r, b = element.text_box[:4]
    left, top, right, bottom = max(0, int(x)), max(0, int(y)), min(width, round(r)), min(height, round(b))
    if min(right - left, bottom - top) < 8 or original is None or original.shape != ground.shape:
        return None
    home = np.s_[top:bottom, left:right]
    strokes = cv2.absdiff(original[home], ground[home]).max(axis=2) > _ERASED_CHANGE
    if not strokes.any():
        return None
    source, tone = cv2.blur(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), (2, 2)), int(np.median(gray[home]))
    paper = cv2.inRange(source, max(0, tone - _SHEET_TONE), min(255, tone + _SHEET_TONE))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    counts = np.bincount(labels[home].ravel(), minlength=len(stats))
    counts[0] = 0
    at = int(counts.argmax())
    u, v, w, h = stats[at][:4]
    times, share = _SHEET_SIZE
    if (counts[at] < _SHEET_FILL * strokes.size or min(u, v) <= 1 or u + w >= width - 1 or v + h >= height - 1
            or w * h > min(times * strokes.size, share * height * width)):
        return None
    outlines, _ = cv2.findContours((labels[v:v + h, u:u + w] == at).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE, offset=(int(u), int(v)))
    outline = max(outlines, key=cv2.contourArea)
    sheet = cv2.drawContours(np.zeros_like(gray), [outline], -1, 1, -1)
    held = sheet[home][strokes].mean()
    if sheet.sum() < _SHEET_SOLID * cv2.contourArea(cv2.convexHull(outline)) or held < _SHEET_HOLD:
        return None
    return sheet, 1 - held


def _off_limits(element, panels, bubbles, original, ground, gray, kept=()):
    """(글이 넘어가면 안 되는 곳 — 제 칸의 밖과 원고 글이 닿지 않던 말풍선 안, 거기에 원문으로 남겨 둔 것을 더한 것, 그 말풍선
    안쪽의 가장자리 한 화소). 남겨 둔 것은 번역하지 않은 글 상자(kept)와, 어두운 바탕에 쓴 글이면 원고 글이 닿지 않던 흰
    덩어리(효과음의 말풍선)다. 원고 글이 걸쳐 있던 흰 덩어리는 글을 얹은 그림이라 막지 않는다. 원고 글이 있던 상자는 뺀다 — 기운
    글의 상자는 모서리가 옆 말풍선 안까지 들어가므로, 말풍선은 상자가 아니라 획이 닿았는지로 가르고 닿지 않은 말풍선은 상자
    안에서도 막는다."""
    height, width = gray.shape
    x, y, r, b = element.text_box[:4]
    left, top, right, bottom = max(0, int(x)), max(0, int(y)), min(width, round(r)), min(height, round(b))
    if left >= right or top >= bottom:
        return None
    area, rims = np.zeros(gray.shape, np.uint8), np.zeros(gray.shape, bool)
    slack = 0.1 * element.font_size
    if panels:
        u, v, s, t = panels[panel_of(element.text_box, panels)].box
        if x >= u - slack and y >= v - slack and r <= s + slack and b <= t + slack:
            area[:] = 1
            area[v:t, u:s] = 0
    home = np.s_[top:bottom, left:right]
    area[home] = 0
    erased = np.zeros((bottom - top, right - left), bool)
    if original is not None and original.shape == ground.shape:
        erased = cv2.absdiff(original[home], ground[home]).max(axis=2) > _ERASED_CHANGE
    for bubble in bubbles:
        window, shape, lined = _bubble_shapes(bubble, gray)
        if not shape.size:  # 쪽 밖의 말풍선
            continue
        inside = np.zeros_like(area)
        inside[window] = shape
        if inside[home][_source_strokes(erased, home, bubble)].mean() < _SPILL_SHARE:
            area[window] |= lined
            rims[window] |= shape > cv2.erode(shape, np.ones((3, 3), np.uint8))
    whole = area.copy()
    for u, v, s, t in (box[:4] for box in kept):
        if not (u <= (x + r) / 2 <= s and v <= (y + b) / 2 <= t):
            whole[max(0, int(v)):max(0, round(t)), max(0, int(u)):max(0, round(s))] = 1
    dark, white = _SPILL_GROUND
    if np.mean(gray[home] < dark) >= 0.9:
        count, blobs = cv2.connectedComponents((gray > white).astype(np.uint8))
        apart = np.ones(count, np.uint8)
        apart[0] = 0
        apart[blobs[home]] = 0
        whole |= apart[blobs]
    whole[home] = area[home]
    return area, whole, rims


def _pull_in(old, area, drawing, occupied, floor, reach, enough=0.0):
    """넘친 글을 가까이 옮기거나 줄여 area를 비운 배치, 한도까지 줄여도 다 비울 수 없으면 가장 적게 넘치는 배치."""
    clear = _clear_spot(old, area, drawing, occupied, floor, reach, enough)
    return _least_spilled(old, area, drawing, occupied, floor, reach) if clear is None else clear


def _least_spilled(old, area, drawing, occupied, floor, reach):
    """다른 글에 닿지 않으면서 area를 가장 적게 밟는 배치 — 밟는 몫이 1% 단위로 같으면 큰 글자를 고른다. 그래도 _SPILL_SHARE
    넘게 밟으면 줄여도 나아지지 않으므로 None."""
    height, width = area.shape
    taken = np.zeros(area.shape, np.float32)
    for other in occupied:
        if other.layer is not None:
            y, x = np.nonzero(alpha_mask(other))
            y, x = y + other.paste_y, x + other.paste_x
            seen = (y >= 0) & (x >= 0) & (y < height) & (x < width)
            taken[y[seen], x[seen]] = 1
    x, y, r, b = old.ink_bbox
    share, best = _SPILL_SHARE, None
    for size in range(old.plan.font_size, floor - 1, -1):
        layer = old if size == old.plan.font_size else qa.render_plan(replace(old.plan, font_size=size, line_join=None))
        if layer.ink_bbox is None:
            continue
        u, v, s, t = layer.ink_bbox
        ink = alpha_mask(layer)[v - layer.paste_y:t - layer.paste_y, u - layer.paste_x:s - layer.paste_x].astype(np.float32)
        left, top = max(0, round((x + r - (s - u)) / 2) - reach), max(0, round((y + b - (t - v)) / 2) - reach)
        window = np.s_[top:top + t - v + 2 * reach, left:left + s - u + 2 * reach]
        if not ink.any() or any(a < n for a, n in zip(area[window].shape, ink.shape)):
            continue
        spilled, covered, met = (cv2.matchTemplate(where[window].astype(np.float32), ink, cv2.TM_CCORR) / ink.sum()
                                 for where in (area, drawing, taken))
        ys, xs = np.nonzero((met * ink.sum() < 0.5) & (np.round(spilled, 2) < share))
        far = np.hypot(xs + left - (x + r - (s - u)) / 2, ys + top - (y + b - (t - v)) / 2)
        ys, xs, far = ys[far <= reach], xs[far <= reach], far[far <= reach]
        if len(ys):
            i = np.lexsort((far, np.round(covered[ys, xs], 2), np.round(spilled[ys, xs], 2)))[0]
            share = np.round(spilled[ys[i], xs[i]], 2)
            best = layer.shifted(int(xs[i]) + left - u, int(ys[i]) + top - v)
    return best


def _clear_spot(old, area, drawing, occupied, floor, reach, enough=0.0):
    """넘친 글을 가까이 옮기거나 줄여 area를 비운 배치 — 줄바꿈은 그대로 둔다. 진한 그림을 가장 덜 덮는 크기를 고르되, 덮는 몫이
    enough보다 작아지면 더 줄이지 않는다."""
    plan, best = old.plan, None
    height, width = area.shape
    x, y, r, b = old.ink_bbox
    middle = (x + r) / 2, (y + b) / 2
    for size in range(plan.font_size, floor - 1, -1):
        if best is not None and (best[0] < max(0.01, enough) or size < _SPILL_EASY * plan.font_size):
            break
        layer = old if size == plan.font_size else qa.render_plan(replace(plan, font_size=size, line_join=None))
        ink = alpha_mask(layer)
        rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
        if not len(rows):
            return None
        up, side = rows[0], cols[0]
        ink = ink[up:rows[-1] + 1, side:cols[-1] + 1].astype(np.float32)
        h, w = ink.shape
        left, top = max(0, round(middle[0] - w / 2) - reach), max(0, round(middle[1] - h / 2) - reach)
        right, bottom = min(width, left + w + 2 * reach), min(height, top + h + 2 * reach)
        if right - left < w or bottom - top < h:
            continue
        window = np.s_[top:bottom, left:right]
        over = cv2.matchTemplate(area[window].astype(np.float32), ink, cv2.TM_CCORR)
        covered = cv2.matchTemplate(drawing[window].astype(np.float32), ink, cv2.TM_CCORR) / max(1.0, float(ink.sum()))
        ys, xs = np.nonzero(over < 0.5)
        far = np.hypot(xs + left + w / 2 - middle[0], ys + top + h / 2 - middle[1])
        near = far <= reach
        ys, xs, far = ys[near], xs[near], far[near]
        shares = covered[ys, xs]
        for i in np.lexsort((far, np.round(shares, 2)))[:16]:
            if best is not None and shares[i] > best[0] - 0.01:
                break
            moved = layer.shifted(int(xs[i]) + left - side - layer.paste_x, int(ys[i]) + top - up - layer.paste_y)
            if not touches(moved, occupied):
                best = float(shares[i]), moved
                break
    return best and best[1]


def _back_inside(ground, gray, report, i, old, others, first=False):
    """말풍선 밖 글 i의 배치 old가 넘어가면 안 되는 곳(_off_limits)으로 넘쳤으면 안쪽으로 옮기거나 들어갈 때까지 줄인 배치,
    넘치지 않았거나 되돌릴 수 없으면 None. 원고 글이 있던 자리와 칸 안의 그림에 겹친 것은 넘친 것으로 보지 않는다.
    first: 처음 놓는 때 — 원문으로 남겨 둔 것을 밟은 글만 본다 (칸과 말풍선은 뒤의 맞춤이 끝난 다음에 본다)."""
    page = report.page
    element, plan = page.freeform_texts[i], old.plan
    if (not old.ink_bbox or element.user_edited or element.look_chosen or element.size_choice or element.offset_choice
            or element.line_box or element.keeps_breaks or plan.style.item_colors or not element.font_size
            or page.line_keys.get(id(element)) in report.pieces):
        return None
    panels = find_panels(ground, [b.bubble_box for b in page.speech_bubbles]
                         + [text.text_box for text in page.freeform_texts])
    limits = _off_limits(element, panels, page.speech_bubbles, page.image_rgb, ground, gray, page.untouched_boxes)
    if limits is None:
        return None
    beyond, area, rims = limits
    ys, xs = np.nonzero(alpha_mask(old))
    ys, xs = np.clip(ys + old.paste_y, 0, area.shape[0] - 1), np.clip(xs + old.paste_x, 0, area.shape[1] - 1)
    ratio = _SPILL_FLOOR if beyond[ys, xs].mean() >= _SPILL_SHARE else _SPILL_FLOOR_GROUND
    floor = max(config.MIN_READABLE_TEXT_SIZE, round(ratio * (element.judged_size or element.font_size)))
    reach = max(2, round(_SPILL_REACH * plan.font_size))
    moored = (area[ys, xs] > beyond[ys, xs] if first else area[ys, xs]).mean() < _SPILL_SHARE
    slight = along = False
    if moored and not first and np.count_nonzero(rims[ys, xs]) >= plan.font_size:
        line = cv2.dilate(rims.astype(np.uint8), np.ones((2 * _LINE_MAX + 1, 2 * _LINE_MAX + 1), np.uint8)) > 0
        if np.any(line[ys, xs] & (gray[ys, xs] < 100)):
            # 말풍선 가장자리를 따라 글자 하나만큼 걸치며 선을 덮으면 넘친 몫은 작아도 선이 지워져 보인다 — 옮기고, 조금만 줄인다
            moored, along = False, True
            floor = min(plan.font_size, max(config.MIN_READABLE_TEXT_SIZE, int(np.ceil(_SPILL_FLOOR_LINE * plan.font_size))))
    if moored:
        # 원고 글보다 더 종이에서 벗어났으면 종이 안으로 옮긴다 — 세로글을 가로로 눕히며 늘어난 폭의 절반까지는 옮겨도 된다
        own = None if first else _own_sheet(element, page.image_rgb, ground, gray)
        stray = 0.0 if own is None else np.mean(own[0][ys, xs] == 0)
        if own is None or stray < max(_SPILL_SHARE, own[1]):
            return None
        slight = (stray < _SCENE_TOUCH and not area[ys, xs].any()
                  and _is_scene(own[0], element, panels, page.speech_bubbles))
        area |= 1 - own[0]
        floor = min(plan.font_size, max(config.MIN_READABLE_TEXT_SIZE, int(np.ceil(_SHEET_FLOOR * plan.font_size))))
        reach = max(reach, round((old.ink_bbox[2] - old.ink_bbox[0]) / 2))
    x, y, r, b = (max(0, int(v)) for v in element.text_box[:4])
    # 글자가 놓인 바탕과 다른 쪽이 그림이다 — 흰 종이 위의 흰 글자는 검은 테두리로 읽히므로 검은 선을 피한다
    light = max(plan.style.color[:3]) > 128 and np.median(gray[y:b, x:r]) <= _SPILL_GROUND[1]
    drawing = gray > _SPILL_GROUND[1] if light else gray < 100
    gap = 2 * max(2, round(_SPILL_GAP * element.font_size)) + 1
    # 선에만 걸친 글은 그림을 지금보다 더 덮지 않는 가장 큰 글자로 둔다
    enough = float(drawing[ys, xs].mean()) if along else 0.0
    new = _pull_in(old, cv2.dilate(area, np.ones((gap, gap), np.uint8)), drawing, others, floor, reach, enough)
    if slight and new is not None:
        # 칸의 빈 배경에 얹은 글은 옆 그림에 살짝 닿아도 된다 — 원고 자리에서 글자 하나보다 멀어지면서까지 피하지 않는다
        (x, y, r, b), (u, v, s, t) = old.ink_bbox, new.ink_bbox
        if np.hypot(u + s - x - r, v + t - y - b) > 2 * _SCENE_REACH * plan.font_size:
            return None
    if moored and new is not None:
        # 옮겨도 원고 글보다 더 나가 있거나, 원고 글이 있던 자리와 가로·세로 모두 절반 넘게 겹치지 않으면 옮기지 않는다
        ys, xs = np.nonzero(alpha_mask(new))
        ys, xs = np.clip(ys + new.paste_y, 0, area.shape[0] - 1), np.clip(xs + new.paste_x, 0, area.shape[1] - 1)
        x, y, r, b = element.text_box[:4]
        u, v, s, t = new.ink_bbox
        if (np.mean(own[0][ys, xs] == 0) > own[1] + _SHEET_LEFT or 2 * (min(r, s) - max(x, u)) < min(r - x, s - u)
                or 2 * (min(b, t) - max(y, v)) < min(b - y, t - v)):
            return None
    return new


def _record(row, new, others, img_size):
    row.plan_after, row.strategy = new.plan, "pull_in"
    row.final = qa.evaluate(new, qa.QAContext(img_size, None, occupied=others))


def keep_off_originals(ground, gray, report, i, old, others):
    """말풍선 밖 글 i를 처음 놓을 때 원문으로 남겨 둔 효과음과 그 말풍선을 밟았으면 비켜 놓은 배치, 아니면 old 그대로."""
    row = next((row for row in report.elements if row.kind == "freeform" and row.index == i), None)
    new = _back_inside(ground, gray, report, i, old, others, first=True) if row is not None else None
    if new is None:
        return old
    _record(row, new, others, (gray.shape[1], gray.shape[0]))
    return new


def pull_in_spilled(ground, gray, image, report, drawn, skip):
    """모든 맞춤이 끝난 뒤에도 넘쳐 있는 말풍선 밖 글을 되돌린다 (_back_inside)."""
    rows = {row.index: row for row in report.elements if row.kind == "freeform"}
    layers, changed = drawn.copy(), False
    for at, (kind, i, old) in enumerate(drawn):
        if kind != "freeform" or i in skip or i not in rows:
            continue
        others = tuple(layer for n, (_, _, layer) in enumerate(layers) if n != at)
        new = _back_inside(ground, gray, report, i, old, others)
        if new is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        layers[at] = kind, i, new
        _record(rows[i], new, others, image.size)
        changed = True
    return (_replay(ground, layers), layers) if changed else (image, drawn)
