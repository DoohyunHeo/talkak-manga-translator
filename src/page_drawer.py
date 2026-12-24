"""페이지 식자 오케스트레이션.

안팎 글의 묶음과 크기를 준비한 뒤 말풍선 글을 보정하여 먼저 합성한다.
밖글은 그 점유를 피해 배치하며, 자동 식자는 합성 뒤 행 분리·몸통 맞춤과 추가 배치 보정도 한다.
render_page_text는 이미지 배열과 PageTypesetReport를 함께 돌려주고,
검수·보정 결과를 보고서와 로그로 노출한다.

이 파일은 쪽 전체의 식자 순서와 밖글 배치를 맡는다. 말풍선 대사의 글씨 모양·굵기
맞추기는 speech_weights, 말풍선 밖 글의 무리 보정은 freeform_groups, 둘이 함께 쓰는 묶기 잣대(크기가 비슷한가·맞닿았는가·
한 말풍선인가·같은 칸인가)는 speech_groups, 일감 만들기는 bubble_jobs·freeform_jobs, 검수 확정은 job_finalize, 쪽 안 크기·
방향 맞추기는 page_sizes에 있다.
"""
from dataclasses import replace
from typing import List

import numpy as np
from PIL import Image, ImageDraw

from src import config, typeset_qa
from src.apart_texts import restore_original
from src.final_ink import refine, restore_shouts, strengthen_folded, strengthen_tone_columns
from src.source_rim import mark_source_rims
from src.reading_order import panel_frame
from src.text_renderer import page_vertical_work
from src.data_models import AUTO_WEIGHT, PageData, TextElement
from src.text_layout import (
    place_freeform_plan, plan_freeform_text, is_column_box, resolve_freeform_geometry, rewrap_horizontal_at_size,
    split_column,
)
from src.speech_groups import WEIGHT_STYLES, joined_bubble_groups, same_size_source, source_px
from src.font_strokes import OWN_WEIGHT_STYLES
from src.freeform_groups import (
    freeform_panels, keep_shouts_gothic, raise_by_stem, reclassify_outside_lettering, unify_freeform_faces,
    unify_freeform_voices, unify_page_captions, unify_panel_lettering,
)
from src.bubble_jobs import TextJob, rewrap_allowed, page_dialogue_px, plan_speech_bubbles
from src.freeform_jobs import (
    follow_rim, freeform_neighbors, freeform_setup, keep_source_rows, mark_rim_carriers, multi_column_caption,
    settle_bare_rims,
)
from src.drawn_cap import cap_bubbles, cap_freeform
from src.body_size import calibrated_freeform, match_bodies, restore_small_captions
from src.outside_pop import pull_in_spilled, settle_outside_pop
from src.bubble_rows import place_bubble_rows
from src.bubble_position import avoid_ink, balance_source_center, ease_contacts, settle_asides
from src.freeform_layers import source_layers
from src.opening_emphasis import emphasize_openings
from src.speech_lead import place_speech_leads
from src.stroke_restore import restore_source_strokes
from src.job_finalize import balance_final_ink, finalize_bubble, finalize_job
from src.alpha_contact import dark_background_ink_counts as _dark_background_ink_counts
from src.glyph_metrics import freeform_body_angle, source_ink_middle
from src.item_lines import split_item_lines
from src.list_rows import match_listed_rows, split_listed_texts
from src.freeform_rows import level_row_sizes, place_separate_rows, split_staggered_texts
from src.page_sizes import (
    apply_dialogue_consistency, grow_dialogue, grow_emphasis, grow_emphasis_at_seams, match_attached_finals,
    line_piece_flow, match_piece_colors, panel_freeform_sizes, regrow_after_upright, screen_group_sizes, screen_line_groups,
    settle_piece_height, tilt_bubble_plans, unify_attached_sizes, unify_joined_directions, unify_screen_styles,
)


# 같은 칸에서 가까이 놓인 세로로 길쭉한 말풍선 밖 글들은 방향을 맞춘다 — 한 문장의 조각이 가로와 세로로 갈리면 다른 글처럼
# 읽힌다. 따로 계획했을 때 세로로 쓰이는 글이 곁(상자 사이가 큰 쪽 글자 크기의 _COLUMN_NEAR_EM배 안)에 있으면, 세로가 가로
# 크기의 _COLUMN_NEIGHBOR_RATIO배 이상일 때 따라 세로로 쓴다 (plan_freeform_text의 follow). 그 글과 글씨체·원문 글자 크기까지
# 같으면(same_size_source — 나란히 선 한 묶음의 단) _COLUMN_SIBLING_RATIO배 이상일 때 따른다
_COLUMN_NEAR_EM = 2.0
_COLUMN_SIBLING_RATIO = 0.6
_COLUMN_NEIGHBOR_RATIO = 0.9

# 번역 고치기에서 정한 굵기 → 손글씨·장식 글씨의 획을 굵은 대사 쪽으로 키울 몫
_WEIGHT_CHOICE_GAIN = {"standard": 0.0, "semibold": 0.5, "shouting": 1.0}


def _column_follow(img_pil, page_data, bubble_text_rects, screen_rows, dialogue_px, page_gray, clean_gray):
    """{말풍선 밖 글 번호: 곁의 세로 글을 따라 세로로 쓸 크기 비율}."""
    texts = page_data.freeform_texts
    keys = [i for i, text in enumerate(texts)
            if text.translated_text and i not in screen_rows and is_column_box(text.text_box)]
    if len(keys) < 2:
        return {}
    panel = freeform_panels(img_pil, page_data, keys)
    shared = [i for i in keys if sum(1 for j in keys if panel[j] == panel[i]) > 1]
    img_size = (img_pil.width, img_pil.height)

    def stands(i):
        element, font_path, style = freeform_setup(img_pil, texts[i], dialogue_px)
        plan, _ = plan_freeform_text(element, bubble_text_rects, img_size, font_path, style, page_gray=page_gray,
                                     frame_gray=clean_gray, **freeform_neighbors(page_data, i))
        return plan.vertical

    def near(i, j):
        a, b = texts[i].text_box, texts[j].text_box
        gap = max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3], 0.0)
        return gap <= _COLUMN_NEAR_EM * max(source_px(texts[i]), source_px(texts[j]))

    upright = [i for i in shared if stands(i)]
    follow = {}
    for i in shared:
        mates = [j for j in upright if j != i and panel[j] == panel[i] and near(i, j)]
        if mates:
            follow[i] = (_COLUMN_SIBLING_RATIO if any(same_size_source(texts[i], texts[j]) for j in mates)
                         else _COLUMN_NEIGHBOR_RATIO)
    return follow


def _turn_freeform(element, plan, geometry, font_path, style, occupied, img_size):
    """줄바꿈을 유지하고 회전한 크기로 배치와 겹침을 다시 계산한다."""
    def place(size):
        return place_freeform_plan(element, geometry, plan.text, size, False, None,
                                   font_path, style, occupied, img_size)

    turned = place(plan.font_size)
    x1, y1, x2, y2 = element.text_box
    if not element.size_choice and y2 - y1 >= x2 - x1:
        # 세로 원고를 가로로 놓을 때 돌린 덩어리가 배치 영역을 넘으면 읽기 크기 하한까지 줄인다.
        left, top, right, bottom = turned.initial_bbox
        ratio = min(geometry.target_width / max(1, right - left), geometry.target_height / max(1, bottom - top))
        size = max(config.MIN_READABLE_TEXT_SIZE, round(plan.font_size * ratio))
        if size < plan.font_size:
            turned = place(size)
    return follow_rim(turned, element)


def _strip_style(style, element, frame, original, gray):
    # 외접 상자의 흰 여백을 빼고 검은 띠 안에서 지워진 흰 획만 확인한다.
    look = element.look or {}
    if (original is None or original.ndim != 3 or element.look_chosen or look.get("basis") not in (None, "ink", "plain")
            or any(look.get(k) for k in ("outline", "rim_px", "tint", "rim_tint"))
            or style.outer_color is not None or style.hollow_body or style.item_colors):
        return style
    mask, x, y = frame.interior
    h, w = mask.shape
    inside = mask.astype(bool)
    ground = gray[y:y+h, x:x+w][inside]
    if not ground.size or np.mean(ground < 64) < 0.98:
        return style
    source = original[y:y+h, x:x+w][inside]
    white = (source.min(axis=1) >= 200) & (ground < 64)
    if not 0.025 <= white.mean() <= 0.45:
        return style
    return replace(style, color=(255, 255, 255), stroke_width=0.0, stroke_color=(0, 0, 0))


def _plate_positions(gray, rect, others, page, frame, minimum):
    """밝은 바탕에서 보호 영역과 이미 인쇄한 글을 뺀다."""
    import cv2

    x, y, r, b = rect
    blocked = (gray[y:b, x:r] < minimum).astype(np.uint8)
    for left, top, right, bottom in (*page.label_boxes, *page.panel_boxes, *page.untouched_boxes,
                                     *(box for _, box in page.erase_guard_holds)):
        cv2.rectangle(blocked, (int(left)-x, int(top)-y), (int(right)-x, int(bottom)-y), 1, -1)
    for poly in page.protected_polygons:
        cv2.fillConvexPoly(blocked, np.asarray(poly, np.int32) - (x, y), 1)
    for other in others:
        if other.layer is None:
            continue
        u, v = other.paste_x, other.paste_y
        l, t = max(x, u), max(y, v)
        end, base = min(r, u + other.layer.width), min(b, v + other.layer.height)
        if l < end and t < base:
            a = np.asarray(other.layer.getchannel("A"))
            blocked[t-y:base-y, l-x:end-x] |= a[t-v:base-v, l-u:end-u] > 0
    if minimum > 128:
        blocked = cv2.dilate(blocked, np.ones((3, 3), np.uint8))
    if frame and frame.interior:
        mask, u, v = frame.interior
        allowed = np.zeros_like(blocked)
        l, t = max(x, u), max(y, v)
        end, base = min(r, u + mask.shape[1]), min(b, v + mask.shape[0])
        if l < end and t < base:
            allowed[t-y:base-y, l-x:end-x] = mask[t-v:base-v, l-u:end-u] > 0
        blocked |= allowed == 0
    return blocked


def _nearest_plate(trial, ctx, blocked, center, reach):
    """회전 보간 끝까지 실제 알파로 빈 자리를 찾고 정수 좌표에서 재검사한다."""
    import cv2
    from src.alpha_contact import touches

    if trial.ink_bbox is None:
        return
    alpha = np.asarray(trial.layer.getchannel("A")) > 0
    l, t, r, b = trial.layer.getchannel("A").getbbox()
    ink = alpha[t:b, l:r].astype(np.uint8)
    if any(a > b for a, b in zip(ink.shape, blocked.shape)):
        return
    x, y = ctx.safe_rect[:2]
    score = cv2.matchTemplate(blocked, ink, cv2.TM_CCORR)
    rows, cols = np.nonzero(score < .5)
    if not len(rows):
        return
    dist = (cols + x + ink.shape[1]/2 - center[0])**2 + (rows + y + ink.shape[0]/2 - center[1])**2
    i = dist.argmin()
    if dist[i] > reach**2:
        return
    u, v = int(cols[i]), int(rows[i])
    if (blocked[v:v+b-t, u:u+r-l] & ink).any():
        return
    placed = typeset_qa.moved(trial, (x+u-l-trial.paste_x, y+v-t-trial.paste_y))
    full = replace(placed, ink_offset=(0, 0), ink_mask=alpha, fit_mask=None)
    if typeset_qa.evaluate(full, ctx).ok and not touches(placed, ctx.occupied):
        return placed


def _plate_layouts(old, element, escaped):
    """작아진 한 줄은 먼저 테만 줄이고, 밀려난 글은 어절 경계에서만 더 나눈다."""
    plan = old.plan
    size = plan.font_size
    style = replace(plan.style, stroke_width=1.)
    if not escaped:
        limit = min(round(element.judged_size), size + max(2, round(size * .35)))
        for px in range(limit, size, -1):
            yield replace(plan, font_size=px, style=style)
        return
    texts = [plan.text]
    source = element.translated_text or ""
    if rewrap_allowed(element) and "\n" not in source and 2 <= len(source.split()) <= 6:
        for pos, ch in enumerate(plan.text):
            if ch == " ":
                texts.append(plan.text[:pos] + "\n" + plan.text[pos+1:])
        texts.append(source.replace(" ", "\n"))
    for px in range(size, max(config.MIN_READABLE_TEXT_SIZE, round(.8*size))-1, -1):
        for text in dict.fromkeys(texts):
            new = replace(plan, text=text, style=style, font_size=px)
            if text == plan.text or typeset_qa.is_safe_alternative(plan, new, source):
                yield new


def _band_edges(gray, box):
    """상자 중심의 위아래를 둘러싼 긴 두 변 중 가장 가까운 평행 쌍을 잰다."""
    import cv2

    x, y, r, b = box
    w, h = r-x, b-y
    pad = min(w, h)//2
    l, t = max(0, x-pad), max(0, y-pad)
    crop = gray[t:b+pad//4, l:r+pad]
    edges = cv2.HoughLinesP(cv2.Canny(crop, 70, 150), 1, np.pi/360, round(.23*w),
                             minLineLength=round(.49*w), maxLineGap=max(4, round(.05*h)))
    if edges is None:
        return
    sides = []
    for i, j, u, v in edges[:, 0]:
        angle = np.degrees(np.arctan2(j-v, u-i))
        if not 6 <= abs(angle) <= 60:
            continue
        rad = np.radians(angle)
        d = ((x+r)/2-l-i)*np.sin(rad) + ((y+b)/2-t-j)*np.cos(rad)
        if .12*h < abs(d) < .7*h:
            sides.append((d, angle))
    pairs = [(a-below, (top+bottom)/2, a, below) for a, top in sides for below, bottom in sides
             if a > 0 > below and abs(top-bottom) < 4 and .32*h < a-below < h]
    if pairs:
        return min(pairs)


def _fit_band(old, element, box, gray, page, others, row):
    """기울기가 빠진 큰 글을 지워진 본획 가까이에 두고 띠 밖과 그림을 모두 피한다."""
    import cv2

    plan = old.plan
    x, y, r, b = box
    w, h = r-x, b-y
    source = element.translated_text or ""
    if (min(w, h) < 12 or not .65*h < w < 2*h or plan.font_size < .16*h or "\n" not in plan.text
            or not source or "\n" in source or not rewrap_allowed(element) or page.image_rgb is None
            or _role_dark(old, gray)[0] < .025 * plan.font_size**2):
        return
    dark = min(plan.style.color[:3]) >= 230
    if not dark and max(plan.style.color[:3]) > 50:
        return
    paper = gray[y:b, x:r]
    ink = page.image_rgb[y:b, x:r]
    removed = ((ink.min(2) > 190) & (paper < 65) if dark else (ink.max(2) < 75) & (paper >= 170))
    if not .035 < removed.mean() < .35:
        return
    edges = _band_edges(gray, box)
    if not edges:
        return
    height, angle, above, below = edges
    sy, sx = np.nonzero(removed)
    center = (float(np.median(sx)+x), float(np.median(sy)+y))
    pad = round(.18 * min(w, h))
    l, t = max(0, x-pad), max(0, y-pad)
    rect = l, t, min(gray.shape[1], r+pad), min(gray.shape[0], b+pad)
    back = 255-gray if dark else gray
    blocked = _plate_positions(back, rect, others, page, None, 180 if dark else 160)
    margin = max(2, round(.06*plan.font_size))
    blocked = cv2.dilate(blocked, np.ones((2*margin+1, 2*margin+1), np.uint8))
    yy, xx = np.indices(blocked.shape)
    rad = np.radians(angle)
    normal = (xx+l-(x+r)/2)*np.sin(rad) + (yy+t-(y+b)/2)*np.cos(rad)
    gap = .06*height
    blocked |= (normal < -above+gap) | (normal > -below-gap)
    ctx = typeset_qa.QAContext(gray.shape[::-1], rect, occupied=others, full_ink=True)
    style = replace(plan.style, stroke_width=0. if dark else 1.)
    texts = [source] if dark else [plan.text]
    if not dark:
        texts.extend(source[:i]+"\n"+source[i+1:] for i, c in enumerate(source) if c == " ")
    safe = [text for text in dict.fromkeys(texts)
            if typeset_qa.is_safe_alternative(plan, replace(plan, text=text), source)]
    for size in range(min(plan.font_size, round(.85*height)),
                      max(config.MIN_READABLE_TEXT_SIZE, round(.45*plan.font_size))-1, -1):
        for text in safe:
            trial = replace(plan, angle=float(angle), style=style, text=text, line_join=None,
                            align="center", anchor="mm", center_x=center[0], center_y=center[1], font_size=size)
            row.renders += 1
            placed = _nearest_plate(typeset_qa.render_plan(trial), ctx, blocked, center, .22*min(w, h))
            if placed and all(a <= b for a, b in zip(_role_dark(placed, gray), _role_dark(old, gray))):
                return placed, ctx, "dark_band" if dark else "paper_band"


def _turned_outline(original, patch, size):
    """흰 바탕에 검은 테로 둘러싸인 넓은 흰 속이 여러 글자에서 반복되는지 본다."""
    import cv2

    if np.mean(patch >= 235) < .98:
        return False
    line = original.max(axis=2) < 170
    if not .06 < line.mean() < .32:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~line).astype(np.uint8), connectivity=4)
    x, y, w, h, area = stats.T
    closed = ((x > 0) & (y > 0) & (x+w < patch.shape[1]) & (y+h < patch.shape[0])
              & (area >= .03*size**2) & (area < size**2))
    inside = closed[labels]
    near = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8))
    return closed.sum() >= 8 and .55*line.sum() < inside.sum() < 1.6*line.sum() and near[line].mean() > .65


def _light_plate(old, e, box, gray, page, others, row, geometry):
    x, y, r, b = box
    h, w = gray.shape
    center = ((x+r)/2, (y+b)/2)
    plan = old.plan
    size = plan.font_size
    patch = gray[y:b, x:r]
    if ("\n" in plan.text and page.image_rgb is not None
            and _turned_outline(page.image_rgb[y:b, x:r], patch, size)):
        rect = (max(0, x-2*size), max(0, y-2*size), min(w, r+2*size), min(h, b+2*size))
        ctx = typeset_qa.QAContext((w, h), rect, occupied=others, full_ink=True)
        style = _role_style(plan, "outlined_face", None)
        row.renders += 1
        trial = typeset_qa.render_plan(replace(plan, style=style))
        if trial.ink_bbox is None:
            return
        blocked = _plate_positions(gray, rect, others, page, geometry.frame, 200)
        yy, xx = np.nonzero(np.asarray(trial.layer.getchannel("A")))
        full = replace(trial, ink_mask=np.asarray(trial.layer.getchannel("A")) > 0, ink_offset=(0, 0), fit_mask=None)
        if (typeset_qa.evaluate(full, ctx).ok
                and not blocked[yy+trial.paste_y-rect[1], xx+trial.paste_x-rect[0]].any()):
            return trial, ctx, "turned_outline"
        return
    cx, cy = center
    distance = np.hypot(cx-plan.center_x, cy-plan.center_y)
    escaped = distance > max(2*size, (b-y)*.7)
    if escaped:
        if np.mean(patch >= 160) < .94:
            return
        yy, xx = np.nonzero((np.asarray(old.layer.getchannel("A")) > 0) & (np.asarray(old.layer.convert("L")) < 100))
        yy, xx = yy + old.paste_y, xx + old.paste_x
        if (not len(xx) or min(xx.min(), yy.min()) < 0 or xx.max() >= w or yy.max() >= h
                or np.mean(gray[yy, xx] < 100) < .15):
            return
    elif "\n" in plan.text and distance > .5*size:
        return
    elif size >= .92 * e.judged_size or np.mean(patch >= 185) < .72 or np.median(patch) < 220:
        return
    frame = geometry.frame
    pad = size if escaped else round(.5 * size)
    rect = (max(0, x-pad), max(0, y-pad), min(w, r+pad), min(h, b+pad))
    blocked = _plate_positions(gray, rect, others, page, frame, 155 if escaped else 128)
    ctx = typeset_qa.QAContext((w, h), rect, occupied=others, full_ink=True,
                               interior=frame.interior if frame else None)
    reach = min(distance * .6, (r-x)*.42) if escaped else size * .6
    for option in _plate_layouts(old, e, escaped):
        row.renders += 1
        trial = _nearest_plate(typeset_qa.render_plan(option), ctx, blocked, center, reach)
        if trial is not None:
            return trial, ctx, "plate_return" if escaped else "plate_thin"


def _settle_plates(ground, gray, image, report, drawn, geometries):
    from src.freeform_rows import replay

    rows = {(row.kind, row.index): row for row in report.elements}
    page = report.page
    accepted = False
    for at, (kind, index, old) in enumerate(drawn):
        plan, style = old.plan, old.plan.style
        if (kind != "freeform" or plan.vertical or old.ink_bbox is None
                or plan.opening or style.item_colors or style.hollow_body
                or style.outer_color is not None or style.stroke_width <= 2
                or plan.lead_offset != (0, 0)):
            continue
        e = page.freeform_texts[index]
        row = rows.get((kind, index))
        look = e.look or {}
        if (not row or not row.final.ok or e.user_edited or e.look_chosen or e.line_box or e.bounded_piece
                or page.line_keys.get(id(e)) in report.pieces or not e.judged_size
                or any(look.get(k) for k in ("tint", "rim_tint", "item_looks", "row_looks"))):
            continue
        x, y, r, b = map(round, e.text_box)
        w, h = image.size
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            continue
        others = tuple(t for i, (_, _, t) in enumerate(drawn) if i != at)
        box = x, y, r, b
        if plan.angle:
            if (plan.line_join or min(style.stroke_color[:3]) < 240 or max(style.color[:3]) > 64
                    or look.get("polarity") != "dark" or look.get("outline") or look.get("rim_px")):
                continue
            result = _light_plate(old, e, box, gray, page, others, row, geometries[index])
        else:
            result = _fit_band(old, e, box, gray, page, others, row)
        if not result:
            continue
        trial, ctx, strategy = result
        if not accepted and not np.array_equal(np.asarray(image), np.asarray(replay(ground, drawn))):
            return image
        drawn[at] = kind, index, trial
        row.plan_after, row.final = trial.plan, typeset_qa.evaluate(trial, ctx)
        row.strategy += "+" + strategy
        accepted = True
    return replay(ground, drawn) if accepted else image



def _fit_turned_ink(job, gray):
    # 회전 보간과 테두리까지 포함한 실제 잉크가 안쪽에 드는지 확인한다.
    mask, x, y = job.interior
    height, width = mask.shape
    sizes = range(job.plan.font_size, max(config.MIN_FONT_SIZE, int(job.plan.font_size * 0.8)) - 1, -1)
    choices = [(job.plan.style, size) for size in sizes]
    style = job.plan.style
    look = job.element.look or {}
    # 흰 판에서 자동으로 붙인 흰 테두리만 넘칠 때는 획을 더 줄이기 전에 테두리를 얇게 한다.
    if (not job.element.look_chosen and style.stroke_width > 2 and min(style.stroke_color[:3]) >= 240
            and max(style.color[:3]) <= 64 and style.outer_color is None and not style.hollow_body
            and not any(look.get(k) for k in ("outline", "rim_px", "rim_tint", "tint"))
            and mask.any() and np.mean(gray[y:y+height, x:x+width][mask > 0] >= 220) >= 0.9):
        choices.extend((replace(style, stroke_width=1.0), size) for size in sizes)
    for style, size in choices:
        plan = replace(job.plan, font_size=size, style=style)
        rendered = typeset_qa.render_plan(plan)
        if rendered.layer is None:
            break
        rows, cols = np.nonzero(np.asarray(rendered.layer.getchannel("A")))
        cols += rendered.paste_x - x
        rows += rendered.paste_y - y
        if (len(cols) and cols.min() >= 0 and rows.min() >= 0 and cols.max() < width and rows.max() < height
                and mask[rows, cols].all()):
            return replace(job, style=style, plan=plan, rendered=rendered)
    return job


def _bounded_piece_strip_style(page_data, clean_gray, element, style):
    # 분리된 조각은 띠 전체가 없어도 중앙의 지운 바탕과 원래 흰 획으로 반전 인쇄를 판별한다.
    if (element.bounded_piece and not element.look_chosen and page_data.image_rgb is not None
            and clean_gray is not None and style.outer_color is None and not style.item_colors
            and not style.hollow_body and not any((element.look or {}).get(k) for k in ("tint", "rim_tint"))):
        x, y, r, b = map(int, element.text_box)
        dx, dy = (r-x)//8, (b-y)//4
        area = np.s_[y+dy:b-dy, x+dx:r-dx]
        dark = clean_gray[area] < 64
        if dark.size and dark.mean() >= .98:
            white = page_data.image_rgb[area].min(axis=2) >= 200
            if .025 <= (white & dark).mean() <= .45:
                style = replace(style, color=(255, 255, 255), stroke_width=0., stroke_color=(0, 0, 0))
    return style


def _draw_freeform_texts(img_pil, background, page_data, bubble_text_rects, finalized, report, clean_gray,
                         screen_sizes=None, screen_rows=(), line_flow=None, row_groups=(), around=(), geometries=None,
                         grown=()):
    """번역된 말풍선 밖 글자를 계획·검수하고 페이지에 합성한다.

    겹침 회피 대상에 '이미 그린 프리텍스트'도 누적한다 — 효과음이 군집한
    컷(효과음 연타 등)에서 프리텍스트끼리 포개지는 것 방지. screen_rows는 화면 글줄 묶음에 든 말풍선 밖 글자 번호,
    line_flow는 한 줄에서 갈라 낸 조각의 {번호: (시작 x, 폭, 크기, 줄 크기)} (line_piece_flow) — 그 자리와 폭으로 놓는다.
    row_groups(split_staggered_texts)는 한 글에서 나눈 줄들 — 번역 고치기에서 돌리거나 옮긴 글이면 모두 제자리에
    맞춘 뒤 함께 돌리고 옮긴다.
    번역 고치기에서 글자 모양을 정한 글은 around(이웃 글의 렌더 결과)도 비켜 놓는다.
    grown(panel_freeform_sizes)에 든 글은 빈 바탕으로 더 넓혀 키운다.
    그린 글은 finalized(이미 그린 글 목록)에, 검수 결과는 report에 덧붙인다.
    """
    if not any(text.translated_text for text in page_data.freeform_texts):
        return set()
    framed = set()
    img_size = (img_pil.width, img_pil.height)
    occupied_rects = list(bubble_text_rects)
    drawn = []  # 이 쪽에 이미 그린 말풍선 밖 글
    # 컷 경계 스캔용 그레이스케일 (가로 확장이 옆 칸/이미지 끝을 넘지 않게)
    page_gray = np.asarray(img_pil.convert("L"))
    dialogue_px = page_dialogue_px(page_data)
    follow = _column_follow(img_pil, page_data, bubble_text_rects, screen_rows, dialogue_px, page_gray, clean_gray)
    group_of, waiting = {i: group for group in row_groups for i in group[0]}, {}
    for index, element in enumerate(page_data.freeform_texts):
        if not element.translated_text:
            continue

        fixtures = list(around) if element.look_chosen else []
        occupied = occupied_rects + [rendered.bbox for rendered in fixtures]
        element, font_path, style = freeform_setup(img_pil, element, dialogue_px)
        style = source_layers(page_data.image_rgb, clean_gray, element, font_path, style)
        style = _bounded_piece_strip_style(page_data, clean_gray, element, style)
        if index in (line_flow or {}):
            start, width = line_flow[index][:2]
            element = element.copy_with(text_box=[start, element.text_box[1], start + width, element.text_box[3]])
        plan, geometry = plan_freeform_text(element, occupied, img_size, font_path, style, page_gray=page_gray,
                                            screen_row=index in screen_rows, follow=follow.get(index),
                                            frame_gray=clean_gray, source_middle=source_ink_middle(
                                                page_data.image_rgb, background, element.text_box),
                                            grow=index in grown, **freeform_neighbors(page_data, index))
        if geometries is not None:
            geometries[index] = geometry
        plan = follow_rim(plan, element)
        fixed = bool(element.size_choice)
        rescued = None if fixed else multi_column_caption(element, plan, font_path, style, dialogue_px)
        if not fixed and plan.vertical:
            x1, _, x2, _ = element.text_box[:4]
            split = split_column(element, plan, ((x2 - x1, plan.vertical_column_height or 0),))
            rescued = split[:3] if split is not None else rescued
        if rescued is not None:
            columns, size, text = rescued
            plan = follow_rim(place_freeform_plan(element, geometry, text, size, True, plan.vertical_column_height,
                                                   font_path, style, occupied, img_size, columns=columns), element)
        if fixed:  # 번역 고치기에서 정한 크기 — 가로는 그 크기로 다시 줄바꿈, 세로는 단 모양 그대로 크기만
            size = int(element.size_choice)
            if plan.vertical:
                plan = place_freeform_plan(element, geometry, plan.text, size, True, plan.vertical_column_height,
                                           font_path, style, occupied, img_size, columns=plan.vertical_columns)
            else:
                wrapped = plan.text if not rewrap_allowed(element) else rewrap_horizontal_at_size(
                    element, geometry.target_width, geometry.target_height, font_path, style, size, in_bubble=False)[0]
                plan = place_freeform_plan(element, geometry, wrapped, size, False, None, font_path, style,
                                           occupied, img_size)
            plan = follow_rim(plan, element)
        forced = None if fixed else (screen_sizes or {}).get(index)
        if index in (line_flow or {}) and not fixed and not plan.vertical:
            # 한 줄에서 갈라 낸 조각 — 줄 단위로 정한 크기 그대로 한 줄로
            plan = follow_rim(place_freeform_plan(element, geometry, element.translated_text, forced, False, None,
                                                   font_path, style, occupied, img_size), element)
            plan = settle_piece_height(plan, element)
        if forced is not None and forced < plan.font_size and not plan.vertical:
            # 한 줄이던 글줄은 작아져도 한 줄 그대로 둔다
            wrapped = plan.text if "\n" not in plan.text else rewrap_horizontal_at_size(
                element, geometry.target_width, geometry.target_height, font_path, style, forced, in_bubble=False)[0]
            plan = follow_rim(place_freeform_plan(element, geometry, wrapped, forced, False, None, font_path, style,
                                                   occupied, img_size), element)
        elif forced is not None and forced < plan.font_size:
            plan = follow_rim(place_freeform_plan(element, geometry, plan.text, forced, True, plan.vertical_column_height,
                                                   font_path, style, occupied, img_size,
                                                   columns=plan.vertical_columns), element)
        if (not plan.vertical and index not in screen_rows and not element.line_box
                and element.angle_choice is None and page_data.image_rgb is not None):
            angle = freeform_body_angle(page_data.image_rgb, background, element.text_box, element.angle)
            if angle == element.angle and not (fixed or forced or geometry.frame or around or index in group_of):
                source = page_data.copied_from.get(id(page_data.freeform_texts[index]))
                if source and source.translated_text == element.translated_text:
                    plan = calibrated_freeform(source, plan, page_data.image_rgb, background, finalized)
            if angle != element.angle:
                element = element.copy_with(angle=angle)
                plan = _turn_freeform(element, plan, geometry, font_path, style, occupied, img_size)
            if not (fixed or index in group_of):
                rows = keep_source_rows(element, plan, geometry, font_path, style, occupied, img_size,
                                        page_data.image_rgb, background)
                if rows is not None:
                    plan = follow_rim(rows, element)
        if geometry.frame and geometry.frame.interior and abs(element.angle) > config.MIN_ROTATION_ANGLE:
            ink = _strip_style(plan.style, element, geometry.frame, page_data.image_rgb, clean_gray)
            if ink != plan.style or plan.vertical:
                style = ink
                plan = replace(plan, style=ink)
        job = TextJob(
            kind="freeform", index=index, element=element, font_path=font_path, style=style, plan=plan,
            target_width=geometry.target_width, target_height=geometry.target_height, geometry=geometry,
            safe_rect=geometry.frame.rect if geometry.frame else None,
            interior=geometry.frame.interior if geometry.frame else None,
            occupied_rects=tuple(occupied), img_size=img_size, fixed_size=fixed,
        )
        if job.interior and not fixed and abs(element.angle) > config.MIN_ROTATION_ANGLE:
            job = _fit_turned_ink(job, clean_gray)
        others = finalized + fixtures
        rendered = cap_freeform(job, finalize_job(job, img_size, others, report), img_size, others, report)
        if geometry.frame:
            framed.add(index)
        else:
            rendered = typeset_qa.nearer_home(rendered, bubble_text_rects, drawn + fixtures, img_size)
        members, angle = group_of.get(index, ((), None))
        if members and (element.offset_choice or angle):
            waiting.setdefault(members[0], (element.offset_choice, angle, []))[2].append(len(finalized))
        else:
            rendered = typeset_qa.legible(img_pil, typeset_qa.moved(rendered, element.offset_choice))
            typeset_qa.composite(img_pil, rendered)
        finalized.append(rendered)
        drawn.append(rendered)
        occupied_rects.append(rendered.bbox)
    for offset, angle, spots in waiting.values():
        for at, rendered in zip(spots, typeset_qa.turned([finalized[at] for at in spots], angle)):
            finalized[at] = typeset_qa.legible(img_pil, typeset_qa.moved(rendered, offset))
            typeset_qa.composite(img_pil, finalized[at])
    return framed


# 말풍선 밖 글 맞춤 설정의 예시 그림(설정 화면) — 칸 테두리 안에 원문 세로 글이 있던 좁은 자리 하나를 두고, 예시 문장을 그
# 설정으로 식자한다. 원문이 있던 자리는 점선 상자, 자리를 넓혔으면 넓힌 자리는 실선 상자로 그린다. 칸·자리는 화면이 옆에
# 놓는 예시 원문 그림(web/frontend/public/jp-samples/fit-source.png)과 같다
_EXAMPLE_SIZE = (420, 360)
_EXAMPLE_PANEL = (12, 12, 407, 347)
_EXAMPLE_BOX = (172, 40, 248, 320)
_EXAMPLE_PX = 30
_EXAMPLE_TEXT = "기다리고 기다리던 여름방학이 드디어 시작되었다."
_EXAMPLE_DASH = (8, 6)
_EXAMPLE_MARK_COLOR = (27, 143, 224)
_EXAMPLE_PAD = 6  # 넓힌 자리 상자를 글 덩어리에서 띄우는 폭


def _dashed_box(draw, box, color):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    for start in range(x1, x2, sum(_EXAMPLE_DASH)):
        end = min(x2, start + _EXAMPLE_DASH[0])
        draw.line([(start, y1), (end, y1)], fill=color, width=2)
        draw.line([(start, y2), (end, y2)], fill=color, width=2)
    for start in range(y1, y2, sum(_EXAMPLE_DASH)):
        end = min(y2, start + _EXAMPLE_DASH[0])
        draw.line([(x1, start), (x1, end)], fill=color, width=2)
        draw.line([(x2, start), (x2, end)], fill=color, width=2)


def draw_freeform_fit_example(fit):
    """(예시 그림, 글자 크기 — 원문의 %, 글을 앉힌 자리 폭 — 원래 자리의 배) — fit은 text_layout.FreeformFit."""
    image = Image.new("RGB", _EXAMPLE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle(_EXAMPLE_PANEL, outline="black", width=3)
    element = TextElement(text_box=list(_EXAMPLE_BOX), original_text="", font_size=_EXAMPLE_PX, font_style="narration",
                          angle=0, translated_text=_EXAMPLE_TEXT)
    element, font_path, style = freeform_setup(image, element, 0)
    page_gray = np.asarray(image.convert("L"))
    unwidened = resolve_freeform_geometry(element, page_gray=page_gray, fit=fit).target_width
    plan, geometry = plan_freeform_text(element, [], image.size, font_path, style, page_gray=page_gray, fit=fit)
    rendered = typeset_qa.render_plan(follow_rim(plan, element))
    x1, y1, x2, y2 = _EXAMPLE_BOX
    width = x2 - x1
    _dashed_box(draw, _EXAMPLE_BOX, _EXAMPLE_MARK_COLOR)
    if geometry.target_width > unwidened:
        width = max(width, float(geometry.target_width))
        center = (x1 + x2) / 2
        ink = rendered.ink_bbox or rendered.bbox
        draw.rectangle((min(center - width / 2, ink[0] - _EXAMPLE_PAD), min(y1, ink[1] - _EXAMPLE_PAD),
                        max(center + width / 2, ink[2] + _EXAMPLE_PAD), max(y2, ink[3] + _EXAMPLE_PAD)),
                       outline=_EXAMPLE_MARK_COLOR, width=2)
    typeset_qa.composite(image, rendered)
    return image, round(100 * plan.font_size / _EXAMPLE_PX), round(width / (x2 - x1), 1)


def _element_at(page_data, kind, index):
    return page_data.speech_bubbles[index].text_element if kind == "bubble" else page_data.freeform_texts[index]


def _of_line(drawn, page_data, line):
    """그린 글들((kind, 번호, 렌더 결과) 목록) 가운데 대사 번호가 line인 것의 자리."""
    return [at for at, (kind, index, _) in enumerate(drawn)
            if page_data.line_keys[id(_element_at(page_data, kind, index))] == line]


def _settled_choice(element, auto_style):
    """자동으로도 대사로 쓰는 글(auto_style)이면 글씨체를 정한 것과 굵기를 정한 것을 글씨체 칸 하나로 모은 대사 — 글씨체만
    정했으면 자동과 똑같이, 굵기만 정했으면 그 굵기의 대사로 그린다. 정한 것이 자동과 같으면 정하지 않은 글로 본다 — 정한 글은
    쪽 안 굵기 · 크기 맞추기에서 빠져, 같은 굵기를 골라도 크기가 달라질 수 있다."""
    if auto_style in WEIGHT_STYLES:
        if element.weight_choice == AUTO_WEIGHT:
            element = element.copy_with(style_choice=None, weight_choice=None)
        elif element.weight_choice and not element.style_choice:
            element = element.copy_with(style_choice=element.weight_choice, weight_choice=None)
    if element.style_choice and element.style_choice == auto_style and not element.weight_choice:
        element = element.copy_with(style_choice=None)
    return element


def _draw_chosen(inpainted_image, page_data, source, element, line, neighbours, skip_steps):
    """번역 고치기에서 글자 모양을 정한 글 하나(source)만 정한 대로(element) 두고 그린 (보고서, 그린 글들). 그 글이
    neighbours(이미 놓은 글의 렌더 결과)와 겹치면 비켜 놓은 결과로 바꾼다 — 자리를 직접 옮긴 글은 옮기기 전 자리로
    비킬지를 정하고, 그 자리에서 옮긴 만큼 간다."""
    view, around = page_data.without_choices({id(source): element.copy_with(offset_choice=None)}), ()

    def overlap(report, drawn):
        return sum(typeset_qa.overlap_pixels(drawn[at][2], other)
                   for at in _of_line(drawn, report.page, line) for other in neighbours)

    _, report, drawn = _draw_page(inpainted_image, view, skip_steps, separate=False)
    hit = overlap(report, drawn)
    if hit:
        _, aside_report, aside = _draw_page(inpainted_image, view, skip_steps, separate=False, around=neighbours)
        if overlap(aside_report, aside) < hit:
            around, report, drawn = neighbours, aside_report, aside
    if element.offset_choice:
        view = page_data.without_choices({id(source): element})
        _, report, drawn = _draw_page(inpainted_image, view, skip_steps, separate=False, around=around)
    return report, drawn


def _take_line(report, drawn, own_report, own_drawn, line, source):
    """쪽 전체를 자동으로 그린 결과(report·drawn)에서 대사 하나(line, 받은 쪽 자료의 source)를 정한 모양대로 그린 결과의
    것으로 바꿔 끼운다."""
    page, own_page = report.page, own_report.page
    slots = _of_line(drawn, page, line)
    made = [own_drawn[at] for at in _of_line(own_drawn, own_page, line)]
    if not slots or not made:
        return
    rows = {(row.kind, row.index): row for row in own_report.elements}
    places = [drawn[at][:2] for at in slots]
    report.elements = [row for row in report.elements if (row.kind, row.index) not in places]
    for n, (kind, index, rendered) in enumerate(made):
        at = slots[min(n, len(slots) - 1)]
        place = places[min(n, len(slots) - 1)]
        report.elements.append(replace(rows[kind, index], kind=place[0], index=place[1]))
        if n < len(slots):
            element = _element_at(own_page, kind, index)
            if place[0] == "bubble":
                page.speech_bubbles[place[1]].text_element = element
            else:
                page.freeform_texts[place[1]] = element
            page.line_keys[id(element)], page.copied_from[id(element)] = line, source
            drawn[at] = (*place, rendered)
        else:
            drawn.insert(at + n - len(slots) + 1, (*place, rendered))
    for at in reversed(slots[len(made):]):
        del drawn[at]


@panel_frame()
@page_vertical_work()
def render_page_text(inpainted_image, page_data: PageData, skip_steps=(), trace=None, *, final_ground=False):
    """번역 글자를 그리고 (이미지 배열, PageTypesetReport)를 돌려준다.

    번역 고치기에서 글자 모양을 정한 글이 있으면, 정한 것을 모두 걷어 낸 쪽을 먼저 그려 나머지 글은 그 결과를 쓰고, 정한 글은
    그 글의 것만 남긴 쪽을 따로 그려 바꿔 끼운다 — 크기·굵기 묶음은 자동으로 정한 값끼리 맞으므로 한 글을 고쳐도 이웃 글은
    그대로다. skip_steps·trace와 보고서의 page는 _draw_page에 적은 대로다."""
    chosen = [element for element in page_data.text_elements() if element.look_chosen]
    if not chosen:
        img_pil, report, drawn = _draw_page(inpainted_image, page_data, skip_steps, trace, final_ground=final_ground)
    else:
        plain = page_data.without_choices()
        _, report, drawn = _draw_page(inpainted_image, plain, skip_steps, trace, separate=False)
        sources = {id(copy): source for copy, source in zip(plain.text_elements(), page_data.text_elements())}
        report.page.copied_from = {key: sources[id(copy)] for key, copy in report.page.copied_from.items()}
        numbers = page_data.line_numbers()
        settled = [(numbers[id(source)], source, _settled_choice(source, report.auto_styles.get(numbers[id(source)])))
                   for source in chosen]
        settled = [(line, source, element) for line, source, element in settled if element.look_chosen]
        settled.sort(key=lambda item: not item[2].offset_choice)  # 직접 옮긴 글을 먼저 놓아, 모양만 정한 글이 그 자리를 비키게
        mine = {at for line, _, _ in settled for at in _of_line(drawn, report.page, line)}
        neighbours = [rendered for at, (_, _, rendered) in enumerate(drawn) if at not in mine]
        for line, source, element in settled:
            own_report, own_drawn = _draw_chosen(inpainted_image, page_data, source, element, line, neighbours, skip_steps)
            _take_line(report, drawn, own_report, own_drawn, line, source)
            # 뒤에 놓을 정한 글은 앞에 놓은 정한 글도 비킨다
            neighbours += [own_drawn[at][2] for at in _of_line(own_drawn, own_report.page, line)]
        img_pil = Image.fromarray(inpainted_image)
        for _, _, rendered in drawn:
            typeset_qa.composite(img_pil, rendered)
    report.log()
    result = np.array(img_pil)
    # 수동 이동을 포함한 최종 합성에서도 번호판 안에는 글을 찍지 않는다.
    restore_original(page_data, result, inpainted_image)
    for box in page_data.panel_boxes:
        x, y, r, b = map(int, box)
        result[y:b, x:r] = inpainted_image[y:b, x:r]
    if page_data.erase_guard_holds:
        clipped = []
        for key, (x, y, r, b) in page_data.erase_guard_holds:
            ground = inpainted_image[y:b, x:r]
            pixels = int(np.count_nonzero(np.any(result[y:b, x:r] != ground, axis=2)))
            if pixels:
                clipped.append((key, pixels))
            result[y:b, x:r] = ground
        # 실제 합성 RGB에서 되돌린 화소만 센다. 같은 색인 알파는 여기서 검출되지 않는다.
        report.erase_guard_clipped_rgb = tuple(clipped)
    return result, report


def _role_style(plan, role, color):
    style = plan.style
    size = plan.font_size
    if role == "solid_color":
        return replace(style, color=color)
    if role == "light_face":
        return replace(style, color=(255, 255, 255), stroke_color=(112, 112, 112),
                       stroke_width=min(2., .045*size), embolden=True, embolden_amount=1.15)
    if role == "outlined_face":
        return replace(style, color=(255, 255, 255), stroke_color=(0, 0, 0),
                       stroke_width=.12*size, embolden=True, embolden_amount=1.25)
    if role == "strong_face" and size >= 36:
        return replace(style, embolden=True, embolden_amount=1.4, stroke_width=max(style.stroke_width, .14*size))


def _role_dark(layer, gray):
    return _dark_background_ink_counts(layer, gray)


def _role_trial(old, trial, gray, ctx, protected, reach):
    """복잡한 바탕에서는 본획이 그림에 묻히지 않는 가까운 자리를 찾는다."""
    from src.alpha_contact import touches

    if trial.ink_bbox is None:
        return
    import cv2

    before = _role_dark(old, gray)
    mask = np.asarray(trial.layer.getchannel("A")) > 0
    ys, xs = np.nonzero(mask)
    offsets = [(0, 0)]
    if reach:
        # 먼저 상관 연산으로 겹치는 먹이 늘지 않는 후보를 좁힌다.
        x, y = trial.paste_x, trial.paste_y
        h, w = mask.shape
        l, t = max(0, x-reach), max(0, y-reach)
        r, b = min(gray.shape[1], x+w+reach), min(gray.shape[0], y+h+reach)
        if r-l < w or b-t < h:
            return
        ink = mask & (np.asarray(trial.layer.convert("L")) < 100)
        costs = cv2.matchTemplate((gray[t:b, l:r] < 100).astype(np.uint8), ink.astype(np.uint8), cv2.TM_CCORR)
        v, u = np.nonzero(costs <= before[0] + .5)
        offsets = sorted(zip((u+l-x).tolist(), (v+t-y).tolist()), key=lambda p: p[0]**2 + p[1]**2)
    for offset in offsets:
        placed = typeset_qa.moved(trial, offset)
        full = replace(placed, ink_mask=mask, ink_offset=(0, 0), fit_mask=None)
        if (not typeset_qa.evaluate(full, ctx).ok or touches(placed, ctx.occupied)
                or protected[ys + placed.paste_y, xs + placed.paste_x].any()):
            continue
        if all(a <= b for a, b in zip(_role_dark(placed, gray), before)):
            return placed


def _recover_roles(ground, image, report, drawn, *, ground_gray=None):
    import cv2
    from src.freeform_rows import replay

    rows = {(row.kind, row.index): row for row in report.elements}
    page = report.page
    gray = None
    accepted = False
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "freeform" or old.ink_bbox is None:
            continue
        e = page.freeform_texts[index]
        measured = (e.look or {}).get("letter_role")
        row = rows.get((kind, index))
        plan, style = old.plan, old.plan.style
        if (not measured or not row or not row.final.ok or e.user_edited or e.look_chosen
                or e.bounded_piece or e.line_box or page.line_keys.get(id(e)) in report.pieces
                or plan.line_join or plan.angle or plan.opening or "center_native_ellipsis" in row.strategy
                or style.color != (0, 0, 0) or style.stroke_color != (255, 255, 255)
                or style.item_colors or style.hollow_body or style.outer_color is not None):
            continue
        role, color = measured
        new = _role_style(plan, role, color)
        if not new or new == style:
            continue
        if gray is None:
            gray = ground_gray() if ground_gray is not None else cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
            protected = np.zeros_like(gray)
            for x, y, r, b in (*page.label_boxes, *page.panel_boxes, *page.untouched_boxes):
                cv2.rectangle(protected, (int(x), int(y)), (int(r), int(b)), 1, -1)
            for polygon in page.protected_polygons:
                cv2.fillConvexPoly(protected, np.asarray(polygon, np.int32), 1)
        others = tuple(t for i, (_, _, t) in enumerate(drawn) if i != at)
        reach = round(plan.font_size * .27) if role == "strong_face" else 0
        x, y, r, b = old.ink_bbox
        margin = reach + 4
        rect = (x-margin, y-margin, r+margin, b+margin)
        if reach:
            # 집중선 너머로 옮길 때 긴 가로·세로 칸선을 넘지 않는다.
            x, y = max(0, rect[0]), max(0, rect[1])
            patch = gray[y:rect[3], x:rect[2]]
            ink = (patch < 64).astype(np.uint8)
            for shape in ((1, plan.font_size), (plan.font_size, 1)):
                protected[y:rect[3], x:rect[2]] |= cv2.morphologyEx(
                    ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8), borderValue=0)
        ctx = typeset_qa.QAContext(image.size, rect, occupied=others, full_ink=True)
        variants = [new]
        if role == "strong_face":
            variants.extend(replace(new, embolden_amount=a) for a in (1., .7, .5, .35, .25))
        if role == "light_face":
            variants.append(replace(new, stroke_width=0.))
        for variant in variants:
            trial = typeset_qa.render_plan(replace(plan, style=variant))
            row.renders += 1
            result = _role_trial(old, trial, gray, ctx, protected, reach)
            if result is not None:
                break
        if result is None:
            continue
        if not accepted and not np.array_equal(np.asarray(replay(ground, drawn)), np.asarray(image)):
            return image
        drawn[at] = kind, index, result
        row.plan_after, row.final = result.plan, typeset_qa.evaluate(result, ctx)
        row.strategy += "+" + role
        accepted = True
    return replay(ground, drawn) if accepted else image


def _measured_contact_angle(plan, element):
    """원문에서 잰 작은 기울기가 자동 배치에 그대로 남아 있는지 본다."""
    return (config.MIN_ROTATION_ANGLE < abs(plan.angle) <= 12
            and element.angle_choice is None and plan.angle == element.angle
            and element.font_style in WEIGHT_STYLES and not plan.style.slant)


def _contact_plans(plan, element, width, keep_angle=False):
    """좁은 자리에서는 어절 단위 줄바꿈과 작은 장평 보정을 먼저 비교한다."""
    from src.text_renderer import LINE_HEAD_FORBIDDEN, LINE_TAIL_FORBIDDEN
    from src.text_wrapping import (
        adds_abbreviation_break,
        count_midword_breaks, count_name_breaks, count_single_char_lines,
        is_layout_equivalent, wrap_text_chars_loose, wrap_text_korean, wrap_text_seams,
    )

    source = element.translated_text or ""
    if (not rewrap_allowed(element) or plan.vertical or abs(plan.angle) > 12
            or plan.anchor != "mm" or plan.align != "center" or len(source) > 80):
        return

    # 좁은 칸의 긴 줄만 분할한다. 붙여야 하는 부호와 이름은 나누지 않는다.
    splits = []
    lines = plan.text.splitlines()
    for i, line in enumerate(lines):
        if len(line) < 4 or len(line)*plan.font_size < width:
            continue
        mid = len(line)//2
        if (line[mid] in LINE_HEAD_FORBIDDEN or line[mid-1] in LINE_TAIL_FORBIDDEN
                or not line[mid-1:mid+1].isalpha()):
            continue
        splits.append("\n".join(lines[:i]+[line[:mid], line[mid:]]+lines[i+1:]))
    # 기울기를 지킬 때는 글자 크기를 줄이지 않는다.
    if keep_angle and plan.angle and not _measured_contact_angle(plan, element):
        return
    angle = plan.angle if keep_angle else 0.
    floor = (plan.font_size if keep_angle else
             max(config.MIN_FONT_SIZE, round(.84 * plan.font_size), plan.font_size - 2))
    midword = count_midword_breaks(source, plan.text) if keep_angle else None
    singles = count_single_char_lines(plan.text) if keep_angle else None
    for size in range(plan.font_size, floor - 1, -1):
        for scale in (1., .9, .8):
            style = replace(plan.style, horizontal_scale=plan.style.horizontal_scale * scale,
                            line_spacing=1.18 if angle else max(plan.style.line_spacing, 1.28),
                            stroke_width=plan.style.stroke_width if keep_angle else min(plan.style.stroke_width, 1.))
            texts = [plan.text, *splits]
            for limit in (width, width * .85):
                for wrap in (wrap_text_korean, wrap_text_seams, wrap_text_chars_loose):
                    texts.append(wrap(source, plan.font_path, size, style, limit))
            for text in dict.fromkeys(texts):
                if (not is_layout_equivalent(source, text)
                        or adds_abbreviation_break(source, plan.text, text)
                        or count_name_breaks(source, text) > count_name_breaks(source, plan.text)):
                    continue
                if keep_angle and (count_midword_breaks(source, text) > midword + 1
                                   or count_single_char_lines(text) > singles):
                    continue
                cost = (3 * (plan.font_size - size) + 15 * (1 - scale)
                        + 4 * count_midword_breaks(source, text) + 6 * count_single_char_lines(text)
                        + .3 * text.count("\n"))
                yield cost, replace(plan, text=text, font_size=size, style=style, angle=angle)


def _contact_fit(old, element, row, job, image, gray, page, others, side, keep_angle=False):
    """원문 중심에 가까운 흰 바탕을 찾아 실제 알파 전체로 여백을 확인한다."""
    from src.job_finalize import with_text_margin
    from src.bubble_jobs import OUTLINE_MARGIN_RATIO

    x, y, r, b = element.text_box
    center = (x+r)/2, (y+b)/2
    best = None
    width = min(side[2]-side[0], job.safe_rect[2]-job.safe_rect[0])
    blocked_by_rect = {}
    for cost, plan in sorted(_contact_plans(old.plan, element, width, keep_angle), key=lambda p: p[0]):
        if best and cost >= best[0]:
            break
        size = plan.font_size
        rect = job.safe_rect
        if job.element.room is None:
            rect = with_text_margin(rect, size, job.margin_ratio)
        # 여백 판정에 쓰지 않는 희미한 번짐도 분할선이나 실제 바탕의 선을 넘지 못한다.
        pad = max(1, round(.25 * size))
        left, top = max(rect[0]-pad, side[0]), max(rect[1]-pad, side[1])
        right, bottom = min(rect[2]+pad, side[2]), min(rect[3]+pad, side[3])
        if left >= right or top >= bottom:
            continue
        bounds = left, top, right, bottom
        ctx = typeset_qa.QAContext(image.size, bounds, occupied=others, interior=job.interior,
                                   interior_margin_ratio=OUTLINE_MARGIN_RATIO, full_ink=True)
        trial = typeset_qa.render_plan(plan)
        row.renders += 1
        if bounds not in blocked_by_rect:
            blocked_by_rect[bounds] = _plate_positions(gray, bounds, others, page, job, 200)
        placed = _nearest_plate(trial, ctx, blocked_by_rect[bounds], center, 1.6 * size)
        ctx = replace(ctx, safe_rect=rect)
        if (placed is None or not typeset_qa.evaluate(placed, ctx).ok
                or not typeset_qa.evaluate(placed, replace(ctx, full_ink=False)).ok):
            continue
        score = cost + ((placed.plan.center_x-center[0])**2 + (placed.plan.center_y-center[1])**2) / size**2
        if not best or score < best[0]:
            best = score, placed, ctx
    return best


def _share_room(pair, image, gray, page, others):
    """원문 기울기를 지킨 배치를 먼저 찾고, 자리가 없을 때만 눕힌다."""
    if any(_measured_contact_angle(old.plan, element) for old, element, _, _ in pair):
        tilted = _share_contact_room(pair, image, gray, page, others, True)
        if tilted:
            return tilted
    return _share_contact_room(pair, image, gray, page, others, False)


def _share_contact_room(pair, image, gray, page, others, keep_angle):
    """원문 두 중심이 한 말풍선에 놓인 경우에만 좌우 순서를 지키며 함께 다시 맞춘다."""
    from src.alpha_contact import touches

    def center(item):
        x, y, r, b = item[1].text_box
        return (x+r)/2, (y+b)/2

    a, b = sorted(pair, key=center)
    (x, y), (u, v) = center(a), center(b)
    if u-x <= abs(y-v):
        return
    for _, _, _, job in (a, b):
        if not job or job.interior is None or not job.safe_rect:
            continue
        l, t, r, d = job.safe_rect
        if not (0 <= l <= x < u < r <= image.width and 0 <= t <= min(y, v) <= max(y, v) < d <= image.height):
            continue
        em = min(a[0].plan.font_size, b[0].plan.font_size)
        gap = max(3, round(.55 * em))
        # 먼저 놓인 큰 글도 줄을 나눌 수 있게 두 원문 사이에서 분할선을 바꿔 본다.
        best = None
        for fraction in (.5, .4, .6, .3, .7):
            cut = round(x + (u-x) * fraction - gap/2)
            fits = []
            for item, side in ((a, (l, t, cut, d)), (b, (cut+gap, t, r, d))):
                old, element, row, own = item
                fit = _contact_fit(old, element, row, own or job, image, gray, page, others, side, keep_angle)
                if not fit:
                    break
                fits.append(fit)
            if len(fits) == 2 and (not keep_angle or not touches(fits[0][1], (fits[1][1],))):
                score = fits[0][0] + fits[1][0]
                if not best or score < best[0]:
                    best = score, {id(item[0]): fit[1:] for item, fit in zip((a, b), fits)}
        if best:
            return best[1]


def _separate_edge(old, image, gray, page, others, gap):
    """옅은 테만 맞닿은 바깥글은 모양을 그대로 두고 가장 가까운 빈자리로 옮긴다."""
    import cv2
    from src.alpha_contact import alpha_mask, touches

    reach = min(24, round(.45 * old.plan.font_size))
    x, y = old.paste_x, old.paste_y
    l, t = max(0, x-reach-gap), max(0, y-reach-gap)
    r, b = min(image.width, x+old.layer.width+reach+gap), min(image.height, y+old.layer.height+reach+gap)
    if l >= r or t >= b:
        return
    blocked = _plate_positions(gray, (l, t, r, b), others, page, None, 0)
    blocked = cv2.dilate(blocked, np.ones((2*gap+1, 2*gap+1), np.uint8))
    ys, xs = np.nonzero(alpha_mask(old))
    ctx = typeset_qa.QAContext(image.size, occupied=others, full_ink=True)
    before = _role_dark(old, gray)
    steps = range(-reach, reach+1)
    for _, dx, dy in sorted((i*i+j*j, i, j) for i in steps for j in steps if 0 < i*i+j*j <= reach**2):
        xx, yy = xs+x+dx-l, ys+y+dy-t
        if (xx.min() < 0 or yy.min() < 0 or xx.max() >= r-l or yy.max() >= b-t or blocked[yy, xx].any()):
            continue
        placed = old.shifted(dx, dy)
        if (typeset_qa.evaluate(placed, ctx).ok and not touches(placed, others)
                and all(a <= b for a, b in zip(_role_dark(placed, gray), before))):
            return placed, ctx


def _resolve_contacts(ground, image, report, drawn, jobs, framed, *, ground_gray=None):
    """최종 알파가 겹친 쌍과 이웃에 붙은 좁은 말풍선의 여백 이탈을 다시 검사한다."""
    import cv2
    from src.alpha_contact import touches
    from src.freeform_rows import replay

    page = report.page
    rows = {(row.kind, row.index): row for row in report.elements}
    bubbles = {j.index: j for j in jobs}
    gray = None

    def entry(i):
        kind, index, old = drawn[i]
        e = _element_at(page, kind, index)
        row = rows.get((kind, index))
        job = bubbles.get(index) if kind == "bubble" else None
        p = old.plan
        if (not row or not old.ink_bbox or e.text_box is None or e.user_edited or e.look_chosen or e.line_box or e.bounded_piece
                or e.size_choice or e.offset_choice or e.keeps_breaks or page.line_keys.get(id(e)) in report.pieces
                or p.opening or p.line_join or p.lead_offset != (0, 0) or p.style.item_colors
                or p.style.outer_color or p.style.hollow_body or max(p.style.color[:3]) >= 100
                or (job is None and index in framed) or (job and not job.safe_rect)
                or any(step in row.strategy for step in ("center_marks", "center_native_ellipsis", "wider_rows"))):
            return
        return old, e, row, job

    def groups():
        for i, (_, _, old) in enumerate(drawn):
            if old.ink_bbox is None:
                continue
            for j in range(i+1, len(drawn)):
                if touches(drawn[i][2], (drawn[j][2],)):
                    yield i, j
        for i in range(len(drawn)):
            item = entry(i)
            if not item or not item[3] or not item[2].final.outside_px:
                continue
            old, _, _, job = item
            x, y, r, b = job.safe_rect
            if (job.interior is None or old.plan.vertical or r-x > 2.5 * old.plan.font_size
                    or b-y < 3*(r-x) or old.ink_bbox[2]-old.ink_bbox[0] <= r-x):
                continue
            # 가로로 이웃한 두 안전 영역 사이가 한 글자보다 좁은 경우로 제한한다.
            if any(other.index != job.index and other.safe_rect and other.safe_rect[0] < r+old.plan.font_size
                   and other.safe_rect[2] > x-old.plan.font_size and other.safe_rect[1] < b and other.safe_rect[3] > y
                   for other in jobs):
                yield (i,)

    changed = False
    for group in groups():
        items = [entry(i) for i in group]
        if not all(items):
            continue
        if gray is None:
            if not np.array_equal(np.asarray(replay(ground, drawn)), np.asarray(image)):
                return image
            gray = ground_gray() if ground_gray is not None else cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
        others = tuple(o for i, (_, _, o) in enumerate(drawn) if i not in group)
        if len(group) == 1:
            old, e, row, job = items[0]
            side = (0, 0, *image.size)
            fit = (_contact_fit(old, e, row, job, image, gray, page, others, side, True)
                   if _measured_contact_angle(old.plan, e) else None)
            if not fit:
                fit = _contact_fit(old, e, row, job, image, gray, page, others, side)
            picks = {id(old): fit[1:]} if fit else None
        else:
            picks = _share_room(items, image, gray, page, others)
            if not picks and all(item[2].final.ok for item in items):
                gap = max(2, round(.15 * min(item[0].plan.font_size for item in items)))
                for old, _, _, job in sorted(items, key=lambda p: p[0].layer.width * p[0].layer.height):
                    if job:
                        continue
                    fixed = tuple(o for _, _, o in drawn if o is not old)
                    fit = _separate_edge(old, image, gray, page, fixed, gap)
                    if fit:
                        picks = {id(old): fit}
                        break
        if not picks:
            continue
        for i, (old, _, row, _) in zip(group, items):
            if id(old) not in picks:
                continue
            placed, ctx = picks[id(old)]
            drawn[i] = row.kind, row.index, placed
            row.plan_after, row.final = placed.plan, typeset_qa.evaluate(placed, ctx)
            row.strategy = "separate_ink" if row.strategy == "none" else row.strategy + "+separate_ink"
        changed = True
    return replay(ground, drawn) if changed else image


def _final_ground_gray(ground):
    # 이 쪽의 지운 바탕에서 OpenCV가 변환한 회색조 배열만 그대로 공유한다.
    if (type(ground) is not np.ndarray or ground.dtype != np.uint8
            or ground.ndim != 3 or ground.shape[2] != 3 or not ground.flags.c_contiguous
            or not ground.size):
        return None
    base = None

    def read(*, private=False):
        nonlocal base
        if base is None:
            import cv2

            gray = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
            if not private:
                base = gray
            return gray
        return base.copy() if private else base

    return read


def _layout_locks(report, drawn):
    """이미 처리한 배치는 뒤 보정에서 빼되, 그 글의 점유 화소는 계속 센다."""
    page = report.page
    piece_owners = report.pieces
    b = set()
    f = set()
    for kind, index, _ in drawn:
        e = _element_at(page, kind, index)
        if page.line_keys.get(id(e)) in piece_owners:
            (b if kind == "bubble" else f).add(index)
    b.update(e.index for e in report.elements if e.kind == "bubble"
             and e.strategy in {"opening_lead", "opening_emphasis", "speech_lead"})
    return b, f


def _draw_page(inpainted_image, page_data: PageData, skip_steps=(), trace=None, around=(), separate=True, *, final_ground=False):
    """쪽의 글을 모두 그리고 (그림, PageTypesetReport, 그린 순서대로 [(kind, 번호, 렌더 결과)])를 돌려준다. around는 글자 모양을
    정한 글이 비켜 갈 이웃 글의 렌더 결과.

    skip_steps(끌 단계 이름들 — speech_weights.SPEECH_STYLE_STEPS)와 trace(단계마다 바뀐 말풍선을 받는 함수)는 규칙 하나를 끈 결과를
    견주거나 어느 단계가 글씨체를 바꿨는지 볼 때만 준다 (unify_speech_styles). 주지 않으면 모든 단계가 돈다.

    받은 page_data는 고치지 않는다 — 글씨체 맞추기와 안팎 재분류는 작업 사본에서 하고, 그 사본을 보고서의 page로 돌려준다
    (보고서 항목의 번호는 그 사본의 목록을 가리킨다)."""
    img_pil = Image.fromarray(inpainted_image)
    img_size = (img_pil.width, img_pil.height)
    page_data = page_data.working_copy()
    page_data.omit_held_erase_owners()
    restore_small_captions(page_data)
    report = typeset_qa.PageTypesetReport(page=page_data)

    for element in page_data.text_elements():
        if element.style_choice:  # 번역 고치기에서 정한 글씨체 — 쪽 안 글씨체 맞추기는 이 대사를 건너뛴다
            element.auto_style = element.font_style
            element.font_style = ((element.speech_style or "standard") if element.weight_choice == AUTO_WEIGHT
                                  else element.style_choice)
        if element.weight_choice in _WEIGHT_CHOICE_GAIN and element.font_style not in OWN_WEIGHT_STYLES:
            element.stroke_gain = _WEIGHT_CHOICE_GAIN[element.weight_choice]  # 번역 고치기에서 정한 굵기
    split_item_lines(page_data)
    split_listed_texts(page_data)
    reclassify_outside_lettering(img_pil, page_data)
    screen_groups = screen_line_groups(page_data)
    unify_screen_styles(page_data, screen_groups)
    match_listed_rows(page_data, screen_groups)
    screen_rows = {i for group in screen_groups for kind, i in group if kind == "freeform"}
    for i, text in enumerate(page_data.freeform_texts):
        if i not in screen_rows and text.font_style_reason == "pop_size_reference" and not text.user_edited:
            text.font_style = "pop"
    keep_shouts_gothic(img_pil, page_data, skip=screen_rows)
    unify_freeform_voices(img_pil, page_data, skip=screen_rows)
    raise_by_stem(img_pil, page_data, skip=screen_rows)
    unify_page_captions(page_data, skip=screen_rows)
    unify_freeform_faces(img_pil, page_data, skip=screen_rows)
    lettering = unify_panel_lettering(img_pil, page_data)
    page_gray = np.asarray(img_pil.convert("L"))
    mark_source_rims(page_data, page_gray)
    settle_bare_rims(img_pil, page_data)
    mark_rim_carriers(img_pil, page_data)
    screen_bubbles = {i for group in screen_groups for kind, i in group if kind == "bubble"}
    dialogue_px = page_dialogue_px(page_data)
    # 붙은 말풍선 무리는 한 번만 잰다 — 말풍선 목록과 쪽 그림은 글을 합성하기 전까지 그대로다
    joined = joined_bubble_groups(page_data.speech_bubbles, page_gray)
    bubble_jobs = plan_speech_bubbles(page_data, page_gray, skip_steps, trace, joined)
    unify_joined_directions(page_data, bubble_jobs, page_gray, joined)
    grow_dialogue(bubble_jobs, dialogue_px)
    grow_emphasis(bubble_jobs, dialogue_px, skip=screen_bubbles)
    grow_emphasis_at_seams(page_data, page_gray, bubble_jobs, dialogue_px, skip=screen_bubbles)
    apply_dialogue_consistency(bubble_jobs, img_size, report)
    attached_groups = unify_attached_sizes(page_data, bubble_jobs, img_size, joined)
    # 말풍선을 합성하기 전까지만 같은 회색조 그림을 쓴다. 합성 뒤의 _draw_freeform_texts는 다시 변환한다.
    # 한 줄에서 갈라 낸 조각은 줄 단위로 크기와 자리를 정한다 — 묶음 크기 맞추기에는 그 크기로 견주고, 묶음이 더 줄였으면
    # 그 크기로 다시 놓는다
    match_piece_colors(page_data)
    row_groups = split_staggered_texts(img_pil, page_data, skip=screen_rows)
    line_flow = line_piece_flow(img_pil, page_data, {})
    screen_sizes = screen_group_sizes(img_pil, page_data, screen_groups, bubble_jobs, page_gray=page_gray,
                                      line_flow=line_flow)
    panel_sizes, grown = panel_freeform_sizes(img_pil, page_data, dialogue_px, lettering, page_gray=page_gray,
                                              line_flow=line_flow)
    for index, size in panel_sizes.items():
        screen_sizes[index] = min(size, screen_sizes.get(index, size))
    level_row_sizes(row_groups, line_flow, screen_sizes)
    line_flow = line_piece_flow(img_pil, page_data, screen_sizes)
    screen_sizes.update({index: flow[2] for index, flow in line_flow.items()})
    tilt_bubble_plans(bubble_jobs)

    finalized: List[typeset_qa.RenderedText] = []
    turned = set()
    for at, job in enumerate(bubble_jobs):
        others = finalized + list(around) if job.element.look_chosen else finalized
        bubble_jobs[at], rendered = finalize_bubble(job, img_size, others, report)
        if bubble_jobs[at] is not job:
            turned.add(job.index)
        finalized.append(rendered)
    if turned:
        regrow_after_upright(bubble_jobs, finalized, attached_groups, turned, img_size, report)
    match_attached_finals(bubble_jobs, finalized, attached_groups, img_size, report)
    cap_bubbles(bubble_jobs, finalized, attached_groups, img_size, report)
    bubble_text_rects = []
    for at, rendered in enumerate(finalized):
        rendered = typeset_qa.moved(rendered, bubble_jobs[at].element.offset_choice)  # 번역 고치기에서 옮긴 자리
        rendered = finalized[at] = typeset_qa.legible(img_pil, rendered)
        typeset_qa.composite(img_pil, rendered)
        bubble_text_rects.append(rendered.bbox)

    geometries = {}
    framed = _draw_freeform_texts(
        img_pil, inpainted_image, page_data, bubble_text_rects, finalized, report, clean_gray=page_gray,
        screen_sizes=screen_sizes, screen_rows=screen_rows, line_flow=line_flow, row_groups=row_groups, around=around,
        geometries=geometries, grown=grown,
    )

    places = [("bubble", job.index) for job in bubble_jobs]
    places += [("freeform", index) for index, text in enumerate(page_data.freeform_texts) if text.translated_text]
    for place in places:
        element = _element_at(page_data, *place)
        report.auto_styles.setdefault(page_data.line_keys[id(element)], element.font_style)
    drawn = [(*place, rendered) for place, rendered in zip(places, finalized, strict=True)]
    if not around and not any(t.look_chosen for t in page_data.text_elements()):
        if separate:
            img_pil, drawn = place_separate_rows(
                inpainted_image, img_pil, report, drawn, screen_rows, expanded=final_ground)
        img_pil, drawn = match_bodies(inpainted_image, img_pil, report, drawn, bubble_jobs,
                                      attached_groups, screen_bubbles, screen_rows | framed)
        if separate and final_ground:
            shaped = screen_bubbles | {i for group in (*joined, *attached_groups) for i in group}
            img_pil, drawn = place_bubble_rows(inpainted_image, img_pil, report, drawn, bubble_jobs, shaped)
            locked_b, locked_f = _layout_locks(report, drawn)
            speech_claimed = set()
            img_pil, drawn = emphasize_openings(
                inpainted_image, img_pil, report, drawn, bubble_jobs, shaped | locked_b, speech_claimed)
            locked_b, locked_f = _layout_locks(report, drawn)
            img_pil, drawn = place_speech_leads(
                inpainted_image, img_pil, report, drawn, bubble_jobs,
                (*joined, *attached_groups), screen_bubbles | locked_b, speech_claimed)
            locked_b, locked_f = _layout_locks(report, drawn)
            locked_b |= speech_claimed
            img_pil, drawn = refine(inpainted_image, img_pil, report, drawn, bubble_jobs, joined,
                                    attached_groups, screen_bubbles | locked_b, screen_rows | framed | locked_f)
            locked_b.update(e.index for e in report.elements if e.kind == "bubble"
                            and e.strategy in {"inside_wall", "center_inside", "whole_words", "recover_stems"})
            img_pil, drawn = ease_contacts(
                inpainted_image, page_gray, img_pil, report, drawn, bubble_jobs,
                joined + attached_groups, screen_bubbles | locked_b)
            img_pil, drawn = balance_source_center(
                inpainted_image, page_gray, img_pil, report, drawn, bubble_jobs,
                joined + attached_groups, screen_bubbles | locked_b)
            img_pil, drawn = restore_shouts(
                inpainted_image, page_gray, img_pil, report, drawn, bubble_jobs,
                attached_groups, screen_bubbles | locked_b)
        img_pil, drawn = settle_outside_pop(
            inpainted_image, img_pil, report, drawn, screen_groups, geometries)
    if final_ground and not around and separate and not any(t.look_chosen for t in page_data.text_elements()):
        img_pil, drawn = restore_source_strokes(inpainted_image, img_pil, report, drawn, bubble_jobs,
                                                 screen_bubbles | locked_b)
        img_pil, drawn = strengthen_folded(
            inpainted_image, img_pil, report, drawn, bubble_jobs, shaped | locked_b)
        img_pil, drawn = strengthen_tone_columns(
            inpainted_image, report.page.image_rgb, img_pil, report, drawn, screen_rows | framed | locked_f)
        img_pil, drawn = avoid_ink(inpainted_image, page_gray, img_pil, report, drawn, bubble_jobs,
                                    shaped | locked_b, screen_rows | framed | locked_f)
        img_pil = _settle_plates(inpainted_image, page_gray, img_pil, report, drawn, geometries)
        img_pil = balance_final_ink(inpainted_image, img_pil, report, drawn,
                                    {job.index: job.whole_words for job in bubble_jobs if job.whole_words})
        ground_gray = _final_ground_gray(inpainted_image)
        img_pil = _recover_roles(inpainted_image, img_pil, report, drawn, ground_gray=ground_gray)
        img_pil = _resolve_contacts(inpainted_image, img_pil, report, drawn, bubble_jobs, framed | screen_rows,
                                    ground_gray=ground_gray)
        img_pil, drawn = settle_asides(inpainted_image, page_gray, img_pil, report, drawn, bubble_jobs,
                                       shaped | locked_b, screen_rows | framed | locked_f)
        img_pil, drawn = pull_in_spilled(inpainted_image, page_gray, img_pil, report, drawn,
                                         screen_rows | framed | locked_f)
        img_pil = _contain_final_layers(inpainted_image, img_pil, report, drawn, bubble_jobs, geometries,
                                        ground_gray=ground_gray)
    return img_pil, report, drawn


def draw_text_on_image(inpainted_image, page_data: PageData):
    """번역 글자를 그리고 보고서를 제외한 이미지 배열만 돌려준다."""
    image, _report = render_page_text(inpainted_image, page_data)
    return image

def _boundary_choices(layer, ctx, blocked, edge, reach, limit):
    """실제 잉크와 거리 지도를 겹쳐 이탈이 적은 가까운 자리부터 확인한다."""
    import cv2

    if layer.ink_bbox is None:
        return
    x, y, r, b = edge
    l, t, u, v = layer.layer.getchannel("A").getbbox()
    if u - l > r - x or v - t > b - y:
        return
    a = np.asarray(layer.layer.getchannel("A"))[t:v, l:u]
    occupied = cv2.matchTemplate(blocked, (a > 0).astype(np.uint8), cv2.TM_CCORR)
    forbidden = np.zeros_like(blocked)
    if ctx.safe_rect:
        left, top, right, bottom = ctx.safe_rect
        forbidden.fill(1)
        if left < r and top < b and right > x and bottom > y:
            forbidden[max(0, top-y):bottom-y, max(0, left-x):right-x] = 0
    if ctx.interior:
        dist, ox, oy = ctx.interior
        inside = np.zeros_like(blocked)
        left, top = max(x, ox), max(y, oy)
        right, bottom = min(r, ox+dist.shape[1]), min(b, oy+dist.shape[0])
        if left >= right or top >= bottom:
            return
        gap = max(1., ctx.interior_margin_ratio * layer.plan.font_size)
        inside[top-y:bottom-y, left-x:right-x] = dist[top-oy:bottom-oy, left-ox:right-ox] >= gap
        forbidden |= 1 - inside
    core = (a >= typeset_qa.INK_ALPHA_THRESHOLD).astype(np.uint8)
    costs = np.rint(cv2.matchTemplate(forbidden, core, cv2.TM_CCORR))
    ys, xs = np.nonzero((occupied < .5) & (costs <= limit))
    dx, dy = xs + x - l - layer.paste_x, ys + y - t - layer.paste_y
    travel = dx*dx + dy*dy
    valid = np.flatnonzero(travel <= reach*reach)
    order = np.lexsort((travel[valid], costs[ys[valid], xs[valid]]))
    for i in valid[order[:32]]:
        yield layer.shifted(dx[i], dy[i])


def _boundary_variants(old, element, row, rect):
    """먼저 옮기고, 이탈이 계속될 때만 작은 폭으로 크기와 행 구성을 조절한다."""
    import math
    from src.text_wrapping import count_name_breaks, count_unnatural_breaks
    from src.text_layout import horizontal_wrap_alternatives

    yield old
    plan = old.plan
    if not rect or not row.final.outside_px or old.plan.style.outer_color is not None or not rewrap_allowed(element):
        return
    size = plan.font_size
    floor = max(config.MIN_FONT_SIZE, math.ceil(.65 * (element.judged_size or size)),
                math.ceil(.8 * size))
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    source = element.translated_text or ""
    for px in range(size, min(floor, size)-1, -1):
        if px != size and row.final.outside_px < size / 3:
            break
        if px != size:
            row.renders += 1
            yield typeset_qa.render_plan(replace(plan, font_size=px))
        if (plan.vertical and plan.vertical_columns == 1 and not plan.angle and plan.text == source
                and len(source) >= 4 and len(source) % 2 == 0 and all("가" <= ch <= "힣" for ch in source)
                and len(source) * px >= 1.6 * height and width >= 2.2 * px):
            # 세로 한 단이 칸 높이를 크게 넘으면 이름과 활용 어미를 보호하며 두 단을 시험한다.
            mid = len(source) // 2
            split = source[:mid] + "\n" + source[mid:]
            if not count_name_breaks(source, split) and not count_unnatural_breaks(source, split):
                row.renders += 1
                yield typeset_qa.render_plan(replace(plan, font_size=px, vertical_columns=2,
                                                      vertical_column_height=mid * px + .5))
        if row.final.outside_px >= size:
            # 좁은 칸의 굵은 테두리는 두께를 일부 덜고, 장평은 원래의 오분의 사까지 허용한다.
            for factor in (1., .9, .8):
                stroke = plan.style.stroke_width
                if stroke >= 2:
                    stroke = max(1.25, min(stroke, .12 * px))
                style = replace(plan.style, horizontal_scale=plan.style.horizontal_scale * factor,
                                stroke_width=stroke)
                if style != plan.style:
                    row.renders += 1
                    yield typeset_qa.render_plan(replace(plan, font_size=px, style=style))
        if plan.vertical or not source or row.final.outside_px < size or "\n" in source:
            continue
        for text in horizontal_wrap_alternatives(element, width, height, plan.font_path, plan.style, px,
                                                 typeset_qa.MAX_SOFT_ALTERNATIVES, in_bubble=row.kind == "bubble"):
            alt = replace(plan, text=text, font_size=px)
            if text != plan.text and typeset_qa.is_safe_alternative(plan, alt, source):
                row.renders += 1
                yield typeset_qa.render_plan(alt)


def _contain_final_layers(ground, image, report, drawn, jobs, geometries, *, ground_gray=None):
    """화면 끝의 옅은 알파까지 살리고 기존 안전 영역과 이웃을 다시 검사한다."""
    import cv2
    from src.alpha_contact import touches
    from src.bubble_jobs import OUTLINE_MARGIN_RATIO
    from src.freeform_rows import replay
    from src.job_finalize import with_text_margin

    page = report.page
    rows = {(row.kind, row.index): row for row in report.elements}
    bubbles = {job.index: job for job in jobs}
    gray = None
    changed = False
    w, h = image.size
    for at, (kind, index, old) in enumerate(drawn):
        row = rows.get((kind, index))
        if row is None or old.ink_bbox is None or row.final.collision_px:
            continue
        x, y = old.paste_x, old.paste_y
        if not row.final.outside_px and x >= 0 and y >= 0 and x+old.layer.width <= w and y+old.layer.height <= h:
            continue
        l, t, r, b = old.layer.getchannel("A").getbbox()
        clipped = x+l < 0 or y+t < 0 or x+r > w or y+b > h
        if not clipped and not row.final.outside_px:
            continue
        e, p = _element_at(page, kind, index), old.plan
        if (e.user_edited or e.look_chosen or e.bounded_piece or e.line_box or e.size_choice
                or e.offset_choice or e.angle_choice is not None or e.keeps_breaks
                or page.line_keys.get(id(e)) in report.pieces or p.opening or p.line_join
                or p.lead_offset != (0, 0) or p.style.item_colors or p.style.hollow_body
                or any(key in row.strategy for key in ("center_marks", "center_native_ellipsis", "wider_rows"))):
            continue
        job = bubbles.get(index) if kind == "bubble" else None
        frame = geometries[index].frame if kind == "freeform" and index in geometries else None
        rect = job.safe_rect if job else frame.rect if frame else None
        if job and job.element.room is None:
            rect = with_text_margin(rect, max(p.font_size, job.plan.font_size), job.margin_ratio)
        if not rect and row.final.outside_px:
            continue
        if gray is None:
            gray = (ground_gray(private=bool(page.panel_boxes)) if ground_gray is not None
                    else cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY))
            for box in page.panel_boxes:
                left, top, right, bottom = map(int, box)
                gray[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 255
        peers = tuple(o for i, (_, _, o) in enumerate(drawn) if i != at)
        ctx = typeset_qa.QAContext(image.size, rect, occupied=peers,
                                    interior=job.interior if job else frame.interior if frame else None,
                                    interior_margin_ratio=OUTLINE_MARGIN_RATIO if job else 0., full_ink=True)
        before = _role_dark(old, gray)
        reach = max(4, round(p.font_size * (.3 if clipped else .65)))
        pad = reach + p.font_size
        if p.vertical and rect and b-t > 1.6 * (rect[3]-rect[1]):
            reach = max(reach, round((b-t) * .5))
            pad = reach + p.font_size
        edge = max(0, x+l-pad), max(0, y+t-pad), min(w, x+r+pad), min(h, y+b+pad)
        if edge[0] >= edge[2] or edge[1] >= edge[3]:
            continue
        blocked = _plate_positions(gray, edge, peers, page, None, 0)
        blocked = cv2.dilate(blocked, np.ones((3, 3), np.uint8))
        best = None
        limit = 0 if clipped else row.final.outside_px - 1
        for variant in _boundary_variants(old, e, row, rect):
            for trial in _boundary_choices(variant, ctx, blocked, edge, reach, limit):
                if touches(trial, peers) or any(a > b for a, b in zip(_role_dark(trial, gray), before)):
                    continue
                actual = typeset_qa.evaluate(trial, ctx)
                final = typeset_qa.evaluate(trial, replace(ctx, full_ink=not job))
                loss = max(actual.outside_px, final.outside_px)
                if loss > limit or final.collision_px or final.clipped_px:
                    continue
                if variant.plan.vertical_columns != p.vertical_columns and loss > row.final.outside_px * .25:
                    continue
                if trial.layer is not old.layer and loss > row.final.outside_px * .75:
                    continue
                best = trial, final
                limit = loss - 1
                break
            if limit < 0:
                break
        if best:
            if not changed and not np.array_equal(np.asarray(replay(ground, drawn)), np.asarray(image)):
                return image
            placed, row.final = best
            drawn[at] = kind, index, placed
            row.plan_after = placed.plan
            row.strategy += "+contain_ink"
            changed = True
    return replay(ground, drawn) if changed else image
