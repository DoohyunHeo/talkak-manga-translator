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
from src.final_ink import refine, restore_shouts, strengthen_folded, strengthen_tone_columns
from src.source_rim import mark_source_rims
from src.reading_order import panel_frame
from src.text_renderer import page_vertical_work
from src.data_models import AUTO_WEIGHT, PageData, TextElement
from src.text_layout import (
    place_freeform_plan, plan_freeform_text, is_column_box, resolve_freeform_geometry, rewrap_horizontal_at_size,
)
from src.speech_groups import WEIGHT_STYLES, joined_bubble_groups, same_size_source, source_px
from src.font_strokes import OWN_WEIGHT_STYLES
from src.freeform_groups import (
    freeform_panels, raise_by_stem, reclassify_outside_lettering, unify_freeform_faces, unify_freeform_voices,
    unify_panel_lettering,
)
from src.bubble_jobs import TextJob, rewrap_allowed, page_dialogue_px, plan_speech_bubbles
from src.freeform_jobs import (
    follow_rim, freeform_neighbors, freeform_setup, mark_rim_carriers, multi_column_caption, settle_bare_rims,
)
from src.drawn_cap import cap_bubbles, cap_freeform
from src.body_size import calibrated_freeform, match_bodies
from src.outside_pop import settle_outside_pop
from src.bubble_rows import place_bubble_rows
from src.bubble_position import balance_source_center, ease_contacts
from src.freeform_layers import source_layers
from src.opening_emphasis import emphasize_openings
from src.speech_lead import place_speech_leads
from src.stroke_restore import restore_source_strokes
from src.job_finalize import finalize_bubble, finalize_job
from src.glyph_metrics import freeform_body_angle
from src.item_lines import split_item_lines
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


def _column_follow(img_pil, page_data, bubble_text_rects, screen_rows, dialogue_px, page_gray):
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
                                     **freeform_neighbors(page_data, i))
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


def _draw_freeform_texts(img_pil, background, page_data, bubble_text_rects, finalized, report, clean_gray,
                         screen_sizes=None, screen_rows=(), line_flow=None, row_groups=(), around=(), geometries=None):
    """번역된 말풍선 밖 글자를 계획·검수하고 페이지에 합성한다.

    겹침 회피 대상에 '이미 그린 프리텍스트'도 누적한다 — 효과음이 군집한
    컷(효과음 연타 등)에서 프리텍스트끼리 포개지는 것 방지. screen_rows는 화면 글줄 묶음에 든 말풍선 밖 글자 번호,
    line_flow는 한 줄에서 갈라 낸 조각의 {번호: (시작 x, 폭, 크기, 줄 크기)} (line_piece_flow) — 그 자리와 폭으로 놓는다.
    row_groups(split_staggered_texts)는 한 글에서 나눈 줄들 — 번역 고치기에서 돌리거나 옮긴 글이면 모두 제자리에
    맞춘 뒤 함께 돌리고 옮긴다.
    번역 고치기에서 글자 모양을 정한 글은 around(이웃 글의 렌더 결과)도 비켜 놓는다.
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
    follow = _column_follow(img_pil, page_data, bubble_text_rects, screen_rows, dialogue_px, page_gray)
    group_of, waiting = {i: group for group in row_groups for i in group[0]}, {}
    for index, element in enumerate(page_data.freeform_texts):
        if not element.translated_text:
            continue

        fixtures = list(around) if element.look_chosen else []
        occupied = occupied_rects + [rendered.bbox for rendered in fixtures]
        element, font_path, style = freeform_setup(img_pil, element, dialogue_px)
        style = source_layers(page_data.image_rgb, clean_gray, element, font_path, style)
        if index in (line_flow or {}):
            start, width = line_flow[index][:2]
            element = element.copy_with(text_box=[start, element.text_box[1], start + width, element.text_box[3]])
        plan, geometry = plan_freeform_text(element, occupied, img_size, font_path, style, page_gray=page_gray,
                                            screen_row=index in screen_rows, follow=follow.get(index),
                                            **freeform_neighbors(page_data, index))
        if geometries is not None:
            geometries[index] = geometry
        plan = follow_rim(plan, element)
        fixed = bool(element.size_choice)
        rescued = None if fixed else multi_column_caption(element, plan, font_path, style, dialogue_px)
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
        job = TextJob(
            kind="freeform", index=index, element=element, font_path=font_path, style=style, plan=plan,
            target_width=geometry.target_width, target_height=geometry.target_height, geometry=geometry,
            safe_rect=geometry.frame.rect if geometry.frame else None,
            interior=geometry.frame.interior if geometry.frame else None,
            occupied_rects=tuple(occupied), img_size=img_size, fixed_size=fixed,
        )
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
        img_pil, report, _ = _draw_page(inpainted_image, page_data, skip_steps, trace, final_ground=final_ground)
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
    for box in page_data.panel_boxes:
        x, y, r, b = map(int, box)
        result[y:b, x:r] = inpainted_image[y:b, x:r]
    return result, report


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
    report = typeset_qa.PageTypesetReport(page=page_data)

    for element in page_data.text_elements():
        if element.style_choice:  # 번역 고치기에서 정한 글씨체 — 쪽 안 글씨체 맞추기는 이 대사를 건너뛴다
            element.auto_style = element.font_style
            element.font_style = ((element.speech_style or "standard") if element.weight_choice == AUTO_WEIGHT
                                  else element.style_choice)
        if element.weight_choice in _WEIGHT_CHOICE_GAIN and element.font_style not in OWN_WEIGHT_STYLES:
            element.stroke_gain = _WEIGHT_CHOICE_GAIN[element.weight_choice]  # 번역 고치기에서 정한 굵기
    split_item_lines(page_data)
    reclassify_outside_lettering(img_pil, page_data)
    screen_groups = screen_line_groups(page_data)
    unify_screen_styles(page_data, screen_groups)
    screen_rows = {i for group in screen_groups for kind, i in group if kind == "freeform"}
    for i, text in enumerate(page_data.freeform_texts):
        if i not in screen_rows and text.font_style_reason == "pop_size_reference" and not text.user_edited:
            text.font_style = "pop"
    unify_freeform_voices(img_pil, page_data, skip=screen_rows)
    raise_by_stem(img_pil, page_data, skip=screen_rows)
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
    for index, size in panel_freeform_sizes(img_pil, page_data, dialogue_px, lettering, page_gray=page_gray,
                                            line_flow=line_flow).items():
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
        geometries=geometries,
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
    return img_pil, report, drawn


def draw_text_on_image(inpainted_image, page_data: PageData):
    """번역 글자를 그리고 보고서를 제외한 이미지 배열만 돌려준다."""
    image, _report = render_page_text(inpainted_image, page_data)
    return image
