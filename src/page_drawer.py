"""페이지 식자 오케스트레이션.

순서: 말풍선 계획 -> 페이지 대사 크기 통일(page_consistency) -> 말풍선 검수·보정
(typeset_qa) -> 합성 -> 프리텍스트 계획(그려진 말풍선 글자를 본다) -> 검수·보정 -> 합성.
render_page_text는 이미지 배열과 PageTypesetReport를 함께 돌려주고,
검수·보정 결과를 보고서와 로그로 노출한다.

이 파일에는 쪽 순서(render_page_text)와 말풍선 밖 글을 하나씩 계획해 그리는 일만 있다. 말풍선 대사의 글씨 모양·굵기
맞추기는 speech_weights, 말풍선 밖 글의 무리 보정은 freeform_groups, 둘이 함께 쓰는 묶기 잣대(크기가 비슷한가·맞닿았는가·
한 말풍선인가·같은 칸인가)는 speech_groups, 일감 만들기는 bubble_jobs·freeform_jobs, 검수 확정은 job_finalize, 쪽 안 크기·
방향 맞추기는 page_sizes에 있다.
"""
from typing import List

import numpy as np
from PIL import Image, ImageDraw

from src import typeset_qa
from src.reading_order import panel_frame
from src.data_models import PageData, TextElement
from src.text_layout import (
    place_freeform_plan, plan_freeform_text, is_column_box, resolve_freeform_geometry, rewrap_horizontal_at_size,
)
from src.speech_groups import joined_bubble_groups, same_size_source, source_px
from src.freeform_groups import (
    freeform_panels, reclassify_outside_lettering, unify_freeform_faces, unify_freeform_voices,
    unify_panel_lettering,
)
from src.bubble_jobs import TextJob, rewrap_allowed, page_dialogue_px, plan_speech_bubbles
from src.freeform_jobs import (
    follow_rim, freeform_neighbors, freeform_setup, mark_rim_carriers, multi_column_caption,
)
from src.drawn_cap import cap_bubbles, cap_freeform
from src.job_finalize import finalize_bubble, finalize_job
from src.page_sizes import (
    apply_dialogue_consistency, grow_dialogue, grow_emphasis, grow_emphasis_at_seams, match_attached_finals,
    panel_freeform_sizes, regrow_after_upright, screen_group_sizes, screen_line_groups, tilt_bubble_plans,
    unify_attached_sizes, unify_joined_directions, unify_screen_styles,
)


# 같은 칸에서 가까이 놓인 세로로 길쭉한 말풍선 밖 글들은 방향을 맞춘다 — 한 문장의 조각이 가로와 세로로 갈리면 다른 글처럼
# 읽힌다. 따로 계획했을 때 세로로 쓰이는 글이 곁(상자 사이가 큰 쪽 글자 크기의 _COLUMN_NEAR_EM배 안)에 있으면, 세로가 가로
# 크기의 _COLUMN_NEIGHBOR_RATIO배 이상일 때 따라 세로로 쓴다 (plan_freeform_text의 follow). 그 글과 글씨체·원문 글자 크기까지
# 같으면(same_size_source — 나란히 선 한 묶음의 단) _COLUMN_SIBLING_RATIO배 이상일 때 따른다
_COLUMN_NEAR_EM = 2.0
_COLUMN_SIBLING_RATIO = 0.6
_COLUMN_NEIGHBOR_RATIO = 0.9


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


def _draw_freeform_texts(img_pil, page_data, bubble_text_rects, finalized, report, screen_sizes=None, screen_rows=()):
    """번역된 말풍선 밖 글자를 계획·검수하고 페이지에 합성한다.

    겹침 회피 대상에 '이미 그린 프리텍스트'도 누적한다 — 효과음이 군집한
    컷(효과음 연타 등)에서 프리텍스트끼리 포개지는 것 방지. screen_rows는 화면 글줄 묶음에 든 말풍선 밖 글자 번호.
    그린 글은 finalized(이미 그린 글 목록)에, 검수 결과는 report에 덧붙인다.
    """
    if not any(text.translated_text for text in page_data.freeform_texts):
        return
    img_size = (img_pil.width, img_pil.height)
    occupied_rects = list(bubble_text_rects)
    # 컷 경계 스캔용 그레이스케일 (가로 확장이 옆 칸/이미지 끝을 넘지 않게)
    page_gray = np.asarray(img_pil.convert("L"))
    dialogue_px = page_dialogue_px(page_data)
    follow = _column_follow(img_pil, page_data, bubble_text_rects, screen_rows, dialogue_px, page_gray)
    for index, element in enumerate(page_data.freeform_texts):
        if not element.translated_text:
            continue

        element, font_path, style = freeform_setup(img_pil, element, dialogue_px)
        plan, geometry = plan_freeform_text(element, occupied_rects, img_size, font_path, style, page_gray=page_gray,
                                            screen_row=index in screen_rows, follow=follow.get(index),
                                            **freeform_neighbors(page_data, index))
        plan = follow_rim(plan, element)
        fixed = bool(element.size_choice)
        rescued = None if fixed else multi_column_caption(element, plan, font_path, style, dialogue_px)
        if rescued is not None:
            columns, size, text = rescued
            plan = follow_rim(place_freeform_plan(element, geometry, text, size, True, plan.vertical_column_height,
                                                   font_path, style, occupied_rects, img_size, columns=columns), element)
        if fixed:  # 번역 고치기에서 정한 크기 — 가로는 그 크기로 다시 줄바꿈, 세로는 단 모양 그대로 크기만
            size = int(element.size_choice)
            if plan.vertical:
                plan = place_freeform_plan(element, geometry, plan.text, size, True, plan.vertical_column_height,
                                           font_path, style, occupied_rects, img_size, columns=plan.vertical_columns)
            else:
                wrapped = plan.text if not rewrap_allowed(element) else rewrap_horizontal_at_size(
                    element, geometry.target_width, geometry.target_height, font_path, style, size, in_bubble=False)[0]
                plan = place_freeform_plan(element, geometry, wrapped, size, False, None, font_path, style,
                                           occupied_rects, img_size)
            plan = follow_rim(plan, element)
        forced = None if fixed else (screen_sizes or {}).get(index)
        if forced is not None and forced < plan.font_size and not plan.vertical:
            # 한 줄이던 글줄은 작아져도 한 줄 그대로 둔다
            wrapped = plan.text if "\n" not in plan.text else rewrap_horizontal_at_size(
                element, geometry.target_width, geometry.target_height, font_path, style, forced, in_bubble=False)[0]
            plan = follow_rim(place_freeform_plan(element, geometry, wrapped, forced, False, None, font_path, style,
                                                   occupied_rects, img_size), element)
        elif forced is not None and forced < plan.font_size:
            plan = follow_rim(place_freeform_plan(element, geometry, plan.text, forced, True, plan.vertical_column_height,
                                                   font_path, style, occupied_rects, img_size,
                                                   columns=plan.vertical_columns), element)
        job = TextJob(
            kind="freeform", index=index, element=element, font_path=font_path, style=style, plan=plan,
            target_width=geometry.target_width, target_height=geometry.target_height, geometry=geometry,
            occupied_rects=tuple(occupied_rects), img_size=img_size, fixed_size=fixed,
        )
        rendered = cap_freeform(job, finalize_job(job, img_size, finalized, report), img_size, finalized, report)
        rendered = typeset_qa.legible(img_pil, rendered)
        typeset_qa.composite(img_pil, rendered)
        finalized.append(rendered)
        occupied_rects.append(rendered.bbox)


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


@panel_frame()
def render_page_text(inpainted_image, page_data: PageData, skip_steps=(), trace=None):
    """번역 글자를 그리고 (이미지 배열, PageTypesetReport)를 돌려준다.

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
            element.font_style = element.style_choice
    reclassify_outside_lettering(img_pil, page_data)
    screen_groups = screen_line_groups(page_data)
    unify_screen_styles(page_data, screen_groups)
    screen_rows = {i for group in screen_groups for kind, i in group if kind == "freeform"}
    unify_freeform_voices(img_pil, page_data, skip=screen_rows)
    unify_freeform_faces(img_pil, page_data, skip=screen_rows)
    lettering = unify_panel_lettering(img_pil, page_data)
    mark_rim_carriers(img_pil, page_data)
    screen_bubbles = {i for group in screen_groups for kind, i in group if kind == "bubble"}
    dialogue_px = page_dialogue_px(page_data)
    page_gray = np.asarray(img_pil.convert("L"))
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
    screen_sizes = screen_group_sizes(img_pil, page_data, screen_groups, bubble_jobs, page_gray=page_gray)
    for index, size in panel_freeform_sizes(img_pil, page_data, dialogue_px, lettering, page_gray=page_gray).items():
        screen_sizes[index] = min(size, screen_sizes.get(index, size))
    tilt_bubble_plans(bubble_jobs)

    finalized: List[typeset_qa.RenderedText] = []
    turned = set()
    for at, job in enumerate(bubble_jobs):
        bubble_jobs[at], rendered = finalize_bubble(job, img_size, finalized, report)
        if bubble_jobs[at] is not job:
            turned.add(job.index)
        finalized.append(rendered)
    if turned:
        regrow_after_upright(bubble_jobs, finalized, attached_groups, turned, img_size, report)
    match_attached_finals(bubble_jobs, finalized, attached_groups, img_size, report)
    cap_bubbles(bubble_jobs, finalized, attached_groups, img_size, report)
    bubble_text_rects = []
    for at, rendered in enumerate(finalized):
        rendered = finalized[at] = typeset_qa.legible(img_pil, rendered)
        typeset_qa.composite(img_pil, rendered)
        bubble_text_rects.append(rendered.bbox)

    _draw_freeform_texts(img_pil, page_data, bubble_text_rects, finalized=finalized, report=report,
                         screen_sizes=screen_sizes, screen_rows=screen_rows)

    report.log(page_data.source_page)
    return np.array(img_pil), report


def draw_text_on_image(inpainted_image, page_data: PageData):
    """번역 글자를 그리고 보고서를 제외한 이미지 배열만 돌려준다."""
    image, _report = render_page_text(inpainted_image, page_data)
    return image
