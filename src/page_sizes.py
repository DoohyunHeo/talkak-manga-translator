"""한 쪽 안에서 글자 크기와 방향을 맞춘다 — 대사 키우기, 강조 키우기, 맞닿은 말풍선, 화면 글줄, 같은 칸의 말풍선 밖 글."""
import math
from dataclasses import replace
from typing import List
import numpy as np
from src import config, page_consistency, typeset_qa
from src.text_layout import (
    plan_freeform_text, is_light_text, reads_no_worse, rewrap_horizontal_at_size, ruins_word, seam_wrap_at_size,
    horizontal_candidate, least_across, piece_line_end, GROW_MIN_GAIN, PIECE_GAP_RATIO,
)
from src.text_renderer import compose_text_layer, measure_text, measure_vertical_text
from src.fit_boundaries import GROWTH, READING, REFLOW, SPLIT_GROWTH, worsens_breaks
from src.text_fitting import SEAM_WORD_GAIN
from src.text_wrapping import count_midword_breaks, count_tail_breaks
from src.speech_groups import (
    WEIGHT_STYLES, attached_boxes, box_area, bubble_panels, joined_bubble_groups, linked_groups, same_size_px,
    same_size_source, size_clusters, source_px, speech_px,
)
from src.freeform_groups import freeform_panels
from src.font_attributes import distinct_tints, is_grayscale
from src.bubble_jobs import (
    OUTLINE_MARGIN_RATIO, TextJob, ref_cap, rewrap_allowed, text_extent, is_emphasis, logger,
    page_dialogue_px,
)
from src.freeform_jobs import freeform_neighbors, freeform_setup, keep_source_rows, source_row_start
from src.job_finalize import finalize_job, loses_to_column
from src.screen_line_geometry import (
    SCREEN_SIZE_RATIO as _SCREEN_SIZE_RATIO,
    filter_screen_groups, screen_pair_geometry,
)

# 방향을 맞추느라 지금 크기의 이 배보다 작아지면 제 방향 그대로 둔다 (가로→세로·세로→가로 모두)
_JOINED_SWITCH_MIN = 0.9


def unify_joined_directions(page_data, jobs, page_gray=None, joined=None):
    """붙은 말풍선 무리 안에서 가로와 세로가 갈렸고 글자 상자가 가장 큰 조각이 가로면, 세로로 잡힌 조각의 계획을 가로로
    바꾼다 (일감을 고친다). joined는 이 쪽에서 이미 잰 붙은 말풍선 무리 — 주지 않으면 여기서 잰다."""
    by_index = {job.index: job for job in jobs}
    for group in (joined_bubble_groups(page_data.speech_bubbles, page_gray) if joined is None else joined):
        members = [by_index[i] for i in group if i in by_index]
        if len(members) < 2 or len({job.plan.vertical for job in members}) < 2:
            continue
        leader = max(members, key=lambda job: box_area(job.element.text_box))
        if leader.plan.vertical:
            continue  # 가로 조각을 세로 조각 따라 세로로 바꾸지 않는다 — 조각마다 혼자서 방향을 골랐다
        for job in members:
            if not job.plan.vertical or job.fixed_size:
                continue
            text, size = horizontal_candidate(job.element, job.target_width, job.target_height,
                                              job.font_path, job.style)
            # 낱말을 망가뜨리는 가로는 쓰지 않는다 — 그 끊김을 피하려고 세로를 고른 조각이다
            if size < _JOINED_SWITCH_MIN * job.plan.font_size or ruins_word(job.element, text):
                continue
            # 자리는 세로 계획이 놓인 기준점 그대로
            job.plan = replace(job.plan, text=text, font_size=size, vertical=False, align="center", anchor="mm")


# 말풍선 보통 대사는 지금 크기보다 최대 12% 큰 크기를 먼저 해 본다 — 안쪽 영역(여백 포함)에 들어가고 어절 끊김·붙일 짝
# 끊김이 늘지 않을 때만 (보통 대사는 말풍선 여백에 비해 작게 들어가기 쉽다). 쪽 안 크기 맞추기는 그 뒤 크기로 한다.
# 굵은 대사도 같은 만큼 키워 본다 — 강조 대사로 뽑히지 않은 굵은 대사가, 같은 글이 보통·중간 굵기일 때보다 작게 나오지 않게.
# 강조 대사로 키울 굵은 대사(is_emphasis)는 건너뛴다: 여기서 먼저 키우면 강조 키우기의 조건(쪽 대사 중앙의 EMPHASIS_MIN배
# 미만)을 넘겨 더 큰 강조 크기를 못 받는다
_DIALOGUE_GROW = 1.12
_GROW_STYLES = ("standard", "semibold", "shouting", "narration", "handwriting", "scared")
# 말풍선 글자가 쪽 대사 중앙 크기(1단계 측정)의 이 배보다 작으면 들어가는 데까지 키운다 — 세로·손글씨 대사는 쪽 안 크기
# 맞추기 대상이 아니라 작게 남는다
_MIN_SIZE_OF_PAGE = 0.7


def grow_dialogue(jobs, dialogue_px):
    """대사를 _DIALOGUE_GROW배까지 키운다. 쪽 대사 크기를 넘겨 키우느라 온전하던 낱말을 새로 갈랐으면 키우기 전
    줄바꿈과 크기를 적어 둔다(TextJob.whole_words) — 마지막 손질이 그 줄바꿈으로 되돌려 볼 수 있게."""
    for job in jobs:
        if job.emphasis or job.fixed_size:
            continue
        if job.element.font_style == "shouting" and is_emphasis(job.element, dialogue_px, job.ref_size):
            continue
        current = int(job.plan.font_size)
        small = dialogue_px and current < _MIN_SIZE_OF_PAGE * dialogue_px
        if job.element.font_style not in _GROW_STYLES and not small:
            continue
        top = int(current * _DIALOGUE_GROW)
        if small:
            top = max(top, int(round(_MIN_SIZE_OF_PAGE * dialogue_px)))
        cap = ref_cap(job.ref_size)
        if cap:
            top = min(top, cap)
        for size in range(top, current, -1):
            candidate = _resized(job, size)
            if candidate is not None:
                source = job.element.translated_text
                if size > (dialogue_px or 0) and (count_tail_breaks(source, candidate.text)
                                                  > count_tail_breaks(source, job.plan.text)):
                    job.whole_words = job.plan.text, current
                job.plan = candidate
                break


EMPHASIS_MIN = 1.25
_EMPHASIS_MAX = 1.5
_EMPHASIS_MAX_FILL = 0.6  # 글자 덩어리가 목표 영역의 이 비율을 넘게 키우지 않는다 — 말풍선이 답답해졌다


def grow_emphasis(jobs, dialogue_px, skip=()):
    for job in jobs:
        if job.index in skip or job.fixed_size or not is_emphasis(job.element, dialogue_px, job.ref_size):
            continue
        current = int(job.plan.font_size)
        top = int(_EMPHASIS_MAX * dialogue_px)
        cap = ref_cap(job.ref_size)
        if cap:
            top = min(top, cap)
        if current < EMPHASIS_MIN * dialogue_px:
            for size in range(top, current, -1):
                candidate = _resized(job, size)
                if candidate is None:
                    continue
                width, height = text_extent(candidate)
                if width * height <= _EMPHASIS_MAX_FILL * job.target_width * job.target_height:
                    job.plan = candidate
                    break
        job.emphasis = True  # 쪽 안 크기 맞추기가 보통 대사 크기로 되돌리지 않게


# 강조 대사 가운데 낱말을 통째로 둔 줄바꿈으로는 더 키우지 못한 것(좁고 긴 말풍선의 한두 낱말)은, 낱말을 형태소 경계에서
# 갈라 줄을 더 쌓고 키운다 — 원문은 세로쓰기로 말풍선을 채우는데 한국어는 한 줄로 작게 남아, 같은 칸의 같은 글씨보다 눈에
# 띄게 작았다. 처음 맞출 때와 같이(text_fitting.SEAM_WORD_GAIN) 지금 크기보다 그 배 이상 커질 때만 가른다. 같은 칸에
# 글씨체가 같고 원문 글자 크기가 비슷한 다른 가로 대사가 있으면 그 크기의 _SEAM_SIBLING_RATIO배까지만 키운다 — 짝은 못 크는데
# 혼자 크면 한 칸 안의 크기가 갈린다 (함께 가를 수 있는 짝은 가른 뒤의 크기로 본다). 가른 계획은 표시해 두어(seam_wrapped)
# 뒤 단계가 크기를 바꿀 때 줄바꿈을 다른 방식으로 다시 고르지 않게 한다
_SEAM_SIBLING_RATIO = 1.15


def _seam_growth(job, low, high):
    """low 이상 high 이하에서 낱말을 형태소 경계에서 가른 가장 큰 계획 — 글 덩어리가 목표 영역의 _EMPHASIS_MAX_FILL을 넘지
    않는 것. 없으면 None."""
    for size in range(int(high), int(low) - 1, -1):
        candidate = _seam_resized(job, size)
        if candidate is None:
            continue
        width, height = text_extent(candidate)
        if width * height <= _EMPHASIS_MAX_FILL * job.target_width * job.target_height:
            return candidate
    return None


def grow_emphasis_at_seams(page_data, page_gray, jobs, dialogue_px, skip=()):
    """강조 키우기(grow_emphasis)가 낱말을 통째로 둔 채로는 목표 크기에 못 미친 가로 대사를, 낱말을 형태소 경계에서 갈라
    키운다. 같은 칸의 같은 글씨 짝보다 _SEAM_SIBLING_RATIO배 넘게 커지지는 않는다."""
    reach, floors = {}, {}
    for job in jobs:
        if (job.index in skip or job.fixed_size or job.plan.vertical
                or not is_emphasis(job.element, dialogue_px, job.ref_size)):
            continue
        current = int(job.plan.font_size)
        if current >= EMPHASIS_MIN * dialogue_px:
            continue
        top = int(_EMPHASIS_MAX * dialogue_px)
        cap = ref_cap(job.ref_size)
        if cap:
            top = min(top, cap)
        floors[job.index] = math.ceil(SEAM_WORD_GAIN * current)
        candidate = _seam_growth(job, floors[job.index], top)
        if candidate is not None:
            reach[job.index] = candidate
    if not reach:
        return
    by_index = {job.index: job for job in jobs}
    where = bubble_panels(page_data, page_gray, list(by_index))
    for index, candidate in reach.items():
        job = by_index[index]
        mates = [other for other in jobs
                 if other.index != index and not other.plan.vertical and where and where[other.index] == where[index]
                 and other.element.font_style == job.element.font_style
                 and same_size_px(other.element, job.element, source=speech_px)]
        if mates:
            limit = int(_SEAM_SIBLING_RATIO * min(int((reach.get(other.index) or other.plan).font_size) for other in mates))
            if candidate.font_size > limit:
                candidate = _seam_growth(job, floors[index], limit)
        if candidate is not None:
            job.plan, job.rendered, job.seam_wrapped = candidate, None, True


# 화면 글줄 묶음 — 채팅 목록·LINE 창처럼 가로 글자 상자들이 세로로 가지런히 쌓였거나 한 줄에 나란하면 한 화면으로 보고
# 글자 크기(가장 작은 것)·글씨체(가장 많은 것)를 맞춘다 — 줄마다 따로 맞추면 크기와 굵기가 들쭉날쭉하다
_SCREEN_MIN_ASPECT = 1.8    # 가로 ÷ 세로 이 값 이상인 상자만 글줄로 본다


# 한 줄에서 갈라 낸 조각의 글자 크기는 원문 줄 높이(TextElement.line_ink — 잉크가 짙은 가로줄들의 높이)의 이 배를 넘지 못한다
_PIECE_INK_SLACK = 1.3


def _piece_size_cap(element):
    """한 줄에서 갈라 낸 조각이 쓸 수 있는 가장 큰 글자 크기 — 조각이 아니면 None."""
    return max(config.MIN_FONT_SIZE, int(_PIECE_INK_SLACK * element.line_ink)) if element.line_ink else None


def _judged_size(element):
    """글줄끼리 견줄 원문 글자 크기 — 조각은 _piece_size_cap을 넘지 않는다."""
    return min(element.font_size, _piece_size_cap(element) or element.font_size)


def screen_line_groups(page_data):
    """[(("bubble"|"freeform", 번호), ...), ...] — 둘 이상 묶인 화면 글줄 무리. 한 줄에서 갈라 낸 조각들(TextElement.line_box)은
    그 줄 상자로 견주고 한 줄로 센다."""
    items = [(("bubble", i), b.text_element) for i, b in enumerate(page_data.speech_bubbles)]
    items += [(("freeform", i), t) for i, t in enumerate(page_data.freeform_texts)]
    lines, boxes = [], {}
    for key, element in items:
        # 보조 머리말이 서로 다른 화면 글줄을 한 묶음으로 잇지 않게 한다.
        if getattr(element, "split_size_aux", False):
            continue
        x1, y1, x2, y2 = (element.line_box or element.text_box)[:4]
        height = min(y2 - y1, element.line_ink or y2 - y1)      # 줄 상자의 위아래 여백은 빼고 본다
        if element.translated_text and element.font_size and (x2 - x1) >= _SCREEN_MIN_ASPECT * height:
            lines.append((key, element))
            boxes[key] = (x1, y1, x2, y2)
    elements = dict(lines)

    def same_screen(key_a, key_b):
        a, b = elements[key_a], elements[key_b]
        if boxes[key_a] == boxes[key_b]:
            return True
        if max(_judged_size(a), _judged_size(b)) > _SCREEN_SIZE_RATIO * min(_judged_size(a), _judged_size(b)):
            return False
        return screen_pair_geometry(boxes[key_a], boxes[key_b])

    groups = linked_groups([key for key, _ in lines], same_screen)
    sizes = {key: _judged_size(element) for key, element in lines}
    # 셋 이상 쌓이고 크기가 고른 것만 — 표지·예고의 제목·부제·안내(크기 1.5배 넘게 차이)를 묶어 줄이지 않게.
    # 둘뿐인 묶음은 둘 다 어두운 바탕의 흰 글자이거나 번호가 분리된 줄이 이어질 때만
    light = {key for key, element in lines if is_light_text(element)}
    heights = {key: boxes[key][3] - boxes[key][1] for key, element in lines}

    return filter_screen_groups(groups, boxes, sizes, heights, light, page_data)


def unify_screen_styles(page_data, groups):
    """묶음마다 가장 많은 글씨체로 맞춘다 (같으면 보통체)."""
    for group in groups:
        elements = [page_data.speech_bubbles[i].text_element if kind == "bubble" else page_data.freeform_texts[i]
                    for kind, i in group]
        elements = [element for element in elements if not element.style_choice]
        if not elements:
            continue
        counts = {}
        for element in elements:
            counts[element.font_style] = counts.get(element.font_style, 0) + 1
        top = max(counts.values())
        style = "standard" if counts.get("standard") == top else max(counts, key=counts.get)
        for element in elements:
            if element.font_style != style:
                element.font_style, element.font_style_reason = style, "screen_group"


def screen_group_sizes(img_pil, page_data, groups, bubble_jobs, *, page_gray=None, line_flow=None):
    """묶음마다 가장 작은 식자 크기로 맞춘다 — 말풍선 계획은 바로 줄이고, 말풍선 밖 글자는 {번호: 크기}로 돌려준다.
    한 줄에서 갈라 낸 조각은 줄 단위로 정한 크기(line_flow — line_piece_flow)로 견준다."""
    if not groups:
        return {}
    by_index = {job.index: job for job in bubble_jobs}
    if page_gray is None:
        page_gray = np.asarray(img_pil.convert("L"))
    dialogue_px = page_dialogue_px(page_data)
    img_size = (img_pil.width, img_pil.height)
    background = np.asarray(img_pil)
    sizes = {}
    for group in groups:
        planned = {}
        for kind, i in group:
            if kind == "bubble":
                if i in by_index and not by_index[i].plan.vertical and not by_index[i].fixed_size:
                    planned[(kind, i)] = int(by_index[i].plan.font_size)
            elif i in (line_flow or {}):
                planned[(kind, i)] = line_flow[i][3]
            elif page_data.freeform_texts[i].translated_text and not page_data.freeform_texts[i].size_choice:
                element, font_path, style = freeform_setup(img_pil, page_data.freeform_texts[i], dialogue_px)
                plan, geometry = plan_freeform_text(
                    element, [], img_size, font_path, style, page_gray=page_gray, screen_row=True,
                    row_start=source_row_start(page_data, background, element), **freeform_neighbors(page_data, i))
                plan = keep_source_rows(element, plan, geometry, font_path, style, [], img_size,
                                        page_data.image_rgb, background) or plan
                if not plan.vertical:
                    planned[(kind, i)] = int(plan.font_size)
        if len(planned) < 2:
            continue
        size = min(planned.values())
        for (kind, i), current in planned.items():
            if current <= size:
                continue
            if kind == "freeform":
                sizes[i] = size
                continue
            job = by_index[i]
            job.plan = _resized(job, size) or replace(job.plan, font_size=size)
    return sizes


# 한 줄에서 갈라 낸 조각들을 한 줄에 흘려 놓을 때 처음 크기의 이 배 밑으로는 줄이지 않는다
_PIECE_FLOW_FLOOR = 0.6


def line_piece_flow(img_pil, page_data, forced):
    """{말풍선 밖 글 번호: (시작 x, 폭, 크기, 줄 크기)} — 한 줄에서 갈라 낸 조각들(TextElement.line_box)을 한 줄 크기로,
    저마다 원문 자리에서 시작하되 앞 조각이 길어 닿으면 뒤 조각을 그만큼 밀어 놓는다. 작은 글씨로 쓴 조각
    (TextElement.piece_scale)의 크기는 줄 크기의 그 배. 처음 줄 크기는 판정 크기와 원문 줄 높이로 본
    상한(_piece_size_cap) 가운데 작은 쪽. 마지막 조각이 줄 끝(piece_line_end)이나 쪽 끝을
    넘으면 넘지 않을 때까지 함께 줄인다 (_PIECE_FLOW_FLOOR까지). 번역하지 않는 조각은 원문 그대로 제자리를 차지한다.
    뒤 조각이 글로 남지 않은 줄(원문 그대로 둔 수)은 남은 조각의 상자 끝을 넘지 않는다.
    forced는 다른 묶음이 정한 {번호: 크기} — 더 작게 정해진 조각이 있으면 그 크기에서 시작한다. 사용자가 크기나 줄바꿈을
    정한 조각이 든 줄과, 줄여도 한 줄에 못 놓는 줄은 넣지 않는다."""
    lines = {}
    for i, text in enumerate(page_data.freeform_texts):
        if text.line_box:
            lines.setdefault(tuple(text.line_box), []).append(i)
    dialogue_px = page_dialogue_px(page_data)
    flow = {}
    for line, members in lines.items():
        texts = page_data.freeform_texts
        written = [i for i in members if (texts[i].translated_text or "").strip()]
        if not written or any(texts[i].size_choice or "\n" in texts[i].translated_text for i in written):
            continue
        setups = {i: freeform_setup(img_pil, texts[i], dialogue_px) for i in written}
        top = min(min(int(min(setups[i][0].font_size, config.MAX_FONT_SIZE)), forced.get(i, config.MAX_FONT_SIZE))
                  for i in written)
        top = min([top] + [cap for cap in (_piece_size_cap(texts[i]) for i in members) if cap])
        end = min(piece_line_end(line), img_pil.width - 1)
        last = max(texts[i].text_box[2] for i in members)
        if line[2] - last > line[3] - line[1]:
            end = min(end, last)
        for size in range(top, max(config.MIN_FONT_SIZE, math.ceil(top * _PIECE_FLOW_FLOOR)) - 1, -1):
            placed, cursor = {}, None
            for i in sorted(members, key=lambda i: texts[i].text_box[0]):
                x1, _, x2, _ = texts[i].text_box[:4]
                gap = PIECE_GAP_RATIO * size
                if i not in setups:
                    if cursor is not None and cursor + gap > x1:
                        break
                    cursor = x2
                    continue
                element, font_path, style = setups[i]
                own = max(config.MIN_FONT_SIZE, round(size * (texts[i].piece_scale or 1.0)))
                width = measure_text(element.translated_text, font_path, own, style)[0]
                start = x1 if cursor is None else max(x1, cursor + gap)
                placed[i] = (start, width, own, size)
                cursor = start + width
            else:
                if cursor <= end:
                    flow.update(placed)
                    break
    return flow


def match_piece_colors(page_data):
    """한 줄에서 갈라 낸 조각끼리 글자의 밝고 어두움(look의 polarity)이나 외곽선이 있고 없음이 갈리면 원문이 가장 긴 조각의
    글자 모양을 따른다. 원고에서 몸통색이나 테두리색이 다르게 재진 조각은 그대로 둔다."""
    lines = {}
    for text in page_data.freeform_texts:
        if text.line_box and (text.look or {}).get("polarity"):
            lines.setdefault(tuple(text.line_box), []).append(text)
    original = getattr(page_data, "image_rgb", None)
    color = bool(lines) and original is not None and not is_grayscale(original)
    for pieces in lines.values():
        lead = max(pieces, key=lambda text: len(text.original_text or ""))
        for text in pieces:
            if (text.look["polarity"], bool(text.look.get("outline"))) != (lead.look["polarity"], bool(lead.look.get("outline"))):
                if color and (text.look.get("row_looks") or lead.look.get("row_looks")
                              or distinct_tints(text.look, lead.look)):
                    continue
                text.look = dict(lead.look)


def settle_piece_height(plan, element):
    """한 줄에서 갈라 낸 조각의 계획을, 그린 글자의 가운데가 원문 글자의 가운데 높이(TextElement.line_mid)에 오게 옮긴다 —
    글꼴의 줄 가운데와 글자가 실제로 찍히는 가운데는 다르다. 옮기는 거리는 글자 크기의 _PIECE_SETTLE_REACH배까지."""
    if element.line_mid is None or plan.vertical or abs(plan.angle) > config.MIN_ROTATION_ANGLE:
        return plan
    layer, _, top, _ = compose_text_layer(plan.text, plan.center_x, plan.center_y, plan.font_path, int(plan.font_size),
                                          plan.style, plan.align, plan.anchor)
    painted = layer.getchannel("A").getbbox()
    if painted is None:
        return plan
    reach = _PIECE_SETTLE_REACH * plan.font_size
    shift = min(reach, max(-reach, element.line_mid - (top + (painted[1] + painted[3]) / 2)))
    x1, y1, x2, y2 = plan.initial_bbox
    return replace(plan, center_y=plan.center_y + shift, initial_bbox=(x1, y1 + shift, x2, y2 + shift))


_PIECE_SETTLE_REACH = 0.3


_ATTACHED_SHRINK_FLOOR = 0.75  # 맞닿은 무리를 한 크기로 맞출 때 그 크기는 가장 큰 말풍선의 이 배 밑으로 내리지 않는다
# 한 크기로 못 맞춘 무리(그 크기로는 못 키우는 작은 조각이 낀 무리)도 조각마다 크기가 따로 놀지 않게, 큰 쪽을 가장 작은 조각 쪽으로
# 제 크기의 이 배까지 줄여 차이를 좁힌다 — 이어지는 말의 한 조각만 크면 다른 사람 말처럼 읽힌다
_SPEECH_SHRINK_FLOOR = 0.7
# 서로 다른 말풍선(한 붙은 무리가 아닌 맞닿은 말풍선)을 한 크기로 맞출 때는 이 배 밑으로 줄이지 않는다 — 좁은 말풍선 하나에
# 끌려 넉넉한 말풍선의 글까지 작아지면 말풍선이 휑하다. 따로 떨어진 말풍선끼리의 작은 크기 차이는 한 사람의 말로 읽힌다
_APART_SHRINK_FLOOR = 0.85


def _fits_plan(job, plan):
    if plan.vertical:
        width, height = measure_vertical_text(plan.text, plan.font_path, int(plan.font_size), plan.style)
    else:
        width, height = measure_text(plan.text, plan.font_path, int(plan.font_size), plan.style)
    return width <= job.target_width and height <= job.target_height


def _resized(job, size):
    """그 크기로 다시 줄바꿈한 계획 (들어가지 않거나 끊김·가운데 한 글자 줄이 늘거나 붙여 읽는 말을 더 가르면 None)."""
    plan = job.plan
    if plan.vertical:
        candidate = replace(plan, font_size=size)
        return candidate if _fits_plan(job, candidate) else None
    # 형태소 경계에서 가른 글 — 줄일 때는 줄바꿈 그대로 두되, 그 크기에서 낱말을 덜 가르는 배치가 들어가면 그것을 쓴다 (가른
    # 까닭이던 크기 이득이 사라졌다). 키울 때는 다시 나눈 줄이 낱말을 형태소 안쪽에서 끊으면 쓰지 않고, 형태소 경계로만 나눈
    # 배치를 본다 (낱말을 더 가르지는 않는다)
    if not rewrap_allowed(job.element):
        return replace(plan, font_size=size) if job.seam_wrapped and size <= plan.font_size else None
    wrapped, fits = rewrap_horizontal_at_size(job.element, job.target_width, job.target_height,
                                              job.font_path, job.style, size)
    source = job.element.translated_text
    if size < plan.font_size and wrapped.count("\n") > plan.text.count("\n"):
        return replace(plan, font_size=size)  # 줄여서 줄이 늘어나는 줄바꿈은 쓰지 않는다
    if job.seam_wrapped and size <= plan.font_size:
        fewer = (fits and count_midword_breaks(source, wrapped) < count_midword_breaks(source, plan.text)
                 and not worsens_breaks(source, plan.text, wrapped, READING))
        return replace(plan, text=wrapped, font_size=size) if fewer else replace(plan, font_size=size)
    # 형태소 경계에서 가른 글은 형태소 안쪽까지 끊지 않게 더 지킨다
    if fits and not worsens_breaks(source, plan.text, wrapped, READING if job.seam_wrapped else GROWTH):
        return replace(plan, text=wrapped, font_size=size)
    return _seam_resized(job, size, more=False) if job.seam_wrapped else None


def _seam_resized(job, size, more=True):
    """그 크기에서 낱말을 형태소 경계에서만 가른 가로 계획 (seam_wrap_at_size) — 들어가지 않거나, 붙여 읽는 말·관형사와
    꾸미는 말·세게 묶인 말을 더 가르거나 가운데 한 글자 줄이 늘면 None. more가 False면 지금 계획보다 낱말을 더 가르는
    배치도 쓰지 않는다."""
    plan = job.plan
    if plan.vertical or not rewrap_allowed(job.element):
        return None
    wrapped = seam_wrap_at_size(job.element, job.target_width, job.target_height, job.font_path, job.style, size)
    if wrapped is None or worsens_breaks(job.element.translated_text, plan.text, wrapped,
                                         SPLIT_GROWTH if more else GROWTH):
        return None
    return replace(plan, text=wrapped, font_size=size)


def _grown(job, size):
    """키운 계획 — 낱말을 통째로 둔 줄바꿈(_resized)으로 안 되면, 그렇게 닿을 수 있는 가장 큰 크기보다 SEAM_WORD_GAIN배
    이상 클 때만 낱말을 형태소 경계에서 가른 계획(_seam_resized). 없으면 None."""
    plan = _resized(job, size)
    if plan is not None or job.plan.vertical or job.seam_wrapped:
        return plan
    current = int(job.plan.font_size)
    whole = next((s for s in range(int(size) - 1, current, -1) if _resized(job, s) is not None), current)
    return _seam_resized(job, size) if size >= math.ceil(SEAM_WORD_GAIN * whole) else None


def _adds_seam(job, plan):
    """plan이 지금 계획보다 낱말을 더 가르는가 — 키우는 계획에서 그런 것은 형태소 경계에서 가른 계획뿐이다 (_grown)."""
    source = job.element.translated_text or ""
    return (not plan.vertical and plan.font_size > job.plan.font_size
            and count_midword_breaks(source, plan.text) > count_midword_breaks(source, job.plan.text))


def _plan_at(job, size):
    """그 크기의 계획 — 줄이기는 늘 되고(다시 줄바꿈이 끊김을 늘리면 줄바꿈 그대로), 키우기는 들어가고 키우기 상한 안일 때만
    (낱말을 통째로 두고는 안 들어가면 형태소 경계에서 가른 계획 — _grown)."""
    current = int(job.plan.font_size)
    if size == current:
        return job.plan
    if size > current:
        cap = ref_cap(job.ref_size)
        return None if cap and size > cap else _grown(job, size)
    return _resized(job, size) or replace(job.plan, font_size=size)


def plan_at(job, size):
    return _plan_at(job, size)


def unify_attached_sizes(page_data, jobs, img_size, joined=()):
    """맞닿은 말풍선 무리마다 크기 하나로 — 쪽 보통 대사 크기 쪽으로, 모두 들어가는 가장 큰 크기. 무리(말풍선 번호들)를 돌려준다.

    joined(붙은 말풍선 무리들 — joined_bubble_groups) 가운데 하나에 다 드는 무리는 한 말풍선 안의 글 덩어리들이라 줄이는
    한도가 깊고(_ATTACHED_SHRINK_FLOOR · _SPEECH_SHRINK_FLOOR), 서로 다른 말풍선의 무리는 얕다(_APART_SHRINK_FLOOR).
    폭에 막혀 작아진 글(TextJob.yielded)은 나머지를 맞춘 크기를 따르기만 한다."""
    by_index = {job.index: job for job in jobs}

    def linked(i, j):
        a, b = by_index[i], by_index[j]
        first, second = page_data.speech_bubbles[i].text_element, page_data.speech_bubbles[j].text_element
        # 굵기 칸만 다른 대사(보통·중간 굵기·굵게)도 원문 글자 크기가 비슷하면 한 무리 — 굵은 조각만 크게 나오지 않게
        alike = same_size_source(first, second, source=speech_px) or (
            first.font_style in WEIGHT_STYLES and second.font_style in WEIGHT_STYLES
            and same_size_px(first, second, source=speech_px))
        return not a.fixed_size and not b.fixed_size and attached_boxes(a.bubble_box, b.bubble_box) and alike

    groups = size_clusters(linked_groups(sorted(by_index), linked),
                            lambda i: speech_px(page_data.speech_bubbles[i].text_element))
    used = {i for group in groups for i in group}
    for group in page_data.speech_size_groups:
        if all(i in by_index and i not in used and not by_index[i].fixed_size for i in group):
            groups.append(group)
            used.update(group)
    if not groups:
        return groups
    usual = [int(job.plan.font_size) for job in jobs
             if not job.emphasis and not job.plan.vertical and not job.yielded
             and job.element.font_style in ("standard", "semibold", "narration")]

    def current_render(job):
        # 크기를 키워 겹침을 검사할 때만 그린다. 바뀌지 않은 계획은 뒤 검수에서도 그대로 쓴다.
        if job.rendered is None or job.rendered.plan != job.plan:
            job.rendered = typeset_qa.render_plan(job.plan)
        return job.rendered

    for group in groups:
        members = [by_index[i] for i in group]
        sizes = [int(job.plan.font_size) for job in members]
        for job, size in zip(members, sizes):
            # 맞추기 전 크기 — 검수 뒤 다시 맞출 때(match_attached_finals) 줄이는 한도의 기준. 폭에 막혀 이미 작아진 글은 세로로
            # 들어가던 크기로 센다
            job.natural_size = int(job.upright.plan.font_size) if job.yielded else size
            job.natural_plan = job.plan  # 맞추기 전 계획 — 짝이 세로로 바뀌면 여기서 다시 맞춘다 (regrow_after_upright)
        # 한 붙은 무리(한 말풍선 안의 글 덩어리들)면 크기를 꼭 맞추고, 서로 다른 말풍선이면 덜 줄인다
        together = any(set(group) <= set(found) for found in joined)
        attached_floor, speech_floor = ((_ATTACHED_SHRINK_FLOOR, _SPEECH_SHRINK_FLOOR) if together
                                        else (_APART_SHRINK_FLOOR, _APART_SHRINK_FLOOR))
        for job in members:
            job.shrink_floor = speech_floor  # 검수 뒤 다시 맞출 때(match_attached_finals)도 같은 한도를 쓴다
        members = [job for job in members if not job.yielded] or members
        sizes = [int(job.plan.font_size) for job in members]
        low, high = min(sizes), max(sizes)
        if low == high:
            continue
        anchor = float(np.median(usual)) if len(usual) >= 3 else float(np.median(sizes))
        floor = max(low, int(math.ceil(attached_floor * high)))
        for size in range(int(round(min(high, max(floor, anchor)))), floor - 1, -1):
            plans = [_plan_at(job, size) for job in members]
            if any(plan is None for plan in plans):
                continue
            fresh = {}
            for job, plan in zip(members, plans):
                if plan.font_size <= job.plan.font_size:
                    continue  # 줄이면 잘림·벗어남·겹침이 늘지 않는다
                ctx = typeset_qa.QAContext(img_size=img_size, safe_rect=job.safe_rect,
                                           occupied=tuple(current_render(other) for other in jobs
                                                          if other.index != job.index),
                                           interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO)
                before, candidate = typeset_qa.evaluate(current_render(job), ctx), typeset_qa.render_plan(plan)
                after = typeset_qa.evaluate(candidate, ctx)
                if (after.clipped_px > before.clipped_px or after.outside_px > before.outside_px
                        or after.collision_px > before.collision_px):
                    break
                fresh[job.index] = candidate
            else:
                for job, plan in zip(members, plans):
                    if plan is not job.plan:
                        job.seam_wrapped = job.seam_wrapped or _adds_seam(job, plan)
                        job.plan = plan
                        job.rendered = fresh.get(job.index)  # 줄인 계획은 다음 겹침 검사나 최종 검수에서 그린다
                logger.debug("[attached] 말풍선 %s 크기 %s -> %d", group, sizes, size)
                break
        else:
            # 모두 들어가는 한 크기가 없다 — 큰 쪽을 가장 작은 조각 쪽으로, 제 크기의 _SPEECH_SHRINK_FLOOR배까지 줄여 차이를 좁힌다
            for job, size in zip(members, sizes):
                target = max(low, int(math.ceil(speech_floor * size)))
                plan = _plan_at(job, target) if size > target else None
                if plan is not None:
                    job.plan = plan
                    job.rendered = None
    return groups


# 원문이 짧은 세로 줄이고 조금만(_COLUMN_LEAN_MIN 미만) 기울었으면 가로 계획은 돌리지 않는다 — 짧은 세로 줄의 작은 기울기는
# 거의 똑바로 읽히는데, 가로 한 줄을 같은 각도로 돌리면 오르막·내리막 글로 눈에 띈다. 긴 줄은 작은 기울기도 뚜렷이 보이므로
# 따라 돌린다. 세로 계획은 원문과 같은 꼴이라 그대로 따른다.
# 세로 줄 = 글 상자의 높이가 폭의 _COLUMN_BOX_RATIO배를 넘는 것, 짧은 줄 = 원문이 _COLUMN_SHORT_CHARS자 미만
_COLUMN_LEAN_MIN = 10.0
_COLUMN_BOX_RATIO = 1.15
_COLUMN_SHORT_CHARS = 8


def _leaning_column(element, angle):
    x1, y1, x2, y2 = element.text_box[:4]
    return (abs(angle) < _COLUMN_LEAN_MIN and (y2 - y1) > _COLUMN_BOX_RATIO * (x2 - x1)
            and len(element.original_text or "") < _COLUMN_SHORT_CHARS)


def tilt_bubble_plans(jobs):
    """원문 글이 기울어 있던 말풍선은 계획을 그 각도로 돌려 그린다 — 세로로 쓰는 계획과 세로 예비 일감(upright)도.

    각도는 번역 고치기에서 정한 값(작아도 그대로), 없으면 원문에서 잰 기울기. 잰 기울기가 살짝 기운 짧은 세로 줄의 것이면(_leaning_column)
    가로 계획은 똑바로 둔다. 잰 기울기가 없어도 말풍선을 따라 비스듬히 내려쓴 세로 줄(TextJob.lean)이면 세로 계획만 돌린다.
    돌린 글은 글 덩어리 가운데를 축으로 그리므로 (compose_rotated_text_layer) 벽 쪽으로 정렬한
    계획의 기준점을 덩어리 가운데로 옮긴다. 테두리를 넘는지는 식자 검수가 돌린 그림으로 본다. 이름을 가르는 예비 계획
    (name_cut_plan·halved_name_plan)도 같은 각도로 돌려 내게 한다 — 검수가 예비 계획을 고른 말풍선만 똑바로 서지 않게.
    """
    for job in jobs:
        element = job.element
        chosen = element.angle_choice is not None
        angle = element.angle_choice if chosen else element.angle
        flat_across = not chosen and _leaning_column(element, angle)
        if not chosen and abs(angle) <= config.MIN_ROTATION_ANGLE:
            angle, flat_across = job.lean, True
        if not angle:
            continue
        if flat_across and not job.plan.vertical and getattr(job, "upright", None) is None:
            continue

        def tilted(plan, angle=float(angle), flat_across=flat_across):
            if plan.vertical:
                return replace(plan, angle=angle)
            if flat_across:
                return plan
            center_x = plan.center_x
            if plan.anchor != "mm":
                width, _ = text_extent(plan)
                center_x += width / 2 if plan.anchor == "lm" else -width / 2
            return replace(plan, angle=angle, anchor="mm", center_x=center_x)

        job.plan = tilted(job.plan)
        job.rendered = None
        spare = getattr(job, "upright", None)
        if spare is not None:
            spare.plan, spare.rendered = tilted(spare.plan), None
        for name in ("name_cut_plan", "halved_name_plan"):
            make = getattr(job, name)
            if make is not None:
                setattr(job, name, lambda make=make, tilted=tilted: tilted(make()))


def regrow_after_upright(jobs, finalized, groups, turned, img_size, report):
    """검수 뒤 한 단 세로로 바뀐 조각(turned: 말풍선 번호들)이 든 맞닿은 무리에서, 나머지 조각을 맞추기 전 계획으로 되돌려
    다시 검수한다. 나머지 조각은 그 조각의 가로 크기에 맞춰 줄여 둔 것인데, 세로로 바뀐 조각은 대개 그보다 크게 들어간다 —
    그대로 두면 세로 조각까지 줄어든 크기를 따라가 무리 전체가 까닭 없이 작아진다. 한 크기로 다시 맞추는 일은
    match_attached_finals가 한다."""
    position = {job.index: k for k, job in enumerate(jobs)}
    for group in groups:
        if not any(i in turned for i in group):
            continue
        for i in group:
            k = position[i]
            job = jobs[k]
            natural = job.natural_plan
            if i in turned or natural is None or int(natural.font_size) <= int(finalized[k].plan.font_size):
                continue
            job.plan, job.rendered = natural, None
            tilt_bubble_plans([job])
            report.elements = [e for e in report.elements if not (e.kind == "bubble" and e.index == i)]
            finalized[k] = finalize_job(job, img_size, [r for n, r in enumerate(finalized) if n != k], report)


def settle_uprights(jobs, finalized, img_size, report):
    """한 단 세로로 고른 말풍선 글을 끝내 그려질 크기로 가로 일감(TextJob.across)과 다시 견줘, 가로가 밀리지 않으면 가로로
    되돌린다. 크기 맞추기와 상한은 방향을 고른 뒤에 와서, 세로까지 옆 글만큼 줄면 글씨를 크게 지키려고 세로로 쓴 까닭이 없어진다.
    가로도 세로가 맞춰진 크기까지만 쓴다."""
    for k, job in enumerate(jobs):
        across, column = job.across, int(finalized[k].plan.font_size)
        if across is None or across.plan.font_size < least_across(column, job.entry_size):
            continue
        tilt_bubble_plans([across])
        across.plan, across.rendered = _plan_at(across, min(int(across.plan.font_size), column)), None
        trial = typeset_qa.PageTypesetReport()
        rendered = finalize_job(across, img_size, finalized[:k] + finalized[k + 1:], trial)
        row = trial.elements[-1]
        at = next(i for i, e in enumerate(report.elements) if e.kind == "bubble" and e.index == job.index)
        now, then = row.final, report.elements[at].final  # 테두리를 넘은 만큼은 loses_to_column이 줄인 크기로 센다
        if (now.clipped_px + now.collision_px <= then.clipped_px + then.collision_px
                and not loses_to_column(across, rendered, row, column, img_size)):
            jobs[k], finalized[k], report.elements[at] = across, rendered, row


# 검수가 무리 가운데 하나만 더 줄였으면(테두리·겹침을 고치느라) 나머지도 그 크기로 다시 검수한다 (최대 _MATCH_ROUNDS번)
_MATCH_ROUNDS = 2


def match_attached_finals(jobs, finalized, groups, img_size, report):
    position = {job.index: k for k, job in enumerate(jobs)}
    for group in groups:
        for _ in range(_MATCH_ROUNDS):
            sizes = {i: int(finalized[position[i]].plan.font_size) for i in group}
            size = min([size for i, size in sizes.items() if not jobs[position[i]].yielded] or sizes.values())
            changed = False
            for i, current in sizes.items():
                k = position[i]
                job = jobs[k]
                # 가장 작은 조각 쪽으로 — 맞추기 전 제 크기의 _SPEECH_SHRINK_FLOOR배 밑으로는 줄이지 않는다
                natural = job.natural_size or current
                floor = job.shrink_floor if job.shrink_floor is not None else _SPEECH_SHRINK_FLOOR
                target = max(size, int(math.ceil(floor * natural)))
                if current <= target:
                    continue
                plan = _plan_at(job, target)
                if plan is None:
                    continue
                # 마무리가 줄 수를 줄여 놓은 글은 그 줄바꿈 그대로 줄인다 — 처음 계획에서 다시 줄이면 마무리가 고친 배치를 잃는다
                done = finalized[k].plan
                if done.text.count("\n") < plan.text.count("\n"):
                    plan = replace(done, font_size=target)
                job.plan, job.rendered = plan, None
                report.elements = [e for e in report.elements if not (e.kind == "bubble" and e.index == i)]
                finalized[k] = finalize_job(job, img_size, [r for n, r in enumerate(finalized) if n != k], report)
                changed = True
            if not changed:
                break


# 같은 칸의 평문 무리에서 가장 작은 글이 가장 큰 글의 이 배보다 작으면, 저만 좁은 자리에 막혀 작아진 글로 본다
_CRAMPED_RATIO = 0.8


def _panel_size(sizes):
    """같은 칸의 평문 무리(sizes: 저마다 들어가는 크기)를 맞출 크기 — 가장 작은 크기. 가장 작은 글만 자리에 막혀 뚝
    떨어졌으면(_CRAMPED_RATIO) 넉넉한 글까지 끌어내리지 않게, 가장 큰 크기의 _APART_SHRINK_FLOOR배에서 멈춘다."""
    low, high = min(sizes), max(sizes)
    return low if low >= _CRAMPED_RATIO * high else max(low, math.ceil(_APART_SHRINK_FLOOR * high))


def _grown_level(planned, looks, pick):
    """빈 바탕으로 더 넓혀 키운 글(FreeformGeometry.grown_from)이 섞인 가로 글 무리(planned: {번호: 크기})가 함께 커질 수 있는
    가장 큰 크기 — 넓히지 않은 글도 키우기 전에 맞추던 크기(pick: 크기들 → 맞출 크기)일 때보다 줄바꿈이 나빠지지 않아야 한다.
    함께 커질 수 없으면 None."""
    before = {i: looks[i][1].grown_from or size if i in looks else size for i, size in planned.items()}
    level, first = pick(planned.values()), pick(before.values())

    def wrapped(i, size):
        element, geometry, font_path, style = looks[i]
        return rewrap_horizontal_at_size(element, geometry.target_width, geometry.target_height, font_path, style, size,
                                         in_bubble=False)[0]

    raised = {i: wrapped(i, first) for i, size in planned.items() if i in looks and size == before[i] > first}
    while level > first and not all(
            reads_no_worse(looks[i][0].translated_text, text, wrapped(i, min(level, planned[i])))
            for i, text in raised.items()):
        level -= 1
    return level if level >= GROW_MIN_GAIN * first else None


def _same_source_size(a, b):
    """두 글의 원문 글자 크기가 비슷한가 — 글씨체는 보지 않는다. 짧은 글은 좁은 글자·부호 때문에 글자 폭이 작게 재지므로, 글자
    폭으로 잰 크기와 판정한 크기 가운데 하나라도 비슷하면 그렇다."""
    return same_size_px(a, b) or same_size_px(a, b, source=lambda e: float(e.judged_size or e.font_size or 0))


def panel_freeform_sizes(img_pil, page_data, dialogue_px, lettering=(), *, page_gray=None, line_flow=None, follow=None):
    """같은 칸 말풍선 밖 평문 무리와 한 글씨로 쓴 큰 글씨 무리(lettering — unify_panel_lettering)마다 가장 작은 식자 크기로 —
    ({번호: 크기}, 빈 바탕으로 더 넓혀 키울 글 번호). 평문 무리에서 저만 자리에 막힌 글은 따로 둔다 (_panel_size). 가로 글은
    가로 글끼리, 세로 글은 세로 글끼리. 한 줄에서 갈라 낸 조각은 줄 단위로 정한 크기(line_flow)로 견준다. 세로획까지 보아 굵게 올린
    글(settle_outside_voices)은 올리기 전 글씨체가 평문이면 평문처럼 맞춘다 — 굵기만 바뀌고 나란히 놓인 글의 크기가 벌어지지
    않게. 같은 까닭으로 더 넓혀 키우는 것도 무리가 함께 커질 때만 하고, 맞출 무리가 없는 글은 원문 크기가 같은 글이 한 칸에
    없을 때만 한다. follow(page_drawer._column_follow)는 곁의 세로 글을 따라 세로로 쓸 글 — 그릴 때와 같은 방향의 크기로 견준다."""
    texts = page_data.freeform_texts
    # 같은 칸의 글씨와 평문 모두 보조 머리말을 빼고 최소 크기를 정한다.
    def eligible(i):
        return not texts[i].size_choice and not getattr(texts[i], "split_size_aux", False)

    groups = [members for members in ([i for i in group if eligible(i)] for group in lettering)
              if len(members) > 1]
    letterings = len(groups)
    keys = [i for i, text in enumerate(texts)
            if text.translated_text and (text.plain_style or text.font_style) in ("standard", "narration")
            and eligible(i)]
    if len(keys) > 1:
        panel = freeform_panels(img_pil, page_data, keys)
        groups += size_clusters(
            linked_groups(keys, lambda i, j: panel[i] == panel[j] and same_size_source(texts[i], texts[j])),
            lambda i: source_px(texts[i]))
    if page_gray is None:
        page_gray = np.asarray(img_pil.convert("L"))
    img_size = (img_pil.width, img_pil.height)

    def planned_look(i, grow=True):
        element, font_path, style = freeform_setup(img_pil, texts[i], dialogue_px)
        plan, geometry = plan_freeform_text(element, [], img_size, font_path, style, page_gray=page_gray, grow=grow,
                                            follow=(follow or {}).get(i), **freeform_neighbors(page_data, i))
        if plan.vertical and geometry.grown_from:
            return planned_look(i, grow=False)
        return plan, (element, geometry, font_path, style)

    sizes, grown = {}, set()
    grouped = {i for group in groups if len(group) > 1 for i in group}
    others = [i for i, text in enumerate(texts) if text.translated_text and i not in (line_flow or {})]
    if not grouped.issuperset(others):
        panel = freeform_panels(img_pil, page_data, others)
        grown |= {i for i in others if i not in grouped
                  and not any(j != i and panel[j] == panel[i] and _same_source_size(texts[i], texts[j]) for j in others)
                  and planned_look(i)[1][1].grown_from}
    for at, group in enumerate(groups):
        planned, looks = {False: {}, True: {}}, {}
        for i in group:
            if i in (line_flow or {}):
                planned[False][i] = line_flow[i][3]
                continue
            plan, looks[i] = planned_look(i)
            planned[bool(plan.vertical)][i] = int(plan.font_size)
        for same_direction in planned.values():
            if len(same_direction) < 2:
                continue
            pick = min if at < letterings else _panel_size
            widened = {i for i in same_direction if i in looks and looks[i][1].grown_from}
            size = _grown_level(same_direction, looks, pick) if widened else None
            if size is not None:
                grown |= widened
            else:
                same_direction.update({i: looks[i][1].grown_from for i in widened})
                size = pick(same_direction.values())
            sizes.update({i: size for i, current in same_direction.items() if current > size})
    return sizes, grown


def apply_dialogue_consistency(jobs: List[TextJob], img_size, report):
    """비교 가능한 대사 말풍선 크기를 글자 몸통 기준으로 맞춘다 (제한된 폭, 알파 재검증 포함).

    제안된 크기는 실제 렌더 알파로 다시 검사한다: 페이지 밖 잘림·사각 안전 영역
    이탈·다른 말풍선 글자와의 겹침 중 하나라도 조정 전보다 늘면 그 제안은 버린다.
    렌더 결과는 job.rendered에 캐시해 검수 단계가 재사용한다.
    """
    # 크기를 정한 줄과 폭에 막혀 작아진 글은 맞추지 않는다 (겹침 검사에는 그대로 든다)
    pool = [job for job in jobs if not job.fixed_size and not job.yielded]
    if len(pool) < page_consistency.MIN_SAMPLES:
        return
    by_index = {job.index: job for job in jobs}  # 빈 말풍선이 걸러져도 원래 말풍선 번호로 보고
    members = [
        page_consistency.ConsistencyMember(
            key=job.index, plan=job.plan,
            style_name="emphasis" if job.emphasis else job.element.font_style,
            predicted_size=float(job.entry_size or job.element.font_size),
        )
        for job in pool
    ]

    def rewrap(member, size):
        job = by_index[member.key]
        if job.seam_wrapped:
            return _resized(job, size)
        if rewrap_allowed(job.element):
            wrapped, fits = rewrap_horizontal_at_size(
                job.element, job.target_width, job.target_height, job.font_path, job.style, size
            )
        else:
            wrapped, fits = job.plan.text, size <= job.plan.font_size
        if not fits or worsens_breaks(job.element.translated_text, job.plan.text, wrapped, REFLOW):
            return None  # 크기를 맞추려고 단어를 쪼개거나 한 글자 줄을 만들거나 붙여 읽는 말을 가르지 않는다
        return replace(job.plan, text=wrapped, font_size=size)

    proposals = page_consistency.plan_dialogue_consistency(members, rewrap)
    if not proposals:
        return
    renders = {job.index: typeset_qa.render_plan(job.plan) for job in jobs}
    for key, (plan, adjustment) in proposals.items():
        job = by_index[key]
        cap = ref_cap(job.ref_size)
        if cap and plan.font_size > max(cap, job.plan.font_size):
            continue  # 크기 맞추기도 원문 기준 크기의 _GROW_REF_CAP배를 넘겨 키우지 않는다
        others = tuple(r for i, r in renders.items() if i != key)
        ctx = typeset_qa.QAContext(img_size=img_size, safe_rect=job.safe_rect, occupied=others,
                                   interior=job.interior, interior_margin_ratio=OUTLINE_MARGIN_RATIO)
        before = typeset_qa.evaluate(renders[key], ctx)
        candidate = typeset_qa.render_plan(plan)
        after = typeset_qa.evaluate(candidate, ctx)
        if (after.clipped_px > before.clipped_px or after.outside_px > before.outside_px
                or after.collision_px > before.collision_px):
            logger.debug("[page-consistency] bubble#%d 크기 %d->%d 는 잘림/경계/겹침이 늘어 포기",
                         key, adjustment.size_before, adjustment.size_after)
            continue
        job.plan = plan
        renders[key] = candidate
        report.consistency.append(adjustment)
    for job in jobs:
        job.rendered = renders[job.index]


PIECE_FLOW_FLOOR = _PIECE_FLOW_FLOOR
piece_size_cap = _piece_size_cap
