"""번역 고치기에서 정한 쓰는 방향·글 상자 폭·글자색·테두리색을 자동 배치 위에 얹는다.

자동으로 놓은 계획을 받아 정한 것만 바꾼 계획을 돌려준다. 아무것도 정하지 않은 글은 이 파일을 거치지 않는다.

크기는 따로 정하지 않았으면 원문 크기까지 안에서 고른다. 말풍선 안의 글과 세로로 쓰는 글은 말풍선이나 원문 글 상자의 높이에
들어가는 가장 큰 크기로 쓰고, 말풍선 밖의 가로 글은 자동으로 그린 크기를 지키며 모자란 자리를 위아래로 늘린다. 가장 긴 낱말이
정한 폭보다 넓으면 들어갈 때까지 줄인다.
"""
from dataclasses import replace

from src import config, typeset_qa
from src.data_models import NO_RIM, VERTICAL
from src.fit_boundaries import worsens_breaks
from src.freeform_jobs import follow_rim, rim_floor
from src.text_layout import color_lightness, horizontal_candidate, place_freeform_plan, rewrap_horizontal_at_size
from src.text_renderer import measure_text, measure_vertical_text

_COLUMN_TOLERANCE = 1.05   # 세로 한 단은 원문 글 상자 높이의 이 배까지 쓴다
_RIM_CONTRAST = 25.0       # 자동 테두리색과 정한 글자색의 밝기(0~100) 차가 이보다 작으면 테두리를 반대색으로 바꾼다


def _wants_column(element, plan):
    """이 글을 세로로 쓸 차례인가 — 정한 방향, 없으면 자동 계획의 방향."""
    return plan.vertical if element.direction_choice is None else element.direction_choice == VERTICAL


def _largest(sizes, fits):
    """큰 크기부터 보아 처음으로 fits인 크기, 없으면 마지막 크기."""
    size = None
    for size in sizes:
        if fits(size):
            break
    return size


def _column_size(text, font_path, style, high, low, height, width=None):
    """높이(와 폭) 안에 드는 가장 큰 세로 글자 크기 — low까지 줄여도 넘치면 low."""
    def fits(size):
        across, down = measure_vertical_text(text, font_path, size, style)
        return down <= height and (width is None or across <= width)

    return _largest(range(int(high), int(min(high, low)) - 1, -1), fits)


def _size_within(sizes, wrap, font_path, style, width):
    """wrap으로 줄을 나눈 글이 폭 안에 드는 가장 큰 크기 — 모두 넘치면 마지막 크기."""
    return _largest(sizes, lambda size: measure_text(wrap(size)[0], font_path, size, style)[0] <= width)


def _block_center(plan):
    """그릴 글 덩어리의 가운데 x — 계획의 기준점은 줄을 맞춘 쪽 끝일 수 있다."""
    if plan.anchor == "mm" or plan.vertical:
        return plan.center_x
    half = measure_text(plan.text, plan.font_path, plan.font_size, plan.style)[0] / 2
    return plan.center_x + (half if plan.anchor == "lm" else -half)


def _bubble_job(job):
    """방향이나 폭을 정한 말풍선 글의 일감."""
    element, column = job.element, _wants_column(job.element, job.plan)
    width = None if column else element.width_choice
    if width is None:
        # 방향만 정했으면 자동 식자가 이미 맞춰 둔 그 방향의 계획을 쓴다
        spare = job if job.plan.vertical == column else job.upright if column else job.across
        if spare is not None and (spare is job or not element.size_choice):
            return replace(spare, upright=None, across=None)
    width = float(width or job.target_width)
    height = float(job.target_height)
    cap = int(element.size_choice or max(job.entry_size, job.plan.font_size))
    floor = cap if element.size_choice else min(cap, config.MIN_READABLE_TEXT_SIZE)
    flat = element.copy_with(font_size=cap, room=None)  # 말풍선 모양 대신 정한 폭의 네모에 맞춘다
    if column:
        style = replace(job.style, slant=0.0)
        text = element.translated_text
        size = _column_size(text, job.font_path, style, cap, floor, height, width)
        across, down = measure_vertical_text(text, job.font_path, size, style)
    else:
        style = job.style

        def wrap(size):
            return rewrap_horizontal_at_size(flat, width, height, job.font_path, style, size)

        size = cap
        if not element.size_choice:
            size = max(floor, min(cap, int(horizontal_candidate(flat, width, height, job.font_path, style)[1])))
            size = _size_within(range(size, floor - 1, -1), wrap, job.font_path, style, width)
        text = wrap(size)[0]
        across, down = max(width, measure_text(text, job.font_path, size, style)[0]), height
    x, y = _block_center(job.plan), job.plan.center_y
    plan = replace(job.plan, text=text, font_size=size, style=style, center_x=x, center_y=y, vertical=column,
                   align="center", anchor="mm")
    # 정한 폭은 말풍선 안전 영역보다 넓을 수 있다 — 검수가 글을 옮기거나 줄이지 않게 안전 영역도 그만큼 넓힌다
    room = (x - across / 2, y - down / 2, x + across / 2, y + down / 2)
    left, top, right, bottom = job.safe_rect or room
    safe = (int(min(left, room[0])), int(min(top, room[1])), int(max(right, room[2])) + 1, int(max(bottom, room[3])) + 1)
    return replace(job, element=flat, style=style, plan=plan, target_width=width, safe_rect=safe, target_rect=None,
                   interior=None, rendered=None, fixed_size=True, margin_ratio=0.0, upright=None, across=None, grown_from=None,
                   wall_pull=None, natural_plan=None, natural_size=None, name_cut_plan=None, halved_name_plan=None)


def lay_out_bubbles(jobs, groups):
    """방향이나 폭을 정한 말풍선 글의 일감을 정한 대로 바꾼 (일감들, 크기를 함께 맞출 무리들) — 정한 글은 무리에서 뺀다."""
    chosen = {job.index for job in jobs if job.element.layout_chosen}
    if not chosen:
        return jobs, groups
    return ([_bubble_job(job) if job.index in chosen else job for job in jobs],
            [kept for group in groups if (kept := [i for i in group if i not in chosen])])


def lay_out_freeform(element, plan, geometry, font_path, style, occupied, img_size, forced=None):
    """방향이나 폭을 정한 말풍선 밖 글의 (계획, 목표 영역) — 자동 계획이 이미 정한 대로면 None. forced는 묶음에서 함께 맞춘
    크기로, 있으면 자동으로 그린 크기는 그것까지로 본다."""
    column = _wants_column(element, plan)
    if column == plan.vertical and (column or element.width_choice is None):
        return None
    drawn = int(min(plan.font_size, forced or plan.font_size))
    cap = int(element.size_choice or max(drawn, int(element.font_size or 0)))
    floor = cap if element.size_choice else drawn
    height = float(geometry.target_height)
    if column:
        text = element.translated_text
        low = cap if element.size_choice else min(drawn, config.MIN_READABLE_TEXT_SIZE)
        size = _column_size(text, font_path, style, cap, low, height * _COLUMN_TOLERANCE)
        size = _column_size(text, font_path, style, size, config.MIN_FONT_SIZE, img_size[1])
    else:
        width = float(min(element.width_choice or geometry.target_width, img_size[0]))
        geometry = replace(geometry, target_width=width, max_width=None, one_sided=None)

        def wrap(size):
            return rewrap_horizontal_at_size(element, width, height, font_path, style, size, in_bubble=False)

        if not element.size_choice and element.width_choice:
            floor = _size_within(range(floor, min(floor, config.MIN_READABLE_TEXT_SIZE) - 1, -1),
                                 wrap, font_path, style, width)
            cap = cap if floor == drawn else floor
        base = wrap(floor)[0]

        def fits(size):
            text, inside = wrap(size)
            return inside and not worsens_breaks(element.translated_text, base, text)

        size = _largest(range(cap, floor - 1, -1), fits)
        text = wrap(size)[0]
    placed = place_freeform_plan(element, geometry, text, size, column, font_path, style, occupied, img_size)
    return follow_rim(placed, element), geometry


def _rgb(value):
    return tuple(int(value[at:at + 2], 16) for at in (1, 3, 5))


def _painted(style, element, font_size):
    """정한 글자색과 테두리색을 넣은 글자 모양."""
    color, rim = element.color_choice, element.rim_choice
    if color:
        style = replace(style, color=_rgb(color), item_colors=())
        if not rim and style.stroke_width and abs(
                color_lightness(style.color) - color_lightness(style.stroke_color)) < _RIM_CONTRAST:
            style = replace(style, stroke_color=(255, 255, 255) if color_lightness(style.color) < 50 else (0, 0, 0))
    if rim == NO_RIM:
        return replace(style, stroke_width=0.0, outer_color=None, inner_share=1.0)
    if rim:
        width = style.stroke_width * style.inner_share or 2.0 * rim_floor(font_size)
        style = replace(style, stroke_color=_rgb(rim), stroke_width=width, outer_color=None, inner_share=1.0,
                        item_colors=tuple((line, ink, _rgb(rim)) for line, ink, _ in style.item_colors))
    return style


def finish(img_pil, rendered, element):
    """합성하기 직전의 글 — 정한 색으로 다시 그린다. 글자색을 정하지 않은 글은 바탕에 묻히면 반대색으로 바꾼다."""
    if element.color_choice or element.rim_choice:
        plan = rendered.plan
        rendered = typeset_qa.render_plan(replace(plan, style=_painted(plan.style, element, plan.font_size)))
    return rendered if element.color_choice else typeset_qa.legible(img_pil, rendered)
