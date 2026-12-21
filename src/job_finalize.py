"""식자 일감을 검수해 확정한다 — 검수가 고를 대안(줄바꿈·크기·자리)을 만들고 결과를 보고서에 적는다."""
from dataclasses import replace
from src import config, typeset_qa
from src.text_fitting import keeps_name_whole, policy_floor_size
from src.text_layout import (
    bubble_vertical_rescue, horizontal_wrap_alternatives, kinder_wrap_alternatives, orphan_free_wrap_alternatives,
    place_freeform_plan, rewrap_horizontal_at_size, short_word_split,
)
from src.text_wrapping import count_midword_breaks, worsens_line_breaks, wrap_text_seams
from src.freeform_jobs import follow_rim
from src.bubble_jobs import (
    OUTLINE_MARGIN_RATIO, TextJob, cuts_name, halves_name, rewrap_allowed, text_extent,
)


def _size_steps(current_size, floor_size):
    """현재 크기 아래로 정책 하한까지 최대 MAX_SIZE_STEPS단계."""
    current = int(current_size)
    low = max(int(floor_size), config.MIN_FONT_SIZE)
    return [size for size in range(current - 1, current - 1 - typeset_qa.MAX_SIZE_STEPS, -1) if size >= low]


def _bubble_wrap_variants(job: TextJob):
    def build(plan):
        # 형태소 경계에서 가른 글은 줄바꿈을 다시 고르지 않는다 — 대안은 낱말을 형태소 안쪽에서도 가른다 (크기 대안이 맡는다)
        if plan.vertical or job.seam_wrapped or not rewrap_allowed(job.element):
            return []
        texts = horizontal_wrap_alternatives(
            job.element, job.target_width, job.target_height, job.font_path, job.style,
            plan.font_size, typeset_qa.MAX_WRAP_ALTERNATIVES + 1,
        )
        return (replace(plan, text=text) for text in texts if text != plan.text)
    return build


def _bubble_size_variants(job: TextJob):
    def build(plan):
        # 줄이기 하한은 식자에 들어온 크기로 — 키운 사본의 크기로 재면 키운 줄은 원래 크기까지도 못 줄인다
        for size in _size_steps(plan.font_size, policy_floor_size(job.entry_size or job.element.font_size)):
            if plan.vertical or job.seam_wrapped or not rewrap_allowed(job.element):
                yield replace(plan, font_size=size)  # 줄바꿈은 그대로, 크기만
            else:
                wrapped, _ = rewrap_horizontal_at_size(
                    job.element, job.target_width, job.target_height, job.font_path, job.style, size
                )
                yield replace(plan, text=wrapped, font_size=size)
    return build


# 위치·줄바꿈·크기로도 말풍선 테두리를 못 지킨 글의 마지막 대안 — 그린 글 덩어리 폭의 이 비율로 줄 폭을 좁혀 다시 나눈다
# (처음 크기와 두 단계 작은 크기에서). 좁힌 폭에 안 들어가는 어절을 낱말 안의 형태소 경계에서 가른 배치를 먼저 내고,
# 그 폭에서 점수가 가장 높은 줄바꿈(낱말을 형태소 경계 밖에서도 가른다)을 그다음에 낸다. 이름·지명은 반으로 가를 수 있는
# 이름을 반으로 가르는 것 말고는 어느 쪽도 가르지 않는다
_SQUEEZE_WIDTH_RATIOS = (0.85, 0.7, 0.55)
_SQUEEZE_SIZE_DROP = 2


def _bubble_squeeze_variants(job: TextJob):
    def build(plan):
        if plan.vertical or not rewrap_allowed(job.element):
            return []
        text = job.element.translated_text or ""
        # 말풍선 모양(room)은 줄마다 그 높이의 안쪽 폭을 다 쓰게 하므로 떼고, 좁힌 네모 폭으로 나눈다
        element = job.element.copy_with(room=None)
        floor = max(policy_floor_size(job.entry_size or job.element.font_size), config.MIN_FONT_SIZE)
        sizes = [int(plan.font_size)]
        if int(plan.font_size) - _SQUEEZE_SIZE_DROP >= floor:
            sizes.append(int(plan.font_size) - _SQUEEZE_SIZE_DROP)
        widths = {size: text_extent(replace(plan, font_size=size))[0] for size in sizes}
        out, seen = [], {(plan.text, int(plan.font_size))}

        def add(wrapped, size):
            if (wrapped, size) not in seen:
                seen.add((wrapped, size))
                out.append(replace(plan, text=wrapped, font_size=size))

        for size in sizes:
            # 갈라야 하는 어절을 새 줄에서 시작한 배치를 먼저, 앞 줄의 남은 자리부터 채운 배치를 그다음에 낸다
            for fresh in (True, False):
                for ratio in _SQUEEZE_WIDTH_RATIOS:
                    add(wrap_text_seams(text, job.font_path, size, job.style, max(1.0, ratio * widths[size]), fresh), size)
        for size in sizes:
            for ratio in _SQUEEZE_WIDTH_RATIOS:
                wrapped, _ = rewrap_horizontal_at_size(element, max(1.0, ratio * widths[size]), job.target_height,
                                                       job.font_path, job.style, size, names="halves")
                add(wrapped, size)
        return out
    return build


def _soft_picks(job, plan, *, in_bubble):
    box = job if in_bubble else job.geometry
    room = (job.element, box.target_width, box.target_height, job.font_path, job.style,
            plan.font_size, plan.text, typeset_qa.MAX_SOFT_ALTERNATIVES)
    # 같은 순서로 중복을 거른다. 앞 대안이 통과하면 외톨이 끝줄용 재탐색은 건너뛴다.
    seen = set()
    for pick in kinder_wrap_alternatives(*room, in_bubble=in_bubble):
        if pick not in seen:
            seen.add(pick)
            yield pick
    for text in orphan_free_wrap_alternatives(*room, in_bubble=in_bubble):
        pick = text, plan.font_size
        if pick not in seen:
            seen.add(pick)
            yield pick


def _bubble_soft_variants(job: TextJob):
    def build(plan):
        if plan.vertical or not rewrap_allowed(job.element):
            return []
        return (replace(plan, text=text, font_size=size) for text, size in _soft_picks(job, plan, in_bubble=True))
    return build


def _place_freeform_variant(job: TextJob, text, size, vertical, column_height, columns=1):
    return follow_rim(place_freeform_plan(
        job.element, job.geometry, text, size, vertical, column_height,
        job.font_path, job.style, list(job.occupied_rects), job.img_size, columns=columns,
    ), job.element)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
place_freeform_variant = _place_freeform_variant


def _freeform_wrap_variants(job: TextJob):
    def build(plan):
        if plan.vertical or not rewrap_allowed(job.element):
            return []
        texts = horizontal_wrap_alternatives(
            job.element, job.geometry.target_width, job.geometry.target_height, job.font_path, job.style,
            plan.font_size, typeset_qa.MAX_WRAP_ALTERNATIVES + 1, in_bubble=False,
        )
        return (
            _place_freeform_variant(job, text, plan.font_size, False, None)
            for text in texts if text != plan.text
        )
    return build


def _freeform_size_variants(job: TextJob):
    def build(plan):
        for size in _size_steps(plan.font_size, policy_floor_size(job.element.font_size)):
            if plan.vertical:
                yield _place_freeform_variant(job, plan.text, size, True, plan.vertical_column_height,
                                              plan.vertical_columns)
            elif not rewrap_allowed(job.element):
                yield _place_freeform_variant(job, plan.text, size, False, None)
            else:
                wrapped, _ = rewrap_horizontal_at_size(
                    job.element, job.geometry.target_width, job.geometry.target_height,
                    job.font_path, job.style, size, in_bubble=False,
                )
                yield _place_freeform_variant(job, wrapped, size, False, None)
    return build


def _freeform_soft_variants(job: TextJob):
    def build(plan):
        if plan.vertical or not rewrap_allowed(job.element):
            return []
        return (_place_freeform_variant(job, text, size, False, None)
                for text, size in _soft_picks(job, plan, in_bubble=False))
    return build


def finalize_job(job: TextJob, img_size, finalized, report) -> typeset_qa.RenderedText:
    # 말풍선 모양 따라 맞춘 글자는 안쪽 흰 모양 검사(테두리에서 글자 크기 OUTLINE_MARGIN_RATIO배)가 여백을 맡는다 — 사각
    # 영역을 더 좁히면 모양 따라 넓게 쓴 가운데 줄을 다시 막는다. 그 밖의 말풍선은 계획을 맞출 때 쓴 여백만큼 좁혀 본다
    shaped = job.kind == "bubble" and getattr(job.element, "room", None) is not None
    policy = typeset_qa.ShiftPolicy.for_alignment(job.plan.align)
    if job.kind == "bubble":
        wrap_variants, size_variants, soft_variants = (
            _bubble_wrap_variants(job), _bubble_size_variants(job), _bubble_soft_variants(job))
    else:
        wrap_variants, size_variants, soft_variants = (
            _freeform_wrap_variants(job), _freeform_size_variants(job), _freeform_soft_variants(job))
    squeeze = _bubble_squeeze_variants(job) if job.kind == "bubble" else None
    if job.fixed_size:  # 정한 크기는 검수도 줄이지 않는다 — 위치·줄바꿈만 고친다
        size_variants, squeeze = (lambda plan: []), None

    def mend(plan, rendered=None):
        ctx = typeset_qa.QAContext(
            img_size=img_size,
            safe_rect=(_with_text_margin(job.safe_rect, plan.font_size, job.margin_ratio)
                       if job.kind == "bubble" and not shaped else job.safe_rect),
            optical_rect=job.target_rect if job.kind == "bubble" else None,
            occupied=tuple(finalized),
            interior=job.interior,
            interior_margin_ratio=OUTLINE_MARGIN_RATIO if job.kind == "bubble" else 0.0,
            full_ink=job.kind == "freeform" and job.safe_rect is not None,
        )
        return typeset_qa.repair(
            plan, ctx, policy=policy,
            wrap_alternatives=wrap_variants, size_alternatives=size_variants, soft_wrap_alternatives=soft_variants,
            base_rendered=rendered, source_text=job.element.translated_text, squeeze_alternatives=squeeze,
        )

    plan, outcome = job.plan, mend(job.plan, job.rendered)
    if job.halved_name_plan is not None:
        mended = outcome.rendered.plan
        split = halves_name(job.element, mended)
        if split or mended.font_size < plan.font_size or not outcome.final.ok:
            # 이름을 통째로 둔 계획을 검수가 줄였거나 못 고쳤거나 좁혀 나누며 반으로 갈랐다 — 맞출 때는 들어간다고 본
            # 크기가 실제로는 테두리에 걸린 것이다. 이름을 반으로 가른 예비 계획이 테두리를 더 넘지 않으면서, 통째로 둔
            # 결과가 쓸 만큼 크지 않으면(keeps_name_whole — 검수가 이미 가른 결과라면 예비 계획이 더 크기만 하면) 예비
            # 계획을 쓴다
            spare = job.halved_name_plan()
            if halves_name(job.element, spare):
                other = mend(spare)
                size = other.rendered.plan.font_size
                kept = mended.font_size >= size if split else keeps_name_whole(mended.font_size, size, job.entry_size)
                if other.final.hard <= outcome.final.hard and not kept:
                    plan, outcome = spare, other
    if not outcome.final.ok and job.name_cut_plan is not None:
        # 이름·지명을 지킨 계획이 테두리를 넘은 채 남았다 — 이름을 끊어도 되게 맞춘 예비 계획이 덜 넘으면 그것을 쓴다
        spare = job.name_cut_plan()
        if cuts_name(job.element, spare) or halves_name(job.element, spare):
            other = mend(spare)
            if other.final.hard < outcome.final.hard:
                plan, outcome = spare, other
    report.elements.append(typeset_qa.ElementReport(
        kind=job.kind, index=job.index,
        text_preview=(plan.text or "").replace("\n", " ")[:12],
        strategy=outcome.strategy, renders=outcome.renders,
        baseline=outcome.baseline, final=outcome.final,
        plan_before=plan, plan_after=outcome.rendered.plan,
    ))
    return outcome.rendered


def finalize_bubble(job: TextJob, img_size, finalized, report):
    """말풍선 일감을 검수해 (쓴 일감, 그린 글)을 돌려준다.

    가로 계획이 맞출 때는 짧은 말을 한 줄로 두었어도, 검수가 테두리·옆 글을 피하느라 낱말 중간에서 끊어 글자 하나를 떼어 놓을
    수 있다. 그때는 맞출 때 치른 세로 구제 시험(bubble_vertical_rescue)을 검수를 거친 크기로 다시 치러, 한 단 세로 예비
    일감이 그 시험을 넘고 검수 결과도 가로보다 나쁘지 않으면 세로로 쓴다. 부호 뒤나 끊어도 되는 자리에서 나뉜 두 줄은
    낱말 중간 끊김이 아니므로 가로 그대로 둔다."""
    rendered = finalize_job(job, img_size, finalized, report)
    if job.grown_from is not None:
        rendered = _settle_growth(job, rendered, img_size, finalized, report)
    if job.wall_pull is not None:
        rendered = _settle_wall_pull(job, rendered, img_size, finalized, report)
    spare = job.upright
    across = rendered.plan
    if (spare is None or across.vertical or short_word_split(job.element, across.text) is None
            or not count_midword_breaks(job.element.translated_text or "", across.text)
            or not bubble_vertical_rescue(job.element, across.font_size, spare.choice_size or spare.plan.font_size, True)):
        return job, rendered
    first = report.elements.pop()
    other = finalize_job(spare, img_size, finalized, report)
    if (report.elements[-1].final.hard <= first.final.hard
            and bubble_vertical_rescue(job.element, across.font_size, other.plan.font_size, True)):
        return spare, other
    report.elements[-1] = first
    return job, rendered


def _line_count(plan):
    return sum(1 for line in (plan.text or "").split("\n") if line.strip())


def _settle_growth(job: TextJob, rendered, img_size, finalized, report):
    """말풍선 안쪽 모양으로 키운 일감(TextJob.grown_from)의 검수 결과를 키우기 전 크기의 검수 결과와 견준다. 키운 쪽이 더 크지
    않거나, 줄이 늘었거나, 줄바꿈이 나빠졌으면(worsens_line_breaks) 키우기 전 크기로 되돌리고 그 결과를 돌려준다 — 키운
    글을 검수가 다시 줄이면 키우기 전보다 작아질 수 있다."""
    small, grown_plan = job.grown_from, job.plan
    job.grown_from = None
    if grown_plan.font_size <= small:
        return rendered
    grown_report = report.elements.pop()
    job.plan, job.rendered = replace(grown_plan, font_size=small), None
    base = finalize_job(job, img_size, finalized, report)
    if (rendered.plan.font_size <= base.plan.font_size or _line_count(rendered.plan) > _line_count(base.plan)
            or worsens_line_breaks(job.element.translated_text or "", base.plan.text, rendered.plan.text)):
        return base
    job.plan, job.rendered = grown_plan, None
    report.elements[-1] = grown_report
    return rendered


def _settle_wall_pull(job: TextJob, rendered, img_size, finalized, report):
    """벽 쪽으로 옮긴 일감(TextJob.wall_pull)의 검수 결과를 옮기기 전 자리의 검수 결과와 견준다. 옮긴 자리의 글이 더 작거나,
    줄이 늘었거나, 줄바꿈이 나빠졌으면(worsens_line_breaks) 일감을 옮기기 전 자리로 되돌리고 그 결과를 돌려준다 — 벽 쪽
    옮기기는 자리만 바꾸는 단계다."""
    pull, rect = job.wall_pull
    pulled_plan, pulled_rect, pulled_report = job.plan, job.target_rect, report.elements.pop()
    job.plan, job.target_rect, job.rendered, job.wall_pull = (
        replace(pulled_plan, center_x=pulled_plan.center_x - pull), rect, None, None)
    base = finalize_job(job, img_size, finalized, report)
    if (rendered.plan.font_size < base.plan.font_size or _line_count(rendered.plan) > _line_count(base.plan)
            or worsens_line_breaks(job.element.translated_text or "", base.plan.text, rendered.plan.text)):
        return base
    job.plan, job.target_rect, job.rendered, job.wall_pull = pulled_plan, pulled_rect, None, (pull, rect)
    report.elements[-1] = pulled_report
    return rendered


def _with_text_margin(safe_rect, font_size, ratio):
    """안전 영역을 (이미 둔 BUBBLE_EDGE_SAFE_MARGIN 너머로) 글자 크기의 ratio배까지 더 좁힌다."""
    if safe_rect is None:
        return None
    extra = max(0, int(round(ratio * float(font_size))) - int(config.BUBBLE_EDGE_SAFE_MARGIN))
    x1, y1, x2, y2 = safe_rect
    if extra <= 0 or x2 - x1 <= 4 * extra or y2 - y1 <= 4 * extra:
        return safe_rect
    return (x1 + extra, y1 + extra, x2 - extra, y2 - extra)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
with_text_margin = _with_text_margin
