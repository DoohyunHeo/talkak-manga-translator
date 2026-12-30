"""판정 크기로 그린 글의 상한을 지키고, 자리가 모자라 줄인 말풍선은 여백 안에서 조금 키운다."""
from dataclasses import replace
from itertools import chain

from src import config, job_finalize, page_sizes, typeset_qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO, rewrap_allowed
from src.font_relative import drawn_size_cap
from src.job_finalize import finalize_job
from src.text_layout import largest_fitting_size, rewrap_horizontal_at_size


def _judged(page, job):
    """(원래 글, 판정 크기)"""
    item = (page.speech_bubbles[job.index].text_element if job.kind == "bubble"
            else page.freeform_texts[job.index])
    source = page.copied_from.get(id(item), item)
    return source, source.judged_size if source.judged_size is not None else float(source.font_size or 0)


def _limit(page, job, rendered):
    """(판정 크기, 상한) — 그린 크기가 상한을 넘을 때만. 크기를 정한 글과 판정보다 작게 그린 글은 None."""
    source, judged = _judged(page, job)
    drawn = rendered.plan.font_size
    if job.fixed_size or source.size_choice is not None or judged <= 0 or drawn < judged:
        return None
    cap = source.drawn_cap if source.judged_size is not None else drawn_size_cap(judged)
    return (judged, cap) if drawn > cap else None


def _midword_breaks(text, translated):
    """낱말 가운데에서 끊긴 줄바꿈 수."""
    ends, n = set(), 0
    for word in translated.split():
        n += len(word)
        ends.add(n)
    breaks = n = 0
    for line in text.split("\n")[:-1]:
        n += len("".join(line.split()))
        breaks += n not in ends
    return breaks


def _plans(job, size):
    """그 크기의 계획 후보 — 원래 줄바꿈과 다시 나눈 줄바꿈. 다시 나눈 쪽은 낱말 끊김이 줄거나, 줄 수가 줄되 한 줄로
    뭉치지는 않을 때만 먼저."""
    old = job.plan
    plain = replace(old, font_size=size)
    wrapped = None
    if not old.vertical and "\n" in old.text and rewrap_allowed(job.element):
        if job.kind == "bubble":
            wrapped = page_sizes.plan_at(job, size)
        else:
            text, fits = rewrap_horizontal_at_size(
                job.element, job.target_width, job.target_height, job.font_path, job.style, size,
                in_bubble=False)
            wrapped = replace(plain, text=text) if fits else None
        if wrapped is not None and (wrapped.text == old.text or not typeset_qa.is_safe_alternative(
                old, wrapped, job.element.translated_text)):
            wrapped = None
    if wrapped is None:
        return [plain]
    translated = job.element.translated_text or ""
    lines, was = wrapped.text.count("\n") + 1, old.text.count("\n") + 1
    if _midword_breaks(wrapped.text, translated) < _midword_breaks(old.text, translated) or 2 <= lines < was:
        return [wrapped, plain]
    return [plain, wrapped]


def _shrink(job, rendered, cap, img_size, others, report, preferred=None):
    """상한 안에서 검수를 통과하는 가장 큰 크기로 다시 그린 결과 (preferred가 있으면 그 크기부터) — 없으면 그대로.
    줄이기 전에도 검수를 못 넘던 글은 어느 항목도 그때보다 나빠지지 않는 가장 큰 크기로 줄인다."""
    job = replace(job, plan=rendered.plan, rendered=None, fixed_size=True,
                  name_cut_plan=None, halved_name_plan=None)
    at = next(i for i, e in enumerate(report.elements) if e.kind == job.kind and e.index == job.index)
    before = report.elements[at].final
    sizes = range(cap, config.MIN_FONT_SIZE - 1, -1)
    if preferred is not None and preferred in sizes:
        sizes = chain([preferred], (s for s in sizes if s != preferred))
    for size in sizes:
        for plan in _plans(job, size):
            if job.kind == "freeform":
                plan = job_finalize.place_freeform_variant(job, plan.text, size, plan.vertical)
            trial = typeset_qa.PageTypesetReport()
            new = finalize_job(replace(job, plan=plan), img_size, others, trial)
            row = trial.elements[-1]
            after = row.final
            if (after.clipped_px > before.clipped_px or after.outside_px > before.outside_px
                    or after.collision_px > before.collision_px or new.ink_mask is None or new.plan.font_size > cap):
                continue
            report.elements[at] = row
            return new
    return rendered


def _recover_space(jobs, finalized, groups, sizes, img_size, report):
    """맞춤·검수로 작아진 가로 대사를 같은 자리와 줄바꿈으로 조금만 키운다. sizes는 상한 적용 전 크기."""
    rows = {row.index: row for row in report.elements if row.kind == "bubble"}
    reduced = {a.key for a in report.consistency if a.size_after < a.size_before}
    targets, tight = {}, set()
    for job, rendered in zip(jobs, finalized):
        i, plan = job.index, rendered.plan
        # 책 기준으로 누른 크기도 지킨다. 쪽 크기 통일이나 마지막 상한으로 줄인 것은 되돌리지 않는다.
        goal = int(min(job.entry_size, job.element.judged_size or job.entry_size))
        if (job.fixed_size or job.element.look_chosen or plan.vertical or i in reduced
                or plan.font_size != sizes[i] or plan.font_size >= goal):
            continue
        targets[i] = goal
        # 검수가 줄였거나, 묶기 전부터 작고 이 줄바꿈이 원래 크기로 들어가지 않는 글.
        if rows[i].plan_before.font_size > plan.font_size or (
                (job.natural_size or plan.font_size) < goal
                and largest_fitting_size(job.element, plan.text, job.target_width, job.target_height,
                                         plan.font_path, plan.style, goal - 1, goal) is None):
            tight.add(i)

    # 같은 크기로 맞은 짝은 갈라놓지 않는다. 이미 갈렸으면 좁은 짝 때문에 함께 줄어든 큰 쪽도 본다.
    current = {j.index: r.plan.font_size for j, r in zip(jobs, finalized)}
    peers = {i: [j for j in group if j != i] for group in groups for i in group}
    for k, job in enumerate(jobs):
        i, size = job.index, current[job.index]
        if i not in targets or job.interior is None or not rows[i].final.ok:
            continue
        others = peers.get(i, ())
        if any(current[j] == size for j in others):
            continue
        if i not in tight and not (job.natural_size and job.natural_size > size
                                   and any(j in tight and current[j] < size for j in others)):
            continue
        # 잃은 크기의 절반, 지금 크기의 10%까지. 붙은 작은 쪽이 큰 쪽을 앞지르지 않게 한다.
        gain = min((targets[i] - size) // 2, size // 10)
        for j in others:
            if current[j] > size:
                gain = min(gain, current[j] - size)
        _try_larger(job, finalized, k, gain, img_size, rows[i])


def _try_larger(job, finalized, k, gain, img_size, row):
    """다른 글과 겹치지 않고, 줄 끝에 내민 부호까지 안전 영역 안인 크기만 쓴다."""
    plan = finalized[k].plan
    for delta in range(gain, 0, -1):
        trial = typeset_qa.render_plan(replace(plan, font_size=plan.font_size + delta))
        row.renders += 1
        safe = job.safe_rect
        if job.element.room is None:
            safe = job_finalize.with_text_margin(safe, trial.plan.font_size, job.margin_ratio)
        ctx = typeset_qa.QAContext(img_size=img_size, safe_rect=safe, interior=job.interior,
                                   interior_margin_ratio=OUTLINE_MARGIN_RATIO,
                                   occupied=tuple(finalized[:k] + finalized[k + 1:]))
        result = typeset_qa.evaluate(trial, ctx)
        if trial.ink_mask is None or not result.ok:
            continue
        if trial.fit_mask is not None and not typeset_qa.evaluate(replace(trial, fit_mask=None), ctx).ok:
            continue
        finalized[k] = trial
        row.plan_after, row.final = trial.plan, result
        row.strategy += "+recover"
        break


def cap_bubbles(jobs, finalized, groups, img_size, report):
    """말풍선 글을 상한 안으로 줄인다. 같은 크기로 맞춘 무리(groups)는 모두의 판정 크기를 지킬 수 있으면 함께 줄이고,
    끝에 무리의 크기를 다시 맞춘 뒤, 그 크기로 방향을 다시 견준다 (settle_uprights).

    무리는 원문에서 같은 크기로 쓴 글이다. 짧은 글은 판정 크기가 작게 재지기 쉬워, 제 상한까지만 그리면 다시 맞출 때 짝까지
    짝의 판정 크기보다 작아진다. config.PAIR_SIZE_MODE가 "large"면 함께 줄일 수 없을 때, 같은 크기로 맞춘 글의 상한을
    그 글들의 가장 큰 판정 크기까지 올린다."""
    limits = {j.index: _limit(report.page, j, r) for j, r in zip(jobs, finalized)}
    preferred = {}
    sizes = {j.index: r.plan.font_size for j, r in zip(jobs, finalized)}
    judged = ({j.index: int(_judged(report.page, j)[1]) for j in jobs if not j.fixed_size}
              if config.PAIR_SIZE_MODE == "large" else {})
    for group in groups:
        for size in {sizes[i] for i in group}:
            members = [i for i in group if sizes[i] == size and limits[i]]
            if not members:
                continue
            common = min(limits[i][1] for i in members)
            level = max(judged.get(i, 0) for i in group if sizes[i] == size)
            if common < level:
                for i in members:
                    if limits[i][1] < level:
                        limits[i] = (limits[i][0], level) if size > level else None
            elif len(members) > 1 and common >= max(limits[i][0] for i in members):
                preferred.update(dict.fromkeys(members, common))
    for k, job in enumerate(jobs):
        if limits[job.index]:
            others = finalized[:k] + finalized[k + 1:]
            finalized[k] = _shrink(job, finalized[k], limits[job.index][1], img_size, others, report,
                                   preferred.get(job.index))
    page_sizes.match_attached_finals(jobs, finalized, groups, img_size, report)
    page_sizes.settle_uprights(jobs, finalized, img_size, report)
    _recover_space(jobs, finalized, groups, sizes, img_size, report)


def cap_freeform(job, rendered, img_size, finalized, report):
    """말풍선 밖 글 하나를 상한 안으로 줄인 결과."""
    limit = _limit(report.page, job, rendered)
    return rendered if limit is None else _shrink(job, rendered, limit[1], img_size, finalized, report)
