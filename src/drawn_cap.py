"""그린 글자 크기를 판정 크기의 상한 안으로 — 식자가 끝난 글 가운데 상한(drawn_cap)을 넘는 글만 줄여 다시 배치한다."""
from dataclasses import replace
from itertools import chain

from src import config, job_finalize, page_sizes, typeset_qa
from src.bubble_jobs import rewrap_allowed
from src.font_relative import drawn_size_cap
from src.job_finalize import finalize_job
from src.text_layout import rewrap_horizontal_at_size


def _limit(page, job, rendered):
    """(판정 크기, 상한) — 그린 크기가 상한을 넘을 때만. 크기를 정한 글과 판정보다 작게 그린 글은 None."""
    item = (page.speech_bubbles[job.index].text_element if job.kind == "bubble"
            else page.freeform_texts[job.index])
    source = page.copied_from.get(id(item), item)
    judged = source.judged_size if source.judged_size is not None else float(source.font_size or 0)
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
            wrapped = page_sizes._plan_at(job, size)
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
    """상한 안에서 검수를 통과하는 가장 큰 크기로 다시 그린 결과 (preferred가 있으면 그 크기부터) — 없으면 그대로."""
    job = replace(job, plan=rendered.plan, rendered=None, fixed_size=True,
                  name_cut_plan=None, halved_name_plan=None)
    sizes = range(cap, config.MIN_FONT_SIZE - 1, -1)
    if preferred is not None and preferred in sizes:
        sizes = chain([preferred], (s for s in sizes if s != preferred))
    for size in sizes:
        for plan in _plans(job, size):
            if job.kind == "freeform":
                plan = job_finalize._place_freeform_variant(
                    job, plan.text, size, plan.vertical, plan.vertical_column_height, plan.vertical_columns)
            trial = typeset_qa.PageTypesetReport()
            new = finalize_job(replace(job, plan=plan), img_size, others, trial)
            row = trial.elements[-1]
            if not row.final.ok or new.ink_mask is None or new.plan.font_size > cap:
                continue
            at = next(i for i, e in enumerate(report.elements) if e.kind == job.kind and e.index == job.index)
            report.elements[at] = row
            return new
    return rendered


def cap_bubbles(jobs, finalized, groups, img_size, report):
    """말풍선 글을 상한 안으로 줄인다. 같은 크기로 맞춘 무리(groups)는 모두의 판정 크기를 지킬 수 있으면 함께 줄이고,
    끝에 무리의 크기를 다시 맞춘다."""
    limits = {j.index: _limit(report.page, j, r) for j, r in zip(jobs, finalized)}
    preferred = {}
    sizes = {j.index: r.plan.font_size for j, r in zip(jobs, finalized)}
    for group in groups:
        for size in {sizes[i] for i in group}:
            members = [i for i in group if sizes[i] == size and limits[i]]
            if len(members) < 2:
                continue
            common = min(limits[i][1] for i in members)
            if common >= max(limits[i][0] for i in members):
                preferred.update(dict.fromkeys(members, common))
    for k, job in enumerate(jobs):
        if limits[job.index]:
            others = finalized[:k] + finalized[k + 1:]
            finalized[k] = _shrink(job, finalized[k], limits[job.index][1], img_size, others, report,
                                   preferred.get(job.index))
    page_sizes.match_attached_finals(jobs, finalized, groups, img_size, report)


def cap_freeform(job, rendered, img_size, finalized, report):
    """말풍선 밖 글 하나를 상한 안으로 줄인 결과."""
    limit = _limit(report.page, job, rendered)
    return rendered if limit is None else _shrink(job, rendered, limit[1], img_size, finalized, report)
