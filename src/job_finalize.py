"""식자 일감을 검수해 확정한다 — 검수가 고를 대안(줄바꿈·크기·자리)을 만들고 결과를 보고서에 적는다."""
from dataclasses import replace
import re

import cv2
import numpy as np
from PIL import Image

from src import bubble_shape, config, typeset_qa
from src.alpha_contact import touches
from src.text_fitting import keeps_name_whole, policy_floor_size, worsens_phrasing
from src.text_layout import (
    bubble_vertical_rescue, horizontal_wrap_alternatives, kinder_wrap_alternatives, orphan_free_wrap_alternatives,
    place_freeform_plan, rewrap_horizontal_at_size, short_word_split,
)
from src.text_wrapping import (
    balanced_tail_wraps, count_inside_breaks, count_midword_breaks, worsens_line_breaks, wrap_text_seams,
)
from src.text_renderer import center_native_ellipsis, measure_line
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


_FINAL_ELLIPSIS = re.compile(r"(?<![.\d])\.{3,}(?![.\d])|(?<!・)・{3}(?!・)|[⋯…‥]")


def _balance_rank(source, before, choice, widths):
    """동일 행수·글씨 크기에서 실제 두 행 폭이 더 고른 선택만 고른다."""
    mode, at, trial = choice
    if (not _keeps_front(source, before, trial) or worsens_line_breaks(source, before, trial)
            or worsens_phrasing(source, before, trial)
            or count_inside_breaks(source, trial) > count_inside_breaks(source, before)):
        return None
    left, right = before.split("\n")[at:at + 2]
    a, b = (widths(row) for row in trial.split("\n")[at:at + 2])
    c, d = widths(left), widths(right)
    if max(a, b) > max(c, d) or abs(a - b) >= abs(c - d):
        return None
    return mode, abs(a - b), max(a, b), at, trial


def _native_alpha(layer, ys, xs):
    alpha = np.asarray(layer.layer.getchannel("A"))
    rows, cols = ys - layer.paste_y, xs - layer.paste_x
    valid = (rows >= 0) & (rows < alpha.shape[0]) & (cols >= 0) & (cols < alpha.shape[1])
    result = np.zeros(len(xs), dtype=alpha.dtype)
    result[valid] = alpha[rows[valid], cols[valid]]
    return result


def _new_white_support(original, ground, protected, ys, xs, rect):
    """추가 알파는 같은 원축에서 원고와 바탕이 모두 빈 백지임이 확인될 때만."""
    left, top, right, bottom = rect
    h, w = ground.shape[:2]
    if (np.any(xs <= max(0, left)) or np.any(ys <= max(0, top))
            or np.any(xs >= min(w, right) - 1) or np.any(ys >= min(h, bottom) - 1)):
        return False
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        x, y = xs + dx, ys + dy
        if (protected[y, x].any() or not np.all(ground[y, x] == 255) or not np.all(original[y, x] == 255)):
            return False
    return True


def _protected_ink_changes(old, new, protected):
    """이미 덮였던 보존 위치에서도 알파·색을 더 바꾸지 않는다."""
    height, width = protected.shape
    left, top = max(0, min(old.paste_x, new.paste_x)), max(0, min(old.paste_y, new.paste_y))
    right = min(width, max(old.paste_x + old.layer.width, new.paste_x + new.layer.width))
    bottom = min(height, max(old.paste_y + old.layer.height, new.paste_y + new.layer.height))
    ys, xs = np.nonzero(protected[top:bottom, left:right])
    if not len(xs):
        return False
    ys, xs = ys + top, xs + left

    def rgba(layer):
        raw = np.asarray(layer.layer)
        y, x = ys - layer.paste_y, xs - layer.paste_x
        valid = (y >= 0) & (y < raw.shape[0]) & (x >= 0) & (x < raw.shape[1])
        payload = np.zeros((len(x), 4), dtype=np.uint8)
        payload[valid] = raw[y[valid], x[valid]]
        payload[payload[:, 3] == 0] = 0
        return payload

    return not np.array_equal(rgba(old), rgba(new))


def _approve_final_ink(old, trial, ctx, original, ground, protected, rect):
    """테와 옅은 알파를 포함하여 다른 식자·그림·칸선을 가리지 않는다."""
    if old.layer is None or trial.layer is None or trial.ink_bbox is None or touches(trial, ctx.occupied):
        return None
    if _protected_ink_changes(old, trial, protected):
        return None
    alpha = np.asarray(trial.layer.getchannel("A"))
    full = replace(trial, ink_mask=alpha > 0, ink_offset=(0, 0), fit_mask=None)
    if not typeset_qa.evaluate(full, ctx).ok:
        return None
    final = typeset_qa.evaluate(trial, ctx)
    if not final.ok:
        return None
    ys, xs = np.nonzero(alpha)
    ny, nx = ys + trial.paste_y, xs + trial.paste_x
    grows = alpha[ys, xs] > _native_alpha(old, ny, nx)
    if grows.any() and not _new_white_support(original, ground, protected, ny[grows], nx[grows], rect):
        return None
    return final


def _closed_wrap_room(gray, bubble):
    interior = bubble_shape.bubble_interior(gray, bubble.bubble_box, bubble.text_element.text_box)
    if interior is None:
        return None
    dist = interior[0]
    if (not np.all(np.isfinite(dist)) or not (dist > 0).any()
            or any(edge.any() for edge in (dist[0], dist[-1], dist[:, 0], dist[:, -1]))):
        return None
    return interior


def _replay_wrap_layers(ground, layers):
    image = Image.fromarray(ground)
    for _, _, rendered in layers:
        typeset_qa.composite(image, rendered)
    return image


def _bound_left(word):
    from src.text_wrapping import is_determiner

    return is_determiner(word) or word in {"내", "제", "큰", "전", "첫", "긴", "온", "매"}


def _keeps_front(source, old, new):
    """새로 끊는 줄에서 한 음절 수식어와 네 음절 낱말의 가운데를 피한다."""
    def cuts(text):
        pos = 0
        for line in text.splitlines()[:-1]:
            pos += len("".join(line.split()))
            yield pos

    added = set(cuts(new)) - set(cuts(old))
    offset = 0
    for word in source.split():
        if offset+2 in added and re.fullmatch(r"[가-힣]{4}[.!?…⋯‥！？]*", word):
            return False
        offset += len(word)
        if offset in added and _bound_left(word):
            return False
    return True


def _whole_paragraph(plan, source, widths, width):
    """행수별로 각 어절까지의 누적 폭 편차와 구절 분리 비용이 낮은 경로를 남긴다."""
    from src.phrase_rules import tight_spots

    words = source.split()
    n = len(widths)
    if not (4 <= n <= 6 and 2*n <= len(words) <= 40 and min(widths) < .68*max(widths)):
        return []
    size = plan.font_size
    mean = sum(widths)/n
    old = sum(((w-mean)/size)**2 for w in widths)
    bonds = tight_spots(source)
    offsets = np.cumsum([len(word) for word in words])
    paths = {0: [(0., ())]}
    for row in range(n):
        following = {}
        for start, choices in paths.items():
            for end in range(start+1, len(words)-(n-row-1)+1):
                if (row == n-1) != (end == len(words)):
                    continue
                if end < len(words) and _bound_left(words[end-1]):
                    continue
                line = " ".join(words[start:end])
                span = width(line)
                if span > max(widths)+.35*size:
                    break
                if span < .53*mean:
                    continue
                cost = ((span-mean)/size)**2 + 2*bonds.get(offsets[end-1], 0.)**2
                bucket = following.setdefault(end, [])
                bucket.extend((total+cost, lines+(line,)) for total, lines in choices)
                bucket.sort()
                del bucket[8:]
        paths = following
    result = []
    for _, lines in paths.get(len(words), []):
        if sum(((width(line)-mean)/size)**2 for line in lines) < .8*old:
            result.append("\n".join(lines))
    return result


def _even_rows(plan, source):
    """같은 크기에서 문단 전체의 어절 배치와 끝 두 행의 대안을 차례로 검토한다."""
    from src.text_wrapping import whole_word_rewraps

    rows = plan.text.splitlines()
    if len(rows) < 2 or not all(row.strip() for row in rows) or not source.strip():
        return []
    width = lambda s: measure_line(s, plan.font_path, plan.font_size, plan.style)
    widths = list(map(width, rows))
    choices = [(-1, i, text) for i, text in enumerate(_whole_paragraph(plan, source, widths, width))]
    choices.extend(balanced_tail_wraps(source, plan.text))
    for text in whole_word_rewraps(source, plan.text):
        lines = text.splitlines()
        if len(lines) == len(rows) and count_midword_breaks(source, text) < count_midword_breaks(source, plan.text):
            i = next(i for i, line in enumerate(lines) if line != rows[i])
            choices.append((0, i, text))
    if widths[-1] < widths[-2] * .48 and " " in rows[-2]:
        left, word = rows[-2].rsplit(" ", 1)
        choices.append((2, len(rows) - 2, "\n".join([*rows[:-2], left, word + " " + rows[-1]])))
    ranked = []
    for mode, at, text in dict.fromkeys(choices):
        trial = replace(plan, text=text, line_join=None)
        if (not _keeps_front(source, plan.text, text) or not typeset_qa.is_safe_alternative(plan, trial, source)
                or worsens_phrasing(source, plan.text, text)
                or count_inside_breaks(source, text) > count_inside_breaks(source, plan.text)):
            continue
        if mode == -1:
            ranked.append(((mode, at, 0), trial))
            continue
        a, b = map(width, text.splitlines()[at:at + 2])
        c, d = widths[at:at + 2]
        if (max(a, b) > max(widths) + .65 * plan.font_size or min(a, b) < .45 * max(a, b)
                or mode == 2 and abs(a - b) >= abs(c - d)):
            continue
        ranked.append(((mode, abs(a - b), max(a, b)), trial))
    return [(trial, "paragraph_rows" if key[0] < 0 else "even_rows")
            for key, trial in sorted(ranked, key=lambda z: z[0])[:6]]


def _wider_rows(old, source, ctx, gray, protected):
    """좁은 세로 칸 양옆에서 선과 그림 앞까지만 늘리고 가로 행수를 줄인다."""
    from itertools import combinations
    from src.text_wrapping import is_layout_equivalent

    plan = old.plan
    size = plan.font_size
    x, y, r, b = ctx.safe_rect
    if (b-y < 3*(r-x) or r-x > 3.2*size or plan.text.count("\n") < 4
            or count_midword_breaks(source, plan.text) < 2 or max(plan.style.color[:3]) > 64
            or not re.fullmatch(r"[가-힣 .!?…⋯]+", source)):
        return
    # 칸선을 지나 반대편 여백을 쓰지 않는다. 망점 위의 진한 획과 보호 영역은 따로 막는다.
    reach = round(.55*size)
    l, end = x, r
    for col in range(x-1, max(-1, x-reach-1), -1):
        if np.mean(gray[y:b, col] < 80) > .1 or protected[y:b, col].any():
            break
        l = col
    for col in range(r, min(r+reach, gray.shape[1])):
        if np.mean(gray[y:b, col] < 80) > .1 or protected[y:b, col].any():
            break
        end = col+1
    if end-l <= r-x:
        return
    room = replace(ctx, safe_rect=(l, y, end, b))
    before = _dark_counts(old, gray)
    patch = gray[y:b, l:end]
    forbidden = (patch < 55).astype(np.uint8) | protected[y:b, l:end]
    forbidden[:, :x-l] |= patch[:, :x-l] < 100
    forbidden[:, r-l:] |= patch[:, r-l:] < 100
    # 어절 경계 또는 이미 나뉘어 있던 경계만 써서 외톨이 행을 합친다.
    compact = "".join(source.split())
    natural = set(np.cumsum([len(w) for w in source.split()])[:-1])
    cuts = sorted(natural | set(np.cumsum([len("".join(w.split())) for w in plan.text.splitlines()])[:-1]))
    if len(cuts) > 10:
        return
    choices = []
    for n in range(2, len(plan.text.splitlines())-2):
        for selected in combinations(cuts, n):
            text = "".join(("\n" if i in selected else " " if i in natural else "")+c
                           for i, c in enumerate(compact))
            lengths = [len(re.sub(r"\.{3,}", "…", s.replace(" ", ""))) for s in text.splitlines()]
            if (min(lengths) < 2 or not is_layout_equivalent(source, text)
                    or count_midword_breaks(source, text) >= count_midword_breaks(source, plan.text)
                    or not _keeps_front(source, plan.text, text) or worsens_line_breaks(source, plan.text, text)
                    or worsens_phrasing(source, plan.text, text)):
                continue
            choices.append((count_midword_breaks(source, text), max(lengths), text))
    for px in range(size, max(config.MIN_READABLE_TEXT_SIZE, policy_floor_size(size))-1, -1):
        for ratio in (1., .9, .8, .76, .74, .72):
            style = replace(plan.style, horizontal_scale=plan.style.horizontal_scale*ratio)
            for _, _, text in sorted(choices):
                if max(measure_line(line, plan.font_path, px, style) for line in text.splitlines()) > end-l:
                    continue
                option = replace(plan, text=text, anchor="mm", align="center", center_x=(l+end)/2,
                                 center_y=(y+b)/2, font_size=px, style=style, line_join=None)
                yield option, room, forbidden, before


def _dark_counts(layer, gray):
    alpha = np.asarray(layer.layer.getchannel("A"))
    y, x = np.nonzero((alpha > 0) & (np.asarray(layer.layer.convert("L")) < 100))
    yy, xx = y + layer.paste_y, x + layer.paste_x
    valid = (yy >= 0) & (xx >= 0) & (yy < gray.shape[0]) & (xx < gray.shape[1])
    dark = gray[yy[valid], xx[valid]] < 100
    return int(dark.sum()), int((dark & (alpha[y[valid], x[valid]] >= 24)).sum())


def _fit_even_rows(old, plan, ctx, protected, gray):
    trial = typeset_qa.render_plan(plan)
    if trial.ink_bbox is None:
        return
    mask = np.asarray(trial.layer.getchannel("A")) > 0
    full = replace(trial, ink_mask=mask, ink_offset=(0, 0), fit_mask=None)
    before = _dark_counts(old, gray)
    reach = round(plan.font_size * .32)
    shifts = sorted(((x, y) for x in range(-reach, reach+1) for y in range(-reach, reach+1)),
                    key=lambda p: p[0]**2 + p[1]**2)
    for shift in shifts:
        if not typeset_qa.evaluate(typeset_qa.moved(full, shift), ctx).ok:
            continue
        placed = typeset_qa.moved(trial, shift)
        if touches(placed, ctx.occupied) or _protected_ink_changes(old, placed, protected):
            continue
        if any(a > b for a, b in zip(_dark_counts(placed, gray), before)):
            continue
        return placed




def _place_wider(old, option, room, forbidden, before, gray, protected):
    """옅은 알파도 포함한 실제 획으로 빈 곳을 찾고 두 농도에서 다시 확인한다."""
    with center_native_ellipsis():
        trial = typeset_qa.render_plan(option)
    if not trial.ink_bbox:
        return
    alpha = np.asarray(trial.layer.getchannel("A"))
    l, t, r, b = trial.layer.getchannel("A").getbbox()
    local = alpha[t:b, l:r] > 0
    if any(a > z for a, z in zip(local.shape, forbidden.shape)):
        return
    x, y, end, bottom = room.safe_rect
    cost = cv2.matchTemplate(forbidden, local.astype(np.uint8), cv2.TM_CCORR)
    ink = local & (np.asarray(trial.layer.convert("L"))[t:b, l:r] < 100)
    dark = (gray[y:bottom, x:end] < 100).astype(np.uint8)
    count = cv2.matchTemplate(dark, ink.astype(np.uint8), cv2.TM_CCORR)
    rows, cols = np.nonzero((cost < .5) & (count < before[0]+.5))
    dist = (cols+(r-l)/2+x-option.center_x)**2 + (rows+(b-t)/2+y-option.center_y)**2
    for i in np.argsort(dist)[:32]:
        u, v = int(cols[i]), int(rows[i])
        if forbidden[v:v+b-t, u:u+r-l][local].any():
            continue
        placed = typeset_qa.moved(trial, (x+u-l-trial.paste_x, y+v-t-trial.paste_y))
        full = replace(placed, ink_mask=alpha > 0, ink_offset=(0, 0), fit_mask=None)
        if (typeset_qa.evaluate(full, room).ok and not touches(placed, room.occupied)
                and not _protected_ink_changes(old, placed, protected)
                and all(a <= z for a, z in zip(_dark_counts(placed, gray), before))):
            return placed


def _approve_marks(old, trial, ctx, gray, protected):
    """줄과 글자 칸은 그대로 두고, 점이 새로 덮는 바탕의 명암과 보호 영역을 확인한다."""
    if (trial.ink_bbox is None or trial.bbox != old.bbox or trial.layer.size != old.layer.size
            or (trial.paste_x, trial.paste_y) != (old.paste_x, old.paste_y)
            or touches(trial, ctx.occupied) or _protected_ink_changes(old, trial, protected)):
        return
    pixels = np.asarray(trial.layer)
    previous = np.asarray(old.layer)
    if np.array_equal(pixels, previous):
        return
    alpha = pixels[:, :, 3]
    full = replace(trial, ink_mask=alpha > 0, ink_offset=(0, 0), fit_mask=None)
    # 글자 배치가 고정돼 있으므로 새 점만 상자 안에 있는지 본다. 기존 내어쓰기는 그대로 둔다.
    if not typeset_qa.evaluate(full, replace(ctx, safe_rect=None, interior=None)).ok:
        return
    ny, nx = np.nonzero(alpha > previous[:, :, 3])
    if not len(nx):
        return
    xx, yy = nx+trial.paste_x, ny+trial.paste_y
    x, y, r, b = ctx.safe_rect
    if xx.min() < x or yy.min() < y or xx.max() >= r or yy.max() >= b:
        return
    paper = gray[yy, xx]
    if min(trial.plan.style.color[:3]) > 200:
        if paper.max() > 150:
            return
    elif paper.min() < 140:
        return
    if any(a > z for a, z in zip(_dark_counts(trial, gray), _dark_counts(old, gray))):
        return
    return trial



def balance_final_ink(ground, image, report, drawn):
    """이웃 배치를 마친 뒤 줄 균형과 말줄임표 후보의 실제 획을 다시 검사한다."""
    page = report.page
    original = page.image_rgb
    if (original is None or original.shape != ground.shape or original.dtype != np.uint8
            or ground.dtype != np.uint8 or ground.ndim != 3 or ground.shape[2] != 3):
        return image
    rows = {(row.kind, row.index): row for row in report.elements}
    width, height = image.size
    if (width, height) != (ground.shape[1], ground.shape[0]):
        return image
    result = list(drawn)
    original_image = np.asarray(image)
    line_keys = page.line_numbers()
    protected = None
    gray = None
    accepted = False
    for at, (kind, index, initial) in enumerate(drawn):
        bubble = page.speech_bubbles[index] if kind == "bubble" else None
        element = bubble.text_element if bubble is not None else page.freeform_texts[index]
        row = rows.get((kind, index))
        plan = initial.plan
        if (row is None or not row.final.ok or initial.layer is None or initial.ink_bbox is None
                or plan.opening or plan.lead_offset != (0, 0)
                or element.user_edited or not rewrap_allowed(element) or element.line_box
                or element.bounded_piece or line_keys.get(id(element)) in report.pieces
                or plan.style.hollow_body or plan.style.outer_color is not None or plan.style.item_colors):
            continue
        current = initial
        source = element.translated_text or ""
        can_wrap = not plan.vertical and not plan.angle and "\n" in plan.text and "\n" not in source
        wraps = balanced_tail_wraps(source, plan.text) if bubble and can_wrap else ()
        punct = bool(_FINAL_ELLIPSIS.search(plan.text))
        if not can_wrap and not punct:
            continue
        rect = tuple(int(round(v)) for v in (bubble.bubble_box if bubble is not None else element.text_box))
        if not (0 <= rect[0] < rect[2] <= width and 0 <= rect[1] < rect[3] <= height):
            continue
        if protected is None:
            protected = np.zeros(ground.shape[:2], dtype=np.uint8)
            for x, y, r, b in (*page.label_boxes, *page.panel_boxes, *page.untouched_boxes,
                               *(box for _, box in page.erase_guard_holds)):
                x, y = max(0, int(x)), max(0, int(y))
                r, b = min(width, int(np.ceil(r))), min(height, int(np.ceil(b)))
                if r > x and b > y:
                    protected[y:b, x:r] = 1
            for polygon in page.protected_polygons:
                cv2.fillConvexPoly(protected, np.asarray(polygon, np.int32), 1)
        others = tuple(layer for k, (_, _, layer) in enumerate(result) if k != at)
        interior = None
        if gray is None:
            gray = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY)
        if bubble is not None:
            interior = _closed_wrap_room(gray, bubble)
        ctx = typeset_qa.QAContext(image.size, rect, occupied=others, interior=interior,
                                   interior_margin_ratio=OUTLINE_MARGIN_RATIO if bubble else 0.,
                                   full_ink=True)
        applied, final = [], row.final
        renders = 0
        if wraps and interior is not None:
            get_width = lambda line: measure_line(line, plan.font_path, plan.font_size, plan.style)
            ranked = sorted({rank for choice in wraps
                             if (rank := _balance_rank(source, plan.text, choice, get_width)) is not None})
            for _, _, _, _, text in ranked[:typeset_qa.MAX_SOFT_ALTERNATIVES]:
                changed = replace(plan, text=text, line_join=None)
                if not typeset_qa.is_safe_alternative(plan, changed, source):
                    continue
                trial = typeset_qa.render_plan(changed)
                renders += 1
                measured = _approve_final_ink(current, trial, ctx, original, ground, protected, rect)
                if measured is not None:
                    current, final = trial, measured
                    applied.append("balanced_tail")
                    break
        if punct and not plan.vertical and not plan.angle:
            with center_native_ellipsis():
                trial = typeset_qa.render_plan(current.plan)
            renders += 1
            if (trial.layer is not None and trial.paste_x == current.paste_x and trial.paste_y == current.paste_y
                    and trial.layer.size == current.layer.size and trial.layer.tobytes() != current.layer.tobytes()):
                measured = _approve_final_ink(current, trial, ctx, original, ground, protected, rect)
                if measured is not None and all(a <= b for a, b in zip(_dark_counts(trial, gray),
                                                                        _dark_counts(current, gray))):
                    current, final = trial, measured
                    applied.append("center_native_ellipsis")
        if can_wrap and not applied and bubble:
            options = _even_rows(plan, source)
            if options:
                paper = 255 - gray if min(plan.style.color[:3]) > 200 else gray
                room = bubble_shape.bubble_interior(paper, rect, element.text_box)
                if room is not None:
                    ctx = replace(ctx, interior=room)
                    for option, method in options:
                        trial = _fit_even_rows(current, option, ctx, protected, gray)
                        renders += 1
                        if trial is not None:
                            current, final = trial, typeset_qa.evaluate(trial, ctx)
                            applied.append(method)
                            break
        if can_wrap and not applied and not bubble:
            for option, room, forbidden, before in _wider_rows(initial, source, ctx, gray, protected):
                trial = _place_wider(initial, option, room, forbidden, before, gray, protected)
                renders += 1
                if trial is not None:
                    current, final = trial, typeset_qa.evaluate(trial, room)
                    applied.append("wider_rows")
                    break
        if (punct and "center_native_ellipsis" not in applied and "wider_rows" not in applied
                and not (element.look or {}).get("letter_role")):
            with center_native_ellipsis():
                trial = typeset_qa.render_plan(current.plan)
            renders += 1
            if _approve_marks(current, trial, ctx, gray, protected):
                measured = typeset_qa.evaluate(trial, ctx)
                if measured.ok:
                    current, final = trial, measured
                    applied.append("center_marks")
        if applied:
            # 후단 보정에 배경만 바꾼 단계가 있으면 레이어 재합성으로 갈아끼우지 않는다.
            if not accepted and not np.array_equal(np.asarray(_replay_wrap_layers(ground, drawn)), original_image):
                return image
            result[at] = kind, index, current
            row.plan_after, row.final = current.plan, final
            row.strategy = "+".join(([] if row.strategy == "none" else [row.strategy]) + applied)
            row.renders += renders
            accepted = True
    if not accepted:
        return image
    replayed = _replay_wrap_layers(ground, result)
    drawn[:] = result
    return replayed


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
