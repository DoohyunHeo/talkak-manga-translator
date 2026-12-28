"""식자 일감을 검수해 확정한다 — 검수가 고를 대안(줄바꿈·크기·자리)을 만들고 결과를 보고서에 적는다."""
from dataclasses import replace
from itertools import combinations
import math
import re

import cv2
import numpy as np
from PIL import Image

from src import bubble_shape, config, phrase_rules, typeset_qa
from src.alpha_contact import (
    dark_background_ink_counts as _dark_background_ink_counts,
    dark_background_ink_counts_at as _dark_background_ink_counts_at,
    touches,
)
from src.break_marks import tight_boundaries
from src.fit_boundaries import (
    breaks_at as _breaks_at, close_pair_offsets, count_glued_breaks, count_phrase_joins, count_single_word_breaks,
    glued_boundaries, guarded_cuts, tight_break_weight, worsens_breaks, PLACING, READING, REFLOW,
)
from src.text_fitting import (
    GLUED_BREAK_PENALTY, PHRASE_JOIN_PENALTY, SHORT_RUN_CHARS, SHORT_RUN_PENALTY, TIGHT_BREAK_PENALTY, keeps_name_whole,
    policy_floor_size,
)
from src.typeset_qa import replay_ordered_layers as _replay_ordered_layers
from src.text_layout import (
    horizontal_wrap_alternatives, kinder_wrap_alternatives, orphan_free_wrap_alternatives,
    place_freeform_plan, rewrap_horizontal_at_size, ruins_word, stands_upright,
)
from src.text_wrapping import (
    attached_seam_offsets, balanced_tail_wraps, count_inside_breaks, count_midword_breaks, pause_offsets,
    wrap_text_seams,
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


def _place_freeform_variant(job: TextJob, text, size, vertical):
    return follow_rim(place_freeform_plan(
        job.element, job.geometry, text, size, vertical,
        job.font_path, job.style, list(job.occupied_rects), job.img_size,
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
            _place_freeform_variant(job, text, plan.font_size, False)
            for text in texts if text != plan.text
        )
    return build


def _freeform_size_variants(job: TextJob):
    def build(plan):
        for size in _size_steps(plan.font_size, policy_floor_size(job.element.font_size)):
            if plan.vertical:
                yield _place_freeform_variant(job, plan.text, size, True)
            elif not rewrap_allowed(job.element):
                yield _place_freeform_variant(job, plan.text, size, False)
            else:
                wrapped, _ = rewrap_horizontal_at_size(
                    job.element, job.geometry.target_width, job.geometry.target_height,
                    job.font_path, job.style, size, in_bubble=False,
                )
                yield _place_freeform_variant(job, wrapped, size, False)
    return build


def _freeform_soft_variants(job: TextJob):
    def build(plan):
        if plan.vertical or not rewrap_allowed(job.element):
            return []
        return (_place_freeform_variant(job, text, size, False)
                for text, size in _soft_picks(job, plan, in_bubble=False))
    return build


_FINAL_ELLIPSIS = re.compile(r"(?<![.\d])\.{3,}(?![.\d])|(?<!・)・{3}(?!・)|[⋯…‥]")


def _balance_rank(source, before, choice, widths):
    """동일 행수·글씨 크기에서 실제 두 행 폭이 더 고른 선택만 고른다."""
    mode, at, trial = choice
    if worsens_breaks(source, before, trial, REFLOW):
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
    return _replay_ordered_layers(ground, layers, lambda value: Image.fromarray(value),
                                  lambda image, item: typeset_qa.composite(image, item))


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
    front = guarded_cuts(source)
    paths = {0: [(0., ())]}
    for row in range(n):
        following = {}
        for start, choices in paths.items():
            for end in range(start+1, len(words)-(n-row-1)+1):
                if (row == n-1) != (end == len(words)):
                    continue
                if end < len(words) and offsets[end-1] in front:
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


_PAUSE_ROWS = 3     # 부호 뒤에서 줄을 바꾼 배치의 순번 — 갈린 낱말과 짧은 끝 줄을 고치는 배치를 먼저 본다
# 그 배치가 글 덩어리의 폭과, 두 줄의 길이 차이를 늘려도 되는 정도 (글자 크기에 대한 배수) — 길이 차이는 한 글자 어절이
# 다음 줄로 내려가는 만큼까지
_PAUSE_WIDTH_SLACK = 0.75
_PAUSE_BALANCE_SLACK = 2.5


def _even_rows(plan, source):
    """같은 크기에서 문단 전체의 어절 배치와 끝 두 행의 대안, 부호 뒤에서 줄을 바꾼 배치를 차례로 검토한다."""
    from src.text_wrapping import pause_rewraps, whole_word_rewraps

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
    choices.extend((_PAUSE_ROWS, i, text) for i, text in pause_rewraps(source, plan.text))
    ranked = []
    for mode, at, text in dict.fromkeys(choices):
        trial = replace(plan, text=text, line_join=None)
        if not typeset_qa.is_safe_alternative(plan, trial, source, REFLOW):
            continue
        if mode == -1:
            ranked.append(((mode, at, 0), trial))
            continue
        a, b = map(width, text.splitlines()[at:at + 2])
        c, d = widths[at:at + 2]
        if mode == _PAUSE_ROWS:
            if (max(a, b) <= max(widths) + _PAUSE_WIDTH_SLACK * plan.font_size
                    and abs(a - b) <= abs(c - d) + _PAUSE_BALANCE_SLACK * plan.font_size):
                ranked.append(((mode, abs(a - b), max(a, b)), trial))
            continue
        if (max(a, b) > max(widths) + .65 * plan.font_size or min(a, b) < .45 * max(a, b)
                or mode == 2 and abs(a - b) >= abs(c - d)):
            continue
        ranked.append(((mode, abs(a - b), max(a, b)), trial))
    return [(trial, "paragraph_rows" if key[0] < 0 else "pause_rows" if key[0] == _PAUSE_ROWS else "even_rows")
            for key, trial in sorted(ranked, key=lambda z: z[0])[:6]]


_WHOLE_WORDS_MAX_CUTS = 12     # 이보다 줄을 바꿀 수 있는 자리가 많은 긴 글은 보지 않는다
_WHOLE_WORDS_MIN_SCALE = 0.9   # 갈린 낱말을 붙이려고 글자를 줄이는 한도
_WHOLE_WORDS_TAIL_SCALE = 0.95 # 띄어 써도 되는 보조용언 앞에서만 갈린 말을 붙이려고 글자를 줄이는 한도
_WHOLE_WORDS_DEEP_SCALE = 0.8  # 형태소 한가운데가 갈려 뜻이 끊긴 낱말을 붙일 때의 한도 — 원문 크기의 정책 하한도 지킨다
_WHOLE_WORDS_TRIALS = 6        # 크기마다 그려 볼 배치 수


def _row_cuts(source, text):
    """공백을 뺀 글자 수로 센 자리 (띄어쓴 곳, 낱말을 가르지 않고 줄을 바꿀 수 있는 곳, 지금 줄이 바뀐 곳). 겹말의 가운데와
    문장 부호 뒤에서 새 말이 시작하는 곳에서도 바꾼다."""
    words = source.split()
    ends = np.cumsum([len(word) for word in words]).tolist()
    spaces = set(ends[:-1])
    twins = {end - len(word) + len(twin.group(1)) for word, end in zip(words, ends)
             if (twin := re.match(r"([가-힣]{2,})\1(?![가-힣])", word))}
    now = set(np.cumsum([len("".join(row.split())) for row in text.splitlines()]).tolist()[:-1])
    return spaces, spaces | twins | pause_offsets(source), now


def _room_in_page(room, size):
    """안쪽 거리 지도에서 쪽 가장자리도 말풍선 테두리로 친다 — 쪽 밖으로 이어진 말풍선에서 글이 가장자리에 붙지 않게 한다."""
    dist, x0, y0 = room
    across, down = (np.arange(n) + at for n, at in ((dist.shape[1], x0), (dist.shape[0], y0)))
    edge = np.minimum(np.minimum(down + 1, size[1] - down)[:, None], np.minimum(across + 1, size[0] - across)[None])
    return np.minimum(dist, edge), x0, y0


def _seam_cuts(source):
    """공백을 뺀 글자 수로 센, 낱말 안에서 갈라도 읽히는 자리와 갈리면 뜻이 끊기는 자리. 반으로 가른 이름과 같은 음절을 길게 끈
    소리는 갈려도 뜻이 끊기지 않는다."""
    compact = "".join(source.split())
    seams = {len("".join(source[:at].split()))
             for at in (*phrase_rules.morph_seams(source), *phrase_rules.particle_seams(source))}
    rows = {at: f"{compact[:at]}\n{compact[at:]}" for at in range(1, len(compact))}
    return seams, {at for at, text in rows.items() if at not in seams and compact[at - 1] != compact[at]
                   and count_inside_breaks(source, text) and count_midword_breaks(source, text, True)}


def _lone_rows(text):
    """둘째 줄부터 한 글자만 남은 줄의 수."""
    return sum(len(re.findall(r"[가-힣]", row)) == 1 for row in text.splitlines()[1:])


def _whole_words(plan, source, across, floor, kept=None):
    """줄 사이에서 갈린 낱말을 한 줄에 붙인 배치를 나은 것부터 낸다. across는 말풍선에서 가장 넓은 곳의 폭.

    줄은 낱말을 가르지 않는 곳과 이미 끊겨 있던 곳에서만 바꾸고 줄 수는 하나까지만 다르게 한다. 지금 크기로 들어가지 않으면
    글자를 조금 줄인다. 붙일 수 없으면 형태소 한가운데 대신 갈라도 읽히는 자리로 옮기고, 그것도 안 되면 floor까지 더 줄인다.
    반으로 가른 이름은 더 줄이지 않는다. kept는 키우느라 낱말을 가른 글의 키우기 전 (줄바꿈한 글, 크기) — 그 줄바꿈도 보고,
    붙일 때 그 크기까지 줄인다."""
    spaces, whole, now = _row_cuts(source, plan.text)
    seams, torn = _seam_cuts(source)
    cuts, compact = sorted(whole | now), "".join(source.split())
    if len(cuts) > _WHOLE_WORDS_MAX_CUTS:
        return
    if len(whole | now | seams) <= _WHOLE_WORDS_MAX_CUTS:
        cuts = sorted(whole | now | seams)
    before, deep = (count_midword_breaks(source, plan.text), len(now - whole)), len(now & torn)
    aids = attached_seam_offsets(source)
    options, joined = [], []
    for count in range(max(0, len(now) - 1), len(now) + 2):
        for chosen in map(set, combinations(cuts, count)):
            text = "".join(("\n" if i in chosen else " " if i in spaces else "") + char for i, char in enumerate(compact))
            broken = count_midword_breaks(source, text), len(chosen - whole)
            if (broken <= before and broken[1] <= before[1] and _lone_rows(text) <= _lone_rows(plan.text)
                    and (broken < before or len(chosen & torn) < deep)
                    and len(chosen & torn) <= deep
                    and typeset_qa.is_safe_alternative(plan, replace(plan, text=text, line_join=None), source, REFLOW)):
                options.append(((len(chosen & torn), *broken), len(chosen ^ now), text))
                if broken[1] < before[1] and now - chosen - whole - aids:
                    joined.append(options[-1])
    split = [option for option in options if option[0][1] < before[0]]
    mended = [option for option in options if option[0][0] < deep]
    least = max(floor, round(plan.font_size * _WHOLE_WORDS_DEEP_SCALE))
    bit, tail = (round(plan.font_size * scale) for scale in (_WHOLE_WORDS_MIN_SCALE, _WHOLE_WORDS_TAIL_SCALE))
    near = max(bit, min(floor, tail))
    if kept:
        near, cut = min(near, kept[1]), _row_cuts(source, kept[0])[2]
        if all(text != kept[0] for *_, text in joined):
            broken = len(cut & torn), count_midword_breaks(source, kept[0]), len(cut - whole)
            joined.append((broken, len(cut ^ now), kept[0]))
    for group, low in ((split, bit), (joined, near), (options, tail), (mended, least)):
        for size in range(plan.font_size, low - 1, -1):
            ranked = []
            for broken, moved, text in group:
                widest = max(measure_line(line, plan.font_path, size, plan.style) for line in text.splitlines())
                if widest < across:
                    ranked.append((broken, moved, widest, text))
            for *_, text in sorted(ranked)[:_WHOLE_WORDS_TRIALS]:
                yield replace(plan, text=text, font_size=size, line_join=None)


def _wider_rows(old, source, ctx, gray, protected):
    """좁은 세로 칸 양옆에서 선과 그림 앞까지만 늘리고 가로 행수를 줄인다. 늘릴 자리가 없으면 그 칸 안에서 글자 폭과 크기를
    줄여 갈린 낱말을 붙인다."""
    from src.text_wrapping import is_layout_equivalent

    plan = old.plan
    size = plan.font_size
    x, y, r, b = ctx.safe_rect
    if (b-y < 2*(r-x) or r-x > 3.2*size or plan.text.count("\n") < 4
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
                    or worsens_breaks(source, plan.text, text, REFLOW)):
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


_PHRASE_MAX_CUTS = 12     # 이보다 줄을 바꿀 수 있는 자리가 많은 긴 글은 보지 않는다
_PHRASE_MIN_BOND = 0.35   # 갈린 자리의 세기가 이보다 약하면 그대로 둔다 — 꾸밈절과 뒷말, 주어·목적어와 서술어 사이
_PHRASE_MIN_GAIN = 5.0    # 줄 수가 달라지거나 글이 넓어지려면 읽기 벌점이 이만큼은 줄어야 한다
_PHRASE_MARGIN = 0.3      # 다시 나눈 글과 말풍선 테두리 사이에 둘 거리 ÷ 글자 크기
_PHRASE_TRIALS = 6        # 그려 볼 배치 수


def _reading_cost(source, text):
    """줄바꿈이 읽기를 해치는 정도 — 줄을 고를 때(text_fitting)의 벌점에서 크기와 폭에 매인 것을 뺀 값."""
    rows = [len("".join(row.split())) for row in text.splitlines()]
    short = sum(max(pair) <= SHORT_RUN_CHARS for pair in zip(rows, rows[1:])) if len(rows) >= 3 else 0
    return (tight_break_weight(source, text) * TIGHT_BREAK_PENALTY + count_phrase_joins(text) * PHRASE_JOIN_PENALTY
            + (count_glued_breaks(source, text) + count_single_word_breaks(source, text)) * GLUED_BREAK_PENALTY
            + short * SHORT_RUN_PENALTY)


def _joined_phrases(plan, source):
    """같은 크기에서 붙여 읽는 말을 덜 가르는 배치와 그 폭을 나은 것부터 낸다.

    줄은 띄어쓴 곳과 이미 끊겨 있던 곳에서만 바꾸고 줄 수는 하나까지만 다르게 한다. 새로 끊는 곳은 느슨한 자리여야
    한다. 줄 수가 같고 더 넓어지지 않는 배치는 조금만 나아도 낸다."""
    from itertools import combinations

    ends = np.cumsum([len(word) for word in source.split()]).tolist()[:-1]
    now = set(np.cumsum([len("".join(row.split())) for row in plan.text.splitlines()]).tolist()[:-1])
    cuts, compact = sorted(now.union(ends)), "".join(source.split())
    bonds = tight_boundaries(source)
    if len(cuts) > _PHRASE_MAX_CUTS or max((bonds.get(at, 0.) for at in now), default=0.) < _PHRASE_MIN_BOND:
        return []

    def measured(text):
        return [measure_line(row, plan.font_path, plan.font_size, plan.style) for row in text.splitlines()]

    before, widest, ranked = _reading_cost(source, plan.text), max(measured(plan.text)), []
    for count in range(len(now) - 1, len(now) + 2):
        for chosen in map(set, combinations(cuts, count)):
            if (max((bonds.get(at, 0.) for at in now - chosen), default=0.) < _PHRASE_MIN_BOND
                    or any(bonds.get(at, 0.) >= _PHRASE_MIN_BOND for at in chosen - now)):
                continue
            text = "".join(("\n" if at in chosen else " " if at in ends else "") + char for at, char in enumerate(compact))
            cost = _reading_cost(source, text)
            gain = round(before - cost, 6)
            if gain <= 0:
                continue
            widths = measured(text)
            if gain < _PHRASE_MIN_GAIN and (count != len(now) or max(widths) > widest):
                continue
            trial = replace(plan, text=text, line_join=None)
            if typeset_qa.is_safe_alternative(plan, trial, source, REFLOW):
                ranked.append((cost + 2 * np.std(widths) / plan.font_size, text, trial, max(widths)))
    return [option[2:] for option in sorted(ranked, key=lambda option: option[:2])]


_PAIR_MIN_SCALE = 0.9     # 갈린 부정 부사와 호칭을 붙이려고 글자를 줄이는 한도


def _joined_pairs(plan, source, across, floor):
    """줄 사이에서 갈린 부정 부사와 뒷말('안 / 돼'), 이름과 한 글자 호칭을 한 줄에 붙인 배치를 큰 크기부터 낸다. across는
    말풍선에서 가장 넓은 곳의 폭.

    줄은 낱말을 가르지 않는 곳과 이미 끊겨 있던 곳에서만 바꾸고, 새로 끊는 곳은 붙여 읽는 자리가 아니어야 한다. 줄 수는
    하나까지만 다르게 하고 한 글자 줄은 늘리지 않는다."""
    pairs = close_pair_offsets(source)
    spaces, whole, now = _row_cuts(source, plan.text)
    if not now & pairs:
        return
    bonds, glued, compact = tight_boundaries(source), glued_boundaries(source), "".join(source.split())
    cuts = sorted(now | {at for at in whole if at not in glued and bonds.get(at, 0.) < _PHRASE_MIN_BOND})
    if len(cuts) > _PHRASE_MAX_CUTS:
        return
    lone = lambda text: sum(sum(map(str.isalnum, row)) <= 1 for row in text.splitlines())
    options = []
    for count in range(max(0, len(now) - 1), len(now) + 2):
        for chosen in map(set, combinations(cuts, count)):
            if len(chosen & pairs) >= len(now & pairs):
                continue
            text = "".join(("\n" if at in chosen else " " if at in spaces else "") + char for at, char in enumerate(compact))
            if (lone(text) <= lone(plan.text)
                    and typeset_qa.is_safe_alternative(plan, replace(plan, text=text, line_join=None), source, REFLOW)):
                options.append((_reading_cost(source, text), text))
    least = max(floor, math.ceil(plan.font_size * _PAIR_MIN_SCALE))
    for size in range(plan.font_size, least - 1, -1):
        ranked = []
        for cost, text in options:
            widths = [measure_line(row, plan.font_path, size, plan.style) for row in text.splitlines()]
            if max(widths) < across:
                ranked.append((cost + 2 * np.std(widths) / size, text))
        for _, text in sorted(ranked)[:_PHRASE_TRIALS]:
            yield replace(plan, text=text, font_size=size, line_join=None)


def _dark_counts_at(alpha, y, x, paste_x, paste_y, gray):
    return _dark_background_ink_counts_at(alpha, y, x, paste_x, paste_y, gray)


def _dark_counts(layer, gray):
    return _dark_background_ink_counts(layer, gray)


def _fit_even_rows(old, plan, ctx, protected, gray, lift=False):
    """plan을 조금씩 옮겨 가며 검수와 선을 모두 통과하는 가장 가까운 자리에 놓는다. 없으면 None. lift=True면 줄 수가 줄어
    낮아진 만큼, 첫 줄이나 끝줄이 제자리에 남는 데까지 위아래로 더 옮겨 본다."""
    trial = typeset_qa.render_plan(plan)
    if trial.ink_bbox is None:
        return
    alpha = np.asarray(trial.layer.getchannel("A"))
    mask = alpha > 0
    before = _dark_counts(old, gray)
    reach = tall = round(plan.font_size * .32)
    if lift and old.ink_bbox:
        tall += max(0, (old.ink_bbox[3] - old.ink_bbox[1]) - (trial.ink_bbox[3] - trial.ink_bbox[1])) // 2
    dark_ink = None
    # 자리마다 그림을 옮겨 검수하지 않고, 놓을 수 없는 자리의 지도를 한 번 만들어 글자 모양과 겹치는지만 본다.
    x1, y1, x2, y2 = trial.layer.getchannel("A").getbbox()
    ink = mask[y1:y2, x1:x2]
    left, top = trial.paste_x + x1 - reach, trial.paste_y + y1 - tall
    blocked = typeset_qa.blocked_map(ctx, (left, top, left + x2 - x1 + 2 * reach, top + y2 - y1 + 2 * tall), plan.font_size)
    overlap = cv2.matchTemplate(blocked.astype(np.uint8), ink.astype(np.uint8), cv2.TM_CCORR)
    rows, cols = np.nonzero(overlap < .5)
    for at in np.lexsort((rows, cols, (cols - reach) ** 2 + (rows - tall) ** 2)):  # 가까운 자리부터
        x, y = int(cols[at]), int(rows[at])
        if (blocked[y:y + y2 - y1, x:x + x2 - x1] & ink).any():
            continue
        placed = typeset_qa.moved(trial, (x - reach, y - tall))
        if touches(placed, ctx.occupied) or _protected_ink_changes(old, placed, protected):
            continue
        if dark_ink is None:  # 정수만큼 옮겨도 렌더링한 레이어 자체는 바뀌지 않는다.
            dark_ink = np.nonzero(mask & (np.asarray(trial.layer.convert("L")) < 100))
        y, x = dark_ink
        count = _dark_counts_at(alpha, y, x, placed.paste_x, placed.paste_y, gray)
        if any(a > b for a, b in zip(count, before)):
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



def balance_final_ink(ground, image, report, drawn, whole_words=None):
    """이웃 배치를 마친 뒤 줄 균형과 말줄임표 후보의 실제 획을 다시 검사한다. whole_words는 키우느라 낱말을 가른 말풍선의
    {번호: 키우기 전 (줄바꿈한 글, 크기)}."""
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
        if (row is None or initial.layer is None or initial.ink_bbox is None
                or plan.opening or plan.lead_offset != (0, 0)
                or element.user_edited or not rewrap_allowed(element) or element.line_box
                or element.bounded_piece or line_keys.get(id(element)) in report.pieces
                or plan.style.hollow_body or plan.style.outer_color is not None or plan.style.item_colors):
            continue
        current = initial
        source = element.translated_text or ""
        can_wrap = not plan.vertical and not plan.angle and "\n" in plan.text and "\n" not in source
        _, whole, now = _row_cuts(source, plan.text)
        split_word = can_wrap and bubble is not None and bool(now - whole)
        # 검사를 통과하지 못한 글은 갈린 낱말을 붙이면서 검사도 통과하는 배치로만 바꾼다
        if not row.final.ok and not split_word:
            continue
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
        if wraps and interior is not None and final.ok:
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
        if split_word and not applied:
            paper = 255 - gray if min(plan.style.color[:3]) > 200 else gray
            room = bubble_shape.bubble_interior(paper, rect, element.text_box)
            across = np.ptp(np.flatnonzero(room[0].max(axis=0) > 0)) if room is not None else 0
            inside = replace(ctx, interior=_room_in_page(room, image.size)) if across else ctx
            for option in _whole_words(plan, source, across, policy_floor_size(element.font_size or plan.font_size),
                                       (whole_words or {}).get(index)):
                lift = (_lone_rows(option.text) < _lone_rows(plan.text) and option.text.count("\n") < plan.text.count("\n")
                        and option.font_size >= round(plan.font_size * _WHOLE_WORDS_MIN_SCALE))
                trial = _fit_even_rows(current, option, inside, protected, gray, lift)
                renders += 1
                if trial is not None:
                    ctx, current, final = inside, trial, typeset_qa.evaluate(trial, inside)
                    applied.append("whole_words")
                    break
        if not final.ok:
            continue
        centered_trial = None
        if punct and not plan.vertical and not plan.angle:
            with center_native_ellipsis():
                centered_trial = trial = typeset_qa.render_plan(current.plan)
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
        if can_wrap and bubble and (options := _joined_phrases(current.plan, source)):
            paper = 255 - gray if min(plan.style.color[:3]) > 200 else gray
            room = bubble_shape.bubble_interior(paper, rect, element.text_box)
            across = np.ptp(np.flatnonzero(room[0].max(axis=0) > 0)) if room is not None else 0
            inside = replace(ctx, interior=room, interior_margin_ratio=_PHRASE_MARGIN)
            for option in [option for option, wide in options if wide < across][:_PHRASE_TRIALS]:
                trial = _fit_even_rows(current, option, inside, protected, gray)
                renders += 1
                if trial is not None:
                    ctx, current, final = inside, trial, typeset_qa.evaluate(trial, inside)
                    applied.append("joined_phrases")
                    break
        if can_wrap and bubble and _breaks_at(close_pair_offsets(source), current.plan.text):
            paper = 255 - gray if min(plan.style.color[:3]) > 200 else gray
            room = bubble_shape.bubble_interior(paper, rect, element.text_box)
            across = np.ptp(np.flatnonzero(room[0].max(axis=0) > 0)) if room is not None else 0
            inside = replace(ctx, interior=room, interior_margin_ratio=_PHRASE_MARGIN)
            floor = policy_floor_size(element.font_size or plan.font_size)
            for option in _joined_pairs(current.plan, source, across, floor):
                trial = _fit_even_rows(current, option, inside, protected, gray)
                renders += 1
                if trial is not None:
                    ctx, current, final = inside, trial, typeset_qa.evaluate(trial, inside)
                    applied.append("joined_pairs")
                    break
        if can_wrap and not applied and not bubble:
            options = list(_wider_rows(initial, source, ctx, gray, protected))
            # 글이 놓인 칸을 지나는 그림 선을 모두 비켜 갈 자리가 없으면, 그 칸 안에서는 지금보다 더 덮지 않는 자리를 찾는다
            for (option, room, forbidden, before), strict in [(o, True) for o in options] + [(o, False) for o in options]:
                if not strict:
                    x, y, r, b = rect
                    left = x - room.safe_rect[0]
                    forbidden = forbidden.copy()
                    forbidden[:, left:left + r - x] = protected[y:b, x:r]
                trial = _place_wider(initial, option, room, forbidden, before, gray, protected)
                renders += 1
                if trial is not None:
                    current, final = trial, typeset_qa.evaluate(trial, room)
                    applied.append("wider_rows")
                    break
        if (punct and "center_native_ellipsis" not in applied and "wider_rows" not in applied
                and not (element.look or {}).get("letter_role")):
            if centered_trial is not None and centered_trial.plan is current.plan:
                trial = centered_trial
            else:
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


def _job_context(job: TextJob, plan, img_size, finalized):
    """일감의 계획을 검수할 조건 — 말풍선 모양 따라 맞춘 글자는 안쪽 흰 모양 검사(테두리에서 글자 크기 OUTLINE_MARGIN_RATIO배)가 여백을
    맡는다. 사각 영역을 더 좁히면 모양 따라 넓게 쓴 가운데 줄을 다시 막는다. 그 밖의 말풍선은 계획을 맞출 때 쓴 여백만큼 좁혀 본다."""
    bubble = job.kind == "bubble"
    shaped = bubble and getattr(job.element, "room", None) is not None
    return typeset_qa.QAContext(
        img_size=img_size,
        safe_rect=(_with_text_margin(job.safe_rect, plan.font_size, job.margin_ratio)
                   if bubble and not shaped else job.safe_rect),
        optical_rect=job.target_rect if bubble else None,
        occupied=tuple(finalized),
        interior=job.interior,
        interior_margin_ratio=OUTLINE_MARGIN_RATIO if bubble else 0.0,
        full_ink=not bubble and job.safe_rect is not None,
    )


def finalize_job(job: TextJob, img_size, finalized, report) -> typeset_qa.RenderedText:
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
        return typeset_qa.repair(
            plan, _job_context(job, plan, img_size, finalized), policy=policy,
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


def boundary_reach(size):
    """테두리 여백을 넘은 글을 옮겨 볼 거리 (px)."""
    return max(4, round(.65 * size))


def boundary_choices(layer, ctx, blocked, edge, reach, limit):
    """실제 잉크와 거리 지도를 겹쳐 이탈이 적은 가까운 자리부터 확인한다."""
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


def boundary_variants(old, element, row, rect):
    """먼저 옮기고, 이탈이 계속될 때만 작은 폭으로 크기와 행 구성을 조절한다."""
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


def _contained_size(job: TextJob, rendered, row, img_size):
    """테두리 여백을 넘은 채 검수를 마친 말풍선 글이 마지막 단계(page_drawer._contain_final_layers)를 거쳐 그려질 크기 — 그 단계와 같은
    차례로 옮기고 좁히고 줄여 보아 여백 안에 처음 들어가는 것의 크기, 없으면 가장 줄인 크기."""
    if not row.final.outside_px or rendered.ink_bbox is None:
        return rendered.plan.font_size
    ctx = replace(_job_context(job, rendered.plan, img_size, ()), full_ink=True)
    reach = boundary_reach(rendered.plan.font_size)
    pad = reach + rendered.plan.font_size
    left, top, right, bottom = rendered.ink_bbox
    edge = max(0, left - pad), max(0, top - pad), min(img_size[0], right + pad), min(img_size[1], bottom + pad)
    if edge[0] >= edge[2] or edge[1] >= edge[3]:
        return rendered.plan.font_size
    blocked = np.zeros((edge[3] - edge[1], edge[2] - edge[0]), np.uint8)
    size = rendered.plan.font_size
    for variant in boundary_variants(rendered, job.element, row, ctx.safe_rect):
        size = variant.plan.font_size
        if next(boundary_choices(variant, ctx, blocked, edge, reach, 0), None) is not None:
            break
    return size


def loses_to_column(job: TextJob, rendered, row, column, img_size):
    """검수를 마친 가로 말풍선 글(rendered, 검수 기록 row)이 column 크기의 한 단 세로에 밀리는지 (stands_upright) — 끝내 그려질
    크기로 견준다. 끊어도 되는 자리에서 나뉜 두 줄은 뒤에서 다시 붙을 수 있어 낱말을 망가뜨린 것으로 치지 않는다."""
    text = rendered.plan.text
    ruined = count_midword_breaks(job.element.translated_text or "", text) > 0 and ruins_word(job.element, text)
    return stands_upright(job.element, text, _contained_size(job, rendered, row, img_size), column, job.entry_size, ruined)


def finalize_bubble(job: TextJob, img_size, finalized, report):
    """말풍선 일감을 검수해 (쓴 일감, 그린 글)을 돌려준다.

    가로로 고른 글도 검수가 테두리·옆 글을 피하느라 많이 줄이거나 낱말 중간에서 끊을 수 있다. 그래서 맞출 때의 방향
    고르기(stands_upright)를 끝내 그려질 크기로 다시 해, 한 단 세로 예비 일감이 거기서 이기고 검수 결과도 가로보다 나쁘지
    않으면 세로로 쓴다."""
    rendered = finalize_job(job, img_size, finalized, report)
    if job.grown_from is not None:
        rendered = _settle_growth(job, rendered, img_size, finalized, report)
    if job.wall_pull is not None:
        rendered = _settle_wall_pull(job, rendered, img_size, finalized, report)
    spare = job.upright
    if (spare is None or rendered.plan.vertical
            or not loses_to_column(job, rendered, report.elements[-1], spare.plan.font_size, img_size)):
        return job, rendered
    first = report.elements.pop()
    other = finalize_job(spare, img_size, finalized, report)
    if (report.elements[-1].final.hard <= first.final.hard
            and loses_to_column(job, rendered, first, other.plan.font_size, img_size)):
        spare.across = job
        return spare, other
    report.elements[-1] = first
    return job, rendered


# 다른 글과의 틈이 글자 크기의 이 배보다 좁으면 한 글의 줄 사이만큼 붙어 이어 읽힌다
_APART_MIN = 0.5


def _ink_gap(rendered, others):
    """그린 글과 다른 글들(others) 사이의 가장 가까운 거리(px). 견줄 잉크가 없으면 무한대."""
    if rendered.ink_bbox is None:
        return math.inf
    x, y, r, b = rendered.ink_bbox
    reach, nearest = 2 * int(math.ceil(rendered.plan.font_size)), math.inf
    space = np.ones((b - y + 2 * reach, r - x + 2 * reach), np.uint8)
    space[reach:reach + b - y, reach:reach + r - x][rendered.ink_mask > 0] = 0
    away = cv2.distanceTransform(space, cv2.DIST_L2, 5)
    for other in others:
        if other.ink_bbox is None:
            continue
        left, top, right, bottom = other.ink_bbox
        l, t, c, d = max(left, x - reach), max(top, y - reach), min(right, r + reach), min(bottom, b + reach)
        if l < c and t < d:
            ink = other.ink_mask[t - top:d - top, l - left:c - left] > 0
            nearest = min(nearest, float(away[t - y + reach:d - y + reach, l - x + reach:c - x + reach][ink].min(initial=math.inf)))
    return nearest


def prefer_taller(jobs, img_size):
    """탐지 상자로 맞춘 말풍선 일감을 위아래로 넓힌 상자로 맞춘 일감(TextJob.taller)과 저마다 검수한 결과로 견줘, 넓힌 쪽이 나쁘지
    않으면 바꿔 넣는다. 허리가 잘록한 말풍선은 넓힌 상자의 가운데가 좁은 허리에 와 글자가 작아진다. 끝내 그려질 크기
    (_contained_size)가 작아지거나, 테두리에 걸리지 않던 글이 걸리거나, 줄바꿈이 나빠지거나, 옆 글에 다가서 _APART_MIN보다
    가까워지면 그대로 둔다. 크기가 같으면 줄이 늘거나 가로가 세로로 바뀔 때도 그대로 둔다. 세로로 그릴 글은 넓힌 쪽의 가로가
    이렇게 떨어지면 그 한 단 세로도 견준다. 쪽 안 크기를 맞추기 전에 해야 옆 글도 고른 상자의 크기에 맞는다."""
    def settled(job):
        report = typeset_qa.PageTypesetReport()
        used, rendered = finalize_bubble(replace(job), img_size, (), report)
        row = report.elements[-1]
        return rendered, _contained_size(used, rendered, row, img_size), row.final.ok

    for at, job in enumerate(jobs):
        if job.taller is None:
            continue
        drawn, size, clean = settled(job)
        plan, tries, others = drawn.plan, [job.taller], None
        if plan.vertical and job.taller.upright is not None and not job.taller.plan.vertical:
            tries.append(job.taller.upright)
        for tried in tries:
            taller, taller_size, taller_clean = settled(tried)
            if (taller_size < size or clean and not taller_clean
                    or worsens_breaks(job.element.translated_text, plan.text, taller.plan.text,
                                      PLACING if taller_size > size else READING)):
                continue
            if taller_size == size and (_line_count(taller.plan) > _line_count(plan)
                                        or taller.plan.vertical and not plan.vertical):
                continue
            if others is None:
                others = [settled(other)[0] for other in jobs if other is not job]
            if _ink_gap(taller, others) < min(_ink_gap(drawn, others), _APART_MIN * taller.plan.font_size):
                continue
            if tried is not job.taller:
                tried.across = job.taller
            jobs[at] = tried
            break


def _line_count(plan):
    return sum(1 for line in (plan.text or "").split("\n") if line.strip())


def _settle_growth(job: TextJob, rendered, img_size, finalized, report):
    """말풍선 안쪽 모양으로 키운 일감(TextJob.grown_from)의 검수 결과를 키우기 전 크기의 검수 결과와 견준다. 키운 쪽이 더 크지
    않거나, 줄이 늘었거나, 줄바꿈이 나빠졌으면(worsens_breaks) 키우기 전 크기로 되돌리고 그 결과를 돌려준다 — 키운
    글을 검수가 다시 줄이면 키우기 전보다 작아질 수 있다."""
    small, grown_plan = job.grown_from, job.plan
    job.grown_from = None
    if grown_plan.font_size <= small:
        return rendered
    grown_report = report.elements.pop()
    job.plan, job.rendered = replace(grown_plan, font_size=small), None
    base = finalize_job(job, img_size, finalized, report)
    if (rendered.plan.font_size <= base.plan.font_size or _line_count(rendered.plan) > _line_count(base.plan)
            or worsens_breaks(job.element.translated_text or "", base.plan.text, rendered.plan.text, PLACING)):
        return base
    job.plan, job.rendered = grown_plan, None
    report.elements[-1] = grown_report
    return rendered


def _settle_wall_pull(job: TextJob, rendered, img_size, finalized, report):
    """벽 쪽으로 옮긴 일감(TextJob.wall_pull)의 검수 결과를 옮기기 전 자리의 검수 결과와 견준다. 옮긴 자리의 글이 더 작거나,
    줄이 늘었거나, 줄바꿈이 나빠졌으면(worsens_breaks) 일감을 옮기기 전 자리로 되돌리고 그 결과를 돌려준다 — 벽 쪽
    옮기기는 자리만 바꾸는 단계다."""
    pull, rect = job.wall_pull
    pulled_plan, pulled_rect, pulled_report = job.plan, job.target_rect, report.elements.pop()
    job.plan, job.target_rect, job.rendered, job.wall_pull = (
        replace(pulled_plan, center_x=pulled_plan.center_x - pull), rect, None, None)
    base = finalize_job(job, img_size, finalized, report)
    if (rendered.plan.font_size < base.plan.font_size or _line_count(rendered.plan) > _line_count(base.plan)
            or worsens_breaks(job.element.translated_text or "", base.plan.text, rendered.plan.text, PLACING)):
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
