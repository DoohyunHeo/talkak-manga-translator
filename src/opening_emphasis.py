"""끊었다가 되풀이한 첫마디가 독립된 큰 세로 단일 때 가로 첫 줄의 강세를 살린다."""
import re
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import config, typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO
from src.data_models import TranslationStatus
from src.freeform_rows import replay as _replay
from src.job_finalize import with_text_margin as _with_text_margin
from src.speech_lead import bands as _bands, native_pass as _native_pass, lead_target

_CONTRAST = 1.4
_COLUMN_GAP = 0.5
_MAX_WEIGHT = 2.0


def _echo(source, plan):
    """두 언어에서 각자 첫마디를 다시 시작하고 저장 답의 첫 어절이 첫 줄을 채웠는지 본다."""
    if (source.user_edited or source.translation_status != TranslationStatus.TRANSLATED
            or source.unsure_reading or source.line_box is not None or not source.translated_text):
        return None
    original = re.match(r"([ぁ-ゖァ-ヺー]+)[、，,]\s*\1[ぁ-ゖァ-ヺー一-鿿]", source.original_text or "")
    answer = re.match(r"([가-힣]+)[,，]\s+\1[가-힣]", source.translated_text)
    first, _, rest = plan.text.partition("\n")
    if (not original or not answer or not rest or first != source.translated_text.split()[0]
            or plan.text.split() != source.translated_text.split()):
        return None
    return len(original[1])


def _width(mask):
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return 2 * np.count_nonzero(mask) / max(1, sum(cv2.arcLength(c, True) for c in contours))


def _columns(original, ground, box, count):
    """지운 본획을 가로 빈틈에서 두 단으로 가르고 몸통 높이와 획 폭을 비교한다."""
    x, y, r, b = map(int, box[:4])
    if not (0 <= x < r <= ground.shape[1] and 0 <= y < b <= ground.shape[0]):
        return None
    src = cv2.cvtColor(original[y:b, x:r], cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(ground[y:b, x:r], cv2.COLOR_RGB2GRAY)
    ink = (src < paper // 2).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    if len(stats) < 2:
        return None
    min_area = stats[1:, 4].max() / 6
    bodies = []
    for i, (left, top, w, h, area) in enumerate(stats[1:], 1):
        if area < min_area:
            continue
        if (min(left, top) == 0 or left + w == ink.shape[1] or top + h == ink.shape[0]
                or min(w, h) < 0.6 * max(w, h) or not 0.15 <= area / (w * h) <= 0.8):
            return None
        part = labels[top:top + h, left:left + w] == i
        bodies.append((left, top, left + w, top + h, h, _width(part.astype(np.uint8))))
    if len(bodies) < count + 2:
        return None
    bodies.sort(key=lambda c: c[0], reverse=True)
    lead, main = bodies[:count], bodies[count:]
    for band in (lead, main):
        band.sort(key=lambda c: c[1])
        if (max(c[0] for c in band) >= min(c[2] for c in band)
                or any(a[3] >= b[1] for a, b in zip(band, band[1:]))):
            return None
    height = np.median([c[4] for c in main])
    gap = min(c[0] for c in lead) - max(c[2] for c in main)
    if (gap < _COLUMN_GAP * height or lead[-1][3] >= main[0][1]
            or min(c[4] for c in lead) < _CONTRAST * height
            or min(c[5] for c in lead) < _CONTRAST * np.median([c[5] for c in main])):
        return None
    return int(min(c[4] for c in lead)), float(min(c[5] for c in lead)), height


def _ink_width(mask):
    """잉크 넓이의 두 배를 가로·세로 경계 길이의 합으로 나눈다."""
    padded = np.pad(mask, 1)
    edge = sum(np.count_nonzero(np.diff(padded, axis=axis)) for axis in (0, 1))
    return 2 * np.count_nonzero(mask) / max(1, edge)


def _separated(old, new):
    """첫 행 아래에 빈 띠가 있고 그 아래의 모든 화소가 그대로인지 확인한다."""
    p = old.plan
    split = round(p.center_y - (p.text.count("\n") - 1) * p.font_size * p.style.line_spacing / 2)
    tails = []
    heads = []
    for layer in (old, new):
        cut = split - layer.paste_y
        alpha = np.asarray(layer.layer.getchannel("A"))
        if not 0 < cut < len(alpha) or alpha[cut].any():
            return False
        top, bottom = alpha[:cut], alpha[cut:]
        rows = np.flatnonzero((top >= 128).any(axis=1))
        following = np.flatnonzero((bottom >= 128).any(axis=1))
        if not rows.size or not following.size:
            return False
        h = int(rows[-1] - rows[0] + 1)
        heads.append((h, cut + following[0] - rows[-1], _ink_width(top >= 128) / h))
        box = layer.layer.getchannel("A").crop((0, cut, layer.layer.width, layer.layer.height)).getbbox()
        l, t, r, b = box
        tails.append((layer.paste_x + l, t, r - l, b - t, layer.layer.crop((l, cut + t, r, cut + b)).tobytes()))
    before, after = heads
    return (tails[0] == tails[1] and after[0] >= before[0] * _CONTRAST
            and after[1] >= before[1] and after[2] > before[2])


def _head_center(layer, split):
    alpha = np.asarray(layer.layer.getchannel("A"))
    cut = split - layer.paste_y
    if not 0 < cut < len(alpha):
        return None
    ys, xs = np.nonzero(alpha[:cut] >= 128)
    if not len(ys):
        return None
    return (layer.paste_x + (int(xs.min()) + int(xs.max()) + 1) / 2,
            layer.paste_y + (int(ys.min()) + int(ys.max()) + 1) / 2)


def _opening_offsets(old, larger, target):
    p = old.plan
    split = round(p.center_y - (p.text.count("\n") - 1) * p.font_size * p.style.line_spacing / 2)
    center = _head_center(larger, split)
    if center is None:
        return
    dx, up = round(target[0] - center[0]), round(center[1] - target[1])
    # 먼저 전체 이동 후보를 견주고, 일반 배치와 같은 방식으로 뒤로 물러난다.
    step = p.font_size / 2
    if dx < 0 or up < 0 or max(dx, up) < step:
        return
    steps = max(1, round(max(dx, up) / step))
    for i in range(steps, 0, -1):
        offset = round(dx * i / steps), round(up * i / steps)
        if max(offset) >= step:
            yield offset, split, center


# 이미 통과한 분리 첫말만 실제 흰 벽 기준의 작은 여백을 적용한다.
_PAPER_WHITE = 224
_OPENING_WALL_MARGIN = 0.04


def _opening_paper(ground, job, rendered, size):
    """바탕에서 직접 확인되는 닫힌 흰 영역만 쓰며, 빈틈을 잇거나 구멍을 메우지 않는다."""
    dist, x, y = job.interior
    l, t = max(0, x - size), max(0, y - size)
    r, b = min(ground.shape[1], x + dist.shape[1] + size), min(ground.shape[0], y + dist.shape[0] + size)
    if r <= l or b <= t:
        return None
    white = cv2.cvtColor(ground[t:b, l:r], cv2.COLOR_RGB2GRAY) >= _PAPER_WHITE
    _, labels = cv2.connectedComponents(white.astype(np.uint8), connectivity=4)
    a = np.asarray(rendered.layer.getchannel("A"))
    ys, xs = np.nonzero(a)
    xs, ys = xs + rendered.paste_x - l, ys + rendered.paste_y - t
    if not len(xs) or xs.min() < 0 or ys.min() < 0 or xs.max() >= r - l or ys.max() >= b - t:
        return None
    identity = labels[ys[0], xs[0]]
    if not identity or np.any(labels[ys, xs] != identity):
        return None
    region = labels == identity
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return None
    return cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), l, t


def _closer_opening(ground, job, accepted, target, split, ctx, untouched):
    """현재 안전 위치에서 시작해 분리된 첫 줄만 원고 자리 쪽으로 옮긴다."""
    size = accepted.plan.opening[0]
    center, bands = _head_center(accepted, split), _bands(accepted)
    if center is None or bands is None:
        return None
    dx, up = round(target[0] - center[0]), round(center[1] - target[1])
    steps = max(dx, up)
    if min(dx, up) < 0 or not 0 < steps <= size:
        return None
    paper = _opening_paper(ground, job, accepted, size)
    if paper is None:
        return None
    physical = replace(ctx, safe_rect=None, interior=paper,
                       interior_margin_ratio=_OPENING_WALL_MARGIN * size / accepted.plan.font_size)
    best = None
    sx, sy = accepted.plan.lead_offset
    old_distance = sum((a - b) ** 2 for a, b in zip(center, target))
    white_margin = max(1.0, size * _OPENING_WALL_MARGIN)

    def checked(rx, ry):
        trial = qa.render_plan(replace(accepted.plan, lead_offset=(sx + rx, sy + ry)))
        if trial.layer is None:
            return None
        moved = _bands(trial)
        if (moved is None or moved[1] != bands[1]
                or moved[0] != (bands[0][0] + rx, bands[0][1] - ry, *bands[0][2:])):
            return None
        head = _head_center(trial, split)
        if head is None:
            return None
        distance = sum((a - b) ** 2 for a, b in zip(head, target))
        if distance >= old_distance:
            return None
        quality = qa.evaluate(trial, physical)
        if not quality.ok or not _native_pass(trial, physical):
            return None
        alpha = np.asarray(trial.layer.getchannel("A")) > 0
        if qa.pixels_off_shape(alpha, trial.paste_x, trial.paste_y, None, paper, white_margin):
            return None
        ys, xs = np.nonzero(alpha[:split - trial.paste_y])
        x, y = xs + trial.paste_x, ys + trial.paste_y
        # 번역하지 않고 남긴 표식은 그린 글자층 목록에 모두 들어 있지 않을 수 있다.
        if any(np.any((x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3]))
               for box in untouched if box is not None):
            return None
        return distance, trial, quality

    last = (0, 0)
    for i in range(1, steps + 1):
        rx, ry = round(dx * i / steps), round(up * i / steps)
        found = checked(rx, ry)
        if found is None:
            break
        best = found
        last = rx, ry
    if best is None:
        return None

    # 대각선에서 막히면 마지막 안전 위치와 닿은 가로·세로 한 칸씩만 같은 조건으로 확인한다.
    # 두 축 모두 더 나아갈 수 없으면 이미 통과한 자리를 그대로 둔다.
    while last != (dx, up):
        rx, ry = last
        options = []
        for x, y in ((rx + 1, ry), (rx, ry + 1)):
            if x > dx or y > up:
                continue
            found = checked(x, y)
            if found is not None and found[0] < best[0]:
                options.append((found[0], x, y, found))
        if not options:
            break
        _, x, y, best = min(options, key=lambda a: a[:3])
        last = x, y
    return best[1], best[2]


def emphasize_openings(ground, image, report, drawn, jobs, excluded, claimed):
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    counts = Counter(page.line_keys.values())
    rows = {e.index: e for e in report.elements if e.kind == "bubble"}
    result = drawn.copy()
    changed = False
    bubbles = {j.index: j for j in jobs}
    for at, (kind, index, old) in enumerate(drawn):
        if kind != "bubble":
            continue
        job = bubbles[index]
        plan, row = old.plan, rows[index]
        style = plan.style
        if (index in excluded or job.fixed_size or job.interior is None or not old.ink_bbox or row.unresolved
                or plan.angle or plan.vertical or plan.align != "center" or plan.anchor != "mm" or "\n" not in plan.text
                or style.stroke_width or style.item_colors or style.embolden or style.hollow_body
                or style.outer_color or not style.stroke_per_em or max(style.color) >= 128):
            continue
        item = page.speech_bubbles[index].text_element
        source = page.copied_from.get(id(item))
        if (not source or source.text_box is None or counts[page.line_keys[id(item)]] != 1
                or item.translated_text != source.translated_text):
            continue
        count = _echo(source, plan)
        contrast = _columns(page.image_rgb, ground, source.text_box, count) if count else None
        if not contrast:
            continue
        height, stroke, body = contrast
        # 본문은 두고 첫 줄만 원고의 높이와 두 단의 실측 비율 안에서 키운다.
        size = min(height, round(plan.font_size * height / body), config.MAX_FONT_SIZE)
        if size <= plan.font_size:
            continue
        floor = min(stroke, size * style.stroke_per_em * _MAX_WEIGHT)
        candidate = replace(plan, opening=(size, floor), initial_bbox=None)
        row.renders += 1
        larger = qa.render_plan(candidate)
        target = lead_target(page, ground, item, source, job, plan)
        # 소유 묶음당 마지막 후보 하나만 적용한다. 함께 제안한 후보가 실패하면 개별 성공으로 세지 않는다.
        if target is not None:
            claimed.add(index)
        bound = _with_text_margin(job.safe_rect, size, job.margin_ratio)
        ctx = qa.QAContext(image.size, bound, interior=job.interior, full_ink=True,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO * size / plan.font_size,
                           occupied=tuple(layer for n, (_, _, layer) in enumerate(result) if n != at))
        trials = _opening_offsets(old, larger, target) if target is not None else (((0, 0), 0, None),)
        for offset, split, anchor in trials:
            if target is not None:
                trial = replace(candidate, lead_offset=offset)
                row.renders += 1
                new = qa.render_plan(trial)
                shifted = _head_center(new, split)
                if shifted is None or shifted != (anchor[0] + offset[0], anchor[1] - offset[1]):
                    continue
                if sum((a - b) ** 2 for a, b in zip(shifted, target)) >= sum(
                        (a - b) ** 2 for a, b in zip(anchor, target)):
                    continue
            else:
                new = larger
            final = qa.evaluate(new, ctx)
            if not new.ink_bbox or not final.ok or not _native_pass(new, ctx) or not _separated(old, new):
                continue
            # 검수 문턱보다 옅은 알파도 쪽 경계와 지운 바탕의 별도 검사에 넣는다.
            al = new.layer.getchannel("A")
            ax, ay, ar, ab = al.getbbox()
            x, y, r, b = new.paste_x + ax, new.paste_y + ay, new.paste_x + ar, new.paste_y + ab
            if any(other.ink_bbox and other.ink_bbox[0] <= r and x <= other.ink_bbox[2]
                   and other.ink_bbox[1] <= b and y <= other.ink_bbox[3] for other in ctx.occupied):
                continue
            if x <= 0 or y <= 0 or b >= ground.shape[0] or r >= ground.shape[1]:
                continue
            gray = cv2.cvtColor(ground[y - 1:b + 1, x - 1:r + 1], cv2.COLOR_RGB2GRAY)
            if np.any(cv2.erode(gray, np.ones((3, 3), np.uint8))[1:-1, 1:-1][np.asarray(al)[ay:ab, ax:ar] > 0] < 224):
                continue
            break
        else:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        if target is not None:
            closer = _closer_opening(ground, job, new, target, split, ctx, page.untouched_boxes)
            if closer is not None:
                new, final = closer
        result[at] = ("bubble", index, new)
        row.final, row.plan_after = final, new.plan
        row.strategy = "opening_lead" if target is not None else "opening_emphasis"
        changed = True
    return (_replay(ground, result), result) if changed else (image, drawn)
