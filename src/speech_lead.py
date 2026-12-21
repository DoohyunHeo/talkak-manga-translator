"""세로 원고 오른쪽 위에 따로 놓인 짧은 앞말을 가로 두 줄 중 첫 줄에 반영한다."""
import re
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src import typeset_qa as qa
from src.bubble_jobs import OUTLINE_MARGIN_RATIO
from src.bubble_shape import INNER_WHITE as _INNER_WHITE
from src.data_models import TranslationStatus
from src.freeform_rows import replay as _replay


_MIN_INK_AREA = (1 / 8) ** 2  # 글자 한 칸 면적에 견준 획 조각의 최소 넓이
_COLUMN_GAP = 1 / 3          # 두 단을 가르는 빈 폭의 하한 (글자 크기 배수)
_LEAD_LIMIT = 2              # 원고 앞말의 높이와 가로 첫 줄 폭 상한 (글자 크기 배수)
_MOVE_STEP = 0.5             # 이동 후보 간격과 최소 이동량 (글자 크기 배수)


def _paired_lead(source, plan):
    """원문과 답의 첫 어절이 분리되어 있고 답의 첫 어절만 윗줄에 있는지 본다."""
    parts = (source.original_text or "").split(maxsplit=1)
    reply = (source.translated_text or "").split(maxsplit=1)
    lines = plan.text.splitlines()
    if len(parts) != 2 or len(reply) != 2 or lines != reply or not re.search("[가-힣]", lines[1]):
        return False
    if not re.fullmatch("[ぁ-ゖァ-ヺー]+[、,]?", parts[0]):
        return False
    return (parts[0] == lines[0] or
            (parts[0].endswith(("、", ",")) and re.fullmatch("[가-힣]+,", lines[0]) is not None))


def _lead_center(original, ground, box, size):
    """지운 획을 세로로 나눠 왼쪽 긴 본문보다 짧은 오른쪽 윗단의 중심을 구한다."""
    x, y, r, b = map(int, box[:4])
    if x < 0 or y < 0 or r > ground.shape[1] or b > ground.shape[0] or not 0 < r - x < b - y:
        return None
    gray = cv2.cvtColor(original[y:b, x:r], cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(ground[y:b, x:r], cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < paper // 2).astype(np.uint8))
    # 작은 잔선을 빼고 빈 세로 띠에서 두 단을 나눈다.
    keep = stats[:, cv2.CC_STAT_AREA] >= size ** 2 * _MIN_INK_AREA
    keep[0] = False
    ink = keep[labels]
    cols = np.flatnonzero(ink.any(axis=0))
    gaps = np.flatnonzero(np.diff(cols) - 1 >= size * _COLUMN_GAP)
    if len(gaps) != 1:
        return None
    cut = cols[gaps[0] + 1]
    body, lead = np.nonzero(ink[:, :cut])[0], np.nonzero(ink[:, cut:])[0]
    width = cols[-1] - cut + 1
    height = np.ptp(lead) + 1
    if not (size / 2 <= width <= 1.5 * size and size / 2 <= height <= _LEAD_LIMIT * size
            and height < np.ptp(body) + 1 and lead.min() <= body.min()
            and lead.max() < np.median(body)):
        return None
    return x + cut + width / 2, y + lead.min() + height / 2


def _native_pass(rendered, ctx):
    # 원축에서 알파가 0보다 큰 화소를 보아, 옅은 가장자리도 검수와 별도로 확인한다.
    a = rendered.layer.getchannel("A")
    box = a.getbbox()
    if box is None:
        return False
    x, y = rendered.paste_x, rendered.paste_y
    l, t, r, b = box
    left, top = x + l, y + t
    mask = np.asarray(a)[t:b, l:r] > 0
    if qa.pixels_outside(mask, left, top, (0, 0, *ctx.img_size)):
        return False
    if ctx.interior is None or qa.pixels_off_shape(mask, left, top, ctx.safe_rect, ctx.interior, 1.0):
        return False
    for other in ctx.occupied:
        if other.layer is None:
            continue
        m = other.layer.getchannel("A")
        q = m.getbbox()
        if q is None:
            continue
        px, py = other.paste_x, other.paste_y
        ax, ay = max(left, px + q[0]), max(top, py + q[1])
        bx, by = min(x + r, px + q[2]), min(y + b, py + q[3])
        if (ax < bx and ay < by and np.any(mask[ay-top:by-top, ax-left:bx-left] &
                (np.asarray(m)[ay-py:by-py, ax-px:bx-px] > 0))):
            return False
    return True

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
native_pass = _native_pass


def _bands(rendered):
    a = np.asarray(rendered.layer)
    row = np.flatnonzero((a[:,:,3] > 0).any(axis=1))
    if len(row) < 2:
        return None
    joins = np.flatnonzero(np.diff(row) > 1)
    if len(joins) != 1:
        return None
    cut = int(row[joins[0]]) + 1
    def part(pixels, y):
        ys, xs = np.nonzero(pixels[:,:,3] > 0)
        l,t,r,b = int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
        return (rendered.paste_x + l, rendered.paste_y + y + t, r-l, b-t,
                pixels[t:b,l:r].tobytes())
    return part(a[:cut],0), part(a[cut:],cut)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
bands = _bands


def _place(old, target, ctx, ground, row):
    # 알파가 두 줄로 떨어져 있을 때만 윗줄의 이동량을 잰다.
    bands = _bands(old)
    if bands is None:
        return None
    mask = old.ink_mask
    blank = np.flatnonzero(~mask.any(axis=1))
    if not len(blank) or np.any(np.diff(blank) != 1):
        return None
    y, x = np.nonzero(mask[:blank[0]])
    left, top, _, _ = old.ink_bbox
    dx = round(target[0] - left - (x.min() + x.max() + 1) / 2)
    up = round(top + (y.max() + 1) / 2 - target[1])
    size = old.plan.font_size
    step = size * _MOVE_STEP
    if min(dx, up) < step or np.ptp(x) + 1 > _LEAD_LIMIT * size or max(dx, up) > mask.shape[0] * 2:
        return None
    # 원래 중심 쪽부터 반 칸씩 물러나며 본문과 이웃의 자리를 유지한다.
    steps = max(1, round(max(dx, up) / step))
    for i in range(steps, 0, -1):
        offset = (round(dx * i / steps), round(up * i / steps))
        if min(offset) < step:
            break
        new = qa.render_plan(replace(old.plan, lead_offset=offset))
        row.renders += 1
        if not new.ink_bbox or not qa.evaluate(new, ctx).ok or not _native_pass(new, ctx):
            continue
        after = _bands(new)
        if after is None or bands[1] != after[1] or after[0] != (
                bands[0][0] + offset[0], bands[0][1] - offset[1], *bands[0][2:]):
            continue
        alpha = new.layer.getchannel("A")
        l, t, r, b = alpha.getbbox()
        x, y = new.paste_x, new.paste_y
        paper = cv2.cvtColor(ground[y+t:y+b, x+l:x+r], cv2.COLOR_RGB2GRAY)
        if np.all(paper[np.asarray(alpha)[t:b,l:r] > 0] >= _INNER_WHITE):
            return new
    return None


def lead_target(page, ground, element, source, job, plan):
    if (job.fixed_size or source is None or source.text_box is None or source.user_edited
            or source.translation_status != TranslationStatus.TRANSLATED
            or source.unsure_reading or source.line_box is not None
            or job.element.room is None or plan.text.count("\n") != 1
            or element.translated_text != source.translated_text or not _paired_lead(source, plan)):
        return None
    return _lead_center(page.image_rgb, ground, source.text_box, source.font_size or plan.font_size)


def place_speech_leads(ground, image, report, drawn, jobs, groups, screens, claimed):
    page = report.page
    if page.image_rgb is None or page.image_rgb.shape != ground.shape:
        return image, drawn
    skip = screens | claimed | {i for group in groups for i in group}
    bubbles = {job.index: job for job in jobs}
    rows = {row.index: row for row in report.elements if row.kind == "bubble"}
    counts = Counter(page.line_keys.values())
    result = drawn.copy()
    changed = False
    for at, (kind, index, old) in enumerate(drawn):
        plan = old.plan
        if (kind != "bubble" or index in skip or plan.vertical or plan.angle
                or plan.align != "center" or plan.anchor != "mm"
                or rows[index].unresolved or not old.ink_bbox or plan.text.count("\n") != 1):
            continue
        job = bubbles[index]
        element = page.speech_bubbles[index].text_element
        source = page.copied_from.get(id(element))
        if (job.interior is None or job.element.room is None or not source or source.user_edited
                or not page.line_keys[id(element)].startswith("b")
                or counts[page.line_keys[id(element)]] != 1 or not _paired_lead(source, plan)):
            continue
        target = lead_target(page, ground, element, source, job, plan)
        if target is None:
            continue
        others = tuple(layer for i, (_, _, layer) in enumerate(result) if i != at)
        ctx = qa.QAContext(image.size, job.safe_rect, occupied=others, interior=job.interior,
                           interior_margin_ratio=OUTLINE_MARGIN_RATIO, full_ink=True)
        new = _place(old, target, ctx, ground, rows[index])
        if new is None:
            continue
        if not changed and not np.array_equal(np.asarray(_replay(ground, drawn)), np.asarray(image)):
            return image, drawn
        changed = True
        result[at] = (kind, index, new)
        row = rows[index]
        row.final, row.plan_after, row.strategy = qa.evaluate(new, ctx), new.plan, "speech_lead"
    return (_replay(ground, result), result) if changed else (image, drawn)
