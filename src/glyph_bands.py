"""투영 띠의 분리와 줄 방향 점수."""

import cv2
import numpy as np


def _coarse_bands(profile, threshold, merge_gap=2, min_size=3):
    flags = profile > threshold
    bands, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            bands.append([start, i])
            start = None
    if start is not None:
        bands.append([start, len(flags)])

    merged = []
    for band in bands:
        if merged and band[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = band[1]
        else:
            merged.append(band)
    return [(a, b) for a, b in merged if b - a >= min_size]


# 재절단 나눔선을 가로지르는 글자 조각의 잉크가 이 비율 이상이면 글자 안 획 틈으로 보고 나누지 않는다
_SPLIT_CROSSING_SHARE = 0.35


def _split_cuts_through_glyphs(ink, axis, start, end, subs):
    """밴드 [start, end)를 subs로 나누는 선이 글자를 가로지르는지.

    후리가나 단·붙은 두 줄은 서로 다른 글자 조각이라 나눔선을 넘지 않지만, 'お'의 몸통과 점·'学校'의 위아래
    획 틈에서 나누면 같은 글자 조각이 선을 넘는다. 읽는 방향으로 밴드 폭의 2.5배 넘게 이어진 덩어리(바탕·선)는
    글자가 아니라 세지 않고, 그런 덩어리가 잉크 대부분이면 판단하지 않는다(나눈다).
    axis는 투영이 따라가는 축 — 'x'면 세로 단(열 투영), 'y'면 가로 줄(행 투영).
    """
    region = np.ascontiguousarray(ink[:, start:end] if axis == "x" else ink[start:end, :])
    num, _, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    cuts = [(subs[k][1] + subs[k + 1][0]) / 2 for k in range(len(subs) - 1)]
    counted = crossing = total = 0
    for i in range(1, num):
        x, y, comp_w, comp_h, area = (int(v) for v in stats[i])
        total += area
        if (comp_h if axis == "x" else comp_w) > 2.5 * (end - start):
            continue
        lo, hi = (x, x + comp_w) if axis == "x" else (y, y + comp_h)
        counted += area
        if any(lo < cut - 1 and hi > cut + 1 for cut in cuts):
            crossing += area
    if counted <= 0 or counted < 0.3 * total:
        return False
    return crossing >= _SPLIT_CROSSING_SHARE * counted


def refined_bands(profile, cross_len, ink=None, axis=None):
    """거친 밴드 내부를 자기 피크 40%로 재절단 (후리가나·병합 줄 분리).

    글자 내부 획 틈으로 인한 과분할(최대 하위밴드 < 원래의 42%)이면 원래 밴드 유지.
    ink·axis가 오면 나눔선이 글자를 가로지르는 재절단도 하지 않는다 (_split_cuts_through_glyphs).
    재절단하지 않은 밴드는 잉크 없는 틈에 붙은 옅은 조각을 떼어 본다 (_split_side_parts) — 축의 75%를 넘는 밴드는
    줄 구조가 없는 덩어리라 그대로 둔다.
    """
    out = []
    for a, b in _coarse_bands(profile, max(2.0, 0.03 * cross_len)):
        segment = profile[a:b]
        sub = _coarse_bands(segment, max(2.0, 0.40 * segment.max()), merge_gap=1)
        if len(sub) >= 2 and max(e - s for s, e in sub) >= 0.42 * (b - a) and not (
                ink is not None and _split_cuts_through_glyphs(ink, axis, a, b, sub)):
            out.extend((a + s, a + e) for s, e in sub)
        elif b - a <= 0.75 * cross_len:
            out.extend((a + s, a + e) for s, e in _split_side_parts(segment))
        else:
            out.append((a, b))
    return out


# 거친 밴드는 2px 틈을 이어 붙여 본문 단(줄)에 바짝 붙은 후리가나까지 한 띠로 잡는다. 후리가나가 옅으면 피크 40% 재절단에도
# 갈리지 않아 띠가 본문 글자보다 30~50% 넓어진다 — 잉크 없는 틈으로 나뉜 조각 가운데 가장 진한 조각보다 폭이 이 배 이하이고
# 피크가 이 배 이하인 조각은 따로 띠로 뗀다
_SIDE_PART_WIDTH = 0.62
_SIDE_PART_PEAK = 0.6
_SIDE_GROUP_SPREAD = 1.6  # 떼고 남은 본문 띠끼리 폭이 이 배 넘게 다르면 단(줄) 구조가 아니라 보고 떼지 않는다


def _split_side_parts(segment):
    """밴드 하나(segment)를 잉크 없는 틈으로 나눠, 가장 진한 조각보다 좁고 옅은 조각(후리가나·부스러기)을 떼어 낸 밴드 목록.

    뗀 조각도 3px 이상이면 따로 밴드로 남긴다 (후리가나 찾기가 쓴다). 남은 조각은 이어진 것끼리 한 밴드로 묶는다.
    """
    whole = [(0, len(segment))]
    parts = _coarse_bands(segment, 0.0, merge_gap=0, min_size=1)
    if len(parts) < 2:
        return whole
    peaks = [float(segment[s:e].max()) for s, e in parts]
    main = int(np.argmax(peaks))
    main_width = parts[main][1] - parts[main][0]
    side = [e - s <= _SIDE_PART_WIDTH * main_width and peak <= _SIDE_PART_PEAK * peaks[main]
            for (s, e), peak in zip(parts, peaks)]
    if not any(side):
        return whole
    bands, groups, group = [], [], None
    for (s, e), is_side in zip(parts, side):
        if not is_side:
            group = (group[0], e) if group else (s, e)
            continue
        if group:
            bands.append(group)
            groups.append(group[1] - group[0])
            group = None
        if e - s >= 3:
            bands.append((s, e))
    if group:
        bands.append(group)
        groups.append(group[1] - group[0])
    if len(groups) >= 2 and max(groups) > _SIDE_GROUP_SPREAD * min(groups):
        return whole
    return bands


def band_score(profile, cross_len):
    """이 축이 '텍스트 줄/컬럼' 축일 그럴듯함: 밴드 수 × 두께 균일성."""
    sizes = [e - s for s, e in refined_bands(profile, cross_len)]
    if not sizes:
        return -1.0
    main = max(sizes)
    majors = [s for s in sizes if s >= main * 0.55]
    if not majors:
        return -1.0
    uniformity = 1.0 - min(1.0, float(np.std(majors)) / max(np.mean(majors), 1e-6))
    return len(majors) * (0.5 + 0.5 * uniformity)


# 기존 모듈과의 호환 이름은 그 모듈에서 재노출한다.
coarse_bands = _coarse_bands
SPLIT_CROSSING_SHARE = _SPLIT_CROSSING_SHARE
split_cuts_through_glyphs = _split_cuts_through_glyphs
SIDE_PART_WIDTH = _SIDE_PART_WIDTH
SIDE_PART_PEAK = _SIDE_PART_PEAK
SIDE_GROUP_SPREAD = _SIDE_GROUP_SPREAD
split_side_parts = _split_side_parts
