"""잉크 기하 측정으로 원문 글자의 기울기를 재고, 후리가나 읽기(src/furigana.py)가 쓰는 줄·단 밴드를 나눈다.

원문 글자 크기와 획 굵기는 크기·굵기 모델(src/size_model.py)이 잰다.

- OTSU 이진화 + 극성 자동 반전 (흰 글자/검은 배경 대응)
- 투영 밴드: 거친 밴드를 피크의 40%로 재절단해 후리가나·병합 줄 분리
  (나눔선이 글자를 가로지르면 글자 안 획 틈이라 나누지 않는다). 재절단이 안 되면 잉크 없는 틈 너머의 좁고 옅은
  조각(본문 단에 바짝 붙은 후리가나)을 떼어 낸다
"""
import itertools
import math

import cv2
import numpy as np


def ink_mask(gray):
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 140:  # 영역 대부분이 잉크 판정 → 흰 글자/어두운 배경 → 극성 반전
        ink = 255 - ink
    return ink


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


# 기울기 측정 문턱
_TILT_SEARCH_LIMIT = 30        # 찾는 범위 ±도 (2도 간격으로 찾고 0.5도로 다듬는다)
_TILT_MAX = 28.0               # 이보다 크면 글이 아니라 그림·효과음의 선을 잡은 것으로 본다
_TILT_MIN_GAIN = 1.08          # 0도 대비 투영 선명도 이득
_TILT_GLYPH_MIN_GAIN = 1.05    # 글자 조각만으로 잴 때의 이득 (획 방향도 같은 쪽이어야 한다)
_TILT_GLYPH_MIN_PIECES = 6
_STROKE_AGREE = (0.25, 2.5)    # 획 기울기 / 줄 기울기 — 획 방향은 굽은 획·사선 획 때문에 실제보다 작게 나온다
_STROKE_MIN_CONCENTRATION = 0.10
# 세로쓰기에서 획 방향이 줄 기울기를 뒷받침하지 않을 때, 줄 기울기가 이보다 작으면 손글씨의 비스듬한 줄로 보고 0으로 둔다.
# 이 이상이면 말풍선·상자째 돌려 그린 글이다 — 손글씨는 획이 굽어 획 방향이 줄 기울기와 맞게 나오지 않는다
_COLUMN_MIN_TILT = 5.0
# 잉크 전체로 잰 줄 기울기가 이득 문턱에 못 미쳤을 때, 잉크가 글자 조각과 이만큼도 겹치지 않고(검은 띠·간판·톤이 섞였거나
# 흰 글자라 극성이 반대) 획 방향이 이 각도 이상 기울어 있으면 글자 조각만으로 다시 잰다
_GLYPH_RETRY_MAX_OVERLAP = 0.9
_GLYPH_RETRY_MIN_STROKE_TILT = 1.0


def _glyph_ink(gray):
    """바탕·검은 띠·칸 테두리를 뺀 글자 잉크(0/255)와 글자 조각 수. 글자가 없으면 (None, 0).

    크롭 테두리를 차지한 쪽을 바탕으로 보고, 반대쪽에서 글자가 안 나오면(흰 여백 안 검은 띠 위의 흰 글자 등)
    반대 극성으로 다시 본다.
    """
    h, w = gray.shape
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    border = np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]])
    first = dark if border.mean() < 127 else 255 - dark
    min_area = max(12.0, 0.0004 * h * w)
    for mask in (first, 255 - first):
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = []
        for i in range(1, num):
            x, y, comp_w, comp_h, area = (int(v) for v in stats[i])
            if area < min_area:
                continue
            touches = int(x <= 0) + int(y <= 0) + int(x + comp_w >= w) + int(y + comp_h >= h)
            if touches >= 2 and (comp_w > 0.5 * w or comp_h > 0.5 * h):
                continue  # 크롭 테두리에 걸친 큰 덩어리 = 바탕·칸 테두리
            if comp_w >= 0.92 * w and comp_h >= 0.92 * h:
                continue
            if area > 0.1 * h * w and area > 0.8 * comp_w * comp_h:
                continue  # 꽉 찬 큰 덩어리 = 검은 띠·상자 (글자는 이만큼 꽉 차지 않는다)
            keep.append(i)
        if keep and stats[keep, cv2.CC_STAT_AREA].sum(dtype=np.int64) >= max(40, 0.01 * h * w):
            selected = np.zeros(num, np.uint8)
            selected[keep] = 255
            return selected[labels], len(keep)
    return None, 0


def _projection_tilt(ink):
    """후보 각도로 돌렸을 때 행·열 투영이 가장 선명해지는(줄·단이 가로·세로로 선) 각도의 부호 반전.

    (기울기(렌더러 규약), 0도 대비 선명도 이득).
    """
    h, w = ink.shape
    pad = int(0.3 * max(h, w))
    padded = cv2.copyMakeBorder(ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if max(padded.shape) > 320:
        scale = 320 / max(padded.shape)
        padded = cv2.resize(
            padded, (int(padded.shape[1] * scale), int(padded.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    ph, pw = padded.shape

    # 한 각도당 정수 합은 320×255 이하. 각 축별로 연속된 행을 만들어 기존 float64 분산을 일괄 계산한다.
    # 거친 탐색과 세부 탐색에서 겹친 각도는 재측정하지 않는다. 동률은 원래 순서의 첫 값이다.
    sharpness = {}

    def measure(angles):
        todo = [a for a in angles if a not in sharpness]
        rows = np.empty((len(todo), ph), np.int32)
        cols = np.empty((len(todo), pw), np.int32)
        for i, angle in enumerate(todo):
            rotated = padded
            if angle:
                matrix = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1.0)
                rotated = cv2.warpAffine(padded, matrix, (pw, ph))
            cv2.reduce(rotated, 1, cv2.REDUCE_SUM, dst=rows[i, :, None], dtype=cv2.CV_32S)
            cv2.reduce(rotated, 0, cv2.REDUCE_SUM, dst=cols[i, None, :], dtype=cv2.CV_32S)
        values = np.var(rows, axis=1) + np.var(cols, axis=1)
        sharpness.update(zip(todo, map(float, values)))

    measure([0.0] + [float(a) for a in range(-_TILT_SEARCH_LIMIT, _TILT_SEARCH_LIMIT + 1, 2) if a])
    best_angle = max(sharpness, key=sharpness.get)
    measure([best_angle + step * 0.5 for step in range(-4, 5)])
    best_angle = max(sharpness, key=sharpness.get)
    return -best_angle, sharpness[best_angle] / max(sharpness[0.0], 1e-6)


def _stroke_tilt(gray, glyphs):
    """글자 조각마다 획 방향(가로·세로 획을 90도로 접은 평균)을 재 조각 크기로 가중 평균한다.

    (기울기(렌더러 규약), 집중도 0~1). 글자 자체가 돌아갔는지 보는 신호라 값보다 줄 기울기와 같은 쪽인지를 본다.
    칸 테두리·집중선처럼 긴 선은 뺀다.
    """
    gray_f = gray.astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(glyphs, connectivity=8)
    if num <= 1:
        return 0.0, 0.0
    typical = float(np.median([max(stats[i][2], stats[i][3]) for i in range(1, num)]))
    kernel = np.ones((3, 3), np.uint8)
    total, weight = 0j, 0.0
    for i in range(1, num):
        x, y, comp_w, comp_h, area = (int(v) for v in stats[i])
        if max(comp_w, comp_h) > 3 * typical and area < 0.25 * comp_w * comp_h:
            continue
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(glyphs.shape[1], x + comp_w + 2), min(glyphs.shape[0], y + comp_h + 2)
        edge = cv2.dilate((labels[y0:y1, x0:x1] == i).astype(np.uint8), kernel) > 0
        mag = magnitude[y0:y1, x0:x1][edge]
        if mag.size < 8:
            continue
        strong = mag > np.percentile(mag, 50)
        theta = np.arctan2(gy[y0:y1, x0:x1][edge][strong], gx[y0:y1, x0:x1][edge][strong])
        mag = mag[strong]
        total += math.sqrt(area) * np.sum(mag * np.exp(4j * theta)) / max(float(np.sum(mag)), 1e-6)
        weight += math.sqrt(area)
    if weight <= 0:
        return 0.0, 0.0
    mean = total / weight
    # 영상 좌표(y 아래)의 각도 → 렌더러 규약(+ = 반시계)
    return float(-np.degrees(np.angle(mean) / 4.0)), float(abs(mean))


def _overlap(ink, glyphs):
    """두 마스크가 겹치는 넓이 ÷ 둘을 합친 넓이."""
    a, b = ink > 0, glyphs > 0
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def _is_column(glyphs, tilt):
    """기울기만큼 되돌린 글자 덩어리가 세로로 길면 세로쓰기."""
    ys, xs = np.nonzero(glyphs)
    a = math.radians(tilt)
    turned_x = xs * math.cos(a) - ys * math.sin(a)
    turned_y = xs * math.sin(a) + ys * math.cos(a)
    return (turned_y.max() - turned_y.min() + 1) > (turned_x.max() - turned_x.min() + 1) * 1.15


# 말줄임표의 점 줄 — 크기가 비슷한 둥근 작은 덩어리 셋이 고른 간격으로 한 줄에 선 것. 글을 돌려 그렸으면 점 줄도 같이
# 돌아가므로, 점 줄이 가로·세로로 똑바르면 줄 기울기는 글자 모양·단끼리 어긋난 높이가 만든 것이다
_DOT_MAX_SIZE = 0.4            # 가장 큰 덩어리 대비 점의 크기
_DOT_MIN_AREA = 9
_DOT_MIN_SQUARE = 0.7          # 점 상자의 짧은 변 ÷ 긴 변
_DOT_MIN_FILL = 0.6            # 점 넓이 ÷ 상자 넓이
_DOT_MAX_COUNT = 12            # 이보다 많으면 톤·무늬로 보고 찾지 않는다
_DOT_SIZE_SPREAD = 1.3         # 세 점의 크기 차
_DOT_GAP = (1.0, 3.5)          # 이웃 점 사이 거리 (점 크기 대비)
_DOT_GAP_SPREAD = 0.25         # 두 간격의 차
_DOT_LINE_OFF = (0.15, 0.5)    # 가운데 점이 양 끝 점을 이은 선에서 벗어나도 되는 거리 (점 크기 대비 + px)
_DOTS_UPRIGHT_MAX = 1.0        # 점 줄이 축에서 이만큼(도) 안으로 벗어났고
_DOTS_UPRIGHT_SHARE = 0.4      # 잰 기울기의 이 배보다 작으면 기울지 않은 글로 본다


def _ellipsis_lean(ink):
    """말줄임표 점 줄이 가로·세로 축에서 벗어난 각도(°, 0 이상) — 점 줄이 없으면 None. 여럿이면 가장 긴 것."""
    num, _, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if num < 4:
        return None
    largest = max(max(int(stats[i][2]), int(stats[i][3])) for i in range(1, num))
    dots = []
    for i in range(1, num):
        _, _, comp_w, comp_h, area = (int(v) for v in stats[i])
        size = max(comp_w, comp_h)
        if (area >= _DOT_MIN_AREA and size <= _DOT_MAX_SIZE * largest and min(comp_w, comp_h) >= _DOT_MIN_SQUARE * size
                and area >= _DOT_MIN_FILL * comp_w * comp_h):
            dots.append((float(centers[i][0]), float(centers[i][1]), float(size)))
    if not 3 <= len(dots) <= _DOT_MAX_COUNT:
        return None
    longest, lean = 0.0, None
    for trio in itertools.combinations(dots, 3):
        sizes = [dot[2] for dot in trio]
        if max(sizes) > _DOT_SIZE_SPREAD * min(sizes):
            continue
        along = 0 if max(d[0] for d in trio) - min(d[0] for d in trio) > max(d[1] for d in trio) - min(d[1] for d in trio) else 1
        first, middle, last = sorted(trio, key=lambda dot: dot[along])
        size = sum(sizes) / 3
        gap_a, gap_b = math.dist(first[:2], middle[:2]), math.dist(middle[:2], last[:2])
        if not _DOT_GAP[0] * size <= gap_a <= _DOT_GAP[1] * size or abs(gap_a - gap_b) > _DOT_GAP_SPREAD * max(gap_a, gap_b):
            continue
        span = math.dist(first[:2], last[:2])
        off = abs((last[0] - first[0]) * (first[1] - middle[1]) - (first[0] - middle[0]) * (last[1] - first[1])) / max(span, 1e-6)
        if off > _DOT_LINE_OFF[0] * size + _DOT_LINE_OFF[1] or span <= longest:
            continue
        dx, dy = abs(last[0] - first[0]), abs(last[1] - first[1])
        longest, lean = span, math.degrees(math.atan2(min(dx, dy), max(dx, dy)))
    return lean


def estimate_text_angle(crop_pil) -> float:
    """원문 글의 기울기(°, 렌더러 규약: 양수 = 반시계)를 잰다. 기울지 않았거나 잴 수 없으면 0.

    - 줄 기울기: 행·열 투영이 가장 선명해지는 각도. 0도보다 8% 넘게 선명해져야 믿는다. 잉크 조각이
      6개 미만이면(흰 테두리로 글자가 이어진 글 등) 바탕을 뺀 글자 조각으로 재고, 획 방향도 같아야 믿는다.
      잉크에 글자 말고 다른 것이 섞여(검은 띠·간판·톤, 흰 글자) 줄 기울기가 안 잡혔을 때도 획이 기울어 있으면
      글자 조각으로 한 번 더 잰다 (_GLYPH_RETRY_*).
    - 세로쓰기인데 획 방향이 줄 기울기와 맞지 않고 줄이 조금만(_COLUMN_MIN_TILT 미만) 비스듬하면 0 — 손글씨의 줄이
      흐른 것이라, 따라 기울이면 원문에 없던 기울기가 된다. 그보다 크게 기울었으면 말풍선·상자째 돌린 글로 보고 따른다.
      가로쓰기는 줄 기울기를 따른다 (비스듬한 간판·올라가는 대사).
    - 28도를 넘으면 글이 아니라 그림·효과음의 선을 잡은 것으로 보고 0.
    - 말줄임표의 점 줄이 가로·세로로 똑바르면 0 (_ellipsis_lean) — 돌려 그린 글은 점 줄도 같이 돈다.
    글자 1~2개짜리 크롭은 기준선이 없어 대개 0이 된다.
    """
    gray = np.array(crop_pil.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    glyphs, pieces = _glyph_ink(gray)
    if glyphs is None:
        return 0.0
    ink = ink_mask(gray)
    num, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # 글자 1~2개(블롭 몇 개)는 어느 각도로 돌려도 '정렬'될 수 있어 선명도 문턱이 무력하다
    by_ink = h >= 24 and w >= 24 and sum(1 for i in range(1, num) if stats[i][4] >= 16) >= 6
    if not by_ink and pieces < _TILT_GLYPH_MIN_PIECES:
        return 0.0  # 획 방향과 무관하게 채택할 수 없는 조각
    tilt, gain = _projection_tilt(ink if by_ink else glyphs)
    if not by_ink and gain < _TILT_GLYPH_MIN_GAIN:
        return 0.0
    if by_ink and gain >= _TILT_MIN_GAIN:
        # 정상 투영은 2~5도 사이 세로쓰기에서만 획 검사가 필요하다.
        if abs(tilt) > _TILT_MAX:
            return 0.0
        if 2 < abs(tilt) < _COLUMN_MIN_TILT and _is_column(glyphs, tilt):
            stroke, concentration = _stroke_tilt(gray, glyphs)
            if not (_STROKE_AGREE[0] <= stroke / tilt <= _STROKE_AGREE[1]
                    and concentration >= _STROKE_MIN_CONCENTRATION):
                return 0.0
    else:
        if by_ink and (pieces < _TILT_GLYPH_MIN_PIECES
                       or _overlap(ink, glyphs) >= _GLYPH_RETRY_MAX_OVERLAP):
            return 0.0
        stroke, concentration = _stroke_tilt(gray, glyphs)
        if by_ink:
            if concentration < _STROKE_MIN_CONCENTRATION or abs(stroke) < _GLYPH_RETRY_MIN_STROKE_TILT:
                return 0.0
            tilt, gain = _projection_tilt(glyphs)
        if abs(tilt) > _TILT_MAX or gain < _TILT_GLYPH_MIN_GAIN or abs(tilt) <= 1e-6:
            return 0.0
        if not (_STROKE_AGREE[0] <= stroke / tilt <= _STROKE_AGREE[1]
                and concentration >= _STROKE_MIN_CONCENTRATION):
            return 0.0
    # 남은 예외는 말줄임표의 방향이다.
    if tilt:
        lean = _ellipsis_lean(ink)
        if lean is not None and lean <= _DOTS_UPRIGHT_MAX and lean < _DOTS_UPRIGHT_SHARE * abs(tilt):
            return 0.0
    return tilt
