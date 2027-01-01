"""잉크 기하 측정으로 원문 글자의 기울기를 재고, 후리가나 읽기(src/furigana.py)가 쓰는 줄·단 밴드를 나눈다.

원문 글자 크기와 획 굵기는 크기·굵기 모델(src/size_model.py)이 잰다.

- OTSU 이진화 + 극성 자동 반전 (흰 글자/검은 배경 대응)
- 투영 밴드: 거친 밴드를 피크의 40%로 재절단해 후리가나·병합 줄 분리
  (나눔선이 글자를 가로지르면 글자 안 획 틈이라 나누지 않는다). 재절단이 안 되면 잉크 없는 틈 너머의 좁고 옅은
  조각(본문 단에 바짝 붙은 후리가나)을 떼어 낸다
"""
import itertools
import math
import re

import cv2
import numpy as np

from src.glyph_bands import band_score as band_score, refined_bands as refined_bands


def ink_mask(gray):
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 140:  # 영역 대부분이 잉크 판정 → 흰 글자/어두운 배경 → 극성 반전
        ink = 255 - ink
    return ink


# 기울기 측정 문턱
_TILT_SEARCH_LIMIT = 30        # 찾는 범위 ±도 (2도 간격으로 찾고 0.5도로 다듬는다)
_TILT_MAX = 28.0               # 이보다 크면 그림·효과음의 선을 잡은 것일 수 있어 _steep_tilt로 따로 확인한다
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
# 글자 조각이 3~5개뿐인 글(두세 글자 이름표·버튼, 글자와 판이 한 덩어리로 잡힌 글)은 옆으로 긴 한 줄일 때만 잰다 —
# 정사각형에 가까운 한두 글자나 세로로 쓴 짧은 글은 글자 모양만으로도 선명해지는 각도가 생긴다
_SHORT_ROW_MIN_PIECES = 3
_SHORT_ROW_MIN_ASPECT = 1.5    # 기울기만큼 되돌린 글자 덩어리의 가로 ÷ 세로
_SHORT_ROW_MIN_TILT = 5.0
_SHORT_ROW_MIN_GAIN = 1.10
_SHORT_ROW_STROKE_AGREE = (0.5, 1.8)
_SHORT_ROW_MIN_CONCENTRATION = 0.15
# _TILT_MAX를 넘는 기울기는 비스듬한 팻말·꼬리표의 글이거나 획·그림의 선이다. 글은 줄과 획이 함께 돌아가므로 글자 조각이
# 넉넉하고, 줄이 훨씬 선명해지고, 획도 뚜렷이 같은 쪽으로 기운 글만 그 각도로 본다. 한 글자는 줄이 없어 재지 않고, 45도에서
# 5도 안쪽은 가로줄과 세로줄을 가를 수 없어 재지 않는다
_STEEP_SEARCH_LIMIT = 44
_STEEP_MAX = 40.0
_STEEP_MIN_GAIN = 1.5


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


# 다른 모듈도 쓰는 기존 계산을 정식 이름으로 노출한다.
glyph_ink = _glyph_ink


def _projection_tilt(ink, limit=_TILT_SEARCH_LIMIT):
    """후보 각도로 돌렸을 때 행·열 투영이 가장 선명해지는(줄·단이 가로·세로로 선) 각도의 부호 반전.

    (기울기(렌더러 규약), 0도 대비 선명도 이득). limit은 찾는 범위 ±도.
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
        # uint8 영상 한 장의 누적합에서 마지막 행·열을 차분하면 두 축의 정수 합이 같다.
        # 원래 최대 320px이므로 CV_32S는 넘치지 않는다. 다른 자료형은 기존 경로로 잰다.
        integral = (np.empty((ph + 1, pw + 1), dtype=np.int32)
                    if todo and padded.dtype == np.uint8 and padded.ndim == 2 and max(ph, pw) <= 320 else None)
        for i, angle in enumerate(todo):
            rotated = padded
            if angle:
                matrix = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1.0)
                rotated = cv2.warpAffine(padded, matrix, (pw, ph))
            if integral is None:
                cv2.reduce(rotated, 1, cv2.REDUCE_SUM, dst=rows[i, :, None], dtype=cv2.CV_32S)
                cv2.reduce(rotated, 0, cv2.REDUCE_SUM, dst=cols[i, None, :], dtype=cv2.CV_32S)
            else:
                cv2.integral(rotated, sum=integral, sdepth=cv2.CV_32S)
                np.subtract(integral[1:, -1], integral[:-1, -1], out=rows[i])
                np.subtract(integral[-1, 1:], integral[-1, :-1], out=cols[i])
        values = np.var(rows, axis=1) + np.var(cols, axis=1)
        sharpness.update(zip(todo, map(float, values)))

    measure([0.0] + [float(a) for a in range(-limit, limit + 1, 2) if a])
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


def _turned_size(glyphs, tilt):
    """기울기만큼 되돌린 글자 덩어리의 (가로, 세로)."""
    ys, xs = np.nonzero(glyphs)
    a = math.radians(tilt)
    turned_x = xs * math.cos(a) - ys * math.sin(a)
    turned_y = xs * math.sin(a) + ys * math.cos(a)
    return turned_x.max() - turned_x.min() + 1, turned_y.max() - turned_y.min() + 1


def _is_column(glyphs, tilt):
    """기울기만큼 되돌린 글자 덩어리가 세로로 길면 세로쓰기."""
    width, height = _turned_size(glyphs, tilt)
    return height > width * 1.15


def _short_row_tilt(gray, glyphs, pieces):
    """글자 조각이 적은 가로 한 줄의 기울기 — 줄과 획이 함께 기울었을 때만, 아니면 0 (_SHORT_ROW_*)."""
    if pieces < _SHORT_ROW_MIN_PIECES:
        return 0.0
    tilt, gain = _projection_tilt(glyphs)
    if not _SHORT_ROW_MIN_TILT <= abs(tilt) <= _TILT_MAX or gain < _SHORT_ROW_MIN_GAIN:
        return 0.0
    width, height = _turned_size(glyphs, tilt)
    if width < _SHORT_ROW_MIN_ASPECT * height:
        return 0.0
    stroke, concentration = _stroke_tilt(gray, glyphs)
    if (concentration < _SHORT_ROW_MIN_CONCENTRATION
            or not _SHORT_ROW_STROKE_AGREE[0] <= stroke / tilt <= _SHORT_ROW_STROKE_AGREE[1]):
        return 0.0
    return tilt


def _steep_tilt(gray, glyphs, pieces, letters):
    """_TILT_MAX보다 크게 기운 글의 기울기 — 글자 조각의 줄과 획이 함께 뚜렷이 기울었을 때만, 아니면 0 (_STEEP_*)."""
    if pieces < _TILT_GLYPH_MIN_PIECES or letters == 1:
        return 0.0
    tilt, gain = _projection_tilt(glyphs, _STEEP_SEARCH_LIMIT)
    if not _TILT_MAX < abs(tilt) <= _STEEP_MAX or gain < _STEEP_MIN_GAIN:
        return 0.0
    stroke, concentration = _stroke_tilt(gray, glyphs)
    if (concentration < _SHORT_ROW_MIN_CONCENTRATION
            or not _SHORT_ROW_STROKE_AGREE[0] <= stroke / tilt <= _SHORT_ROW_STROKE_AGREE[1]):
        return 0.0
    return tilt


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


def _unless_dots_upright(tilt, ink):
    """잰 기울기 — 말줄임표의 점 줄이 가로·세로로 똑바르면 0 (_ellipsis_lean)."""
    if tilt:
        lean = _ellipsis_lean(ink)
        if lean is not None and lean <= _DOTS_UPRIGHT_MAX and lean < _DOTS_UPRIGHT_SHARE * abs(tilt):
            return 0.0
    return tilt


def estimate_text_angle(crop_pil, letters=None) -> float:
    """원문 글의 기울기(°, 렌더러 규약: 양수 = 반시계)를 잰다. 기울지 않았거나 잴 수 없으면 0.

    - 줄 기울기: 행·열 투영이 가장 선명해지는 각도. 0도보다 8% 넘게 선명해져야 믿는다. 잉크 조각이
      6개 미만이면(흰 테두리로 글자가 이어진 글 등) 바탕을 뺀 글자 조각으로 재고, 획 방향도 같아야 믿는다.
      잉크에 글자 말고 다른 것이 섞여(검은 띠·간판·톤, 흰 글자) 줄 기울기가 안 잡혔을 때도 획이 기울어 있으면
      글자 조각으로 한 번 더 잰다 (_GLYPH_RETRY_*).
    - 세로쓰기인데 획 방향이 줄 기울기와 맞지 않고 줄이 조금만(_COLUMN_MIN_TILT 미만) 비스듬하면 0 — 손글씨의 줄이
      흐른 것이라, 따라 기울이면 원문에 없던 기울기가 된다. 그보다 크게 기울었으면 말풍선·상자째 돌린 글로 보고 따른다.
      가로쓰기는 줄 기울기를 따른다 (비스듬한 간판·올라가는 대사).
    - 28도를 넘으면 그림·효과음의 선을 잡은 것일 수 있어, 줄과 획이 함께 뚜렷이 기운 글만 따르고 아니면 0 (_steep_tilt).
    - 말줄임표의 점 줄이 가로·세로로 똑바르면 0 (_ellipsis_lean) — 돌려 그린 글은 점 줄도 같이 돈다.
    글자 조각이 3~5개뿐이면 옆으로 긴 한 줄이고 줄과 획이 함께 5도 넘게 기울었을 때만 그 기울기를 쓴다 (_short_row_tilt).
    글자 1~2개짜리 크롭은 기준선이 없어 0이 된다. letters는 부호를 뺀 글자 수 (모르면 None).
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
        return _unless_dots_upright(_short_row_tilt(gray, glyphs, pieces), ink)
    tilt, gain = _projection_tilt(ink if by_ink else glyphs)
    if not by_ink and gain < _TILT_GLYPH_MIN_GAIN:
        return 0.0
    if by_ink and gain >= _TILT_MIN_GAIN:
        # 정상 투영은 2~5도 사이 세로쓰기에서만 획 검사가 필요하다.
        if abs(tilt) > _TILT_MAX:
            return _unless_dots_upright(_steep_tilt(gray, glyphs, pieces, letters), ink)
        if 2 < abs(tilt) < _COLUMN_MIN_TILT and _is_column(glyphs, tilt):
            stroke, concentration = _stroke_tilt(gray, glyphs)
            if not (_STROKE_AGREE[0] <= stroke / tilt <= _STROKE_AGREE[1]
                    and concentration >= _STROKE_MIN_CONCENTRATION):
                return 0.0
    else:
        if by_ink and _overlap(ink, glyphs) >= _GLYPH_RETRY_MAX_OVERLAP:
            return 0.0
        if by_ink and pieces < _TILT_GLYPH_MIN_PIECES:
            return _unless_dots_upright(_short_row_tilt(gray, glyphs, pieces), ink)
        stroke, concentration = _stroke_tilt(gray, glyphs)
        if by_ink:
            if concentration < _STROKE_MIN_CONCENTRATION or abs(stroke) < _GLYPH_RETRY_MIN_STROKE_TILT:
                return 0.0
            tilt, gain = _projection_tilt(glyphs)
        if abs(tilt) > _TILT_MAX:
            return _unless_dots_upright(_steep_tilt(gray, glyphs, pieces, letters), ink)
        if gain < _TILT_GLYPH_MIN_GAIN or abs(tilt) <= 1e-6:
            return 0.0
        if not (_STROKE_AGREE[0] <= stroke / tilt <= _STROKE_AGREE[1]
                and concentration >= _STROKE_MIN_CONCENTRATION):
            return 0.0
    return _unless_dots_upright(tilt, ink)


_BODY_MIN_TILT = 10  # 몸통이 축에서 이 각도 이상 벗어날 때만 보완한다


def _row_body_angle(labels, ids, x, y, area):
    """좌우 잉크 중심을 잇는 선이 양 끝 몸통과 같은 쪽으로 기울었으면, 몸통의 투영이 가장 선명해지는 각도를 돌려준다."""
    h, w = labels.shape
    bodies = area >= 0.25 * area.max()
    x, y = x[bodies], y[bodies]
    if np.ptp(x) < 0.35 * w:
        return None
    rows, cols = np.nonzero(np.isin(labels, ids))
    left = cols < (cols.min() + cols.max()) / 2
    slope = (rows[~left].mean() - rows[left].mean()) / (cols[~left].mean() - cols[left].mean())
    angle = math.degrees(math.atan(slope))
    if not _BODY_MIN_TILT <= abs(angle) <= _TILT_MAX:
        return None
    # 여러 줄이 어긋나거나 작은 부호만 치우친 경우를 뺀다.
    body = math.degrees(math.atan2(y[x.argmax()] - y[x.argmin()], np.ptp(x)))
    if np.std(rows - slope * cols) > 0.22 * h or not 0.5 <= body / angle <= 1.7:
        return None
    # 줄마다 길이나 자리가 다르면 반듯한 글도 좌우 중심이 어긋난다 — 같은 쪽으로 돌렸을 때 줄이 선명해지지 않으면 기운 글이 아니다.
    # 가장 선명한 각도가 찾는 범위의 끝이면 봉우리를 찾지 못한 것이다.
    tilt, gain = _projection_tilt(np.isin(labels, ids).astype(np.uint8) * 255)
    if gain < _TILT_GLYPH_MIN_GAIN or abs(tilt) >= _TILT_SEARCH_LIMIT or tilt * angle >= 0:
        return None
    return round(max(-_TILT_MAX, min(_TILT_MAX, tilt)))


def _column_body_angle(x, y, area, size):
    """이웃한 몸통이 같은 세로축에 놓이는 정도를 각도별로 합산한다."""
    # 한 글자 안에서 좌우로 갈라진 두 조각은 중심을 합친다.
    near = (abs(x[:, None] - x) < 0.8 * size) & (abs(y[:, None] - y) < 0.45 * size)
    pair = near.sum(axis=1) == 2
    i, j = np.where(np.triu(near & pair[:, None] & pair, 1))
    if len(i):
        keep = np.ones(len(x), bool)
        keep[i] = keep[j] = False
        x = np.r_[x[keep], (x[i] + x[j]) / 2]
        y = np.r_[y[keep], (y[i] + y[j]) / 2]
        area = np.r_[area[keep], area[i] + area[j]]

    gap = y[:, None] - y
    i, j = np.where((gap > 0.7 * size) & (gap < 3.5 * size))
    angles = np.arange(-_TILT_SEARCH_LIMIT, _TILT_SEARCH_LIMIT + 1)
    # 아래로 갈수록 오른쪽으로 움직이는 열은 가로로 옮기면 오른쪽이 올라간다.
    drift = x[i] - x[j] - np.tan(np.radians(angles[:, None])) * (y[i] - y[j])
    support = np.maximum(0, 1 - (drift / (0.4 * size)) ** 2)
    scores = support @ np.sqrt(np.minimum(area[i], area[j]))
    best = scores.argmax()
    if not _BODY_MIN_TILT <= abs(angles[best]) <= _TILT_MAX:
        return None
    if scores[best] <= 1.8 * scores[_TILT_SEARCH_LIMIT]:
        return None
    aligned = support[best] > 0
    if np.union1d(i[aligned], j[aligned]).size < 6:
        return None
    return int(angles[best])


_ERASED_CHANGE = 40         # 원고와 지운 그림의 채널 차이가 이보다 크면 지워진 글자
_ERASED_MIN_PX = 20
_ERASED_TAILS = (0.02, 0.98)  # 글자에서 떨어진 자국이 가운데를 밀지 않도록 위아래 끝에서 버릴 몫


def source_ink_middle(original, background, box):
    """원고에서 지워진 글자의 위 끝과 아래 끝 사이 가운데 (쪽 y). 지워진 글자가 없으면 None."""
    if original is None or background is None or original.shape != background.shape:
        return None
    x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
    if min(original[y1:y2, x1:x2].shape[:2]) < 1:
        return None
    change = cv2.absdiff(original[y1:y2, x1:x2], background[y1:y2, x1:x2]).max(axis=2) > _ERASED_CHANGE
    seen = np.cumsum(change.sum(axis=1))
    if seen[-1] < _ERASED_MIN_PX:
        return None
    top, bottom = np.searchsorted(seen, [share * seen[-1] for share in _ERASED_TAILS])
    return y1 + (int(top) + int(bottom) + 1) / 2


_KANJI_PAIR = re.compile("[\u3400-\u4dbf\u4e00-\u9fff]{2}")
_PAIR_CHANGE = 64       # 원고와 지운 그림의 밝기 차이가 이보다 크면 지워진 글자
_PAIR_MIN_GAIN = 1.25   # 반듯한 두 글자는 어느 쪽으로 돌려도 이만큼 선명해지지 않는다


def _kanji_pair_angle(gray, clean):
    """한자 두 글자의 줄이 가장 선명해지는 각도. 뚜렷하게 기울지 않았으면 None."""
    letters = (cv2.absdiff(gray, clean) > _PAIR_CHANGE).astype(np.uint8) * 255
    if np.count_nonzero(letters) < _ERASED_MIN_PX:
        return None
    tilt, gain = _projection_tilt(letters, _STEEP_SEARCH_LIMIT)
    if gain < _PAIR_MIN_GAIN or abs(tilt) < _BODY_MIN_TILT:
        return None
    return round(max(-_STEEP_MAX, min(_STEEP_MAX, tilt)))


def _erased_row_angle(gray, clean):
    """지워진 글자만 흰 종이에 옮겨 잰 가로 한 줄의 기울기. 줄과 획이 함께 기울지 않았으면 0 (_short_row_tilt).

    글자와 함께 잘려 들어온 칸 선·띠는 지운 그림에도 그대로 있어 여기서는 빠진다."""
    change = cv2.absdiff(gray, clean)
    change[change < _ERASED_CHANGE] = 0
    letters = 255 - change
    glyphs, pieces = _glyph_ink(letters)
    if glyphs is None:
        return 0
    return round(_unless_dots_upright(_short_row_tilt(letters, glyphs, pieces), ink_mask(letters)))


def freeform_body_angle(original, background, box, current, text="", row_size=None):
    """원고에서 지워진 글자로 가로 식자의 회전각을 보완한다. text는 원문.

    한자 두 글자는 _kanji_pair_angle로만 잰다. 몸통으로 기울기를 찾지 못한 옆으로 긴 글은 지워진 글자만으로 다시 잰다.
    row_size(원문 글자 크기)를 주면 원문이 한 줄일 때만 그렇게 한다 — 기운 종이나 띠에 얹힌 여러 줄은 종이와 띠의 변을 재서
    놓는 뒤 단계에 맡긴다."""
    if abs(current) >= _BODY_MIN_TILT or original.shape != background.shape:
        return current
    x1, y1, x2, y2 = (max(0, round(v)) for v in box[:4])
    crop = original[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    if min(h, w) < 16:
        return current
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    clean = cv2.cvtColor(background[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    pair = bool(_KANJI_PAIR.fullmatch(re.sub(r"\W", "", text)))
    angle = (_kanji_pair_angle(gray, clean) if pair else None) or _body_angle(gray, clean, current)
    if angle or pair or w <= h:
        return angle
    angle = _erased_row_angle(gray, clean)
    if angle and row_size and slanted_row_count(original, background, box, angle, row_size) != 1:
        return current
    return angle


def _body_angle(gray, clean, current):
    """지워진 글자 몸통의 줄이나 단이 기운 각도. 찾지 못하면 current."""
    h, w = gray.shape
    if w > h and (w < 1.2 * h or current):
        return current
    ink = ink_mask(gray)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    # 그대로 남은 배경선, 상자에 잘린 획, 가느다란 직선을 뺀다.
    change = np.bincount(labels.ravel(), cv2.absdiff(clean, gray).ravel())
    x, y, a, b, area = stats.T
    ids = np.flatnonzero((area >= 6) & (change >= 64 * area) & (x > 0) & (y > 0)
                         & (x + a < w) & (y + b < h) & (np.minimum(a, b) >= 0.18 * np.maximum(a, b))
                         & (area >= 0.16 * a * b))
    if len(ids) < 2:
        return current
    ids = ids[area[ids] >= 0.1 * area[ids].max()]
    # 상자에 비해 몸통이 너무 적으면 글자가 아니라 티끌만 남은 것이다.
    if not 2 <= len(ids) <= 64 or area[ids].sum() < max(40, 0.01 * h * w):
        return current
    x, y, a, b, area = stats[ids].T
    cx, cy = x + a / 2, y + b / 2
    if w > h:
        angle = _row_body_angle(labels, ids, cx, cy, area)
    elif len(ids) >= 6:
        angle = _column_body_angle(cx, cy, area, np.median(np.maximum(a, b)))
        if angle and current * angle > 0:
            return current
        # 단마다 길이나 시작 높이가 다르면 반듯한 글도 옆 단의 글자끼리 비스듬히 줄을 선다 — 돌리지 않은 몸통의 줄이 가장
        # 선명하면 기운 글이 아니다.
        if angle and not _projection_tilt(np.isin(labels, ids).astype(np.uint8) * 255)[0]:
            return current
    else:
        return current
    return _unless_dots_upright(angle, ink) or current


def slanted_row_start(original, background, box, angle):
    """기운 가로 글의 원문이 시작하던 자리 (쪽 x, y) — angle만큼 되돌려 세운 글자들의 왼쪽 끝에서 위아래 가운데. 지워진 글자가
    없으면 None."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
    before, after = original[y1:y2, x1:x2], background[y1:y2, x1:x2]
    if before.shape != after.shape or min(before.shape[:2]) < 1:
        return None
    gone = cv2.absdiff(before, after).max(axis=2) > _ERASED_CHANGE
    if np.count_nonzero(gone) < _ERASED_MIN_PX:
        return None
    # 상자에 걸친 그림도 가장자리가 함께 지워진다 — 글자와 밝기가 같은 그림이 바로 곁에 남은 조각은 글자가 아니다
    before, after = (cv2.cvtColor(part, cv2.COLOR_RGB2GRAY).astype(np.int16) for part in (before, after))
    kept = np.abs(after - np.median(before[gone])) < np.abs(after - np.median(after[gone]))
    _, labels = cv2.connectedComponents(gone.astype(np.uint8))
    beside = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    letters = gone & ~np.isin(labels, labels[gone & beside])
    if np.count_nonzero(letters) < _ERASED_MIN_PX:
        letters = gone
    rows, cols = np.nonzero(letters)
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    along = np.partition(cols * cos - rows * sin, _ERASED_MIN_PX - 1)[_ERASED_MIN_PX - 1]
    level = np.quantile(cols * sin + rows * cos, _ERASED_TAILS).mean()
    return x1 + float(along * cos + level * sin), y1 + float(level * cos - along * sin)


def slanted_row_count(original, background, box, angle, size):
    """기운 가로 글에서 지운 잉크를 angle만큼 되돌려 세운 원문 줄 수. 지운 잉크가 없으면 None."""
    x1, y1, x2, y2 = (max(0, round(v)) for v in box[:4])
    rows, cols = np.nonzero(cv2.absdiff(original[y1:y2, x1:x2], background[y1:y2, x1:x2]).max(axis=2) > 48)
    if len(rows) < 30:
        return None
    turn = math.radians(angle)
    level = cols * math.sin(turn) + rows * math.cos(turn)
    amount = np.bincount((level - level.min()).astype(int)).astype(float)
    filled = np.concatenate(([False], amount > 0.12 * np.percentile(amount, 95), [False]))
    edges = np.flatnonzero(filled[1:] != filled[:-1])
    # 두 줄이 붙어 한 덩어리면 글자 크기로 나눠 센다. 후리가나와 티끌처럼 잉크가 적은 덩어리는 줄이 아니다.
    count = sum(max(1, round((end - start) / (1.3 * size))) for start, end in zip(edges[::2], edges[1::2])
                if amount[start:end].sum() >= 0.15 * amount.sum())
    return count or None
