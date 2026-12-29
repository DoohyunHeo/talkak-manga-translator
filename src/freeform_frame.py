"""지운 그림에서 확인한 컷 여백과 판 안쪽을 배치·검수에 함께 쓴다."""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    rect: tuple
    width: float
    height: float
    angle: float = 0.0
    center: tuple | None = None
    interior: tuple | None = field(default=None, compare=False, repr=False)


def _paper_slot(paper, mask, contour, origin, box, angle, gap):
    # 구겨진 모서리와 지운 흔적은 바깥 모양을 판단할 때만 무시한다.
    x, y, w, h = box
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    if area <= 0 or mask.sum() < 0.75 * area:
        return None
    turn = cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2]
    points = cv2.approxPolyDP(hull, max(2, h * 0.06), True)[:, 0] @ turn.T
    edges = np.roll(points, -1, axis=0) - points
    span = np.ptp(points, axis=0)
    if (not 4 <= len(points) <= 6 or area < 0.8 * np.prod(span)
            or not all(np.any((edges[:, 0] * sign > 0.7 * span[0])
                              & (abs(edges[:, 1]) < 0.14 * abs(edges[:, 0]))) for sign in (-1, 1))):
        return None
    c, s = turn[0, 0], abs(turn[0, 1])
    width, height = np.array([w*c - h*s, h*c - w*s]) / (c*c - s*s)
    if height < 16 or width < 1.6 * height or not 0.9 * width <= span[0] <= 1.4 * width:
        return None
    # 다른 줄을 덮지 않게 원문 중심 부근에서 실제 종이 면에 내접하는 칸을 고른다.
    center = np.array([x+w/2, y+h/2]) - origin
    half = np.rint([width * 0.6, height * 0.6]).astype(int)
    matrix = np.column_stack((turn, half - turn @ center))
    mask = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1) & (paper >= 128).astype(np.uint8)
    upright = cv2.warpAffine(mask, matrix, tuple(2*half), flags=cv2.INTER_NEAREST)
    cx, cy = half
    left = np.where(upright[:, :cx], 0, np.arange(1, cx+1)).max(axis=1)
    right = np.where(upright[:, cx:], 2*cx, np.arange(cx, 2*cx)).min(axis=1)
    best = None
    for top in range(cy):
        lo = np.maximum.accumulate(left[top:])[cy-top:]
        hi = np.minimum.accumulate(right[top:])[cy-top:]
        rows = np.arange(cy+1, 2*cy+1) - top
        score = np.where((hi-lo >= 0.7*width) & (rows >= 0.65*height), (hi-lo) * rows, 0)
        i = score.argmax()
        if score[i] and (best is None or score[i] > best[0]):
            best = score[i], lo[i], top, hi[i], top+rows[i]
    if best is None:
        return None
    _, l, t, r, b = map(int, best)
    if min(r-l, b-t) <= 2*gap:
        return None
    offset = np.array([(l+r)/2, (t+b)/2]) - half
    if abs(offset[0]) > width/5 or abs(offset[1]) > height/5:
        return None
    target = center + origin + offset @ turn
    inside = cv2.erode(mask, np.ones((2*gap+1, 2*gap+1), np.uint8), borderValue=0)
    ox, oy = origin
    return Frame((ox, oy, ox+mask.shape[1], oy+mask.shape[0]), r-l-2*gap, b-t-2*gap,
                 angle, tuple(target), (inside, ox, oy))


def _tilted(gray, x, y, w, h, gap, expected=None, *, vertical=False):
    # 상자 가운데의 밝은 면이 닫힌 사각형이고 위아래 변이 같은 방향으로 기울었는지 본다.
    left, top = max(0, x - h), max(0, y - h)
    crop = gray[top:y + 2*h, left:x + w + h]
    seed = x + w//2 - left, y + h//2 - top
    dark = expected and crop[seed[1], seed[0]] < 128
    if dark:
        # 어두운 면은 밝은 가는 테두리의 화소 틈을 메우고 안쪽만 잰다.
        crop = cv2.morphologyEx(255 - crop, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        crop = np.where(crop >= (128 if vertical else 96), 255, 0).astype(np.uint8)
    if crop[seed[1], seed[0]] < 210:
        return None
    light = np.ascontiguousarray(crop >= 210, dtype=np.uint8)
    _, _, _, (a, b, rw, rh) = cv2.floodFill(light, None, seed, 2)
    if a == 0 or b == 0 or a + rw == crop.shape[1] or b + rh == crop.shape[0]:
        return None
    if not (0.8*w <= rw <= 1.6*w and 0.7*h <= rh <= 2*h):
        return None
    mask = (light[b:b+rh, a:a+rw] == 2).astype(np.uint8)
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    corners = cv2.approxPolyDP(contour, max(2, h * 0.06), True)
    if len(corners) != 4 or not cv2.isContourConvex(corners) or mask.sum() < 0.9 * cv2.contourArea(corners):
        if expected and not dark:
            return _paper_slot(crop[b:b+rh, a:a+rw], mask, contour, (left+a, top+b), (x, y, w, h), expected, gap)
        return None
    points = corners[:, 0].astype(float)
    sides = np.roll(points, -1, axis=0) - points
    edges = [d for d in sides if abs(d[0]) >= 0.75*w]
    if len(edges) != 2 or edges[0][0] * edges[1][0] >= 0:
        return None
    angles = [-math.degrees(math.atan(dy/dx)) for dx, dy in edges]
    angle = sum(angles) / 2
    valid_angle = 2 < abs(angle) <= 35 if vertical else 3 <= abs(angle) <= 35
    if abs(angles[0] - angles[1]) > 3 or not valid_angle:
        return None
    # 회전 좌표계에서 양쪽 끝 중 더 안쪽의 변까지 쓴다. 검수는 실제 밝은 면을 따른다.
    rotation = cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2]
    if expected:
        # 짧은 두 변도 직각에 가깝고 원문과 방향이 일치하는 닫힌 판만 쓴다.
        upright = sides @ rotation.T
        ends = upright[np.abs(upright[:, 1]) > np.abs(upright[:, 0])]
        if (abs(angle - expected) > 3 or len(ends) != 2
                or np.any(np.abs(ends[:, 0]) > 0.15 * np.abs(ends[:, 1]) + 1)):
            return None
    low, high = np.sort(points @ rotation.T, axis=0)[1:3]
    width, height = high - low - 2*gap
    if width < 0.65*w or height < (12 if expected else 0.5*h):
        return None
    ox, oy = left + a, top + b
    center = tuple((low + high) @ rotation / 2 + [ox, oy])
    inside = cv2.erode(mask, np.ones((2*gap+1, 2*gap+1), np.uint8), borderValue=0)
    if expected:
        offset = (np.array([x+w/2, y+h/2]) - center) @ rotation.T
        c, s = rotation[0, 0], abs(rotation[0, 1])
        source_height = (h*c - w*s) / (c*c - s*s)
        if (not 0.5 * source_height <= height <= 1.6 * source_height
                or abs(offset[0]) > width/4 or abs(offset[1]) > height/4
                or inside.sum() < 0.94 * width * height):
            return None
    return Frame((ox, oy, ox+rw, oy+rh), width, height, angle, center, (inside, ox, oy))


def _margin(gray, x, y, w, h, gap):
    # 상자 안에 들어온 긴 컷선의 바깥쪽이 쪽 끝까지 빈 여백인지 확인한다.
    width = gray.shape[1]
    band = gray[y:y+h]
    for right in (True, False):
        if (x if right else width-x-w) > 0.15*width:
            continue
        start = x + 3*w//4 if right else x
        strip = band[:, start:start + max(1, w//4 + 1)]
        hits = np.flatnonzero((strip < 96).mean(axis=0) >= 0.7)
        if not len(hits):
            continue
        wall = start + int(hits[0] if right else hits[-1])
        l, r = (gap, wall-gap) if right else (wall+gap+1, width-gap)
        if r-l >= w and (band[:, l:r] >= 220).mean() >= 0.95:
            return Frame((l, y, r, y+h), r-l, h)
    return None


def _banner(gray, x, y, w, h, gap):
    # 상자 아래를 가로지르는 선과 양옆을 따라 이어지는 두 줄을 모두 요구한다.
    reach = w//5
    top = y+h-reach
    end = gray[top:y+h+reach, x+reach:x+w-reach]
    hits = np.flatnonzero((end < 96).mean(axis=1) >= 0.8)
    if not len(hits):
        return None
    bottom = top + int(hits[0]) - gap
    pad = max(2, round(w*0.035))
    if bottom-y < 12 or x-reach-pad < 0 or x+w+reach+pad >= gray.shape[1]:
        return None
    rows = np.array_split(gray[y:bottom, x-reach-pad:x+w+reach+pad+1], 12)
    bands = np.array([row.mean(axis=0) for row in rows])
    bounds = []
    for side in (0, w):
        cols = np.arange(side+pad, side+pad+2*reach+1)
        drop = (bands[:, cols-pad] + bands[:, cols+pad])/2 - bands[:, cols]
        pos = drop.argmax(axis=1) + x + side - reach
        good = drop.max(axis=1) >= 40
        if good.mean() < 0.85 or np.ptp(pos[good]) > reach:
            return None
        # 휘어진 변의 가장 안쪽에 맞춘다.
        bounds.append(int(pos[good].min() if side else pos[good].max()))
    l, r = bounds[0]+gap, bounds[1]-gap
    if r-l >= 0.65*w:
        return Frame((l, y, r, bottom), r-l, bottom-y)
    return None


def source_strip(gray, box, angle):
    # 원문 외접 상자에서 회전 전 줄 폭과 높이를 복원한다.
    x, y, r, b = box[:4]
    w, h = r-x, b-y
    if not 3 <= abs(angle) <= 35 or w <= h or min(x, y) < 0 or r > gray.shape[1] or b > gray.shape[0]:
        return None
    center = ((x+r)/2, (y+b)/2)
    turn = cv2.getRotationMatrix2D(center, -angle, 1)
    c, s = turn[0, 0], abs(turn[0, 1])
    width = round((w*c - h*s) / (c*c - s*s))
    height = round((h*c - w*s) / (c*c - s*s))
    if height < 16 or width < 1.8*height:
        return None
    turn[:, 2] += np.array([width, height])/2 - center
    # 원문과 나란한 경계가 위나 아래에 길게 이어질 때만 줄 폭을 제한한다.
    extended = turn.copy()
    extended[1, 2] += height
    band = cv2.warpAffine(gray, extended, (width, 3*height), borderMode=cv2.BORDER_REPLICATE)
    patch = band[height:2*height]
    step = max(2, round(height*0.08))
    delta = band[step:].astype(np.int16) - band[:-step]
    kernel = np.ones((3, 1), np.uint8)
    if not any(cv2.dilate((side * sign >= 72).astype(np.uint8), kernel).mean(axis=1).max() >= 0.9
               for side in (delta[:height], delta[-height:]) for sign in (1, -1)):
        return None
    # 닫힌 판이 아니면 원문 안에서만 바탕이 고른 직사각형을 찾는다.
    light = np.median(patch) >= 160
    clear = (patch >= 160) if light else (patch < 160)
    if clear.mean() < 0.7:
        return None
    sums = cv2.integral(clear.astype(np.uint8))
    best = None
    for rows in range(height, int(0.65*height), -max(1, height//12)):
        for cols in range(width, int(0.65*width), -max(1, width//16)):
            count = sums[rows:, cols:] - sums[:-rows, cols:] - sums[rows:, :-cols] + sums[:-rows, :-cols]
            ys, xs = np.nonzero(count >= 0.99 * rows * cols)
            if not len(xs):
                continue
            distances = ((xs + (cols-width)/2)/width)**2 + ((ys + (rows-height)/2)/height)**2
            i = distances.argmin()
            score = rows * cols * (1 - distances[i])
            if best is None or score > best[0]:
                best = score, int(xs[i]), int(ys[i]), cols, rows
            break
    if not best:
        return None
    _, left, top, cols, rows = best
    origin = np.array([int(x), int(y)])
    target = (np.array([left+cols/2, top+rows/2]) - turn[:, 2]) @ turn[:, :2]
    mask = np.zeros_like(patch)
    mask[top:top+rows, left:left+cols] = 1
    turn[:, 2] += turn[:, :2] @ origin
    rect = int(x), int(y), math.ceil(r), math.ceil(b)
    inside = cv2.warpAffine(mask, turn, (rect[2]-rect[0], rect[3]-rect[1]),
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return Frame(rect, cols-4, rows-4, angle, tuple(target), (inside, *rect[:2]))


_SLAT_ASPECT = 1.5     # 바로 세운 글의 높이가 폭의 이 배 이상이고
_SLAT_COLUMN = 1.5     # 폭이 글자 크기의 이 배 미만일 때만 세로 한 줄로 본다
_SLAT_REACH = 0.5      # 글 양옆에서 판의 테두리를 찾는 거리 ÷ 글자 크기
_SLAT_INSET = 0.15     # 글 상자가 테두리를 품은 만큼 안쪽부터 찾는다 (글 폭에 대한 비율)
_SLAT_DARK = 110       # 이보다 어두운 곳이 테두리다
_SLAT_SHARE = 0.8      # 테두리가 글 높이의 이 비율 이상 이어져야 한다
_SLAT_GROUND = 0.5     # 곧게 선 글의 바탕이 이 비율 넘게 어두우면 테두리를 가릴 수 없다고 본다


def narrow_slat(gray, box, size, angle):
    """좁은 판에 세로 한 줄로 적은 글이 쓸 수 있는 (폭, 높이) — 기울여 세운 판은 바로 세워 잰다. 양옆 가까이에 글과 나란한
    테두리가 둘 다 없으면 None. 판 바탕의 무늬는 가리지 않고, 위아래가 트인 판도 찾는다."""
    x, y, r, b = map(float, box[:4])
    if abs(angle) > 40 or not size:
        return None
    if abs(angle) <= 2:
        angle = 0.0  # 글자 획에서 잰 각도의 오차 — 판은 바로 서 있다
    w, h, lean = r-x, b-y, math.radians(abs(angle))
    c, s = math.cos(lean), math.sin(lean)
    width, height = (w*c - h*s) / (c*c - s*s), (h*c - w*s) / (c*c - s*s)
    if width < 1 or width >= _SLAT_COLUMN * size or height < _SLAT_ASPECT * width:
        return None
    reach, inset = max(6, round(_SLAT_REACH * size)), round(_SLAT_INSET * width)
    center = (x+r)/2, (y+b)/2
    cols, rows = round(width) + 2*reach, round(height)
    turn = cv2.getRotationMatrix2D(center, -angle, 1)
    turn[:, 2] += np.array([cols, rows])/2 - center
    dark = (cv2.warpAffine(gray, turn, (cols, rows), borderValue=255) < _SLAT_DARK).astype(np.uint8)
    if not angle and dark[:, reach + inset:cols - reach - inset].mean() > _SLAT_GROUND:
        return None
    lines = cv2.dilate(dark, np.ones((1, 5), np.uint8)).mean(axis=0) >= _SLAT_SHARE
    left, right = np.flatnonzero(lines[:reach+inset]), np.flatnonzero(lines[cols-reach-inset:])
    if not len(left) or not len(right):
        return None
    # 글자 획이 판보다 더 기울면 글 상자로 편 폭이 좁게 나오므로, 두 테두리 사이가 더 넓으면 그 폭을 쓴다
    return max(width, float(cols - reach - inset + right[0] - left[-1] - 1)), height


def find_frame(gray, box, size, expected=None):
    x, y, right, bottom = map(int, box[:4])
    w, h = right-x, bottom-y
    if min(x, y) < 0 or right > gray.shape[1] or bottom > gray.shape[0] or min(w, h) < 12:
        return None
    gap = max(2, round(0.08 * float(size or 0)))
    if expected:
        if w == h or not 2 < abs(expected) <= 35 or (w > h and abs(expected) < 3):
            return None
        if w < h:
            # 두 축을 맞바꾸면 회전 방향도 뒤집힌다. 안쪽 마스크도 쪽 좌표로 되돌린다.
            flat = _tilted(gray.T, y, x, h, w, max(2, gap // 2), -expected, vertical=True)
            if flat is None or flat.width <= flat.height:
                return None
            top, left, bottom, right = flat.rect
            mask, oy, ox = flat.interior
            return Frame((left, top, right, bottom), flat.height, flat.width, -flat.angle,
                         flat.center[::-1], (mask.T.copy(), ox, oy))
        return _tilted(gray, x, y, w, h, gap, expected)
    if w > h:
        return _tilted(gray, x, y, w, h, gap)
    if h >= 2*w:
        return _margin(gray, x, y, w, h, gap) or _banner(gray, x, y, w, h, gap)
    return None
