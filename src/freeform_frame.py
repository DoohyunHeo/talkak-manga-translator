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


def _tilted(gray, x, y, w, h, gap):
    # 상자 가운데의 밝은 면이 닫힌 사각형이고 위아래 변이 같은 방향으로 기울었는지 본다.
    left, top = max(0, x - h), max(0, y - h)
    crop = gray[top:y + 2*h, left:x + w + h]
    seed = x + w//2 - left, y + h//2 - top
    if crop[seed[1], seed[0]] < 210:
        return None
    light = (crop >= 210).astype(np.uint8)
    _, _, _, (a, b, rw, rh) = cv2.floodFill(light, None, seed, 2)
    if a == 0 or b == 0 or a + rw == crop.shape[1] or b + rh == crop.shape[0]:
        return None
    if not (0.8*w <= rw <= 1.6*w and 0.7*h <= rh <= 2*h):
        return None
    mask = (light[b:b+rh, a:a+rw] == 2).astype(np.uint8)
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    corners = cv2.approxPolyDP(contour, max(2, h * 0.06), True)
    if len(corners) != 4 or not cv2.isContourConvex(corners) or mask.sum() < 0.9 * cv2.contourArea(corners):
        return None
    points = corners[:, 0].astype(float)
    sides = np.roll(points, -1, axis=0) - points
    edges = [d for d in sides if abs(d[0]) >= 0.75*w]
    if len(edges) != 2 or edges[0][0] * edges[1][0] >= 0:
        return None
    angles = [-math.degrees(math.atan(dy/dx)) for dx, dy in edges]
    angle = sum(angles) / 2
    if abs(angles[0] - angles[1]) > 3 or not 3 <= abs(angle) <= 35:
        return None
    # 회전 좌표계에서 양쪽 끝 중 더 안쪽의 변까지 쓴다. 검수는 실제 밝은 면을 따른다.
    rotation = cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2]
    low, high = np.sort(points @ rotation.T, axis=0)[1:3]
    width, height = high - low - 2*gap
    if width < 0.65*w or height < 0.5*h:
        return None
    ox, oy = left + a, top + b
    center = tuple((low + high) @ rotation / 2 + [ox, oy])
    inside = cv2.erode(mask, np.ones((2*gap+1, 2*gap+1), np.uint8), borderValue=0)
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


def find_frame(gray, box, size):
    x, y, right, bottom = map(int, box[:4])
    w, h = right-x, bottom-y
    if min(x, y) < 0 or right > gray.shape[1] or bottom > gray.shape[0] or min(w, h) < 12:
        return None
    gap = max(2, round(0.08 * float(size or 0)))
    if w > h:
        return _tilted(gray, x, y, w, h, gap)
    if h >= 2*w:
        return _margin(gray, x, y, w, h, gap) or _banner(gray, x, y, w, h, gap)
    return None
