"""말풍선 윤곽의 볼록함과 꺾임을 재는 계산."""

import cv2
import numpy as np


def shape_solidity(interior):
    """안쪽 흰 모양 넓이 ÷ 그 모양을 감싼 볼록한 테두리 넓이 — 잴 수 없으면 None."""
    region = (interior[0] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(contour))
    return cv2.contourArea(contour) / hull if hull > 0 else None


def hollow_count(interior, _HOLLOW_MIN_SHARE):
    """흰 모양과 그 볼록한 테두리 사이 빈 곳(가시 사이 골·꼬리 양옆)의 수 — 가장 큰 빈 곳의 _HOLLOW_MIN_SHARE 이상만."""
    region = (interior[0] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    contour = max(contours, key=cv2.contourArea)
    body, hull = np.zeros_like(region), np.zeros_like(region)
    cv2.drawContours(body, [contour], -1, 1, thickness=cv2.FILLED)
    cv2.drawContours(hull, [cv2.convexHull(contour)], -1, 1, thickness=cv2.FILLED)
    count, _, stats, _ = cv2.connectedComponentsWithStats(((hull > 0) & (body == 0)).astype(np.uint8), connectivity=8)
    areas = stats[1:count, cv2.CC_STAT_AREA]
    return int((areas >= _HOLLOW_MIN_SHARE * areas.max()).sum()) if areas.size else 0


def sharp_corners(interior, _CORNER_STEP, _CORNER_SHARP):
    """흰 모양 테두리에서 (바깥으로 뾰족한 모서리 수, 안으로 패인 골 수)."""
    region = (interior[0] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0, 0
    outline = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    steps = np.linalg.norm(np.diff(np.vstack([outline, outline[:1]]), axis=0), axis=1)
    length = float(steps.sum())
    travelled = np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    marks = np.searchsorted(travelled, np.arange(0.0, length, max(2.0, length * _CORNER_STEP)))
    points = outline[np.clip(marks, 0, len(outline) - 1)]
    if len(points) < 8:
        return 0, 0
    before, after = points - np.roll(points, 1, axis=0), np.roll(points, -1, axis=0) - points
    turn = np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))
    if turn.sum() < 0:  # 테두리를 도는 방향과 상관없이 바깥으로 꺾이는 쪽이 양수가 되게
        turn = -turn

    def peaks(values):
        return int(((values >= _CORNER_SHARP) & (values >= np.roll(values, 1)) & (values > np.roll(values, -1))).sum())

    return peaks(turn), peaks(-turn)
