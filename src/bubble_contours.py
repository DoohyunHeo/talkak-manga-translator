"""말풍선 윤곽의 볼록함과 꺾임을 재는 계산."""

import cv2
import numpy as np


def outline(interior):
    """안쪽 흰 모양의 바깥 윤곽 — 테두리 화소를 모두 이은 점들, 흰 곳이 없으면 None."""
    contours, _ = cv2.findContours((interior[0] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None


def solidity(contour):
    """윤곽 안 넓이 ÷ 그 윤곽을 감싼 볼록한 테두리 넓이 — 잴 수 없으면 None."""
    hull = cv2.contourArea(cv2.convexHull(contour)) if contour is not None else 0
    return cv2.contourArea(contour) / hull if hull > 0 else None


def hollow_count(contour, shape, min_share):
    """윤곽과 그 볼록한 테두리 사이 빈 곳(가시 사이 골·꼬리 양옆)의 수 — 가장 큰 빈 곳의 min_share 이상만."""
    body, hull = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.drawContours(body, [contour], -1, 1, thickness=cv2.FILLED)
    cv2.drawContours(hull, [cv2.convexHull(contour)], -1, 1, thickness=cv2.FILLED)
    count, _, stats, _ = cv2.connectedComponentsWithStats(((hull > 0) & (body == 0)).astype(np.uint8), connectivity=8)
    areas = stats[1:count, cv2.CC_STAT_AREA]
    return int((areas >= min_share * areas.max()).sum()) if areas.size else 0


def sharp_corners(contour, spacing, angle):
    """윤곽에서 (바깥으로 뾰족한 모서리 수, 안으로 패인 골 수) — 둘레의 spacing마다 찍은 점에서 angle도 이상 꺾인 자리."""
    points = contour[:, 0, :].astype(float)
    steps = np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1)
    length = float(steps.sum())
    travelled = np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    marks = np.searchsorted(travelled, np.arange(0.0, length, max(2.0, length * spacing)))
    points = points[np.clip(marks, 0, len(points) - 1)]
    if len(points) < 8:
        return 0, 0
    before, after = points - np.roll(points, 1, axis=0), np.roll(points, -1, axis=0) - points
    turn = np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))
    if turn.sum() < 0:  # 윤곽을 도는 방향과 상관없이 바깥으로 꺾이는 쪽이 양수가 되게
        turn = -turn

    def peaks(values):
        return int(((values >= angle) & (values >= np.roll(values, 1)) & (values > np.roll(values, -1))).sum())

    return peaks(turn), peaks(-turn)
