"""밖글 주위 판·칸벽·여백의 픽셀 경계 측정."""

import cv2
import numpy as np


def _horizontal_clearance(page_gray, text_box, max_reach, dark_background=False):
    """박스 좌/우로 '막히기 전까지'의 여유 픽셀 수를 잽니다.

    막히는 조건: ① 컷 경계 — 박스 세로 범위의 70% 이상을 덮는
    어두운 세로줄(=만화의 다른 칸 시작) ② 이미지 끝.
    가로쓰기 확장이 옆 칸을 침범하거나 페이지 밖으로 나가는 것을 막는다.
    dark_background면 어두운 바탕 위 글이라 반대로 밝은 세로줄(칸 사이 흰 여백·밝은 그림)에서 막힌다.
    """
    height, width = page_gray.shape
    x1, y1, x2, y2 = [int(v) for v in text_box]
    y1c, y2c = max(0, y1), min(height, max(y1 + 1, y2))
    band_height = max(1, y2c - y1c)

    def scan(start, step):
        distance = 0
        x = start
        while 0 <= x < width and distance < max_reach:
            column = page_gray[y1c:y2c, x]
            blocking = column > _LIGHT_LUMA if dark_background else column < 96
            if int(blocking.sum()) >= band_height * 0.7:
                break  # 컷 테두리/다른 칸
            distance += 1
            x += step
        return distance

    return scan(x1 - 1, -1), scan(x2, 1)


# 넓힐 폭을 잴 때 원래 자리 안 픽셀의 이 비율 이상이 어두우면(밝기 96 미만) 어두운 바탕 위 글로 보고, 밝기가 _LIGHT_LUMA를
# 넘는 세로줄에서 막는다
_DARK_BOX_SHARE = 0.6
_LIGHT_LUMA = 160


def _on_dark_background(page_gray, text_box):
    x1, y1, x2, y2 = (max(0, int(v)) for v in text_box[:4])
    region = page_gray[y1:y2, x1:x2]
    return region.size > 0 and float((region < 96).mean()) >= _DARK_BOX_SHARE


# 테두리로 둘러싸인 판(간판·팻말·명패·쪽지) 위의 글은 양옆 테두리 앞까지만 넓힌다 (_plate_gaps). 글 상자 양옆 가까이에 상자
# 높이를 따라 곧게 내려가는 어두운 줄이 있고, 위나 아래 끝도 상자 폭을 가로지르는 줄로 막혀 있으면 판이다. 가는 줄·기운 줄은
# 세로줄 하나가 통째로 어두운지(_horizontal_clearance)로는 잡히지 않아 가로줄마다 줄까지의 거리를 재서 곧은 선에 놓이는지
# 본다. 줄은 판 바탕 밝기(상자 안의 가운데 값)보다 _PLATE_DROP 넘게 어두운 자리 — 줄 방향으로 뭉갠 그림에서 찾아 톤의 점은
# 지우고 줄은 남긴다. 줄무늬·빗금 바탕은 상자 가운데로도 같은 줄이 지나므로 판이 아니다. 한쪽 옆만 칸 벽(_wall_sides)이면
# 칸 모서리가 옆줄 하나와 끝줄 하나를 대 줄 수 있다 — 위아래 한쪽만 막혀 있고 벽 쪽 줄이 상자에서 떨어져 있으면 칸 모서리에
# 놓인 글이지 판이 아니다 (판의 테두리는 글에 바짝 붙어 있다).
_PLATE_SIDE_REACH = (0.5, 6)   # 양옆 줄을 찾는 폭 (원문 글자 크기의 배, 최소 px)
_PLATE_END_REACH = (1.2, 8)    # 위아래 줄을 찾는 폭
_PLATE_INSET_PX = 3            # 상자 끝에서 이만큼 안쪽부터 훑는다 (탐지 상자가 테두리를 품는 일이 있다)
_PLATE_SMOOTH = 0.35           # 줄 방향으로 뭉개는 길이 (원문 글자 크기의 배, 최소 5px)
_PLATE_CROSS_SMOOTH = 0.15     # 위아래 줄은 기울어 있는 일이 많아 덜 뭉갠다 (최소 3px)
_PLATE_DROP = 40
_PLATE_FOUND_SHARE = 0.85      # 줄이 잡혀야 하는 가로줄(위아래 끝은 세로줄)의 비율
_PLATE_STRAIGHT = (2.0, 0.8)   # 곧은 선에서 이 px 안에 드는 가로줄이 이 비율 이상이어야 한다
_PLATE_MAX_LEAN = 0.2          # 양옆 줄이 기울 수 있는 한도 (세로 1px에 가로 몇 px)
_PLATE_END_STEP = (1.0, 3.0, 0.1)  # 위아래 줄: 이웃한 세로줄 사이 단차의 가운데 값 한도, 큰 단차의 기준과 그 비율 한도
_PLATE_CORE_EDGE = (0.2, 7)    # 가운데로 지나는 줄을 볼 때 양 끝에서 빼는 폭 (상자 폭의 배, 최소 px)
_PLATE_CORE_LINE = 0.6         # 가운데의 세로줄이 상자 높이의 이 비율 넘게 어두우면 줄무늬 바탕
_PLATE_WALL_GAP = 0.1          # 칸 벽 쪽 줄이 상자에서 이보다 멀면 칸 모서리에 놓인 글 (원문 글자 크기의 배)


def _plate_span(size, ratio, least):
    return max(int(least), int(ratio * float(size or 0))) | 1


def _plate_side(page_gray, box, tone, reach, smooth, right):
    """상자 한쪽 옆의 곧은 줄까지 가장 가까운 거리 (상자 안쪽에 있으면 0) — 그런 줄이 없으면 None."""
    x1, y1, x2, y2 = box
    width = page_gray.shape[1]
    if right:
        strip = page_gray[y1:y2, max(0, x2 - _PLATE_INSET_PX):min(width, x2 + reach)]
    else:
        strip = page_gray[y1:y2, max(0, x1 - reach):min(width, x1 + _PLATE_INSET_PX)][:, ::-1]
    if strip.shape[1] < _PLATE_INSET_PX + 3:
        return None
    dark = cv2.blur(strip.astype(np.float32), (1, smooth)) < tone - _PLATE_DROP
    found = dark.any(axis=1)
    if found.mean() < _PLATE_FOUND_SHARE:
        return None
    first = dark.argmax(axis=1).astype(np.float32) - _PLATE_INSET_PX
    rows = np.arange(len(first), dtype=np.float32)
    near, share = _PLATE_STRAIGHT
    keep, lean, start = found, 0.0, 0.0
    for _ in range(2):
        lean, start = np.polyfit(rows[keep], first[keep], 1)
        keep = found & (np.abs(first - (lean * rows + start)) <= near)
        if keep.sum() < 8:
            return None
    if keep.mean() < share or abs(lean) > _PLATE_MAX_LEAN:
        return None
    return max(0.0, float(min(start, start + lean * (len(rows) - 1))))


def _plate_end(page_gray, box, tone, reach, smooth, below):
    """상자 위(아래) 끝 가까이에 상자 폭을 가로지르는 줄이 끊기지 않고 이어져 있는가."""
    x1, y1, x2, y2 = box
    height = page_gray.shape[0]
    if below:
        strip = page_gray[max(0, y2 - _PLATE_INSET_PX):min(height, y2 + reach), x1 + 2:x2 - 2]
    else:
        strip = page_gray[max(0, y1 - reach):min(height, y1 + _PLATE_INSET_PX), x1 + 2:x2 - 2][::-1]
    if strip.shape[0] < _PLATE_INSET_PX + 3 or strip.shape[1] < 6:
        return False
    dark = cv2.blur(strip.astype(np.float32), (smooth, 1)) < tone - _PLATE_DROP
    found = dark.any(axis=0)
    if found.mean() < _PLATE_FOUND_SHARE:
        return False
    steps = np.abs(np.diff(dark.argmax(axis=0)[found].astype(np.float32)))
    typical, big, big_share = _PLATE_END_STEP
    return bool(steps.size and np.median(steps) <= typical and (steps > big).mean() <= big_share)


def _plate_gaps(page_gray, text_box, font_size):
    """(왼쪽 테두리까지의 폭, 오른쪽 테두리까지의 폭) — 글 상자가 테두리로 둘러싸인 판 위에 있지 않으면 None."""
    height, width = page_gray.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in text_box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if y2 - y1 < 12 or x2 - x1 < 6 or not font_size or _on_dark_background(page_gray, (x1, y1, x2, y2)):
        return None
    box = (x1, y1, x2, y2)
    smooth = _plate_span(font_size, _PLATE_SMOOTH, 5)
    inside = cv2.blur(page_gray[y1:y2, x1:x2].astype(np.float32), (1, smooth))
    tone = float(np.median(inside))
    reach = max(_PLATE_SIDE_REACH[1], int(_PLATE_SIDE_REACH[0] * float(font_size)))
    left = _plate_side(page_gray, box, tone, reach, smooth, right=False)
    right = _plate_side(page_gray, box, tone, reach, smooth, right=True) if left is not None else None
    if left is None or right is None:
        return None
    edge = max(_PLATE_CORE_EDGE[1], int(_PLATE_CORE_EDGE[0] * inside.shape[1]))
    core = (inside[:, edge:-edge] < tone - _PLATE_DROP).astype(np.uint8)
    if core.shape[1] >= 3 and float(cv2.dilate(core, np.ones((1, 3), np.uint8)).mean(axis=0).max()) >= _PLATE_CORE_LINE:
        return None
    reach = max(_PLATE_END_REACH[1], int(_PLATE_END_REACH[0] * float(font_size)))
    cross = _plate_span(font_size, _PLATE_CROSS_SMOOTH, 3)
    closed = sum(_plate_end(page_gray, box, tone, reach, cross, below) for below in (False, True))
    if not closed:
        return None
    if closed == 1:
        left_wall, right_wall = _wall_sides(page_gray, box, font_size)
        if left_wall != right_wall and (left if left_wall else right) > _PLATE_WALL_GAP * float(font_size):
            return None
    return left, right


# 칸 벽 — 말풍선 밖 글의 줄을 한쪽 끝에 맞춰 쓰는 것은 그쪽이 칸 벽일 때만이다. 상자 옆으로 글자 크기의 _WALL_NEAR배 안에서
# 쪽 끝에 닿거나, 어두운 세로줄(칸 테두리·검게 칠한 칸의 끝)이 끝난 바로 너머가 곧은 밝은 띠(칸 사이 여백)면 벽이다. 어두운
# 그림·먹칠·옆 글자는 너머에 그런 띠가 없다
_WALL_NEAR = 0.65
_WALL_NEAR_MIN_PX = 8
_WALL_GUTTER_PX = 3        # 여백으로 볼 밝은 세로줄이 잇따르는 폭
_WALL_GUTTER_SHARE = 0.85  # 그 세로줄에서 밝은 픽셀(_LIGHT_LUMA 이상)의 비율
_WALL_BLUR_PX = 3          # 어두운 줄이 끝나고 밝은 띠가 시작하기까지 봐주는 흐린 가장자리


def _wall_sides(page_gray, text_box, font_size):
    """(왼쪽이 칸 벽인가, 오른쪽이 칸 벽인가) — 상자 세로 범위의 띠를 양옆으로 훑는다."""
    height, width = page_gray.shape
    x1, y1, x2, y2 = [int(v) for v in text_box[:4]]
    y1c, y2c = max(0, y1), min(height, max(y1 + 1, y2))
    if y2c <= y1c:
        return False, False
    near = max(_WALL_NEAR_MIN_PX, int(_WALL_NEAR * float(font_size or 0)))
    limit = near + _WALL_BLUR_PX + _WALL_GUTTER_PX

    def is_wall(strip):
        """strip: 상자 끝에서 바깥으로 나가는 순서의 세로줄들 — limit보다 짧으면 쪽 끝에서 잘린 것이다.
        어두운 세로줄의 기준은 _horizontal_clearance와 같다."""
        cut = strip.shape[1] < limit
        dark = np.flatnonzero((strip < 96).mean(axis=0) >= 0.7)
        if dark.size == 0 or dark[0] > near:
            return cut and strip.shape[1] <= near  # 막는 줄 없이 쪽 끝이 가깝다
        clear = np.flatnonzero((strip[:, dark[0]:] < 96).mean(axis=0) < 0.7)
        if clear.size == 0:
            return cut and strip.shape[1] <= near  # 검게 칠한 칸이 쪽 끝까지 간다
        end = int(dark[0] + clear[0])
        if end > near:
            return False
        light = (strip[:, end:] >= _LIGHT_LUMA).mean(axis=0) >= _WALL_GUTTER_SHARE
        if light.size < _WALL_BLUR_PX + _WALL_GUTTER_PX:
            return cut  # 테두리 바로 밖이 쪽 끝이다
        return any(light[skip:skip + _WALL_GUTTER_PX].all() for skip in range(_WALL_BLUR_PX + 1))

    band = page_gray[y1c:y2c]
    left = band[:, max(0, x1 - limit):max(0, x1)][:, ::-1]
    right = band[:, min(width, max(0, x2)):min(width, max(0, x2) + limit)]
    return is_wall(left), is_wall(right)


# 기존 모듈과의 호환 이름은 그 모듈에서 재노출한다.
horizontal_clearance = _horizontal_clearance
DARK_BOX_SHARE = _DARK_BOX_SHARE
LIGHT_LUMA = _LIGHT_LUMA
on_dark_background = _on_dark_background
PLATE_SIDE_REACH = _PLATE_SIDE_REACH
PLATE_END_REACH = _PLATE_END_REACH
PLATE_INSET_PX = _PLATE_INSET_PX
PLATE_SMOOTH = _PLATE_SMOOTH
PLATE_CROSS_SMOOTH = _PLATE_CROSS_SMOOTH
PLATE_DROP = _PLATE_DROP
PLATE_FOUND_SHARE = _PLATE_FOUND_SHARE
PLATE_STRAIGHT = _PLATE_STRAIGHT
PLATE_MAX_LEAN = _PLATE_MAX_LEAN
PLATE_END_STEP = _PLATE_END_STEP
PLATE_CORE_EDGE = _PLATE_CORE_EDGE
PLATE_CORE_LINE = _PLATE_CORE_LINE
PLATE_WALL_GAP = _PLATE_WALL_GAP
plate_span = _plate_span
plate_side = _plate_side
plate_end = _plate_end
plate_gaps = _plate_gaps
WALL_NEAR = _WALL_NEAR
WALL_NEAR_MIN_PX = _WALL_NEAR_MIN_PX
WALL_GUTTER_PX = _WALL_GUTTER_PX
WALL_GUTTER_SHARE = _WALL_GUTTER_SHARE
WALL_BLUR_PX = _WALL_BLUR_PX
wall_sides = _wall_sides
