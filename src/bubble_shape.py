"""쪽 흑백 그림에서 말풍선 모양을 잰다 — 안쪽 흰 영역의 폭과 거리 지도, 매끈한·뾰족한 모양, 꼬리 없는 네모 해설 상자."""
import cv2
import numpy as np

# 말풍선 가운데 띠(높이의 가운데 이 비율)에서 가운데를 지나는 흰 구간 폭의 하위 20%를 안쪽 폭으로 본다.
# 물결·뾰족 테두리는 탐지 상자 안쪽으로 들어와 있어 상자 기준 폭으로는 글자가 테두리에 닿는다
_INNER_BAND = 0.6
_INNER_WHITE = 200


def inner_width(gray, bubble_box):
    """말풍선 안쪽 흰 영역의 폭(px). 잴 수 없으면 None."""
    if gray is None:
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in bubble_box[:4])
    h, w = gray.shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    cx = (x1 + x2) // 2
    band = int((y2 - y1) * (1 - _INNER_BAND) / 2)
    widths = []
    for y in range(y1 + band, y2 - band, 2):
        row = gray[y, x1:x2] >= _INNER_WHITE
        c = cx - x1
        if not row[c]:
            continue
        left = c - int(np.argmin(row[c::-1])) if not row[:c + 1].all() else 0
        right = c + int(np.argmin(row[c:])) if not row[c:].all() else len(row)
        widths.append(right - left)
    return float(np.percentile(widths, 20)) if len(widths) >= 5 else None


# 말풍선 안쪽 흰 영역 — 글자 자리를 품은 흰 덩어리의 구멍(지우고 남은 얼룩)을 메운 모양. 흰 덩어리가 말풍선 상자 넓이의
# _INTERIOR_MIN_SHARE보다 작으면(검은·톤 말풍선) 쓰지 않는다
_INTERIOR_MIN_SHARE = 0.3
_INTERIOR_PAD = 4


def bubble_interior(gray, bubble_box, text_box):
    """(안쪽 흰 영역에서 테두리까지 거리 지도, 지도의 쪽 좌표 x, y) 또는 None."""
    if gray is None:
        return None
    h, w = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in bubble_box[:4])
    x1, y1, x2, y2 = max(0, x1 - _INTERIOR_PAD), max(0, y1 - _INTERIOR_PAD), min(w, x2 + _INTERIOR_PAD), min(h, y2 + _INTERIOR_PAD)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    white = (gray[y1:y2, x1:x2] >= _INNER_WHITE).astype(np.uint8)
    _, labels = cv2.connectedComponents(white, connectivity=4)
    tx1, ty1 = max(0, int(text_box[0]) - x1), max(0, int(text_box[1]) - y1)
    tx2, ty2 = min(x2 - x1, int(text_box[2]) - x1), min(y2 - y1, int(text_box[3]) - y1)
    inside = labels[ty1:ty2, tx1:tx2]
    inside = inside[inside > 0]
    if inside.size == 0:
        return None
    region = labels == int(np.bincount(inside).argmax())  # 글자 자리에 가장 많이 걸친 흰 덩어리
    _, rest = cv2.connectedComponents((~region).astype(np.uint8), connectivity=8)
    edge = set(np.unique(np.concatenate([rest[0], rest[-1], rest[:, 0], rest[:, -1]]))) - {0}
    region |= (rest > 0) & ~np.isin(rest, list(edge))  # 가장자리에 닿지 않는 조각은 구멍 — 메운다
    if region.sum() < _INTERIOR_MIN_SHARE * (bubble_box[2] - bubble_box[0]) * (bubble_box[3] - bubble_box[1]):
        return None
    return cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3), x1, y1


# 안쪽 흰 폭(inner_width)은 가운데를 지나는 흰 구간만 재므로, 속에 톤·무늬·비치는 그림이 깔린 말풍선에서는 그 틈의 폭이 재진다.
# 그런 말풍선은 구멍을 메운 안쪽 흰 영역(bubble_interior)의 폭으로 다시 재고, 그것도 잴 수 없을 때 가운데가 흰 종이가 아니면
# 안쪽 폭을 잴 수 없는 말풍선으로 본다
_PAPER_MIDDLE_SHARE = 0.85


def interior_width(interior):
    """구멍을 메운 안쪽 흰 영역의 폭(px) — 영역의 가운데 띠(높이의 가운데 _INNER_BAND)에서 줄마다 폭의 하위 20%. 잴 수 없으면 None."""
    if interior is None:
        return None
    region = interior[0] > 0
    rows = np.nonzero(region.any(axis=1))[0]
    if len(rows) < 5:
        return None
    band = int((rows[-1] + 1 - rows[0]) * (1 - _INNER_BAND) / 2)
    widths = region[rows[0] + band:rows[-1] + 1 - band].sum(axis=1)
    widths = widths[widths > 0]
    return float(np.percentile(widths, 20)) if len(widths) >= 5 else None


def is_paper_middle(gray, bubble_box):
    """말풍선 상자의 가운데(가로·세로 가운데 절반)가 흰 종이인지 — 흰 화소가 _PAPER_MIDDLE_SHARE 이상."""
    x1, y1, x2, y2 = (int(round(v)) for v in bubble_box[:4])
    quarter_w, quarter_h = (x2 - x1) // 4, (y2 - y1) // 4
    middle = gray[max(0, y1 + quarter_h):max(0, y2 - quarter_h), max(0, x1 + quarter_w):max(0, x2 - quarter_w)]
    return middle.size == 0 or float((middle >= _INNER_WHITE).mean()) >= _PAPER_MIDDLE_SHARE


def interior_center(interior):
    """안쪽 흰 영역의 무게중심 (쪽 좌표 x, y) — 칸 벽·모서리에 잘린 말풍선에서는 보이는 부분의 가운데다."""
    dist, x0, y0 = interior
    ys, xs = np.nonzero(dist > 0)
    return x0 + float(xs.mean()), y0 + float(ys.mean())


# 검게 칠한 네모 상자(흰 글자 해설 상자)의 실제 범위. 계단처럼 겹쳐 그린 상자들은 둘레에만 테두리가 있고 겹친 데는 한
# 덩어리라, 탐지 상자가 옆 상자와 만나는 데서 잘린다 — 그 가운데에 쓴 글은 상자 한쪽으로 치우친다. 탐지 상자의 변마다
# 안쪽에서 바깥으로 줄을 훑어, 줄 전체가 어두운 동안 밀다가 처음 어둡지 않은 줄이 밝은 테두리면 거기까지를 상자로 본다.
# 네 변이 모두 테두리에서 멈출 때만 쓴다 — 테두리 없이 어두운 그림으로 이어지는 상자는 탐지 상자 그대로
_DARK_BOX_LUMA = 96       # 미만이면 어두운 칸
_DARK_BOX_LIGHT = 160     # 이상이면 밝은 칸
_DARK_BOX_FILL = 0.9      # 탐지 상자 안쪽의 이 비율 이상이 어두워야 검은 상자
_DARK_BOX_LINE = 0.95     # 훑는 줄의 이 비율 이상이 어두우면 아직 상자 안
_DARK_BOX_OUTLINE = 0.3   # 멈춘 줄부터 세 줄 가운데 하나는 이 비율 이상이 밝아야 상자 테두리 (겹친 데는 테두리가 없다)
_DARK_BOX_REACH = 0.5     # 변마다 밀 수 있는 한도 — 그 방향 상자 크기의 배
_DARK_BOX_INSET = 0.1     # 훑기를 시작하는 깊이이자 줄 양 끝에서 빼는 길이 — 상자 크기의 배 (모서리의 테두리를 피한다)
_DARK_BOX_GROW_MIN = 4    # 탐지 상자의 변에서 이 픽셀 넘게 나가야 넓힌 것으로 본다


_DARK_BUBBLE_SHARE = 0.6  # 탐지 상자 안의 이 비율 이상이 어두우면 검게 칠한 말풍선·상자


def is_dark_bubble(gray, bubble_box):
    """말풍선 상자 안이 대부분 어두운가 (검게 칠한 말풍선·해설 상자)."""
    if gray is None:
        return False
    x1, y1, x2, y2 = (max(0, int(round(v))) for v in bubble_box[:4])
    crop = gray[y1:y2, x1:x2]
    return bool(crop.size) and float((crop < _DARK_BOX_LUMA).mean()) >= _DARK_BUBBLE_SHARE


def _outline_step(lines):
    """바깥으로 나가는 순서로 쌓은 줄들에서 상자 테두리가 나오는 줄 번호 — 끝까지 어둡거나 테두리 아닌 것이 먼저 막으면 None."""
    stops = np.flatnonzero((lines < _DARK_BOX_LUMA).mean(axis=1) < _DARK_BOX_LINE)
    if stops.size == 0:
        return None
    at = int(stops[0])
    light = (lines[at:at + 3] >= _DARK_BOX_LIGHT).mean(axis=1)
    return at if light.max() >= _DARK_BOX_OUTLINE else None


def dark_box(gray, bubble_box):
    """검게 칠한 상자의 탐지 상자를 실제 테두리까지 넓힌 상자 [x1, y1, x2, y2]. 검은 상자가 아니거나 넓힐 변이 없으면 None."""
    if gray is None:
        return None
    height, width = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in bubble_box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    inset_x, inset_y = max(3, int(_DARK_BOX_INSET * (x2 - x1))), max(3, int(_DARK_BOX_INSET * (y2 - y1)))
    rows, cols = slice(y1 + inset_y, y2 - inset_y), slice(x1 + inset_x, x2 - inset_x)
    if (gray[rows, cols] < _DARK_BOX_LUMA).mean() < _DARK_BOX_FILL:
        return None
    reach_x, reach_y = int(_DARK_BOX_REACH * (x2 - x1)), int(_DARK_BOX_REACH * (y2 - y1))
    scans = (  # 왼쪽·위·오른쪽·아래 변 — 안쪽 깊이 inset에서 시작해 바깥으로 나가는 줄들
        (gray[rows, max(0, x1 - reach_x):x1 + inset_x].T[::-1], inset_x),
        (gray[max(0, y1 - reach_y):y1 + inset_y, cols][::-1], inset_y),
        (gray[rows, x2 - inset_x:min(width, x2 + reach_x)].T, inset_x),
        (gray[y2 - inset_y:min(height, y2 + reach_y), cols], inset_y),
    )
    grown = [x1, y1, x2, y2]
    for side, (lines, inset) in enumerate(scans):
        step = _outline_step(lines)
        if step is None:
            return None
        beyond = step - inset + 1  # 테두리 줄이 탐지 상자의 변에서 나간 픽셀 수
        if beyond > _DARK_BOX_GROW_MIN:
            grown[side] += beyond if side >= 2 else -beyond
    return grown if grown != [x1, y1, x2, y2] else None


# 말풍선 모양 따라 쓰기는 매끈한 말풍선만 — 흰 모양 넓이 ÷ 그 모양을 감싼 볼록한 테두리 넓이가 _SMOOTH_MIN_SOLIDITY 이상.
# 둥근·팔각 말풍선은 0.98~1.0, 가시·폭발 말풍선은 0.86~0.90쯤이다. 가시 끝을
# 따라 쓰면 외침이 작아진다 — 식자가도 가시 끝은 두고 가운데 몸통에 크게 쓴다
_SMOOTH_MIN_SOLIDITY = 0.95


def _shape_solidity(interior):
    """안쪽 흰 모양 넓이 ÷ 그 모양을 감싼 볼록한 테두리 넓이 — 잴 수 없으면 None."""
    region = (interior[0] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(contour))
    return cv2.contourArea(contour) / hull if hull > 0 else None


def is_smooth_shape(interior):
    """안쪽 흰 모양이 매끈한지 (가시·물결 테두리가 아닌지)."""
    solidity = _shape_solidity(interior)
    return solidity is not None and solidity >= _SMOOTH_MIN_SOLIDITY


# 외침 기울이기는 뾰족한(가시·폭발) 말풍선만 — 흰 모양 넓이 ÷ 볼록한 테두리 넓이가 _SPIKY_MAX_SOLIDITY 미만이면 뾰족하다.
# _ROUGH_MAX_SOLIDITY 미만의 덜 뾰족한 말풍선에는 꼬리 달린 둥근 말풍선(꼬리 양옆 두 곳만 오목하다)이 섞여, 흰 모양과 볼록한
# 테두리 사이 빈 곳이 _ROUGH_MIN_HOLLOWS곳 이상(가장 큰 빈 곳 넓이의 _HOLLOW_MIN_SHARE 이상만 센다)일 때만 뾰족하다고 본다
_SPIKY_MAX_SOLIDITY = 0.92
_ROUGH_MAX_SOLIDITY = 0.95
_ROUGH_MIN_HOLLOWS = 3
_HOLLOW_MIN_SHARE = 0.1


def _hollow_count(interior):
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


# 각진 말풍선(곧거나 살짝 들어간 변이 뾰족한 모서리에서 꺾이는 다각형·톱니 상자)은 볼록한 테두리를 거의 채워
# _ROUGH_MAX_SOLIDITY를 넘는다 — _ANGULAR_MAX_SOLIDITY 미만이고 빈 곳이 _ANGULAR_MIN_HOLLOWS곳 이상이면 테두리의 꺾임을
# 본다. 테두리를 둘레의 _CORNER_STEP마다 다시 찍어 이웃 두 점과 이루는 꺾임이 _CORNER_SHARP도 이상인 자리를 세어, 바깥으로
# 뾰족한 모서리가 _ANGULAR_MIN_CORNERS곳 이상이고 안으로 패인 골의 _ANGULAR_CORNER_RATIO배 이상이면 각진 말풍선이다.
# 구름 말풍선은 둥근 호가 안으로 패인 골에서 만나 골이 더 많고, 둥근 말풍선은 꼬리 끝 한 곳만 뾰족하다.
# 꺾임은 흰 모양이 이어진 선에 둘러싸여 있을 때만 말풍선의 모서리다 — 점선 테두리나 톤 위 말풍선은 흰 영역이 테두리 밖으로
# 새어, 잘라 낸 그림의 네 귀퉁이와 점 사이 틈이 모서리로 잡힌다. 글자 자리에서 위·아래·옆으로 흰 모양 끝까지 곧게 나가는 줄
# 가운데 어두운 점·선을 지나는 줄이 _ANGULAR_MAX_CROSSED 이상이면 꺾임을 보지 않는다
_ANGULAR_MAX_SOLIDITY = 0.98
_ANGULAR_MIN_HOLLOWS = 4
_ANGULAR_MIN_CORNERS = 3
_ANGULAR_CORNER_RATIO = 1.5
_ANGULAR_MAX_CROSSED = 0.25
_CORNER_STEP = 0.01
_CORNER_SHARP = 45.0


def _crossed_share(gray, interior, text_box):
    """글자 자리에서 흰 모양 끝까지 곧게 나가는 줄 가운데 글자가 아닌 어두운 점·선을 지나는 줄의 비율."""
    dist, x0, y0 = interior
    region = dist > 0
    h, w = region.shape
    dark = gray[y0:y0 + h, x0:x0 + w] < _INNER_WHITE
    tx1, ty1 = min(w, max(0, int(text_box[0]) - x0)), min(h, max(0, int(text_box[1]) - y0))
    tx2, ty2 = min(w, max(0, int(text_box[2]) - x0)), min(h, max(0, int(text_box[3]) - y0))
    lines = crossed = 0
    # 위·아래·왼쪽·오른쪽 띠를 글자 자리에 가까운 칸이 앞에 오게 돌려 놓는다 (열 하나가 줄 하나)
    for white, marks in ((region[:ty1, tx1:tx2][::-1], dark[:ty1, tx1:tx2][::-1]), (region[ty2:, tx1:tx2], dark[ty2:, tx1:tx2]),
                         (region[ty1:ty2, :tx1].T[::-1], dark[ty1:ty2, :tx1].T[::-1]),
                         (region[ty1:ty2, tx2:].T, dark[ty1:ty2, tx2:].T)):
        if not white.size:
            continue
        reached = white.any(axis=0)
        farthest = len(white) - 1 - np.argmax(white[::-1], axis=0)  # 줄마다 흰 모양이 닿는 가장 먼 칸
        before = np.arange(len(white))[:, None] < farthest
        lines += int(reached.sum())
        crossed += int(((marks & before).any(axis=0) & reached).sum())
    return crossed / lines if lines else 0.0


def _sharp_corners(interior):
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


def is_burst_shape(interior):
    """안쪽 흰 모양이 가시처럼 터진 말풍선인지 — 뾰족한 말풍선 가운데 볼록한 테두리를 가장 덜 채우는 것만
    (덜 뾰족한 말풍선·각진 말풍선은 아니다). 잴 수 없으면 아니다."""
    solidity = _shape_solidity(interior) if interior is not None else None
    return solidity is not None and solidity < _SPIKY_MAX_SOLIDITY


def is_spiky_shape(interior, gray, text_box):
    """안쪽 흰 모양이 뾰족한(가시·폭발·각진) 말풍선인지 — 잴 수 없으면 아니다 (gray: interior를 잰 흑백 쪽)."""
    if interior is None:
        return False
    solidity = _shape_solidity(interior)
    if solidity is None or solidity >= _ANGULAR_MAX_SOLIDITY:
        return False
    if solidity < _SPIKY_MAX_SOLIDITY:
        return True
    hollows = _hollow_count(interior)
    if solidity < _ROUGH_MAX_SOLIDITY:
        return hollows >= _ROUGH_MIN_HOLLOWS
    if hollows < _ANGULAR_MIN_HOLLOWS or _crossed_share(gray, interior, text_box) >= _ANGULAR_MAX_CROSSED:
        return False
    corners, cusps = _sharp_corners(interior)
    return corners >= _ANGULAR_MIN_CORNERS and corners >= _ANGULAR_CORNER_RATIO * cusps


# 네모 해설 상자 — 안쪽 흰 영역이 닫혀 있고(말풍선 상자 밖으로 이어지지 않음), 자기 테두리 사각형을 _CAPTION_FILL 이상 채우며,
# 모서리 _CAPTION_CORNERS곳 이상이 각지고(모서리 칸의 _CAPTION_CORNER 이상이 흰 영역), 네 변 바깥 3px 안에 어두운 선이 변
# 길이의 _CAPTION_SIDE 이상 이어지고, 글자 자리 밖 안쪽의 _CAPTION_CLEAN 이상이 흰 바탕(톤 없음)인 말풍선
_CAPTION_FILL = 0.95
_CAPTION_CORNER = 0.8
_CAPTION_CORNERS = 3
_CAPTION_SIDE = 0.8
_CAPTION_CLEAN = 0.95
_CAPTION_LINE = 160    # 테두리 선으로 볼 밝기 (미만)
_CAPTION_PAPER = 230   # 흰 바탕으로 볼 밝기 (이상)


_UNMEASURED = object()


def is_caption_box(gray, bubble_box, text_box, interior=_UNMEASURED):
    """말풍선이 꼬리 없는 네모 해설 상자인가 (gray: 원본 흑백 쪽). interior는 이미 잰 bubble_interior 결과 — 없으면 여기서 잰다."""
    if interior is _UNMEASURED:
        interior = bubble_interior(gray, bubble_box, text_box)
    if interior is None:
        return False
    region = interior[0] > 0
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return False
    ox, oy = interior[1], interior[2]
    crop = gray[oy:oy + region.shape[0], ox:ox + region.shape[1]]
    ys, xs = np.nonzero(region)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = region[y1:y2, x1:x2]
    if box.mean() < _CAPTION_FILL:
        return False
    k = max(3, int(round(0.06 * min(box.shape))))
    corners = (box[:k, :k].mean(), box[:k, -k:].mean(), box[-k:, :k].mean(), box[-k:, -k:].mean())
    if sum(c >= _CAPTION_CORNER for c in corners) < _CAPTION_CORNERS:
        return False
    h, w = crop.shape
    bands = ((crop[max(0, y1 - 3):y1, x1:x2], 0), (crop[y2:min(h, y2 + 3), x1:x2], 0),
             (crop[y1:y2, max(0, x1 - 3):x1], 1), (crop[y1:y2, x2:min(w, x2 + 3)], 1))
    if any(band.size == 0 or (band.min(axis=axis) < _CAPTION_LINE).mean() < _CAPTION_SIDE for band, axis in bands):
        return False
    paper = region.copy()
    paper[max(0, int(text_box[1]) - oy - 3):max(0, int(text_box[3]) - oy + 3),
          max(0, int(text_box[0]) - ox - 3):max(0, int(text_box[2]) - ox + 3)] = False
    return bool(paper.any()) and float((crop[paper] >= _CAPTION_PAPER).mean()) >= _CAPTION_CLEAN
