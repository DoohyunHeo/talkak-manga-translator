"""말풍선의 탐지 상자와 흰 영역에서 앵커·폭·바깥 경계를 읽는다."""

import math

import cv2
import numpy as np

from src import bubble_shape


def bubble_anchor(bubble_box, interior):
    """말풍선 안 글자를 가운데 정렬로 놓을 기준점 (x, y).

    안쪽 흰 영역(interior)을 잴 수 있으면 그 무게중심 — 칸 벽·모서리에 잘린 말풍선은 보이는 부분의 가운데가 탐지 상자
    가운데보다 벽 쪽에 있다. 원문 글자 상자는 따르지 않는다 (일본어 세로 글은 말풍선 한쪽에 치우친 일이 많아, 그 가운데를
    따르면 한국어 가로 식자가 위·옆으로 떠 보인다). 잴 수 없으면(검은·톤 말풍선) 상자 가운데.
    """
    if interior is not None:
        center_x, center_y = bubble_shape.interior_center(interior)
        return int(round(center_x)), int(round(center_y))
    x1, y1, x2, y2 = bubble_box[:4]
    return (x1 + x2) // 2, (y1 + y2) // 2


def outward_rect(x1, y1, x2, y2):
    return (int(math.floor(x1)), int(math.floor(y1)), int(math.ceil(x2)), int(math.ceil(y2)))


def bubble_target_rect(bubble_box, target_width, target_height, center=None):
    """글자 덩어리가 놓일 사각 영역 — 기준점(center) 둘레, 없으면 상자 가운데 둘레."""
    if center is not None:
        cx, cy = center
    else:
        cx = (bubble_box[0] + bubble_box[2]) / 2
        cy = (bubble_box[1] + bubble_box[3]) / 2
    return outward_rect(cx - target_width / 2, cy - target_height / 2, cx + target_width / 2, cy + target_height / 2)


# 안쪽 흰 폭으로 줄인 목표 폭의 바닥 — 말풍선 상자 폭의 이 배. 잰 폭이 이 바닥에 걸리면 말풍선 속의 톤·무늬·비치는 그림 틈을
# 잰 것일 수 있어, 구멍을 메운 안쪽 흰 영역의 폭(bubble_shape.interior_width)으로 다시 본다. 그 폭도 바닥을 못 넘고 말풍선
# 가운데가 흰 종이가 아니면 안쪽 폭을 잴 수 없는 말풍선으로 보고 상자 기준 폭을 쓴다 — 톤 틈의 폭으로 맞추면 넓은 말풍선에
# 두세 글자짜리 줄이 여럿 쌓인다
TARGET_MIN_WIDTH = 0.4


def paper_width(page_gray, bubble_box, text_box, raw_interior, inner_width, margin=0.0):
    """양쪽 여백(margin)을 빼고 글을 맞출 안쪽 흰 폭 — 좁게 재지면 구멍을 메운 폭으로 다시 보고, 톤 틈을 잰 것이면 None."""
    inner = inner_width(page_gray, bubble_box)
    floor = TARGET_MIN_WIDTH * (bubble_box[2] - bubble_box[0])
    if inner is None or inner - margin >= floor:
        return inner
    filled = bubble_shape.interior_width(raw_interior(page_gray, bubble_box, text_box, bridged=True))
    if filled is not None and filled - margin >= floor:
        return max(inner, filled)
    return inner if bubble_shape.is_paper_middle(page_gray, bubble_box) else None


def paper_interior(page_gray, bubble_box, text_box, raw_interior, inner_width):
    """말풍선 안쪽 흰 영역 — 톤이 깔려 흰 영역이 조각나게 잡히는 말풍선(가운데 흰 폭도 메운 안쪽 폭도 좁고 가운데가 흰 종이가
    아니다)은 모양을 잴 수 없는 것으로 보고 None."""
    interior = raw_interior(page_gray, bubble_box, text_box, bridged=True)
    if (interior is None or inner_width(page_gray, bubble_box) is not None
            and paper_width(page_gray, bubble_box, text_box, raw_interior, inner_width) is None):
        return None
    return interior


TONED_PAPER_LUMA = 200  # 이 밝기 미만이면 흰 종이가 아니다

# 글 상자가 말풍선 상자 옆으로 크게 나가 있으면 탐지 상자가 말풍선의 일부만 잡은 것이다 — 쪽을 가로지르는 넓은 해설 띠, 괘선으로
# 나뉜 상자. 글 상자가 상자 폭의 _STRETCH_MIN배 넘게 옆으로 나가 있고, 글 상자의 좌우 끝까지 넓힌 상자에서 새로 든 곳이 지운
# 그림에서 흰 종이(밝기 TONED_PAPER_LUMA 이상인 화소가 _STRETCH_PAPER 이상)이면 넓힌 상자를 그 말풍선의 상자로 쓴다. 검게 칠한
# 해설 상자는 새로 든 곳도 같은 몫만큼 검어야 한다. 말풍선에 걸친 효과음이나 그림이 글 상자에 딸려 온 곳은 바탕이 달라 탐지 상자
# 그대로 둔다. 넓힌 상자는 안쪽 흰 영역과 안쪽 흰 폭에 맞추지 않고 상자 기준으로 식자한다 — 괘선으로 나뉜 상자에서는 그 값들이
# 괘선 사이의 띠 하나를 가리킨다
_STRETCH_MIN = 1 / 3
_STRETCH_PAPER = 0.9


def box_around_text(page_gray, bubble):
    """식자에 쓸 말풍선 상자 — 넓힐 까닭이 없으면 탐지 상자 그대로(같은 객체)."""
    box, text = bubble.bubble_box, bubble.text_element.text_box
    if bubble.text_element.ruled_box is not None:
        return bubble.text_element.ruled_box
    if page_gray is None:
        return box
    out_x = max(0.0, box[0] - text[0]) + max(0.0, text[2] - box[2])
    if out_x <= _STRETCH_MIN * (box[2] - box[0]):
        return box
    height, width = page_gray.shape
    x1, y1 = max(0, int(min(box[0], text[0]))), max(0, int(box[1]))
    x2, y2 = min(width, int(np.ceil(max(box[2], text[2])))), min(height, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:  # 쪽 밖에 놓인 상자
        return box
    added = np.ones((y2 - y1, x2 - x1), dtype=bool)
    added[max(0, int(box[1]) - y1):max(0, int(box[3]) - y1), max(0, int(box[0]) - x1):max(0, int(box[2]) - x1)] = False
    ground = page_gray[y1:y2, x1:x2][added]
    if not ground.size:
        return box
    same = bubble_shape.dark_pixels(ground) if bubble_shape.is_dark_bubble(page_gray, box) else ground >= TONED_PAPER_LUMA
    if float(same.mean()) < _STRETCH_PAPER:
        return box
    return [x1, y1, x2, y2]


def overruns(bubble):
    """원문 글 상자가 말풍선 상자의 위아래로 크게 나가 있는가 (상자 높이의 _STRETCH_MIN배 넘게)."""
    box, text = bubble.bubble_box, bubble.text_element.text_box
    return max(0.0, box[1] - text[1]) + max(0.0, text[3] - box[3]) > _STRETCH_MIN * (box[3] - box[1])


def taller_room(page_gray, bubble, others, raw_interior, inner_width):
    """탐지 상자가 말풍선의 위나 아래 일부만 잡았을 때 대신 써 볼 (글 상자의 위아래 끝까지 넓힌 상자, 그 안쪽 거리 지도 —
    bubble_shape.bubble_interior의 꼴). 넓힐 까닭이 없거나 안쪽을 잴 수 없으면 None.

    글 상자가 상자 높이의 _STRETCH_MIN배 넘게 위아래로 나가 있고, 글 폭 안에서 새로 든 곳이 흰 종이일 때만 넓힌다. others(같은
    쪽의 다른 글 상자들) 가운데 넓힌 상자 안에 놓인 글의 자리는 안쪽에서 뺀다 — 넓힌 가운데에 놓은 글이 그 글과 겹치지 않게.
    page_gray는 글을 지운 흑백 쪽."""
    box, text = bubble.bubble_box, bubble.text_element.text_box
    if page_gray is None or bubble.text_element.ruled_box is not None or not overruns(bubble):
        return None
    height, width = page_gray.shape
    left, right = max(0, int(max(box[0], text[0]))), min(width, int(np.ceil(min(box[2], text[2]))))
    top, bottom = max(0, int(min(box[1], text[1]))), min(height, int(np.ceil(max(box[3], text[3]))))
    ground = np.concatenate([page_gray[top:max(top, int(box[1])), left:right].ravel(),
                             page_gray[min(bottom, int(np.ceil(box[3]))):bottom, left:right].ravel()])
    if not ground.size or float((ground >= TONED_PAPER_LUMA).mean()) < _STRETCH_PAPER:
        return None
    taller = [box[0], top, box[2], bottom]
    interior = paper_interior(page_gray, taller, text, raw_interior, inner_width)
    if interior is None:
        return None
    dist, x, y = interior
    clear = dist > 0
    for other in others:
        if _holds_center(taller, other):
            clear[max(0, int(other[1]) - y):max(0, int(np.ceil(other[3])) - y),
                  max(0, int(other[0]) - x):max(0, int(np.ceil(other[2])) - x)] = False
    labels = cv2.connectedComponents(clear.astype(np.uint8), connectivity=4)[1]
    own = _region_under(labels, text, x, y)
    if not own:
        return None
    return taller, (cv2.distanceTransform((labels == own).astype(np.uint8), cv2.DIST_L2, 3), x, y)


# 탐지 상자 하나가 맞닿은 두 말풍선을 함께 덮으면, 상자 가운데에 놓은 글이 옆 말풍선의 글과 겹치고 자기 말풍선은 빈다. 상자가 다른
# 대사의 말풍선 상자를 _COVERED_SHARE 넘게 덮고 있고, 두 글이 서로 떨어진 흰 칸에 놓여 있으면 자기 칸에 맞춰 상자를 줄인다.
# 한 말풍선 안에 나란히 쓴 두 글은 흰 칸이 이어져 있어 그대로 둔다
_COVERED_SHARE = 0.9
_OWN_ROOM_FILL = 0.3  # 자기 흰 칸이 줄인 상자의 이만큼은 채워야 한다 — 그림 틈의 조각을 칸으로 보지 않게


def own_room(page_gray, bubble, bubbles):
    """옆 말풍선까지 덮은 탐지 상자 대신 쓸 (자기 글이 놓인 흰 칸의 상자, 그 칸의 안쪽 거리 지도 — bubble_shape.bubble_interior의
    꼴). 바꿀 까닭이 없으면 None. page_gray는 글을 지운 흑백 쪽."""
    box, text = bubble.bubble_box, bubble.text_element.text_box
    covered = [other.text_element.text_box for other in bubbles if other is not bubble and _covers(bubble, other)]
    if page_gray is None or not covered:
        return None
    height, width = page_gray.shape
    x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(width, int(box[2])), min(height, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    labels = bubble_shape.white_regions(page_gray[y1:y2, x1:x2])
    room = _region_under(labels, text, x1, y1)
    if room and len(covered) == 1 and _region_under(labels, covered[0], x1, y1) == room:
        return _stacked_room(page_gray, box, text, covered[0])
    if not room or any(_region_under(labels, other, x1, y1) in (0, room) for other in covered):
        return None
    region = labels == room
    rows, columns = np.nonzero(region)
    own = [x1 + int(columns.min()), y1 + int(rows.min()), x1 + int(columns.max()) + 1, y1 + int(rows.max()) + 1]
    if (len(rows) < _OWN_ROOM_FILL * (own[2] - own[0]) * (own[3] - own[1]) or not _holds_center(own, text)
            or any(_holds_center(own, other) for other in covered)):
        return None
    paper = np.zeros_like(page_gray)
    paper[y1:y2, x1:x2][region] = 255
    return own, bubble_shape.bubble_interior(paper, own, text, bridged=True)


def _stacked_room(page_gray, box, text, other):
    """한 상자 안에서 위아래로 떨어진 소제목과 본문을 저마다 말풍선으로 잡았을 때, 상자 가운데가 다른 글의 자리이면 자기 글이 놓인
    높이만 쓰는 (상자, 안쪽 거리 지도) — own_room의 꼴. 글이 놓인 차례가 뒤집히지 않게 한다. 아니면 None."""
    gap = max(other[1] - text[3], text[1] - other[3])
    if gap < 0 or not _holds_center(other, box):
        return None
    left, right = max(0, int(box[0])), min(page_gray.shape[1], int(box[2]))
    top, bottom = max(0, int(text[1] - gap)), min(page_gray.shape[0], int(text[3] + gap))
    labels = bubble_shape.white_regions(page_gray[top:bottom, left:right])
    room = _region_under(labels, text, left, top)
    if not room:
        return None
    paper = np.zeros_like(page_gray)
    paper[top:bottom, left:right][labels == room] = 255
    own = [left, top, right, bottom]
    return own, bubble_shape.bubble_interior(paper, own, text, bridged=True)


def _covers(bubble, other):
    """bubble의 상자가 other의 말풍선을 통째로 덮고, 두 글은 저마다 자기 자리에 있는가."""
    a, b = bubble.bubble_box, other.bubble_box
    size = (b[2] - b[0]) * (b[3] - b[1])
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (size < (a[2] - a[0]) * (a[3] - a[1]) and shared >= _COVERED_SHARE * size
            and bubble.text_element.ruled_box is None and other.text_element.ruled_box is None
            and _holds_center(b, other.text_element.text_box) and not _holds_center(b, bubble.text_element.text_box))


def _holds_center(box, text):
    return box[0] <= (text[0] + text[2]) / 2 <= box[2] and box[1] <= (text[1] + text[3]) / 2 <= box[3]


def _region_under(labels, text, x, y):
    """글자 자리에 가장 많이 걸친 흰 칸의 번호 — 없으면 0."""
    part = labels[max(0, int(text[1]) - y):max(0, int(text[3]) - y), max(0, int(text[0]) - x):max(0, int(text[2]) - x)]
    part = part[part > 0]
    return int(np.bincount(part).argmax()) if part.size else 0


_WALL_FLAT_SHARE = 0.6  # 안쪽 흰 영역의 한쪽 끝이 1화소 안으로 곧게 이어져야 하는 몫 (영역 높이의)


def flat_ends(interior):
    """안쪽 흰 영역의 (왼쪽 끝이 곧은가, 오른쪽 끝이 곧은가, 왼쪽 끝 x, 오른쪽 끝 다음 x) — x는 쪽 좌표. 영역이 너무
    작으면 None. 잘라 본 그림의 가장자리에 닿은 끝은 곧다고 보지 않는다 (그 너머를 모른다)."""
    region = interior[0] > 0
    rows, columns = np.nonzero(region.any(axis=1))[0], np.nonzero(region.any(axis=0))[0]
    if len(rows) < 8 or len(columns) < 8:
        return None
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    part = region[top:bottom + 1]
    filled = part.any(axis=1)
    firsts = np.where(filled, part.argmax(axis=1), part.shape[1])
    lasts = np.where(filled, part.shape[1] - 1 - part[:, ::-1].argmax(axis=1), -1)
    enough = _WALL_FLAT_SHARE * len(part)
    flat_left = left > 0 and int((firsts <= left + 1).sum()) >= enough
    flat_right = right < region.shape[1] - 1 and int((lasts >= right - 1).sum()) >= enough
    return flat_left, flat_right, interior[1] + left, interior[1] + right + 1
