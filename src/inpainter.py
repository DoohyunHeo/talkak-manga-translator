import logging
from collections import namedtuple
from typing import List

import cv2
import numpy as np
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)

from src import config
from src.data_models import PageData
from src.font_attributes import measure_rim, measure_text_look, measure_text_tint, rim_window_px


def _clip_coords_to_image(image, coords):
    """텍스트 박스를 이미지 경계로 자르고, 유효하지 않으면 None을 반환합니다."""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = coords
    x1 = max(0, min(img_w, int(np.floor(x1))))
    y1 = max(0, min(img_h, int(np.floor(y1))))
    x2 = max(0, min(img_w, int(np.ceil(x2))))
    y2 = max(0, min(img_h, int(np.ceil(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


# 잔여 잉크 흡수 휴리스틱 (내부 상수)
_ABSORB_REACH_PX = 12          # 글자 마스크에서 이 거리 안에 닿아 있는 잉크를 후보로
_ABSORB_MAX_AREA_RATIO = 0.35  # 텍스트 박스 면적 대비 이보다 큰 덩어리는 그림으로 간주
# 아래가 얼굴로 열린 말풍선은 말풍선 박스가 얼굴까지 덮어, 글자 곁의 눈·머리카락 선이 흡수되어 지워진다.
# 글자 모양 모델이 글자로 본 픽셀이 거의 없는 덩어리는 대개 머리카락·눈·스크린톤이고, 말풍선 크기에 가까운
# 덩어리는 이중 테두리의 안쪽 선이라 아래 네 조건으로 흡수에서 뺀다.
_ABSORB_CHECK_MIN_AREA = 20        # 이 넓이 이상 덩어리는 글자 모양 모델로 글자인지 한 번 더 본다
_ABSORB_MIN_TEXT_RATIO = 0.3       # 덩어리 잉크 중 글자로 본 픽셀이 이 비율에 못 미치면 그림으로 두고 흡수하지 않는다
_ABSORB_MAX_SPAN_RATIO = 0.8       # 말풍선 가로·세로의 이 비율을 넘게 뻗은 덩어리는 테두리 선으로 보고 둔다
_ABSORB_MIN_INTERIOR_RATIO = 0.5   # 덩어리 둘레 흰 바탕 중 말풍선 속 흰 바탕이 이 비율에 못 미치면 흡수하지 않는다


def _absorb_residual_ink(image_rgb, full_page_mask, text_box, bubble_box, glyph=None):
    """말풍선 안에서 탐지 박스 곁에 붙은 미탐지 글자 조각을 마스크로 흡수합니다.

    후리가나 줄, 첨자, 박스를 살짝 벗어난 글자 끝처럼 탐지 박스 밖에 남은
    작은 잉크 덩어리가 인페인팅 후 검은 노이즈로 남는 것을 막는다.
    - 후보: 텍스트 마스크를 _ABSORB_REACH_PX 만큼 넓힌 영역과 겹치는 잉크 성분
    - 제외: 말풍선 크롭 가장자리에 닿는 성분(테두리 선), 큰 성분(그림), 말풍선만큼 뻗은 성분(안쪽 테두리),
      glyph(말풍선 크롭 크기 글자 모양 마스크)가 오면 글자로 본 픽셀이 적은 _ABSORB_CHECK_MIN_AREA 이상 성분(그림 선)
    흡수한 조각이 있으면 (말풍선 크롭의 왼쪽 x, 위 y, 크롭 크기 bool)을 돌려준다.
    """
    img_h, img_w = image_rgb.shape[:2]
    bx1 = max(0, int(bubble_box[0]))
    by1 = max(0, int(bubble_box[1]))
    bx2 = min(img_w, int(bubble_box[2]))
    by2 = min(img_h, int(bubble_box[3]))
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return

    crop = image_rgb[by1:by2, bx1:bx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    mask_crop = full_page_mask[by1:by2, bx1:bx2]
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_ABSORB_REACH_PX * 2 + 1, _ABSORB_REACH_PX * 2 + 1)
    )
    # 이 말풍선의 글자 박스 곁만 본다 — 페이지 마스크 전체로 보면 이웃 박스 곁의 톤·그림까지 흡수했다
    tx1, ty1 = max(0, int(text_box[0]) - bx1), max(0, int(text_box[1]) - by1)
    tx2, ty2 = min(bx2 - bx1, int(np.ceil(text_box[2])) - bx1), min(by2 - by1, int(np.ceil(text_box[3])) - by1)
    if tx2 <= tx1 or ty2 <= ty1:
        return
    # Dilation of one rectangle by a centered OpenCV ellipse: each row
    # of the kernel expands the nearest top/bottom edge by its exact reach.
    seed = np.zeros_like(mask_crop)
    radius = _ABSORB_REACH_PX
    seed[ty1:ty2, max(0, tx1 - radius):tx2 + radius] = 255
    for offset in range(1, radius + 1):
        reach = radius - int(kernel[radius - offset].argmax())
        left, right = max(0, tx1 - reach), tx2 + reach
        if ty1 >= offset:
            seed[ty1 - offset, left:right] = 255
        if ty2 + offset - 1 < seed.shape[0]:
            seed[ty2 + offset - 1, left:right] = 255

    box_area = max(1.0, float((text_box[2] - text_box[0]) * (text_box[3] - text_box[1])))
    max_component_area = box_area * _ABSORB_MAX_AREA_RATIO

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    crop_h, crop_w = ink.shape
    if glyph is not None and glyph.shape == ink.shape:
        glyph = cv2.dilate(glyph.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # 가는 획 가장자리까지
    else:
        glyph = None
    # 말풍선 속 흰 바탕 = 글자 박스 안 흰 픽셀이 가장 많이 속한 흰 영역. 테두리 밖 톤 점·그림 선은 다른 흰 영역에 둘러싸인다
    _, white_labels = cv2.connectedComponents((ink == 0).astype(np.uint8), connectivity=4)
    inside = white_labels[ty1:ty2, tx1:tx2]
    inside = inside[inside > 0]
    interior = int(np.bincount(inside).argmax()) if inside.size else 0
    ring_kernel = np.ones((5, 5), np.uint8)
    absorbed = np.zeros_like(ink)
    absorbed_any = False
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area > max_component_area:
            continue
        # 말풍선 테두리 선은 크롭 가장자리에 닿으므로 제외
        if x <= 1 or y <= 1 or x + w >= crop_w - 1 or y + h >= crop_h - 1:
            continue
        if w > _ABSORB_MAX_SPAN_RATIO * crop_w or h > _ABSORB_MAX_SPAN_RATIO * crop_h:
            continue  # 이중 테두리의 안쪽 선
        # A 5x5 dilation cannot reach past this two-pixel halo.
        roi = np.s_[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        component = labels[roi] == label
        if not (seed[roi][component] > 0).any():
            continue
        if (mask_crop[roi][component] > 0).all():
            continue  # 이미 전부 마스크 안
        if glyph is not None and area >= _ABSORB_CHECK_MIN_AREA \
                and glyph[roi][component].mean() < _ABSORB_MIN_TEXT_RATIO:
            continue  # 글자 곁의 그림 선(열린 말풍선 아래 얼굴의 눈·머리카락)
        if interior:
            ring = cv2.dilate(component.astype(np.uint8), ring_kernel) > 0
            ring_white = white_labels[roi][ring & ~component]
            ring_white = ring_white[ring_white > 0]
            if ring_white.size and (ring_white == interior).mean() < _ABSORB_MIN_INTERIOR_RATIO:
                continue  # 말풍선 속 흰 바탕에 떠 있지 않은 덩어리 — 테두리 밖 톤·그림
        absorbed[roi][component] = 255
        absorbed_any = True

    if not absorbed_any:
        return

    # 흡수된 조각 주변 약간의 여유 (안티앨리어싱 가장자리) — 단, 흡수분만 팽창시키고
    # 말풍선 테두리 보호 링(바깥 2px)은 건드리지 않는다.
    absorbed = cv2.dilate(absorbed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    absorbed[:2, :] = 0
    absorbed[-2:, :] = 0
    absorbed[:, :2] = 0
    absorbed[:, -2:] = 0
    mask_crop[absorbed > 0] = 255
    return bx1, by1, absorbed > 0


# 말풍선 밖 글자 지우기 — 박스 대신 글자 모양으로 지워 글자 뒤 그림·톤·먹칠을 살린다.
# 박스로 지우면 검은 라벨이 회색으로 뜨고 톤·칸 테두리가 뭉개진다.
_GLYPH_DILATE_PX = 5                 # 글자 마스크를 이만큼 넓힌다 — 3px는 테두리 흔적과 얼룩이 남았다
_MIN_GLYPH_RATIO = 0.01              # 마스크가 박스의 이 비율에 못 미치면 글자를 못 찾은 것으로 보고 박스로 지운다
# 모델이 놓친 곁 조각(후리가나·줄표·기호·테두리 획)을 마스크에 더하는 기준
_GLYPH_ABSORB_REACH_PX = 8           # 넓힌 마스크에서 이 거리 안에 닿는 덩어리만
_GLYPH_ABSORB_MIN_AREA = 8           # 이보다 작은 덩어리는 스크린톤 점으로 보고 둔다
_GLYPH_ABSORB_MAX_AREA_RATIO = 0.35  # 박스 넓이의 이 비율을 넘는 덩어리는 그림·먹칠 바탕으로 보고 둔다


def _bubble_crop_box(image_rgb, bubble_box):
    """_absorb_residual_ink가 보는 말풍선 크롭과 같은 (x1, y1, x2, y2), 너무 작으면 None."""
    img_h, img_w = image_rgb.shape[:2]
    x1, y1 = max(0, int(bubble_box[0])), max(0, int(bubble_box[1]))
    x2, y2 = min(img_w, int(bubble_box[2])), min(img_h, int(bubble_box[3]))
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 8 else None


def _absorb_freeform_ink(crop, mask):
    """글자 마스크 곁의 작은 먹·흰 덩어리를 마스크에 더한다.

    박스 밝기를 OTSU로 둘로 나눠 어두운 덩어리와 밝은 덩어리를 모두 본다 (검은 글자·흰 글자·테두리 글자).
    박스 가장자리에 닿는 덩어리(박스를 가로지르는 그림 선, 바탕 종이·먹칠)는 건드리지 않는다.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    reach = 2 * _GLYPH_ABSORB_REACH_PX + 1
    seed = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    added = np.zeros_like(mask)
    for candidates in (dark, 255 - dark):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
        for label in range(1, num_labels):
            x, y, bw, bh, area = stats[label]
            if area < _GLYPH_ABSORB_MIN_AREA or area > _GLYPH_ABSORB_MAX_AREA_RATIO * h * w:
                continue
            if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                continue
            component = labels == label
            if not (seed[component] > 0).any() or (mask[component] > 0).all():
                continue
            added[component] = 255
    if not added.any():
        return mask
    contours, _ = cv2.findContours(added, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(added, contours, -1, 255, thickness=cv2.FILLED)  # 테두리 글자의 속까지
    return np.maximum(mask, cv2.dilate(added, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))


# 말풍선 밖 글자 상자 곁(글자 크기의 이 배 안)에 남은 글자 조각 — 탐지 상자가 첫 글자나 후리가나, 따로 떨어진
# 기호를 덮지 못하면 원문이 남는다. 글자 모양 모델이 글자로 본 덩어리 가운데 지금 마스크에서
# 글자 크기의 _HALO_REACH배 안에 닿고, 다른 글자 상자와 겹치지 않고, 한 글자 넓이 남짓 이하이며, 살펴본 영역 가장자리에
# 닿지 않는(곁 띠·다른 글줄로 이어지지 않는) 것만 더한다 — 번역 제외된 옆 글자를 지우지 않게
_HALO_RATIO = 1.0
_HALO_REACH = 0.3
_HALO_MAX_AREA = 1.5  # (글자 크기)² 의 이 배
# 글자 모양 모델은 큰 손글씨·제목 곁의 머리카락·얼굴·군중·배경 무늬도 글자로 본다. 넓이 상한을 잴 때 글자 크기를
# _HALO_SIZE_CAP까지만 쳐 주고, _HALO_LONE_MIN_AREA 이상인 덩어리는 홀로 선 조각일 때만 더한다 — 덩어리에 걸친 먹이
# 덩어리와 지금 지울 곳 밖으로 _HALO_LONE_MAX_OUTSIDE 넘게 이어지면 더 큰 그림의 일부다
_HALO_SIZE_CAP = 20
_HALO_LONE_MIN_AREA = 150
_HALO_LONE_MAX_OUTSIDE = 0.2


def _ink_outside_share(gray, component, current):
    """덩어리에 걸친 먹 덩어리들의 넓이 가운데 덩어리(조금 넓힌 것)와 지금 지울 곳 밖에 있는 비율. 먹이 없으면 1."""
    grown = cv2.dilate(component.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ring = grown & ~component
    if not ring.any():
        return 1.0
    dark_ink = gray[component].mean() < gray[ring].mean()
    _, ink = cv2.threshold(gray, 0, 255, (cv2.THRESH_BINARY_INV if dark_ink else cv2.THRESH_BINARY) | cv2.THRESH_OTSU)
    _, labels = cv2.connectedComponents(ink, connectivity=8)
    touching = np.unique(labels[component & (ink > 0)])
    touching = touching[touching > 0]
    if not len(touching):
        return 1.0
    members = np.isin(labels, touching)
    allowed = (cv2.dilate(component.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) | current
    return float((members & ~allowed).sum()) / float(members.sum())


def _absorb_freeform_halo(image_rgb, full_page_mask, box, font_size, text_mask_model, keep_out):
    """상자 곁 글자 조각을 마스크에 더하고, 넓어진 지울 영역 (x1, y1, x2, y2)을 돌려준다. 더한 게 없으면 None."""
    if text_mask_model is None:
        return None
    x1, y1, x2, y2 = box
    size = float(font_size or (y2 - y1))
    margin = max(4, int(round(_HALO_RATIO * size)))
    img_h, img_w = image_rgb.shape[:2]
    hx1, hy1, hx2, hy2 = max(0, x1 - margin), max(0, y1 - margin), min(img_w, x2 + margin), min(img_h, y2 + margin)
    current = full_page_mask[hy1:hy2, hx1:hx2] > 0
    if not current.any():
        return None
    glyph = text_mask_model([image_rgb[hy1:hy2, hx1:hx2]])[0]
    if glyph is None:
        return None
    reach = max(3, int(round(_HALO_REACH * size)))
    near = cv2.dilate(current.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) > 0
    blocked = np.zeros_like(current)
    for ox1, oy1, ox2, oy2 in keep_out:
        bx1, by1, bx2, by2 = max(0, int(ox1) - hx1), max(0, int(oy1) - hy1), int(ox2) - hx1, int(oy2) - hy1
        if bx2 > bx1 and by2 > by1:
            blocked[by1:max(by1, by2), bx1:max(bx1, bx2)] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats((glyph & ~current).astype(np.uint8), connectivity=8)
    added = np.zeros_like(current)
    max_area = _HALO_MAX_AREA * min(size, _HALO_SIZE_CAP) ** 2
    gray = None
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area > max_area:
            continue
        left, top, width, height = stats[label, :4]
        if left <= 0 or top <= 0 or left + width >= hx2 - hx1 or top + height >= hy2 - hy1:
            continue
        component = labels == label
        if not near[component].any() or blocked[component].any():
            continue
        if area >= _HALO_LONE_MIN_AREA:
            if gray is None:
                gray = cv2.cvtColor(image_rgb[hy1:hy2, hx1:hx2], cv2.COLOR_RGB2GRAY)
            if _ink_outside_share(gray, component, current) > _HALO_LONE_MAX_OUTSIDE:
                continue
        added |= component
    if not added.any():
        return None
    added = cv2.dilate(added.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    region = full_page_mask[hy1:hy2, hx1:hx2]
    region[added] = 255
    ys, xs = np.nonzero(added)
    return (min(x1, hx1 + int(xs.min())), min(y1, hy1 + int(ys.min())),
            max(x2, hx1 + int(xs.max()) + 1), max(y2, hy1 + int(ys.max()) + 1))


# 흰 바탕 말풍선 — 글자 상자가 흰 바탕을 거의 다 덮거나 흰 바탕 밖으로 삐져나오면 지울 구멍 둘레가 테두리와 그 밖의 먹·톤이라,
# 지우기 모델이 흰 바탕을 검게·톤으로 채우고 테두리를 다시 그리다 우그러뜨리거나 곁의 선을 구멍 안으로 이어 그린다.
# 그런 말풍선은 지우기를 흰 바탕(속 글자 포함) 윤곽 안으로 줄여 테두리를 두고, 지운 자리는 흰 바탕색으로 칠한다:
# - 닫힌 흰 바탕 윤곽의 _PAPER_COVERED 넘게 지울 때
# - 글자 상자가 흰 바탕 윤곽 밖으로 _PAPER_SPILL_MIN 화소 넘게 나갈 때 — 윤곽 밖은 글자 모양 모델이 글자로 본 곳만 지운다
# 글자 상자가 윤곽 안에 다 들어 있는 말풍선도 깨끗하고 고른 종이면 종이와 글자 자리를 흰 바탕색으로 칠한다 — 테두리가 끊겨
# 닫힌 말풍선으로 보이지 않는 장식 테두리나 톤 곁의 말풍선에서는 지우기 모델이 큰 구멍을 줄무늬·상자 꼴로 채운다. 이때
# 글자 상자 밖으로 이어지는 먹(테두리·그림 선·괘선)은 지우지도 칠하지도 않고, 글자 상자 곁에서 주운 조각은 함께 칠한다.
# 그런 먹 가운데 가는 선은 종이에 섞인 먹으로 세지 않는다 — 글자 상자가 말풍선만큼 큰 작은 말풍선은 상자 안에 테두리가
# 걸려, 섞인 먹으로 세면 칠하지 못하고 지우기 모델이 말풍선 속을 회색이나 곁의 선으로 채운다. 굵은 먹(머리카락·먹칠)은 센다.
# 글자의 절반 넘게가 윤곽 밖에 있으면 그 글의 종이가 아니다 (줄무늬 톤의 흰 줄, 글자 하나를 두른 흰 동그라미)
_PAPER_LIGHT = 170            # 이 밝기 이상 = 흰 바탕
_PAPER_COVERED = 0.9          # 닫힌 흰 바탕 윤곽 중 지우는 비율이 이 이상이면 윤곽 안으로 줄인다
_PAPER_MIN_LIGHT = 0.55       # 흰 바탕 윤곽 중 흰 픽셀 비율 하한 (나머지는 글자)
_PAPER_MAX_DOTS = 0.02        # 윤곽 안 작은 먹 점(스크린톤) 픽셀 비율 상한
_PAPER_CROP_PAD = 8           # 흰 바탕을 찾을 때 말풍선 상자 밖으로 더 보는 폭
_PAPER_MIN_BOX_LIGHT = 0.4    # 글자 상자 안 흰 픽셀 비율 하한 — 검은 상자 속 흰 글자는 상자 대부분이 검다
_PAPER_MIN_TEXT_INSIDE = 0.5  # 글자 가운데 흰 바탕 윤곽 안에 있는 비율 하한
_PAPER_SPILL_MIN = 12         # 글자 상자가 흰 바탕 윤곽 밖으로 이만큼 넘게 나가면 윤곽 안으로 줄인다
_PAPER_MAX_STRAY = 0.02       # 윤곽 안 글자 상자에서 글자가 아닌 먹의 비율 상한 — 넘으면 그림이 섞인 곳이라 칠하지 않는다
_PAPER_SEAM_PX = 4            # 칠할 곳에서 이 거리 안의 지우지 않는 종이를 칠할 색과 견준다
_PAPER_SEAM_MIN = 30          # 견줄 종이 화소가 이보다 적으면 견주지 않는다
_PAPER_SEAM_GAP = 10          # 색 차이가 이 안이면 같은 종이
_PAPER_SEAM_SHARE = 0.9       # 견준 종이 가운데 같은 종이의 비율 하한 — 못 미치면 고르지 않은 종이라 칠하지 않는다
_RUNNING_OUT_SHARE = 0.5      # 글자 상자에 걸친 먹 덩어리 가운데 지우지 않는 곳에 있는 비율이 이 이상이면 그림으로 남긴다
_PAPER_LINE_PX = 5            # 글자 상자 안에 이 폭의 네모가 다 어두운 곳이 있는 먹 덩어리는 선이 아니라 굵은 먹
_PAPER_TONE_GAP = 25          # 종이색과 이만큼 넘게 다른 밝은 화소 = 종이가 아닌 밝은 바탕(옅은 톤·회색 글씨·말풍선 밖 바탕)
_PAPER_DOT_AREA = 12          # 글자 곁이 아닌 먹 덩어리 가운데 이보다 작은 것 = 톤의 점
_PAPER_DOT_COUNT = 5          # 13×13 안에 그런 점이 이만큼 모여 있으면 점 톤
_PAPER_TONE_MIN = 40          # 종이가 아닌 곳의 넓이가 이보다 작으면 종이의 얼룩으로 보고 함께 칠한다
_PAPER_TONE_REACH = 4         # 종이가 아닌 곳의 둘레 이 거리까지도 칠하지 않는다 (톤과 글자 사이의 좁은 종이)
_PAPER_WIDE_MIN = 12        # 글자 상자가 말풍선 상자 밖으로 이만큼 넘게 나가면 글자 상자까지 넓혀 흰 바탕을 다시 찾는다
_PAPER_TEXT_OUT = 0.1         # 넓혀 찾은 흰 바탕에서, 글자 가운데 윤곽 밖에 있는 비율이 이보다 크면 윤곽 밖 글자도 지운다


# 말풍선에서 글자 상자 밑의 흰 바탕 — 크롭 상자(쪽 좌표)와 그 크롭 크기의 배열들: 글자 상자 자리(bool), 흰 화소(bool),
# 흰 바탕(글자 상자의 흰 화소가 가장 많이 속한 흰 덩어리, uint8), 윤곽 안(흰 바탕과 그 속 글자, bool), 글자 모양(bool, 모르면 None)
_BubblePaper = namedtuple("_BubblePaper", "crop_box own light interior hull text")


def _box_overhang(text_box, bubble_box):
    """글자 상자가 말풍선 상자의 네 변을 넘어 나간 길이 가운데 가장 큰 값 (px)."""
    return max(bubble_box[0] - text_box[0], bubble_box[1] - text_box[1],
               text_box[2] - bubble_box[2], text_box[3] - bubble_box[3])


def _bubble_paper(image_rgb, text_box, bubble_box, glyph=None, wide=False):
    """말풍선에서 글자 상자 밑의 흰 바탕을 찾는다. 흰 바탕이 없거나 스크린톤 바탕이면 None.

    glyph는 쪽 안으로 자른 글자 상자 크기의 글자 모양 마스크. wide=True면 말풍선 상자와 글자 상자를 합친 곳에서 찾는다.
    """
    # 말풍선 상자를 조금 넓혀 본다 — 네모 상자(줄거리 칸)는 탐지 상자가 테두리 안쪽에 딱 붙어 흰 바탕이 상자 끝에
    # 닿으면 닫힌 말풍선이 아닌 것으로 보인다
    pad = _PAPER_CROP_PAD
    if wide:
        bubble_box = (min(bubble_box[0], text_box[0]), min(bubble_box[1], text_box[1]),
                      max(bubble_box[2], text_box[2]), max(bubble_box[3], text_box[3]))
    crop_box = _bubble_crop_box(image_rgb, (bubble_box[0] - pad, bubble_box[1] - pad,
                                            bubble_box[2] + pad, bubble_box[3] + pad))
    if crop_box is None:
        return None
    bx1, by1, bx2, by2 = crop_box
    gray = cv2.cvtColor(image_rgb[by1:by2, bx1:bx2], cv2.COLOR_RGB2GRAY)
    tx1, ty1 = max(0, int(text_box[0]) - bx1), max(0, int(text_box[1]) - by1)
    tx2, ty2 = min(bx2 - bx1, int(np.ceil(text_box[2])) - bx1), min(by2 - by1, int(np.ceil(text_box[3])) - by1)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    light = gray >= _PAPER_LIGHT
    if light[ty1:ty2, tx1:tx2].mean() < _PAPER_MIN_BOX_LIGHT:
        return None
    _, white_labels = cv2.connectedComponents(light.astype(np.uint8), connectivity=4)
    inside = white_labels[ty1:ty2, tx1:tx2]
    inside = inside[inside > 0]
    if not inside.size:
        return None
    interior = (white_labels == int(np.bincount(inside).argmax())).astype(np.uint8)
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(interior)
    cv2.drawContours(hull, contours, -1, 1, thickness=cv2.FILLED)  # 흰 바탕과 그 속 글자
    hull = hull > 0
    area = int(hull.sum())
    if area == 0 or light[hull].mean() < _PAPER_MIN_LIGHT:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats((hull & ~light).astype(np.uint8), connectivity=8)
    dots = sum(int(stats[k, cv2.CC_STAT_AREA]) for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] < 6)
    if dots > _PAPER_MAX_DOTS * area:
        return None  # 스크린톤 바탕
    own = np.zeros(hull.shape, dtype=bool)
    own[ty1:ty2, tx1:tx2] = True
    return _BubblePaper(crop_box, own, light, interior, hull, _glyph_in_crop(image_rgb, text_box, glyph, crop_box, own))


def _holds_text(paper):
    """글자의 _PAPER_MIN_TEXT_INSIDE 이상이 흰 바탕 윤곽 안에 있는가 (글자 모양을 모르면 그렇다고 본다)."""
    return paper.text is None or (paper.text & paper.hull).sum() >= _PAPER_MIN_TEXT_INSIDE * paper.text.sum()


def _paper_closed(interior):
    return not (interior[0].any() or interior[-1].any() or interior[:, 0].any() or interior[:, -1].any())


def _box_covers_paper(paper, box):
    """Test the non-spill fill without a page-sized trial mask or a color measurement."""
    if paper is None or not _holds_text(paper) or not _paper_closed(paper.interior):
        return False
    bx1, by1, bx2, by2 = paper.crop_box
    x1, y1, x2, y2 = box
    # create_mask_from_coords uses cv2.rectangle: the lower-right pixel is included.
    left, top = max(x1, bx1), max(y1, by1)
    right, bottom = min(x2 + 1, bx2), min(y2 + 1, by2)
    if right <= left or bottom <= top:
        return False
    overlap = paper.hull[top - by1:bottom - by1, left - bx1:right - bx1]
    return np.count_nonzero(overlap) >= _PAPER_COVERED * np.count_nonzero(paper.hull)


def _paper_median(crop, interior):
    """Exact per-channel median without a packed RGB array for large uint8 regions."""
    # calcHist uses float32 bins. Every count up to 2**24 is exactly representable.
    if crop.dtype == interior.dtype == np.uint8 and 4096 <= interior.size <= 2 ** 24:
        count = cv2.countNonZero(interior)
        if count:
            ranks = ((count - 1) // 2, count // 2)
            color = np.empty(3, np.uint8)
            for channel in range(3):
                hist = cv2.calcHist([crop], [channel], interior, [256], [0, 256])
                cumulative = np.cumsum(hist, dtype=np.int64)
                lo, hi = np.searchsorted(cumulative, ranks, side="right")
                color[channel] = (lo + hi) // 2
            return color
    return np.median(crop[interior > 0], axis=0).astype(np.uint8)


def _bubble_paper_fill(image_rgb, full_page_mask, paper, spill=False, absorbed=None, keep_text_outside=False):
    """흰 바탕 말풍선(paper)의 지울 곳을 흰 바탕 안으로 줄이고 (칠할 픽셀 bool, 색)을 돌려준다. 해당하지 않으면 None.

    spill=True면 흰 바탕을 거의 다 덮지 않는 말풍선도 다룬다 (글자 모양을 알아야 한다). absorbed는 글자 상자 곁에서 주워
    지울 곳에 더한 조각 (_absorb_residual_ink가 돌려준 값). keep_text_outside=True면 글자의 _PAPER_TEXT_OUT 넘게가
    흰 바탕 윤곽 밖에 있을 때 닫힌 말풍선이어도 윤곽 밖 글자를 지울 곳에 남긴다.
    """
    if paper is None or not _holds_text(paper):
        return None
    bx1, by1, bx2, by2 = paper.crop_box
    crop = image_rgb[by1:by2, bx1:bx2]
    mask_crop = full_page_mask[by1:by2, bx1:bx2]
    mask = mask_crop > 0
    if not mask.any():
        return None
    interior, hull = paper.interior, paper.hull
    color = _paper_median(crop, interior)
    # 흰 바탕이 말풍선 상자 밖으로 이어지면 닫힌 말풍선이 아니다
    closed = _paper_closed(interior)
    if closed and keep_text_outside and paper.text is not None \
            and (paper.text & ~hull).sum() > _PAPER_TEXT_OUT * paper.text.sum():
        closed = False
    if closed and (hull & mask).sum() >= _PAPER_COVERED * int(hull.sum()):
        mask_crop[~hull] = 0  # 테두리와 그 밖은 지우지 않는다
        fill = hull & mask
    elif spill and paper.text is not None:
        fill = _spilled_paper_fill(crop, mask_crop, paper, color, _in_paper_crop(paper, absorbed))
        if fill is None:
            return None
    else:
        return None
    page_fill = np.zeros(full_page_mask.shape, dtype=bool)
    page_fill[by1:by2, bx1:bx2] = fill
    return page_fill, color


def _in_paper_crop(paper, absorbed):
    """주운 조각(absorbed — (왼쪽 x, 위 y, 말풍선 상자 크기 bool))을 흰 바탕 크롭 크기(bool)로 옮긴다. 없으면 None."""
    if absorbed is None:
        return None
    x, y, piece = absorbed
    placed = np.zeros(paper.own.shape, dtype=bool)
    gx, gy = x - paper.crop_box[0], y - paper.crop_box[1]
    x1, y1 = max(0, gx), max(0, gy)
    x2, y2 = min(placed.shape[1], gx + piece.shape[1]), min(placed.shape[0], gy + piece.shape[0])
    if x2 > x1 and y2 > y1:
        placed[y1:y2, x1:x2] = piece[y1 - gy:y2 - gy, x1 - gx:x2 - gx]
    return placed


def _glyph_in_crop(image_rgb, text_box, glyph, crop_box, own):
    """글자 상자 크기의 글자 모양 마스크를 말풍선 크롭 크기(bool)로 옮긴다 — 글자 상자(own) 안만. 마스크가 없거나 크기가 다르면 None."""
    clipped = _clip_coords_to_image(image_rgb, text_box)
    if glyph is None or clipped is None or glyph.shape != (clipped[3] - clipped[1], clipped[2] - clipped[0]):
        return None
    text = np.zeros(own.shape, dtype=bool)
    gx1, gy1 = clipped[0] - crop_box[0], clipped[1] - crop_box[1]
    x1, y1 = max(0, gx1), max(0, gy1)
    x2, y2 = min(own.shape[1], gx1 + glyph.shape[1]), min(own.shape[0], gy1 + glyph.shape[0])
    if x2 > x1 and y2 > y1:
        text[y1:y2, x1:x2] = glyph[y1 - gy1:y2 - gy1, x1 - gx1:x2 - gx1]
    return text & own


def _ink_running_out(paper, stray, mask):
    """글자 상자 안의 글자 아닌 먹(stray) 가운데 지우지 않는 곳으로 이어지는 먹 덩어리(테두리·그림 선)에 든 것.

    (남길 먹 — 그 먹과 가장자리 한 화소(bool), 그 먹 가운데 가는 선(bool))을 돌려준다. 덩어리의 _RUNNING_OUT_SHARE 이상이
    지우지 않는 곳에 있어야 한다 — 글자 상자가 거의 다 덮는 작은 테두리나 짧은 선은 한쪽만 남기지 않고 글자와 함께 지운다.
    글자 상자 안에 _PAPER_LINE_PX 폭의 네모가 다 어두운 곳이 있는 덩어리는 가는 선이 아니다. 그런 먹이 없으면 (None, None)."""
    if not stray.any():
        return None, None
    dark = ~paper.light
    count, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    total = np.bincount(labels.ravel(), minlength=count)
    away = np.bincount(labels[dark & ~paper.own & ~mask], minlength=count)
    away[0] = 0
    running = stray & np.isin(labels, np.nonzero((away > 0) & (away >= _RUNNING_OUT_SHARE * total))[0])
    if not running.any():
        return None, None
    core = (cv2.erode(dark.astype(np.uint8), np.ones((_PAPER_LINE_PX, _PAPER_LINE_PX), np.uint8)) > 0) & paper.own
    lines = running & ~np.isin(labels, np.unique(labels[core]))
    return (cv2.dilate(running.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~paper.text, lines


def _paper_tone(crop, paper, color, near_text):
    """윤곽 안 글자 상자에서 종이가 아닌 곳(bool, _PAPER_TONE_REACH만큼 넓힘) — 글자 곁은 빼고 본다. 없으면 None.

    종이색과 _PAPER_TONE_GAP 넘게 다른 밝은 곳(옅은 톤·회색 글씨)과, 작은 먹 점이 모여 있는 곳(점 톤)."""
    within = paper.hull & paper.own
    if crop.dtype == np.uint8 and color.dtype == np.uint8:
        # Python integers avoid wrapping the inclusive bounds at 0 or 255.
        low = tuple(max(0, int(c) - _PAPER_TONE_GAP) for c in color)
        high = tuple(min(255, int(c) + _PAPER_TONE_GAP) for c in color)
        far = cv2.inRange(crop, low, high) == 0
    else:
        far = np.abs(crop.astype(np.int16) - color.astype(np.int16)).max(axis=2) > _PAPER_TONE_GAP
    off = (within & paper.light & ~near_text & far).astype(np.uint8)
    tone = cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    stray = (within & ~paper.light & ~near_text).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(stray, connectivity=8)
    dots = np.nonzero(stats[1:, cv2.CC_STAT_AREA] < _PAPER_DOT_AREA)[0] + 1
    if len(dots) >= _PAPER_DOT_COUNT:
        centers = np.zeros(stray.shape, np.float32)
        centers[np.round(centroids[dots, 1]).astype(int), np.round(centroids[dots, 0]).astype(int)] = 1.0
        tone |= (cv2.boxFilter(centers, -1, (13, 13), normalize=False) >= _PAPER_DOT_COUNT) & within
    if int(tone.sum()) < _PAPER_TONE_MIN:
        return None
    size = 2 * _PAPER_TONE_REACH + 1
    return cv2.dilate(tone.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def _spilled_paper_fill(crop, mask_crop, paper, color, absorbed=None):
    """흰 바탕 윤곽 안의 글자 상자에서 칠할 픽셀(bool)을 돌려준다. 종이색(color)으로 칠하기 어려운 곳이면 None.

    윤곽 밖은 글자만 남기고 지울 곳에서 뺀다(mask_crop을 고친다). 글자 상자가 윤곽 밖으로 삐져나오지 않은 말풍선에서는
    글자 상자 밖으로 이어지는 먹(_ink_running_out)을 지울 곳과 칠할 곳에서 빼고 — 그 가운데 가는 선은 섞인 먹으로 세지도
    않는다 — 글자 상자 곁에서 주워 지울 곳에 더한 조각(absorbed — 크롭 크기 bool)은 윤곽 안이면 함께 칠한다.
    윤곽 안에 든 종이가 아닌 곳(_paper_tone — 옅은 톤, 점 톤, 회색 글씨, 점선 테두리 밖의 바탕)은 칠하지 않고 그 자리의
    글자만 지운다 — 종이색으로 덮으면 톤 한가운데에 네모난 자국이 난다."""
    own, hull, text = paper.own, paper.hull, paper.text
    mask = mask_crop > 0
    spilled = int((own & mask & ~hull).sum()) >= _PAPER_SPILL_MIN
    within = hull & own
    near_text = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    stray = within & ~paper.light & ~near_text
    kept, lines = (None, None) if spilled else _ink_running_out(paper, stray, mask)
    mixed = stray if lines is None else stray & ~lines
    if int(mixed.sum()) > _PAPER_MAX_STRAY * int(within.sum()):
        return None  # 흰 바탕에 글자가 아닌 먹이 섞였다
    fill = within & mask
    tone = _paper_tone(crop, paper, color, near_text)
    if tone is not None:
        fill &= ~tone
    if kept is not None:
        fill &= ~kept
    if not spilled and absorbed is not None:
        fill |= absorbed & hull & mask
    deep = cv2.erode(paper.interior, np.ones((5, 5), np.uint8)) > 0  # 글자·테두리 가장자리의 흐린 화소를 뺀 종이
    size = 2 * _PAPER_SEAM_PX + 1
    seam = (cv2.dilate(fill.astype(np.uint8), np.ones((size, size), np.uint8)) > 0) & deep & ~mask
    if int(seam.sum()) >= _PAPER_SEAM_MIN:
        gap = np.abs(crop[seam].astype(np.int16) - color.astype(np.int16)).max(axis=1)
        if (gap <= _PAPER_SEAM_GAP).mean() < _PAPER_SEAM_SHARE:
            return None  # 고르지 않은 종이 — 한 가지 색으로 칠하면 자국이 난다
    text_out = cv2.dilate((text & ~hull).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    mask_crop[own & ~hull & ~text_out] = 0  # 흰 바탕 밖은 글자만 지운다
    if kept is not None:
        mask_crop[kept] = 0  # 글자 상자 밖으로 이어지는 먹은 그림이다
    if tone is not None:  # 종이가 아닌 곳은 그 자리의 글자만(글자 둘레의 흰 번짐까지) 지운다
        size = 2 * _GLYPH_DILATE_PX + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask_crop[tone & ~(cv2.dilate(text.astype(np.uint8), kernel) > 0)] = 0
    return fill


# 검게 칠한 상자에 든 흰 테두리 글자 — 글자를 두른 흰 테두리는 말풍선의 흰 바탕이 아니다. 글자 상자에 걸친 밝은 덩어리(테두리)와
# 그 속의 글자를 상자 색으로 메운다. 밝은 덩어리는 테두리의 흐린 가장자리까지 잡도록 _RIM_SOFT_LUMA 이상으로 가르고, 상자
# 가장자리에 닿는 덩어리(상자 테두리 선·상자 밖 종이)는 뺀다. 메울 곳 밖의 상자가 거의 다 어두울 때만 메운다
_RIM_SOFT_LUMA = 48
_RIM_GROW_PX = 3         # 메울 모양을 이만큼 넓힌다 — 문턱 아래로 흐려진 테두리 가장자리까지
_RIM_BOX_DARK = 96       # 이 밝기 미만 = 상자의 검은 바탕
_RIM_BOX_SHARE = 0.9     # 메울 곳 밖 화소 가운데 검은 바탕의 비율이 이 이상이어야 검게 칠한 상자


def _dark_box_rim_fill(image_rgb, text_box, bubble_box):
    """검게 칠한 상자에 든 흰 테두리 글자의 (칠할 픽셀 — 쪽 크기 bool, 상자 색). 그런 상자가 아니면 None.

    글자 상자(text_box)에 걸친 밝은 덩어리와 그 속을 메운 모양을 칠한다 — 글자 상자 밖으로 나간 글자 끝도 같은 덩어리면 함께.
    """
    crop_box = _bubble_crop_box(image_rgb, bubble_box)
    if crop_box is None:
        return None
    bx1, by1, bx2, by2 = crop_box
    crop = image_rgb[by1:by2, bx1:bx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    tx1, ty1 = max(0, int(text_box[0]) - bx1), max(0, int(text_box[1]) - by1)
    tx2, ty2 = min(bx2 - bx1, int(np.ceil(text_box[2])) - bx1), min(by2 - by1, int(np.ceil(text_box[3])) - by1)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    soft = gray >= _RIM_SOFT_LUMA
    _, labels = cv2.connectedComponents(soft.astype(np.uint8), connectivity=8)
    edge = np.setdiff1d(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]), [0])
    inside = np.setdiff1d(np.unique(labels[ty1:ty2, tx1:tx2]), np.append(edge, 0))
    if not inside.size:
        return None
    contours, _ = cv2.findContours(np.isin(labels, inside).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(hull, contours, -1, 1, thickness=cv2.FILLED)  # 테두리와 그 속 글자
    # 테두리 가장자리의 옅은 화소까지 덮게 넓히되 상자 테두리 선(가장자리에 닿는 밝은 덩어리)은 남긴다
    size = 2 * _RIM_GROW_PX + 1
    frame = cv2.dilate(np.isin(labels, edge).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hull = (cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0) & ~frame
    rest = ~hull
    if not rest.any() or (gray[rest] < _RIM_BOX_DARK).mean() < _RIM_BOX_SHARE:
        return None
    page_fill = np.zeros(image_rgb.shape[:2], dtype=bool)
    page_fill[by1:by2, bx1:bx2] = hull
    return page_fill, np.median(crop[rest & (gray < _RIM_BOX_DARK)], axis=0).astype(np.uint8)


# 지우기 모델이 바꾼 화소 덩어리의 둘레(바뀌지 않은 화소)가 거의 다 흰 종이이거나 거의 다 먹칠이면 그 덩어리를 둘레 색으로
# 고르게 칠한다 — 모델은 조각 안의 다른 무늬(톤·그림·칸 선)를 끌어와 흰 해설 칸이나 종이 위 글자 자리에 줄무늬·얼룩을
# 남기곤 한다. 선이 지나가는 자리는 둘레에 그 선이 걸려 건드리지 않는다
_FLAT_CHANGED = 12       # 원본과 이만큼 넘게 달라진 화소 = 모델이 바꾼 화소
_FLAT_MIN_AREA = 20      # 이보다 작은 덩어리는 두고 본다
_FLAT_RING_PX = 4        # 덩어리 둘레로 볼 띠의 폭
_FLAT_MIN_RING = 30      # 둘레 화소가 이보다 적으면 판단하지 않는다
_FLAT_LIGHT = 225        # 이 밝기 이상 = 흰 종이
_FLAT_DARK = 40          # 이 밝기 이하 = 먹칠
_FLAT_SHARE = 0.985      # 둘레 화소 가운데 이 비율 이상이 한쪽이어야 한다


def _flat_changes(image_rgb, inpainted_rgb, mask):
    """Only join changed pixels inside the erase mask; keep the output binary."""
    active = (mask > 0).astype(np.uint8)
    # inRange is inclusive. Inverting keeps pixels with any absolute RGB delta > threshold.
    within = cv2.inRange(cv2.absdiff(image_rgb, inpainted_rgb), (0, 0, 0), (_FLAT_CHANGED,) * 3)
    return cv2.morphologyEx(~within & active, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & active


def _flatten_plain_spots(image_rgb, inpainted_rgb, full_page_mask):
    """한 가지 색 바탕에 둘러싸인 지운 자리를 그 색으로 고르게 칠한다 (inpainted_rgb를 고친다). 칠한 덩어리 수를 돌려준다."""
    # The final mask bounds every component. Keep the full ring and closing halo.
    pad = _FLAT_RING_PX + 1
    if full_page_mask.dtype != np.uint8:
        full_page_mask = (full_page_mask > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(full_page_mask)
    if not w or not h:
        return 0
    roi = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    image_rgb, inpainted_rgb = image_rgb[roi], inpainted_rgb[roi]
    changed = _flat_changes(image_rgb, inpainted_rgb, full_page_mask[roi])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    if count <= 1:
        return 0
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = changed.shape
    kernel = np.ones((2 * _FLAT_RING_PX + 1, 2 * _FLAT_RING_PX + 1), np.uint8)
    filled = 0
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < _FLAT_MIN_AREA:
            continue
        y1, y2, x1, x2 = max(0, y - pad), min(height, y + h + pad), max(0, x - pad), min(width, x + w + pad)
        piece = labels[y1:y2, x1:x2] == k
        ring = (cv2.dilate(piece.astype(np.uint8), kernel) > 0) & (changed[y1:y2, x1:x2] == 0)
        if int(ring.sum()) < _FLAT_MIN_RING:
            continue
        values = gray[y1:y2, x1:x2][ring]
        if (values >= _FLAT_LIGHT).mean() >= _FLAT_SHARE or (values <= _FLAT_DARK).mean() >= _FLAT_SHARE:
            inpainted_rgb[y1:y2, x1:x2][piece] = np.median(image_rgb[y1:y2, x1:x2][ring], axis=0).astype(np.uint8)
            filled += 1
    return filled


def _glyph_masks(text_mask_model, image_rgb, boxes):
    """박스마다 넓히기 전 글자 모양 마스크(bool). 모델이 없으면 None들."""
    if text_mask_model is None or not boxes:
        return [None] * len(boxes)
    return text_mask_model([image_rgb[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])


def _freeform_erase_masks(image_rgb, boxes, glyphs):
    """말풍선 밖 글자 박스마다 지울 마스크(박스 크기 uint8)를 만든다. None이면 박스 전체를 지운다."""
    size = 2 * _GLYPH_DILATE_PX + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    masks = []
    for (x1, y1, x2, y2), glyph in zip(boxes, glyphs):
        if glyph is None or glyph.mean() < _MIN_GLYPH_RATIO:
            masks.append(None)  # 글자를 못 찾았다 — 글자를 남기느니 박스째 지운다
            continue
        masks.append(_absorb_freeform_ink(image_rgb[y1:y2, x1:x2], cv2.dilate(glyph.astype(np.uint8) * 255, kernel)))
    return masks


# 글자 바로 둘레가 흰 종이가 아닌 말풍선 글(옷·간판 무늬, 톤, 검은 이름표, 그림 위)은 상자째가 아니라 글자 모양으로 지운다 —
# 상자째 지우면 지우기 모델이 큰 네모 구멍을 줄무늬나 둘레의 흰 종이로 메운다. 지울 모양 바로 밖 _OFF_PAPER_RING_PX 띠에서
# 흰 화소(_OFF_PAPER_LIGHT 이상)가 _OFF_PAPER_SHARE에 못 미칠 때 그렇게 한다. 흰 말풍선 속 글은 상자째 지워야
# 글자 모양 모델이 놓친 획이 남지 않고, 흰 바탕을 거의 다 덮는 이름표는 흰 바탕 칠하기가 맡는다.
# 둘레가 희어도 글자가 한 덩이 흰 바탕 위에 있지 않으면(줄무늬·옅은 톤이 지나가는 말풍선, 글자가 빽빽해 둘레 띠가 이름표
# 밖 종이에 걸리는 검은 이름표) 상자째 지울 때 지우기 모델이 말풍선 속을 바깥 무늬나 종이로 채운다. 그런 글은 글자 모양
# 마스크를 믿을 만할 때 — 상자 속 먹의 _SHAPED_MIN_INK 이상을 덮거나 글자가 곁보다 밝을 때 — 글자 모양으로 지운다.
# 그림 위 손글씨처럼 마스크가 먹을 다 잡지 못한 글은 획이 남으므로 상자째 지운다
_OFF_PAPER_RING_PX = 5
_OFF_PAPER_LIGHT = 200
_OFF_PAPER_SHARE = 0.5
_SHAPED_MIN_INK = 0.8


def _glyph_explains_ink(gray, glyph):
    """글자 모양 마스크(상자 크기 bool)가 상자 속 글자를 다 잡았다고 볼 만한가.

    상자 속 먹(밝기 128 미만)의 _SHAPED_MIN_INK 이상이 마스크(2px 넓힘) 안에 있거나, 글자가 곁의 띠보다 밝으면(어두운
    바탕의 흰 글자) 그렇다고 본다.
    """
    near = cv2.dilate(glyph.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    band = near & ~glyph
    if glyph.any() and band.any() and gray[glyph].mean() > gray[band].mean():
        return True
    dark = gray < 128
    return (dark & near).sum() >= _SHAPED_MIN_INK * dark.sum()


def _off_paper_erase_masks(image_rgb, erase_entries, boxes, glyphs, papers):
    """말풍선마다 글자 모양 지울 마스크(상자 크기 uint8), 상자째 지울 말풍선은 None.

    erase_entries는 말풍선마다 (넓힌 글 상자, 말풍선 상자), boxes는 쪽 안으로 자른 글 상자(쪽 밖이면 None),
    glyphs는 None이 아닌 상자 차례의 글자 모양 마스크, papers는 말풍선마다 글자 상자 밑의 흰 바탕(없으면 None).
    """
    masks = [None] * len(boxes)
    inside = [index for index, box in enumerate(boxes) if box is not None]
    shaped = _freeform_erase_masks(image_rgb, [boxes[index] for index in inside], glyphs)
    if all(mask is None for mask in shaped):
        return masks
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    size = 2 * _OFF_PAPER_RING_PX + 1
    kernel = np.ones((size, size), np.uint8)
    for index, mask, glyph in zip(inside, shaped, glyphs):
        if mask is None:
            continue
        paper = papers[index]
        x1, y1, x2, y2 = boxes[index]
        ring = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
        if int(ring.sum()) < 20 or (gray[y1:y2, x1:x2][ring] >= _OFF_PAPER_LIGHT).mean() >= _OFF_PAPER_SHARE:
            if (paper is None or not _holds_text(paper)) and _glyph_explains_ink(gray[y1:y2, x1:x2], glyph):
                masks[index] = mask
            continue
        if not _box_covers_paper(paper, boxes[index]):
            masks[index] = mask
    return masks


def _measure_looks(image_rgb, entries, glyphs, freeform=False):
    """(대사, 박스)마다 지우기 전 원문 글자 모양을 재서 대사에 붙인다 — 식자가 흰 글자·외곽선을 따른다.

    freeform=True는 말풍선 밖 글자 — 흰 종이 위 검은 외곽선 흰 글자 검사를 더 한다 (말풍선 속 글자는 이 검사 없이 잰다).
    """
    for (element, (x1, y1, x2, y2)), glyph in zip(entries, glyphs):
        element.look = (measure_text_look(image_rgb[y1:y2, x1:x2], glyph, element.font_size, freeform=freeform)
                        if glyph is not None else None)


# 원문 글자색은 글 상자를 _TINT_PAD만큼 넓힌 조각에서, 그 조각으로 따로 낸 글자 모양 마스크로 잰다 — 지울 상자는 말풍선
# 테두리 안으로 좁혀져 있어 바탕이 덜 보이고, 색 판정의 문턱은 이 조각의 마스크에 맞춰져 있다. 흑백 쪽에서는 재지 않는다
_TINT_PAD = 4
_TINT_MIN_SIDE = 8


def _measure_tints(text_mask_model, image_rgb, elements):
    """글자 모양을 잰 대사마다 한 가지 색으로 칠한 글이면 그 색을 look["tint"]에 붙인다 — 식자가 그 색으로 그린다."""
    if text_mask_model is None:
        return
    height, width = image_rgb.shape[:2]
    measured, crops = [], []
    for element in elements:
        if element.look is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in element.text_box[:4])
        x1, y1 = max(0, x1 - _TINT_PAD), max(0, y1 - _TINT_PAD)
        x2, y2 = min(width, x2 + _TINT_PAD), min(height, y2 + _TINT_PAD)
        if x2 - x1 < _TINT_MIN_SIDE or y2 - y1 < _TINT_MIN_SIDE:
            continue
        measured.append(element)
        crops.append(np.ascontiguousarray(image_rgb[y1:y2, x1:x2]))
    if not crops:
        return
    for element, crop, glyph in zip(measured, crops, text_mask_model(crops)):
        tint = measure_text_tint(crop, glyph, element.font_size)
        if tint is not None:
            element.look["tint"] = tint


def _measure_rims(all_page_data, inpainted_pages, rim_jobs):
    """말풍선 밖 글자마다 원문 테두리 폭을 지운 그림을 바탕 삼아 재서 look["rim_px"]·["rim_polarity"]에 붙인다.

    지우기가 다 끝난 뒤라야 글자 뒤 바탕(지운 그림)을 안다. 흰 종이·먹칠 바탕(basis "plain")은 테두리가 바탕과 같은 색이라
    보이지도 재지지도 않아 건너뛴다. look은 실행 중 값이라 대사집에 쓰지 않는다 (serialization).
    """
    for page_idx, entries, glyphs in rim_jobs:
        original, erased = all_page_data[page_idx].image_rgb, inpainted_pages[page_idx]
        img_h, img_w = original.shape[:2]
        for (element, (x1, y1, x2, y2)), glyph in zip(entries, glyphs):
            look = element.look
            if glyph is None or not look or look.get("basis") == "plain":
                continue
            pad = rim_window_px(element.font_size)
            wx1, wy1, wx2, wy2 = max(0, x1 - pad), max(0, y1 - pad), min(img_w, x2 + pad), min(img_h, y2 + pad)
            mask = np.zeros((wy2 - wy1, wx2 - wx1), bool)
            mask[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1] = glyph
            rim = measure_rim(original[wy1:wy2, wx1:wx2], erased[wy1:wy2, wx1:wx2], mask, element.font_size)
            if rim is not None:
                look["rim_px"], look["rim_polarity"] = rim


def _is_grayscale(image_rgb):
    """흑백 페이지인가 — 8픽셀 간격으로 본 모든 점에서 RGB 채널 차이가 8 미만."""
    sample = image_rgb[::8, ::8].astype(np.int16)
    return bool(np.abs(sample[..., 0] - sample[..., 1]).max() < 8
                and np.abs(sample[..., 1] - sample[..., 2]).max() < 8)


def _expand_box_within(text_box, pad, outer_box=None, border_keep=2):
    """텍스트 박스를 pad만큼 넓히되, outer_box(말풍선) 테두리는 침범하지 않습니다.

    탐지 박스가 글자에 빠듯하면 가장자리에 글자가 미세하게 남아 인페인팅 시
    검은 노이즈가 생기므로 넉넉하게 확장한다. 단:
    - 말풍선 테두리 안쪽 border_keep px까지만 확장 (테두리 선 보존)
    - 어떤 경우에도 원래 텍스트 박스보다 작아지지 않음 (잔상 방지 우선)
    """
    x1, y1, x2, y2 = (float(v) for v in text_box[:4])
    ex1, ey1, ex2, ey2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    if outer_box is not None:
        ox1, oy1, ox2, oy2 = (float(v) for v in outer_box[:4])
        ex1 = max(ex1, ox1 + border_keep)
        ey1 = max(ey1, oy1 + border_keep)
        ex2 = min(ex2, ox2 - border_keep)
        ey2 = min(ey2, oy2 - border_keep)
    return [min(ex1, x1), min(ey1, y1), max(ex2, x2), max(ey2, y2)]


def inpaint_pages_in_batch(models, all_page_data: List[PageData]) -> List[np.ndarray]:
    """
    여러 페이지의 모든 텍스트 영역을 하나의 배치로 Inpaint합니다.

    결과 합성은 마스크 영역(지운 글자 부분)에만 적용한다. 컨텍스트 패치의
    나머지 픽셀은 원본 그대로 유지되므로 글자 주변 그림이 열화되지 않는다.
    """
    lama_model = models['inpainting']
    text_mask_model = models.get('text_mask')
    all_patches_to_inpaint = []
    all_patches_metadata = []
    gray_pages = set()
    page_masks = {}  # 쪽 번호 → 지우기 모델이 지울 곳 — 다 지운 뒤 한 가지 색 바탕의 자리를 고르게 칠할 때 쓴다
    rim_jobs = []  # (쪽 번호, 말풍선 밖 (대사, 박스), 글자 마스크) — 다 지운 뒤 원문 테두리 폭을 잰다

    # 원본 이미지를 복사하여 최종 결과물로 사용할 리스트를 초기화합니다.
    inpainted_pages = [p.image_rgb.copy() for p in all_page_data]

    bubble_pad = max(0, int(config.INPAINT_BUBBLE_MASK_PADDING))
    freeform_pad = max(0, int(config.INPAINT_MASK_PADDING))

    logger.info("모든 페이지에서 Inpaint할 영역을 수집 중...")
    for page_idx, page_data in enumerate(all_page_data):
        plan = _page_erase_plan(page_data, text_mask_model, bubble_pad, freeform_pad)
        if plan is None:
            continue
        coords_to_erase, own_regions, full_page_mask, fills, freeform_entries, freeform_glyphs, grayscale = plan
        if grayscale:
            gray_pages.add(page_idx)
        rim_jobs.append((page_idx, freeform_entries, freeform_glyphs))
        # 말풍선 흰 바탕은 먼저 칠한다 — 지우기 모델은 칠한 그림을 보고 남은 곳만 지운다
        source = page_data.image_rgb
        if fills:
            source = inpainted_pages[page_idx]
            for fill, color in fills:
                # Keep the original page-size fill, but only index its nonempty bounds.
                x, y, w, h = cv2.boundingRect(fill.view(np.uint8))
                if w and h:
                    roi = np.s_[y:y + h, x:x + w]
                    active = fill[roi]
                    source[roi][active] = color
                    full_page_mask[roi][active] = 0
        page_masks[page_idx] = full_page_mask
        for patch, patch_mask, coords, own_region in _context_patches(source, full_page_mask,
                                                                      coords_to_erase, own_regions):
            all_patches_to_inpaint.append((patch, patch_mask))
            all_patches_metadata.append({'page_idx': page_idx, 'coords': coords, 'own_region': own_region})

    if not all_patches_to_inpaint:
        logger.info("Inpaint할 텍스트가 없습니다.")
        return inpainted_pages

    # 모든 페이지의 모든 패치를 한 번에 처리
    inpainted_patches = erase_patches_in_batch(lama_model, all_patches_to_inpaint)

    logger.info("Inpaint된 패치를 원본 페이지에 다시 적용 중...")
    for i, patch_meta in enumerate(tqdm(all_patches_metadata, desc="Applying Patches")):
        page_idx = patch_meta['page_idx']
        inpainted_patch = inpainted_patches[i]
        if page_idx in gray_pages:  # 흑백 페이지 — LaMa가 지어낸 옅은 색을 없앤다
            inpainted_patch = cv2.cvtColor(cv2.cvtColor(inpainted_patch, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        _paste_patch(inpainted_pages[page_idx], inpainted_patch, all_patches_to_inpaint[i][1],
                     patch_meta['coords'], patch_meta['own_region'])

    for page_idx, full_page_mask in page_masks.items():
        _flatten_plain_spots(all_page_data[page_idx].image_rgb, inpainted_pages[page_idx], full_page_mask)
    _measure_rims(all_page_data, inpainted_pages, rim_jobs)
    return inpainted_pages


def _page_erase_plan(page_data: PageData, text_mask_model, bubble_pad: int, freeform_pad: int):
    """한 쪽에서 지울 곳을 정하고 원문 글자 모양을 잰다. 지울 글자가 없으면 None.

    (지울 박스, 합성 소유 영역, 쪽 마스크, 말풍선 흰 바탕 칠하기 [(칠할 픽셀, 색)], 말풍선 밖 (대사, 박스),
    말풍선 밖 글자 모양 마스크, 흑백 여부). 소유 영역 밖 픽셀은 그 패치가 절대 덮어쓰지 않는다 — 공유 마스크 때문에 큰 패치
    (축소→복원으로 화질이 떨어진 것)가 이웃 말풍선 영역을 흐릿한 버전으로 덮어쓰는 사고를 막는다.
    """
    all_coords_to_erase = []
    own_regions = []
    bubble_erase_entries = []
    for bubble in page_data.speech_bubbles:
        expanded_box = _expand_box_within(bubble.text_element.text_box, bubble_pad, bubble.bubble_box)
        bubble_erase_entries.append((expanded_box, bubble.bubble_box))
        all_coords_to_erase.append(expanded_box)
        own_regions.append([
            min(expanded_box[0], bubble.bubble_box[0]),
            min(expanded_box[1], bubble.bubble_box[1]),
            max(expanded_box[2], bubble.bubble_box[2]),
            max(expanded_box[3], bubble.bubble_box[3]),
        ])
    freeform_entries = []
    freeform_slots = []  # all_coords_to_erase에서 그 말풍선 밖 글자의 자리
    for ff_text in page_data.freeform_texts:
        expanded_box = _expand_box_within(ff_text.text_box, freeform_pad)
        all_coords_to_erase.append(expanded_box)
        own_regions.append(expanded_box)
        clipped_box = _clip_coords_to_image(page_data.image_rgb, expanded_box)
        if clipped_box is not None:
            freeform_entries.append((ff_text, clipped_box))
            freeform_slots.append(len(all_coords_to_erase) - 1)
    freeform_boxes = [box for _, box in freeform_entries]

    if not all_coords_to_erase:
        return None

    # 글자 모양 마스크(넓히기 전) — 말풍선 밖 글자 지우기와 원문 글자 모양 실측에 함께 쓴다
    freeform_glyphs = _glyph_masks(text_mask_model, page_data.image_rgb, freeform_boxes)
    bubble_boxes = [_clip_coords_to_image(page_data.image_rgb, expanded_box) for expanded_box, _ in bubble_erase_entries]
    bubble_entries = [(bubble.text_element, box) for bubble, box in zip(page_data.speech_bubbles, bubble_boxes)
                      if box is not None]
    bubble_glyphs = _glyph_masks(text_mask_model, page_data.image_rgb, [box for _, box in bubble_entries])
    _measure_looks(page_data.image_rgb, freeform_entries, freeform_glyphs, freeform=True)
    _measure_looks(page_data.image_rgb, bubble_entries, bubble_glyphs)
    grayscale = _is_grayscale(page_data.image_rgb)
    if not grayscale:
        _measure_tints(text_mask_model, page_data.image_rgb,
                       [element for element, _ in bubble_entries + freeform_entries])

    # 말풍선 밖 글자와 흰 종이 위가 아닌 말풍선 글자는 글자 모양으로, 그 밖의 말풍선 글자는 박스로 지운다 (글자를 못 찾으면 박스)
    glyph_masks = _freeform_erase_masks(page_data.image_rgb, freeform_boxes, freeform_glyphs)
    glyph_of = dict(zip((index for index, box in enumerate(bubble_boxes) if box is not None), bubble_glyphs))
    # 흰 테두리를 두른 검은 글자가 검게 칠한 상자에 들었으면 테두리째 상자 색으로 메운다 — 흰 바탕 말풍선으로 다루지 않는다
    rim_fills = {}
    for index, (bubble, (expanded_box, bubble_box)) in enumerate(zip(page_data.speech_bubbles, bubble_erase_entries)):
        look = bubble.text_element.look or {}
        if look.get("polarity") == "dark" and look.get("outline"):
            rim_fill = _dark_box_rim_fill(page_data.image_rgb, expanded_box, bubble_box)
            if rim_fill is not None:
                rim_fills[index] = rim_fill
    papers = [None if index in rim_fills else _bubble_paper(page_data.image_rgb, expanded_box, bubble_box, glyph_of.get(index))
              for index, (expanded_box, bubble_box) in enumerate(bubble_erase_entries)]
    bubble_masks = _off_paper_erase_masks(page_data.image_rgb, bubble_erase_entries, bubble_boxes, bubble_glyphs, papers)
    box_coords = [expanded_box for (expanded_box, _), mask in zip(bubble_erase_entries, bubble_masks) if mask is None]
    box_coords += [box for box, glyph_mask in zip(freeform_boxes, glyph_masks) if glyph_mask is None]
    full_page_mask = create_mask_from_coords(page_data.image_rgb, box_coords)
    for (x1, y1, x2, y2), glyph_mask in list(zip(freeform_boxes, glyph_masks)) + [
            (box, mask) for box, mask in zip(bubble_boxes, bubble_masks) if mask is not None]:
        if glyph_mask is not None:
            region = full_page_mask[y1:y2, x1:x2]
            np.maximum(region, glyph_mask, out=region)
    # 상자 곁에 남은 글자 조각(첫 글자·후리가나·떨어진 기호)도 지운다 — 다른 글자 상자는 건드리지 않는다
    all_text_boxes = ([b.text_element.text_box for b in page_data.speech_bubbles]
                      + [t.text_box for t in page_data.freeform_texts]
                      + list(getattr(page_data, "untouched_boxes", [])))  # 원문으로 둘 글자 (pipeline이 붙임)
    for (ff_text, box), slot, glyph_mask in zip(freeform_entries, freeform_slots, glyph_masks):
        if glyph_mask is None:
            continue
        keep_out = [b for b in all_text_boxes if b is not ff_text.text_box]
        grown = _absorb_freeform_halo(page_data.image_rgb, full_page_mask, box, ff_text.font_size,
                                      text_mask_model, keep_out)
        if grown is not None:
            all_coords_to_erase[slot] = list(grown)
            own_regions[slot] = list(grown)
    # 박스 곁에 남은 후리가나·첨자 같은 미탐지 글자 조각을 마스크로 흡수 — 글자 모양 모델로 그림 선은 거른다
    bubble_crops = [_bubble_crop_box(page_data.image_rgb, bubble_box) for _, bubble_box in bubble_erase_entries]
    valid_crops = [box for box in bubble_crops if box is not None]
    crop_glyphs = iter(_glyph_masks(text_mask_model, page_data.image_rgb, valid_crops))
    absorbed_pieces = []
    for (expanded_box, bubble_box), crop_box in zip(bubble_erase_entries, bubble_crops):
        glyph = next(crop_glyphs) if crop_box is not None else None
        absorbed_pieces.append(_absorb_residual_ink(page_data.image_rgb, full_page_mask, expanded_box, bubble_box, glyph))
    # 흰 바탕 말풍선은 지울 곳을 흰 바탕 안으로 줄인다 — 글자 모양으로 지우는 말풍선은 삐져나온 곳을 따로 다루지 않는다
    fills = []
    for index, (paper, bubble_mask, absorbed) in enumerate(zip(papers, bubble_masks, absorbed_pieces)):
        fill = None
        expanded_box, bubble_box = bubble_erase_entries[index]
        if bubble_mask is None and index not in rim_fills and _box_overhang(expanded_box, bubble_box) >= _PAPER_WIDE_MIN:
            # 말풍선 일부만 탐지돼 글자 상자가 말풍선 상자 밖으로 나간 글 — 밖으로 나간 자리도 같은 흰 바탕이면 칠해서 지운다.
            # 넓혀 찾은 흰 바탕으로 칠할 수 없으면 말풍선 상자 안만 보는 원래 방식으로 돌아간다
            wide_paper = _bubble_paper(page_data.image_rgb, expanded_box, bubble_box, glyph_of.get(index), wide=True)
            fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, wide_paper, spill=True, absorbed=absorbed,
                                      keep_text_outside=True)
        if fill is None:
            fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, paper, spill=bubble_mask is None, absorbed=absorbed)
        if fill is not None:
            fills.append(fill)
    for index, rim_fill in rim_fills.items():
        if bubble_boxes[index] is not None:  # 메우고 나면 글자 상자 안에는 지우기 모델이 지울 것이 없다
            x1, y1, x2, y2 = bubble_boxes[index]
            full_page_mask[y1:y2, x1:x2] = 0
        fills.append(rim_fill)
    return all_coords_to_erase, own_regions, full_page_mask, fills, freeform_entries, freeform_glyphs, grayscale


def _context_patches(image_rgb, full_page_mask, coords_to_erase, own_regions):
    """지울 박스마다 (주변을 넓힌 그림 패치, 패치 마스크, 패치의 쪽 좌표, 소유 영역). 쪽 밖·빈 박스와 지울 화소가 없는 박스는 뺀다."""
    img_h, img_w = image_rgb.shape[:2]
    patches = []
    for coords, own_region in zip(coords_to_erase, own_regions):
        clipped_coords = _clip_coords_to_image(image_rgb, coords)
        if clipped_coords is None:
            logger.debug(f"Skipping invalid inpaint box: {coords}")
            continue

        x1, y1, x2, y2 = clipped_coords
        # 컨텍스트는 박스 크기에 비례해 적응적으로 넓힌다. 구멍이 패치의
        # 절반을 넘으면 LaMa(FFC)가 주변 세로선 텍스처를 구멍 안으로
        # 환각(줄무늬)하므로, 큰 박스일수록 주변을 더 넓게 보여줘야 한다.
        pad = max(int(config.INPAINT_CONTEXT_PADDING), int(0.6 * max(x2 - x1, y2 - y1)))
        pad = min(pad, 256)
        ctx_x1, ctx_y1 = max(0, x1 - pad), max(0, y1 - pad)
        ctx_x2, ctx_y2 = min(img_w, x2 + pad), min(img_h, y2 + pad)
        if ctx_x2 <= ctx_x1 or ctx_y2 <= ctx_y1:
            logger.debug(f"Skipping empty inpaint context: {coords} -> {(ctx_x1, ctx_y1, ctx_x2, ctx_y2)}")
            continue
        ox1, oy1, ox2, oy2 = (int(value) for value in own_region)
        if not full_page_mask[max(ctx_y1, oy1):min(ctx_y2, oy2), max(ctx_x1, ox1):min(ctx_x2, ox2)].any():
            continue  # 지우기 모델에 맡길 화소가 없다 (흰 바탕 칠하기로 끝난 말풍선)

        patches.append((image_rgb[ctx_y1:ctx_y2, ctx_x1:ctx_x2], full_page_mask[ctx_y1:ctx_y2, ctx_x1:ctx_x2],
                        (ctx_x1, ctx_y1, ctx_x2, ctx_y2), own_region))
    return patches


def _paste_patch(page_rgb, inpainted_patch, patch_mask, coords, own_region):
    """지운 패치를 쪽에 붙인다 — 마스크 ∩ 자기 소유 영역 픽셀만 교체해 글자 주변 원본 그림을 보존하고,
    다른 박스 영역을 (화질이 다른) 이 패치 결과로 덮어쓰지 않는다."""
    ctx_x1, ctx_y1, ctx_x2, ctx_y2 = coords
    h, w = ctx_y2 - ctx_y1, ctx_x2 - ctx_x1
    if inpainted_patch.shape[0] != h or inpainted_patch.shape[1] != w:
        inpainted_patch = cv2.resize(inpainted_patch, (w, h), interpolation=cv2.INTER_LANCZOS4)

    region = page_rgb[ctx_y1:ctx_y2, ctx_x1:ctx_x2]
    ox1, oy1, ox2, oy2 = own_region
    sy1 = max(0, int(oy1) - ctx_y1)
    sy2 = min(h, int(oy2) - ctx_y1)
    sx1 = max(0, int(ox1) - ctx_x1)
    sx2 = min(w, int(ox2) - ctx_x1)
    if sy2 <= sy1 or sx2 <= sx1:
        return
    roi = np.s_[sy1:sy2, sx1:sx2]
    active = patch_mask[roi] > 127
    dst, src = region[roi], inpainted_patch[roi]
    if (dst.dtype == src.dtype == np.uint8 and dst.strides[1:] == (3, 1)
            and dst.strides[0] >= dst.shape[1] * 3 and not np.may_share_memory(src, dst)):
        cv2.copyTo(src, active.view(np.uint8), dst)
    else:
        dst[active] = src[active]


def _prepare_patch_canvas(patch_np, mask_np, target_size):
    """패치를 비율 유지한 채 target_size 정사각 캔버스에 배치합니다.

    - target_size 이하 패치: 리샘플링 없이 그대로 배치 (원본 화질 유지)
    - 초과 패치: 비율 유지 축소 후 배치. 마스크는 조금이라도 걸친 화소를 모두 지울 곳으로 둔다 — 가장 가까운 화소만
      보고 줄이면 가는 마스크가 끊겨 그 밑의 글자가 모델에 보인다
    이미지 패딩은 가장자리 복제(인페인팅 컨텍스트로 자연스러움), 마스크 패딩은 0.
    """
    h, w = patch_np.shape[:2]
    scale = min(1.0, target_size / max(h, w))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img_small = cv2.resize(patch_np, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask_small = np.where(cv2.resize(mask_np, (new_w, new_h), interpolation=cv2.INTER_AREA) > 0, 255, 0).astype(np.uint8)
    else:
        new_w, new_h = w, h
        img_small, mask_small = patch_np, mask_np

    img_canvas = cv2.copyMakeBorder(
        img_small, 0, target_size - new_h, 0, target_size - new_w, cv2.BORDER_REPLICATE
    )
    mask_canvas = cv2.copyMakeBorder(
        mask_small, 0, target_size - new_h, 0, target_size - new_w,
        cv2.BORDER_CONSTANT, value=0,
    )
    return img_canvas, mask_canvas, (w, h, new_w, new_h, scale)


# 조각이 캔버스보다 크면 줄여서 넣는 대신 캔버스를 키운다 — 줄인 그림에서는 스크린톤과 가는 선이 뭉개져 모델이 구멍을
# 엉뚱한 무늬로 채운다. 한 장의 화소 수가 한 묶음(INPAINT_BATCH_SIZE장)의 화소 수를 넘지 않는 데까지만 키우고, 큰 캔버스는
# 한 번에 넣는 수를 그만큼 줄여 메모리를 늘리지 않는다
_CANVAS_STEP = 256


def _canvas_batches(patch_mask_list, target_size):
    """[(캔버스 한 변, 조각 번호들)] — 조각마다 줄이지 않고 담는 가장 작은 캔버스를 골라 같은 캔버스끼리 묶는다."""
    budget = max(1, int(config.INPAINT_BATCH_SIZE)) * target_size ** 2
    largest = target_size
    while (largest + _CANVAS_STEP) ** 2 <= budget:
        largest += _CANVAS_STEP
    by_canvas = {}
    for index, (patch_np, _) in enumerate(patch_mask_list):
        steps = max(0, -(-(max(patch_np.shape[:2]) - target_size) // _CANVAS_STEP))
        by_canvas.setdefault(min(largest, target_size + steps * _CANVAS_STEP), []).append(index)
    batches = []
    for canvas, indexes in sorted(by_canvas.items()):
        batch_size = max(1, budget // canvas ** 2)
        batches += [(canvas, indexes[at:at + batch_size]) for at in range(0, len(indexes), batch_size)]
    return batches


def erase_patches_in_batch(lama_model, patch_mask_list, target_size=512):
    """(이미지, 마스크) 조각 리스트를 받아 일괄적으로 텍스트를 제거합니다. target_size는 가장 작은 캔버스의 한 변."""
    if not patch_mask_list:
        return []

    logger.info(f"총 {len(patch_mask_list)}개의 텍스트 조각을 미니 배치로 나누어 Inpainting 시작...")

    all_output_patches = [None] * len(patch_mask_list)
    cuda_bytes = str(getattr(lama_model, "device", "")).startswith("cuda")
    if cuda_bytes:
        divisor = torch.tensor(255.0, dtype=torch.float32, device=lama_model.device)

    for canvas, indexes in tqdm(_canvas_batches(patch_mask_list, target_size), desc="Inpainting Batches"):
        img_canvases = []
        mask_canvases = []
        metas = []
        for index in indexes:
            patch_np, mask_np = patch_mask_list[index]
            img_canvas, mask_canvas, meta = _prepare_patch_canvas(patch_np, mask_np, canvas)
            img_canvases.append(img_canvas)
            mask_canvases.append(mask_canvas)
            metas.append(meta)

        raw = torch.from_numpy(np.stack(img_canvases)).permute(0, 3, 1, 2)
        masks = torch.from_numpy(np.stack(mask_canvases)).unsqueeze(1)
        if cuda_bytes and raw.dtype == masks.dtype == torch.uint8:
            # Tensor division matches CPU division for all 256 byte values.
            # A scalar divisor on CUDA can instead multiply by the reciprocal.
            img_batch = raw.to(lama_model.device).float().div_(divisor)
            mask_batch = (masks.to(lama_model.device) > 127).float()
        else:
            img_batch = raw.float().div_(255.0).to(lama_model.device)
            mask_batch = torch.from_numpy((masks.numpy() > 127).astype(np.float32)).to(lama_model.device)

        with torch.inference_mode():
            inpainted_batch = lama_model.model(img_batch, mask_batch)

        out_np = (
            inpainted_batch.clamp(0, 1)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

        for index, canvas_out, (w, h, new_w, new_h, scale) in zip(indexes, out_np, metas):
            crop = canvas_out[:new_h, :new_w]
            if scale < 1.0:
                crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LANCZOS4)
            all_output_patches[index] = crop

    logger.info("배치 Inpainting 완료.")
    return all_output_patches


def create_mask_from_coords(image, list_of_coords):
    """
    좌표 리스트([x1, y1, x2, y2], ...)를 기반으로 Inpainting 마스크를 생성합니다.
    """
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for coords in list_of_coords:
        clipped_coords = _clip_coords_to_image(image, coords)
        if clipped_coords is None:
            continue

        x1, y1, x2, y2 = clipped_coords
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask
