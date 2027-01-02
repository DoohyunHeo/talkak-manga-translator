import logging
import re
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import List

import cv2
import numpy as np
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)

from src import config
from src.data_models import PageData
from src.freeform_frame import find_frame
from src.font_attributes import (
    distinct_tints, is_colored_lettering, is_grayscale as _is_grayscale,
    letter_polarity, measure_text_look, measure_text_tint, measure_tint_rim, measure_white_stroke, read_flat_white, read_letter_paint, read_rim,
    rim_window_px, text_rows,
)

from src.apart_texts import reserve_original, restore_original
from src.erase_geometry import (
    ART_MIN_INK,
    art_beside_text,
    clip_coords_to_image as _from_clip_coords_to_image,
    bubble_crop_box as _from_bubble_crop_box,
    box_overhang as _from_box_overhang,
    expand_box_within as _from_expand_box_within,
    plate_under_text,
    stray_art,
)


def _residue_fill(original, erased, direct, model, bubbles, freeforms):
    """관련 없는 지우기 결과는 그대로 두고, 바로 칠한 자리의 남은 글 흔적만 고친다."""
    if not any(g is not None for job in (bubbles, freeforms) for g in job[1]):
        return
    before = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    after = cv2.cvtColor(erased, cv2.COLOR_RGB2GRAY)
    extra = np.zeros(before.shape, bool)

    def grow(part, radius=1):
        kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        return cv2.dilate(part.astype(np.uint8), kernel) != 0

    def pieces(plane, area_min, area_max, span):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(plane.astype(np.uint8))
        for i, (x, y, w, h, size) in enumerate(stats[1:], 1):
            if (area_min <= size <= area_max and max(w, h) <= span
                    and min(x, y, plane.shape[1] - x - w, plane.shape[0] - y - h) >= 2):
                yield labels == i, x, y, w, h

    for (_, box), glyph in zip(*bubbles):
        if glyph is None or box is None:
            continue
        left, top, right, bottom = box
        s = np.s_[top:bottom, left:right]
        src, dst = before[s], after[s]
        white = direct[s] & (dst >= 250)
        if white.any():
            for part, x, y, w, h in pieces(src < 230, 8, 64, 12):
                if (not glyph[part].all() or not .70 <= white[part].mean() < 1
                        or not (dst[part] <= 128).any()):
                    continue
                ring = grow(part) & ~part
                if (src[ring] >= 240).mean() >= .9 and np.median(dst[ring]) >= 250:
                    extra[s] |= part & ~direct[s] & (dst == src)

            for core, x, y, w, h in pieces(src <= 80, 18, 60, 22):
                if (not glyph[core].all() or direct[s][core].any() or not 7 <= w <= h
                        or not np.array_equal(src[core], dst[core])):
                    continue
                widths = [np.ptp(np.where(rows)[1]) + 1
                          for rows in np.array_split(core[y:y+h], 2)]
                if min(widths) * 2 > max(widths):
                    continue
                halo = grow(core)
                edge = grow(core, 2) & ~halo
                if white[edge].mean() < .75 or (src[edge] <= 128).sum() > 5:
                    continue
                part = halo & glyph & ~direct[s] & (src < 235) & (src == dst)
                if (part & ~core & (src <= 80)).any():
                    continue
                part &= core | ~grow((src <= 128) & ~part)
                fringe = grow(part) & ~part & glyph & ~direct[s] & (src == dst) & (src >= 160) & (src < 235)
                extra[s] |= part | (fringe & ~grow((src < 160) & ~part))

        if bottom + 8 > before.shape[0] or not model[bottom-1, left:right].any():
            continue
        s = np.s_[max(top, bottom-40):bottom+8, left:right]
        src, dst = before[s], after[s]
        end = src.shape[0] - 8
        for blob, x, y, w, h in pieces(dst < 225, 6, 52, 10):
            if not y < end < y+h or not model[s][blob].any():
                continue
            dot = blob & (src <= 128) & (dst == src) & ~model[s] & ~direct[s]
            if not 5 <= dot.sum() <= 24 or (dst[grow(blob) & ~blob] >= 235).mean() <= .8:
                continue
            yy, xx = np.nonzero(dot)
            if yy.min() < end or np.ptp(xx) > 5 or np.ptp(yy) > 5:
                continue
            for stem, u, v, sw, sh in pieces(src <= 128, 20, 130, 32):
                if not (10 <= sh and 1 <= yy.min() - (v + sh - 1) <= 4
                        and model[s][stem].all() and stem.sum() >= 3 * dot.sum()):
                    continue
                sy, sx = np.nonzero(stem)
                slope, origin = np.polyfit(sy, sx, 1)
                if (abs(slope) <= .7 and np.std(sx - slope*sy) <= 1.5
                        and abs(xx.mean() - slope*yy.mean() - origin) <= 1.5):
                    extra[s] |= blob
                    break

    for (_, box), glyph in zip(*freeforms):
        if glyph is None or box is None:
            continue
        left, top, right, bottom = box
        s = np.s_[top:bottom, left:right]
        src, dst = before[s], after[s]
        if not model[s].any():
            continue
        for part, x, y, w, h in pieces(dst < 225, 10, 64, 18):
            if (not model[s][part].all() or glyph[part].mean() < .35
                    or dst[part].min() < 75 or (src[part] >= 235).mean() < .20
                    or (src[part] <= 128).sum() < 4 or dst[part].min() > 210):
                continue
            if np.any(part & (src <= 128) & (dst <= 128) & (np.abs(src.astype(np.int16) - dst) <= 20)):
                continue
            halo = grow(part, 4)
            edge = grow(part, 10) & ~halo
            if (edge.any() and (dst[edge] >= 245).mean() >= .98
                    and dst[edge].min() >= 230 and dst[halo].min() == dst[part].min()):
                extra[s] |= halo & model[s] & (dst < 250) & ((src != dst) | (src >= 235))
                continue

            if max(src.shape) > 64 or dst[part].min() >= 190:
                continue
            for ink, _, _, _, _ in pieces(src < 230, 24, 160, 24):
                if (not glyph[ink].all() or not model[s][ink].all()
                        or (ink & part).sum() < .35 * part.sum()
                        or (src[grow(ink, 2) & ~ink] >= 235).mean() < .98):
                    continue
                outer = np.s_[max(0, top-12):bottom+12, max(0, left-12):right+12]
                g = before[outer]
                body = np.zeros(g.shape, bool)
                iy, ix = min(top, 12), min(left, 12)
                body[iy:iy+src.shape[0], ix:ix+src.shape[1]] = ink
                wall = ((g < 230) & ~body).astype(np.uint8)
                closed = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                _, regions = cv2.connectedComponents(1 - closed, connectivity=4)
                center = regions[body]
                if not center.min() or center.min() != center.max():
                    continue
                paper = regions == center.min()
                if (paper[[0, -1]].any() or paper[:, [0, -1]].any()
                        or not 3 * ink.sum() <= paper.sum() <= 12 * ink.sum()):
                    continue
                extra[outer] |= paper & model[outer] & (after[outer] < 250) & (body | (g >= 235))
    erased[extra] = 255


def _clip_coords_to_image(image, coords):
    """텍스트 박스를 이미지 경계로 자르고, 유효하지 않으면 None을 반환합니다."""
    return _from_clip_coords_to_image(image, coords)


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
_ABSORB_LONG_EM = 0.3              # 글자 크기의 이 배 이상 뻗은 조각은 넓이가 작아도 글자인지, 끊긴 말풍선 선인지 본다
_ABSORB_APART = 0.1                # 글자 한 자보다 큰 덩어리가 글 상자에 이 비율도 들지 않으면 글 곁의 그림이다
_ABSORB_LINE_GAP_PX = 4            # 끊긴 말풍선 선은 획을 이만큼 부풀려 틈을 메운다


def _broken_outline(image_rgb, threshold, text_box, crop_box):
    """끊긴 선의 틈을 메웠을 때 말풍선 바깥 흰 바탕과 맞닿는 자리를 crop_box 크기 마스크로 돌려준다."""
    def disk(radius):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))

    height, width = image_rgb.shape[:2]
    pad = 4 * _ABSORB_LINE_GAP_PX
    left, top = max(0, crop_box[0] - pad), max(0, crop_box[1] - pad)
    right, bottom = min(width, crop_box[2] + pad), min(height, crop_box[3] + pad)
    ink = (cv2.cvtColor(image_rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY) <= threshold).astype(np.uint8)
    text = np.s_[text_box[1] - top:text_box[3] - top, text_box[0] - left:text_box[2] - left]
    ink[text] = 0
    closed = cv2.dilate(ink, disk(_ABSORB_LINE_GAP_PX))
    _, white = cv2.connectedComponents((closed == 0).astype(np.uint8), connectivity=4)
    inside = np.bincount(white[text].ravel())
    inside[0] = 0
    edge = np.unique(np.concatenate([white[0], white[-1], white[:, 0], white[:, -1]]))
    outside = np.isin(white, edge[(edge > 0) & (edge != inside.argmax())]) if inside.any() else np.zeros(white.shape)
    touched = cv2.dilate(outside.astype(np.uint8), disk(_ABSORB_LINE_GAP_PX + 2)) > 0
    return touched[crop_box[1] - top:crop_box[3] - top, crop_box[0] - left:crop_box[2] - left]


# 말풍선 밖 글의 크기는 (원문 글자 폭 × _LOOSE_FILL ÷ 글자 몸통 비)까지, 판정 크기의 _LOOSE_GROW배 안에서 크게 본다. 손글씨는 몸통이
# 작고 글자 사이가 벌어져, 판정 크기로는 곁의 획과 흰 테두리를 덜 살핀다
_LOOSE_FILL = 0.95
_LOOSE_BODY = {"handwriting": 0.62, "brush": 0.62}
_LOOSE_BODY_PLAIN = 0.87
_LOOSE_GROW = 1.3


def _source_size(element):
    """지울 곳을 정할 때 쓰는 원문 글자 크기. font_size는 그릴 글꼴의 한글 높이에 맞춘 값이라, 그 값을 쓰면 글꼴에 따라 지울 곳이
    달라진다."""
    size, glyph = element.judged_size or element.font_size, element.source_glyph_px
    if element.judged_size and glyph and element.freeform_raw_size is not None:
        size = min(_LOOSE_GROW * size, max(size, _LOOSE_FILL * glyph / _LOOSE_BODY.get(element.font_style, _LOOSE_BODY_PLAIN)))
    return size


_BOX_TIGHT = 1.2  # 글 상자가 글자들의 넓이의 이 배 이하면 글자로 꽉 찬 상자 (보통은 줄 사이 때문에 1.6배쯤)


def _box_is_tight(element):
    """글 상자가 글자로 꽉 차 있는가 — 그러면 상자 안의 먹을 모두 글로 본다. 크게 기울거나 띄엄띄엄 놓인 글의 상자에는 그림도 든다."""
    x1, y1, x2, y2 = element.text_box[:4]
    size = _source_size(element)
    return bool(size) and (x2 - x1) * (y2 - y1) <= _BOX_TIGHT * size ** 2 * len((element.original_text or "").strip())


def _dark_letter_size(element):
    """검은 글자의 원문 크기, 흰 글자면 None."""
    return None if (element.look or {}).get("polarity") == "light" else _source_size(element)


def _line_specks(gray, threshold, ink, picked, erased):
    """주운 조각(picked) 가운데 지우지 않는 먹에서 옅게 끊겨 나온 부스러기(bool). 없으면 None.

    가는 말풍선 선은 흐린 곳에서 몇 화소짜리로 끊긴다. 먹과 종이의 가운데 밝기까지 먹으로 보면 그런 부스러기는 저보다 큰 남는
    먹과 다시 이어진다. 따로 떨어진 점이나 글자 조각은 이어지지 않는다."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((picked & (ink > 0)).astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < _PAPER_DOT_AREA
    small[0] = False
    if not small.any():
        return None
    level = (threshold + float(np.median(gray[ink == 0]))) / 2
    parts, faint = cv2.connectedComponents((gray <= level).astype(np.uint8), connectivity=8)
    left = np.bincount(faint[(ink > 0) & ~picked & ~erased], minlength=parts)
    left[0] = 0
    for label in np.flatnonzero(small):
        small[label] = left[faint[labels == label]].max() > stats[label, cv2.CC_STAT_AREA]
    return small[labels] if small.any() else None


def _absorb_residual_ink(image_rgb, full_page_mask, text_box, bubble_box, glyph=None, font_size=None, drawn=None):
    """말풍선 안에서 탐지 박스 곁에 붙은 미탐지 글자 조각을 마스크로 흡수합니다.

    후리가나 줄, 첨자, 박스를 살짝 벗어난 글자 끝처럼 탐지 박스 밖에 남은
    작은 잉크 덩어리가 인페인팅 후 검은 노이즈로 남는 것을 막는다.
    - 후보: 텍스트 마스크를 _ABSORB_REACH_PX 만큼 넓힌 영역과 겹치는 잉크 성분
    - 제외: 말풍선 크롭 가장자리에 닿는 성분(테두리 선), 큰 성분(그림), 말풍선만큼 뻗은 성분(안쪽 테두리),
      glyph(말풍선 크롭 크기 글자 모양 마스크)가 오면 글자로 본 픽셀이 적은 _ABSORB_CHECK_MIN_AREA 이상 성분(그림 선),
      font_size가 오면 길게 뻗은 성분 가운데 글자로 본 픽셀이 적거나 끊긴 말풍선 선인 것과
      글자 한 자보다 크면서 글 상자 밖에 있는 것(글 곁의 얼굴이나 작은 그림), 그 그림 안에 든 조각
    흡수한 조각이 있으면 (말풍선 크롭의 왼쪽 x, 위 y, 크롭 크기 bool)을 돌려준다.
    drawn 목록을 주면 흡수한 조각 가운데 그림으로 보이는 것이 새로 넓힌 자리를 같은 꼴로 담는다 — 점선·효과선으로 두른
    말풍선이나 그림 위의 글에서, 글 상자 밖에 있고 글자로 본 픽셀이 하나도 없는 조각이다.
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
    threshold, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    mask_crop = full_page_mask[by1:by2, bx1:bx2]
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_ABSORB_REACH_PX * 2 + 1, _ABSORB_REACH_PX * 2 + 1)
    )
    # 이 말풍선의 글자 박스 곁만 본다 — 페이지 마스크 전체로 보면 이웃 박스 곁의 톤·그림까지 흡수했다
    tx1, ty1 = max(0, int(text_box[0]) - bx1), max(0, int(text_box[1]) - by1)
    tx2, ty2 = min(bx2 - bx1, int(np.ceil(text_box[2])) - bx1), min(by2 - by1, int(np.ceil(text_box[3])) - by1)
    if tx2 <= tx1 or ty2 <= ty1:
        return
    # 중심이 맞는 OpenCV 타원으로 사각형을 팽창시키면 커널의 각 행은
    # 가까운 위·아래 경계에서 그 행이 닿는 거리만큼 정확히 넓힌다.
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

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # 이미 전부 가린 성분은 흰 바탕 연결 검사에서도 후보가 될 수 없다.
    outside = np.zeros(num_labels, bool)
    outside[labels[(ink != 0) & (mask_crop == 0)]] = True
    crop_h, crop_w = ink.shape
    # 성분 번호 순서를 유지하면서 크기와 가장자리 조건을 한 번에 검사한다.
    x, y, w, h, area = stats.T
    valid = (outside & (area <= max_component_area) & (x > 1) & (y > 1)
             & (x + w < crop_w - 1) & (y + h < crop_h - 1)
             & (w <= _ABSORB_MAX_SPAN_RATIO * crop_w) & (h <= _ABSORB_MAX_SPAN_RATIO * crop_h))
    if not valid[1:].any():
        return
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
    # 촘촘한 망점은 작은 글자 조각처럼 하나씩 주우면 팽창할 때 한 덩이가 된다.
    # 넓게 본 글자 마스크의 지지가 없는 점 무리만 큰 조각과 같은 검사를 받는다.
    dot_field = _dense_dots(ink.shape, stats, centroids) if glyph is not None else None
    in_box = np.zeros(ink.shape, dtype=bool)
    in_box[ty1:ty2, tx1:tx2] = True
    drawings = []
    if font_size:
        for label in np.flatnonzero(valid & (np.minimum(w, h) > font_size)):
            if label and in_box[labels == label].mean() < _ABSORB_APART:
                drawings.append((x[label], y[label], x[label] + w[label], y[label] + h[label]))
    absorbed = np.zeros_like(ink)
    drawing = np.zeros_like(ink)
    absorbed_any = False
    border = None
    outline = None
    for label in np.flatnonzero(valid[1:]) + 1:
        x, y, w, h, area = stats[label]
        # 5×5 팽창은 두 화소 여유보다 바깥으로 나가지 못한다.
        roi = np.s_[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        component = labels[roi] == label
        if not (seed[roi][component] > 0).any():
            continue
        if any(left <= x and top <= y and x + w <= right and y + h <= bottom for left, top, right, bottom in drawings):
            continue
        in_dots = area < _PAPER_DOT_AREA and dot_field is not None and dot_field[roi][component].any()
        long = bool(font_size) and max(w, h) >= _ABSORB_LONG_EM * font_size
        if glyph is not None and (area >= _ABSORB_CHECK_MIN_AREA or in_dots or long) \
                and glyph[roi][component].mean() < _ABSORB_MIN_TEXT_RATIO:
            continue  # 글자 곁의 그림 선(열린 말풍선 아래 얼굴의 눈·머리카락)
        if interior:
            ring = cv2.dilate(component.astype(np.uint8), ring_kernel) > 0
            ring_white = white_labels[roi][ring & ~component]
            ring_white = ring_white[ring_white > 0]
            if ring_white.size and (ring_white == interior).mean() < _ABSORB_MIN_INTERIOR_RATIO:
                continue  # 말풍선 속 흰 바탕에 떠 있지 않은 덩어리 — 테두리 밖 톤·그림
        unread = glyph is not None and not glyph[roi][component].any() and (
            x + w <= tx1 or y + h <= ty1 or x >= tx2 or y >= ty2)
        if unread:
            if border is None:
                border = np.zeros_like(ink, dtype=bool)
                paper = _bubble_paper(image_rgb, text_box, bubble_box)
                closed = paper is not None and _paper_closed(paper.interior)
                if closed:
                    px, py = paper.crop_box[:2]
                    edge = cv2.dilate(paper.interior, np.ones((3, 3), np.uint8)) > 0
                    outside = edge & ~paper.hull & ~paper.light
                    border = outside[by1-py:by2-py, bx1-px:bx2-px]
            if border[roi][component].all():
                continue
        if long or glyph is not None and glyph[roi][component].mean() < _ABSORB_MIN_TEXT_RATIO:
            if outline is None:
                outline = _broken_outline(image_rgb, threshold, (bx1 + tx1, by1 + ty1, bx1 + tx2, by1 + ty2),
                                          (bx1, by1, bx2, by2))
            if outline[roi][component].any():
                continue
        (drawing if unread and not closed else absorbed)[roi][component] = 255
        absorbed_any = True

    if not absorbed_any:
        return
    specks = _line_specks(gray, threshold, ink, (absorbed | drawing) > 0, mask_crop > 0)
    if specks is not None:
        absorbed[specks] = drawing[specks] = 0
        if not (absorbed.any() or drawing.any()):
            return

    # 흡수된 조각 주변 약간의 여유 (안티앨리어싱 가장자리) — 단, 흡수분만 팽창시키고
    # 말풍선 테두리 보호 링(바깥 2px)은 건드리지 않는다.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    letters = cv2.dilate(absorbed, kernel)
    absorbed = np.maximum(letters, cv2.dilate(drawing, kernel))
    if drawn is not None and drawing.any():
        drawn.append((bx1, by1, (absorbed > 0) & (letters == 0) & (mask_crop == 0)))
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
# 상자가 크면 검은 선으로 둘러싸인 그림 면(손·머리카락의 밝은 곳)도 위 기준을 통과한다. (글자 크기)²의 _GLYPH_ABSORB_LIGHT_AREA배
# 이상인 밝은 덩어리는 넓힌 마스크와 _GLYPH_ABSORB_LIGHT_OVERLAP 이상 겹쳐야 글자의 흰 테두리로 본다.
# 흰 글자는 놓친 획이나 기호도 밝은 덩어리라 이 기준을 쓰지 않는다
_GLYPH_ABSORB_LIGHT_AREA = 0.25
_GLYPH_ABSORB_LIGHT_OVERLAP = 0.1
# 함께 지우는 검은 획이 글자 크기의 _RIM_LENGTH배보다 길고(줄표·긴소리표), 둘레의 흰 띠가 글자 크기의 _RIM_REACH배 안에서
# 끝나면 흰 테두리를 두른 획이다 — 그 띠도 지운다. 띠는 흰 화소가 _RIM_LIGHT 이상인 거리까지, 그 바깥은 _RIM_OUTER 이하여야 한다.
# 바탕이 옅은 톤이면 흰 바탕의 기준을 테두리와 바탕의 가운데 밝기로 올린다
_RIM_LENGTH = 1.5
_RIM_REACH = 0.2
_RIM_LIGHT = 0.6
_RIM_OUTER = 0.3


def _bubble_crop_box(image_rgb, bubble_box):
    """_absorb_residual_ink가 보는 말풍선 크롭과 같은 (x1, y1, x2, y2), 너무 작으면 None."""
    return _from_bubble_crop_box(image_rgb, bubble_box)


def _stroke_rim(component, gray, mask, font_size):
    """검은 획을 두른 얇은 흰 테두리(bool). 흰 바탕에 놓였거나 테두리가 없는 획이면 None."""
    away = cv2.distanceTransform((~component).astype(np.uint8), cv2.DIST_L2, 5)
    limit = max(3, round(_RIM_REACH * font_size))
    near, beyond = ((away > 1) & (away <= limit) & ~mask, (away > limit) & (away <= 2 * limit) & ~mask)
    level = _PAPER_LIGHT
    if near.any() and beyond.any():
        white, ground = np.percentile(gray[near], 75), np.median(gray[beyond])
        if white - ground >= _PAPER_TONE_GAP:
            level = max(level, (white + ground) / 2)
    light = gray >= level
    bands = [light[(away > step) & (away <= step + 1) & ~mask] for step in range(1, 2 * limit)]
    shares = [band.mean() if band.size else 0.0 for band in bands]
    width = next((i for i, share in enumerate(shares) if share < _RIM_LIGHT), len(shares))
    if not 2 <= width <= limit or np.mean(shares[width + 1:2 * width + 2]) > _RIM_OUTER:
        return None
    return (away <= width + 2) & light


def _absorb_freeform_ink(crop, mask, font_size=None):
    """글자 마스크 곁의 작은 먹·흰 덩어리를 마스크에 더한다. font_size를 주면 글자와 거의 안 겹치는 큰 밝은 덩어리는 뺀다.

    박스 밝기를 OTSU로 둘로 나눠 어두운 덩어리와 밝은 덩어리를 모두 본다 (검은 글자·흰 글자·테두리 글자).
    박스 가장자리에 닿는 덩어리(박스를 가로지르는 그림 선, 바탕 종이·먹칠)는 건드리지 않는다.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    reach = 2 * _GLYPH_ABSORB_REACH_PX + 1
    seed = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    added = np.zeros_like(mask)
    light_area = _GLYPH_ABSORB_LIGHT_AREA * font_size ** 2 if font_size else np.inf
    for candidates, large_area in ((dark, np.inf), (255 - dark, light_area)):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
        x, y, bw, bh, area = stats.T
        near, held = (np.bincount(labels[region > 0], minlength=len(stats)) for region in (seed, mask))
        chosen = ((area >= _GLYPH_ABSORB_MIN_AREA) & (area <= _GLYPH_ABSORB_MAX_AREA_RATIO * h * w)
                  & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h) & (near > 0) & (held < area)
                  & ((area < large_area) | (held / np.maximum(area, 1) >= _GLYPH_ABSORB_LIGHT_OVERLAP)))
        chosen[0] = False
        added[chosen[labels]] = 255
        if candidates is dark and font_size:
            for label in np.flatnonzero(chosen & (np.maximum(bw, bh) >= _RIM_LENGTH * font_size)):
                rim = _stroke_rim(labels == label, gray, mask > 0, font_size)
                if rim is not None:
                    added[rim] = 255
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
# 글줄 옆(세로글의 좌우, 가로글의 위아래)에 따로 놓인 큰 덩어리는 글자가 아니라 곁의 그림이다. 글줄 폭과 _HALO_INLINE 이상 겹치면 글줄에
# 이어진 글자로 본다. 옆에 있어도 글자 모양 덩어리의 _HALO_REST_SHAPE 이상이나 먹 덩어리의 _HALO_REST_INK 이상을 이미 지우고 있으면
# 지우던 것의 나머지 끝이다 — 남기면 잘린 토막이 보인다
_HALO_INLINE = 0.6
_HALO_REST_SHAPE = 0.8
_HALO_REST_INK = 0.5
# 덩어리를 둘러싼 흰 바탕이 선에 막혀 지울 글의 자리와 이어지지 않으면(겹친 곳이 그 바탕의 _HALO_ROOM_TOUCH 미만) 옆 말풍선이나 옆 칸의
# 것이다. 글자에 두른 흰 테두리는 바탕이 아니므로, 덩어리에서 _HALO_ROOM_BAND(px)만큼 떨어진 띠의 _HALO_ROOM_SHARE 이상이 그 흰
# 바탕일 때만 그렇게 본다
_HALO_ROOM_TOUCH = 0.05
_HALO_ROOM_BAND = (6, 12)
_HALO_ROOM_SHARE = 0.6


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


def _in_other_room(light, component, current):
    """덩어리가 지금 지울 곳과 선으로 갈린 다른 흰 바탕(옆 말풍선·옆 칸) 안에 있는가."""
    _, labels = cv2.connectedComponents((light & ~component).astype(np.uint8), connectivity=4)
    ring = (cv2.dilate(component.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~component
    around = np.bincount(labels[ring])
    around[0] = 0
    if around.sum() < 0.5 * np.count_nonzero(ring):
        return False
    room = labels == int(around.argmax())
    if (around.max() < 0.9 * around.sum()
            or np.count_nonzero(room & current) >= _HALO_ROOM_TOUCH * np.count_nonzero(room)):
        return False
    away = cv2.distanceTransform((~component).astype(np.uint8), cv2.DIST_L2, 5)
    inner, outer = _HALO_ROOM_BAND
    return room[(away > inner) & (away <= outer)].mean() >= _HALO_ROOM_SHARE


def _beside_lines(box, piece):
    """조각(piece)이 글 상자(box)의 글줄 앞뒤가 아니라 옆에 놓였는가 — 두 상자의 좌표는 (x1, y1, x2, y2)."""
    axis = 0 if box[3] - box[1] > box[2] - box[0] else 1
    shared = min(piece[axis + 2], box[axis + 2]) - max(piece[axis], box[axis])
    return shared < _HALO_INLINE * (piece[axis + 2] - piece[axis])


def _rest_of_erased(gray, glyph, component, current):
    """글자 모양 조각(component)이 이미 지울 곳(current)에 거의 다 든 글자나 물건의 나머지인가."""
    for shape, least in ((glyph, _HALO_REST_SHAPE), (gray < _PAPER_LIGHT, _HALO_REST_INK)):
        labels = cv2.connectedComponents(shape.astype(np.uint8), connectivity=8)[1]
        whole = shape & np.isin(labels, np.unique(labels[component & shape]))
        if whole.any() and np.count_nonzero(whole & current) >= least * np.count_nonzero(whole):
            return True
    return False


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
    gray = cv2.cvtColor(image_rgb[hy1:hy2, hx1:hx2], cv2.COLOR_RGB2GRAY)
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
            piece = hx1 + left, hy1 + top, hx1 + left + width, hy1 + top + height
            if _beside_lines(box, piece) and not _rest_of_erased(gray, glyph, component, current):
                continue
            if _ink_outside_share(gray, component, current) > _HALO_LONE_MAX_OUTSIDE:
                continue
        if _in_other_room(gray >= _PAPER_LIGHT, component, current):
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
_RIM_AREA = 0.5               # 글자 모양에 테가 함께 잡힌 판을 살필 때 윤곽 넓이 하한의 몫
_RIM_STRAY = 0.02             # 그 판과 테 밖에 있어도 되는 글자 모양의 몫
_RIM_DARK = 110               # 테 바로 밖의 절반이 이보다 어두우면 선이 아니라 칠한 바탕이다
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
_FLOATING_PAPER = 0.7         # 글자 상자의 흰 화소 가운데 한 바탕에 든 비율의 하한 — 떠 있는 획만 골라 지울 만큼 바탕이 이어져야 한다
_FLOATING_RING = 0.9          # 떠 있는 획은 둘레의 흰 화소가 이 비율 넘게 그 바탕이다
_FLOATING_STROKE = 0.2        # 다른 먹에 붙은 굵은 조각은 글자 크기의 이 배 이상 뻗어야 획으로 본다
_FLOATING_SEEN = 0.2          # 고른 획 가운데 글자로 본 먹의 하한 — 못 미치면 고른 것이 글자인지 알 수 없다
_FLOATING_MISSED = 0.15       # 글자로 본 먹 가운데 획으로 고르지 않은 양의 상한 (고른 획에 견준 비율)
_MISSED_STROKE = 1.2          # 놓친 글자 획으로 볼 굵기 — 글자 모양 속 먹의 깊이(획 굵기의 절반)의 이 배
_RUNNING_OUT_SHARE = 0.5      # 글자 상자에 걸친 먹 덩어리 가운데 지우지 않는 곳에 있는 비율이 이 이상이면 그림으로 남긴다
_OUTLINE_LETTER_GAP = 0.6     # 선에 닿은 글자가 흰 바탕 윤곽을 파고든 자리를 글자 크기의 이 배까지 메워 본다
_OUTLINE_LINE_GAP = 1.5       # 두른 선의 안쪽 끝은 윤곽을 글자 크기의 이 배까지 메워 잡는다
_OUTLINE_LETTER_DEPTH = 0.35  # 메운 윤곽 안쪽으로 글자 크기의 이 배 이상 들어온 조각만 글자로 보고 지운다
_OUTLINE_LETTER_DEPTH_PX = 20  # 큰 글자는 이만큼(px)만 들어와도 글자로 본다 — 테두리 무늬의 깊이는 글자 크기를 따라 커지지 않는다
_OUTLINE_LETTER_SIZE = 0.5    # 테두리 선과 이어진 먹은 가로와 세로가 모두 글자 크기의 이 배 이상이어야 글자로 본다
_OUTLINE_NOTCH_PX = 4         # 글자 획이 선에 닿아 흰 바탕 윤곽이 파인 곳을 이 폭까지 메워 본다
_OUTLINE_MIN_SHARE = 0.25     # 윤곽 바로 밖 화소의 이 비율 이상을 차지하는 먹 덩어리 = 흰 바탕을 두른 선
_OUTLINE_MIN_EDGE = 20        # 글자 모양에 섞이지 않은 선이 이만큼은 있어야 선의 굵기를 잰다
_OUTLINE_MAX_PX = 8           # 선의 굵기로 볼 폭의 상한
_OUTLINE_MIN_INK = 0.7        # 글자로 본 조각의 먹 가운데 선 굵기 안에 든 비율이 이 이상이면 선
_OUTLINE_STUB_SHARE = 0.3     # 윤곽 밖에 남은 글자 토막에서 선의 굵기 너머에 있는 먹의 비율 하한
_OUTLINE_MAX_TURN = 1.8       # 조각이 윤곽에 닿은 길이가 조각 대각선의 이 배를 넘으면 감긴 획 (반원을 이은 테두리가 1.6)
_OUTLINE_ONE_SIDE = 0.6       # 그래도 먹 둘레 가운데 윤곽 안쪽의 비율이 이 이하이면 한쪽만 흰 바탕에 닿은 선 — 톱니처럼 꺾인 테두리
_OUTLINE_CLEAN_SHARE = 0.4    # 꺾인 테두리는 윤곽의 이 비율 이상이 글자 모양에 섞이지 않은 선일 때만 가린다
_PAPER_LINE_PX = 5            # 글자 상자 안에 이 폭의 네모가 다 어두운 곳이 있는 먹 덩어리는 선이 아니라 굵은 먹
_PAPER_TONE_GAP = 25          # 종이색과 이만큼 넘게 다른 밝은 화소 = 종이가 아닌 밝은 바탕(옅은 톤·회색 글씨·말풍선 밖 바탕)
_PAPER_DOT_AREA = 12          # 글자 곁이 아닌 먹 덩어리 가운데 이보다 작은 것 = 톤의 점
_DRAWN_MAX_SEEN = 0.1         # 말풍선 전체를 본 글자 모양에 든 비율이 이보다 작은 먹 덩어리는 글자가 아니라 말풍선 속 그림
_PAPER_DOT_COUNT = 5          # 13×13 안에 그런 점이 이만큼 모여 있으면 점 톤
_PAPER_TONE_MIN = 40          # 종이가 아닌 곳의 넓이가 이보다 작으면 종이의 얼룩으로 보고 함께 칠한다
_PAPER_TONE_REACH = 4         # 종이가 아닌 곳의 둘레 이 거리까지도 칠하지 않는다 (톤과 글자 사이의 좁은 종이)
_PAPER_WIDE_MIN = 12        # 글자 상자가 말풍선 상자 밖으로 이만큼 넘게 나가면 글자 상자까지 넓혀 흰 바탕을 다시 찾는다
_PAPER_TEXT_OUT = 0.1         # 넓혀 찾은 흰 바탕에서, 글자 가운데 윤곽 밖에 있는 비율이 이보다 크면 윤곽 밖 글자도 지운다


# 말풍선에서 글자 상자 밑의 흰 바탕 — 크롭 상자(쪽 좌표)와 그 크롭 크기의 배열들: 글자 상자 자리(bool), 흰 화소(bool),
# 흰 바탕(글자 상자의 흰 화소가 가장 많이 속한 흰 덩어리, uint8), 윤곽 안(흰 바탕과 그 속 글자, bool), 글자 모양(bool, 모르면 None),
# 톤 위의 글자를 떼어 낸 바탕인가(_without_rims), 틈을 막을 때 윤곽에 잘린 글자의 윤곽 밖 부분과 그 둘레(_gap_sealed, bool —
# 틈을 막지 않았으면 None)
_BubblePaper = namedtuple("_BubblePaper", "crop_box own light interior hull text parted pushed", defaults=(False, None))


def _box_overhang(text_box, bubble_box):
    """글자 상자가 말풍선 상자의 네 변을 넘어 나간 길이 가운데 가장 큰 값 (px)."""
    return _from_box_overhang(text_box, bubble_box)


def _paper_contour(light, own):
    """글자 상자에서 가장 넓게 이어진 흰 바탕과 그 외곽선 안쪽을 구한다."""
    _, white_labels = cv2.connectedComponents(light.astype(np.uint8), connectivity=4)
    inside = white_labels[own]
    inside = inside[inside > 0]
    if not inside.size:
        return None, None
    interior = (white_labels == int(np.bincount(inside).argmax())).astype(np.uint8)
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(interior)
    cv2.drawContours(hull, contours, -1, 1, thickness=cv2.FILLED)  # 흰 바탕과 그 속 글자
    return interior, hull > 0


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
    own = np.zeros(light.shape, dtype=bool)
    own[ty1:ty2, tx1:tx2] = True
    interior, hull = _paper_contour(light, own)
    if hull is None:
        return None
    area = np.count_nonzero(hull)
    if area == 0 or light[hull].mean() < _PAPER_MIN_LIGHT:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats((hull & ~light).astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    dots = int(areas[areas < 6].sum(dtype=np.int64))
    if dots > _PAPER_MAX_DOTS * area:
        return None  # 스크린톤 바탕
    return _BubblePaper(crop_box, own, light, interior, hull, _glyph_in_crop(image_rgb, text_box, glyph, crop_box, own))


# 흰 테두리를 두른 글자가 흰 바탕과 톤에 걸쳐 놓이면 테두리끼리 이어져 톤 위의 글자까지 흰 바탕으로 잡힌다. 글자마다 테두리가
# 놓일 만큼(글자 크기의 _RIM_REACH배)을 건너뛴 바깥 띠에서 흰 화소가 _RIM_PAPER 미만이면 톤 위의 글자다. 띠의 _RIM_LINE 이상이 먹이면
# 말풍선 선이나 검은 그림에 붙은 글자라 그대로 둔다. 점·짧은 획은 넓이가 글자 크기 제곱의 _RIM_MIN_INK배 이상일 때만 따로 본다
_RIM_PAPER = 0.2
_RIM_LINE = 0.5
_RIM_MIN_INK = 0.05
_RIM_BLACK = 60


def _without_rims(image_rgb, paper, font_size):
    """흰 바탕에서 글자의 흰 테두리로만 이어진 자리를 뺀다. 뺀 자리는 글자 모양에 넣어 글자와 함께 지우게 한다."""
    if paper is None or paper.text is None or not font_size:
        return paper
    x1, y1, x2, y2 = paper.crop_box
    black = cv2.cvtColor(image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY) < _RIM_BLACK
    ink = paper.hull & paper.own & ~paper.light
    reach = max(3, round(_RIM_REACH * font_size))
    kernel, wide = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1,) * 2) for size in (reach, 2 * reach))
    rims = cv2.dilate(ink.astype(np.uint8), kernel) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    height, width = ink.shape
    toned, ground = np.zeros_like(ink), ~rims & ~paper.light
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < _RIM_MIN_INK * font_size ** 2:
            continue
        pad = 2 * reach + 1
        roi = np.s_[max(0, y - pad):min(height, y + h + pad), max(0, x - pad):min(width, x + w + pad)]
        if np.count_nonzero(ground[roi]) < (1 - _RIM_PAPER) * font_size:  # 곁에 톤이라고 할 만한 화소가 없다
            continue
        letter = (labels[roi] == label).astype(np.uint8)
        near = cv2.dilate(letter, wide) > 0
        beyond = near & ~rims[roi]
        if (np.count_nonzero(beyond) < font_size or paper.light[roi][beyond].mean() >= _RIM_PAPER
                or black[roi][beyond].mean() >= _RIM_LINE):
            continue
        # 글자 곁의 바탕이 검은 선에서 끝나면 글자의 테두리가 아니라 좁은 말풍선의 바탕이다
        hull = paper.hull[roi]
        edge = near & ~hull & (cv2.dilate(hull.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if not edge.any() or black[roi][edge].mean() < _RIM_LINE:
            toned[roi] |= letter > 0
    if not toned.any():
        return paper
    cut = (cv2.dilate(toned.astype(np.uint8), kernel) > 0) & paper.hull
    hull = paper.hull & ~cut
    return paper._replace(interior=(paper.interior > 0).astype(np.uint8) * hull, hull=hull, text=paper.text | (cut & paper.own),
                          parted=True)


def _holds_text(paper):
    """글자의 _PAPER_MIN_TEXT_INSIDE 이상이 흰 바탕 윤곽 안에 있는가 (글자 모양을 모르면 그렇다고 본다)."""
    return (paper.text is None or np.count_nonzero(paper.text & paper.hull)
            >= _PAPER_MIN_TEXT_INSIDE * np.count_nonzero(paper.text))


def _paper_closed(interior):
    return not (interior[0].any() or interior[-1].any() or interior[:, 0].any() or interior[:, -1].any())


_SEAL_PX = (1, 2, 3)  # 테두리 선의 틈을 막아 볼 폭 — 좁은 것부터
_SEAL_JOIN_PX = 5     # 글자 획으로 갈린 흰 바탕 조각을 이 폭까지 이어 한 윤곽으로 본다


def _cut_letters(paper, hull, box):
    """흰 바탕 윤곽(hull)에 걸쳐 잘린 글자의 먹(bool).

    윤곽에서 통째로 벗어난 먹, 글 상자(box) 밖으로 이어지거나 상자의 반 넘게 걸친 먹은 글자 모양에 들었어도 말풍선을 두르는
    선일 수 있어 뺀다."""
    dark = ~paper.light
    if paper.text is None:
        return np.zeros_like(dark)
    x1, y1, x2, y2 = box
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    left, top, width, height = stats[:, :4].T
    cut = ((left > x1) & (top > y1) & (left + width < x2) & (top + height < y2)
           & (2 * width * height < (x2 - x1) * (y2 - y1)))
    for region in (paper.text, hull):
        cut &= np.bincount(pieces[region], minlength=count) > 0
    cut[0] = False
    return cut[pieces]


def _gap_sealed(paper):
    """닫히지 않은 흰 바탕에서 테두리 선의 가는 틈으로 새어 나간 바깥쪽을 떼어 낸 흰 바탕. 그래도 닫히지 않으면 None.

    바깥쪽을 떼면 글자 획 사이로 갈리는 조각은 글자 상자에 걸친 것을 모두 모아 한 윤곽으로 메운다.
    """
    ys, xs = np.nonzero(paper.own)
    if not len(ys):
        return None
    ty1, ty2, tx1, tx2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    leaky = paper.interior > 0
    in_box = np.count_nonzero(leaky[ty1:ty2, tx1:tx2])
    for px in _SEAL_PX:
        kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
        free = cv2.erode(paper.light.astype(np.uint8), kernel)  # 틈이 막힌 흰 곳
        _, labels = cv2.connectedComponents(free, connectivity=4)
        edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        outside = cv2.dilate(np.isin(labels, edge[edge > 0]).astype(np.uint8), kernel) > 0
        _, pieces = cv2.connectedComponents((leaky & ~outside).astype(np.uint8), connectivity=4)
        # 가는 띠로 가장자리에 닿아 있는 조각도 바깥쪽이다
        at_edge = np.unique(np.concatenate([pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]]))
        inside = pieces[ty1:ty2, tx1:tx2]
        inside = inside[(inside > 0) & ~np.isin(inside, at_edge)]
        if inside.size < 0.5 * in_box:
            continue
        interior = np.isin(pieces, np.unique(inside)).astype(np.uint8)
        size = 2 * _SEAL_JOIN_PX + 1
        joined = cv2.morphologyEx(np.pad(interior, size), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))[size:-size, size:-size]
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(interior)
        cv2.drawContours(hull, contours, -1, 1, thickness=cv2.FILLED)
        hull = (hull > 0) & ~outside
        if not _paper_closed(hull):
            continue
        # 틈이 넓으면 나란한 글자가 선처럼 바탕을 막아 글자가 윤곽에 잘린다. 그런 글자와 그 둘레를 따로 적어 둔다
        letters = _cut_letters(paper, hull, (tx1, ty1, tx2, ty2))
        around = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return paper._replace(interior=interior, hull=hull, pushed=around & (paper.light | letters) & ~hull)
    return None


# 굵은 획이 테두리까지 닿아 여러 조각으로 갈린 흰 바탕 — 획을 메워 한 말풍선으로 잇는다. 배수는 모두 글자 크기 기준
_SPLIT_STROKE = 0.35         # 조각 사이의 먹을 이 배의 두 배 폭까지 획으로 보고 메운다
_SPLIT_SOLID = 0.16          # 반지름이 이 배를 넘게 두꺼운 먹은 획이 아니라 검은 배경이라 메우지 않는다
_SPLIT_TOUCH = 0.3           # 가운데 조각의 볼록한 범위 밖에 있는 조각은 둘레의 이 비율 이상이 글자에 닿아야 잇는다
_SPLIT_LINE = 1.5            # 두른 선 굵기의 이 배 안으로 붙은 조각은 선 너머에 있는 조각이다
_SPLIT_MIN_TEXT = 0.7        # 이은 바탕 안에 들어야 하는 글자의 비율 하한 (글자 모양에는 두른 선도 조금 섞인다)
_SPLIT_SEALED = 0.9          # 선의 틈을 막은 뒤에도 가장 넓은 조각이 글자 상자 안에서 이 비율 넘게 남아야 한다
_SPLIT_MIN_LIGHT = 0.5       # 이은 바탕에서 흰 화소의 비율 하한 — 굵은 글자라 보통 말풍선보다 낮다


def _white_pieces(light, own):
    """흰 조각들의 (번호 그림, 넓이, 글자 상자(own) 안 넓이, 크롭 가장자리에 닿았는가)."""
    count, labels = cv2.connectedComponents(light.astype(np.uint8), connectivity=4)
    total = np.bincount(labels.ravel(), minlength=count)
    inside = np.bincount(labels[own], minlength=count)
    total[0] = inside[0] = 0
    edge = np.zeros(count, dtype=bool)
    edge[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = True
    return labels, total, inside, edge


def _leak_sealed(light, own):
    """글자 상자에서 가장 넓은 흰 조각이 크롭 가장자리에 닿지 않는 _white_pieces. 선의 가는 틈으로 새면 틈을 막아 본다."""
    pieces = _white_pieces(light, own)
    widest = pieces[2].max()
    if not widest:
        return None
    if not pieces[3][pieces[2].argmax()]:
        return pieces
    for px in _SEAL_PX:
        kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
        _, labels = cv2.connectedComponents(cv2.erode(light.astype(np.uint8), kernel), connectivity=4)
        edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        pieces = _white_pieces(light & ~(cv2.dilate(np.isin(labels, edge[edge > 0]).astype(np.uint8), kernel) > 0), own)
        if np.where(pieces[3], 0, pieces[2]).max() >= _SPLIT_SEALED * widest:
            return pieces
    return None


def _filled_outline(area):
    contours, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(area.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled > 0


def _inner_rim(area):
    return area & (cv2.erode(area.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) == 0)


def _near_quartile(away, rim, reach):
    """rim 화소에서 reach 안쪽 거리(away)의 아래쪽 4분의 1 값. 잴 화소가 모자라면 None."""
    near = away[rim]
    near = near[near <= reach]
    return float(np.percentile(near, 25)) if near.size >= _OUTLINE_MIN_EDGE else None


def _split_paper(image_rgb, text_box, bubble_box, glyph, font_size):
    """굵은 획으로 갈린 흰 조각을 획째 이은 흰 바탕(_BubblePaper). 닫힌 말풍선으로 이어지지 않으면 None.

    글자 상자에서 가장 넓은 흰 조각에, 획을 사이에 두고 떨어진 조각만 잇는다. 두른 선의 굵기만큼만 떨어진 조각은 선 너머의
    바탕이다. 두른 선과 두껍게 칠한 검은 배경은 메우지 않는다. 바탕 안의 먹은 모두 글자로 본다."""
    pad = _PAPER_CROP_PAD
    crop_box = _bubble_crop_box(image_rgb, (min(bubble_box[0], text_box[0]) - pad, min(bubble_box[1], text_box[1]) - pad,
                                            max(bubble_box[2], text_box[2]) + pad, max(bubble_box[3], text_box[3]) + pad))
    if crop_box is None or not font_size:
        return None
    bx1, by1, bx2, by2 = crop_box
    light = cv2.cvtColor(image_rgb[by1:by2, bx1:bx2], cv2.COLOR_RGB2GRAY) >= _PAPER_LIGHT
    own = np.zeros(light.shape, dtype=bool)
    # 사각 마스크는 오른쪽과 아래 끝점도 포함한다
    own[text_box[1] - by1:text_box[3] - by1 + 1, text_box[0] - bx1:text_box[2] - bx1 + 1] = True
    seen = _glyph_in_crop(image_rgb, text_box, glyph, crop_box, own)
    letters = None if seen is None else seen & ~light
    if letters is None or not letters.any():
        return None
    pieces = _leak_sealed(light, own)
    if pieces is None:
        return None
    labels, total, inside, edge = pieces
    main = int(np.where(edge, 0, inside).argmax())

    def spread(area):  # 그 밖의 흰 바탕까지의 거리와 두른 선의 굵기
        beyond = cv2.morphologyEx((light & ~area).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) == 0
        away = cv2.distanceTransform(beyond.astype(np.uint8), cv2.DIST_L2, 5)
        line = _near_quartile(away, _inner_rim(area), _OUTLINE_MAX_PX)
        return away, line or _PAPER_LINE_PX

    core = labels == main
    _, line = spread(core)
    hull = np.zeros(light.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(core.astype(np.uint8))), 1)
    within = np.bincount(labels[hull > 0], minlength=len(total))
    rims = _inner_rim(labels > 0)
    rim = np.bincount(labels[rims], minlength=len(total))
    touch = np.bincount(labels[rims & (cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)],
                        minlength=len(total))
    to_core = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    joined = core.copy()
    for piece in np.nonzero(~edge & (inside > 0) & (inside >= 0.5 * total))[0]:
        if piece == main:
            continue
        area = labels == piece
        if within[piece] < 0.5 * total[piece]:
            if touch[piece] < _SPLIT_TOUCH * rim[piece]:
                continue
            gap = _near_quartile(to_core, rims & area, 2 * _SPLIT_STROKE * font_size)
            if gap is None or gap <= _SPLIT_LINE * line:
                continue
        joined |= area
    if not (joined & ~_filled_outline(core)).any():  # 글자 속 구멍만 더해졌으면 갈린 말풍선이 아니다
        return None
    away, line = spread(joined)
    reach, thick = (max(3, round(share * font_size)) for share in (_SPLIT_STROKE, _SPLIT_SOLID))
    rounded = [cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1)) for size in (reach, thick)]
    room = np.s_[reach + 1:-reach - 1, reach + 1:-reach - 1]
    bridged = cv2.morphologyEx(np.pad(joined.astype(np.uint8), reach + 1), cv2.MORPH_CLOSE, rounded[0])[room] > 0
    solid = cv2.morphologyEx(np.pad((~light).astype(np.uint8), reach + 1, constant_values=1), cv2.MORPH_OPEN,
                             rounded[1])[room] > 0
    interior = (joined | (bridged & letters & ~solid & (away > line))).astype(np.uint8)
    _, parts = cv2.connectedComponents(interior, connectivity=4)
    hull = _filled_outline(parts == np.bincount(parts[core]).argmax())
    if (not _paper_closed(hull) or light[hull].mean() < _SPLIT_MIN_LIGHT
            or np.count_nonzero(letters & hull) < _SPLIT_MIN_TEXT * np.count_nonzero(letters)):
        return None
    return _BubblePaper(crop_box, own, light, (hull & light).astype(np.uint8), hull, hull & ~light)


def _letters_outside(paper, text):
    """글자 모양(text)의 먹 가운데 흰 바탕의 윤곽 밖에 있는 것(bool). 글자로 잘못 본 테두리는 뺀다."""
    outside = text & ~paper.light & ~paper.hull
    misread = _misread_outline(paper._replace(text=text))
    return outside if misread is None else outside & ~misread


def _rejoined_paper(image_rgb, paper, text_box, bubble_box, glyph, font_size):
    """통째로 칠할 닫힌 바탕을 말풍선 선에 닿은 획이 갈라 그 획이 지워지지 않고 남으면, 조각을 이은 바탕(_split_paper).

    윤곽 밖에 있어도 함께 지우는 글자(_letters_on_outline, _thick_strokes_on_outline)와 바탕에 닿지 않은 글자는 세지 않는다.
    이어도 글자가 남으면 받은 바탕을 그대로 돌려준다."""
    if (paper is None or paper.text is None or paper.parted or not _paper_closed(paper.interior) or not _holds_text(paper)
            or np.count_nonzero(paper.hull & paper.own) < _PAPER_COVERED * np.count_nonzero(paper.hull)):
        return paper
    spare = _PAPER_TEXT_OUT * np.count_nonzero(paper.text & ~paper.light)
    left = _letters_outside(paper, paper.text)
    if np.count_nonzero(left) <= spare:
        return paper
    for erased in (_letters_on_outline(paper, font_size), _thick_strokes_on_outline(paper, font_size)):
        if erased is not None:
            left &= ~erased
    _, pieces = cv2.connectedComponents(left.astype(np.uint8), connectivity=8)
    touching = np.unique(pieces[left & (cv2.dilate(paper.hull.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)])
    if np.count_nonzero(np.isin(pieces, touching) & left) <= spare:
        return paper
    text_box = _clip_coords_to_image(image_rgb, text_box)
    whole = _split_paper(image_rgb, text_box, bubble_box, glyph, font_size)
    if whole is None:
        return paper
    text = _glyph_in_crop(image_rgb, text_box, glyph, whole.crop_box, whole.own)
    return paper if np.count_nonzero(_letters_outside(whole, text)) > spare else whole


def _tone_parted(image_rgb, paper):
    """옅은 톤까지 이어진 흰 바탕을 종이색 가까운 밝기로 다시 갈라 종이만 남긴다. 닫힌 종이에 글자가 다 들지 않으면 None."""
    if paper.text is None or not paper.text.any():
        return None
    x1, y1, x2, y2 = paper.crop_box
    gray = cv2.cvtColor(image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    level = int(np.median(gray[paper.interior > 0])) - _PAPER_TONE_GAP
    if level <= _PAPER_LIGHT:
        return None
    light = gray >= level
    interior, hull = _paper_contour(light, paper.own)
    if hull is None or not _paper_closed(interior):
        return None
    # 테두리에 붙은 글자가 파먹은 윤곽을 메운다
    size = 2 * _SEAL_JOIN_PX + 1
    hull = cv2.morphologyEx(np.pad(hull.astype(np.uint8), size), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))[size:-size, size:-size] > 0
    # 윤곽 바로 밖은 글자 모양에 섞인 테두리 선이다
    rim = cv2.dilate(hull.astype(np.uint8), np.ones((2 * _PAPER_LINE_PX + 1,) * 2, np.uint8)) > 0
    if (not _paper_closed(hull)
            or np.count_nonzero(paper.text & ~rim) > _PAPER_TEXT_OUT * np.count_nonzero(paper.text)):
        return None
    return paper._replace(light=light, interior=interior, hull=hull)


def _box_covers_paper(paper, box):
    """쪽 크기의 시험 마스크나 색 계측 없이 넘침 없는 직접 칠을 확인한다."""
    if paper is None or not _holds_text(paper) or not _paper_closed(paper.interior):
        return False
    bx1, by1, bx2, by2 = paper.crop_box
    x1, y1, x2, y2 = box
    # create_mask_from_coords가 쓰는 cv2.rectangle은 오른쪽 아래 화소까지 포함한다.
    left, top = max(x1, bx1), max(y1, by1)
    right, bottom = min(x2 + 1, bx2), min(y2 + 1, by2)
    if right <= left or bottom <= top:
        return False
    overlap = paper.hull[top - by1:bottom - by1, left - bx1:right - bx1]
    return np.count_nonzero(overlap) >= _PAPER_COVERED * np.count_nonzero(paper.hull)


def _paper_median(crop, interior):
    """큰 uint8 영역에서 RGB를 한 배열로 모으지 않고 채널별 중앙값을 정확히 구한다."""
    # calcHist의 float32 칸은 2**24까지의 정수 개수를 정확히 담는다.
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


def _neighbour_text(paper, text_boxes):
    """흰 바탕 크롭 크기(bool) — 이 말풍선의 것이 아닌 글자 상자가 덮는 곳 (상자 가운데가 흰 바탕 윤곽 밖인 글)."""
    bx1, by1, _, _ = paper.crop_box
    hull = paper.hull
    others = np.zeros(hull.shape, dtype=bool)
    for box in text_boxes:
        x1, y1, x2, y2 = (int(v) for v in box[:4])
        cx, cy = (x1 + x2) // 2 - bx1, (y1 + y2) // 2 - by1
        if 0 <= cx < hull.shape[1] and 0 <= cy < hull.shape[0] and hull[cy, cx]:
            continue
        others[max(0, y1 - by1):max(0, y2 - by1), max(0, x1 - bx1):max(0, x2 - bx1)] = True
    return others


def _ruled_paper_fill(image_rgb, full_page_mask, paper, box, other_boxes, element):
    """열린 흰 판에서 나란한 두 판선과 글 사이가 흰 종이면 판선 안쪽만 종이색으로 메운다."""
    if paper is None or paper.text is None or _paper_closed(paper.interior):
        return None
    x, y, u, v = paper.crop_box
    crop = image_rgb[y:v, x:u]
    dark, own, text = ~paper.light, paper.own, paper.text
    sideways = dark.shape[1] > dark.shape[0]
    if sideways:
        dark, own, text = dark.T, own.T, text.T
    rules = np.flatnonzero(dark.mean(axis=0) >= _PAPER_COVERED)
    if len(rules) < 2 or not own[:, rules].any():
        return None
    mid = dark.shape[1] // 2
    if rules[0] >= mid or rules[-1] <= mid:
        return None
    left, right = rules[rules < mid][-1], rules[rules > mid][0]
    # 두 선이 함께 이어지는 가장 긴 구간을 잡고 흐린 가장자리 한 화소는 남긴다.
    paired = dark[:, left] & dark[:, right]
    runs = np.flatnonzero(np.diff(np.pad(paired, 1))).reshape(-1, 2)
    if not len(runs):
        return None
    start, end = max(runs, key=lambda run: run[1] - run[0])
    if end - start < _PAPER_COVERED * len(paired) or right - left <= 2 * _PAPER_SEAM_PX + 3:
        return None
    inside = np.zeros_like(own)
    inside[start:end, left + 2:right - 1] = True
    if not text.any() or (text & inside).sum() < _PAPER_COVERED * text.sum():
        return None
    near = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if sideways:
        gray = gray.T
    for band in (gray[start:end, left + 2:left + 2 + _PAPER_SEAM_PX],
                 gray[start:end, right - 1 - _PAPER_SEAM_PX:right - 1], gray[inside & ~near]):
        if band.size < _FLAT_MIN_RING or (band >= _FLAT_LIGHT).mean() < _FLAT_SHARE:
            return None
    l, t, r, b = box
    if any(l < ox2 and ox1 <= r and t < oy2 and oy1 <= b for ox1, oy1, ox2, oy2 in other_boxes):
        return None
    fill = np.zeros(full_page_mask.shape, dtype=bool)
    fill[y:v, x:u] = paper.own & (inside.T if sideways else inside) & (full_page_mask[y:v, x:u] > 0)
    # 사각 마스크는 오른쪽과 아래 끝 화소도 포함한다.
    full_page_mask[t:b + 1, l:r + 1] = 0
    # 이웃 글 상자가 늘린 가면도 두 판선에서는 끊는다.
    shared = full_page_mask[y:v, x:u]
    if sideways:
        shared = shared.T
    shared[start:end, rules] = 0
    # 글을 놓을 때도 선이 끝나는 곳에서 멈춰 위아래 장식을 피한다.
    ix, iy, iw, ih = cv2.boundingRect((inside.T if sideways else inside).astype(np.uint8))
    element.ruled_box = [x + ix, y + iy, x + ix + iw, y + iy + ih]
    return fill, _paper_median(crop, paper.interior)


def _notches_filled(hull, reach):
    """흰 바탕 윤곽에서 폭이 reach의 두 배에 못 미치게 파인 자리를 메운다."""
    pad = reach + 1
    away = cv2.distanceTransform(1 - cv2.copyMakeBorder(hull.astype(np.uint8), pad, pad, pad, pad,
                                                        cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)
    filled = (cv2.distanceTransform((away <= reach).astype(np.uint8), cv2.DIST_L2, 5) > reach).astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled


def _letters_on_outline(paper, font_size):
    """흰 바탕을 두른 선이나 그림에 닿아 윤곽 밖으로 밀려난 글자와 그 둘레(bool). 없으면 None.

    그런 글자는 윤곽을 안쪽으로 깊이 파고든다. 테두리 무늬와 말풍선에 걸친 그림은 가장자리에 얕게 머문다.
    깊이 든 조각 곁의 먹도 파인 자리 안이면 그 글자의 나머지 획으로 본다. 두른 선은 지우지 않는다 — 선의 굵기보다 깊이
    남는 토막은 구석에 낀 글자의 밑동이라 함께 지운다."""
    if paper.text is None or not font_size:
        return None
    outside = ~paper.hull & ~paper.light
    beyond = paper.text & outside
    if not beyond.any():
        return None
    pad = max(1, round(_OUTLINE_LETTER_GAP * font_size))
    filled = _notches_filled(paper.hull, pad)
    depth = cv2.distanceTransform(filled, cv2.DIST_L2, 5)[pad + 1:-pad - 1, pad + 1:-pad - 1]
    _, pieces = cv2.connectedComponents(beyond.astype(np.uint8), connectivity=8)
    enough = min(_OUTLINE_LETTER_DEPTH * font_size, _OUTLINE_LETTER_DEPTH_PX)
    deep = np.unique(pieces[beyond & (depth >= enough)])
    if not len(deep):
        return None
    letters = np.isin(pieces, deep)
    near = cv2.distanceTransform((~letters).astype(np.uint8), cv2.DIST_L2, 5) <= enough
    letters |= outside & near & (depth > 0)
    pad = max(1, round(_OUTLINE_LINE_GAP * font_size))
    inner = cv2.dilate(_notches_filled(paper.hull, pad), np.ones((3, 3), np.uint8))[pad + 1:-pad - 1, pad + 1:-pad - 1] > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    erase = (cv2.dilate(letters.astype(np.uint8), kernel) > 0) & inner
    left = letters & ~inner
    away = cv2.distanceTransform((~inner).astype(np.uint8), cv2.DIST_L2, 5)
    _, pieces = cv2.connectedComponents(left.astype(np.uint8), connectivity=8)
    beyond_line = np.bincount(pieces[left & (away > _OUTLINE_MAX_PX)], minlength=pieces.max() + 1)
    stubs = np.flatnonzero(beyond_line > _OUTLINE_STUB_SHARE * np.bincount(pieces.ravel()))  # 나머지는 두른 선과 그에 이어진 그림이다
    if len(stubs):
        erase |= cv2.dilate(np.isin(pieces, stubs).astype(np.uint8), kernel) > 0
    return erase


_THICK_MIN_PX = 3    # 굵은 획의 속은 이 반지름의 원이 들어가는 먹이다
_THICK_RANGE = 1.8   # 그런 획의 반 굵기 상한 (글자로 본 획의 배)
_THICK_REACH = 0.3   # 글자로 본 획에서 글자 크기의 이 배 안에 있어야 한다
_THICK_WITHIN = 0.9  # 굵은 속이 파인 자리와 글 상자 안에 드는 비율의 하한


def _thick_strokes_on_outline(paper, font_size):
    """흰 바탕의 윤곽을 파고든 굵은 글자 획과 그 둘레(bool). 없으면 None. 글자 모양 모델이 놓친 획도 찾는다.

    글자로 본 획만큼 굵고(_THICK_RANGE), 글자로 본 획 곁에 있으며, 굵은 속이 파인 자리와 글 상자 안에서 끝나는 획만 고른다.
    말풍선에 걸친 머리카락이나 옷은 굵은 속이 윤곽 밖으로 이어진다."""
    dark = ~paper.light
    seen = np.zeros(dark.shape, bool) if paper.text is None else paper.text & dark
    if not font_size or not seen.any():
        return None
    inside = cv2.distanceTransform(np.pad(seen, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    half = float(np.percentile(inside[seen], 95))
    radius = max(_THICK_MIN_PX, round(0.5 * half))
    core = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    pad = max(1, round(_OUTLINE_LINE_GAP * font_size))
    inner = cv2.dilate(_notches_filled(paper.hull, pad), np.ones((3, 3), np.uint8))[pad + 1:-pad - 1, pad + 1:-pad - 1] > 0
    count, labels = cv2.connectedComponents(core, connectivity=8)
    total = np.maximum(1, np.bincount(labels.ravel(), minlength=count))
    within, own, hull = (np.bincount(labels[area], minlength=count) / total for area in (inner, paper.own, paper.hull))
    reach = cv2.distanceTransform((~seen).astype(np.uint8), cv2.DIST_L2, 5)
    depth = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    found = [label for label in range(1, count)
             if within[label] >= _THICK_WITHIN and own[label] >= _THICK_WITHIN and hull[label] < _THICK_WITHIN
             and depth[labels == label].max() <= _THICK_RANGE * half
             and reach[labels == label].min() <= _THICK_REACH * font_size]
    if not found:
        return None
    size = 2 * radius + 3
    strokes = dark & (cv2.dilate(np.isin(labels, found).astype(np.uint8), np.ones((size, size), np.uint8)) > 0)
    return (cv2.dilate(strokes.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0) & inner


def _paper_beside_text(crop, paper):
    """칠할 종이색 — 흰 바탕 전체의 중앙값. 말풍선 밖의 옅은 톤까지 이어진 바탕이면 그 톤의 색이 될 수 있어, 글자 상자 안의
    종이가 그보다 _PAPER_TONE_GAP 넘게 밝으면 글자 상자 안의 색을 쓴다."""
    color = _paper_median(crop, paper.interior)
    if paper.text is None or _paper_closed(paper.interior):
        return color
    beside = paper.interior & paper.own & ~(cv2.dilate(paper.text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if np.count_nonzero(beside) < _PAPER_SEAM_MIN:
        return color
    near = _paper_median(crop, beside)
    return near if int(near.min()) - int(color.max()) > _PAPER_TONE_GAP else color


def _bubble_paper_fill(image_rgb, full_page_mask, paper, spill=False, absorbed=None, keep_text_outside=False,
                       text_boxes=(), letters_only=False, font_size=None):
    """흰 바탕 말풍선(paper)의 지울 곳을 흰 바탕 안으로 줄이고 (칠할 픽셀 bool, 색)을 돌려준다. 해당하지 않으면 None.

    spill=True면 흰 바탕을 거의 다 덮지 않는 말풍선도 다룬다 (글자 모양을 알아야 한다). absorbed는 글자 상자 곁에서 주워
    지울 곳에 더한 조각 (_absorb_residual_ink가 돌려준 값). keep_text_outside=True면 글자의 _PAPER_TEXT_OUT 넘게가
    흰 바탕 윤곽 밖에 있을 때 닫힌 말풍선이어도 윤곽 밖 글자를 지울 곳에 남긴다. text_boxes는 쪽의 지울 글자 상자들 —
    크롭 안에 들어온 다른 글의 지울 곳은 줄이지 않는다. letters_only=True면 고르지 않은 종이는 칠하지 않고 글자만 지운다.
    font_size를 주면 닫힌 말풍선의 선에 닿아 윤곽 밖으로 밀려난 글자(_letters_on_outline)도 지울 곳에 남긴다.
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
    neighbours = _neighbour_text(paper, text_boxes) & ~hull
    color = _paper_beside_text(crop, paper)
    # 흰 바탕이 말풍선 상자 밖으로 이어지거나 톤 위의 글자를 떼어 낸 바탕이면 닫힌 말풍선이 아니다
    closed = _paper_closed(interior) and not paper.parted
    if closed and keep_text_outside and paper.text is not None \
            and np.count_nonzero(paper.text & ~hull) > _PAPER_TEXT_OUT * np.count_nonzero(paper.text):
        closed = False
    if closed and np.count_nonzero(hull & mask) >= _PAPER_COVERED * np.count_nonzero(hull):
        if paper.pushed is not None:
            hull = hull | paper.pushed
        beyond = ~hull & ~neighbours  # 테두리와 그 밖은 선에 닿은 글자만 지운다
        letters, thick = _letters_on_outline(paper, font_size), _thick_strokes_on_outline(paper, font_size)
        mask_crop[beyond if letters is None else beyond & ~letters] = 0
        if thick is not None:
            mask_crop[thick & ~neighbours] = 255
        fill = hull & mask
    elif spill and paper.text is not None:
        kept = np.where(neighbours, mask_crop, 0)
        fill = _spilled_paper_fill(crop, mask_crop, paper, color, _in_paper_crop(paper, absorbed),
                                   letters_only)
        np.maximum(mask_crop, kept, out=mask_crop)
        if fill is None:
            return None
    else:
        return None
    page_fill = np.zeros(full_page_mask.shape, dtype=bool)
    page_fill[by1:by2, bx1:bx2] = fill
    return page_fill, color


def _split_paper_fill(image_rgb, full_page_mask, paper, absorbed, other_boxes, font_size):
    """획으로 갈렸다가 이은 흰 바탕(_split_paper)을 칠한다 (_bubble_paper_fill과 같은 값). 테두리와 거기서 이어진 선은 글자
    조각으로 잘못 주웠어도 지울 곳에서 뺀다. 칠하지 않은 다른 글의 상자(other_boxes)와 겹친 곳은 그대로 둔다."""
    if paper is None:
        return None
    bx1, by1, bx2, by2 = paper.crop_box
    region = full_page_mask[by1:by2, bx1:bx2]
    before = region.copy()
    fill = _bubble_paper_fill(image_rgb, full_page_mask, paper, spill=True, absorbed=absorbed, font_size=font_size)
    if fill is None:
        return None
    size = 2 * _PAPER_LINE_PX + 1
    edge = (cv2.dilate(paper.hull.astype(np.uint8), np.ones((size, size), np.uint8)) > 0) & (
        cv2.dilate((~paper.light).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    picked = _in_paper_crop(paper, absorbed)
    region[(edge if picked is None else edge | picked) & ~paper.hull] = 0
    held = np.zeros(region.shape, dtype=bool)
    for x1, y1, x2, y2 in other_boxes:  # 사각 마스크는 오른쪽과 아래 끝점도 포함한다
        held[max(0, y1 - by1):max(0, y2 - by1 + 1), max(0, x1 - bx1):max(0, x2 - bx1 + 1)] = True
    held &= ~paper.hull
    region[held] = before[held]
    return fill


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


def _missed_letters(dark, letters, own, labels, stray, inside, total, font_size):
    """그림이 섞인 상자에서 글자 모양(letters)이 놓친 글자 조각 → 크롭 크기 bool.

    labels는 지울 곳을 뺀 먹 덩어리의 번호이고 stray는 덩어리마다 그림이 아닌지다. 그런 덩어리는 글자 모양 곁에 있는 것과, 그
    덩어리 곁에서 상자 안에 다 든 것(점과 삐침)만 고른다. 그림으로 이어진 먹에서는 글자 획만큼 굵고 상자 안에서 끝나는 조각을 고른다."""
    size = 2 * min(_GLYPH_ABSORB_REACH_PX, max(2, round(_HALO_REACH * font_size))) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    beside = cv2.dilate(letters.astype(np.uint8), kernel) > 0
    near = stray & (np.bincount(labels[beside], minlength=len(stray)) > 0)
    while True:
        around = cv2.dilate(near[labels].astype(np.uint8), kernel) > 0
        more = stray & ~near & (inside == total) & (np.bincount(labels[around], minlength=len(stray)) > 0)
        if not more.any():
            break
        near |= more
    ink = dark.astype(np.uint8)
    depth = cv2.distanceTransform(ink, cv2.DIST_L2, 5)[letters & dark]
    width = max(3, round(_MISSED_STROKE * float(np.percentile(depth, 90)))) if len(depth) else 3
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))) > 0
    count, parts = cv2.connectedComponents((thick & (labels > 0) & ~near[labels]).astype(np.uint8), connectivity=8)
    strokes = (np.bincount(parts[beside], minlength=count) > 0) & (np.bincount(parts[~own], minlength=count) == 0)
    strokes[0] = False
    return near[labels] | (cv2.dilate(strokes[parts].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & dark & own


def _narrow_to_letters(image_rgb, mask, box, glyph, other_boxes, font_size=None):
    """칠하지 못해 상자째 지울 글(그림·옅은 무늬가 비치는 말풍선)의 지울 곳을 글자 모양으로 줄인다.

    글자 모양이 상자 속 먹을 거의 다 잡은 글만 줄인다. 글자 모양 밖의 먹은 절반 이상이 지우지 않는 곳에 있는 덩어리면 그림으로
    두고, 나머지는 놓친 글자 조각이나 끝토막만 남을 선이라 함께 지운다. 남길 그림이 없으면 줄이지 않는다.
    다른 글의 상자(other_boxes)와 겹친 곳은 그대로 둔다. 줄였는지를 돌려준다.

    font_size를 주면 상자 속 먹에 그림이 많이 섞인 글도 줄인다 — 이때 함께 지우는 먹은 글자 곁의 것뿐이다(_missed_letters).
    """
    shape = None if glyph is None else _freeform_erase_masks(image_rgb, [box], [glyph])[0]
    x1, y1, x2, y2 = box
    if shape is None:
        return False
    if font_size is None and not _glyph_explains_ink(cv2.cvtColor(image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY), glyph):
        return False
    reach = max(x2 - x1, y2 - y1) // 2
    left, top = max(0, x1 - reach), max(0, y1 - reach)
    around = np.s_[top:y2 + reach, left:x2 + reach]
    region, gray = mask[around], cv2.cvtColor(image_rgb[around], cv2.COLOR_RGB2GRAY)
    # 사각 마스크는 오른쪽과 아래 끝점도 포함한다
    own = np.zeros(gray.shape, bool)
    own[y1 - top:y2 - top + 1, x1 - left:x2 - left + 1] = True
    erase = (region > 0) & ~own
    erase[y1 - top:y2 - top, x1 - left:x2 - left] = shape > 0
    dark = gray < _PAPER_LIGHT
    count, labels = cv2.connectedComponents((dark & ~erase).astype(np.uint8), connectivity=8)
    total, inside = (np.bincount(labels[area], minlength=count) for area in (labels > 0, (labels > 0) & own))
    # 지울 곳에 맞닿은 조각은 아무리 작아도 잘린 선의 끝이다 — 남기면 지우기 모델이 그 선을 이어 그린다
    cut = np.bincount(labels[cv2.dilate(erase.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0], minlength=count) > 0
    stray = (inside > 0) & (total - inside < _RUNNING_OUT_SHARE * total)
    if font_size is None:
        missed = (stray & ((total >= _PAPER_DOT_AREA) | cut))[labels]
    else:
        letters = np.zeros(gray.shape, bool)
        letters[y1 - top:y2 - top, x1 - left:x2 - left] = glyph
        missed = _missed_letters(dark, letters, own, labels, stray, inside, total, font_size)
    if not ((np.bincount(labels[own & ~missed], minlength=count) > 0) & (total >= _PAPER_DOT_AREA))[1:].any():
        return False
    keep = own & ~erase & (cv2.dilate(missed.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    for l, t, r, b in (other for other in other_boxes if other is not None):
        keep[max(0, t - top):max(0, b - top + 1), max(0, l - left):max(0, r - left + 1)] = False
    region[keep] = 0
    return True


def _hollows(dark, own, grounds):
    """글자 속에 갇힌 흰 화소 — own 안에 다 든 먹 덩어리 하나에만 닿은 흰 바탕(grounds는 흰 바탕마다의 번호, 먹은 0)."""
    inks = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)[1].astype(np.float32)
    kernel, far = np.ones((3, 3), np.uint8), float(dark.size)
    highest, lowest = cv2.dilate(inks, kernel), cv2.erode(np.where(dark, inks, far).astype(np.float32), kernel)
    edge = ~dark & (highest > 0)
    first, last = np.full(grounds.max() + 1, far), np.zeros(grounds.max() + 1)
    np.minimum.at(first, grounds[edge], lowest[edge])
    np.maximum.at(last, grounds[edge], highest[edge])
    closed = (first == last) & ~np.isin(last, np.unique(inks[~own]))
    for side in (grounds[0], grounds[-1], grounds[:, 0], grounds[:, -1]):
        closed[side] = False
    return closed[grounds] & ~dark


def _narrow_to_floating(image_rgb, mask, box, glyph, font_size, other_boxes, other_shapes):
    """글자 모양을 일부만 찾아 상자째 지울 글의 지울 곳을 흰 바탕에 떠 있는 획으로 줄이고 (칠할 픽셀, 색)을 돌려준다.

    상자에서 가장 넓은 흰 바탕에 둘러싸이고(글자 속에 갇힌 흰 화소는 세지 않는다) 상자 밖으로 나가지 않는 먹이 획이다. 상자 밖으로
    이어진 먹에서는 가는 선을 걷어 내고 남은 굵은 조각과, 그 조각을 뺐을 때 떨어져 나오는 끝토막만 같은 기준으로 고른다. 남길 먹이
    없거나 획으로 고르지 못한 글자가 많거나 고른 획에 글자로 본 먹이 적으면 None. 다른 글의 상자(other_boxes)와, 글자 모양으로 지우는
    다른 글의 지울 곳(other_shapes)은 줄이지 않는다. 고른 획에 둘러싸인 점은 함께 고른다."""
    x1, y1, x2, y2 = box
    pad = _PAPER_CROP_PAD
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    around = np.s_[top:y2 + pad, left:x2 + pad]
    crop, region = image_rgb[around], mask[around]
    dark = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) < _PAPER_LIGHT
    # 사각 마스크는 오른쪽과 아래 끝점도 포함한다
    own = np.zeros(dark.shape, bool)
    own[y1 - top:y2 - top + 1, x1 - left:x2 - left + 1] = True
    _, grounds = cv2.connectedComponents((~dark).astype(np.uint8), connectivity=4)
    share = np.bincount(grounds[own & ~dark], minlength=1)
    if glyph is None or not font_size or not share.any() or share.max() < _FLOATING_PAPER * share.sum():
        return None
    paper = grounds == share.argmax()
    hollow = _hollows(dark, own, grounds) & ~paper
    seen = np.zeros(dark.shape, bool)
    seen[y1 - top:y2 - top, x1 - left:x2 - left] = glyph
    kernel = np.ones((3, 3), np.uint8)

    def floating(ink, reach, by):  # 점만 한 조각은 by에 닿은 것만 고른다
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        ring = cv2.dilate(labels.astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
        white, near = (np.bincount(ring[area], minlength=count) for area in (~dark & ~hollow, paper))
        found = (stats[:, cv2.CC_STAT_AREA] >= _PAPER_DOT_AREA) | (np.bincount(labels[by], minlength=count) > 0)
        found &= stats[:, 2:4].max(axis=1) >= reach
        found &= (np.bincount(labels[~own], minlength=count) == 0) & (near >= _FLOATING_RING * white)
        found[0] = False
        return found[labels]

    letters = floating(dark, 1, seen)
    apart, joined = letters.copy(), dark & ~letters
    thick = cv2.morphologyEx(joined.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    letters |= (cv2.dilate(floating(thick, _FLOATING_STROKE * font_size, seen).astype(np.uint8), kernel) > 0) & joined & own
    letters |= floating(dark & ~letters, 1, cv2.dilate(letters.astype(np.uint8), kernel) > 0)
    # 고른 획에 통째로 둘러싸인 조각은 그 글자의 점이다
    rest = cv2.connectedComponents((dark & ~letters).astype(np.uint8), connectivity=8)[1]
    enclosed = _filled_outline(letters)
    letters |= (rest > 0) & enclosed & ~np.isin(rest, np.unique(rest[~enclosed]))
    chosen, read = np.count_nonzero(letters), seen & dark
    if (np.count_nonzero(read & letters) < _FLOATING_SEEN * chosen
            or np.count_nonzero(read & ~letters) > _FLOATING_MISSED * chosen):
        return None
    kept = own & dark & ~letters
    if np.count_nonzero(kept) < _PAPER_DOT_AREA:
        return None
    size = 2 * _GLYPH_DILATE_PX + 1
    erase = cv2.dilate(letters.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    erase &= cv2.dilate(kept.astype(np.uint8), kernel) == 0
    free = own & (other_shapes[around] == 0)
    for l, t, r, b in (other for other in other_boxes if other is not None):
        free[max(0, t - top):max(0, b - top + 1), max(0, l - left):max(0, r - left + 1)] = False
    region[free & ~erase] = 0
    # 남길 선에 붙어 있던 획은 칠하지 않는다 — 가려진 선을 지우기 모델이 잇는다
    pieces = cv2.connectedComponents(erase.astype(np.uint8), connectivity=8)[1]
    crossing = np.isin(pieces, np.unique(pieces[letters & ~apart & erase]))
    fill = np.zeros(mask.shape, bool)
    fill[around] = erase & free & (paper | hollow | dark) & ~crossing
    return fill, np.median(crop[paper & own], axis=0).astype(np.uint8)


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


def _letter_sized(area, dark, font_size):
    """area의 조각 가운데 든 먹의 가로와 세로가 모두 글자 크기의 _OUTLINE_LETTER_SIZE배 이상인 것(bool). 글에 닿은 선이나 그림의 끝은 그보다 작다."""
    count, pieces = cv2.connectedComponents(area.astype(np.uint8), connectivity=8)
    large = np.zeros(count, dtype=bool)
    for piece in range(1, count):
        width, height = cv2.boundingRect(((pieces == piece) & dark).astype(np.uint8))[2:]
        large[piece] = min(width, height) >= _OUTLINE_LETTER_SIZE * font_size
    return large[pieces]


def _border_overlap(crop, paper, active, labels, total, inside, glyph, font_size):
    """흰 바탕 밖으로 넘어간 마스크 중 글자 상자 밖까지 이어지는 가는 선이 있는 부분을 찾는다. 그 선에 닿은 글자는 뺀다."""
    running = (total >= _ABSORB_CHECK_MIN_AREA) & (total - inside >= _RUNNING_OUT_SHARE * total)
    running[0] = False
    dark = ~paper.light
    kernel = np.ones((_PAPER_LINE_PX, _PAPER_LINE_PX), np.uint8)
    core = cv2.erode(dark.astype(np.uint8), kernel) > 0
    running[labels[paper.own & core]] = False
    # 상자 안쪽까지 선이 들어왔을 때만 테두리와 그 연장부를 찾는다.
    inner = cv2.erode(paper.own.astype(np.uint8), kernel, borderValue=0) > 0
    if np.count_nonzero(running[labels[active & inner]]) < _PAPER_SPILL_MIN:
        return None

    # 밝은 종이에서는 흐린 선을 통해 바탕이 밖으로 이어지지 않도록 종이색 가까이에서 다시 가른다.
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    level = int(np.median(gray[paper.interior > 0])) - _PAPER_TONE_GAP
    hull = paper.hull
    if level > _PAPER_LIGHT:
        _, hull = _paper_contour(gray >= level, paper.own)
    if hull is None or not glyph.any() or (glyph & ~hull).sum() > _PAPER_TEXT_OUT * glyph.sum():
        return None

    outside = active & ~hull
    line = outside & running[labels]
    if not (line & inner).any():
        return None
    # 선과 함께 넘어간 여백도 남기되, 별개의 글자 획이 든 조각은 계속 지운다.
    count, pieces = cv2.connectedComponents(outside.astype(np.uint8), connectivity=8)
    ink = np.bincount(pieces[outside & dark], minlength=count)
    strokes = np.bincount(pieces[line], minlength=count)
    keep = (strokes > 0) & (strokes >= _RUNNING_OUT_SHARE * ink)
    letters = outside & dark & ~line & glyph & (total[labels] >= _PAPER_DOT_AREA)
    keep[pieces[letters]] = False
    protected = keep[pieces]
    if np.count_nonzero(line & inner & protected) < _PAPER_SPILL_MIN:
        return None
    letters = _letters_on_outline(paper._replace(hull=hull), font_size)
    return protected if letters is None else protected & ~_letter_sized(letters & protected, dark, font_size)


def _misread_outline(paper):
    """흰 바탕을 두른 선 가운데 글자로 잘못 본 조각과 그 둘레(bool). 없으면 None.

    선의 굵기를 글자 모양이 닿지 않은 곳에서 재고, 윤곽 밖 글자 모양의 먹이 거의 다 그 굵기 안에 한 줄로 놓였으면 선으로 본다.
    속이 뚫렸거나, 구불구불 감겨 양쪽이 흰 바탕에 닿은 조각은 선에 닿은 글자라 뺀다."""
    beyond = paper.text & ~paper.hull
    dark = ~paper.light
    if not (beyond & dark).any():
        return None
    # 글자 획이 닿아 파인 좁은 틈은 메운 윤곽에서 잰다
    pad, size = _OUTLINE_NOTCH_PX, 2 * _OUTLINE_NOTCH_PX + 1
    hull = cv2.copyMakeBorder(paper.hull.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    hull = cv2.morphologyEx(hull, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    away = cv2.distanceTransform(1 - hull[pad:-pad, pad:-pad], cv2.DIST_L2, 5)
    ring = (away > 0) & (away < 2)
    count, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    touched = np.bincount(labels[ring & dark], minlength=count)
    outline = (touched >= _OUTLINE_MIN_SHARE * np.count_nonzero(ring))[labels] & dark & (away > 0)
    clean = outline & ~paper.text
    edge = np.count_nonzero(ring & clean)
    if edge < _OUTLINE_MIN_EDGE:
        return None
    width = 1.5 * np.count_nonzero(clean & (away <= _OUTLINE_MAX_PX)) / edge  # 굵기가 고르지 않은 선까지
    line = outline & (away <= min(width, _OUTLINE_MAX_PX) + 1)
    misread = np.zeros_like(beyond)
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(beyond.astype(np.uint8), connectivity=8)
    for label in np.unique(pieces[beyond & line]):
        x, y, w, h, _ = stats[label]
        roi = np.s_[y:y + h, x:x + w]
        piece = pieces[roi] == label
        ink = piece & dark[roi]
        if np.count_nonzero(ink & line[roi]) < _OUTLINE_MIN_INK * np.count_nonzero(ink):
            continue
        if np.count_nonzero(ink & ring[roi]) > _OUTLINE_MAX_TURN * np.hypot(w, h):
            if edge < _OUTLINE_CLEAN_SHARE * np.count_nonzero(ring):
                continue
            grown = np.s_[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1]
            rim = (cv2.dilate(((pieces[grown] == label) & dark[grown]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            rim &= ~dark[grown]
            if np.count_nonzero(rim & (away[grown] == 0)) > _OUTLINE_ONE_SIDE * np.count_nonzero(rim):
                continue
        _, tree = cv2.findContours(ink.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if np.count_nonzero(tree[0, :, 3] >= 0) > 1:
            continue
        misread[roi] |= piece
    if not misread.any():
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 윤곽 밖 글자를 지울 때 넓히는 폭과 같다
    letters = cv2.dilate((beyond & ~misread).astype(np.uint8), kernel) > 0
    return (cv2.dilate(misread.astype(np.uint8), kernel) > 0) & ~paper.hull & ~letters


def _keep_spilled_outline(paper, mask, fill, other_boxes):
    """말풍선 상자보다 넓게 찾은 흰 바탕(paper)을 두른 선 가운데 글자로 잘못 본 조각을 지울 곳에서 뺀다."""
    if paper is None or paper.text is None or not _holds_text(paper):
        return
    keep = _misread_outline(paper)
    if keep is not None:
        _spare(keep, paper.crop_box, mask, fill, other_boxes)


def _spare(keep, crop_box, mask, fill, other_boxes):
    """크롭 안의 자리 keep을 지울 곳과 칠할 곳에서 뺀다 — 다른 글 상자는 그대로 둔다."""
    x, y, right, bottom = crop_box
    for box in other_boxes:
        if box is not None:
            x1, y1, x2, y2 = box
            keep[max(0, y1 - y):max(0, y2 - y + 1), max(0, x1 - x):max(0, x2 - x + 1)] = False
    mask[y:bottom, x:right][keep] = 0
    if fill is not None:
        fill[0][y:bottom, x:right][keep] = False


def _keep_crossing_ink(image_rgb, paper, crop_box, glyph, mask, fill, other_boxes, absorbed, font_size):
    """글 상자 밖으로 이어지는 선을 직접 칠과 모델 마스크 양쪽에서 뺀다."""
    if paper is None or paper.text is None or glyph is None or not _holds_text(paper):
        return
    x, y, right, bottom = paper.crop_box
    region = mask[y:bottom, x:right]
    # 사각 마스크는 오른쪽과 아래 끝점도 포함한다.
    own = cv2.dilate(paper.own.astype(np.uint8), np.ones((2, 2), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    dark = ~paper.light
    active = own & (region > 0)
    if not (active & dark).any():
        return
    wide = np.zeros_like(dark)
    x1, y1, x2, y2 = crop_box
    wide[y1 - y:y2 - y, x1 - x:x2 - x] = glyph
    n, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    total = np.bincount(labels.ravel(), minlength=n)
    inside = np.bincount(labels[dark & own], minlength=n)
    extra = _in_paper_crop(paper, absorbed)
    if extra is not None:
        active |= extra & (region > 0)
    text_mask = paper.text | (wide & own)
    keep = _border_overlap(image_rgb[y:bottom, x:right], paper, active, labels, total, inside, text_mask,
                           font_size)
    if not _paper_closed(paper.interior):
        away = np.bincount(labels[dark & ~own & (region == 0)], minlength=n)
        text = np.bincount(labels[dark & own & text_mask], minlength=n)
        crossing = (away >= _RUNNING_OUT_SHARE * total) & (text < _ABSORB_MIN_TEXT_RATIO * inside)
        # 흰 바탕 안에 통째로 든 그림은 상자만 본 글자 모양이 일부를 글자로 잘못 보아도, 말풍선 전체를 본 글자 모양에 없으면
        # 남긴다. 그 그림이 둘러싼 조각(얼굴의 눈·코·입)도 어느 글자 모양에도 없으면 함께 남긴다
        drawn = ((np.bincount(labels[dark & wide], minlength=n) < _DRAWN_MAX_SEEN * total)
                 & (np.bincount(labels[dark & ~paper.hull], minlength=n) == 0))
        figures = drawn & (away >= _RUNNING_OUT_SHARE * total) & (inside >= _PAPER_SPILL_MIN)
        if figures.any():
            contours, _ = cv2.findContours(figures[labels].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            within = np.zeros(dark.shape, np.uint8)
            cv2.drawContours(within, contours, -1, 1, thickness=cv2.FILLED)
            held = np.bincount(labels[dark & (within > 0)], minlength=n)
            crossing |= figures | (drawn & (held == total) & (text < _DRAWN_MAX_SEEN * total))
        line = active & own & dark & crossing[labels] & ~wide
        if line.any():
            edge = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            edge &= own & (line | ~text_mask)
            keep = edge if keep is None else keep | edge
    misread = _misread_outline(paper)
    if misread is not None:
        keep = misread if keep is None else keep | misread
    if keep is not None:
        _spare(keep, paper.crop_box, mask, fill, other_boxes)


_DRAWN_AWAY = 0.5     # 확실한 글자에서 글자 크기의 이 배 넘게 떨어진 먹만 그림으로 본다
_DRAWN_RULE = 0.15    # 글자 크기보다 길면서 폭이 이 배 이하인 먹은 곧은 줄이다
_DRAWN_SPECK = 0.01   # 글자 크기 제곱의 이 배보다 작은 먹은 그림으로 세지 않는다
_DRAWN_BESIDE = 0.3   # 남는 먹까지의 거리가 글자 크기의 이 배 안이어야 그 그림의 일부다
_ROOM_JOIN = 0.5      # 남길 흰 바탕 둘레의 잔 조각은 글자 크기의 이 배 안까지 메운다
_ROOM_MAX_SEEN = 0.3  # 다른 흰 바탕을 두른 선과 그 안의 먹 가운데 글자로 본 비율이 이 이상이면 글의 일부다


def _side_rooms(paper, wide, lost, font_size):
    """글자가 놓인 흰 바탕과 가는 틈으로만 이어진 다른 흰 바탕(말풍선에 걸친 얼굴의 살)의 안쪽(bool).

    글자 크기의 제곱보다 넓은 곳만 본다. 두른 선이나 그 안에 통째로 든 먹의 _ROOM_MAX_SEEN 이상이 말풍선 전체를 본 글자
    모양(wide)에 들거나 글자가 놓인 흰 바탕까지 두르면 글자 획이 가른 자리이거나 글이 놓인 자리라 뺀다. 지워질 먹(lost)이
    없는 곳은 셈하지 않는다. 남길 곳에 붙은 잔 조각(눈과 얼굴선 사이)은 함께 메운다."""
    size = np.ones((3, 3), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.erode((paper.light & paper.hull).astype(np.uint8), size), connectivity=4)
    within = np.bincount(labels[paper.own], minlength=count)
    within[0] = 0
    rooms = np.zeros(labels.shape, bool)
    main = int(within.argmax())
    dark, pieces = ~paper.light, None
    for label in np.flatnonzero((within > 0) & (stats[:, cv2.CC_STAT_AREA] >= font_size ** 2)):
        if label == main:
            continue
        room = _filled_outline(cv2.dilate((labels == label).astype(np.uint8), size))
        if np.count_nonzero(room & lost) < _PAPER_DOT_AREA or (room & (labels == main)).any():
            continue
        if pieces is None:
            pieces = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)[1]
        ink = room & dark & ~np.isin(pieces, np.unique(pieces[~room]))
        wall = (cv2.dilate(room.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~room & dark
        if all(np.count_nonzero(part & wide) < _ROOM_MAX_SEEN * max(1, np.count_nonzero(part)) for part in (ink, wall)):
            rooms |= room
    if rooms.any():
        reach = int(_ROOM_JOIN * font_size)
        padded = np.pad(rooms.astype(np.uint8), reach + 1)
        joined = cv2.morphologyEx(padded, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
        inner = np.s_[reach + 1:-reach - 1]
        rooms = (joined[inner, inner] > 0) & (cv2.dilate((labels == main).astype(np.uint8), size) == 0)
    return rooms


def _keep_drawings(paper, crop_box, glyph, mask, fill, other_boxes, font_size):
    """종이색으로 칠할 말풍선에서 글자가 아닌 그림(걸친 얼굴, 머리카락, 땀 표시)을 지울 곳과 칠할 곳에서 뺀다.

    글자 상자만 본 글자 모양에도 말풍선 전체를 본 글자 모양(glyph)에도 없고, 어느 모양이든 글자로 본 획에서 글자 크기의
    _DRAWN_AWAY배 넘게 떨어졌으며, 남는 먹 곁에 있는 먹이 그림이다. 곧고 긴 줄은 글의 곁줄이나 줄표라 뺀다. 가는 틈으로만
    이어진 다른 흰 바탕(_side_rooms)은 통째로 남긴다. 두 모양이 모두 글자로 본 획이 없는 글은 견줄 것이 없어 그대로 둔다."""
    if fill is None or paper is None or paper.text is None or glyph is None or crop_box is None or not font_size:
        return
    x, y, right, bottom = paper.crop_box
    roi = np.s_[y:bottom, x:right]
    dark = ~paper.light
    wide = np.zeros(dark.shape, bool)
    wide[crop_box[1] - y:crop_box[3] - y, crop_box[0] - x:crop_box[2] - x] = glyph
    gone = (mask[roi] > 0) | fill[0][roi]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    total, inside, near, far = (np.maximum(np.bincount(labels[dark & area], minlength=count), least)
                                for area, least in ((dark, 1), (paper.own, 1), (paper.text, 0), (wide, 0)))
    sure = (near >= 0.5 * inside) & (far >= 0.5 * total)
    sure[0] = False
    if not sure.any():
        return
    lost = dark & gone & paper.own & paper.hull
    keep = _side_rooms(paper, wide, lost, font_size)
    seen = (near >= 0.5 * inside) | (far >= 0.5 * total)
    seen[0] = False
    short, long = np.sort(stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]], axis=1).T
    drawn = ((near < _DRAWN_MAX_SEEN * inside) & (far < _DRAWN_MAX_SEEN * total)
             & (total >= max(_PAPER_DOT_AREA, _DRAWN_SPECK * font_size ** 2))
             & ((long < font_size) | (short > _DRAWN_RULE * font_size)))
    drawn[0] = False
    if drawn.any():
        letters, kept = (cv2.distanceTransform((~area).astype(np.uint8), cv2.DIST_L2, 5)
                         for area in (seen[labels], dark & ~gone))
        drawn[np.unique(labels[lost & (letters < _DRAWN_AWAY * font_size)])] = False
        beside = np.unique(labels[lost & (kept <= _DRAWN_BESIDE * font_size)])
        drawn &= np.isin(np.arange(count), beside)
        line = dark & gone & paper.hull & drawn[labels]  # 글자 상자 밖으로 이어진 부분까지 한 조각을 통째로 남긴다
        if line.any():
            keep |= cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if keep.any():
        _spare(keep, paper.crop_box, mask, fill, other_boxes)


# 짧은 선을 방사형으로 둘러 테두리를 대신한 말풍선 — 선은 저마다 떨어진 조각이라 글자 상자 귀퉁이에 걸리면 글자 부스러기처럼 지워진다
_SPOKE_MIN = 24           # 테두리로 보는 짧은 선의 최소 개수
_SPOKE_SECTORS = 12       # 말풍선 둘레를 이만큼 나누어
_SPOKE_MIN_SECTORS = 9    # 짧은 선이 든 쪽이 이만큼은 되어야 둘러싼 것이다
_SPOKE_SLIM = 4.0         # 길이 쪽 분산이 폭 쪽 분산의 이 배 이상이어야 선이다
_SPOKE_LEAN = 0.8         # 선의 방향과 타원 테두리에 수직인 방향 사이 코사인이 이 이상
_SPOKE_LONG = 0.5         # 선 하나의 길이는 말풍선 반지름의 이 배 이하
_SPOKE_SHARE = 0.5        # 글자로 보지 않은 작은 조각 가운데 선이 이만큼은 되어야 한다 — 톤의 점은 방향이 제각각이다
_SPOKE_INNER = 10         # 둘레 띠의 안쪽 끝 = 선들이 시작하는 반지름의 이 백분위
_SPOKE_BEYOND = 0.9       # 조각의 이만큼이 둘레 띠에 들면 테두리다 — 붙은 선 덩어리는 끝점 하나가 띠 안쪽으로 나오기 쉽다


def _keep_spokes(paper, bubble_box, crop_box, glyph, mask, fill, other_boxes):
    """짧은 선을 방사형으로 두른 말풍선(효과선 테두리)에서 그 선들을 지울 곳과 칠할 곳에서 뺀다.

    말풍선 상자에 꼭 맞는 타원을 놓고, 그 타원에 수직으로 선 가늘고 짧은 먹 조각이 둘레를 거의 다 돌아가며 있으면 테두리로 본다.
    선들이 시작하는 반지름 밖에 거의 다 든 조각 가운데 글자로 보지 않은 것을 남긴다."""
    if paper is None or paper.text is None or glyph is None or crop_box is None:
        return
    x, y, right, bottom = paper.crop_box
    roi = np.s_[y:bottom, x:right]
    dark = ~paper.light
    gone = mask[roi] > 0
    if fill is not None:
        gone = gone | fill[0][roi]
    if not (dark & gone).any():
        return
    wide = np.zeros(dark.shape, bool)
    wide[crop_box[1] - y:crop_box[3] - y, crop_box[0] - x:crop_box[2] - x] = glyph
    count, labels = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    rows, cols = np.nonzero(dark)
    ids = labels[rows, cols]
    tally = lambda weights=None: np.bincount(ids, weights, minlength=count)
    total = np.maximum(tally(), 1)
    half_w, half_h = max(1.0, (bubble_box[2] - bubble_box[0]) / 2), max(1.0, (bubble_box[3] - bubble_box[1]) / 2)
    across, down = cols + x - (bubble_box[0] + bubble_box[2]) / 2, rows + y - (bubble_box[1] + bubble_box[3]) / 2
    mid_x, mid_y = tally(across) / total, tally(down) / total
    var_x = tally(across ** 2) / total - mid_x ** 2 + 1 / 12
    var_y = tally(down ** 2) / total - mid_y ** 2 + 1 / 12
    cov = tally(across * down) / total - mid_x * mid_y
    spread = np.sqrt((var_x - var_y) ** 2 / 4 + cov ** 2)
    major, minor = (var_x + var_y) / 2 + spread, np.maximum((var_x + var_y) / 2 - spread, 1e-6)
    turn = np.arctan2(2 * cov, var_x - var_y) / 2
    out_x, out_y = mid_x / half_w ** 2, mid_y / half_h ** 2
    lean = np.abs(np.cos(turn) * out_x + np.sin(turn) * out_y) / np.maximum(np.hypot(out_x, out_y), 1e-9)
    start = np.full(count, np.inf)
    radius = np.hypot(across / half_w, down / half_h)
    np.minimum.at(start, ids, radius)
    near, far = (np.bincount(labels[dark & area], minlength=count) / total for area in (paper.text, wide))
    small = (total >= 4) & (np.sqrt(12 * major) <= _SPOKE_LONG * min(half_w, half_h))
    unread = (near < _DRAWN_MAX_SEEN) & (far < _DRAWN_MAX_SEEN)
    spoke = (small & (major >= _SPOKE_SLIM * minor) & (lean >= _SPOKE_LEAN)
             & ((far < _DRAWN_MAX_SEEN) | (far < 0.5) & (near < 0.5)))
    spoke[0] = False
    sectors = np.floor((np.arctan2(mid_y / half_h, mid_x / half_w) / (2 * np.pi) + 0.5) * _SPOKE_SECTORS)
    if (spoke.sum() < _SPOKE_MIN or len(np.unique(sectors[spoke])) < _SPOKE_MIN_SECTORS
            or spoke.sum() < _SPOKE_SHARE * (spoke | small & unread).sum()):
        return
    beyond = tally(radius >= np.percentile(start[spoke], _SPOKE_INNER)) / total
    ring = (beyond >= _SPOKE_BEYOND) & (spoke | unread)
    ring[0] = False
    line = dark & gone & ring[labels]
    if line.any():
        _spare(cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, paper.crop_box, mask, fill, other_boxes)


def _dense_dots(shape, stats, centroids):
    """13×13 안에 작은 먹 점이 모인 자리. 점이 모자라면 None."""
    dots = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < _PAPER_DOT_AREA) + 1
    if len(dots) < _PAPER_DOT_COUNT:
        return None
    centers = np.zeros(shape, np.float32)
    cx, cy = np.rint(centroids[dots]).astype(int).T
    centers[cy, cx] = 1
    return cv2.boxFilter(centers, -1, (13, 13), normalize=False) >= _PAPER_DOT_COUNT


def _paper_tone(crop, paper, color, near_text):
    """윤곽 안 글자 상자에서 종이가 아닌 곳(bool, _PAPER_TONE_REACH만큼 넓힘) — 글자 곁은 빼고 본다. 없으면 None.

    종이색과 _PAPER_TONE_GAP 넘게 다른 밝은 곳(옅은 톤·회색 글씨)과, 작은 먹 점이 모여 있는 곳(점 톤)."""
    within = paper.hull & paper.own
    if crop.dtype == np.uint8 and color.dtype == np.uint8:
        # 파이썬 정수를 사용해 포함 경계가 0과 255에서 넘치지 않게 한다.
        low = tuple(max(0, int(c) - _PAPER_TONE_GAP) for c in color)
        high = tuple(min(255, int(c) + _PAPER_TONE_GAP) for c in color)
        far = cv2.inRange(crop, low, high) == 0
    else:
        far = np.abs(crop.astype(np.int16) - color.astype(np.int16)).max(axis=2) > _PAPER_TONE_GAP
    off = (within & paper.light & ~near_text & far).astype(np.uint8)
    tone = cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    stray = (within & ~paper.light & ~near_text).astype(np.uint8)
    # 점의 개수가 모자라면 연결 성분을 나눠도 점 무리가 생길 수 없다.
    if cv2.countNonZero(stray) >= _PAPER_DOT_COUNT:
        _, _, stats, centroids = cv2.connectedComponentsWithStats(stray, connectivity=8)
        dots = _dense_dots(stray.shape, stats, centroids)
        if dots is not None:
            tone |= dots & within
    if np.count_nonzero(tone) < _PAPER_TONE_MIN:
        return None
    size = 2 * _PAPER_TONE_REACH + 1
    return cv2.dilate(tone.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


# 글자 모양 모델은 글줄 위의 획을 곧잘 놓치고(줄표, 말줄임표의 점, 그림 위로 넘어간 큰 글자), 글 상자는 줄의 끝 글자를 자르곤 한다.
# 모델이 글자로 본 획에서 글줄을 따라 이어지는 획을 한 번에 찾는다 (_strokes_on_line) — 놓친 글자의 종류마다 따로 찾지 않는다.
# 길이는 글자 크기의 배
_LINE_SEED = 0.3           # 이보다 작은 획에서는 줄을 잇지 않는다
_LINE_READ = 0.5           # 상자 안의 먹 가운데 이 비율 이상을 모델이 글자로 본 덩어리 = 글자
_LINE_INSIDE = 0.8         # 상자가 끝을 자른 글자는 이 비율 이상이 상자 안에 있다
_LINE_GAP = 0.3            # 같은 줄의 다음 획까지의 거리
_LINE_SOLID = 0.7          # 줄표는 곧은 막대라 둘레 네모를 이 비율 이상 채운다
_LINE_RIM = (0.75, 0.95)   # 획을 두른 자리가 이 비율 이상 밝으면 그림과 떨어져 있는 글자다 (상자 안의 획, 상자 밖으로 나간 획)
_LINE_STROKE = 0.25        # 획의 굵기 하한 (읽은 글자 획의 배) — 배경의 가는 선을 뺀다
_LINE_INK = 100            # 이보다 밝은 획은 글자의 먹이 아니라 톤이나 회색 그림이다
_LINE_LETTER = 1.2         # 글자 한 자의 크기 상한
_LINE_BAR = (0.25, 1.5, 5) # 줄표의 굵기 상한, 길이의 하한과 상한
# 말줄임표의 점: 지름의 하한과 상한, 점 사이의 하한과 상한, 옆으로 어긋나는 상한, 점 사이가 고르지 않은 상한
_ELLIPSIS_DOT = (0.05, 0.26, 0.2, 0.62, 0.1, 0.13)
_ELLIPSIS_SIDE = (0.15, 0.3)   # 점줄 양옆의 이 폭에 있는 다른 먹이 점들 넓이의 이 배를 넘으면 톤이나 그림의 점이다
_ELLIPSIS = re.compile(r"[…‥⋯]|[・·.．。]{2}")


def _ellipsis_dots(gray, labels, stats, usable, read, upright, em):
    """글줄을 따라 같은 크기의 둥근 점이 고른 간격으로 셋 이상 늘어선 말줄임표의 조각 번호들. 모델이 글자로 본 점(read)이 하나도
    없거나 바로 옆에 다른 먹이 있는 점줄은 톤의 점이나 그림으로 보고 뺀다."""
    least, most, near, far, aside, uneven = (v * em for v in _ELLIPSIS_DOT)
    u, v, w, h, area = stats.T
    big, small = np.maximum(w, h), np.minimum(w, h)
    round_dot = (small >= max(2, least)) & (big <= most) & (big <= 1.6 * small + 1) & (area >= .6 * w * h)
    along, across = (v + h / 2, u + w / 2) if upright else (u + w / 2, v + h / 2)
    dots, found = sorted(np.flatnonzero(usable & round_dot), key=lambda i: along[i]), []
    while dots:
        run = [dots.pop(0)]
        for i in dots:
            last, step = run[-1], along[i] - along[run[-1]]
            if (near <= step <= far and abs(across[i] - across[last]) <= aside + .5 and abs(big[i] - big[last]) <= aside + 1
                    and (len(run) < 2 or abs(step - along[last] + along[run[-2]]) <= uneven + .5)):
                run.append(i)
        if len(run) < 3:
            continue
        dots = [i for i in dots if i not in run]
        side = int(_ELLIPSIS_SIDE[0] * em) + 1
        a, b = (side, 0) if upright else (0, side)
        around = np.s_[max(0, v[run].min() - b):(v + h)[run].max() + b, max(0, u[run].min() - a):(u + w)[run].max() + a]
        own = np.isin(labels[around], run)
        if read[run].any() and ((gray[around] <= _LINE_INK) & ~own).sum() <= _ELLIPSIS_SIDE[1] * own.sum():
            found.extend(run)
    return found


def _attached_dash(labels, label, light, span, em, upright):
    """글자와 한 덩어리로 붙은 줄표 — 덩어리(label)에서 글 상자(span: 글줄 방향의 두 끝) 밖으로 나간 부분이 한쪽으로만 뻗은 곧은
    막대이고 둘레가 밝으면 그 부분(bool, labels 크기), 아니면 None. 글자를 지우는 자리와 틈이 나지 않게 상자 안으로 조금 겹친다."""
    piece = labels == label
    along = piece if upright else piece.T
    along[span[0]:span[1]] = False   # 상자 안은 글자로 이미 지운다
    rows, cols = np.nonzero(along)
    if not len(rows) or rows.min() < span[0] and rows.max() >= span[1]:
        return None
    wide, long = np.ptp(cols) + 1, np.ptp(rows) + 1
    if (wide > _LINE_BAR[0] * em or not _LINE_BAR[1] * em <= long <= _LINE_BAR[2] * em
            or len(rows) < _LINE_SOLID * wide * long):
        return None
    bar = piece.astype(np.uint8)
    rim = (cv2.dilate(bar, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(bar, np.ones((3, 3), np.uint8)) == 0)
    (rim if upright else rim.T)[span[0]:span[1]] = False
    if light[rim].mean() < _LINE_RIM[1]:
        return None
    dash = labels == label
    (dash if upright else dash.T)[span[0] + _GLYPH_DILATE_PX:max(0, span[1] - _GLYPH_DILATE_PX)] = False
    return dash


def _labels_under(labels, boxes, left, top):
    """boxes(쪽 좌표)에 걸친 조각의 번호들 — labels의 왼쪽 위가 (left, top)이다."""
    found = [np.unique(labels[max(0, int(t) - top):max(0, int(d) - top), max(0, int(a) - left):max(0, int(c) - left)])
             for a, t, c, d in boxes]
    return np.concatenate(found) if found else np.zeros(0, int)


def _strokes_on_line(image, element, box, glyph, others, over_art=False):
    """글줄 위에 놓였는데 모델이 놓쳤거나 글 상자(box)가 자른 획 — (칸 (x1, y1, x2, y2), 획 bool). 없으면 None.

    모델이 글자로 본 획(glyph — box 크기)에서 시작해, 둘레가 밝아 그림과 떨어져 있고 한 글자나 줄표만 한 획을 같은 줄에서
    가까운 것부터 차례로 잇는다. 상자 밖으로는 상자가 자른 글자의 나머지와 줄표만 본다 — 글자와 한 덩어리로 붙은 줄표는 상자
    밖의 부분만 더한다 (_attached_dash). 그림 위에 얹은 글(over_art)은 글줄 방향으로만 상자 밖을 본다 — 옆으로 나간 획은 곁의
    그림이다. 다른 글의 상자(others)에 걸친 획은 잇지 않는다."""
    em = _source_size(element)
    if glyph is None or not em or em < 5 or (element.look or {}).get("polarity") == "light":
        return None
    x, y, r, b = box
    upright = b - y >= r - x
    along, aside = int((_LINE_BAR[2] + 1) * em), int(_LINE_LETTER * em)
    window = _clip_coords_to_image(image, (x - aside, y - along, r + aside, b + along) if upright
                                   else (x - along, y - aside, r + along, b + aside))
    if window is None:
        return None
    left, top, right, bottom = window
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    light = gray >= _PAPER_LIGHT
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~light).astype(np.uint8), connectivity=8)
    own = labels[y - top:b - top, x - left:r - left]
    inside, seen = (np.bincount(own[area], minlength=count) for area in (own > 0, glyph & (own > 0)))
    u, v, w, h, area = stats.T
    ends = ((u, u + w), (v, v + h))
    if not upright:
        ends = ends[::-1]
    (low, high), (start, end) = ends   # 글줄을 가로지르는 쪽과 글줄 방향의 두 끝
    wide, long = high - low, end - start
    read = (inside > 0) & (seen >= _LINE_READ * inside)
    whole = (((u > 0) | (left == 0)) & ((v > 0) | (top == 0)) & ((u + w < right - left) | (right == image.shape[1]))
             & ((v + h < bottom - top) | (bottom == image.shape[0])))
    held = (u >= x - left - 1) & (v >= y - top - 1) & (u + w <= r - left + 1) & (v + h <= b - top + 1)   # 상자 안에 든 덩어리
    letter = (wide <= _LINE_LETTER * em) & (long <= _LINE_LETTER * em)
    bar = (wide <= _LINE_BAR[0] * em) & (long >= _LINE_BAR[1] * em) & (long <= _LINE_BAR[2] * em)
    # 창이나 쪽의 끝에 닿은 긴 획은 배경의 선이다
    bar &= (area >= _LINE_SOLID * w * h) & (start > 0) & (end < (bottom - top if upright else right - left))
    # 상자 안에서 놓친 획, 상자가 끝을 자른 글자, 상자 밖으로 뻗은 줄표만 — 상자 밖의 다른 먹은 옮기지 않는 글이거나 그림이다
    near, far = (x - left, r - left) if upright else (y - top, b - top)
    cut = read & (inside >= _LINE_INSIDE * area)
    if over_art:
        cut &= (low >= near - 1) & (high <= far + 1)
    missed = (letter & (held | cut) | bar) & (~read | (inside < area)) & whole & (area >= _PAPER_DOT_AREA)
    missed[0] = read[0] = False
    dots = []
    if over_art and _ELLIPSIS.search(element.original_text or ""):
        # 점 하나만 놓쳐도 그 자리에서 줄이 끊기므로 말줄임표의 점은 통째로 잇고, 뒤따르는 부호의 작은 점까지 이어 간다
        free = held & whole
        free[_labels_under(labels, others, left, top)] = free[0] = False
        dots = _ellipsis_dots(gray, labels, stats, free, read, upright, em)
        if dots:
            missed |= free & ~read & letter & (np.minimum(w, h) >= max(2, _ELLIPSIS_DOT[0] * em))
    # 글자 한 자의 폭 안에서 상자 밖으로 길게 나간 덩어리 — 줄표가 붙은 글자
    dashed = read & whole & ~missed & (wide <= _LINE_LETTER * em) & (long >= _LINE_BAR[1] * em)
    if not read.any() or not (missed | dashed).any():
        return None
    over = _labels_under(labels, others, left, top)
    missed[over] = dashed[over] = False
    ink = labels > 0
    half = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    letters = read[labels] & ink
    letters[:max(0, y - top)] = letters[max(0, b - top):] = False
    letters[:, :max(0, x - left)] = letters[:, max(0, r - left):] = False
    stroke = np.percentile(half[letters], 90)
    waiting = []
    for label in np.flatnonzero(missed):
        around = np.s_[max(0, v[label] - 4):v[label] + h[label] + 4, max(0, u[label] - 4):u[label] + w[label] + 4]
        own = labels[around] == label
        piece = own.astype(np.uint8)
        rim = (cv2.dilate(piece, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(piece, np.ones((3, 3), np.uint8)) == 0)
        strict = not held[label] or area[label] < _PAPER_DOT_AREA
        if (light[around][rim].mean() >= _LINE_RIM[int(strict)] and half[around][own].max() >= _LINE_STROKE * stroke
                and np.median(gray[around][own]) <= _LINE_INK):
            waiting.append(label)
    found = [label for label in waiting if read[label] and letter[label]]   # 상자가 자른 글자
    found.extend(label for label in dots if not read[label])
    waiting = [label for label in waiting if label not in found and label not in dots]
    linked = [*np.flatnonzero(read & (np.maximum(w, h) >= _LINE_SEED * em)), *dots]
    while linked and waiting:
        at = linked.pop()
        for label in [label for label in waiting if label != at]:
            gap = max(start[at], start[label]) - min(end[at], end[label])
            off = abs(low[at] + high[at] - low[label] - high[label]) / 2
            if max(off, gap) <= _LINE_GAP * em:
                waiting.remove(label)
                linked.append(label)
                found.append(label)
    strokes = np.isin(labels, found)
    a, t, c, d = (int(round(v)) for v in element.text_box[:4])
    span = (max(0, t - top), max(0, d - top)) if upright else (max(0, a - left), max(0, c - left))
    for label in np.flatnonzero(dashed):
        dash = _attached_dash(labels, label, light, span, em, upright)
        if dash is not None and half[dash].max() >= _LINE_STROKE * stroke and np.median(gray[dash]) <= _LINE_INK:
            strokes |= dash
    return (window, strokes) if strokes.any() else None


def _with_strokes(glyph, box, strokes):
    """글자 모양(box 크기)에 글줄에서 찾은 획(_strokes_on_line)을 더한다."""
    if strokes is None:
        return glyph
    (left, top, _, _), found = strokes
    x, y, r, b = box
    return glyph | found[y - top:b - top, x - left:r - left]


def _erase_strokes(image, mask, pieces, others, fill=None, paper=None):
    """글줄에서 찾은 획들 [(칸, 획)]을 둘레의 번짐까지 지울 곳에 더하고, 더한 자리의 상자들을 돌려준다.

    이미 칠할 곳(fill)에 든 획과 다른 글의 상자(others)에 걸친 획은 그대로 두고, 번짐도 그 자리로는 넓히지 않는다. paper(글을
    칠할 곳과 종이색)를 주면 둘레가 그 종이색인 획은 지울 곳 대신 칠할 곳에 더한다 — 빈 종이에서 지우기 모델은 곁의 테두리에
    이어지는 선을 새로 그린다."""
    added, pad = [], _GLYPH_DILATE_PX
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
    for (left, top, right, bottom), strokes in pieces:
        roi = np.s_[top:bottom, left:right]
        held = np.zeros(strokes.shape, bool) if fill is None else fill[0][roi].copy()
        labels = cv2.connectedComponents(strokes.astype(np.uint8), connectivity=8)[1]
        light = cv2.cvtColor(image[roi], cv2.COLOR_RGB2GRAY) >= _DASH_DARK
        missed = np.setdiff1d(labels[~held], [0])
        for a, t, c, d in others:
            other = np.s_[max(0, int(t) - top):max(0, int(d) - top), max(0, int(a) - left):max(0, int(c) - left)]
            missed, held[other] = np.setdiff1d(missed, labels[other]), True
        for label in missed:
            stroke = labels == label
            near, grown = (cv2.dilate(stroke.astype(np.uint8), kernel) > 0 for kernel in (np.ones((3, 3), np.uint8), disc))
            whole = near | grown & light
            spot = whole & ~held
            ground = image[roi][spot & ~near].astype(np.int16)
            if (paper is not None and len(ground)
                    and (np.abs(ground - paper[1].astype(np.int16)).max(axis=1) <= _PAPER_TONE_GAP).mean() >= _LINE_RIM[1]):
                paper[0][roi] |= spot
            else:
                mask[roi][spot] = 255
            rows, cols = np.nonzero(whole)
            added.append(_clip_coords_to_image(image, (left + cols.min(), top + rows.min(),
                                                       left + cols.max() + 1, top + rows.max() + 1)))
    return added


def _widen(boxes, slot, areas):
    """상자 목록 boxes의 slot번째를 areas까지 덮게 넓힌다."""
    corners = np.array([boxes[slot], *areas])
    boxes[slot] = [*corners[:, :2].min(axis=0).tolist(), *corners[:, 2:].max(axis=0).tolist()]


def _spilled_paper_fill(crop, mask_crop, paper, color, absorbed=None, letters_only=False):
    """흰 바탕 윤곽 안의 글자 상자에서 칠할 픽셀(bool)을 돌려준다. 종이색(color)으로 칠하기 어려운 곳이면 None.

    윤곽 밖은 글자만 남기고 지울 곳에서 뺀다(mask_crop을 고친다). 글자 상자가 윤곽 밖으로 삐져나오지 않은 말풍선에서는
    글자 상자 밖으로 이어지는 먹(_ink_running_out)을 지울 곳과 칠할 곳에서 빼고 — 그 가운데 가는 선은 섞인 먹으로 세지도
    않는다 — 글자 상자 곁에서 주워 지울 곳에 더한 조각(absorbed — 크롭 크기 bool)은 윤곽 안이면 함께 칠한다.
    윤곽 안에 든 종이가 아닌 곳(_paper_tone — 옅은 톤, 점 톤, 회색 글씨, 점선 테두리 밖의 바탕)은 칠하지 않고 그 자리의
    글자만 지운다 — 종이색으로 덮으면 톤 한가운데에 네모난 자국이 난다. letters_only=True면 종이가 고르지 않아 칠할 수 없을 때
    포기하지 않고 글자와 그 둘레의 번짐만 지울 곳에 남긴다 — 상자째 지우면 종이와 테두리까지 사라진다."""
    own, hull, text = paper.own, paper.hull, paper.text
    mask = mask_crop > 0
    spilled = np.count_nonzero(own & mask & ~hull) >= _PAPER_SPILL_MIN
    within = hull & own
    near_text = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    stray = within & ~paper.light & ~near_text
    kept, lines = (None, None) if spilled else _ink_running_out(paper, stray, mask)
    mixed = stray if lines is None else stray & ~lines
    if np.count_nonzero(mixed) > _PAPER_MAX_STRAY * np.count_nonzero(within):
        return None  # 흰 바탕에 글자가 아닌 먹이 섞였다
    fill = within & mask
    tone = _paper_tone(crop, paper, color, near_text)
    if tone is not None:
        fill &= ~tone
    if kept is not None:
        fill &= ~kept
    if not spilled and absorbed is not None:
        fill |= absorbed & hull & mask
    text_out = cv2.dilate((text & ~hull).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    deep = cv2.erode(paper.interior, np.ones((5, 5), np.uint8)) > 0  # 글자·테두리 가장자리의 흐린 화소를 뺀 종이
    size = 2 * _PAPER_SEAM_PX + 1
    seam = (cv2.dilate(fill.astype(np.uint8), np.ones((size, size), np.uint8)) > 0) & deep & ~mask
    if np.count_nonzero(seam) >= _PAPER_SEAM_MIN:
        gap = np.abs(crop[seam].astype(np.int16) - color.astype(np.int16)).max(axis=1)
        if (gap <= _PAPER_SEAM_GAP).mean() < _PAPER_SEAM_SHARE:
            if not letters_only:
                return None  # 고르지 않은 종이 — 한 가지 색으로 칠하면 자국이 난다
            size = 2 * _GLYPH_DILATE_PX + 1
            letters = cv2.dilate(text.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
            mask_crop[own & ~(letters & hull | text_out)] = 0
            return np.zeros_like(fill)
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
_GROUND_MIN_LIGHT = 0.5  # 말풍선 상자에서 글자 상자 밖 화소 가운데 흰 화소가 이 비율 이상이어야 밝은 바탕


def _light_ground(image_rgb, text_box, bubble_box):
    """말풍선 상자에서 글자 상자 밖의 바탕이 밝은가 — 볼 화소가 없으면 밝다고 본다."""
    crop_box = _bubble_crop_box(image_rgb, bubble_box)
    if crop_box is None:
        return True
    bx1, by1, bx2, by2 = crop_box
    gray = cv2.cvtColor(image_rgb[by1:by2, bx1:bx2], cv2.COLOR_RGB2GRAY)
    outside = np.ones(gray.shape, dtype=bool)
    tx1, ty1 = max(0, int(text_box[0]) - bx1), max(0, int(text_box[1]) - by1)
    tx2, ty2 = int(np.ceil(text_box[2])) - bx1, int(np.ceil(text_box[3])) - by1
    outside[ty1:max(ty1, ty2), tx1:max(tx1, tx2)] = False
    return not outside.any() or (gray[outside] >= _PAPER_LIGHT).mean() >= _GROUND_MIN_LIGHT


_LINE_PX = 2               # 흰 바탕 바로 밖, 말풍선 선이 놓이는 띠의 폭
_LINE_BEYOND_FROM = 8      # 선 너머 띠가 시작하는 거리
_LINE_BEYOND_PX = 5        # 선 너머 띠의 폭
_LINE_DARK = 80            # 이 밝기 밑 = 검은 화소
_LINE_MIN_DARK = 0.7       # 선 자리 띠의 검은 화소가 이 비율 이상이어야 말풍선 선
_LINE_BEYOND_MAX_DARK = 0.3  # 선 너머 띠의 검은 화소가 이 비율 밑이어야 한다 (검은 바탕에 바로 놓인 흰 테두리가 아님)


def _lined_paper(image_rgb, text_box, bubble_box):
    """글자 밑 흰 바탕이 가는 검은 선으로 닫혀 있고 그 선 너머는 검지 않은가 — 어두운 그림 위에 놓인 작은 흰 말풍선."""
    paper = _bubble_paper(image_rgb, text_box, bubble_box)
    if paper is None or not _paper_closed(paper.interior):
        return False
    bx1, by1, bx2, by2 = paper.crop_box
    reach = _LINE_BEYOND_FROM + _LINE_BEYOND_PX
    img_h, img_w = image_rgb.shape[:2]
    wx1, wy1, wx2, wy2 = max(0, bx1 - reach), max(0, by1 - reach), min(img_w, bx2 + reach), min(img_h, by2 + reach)
    gray = cv2.cvtColor(image_rgb[wy1:wy2, wx1:wx2], cv2.COLOR_RGB2GRAY)
    hull = np.zeros(gray.shape, dtype=np.uint8)
    hull[by1 - wy1:by2 - wy1, bx1 - wx1:bx2 - wx1] = paper.hull

    def grown(px):
        return cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0

    line = grown(_LINE_PX) & (hull == 0)
    beyond = grown(reach) & ~grown(_LINE_BEYOND_FROM)
    if not line.any() or not beyond.any():
        return False
    dark = gray < _LINE_DARK
    return dark[line].mean() >= _LINE_MIN_DARK and dark[beyond].mean() < _LINE_BEYOND_MAX_DARK


_FLAT_CHANGED = 12       # 원본과 이만큼 넘게 달라진 화소 = 모델이 바꾼 화소
_FLAT_MIN_AREA = 20      # 이보다 작은 덩어리는 두고 본다
_FLAT_RING_PX = 4        # 덩어리 둘레로 볼 띠의 폭
_FLAT_MIN_RING = 30      # 둘레 화소가 이보다 적으면 판단하지 않는다
_FLAT_LIGHT = 225        # 이 밝기 이상 = 흰 종이
_FLAT_DARK = 40          # 이 밝기 이하 = 먹칠
_FLAT_SHARE = 0.985      # 둘레 화소 가운데 이 비율 이상이 한쪽이어야 한다


def _flat_changes(image_rgb, inpainted_rgb, mask):
    """지우기 마스크 안의 바뀐 화소만 이어 붙이고 이진 결과를 남긴다."""
    active = (mask > 0).astype(np.uint8)
    # inRange는 양끝을 포함한다. 뒤집으면 어느 RGB 채널이든 절대 차가 문턱을 넘은 화소만 남는다.
    within = cv2.inRange(cv2.absdiff(image_rgb, inpainted_rgb), (0, 0, 0), (_FLAT_CHANGED,) * 3)
    return cv2.morphologyEx(~within & active, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & active


def _frame_top_pixels(image, active):
    """양쪽 세로 테로 이어지고 안팎에 흰 틈이 있는 윗선의 먹만 고른다."""
    keep = np.zeros(active.shape, bool)
    pad = _FLAT_RING_PX
    local_keep = keep
    if (type(image) is np.ndarray and type(active) is np.ndarray
            and image.dtype == np.uint8 and active.dtype == np.bool_
            and image.ndim == 3 and image.shape[2] == 3 and image.shape[:2] == active.shape
            and active.size):
        _, first, width, rows = cv2.boundingRect(active.view(np.uint8))
        if not rows:
            return keep
        # 먹선은 좌우 끝이 필요해 가로는 자르지 않는다. 위·아래는 실제 비교가 닿는 최대 깊이만 남긴다.
        ys = slice(max(0, first - pad), min(len(active), first + rows + max(pad, width)))
        image, active, local_keep = image[ys], active[ys], keep[ys]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ink = gray < 128
    for y in np.flatnonzero((ink & active).any(axis=1)):
        edges = np.flatnonzero(np.diff(ink[y], prepend=False, append=False))
        for left, right in edges.reshape(-1, 2):
            width = right - left
            if width <= 2 * pad or left == 0 or right == gray.shape[1]:
                continue
            covered = active[y, left:right]
            if covered.dtype == np.bool_:
                # 한쪽 끝에만 닿아야 한다. 반대 끝에서 만나는 첫 화소가 기존 가려진 폭을 정한다.
                first, last = covered[0], covered[-1]
                if first == last:
                    continue
                depth = width - int(np.argmax(covered[::-1] if first else covered))
            else:
                hit = np.flatnonzero(covered)
                if not hit.size or (hit[0] != 0 and hit[-1] != width - 1):
                    continue
                depth = hit[-1] - hit[0] + 1
            # 가려진 폭보다 긴 반대편 가로선과 두 세로선을 확인한다.
            if depth * 2 >= width or y < pad or y + max(depth, pad) >= len(gray):
                continue
            if not (gray[y-pad:y, left:right] >= _FLAT_LIGHT).all(axis=1).any():
                continue
            if not (gray[y+1:y+pad+1, left+pad:right-pad] >= _FLAT_LIGHT).all(axis=1).any():
                continue
            sides = gray[y:y+depth+1, left:right] < _PAPER_LIGHT
            anchors = sides.all(axis=0) & ~active[y+depth, left:right]
            if anchors[:pad].any() and anchors[-pad:].any():
                local_keep[y, left:right] = True
    # 쓰는 범위 안에서만 기존 마스크와 교차한다. 반환하는 keep의 크기와 자료형은 항상 원래와 같다.
    if local_keep is keep:
        return keep & active
    local_keep &= active
    return keep


def _flatten_plain_spots(image_rgb, inpainted_rgb, full_page_mask):
    """한 가지 색 바탕에 둘러싸인 지운 자리를 그 색으로 고르게 칠한다 (inpainted_rgb를 고친다). 칠한 덩어리 수를 돌려준다."""
    # 최종 마스크 안에 각 덩어리가 든다. 둘레와 닫기 연산의 여유까지 남긴다.
    pad = _FLAT_RING_PX + 1
    if full_page_mask.dtype != np.uint8:
        full_page_mask = (full_page_mask > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(full_page_mask)
    if not w or not h:
        return 0
    roi = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    original = image_rgb
    protected = None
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
        if np.count_nonzero(ring) < _FLAT_MIN_RING:
            continue
        values = gray[y1:y2, x1:x2][ring]
        if (values >= _FLAT_LIGHT).mean() >= _FLAT_SHARE or (values <= _FLAT_DARK).mean() >= _FLAT_SHARE:
            if protected is None:
                protected = _frame_top_pixels(original, full_page_mask > 0)[roi]
                protected &= cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2GRAY) < 128
            piece &= ~protected[y1:y2, x1:x2]
            if not piece.any():
                continue
            inpainted_rgb[y1:y2, x1:x2][piece] = np.median(image_rgb[y1:y2, x1:x2][ring], axis=0).astype(np.uint8)
            filled += 1
    return filled


def _glyph_masks(text_mask_model, image_rgb, boxes):
    """박스마다 넓히기 전 글자 모양 마스크(bool). 모델이 없으면 None들.

    모델은 조각 바깥을 검정으로 보아 쪽 끝에 닿은 글자를 놓친다. 그런 조각은 쪽 바깥을 비춰 덧대 한 번 더 보고,
    덧댄 폭만큼의 가장자리에서 찾은 글자만 더한다."""
    if text_mask_model is None or not boxes:
        return [None] * len(boxes)
    height, width = image_rgb.shape[:2]
    crops = [image_rgb[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
    mirrored, sides = [], []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        tall, wide = (min(int(config.INPAINT_CONTEXT_PADDING), size - 1) for size in crops[index].shape[:2])
        top, bottom = tall * (y1 <= 0), tall * (y2 >= height)
        left, right = wide * (x1 <= 0), wide * (x2 >= width)
        if top or bottom or left or right:
            mirrored.append(cv2.copyMakeBorder(crops[index], top, bottom, left, right, cv2.BORDER_REFLECT_101))
            sides.append((index, top, bottom, left, right))
    found = text_mask_model(crops + mirrored)
    if not mirrored:
        return found

    def merge(masks):
        glyphs = list(masks[:len(crops)])
        for (index, top, bottom, left, right), mask in zip(sides, masks[len(crops):]):
            rows, columns = glyphs[index].shape
            edge = np.ones((rows, columns), bool)
            edge[top:rows - bottom, left:columns - right] = False
            glyphs[index] = glyphs[index] | (edge & mask[top:top + rows, left:left + columns])
        return glyphs

    return (lambda: merge(found())) if callable(found) else merge(found)


# 사용자가 직접 그린 자리는 글자에 바짝 붙어 있어, 그 안만 보면 가장자리에 걸린 글자를 놓친다. 둘레를 짧은 변의 이 배만큼 넓혀 한 번 더 본다
_ADDED_VIEW_MARGIN = 0.25


def _with_wider_view(text_mask_model, image_rgb, entries, glyphs):
    """직접 넣은 글의 글자 모양에 둘레까지 넓혀 본 모양을 더한다. 다른 글은 그대로 둔다."""
    added = [index for index, (element, _) in enumerate(entries) if element.user_added and glyphs[index] is not None]
    if not added:
        return glyphs
    glyphs = list(glyphs)
    views = []
    for index in added:
        x1, y1, x2, y2 = entries[index][1]
        margin = round(_ADDED_VIEW_MARGIN * min(x2 - x1, y2 - y1))
        views.append([int(v) for v in _clip_coords_to_image(image_rgb, [x1 - margin, y1 - margin, x2 + margin, y2 + margin])])
    for index, (left, top, _, _), wide in zip(added, views, _glyph_masks(text_mask_model, image_rgb, views)):
        x1, y1, x2, y2 = entries[index][1]
        glyphs[index] = glyphs[index] | wide[y1 - top:y2 - top, x1 - left:x2 - left]
    return glyphs


_CELL_FILL = 0.8    # 흰 덩어리가 제 상자를 이만큼 채우면 반듯한 네모로 본다
_CELL_SPECK = 0.02  # 흰 곳 전체의 이 몫보다 작은 덩어리는 티로 본다
_CELL_GAP = 2       # 칸 사이와 둘레의 검은 줄이 칸의 이 배보다 두꺼우면 획이 아니라 판의 바탕이다


def _only_blank_cells(white):
    """흰 곳이 가로세로로 줄 맞춘 네모 칸뿐이면 참 — 판에 적힌 글이 아니라 네모난 한자의 획 사이 빈칸이다."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=4)
    cells = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= _CELL_SPECK * white.sum()]
    if not len(cells) or (cells[:, 4] < _CELL_FILL * cells[:, 2] * cells[:, 3]).any():
        return False
    grid = np.zeros_like(white)
    for x, y, w, h, _ in cells:
        grid[y:y + h, x:x + w] = True
    places = 1
    for line in (grid.any(axis=0), grid.any(axis=1)):
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        strokes, sides = np.diff(np.r_[0, edges, len(line)])[::2], np.diff(edges)[::2]
        if strokes.max() > _CELL_GAP * sides.min():
            return False
        places *= len(sides)
    return places == len(cells)


def _restore_plate(source, result, active, glyph, text):
    """판의 외곽과 면이 확실할 때 모델이 바꾼 안쪽만 판 색으로 메운다."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours((gray < 145).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 16:
            continue
        # 글과 한 상자로 읽힌 작은 반전 번호판 또는 흰 글을 감싼 긴 검정 이름판.
        area = cv2.contourArea(contour)
        rectangle = (any(c.isdecimal() for c in text) and area >= .97 * (w - 1) * (h - 1) and 0 < x and 0 < y
                     and x + w < gray.shape[1] and y + h < gray.shape[0])
        banner = (w >= 2 * h and area > .55 * gray.size and area > .65 * w * h)
        if not (rectangle or banner):
            continue
        plate = cv2.drawContours(np.zeros_like(gray), [contour], 0, 1, -1)
        inside = plate > 0
        if glyph[inside].mean() < .65 or active[inside].mean() < .9:
            continue
        # 바깥으로 열린 흰 틈이나 외곽에 걸친 무늬는 글로 보지 않는다.
        core = cv2.erode(plate, np.ones((5, 5), np.uint8)) > 0
        bright = inside & (gray >= 210)
        if not .05 <= bright.sum() / inside.sum() <= .46 or (bright & ~core).sum() > .02 * bright.sum():
            continue
        paper = inside & (gray < 145)
        color = _paper_median(source, paper)
        error = np.abs(source[paper].astype(np.int16) - color).max(axis=1)
        if (error <= 24).mean() < .85 or glyph[bright].mean() < .85:
            continue
        if _only_blank_cells((inside & ~paper)[y:y + h, x:x + w]):
            continue
        if banner and not rectangle:
            # 이름판 아래쪽에 따로 돌출한 작은 후리가나 테는 되살리지 않는다.
            width = max(3, h // 4)
            main = cv2.morphologyEx(plate, cv2.MORPH_OPEN, np.ones((1, width | 1), np.uint8))
            inside[y + h // 2:, x + width:x + w - width] &= main[y + h // 2:, x + width:x + w - width] > 0
        result[active & inside] = color


def _restore_tone_plate(source, result, active, glyph):
    """양쪽 끝이 닫힌 가로 회색 판. 가는 테와 판 밖은 원고대로 두고 속의 글을 없앤다."""
    h, w = active.shape
    if h < 16 or w < 3 * h:
        return
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    tone = (cv2.medianBlur(gray, 3) < 210).astype(np.uint8)
    tone = cv2.morphologyEx(tone, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(tone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if x < 1 or y < 1 or x + cw >= w or y + ch >= h or cw < .8 * w or ch < .6 * h:
            continue
        poly = cv2.approxPolyDP(contour, .015 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or cv2.contourArea(contour) < .95 * cv2.contourArea(cv2.convexHull(contour)):
            continue
        shape = cv2.fillConvexPoly(np.zeros_like(gray), poly, 1)
        inner = cv2.erode(shape, np.ones((5, 5), np.uint8)) > 0
        if not inner.any() or glyph[inner].mean() < .7 or active[inner].mean() < .9:
            continue
        rim = (shape > 0) & ~inner
        if (gray[rim] < 210).mean() < .9 or (gray[rim] < 100).mean() < .15:
            continue
        sample = inner & (gray >= 100) & (gray <= 210)
        if sample.sum() < .5 * inner.sum() or (gray[inner] > 220).mean() < .05:
            continue
        result[active] = source[active]
        result[inner & active] = _paper_median(source, sample)


_PLATE_LOST_GAP = 40      # 판의 바탕이 이만큼 넘게 달라지면 사라진 화소로 본다
_PLATE_LOST_SHARE = 0.05  # 바탕에서 사라진 화소가 이 몫을 넘으면 판을 되돌린다


def _restore_lost_plate(page, result, mask, element, box, glyph, others):
    """글을 담은 판이 글자와 함께 사라졌으면 원고대로 되돌리고 속의 글자만 판 색으로 메운다.

    others는 같은 쪽 다른 글의 (상자, 글자 모양) — 그 글자가 지워진 자리는 되돌리지 않는다.
    """
    found = plate_under_text(page.image_rgb, box, glyph, _source_size(element))
    if found is None:
        return
    (left, top), ground, letters, unsure, color = found
    roi = np.s_[top:top + ground.shape[0], left:left + ground.shape[1]]
    source, erased, active = page.image_rgb[roi], result[roi], mask[roi] > 0
    inner = cv2.erode(ground.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    changed = np.abs(erased.astype(np.int16) - source).max(axis=2) > _PLATE_LOST_GAP
    if not inner.any() or changed[inner].mean() < _PLATE_LOST_SHARE:
        return
    taken = np.zeros(mask.shape, np.uint8)
    for (x1, y1, x2, y2), other in others:
        taken[y1:y2, x1:x2] |= 1 if other is None else other.astype(np.uint8)
    x1, y1, x2, y2 = box
    own = np.zeros(mask.shape, np.uint8)
    own[y1:y2, x1:x2] = glyph
    spread = np.ones((2 * _GLYPH_DILATE_PX + 1,) * 2, np.uint8)  # 지울 때 넓힌 폭
    beside = (cv2.dilate(own[roi], spread) > 0) & (cv2.dilate(taken[roi], spread) == 0)
    rim = cv2.dilate((ground | letters).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    back = active & ~letters & ~unsure & (rim | beside)
    erased[back] = source[back]
    erased[active & letters] = color.astype(np.uint8)


def _clear_plate_bleed(page, result, active):
    # 기울어진 흰 판의 지우기 마스크 안에서 새로 번진 먹만 걷어 낸다.
    gray = None
    for element in page.freeform_texts:
        if (not element.translated_text or element.look_chosen or element.line_box
                or abs(element.angle) <= config.MIN_ROTATION_ANGLE):
            continue
        if gray is None:
            gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
        frame = find_frame(gray, element.text_box, _source_size(element), element.angle)
        if not frame:
            continue
        x, y, r, b = frame.rect
        if any(x < u and l < r and y < v and t < b for l, t, u, v in
               [*page.untouched_boxes, *page.label_boxes]):
            continue
        roi = np.s_[y:b, x:r]
        mask = frame.interior[0]
        if not mask.any():
            continue
        hull = cv2.convexHull(cv2.findNonZero(mask))
        plate = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1).astype(bool)
        erased = gray[roi]
        if np.mean(erased[plate] >= 240) < 0.7:
            continue
        source = cv2.cvtColor(page.image_rgb[roi], cv2.COLOR_RGB2GRAY)
        changed = plate & (active[roi] > 0) & (erased < 160) & (source >= 235)
        if changed.sum() < 0.04 * plate.sum():
            continue
        # 원래 두꺼운 먹과 테두리는 남기고 잔글씨 폭 이내의 흰 종이만 복구한다.
        paper = cv2.morphologyEx(source, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        left, top, right, bottom = map(int, element.text_box[:4])
        clear = plate & (active[roi] > 0) & (paper >= 235) & (erased < 245)
        clear[:, :max(0, left-x)] = False
        clear[:, right-x:] = False
        clear[:max(0, top-y)] = False
        clear[bottom-y:] = False
        result[roi][clear] = 255
        erased[clear] = 255


def _restore_slanted_rule(source, result, active, glyph):
    """사각 마스크를 가로질러 서로 다른 두 변에 닿는 가는 판선만 복구한다."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    _, ids, stats, _ = cv2.connectedComponentsWithStats((gray < 200).astype(np.uint8))
    for i, (x, y, cw, ch, area) in enumerate(stats):
        if (not i or max(cw, ch) < .75 * max(w, h) or min(cw, ch) < 5
                or area > 3 * max(cw, ch) or min(x, w - x - cw) or min(y, h - y - ch)):
            continue
        part = ids == i
        if glyph[part].any() or not active[part].all():
            continue
        yy, xx = np.where(part)
        if abs(np.corrcoef(yy, xx)[0, 1]) < .99:
            continue
        edge = cv2.dilate(part.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        keep = edge & ~glyph & active & (part | (gray >= 200))
        result[keep] = source[keep]


def _restore_banner_mark(source, result, active):
    """세로 검정 띠의 머리 장식. 단색 구분선 위에 겹테와 독립된 그림이 모두 있어야 한다."""
    h, w = active.shape
    if h < 4 * w or w < 32:
        return
    ink = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY) < 145
    if ink.mean() < .4 or not active.any():
        return
    # 양쪽 판선이 이어지는 검은 띠만 본다.
    sides = np.flatnonzero(ink.mean(axis=0) > .85)
    if len(sides) < 2 or sides[-1] - sides[0] < .65 * w:
        return
    runs = np.flatnonzero(np.diff(np.pad(ink.mean(axis=1) > .8, 1))).reshape(-1, 2)
    for start, end in runs:
        if not .6 * w <= start <= 1.3 * w or end - start < .08 * w:
            continue
        head = ink[:start]
        _, _, stats, _ = cv2.connectedComponentsWithStats(head.astype(np.uint8))
        islands = [(x, y, cw, ch) for x, y, cw, ch, area in stats[1:]
                   if .3 * w < cw < .7 * w and .2 * w < ch < .6 * w
                   and y + ch < start and area > .05 * w * w]
        if not islands or (head[:, 1:] != head[:, :-1]).sum(axis=1).max() < 14:
            continue
        # 구분선보다 앞쪽의 겹 가로선과 세로선이 한 모서리에서 만난다.
        length = max(5, w // 5)
        corner = head[:start // 2, :w // 2].astype(np.uint8)
        horiz = cv2.morphologyEx(corner, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        vert = cv2.morphologyEx(corner, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
        if cv2.connectedComponents(horiz & vert)[0] < 3:
            continue
        stop = (start + end) // 2
        result[:stop][active[:stop]] = source[:stop][active[:stop]]
        return


def _restore_pins(page, bubble, glyph, box, result, direct=None):
    """흰 게시물 네 귀의 같은 크기 고정점과 그 곁에서 시작하는 가는 선을 복구한다."""
    bounds = _clip_coords_to_image(result, bubble.bubble_box)
    if bounds is None:
        return
    x, y, r, b = bounds
    src = page.image_rgb[y:b, x:r]
    h, w = src.shape[:2]
    if min(w, h) < 60 or max(w, h) > 2 * min(w, h):
        return
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    if (gray > 225).mean() < .65:
        return
    _, ids, stats, centers = cv2.connectedComponentsWithStats((gray < 145).astype(np.uint8))
    corners = {}
    for i, (u, v, cw, ch, area) in enumerate(stats):
        if (not i or min(cw, ch) < 4 or min(cw, ch) < .7 * max(cw, ch)
                or max(cw, ch) > .07 * min(w, h) or area < .35 * cw * ch):
            continue
        cx, cy = centers[i]
        if min(cx, w - cx) < .1 * w and min(cy, h - cy) < .1 * h:
            corners[cx < w / 2, cy < h / 2] = i
    if len(corners) != 4:
        return
    pins = list(corners.values())
    sizes = stats[pins, 2:4]
    if sizes.min() < .65 * sizes.max():
        return
    keep = np.isin(ids, pins)
    for i, (u, v, cw, ch, area) in enumerate(stats):
        if not i or max(cw, ch) < .2 * min(w, h) or area > 4 * max(cw, ch):
            continue
        yy, xx = np.where(ids == i)
        if not any(np.min((xx - a) ** 2 + (yy - c) ** 2) < (3 * sizes.max()) ** 2
                   for a, c in centers[pins]):
            continue
        if min(cw, ch) > 3 and abs(np.corrcoef(xx, yy)[0, 1]) < .98:
            continue
        l, t, _, _ = box
        gy, gx = yy + y - t, xx + x - l
        valid = (gy >= 0) & (gy < len(glyph)) & (gx >= 0) & (gx < glyph.shape[1])
        if glyph[gy[valid], gx[valid]].sum() <= .1 * area:
            keep[yy, xx] = True
    edge = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    keep |= edge & (gray >= 145)
    if direct is not None:
        keep &= direct[y:b, x:r]
        left, top, right, bottom = box
        x0, y0, x1, y1 = max(x, left), max(y, top), min(r, right), min(b, bottom)
        if x0 < x1 and y0 < y1:
            keep[y0-y:y1-y, x0-x:x1-x] &= ~glyph[y0-top:y1-top, x0-left:x1-left].astype(bool)
    result[y:b, x:r][keep] = src[keep]


def _thin_rim_holds(inside, gray, ink, pieces, rim, glyph):
    """글자 모양에 함께 잡힌 테를 빼면 글이 모두 흰 판(inside) 안에 있고, 그 테가 얇은 선인가."""
    kernel = lambda reach: np.ones((2 * reach + 1,) * 2, np.uint8)
    near = cv2.dilate(inside.astype(np.uint8), kernel(_GLYPH_DILATE_PX)) > 0
    beyond = (cv2.dilate(inside.astype(np.uint8), kernel(_GLYPH_DILATE_PX + 1)) > 0) & ~near
    letters = glyph & (ink > 0) & (pieces != rim)
    return (letters.any() and (letters & ~inside).sum() <= (1 - _PAPER_COVERED) * letters.sum()
            and (glyph & ~near).sum() <= _RIM_STRAY * glyph.sum() and (gray[beyond] < _RIM_DARK).mean() < .5
            and not (inside & (ink > 0) & (pieces != rim) & ~glyph).any())


def _framed_paper_fill(image_rgb, full_page_mask, box, grown, glyph, keep_out):
    """글을 감싼 사각 흰 판이나 작은 말풍선에서 부풀린 마스크와 곁 조각을 안쪽 테에서 끊는다."""
    x1, y1, x2, y2 = box
    pad = 2 * _GLYPH_DILATE_PX
    l, t = max(0, x1 - pad), max(0, y1 - pad)
    crop = image_rgb[t:y2 + pad, l:x2 + pad]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    ink = (gray < _PAPER_LIGHT).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    _, pieces = cv2.connectedComponents(ink)
    letters = np.zeros(gray.shape, bool)
    letters[y1-t:y2-t, x1-l:x2-l] = glyph
    # 먹 테 안쪽의 닫힌 윤곽만 작은 것부터 본다. 겹테는 가장 안쪽 선을 남긴다.
    minimum = _PAPER_COVERED * int(glyph.sum())
    for contour in sorted(contours, key=cv2.contourArea):
        area = cv2.contourArea(contour, oriented=True)
        if area < _RIM_AREA * minimum:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w >= gray.shape[1] or y + h >= gray.shape[0]:
            continue
        hull = cv2.convexHull(contour)
        if area < _PAPER_COVERED * cv2.contourArea(hull):
            continue
        square = len(cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)) == 4
        # 글자의 획이 테에 닿아 파인 곳은 이어 붙이고 윤곽에 포함된 먹 한 화소는 뺀다.
        inside = cv2.fillConvexPoly(np.zeros_like(gray), hull, 1)
        inside = cv2.erode(inside, np.ones((3, 3), np.uint8)) > 0
        if (not square or area < minimum or (inside & letters).sum() < minimum) and not _thin_rim_holds(
                inside, gray, ink, pieces, pieces[contour[0][0][1], contour[0][0][0]], letters):
            continue
        white = inside & (gray >= _FLAT_LIGHT)
        if white.sum() < _PAPER_MIN_LIGHT * inside.sum():
            continue
        # 다른 글이 판 안에 들었으면 손대지 않고, 판 밖에서 걸친 곳은 그 글의 몫으로 둔다.
        others = np.zeros_like(inside)
        for p, q, r, s in keep_out:
            others[max(0, int(q) - t):max(0, int(s) + 1 - t), max(0, int(p) - l):max(0, int(r) + 1 - l)] = True
        if (others & inside).sum() > (1 - _PAPER_COVERED) * inside.sum():
            return None
        a, b, c, d = grown
        mask = full_page_mask[t:t + gray.shape[0], l:l + gray.shape[1]]
        near = cv2.dilate(inside.astype(np.uint8), np.ones((2 * _GLYPH_DILATE_PX + 1,) * 2, np.uint8)) > 0
        own = np.zeros_like(inside)
        own[max(0, b-t):d-t, max(0, a-l):c-l] = True
        own &= near | ~others
        active = own & (mask > 0)
        if not (active & ~inside).any():
            return None
        fill = inside & active
        if fill.sum() >= _PAPER_COVERED * inside.sum():
            fill = inside
        mask[active] = 0
        page_fill = np.zeros(full_page_mask.shape, dtype=bool)
        page_fill[t:t + gray.shape[0], l:l + gray.shape[1]] = fill
        return page_fill, _paper_median(crop, white.astype(np.uint8))
    return None


def _freeform_erase_masks(image_rgb, boxes, glyphs, font_sizes=None):
    """말풍선 밖 글자 박스마다 지울 마스크(박스 크기 uint8)를 만든다. None이면 박스 전체를 지운다. font_sizes는 박스마다 원문 글자 크기(흰 글자는 None)."""
    size = 2 * _GLYPH_DILATE_PX + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    masks = []
    for (x1, y1, x2, y2), glyph, font_size in zip(boxes, glyphs, font_sizes or [None] * len(boxes)):
        if glyph is None or glyph.mean() < _MIN_GLYPH_RATIO:
            masks.append(None)  # 글자를 못 찾았다 — 글자를 남기느니 박스째 지운다
            continue
        masks.append(_absorb_freeform_ink(image_rgb[y1:y2, x1:x2], cv2.dilate(glyph.astype(np.uint8) * 255, kernel),
                                          font_size))
    return masks


def _glyphs_without_art(image_rgb, entries, glyphs, painted=False):
    """글자 모양에서 글 상자가 덮은 그림을 뺀다 → (고친 글자 모양들, 글마다 (그림, 글줄 자리)나 None).

    painted: 종이색으로 칠해 지우는 글인가 — 글줄에 끊겨 홀로 남는 그림 조각은 빼지 않는다.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if entries else None
    kept, arts = [], []
    for (element, box), glyph in zip(entries, glyphs):
        art = None
        if element.user_added:  # 지울 자리를 사용자가 정했다 — 그림으로 보고 남기지 않는다
            kept.append(glyph)
            arts.append(None)
            continue
        if (element.look or {}).get("polarity") != "light" and glyph is not None and glyph.mean() >= _MIN_GLYPH_RATIO:
            art = art_beside_text(gray, box, glyph, _source_size(element), element.original_text, painted)
        if art is not None and np.count_nonzero(art[0] & glyph) >= ART_MIN_INK:
            beside = cv2.dilate((art[0] & glyph).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            glyph = glyph & (art[1] | ~beside)
        elif art is None and not painted and (element.look or {}).get("polarity") != "light":
            stray = stray_art(gray, box, glyph, _source_size(element))
            if stray is not None:
                glyph = glyph & ~stray
        kept.append(glyph)
        arts.append(art)
    return kept, arts


def _spare_art(full_page_mask, fills, entries, glyphs, arts, text_boxes):
    """지울 곳과 칠할 곳에서 글줄 밖의 그림을 뺀다. 글자의 넓힌 자리와 다른 글의 상자는 그대로 지운다."""
    size = 2 * _GLYPH_DILATE_PX + 1
    letter = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    for (element, (x1, y1, x2, y2)), glyph, art in zip(entries, glyphs, arts):
        if art is None:
            continue
        spare = cv2.dilate(art[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        spare &= cv2.dilate((glyph & art[1]).astype(np.uint8), letter) == 0
        for box in text_boxes:
            if box is not element.text_box:
                a, b, c, d = (int(value) for value in box)
                spare[max(0, b - y1):max(0, d - y1), max(0, a - x1):max(0, c - x1)] = False
        erased = full_page_mask[y1:y2, x1:x2] > 0
        for fill, _ in fills:
            erased |= fill[y1:y2, x1:x2]
        if np.count_nonzero(art[0] & spare & erased) < ART_MIN_INK:
            continue  # 지울 곳이 그림에 거의 닿지 않는다
        full_page_mask[y1:y2, x1:x2][spare] = 0
        for fill, _ in fills:
            fill[y1:y2, x1:x2][spare] = False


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


def _off_paper_erase_masks(image_rgb, erase_entries, boxes, glyphs, papers, font_sizes):
    """말풍선마다 글자 모양 지울 마스크(상자 크기 uint8), 상자째 지울 말풍선은 None.

    erase_entries는 말풍선마다 (넓힌 글 상자, 말풍선 상자), boxes는 쪽 안으로 자른 글 상자(쪽 밖이면 None),
    glyphs는 None이 아닌 상자 차례의 글자 모양 마스크, papers는 말풍선마다 글자 상자 밑의 흰 바탕(없으면 None),
    font_sizes는 말풍선마다 원문 글자 크기(흰 글자는 None).
    """
    masks = [None] * len(boxes)
    inside = [index for index, box in enumerate(boxes) if box is not None]
    shaped = _freeform_erase_masks(image_rgb, [boxes[index] for index in inside], glyphs,
                                   [font_sizes[index] for index in inside])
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
        if np.count_nonzero(ring) < 20 or (gray[y1:y2, x1:x2][ring] >= _OFF_PAPER_LIGHT).mean() >= _OFF_PAPER_SHARE:
            if (paper is None or not _holds_text(paper)) and _glyph_explains_ink(gray[y1:y2, x1:x2], glyph):
                masks[index] = mask
            continue
        if not _box_covers_paper(paper, boxes[index]):
            masks[index] = mask
    return masks


_OTHER_TEXT_PAD = 3   # 다른 글의 상자를 이만큼 넓혀 뺀다 — 상자 가장자리에 걸친 획이 한두 화소 남아도 줄 끝이 그쪽으로 밀린다


def _without_others(glyph, entries, index):
    """글자 마스크에서 다른 글의 상자에 든 곳을 뺀 사본 — 곁의 세로 글이 겹쳐 들면 위아래 줄이 한 줄로 이어져 보인다."""
    own, (left, top, _, _) = glyph.copy(), entries[index][1]
    for at, (other, _) in enumerate(entries):
        if at != index:
            x1, y1, x2, y2 = (max(0, int(round(v)) + pad - start) for v, pad, start in zip(
                other.text_box, (-_OTHER_TEXT_PAD, -_OTHER_TEXT_PAD, _OTHER_TEXT_PAD, _OTHER_TEXT_PAD), (left, top, left, top)))
            own[y1:y2, x1:x2] = False
    return own


def _measure_looks(image_rgb, entries, glyphs, freeform=False):
    """(대사, 박스)마다 지우기 전 원문 글자 모양을 재서 대사에 붙인다 — 식자가 흰 글자·외곽선을 따른다.

    freeform=True는 말풍선 밖 글자 — 글씨 모양 모델이 본 글자색을 쓰고, 답이 없으면 흰 종이 위 검은 외곽선 흰 글자 검사를 더 한다.
    """
    for index, ((element, (x1, y1, x2, y2)), glyph) in enumerate(zip(entries, glyphs)):
        element.look = (measure_text_look(image_rgb[y1:y2, x1:x2], glyph, _source_size(element), freeform=freeform,
                                          polarity=letter_polarity(element.ink_scores) if freeform else None)
                        if glyph is not None else None)
        rows = text_rows(_without_others(glyph, entries, index)) if freeform and element.look is not None else ()
        if rows:
            element.look["rows"] = [[x1 + left, y1 + top, x1 + right, y1 + bottom] for left, top, right, bottom in rows]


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
        tint = measure_text_tint(crop, glyph, _source_size(element))
        if tint is not None:
            element.look["tint"] = tint


def _rim_crops(original, erased, box, glyph, font_size):
    """글자 상자를 테두리를 찾을 만큼 넓힌 같은 자리의 (원문, 지운 그림, 글자 마스크)."""
    img_h, img_w = original.shape[:2]
    x1, y1, x2, y2 = box
    pad = rim_window_px(font_size)
    wx1, wy1, wx2, wy2 = max(0, x1 - pad), max(0, y1 - pad), min(img_w, x2 + pad), min(img_h, y2 + pad)
    mask = np.zeros((wy2 - wy1, wx2 - wx1), bool)
    mask[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1] = glyph
    return original[wy1:wy2, wx1:wx2], erased[wy1:wy2, wx1:wx2], mask


def _measure_bubble_rims(all_page_data, inpainted_pages, bubble_jobs):
    """흰 종이·먹칠이 아닌 바탕의 말풍선 글마다 검은 글자에 두른 흰 테두리의 폭을 지운 그림을 바탕 삼아 재서
    look["rim_px"]·["rim_polarity"]에 붙인다. 테두리 없이 쓴 것이 확인된 글자 극성은 look["bare"]에 붙인다. 고른 바탕에 쓴 흰 글은
    글자색을 흰색으로 정한다 (_settle_flat_white). 유채색 글은 지운 그림으로 몸통색과 테두리색을 채운다."""
    for page_idx, entries, glyphs in bubble_jobs:
        original, erased = all_page_data[page_idx].image_rgb, inpainted_pages[page_idx]
        for (element, box), glyph in zip(entries, glyphs):
            look = element.look
            if glyph is None or not look:
                continue
            crops = _rim_crops(original, erased, box, glyph, _source_size(element))
            if is_colored_lettering(element.ink_scores):
                paint = read_letter_paint(*crops, _source_size(element)) or {}
                if paint.get("tint"):
                    look["tint"] = {**paint["tint"], **(look.get("tint") or {})}
            if look.get("basis") == "plain":
                continue
            if _settle_flat_white(look, *crops, _source_size(element)) or look.get("polarity") == "light":
                continue
            rim, bare = read_rim(*crops, _source_size(element))
            if rim is not None and rim[1] == "dark":
                look["rim_px"], look["rim_polarity"] = rim
            if bare:
                look["bare"] = bare


def _measure_row_looks(original, erased, element, box, glyph):
    """이웃 글을 뺀 마스크에서 원문 한 줄의 획만 남겨 채움과 테두리 색을 잰다."""
    left, top = box[:2]
    size = _source_size(element)
    looks = []
    for row in element.look["rows"]:
        x1, y1, x2, y2 = row
        own = glyph[y1 - top:y2 - top, x1 - left:x2 - left]
        source, ground, mask = _rim_crops(original, erased, row, own, size)
        look = measure_text_look(source, mask, size, freeform=True)
        tint = measure_text_tint(source, mask, size)
        if tint:
            look["tint"] = tint
        rim_tint = measure_tint_rim(source, ground, mask, size, (tint or {}).get("rgb"))
        if rim_tint:
            look["rim_tint"] = rim_tint
        if look.get("basis") != "plain":
            _measure_plain_rim(look, source, ground, mask, size)
        looks.append(look)
    if any(distinct_tints(a, b) for a, b in combinations(looks, 2)):
        element.look["row_looks"] = looks


def _settle_flat_white(look, source, ground, mask, size):
    """글자색을 모르거나 짐작만 한 글이 고른 바탕에 쓴 흰 글이면 글자색을 흰색으로 정한다. 정했는지를 돌려준다."""
    if (look.get("basis") not in (None, "ink") or look.get("polarity") == "dark"
            or look.get("tint") or look.get("rim_tint")):
        return False
    stroke_em = read_flat_white(source, ground, mask, size)
    if not stroke_em:
        return False
    look.update(polarity="light", basis="erased", bare=("light",), flat_white=stroke_em)
    for key in ("rim_px", "rim_polarity"):
        look.pop(key, None)
    return True


def _settle_letter_paint(look, source, ground, mask, size):
    """유채색 글인데 몸통색을 재지 못한 글의 글자색을 지운 그림으로 다시 정해 look에 붙이고, 색 테두리를 돌려준다. 몸통색을 이미
    잰 글에는 글자에 닿은 희거나 검은 테두리의 색만 더한다."""
    paint = read_letter_paint(source, ground, mask, size) or {}
    if look.get("tint"):
        look["tint"] = {**paint.get("tint", {}), **look["tint"]}
        return None
    if paint.get("tint"):
        look["tint"] = paint["tint"]
        if paint["bare"]:
            look["bare"] = ("dark" if sum(paint["tint"]["rgb"]) < 3 * 128 else "light",)
        return measure_tint_rim(source, ground, mask, size, paint["tint"]["rgb"])
    return paint.get("rim_tint")


def _measure_plain_rim(look, source, ground, mask, size):
    """무채색 테두리와 흰 글자의 획을 글상자와 각 줄에서 같은 기준으로 잰다."""
    rim, bare = read_rim(source, ground, mask, size, look.get("polarity"))
    if rim is not None:
        look["rim_px"], look["rim_polarity"] = rim
    if bare:
        look["bare"] = tuple(dict.fromkeys((*look.get("bare", ()), *bare)))
    if look.get("basis") == "model" and look["polarity"] == "light" and not look.get("tint") and not look.get("rim_tint"):
        white = measure_white_stroke(source, ground, mask, size)
        if white:
            # 어두운 바탕에 그대로 얹힌 흰 글자가 아니면 테두리를 두른 것이다 — 그 테두리는 검게 그린다
            look["white"] = white if white["surround"] and "light" in bare else {**white, "surround": None, "ringed": True}
        return
    _settle_flat_white(look, source, ground, mask, size)


def _uniform_letter_color(source, ground, own):
    """무채색 띠에서 지워진 획이 처음부터 끝까지 같은 색인지 확인한다."""
    chroma = np.ptp(source, axis=2)
    changed = np.max(cv2.absdiff(source, ground), axis=2) > 55
    flat = (np.ptp(ground, axis=2) < 48) & (ground.min(axis=2) > 150)
    colored = own & changed & (chroma >= 75)
    count = colored.sum()
    if count < max(60, own.sum() * .25) or np.mean(flat[colored]) < .9:
        return
    # 다른 색 획과 무채색 획이 섞인 문구는 전체에 단색을 입히지 않는다.
    if (np.count_nonzero(own & changed & (chroma < 35) & (source.max(axis=2) < 160)) > .025 * count
            or np.count_nonzero(own & changed & (source.min(axis=2) > 220) & ~flat) > .08 * count):
        return
    hue = cv2.cvtColor(source, cv2.COLOR_RGB2HSV)[:, :, 0].astype(int)
    peak = np.bincount(hue[colored]).argmax()
    consistent = np.abs((hue-peak+90) % 180 - 90) <= 9
    if np.mean(consistent[colored]) < .96:
        return
    axis = int(source.shape[1] > source.shape[0])
    for band, sample in zip(np.array_split(own, 4, axis), np.array_split(colored, 4, axis)):
        if sample.sum() < max(.08 * count, .18 * band.sum()):
            return
    core = colored & consistent & (chroma >= np.percentile(chroma[colored], 65))
    return tuple(map(int, np.median(source[core], axis=0)))


def _letter_role(source, ground, own, look):
    """글자 마스크 안의 명암 변화와 획 안팎의 연결 관계를 함께 본다."""
    n = np.count_nonzero(own)
    if n < 100 or any(look.get(k) for k in ("tint", "rim_tint", "outline", "row_looks", "item_looks")):
        return
    if np.mean(np.ptp(source[own], axis=1) > 45) > .02:
        tint = _uniform_letter_color(source, ground, own)
        return ("solid_color", tint) if tint else None
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.int16)
    back = cv2.cvtColor(ground, cv2.COLOR_RGB2GRAY).astype(np.int16)
    dark = (gray < 90) & (back - gray > 60) & own
    light = (gray > 225) & (gray - back > 32) & own
    h, w = gray.shape
    if (light.sum() > .32*n and np.mean(gray[own] < 80) < .025 and np.median(back[own]) < 210
            and max(w, h) >= 3 * min(w, h) and look.get("polarity") != "dark"):
        return "light_face", None
    if (look.get("rim_px", 0) and h > 2*w and dark.sum() > .25*n and light.sum() > .11*n
            and np.percentile(back[own], 10) > 80 and np.median(back[own]) > 180):
        return "strong_face", None
    plain = w >= 3*h and np.mean(back[own] > 225) >= .96 and not look.get("basis") and .08*n < dark.sum() < .28*n
    # 얇은 검은 윤곽 안의 흰 면은 보통 글자의 작은 빈 공간과 면적과 개수로 구별한다.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray >= 145).astype(np.uint8), connectivity=4)
    x, y, width, height, area = stats.T
    closed = (x > 0) & (y > 0) & (x+width < w) & (y+height < h) & (area >= 5)
    closed[0] = False  # 0번은 흰 면이 아니라 검은 화소 전체다
    fill = closed[labels] & own
    near = cv2.dilate(fill.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    line = (gray < 145) & own
    if closed.sum() < 8 or not .48*line.sum() < fill.sum() < 1.6*line.sum() or near[line].mean() <= .6:
        return
    # 그림 위나 다르게 읽힌 글은 흰 면을 두른 것까지 본다. 속 빈 글자는 지워진 검은 선이 흰 면을 두르고, 흰 띠를 두른 검은 글자는
    # 띠 바깥이 그대로 남은 바탕이다
    inked = line & (back - gray > 60)
    ring = near & ~fill & (gray < 145)
    if plain or (look.get("polarity") != "light" and .15*n < inked.sum() < .33*n and inked[ring].mean() > .7):
        # 검은 윤곽 바깥에 흰 띠를 한 겹 더 둘렀는지는 희지 않은 바탕 위에서만 드러난다
        gap = cv2.distanceTransform((~(inked | fill)).astype(np.uint8), cv2.DIST_L2, 5)
        band = (gap > 2) & (gap < 4) & (back < 215)
        halo = np.count_nonzero(band) >= 30 and np.mean(gray[band] > 225) > .5
        return "outlined_face", (255, 255, 255) if halo else None



def _measure_rims(all_page_data, inpainted_pages, rim_jobs, gray_pages=()):
    """말풍선 밖 글자마다 원문 테두리 폭을 지운 그림을 바탕 삼아 재서 look["rim_px"]·["rim_polarity"]에 붙인다. 테두리 없이
    쓴 것이 확인된 글자 극성은 look["bare"]에 붙인다. 흑백 쪽(gray_pages)이 아니면 색 테두리도 재서 look["rim_tint"]에 붙이고,
    색 테두리가 없는 유채색 글은 지운 그림으로 몸통색과 희거나 검은 테두리색을 채운다 (_settle_letter_paint).

    지우기가 다 끝난 뒤라야 글자 뒤 바탕(지운 그림)을 안다. 흰 종이·먹칠 바탕은 테두리가 바탕과 같은 색이라 재지지 않지만
    (read_rim), 그렇게 읽힌 글(basis "plain")에는 옅은 톤에 쓴 글도 있어 지운 바탕으로 다시 잰다. look은 실행 중 값이라 대사집에
    쓰지 않는다 (serialization).
    """
    for page_idx, entries, glyphs in rim_jobs:
        original, erased = all_page_data[page_idx].image_rgb, inpainted_pages[page_idx]
        for index, ((element, box), glyph) in enumerate(zip(entries, glyphs)):
            look = element.look
            known = bool(look)
            plain = not known or look.get("basis") == "plain"
            if glyph is None:
                continue
            if plain and known:
                # 흰 종이의 검은 글자로 읽힌 글도 검은 윤곽 속이 흰 글자인지는 모양으로 다시 본다
                x, y, r, b = box
                role = _letter_role(original[y:b, x:r], erased[y:b, x:r], _without_others(glyph, entries, index) > 0, look)
                if role and role[0] == "outlined_face":
                    look["letter_role"] = role
            if not known and page_idx in gray_pages:
                continue
            source, ground, mask = _rim_crops(original, erased, box, glyph, _source_size(element))
            if page_idx not in gray_pages:
                if look and look.get("rows"):
                    _measure_row_looks(original, erased, element, box, _without_others(glyph, entries, index))
                rim_tint = measure_tint_rim(source, ground, mask, _source_size(element), ((look or {}).get("tint") or {}).get("rgb"))
                if rim_tint is None and known and is_colored_lettering(element.ink_scores):
                    own = _rim_crops(original, erased, box, _without_others(glyph, entries, index), _source_size(element))[2]
                    rim_tint = _settle_letter_paint(look, source, ground, own, _source_size(element))
                if rim_tint is not None:
                    if look is None:
                        look = element.look = {}
                    look["rim_tint"] = rim_tint
            if known:
                _measure_plain_rim(look, source, ground, mask, _source_size(element))
            if not plain:
                x, y, r, b = box
                own = _without_others(glyph, entries, index) > 0
                role = _letter_role(original[y:b, x:r], erased[y:b, x:r], own, look)
                if role:
                    look["letter_role"] = role


def _expand_box_within(text_box, pad, outer_box=None, border_keep=2):
    """텍스트 박스를 pad만큼 넓히되, outer_box(말풍선) 테두리는 침범하지 않습니다.

    탐지 박스가 글자에 빠듯하면 가장자리에 글자가 미세하게 남아 인페인팅 시
    검은 노이즈가 생기므로 넉넉하게 확장한다. 단:
    - 말풍선 테두리 안쪽 border_keep px까지만 확장 (테두리 선 보존)
    - 어떤 경우에도 원래 텍스트 박스보다 작아지지 않음 (잔상 방지 우선)
    """
    return _from_expand_box_within(text_box, pad, outer_box, border_keep)


def _aligned_hatching(g, erase, own):
    """글 자리 밖으로 이어지는 옅은 빗금 선이 셋 이상이면 그 선을 찾는다."""
    hatch = np.zeros_like(erase)
    pale = ((g >= 125) & (g < 215)).astype(np.uint8)
    pale[cv2.dilate((g < 110).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    for lines, edit, inside, dst in ((pale, erase, own, hatch), (pale.T, erase.T, own.T, hatch.T)):
        outside_runs = cv2.morphologyEx(lines * ~edit, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if cv2.connectedComponents(outside_runs)[0] < 5:
            continue
        nearby = cv2.dilate(outside_runs, np.ones((37, 1), np.uint8))
        thin = lines & (cv2.boxFilter(lines, -1, (5, 1), normalize=False) <= 2)
        aligned = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((6, 1), np.uint8),
                                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
        runs = lines & aligned & nearby & edit & inside
        if cv2.connectedComponents(runs)[0] >= 4:
            dst |= runs > 0
    return hatch


def _trim_border_padding(image, mask, bubbles, boxes, fills):
    """가시선을 뺀 뒤 글과 떨어져 테두리 곁에 남은 밝은 팽창 여백만 걷어 낸다."""
    for bubble in bubbles:
        crop = _bubble_crop_box(image, bubble.bubble_box)
        if crop is None:
            continue
        x, y, r, b = crop
        region = mask[y:b, x:r]
        if not region.any():
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
        left, top, width, height, area = stats.T
        small = ((area < _PAPER_DOT_AREA) & (left > 0) & (top > 0)
                 & (left + width < r - x) & (top + height < b - y))
        small[0] = False
        if not small.any():
            continue
        # 이웃 글자 상자와 그 가장자리는 건드리지 않는다.
        for box in boxes:
            if box is not None:
                u, v, w, h = box
                small[labels[max(0, v - y - 1):max(0, h - y + 2), max(0, u - x - 1):max(0, w - x + 2)]] = False
        if not small.any():
            continue
        gray = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_RGB2GRAY)
        paper = int(np.median(gray))
        if paper - _PAPER_TONE_GAP <= _PAPER_LIGHT:
            continue
        ink_mask = gray < paper - _PAPER_TONE_GAP
        small[labels[ink_mask]] = False
        if not small.any():
            continue
        kernel = np.ones((3, 3), np.uint8)
        fringe = cv2.dilate(small[labels].astype(np.uint8), kernel) > 0
        if any(fill[y:b, x:r][fringe].any() for fill, _ in fills):
            continue
        # 흰 여백에 닿는 먹이 말풍선 짧은 변에 견줄 만큼 길게 이어지는지 확인한다.
        _, ink, spans, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8))
        long_line = np.maximum(spans[:, 2], spans[:, 3]) >= min(gray.shape) * _ABSORB_MAX_SPAN_RATIO
        long_line[0] = False
        edge = cv2.dilate((long_line[ink] & (gray < _PAPER_LIGHT)).astype(np.uint8), kernel) > 0
        near = np.bincount(labels[edge], minlength=len(small)) > 0
        region[(small & near)[labels]] = 0


def _art_lines(image_rgb, mask, fills, entries):
    """지우기 모델 마스크는 그대로 두고, 되살릴 원고 그림 선과 그 가장자리 자리를 모은다."""
    if not any(glyph is not None for _, glyph in entries):
        return []
    direct = np.zeros(mask.shape, bool)
    for fill, _ in fills:
        direct |= fill
    active = (mask > 0) | direct
    glyphs = np.zeros_like(active)
    for (_, (x, y, r, b)), glyph in entries:
        if glyph is not None:
            glyphs[y:b, x:r] |= glyph
    lines_to_check = []
    for (element, box), glyph in entries:
        if glyph is None or glyph.mean() < _MIN_GLYPH_RATIO:
            continue
        dashes = None
        x, y, r, b = box
        left, top = max(0, x - 24), max(0, y - 24)
        roi = np.s_[top:b + 24, left:r + 24]
        g = cv2.cvtColor(image_rgb[roi], cv2.COLOR_RGB2GRAY)
        erase = active[roi]
        ink = g < 205
        if direct[roi].any() and (g >= 230).mean() > .65:
            own = np.zeros_like(erase)
            own[y - top:b - top, x - left:r - left] = True
            hatch = _aligned_hatching(g, erase, own & direct[roi])
            if hatch.any():
                yy, xx = np.where(hatch)
                lines_to_check.append(((yy + top, xx + left), None))

        # 후속 선 계산은 실제로 해당되는 성분을 만날 때만 한다. 연결 방식과 검사 순서는 그대로다.
        _, parts, stats, _ = cv2.connectedComponentsWithStats((ink & erase).astype(np.uint8))
        labels = None
        for i in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 16):
            if i == 0:
                continue
            u, v, w, h, area = map(int, stats[i])
            span = max(w, h)
            if span < 20 or area > 9 * span:
                continue
            edge = min(u + left - x, v + top - y, r - u - left - w, b - v - top - h)
            if edge < -12 or u + left >= r or v + top >= b or u + left + w <= x or v + top + h <= y:
                continue
            if labels is None:
                n, labels = cv2.connectedComponents(ink.astype(np.uint8))
                outside = np.bincount(labels[~erase], minlength=n)
                contact = cv2.dilate((ink & ~erase).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                isolated = cv2.filter2D(ink.astype(np.uint8), -1, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) <= 2
                thick = cv2.distanceTransform((g < _PAPER_LIGHT).astype(np.uint8), cv2.DIST_L2, 5) > 2.25
            sl = np.s_[v:v + h, u:u + w]
            part = parts[sl] == i
            away = outside[labels[sl][part][0]]
            share = glyphs[roi][sl][part].mean()
            dense = thick[sl][part].mean()
            dark_share = (g[sl][part] < 145).mean()
            if isolated[sl][part].mean() > .06 or dark_share < .4:
                continue
            yy, xx = np.where(contact[sl] & part)
            joined = len(xx) > 1 and max(np.ptp(xx), np.ptp(yy)) >= span * .55
            crossing = away >= 14 and area <= 4 * span and share < .35 and dense == 0
            long_line = joined and away >= span and span >= 80 and area <= 6 * span and dense < .01
            tip = edge <= 0 and span >= 30 and share < .18 and dense < .015 and away > 0
            contour = (joined and away > 2 * area and span >= 55 and edge <= 0
                       and dense < .08 and dark_share >= .65)
            narrow = (span >= 25 and span >= 4 * min(w, h) and area < 2.3 * span
                      and share < .18 and dense == 0 and (away > 0 or edge >= 6))
            if narrow and not away:
                vertical = h > w
                start, end = (v, v + h) if vertical else (u, u + w)
                base = u if vertical else v
                free = ink & ~erase & ~thick
                tail = free if vertical else free.T
                line = part if vertical else part.T
                narrow = False
                for rows, tip_row in ((slice(max(0, start - 16), start), line[0]),
                                      (slice(end, end + 16), line[-1])):
                    center = base + int(np.flatnonzero(tip_row).mean())
                    if tail[rows, max(0, center - 2):center + 3].any(axis=1).sum() >= 5:
                        narrow = True
            if not (crossing or long_line or contour or tip or narrow):
                continue
            sizes = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=4)[2][1:, 4]
            if sizes.max() < .90 * area:
                continue
            # 글에 적힌 줄표는 그림 선이 아니다
            if dashes is None:
                dashes = _dash_stroke(image_rgb, mask, element)
            yy, xx = np.where(part)
            yy, xx = yy + top + v, xx + left + u
            if any(((yy >= t) & (yy < d) & (xx >= a) & (xx < c)).any()
                   and stroke[np.clip(yy - t, 0, d - t - 1), np.clip(xx - a, 0, c - a - 1)].mean() >= .5
                   for (a, t, c, d), stroke in dashes):
                continue

            window = np.s_[max(0, v - 5):v + h + 5, max(0, u - 5):u + w + 5]
            line = (parts[window] == i).astype(np.uint8)
            other = (parts[window] != 0) & (line == 0)
            close = cv2.dilate(line, np.ones((5, 5), np.uint8)) > 0
            if (close & other & glyphs[roi][window]).any():
                continue
            if not direct[roi][sl][part].all():
                ring = cv2.dilate(line, np.ones((11, 11), np.uint8)) > 0
                if (ring & other).sum() > .10 * area:
                    continue
            yy, xx = np.where(part)
            light = close & erase[window] & (g[window] >= 205)
            sy, sx = np.where(light)
            lines_to_check.append(((yy + top + v, xx + left + u),
                                   (sy + top + window[0].start, sx + left + window[1].start)))
    return lines_to_check


_CUT_LOOK_PX = 9       # 선이 이어지는 방향은 닿은 자리에서 이 거리 안의 먹으로 잰다
_CUT_MIN_ANGLE = 150   # 지울 조각과 남는 선이 이 각도 이상으로 펴져 있으면 이어지는 한 선이다
_CUT_MAX_HALF = 5      # 선의 반 굵기 상한 — 더 굵으면 선이 아니다
_CUT_MIN_SPAN = 8      # 이보다 짧은 조각은 방향을 잴 수 없다
_CUT_WHITE = 230       # 이만큼 밝은 화소가 글 둘레의 반을 넘으면 흰 종이에 쓴 글이다
_CUT_MIN_SHARE = .85   # 조각에서 선이 이 몫보다 적으면 선에 글자가 붙은 것이다
_CUT_MAX_WIDER = 2     # 조각이 남는 선보다 이 배 넘게 굵으면 그 선에 닿은 다른 획이다
_CUT_BESIDE_PX = 6     # 이 거리 안에 나란한 선은 한 묶음이다(두 줄 테두리·줄무늬)
_CUT_FAINT = 205       # 흐리게 인쇄된 가는 선은 이보다 어두운 화소까지 먹으로 본다


def _steps_inside(part, start):
    """조각(part) 안을 따라 start에서 각 화소까지의 걸음 수. 닿지 않는 곳은 -1."""
    shapes = [cv2.getStructuringElement(shape, (3, 3)) for shape in (cv2.MORPH_CROSS, cv2.MORPH_RECT)]
    inside = part.astype(np.uint8)
    seen = np.zeros_like(inside)
    seen[start] = 1
    steps = np.where(seen > 0, 0, -1)
    still = count = 0
    while still < 2:
        count += 1
        grown = cv2.dilate(seen, shapes[count % 2]) & inside
        fresh = grown > seen
        steps[fresh] = count
        still = 0 if fresh.any() else still + 1
        seen = grown
    return steps


def _line_ends(part, rest):
    """먹 조각(part)이 지우지 않는 먹(rest)과 맞닿은 자리마다 (조각 화소, 두 선이 펴진 각도). 가는 선의 끝에 닿은 것이 아니면 0도.

    지울 곳의 경계에서 잘린 선은 화소가 바로 맞닿아 있다. 선 옆에 놓인 글자는 한 화소라도 떨어져 있다."""
    kernel = np.ones((3, 3), np.uint8)
    touching = (cv2.dilate(part.astype(np.uint8), kernel) > 0) & rest
    count, spots = cv2.connectedComponents(cv2.dilate(touching.astype(np.uint8), kernel), connectivity=8)
    if count < 2:
        return []
    depths = [cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5) for ink in (part, rest)]
    rows, columns = np.nonzero(part)
    look = _CUT_LOOK_PX
    ends = []
    for spot in range(1, count):
        ys, xs = np.nonzero((spots == spot) & touching)
        y, x = ys.mean(), xs.mean()
        top, left = max(0, int(y) - look - 1), max(0, int(x) - look - 1)
        around = np.s_[top:int(y) + look + 2, left:int(x) + look + 2]
        yy, xx = np.indices(part[around].shape)
        away = np.hypot(yy + top - y, xx + left - x)
        ways = []
        for ink in (part[around], rest[around]):
            near = ink & (away <= look)
            _, pieces = cv2.connectedComponents(near.astype(np.uint8), connectivity=8)
            ways.append(near & (pieces == pieces[np.unravel_index(np.argmin(np.where(near, away, np.inf)), near.shape)]))
        # 남는 먹은 닿은 자리에서 한쪽으로만 뻗는 가는 선이어야 한다. 닿은 자리를 지나가면 조각은 그 선에 옆에서 닿은 다른 획이다
        sides, _ = cv2.connectedComponents((ways[1] & (away > look - 2)).astype(np.uint8), connectivity=8)
        own, other = (depth[around][way].max(initial=0) for depth, way in zip(depths, ways))
        angle = 0
        if sides == 2 and own and other <= _CUT_MAX_HALF and own <= _CUT_MAX_WIDER * other:
            (up, side), (down, across) = (np.argwhere(way).mean(axis=0) + (top - y, left - x) for way in ways)
            angle = np.degrees(np.arctan2(abs(up * across - side * down), up * down + side * across))
        nearest = np.argmin(np.hypot(rows - y, columns - x))
        ends.append(((rows[nearest], columns[nearest]), angle))
    return ends


def _cut_line(part, rest, bridge):
    """먹 조각(part)이 지우지 않는 선(rest)과 곧게 이어지는, 갈라지지 않은 가는 선이면 그 선(bool). 아니면 None.

    선은 곧게 이어지는 자리에서 맞닿은 다른 자리까지, 맞닿은 자리가 하나뿐이면 가장 먼 끝까지 가는 길 가운데 가장 긴 하나다.
    bridge면 맞닿은 자리가 둘은 있어 남는 선 사이를 잇는 조각만 본다."""
    ends = _line_ends(part, rest)
    if bridge and len(ends) < 2:
        return None
    longest, walk, goal = 0, None, None
    for end, angle in ends:
        if angle < _CUT_MIN_ANGLE:
            continue
        steps = _steps_inside(part, end)
        others = [other for other, _ in ends if other != end] or [np.unravel_index(np.argmax(steps), part.shape)]
        far = max(others, key=lambda other: steps[other])
        if steps[far] > longest:
            longest, walk, goal = steps[far], steps, far
    if longest < _CUT_MIN_SPAN / 2:
        return None
    back = _steps_inside(part, goal)
    core = (walk >= 0) & (walk + back <= longest + 1)
    depth = cv2.distanceTransform(part.astype(np.uint8), cv2.DIST_L2, 5)
    half = int(np.ceil(np.median(depth[core])))
    line = (cv2.dilate(core.astype(np.uint8), np.ones((2 * half + 1,) * 2, np.uint8)) > 0) & part
    if depth[line].max() > _CUT_MAX_HALF or line.sum() < _CUT_MIN_SHARE * part.sum():
        return None
    return line


def _spare_cut_lines(image_rgb, mask, fills, entries):
    """흰 종이에 쓴 글(entries)의 상자에서 지우면 끊기는 가는 선과 그 가장자리를 지울 곳(mask)과 칠할 곳(fills)에서 뺀다.

    말풍선 테두리는 글자 모양 모델이 글자로 보기도 하고, 상자째 칠할 때 함께 덮이기도 한다. 그런 선은 지우지 않는 선과 곧게
    이어진다. 지운 뒤에 되살리면 지우기 모델이 옆에 새로 그린 선과 겹치므로 처음부터 지우지 않는다. 나란한 선이 함께 지워지는
    자리는 그대로 지운다. 한 줄만 남기면 지우기 모델이 나머지 줄을 잇지 못한다."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    boxes = []
    for (_, (x, y, r, b)), glyph in entries:
        paper = gray[y:b, x:r]
        if glyph is not None:
            paper = paper[cv2.dilate(glyph.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0]
        if paper.size and (paper >= _CUT_WHITE).mean() >= .5:
            boxes.append((x, y, r, b))
    if not boxes:
        return
    _spare_lines_of(gray < _PAPER_LIGHT, mask, fills, boxes)
    _spare_lines_of(gray < _CUT_FAINT, mask, fills, boxes, bridge=True)


def _spare_lines_of(dark, mask, fills, boxes, bridge=False):
    """먹(dark) 가운데 글 상자(boxes)에 든 끊기는 선을 지울 곳에서 뺀다 (_spare_cut_lines).

    bridge면 남는 선 사이를 잇는 조각만 남긴다. 흐린 화소까지 먹으로 보면 톤과 글자 둘레도 조각이 된다."""
    active = mask > 0
    for fill, _ in fills:
        active |= fill
    rest = dark & ~active
    _, labels, stats, _ = cv2.connectedComponentsWithStats((dark & active).astype(np.uint8), connectivity=8)
    height, width = dark.shape
    pad = 2 * _CUT_LOOK_PX
    joined = np.zeros(len(stats), bool)  # 지우지 않는 먹과 맞닿은 조각
    joined[labels[cv2.dilate(rest.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]] = True
    joined[0] = False
    lines = {}
    for label in np.flatnonzero(joined & (stats[:, cv2.CC_STAT_AREA] >= _PAPER_DOT_AREA)
                                & (stats[:, 2:4].max(axis=1) >= _CUT_MIN_SPAN)):
        x, y, w, h = map(int, stats[label, :4])
        if not any(x < r and l < x + w and y < b and t < y + h for l, t, r, b in boxes):
            continue
        window = np.s_[max(0, y - pad):min(height, y + h + pad), max(0, x - pad):min(width, x + w + pad)]
        line = _cut_line(labels[window] == label, rest[window], bridge)
        if line is not None:
            lines[label] = window, line
    if not lines:
        return
    joined[list(lines)] = False
    beside = cv2.distanceTransform((~joined[labels]).astype(np.uint8), cv2.DIST_L2, 5) <= _CUT_BESIDE_PX
    for window, line in lines.values():
        if beside[window][line].mean() > .5:
            continue
        keep = (cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (line | ~dark[window])
        mask[window][keep] = 0
        for fill, _ in fills:
            fill[window][keep] = False


def _restore_art_lines(original, erased, lines):
    """그림 선의 대부분이 지워진 곳만 원고 색으로 되살린다."""
    for line, edge in lines:
        before = original[line]
        after = erased[line]
        if (after[:, 0].astype(np.int16) - before[:, 0] >= 32).mean() < .60:
            continue
        erased[line] = before
        if edge is not None:
            bright = original[edge]
            dark = erased[edge][:, 0] < 205
            erased[edge[0][dark], edge[1][dark]] = bright[dark]


def inpaint_pages_in_batch(models, all_page_data: List[PageData], *, on_ready=None) -> List[np.ndarray]:
    """
    쪽별로 바탕을 직접 칠하고, 남은 지우기 조각만 모델 처리 묶음에 모은다.

    모델 결과는 마스크와 각 조각의 소유 영역이 겹치는 화소에만 붙인다.
    모델에 넘길 조각이 없으면 직접 칠한 곳의 필요한 복원과 테두리 계측을 마치고 반환한다.
    on_ready(쪽, 그림)는 후처리가 끝난 순서로 여러 작업자에서 부를 수 있다.
    대사를 공유하는 묶음에서는 부르지 않는다. 반환 목록은 항상 입력 순서다.
    식자하지 않고 지우기만 할 글(PageData.erase_only)도 함께 지운다.
    """
    received = all_page_data
    all_page_data = [page.erase_view() for page in received]
    lama_model = models['inpainting']
    text_mask_model = models.get('text_mask')
    all_patches_to_inpaint = []
    all_patches_metadata = []
    art_lines = {}
    gray_pages = set()
    page_masks = {}  # 쪽 번호 → 지우기 모델이 지울 곳 — 다 지운 뒤 한 가지 색 바탕의 자리를 고르게 칠할 때 쓴다
    rim_jobs = []  # (쪽 번호, 말풍선 밖 (대사, 박스), 글자 마스크) — 다 지운 뒤 원문 테두리 폭을 잰다
    bubble_rim_jobs = []  # 말풍선 글의 같은 것

    direct_masks = {}
    residue_jobs = {}
    filled_pages = set()

    def finish_panels(indices):
        # 복구와 잔획 정리까지 마친 뒤 테를 포함한 원화 전체를 보장한다.
        for idx in indices:
            page, result = all_page_data[idx], inpainted_pages[idx]
            if idx in gray_pages and idx in page_masks:
                _clear_plate_bleed(page, result, page_masks[idx])
            for box in page.panel_boxes:
                x, y, r, b = map(int, box)
                result[y:b, x:r] = page.image_rgb[y:b, x:r]
            restore_original(page, result, page.image_rgb)
            for _, (x, y, r, b) in page.erase_guard_holds:
                result[y:b, x:r] = page.image_rgb[y:b, x:r]
            received[idx].erase_guard_holds = page.erase_guard_holds
            if on_ready is not None:
                on_ready(received[idx], result)
        return inpainted_pages

    def finish_residues(indices):
        for idx in indices:
            if idx not in residue_jobs:
                continue
            direct, bubbles, freeforms = residue_jobs[idx]
            _residue_fill(all_page_data[idx].image_rgb, inpainted_pages[idx], direct,
                          page_masks[idx] > 0, bubbles, freeforms)

    # 원본 이미지를 복사하여 최종 결과물로 사용할 리스트를 초기화합니다.
    inpainted_pages = [p.image_rgb.copy() for p in all_page_data]
    for page in all_page_data:
        page.erase_guard_holds = ()

    bubble_pad = max(0, int(config.INPAINT_BUBBLE_MASK_PADDING))
    freeform_pad = max(0, int(config.INPAINT_MASK_PADDING))

    def collect_page(page_idx, page_data, plan):
        coords_to_erase, own_regions, full_page_mask, fills, freeform_entries, freeform_glyphs, bubble_job, grayscale = plan
        reserve_original(page_data, full_page_mask, fills)
        for _, (x, y, r, b) in page_data.erase_guard_holds:
            full_page_mask[y:b, x:r] = 0
            for fill, _ in fills:
                fill[y:b, x:r] = False
        # 팽창한 마스크와 직접 칠할 영역 양쪽에서 번호판을 뺀다.
        for box in page_data.panel_boxes:
            x, y, r, b = map(int, box)
            full_page_mask[y:b, x:r] = 0
            for fill, _ in fills:
                fill[y:b, x:r] = False
        if grayscale:
            gray_pages.add(page_idx)
            entries = list(zip(freeform_entries, freeform_glyphs)) + list(zip(*bubble_job))
            art_lines[page_idx] = _art_lines(page_data.image_rgb, full_page_mask, fills, entries)
            _spare_cut_lines(page_data.image_rgb, full_page_mask, fills, list(zip(*bubble_job)))
        rim_jobs.append((page_idx, freeform_entries, freeform_glyphs))
        bubble_rim_jobs.append((page_idx, *bubble_job))
        # 말풍선 흰 바탕은 먼저 칠한다 — 지우기 모델은 칠한 그림을 보고 남은 곳만 지운다
        source = page_data.image_rgb
        if fills:
            source = inpainted_pages[page_idx]
            for fill, color in fills:
                # 쪽 크기 마스크를 유지하되 실제로 칠할 자리가 있는 범위만 읽고 쓴다.
                x, y, w, h = cv2.boundingRect(fill.view(np.uint8))
                if w and h:
                    filled_pages.add(page_idx)
                    roi = np.s_[y:y + h, x:x + w]
                    active = fill[roi]
                    source[roi][active] = color
                    full_page_mask[roi][active] = 0
        if grayscale or (fills and (page_data.untouched_boxes or page_data.label_boxes)):
            direct = np.zeros(full_page_mask.shape, bool)
            for fill, _ in fills:
                direct |= fill
            direct_masks[page_idx] = direct
        if grayscale:
            residue_jobs[page_idx] = direct, bubble_job, (freeform_entries, freeform_glyphs)
        page_masks[page_idx] = full_page_mask
        if grayscale and page_data.speech_bubbles:
            _trim_border_padding(page_data.image_rgb, full_page_mask, page_data.speech_bubbles,
                                 [box for (_, box), _ in entries], fills)
        for patch, patch_mask, coords, own_region in _context_patches(source, full_page_mask,
                                                                      coords_to_erase, own_regions):
            all_patches_to_inpaint.append((patch, patch_mask))
            all_patches_metadata.append({'page_idx': page_idx, 'coords': coords, 'own_region': own_region})

    logger.info("모든 페이지에서 Inpaint할 영역을 수집 중...")

    # 흑백 원고에 말풍선 글만 있으면 글 상자와 말풍선 전체를 본 뒤에는 추가 추론이 없다.
    # 모델은 본래 스레드에서 순서대로 부르고, 직전 쪽의 계획과 수집을 다음 추론과 겹친다.
    def plan_and_collect(idx, page, prepared):
        plan = _page_erase_plan(page, None, bubble_pad, freeform_pad, prepared)
        collect_page(idx, page, plan)

    submit = getattr(text_mask_model, "submit_masks", None)
    # 같은 대사가 여러 쪽에 공유되면 모양 측정이 겹치지 않도록 기존 순서를 쓴다.
    if submit is not None or on_ready is not None:
        elements = [id(e) for page in all_page_data for e in page.text_elements()]
        if len(set(elements)) != len(elements):
            submit = on_ready = None
    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        for page_idx, page_data in enumerate(all_page_data):
            more = page_idx + 1 < len(all_page_data)
            if (submit is not None and page_data.speech_bubbles and not page_data.freeform_texts
                    and _is_grayscale(page_data.image_rgb)):
                boxes = _bubble_regions(page_data, bubble_pad)
                prepared = (boxes, _bubble_glyphs(page_data, submit, boxes), _crop_glyphs(page_data, submit, boxes))
                if pending is not None:
                    pending.result()
                pending = worker.submit(plan_and_collect, page_idx, page_data, prepared)
                continue
            plan = _page_erase_plan(page_data, text_mask_model, bubble_pad, freeform_pad)
            if pending is not None:
                pending.result()
                pending = None
            if plan is None:
                continue
            if more:
                pending = worker.submit(collect_page, page_idx, page_data, plan)
            else:
                collect_page(page_idx, page_data, plan)
        if pending is not None:
            pending.result()

    # 실제로 수집된 조각이 없는 쪽은 묶음과 무관하게 직접 칠 순서로 복원한다.
    indices = range(len(all_page_data))
    by_page = [[] for _ in indices]
    for i, meta in enumerate(all_patches_metadata):
        by_page[meta['page_idx']].append(i)

    def finished_jobs(jobs):
        selected = []
        for idx, entries, glyphs in jobs:
            if by_page[idx]:
                selected.append((idx, entries, glyphs))
                continue
            if idx not in filled_pages:
                continue
            before = all_page_data[idx].image_rgb
            after = inpainted_pages[idx]
            checked = []
            for (_, (x, y, r, b)), glyph in zip(entries, glyphs):
                roi = np.s_[y:b, x:r]
                ready = (glyph is not None and glyph.any()
                         and not page_masks[idx][roi].any()
                         and np.any((before[roi] != after[roi]).any(axis=2) & glyph.astype(bool)))
                checked.append(glyph if ready else None)
            selected.append((idx, entries, checked))
        return selected

    def paste(i, patch):
        meta = all_patches_metadata[i]
        idx = meta['page_idx']
        _paste_patch(inpainted_pages[idx], patch, all_patches_to_inpaint[i][1],
                     meta['coords'], meta['own_region'], grayscale=idx in gray_pages)

    def flatten(idx):
        _flatten_plain_spots(all_page_data[idx].image_rgb, inpainted_pages[idx], page_masks[idx])

    def restore(indices, rims, bubble_rims, progress=None):
        finish_residues(idx for idx in indices if not by_page[idx])
        for idx in indices:
            if idx in art_lines:
                _restore_art_lines(all_page_data[idx].image_rgb, inpainted_pages[idx], art_lines[idx])
        for idx in indices:
            page, result = all_page_data[idx], inpainted_pages[idx]
            if by_page[idx]:
                _clean_numbered_rows(page, result, page_masks[idx])
            _restore_original_ink(page, result, page_masks.get(idx), direct_masks.get(idx))
        # 직접 칠하거나 모델로 지운 뒤 판면을 복구한다. 글이 겹친 부분은 제외한다.
        for jobs, freeform in ((rims, True), (bubble_rims, False)):
            for idx, entries, glyphs in jobs:
                if not by_page[idx] and (freeform or idx not in filled_pages or idx not in gray_pages):
                    continue
                page = all_page_data[idx]
                bubbles = {id(b.text_element): b for b in page.speech_bubbles}
                for (element, box), glyph in zip(entries, glyphs):
                    if glyph is None or not glyph.any():
                        continue
                    x, y, r, b = box
                    if any(x < u and l < r and y < v and t < b for l, t, u, v in
                           [*page.untouched_boxes, *page.label_boxes]):
                        continue
                    if not by_page[idx]:
                        _restore_pins(page, bubbles[id(element)], glyph, box, inpainted_pages[idx], direct_masks[idx])
                        continue
                    roi = np.s_[y:b, x:r]
                    active = page_masks[idx][roi] > 0
                    if not freeform and idx in gray_pages:
                        _restore_pins(page, bubbles[id(element)], glyph, box, inpainted_pages[idx])
                    if not active.any():
                        continue
                    source, result = page.image_rgb[roi], inpainted_pages[idx][roi]
                    if freeform:
                        _restore_plate(source, result, active, glyph, element.original_text or "")
                        _restore_banner_mark(source, result, active)
                        _restore_tone_plate(source, result, active, glyph)
                        others = [(place, shape) for job_page, job_entries, job_glyphs in (*rims, *bubble_rims) if job_page == idx
                                  for (other, place), shape in zip(job_entries, job_glyphs) if other is not element]
                        _restore_lost_plate(page, inpainted_pages[idx], page_masks[idx], element, box, glyph, others)
                    elif idx in gray_pages and active.mean() > .95:
                        _restore_slanted_rule(source, result, active, glyph)
        if progress is not None:
            progress[indices[0]] = 1
        _measure_rims(all_page_data, inpainted_pages, finished_jobs(rims), gray_pages)
        if progress is not None:
            progress[indices[0]] = 2
        _measure_bubble_rims(all_page_data, inpainted_pages, finished_jobs(bubble_rims))
        if progress is not None:
            progress[indices[0]] = 3
        finish_residues(idx for idx in indices if by_page[idx])
        finish_panels(indices)

    if not all_patches_to_inpaint:
        logger.info("지우기 모델에 넘길 조각이 없습니다.")
        restore(indices, rim_jobs, bubble_rim_jobs)
        return inpainted_pages

    if on_ready is None:
        patches = erase_patches_in_batch(lama_model, all_patches_to_inpaint)
        for i, patch in enumerate(tqdm(patches, desc="Applying Patches")):
            paste(i, patch)
        with ThreadPoolExecutor(max_workers=min(4, len(page_masks))) as workers:
            list(workers.map(flatten, (idx for idx in page_masks if by_page[idx])))
        restore(indices, rim_jobs, bubble_rim_jobs)
        return inpainted_pages

    # 캔버스 크기순으로 받은 조각을 쪽 안에서는 원래 순서로 붙인다.
    # 입력이 직접 칠한 결과의 뷰일 수 있어 그 쪽의 마지막 전송까지 기다린다.
    remaining = list(map(len, by_page))
    tasks = {}
    progress = [0] * len(indices)

    def finish(idx, patches):
        for i in by_page[idx]:
            paste(i, patches[i])
        if by_page[idx]:
            flatten(idx)
        restore([idx], [job for job in rim_jobs if job[0] == idx],
                [job for job in bubble_rim_jobs if job[0] == idx], progress)

    def collected(indexes, patches):
        for i in indexes:
            idx = all_patches_metadata[i]['page_idx']
            remaining[idx] -= 1
            if remaining[idx] == 0:
                tasks[idx] = workers.submit(finish, idx, patches)

    # 뒤 캔버스에서 실패하면 순정은 아직 테두리를 재기 전이다.
    # 계측은 모양 사전의 최상위 키만 바꾸므로 기존 사전과 값의 참조까지 돌려놓는다.
    # 원래 계측 순서는 말풍선 밖 전체(1), 안 전체(2), 잔획과 번호판(3)이다.
    looks = [((phase, idx), e, e.look, None if e.look is None else e.look.copy())
             for phase, jobs in enumerate((rim_jobs, bubble_rim_jobs), 1)
             for idx, entries, _ in jobs for e, _ in entries]
    completed = False
    try:
        with ThreadPoolExecutor(max_workers=min(4, len(indices))) as workers:
            for idx in indices:
                if not remaining[idx]:
                    tasks[idx] = workers.submit(finish, idx, ())
            erase_patches_in_batch(lama_model, all_patches_to_inpaint, collected=collected)
            completed = True
            for idx in indices:
                tasks[idx].result()
    except BaseException:
        # 모든 작업자가 멈춘 뒤 실패 지점보다 앞서 계산해 둔 뒷부분만 되돌린다.
        failed = (progress[idx], idx) if completed else (0, 0)
        for position, element, look, saved in looks:
            if position <= failed:
                continue
            element.look = look
            if look is not None:
                look.clear()
                look.update(saved)
        raise
    return inpainted_pages


def _mark_strokes(gray, glyph, em, wave):
    """세로쓰기 좌표에서 글줄을 따라 이어지는 가는 먹과 글자 사이의 물결 획을 찾는다."""
    ink = (gray < _PAPER_LIGHT).astype(np.uint8)

    def opened(src, height, width):
        return cv2.morphologyEx(src, cv2.MORPH_OPEN, np.ones((height, width), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)

    # 옆으로 퍼지는 접점을 끊은 뒤, 긴 직선과 휘어진 가는 획을 따로 본다.
    narrow = ink - opened(ink, 1, 2 * round(em * .1) + 1)
    straight = opened(narrow, 2 * round(em * .3) + 1, 1)
    reach = 2 * round(em * .4) + 1
    near = cv2.dilate(glyph.astype(np.uint8), np.ones((reach, 3), np.uint8))
    found = np.zeros_like(ink)
    for strokes in (straight, narrow):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if h < .7 * em or h < 3 * w or w > .4 * em or not .04 * em <= area / h <= .2 * em:
                continue
            if min(x, ink.shape[1] - x - w) < .1 * em:
                continue
            # 적어도 한 끝은 흰 바탕에서 끝나야 한다.
            if not ((y > 0 and not ink[y - 1, x:x + w].any())
                    or (y + h < len(ink) and not ink[y + h, x:x + w].any())):
                continue
            roi = np.s_[y:y + h, x:x + w]
            part = labels[roi] == i
            if glyph[roi][part].mean() >= _SHAPED_MIN_INK:
                continue
            if not near[roi][part].any():
                # 한 줄을 차지하는 긴 획은 한 글자 간격의 이웃 줄로 정렬을 확인한다.
                columns = (x - round(em), x + round(em))
                if h < em or not any(glyph[:, max(0, col - w):col + w + 1].any()
                                     for col in columns if 0 <= col < ink.shape[1]):
                    continue
            # 직선 끝에서 가늘어진 그림 선은 따라가지 않는다.
            if strokes is straight:
                widths = part.sum(axis=1)
                part[widths < .5 * np.median(widths)] = False
            found[roi][part] = 1
    if wave:
        # 글자 마스크의 양 끝 사이에 든 굽은 획을 잇는다.
        bridge = cv2.morphologyEx(glyph.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((reach, 1), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        gaps = ink & bridge & ~glyph.astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if h > .3 * em and h > w and w < .4 * em and area > .05 * em * h:
                found[labels == i] = 1
    return found


def _add_mark_strokes(image, mask, element, box, glyph, fill):
    """원문에 장음·물결이 있는 글 상자 안에서 놓친 획과 밝은 테두리를 더한다."""
    text = element.original_text or ''
    wave = any(c in '～〜~' for c in text)
    if glyph is None or not (wave or any(c in 'ーｰ─━―' for c in text)):
        return
    clipped = _clip_coords_to_image(image, element.text_box)
    if clipped is None:
        return
    x, y, r, b = clipped
    gray = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_RGB2GRAY)
    local = glyph[y - box[1]:b - box[1], x - box[0]:r - box[0]]
    em = _source_size(element) or min(gray.shape)
    if em < 5 or local.shape != gray.shape or (gray >= _PAPER_LIGHT).mean() < _PAPER_MIN_LIGHT:
        return
    marks = (_mark_strokes(gray, local, em, wave) if b - y >= r - x
             else _mark_strokes(gray.T, local.T, em, wave).T)
    if not marks.any():
        return
    region = mask[y:b, x:r]
    # 단색 바탕에서 획을 이미 덮었으면 테두리를 넓히지 않는다.
    if (element.look or {}).get("basis") == "plain" and not marks[region == 0].any():
        return
    size = 2 * _GLYPH_DILATE_PX + 1
    grown = cv2.dilate(marks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    add = (marks > 0) | ((grown > 0) & (gray >= _PAPER_LIGHT))
    if fill is None:
        region[add] = 255
    else:
        fill[0][y:b, x:r] |= add


# 원문 글의 처음이나 끝에 적힌 줄표의 획을 원고에서 따라가는 기준 (_dash_stroke, 길이는 글자 크기의 배)
_DASH_MAX = 6                 # 획의 길이 상한
_DASH_CHARS = "ー―—─━–−－-"
_DASH_STROKE = (0.045, 0.25)  # 획의 굵기
_DASH_SHORTEST = 0.5          # 획의 길이 하한
_DASH_LEAN = 0.45             # 글줄에서 옆으로 기우는 몫의 상한 (약 24도)
_DASH_BEND = 0.08             # 획이 곧은 선에서 벗어나는 폭의 상한
_DASH_GAP = 0.15              # 획을 가로지르는 그림 선의 굵기 상한
_DASH_SIDE = (0.2, 1.2)       # 줄표가 든 글줄 쪽 상자 변에서 떨어진 거리
_DASH_OFF = 0.3               # 곁 글자의 가운데에서 비켜난 거리의 상한
_DASH_DARK = 110              # 획은 이 밝기 이하이고
_DASH_CONTRAST = 50           # 양옆이 이만큼 더 밝다


def _dash_chains(dark, widest, gap):
    """위에서 아래로 이어지는 고른 굵기의 획들 [(첫 줄, 줄마다 (왼쪽, 오른쪽))] — widest보다 넓은 줄에서 끊고, 가로지르는 그림 선에
    끊긴 획은 gap줄 안에서 곧게 이어지면 하나로 잇는다."""
    turns = np.diff(np.pad(dark.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (rows, lefts), (_, rights) = np.nonzero(turns > 0), np.nonzero(turns < 0)
    narrow = rights - lefts <= widest
    chains, live, grown, last = [], [], [], -1
    for row, a, b in zip(*(v[narrow].tolist() for v in (rows, lefts, rights))):
        if row != last:
            live, grown, last = grown if row == last + 1 else [], [], row
        chain = None
        for one in live:  # 바로 윗줄에서 맞닿고 굵기가 비슷한 획 가운데 가장 긴 것
            left, right = one[1][-1]
            if left > b:
                break
            if a <= right and (chain is None or len(one[1]) > len(chain[1])):
                widths = sorted(r - q for q, r in one[1][-9:])
                usual = (widths[len(widths) // 2] + widths[(len(widths) - 1) // 2]) / 2
                if .5 <= (b - a) / usual <= 1.8:
                    chain = one
        if chain is None:
            chain = (row, [])
            chains.append(chain)
        else:
            live = [c for c in live if c is not chain]
        chain[1].append((a, b))
        grown.append(chain)
    joined, near = [], []  # near: 아래에서 시작하는 획이 이어질 수 있는 것
    for row, runs in chains:
        near = [c for c in near if row - c[0] - len(c[1]) <= gap]
        above = [c for c in near if row >= c[0] + len(c[1])] if len(runs) >= gap // 2 else []
        if above:
            (left, right), usual = runs[0], np.median(np.diff(runs))
        for start, before in above:
            skipped, tail = row - start - len(before), np.array(before[-4 * gap:])
            width = np.median(tail[:, 1] - tail[:, 0])
            if not .5 <= usual / width <= 1.8:
                continue
            lean, base = np.polyfit(np.arange(len(tail)), tail.mean(axis=1), 1)
            if abs(base + lean * (len(tail) + skipped) - (left + right) / 2) <= max(1.5, .5 * width):
                path = [int(round(base + lean * (len(tail) + i) - width / 2)) for i in range(skipped)]
                path = [(left, left + max(1, int(round(width)))) for left in path]
                if all(dark[row - skipped + i, max(0, p):q].mean() >= .5 for i, (p, q) in enumerate(path)):
                    before.extend(path + runs)
                    break
        else:
            joined.append((row, runs))
            if len(runs) >= gap:
                near.append(joined[-1])
    return joined


def _dash_stroke(image, mask, element):
    """원문이 줄표로 시작하거나 끝나는 글에서, 지울 글자 곁에서 시작해 글줄 방향으로 곧게 뻗은 줄표 획의 자리 [(칸, 획)].

    굵기가 고르고 양옆보다 뚜렷이 어두운 획이 지울 곳(mask) 안에서, 첫 줄이나 마지막 줄 글자의 가운데에 맞춰 시작하고, 그 너머로
    지울 글자가 더 없을 때만 줄표로 본다."""
    text, em = (element.original_text or "").strip(), _source_size(element)
    if not em or em < 5 or (element.look or {}).get("polarity") == "light" or not text.strip(_DASH_CHARS + "。"):
        return []
    x, y, r, b = (int(round(v)) for v in element.text_box[:4])
    upright, found = b - y > r - x, []
    for leading, here in ((True, text[0] in _DASH_CHARS), (False, text.rstrip("。")[-1] in _DASH_CHARS)):
        if not here:
            continue
        far, side = int(_DASH_MAX * em), int(em)
        before, after = (far, 0) if leading else (0, far)
        box = (x - side, y - before, r + side, b + after) if upright else (x - before, y - side, r + after, b + side)
        window = _clip_coords_to_image(image, box)
        if window is None:
            continue
        left, top, right, bottom = window
        roi = np.s_[top:bottom, left:right]
        turn = lambda a: (a if upright else a.T)[::-1 if leading else 1]
        gray = turn(cv2.cvtColor(image[roi], cv2.COLOR_RGB2GRAY))
        cover = turn(mask[roi]) > 0
        dark = gray < _DASH_DARK + _DASH_CONTRAST // 2
        low, high = (x - left, r - left) if upright else (y - top, b - top)
        best = None
        for start, runs in _dash_chains(dark, _DASH_STROKE[1] * em, max(4, int(_DASH_GAP * em))):
            n = len(runs)
            if not _DASH_SHORTEST * em <= n <= far:
                continue
            a, z = np.array(runs).T
            width, rows, middle = float(np.median(z - a)), np.arange(n), (a + z) / 2
            if not max(2, _DASH_STROKE[0] * em) <= width <= n / 4:
                continue
            apart = middle[0] - low if upright != leading else high - middle[0]
            lean, base = np.polyfit(rows, middle, 1)
            if (not _DASH_SIDE[0] * em <= apart <= _DASH_SIDE[1] * em or abs(lean) > _DASH_LEAN
                    or np.abs(middle - lean * rows - base).max() > max(2.5, _DASH_BEND * em)):
                continue
            first = max(0, int(middle[0] - .7 * em))
            above = np.s_[max(0, start - int(.9 * em)):start, first:int(middle[0] + .7 * em)]
            letter = np.flatnonzero((dark[above] & cover[above]).any(axis=0))
            if not len(letter) or abs(first + (letter[0] + letter[-1] + 1) / 2 - middle[0]) > _DASH_OFF * em:
                continue
            stroke = np.zeros(gray.shape, bool)
            for i, (p, q) in enumerate(runs):
                stroke[start + i, p:q] = True
            head = cover[max(0, start - int(.3 * em)):start + max(3, int(.1 * em)), a[0]:z[0]]
            if head.mean() < .5:
                continue
            end, reach = start + n, int(.5 * em)
            beyond = cover[end + int(.3 * em):end + int(1.5 * em), max(0, a[-1] - reach):z[-1] + reach]
            rims = [gray[start + rows, np.clip(v, 0, gray.shape[1] - 1)] for v in (a - 4, z + 3)]
            ink = float(np.median(gray[stroke]))
            if beyond.any() or ink > _DASH_DARK or min(np.median(rim) for rim in rims) - ink < _DASH_CONTRAST:
                continue
            if best is None or stroke.sum() > best.sum():
                best = stroke
        if best is not None:
            best = best[::-1 if leading else 1]
            found.append(((left, top, right, bottom), best if upright else best.T))
    return found


def _arrow_head(part):
    """가운데의 긴 축 한쪽 끝에서만 양옆으로 갈라지는 화살촉을 찾는다."""
    h, w = part.shape
    if w < 5 or not .3 * h < w < 1.3 * h:
        return False
    third = w // 3
    shaft = part[:, third:-third].sum(axis=0)
    if shaft.max() < .75 * h:
        return False
    left, right = part[:, :third].any(axis=1), part[:, -third:].any(axis=1)
    wings = left | right
    return ((left & right).sum() >= .15 * h
            and (not wings[:h // 3].any() or not wings[-(h // 3):].any()))


def _keep_side_lines(image, mask, element, box, grown, keep_out, fill):
    """독립된 선과 화살표를 팽창·흡수한 마스크에서 빼고 고른 흰 바탕의 글만 칠한다."""
    if any(c in '←→↑↓↔↕↗↘↙↖' for c in (element.original_text or '')):
        return fill
    x1, y1, x2, y2 = box
    em = _source_size(element) or min(x2 - x1, y2 - y1)
    pad = max(4, round(2 * em))
    x, y = max(0, x1 - pad), max(0, y1 - pad)
    crop = image[y:y2 + pad, x:x2 + pad]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    roi = np.s_[y:y + len(gray), x:x + gray.shape[1]]
    region = mask[roi]
    a, b, r, d = grown
    own = np.zeros_like(gray, bool)
    own[b - y:d - y, a - x:r - x] = True
    for left, top, right, bottom in keep_out:
        other = _clip_coords_to_image(gray, (left - x, top - y, right - x, bottom - y))
        if other is not None:
            left, top, right, bottom = other
            own[top:bottom, left:right] = False
    active = own & ((region > 0) if fill is None else fill[0][roi])
    if not active.any():
        return fill
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < _PAPER_LIGHT).astype(np.uint8))
    keep = np.zeros_like(gray)
    for i in np.unique(labels[active]):
        if not i:
            continue
        a, b, w, h, area = stats[i]
        if max(w, h) < em or area > .25 * em * max(w, h):
            continue
        component = (x + a, y + b, x + a + w, y + b + h)
        if _box_overhang(component, box) < .25 * em:
            continue
        part = labels[b:b + h, a:a + w] == i
        line = max(w, h) >= 2 * em and min(w, h) < .15 * em
        if line or _arrow_head(part) or _arrow_head(part.T):
            keep[b:b + h, a:a + w][part] = 1
    if not keep.any():
        return fill
    guard = (keep > 0) | ((cv2.dilate(keep, np.ones((5, 5), np.uint8)) > 0) & (gray >= _PAPER_LIGHT))
    region[guard & own] = 0
    if fill is not None:
        fill[0][roi][guard & own] = False
        return fill
    # 흰 바탕에 남긴 그림 선을 지우기 모델이 글자 자리로 연장하지 않게 한다.
    erase = (region > 0) & own
    ring = (cv2.dilate(erase.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~erase & ~guard
    if np.count_nonzero(ring) >= _FLAT_MIN_RING and (gray[ring] >= _FLAT_LIGHT).mean() >= _FLAT_SHARE:
        page_fill = np.zeros_like(mask, bool)
        page_fill[roi] = erase
        return page_fill, _paper_median(crop, ring)
    return None


def _clean_numbered_rows(page, result, mask):
    """분리한 번호 옆의 고른 밝은 바탕에서 지운 글 안쪽에 남은 짧은 흔적만 완화한다."""
    if not page.label_boxes:
        return
    for text in page.freeform_texts:
        box = _clip_coords_to_image(result, text.text_box)
        if box is None:
            continue
        x, y, r, b = box
        if not any(top == y and 0 <= x - right < bottom - top and bottom <= b
                   for _, top, right, bottom in page.label_boxes):
            continue
        area = result[y:b, x:r]
        if not _is_grayscale(area):
            continue
        gray = cv2.cvtColor(area, cv2.COLOR_RGB2GRAY)
        low, mid, high = np.percentile(gray, [10, 50, 90])
        if mid < 160 or high - low > 48:
            continue
        _, ids, stats, _ = cv2.connectedComponentsWithStats((gray < mid - 24).astype(np.uint8))
        left, top, width, height, size = stats.T
        inner = ((left > 0) & (top > 0) & (left + width < r - x) & (top + height < b - y)
                 & (width < (b - y)) & (height < b - y) & (size >= 2))
        inner[0] = False
        # 칸선처럼 상자 밖으로 이어지는 획과 지우기 범위 밖의 그림은 건드리지 않는다.
        active = mask[y:b, x:r] > 0
        inner[ids[~active]] = False
        residual = inner[ids]
        if not residual.any() or residual.mean() > 0.08:
            continue
        expanded = cv2.dilate(residual.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        smooth = cv2.medianBlur(area, 13)
        inside = expanded & active
        area[inside] = smooth[inside]


def _restore_original_ink(page, result, model_mask, direct_mask):
    """지우기 모델이 이웃 획을 따라 그리지 않도록 합성 뒤에 보존할 원문 획만 되돌린다."""
    boxes = [*page.untouched_boxes, *page.label_boxes]
    if not boxes:
        return
    erase_boxes = [text.text_box for text in page.text_elements()]
    image = page.image_rgb
    for box in boxes:
        bounds = _clip_coords_to_image(image, box)
        if bounds is None:
            continue
        x, y, r, b = bounds
        roi = np.s_[y:b, x:r]
        if np.array_equal(result[roi], image[roi]):
            continue

        left, top = max(0, x - 3), max(0, y - 3)
        gray = cv2.cvtColor(image[top:b + 3, left:r + 3], cv2.COLOR_RGB2GRAY)
        cell = np.s_[y - top:b - top, x - left:r - left]
        background = np.median(gray[cell])
        if background < 128:  # 어두운 바탕의 흰 글씨
            gray = 255 - gray
            background = 255 - background
        ink = gray < min(200, background - 48)
        count, labels = cv2.connectedComponents(ink.astype(np.uint8))
        # 망점은 거르되 대비가 큰 점과 끊어진 가는 획은 남긴다.
        keep = np.bincount(labels.ravel(), minlength=count) >= 3
        keep[labels[gray < background - 96]] = True
        keep[0] = False
        # 두 줄의 상자가 겹쳐도 이웃 글에서 넘어온 획은 지워야 한다.
        neighbour = np.zeros_like(ink)
        for x1, y1, x2, y2 in erase_boxes:
            if x1 < r + 3 and y1 < b + 3 and x2 > left and y2 > top:
                neighbour[max(0, int(y1) - top):int(np.ceil(y2)) - top,
                          max(0, int(x1) - left):int(np.ceil(x2)) - left] = True
        neighbour[cell] = False
        keep[labels[neighbour]] = False
        strokes = keep[labels[cell]]
        if np.array_equal(result[roi][strokes], image[roi][strokes]):
            continue
        protected = cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # 팽창한 보호 획에서도 번역 상자 안의 실제 지우기 영역은 뺀다.
        for x1, y1, x2, y2 in erase_boxes:
            if x1 >= box[2] or y1 >= box[3] or x2 <= box[0] or y2 <= box[1]:
                continue
            area = np.s_[max(0, int(y1) - y):int(np.ceil(y2)) - y,
                         max(0, int(x1) - x):int(np.ceil(x2)) - x]
            if model_mask is not None:
                protected[area] &= model_mask[roi][area] == 0
            if direct_mask is not None:
                protected[area] &= ~direct_mask[roi][area]
        result[roi][protected] = image[roi][protected]


def _bubble_regions(page_data, bubble_pad):
    return [(_expand_box_within(b.text_element.text_box, bubble_pad, b.bubble_box), b.bubble_box)
            for b in page_data.speech_bubbles]


def _bubble_glyphs(page_data, text_mask_model, bubble_erase_entries):
    bubble_boxes = [_clip_coords_to_image(page_data.image_rgb, expanded_box) for expanded_box, _ in bubble_erase_entries]
    bubble_entries = [(bubble.text_element, box) for bubble, box in zip(page_data.speech_bubbles, bubble_boxes)
                      if box is not None]
    bubble_glyphs = _glyph_masks(text_mask_model, page_data.image_rgb, [box for _, box in bubble_entries])
    return bubble_boxes, bubble_entries, bubble_glyphs


def _crop_glyphs(page_data, text_mask_model, bubble_erase_entries):
    bubble_crops = [_bubble_crop_box(page_data.image_rgb, bubble_box) for _, bubble_box in bubble_erase_entries]
    valid_crops = [box for box in bubble_crops if box is not None]
    crop_glyphs = _glyph_masks(text_mask_model, page_data.image_rgb, valid_crops)
    return bubble_crops, crop_glyphs


def _guard_flat_box(crop):
    """흰 종이·먹칠의 표면과 글자 주변이 고르면 기존 상자 지우기를 유지한다."""
    if min(crop.shape[:2]) < 8:
        return False
    ring = np.concatenate((crop[:2].reshape(-1, 3), crop[-2:].reshape(-1, 3),
                           crop[2:-2, :2].reshape(-1, 3), crop[2:-2, -2:].reshape(-1, 3)))
    color = np.median(ring, axis=0).astype(np.int16)
    if np.ptp(color) > 4 or not (int(color.min()) >= 225 or int(color.max()) <= 40):
        return False
    if np.max(np.abs(ring.astype(np.int16) - color)) > 4:
        return False
    near = np.abs(crop.astype(np.int16) - color).max(axis=2) <= 4
    return float(near.mean()) >= .67 and np.max(np.ptp(crop, axis=2)) <= 4


def _weak_freeform_holds(page, entries, glyphs, has_mask_model):
    """모양을 못 잰 자동 바깥글 중 이웃 raw 상자와 분리된 것만 지우지 않는다.

    직접 넣었거나 번역문을 고친 글은 사용자가 글이 있다고 확인한 자리라 지운다. 글자색 · 크기 · 줄 나누기처럼 모양만 정한 글은
    지울 곳을 알려 준 것이 아니므로 자동 글과 똑같이 본다."""
    if not has_mask_model or len(entries) != len(glyphs):
        return {}
    names = page.line_numbers()
    if len(set(names.values())) != len(names):
        return {}
    image = page.image_rgb
    h, w = image.shape[:2]
    peers = list(page.text_elements())
    held = {}
    for (text, (left, top, right, bottom)), glyph in zip(entries, glyphs):
        key = names.get(id(text), "")
        if (not key.startswith("f") or not key[1:].isascii() or not key[1:].isdigit()
                or not text.translated_text or text.text_edited or text.line_box
                or text.bounded_piece or text.style_source_box):
            continue
        if glyph is not None:
            if glyph.dtype != np.bool_ or glyph.shape != (bottom - top, right - left) or not glyph.size:
                continue
            if float(glyph.mean()) >= _MIN_GLYPH_RATIO:
                continue
        raw = text.text_box
        if not (len(raw) == 4 and 0 <= raw[0] < raw[2] <= w and 0 <= raw[1] < raw[3] <= h):
            continue
        box = _clip_coords_to_image(image, raw)
        x, y, r, b = box
        if min(b - y, r - x) < 8 or _guard_flat_box(image[top:bottom, left:right]):
            continue
        # 교차하는 원래 글이 있으면 그 획의 소유를 추측해 잘라 내지 않는다.
        others = [_clip_coords_to_image(image, peer.text_box) for peer in peers if peer is not text]
        if any(other is not None and x < other[2] and other[0] < r and y < other[3] and other[1] < b
               for other in others):
            continue
        held[id(text)] = key, box
    return held


def _merge_shaped_erase_masks(full_page_mask, freeform_boxes, glyph_masks, bubble_boxes, bubble_masks):
    """기존 쪽 마스크에 글자 모양 마스크를 순서대로 겹친다."""
    for (x1, y1, x2, y2), glyph_mask in list(zip(freeform_boxes, glyph_masks)) + [
            (box, mask) for box, mask in zip(bubble_boxes, bubble_masks) if mask is not None]:
        if glyph_mask is not None:
            region = full_page_mask[y1:y2, x1:x2]
            np.maximum(region, glyph_mask, out=region)


def _page_erase_plan(page_data: PageData, text_mask_model, bubble_pad: int, freeform_pad: int, prepared=None):
    """한 쪽에서 지울 곳을 정하고 원문 글자 모양을 잰다. 지울 글자가 없으면 None.

    (지울 박스, 합성 소유 영역, 쪽 마스크, 말풍선 흰 바탕 칠하기 [(칠할 픽셀, 색)], 말풍선 밖 (대사, 박스),
    말풍선 밖 글자 모양 마스크, 말풍선 글의 ((대사, 박스), 글자 모양 마스크), 흑백 여부). 소유 영역 밖 픽셀은 그 패치가 절대 덮어쓰지 않는다 — 공유 마스크 때문에 큰 패치
    (축소→복원으로 화질이 떨어진 것)가 이웃 말풍선 영역을 흐릿한 버전으로 덮어쓰는 사고를 막는다.
    """
    all_coords_to_erase = []
    own_regions = []
    bubble_erase_entries = _bubble_regions(page_data, bubble_pad) if prepared is None else prepared[0]
    for bubble, (expanded_box, bubble_box) in zip(page_data.speech_bubbles, bubble_erase_entries):
        bubble.text_element.ruled_box = None
        all_coords_to_erase.append(expanded_box)
        own_regions.append([
            min(expanded_box[0], bubble_box[0]),
            min(expanded_box[1], bubble_box[1]),
            max(expanded_box[2], bubble_box[2]),
            max(expanded_box[3], bubble_box[3]),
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
    freeform_glyphs = _with_wider_view(text_mask_model, page_data.image_rgb, freeform_entries, freeform_glyphs)
    held = _weak_freeform_holds(page_data, freeform_entries, freeform_glyphs, text_mask_model is not None)
    if held:
        page_data.erase_guard_holds = tuple(held.values())
        kept = [(entry, slot, glyph) for entry, slot, glyph in zip(freeform_entries, freeform_slots, freeform_glyphs)
                if id(entry[0]) not in held]
        removed = {slot for (text, _), slot in zip(freeform_entries, freeform_slots) if id(text) in held}
        positions = {old: new for new, old in enumerate(i for i in range(len(all_coords_to_erase)) if i not in removed)}
        all_coords_to_erase = [all_coords_to_erase[i] for i in positions]
        own_regions = [own_regions[i] for i in positions]
        freeform_entries = [entry for entry, _, _ in kept]
        freeform_slots = [positions[slot] for _, slot, _ in kept]
        freeform_glyphs = [glyph for _, _, glyph in kept]
        freeform_boxes = [box for _, box in freeform_entries]
        if not all_coords_to_erase:
            return None
    if prepared is None:
        bubble_boxes, bubble_entries, bubble_glyphs = _bubble_glyphs(page_data, text_mask_model, bubble_erase_entries)
    else:
        _, (bubble_boxes, bubble_entries, receive), (bubble_crops, receive_crops) = prepared
        bubble_glyphs = receive() if bubble_entries else []
    _measure_looks(page_data.image_rgb, freeform_entries, freeform_glyphs, freeform=True)
    _measure_looks(page_data.image_rgb, bubble_entries, bubble_glyphs)
    grayscale = prepared is not None or _is_grayscale(page_data.image_rgb)
    if not grayscale:
        _measure_tints(text_mask_model, page_data.image_rgb,
                       [element for element, _ in bubble_entries + freeform_entries])

    all_text_boxes = ([b.text_element.text_box for b in page_data.speech_bubbles]
                      + [t.text_box for t in page_data.freeform_texts]
                      + list(getattr(page_data, "untouched_boxes", []))
                      + [box for _, box in page_data.erase_guard_holds])
    # 글줄 위에서 모델이 놓치거나 상자가 자른 획. 지우는 방식은 모델이 읽은 모양(read_*)으로 정하고, 찾은 획은 마지막에 그만큼만 더 지운다
    bubble_strokes, freeform_strokes = (
        [_strokes_on_line(page_data.image_rgb, element, box, glyph,
                          [b for b in all_text_boxes if b is not element.text_box], over_art)
         for (element, box), glyph in zip(entries, glyphs)]
        for entries, glyphs, over_art in ((bubble_entries, bubble_glyphs, False), (freeform_entries, freeform_glyphs, True)))
    read_glyphs, read_freeform = bubble_glyphs, freeform_glyphs
    bubble_glyphs = [_with_strokes(glyph, box, strokes)
                     for (_, box), glyph, strokes in zip(bubble_entries, bubble_glyphs, bubble_strokes)]
    shaped_glyphs, freeform_arts = _glyphs_without_art(page_data.image_rgb, freeform_entries, freeform_glyphs)
    freeform_glyphs = [_with_strokes(glyph, box, strokes)
                       for (_, box), glyph, strokes in zip(freeform_entries, freeform_glyphs, freeform_strokes)]
    _, bubble_arts = _glyphs_without_art(page_data.image_rgb, bubble_entries, bubble_glyphs, painted=True)
    # 말풍선 밖 글자와 흰 종이 위가 아닌 말풍선 글자는 글자 모양으로, 그 밖의 말풍선 글자는 박스로 지운다 (글자를 못 찾으면 박스)
    glyph_masks = _freeform_erase_masks(page_data.image_rgb, freeform_boxes, shaped_glyphs,
                                        [_dark_letter_size(element) for element, _ in freeform_entries])
    glyph_of, read_of, strokes_of = (dict(zip((index for index, box in enumerate(bubble_boxes) if box is not None), values))
                                     for values in (bubble_glyphs, read_glyphs, bubble_strokes))
    # 흰 테두리를 두른 검은 글자가 검게 칠한 상자에 들었으면 테두리째 상자 색으로 메운다 — 흰 바탕 말풍선으로 다루지 않는다
    rim_fills = {}
    # 흰 테두리를 두른 검은 글자가 밝지 않은 바탕에 놓인 말풍선 — 테두리를 흰 종이로 보고 칠하지 않는다.
    # 검은 선으로 닫힌 흰 바탕은 글자 테두리가 아니라 작은 흰 말풍선이라 그대로 흰 종이로 다룬다
    off_paper = set()
    for index, (bubble, (expanded_box, bubble_box)) in enumerate(zip(page_data.speech_bubbles, bubble_erase_entries)):
        look = bubble.text_element.look or {}
        if look.get("polarity") == "dark" and look.get("outline"):
            rim_fill = _dark_box_rim_fill(page_data.image_rgb, expanded_box, bubble_box)
            if rim_fill is not None:
                rim_fills[index] = rim_fill
            elif (not _light_ground(page_data.image_rgb, expanded_box, bubble_box)
                  and not _lined_paper(page_data.image_rgb, expanded_box, bubble_box)):
                off_paper.add(index)
    papers = []
    for index, (expanded_box, bubble_box) in enumerate(bubble_erase_entries):
        paper = None
        if index not in rim_fills and index not in off_paper:
            glyph, font_size = read_of.get(index), _source_size(page_data.speech_bubbles[index].text_element)
            paper = _bubble_paper(page_data.image_rgb, expanded_box, bubble_box, glyph)
            paper = _without_rims(page_data.image_rgb, paper, font_size)
            paper = _rejoined_paper(page_data.image_rgb, paper, expanded_box, bubble_box, glyph, font_size)
        papers.append(paper)
    bubble_masks = _off_paper_erase_masks(page_data.image_rgb, bubble_erase_entries, bubble_boxes, bubble_glyphs, papers,
                                          [_dark_letter_size(bubble.text_element) for bubble in page_data.speech_bubbles])
    box_coords = [expanded_box for (expanded_box, _), mask in zip(bubble_erase_entries, bubble_masks) if mask is None]
    box_coords += [box for box, glyph_mask in zip(freeform_boxes, glyph_masks) if glyph_mask is None]
    full_page_mask = create_mask_from_coords(page_data.image_rgb, box_coords)
    _merge_shaped_erase_masks(full_page_mask, freeform_boxes, glyph_masks, bubble_boxes, bubble_masks)
    # 상자 곁에 남은 글자 조각(첫 글자·후리가나·떨어진 기호)도 지운다 — 다른 글자 상자는 건드리지 않는다
    fills = []
    for (ff_text, box), slot, glyph_mask, read, glyph, strokes in zip(freeform_entries, freeform_slots, glyph_masks,
                                                                      read_freeform, freeform_glyphs, freeform_strokes):
        # 독립 번호판 옆 흰 종이의 제목은 판 무늬가 번지지 않도록 종이색으로 직접 칠한다.
        x, y, r, b = map(int, ff_text.text_box)
        if any((r == left or x == right) and y <= top < bottom <= b
               for left, top, right, bottom in page_data.panel_boxes):
            paper = page_data.image_rgb[y:b, x:r]
            fill = np.zeros_like(full_page_mask, dtype=bool)
            fill[y:b, x:r] = True
            fills.append((fill, np.median(paper[[0, -1]], axis=(0, 1)).astype(np.uint8)))
            continue
        if glyph_mask is None:
            continue
        keep_out = [b for b in all_text_boxes if b is not ff_text.text_box]
        grown = _absorb_freeform_halo(page_data.image_rgb, full_page_mask, box, _source_size(ff_text),
                                      text_mask_model, keep_out)
        if grown is not None:
            all_coords_to_erase[slot] = list(grown)
            own_regions[slot] = list(grown)
        _add_mark_strokes(page_data.image_rgb, full_page_mask, ff_text, box, read, None)
        fill = _framed_paper_fill(page_data.image_rgb, full_page_mask, box, grown or box, glyph, keep_out)
        fill = _keep_side_lines(page_data.image_rgb, full_page_mask, ff_text, box, grown or box, keep_out, fill)
        found = ([strokes] if strokes is not None else []) + _dash_stroke(page_data.image_rgb, full_page_mask, ff_text)
        areas = _erase_strokes(page_data.image_rgb, full_page_mask, found, keep_out, paper=fill)
        _widen(all_coords_to_erase, slot, areas)
        _widen(own_regions, slot, areas)
        if fill is not None:
            fills.append(fill)
    # 박스 곁에 남은 후리가나·첨자 같은 미탐지 글자 조각을 마스크로 흡수 — 글자 모양 모델로 그림 선은 거른다
    if prepared is None:
        bubble_crops, crop_glyphs = _crop_glyphs(page_data, text_mask_model, bubble_erase_entries)
    else:
        crop_glyphs = receive_crops() if receive_crops else []
    crop_glyphs = iter(crop_glyphs)
    crop_masks = []
    absorbed_pieces = []
    drawn_pieces = []
    for bubble, (expanded_box, bubble_box), crop_box in zip(page_data.speech_bubbles, bubble_erase_entries, bubble_crops):
        glyph = next(crop_glyphs) if crop_box is not None else None
        crop_masks.append(glyph)
        absorbed_pieces.append(_absorb_residual_ink(page_data.image_rgb, full_page_mask, expanded_box, bubble_box, glyph,
                                                    _source_size(bubble.text_element), drawn_pieces))
    # 흰 바탕 말풍선은 지울 곳을 흰 바탕 안으로 줄인다 — 글자 모양으로 지우는 말풍선은 삐져나온 곳을 따로 다루지 않는다
    erase_text_boxes = ([b.text_element.text_box for b in page_data.speech_bubbles]
                        + [t.text_box for t in page_data.freeform_texts])
    fill_of = {}
    boxed = []  # 칠하지도 글자 모양으로 줄이지도 못해 상자째 지울 글
    unpainted = {index: box for index, box in enumerate(bubble_boxes + freeform_boxes) if box is not None}
    for index, (paper, bubble_mask, absorbed) in enumerate(zip(papers, bubble_masks, absorbed_pieces)):
        fill = wide_paper = None
        expanded_box, bubble_box = bubble_erase_entries[index]
        other_texts = erase_text_boxes[:index] + erase_text_boxes[index + 1:]
        element = page_data.speech_bubbles[index].text_element
        font_size = _source_size(element)
        held_texts = erase_text_boxes if _box_is_tight(element) else other_texts
        if bubble_mask is None and index not in rim_fills and _box_overhang(expanded_box, bubble_box) >= _PAPER_WIDE_MIN:
            # 말풍선 일부만 탐지돼 글자 상자가 말풍선 상자 밖으로 나간 글 — 밖으로 나간 자리도 같은 흰 바탕이면 칠해서 지운다.
            # 넓혀 찾은 흰 바탕으로 칠할 수 없으면 말풍선 상자 안만 보는 원래 방식으로 돌아간다
            wide_paper = _bubble_paper(page_data.image_rgb, expanded_box, bubble_box, read_of.get(index), wide=True)
            wide_paper = _without_rims(page_data.image_rgb, wide_paper, font_size)
            fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, wide_paper, spill=True, absorbed=absorbed,
                                      keep_text_outside=True, text_boxes=held_texts, font_size=font_size)
        if fill is None:
            wide_paper = None
            fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, paper, spill=bubble_mask is None, absorbed=absorbed,
                                      text_boxes=held_texts, font_size=font_size)
        if fill is None and paper is not None and not _paper_closed(paper.interior):
            # 테두리 선의 가는 틈으로 흰 바탕이 밖으로 샌 말풍선 — 틈을 막은 흰 바탕으로 한 번 더 본다
            fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, _gap_sealed(paper), spill=bubble_mask is None,
                                      absorbed=absorbed, text_boxes=held_texts, font_size=font_size)
        if fill is None and bubble_mask is None and bubble_boxes[index] is not None and index not in rim_fills:
            others = other_texts + list(page_data.untouched_boxes)
            fill = _ruled_paper_fill(page_data.image_rgb, full_page_mask, paper, bubble_boxes[index], others,
                                     page_data.speech_bubbles[index].text_element)
        if fill is None and paper is not None and bubble_mask is None and index not in rim_fills:
            # 종이 밖 옅은 톤까지 흰 바탕으로 이어진 글 — 종이만 갈라 칠하고, 그래도 고르지 않은 종이는 글자만 지운다
            for part, letters_only in ((_tone_parted(page_data.image_rgb, paper), False), (paper, True)):
                fill = fill or _bubble_paper_fill(page_data.image_rgb, full_page_mask, part, spill=True, absorbed=absorbed,
                                                  text_boxes=held_texts, letters_only=letters_only,
                                                  font_size=font_size)
        if bubble_mask is None and index not in rim_fills:
            others = bubble_boxes[:index] + bubble_boxes[index + 1:] + freeform_boxes
            if fill is None and bubble_boxes[index] is not None:
                if not _narrow_to_letters(page_data.image_rgb, full_page_mask, bubble_boxes[index], read_of.get(index),
                                          others):
                    boxed.append(index)
            _keep_crossing_ink(page_data.image_rgb, paper, bubble_crops[index], crop_masks[index],
                               full_page_mask, fill, others, absorbed, font_size)
            _keep_spilled_outline(wide_paper, full_page_mask, fill, others)
            _keep_drawings(wide_paper or paper, bubble_crops[index], crop_masks[index], full_page_mask, fill, others,
                           font_size)
            _keep_spokes(paper, bubble_box, bubble_crops[index], crop_masks[index], full_page_mask, fill, others)
        if index not in rim_fills:
            _add_mark_strokes(page_data.image_rgb, full_page_mask, page_data.speech_bubbles[index].text_element,
                              bubble_boxes[index], read_of.get(index), fill)
        if fill is not None:
            fill_of[index] = fill
            unpainted.pop(index, None)
    for index in boxed:  # 굵은 획이 말풍선을 갈라 흰 바탕을 찾지 못한 글 — 상자째 지우면 테두리까지 사라진다
        element, box = page_data.speech_bubbles[index].text_element, unpainted.pop(index)
        expanded_box, bubble_box = bubble_erase_entries[index]
        split = _split_paper(page_data.image_rgb, box, bubble_box, read_of.get(index), _source_size(element))
        fill = _split_paper_fill(page_data.image_rgb, full_page_mask, split, absorbed_pieces[index], unpainted.values(),
                                 _source_size(element))
        if fill is None:
            shapes = np.zeros_like(full_page_mask)
            _merge_shaped_erase_masks(shapes, freeform_boxes, glyph_masks, [], [])
            shaped = {len(bubble_boxes) + i for i, glyph_mask in enumerate(glyph_masks) if glyph_mask is not None}
            fill = _narrow_to_floating(page_data.image_rgb, full_page_mask, box, read_of.get(index), _source_size(element),
                                       [other for i, other in unpainted.items() if i not in shaped], shapes)
        if fill is None and strokes_of[index] is not None:  # 글줄에서 찾은 획까지 글자로 치고 한 번 더 본다
            others = bubble_boxes[:index] + bubble_boxes[index + 1:] + freeform_boxes
            if not _narrow_to_letters(page_data.image_rgb, full_page_mask, box, glyph_of[index], others):
                paper = _bubble_paper(page_data.image_rgb, expanded_box, bubble_box, glyph_of[index])
                paper = _without_rims(page_data.image_rgb, paper, _source_size(element))
                fill = _bubble_paper_fill(page_data.image_rgb, full_page_mask, paper, spill=True, absorbed=absorbed_pieces[index],
                                          text_boxes=erase_text_boxes[:index] + erase_text_boxes[index + 1:],
                                          font_size=_source_size(element))
        if fill is None:  # 상자에 그림이 많이 섞였다 — 글자와 그 곁만 지운다
            unpainted[index] = box
            others = bubble_boxes[:index] + bubble_boxes[index + 1:] + freeform_boxes
            _narrow_to_letters(page_data.image_rgb, full_page_mask, box, read_of.get(index), others,
                               _source_size(element) or 0)
        else:
            fill_of[index] = fill
    for index, strokes in strokes_of.items():
        if strokes is not None:
            areas = _erase_strokes(page_data.image_rgb, full_page_mask, [strokes],
                                   erase_text_boxes[:index] + erase_text_boxes[index + 1:], fill_of.get(index))
            _widen(all_coords_to_erase, index, areas)
            _widen(own_regions, index, areas)
    fills.extend(fill_of.values())
    for index, rim_fill in rim_fills.items():
        if bubble_boxes[index] is not None:  # 메우고 나면 글자 상자 안에는 지우기 모델이 지울 것이 없다
            x1, y1, x2, y2 = bubble_boxes[index]
            full_page_mask[y1:y2, x1:x2] = 0
        fills.append(rim_fill)
    _spare_art(full_page_mask, fills, freeform_entries + bubble_entries, list(freeform_glyphs) + list(bubble_glyphs),
               freeform_arts + bubble_arts, all_text_boxes)
    # 글자 곁에서 주운 그림 조각은 지우는 방식을 정하는 데만 쓰고 지우지 않는다
    for x, y, piece in drawn_pieces:
        for area in (full_page_mask, *(fill for fill, _ in fills)):
            area[y:y + piece.shape[0], x:x + piece.shape[1]][piece] = 0
    return all_coords_to_erase, own_regions, full_page_mask, fills, freeform_entries, freeform_glyphs, (bubble_entries, bubble_glyphs), grayscale


def _covered_pixels(region):
    """상자가 조금이라도 걸친 화소까지 담은 정수 상자 — 오른쪽과 아래 끝을 버리면 마지막 한 줄이 지워지지 않는다."""
    x1, y1, x2, y2 = region
    return int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))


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
        ox1, oy1, ox2, oy2 = _covered_pixels(own_region)
        if not full_page_mask[max(ctx_y1, oy1):min(ctx_y2, oy2), max(ctx_x1, ox1):min(ctx_x2, ox2)].any():
            continue  # 지우기 모델에 맡길 화소가 없다 (흰 바탕 칠하기로 끝난 말풍선)

        patches.append((image_rgb[ctx_y1:ctx_y2, ctx_x1:ctx_x2], full_page_mask[ctx_y1:ctx_y2, ctx_x1:ctx_x2],
                        (ctx_x1, ctx_y1, ctx_x2, ctx_y2), own_region))
    return patches


def _paste_patch(page_rgb, inpainted_patch, patch_mask, coords, own_region, *, grayscale=False):
    """지운 패치를 쪽에 붙인다 — 마스크 ∩ 자기 소유 영역 픽셀만 교체해 글자 주변 원본 그림을 보존하고,
    다른 박스 영역을 (화질이 다른) 이 패치 결과로 덮어쓰지 않는다."""
    ctx_x1, ctx_y1, ctx_x2, ctx_y2 = coords
    h, w = ctx_y2 - ctx_y1, ctx_x2 - ctx_x1
    if inpainted_patch.shape[0] != h or inpainted_patch.shape[1] != w:
        if grayscale:
            inpainted_patch = cv2.cvtColor(cv2.cvtColor(inpainted_patch, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            grayscale = False
        inpainted_patch = cv2.resize(inpainted_patch, (w, h), interpolation=cv2.INTER_LANCZOS4)

    region = page_rgb[ctx_y1:ctx_y2, ctx_x1:ctx_x2]
    ox1, oy1, ox2, oy2 = _covered_pixels(own_region)
    sy1 = max(0, oy1 - ctx_y1)
    sy2 = min(h, oy2 - ctx_y1)
    sx1 = max(0, ox1 - ctx_x1)
    sx2 = min(w, ox2 - ctx_x1)
    if sy2 <= sy1 or sx2 <= sx1:
        return
    roi = np.s_[sy1:sy2, sx1:sx2]
    active = patch_mask[roi] > 127
    dst, src = region[roi], inpainted_patch[roi]
    if grayscale:  # 실제 붙일 사각에서만 지우기 모델이 만든 옅은 색을 없앤다.
        src = cv2.cvtColor(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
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
    패딩은 이미지와 마스크 모두 가장자리 복제 — 끝줄에 걸친 글자는 이미지에서 획이 길게 늘어나므로 그 자리도 지울 곳이다.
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
        mask_small, 0, target_size - new_h, 0, target_size - new_w, cv2.BORDER_REPLICATE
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


def _stack_canvases(canvases, pinned):
    """바이트 캔버스는 고정 메모리에 바로 모아 다음 묶음 준비와 전송을 겹친다."""
    if pinned and all(c.dtype == np.uint8 for c in canvases):
        batch = torch.empty((len(canvases), *canvases[0].shape), dtype=torch.uint8, device="cpu", pin_memory=True)
        np.stack(canvases, out=batch.numpy())
        return batch
    return torch.from_numpy(np.stack(canvases))


def erase_patches_in_batch(lama_model, patch_mask_list, target_size=512, *, collected=None):
    """(이미지, 마스크) 조각 리스트를 받아 일괄적으로 텍스트를 제거합니다. target_size는 가장 작은 캔버스의 한 변."""
    if not patch_mask_list:
        return []

    logger.info(f"총 {len(patch_mask_list)}개의 텍스트 조각을 미니 배치로 나누어 Inpainting 시작...")

    all_output_patches = [None] * len(patch_mask_list)
    cuda_bytes = str(getattr(lama_model, "device", "")).startswith("cuda")
    if cuda_bytes:
        divisor = torch.tensor(255.0, dtype=torch.float32, device=lama_model.device)

    pending = None

    def collect(batch):
        indexes, output, metas, ready = batch
        if ready is not None:
            ready.synchronize()
        for index, canvas_out, (w, h, new_w, new_h, scale) in zip(indexes, output.numpy(), metas):
            crop = canvas_out[:new_h, :new_w]
            if scale < 1.0:
                crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LANCZOS4)
            elif ready is not None:
                # 작은 조각 때문에 고정 메모리 묶음 전체를 계속 잡아 두지 않는다.
                crop = crop.copy()
            all_output_patches[index] = crop
        if collected is not None:
            collected(indexes, all_output_patches)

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

        raw = _stack_canvases(img_canvases, cuda_bytes).permute(0, 3, 1, 2)
        masks = _stack_canvases(mask_canvases, cuda_bytes).unsqueeze(1)
        if cuda_bytes and raw.dtype == masks.dtype == torch.uint8:
            # 텐서로 나누면 가능한 모든 바이트 값에서 CPU 계산과 일치한다.
            # CUDA에서 상수로 나누면 역수를 곱하는 계산으로 바뀔 수 있다.
            img_batch = raw.to(lama_model.device, non_blocking=True).float().div_(divisor)
            mask_batch = (masks.to(lama_model.device, non_blocking=True) > 127).float()
        else:
            img_batch = raw.float().div_(255.0).to(lama_model.device)
            mask_batch = torch.from_numpy((masks.numpy() > 127).astype(np.float32)).to(lama_model.device)

        with torch.inference_mode():
            inpainted_batch = lama_model.model(img_batch, mask_batch)

        output = (
            inpainted_batch.clamp(0, 1)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
        )
        # 같은 스트림에서 받은 직후의 이벤트만 기다린다. 다음 추론을 먼저 제출해 CPU 대기를 줄인다.
        ready = None
        if output.is_cuda:
            stream = torch.cuda.current_stream(output.device)
            output = output.to("cpu", non_blocking=True)
            ready = stream.record_event()
        else:
            output = output.cpu()
        if pending is not None:
            collect(pending)
        if ready is None:
            collect((indexes, output, metas, ready))
            pending = None
        else:
            pending = indexes, output, metas, ready

    if pending is not None:
        collect(pending)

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
