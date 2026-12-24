"""말풍선 밖 원문 획의 채움과 테를 지운 바탕에 대조한다."""
from dataclasses import replace

import cv2
import numpy as np

from src import config
from src.font_strokes import hollow_font


def _sections(ink, ground, labels, spans, size):
    """양쪽 바깥 띠가 한 덩어리로 이어지는 획 단면을 안쪽부터 읽는다."""
    rows, cuts = np.where(np.diff(ink >= 140, axis=1))
    if len(cuts) < 6:
        return np.empty((0, 6))
    edges = np.lib.stride_tricks.sliding_window_view(cuts + 1, 6)
    y = rows[:-5]
    outer_l, rim_l, body, rim_r, outer_r = np.diff(edges, axis=1).T
    keep = ((rows[5:] == y) & (body >= max(6, .10 * size)) & (body <= .65 * size)
            & (np.minimum(rim_l, rim_r) >= 2) & (np.maximum(rim_l, rim_r) <= .36 * size)
            & (np.minimum(outer_l, outer_r) >= 2) & (np.maximum(outer_l, outer_r) <= .36 * size))
    y = y[keep, None]
    x = (edges[keep, 1:] + edges[keep, :-1]) // 2
    left, _, center, _, right = labels[y, x].T
    values = ink[y, x].astype(float)
    change = values - ground[y, x]
    match = ((left == right) & (left != center) & (spans[left] >= 1.8 * size)
             & (values[:, ::2].min(axis=1) >= 185) & (values[:, 1::2].max(axis=1) <= 90)
             & (change[:, ::2].min(axis=1) >= 50))
    return np.column_stack((values[:, 2], values[:, 1::2].mean(axis=1), values[:, [0, 4]].mean(axis=1),
                            (rim_l + rim_r)[keep] / 4, (outer_l + outer_r)[keep] / 4, left))[match]


def _open_letters(labels, band, size):
    """띠가 에워싼 글자마다 안이 비어 있는지 본다. 획 사이만 빈 글자는 획이 곧 글자다."""
    _, letters, stats, _ = cv2.connectedComponentsWithStats((~band).astype(np.uint8), connectivity=4)
    x, y, width, height, area = stats.T
    whole = ((np.maximum(width, height) >= size) & (x > 0) & (y > 0)
             & (x + width < band.shape[1]) & (y + height < band.shape[0]))
    whole[0] = False
    if not whole.any():
        return True
    hollow = np.bincount(letters[(labels > 0) & ~band], minlength=len(stats)) / area
    return np.median(hollow[whole]) >= .3


def _double(ink, ground, size):
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink >= 140).astype(np.uint8))
    spans = stats[:, 2:4].max(axis=1)
    samples = np.vstack((_sections(ink, ground, labels, spans, size),
                         _sections(ink.T, ground.T, labels.T, spans, size)))
    if len(samples) < max(24, 1.25 * size) or not _open_letters(labels, np.isin(labels, samples[:, 5]), size):
        return None
    return np.median(samples[:, :5], axis=0)


def _screen_tone(gray, ground):
    """망점의 평균색과 그 옆에 붙은 어두운 선을 따로 잰다."""
    smooth = cv2.blur(gray, (3, 3)).astype(float)
    changed = ground - smooth > 40
    if changed.mean() < .15:
        return None
    kernel = np.ones((3, 3), np.uint8)
    steady = changed & (cv2.dilate(smooth, kernel) - cv2.erode(smooth, kernel) < 30)
    if steady.mean() < .05:
        return None
    tone = np.median(smooth[steady])
    if not 95 < tone < 190:
        return None
    body = changed & (np.abs(smooth - tone) <= 15)
    core = cv2.erode(body.astype(np.uint8), kernel).astype(bool)
    if core.mean() < .05 or np.median(np.abs(gray[core] - smooth[core])) < 20:
        return None
    border = cv2.dilate(body.astype(np.uint8), kernel, iterations=3).astype(bool)
    dark = border & changed & (smooth < tone - 60)
    if dark.sum() < .10 * body.sum():
        return None
    depth = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5)
    width = 2 * np.median(depth[dark & (depth == cv2.dilate(depth, kernel))])
    return np.median(smooth[core]), np.median(gray[dark]), None, width, 0


def _neutral(value):
    return (int(round(value)),) * 3


def source_layers(original, background, element, font_path, style):
    """독립된 채움과 테가 보일 때만 원문에서 잰 색과 폭을 쓴다."""
    look = element.look or {}
    size = element.font_size
    if (original is None or original.shape[:2] != background.shape or not size or element.look_chosen or style.item_colors
            or any(look.get(k) for k in ("white", "tint", "rim_tint", "item_looks", "row_looks"))):
        return style
    x, y, u, v = (max(0, int(n)) for n in element.text_box[:4])
    crop = original[y:v, x:u]
    if min(crop.shape[:2]) < 8 or np.mean(np.ptp(crop, axis=2) > 15) > .01:
        return style
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    ground = cv2.blur(background[y:v, x:u], (3, 3))
    enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    clean = cv2.resize(ground, None, fx=2, fy=2)
    dark = _double(255 - enlarged, 255 - clean, size)
    light = _double(enlarged, clean, size)
    hollow = hollow_font(font_path)[0]
    if dark is not None and light is not None:
        return style
    if dark is not None:
        dark[:3] = 255 - dark[:3]
        layers = dark
    elif light is not None:
        layers = light
    elif hollow and not look.get("polarity") and not look.get("outline"):
        layers = _screen_tone(gray, ground)
    else:
        return style
    if layers is None:
        return style
    fill, rim, outer, first, second = layers
    scale = float(config.FREEFORM_RIM_SCALE)
    width = min(8.0, .12 * size, float(first + second)) * scale
    share = float(first / (first + second))
    return replace(style, color=_neutral(fill), stroke_color=_neutral(rim), stroke_width=2 * width,
                   outer_color=_neutral(outer) if outer is not None else None, inner_share=share, hollow_body=hollow)
