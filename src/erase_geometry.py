"""페이지와 말풍선 상자에 맞춰 지우기 좌표를 재는 계산."""

import numpy as np


def clip_coords_to_image(image, coords):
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


def bubble_crop_box(image_rgb, bubble_box):
    """_absorb_residual_ink가 보는 말풍선 크롭과 같은 (x1, y1, x2, y2), 너무 작으면 None."""
    img_h, img_w = image_rgb.shape[:2]
    x1, y1 = max(0, int(bubble_box[0])), max(0, int(bubble_box[1]))
    x2, y2 = min(img_w, int(bubble_box[2])), min(img_h, int(bubble_box[3]))
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 8 else None


def box_overhang(text_box, bubble_box):
    """글자 상자가 말풍선 상자의 네 변을 넘어 나간 길이 가운데 가장 큰 값 (px)."""
    return max(bubble_box[0] - text_box[0], bubble_box[1] - text_box[1],
               text_box[2] - bubble_box[2], text_box[3] - bubble_box[3])


def expand_box_within(text_box, pad, outer_box=None, border_keep=2):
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
