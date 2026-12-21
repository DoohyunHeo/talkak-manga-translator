"""RGB 표본과 Lab 좌표에서 원래 색의 차이를 비교한다."""

import cv2
import numpy as np

_TINT_AB_RADIUS = (18.0, 0.5)   # 몸통색으로 치는 (a, b) 거리 — 최소값, 몸통 채도 대비 몫
_TINT_CHROMA_FLOOR = (10.0, 0.4)  # 몸통색으로 치는 최소 채도 — 최소값, 몸통 채도 대비 몫
_TINT_SAME_LIGHTNESS = 40.0     # 마스크에서 몸통색 영역으로 치는 밝기 차

def is_grayscale(image_rgb):
    """여덟 화소 간격으로 원고의 색 채널 차이를 검사한다."""
    sample = image_rgb[::8, ::8].astype(np.int16)
    return bool(np.abs(sample[..., 0] - sample[..., 1]).max() < 8
                and np.abs(sample[..., 1] - sample[..., 2]).max() < 8)

def _lab_planes(crop_rgb):
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] * (100.0 / 255.0), lab[..., 1] - 128.0, lab[..., 2] - 128.0

_TINT_RIM_SAME_LIGHTNESS = 30.0   # 테두리 색으로 치는 밝기 차

def _near_color(L, a, b, chroma, color, lightness):
    """몸통색(color, Lab)과 같은 색으로 치는 화소."""
    body_c = float(np.hypot(color[1], color[2]))
    return ((np.hypot(a - color[1], b - color[2]) <= max(_TINT_AB_RADIUS[0], _TINT_AB_RADIUS[1] * body_c))
            & (chroma >= max(_TINT_CHROMA_FLOOR[0], _TINT_CHROMA_FLOOR[1] * body_c)) & (np.abs(L - color[0]) <= lightness))

def distinct_tints(first, second):
    """원고의 채움이나 테두리에 서로 다른 색을 남길 근거가 있는지 본다."""
    for key, gap in (("tint", _TINT_SAME_LIGHTNESS), ("rim_tint", _TINT_RIM_SAME_LIGHTNESS)):
        a, b = first.get(key), second.get(key)
        if not a or not b:
            # 한쪽에서만 확인된 색을 다른 쪽에 덮어쓰거나 지우지 않는다.
            if bool(a) != bool(b):
                return True
            continue
        if a.get("fill") != b.get("fill"):
            return True
        lab = _lab_planes(np.array([[a["rgb"], b["rgb"]]], np.uint8))
        left, right = (tuple(float(plane[0, i]) for plane in lab) for i in range(2))
        if not any(_near_color(*p, np.hypot(*p[1:]), q, gap) for p, q in ((left, right), (right, left))):
            return True
    # 무채색의 극성 차이만으로는 조각 맞추기를 끄지 않는다.
    return False


TINT_AB_RADIUS = _TINT_AB_RADIUS
TINT_CHROMA_FLOOR = _TINT_CHROMA_FLOOR
TINT_SAME_LIGHTNESS = _TINT_SAME_LIGHTNESS
lab_planes = _lab_planes
TINT_RIM_SAME_LIGHTNESS = _TINT_RIM_SAME_LIGHTNESS
near_color = _near_color
