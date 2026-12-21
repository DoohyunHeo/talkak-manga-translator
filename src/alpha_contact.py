"""식자 레이어 두 개의 실제 알파가 맞닿는지 계산한다."""

import numpy as np


def alpha_mask(layer):
    return np.asarray(layer.layer.getchannel("A")) > 0


def touches(layer, others):
    x, y = layer.paste_x, layer.paste_y
    alpha = None
    for other in others:
        if other.layer is None:
            continue
        u, v = other.paste_x, other.paste_y
        left, top = max(x, u), max(y, v)
        right = min(x + layer.layer.width, u + other.layer.width)
        bottom = min(y + layer.layer.height, v + other.layer.height)
        if left < right and top < bottom:
            if alpha is None:
                alpha = alpha_mask(layer)
            a = alpha[top - y:bottom - y, left - x:right - x]
            b = alpha_mask(other)[top - v:bottom - v, left - u:right - u]
            if (a & b).any():
                return True
    return False
