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


def dark_background_ink_counts_at(alpha, y, x, paste_x, paste_y, gray):
    yy, xx = y + paste_y, x + paste_x
    valid = (yy >= 0) & (xx >= 0) & (yy < gray.shape[0]) & (xx < gray.shape[1])
    dark = gray[yy[valid], xx[valid]] < 100
    return int(dark.sum()), int((dark & (alpha[y[valid], x[valid]] >= 24)).sum())


def dark_background_ink_counts(layer, gray):
    alpha = np.asarray(layer.layer.getchannel("A"))
    y, x = np.nonzero((alpha > 0) & (np.asarray(layer.layer.convert("L")) < 100))
    return dark_background_ink_counts_at(alpha, y, x, layer.paste_x, layer.paste_y, gray)
