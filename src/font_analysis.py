"""1단계 글자 속성 산출: 크기·획 굵기는 크기·굵기 모델(src/size_model.py)로 잰다.

글씨체는 여기서 기본값(말풍선 안 standard, 말풍선 밖 narration)으로, 기울기는 0으로 두고, 식자 직전 책 단위 판정
(src/font_relative.py)이 원문 글씨 모양과 획 굵기로 글씨체를 정하고 기울기를 잰다.
세로 일본어 크롭의 후리가나 컬럼 제거(strip_furigana_column)는 글자 폭 측정(font_relative.measure_glyph) 전용이다.
"""
import cv2
import numpy as np

from src import config

# 사용자 설정과 구분되는 내부 판정 상수.
FALLBACK_FONT_SIZE = 20
_CHAR_RATIO_FONT_SIZE_GAIN = 1.18
_FALLBACK_SIZE_PER_CROP = 0.7  # 모델이 못 재는 조각(너무 작음)은 크롭 높이의 이 배


def strip_furigana_column(crop_pil):
    """세로 글자 조각에서 가장 넓은 본문 열을 남기고 옆의 좁은 열을 제외한다.

    가로형이거나 너무 작은 조각, 어두운 띠가 하나뿐인 조각, 본문 띠가 대부분을 차지하는 조각,
    띠 사이의 틈이 충분하지 않은 조각은 원본을 그대로 돌려준다.
    이 조각은 font_relative.measure_glyph의 글자 폭 측정에만 사용한다.
    글자 읽기와 크기·굵기 모델에는 후리가나를 제거하지 않은 원본 조각을 넘긴다.
    """
    gray = np.array(crop_pil.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if w >= h or h < 30 or w < 12:
        return crop_pil

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    col_density = binary.sum(axis=0, dtype=np.int32) / 255.0

    smooth_kernel = max(3, w // 10)
    if smooth_kernel % 2 == 0:
        smooth_kernel += 1
    kernel = np.ones(smooth_kernel) / smooth_kernel
    smoothed = np.convolve(col_density, kernel, mode="same")

    peak = smoothed.max()
    if peak < 1.0:
        return crop_pil
    threshold = peak * 0.15
    is_dark = smoothed > threshold

    bands = []
    start = None
    for idx, flag in enumerate(is_dark):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            bands.append((start, idx))
            start = None
    if start is not None:
        bands.append((start, len(is_dark)))

    if len(bands) < 2:
        return crop_pil

    widest = max(bands, key=lambda b: b[1] - b[0])
    widest_w = widest[1] - widest[0]
    if widest_w >= w * 0.8:
        return crop_pil

    min_gap = max(2, int(w * float(config.VERTICAL_FURIGANA_MIN_GAP_RATIO)))
    # 가장 넓은 띠의 양옆 중 적어도 한쪽에 min_gap 이상의 틈이 있어야 한다.
    sorted_bands = sorted(bands)
    widest_index = sorted_bands.index(widest)
    left_gap = widest[0] - sorted_bands[widest_index - 1][1] if widest_index > 0 else widest[0]
    right_gap = (
        sorted_bands[widest_index + 1][0] - widest[1]
        if widest_index < len(sorted_bands) - 1
        else w - widest[1]
    )
    if max(left_gap, right_gap) < min_gap:
        return crop_pil

    pad = 2
    left = max(0, widest[0] - pad)
    right = min(w, widest[1] + pad)
    if right - left < 10:
        return crop_pil
    return crop_pil.crop((left, 0, right, h))


def _freeform_fallback_style(class_name):
    """말풍선 밖 글자의 기본 글씨체는 narration, 나머지는 standard."""
    return "narration" if class_name == "free_text" else "standard"


def measure_font_properties(text_items, size_model):
    """조각마다 크기·글자 비율·획 굵기를 잰다 (TextElement 필드명과 1:1 대응하는 dict 목록).

    크기는 크기·굵기 모델(size_model, src/size_model.py)이 잰 글자 칸 크기 ÷ EM_PER_FONT_SIZE, 글자 비율은 그 크기의
    잉크 높이(÷ _CHAR_RATIO_FONT_SIZE_GAIN) ÷ 크롭 높이(글 상자보다 좁게 잰 항목은 글 상자 높이인 ratio_height).
    모델이 못 재는 조각(4px 미만)은 크롭 높이의
    _FALLBACK_SIZE_PER_CROP배. 획 굵기(stroke_per_em)는 같은 모델의 굵기 값.
    기울기는 0, 글씨체는 기본값으로 둔다 — 둘 다 책 단위 판정이 정한다.
    """
    from src.size_model import EM_PER_FONT_SIZE
    measured = size_model.measure([item.get("crop") for item in text_items])
    all_props = []
    for item, (em, stroke) in zip(text_items, measured):
        crop = item.get("crop")
        if em:
            font_size = max(1, int(round(em / EM_PER_FONT_SIZE)))
            font_char_ratio = font_size / _CHAR_RATIO_FONT_SIZE_GAIN / max(1, item.get("ratio_height") or crop.height)
        else:
            font_size = max(1, int(round(crop.height * _FALLBACK_SIZE_PER_CROP))) if crop is not None else FALLBACK_FONT_SIZE
            font_char_ratio = None
        all_props.append({
            "font_size": font_size,
            "angle": 0,
            "font_style": _freeform_fallback_style(item.get("class_name", "text")),
            "font_char_ratio": font_char_ratio,
            "stroke_per_em": round(stroke, 5) if stroke else None,
            "font_style_reason": "standard",
        })
    return all_props
