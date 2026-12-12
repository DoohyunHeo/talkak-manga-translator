"""번역 요청에 싣는 그림 단서 — 글이 그림에서 어떻게 보이는지를 짧은 말로 적는다.

- 가시 말풍선: 가시처럼 뾰족하게 터진 말풍선 (bubble_shape.is_burst_shape — 덜 뾰족한·각진 말풍선은 싣지 않는다)
- 네모 상자: 꼬리 없는 네모 해설 상자 (bubble_shape.is_caption_box) · 검은 바탕: 검게 칠한 말풍선·상자
- 굵은 글씨: 획 굵기(크기·굵기 모델이 잰 획 두께 ÷ 글자 칸)가 이번 묶음에서 가장 흔한 굵기의 _BOLD_RATIO배를 넘는 글.
  책 단위 굵기 판정은 번역을 보낸 뒤에 하므로 묶음 안에서 가늠한다. 어두운 바탕의 글은 굵기가 굵게 재지고, 작은 글씨는
  글자 칸에 견준 획이 본디 굵어 싣지 않는다
- 큰 글씨·작은 글씨: 글자 크기가 그 쪽 말풍선 대사 크기의 _BIG_RATIO배 이상·_SMALL_RATIO배 이하

모양 단서(가시 말풍선·네모 상자·검은 바탕)와 어두운 바탕 가리기는 쪽 그림이 있을 때만 한다 — 그림 없이 다시 요청하는
대사에는 크기 단서만 싣는다.
"""
import re
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from src import bubble_shape
from src.data_models import PageData

BURST, CAPTION, DARK, BOLD, BIG, SMALL = "가시 말풍선", "네모 상자", "검은 바탕", "굵은 글씨", "큰 글씨", "작은 글씨"

_BOLD_RATIO = 1.45
_BIG_RATIO = 1.4
_SMALL_RATIO = 0.72
_BASE_MIN_CHARS = 4     # 묶음의 흔한 굵기는 부호를 뺀 글자 수가 이 값 이상인 말풍선 대사로 잡는다 (짧은 글은 굵기가 튄다)
_BASE_MIN_TEXTS = 15    # 그런 대사가 이보다 적은 묶음은 굵은 글씨를 가리지 않는다
_PUNCT = re.compile(r"[\s・…、。！？!?\-ー―~〜「」『』()（）.,]")


def common_stroke(pages: List[PageData]) -> Optional[float]:
    """묶음의 말풍선 대사에서 보통 대사의 획 굵기(font_relative.regular_weight) — 잴 대사가 모자라면 None."""
    from src.font_relative import regular_weight
    strokes = [bubble.text_element.stroke_per_em for page in pages for bubble in page.speech_bubbles
               if bubble.text_element.stroke_per_em
               and len(_PUNCT.sub("", bubble.text_element.original_text or "")) >= _BASE_MIN_CHARS]
    return regular_weight(np.log(strokes)) if len(strokes) >= _BASE_MIN_TEXTS else None


def _on_dark(gray, text_box) -> bool:
    """글자 조각이 어두운 바탕의 밝은 글자인가."""
    from src.font_relative import to_dark_on_light
    height, width = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in text_box[:4])
    crop = gray[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    return bool(crop.size) and min(crop.shape) >= 4 and to_dark_on_light(Image.fromarray(crop))[1]


def page_looks(page: PageData, dialogue_px: Optional[float], common: Optional[float]) -> Dict[int, str]:
    """쪽의 글마다 그림 단서 — {대사 객체 id: '가시 말풍선·굵은 글씨'}. 단서가 없는 글은 넣지 않는다.

    dialogue_px는 그 쪽 말풍선 대사의 글자 크기, common은 묶음의 흔한 획 굵기(common_stroke) — 없으면 그 단서는 뺀다.
    """
    gray = None if page.image_rgb is None else cv2.cvtColor(page.image_rgb, cv2.COLOR_RGB2GRAY)
    boxes = {id(bubble.text_element): bubble.bubble_box for bubble in page.speech_bubbles}
    looks = {}
    for element in page.text_elements():
        marks = []
        box = boxes.get(id(element))
        if box is not None and gray is not None:
            if bubble_shape.is_dark_bubble(gray, box):
                marks.append(DARK)
            else:
                interior = bubble_shape.bubble_interior(gray, box, element.text_box)
                if bubble_shape.is_burst_shape(interior):
                    marks.append(BURST)
                elif bubble_shape.is_caption_box(gray, box, element.text_box, interior):
                    marks.append(CAPTION)
        ratio = element.font_size / dialogue_px if dialogue_px and element.font_size else None
        small = ratio is not None and ratio <= _SMALL_RATIO
        if (common and element.stroke_per_em and element.stroke_per_em > _BOLD_RATIO * common and not small
                and DARK not in marks and not (gray is not None and _on_dark(gray, element.text_box))):
            marks.append(BOLD)
        if ratio is not None and ratio >= _BIG_RATIO:
            marks.append(BIG)
        elif small:
            marks.append(SMALL)
        if marks:
            looks[id(element)] = "·".join(marks)
    return looks
