"""말풍선 밖 글의 식자 준비 — 글자 모양과 테두리를 정하고, 이웃 글과 긴 세로 캡션을 살핀다."""
from dataclasses import replace
import numpy as np
from src import config
from src.text_layout import (
    apply_text_look, color_lightness, resolve_freeform_style, vertical_candidate,
)
from src.font_strokes import glyph_stroke_px, with_stroke_floor
from src.speech_groups import WEIGHT_STYLES, linked_groups, same_size_px, size_clusters, source_px
from src.freeform_groups import freeform_panels
from src.bubble_jobs import (
    DARK_BACKGROUND_LUMA, EXCLAMATION_SLANT, element_font_path, look_for_font, prepare_element,
    page_dialogue_px,
)

# 말풍선 밖 제목·큰 해설 글씨(쪽 대사 중앙 크기의 이 배 이상)는 흰 테두리를 글자 크기에 맞춰 두껍게 — 고정 2px은
# 큰 제목에서 집중선·그림에 묻힌다. 흰 테두리를 그리는 경우에만 두께를 바꾼다
_TITLE_SIZE_RATIO = 1.6
_TITLE_RIM_RATIO = 0.06
_TITLE_RIM_PX = (2.0, 8.0)


def _title_rim(style, font_size, dialogue_px):
    if not dialogue_px or not font_size or font_size < _TITLE_SIZE_RATIO * dialogue_px:
        return style
    if style.stroke_width <= 0 or min(style.stroke_color[:3]) < 200:
        return style
    width = min(_TITLE_RIM_PX[1], max(_TITLE_RIM_PX[0], _TITLE_RIM_RATIO * float(font_size)))
    return replace(style, stroke_width=max(style.stroke_width, width))


# 지운 글자 상자에서 밝기가 DARK_BACKGROUND_LUMA 미만인 픽셀 비율이 이 값 이상이면 글자색과 테두리색을 바꾼다.
_DARK_BACKGROUND_SHARE = 0.6


def _invert_style_for_dark_background(img_pil, text_box, style):
    """어두운 컷(먹칠 배경) 위 프리텍스트는 글자색·외곽선색을 맞바꿔 대비를 확보."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in text_box[:4])
    x2 = min(img_pil.width, x2)
    y2 = min(img_pil.height, y2)
    if x2 <= x1 or y2 <= y1:
        return style
    region = np.asarray(img_pil.crop((x1, y1, x2, y2)).convert("L"))
    if region.size == 0 or float((region < DARK_BACKGROUND_LUMA).mean()) < _DARK_BACKGROUND_SHARE:
        return style
    return replace(style, color=style.stroke_color, stroke_color=style.color)


# 말풍선 밖 글자 테두리는 글자 밖으로 보이는 폭이 글자 크기의 0.07배(1.5~3px)는 되게 한다 — 설정 두께 2는 skia 전체
# 두께라 밖으로 1px만 보이고, 3배로 그렸다 줄이면 회색 번짐이 돼 톤·그림 위 흰 외곽선 검은 글자와 검은 외곽선 흰 글자가
# 그림과 갈리지 않는다. 흰·검은 테두리
# 모두 — 흰 종이·먹칠 위에서는 바탕과 같은 색이라 보이지 않는다. 바쁜 바탕·제목 테두리는 이보다 두꺼울 수 있다.
# 두께 0(테두리 없음)은 그대로 둔다
_FREEFORM_RIM_RATIO = 0.07
_FREEFORM_RIM_PX = (1.5, 3.0)


def _rim_floor(font_size):
    """말풍선 밖 글자 테두리가 글자 밖으로 보여야 하는 최소 폭 (원문 글자 크기 기준)."""
    return min(_FREEFORM_RIM_PX[1], max(_FREEFORM_RIM_PX[0], _FREEFORM_RIM_RATIO * float(font_size or 0)))


def _visible_rim(style, font_size):
    if style.stroke_width <= 0:
        return style
    return replace(style, stroke_width=max(float(style.stroke_width), 2.0 * _rim_floor(font_size)))  # skia 테두리는 윤곽선 양쪽


def _scaled_rim(style):
    """설정 '말풍선 밖 글자 테두리 굵기'(FREEFORM_RIM_SCALE배)를 자동으로 정한 테두리 두께에 곱한다."""
    scale = float(config.FREEFORM_RIM_SCALE)
    if scale == 1.0 or style.stroke_width <= 0:
        return style
    return replace(style, stroke_width=style.stroke_width * scale)


# 원문 테두리 두께 따라 하기 — 지운 그림을 바탕 삼아 잰 원문 테두리 폭(look["rim_px"], font_attributes.measure_rim)을
# 글자 크기처럼 한국어 크기 비율로 옮긴다. 자동으로 잰 폭은 실제보다 1px 남짓 두껍게 나와 1px 빼고,
# 스티커처럼 보이지 않게 한국어 글자 크기의 0.12배·8px로 막는다(apply_text_look의 외곽선 상한과 같다). 기본 테두리(_rim_floor)보다
# 얇게는 그리지 않고, 잰 테두리 색이 그릴 글자의 테두리 색과 같을 때만 따른다. 배치 크기가 정해지는 곳마다 다시 계산한다
_RIM_FOLLOW_BIAS_PX = 1.0
_RIM_FOLLOW_MAX_RATIO = 0.12
_RIM_FOLLOW_MAX_PX = 8.0


def follow_rim(plan, element):
    look = element.look or {}
    rim_px, polarity = look.get("rim_px"), look.get("rim_polarity")
    style = plan.style
    # 검은 글자엔 흰 테두리, 흰 글자엔 검은 테두리 — 잰 테두리 색이 그릴 테두리 색과 같을 때만 따른다
    if (rim_px and polarity and element.font_size and style.stroke_width > 0
            and (min(style.stroke_color[:3]) >= 128) == (polarity == "dark")):
        size = float(plan.font_size)
        scaled = (float(rim_px) - _RIM_FOLLOW_BIAS_PX) * size / float(element.font_size)
        visible = max(_rim_floor(element.font_size), min(_RIM_FOLLOW_MAX_PX, _RIM_FOLLOW_MAX_RATIO * size, scaled))
        style = _scaled_rim(replace(style, stroke_width=2.0 * visible))
    style = _carry_rim(style, element, plan.font_path, plan.font_size)
    return plan if style == plan.style else replace(plan, style=style)


# 테두리를 받치는 획 — 흰 테두리를 두른 검은 글자가 테두리가 보이는 바탕(흰 종이가 아닌 톤·그림·먹칠)에 놓이면, 가는 글꼴의
# 획은 테두리보다 훨씬 가늘어 흰 띠 속의 가는 심처럼 보이고 흰 글자로 읽힌다. 그런 글과, 같은 칸에서 그 글과 한 글씨인
# 글(그릴 글꼴이 같고 원문 글자 크기가 _SAME_SIZE_RATIO배 안)은 글꼴은 그대로 두고 획을 덧칠해 키운다 (획 폭 하한 —
# font_strokes.with_stroke_floor): 획 폭이 글자 밖으로 보이는 테두리 하한(_rim_floor × 설정 배율)의 _CARRY_RIM_SHARE배는 되게
# 하고, 테두리는 그 획 폭 ÷ _CARRY_RIM_SHARE(와 테두리 하한) 넘게 두르지 않는다 — 원문 테두리 폭을 따라 두껍게 두르면 다시
# 흰 띠가 획을 덮는다. 키우는 양은 원문 굵기와 상관없이 테두리를 받칠 만큼뿐이다: 굵기 칸을 올리는 일은 굵기 판정의 몫이고,
# 보통 굵기 해설이 굵은 대사처럼 보이면 안 된다. 테두리가 보이는 바탕인지는 지운 글자 상자에서 종이보다 어두운(밝기
# _CARRY_GROUND_LUMA 미만) 화소가 _CARRY_GROUND_SHARE 이상인가로 본다. 흰 종이 위에만 놓인 무리, 굵기로 고른 글씨체(중간
# 굵기·굵은 대사), 속 빈 글꼴, 흰 글자는 그대로 둔다
_CARRY_RIM_SHARE = 0.6
_CARRY_GROUND_LUMA = 200
_CARRY_GROUND_SHARE = 0.15


def _dark_rimmed(style):
    """검은 글자에 밝은 테두리를 두르는 모양인가."""
    return style.stroke_width > 0 and sum(style.color[:3]) < 3 * 128 and min(style.stroke_color[:3]) >= 200


def _carry_rim(style, element, font_path, font_size):
    """테두리를 받칠 만큼 획 폭 하한을 올리고 테두리를 그 획이 받칠 폭까지로 줄인 모양 — 받칠 글로 표시된 것만
    (mark_rim_carriers). font_size는 그릴 크기."""
    if not (element.look or {}).get("carry") or not _dark_rimmed(style) or style.min_stroke_px <= 0:
        return style
    floor = _rim_floor(element.font_size) * float(config.FREEFORM_RIM_SCALE)
    style = with_stroke_floor(style, _CARRY_RIM_SHARE * floor)
    limit = max(floor, glyph_stroke_px(font_path, font_size, style) / _CARRY_RIM_SHARE)
    return replace(style, stroke_width=2.0 * limit) if style.stroke_width > 2.0 * limit else style


def mark_rim_carriers(img_pil, page_data):
    """테두리를 받칠 만큼 획을 키울 말풍선 밖 글에 표시한다 (look["carry"])."""
    texts = page_data.freeform_texts
    for text in texts:
        if text.look and "carry" in text.look:
            text.look = {key: value for key, value in text.look.items() if key != "carry"}
    dialogue_px = page_dialogue_px(page_data)
    paths, seeds = {}, set()
    for i, text in enumerate(texts):
        if not text.translated_text or not text.font_size or text.font_style in WEIGHT_STYLES[1:]:
            continue
        _, font_path, style = freeform_setup(img_pil, text, dialogue_px)
        if not _dark_rimmed(style) or style.min_stroke_px <= 0:
            continue
        paths[i] = font_path
        x1, y1, x2, y2 = (max(0, int(v)) for v in text.text_box[:4])
        x2, y2 = min(img_pil.width, x2), min(img_pil.height, y2)
        if x2 > x1 and y2 > y1:
            ground = np.asarray(img_pil.crop((x1, y1, x2, y2)).convert("L"))
            if float((ground < _CARRY_GROUND_LUMA).mean()) >= _CARRY_GROUND_SHARE:
                seeds.add(i)
    if not seeds:
        return
    marked = set(seeds)
    keys = list(paths)
    if len(keys) > 1:
        panel = freeform_panels(img_pil, page_data, keys)
        groups = size_clusters(
            linked_groups(keys, lambda i, j: (panel[i] == panel[j] and paths[i] == paths[j]
                                               and same_size_px(texts[i], texts[j]))),
            lambda i: source_px(texts[i]))
        for group in groups:
            if seeds & set(group):
                marked.update(group)
    for i in marked:
        texts[i].look = {**(texts[i].look or {}), "carry": True}


# 원문 색으로 그리는 글은 테두리가 글자 둘레에서 드러나면(테두리색과 둘레의 밝기 차 _TINT_RIM_SHOWS 이상) 획 폭 하한을 글자
# 밖으로 보이는 테두리 폭(_rim_floor × 설정 배율)까지 올린다 — 가는 글꼴의 색 획이 반대색 테두리에 덮여 테두리색 글자로
# 읽히지 않게. 테두리 없는 글과 획 폭 하한을 싣지 않은 모양은 그대로 둔다
_TINT_RIM_SHOWS = 40.0


def _tint_carry(style, look, font_size):
    tint = (look or {}).get("tint")
    if not tint or style.stroke_width <= 0 or not font_size:
        return style
    if abs(color_lightness(style.stroke_color) - tint["ground"]) < _TINT_RIM_SHOWS:
        return style
    return with_stroke_floor(style, _rim_floor(font_size) * float(config.FREEFORM_RIM_SCALE))


def freeform_setup(img_pil, element, dialogue_px):
    """(준비된 요소, 글꼴 경로, 글자 모양) — 말풍선 밖 글자. 화면 글줄 크기 맞추기와 식자가 모두 이 모양을 쓴다.
    번역 고치기에서 정한 회전 각도는 이 사본에만 넣는다 (원문에서 잰 기울기는 대사집에 그대로)."""
    font_path = element_font_path(element)
    element = prepare_element(element, font_path)
    if element.angle_choice is not None:
        element = element.copy_with(angle=element.angle_choice)
    box_width = element.text_box[2] - element.text_box[0]
    box_height = element.text_box[3] - element.text_box[1]
    style = resolve_freeform_style(element, box_width, box_height, font_path)
    # 원문 글자색·외곽선을 잴 수 있었으면 그대로 따르고, 모르면 검은 글자+흰 테두리 — 지운 자리가 먹칠이면 흰 글자
    look = look_for_font(element.look, font_path, element.font_size)
    style = (apply_text_look(style, look, freeform=True, font_size=element.font_size,
                             stroke_px=glyph_stroke_px(font_path, element.font_size, style))
             or _invert_style_for_dark_background(img_pil, element.text_box, style))
    style = _tint_carry(style, look, element.font_size)
    style = _busy_background_rim(img_pil, element, style)
    style = _title_rim(style, element.font_size, dialogue_px)
    if element.slant_choice:  # 번역 고치기에서 기울여 쓰기를 켠 말풍선 밖 글자
        style = replace(style, slant=EXCLAMATION_SLANT)
    return element, font_path, _carry_rim(_scaled_rim(_visible_rim(style, element.font_size)), element, font_path,
                                          element.font_size)


# 지운 자리 뒤에 칸 테두리·그림 선이 지나가면(어두운 픽셀이 조금 있지만 먹칠 바탕은 아님) 검은 글자에 흰 테두리를 두른다 —
# 테두리 없이 얹으면 글자가 칸 선과 엉켜 보인다 (원문도 대개 흰 테두리를 두른다)
_BUSY_DARK = (0.03, 0.5)   # 글자 상자 안 어두운 픽셀 비율이 이 사이면 선이 지나는 바탕
_BUSY_RIM_RATIO = 0.12
_BUSY_RIM_MIN = 2.0


def _busy_background_rim(img_pil, element, style):
    # 큰 글씨는 제목 테두리 상한까지만 — 아주 큰 외침에 두꺼운 테두리가 둘러져 스티커처럼 보이지 않게
    width = min(_TITLE_RIM_PX[1], max(_BUSY_RIM_MIN, _BUSY_RIM_RATIO * float(element.font_size or 0)))
    if style.stroke_width >= width or sum(style.color[:3]) > 3 * 128:
        return style
    x1, y1, x2, y2 = (max(0, int(v)) for v in element.text_box[:4])
    x2, y2 = min(img_pil.width, x2), min(img_pil.height, y2)
    if x2 <= x1 or y2 <= y1:
        return style
    region = np.asarray(img_pil.crop((x1, y1, x2, y2)).convert("L"))
    dark = float((region < DARK_BACKGROUND_LUMA).mean())
    if not (_BUSY_DARK[0] <= dark < _BUSY_DARK[1]):
        return style
    return replace(style, stroke_width=width, stroke_color=(255, 255, 255))


# 말풍선 밖 긴 세로 캡션 — 한 단 세로로 쓰게 된 길쭉한 말밖 상자(세로 ÷ 가로 _CAPTION_MIN_ASPECT 이상)에서 한 단 크기가 쪽
# 대사의 _CAPTION_RESCUE_RATIO배에 못 미치고 여러 단이 한 단의 _CAPTION_MIN_GAIN배 이상 커질 때만, 원문처럼 오른쪽에서 왼쪽으로
# 여러 단을 원래 상자 폭 안에 쓴다. 크기는 식자에 들어온 크기(1단계 크기를 원문 글자 폭 기준으로 고친 값)를 넘지 않는다.
# 말풍선과 가로 글은 바꾸지 않으며, 가장 큰 적격 후보가 최소 크기 이득을 충족할 때만 적용한다.
_CAPTION_RESCUE_RATIO = 0.6
_CAPTION_MIN_ASPECT = 4.0
_CAPTION_MIN_GAIN = 1.2
_CAPTION_MAX_COLUMNS = 8


def multi_column_caption(element, plan, font_path, style, dialogue_px):
    """(단 수, 크기, 글) 또는 None — 긴 세로 캡션을 여러 단으로 살릴 때만."""
    x1, y1, x2, y2 = element.text_box[:4]
    box_w, box_h = x2 - x1, y2 - y1
    if (not dialogue_px or not plan.vertical or plan.vertical_columns != 1 or box_w <= 0
            or box_h < _CAPTION_MIN_ASPECT * box_w or plan.font_size >= _CAPTION_RESCUE_RATIO * dialogue_px):
        return None
    column_height = plan.vertical_column_height or box_h
    limit = int(element.font_size or 0)
    best = None
    for columns in range(2, _CAPTION_MAX_COLUMNS + 1):
        text, size, fits = vertical_candidate(element, box_w, column_height, font_path, style, max_columns=columns)
        size = min(int(size), limit)
        if fits and (best is None or size > best[1]):
            best = (columns, size, text)
    if best is None or best[1] < _CAPTION_MIN_GAIN * plan.font_size:
        return None
    return best


def freeform_neighbors(page_data, index):
    """말풍선 밖 글 index의 자리를 정할 때 피할 상자 — plan_freeform_text에 넘길 neighbors(그 쪽의 다른 말풍선 밖 글 상자)와
    bubbles(말풍선 상자)."""
    return {"neighbors": [text.text_box for i, text in enumerate(page_data.freeform_texts) if i != index],
            "bubbles": [bubble.bubble_box for bubble in page_data.speech_bubbles]}
