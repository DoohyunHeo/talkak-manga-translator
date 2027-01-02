"""말풍선 밖 글의 식자 준비 — 글자 모양과 테두리를 정하고, 이웃 글과 긴 세로 캡션을 살핀다."""
import math
import re
from dataclasses import replace
import cv2
import numpy as np
from src import config
from src.data_models import AUTO_WEIGHT
from src.glyph_metrics import freeform_body_angle, slanted_row_count, slanted_row_start
from src.text_layout import (
    Attachment, FREEFORM_MAX_WIDTH_RATIO, place_freeform_plan, plan_freeform_text, reads_across, rewrap_horizontal_at_size,
    apply_text_look, color_lightness, resolve_freeform_style,
)
from src.text_renderer import measure_text
from src.typeset_qa import buried
from src.fit_boundaries import worsens_breaks
from src.font_strokes import glyph_stroke_px, hollow_font, with_stroke_floor
from src.speech_groups import WEIGHT_STYLES, linked_groups, same_size_px, size_clusters, source_px
from src.freeform_groups import freeform_panels
from src.bubble_jobs import (
    DARK_BACKGROUND_LUMA, EXCLAMATION_SLANT, element_font_path, look_for_font, prepare_element,
    page_dialogue_px, rewrap_allowed,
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


# 원문이 테두리 없이 쓴 글(look["bare"]에 그릴 글자색의 극성이 든 글)은 테두리 없이 그린다 (look["rimless"] — settle_bare_rims).
# 테두리 없이도 읽히는 바탕일 때만 — 지운 글자 상자를 글자 크기의 _BARE_BLUR_RATIO배로 흐려(톤의 점은 회색으로) 글자색과 밝기
# 차가 _BARE_CONTRAST에 못 미치는 화소가 _BARE_CLASH_SHARE 넘으면 테두리를 그대로 둔다. 같은 칸에서 한 글씨로 쓴 무리(같은
# 글꼴·글자색, 원문 크기가 비슷한 글끼리 이어진 것)는 함께 정한다 — 모두 읽히는 바탕이고 테두리 없이 쓴 것으로 재진 글이 절반을 넘고 원문
# 테두리나 외곽선이 재진 글이 없을 때만 무리 전체를 테두리 없이 (재기는 조각마다 흔들려 같은 글씨가 테두리 있는 글과 없는
# 글로 갈린다). 지운 바탕과 견줘 흰 글자로 확인된 글(look["white"], look["flat_white"])은 원문도 그 바탕에서 테두리 없이 읽혔으므로
# 밝기 차 조건을 _BARE_WHITE_CONTRAST · _BARE_WHITE_CLASH_SHARE로 낮춘다. 속 빈 글꼴은 테두리가 글자 속까지 채우므로 테두리를 빼지 않는다
_BARE_BLUR_RATIO = 0.25
_BARE_BLUR_MAX = 8   # 흐리는 폭의 상한 px — 큰 글자에서도 지운 자리에 남은 얼룩이 흰 바탕과 섞여 사라지지 않게
_BARE_CONTRAST = 35.0
_BARE_CLASH_SHARE = 0.1
_BARE_WHITE_CONTRAST = 15.0
_BARE_WHITE_CLASH_SHARE = 0.15
_WHITE_FILL = 200    # 채움의 R·G·B가 모두 이 이상이면 흰 글


def _bare_ground(img_pil, element, style):
    """지운 글자 상자가 테두리 없이도 이 글자색이 읽히는 바탕인가."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in element.text_box[:4])
    x2, y2 = min(img_pil.width, x2), min(img_pil.height, y2)
    if x2 <= x1 or y2 <= y1:
        return False
    reach = 2 * min(_BARE_BLUR_MAX, max(1, int(round(_BARE_BLUR_RATIO * float(element.font_size or 0))))) + 1
    under = np.asarray(img_pil.crop((x1, y1, x2, y2)).convert("L"))
    if buried(under.astype(np.float32), style.color):  # 테두리를 빼면 그릴 때 글자색이 뒤집힌다
        return False
    ground = cv2.blur(under, (reach, reach)) / 2.55
    look = element.look or {}
    white = look.get("white") or look.get("flat_white")
    contrast, share = (_BARE_WHITE_CONTRAST, _BARE_WHITE_CLASH_SHARE) if white else (_BARE_CONTRAST, _BARE_CLASH_SHARE)
    return float((np.abs(ground - color_lightness(style.color)) < contrast).mean()) <= share


def _bare_rim(element, style):
    look = element.look or {}
    if style.stroke_width > 0 and look.get("rimless") and not look.get("rim_tint"):
        return replace(style, stroke_width=0.0)
    return style


def _as_judged(element):
    """번역 고치기에서 정한 글씨체·글꼴을 걷어 낸 사본 — 정한 것이 없으면 그대로."""
    if not element.auto_style and not element.font_choice:
        return element
    return element.copy_with(font_style=element.auto_style or element.font_style, font_choice=None)


def settle_bare_rims(img_pil, page_data):
    """테두리 없이 그릴 말풍선 밖 글에 표시한다 (look["rimless"]). 흰 글자로 확인된 글이 든 무리의 흰 글은 모두 그 원문
    획 폭(look["white"]의 stroke_em, 여럿이면 가운데 값)을 함께 쓴다 — 한 글씨의 굵기가 글마다 갈리지 않게. 고른 바탕의 흰 글
    (look["flat_white"]가 획 폭)은 테두리 없이 그릴 때만 그 획 폭을 쓴다. 무리는 번역
    고치기에서 글씨체를 바꾼 글도 바꾸기 전 글씨체로 묶는다 — 한 글을 고쳐도 그 글의 테두리와 이웃 글의 굵기는 그대로다."""
    texts = page_data.freeform_texts
    for text in texts:
        if text.look and "rimless" in text.look:
            text.look = {key: value for key, value in text.look.items() if key != "rimless"}
    if not any((text.look or {}).get("bare") for text in texts):
        return
    dialogue_px = page_dialogue_px(page_data)
    face, styles, bare, rimmed = {}, {}, set(), set()
    for i, text in enumerate(texts):
        if not text.translated_text or not text.font_size:
            continue
        _, font_path, style = freeform_setup(img_pil, _as_judged(text), dialogue_px)
        if style.stroke_width <= 0:
            continue
        dark = sum(style.color[:3]) < 3 * 128
        face[i], styles[i] = (font_path, dark), style
        look = text.look or {}
        if (hollow_font(font_path)[0] or look.get("outline") or look.get("rim_tint") or (dark and look.get("white_band"))
                or (look.get("rim_px") and look.get("rim_polarity") == ("dark" if dark else "light"))):
            rimmed.add(i)
        elif ("dark" if dark else "light") in (look.get("bare") or ()):
            bare.add(i)
    if not bare:
        return
    keys = list(face)
    groups = []
    if len(keys) > 1:
        panel = freeform_panels(img_pil, page_data, keys)
        groups = linked_groups(keys, lambda i, j: (panel[i] == panel[j] and face[i] == face[j]
                                                   and same_size_px(texts[i], texts[j])))
    grouped = {i for group in groups for i in group}
    for group in groups + [[i] for i in bare - grouped]:
        rimless = (2 * len(bare.intersection(group)) > len(group) and not rimmed.intersection(group)
                   and all(_bare_ground(img_pil, texts[i], styles[i]) for i in group))
        for i in group if rimless else ():
            texts[i].look = {**(texts[i].look or {}), "rimless": True}
        looks = [texts[i].look or {} for i in group]
        strokes = [look["white"]["stroke_em"] for look in looks if look.get("white")]
        strokes += [look["flat_white"] for look in looks if rimless and look.get("flat_white")]
        for i in group if strokes else ():
            if min(styles[i].color[:3]) >= _WHITE_FILL:
                look = texts[i].look or {}
                texts[i].look = {**look, "white": {"surround": None, **(look.get("white") or {}), "stroke_em": float(np.median(strokes))}}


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


# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
rim_floor = _rim_floor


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


# 원문 테두리 두께 따라 하기 — 지운 그림을 바탕 삼아 잰 원문 테두리 폭(look["rim_px"], font_attributes.read_rim)을
# 글자 크기처럼 한국어 크기 비율로 옮긴다. 자동으로 잰 폭은 실제보다 1px 남짓 두껍게 나와 1px 빼고,
# 스티커처럼 보이지 않게 한국어 글자 크기의 0.12배·8px로 막는다(apply_text_look의 외곽선 상한과 같다). 기본 테두리(_rim_floor)보다
# 얇게는 그리지 않고, 잰 테두리 색이 그릴 글자의 테두리 색과 같을 때만 따른다. 배치 크기가 정해지는 곳마다 다시 계산한다
_RIM_FOLLOW_BIAS_PX = 1.0
_RIM_FOLLOW_MAX_RATIO = 0.12
_RIM_FOLLOW_MAX_PX = 8.0


def follow_rim(plan, element):
    if plan.style.outer_color is not None or plan.style.hollow_body:
        return plan
    look = element.look or {}
    rim_px, polarity = look.get("rim_px"), look.get("rim_polarity")
    style = plan.style
    # 검은 글자엔 흰 테두리, 흰 글자엔 검은 테두리 — 잰 테두리 색이 그릴 테두리 색과 같을 때만 따른다
    follows = bool(polarity) and (min(style.stroke_color[:3]) >= 128) == (polarity == "dark")
    rim_tint = look.get("rim_tint")
    if rim_tint and tuple(style.stroke_color[:3]) == tuple(rim_tint["rgb"]):
        rim_px, follows = rim_tint["px"], True
    if rim_px and follows and element.font_size and style.stroke_width > 0:
        size = float(plan.font_size)
        scaled = (float(rim_px) - _RIM_FOLLOW_BIAS_PX) * size / float(element.font_size)
        visible = max(_rim_floor(element.font_size), min(_RIM_FOLLOW_MAX_PX, _RIM_FOLLOW_MAX_RATIO * size, scaled))
        style = _scaled_rim(replace(style, stroke_width=2.0 * visible))
    style = _carry_rim(_white_stroke(style, element, plan.font_size), element, plan.font_path, plan.font_size)
    return plan if style == plan.style else replace(plan, style=style)


# 테두리를 받치는 획 — 흰 테두리를 두른 검은 글자가 테두리가 보이는 바탕(흰 종이가 아닌 톤·그림·먹칠)에 놓이면, 가는 글꼴의
# 획은 테두리보다 훨씬 가늘어 흰 띠 속의 가는 심처럼 보이고 흰 글자로 읽힌다. 그런 글과, 같은 칸에서 그 글과 한 글씨인
# 글(그릴 글꼴이 같고 원문 글자 크기가 _SAME_SIZE_RATIO배 안)은 글꼴은 그대로 두고 획을 덧칠해 키운다 (획 폭 하한 —
# font_strokes.with_stroke_floor): 획 폭이 글자 밖으로 보이는 테두리 하한(_rim_floor × 설정 배율)의 _CARRY_RIM_SHARE배는 되게
# 하고, 테두리는 그 획 폭 ÷ _CARRY_RIM_SHARE(와 테두리 하한) 넘게 두르지 않는다 — 원문 테두리 폭을 따라 두껍게 두르면 다시
# 흰 띠가 획을 덮는다. 키우는 양은 원문 굵기와 상관없이 테두리를 받칠 만큼뿐이다: 굵기 칸을 올리는 일은 굵기 판정의 몫이고,
# 보통 굵기 해설이 굵은 대사처럼 보이면 안 된다. 테두리가 보이는 바탕인지는 지운 글자 상자에서 종이보다 어두운(밝기
# _CARRY_GROUND_LUMA 미만) 화소가 _CARRY_GROUND_SHARE 이상인가로 본다. 흰 종이 위에만 놓인 무리, 굵기로 고른 글씨체(중간
# 굵기·굵은 대사), 속 빈 글꼴, 흰 글자는 그대로 둔다. 원문 테두리가 테두리 하한보다 두껍게 재진 글은 바쁜 그림에서 글을 떼어
# 놓으려고 두껍게 두른 것이다 — 그 폭까지 두르고(크기의 _RIM_FOLLOW_MAX_RATIO배까지) 획도 그 폭의 _SOURCE_RIM_SHARE배는 되게
# 한다. 한 무리는 잰 폭의 가운데 값을 함께 쓴다 (look["carry_rim"], 원문 글자 크기에 견준 값)
_CARRY_RIM_SHARE = 0.6
_SOURCE_RIM_SHARE = 0.5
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
    scale = float(config.FREEFORM_RIM_SCALE)
    floor = _rim_floor(element.font_size) * scale
    source = scale * float(font_size) * min(_RIM_FOLLOW_MAX_RATIO, element.look.get("carry_rim") or 0.0)
    style = with_stroke_floor(style, max(_CARRY_RIM_SHARE * floor, _SOURCE_RIM_SHARE * source))
    if source > floor:
        floor = source
        style = replace(style, stroke_width=max(style.stroke_width, 2.0 * source))
    limit = max(floor, glyph_stroke_px(font_path, font_size, style) / _CARRY_RIM_SHARE)
    return replace(style, stroke_width=2.0 * limit) if style.stroke_width > 2.0 * limit else style


def _source_rim_ratio(text):
    """원문의 흰 테두리 폭 ÷ 원문 글자 크기 — 재지 못했으면 None."""
    look = text.look or {}
    if look.get("rim_px") and look.get("rim_polarity") == "dark":
        return max(0.0, float(look["rim_px"]) - _RIM_FOLLOW_BIAS_PX) / float(text.font_size)
    if look.get("outline") and look.get("outline_px") and look.get("polarity") == "dark":
        return float(look["outline_px"]) / float(text.font_size)
    return None


def mark_rim_carriers(img_pil, page_data):
    """테두리를 받칠 만큼 획을 키울 말풍선 밖 글과, 그 무리의 원문 테두리 폭을 표시한다 (look["carry"], look["carry_rim"])."""
    texts = page_data.freeform_texts
    for text in texts:
        if text.look and "carry" in text.look:
            text.look = {key: value for key, value in text.look.items() if key not in ("carry", "carry_rim")}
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
    marked = {i: [i] for i in seeds}
    keys = list(paths)
    if len(keys) > 1:
        panel = freeform_panels(img_pil, page_data, keys)
        groups = size_clusters(
            linked_groups(keys, lambda i, j: (panel[i] == panel[j] and paths[i] == paths[j]
                                               and same_size_px(texts[i], texts[j]))),
            lambda i: source_px(texts[i]))
        for group in groups:
            if seeds & set(group):
                marked.update((i, group) for i in group)
    for i, group in marked.items():
        rims = [rim for rim in map(_source_rim_ratio, (texts[j] for j in group)) if rim is not None]
        texts[i].look = {**(texts[i].look or {}), "carry": True, **({"carry_rim": float(np.median(rims))} if rims else {})}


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


def _tint_rim(style, look, font_size):
    """원문의 색 테두리(look["rim_tint"], font_attributes.measure_tint_rim)를 그 색으로 두르고, 흰·검은 채움이면 글자색도 그
    채움으로 둔다. 획 폭 하한은 글자 밖으로 보이는 테두리 폭까지 올린다 — 가는 획이 테두리에 덮이지 않게."""
    rim = (look or {}).get("rim_tint")
    if not rim or not font_size:
        return style
    color = {"light": (255, 255, 255), "dark": (0, 0, 0)}.get(rim["fill"], style.color)
    style = replace(style, color=color, stroke_color=tuple(int(v) for v in rim["rgb"]),
                    stroke_width=2.0 * _rim_floor(font_size))
    return with_stroke_floor(style, _rim_floor(font_size) * float(config.FREEFORM_RIM_SCALE))


# 원문에 테두리가 없던 흰 글자(look["white"])는 그림 위에 테두리 없이 얹히므로 획 폭 하한을 원문의 '획 폭 ÷ 글자 크기'
# × 그릴 크기로 올린다 — 가는 글꼴의 흰 획은 그림에 묻힌다. 흰 바탕에 걸쳐 테두리 없이는 안 읽히는
# 글은 원문 글자 둘레의 색으로 두르고(둘레가 밝으면 기본 테두리인 검정), 획 폭 하한을 글자 밖으로 보이는 테두리 폭의
# _WHITE_STROKE_PER_RIM배로 올린다 — 가는 흰 획은 양쪽 테두리에 묻힌다. 원문도 어두운 띠를 두른 글(ringed)은 원문의 획 폭만 따른다.
# 어느 쪽이든 그릴 크기의 _WHITE_MAX_STROKE배까지만 올린다 — 더 두꺼우면 획 사이가 메워져 읽을 수 없다.
# 번역 고치기에서 굵기를 정한 글은 하한을 올리지 않는다
_WHITE_MAX_STROKE = 0.11
_WHITE_STROKE_PER_RIM = 2.0


def _weight_chosen(element):
    """번역 고치기에서 굵기를 정한 글인가 — 글씨체까지 정한 대사의 굵기는 글씨체 칸(style_choice)에 담긴다."""
    return element.weight_choice != AUTO_WEIGHT and (bool(element.weight_choice) or element.style_choice in WEIGHT_STYLES)


def _white_stroke(style, element, drawn_size):
    """흰 글자의 획 폭 하한을 그릴 크기에 맞춰 실은 모양."""
    white = (element.look or {}).get("white")
    if not white or not drawn_size or _weight_chosen(element):
        return style
    floor = white["stroke_em"] * float(drawn_size)
    if style.stroke_width > 0 and not white.get("ringed"):
        floor = max(floor, _WHITE_STROKE_PER_RIM * _rim_floor(element.font_size) * float(config.FREEFORM_RIM_SCALE))
    return with_stroke_floor(style, min(floor, _WHITE_MAX_STROKE * float(drawn_size)))


def _white_rim(style, look):
    surround = ((look or {}).get("white") or {}).get("surround")
    if not surround or style.stroke_width <= 0:
        return style
    return replace(style, stroke_color=tuple(surround))


def _item_colors(element, font_path, style):
    """원문 줄과 대응하는 항목마다 글자색과 테두리색만 따로 정한다."""
    looks = (element.look or {}).get("item_looks")
    if not looks or not element.translated_text or element.translated_text.count("\n") + 1 != len(looks):
        return style
    colors = []
    for line, look in zip(element.translated_text.split("\n"), looks, strict=True):
        row = look_for_font(look, font_path, element.font_size)
        shade = apply_text_look(style, row, freeform=True, font_size=element.font_size)
        if shade is None and not row.get("rim_tint"):
            colors.append((line, None, None))
            continue
        shade = _white_rim(_tint_rim(shade or style, row, element.font_size), row)
        colors.append((line, shade.color, shade.stroke_color))
    return replace(style, item_colors=tuple(colors))


def freeform_setup(img_pil, element, dialogue_px):
    """(준비된 요소, 글꼴 경로, 글자 모양) — 말풍선 밖 글자. 화면 글줄 크기 맞추기와 식자가 모두 이 모양을 쓴다.
    번역 고치기에서 정한 회전 각도는 이 사본에만 넣는다 (원문에서 잰 기울기는 대사집에 그대로)."""
    font_path = element_font_path(element)
    element = prepare_element(element, font_path)
    if element.angle_choice is not None:
        source_angle, element = element.angle, element.copy_with(angle=element.angle_choice)
        element.source_angle = source_angle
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
    style = _tint_rim(_bare_rim(element, _title_rim(style, element.font_size, dialogue_px)), look, element.font_size)
    band = (element.look or {}).get("white_band")
    if band is False and _dark_rimmed(style) and _bare_ground(img_pil, element, style):
        style = replace(style, stroke_width=0.0)
    elif band and sum(style.color[:3]) < 3 * 128 and not style.stroke_width:
        style = replace(style, stroke_color=(255, 255, 255), stroke_width=2 * _rim_floor(element.font_size))
    style = _white_stroke(_white_rim(style, look), element, element.font_size)
    style = _item_colors(element, font_path, style)
    # 분리한 가로 본문이 제 크기로 들어가지 않으면 상자를 넓히지 않고 줄 간격만 좁혀 본다.
    if (getattr(element, "split_size_body", False) and not element.size_choice and element.font_size
            and box_width > box_height and style.line_spacing > 1.1 and element.translated_text):
        def fits(candidate):
            return rewrap_horizontal_at_size(element, box_width, box_height, font_path, candidate,
                                             element.font_size, in_bubble=False)

        wrapped, fits_normal = fits(style)
        if not fits_normal and "\n" in wrapped:
            compact = replace(style, line_spacing=1.1)
            if fits(compact)[1]:
                style = compact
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
    rim = ((element.look or {}).get("tint") or {}).get("rim")  # 원문에서 글자에 닿은 테두리를 확인한 색 글은 그 색으로
    return replace(style, stroke_width=width, stroke_color=rim or (255, 255, 255))


_ROW_KEEP_RATIO = 0.65  # 기운 가로 글을 원문 줄 수로 되돌릴 때 원문 크기의 이 배까지만 줄인다


def settle_row_angles(page_data, background, rows):
    """화면 글줄(rows — 말풍선 밖 글 번호)의 기울기를 지워진 글자로 보완한다. 화면 글줄은 크기와 시작 자리를 기울기에 맞춰
    정하므로 자리를 잡기 전에 한다. 쪽 자료의 기울기를 고치니 작업 사본에만 쓴다."""
    if page_data.image_rgb is None:
        return
    for index in rows:
        element = page_data.freeform_texts[index]
        if not element.line_box:
            element.angle = freeform_body_angle(page_data.image_rgb, background, element.text_box, element.angle,
                                                element.original_text or "")


def source_row_start(page_data, background, element):
    """기운 화면 글줄이 시작하던 자리 (plan_freeform_text의 row_start) — 기울지 않았거나 원문이 한 줄이 아니면 None."""
    angle = element.angle if element.source_angle is None else element.source_angle
    original = page_data.image_rgb
    if original is None or abs(angle) <= config.MIN_ROTATION_ANGLE:
        return None
    if slanted_row_count(original, background, element.text_box, angle, element.judged_size or element.font_size) != 1:
        return None
    return slanted_row_start(original, background, element.text_box, angle)


def keep_source_rows(element, plan, geometry, font_path, style, occupied, img_size, original, background):
    """기운 가로 글이 원문보다 여러 줄이면, 띠·줄 칸을 벗어나지 않게 원문 줄 수에 가깝게 다시 나눈 계획. 그럴 수 없으면 None.

    기운 글의 상자는 기운 만큼 높아 줄을 더 넣어도 들어가는 것처럼 보인다. 폭은 상자를 되돌려 세운 줄 폭으로 재고, 크기는
    원문의 _ROW_KEEP_RATIO배까지만 줄인다. 화면 글줄은 원문이 한 줄일 때만 (geometry.row_start) 본다."""
    lines = plan.text.count("\n") + 1
    if (original is None or lines < 2 or plan.vertical or geometry.frame or abs(plan.angle) < 3
            or (geometry.screen_row and geometry.row_start is None)
            or element.look_chosen or "\n" in element.translated_text or not rewrap_allowed(element)
            or not reads_across(element.text_box, plan.angle)):
        return None
    judged = element.judged_size or element.font_size
    rows = slanted_row_count(original, background, element.text_box, plan.angle, judged)
    if rows is None or rows >= lines:
        return None
    x1, y1, x2, y2 = element.text_box
    cos, sin = math.cos(math.radians(plan.angle)), abs(math.sin(math.radians(plan.angle)))
    width = ((x2 - x1) * cos - (y2 - y1) * sin) / (cos * cos - sin * sin) * FREEFORM_MAX_WIDTH_RATIO
    if geometry.row_start is not None and geometry.attachment == Attachment.LEFT:
        width = min(width, (x2 - geometry.row_start[0]) / cos)
    floor = max(config.MIN_FONT_SIZE, math.ceil(_ROW_KEEP_RATIO * judged))
    for allowed in range(rows, lines):
        pushed = None
        for size in range(plan.font_size, floor - 1, -1):
            height = measure_text("\n".join(["가"] * allowed), font_path, size, style)[1]
            text, fits = rewrap_horizontal_at_size(element, width, height + 1, font_path, style, size, in_bubble=False)
            if fits and text.count("\n") < allowed and not worsens_breaks(element.translated_text, plan.text, text):
                trial = place_freeform_plan(element, geometry, text, size, False, font_path, style,
                                            occupied, img_size)
                # 쪽 끝이나 이웃 글에 밀려 원문 자리에서 벗어나면 더 줄여 본다 — 화면 글줄의 원문 자리는 상자 가운데가 아니다
                left, top, right, bottom = trial.initial_bbox if geometry.screen_row else (x1, y1, x2, y2)
                if math.hypot(trial.center_x - (left + right) / 2, trial.center_y - (top + bottom) / 2) <= 0.1 * size:
                    return trial
                pushed = pushed or trial
        if pushed:
            return pushed
    return None


def freeform_neighbors(page_data, index):
    """말풍선 밖 글 index의 자리를 정할 때 피할 상자 — plan_freeform_text에 넘길 neighbors(그 쪽의 다른 말풍선 밖 글 상자)와
    bubbles(말풍선 상자)."""
    return {"neighbors": [text.text_box for i, text in enumerate(page_data.freeform_texts) if i != index],
            "bubbles": [bubble.bubble_box for bubble in page_data.speech_bubbles]}


# 원문 글자를 줄 사이 틈 없이 놓아도 상자에 들어가지 않는 크기는 잘못 잰 크기다. 필기는 글자가 겹쳐 쓰이므로 이 배를 넘을 때만 고친다
_CROWDED_RATIO = 1.2
_CROWDED_MIN_CELLS = 5
CELL_PER_SIZE = 0.953  # 판정 크기 1에 해당하는 원문 글자 칸 (size_model.EM_PER_FONT_SIZE)
_NO_CELL = re.compile("[^\\w]|[_ー%s]" % "".join(map(chr, (
    0x3041, 0x3043, 0x3045, 0x3047, 0x3049, 0x3063, 0x3083, 0x3085, 0x3087,
    0x30A1, 0x30A3, 0x30A5, 0x30A7, 0x30A9, 0x30C3, 0x30E3, 0x30E5, 0x30E7))))
_CROWDED_FIELDS = ("font_size", "font_char_ratio", "visible_size", "source_glyph_px", "judged_size", "unpressed_size",
                   "drawn_cap")


def _fullest_size(box, text):
    """원문 글자를 줄 사이 틈 없이 놓을 때 상자에 들어가는 가장 큰 크기 — 글자가 적으면 None. 부호와 작은 가나는 세지 않고
    영문자와 숫자는 반 칸으로 센다."""
    cells = sum(0.5 if ch.isascii() else 1.0 for ch in _NO_CELL.sub("", text or ""))
    short, long = sorted((float(box[2] - box[0]), float(box[3] - box[1])))
    if cells < _CROWDED_MIN_CELLS or short <= 0:
        return None
    return max(min(short / lines, long * lines / cells) for lines in range(1, int(cells) + 1)) / CELL_PER_SIZE


def limit_crowded_sizes(img_pil, page_data, dialogue_px, page_gray):
    """원문 글자 수로는 상자에 들어갈 수 없는 크기로 재진 말풍선 밖 글을, 그 크기 탓에 원문보다 크게 그려질 때만 들어가는 크기로
    줄인다. 식자 사본의 크기 값을 같은 배율로 고친다."""
    img_size = (img_pil.width, img_pil.height)
    for index, element in enumerate(page_data.freeform_texts):
        judged = element.judged_size or element.font_size
        if not judged or not element.translated_text or element.line_box or element.size_choice:
            continue
        fullest = _fullest_size(element.text_box, element.original_text)
        if fullest is None or judged <= _CROWDED_RATIO * fullest:
            continue
        prepared, font_path, style = freeform_setup(img_pil, element, dialogue_px)
        plan, _ = plan_freeform_text(prepared, [], img_size, font_path, style, page_gray=page_gray, frame_gray=page_gray,
                                     **freeform_neighbors(page_data, index))
        if plan.font_size <= fullest:
            continue
        for name in _CROWDED_FIELDS:
            value = getattr(element, name)
            if value:
                value *= fullest / judged
                setattr(element, name, max(1, round(value)) if name in ("font_size", "drawn_cap") else value)
