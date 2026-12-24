"""말풍선 밖 글을 한 글씨로 쓴 무리끼리 맞춘다 — 외침의 글씨체, 굵기 칸, 해설 글씨체, 큰 글씨의 글씨체·테두리, 말풍선 대사로 잡힌 조각의 재분류."""
import re
import unicodedata

import numpy as np

from src import bubble_shape
from src.font_relative import narration_gain, plain_source_px, rimless_px, text_letters
from src.reading_order import find_panels, panel_of
from src.speech_groups import (
    CHAIN_REASONS, MEASURED_BOLD, PAGE_BOLD_REASONS, SAME_SIZE_STYLES, WEIGHT_STYLES, linked_groups,
    same_size_px, size_clusters, source_px,
)

def freeform_panels(img_pil, page_data, keys):
    """{말풍선 밖 글 번호: 그 글이 든 칸 번호} — 칸을 나눌 수 없는 쪽은 모두 0."""
    texts = page_data.freeform_texts
    erase = [bubble.bubble_box for bubble in page_data.speech_bubbles] + [text.text_box for text in texts]
    panels = find_panels(np.asarray(img_pil.convert("RGB")), erase)
    return {i: panel_of(texts[i].text_box, panels) if panels else 0 for i in keys}


# 같은 칸에서 글자색이 같고 원문 글자 크기가 _SAME_SIZE_RATIO배 안인 말풍선 밖 글은 한 글씨로 쓴 것으로 보고, 굵은 글씨체가 낀
# 무리의 덜 굵은 글을 그 무리의 가장 굵은 칸으로 올린다 — 같은 글씨도 조각마다 굵기 점수가 흔들려 문턱 양쪽으로 갈린다. 획 굵기를
# 믿을 만한 글(stroke_weight 있음) 가운데 굵기 점수가 _VOICE_LIGHT_SCORE 이하인 글은 뚜렷이 가는 다른 글씨로 보아 올리지 않고,
# 굵기를 못 잰 글·짧은 글은 올린다. 외곽선 두른 흰 글자는 획 굵기에 검은 외곽선이 섞여 재지므로 못 잰 글로 본다. 굵은 글을
# 내리지는 않는다 (굵게 쓴 글이 가늘게 나오면 원고의 힘이 빠진다). 글씨 모양으로 굵게 본 글(_SHAPE_BOLD — 굵기 점수로 고른 것이
# 아니다)은 획 굵기를 믿을 만한 글이 없는 무리에서만 올릴 칸의 근거가 된다
_VOICE_LIGHT_SCORE = 1.05
_SHAPE_BOLD = "shape_threshold_bold"


def _trusted_score(text):
    """획 굵기를 믿을 만한 글의 굵기 점수 — 못 잰 글·짧은 글·외곽선 두른 흰 글자는 None."""
    look = text.look or {}
    if text.stroke_weight is None or (look.get("polarity") == "light" and look.get("outline")):
        return None
    return text.weight_score


def _style_rank(text):
    return WEIGHT_STYLES.index(text.font_style) if text.font_style in WEIGHT_STYLES else 0


def _voice_keys(texts, skip=()):
    """굵기 칸을 맞출 말풍선 밖 글 번호 — 번역 고치기에서 글씨체를 정한 글과 skip은 뺀다."""
    return [i for i, text in enumerate(texts)
            if text.translated_text and text.font_style in SAME_SIZE_STYLES and text.font_size
            and not text.style_choice and i not in skip]


def _same_place(img_pil, page_data, keys):
    """두 글이 같은 칸에 같은 글자색(모르면 어느 색과도)으로 쓰였는지 보는 함수."""
    texts, panel = page_data.freeform_texts, freeform_panels(img_pil, page_data, keys)
    color = {i: (texts[i].look or {}).get("polarity") for i in keys}
    return lambda i, j: panel[i] == panel[j] and (color[i] == color[j] or None in (color[i], color[j]))


def _voice_tier(texts, group):
    """(무리의 가장 굵은 글씨체 — 올릴 근거가 없으면 None, 한 글씨로 본 글 번호들)."""
    bold = {i for i in group if texts[i].font_style in WEIGHT_STYLES[1:]}
    score = {i: _trusted_score(texts[i]) for i in group}
    trusted = {i for i in group if score[i] is not None}
    same = [i for i in group if i in bold or i not in trusted or score[i] > _VOICE_LIGHT_SCORE]
    seeds = [i for i in same if i in bold and texts[i].font_style_reason != _SHAPE_BOLD]
    if not seeds and not trusted.intersection(same):
        seeds = [i for i in same if i in bold]
    if len(same) < 2 or not seeds:
        return None, []
    return max((texts[i].font_style for i in seeds), key=WEIGHT_STYLES.index), same


# 말풍선 밖 평문은 해설체로 쓰지만 (font_relative.apply_book_styles), 고딕으로 쓴 외침은 해설이 아니라 인물의 목소리다 — 가는
# 해설체로 그리면 힘이 빠지고 그림 선에 묻힌다. 부호를 뺀 글자가 _SHOUT_MAX_CHARS 이하이고, 느낌표나 겹친 물음표로 끝나거나 한
# 모음을 세 번 넘게 늘인 글을 외침으로 본다. 모양 모델이 명조를 1위로 본 글은 해설체 그대로 둔다
_SHOUT_MAX_CHARS = 20
_SHOUT_END = re.compile(r"(?:!\?*|\?!|\?{2,})[」』)]*$")
_SHOUT_VOWEL = re.compile(r"([あいうえおアイウエオー〜~])\1{2,}")
_LARGE_KANA = str.maketrans("ぁぃぅぇぉァィゥェォ", "あいうえおアイウエオ")


def _shouted(text):
    """원문이 외침인가."""
    source = "".join(unicodedata.normalize("NFKC", text.original_text or "").split())
    return 0 < text_letters(text)[0] <= _SHOUT_MAX_CHARS and bool(
        _SHOUT_END.search(source) or _SHOUT_VOWEL.search(source.translate(_LARGE_KANA)))


def _page_voice(texts, i, j):
    """한 쪽에서 글자색이 같고 크기가 비슷해 한 글씨로 이어 쓴 글로 볼 수 있는가."""
    a, b = ((texts[k].look or {}).get("polarity") for k in (i, j))
    return (a == b or None in (a, b)) and _similar_size(texts[i], texts[j])


def keep_shouts_gothic(img_pil, page_data, skip=()):
    """해설체로 정한 말풍선 밖 글 가운데 고딕으로 쓴 외침을 보통체로 되돌린다 — 같은 칸의 고딕 평문과 그 쪽에 한 글씨로 이어 쓴
    고딕 평문도 함께.

    번역 고치기에서 글씨체를 정한 글과 skip(화면 글줄로 묶인 글 번호)은 건드리지 않는다."""
    texts = page_data.freeform_texts
    keys = [i for i, text in enumerate(texts)
            if text.translated_text and text.font_size and not text.style_choice and i not in skip
            and text.font_style == "narration" and text.font_style_raw != "mincho"]
    shouts = {i for i in keys if _shouted(texts[i])}
    if not shouts:
        return
    same_place = _same_place(img_pil, page_data, keys)
    groups = linked_groups(keys, lambda i, j: same_place(i, j) or _page_voice(texts, i, j))
    for i in shouts.union(*(group for group in groups if shouts.intersection(group))):
        texts[i].font_style = "standard"


def unify_freeform_voices(img_pil, page_data, skip=()):
    """같은 칸에서 한 글씨로 쓴 말풍선 밖 글 무리마다 덜 굵은 글을 그 무리의 가장 굵은 칸으로 올린다.

    글자색을 모르는 글은 어느 색의 글과도 묶인다. 번역 고치기에서 글씨체를 정한 글과 skip(화면 글줄로 묶인 글 번호)은 묶지
    않는다."""
    texts = page_data.freeform_texts
    keys = _voice_keys(texts, skip)
    if len(keys) < 2 or not any(texts[i].font_style in WEIGHT_STYLES[1:] for i in keys):
        return
    for group in size_clusters(linked_groups(keys, _same_place(img_pil, page_data, keys)), lambda i: rimless_px(texts[i])):
        tier, same = _voice_tier(texts, group)
        for i in same:
            if tier and _style_rank(texts[i]) < WEIGHT_STYLES.index(tier):
                texts[i].font_style, texts[i].font_style_reason = tier, CHAIN_REASONS[tier]


def _similar_size(a, b):
    """보이는 크기와 1단계 크기 가운데 하나라도 비슷한가."""
    return (same_size_px(a, b, source=plain_source_px)
            or same_size_px(a, b, source=lambda text: text.judged_size or 0))


def raise_by_stem(img_pil, page_data, skip=()):
    """세로획까지 보아 더 굵은 말풍선 밖 글(stem_tier)을 그 굵기 칸으로 올린다 — 같은 칸에서 한 글씨로 쓴 무리가 모두 함께 올라갈
    수 있을 때만. 획 굵기를 믿을 만한데 굵지 않은 글이나 굵기를 맞추지 않는 글(skip)이 무리에 남으면 한 글씨가 둘로 갈리므로 그
    무리는 그대로 둔다.

    한 글씨로 보는 기준은 unify_freeform_voices와 같되, 크기는 보이는 크기와 1단계 크기 가운데 하나만 비슷해도 묶는다."""
    texts = page_data.freeform_texts
    keys = _voice_keys(texts)
    wanted = {i: WEIGHT_STYLES.index(texts[i].stem_tier) for i in keys if texts[i].stem_tier and i not in skip}
    if not any(rank > _style_rank(texts[i]) for i, rank in wanted.items()):
        return
    same_place = _same_place(img_pil, page_data, keys)

    def linked(i, j):
        return same_place(i, j) and _similar_size(texts[i], texts[j])

    groups = linked_groups(keys, linked)
    alone = set(keys).difference(*groups)
    for group in groups + [[i] for i in alone]:
        tier = max(wanted.get(i, 0) for i in group)
        lighter = [i for i in group if _style_rank(texts[i]) < tier]
        scores = [_trusted_score(texts[i]) for i in lighter if not wanted.get(i)]
        if any(i in skip for i in lighter) or any(s is not None and s <= _VOICE_LIGHT_SCORE for s in scores):
            continue
        for i in lighter:
            style = WEIGHT_STYLES[tier]
            texts[i].plain_style = texts[i].font_style
            if i in alone and style == "semibold" and texts[i].font_style == "narration" and not texts[i].weight_choice:
                gain = narration_gain(texts[i], page_data.image_rgb)
                if gain is not None:
                    texts[i].stroke_gain = gain
                    continue
            texts[i].font_style, texts[i].font_style_reason = style, CHAIN_REASONS[style]


# 한 쪽에 같은 글자색·비슷한 크기의 고딕으로 쓴 말풍선 밖 글이 _PAGE_VOICE_MIN 이상이면 한 사람의 이어진 해설로 본다. 굵기 점수가
# 조각마다 흔들려 칸마다 따로 맞추면 (unify_freeform_voices · raise_by_stem) 어느 칸은 중간 굵기 고딕, 어느 칸은 가는 해설체로
# 갈리므로, 중간 굵기로 정한 글이 있으면 무리 전체를 그 칸으로 올린다. 굵은 쪽의 점수가 나머지의 _PAGE_VOICE_SPREAD배를 넘으면
# 따로 강조해 쓴 글이라 그대로 둔다
_PAGE_VOICE_MIN = 4
_PAGE_VOICE_SPREAD = 1.25


def unify_page_captions(page_data, skip=()):
    """쪽 전체에 걸쳐 한 글씨로 이어 쓴 말풍선 밖 글 가운데 중간 굵기로 정한 글이 있으면 나머지 평문도 중간 굵기로 올린다.

    번역 고치기에서 글씨체를 정한 글과 skip(화면 글줄로 묶인 글 번호)은 건드리지 않는다."""
    texts = page_data.freeform_texts
    keys = [i for i in _voice_keys(texts, skip)
            if texts[i].font_style != "shouting" and texts[i].font_style_raw == "standard" and _trusted_score(texts[i]) is not None]
    for group in linked_groups(keys, lambda i, j: _page_voice(texts, i, j)):
        heavy = [i for i in group if texts[i].font_style == "semibold"]
        light = [i for i in group if i not in heavy]
        if len(group) < _PAGE_VOICE_MIN or not heavy or not light:
            continue
        middle = [np.median([_trusted_score(texts[i]) for i in part]) for part in (heavy, light)]
        if middle[0] <= _PAGE_VOICE_SPREAD * middle[1]:
            for i in light:
                texts[i].plain_style = texts[i].plain_style or texts[i].font_style
                texts[i].font_style, texts[i].font_style_reason = "semibold", CHAIN_REASONS["semibold"]


# 탐지기가 말풍선 밖 글자로 본 말풍선 대사(outside_score — 닫힌 흰 자리에 놓여 말풍선 대사로 남긴 글) 가운데, 같은 칸에 한
# 글씨로 쓴 더 굵은 말풍선 밖 글이 있는 것은 그 글의 한 조각이다 — 그림 위에 쓴 큰 글씨의 한 단이 인물의 옷·빈 벽 같은 흰
# 자리에 놓인 꼴. 말풍선 대사로 두면 굵기를 가르는 잣대(font_relative._choose)도, 자리와 크기를 잡는 틀도 달라 한 문장의 두
# 조각이 한쪽은 굵고 큰 테두리 글씨, 한쪽은 가는 대사로 나온다. 그런 글은 짝의 굵기 칸으로 올려 말풍선 밖 글로 옮긴다.
# 한 글씨로 보는 기준은 말풍선 밖 글끼리와 같다 — 같은 칸, 같은 글자색(모르면 어느 색과도), 원문 글자 크기가
# _SAME_SIZE_RATIO배 안, 획 굵기를 믿을 만한 글이면 굵기 점수가 _VOICE_LIGHT_SCORE를 넘을 것. 근거는 굵기를 재서 굵게 정한
# 말풍선 밖 글만 된다. 그런 짝이 없는 글(간판·해설 상자·화면 속 글)은 테두리와 자리가 지켜지게 말풍선 대사로 둔다. 안쪽 흰
# 영역이 없는 먹칠·톤 상자 속 글도 그대로 둔다 — 말풍선 대사라야 상자 바탕에 맞는 글자색으로 쓴다
def reclassify_outside_lettering(img_pil, page_data):
    """탐지기가 말풍선 밖 글자로 본 말풍선 대사 가운데 같은 칸에 한 글씨로 쓴 더 굵은 말풍선 밖 글이 있는 것을, 그 굵기 칸의
    말풍선 밖 글로 옮긴다 — 쪽 자료의 두 목록을 그 자리에서 고친다 (대사 객체는 그대로라 대사 번호 line_keys는 유지된다).

    번역 고치기에서 글씨체를 정한 글은 옮기지도 근거로 삼지도 않는다."""
    bubbles, texts = page_data.speech_bubbles, page_data.freeform_texts
    followers = [i for i, bubble in enumerate(bubbles)
                 if bubble.text_element.outside_score is not None and bubble.text_element.translated_text
                 and bubble.text_element.font_size and bubble.text_element.font_style in WEIGHT_STYLES[:-1]
                 and not bubble.text_element.style_choice]
    seeds = [text for text in texts
             if text.translated_text and text.font_size and text.font_style in WEIGHT_STYLES[1:]
             and text.font_style_reason in PAGE_BOLD_REASONS and not text.style_choice]
    if not followers or not seeds:
        return
    erase = [bubble.bubble_box for bubble in bubbles] + [text.text_box for text in texts]
    panels = find_panels(np.asarray(img_pil.convert("RGB")), erase)
    page_gray = np.asarray(img_pil.convert("L"))
    rank = WEIGHT_STYLES.index
    moved = set()
    for i in followers:
        element = bubbles[i].text_element
        score = getattr(element, "stroke_score", None)
        if getattr(element, "stroke_weight", None) and score is not None and score <= _VOICE_LIGHT_SCORE:
            continue
        where = panel_of(bubbles[i].bubble_box, panels) if panels else 0
        color = (element.look or {}).get("polarity")
        tiers = [text.font_style for text in seeds
                 if rank(text.font_style) > rank(element.font_style)
                 and (panel_of(text.text_box, panels) if panels else 0) == where and same_size_px(text, element)
                 and (color is None or (text.look or {}).get("polarity") in (None, color))]
        if not tiers or bubble_shape.bubble_interior(page_gray, bubbles[i].bubble_box, element.text_box) is None:
            continue
        tier = max(tiers, key=rank)
        element.font_style, element.font_style_reason = tier, CHAIN_REASONS[tier]
        moved.add(i)
    if moved:
        texts.extend(bubbles[i].text_element for i in sorted(moved))
        page_data.speech_bubbles = [bubble for i, bubble in enumerate(bubbles) if i not in moved]


# 말풍선 밖 평문은 밝은 바탕이면 해설체로, 어두운 바탕의 흰 글자면 보통체(고딕)로 쓴다 (font_relative.apply_book_styles) —
# 한 독백이 칸 안에서 밝은 자리와 어두운 자리에 걸치면 조각마다 글씨체가 갈린다. 같은 칸에 원문 글자 크기가 _SAME_SIZE_RATIO배
# 안인 해설체 평문이 있으면 어두운 바탕의 보통체 평문도 해설체로 쓴다. 가타카나가 _FACE_MAX_KATAKANA 이상인 글(고딕으로 따로
# 구별해 쓴 목소리·외침)과 _FACE_MIN_CHARS자에 못 미치는 글은 그대로 둔다 — 모양 모델이 명조를 1위로 본 글은 한 글자여도 맞춘다
_FACE_MAX_KATAKANA = 0.5
_FACE_MIN_CHARS = 2


def unify_freeform_faces(img_pil, page_data, skip=()):
    """같은 칸에 크기가 비슷한 해설체 평문이 있는 어두운 바탕의 보통체 평문을 해설체로 바꾼다.

    번역 고치기에서 글씨체를 정한 글과 skip(화면 글줄로 묶인 글 번호)은 건드리지 않는다."""
    texts = page_data.freeform_texts
    keys = [i for i, text in enumerate(texts)
            if text.translated_text and text.font_size and not text.style_choice and i not in skip
            and text.font_style in ("standard", "narration")]
    serif = [i for i in keys if texts[i].font_style == "narration"]
    gothic = []
    for i in keys:
        if texts[i].font_style == "standard" and getattr(texts[i], "style_inverted", False):
            chars, katakana = text_letters(texts[i])
            if (chars >= _FACE_MIN_CHARS or texts[i].font_style_raw == "mincho") and katakana < _FACE_MAX_KATAKANA:
                gothic.append(i)
    if not gothic or not serif:
        return
    panel = freeform_panels(img_pil, page_data, keys)
    for i in gothic:
        if any(panel[i] == panel[j] and same_size_px(texts[i], texts[j]) for j in serif):
            texts[i].font_style = "narration"


# 같은 칸의 말풍선 밖 큰 글씨 몇 자는 한 글씨로 쓴 것끼리 글씨체·테두리·크기를 하나로 맞춘다. 원문 획 굵기로 고른 중간
# 굵기·굵은 대사(MEASURED_BOLD) 가운데 획 굵기를 믿기 어려운 짧은 조각(stroke_weight 없음)끼리, 글자색·외곽선이 같고 원문
# 글자 크기가 _LETTERING_SIZE_RATIO배 안이면 한 글씨로 본다 — 몇 자뿐인 조각은 굵기·글자 폭·테두리 폭이 조각마다 흔들려
# (테두리는 못 재는 조각도 있다) 같은 글씨가 굵기 문턱 양쪽으로 갈리고 원문 크기와 테두리도 달리 재진다
_LETTERING_SIZE_RATIO = 1.3


def unify_panel_lettering(img_pil, page_data):
    """같은 칸에서 한 글씨로 쓴 말풍선 밖 큰 글씨 무리마다 글씨체와 테두리 폭을 하나로 맞추고, 무리들(글 번호 목록)을 돌려준다.

    글씨체는 가장 굵은 쪽으로, 테두리 폭은 잰 값들을 원문 글자 크기에 견준 비율의 가운데 값으로 (못 잰 조각도 그 값을 쓴다).
    번역 고치기에서 글씨체를 정한 글은 묶지 않는다."""
    texts = page_data.freeform_texts
    keys = [i for i, text in enumerate(texts)
            if text.translated_text and text.font_style in WEIGHT_STYLES[1:] and not text.style_choice
            and text.font_style_reason in MEASURED_BOLD and text.font_size
            and getattr(text, "stroke_weight", None) is None]
    if len(keys) < 2:
        return []
    panel = freeform_panels(img_pil, page_data, keys)

    def look(i):
        found = texts[i].look or {}
        return found.get("polarity"), bool(found.get("outline"))

    def linked(i, j):
        return (panel[i] == panel[j] and look(i) == look(j)
                and same_size_px(texts[i], texts[j], _LETTERING_SIZE_RATIO))

    groups = size_clusters(linked_groups(keys, linked), lambda i: source_px(texts[i]), _LETTERING_SIZE_RATIO)
    for group in groups:
        heaviest = max((texts[i].font_style for i in group), key=WEIGHT_STYLES.index)
        rims = [(texts[i].look["rim_px"] / texts[i].font_size, texts[i].look.get("rim_polarity"))
                for i in group if (texts[i].look or {}).get("rim_px")]
        # 가장 많이 재진 쪽 — 같은 수면 무리의 글자색과 맞는 쪽, 그래도 같으면 먼저 나온 쪽 (실행마다 같은 답이 나오게)
        found = [p for _, p in rims]
        polarity = max(dict.fromkeys(found), key=lambda p: (found.count(p), p == look(group[0])[0])) if rims else None
        share = float(np.median([rim for rim, p in rims if p == polarity])) if rims else None
        for i in group:
            texts[i].font_style = heaviest
            if share is not None and texts[i].look:
                texts[i].look = {**texts[i].look, "rim_px": share * texts[i].font_size, "rim_polarity": polarity}
    return groups
