"""말풍선 대사의 글씨 모양과 굵기를 한 쪽 안에서 맞춘다 — 이어지는 말, 같은 쪽의 굵기가 가까운 대사, 같은 칸의 굵은 대사 곁 조각."""
import math


from src.font_relative import HANDWRITING_MIN_PROB, interior_stems, weight_tier
from src.speech_groups import (
    CHAIN_REASONS, MEASURED_BOLD, PAGE_BOLD_REASONS, WEIGHT_STYLES, attached_boxes, bubble_panels,
    one_interior as _one_interior, joined_bubble_groups, linked_groups, same_size_px, size_clusters, speech_px,
)

# 이어지는 말은 한 글씨로 쓴다. 한 사람이 이어 하는 말 — 붙은 말풍선 무리(joined_bubble_groups)와, 상자가 맞닿고 원문 글자
# 크기가 비슷한 말풍선 — 의 조각은 원문에서 대개 같은 글씨인데, 조각마다 따로 내린 판정이 문턱 양쪽으로 갈리면 한쪽만 굵거나
# 한쪽만 명조로 나온다.
# 굵기: 더 굵게 판정된 조각을 따라 더 가는 조각을 그 굵기 칸으로 올린다. 붙은 무리에서는 뚜렷이 보통 굵기로 재진 긴 조각
# (보통 대사에 견준 굵기 boldness와 세로획 배율 stem_ratio가 둘 다 _SPEECH_WEAK_BOLD 미만 — 책 단위 판정이 붙인 값)만 빼고
# 모두 올린다: 원문이 한 덩이만 굵게 쓴 말풍선은 그대로 한 덩이만 굵고, 굵기를 믿기 어려운 짧은 조각(stroke_weight 없음)은
# 굵은 쪽을 따른다. 맞닿은 말풍선은 원문 굵기가 가까울 때만 올린다 — 원문 획 굵기가 _ATTACHED_STROKE_RATIO배 안이거나,
# 굵기가 _SPEECH_WEAK_BOLD 이상이면서 굵은 쪽이 그 _SPEECH_BOLD_RATIO배 안일 때. 올린 조각은 굵은 쪽의 판정 이유도
# 물려받는다 (강조 대사로 키우는 일이 조각마다 달라지지 않게)
#
# 같은 쪽의 맞닿지 않은 말풍선끼리도 원문 굵기가 거의 같으면 같은 굵기 칸으로 쓴다 (_unify_page_weights): 원문 굵기를 재서
# 굵게 판정된 대사(PAGE_BOLD_REASONS — 모양만 보고 굵게 쓰는 꾸밈 글씨는 가는 글씨일 수 있어 뺀다)와 굵기가
# _PAGE_BOLD_RATIO배 안이고 원문 글자 크기가 비슷한 더 가는 대사를 그 칸으로 올린다. 기준이 되는 굵은 대사는 획 굵기를 믿을
# 만한 긴 조각만이고, 올릴 대사는 굵기가 _SPEECH_WEAK_BOLD 이상이면 짧은 조각도 올린다 — 굵기 문턱 바로 아래로 재진 같은
# 글씨가 한 쪽 안에서 혼자 가늘게 남지 않게. 다만 짧은 조각은 이어지는 말의 긴 짝이 그 칸에 못 미친 채 남으면 올리지 않는다.
# 이렇게 올린 조각의 이어지는 말 짝도 따라 올린다 (이어지는 말 맞추기를 한 번 더)
#
# 중간 굵기 대사는 같은 쪽의 굵은 대사와 굵기가 _PAGE_TOP_RATIO배 안이면 굵은 대사로 올린다 — 보통 대사를 올릴 때
# (_PAGE_BOLD_RATIO)보다 넓게 본다. 중간 굵기와 굵게는 그리는 획의 차이가 작아, 같은 굵은 글씨가 두 칸으로 갈리는 쪽이 조금
# 굵은 글씨가 굵게 나오는 쪽보다 더 거슬린다. 기준이 되는 굵은 대사는 굵기가 _PAGE_TOP_BOLDNESS 이상인 긴 조각만이다 —
# 굵게 문턱 바로 위의 대사까지 기준으로 삼으면 중간 굵기 대사가 거의 다 따라 올라간다
#
# 굵은 긴 대사와 같은 칸에 있고 원문 글자 크기가 비슷한 덜 굵은 대사는, 제 굵기도 보통 대사보다 굵게 재졌으면 굵은 대사로
# 올린다 (_raise_panel_pieces) — 한 칸에서 잇따라 하는 말 가운데 한 조각만 가늘게 남지 않게. 보통 굵기로 재진 대사(다른
# 사람의 차분한 말)는 그대로 둔다. 칸을 나눌 수 없는 쪽은 건드리지 않는다.
# 짧은 조각(획 굵기를 믿기 어려운 조각)은 굵은 글씨로 쓰였어도 굵기가 문턱 아래로 재지기 쉽다 — 제 굵기가
# _PANEL_SHORT_BOLDNESS 이상이면 올린다. 다만 이어지는 말의 긴 짝이 굵은 대사에 못 미치면서 굵기가 그 조각과
# _PAGE_BOLD_RATIO배 안이면 올리지 않는다 — 같은 글씨의 긴 쪽이 굵지 않게 재진 것이라, 올리면 한 말풍선 안에서 짧은
# 조각만 굵어진다. 긴 짝이 뚜렷이 더 가늘면 원문이 짧은 조각만 굵게 쓴 것이라 올린다.
# 긴 조각은 보통 대사로 판정된 것만, 굵기가 _PANEL_LONG_BOLDNESS 이상이고 세로획 배율을 섞지 않은 굵기 점수
# (stroke_score)가 _PANEL_LONG_SCORE 이상일 때 올린다 — 가나만 있는 굵은 글은 세로획이 가늘게 재져 굵기가 보통 대사
# 가까이로 떨어진다. 굵기 점수가 보통인 글(세로획만 굵게 재진 글)은 올리지 않는다. 중간 굵기로 판정된 긴 조각은 그대로
# 둔다 — 조금 굵게 쓴 차분한 말까지 외침처럼 굵어진다. 긴 조각을 먼저 올리고 짧은 조각을 본다 (함께 오른 긴 짝은 더 가는
# 짝이 아니다). 이렇게 올린 조각의 이어지는 말 짝은 따라 올리지 않는다 — 제 굵기가 하한에 못 미치는 조각까지 굵어진다
#
# 위 단계들은 올릴 조각의 굵기와 기준이 되는 굵은 대사를 견주므로, 원문 굵기가 거의 같은 이웃 가운데 문턱을 넘은 한쪽만
# 굵어지기도 한다. 그래서 다 올린 뒤에 이웃끼리 다시 견준다 (_settle_close_weights). 붙은 무리의 두 조각은 굵기가 _CLOSE_JOINED_RATIO배
# 안이면 한 글씨로 본다 — 보통으로 남은 쪽이 긴 조각이면 규칙이 올린 쪽을 제 굵기 칸으로 되돌리고, 굵은 쪽이 제 굵기로
# 굵거나 남은 쪽이 짧은 조각이면 두 굵기의 평균이 _SPEECH_WEAK_BOLD 이상일 때 남은 쪽을 올린다. 같은 칸의 긴 대사끼리는
# 굵기가 _PAGE_BOLD_RATIO배 안이고 평균이 그 기준 이상일 때 올리기만 한다 — 다른 사람의 말일 수 있어, 굵게 쓴 외침을 곁의
# 차분한 말에 맞춰 내리지 않는다
_ATTACHED_STROKE_RATIO = 1.2
_SPEECH_WEAK_BOLD = 1.12
_SPEECH_BOLD_RATIO = 1.25
_PAGE_BOLD_RATIO = 1.08
_PAGE_TOP_RATIO = 1.15
_PAGE_TOP_BOLDNESS = 1.35
# 굵기를 맞출 때는 원문 글자 크기가 _SAME_SIZE_RATIO배를 조금 넘어도(이 배까지) 좁은 조건으로 한 글씨로 본다. 점점 커지는
# 외침처럼 한 사람의 굵은 말이 조각마다 크기를 달리해 이어지면, 굵기는 가깝게 재져도 크기 때문에 묶이지 않아 문턱 양쪽으로
# 갈린 채 남는다. 넓힌 구간에서 올리는 것은 획 굵기를 믿기 어려운 짧은 조각뿐이다 — 긴 대사까지 올리면 차분한 말이 곁의
# 굵은 말을 따라 굵어지고, 한 말풍선 안에서 한 덩이만 굵어진다 (이미 중간 굵기인 긴 대사도 마찬가지다). 쪽 단위 맞추기는
# 굵은 쪽의 굵기가 _PAGE_BOLD_RATIO배 안일 때만(중간 굵기를 굵게로 올리는 넓은 기준 _PAGE_TOP_RATIO는 이 구간에서 쓰지
# 않는다), 맞닿은 말풍선은 올릴 쪽의 굵기가 _SPEECH_WEAK_BOLD 이상일 때만 넓힌다
_WEIGHT_SIZE_RATIO = 1.3
_CLOSE_JOINED_RATIO = 1.15


def _weight_size_match(heavier, lighter, close):
    """굵기를 맞출 두 대사의 원문 글자 크기가 비슷한가 — _SAME_SIZE_RATIO배 안이면 그렇고, _WEIGHT_SIZE_RATIO배까지는 올릴 쪽
    (lighter)이 획 굵기를 믿기 어려운 짧은 조각이고 두 굵기가 가까울 때(close — 부르는 쪽이 정한 조건)만."""
    if same_size_px(heavier, lighter, source=speech_px):
        return True
    return bool(close and not getattr(lighter, "stroke_weight", None)
                and same_size_px(heavier, lighter, _WEIGHT_SIZE_RATIO, source=speech_px))


_PANEL_SHORT_BOLDNESS = 1.10
_PANEL_LONG_BOLDNESS = 1.08
_PANEL_LONG_SCORE = 1.15
# 말풍선 대사의 글씨 모양·굵기를 맞추는 단계 — 이름과 함께, 이 순서대로 돈다. 이어지는 말의 굵기 맞추기는 세 자리에서 돌고
# 자리마다 이름이 다르다: 앞 단계가 올린 조각의 이어지는 말 짝을 어디까지 따라 올릴지가 규칙의 일부라, 한 자리만 빼도 다른
# 규칙이 된다. 단계는 (쪽 자료, 쪽 흑백 그림, {말풍선 번호: 붙은 무리 번호}, 쪽 단위 맞추기의 기준 대사 목록)을 받는다
_SPEECH_STYLE_STEPS = (
    ("speech_shapes", lambda page_data, page_gray, group_of, strong: _unify_speech_shapes(page_data, group_of)),
    ("speech_weights", lambda page_data, page_gray, group_of, strong: _unify_speech_weights(page_data, group_of)),
    ("page_weights", lambda page_data, page_gray, group_of, strong: _unify_page_weights(page_data, strong, group_of)),
    ("speech_weights_after_page",
     lambda page_data, page_gray, group_of, strong: _unify_speech_weights(page_data, group_of)),
    ("weight_chains", lambda page_data, page_gray, group_of, strong: _unify_weight_chains(page_data)),
    ("speech_weights_after_chains",
     lambda page_data, page_gray, group_of, strong: _unify_speech_weights(page_data, group_of)),
    ("panel_pieces", lambda page_data, page_gray, group_of, strong: _raise_panel_pieces(page_data, page_gray, group_of)),
    ("close_weights", lambda page_data, page_gray, group_of, strong: _settle_close_weights(page_data, page_gray, group_of)),
    ("repeated_sounds", lambda page_data, page_gray, group_of, strong: _unify_repeated_sounds(page_data)),
    ("panel_dialogue", lambda page_data, page_gray, group_of, strong:
     _match_panel_dialogue(page_data, page_gray, group_of)),
)
SPEECH_STYLE_STEPS = tuple(name for name, _ in _SPEECH_STYLE_STEPS)


def _speech_style_marks(page_data):
    """말풍선마다 지금의 (글씨체, 판정 이유) — 단계가 무엇을 바꿨는지 견줄 때 쓴다."""
    return [(bubble.text_element.font_style, bubble.text_element.font_style_reason) for bubble in page_data.speech_bubbles]


def unify_speech_styles(page_data, page_gray=None, skip=(), trace=None, joined=None):
    """이어지는 말(붙은 말풍선 무리, 맞닿고 원문 글자 크기가 비슷한 말풍선)의 글씨 모양과 굵기를 맞추고, 같은 쪽에서 원문
    굵기가 거의 같은 대사와 같은 칸의 굵은 대사 곁 대사의 굵기도 맞춘다. 번역 고치기에서 글씨체를 정한 대사는 그대로 둔다.

    단계는 _SPEECH_STYLE_STEPS의 순서대로 돈다. skip에 든 이름의 단계는 건너뛴다 (규칙 하나를 끈 결과를 견줄 때 — 없는
    이름이면 ValueError). trace를 주면 단계마다 trace(단계 이름, 쪽 자료, 바뀐 말풍선 목록)으로 알린다 — 목록은
    (말풍선 번호, (앞 글씨체, 앞 이유), (뒤 글씨체, 뒤 이유))이고, 바꾼 것이 없는 단계도 빈 목록으로 알린다.
    joined는 이 쪽에서 이미 잰 붙은 말풍선 무리(joined_bubble_groups) — 주지 않으면 여기서 잰다."""
    unknown = set(skip) - set(SPEECH_STYLE_STEPS)
    if unknown:
        raise ValueError(f"없는 단계 이름: {sorted(unknown)} (있는 이름: {SPEECH_STYLE_STEPS})")
    groups = joined_bubble_groups(page_data.speech_bubbles, page_gray) if joined is None else joined
    page_data.speech_size_groups = []
    group_of = {i: number for number, group in enumerate(groups) for i in group}
    # 쪽 단위 굵기 맞추기의 기준 — 이어지는 말을 맞추기 전에, 제 굵기로 굵게 판정된 긴 대사만
    strong = [(bubble.text_element, bubble.text_element.font_style, bubble.text_element.font_style_reason)
              for bubble in page_data.speech_bubbles
              if bubble.text_element.font_style in WEIGHT_STYLES[1:] and not bubble.text_element.style_choice
              and bubble.text_element.font_style_reason in PAGE_BOLD_REASONS
              and getattr(bubble.text_element, "boldness", None) and getattr(bubble.text_element, "stroke_weight", None)]
    for name, step in _SPEECH_STYLE_STEPS:
        if name in skip:
            continue
        before = _speech_style_marks(page_data) if trace is not None else None
        step(page_data, page_gray, group_of, strong)
        if trace is not None:
            after = _speech_style_marks(page_data)
            trace(name, page_data, [(index, old, new) for index, (old, new) in enumerate(zip(before, after)) if old != new])


def _lighter_partner(bubbles, group_of, index, style, floor=0.0):
    """말풍선 index의 이어지는 말 짝(같은 붙은 무리이거나 맞닿고 원문 글자 크기가 비슷한 말풍선) 가운데, 획 굵기를 믿을 만한
    긴 조각이 굵기 칸 style에 못 미친 채 있는가. floor를 주면 굵기가 floor 이상인 짝(굵기를 모르는 짝 포함)만 본다."""
    rank = WEIGHT_STYLES.index
    for other_index, other in enumerate(bubbles):
        partner = other.text_element
        if (other_index == index or partner.font_style not in WEIGHT_STYLES
                or not getattr(partner, "stroke_weight", None) or rank(partner.font_style) >= rank(style)
                or (getattr(partner, "boldness", None) or floor) < floor):
            continue
        if group_of.get(index, -1) == group_of.get(other_index, -2) or (
                attached_boxes(other.bubble_box, bubbles[index].bubble_box)
                and same_size_px(partner, bubbles[index].text_element, source=speech_px)):
            return True
    return False


def _raise_panel_pieces(page_data, page_gray, group_of):
    """굵기를 재서 굵게 정한 긴 대사와 같은 칸에 있고 원문 글자 크기가 비슷한 덜 굵은 대사를, 제 굵기도 보통 대사보다 굵게
    재졌으면 굵은 대사로 올린다.

    짧은 조각(획 굵기를 믿기 어려운 조각)은 굵기가 _PANEL_SHORT_BOLDNESS 이상일 때 — 이어지는 말의 긴 짝이 굵은 대사에
    못 미치면서 굵기가 이 조각과 거의 같으면(_PAGE_BOLD_RATIO배 안) 그대로 둔다. 긴 조각은 보통 대사로 판정된 것만,
    굵기가 _PANEL_LONG_BOLDNESS 이상이고 굵기 점수가 _PANEL_LONG_SCORE 이상일 때. 긴 조각을 먼저 올린다.
    group_of: {말풍선 번호: 붙은 무리 번호}."""
    bubbles = page_data.speech_bubbles
    bold = WEIGHT_STYLES[-1]
    strong = [i for i, bubble in enumerate(bubbles)
              if bubble.text_element.font_style == bold and not bubble.text_element.style_choice
              and bubble.text_element.font_style_reason == "bold_weight"
              and getattr(bubble.text_element, "boldness", None) and getattr(bubble.text_element, "stroke_weight", None)]
    near, long_pieces = {}, set()
    for index, bubble in enumerate(bubbles):
        element = bubble.text_element
        weak = getattr(element, "boldness", None)
        if element.font_style not in WEIGHT_STYLES[:-1] or element.style_choice or not element.translated_text or not weak:
            continue
        if getattr(element, "stroke_weight", None):
            if (element.font_style != WEIGHT_STYLES[0] or weak < _PANEL_LONG_BOLDNESS
                    or (getattr(element, "stroke_score", None) or 0.0) < _PANEL_LONG_SCORE):
                continue
            long_pieces.add(index)
        elif weak < _PANEL_SHORT_BOLDNESS:
            continue
        mates = [i for i in strong if same_size_px(bubbles[i].text_element, element, source=speech_px)]
        if mates:
            near[index] = mates
    if not near:
        return
    where = bubble_panels(page_data, page_gray, {*near, *(i for mates in near.values() for i in mates)})
    for index in sorted(near, key=lambda i: i not in long_pieces):
        element = bubbles[index].text_element
        if not where or all(where[i] != where[index] for i in near[index]):
            continue
        if index not in long_pieces and _lighter_partner(bubbles, group_of, index, bold,
                                                         floor=element.boldness / _PAGE_BOLD_RATIO):
            continue
        element.font_style, element.font_style_reason = bold, "bold_weight"


def _unify_page_weights(page_data, strong, group_of):
    """같은 쪽에서 굵게 판정된 대사(strong: (대사, 글씨체, 이유) 목록)와 원문 굵기가 _PAGE_BOLD_RATIO배 안이고 원문 글자
    크기가 비슷한 더 가는 대사를 그 굵기 칸으로 올린다 (이유도 물려받는다).

    획 굵기를 믿기 어려운 짧은 조각도 올리되, 이어지는 말의 긴 짝(같은 붙은 무리이거나 맞닿고 원문 글자 크기가 비슷한
    말풍선)이 그 굵기 칸에 못 미친 채 남으면 그대로 둔다 — 한 사람 말 안에서 짧은 조각만 굵어진다. group_of: {말풍선 번호:
    붙은 무리 번호}.

    그 뒤, 굵기를 재서 중간 굵기로 정한 대사 가운데 굵기가 _PAGE_TOP_BOLDNESS 이상인 굵은 대사와 _PAGE_TOP_RATIO배 안이고
    원문 글자 크기가 비슷한 것을 굵은 대사로 올린다."""
    rank = WEIGHT_STYLES.index
    bubbles = page_data.speech_bubbles
    long_pieces, short_pieces = [], []
    for index, bubble in enumerate(bubbles):
        element = bubble.text_element
        weak = getattr(element, "boldness", None)
        if (element.font_style not in WEIGHT_STYLES[:-1] or element.style_choice or not weak
                or weak < _SPEECH_WEAK_BOLD):
            continue
        heavier = [(style, reason) for other, style, reason in strong
                   if other is not element and rank(style) > rank(element.font_style)
                   and other.boldness <= _PAGE_BOLD_RATIO * weak and _weight_size_match(other, element, True)]
        if heavier:
            found = (index, element, max(heavier, key=lambda found: rank(found[0])))
            (long_pieces if getattr(element, "stroke_weight", None) else short_pieces).append(found)
    for _, element, (style, reason) in long_pieces:
        element.font_style, element.font_style_reason = style, reason
    for index, element, (style, reason) in short_pieces:
        if not _lighter_partner(bubbles, group_of, index, style):
            element.font_style, element.font_style_reason = style, reason

    top = [other for other, style, _ in strong if style == WEIGHT_STYLES[-1] and other.boldness >= _PAGE_TOP_BOLDNESS]
    for bubble in bubbles:
        element = bubble.text_element
        weak = getattr(element, "boldness", None)
        if (element.font_style != "semibold" or element.style_choice or not weak
                or element.font_style_reason != "medium_weight"):
            continue
        if any(other is not element and other.boldness <= _PAGE_TOP_RATIO * weak
               and _weight_size_match(other, element, other.boldness <= _PAGE_BOLD_RATIO * weak) for other in top):
            element.font_style, element.font_style_reason = WEIGHT_STYLES[-1], "bold_weight"


# 같은 쪽에서 원문 굵기가 촘촘히 이어지는 대사 무리는 한 굵기 칸으로 쓴다 (_unify_weight_chains). 잰 굵기는 같은 글씨도 조각마다
# 조금씩 흔들려, 문턱 양쪽에 걸친 조각들이 한 쪽 안에서 보통과 중간 굵기, 중간 굵기와 굵게로 갈린다. 굵기 비가 _CHAIN_LINK배
# 안이고 원문 글자 크기가 비슷한 대사끼리 사슬로 잇고, 사슬의 굵기 폭(가장 굵은 ÷ 가장 가는)이 _CHAIN_SPREAD를 넘으면 가장
# 큰 틈에서 끊은 뒤, 사슬마다 굵기의 기하 평균이 드는 칸보다 한 칸 가는 조각을 그 칸으로 올린다. 그 칸보다 굵은 조각은 내리지
# 않는다 — 굵게 쓴 대사가 평균에 끌려 가늘어지면 원고의 힘이 빠진다. 굵기를 재서 칸을 정한 대사만 다룬다 (모양만 보고
# 굵게 쓰는 꾸밈 글씨, 번역 고치기에서 글씨체를 정한 대사는 그대로). 한 칸만 옮긴다 — 보통에서 굵게로 한 번에 넘지
# 않는다. 그 뒤 이어지는 말 맞추기를 한 번 더 해, 올라간 조각의 이어지는 말 짝도 따라 올린다
_CHAIN_LINK = 1.06
_CHAIN_SPREAD = 1.25


def _split_chain(chain):
    """굵기 순으로 늘어선 사슬을, 굵기 폭이 _CHAIN_SPREAD를 넘는 동안 가장 큰 틈에서 끊은 조각들."""
    if len(chain) < 2 or chain[-1].boldness <= _CHAIN_SPREAD * chain[0].boldness:
        return [chain]
    cut = max(range(1, len(chain)), key=lambda i: chain[i].boldness / chain[i - 1].boldness)
    return _split_chain(chain[:cut]) + _split_chain(chain[cut:])


def _unify_weight_chains(page_data):
    """같은 쪽에서 원문 굵기가 _CHAIN_LINK배 안으로 이어지고 원문 글자 크기가 비슷한 대사 무리에서, 무리의 굵기 칸보다 한 칸
    가는 대사를 그 칸으로 올린다 (그 칸보다 굵은 대사는 그대로 둔다). 짧은 조각의 굵기는 높게 재지기 쉬우니, 획 굵기를 믿을 수
    있는 대사가 하나도 없는 무리는 가장 굵은 칸에 들 때만 올린다."""
    items = [bubble.text_element for bubble in page_data.speech_bubbles]
    items = [element for element in items
             if element.font_style in WEIGHT_STYLES and not element.style_choice
             and element.font_style_reason in CHAIN_REASONS.values() and getattr(element, "boldness", None)]
    parent = list(range(len(items)))
    rank = WEIGHT_STYLES.index

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            if (max(a.boldness, b.boldness) <= _CHAIN_LINK * min(a.boldness, b.boldness)
                    and same_size_px(a, b, source=speech_px)):
                parent[find(i)] = find(j)
    chains = {}
    for i, element in enumerate(items):
        chains.setdefault(find(i), []).append(element)
    for chain in chains.values():
        for part in _split_chain(sorted(chain, key=lambda element: element.boldness)):
            if len(part) < 2:
                continue
            style = weight_tier(math.exp(sum(math.log(element.boldness) for element in part) / len(part)))
            if style != WEIGHT_STYLES[-1] and not any(getattr(element, "stroke_weight", None) for element in part):
                continue
            for element in part:
                if rank(style) - rank(element.font_style) == 1:
                    element.font_style, element.font_style_reason = style, CHAIN_REASONS[style]


# 같은 쪽에서 같은 소리를 되풀이한 짧은 조각은 같은 굵기 칸으로 쓴다. 획 굵기를 믿기 어려운 짧은 조각은 쪽 단위 맞추기의
# 기준이 되지 못해(_unify_page_weights), 같은 글씨로 쓴 같은 소리가 굵기 문턱 양쪽으로 갈린 채 남는다 — 한 쪽에서 같은 신음을
# 세 번 내는데 한 번만 굵게 나오는 꼴. 굵기를 재서 굵게 정한 짧은 조각과 원문의 소리가 같고(_sound), 제 굵기가
# _SPEECH_WEAK_BOLD 이상이며, 그 조각의 굵기가 제 굵기 이상 _PAGE_BOLD_RATIO배 이하이고 원문 글자 크기가 비슷한 덜 굵은 짧은
# 조각을 그 칸으로 올린다. 소리가 다른 짧은 조각은 굵기가 가까워도 올리지 않는다 (짧은 조각의 굵기는 높게 재지기 쉽다).
# 굵기 점수만 높아 굵게 정해진 조각(굵기는 보통)은 기준이 되지 못한다 — 제 굵기보다 굵은 조각까지 끌어 올린다. 굵은 쪽을
# 내리지는 않는다
def _sound(element):
    """원문의 소리 — 부호·빈칸·늘임표를 빼고, 잇달아 되풀이한 글자는 하나로 줄인 글 (늘인 길이만 다른 소리는 같은 소리)."""
    out = []
    for char in element.original_text or "":
        if char.isalnum() and char != "ー" and (not out or out[-1] != char):
            out.append(char)
    return "".join(out)


def _unify_repeated_sounds(page_data):
    """굵게 판정된 짧은 조각과 같은 소리를 되풀이한, 굵기가 가까운 덜 굵은 짧은 조각을 그 굵기 칸으로 올린다.
    번역 고치기에서 글씨체를 정한 대사는 올리지도 근거로 삼지도 않는다."""
    rank = WEIGHT_STYLES.index
    short = [bubble.text_element for bubble in page_data.speech_bubbles
             if bubble.text_element.font_style in WEIGHT_STYLES and not bubble.text_element.style_choice
             and (getattr(bubble.text_element, "boldness", None) or 0.0) >= _SPEECH_WEAK_BOLD
             and not getattr(bubble.text_element, "stroke_weight", None) and _sound(bubble.text_element)]
    bases = [(element, element.font_style, element.font_style_reason) for element in short
             if rank(element.font_style) > 0 and element.font_style_reason in PAGE_BOLD_REASONS]
    for element in short:
        found = [(style, reason) for base, style, reason in bases
                 if base is not element and rank(style) > rank(element.font_style) and _sound(base) == _sound(element)
                 and element.boldness <= base.boldness <= _PAGE_BOLD_RATIO * element.boldness
                 and _weight_size_match(base, element, True)]
        if found:
            element.font_style, element.font_style_reason = max(found, key=lambda item: rank(item[0]))


def _letter_count(element):
    """원문의 글자 수 (부호·빈칸은 세지 않는다) — 적어도 1."""
    return max(1, sum(1 for char in element.original_text or "" if char.isalnum()))


def _shape_share(element, name):
    """모양 모델이 그 글씨 모양에 준 확률 — 상위 3개에 없으면 0."""
    return float((element.font_style_scores or {}).get(name, 0.0))


def _close_values(values, ratio):
    return all(values) and max(values) <= ratio * min(values)


def _same_handwriting(group, texts):
    """같은 짧은 소리에서 손글씨가 과반이면 그 획 보정을 함께 쓴다."""
    members = [texts[i] for i in group]
    hands = [e for e in members if e.font_style == "handwriting"]
    if not (len(members) / 2 < len(hands) < len(members)):
        return False
    if any(e.speech_style == "shouting" or not _shape_share(e, "handwriting") for e in members):
        return False
    if not _close_values([e.stem_ratio for e in members], _ATTACHED_STROKE_RATIO):
        return False
    gain = sum(e.stroke_gain or 0 for e in hands) / len(hands)
    for e in members:
        e.font_style, e.font_style_reason, e.stroke_gain = "handwriting", "repeated_handwriting", gain
    return True


def _match_pair(page, gray, i, j, joined):
    """같은 크기의 두 대사에서 글씨체나 굵기가 갈린 쪽을 맞춘다."""
    a, b = page.speech_bubbles[i], page.speech_bubbles[j]
    light, heavy = a.text_element, b.text_element
    if heavy.font_style == "standard":
        light, heavy = heavy, light
    if light.font_style != "standard" or heavy.font_style == "standard":
        return False
    if not same_size_px(light, heavy, source=lambda e: e.judged_size):
        return False
    attached = attached_boxes(a.bubble_box, b.bubble_box)
    if attached and not _one_interior(gray, a, b):
        return False
    if heavy.font_style == "handwriting":
        if not (joined and attached and heavy.speech_style == "standard" and light.speech_style == "standard"
                and _close_values([heavy.stroke_weight, light.stroke_weight], _PAGE_BOLD_RATIO)):
            return False
        letters = [_letter_count(e) for e in (light, heavy)]
        share = sum(n * _shape_share(e, "handwriting") for n, e in zip(letters, (light, heavy))) / sum(letters)
        if share >= HANDWRITING_MIN_PROB:
            return False
        heavy.font_style, heavy.font_style_reason, heavy.stroke_gain = "standard", "speech_shape", None
        return True
    if not same_size_px(light, heavy, source=speech_px) or heavy.speech_style != heavy.font_style:
        return False
    if joined and attached and light.stroke_weight and heavy.stroke_weight and heavy.font_style == "shouting":
        # 가장자리 잉크를 빼면 굵은 쪽의 세로획이 줄고 두 조각의 세로획이 일치하는지 본다.
        strong = interior_stems(page.image_rgb, heavy)
        plain = interior_stems(page.image_rgb, light)
        if (strong and plain and strong[0] > _SPEECH_BOLD_RATIO * strong[1]
                and _close_values([plain[0], plain[1], strong[1]], _PAGE_BOLD_RATIO)):
            heavy.font_style, heavy.font_style_reason = "standard", "interior_stem"
            return True
    if heavy.font_style != "semibold" or bool(heavy.stroke_weight) == bool(light.stroke_weight):
        return False
    if attached:
        # 위아래로 붙은 조각도 같은 흰 바탕과 비슷한 세로획이면 긴 쪽을 따른다.
        if not heavy.stroke_weight or not _close_values([light.stem_ratio, heavy.stem_ratio], _ATTACHED_STROKE_RATIO):
            return False
    elif not (light.stroke_weight and light.boldness >= _PANEL_LONG_BOLDNESS
              and (light.stroke_score or 0) >= _PANEL_LONG_SCORE
              and _close_values([light.stroke_per_em, heavy.stroke_per_em], _ATTACHED_STROKE_RATIO)):
        return False
    light.font_style, light.font_style_reason = "semibold", "panel_medium"
    return True


def _match_panel_dialogue(page, gray, group_of):
    """한 칸 안의 같은 소리와 이어진 대사, 두 풍선뿐인 칸의 짝을 맞춘다."""
    if gray is None:
        return
    texts = [b.text_element for b in page.speech_bubbles]
    keys = [i for i, e in enumerate(texts) if e.translated_text and not e.look_chosen and not e.style_inverted
            and e.judged_size and e.boldness and e.font_style_raw in ("standard", "handwriting")
            and e.font_style in (*WEIGHT_STYLES, "handwriting")]
    if len({texts[i].font_style for i in keys}) < 2:
        return
    panel = bubble_panels(page, gray, range(len(texts)))
    if not panel:
        return
    sounds = {}
    for i in keys:
        e = texts[i]
        if not e.stroke_weight and _sound(e):
            sounds.setdefault((panel[i], _sound(e)), []).append(i)
    used = set()
    for group in size_clusters(sounds.values(), lambda i: texts[i].judged_size):
        if _same_handwriting(group, texts):
            page.speech_size_groups.append(group)
            used.update(group)
    by_panel = {}
    for i, number in panel.items():
        by_panel.setdefault(number, []).append(i)
    bubbles = page.speech_bubbles
    available = set(keys) - used
    for indexes in by_panel.values():
        # 떨어진 풍선은 칸 구분이 되고 그 칸에 둘만 있을 때 짝으로 본다.
        if len(by_panel) > 1 and len(indexes) == 2:
            groups = [indexes]
        else:
            groups = linked_groups(indexes, lambda i, j: attached_boxes(bubbles[i].bubble_box, bubbles[j].bubble_box))
        for group in groups:
            if len(group) != 2 or not available.issuperset(group):
                continue
            i, j = group
            joined = group_of.get(i, -1) == group_of.get(j, -2)
            if _match_pair(page, gray, i, j, joined):
                page.speech_size_groups.append(group)


def _unify_speech_shapes(page_data, group_of):
    """이어지는 말에서 보통체와 명조로 갈린 조각을 한 글씨체로 쓴다 — 조각들의 모양 확률을 글자 수로 가중해 명조 쪽이 크면
    모두 해설 글꼴, 아니면 모두 보통체 (이유 speech_shape).

    굵게 쓰지 않는 보통체와, 모양 모델이 명조로 본 해설 글꼴만 다룬다 — 굵은 대사, 손글씨·꾸밈 글꼴, 네모 해설 상자라서 해설
    글꼴로 쓰는 보통체, 획 굵기로 쪽의 명조 대사에 맞춘 글(mincho_mate — 곁의 고딕 대사와 굵기로 이미 갈랐다)은 그대로 둔다. 맞닿은
    말풍선은 원문 글자 크기가 비슷하고 원문 획 굵기가 _ATTACHED_STROKE_RATIO배 안일 때만 이어지는 말로 본다. 획 굵기를 못 잰 짧은
    조각은 잇지 않는다 — 상자만 겹친 다른 사람의 말과 속말이 그 조각을 거쳐 한 글씨로 바뀐다. group_of: {말풍선 번호: 붙은 무리
    번호}."""
    bubbles = page_data.speech_bubbles

    def plain(element):
        return not element.style_choice and (
            element.font_style == "standard" or (element.font_style == "narration" and element.font_style_raw == "mincho"
                                                 and element.font_style_reason != "mincho_mate"))

    def linked(i, j):
        if group_of.get(i, -1) == group_of.get(j, -2):
            return True
        a, b = bubbles[i], bubbles[j]
        if not attached_boxes(a.bubble_box, b.bubble_box) or not same_size_px(a.text_element, b.text_element,
                                                                                source=speech_px):
            return False
        strokes = (getattr(a.text_element, "stroke_weight", None), getattr(b.text_element, "stroke_weight", None))
        return all(strokes) and max(strokes) <= _ATTACHED_STROKE_RATIO * min(strokes)

    keys = [i for i, bubble in enumerate(bubbles) if plain(bubble.text_element)]
    for group in linked_groups(keys, linked):
        members = [bubbles[i].text_element for i in group]
        if len({element.font_style for element in members}) < 2:
            continue
        counts = [_letter_count(element) for element in members]
        mincho = sum(count * _shape_share(element, "mincho") for count, element in zip(counts, members))
        standard = sum(count * _shape_share(element, "standard") for count, element in zip(counts, members))
        style = "narration" if mincho > standard else "standard"
        for element in members:
            if element.font_style != style:
                element.font_style, element.font_style_reason = style, "speech_shape"


def _settle_close_weights(page_data, page_gray, group_of):
    """원문 굵기가 거의 같은데 한쪽만 굵어진 이웃 대사를 한 굵기 칸으로 맞춘다 — 붙은 무리의 두 조각(_CLOSE_JOINED_RATIO배
    안)과 같은 칸의 긴 두 대사(_PAGE_BOLD_RATIO배 안), 원문 글자 크기가 비슷한 것만.

    붙은 무리에서 앞 단계가 올린 조각 곁에 긴 조각이 보통으로 남았으면 올린 쪽을 제 굵기 칸으로 되돌린다 — 제 굵기로 굵은
    조각이 그 무리에 없을 때만. 그 밖에는 두 굵기의 기하 평균이 _SPEECH_WEAK_BOLD 이상일 때 보통으로 남은 쪽을 굵은 쪽의
    칸으로 올리되, 올리면 더 가는 이어지는 말 짝과 새로 갈리는 대사는 그대로 둔다. group_of: {말풍선 번호: 붙은 무리 번호}."""
    bubbles = page_data.speech_bubbles
    texts = [bubble.text_element for bubble in bubbles]
    rank = WEIGHT_STYLES.index
    judged = [i for i, element in enumerate(texts) if element.font_style in WEIGHT_STYLES and not element.style_choice
              and element.translated_text and getattr(element, "boldness", None)]
    plain = [i for i in judged if texts[i].font_style == WEIGHT_STYLES[0]]
    bold = [i for i in judged if i not in plain and texts[i].font_style_reason in MEASURED_BOLD]
    own = {i: texts[i].speech_style if texts[i].speech_style in WEIGHT_STYLES else texts[i].font_style for i in bold}
    long_piece = {i for i in judged if getattr(texts[i], "stroke_weight", None)}
    back, near = {}, []
    for i in bold:
        for j in plain:
            weights = sorted((texts[i].boldness, texts[j].boldness))
            joined = group_of.get(i, -1) == group_of.get(j, -2)
            if (weights[1] > (_CLOSE_JOINED_RATIO if joined else _PAGE_BOLD_RATIO) * weights[0]
                    or not same_size_px(texts[i], texts[j], source=speech_px)):
                continue
            if joined and j in long_piece and rank(own[i]) < rank(texts[i].font_style):
                if not any(rank(own[k]) for k in bold if group_of.get(k, -1) == group_of[i]):
                    back[i] = own[i]
            elif math.sqrt(weights[0] * weights[1]) >= _SPEECH_WEAK_BOLD and (joined or {i, j} <= long_piece):
                near.append((i, j, joined))
    for i, style in back.items():
        texts[i].font_style, texts[i].font_style_reason = style, CHAIN_REASONS[style]
    near = [pair for pair in near if pair[0] not in back]
    if not near:
        return
    where = bubble_panels(page_data, page_gray, {i for pair in near for i in pair[:2]})
    lifted = {}
    for i, j, joined in near:
        if joined or where and where[i] == where[j]:
            lifted[j] = max(lifted.get(j, WEIGHT_STYLES[0]), texts[i].font_style, key=rank)
    for j, style in lifted.items():
        texts[j].font_style = style
    split = True
    while split:  # 되돌린 조각의 짝도 새로 갈리면 되돌린다
        split = [j for j in lifted if _lighter_partner(bubbles, group_of, j, texts[j].font_style)]
        for j in split:
            texts[j].font_style = WEIGHT_STYLES[0]
            del lifted[j]
    for j, style in lifted.items():
        texts[j].font_style_reason = CHAIN_REASONS[style]


def _same_weight_lettering(heavier, lighter, joined):
    """이어지는 두 대사를 한 글씨로 볼 것인가 — heavier가 더 굵게 판정된 쪽, joined는 붙은 무리인가.

    붙은 무리에서는 뚜렷이 보통 굵기로 재진 조각만 따로 둔다: 획 굵기를 믿을 만한 긴 조각이고, 보통 대사에 견준 굵기와 세로획
    배율이 둘 다 _SPEECH_WEAK_BOLD에 못 미칠 때. 맞닿은 말풍선은 원문 획 굵기가 _ATTACHED_STROKE_RATIO배 안이거나, 굵기가
    _SPEECH_WEAK_BOLD 이상이면서 굵은 쪽이 그 _SPEECH_BOLD_RATIO배 안일 때만 한 글씨로 본다."""
    weak = getattr(lighter, "boldness", None)
    if joined:
        if not getattr(lighter, "stroke_weight", None) or weak is None:
            return True
        return max(weak, getattr(lighter, "stem_ratio", None) or 0.0) >= _SPEECH_WEAK_BOLD
    strokes = (getattr(heavier, "stroke_weight", None), getattr(lighter, "stroke_weight", None))
    if (heavier.font_style_reason in MEASURED_BOLD and all(strokes)
            and max(strokes) <= _ATTACHED_STROKE_RATIO * min(strokes)):
        return True
    strong = getattr(heavier, "boldness", None)
    return bool(strong and weak and weak >= _SPEECH_WEAK_BOLD and strong <= _SPEECH_BOLD_RATIO * weak)


def _unify_speech_weights(page_data, group_of):
    """이어지는 말에서 더 굵게 판정된 대사와 원문 굵기가 가까운(_same_weight_lettering) 더 가는 대사를 그 굵기 칸으로 올린다.
    제 굵기로 굵게 판정된 대사만 기준이 된다 (올린 대사가 다시 다른 대사를 올리지 않는다). group_of: {말풍선 번호: 붙은
    무리 번호}."""
    bubbles = page_data.speech_bubbles
    rank = WEIGHT_STYLES.index
    bold = [(i, bubble) for i, bubble in enumerate(bubbles)
            if bubble.text_element.font_style in WEIGHT_STYLES[1:] and not bubble.text_element.style_choice
            and bubble.text_element.font_style_reason in MEASURED_BOLD]
    raised = []
    for index, lighter in enumerate(bubbles):
        element = lighter.text_element
        if element.font_style not in WEIGHT_STYLES[:-1] or element.style_choice:
            continue
        heavier = []
        for other_index, other in bold:
            source = other.text_element
            if rank(source.font_style) <= rank(element.font_style):
                continue
            joined = group_of.get(index, -1) == group_of.get(other_index, -2)
            weak = getattr(element, "boldness", None)
            if not joined and not (attached_boxes(other.bubble_box, lighter.bubble_box)
                                   and _weight_size_match(source, element, bool(weak and weak >= _SPEECH_WEAK_BOLD))):
                continue
            if _same_weight_lettering(source, element, joined):
                heavier.append(source)
        if heavier:
            raised.append((element, max(heavier, key=lambda found: rank(found.font_style))))
    for element, source in raised:
        element.font_style, element.font_style_reason = source.font_style, source.font_style_reason
