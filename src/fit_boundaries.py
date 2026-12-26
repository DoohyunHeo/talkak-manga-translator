"""줄바꿈을 읽기 좋은지로 재고 견주는 한 곳.

붙여 읽는 어절 사이는 bond_table 하나가 정하고, 다시 나눈 줄이 앞의 줄보다 나빠졌는지는 worsens_breaks 하나로 묻는다.
무엇을 지킬지는 줄을 다시 나누는 까닭마다 정해 둔 기준(KEEP_WORDS부터 READING까지)에서 고른다.
새로 지켜야 할 줄바꿈이 생기면 부르는 쪽에 조건을 더하지 말고 표나 기준에 넣는다.
"""

import re
from functools import lru_cache
from itertools import accumulate

from src import phrase_rules
from src.break_marks import tight_boundaries
from src.text_wrapping import (
    DETERMINERS, PHRASE_END_MARKS, abbreviation_pair, break_tokens, count_inside_breaks, count_lone_middle_lines,
    count_midword_breaks, count_name_breaks, count_single_char_lines, count_unnatural_breaks, is_determiner, ji_offsets,
    word_break_offsets,
)

# 뒤 어절과 붙여 읽는 한 글자 부사. 그 밖의 한 글자 어절은 일반 어절 경계로 다룬다.
_CLINGING_ADVERBS = ("안", "못", "잘", "다", "더", "또", "꼭", "좀", "참", "막", "딱", "쭉", "늘", "곧", "꽤", "확", "푹", "싹")

_UNITS = ("살", "번", "개", "명", "원", "권", "화", "회", "시", "분", "초", "년", "월", "일", "장", "층", "등", "배", "킬로", "미터")

_NUMBER_WORDS = ("다섯", "여섯", "일곱", "여덟", "아홉", "스무", "서른", "마흔", "예순", "일흔", "여든", "아흔")

_HONORIFICS = ("짱", "쨩", "씨", "군", "님", "선배", "양", "공")

# 뒤 서술어와 떨어지면 뜻이 거꾸로 읽히는 부사('안 / 돼')와, 앞 이름에서 떨어지면 홀로 남는 한 글자 호칭('이름 / 씨').
# 다른 뜻으로도 흔한 '양·공'은 뺀다
_NEGATIONS = ("안", "못")
_SHORT_HONORIFICS = ("짱", "쨩", "씨", "군", "님")
# 앞말에 붙어 읽히는 한 글자 명사 — 의존명사와 때를 가리키는 말(하루 전·다음 날). '걸·건·게'는 '거'에
# 조사가 줄어 붙은 꼴이다 (거를·거는·것이)
_BOUND_NOUNS = ("거", "것", "걸", "건", "게", "수", "때", "적", "줄", "데", "뿐", "전", "후", "날", "뒤", "쯤", "째")

# 관형사처럼 뒷말을 꾸미는 한 글자 대명사 (내 꿈·제 일)
_POSSESSIVES = ("내", "제", "니")

# 관형사(DETERMINERS) 말고도, 줄만 다시 나눌 때 뒷말과 떼지 않는 한 글자 말
_FRONT_WORDS = ("내", "제", "큰", "전", "긴", "매", "겸")
_FOUR_LETTERS = re.compile(r"[가-힣]{4}[.!?…⋯‥！？]*")

_EDGE_MARKS = re.compile(r"^[^0-9A-Za-z가-힣]+|[^0-9A-Za-z가-힣]+$")

_KO_PARTICLE_TAIL = re.compile(r"(이|가|은|는|을|를|의|도|만|야|아|이야|한테|에게|랑|이랑|과|와)?[^0-9A-Za-z가-힣]*$")

_PHRASE_END = re.compile(r"[^0-9A-Za-z가-힣]$")


@lru_cache(maxsize=4096)
def count_phrase_joins(wrapped_text):
    """문장 부호로 끝난 어절 조각 뒤에서 줄을 바꾸지 않고 같은 줄에 뒷말을 이은 곳의 수 (띄어쓰기 없이 이은 곳도)."""
    return sum(1 for line in (wrapped_text or "").split("\n")
               for tokens in [break_tokens(line.split())]
               for (_, left), (_, right) in zip(tokens, tokens[1:])
               if left[-1] in PHRASE_END_MARKS and not abbreviation_pair(left, right))


_SENTENCE_END_MARKS = ".!?！？"


def count_sentence_joins(wrapped_text):
    """문장을 끝내는 부호(.!?)로 끝난 어절 뒤에서 줄을 바꾸지 않고 같은 줄에 다음 문장의 첫말을 이은 곳의 수."""
    return sum(1 for line in (wrapped_text or "").split("\n")
               for tokens in [break_tokens(line.split())]
               for (_, left), (_, right) in zip(tokens, tokens[1:])
               if left[-1] in _SENTENCE_END_MARKS and not abbreviation_pair(left, right))


@lru_cache(maxsize=4096)
def line_cuts(wrapped_text):
    """줄이 바뀐 자리들 — 공백을 뺀 누적 글자 수."""
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    return tuple(accumulate(len(line.replace(" ", "")) for line in lines[:-1]))


def _breaks_at(boundaries, wrapped_text):
    """줄 경계 가운데 boundaries(공백을 뺀 누적 글자 수)에 든 곳의 수."""
    return sum(at in boundaries for at in line_cuts(wrapped_text))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
breaks_at = _breaks_at


# 붙여 읽는 까닭 가운데 줄 끝이나 줄 앞에 홀로 남으면 낱말이 갈린 것만큼 읽기 나쁜 것
_LONE_WORDS = frozenset(("determiner", "possessive", "bound_noun"))
# 글자를 조금 줄여서라도 붙이는 것
_FIRM = frozenset(("determiner", "unit", "ji"))
# 뒷말이나 앞 이름에서 떨어지면 뜻이 거꾸로 읽히거나 홀로 남는 것
_CLOSE = frozenset(("negation", "title"))
_ABBREVIATION = frozenset(("abbreviation",))


def _bond_reasons(left, right):
    """띄어 쓴 두 어절을 한 줄에 두어야 하는 까닭들. 앞말이 쉼표·문장 부호로 끝나면('응,'·'어?') 거기서 말이 끊겨, 앞말이
    뒷말을 꾸미거나 앞 이름에 호칭이 붙은 것으로 보지 않는다."""
    if abbreviation_pair(left, right):
        yield "abbreviation"
    a, b = _EDGE_MARKS.sub("", left), _EDGE_MARKS.sub("", right)
    if not a or not b:
        return
    core = _KO_PARTICLE_TAIL.sub("", b) or b
    if not _PHRASE_END.search(left):
        if a in DETERMINERS:
            yield "determiner"
        if a in _POSSESSIVES:
            yield "possessive"
        if a in _NEGATIONS:
            yield "negation"
        if a in _CLINGING_ADVERBS:
            yield "adverb"
        if core in _SHORT_HONORIFICS:
            yield "title"
    if (a[-1].isdigit() or a in _NUMBER_WORDS) and b.startswith(_UNITS):
        yield "unit"
    if core in _HONORIFICS:
        yield "honorific"
    if core in _BOUND_NOUNS:
        yield "bound_noun"


@lru_cache(maxsize=4096)
def bond_table(source_text):
    """붙여 읽는 자리마다의 까닭들 {자리: 까닭 묶음} — 자리는 공백을 뺀 누적 글자 수. 띄어 쓴 두 어절 사이와, '-아/어'에
    붙은 '지다' 앞("ji")이 든다. 돌려준 dict는 고치지 않는다."""
    table = {at: frozenset(("ji",)) for at in ji_offsets(source_text)}
    at = 0
    for paragraph in source_text.split("\n"):
        words = paragraph.split(" ")
        for left, right in zip(words, words[1:]):
            at += len(left)
            reasons = frozenset(_bond_reasons(left, right)) if left and right else ()
            if reasons:
                table[at] = table.get(at, frozenset()) | reasons
        at += len(words[-1])
    return table


@lru_cache(maxsize=8192)
def _bonded(source_text, reasons):
    return frozenset(at for at, found in bond_table(source_text).items() if found & reasons)


@lru_cache(maxsize=4096)
def _glued_boundaries(source_text):
    """붙여 두어야 할 두 어절 사이의 자리들."""
    return frozenset(at for at, found in bond_table(source_text).items() if found != {"ji"})

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
glued_boundaries = _glued_boundaries


def close_pair_offsets(source_text):
    """부정 부사와 뒷말 사이, 이름과 한 글자 호칭 사이의 자리들 — 공백을 뺀 누적 글자 수."""
    return _bonded(source_text or "", _CLOSE)


def count_glued_breaks(source_text, wrapped_text):
    """줄 경계 가운데 붙여 두어야 할 두 어절 사이에서 끊은 곳의 수."""
    return _breaks_at(_glued_boundaries(source_text or ""), wrapped_text)


def count_single_word_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사 바로 뒤, 또는 한 글자 의존명사 바로 앞에서 끊은 곳의 수."""
    return _breaks_at(_bonded(source_text or "", _LONE_WORDS), wrapped_text)


def count_determiner_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사와 꾸미는 말 사이, 수와 단위 사이, '-아/어지-' 사이에서 끊은 곳의 수."""
    return _breaks_at(_bonded(source_text or "", _FIRM), wrapped_text)


def tight_break_weight(source_text, wrapped_text, minimum=0.0):
    """줄 경계가 놓인 붙여 읽는 자리들의 세기 합 (minimum보다 약한 자리는 세지 않는다). 한 글자 관형사·단위처럼 따로 더
    크게 깎는 자리(_glued_boundaries)는 겹쳐 깎지 않는다."""
    tight = tight_boundaries(source_text or "")
    if not tight:
        return 0.0
    glued = _glued_boundaries(source_text or "")
    total = 0.0
    for at in line_cuts(wrapped_text):
        weight = tight.get(at, 0.0)
        if at not in glued and weight >= minimum:
            total += weight
    return total


@lru_cache(maxsize=4096)
def guarded_cuts(source_text):
    """줄만 다시 나눌 때 끊지 않는 자리들 — 뒷말을 꾸미는 한 글자 말의 뒤와 네 글자 낱말의 한가운데."""
    spots, at = set(), 0
    for word in source_text.split():
        if _FOUR_LETTERS.fullmatch(word):
            spots.add(at + 2)
        at += len(word)
        if is_determiner(word) or word in _FRONT_WORDS:
            spots.add(at)
    return frozenset(spots)


# 줄바꿈 하나를 재는 항목들 — (번역문, 줄바꿈한 글)을 받아, 적을수록 읽기 좋은 값을 낸다

def _guarded_ties(source_text, wrapped_text):
    """줄 경계가 가른 세게 묶인 말의 세기 합 (phrase_rules.GUARD_MIN_WEIGHT 이상만). 사람이 식자한 책도 글자 크기를 위해
    절반쯤 가르는 약한 묶임은 세지 않는다."""
    return round(tight_break_weight(source_text, wrapped_text, phrase_rules.GUARD_MIN_WEIGHT), 6)


def _abbreviation_breaks(source_text, wrapped_text):
    return _breaks_at(_bonded(source_text, _ABBREVIATION), wrapped_text)


def _guarded_breaks(source_text, wrapped_text):
    return _breaks_at(guarded_cuts(source_text), wrapped_text)


def _sentence_joins(_, wrapped_text):
    return count_sentence_joins(wrapped_text)


def _single_char_lines(_, wrapped_text):
    return count_single_char_lines(wrapped_text)


def _lone_middle_lines(_, wrapped_text):
    return count_lone_middle_lines(wrapped_text)


# 줄을 다시 나누는 까닭마다 지키는 항목들. 크기나 자리가 걸린 단계에서 더 지키면 그만큼 글자가 작아지므로, 크기에서 얻는 것이
# 많은 단계일수록 적게 지킨다
_WORD_SPLITS = (count_midword_breaks, count_unnatural_breaks)
_PHRASES = (count_determiner_breaks, _guarded_ties, _sentence_joins)
# 크게 키우거나 크기를 바꿔 다시 찾는 단계 — 낱말·이름·약어 짝만
KEEP_WORDS = _WORD_SPLITS + (count_name_breaks, _abbreviation_breaks)
# 넘침·겹침을 피하는 단계
PLACING = KEEP_WORDS + (_single_char_lines,)
# 조금 키우거나 이웃과 크기를 맞추는 단계
GROWTH = KEEP_WORDS + _PHRASES + (count_glued_breaks, _lone_middle_lines)
# 그 단계에서 낱말을 형태소 경계로 가르기로 했을 때 — 가른 수는 보지 않는다
SPLIT_GROWTH = tuple(item for item in GROWTH if item not in _WORD_SPLITS)
# 큰 외침을 낱말을 갈라서라도 크게 두는 단계
SHOUTING = _PHRASES + (count_name_breaks, _abbreviation_breaks)
# 줄을 고르게 나누거나 이웃과 크기를 맞추는 단계 — 붙일 짝을 가르는 것은 그 단계의 점수가 따로 저울질한다
REFLOW = KEEP_WORDS + _PHRASES + (count_inside_breaks, _single_char_lines, _guarded_breaks)
# 그런 점수 없이 줄만 다시 나누는 단계 — 붙일 짝까지 모두
READING = REFLOW + (count_glued_breaks,)


def worsens_breaks(source_text, before, after, keeps=READING):
    """줄을 다시 나눈 글(after)이 앞의 줄바꿈(before)보다 keeps의 항목 가운데 하나라도 나빠지는지. 줄을 다시 나누는 단계는
    모두 이 검사 하나로 견준다."""
    source = source_text or ""
    return before != after and any(cost(source, after) > cost(source, before) for cost in keeps)


@lru_cache(maxsize=4096)
def _word_edges(source_text):
    """원문의 어절 경계와 글의 처음·끝 자리."""
    return word_break_offsets(source_text) | {0, len(source_text.replace(" ", "").replace("\n", ""))}


@lru_cache(maxsize=4096)
def _space_boundaries(source_text):
    """원문의 띄어쓰기·줄바꿈 자리들 — 공백을 뺀 누적 글자 수."""
    boundaries, count = set(), 0
    for ch in source_text:
        if ch in (" ", "\n"):
            boundaries.add(count)
        else:
            count += 1
    return frozenset(boundaries)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
space_boundaries = _space_boundaries


def _letters(text):
    return "".join(ch for ch in text if ch.isalnum())

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
letters = _letters


def _lead_stands_alone(source_text, lines):
    """첫 줄이 그것만으로 한 줄에 서는 말인지 — 문장 부호로 끝난 낱말('아!'·'응,')이고, 낱말 안의 부호 뒤에서 끊긴 것('농~/담')도
    다음 말의 첫머리를 되풀이한 더듬는 말('그, / 그게')도 아닐 때."""
    first = lines[0].strip()
    if (first[-1] not in PHRASE_END_MARKS or len(first.replace(" ", "")) not in _space_boundaries(source_text or "")
            or abbreviation_pair(first.split()[-1], lines[1].split()[0])):
        return False
    head = _letters(first)
    return not (head and _letters(lines[1]).startswith(head))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
lead_stands_alone = _lead_stands_alone


def _whole_word_lines(source_text, lines):
    """원문의 어절을 통째로 담은 줄 번호 — 줄 앞뒤가 모두 원문 어절 경계·끝과 맞는 줄."""
    boundaries = _word_edges(source_text or "")
    out, cum = set(), 0
    for idx, line in enumerate(lines):
        start, cum = cum, cum + len(line.replace(" ", ""))
        if start in boundaries and cum in boundaries:
            out.add(idx)
    return out

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
whole_word_lines = _whole_word_lines
