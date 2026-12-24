"""줄바꿈 후보의 어절 경계와 문장 연결을 관찰하는 계산 함수."""

import re
from functools import lru_cache

from src.text_wrapping import (
    PHRASE_END_MARKS, abbreviation_pair, break_tokens, is_determiner, ji_offsets, word_break_offsets,
)

# 뒤 어절과 붙여 읽는 한 글자 부사. 그 밖의 한 글자 어절은 일반 어절 경계로 다룬다.
_CLINGING_ADVERBS = ("안", "못", "잘", "다", "더", "또", "꼭", "좀", "참", "막", "딱", "쭉", "늘", "곧", "꽤", "확", "푹", "싹")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
CLINGING_ADVERBS = _CLINGING_ADVERBS
_UNITS = ("살", "번", "개", "명", "원", "권", "화", "회", "시", "분", "초", "년", "월", "일", "장", "층", "등", "배", "킬로", "미터")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
UNITS = _UNITS
_NUMBER_WORDS = ("다섯", "여섯", "일곱", "여덟", "아홉", "스무", "서른", "마흔", "예순", "일흔", "여든", "아흔")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
NUMBER_WORDS = _NUMBER_WORDS
_HONORIFICS = ("짱", "쨩", "씨", "군", "님", "선배", "양", "공")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
HONORIFICS = _HONORIFICS
# 뒤 서술어와 떨어지면 뜻이 거꾸로 읽히는 부사('안 / 돼')와, 앞 이름에서 떨어지면 홀로 남는 한 글자 호칭('이름 / 씨').
# 다른 뜻으로도 흔한 '양·공'은 뺀다
_NEGATIONS = ("안", "못")
_SHORT_HONORIFICS = ("짱", "쨩", "씨", "군", "님")
# 앞말에 붙어 읽히는 한 글자 명사 — 의존명사와 때를 가리키는 말(하루 전·다음 날). '걸·건·게'는 '거'에
# 조사가 줄어 붙은 꼴이다 (거를·거는·것이)
_BOUND_NOUNS = ("거", "것", "걸", "건", "게", "수", "때", "적", "줄", "데", "뿐", "전", "후", "날", "뒤", "쯤", "째")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
BOUND_NOUNS = _BOUND_NOUNS
# 관형사처럼 뒷말을 꾸미는 한 글자 대명사 (내 꿈·제 일)
_POSSESSIVES = ("내", "제", "니")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
POSSESSIVES = _POSSESSIVES
_EDGE_MARKS = re.compile(r"^[^0-9A-Za-z가-힣]+|[^0-9A-Za-z가-힣]+$")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
EDGE_MARKS = _EDGE_MARKS
_KO_PARTICLE_TAIL = re.compile(r"(이|가|은|는|을|를|의|도|만|야|아|이야|한테|에게|랑|이랑|과|와)?[^0-9A-Za-z가-힣]*$")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
KO_PARTICLE_TAIL = _KO_PARTICLE_TAIL
_PHRASE_END = re.compile(r"[^0-9A-Za-z가-힣]$")

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
PHRASE_END = _PHRASE_END

def count_phrase_joins(wrapped_text):
    """문장 부호로 끝난 어절 조각 뒤에서 줄을 바꾸지 않고 같은 줄에 뒷말을 이은 곳의 수 (띄어쓰기 없이 이은 곳도)."""
    return sum(1 for line in (wrapped_text or "").split("\n")
               for tokens in [break_tokens(line.split())]
               for (_, left), (_, right) in zip(tokens, tokens[1:])
               if left[-1] in PHRASE_END_MARKS and not abbreviation_pair(left, right))


_SENTENCE_END_MARKS = ".!?！？"

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
SENTENCE_END_MARKS = _SENTENCE_END_MARKS


def count_sentence_joins(wrapped_text):
    """문장을 끝내는 부호(.!?)로 끝난 어절 뒤에서 줄을 바꾸지 않고 같은 줄에 다음 문장의 첫말을 이은 곳의 수."""
    return sum(1 for line in (wrapped_text or "").split("\n")
               for tokens in [break_tokens(line.split())]
               for (_, left), (_, right) in zip(tokens, tokens[1:])
               if left[-1] in _SENTENCE_END_MARKS and not abbreviation_pair(left, right))


def _clings_forward(word):
    """한 글자 관형사·부사가 뒤 어절에 붙어 읽히는지('두 분'·'이 거'·'안 되는'). 쉼표·문장 부호로 끝나면('응,'·
    '어?') 거기서 말이 끊겨 아니다 — 그러지 않으면 부호 뒤에서 바꾼 줄이 붙일 짝 끊김으로 깎인다."""
    core = _EDGE_MARKS.sub("", word)
    return len(core) == 1 and not _PHRASE_END.search(word) and (_modifies_next(core) or core in _CLINGING_ADVERBS)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
clings_forward = _clings_forward


def _modifies_next(core):
    """뒷말을 꾸미는 한 글자 관형사·대명사인지."""
    return is_determiner(core) or core in _POSSESSIVES

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
modifies_next = _modifies_next


def _keep_together(left, right):
    """공백으로 나뉜 두 어절을 한 줄에 두어야 하는지."""
    a, b = _EDGE_MARKS.sub("", left), _EDGE_MARKS.sub("", right)
    if not a or not b:
        return False
    if _clings_forward(left):
        return True
    if (a[-1].isdigit() or a in _NUMBER_WORDS) and b.startswith(_UNITS):
        return True
    core = _KO_PARTICLE_TAIL.sub("", b) or b
    if core in _HONORIFICS:
        return True
    return core in _BOUND_NOUNS

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
keep_together = _keep_together


def _breaks_at(boundaries, wrapped_text):
    """줄 경계 가운데 boundaries(공백을 뺀 누적 글자 수)에 든 곳의 수."""
    count, cum = 0, 0
    lines = [line for line in (wrapped_text or "").split("\n") if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(" ", ""))
        count += cum in boundaries
    return count

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
breaks_at = _breaks_at


# 아래 세 가지 자리는 원문만으로 정해진다 — 줄바꿈 후보마다 다시 묻기 때문에 글마다 한 번만 찾는다

@lru_cache(maxsize=4096)
def _glued_boundaries(source_text):
    """붙여 두어야 할 두 어절 사이의 자리들."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            if left and right and (_keep_together(left, right) or abbreviation_pair(left, right)):
                boundaries.add(cum)
    return frozenset(boundaries)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
glued_boundaries = _glued_boundaries


@lru_cache(maxsize=4096)
def _single_word_boundaries(source_text):
    """한 글자 관형사 바로 뒤, 또는 한 글자 의존명사 바로 앞의 자리들."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            right_core = _KO_PARTICLE_TAIL.sub("", _EDGE_MARKS.sub("", right)) or right
            if right and ((_clings_forward(left) and _modifies_next(_EDGE_MARKS.sub("", left)))
                          or right_core in _BOUND_NOUNS):
                boundaries.add(cum)  # 한 글자 관형사 뒤, 또는 의존명사 앞('먹은 / 거')
    return frozenset(boundaries)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
single_word_boundaries = _single_word_boundaries


@lru_cache(maxsize=4096)
def _determiner_boundaries(source_text):
    """한 글자 관형사와 꾸미는 말 사이, 수와 단위 사이, '-아/어'와 거기 붙은 '지다' 사이의 자리들."""
    boundaries = set(ji_offsets(source_text))
    for paragraph_offset, paragraph in _paragraph_offsets(source_text):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            head = _EDGE_MARKS.sub("", right)
            if not head or not ("가" <= head[0] <= "힣" or head[0].isdigit()):
                continue
            core = _EDGE_MARKS.sub("", left)
            if is_determiner(left) or ((core[-1:].isdigit() or core in _NUMBER_WORDS) and head.startswith(_UNITS)):
                boundaries.add(cum)
    return frozenset(boundaries)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
determiner_boundaries = _determiner_boundaries


@lru_cache(maxsize=4096)
def close_pair_offsets(source_text):
    """부정 부사와 뒷말 사이, 이름과 한 글자 호칭 사이의 자리들 — 공백을 뺀 누적 글자 수."""
    boundaries = set()
    for paragraph_offset, paragraph in _paragraph_offsets(source_text or ""):
        words = paragraph.split(" ")
        cum = paragraph_offset
        for left, right in zip(words, words[1:]):
            cum += len(left)
            head = _EDGE_MARKS.sub("", right)
            if head and not _PHRASE_END.search(left) and (
                    _EDGE_MARKS.sub("", left) in _NEGATIONS
                    or (_KO_PARTICLE_TAIL.sub("", head) or head) in _SHORT_HONORIFICS):
                boundaries.add(cum)
    return frozenset(boundaries)


def count_glued_breaks(source_text, wrapped_text):
    """줄 경계 가운데 붙여 두어야 할 두 어절 사이에서 끊은 곳의 수."""
    return _breaks_at(_glued_boundaries(source_text or ""), wrapped_text)


def count_single_word_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사 바로 뒤, 또는 한 글자 의존명사 바로 앞에서 끊은 곳의 수."""
    return _breaks_at(_single_word_boundaries(source_text or ""), wrapped_text)

def count_determiner_breaks(source_text, wrapped_text):
    """줄 경계 가운데 한 글자 관형사와 꾸미는 말 사이, 수와 단위 사이, '-아/어지-' 사이에서 끊은 곳의 수."""
    return _breaks_at(_determiner_boundaries(source_text or ""), wrapped_text)


def _paragraph_offsets(text):
    offset = 0
    for paragraph in text.split("\n"):
        yield offset, paragraph
        offset += len(paragraph.replace(" ", ""))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
paragraph_offsets = _paragraph_offsets


@lru_cache(maxsize=4096)
def _word_edges(source_text):
    """원문의 어절 경계와 글의 처음·끝 자리."""
    return word_break_offsets(source_text) | {0, len(source_text.replace(" ", "").replace("\n", ""))}

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
word_edges = _word_edges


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
