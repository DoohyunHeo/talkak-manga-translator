"""붙여 읽는 자리 규칙 — 번역문의 띄어쓰기마다, 그 자리에서 줄을 바꾸면 얼마나 어색한지를 앞뒤 낱말의 품사로 매긴다.

품사는 형태소 분석기 Kiwi(kiwipiepy)로 읽는다. 묶임의 종류마다 세기(0~1)를 둔다 — 사람이 식자한 책이 그 자리에서 줄을
얼마나 덜 바꾸는지를 따른 값이다.
- 가장 센 묶임: 의존명사 앞(할 수, 갈 거야), 관형사 뒤(그 사람, 무슨 일), 분석기가 한 낱말로 아는 여러 낱말짜리 이름,
  짧은 본용언에 붙여 쓴 보조용언 앞(해줘의 '해'와 '줘' 사이)
- 센 묶임: 한 낱말 꾸밈말과 꾸밈 받는 말(예쁜 꽃), 명사와 '같다'(꿈 같은, 바보 같아)
- 보통: 보조용언 앞(먹어 버렸어·해도 돼), 의존명사와 그 서술어(수 있어), '~의'와 뒷말(나의 꿈), 부사와 서술어(잘 했어),
  이어 쓴 명사(생일 선물), 명사와 수(레벨 5), 명사와 있다·없다·하다(필요 없어, 말 했잖아)
- 약함: 보어와 되다·아니다(어른이 됐어), 있다·없다와 그 주어(시간이 없어), 조사 없는 명사와 서술어, 여러 낱말로 된
  꾸밈절과 그 뒷말
- 아주 약함: 주어·목적어·부사어·주제어·이어지는 절과 그 뒤 서술어, 대명사와 뒷말 — 다른 자리와 견줄 때만 쓰인다
문장 부호 뒤와 그 밖의 자리는 자유롭게 끊는 자리다. 자리는 공백을 뺀 누적 글자 수로 적는다.
분석기를 쓸 수 없으면 규칙 없이(빈 결과) 돈다.

같은 분석기로 번역문의 띄어쓰기도 한 가지 다듬는다(attach_auxiliaries) — '-아/어' 꼴의 짧은 본용언 뒤에 띄어 쓴
보조용언(주다·드리다·보다·버리다·두다)을 본용언에 붙인다. 사람이 식자한 책이 이 자리를 대부분 붙여 쓴다.
그렇게 붙여 쓴 자리(auxiliary_seams)는 낱말 안이지만 줄을 바꿀 수 있는 자리로 두고 가장 센 묶임으로 친다 — 붙여 쓴
말은 한 줄에 두는 것이 먼저이고, 그러느라 글씨가 한참 작아지거나 다른 낱말이 중간에서 갈릴 때만 그 자리에서 줄을 바꾼다.

낱말을 갈라야만 할 때 갈라도 읽히는 자리(morph_seams)도 같은 분석기로 찾는다 — 낱말 안의 형태소 경계 가운데 뒤
형태소가 새 덩어리를 여는 자리다. 낱말 안을 끊지 않을 이름·지명(name_spans)도 찾는다.
"""
import logging
import re
import threading
from functools import lru_cache

logger = logging.getLogger(__name__)

# 묶임의 종류마다의 세기 — 그 자리에서 줄을 바꿀 때 벌점에 곱하는 값
_WEIGHTS = {
    "bound_noun": 1.0, "determiner": 1.0, "joined": 1.0, "attached": 1.0,
    "modifier": 0.8, "like": 0.8,
    "auxiliary": 0.6, "bound_idiom": 0.6, "genitive": 0.6,
    "adverb": 0.5, "noun_noun": 0.5, "noun_number": 0.5, "noun_idiom": 0.5,
    "complement": 0.4, "existence": 0.4, "noun_predicate": 0.4, "bound_predicate": 0.4,
    "clause": 0.3,
    "pronoun": 0.2, "topic": 0.2, "argument": 0.2, "oblique": 0.2,
    "clause_predicate": 0.1,
}
# 앞말이 그 앞말과 묶여 있으면(여러 낱말로 된 꾸밈말·명사구) 뒷말과의 묶임에 곱하는 값 — 긴 꾸밈말 뒤에서는 줄을 바꿔도 된다
_AFTER_BOUND = {"modifier": 0.5, "genitive": 0.5, "noun_predicate": 0.5, "bound_predicate": 0.5, "noun_noun": 0.75}
# 이 묶임 뒤의 꾸밈말은 약하게 보지 않는다 — '꿈 같은 이야기'는 세 낱말이 한 덩어리다
_KEEPS_MODIFIER = ("like",)
# 이 값 이상으로 묶인 말은 줄 끝에 홀로 남기지 않고 다음 줄로 넘긴다 (text_wrapping.wrap_keep_phrases)
CARRY_MIN_WEIGHT = 0.5
# 이 값 이상으로 묶인 말은 크기를 키우거나 맞추려고 가르지 않는다 (fit_boundaries.worsens_breaks) — 사람이 식자한 책이
# 굳게 지키는 묶임만이다. 그보다 약한 묶임은 책에서도 글자 크기를 위해 절반쯤 가른다
GUARD_MIN_WEIGHT = 0.8
# 끊어 읽기 표시를 받은 글에서 표시가 없던 띄어쓰기의 세기 하한 — 품사 규칙이 더 세게 본 자리는 그 세기를 쓴다
MARKED_TIGHT = 0.4

PHRASE_END_MARKS = _PHRASE_END_MARKS = ",.!?…⋯~〜—！？"
_CLOSERS = "」』)]”’\"'》〉"
_OPENERS = "「『([“‘\"'《〈"
_SYMBOL_TAGS = ("SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW", "SB")
_NOUN_TAGS = ("NNG", "NNP", "NR", "SL", "SN", "SH", "XSN", "XR")
# 의존명사·조사 없는 명사와 한 덩어리로 읽는 서술어 (수 있다·것 같다·줄 알다·리 없다, 필요 없다·말 하다)
_BOUND_PREDICATES = ("있", "없", "같", "알", "모르", "하", "되", "아니", "싶")
# 이 어미 뒤의 '되다'는 보조용언처럼 앞말과 한 덩어리다 (해도 되다·해야 되다·하면 되다·하게 되다)
_BECOME_ENDINGS = ("어도", "아도", "어야", "아야", "여야", "면", "으면", "게", "도록")
# '같다' 앞에서 견주는 말에 붙는 조사 (너와 같은)
_WITH_PARTICLES = ("와", "과", "랑", "이랑", "하고")
# 본용언에 붙여 쓰는 보조용언과 그 앞의 연결 어미 (해 줘 → 해줘, 먹어 봐 → 먹어봐)
_ATTACHED_AUXILIARIES = ("주", "드리", "보", "버리", "두")
_CONNECTIVE_ENDINGS = ("어", "아", "여")
# 본용언이 이보다 길면 띄어 쓴 대로 둔다 — 긴 본용언 뒤는 사람이 식자한 책도 절반쯤 띄어 쓴다
_ATTACH_MAX_VERB_CHARS = 2
# 붙여 쓴 보조용언의 첫 글자 — 분석기에 묻기 전에 낱말을 거른다 (주·줘·줬, 드리, 보·봐·봤, 버리, 두·둬·뒀과 그 활용)
_AUXILIARY_FIRST_LETTERS = frozenset("주줘줬준줄줌줍드보봐봤본볼봄봅버두둬뒀둔둘둠둡")

_lock = threading.Lock()
_analyzer = None
_analyzer_failed = False
_pending = None


class _AnalysisUnavailable(Exception):
    """분석기가 답하지 못했다 — partial은 이번에만 쓰는 값이고, 예외로 돌려주어 덜 된 결과가 캐시에 남지 않게 한다."""

    def __init__(self, partial=()):
        super().__init__()
        self.partial = partial


def start_preparation():
    """책의 서체 계측을 막지 않고 CPU 분석기를 한 번 준비한다."""
    global _pending
    try:
        from src import config

        if (int(getattr(config, "PASS1_IMAGE_LOAD_WORKERS", 1)) <= 1
                or not str(getattr(config, "DEVICE", "")).startswith("cuda")):
            return
        with _lock:
            if _analyzer is None and not _analyzer_failed and _pending is None:
                from src import phrase_worker
                _pending = phrase_worker.start()
    except Exception:
        # 선택 기능이다. 처음 필요할 때 같은 동기식 로더를 써도 된다.
        return


def _kiwi():
    """형태소 분석기 — 처음 쓸 때 한 번 읽는다. 읽지 못하면 None (한 번만 알린다)."""
    global _analyzer, _analyzer_failed, _pending
    if _pending is not None:
        pending, _pending = _pending, None
        _analyzer = pending.connect()
    if _analyzer is None and not _analyzer_failed:
        try:
            from kiwipiepy import Kiwi
            _analyzer = Kiwi()
        except Exception as e:  # noqa: BLE001 — 분석기가 없어도 식자는 규칙 없이 돈다
            _analyzer_failed = True
            logger.warning(f"형태소 분석기(kiwipiepy)를 읽지 못해 붙여 읽는 자리 규칙 없이 줄을 나눕니다: {e}")
    return _analyzer


def install_typeset_analyzer(analyzer):
    """독립 식자 작업자에서 부모 분석기로 요청을 보내는 대리자를 쓴다."""
    global _analyzer
    _analyzer = analyzer


def typeset_tokens(text):
    """같은 분석기와 잠금으로 읽고 프로세스 사이에 필요한 필드만 보낸다."""
    with _lock:
        analyzer = _kiwi()
        if analyzer is None:
            raise RuntimeError("형태소 분석기를 사용할 수 없음")
        return [(t.form, t.tag, t.start, t.len, getattr(t, "oov", False))
                for t in analyzer.tokenize(text)]


def preload():
    """분석기를 미리 읽어 둔다 — 첫 쪽이 읽는 시간을 기다리지 않게."""
    with _lock:
        _kiwi()


def _word_morphs(kiwi, words):
    """(낱말마다 그 안의 형태소 (꼴, 품사) 목록, 한 형태소가 띄어쓰기를 넘어 이어진 자리의 번호들) — 기호는 빼고, 불규칙
    활용 표시(-I·-R)는 뗀다. 띄어쓰기를 넘는 형태소는 여러 낱말로 된 이름이다."""
    ends, at = [], 0
    for word in words:
        at += len(word)
        ends.append(at)
        at += 1
    per_word = [[] for _ in words]
    joined = set()
    index = 0
    for token in kiwi.tokenize(" ".join(words)):
        while index < len(ends) - 1 and token.start >= ends[index]:
            index += 1
        tag = token.tag.split("-")[0]
        if tag in _SYMBOL_TAGS:
            continue
        per_word[index].append((token.form, tag))
        last = index
        while last < len(ends) - 1 and token.start + token.len > ends[last] + 1:
            joined.add(last)
            last += 1
            per_word[last].append((token.form, tag))
    return per_word, joined


def _is_predicate(morphs):
    """용언으로 시작하는 낱말인지 — 동사·형용사·아니다, 또는 명사·어근에 -하다/-되다가 붙은 꼴."""
    if not morphs:
        return False
    first = morphs[0][1]
    if first in ("VV", "VA", "VCN"):
        return True
    return first in ("NNG", "XR", "MAG") and len(morphs) > 1 and morphs[1][1] in ("XSV", "XSA")


def _is_verb(morphs):
    """동사로 시작하는 낱말인지 (명사에 -하다/-되다가 붙은 꼴도)."""
    return bool(morphs) and (morphs[0][1] == "VV" or (len(morphs) > 1 and morphs[1][1] == "XSV"))


def _adjective_modifier(morphs):
    """형용사의 관형형인지(예쁜·진지한) — 동사의 관형형(가는·도전하는)은 앞말을 거느린 절일 때가 많다."""
    stems = [tag for _, tag in morphs[:-1] if tag != "EP"]
    return bool(stems) and stems[-1] in ("VA", "XSA")


def _bond(left, right, first_in_segment):
    """앞뒤 낱말의 묶임 종류 (없으면 빈 문자열) — 앞 낱말이 그 앞말과 묶였는지는 보기 전의 값."""
    if not left or not right:
        return ""
    last, first = left[-1][1], right[0][1]
    stem = right[0][0]
    predicate = _is_predicate(right)
    if first == "VX" or (last == "EC" and right[0] == ("되", "VV") and left[-1][0] in _BECOME_ENDINGS):
        return "auxiliary"
    # 의존명사 바로 뒤에 다시 명사가 붙어 있으면 모르는 낱말을 잘못 쪼갠 것이다
    if first == "NNB" and not (len(right) > 1 and right[1][1] in _NOUN_TAGS):
        return "bound_noun"
    if last == "MM":
        return "determiner"
    if (first == "VA" and stem == "같"
            and (last in _NOUN_TAGS + ("NP", "NNB") or (last == "JKB" and left[-1][0] in _WITH_PARTICLES))):
        return "like"
    if last == "NNB" and predicate:
        return "bound_idiom" if stem in _BOUND_PREDICATES else "bound_predicate"
    if last == "JKC" or (last == "JX" and first == "VCN"):
        return "complement"
    # 뒷말이 '-게' 꼴이면 그 말도 부사어라 앞의 부사와 한 덩어리가 아니다 (어쩌다 이렇게)
    if last == "MAG" and predicate and right[-1] != ("게", "EC"):
        return "adverb"
    if last == "ETM":
        if left[-1][0] == "란":  # '~(이)란'은 주제어로 쓰일 때가 많다
            return "topic"
        return "modifier" if _adjective_modifier(left) or first_in_segment else "clause"
    if last == "JKG":
        return "genitive"
    if last in _NOUN_TAGS and predicate:
        return "noun_idiom" if stem in _BOUND_PREDICATES else "noun_predicate"
    if last in _NOUN_TAGS and first in ("SN", "NR"):
        return "noun_number"
    # 고유명사끼리 또는 고유명사와 단독 명사는 띄어 쓴 이름·지명일 수 있다.
    # 조사가 붙은 일반명사는 앞 이름과 다른 구일 수 있다.
    if last == "NNP" and (first == "NNP" or (first == "NNG" and len(right) == 1)):
        return "joined"
    if last in _NOUN_TAGS and first in _NOUN_TAGS + ("NP",):
        return "noun_noun"
    if last == "NP" and (predicate or first in _NOUN_TAGS + ("NP",)):
        return "pronoun"
    if last in ("JKS", "JX") and first in ("VA", "VV") and stem in ("있", "없"):
        return "existence"
    if last in ("JKS", "JKO") and predicate:
        return "argument"
    if last in ("JKB", "JX") and _is_verb(right):
        return "oblique"
    if last == "EC" and first == "VV":
        return "clause_predicate"
    return ""


def _line_weights(kiwi, words):
    """한 문단(줄바꿈 없는 글)의 띄어쓰기마다 묶임의 세기 0~1."""
    per_word, joined = _word_morphs(kiwi, words)
    weights = []
    previous, previous_kind, first_in_segment = 0.0, "", True
    for i in range(len(words) - 1):
        left_word, right_word = words[i], words[i + 1]
        if left_word and left_word[-1] in _PHRASE_END_MARKS:
            weights.append(0.0)
            previous, previous_kind, first_in_segment = 0.0, "", True
            continue
        kind = _bond(per_word[i], per_word[i + 1], first_in_segment)
        weight = _WEIGHTS.get(kind, 0.0)
        if previous > 0 and not (kind == "modifier" and previous_kind in _KEEPS_MODIFIER):
            weight *= _AFTER_BOUND.get(kind, 1.0)
        if i in joined:
            weight = _WEIGHTS["joined"]
        elif left_word and left_word[-1] in _CLOSERS:
            weight = 0.0
        elif right_word and right_word[0] in _OPENERS:
            weight *= 0.5
        weights.append(weight)
        previous, previous_kind, first_in_segment = weight, kind, False
    return weights


def attach_auxiliaries(text):
    """'-아/어' 꼴의 짧은 본용언 뒤에 띄어 쓴 보조용언(주다·드리다·보다·버리다·두다)을 본용언에 붙인 글.

    본용언이 한글 _ATTACH_MAX_VERB_CHARS 글자 이하이고 둘 사이가 띄어쓰기 하나일 때만 붙인다. 보조용언이 잇따르면
    첫 보조용언만 붙이고, 본용언이 앞의 '-아/어' 꼴 용언에 이어진 말이면(사 와 줘) 붙이지 않는다. 분석기를 쓸 수 없으면
    글을 그대로 돌려준다."""
    if not text or " " not in text:
        return text
    with _lock:
        kiwi = _kiwi()
        if kiwi is None:
            return text
        try:
            tokens = kiwi.tokenize(text)
        except Exception as e:  # noqa: BLE001 — 분석 실패는 띄어쓰기를 그대로 둔다
            logger.debug(f"보조용언 붙이기 분석 실패: {e}")
            return text
    drops = []
    for index in range(1, len(tokens)):
        previous, current = tokens[index - 1], tokens[index]
        if not _attached_auxiliary(current) or not _connects(previous):
            continue
        gap = previous.start + previous.len
        if text[gap:current.start] != " ":
            continue
        start = max(text.rfind(" ", 0, gap), text.rfind("\n", 0, gap)) + 1
        verb = text[start:gap]
        if not 0 < len(verb) <= _ATTACH_MAX_VERB_CHARS or not all("가" <= ch <= "힣" for ch in verb):
            continue
        first = index - 1
        while first > 0 and tokens[first - 1].start >= start:
            first -= 1
        if first > 0 and _connects(tokens[first - 1]):
            continue
        drops.append(gap)
    for gap in reversed(drops):
        text = text[:gap] + text[gap + 1:]
    return text


def _connects(token):
    """'-아/어' 꼴 연결 어미인지."""
    return token.tag.split("-")[0] == "EC" and token.form in _CONNECTIVE_ENDINGS


def _attached_auxiliary(token):
    """본용언에 붙여 쓰는 보조용언인지."""
    return token.tag.split("-")[0] == "VX" and token.form in _ATTACHED_AUXILIARIES


@lru_cache(maxsize=8192)
def _run_seams(run):
    """한글로만 된 말에서 짧은 본용언에 붙여 쓴 보조용언이 시작하는 글자 번호들."""
    if not any(run[at:at + 1] in _AUXILIARY_FIRST_LETTERS for at in range(1, _ATTACH_MAX_VERB_CHARS + 1)):
        return ()
    with _lock:
        try:
            kiwi = _kiwi()
            tokens = kiwi.tokenize(run) if kiwi is not None else None
        except Exception as e:  # noqa: BLE001 — 분석 실패는 그 말만 이음매 없이
            logger.debug(f"붙여 쓴 보조용언 분석 실패: {e}")
            tokens = None
    if tokens is None:
        raise _AnalysisUnavailable
    return tuple(current.start for previous, current in zip(tokens, tokens[1:])
                 if 0 < current.start <= _ATTACH_MAX_VERB_CHARS and _attached_auxiliary(current) and _connects(previous)
                 and previous.start + previous.len == current.start)


def auxiliary_seams(word):
    """낱말 안에서 짧은 본용언에 붙여 쓴 보조용언(주다·드리다·보다·버리다·두다)이 시작하는 글자 번호들 — 띄어 썼다면
    띄어쓰기가 있었을 자리다(해|줘, 먹어|봐). 본용언의 길이 기준은 attach_auxiliaries와 같고, 분석기가 한 낱말로 아는
    말(도와주다·알아보다)에는 없다. 분석기를 쓸 수 없으면 빈 튜플."""
    try:
        return _auxiliary_seams(word)
    except _AnalysisUnavailable as e:
        return e.partial


@lru_cache(maxsize=8192)
def _auxiliary_seams(word):
    seams, i, n = [], 0, len(word)
    incomplete = False
    while i < n:
        if not "가" <= word[i] <= "힣":
            i += 1
            continue
        j = i
        while j < n and "가" <= word[j] <= "힣":
            j += 1
        try:
            seams.extend(i + at for at in _run_seams(word[i:j]))
        except _AnalysisUnavailable:
            incomplete = True
        i = j
    result = tuple(seams)
    if incomplete:
        raise _AnalysisUnavailable(result)
    return result


def seam_spots(text):
    """글에서 붙여 쓴 보조용언 앞 자리들 {자리: 세기} — 자리는 공백을 뺀 누적 글자 수."""
    try:
        return _seam_spots(text)
    except _AnalysisUnavailable as e:
        return e.partial


def _seam_spots(text):
    spots, count = {}, 0
    incomplete = False
    for word in (text or "").replace("\n", " ").split(" "):
        try:
            seams = _auxiliary_seams(word)
        except _AnalysisUnavailable as e:
            seams, incomplete = e.partial, True
        for at in seams:
            spots[count + at] = _WEIGHTS["attached"]
        count += len(word)
    if incomplete:
        raise _AnalysisUnavailable(spots)
    return spots


def tight_spots(text):
    """글의 붙여 읽는 자리들 {자리: 세기} — 자리는 공백을 뺀 누적 글자 수, 세기는 0보다 크고 1 이하. 띄어쓰기 자리와
    낱말 안의 붙여 쓴 보조용언 앞(seam_spots)이 든다. 분석기를 쓸 수 없을 때는 빈 dict. 돌려준 dict는 고치지 않는다."""
    try:
        return _tight_spots(text)
    except _AnalysisUnavailable as e:
        return e.partial


@lru_cache(maxsize=8192)
def _tight_spots(text):
    if not text:
        return {}
    incomplete = False
    try:
        spots = _seam_spots(text)
    except _AnalysisUnavailable as e:
        spots, incomplete = e.partial, True
    if " " in text:
        count = 0
        with _lock:
            try:
                kiwi = _kiwi()
            except Exception as e:  # noqa: BLE001 — 분석 실패는 규칙 없이
                logger.debug(f"붙여 읽는 자리 분석 실패: {e}")
                kiwi = None
            if kiwi is None:
                raise _AnalysisUnavailable(spots)
            for paragraph in text.split("\n"):
                words = paragraph.split(" ")
                try:
                    weights = _line_weights(kiwi, words) if len(words) > 1 else []
                except Exception as e:  # noqa: BLE001 — 분석 실패는 그 문단만 규칙 없이
                    weights, incomplete = [], True
                for i, word in enumerate(words):
                    count += len(word)
                    if i < len(weights) and weights[i] > 0 and word:
                        spots[count] = weights[i]
    if incomplete:
        raise _AnalysisUnavailable(spots)
    return spots


# ── 낱말 안에서 갈라도 읽히는 자리 ───────────────────────────────────────────
# 뒤 형태소의 품사로 가린다. 앞말 뒤에서 새로 시작하는 용언, 어미가 붙는 줄기, 다른 명사와 붙어 한 낱말을 이루는 체언·어근
_SEAM_PREDICATES = ("VV", "VA", "VX", "XSV", "XSA")
_SEAM_ENDINGS = ("EF", "EC", "ETN", "ETM")
_SEAM_STEMS = ("VV", "VA", "VX", "VCN", "XSV", "XSA")
_SEAM_HEADS = ("NNG", "NNP", "XR", "SL", "SH")
# 뒷말과 떨어지면 안 되는 앞 형태소 — 수(와 단위)·접두사·관형사
_SEAM_BOUND_LEFT = ("SN", "NR", "XPN", "MM")


def _spelled_out(text, token):
    """두 글자 이상인 형태소가 줄어들거나 바뀌지 않고 제 꼴대로 적혔는지."""
    return token.len >= 2 and text[token.start:token.start + token.len] == token.form


def _opens_seam(text, left, right):
    """이어 쓴 두 형태소 사이가 갈라도 읽히는 자리인지."""
    before, tag = left.tag.split("-")[0], right.tag.split("-")[0]
    if before in _SEAM_BOUND_LEFT:
        return False
    if tag.startswith("J"):
        return right.len >= 2
    if tag in ("VCP", "SSO"):
        return True
    if tag in _SEAM_PREDICATES:
        return before in _SEAM_HEADS or (before == "EC" and tag in ("VV", "VX"))
    if tag in _SEAM_ENDINGS:
        return before in _SEAM_STEMS and _spelled_out(text, left) and _spelled_out(text, right)
    if tag in ("NNG", "NNP"):
        return before in _SEAM_HEADS and left.len >= 2 and right.len >= 2
    return tag == "IC" and before == "IC"


@lru_cache(maxsize=4096)
def _morphs(paragraph):
    """줄바꿈 없는 글의 형태소들."""
    with _lock:
        try:
            kiwi = _kiwi()
            if kiwi is not None:
                return tuple(kiwi.tokenize(paragraph))
        except Exception as e:  # noqa: BLE001 — 분석 실패는 그 글만 형태소 없이
            logger.debug(f"형태소 분석 실패: {e}")
    raise _AnalysisUnavailable


def _morphs_or_empty(paragraph):
    try:
        return _morphs(paragraph)
    except _AnalysisUnavailable:
        return ()


def clause_subject_spots(paragraph):
    """줄바꿈 없는 글에서 주어(…이/가)와 바로 뒤 꾸밈절 서술어(관형형) 사이의 띄어쓰기 자리들 — 공백을 뺀 누적 글자 수.
    '내가 만든 집'의 '내가'와 '만든' 사이다. 분석기를 쓸 수 없으면 빈 튜플."""
    try:
        return _clause_subject_spots(paragraph)
    except _AnalysisUnavailable:
        return ()


@lru_cache(maxsize=4096)
def _clause_subject_spots(paragraph):
    words = paragraph.split(" ")
    if len(words) < 3:
        return ()
    with _lock:
        try:
            kiwi = _kiwi()
            parsed = _word_morphs(kiwi, words) if kiwi is not None else None
        except Exception as e:  # noqa: BLE001 — 분석 실패는 그 글만 규칙 없이
            logger.debug(f"형태소 분석 실패: {e}")
            parsed = None
    if parsed is None:
        raise _AnalysisUnavailable
    per_word, _ = parsed
    spots, count = [], 0
    for i in range(len(words) - 1):
        count += len(words[i])
        left, right = per_word[i], per_word[i + 1]
        if left and right and left[-1][1] == "JKS" and right[-1][1] == "ETM" and _is_predicate(right):
            spots.append(count)
    return tuple(spots)


def is_predicate_end(paragraph, at):
    """해당 음절이 보조용언이나 종결어미에 속하는지. 축약형은 한 음절에 두 품사가 겹칠 수 있다."""
    return any(t.tag.split("-")[0] in ("VX", "EF") and t.start <= at < t.start + t.len
               for t in _morphs_or_empty(paragraph))


def spans_one_morph(letters, at):
    """띄어쓰기 없는 글 letters에서 글자 번호 at을 가로지르는 형태소가 있는지 — 그 앞뒤 글자가 한 낱말로 읽힌다는 뜻이다.
    분석기를 쓸 수 없으면 False."""
    return any(token.start < at < token.start + token.len for token in _morphs_or_empty(letters))


_LONG_NOUN = 5  # 글자 수가 이 이상인 명사는 대개 두 낱말을 이은 말이라 두 글자 이상씩 갈라도 읽힌다


def inside_noun(paragraph, at):
    """줄바꿈 없는 글의 글자 번호 at이 한 명사의 한가운데인지 (할아버|지). 긴 명사(_LONG_NOUN)는 양쪽에 두 글자 이상
    남는 자리(중앙|도서관)를 한가운데로 보지 않는다. 분석기를 쓸 수 없으면 False."""
    for token in _morphs_or_empty(paragraph):
        if token.tag == "NNG" and token.start < at < token.start + token.len:
            return token.len < _LONG_NOUN or min(at - token.start, token.start + token.len - at) < 2
    return False


def name_spans(paragraph):
    """줄바꿈 없는 글에서 이름·지명으로 볼 구간들 ((시작, 끝) 글자 번호, 오름차순).

    고유명사와 사전에 없는 명사(처음 보는 이름·지명은 대개 여기에 든다)가 띄어쓰기 없이 이어진 구간이고, 바로 뒤에 붙은
    접미사(-네·-들·-님)까지 넣는다. 띄어쓰기를 넘는 이름은 어절마다 따로 든다. 분석기를 쓸 수 없으면 빈 튜플."""
    try:
        return _name_spans(paragraph)
    except _AnalysisUnavailable:
        return ()


@lru_cache(maxsize=4096)
def _name_spans(paragraph):
    spans = []
    for token in _morphs(paragraph):
        tag = token.tag.split("-")[0]
        joins = bool(spans) and spans[-1][1] == token.start
        if tag == "NNP" or (tag == "NNG" and getattr(token, "oov", False)):
            at = token.start
            for part in paragraph[token.start:token.start + token.len].split(" "):
                if part and joins:
                    spans[-1][1] = at + len(part)
                elif part:
                    spans.append([at, at + len(part)])
                at += len(part) + 1
                joins = False
        elif tag == "XSN" and joins:
            spans[-1][1] = token.start + token.len
    return tuple((start, end) for start, end in spans)


def morph_seams(paragraph):
    """줄바꿈 없는 글에서, 낱말 안의 형태소 경계 가운데 갈라도 읽히는 자리의 글자 번호들 (오름차순).

    뒤 형태소가 새 덩어리를 여는 자리만 든다:
    - '이다' 활용 앞 (학생|이에요), 두 글자 이상 조사 앞 (학교|에서는)
    - 체언·어근 뒤 용언 앞 (공부|하는데, 부탁|드립니다), 연결 어미 뒤 동사·보조용언 앞 (뛰어|내렸다)
    - 제 꼴대로 적힌 두 글자 이상 줄기와 두 글자 이상 어미 사이 (모르|잖아)
    - 두 글자 이상 명사끼리 붙은 자리 (여름|방학), 되풀이한 감탄사 사이 (어이|어이), 여는 괄호 앞 (이름|(별명))
    - 한 글자를 길게 되풀이한 비명·웃음의 가운데 (cry_middles)
    한 음절에 줄어든 형태소 사이(했·립), 수·접두사·관형사 뒤, 이름·지명(name_spans) 안은 들지 않는다. 분석기를 쓸 수
    없으면 빈 튜플."""
    try:
        return _morph_seams(paragraph)
    except _AnalysisUnavailable:
        return ()


def clings(paragraph, at):
    """줄바꿈 없는 글의 at번째 글자에서 시작하는 형태소가 앞말에 붙는 조사·어미·접미사·'이다'인지."""
    return any(token.start == at and (token.tag[0] in "JE" or token.tag[:2] in ("XS", "VC"))
               for token in _morphs_or_empty(paragraph))


def particle_seams(paragraph):
    """줄바꿈 없는 글에서, 두 글자 이상 명사 뒤에 한 글자 조사가 둘 이상 이어 붙은 자리들 (우리나라|에는) — 오름차순 글자 번호.
    morph_seams는 조사 하나가 두 글자일 때만 든다. 이름·지명 안은 들지 않고, 분석기를 쓸 수 없으면 빈 튜플."""
    tokens, names = _morphs_or_empty(paragraph), name_spans(paragraph)
    return tuple(second.start for first, second, third in zip(tokens, tokens[1:], tokens[2:])
                 if first.tag.split("-")[0] in ("NNG", "NNP") and first.len >= 2 and second.tag.startswith("J")
                 and third.tag.startswith("J") and first.start + first.len == second.start
                 and second.start + second.len == third.start and third.len
                 and not any(start < second.start < end for start, end in names))


_CRY = re.compile(r"([가-힣])\1{4,}")  # 한 글자를 네 번 넘게 되풀이한 비명·웃음


def cry_middles(paragraph):
    """한 글자를 길게 되풀이한 비명·웃음의 가운데 자리들 (아아아|아아) — 어디를 갈라도 다른 낱말로 읽히지 않는다."""
    return [(cry.start() + cry.end() + 1) // 2 for cry in _CRY.finditer(paragraph)]


@lru_cache(maxsize=4096)
def _morph_seams(paragraph):
    tokens = _morphs(paragraph)
    names = _name_spans(paragraph)
    seams = []
    for left, right in zip(tokens, tokens[1:]):
        at = right.start
        if left.start == at or left.start + left.len != at:
            continue  # 한 음절에 줄어든 형태소들이거나, 사이에 띄어쓰기가 있다
        if at >= len(paragraph) or paragraph[at].isspace() or paragraph[at - 1].isspace():
            continue
        if any(token.start < at < token.start + token.len for token in tokens):
            continue  # 다른 형태소가 그 자리에 걸쳐 있다
        if any(start < at < end for start, end in names):
            continue
        if _opens_seam(paragraph, left, right):
            seams.append(at)
    return tuple(sorted({*seams, *cry_middles(paragraph)}))
