"""일본어 사전(형태소 분석기)으로 한자 말의 읽기를 본다.

- 글 속 한자 말을 사전이 읽는 소리 (dictionary_reading)
- 두 읽기가 같은 소리인지 볼 때 쓰는 느슨한 소리 (loose_sound)
- 후리가나가 사전과 다르게 읽는 이름·지어낸 말의 읽기인지 (is_own_reading)
- 글 속 명사와 이어진 명사 (noun_phrases)

사전을 못 쓰면 사전 읽기는 None이고, 이름·지어낸 말의 읽기는 없는 것으로 본다.
"""
import logging
import re
import threading
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# 호환 한자 범위는 번호로 만든다 — 글자로 적으면 정규화로 통합 한자가 되어 범위가 한글까지 넓어진다
KANJI = "㐀-䶿一-鿿" + chr(0xF900) + "-" + chr(0xFAFF) + "々〆ヶ"

_KANA_TAIL = re.compile("[ぁ-ゖァ-ヺー]+$")
_KANA_HEAD = re.compile("^[ぁ-ゖァ-ヺー]+")
_HAS_KANJI = re.compile(f"[{KANJI}]")
_KANJI_WORD = re.compile(f"^[{KANJI}]{{2,}}$")
_HIRAGANA_READING = re.compile("^[ぁ-ゖー]+$")
_TO_HIRAGANA = {code: code - 0x60 for code in range(0x30A1, 0x30F7)}
# 작은 조각에서 서로 헷갈리는 가나 — 탁점·반탁점과 작은 가나는 같은 소리로 보고, 긴소리 표는 뺀다
_TO_LOOSE = str.maketrans("ぁぃぅぇぉっゃゅょゎがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゔ",
                          "あいうえおつやゆよわかきくけこさしすせそたちつてとはひふへほはひふへほう")
_PROPER_NOUN = "固有名詞"
_NOUN_KINDS = ("普通名詞", _PROPER_NOUN)
_LOOSE_NOUNS = ("副詞可能", "サ変可能", "サ変形状詞可能", "助数詞可能")
_KANJI_OR_KATAKANA = re.compile(f"[{KANJI}ァ-ヺ]")
_HIRAGANA_RUN = re.compile("[ぁ-ゖー]+")
_MAX_PHRASE_WORDS = 6
_MAX_PHRASE_LETTERS = 10

_tagger_lock = threading.Lock()
_tagger_state = {"tagger": None, "failed": False}


def hiragana(text: str) -> str:
    return text.translate(_TO_HIRAGANA)


def loose_sound(reading: str) -> str:
    """탁점·작은 가나·긴소리 표 차이를 지운 소리 — 두 읽기가 '같은 소리'인지 볼 때 쓴다."""
    return hiragana(reading).translate(_TO_LOOSE).replace("ー", "")


def _tag(text: str, pick):
    """글을 사전 낱말로 나눠 낱말마다 pick(낱말)을 모은 목록 — 사전을 못 쓰면 None."""
    with _tagger_lock:
        if _tagger_state["tagger"] is None and not _tagger_state["failed"]:
            try:
                import fugashi
                _tagger_state["tagger"] = fugashi.Tagger()
            except Exception as exc:  # noqa: BLE001 — 사전이 없으면 두 판독이 같은지만으로 가린다
                logger.warning(f"일본어 사전을 불러오지 못해 후리가나를 사전 읽기와 맞춰 보지 않습니다: {exc}")
                _tagger_state["failed"] = True
        tagger = _tagger_state["tagger"]
        if tagger is None:
            return None
        return [pick(word) for word in tagger(text)]


def _words(text: str) -> Optional[List[Tuple[str, Optional[str], str]]]:
    """글을 사전 낱말로 나눈 (적힌 꼴, 읽기, 품사 둘째 갈래) 목록 — 사전을 못 쓰면 None."""
    return _tag(text, lambda word: (
        word.surface, getattr(word.feature, "kana", None) or getattr(word.feature, "pron", None),
        str(getattr(word.feature, "pos2", "") or "")))


def noun_phrases(text: str) -> Dict[str, int]:
    """글 속 명사와 이어진 명사(명사 の 명사도)마다 이어진 낱말 수 — 한자나 가타카나가 든 것만. 사전을 못 쓰면 빈 것.

    때·수를 나타내는 말과 '하다'를 붙이는 말은 홀로는 넣지 않는다 — 문장에 맞춰 달리 옮기는 말이다. 이름에 호칭이 붙은
    꼴은 이름만, 한자 한 글자는 앞뒤에 한자가 이어지지 않을 때만 넣는다.
    """
    words = _tag(text, lambda word: (word.surface, word.feature.pos1, str(word.feature.pos2 or ""),
                                     str(getattr(word.feature, "pos3", "") or ""))) or []
    noun = [kind == "名詞" and second in _NOUN_KINDS or kind in ("接尾辞", "接頭辞", "記号") for _, kind, second, _ in words]
    found = {}
    for start, (_, first_kind, _, _) in enumerate(words):
        if not noun[start] or first_kind == "接尾辞":
            continue
        phrase, count, joined = "", 0, False
        for at in range(start, min(len(words), start + _MAX_PHRASE_WORDS)):
            surface, kind, second, third = words[at]
            if surface == "の" and at > start and not joined and at + 1 < len(words) and noun[at + 1]:
                phrase, joined = phrase + surface, True
                continue
            if not noun[at]:
                break
            phrase, count = phrase + surface, count + (kind != "接頭辞")
            if kind == "接頭辞" or len(phrase) > _MAX_PHRASE_LETTERS or not _KANJI_OR_KATAKANA.search(phrase):
                continue
            if at == start and third in _LOOSE_NOUNS:
                continue
            if at > start and kind == "接尾辞" and words[at - 1][2] == _PROPER_NOUN and first_kind != "接頭辞":
                continue
            if len(phrase) == 1 and (kind != "名詞" or not _HAS_KANJI.match(phrase) or at and _HAS_KANJI.match(words[at - 1][0][-1])
                                     or at + 1 < len(words) and _HAS_KANJI.match(words[at + 1][0][0])):
                continue
            found[phrase] = count
    return found


def hiragana_runs(text: str) -> Set[str]:
    """글 속 히라가나 이름일 수 있는 조각 — 이어진 히라가나의 네 글자부터 여섯 글자까지 모든 조각."""
    return {run[start:start + size] for run in _HIRAGANA_RUN.findall(text) for size in range(4, 7)
            for start in range(len(run) - size + 1)}


def _word_readings(text: str) -> Optional[List[Tuple[int, int, str]]]:
    """글 속 한자 낱말마다 (시작, 끝, 사전 읽기) — 낱말에 붙은 가나(送り仮名)는 자리와 읽기에서 뗀다. 사전을 못 쓰면 None."""
    words = _words(text)
    if words is None:
        return None
    spans, cursor = [], 0
    for surface, kana, _ in words:
        start = text.find(surface, cursor)
        if start < 0:
            continue
        cursor = start + len(surface)
        if not kana or not _HAS_KANJI.search(surface):
            continue
        reading = hiragana(kana)
        core_start, core_end = start, cursor
        tail, head = _KANA_TAIL.search(surface), _KANA_HEAD.search(surface)
        if tail:
            if reading.endswith(hiragana(tail.group())):
                reading = reading[:len(reading) - len(tail.group())]
            core_end -= len(tail.group())
        if head:
            if reading.startswith(hiragana(head.group())):
                reading = reading[len(head.group()):]
            core_start += len(head.group())
        spans.append((core_start, core_end, reading))
    return spans


def dictionary_reading(text: str, base: str) -> Optional[str]:
    """글(text) 안의 한자 말(base)을 사전이 읽는 소리(히라가나) — 사전 낱말의 경계가 base와 딱 맞을 때만, 아니면 None."""
    at = text.find(base)
    if at < 0:
        text, at = base, 0
    end = at + len(base)
    spans = _word_readings(text)
    if spans is None:
        return None
    parts = [(start, stop, reading) for start, stop, reading in spans if start >= at and stop <= end]
    if not parts or parts[0][0] != at or parts[-1][1] != end:
        return None
    if any(before[1] != after[0] for before, after in zip(parts, parts[1:])):
        return None
    return "".join(reading for _, _, reading in parts)


def is_own_reading(text: str, base: str, reading: str) -> bool:
    """글(text) 안의 한자 말(base)에 붙은 후리가나(reading)가 사전과 다르게 읽는 이름·지어낸 말의 읽기인가.

    한자 두 자 이상의 말에 히라가나로 단 읽기가 사전 읽기와 다른 소리일 때다. 사전이 한 낱말로 아는 말은 고유 명사일 때만
    그렇게 본다 — 보통 낱말에 단 다른 읽기는 뜻을 풀어 읽힌 것이라 소리대로 옮길 말이 아니다. 가타카나로 단 읽기도
    뜻풀이로 본다.
    """
    if not _KANJI_WORD.match(base or "") or not _HIRAGANA_READING.match(reading or ""):
        return False
    words = _words(base)
    if words is None:
        return False
    known = dictionary_reading(text or base, base)
    if known and loose_sound(known) == loose_sound(reading):
        return False
    if len(words) == 1 and words[0][0] == base:
        return words[0][2] == _PROPER_NOUN
    return True
