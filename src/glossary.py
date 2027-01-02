"""사람이 넣은 사전과 번역문 속 표기 고치기.

- 사전은 프로그램 폴더의 사전 파일(config.DICTIONARY_PATH) 하나다 — 원문 → 표기. 번역 고치기에서 원문을 골라 넣거나
  설정에서 넣고 지우며, 모든 책에 쓴다
- 번역 요청에는 그 요청의 원문에 나오는 항목만 붙인다 (dictionary_lines)
- 사전에 넣을 때 지금 책이 그 원문을 어떻게 옮겼는지 짐작하고(guess_rendering), 그 표기를 새 표기로 바꾼다 (rename)
- 번역문 속 이름은 낱말로 쓰인 자리만 바꾸고 바로 뒤 조사를 새 표기의 받침에 맞춘다 (replace_rendering)
- 같은 인물의 ちゃん 호칭 꼴(이름만 / 이름 짱)은 책에서 더 많이 쓴 꼴로 맞춘다 (unify_honorifics)
- 번역문이 가나 읽기를 소리대로 적었는지 본다 (sounds_like) — 후리가나로 읽힌 이름을 다른 대사가 따랐는지 볼 때 쓴다
- 소리대로 옮긴 이름이나 외래어가 한 책에서 두 표기로 갈린 대사를 찾는다 (split_spellings) — 번역 묶음마다 새 대화라 갈릴 수 있다
"""
import difflib
import json
import logging
import re
import unicodedata
from collections import Counter
from os.path import commonprefix
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from src.data_models import LOOK_CHOICES, TranslationStatus
from src.kana_hangul import hangul_for_kana, is_hangul_syllable
from src.utils import read_json_patiently, replace_file, set_aside_broken

logger = logging.getLogger(__name__)

_MAX_PROMPT_TERMS = 60   # 한 요청에 붙이는 사전 항목 수 상한
_MAX_SOURCE_LEN = 40
_MAX_TARGET_LEN = 30
# 옛 표기로 짐작하려면 새 표기(가나 원문이면 그 소리)와 자모 단위로 이만큼은 닮아야 한다
_GUESS_MIN_SIMILARITY = 0.6

# 호환 한자 범위는 번호로 만든다 — 글자로 적으면 정규화로 통합 한자가 되어 범위가 한글까지 넓어진다
_KANJI = "㐀-䶿一-鿿" + chr(0xF900) + "-" + chr(0xFAFF) + "々〆"
_KATAKANA = "ァ-ヺーヽ-ヿㇰ-ㇿｦ-ﾝ"
_KANJI_CHAR = re.compile(f"[{_KANJI}]")
_KATAKANA_CHAR = re.compile(f"[{_KATAKANA}]")
_HIRAGANA = re.compile("[ぁ-ゖゝ-ゟ]")
_JAPANESE = re.compile(f"[ぁ-ゖ{_KANJI}{_KATAKANA}]")
_HANGUL_WORD = re.compile("[가-힣]+")
_HANGUL_COMPARE = re.compile(r"[\u1100-\u11ff\ua960-\ua97f가-힣\ud7b0-\ud7ff]+")

# 이름 뒤에 붙는 호칭 — 원문에서 이름 바로 뒤에 와도 이름이 끝난 것으로 본다
_JP_HONORIFICS = ("ちゃん", "くん", "さん", "さま", "先輩", "先生", "様", "君", "殿", "氏")
# 대명사를 소리대로 적은 표기 — 의심 대사 확인이 대명사를 이 소리로 바꾼 고침은 받지 않는다 (translator)
PRONOUN_TARGETS = {"와시", "오레", "보쿠", "와타시", "와타쿠시", "아타시", "아타이", "우치", "오이라", "오라", "와이",
                   "와가하이", "오누시", "오마에", "안타", "아나타", "키사마", "테메", "테메에", "소나타", "키미", "셋샤"}

# 받침 뒤와 받침 없는 말 뒤에서 꼴이 다른 조사와 '이다'의 활용 (받침 뒤, 받침 없는 말 뒤)
_FINAL_PAIRS = (("이에요", "예요"), ("이었", "였"), ("이어서", "여서"), ("이어도", "여도"), ("이어야", "여야"),
                ("은", "는"), ("을", "를"), ("과", "와"))
# 받침 뒤에서만 앞에 '이'가 붙는 조사와 '이다'의 활용
_BARE_ENDINGS = ("랑", "라", "란", "래", "다", "고", "지", "냐", "니", "면", "든", "죠", "잖", "거든", "구나", "며", "로군", "겠",
                 "야말로", "여")
_RO = re.compile("으?(?=로(?!군)|론)")


def normalize_source(text) -> str:
    """원문 비교용 — 반각 가나를 전각으로 맞추고 공백·줄바꿈을 뺀다."""
    return "".join(unicodedata.normalize("NFKC", str(text or "")).split())


_KANA_ONLY = re.compile("^[ぁ-ゖァ-ヺー・]+$")
_READING_MARKS = re.compile(r"[\s—·ー・]")  # 띄어쓰기·늘임표·가운뎃점은 소리 비교에서 뺀다 (띄어 쓴 이름과 붙여 쓴 이름을 같게 본다)


def _kana_reading(source: str) -> str:
    """가나로만 쓴 원문을 소리대로 옮긴 한글 (그 밖이면 빈 문자열)."""
    if not _KANA_ONLY.match(source or ""):
        return ""
    return _READING_MARKS.sub("", hangul_for_kana(source))


def _hangul_comparison(text: str) -> str:
    """비교용 — 자모로 풀어 적은 한글을 한 글자로 모은다."""
    return _HANGUL_COMPARE.sub(lambda m: unicodedata.normalize("NFC", m[0]), text)


def _is_hangul(ch: str) -> bool:
    return is_hangul_syllable(ch)


_RIEUL = 8  # 끝소리 번호 — '로'는 ㄹ 받침 뒤에서도 '으'가 붙지 않는다
# 끝소리를 볼 때 숫자와 받침으로 끝나는 로마자를 읽는 소리 — 0은 앞자리가 있어도(십·백·천) ㄹ이 아닌 받침이다
_ENDING_SOUNDS = str.maketrans("0123456789lmn", "영일이삼사오육칠팔구엘엠엔")


def _final_sound(text: str) -> Optional[int]:
    """표기를 소리 내어 읽을 때의 끝소리 번호 (0 = 받침 없음) — 끝의 괄호·부호는 건너뛴다. 읽을 글자가 없으면 None."""
    last = next((ch for ch in reversed(_hangul_comparison(text)) if ch.isalnum()), "")
    if not last:
        return None
    last = last.lower()[0].translate(_ENDING_SOUNDS)
    return (ord(last) - 0xAC00) % 28 if _is_hangul(last) else 0


def _jamo(text: str) -> List[int]:
    """한글을 첫소리·가운뎃소리·끝소리 번호로 푼 목록 (받침 없는 글자는 끝소리를 넣지 않는다, 한글이 아니면 글자 번호)."""
    out = []
    for ch in _hangul_comparison(text):
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out += [code // 588, 100 + (code % 588) // 28]
            if code % 28:
                out.append(200 + code % 28)
        else:
            out.append(1000 + ord(ch))
    return out


# 표기법에 따라 갈리는 첫소리 — 예사소리·거센소리·된소리는 같은 소리로 본다 (가토 / 카토)
_SAME_INITIAL = {15: 0, 1: 0, 16: 3, 4: 3, 17: 7, 8: 7, 14: 12, 13: 12, 10: 9}
# 긴소리를 적는 가나 — 한글로는 흔히 빼고 적는다 (こう → 코, ゆう → 유)
_LONG_VOWEL = re.compile("(?<=[おこそとのほもよろごぞどぼぽょうくすつぬふむゆるぐずづぶぷゅ])う|(?<=[おこそとのほもよろごぞどぼぽょ])お")
_SOUND_MIN_SIMILARITY = 0.8
_SPACED_NAME_MIN = 4


def _sound(text: str) -> List[int]:
    return [_SAME_INITIAL.get(part, part) for part in _jamo(text)]


def sounds_like(translation: str, reading: str) -> bool:
    """번역문에 가나 읽기(reading)를 소리대로 적은 한글 낱말이 있는가 — 긴소리를 빼고 적은 꼴과 표기법에 따라 갈리는
    첫소리(가토 / 카토)도 같은 소리로 본다. 긴 읽기(_SPACED_NAME_MIN자 이상)는 띄어 쓴 표기(성 이름)와도 맞춰 본다."""
    kana = "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in reading or "")
    targets = {_READING_MARKS.sub("", _hangul_comparison(hangul_for_kana(form)))
               for form in (kana, _LONG_VOWEL.sub("", kana))}
    targets = [target for target in targets if target and all(_is_hangul(ch) for ch in target)]
    compared = _hangul_comparison(translation or "")
    words = _HANGUL_WORD.findall(compared)
    joined = _HANGUL_WORD.findall(_READING_MARKS.sub("", compared))
    for target in targets:
        for word in (joined if len(target) >= _SPACED_NAME_MIN else words):
            wanted = _sound(target)
            for size in range(max(1, len(target) - 1), len(target) + 2):
                for start in range(0, len(word) - size + 1):
                    ratio = difflib.SequenceMatcher(None, _sound(word[start:start + size]), wanted).ratio()
                    if ratio >= _SOUND_MIN_SIMILARITY:
                        return True
    return False


def _script(ch: str) -> str:
    if _KANJI_CHAR.match(ch):
        return "kanji"
    if _KATAKANA_CHAR.match(ch):
        return "katakana"
    return ""


def _appears_as_word(original: str, term: str) -> bool:
    """원문에 term이 더 긴 한자어·가타카나어의 일부가 아니게 나오는지 (田中先輩의 田中는 이름으로 본다)."""
    start = original.find(term)
    while start >= 0:
        end = start + len(term)
        before = original[start - 1] if start else ""
        rest = original[end:]
        joined_before = bool(before) and _script(before) == _script(term[0]) != ""
        joined_after = (bool(rest) and _script(rest[0]) == _script(term[-1]) != ""
                        and not rest.startswith(_JP_HONORIFICS))
        if not joined_before and not joined_after:
            return True
        start = original.find(term, start + 1)
    return False


def term_appears(text, source: str) -> bool:
    """원문 text에 사전 원문 source가 더 긴 낱말의 일부가 아니게 나오는지."""
    text, source = normalize_source(text), normalize_source(source)
    return bool(source) and source in text and _appears_as_word(text, source)


def clean_entry(source, target) -> Optional[Tuple[str, str]]:
    """사전 항목 한 쌍을 저장할 모양으로 — 원문은 공백 없이(반각·전각 맞춤), 표기는 띄어쓰기 하나로. 원문이 비었거나
    _MAX_SOURCE_LEN자를 넘거나, 표기가 비었거나 _MAX_TARGET_LEN자를 넘거나 일본 글자가 섞였으면 None."""
    source = normalize_source(source)
    target = " ".join(str(target or "").split())
    if (not source or len(source) > _MAX_SOURCE_LEN or not target or len(target) > _MAX_TARGET_LEN
            or _JAPANESE.search(target)):
        return None
    return source, target


def read_dictionary(path: str) -> Dict[str, str]:
    """사전 (원문 → 표기). 없으면 빈 dict, 파일이 있는데 읽지 못하면 OSError, 내용이 깨졌으면 ValueError — 등록한
    항목이 없는 것처럼 보이지 않게."""
    data = read_json_patiently(path)
    if not data and (data is None or isinstance(data, dict)):
        return {}
    terms = data.get("terms") if isinstance(data, dict) else None
    if not isinstance(terms, dict):
        raise ValueError("사전 파일의 모양이 다릅니다")
    return {str(source): str(target) for source, target in terms.items()}


def dictionary_to_edit(path: str) -> Dict[str, str]:
    """고쳐서 다시 저장할 사전. 파일이 있는데 읽지 못하면 OSError — 빈 사전으로 여기고 덮어쓰지 않게. 깨진 파일은 옆에
    옮겨 두고 빈 사전."""
    try:
        return read_dictionary(path)
    except ValueError:
        set_aside_broken(path)
        return {}


def save_dictionary(path: str, terms: Dict[str, str]):
    """사전을 저장한다 (원문 순서로)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"terms": dict(sorted(terms.items()))}, f, ensure_ascii=False, indent=1)
    replace_file(tmp, path)


def dictionary_terms(dictionary: Optional[Dict[str, str]], texts: Iterable[str]) -> List[Tuple[str, str]]:
    """이 원문들에 나오는 사전 항목 (원문, 표기) — 긴 원문부터, 많아야 _MAX_PROMPT_TERMS개."""
    if not dictionary:
        return []
    haystack = "\n".join(normalize_source(text) for text in texts)
    found = [(source, target) for source, target in dictionary.items()
             if source in haystack and _appears_as_word(haystack, source)]
    return sorted(found, key=lambda item: -len(item[0]))[:_MAX_PROMPT_TERMS]


def dictionary_lines(dictionary: Optional[Dict[str, str]], texts: Iterable[str]) -> List[str]:
    """요청에 붙일 사전 줄 — 이 원문들에 나오는 항목만 '- 원문 → 표기'로."""
    return [f"- {source} → {target}" for source, target in dictionary_terms(dictionary, texts)]


def _fix_particle(rest: str, old: str, new: str) -> str:
    """표기를 바꾼 뒤 바로 뒤 조사를 새 표기의 받침에 맞춘다 (rest = 이름 뒤 글자들)."""
    old_final, new_final = _final_sound(old), _final_sound(new)
    if old_final is None or new_final is None:
        return rest
    ro = _RO.match(rest)
    if ro:
        return ("" if new_final in (0, _RIEUL) else "으") + rest[ro.end():]
    if bool(old_final) == bool(new_final):
        return rest
    if old_final:  # 받침 있음 → 없음
        for a, b in _FINAL_PAIRS:
            if rest.startswith(a):
                return b + rest[len(a):]
        if rest.startswith("이"):
            # 켄이야 → 하루토야 (이다의 '이'는 빠진다), 켄이 → 하루토가
            return rest[1:] if len(rest) > 1 and _is_hangul(rest[1]) else "가" + rest[1:]
        if rest.startswith("아") and not (len(rest) > 1 and _is_hangul(rest[1])):
            return "야" + rest[1:]
        return rest
    # 받침 없음 → 있음 (뜻이 둘로 갈리는 야·나·네는 그대로 둔다)
    for b, a in _FINAL_PAIRS + (("이", "가"),):
        if rest.startswith(a):
            return b + rest[len(a):]
    return "이" + rest if rest.startswith(_BARE_ENDINGS) else rest


def _inside(text: str, at: int, part: str, whole: str) -> bool:
    """text[at:]의 part가 whole 표기의 일부로 쓰인 것인지 (하루 → 하루토에서 '하루토'는 건드리지 않는다)."""
    offset = whole.find(part)
    while offset >= 0:
        if at - offset >= 0 and text[at - offset:at - offset + len(whole)] == whole:
            return True
        offset = whole.find(part, offset + 1)
    return False


# 이름 바로 뒤에 이어질 수 있는 말 — [호칭][들][격 조사][보조사…][이다·인용의 활용]. 이 꼴로 끝까지 풀리지 않으면 더 긴 낱말로 본다
_NAME_TITLE = "(?:선배님|선생님|선배|선생|씨|군|짱|쨩|님)"
_NAME_CASE = ("(?:이랑|랑|이|가|을|를|의|과|와|하고|에게서|에게|에겐|에서|에선|에|엔|한테서|한테|한텐|께서|께선|께|"
              "으로서|로서|으로써|로써|으로|로|으론|론|처럼|보다|같이|끼리|네)")
_NAME_AUX = ("(?:까지|까진|부터|조차|마저|밖에|뿐|만큼|대로|마다|쯤|커녕|이라도|라도|이나|나|이든지|든지|은|는|도|만|의|이|가|을|를|과|와|"
             "로|에게|에|요)")
# 뒤에 다른 어미가 더 이어져도 되는 활용 줄기 ('이야기'는 새 낱말이다)
_NAME_COPULA_STEM = ("(?:이라|라고|라는|라니|라며|라던|라든|라서|라면|라도|이란|이랄|이래|이었|였|이에요|예요|이다|이고|이지|이네|이냐|이니|"
                     "이군|이구나|이며|이면|이든|이자|이죠|이거든|이잖|이겠|이긴|이기도|이시|이셨|이요|인가|인데|인지|인걸|입니|일까|일수록|이던|이더|이세|이려|이므|이어|여서|여도|여야|라곤|로군|"
                     "잖아|니까|지만|거든|구나|겠지|이야말로|야말로|이야(?!기))[가-힣]*")
_NAME_COPULA_END = "(?:아|야|여|이여|일지도?|다|라|(?<!군)인|냐|지|란|고|든|면|서|니|죠|래|며)"
_NAME_TAIL = re.compile(f"{_NAME_TITLE}?들?{_NAME_CASE}?{_NAME_AUX}{{0,2}}(?:{_NAME_COPULA_STEM}|{_NAME_COPULA_END})?")
# 한 글자 표기는 흔한 낱말과 겹치기 쉬워 호칭·조사가 분명할 때만 바꾼다. '으로'와 '이야'는 받침 뒤에서만 조사로 본다. '로'는 '서로'나
# '바로'처럼 다른 낱말의 끝일 때가 대부분이라 조사로 보지 않는다
_SHORT_NAME_CASE = "이랑|랑|이|가|은|는|을|를|의|도|만|와|과|에게|한테|아|야|(?:이?라)(?:고|는)"
_SHORT_NAME_AUX = "(?:은|는|도|만|까지|부터)?"
_SHORT_NAME_TAIL = re.compile(f"(?:씨|군|짱|쨩|님)?(?:{_SHORT_NAME_CASE})?{_SHORT_NAME_AUX}|(?:군|짱|쨩|님)(?:으로|이야){_SHORT_NAME_AUX}")
_SHORT_CLOSED_NAME_TAIL = re.compile(f"(?:씨|군|짱|쨩|님)?(?:{_SHORT_NAME_CASE}|으로|이야)?{_SHORT_NAME_AUX}")


def _joined_identifier(text: str, at: int, step: int) -> bool:
    """at 자리의 글자가 이름에 이어 붙은 글자·숫자·기호(코드 이름의 -·./)인지 — step은 이름에서 멀어지는 쪽."""
    if not 0 <= at < len(text):
        return False
    ch = text[at]
    if ch in "_\u200c\u200d" or unicodedata.category(ch)[0] in "LMN":
        return True
    other = at + step
    return (ch in "-./" and 0 <= other < len(text) and text[other].isascii()
            and (text[other].isalnum() or text[other] == "_"))


def _complete_name_ending(rest: str, tail: re.Pattern) -> bool:
    """이름 뒤에 붙은 한글(rest의 앞부분)이 끝까지 호칭·조사·어미(tail)로 풀리는지."""
    match = _HANGUL_WORD.match(rest)
    return (match is not None and not _joined_identifier(rest, match.end(), 1)
            and tail.fullmatch(match[0]) is not None)


def is_name_ending(rest: str) -> bool:
    """이름이나 용어 뒤에 붙은 한글이 끝까지 호칭·조사·어미로 풀리는지."""
    return _NAME_TAIL.fullmatch(rest) is not None


def _rendering_spots(text: str, old: str, new: str) -> List[int]:
    """번역문에서 old 표기가 낱말(이름)로 쓰인 자리들."""
    spots = []
    short = len(_hangul_comparison(old)) == 1
    tail = _NAME_TAIL if not short else _SHORT_CLOSED_NAME_TAIL if _final_sound(old) else _SHORT_NAME_TAIL
    at = text.find(old)
    while at >= 0:
        end = at + len(old)
        rest = text[end:]
        ends = (not rest or (_complete_name_ending(rest, tail) if _is_hangul(rest[0])
                             else not _joined_identifier(text, end, 1) and (not short or not rest[0].isspace())))
        if ends and not _joined_identifier(text, at - 1, -1) and not _inside(text, at, old, new):
            spots.append(at)
        at = text.find(old, at + 1)
    return spots


def replace_rendering(text: str, old: str, new: str, most: Optional[int] = None) -> str:
    """번역문에서 낱말로 쓰인 old 표기를 new로 바꾸고 조사를 받침에 맞춘다.

    most를 주면 바꿀 자리가 그보다 많을 때 손대지 않는다 (원문의 이름 수보다 많으면 흔한 낱말이 섞였다).
    """
    if not old or old == new:
        return text
    spots = _rendering_spots(text, old, new)
    if most is not None and len(spots) > most:
        return text
    for at in reversed(spots):  # 뒤에서부터 바꿔야 앞 자리가 밀리지 않는다
        text = text[:at] + new + _fix_particle(text[at + len(old):], old, new)
    return text


def guess_rendering(pairs: Iterable[Tuple[str, str]], source: str, target: str) -> Optional[str]:
    """(원문, 번역문) 짝들에서 source를 어떻게 옮겼는지 짐작한 표기 — source가 나오는 번역문에서 낱말로 쓰인 한글 조각
    가운데 target(가나 원문이면 그 소리도)과 자모 단위로 가장 닮은 것. 그런 번역문의 절반 이상에 나오고 닮음이
    _GUESS_MIN_SIMILARITY 이상이어야 한다 — 없으면 None."""
    source = normalize_source(source)
    lines = [translation for original, translation in pairs if translation and term_appears(original, source)]
    if not lines:
        return None
    references = [_jamo(target)] + ([_jamo(_kana_reading(source))] if _kana_reading(source) else [])
    counts = Counter()
    for text in lines:
        stems = set()
        for word in _HANGUL_WORD.finditer(text):
            for end in range(word.start() + 1, word.end() + 1):
                stem = text[word.start():end]
                if (len(stem) > 1 or len(target) == 1) and _rendering_spots(text, stem, ""):
                    stems.add(stem)
        counts.update(stems)
    need = (len(lines) + 1) // 2

    def similarity(stem):
        parts = _jamo(stem)
        return max(difflib.SequenceMatcher(None, parts, ref).ratio() for ref in references)

    candidates = [(similarity(stem), count, len(stem), stem) for stem, count in counts.items() if count >= need]
    candidates = [c for c in candidates if c[0] >= _GUESS_MIN_SIMILARITY]
    return max(candidates)[3] if candidates else None


def rename(pages, source: str, old: str, new: str) -> Tuple[list, bool]:
    """source가 나오는 글의 번역문과, 되돌릴 때 쓰는 자동 번역문에서 낱말로 쓰인 old 표기를 new로 바꾼다 — 원문에 source가 나온
    수보다 old가 많으면 그 글은 그대로 둔다. 글자만 지우기로 숨겨 둔 번역문은 자동 번역문 그대로일 때만 함께 바꾸고, 사람이 고친
    것은 둔다. (보이는 번역문이 바뀐 대사들, 자동 번역문까지 쳐서 저장할 것이 있는지)를 돌려준다."""
    source = normalize_source(source)
    shown, changed = [], False
    if not source or not old or old == new:
        return shown, changed
    for page in pages:
        for element in page.text_elements():
            original = normalize_source(element.original_text)
            if source not in original or not _appears_as_word(original, source):
                continue
            most = original.count(source)
            if element.auto_text:
                fixed = replace_rendering(element.auto_text, old, new, most)
                changed |= fixed != element.auto_text
                if element.erased_text and element.erased_text.strip() == element.auto_text.strip():
                    element.erased_text = fixed
                element.auto_text = fixed
            if element.translation_status == TranslationStatus.TRANSLATED and element.translated_text:
                fixed = replace_rendering(element.translated_text, old, new, most)
                if fixed != element.translated_text:
                    element.translated_text = fixed
                    shown.append(element)
    return shown, changed or bool(shown)


# 소리대로 옮겼을 수 있는 원문의 말 — 가타카나 세 글자 이상(두 글자는 감탄사·흔한 말이 많다), 이어진 한자 두 글자 이상.
# 바로 뒤에 애칭 꼴(っち)이 이어진 것은 이름과 다른 부름말이라 견주지 않는다
_SOUND_WORD = re.compile(f"(?:[ァ-ヺー]{{3,}}(?![ァ-ヺー])|[{_KANJI}]{{2,}}(?![{_KANJI}]))(?!っち)")
_KANJI_HONORIFICS = tuple(h for h in _JP_HONORIFICS if _KANJI_CHAR.match(h))
_SPLIT_MIN_SHARE = 0.6  # 소리로 옮기지 않은 대사들이 이 비율 이상 같은 딴 말을 쓰면 그 말로 갈린 것으로 본다
# 굳은 외래어는 원문 소리와 꽤 다르게 적는다(인터넷·슬로). 원문 소리는 이만큼만 닮으면 되는 대신, 번역된 표기끼리 이만큼 닮고
# 저마다 이 번 이상 나와야 갈린 것으로 본다
_LOOSE_SOUND = 0.6
_LIKE_SPELLING = 0.8
_LIKE_MIN_COUNT = 2
_SPELLING_SPAN = re.compile("[가-힣0-9]+(?: [가-힣0-9]+)*")
_SPELLING_MAX_WORDS = 3  # 띄어 쓴 표기(슬로 모션)로 이어 볼 어절 수
_DIGIT_READINGS = str.maketrans("0123456789", "영일이삼사오육칠팔구")


class SplitSpelling(NamedTuple):
    """한 책에서 갈린 이름 표기 — 원문의 말, 책의 표기와 그 수, {대사 열쇠: 다르게 적은 표기}."""
    source: str
    spelling: str
    count: int
    others: Dict[str, str]


def sound_words(original: str) -> List[str]:
    """원문에서 소리대로 옮겼을 수 있는 말들 — 한자 이름 뒤에 붙은 호칭은 뗀다."""
    words = []
    for word in _SOUND_WORD.findall(normalize_source(original)):
        for honorific in _KANJI_HONORIFICS:
            if word.endswith(honorific) and len(word) > len(honorific) + 1:
                word = word[:-len(honorific)]
                break
        if word not in words:
            words.append(word)
    return words


def _hangul_targets(readings: Sequence[str]) -> List[str]:
    """읽기(가나)를 소리대로 적은 한글들 — 긴소리를 살린 꼴과 뺀 꼴."""
    targets = []
    for reading in readings:
        kana = "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in reading)
        for form in (kana, _LONG_VOWEL.sub("", kana)):
            target = _READING_MARKS.sub("", _hangul_comparison(hangul_for_kana(form)))
            if len(target) > 1 and all(_is_hangul(ch) for ch in target) and target not in targets:
                targets.append(target)
    return targets


def _voiced_readings(reading: str) -> List[str]:
    """읽기와, 그 가나 하나에 탁점을 붙인 읽기들 — 작은 후리가나는 탁점이 떨어져 읽히기 쉬워, 탁점만 다른 표기는 똑같이 맞는 것으로 본다."""
    voiced = (unicodedata.normalize("NFC", ch + chr(0x3099)) for ch in reading)
    return [reading] + [reading[:at] + ch + reading[at + 1:] for at, ch in enumerate(voiced) if len(ch) == 1]


def _spelled_as(translation: str, targets: Sequence[str]) -> Optional[str]:
    """번역문의 어절 앞부분 가운데 targets와 소리가 가장 닮은 표기 — 뒤가 조사·호칭·어미로 풀릴 때만, 없으면 None."""
    best = (0.0, 0, None)
    for word in _HANGUL_WORD.findall(_hangul_comparison(translation)):
        for target in targets:
            slack = 0 if len(target) < _SPACED_NAME_MIN else 1
            wanted = _sound(target)
            for size in range(max(2, len(target) - slack), min(len(word), len(target) + 1) + 1):
                if size < len(word) and not _NAME_TAIL.fullmatch(word[size:]):
                    continue
                ratio = difflib.SequenceMatcher(None, _sound(word[:size]), wanted).ratio()
                if ratio >= _SOUND_MIN_SIMILARITY:
                    best = max(best, (ratio, size, word[:size]), key=lambda item: item[:2])
    return best[2]


def _stretched(a: str, b: str) -> bool:
    """한 표기가 다른 표기의 끝소리를 늘인 것인지 (하루 / 하루우)."""
    short, long = sorted((a, b), key=len)
    return long.startswith(short) and all((ord(ch) - 0xAC00) // 588 == 11 for ch in long[len(short):])


def _read_aloud(form: str) -> str:
    """표기를 소리로 견줄 꼴 — 띄어쓰기를 없애고 숫자는 한글로 읽는다 (제1 / 제일)."""
    return form.replace(" ", "").translate(_DIGIT_READINGS)


def _likeness(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _sound(a), _sound(b)).ratio()


def _nearest_sound(form: str, targets: Sequence[str]) -> float:
    return max((_likeness(form, target) for target in targets), default=0.0)


def sound_likeness(form: str, kana: str) -> float:
    """번역 표기가 가나 말을 소리대로 적은 한글과 닮은 정도 (0~1)."""
    return _nearest_sound(form, _hangul_targets([kana]))


def reads_as(form: str, reading: str) -> bool:
    """번역 표기가 히라가나 읽기의 첫머리를 소리 그대로 적은 것인지."""
    return bool(_HIRAGANA.search(reading)) and any(target.startswith(_READING_MARKS.sub("", form))
                                                   for target in _hangul_targets([reading]))


def _same_but_ending(a: str, b: str, targets: Sequence[str]) -> bool:
    """같은 표기에 앞뒤 말만 다르게 붙은 꼴인지 — 한쪽이 다른 쪽을 그대로 품거나(로봇 / 로봇팔), 함께 쓴 앞부분이 이미
    원문 소리(targets)에 더 가깝다(안심해 / 안심한, 테니스부 / 테니스장)."""
    if a in b or b in a:
        return True
    shared = commonprefix([a, b])
    return len(shared) > 0 and _nearest_sound(shared, targets) >= min(_nearest_sound(a, targets), _nearest_sound(b, targets))


def _nearest_spelling(translation: str, targets: Sequence[str], minimum: float) -> Optional[str]:
    """번역문에서 targets와 가장 닮은 표기 — 띄어 쓴 어절도 이어 보고, 조사·호칭·어미는 뗀다. minimum보다 멀면 None."""
    best = (0.0, 0, None)
    for span in _SPELLING_SPAN.findall(_hangul_comparison(translation)):
        words = span.split(" ")
        for start in range(len(words)):
            for stop in range(start + 1, min(len(words), start + _SPELLING_MAX_WORDS) + 1):
                word = words[stop - 1]
                for size in range(1, len(word) + 1):
                    if size < len(word) and not _NAME_TAIL.fullmatch(word[size:]):
                        continue
                    form = " ".join(words[start:stop - 1] + [word[:size]])
                    sound = _read_aloud(form)
                    if len(sound) < 2:
                        continue
                    ratio = _nearest_sound(sound, [target for target in targets if abs(len(sound) - len(target)) <= 2])
                    if ratio >= minimum:  # 짧은 것부터 보므로 처음 닮은 것이 조사를 뗀 꼴이다
                        best = max(best, (ratio, -len(sound), form), key=lambda item: item[:2])
                        break
    return best[2]


def _split_by_likeness(source: str, lines: Sequence[Tuple[str, str, str]], targets: Sequence[str]) -> Optional[SplitSpelling]:
    """번역된 표기끼리 견줘 갈린 것을 찾는다 (슬로 모션 / 슬로우 모션, 인터넷 / 인터네트).

    원문 소리와 느슨하게 닮은 표기 가운데 가장 많은 것을 잡고, 같은 말이 든 다른 대사에서 그 표기와 닮은 것을 모은다.
    앞뒤에 붙은 말만 다른 것은 뺀다 (_same_but_ending). 한자 말은 뜻으로 옮긴 말의 활용이 섞이므로 읽는 소리가 같은 표기만
    본다 (제1 / 제일).
    """
    known = Counter(form for form in (_nearest_spelling(text, targets, _LOOSE_SOUND) for _, _, text in lines) if form)
    if not known:
        return None
    seed = _read_aloud(known.most_common(1)[0][0])
    minimum = _LIKE_SPELLING if _KATAKANA_CHAR.match(source[0]) else 1.0
    spelled = {key: _nearest_spelling(text, [seed], minimum) for key, _, text in lines}
    counts = Counter(form for form in spelled.values() if form)
    if not counts:
        return None
    spelling, count = counts.most_common(1)[0]
    sound = _read_aloud(spelling)

    def differs(form):
        other = _read_aloud(form)
        if counts[form] < _LIKE_MIN_COUNT or form.replace(" ", "") == spelling.replace(" ", ""):
            return False
        return other == sound or not _same_but_ending(other, sound, targets)

    others = {key: form for key, form in spelled.items() if form and differs(form)}
    return SplitSpelling(source, spelling, count, others) if others and count >= _LIKE_MIN_COUNT else None


def _wrong_inside(inside: Dict[str, str], spelling: str, others: Dict[str, str]) -> Dict[str, str]:
    """이름이 더 긴 낱말에 든 대사들(inside) 가운데 책의 표기 대신 다른 표기로 적은 것 — {대사 열쇠: 표기}."""
    found = {}
    for key, text in inside.items():
        wrong = [form for form in others.values() if form in text]
        if wrong and spelling not in text:
            found[key] = max(wrong, key=len)
    return found


def split_spellings(lines: Sequence[Tuple[str, str, str]], readings: Dict[str, str], trusted: Dict[str, str],
                    reading_of) -> List[SplitSpelling]:
    """소리대로 옮긴 이름이 한 책에서 두 표기로 갈린 것 (요시다 / 요시타, 소리 / 한자음).

    lines는 (대사 열쇠, 원문, 번역문)을 읽는 순서로. 읽기는 가타카나면 그대로, 한자면 책의 후리가나(readings)와
    사전(reading_of)에서 얻는다. 책의 표기는 많이 쓴 것(같으면 먼저 쓴 것)이되, 책의 읽기가 확실한 말(trusted)은 그 소리와
    가장 닮은 것이고(탁점만 다른 표기끼리는 많이 쓴 것), 두 번 이상 나와야 한다. 소리로 옮기지 않은 대사는 둘 이상이 같은 딴 말을
    쓸 때만 넣는다 — 이름을 뺀 번역은 흠이 아니고, 딴 말이 더 많으면 뜻으로 옮기는 말이다. 여기서 못 찾은 말은 번역된 표기끼리
    견준다(_split_by_likeness). 성에 이름까지 이어진 말(요시다 → 吉田一郎)처럼 한자 이름이 더 긴 낱말에 든 대사도 본다 — 가타카나는
    더 길면 다른 말이다.
    """
    where: Dict[str, List[int]] = {}
    for at, (_, original, _) in enumerate(lines):
        for word in sound_words(original):
            where.setdefault(word, []).append(at)

    def targets_of(source):
        katakana = bool(_KATAKANA_CHAR.match(source[0]))
        return _hangul_targets([source] if katakana else [r for r in (readings.get(source), reading_of(source)) if r])

    def inside_of(source, places):
        if _KATAKANA_CHAR.match(source[0]):
            return {}
        own = set(places)
        return {key: _hangul_comparison(text) for at, (key, original, text) in enumerate(lines)
                if at not in own and source in original}

    found = []
    stems = [{word[:size] for word in _HANGUL_WORD.findall(text) for size in range(2, len(word) + 1)}
             for _, _, text in lines]
    usage = Counter(stem for line in stems for stem in line)
    for source, places in where.items():
        if len(places) < 2:
            continue
        targets = targets_of(source)
        spelled = {at: _spelled_as(lines[at][2], targets) for at in places} if targets else {}
        forms = {form for form in spelled.values() if form}
        for at, form in spelled.items():  # 조사까지 표기로 뽑힌 것은 책에 있는 짧은 표기로
            shorter = [f for f in forms if form and f != form and form.startswith(f) and _NAME_TAIL.fullmatch(form[len(f):])]
            spelled[at] = min(shorter, key=len) if shorter else form
        counts = Counter(form for form in spelled.values() if form)
        if not counts:
            continue
        own_sounds = [_sound(target) for target in _hangul_targets(_voiced_readings(trusted[source]))] if source in trusted else []

        inside = inside_of(source, places)
        uses = {form: count + sum(form in text for text in inside.values()) for form, count in counts.items()}

        def rank(form):
            near = max((difflib.SequenceMatcher(None, _sound(form), sound).ratio() for sound in own_sounds), default=0.0)
            return round(near, 2), uses[form]  # 같으면 먼저 쓴 표기 (Counter는 넣은 순서를 지킨다)

        spelling = max(counts, key=rank)
        if uses[spelling] < 2:
            continue
        others = {lines[at][0]: form for at, form in spelled.items()
                  if form and form != spelling and not _stretched(form, spelling)}
        others.update(_wrong_inside(inside, spelling, others))
        plain = [at for at, form in spelled.items() if not form]
        shared = Counter(stem for at in plain for stem in stems[at])
        shared = {stem: n for stem, n in shared.items()
                  if 2 <= n <= counts[spelling] and n >= _SPLIT_MIN_SHARE * max(len(plain), usage[stem])}
        if shared:
            stem = max(shared, key=lambda item: (shared[item], len(item)))
            others.update({lines[at][0]: stem for at in plain if stem in stems[at]})
        if others:
            found.append(SplitSpelling(source, spelling, uses[spelling], others))
    known = {split.source for split in found}
    for source, places in where.items():
        if source not in known and len(places) >= _LIKE_MIN_COUNT * 2:
            split = _split_by_likeness(source, [lines[at] for at in places], targets_of(source))
            if split:
                inside = _wrong_inside(inside_of(source, places), split.spelling, split.others)
                found.append(split._replace(others={**split.others, **inside}))
    return found


_CHAN = "ちゃん"
_KO_CHAN = re.compile(r"([가-힣]{1,6})( ?)([짱쨩])")


def _chan_name_run(original: str, at: int) -> str:
    """원문 at 자리(ちゃん) 바로 앞 이름 — 바로 앞 글자와 같은 문자 종류(한자·가타카나·히라가나)가 이어진 만큼. 긴소리표는
    앞 글자를 따르고, 이름과 ちゃん 사이의 띄어쓰기는 건너뛴다."""
    end = len(original[:at].rstrip())
    last = len(original[:end].rstrip("ー"))
    kind = next((k for k in (_KANJI_CHAR, _KATAKANA_CHAR, _HIRAGANA) if last and k.match(original[last - 1])), None)
    if kind is None:
        return ""
    start = end
    while start > 0 and (original[start - 1] == "ー" or kind.match(original[start - 1])):
        start -= 1
    return original[start:end]


def _same_name(run: str, source: str) -> bool:
    """원문에서 읽은 이름 run이 source인가 — 히라가나·한자 이름은 앞말이 붙어 읽히므로 끝이 같으면 같은 이름, 가타카나는
    말 전체가 이름이라 똑같아야 한다."""
    return run == source or (run.endswith(source) and not _KATAKANA_CHAR.match(source[0]))


def _drops_term(dictionary: Optional[Dict[str, str]], original: str, before: str, after: str) -> bool:
    """번역문을 before에서 after로 바꾸면 원문에 나오는 사전 항목의 표기가 줄어드는가 — ちゃん까지 적은 항목은 짱을 붙였는지도 표기다."""
    for source, target in dictionary_terms(dictionary, [original]):
        written = re.compile(re.escape(target) + ("(?! ?[짱쨩])" if _CHAN in source else ""))
        if len(written.findall(after)) < len(written.findall(before)):
            return True
    return False


def unify_honorifics(pages, *, manual_evidence=None, dictionary=None) -> List[Tuple[str, str, str]]:
    """같은 인물의 ちゃん 호칭을 책 전체에서 한 꼴로 맞춘다 — 쪽마다 '이름'과 '이름 짱'이 섞이지 않게.

    ちゃん 하나에 '이름 짱' 하나로 옮긴 대사에서 원문 이름과 한국어 이름을 짝짓고, 그 이름이 나오는
    대사들 가운데 더 많이 쓴 꼴(같으면 앞 쪽에서 쓴 꼴)로 나머지를 고친다. 한 대사에 아는 이름이 둘 이상이면 건드리지 않는다.
    원문에 나오는 사전(dictionary) 표기를 깨는 고침은 하지 않는다 — 사람이 정한 표기가 많이 쓴 꼴보다 앞선다.
    고친 대사마다 (원문 이름+ちゃん, 옛 표기, 새 표기)를 돌려준다.
    """
    # 사람이 고친 대사는 쓰지 않는다. 현재 수동 편집과 일치할 때만 가상으로 맞춘 글을 판정 근거로 쓴다.
    projected = {} if manual_evidence is None else manual_evidence
    live = set()

    def text_for(element):
        evidence = projected.get(id(element))
        return element.translated_text if evidence is None else evidence[2]

    def project(element, text):
        key = id(element)
        owner, fingerprint, _ = projected[key]
        projected[key] = (owner, fingerprint, text)

    rows = []
    for page in pages:
        for element in page.text_elements():
            if element.translation_status != TranslationStatus.TRANSLATED or not element.translated_text:
                continue
            original = unicodedata.normalize("NFKC", str(element.original_text or ""))
            source_runs = tuple(_chan_name_run(original, m.start()) for m in re.finditer(_CHAN, original))
            if source_runs:
                rows.append((element, source_runs))
                if element.user_edited:
                    key = id(element)
                    live.add(key)
                    choices = (getattr(element, name) for name in LOOK_CHOICES)
                    fingerprint = (element.original_text, element.translated_text,
                                   element.translation_status, element.auto_text, element.breaks_choice,
                                   tuple(tuple(v) if isinstance(v, list) else v for v in choices))
                    previous = projected.get(key)
                    if previous is None or previous[0] is not element or previous[1] != fingerprint:
                        projected[key] = (element, fingerprint, element.translated_text)
    for key in projected.keys() - live:
        del projected[key]
    # 한국어 이름 → 원문 이름 후보 (ちゃん 하나·짱 하나인 대사에서)
    runs: Dict[str, List[str]] = {}
    spelling: Dict[str, Counter] = {}
    for element, source_runs in rows:
        matches = list(_KO_CHAN.finditer(text_for(element)))
        if len(source_runs) != 1 or len(matches) != 1:
            continue
        run = source_runs[0]
        if run:
            name = matches[0].group(1)
            runs.setdefault(name, []).append(run)
            spelling.setdefault(name, Counter())[matches[0].group(2) + matches[0].group(3)] += 1
    sources = {}
    for name, found in runs.items():
        shortest = min(found, key=len)
        if all(_same_name(run, shortest) for run in found):  # 앞말이 붙어 읽힌 이름은 가장 짧은 꼴로
            sources[name] = shortest
    changes = []
    for name, source in sources.items():
        # 짱은 이름에 붙여 쓴다 (한국어판 표기) — 띄어 쓰면 식자가 이름과 짱 사이에서 줄을 바꿀 수 있다
        chan = spelling[name].most_common(1)[0][0].strip()
        forms = []  # (대사, 원문과 정확히 일치한 횟수, 짱을 붙였는지) — 읽는 순서
        for element, source_runs in rows:
            text = text_for(element)
            exact_count = sum(_same_name(run, source) for run in source_runs)
            if (not exact_count or exact_count != len(source_runs)
                    or sum(1 for other in sources if _rendering_spots(text, other, "")) > 1):
                continue
            if any(name + suffix in text for suffix in (" 짱", "짱", " 쨩", "쨩")):
                spaced = text
                for suffix in (" 짱", " 쨩"):
                    spaced = replace_rendering(spaced, name + suffix, name + suffix.strip())
                if _drops_term(dictionary, element.original_text, text, spaced):
                    spaced = text
                if spaced != text and element.user_edited:
                    project(element, spaced)
                elif spaced != text:
                    logger.info("호칭을 붙여 쓰기로 맞췄습니다")
                    changes.append((source + _CHAN, text, spaced))
                    element.translated_text = spaced
                forms.append((element, exact_count, True))
            elif _rendering_spots(text, name, name + chan):
                forms.append((element, exact_count, False))
        with_chan = sum(1 for form in forms if form[2])
        if not with_chan or with_chan == len(forms):
            continue
        keep = with_chan > len(forms) - with_chan or (with_chan * 2 == len(forms) and forms[0][2])
        for element, exact_count, has_chan in forms:
            if has_chan == keep:
                continue
            text = text_for(element)
            if keep:
                fixed = replace_rendering(text, name, name + chan, most=exact_count)
            else:
                fixed = text
                for suffix in (" 짱", "짱", " 쨩", "쨩"):
                    fixed = replace_rendering(fixed, name + suffix, name)
            if _drops_term(dictionary, element.original_text, text, fixed):
                continue
            if fixed != text and element.user_edited:
                project(element, fixed)
            elif fixed != text:
                logger.info("호칭 표기를 통일했습니다")
                changes.append((source + _CHAN, name if keep else name + chan, name + chan if keep else name))
                element.translated_text = fixed
    return changes
