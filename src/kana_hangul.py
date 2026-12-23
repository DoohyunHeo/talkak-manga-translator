"""번역문에 남은 일본 가나를 소리대로 한글로 옮긴다 — 번역 마무리와 사전의 가나 읽기 비교가 함께 쓴다."""
import re
import unicodedata

# 번역문에 남은 일본 글자 — 가나, 장음 부호 ー, 가운뎃점 ・, 반각 가타카나
KANA = re.compile("[ぁ-ゖァ-ーｦ-ﾟ]")
_KANA_SOUNDS = {}  # 가타카나 → (첫소리, 가운뎃소리)의 한글 자모 번호
for _row, _initial in (("アイウエオ", 11), ("カキクケコ", 15), ("ガギグゲゴ", 0), ("サシスセソ", 9), ("ザジズゼゾ", 12),
                       ("タチツテト", 16), ("ダヂヅデド", 3), ("ナニヌネノ", 2), ("ハヒフヘホ", 18), ("バビブベボ", 7),
                       ("パピプペポ", 17), ("マミムメモ", 6), ("ラリルレロ", 5)):
    for _kana, _medial in zip(_row, (0, 20, 13, 5, 8)):
        _KANA_SOUNDS[_kana] = (_initial, _medial)
_KANA_SOUNDS.update({"ス": (9, 18), "ズ": (12, 18), "チ": (14, 20), "ツ": (14, 18), "ヂ": (12, 20), "ヅ": (12, 18),
                     "ヤ": (11, 2), "ユ": (11, 17), "ヨ": (11, 12), "ワ": (11, 9), "ヰ": (11, 20), "ヱ": (11, 5),
                     "ヲ": (11, 8), "ヴ": (7, 13)})
# 작은 글자는 앞 글자의 가운뎃소리를 바꾼다 (キャ→캬, ファ→파, ウィ→위, シェ→셰) — 홀로 있으면 제 소리
_SMALL_KANA = {"ァ": 0, "ィ": 20, "ゥ": 13, "ェ": 5, "ォ": 8, "ャ": 2, "ュ": 17, "ョ": 12, "ヮ": 9}
_W_GLIDES = {20: 16, 5: 15, 8: 14, 0: 9}  # ウ + 작은 모음 → ㅟ·ㅞ·ㅝ·ㅘ


def _syllable(initial: int, medial: int, final: int = 0) -> str:
    return chr(0xAC00 + (initial * 21 + medial) * 28 + final)


def hangul_for_kana(text: str) -> str:
    """번역문에 남은 일본 글자를 소리대로 한글로 — ン은 앞 글자의 받침 ㄴ, ッ은 뒤에 글자가 이어지면 받침 ㅅ(끝이나
    부호 앞이면 뺌), ー는 늘임표(—), ・는 가운뎃점(·). 의심 대사 확인도 못 고친 것을 거르는 마지막 장치다."""
    if not text or not KANA.search(text):
        return text
    text = re.sub("[ｦ-ﾟ]+", lambda m: unicodedata.normalize("NFKC", m.group()), text)  # 반각 가타카나
    chars = [chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in text]  # 히라가나 → 가타카나
    out = []
    # 받침(ン·ッ)은 가나에서 나온 글자에만 붙인다 — 본래 있던 한글은 건드리지 않는다
    kana_syllable = False
    for i, ch in enumerate(chars):
        prev = out[-1] if out else ""
        open_syllable = kana_syllable and (ord(prev) - 0xAC00) % 28 == 0  # 받침 없는 앞 글자
        if ch == "ー":
            out.append("—")
            kana_syllable = False
        elif ch == "・":
            out.append("·")
            kana_syllable = False
        elif ch == "ン":
            if open_syllable:
                out[-1] = chr(ord(prev) + 4)
            else:
                out.append("응")
            kana_syllable = True
        elif ch == "ッ":
            following = chars[i + 1] if i + 1 < len(chars) else ""
            if open_syllable and following in _KANA_SOUNDS:
                out[-1] = chr(ord(prev) + 19)
        elif ch in _SMALL_KANA:
            medial = _SMALL_KANA[ch]
            if open_syllable and i > 0 and chars[i - 1] in _KANA_SOUNDS:
                initial = (ord(prev) - 0xAC00) // 28 // 21
                if chars[i - 1] == "フ":
                    initial = 17  # ファ → 파
                elif chars[i - 1] == "ウ":
                    medial = _W_GLIDES.get(medial, medial)
                elif chars[i - 1] == "シ" and medial == 5:
                    medial = 7  # シェ → 셰
                out[-1] = _syllable(initial, medial)
            else:
                out.append(_syllable(11, medial))
            kana_syllable = True
        elif ch in _KANA_SOUNDS:
            out.append(_syllable(*_KANA_SOUNDS[ch]))
            kana_syllable = True
        else:
            out.append(ch)
            kana_syllable = False
    return "".join(out)


def is_hangul_syllable(ch):
    return "가" <= ch <= "힣"
