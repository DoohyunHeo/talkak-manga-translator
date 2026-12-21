"""판독 결과에서 라틴 문자 사이에 있던 가로 공백만 한 칸 남긴다."""
import re
import unicodedata


_SPACE = re.compile(r"\s+")


def _latin_letter(ch):
    return ch.isalpha() and "LATIN" in unicodedata.name(ch, "")


def preserve_latin_word_spaces(text):
    """단어 사이 공백만 남기며, 들여쓰기·줄바꿈·공백의 원래 너비는 보존하지 않는다."""
    def replace(match):
        left, right = match.start() - 1, match.end()
        if not all(unicodedata.category(ch) == "Zs" for ch in match[0]):
            return ""
        while left >= 0 and unicodedata.category(text[left]).startswith("M"):
            left -= 1
        if left >= 0 and right < len(text) and _latin_letter(text[left]) and _latin_letter(text[right]):
            return " "
        return ""

    return _SPACE.sub(replace, text)
