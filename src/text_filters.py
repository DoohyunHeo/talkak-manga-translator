"""번역하지 않을 글자 거르기 — 기호만 있는 대사, 로마자만으로 된 글, 효과음과 잡지 부속물(워터마크·주소·SNS 아이디·잡지 제호).

말풍선 밖의 가타카나로만 된 글자는 대부분 효과음이다. 긴 외래어·이름은 지키도록 6자 이하이거나 같은 글자가
되풀이되는 것만 효과음으로 본다. 히라가나는 짧은 대사 조각과 섞이므로 크기로는 거르지 않고 글자 짜임이 의성어·의태어일
때(hiragana_sfx)만 거른다. 거른 글자는 '번역 제외'가 되어 지우지도 식자하지도 않는다.

효과음·의태어는 번역 지침으로도 '번역 불가'가 되므로, 코드로는 확실한 것만 거른다 — 가타카나 효과음은
글자가 그 쪽 말풍선 대사보다 1.5배 이상 크거나, 그보다 작아도 글자 짜임이 의성어·의태어일 때(sfx_shaped)만. 크더라도
다른 말풍선 대사의 문장 속에 나온 낱말(spoken_words)이면 이름·용어를 외친 것으로 보고 번역에 넘긴다.
채팅·화면 글자처럼 대사 크기의 가타카나 낱말은 번역에 넘긴다. 효과음도 번역하는 설정(keep_sfx)이면 효과음은
거르지 않는다.
"""
import re
import unicodedata
from typing import Optional

_KANA = re.compile(r"[぀-ゟ゠-ヿー]")
_KATAKANA = re.compile(r"[゠-ヿー]")
_REPEATED = re.compile(r"(.{1,2})\1{2,}")
_PLAIN_KANA = re.compile(r"[゠-ヿ.,、。~〜―—-]+")
_EXCLAIMED = re.compile(r"[!?]")
_URL = re.compile(r"scan|https?:|www\.|\.com|\.org|\.net")
_SNS_ONLY = re.compile(r"[@#][A-Za-z0-9_.]+")
_MAGAZINE_TITLES = {
    "少年マガジン", "週刊少年マガジン", "少年ジャンプ", "週刊少年ジャンプ", "ジャンプ", "少年サンデー",
    "週刊少年サンデー", "サンデー", "週刊ジャンプ", "週刊マガジン", "週刊サンデー", "wednesdayissunday", "毎週水曜発売", "毎週水曜日発売", "毎週月曜発売",
    "毎週月曜日発売",
}
SFX_MAX_CHARS = 6
SFX_MIN_SIZE_RATIO = 1.5   # 쪽 말풍선 대사 글자 크기(중앙값)의 이 배 이상일 때만 가타카나를 효과음으로
_MIN_REFERENCE_BUBBLES = 3

# 글자 짜임으로 가리는 효과음. 이름·외래어·사람이 내는 말과 갈리지 않는 것(ガラ, チャチャ, ハハハ, クッ)은 넣지 않고 번역에 넘긴다 —
# 번역 지침이 한 번 더 거르므로 놓치는 쪽이 이름을 원문으로 남기는 쪽보다 낫다.
# 뿌리: 촉음을 붙이거나(バサッ) 되풀이하면(ガサガサ) 의성어·의태어가 되는 토막
_SFX_ROOTS = (
    "ガサ ガシャ ガシ ガタ ガチ ガチャ ガツ ガバ ガブ ガラ ガリ ガク ガコ カサ カシャ カタ カチ カチャ カリ キラ キリ キュル ギシ ギラ "
    "クシャ グイ グサ グシャ グチャ グツ グニャ グニュ グラ グビ コソ コツ コト ゴク ゴソ ゴツ ゴト ゴロ ゴポ ゴボ ゴリ ザク ザラ ザワ "
    "シャリ ジタ ジャラ ジャリ ジュル ジュワ ジリ ジロ ジワ スタ スパ スル ズキ ズシ ズブ ズル ゾク ゾロ ゾワ チャプ チャリ チョロ チラ "
    "ドカ ドキ ドク ドサ ドシ ドス ドタ ドバ ドボ ドロ トコ トボ バキ バサ バシ バシャ バタ バチ バリ パカ パサ パシ パタ パチ パラ パリ "
    "ヒソ ヒラ ビキ ビク ビシ ビシャ ビタ ビチャ ビリ ピカ ピク ピシ ピシャ ピタ ピチャ ピリ ピコ フラ フワ ブク ブル プカ プス プル "
    "プニ プヨ ベタ ベチャ ペタ ペコ ボキ ボコ ボソ ボタ ボト ボリ ボロ ポキ ポコ ポタ ポツ ポト ポリ ポロ ポカ ミシ ムギュ ムズ ムニュ "
    "メキ メラ モグ モゾ モニュ ヨロ ヌル ユラ ニヤ ニタ ワク ソワ シュバ ズバ").replace(" ", "|")
_SFX_BEAT = "[カキガゴザスズドバパビピブボポコ]|[シジチヂ]ャ|[キギシビヒピ]ュ|ヒョ|ドウ"   # 촉음 하나로 끝나는 한 박
_SFX_RING = "ガタ|ゴト|ガシャ|ピシャ|グシャ|カシャ|ポキ|ポコ|ズド|ドク|トク|ドシ|ヒュ|ビュ|ピュ|ギュ"   # ン으로 울림을 남기는 토막
_SFX_SHAPE = re.compile(
    rf"(?:{_SFX_ROOTS}|{_SFX_BEAT}|(?:{_SFX_RING})ー*ン|ポコン)ー*ッ"                       # バサッ, ビーッ, ポコンッ
    rf"|((?:{_SFX_ROOTS}|(?:{_SFX_RING})ン|ガション|[ドバズブ]ン)|(?!カ)(?:{_SFX_BEAT})ッ)\1+ッ?"   # ガタガタ, ヒュンヒュン
    r"|([ガゴザジズダドタチトスバビブボパピポコ])\2{2,}[ッン]?"                            # ゴゴゴ
    r"|(?:[ゴドボ][オォー]{2,}|[ザバ][アァー]{2,}|[ズブ][ウゥー]{2,}|[ジビヒシ]ュ[ウゥー]{2,}"
    r"|[ビヒ]ウ[ウゥー]{2,}|[ビヒ]ョ[オォー]{2,})[ッン]?"   # ザァァ, 작은 ュ를 크게 읽은 ヒウウウ
    rf"|(?:{_SFX_RING})ー*ン|(?:ドシ|ドカ|ポカ|カコ|ドゴ)ー+ン"                              # ガシャン, ドシーン
    r"|ガタ|ゴト|ガシャ|ピシャ|グシャ|バシャ|ドサ|バサ|パサ|ガサ|グサ|カチャ|ザワ|ミシ|ビキ|モニュ|ムニュ|グニュ"
    r"|スタタ|ガタタ|ゴトト|ドタタ|ヒュ|ビュ")


def median_size(sizes, fallback: Optional[float] = None) -> Optional[float]:
    """글자 크기들의 중앙값 (0·없음은 뺀다). 남은 값이 적으면 fallback."""
    sizes = sorted(size for size in sizes if size)
    if len(sizes) < _MIN_REFERENCE_BUBBLES:
        return fallback
    mid = len(sizes) // 2
    return float(sizes[mid]) if len(sizes) % 2 else (sizes[mid - 1] + sizes[mid]) / 2.0


def dialogue_size(bubbles, fallback: Optional[float] = None) -> Optional[float]:
    """말풍선(SpeechBubble 목록) 대사의 글자 크기 중앙값. 말풍선이 적으면 fallback."""
    return median_size((b.text_element.font_size for b in bubbles), fallback)


def numeric_label(text: str) -> bool:
    """숫자가 있고 나머지는 공백·부호·로마자뿐인 표기인지 확인한다."""
    norm = unicodedata.normalize("NFKC", text)
    return any(ch.isdecimal() for ch in norm) and all(
        ch.isdecimal() or ch.isspace() or unicodedata.category(ch)[0] in "PS"
        or (ch.isalpha() and "LATIN" in unicodedata.name(ch, "")) for ch in norm)


def sfx_shaped(kana: str) -> bool:
    """부호를 뺀 가타카나 글이 글자 짜임만으로 효과음·의태어인지 (크기는 보지 않는다).

    촉음으로 끊기는 소리(バサッ), 되풀이(ガタガタ, ゴゴゴ), 길게 끄는 소리(ザァァ), 흔한 의성어(ガシャン)만 본다.
    """
    return bool(_SFX_SHAPE.fullmatch(kana))


_HIRAGANA_TO_KATAKANA = {code: code + 0x60 for code in range(0x3041, 0x3097)}
# 히라가나로 쓰면 효과음이 아니라 사람이 내는 소리(웃음·하품)이거나 문장의 토막(~마다, ~분들)일 때가 많은 짜임
_HIRAGANA_SPEECH = re.compile(r"ブ[ー~〜]*ッ|フワ[ー~〜]+ッ|ゴト|ガタ")


def hiragana_sfx(text: str) -> bool:
    """공백을 뺀 글이 히라가나로 쓴 효과음·의태어인지 (글자 짜임만 본다) — 느낌표·물음표가 붙은 글은 외침일 수 있어 아니라고 본다."""
    kana = text.translate(_HIRAGANA_TO_KATAKANA)
    if kana == text or not _PLAIN_KANA.fullmatch(kana):
        return False
    core = "".join(ch for ch in kana if _KATAKANA.match(ch)).replace("・", "")
    return sfx_shaped(core) and not _HIRAGANA_SPEECH.fullmatch(kana)


_KATAKANA_RUN = re.compile(r"[ァ-ヺー]{3,}")


def spoken_words(bubbles) -> frozenset:
    """말풍선(SpeechBubble 목록) 대사의 문장 속에 나온 세 글자 이상의 가타카나 낱말 — 홀로 쓴 글과 되풀이되는 소리(ガンガン)는 뺀다."""
    words = set()
    for bubble in bubbles:
        norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", bubble.text_element.original_text or ""))
        letters = "".join(ch for ch in norm if ch.isalnum())
        words |= {word for word in _KATAKANA_RUN.findall(norm)
                  if word != letters and word[:len(word) // 2] * 2 != word and not sfx_shaped(word)}
    return frozenset(words)


JAPANESE = re.compile("[\u3041-\u3096\u30a1-\u30fa\u3005\u3400-\u9fff\uf900-\ufaff]")


def _without_long_marks(norm: str) -> str:
    """가나와 한자가 없는 숫자·로마자 표기에서는 긴소리표로 읽은 붙임표를 붙임표로 바꾼다."""
    if JAPANESE.search(norm) or not any(ch.isalnum() and ch != "ー" for ch in norm):
        return norm
    return norm.replace("ー", "-")


def foreign_text(text: str) -> bool:
    """가나와 한자 없이 숫자나 로마자로만 쓴 글인가 — 글자 없이 부호만 있는 글은 아니다."""
    norm = unicodedata.normalize("NFKC", text or "")
    return not JAPANESE.search(norm) and exclusion_reason(norm, False) in ("숫자", "영문", "부속물")


def exclusion_reason(text: str, in_bubble: bool, size_ratio: Optional[float] = None,
                     keep_sfx: bool = False, spoken=frozenset()) -> Optional[str]:
    """번역하지 않을 글자면 그 이유("기호"/"부속물"/"숫자"/"영문"/"효과음"), 아니면 None.

    size_ratio = 이 글자 크기 ÷ 쪽 말풍선 대사 크기(dialogue_size). 모르거나 작으면 글자 짜임이 효과음일 때만 효과음으로 본다.
    keep_sfx면 효과음도 번역하므로 "효과음"은 돌려주지 않는다. spoken(spoken_words)에 든 낱말은 크게 써도 효과음으로 보지 않는다.
    """
    norm = _without_long_marks(re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or "")))
    # 가나·한자·영숫자가 하나도 없는 대사(…, !?, ・・・, ♡)는 번역도 식자도 하지 않고 원본 그대로 둔다
    if norm and not any(ch.isalnum() for ch in norm):
        return "기호"
    lower = norm.lower()
    if _URL.search(lower) or _SNS_ONLY.fullmatch(norm):
        return "부속물"
    if "".join(ch for ch in lower if ch.isalnum()) in _MAGAZINE_TITLES:
        return "부속물"
    if numeric_label(norm):
        return "숫자"
    # 글자가 모두 로마자인 글(로고·간판·상표·영어 대사)은 원본 글씨 그대로 둔다
    letters = [ch for ch in norm if ch.isalpha()]
    if letters and all("LATIN" in unicodedata.name(ch, "") for ch in letters):
        return "영문"
    if not keep_sfx and not in_bubble:
        # 문장부호·기호만 빼고 가나·한자·영숫자는 남긴다 — 한자가 섞이면(이름 등) 효과음이 아니다
        core = "".join(ch for ch in norm if _KANA.match(ch) or ch.isalnum())
        if core and all(_KATAKANA.match(ch) for ch in core):
            # 크게 쓴 글도 느낌표·물음표가 붙었으면 외침일 수 있어 번역에 넘긴다
            if size_ratio is not None and size_ratio >= SFX_MIN_SIZE_RATIO and core not in spoken and (
                    len(core) <= SFX_MAX_CHARS or _REPEATED.search(core)) and not _EXCLAIMED.search(norm):
                return "효과음"
            # 느낌표·물음표·따옴표·화살표가 붙은 글은 외침이나 설명일 수 있어 번역에 넘긴다
            if _PLAIN_KANA.fullmatch(norm) and sfx_shaped(core.replace("・", "")):
                return "효과음"
        elif hiragana_sfx(norm):
            return "효과음"
    return None


# 그림을 사이에 두고 띄어 쓴 효과음은 낱글자 조각들로 잡혀 조각만 보면 대사 같다. 말풍선 밖의 가나 두 글자 이하 조각 둘이
# 크기가 비슷하고(_SFX_PART_SIZE_SPREAD배 안) 가까우며(글자 크기의 _SFX_PART_GAP배 안) 이어 읽으면 효과음 짜임일 때 둘 다 효과음으로 본다
_SFX_PART_CHARS = 2
_SFX_PART_SIZE_SPREAD = 1.4
_SFX_PART_GAP = 2.5
_SFX_JOINED = re.compile(r"[トドガゴバボパポズカコ]ンッ?")


def split_sfx_parts(texts):
    """말풍선 밖 글 가운데 이어 읽으면 효과음이 되는 조각들 (id 집합)."""
    parts = []
    for text in texts:
        norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text.original_text or "")).translate(_HIRAGANA_TO_KATAKANA)
        core = "".join(ch for ch in norm if _KATAKANA.match(ch)).replace("・", "")
        if text.font_size and 1 <= len(core) <= _SFX_PART_CHARS and _PLAIN_KANA.fullmatch(norm):
            parts.append((text, core))
    found = set()
    for first, head in parts:
        for second, tail in parts:
            size = max(first.font_size, second.font_size)
            if (first is second or len(head + tail) < 3 or first.text_box[1] > second.text_box[1] + size
                    or size > _SFX_PART_SIZE_SPREAD * min(first.font_size, second.font_size)):
                continue
            a, b = first.text_box, second.text_box
            gap = max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3], 0)
            if gap <= _SFX_PART_GAP * size and (sfx_shaped(head + tail) or _SFX_JOINED.fullmatch(head + tail)):
                found |= {id(first), id(second)}
    return found


# 그림에 걸쳐 크게 흩어 쓴 외침·효과음은 한 토막만 글로 잡히곤 한다. 그 토막만 번역하면 사이의 그림까지 지우고 남은 글자와 말이
# 섞이므로, 말풍선 밖의 가나 두 글자 이하 조각이 쪽 대사의 _TORN_SIZE_RATIO배 이상 크고 탐지 점수가 낮으면 원문을 둔다.
# 느낌표·물음표까지 잡힌 글은 토막이 아니라 온전한 외침으로 본다
_TORN_MAX_CHARS = 2
_TORN_SIZE_RATIO = 2.5


def torn_lettering(texts, dialogue_size_px: Optional[float], max_score: float):
    """말풍선 밖 글 가운데 크게 그린 글씨의 한 토막으로 보이는 것 (id 집합). max_score보다 낮은 탐지 점수만 본다."""
    found = set()
    for text in texts:
        norm = unicodedata.normalize("NFKC", text.original_text or "")
        letters = [ch for ch in norm if ch.isalnum() and ch != "ー"]
        if "!" in norm or "?" in norm:
            continue
        if (dialogue_size_px and letters and len(letters) <= _TORN_MAX_CHARS and all(_KANA.match(ch) for ch in letters)
                and text.detection_score is not None and text.detection_score < max_score
                and (text.font_size or 0) >= _TORN_SIZE_RATIO * dialogue_size_px):
            found.add(id(text))
    return found


def faint_mark(element, size_ratio: Optional[float]) -> bool:
    """얼굴·손·무늬의 짧은 선을 가나 한 글자로 읽은 작은 그림인가 — 흐리게 읽힌 한 글자(TextElement.faint_kana)가 쪽의 대사보다
    작다. 흘려 쓴 외마디 대사도 흐리게 읽히지만 대사보다 크게 쓴다. size_ratio는 exclusion_reason과 같고, 모르면 글로 본다."""
    return element.faint_kana and size_ratio is not None and size_ratio < 1.0


_SPREAD_RATIO = 4.0   # 한 글자의 상자는 긴 변이 글자 크기의 이 배를 넘지 않는다


def spread_marks(element, max_score: float) -> bool:
    """떨어져 있는 선 여러 개(얼굴의 두 눈과 입, 흩어진 무늬)를 가나 한 글자로 읽은 그림인가 — 부호 없는 가나 한 글자인데 상자가
    글자 크기보다 훨씬 넓다. 상자를 헐겁게 잡은 대사도 있어 max_score보다 낮은 탐지 점수만 본다."""
    norm = unicodedata.normalize("NFKC", element.original_text or "").strip()
    if (len(norm) != 1 or not "ぁ" <= norm <= "ヺ" or not element.font_size
            or element.detection_score is None or element.detection_score >= max_score):
        return False
    x1, y1, x2, y2 = element.text_box[:4]
    return max(x2 - x1, y2 - y1) > _SPREAD_RATIO * element.font_size


_DASH_ONLY = re.compile(r"[ー.・⋯!?]*ー[ー.・⋯!?]*")
_DASH_MIN_STRETCH = 2.2   # 줄표만 쓴 글의 상자는 높이가 너비의 이 배 이상이다


def lone_dash(element) -> bool:
    """세로 줄표와 부호만 쓴 대사인가 — 말줄임표만 쓴 대사처럼 원본 그대로 둔다.

    판독은 세로 줄표를 장음(ー)으로 적으므로 글자가 있는 대사처럼 보인다. 한자 숫자 一도 장음으로 읽히지만, 가로로 그은 글자라
    상자가 줄표처럼 길쭉하지 않다."""
    norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", element.original_text or ""))
    x1, y1, x2, y2 = element.text_box[:4]
    return _DASH_ONLY.fullmatch(norm) is not None and y2 - y1 >= _DASH_MIN_STRETCH * (x2 - x1)


# 도안 로고가 여러 조각으로 잡혀 일부만 번역되면 반쪽만 한국어가 된다. 말풍선 밖의 큰 글자(쪽 말풍선 대사의 2배 이상)
# 조각 둘이 같은 줄에 붙어 있고 (세로 겹침 60% 이상, 틈이 작은 쪽 높이의 30% 이하, 크기 비 2배 이내) 한쪽이 번역
# 제외면 무리 전체를 원문으로 둔다. 로마자만이라 원문으로 둔 조각은 그 한쪽으로 치지 않는다 — 제목 글의 로마자 토막
# 하나 때문에 옆의 일본어 제목까지 원문으로 남는다. 효과음도 치지 않는다 — 큰 외침 옆에 그린 효과음 때문에 외침이 원문으로
# 남는다. 규칙이 효과음으로 본 두 글자 이상 조각과, 문장부호로 끝나는 외침 옆의 가나뿐인 조각을 효과음으로 본다.
LOGO_MIN_SIZE_RATIO = 2.0
_LOGO_MIN_OVERLAP = 0.6
_LOGO_MAX_GAP = 0.3
_LOGO_MAX_SIZE_SPREAD = 2.0


def _same_logo_row(a, b):
    """두 상자가 한 줄로 붙어 있는지 (가로 또는 세로로 나란히)."""
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    for (a1, a2, b1, b2), (c1, c2, d1, d2) in (((ay1, ay2, by1, by2), (ax1, ax2, bx1, bx2)),
                                               ((ax1, ax2, bx1, bx2), (ay1, ay2, by1, by2))):
        across = min(a2 - a1, b2 - b1)
        overlap = min(a2, b2) - max(a1, b1)
        gap = max(d1 - c2, c1 - d2, 0)
        if across > 0 and overlap >= _LOGO_MIN_OVERLAP * across and gap <= _LOGO_MAX_GAP * across:
            return True
    return False


_LATIN_LOGO = re.compile(r"[A-Z][A-Z0-9 ・.&'!-]{3,}")
_SPOKEN_END = re.compile(r"[!?。.~〜]$")


def _kana_letters(text: str) -> int:
    """부호를 뺀 글자가 모두 가나인 글의 글자 수 — 아니면 0."""
    letters = [ch for ch in unicodedata.normalize("NFKC", text or "") if ch.isalnum()]
    return len(letters) if letters and all(_KANA.match(ch) for ch in letters) else 0


def split_logo_parts(page, dialogue_size_px):
    """번역된 말풍선 밖 조각 가운데 원문으로 둘 도안 로고 (id 집합).

    번역 제외 조각(로마자만이라 제외한 조각은 빼고)과 한 로고를 이루는 조각, 그리고 라틴 대문자 로고 패턴에 맞는 큰 제목
    조각을 고른다. 라틴 대문자 로고는 한 조각만 있어도 원문으로 둔다.
    """
    from src.data_models import TranslationStatus
    if not dialogue_size_px:
        return set()
    big = [t for t in page.freeform_texts if t.font_size and t.font_size >= LOGO_MIN_SIZE_RATIO * dialogue_size_px]
    excluded = []
    for text in big:
        if text.erase_only:
            continue
        reason = exclusion_reason(text.original_text or "", False, text.font_size / dialogue_size_px)
        if text.translation_status == TranslationStatus.EXCLUDED and reason not in ("영문", "숫자") and not (
                reason == "효과음" and _kana_letters(text.original_text) > 1):
            excluded.append(text)
    keep = set()
    for text in big:
        if text.translation_status != TranslationStatus.TRANSLATED or text.user_edited:
            continue
        if _LATIN_LOGO.fullmatch(unicodedata.normalize("NFKC", text.original_text or "").strip()):
            keep.add(id(text))
            continue
        shouted = _SPOKEN_END.search(unicodedata.normalize("NFKC", text.original_text or "").strip())
        for other in excluded:
            if shouted and _kana_letters(other.original_text):
                continue
            spread = max(text.font_size, other.font_size) / max(1, min(text.font_size, other.font_size))
            if spread <= _LOGO_MAX_SIZE_SPREAD and _same_logo_row(text.text_box, other.text_box):
                keep.add(id(text))
                break
    return keep
