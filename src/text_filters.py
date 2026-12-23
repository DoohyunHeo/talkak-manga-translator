"""번역하지 않을 글자 거르기 — 기호만 있는 대사, 로마자만으로 된 글, 효과음과 잡지 부속물(워터마크·주소·SNS 아이디·잡지 제호).

말풍선 밖의 가타카나로만 된 글자는 대부분 효과음이다. 긴 외래어·이름은 지키도록 6자 이하이거나 같은 글자가
되풀이되는 것만 효과음으로 본다. 히라가나 효과음은 짧은 대사 조각과 구별되지 않아 거르지 않는다. 거른 글자는
'번역 제외'가 되어 지우지도 식자하지도 않는다.

효과음·의태어는 번역 지침으로도 '번역 불가'가 되므로, 코드로는 확실한 것만 거른다 — 가타카나 효과음은
글자가 그 쪽 말풍선 대사보다 1.5배 이상 크거나, 그보다 작아도 글자 짜임이 의성어·의태어일 때(sfx_shaped)만.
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
    r"|(?:[ゴドボ][オォー]{2,}|[ザバ][アァー]{2,}|[ズブ][ウゥー]{2,}|[ジビヒシ]ュ[ウゥー]{2,}|[ビヒ]ョ[オォー]{2,})[ッン]?"   # ザァァ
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


def exclusion_reason(text: str, in_bubble: bool, size_ratio: Optional[float] = None,
                     keep_sfx: bool = False) -> Optional[str]:
    """번역하지 않을 글자면 그 이유("기호"/"부속물"/"숫자"/"영문"/"효과음"), 아니면 None.

    size_ratio = 이 글자 크기 ÷ 쪽 말풍선 대사 크기(dialogue_size). 모르거나 작으면 글자 짜임이 효과음일 때만 효과음으로 본다.
    keep_sfx면 효과음도 번역하므로 "효과음"은 돌려주지 않는다.
    """
    norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))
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
            if size_ratio is not None and size_ratio >= SFX_MIN_SIZE_RATIO and (
                    len(core) <= SFX_MAX_CHARS or _REPEATED.search(core)):
                return "효과음"
            # 느낌표·물음표·따옴표·화살표가 붙은 글은 외침이나 설명일 수 있어 번역에 넘긴다
            if _PLAIN_KANA.fullmatch(norm) and sfx_shaped(core.replace("・", "")):
                return "효과음"
    return None


# 도안 로고가 여러 조각으로 잡혀 일부만 번역되면 반쪽만 한국어가 된다. 말풍선 밖의 큰 글자(쪽 말풍선 대사의 2배 이상)
# 조각 둘이 같은 줄에 붙어 있고 (세로 겹침 60% 이상, 틈이 작은 쪽 높이의 30% 이하, 크기 비 2배 이내) 한쪽이 번역
# 제외면 무리 전체를 원문으로 둔다. 로마자만이라 원문으로 둔 조각은 그 한쪽으로 치지 않는다 — 제목 글의 로마자 토막
# 하나 때문에 옆의 일본어 제목까지 원문으로 남는다.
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


def split_logo_parts(page, dialogue_size_px):
    """번역된 말풍선 밖 조각 가운데 원문으로 둘 도안 로고 (id 집합).

    번역 제외 조각(로마자만이라 제외한 조각은 빼고)과 한 로고를 이루는 조각, 그리고 라틴 대문자 로고 패턴에 맞는 큰 제목
    조각을 고른다. 라틴 대문자 로고는 한 조각만 있어도 원문으로 둔다.
    """
    from src.data_models import TranslationStatus
    if not dialogue_size_px:
        return set()
    big = [t for t in page.freeform_texts if t.font_size and t.font_size >= LOGO_MIN_SIZE_RATIO * dialogue_size_px]
    excluded = [t for t in big if t.translation_status == TranslationStatus.EXCLUDED
                and exclusion_reason(t.original_text or "", False) not in ("영문", "숫자")]
    keep = set()
    for text in big:
        if text.translation_status != TranslationStatus.TRANSLATED or text.user_edited:
            continue
        if _LATIN_LOGO.fullmatch(unicodedata.normalize("NFKC", text.original_text or "").strip()):
            keep.add(id(text))
            continue
        for other in excluded:
            spread = max(text.font_size, other.font_size) / max(1, min(text.font_size, other.font_size))
            if spread <= _LOGO_MAX_SIZE_SPREAD and _same_logo_row(text.text_box, other.text_box):
                keep.add(id(text))
                break
    return keep
