"""번역 묶음마다 다르게 옮긴 용어·호칭·이름 찾기.

번역 요청은 묶음마다 새 대화라, 한 묶음 안에서는 한결같은 말이 다른 묶음에서는 다른 말로 옮겨지곤 한다 (학원 / 아카데미,
누나 / 언니). 원문의 명사마다 묶음별로 어떤 말로 옮겼는지 모아, 어느 묶음에서나 한 가지로 옮겼는데 그 한 가지가
묶음끼리 다른 것을 찾는다. 한 묶음 안에서도 달라지는 말은 문장에 맞춰 옮긴 것이라 보지 않는다.

여기서는 찾기만 한다 — 고칠지는 의심 대사 확인(translator)이 앞뒤 대사를 보고 정한다.
"""
import difflib
import re
import unicodedata
from collections import Counter, defaultdict
from os.path import commonprefix
from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

from src.glossary import is_name_ending, reads_as, sound_likeness
from src.word_readings import hiragana_runs, noun_phrases

_SPAN = re.compile("[가-힣0-9A-Za-z]+(?: [가-힣0-9A-Za-z]+)*")
_HANGUL = re.compile("[가-힣]+")
_MARK = re.compile("[^가-힣A-Za-z]")
_PARTICLE = re.compile("[을를은는이가의도에]|에서|에게")
_KATAKANA_READING = re.compile("^[ァ-ヺー・]+$")
_VOICED_MARK = chr(0x3099)
_KANA_TERM = re.compile("^[ァ-ヺー]+$")
_MAX_FORM_WORDS = 3     # 띄어 쓴 표기로 이어 볼 어절 수
_MAX_FORM_LETTERS = 12
_MIN_LINES = 3          # 이만큼은 나온 말만 본다
_MIN_FORM_LINES = 2     # 두 표기가 저마다 이만큼의 서로 다른 대사에 쓰여야 갈린 것으로 본다
_MIN_SPELLING_LINES = 3  # 책의 표기로 삼으려면 이만큼의 대사에 쓰였거나 후리가나와 소리가 같아야 한다
_SAME_IN_BATCH = 0.6    # 묶음의 대사 가운데 이 비율 이상이 쓰면 그 묶음의 표기로 본다
_TIGHT = 0.7            # 표기가 나온 대사 가운데 원문에 그 말이 든 비율 — 두 표기 중 하나는 이 이상
_LOOSE = 0.5            # 다른 하나는 이 이상
_TIGHT_SHORT = 0.9      # 한 글자 말과 히라가나 말은 흔한 낱말과 겹치기 쉬워 둘 다 이 이상
_COMMON_SHARE = 0.9     # 두 표기가 함께 쓴 낱말이 이 비율 이상의 대사에 있으면 그것이 옮긴 말이다 (앞뒤 말만 다르다)
_STEM_ENDINGS = 3       # 뒤에 이만큼 다른 글자가 이어지면 낱말의 줄기로 본다 (행복한 / 행복하게 / 행복해)
_KANA_LIKENESS = 0.6    # 가나 말을 소리대로 적은 것으로 보는 닮은 정도
_PARTICLE_LETTERS = 2   # 표기를 바꾸면서 함께 달라질 수 있는 조사의 글자 수
_REPEAT_LETTERS = 12    # 이보다 긴 원문이 서로 많이 닮았으면(되풀이 실린 광고) 한 대사로 센다
_REPEAT_LIKENESS = 0.6

# 여러 만화에 두루 나오는 보통 명사 — 장면과 말하는 사람의 말투에 맞춰 달리 옮기는 것이 맞아 갈린 말로 보지 않는다
_EVERYDAY_NOUNS = frozenset("""
お世話 お互い お仕事 お兄 お客 お母 お母さん お父 お父さん お疲れ お礼 お腹 お話 お金 お願い この世
ご飯 アホ イケメン ウソ ウチ カッコ カメラ ガキ クソ クラス ゲーム コト ゴメン サイズ タイプ
タイミング タイム タダ ダメ チャンス チーム テレビ ドラマ ニュース ハハ バカ バッグ パパ パン ヒト
ビル ファン プロ ホラ ホント ボール ママ マン ムリ モン ヤツ ヤロー リスク レベル ワケ ワン 一体
一般 下 不安 不思議 不明 不良 世 世の中 世界 世間 両親 中学 事 事件 事情 事故 互い 人 人々 人たち
人気 人物 人生 人間 人類 他人 付き合い 代わり 仲間 任務 会社 伝説 体 何者 作品 例 便利 健康 偶然
傷 元 元気 兄 兄ちゃん 兄弟 先生 先輩 光 入学式 全力 全国 共 冗談 写真 出会い 初 別 剣 力 効果
勝ち 勝手 匂い 医者 危険 原作 友達 口 右 同時 名 名前 向こう 周り 呪い 味 命 問題 嘘 国 圧倒的
地 地下 地獄 地球 基本 場 場所 壁 声 変 外 夢 大人 大会 天才 奥 女 女の子 女子 女性 奴
奴ら 妹 姉 姿 娘 嫌い 子 子供 学校 学生 宇宙 安全 完璧 実 客 客様 家 家庭 家族 専門 小僧 小学
小学生 少女 少年 山 巨弾 市民 席 帰り 平凡 平和 平気 年前 年後 年生 年齢 幸せ 店 形 役 必要 思い
急 性格 怪物 息子 悪 悪夢 悪魔 情報 意気 愛 感じ 感情 戦い 手伝い 才能 扱い 技術 政府 救急 教室
数 敵 文句 文字 新連載 方 方向 方法 日本 星 時代 普通 最大 最強 最後 最悪 最新 最高 服 木 未来
未知 本 本人 本当 本気 本物 村 条件 東京 根性 楽 楽しみ 様子 権利 横 次 欲望 歴史 死 死体 残り
殺人 母 母さん 母親 毒 気 気分 気持ち 水 派手 流れ 海 漫画 火 無し 無理 無駄 父 父さん 父親 物語
犯人 犯罪 状態 状況 現場 現実 現象 理由 環境 生 生き物 生命 生徒 生意気 生物 用 田舎 申し訳 男
男の子 男女 男子 町 番号 異常 疲れ 病院 痛み 皆さん 目 目標 目的 相手 真 礼 社会 社長 神 神様
秘密 程度 種類 穴 空 笑顔 範囲 精神 終わり 絵 続き 美人 者 耳 肉 肩 胸 能力 脳 腕 腹 自分 自動
自己 自然 自由 興味 船 苦手 荷物 菓子 血 街 規模 親 親戚 親父 言葉 訳 証拠 調子 警察 負け 責任
趣味 足 距離 身 身体 身長 車 辺 逆 連中 遊び 運 運命 道 道具 違い 選手 部分 部屋 部活 配信予定
野球 野郎 金 銃 間違い 限界 隣 雨 面倒 音 頭 顔 願い 風 風呂 飯 首 馬鹿 駄目 骨 高校 高校生 髪
鬼 魂 魅力 魔法 魔王 魚
""".split())


class TermLine(NamedTuple):
    """번역한 대사 하나 — 열쇠, 번역 묶음, 원문(공백 없이), 번역문, {원문의 말: 후리가나}."""
    key: str
    batch: int
    original: str
    translation: str
    readings: Dict[str, str]


class TermSplit(NamedTuple):
    """묶음마다 갈린 말 — 원문의 말, 책의 표기와 그 대사 수, 다른 표기, 책의 표기를 쓰지 않은 대사들과 쓴 대사들의 열쇠."""
    source: str
    spelling: str
    count: int
    other: str
    keys: Tuple[str, ...]
    using: Tuple[str, ...]


def _forms(text: str) -> Tuple[Dict[str, str], Set[str]]:
    """번역문에서 표기일 수 있는 말 {띄어쓰기 없는 꼴: 적힌 꼴}과, 어절 첫머리에서 시작하는 모든 앞부분."""
    found, heads = {}, set()
    for span in _SPAN.findall(text):
        words = span.split(" ")
        for start in range(len(words)):
            for stop in range(start + 1, min(len(words), start + _MAX_FORM_WORDS) + 1):
                before, word = words[start:stop - 1], words[stop - 1]
                for size in range(1, len(word) + 1):
                    form = "".join(before) + word[:size]
                    if not 2 <= len(form) <= _MAX_FORM_LETTERS or not _HANGUL.search(form):
                        continue
                    heads.add(form)
                    if size == len(word) or is_name_ending(word[size:]):
                        found.setdefault(form, " ".join(before + [word[:size]]))
    return found, heads


class _Book:
    """책의 번역한 대사들 — 원문의 말과 번역 표기가 어느 대사에 나오는지."""

    def __init__(self, lines: Sequence[TermLine]):
        self.lines = lines
        self.forms: List[Dict[str, str]] = []
        self.flat = ["".join(line.translation.split()) for line in lines]
        self.flat_words = {word for line in lines for word in _HANGUL.findall(line.translation)}
        self.used: Dict[str, Set[int]] = defaultdict(set)
        for at, line in enumerate(lines):
            found, heads = _forms(line.translation)
            self.forms.append(found)
            for head in heads:
                self.used[head].add(at)

    def tightness(self, form: str, places: Iterable[int]) -> float:
        return len(self.used[form].intersection(places)) / max(1, len(self.used[form]))

    def different(self, places: Iterable[int]) -> int:
        """서로 다른 원문의 수."""
        seen = []
        for at in places:
            text = self.lines[at].original
            if not any(text == other or (min(len(text), len(other)) > _REPEAT_LETTERS and
                                         difflib.SequenceMatcher(None, text, other).ratio() > _REPEAT_LIKENESS)
                       for other in seen):
                seen.append(text)
        return len(seen)

    def is_word(self, form: str) -> bool:
        """표기가 책에서 홀로 서거나 여러 어미를 받는 낱말인지 — 두 표기의 앞부분이 우연히 같은 것(아버지 / 아버님)은 아니다."""
        nexts = set()
        for text in self.flat_words:
            at = text.find(form)
            while at >= 0:
                rest = text[at + len(form):]
                if not rest or _PARTICLE.fullmatch(rest):
                    return True
                nexts.add(rest[0])
                at = text.find(form, at + 1)
        return len(nexts) >= _STEM_ENDINGS


def _terms(lines: Sequence[TermLine]) -> List[Tuple[str, int, List[int]]]:
    """(원문의 말, 이어진 명사 수, 나온 대사들) — 가타카나로 읽힌 한자 말은 그 읽기끼리 따로 본다."""
    where: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    sizes: Dict[str, int] = {}
    kana: Dict[str, Set[int]] = defaultdict(set)
    for at, line in enumerate(lines):
        for term, size in noun_phrases(line.original).items():
            if term in _EVERYDAY_NOUNS:
                continue
            reading = line.readings.get(term, "")
            where[term, reading if _KATAKANA_READING.match(reading) else ""].append(at)
            sizes[term] = size
        for run in hiragana_runs(line.original):
            kana[run].add(at)
    out = [(term, sizes[term], places) for (term, _), places in where.items() if len(places) >= _MIN_LINES]
    longest: Dict[FrozenSet[int], str] = {}
    for run, places in kana.items():
        if len(places) >= 2 * _MIN_LINES and len(longest.get(frozenset(places), "")) < len(run):
            longest[frozenset(places)] = run
    return out + [(run, 0, sorted(places)) for places, run in longest.items()]


def _split(book: _Book, term: str, size: int, places: List[int]) -> Optional[TermSplit]:
    """한 말이 묶음마다 다른 표기로 갈렸는지 (size가 0이면 히라가나 말)."""
    lines = book.lines
    batches: Dict[int, List[int]] = defaultdict(list)
    for at in places:
        batches[lines[at].batch].append(at)
    if len(batches) < 2:
        return None
    floor = _TIGHT_SHORT if size == 0 or len(term) == 1 else _LOOSE
    steady = {}  # 표기 → (한결같이 쓴 묶음들, 쓴 대사 수, 붙어 다니는 정도)
    counts = Counter(form for at in places for form in book.forms[at])
    for form, count in counts.items():
        if count < _MIN_FORM_LINES:
            continue
        tight = book.tightness(form, places)
        if tight < floor or (size == 0 and sound_likeness(form, term) < _KANA_LIKENESS):
            continue
        if size < 2 and not any(book.forms[at].get(form) == form for at in places):
            continue  # 홑낱말을 여러 어절로 옮긴 꼴은 옆말까지 묶인 것이다
        shares = {batch: sum(form in book.flat[at] for at in found) / len(found) for batch, found in batches.items()}
        if any(0 < share < (1 if size == 0 else _SAME_IN_BATCH) for share in shares.values()):
            continue
        where = frozenset(batch for batch, share in shares.items() if share)
        using = [at for at in places if form in book.flat[at]]
        if book.different(using) >= _MIN_FORM_LINES:
            steady[form] = (where, len(using), tight)
    order = sorted(steady, key=lambda form: (-steady[form][1], -len(form)))
    for index, first in enumerate(order):
        for second in order[index + 1:]:
            if (steady[first][0] & steady[second][0] or first in second or second in first
                    or max(steady[first][2], steady[second][2]) < _TIGHT
                    or len(term) == 1 and steady[first][1] + steady[second][1] < _COMMON_SHARE * len(places)
                    or _same_word(book, term, size, places, steady[first][0] | steady[second][0], first, second)):
                continue
            read_first, read_second = (_read_as(book, term, places, form) for form in (first, second))
            if read_second > read_first:
                first, second = second, first
            if steady[first][1] < _MIN_SPELLING_LINES and not any(max(read_first, read_second)):
                continue
            missing = tuple(lines[at].key for at in places if lines[at].batch not in steady[first][0])
            written = Counter(book.forms[at][first] for at in places if first in book.forms[at]).most_common(1)[0][0]
            other = Counter(book.forms[at][second] for at in places if second in book.forms[at]).most_common(1)[0][0]
            agreeing = tuple(lines[at].key for at in places if first in book.flat[at])
            return TermSplit(term, written, steady[first][1], other, missing, agreeing)
    return None


def _read_as(book: _Book, term: str, places: List[int], form: str) -> Tuple[int, int]:
    """표기가 책의 후리가나와 같은 소리인 정도 (읽기의 탁점 수, 읽기 수) — 성에 이름까지 이어진 말의 읽기는 앞부분으로 견준다.

    작은 후리가나는 탁점이 떨어져 읽히기 쉬우므로, 탁점만 다른 두 읽기가 있으면 탁점이 있는 쪽을 앞세운다.
    """
    readings = [reading for at in places for base, reading in book.lines[at].readings.items()
                if base.startswith(term) and reads_as(form, reading)]
    marks = [unicodedata.normalize("NFD", reading[:len(form)]).count(_VOICED_MARK) for reading in readings]
    return max(marks, default=0), len(readings)


def _same_word(book: _Book, term: str, size: int, places: List[int], batches: FrozenSet[int],
               first: str, second: str) -> bool:
    """두 표기가 같은 말에 앞뒤 말만 다르게 붙은 것인지 — 두 표기를 쓴 묶음들(batches)의 거의 모든 대사에 함께 든 낱말이
    있으면 그것이 옮긴 말이다 (우리 축구부 / 옆 학교 축구부).

    이어진 명사(마법의 돌 / 마법의 보석)는 일부가 같아도 갈린 것이므로, 두 표기 모두 그 낱말을 품지 않을 때만 그렇게 본다.
    """
    if _KANA_TERM.match(term):
        block = difflib.SequenceMatcher(None, first, second, autojunk=False).find_longest_match()
        shared = first[block.a:block.a + block.size]
        if shared and sound_likeness(shared, term) >= min(sound_likeness(first, term), sound_likeness(second, term)):
            return True
    if len(term) == 1:
        shared = commonprefix([first, second])
        if shared and is_name_ending(first[len(shared):]) and is_name_ending(second[len(shared):]):
            return True
    shared = commonprefix([first, second])
    if len(shared) > 1 and _read_as(book, term, places, shared)[1]:
        return True  # 후리가나와 같은 소리까지는 두 표기가 같다
    here = [at for at in places if book.lines[at].batch in batches]

    def nearer(form: str) -> bool:
        """가타카나 말을 소리대로 적은 부분이 두 표기보다 원문 소리에 가까운지 — 가타카나 말은 하나도 여러 명사로 나뉘곤 한다."""
        return bool(_KANA_TERM.match(term)) and sound_likeness(form, term) > max(
            _KANA_LIKENESS, sound_likeness(first, term), sound_likeness(second, term))

    for form in {form for at in here for form in book.forms[at]} | {shared}:
        if len(form) < 2 or (size > 1 and (form in first or form in second) and not nearer(form)):
            continue
        if sum(form in book.flat[at] for at in here) < _COMMON_SHARE * len(here) or not book.is_word(form):
            continue
        elsewhere = sum(form in text for line, text in zip(book.lines, book.flat) if term not in line.original)
        if elsewhere <= sum(form in book.flat[at] for at in places):
            return True
    return False


def split_terms(lines: Sequence[TermLine]) -> List[TermSplit]:
    """번역 묶음마다 다른 표기로 갈린 원문의 말들.

    서로 겹치는 말(기사 / 기사단)은 더 많은 대사에 나온 쪽만 남긴다 — 한 대사에 엇갈린 까닭이 실리지 않게 한다.
    """
    if len({line.batch for line in lines}) < 2:
        return []
    book = _Book(lines)
    kept, taken = [], []
    for term, size, places in sorted(_terms(lines), key=lambda item: (-len(item[2]), -len(item[0]))):
        if any(term in other or other in term for other in taken):
            continue
        split = _split(book, term, size, places)
        if split:
            kept.append(split)
            taken.append(term)
    return kept


def keeps_rest(before: str, after: str, split: TermSplit) -> bool:
    """고친 번역이 갈린 말만 책의 표기로 바꾸고 나머지 문장(뒤에 붙는 조사는 빼고)은 그대로 두었는지.

    숫자·부호가 달라졌거나, 있던 말을 바꾸지 않고 앞뒤에 말을 더하기만 한 고침(축구부 → 우리 축구부)은 아니다.
    """
    old, new = ("".join(text.split()) for text in (before, after))
    spelling = "".join(split.spelling.split())
    if len(spelling) > 2 and _PARTICLE.fullmatch(spelling[-1]):
        spelling = spelling[:-1]
    count = new.count(spelling)
    if count <= old.count(spelling):
        return False
    rest = new.replace(spelling, "")
    if _MARK.findall(old) != _MARK.findall(rest):
        return False
    same = sum(block.size for block in difflib.SequenceMatcher(None, old, rest, autojunk=False).get_matching_blocks())
    kept = sum(block.size for block in difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks())
    return (kept < len(old) and len(rest) - same <= _PARTICLE_LETTERS * count
            and len(old) - same <= (max(len(spelling), len(split.other)) + 2 * _PARTICLE_LETTERS) * count)
