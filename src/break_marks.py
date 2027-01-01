"""끊어 읽기 표시 — 번역문의 띄어쓰기 가운데 줄을 바꿔도 읽기 좋은 자리에 넣어 받는 표시를 다룬다.

표시를 넣은 글은 대사에 따로 적어 두고(TextElement.break_marks), 번역문에는 손대지 않는다. 식자는 표시가 없던 띄어쓰기를
'붙여 읽는 자리'로 기억해 두었다가(remember_break_marks) 줄을 나눌 때 피한다(tight_boundaries). 표시를 받지 않은 글의
붙여 읽는 자리는 품사 규칙(phrase_rules)이 찾고, 표시를 받은 글에서도 자리의 세기는 품사 규칙에서 가져온다. 자리는 줄
경계를 세는 다른 셈과 같이 공백을 뺀 누적 글자 수로 적는다.
"""
import re
from difflib import SequenceMatcher
from itertools import islice

from src import phrase_rules

BREAK_MARK = "|"
_MARK_OR_SPACE = re.compile(r"(\s*\|[\s|]*|\s+)")
# 이 부호로 끝난 말 뒤의 띄어쓰기는 표시가 없어도 끊어 읽는 자리로 둔다
_PHRASE_END_MARKS = phrase_rules.PHRASE_END_MARKS
_TIGHT_SPOTS_LIMIT = 20000
_tight_spots = {}


class _Marks(dict):
    """이 쪽에서 직접 정하기 전에 조회한 글과 변경 순서를 따로 둔다."""

    def __init__(self):
        super().__init__()
        self.reads = set()
        self.written = set()
        self.changes = []

    def get(self, key, default=None):
        if key not in self.written:
            self.reads.add(key)
        return super().get(key, default)

    def pop(self, key, default=None):
        self.written.add(key)
        self.changes.append((key, None))
        return super().pop(key, default)

    def __setitem__(self, key, value):
        self.changes.append((key, value))
        super().__setitem__(key, value)


def track_typeset_marks():
    """독립 식자 작업자에서 한 쪽에 대한 조회·변경 기록을 새로 시작한다."""
    global _tight_spots
    _tight_spots = _Marks()
    return _tight_spots


def commit_typeset_marks(reads, changes):
    # 앞 쪽의 표시를 참조했거나 오래된 항목을 덜어낼 수 있으면 원래 함수로 다시 그린다.
    table = _tight_spots
    if not reads.isdisjoint(table) or len(table) + len(changes) >= _TIGHT_SPOTS_LIMIT:
        return False
    for key, value in changes:
        if value is None:
            table.pop(key, None)
        else:
            table[key] = value
    return True


def split_break_marks(text):
    """표시가 든 글 → (표시를 띄어쓰기로 바꾼 글, 띄어쓰기마다 표시가 있었는지의 목록)."""
    pieces = _MARK_OR_SPACE.split(str(text or "").strip(" \t\n" + BREAK_MARK))
    return " ".join(pieces[0::2]), [BREAK_MARK in gap for gap in pieces[1::2]]


def mark_breaks(text, marked_gaps):
    """text의 띄어쓰기에 marked_gaps대로 표시를 넣은 글. 띄어쓰기 수가 다르면 None."""
    words = (text or "").split(" ")
    if len(words) - 1 != len(marked_gaps):
        return None
    return words[0] + "".join((BREAK_MARK if marked else " ") + word for marked, word in zip(marked_gaps, words[1:]))


def cut_rows(text, parts):
    """번역문(text)을 줄마다의 글(parts)이 끝나는 띄어쓰기 자리에서 나눈 글들. 줄마다의 글을 받은 뒤 번역문의 낱말이나 부호가 조금
    바뀌었으면 글자를 견주어 경계를 옮긴다. 경계 하나라도 띄어쓰기 자리로 확인되지 않으면 None."""
    words = (text or "").split()
    letters, joined = "".join(words), ["".join(part.split()) for part in parts]
    if not all(joined) or len(words) < len(joined) or "\n" in text.strip():
        return None
    places = {}   # 글자 사이 자리 → 그 자리가 끝인 낱말의 수
    for count, word in enumerate(words, start=1):
        places[max(places, default=0) + len(word)] = count
    places.pop(len(letters))
    source = "".join(joined)
    matcher = SequenceMatcher(None, source, letters, autojunk=False)
    blocks = [(a, b, size) for a, b, size in matcher.get_matching_blocks() if size]

    def moved(at):
        """받은 글의 at번째 글자가 번역문에서 놓인 자리 — 바뀐 글자면 None."""
        return next((b + at - a for a, b, size in blocks if a <= at < a + size), None)

    cuts, edge = [0], 0
    for part in joined[:-1]:
        edge += len(part)
        before, after = moved(edge - 1), moved(edge)
        # 경계 양옆의 글자가 모두 남아 있으면 그 사이에 하나뿐인 띄어쓰기, 한쪽만 남아 있으면 그 글자 바로 곁의 띄어쓰기
        low = before + 1 if before is not None else after
        high = after if after is not None else low
        near = [] if low is None else [at for at in places if low <= at <= high]
        if len(near) != 1:
            return None
        cuts.append(places[near[0]])
    cuts.append(len(words))
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        return None
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def wants_break_marks(text, marked):
    """표시를 물을 글인지 — 띄어쓰기로만 나뉜 여러 어절이고(줄바꿈·겹친 띄어쓰기·표시 글자가 없음), 받아 둔 표시(marked)가
    이 글의 것이 아닐 때. 표시 없이 그대로 돌아온 답도 받아 둔 것으로 친다."""
    if not text or " " not in text or BREAK_MARK in text or " ".join(text.split()) != text:
        return False
    return (marked or "").replace(BREAK_MARK, " ") != text


def _tight_gaps(text, marked, source):
    """text에서 붙여 읽는 자리들. 표시가 없거나, 받아 둔 표시가 지금 번역문(source)의 것이 아니면 빈 집합."""
    if not marked or not text or BREAK_MARK not in marked or marked.replace(BREAK_MARK, " ") != source:
        return frozenset()
    gaps = [ch == BREAK_MARK for ch in marked if ch in (" ", BREAK_MARK)]
    if text.count(" ") != len(gaps):
        return frozenset()
    spots, count, gap, before = set(), 0, 0, ""
    for ch in text:
        if ch == " ":
            if not gaps[gap] and not (before and before in _PHRASE_END_MARKS):
                spots.add(count)
            gap += 1
        elif ch != "\n":
            count += 1
            before = ch
    return frozenset(spots)


def remember_break_marks(text, marked, source):
    """식자에 쓰는 글 text의 붙여 읽는 자리(표시가 없던 띄어쓰기)를 기억한다. marked는 표시를 받아 둔 글, source는 지금
    번역문 — 표시가 없거나 낡았으면(번역을 고친 뒤) 같은 글로 기억해 둔 자리를 지워, 그 글은 품사 규칙이 찾은 자리로
    나뉜다."""
    spots = _tight_gaps(text, marked, source)
    _tight_spots.pop(text, None)
    if not spots:
        return
    if len(_tight_spots) >= _TIGHT_SPOTS_LIMIT:  # 오래된 것부터 덜어 낸다
        for old in list(islice(_tight_spots, _TIGHT_SPOTS_LIMIT // 4)):
            _tight_spots.pop(old, None)
    rules = phrase_rules.tight_spots(text)
    _tight_spots[text] = {**phrase_rules.seam_spots(text),
                          **{at: max(rules.get(at, 0.0), phrase_rules.MARKED_TIGHT) for at in spots}}


def tight_boundaries(source_text):
    """붙여 읽는 자리들 {자리: 세기 0~1} — 표시가 없는 글은 품사 규칙이 찾은 자리와 그 세기. 끊어 읽기 표시를 받은 글은
    표시가 없던 띄어쓰기가 모두 붙여 읽는 자리이고(세기는 품사 규칙의 것, 규칙이 모르거나 약하게 본 자리는
    MARKED_TIGHT), 표시가 있던 자리는 규칙이 묶인 자리로 봤어도 자유롭게 끊는다. 띄어쓰기가 아닌 자리(붙여 쓴 보조용언
    앞)는 표시와 상관없이 품사 규칙의 세기 그대로다. 돌려준 dict는 고치지 않는다."""
    marked = _tight_spots.get(source_text)
    return marked if marked is not None else phrase_rules.tight_spots(source_text)


def carries_phrases(source_text):
    """줄 끝에 홀로 남기지 않고 다음 줄로 넘길 만큼 묶인 자리가 있는 글인지."""
    return any(weight >= phrase_rules.CARRY_MIN_WEIGHT for weight in tight_boundaries(source_text).values())
