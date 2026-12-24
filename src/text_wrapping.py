"""배치·크기 맞춤 모듈에서 사용하는 줄바꿈 전략.

각 전략은 wrap(text, font_path, font_size, style, max_width) 형태로 호출하고 줄바꿈한 문자열을 돌려준다.
build_wrap_candidates는 텍스트의 길이·문장 부호와 말풍선 종횡비에 따라 전략과 평가 순서를 정한다.
"""
import re
from functools import lru_cache
from itertools import accumulate, chain

from src import phrase_rules
from src.break_marks import carries_phrases, tight_boundaries
from src.kana_hangul import is_hangul_syllable
# 한국어 조판 금칙은 세로쓰기(단 나눔)에서도 쓰이므로 렌더러에 정의되어 있다.
from src.text_renderer import LINE_HEAD_FORBIDDEN, LINE_TAIL_FORBIDDEN, measure_line

# 줄바꿈·크기 맞춤·스타일 선택에서 공유하는 긴 말풍선 기준.
TALL_BUBBLE_RATIO = 1.8
TALL_BUBBLE_MIN_CHARS = 8

# 행두/행말 금칙 위반 벌점 — 줄 선택(DP)과 후보 선택(fitting 스코어러)이
# 같은 강도로 벌점을 매기도록 공유한다.
FORBIDDEN_LINE_PENALTY = 8.0


def visible_len(text: str) -> int:
    """공백을 제외한 글자 수."""
    return len(re.sub(r"\s+", "", text or ""))


# 의미상 별칭: 밀도(줄바꿈 전략 선택)와 길이(줄 미관 판단)를 같은 측정으로 쓴다.
text_density = visible_len


def is_layout_equivalent(source, candidate):
    """candidate가 source(번역 원문)의 글자와 어절 경계를 보존하고 '줄바꿈만' 바꾼 결과인지.

    허용: 어절 사이 공백이 그 자리에서 줄바꿈으로 바뀜, 공백이 없던 자리에
          줄바꿈 추가(글자 단위 줄바꿈), 공백 런이 다른 공백 런으로 바뀜.
    금지: 어절 공백 삭제(붙여쓰기), 공백 삽입, 원문 단락 줄바꿈('\\n') 삭제,
          글자 변경·삭제·추가.
    식자 검수·페이지 통일이 만드는 줄바꿈 대안은 이 검사를 통과해야만 쓰인다.
    """
    s = source or ""
    c = candidate or ""
    # 한 글자도 바뀌지 않은 경우는 공백과 원래 줄바꿈도 그대로다.
    if s == c:
        return True
    i = j = 0
    while i < len(s) or j < len(c):
        if i < len(s) and s[i].isspace():
            had_newline = False
            while i < len(s) and s[i].isspace():
                had_newline = had_newline or s[i] == "\n"
                i += 1
            cand_ws = ""
            while j < len(c) and c[j].isspace():
                cand_ws += c[j]
                j += 1
            if not cand_ws:
                return False  # 어절 공백 삭제
            if had_newline and "\n" not in cand_ws:
                return False  # 원문 단락 줄바꿈 삭제
            continue
        if j < len(c) and c[j].isspace():
            while j < len(c) and c[j].isspace():
                if c[j] != "\n":
                    return False  # 공백 삽입 (줄바꿈 추가만 허용)
                j += 1
            continue
        if i >= len(s) or j >= len(c) or s[i] != c[j]:
            return False
        i += 1
        j += 1
    return True


def count_midword_breaks(source_text, wrapped_text, halved_names=False):
    """줄 경계 중 원문의 어절 경계(word_break_offsets)와 일치하지 않는 곳의 수.

    공백을 제거한 누적 글자 수로 비교하므로 줄바꿈 과정에서 공백이
    소비/복원되어도 정확하다. 어절 안 활용 꼬리 앞('감개무량/해요'·'수고/했어')은 세지 않는다 — 좁은
    말풍선에서 끊어도 자연스러운 자리다. 그 자리는 count_tail_breaks가 센다. halved_names면 반으로 가를 수 있는 이름의
    한가운데(_name_middles)도 그런 자리로 친다.
    """
    word_break_positions = _natural_break_offsets(source_text or "")
    if halved_names:
        word_break_positions = word_break_positions | _name_middles(source_text or "")
    breaks = 0
    cum = 0
    lines = [line for line in (wrapped_text or "").split('\n') if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(' ', ''))
        if cum not in word_break_positions:
            breaks += 1
    return breaks


def count_inside_breaks(source_text, wrapped_text):
    """줄 경계 가운데 어절 경계도, 끊어도 자연스러운 자리도, 낱말 안의 형태소 경계(phrase_rules.morph_seams)도 아닌 곳의 수 —
    형태소 한가운데를 끊은 줄바꿈. 공백을 뺀 누적 글자 수로 견준다."""
    source = source_text or ""
    allowed = set(_natural_break_offsets(source))
    allowed |= {sum(1 for ch in source[:at] if not ch.isspace()) for at in phrase_rules.morph_seams(source)}
    breaks = cum = 0
    lines = [line for line in (wrapped_text or "").split('\n') if line.strip()]
    for line in lines[:-1]:
        cum += len("".join(line.split()))
        breaks += cum not in allowed
    return breaks


def _line_tokens(wrapped_text):
    return [line.split() for line in (wrapped_text or "").split("\n") if line.strip()]


def _join_lines(rows):
    return "\n".join(" ".join(row) for row in rows if row)


def balanced_tail_wraps(source, wrapped):
    """이미 나뉜 한 어절의 한 음절 꼬리만 두 줄 안에서 고친다."""
    if ("\n" not in wrapped or not re.fullmatch(r"\S+(?: \S+)*", source)
            or any(not re.fullmatch(r"\S+(?: \S+)*", row) for row in wrapped.split("\n"))
            or not is_layout_equivalent(source, wrapped)):
        return ()
    rows = _line_tokens(wrapped)
    words, offset = {}, 0
    for word in source.split(" "):
        words[offset, offset + len(word)] = word
        offset += len(word)
    offset = 0
    for i, (left, right) in enumerate(zip(rows, rows[1:])):
        offset += sum(map(len, left))
        head, tail = left[-1], right[0]
        source_word = words.get((offset - len(head), offset + len(tail)))
        if source_word != head + tail or not re.fullmatch(r"[가-힣]{3,}", head):
            continue
        if not re.fullmatch(r"[가-힣][.!?…⋯‥！？”’」』]*", tail):
            continue
        before, after = left[:-1], right[1:]
        proposals = []
        if before:
            proposals.append((0, i, _join_lines(rows[:i] + [before, [source_word] + after] + rows[i + 2:])))
        if after:
            proposals.append((0, i, _join_lines(rows[:i] + [before + [source_word], after] + rows[i + 2:])))
        letters = len(head) + 1
        # 한 어절을 한 줄에 두지 못하면 양쪽을 최소 두 음절씩 둔다.
        for cut in sorted(range(2, letters - 1), key=lambda n: (abs(2 * n - letters), n)):
            proposals.append((1, i, _join_lines(rows[:i] +
                              [before + [source_word[:cut]], [source_word[cut:]] + after] + rows[i + 2:])))
        return tuple(item for item in dict.fromkeys(proposals)
                     if item[2] != wrapped and is_layout_equivalent(source, item[2]))
    return ()


# 말이 끊기는 부호 — 쉼표와 문장 끝 부호. 말을 끄는 부호(…~—)는 뒷말과 이어 읽는다
_PAUSE_MARKS = ",.!?！？"


def _pauses_after(word, following):
    """word 끝의 부호에서 말이 끊기는가 — 한글 뒤의 부호만 보고(숫자·약자는 뺀다), 첫소리를 되풀이하는 더듬기는 뒷말에 잇는다."""
    core = word.rstrip(_PAUSE_MARKS)
    if core == word or not core or not _is_hangul(core[-1]):
        return False
    return not (len(core) == 1 and following.startswith(core))


def pause_rewraps(source, wrapped_text):
    """부호로 말이 끊긴 뒤의 어절이 같은 줄에 이어지고 그 말이 다음 줄로 넘어간 자리마다, 부호 뒤의 어절들을 다음 줄로 내린
    (줄 번호, 배치) — 줄 수는 그대로다. 한 글자만 남는 줄은 첫 줄의 짧은 부름·감탄일 때만 만든다."""
    rows = _line_tokens(wrapped_text)
    out = []
    for i, row in enumerate(rows[:-1]):
        for at in range(len(row) - 1, 0, -1):
            if not _pauses_after(row[at - 1], row[at]):
                continue
            if _pauses_after(row[-1], rows[i + 1][0]):
                continue  # 내린 말도 부호로 끝나면 다음 줄에서 또 이어진다
            if i and sum(ch.isalnum() for word in row[:at] for ch in word) < 2:
                continue
            text = _join_lines(rows[:i] + [row[:at], row[at:] + rows[i + 1]] + rows[i + 2:])
            if is_layout_equivalent(source, text):  # 낱말 안에서 갈린 줄은 옮기지 않는다
                out.append((i, text))
            break
    return out


def whole_word_rewraps(source_text, wrapped_text):
    """낱말 가운데에서 바뀐 줄마다, 갈린 낱말을 통째로 한 줄에 둔 배치들 — 그 낱말이 앞줄이나 뒷줄을 다른 낱말과 같이 쓸
    때만이다. 앞 토막을 다음 줄로 내린 배치를 먼저, 뒤 토막을 앞줄로 올린 배치를 그다음에 낸다. 뒷말을 꾸미는 한 글자
    꼬리 앞에서 바뀐 줄도 갈린 낱말로 본다. 두 줄 넘게 걸친 낱말과 줄바꿈을 정해 둔 글은 건드리지 않는다."""
    source = source_text or ""
    if "\n" in source.strip():
        return []
    rows = _line_tokens(wrapped_text)
    natural = _natural_break_offsets(source) - _lone_tail_starts(source)
    out, at = [], 0
    for i in range(len(rows) - 1):
        at += sum(len(token) for token in rows[i])
        if at in natural:
            continue
        head, tail = rows[i][-1], rows[i + 1][0]
        before = at - len(head)
        after = at + len(tail)
        if not (before in natural or before == 0) or not (after in natural or i + 1 == len(rows) - 1 and len(rows[i + 1]) == 1):
            continue
        if len(rows[i]) > 1:
            moved = [list(row) for row in rows]
            moved[i] = moved[i][:-1]
            moved[i + 1] = [head + tail] + moved[i + 1][1:]
            out.append(_join_lines(moved))
        if len(rows[i]) > 1 or len(rows[i + 1]) > 1:
            moved = [list(row) for row in rows]
            moved[i] = moved[i][:-1] + [head + tail]
            moved[i + 1] = moved[i + 1][1:]
            out.append(_join_lines(moved))
    return [text for text in dict.fromkeys(out) if text != wrapped_text]


def join_predicate_end(source, wrapped):
    """부호를 빼면 한 음절인 용언 끝줄을 앞줄에 붙인다. 원래 띄어쓰기와 지정 개행은 지킨다."""
    head, _, tail = wrapped.rpartition("\n")
    if not head or "\n" in source or head[-1] in PHRASE_END_MARKS:
        return None
    if _letter_count(tail) != 1 or not _is_hangul(tail[0]):
        return None
    at = len(source) - len(tail)
    if at <= 0 or not source.endswith(tail) or not phrase_rules.is_predicate_end(source, at):
        return None
    return head + (" " if source[at - 1].isspace() else "") + tail


def subject_down_rewraps(source_text, wrapped_text):
    """주어가 줄 끝에 남고 그 주어를 받는 꾸밈절이 다음 줄로 넘어간 곳마다(phrase_rules.clause_subject_spots), 주어를 다음
    줄로 내린 배치들 — 주어가 앞줄을 다른 낱말과 같이 쓰고, 그 앞 낱말과 붙여 읽는 사이가 아닐 때만이다."""
    source = source_text or ""
    if "\n" in source.strip():
        return []
    spots = set(phrase_rules.clause_subject_spots(source.strip()))
    if not spots:
        return []
    rows = _line_tokens(wrapped_text)
    natural = _word_break_offsets(source)
    tight = phrase_rules.tight_spots(source)
    out, at = [], 0
    for i in range(len(rows) - 1):
        at += sum(len(token) for token in rows[i])
        subject = rows[i][-1]
        before = at - len(subject)
        if at not in spots or len(rows[i]) < 2 or before not in natural or tight.get(before, 0.0) > 0.0:
            continue
        moved = [list(row) for row in rows]
        moved[i] = moved[i][:-1]
        moved[i + 1] = [subject] + moved[i + 1]
        out.append(_join_lines(moved))
    return out


def word_break_offsets(source_text):
    """어절 경계 자리들 — 공백·줄바꿈 자리, 띄어쓰기 없이 문장 부호 뒤에 말이 이어진 자리('아⋯/그래'), 짧은 본용언에
    붙여 쓴 보조용언 앞('해/줘'), 되풀이한 말의 마디 사이. 공백을 뺀 누적 글자 수로 센다. 같은 글을 줄바꿈 후보마다 다시
    묻기 때문에 글마다 한 번만 셈한다."""
    return _word_break_offsets(source_text or "")


@lru_cache(maxsize=4096)
def _word_break_offsets(source_text):
    offsets = set(attached_seam_offsets(source_text))
    n = 0
    for ch in source_text:
        if ch in (' ', '\n'):
            offsets.add(n)
        else:
            n += 1
    offset = 0
    for paragraph in source_text.split("\n"):
        for end in (*_mark_break_ends(paragraph), *_repeat_seams(paragraph)):
            offsets.add(offset + len(paragraph[:end].replace(" ", "")))
        offset += len(paragraph.replace(" ", ""))
    return frozenset(offsets)


@lru_cache(maxsize=4096)
def attached_seam_offsets(source_text):
    """짧은 본용언에 붙여 쓴 보조용언 앞 자리들 — 낱말 안이지만 줄을 바꿀 수 있는 어절 경계로 다룬다. 공백을 뺀 누적 글자
    수. 그 자리에서 바꾼 줄은 피팅 스코어러가 따로 깎는다(text_fitting.ATTACHED_BREAK_PENALTY)."""
    return frozenset(phrase_rules.seam_spots(source_text or ""))


def count_tail_breaks(source_text, wrapped_text, halved_names=False):
    """줄 경계 가운데 어절 안 활용 꼬리 앞에서 끊은 곳의 수 ('감개무량/해요'는 1). halved_names면 반으로 가를 수 있는
    이름의 한가운데(_name_middles)에서 끊은 곳도 센다."""
    tails = _tail_start_offsets(source_text)
    if halved_names:
        tails = tails | _name_middles(source_text or "")
    if not tails:
        return 0
    breaks = 0
    cum = 0
    lines = [line for line in (wrapped_text or "").split('\n') if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(' ', ''))
        breaks += cum in tails
    return breaks


def _tail_start_offsets(source_text):
    """활용 꼬리가 시작하는 자리들 — 공백을 뺀 누적 글자 수 (count_midword_breaks와 같은 셈)."""
    return _cached_tail_starts(source_text or "")


@lru_cache(maxsize=4096)
def _cached_tail_starts(source_text):
    """활용 꼬리가 시작하는 자리들 — 어절 경계로 다루는 붙여 쓴 보조용언 앞은 뺀다."""
    return frozenset(begin for begin, _ in _tail_regions(source_text)) - attached_seam_offsets(source_text)


@lru_cache(maxsize=4096)
def _lone_tail_starts(source_text):
    """활용 꼬리가 한 글자뿐이고 띄어 쓴 말이 뒤따르는 자리들 ('느긋|한 하루')."""
    letters = "".join(source_text.split())
    words = {visible_len(source_text[:at]) for at, ch in enumerate(source_text) if ch == " "}
    return frozenset(at for at in _cached_tail_starts(source_text) if at + 1 in words and at + 1 < len(letters))


def count_lone_tail_breaks(source_text, wrapped_text):
    """뒷말을 꾸미는 한 글자 꼬리를 앞말에서 떼어 뒷말 앞에 붙인 줄 경계의 수."""
    tails = _lone_tail_starts(source_text or "")
    rows = [visible_len(line) for line in (wrapped_text or "").split("\n") if line.strip()]
    return sum(at in tails for at in accumulate(rows[:-1])) if tails else 0


@lru_cache(maxsize=4096)
def ji_offsets(source_text):
    """활용 꼬리가 시작하는 자리 가운데 '-아/어'에 붙은 '지다' 앞('귀여워|졌네')인 것들. 뒤 토막만으로는 뜻이 읽히지 않는다."""
    compact = "".join(ch for ch in source_text if not ch.isspace())
    return frozenset(at for at in _cached_tail_starts(source_text) if compact[at] in _AUX_JI_HEADS)


@lru_cache(maxsize=4096)
def _natural_break_offsets(source_text):
    """끊어도 어절 중간 끊김으로 치지 않는 자리들 — 어절 경계와 활용 꼬리 앞."""
    return _word_break_offsets(source_text) | _cached_tail_starts(source_text)


@lru_cache(maxsize=4096)
def _name_middles(source_text):
    """반으로 가를 수 있는 이름의 한가운데 자리들 (_name_regions) — 공백을 뺀 누적 글자 수."""
    return frozenset(middle for _, _, middle in _name_regions(source_text) if middle is not None)


@lru_cache(maxsize=4096)
def _tail_regions(source_text):
    """활용 꼬리가 차지하는 구간들 (시작, 끝) — 공백을 뺀 누적 글자 수. 글마다 한 번만 셈한다."""
    regions = []
    offset = 0
    for paragraph in source_text.split("\n"):
        nonspace_index = []
        count = 0
        for ch in paragraph:
            nonspace_index.append(count)
            if ch != ' ':
                count += 1
        for start, length in _verb_tail_clusters(paragraph).items():
            begin = offset + nonspace_index[start]
            regions.append((begin, begin + length))
        offset += count
    return tuple(regions)


def count_single_char_lines(text):
    """보이는 글자가 한 개뿐인 줄의 수 ('더', '게' 처럼 한 글자만 남은 줄)."""
    return sum(1 for line in (text or "").split("\n") if visible_len(line) == 1)


def count_lone_middle_lines(text):
    """첫 줄·끝줄을 뺀 가운데 줄 중 공백을 제외한 글자가 한 개뿐인 줄의 수."""
    lines = [line for line in (text or "").split("\n") if line.strip()]
    return sum(1 for line in lines[1:-1] if visible_len(line) == 1)


def worsens_line_breaks(source, base_text, candidate_text):
    """candidate가 base보다 단어 중간 줄바꿈·어미 앞 줄바꿈·한 글자 줄·이름 안 줄바꿈을 늘리는지.

    검수·통일이 만드는 줄바꿈 대안은 기존 식자 규칙(단어 중간 줄바꿈은 마지막 수단, 이름·지명은 끊지 않는다)을
    우회하면 안 되므로, 이 검사에 걸리는 대안은 쓰지 않는다.
    """
    return (count_midword_breaks(source, candidate_text) > count_midword_breaks(source, base_text)
            or count_unnatural_breaks(source, candidate_text) > count_unnatural_breaks(source, base_text)
            or count_single_char_lines(candidate_text) > count_single_char_lines(base_text)
            or count_name_breaks(source, candidate_text) > count_name_breaks(source, base_text))


def wrap_text_korean(text, font_path, font_size, style, max_width):
    lines = []
    for paragraph in text.split('\n'):
        tokens = wrap_tokens(paragraph.split())
        if not tokens:
            continue

        current_line = ""
        for joiner, word in tokens:
            candidate = word if not current_line else current_line + joiner + word
            if measure_line(candidate, font_path, font_size, style) <= max_width:
                current_line = candidate
                continue

            if current_line:
                lines.append(current_line)
                current_line = ""

            current_line = word

        if current_line:
            lines.append(current_line)

    return "\n".join(lines)


def _line_layout_penalty(line_text, line_width, max_width, target_ratio, is_last_line):
    stripped = line_text.strip()
    if not stripped:
        return 100.0

    width_ratio = line_width / max(max_width, 1)
    desired_ratio = 0.68 if is_last_line else target_ratio
    penalty = 0.0

    if width_ratio < desired_ratio:
        penalty += (desired_ratio - width_ratio) * 18.0
    else:
        penalty += (width_ratio - desired_ratio) * 7.0

    if stripped[0] in LINE_HEAD_FORBIDDEN:
        penalty += FORBIDDEN_LINE_PENALTY
    if stripped[-1] in LINE_TAIL_FORBIDDEN:
        penalty += FORBIDDEN_LINE_PENALTY
    if is_last_line and visible_len(stripped) <= 2:
        penalty += 5.0

    return penalty


# 줄 수를 정해 고르게 나눌 때 붙여 읽는 자리에서 끝나는 줄에 주는 벌점 (_line_layout_penalty와 같은 눈금 — 금칙 위반보다
# 조금 작게). 자리의 세기(0~1)를 곱한다
_TIGHT_LINE_PENALTY = 6.0


def wrap_text_balanced(text, font_path, font_size, style, max_width, target_lines):
    wrapped_paragraphs = []
    tight = tight_boundaries(text)
    paragraph_offset = 0

    for paragraph in text.split('\n'):
        tokens = wrap_tokens(paragraph.split())
        if not tokens:
            continue

        if len(tokens) <= 1 or target_lines <= 1:
            wrapped_paragraphs.append(wrap_text_korean(paragraph, font_path, font_size, style, max_width))
            continue

        line_count = min(target_lines, len(tokens))
        target_ratio = 0.86 if line_count <= 2 else 0.8
        token_count = len(tokens)
        widths = {}
        # 조각마다 그 뒤 자리 — 붙여 읽는 자리에서 끝나는 줄을 깎는다
        ends, count = [paragraph_offset], paragraph_offset
        for _, piece in tokens:
            count += len(piece.replace(" ", ""))
            ends.append(count)

        for start in range(token_count):
            line_text = ""
            for end in range(start, token_count):
                joiner, piece = tokens[end]
                line_text = piece if not line_text else line_text + joiner + piece
                widths[(start, end + 1)] = (line_text, measure_line(line_text, font_path, font_size, style))

        inf = float("inf")
        dp = [[inf] * (line_count + 1) for _ in range(token_count + 1)]
        prev = [[None] * (line_count + 1) for _ in range(token_count + 1)]
        dp[0][0] = 0.0

        for start in range(token_count):
            for used_lines in range(line_count):
                if dp[start][used_lines] == inf:
                    continue

                remaining_lines = line_count - used_lines
                max_end = token_count - (remaining_lines - 1)
                for end in range(start + 1, max_end + 1):
                    line_text, line_width = widths[(start, end)]
                    penalty = _line_layout_penalty(
                        line_text,
                        line_width,
                        max_width,
                        target_ratio,
                        used_lines == line_count - 1,
                    )
                    if end < token_count:
                        penalty += _TIGHT_LINE_PENALTY * tight.get(ends[end], 0.0)
                    total = dp[start][used_lines] + penalty
                    if total < dp[end][used_lines + 1]:
                        dp[end][used_lines + 1] = total
                        prev[end][used_lines + 1] = start

        if dp[token_count][line_count] == inf:
            wrapped_paragraphs.append(wrap_text_korean(paragraph, font_path, font_size, style, max_width))
            continue

        lines = []
        end = token_count
        used_lines = line_count
        while used_lines > 0:
            start = prev[end][used_lines]
            if start is None:
                break
            line_text, _ = widths[(start, end)]
            lines.append(line_text)
            end = start
            used_lines -= 1

        lines.reverse()
        wrapped_paragraphs.append("\n".join(lines) if lines else wrap_text_korean(paragraph, font_path, font_size, style, max_width))
        paragraph_offset = ends[-1]

    return "\n".join(wrapped_paragraphs)


def _make_balanced_wrap(target_lines):
    def _wrap(text, font_path, font_size, style, max_width):
        return wrap_text_balanced(text, font_path, font_size, style, max_width, target_lines)

    _wrap.__name__ = f"balanced_{target_lines}"
    return _wrap


def wrap_text(text, font_path, font_size, style, max_width):
    """공백으로 나뉜 어절을 채우고, 문장 부호 토큰의 연결 방식을 반영해 줄을 바꾼다."""
    lines = []
    for paragraph in text.split('\n'):
        tokens = wrap_tokens(re.findall(r'(·+|[!?]+|\S+)', paragraph))
        if not tokens:
            continue
        current_line = tokens[0][1]
        for joiner, word in tokens[1:]:
            if re.match(r'^(·+|[!?⋯]+)$', word):
                joiner = ""
            if measure_line(current_line + joiner + word, font_path, font_size, style) <= max_width:
                current_line += joiner + word
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)
    return "\n".join(lines)


# 강제 개행 시에도 직전 글자에 붙어 함께 움직여야 하는 기호들 (~~!! 등 연속 포함)
_TRAILING_STICKY = frozenset(")]}〉》」』】〕’”.。,，、!！?？…⋯‥·~〜‼⁉♪♬♡♥☆★―—–-:;")
# 다음 줄로 함께 딸려가면 읽기 편한 한국어 어미/조사 단위 (뒤에 한글이 아닌
# 문자(구두점·공백·끝)가 올 때만 한 덩어리로 묶는다 — '이야기'의 '이야' 오인 방지)
# 선어말+종결 조합·인용·감탄 계열 포함. '이지'(페이지·스테이지)·'이다'
# (사이다·보이다)처럼 일반 단어 끝과 오인되기 쉬운 항목은 제외.
# 긴 단위가 먼저 매칭되도록 길이 내림차순 정렬 (라고요 > 라고, 습니까 > 니까).
_KO_ENDING_UNITS = tuple(sorted({
    # 격식체/존댓말
    "십시오", "습니다", "입니다", "됩니다", "합니다", "습니까", "잖습니까",
    "답니다", "랍니다",
    # 의문/반문
    "인가", "인지", "건가", "건지", "는가", "은가", "느냐", "더냐", "거냐", "거니",
    "을까", "까요", "나요", "을래", "든가", "든지", "던가", "던지",
    "었냐", "았냐", "였냐", "겠냐", "었니", "았니", "였니", "겠니", "잖니", "잖냐",
    # 평서/감탄
    "이야", "이죠", "이네", "이군", "거야", "거지", "거든", "구나", "구만", "구먼",
    "는군", "더군", "로군", "로구나", "로구만", "는걸", "은걸", "을걸",
    "걸요", "는걸요", "은걸요", "을걸요", "군요", "네요",
    "었어", "았어", "였어", "겠어", "었지", "았지", "였지", "겠지",
    "었네", "았네", "였네", "겠네", "한다", "했다", "겠다", "단다", "란다",
    # 인용/전달
    "라고", "다고", "냐고", "자고", "라고요", "다고요", "냐고요", "자고요",
    "대요", "래요", "라니", "라며", "다며", "냐며", "자며", "다니", "냐니", "자니",
    "더라", "더라고", "더라구", "더라고요", "더라구요",
    "라더라", "다더라", "래더라", "대더라",
    # 연결/종결 공통
    "라면", "다면", "냐면", "자면", "면서", "니까", "라니까", "다니까", "냐니까",
    "자니까", "는데", "은데", "던데", "지만", "잖아", "잖아요",
    "세요", "어요", "아요", "여요", "예요", "에요", "해요", "가요", "게요",
    "니다", "시오", "지요", "는데요", "은데요", "던데요", "거든요",
    "면서요", "다면서", "다면서요", "을게", "을게요",
}, key=len, reverse=True))
_KO_ENDING_UNIT_SET = frozenset(_KO_ENDING_UNITS)


def _is_hangul(ch):
    return is_hangul_syllable(ch)


# ── 어절 안 활용 꼬리 ────────────────────────────────────────────────────────
# 단어 중간에서 끊어야 할 때 자연스러운 자리는 동사가 시작되는 곳이다:
# 체언 + '하다·되다·있다·없다'(수고/했어, 안녕/하세요, 재미/있어), '-아/어' 뒤
# 보조용언(귀여워/졌네, 구해/주셨다, 지워/버렸어, 해/봤어), 체언 + '이다'(스포츠맨/이구나). 그 자리부터 어절 끝까지를
# 한 덩어리로 묶어, 어미만 다음 줄로 넘어가는 줄바꿈('수고했/어!')을 막는다.
_LIGHT_VERB_SYLLABLES = frozenset("하한할함합해했되된될됨됩돼됐있없")
_AUX_VERB_HEADS = (
    "버리", "버린", "버릴", "버림", "버립", "버려", "버렸",
    "드리", "드린", "드릴", "드림", "드립", "드려", "드렸",
    "주", "준", "줄", "줌", "줍", "줘", "줬",
    "보", "본", "볼", "봄", "봅", "봐", "봤",
    "두", "둔", "둘", "둠", "둡", "둬", "뒀",
    "내", "낸", "낼", "냄", "냅", "냈",
)
# '지다'는 조사 '까지'(앞까지는)·'가지다'(가지고)·'마지막'과 헷갈리기 쉬워 따로 좁게 본다
_AUX_JI_HEADS = ("지", "진", "질", "짐", "져", "졌")
# '-아/어 가다·오다'(쫓아/가요, 들어/와요) — 꼬리가 한 글자면 조사 '가·와'(여자가·사과와)와 같아 두 글자 이상만
_AUX_GO_HEADS = ("가", "간", "갈", "감", "갑", "갔", "와", "왔", "온", "올", "옴", "옵")
# '-아/어'로 끝난 음절의 모음 (받침 없음): ㅏ ㅐ ㅓ ㅕ ㅘ ㅙ ㅝ — 먹어·구해·보여·귀여워
_A_EO_MEDIALS = frozenset((0, 1, 4, 6, 9, 10, 14))
# 이 음절들로만 된 어절은 감탄사로 보고 꼬리를 찾지 않는다 (아하하하·으헤헤)
_INTERJECTION_SYLLABLES = frozenset("아어오우으이에야와워하히헤호후흐크캬꺄푸악앗윽욱잇읏엣흑헉")
# 이보다 긴 꼬리는 끝의 어미 단위 앞까지만 묶는다 (좁은 말풍선에서 못 들어가는 덩어리 방지)
_VERB_TAIL_MAX_CHARS = 4
# 받침 있는 체언 + '이다' 활용 세 글자 이상('스포츠맨/이구나'·'사람/이냐고') — 좁은
# 말풍선에서 끊어도 자연스러운 자리. 두 글자 꼬리(이야·이다)와 ㅇ받침 뒤('고양이'·'꼬맹이'의 '이')는 '이'로 끝나는 낱말과
# 헷갈려 뺀다. '인·일'로 시작하는 꼬리(인데·인가·일까)는 그런 혼동이 없어 두 글자도 넣고 받침도 가리지 않는다
# (친구/인데·동생/인데)
_COPULA_TAILS = frozenset((
    "인데", "인데도", "인가", "인지", "인걸", "일까", "일걸", "일지",
    "이구나", "이구만", "이로구나", "이었어", "이었지", "이었다", "이었네", "이었군", "이었냐", "이었니", "이었는데",
    "이었으니", "이었어요", "이었지만", "이었잖아", "이었구나", "이라고", "이라서", "이라면", "이라니", "이라며",
    "이라니까", "이라고요", "이라든가", "이라든지", "이냐고", "이냐고요", "이니까", "이니까요", "이잖아", "이잖아요",
    "이에요", "입니다", "입니까", "이거든", "이거든요", "이더라", "이더라고", "이던데", "이겠지", "이겠어", "이겠네",
    "인가요", "인데요", "인걸요", "일걸요", "일까요", "일지도", "인지도",
))
_FINAL_NG = 21  # 받침 ㅇ의 번호


def _final_consonant(ch):
    """한글 음절의 받침 번호 (없거나 한글이 아니면 0)."""
    return (ord(ch) - 0xAC00) % 28 if _is_hangul(ch) else 0


def _ends_with_a_eo(ch):
    if not _is_hangul(ch):
        return False
    code = ord(ch) - 0xAC00
    return code % 28 == 0 and (code // 28) % 21 in _A_EO_MEDIALS


def _verb_tail_starts(word):
    """한글 어절 안에서 활용 꼬리가 시작할 수 있는 위치들 (앞에서부터)."""
    if len(word) < 2 or all(ch in _INTERJECTION_SYLLABLES for ch in word):
        return
    for k in range(1, len(word)):
        ch = word[k]
        if k >= 2 and ch in _LIGHT_VERB_SYLLABLES:
            if word[k + 1:k + 2] in _LIGHT_VERB_SYLLABLES:
                continue  # '투합하고'의 '합'처럼 체언 끝 글자 — 동사는 다음 글자부터
            if word[k - 1] == "당" and k >= 3:
                yield k - 1  # 습격/당하면
            yield k
        elif k >= 2 and ch == "시" and word[k + 1:k + 2] in ("키", "켜", "켰", "킨", "킬"):
            yield k  # 감동/시켰다
        elif k >= 2 and word[k:] in _COPULA_TAILS and (word[k] in "인일"
                                                         or _final_consonant(word[k - 1]) not in (0, _FINAL_NG)):
            yield k  # 스포츠맨/이구나 · 사람/인데
        elif _ends_with_a_eo(word[k - 1]) and (k >= 2 or word[0] in ("해", "돼")):
            if word[k:] not in _KO_ENDING_UNIT_SET and (  # '하지만'의 '지만'처럼 어미 자체인 꼬리는 제외
                    word.startswith(_AUX_VERB_HEADS, k)
                    or (word[k - 1] != "까" and word.startswith(_AUX_JI_HEADS, k))):
                yield k
            elif len(word) - k >= 2 and word.startswith(_AUX_GO_HEADS, k):
                yield k  # 쫓아/가요 — '가요'는 어미 목록에도 있지만 받침 없는 '-아/어' 뒤라 '가다'다


# ── 이름·지명 ────────────────────────────────────────────────────────────────
# 낱말 안을 끊지 않을 이름·지명의 글자 수 상한 — 이보다 긴 말은 묶지 않는다 (불가분 덩어리가 길수록 좁은 말풍선에서 글씨가
# 그만큼 작아진다)
_NAME_MAX_CHARS = 6
# 이 글자 수의 일본어 이름은 한가운데(두 글자씩)에서는 줄을 바꿔도 된다 — 통째로 두느라 글씨가 한참 작아질 때 가르는
# 자리다. 한자 두 자를 두 글자씩 옮겨 적은 꼴이 많아 그 자리에서는 읽히고, 다른 자리에서 끊으면 한 글자만 떨어져 나간다
_HALVED_NAME_CHARS = 4
# 일본어 이름을 옮겨 적는 음절 — 가운뎃소리는 ㅏㅑㅔㅗㅘㅛㅜㅠㅣ와 ㅅ·ㅆ·ㅈ·ㅉ·ㅊ 뒤의 ㅡ(스·쓰·즈·쯔·츠), 받침은 없거나 ㄴ·ㅅ.
# 그 밖의 음절이 든 이름(서양 이름·외래어)은 가운데가 뜻이 나뉘는 자리가 아니라 가르지 않는다
_KANA_MEDIALS = frozenset((0, 2, 5, 8, 9, 12, 13, 17, 20))
_KANA_U_INITIALS = frozenset((9, 10, 12, 13, 14))
_KANA_U_MEDIAL = 18
_KANA_FINALS = frozenset((0, 4, 19))


def _kana_syllable(ch):
    """일본어 이름을 옮겨 적는 음절인지."""
    if not _is_hangul(ch):
        return False
    code = ord(ch) - 0xAC00
    initial, medial, final = code // 588, (code % 588) // 28, code % 28
    return final in _KANA_FINALS and (medial in _KANA_MEDIALS
                                      or (medial == _KANA_U_MEDIAL and initial in _KANA_U_INITIALS))


def _halvable(name):
    """한가운데에서 줄을 바꿔도 되는 이름인지 — _HALVED_NAME_CHARS자이고 모두 일본어 이름을 옮겨 적는 음절."""
    return len(name) == _HALVED_NAME_CHARS and all(_kana_syllable(ch) for ch in name)


@lru_cache(maxsize=4096)
def _name_spans(paragraph):
    """문단에서 낱말 안을 끊지 않을 이름·지명 구간들 ((시작, 끝), 오름차순) — 분석기가 찾은 구간(phrase_rules.name_spans)
    가운데 두 글자 이상 _NAME_MAX_CHARS자 이하이고, 앞 글자의 모음을 끌어 잇는 글자가 없는 것. 그런 글자가 있는 말은
    사전에 없어서 이름처럼 잡힌 비명·웃음이다."""
    return tuple(
        (start, end) for start, end in phrase_rules.name_spans(paragraph)
        if 2 <= end - start <= _NAME_MAX_CHARS
        and not any(_prolongs(a, b) for a, b in zip(paragraph[start:end], paragraph[start + 1:end]))
    )


@lru_cache(maxsize=4096)
def _name_regions(source_text):
    """이름·지명이 차지하는 구간들 (시작, 끝, 반으로 가를 수 있는 자리 또는 None) — 공백을 뺀 누적 글자 수. 글마다 한
    번만 셈한다."""
    regions = []
    offset = 0
    for paragraph in source_text.split("\n"):
        nonspace_index = []
        count = 0
        for ch in paragraph:
            nonspace_index.append(count)
            if ch != ' ':
                count += 1
        for start, end in _name_spans(paragraph):
            begin = offset + nonspace_index[start]
            middle = begin + _HALVED_NAME_CHARS // 2 if _halvable(paragraph[start:end]) else None
            regions.append((begin, begin + end - start, middle))
        offset += count
    return tuple(regions)


def has_names(source_text):
    """글에 낱말 안을 끊지 않을 이름·지명이 있는지."""
    return bool(_name_regions(source_text or ""))


def has_halvable_names(source_text):
    """글에 반으로 가를 수 있는 이름(_halvable)이 있는지."""
    return bool(_name_middles(source_text or ""))


def _name_break_counts(source_text, wrapped_text):
    """이름·지명 안에서 끊긴 줄 경계 수 (반으로 가른 자리 말고 끊긴 곳, 반으로 가른 곳) — 위치는 count_midword_breaks와 같이
    공백을 뺀 누적 글자 수로 비교한다."""
    regions = _name_regions(source_text or "")
    if not regions:
        return 0, 0
    cut = halved = 0
    cum = 0
    lines = [line for line in (wrapped_text or "").split('\n') if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(' ', ''))
        for begin, end, middle in regions:
            if begin < cum < end:
                halved += cum == middle
                cut += cum != middle
                break
    return cut, halved


def count_name_breaks(source_text, wrapped_text):
    """이름·지명 안에서 끊긴 줄 경계 수 — 일본어 네 글자 이름을 반으로 가른 자리(_halvable)는 세지 않는다."""
    return _name_break_counts(source_text, wrapped_text)[0]


def count_name_halvings(source_text, wrapped_text):
    """이름을 반으로 가른 줄 경계 수 (_halvable)."""
    return _name_break_counts(source_text, wrapped_text)[1]


@lru_cache(maxsize=4096)
def _verb_tail_clusters(paragraph):
    """문단 안 활용 꼬리의 {시작 위치: 한 덩어리로 묶을 길이}. 이름·지명이나 한 명사의 한가운데('할아버지'의 '지')에서
    시작하는 것은 꼬리로 보지 않는다.
    문단마다 한 번만 셈해 같은 dict를 돌려주므로 받은 쪽은 고치지 않는다."""
    tails = {}
    names = _name_spans(paragraph)
    i, n = 0, len(paragraph)
    while i < n:
        if not _is_hangul(paragraph[i]):
            i += 1
            continue
        j = i
        while j < n and _is_hangul(paragraph[j]):
            j += 1
        word = paragraph[i:j]
        for start in _verb_tail_starts(word):
            if any(begin < i + start < end for begin, end in names) or phrase_rules.inside_noun(paragraph, i + start):
                continue
            tail = word[start:]
            if len(tail) <= _VERB_TAIL_MAX_CHARS:
                tails[i + start] = len(tail)
                break
            ending = next((u for u in _KO_ENDING_UNITS if tail.endswith(u) and len(u) < len(tail)), None)
            if ending and len(tail) - len(ending) <= _VERB_TAIL_MAX_CHARS:
                tails[i + start] = len(tail) - len(ending)  # 체포/하겠/습니다
                break
        i = j
    return tails


def count_unnatural_breaks(source_text, wrapped_text):
    """활용 꼬리 안(어미 앞 등)에서 끊긴 줄 경계 수 — '수고했/어!'는 1, '수고/했어!'는 0.

    위치는 count_midword_breaks와 같이 공백을 뺀 누적 글자 수로 비교한다.
    """
    regions = _tail_regions(source_text or "")
    if not regions:
        return 0
    breaks = 0
    cum = 0
    lines = [line for line in (wrapped_text or "").split('\n') if line.strip()]
    for line in lines[:-1]:
        cum += len(line.replace(' ', ''))
        breaks += any(begin < cum < end for begin, end in regions)
    return breaks


# 따옴표/괄호 쌍: 감싸인 스팬은 통째로 한 클러스터 (강제 개행에서 보호)
_BRACKET_PAIRS = {
    '「': '」', '『': '』', '【': '】', '〔': '〕', '〈': '〉', '《': '》',
    '(': ')', '(': ')', '[': ']', '[': ']', '{': '}',
    '"': '"', '“': '”', "'": "'", '‘': '’', '｢': '｣',
}
# 이보다 길면 묶지 않는다 (불가분 덩어리가 길수록 폰트가 그만큼 줄어들므로,
# 짧은 인용 명사만 보호하고 긴 인용문은 일반 규칙에 맡긴다)
_QUOTED_CLUSTER_MAX_CHARS = 8


# 한 수로 읽는 글자들 — 자릿수 쉼표와 소수점까지
_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")


@lru_cache(maxsize=4096)
def _paragraph_numbers(paragraph):
    """폭에 무관한 숫자 후보만 기억한다. 실제 맞춤은 매번 현재 글꼴과 폭에서 잰다."""
    return tuple(value for value in (m.group() for m in _NUMBER.finditer(paragraph)) if len(value) > 1)


def _wide_numbers(paragraph, font_path, font_size, style, max_width):
    """한 줄 폭보다 넓어 한 덩어리로 둘 수 없는 수들."""
    return frozenset(value for value in _paragraph_numbers(paragraph)
                     if measure_line(value, font_path, font_size, style) > max_width)


def _stretch_clusters(paragraph):
    """모음을 거듭 늘인 어절에서 같은 소리의 연속을 묶는다. 한 음절만 남는 앞뒤 조각도 붙인다."""
    lengths = {}
    for match in re.finditer(r"[가-힣]+", paragraph):
        word = match.group()
        links = {i for i in range(1, len(word))
                 if not _final_consonant(word[i - 1]) and _prolongs(word[i - 1], word[i])}
        if len(links) < 2:
            continue  # 한 번뿐인 모음 일치는 보통 낱말에서도 흔하다
        if min(links) == 2:  # 첫 늘임 앞에 한 음절
            links.add(1)
        if max(links) == len(word) - 2:  # 마지막 늘임 뒤에 한 음절
            links.add(len(word) - 1)
        cuts = [0, *(i for i in range(1, len(word)) if i not in links), len(word)]
        for start, end in zip(cuts, cuts[1:]):
            if end - start > 1:
                lengths[match.start() + start] = end - start
    return lengths


@lru_cache(maxsize=4096)
def _cached_wrap_clusters(paragraph, verb_tails, names=None, wide=frozenset()):
    """강제 개행 시에도 쪼개면 안 되는 최소 단위(클러스터)의 튜플로 분해합니다.

    - 활용 꼬리(수고/했어, 귀여워/졌네)와 거듭 늘인 소리의 같은 모음은 각각 한 덩어리
      (verb_tails=False면 묶지 않는다)
    - 한국어 어미 단위(인가/이야/라고/십시오 등)+뒤따르는 기호는 한 덩어리
    - 기호 연속(~~!! 등)은 직전 클러스터에 붙는다 (기호가 줄에 걸쳐 갈라지지 않게)
    - 여는 괄호는 다음 클러스터에 붙는다 (행말 금칙)
    - 수(1,000·3.5)는 한 덩어리 — 줄이 갈리면 다른 수로 읽힌다. 한 줄 폭보다 넓은 수(wide)는 글자마다 가른다
    - names가 "whole"이면 이름·지명(_name_spans)도 한 덩어리 — 그 안에서는 줄을 바꾸지 않는다. "halves"면
      반으로 가를 수 있는 이름(_halvable)만 반씩 두 덩어리로 둔다
    공백은 별도 토큰으로 남겨 어절 경계 정보를 보존한다.
    """
    # 피팅이 같은 문단을 폭·크기별로 수십 번 줄바꿈하므로 분해 결과를 재사용한다.
    n = len(paragraph)
    # 느슨한 후보는 긴 늘임이 한 줄에 도저히 안 들어갈 때를 위해 남긴다.
    tails = _verb_tail_clusters(paragraph) | _stretch_clusters(paragraph) if verb_tails else {}
    name_ends = dict(_name_spans(paragraph)) if names else {}
    abbreviation_ends = dict(abbreviation_spans(paragraph))
    units = []
    i = 0
    while i < n:
        ch = paragraph[i]
        if i in abbreviation_ends:
            end = abbreviation_ends[i]
            units.append(paragraph[i:end])
            i = end
            continue
        if ch == ' ':
            units.append(' ')
            i += 1
            continue
        if i in name_ends:
            end = name_ends[i]
            if names == "halves" and _halvable(paragraph[i:end]):
                middle = i + _HALVED_NAME_CHARS // 2
                units.extend((paragraph[i:middle], paragraph[middle:end]))
            else:
                units.append(paragraph[i:end])
            i = end
            continue
        if i in tails:
            units.append(paragraph[i:i + tails[i]])
            i += tails[i]
            continue
        number = _NUMBER.match(paragraph, i)
        if number:
            units.extend(list(number.group()) if number.group() in wide else [number.group()])
            i = number.end()
            continue
        matched = None
        if _is_hangul(ch):
            for unit in _KO_ENDING_UNITS:
                length = len(unit)
                if paragraph.startswith(unit, i) and (i + length >= n or not _is_hangul(paragraph[i + length])):
                    matched = unit
                    break
        if matched:
            units.append(matched)
            i += len(matched)
        else:
            units.append(ch)
            i += 1

    # 따옴표/괄호 쌍 묶기: 쌍으로 감싸인 짧은 스팬은 통째로 한 클러스터로
    # 만들어 줄바꿈이 인용구 내부를 가르지 않게 한다.
    paired = []
    i = 0
    while i < len(units):
        unit = units[i]
        closer = _BRACKET_PAIRS.get(unit) if len(unit) == 1 else None
        if closer:
            j = i + 1
            span_chars = 0
            found = -1
            while j < len(units):
                if units[j] == closer:
                    found = j
                    break
                span_chars += len(units[j].replace(' ', ''))
                if span_chars > _QUOTED_CLUSTER_MAX_CHARS:
                    break
                j += 1
            if found > 0:
                paired.append(''.join(units[i:found + 1]))
                i = found + 1
                continue
        paired.append(unit)
        i += 1
    units = paired

    clusters = []
    for unit in units:
        if unit != ' ' and all(c in _TRAILING_STICKY for c in unit) and clusters and clusters[-1] != ' ':
            clusters[-1] += unit  # 기호는 직전 글자에 글루
        elif clusters and clusters[-1] != ' ' and clusters[-1][-1] in LINE_TAIL_FORBIDDEN:
            clusters[-1] += unit  # 여는 괄호 뒤에 글루
        elif unit != ' ' and clusters and clusters[-1] != ' ' and all(c in _TRAILING_STICKY for c in clusters[-1]):
            clusters[-1] += unit  # 어절 첫머리의 기호는 뒤 글자에 글루 (기호만 남은 줄을 만들지 않는다)
        else:
            clusters.append(unit)
    return tuple(clusters)


def wrap_text_chars(text, font_path, font_size, style, max_width):
    """클러스터 단위 강제 줄바꿈 (금칙·기호 연속·어미 단위·활용 꼬리 보존).

    공백 단위 전략들은 긴 단어를 쪼개지 못해 그 단어가 폭에 들어갈 때까지
    폰트를 줄인다. 이 전략은 어디서든 줄을 바꾸는 탈출구 후보를 내되 쪼개면 안 되는
    단위는 클러스터로 묶는다. 단어 중간 줄바꿈은 마지막 수단이라 피팅 스코어러가
    한 곳마다 크게 깎고(text_fitting.MIDWORD_BREAK_PENALTY), 어절이 한 줄에 안 들어갈 때만 이긴다.
    """
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=True)


def wrap_text_chars_loose(text, font_path, font_size, style, max_width):
    """활용 꼬리를 묶지 않는 클러스터 단위 강제 줄바꿈.

    꼬리를 묶으면 좁은 말풍선에서 줄이 늘어 글씨가 작아질 때가 있어 후보로 함께 둔다.
    꼬리 안에서 끊은 줄바꿈은 스코어러가 한 번 더 깎아, 크기 이득이 클 때만 이긴다.
    """
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=False)


def wrap_text_chars_names(text, font_path, font_size, style, max_width):
    """wrap_text_chars와 같되 이름·지명 안에서는 줄을 바꾸지 않는다 — 이름이 한 줄에 안 들어가면 폭을 넘긴다."""
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=True, names="whole")


def wrap_text_chars_loose_names(text, font_path, font_size, style, max_width):
    """wrap_text_chars_loose와 같되 이름·지명 안에서는 줄을 바꾸지 않는다."""
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=False, names="whole")


def wrap_text_chars_halves(text, font_path, font_size, style, max_width):
    """wrap_text_chars_names와 같되 반으로 가를 수 있는 이름(_halvable)은 한가운데에서 줄을 바꿀 수 있다."""
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=True, names="halves")


def wrap_text_chars_loose_halves(text, font_path, font_size, style, max_width):
    """wrap_text_chars_loose_names와 같되 반으로 가를 수 있는 이름(_halvable)은 한가운데에서 줄을 바꿀 수 있다."""
    return _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails=False, names="halves")


def _wrap_by_clusters(text, font_path, font_size, style, max_width, verb_tails, names=None):
    lines = []
    for paragraph in text.split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        cur = []  # 줄 누적을 클러스터 리스트로 유지 (문자열이면 클러스터
                  # 내부 공백을 lookback이 잘라버린다)
        joined = ""  # 실측에만 쓰는 같은 줄의 누적 문자열
        wide = _wide_numbers(paragraph, font_path, font_size, style, max_width)
        for cluster in _cached_wrap_clusters(paragraph, verb_tails, names, wide):
            if cluster == ' ' and not cur:
                continue
            candidate = joined + cluster
            if not cur or measure_line(candidate.rstrip(), font_path, font_size, style) <= max_width:
                cur.append(cluster)
                joined = candidate
                continue
            text_now = joined
            stripped = text_now.rstrip()
            # 줄 끝에 공백을 단 채 넘어왔으면 cluster는 새 단어의 시작 — carry와
            # cluster 사이의 공백을 복원해야 단어 사이가 붙지 않는다.
            had_trailing_space = len(text_now) > len(stripped)
            carry = []
            # 공백 lookback: 줄 끝 3자 이내에 '클러스터 경계' 공백이 있으면
            # 단어 경계에서 끊는다 (클러스터 내부 공백은 후보가 아님)
            k = len(cur) - 1
            tail_chars = 0
            while k >= 0 and cur[k] != ' ':
                tail_chars += len(cur[k].replace(' ', ''))
                if tail_chars > 3:
                    break
                k -= 1
            if 1 <= k < len(cur) - 1 and cur[k] == ' ' and 1 <= tail_chars <= 3:
                carry = cur[k + 1:]
                line = ''.join(cur[:k]).rstrip()
            elif cluster[0] in LINE_HEAD_FORBIDDEN and len(cur) >= 2:
                # 안전망: 글루를 빠져나온 행두 금지 문자는 직전 클러스터와 함께 내린다
                carry = [cur[-1]]
                line = ''.join(cur[:-1]).rstrip()
            else:
                line = stripped
            if line:
                lines.append(line)
            sep = [' '] if (carry and had_trailing_space and cluster != ' ') else []
            cur = carry + sep + ([] if cluster == ' ' else [cluster])
            joined = ''.join(cur)
        tail = joined.strip()
        if tail:
            lines.append(tail)
    return "\n".join(lines)


def aggressive_wrap(text, font_path, font_size, style, max_width):
    """어절 경계(띄어쓰기·어절 안 문장 부호 뒤)에서만 끊으며 줄을 채운다 — 번역문에 정한 줄바꿈('\\n')에서는 늘 줄을 바꾼다.

    build_wrap_candidates가 항상 포함하는 후보이며, 크기 맞춤 단계에서 다른 전략과 함께 채점한다.
    """
    lines = []
    for paragraph in text.split('\n'):
        current = ""
        for joiner, word in wrap_tokens(paragraph.split(' ')):
            if not current:
                current = word
            elif measure_line(current + joiner + word, font_path, font_size, style) <= max_width:
                current += joiner + word
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
    return "\n".join(lines)


# ── 낱말 안의 형태소 경계에서 가르는 줄바꿈 ──────────────────────────────────
# 형태소 경계에서 가른 조각마다 있어야 하는 글자 수 — 한 글자만 떨어진 줄을 만들지 않는다
_SEAM_MIN_LETTERS = 2
_WORD_RUN = re.compile(r"\S+")


def _letter_count(text):
    return sum(1 for ch in text if ch.isalnum())


@lru_cache(maxsize=4096)
def _seam_units(paragraph):
    """문단을 줄을 바꿀 수 있는 덩어리로 나눈 ((앞 덩어리와 잇는 문자열, 조각들), ...).

    덩어리는 어절, 또는 어절을 어절 경계처럼 줄을 바꿀 수 있는 자리(문장 부호 뒤·붙여 쓴 보조용언 앞·여는 괄호 앞)에서 나눈
    토막이다 — 어절 사이는 ' ', 어절 안은 ''로 잇는다. 조각들은 덩어리를 형태소 경계(phrase_rules.morph_seams)에서 나눈
    것으로, 덩어리가 한 줄에 안 들어갈 때 가르는 자리다. 형태소 경계와 여는 괄호 앞은 앞뒤 조각의 글자가 모두
    _SEAM_MIN_LETTERS개 이상일 때만 쓴다."""
    seams = phrase_rules.morph_seams(paragraph)
    units = []
    abbreviation_ends = dict(abbreviation_spans(paragraph))
    covered = 0
    for match in _WORD_RUN.finditer(paragraph):
        word, start = match.group(), match.start()
        if start < covered:
            continue
        if start in abbreviation_ends:
            covered = abbreviation_ends[start]
            units.append((" ", (paragraph[start:covered],)))
            continue
        cuts = dict.fromkeys(_inner_breaks(word), True)  # 자리 → 어절 경계처럼 줄을 바꾸는 자리인지
        for at in (seam - start for seam in seams if start < seam < match.end()):
            if at in cuts:
                continue
            before = max((cut for cut in cuts if cut < at), default=0)
            after = min((cut for cut in cuts if cut > at), default=len(word))
            if min(_letter_count(word[before:at]), _letter_count(word[at:after])) >= _SEAM_MIN_LETTERS:
                cuts[at] = word[at] in LINE_TAIL_FORBIDDEN
        pieces, joiner, last = [], " ", 0
        for cut in sorted(cuts) + [len(word)]:
            pieces.append(word[last:cut])
            last = cut
            if cut == len(word) or cuts[cut]:
                units.append((joiner, tuple(pieces)))
                pieces, joiner = [], ""
    return tuple(units)


def wrap_text_seams(text, font_path, font_size, style, max_width, fresh=True):
    """어절 경계에서 줄을 채우고, 한 줄에 안 들어가는 덩어리만 낱말 안의 형태소 경계에서 가른다 (_seam_units).

    글자 단위 줄바꿈(wrap_text_chars)과 달리 폭이 모자란 자리 아무 데서나 끊지 않는다 — 가를 자리가 없는 덩어리(이름·지명도
    그렇다)는 통째로 한 줄에 둔다(폭을 넘을 수 있다). fresh면 갈라야 하는 덩어리를 새 줄에서 시작하고, 아니면 앞 줄의 남은
    자리부터 조각을 채운다. 새 줄에 통째로 들어가는 덩어리는 어느 쪽이든 가르지 않는다."""
    def fits(line):
        return measure_line(line, font_path, font_size, style) <= max_width

    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for joiner, pieces in _seam_units(paragraph):
            whole = "".join(pieces)
            if current and fits(current + joiner + whole):
                current += joiner + whole
                continue
            if current and (fresh or fits(whole)):
                lines.append(current)
                current = ""
            for k, piece in enumerate(pieces):
                if not current:
                    current = piece
                elif fits(current + (joiner if k == 0 else "") + piece):
                    current += (joiner if k == 0 else "") + piece
                else:
                    lines.append(current)
                    current = piece
        if current:
            lines.append(current)
    return "\n".join(lines)


# 뒷말을 꾸미는 한 글자 관형사 — 줄 끝에 홀로 남으면 뜻이 끊겨 읽힌다('두 / 분은'·'한 / 명'·'그 / 애')
DETERMINERS = ("한", "두", "세", "네", "몇", "첫", "이", "그", "저", "새", "헌", "각", "온", "딴", "옛")
_DETERMINER_LEAD = "…⋯.,!?~「『（(\"' "


def is_determiner(word):
    return word.lstrip(_DETERMINER_LEAD) in DETERMINERS


def wrap_keep_determiners(text, font_path, font_size, style, max_width):
    """어절 경계에서만 끊되, 줄 끝에 남을 한 글자 관형사는 다음 줄로 넘긴다."""
    lines = []
    for paragraph in text.split("\n"):
        current = []
        for token in wrap_tokens(paragraph.split(" ")):
            if current and measure_line(join_tokens(current + [token]), font_path, font_size, style) > max_width:
                carry = [current.pop()] if len(current) > 1 and is_determiner(current[-1][1]) else []
                lines.append(join_tokens(current))
                current = carry
            current.append(token)
        if current:
            lines.append(join_tokens(current))
    return "\n".join(lines)


# 붙여 읽는 말을 다음 줄로 넘길 때 한 번에 넘기는 어절 수의 상한
_CARRY_MAX_WORDS = 2


def wrap_keep_phrases(text, font_path, font_size, style, max_width):
    """어절 경계에서만 끊되, 줄 끝에 남을 말이 뒷말과 붙여 읽는 말이면 다음 줄로 넘긴다 — 넘길 만큼 세게 묶인 자리
    (tight_boundaries, phrase_rules.CARRY_MIN_WEIGHT) 앞의 말과 한 글자 관형사. 붙여 읽는 말은 _CARRY_MAX_WORDS어절까지 함께 넘기고, 넘긴 말과 뒷말이
    한 줄에 들어가지 않으면 넘기지 않는다."""
    tight = tight_boundaries(text)
    lines = []
    count = 0
    for paragraph in text.split("\n"):
        current = []  # (앞 조각과 잇는 문자열, 조각, 조각 앞 자리)
        for joiner, piece in wrap_tokens(paragraph.split(" ")):
            token = (joiner, piece, count)
            if current and measure_line(_join_placed(current + [token]), font_path, font_size, style) > max_width:
                carry, following = [], token
                while len(current) > 1 and len(carry) < _CARRY_MAX_WORDS and (
                        tight.get(following[2], 0.0) >= phrase_rules.CARRY_MIN_WEIGHT
                        or (not carry and is_determiner(current[-1][1]))):
                    following = current.pop()
                    carry.insert(0, following)
                if carry and measure_line(_join_placed(carry + [token]), font_path, font_size, style) > max_width:
                    current, carry = current + carry, []
                lines.append(_join_placed(current))
                current = carry
            current.append(token)
            count += len(piece.replace(" ", ""))
        if current:
            lines.append(_join_placed(current))
    return "\n".join(lines)


def _join_placed(placed):
    return join_tokens([(joiner, piece) for joiner, piece, _ in placed])


# 문장 부호로 끝난 어절 — 그 뒤에서 줄을 바꾼다
PHRASE_END_MARKS = phrase_rules.PHRASE_END_MARKS
# 띄어쓰기 없이 문장 부호 바로 뒤에 한글이 이어진 자리('아⋯그래'·'뭐?정말') — 띄어쓰기처럼 줄을 바꿀 수 있는 어절
# 경계로 본다. 어절 첫머리 부호('⋯그래') 뒤와 숫자 사이 부호('3.5배')는 아니다
_MARKS_CLASS = re.escape(PHRASE_END_MARKS)
_JOINED_AFTER_MARK = re.compile(rf"(?<=[^\s{_MARKS_CLASS}])[{_MARKS_CLASS}]+(?=[가-힣])")
# 말줄임표 뒤에 붙은 말이 통째로 이 조사·어미면 앞말에 딸려 읽히므로 경계가 아니다 ('철수⋯랑'·'그래서⋯요'). 물결·줄표
# 뒤는 늘여 부른 낱말의 한 박자('하~나~')라 조사로 보지 않는다
_HESITATION_MARKS = frozenset("…⋯.")
_TRAILING_PARTICLES = frozenset((
    "이", "가", "은", "는", "을", "를", "의", "에", "도", "만", "랑", "이랑", "과", "와", "로", "으로", "야", "이야",
    "요", "께", "한테", "에게", "에서", "까지", "부터", "처럼", "보다", "라도", "이라도", "나", "이나", "든", "이든",
    "라고", "이라고", "고", "지", "죠", "다", "냐", "니", "네", "게", "군", "구나",
))
_SILENT_INITIAL = 11  # 초성 ㅇ의 번호
# 낱말 가운데를 늘여 적는 부호 — 앞뒤 글자가 한 낱말이면('전—부'·'진~짜') 그 뒤는 낱말 안이다. 박자마다 늘인 말('하~나~')은
# 뒷말 끝에도 이 부호가 붙어 있어 가리지 않는다
_STRETCH_MARKS = frozenset("—~〜")


def _stretched_word(text, match, following):
    """부호(match)가 한 낱말의 가운데를 늘여 적은 것인지 — 부호를 뺀 앞뒤 한글이 한 형태소로 읽히거나, 부호 뒤가 말을 맺는 한
    글자뿐일 때다('어—이.')."""
    if not set(match.group()) <= _STRETCH_MARKS:
        return False
    if text[match.end() + len(following):match.end() + len(following) + 1] in _STRETCH_MARKS:
        return False
    if len(following) == 1 and not re.match(r"[^가-힣]*[가-힣]", text[match.end() + 1:]):
        return True
    before = re.search(r"[가-힣]+$", text[:match.start()])
    return bool(before) and phrase_rules.spans_one_morph(before.group() + following, len(before.group()))


# 늘여 부른 한 낱말의 끝 글자 — 부호 뒤에 한 글자만 있고 띄어쓰기가 없는 글
_STRETCHED_CALL = re.compile(r"[^\w\s]*[가-힣]+[—~〜]+[가-힣][^\w\s]*")


def is_stretched_call(text):
    """글 전체가 부호로 늘여 마지막 한 글자를 떼어 적은 낱말 하나인지('야—호!') — 그 부호 뒤에서는 줄을 바꾸지 않는다."""
    return bool(_STRETCHED_CALL.fullmatch((text or "").strip()))


def _mark_break_ends(text):
    """문장 부호 뒤 어절 경계가 시작하는 자리들 — 부호 뒤가 앞말에 딸린 조사·어미이거나, 앞 글자 소리를 끄는 한 글자('저⋯어'·
    '으~음')이거나, 부호가 한 낱말의 가운데를 늘여 적은 것이면 뺀다."""
    ends = []
    for match in _JOINED_AFTER_MARK.finditer(text):
        following = re.match(r"[가-힣]+", text[match.end():]).group()
        if following in _TRAILING_PARTICLES and set(match.group()) <= _HESITATION_MARKS:
            continue
        if len(following) == 1 and _prolongs(text[match.start() - 1], following):
            continue
        if _stretched_word(text, match, following):
            continue
        ends.append(match.end())
    return ends


def pause_offsets(source_text):
    """띄어쓰지 않은 문장 부호 뒤에 새 말이 시작하는 자리들 (그래⋯|하지만) — 공백을 뺀 누적 글자 수."""
    return {len("".join(source_text[:at].split())) for at in _mark_break_ends(source_text)
            if not phrase_rules.clings(source_text, at)}


# 두세 글자나 네 글자 말을 띄어 쓰지 않고 세 번 이상 되풀이한 낱말 — 되풀이 사이는 어절 경계처럼 줄을 바꿀 수 있다
_REPEATED = re.compile(r"([가-힣]{2,4}?)\1{2,}")


@lru_cache(maxsize=4096)
def _repeat_seams(text):
    """되풀이한 말의 둘째 마디부터 마디가 시작하는 자리(글자 번호)들. 한 글자를 되풀이한 소리는 뺀다."""
    return tuple(at for match in _REPEATED.finditer(text) if len(set(match.group(1))) > 1
                 for at in range(match.end(1), match.end(), len(match.group(1))))


def _prolongs(before, after):
    """after가 before의 모음을 소리만 끌어 잇는 글자인지 ('저'→'어'·'으'→'음')."""
    if not (_is_hangul(before) and _is_hangul(after)):
        return False
    a, b = ord(before) - 0xAC00, ord(after) - 0xAC00
    return b // 588 == _SILENT_INITIAL and (a % 588) // 28 == (b % 588) // 28


@lru_cache(maxsize=8192)
def _inner_breaks(word):
    """어절 안에서 줄을 바꿀 수 있는 자리들(글자 번호, 오름차순) — 문장 부호 뒤에 말이 이어진 자리, 붙여 쓴 보조용언 앞, 되풀이한
    말의 마디 사이."""
    return tuple(sorted({*_mark_break_ends(word), *phrase_rules.auxiliary_seams(word), *_repeat_seams(word)}))


@lru_cache(maxsize=8192)
def _piece_tuple(word, cuts):
    return tuple(word[a:b] for a, b in zip((0,) + cuts, cuts + (len(word),))) if cuts else (word,)


@lru_cache(maxsize=8192)
def _break_word_tokens(word, cuts):
    return tuple(("" if k else " ", piece) for k, piece in enumerate(_piece_tuple(word, cuts)))


def break_tokens(words):
    """어절들을 줄을 바꿀 수 있는 조각으로 나눈 (앞 조각과 잇는 문자열, 조각) 목록 — 어절 사이는 ' ', 어절 안의 줄 바꿀 수
    있는 자리(문장 부호 뒤·붙여 쓴 보조용언 앞)는 ''로 잇는다."""
    # 현재 어절의 실제 내부 경계가 같은 경우만 불변 토큰을 재사용한다. 호출자가 받는 목록은 새 목록이다.
    return list(chain.from_iterable(_break_word_tokens(word, _inner_breaks(word)) for word in words if word))


_NUMBER_ABBREVIATIONS = frozenset(("no.", "vol.", "ch.", "lv.", "ep.", "p.", "pp.", "fig.", "sec."))
_NAME_ABBREVIATIONS = frozenset(("Mr.", "Ms.", "Mrs.", "Dr.", "St."))
_ABBR_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*[a-zA-Z]?[,.!?;:)\]”’」』]*\Z")
_ABBR_NAME = re.compile(r"[A-Z][a-z]{0,11}[,.!?;:)\]”’」』]*\Z")
# 어림수를 쉼표로 이은 말 ('2, 3일') — 쉼표에서 줄이 갈리면 앞의 수만 따로 읽힌다. 뒤의 수에 세는 말이 붙은 것만 — 하나씩 세는
# 말('3, 2, 1!')은 쉼표에서 줄을 바꿔도 된다
_LISTED_NUMBER = re.compile(r"[0-9]{1,2},")
_LISTED_COUNT = re.compile(r"[0-9]{1,2}[가-힣]\S*")


@lru_cache(maxsize=4096)
def abbreviation_pair(left, right):
    """허용한 영문 약어와 그 번호·이름, 쉼표로 이은 두 어림수만 같은 줄에 둔다. 일반 문장의 점은 손대지 않는다."""
    if _LISTED_NUMBER.fullmatch(left):
        return _LISTED_COUNT.fullmatch(right) is not None
    if left != "NO." and left.lower() in _NUMBER_ABBREVIATIONS:
        return _ABBR_NUMBER.fullmatch(right) is not None
    if left in _NAME_ABBREVIATIONS:
        return _ABBR_NAME.fullmatch(right) is not None
    return left in ("vs.", "Vs.") and (_ABBR_NAME.fullmatch(right) is not None
                                        or _ABBR_NUMBER.fullmatch(right) is not None)


@lru_cache(maxsize=4096)
def abbreviation_spans(paragraph):
    """명시 개행을 넘지 않는 원문 위치의 (시작, 끝)만 보존한다."""
    if "." not in paragraph and "," not in paragraph:
        return ()
    words = list(re.finditer(r"\S+", paragraph))
    return tuple((x.start(), y.end()) for x, y in zip(words, words[1:])
                 if paragraph[x.end():y.start()] == " " and abbreviation_pair(x.group(), y.group()))


@lru_cache(maxsize=4096)
def _abbreviation_cut_points(source):
    points = set()
    offset = 0
    for paragraph in source.split("\n"):
        for start, end in abbreviation_spans(paragraph):
            cut = paragraph.index(" ", start, end)
            points.add(offset + len(paragraph[:cut].replace(" ", "")))
        offset += len(paragraph.replace(" ", ""))
    return frozenset(points)


def adds_abbreviation_break(source, before, after):
    # 기존 보정에서 없던 약어 분리 위치를 새로 만들지 않는다.
    points = _abbreviation_cut_points(source or "")
    if not points or before == after:
        return False

    def cuts(text):
        offset = 0
        active = set()
        for line in (text or "").split("\n")[:-1]:
            offset += len(line.replace(" ", ""))
            if offset in points:
                active.add(offset)
        return active

    return bool(cuts(after) - cuts(before))


def wrap_tokens(words):
    """기존 어절 토큰의 렌더용 보기에서만 약어 쌍을 하나로 묶는다."""
    words = tuple(words)
    tokens = []
    i = 0
    while i < len(words):
        word = words[i]
        if i + 1 < len(words) and abbreviation_pair(word, words[i + 1]):
            tokens.append((" ", word + " " + words[i + 1]))
            i += 2
            continue
        if word:
            tokens.extend(_break_word_tokens(word, _inner_breaks(word)))
        i += 1
    return tokens


def join_tokens(tokens):
    """break_tokens 조각들을 한 줄로 잇는다."""
    return tokens[0][1] + "".join(joiner + piece for joiner, piece in tokens[1:])


def wrap_text_phrases(text, font_path, font_size, style, max_width):
    """문장 부호로 끝난 조각 뒤에서 줄을 바꾸고, 그 사이는 어절 경계에서 채워 끊는다."""
    phrases = []
    for paragraph in text.split("\n"):
        current = []
        for token in wrap_tokens(paragraph.split()):
            current.append(token)
            if token[1][-1] in PHRASE_END_MARKS:
                phrases.append(join_tokens(current))
                current = []
        if current:
            phrases.append(join_tokens(current))
    return "\n".join(wrap_text_korean(phrase, font_path, font_size, style, max_width) for phrase in phrases)


# 이름·지명을 다루는 방식마다의 글자 단위 전략 — "whole"은 이름 안에서 줄을 바꾸지 않고, "halves"는 반으로 가를 수 있는
# 이름(_halvable)만 한가운데에서 바꿀 수 있다. 그 밖은 이름을 따로 다루지 않는다
_CHAR_WRAPS = {
    "whole": (wrap_text_chars_names, wrap_text_chars_loose_names),
    "halves": (wrap_text_chars_halves, wrap_text_chars_loose_halves),
}


def build_wrap_candidates(text, bubble_ratio, names=None):
    """텍스트와 말풍선 모양에 맞는 줄바꿈 전략을 평가할 순서대로 돌려준다. names는 글자 단위 전략이 이름·지명을 다루는
    방식 (_CHAR_WRAPS)."""
    candidates = [
        wrap_text_korean,
        wrap_text,
        aggressive_wrap,
        wrap_keep_determiners,
        # 글자 단위 전략은 어절 경계 전략 뒤에 둔다. 일반 크기 탐색은 점수가 더 클 때만 교체하므로
        # 같은 폭 비율의 동점에서는 앞서 평가한 전략을 유지한다. 고정 크기 재줄바꿈은 별도로 텍스트 사전순을 쓴다.
        *_CHAR_WRAPS.get(names, (wrap_text_chars, wrap_text_chars_loose)),
    ]
    joined_after_mark = bool(_mark_break_ends(text))
    words = text.split()
    if joined_after_mark or any(left[-1] in PHRASE_END_MARKS and not abbreviation_pair(left, right)
                                for left, right in zip(words, words[1:])):
        candidates.insert(1, wrap_text_phrases)
    if carries_phrases(text):  # 붙여 읽는 말이 있는 글만
        candidates.insert(candidates.index(wrap_keep_determiners), wrap_keep_phrases)

    density = text_density(text)
    if (" " in text or joined_after_mark or attached_seam_offsets(text) or _repeat_seams(text)) \
            and bubble_ratio <= 1.0 and density >= 8:
        line_targets = [2]
        if density >= 14 or bubble_ratio <= 0.75:
            line_targets.append(3)
        if density >= 24 and bubble_ratio <= 0.58:
            line_targets.append(4)
        candidates = [_make_balanced_wrap(target_lines) for target_lines in line_targets] + candidates

    return candidates
