"""줄마다 다른 항목을 적은 말풍선 밖 글 — 원문에서 새 줄로 시작한 항목은 번역도 새 줄에서 시작하게 한다.

이름표와 값을 줄마다 적은 글("이름: … / 나이: …")과 회차 아래에 제목을 적은 글은 판독문과 번역문에 줄바꿈이 없어, 자유롭게
줄을 나누면 앞 항목의 값과 다음 항목의 이름표가 한 줄에 섞인다. 번역문의 항목 경계에 줄바꿈을 넣으면 식자는 그 자리에서 늘
줄을 바꾸고 항목 안에서는 자유롭게 나눈다. 원문의 줄(look["rows"], font_attributes.text_rows)로 확인된 경계에만 넣는다.
원문의 줄들이 왼쪽이나 오른쪽 끝을 맞춰 썼으면 그 쪽과 자리를 적어(look["item_edge"]) 번역도 그 끝에 맞춰 쓴다.
"""
import re
import unicodedata
from itertools import pairwise

import numpy as np

from src.font_attributes import color_row_looks

_COLON = re.compile(r"(?<!\d)[:：]|[:：](?!\d)")   # 시각(20:32)의 쌍점은 이름표가 아니다
_MAX_LABEL = 8            # 줄 첫머리에서 쌍점까지가 이 글자 수 안이어야 그 줄의 이름표
_CHAPTER = re.compile(r"\s*第\s*[0-9０-９一二三四五六七八九十百]+\s*[話回章幕訓夜]")
_CHAPTER_KO = re.compile(r"\s*제\s*\d+\s*(?:화|회|장|막|훈|야)(?=\s)")
_AFTER_CHAPTER = re.compile(r"\s*[/／|｜](?=\s)")   # 회차 뒤의 가름표는 회차 줄에 남긴다
_EDGE_DRIFT = 0.35        # 줄 끝이 모두 가운데 값에서 줄 높이의 이 배 안이면 그 끝에 맞춰 쓴 줄들
_CHAPTER_SLACK = 1.6      # 첫 줄의 길이(폭 ÷ 높이)가 회차 글자 수의 이 배 + 1 안이면 회차만 적은 줄


def _char_width(ch):
    return 1.0 if unicodedata.east_asian_width(ch) in "WF" else 0.55

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
char_width = _char_width


def _row_starts(source, rows):
    """원문 줄마다 첫 글자의 자리 — 글자 폭의 누적이 줄 폭의 누적과 가장 가까운 자리."""
    reach = np.cumsum([0.0, *(_char_width(ch) for ch in source)])
    widths = np.cumsum([0.0, *(row[2] - row[0] for row in rows)])
    return [int(np.argmin(np.abs(reach - reach[-1] * at / widths[-1]))) for at in widths[:-1]]

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
row_starts = _row_starts


def _label_cuts(source, translated, rows):
    """번역문에서 새 줄로 시작할 이름표의 자리들 — 원문과 번역문의 이름표 수가 다르면 빈 목록."""
    marks, shown = [m.start() for m in _COLON.finditer(source)], [m.start() for m in _COLON.finditer(translated)]
    if len(marks) < 2 or len(marks) != len(shown):
        return []
    starts, cuts = _row_starts(source, rows), []
    for (before, mark), (shown_before, shown_mark) in zip(pairwise(marks), pairwise(shown)):
        # 이 이름표가 든 원문 줄의 첫머리 — 폭으로 어림한 자리라 앞뒤 한 글자는 봐준다
        start = max((at for at in starts if at <= mark), default=0)
        if not (before < start and 0 < mark - start <= _MAX_LABEL):
            continue
        value = (start - before - 1) / max(1, mark - before - 1)
        gaps = [at for at in range(shown_before + 2, shown_mark) if translated[at - 1].isspace() and not translated[at].isspace()]
        letters = len("".join(translated[shown_before + 1:shown_mark].split()))
        if gaps and letters:
            cuts.append(min(gaps, key=lambda at: abs(len("".join(translated[shown_before + 1:at].split())) / letters - value)))
    return cuts


def _chapter_cut(source, translated, rows):
    """회차만 적은 첫 줄 아래에 제목을 적은 글이면 번역문에서 제목이 시작하는 자리, 아니면 빈 목록."""
    head, shown = _CHAPTER.match(source), _CHAPTER_KO.match(translated)
    if not head or not shown or not source[head.end():].strip():
        return []
    left, top, right, bottom = rows[0]
    if (right - left) / max(1, bottom - top) > _CHAPTER_SLACK * len("".join(head.group().split())) + 1:
        return []
    mark = _AFTER_CHAPTER.match(translated, shown.end())
    at = mark.end() if mark else shown.end()
    return [at + len(translated[at:]) - len(translated[at:].lstrip())]


def _shared_edge(rows):
    """원문의 줄들이 맞춰 쓴 끝 — ("left" | "right", x), 양 끝이 모두 맞거나 모두 어긋나면 None."""
    drift = _EDGE_DRIFT * float(np.median([bottom - top for _, top, _, bottom in rows]))
    edges = {}
    for side, column in (("left", 0), ("right", 2)):
        ends = np.array([row[column] for row in rows], dtype=float)
        middle = float(np.median(ends))
        if np.abs(ends - middle).max() <= drift:
            edges[side] = middle
    return next(iter(edges.items())) if len(edges) == 1 else None

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
shared_edge = _shared_edge


def split_item_lines(page_data):
    """줄마다 다른 항목을 적은 말풍선 밖 글의 번역문에 항목 경계마다 줄바꿈을 넣는다. page_data는 식자용 사본."""
    for element in page_data.freeform_texts:
        rows, source, text = (element.look or {}).get("rows"), element.original_text or "", element.translated_text or ""
        if not rows or "\n" in text.strip():
            continue
        cuts = sorted({*_label_cuts(source, text, rows), *_chapter_cut(source, text, rows)})
        if cuts:
            element.translated_text = "\n".join(text[a:b].strip() for a, b in pairwise([0, *cuts, len(text)]))
            looks = color_row_looks(page_data, element.look)
            if len(cuts) + 1 == len(looks):
                element.look = {**element.look, "item_looks": looks}
            edge = _shared_edge(rows)
            if edge:
                element.look = {**element.look, "item_edge": edge}
