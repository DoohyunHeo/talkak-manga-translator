"""탐지·인식 결과를 페이지 단위 데이터(PageData)로 구조화.

- 같은 자리를 두 번 읽은 글자는 하나만 남김 (말풍선 안 글자끼리는 넓은 블록, 말풍선 안·밖 분류로 겹치면 말풍선 안 쪽 —
  말풍선 밖 쪽 탐지 점수가 훨씬 높고 닫힌 말풍선 속이 아니면 말풍선 밖 쪽)
- 글자 블록 → 말풍선 배정 (블록의 중심이 든 가장 작은 말풍선)
- 한 말풍선의 여러 블록은 읽는 순서로 합치고, 멀리 떨어진 블록과 말풍선 밖에 놓인 블록은
  말풍선 밖 글자로 살린다 (대사를 버리지 않는다). 본문 곁에 따로 쓴 작은 글(곁글)도 합치지 않고 따로 살린다
- 말풍선 안 글자 없이 말풍선 밖 글자만 품은 말풍선은 탐지 점수가 충분할 때만 그 글자를 말풍선 대사로 삼는다
- 말풍선 밖에 남은 글 가운데 탐지 점수가 낮은 한두 글자 조각과 판독이 미덥지 않은 짧은 가나 조각은 글로 치지 않는다
- 대사 블록과 한 말풍선에 배정된 효과음 블록은 말풍선 밖 글자로도 탐지됐으면 대사와 합치지 않는다
"""
import difflib
import os
import re
from dataclasses import replace

import cv2
import numpy as np

from src import config
from src.bubble_shape import bubble_interior
from src.data_models import PageData, SpeechBubble, TranslationStatus
from src.list_rows import holds_list
from src.text_filters import exclusion_reason
from src.utils import is_box_inside, nfkc_without_whitespace as _nfkc_without_whitespace
from src.page_block_geometry import (
    area as _area, assign_bubble as _assign_bubble, box_gap as _box_gap,
    proximity_groups as _proximity_groups, reading_order as _reading_order, overlap_of_smaller as _overlap_of_smaller,
)

# 본문 곁의 작은 글(곁글) — 한 말풍선 안에서 본문 가까이에 따로 쓴 작은 글은 본문과 합치지 않고 따로 살린다. 합치면 번역이
# 본문과 뒤섞이고 본문 크기로 말풍선 한가운데에 함께 식자된다. 가장 넓은 블록(본문)에 견줘 글자 크기가 이 배 이하이고 부호를
# 뺀 글자가 ASIDE_MIN_CHARS자 이상인 블록을 곁글로 본다 — 말줄임 점·느낌표처럼 부호만 있는 블록과 한두 글자 조각(탐지기가
# 따로 잡은 본문의 한 귀퉁이나 작은 표시)은 글자 크기가 작게 재져도 본문에 둔다
ASIDE_MAX_SIZE_RATIO = 0.8
ASIDE_MIN_CHARS = 3
# 글자 크기(font_size ≈ 글자 높이×1.18)가 박스 짧은 변의 이 배수를 넘어야 측정 폭주로 본다 — 한 줄 제목은
# 짧은 변의 0.9배 안팎이고, 두 배로 잘못 잰 값은 1.8배쯤 된다
BLOWUP_BOX_RATIO = 1.25
# 말풍선 안·밖 두 분류로 같은 글자를 잡았다고 볼 겹침 (교집합 ÷ 작은 쪽 넓이)
DUPLICATE_OVERLAP = 0.6
# 두 상자가 이만큼(교집합 ÷ 합집합) 겹치면 판독이 달라도 같은 글자를 두 번 잡은 것으로 본다 — 한 자리에 두 글이 있을 수 없다.
# 흘려 쓴 외침은 탁점·작은 글자가 읽을 때마다 달라져 판독만으로는 같은 글인지 가릴 수 없다
SAME_BOX_OVERLAP = 0.75
# 같은 자리를 두 번 읽은 판독이 이만큼 닮으면 같은 글로 본다 — 긴 글은 부호 하나쯤 다르게 읽힌다
SAME_READING_RATIO = 0.9
# 긴 글의 한 토막을 따로 다시 읽은 조각은 글자의 이 비율까지 달리 읽혀도 그 글의 일부로 본다 — 탁점·닮은 글자
MISREAD_PART_RATIO = 1 / 3
# 말풍선 글을 몇 글자 달리 다시 읽은 말풍선 밖 글은 짧은 쪽이 이 글자 수 이상일 때만 같은 글로 본다
_MISREAD_MIN_LETTERS = 6
# 말풍선 안 글자 없이 말풍선 밖 글자만 품은 말풍선은 탐지 점수가 이 이상일 때만 그 글자를 말풍선 대사로 끌어온다 —
# 점수가 낮은 말풍선 상자는 테두리 없는 글·간판·제목 띠를 감싼 헛잡이가 많다
PULL_MIN_BUBBLE_SCORE = 0.5
# 같은 자리를 말풍선 안·밖 두 분류로 다 잡은 글자는 말풍선 안 쪽을 남기지만, 말풍선 밖 쪽 탐지 점수가 이만큼 넘게 높고 그 글자가
# 든 말풍선의 안쪽 흰 영역이 말풍선 상자 밖으로 이어지면(테두리로 닫힌 말풍선·상자가 아님) 말풍선 밖 글자로 본다 — 그림 위에 쓴
# 글·간판·테두리 없는 해설을 헛잡은 말풍선의 대사로 삼으면 글자 둘레의 그림까지 종이색으로 칠해진다. 테두리로 닫힌 말풍선·상자
# 속 글과 안쪽 흰 영역이 없는(먹칠·톤) 상자 속 글은 말풍선 대사로 다뤄야 테두리와 자리가 지켜지므로 그대로 두되, 탐지기가
# 말풍선 밖 글자로 봤다는 것은 적어 둔다 — 간판·화면 글·해설, 그림의 흰 자리에 놓인 큰 글씨의 한 조각이 대부분이라 식자가
# 굵기와 크기를 곁의 말풍선 밖 글과 맞춘다
FREE_TEXT_LEAD = 0.5
# 말풍선 밖에 남은 글 가운데 부호를 뺀 글자가 이 수 이하이고 탐지 점수가 설정의 문턱(config.STRAY_FRAGMENT_LEVELS)보다 낮은 조각은
# 글로 치지 않는다 — 그림의 선·작은 사람·효과음 조각·띄엄띄엄 쓴 장식 글의 낱자가 대부분이라, 번역하면 그림을 지우고 뜻 없는
# 글을 얹는다. 확신한 말풍선이 품은 조각은 말풍선 대사로 끌려간 뒤라 여기 오지 않는다
STRAY_FRAGMENT_MAX_CHARS = 2
_FRAGMENT_MARKS = re.compile(r"[\s・…、。！？!?\-ー―~〜「」『』()（）.,]")


# 판독이 미덥지 않다고 표시된 말풍선 밖 글(TextElement.unsure_reading)은 글자(가나·한자·영문·숫자)가 이 수 이하이고 모두 가나일
# 때 글로 치지 않는다 — 그림의 선·효과음, 간판·옷 무늬·긴 손글씨의 한 귀퉁이를 짧은 외침처럼 읽은 것이 대부분이라, 번역하면
# 그림을 지우고 엉뚱한 말을 얹는다. 한자가 들었거나 더 긴 판독은 확신이 낮아도 둔다
UNSURE_FRAGMENT_MAX_CHARS = 4
_KANA = re.compile("[%s-%s]" % (chr(0x3040), chr(0x30FF)))


def short_reading(text):
    """부호를 뺀 길이가 짧은 조각의 재판독 범위에 드는가."""
    return len(_FRAGMENT_MARKS.sub("", text or "")) <= UNSURE_FRAGMENT_MAX_CHARS


def _stray_fragment(element):
    """말풍선 밖 글이 글로 치지 않을 조각인지."""
    score = element.detection_score
    if score is None or score >= config.STRAY_FRAGMENT_LEVELS[config.ARTWORK_FILTER]:
        return False
    return len(_FRAGMENT_MARKS.sub("", element.original_text or "")) <= STRAY_FRAGMENT_MAX_CHARS


def _unsure_fragment(element):
    """말풍선 밖 글이 판독이 미덥지 않은 짧은 가나 조각인지."""
    if not element.unsure_reading:
        return False
    letters = [ch for ch in element.original_text or "" if ch.isalnum() or _KANA.match(ch)]
    return 0 < len(letters) <= UNSURE_FRAGMENT_MAX_CHARS and all(_KANA.match(ch) for ch in letters)


def _split_asides(elements):
    """한 말풍선의 가까운 블록 무리를 (본문으로 합칠 블록들, 따로 살릴 곁글들)로 나눈다 — 곁글은 가장 넓은 블록보다 글자
    크기가 ASIDE_MAX_SIZE_RATIO배 이하이고 부호를 뺀 글자가 ASIDE_MIN_CHARS자 이상인 블록."""
    if len(elements) < 2:
        return elements, []
    main = max(elements, key=lambda element: _area(element.text_box))
    limit = ASIDE_MAX_SIZE_RATIO * (main.font_size or 0)
    asides = [element for element in elements
              if element is not main and (element.font_size or 0) <= limit
              and len(_FRAGMENT_MARKS.sub("", element.original_text or "")) >= ASIDE_MIN_CHARS]
    return [element for element in elements if not any(element is aside for aside in asides)], asides


def _split_edge_notes(members, gray, bubble_box, dual):
    """말풍선 가장자리의 짧은 글을 방향과 거리, 중복 탐지 여부로 가려 밖글로 뗀다."""
    main = max(members, key=lambda m: _area(m.text_box))
    box = main.text_box
    interior = bubble_interior(gray, bubble_box, box)
    if interior is None:
        return members, []
    distance, left, top = interior

    def share(b):
        x, y, r, t = map(int, b[:4])
        region = distance[max(0, y - top):max(0, t - top), max(0, x - left):max(0, r - left)]
        return np.count_nonzero(region) / max(1, (r - x) * (t - y))

    if share(box) < 0.9:
        return members, []
    w, h = box[2] - box[0], box[3] - box[1]
    body, notes = [], []
    for part in members:
        b = part.text_box
        if (part is main or not short_reading(part.original_text) or not _letters(part.original_text)
                or _area(b) > 0.45 * _area(box) or share(b) > 0.65):
            body.append(part)
            continue
        pw, ph = b[2] - b[0], b[3] - b[1]
        across = (h >= 1.8 * w and pw >= ph) or (w >= 1.8 * h and ph >= pw)
        far = _box_gap(box, b) >= 0.75 * max(1, main.font_size)
        if across and (far or id(part) in dual) and not (_stray_fragment(part) or _unsure_fragment(part)):
            notes.append(part)
        else:
            body.append(part)
    return body, notes


def _split_sfx(members, dual):
    """(대사 블록들, 효과음 블록들) — 말풍선 밖 글자로도 탐지됐고(dual) 글자 짜임이 효과음인 블록을 가른다. 대사가 남지 않으면 가르지 않는다."""
    sfx = [m for m in members if id(m) in dual and exclusion_reason(m.original_text, False) == "효과음"]
    if len(sfx) == len(members):
        return members, []
    return [m for m in members if not any(m is s for s in sfx)], sfx


def _split_outside(members, surer_free, bubble_box):
    """(본문으로 둘 블록들, 말풍선 밖에 적힌 블록들) — 말풍선 밖 글자로 더 확신했고(surer_free) 말풍선 상자 밖으로 나간 블록을
    가른다. 본문이 남지 않으면 가르지 않는다."""
    outside = [m for m in members if id(m) in surer_free and not is_box_inside(m.text_box, bubble_box)]
    if len(outside) == len(members):
        return members, []
    return [m for m in members if not any(m is o for o in outside)], outside


def _merge_elements(elements):
    """블록들을 한 대사로 합친다 — 글씨체·크기·기울기는 가장 큰 블록을, 탐지 점수는 가장 높은 블록을 따른다."""
    if len(elements) == 1:
        return elements[0]
    ordered = _reading_order(elements)
    main = max(ordered, key=lambda e: _area(e.text_box))
    boxes = [e.text_box for e in ordered]
    ruby = list(dict.fromkeys(pair for e in ordered for pair in (e.furigana or [])))
    scores = [e.detection_score for e in ordered if e.detection_score is not None]
    return replace(
        main,
        text_box=[min(b[0] for b in boxes), min(b[1] for b in boxes),
                  max(b[2] for b in boxes), max(b[3] for b in boxes)],
        original_text=" ".join(e.original_text for e in ordered),
        furigana=ruby or None,
        detection_score=max(scores) if scores else None,
    )


def _add(stats, key, amount=1):
    stats[key] = stats.get(key, 0) + amount


def _plain(text):
    return _nfkc_without_whitespace(text)


def _same_reading(a, b):
    """두 판독이 같거나, 한쪽이 다른 쪽을 품거나, SAME_READING_RATIO 이상 닮았는지 (공백·전각 차이 무시)."""
    a, b = _plain(a), _plain(b)
    return bool(a) and bool(b) and (a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= SAME_READING_RATIO)


def _reads_part_of(part, whole):
    """부호를 뺀 글자만 놓고 part의 판독이 whole의 판독 안에 들어 있는지 — 같은 따옴표·줄임표를 판독마다 다른 부호로 읽는다."""
    part = "".join(ch for ch in _plain(part) if ch.isalnum())
    return bool(part) and part in "".join(ch for ch in _plain(whole) if ch.isalnum())


def _reads_again(text, other):
    """text가 other와 같은 자리를 다시 읽은 글인지 — 작은 쪽 넓이의 DUPLICATE_OVERLAP 이상 겹치고 판독이 같은 글(_same_reading)이거나
    부호만 달리 읽은 other의 일부(_reads_part_of)."""
    return (_overlap_of_smaller(text.text_box, other.text_box) >= DUPLICATE_OVERLAP
            and (_same_reading(text.original_text, other.original_text)
                 or _reads_part_of(text.original_text, other.original_text)))


def drop_repeated_texts(page_texts):
    """다른 블록과 같은 자리를 다시 읽은 말풍선 안 글자 블록을 버린다 (넓은 블록을 남긴다).

    탐지기가 여러 줄 대사의 한 줄을 따로 한 번 더 잡으면, 겹침이 작아 박스 병합에서 합쳐지지 않고 한 말풍선의
    블록을 합칠 때 그 줄이 두 번 들어간다. 겹쳐도 판독이 다른 글이면 둘 다 살린다.
    """
    kept = []
    for text in sorted(page_texts, key=lambda element: -_area(element.text_box)):
        if not any(_reads_again(text, other) for other in kept):
            kept.append(text)
    return [text for text in page_texts if any(text is other for other in kept)]


def _open_interior(gray, bubble_box, text_box):
    """말풍선의 안쪽 흰 영역이 말풍선 상자 밖으로 이어지는가 (안쪽 흰 영역을 찾지 못하면 False)."""
    interior = bubble_interior(gray, bubble_box, text_box)
    if interior is None:
        return False
    region = interior[0] > 0
    return bool(region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any())


def drop_outvoted_texts(page_texts, free_texts, bubbles, image_rgb):
    """말풍선 밖 글자로 볼 말풍선 안 글자 블록을 뺀 목록.

    같은 자리를 다시 읽은 말풍선 밖 글자(_reads_again)의 탐지 점수가 FREE_TEXT_LEAD 넘게 높고, 블록이 든 말풍선의 안쪽 흰
    영역이 말풍선 상자 밖으로 이어지는 블록을 뺀다 — 뺀 블록의 자리는 말풍선 밖 글자가 맡는다 (drop_duplicate_free_texts가
    그 글자를 남긴다). 말풍선 밖 글자 쪽 점수가 그만큼 높지만 닫힌 말풍선·상자 속이라 남기는 블록에는 그 점수를 적어 둔다
    (outside_score) — 자리는 말풍선 대사로 잡되 굵기와 크기는 말풍선 밖 글처럼 다루게.
    """
    gray = None
    kept = []
    for text in page_texts:
        rivals = [] if text.detection_score is None else [
            free.detection_score for free in free_texts
            if free.detection_score is not None and free.detection_score - text.detection_score > FREE_TEXT_LEAD
            and _reads_again(free, text)]
        index = _assign_bubble(text.text_box, bubbles) if rivals else None
        if index is not None:
            if gray is None:
                gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            if _open_interior(gray, bubbles[index], text.text_box):
                continue
            text.outside_score = round(float(max(rivals)), 3)
        kept.append(text)
    return kept


def _letters(text):
    """부호·공백을 뺀 글자."""
    return "".join(ch for ch in _plain(text) if ch.isalnum())


def _misread_part(a, b):
    """a가 b의 한 토막을 몇 글자 달리 읽은 것인가 — 달리 읽거나 빠뜨리거나 더 읽은 글자가 a의 MISREAD_PART_RATIO 이하."""
    costs = [0] * (len(b) + 1)          # b의 어느 자리에서 시작하고 끝나도 된다
    for i, mine in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(costs[j - 1] + (mine != other), costs[j] + 1, row[-1] + 1))
        costs = row
    return min(costs) <= MISREAD_PART_RATIO * len(a)


def _rereads_part(part, whole):
    """part가 whole과 같은 자리를 다시 읽었고, 판독이 whole의 일부이거나 그 일부를 몇 글자 달리 읽은 것인가."""
    a, b = _letters(part.original_text), _letters(whole.original_text)
    if part is whole or not a or len(a) >= len(b):
        return False
    if a in b:
        return _reads_again(part, whole)
    return _overlap_of_smaller(part.text_box, whole.text_box) >= DUPLICATE_OVERLAP and _misread_part(a, b)


def partial_rereads(page_texts, free_texts):
    """말풍선 밖 글 하나의 일부만 다시 읽은 조각과 그 글의 짝 [(조각, 온 글)].

    조각은 말풍선 글이든 말풍선 밖 글이든 본다. 조각들의 글자를 그 글에서 차례로 지우고도 글자가 남을 때만 짝으로 친다 —
    조각들이 그 글을 다 덮으면 치지 않는다 (그때는 drop_duplicate_free_texts가 온 글 쪽을 버린다).
    """
    pairs = []
    for whole in free_texts:
        parts = [text for text in list(page_texts) + list(free_texts) if _rereads_part(text, whole)]
        rest = _letters(whole.original_text)
        for part in sorted(parts, key=lambda element: -len(_letters(element.original_text))):
            rest = rest.replace(_letters(part.original_text), "", 1)
        if parts and rest:
            pairs.extend((part, whole) for part in parts)
    return pairs


def drop_partial_rereads(page_texts, free_texts):
    """말풍선 밖 글 하나의 일부만 다시 읽은 조각들(partial_rereads)을 뺀 (말풍선 글, 말풍선 밖 글)."""
    partial = [part for part, _ in partial_rereads(page_texts, free_texts)]
    if not partial:
        return page_texts, free_texts
    return ([text for text in page_texts if not any(text is part for part in partial)],
            [text for text in free_texts if not any(text is part for part in partial)])


def _misreads_again(free, text):
    """말풍선 밖 글 free가 말풍선 글 text와 같은 자리를 몇 글자 달리 읽은 것인가 — 짧은 쪽이 _MISREAD_MIN_LETTERS자 이상일 때만."""
    short, long = sorted((_letters(free.original_text), _letters(text.original_text)), key=len)
    return (len(short) >= _MISREAD_MIN_LETTERS
            and _overlap_of_smaller(free.text_box, text.text_box) >= DUPLICATE_OVERLAP and _misread_part(short, long))


def _same_box(text, other):
    """두 글의 상자가 거의 같은 자리인가 — 교집합 ÷ 합집합이 SAME_BOX_OVERLAP 이상."""
    a, b = text.text_box, other.text_box
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return shared > 0 and shared >= SAME_BOX_OVERLAP * (_area(a) + _area(b) - shared)


def carry_free_scores(page_texts, free_texts):
    """같은 자리를 말풍선 밖 글자로도 잡았고 그쪽 탐지 점수가 더 높으면, 말풍선 안 글자 블록이 그 점수와 점수로 매긴 표시
    (미덥지 않은 판독·흐린 한 글자)를 물려받는다. 물려받은 블록들의 id를 돌려준다 (_split_outside가 쓴다).

    두 분류로 잡은 글자는 말풍선 안 쪽만 남긴다 (drop_duplicate_free_texts). 남긴 쪽이 문턱을 겨우 넘은 상자여도 다른 분류로는
    글자라고 확신한 것이라, 낮은 점수를 그대로 두면 말풍선을 찾지 못해 말풍선 밖으로 나온 짧은 글이 그림 조각으로 버려진다.
    """
    carried = set()
    for text in page_texts:
        if text.detection_score is None:
            continue
        surer = [free for free in free_texts if (free.detection_score or 0.0) > text.detection_score
                 and (_reads_again(free, text) or _same_box(free, text))]
        if surer:
            best = max(surer, key=lambda free: free.detection_score)
            text.detection_score = best.detection_score
            text.unsure_reading, text.faint_kana = best.unsure_reading, best.faint_kana
            carried.add(id(text))
    return carried


def drop_duplicate_free_texts(page_texts, free_texts):
    """말풍선 안 글자, 또는 앞서 남긴 말풍선 밖 글자와 같은 자리·같은 판독의 말풍선 밖 글자를 버린다 (먼저 것을 남긴다).

    탐지기가 한 글자 덩어리를 두 분류로 다 잡으면 같은 대사를 두 번 식자한다. 분류가 달라
    박스 병합에서 합쳐지지 않으므로, 같은 자리를 다시 읽은 글(_reads_again)이거나 상자가 거의 같은 글(_same_box)일 때만
    중복으로 본다 — 겹쳐도 다른 글자면 둘 다 살린다. 번역된 글은 짝이 번역되지
    않았으면 버리지 않는다 — 짝의 번역을 사용자가 비운 것이면 그 자리는 원문을 그대로 둘 자리라 버린다. 사용자가 손댄 글은
    버리지 않는다 (대사집을 읽을 때도 이 규칙으로 대사집의 중복을 뺀다 — serialization).
    """
    kept = []
    for free in free_texts:
        if not free.user_edited and any(
                (_reads_again(free, other) or _same_box(free, other) or (i < len(page_texts) and _misreads_again(free, other)))
                and (free.translation_status != TranslationStatus.TRANSLATED
                     or other.translation_status == TranslationStatus.TRANSLATED or other.user_emptied)
                for i, other in enumerate(list(page_texts) + kept)):
            continue
        kept.append(free)
    return kept


def structure_page_data(batch_paths, batch_images_rgb, all_bubbles_by_page, processed_text_elements,
                        stats=None, bubble_scores_by_page=None):
    """탐지·판독한 글자들을 페이지별 PageData로 구성한다.

    stats(dict)가 오면 한 말풍선으로 합친 블록 수(merged_blocks), 말풍선 밖 글자로 살린 블록 수(kept_as_freeform),
    글로 치지 않은 말풍선 밖 조각 수(stray_fragments)를 더한다. bubble_scores_by_page는 쪽별 말풍선의 탐지 점수(말풍선
    목록과 같은 순서)다.
    """
    stats = stats if stats is not None else {}
    batch_page_data = []
    for page_idx, path in enumerate(batch_paths):
        page_data = PageData(source_page=os.path.basename(path), image_rgb=batch_images_rgb[page_idx])
        page_data.label_boxes = [box for item in processed_text_elements if item["page_idx"] == page_idx
                                 for box in item.get("label_boxes", ())]
        page_data.panel_boxes = [box for item in processed_text_elements if item["page_idx"] == page_idx
                                 for box in item.get("panel_boxes", ())]
        page_bubbles = all_bubbles_by_page[page_idx]
        page_scores = bubble_scores_by_page[page_idx] if bubble_scores_by_page is not None else None
        page_texts = [
            item["element"] for item in processed_text_elements
            if item["page_idx"] == page_idx and item["class_name"] == "text"
        ]
        free_texts = [
            item["element"] for item in processed_text_elements
            if item["page_idx"] == page_idx and item["class_name"] == "free_text"
        ]
        before = len(page_texts) + len(free_texts)
        page_texts = drop_repeated_texts(page_texts)
        page_texts = drop_outvoted_texts(page_texts, free_texts, page_bubbles, batch_images_rgb[page_idx])
        page_texts, free_texts = drop_partial_rereads(page_texts, free_texts)
        surer_free = carry_free_scores(page_texts, free_texts)
        dual = {id(t) for t in page_texts if short_reading(t.original_text)
                and any(_reads_again(f, t) for f in free_texts)}
        free_texts = drop_duplicate_free_texts(page_texts, free_texts)
        _add(stats, "duplicates", before - len(page_texts) - len(free_texts))

        # 말줄임표 줄까지 넓힌 글은 넓히기 전 상자로 말풍선을 고른다 — 넓히면 중심이 옮겨 가 곁에 겹친 다른 말풍선에 들 수 있다
        seats = {id(item["element"]): item["measure_box"] for item in processed_text_elements
                 if item.get("measure_box") is not None}
        by_bubble = {}
        for element in page_texts:
            index = _assign_bubble(seats.get(id(element), element.text_box), page_bubbles)
            if index is None:
                free_texts.append(element)  # 말풍선 밖에 놓인 대사도 버리지 않는다
                _add(stats, "kept_as_freeform")
            else:
                by_bubble.setdefault(index, []).append(element)

        gray = None
        detached, titles = [], []
        for index, bubble_box in enumerate(page_bubbles):
            members = by_bubble.get(index)
            if not members:
                # 말풍선 안 글자가 '말풍선 밖 글자'로 탐지된 경우 — 확신한 말풍선일 때만 끌어온다
                if page_scores is not None and page_scores[index] < PULL_MIN_BUBBLE_SCORE:
                    continue
                members = [ft for ft in free_texts if not ft.line_box and is_box_inside(ft.text_box, bubble_box)]
                if not members:
                    continue
                free_texts = [ft for ft in free_texts if not any(ft is m for m in members)]
            elif holds_list(bubble_box, free_texts):
                titles.extend(members)  # 목록 창의 제목은 창 한가운데가 아니라 제자리에 놓는다
                continue
            if len(members) > 1:
                members, outside = _split_outside(members, surer_free, bubble_box)
                free_texts.extend(outside)  # 말풍선 테두리에 걸쳐 밖에 적은 말은 본문에 잇지 않고 제자리에 둔다
                _add(stats, "kept_as_freeform", len(outside))
            if len(members) > 1:
                members, sfx = _split_sfx(members, dual)
                free_texts.extend(sfx)  # 그림에 그린 효과음은 대사로 합치지 않는다
                _add(stats, "kept_as_freeform", len(sfx))
            if len(members) > 1 and any(short_reading(m.original_text) for m in members):
                if gray is None and batch_images_rgb[page_idx] is not None:
                    gray = cv2.cvtColor(batch_images_rgb[page_idx], cv2.COLOR_RGB2GRAY)
                members, separate = _split_edge_notes(members, gray, bubble_box, dual)
                detached.extend(separate)
                _add(stats, "kept_as_freeform", len(separate))
            groups = _proximity_groups(members)
            for extra in groups[1:]:
                free_texts.extend(extra)  # 멀리 떨어진 블록은 합치지 않고 따로 살린다
                _add(stats, "kept_as_freeform", len(extra))
            body, asides = _split_asides(groups[0])
            free_texts.extend(asides)  # 본문 곁의 작은 글도 따로 살린다
            _add(stats, "kept_as_freeform", len(asides))
            _add(stats, "asides", len(asides))
            _add(stats, "merged_blocks", len(body) - 1)

            page_data.speech_bubbles.append(SpeechBubble(
                bubble_box=bubble_box.tolist(),
                text_element=_merge_elements(body),
            ))

        free_texts.extend(detached)
        kept = [ft for ft in free_texts if not (_stray_fragment(ft) or _unsure_fragment(ft))]
        _add(stats, "stray_fragments", len(free_texts) - len(kept))
        free_texts = kept + titles

        new_sizes = harmonize_text_sizes(free_texts, lambda ft: ft.font_size)
        for free_text, new_size in zip(free_texts, new_sizes):
            free_text.freeform_raw_size = free_text.font_size
            if new_size != free_text.font_size:
                free_text.font_size = new_size
        page_data.freeform_texts = free_texts
        batch_page_data.append(page_data)

    return batch_page_data


def harmonize_text_sizes(texts, size_of):
    """말풍선 밖 글 목록의 크기(size_of(글))를 harmonize_freeform_sizes로 맞춘 새 크기 목록 — 한 줄에서 갈라 낸 조각들
    (TextElement.line_box)은 줄 상자를 가진 한 줄로 센다."""
    rows, row_of = [], []
    lines = {}
    for text in texts:
        # 독립 역할은 자기 크기를 유지하고, 다른 본문의 다수 크기 투표에도 넣지 않는다.
        if getattr(text, "split_size_aux", False) is True:
            row_of.append(None)
            continue
        line = tuple(text.line_box) if text.line_box else None
        if line is None or line not in lines:
            if line is not None:
                lines[line] = len(rows)
            row_of.append(len(rows))
            rows.append(text)
        else:
            row_of.append(lines[line])
    sizes = harmonize_freeform_sizes([(t.font_style, size_of(t)) for t in rows],
                                     boxes=[t.line_box or t.text_box for t in rows])
    return [size_of(text) if row is None else sizes[row] for text, row in zip(texts, row_of)]


def harmonize_freeform_sizes(style_size_pairs, boxes=None):
    """같은 페이지·같은 스타일의 프리텍스트 크기를 다수 클러스터에 맞춰 통일합니다.

    원본 만화의 모놀로그 컬럼들은 한 페이지에서 같은 크기로 식자되는데,
    크롭별 측정 잡음(±10%)과 드문 측정 폭주(흰 테두리 글자 등) 때문에
    번역본이 들쭉날쭉해진다.

    규칙 (스타일별, 4개 이상일 때만):
    - 크기를 정렬해 22% 간격 이내로 이어지는 클러스터를 만들고,
      최대 클러스터가 전체의 60% 이상이면 그 중앙값을 기준으로:
      · ±25% 안의 잔잡음 → 기준값으로 스냅
      · 기준의 1.5배 초과 → 측정 폭주로 보고 기준값으로 클램프. 단 boxes가 오면 자기 박스에 들어가는
        크기(짧은 변의 BLOWUP_BOX_RATIO배 이하)는 제목처럼 진짜 큰 글자로 보고 유지한다 — 작은 글자가
        많은 쪽에서 제목까지 작게 눌리지 않도록. 폭주한 측정값은 박스 안에 들어가지 않는다.
      · 기준의 0.75배 미만 → 의도된 작은 글씨(주석 등)로 보고 유지
    반환값: 입력 순서대로의 새 크기 목록.
    """
    new_sizes = [size for _, size in style_size_pairs]

    def fits_box(idx, size):
        if boxes is None:
            return False
        x1, y1, x2, y2 = boxes[idx][:4]
        return size <= BLOWUP_BOX_RATIO * min(x2 - x1, y2 - y1)

    by_style = {}
    for idx, (style, size) in enumerate(style_size_pairs):
        by_style.setdefault(style, []).append((idx, size))

    for style, members in by_style.items():
        if len(members) < 4:
            continue
        ordered = sorted(members, key=lambda m: m[1])
        clusters = [[ordered[0]]]
        for item in ordered[1:]:
            if item[1] <= clusters[-1][-1][1] * 1.22:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        largest = max(clusters, key=len)
        if len(largest) * 10 < len(members) * 6:  # 60% 미만이면 합의 없음
            continue
        center = int(round(float(np.median([s for _, s in largest]))))
        for idx, size in members:
            if abs(size - center) <= center * 0.25 or (size > center * 1.5 and not fits_box(idx, size)):
                new_sizes[idx] = center

    return new_sizes
