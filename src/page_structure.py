"""탐지·인식 결과를 페이지 단위 데이터(PageData)로 구조화.

- 같은 자리를 두 번 읽은 글자는 하나만 남김 (말풍선 안 글자끼리는 넓은 블록, 말풍선 안·밖 분류로 겹치면 말풍선 안 쪽 —
  말풍선 밖 쪽 탐지 점수가 훨씬 높고 닫힌 말풍선 속이 아니면 말풍선 밖 쪽)
- 글자 블록 → 말풍선 배정 (블록의 중심이 든 가장 작은 말풍선)
- 한 말풍선의 여러 블록은 읽는 순서로 합치고, 멀리 떨어진 블록과 말풍선 밖에 놓인 블록은
  말풍선 밖 글자로 살린다 (대사를 버리지 않는다). 본문 곁에 따로 쓴 작은 글(곁글)도 합치지 않고 따로 살린다
- 말풍선 안 글자 없이 말풍선 밖 글자만 품은 말풍선은 탐지 점수가 충분할 때만 그 글자를 말풍선 대사로 삼는다
- 말풍선 밖에 남은 글 가운데 탐지 점수가 낮은 한두 글자 조각과 판독이 미덥지 않은 짧은 가나 조각은 글로 치지 않는다
"""
import difflib
import os
import re
import unicodedata
from dataclasses import replace

import cv2
import numpy as np

from src import config
from src.bubble_shape import bubble_interior
from src.data_models import PageData, SpeechBubble, TranslationStatus
from src.utils import is_box_inside

# 한 말풍선 안 두 블록 사이가 글자 크기의 이 배수보다 멀면 합치지 않고 따로 살린다 —
# 탐지가 말풍선 두 개를 하나로 잡았을 때 서로 다른 대사를 한 덩어리로 식자하지 않도록.
MERGE_MAX_GAP_FONT_RATIO = 1.5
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
# 같은 자리를 두 번 읽은 판독이 이만큼 닮으면 같은 글로 본다 — 긴 글은 부호 하나쯤 다르게 읽힌다
SAME_READING_RATIO = 0.9
# 긴 글의 한 토막을 따로 다시 읽은 조각은 글자의 이 비율까지 달리 읽혀도 그 글의 일부로 본다 — 탁점·닮은 글자
MISREAD_PART_RATIO = 1 / 3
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


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _assign_bubble(text_box, bubbles):
    """글자 블록이 속할 말풍선 번호 — 블록의 중심이 안에 든 말풍선 중 가장 작은 것 (없으면 None).

    중심이 말풍선 상자 밖에 놓인 블록은 가까워도 그 말풍선의 글이 아니다 — 말풍선 옆에 쓰인 손글씨·효과음이
    대사에 섞이지 않게 한다. 말풍선마다 가장 가까운 글자를 고르면 OCR 필터로 비어버린 말풍선이 옆 말풍선의
    글자를 훔쳐가므로, 글자 쪽에서 자기 말풍선을 고른다.
    """
    cx, cy = _center(text_box)
    inside = [(_area(b), i) for i, b in enumerate(bubbles) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
    return min(inside)[1] if inside else None


def _box_gap(a, b):
    """두 박스 사이의 빈 거리 (겹치면 0)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def _proximity_groups(elements):
    """서로 가까운 블록끼리 묶은 무리들 (넓이가 큰 무리부터)."""
    parent = list(range(len(elements)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            limit = MERGE_MAX_GAP_FONT_RATIO * max(elements[i].font_size, elements[j].font_size, 1)
            if _box_gap(elements[i].text_box, elements[j].text_box) <= limit:
                parent[find(i)] = find(j)
    groups = {}
    for i, element in enumerate(elements):
        groups.setdefault(find(i), []).append(element)
    return sorted(groups.values(), key=lambda group: -sum(_area(e.text_box) for e in group))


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


def _reading_order(elements):
    """한 말풍선 안 블록의 읽는 순서: 윗줄부터, 같은 줄(세로 범위가 반 이상 겹침)은 오른쪽부터."""
    rows = []
    for element in sorted(elements, key=lambda e: e.text_box[1]):
        top, bottom = element.text_box[1], element.text_box[3]
        for row in rows:
            overlap = min(bottom, row["bottom"]) - max(top, row["top"])
            if overlap > 0.5 * min(bottom - top, row["bottom"] - row["top"]):
                row["items"].append(element)
                row["top"], row["bottom"] = min(top, row["top"]), max(bottom, row["bottom"])
                break
        else:
            rows.append({"top": top, "bottom": bottom, "items": [element]})
    ordered = []
    for row in sorted(rows, key=lambda r: r["top"]):
        ordered.extend(sorted(row["items"], key=lambda e: -e.text_box[2]))
    return ordered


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


def _overlap_of_smaller(a, b):
    """교집합 ÷ 두 박스 중 작은 쪽 넓이."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min(_area(a), _area(b))
    return ix * iy / smaller if smaller > 0 else 0.0


def _plain(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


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
    """a가 b의 한 토막을 몇 글자 달리 읽은 것인가 — 같은 길이의 토막과 다른 글자가 a의 MISREAD_PART_RATIO 이하."""
    return any(sum(x != y for x, y in zip(a, b[start:start + len(a)])) <= MISREAD_PART_RATIO * len(a)
               for start in range(len(b) - len(a) + 1))


def _rereads_part(part, whole):
    """part가 whole과 같은 자리를 다시 읽었고, 판독이 whole의 일부이거나 그 일부를 몇 글자 달리 읽은 것인가."""
    a, b = _letters(part.original_text), _letters(whole.original_text)
    if part is whole or not a or len(a) >= len(b):
        return False
    if a in b:
        return _reads_again(part, whole)
    return _overlap_of_smaller(part.text_box, whole.text_box) >= DUPLICATE_OVERLAP and _misread_part(a, b)


def drop_partial_rereads(page_texts, free_texts):
    """말풍선 밖 글 하나의 일부만 다시 읽은 조각들을 뺀 (말풍선 글, 말풍선 밖 글).

    조각은 말풍선 글이든 말풍선 밖 글이든 본다. 조각들의 글자를 그 글에서 차례로 지우고도 글자가 남을 때만 뺀다 —
    조각들이 그 글을 다 덮으면 그대로 둔다 (그때는 drop_duplicate_free_texts가 온 글 쪽을 버린다).
    """
    partial = []
    for whole in free_texts:
        parts = [text for text in list(page_texts) + list(free_texts) if _rereads_part(text, whole)]
        rest = _letters(whole.original_text)
        for part in sorted(parts, key=lambda element: -len(_letters(element.original_text))):
            rest = rest.replace(_letters(part.original_text), "", 1)
        if parts and rest:
            partial.extend(parts)
    if not partial:
        return page_texts, free_texts
    return ([text for text in page_texts if not any(text is part for part in partial)],
            [text for text in free_texts if not any(text is part for part in partial)])


def drop_duplicate_free_texts(page_texts, free_texts):
    """말풍선 안 글자, 또는 앞서 남긴 말풍선 밖 글자와 같은 자리·같은 판독의 말풍선 밖 글자를 버린다 (먼저 것을 남긴다).

    탐지기가 한 글자 덩어리를 두 분류로 다 잡으면 같은 대사를 두 번 식자한다. 분류가 달라
    박스 병합에서 합쳐지지 않으므로, 같은 자리를 다시 읽은 글(_reads_again)일 때만 중복으로 본다 —
    겹쳐도 다른 글자면 둘 다 살린다. 번역된 글은 짝이 번역되지
    않았으면 버리지 않는다 (대사집을 읽을 때도 이 규칙으로 옛 대사집의 중복을 뺀다 — serialization).
    """
    kept = []
    for free in free_texts:
        if any(_reads_again(free, other)
               and (free.translation_status != TranslationStatus.TRANSLATED
                    or other.translation_status == TranslationStatus.TRANSLATED)
               for other in list(page_texts) + kept):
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
        free_texts = drop_duplicate_free_texts(page_texts, free_texts)
        _add(stats, "duplicates", before - len(page_texts) - len(free_texts))

        by_bubble = {}
        for element in page_texts:
            index = _assign_bubble(element.text_box, page_bubbles)
            if index is None:
                free_texts.append(element)  # 말풍선 밖에 놓인 대사도 버리지 않는다
                _add(stats, "kept_as_freeform")
            else:
                by_bubble.setdefault(index, []).append(element)

        for index, bubble_box in enumerate(page_bubbles):
            members = by_bubble.get(index)
            if not members:
                # 말풍선 안 글자가 '말풍선 밖 글자'로 탐지된 경우 — 확신한 말풍선일 때만 끌어온다
                if page_scores is not None and page_scores[index] < PULL_MIN_BUBBLE_SCORE:
                    continue
                members = [ft for ft in free_texts if is_box_inside(ft.text_box, bubble_box)]
                if not members:
                    continue
                free_texts = [ft for ft in free_texts if not any(ft is m for m in members)]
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

        kept = [ft for ft in free_texts if not (_stray_fragment(ft) or _unsure_fragment(ft))]
        _add(stats, "stray_fragments", len(free_texts) - len(kept))
        free_texts = kept

        new_sizes = harmonize_freeform_sizes(
            [(ft.font_style, ft.font_size) for ft in free_texts],
            boxes=[ft.text_box for ft in free_texts],
        )
        for free_text, new_size in zip(free_texts, new_sizes):
            free_text.freeform_raw_size = free_text.font_size
            if new_size != free_text.font_size:
                free_text.font_size = new_size
        page_data.freeform_texts = free_texts
        batch_page_data.append(page_data)

    return batch_page_data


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
