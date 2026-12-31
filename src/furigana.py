"""대사 조각에서 후리가나(읽기용 작은 글자)를 찾아 '본문(읽기)' 쌍으로 읽는다.

글자 읽기 모델은 후리가나를 빼고 본문만 읽는다. 그런데 인명 한자는 읽는 법이 여럿이라
번역기가 흔한 읽기로 짐작하면 이름이 틀린다. 그래서 후리가나를 따로 읽어
번역 요청에 '읽기'로 함께 싣는다.

- 세로쓰기: 본문 열 오른쪽에 붙은 좁은 열 / 가로쓰기: 본문 줄 위에 붙은 좁은 줄
- 띠로 나눠 못 찾으면(배경 선까지 잉크로 잡혀 단이 뭉쳤거나, 읽기가 본문보다 훨씬 작거나, 방향을 거꾸로 본 글) 따로 떨어진
  작은 글자가 고르게 한 줄로 선 곳을 찾아 바로 옆 큰 글자와 짝짓는다 (_pairs_by_letters)
- 후리가나 덩어리마다 옆 본문 글자 칸을 골라 둘 다 읽는다 (조각 여러 개를 한꺼번에) — 좁고 작은 조각이라 조각을 제
  가로세로 비율대로 보는 모델(Supernova)로
- 읽기가 가나만이고 본문이 한자(또는 로마자 약어 — 약어 위 가타카나는 뜻풀이 말장난이 많다)일 때만 남긴다
  — 느낌표·말줄임표·테두리 선 같은 좁은 조각은 여기서 걸러진다
- 틀린 읽기는 없는 것보다 나쁘다 (번역기가 이름을 그대로 따라 적는다). 사전이 아는 읽기와 같으면 그대로 믿고, 다르면
  키운 조각을 CPT로 한 번 더 읽혀 두 판독의 소리가 같을 때만 남긴다
- 조각 전체를 읽는 모델(VL)은 본문과 읽기를 함께 읽는다. 띠를 못 찾은 읽기는 그 모델이 글자마다 또렷이 읽었을 때 싣고, 옆 단의
  가나를 읽기로 잘못 본 쌍은 그 모델의 읽기로 거른다 (_with_marked)
"""
import logging
import math
import re
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.glyph_metrics import band_score, ink_mask, refined_bands
from src.word_readings import KANJI, dictionary_reading, hiragana, loose_sound

logger = logging.getLogger(__name__)

_KANA_READING = re.compile(r"^[ぁ-ゖァ-ヺー]{1,12}$")
_BASE_TEXT = re.compile(f"^[{KANJI}]{{1,8}}$")
_BASE_KANA_TAIL = re.compile(f"(?<=[{KANJI}])[ぁ-ゖ]+$")
# 로마자 약어·숫자에 붙은 읽기 (약어 위 가타카나 뜻풀이) — 글자 수보다 읽기가 훨씬 길다
_LATIN_BASE = re.compile(r"^[A-Za-zＡ-Ｚａ-ｚ0-9０-９]{1,6}$")

_MAIN_BAND_RATIO = 0.7     # 본문 열(줄): 가장 굵은 열의 이 비율 이상
_RUBY_MAX_RATIO = 0.62     # 후리가나 열 굵기 상한 (본문 글자 크기 대비)
_RUBY_MIN_RATIO = 0.2
_RUBY_MAX_GAP = 0.45       # 본문 열과 후리가나 열 사이 틈 상한 (본문 글자 크기 대비)
_RUBY_SPLIT_GAP = 0.6      # 후리가나 글자 크기의 이만큼 비면 다른 낱말의 읽기
_RUBY_JOIN_GAP = 1.2       # 이보다 가까이 이어진 작은 조각은 앞 읽기의 나머지 (획이 가늘고 띄엄띄엄한 가나)
_BASE_REACH = 0.3          # 후리가나 덩어리 양 끝에서 본문 글자 칸을 고를 때 더 보는 폭 (본문 글자 크기 대비)
# 정사각형에 가까운 조각의 방향 — 굵은 띠 사이 틈(띠 굵기 대비)이 한 축은 줄 사이만큼(이상), 다른 축은 글자 사이만큼(미만)
_LINE_GAP_MIN = 0.25
_CHAR_GAP_MAX = 0.2
_MIN_CROP = 24
# 글자 조각으로 찾기 — 흰 바탕이나 흰 테두리로 둘레가 비어 있는 조각만 글자로 본다 (배경 선은 서로 이어지거나 붙어 있다)
_LETTER_MIN_SIDE = 4       # px
_LETTER_RING_INK = 0.12    # 조각 둘레 띠의 잉크 비율 상한
_ROW_MIN_SIZE = 6          # 읽기 글자 크기 하한 (px)
_ROW_MIN_CELLS = 3         # 한 줄로 볼 글자 칸 수
_ROW_SPREAD = 0.2          # 칸 가운데가 한 줄에서 벗어나는 폭 (글자 크기 대비 표준편차)
_ROW_GAP = 2.5             # 이어진 칸 사이 틈 상한 (글자 크기 대비)
_ROW_WORD_GAP = 1.2        # 보통 크기 읽기는 이만큼 비면 다른 낱말의 읽기
_ROW_SPARSE_RATIO = 0.3    # 본문의 이 배보다 작은 읽기는 글자 사이를 넓게 벌려 쓴다 — 낱말을 _ROW_WORD_GAP으로 나누지 않는다
_ROW_END_BLANK = 0.8       # 읽기의 위아래 끝은 이만큼 비어 있어야 한다 (글자 크기 대비)
_ROW_CUT_RATIO = 0.15      # 끝이 다른 잉크로 길게 이어진 읽기는 줄 폭이 본문의 이 배보다 좁을 때만 둔다 (큰 글자 옆 배경 선에 닿은 읽기)
_BASE_MISSED = 0.15        # 읽기 옆 본문 잉크가 읽기 길이의 이만큼 넘게 본문 상자 밖에 있으면 상자를 그 글자까지 넓힌다
_ROW_END_MORE = 1.5        # 끝에 붙은 잉크가 이 안에서 끝나면 떼인 글자로 보고 넣고, 더 길게 이어지면 읽기가 아니라 다른 글줄이다
_CELL_MIN_SIDE = 0.45      # 글자 칸의 긴 변 하한 (글자 크기 대비)
_CELL_MIN_PART = 0.35      # 칸 안 가장 큰 조각의 하한 (글자 크기 대비) — 이보다 작은 것만 있으면 점·부스러기
_CELL_MAX_PARTS = 5
_CELL_OWN_INK = 0.8        # 칸 상자 안 잉크 가운데 칸 조각의 몫 하한 — 배경 선이 지나가는 칸을 가린다
_SIDE_MIN_RATIO = 0.07     # 본문 대비 읽기 크기
_SIDE_MAX_RATIO = 0.55
_BASE_PART_GAP = 0.45      # 한 본문 단의 글자 조각(변과 방) 사이 빈틈 상한 (읽기 글자 크기 대비)
_SIDE_BASE_MIN = 1.6       # 본문 조각의 긴 변 하한 (읽기 글자 크기 대비)
_SECOND_READ_SCALE = 3     # 둘째 판독(CPT)에 넣기 전 읽기 조각을 키우는 배수 — 작은 가나가 정사각 입력에서 뭉개지지 않게
# 조각 전체를 읽은 판독에 표시된 읽기 — 모든 토큰을 이 확률보다 높게 골랐을 때만 혼자서도 믿는다. 가타카나나 로마자로 단 읽기는
# 소리가 아니라 뜻을 알려 주는 말이라 번역기가 짐작하지 못하고, 낮은 확률에서도 잘 틀리지 않는다
_MARKED_SURE = math.log(0.9)
_MARKED_GLOSS_SURE = math.log(0.6)
_MARKED_GLOSS = re.compile("^[ァ-ヺー・A-Za-zＡ-Ｚａ-ｚ]+$")
_MARKED_BASE = re.compile(f"(?:[{KANJI}]+|[A-Za-zＡ-Ｚａ-ｚ0-9０-９]+)$")
# 뜻풀이 읽기는 한자나 로마자로도 달린다. 작은 가나나 ん으로 시작하면 앞 글자에 달린 읽기가 잘려 붙은 것이다
_MARKED_READING = re.compile(f"^(?![ぁぃぅぇぉっゃゅょゎんァィゥェォッャュョヮンー・])[ぁ-ゖァ-ヺー・A-Za-zＡ-Ｚａ-ｚ{KANJI}]{{2,12}}$")

Box = Tuple[int, int, int, int]


def _runs(profile: np.ndarray, gap: float) -> List[Tuple[int, int]]:
    """잉크가 있는 구간들 — gap보다 짧은 빈칸은 이어 붙인다."""
    runs, start, last = [], None, None
    for i, value in enumerate(profile):
        if value <= 0:
            continue
        if start is None:
            start = i
        elif i - last - 1 >= gap:
            runs.append((start, last + 1))
            start = i
        last = i
    if start is not None:
        runs.append((start, last + 1))
    return runs


def _cells(profile: np.ndarray, em: float) -> List[Tuple[int, int]]:
    """본문 열의 글자 칸 — 빈칸으로 나뉜 조각을 한 글자 크기(em)까지 묶는다 (三처럼 획 사이가 빈 글자)."""
    cells = []
    for start, end in _runs(profile, 1):
        if cells and end - cells[-1][0] <= 1.15 * em:
            cells[-1] = (cells[-1][0], end)
        else:
            cells.append((start, end))
    return cells


def _pairs_along(ink: np.ndarray, ruby_after: bool) -> List[Tuple[Box, Box]]:
    """열(세로쓰기 기준) 방향으로 후리가나 덩어리와 옆 본문 글자 칸 쌍을 찾는다. 상자는 (x1, y1, x2, y2).

    ruby_after: 후리가나가 본문보다 뒤(오른쪽) 좌표에 있는지 — 세로쓰기 True, 가로쓰기를 뒤집어 넣으면 False.
    """
    h, _ = ink.shape
    profile = ink.sum(axis=0) / 255.0
    bands = refined_bands(profile, h)
    if len(bands) < 2:
        return []
    widest = max(end - start for start, end in bands)
    mains = [(s, e) for s, e in bands if e - s >= widest * _MAIN_BAND_RATIO]
    em = float(np.median([e - s for s, e in mains]))
    pairs = []
    for start, end in bands:
        width = end - start
        if not (_RUBY_MIN_RATIO * em <= width <= _RUBY_MAX_RATIO * em):
            continue
        if ruby_after:
            neighbours = [(s, e) for s, e in mains if e <= start and start - e <= _RUBY_MAX_GAP * em]
            base = max(neighbours, key=lambda band: band[1]) if neighbours else None
        else:
            neighbours = [(s, e) for s, e in mains if s >= end and s - end <= _RUBY_MAX_GAP * em]
            base = min(neighbours, key=lambda band: band[0]) if neighbours else None
        if base is None:
            continue
        cells = _cells(ink[:, base[0]:base[1]].sum(axis=1), em)
        groups = []  # [후리가나 위, 아래, 첫 칸, 끝 칸]
        for top, bottom in _runs(ink[:, start:end].sum(axis=1), _RUBY_SPLIT_GAP * width):
            reach = _BASE_REACH * em
            chosen = [i for i, (a, b) in enumerate(cells) if top - reach <= (a + b) / 2 <= bottom + reach]
            if groups and top - groups[-1][1] <= _RUBY_JOIN_GAP * width and (
                    not chosen or bottom - top < 0.5 * width):
                # 앞 읽기에 바짝 붙은 작은 조각·본문 칸이 없는 조각은 앞 읽기의 나머지 글자다
                groups[-1][1] = bottom
                if chosen:
                    groups[-1][3] = max(groups[-1][3], chosen[-1])
                continue
            if bottom - top < 0.5 * width:
                continue  # 점 하나 크기 — 후리가나가 아니다
            if not chosen:
                continue
            if groups and chosen[0] <= groups[-1][3] + 1:
                # 이어진 한자 낱말에 글자마다 따로 붙은 읽기는 한 낱말로 묶는다 — 가나 한두 자만 읽으면 틀리기 쉽다
                groups[-1] = [groups[-1][0], bottom, groups[-1][2], max(groups[-1][3], chosen[-1])]
            else:
                groups.append([top, bottom, chosen[0], chosen[-1]])
        for top, bottom, first, last in groups:
            pairs.append(((start, top, end, bottom), (base[0], cells[first][0], base[1], cells[last][1])))
    return pairs


def _letters(gray: np.ndarray):
    """둘레가 비어 있는 글자 조각 (x1, y1, x2, y2, 잉크 넓이) 목록과 잉크 누적합."""
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = ink.shape
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    near, far = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    letters = []
    for i in range(1, num):
        x, y, comp_w, comp_h, area = (int(v) for v in stats[i])
        side = max(comp_w, comp_h)
        if side < _LETTER_MIN_SIDE or area < _LETTER_MIN_SIDE:
            continue
        if (x <= 0 or y <= 0 or x + comp_w >= w or y + comp_h >= h) and side > 0.5 * max(h, w):
            continue  # 조각 가장자리에서 들어온 배경
        top, left = max(0, y - 3), max(0, x - 3)
        window = np.s_[top:y + comp_h + 3, left:x + comp_w + 3]
        shape = (labels[window] == i).astype(np.uint8)
        ring = (cv2.dilate(shape, far) > 0) & (cv2.dilate(shape, near) == 0)
        if ring.any() and ink[window][ring].mean() <= _LETTER_RING_INK:
            letters.append((x, y, x + comp_w, y + comp_h, area))
    return letters, cv2.integral(ink)


def _side(box) -> int:
    return max(box[2] - box[0], box[3] - box[1])


def _row_cells(parts, size: float) -> List[list]:
    """위아래로 이어진 조각을 한 글자 크기까지 묶은 칸 [x1, y1, x2, y2, 잉크 넓이, 조각 수, 가장 큰 조각의 긴 변]."""
    cells = []
    for part in sorted(parts, key=lambda p: p[1]):
        last = cells[-1] if cells else None
        if last and max(part[3], last[3]) - last[1] <= 1.2 * size:
            cells[-1] = [min(last[0], part[0]), last[1], max(last[2], part[2]), max(last[3], part[3]),
                         last[4] + part[4], last[5] + 1, max(last[6], _side(part))]
        else:
            cells.append([*part, 1, _side(part)])
    return cells


def _letter_rows(letters, total: np.ndarray, width: int):
    """크기가 고른 작은 글자가 세로로 한 줄로 선 곳 (칸 목록, 글자 크기) — 칸이 많고 반듯한 순."""
    small = [p for p in letters if _ROW_MIN_SIZE <= _side(p) <= 0.3 * width]
    rows = []
    for seed in small:
        size, centre = _side(seed), (seed[0] + seed[2]) / 2
        column = [p for p in small if abs(p[0] - centre) <= 0.75 * size and abs(p[2] - centre) <= 0.75 * size
                  and _side(p) <= 1.25 * size]
        best, row, end = [], [], None
        for cell in _row_cells(column, size):
            x1, y1, x2, y2, area, parts, largest = cell
            if largest < _CELL_MIN_PART * size or _side(cell) < _CELL_MIN_SIDE * size:
                continue
            if row and y1 - end > _ROW_GAP * size:
                row = []
            end = y2
            inked = int(total[y2, x2]) - int(total[y1, x2]) - int(total[y2, x1]) + int(total[y1, x1])
            if parts <= _CELL_MAX_PARTS and area >= _CELL_OWN_INK * inked:
                row.append(cell)
            if len(row) > len(best):
                best = list(row)
        if len(best) < _ROW_MIN_CELLS:
            continue
        spread = float(np.std([(c[0] + c[2]) / 2 for c in best])) / size
        if spread <= _ROW_SPREAD and 0.7 <= float(np.median([_side(c) for c in best])) / size <= 1.2:
            rows.append((best, size, spread))
    rows.sort(key=lambda r: (-len(r[0]), r[2]))
    return [(row, size) for row, size, _ in rows]


def _is_dot(cell) -> bool:
    """꽉 찬 작은 덩어리 하나 — 말줄임표의 점."""
    w, h = cell[2] - cell[0], cell[3] - cell[1]
    return cell[5] == 1 and min(w, h) >= 0.6 * max(w, h) and cell[4] >= 0.6 * w * h


def _bounds(boxes) -> Box:
    return (int(min(b[0] for b in boxes)), int(min(b[1] for b in boxes)),
            int(max(b[2] for b in boxes)), int(max(b[3] for b in boxes)))


def _overlaps(a, b, axis: int) -> float:
    return min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis])


def _base_beside(letters, row_box: Box, size: float, width: int, ruby_after: bool):
    """읽기 줄 바로 옆 본문 단의 글자 조각들 — 없으면 빈 목록. 맞은편 가장자리에 닿은 조각은 배경으로 보고 뺀다."""
    beside = [p for p in letters if _side(p) >= _SIDE_BASE_MIN * size
              and p[4] >= 0.2 * (p[2] - p[0]) * (p[3] - p[1])
              and _overlaps(p, row_box, 1) >= 0.3 * (p[3] - p[1])
              and (0 < p[0] and p[2] <= row_box[0] + 0.35 * size if ruby_after
                   else p[2] < width and p[0] >= row_box[2] - 0.35 * size)]
    beside.sort(key=lambda p: -p[2] if ruby_after else p[0])
    column = []
    for part in beside:  # 가까운 쪽부터 이어지는 조각만 — 빈틈을 건너면 그 옆 단이다
        if column and ((min(p[0] for p in column) - part[2]) if ruby_after
                       else (part[0] - max(p[2] for p in column))) > _BASE_PART_GAP * size:
            break
        column.append(part)
    return column


def _words(row, em: float, size: float):
    """한 줄을 낱말마다 나눈다 — 본문보다 훨씬 작거나 글자 사이를 고르게 벌려 쓴 읽기는 나누지 않는다."""
    closest = min(b[1] - a[3] for a, b in zip(row, row[1:]))
    if size < _ROW_SPARSE_RATIO * em or closest > 0.5 * _ROW_WORD_GAP * size:
        return [row]
    words = [[row[0]]]
    for cell in row[1:]:
        if cell[1] - words[-1][-1][3] > _ROW_WORD_GAP * size:
            words.append([])
        words[-1].append(cell)
    return [word for word in words if len(word) >= 2]


def _whole_word(box: Box, total: np.ndarray, size: float) -> Optional[Box]:
    """읽기 상자를 위아래로 이어진 잉크까지 넓힌다 — 잉크가 길게 이어지면 None (잘린 읽기는 틀린 읽기가 된다)."""
    x1, y1, x2, y2 = box
    inked = np.diff(total[:, x2].astype(np.int64) - total[:, x1].astype(np.int64)) > 0
    blank, more = max(1, round(_ROW_END_BLANK * size)), round(_ROW_END_MORE * size)

    def reach(rows):
        last = 0
        for i, filled in enumerate(rows, start=1):
            if filled:
                last = i
                if last > more:
                    return None
            elif i - last >= blank:
                break
        return last

    up, down = reach(inked[:y1][::-1]), reach(inked[y2:])
    return None if up is None or down is None else (x1, y1 - up, x2, y2 + down)


def _full_base(total: np.ndarray, left: int, right: int, top: int, bottom: int, ruby: Box) -> Tuple[int, int]:
    """본문 상자의 위아래 — 읽기 옆에 글자로 못 고른 본문 잉크가 남아 있으면 그 글자까지 넓힌다."""
    inked = np.diff(total[:, right].astype(np.int64) - total[:, left].astype(np.int64)) > 0
    beside = np.flatnonzero(inked[ruby[1]:ruby[3]]) + ruby[1]
    missed = beside[(beside < top) | (beside >= bottom)]
    if len(missed) <= _BASE_MISSED * (ruby[3] - ruby[1]):
        return top, bottom
    for start, end in _runs(inked, 1):
        if min(end, ruby[3]) - max(start, ruby[1]) >= 0.3 * (end - start):
            top, bottom = min(top, start), max(bottom, end)
    return top, bottom


def _pairs_by_letters(gray: np.ndarray, ruby_after: bool) -> Tuple[List[Tuple[Box, Box]], bool]:
    """띠로 나누지 않고 글자 조각으로 찾은 (후리가나 상자, 본문 상자) 쌍 — 세로쓰기 기준 (_pairs_along과 같은 좌표).
    끝이 다른 잉크로 이어져 버린 읽기가 있었는지도 함께 돌려준다."""
    letters, total = _letters(gray)
    pairs, taken, cut = [], [], False
    for row, size in _letter_rows(letters, total, gray.shape[1]):
        box = _bounds(row)
        if any(_overlaps(box, other, 0) > 0 and _overlaps(box, other, 1) > 0 for other in taken):
            continue
        column = _base_beside(letters, box, size, gray.shape[1], ruby_after)
        if not column:
            continue
        left, _, right, _ = _bounds(column)
        em = right - left
        gap = box[0] - right if ruby_after else left - box[2]
        if not _SIDE_MIN_RATIO * em <= size <= _SIDE_MAX_RATIO * em or gap > _RUBY_MAX_GAP * em:
            continue
        # 본문만 한 글자가 읽기 줄에 걸치면 본문 글자의 일부를 모은 줄이다
        if any(max(1.2 * size, 0.45 * em) <= _side(p) <= 1.3 * em and (p[0] < box[0] or p[2] > box[2])
               and _overlaps(p, box, 0) > 0.3 * size and _overlaps(p, box, 1) > 0.15 * size for p in letters):
            continue
        if 2 * sum(map(_is_dot, row)) >= len(row):
            continue
        cells = _row_cells(column, em)
        if sum(c[3] - c[1] for c in cells) < 0.5 * (box[3] - box[1]):
            continue
        taken.append(box)
        for word in _words(row, em, size):
            ruby = _bounds(word)
            whole = _whole_word(ruby, total, size)
            if whole is None and ruby[2] - ruby[0] >= _ROW_CUT_RATIO * em:
                cut = True
                continue
            ruby = whole or ruby  # 본문보다 훨씬 작은 읽기는 끝이 배경에 닿아 있어도 찾은 글자까지로 둔다
            chosen = [c for c in cells if _overlaps(c, ruby, 1) >= 0.3 * (c[3] - c[1])]
            if chosen:
                top, bottom = _full_base(total, left, right, int(chosen[0][1]), int(max(c[3] for c in chosen)), ruby)
                pairs.append((ruby, (left, top, right, bottom)))
    return pairs, cut


def _swapped(box: Box) -> Box:
    return box[1], box[0], box[3], box[2]


def find_ruby(crop: Image.Image) -> List[Tuple[Box, Box]]:
    """조각 안의 (후리가나 상자, 본문 상자) 목록 — 조각 좌표."""
    gray = np.asarray(crop.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h < _MIN_CROP or w < _MIN_CROP:
        return []
    found, vertical = _ruby_by_bands(gray)
    if found:
        # 정사각형에 가까운 글을 가로로 보았는데 세로로 선 읽기가 있으면 세로 글이다 — 가로로 낸 쌍은 본문의 한 글자 줄이다
        beside = _pairs_by_letters(gray, ruby_after=True)[0] if not vertical and w <= h * 1.6 else []
        return beside or found
    # 정사각형에 가까운 조각은 방향을 잘못 보았을 수 있어 세로·가로를 차례로 본다
    cut = False
    if w <= h * 1.6:
        found, cut = _pairs_by_letters(gray, ruby_after=True)
    if not found and not cut and h <= w * 1.6:
        across, _ = _pairs_by_letters(np.ascontiguousarray(gray.T), ruby_after=False)
        found = [(_swapped(ruby), _swapped(base)) for ruby, base in across]
    return found


def _ruby_by_bands(gray: np.ndarray) -> Tuple[List[Tuple[Box, Box]], bool]:
    """단(줄) 띠로 나눠 찾은 (후리가나 상자, 본문 상자) 목록과 세로쓰기로 보았는지."""
    h, w = gray.shape
    ink = ink_mask(gray)
    if h > w * 1.6:
        vertical = True
    elif w > h * 1.6:
        vertical = False
    else:
        columns, rows = ink.sum(axis=0) / 255.0, ink.sum(axis=1) / 255.0
        column_gap, row_gap = _line_gap(columns, h), _line_gap(rows, w)
        # 한 축의 띠 사이가 줄 사이만큼 비고 다른 축은 글자끼리 거의 붙어 있으면 앞의 축이 단(줄) 사이다 — 방향 점수는
        # 칸이 가지런한 세로 단의 글자 칸(고른 가로 띠)을 가로줄로 보아 세로 대사의 후리가나를 통째로 놓칠 수 있다.
        # 글자가 빽빽해 띠가 뭉친 축은 틈이 들쭉날쭉 커서 줄 사이로 믿지 않고 방향 점수에 맡긴다
        if column_gap >= _LINE_GAP_MIN and row_gap < _CHAR_GAP_MAX:
            vertical = True
        elif row_gap >= _LINE_GAP_MIN and column_gap < _CHAR_GAP_MAX:
            vertical = False
        else:
            vertical = band_score(columns, h) >= band_score(rows, w)
    if vertical:
        return _pairs_along(ink, ruby_after=True), True
    # 가로쓰기: 뒤집어 같은 방법으로 찾고 상자 좌표를 되돌린다 (후리가나는 본문 줄 위 = 작은 좌표)
    return [(_swapped(ruby), _swapped(base)) for ruby, base in _pairs_along(ink.T, ruby_after=False)], False


def _line_gap(profile: np.ndarray, cross_len: int) -> float:
    """굵은 띠(본문 단·줄) 사이 틈의 중앙 ÷ 띠 굵기의 중앙 — 띠가 하나뿐이면 0."""
    bands = refined_bands(profile, cross_len)
    if not bands:
        return 0.0
    widest = max(end - start for start, end in bands)
    mains = [(start, end) for start, end in bands if end - start >= widest * _MAIN_BAND_RATIO]
    if len(mains) < 2:
        return 0.0
    gaps = [b[0] - a[1] for a, b in zip(mains, mains[1:])]
    return float(np.median(gaps)) / float(np.median([end - start for start, end in mains]))


def _crop(image: Image.Image, box: Box, pad: int) -> Image.Image:
    x1, y1, x2, y2 = box
    return image.crop((max(0, x1 - pad), max(0, y1 - pad), min(image.width, x2 + pad), min(image.height, y2 + pad)))


def _closest_window(main: str, base: str) -> Optional[str]:
    """본문 판독(main)에서 base와 같은 길이에 한 글자만 다른 곳 — 딱 한 곳일 때만 (없거나 여럿이면 None)."""
    size = len(base)
    found = {main[i:i + size] for i in range(len(main) - size + 1)
             if sum(a != b for a, b in zip(main[i:i + size], base)) <= 1}
    return found.pop() if len(found) == 1 else None


def _fits(base: str, reading: str) -> bool:
    """읽기가 이 본문의 후리가나일 수 있는지 — 가나 두 자 이상이고 본문 글자 수와 맞는 길이.

    가나 본문 열을 후리가나로 잘못 본 경우와 가나 한 자만 읽힌(대개 틀린) 경우를 뺀다.
    """
    if not _KANA_READING.match(reading) or len(reading) < 2:
        return False
    if _BASE_TEXT.match(base):
        return len(base) <= len(reading) <= 4 * len(base) + 1
    return bool(_LATIN_BASE.match(base)) and len(reading) >= 2 * len(base)


def _enlarged(image: Image.Image) -> Image.Image:
    """둘째 판독에 넣을 읽기 조각 — 키우고 회색으로 바꿔 대비를 편다."""
    size = (image.width * _SECOND_READ_SCALE, image.height * _SECOND_READ_SCALE)
    return ImageOps.autocontrast(image.resize(size, Image.LANCZOS).convert("L"), cutoff=1).convert("RGB")


def _marked_pairs(marks, main: str) -> List[Tuple[str, str, float]]:
    """조각 전체의 판독에 표시된 읽기(ocr_ensemble._marked_ruby)를 (본문, 읽기, 확신)으로 — 본문은 읽기 바로 앞에 이어진 한자나
    로마자다. 글자마다 따로 달린 읽기는 한 낱말로 잇고, 본문 판독에 없는 말은 뺀다."""
    words, open_word = [], False
    for lead, reading, sure in marks:
        reading = "".join(reading.split())
        found = _MARKED_BASE.search(lead)
        if not found or not reading:
            open_word = False
            continue
        base = found.group()
        if open_word and found.start() == 0 and _BASE_TEXT.match(base) and _BASE_TEXT.match(words[-1][0] + base):
            before = words.pop()
            base, reading, sure = before[0] + base, before[1] + reading, min(before[2], sure)
        words.append((base, reading, sure))
        open_word = bool(_BASE_TEXT.match(base))
    pairs = []
    for base, reading, sure in words:
        if main and base not in main:
            base = _closest_window(main, base) or ""
        if base and _MARKED_READING.match(reading) and len(reading) <= 4 * len(base) + 1:
            pairs.append((base, reading, sure))
    return pairs


def _known_sound(main: str, base: str) -> str:
    """본문을 사전대로 읽은 소리 (사전에 없으면 빈 글)."""
    return loose_sound((dictionary_reading(main, base) if _BASE_TEXT.match(base) else None) or "")


def _with_marked(pairs: List[Tuple[str, str]], marked, main: str) -> List[Tuple[str, str]]:
    """따로 잘라 읽은 (본문, 읽기) 쌍에 조각 전체의 판독에 표시된 읽기(_marked_pairs)를 합친다.

    - 같은 본문을 다른 소리로 읽었으면 사전대로 읽은 쪽을, 둘 다 사전과 다르면 또렷이 표시된 읽기를 믿는다.
    - 따로 읽은 것이 없는 본문은 또렷이 표시된, 사전과 다른 읽기만 더한다 — 사전 읽기의 일부이거나 옆말의 읽기까지 붙은 것은
      번역기가 모르는 소리가 아니다.
    """
    merged = list(pairs)
    for base, reading, sure in marked:
        if any(base != b and base in b for b, _ in merged):
            continue  # 더 긴 말에 따로 읽은 읽기가 있다
        known, sound = _known_sound(main, base), loose_sound(reading)
        rivals = [(b, r) for b, r in merged if b in base]
        clear = sure >= (_MARKED_GLOSS_SURE if _MARKED_GLOSS.match(reading) else _MARKED_SURE)
        if not clear and not (rivals and sound == known):
            continue
        if not rivals and known and (sound in known or known in sound):
            continue
        # 낱말의 일부만 따로 읽어 사전과 맞은 쌍은 낱말 전체의 읽기를 막지 않는다
        if any(loose_sound(r) == sound or loose_sound(r) == _known_sound(main, b) and (b == base or loose_sound(r) not in sound)
               for b, r in rivals):
            continue
        merged = [pair for pair in merged if pair not in rivals]
        merged.append((base, reading))
    return merged


def read_furigana(reader, second_reader, crops: Sequence[Image.Image],
                  main_texts: Optional[Sequence[str]] = None, marked: Optional[Sequence[list]] = None
                  ) -> List[Optional[List[str]]]:
    """조각마다 '본문(읽기)' 목록 (없으면 None). reader·second_reader: PIL 목록을 받아 판독 목록을 돌려주는 모델.

    본문 칸과 읽기를 reader(조각을 제 비율대로 보는 모델)로 읽는다. 읽기가 사전 읽기와 같은 소리면 (탁점·작은 가나만
    다르면 사전 읽기로 바로잡아) 남기고, 아니면 키운 조각을 second_reader로 한 번 더 읽혀 그 판독이 사전 읽기와 같은
    소리이거나 두 판독이 같은 소리일 때만 남긴다 — 어느 쪽도 아니면 그 쌍을 버린다.

    main_texts는 조각마다 본문 전체의 판독 — 주면 본문 칸만 따로 잘라 읽다 틀린 한자(二十歳 → 三十歳)를 본문 판독에서 같은
    길이에 한 글자만 다른 곳으로 맞추고, 그런 곳이 없으면 그 쌍을 버린다 — 틀린 한자가 읽기와 함께 번역 요청에 실리면
    번역도 틀린다. marked는 조각마다 조각 전체의 판독에 표시된 읽기 (ocr_ensemble의 읽기 글자).
    """
    jobs = []  # (조각 번호, 후리가나 그림, 본문 그림)
    for index, crop in enumerate(crops):
        try:
            found = find_ruby(crop)
        except Exception as exc:  # noqa: BLE001 — 후리가나는 곁들이는 정보, 못 찾으면 없는 셈 친다
            logger.debug(f"후리가나 찾기 실패: {exc}")
            continue
        for ruby, base in found:
            pad = max(2, min(ruby[2] - ruby[0], ruby[3] - ruby[1]) // 4)  # 읽기 글자 크기에 맞춘 여백
            jobs.append((index, _crop(crop, ruby, pad).convert("RGB"), _crop(crop, base, pad).convert("RGB")))
    mains = [text or "" for text in main_texts] if main_texts is not None else [""] * len(crops)
    texts = list(reader([image for _, ruby, base in jobs for image in (ruby, base)])) if jobs else []
    settled = {}   # 일 번호 → (본문, 남길 읽기)
    unsure = []    # (일 번호, 본문, 첫 판독 또는 None, 사전 읽기 또는 None)
    for n, (index, _, _) in enumerate(jobs):
        # 한자 뒤에 딸려 온 히라가나(送り仮名·조사)는 뗀다 — 읽기가 단 끝까지 이어지면 조사까지 본문으로 잘려 한자만이라는
        # 검사에 걸린다
        base = _BASE_KANA_TAIL.sub("", texts[2 * n + 1].strip())
        main = mains[index]
        if main and base and base not in main:
            base = _closest_window(main, base) or ""
        if not (_BASE_TEXT.match(base) or _LATIN_BASE.match(base)):
            continue
        reading = texts[2 * n].strip()
        first = reading if _fits(base, reading) else None
        known = dictionary_reading(main, base) if _BASE_TEXT.match(base) else None
        if first and known and loose_sound(first) == loose_sound(known):
            settled[n] = (base, first if hiragana(first) == known else known)
        else:
            unsure.append((n, base, first, known))
    if unsure:
        seconds = list(second_reader([_enlarged(jobs[n][1]) for n, _, _, _ in unsure]))
        for (n, base, first, known), reading in zip(unsure, seconds):
            second = reading.strip() if _fits(base, reading.strip()) else None
            if second and known and loose_sound(second) == loose_sound(known):
                settled[n] = (base, second if hiragana(second) == known else known)
            elif first and second and loose_sound(first) == loose_sound(second):
                settled[n] = (base, first)
    pairs: List[List[Tuple[str, str]]] = [[] for _ in crops]
    for n in sorted(settled):
        if settled[n] not in pairs[jobs[n][0]]:
            pairs[jobs[n][0]].append(settled[n])
    if marked is not None:
        pairs = [_with_marked(own, _marked_pairs(marks, main), main) for own, marks, main in zip(pairs, marked, mains)]
    return [[f"{base}({reading})" for base, reading in own] or None for own in pairs]
