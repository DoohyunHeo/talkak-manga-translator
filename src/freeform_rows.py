"""자리가 따로인 가로 글은 번역을 유지하고 원문 줄과 조각마다 나눠 식자한다.

왼쪽·가운데·오른쪽 어느 쪽으로도 줄을 맞추지 않은 말풍선 밖 가로 글은 줄마다 자리가 따로인 글이다(계단처럼 어긋난 홍보 문구 등).
한 덩어리로 식자하면 원문의 자리를 잃으므로, 번역은 한 글 그대로 두고 식자할 때만 줄 수만큼 나눠 줄 상자마다 한 줄씩 놓는다.
줄을 맞춰 쓴 글은 줄마다 글자 높이가 다르거나 한 줄 안에 큰 틈이 있고 번역 경계도 확인될 때만 나눈다.
줄마다 나눈 번역을 받은 글(TextElement.row_texts)은 줄 모양과 상관없이 그 줄들의 자리에 놓는다.
연산자가 독립된 줄을 차지하는 계산식은 원고에서 줄을 다시 찾고 항마다 번역을 대조한다.
일반 줄 상자는 지우기 때 원문에서 잰다(look["rows"], font_attributes.text_rows).
"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from itertools import combinations, pairwise

import cv2
import numpy as np
from PIL import Image

from src import config, phrase_rules, typeset_qa as qa
from src.typeset_qa import replay_ordered_layers as _replay_ordered_layers
from src.apart_texts import MARKS_ONLY, separate_slots, text_cells
from src.bubble_jobs import page_dialogue_px
from src.freeform_jobs import CELL_PER_SIZE, follow_rim, freeform_neighbors, freeform_setup
from src.text_filters import numeric_label
from src.text_fitting import policy_floor_size
from src.text_renderer import measure_text
from src.text_layout import (
    Attachment, ART_BLUR_EM as _ART_BLUR_EM, ART_BLUR_MIN_PX as _ART_BLUR_MIN_PX, ART_LUMA_GAP as _ART_LUMA_GAP, reads_across as _reads_across, place_freeform_plan, resolve_freeform_geometry,
)
from src.break_marks import cut_rows, tight_boundaries
from src.font_attributes import RULE_LENGTHS as _RULE_LENGTHS, color_row_looks, measure_text_look
from src.item_lines import shared_edge as _shared_edge
from src.numeric_parts_geometry import source_parts as _source_parts, token_pattern as _TOKEN

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
source_parts = _source_parts
from src.page_sizes import PIECE_FLOW_FLOOR as _PIECE_FLOW_FLOOR, piece_size_cap as _piece_size_cap, line_piece_flow
from src.text_wrapping import count_name_breaks, count_name_halvings
from src.freeform_row_geometry import stacked_slots as _stacked_slots
from src.utils import is_box_inside as _box_inside

_MAX_ROWS = 4

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
MAX_ROWS = _MAX_ROWS
_STAGGER = 1.0   # 이웃한 두 줄의 왼쪽·가운데·오른쪽 차이가 모두 줄 높이의 이 배 이상이면 어긋난 줄


def _staggered(rows):
    """모든 이웃한 줄이 왼쪽·가운데·오른쪽 어느 쪽으로도 맞지 않는가."""
    height = float(np.median([row[3] - row[1] for row in rows]))
    return len(rows) <= _MAX_ROWS and all(
        min(abs(above[0] - below[0]), abs(above[2] - below[2]), abs(above[0] + above[2] - below[0] - below[2]) / 2) >= _STAGGER * height
        for above, below in zip(rows, rows[1:]))


_TIGHT_COST = 0.5
_PUNCTUATION_GAIN = 0.2
_PUNCTUATION = ",.!?…、。！？~"


def split_for_rows(text, widths):
    """번역문을 띄어쓰기 자리에서 줄 수만큼 나눈다 — 줄마다의 글자 몫이 원문 줄 폭의 몫에 가깝고, 붙여 읽는 자리를 피하고,
    문장 부호 뒤를 먼저 고른다. 낱말이 줄 수보다 적으면 None."""
    words = text.split()
    if len(words) < len(widths):
        return None
    ends = np.cumsum([len(word) for word in words])
    total, shares = float(ends[-1]), np.asarray(widths, float) / float(sum(widths))
    tight = tight_boundaries(text)

    def cost(cuts):
        edges = [0, *(int(ends[cut - 1]) for cut in cuts), total]
        uneven = sum(abs((b - a) / total - share) for a, b, share in zip(edges, edges[1:], shares))
        return uneven + sum(_TIGHT_COST * tight.get(int(ends[cut - 1]), 0.0)
                            - _PUNCTUATION_GAIN * (words[cut - 1][-1] in _PUNCTUATION) for cut in cuts)

    cuts = min(combinations(range(1, len(words)), len(widths) - 1), key=cost)
    return [" ".join(words[a:b]) for a, b in zip((0, *cuts), (*cuts, len(words)))]


def _row_texts(element, rows):
    """줄마다 쓸 글 — 나눌 수 없으면 None. 줄바꿈이 든 글은 그 줄 수가 원문 줄 수와 같을 때만 그 줄을 그대로 쓴다."""
    text = (element.translated_text or "").strip()
    if "\n" in text:
        lines = [line.strip() for line in text.split("\n")]
        return lines if len(lines) == len(rows) and all(lines) else None
    return split_for_rows(text, [row[2] - row[0] for row in rows])


def split_staggered_texts(img_pil, page_data, skip=()):
    """어긋난 가로 줄로 쓴 말풍선 밖 글을 줄마다 나누고 [(나눈 글 번호들, 번역 고치기에서 정한 각도), ...]를 돌려준다.
    page_data는 식자용 사본 — 첫 줄은 원래 번호에 남고 나머지 줄은 목록 끝에 붙는다. 나눌지는 원문에서 잰 기울기로 정하고, 번역
    고치기에서 정한 각도는 나눈 줄에서 떼어 둔다 — 줄을 모두 놓은 뒤 한 덩어리로 돌린다. 줄 가운데 하나라도 제 줄에 들어가지 않는
    글과 skip에 든 번호(이미 다른 글과 묶인 화면 글줄)는 나누지 않는다."""
    texts, groups = page_data.freeform_texts, []
    for index in range(len(texts)):
        element = texts[index]
        rows = (element.look or {}).get("rows")
        if (not rows or element.line_box or element.size_choice or element.layout_chosen
                or abs(element.angle) > config.MIN_ROTATION_ANGLE
                or index in skip or not _staggered(rows)):
            continue
        parts = _row_texts(element, rows)
        if parts is None:
            continue
        pieces = [element.copy_with(text_box=list(row), line_box=[float(v) for v in row], line_ink=float(row[3] - row[1]),
                                    line_mid=(row[1] + row[3]) / 2.0, translated_text=part, break_marks=None,
                                    angle_choice=None)
                  for row, part in zip(rows, parts)]
        for piece, look in zip(pieces, color_row_looks(page_data, element.look)):
            if look.get("tint") or look.get("rim_tint") or look.get("basis") not in (None, "ink"):
                piece.look = dict(look)
        members = [index, *range(len(texts), len(texts) + len(pieces) - 1)]
        texts[index] = pieces[0]
        texts.extend(pieces[1:])
        flow = line_piece_flow(img_pil, page_data, {})
        if any(member not in flow for member in members):
            del texts[members[1]:]
            texts[index] = element
            continue
        for table in (page_data.line_keys, page_data.copied_from):
            if id(element) in table:  # 나눈 줄들이 나누기 전 대사의 번호와 본래 대사를 물려받는다
                kept = table.pop(id(element))
                table.update({id(piece): kept for piece in pieces})
        groups.append((members, element.angle_choice))
    return groups


_ALIKE_ROW_RATIO = 1.3     # 글자 칸이 이 배 안인 줄들은 같은 크기로 쓴 줄이다 — 몇 자뿐인 줄은 잰 값이 흔들린다
# 글자 칸은 줄의 폭을 글자 수로 나눈 값이다. 띄엄띄엄 쓴 줄은 그 값이 글자보다 크므로 글자 높이의 정한 배(한자가 든 줄, 가나 줄, 나머지)를
# 넘지 않고, 덧말까지 잡혀 높이가 부푼 줄에서도 높이의 _ROW_CELL_FLOOR배보다는 작지 않다
_ROW_CELL_CAPS = ((re.compile("[\u3400-\u9fff]"), 1.1), (re.compile("[\u3041-\u30ff]"), 1.25), (re.compile(""), 1.4))
_ROW_CELL_FLOOR = 0.8
_ROW_FLUSH_RATIO = 0.25    # 줄들의 끝이 줄 높이의 이 배 안으로 모이면 맞춰 쓴 끝이다
_ROW_TAKEN_SHARE = 0.5     # 줄 상자의 이 비율을 다른 글의 상자가 덮으면 그 글이 이미 읽은 줄이다
_ROW_SIZE_CAP = 1.25       # 줄의 판정 크기는 글자 칸의 이 배를 넘지 않는다
_ROW_SIZE_FIELDS = ("font_size", "visible_size", "source_glyph_px", "judged_size", "unpressed_size", "drawn_cap")
_ROW_LINE_ROOM = 1.1       # 한 줄을 놓을 상자의 높이 (글자 크기의 배, 테두리 두께는 따로 더한다)


def _translated_rows(element):
    """[(번역, 그 번역이 차지하는 원문 줄들), ...] — 줄마다 나눈 번역이 없거나 지금 번역문에 맞지 않으면 빈 목록."""
    rows, texts = element.source_rows, element.row_texts or []
    if not rows or len(rows) != len(texts) or not texts[0]:
        return []
    runs = []
    for row, text in zip(rows, texts):
        if text:
            runs.append([row])
        else:
            runs[-1].append(row)
    parts = cut_rows(element.translated_text, [text for text in texts if text]) if len(runs) > 1 else None
    return list(zip(parts, runs)) if parts else []


def _row_edges(rows):
    """원문의 줄마다 (맞춰 쓴 쪽, 그 끝의 x). 쪽은 왼쪽 끝·가운데·오른쪽 끝 가운데 줄들이 가장 덜 흩어진 것이고 (같으면 왼쪽, 왼쪽 끝이
    맞으면 오른쪽으로 보지 않는다), 끝이 맞는 이어진 줄들은 한 자리를 쓴다. 가운데에 맞춘 글에서도 왼쪽 끝만 맞는 이어진 줄들(이름 아래의
    항목 등)은 왼쪽에 맞춘다."""
    lefts, rights = np.array([row["box"][0] for row in rows]), np.array([row["box"][2] for row in rows])
    slack = _ROW_FLUSH_RATIO * np.median([row["height"] for row in rows])
    spreads = {"left": np.ptp(lefts), "center": np.ptp(lefts + rights) / 2, "right": np.ptp(rights)}
    if spreads["left"] <= slack:
        del spreads["right"]
    side = min(spreads, key=spreads.get)
    ends, edges = rights if side == "right" else lefts, []
    while len(edges) < len(rows):
        start = len(edges)
        stop = next((i for i in range(start + 1, len(rows)) if abs(ends[i] - ends[start]) > slack), len(rows))
        centered = side == "center" and np.ptp((lefts + rights)[start:stop]) / 2 <= slack
        own = ("center", None) if centered else ("left" if side == "center" else side, float(np.median(ends[start:stop])))
        edges += [own] * (stop - start)
    return edges


def _row_taken(row, boxes):
    """다른 글의 상자(boxes)가 이미 차지한 줄인가."""
    x1, y1, x2, y2 = row["box"]
    area = _ROW_TAKEN_SHARE * max(1.0, (x2 - x1) * (y2 - y1))
    return any(max(0, min(x2, box[2]) - max(x1, box[0])) * max(0, min(y2, box[3]) - max(y1, box[1])) > area for box in boxes)


def _row_reach(img_pil, page_data, index, page_gray):
    """글 index를 한 덩어리로 놓을 때 쓸 수 있는 가로 범위 (왼쪽, 오른쪽) — 나눈 줄도 여기까지만 넓힌다."""
    element = freeform_setup(img_pil, page_data.freeform_texts[index], page_dialogue_px(page_data))[0]
    geometry = resolve_freeform_geometry(element, page_gray=page_gray, frame_gray=page_gray,
                                         neighbors=freeform_neighbors(page_data, index)["neighbors"])
    left, right = element.text_box[0], element.text_box[2]
    width = max(right - left, geometry.target_width, geometry.max_width or 0)
    if geometry.attachment == Attachment.LEFT:
        return left, left + width
    if geometry.attachment == Attachment.RIGHT:
        return right - width, right
    return (left + right - width) / 2, (left + right + width) / 2


def _run_box(rows):
    """줄들을 모두 담은 상자."""
    boxes = np.array([row["box"] for row in rows], float)
    return [*boxes[:, :2].min(axis=0).tolist(), *boxes[:, 2:].max(axis=0).tolist()]


def _set_row_widths(pieces, needs, sides, limits):
    """조각의 상자를 쓸 수 있는 가로 범위(limits) 안에서 넓힌다 — 한 줄로 놓을 조각은 그 범위까지, 여러 줄을 차지하는 조각은 번역의 폭(needs)까지.
    맞춰 쓴 끝은 그대로 두고, 가운데에 맞춘 줄들은 번역이 범위를 벗어나는 만큼 함께 옮긴다."""
    centered = [((piece.text_box[0] + piece.text_box[2]) / 2, need / 2) for piece, need, side in zip(pieces, needs, sides)
                if side == "center"]
    shift = 0.0
    if centered:
        left = max(limits[0] - (center - half) for center, half in centered)
        right = max(center + half - limits[1] for center, half in centered)
        shift = min(max(0.0, left), -right) if left <= -right else (left - right) / 2
    for piece, need, side in zip(pieces, needs, sides):
        box, moved = piece.text_box, shift if side == "center" else 0.0
        x1, x2 = box[0] + moved, box[2] + moved
        room = {"left": limits[1] - x1, "right": x2 - limits[0],
                "center": min(x1 + x2 - 2 * limits[0], 2 * limits[1] - x1 - x2)}[side]
        more = max(0.0, (room if piece.bounded_piece else min(room, need)) - (x2 - x1))
        x1, x2 = {"left": (x1, x2 + more), "right": (x1 - more, x2), "center": (x1 - more / 2, x2 + more / 2)}[side]
        piece.text_box = [x1, box[1], x2, box[3]]


def _row_cell(row):
    """원문 줄에서 잰 글자 한 칸의 크기."""
    cap = next(cap for kind, cap in _ROW_CELL_CAPS if kind.search(row["text"]))
    width = (row["box"][2] - row["box"][0]) / max(text_cells(row["text"]), 0.5)
    return min(max(width, _ROW_CELL_FLOOR * row["height"]), cap * row["height"])


def _row_sizes(element, runs):
    """줄 번역마다의 (판정 크기, 그와 같은 크기로 쓸 줄 번역들의 번호). 글자 칸이 비슷하게 이어지는 줄들은 한 크기로 보고, 모든 줄이
    그러면 글 전체의 판정 크기를 따른다."""
    cells = [float(np.mean([_row_cell(row) for row in rows])) / CELL_PER_SIZE for rows in runs]
    order, sizes = sorted(range(len(runs)), key=cells.__getitem__), {}
    while order:
        count = next((n for n in range(1, len(order)) if cells[order[n]] > _ALIKE_ROW_RATIO * cells[order[n - 1]]), len(order))
        alike, order = tuple(order[:count]), order[count:]
        size = float(np.mean([cells[i] for i in alike]))
        if count == len(runs):
            size = min(element.font_size, _ROW_SIZE_CAP * size)
        sizes.update({i: (size, alike) for i in alike})
    return [sizes[i] for i in range(len(runs))]


def _sized(piece, size):
    """판정 크기를 size로 바꾼 조각 — 크기를 잰 다른 값들도 같은 배율로 바꾼다."""
    ratio = size / piece.font_size
    values = {name: getattr(piece, name) for name in _ROW_SIZE_FIELDS}
    for name, value in values.items():
        if value:
            setattr(piece, name, max(1, round(value * ratio)) if isinstance(value, int) else value * ratio)
    return piece


def split_translated_rows(img_pil, page_data):
    """줄마다 나눈 번역을 받은 말풍선 밖 글을 원문의 줄 자리마다 나누고 [(나눈 글 번호들, 번역 고치기에서 돌린 각도), ...]를
    돌려준다. page_data는 식자용 사본 — 나눈 글들은 원래 글의 자리에 차례로 들어가 잇달아 그려진다. 번역 고치기에서 크기나
    폭·방향·줄바꿈을 정한 글, 다른 글이 이미 차지한 줄이 있는 글, 한 줄씩 놓으면 글자가 너무 작아지는 글은 나누지 않는다."""
    texts, found, page_gray = page_data.freeform_texts, [], None
    for index, element in enumerate(texts):
        if element.size_choice or element.layout_chosen or element.keeps_breaks or not element.font_size:
            continue
        parts = _translated_rows(element)
        if not parts:
            continue
        rows = [row for _, run in parts for row in run]
        others = [other.text_box for other in page_data.text_elements() if other is not element and other.translated_text]
        if any(_row_taken(row, others) for row in rows):
            continue
        if page_gray is None:
            page_gray = np.asarray(img_pil.convert("L"))
        pieces = _row_pieces(img_pil, page_data, index, parts, page_gray)
        if pieces:
            found.append((index, pieces))
    groups, moved = [], 0
    for index, pieces in found:
        at = index + moved
        element = texts[at]
        texts[at:at + 1] = pieces
        moved += len(pieces) - 1
        for table in (page_data.line_keys, page_data.copied_from):
            if id(element) in table:  # 나눈 줄들이 나누기 전 대사의 번호와 본래 대사를 물려받는다
                kept = table.pop(id(element))
                table.update({id(piece): kept for piece in pieces})
        turn = None if element.angle_choice is None else element.angle_choice - pieces[0].angle
        groups.append((list(range(at, at + len(pieces))), turn))
    return groups


def _row_pieces(img_pil, page_data, index, parts, page_gray):
    """글 index를 줄 번역(parts — _translated_rows)마다 나눈 조각들 — 한 줄씩 놓기에 너무 작아지면 None."""
    element = page_data.freeform_texts[index]
    runs = [run for _, run in parts]
    rows = [row for run in runs for row in run]
    angle = -round(math.degrees(math.atan(rows[0]["slope"])))
    tilted = abs(angle) > config.MIN_ROTATION_ANGLE
    edges = iter([("center", None)] * len(rows) if tilted else _row_edges(rows))
    look = {key: value for key, value in (element.look or {}).items() if key not in ("rows", "row_looks")}
    row_looks = color_row_looks(page_data, element.look) if element.look and element.look.get("rows") else ()
    pieces, sides, sizes = [], [], _row_sizes(element, runs)
    for (text, run), (size, alike) in zip(parts, sizes):
        own = [next(edges) for _ in run]
        side = own[0][0]
        piece = element.copy_with(
            original_text="".join(row["text"] for row in run), translated_text=text, angle=angle if tilted else element.angle,
            text_box=_run_box(run), bounded_piece=len(run) == 1, line_ink=run[0]["height"], break_marks=None,
            read_rows=list(run), row_texts=[text], furigana=None, angle_choice=None, look=dict(look))
        if side != "center":
            edge = (min if side == "left" else max)(x for at, x in own if at == side)
            piece.text_box[0 if side == "left" else 2] = edge
            piece.look["item_edge"] = (side, edge)
        sides.append(side)
        # 크기가 다른 줄이 섞인 글의 줄은 이웃 글의 크기에 맞추지 않고 제 크기를 지킨다
        piece.split_size_aux = element.split_size_aux or len(alike) < len(parts)
        pieces.append(_sized(piece, size))
    if len(row_looks) == len(pieces):
        for piece, own in zip(pieces, row_looks):
            piece.look.update(own)
    reach = _row_reach(img_pil, page_data, index, page_gray)
    limits = (min(reach[0], *(row["box"][0] for row in rows)), max(reach[1], *(row["box"][2] for row in rows)))
    return pieces if _fit_row_pieces(img_pil, page_data, pieces, [alike for _, alike in sizes], sides, limits) else None


def _fit_row_pieces(img_pil, page_data, pieces, alike, sides, limits):
    """조각마다 제 줄의 폭에 들어가는 크기로 맞추고(alike에 든 조각끼리는 가장 작은 크기로), 그 크기의 줄들과 테두리가 들어가게 상자의
    높이를 정한다. 한 줄로 놓기에 너무 작아지는 조각이 있으면 거짓 — 여러 줄을 차지하는 조각은 판정 크기 그대로 상자 안에서 줄을
    바꾼다."""
    needs, rims, leads, drawn, dialogue_px = [], [], [], [], page_dialogue_px(page_data)
    for piece in pieces:
        prepared, font_path, style = freeform_setup(img_pil, piece, dialogue_px)
        lines = None if piece.bounded_piece else split_for_rows(
            prepared.translated_text, [row["box"][2] - row["box"][0] for row in piece.read_rows])
        need, tall = measure_text("\n".join(lines or [prepared.translated_text]), font_path, prepared.font_size, style)
        needs.append(need + (0 if piece.bounded_piece else 2 * style.stroke_width))
        rims.append(style.stroke_width)
        leads.append(max(_ROW_LINE_ROOM, tall / prepared.font_size if lines else 0.0))
        drawn.append(prepared.font_size)
    _set_row_widths(pieces, needs, sides, limits)
    sizes = []
    for piece, need, own in zip(pieces, needs, drawn):
        size, width = own, piece.text_box[2] - piece.text_box[0]
        if piece.bounded_piece:
            # 읽을 수 있는 크기보다 작은 글은 식자가 키우면서 줄을 다시 나누므로, 그 크기로 키워도 한 줄에 들어가야 한다
            size = math.floor(min(max(own, config.MIN_READABLE_TEXT_SIZE), own * width / max(need, 1.0)))
            if size < max(config.MIN_READABLE_TEXT_SIZE, _PIECE_FLOW_FLOOR * own):
                return False
        sizes.append(max(1, math.floor(piece.font_size * size / own)))
    for piece, group, rim, lead in zip(pieces, alike, rims, leads):
        _sized(piece, min(sizes[i] for i in group))
        left, top, right, bottom = piece.text_box
        slack = (lead * piece.font_size + 2 * rim - (bottom - top)) / 2
        if slack > 0:
            piece.text_box = [left, top - slack, right, bottom + slack]
    return True


def level_row_sizes(groups, line_flow, sizes):
    """나눈 줄들을 가장 작은 줄의 크기로 맞춘다 — {글 번호: 크기} sizes를 그 자리에서 고친다."""
    for members, _ in groups:
        drawn = [sizes[i] for i in members if i in sizes] + [line_flow[i][3] for i in members if i in line_flow]
        if drawn:
            sizes.update({i: min(drawn) for i in members})


def _tokens(text):
    return [m[0].replace(",", "").lower() for m in _TOKEN.finditer(unicodedata.normalize("NFKC", text))]

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
tokens = _tokens


def _matched_parts(source, text, slots):
    """양쪽에 명시된 줄 경계와 고유한 표지로 확인된 어절 양끝만 사용한다."""
    original = _source_parts(source, slots)
    if not original:
        return None, "source"
    if any(MARKS_ONLY.fullmatch(unicodedata.normalize("NFKC", s)) for s in original if not numeric_label(s)):
        return None, "marks"
    tokens = _tokens(source)
    if tokens != _tokens(text):
        return None, "order"
    words = list(re.finditer(r"\S+", text))
    if len(words) < len(slots) or text != text.strip() or "\t" in text:
        return None, "spaces"
    counts = Counter(tokens)
    cuts = {0: 0, len(slots): len(words)}
    # 양쪽에 명시된 행 경계는 원고의 각 행과 하나씩 대응할 때만 유지한다.
    if "\n" in source and "\n" in text and len(slots) == slots[-1].row + 1:
        lines = text.split("\n")
        if len(lines) != len(slots) or any(not line.strip() for line in lines):
            return None, "breaks"
        for i, line in enumerate(lines):
            cuts[i+1] = cuts[i] + len(line.split())
    for i, part in enumerate(original):
        normal = unicodedata.normalize("NFKC", part)
        anchors = _tokens(normal)
        if not anchors or any(counts[t] != 1 for t in anchors):
            continue
        candidates = [j for j, word in enumerate(words) if _tokens(word[0]) == anchors]
        if len(candidates) != 1:
            continue
        at = candidates[0]
        target = unicodedata.normalize("NFKC", words[at][0])
        # 대응 표지 양옆의 글자 수도 대조한다. 부호가 글자로 풀린 경우 전체 길이를 대조한다.
        left, right = _TOKEN.split(normal), _TOKEN.split(target)
        if list(map(len, left)) != list(map(len, right)):
            other = "".join(left)
            if not other or any(c.isalnum() for c in other) or len(other) != len("".join(right)):
                continue
        for edge, value in ((i, at), (i+1, at+1)):
            if cuts.setdefault(edge, value) != value:
                return None, "conflict"
    if len(cuts) != len(slots) + 1:
        return None, "boundary"
    parts, used = [], 0
    tight = tight_boundaries(text)
    for i, src in enumerate(original):
        a, b = cuts[i], cuts[i+1]
        if a >= b:
            return None, "empty"
        part = text[words[a].start():words[b-1].end()]
        if (_tokens(part) != _tokens(src) or
                (not numeric_label(src) and (numeric_label(part) or not any(c.isalpha() for c in part)))):
            return None, "marks"
        parts.append(part)
        used += len("".join(part.split()))
        if b < len(words):
            space = text[words[b-1].end():words[b].start()]
            if space not in (" ", "\n") or tight.get(used, 0) >= phrase_rules.GUARD_MIN_WEIGHT:
                return None, "protected"
    wrapped = "\n".join(parts)
    if count_name_breaks(text, wrapped) or count_name_halvings(text, wrapped):
        return None, "name"
    return [src if numeric_label(src) else part for src, part in zip(original, parts)], "matched"

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
matched_parts = _matched_parts


_OPERATOR = re.compile(r"([+＋×÷=＝−])")
_ROW_OPERATORS = re.compile(r"([+＋×÷=＝−\u2190-\u21ff])")


def _shared_tail(page, element, drawn, source, text):
    """아래 상자와 겹친 끝 항목은 양쪽 원문과 실제 그린 첫 줄이 모두 일치할 때만 아래에 맡긴다."""
    bottom = round(element.text_box[3])
    for kind, index, layer in drawn:
        if kind != "freeform" or not layer.ink_bbox:
            continue
        other = page.freeform_texts[index]
        if (other is element or other.user_edited or other.unsure_reading or layer.plan.vertical or layer.plan.angle
                or not _overlaps(element.text_box, other.text_box)
                or not element.text_box[1] < other.text_box[1] < bottom <= other.text_box[3]):
            continue
        first = layer.plan.text.split("\n")[0]
        if (not first or not text.endswith(first) or not _overlaps(element.text_box, layer.ink_bbox)
                or not (other.translated_text or "").startswith(first)):
            continue
        head = text[:-len(first)].rstrip()
        if not head.endswith((",", "，", "、")) or not any(c.isdigit() for c in first):
            continue
        # 다음 글의 맨 앞 낱말 전체만 인정한다. 숫자의 앞자리만 같은 경우는 제외한다.
        prefix = re.match(r"\w+", other.original_text or "")
        if (prefix and source.endswith(prefix[0]) and any(c.isalpha() for c in prefix[0])
                and _tokens(prefix[0]) == _tokens(first)):
            return source[:-prefix.end()], head[:-1].rstrip(), round(other.text_box[1])
    return source, text, bottom


def _term_lines(source, text, slots):
    """항 안의 줄바꿈만 폭으로 고른다. 줄마다 표지가 맞고 보호한 어절을 가르지 않아야 한다."""
    if not 1 <= len(slots) <= _MAX_ROWS or not any(c.isdigit() for c in text):
        return
    # 원문에 개행이 있으면 항 안의 실제 줄을 쓰고, 없을 때만 폭으로 복원한다.
    original = source.splitlines() if "\n" in source else _source_parts(source, slots)
    if not original or len(original) != len(slots) or _tokens(source) != _tokens(text):
        return
    if "\n" in text:
        lines = text.split("\n")
    else:
        lines = split_for_rows(text, [s.box[2] - s.box[0] for s in slots])
    if not lines or len(lines) != len(slots) or not all(lines):
        return
    if any(_tokens(src) != _tokens(line) for src, line in zip(original, lines)):
        return
    tight = tight_boundaries(text)
    cuts = np.cumsum([len("".join(line.split())) for line in lines[:-1]])
    if any(tight.get(pos, 0) >= phrase_rules.GUARD_MIN_WEIGHT for pos in cuts):
        return
    wrapped = "\n".join(lines)
    if not count_name_breaks(text, wrapped) and not count_name_halvings(text, wrapped):
        return lines


def _stacked_terms(page, element, drawn):
    """연산자가 한 줄씩 차지하는 식. 항마다 원문 줄 폭과 숫자·영문 순서를 대조한다."""
    source, text = element.original_text or "", element.translated_text
    if not _OPERATOR.search(source) or not any(c.isdigit() for c in source) or "\r" in source:
        return
    source, text, bottom = _shared_tail(page, element, drawn, source, text)
    terms, parts = _OPERATOR.split(source), _OPERATOR.split(text)
    if not all(p.strip() for p in terms + parts) or "\t" in text:
        return
    operators = unicodedata.normalize("NFKC", "".join(terms[1::2]))
    if not operators or operators != unicodedata.normalize("NFKC", "".join(parts[1::2])):
        return
    x, y, right, _ = map(round, element.text_box)
    slot_result = _stacked_slots(page, x, y, right, bottom, _reads_across=_reads_across)
    if slot_result is None:
        return
    slots, marks = slot_result
    if len(marks) != len(operators):
        return
    if "\n" in source:
        rows = [line.strip() for line in source.splitlines()]
        if len(rows) != len(slots) or not all(rows) or [rows[i] for i in marks] != terms[1::2]:
            return
    matched = []
    for i, (before, after) in enumerate(pairwise([-1, *marks, len(slots)])):
        group = slots[before+1:after]
        lines = _term_lines(terms[2*i].strip(), parts[2*i].strip(), group)
        if not lines:
            return
        matched.extend(zip(group, lines))
        if after < len(slots):
            matched.append((slots[after], parts[2*i+1]))
    if "\n" in text and text.split("\n") != [line for _, line in matched]:
        return
    return matched


def _expanded_stacked_terms(page, element, drawn):
    """원고의 독립된 기호 행과 크게 벌어진 행을 찾고 원문과 번역의 경계를 대조한다."""
    source, text = element.original_text or "", element.translated_text
    if not source or "\r" in source or element.furigana:
        return
    if not _tokens(source) and not ("\n" in source and "\n" in text):
        return
    bottom = round(element.text_box[3])
    if _ROW_OPERATORS.search(source):
        source, text, bottom = _shared_tail(page, element, drawn, source, text)
    terms, parts = _ROW_OPERATORS.split(source), _ROW_OPERATORS.split(text)
    if not all(p.strip() for p in terms + parts) or "\t" in text:
        return
    operators = unicodedata.normalize("NFKC", "".join(terms[1::2]))
    if operators != unicodedata.normalize("NFKC", "".join(parts[1::2])):
        return
    x, y, right, _ = map(round, element.text_box)
    slot_result = _stacked_slots(page, x, y, right, bottom, _reads_across=_reads_across)
    if slot_result is None:
        return
    slots, marks = slot_result
    if not operators:
        # 이웃한 줄 사이가 양쪽 획 높이보다 넓고 원문과 번역의 경계가 대응할 때만 나눈다.
        if marks or not 2 <= len(slots) <= _MAX_ROWS:
            return
        if any(b[1] - a[3] <= max(a[3] - a[1], b[3] - b[1])
               for a, b in pairwise(s.box for s in slots)):
            return
        lines, _ = _matched_parts(source, text, slots)
        if lines and ("\n" not in text or lines == text.split("\n")):
            return list(zip(slots, lines))
        return
    if len(marks) != len(operators):
        return
    if "\n" in source:
        rows = [line.strip() for line in source.splitlines()]
        if len(rows) != len(slots) or not all(rows) or [rows[i] for i in marks] != terms[1::2]:
            return
    matched = []
    for i, (before, after) in enumerate(pairwise([-1, *marks, len(slots)])):
        group = slots[before+1:after]
        lines = _term_lines(terms[2*i].strip(), parts[2*i].strip(), group)
        if not lines:
            return
        matched.extend(zip(group, lines))
        if after < len(slots):
            matched.append((slots[after], parts[2*i+1]))
    if "\n" in text and text.split("\n") != [line for _, line in matched]:
        return
    return matched


def _separate_text(page, element, rendered, drawn, expanded=False):
    plan, text = rendered.plan, element.translated_text or ""
    look = element.look or {}
    if (rendered.layer is None or element.line_box or element.user_edited or element.unsure_reading
            or plan.vertical or plan.angle or len(text.split()) < 2
            or abs(element.angle) > config.MIN_ROTATION_ANGLE or look.get("item_looks") or look.get("item_edge")
            or element.break_marks or "\r" in text
            or "".join(plan.text.split()) != "".join(text.split())):
        return None, "existing"
    if not look.get("row_looks") and (expanded or _OPERATOR.search(text)):
        find_stacked = _expanded_stacked_terms if expanded else _stacked_terms
        matched = find_stacked(page, element, drawn)
        if matched:
            return matched, "stacked"
    if not _reads_across(element.text_box, element.angle):
        return None, "existing"
    slots = separate_slots(page.image_rgb, element)
    if not slots:
        return None, "geometry"
    parts, reason = _matched_parts(element.original_text or "", text, slots)
    if not parts:
        return None, reason
    if "\n" in text:
        lines = [" ".join(part for slot, part in zip(slots, parts) if slot.row == i)
                 for i in range(slots[-1].row + 1)]
        if lines != text.split("\n"):
            return None, "breaks"
    return list(zip(slots, parts)), reason


def _support(rendered):
    if rendered.layer is not None:
        bounds = rendered.layer.getchannel("A").getbbox()
        if bounds:
            return tuple(v + (rendered.paste_x, rendered.paste_y)[i % 2] for i, v in enumerate(bounds))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
support = _support


def _inside(box, outer):
    return _box_inside(box, outer)

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
inside = _inside


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
overlaps = _overlaps


def _piece_look(page, element, slot):
    """조각의 채움과 지운 바탕의 밝기 차이를 대조하고, 별도 측정된 모양과 충돌하면 보류한다."""
    look = element.look or {}
    rows = color_row_looks(page, look)
    if rows:
        look = rows[slot.row] or {}
    x, y, r, b = slot.box
    h = b - y
    a, t = max(0, x-h//2), max(0, y-h//2)
    crop = page.image_rgb[t:b+h//2, a:r+h//2]
    mask = np.zeros(crop.shape[:2], np.uint8)
    mask[y-t:b-t, x-a:r-a] = slot.mask
    measured = measure_text_look(crop, mask, h, freeform=True, polarity=look.get("polarity") if look.get("basis") == "model" else None)
    if measured.get("basis") not in (None, "ink"):
        if look.get("polarity") and measured["polarity"] != look["polarity"]:
            return
        if look.get("outline") and not measured.get("outline"):
            return
        look = {**look, **measured}
    return {k: v for k, v in look.items() if k not in ("rows", "row_looks")}


def _surface(gray, box, layer, previous):
    """지운 바탕에서 가로·세로로 이어진 선과 바탕 밝기가 달라지는 자리를 검사한다."""
    x, y, r, b = box
    patch = gray[y:b, x:r].astype(np.float32)
    sigma = max(_ART_BLUR_MIN_PX, layer.plan.font_size * _ART_BLUR_EM)
    smooth = cv2.GaussianBlur(patch, (0, 0), sigma)
    base = float(np.median(smooth))
    art = np.abs(smooth - base) > _ART_LUMA_GAP
    lines = np.zeros_like(art)
    length = min(_RULE_LENGTHS)
    a, t = max(0, x-length), max(0, y-length)
    area = gray[t:b+length, a:r+length]
    for direction in (area < base - _ART_LUMA_GAP, area > base + _ART_LUMA_GAP):
        for shape in ((1, length), (length, 1)):
            rules = cv2.morphologyEx(direction.astype(np.uint8), cv2.MORPH_OPEN, np.ones(shape, np.uint8))
            lines |= rules[y-t:b-t, x-a:r-a] > 0

    def coverage(render):
        alpha = Image.new("L", (r-x, b-y))
        alpha.paste(render.layer.getchannel("A"), (render.paste_x-x, render.paste_y-y))
        return np.asarray(alpha)

    old, new = coverage(previous), coverage(layer)
    if np.any(lines & (new > 0)):
        return False
    # 바탕과 밝기가 다른 연결 영역마다 번짐과 본획이 덮는 넓이가 늘지 않아야 한다.
    count, labels = cv2.connectedComponents(art.astype(np.uint8))
    for threshold in (1, qa.INK_ALPHA_THRESHOLD):
        before = np.bincount(labels[old >= threshold], minlength=count)
        after = np.bincount(labels[new >= threshold], minlength=count)
        if np.any(after[1:] > before[1:]):
            return False
    return True

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
surface = _surface


def _fit_piece(ground, gray, page, piece, previous, row, tallest, occupied, force=None):
    """조각 크기로 테와 획을 다시 정하고, 벽과 시작점에 맞춘 실제 알파 전체를 검사한다."""
    x, y, r, b = piece.text_box
    plan = previous.plan
    cap = min(int(plan.font_size), _piece_size_cap(piece))
    floor = max(config.MIN_READABLE_TEXT_SIZE, policy_floor_size(piece.line_ink),
                math.ceil(_PIECE_FLOW_FLOOR * plan.font_size * piece.line_ink / tallest))
    sizes = [force] if force else range(cap, floor - 1, -1)
    for attempt, size in enumerate(sizes, 1):
        if size < floor or size > cap:
            return
        sized = piece.copy_with(font_size=size)
        prepared, font, style = freeform_setup(ground, sized, page_dialogue_px(page))
        if font != plan.font_path or style.color != plan.style.color:
            return
        geometry = resolve_freeform_geometry(prepared, page_gray=gray, neighbors=occupied)
        candidate = place_freeform_plan(prepared, geometry, piece.translated_text, size, False,
                                        font, style, [], ground.size)
        candidate = follow_rim(candidate, sized)
        pad = math.ceil(candidate.style.stroke_width)
        # 원고 획 높이는 그대로 두고 행간과 테가 차지할 여백만 줄 안에서 더 쓴다.
        margin = pad + math.ceil(piece.line_ink * max(0, candidate.style.line_spacing - 1) / 2)
        box = max(row[0], x-pad), max(row[1], y-margin), min(row[2], r+pad), min(row[3], b+margin)
        layer = qa.render_plan(candidate)
        support = _support(layer)
        if not layer.ink_bbox or not support:
            return
        a, t, c, u = support
        if c-a > box[2]-box[0] or u-t > box[3]-box[1]:
            continue
        if u-t > piece.line_ink + 2*pad and layer.ink_bbox[3] - layer.ink_bbox[1] > piece.line_ink:
            continue
        # 정렬한 글의 알파 경계를 자리 안으로 옮긴다.
        dx = max(box[0]-a, min(0, box[2]-c))
        edge = piece.look.get("item_edge")
        if edge:
            dx = round(edge[1]) - (layer.ink_bbox[0] if edge[0] == "left" else layer.ink_bbox[2])
        elif (candidate.anchor == "lm" and dx < 0) or (candidate.anchor == "rm" and dx > 0):
            continue
        dy = (y+b-t-u)//2
        layer = layer.shifted(dx, dy)
        support = _support(layer)
        if (not _inside(support, box) or any(_overlaps(support, rect) for rect in occupied)
                or not _surface(gray, box, layer, previous) or qa.legible(ground, layer) is not layer):
            continue
        return layer, attempt, box


def _original_piece(page, slot, row, matched, plan, part):
    x, y, r, b = slot.box
    # 쉼표처럼 획 대역을 넘는 부호까지 원고 행 안에서 복원한다.
    margin = (b-y)//2
    left, right = max(row[0], x-margin), min(row[2], r+margin)
    for other, _ in matched:
        if other.row == slot.row and other.box[2] <= x:
            left = max(left, (other.box[2]+x)//2)
        if other.row == slot.row and other.box[0] >= r:
            right = min(right, (other.box[0]+r)//2)
    box = left, row[1], right, row[3]
    crop = Image.fromarray(page.image_rgb[row[1]:row[3], left:right]).convert("RGBA")
    kept = replace(plan, text=part, font_size=b-y, center_x=(x+r)/2, center_y=(y+b)/2)
    layer = qa.RenderedText(kept, crop, left, row[1], box, slot.mask > 0, (x-left, y-row[1]))
    return layer, box


def _try_slots(page, element, previous, matched, others, ground, stacked, placed=None):
    plan = previous.plan
    operator = _OPERATOR if placed is None else _ROW_OPERATORS
    occupied = [b.bubble_box for b in page.speech_bubbles] + list(page.untouched_boxes)
    # 이미 나눈 상자는 원래 외곽 대신 확정된 조각의 자리와 실제 알파를 비운다.
    for t in page.freeform_texts:
        if t is not element:
            occupied.extend([t.text_box] if placed is None else placed.get(id(t), [t.text_box]))
    occupied.extend(filter(None, map(_support, others)))
    gray = np.asarray(ground.convert("L"))
    rows = (element.look or {}).get("rows") or [element.text_box]
    tallest = max(s.box[3] - s.box[1] for s, _ in matched)
    outer = tuple(map(round, element.text_box))
    row_counts = Counter(s.row for s, _ in matched)
    prepared, sizes = [], {}
    terms = [s.box for s, part in matched if not operator.fullmatch(part)]
    edge = _shared_edge(terms) if stacked else None
    if placed is not None and edge and not all(left <= edge[1] <= right for left, _, right, _ in terms):
        edge = None
    for slot, part in matched:
        x, y, r, b = slot.box
        raw = outer if stacked else tuple(map(int, rows[slot.row]))
        row = max(outer[0], raw[0]), max(outer[1], raw[1]), min(outer[2], raw[2]), min(outer[3], raw[3])
        if not slot.mask.any():
            return None, "empty"
        look = _piece_look(page, element, slot)
        if look is None or not _inside(slot.box, row):
            return None, "look"
        delta = page.image_rgb[y:b, x:r].astype(float).mean(2) - gray[y:b, x:r]
        signal = float(np.median(delta[slot.mask > 0]))
        light = sum(plan.style.color[:3]) > 3 * 128
        if (signal if light else -signal) < _ART_LUMA_GAP:
            return None, "contrast"
        piece = element.copy_with(text_box=list(slot.box), line_box=list(row) if row_counts[slot.row] > 1 else None,
                                  line_ink=b-y,
                                  line_mid=(y+b)/2, translated_text=part, break_marks=None, look=look)
        if numeric_label(part):
            if stacked and placed is not None:
                # 상자 전체가 아닌 위아래 행간의 중간까지만 원고를 복원한다.
                top = (matched[slot.row-1][0].box[3]+y)//2 if slot.row else row[1]
                end = (b+matched[slot.row+1][0].box[1])//2 if slot.row+1 < len(matched) else row[3]
                row = row[0], top, row[2], end
            layer, box = _original_piece(page, slot, row, matched, plan, part)
            prepared.append((piece, None, row, layer, 0, box))
            continue
        if edge and not operator.fullmatch(part):
            piece.look = {**look, "item_edge": edge}
        fit = _fit_piece(ground, gray, page, piece, previous, row, tallest, occupied)
        if not fit:
            return None, "fit"
        group = bool(operator.fullmatch(part)) if stacked else (slot.row, b-y)
        sizes[group] = min(sizes.get(group, plan.font_size), fit[0].plan.font_size)
        prepared.append((piece, group, row, *fit))
    result = []
    for piece, group, row, layer, attempts, box in prepared:
        if group is not None and layer.plan.font_size != sizes[group]:
            fit = _fit_piece(ground, gray, page, piece, previous, row, tallest, occupied, sizes[group])
            if not fit:
                return None, "size"
            layer, extra, box = fit
            attempts += extra
        check = qa.evaluate(layer, qa.QAContext(ground.size, safe_rect=box, occupied=others))
        if not check.ok or any(_overlaps(_support(layer), rect) for rect in occupied):
            return None, "qa"
        occupied.append(_support(layer))
        result.append((piece, layer, attempts, check, box))
    return result, "placed"


def _replay(background, drawn):
    return _replay_ordered_layers(background, drawn, lambda value: Image.fromarray(value),
                                  lambda image, item: qa.composite(image, item))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
replay = _replay


def _mark(mask, layer):
    if layer.layer is not None:
        alpha = layer.layer.getchannel("A")
        mask.paste(255, (layer.paste_x, layer.paste_y), alpha.point(lambda a: 255 if a else 0))


def place_separate_rows(background, image, report, drawn, screen_rows, *, expanded=False):
    """자동 합성 순서가 재현되고 대상 이외의 화소가 보존될 때만 작업 사본과 검수 결과를 교체한다."""
    page = report.page
    if page.image_rgb is None:
        return image, drawn
    ground, result, changes = None, [], []
    counts = Counter(page.line_keys.values())
    decisions = report.row_decisions
    placed_boxes = {} if expanded else None
    for at, (kind, index, layer) in enumerate(drawn):
        result.append((kind, index, layer))
        if kind != "freeform":
            continue
        element = page.freeform_texts[index]
        line = page.line_keys[id(element)]
        source = page.copied_from[id(element)]
        if ((index in screen_rows and (element.look or {}).get("rows")) or source.user_edited
                or line.startswith("b") or counts[line] != 1 or source.line_box
                or source.translated_text != element.translated_text):
            decisions[line] = "existing"
            continue
        matched, decisions[line] = _separate_text(page, element, layer, drawn, expanded)
        if not matched:
            continue
        if ground is None:
            if not np.array_equal(np.asarray(_replay(background, drawn)), np.asarray(image)):
                decisions[line] = "replay"
                return image, drawn
            ground = Image.fromarray(background)
        others = tuple(o for _, _, o in result[:-1] + drawn[at+1:])
        stacked = decisions[line] == "stacked"
        pieces, decisions[line] = _try_slots(page, element, layer, matched, others, ground, stacked, placed_boxes)
        if not pieces:
            continue
        entries = [e for e in report.elements if (e.kind, e.index) == (kind, index)]
        if len(entries) != 1:
            decisions[line] = "report"
            continue
        start = len(page.freeform_texts) + len(result) - at - 1
        slots = [index, *range(start, start + len(pieces)-1)]
        if placed_boxes is not None:
            placed_boxes[id(element)] = [piece[0].text_box for piece in pieces]
        changes.append((element, line, source, entries[0], slots, pieces, layer))
        result[-1:] = [(kind, i, p[1]) for i, p in zip(slots, pieces)]
    if not changes:
        return image, drawn
    after = _replay(background, result)
    allowed = Image.new("L", image.size)
    for *_, pieces, previous in changes:
        _mark(allowed, previous)
        for piece in pieces:
            _mark(allowed, piece[1])
    delta = (np.asarray(after) != np.asarray(image)).any(axis=2)
    if np.any(delta & (np.asarray(allowed) == 0)):
        for _, line, *_ in changes:
            decisions[line] = "outside"
        return image, drawn
    for element, line, source, entry, slots, pieces, _ in changes:
        del page.line_keys[id(element)], page.copied_from[id(element)]
        entries, details = [], []
        for n, (index, (piece, placed, attempts, check, box)) in enumerate(zip(slots, pieces)):
            page.freeform_texts[index:index+1] = [piece]
            page.line_keys[id(piece)], page.copied_from[id(piece)] = line, source
            entries.append(replace(entry, index=index, text_preview=f"{line}.{n}", strategy="separate_rows",
                                   plan_after=placed.plan, final=check, renders=attempts))
            details.append(dict(index=n, size=int(placed.plan.font_size), box=piece.text_box, safe=box,
                                support=_support(placed), ink=placed.ink_bbox, clipped=check.clipped_px,
                                outside=check.outside_px, collision=check.collision_px))
        report.pieces[line] = details
        pos = next(i for i, item in enumerate(report.elements) if item is entry)
        report.elements[pos:pos+1] = entries
    return after, result
