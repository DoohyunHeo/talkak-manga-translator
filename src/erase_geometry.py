"""페이지와 말풍선 상자에 맞춰 지우기 좌표를 재는 계산."""

import re

import cv2
import numpy as np


def clip_coords_to_image(image, coords):
    """텍스트 박스를 이미지 경계로 자르고, 유효하지 않으면 None을 반환합니다."""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = coords
    x1 = max(0, min(img_w, int(np.floor(x1))))
    y1 = max(0, min(img_h, int(np.floor(y1))))
    x2 = max(0, min(img_w, int(np.ceil(x2))))
    y2 = max(0, min(img_h, int(np.ceil(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def bubble_crop_box(image_rgb, bubble_box):
    """_absorb_residual_ink가 보는 말풍선 크롭과 같은 (x1, y1, x2, y2), 너무 작으면 None."""
    img_h, img_w = image_rgb.shape[:2]
    x1, y1 = max(0, int(bubble_box[0])), max(0, int(bubble_box[1]))
    x2, y2 = min(img_w, int(bubble_box[2])), min(img_h, int(bubble_box[3]))
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 8 else None


def box_overhang(text_box, bubble_box):
    """글자 상자가 말풍선 상자의 네 변을 넘어 나간 길이 가운데 가장 큰 값 (px)."""
    return max(bubble_box[0] - text_box[0], bubble_box[1] - text_box[1],
               text_box[2] - bubble_box[2], text_box[3] - bubble_box[3])


def expand_box_within(text_box, pad, outer_box=None, border_keep=2):
    """텍스트 박스를 pad만큼 넓히되, outer_box(말풍선) 테두리는 침범하지 않습니다.

    탐지 박스가 글자에 빠듯하면 가장자리에 글자가 미세하게 남아 인페인팅 시
    검은 노이즈가 생기므로 넉넉하게 확장한다. 단:
    - 말풍선 테두리 안쪽 border_keep px까지만 확장 (테두리 선 보존)
    - 어떤 경우에도 원래 텍스트 박스보다 작아지지 않음 (잔상 방지 우선)
    """
    x1, y1, x2, y2 = (float(v) for v in text_box[:4])
    ex1, ey1, ex2, ey2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    if outer_box is not None:
        ox1, oy1, ox2, oy2 = (float(v) for v in outer_box[:4])
        ex1 = max(ex1, ox1 + border_keep)
        ey1 = max(ey1, oy1 + border_keep)
        ex2 = min(ex2, ox2 - border_keep)
        ey2 = min(ey2, oy2 - border_keep)
    return [min(ex1, x1), min(ey1, y1), max(ex2, x2), max(ey2, y2)]


# 글자 상자가 곁의 얼굴·손·사물까지 덮으면 글자 모양 모델은 그 그림 선도 글자로 보고, 상자째 칠하는 말풍선에서는 그림이
# 네모나게 사라진다. 그림을 지키려면 글자를 하나도 놓치지 않았다는 확인이 먼저다 — 그림에 붙어 한 덩어리가 된 글자가 있으면
# 원문이 남는다. 그래서 글줄의 글자 칸을 세어 판독한 글자 수와 꼭 같을 때만, 글줄 밖의 그림을 지킨다
_ART_MIN_CELLS = 3      # 이보다 짧은 글은 칸 수가 우연히 맞을 수 있다
_ART_MIN_OUTSIDE = 0.25 # 덩어리 넓이 가운데 글자 상자 밖에 있는 몫
_ART_MIN_LENGTH = 2.0   # 덩어리의 긴 변(글자 크기의 배) — 옆 글자나 번호 딱지는 이보다 짧다
ART_MIN_INK = 12        # 지킬 화소가 이보다 적으면 그대로 둔다
_ART_MAX_COVER = 0.4    # 글줄 밖을 이만큼 넘게 덮은 덩어리는 그림이 아니라 어두운 바탕이다
_CELL_MAX_CUT = 0.2     # 칸 경계에 걸린 먹이 평균 먹의 이 비율을 넘으면 칸을 잘못 나눈 것이다
_ROW_SIDE, _ROW_END = 0.12, 0.2  # 글줄 옆과 끝에 두는 여유(글자 크기의 배)
_RUBY_WIDTH = 0.6       # 한자 곁 덧말 자리의 폭(글자 크기의 배)
_CELL_MIN_FILL = 0.35   # 한자가 든 칸은 먹이 칸 길이의 이만큼은 걸쳐야 한다
# 칸을 세지 못하는 글(손글씨·기울인 글·짧은 글)은 글자 모양 가운데 나머지 글자와 뚝 떨어진 작은 조각만 본다. 그 밑의 먹이 거의
# 상자 밖에 있는 긴 그림이면 그림의 끝자락이 글자로 읽힌 것이다. 어두운 그림 위에 테두리를 두르고 쓴 점·줄표는 테두리 안에 제
# 먹이 따로 있으므로 조각의 먹이 거의 모두 그림에 속할 때만 본다
_STRAY_GAP = 0.2         # 나머지 글자 모양까지의 거리(글자 크기의 배)
_STRAY_MAX_SHARE = 0.2   # 글자 모양 전체에서 조각의 몫
_STRAY_MIN_OUTSIDE = 0.6 # 조각 밑 먹 덩어리의 넓이 가운데 글자 상자 밖에 있는 몫
_STRAY_MIN_DRAWN = 0.9   # 조각의 먹 가운데 그런 그림에 속한 몫
_STRAY_STAND_OUT = 40    # 짙은 바탕 위의 글자는 둘레의 가운데 밝기보다 이만큼 어둡다
_KANJI = re.compile("[\u3005\u3400-\u4dbf\u4e00-\u9fff]")


def _cell_text(text):
    """원문을 글자 칸마다 한 글자로 줄인다. 겹친 느낌표·물음표와 점 줄은 한 칸에 쓴다."""
    text = "".join((text or "").split())
    return re.sub(r"[.．・･]{2,}", "…", re.sub(r"[!！?？‼⁇⁈⁉]+", "!", text))


def _ink_pieces(dark, own, glyph):
    """먹 덩어리마다 (번호 그림, 통계, 상자 밖으로 이어지는가, 그런 그림에 둘러싸였는가, 홀로 선 글자인가)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    area = stats[:, 4]
    inside = np.bincount(labels[own][dark[own]], minlength=count)
    seen = np.bincount(labels[own][dark[own] & glyph], minlength=count)
    crossing = (inside > 0) & (area - inside >= _ART_MIN_OUTSIDE * area) & (area >= 20)
    crossing[0] = False
    top, left, bottom, right = own[0].start, own[1].start, own[0].stop, own[1].stop
    around = ((stats[:, 0] <= left) & (stats[:, 1] <= top)
              & (stats[:, 0] + stats[:, 2] >= right) & (stats[:, 1] + stats[:, 3] >= bottom))
    held = np.zeros(count, bool)
    ring = crossing & ~around  # 글 전체를 두른 칸선·말풍선 선 안의 것은 그림의 일부가 아니다
    if ring.any():
        contours, _ = cv2.findContours(ring[labels].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros(dark.shape, np.uint8)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        held = (np.bincount(labels[dark & (filled > 0)], minlength=count) == area) & ~crossing
        held[0] = False
    letters = (seen >= 0.5 * np.maximum(1, area)) & ~crossing & ~held
    letters[0] = False
    return labels, stats, crossing, held, letters


def _letter_columns(labels, stats, letters, own, glyph, size):
    """맨 윗줄 첫 글자들에서 세로 글줄을 잡아 내려간다 → [(왼쪽, 오른쪽, 위, 아래, 줄마다 먹)]."""
    inner, (top, left) = labels[own], (own[0].start, own[1].start)
    ids = np.flatnonzero(letters & (np.maximum(stats[:, 2], stats[:, 3]) >= 0.12 * size))
    chosen = np.zeros(len(stats), bool)
    chosen[ids] = True
    ink = chosen[inner] & glyph
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        return []
    used = np.flatnonzero(ink[rows[0]:rows[0] + int(round(0.95 * size))].any(axis=0))
    heads = []
    for run in np.split(used, np.flatnonzero(np.diff(used) > 1) + 1):
        if heads and run[-1] + 1 - heads[-1][0] <= 1.08 * size:  # 좌우로 갈라진 글자는 한 칸 안에서 합친다
            heads[-1][1] = run[-1] + 1
        else:
            heads.append([run[0], run[-1] + 1])
    columns = []
    for start, stop in heads:
        if stop - start < 0.45 * size:  # 덧말
            continue
        low, high = (start + stop) / 2 - 0.62 * size, (start + stop) / 2 + 0.62 * size
        members = ids[(stats[ids, 0] - left >= low) & (stats[ids, 0] + stats[ids, 2] - left <= high)]
        chosen[:] = False
        chosen[members] = True
        nearby = slice(max(0, int(low)), int(high) + 1)
        column = chosen[inner[:, nearby]] & glyph[:, nearby]
        profile = column.sum(axis=1)
        rows = np.flatnonzero(profile)
        if not len(rows):
            continue
        breaks = np.flatnonzero(np.diff(rows) > size)  # 한 칸 넘게 비면 글줄이 끝난 것이다
        end = int(rows[breaks[0]] if len(breaks) else rows[-1]) + 1
        across = np.flatnonzero(column[rows[0]:end].any(axis=0)) + nearby.start
        columns.append((int(across[0]), int(across[-1]) + 1, int(rows[0]), end, profile[rows[0]:end]))
    return columns


def _columns_cells(columns, size):
    """칸 경계에 먹이 가장 적게 걸리는 글자 간격을 골라 칸 수를 센다 → (경계에 걸린 먹의 비율, 간격, 글줄마다 칸 수)."""
    mean_ink = sum(profile.sum() for *_, profile in columns) / sum(len(profile) for *_, profile in columns)
    steps = np.arange(0.84 * size, 1.35 * size, 0.25)
    cut_ink, cells = np.zeros(len(steps), int), []
    for *_, profile in columns:
        count = np.maximum(1, np.ceil((len(profile) - 0.2 * steps) / steps).astype(int))
        cells.append(count)
        nth = np.arange(1, count.max())
        # (간격, 경계를 조금씩 옮긴 자리, 경계) — 글줄 밖과 칸 수를 넘는 경계는 먹이 없는 맨 끝을 본다
        cuts = np.round((nth + np.arange(-0.12, 0.13, 0.04)[:, None]) * steps[:, None, None]).astype(int)
        cuts = np.where(nth < count[:, None, None], np.minimum(cuts, len(profile)), len(profile))
        cut_ink += np.append(profile, 0)[cuts].sum(axis=2).min(axis=1)
    edges = sum(cells) - len(cells)
    cut = np.divide(cut_ink, edges, out=np.zeros(len(steps)), where=edges > 0) / mean_ink
    usual = max(right - left for left, right, *_ in columns) / 0.94  # 가장 넓은 글자는 한 칸을 거의 채운다
    fair = np.flatnonzero(cut <= cut.min() + 0.06)
    best = fair[np.argmin(np.abs(steps[fair] - usual))]
    return cut[best], steps[best], [int(count[best]) for count in cells]


def _cells_filled(columns, step, cells, text, sideways):
    """한자를 놓을 칸마다 먹이 충분히 걸치는가. 빈 자리까지 칸으로 세어 글자 수가 우연히 맞은 것을 거른다."""
    order = range(len(columns)) if sideways else reversed(range(len(columns)))
    read = 0
    for index in order:
        profile = columns[index][4]
        for cell in range(cells[index]):
            if _KANJI.match(text[read + cell]) and text[read + cell] not in "一二三":
                rows = np.flatnonzero(profile[int(cell * step):int((cell + 1) * step) + 1])
                if not len(rows) or rows[-1] - rows[0] + 1 < _CELL_MIN_FILL * step:
                    return False
        read += cells[index]
    return True


def _text_rows(columns, step, cells, text, shape, size, sideways):
    """글줄 자리와 글줄 끝에서 한 글자 더 간 자리 → 상자 크기 bool 둘. 한자 곁의 덧말 자리도 글줄로 본다."""
    rows, beyond = np.zeros(shape, bool), np.zeros(shape, bool)
    side, end, ruby = _ROW_SIDE * size, _ROW_END * size, _RUBY_WIDTH * size
    order = range(len(columns)) if sideways else reversed(range(len(columns)))  # 세로글은 오른쪽 글줄부터 읽는다
    read = 0
    for index in order:
        start, stop, first, last, _ = columns[index]
        across = slice(max(0, int(start - side)), int(stop + side) + 1)
        rows[max(0, int(first - end)):int(last + end) + 1, across] = True
        beyond[max(0, int(first - size)):int(last + size) + 1, across] = True
        beside = slice(max(0, int(start - ruby)), start) if sideways else slice(stop, int(stop + ruby) + 1)
        for cell in range(cells[index]):
            if _KANJI.match(text[read + cell]):  # 덧말은 한자 한 칸보다 길게 넘치기도 한다
                top = first + (cell - 0.4) * step
                rows[max(0, int(top)):int(top + 1.8 * step) + 1, beside] = True
        read += cells[index]
    return rows, beyond & ~rows


def _cut_letters(inner, large, rows, beyond, size):
    """글줄 바로 끝에 글자만 한 폭으로 놓인 큰 덩어리 — 칸선에 붙어 판독이 놓친 글자일 수 있다."""
    outside = np.bincount(inner[~rows], minlength=len(large))
    suspects = large & (outside > 0) & (np.bincount(inner[beyond], minlength=len(large)) >= 0.5 * outside)
    for piece in np.flatnonzero(suspects):
        across = np.flatnonzero(((inner == piece) & ~rows).any(axis=0))
        suspects[piece] = across[-1] - across[0] < 1.3 * size
    return suspects


def _joined_to_edge(art):
    """상자 가장자리까지 이어진 그림 조각과, 그 조각들이 두른 자리에 든 것만 남긴다."""
    count, labels = cv2.connectedComponents(art.astype(np.uint8), connectivity=8)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    joined, reach = np.isin(labels, edge[edge > 0]), np.zeros(art.shape, np.uint8)
    for contour in cv2.findContours(joined.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        cv2.fillConvexPoly(reach, cv2.convexHull(contour), 1)
    return joined | art & (reach > 0)


def _on_dark_ground(gray, part):
    """조각이 짙은 바탕 위에 따로 선 글자인가 — 둘레보다 뚜렷이 어둡고, 그만큼 어두운 화소가 조각 밖으로 이어지지 않는다."""
    grown = lambda reach: cv2.dilate(part.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
    ink, around = np.median(gray[part & (gray < 128)]), gray[grown(4) & ~grown(2)]
    ground = np.median(around)
    return ground - ink >= _STRAY_STAND_OUT and not (around < min(128, (ink + ground) / 2)).any()


def stray_art(gray, box, glyph, font_size):
    """글자 모양에서 나머지 글자와 떨어진 채 상자 밖의 그림으로 이어지는 조각 → 상자 크기 bool. 없으면 None."""
    if glyph is None or not font_size:
        return None
    count, pieces, piece_stats, _ = cv2.connectedComponentsWithStats(glyph.astype(np.uint8), connectivity=8)
    small = [piece for piece in range(1, count)
             if ART_MIN_INK <= piece_stats[piece, 4] <= _STRAY_MAX_SHARE * np.count_nonzero(glyph)]
    if not small:
        return None
    x1, y1, x2, y2 = box
    reach = max(x2 - x1, y2 - y1) // 2
    left, top = max(0, x1 - reach), max(0, y1 - reach)
    near = gray[top:y2 + reach, left:x2 + reach]
    own = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((near < 128).astype(np.uint8), connectivity=8)
    inner, area = labels[own], stats[:, 4]
    inside = np.bincount(inner.ravel(), minlength=len(stats))
    drawn = ((area - inside >= _STRAY_MIN_OUTSIDE * area) & (np.maximum(stats[:, 2], stats[:, 3]) >= _ART_MIN_LENGTH * font_size)
             & (inside <= _ART_MAX_COVER * glyph.size))
    drawn[0] = False
    stray = np.zeros(glyph.shape, bool)
    for piece in small:
        part = pieces == piece
        ink = np.bincount(inner[part], minlength=len(stats))
        ink[0] = 0
        if ink.sum() < ART_MIN_INK or ink[drawn].sum() < _STRAY_MIN_DRAWN * ink.sum():
            continue
        whole = np.zeros(near.shape, bool)
        whole[own] = part
        if (cv2.distanceTransform((part | ~glyph).astype(np.uint8), cv2.DIST_L2, 5)[part].min() >= _STRAY_GAP * font_size
                and not _on_dark_ground(near, whole)):
            stray |= part
    return stray if stray.any() else None


def art_beside_text(gray, box, glyph, font_size, text, painted=False):
    """글자 상자가 덮은 그림 → (그림 화소, 글줄 자리) 상자 크기 bool. 지킬 그림이 없거나 글자를 다 찾았다고 못 보면 None.

    painted: 둘레를 종이색으로 칠해 지우는 글인가 — 상자 가장자리에 닿지 않고 끊긴 그림 조각은 빼지 않는다.
    """
    expected = _cell_text(text)
    if glyph is None or not font_size or len(expected) < _ART_MIN_CELLS:
        return None
    x1, y1, x2, y2 = box
    reach = max(x2 - x1, y2 - y1) // 2
    left, top = max(0, x1 - reach), max(0, y1 - reach)
    dark = gray[top:y2 + reach, left:x2 + reach] < 128
    own = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
    labels, stats, crossing, held, letters = _ink_pieces(dark, own, glyph)
    large = crossing & (np.maximum(stats[:, 2], stats[:, 3]) >= _ART_MIN_LENGTH * font_size)
    if not large.any():
        return None
    best = None
    for flip in (False, True):  # 가로글은 뒤집어 세로글처럼 본다
        if flip:
            labels, glyph, own, stats = labels.T, glyph.T, own[::-1], stats[:, [1, 0, 3, 2, 4]]
        columns = _letter_columns(labels, stats, letters, own, glyph, font_size)
        if not columns or max(right - left for left, right, *_ in columns) > 1.25 * font_size:
            continue
        cut, step, cells = _columns_cells(columns, font_size)
        if max(cells) < 2 or sum(cells) != len(expected) or cut > _CELL_MAX_CUT or best is not None and cut >= best[0]:
            continue  # 글줄마다 한 칸뿐이면 글 방향을 거꾸로 본 것이다
        if not _cells_filled(columns, step, cells, expected, flip):
            continue
        inner = labels[own]
        rows, beyond = _text_rows(columns, step, cells, expected, glyph.shape, font_size, flip)
        cover = np.bincount(inner[~rows], minlength=len(stats)) / max(1, np.count_nonzero(~rows))
        pieces = (large | held) & (cover <= _ART_MAX_COVER) & ~_cut_letters(inner, large, rows, beyond, font_size)
        art = pieces[inner] & ~rows
        best = (cut, art.T, rows.T) if flip else (cut, art, rows)
    if best is None:
        return None
    _, art, rows = best
    if painted:
        art = _joined_to_edge(art)
    return (art, rows) if np.count_nonzero(art) >= ART_MIN_INK else None


# 글자 모양 모델은 버튼·표지·안내 종이처럼 글을 담은 작은 판을 통째로 글자로 볼 때가 있다. 판은 색이 고르고, 윤곽이 매끈하게
# 닫혀 있고, 글자에서 떨어진 여백이 있다. 글자를 두른 테두리는 획을 따라 구불거리고 여백이 없다
_PLATE_MIN_FONT = 8     # 이보다 작은 글자(px)는 획과 여백을 가릴 수 없다
_PLATE_THICK = 0.45     # 글자 크기의 이 배보다 두꺼운 모양은 획이 아니다
_PLATE_TONE = 32        # 판 색과 이만큼까지 다른 화소를 판의 바탕으로 본다
_PLATE_MIN_SIDE = 1.2   # 판의 짧은 변 하한(글자 크기의 배)
_PLATE_INK = 0.04, 0.5  # 판에서 글자가 차지하는 몫
_PLATE_SEEN = 0.3       # 판 가운데 글자 모양이 덮은 몫의 하한 — 못 미치면 판을 글자로 본 것이 아니다
# (윤곽이 매끈한 정도, 여백)의 하한 — 여백이 넉넉하면 글자가 가장자리를 파낸 판도 받는다. 매끈한 정도는 볼록하게 두른 둘레를 윤곽의
# 길이로 나눈 값이고, 여백은 바탕 가운데 글자에서 글자 크기의 0.3배 넘게 떨어진 곳의 몫이다
_PLATE_SHAPES = (0.85, 0.05), (0.75, 0.2)
_PLATE_OVERHANG = 0.5   # 글 상자가 판 밖으로 나가도 되는 길이(글자 크기의 배)


def plate_under_text(image_rgb, box, glyph, font_size):
    """글자 모양(상자 크기 bool)이 덮은, 글을 담은 판 → ((x, y), 바탕 bool, 속 글자 bool, 모르는 자리 bool, 판 색).

    판이 아니면 None."""
    x1, y1, x2, y2 = box
    size = float(font_size or min(x2 - x1, y2 - y1))
    if size < _PLATE_MIN_FONT or np.count_nonzero(glyph) < size * size:
        return None

    def disk(width):
        width = max(3, int(width) | 1)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))

    img_h, img_w = image_rgb.shape[:2]
    pad = int(1.5 * size) + 4
    left, top, right, bottom = max(0, x1 - pad), max(0, y1 - pad), min(img_w, x2 + pad), min(img_h, y2 + pad)
    seen = np.zeros((bottom - top, right - left), np.uint8)
    seen[y1 - top:y2 - top, x1 - left:x2 - left] = glyph
    solid = cv2.morphologyEx(seen, cv2.MORPH_OPEN, disk(_PLATE_THICK * size)) > 0
    if np.count_nonzero(solid) < size * size:
        return None
    crop = image_rgb[top:bottom, left:right].astype(np.int16)
    colors = crop[solid]
    color = np.median(colors, axis=0)
    for _ in range(2):  # 속 글자가 섞인 가운뎃값을 판 색으로 다시 맞춘다
        near = np.abs(colors - color).max(axis=1) <= _PLATE_TONE
        if near.mean() < 0.3:
            return None
        color = np.median(colors[near], axis=0)
    same = (np.abs(crop - color).max(axis=2) <= _PLATE_TONE).astype(np.uint8)
    count, labels = cv2.connectedComponents(same, connectivity=4)
    held = np.bincount(labels[solid & (same > 0)], minlength=count)
    if not held.any():
        return None
    contours, _ = cv2.findContours((labels == held.argmax()).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(same), contours, -1, 1, -1)
    # 판에 붙은 같은 색의 선은 잘라 낸다
    count, labels = cv2.connectedComponents(cv2.morphologyEx(filled, cv2.MORPH_OPEN, disk(0.5 * size)))
    held = np.bincount(labels[solid & (labels > 0)], minlength=count)
    if not held.any():
        return None
    plate = cv2.dilate((labels == held.argmax()).astype(np.uint8), disk(0.25 * size)) & filled
    contours, _ = cv2.findContours(plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    if min(width, height) < _PLATE_MIN_SIDE * size:
        return None
    if (x == 0 and left > 0) or (y == 0 and top > 0) or (x + width == right - left and right < img_w) \
            or (y + height == bottom - top and bottom < img_h):
        return None  # 글 상자 둘레까지 이어진 바탕은 판이 아니다
    if max(x - x1 + left, y - y1 + top, x2 - left - x - width, y2 - top - y - height) > _PLATE_OVERHANG * size:
        return None
    area = np.count_nonzero(plate)
    if np.count_nonzero(plate & seen) < _PLATE_SEEN * area:
        return None
    soft = (cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 1.0) > 0.5).astype(np.uint8)  # 화소 계단은 구불거림으로 세지 않는다
    contours, _ = cv2.findContours(soft, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    smooth = cv2.arcLength(cv2.convexHull(contour), True) / max(1.0, cv2.arcLength(contour, True))
    ground = (plate > 0) & (same > 0)
    away = cv2.distanceTransform(((plate == 0) | ground).astype(np.uint8), cv2.DIST_L2, 3)
    room = (away[ground] > 0.3 * size).mean()
    if not any(smooth >= low and room >= wide for low, wide in _PLATE_SHAPES):
        return None
    # 가장자리에 닿은 글자가 파낸 자리도 판이다
    margin, body = int(2 * size) + 1, plate > 0
    plate = cv2.copyMakeBorder(plate, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0)
    plate = cv2.morphologyEx(plate, cv2.MORPH_CLOSE, disk(2 * size))[margin:-margin, margin:-margin] > 0
    ground = plate & (same > 0)
    letters = plate & ~ground
    share = np.count_nonzero(letters) / np.count_nonzero(plate)
    if not _PLATE_INK[0] <= share <= _PLATE_INK[1]:
        return None
    unsure = letters & ~body & (seen == 0)  # 메운 자리인데 글자 모양이 안 덮은 곳 — 글자인지 맞닿은 그림인지 모른다
    letters &= ~unsure
    letters = plate & (cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)  # 획 둘레의 번진 화소까지
    ground &= ~letters
    return (left, top), ground, letters, unsure & ~letters, color
