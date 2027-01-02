"""원문 글자 모양 실측 — 글자 극성(검은/흰 글자)과 외곽선(유무·두께).

지우기 전 원본 조각과 글자 모양 마스크(comic-text-mask)로 잰다. 마스크는 획보다 몇 픽셀 넉넉한 '글자 영역'이라,
색은 원본 밝기로 가른다(koharu 방식을 흑백 만화에 맞춤). 판단이 어려우면 None(모름)을 돌려 식자가 기본 규칙을
쓰게 한다 — 흰 종이 위의 흰 외곽선처럼 원리상 알 수 없는 경우도 모름이다.

0. 바탕이 흰 종이·검은 면이면 글자는 그 반대색이고 외곽선은 알 수 없다(모름). 단 말풍선 밖 글자는 흰 종이 위에서
   '흰 채움+검은 외곽선' 가설(1의 검사)이 통과하면 검은 외곽선 두른 흰 글자로 보고, 검은 면 위에서는 '검은 채움+흰
   외곽선' 가설이 통과하면서 채움 덩어리가 글자 획 모양이면(_FILL_MAX_SOLIDITY) 흰 외곽선 두른 검은 글자로 본다.
1. 그 밖의 바탕에서는 외곽선 가설 두 가지(검은 채움+흰 테두리 / 흰 채움+검은 테두리)를 각각 검사한다. 검은 채움은
   글자 획 모양이어야 한다(_FILL_MAX_SOLIDITY). 둘 다 통과하지 못했는데 검은 채움 가설이 띠 바깥 조건만 낮추면
   통과하는 글(그림 위에 쓴 글 — 띠 바깥에 흰 여백이 많다)은 글자색만 검은색으로 본다(_HALO_BAND_DROP, 근거 "halo").
   - 테두리 색으로 막힌 채 조각 가장자리에서 닿지 않는 채움 픽셀(둘러싸인 채움)이 글자 영역의 채움 대부분이어야 하고,
   - 채움 둘레를 1px씩 넓혀 가며 본 띠가 테두리 색으로 빈틈없이 이어지다가, 그 바깥에서는 끊겨야(바탕과 구별돼야) 한다.
     검은 채움을 두른 흰 띠는 끝이 한두 줄에 걸쳐 흐려지므로, 못 찾으면 이어진다고 보는 비율을 낮춰 한 번 더 본다
     (_LIGHT_BAND_SOLID).
   - 이어진 폭이 외곽선 두께다.
2. 외곽선이 없으면, 조각 둘레(바탕)보다 글자 영역에 유난히 많은 색을 글자색으로 본다.

글자가 조각을 꽉 채워 바탕을 볼 수 없으면 모름이다. 말풍선 밖 글자의 '검은 채움+흰 외곽선' 가설만은 바탕 없이도 검사할
수 있어, 통과하면 흰 외곽선 두른 검은 글자로 본다.
"""
import cv2
import numpy as np
from src.color_stats import (
    TINT_AB_RADIUS as _TINT_AB_RADIUS, TINT_CHROMA_FLOOR as _TINT_CHROMA_FLOOR, TINT_SAME_LIGHTNESS as _TINT_SAME_LIGHTNESS, is_grayscale, lab_planes as _lab_planes,
    TINT_RIM_SAME_LIGHTNESS as _TINT_RIM_SAME_LIGHTNESS, near_color as _near_color, distinct_tints,
)

_DARK = 90                 # 이 밝기 이하 = 검은 픽셀
_LIGHT = 170               # 이 밝기 이상 = 흰 픽셀
_MIN_FILL_PX = 30          # 둘러싸인 채움 픽셀이 이보다 적으면 외곽선 판단 안 함
_MIN_FILL_COMPONENT_RATIO = 0.06  # 채움 덩어리 최소 크기 (글자 크기 대비 한 변) — 스크린톤 점 제외
_MIN_OUTLINE_PX = 2        # 이보다 얇은 띠는 외곽선으로 보지 않음 (안티에일리어싱·톤 틈)
_BAND_COVERAGE = 0.7       # 글자 영역 안 테두리 색 픽셀 중 채움에 붙은 비율이 이 이상이어야 외곽선
# 어두운 바탕에서 '검은 채움+흰 외곽선' 가설의 같은 비율 — 요미가나처럼 채움으로 잡히지 않는 작은 글자의 흰 외곽선이 섞여 비율이 낮아진다.
# 어두운 바탕 위 흰 글자는 속 빈 곳(口·の)에 붙은 흰 픽셀이 적어 이보다 훨씬 낮다
_DARK_GROUND_COVERAGE = 0.5
_DARK_GROUND = 0.65        # 바탕 픽셀 중 검은 픽셀이 이 비율 이상이면 어두운 바탕
_FILL_BAND_RATIO_MAX = 2.2 # 둘러싸인 채움 두께가 띠 두께의 이 배수를 넘으면 채움이 아니라 글자의 속 빈 곳(口·の) — 흰 채움 가설에서만 본다
_MIN_OUTSIDE_PX = 50       # 바탕 표본이 이보다 적으면 판정하지 않는다
_MIN_OUTSIDE_SHARE = 0.15  # 바탕 표본이 조각 넓이의 이 비율에 못 미쳐도 판정하지 않는다
_BAND_SOLID = 0.8          # 채움 둘레 한 줄에서 테두리 색 비율이 이 이상이면 띠가 이어짐
_FIRST_RING_MIN = 0.5      # 첫 줄(안티에일리어싱 섞임)의 테두리 색 최소 비율
_BAND_DROP = 0.2           # 띠 바깥은 이만큼 이상 테두리 색 비율이 떨어져야(바탕과 구별)
_MIN_RING_PX = 30          # 한 둘레의 픽셀이 이보다 적으면 그 둘레는 안 봄
_MAX_OUTLINE_RATIO = 0.35  # 외곽선을 찾는 최대 폭 (글자 크기 대비)
_INK_ENRICHMENT = 0.12     # 글자 영역 안 비율이 둘레보다 이만큼 높아야 그 색을 글자색으로 봄
_INK_MARGIN = 0.15         # 두 색의 늘어난 정도 차이가 이보다 작으면 모름
_PLAIN_BACKGROUND = 0.9    # 바탕 픽셀 중 한 색이 이 비율 이상이면 흰 종이/검은 면
_LIGHT_GUARD_SHARE = 0.15  # 흰 글자 판정 전: 흰색에 둘러싸인 검은 덩어리가 흰 픽셀의 이 비율 이상이면 모름
# '검은 채움+흰 외곽선' 가설에서: 흰 글자의 속 빈 곳(口·の)은 볼록한 덩어리이고 글자 획은 그렇지 않다. 둘러싸인 검은
# 덩어리의 넓이 ÷ 볼록 껍질 넓이(넓이 가중 평균)가 이 값 아래일 때만 채움(글자 획)으로 본다
_FILL_MAX_SOLIDITY = 0.9
_LINE_MIN_ASPECT = 6       # 글자 한 칸보다 길고 폭의 이 배 이상 긴 덩어리는 줄표·장음의 곧은 획으로 본다 (_long_lines)
_LIGHT_BAND_FIRST_RING_MIN = 0.3  # 검은 채움을 두른 굵은 흰 외곽선은 채움 옆 첫 줄에 중간 밝기가 더 많이 섞인다
# 검은 채움을 두른 흰 외곽선은 자리마다 폭이 달라 띠 끝이 한두 줄에 걸쳐 흐려진다 — 이 가설은 _BAND_SOLID로 띠를
# 찾지 못하면 이어진다고 보는 비율을 이만큼 낮춰 한 번 더 본다 (흐려지는 줄을 띠 바깥의 바탕으로 세지 않게)
_LIGHT_BAND_SOLID = 0.65
# 말풍선 밖의 검은 외곽선 두른 흰 글자는 채움 옆 첫 줄과 띠의 끝 줄에 중간 밝기가 더 섞여도 받아들인다. 검은 글자의 속 빈 곳(口·の)을
# 채움으로 보지 않게, 채움이 글자 영역의 검은 픽셀의 이 배 이상일 때만이다
_FREE_LIGHT_FILL_TEST = {"first_ring_min": 0.4, "band_solid": (_BAND_SOLID, _LIGHT_BAND_SOLID)}
_FREE_LIGHT_MIN_FILL = 0.27
_DARK_FILL_TEST = {"first_ring_min": _LIGHT_BAND_FIRST_RING_MIN, "max_solidity": _FILL_MAX_SOLIDITY,
                   "band_solid": (_BAND_SOLID, _LIGHT_BAND_SOLID)}
_VIEW_MAX_LONE_LIGHT = 0.15  # 채움만 남긴 그림을 만들 때: 흰 픽셀 가운데 채움에 닿지 않는 덩어리의 몫이 이보다 크면 만들지 않는다
# 외곽선 가설이 둘 다 통과하지 못했을 때, '검은 채움+흰 외곽선' 가설을 띠 바깥의 떨어짐만 이만큼으로 낮춰 한 번 더 본다 —
# 그림 위에 쓴 글은 띠 바깥에 흰 옷·흰 여백이 많아 외곽선이 있어도 조금만 떨어진다. 통과하면 글자색만 검은색으로 보고(근거
# "halo") 외곽선은 모르는 것으로 둔다: 흰 종이 위 검은 글자도 통과하므로 외곽선을 두르면 곁의 선을 덮는다
_HALO_BAND_DROP = 0.1


def _long_lines(ink, cell_px):
    """잉크 가운데 글자 한 칸(cell_px)보다 긴 곧은 획(줄표·장음)의 마스크."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    sides = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
    long = sides.max(axis=1) >= np.maximum(cell_px, _LINE_MIN_ASPECT * sides.min(axis=1))
    long[0] = False
    return long[labels]


def _fill_solidity(enclosed):
    """둘러싸인 채움 덩어리들의 넓이 ÷ 볼록 껍질 넓이 (넓이 가중 평균) — 볼록한 덩어리뿐이면 1에 가깝다."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed.astype(np.uint8), connectivity=8)
    total = weighted = 0.0
    for i in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[i])
        piece = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea)))
        weighted += area * min(1.0, area / max(hull, 1.0))
        total += area
    return weighted / total if total else 1.0


def _ring_fractions(inside, opposite, max_px):
    """inside 둘레 k번째 줄(k=1..)마다 opposite 비율."""
    dist = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 3)
    fractions = []
    for k in range(1, max_px + 4):
        ring = (dist > k - 1) & (dist <= k)
        if int(ring.sum()) < _MIN_RING_PX:
            break
        fractions.append(float(opposite[ring].mean()))
    return fractions


def _band_width(fractions, band_solid, max_px, band_drop=_BAND_DROP):
    """채움 둘레 줄마다의 테두리 색 비율에서 띠 폭 — 띠가 너무 얇거나 넓거나, 띠 바깥이 바탕과 이어지면 None."""
    width = 1
    while width < len(fractions) and fractions[width] >= band_solid:
        width += 1
    if width < _MIN_OUTLINE_PX or width > max_px:
        return None
    beyond = fractions[width:width + 3]
    if not beyond or max(beyond) > fractions[width - 1] - band_drop:
        return None  # 띠 바깥을 못 봤거나 바탕과 이어진다
    return width


def _band_hugs_fill(enclosed, stroke_cls, region, width, stroke_shaped=False, coverage=_BAND_COVERAGE):
    """그 폭의 띠가 채움을 두른 외곽선인가 — 채움이 띠에 견줘 두껍지 않고, 테두리 색이 채움 가까이에 몰려 있다.

    stroke_shaped는 채움이 글자 획 모양임을 이미 확인했다는 뜻 — 그때는 채움 두께를 보지 않는다 (굵은 글씨의 획은
    테두리보다 몇 배 두껍다)."""
    # 채움 덩어리가 띠보다 지나치게 두꺼우면 채움이 아니라 글자의 속 빈 곳이다 — 검은 글자를 흰 채움으로 뒤집지 않게
    if not stroke_shaped:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed.astype(np.uint8), connectivity=8)
        depth = cv2.distanceTransform(enclosed.astype(np.uint8), cv2.DIST_L2, 3)
        thickness = [2.0 * float(depth[labels == i].max()) for i in range(1, num)]
        if thickness and float(np.median(thickness)) > _FILL_BAND_RATIO_MAX * width:
            return False
    # 테두리 색 픽셀 대부분이 채움에 바짝 붙어 있어야 외곽선이다 — 검은 글자의 획은 속 빈 곳이 없는 데도 많다
    # 스크린톤의 가는 틈(1~2px)은 빼고 두께 있는 테두리 색만 센다
    solid_stroke = cv2.morphologyEx(stroke_cls.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    stroke_in_region = solid_stroke & region
    near = cv2.distanceTransform((~enclosed).astype(np.uint8), cv2.DIST_L2, 3) <= width + 1.5
    return bool((stroke_in_region & near).sum() >= coverage * max(1, stroke_in_region.sum()))


def _outline_test(fill_cls, stroke_cls, region, font_size, max_px, first_ring_min=_FIRST_RING_MIN, max_solidity=None,
                  band_solid=(_BAND_SOLID,), band_drop=_BAND_DROP, coverage=_BAND_COVERAGE, skip_lines=False):
    """fill_cls 채움을 stroke_cls 테두리가 둘러싼 글자인가 → (두께 px 또는 None, 둘러싸인 채움 픽셀 수, 통과했을 때의
    둘러싸인 채움 마스크).

    max_solidity를 주면 둘러싸인 채움이 그보다 볼록할 때(글자 획이 아니라 속 빈 곳) 외곽선으로 보지 않는다. 이 검사를
    통과한 채움은 획 모양이므로 띠보다 두꺼워도 채움으로 본다. skip_lines면 긴 줄표·장음은 이 검사에서 뺀다 — 곧은 줄은
    볼록하지만 글자의 속 빈 곳일 수 없다.
    band_solid는 채움 둘레 한 줄을 띠가 이어진 줄로 보는 테두리 색 비율들 — 앞에서부터 보고 처음 통과한 폭을 쓴다.
    band_drop은 띠 바깥에서 테두리 색 비율이 떨어져야 하는 폭, coverage는 테두리 색 픽셀 중 채움에 붙어 있어야 하는 비율."""
    # 테두리 색을 지나지 않고 조각 가장자리에서 닿는 픽셀
    num, labels = cv2.connectedComponents((~stroke_cls).astype(np.uint8), connectivity=4)
    border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    reachable = np.isin(labels, border_labels[border_labels > 0])
    enclosed = (fill_cls & region & ~reachable).astype(np.uint8)
    # 스크린톤 점처럼 작은 덩어리는 채움이 아니다
    min_area = max(12, int((_MIN_FILL_COMPONENT_RATIO * font_size) ** 2))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed, connectivity=8)
    keep = np.zeros(num, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    enclosed = keep[labels]
    enclosed_px = int(enclosed.sum())
    if enclosed_px < _MIN_FILL_PX:
        return None, enclosed_px, None
    if max_solidity is not None and _fill_solidity(
            enclosed & ~_long_lines(enclosed, font_size) if skip_lines else enclosed) > max_solidity:
        return None, enclosed_px, None
    fractions = _ring_fractions(enclosed, stroke_cls, max_px)
    # 채움 바로 옆 첫 줄은 안티에일리어싱으로 중간 밝기가 섞여 기준을 낮춘다
    if not fractions or fractions[0] < first_ring_min:
        return None, enclosed_px, None
    tried = set()
    for solid in band_solid:
        width = _band_width(fractions, solid, max_px, band_drop)
        if width is None or width in tried:
            continue
        tried.add(width)
        if _band_hugs_fill(enclosed, stroke_cls, region, width, stroke_shaped=max_solidity is not None, coverage=coverage):
            return float(width), enclosed_px, enclosed
    return None, enclosed_px, None


def _fill_thickness(gray, enclosed, dark):
    """둘러싸인 채움의 획 두께 px — 넓이 × 2 ÷ 가장자리 픽셀 수 (글꼴 획 폭을 재는 text_layout._stroke_px와 같은 셈).
    채움 가장자리는 중간 밝기까지 한 줄 넓혀 잰다 (채움 분류는 안티에일리어싱 줄을 뺀 안쪽이다)."""
    near = cv2.dilate(enclosed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fill = near & ((gray <= _RIM_FILL_LUMA) if dark else (gray >= _RIM_FILL_LUMA))
    inner = cv2.erode(fill.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    edge = int(fill.sum() - inner.sum())
    return round(2.0 * float(fill.sum()) / edge, 2) if edge else 0.0


def _on_dark_ground(dark, light):
    """흰 것을 지나지 않고 조각 가장자리에서 닿는 곳(글자의 흰 외곽선 밖)이 어두운 바탕인가."""
    _, labels = cv2.connectedComponents((~light).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, edge[edge > 0])
    return int(ground.sum()) >= _MIN_OUTSIDE_PX and float(dark[ground].mean()) >= _DARK_GROUND


def rimmed_letters_view(crop_rgb, font_size):
    """어두운 바탕에 흰 외곽선을 두르고 쓴 검은 글자 조각의 (채움만 남긴 그림, 긴 줄을 뺐는가) — 아니면 (None, False).

    outlined_fill_view보다 너그럽게 본다: 흰 픽셀이 채움에 붙은 비율은 measure_text_look의 어두운 바탕 기준을 쓰고(요미가나의
    흰 외곽선이 섞여도 된다), 긴 줄표·장음은 속 빈 곳으로 보지 않는다. 긴 줄은 글자의 크기와 획을 흐리므로 그림에서도 뺀다."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    if not _on_dark_ground(gray <= _DARK, gray >= _LIGHT):
        return None, False
    view = outlined_fill_view(crop_rgb, font_size, coverage=_DARK_GROUND_COVERAGE, skip_lines=True)
    if view is None:
        return None, False
    lines = _long_lines(view < _LIGHT, font_size)
    view[lines] = 255
    return view, bool(lines.any())


def outlined_fill_view(crop_rgb, font_size, **test):
    """흰 외곽선 두른 검은 글자 조각이면 채움(글자 획)만 남긴 흰 바탕 회색 그림, 아니면 None.

    글자 마스크 없이 조각 전체에서 '검은 채움+흰 외곽선' 가설을 본다 — 줄무늬·그림 바탕처럼 흰 것이 글자 밖에도 많은
    조각은 통과하지 못한다. 크기·굵기 모델은 외곽선 두른 글자를 배우지 않아 외곽선까지 글자로 잰다 — 이 그림으로 바꿔 잰다.
    test로 검사(_outline_test)의 기준을 바꿀 수 있다.
    """
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    dark, light = gray <= _DARK, gray >= _LIGHT
    max_px = max(3, int(round(_MAX_OUTLINE_RATIO * max(1, int(font_size)))))
    width, _, enclosed = _outline_test(dark, light, np.ones(gray.shape, bool), font_size, max_px, **_DARK_FILL_TEST, **test)
    if width is None:
        return None
    near = cv2.dilate(enclosed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # 채움에 닿지 않는 흰 덩어리가 많으면 흰 글자가 섞인 조각이다 — 채움만으로는 글을 다 담지 못한다
    solid = cv2.morphologyEx(light.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    hugging = np.unique(labels[near])
    lone = int(stats[1:, cv2.CC_STAT_AREA].sum()) - int(stats[hugging[hugging > 0], cv2.CC_STAT_AREA].sum())
    if lone > _VIEW_MAX_LONE_LIGHT * max(1, int(solid.sum())):
        return None
    keep = near & (gray < _LIGHT)
    view = np.full(gray.shape, 255, np.uint8)
    view[keep] = gray[keep]
    return view


# 속 빈 글씨 — 흰 종이 위에 검은 외곽선만 그리고 속을 비운 굵은 글씨. 검은 선을 지나지 않고는 조각 가장자리에 닿지 못하는
# 흰 곳(둘러싸인 흰 곳)에는 속 빈 글씨의 속과 보통 글자의 속 빈 곳(口·の)이 함께 든다. 속 빈 글씨는 검은 것이 모두
# 외곽선이라 둘러싸인 흰 곳이 검은 것만큼 넓고, 검은 픽셀 거의 전부가 그 곁에 있다.
_HOLLOW_MIN_PAPER = 0.9          # 조각 가장자리가 이만큼 흰 종이일 때만 본다 (톤·그림 위 글과 검은 바탕 글은 보지 않는다)
# 둘러싸인 흰 넓이 ÷ 검은 넓이 — 이보다 작으면 보통 글자의 속 빈 곳, 크면 테두리 상자 안에 쓴 글(상자 안쪽이 통째로 둘러싸인다)
_HOLLOW_FILL_PER_INK = (0.7, 1.5)
_HOLLOW_MIN_NEAR = 0.85          # 검은 픽셀 가운데 둘러싸인 흰 곳 가까이에 있는 비율이 이 이상
_HOLLOW_NEAR_RATIO = 0.12        # '가까이'의 거리 (글자 크기 대비)
_HOLLOW_NEAR_MIN_PX = 3.0


def is_hollow_lettering(crop_rgb, font_size):
    """흰 종이 위에 검은 외곽선만 그리고 속을 비운 글씨 조각인가."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    dark, light = gray <= _DARK, gray >= _LIGHT
    ink = int(dark.sum())
    border = np.concatenate([light[0], light[-1], light[:, 0], light[:, -1]])
    if not ink or float(border.mean()) < _HOLLOW_MIN_PAPER:
        return False
    _, labels = cv2.connectedComponents((~dark).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = light & ~np.isin(labels, edge[edge > 0])
    low, high = _HOLLOW_FILL_PER_INK
    if not low <= float(enclosed.sum()) / ink <= high:
        return False
    reach = max(_HOLLOW_NEAR_MIN_PX, _HOLLOW_NEAR_RATIO * max(1, int(font_size)))
    near = cv2.distanceTransform((~enclosed).astype(np.uint8), cv2.DIST_L2, 3) <= reach
    return float((dark & near).sum()) / ink >= _HOLLOW_MIN_NEAR


# 글 상자가 글자를 가장자리에서 자르면 (기운 줄) 잘린 글자는 외곽선이 열려 속이 둘러싸인 곳으로 잡히지 않는다. 글 상자를 글자
# 크기의 _HOLLOW_WIDE_PAD배만큼 넓힌 조각에서 온전한 글자만 골라 같은 두 값을 다시 잰다. 온전한 글자 = 넓힌 조각의 가장자리에
# 닿지 않고 (말풍선 테두리·곁의 그림은 닿는다) 글 상자를 통째로 덮지도 않는 (조각 안에 다 든 테두리) 검은 덩어리.
# 흰 종이인지는 글자 둘레의 띠에서 본다 — 외곽선 바로 곁 _HOLLOW_HALO_PX의 번진 회색은 건너뛴다.
_HOLLOW_WIDE_PAD = 0.5
_HOLLOW_WIDE_MIN_PAD = 4
_HOLLOW_HALO_PX = 2.0


def is_hollow_lettering_wide(image_rgb, text_box, font_size):
    """글 상자를 넓힌 조각의 온전한 글자들이 흰 종이 위에 검은 외곽선만 그리고 속을 비운 글씨인가."""
    pad = max(_HOLLOW_WIDE_MIN_PAD, int(round(_HOLLOW_WIDE_PAD * max(1, int(font_size)))))
    x1, y1, x2, y2 = (int(v) for v in text_box[:4])
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    gray = cv2.cvtColor(image_rgb[top:y2 + pad, left:x2 + pad], cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        return False
    dark, light = gray <= _DARK, gray >= _LIGHT
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    dropped = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
    for index in range(1, count):
        piece_x, piece_y, piece_w, piece_h = stats[index, :4]
        if piece_x <= x1 - left and piece_y <= y1 - top and piece_x + piece_w >= x2 - left and piece_y + piece_h >= y2 - top:
            dropped.add(index)
    glyphs = dark & ~np.isin(labels, sorted(dropped))
    ink = int(glyphs.sum())
    if not ink:
        return False
    _, free = cv2.connectedComponents((~glyphs).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([free[0], free[-1], free[:, 0], free[:, -1]]))
    enclosed = light & ~np.isin(free, edge[edge > 0])
    low, high = _HOLLOW_FILL_PER_INK
    if not low <= float(enclosed.sum()) / ink <= high:
        return False
    reach = max(_HOLLOW_NEAR_MIN_PX, _HOLLOW_NEAR_RATIO * max(1, int(font_size)))
    near = cv2.distanceTransform((~enclosed).astype(np.uint8), cv2.DIST_L2, 3) <= reach
    if float((glyphs & near).sum()) / ink < _HOLLOW_MIN_NEAR:
        return False
    body = glyphs | enclosed
    away = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
    ring = (away > _HOLLOW_HALO_PX) & (away <= _HOLLOW_HALO_PX + reach)
    return bool(ring.any()) and float(light[ring].mean()) >= _HOLLOW_MIN_PAPER


def letter_polarity(ink_scores):
    """글씨 모양 모델이 본 원고의 글자색 — 검정이 가장 그럴듯하면 "dark", 흰색이면 "light". 유채색이거나 답이 없으면 None."""
    return ("dark", "light", None)[int(np.argmax(ink_scores))] if ink_scores else None


def is_colored_lettering(ink_scores):
    """글씨 모양 모델이 유채색 글이라 답했는가."""
    return bool(ink_scores) and letter_polarity(ink_scores) is None


def measure_text_look(crop_rgb, glyph_mask, font_size, freeform=False, polarity=None):
    """원문 글자 모양 {polarity, outline, outline_px, basis} — 모르면 None. 외곽선을 확인한 글은 채움의 획 두께
    fill_px도 함께 준다 (식자가 테두리와 획의 비율을 본다).

    basis는 극성을 정한 근거: "plain"(한 가지 색 바탕의 반대색) / "outline"(외곽선 확인) / "halo"(흰 띠에 둘러싸인 검은
    채움 — 띠가 외곽선인지는 모른다) / "model"(글씨 모양 모델의 답) / "ink"(글자 영역에 많은 색 — 덜 믿을 만해 식자에는
    쓰지 않는다) / None. 지우기 뒤에 흰 글자로 확인되면 "erased"(read_flat_white).
    polarity(letter_polarity)를 주면 글자색을 다시 정하지 않고 그 색의 외곽선만 찾는다.
    freeform=True(말풍선 밖 글자)면 흰 종이 바탕에서도 '흰 채움+검은 외곽선' 가설을 한 번 본다. 말풍선 속 글자는 이 가설을 보지 않는다.
    """
    look = {"polarity": None, "outline": None, "outline_px": 0.0, "basis": None}
    if crop_rgb is None or glyph_mask is None or crop_rgb.size == 0 or not glyph_mask.any():
        return look
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    region = cv2.dilate(glyph_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    outside = ~cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    dark, light = gray <= _DARK, gray >= _LIGHT
    max_px = max(3, int(round(_MAX_OUTLINE_RATIO * max(1, int(font_size)))))
    on_dark = bool(outside.sum() >= _MIN_OUTSIDE_PX) and float(dark[outside].mean()) >= _DARK_GROUND

    def outlined(polarity):
        """그 극성의 외곽선 가설이 통과하면 글자 모양, 아니면 None — 둘러싸인 채움 픽셀 수와 함께."""
        if polarity == "dark":
            width, enclosed_px, enclosed = _outline_test(dark, light, region, font_size, max_px, **_DARK_FILL_TEST,
                                                         coverage=_DARK_GROUND_COVERAGE if on_dark else _BAND_COVERAGE)
        else:
            width, enclosed_px, enclosed = _outline_test(light, dark, region, font_size, max_px)
            if width is None and freeform:
                width, enclosed_px, enclosed = _outline_test(light, dark, region, font_size, max_px, **_FREE_LIGHT_FILL_TEST)
                if width is not None and enclosed_px < _FREE_LIGHT_MIN_FILL * int((dark & region).sum()):
                    width = None
        if width is None:
            return None, enclosed_px
        return {"polarity": polarity, "outline": True, "outline_px": width, "basis": "outline",
                "fill_px": _fill_thickness(gray, enclosed, polarity == "dark")}, enclosed_px

    if polarity is not None:
        # 흰 종이의 검은 글자와 검은 면의 흰 글자는 외곽선이 바탕과 같은 색이라 보이지 않는다
        same = light if polarity == "dark" else dark
        if outside.sum() >= max(_MIN_OUTSIDE_PX, _MIN_OUTSIDE_SHARE * outside.size) and float(same[outside].mean()) >= _PLAIN_BACKGROUND:
            return {**look, "polarity": polarity, "basis": "plain"}
        found, _ = outlined(polarity)
        if found is None and polarity == "dark" and _outline_test(
                dark, light, region, font_size, max_px, band_drop=_HALO_BAND_DROP, **_DARK_FILL_TEST)[0] is not None:
            return {**look, "polarity": polarity, "basis": "halo"}
        return found or {**look, "polarity": polarity, "basis": "model"}

    # 글자가 조각을 거의 채워 바탕을 충분히 볼 수 없으면(작은 세로 글자 등) 모름 — 가장자리 몇 줄만 보고 바탕을 정하면
    # 흰 종이 위 검은 글자를 '검은 면 위 흰 글자'로 뒤집는다. 말풍선 밖 글자의 '검은 채움+흰 외곽선' 가설만은 바탕 표본
    # 없이 글자 영역 안의 모양으로 검사할 수 있어 그것만 본다
    if outside.sum() < max(_MIN_OUTSIDE_PX, _MIN_OUTSIDE_SHARE * outside.size):
        # 말풍선 속 글자도 보이는 바탕이 거의 다 검으면 그 가설만은 검사한다
        if freeform or on_dark and float(dark[outside].mean()) >= _PLAIN_BACKGROUND:
            found, _ = outlined("dark")
            if found is not None:
                return found
        return look
    # 바탕이 흰 종이/검은 면인지는 바탕 픽셀 거의 전부가 그 색일 때만 — 스크린톤은 흰 픽셀이 많아도 종이가 아니다
    paper = float(light[outside].mean()) >= _PLAIN_BACKGROUND
    black = float(dark[outside].mean()) >= _PLAIN_BACKGROUND

    # 바탕이 한 가지 색(흰 종이·검은 면)이면 글자는 그 반대색이고 외곽선은 알 수 없다. 이런 바탕에서 외곽선 가설을
    # 검사하면 글자의 속 빈 곳(口·の)을 채움으로 잘못 봐 흰 글자를 '흰 테두리 두른 검은 글자'로 뒤집는다.
    if paper or black:
        ink = light if black else dark
        if float(ink[region].mean() - ink[outside].mean()) < _INK_ENRICHMENT:
            return look
        # 단, 말풍선 밖 글자는 흰 종이 위라도 검은 외곽선 두른 흰 글자일 수 있다 — 검은 외곽선이 '검은 잉크'로 잡혀 검은
        # 글자로 보기 쉽다(흰 종이 속 검은 띠 위 흰 글자도 같다). 흰 채움 가설이 끝까지(속 빈 곳·테두리 비율 검사 포함)
        # 통과할 때만 흰 글자로 본다 — 흰 종이 위 검은 글자를 뒤집지 않게
        if freeform and paper:
            found, _ = outlined("light")
            if found is not None:
                return found
        # 검은 면 위의 흰색은 흰 글자일 수도, 검은 글자를 두른 흰 외곽선일 수도 있다. 흰 글자의 속 빈 곳을 채움으로 보면
        # 흰 글자를 뒤집으므로, 둘러싸인 검은 덩어리가 글자 획 모양일 때만 검은 채움 가설을 받아들인다
        if black:
            found, _ = outlined("dark")
            if found is not None:
                return found
        look["polarity"] = "light" if black else "dark"
        look["basis"] = "plain"
        return look

    # 1. 외곽선 가설 (스크린톤·그림처럼 한 가지 색이 아닌 바탕)
    dark_look, enclosed_dark_px = outlined("dark")
    light_look, _ = outlined("light")
    if dark_look is not None and light_look is not None:
        return look  # 두 가설이 다 맞는다 — 어느 쪽이 채움인지 모른다
    if dark_look is not None or light_look is not None:
        return dark_look or light_look
    # 검은 채움 가설이 띠 바깥 조건만 채우지 못했으면(그림 위에 쓴 글) 글자색만 검은색으로 본다 — 외곽선은 모른다
    if _outline_test(dark, light, region, font_size, max_px, band_drop=_HALO_BAND_DROP, **_DARK_FILL_TEST)[0] is not None:
        look["polarity"], look["basis"] = "dark", "halo"
        return look

    # 2. 외곽선 없음 — 둘레보다 글자 영역에 유난히 많은 색이 글자색
    enrich_dark = float(dark[region].mean() - dark[outside].mean())
    enrich_light = float(light[region].mean() - light[outside].mean())
    # 두 색이 다 많으면 외곽선을 못 찾은 테두리 글자일 가능성이 커서 모름으로 둔다
    if min(enrich_dark, enrich_light) >= _INK_ENRICHMENT or abs(enrich_dark - enrich_light) < _INK_MARGIN:
        return look
    if max(enrich_dark, enrich_light) < _INK_ENRICHMENT:
        return look
    polarity = "dark" if enrich_dark > enrich_light else "light"
    # 흰 글자로 잘못 보면 지금보다 나빠진다 — 흰색에 둘러싸인 검은 덩어리가 제법 있으면(흰 외곽선 두른 검은 글자일 수
    # 있음) 모름으로 둔다
    if polarity == "light" and enclosed_dark_px >= _LIGHT_GUARD_SHARE * max(1, int((light & region).sum())):
        return look
    look["polarity"] = polarity
    look["basis"] = "ink"  # 외곽선은 '못 찾음'이지 '없음'이 아니므로 None으로 둔다
    return look


# ── 원문 테두리 두께 — 지운 그림을 글자 뒤 바탕으로 삼아 잰다 ─────────────────────────
# 원문의 흰 테두리 두께도 글자 크기처럼 따라 한다. 글자 마스크만 보는 외곽선 검사(_outline_test)는 실제 외곽선 글줄을
# 잡지 못한다. 지운 그림은 글자 뒤 바탕이라, 채움 둘레에서 원문이 그 바탕보다 뚜렷이 밝은(검은 글자)·어두운(흰 글자)
# 띠가 곧 테두리다. 테두리 둘레가 흰 여백·옅은 톤이라 바탕과 가를 수 없으면 모름(기본 테두리)으로 둔다
_RIM_FILL_LUMA = 128          # 채움 경계 — 안티에일리어싱 중간 밝기에서 재야 테두리 폭이 글자 밖으로 보이는 폭과 맞는다
_RIM_FILL_CONTRAST = 25       # 채움은 지운 바탕(5px 평균)보다 이만큼 어둡다(흰 글자는 밝다) — 바탕의 먹칠·톤을 채움으로 안 본다
_RIM_MIN_ROOM = 40            # 바탕이 이만큼도 더 밝아질(어두워질) 수 없으면(흰 종이·먹칠) 그 거리의 테두리는 보이지 않는다
_RIM_COVER = 0.5              # 띠 덮임이 이 아래로 떨어지는 거리 = 채움 둘레 지점별 테두리 폭의 중앙값
_RIM_BEYOND = 0.35            # 테두리 바깥 세 줄은 이 아래여야 — 흰 여백이 바탕으로 이어지면 테두리가 아니다
_RIM_SEARCH_RATIO = 0.35      # 채움에서 이 거리(글자 크기 대비)까지 본다
_RIM_POLARITY_MARGIN = 0.15   # 두 가설이 다 맞으면 띠 덮임이 이만큼 더 큰 쪽을 믿는다
_RIM_BARE_COVER = 0.2         # 채움 바로 옆 띠들의 덮임이 모두 이 아래면 그 채움에는 테두리가 없다
_RIM_BARE_DRIFT = 0.1         # 원문이 지운 바탕보다 거꾸로(검은 글자는 어둡게) 벗어난 몫도 이 아래여야 — 지운 바탕을 믿을 수 있다
_RIM_DRIFT_RINGS = 6          # 벗어난 몫은 채움 옆 둘째 띠부터 이 띠까지 본다 (첫 띠는 글자 가장자리의 중간 밝기로 흔들린다)
_RIM_BARE_RINGS = 4           # 테두리가 없다고 보려면 채움 옆 이만큼의 띠가 재어져야 한다
_RIM_PAPER = 245              # 글자 자리의 지운 바탕 밝기가 가운데 값으로 이 이상이면 흰 종이


def rim_window_px(font_size):
    """measure_rim에 넘길 조각을 글자 상자 밖으로 넓힐 폭 (찾는 거리 + 여유)."""
    return max(3, int(round(_RIM_SEARCH_RATIO * float(font_size or 20)))) + 3


def _rim_width(cover, max_px):
    """채움에서 1px씩 떨어진 띠의 덮임 목록 → (테두리 폭, 띠 평균 덮임). 테두리가 없거나 잴 수 없으면 None."""
    if len(cover) < 2 or cover[0] is None or cover[1] is None:
        return None  # 채움 바로 옆부터 바탕이 흰 종이·먹칠이다
    start = 0 if cover[0] >= _RIM_COVER else (1 if cover[1] >= _RIM_COVER else None)
    if start is None:
        return None  # 원문이 바탕과 같다 — 테두리 없음
    end = start
    while end + 1 < len(cover) and cover[end + 1] is not None and cover[end + 1] >= _RIM_COVER:
        end += 1
    if end + 1 >= len(cover) or cover[end + 1] is None or end + 1 > max_px:
        return None  # 테두리 끝을 못 봤다 (지운 자리 밖까지 이어짐)
    beyond = [c for c in cover[end + 1:end + 4] if c is not None]
    if beyond and max(beyond) > _RIM_BEYOND:
        return None  # 띠가 바탕으로 이어진다 — 흰 여백이지 테두리가 아니다
    width = end + 0.5 + (cover[end] - _RIM_COVER) / max(1e-6, cover[end] - cover[end + 1])
    return width, float(np.mean(cover[start:end + 1]))


def _rim_bare(cover, drift, sharpened=False):
    """채움 옆 띠들이 모두 재어졌고 원문이 지운 바탕과 같은가 — 테두리 없이 쓴 글. drift는 띠마다 원문이 테두리와 반대쪽으로
    지운 바탕에서 벗어난 몫 (지우기가 글자 둘레의 그림 선을 되살리지 못하면 크다 — 그 바탕으로는 테두리가 없다고 못 본다).
    sharpened면 둘째 띠만은 _RIM_COVER 아래까지 받아들인다 — 선명하게 다듬은 그림은 획 바로 곁 한 줄이 바탕보다 글자색 반대쪽으로 번진다."""
    near = cover[:_RIM_BARE_RINGS]
    limits = [_RIM_COVER if sharpened and k == 1 else _RIM_BARE_COVER for k in range(_RIM_BARE_RINGS)]
    return (len(near) == _RIM_BARE_RINGS and all(c is not None and c < limit for c, limit in zip(near, limits))
            and all(d < _RIM_BARE_DRIFT for d in drift[1:_RIM_DRIFT_RINGS]))


def read_rim(orig_rgb, erased_rgb, glyph_mask, font_size, letter=None):
    """(원문 테두리 (글자 밖으로 보이는 폭 px, 글자 극성 "dark"/"light") 또는 None, 테두리 없이 쓴 것이 확인된 글자 극성들).

    세 조각은 같은 자리·크기(원문, 지운 그림, 글자 마스크). 채움(검은 글자: 원문 128 이하이고 지운 바탕보다 어두움) 둘레를
    1px 거리 띠로 나눠, 지운 자리 안에서 띠마다 '원문 평균 밝기가 지운 바탕 평균보다 밝아진 몫 ÷ 더 밝아질 수 있던 몫'을
    덮임으로 본다(흰 글자는 거울). 평균이라 원문과 지운 그림의 톤 점 위치가 달라도 흔들리지 않는다.
    letter(이미 정해진 글자 극성)를 주면 그 채움 곁에 번진 한 줄은 테두리로 보지 않는다. 글자 자리가 대부분 흰 종이면 번진
    줄을 테두리와 가를 수 없으므로 그대로 센다.
    """
    if orig_rgb is None or erased_rgb is None or glyph_mask is None or not glyph_mask.any():
        return None, ()
    orig = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    erased_gray = cv2.cvtColor(erased_rgb, cv2.COLOR_RGB2GRAY)
    back = cv2.blur(erased_gray, (5, 5)).astype(np.int16)
    erased_gray = erased_gray.astype(np.int16)
    size = float(font_size or 20)
    max_px = max(3, int(round(_RIM_SEARCH_RATIO * size)))
    region = cv2.dilate(glyph_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    changed = orig != erased_gray  # 지운 자리 — 그 밖은 원문 그대로라 뒤 바탕을 모른다
    sharpened = letter is not None and float(np.median(erased_gray[region])) < _RIM_PAPER
    min_area = max(12, int((_MIN_FILL_COMPONENT_RATIO * size) ** 2))
    found, bare = {}, []
    for polarity in ("dark", "light"):
        if polarity == "dark":
            fill = (orig <= _RIM_FILL_LUMA) & (back - orig >= _RIM_FILL_CONTRAST) & region
        else:
            fill = (orig >= _RIM_FILL_LUMA) & (orig - back >= _RIM_FILL_CONTRAST) & region
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)
        keep = np.zeros(num, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        fill = keep[labels]
        if fill.sum() < _MIN_FILL_PX:
            continue
        dist = cv2.distanceTransform((~fill).astype(np.uint8), cv2.DIST_L2, 5)
        cover, drift = [], []
        for k in range(1, max_px + 5):
            ring = (dist > k - 1) & (dist <= k) & changed
            if ring.sum() < 15:
                break
            o, e = float(orig[ring].mean()), float(erased_gray[ring].mean())
            room = 255.0 - e if polarity == "dark" else e
            rise = (o - e) if polarity == "dark" else (e - o)
            cover.append(None if room < _RIM_MIN_ROOM else max(0.0, rise / room))
            drift.append(max(0.0, -rise) / max(1.0, 255.0 - room))
        width = _rim_width(cover, max_px)
        if width is not None:
            found[polarity] = width
        elif _rim_bare(cover, drift, sharpened=sharpened and polarity == letter):
            bare.append(polarity)
    bare = tuple(bare)
    if len(found) == 2:
        if abs(found["dark"][1] - found["light"][1]) < _RIM_POLARITY_MARGIN:
            return None, bare  # 어느 쪽이 채움인지 모른다
        polarity = max(found, key=lambda p: found[p][1])
    elif found:
        polarity = next(iter(found))
    else:
        return None, bare
    return (round(found[polarity][0], 2), polarity), bare


# 흰 글자의 획 — 식자가 획 폭의 하한과 테두리 색으로 쓴다
_WHITE_LIGHTNESS = 75.0         # 흰 화소의 최소 밝기(L)
_WHITE_LIFT = 15.0              # 흰 글자는 지운 바탕보다 밝기(L)가 이만큼 높다
_WHITE_SURROUND = (2, 6)        # 글자 둘레의 색은 흰 화소에서 이만큼(px) 떨어진 띠에서 읽는다
_WHITE_RIM_LIGHTNESS = 60.0     # 둘레가 이보다 밝으면(L) 그 색으로 둘러도 흰 글자가 드러나지 않는다


def measure_white_stroke(orig_rgb, erased_rgb, glyph_mask, font_size):
    """흰 글자의 {"stroke_em": 획 폭 ÷ 글자 크기, "surround": 글자 둘레의 색 — 밝으면 None}. 흰 획이 거의 보이지 않으면 None."""
    L, a, b = _lab_planes(orig_rgb)
    back = _lab_planes(cv2.blur(erased_rgb, (5, 5)))[0]
    region = cv2.dilate(glyph_mask.astype(np.uint8), _ellipse(5)) > 0
    white = (region & (L >= _WHITE_LIGHTNESS) & (np.hypot(a, b) < _TINT_RIM_FILL_CHROMA) & (L - back >= _WHITE_LIFT)).astype(np.uint8)
    area = int(white.sum())
    if area < _MIN_FILL_PX or not font_size:
        return None
    edge = area - int(cv2.erode(white, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).sum())
    near, far = (cv2.dilate(white, _ellipse(2 * px + 1)) > 0 for px in _WHITE_SURROUND)
    ring = far & ~near
    dark = ring.any() and np.median(L[ring]) <= _WHITE_RIM_LIGHTNESS
    return {"stroke_em": round(2.0 * area / max(1, edge) / float(font_size), 4),   # 획 폭 = 넓이 × 2 ÷ 가장자리 (_fill_thickness와 같은 셈)
            "surround": tuple(int(v) for v in np.median(orig_rgb[ring], axis=0)) if dark else None}


# 고른 바탕에 쓴 흰 글 — 글자 자리의 지운 그림이 밝기(L) _FLAT_SPREAD 안으로 고르고 먹칠도 흰 종이도 아니면(_FLAT_LIGHTNESS), 원문에서
# 바탕과 다른 것은 글자뿐이다. 테두리를 두른 글자는 흰 띠 안에 다른 색 획이 갇히거나 어두운 획이 덩어리로 남지만, 흰 글자는 둘레의
# 얇은 번짐만 남는다. 흰 띠에 갇힌 어두운 화소, 흰 띠에 갇힌 다른 색 덩어리, 띠 밖의 어두운 덩어리가 저마다 흰 획의
# _FLAT_OTHER_SHARE배 이하일 때만 흰 글자로 본다
_FLAT_SPREAD = 12.0
_FLAT_LIGHTNESS = (30.0, 75.0)
_FLAT_STEP = 10.0                # 바탕과 밝기가 이만큼 다르면 바탕이 아니다
_FLAT_MIN_WHITE = 0.35           # 흰 획의 넓이 ÷ 글자 크기²
_FLAT_OTHER_SHARE = 0.15
_FLAT_MIN_SIDE = 0.25            # 흰 덩어리의 긴 변 ÷ 글자 크기가 이보다 작으면 톤의 점·부스러기로 보고 뺀다


def read_flat_white(orig_rgb, erased_rgb, glyph_mask, font_size):
    """고른 회색·색 바탕에 테두리 없이 쓴 흰 글이면 획 폭 ÷ 글자 크기, 아니면 None."""
    if not glyph_mask.any() or not font_size:
        return None
    region = cv2.dilate(glyph_mask.astype(np.uint8), _ellipse(5)) > 0
    back = _lab_planes(cv2.blur(erased_rgb, (5, 5)))[0]
    low, middle, high = np.percentile(back[region], (5, 50, 95))
    if high - low > _FLAT_SPREAD or not _FLAT_LIGHTNESS[0] <= middle <= _FLAT_LIGHTNESS[1]:
        return None
    L, a, b = _lab_planes(orig_rgb)
    white = region & (L >= _WHITE_LIGHTNESS) & (np.hypot(a, b) < _TINT_RIM_FILL_CHROMA) & (L - back >= _WHITE_LIFT)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    white = np.isin(parts, [i for i in range(1, count) if stats[i, 2:4].max() >= _FLAT_MIN_SIDE * font_size])
    area = int(white.sum())
    if area < _FLAT_MIN_WHITE * font_size ** 2:
        return None
    _, spaces = cv2.connectedComponents((~white).astype(np.uint8), connectivity=4)
    held = ~white & ~np.isin(spaces, np.unique(np.concatenate([spaces[0], spaces[-1], spaces[:, 0], spaces[:, -1]])))
    around = cv2.dilate(region.astype(np.uint8), _ellipse(5)) > 0
    dark = ~white & around & (back - L >= _FLAT_STEP)

    def solid(mask):
        return int(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum())

    other = max(int((dark & held).sum()), solid(held & (np.abs(L - back) >= _FLAT_STEP)), solid(dark & ~held))
    if other > _FLAT_OTHER_SHARE * area:
        return None
    edge = area - int(cv2.erode(white.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).sum())
    return round(2.0 * area / max(1, edge) / float(font_size), 4)   # measure_white_stroke의 stroke_em과 같은 셈


# 가로 글의 줄 — 글자 마스크를 가로로 훑어 글자가 이어진 띠를 줄로 본다
_MAX_ROWS = 8
_MIN_ROW_PX = 4
_MAIN_ROW_SHARE = 0.55   # 가장 높은 띠의 이 배보다 낮은 띠는 후리가나·장식
_MIN_ROW_ASPECT = 2.5    # 줄 폭 ÷ 줄 높이가 이보다 작으면 줄로 보지 않는다
_RULE_LENGTHS = (24, 40, 80)  # 이보다 길고 얇은 가로 선은 밑줄·테두리 선이라 글자에서 뺀다
_RULE_THICK = 7


def _bands(line):
    """참인 칸이 이어진 구간들 [(시작, 끝)]."""
    on = np.flatnonzero(line)
    if not len(on):
        return []
    cut = np.flatnonzero(np.diff(on) > 1)
    return list(zip(on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]] + 1))


def text_rows(glyph_mask):
    """글자 마스크에서 찾은 가로 줄들 [(x1, y1, x2, y2)] (조각 좌표) — 두 줄 이상인 가로 글이 아니면 빈 목록."""
    mask = glyph_mask.astype(np.uint8)
    width = mask.shape[1]
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((_RULE_THICK, 3), np.uint8))
    bands, ink = [], None
    for length in _RULE_LENGTHS:
        rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        left = (mask > 0) & ~((rules > 0) & (thick == 0))
        found = [band for band in _bands(left.sum(axis=1) >= max(2, 0.02 * width)) if band[1] - band[0] >= _MIN_ROW_PX]
        if len(found) > len(bands):
            bands, ink = found, left
    if len(bands) < 2:
        return []
    tallest = max(bottom - top for top, bottom in bands)
    rows = []
    for top, bottom in bands:
        if bottom - top >= _MAIN_ROW_SHARE * tallest:
            columns = np.flatnonzero(ink[top:bottom].any(axis=0))
            rows.append((int(columns[0]), int(top), int(columns[-1]) + 1, int(bottom)))
    if not 2 <= len(rows) <= _MAX_ROWS:
        return []
    height = float(np.median([row[3] - row[1] for row in rows]))
    return [] if any(row[2] - row[0] < _MIN_ROW_ASPECT * height for row in rows) else rows


# ── 원문 글자색 ──────────────────────────────────────────────────────────────
# 색으로 찍힌 글(빨강·남색·금색 제목과 해설, 말풍선 속 색 글씨)은 글자 마스크의 속에서 색을 잰다. 마스크 가장자리는 종이와
# 섞이고 글자 둘레의 번짐·테두리·뒤 무늬가 끼어들어, 바탕에서 가장 먼 화소만 고르면 그런 것을 잉크로 잡는다.
# 한 가지 색으로 칠한 글만 따른다 — 아래를 모두 만족할 때:
#   · 몸통색의 채도가 _TINT_MIN_CHROMA 이상이고 바탕과의 (a, b) 거리가 _TINT_MIN_APART 이상 (누런 종이·색 바탕 위 같은 색 글 제외)
#   · 속 잉크 가운데 몸통색 몫이 _TINT_MIN_SHARE 이상 (글자·줄마다 색이 다른 글, 그러데이션 제외)
#   · 몸통색이 띠·단추 같은 속이 찬 넓은 판에 든 몫이 _TINT_MAX_PLATE 미만 (색 판 위의 흰/검은 글 제외)
#   · 몸통색이 마스크의 나머지보다 _TINT_MIN_DEPTH_RATIO배 이상 깊다 — 나머지가 _TINT_REST_SHARE 이상일 때 (색 테두리·색 판 제외)
_TINT_MIN_DISTANCE = 15.0       # 바탕과의 색 거리(Lab)가 이보다 작은 화소는 잉크가 아니다
_TINT_DISTANCE_SHARE = 0.35     # 가장 먼 쪽(95%) 거리의 이 몫에 못 미쳐도 잉크가 아니다
_TINT_CORE_DEPTH = 0.45         # 마스크 속 깊이가 가장 깊은 쪽(95%)의 이 몫 이상인 화소만 본다
_TINT_SEED_CHROMA = 20.0        # 으뜸 색조를 정할 때 보는 화소의 최소 채도
_TINT_HUE_WINDOW = 35.0         # 으뜸 색조에서 이 각도 안의 화소로 몸통색을 정한다
_TINT_MIN_CHROMA = 20.0
_TINT_MIN_APART = 20.0
_TINT_MIN_SHARE = 0.645
_TINT_MAX_PLATE = 0.5
_TINT_MIN_DEPTH_RATIO = 1.1
_TINT_REST_SHARE = 0.05
_TINT_PLATE_SIDE = 0.6          # 넓은 판: 짧은 변이 글자 크기의 이 배 이상이고
_TINT_PLATE_SOLID = (0.9, 0.7)  # 넓이가 볼록 껍질의 앞 값·둘러싼 네모의 뒤 값 이상
# 칠할 색은 몸통 가운데 바탕에서 먼 쪽의 가운뎃값 — 가는 획은 화소마다 종이와 섞여 전체 가운뎃값이 잉크보다 옅다. 먼 쪽의
# 채도가 전체보다 낮으면 검은 테·그림자가 섞인 것이라 전체 가운뎃값을 쓴다
_TINT_PURE_PERCENTILE = 60
# 글자 둘레의 밝기는 글자에 닿은 고리(글자 크기의 이 배 폭)에서 잰다 — 좁은 띠 위의 글은 상자 바깥 그림이 아니라 띠가 바탕이다
_TINT_RING_RATIO = 0.12


def _ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _plate_share(same, body, size):
    """몸통색 화소(body) 가운데 속이 찬 넓은 판에 든 몫 — same은 몸통색 영역(마스크 밖 포함)."""
    total = int(body.sum())
    if total == 0:
        return 0.0
    closed = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(3))
    _, labels = cv2.connectedComponents(closed, connectivity=8)
    plate = 0
    for index in np.unique(labels[body]):
        if index == 0:
            continue
        part = (labels == index).astype(np.uint8)
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < 20:
            continue
        (_, _), (width, height), _ = cv2.minAreaRect(contour)
        hull = cv2.contourArea(cv2.convexHull(contour))
        if (min(width, height) >= _TINT_PLATE_SIDE * size and area >= _TINT_PLATE_SOLID[0] * hull
                and area >= _TINT_PLATE_SOLID[1] * width * height):
            plate += int((body & (part > 0)).sum())
    return plate / total


def _peak_hue(hue, chroma, seed):
    """씨앗 화소의 으뜸 색조에 드는 화소."""
    bins = np.histogram(hue[seed], bins=36, range=(0, 360), weights=chroma[seed])[0]
    peak = (int(np.argmax(bins + np.roll(bins, 1) + np.roll(bins, -1))) + 0.5) * 10.0
    return np.abs((hue - peak + 180.0) % 360.0 - 180.0) <= _TINT_HUE_WINDOW


def _lab_rgb(color):
    """Lab 색의 RGB 값."""
    lab = np.clip([[[color[0] * 2.55, color[1] + 128.0, color[2] + 128.0]]], 0, 255).astype(np.uint8)
    return tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0])


def _painted(planes, distance, body, center, mask8, size, ground):
    """몸통 화소(body)와 그 가운뎃값(center)으로 정한 칠할 색, 그 밝기, 글자 둘레의 밝기 — ground는 둘레를 잴 수 없을 때의 밝기."""
    L, a, b = planes
    paint = tuple(center)
    if int(body.sum()) >= 10:
        pure = body & (distance >= float(np.percentile(distance[body], _TINT_PURE_PERCENTILE)))
        pure_a, pure_b = float(np.median(a[pure])), float(np.median(b[pure]))
        if float(np.hypot(pure_a, pure_b)) >= float(np.hypot(center[1], center[2])):
            paint = (float(np.median(L[pure])), pure_a, pure_b)
    reach = int(max(2, round(_TINT_RING_RATIO * size)))
    ring = (cv2.dilate(mask8, _ellipse(2 * reach + 3)) > 0) & ~(cv2.dilate(mask8, _ellipse(3)) > 0)
    around = float(np.median(L[ring])) if int(ring.sum()) >= 20 else ground
    return {"rgb": _lab_rgb(paint), "lightness": round(paint[0], 1), "ground": round(around, 1)}


def measure_text_tint(crop_rgb, glyph_mask, font_size):
    """원문 글자가 한 가지 색으로 칠해져 있으면 {"rgb": 칠할 색, "lightness": 그 색의 밝기 L, "ground": 글자 둘레의 밝기 L},
    무채색 글·여러 색 글·색 판 위의 글이면 None."""
    if crop_rgb is None or glyph_mask is None or crop_rgb.size == 0:
        return None
    mask = glyph_mask.astype(bool)
    if int(mask.sum()) < 20:
        return None
    L, a, b = _lab_planes(crop_rgb)
    chroma = np.hypot(a, b)
    if int((mask & (chroma >= _TINT_SEED_CHROMA)).sum()) < 10:
        return None
    size = float(font_size or min(crop_rgb.shape[:2]))
    mask8 = mask.astype(np.uint8)
    region = cv2.dilate(mask8, _ellipse(5)) > 0
    outside = ~(cv2.dilate(region.astype(np.uint8), _ellipse(7)) > 0)
    if int(outside.sum()) < 20:
        outside = ~region
        if int(outside.sum()) < 20:
            return None
    ground = (float(np.median(L[outside])), float(np.median(a[outside])), float(np.median(b[outside])))
    distance = np.sqrt((L - ground[0]) ** 2 + (a - ground[1]) ** 2 + (b - ground[2]) ** 2)
    far = float(np.percentile(distance[mask], 95))
    if far < _TINT_MIN_DISTANCE:
        return None
    depth = cv2.distanceTransform(mask8, cv2.DIST_L2, 3)
    top = float(np.percentile(depth[mask], 95))
    solid = distance >= max(_TINT_MIN_DISTANCE, _TINT_DISTANCE_SHARE * far)
    ink = mask & solid & (depth >= max(1.0, _TINT_CORE_DEPTH * top))
    if int(ink.sum()) < 10:
        ink = mask & solid
        if int(ink.sum()) < 10:
            return None
    seed = ink & (chroma >= _TINT_SEED_CHROMA)
    if int(seed.sum()) < 10:
        return None
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    near = seed & _peak_hue(hue, chroma, seed)
    body_l, body_a, body_b = float(np.median(L[near])), float(np.median(a[near])), float(np.median(b[near]))
    body_c = float(np.hypot(body_a, body_b))
    if body_c < _TINT_MIN_CHROMA or float(np.hypot(body_a - ground[1], body_b - ground[2])) < _TINT_MIN_APART:
        return None
    tinted = ((np.hypot(a - body_a, b - body_b) <= max(_TINT_AB_RADIUS[0], _TINT_AB_RADIUS[1] * body_c))
              & (chroma >= max(_TINT_CHROMA_FLOOR[0], _TINT_CHROMA_FLOOR[1] * body_c)))
    body = ink & tinted
    if int(body.sum()) < _TINT_MIN_SHARE * int(ink.sum()):
        return None
    same = tinted & (np.abs(L - body_l) <= _TINT_SAME_LIGHTNESS)
    inside, rest = mask & same, mask & ~same
    if (inside.any() and int(rest.sum()) >= _TINT_REST_SHARE * int(mask.sum())
            and float(depth[inside].mean()) < _TINT_MIN_DEPTH_RATIO * max(0.01, float(depth[rest].mean()))):
        return None
    if _plate_share(same, inside, size) >= _TINT_MAX_PLATE:
        return None
    return _painted((L, a, b), distance, body, (body_l, body_a, body_b), mask8, size, ground[0])


# ── 원문 색 테두리 ────────────────────────────────────────────────────────────
# 흰·검은·색 글자에 두른 색 테두리(흰 글자의 하늘색·분홍 테두리, 검은 글자의 금색 테두리)는 채움 둘레의 띠가 지운 바탕과 다른
# 한 가지 색인지로 찾는다. 아래를 모두 만족할 때만 따른다:
#   · 채움이 글자 마스크의 _TINT_RIM_MIN_FILL 이상 (색 글자의 속 빈 자리, 여러 색 글 제외)
#   · 채움 바로 밖 두 띠 가운데 하나에서 그 색의 몫이 _TINT_RIM_SHARE 이상 (한쪽만 색인 그림·이웃 글 제외)
#   · 그 몫이 절반 아래로 떨어지는 폭이 글자 크기의 _TINT_RIM_MAX_WIDTH배 이하 (색 판·띠 위의 글 제외)
#   · 채움과 밝기 차가 _TINT_RIM_CONTRAST 이상 (글자 가장자리의 번짐 제외)
_TINT_RIM_MIN_FILL = 0.15
_TINT_RIM_SHARE = 0.7
_TINT_RIM_MAX_WIDTH = 0.2
_TINT_RIM_CONTRAST = 30.0
_TINT_RIM_MIN_CHROMA = 20.0
_TINT_RIM_APART = 15.0            # 지운 바탕과의 색 거리(Lab)가 이보다 작은 화소는 글자가 아니다
_TINT_RIM_FILL_CHROMA = 15.0      # 흰·검은 채움의 최대 채도
_TINT_RIM_FILL_LIGHTNESS = (25.0, 80.0)   # 검은 채움의 최대 밝기, 흰 채움의 최소 밝기


def color_row_looks(page_data, look):
    """컬러 원고에서 줄마다 잰 모양을 줄 수가 맞을 때만 돌려준다."""
    rows = look.get("row_looks")
    if not rows or len(rows) != len(look["rows"]):
        return ()
    original = page_data.image_rgb
    return rows if original is not None and not is_grayscale(original) else ()


def measure_tint_rim(orig_rgb, erased_rgb, glyph_mask, font_size, tint_rgb=None):
    """원문 글자의 색 테두리 {"rgb": 테두리 색, "px": 글자 밖으로 보이는 폭, "fill": "light"/"dark"/"tint"} — 없으면 None.

    세 조각은 같은 자리·크기(원문, 지운 그림, 글자 마스크). tint_rgb는 글자색을 이미 쟀을 때 그 색(채움을 그 색으로 본다).
    """
    if orig_rgb is None or erased_rgb is None or glyph_mask is None or not glyph_mask.any():
        return None
    L, a, b = _lab_planes(orig_rgb)
    back_l, back_a, back_b = _lab_planes(cv2.blur(erased_rgb, (5, 5)))
    chroma = np.hypot(a, b)
    own = np.sqrt((L - back_l) ** 2 + (a - back_a) ** 2 + (b - back_b) ** 2) >= _TINT_RIM_APART
    changed = (orig_rgb != erased_rgb).any(axis=2)
    region = cv2.dilate(glyph_mask.astype(np.uint8), _ellipse(5)) > 0
    if tint_rgb is not None:
        color = tuple(float(plane[0, 0]) for plane in _lab_planes(np.array([[tint_rgb]], np.uint8)))
        fills = {"tint": _near_color(L, a, b, chroma, color, _TINT_SAME_LIGHTNESS)}
    else:
        plain = chroma < _TINT_RIM_FILL_CHROMA
        fills = {"light": plain & (L >= _TINT_RIM_FILL_LIGHTNESS[1]), "dark": plain & (L <= _TINT_RIM_FILL_LIGHTNESS[0])}
    size = float(font_size or 20)
    min_area = max(12, int((_MIN_FILL_COMPONENT_RATIO * size) ** 2))
    best, best_score = None, 0.0
    for name, fill in fills.items():
        num, labels, stats, _ = cv2.connectedComponentsWithStats((fill & region & own).astype(np.uint8), connectivity=8)
        keep = np.zeros(num, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        fill = keep[labels]
        filled = float(fill.sum()) / float(glyph_mask.sum())
        if fill.sum() < _MIN_FILL_PX or filled < _TINT_RIM_MIN_FILL:
            continue
        dist = cv2.distanceTransform((~fill).astype(np.uint8), cv2.DIST_L2, 5)
        beside = (dist > 1) & (dist <= 3) & changed
        seed = beside & own & (chroma >= _TINT_RIM_MIN_CHROMA)
        if beside.sum() < 30 or seed.sum() < 0.5 * beside.sum():
            continue
        same = own & _near_color(L, a, b, chroma, [float(np.median(plane[seed])) for plane in (L, a, b)], _TINT_RIM_SAME_LIGHTNESS)
        share = []
        for k in range(2, int(round(_RIM_SEARCH_RATIO * size)) + 5):
            ring = (dist > k - 1) & (dist <= k) & changed
            if ring.sum() < 15:
                break
            share.append(float(same[ring].mean()))
        width = next((i for i, value in enumerate(share) if value < _RIM_COVER), None)
        if not width or max(share[:2]) < _TINT_RIM_SHARE or width + 1 > _TINT_RIM_MAX_WIDTH * size:
            continue
        band = same & (dist > 1) & (dist <= width + 1)
        if int(band.sum()) < 20:
            continue
        rim = [float(np.median(plane[band])) for plane in (L, a, b)]
        score = max(share[:2]) * filled
        if (np.hypot(rim[1], rim[2]) < _TINT_RIM_MIN_CHROMA or score <= best_score
                or abs(rim[0] - float(np.median(L[fill]))) < _TINT_RIM_CONTRAST):
            continue
        best = {"rgb": _lab_rgb(rim), "px": float(width + 1), "fill": name}
        best_score = score
    return best


# ── 지운 그림으로 다시 정하는 글자색 ────────────────────────────────────────────
# 글자 마스크에는 글자를 두른 테두리와 색 판이 함께 들어, 한 색의 몫만 보면 흰 테두리를 두른 색 글자를 여러 색 글로 읽는다.
# 지운 그림을 바탕 삼으면 지워진 화소만 남으므로, 그 색들 가운데 어느 것이 글자인지를 자리로 가린다:
#   · 다른 색 잉크를 속에 가둔 덩어리는 글자를 두른 테두리나 판이다 — 글자에서 뺀다
#   · 글자색은 글자 크기만 한 칸의 절반이 넘는 곳에 나타난다 (낱말 하나만 색이 다른 글, 여러 색 글 제외)
#   · 글자는 테두리·판보다 마스크 안쪽에 있다 — 그런 색이 여럿이면 가장 안쪽의 색이 글자다
#   · 글자에 닿은 둘레색을 글자 밝기까지 어둡게 한 색과의 (a, b) 거리가 _TINT_MIN_APART 이상이다 — 누런 종이·세피아·스캔
#     잡색 위의 검은 잉크는 종이색이 비쳐 색을 띠지만 그 선을 벗어나지 않는다
# 글씨 모양 모델이 유채색 글이라 답한 글에만 쓴다 — 무채색으로 읽은 글의 둘레 그림에서 색을 줍지 않는다
_PAINT_HUES = 3                 # 으뜸 색조를 이만큼까지 차례로 본다
_PAINT_CELL_INK = 0.06          # 칸 넓이의 이 몫만큼은 잉크가 있어야 글자가 든 칸이다
_PAINT_CELL_SHARE = 0.15        # 칸의 잉크 가운데 이 몫 이상이면 그 색이 나타난 칸이다
_PAINT_MIN_CELLS = 0.5
_PAINT_HELD_SHARE = 0.15        # 속에 가둔 다른 색 잉크가 덩어리 넓이의 이 몫 이상이면 두른 것이다
_PAINT_MIN_PART = 12            # 이보다 작은 덩어리(px)는 두른 것인지 보지 않는다


def _holding_parts(same, ink, planes):
    """(same 가운데 다른 색 잉크를 속에 가둔 덩어리 — 글자를 두른 테두리·판, 그 속의 잉크). 속의 색이 덩어리 바깥에도
    이어지면 글자의 빈 속으로 비친 테두리이므로 가둔 것으로 세지 않는다."""
    height, width = same.shape
    holding, inside = np.zeros_like(same), np.zeros_like(same)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(same.astype(np.uint8), connectivity=8)
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < _PAINT_MIN_PART:
            continue
        view = np.s_[max(0, y - 3):min(height, y + h + 3), max(0, x - 3):min(width, x + w + 3)]
        part = cv2.copyMakeBorder((labels[view] == index).astype(np.uint8), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = cv2.drawContours(np.zeros_like(part), contours, -1, 1, -1)
        rim = (cv2.dilate(solid, _ellipse(5)) > cv2.dilate(solid, _ellipse(3)))[3:-3, 3:-3]
        held = (solid > part)[3:-3, 3:-3] & ink[view]
        if held.sum() < _PAINT_HELD_SHARE * area:
            continue
        inner = [float(np.median(plane[view][held])) for plane in planes]
        gap = np.sqrt(sum((plane[view] - value) ** 2 for plane, value in zip(planes, inner)))
        if rim.any() and np.mean((ink[view] & (gap <= _TINT_RIM_CONTRAST))[rim]) >= _RIM_COVER:
            continue
        holding[view] |= labels[view] == index
        inside[view] |= held
    return holding, inside


def read_letter_paint(orig_rgb, erased_rgb, glyph_mask, font_size):
    """유채색 글의 글자색을 지운 그림을 바탕 삼아 다시 정한다 (세 조각은 같은 자리·크기).

    한 가지 색으로 칠한 글이면 {"tint": measure_text_tint와 같은 값, 글자에 닿은 테두리가 희거나 검으면 그 색 "rim"도,
    "bare": 테두리 없이 썼는가}, 한 가지 색 판이나 테두리가 두른 흰 글이면 {"rim_tint": measure_tint_rim과 같은 값},
    여러 색이 섞였거나 검은 글이면 None."""
    mask = glyph_mask.astype(bool)
    L, a, b = planes = _lab_planes(orig_rgb)
    back = _lab_planes(cv2.blur(erased_rgb, (5, 5)))
    chroma = np.hypot(a, b)
    distance = np.sqrt(sum((plane - under) ** 2 for plane, under in zip(planes, back)))
    ink = mask & (distance >= _TINT_MIN_DISTANCE)
    if ink.sum() < _MIN_FILL_PX:
        return None
    size = float(font_size or 20)
    side = max(6, int(round(size)))
    ys, xs = np.nonzero(ink)
    column, row = (xs - xs.min()) // side, (ys - ys.min()) // side
    cell = row * (column.max() + 1) + column
    filled = np.bincount(cell)
    lettered = filled >= _PAINT_CELL_INK * side * side
    if not lettered.any():
        return None

    def spread(part):
        """그 색이 나타난 칸의 몫."""
        return float(np.mean(np.bincount(cell, part[ys, xs], len(filled))[lettered] >= _PAINT_CELL_SHARE * filled[lettered]))

    colors = {"light": ink & (chroma < _TINT_RIM_FILL_CHROMA) & (L >= _TINT_RIM_FILL_LIGHTNESS[1]),
              "dark": ink & (chroma < _TINT_RIM_FILL_CHROMA) & (L <= _TINT_RIM_FILL_LIGHTNESS[0])}
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    left = ink & (chroma >= _TINT_SEED_CHROMA)
    for index in range(_PAINT_HUES):
        if left.sum() < _MIN_FILL_PX:
            break
        near = left & _peak_hue(hue, chroma, left)
        same = ink & _near_color(L, a, b, chroma, [float(np.median(plane[near])) for plane in planes], _TINT_SAME_LIGHTNESS)
        colors[index] = same
        left &= ~near & ~same
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    found = []
    for name, part in colors.items():
        holding, inside = _holding_parts(part, ink, planes)
        body = part & ~holding
        rest = ink & ~part & ~inside
        if body.any() and spread(body) > _PAINT_MIN_CELLS:
            deeper = float(depth[body].mean() / max(0.01, depth[rest].mean())) if rest.any() else np.inf
            if deeper > 1.0:
                found.append((deeper, name, body))
    if not found:
        return None
    _, name, body = max(found, key=lambda item: item[0])
    if name == "dark":
        return None
    # 글자에 닿은 띠는 획만 한 덩어리에서 잰다 — 바탕 무늬의 점이 섞이면 띠가 아니라 무늬의 둘레를 보게 된다
    _, labels, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    strokes = stats[:, cv2.CC_STAT_AREA] >= max(_PAINT_MIN_PART, (_MIN_FILL_COMPONENT_RATIO * size) ** 2)
    beyond = cv2.distanceTransform((~(body & strokes[labels])).astype(np.uint8), cv2.DIST_L2, 5)
    beside = (beyond > 1) & (beyond <= 3) & ~body
    if not beside.any():
        return None
    if name == "light":
        around = beside & (chroma >= _TINT_RIM_MIN_CHROMA)
        if not around.any():
            return None
        color = [float(np.median(plane[around])) for plane in planes]
        ring = _near_color(L, a, b, chroma, color, _TINT_RIM_SAME_LIGHTNESS)
        if (ring[beside].mean() < _RIM_COVER or spread(ring) < _TINT_RIM_SHARE
                or float(np.median(L[body])) - color[0] < _WHITE_LIFT):
            return None  # 한 가지 색이 글자마다 두르지 않았거나 그 색으로 둘러도 흰 글자가 드러나지 않는다
        return {"rim_tint": {"rgb": _lab_rgb(color), "px": 2.0, "fill": "light"}}
    center = [float(np.median(plane[body])) for plane in planes]
    under = [float(np.median(plane[beside])) for plane in planes]
    shade = min(1.0, center[0] / max(1.0, under[0]))
    if (np.hypot(center[1], center[2]) < _TINT_MIN_CHROMA
            or np.hypot(center[1] - shade * under[1], center[2] - shade * under[2]) < _TINT_MIN_APART):
        return None
    # 획 가장자리는 바탕이나 글자에 닿은 색과 섞여 있으므로 둘 모두에서 먼 화소의 색을 중심으로 몸통을 다시 고른다
    apart = np.minimum(distance, np.sqrt(sum((plane - value) ** 2 for plane, value in zip(planes, under))))
    pure = body & (apart >= float(np.percentile(apart[body], _TINT_PURE_PERCENTILE)))
    again = ink & ~(colors[name] & ~body) & _near_color(
        L, a, b, chroma, [float(np.median(plane[pure])) for plane in planes], _TINT_SAME_LIGHTNESS)
    center = [float(np.median(plane[again])) for plane in planes]
    tint = _painted(planes, apart, again, center, mask.astype(np.uint8), size, under[0])
    for level, part, lightness in ((255, colors["light"], 100.0), (0, colors["dark"], 0.0)):
        if part[beside].mean() >= _RIM_COVER and abs(tint["lightness"] - lightness) >= _TINT_RIM_CONTRAST:
            tint["rim"] = (level,) * 3
    return {"tint": tint, "bare": bool(np.mean(distance[beside] >= _TINT_MIN_DISTANCE) < _RIM_BARE_COVER)}


RULE_LENGTHS = _RULE_LENGTHS
