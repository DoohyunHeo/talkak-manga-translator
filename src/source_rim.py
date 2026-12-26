"""원고의 검은 획 바깥과 같은 자리의 지운 바탕을 비교한다."""
import cv2
import numpy as np

from src.bubble_shape import shows_through

_WIDE_RINGS = (6, 9), (9, 14), (14, 21)  # 넓은 흰 띠가 끝났는지 볼 거리 (획에서 떨어진 px)
_WIDE_LIFT = 0.6          # 4~6px 떨어진 자리도 이만큼 밝아졌으면 아직 흰 띠 안일 수 있다
_WIDE_DROP = 0.4          # 띠를 벗어나면 밝아진 몫이 이만큼 떨어진다
_WIDE_STEP = 5            # 원고에서 띠가 그 바깥보다 이만큼 밝아야 띠다 — 지운 바탕만 어두워진 것을 띠로 보지 않는다
_WIDE_TONED = 0.5         # 획 둘레에서 흰 종이가 아닌 바탕이 이만큼은 되어야 한다 — 흰 바탕에서는 테두리를 둘러도 안 보인다
_LINE_LUMA = 200          # 이보다 어두우면 비치는 그림의 선
_LINE_FAR_SHARE = 0.05    # 글자에서 떨어진 자리에 선이 이 몫 이상 지나야 끊겼는지 볼 수 있다
_LINE_CUT_RATIO = 1 / 3   # 글자 바로 옆의 선이 떨어진 자리의 이 배 이하이면 흰 띠에서 끊긴 것


def _white_band(source, ground):
    """흰 띠가 보이면 True, 바탕이 이어지면 False, 둘을 가르기 어려우면 None."""
    source = source.astype(np.float32)
    ground = ground.astype(np.float32)
    ink = (source < 140) & (ground - source > 65)
    if ink.sum() < 30:
        return None
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    # 흰 종이 위에서는 흰 띠가 없어도 같은 값이다. 망점 한 주기 안팎의 평균으로 표본을 고른다.
    tone = cv2.blur(ground, (5, 5))
    readable = (tone >= 100) & (tone < 245)

    def lift(inner, outer):
        ring = (distance > inner) & (distance <= outer)
        sample = ring & readable
        if sample.sum() < max(30, 0.05 * ring.sum()):
            return None
        # 지운 바탕에서 흰색까지 남은 밝기 차 중 원고에서 실제로 밝아진 몫
        back = ground[sample]
        room = 255 - back
        delta = source[sample] - back
        # 지운 범위 밖이거나 원고가 바탕보다 크게 어두우면 바탕을 복원했는지 알 수 없다.
        if room.mean() < 10 or np.count_nonzero(delta) < 15 or delta.mean() < -0.15 * back.mean():
            return None
        return float(delta.sum() / room.sum())

    # 첫 화소는 획의 흐린 가장자리다. 바로 다음 두 고리와 그 바깥을 따로 잰다.
    near, middle, far = lift(1, 2), lift(2, 3), lift(4, 6)
    if near is None or middle is None or far is None:
        return None
    if min(near, middle) >= 0.4 and min(near, middle) - far >= 0.2:
        return True
    around = (distance > 2) & (distance <= 6)
    if min(middle, far) >= _WIDE_LIFT and readable[around].mean() >= _WIDE_TONED:
        # 4~6px까지 밝으면 띠가 그보다 넓은 것인지, 밝아진 몫이 뚝 떨어지는 곳을 찾을 때까지 더 나가서 본다
        for inner, outer in _WIDE_RINGS:
            beyond = lift(inner, outer)
            if beyond is not None and far - beyond >= _WIDE_DROP:
                outside = (distance > inner) & (distance <= outer) & readable
                return True if source[around & readable].mean() - source[outside].mean() >= _WIDE_STEP else None
    if max(near, middle) < 0.25 and (near + middle) / 2 < 0.2 and far < 0.25:
        return False
    return None


def _lines_cut_short(source, ground):
    """비치는 그림의 선이 글자 둘레에서 끊기는가 — 바탕이 거의 흰색이라 밝기 차이로는 흰 띠를 볼 수 없는 말풍선을 위한 것."""
    ink = (source < 140) & (ground.astype(np.int16) - source > 65)
    kernel = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, kernel)     # 가는 그림 선은 빼고 글자 획만
    letters = (cv2.dilate(core, kernel) > 0) & ink
    if letters.sum() < 60:
        return False
    distance = cv2.distanceTransform((~letters).astype(np.uint8), cv2.DIST_L2, 5)

    def lines(inner, outer):
        ring = (distance > inner) & (distance <= outer)
        return float((source[ring] < _LINE_LUMA).mean()) if ring.sum() >= 30 else None

    near, far = lines(1.5, 3.5), lines(4.5, 9)
    return near is not None and far is not None and far >= _LINE_FAR_SHARE and near <= _LINE_CUT_RATIO * far


def mark_source_rims(page, gray):
    original = page.image_rgb
    if original is None or original.shape[:2] != gray.shape:
        return
    bubble_boxes = {id(bubble.text_element): bubble.bubble_box for bubble in page.speech_bubbles}
    for text in page.text_elements():
        look = text.look or {}
        if (not text.translated_text or text.look_chosen or look.get("polarity") == "light"
                or any(look.get(k) for k in ("outline", "white", "tint", "rim_tint", "item_looks"))):
            continue
        x, y, right, bottom = (max(0, int(v)) for v in text.text_box[:4])
        ground = gray[y:bottom, x:right]
        if not ground.size:
            continue
        source = cv2.cvtColor(original[y:bottom, x:right], cv2.COLOR_RGB2GRAY)
        band = _white_band(source, ground)
        if (band is None and look.get("polarity") == "dark" and "dark" not in (look.get("bare") or ())
                and id(text) in bubble_boxes and _lines_cut_short(source, ground)
                and shows_through(gray, bubble_boxes[id(text)], text.text_box)):
            band = True
        if band is False and (look.get("rim_px") or look.get("basis") == "halo"
                              or look.get("polarity") != "dark"):
            continue
        if band is not None:
            text.look = {**look, "white_band": band}
