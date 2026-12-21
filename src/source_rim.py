"""원고의 검은 획 바깥과 같은 자리의 지운 바탕을 비교한다."""
import cv2
import numpy as np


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
    if max(near, middle) < 0.25 and (near + middle) / 2 < 0.2 and far < 0.25:
        return False
    return None


def mark_source_rims(page, gray):
    original = page.image_rgb
    if original is None or original.shape[:2] != gray.shape:
        return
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
        if band is False and (look.get("rim_px") or look.get("basis") == "halo"
                              or look.get("polarity") != "dark"):
            continue
        if band is not None:
            text.look = {**look, "white_band": band}
