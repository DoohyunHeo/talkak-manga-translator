"""식자 글꼴의 획 폭을 재고, 굵기로 고른 글씨체에 더할 합성 굵기 배율과 획 폭 하한을 정한다."""
import functools
from dataclasses import replace
import cv2
import numpy as np
from src import config
from src.font_family import MIDDLE_SHARE
from src.text_renderer import DEFAULT_STYLES, compose_text_layer

# 굵은 파일의 획 폭이 보통 파일의 이 배율보다 작으면 자동 모드에서 합성 굵게를 더한다.
_BOLD_STROKE_MIN_RATIO = 1.25
_STROKE_SAMPLE = "한글식자기준본문"
_STROKE_SAMPLE_PX = 48


def _sample_ink(font_path):
    """그 글꼴로 기준 문자열을 _STROKE_SAMPLE_PX 크기에 그린 잉크 마스크."""
    style = replace(DEFAULT_STYLES["standard"], embolden=False, stroke_width=0)
    layer, _, _, _ = compose_text_layer(_STROKE_SAMPLE, 300, 60, font_path, _STROKE_SAMPLE_PX, style)
    return np.asarray(layer)[..., 3] > 127


@functools.lru_cache(maxsize=16)
def _stroke_px(font_path):
    """그 글꼴로 기준 문자열을 _STROKE_SAMPLE_PX 크기에 그렸을 때의 평균 획 폭 (잉크 넓이 × 2 ÷ 가장자리 픽셀 수)."""
    ink = _sample_ink(font_path)
    inner = ink.copy()
    inner[1:, :] &= ink[:-1, :]
    inner[:-1, :] &= ink[1:, :]
    inner[:, 1:] &= ink[:, :-1]
    inner[:, :-1] &= ink[:, 1:]
    edge = int(ink.sum() - inner.sum())
    return 2.0 * float(ink.sum()) / edge if edge else 0.0


def glyph_stroke_px(font_path, font_size, style=None) -> float:
    """그 글꼴을 그 크기로 그릴 때의 획 폭 px — style이 합성 굵게를 더하면 그 두께까지. 재다가 실패하면 0. 없는 글꼴
    경로는 렌더러가 기본 글꼴로 대신 그리므로 그 글꼴의 획 폭이 나온다."""
    try:
        px = _stroke_px(font_path) / _STROKE_SAMPLE_PX * float(font_size)
    except Exception:  # noqa: BLE001
        return 0.0
    if style is not None and style.embolden:
        px += float(style.embolden_amount) * _EMBOLDEN_PER_EM * float(font_size)
    if style is not None and style.min_stroke_px > 0 and px > 0:
        px = max(px, float(style.min_stroke_px))
    return px


# 그릴 획 폭의 하한 px — 가는 글꼴을 작게 그리면 획이 한 화소에 못 미쳐 흐리게 뭉개진다. 글자 크기와 상관없이 획이
# 이보다 가늘어지지 않게 모자란 만큼 덧칠한다 (text_renderer._embolden_width)
_MIN_STROKE_PX = 1.2


def with_font_stroke_floor(style, font_path):
    """획 폭 하한을 실은 모양. 속 빈 글꼴(윤곽선이 곧 획)과 획 폭을 못 재는 글꼴은 그대로 둔다."""
    if not font_path:
        return style
    try:
        if hollow_font(font_path)[0]:
            return style
        ratio = _stroke_px(font_path) / _STROKE_SAMPLE_PX
    except Exception:  # noqa: BLE001 — 글꼴을 못 읽으면 하한 없이 그린다
        return style
    return replace(style, min_stroke_px=_MIN_STROKE_PX, stroke_per_em=ratio) if ratio > 0 else style


def with_stroke_floor(style, floor_px):
    """획 폭 하한을 floor_px로 바꾼 모양 — 기본 하한(_MIN_STROKE_PX) 밑으로는 내리지 않는다. 하한을 싣지 않은 모양(속 빈
    글꼴·획 폭을 못 재는 글꼴)은 그대로 둔다."""
    if style.min_stroke_px <= 0:
        return style
    return replace(style, min_stroke_px=max(_MIN_STROKE_PX, float(floor_px)))


# 기준 문자열의 잉크 가운데 속에 구멍을 품은 덩어리에 든 것이 이 비율 이상이면 속 빈(외곽선) 글꼴 — 보통 글꼴은 ㅇ·ㅁ·ㅂ처럼
# 닫힌 획에만 구멍이 있고, 외곽선 글꼴은 획마다 윤곽선이 닫혀 잉크 대부분이 구멍을 품은 덩어리다
_HOLLOW_MIN_SHARE = 0.7
_HOLLOW_MIN_PIECE_PX = 12


@functools.lru_cache(maxsize=16)
def hollow_font(font_path):
    """(속 빈 글꼴인가, 획 속 빈 곳의 반폭 ÷ 글자 크기). 속 빈 글꼴은 테두리를 두르면 글자 몸통이 테두리 색으로 찬다.
    재다가 실패하면 (False, 0) — 그 답도 글꼴 경로마다 기억해 다시 재지 않는다."""
    try:
        ink = _sample_ink(font_path).astype(np.uint8)
    except Exception:  # noqa: BLE001
        return False, 0.0
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return False, 0.0
    pieces = [i for i, c in enumerate(contours)
              if hierarchy[0][i][3] < 0 and cv2.contourArea(c) >= _HOLLOW_MIN_PIECE_PX]
    if not pieces:
        return False, 0.0
    count, labels = cv2.connectedComponents(ink, connectivity=8)
    sizes = np.bincount(labels.ravel(), minlength=count)
    holed = {int(labels[tuple(contours[i][0][0][::-1])]) for i in pieces if hierarchy[0][i][2] >= 0}
    if sum(int(sizes[label]) for label in holed) < _HOLLOW_MIN_SHARE * int(ink.sum()):
        return False, 0.0
    # 획 속 빈 곳의 반폭: 구멍마다 가장 깊은 자리까지의 거리 — 닫힌 글자(ㅇ·ㅁ)의 가운데 빈 곳은 더 넓으므로 가운데 값으로
    filled = np.zeros_like(ink)
    cv2.drawContours(filled, [contours[i] for i in pieces], -1, 1, thickness=cv2.FILLED)
    holes = ((filled > 0) & (ink == 0)).astype(np.uint8)
    count, labels = cv2.connectedComponents(holes, connectivity=4)
    depth = cv2.distanceTransform(holes, cv2.DIST_L2, 3)
    deepest = [float(depth[labels == i].max()) for i in range(1, count) if int((labels == i).sum()) >= _HOLLOW_MIN_PIECE_PX]
    return True, (float(np.median(deepest)) / _STROKE_SAMPLE_PX if deepest else 0.0)


def needs_synthetic_bold() -> bool:
    """굵은 대사(shouting)에 합성 굵게를 더할지 — 보통 글꼴과 같은 가족의 굵은 파일이 없거나, 있어도 보통 파일보다 획이
    _BOLD_STROKE_MIN_RATIO배 굵지 않을 때. 강조가 보통 대사와 구별되어 보여야 한다."""
    bold = config.BOLD_FONT
    if bold is None or bold.synthetic:
        return True
    try:
        base = _stroke_px(config.FONT_MAP.get("standard", config.DEFAULT_FONT_PATH))
        return base > 0 and _stroke_px(bold.path) < _BOLD_STROKE_MIN_RATIO * base
    except Exception:  # noqa: BLE001 — 글꼴을 못 읽으면 굵은 파일만으로 그린다
        return False


def bold_embolden_amount() -> float:
    """굵은 대사(shouting)에 더하는 합성 굵기 배율 — 설정(BOLD_EMBOLDEN)을 따르고, 자동(음수)이면 굵은 파일이
    모자랄 때(needs_synthetic_bold) 1, 아니면 0."""
    amount = float(config.BOLD_EMBOLDEN)
    if amount < 0:
        return 1.0 if needs_synthetic_bold() else 0.0
    return amount


# 합성 굵게 배율 1이 획에 더하는 두께 ÷ 글자 크기 (text_renderer._embolden_width, 글자 크기 36px 이상일 때)
_EMBOLDEN_PER_EM = 1.0 / 32


def middle_embolden_amount() -> float:
    """중간 굵기 대사(semibold)에 더하는 합성 굵기 배율 — 따로 고른 글꼴 파일로 그리면 0.

    평범한 대사 글꼴로 그릴 때는 획 폭이 평범한 대사에서 굵은 대사로 가는 길의 MIDDLE_SHARE 지점이 되는 배율: 굵은 대사
    글꼴 파일과 평범한 대사 글꼴의 획 폭 차이의 그만큼을 메우고, 굵은 대사에 더하는 합성 굵기도 그만큼 더한다."""
    middle = config.MIDDLE_FONT
    if middle is not None and not middle.synthetic:
        return 0.0
    amount = MIDDLE_SHARE * bold_embolden_amount()
    bold = config.BOLD_FONT
    if bold is not None and not bold.synthetic:
        try:
            gap = _stroke_px(bold.path) - _stroke_px(config.FONT_MAP.get("standard", config.DEFAULT_FONT_PATH))
        except Exception:  # noqa: BLE001 — 글꼴을 못 읽으면 합성 굵기 몫만 더한다
            gap = 0.0
        amount += MIDDLE_SHARE * max(gap, 0.0) / (_STROKE_SAMPLE_PX * _EMBOLDEN_PER_EM)
    return round(min(amount, config.BOLD_EMBOLDEN_MAX), 2)


# 굵기를 글꼴 파일이나 굵기 판정으로 정하는 글씨체 — 그 밖의 글씨체(손글씨·장식 글씨)는 글꼴이 하나뿐이라, 원문이 굵게 쓴
# 글이면 글꼴은 그대로 두고 획만 키운다
OWN_WEIGHT_STYLES = frozenset({"standard", "narration", "shouting", "semibold"})


def full_embolden_amount(font_style) -> float:
    """그 글씨체 글꼴의 획 폭이 굵은 대사의 획 폭(글꼴 파일 + 합성 굵기)만큼 되게 하는 합성 굵기 배율.

    글꼴이 이미 그만큼 굵으면 0. 속 빈 글꼴도 0 — 윤곽선이 곧 획이라 키우면 속이 메워진다."""
    try:
        path = config.FONT_MAP.get(font_style, config.DEFAULT_FONT_PATH)
        if hollow_font(path)[0]:
            return 0.0
        own = _stroke_px(path)
        bold = config.BOLD_FONT
        bold_path = (bold.path if bold is not None and not bold.synthetic
                     else config.FONT_MAP.get("standard", config.DEFAULT_FONT_PATH))
        target = _stroke_px(bold_path) / _STROKE_SAMPLE_PX + bold_embolden_amount() * _EMBOLDEN_PER_EM
    except Exception:  # noqa: BLE001 — 글꼴을 못 읽으면 글꼴 굵기 그대로 그린다
        return 0.0
    amount = (target - own / _STROKE_SAMPLE_PX) / _EMBOLDEN_PER_EM
    return round(min(max(amount, 0.0), config.BOLD_EMBOLDEN_MAX), 2)


def synthetic_bold_amount(font_style, stroke_gain=None):
    """그 글씨체에 더하는 합성 굵기 배율 — 글씨체의 기본 모양 그대로 그릴 때는 None.

    굵기로 고른 글씨체(중간 굵기 대사·굵은 대사)는 정해진 배율. 손글씨·장식 글씨는 stroke_gain(굵은 대사의 획 폭 쪽으로 키울
    몫, 0~1)만큼이고, 그 배율이 글씨체의 기본 합성 굵기를 넘을 때만 준다."""
    if font_style == "shouting":
        return bold_embolden_amount()
    if font_style == "semibold":
        return middle_embolden_amount()
    if stroke_gain and font_style not in OWN_WEIGHT_STYLES:
        amount = round(stroke_gain * full_embolden_amount(font_style), 2)
        base = DEFAULT_STYLES.get(font_style)
        base_amount = float(base.embolden_amount) if base is not None and base.embolden else 0.0
        return amount if amount > base_amount else None
    return None
