"""글자 상자에서 원문과 글자 속성을 추출한다.

원본 조각의 본문 판독을 거른 뒤 남은 조각의 후리가나와 크기·굵기를 측정한다.
탐지·박스 병합과 페이지 구조화는 호출자가 detection·page_structure에서 직접 실행한다.
"""
import logging
import re
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

from src import config
# 기존 탐지·병합 호출 경로와의 호환을 위해 재노출한다.
from src.detection import detect_objects, merge_text_boxes  # noqa: F401
from src.font_analysis import measure_font_properties
from src.furigana import read_furigana
from src.data_models import TextElement

logger = logging.getLogger(__name__)


def _prepare_crops(text_items, batch_images_rgb):
    """글자 상자마다 원본 크롭(item["crop"])을 만든다 — 글자 읽기와 크기·기울기 측정이 같이 쓴다.

    글자 읽기와 크기·굵기 모델에는 후리가나 열을 제거하지 않은 원본 조각을 넘긴다.
    """
    crops = []
    for item in text_items:
        image_rgb = batch_images_rgb[item["page_idx"]]
        coords = item["box"].astype(int)
        item["crop"] = Image.fromarray(image_rgb[coords[1]:coords[3], coords[0]:coords[2]])
        crops.append(item["crop"])
    return crops


def extract_text_properties(models, batch_images_rgb, text_items, stats=None, clock=None):
    """본문을 읽어 걸러낸 뒤, 남은 조각의 후리가나를 읽고 크기와 굵기를 잰다.

    stats(dict)가 오면 걸러낸 이유별 개수를 더한다: 빈 판독(ocr_empty), 글자가 아닌 판독
    (ocr_invalid), 그림으로 판단(artwork). clock(StageClock)이 오면 읽기·글자 크기 재기 시간을 더한다.
    """
    stats = stats if stats is not None else {}
    if not text_items:
        return []

    crops_for_ocr = _prepare_crops(text_items, batch_images_rgb)

    logger.info(f"Running batch OCR for {len(crops_for_ocr)} text crops...")
    started = time.perf_counter()
    read = getattr(models["ocr"], "read", None)
    if read is not None:
        all_ocr_results, split, confidence = read(crops_for_ocr)
    else:
        all_ocr_results = models["ocr"](crops_for_ocr)
        split, confidence = [False] * len(crops_for_ocr), [None] * len(crops_for_ocr)
    unsure_below = config.UNSURE_READING_LEVELS[config.ARTWORK_FILTER]
    ocr_elapsed = time.perf_counter() - started
    # 뒤의 두 모델에는 남길 조각만, 본문 판독과 같은 순서로 보낸다.
    # 모델 오류 시 종전처럼 통계를 건드리지 않도록 성공한 뒤에 합친다.
    kept = []
    dropped = Counter()
    for i, item in enumerate(text_items):
        ocr_text = all_ocr_results[i]
        if not ocr_text:
            dropped["ocr_empty"] += 1
            continue
        if not _is_valid_text(ocr_text, item["box"]):
            dropped["ocr_invalid"] += 1
            continue
        if item.get("class_name") == "free_text" and _is_long_mark_only(ocr_text):
            dropped["ocr_invalid"] += 1
            continue
        if _is_probably_artwork(item.get("crop")):
            # 컬러 일러스트를 텍스트로 오인하면 그림을 지우고 글자를 식자하는
            # 사고가 난다. 만화 글자는 컬러 페이지에서도 저채도이므로
            # 고채도 크롭은 그림으로 판정해 버린다.
            logger.info(f"Filtered high-saturation (artwork-like) text box: '{ocr_text[:12]}'")
            dropped["artwork"] += 1
            continue
        # 탐지 점수가 설정의 문턱(ARTWORK_FILTER)보다 낮고 세 판독(CPT·Supernova·VL)이 모두 엇갈린 상자는 그림
        # 선·낙서·효과음을 글자로 잡은 것으로 본다 — 번역하면 그림을 지우고 엉뚱한 글을 얹는다. 점수가 낮아도 둘 이상이
        # 같거나 닮게 읽은 상자(작은 대사·이름표·손글씨)는 둔다 (ocr_ensemble.readings_split)
        if split[i] and item.get("score", 1.0) < config.ARTWORK_FILTER_LEVELS[config.ARTWORK_FILTER]:
            logger.info(f"탐지 점수 {item['score']:.2f}에 판독이 모두 엇갈린 상자를 그림으로 보고 뺍니다: '{ocr_text[:12]}'")
            dropped["artwork"] += 1
            continue
        kept.append(i)

    started = time.perf_counter()
    if kept:
        manga_ocr = getattr(models["ocr"], "manga", models["ocr"])
        ruby = read_furigana(
            getattr(models["ocr"], "hayai", manga_ocr), manga_ocr,
            [crops_for_ocr[i] for i in kept], [all_ocr_results[i] for i in kept],
        )
    if clock is not None:
        clock.add("글자 읽기", ocr_elapsed + (time.perf_counter() - started))

    started = time.perf_counter()
    if kept:
        props = measure_font_properties([text_items[i] for i in kept], models.get("size"))
    if clock is not None:
        clock.add("글자 크기 재기", time.perf_counter() - started)

    for reason, count in dropped.items():
        stats[reason] = stats.get(reason, 0) + count
    processed_text_elements = []
    for j, i in enumerate(kept):
        item = text_items[i]
        ocr_text = all_ocr_results[i]
        element = TextElement(
            text_box=item["box"].tolist(),
            original_text=ocr_text,
            furigana=ruby[j],
            detection_score=round(float(item["score"]), 3) if "score" in item else None,
            **props[j],
        )
        # 어떤 조각을 글로 치지 않을지는 말풍선 안팎이 정해진 뒤에 가린다 (page_structure)
        element.unsure_reading = _unsure_reading(confidence[i], split[i], item.get("score", 1.0), unsure_below)
        processed_text_elements.append({
            "element": element,
            "page_idx": item["page_idx"],
            "class_name": item["class_name"],
        })

    filtered_count = dropped["ocr_invalid"] + dropped["artwork"]
    if filtered_count > 0:
        logger.info(f"Filtered out {filtered_count} low-quality OCR text items.")

    return processed_text_elements


# 세 판독이 모두 엇갈린 조각에 쓰는 느슨한 확신 문턱은 탐지 점수가 이보다 낮을 때만 쓴다 — 탐지기가 글자라고 확신한 조각은
# 꾸며 쓴 외침·손글씨가 많아 판독이 엇갈려도 뜻은 맞게 읽힌다
_UNSURE_SPLIT_MAX_SCORE = 0.85


def _unsure_reading(confidence, split, score, below):
    """다시 읽은 판독이 미덥지 않은가 — 확신(낱자 로그 확률의 평균)이 below[0]보다 낮거나, 세 판독이 모두 엇갈리고(split)
    탐지 점수가 _UNSURE_SPLIT_MAX_SCORE보다 낮은 조각의 확신이 below[1]보다 낮다 (below = config.UNSURE_READING_LEVELS의 값).
    다시 읽지 않은 조각(confidence None)은 미덥지 않다고 보지 않는다."""
    if confidence is None:
        return False
    return confidence < below[0] or (split and score < _UNSURE_SPLIT_MAX_SCORE and confidence < below[1])


def _is_probably_artwork(crop_pil):
    """고채도 크롭 = 컬러 일러스트 오탐 판정 (만화 글자는 컬러 페이지에서도 저채도)."""
    if crop_pil is None:
        return False
    rgb = np.asarray(crop_pil.convert("RGB"))
    if rgb.size == 0:
        return False
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    return float(saturation.mean()) > 130.0


def _is_valid_text(text, box):
    """OCR 판독의 문자 구성과 글자 상자 크기가 유효한지 검사한다."""
    text = text.strip()
    if len(text) == 0:
        return False
    if re.fullmatch(r"[\d\s\.\-\+\*/=@#%&:;,!?\(\)\[\]{}<>\"\'`~^|\\/_]+", text):
        return False
    if len(text) == 1 and not _is_cjk_or_kana(text[0]):
        return False
    x1, y1, x2, y2 = box[:4]
    if abs(x2 - x1) < 10 or abs(y2 - y1) < 10:
        return False
    if not any(_is_cjk_or_kana(c) or c.isalpha() for c in text):
        return False
    return True


_LONG_MARKS = "ー〜~—―－"
_SMALL_TSU = "っッ"
_MARK_PUNCT = re.compile(r"[\s…・.。、,!?！？\-⋯‥]")


def _is_long_mark_only(text):
    """판독이 글자 없이 장음 부호뿐인가 — 문장부호를 빼고 장음 부호만 남거나, 장음 부호로 시작해 장음 부호와 작은 っ만 있는 글."""
    letters = _MARK_PUNCT.sub("", text.strip())
    if not letters:
        return False
    return all(c in _LONG_MARKS for c in letters) or (
        letters[0] in _LONG_MARKS and all(c in _LONG_MARKS + _SMALL_TSU for c in letters))


def _is_cjk_or_kana(char):
    cp = ord(char)
    return (
        (0x3040 <= cp <= 0x309F)
        or (0x30A0 <= cp <= 0x30FF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xAC00 <= cp <= 0xD7A3)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xFF00 <= cp <= 0xFFEF)
    )
