"""글자 상자에서 원문과 글자 속성을 추출한다.

원본 조각의 본문 판독을 거른 뒤 남은 조각의 후리가나와 크기·굵기를 측정한다.
탐지·박스 병합과 페이지 구조화는 호출자가 detection·page_structure에서 직접 실행한다.
"""
import logging
import re
import unicodedata
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

from src import config
from src.text_filters import exclusion_reason, numeric_label
from src.numeric_rows import label_pieces, reversed_number
from src.apart_texts import MARKS_ONLY as _MARKS_ONLY
from src.font_analysis import measure_font_properties
from src.furigana import read_furigana
from src.data_models import TextElement, letters_of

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


def _line_item(item, batch_images_rgb):
    """크기·굵기를 잴 항목 — 한 줄에서 갈라 낸 조각(line_box)은 그 줄 전체의 그림으로, 말줄임표 줄까지 넓힌 글은 넓히기 전
    상자(measure_box)의 그림으로 잰다."""
    if "parent_crop" in item:
        return {**item, "crop": item["parent_crop"]}
    area = item["line_box"] if item.get("line_box") is not None else item.get("measure_box")
    if area is None:
        return item
    x1, y1, x2, y2 = (int(v) for v in area[:4])
    measured = {**item, "crop": Image.fromarray(batch_images_rgb[item["page_idx"]][max(0, y1):y2, max(0, x1):x2])}
    if item.get("line_box") is None:
        measured["ratio_height"] = item["crop"].height
    return measured


def _label_letters(text):
    """견줄 조각의 글자 — 숫자 사이의 장음 부호는 붙임표를 잘못 읽은 것이라 뺀다."""
    return letters_of(re.sub(r"(?<=\d)ー(?=\d)", "-", "".join(unicodedata.normalize("NFKC", text).split())))


def _read_label_pieces(kept, images, read, unsure_below):
    """조각을 다시 읽어 하나라도 검증에 실패하면 원래 상자를 쓴다. 부호는 견주지 않는다 — 그림말은 조각으로 읽으면 빠지곤 한다.
    조각을 모두 이은 글자가 원문과 같으면 이웃한 칸으로 넘어간 글자가 있어도 읽은 대로 받는다."""
    groups, pieces = {}, []
    panels = set()
    for i, (item, text, split, level) in enumerate(kept):
        parts = label_pieces(item, text)
        if (not parts and item.get("check_labels") and not split
                and not _unsure_reading(level, split, item.get("score", 1.0), unsure_below)):
            parts = reversed_number(item, text, images[item["page_idx"]])
            if parts:
                panels.add(i)
        if parts:
            groups[i] = (len(pieces), parts, item.pop("exact_label_parts", False))
            pieces.extend({**item, "box": box, "measure_box": None, "ruby": []} for _, box in parts)
    if not pieces:
        return kept

    texts, flags, levels, *_ = read(_prepare_crops(pieces, images))
    if not len(texts) == len(flags) == len(levels) == len(pieces):
        raise ValueError("번호 조각과 재판독 수가 다릅니다.")
    result = []
    for i, original in enumerate(kept):
        if i not in groups:
            result.append(original)
            continue
        start, parts, exact = groups[i]
        accepted = []
        whole = letters_of("".join(s for s, _ in parts))
        joined = letters_of("".join(text or "" for text in texts[start:start + len(parts)])) == whole
        for j, (expected, box) in enumerate(parts, start):
            actual = (texts[j] or "").strip()
            shifted = joined and letters_of(actual) != letters_of(expected)
            if i in panels and (actual != expected or flags[j] or _unsure_reading(
                    levels[j], flags[j], pieces[j].get("score", 1.0), unsure_below)):
                break
            if exact and (flags[j] or _unsure_reading(levels[j], flags[j], pieces[j].get("score", 1.0), unsure_below)
                          or _label_letters(actual) != _label_letters(expected)):
                break
            if numeric_label(expected):
                number = re.sub(r"(?<=\d)ー(?=\d)", "-", actual)
                if not shifted and (not numeric_label(number) or any(c.isalpha() for c in number)):
                    break
                continue
            if (not _is_valid_text(actual, box) or numeric_label(actual) or _is_long_mark_only(actual)
                    or _is_probably_artwork(pieces[j]["crop"])
                    or re.findall(r"\d+", actual) != re.findall(r"\d+", expected)):
                break
            score = pieces[j].get("score", 1.0)
            if (not flags[j] and not _unsure_reading(levels[j], flags[j], score, unsure_below)
                    and (shifted or len(actual) == len(expected) and len(actual) >= 3
                         and sum(a != b for a, b in zip(actual, expected)) <= 1)):
                accepted.append((pieces[j], actual, flags[j], levels[j]))
            else:
                accepted.append((pieces[j], expected, original[2], original[3]))
        else:
            # 검증에 통과한 묶음만 보존한다. 숫자 칸은 대사로 만들지 않는다.
            if accepted:
                target = accepted[0][0]
                if i in panels:
                    # 제목의 크기와 굵기는 분리 전 한 줄에서 잰다.
                    target["parent_crop"] = original[0]["crop"]
                key = "panel_boxes" if i in panels else "label_boxes"
                target[key] = [b.tolist() for s, b in parts if numeric_label(s)]
                # 모든 조각의 판독이 일치하면 마지막 본문과 앞쪽 머리말을 구분한다.
                if exact:
                    accepted[-1][0]["split_size_body"] = True
                    for child, _, _, _ in accepted[:-1]:
                        child["split_size_aux"] = True
            result.extend(accepted)
            continue
        result.append(original)
    return result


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
        all_ocr_results, split, confidence, agreed, rubies = read(crops_for_ocr, ruby=True)
    else:
        all_ocr_results = models["ocr"](crops_for_ocr)
        split, confidence = [False] * len(crops_for_ocr), [None] * len(crops_for_ocr)
        agreed = [True] * len(crops_for_ocr)
        rubies = [[] for _ in crops_for_ocr]
    unsure_below = config.UNSURE_READING_LEVELS[config.ARTWORK_FILTER]
    lone_kana = config.LONE_KANA_LEVELS[config.ARTWORK_FILTER]
    ocr_elapsed = time.perf_counter() - started
    # 뒤의 두 모델에는 남길 조각만, 본문 판독과 같은 순서로 보낸다.
    # 모델 오류 시 종전처럼 통계를 건드리지 않도록 성공한 뒤에 합친다.
    kept, doubted = [], []
    dropped = Counter()
    for i, item in enumerate(text_items):
        ocr_text = all_ocr_results[i]
        if not ocr_text:
            dropped["ocr_empty"] += 1
            continue
        if not _is_valid_text(ocr_text, item["box"]):
            if item.get("line_box") is not None:
                item["marks_only"] = bool(_MARKS_ONLY.fullmatch(ocr_text.strip())) or numeric_label(ocr_text)
            dropped["ocr_invalid"] += 1
            continue
        if item.get("class_name") == "free_text" and _is_long_mark_only(ocr_text):
            dropped["ocr_invalid"] += 1
            continue
        if _is_probably_artwork(item.get("crop")):
            # 컬러 일러스트를 텍스트로 오인하면 그림을 지우고 글자를 식자하는
            # 사고가 난다. 만화 글자는 컬러 페이지에서도 저채도이므로
            # 고채도 크롭은 그림으로 판정해 버린다.
            logger.info("채도가 높아 그림으로 판정한 글자 상자를 뺍니다")
            dropped["artwork"] += 1
            continue
        # 탐지 점수가 설정의 문턱(ARTWORK_FILTER)보다 낮고 세 판독(CPT·Supernova·VL)이 모두 엇갈린 상자는 그림
        # 선·낙서·효과음을 글자로 잡은 것으로 본다 — 번역하면 그림을 지우고 엉뚱한 글을 얹는다. 점수가 낮아도 둘 이상이
        # 같거나 닮게 읽은 상자(작은 대사·이름표·손글씨)는 둔다 (ocr_ensemble.readings_split)
        if split[i] and item.get("score", 1.0) < config.ARTWORK_FILTER_LEVELS[config.ARTWORK_FILTER]:
            logger.info(f"탐지 점수 {item['score']:.2f}에 판독이 모두 엇갈린 상자를 그림으로 보고 뺍니다")
            dropped["artwork"] += 1
            continue
        if (read is not None and item.get("score", 1.0) < lone_kana[0] and _lone_kana(ocr_text)
                and (confidence[i] is None or confidence[i] < lone_kana[1]) and not _beside_text(item, text_items)):
            logger.info(f"탐지 점수 {item['score']:.2f}에 가나 한 글자로 흐리게 읽힌 상자를 그림으로 보고 뺍니다")
            dropped["artwork"] += 1
            continue
        if not agreed[i]:
            doubted.append(len(kept))
        item["ruby"] = rubies[i]
        kept.append((item, ocr_text, split[i], confidence[i]))

    started = time.perf_counter()
    drawn = _drawn_shapes(models["ocr"], kept, doubted, batch_images_rgb)
    ocr_elapsed += time.perf_counter() - started
    if drawn:
        logger.info(f"둘레까지 보면 글자가 없다고 읽힌 상자 {len(drawn)}개를 그림으로 보고 뺍니다")
        dropped["artwork"] += len(drawn)
        kept = [entry for i, entry in enumerate(kept) if i not in drawn]

    if read is not None:
        kept = _read_label_pieces(kept, batch_images_rgb, read, unsure_below)

    started = time.perf_counter()
    if kept:
        manga_ocr = getattr(models["ocr"], "manga", models["ocr"])
        marked = {"marked": [item["ruby"] for item, _, _, _ in kept]} if read is not None else {}
        ruby = read_furigana(
            getattr(models["ocr"], "hayai", manga_ocr), manga_ocr,
            [item["crop"] for item, _, _, _ in kept], [text for _, text, _, _ in kept], **marked,
        )
    if clock is not None:
        clock.add("글자 읽기", ocr_elapsed + (time.perf_counter() - started))

    started = time.perf_counter()
    if kept:
        props = measure_font_properties([_line_item(item, batch_images_rgb) for item, _, _, _ in kept], models.get("size"))
    if clock is not None:
        clock.add("글자 크기 재기", time.perf_counter() - started)

    for reason, count in dropped.items():
        stats[reason] = stats.get(reason, 0) + count
    processed_text_elements = []
    for j, (item, ocr_text, disputed, level) in enumerate(kept):
        # 로마자만 든 조각은 소문자의 키가 낮아 작은 글씨로 재진다 — 크기 비를 쓰지 않는다
        small = (item.get("piece_scale") or 1.0) < 1.0 and not ocr_text.isascii()
        element = TextElement(
            text_box=item["box"].tolist(),
            original_text=ocr_text,
            furigana=ruby[j],
            detection_score=round(float(item["score"]), 3) if "score" in item else None,
            line_box=[float(v) for v in item["line_box"][:4]] if item.get("line_box") is not None else None,
            line_ink=item.get("line_ink"),
            line_mid=item.get("piece_mid" if small else "line_mid"),
            piece_scale=item["piece_scale"] if small else None,
            split_size_aux=item.get("split_size_aux") is True,
            split_size_body=item.get("split_size_body") is True,
            **props[j],
        )
        # 어떤 조각을 글로 치지 않을지는 말풍선 안팎이 정해진 뒤에 가린다 (page_structure)
        element.unsure_reading = _unsure_reading(level, disputed, item.get("score", 1.0), unsure_below)
        element.faint_kana = read is not None and _faint_kana(ocr_text, item.get("score", 1.0), level, lone_kana)
        processed_text_elements.append({
            "element": element,
            "page_idx": item["page_idx"],
            "class_name": item["class_name"],
            "measure_box": item.get("measure_box"),
            "panel_boxes": item.get("panel_boxes", []),
            "label_boxes": item.get("label_boxes", []),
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


# 얼굴·귀·주름·떨림 표시의 짧은 선은 좁게 자른 조각만 보면 가나로 읽히지만, 둘레까지 보여 주면 판독기가 글자가 없다고 답한다.
# 조각의 긴 변의 이 배만큼씩 사방을 넓혀 본다
_WIDER_VIEWS = (0.0, 0.25, 0.5, 1.0)


def _drawn_shapes(ocr, kept, doubted, batch_images_rgb):
    """남긴 조각 가운데 가나로만 읽혔으나 둘레까지 넓혀 보면 글자가 없는 것의 번호 모음. 세 판독이 모두 같은 조각(doubted에
    없는 것), 탐지기가 글자라고 확신한 조각, 효과음으로 읽힌 조각은 묻지 않는다."""
    sees_no_text = getattr(ocr, "sees_no_text", None)
    if sees_no_text is None or not config.ARTWORK_FILTER_LEVELS[config.ARTWORK_FILTER]:
        return set()
    asked, views = [], []
    for i in doubted:
        item, text, _, _ = kept[i]
        letters = [ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum()]
        if (item.get("score", 1.0) >= _UNSURE_SPLIT_MAX_SCORE or not letters or not all("ぁ" <= ch <= "ー" for ch in letters)
                or exclusion_reason(text, item.get("class_name") != "free_text")):
            continue
        image, (x1, y1, x2, y2) = batch_images_rgb[item["page_idx"]], (int(v) for v in item["box"][:4])
        reach = [int(share * max(x2 - x1, y2 - y1)) for share in _WIDER_VIEWS]
        asked.append(i)
        views.append([Image.fromarray(image[max(0, y1 - r):y2 + r, max(0, x1 - r):x2 + r]) for r in reach])
    return {i for i, blank in zip(asked, sees_no_text(views), strict=True) if blank} if asked else set()


def _lone_kana(text):
    """부호와 장음을 빼면 가나 한 글자만 남는 판독인가 — 눈·코·귀·얼굴의 짧은 선은 셋 모두 같은 가나로 읽히기도 해,
    판독이 엇갈리는지만으로는 가릴 수 없다."""
    letters = [ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum() and ch != "ー"]
    return len(letters) == 1 and "ぁ" <= letters[0] <= "ヺ"


def _faint_kana(text, score, confidence, below):
    """부호 없는 가나 한 글자인데 탐지 점수도 다시 읽은 확신도 낮은가 (below = config.LONE_KANA_LEVELS의 값). 작은 그림인지는
    쪽의 대사 크기를 아는 자리에서 가린다 (text_filters.faint_mark)."""
    return (score < below[0] and _lone_kana(text) and len(unicodedata.normalize("NFKC", text).strip()) == 1
            and (confidence is None or confidence < below[2]))


def _beside_text(item, items):
    """글자 하나 안쪽 거리에 다른 글자 상자가 있는가 — 한 대사에서 떨어져 잡힌 첫 글자·끝 글자는 그림이 아니다.
    같은 자리를 말풍선 안·밖 두 분류로 다 잡은 상자는 세지 않는다."""
    x1, y1, x2, y2 = (float(v) for v in item["box"])
    reach = max(x2 - x1, y2 - y1)
    for other in items:
        if other is item or other["page_idx"] != item["page_idx"]:
            continue
        left, top, right, bottom = (float(v) for v in other["box"])
        same = x1 < (left + right) / 2 < x2 and y1 < (top + bottom) / 2 < y2
        if not same and max(left - x2, x1 - right, top - y2, y1 - bottom) < reach:
            return True
    return False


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
    if _MARKS_ONLY.fullmatch(text):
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
