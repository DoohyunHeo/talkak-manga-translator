"""번역 고치기 — 쪽 하나의 대사를 그림 위 자리와 함께 내주고, 고친 번역·글자 모양을 대사집(translation_data.json)에
저장한다.

대사 번호는 쪽 안의 자리로 고정된다: 말풍선은 b<순서>, 말풍선 밖 글자는 f<순서> (대사집의 목록 순서 — 겹친 글이라
화면에 나오지 않는 글의 순서는 건너뛴다).
- 글 찾기가 놓친 글은 자리와 번역을 직접 넣는다 — 말풍선 밖 글자로 대사집의 맨 뒤에 더하고, 번역을 비우면 도로 뺀다
- 번역 없이 글자만 지울 자리로 정할 수 있다 — 찾은 글은 상태가 '번역 제외'인 채로 지우고, 직접 그린 자리는 번역 없이 넣는다
- 번역을 새로 적으면 '번역됨' — 효과음처럼 건너뛴 글자도 이렇게 번역할 수 있다
- 번역을 비우면 '번역 제외' — 원문을 지우지 않고 그대로 둔다
- 글꼴(글꼴 폴더의 파일 이름)·글자 크기(px)·글씨체 칸·기울여 쓰기·회전 각도·쓰는 방향·글 상자 폭·글자색·테두리색을 정하면
  식자가 그대로 쓴다 — 비우면 다시 자동(글씨체 판정·원문 크기·뾰족한 말풍선 규칙·원문 기울기·원문 글자 모양). 회전과 글 상자
  폭은 가로로 쓰는 글에만 먹는다
대사를 고친 쪽은 다시 그려야 하는 쪽으로 결과 폴더에 적어 두고(src/edited_pages.py), 그 쪽들만 '식자만 다시'로 다시 쓴다
(web/jobs.py → pipeline.only_pages).

사람이 넣는 사전(config.DICTIONARY_PATH)도 여기서 보여 주고 고친다 — 번역 고치기에서 원문 조각을 사전에 넣을 때 이
책이 그 원문을 어떻게 옮겼는지 짐작해 보여 주고, 그 표기로 쓴 대사를 새 표기로 바꾼다(조사 받침도 맞춤).
"""
import json
import os
import re
import threading
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src import config, edited_pages, font_relative, replaced_pages, system_fonts
from src.data_models import AUTO_WEIGHT, HORIZONTAL, NO_RIM, VERTICAL, TextElement, TranslationStatus
from src.glossary import (clean_entry, dictionary_to_edit, guess_rendering, normalize_source, read_dictionary, rename,
                          save_dictionary, term_appears)
from src.page_source import read_page
from src.pass2_stage import SIZES_FILE, STYLES_FILE
from src.serialization import load_page_data_json, save_page_data_json
from src.text_filters import dialogue_size, exclusion_reason
from src.utils import decode_image_bgr, list_page_images

_DICTIONARY_LOCK = threading.Lock()  # 사전 파일을 읽고 고쳐 쓰는 동안


def _dictionary_to_edit() -> Dict[str, str]:
    try:
        return dictionary_to_edit(config.DICTIONARY_PATH)
    except OSError:
        raise ValueError("사전 파일을 읽지 못해 바꾸지 않았습니다. 잠시 뒤에 다시 시도하세요.") from None


class DictionaryUnreadable(Exception):
    """사전 파일이 있는데 읽지 못했다 — 화면에 보일 까닭을 담는다."""


class BookUnreadable(Exception):
    """대사집이나 쪽 그림이 깨져 읽지 못했다 — 화면에 보일 까닭을 담는다."""


class Conflict(Exception):
    """불러온 뒤 대사집이 바뀌었다 — 덮어쓰지 않는다."""


_SKIP_NOTES = {
    "효과음": "효과음이라 원문을 그대로 둔 글자입니다",
    "부속물": "잡지 부속물(쪽 번호·잡지 이름 등)이라 원문을 그대로 둔 글자입니다",
    "영문": "영어·로마자로만 된 글자(로고·간판 등)라 원문을 그대로 둔 글자입니다",
}

# 대사마다 고를 수 있는 글씨체 칸(config.FONT_MAP의 키)과 화면 이름
STYLE_LABELS = {"standard": "평범한 대사", "semibold": "중간 굵기 대사", "shouting": "굵은 대사", "narration": "해설·내레이션",
                "handwriting": "손글씨", "pop": "팝 글씨", "angry": "각진 글씨", "scared": "호러 글씨",
                "round": "둥근 글씨", "brush": "붓글씨"}
ANGLE_CHOICE_RANGE = (-45, 45)  # 회전 각도로 정할 수 있는 범위 (°)
OFFSET_CHOICE_MAX = 20000       # 글을 옮길 수 있는 가장 먼 거리 (쪽 화소)
WIDTH_CHOICE_MIN = 20           # 글 상자 폭으로 정할 수 있는 가장 좁은 값 (쪽 화소)
_COLOR = re.compile(r"#[0-9a-f]{6}")
ADDED_PREFIX = "+"              # 직접 넣는 글의 번호 앞에 붙는 글자 — 저장하면 다른 글처럼 f<순서>가 된다
ADDED_MAX = 50                  # 한 번에 넣을 수 있는 글 수
ADDED_BOX_MIN = 8               # 직접 넣는 글 자리의 가장 짧은 변 (쪽 화소)
_ADDED_LINE_PITCH = 1.3         # 직접 넣은 글의 크기를 어림할 때 글자 크기에 견준 줄 간격
# 굵기 칸 — 대사는 굵기마다 글씨체 칸이 따로 있고, 손글씨·장식 글씨는 획 굵기를 키운다. 해설 글씨는 굵기를 고르지 않는다
WEIGHT_LABELS = {"standard": "보통", "semibold": "중간", "shouting": "굵게"}
FAMILY_LABELS = {"standard": "대사", **{k: v for k, v in STYLE_LABELS.items() if k not in WEIGHT_LABELS}}


def _family(style: Optional[str]) -> str:
    """글씨체 칸 → 화면의 글씨체(대사는 굵기와 상관없이 '대사' 하나)."""
    return "standard" if style in WEIGHT_LABELS else (style or "")


def _weight(element) -> str:
    """사용자가 정한 굵기 — 글씨체까지 정한 대사는 고른 글씨체 칸, 그 밖에는 굵기 칸. 안 정했으면 빈 값."""
    if element.weight_choice == AUTO_WEIGHT:
        return ""
    return element.style_choice if element.style_choice in WEIGHT_LABELS else (element.weight_choice or "")


def _store_family_weight(element, family: str, weight: str, auto: str) -> bool:
    """화면의 글씨체·굵기를 대사의 글씨체 칸·굵기 칸으로 옮겨 적고 바뀌었는지 돌려준다. auto는 자동일 때의 글씨체 칸.
    글씨체와 굵기 가운데 하나만 정하면 나머지는 자동으로 남는다 — 글씨체만 '대사'로 정하면 굵기는 원문을 따르고(AUTO_WEIGHT),
    굵기만 정하면 글씨체 칸은 비워 둔다."""
    if family == "standard":
        style, weight_choice = weight or "standard", None if weight else AUTO_WEIGHT
    else:
        style = family or None
        weight_choice = (weight or None) if (family or auto) != "narration" else None
    changed = (style, weight_choice) != (element.style_choice, element.weight_choice)
    element.style_choice, element.weight_choice = style, weight_choice
    return changed


def _json_path(output_dir: str) -> str:
    return os.path.join(output_dir, "translation_data.json")


def _load_pages(path: str):
    try:
        return load_page_data_json(path, strict=True)
    except ValueError:
        raise BookUnreadable("저장된 번역을 읽을 수 없습니다. ‘처음부터 다시 번역’을 누르면 지금 파일을 백업해 두고 "
                             "새로 시작합니다.") from None


def version(output_dir: str) -> str:
    """대사집이 바뀌었는지 알아보는 값 (파일 수정 시각, 나노초). 화면의 숫자로는 자릿수가 모자라 글자로 주고받는다."""
    path = _json_path(output_dir)
    return str(os.stat(path).st_mtime_ns) if os.path.exists(path) else "0"


def _places(page):
    for index, bubble in page.numbered("speech_bubbles"):
        yield f"b{index}", "bubble", bubble.bubble_box, bubble.text_element
    for index, element in page.numbered("freeform_texts"):
        yield f"f{index}", "freeform", element.text_box, element


def _note(element, in_bubble: bool, reference: Optional[float] = None) -> Optional[str]:
    status = element.translation_status
    if element.erase_only:
        return "번역 없이 글자만 지우는 자리입니다"
    if status == TranslationStatus.FAILED or status == TranslationStatus.PENDING:
        return "번역을 받지 못한 대사입니다. 직접 입력하거나 ‘이어서 번역’으로 다시 요청할 수 있습니다"
    if status != TranslationStatus.EXCLUDED:
        return None
    if not (element.original_text or "").strip():
        return "글자를 읽지 못해 원문을 그대로 둔 자리입니다"
    ratio = element.font_size / reference if reference and element.font_size else None
    return _SKIP_NOTES.get(exclusion_reason(element.original_text, in_bubble, ratio), "번역하지 않고 원문을 둔 자리입니다")


def font_files():
    """고를 수 있는 글꼴 파일 이름 — 글꼴 폴더의 파일, 그 뒤에 Windows에 설치된 한글 글꼴(같은 이름은 글꼴 폴더 쪽)."""
    folder = config.FONT_DIR
    own = []
    if os.path.isdir(folder):
        own = sorted(f for f in os.listdir(folder) if f.lower().endswith(system_fonts.FONT_EXTENSIONS))
    return own + [name for name in system_fonts.installed() if name not in set(own)]


def font_labels():
    """설치된 글꼴의 화면 이름 {파일 이름: 글꼴 이름} — 글꼴 폴더의 파일은 넣지 않는다 (화면이 파일 이름으로 보인다)."""
    folder = config.FONT_DIR
    return {name: info["label"] for name, info in system_fonts.installed().items()
            if not os.path.isfile(os.path.join(folder, name))}


def font_path(name: str) -> str:
    """글꼴 파일 이름 → 경로 (글꼴 폴더가 먼저, 없으면 설치된 글꼴)."""
    return system_fonts.resolve(config.FONT_DIR, name)


def _drawn(output_dir: str, record: str, name: str) -> dict:
    """그 쪽에 지난번 식자가 남긴 기록 {대사 번호: 값} (식자 전이거나 읽지 못하면 빈 dict) — record는 기록 파일 이름."""
    try:
        with open(os.path.join(output_dir, record), encoding="utf-8") as f:
            rows = json.load(f).get(name)
    except (OSError, ValueError, AttributeError):
        return {}
    return rows if isinstance(rows, dict) else {}


def _in_folder(book: dict, pages) -> list:
    """대사집의 쪽 가운데 원고에 그림이 있는 쪽 — 그림이 빠진 쪽의 번역도 대사집에는 남아 있다."""
    names = {os.path.basename(path) for path in list_page_images(book["input_dir"])}
    return [page for page in pages if page.source_page in names]


def _hex(color) -> str:
    """식자 기록의 색 [빨강, 초록, 파랑] → "#rrggbb"."""
    return "#" + "".join(f"{int(v):02x}" for v in color[:3])


def _drawn_shape(row: dict) -> dict:
    """지난번 식자가 그 대사를 그린 자리·방향·글자색·테두리색 — 기록이 없으면 모두 빈 값 (테두리가 없던 글은 NO_RIM)."""
    try:
        box = [int(v) for v in row["drawn"]]
        rim = row["rim"]
        return {"drawn_box": box, "direction_drawn": VERTICAL if row["vertical"] else HORIZONTAL,
                "color_drawn": _hex(row["color"]), "rim_drawn": _hex(rim) if rim else NO_RIM}
    except (KeyError, TypeError, ValueError):
        return {"drawn_box": None, "direction_drawn": "", "color_drawn": "", "rim_drawn": ""}


def _known_looks(book: dict, pages, page) -> Dict[str, tuple]:
    """그 쪽 대사의 {대사 번호: (자동일 때 그리는 글씨체 칸, 대사로 쓸 때의 칸(모르면 빈 값), 지난번에 그린 크기, 지난번에 돌려
    그린 각도(둘 다 모르면 None), 지난번에 그린 자리와 색(_drawn_shape))} — 지난번 식자의 기록에서, 없으면 책의 글씨체 판정
    기록에서, 그것도 없으면 대사집의 값. 식자의 기록은 원문 글 상자로 찾는다
    (대사집을 읽을 때 겹친 글이 빠지면 번호가 기록할 때와 다를 수 있다)."""
    rows = _drawn(book["output_dir"], STYLES_FILE, page.source_page)
    drawn = {(key[:1], str(row.get("box"))): row for key, row in rows.items()
             if isinstance(row, dict) and str(row.get("style")) in STYLE_LABELS}
    sizes = {} if drawn else _drawn(book["output_dir"], SIZES_FILE, page.source_page)  # 크기만 남긴 책
    looks, missing = {}, []
    for key, _, _, element in _places(page):
        row = drawn.get((key[:1], str([int(v) for v in element.text_box])))
        if row is None:
            missing.append((key, element))
            row = {"style": element.font_style, "size": sizes.get(key)}
        speech = str(row.get("speech"))
        size, angle = (value if isinstance(value, int) else None for value in (row.get("size"), row.get("angle")))
        looks[key] = (row["style"], speech if speech in WEIGHT_LABELS else "", size, angle, _drawn_shape(row))
    if any(element.translation_status == TranslationStatus.TRANSLATED for _, element in missing):
        judged = font_relative.recorded_styles(_in_folder(book, pages), page, book["output_dir"], book["input_dir"])
        for key, element in missing:
            if id(element) in judged:
                style, speech = judged[id(element)]
                looks[key] = (style, speech or "", *looks[key][2:])
    return looks


def _page_size(book: dict, name: str) -> List[int]:
    """쪽 원본 그림의 [폭, 높이] (화소) — 눕혀 찍은 그림도 대사의 자리와 맞게 번역할 때와 같은 방법으로 읽는다. 깨진 그림이면
    BookUnreadable."""
    image = decode_image_bgr(np.frombuffer(read_page(os.path.join(book["input_dir"], name)), np.uint8))
    if image is None:
        raise BookUnreadable("원본 그림 파일이 깨져 이 쪽을 열 수 없습니다.")
    return [image.shape[1], image.shape[0]]


def page_lines(book: dict, name: str) -> dict:
    """쪽 하나의 대사 목록 (그림 크기·자리·원문·번역·상태·글자 모양·탐지 점수). 대사집이 없으면 대사 없이 그림 크기만.

    font = 고른 글꼴 파일 이름(빈 값 = 자동 — 글씨체 칸의 글꼴, 쪽의 style_fonts), size = 정한 크기(없으면
    null = 자동), size_drawn = 지난번 식자가 그린 크기(아직 안 그렸으면 null), size_source = 원문에서 잰 크기,
    style = 고른 글씨체(빈 값 = 자동), style_auto = 자동일 때 그리는 글씨체, weight = 고른 굵기(빈 값 = 자동), weight_auto =
    대사로 쓸 때의 자동 굵기(모르면 빈 값), slant = 기울여 쓰기(true·false, null = 자동), angle = 정한 회전 각도(null = 자동),
    angle_auto = 지난번 식자가 돌려 그린 각도(아직 안 그렸으면 원문에서 잰 기울기 — 책 단위 판정 기록, 없으면 대사집의 값),
    direction = 정한 쓰는 방향(horizontal·vertical, 빈 값 = 자동), width = 정한 글 상자 폭(null = 자동), color·rim = 정한
    글자색과 테두리색("#rrggbb", 빈 값 = 자동, rim의 none = 테두리 없음), drawn_box·direction_drawn·color_drawn·rim_drawn = 지난번
    식자가 그린 자리·방향·색(모르면 null이나 빈 값), score = 글자 탐지 점수(없으면 null), added = 사용자가 직접 넣은 글인가,
    erase = 번역 없이 글자만 지우는 자리인가, erased = 그렇게 하기 전의 번역.
    쪽에는 고를 수 있는 글씨체 칸(styles)·칸마다 쓰는 글꼴 파일(style_fonts)·고를 수 있는 글꼴 파일(fonts)·크기 범위(size_range)·
    회전 각도 범위(angle_range)·글 상자 폭 범위(width_range)를 함께 준다.
    """
    path = _json_path(book["output_dir"])
    read_at = version(book["output_dir"])  # 대사집보다 먼저 — 읽는 사이에 바뀌었으면 저장할 때 다시 불러오게 한다
    pages = _load_pages(path) if os.path.exists(path) else []
    page = next((p for p in pages if p.source_page == name), None)
    size = _page_size(book, name)
    lines = []
    if page is not None:
        reference = dialogue_size(page.speech_bubbles)
        looks = _known_looks(book, pages, page)
        tilts = font_relative.read_tilts(book["output_dir"])
        for key, kind, box, element in _places(page):
            translated = element.translation_status == TranslationStatus.TRANSLATED
            tilt = font_relative.tilt_of(tilts, name, element)
            auto, speech, size_drawn, angle_drawn, shape = looks[key]
            lines.append({
                "id": key,
                "kind": kind,
                "box": [int(v) for v in box],
                "original": element.original_text or "",
                "translation": (element.translated_text or "") if translated else "",
                "status": element.translation_status.value,
                "note": _note(element, kind == "bubble", reference),
                "font": element.font_choice or "",
                "size": element.size_choice,
                "size_drawn": size_drawn,
                "size_source": int(element.font_size or 0),
                "style": _family(element.style_choice),
                "style_auto": _family(auto),
                "weight": _weight(element),
                "weight_auto": auto if auto in WEIGHT_LABELS else speech,
                "translation_auto": element.auto_text,
                "slant": element.slant_choice,
                "angle": element.angle_choice,
                "offset": element.offset_choice,
                "angle_auto": next((v for v in (angle_drawn, tilt) if v is not None), element.angle),
                "direction": element.direction_choice or "",
                "width": element.width_choice,
                "color": element.color_choice or "",
                "rim": element.rim_choice or "",
                **shape,
                "score": element.detection_score,
                "added": element.user_added,
                "erase": element.erase_only,
                "erased": element.erased_text or "",
            })
    return {"page": name, "size": size, "version": read_at,
            "has_page": page is not None, "lines": lines,
            "styles": [{"id": k, "label": v} for k, v in FAMILY_LABELS.items()],
            "weights": [{"id": k, "label": v} for k, v in WEIGHT_LABELS.items()], "fonts": font_files(),
            "style_fonts": {k: os.path.basename(config.FONT_MAP.get(k, config.DEFAULT_FONT_PATH)) for k in STYLE_LABELS},
            "font_labels": font_labels(),
            "size_range": [config.MIN_FONT_SIZE, config.MAX_FONT_SIZE], "angle_range": list(ANGLE_CHOICE_RANGE),
            "width_range": [WIDTH_CHOICE_MIN, max(WIDTH_CHOICE_MIN, size[0])]}


def _added_size(box, text: str, page) -> int:
    """직접 넣은 글의 원문 크기 — 원문에서 잰 크기가 없으므로 번역이 그 자리(box)를 채우는 크기로 삼는다. 번역이 없으면(지우기만
    하는 자리) 그 쪽 글들의 크기로 어림한다."""
    width, height = box[2] - box[0], box[3] - box[1]
    letters = sum(not ch.isspace() for ch in text)
    if letters:
        size = (width * height / (letters * _ADDED_LINE_PITCH)) ** .5
    else:
        sizes = sorted(element.font_size for element in page.text_elements() if element.font_size and not element.user_added)
        size = sizes[len(sizes) // 2] if sizes else config.MIN_FONT_SIZE
    return int(round(min(max(min(size, width, height), config.MIN_FONT_SIZE), config.MAX_FONT_SIZE)))


def _added_line(box, text: str, size, page) -> TextElement:
    """사용자가 자리(box)를 직접 넣은 글 — 자리가 올바르지 않으면 ValueError. size는 쪽 그림의 크기."""
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        raise ValueError("대사를 넣을 자리가 올바르지 않습니다.")
    left, top, right, bottom = (int(round(min(max(v, 0), edge))) for v, edge in zip(box, (*size, *size)))
    width, height = right - left, bottom - top
    if min(width, height) < ADDED_BOX_MIN:
        raise ValueError("대사를 넣을 자리가 너무 작습니다. 원문을 모두 감싸게 다시 그려 주세요.")
    placed = [left, top, right, bottom]
    return TextElement(text_box=placed, original_text="", font_size=_added_size(placed, text, page),
                       font_style="standard", angle=0, user_added=True)


def _drop_added(page, element):
    """직접 넣은 글을 대사집에서 뺀다 — 겹친 글이라 따로 둔 항목(set_aside)의 순서도 함께 당긴다."""
    at = next(index for index, item in page.numbered("freeform_texts") if item is element)
    page.freeform_texts = [item for item in page.freeform_texts if item is not element]
    page.set_aside = [(name, index - (name == "freeform_texts" and index > at), item) for name, index, item in page.set_aside]


def _picked_color(value, message: str, words=()) -> Optional[str]:
    """고른 색 값("#rrggbb"나 words 가운데 하나) — 빈 값이면 None, 올바르지 않으면 ValueError."""
    if value is None or value == "":
        return None
    color = value.lower() if isinstance(value, str) else ""
    if color not in words and not _COLOR.fullmatch(color):
        raise ValueError(message)
    return color


def _apply_shape_edit(element, edit: dict) -> bool:
    """쓰는 방향·글 상자 폭·글자색·테두리색 고침을 대사에 넣고 바뀌었는지 돌려준다. 값이 올바르지 않으면 ValueError."""
    picked = {}
    if "direction" in edit:
        if edit["direction"] not in (None, "", HORIZONTAL, VERTICAL):
            raise ValueError("고를 수 없는 쓰는 방향입니다.")
        picked["direction_choice"] = edit["direction"] or None
    if "width" in edit:
        width = edit["width"]
        if width is not None:
            if isinstance(width, bool) or not isinstance(width, (int, float)) \
                    or not WIDTH_CHOICE_MIN <= width <= OFFSET_CHOICE_MAX:
                raise ValueError(f"글 상자 폭은 {WIDTH_CHOICE_MIN} 이상으로 입력하세요.")
            width = int(round(width))
        picked["width_choice"] = width
    if "color" in edit:
        picked["color_choice"] = _picked_color(edit["color"], "글자색 값이 올바르지 않습니다.")
    if "rim" in edit:
        picked["rim_choice"] = _picked_color(edit["rim"], "테두리색 값이 올바르지 않습니다.", (NO_RIM,))
    changed = any(getattr(element, name) != value for name, value in picked.items())
    for name, value in picked.items():
        setattr(element, name, value)
    return changed


def _apply_look_edit(element, edit: dict, auto: str) -> bool:
    """글꼴·글자 크기·글씨체·기울여 쓰기·회전 각도·쓰는 방향·글 상자 폭·색 고침을 대사에 넣고 바뀌었는지 돌려준다. auto는 그
    대사의 자동 글씨체 칸(_known_looks). 값이 올바르지 않으면 ValueError."""
    changed = _apply_shape_edit(element, edit)
    if "style" in edit or "weight" in edit:
        family = str(edit["style"] or "") if "style" in edit else _family(element.style_choice)
        if family and family not in FAMILY_LABELS:
            raise ValueError(f"고를 수 없는 글씨체입니다: {family}")
        weight = str(edit["weight"] or "") if "weight" in edit else _weight(element)
        if weight and weight not in WEIGHT_LABELS:
            raise ValueError(f"고를 수 없는 굵기입니다: {weight}")
        changed |= _store_family_weight(element, family, weight, auto)
    if "slant" in edit:
        slant = edit["slant"]
        if slant is not None and not isinstance(slant, bool):
            raise ValueError("기울여 쓰기 값이 올바르지 않습니다.")
        if slant != element.slant_choice:
            element.slant_choice = slant
            changed = True
    if "angle" in edit:
        angle = edit["angle"]
        if angle is not None:
            low, high = ANGLE_CHOICE_RANGE
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not low <= angle <= high:
                raise ValueError(f"회전 각도는 {low}~{high}° 사이로 입력하세요.")
            angle = round(float(angle), 1)
        if angle != element.angle_choice:
            element.angle_choice = angle
            changed = True
    if "offset" in edit:
        offset = edit["offset"]
        if offset is not None:
            if not isinstance(offset, (list, tuple)) or len(offset) != 2 or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v) > OFFSET_CHOICE_MAX for v in offset):
                raise ValueError("글 자리 값이 올바르지 않습니다.")
            offset = [int(round(v)) for v in offset]
            offset = offset if any(offset) else None
        if offset != element.offset_choice:
            element.offset_choice = offset
            changed = True
    if "font" in edit:
        font = str(edit["font"] or "").strip()
        if font and font not in font_files():
            raise ValueError(f"글꼴 파일을 찾지 못했습니다: {font}")
        if (font or None) != element.font_choice:
            element.font_choice = font or None
            changed = True
    if "size" in edit:
        size = edit["size"]
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, (int, float)) \
                    or not config.MIN_FONT_SIZE <= size <= config.MAX_FONT_SIZE:
                raise ValueError(f"글자 크기는 {config.MIN_FONT_SIZE}~{config.MAX_FONT_SIZE} 사이로 입력하세요.")
            size = int(round(size))
        if size != element.size_choice:
            element.size_choice = size
            changed = True
    return changed


def _save_edited(book: dict, pages, touched):
    """고친 대사집을 저장한다 — touched는 대사가 바뀐 쪽. 다시 그려야 한다는 기록을 먼저 남겨, 도중에 꺼져도 고친 대사가 그림에
    들어가지 않은 채 잊히지 않게 한다. 번역하지 못한 대사가 남은 쪽은 아직 그리지 않으므로 적지 않는다."""
    edited_pages.mark(book["output_dir"], [page.source_page for page in touched if page.is_translated])
    save_page_data_json(pages, _json_path(book["output_dir"]))


@edited_pages.editing()
def request_redraw(book: dict, name: str):
    """저장된 대사 그대로 이 쪽을 다시 그려야 한다고 적는다 (이미 적혀 있으면 그대로). 대사집에 없는 쪽이면 KeyError,
    번역하지 못한 대사가 남은 쪽이면 ValueError."""
    if name in edited_pages.read(book["output_dir"]):
        return
    path = _json_path(book["output_dir"])
    page = next((p for p in _load_pages(path) if p.source_page == name), None) if os.path.exists(path) else None
    if page is None:
        raise KeyError("이 쪽은 아직 번역하지 않았습니다.")
    if not page.is_translated:
        raise ValueError("번역하지 못한 대사가 남아 있어 이 쪽을 아직 쓸 수 없습니다. 남은 대사의 번역을 입력하거나 원문으로 두세요.")
    edited_pages.mark(book["output_dir"], [name])


@edited_pages.editing()
def restore_replaced(book: dict, name: str) -> int:
    """이 쪽을 다시 번역하기 전의 대사로 되돌리고 이 쪽에 남은 번역하지 못한 대사 수를 돌려준다 — 지금 대사가 그 자리에 남아, 한 번
    더 부르면 다시 돌아온다. 남아 있는 대사가 없으면 KeyError."""
    output_dir = book["output_dir"]
    pages = _load_pages(_json_path(output_dir))
    before = replaced_pages.previous(output_dir, name, next((page for page in pages if page.source_page == name), None))
    if before is None:
        raise KeyError("다시 번역하기 전의 번역이 남아 있지 않습니다.")
    replaced_pages.put(output_dir, _json_path(output_dir), pages, [before])
    return sum(element.needs_translation for element in before.text_elements())


@edited_pages.editing()
def save_page_lines(book: dict, name: str, edits: Dict[str, Union[str, dict]], expected_version: str) -> Tuple[int, int]:
    """고친 번역·글자 모양을 저장하고 (바꾼 대사 수, 이 쪽에 남은 번역하지 못한 대사 수)를 돌려준다. 불러온 뒤 대사집이
    바뀌었으면 Conflict, 글자 모양 값이 올바르지 않으면 ValueError. 바꾼 대사가 있으면 그 쪽은 다시 그려야 하는 쪽이 된다 —
    번역하지 못한 대사가 남은 쪽은 다 채운 뒤에.

    edits = {대사 번호: 번역 글} 또는 {대사 번호: {"translation"?: 글, "erase"?: true|false, "font"?: 파일 이름|빈 값, "size"?: px|null,
    "style"?: 글씨체|빈 값, "weight"?: 굵기|빈 값, "offset"?: [가로, 세로]|null, "slant"?: true|false|null, "angle"?: °|null,
    "direction"?: 쓰는 방향|빈 값, "width"?: 글 상자 폭 px|null, "color"?: "#rrggbb"|빈 값, "rim"?: "#rrggbb"|none|빈 값}}.
    번호가 ADDED_PREFIX로 시작하면 글 찾기가 놓친 글을 새로 넣는다 — "box"(쪽 화소의 [왼쪽, 위, 오른쪽, 아래])와 "translation"이나
    "erase"가 있어야 한다. "erase"가 참이면 번역 없이 글자만 지우는 자리가 되고, 번역을 적거나 거짓으로 보내면 풀린다. 직접 넣은
    글은 번역을 비우고 지우는 자리도 아니게 되면 뺀다."""
    path = _json_path(book["output_dir"])
    if not os.path.exists(path):
        raise KeyError("이 책의 번역 내용을 찾을 수 없습니다")
    if str(expected_version or "") != version(book["output_dir"]):
        raise Conflict()
    pages = _load_pages(path)
    page = next((p for p in pages if p.source_page == name), None)
    if page is None:
        raise KeyError("번역 내용에 없는 쪽입니다")
    elements = {key: element for key, _, _, element in _places(page)}
    looks = _known_looks(book, pages, page)
    added = {key: edit for key, edit in edits.items() if key.startswith(ADDED_PREFIX)}
    if added:
        if len(added) > ADDED_MAX:
            raise ValueError(f"대사는 한 번에 {ADDED_MAX}개까지 넣을 수 있습니다.")
        size = _page_size(book, name)
        for key, edit in added.items():
            text = str(edit.get("translation") or "").strip() if isinstance(edit, dict) else ""
            erase = isinstance(edit, dict) and edit.get("erase") is True
            if not text and not erase:
                raise ValueError("넣을 대사의 번역을 입력하세요. 글자만 지우려면 ‘번역 없이 글자만 지우기’를 켜세요.")
            elements[key] = _added_line(edit.get("box"), "" if erase else text, size, page)
            looks[key] = ("standard", "", None, None, _drawn_shape({}))
            page.freeform_texts.append(elements[key])
    changed = 0
    for key, edit in edits.items():
        element = elements.get(key)
        if element is None:
            raise KeyError(f"대사를 찾을 수 없습니다: {key}")
        if not isinstance(edit, dict):
            edit = {"translation": edit}
        touched = _apply_look_edit(element, edit, looks[key][0])
        if "translation" in edit or "erase" in edit:
            text = "\n".join(line.strip() for line in str(edit.get("translation") or "").splitlines()).strip()
            erase = edit["erase"] if "erase" in edit else element.erase_only and not text
            if not isinstance(erase, bool):
                raise ValueError("지우기 값이 올바르지 않습니다.")
            if erase:
                text = ""
            current = (element.translated_text or "").strip() \
                if element.translation_status == TranslationStatus.TRANSLATED else ""
            # 번역을 받지 못한 글은 빈 번역으로 저장하면 원문으로 두기로 정한 것이다
            if text != current or erase != element.erase_only or (element.needs_translation and not text):
                if element.user_added:  # 직접 넣은 글에는 되돌릴 자동 번역문이 없다
                    if text:
                        element.font_size = _added_size(element.text_box, text, page)
                elif element.auto_text is not None and text == element.auto_text.strip() and not erase:
                    element.auto_text = None  # 자동 번역문으로 되돌렸다
                elif element.auto_text is None:
                    element.auto_text = current  # 번역이 없던 글은 빈 글 — 비우면 처음으로 돌아간다
                element.translated_text = text or None
                element.breaks_choice = True if "\n" in text else None  # 줄을 나눠 적었으면 그 줄 그대로 식자한다
                element.translation_status = TranslationStatus.TRANSLATED if text else TranslationStatus.EXCLUDED
                element.erased_text = (element.erased_text or current) if erase else None
                touched = True
                if element.user_added and not text and not erase:
                    _drop_added(page, element)
        changed += touched
    if changed:
        _save_edited(book, pages, [page])
    return changed, sum(element.needs_translation for element in page.text_elements())


# ── 사전 ──

def dictionary_entries() -> List[dict]:
    """사전 항목 — 원문 순. 사전 파일을 읽지 못하면 까닭을 담은 DictionaryUnreadable."""
    try:
        terms = read_dictionary(config.DICTIONARY_PATH)
    except OSError:
        raise DictionaryUnreadable("사전 파일을 읽지 못했습니다. 다른 프로그램에서 열어 두었다면 닫고 다시 시도하세요.") from None
    except ValueError:
        raise DictionaryUnreadable(
            f"사전 파일({os.path.basename(config.DICTIONARY_PATH)})의 내용이 깨져 읽지 못했습니다. "
            "항목을 새로 추가하면 깨진 파일은 따로 남겨 두고 사전을 새로 만듭니다.") from None
    return [{"source": source, "target": target} for source, target in sorted(terms.items())]


def _translated_pairs(pages):
    return [(element.original_text or "", element.translated_text or "") for page in pages
            for element in page.text_elements() if element.translation_status == TranslationStatus.TRANSLATED]


def guess_book_rendering(book: dict, source: str, target: str = "") -> dict:
    """이 책에서 source를 어떻게 옮겼는지 — {old: 짐작한 표기(모르면 빈 값), lines: source가 나오는 번역한 대사 수,
    current: 사전에 이미 있는 표기(없으면 빈 값)}. target(새 표기)이 비었으면 가나 원문의 소리로만 짐작한다."""
    try:
        current = read_dictionary(config.DICTIONARY_PATH).get(normalize_source(source), "")
    except (OSError, ValueError):
        current = ""  # 이미 있는 표기를 모를 뿐 짐작은 할 수 있다 — 사전을 읽지 못한 까닭은 설정의 사전이 알린다
    path = _json_path(book["output_dir"])
    if not os.path.exists(path):
        return {"old": "", "lines": 0, "current": current}
    pairs = _translated_pairs(_load_pages(path))
    target = " ".join(str(target or "").split())
    lines = sum(1 for original, _ in pairs if term_appears(original, source))
    old = guess_rendering(pairs, source, target) if lines else None
    return {"old": old or "", "lines": lines, "current": current}


def add_dictionary_entry(source: str, target: str, book: Optional[dict] = None, old: str = "",
                         expected_version: Optional[str] = None) -> dict:
    """사전에 '원문 → 표기'를 넣는다 (있으면 바꾼다). book과 old(그 책에서 쓴 표기)를 주면 그 책에서 source가 나오는
    대사의 old를 새 표기로 바꾼다. 바꾼 대사 수(lines), 대사가 바뀌어 다시 쓸 쪽 이름(pages), 저장한 원문·표기를 돌려준다.
    항목이 모양에 맞지 않으면 ValueError, 그 책 대사집이 불러온 뒤 바뀌었으면 Conflict."""
    pair = clean_entry(source, target)
    if pair is None:
        raise ValueError("원문과 표기를 확인하세요 — 표기는 30자 이내로, 일본어 글자 없이 입력하세요.")
    source, target = pair
    result = {"source": source, "target": target, "lines": 0, "pages": []}
    old = " ".join(str(old or "").split())
    if book is not None and old and old != target and os.path.exists(_json_path(book["output_dir"])):
        with edited_pages.editing():
            if expected_version is not None and str(expected_version) != version(book["output_dir"]):
                raise Conflict()
            pages = _load_pages(_json_path(book["output_dir"]))
            shown, changed = rename(pages, source, old, target)
            redraw = {id(element) for element in shown}  # 되돌릴 자동 번역문만 바뀐 쪽은 그림이 그대로라 다시 쓰지 않는다
            touched = [page for page in pages if any(id(element) in redraw for element in page.text_elements())]
            _save_entry(source, target)  # 책보다 먼저 — 사전을 저장하지 못하면 대사도 그대로 두고, 책만 못 쓴 것은 다시 누르면 이어진다
            if changed:
                _save_edited(book, pages, touched)
        result["lines"] = len(shown)
        result["pages"] = [page.source_page for page in _in_folder(book, touched) if page.is_translated]
    else:
        _save_entry(source, target)
    return result


def _save_entry(source: str, target: str):
    with _DICTIONARY_LOCK:
        terms = _dictionary_to_edit()
        terms[source] = target
        save_dictionary(config.DICTIONARY_PATH, terms)


def add_missing_entries(path: str):
    """다른 사전 파일(path)의 항목 가운데 이 사전에 없는 것을 넣는다. 그 파일을 읽지 못하면 아무것도 하지 않는다."""
    try:
        others = read_dictionary(path)
    except (OSError, ValueError):
        return
    with _DICTIONARY_LOCK:
        save_dictionary(config.DICTIONARY_PATH, {**others, **_dictionary_to_edit()})


def remove_dictionary_entry(source: str) -> bool:
    """사전 항목 하나를 지운다 — 이미 번역한 대사는 그대로 둔다. 없던 원문이면 False."""
    with _DICTIONARY_LOCK:
        terms = _dictionary_to_edit()
        if source not in terms:
            return False
        del terms[source]
        save_dictionary(config.DICTIONARY_PATH, terms)
    return True
