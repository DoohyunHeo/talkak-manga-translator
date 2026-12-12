"""번역 고치기 — 쪽 하나의 대사를 그림 위 자리와 함께 내주고, 고친 번역·글자 모양을 대사집(translation_data.json)에
저장한다.

대사 번호는 쪽 안의 자리로 고정된다: 말풍선은 b<순서>, 말풍선 밖 글자는 f<순서> (대사집의 목록 순서).
- 번역을 새로 적으면 '번역됨' — 효과음처럼 건너뛴 글자도 이렇게 번역할 수 있다
- 번역을 비우면 '번역 제외' — 원문을 지우지 않고 그대로 둔다
- 글꼴(글꼴 폴더의 파일 이름)·글자 크기(px)·글씨체 칸·기울여 쓰기·회전 각도를 정하면 식자가 그대로 쓴다 — 비우면
  다시 자동(글씨체 판정·원문 크기·뾰족한 말풍선 규칙·원문 기울기). 회전은 가로로 쓰는 글에만 먹는다
저장한 뒤에는 그 쪽만 '식자만 다시'로 다시 쓴다 (web/jobs.py → pipeline.only_pages).

사람이 넣는 사전(config.DICTIONARY_PATH)도 여기서 보여 주고 고친다 — 번역 고치기에서 원문 조각을 사전에 넣을 때 이
책이 그 원문을 어떻게 옮겼는지 짐작해 보여 주고, 그 표기로 쓴 대사를 새 표기로 바꾼다(조사 받침도 맞춤).
"""
import json
import os
import threading
from typing import Dict, List, Optional, Union

from PIL import Image

from src import config, font_relative, system_fonts
from src.data_models import TranslationStatus
from src.glossary import (clean_entry, guess_rendering, load_dictionary, normalize_source, rename, save_dictionary,
                          term_appears)
from src.pass2_stage import SIZES_FILE
from src.serialization import load_page_data_json, save_page_data_json
from src.text_filters import dialogue_size, exclusion_reason

_DICTIONARY_LOCK = threading.Lock()  # 사전 파일을 읽고 고쳐 쓰는 동안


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
ANGLE_CHOICE_RANGE = (-45, 45)  # 말풍선 밖 글자 회전 각도로 정할 수 있는 범위 (°)


def _json_path(output_dir: str) -> str:
    return os.path.join(output_dir, "translation_data.json")


def version(output_dir: str) -> str:
    """대사집이 바뀌었는지 알아보는 값 (파일 수정 시각, 나노초). 화면의 숫자로는 자릿수가 모자라 글자로 주고받는다."""
    path = _json_path(output_dir)
    return str(os.stat(path).st_mtime_ns) if os.path.exists(path) else "0"


def _places(page):
    for index, bubble in enumerate(page.speech_bubbles):
        yield f"b{index}", "bubble", bubble.bubble_box, bubble.text_element
    for index, element in enumerate(page.freeform_texts):
        yield f"f{index}", "freeform", element.text_box, element


def _note(element, in_bubble: bool, reference: Optional[float] = None) -> Optional[str]:
    status = element.translation_status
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


def _drawn_sizes(output_dir: str, name: str) -> Dict[str, int]:
    """그 쪽에 지난번 식자가 실제로 그린 글자 크기 {대사 번호: px} (식자 전이면 빈 dict)."""
    try:
        with open(os.path.join(output_dir, SIZES_FILE), encoding="utf-8") as f:
            return dict(json.load(f).get(name) or {})
    except (OSError, ValueError, AttributeError):
        return {}


def page_lines(book: dict, name: str) -> Optional[dict]:
    """쪽 하나의 대사 목록 (그림 크기·자리·원문·번역·상태·글자 모양·탐지 점수). 대사집이 없으면 None.

    font = 고른 글꼴 파일 이름(빈 값 = 자동), font_auto = 자동일 때 쓰는 글꼴(글씨체 칸), size = 정한 크기(없으면
    null = 자동), size_drawn = 지난번 식자가 그린 크기(아직 안 그렸으면 null), size_source = 원문에서 잰 크기,
    style = 고른 글씨체 칸(빈 값 = 자동), style_auto = 책 단위 판정이 정한 칸, slant = 기울여 쓰기(true·false, null =
    자동), angle = 정한 회전 각도(null = 자동), angle_auto = 원문에서 잰 기울기(책 단위 판정 기록, 없으면 대사집의 값),
    score = 글자 탐지 점수(없으면 null).
    쪽에는 고를 수 있는 글씨체 칸(styles)·글꼴 파일(fonts)·크기 범위(size_range)·회전 각도 범위(angle_range)를 함께 준다.
    """
    path = _json_path(book["output_dir"])
    if not os.path.exists(path):
        return None
    page = next((p for p in load_page_data_json(path) if p.source_page == name), None)
    with Image.open(os.path.join(book["input_dir"], name)) as image:
        size = list(image.size)
    lines = []
    if page is not None:
        reference = dialogue_size(page.speech_bubbles)
        drawn = _drawn_sizes(book["output_dir"], name)
        tilts = font_relative.read_tilts(book["output_dir"])
        for key, kind, box, element in _places(page):
            translated = element.translation_status == TranslationStatus.TRANSLATED
            tilt = font_relative.tilt_of(tilts, name, element)
            lines.append({
                "id": key,
                "kind": kind,
                "box": [int(v) for v in box],
                "original": element.original_text or "",
                "translation": (element.translated_text or "") if translated else "",
                "status": element.translation_status.value,
                "note": _note(element, kind == "bubble", reference),
                "font": element.font_choice or "",
                "font_auto": os.path.basename(config.FONT_MAP.get(element.font_style, config.DEFAULT_FONT_PATH)),
                "size": element.size_choice,
                "size_drawn": drawn.get(key),
                "size_source": int(element.font_size or 0),
                "style": element.style_choice or "",
                "style_auto": element.font_style,
                "slant": element.slant_choice,
                "angle": element.angle_choice,
                "angle_auto": element.angle if tilt is None else tilt,
                "score": element.detection_score,
            })
    return {"page": name, "size": size, "version": version(book["output_dir"]),
            "has_page": page is not None, "lines": lines,
            "styles": [{"id": k, "label": v} for k, v in STYLE_LABELS.items()], "fonts": font_files(),
            "font_labels": font_labels(),
            "size_range": [config.MIN_FONT_SIZE, config.MAX_FONT_SIZE], "angle_range": list(ANGLE_CHOICE_RANGE)}


def _apply_look_edit(element, edit: dict) -> bool:
    """글꼴·글자 크기·글씨체·기울여 쓰기·회전 각도 고침을 대사에 넣고 바뀌었는지 돌려준다. 값이 올바르지 않으면
    ValueError."""
    changed = False
    if "style" in edit:
        style = str(edit["style"] or "")
        if style and style not in STYLE_LABELS:
            raise ValueError(f"고를 수 없는 글씨체입니다: {style}")
        if (style or None) != element.style_choice:
            element.style_choice = style or None
            changed = True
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


def save_page_lines(book: dict, name: str, edits: Dict[str, Union[str, dict]], expected_version: str) -> int:
    """고친 번역·글자 모양을 저장하고 바꾼 대사 수를 돌려준다. 불러온 뒤 대사집이 바뀌었으면 Conflict, 글자 모양 값이
    올바르지 않으면 ValueError.

    edits = {대사 번호: 번역 글} 또는 {대사 번호: {"translation"?: 글, "font"?: 파일 이름|빈 값, "size"?: px|null,
    "style"?: 글씨체 칸|빈 값, "slant"?: true|false|null, "angle"?: °|null}}."""
    path = _json_path(book["output_dir"])
    if not os.path.exists(path):
        raise KeyError("이 책의 번역 내용을 찾을 수 없습니다")
    if str(expected_version or "") != version(book["output_dir"]):
        raise Conflict()
    pages = load_page_data_json(path)
    page = next((p for p in pages if p.source_page == name), None)
    if page is None:
        raise KeyError("번역 내용에 없는 쪽입니다")
    elements = {key: element for key, _, _, element in _places(page)}
    changed = 0
    for key, edit in edits.items():
        element = elements.get(key)
        if element is None:
            raise KeyError(f"대사를 찾을 수 없습니다: {key}")
        if not isinstance(edit, dict):
            edit = {"translation": edit}
        touched = _apply_look_edit(element, edit)
        if "translation" in edit:
            text = str(edit["translation"] or "").strip()
            current = (element.translated_text or "").strip() \
                if element.translation_status == TranslationStatus.TRANSLATED else ""
            if text != current:
                element.translated_text = text or None
                element.translation_status = TranslationStatus.TRANSLATED if text else TranslationStatus.EXCLUDED
                touched = True
        changed += touched
    if changed:
        save_page_data_json(pages, path)
    return changed


# ── 사전 ──

def dictionary_entries() -> List[dict]:
    """사전 항목 — 원문 순."""
    return [{"source": source, "target": target}
            for source, target in sorted(load_dictionary(config.DICTIONARY_PATH).items())]


def _translated_pairs(pages):
    return [(element.original_text or "", element.translated_text or "") for page in pages
            for element in page.text_elements() if element.translation_status == TranslationStatus.TRANSLATED]


def guess_book_rendering(book: dict, source: str, target: str = "") -> dict:
    """이 책에서 source를 어떻게 옮겼는지 — {old: 짐작한 표기(모르면 빈 값), lines: source가 나오는 번역한 대사 수,
    current: 사전에 이미 있는 표기(없으면 빈 값)}. target(새 표기)이 비었으면 가나 원문의 소리로만 짐작한다."""
    current = load_dictionary(config.DICTIONARY_PATH).get(normalize_source(source), "")
    path = _json_path(book["output_dir"])
    if not os.path.exists(path):
        return {"old": "", "lines": 0, "current": current}
    pairs = _translated_pairs(load_page_data_json(path))
    target = " ".join(str(target or "").split())
    lines = sum(1 for original, _ in pairs if term_appears(original, source))
    old = guess_rendering(pairs, source, target) if lines else None
    return {"old": old or "", "lines": lines, "current": current}


def add_dictionary_entry(source: str, target: str, book: Optional[dict] = None, old: str = "",
                         expected_version: Optional[str] = None) -> dict:
    """사전에 '원문 → 표기'를 넣는다 (있으면 바꾼다). book과 old(그 책에서 쓴 표기)를 주면 그 책에서 source가 나오는
    대사의 old를 새 표기로 바꾼다. 바꾼 대사 수(lines), 대사가 바뀐 쪽 이름(pages), 저장한 원문·표기를 돌려준다.
    항목이 모양에 맞지 않으면 ValueError, 그 책 대사집이 불러온 뒤 바뀌었으면 Conflict."""
    pair = clean_entry(source, target)
    if pair is None:
        raise ValueError("원문과 표기를 확인하세요 — 표기는 30자 이내로, 일본어 글자 없이 입력하세요.")
    source, target = pair
    result = {"source": source, "target": target, "lines": 0, "pages": []}
    old = " ".join(str(old or "").split())
    if book is not None and old and old != target and os.path.exists(_json_path(book["output_dir"])):
        if expected_version is not None and str(expected_version) != version(book["output_dir"]):
            raise Conflict()
        path = _json_path(book["output_dir"])
        pages = load_page_data_json(path)
        changed = {id(element) for element in rename(pages, source, old, target)}
        if changed:
            save_page_data_json(pages, path)
        result["lines"] = len(changed)
        result["pages"] = [page.source_page for page in pages
                           if any(id(element) in changed for element in page.text_elements())]
    with _DICTIONARY_LOCK:
        terms = load_dictionary(config.DICTIONARY_PATH)
        terms[source] = target
        save_dictionary(config.DICTIONARY_PATH, terms)
    return result


def remove_dictionary_entry(source: str) -> bool:
    """사전 항목 하나를 지운다 — 이미 번역한 대사는 그대로 둔다. 없던 원문이면 False."""
    with _DICTIONARY_LOCK:
        terms = load_dictionary(config.DICTIONARY_PATH)
        if source not in terms:
            return False
        del terms[source]
        save_dictionary(config.DICTIONARY_PATH, terms)
    return True
