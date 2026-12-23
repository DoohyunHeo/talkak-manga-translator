"""대사집(translation_data.json) 저장·읽기.

저장하는 값은 생성자 인자인 dataclass 필드뿐이다 — PageData·TextElement의 실행 중 값(init=False로 선언한 style_inverted·
visible_size 등)은 쓰지 않고, 쪽 그림(image_rgb)과 실행마다 다시 재는 원문 글자 모양(look)·말풍선 안쪽 모양(room)은
비우거나 뺀다. SpeechBubble은 들고 있는 값을 모두 쓴다. 읽을 때는 필드 목록을 기준으로 복원하고 빠진 필드는 기본값으로 둔다.

읽을 때 겹친 글이라 목록에서 뺀 항목은 쪽이 따로 들고 있다가(PageData.set_aside) 저장할 때 제자리에 다시 쓴다 — 읽고
저장하는 것만으로 대사집의 글이 없어지지 않는다.
"""
import json
import logging
import os
from dataclasses import fields
from typing import List

import numpy as np

from src.data_models import PageData, SpeechBubble, TextElement, TranslationStatus
from src.page_structure import drop_duplicate_free_texts, partial_rereads
from src.utils import replace_file

logger = logging.getLogger(__name__)


_TEXT_FIELDS = {f.name for f in fields(TextElement) if f.init}   # 실행 중 값(init=False)은 쓰지 않는다
_PAGE_FIELDS = {f.name for f in fields(PageData) if f.init}


class _PageDataEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, PageData):
            d = {k: v for k, v in o.__dict__.items() if k in _PAGE_FIELDS}  # 식자용 임시 값은 빼고
            d.pop('image_rgb', None)
            for name, at, item in o.set_aside:  # 앞 순서부터라 넣을 때마다 뒤가 밀려 제자리가 된다
                d[name] = [*d[name][:at], item, *d[name][at:]]
            return d
        if isinstance(o, TextElement):
            # 식자 때 붙이는 임시 값(style_inverted 등)은 대사집에 쓰지 않는다. 원문 글자 모양(look — 테두리 두께 rim_px 포함)은
            # 지우기 때마다 원본·지운 그림으로 다시 재는 실행 중 값이라 비워 둔다 (쓰면 다음 실행이 낡은 값을 이어받는다)
            d = {k: v for k, v in o.__dict__.items() if k in _TEXT_FIELDS}
            d["look"] = None
            d.pop("room", None)  # 식자 때 잰 말풍선 안쪽 모양
            return d
        if isinstance(o, SpeechBubble):
            return o.__dict__
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _write_json_atomic(obj, path: str, cls=None) -> None:
    """임시 파일에 다 쓴 뒤 바꿔치기한다 — 중간에 꺼져도 기존 파일이 깨지지 않는다."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=4, cls=cls)
    replace_file(tmp_path, path)  # 웹 화면이 같은 파일을 읽는 순간과 겹쳐도 실패하지 않게


def save_page_data_json(all_page_data: List[PageData], path: str) -> None:
    """PageData 리스트를 JSON 파일로 저장합니다."""
    _write_json_atomic(all_page_data, path, cls=_PageDataEncoder)


def _printed_twice(page: PageData) -> list:
    """번역이 두 번 찍히는 글들 — 번역된 말풍선 밖 글의 일부만 다시 읽어 따로 번역된 글 (page_structure.partial_rereads).
    온 글의 번역을 사용자가 비웠으면 그 일부도 찍지 않는다. 사용자가 번역 고치기에서 손댄 글은 넣지 않는다."""
    done = TranslationStatus.TRANSLATED
    return [part for part, whole in partial_rereads([b.text_element for b in page.speech_bubbles], page.freeform_texts)
            if part.translation_status == done and not part.user_edited
            and (whole.translation_status == done or whole.user_emptied)]


def _set_repeats_aside(page: PageData) -> None:
    """겹친 글을 두 목록에서 빼 쪽의 set_aside에 대사집에서의 순서와 함께 둔다."""
    bubbles, freeform = page.speech_bubbles, page.freeform_texts
    page.freeform_texts = drop_duplicate_free_texts([b.text_element for b in bubbles], freeform)
    twice = {id(element) for element in _printed_twice(page)}
    page.speech_bubbles = [b for b in bubbles if id(b.text_element) not in twice]
    page.freeform_texts = [element for element in page.freeform_texts if id(element) not in twice]
    for name, before in (("speech_bubbles", bubbles), ("freeform_texts", freeform)):
        kept = {id(item) for item in getattr(page, name)}
        page.set_aside += [(name, at, item) for at, item in enumerate(before) if id(item) not in kept]


class InvalidPageData(ValueError):
    """저장된 대사집이 알맞은 꼴이 아니다."""


def _validate_page_records(data):
    """대사집의 꼴을 확인한다 — 어긋나면 InvalidPageData."""
    def box(value):
        return (
            isinstance(value, list) and len(value) == 4
            and all(type(coordinate) in (int, float) for coordinate in value)
        )

    statuses = {status.value for status in TranslationStatus}

    def text(value):
        if not isinstance(value, dict):
            return False
        status = value.get("translation_status", TranslationStatus.PENDING.value)
        return (
            box(value.get("text_box")) and isinstance(value.get("original_text"), str)
            and all(key in value for key in ("font_size", "font_style", "angle"))
            and (value.get("translated_text") is None or isinstance(value["translated_text"], str))
            and isinstance(status, str) and status in statuses
        )

    if not isinstance(data, list):
        raise InvalidPageData("대사집이 쪽 목록이 아닙니다.")
    for page in data:
        if not isinstance(page, dict) or not isinstance(page.get("source_page"), str):
            raise InvalidPageData("쪽 이름이 없는 쪽이 있습니다.")
        bubbles = page.get("speech_bubbles", [])
        freeforms = page.get("freeform_texts", [])
        if not isinstance(bubbles, list) or not isinstance(freeforms, list):
            raise InvalidPageData("말풍선·글 목록이 목록이 아닙니다.")
        if any(not isinstance(bubble, dict) or not box(bubble.get("bubble_box"))
               or not text(bubble.get("text_element")) for bubble in bubbles):
            raise InvalidPageData("말풍선 기록이 알맞은 꼴이 아닙니다.")
        if not all(text(item) for item in freeforms):
            raise InvalidPageData("말풍선 밖 글 기록이 알맞은 꼴이 아닙니다.")


def load_page_data_json(path: str, *, strict: bool = False) -> List[PageData]:
    """JSON 파일에서 PageData 리스트를 복원합니다. 같은 자리를 두 번 잡아 함께 저장된 말풍선 밖 글자와, 번역이 두 번
    찍히는 글(_printed_twice)은 목록에서 빼고 읽는다 (page_structure.drop_duplicate_free_texts — 대사집을 읽는 곳마다 같은
    목록을 보도록 여기서 뺀다)."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if strict:
        _validate_page_records(data)
    pages = [PageData.from_dict(d) for d in data]
    for page in pages:
        _set_repeats_aside(page)
    return pages


def _saved_line(saved, mine):
    """저장된 대사들(saved) 가운데 mine과 같은 대사 — 원문이 같은 것이 하나면 그것, 여럿이면 글자 상자까지 같은 것.
    없거나 하나로 가리지 못하면 None."""
    found = [element for element in saved if element.original_text == mine.original_text]
    if len(found) > 1:
        box = [float(v) for v in mine.text_box[:4]]
        found = [element for element in found if [float(v) for v in element.text_box[:4]] == box]
    return found[0] if len(found) == 1 else None


def save_translations(book_pages: List[PageData], elements, json_path: str,
                      fields=("translated_text", "translation_status")) -> int:
    """고친 대사의 번역과 번역할지만(fields) 대사집에 쓴다 (짧은 번역·의심 대사 확인 — 줄바꿈 다듬기는 끊어 읽기 표시만).
    메모리의 대사에는 책 단위 글씨체·크기 보정(font_relative.apply_book_styles)이 들어가 있어 통째로 저장하면 식자만 다시
    할 때 보정이 한 번 더 들어간다.

    대사집의 대사는 같은 쪽의 말풍선 대사끼리·말풍선 밖 글끼리 원문과 글자 상자로 찾는다 (_saved_line) — 대사집을 읽을 때
    겹친 말풍선 밖 글을 빼므로(load_page_data_json) 메모리의 목록과 개수·순서가 다를 수 있다. 대사집에서 찾지 못해 쓰지
    못한 대사 수를 돌려주고 경고로 남긴다."""
    wanted = {id(element) for element in elements}
    if not wanted:
        return 0
    saved = load_page_data_json(json_path)
    saved_pages = {page.source_page: page for page in saved}
    written = 0
    for page in book_pages:
        target = saved_pages.get(page.source_page)
        if target is None:
            continue
        for mine_list, saved_list in (
                ([b.text_element for b in page.speech_bubbles], [b.text_element for b in target.speech_bubbles]),
                (page.freeform_texts, target.freeform_texts)):
            for mine in mine_list:
                theirs = _saved_line(saved_list, mine) if id(mine) in wanted else None
                if theirs is None:
                    continue
                for name in fields:
                    setattr(theirs, name, getattr(mine, name))
                written += 1
    save_page_data_json(saved, json_path)
    missing = len(wanted) - written
    if missing:
        logger.warning("고친 대사 %d개를 대사집에서 찾지 못해 쓰지 못했습니다.", missing)
    return missing


def append_page_data_json(new_pages: List[PageData], path: str) -> None:
    """기존 JSON 파일에 새 PageData 항목들을 추가합니다. 파일이 없으면 새로 생성합니다."""
    existing = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            existing = json.load(f)

    _write_json_atomic(existing + json.loads(json.dumps(new_pages, cls=_PageDataEncoder)), path)
