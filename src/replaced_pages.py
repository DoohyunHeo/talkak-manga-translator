"""다시 번역해 바꾼 쪽의 전 대사 — 결과 폴더의 replaced_pages.json에 대사집과 같은 꼴로 쪽마다 하나씩 남긴다.

쪽을 바꿀 때 바꾸기 전의 쪽을 여기에 두므로, 이 쪽을 다시 넣으면(put) 다시 번역하기 전으로 돌아가고 한 번 더 넣으면 새 번역으로
돌아온다. 책을 처음부터 다시 읽은 쪽은 지운다(forget).
"""
import contextlib
import logging
import os
from typing import Dict, Iterable, List, Optional

from src import edited_pages
from src.data_models import PageData
from src.serialization import load_page_data_json, save_page_data_json
from src.utils import read_json_to_rewrite, set_aside_broken

logger = logging.getLogger(__name__)

FILENAME = "replaced_pages.json"


def _path(output_dir: str) -> str:
    return os.path.join(output_dir, FILENAME)


def _kept(output_dir: str) -> List[PageData]:
    """남겨 둔 쪽들 — 바꾸다가 꺼졌으면 한 쪽이 둘 있기도 하다. 깨진 파일은 옆에 옮겨 두고 빈 목록, 끝내 못 읽으면 OSError."""
    path = _path(output_dir)
    try:
        return load_page_data_json(path, strict=True) if read_json_to_rewrite(path) is not None else []
    except ValueError:
        set_aside_broken(path)
        return []


def read(output_dir: str) -> Dict[str, PageData]:
    """{쪽 이름: 바꾸기 전의 쪽} — 읽지 못하면 빈 사전."""
    try:
        return {page.source_page: page for page in load_page_data_json(_path(output_dir), strict=True)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def previous(output_dir: str, name: str, current: Optional[PageData]) -> Optional[PageData]:
    """이 쪽을 바꾸기 전의 쪽 — 지금 대사집에 있는 쪽(current)과 같은 것은 건너뛴다. 없으면 None."""
    return next((page for page in _kept(output_dir) if page.source_page == name and page != current), None)


def put(output_dir: str, json_path: str, saved: List[PageData], pages: List[PageData]) -> Dict[str, bool]:
    """대사집(saved)의 쪽들을 pages로 바꿔 쓰고 {바꾼 쪽 이름: 바꾸기 전의 쪽이 남아 있는지}를 돌려준다. 다른 쪽은 그대로다.

    도중에 실패하거나 꺼져도 전의 번역을 잃지 않게, 바꾸기 전의 쪽을 먼저 더하고 대사집을 쓴 뒤에 그 쪽의 더 오래된 것을 뺀다 —
    되돌릴 때는 되돌려 넣는 쪽이 대사집에 들어갈 때까지 여기에도 남는다. 새 번역이 전과 똑같으면 그보다 오래된 것을 남긴다.
    다시 그려야 한다는 기록도 대사집보다 먼저 남긴다.
    edited_pages.editing()을 잡고 부른다."""
    fresh = {page.source_page: page for page in pages}
    kept = _kept(output_dir)
    before = [page for page in saved if page.source_page in fresh
              and (page.is_translated or any(e.translated_text for e in page.text_elements()))]
    save_page_data_json(before + kept, _path(output_dir))
    edited_pages.mark(output_dir, fresh)
    save_page_data_json([fresh.get(page.source_page, page) for page in saved]
                        + [page for name, page in fresh.items() if name not in {p.source_page for p in saved}], json_path)
    last = {page.source_page: page for page in reversed(before + kept) if page.source_page in fresh}
    with contextlib.suppress(OSError):  # 못 빼도 previous가 지금 쪽과 같은 것을 건너뛴다
        now = {page.source_page: page for page in load_page_data_json(json_path)}  # 저장한 꼴끼리 견준다
        last = {page.source_page: page for page in reversed(before + kept)
                if page.source_page in fresh and page != now.get(page.source_page)}
        save_page_data_json([*last.values(), *(page for page in kept if page.source_page not in fresh)], _path(output_dir))
    return {name: name in last for name in fresh}


def forget(output_dir: str, names: Iterable[str]):
    """이 쪽들의 전 대사를 지운다 — 지우지 못해도 번역은 이어 간다."""
    try:
        before = _kept(output_dir)
        kept = [page for page in before if page.source_page not in set(names)]
        if len(kept) < len(before):
            save_page_data_json(kept, _path(output_dir))
    except OSError:
        logger.warning("다시 번역하기 전의 대사를 지우지 못했습니다.")
