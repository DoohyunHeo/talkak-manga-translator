"""고친 대사가 아직 그림에 들어가지 않은 쪽 — 결과 폴더의 edited_pages.json에 {쪽 이름: 고친 때(나노초)}로 적어 둔다.

번역 고치기(web/editor.py)가 대사를 저장할 때 적고, 식자가 그 쪽을 새로 저장하면 지운다(checkpoint.mark_pass2_page_complete).
다른 책을 작업하는 중이거나 프로그램을 껐다 켜도 남으므로, 어떤 실행이든 이 쪽들은 다시 그린다.
고친 때는 고칠 때마다 달라진다 — 식자하는 사이에 한 번 더 고친 쪽은 지우지 않고 남겨 다음에 다시 그린다.
"""
import contextlib
import json
import logging
import os
import threading
import time
from typing import Dict, Iterable

from src.utils import read_json_to_rewrite, replace_file

logger = logging.getLogger(__name__)

FILENAME = "edited_pages.json"
_lock = threading.RLock()


@contextlib.contextmanager
def editing():
    """대사집을 읽어 고쳐 쓰는 동안 잡는다. 이 기록도 같은 잠금으로 읽고 써서, 기록에서 본 쪽은 고친 대사가 이미 대사집에 있다."""
    with _lock:
        yield


def _path(output_dir: str) -> str:
    return os.path.join(output_dir, FILENAME)


def _clean(record) -> Dict[str, int]:
    if not isinstance(record, dict):
        return {}
    return {name: at for name, at in record.items() if type(at) is int and at > 0}


def _write(output_dir: str, record: Dict[str, int]):
    path = _path(output_dir)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    replace_file(path + ".tmp", path)


def read(output_dir: str) -> Dict[str, int]:
    """{다시 그려야 하는 쪽 이름: 고친 때}."""
    with _lock:
        try:
            with open(_path(output_dir), encoding="utf-8") as f:
                return _clean(json.load(f))
        except (OSError, ValueError):
            return {}


def mark(output_dir: str, names: Iterable[str]):
    """이 쪽들을 다시 그려야 한다고 적는다."""
    with _lock:
        record = _clean(read_json_to_rewrite(_path(output_dir)))
        for name in names:
            record[name] = max(time.time_ns(), record.get(name, 0) + 1)
        _write(output_dir, record)


def clear(output_dir: str, name: str, edited_at: int):
    """새로 그린 쪽을 지운다 — 그사이 또 고쳤으면(고친 때가 edited_at과 다르면) 남긴다. 지우지 못하면 다음에 한 번 더 그린다."""
    with _lock:
        try:
            record = _clean(read_json_to_rewrite(_path(output_dir)))
            if record.get(name) != edited_at:
                return
            del record[name]
            _write(output_dir, record)
        except OSError:
            logger.warning("다시 그린 쪽을 기록에서 지우지 못했습니다.")
