"""예전 방식의 책을 책장으로 옮기기, 이전 딸깍 폴더에서 책과 설정 가져오기.

예전 방식의 책은 번역본이 원고 폴더 옆의 '<이름>_번역'에 있고 library.json에 적혀 있다. 한 권을 다 옮길 때마다 그 책을
library.json에서 빼므로 도중에 꺼져도 남은 책부터 이어 간다. 원고는 옮기지 않는다. 옛 목록은 .bak으로 남긴다.
"""
import contextlib
import json
import logging
import os
import shutil
import threading
from typing import Callable, List, Optional

from src import config
from web import editor, library, sources
from web.library import LibraryError
from web.state import app_state

logger = logging.getLogger(__name__)

_FOLDERS_FILENAME = "library_folders.json"  # 예전 방식의 책장에서 만든 폴더 목록
_FAILED_LIMIT = 50
_lock = threading.Lock()
_progress: Optional[dict] = None  # 옮기는 중이면 {"done", "total", "title"}
_failed: List[dict] = []  # 마지막으로 옮길 때 옮기지 못한 책 {"title", "message"}


def _backup(path: str) -> str:
    return path + ".bak"


def _folders_path() -> str:
    return os.path.join(library.ROOT, _FOLDERS_FILENAME)


def status() -> dict:
    """옮기지 않은 예전 방식의 책 수(books)와 번역본의 크기(bytes), 옮기다 멈춘 적이 있는지(resumed), 지금 옮기는 중이면
    어디까지 했는지(moving), 옮기지 못한 책(failed)."""
    with _lock:
        progress, failed = dict(_progress) if _progress else None, list(_failed)
    books = library.old_books()
    return {"books": len(books), "bytes": 0 if progress else sum(_size(book["output_dir"]) for book in books),
            "resumed": os.path.exists(_backup(library.LIBRARY_PATH)), "moving": progress, "failed": failed}


def _size(folder: str) -> int:
    total = 0
    for base, _dirs, names in os.walk(folder):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(base, name))
    return total


def tidy():
    """프로그램을 켤 때 — 지난번에 다 옮기고 목록에서 빼지 못한 책을 마저 정리하고, 옮길 책이 없으면 옛 목록을 치운다."""
    try:
        entries = library.read_old_list(to_edit=True)
        on_shelf = {book["id"]: book for book in library.list_books() if not book["old"]}
        moved = [entry for entry in entries if entry["id"] in on_shelf]
        for entry in moved:
            _erase_leftover(entry["output_dir"], on_shelf[entry["id"]]["output_dir"])
        if moved:
            library.forget_old({entry["id"] for entry in moved})
        _finish()
    except (OSError, LibraryError):  # 다음에 켤 때 다시 한다
        logger.warning("예전 책 목록을 정리하지 못했습니다.")


def _erase_leftover(copied_from: str, copied_to: str):
    """다른 드라이브에서 다 복사한 뒤 원래 폴더를 지우기 전에 꺼졌으면 마저 지운다 — 복사한 것과 하나라도 다르면 그대로 둔다."""
    if not os.path.isdir(copied_from) or os.path.normcase(copied_from) == os.path.normcase(copied_to):
        return
    left, there = library.files_in(copied_from), library.files_in(copied_to)
    if left and all(there.get(name) == size for name, size in left.items() if name != library.READING_FILENAME):
        shutil.rmtree(copied_from, ignore_errors=True)


def _finish():
    """책장에서 만들어 두었던 빈 폴더를 새 책장에도 만들고, 옮길 책이 남지 않았으면 옛 목록을 .bak으로 치운다."""
    if os.path.exists(_folders_path()):
        for item in _read_json(_folders_path(), list):
            name = os.path.basename(str(item.get("dir") or "")) if isinstance(item, dict) else ""
            if name and not os.path.exists(os.path.join(library.SHELF_DIR, name)):
                library.create_folder(name[:library.NAME_MAX])
        os.replace(_folders_path(), _backup(_folders_path()))
    if os.path.exists(library.LIBRARY_PATH) and not library.read_old_list(to_edit=True):
        if os.path.exists(_backup(library.LIBRARY_PATH)):
            os.remove(library.LIBRARY_PATH)
        else:
            os.replace(library.LIBRARY_PATH, _backup(library.LIBRARY_PATH))


def _read_json(path: str, kind):
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, kind) else kind()
    except (OSError, ValueError):
        return kind()


# ── 옮기기 ──

def bring(book: dict, folder: Optional[str] = None) -> dict:
    """예전 방식의 책 한 권을 책장으로 옮긴다 — folder(책장 폴더 이름, 빈 글이면 책장 바로 아래)를 주지 않으면 지금 화면에
    보이는 폴더로. 책 번호는 그대로라 대기열과 주소가 이어진다."""
    if folder is None:
        folder = book["folder"]
    record = {"id": book["id"], "input_dir": book["input_dir"], "added_at": book["added_at"],
              "opened_at": book["opened_at"], **({"page": book["page"]} if book["page"] else {})}
    if os.path.isdir(book["output_dir"]):
        moved = library.take_result(book["output_dir"], folder, book["title"], record)
    elif library.has_source(book) and os.path.isdir(os.path.dirname(book["output_dir"])):  # 넣어 두고 아직 번역하지 않은 책
        moved = library.make_book(folder, book["title"], record)
    else:
        raise LibraryError("번역본 폴더를 찾지 못했습니다. 드라이브가 연결돼 있는지 확인하세요.")
    library.forget_old({book["id"]})
    return moved


def start(then: Callable[[], None]):
    """예전 방식의 책을 뒤에서 한 권씩 모두 옮긴다. 옮기는 동안에는 번역을 시작하지 않으며, 다 옮기면 then을 부른다."""
    global _progress
    books = library.old_books()
    if not books:
        raise LibraryError("옮길 책이 없습니다.")
    if not app_state.acquire():
        raise LibraryError("번역하는 동안에는 옮길 수 없습니다. 끝나거나 멈춘 뒤에 다시 시도하세요.")
    with _lock:
        _progress = {"done": 0, "total": len(books), "title": books[0]["title"]}
        _failed.clear()
    threading.Thread(target=_move_all, args=(books, then), daemon=True, name="old-library").start()


def _move_all(books: List[dict], then):
    global _progress
    try:
        if not os.path.exists(_backup(library.LIBRARY_PATH)):
            shutil.copy2(library.LIBRARY_PATH, _backup(library.LIBRARY_PATH))
        with library.moving(book["id"] for book in books):
            for done, book in enumerate(books):
                with _lock:
                    _progress = {"done": done, "total": len(books), "title": book["title"]}
                try:
                    bring(book)
                except (LibraryError, OSError) as error:
                    message = str(error) if isinstance(error, LibraryError) else "번역본 폴더를 옮기지 못했습니다."
                    with _lock:
                        _failed[:] = [*_failed, {"title": book["title"], "message": message}][-_FAILED_LIMIT:]
        _finish()
    except (OSError, LibraryError):
        logger.exception("예전 책을 책장으로 옮기다 멈췄습니다.")
    finally:
        with _lock:
            _progress = None
        app_state.release()
        then()


# ── 이전 딸깍 폴더에서 가져오기 ──

def look_in(program_dir: str) -> dict:
    """이전 딸깍 폴더에 있는 것 — {"books": 아직 이 책장에 없는 책들의 기록, "bytes", "terms": 사전 항목 수, "settings"}.
    딸깍 폴더가 아니거나 가져올 것이 없으면 LibraryError."""
    program_dir = library.normalize(program_dir)
    if not os.path.isfile(os.path.join(program_dir, "launch.bat")) or not os.path.isdir(os.path.join(program_dir, "web")):
        raise LibraryError("딸깍 폴더가 아닙니다. launch.bat이 들어 있는 폴더를 고르세요.")
    if os.path.normcase(program_dir) == os.path.normcase(library.ROOT):
        raise LibraryError("지금 쓰고 있는 딸깍 폴더입니다. 전에 쓰던 딸깍 폴더를 고르세요.")
    known = library.books_by_id()
    used = {os.path.normcase(book["input_dir"]) for book in known.values()}
    shelf = library.shelf_entries(os.path.join(program_dir, os.path.basename(library.SHELF_DIR)))
    listed = _read_json(os.path.join(program_dir, os.path.basename(library.LIBRARY_PATH)), list)
    books = {entry["id"]: entry for entry in [*library.valid_entries(listed), *shelf] if entry["id"] not in known
             and (os.path.isdir(entry["output_dir"]) or os.path.isdir(entry["input_dir"])
                  and os.path.normcase(library.normalize(entry["input_dir"])) not in used)}
    found = {"path": program_dir, "books": list(books.values()),
             "bytes": sum(_size(entry["output_dir"]) for entry in books.values()),
             "terms": len(_read_json(os.path.join(program_dir, os.path.basename(config.DICTIONARY_PATH)), dict).get("terms") or ()),
             "settings": os.path.isfile(os.path.join(program_dir, os.path.basename(config.CONFIG_PATH)))}
    if not (found["books"] or found["terms"] or found["settings"]):
        raise LibraryError("이 딸깍 폴더에는 가져올 책이 없습니다.")
    return found


def carry_from(found: dict):
    """look_in이 찾은 책을 옮길 책 목록에 더하고, 사전과 설정, 글꼴 파일을 가져온다 — 이 프로그램에 이미 있는 사전 항목과
    글꼴 파일은 그대로 둔다."""
    if found["books"]:
        library.add_old(found["books"])
    if found["terms"]:
        editor.add_missing_entries(os.path.join(found["path"], os.path.basename(config.DICTIONARY_PATH)))
    fonts = os.path.join(found["path"], config.FONT_DIR)
    if os.path.isdir(fonts):
        os.makedirs(config.FONT_DIR, exist_ok=True)
        for name in os.listdir(fonts):
            target = os.path.join(config.FONT_DIR, name)
            if os.path.isfile(os.path.join(fonts, name)) and not os.path.exists(target):
                with contextlib.suppress(OSError):
                    shutil.copy2(os.path.join(fonts, name), target)
    if found["settings"]:
        settings = config.draft()
        settings.update_from_dict(_read_json(os.path.join(found["path"], os.path.basename(config.CONFIG_PATH)), dict))
        config.choose(settings)
