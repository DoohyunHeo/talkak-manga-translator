"""책장 — 번역한(또는 번역할) 책 목록과 책마다의 상태.

책 하나 = 원고 폴더 + 결과 폴더. 결과 폴더는 원고 폴더 옆 '<원고 폴더 이름>_번역'으로 정한다.
책장은 책을 폴더에 담아 보인다. 책장 폴더는 디스크의 실제 폴더다 — 책은 원고 폴더가 놓인 폴더에 든 것이고, 책을 다른
폴더로 가져오거나 옮기면 원고 폴더와 결과 폴더를 그 폴더 안으로 옮긴다. 책장에서 만든 폴더는 책이 없어도 남는다.
책 목록은 저장소 폴더의 library.json, 책장에서 만든 폴더 목록은 library_folders.json에 두고(설정이 아니라 기록),
상태는 매번 결과 폴더의 checkpoint_meta.json·translation_data.json과 원고 폴더의 그림 파일로 다시 계산한다.
"""
import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
from typing import Dict, List, Optional

from src import edited_pages
from src.checkpoint import META_FILENAME
from src.data_models import TranslationStatus
from src.serialization import load_page_data_json
from src.utils import list_page_images, natural_key, read_json_to_rewrite, replace_file

LIBRARY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "library.json")
OUTPUT_SUFFIX = "_번역"
FOLDER_NAME_MAX = 60
# 폴더를 건너 옮기는 동안 받는 쪽에 잠깐 두는 이름의 꼬리
MOVING_SUFFIX = ".옮기는중"
_FORBIDDEN_NAME_CHARS = '<>:"/\\|?*'
READING_FILENAME = "reading.json"  # 결과 폴더에 두는 읽기 기록 — {"page": 마지막으로 읽던 쪽}
_lock = threading.Lock()
_reading_lock = threading.Lock()
_moving = set()  # 폴더를 옮기는 중인 책 번호 — 옮기는 동안에는 번역하거나 고치지 않는다


class LibraryError(Exception):
    """사용자에게 그대로 보일 말을 담은 오류."""


def _normalize(path: str) -> str:
    return os.path.normpath(os.path.abspath(path.strip().strip('"')))


def _same(a: str, b: str) -> bool:
    return os.path.normcase(_normalize(a)) == os.path.normcase(_normalize(b))


def book_id_for(output_dir: str) -> str:
    return hashlib.sha1(_normalize(output_dir).lower().encode("utf-8")).hexdigest()[:12]


def folder_id_for(folder_dir: str) -> str:
    return hashlib.sha1(("folder:" + _normalize(folder_dir).lower()).encode("utf-8")).hexdigest()[:12]


def output_dir_for(input_dir: str) -> str:
    """원고 폴더 옆 '<이름>_번역' 폴더."""
    folder = _normalize(input_dir)
    return os.path.join(os.path.dirname(folder), os.path.basename(folder) + OUTPUT_SUFFIX)


def _has_pages(folder: str) -> bool:
    """만화 그림이 든 폴더인지 — 열 수 없는 폴더(드라이브 맨 위의 시스템 폴더 등)는 아닌 것으로 본다."""
    try:
        return bool(list_page_images(folder))
    except OSError:
        return False


def is_result_dir(folder: str) -> bool:
    """번역 결과가 든 폴더인지 — 진행 기록이 있으면 원고로 받지 않는다."""
    return os.path.isfile(os.path.join(folder, META_FILENAME))


def child_book_dirs(parent_dir: str) -> List[str]:
    """상위 폴더 바로 아래에서 만화 그림이 든 폴더 (이름의 숫자 순). 결과 폴더('<이름>_번역'이나 진행 기록이 있는 폴더)는 뺀다."""
    parent = _normalize(parent_dir)
    found = [entry.path for entry in os.scandir(parent)
             if entry.is_dir() and not entry.name.endswith(OUTPUT_SUFFIX) and not is_result_dir(entry.path)
             and _has_pages(entry.path)]
    return sorted(found, key=lambda path: natural_key(os.path.basename(path)))


def book_dirs_in(picked_dir: str) -> List[str]:
    """고른 폴더가 가리키는 원고 폴더들 — 그 폴더에 그림이 바로 있으면 그 폴더 한 권, 아니면 바로 아래의 그림이 든 폴더마다 한 권."""
    picked = _normalize(picked_dir)
    if list_page_images(picked):
        return [picked]
    return child_book_dirs(picked)


def _folders_path() -> str:
    return os.path.splitext(LIBRARY_PATH)[0] + "_folders.json"


def _read_list(path: str) -> List[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        return items if isinstance(items, list) else []
    except (OSError, ValueError):
        return []


def _list_to_edit(path: str) -> List[dict]:
    """고쳐서 다시 저장할 목록. 파일이 있는데 읽지 못하면 LibraryError — 빈 목록으로 여기고 덮어쓰지 않게."""
    try:
        items = read_json_to_rewrite(path)
    except OSError:
        raise LibraryError("책장 기록을 읽지 못해 바꾸지 않았습니다. 잠시 뒤에 다시 시도하세요.") from None
    return items if isinstance(items, list) else []


def _write_list(path: str, items: List[dict]):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    replace_file(tmp, path)


def _parent_dir(book: dict) -> str:
    return os.path.dirname(_normalize(book["input_dir"]))


def _books_in(items: List[dict]) -> List[dict]:
    return [book for book in items if isinstance(book, dict) and book.get("input_dir")]


def _load() -> List[dict]:
    return _books_in(_read_list(LIBRARY_PATH))


def _load_to_edit() -> List[dict]:
    return _books_in(_list_to_edit(LIBRARY_PATH))


def _save(books: List[dict]):
    _write_list(LIBRARY_PATH, books)


def _made_folders(read=_read_list) -> List[dict]:
    """책장에서 만든 폴더 기록 — {"dir", "created_at"}. 고쳐서 다시 저장할 때는 read에 _list_to_edit을 준다."""
    return [item for item in read(_folders_path()) if isinstance(item, dict) and item.get("dir")]


def list_books() -> List[dict]:
    """최근에 연 책부터."""
    with _lock:
        books = _load()
    return sorted(books, key=lambda b: b.get("opened_at", 0), reverse=True)


def books_by_id() -> Dict[str, dict]:
    """여러 권을 한꺼번에 찾을 때 쓸 이번 조회의 책장. get_book처럼 최근에 연 항목이 우선이다."""
    indexed = {}
    for book in list_books():
        indexed.setdefault(book["id"], book)
    return indexed


def get_book(book_id: str) -> Optional[dict]:
    return next((b for b in list_books() if b["id"] == book_id), None)


def check_readable():
    """책장 기록을 읽을 수 있는지 본다 — 못 읽으면 LibraryError. 읽지 못한 책장을 빈 책장으로 여기지 않게."""
    with _lock:
        _load_to_edit()


def _put(books: List[dict], input_dir: str, was: Optional[dict] = None) -> dict:
    """책 목록에 그 원고 폴더의 책을 넣는다(이미 있으면 그 책). was는 다른 자리에 있던 같은 책의 기록 — 그 기록을 새 자리로 고친다."""
    output_dir = output_dir_for(input_dir)
    book_id = book_id_for(output_dir)
    book = next((b for b in books if b["id"] == book_id), None)
    if book is None:
        book = was if was is not None else {"added_at": time.time()}
        if was is None:
            books.append(book)
    elif was is not None and was is not book:
        books.remove(was)
    book.setdefault("title", os.path.basename(input_dir))
    book.update({"id": book_id, "input_dir": input_dir, "output_dir": output_dir, "opened_at": time.time()})
    return book


def add_book(input_dir: str) -> dict:
    """원고 폴더로 책을 만든다(이미 있으면 그 책). 결과 폴더는 자동으로 정한다. 파일은 제자리에 둔다."""
    input_dir = _normalize(input_dir)
    with _lock:
        books = _load_to_edit()
        book = _put(books, input_dir)
        _save(books)
    return book


def touch(book_id: str):
    with _lock:
        try:
            books = _load_to_edit()
        except LibraryError:  # 최근에 연 순서만 못 남긴다
            return
        for book in books:
            if book["id"] == book_id:
                book["opened_at"] = time.time()
        _save(books)


def remove_book(book_id: str):
    """책장에서만 뺀다 — 원고·결과 폴더의 파일은 그대로 둔다."""
    with _lock:
        _save([b for b in _load_to_edit() if b["id"] != book_id])


# ── 책장 폴더 ──

def _folder(folder_dir: str, created_at: float = 0.0) -> dict:
    folder_dir = _normalize(folder_dir)
    return {"id": folder_id_for(folder_dir), "title": os.path.basename(folder_dir) or folder_dir, "dir": folder_dir,
            "created_at": created_at}


def list_folders() -> List[dict]:
    """책장 폴더 — 책장에서 만든 폴더와 책이 놓인 폴더."""
    with _lock:
        books, made = _load(), _made_folders()
    folders = {}
    for item in made:
        folder = _folder(item["dir"], float(item.get("created_at") or 0))
        folders[folder["id"]] = folder
    for book in books:
        folder = _folder(_parent_dir(book))
        folders.setdefault(folder["id"], folder)
    return list(folders.values())


def get_folder(folder_id: str) -> Optional[dict]:
    return next((folder for folder in list_folders() if folder["id"] == folder_id), None)


def folder_books(folder_id: str) -> List[dict]:
    """그 책장 폴더에 든 책들."""
    return [book for book in list_books() if folder_id_for(_parent_dir(book)) == folder_id]


def create_folder(parent_dir: str, name: str) -> dict:
    """parent_dir 안에 name이라는 폴더를 만들어 책장 폴더로 둔다. 이미 있는 폴더면 그대로 책장 폴더로 삼는다."""
    name = " ".join(str(name or "").split()).rstrip(". ")
    if not name:
        raise LibraryError("폴더 이름을 입력하세요.")
    if len(name) > FOLDER_NAME_MAX:
        raise LibraryError(f"폴더 이름은 {FOLDER_NAME_MAX}자까지 쓸 수 있습니다.")
    if any(ch in _FORBIDDEN_NAME_CHARS or ord(ch) < 32 for ch in name):
        raise LibraryError('폴더 이름에는 \\ / : * ? " < > | 를 쓸 수 없습니다.')
    if name.endswith(OUTPUT_SUFFIX):
        raise LibraryError(f"‘{OUTPUT_SUFFIX}’으로 끝나는 이름은 번역 결과 폴더에 쓰는 이름이라 쓸 수 없습니다.")
    parent = _normalize(str(parent_dir or ""))
    if not str(parent_dir or "").strip() or not os.path.isdir(parent):
        raise LibraryError("폴더를 만들 위치를 찾지 못했습니다. 위치를 다시 고르세요.")
    folder_dir = os.path.join(parent, name)
    if os.path.isfile(folder_dir):
        raise LibraryError("그 위치에 같은 이름의 파일이 있습니다. 다른 이름을 쓰세요.")
    try:
        os.makedirs(folder_dir, exist_ok=True)
    except OSError:
        raise LibraryError("폴더를 만들지 못했습니다. 그 위치에 쓸 수 있는지 확인하세요.") from None
    with _lock:
        made = _made_folders(_list_to_edit)
        if not any(_same(item["dir"], folder_dir) for item in made):
            made.append({"dir": folder_dir, "created_at": time.time()})
            _write_list(_folders_path(), made)
    return get_folder(folder_id_for(folder_dir))


def remove_folder(folder_id: str):
    """책장 폴더와 그 안의 책을 책장에서 뺀다 — 디스크의 폴더와 파일은 그대로 둔다."""
    with _lock:
        books, made = _load_to_edit(), _made_folders(_list_to_edit)
        _write_list(_folders_path(), [item for item in made if folder_id_for(item["dir"]) != folder_id])
        _save([b for b in books if folder_id_for(_parent_dir(b)) != folder_id])


def _move_dir(src: str, dest: str):
    """폴더를 통째로 옮긴다. 같은 드라이브면 이름만 바꾸고, 다른 드라이브면 다 복사한 뒤에 원래 폴더를 지운다."""
    if os.path.splitdrive(src)[0].lower() == os.path.splitdrive(dest)[0].lower():
        os.rename(src, dest)
        return
    tmp = dest + MOVING_SUFFIX
    try:
        shutil.copytree(src, tmp)
        os.rename(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(src, ignore_errors=True)


def _bring(folder_dir: str, src: str, src_out: str) -> str:
    """원고 폴더 src와 그 결과 폴더 src_out(있으면)을 folder_dir 안으로 옮기고 새 원고 폴더 경로를 돌려준다."""
    name = os.path.basename(src)
    dest = os.path.join(folder_dir, name)
    dest_out = output_dir_for(dest)
    if _same(src, folder_dir) or os.path.normcase(folder_dir).startswith(os.path.normcase(src) + os.sep):
        raise LibraryError("이 책장 폴더가 들어 있는 폴더는 가져올 수 없습니다.")
    if os.path.exists(dest):
        raise LibraryError("같은 이름의 폴더가 이미 들어 있습니다.")
    has_out = os.path.isdir(src_out)
    if has_out and os.path.exists(dest_out):
        raise LibraryError("같은 이름의 번역 결과 폴더가 이미 들어 있습니다.")
    busy = "옮기지 못했습니다. 다른 프로그램에서 열어 둔 파일이 없는지, 폴더 권한과 남은 공간은 충분한지 확인하세요."
    try:
        _move_dir(src, dest)
    except OSError:
        raise LibraryError(busy) from None
    if has_out:
        try:
            _move_dir(src_out, dest_out)
        except OSError:
            try:  # 원고만 옮겨진 채로 두지 않는다
                _move_dir(dest, src)
            except OSError:
                pass
            raise LibraryError(busy) from None
    return dest


@contextlib.contextmanager
def moving(book_ids):
    """이 책들을 옮기는 중으로 적어 둔다."""
    ids = set(book_ids) - _moving
    _moving.update(ids)
    try:
        yield
    finally:
        _moving.difference_update(ids)


def is_moving(book_id: str) -> bool:
    return book_id in _moving


def bring_books(folder_id: str, sources: List[str]) -> Optional[dict]:
    """원고 폴더들을 그 책장 폴더 안으로 옮겨 책으로 넣는다 (번역 결과 폴더가 있으면 함께). 이미 책장에 있는 책이면 그 책이
    자리를 옮긴다. {"books": 넣은 책들, "failed": [{"title", "message"}]} — 폴더가 없으면 None."""
    folder = get_folder(folder_id)
    if folder is None:
        return None
    folder_dir = folder["dir"]
    if not os.path.isdir(folder_dir):
        raise LibraryError("책장 폴더의 실제 폴더를 찾지 못했습니다. 폴더를 옮기거나 지웠는지 확인하세요.")
    brought, failed = [], []
    for source in sources:
        src = _normalize(str(source))
        with _lock:
            was = next((b for b in _load() if _same(b["input_dir"], src)), None)
        try:
            if not os.path.isdir(src):
                raise LibraryError("원고 폴더를 찾지 못했습니다.")
            if _same(os.path.dirname(src), folder_dir):
                dest = src
            else:
                # 파일을 옮기는 동안에는 책장 자물쇠를 잡지 않는다 (큰 책을 다른 드라이브로 옮기면 오래 걸린다)
                dest = _bring(folder_dir, src, was["output_dir"] if was else output_dir_for(src))
        except LibraryError as error:
            failed.append({"title": os.path.basename(src), "message": str(error)})
            continue
        with _lock:
            books = _load_to_edit()
            was = next((b for b in books if _same(b["input_dir"], src)), None)
            if was is not None and dest == src:  # 이미 이 폴더에 든 책 — 기록은 그대로
                was["opened_at"] = time.time()
                brought.append(was)
            else:
                brought.append(_put(books, dest, was))
            _save(books)
    return {"books": brought, "failed": failed}


def _meta(output_dir: str) -> dict:
    try:
        with open(os.path.join(output_dir, META_FILENAME), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def last_read(output_dir: str) -> Optional[str]:
    """마지막으로 읽던 쪽 이름 — 읽은 적이 없거나 기록을 읽지 못하면 None."""
    try:
        with open(os.path.join(output_dir, READING_FILENAME), encoding="utf-8") as f:
            return str(json.load(f)["page"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def remember_reading(book: dict, name: str):
    """읽던 쪽을 결과 폴더에 적는다 — 책을 옮겨도 따라간다. 아직 번역하지 않아 결과 폴더가 없으면 적지 않는다."""
    if not os.path.isdir(book["output_dir"]) or is_moving(book["id"]):
        return
    path = os.path.join(book["output_dir"], READING_FILENAME)
    with _reading_lock:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"page": name}, f, ensure_ascii=False)
        replace_file(path + ".tmp", path)


def page_names(book: dict, typeset=None) -> List[str]:
    """책의 쪽 이름 — 원고 폴더의 그림. 원고 폴더를 찾지 못하면 결과 폴더에 완성해 둔 쪽 — 원고가 없어도 읽을 수 있게.
    typeset은 완성한 쪽의 이름을 이미 알 때 준다."""
    if os.path.isdir(book["input_dir"]):
        return [os.path.basename(path) for path in list_page_images(book["input_dir"])]
    if typeset is None:
        typeset = _meta(book["output_dir"]).get("pass2_completed_pages") or []
    return sorted((name for name in set(typeset) if os.path.isfile(os.path.join(book["output_dir"], name))), key=natural_key)


def pages_to_redraw(book: dict) -> List[str]:
    """대사를 고쳤지만 아직 그림에 들어가지 않은 쪽 (원고 폴더에 있는 쪽만, 쪽 순서대로)."""
    edited = edited_pages.read(book["output_dir"])
    return [name for name in map(os.path.basename, list_page_images(book["input_dir"])) if name in edited] if edited else []


def book_state(book: dict) -> dict:
    """책의 지금 상태 — 쪽 목록과 번역·식자 진행, 고친 대사가 아직 그림에 들어가지 않은 쪽. failed_lines는 요청했지만
    번역을 받지 못한 대사 수다 — 멈춰서 아직 요청하지 않은 대사는 세지 않는다."""
    input_dir, output_dir = book["input_dir"], book["output_dir"]
    meta = _meta(output_dir)
    typeset = set(meta.get("pass2_completed_pages") or [])
    names = page_names(book, typeset)
    json_path = os.path.join(output_dir, "translation_data.json")
    translated_pages, failed, lines = set(), {}, 0
    if os.path.exists(json_path):
        try:
            present = set(names)
            for page in load_page_data_json(json_path):
                if page.source_page not in present:  # 원고 폴더에서 빠진 쪽의 번역도 대사집에는 남아 있다
                    continue
                elements = page.text_elements()
                lines += len(elements)
                failed[page.source_page] = sum(e.translation_status == TranslationStatus.FAILED for e in elements)
                if page.is_translated:
                    translated_pages.add(page.source_page)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    pages, edited = [], edited_pages.read(output_dir)
    for name in names:
        done = name in typeset and os.path.exists(os.path.join(output_dir, name))
        # 쪽 그림 버전은 수정 시각(1/1000초) — 같은 초에 다시 써도 주소가 바뀌어 화면이 옛 그림을 붙들지 않는다
        pages.append({"name": name, "typeset": done, "translated": name in translated_pages,
                      "failed_lines": failed.get(name, 0),
                      "version": os.stat(os.path.join(output_dir, name)).st_mtime_ns // 1_000_000 if done else 0,
                      # 이 그림에 아직 들어가지 않은 고침을 저장한 시각 (초, 없으면 0)
                      "edited_at": edited.get(name, 0) / 1e9 if done else 0})
    typeset_count = sum(p["typeset"] for p in pages)
    if not os.path.isdir(input_dir):
        status = "missing"
    elif not meta and not os.path.exists(json_path):
        status = "new"
    elif names and typeset_count == len(names):
        status = "done"
    elif any(failed.values()):
        status = "needs_retry"
    else:
        status = "partial"
    folder = _folder(_parent_dir(book))
    return {
        **book,
        # 이 책이 든 책장 폴더 — 원고 폴더가 놓인 폴더
        "folder_id": folder["id"],
        "folder_title": folder["title"],
        "status": status,
        "page_count": len(names),
        "typeset_count": typeset_count,
        "translated_count": len(translated_pages),
        "line_count": lines,
        "failed_lines": sum(failed.values()),
        "edited_count": sum(p["edited_at"] > 0 for p in pages),
        "pages": pages,
        "last_read": last_read(output_dir),
        "cover": next((p["name"] for p in pages if p["typeset"]), names[0] if names else None),
        # 표지로 쓰는 쪽의 그림 버전 — 그 쪽을 다시 쓰면 책장의 표지도 새 그림으로 바뀐다 (아직 쓴 쪽이 없으면 0)
        "cover_version": next((p["version"] for p in pages if p["typeset"]), 0),
    }


def summary(book: dict) -> Dict:
    """책장 목록용 — 쪽 목록 없이."""
    state = book_state(book)
    state.pop("pages", None)
    return state
