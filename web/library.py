"""책장 — 번역본이 모이는 폴더와 책마다의 상태.

책장은 프로그램 폴더 안의 '책장' 폴더 하나다. 그 안의 폴더가 화면의 책장 폴더이고, book.json이 든 폴더가 책 한 권의
번역본이다(책장 바로 아래의 책은 폴더에 넣지 않은 책이다). 책 목록을 따로 적지 않으므로 탐색기에서 이름을 바꾸거나 옮겨도
그대로 따라온다. book.json에는 바뀌지 않는 책 번호, 원고의 위치, 넣은 때와 최근에 연 때, 읽던 쪽을 적는다.
원고는 폴더나 압축 파일이며(src/page_source.py) 어디에 있는지만 적어 두고 읽기만 한다. 책의 상태는 번역본 폴더의 기록과
원고의 그림 이름으로 계산하며, 그 파일들이 바뀐 책만 다시 계산한다.

예전 방식의 책(원고 폴더 옆의 '<이름>_번역', 목록은 library.json)은 책장으로 옮기기 전까지 제자리에서 그대로 쓴다
(옮기는 일은 web/old_library.py).
"""
import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
from typing import Dict, List, Optional, Set, Tuple

from src import edited_pages, replaced_pages
from src.checkpoint import META_FILENAME
from src.data_models import TranslationStatus
from src.page_source import FORBIDDEN_NAME_CHARS, RESERVED_NAME, page_image_names, page_stamp, split_archive
from src.serialization import load_page_data_json
from src.utils import list_page_images, natural_key, read_json_patiently, read_json_to_rewrite, replace_file
from web import sources, windows
from web.sources import BOOK_FILENAME, ROOT, read_meta

SHELF_DIR = os.path.join(ROOT, "책장")
LIBRARY_PATH = os.path.join(ROOT, "library.json")  # 예전 방식의 책 목록
READING_FILENAME = "reading.json"  # 예전 방식의 책이 읽던 쪽을 적는 곳 — {"page": 쪽 이름}
_JSON_FILENAME = "translation_data.json"
NAME_MAX = 80
_PATH_MAX = 259  # Windows가 긴 경로를 따로 허용하지 않을 때의 한도
_LONGEST_RECORD = 48  # 번역본 폴더에 생기는 기록 파일 이름의 길이 한도
MOVING_SUFFIX = ".옮기는중"  # 폴더를 복사해 오는 동안의 이름 — 다 옮기기 전에는 책으로 보이지 않는다
_SYSTEM_FILES = ("desktop.ini", "thumbs.db")
_BROKEN_RECORD = re.compile(re.escape(BOOK_FILENAME) + r"\..*corrupt")  # 깨져서 옆에 옮겨 둔 책 정보
_RENAME_TRIES = 20
_SPARE_BYTES = 200 * 1024 * 1024  # 디스크에 남겨 둘 여유
# 계산해 둔 상태(쪽 목록은 빼고)를 남겨 두는 파일 — 다시 켰을 때도 바뀐 책만 계산하게. 없어지면 다시 계산할 뿐이다
_STATES_PATH = os.path.join(tempfile.gettempdir(), "talkak_states.json")

_lock = threading.RLock()  # book.json과 책 목록을 읽고 고쳐 쓰는 동안 — 오래 걸리는 복사는 이 잠금 밖에서 한다
_arranging = threading.RLock()  # 책장에 폴더를 만들거나 옮기는 동안
_records: Dict[str, Tuple[tuple, dict]] = {}  # 번역본 폴더 → (book.json의 크기와 시각, 내용)
_places: Dict[str, str] = {}  # 책 번호 → 번역본 폴더 (마지막으로 훑었을 때)
_states: Dict[str, Tuple[str, dict]] = {}  # 번역본 폴더 → (상태를 계산한 파일들의 지문, 상태)
_listing = threading.Lock()  # 처음에는 책마다 대사집을 읽어 오래 걸린다 — 겹쳐 온 요청은 앞의 것이 읽어 둔 것을 쓴다
_moving = set()  # 폴더를 옮기는 중인 책 번호 — 옮기는 동안에는 번역하거나 고치지 않는다


class LibraryError(Exception):
    """사용자에게 그대로 보일 말을 담은 오류."""


def normalize(path: str) -> str:
    return os.path.normpath(os.path.abspath(path.strip().strip('"')))


def _key(path: str) -> str:
    """같은 폴더인지 견줄 때 쓰는 경로."""
    return os.path.normcase(normalize(path))


def _short_id(text: str) -> str:
    return hashlib.sha1(text.lower().encode("utf-8")).hexdigest()[:12]


def _stamp(path: str) -> Optional[tuple]:
    try:
        stat = os.stat(path)
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _created_at(path: str) -> float:
    try:
        return os.stat(path).st_ctime
    except OSError:
        return 0


# ── 책 목록 ──

def _read_record(folder: str) -> Optional[dict]:
    """번역본 폴더의 book.json — 바뀌지 않았으면 읽어 둔 것을 준다. 책이 아닌 폴더면 None, 읽지 못하면 OSError."""
    path = os.path.join(folder, BOOK_FILENAME)
    stamp = _stamp(path)
    known = _records.get(folder)
    if stamp and known and known[0] == stamp:
        return known[1]
    record = read_json_to_rewrite(path) if stamp else None
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        # 책 정보가 없거나 깨졌어도 진행 기록이 있으면 번역본이다 — 원고 위치는 진행 기록에도 있다
        if not os.path.isfile(os.path.join(folder, META_FILENAME)):
            return None
        record = _new_record(str(read_meta(folder).get("input_dir") or ""))
        _write_record(folder, record)
        stamp = _stamp(path)
    _records[folder] = (stamp, record)
    return record


def _new_record(input_dir: str, opened_at: float = 0) -> dict:
    now = time.time()
    return {"id": uuid.uuid4().hex[:12], "input_dir": input_dir, "added_at": now, "opened_at": opened_at or now}


def _write_record(folder: str, record: dict):
    path = os.path.join(folder, BOOK_FILENAME)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    replace_file(path + ".tmp", path)


def _subfolders(folder: str) -> List[str]:
    with os.scandir(folder) as entries:
        return [entry.path for entry in entries if entry.is_dir() and not entry.name.endswith(MOVING_SUFFIX)]


def _scan() -> Tuple[List[dict], List[str], List[str]]:
    """책장의 (책들, 폴더들의 경로, 책 정보를 읽지 못한 폴더들). 책장 폴더를 열 수 없으면 LibraryError."""
    books, folders, unreadable = [], [], []

    def look(path: str, folder: str) -> bool:
        """path가 책이면 books에 넣는다."""
        try:
            record = _read_record(path)
        except OSError:
            unreadable.append(path)
            return True
        if record is not None:
            books.append(_shelf_book(path, folder, record))
        return record is not None

    with _lock:
        try:
            for top in _subfolders(SHELF_DIR):
                if not look(top, ""):
                    folders.append(top)
                    try:
                        inside = _subfolders(top)
                    except OSError:
                        unreadable.append(top)
                        continue
                    for path in inside:
                        look(path, os.path.basename(top))
        except FileNotFoundError:  # 아직 책을 넣지 않았다
            pass
        except OSError:
            raise LibraryError("책장 폴더를 열지 못했습니다. 잠시 뒤에 다시 시도하세요.") from None
        _separate_copies(books)
        _places.clear()
        _places.update((book["id"], book["output_dir"]) for book in books)
    return books, folders, unreadable


def _separate_copies(books: List[dict]):
    """탐색기에서 책을 복사해 번호가 같은 책이 둘이면 나중 것에 새 번호를 준다."""
    by_id: Dict[str, List[dict]] = {}
    for book in books:
        by_id.setdefault(book["id"], []).append(book)
    for same in by_id.values():
        if len(same) == 1:
            continue
        # 전부터 알던 자리, 그다음 먼저 생긴 폴더의 것이 원래 책이다
        same.sort(key=lambda book: (_places.get(book["id"]) != book["output_dir"], _created_at(book["output_dir"])))
        for copy in same[1:]:
            path = copy["output_dir"]
            try:
                copy.update(_change_record(path, id=uuid.uuid4().hex[:12]) or {})
            except OSError:  # 읽기 전용이면 적지 못한다 — 폴더 경로로 만든 번호를 쓰고, 파일이 바뀌기 전에는 다시 적어 보지 않는다
                copy["id"] = _short_id("copy:" + _key(path))
                _records[path] = (_stamp(os.path.join(path, BOOK_FILENAME)), {**_records[path][1], "id": copy["id"]})


def _change_record(folder: str, **changes) -> Optional[dict]:
    """book.json의 몇 항목만 고쳐 쓴다 — 그사이 책이 없어졌으면 None."""
    with _lock:
        record = _read_record(folder)
        if record is None:
            return None
        record = {**record, **changes}
        _write_record(folder, record)
        _records[folder] = (_stamp(os.path.join(folder, BOOK_FILENAME)), record)
        return record


def _shelf_book(path: str, folder: str, record: dict) -> dict:
    return {"id": record["id"], "title": os.path.basename(path), "folder": folder,
            "input_dir": str(record.get("input_dir") or ""), "output_dir": path,
            "added_at": record.get("added_at") or 0, "opened_at": record.get("opened_at") or 0,
            "page": record.get("page"), "old": False}


def list_books() -> List[dict]:
    """최근에 연 책부터 — 아직 책장으로 옮기지 않은 예전 방식의 책도 함께."""
    books = _scan()[0]
    ids = {book["id"] for book in books}
    books += [book for book in old_books() if book["id"] not in ids]
    return sorted(books, key=lambda book: book["opened_at"], reverse=True)


def books_by_id() -> Dict[str, dict]:
    return {book["id"]: book for book in list_books()}


def get_book(book_id: str) -> Optional[dict]:
    with _lock:
        path = _places.get(book_id)  # 그림마다 부르므로 책장을 다 훑기 전에 전에 있던 자리부터 본다
        if path:
            try:
                record = _read_record(path)
            except OSError:
                record = None
            if record is not None and record["id"] == book_id:
                parent = os.path.dirname(path)
                return _shelf_book(path, "" if parent == SHELF_DIR else os.path.basename(parent), record)
    return books_by_id().get(book_id)


def check_readable():
    """책장을 빠짐없이 읽을 수 있는지 본다 — 못 읽으면 LibraryError. 읽지 못한 책을 없는 책으로 여기지 않게."""
    if _scan()[2]:
        raise LibraryError("책장에 읽지 못한 책이 있습니다. 잠시 뒤에 다시 시도하세요.")
    with _lock:
        read_old_list(to_edit=True)


# ── 이름과 자리 ──

def _checked_name(name, what: str) -> str:
    """사용자가 입력한 이름 — 폴더 이름으로 쓸 수 없으면 까닭을 담은 LibraryError."""
    name = unicodedata.normalize("NFC", str(name or "")).encode("utf-8", "ignore").decode("utf-8")  # 반쪽만 남은 이모지는 뺀다
    name = " ".join(name.split()).rstrip(". ")
    if not name:
        raise LibraryError(f"{what} 이름을 입력하세요.")
    if len(name) > NAME_MAX:
        raise LibraryError(f"{what} 이름은 {NAME_MAX}자까지 쓸 수 있습니다.")
    if any(ch in FORBIDDEN_NAME_CHARS or ord(ch) < 32 for ch in name):
        raise LibraryError(f'{what} 이름에는 \\ / : * ? " < > | 를 쓸 수 없습니다.')
    if RESERVED_NAME.fullmatch(name) or name.endswith(MOVING_SUFFIX):
        raise LibraryError("Windows에서 폴더 이름으로 쓸 수 없는 이름입니다. 다른 이름을 입력하세요.")
    return name


def cut_name(name: str, room: int = NAME_MAX) -> str:
    """폴더 이름을 room자 안으로 자른다 — 맥에서 만들어 자모가 풀린 한글은 붙여, 눈에 같은 이름은 같은 폴더가 되게 한다."""
    return unicodedata.normalize("NFC", name)[:max(1, min(room, NAME_MAX))].rstrip(". ") or "이름 없음"


def _vacant(parent: str, name: str, longest_inside: int) -> str:
    """parent 안에서 아직 쓰지 않는 자리 — 같은 이름이 있으면 '이름 (2)'. longest_inside는 그 안에 둘 파일 이름의 최대 길이."""
    room = _PATH_MAX - len(parent) - longest_inside - 2
    if room < 1:
        raise LibraryError("프로그램 폴더의 경로나 그림 파일의 이름이 너무 길어 책을 넣을 수 없습니다. 짧게 바꾼 뒤 다시 시도하세요.")
    path, serial = os.path.join(parent, cut_name(name, room)), 2
    while os.path.exists(path):
        tail = f" ({serial})"
        path, serial = os.path.join(parent, cut_name(name, min(room, NAME_MAX) - len(tail)) + tail), serial + 1
    return path


def _longest_inside(input_dir: str, files=()) -> int:
    """번역본 폴더 안 파일 이름의 최대 길이 — 이미 있는 files와, 앞으로 번역하면 원고와 같은 이름으로 생길 쪽을 함께 센다."""
    return max([_LONGEST_RECORD, *map(len, files), *map(len, _pages_at(input_dir))])


def _rename(src: str, dest: str, longest_inside: int = 0):
    """폴더의 이름이나 자리를 바꾼다 — 같은 이름이 있거나 경로가 너무 길어지거나 열어 둔 파일이 있으면 LibraryError."""
    if os.path.exists(dest) and _key(src) != _key(dest):
        raise LibraryError(f"‘{os.path.basename(dest)}’라는 이름이 이미 있습니다. 다른 이름을 쓰세요.")
    if len(dest) + 1 + max([longest_inside, *map(len, files_in(src))]) > _PATH_MAX and len(dest) > len(src):
        raise LibraryError("이름이 길어 파일 경로가 Windows의 한도를 넘습니다. 더 짧은 이름을 쓰세요.")
    with _lock:
        for left in range(_RENAME_TRIES - 1, -1, -1):
            try:
                os.rename(src, dest)
                break
            except FileNotFoundError:
                raise LibraryError("폴더를 찾지 못했습니다. 탐색기에서 옮기거나 지웠는지 확인하세요.") from None
            except OSError:  # 화면이 그 폴더의 그림을 받는 중일 수 있다
                if not left:
                    raise LibraryError("이름이나 자리를 바꾸지 못했습니다. 다른 프로그램에서 그 폴더의 파일을 열어 두었는지 "
                                       "확인하세요.") from None
                time.sleep(0.05)
        for memory in (_records, _states):
            for path in [path for path in list(memory) if path == src or path.startswith(src + os.sep)]:
                memory[dest + path[len(src):]] = memory.pop(path)
        for book_id, path in _places.items():
            if path == src or path.startswith(src + os.sep):
                _places[book_id] = dest + path[len(src):]


def _make_dir(path: str):
    try:
        os.makedirs(path)
    except OSError:
        raise LibraryError("책장 폴더에 쓰지 못했습니다. 프로그램 폴더에 파일을 만들 수 있는지, 남은 공간이 충분한지 "
                           "확인하세요.") from None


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


# ── 책장 폴더 ──

def folder_id_for(name: str) -> str:
    return _short_id("folder:" + name)


def _folder_dir(name: str) -> str:
    """이 이름의 책장 폴더가 놓일 자리(빈 글이면 책장 바로 아래) — 폴더에 넣지 않은 책이 그 이름을 쓰고 있으면 '이름 (2)'.
    책 안에 책을 두면 책장에서 보이지 않는다."""
    if not name:
        return SHELF_DIR
    path, serial = os.path.join(SHELF_DIR, name), 2
    while sources.is_result_dir(path):
        tail = f" ({serial})"
        path, serial = os.path.join(SHELF_DIR, cut_name(name, NAME_MAX - len(tail)) + tail), serial + 1
    return path


def list_folders() -> List[dict]:
    """책장 폴더 — 비어 있는 폴더도 든다. 아직 책장으로 옮기지 않은 예전 방식의 책이 들어 있으면 old다."""
    folders = {folder_id_for(os.path.basename(path)): {"title": os.path.basename(path), "dir": path,
                                                       "created_at": _created_at(path), "old": False}
               for path in _scan()[1]}
    for name in {book["folder"] for book in old_books() if book["folder"]}:
        folders.setdefault(folder_id_for(name), {"title": name, "dir": os.path.join(SHELF_DIR, name), "created_at": 0})["old"] = True
    return [{"id": folder_id, **folder} for folder_id, folder in folders.items()]


def get_folder(folder_id: str) -> Optional[dict]:
    return next((folder for folder in list_folders() if folder["id"] == folder_id), None)


def _folder_of(book: dict) -> Tuple[str, str]:
    """책이 든 책장 폴더의 (번호, 이름) — 폴더에 넣지 않은 책이면 둘 다 빈 글."""
    return (folder_id_for(book["folder"]) if book["folder"] else ""), book["folder"]


def folder_books(folder_id: str) -> List[dict]:
    return [book for book in list_books() if _folder_of(book)[0] == folder_id]


def create_folder(name: str) -> dict:
    """책장 폴더를 만든다."""
    path = os.path.join(SHELF_DIR, _checked_name(name, "폴더"))
    with _arranging:
        if os.path.exists(path):
            raise LibraryError(f"‘{os.path.basename(path)}’라는 이름이 이미 책장에 있습니다. 다른 이름을 쓰세요.")
        _make_dir(path)
    return get_folder(folder_id_for(os.path.basename(path)))


def rename_folder(folder: dict, name: str) -> dict:
    name = _checked_name(name, "폴더")
    with _arranging:
        longest = max((len(book["title"]) + 1 + _longest_inside(book["input_dir"]) for book in folder_books(folder["id"])), default=0)
        _rename(folder["dir"], os.path.join(SHELF_DIR, name), longest)
    return get_folder(folder_id_for(name))


def remove_folder(folder: dict):
    """책장 폴더를 그 안의 번역본과 함께 휴지통으로 보낸다. 원고는 그대로 둔다 — 번역본이 아닌 파일이 들어 있으면 원고일 수
    있으므로 아무것도 보내지 않는다."""
    stranger = _stranger_in(folder["dir"])
    if stranger:
        raise LibraryError(f"이 폴더에는 번역본이 아닌 파일이 들어 있어 휴지통으로 보내지 않았습니다({stranger}). "
                           "탐색기에서 그 파일을 다른 곳으로 옮긴 뒤 다시 시도하세요.")
    buried = _buried_in(folder["dir"])
    if buried:
        raise LibraryError(f"이 폴더의 하위 폴더에 번역본이 들어 있어 휴지통으로 보내지 않았습니다({buried}). 책장에는 폴더 바로 아래에 "
                           "있는 번역본만 보입니다. 탐색기에서 그 번역본을 책장 폴더 바로 아래로 옮긴 뒤 다시 시도하세요.")
    for book in folder_books(folder["id"]) if folder["old"] else []:
        if book["old"]:
            remove_book(book)
    if os.path.isdir(folder["dir"]):
        _recycle(folder["dir"])


def _stranger_in(folder: str) -> str:
    """책장 폴더에서 번역본 폴더 밖에 있는 파일 하나 — 없으면 빈 글. Windows가 만드는 파일은 세지 않는다."""
    for base, dirs, names in os.walk(folder):
        dirs[:] = [name for name in dirs if not name.endswith(MOVING_SUFFIX) and not sources.is_result_dir(os.path.join(base, name))]
        for name in names:
            if name.lower() not in _SYSTEM_FILES and not _BROKEN_RECORD.fullmatch(name):
                return os.path.relpath(os.path.join(base, name), folder)
    return ""


def _buried_in(folder: str, is_book: bool = False) -> str:
    """책장 폴더에서 너무 깊이 있어(책이면 그 안에 있어) 책장에 보이지 않는 번역본 하나 — 없으면 빈 글."""
    for base, dirs, _ in os.walk(folder):
        results = [name for name in dirs if sources.is_result_dir(os.path.join(base, name))]
        if results and (is_book or base != folder):
            return os.path.relpath(os.path.join(base, results[0]), folder)
    return ""


def _recycle(path: str):
    try:
        done = windows.recycle(path)
    except OSError:
        raise LibraryError("휴지통으로 보내지 못했습니다. 다른 프로그램에서 그 폴더의 파일을 열어 두었는지 확인하세요.") from None
    if not done:
        raise LibraryError("책장에서 빼지 않았습니다.")


# ── 책 넣기 · 옮기기 · 빼기 ──

def add_books(found: List[sources.Source], folder: Optional[dict] = None) -> dict:
    """찾은 원고마다 책장에 책을 만든다 — folder를 주면 그 폴더에, 아니면 그 작품의 다른 권이 든 폴더에(_shelf_for).

    원고는 옮기거나 복사하지 않는다. {"added": 새 책들, "already": 이미 책장에 있던 책들, "linked": 원고를 잃었던 책 가운데
    이 폴더가 그 원고라서 다시 연결한 책들, "resumed": 원고 옆에 있던 예전 방식의 번역본을 책장으로 가져와 이어 하게 된
    책들, "failed": [{"title", "message"}], "left_out": 새로 넣은 책의 하위 폴더나 책들을 묶은 폴더에 있어 넣지 않은 그림 [{"title", "pages"}]}."""
    result = {"added": [], "already": [], "linked": [], "resumed": [], "failed": [], "left_out": []}
    with _arranging:
        linked = _link_lost([normalize(source.path) for source in found if not source.problem])
        by_source = {_key(book["input_dir"]): book for book in list_books() if book["input_dir"]}
        shelved, arriving = {}, {}  # 작품 이름 → 그 권들의 [(작품이 놓인 폴더, 번호, 책장 폴더 — 폴더 밖이면 빈 글)], 작품 → 지금 넣을 번호들
        for book in by_source.values() if folder is None else ():
            _note_volume(shelved, book)
        for source in found if folder is None else ():
            work, _, volume = sources.work_of(normalize(source.path))
            arriving.setdefault(work, set()).add(volume)
        started = time.time()
        for at, source in enumerate(found):
            path = normalize(source.path)
            try:
                if source.problem:
                    raise LibraryError(source.problem)
                known = by_source.get(_key(path))
                if known is not None:
                    result["linked" if known["id"] in linked else "already"].append(known)
                    continue
                work, work_name, _ = sources.work_of(path)
                homes = _homes_of(work, shelved, arriving[work]) if work and not folder else set()
                name = folder["title"] if folder else _shelf_for(source, work_name, homes)
                kind, book = _add(source, path, name, started - at / 1000)  # 책장은 최근에 연 책부터라, 함께 넣은 책은 앞 권일수록 나중으로
                by_source[_key(path)] = book
                _note_volume(shelved, book)
                result[kind].append(book)
                result["left_out"] += [{"title": name, "pages": pages} for name, pages in source.left_out]
            except LibraryError as error:
                result["failed"].append({"title": source.title, "message": str(error)})
            except OSError:
                result["failed"].append({"title": source.title, "message": "원본을 읽거나 책장에 쓰지 못했습니다."})
    return result


def _link_lost(paths: List[str]) -> Set[str]:
    """원고를 잃은 책 가운데 그 원고가 paths에 있는 책을 다시 연결하고, 연결한 책들의 번호를 준다."""
    books = [book for book in list_books() if book["input_dir"]]
    used = {_key(book["input_dir"]) for book in books}
    lost = [book for book in books if not has_source(book)]
    linked = set()
    for path in paths if lost else []:
        with contextlib.suppress(OSError, LibraryError):
            if _key(path) in used:  # 다른 책의 원고다
                continue
            book = next((book for book in lost if book["id"] not in linked
                         and (sources.is_same_source(book["output_dir"], path) or _looks_moved(book, path))), None)
            if book is not None:
                linked.update(each["id"] for each in link_source(book, path))
    return linked


def _looks_moved(book: dict, path: str) -> bool:
    """아직 번역하지 않아 견줄 그림이 없는 책의 원고가 path로 옮겨진 것인지 — 이름과 놓인 폴더의 이름, 넣을 때 센 쪽 수가
    같은지로 본다. 드라이브를 떼어 둔 책의 원고는 옮겨진 것이 아니다."""
    before, after = (_key(os.sep.join(place.split(os.sep)[-2:])) for place in (book["input_dir"], path))
    return (before == after and sources.is_untouched(book["output_dir"]) and not missing_drive(book)
            and (_read_record(book["output_dir"]) or {}).get("pages") in (None, len(_pages_at(path))))


def refuse_unusable(path: str):
    """책장 안에 있는 폴더는 원고로 쓰지 않는다 — 책장의 폴더를 빼거나 이름을 바꿀 때 원고까지 함께 움직인다. 경로나 그림 이름에
    기록 파일에 적을 수 없는 글자(반쪽만 남은 이모지 등)가 있는 원고도 받지 않는다."""
    if (_key(path) + os.sep).startswith(_key(SHELF_DIR) + os.sep):
        raise LibraryError("책장 폴더 안에 있는 만화는 원본으로 쓸 수 없습니다. 책장 밖으로 옮긴 뒤 다시 시도하세요.")
    try:
        "".join([path, *_pages_at(path)]).encode("utf-8")
    except UnicodeEncodeError:
        raise LibraryError("폴더나 그림 파일의 이름에 깨진 글자가 있습니다. 이름을 바꾼 뒤 다시 시도하세요.") from None


def _note_volume(shelved: Dict[str, List[tuple]], book: dict):
    """책장에 든 책 한 권을 작품 이름별 목록에 적는다 — 이름으로 작품을 알 수 없는 책은 뺀다."""
    work, _, volume = sources.work_of(book["input_dir"])
    if work:
        place, name = work
        shelved.setdefault(name, []).append((place, volume, book["folder"]))


def _homes_of(work: Tuple[str, str], shelved: Dict[str, List[tuple]], arriving: Set[tuple]) -> Set[str]:
    """그 작품의 다른 권들이 든 책장 폴더들(폴더 밖이면 빈 글) — arriving은 지금 넣을 그 작품의 권 번호들.

    같은 곳에 놓인 권이 책장에 없으면 다른 곳에서 넣은 같은 이름의 작품을 본다. 그 권들이 모두 한 폴더에 있고 번호가 겹치지 않을 때만
    따라간다 — 번호가 겹치면 이름만 같은 다른 작품이거나 다른 판일 수 있다."""
    place, name = work
    volumes = shelved.get(name, [])
    here = {folder for at, _, folder in volumes if at == place}
    if here:
        return here
    homes = {folder for _, _, folder in volumes}
    return homes if len(homes) == 1 and "" not in homes and arriving.isdisjoint(volume for _, volume, _ in volumes) else set()


def _shelf_for(source: sources.Source, work_name: str, homes: Set[str]) -> str:
    """새 책을 넣을 책장 폴더의 이름 — 빈 글이면 폴더 밖. work_name은 원고가 놓인 폴더에서 얻은 작품 이름, homes는 그 작품의 다른
    권들이 든 책장 폴더들(폴더 밖이면 빈 글).

    다른 권이 모두 한 폴더에 있으면 거기에 넣는다 — 책장에서 폴더 이름을 바꿨어도 따라간다. 아니면 묶음의 이름이나 원고가 놓인
    폴더와 이름이 같은 책장 폴더에 넣고, 이름이 번호뿐인 책은 작품 이름으로 폴더를 만든다."""
    if len(homes) == 1 and "" not in homes:
        return next(iter(homes))
    if source.folder:
        return cut_name(source.folder)
    beside = unicodedata.normalize("NFC", os.path.basename(sources.container(source.path)))
    if beside and os.path.isdir(os.path.join(SHELF_DIR, beside)) and not sources.is_result_dir(os.path.join(SHELF_DIR, beside)):
        return beside
    return cut_name(work_name) if work_name and not homes else ""


def _add(source: sources.Source, path: str, name: str, opened_at: float) -> Tuple[str, dict]:
    """원고를 책장 폴더 name(빈 글이면 책장 바로 아래)에 넣는다."""
    refuse_unusable(path)
    beside = os.path.join(os.path.dirname(path), os.path.basename(path) + sources.OLD_OUTPUT_SUFFIX)
    record = {**_new_record(path, opened_at), "pages": len(_pages_at(path))}
    owned = any(_key(book["output_dir"]) == _key(beside) for book in old_books())  # 원고 위치를 바꾼 다른 책의 번역본일 수 있다
    if os.path.isfile(os.path.join(beside, META_FILENAME)) and not owned:
        return "resumed", take_result(beside, name, source.title, record)
    return "added", make_book(name, source.title, record)


def make_book(folder: str, title: str, record: dict) -> dict:
    """아직 번역본이 없는 책을 책장에 만든다 — folder는 책장 폴더 이름(빈 글이면 책장 바로 아래)."""
    parent = _folder_dir(folder)
    dest = _vacant(parent, title, _longest_inside(record["input_dir"]))
    _make_dir(dest)
    try:
        _write_record(dest, record)
    except OSError:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return _shelf_book(dest, os.path.basename(parent) if folder else "", record)


def take_result(src: str, folder: str, title: str, record: dict) -> dict:
    """다른 곳에 있던 번역본 폴더를 책장으로 옮겨 책으로 만든다. 같은 드라이브면 이름만 바꾸고, 다른 드라이브면 다 복사해
    파일 수와 크기를 확인한 뒤에 원래 폴더를 지운다. 도중에 꺼져도 번역본은 원래 자리나 책장 가운데 한 곳에 온전히 있다."""
    parent = _folder_dir(folder)
    os.makedirs(parent, exist_ok=True)
    files = files_in(src)
    page = record.get("page") or _old_page(src)
    record = {**record, **({"page": page} if page else {})}
    dest = _vacant(parent, title, _longest_inside(record["input_dir"], files) + len(MOVING_SUFFIX))
    if os.stat(src).st_dev == os.stat(parent).st_dev:
        _write_record(src, record)
        _rename(src, dest)
    else:
        size = sum(files.values())
        if shutil.disk_usage(parent).free < size + _SPARE_BYTES:
            raise LibraryError(f"책장이 있는 드라이브에 공간이 부족합니다. {size // 1024 ** 2 + 200:,}MB가 필요합니다.")
        copy = dest + MOVING_SUFFIX
        shutil.rmtree(copy, ignore_errors=True)
        try:
            shutil.copytree(src, copy)
            if files_in(copy) != files:
                raise OSError("복사한 파일이 원래와 다릅니다.")
            _write_record(copy, record)
            os.rename(copy, dest)
        except OSError:
            shutil.rmtree(copy, ignore_errors=True)
            raise LibraryError("번역본을 책장으로 복사하지 못했습니다. 원래 자리의 번역본은 그대로 있습니다.") from None
        shutil.rmtree(src, ignore_errors=True)
    with contextlib.suppress(OSError):
        os.remove(os.path.join(dest, READING_FILENAME))
    return _shelf_book(dest, os.path.basename(parent) if folder else "", record)


def files_in(folder: str) -> Dict[str, int]:
    """폴더 안 파일마다 크기."""
    return {os.path.relpath(os.path.join(base, name), folder): os.path.getsize(os.path.join(base, name))
            for base, _dirs, names in os.walk(folder) for name in names}


def rename_book(book: dict, name: str) -> dict:
    dest = os.path.join(os.path.dirname(book["output_dir"]), _checked_name(name, "책"))
    with _arranging:
        _rename(book["output_dir"], dest, _longest_inside(book["input_dir"]))
    return get_book(book["id"])


def move_book(book: dict, folder: Optional[dict]) -> dict:
    """번역본을 책장의 다른 폴더로 옮긴다 (folder가 없으면 책장 바로 아래로). 원고는 그대로 둔다."""
    parent = _folder_dir(folder["title"] if folder else "")
    if _key(os.path.dirname(book["output_dir"])) == _key(parent):
        return book
    with _arranging:
        os.makedirs(parent, exist_ok=True)
        _rename(book["output_dir"], _vacant(parent, book["title"], _longest_inside(book["input_dir"], files_in(book["output_dir"]))))
    return get_book(book["id"])


def remove_book(book: dict):
    """번역본을 휴지통으로 보내 책장에서 뺀다. 원고는 그대로 둔다."""
    buried = _buried_in(book["output_dir"], is_book=True)
    if buried:
        raise LibraryError(f"이 책의 폴더 안에 다른 번역본이 들어 있어 휴지통으로 보내지 않았습니다({buried}). 탐색기에서 그 번역본을 "
                           "책장 폴더 바로 아래로 옮긴 뒤 다시 시도하세요.")
    if os.path.isdir(book["output_dir"]):
        _recycle(book["output_dir"])
    if book["old"]:
        forget_old({book["id"]})


def link_source(book: dict, input_dir: str) -> List[dict]:
    """원고의 위치를 다시 정한다. 원고가 같은 폴더에 나란히 있던 다른 책도 원고를 잃었고 새 자리에 이름이 같은 폴더나 압축
    파일이 있으면 함께 연결한다 — 작품 폴더를 통째로 옮긴 것이다. 연결한 책들을 준다 (첫째가 book)."""
    refuse_unusable(input_dir)
    beside = []
    if book["input_dir"]:
        books = [other for other in list_books() if other["input_dir"] and other["id"] != book["id"]]
        used = {_key(input_dir), *(_key(other["input_dir"]) for other in books)}
        beside = [(other, path) for other in books
                  if (path := sources.follow(book["input_dir"], input_dir, other["input_dir"]))
                  and _key(path) not in used and not has_source(other)]
    linked = [_set_source(book, input_dir)]
    for other, path in beside:
        with contextlib.suppress(OSError, LibraryError):
            if page_image_names(path) and not sources.mismatch(other["output_dir"], path):
                linked.append(_set_source(other, path))
    return linked


def _set_source(book: dict, input_dir: str) -> dict:
    if book["old"]:
        with _lock:
            entries = read_old_list(to_edit=True)
            for entry in entries:
                if entry["id"] == book["id"]:
                    entry["input_dir"] = input_dir
            write_old_list(entries)
    else:
        _change_record(book["output_dir"], input_dir=input_dir)
    return {**book, "input_dir": input_dir}


def touch(book_id: str):
    """최근에 연 때를 적는다 — 적지 못해도 순서만 못 남길 뿐이다."""
    book = get_book(book_id)
    if book is None:
        return
    with contextlib.suppress(OSError, LibraryError), _lock:
        if not book["old"]:
            _change_record(book["output_dir"], opened_at=time.time())
            return
        entries = read_old_list(to_edit=True)
        for entry in entries:
            if entry["id"] == book_id:
                entry["opened_at"] = time.time()
        write_old_list(entries)


# ── 예전 방식의 책 ──

def read_old_list(to_edit: bool = False) -> List[dict]:
    """library.json의 책들. to_edit이면 파일이 있는데 읽지 못할 때 LibraryError — 빈 목록으로 여기고 덮어쓰지 않게."""
    try:
        entries = read_json_to_rewrite(LIBRARY_PATH) if to_edit else read_json_patiently(LIBRARY_PATH)
    except ValueError:
        entries = []
    except OSError:
        if to_edit:
            raise LibraryError("책장 기록을 읽지 못해 바꾸지 않았습니다. 잠시 뒤에 다시 시도하세요.") from None
        entries = []
    return valid_entries(entries if isinstance(entries, list) else [])


def valid_entries(entries: list) -> List[dict]:
    """책 목록에서 읽은 것 가운데 책으로 볼 수 있는 것 — 번호와 원고 폴더, 번역본 폴더가 적혀 있어야 한다."""
    return [entry for entry in entries if isinstance(entry, dict)
            and all(isinstance(entry.get(key), str) for key in ("id", "input_dir", "output_dir"))]


def write_old_list(entries: List[dict]):
    with open(LIBRARY_PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=1)
    replace_file(LIBRARY_PATH + ".tmp", LIBRARY_PATH)


def old_books() -> List[dict]:
    """아직 책장으로 옮기지 않은 예전 방식의 책들 — 원고 폴더가 놓인 폴더와 이름이 같은 책장 폴더에 든 것으로 보인다."""
    if not os.path.exists(LIBRARY_PATH):
        return []
    with _lock:
        entries = read_old_list()
    return [{"id": entry["id"], "title": str(entry.get("title") or os.path.basename(entry["input_dir"])),
             "folder": _old_folder(entry),
             "input_dir": entry["input_dir"], "output_dir": entry["output_dir"],
             "added_at": entry.get("added_at") or 0, "opened_at": entry.get("opened_at") or 0,
             "page": entry.get("page") or _old_page(entry["output_dir"]), "old": True} for entry in entries]


def _old_folder(entry: dict) -> str:
    """예전 방식의 책이 옮겨 갈 책장 폴더의 이름 — 폴더에 넣지 않을 책이면 빈 글."""
    name = os.path.basename(entry["folder"] if "folder" in entry else sources.container(normalize(entry["input_dir"])))
    return os.path.basename(_folder_dir(cut_name(name))) if name else ""


def shelf_entries(shelf_dir: str) -> List[dict]:
    """다른 딸깍 폴더의 책장에 든 책들 — 예전 방식의 책 목록(add_old)에 더할 수 있는 꼴로."""
    entries = []
    for path in glob.glob(os.path.join(glob.escape(shelf_dir), "**", BOOK_FILENAME), recursive=True):
        try:
            record = read_json_patiently(path)
        except (OSError, ValueError):
            continue
        if isinstance(record, dict):
            book_dir = os.path.dirname(path)
            folder = os.path.dirname(os.path.relpath(book_dir, shelf_dir))
            entries.append({**record, "title": os.path.basename(book_dir), "folder": folder, "output_dir": book_dir})
    return valid_entries(entries)


def add_old(entries: List[dict]):
    """예전 방식의 책 목록에 책들을 더한다."""
    with _lock:
        write_old_list([*read_old_list(to_edit=True), *entries])


def forget_old(book_ids):
    """예전 방식의 책 목록에서 이 책들을 뺀다."""
    with _lock:
        write_old_list([entry for entry in read_old_list(to_edit=True) if entry["id"] not in book_ids])


def _old_page(output_dir: str) -> Optional[str]:
    """예전 방식의 책이 읽던 쪽."""
    try:
        with open(os.path.join(output_dir, READING_FILENAME), encoding="utf-8") as f:
            return str(json.load(f)["page"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ── 책의 상태 ──

def _pages_at(input_dir: str) -> List[str]:
    """원고의 쪽 그림 이름 (순서 없이) — 원고가 없거나 비었거나 읽을 수 없으면 빈 목록."""
    try:
        return page_image_names(input_dir) if input_dir else []
    except OSError:
        return []


def has_source(book: dict) -> bool:
    return bool(_pages_at(book["input_dir"]))


def missing_drive(book: dict) -> str:
    """원고가 있어야 할 드라이브(또는 공유 폴더)가 지금 없으면 그 이름, 있으면 빈 글 — 외장 드라이브가 빠졌거나 네트워크가 끊겼다."""
    drive = os.path.splitdrive(book["input_dir"])[0]
    return drive if drive and not os.path.exists(drive + os.sep) else ""


def _written_at(path: str) -> int:
    """파일의 수정 시각(1/1000초) — 없으면 0. 살피는 사이에 책을 옮겨 없어질 수 있다."""
    try:
        return os.stat(path).st_mtime_ns // 1_000_000
    except OSError:
        return 0


def lacks_room(book: dict) -> bool:
    """번역본을 저장할 공간이 모자랄 것 같은지 — 아직 완성하지 않은 쪽마다 원고 그림의 두 배를 쓴다고 어림한다."""
    done = set(read_meta(book["output_dir"]).get("pass2_completed_pages") or [])
    try:
        needed = 2 * sum(page_stamp(path)[1] for path in list_page_images(book["input_dir"])
                         if os.path.basename(path) not in done)
        there = book["output_dir"] if os.path.isdir(book["output_dir"]) else os.path.dirname(book["output_dir"])
        return shutil.disk_usage(there).free < needed + _SPARE_BYTES
    except OSError:
        return False


def remember_reading(book: dict, name: str):
    """읽던 쪽을 적는다. 예전 방식의 책은 번역본 폴더가 아직 없으면 적지 않는다."""
    if is_moving(book["id"]):
        return
    if not book["old"]:
        _change_record(book["output_dir"], page=name, opened_at=time.time())
    elif os.path.isdir(book["output_dir"]):
        path = os.path.join(book["output_dir"], READING_FILENAME)
        with _lock:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"page": name}, f, ensure_ascii=False)
            replace_file(path + ".tmp", path)


def _finished_pages(book: dict, meta: dict) -> List[str]:
    """번역본 폴더에 완성해 둔 쪽 — 원고가 없어도 읽을 수 있다."""
    return [name for name in dict.fromkeys(meta.get("pass2_completed_pages") or [])
            if os.path.isfile(os.path.join(book["output_dir"], name))]


def page_names(book: dict) -> List[str]:
    """책의 쪽 이름 — 원고의 그림. 원고를 찾지 못하면 번역본 폴더에 완성해 둔 쪽."""
    return sorted(_pages_at(book["input_dir"]) or _finished_pages(book, read_meta(book["output_dir"])), key=natural_key)


def pages_to_redraw(book: dict) -> List[str]:
    """대사를 고쳤지만 아직 그림에 들어가지 않은 쪽 (원고에 있는 쪽만, 쪽 순서대로) — 번역하지 못한 대사가 남은 쪽은 아직 그리지
    않으므로 뺀다."""
    edited = set(edited_pages.read(book["output_dir"]))
    if edited:
        edited -= {page["name"] for page in book_state(book)["pages"] if not page["typeset"] and not page["translated"]}
    return [name for name in map(os.path.basename, list_page_images(book["input_dir"])) if name in edited] if edited else []


def _state(book: dict, with_pages: bool) -> dict:
    output_dir = book["output_dir"]
    source = _pages_at(book["input_dir"])
    # 쪽 그림을 새로 쓰면 진행 기록도 새로 쓰고, 파일이 생기거나 없어지면 폴더의 시각이 바뀐다
    stamps = [_stamp(os.path.join(output_dir, name))
              for name in ("", META_FILENAME, _JSON_FILENAME, edited_pages.FILENAME, replaced_pages.FILENAME)]
    fingerprint = hashlib.sha1(repr((source, stamps)).encode("utf-8", "surrogatepass")).hexdigest()
    known = _states.get(output_dir)
    if known is None or known[0] != fingerprint or (with_pages and "pages" not in known[1]):
        known = _states[output_dir] = (fingerprint, _compute_state(book, source))
    folder_id, folder_title = _folder_of(book)
    return {**{key: value for key, value in book.items() if key not in ("page", "folder")}, **known[1],
            "folder_id": folder_id, "folder_title": folder_title, "last_read": book["page"],
            "archived": bool(book["input_dir"]) and split_archive(book["input_dir"]) is not None}


def book_state(book: dict) -> dict:
    """책의 지금 상태 — 쪽 목록과 번역·식자 진행, 고친 대사가 아직 그림에 들어가지 않은 쪽."""
    return _state(book, with_pages=True)


def summary(book: dict) -> dict:
    """쪽 목록을 뺀 상태."""
    state = _state(book, with_pages=False)
    state.pop("pages", None)
    return state


def summaries() -> List[dict]:
    """책장 목록 — 최근에 연 책부터, 책마다 쪽 목록을 뺀 상태."""
    with _listing:
        if not _states:
            _states.update(_read_states())
        before = {path: known[0] for path, known in list(_states.items())}  # 도는 사이에 다른 요청이 더하기도 한다
        states = [summary(book) for book in list_books()]
        now = {state["output_dir"]: _states[state["output_dir"]] for state in states if state["output_dir"] in _states}
        if any(before.get(path) != known[0] for path, known in now.items()):
            _save_states(now)
        return states


def _program_stamp() -> int:
    """프로그램 코드가 마지막으로 바뀐 때 — 새 버전을 덮어쓰면 남겨 둔 상태를 쓰지 않게."""
    return max(entry.stat().st_mtime_ns for folder in ("src", "web") for entry in os.scandir(os.path.join(ROOT, folder))
               if entry.name.endswith(".py"))


def _read_states() -> Dict[str, Tuple[str, dict]]:
    try:
        with open(_STATES_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["program"] == _program_stamp():
            return {path: (fingerprint, state) for path, (fingerprint, state) in saved["states"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {}


def _save_states(states: Dict[str, Tuple[str, dict]]):
    slim = {path: (fingerprint, {key: value for key, value in state.items() if key != "pages"})
            for path, (fingerprint, state) in states.items()}
    with contextlib.suppress(OSError):
        with open(_STATES_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"program": _program_stamp(), "states": slim}, f, ensure_ascii=False)
        replace_file(_STATES_PATH + ".tmp", _STATES_PATH)


def _compute_state(book: dict, source: List[str]) -> dict:
    """번역본 폴더의 기록과 원고의 그림 이름(source)으로 계산하는 상태. failed_lines는 요청했지만 번역을 받지 못한 대사
    수다 — 멈춰서 아직 요청하지 않은 대사는 세지 않는다. complete는 모든 쪽을 완성했는지다 — 원고를 찾지 못한 책은 전체 쪽
    수를 알 수 없어 진행 기록을 따른다."""
    output_dir = book["output_dir"]
    meta = read_meta(output_dir)
    typeset = set(meta.get("pass2_completed_pages") or [])
    finished = _finished_pages(book, meta)
    names = sorted(source or finished, key=natural_key)
    json_path = os.path.join(output_dir, _JSON_FILENAME)
    translated_pages, unfinished, failed, lines = set(), set(), {}, 0
    if os.path.exists(json_path):
        try:
            present = set(names)
            for page in load_page_data_json(json_path):
                if page.source_page not in present:  # 원고 폴더에서 빠진 쪽의 번역도 대사집에는 남아 있다
                    continue
                elements = page.text_elements()
                lines += len(elements)
                failed[page.source_page] = sum(e.translation_status == TranslationStatus.FAILED for e in elements)
                (translated_pages if page.is_translated else unfinished).add(page.source_page)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    pages, edited, replaced = [], edited_pages.read(output_dir), replaced_pages.read(output_dir)
    for name in names:
        # 번역하지 못한 대사가 남은 쪽은 그림이 있어도 다른 번역으로 쓴 것이다 (다시 번역하기 전으로 되돌린 쪽)
        written_at = _written_at(os.path.join(output_dir, name)) if name in typeset and name not in unfinished else 0
        # 쪽 그림 버전은 수정 시각(1/1000초) — 같은 초에 다시 써도 주소가 바뀌어 화면이 옛 그림을 붙들지 않는다
        pages.append({"name": name, "typeset": written_at > 0, "translated": name in translated_pages,
                      "failed_lines": failed.get(name, 0),
                      "replaced": name in replaced,  # 다시 번역하기 전의 대사로 되돌릴 수 있는지
                      "version": written_at,
                      # 이 그림에 아직 들어가지 않은 고침을 저장한 시각 (초, 없으면 0) — 번역하지 못한 대사를 직접 채운 쪽은 첫
                      # 그림을 아직 만들지 않았다
                      "edited_at": edited.get(name, 0) / 1e9 if written_at or name in translated_pages else 0})
    typeset_count = sum(p["typeset"] for p in pages)
    if not source:
        status = "missing"
    elif not meta and not os.path.exists(json_path):
        status = "new"
    elif typeset_count == len(names):
        status = "done"
    elif any(failed.values()):
        status = "needs_retry"
    else:
        status = "partial"
    return {
        "status": status,
        "page_count": len(names),
        "typeset_count": typeset_count,
        "complete": typeset_count == len(names) if source else bool(finished) and meta.get("pass2_complete") is True,
        "translated_count": len(translated_pages),
        "line_count": lines,
        "failed_lines": sum(failed.values()),
        "edited_count": sum(p["edited_at"] > 0 for p in pages),
        # 완성해 두었는데 원고 폴더에서 그림이 빠져 화면에 보이지 않는 쪽 수
        "absent_count": len(set(finished) - set(names)),
        "pages": pages,
        "cover": next((p["name"] for p in pages if p["typeset"]), names[0] if names else None),
        # 표지로 쓰는 쪽의 그림 버전 — 그 쪽을 다시 쓰면 책장의 표지도 새 그림으로 바뀐다 (아직 쓴 쪽이 없으면 0)
        "cover_version": next((p["version"] for p in pages if p["typeset"]), 0),
    }
