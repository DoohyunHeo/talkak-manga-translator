"""원고의 쪽 그림 — 폴더나 압축 파일(zip · cbz)에 든 그림의 이름을 세고 내용을 읽는다.

원고의 자리는 폴더 경로이거나, 압축 파일이면 '<압축 파일>' 또는 '<압축 파일>\\<안쪽 폴더>'다. 쪽 하나의 경로는 어느 쪽이든
거기에 그림 이름을 붙인 것이라, 부르는 쪽은 둘을 가리지 않고 쓴다. 압축은 어디에도 풀어 두지 않고 쪽마다 그때그때 읽는다.

압축 파일 안의 이름은 파일을 만든 사람이 아무렇게나 적을 수 있다. 번역본은 쪽 이름 그대로 저장하므로, 밖을 가리키는 이름은
버리고 Windows에서 파일 이름으로 쓸 수 없는 글자는 바꿔 둔다.
"""
import contextlib
import functools
import io
import os
import re
import struct
import zipfile
import zlib
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

PAGE_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
ARCHIVE_EXTENSIONS = (".zip", ".cbz")
PACKED_EXTENSIONS = (".rar", ".cbr", ".7z", ".cb7")  # 압축을 풀어야 쓸 수 있는 것
EXPORTED_MARK = b"TALKAK"  # 내보낸 번역본의 표시 — 압축 파일의 설명 글로 적는다 (web/export.py)
FORBIDDEN_NAME_CHARS = '<>:"/\\|?*'
RESERVED_NAME = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)
_MOST_ENTRIES = 50_000
_LARGEST_LISTING = 16 * 1024 * 1024  # 압축 파일의 차례 — 파일 하나에 100바이트쯤이다
_LARGEST_PAGE = 256 * 1024 * 1024
_ENCRYPTED, _UTF8_NAME = 0x1, 0x800
_HALF_WIDTH_KANA = re.compile("[\uff61-\uff9f]")
_UNPACK = "압축을 풀어 폴더로 넣어 주세요."


class ArchiveError(OSError):
    """압축 파일을 원고로 쓸 수 없다 — 글은 화면에 그대로 보인다."""


class _Page(NamedTuple):
    name: str
    written: str  # 압축 파일에 적힌 이름
    at: int  # 압축 파일의 차례에서 몇 번째인지
    size: int
    checksum: int


class PageFolder(NamedTuple):
    """압축 파일 안에서 그림이 바로 든 폴더 하나 — path는 압축 파일 안의 경로(맨 위면 빈 글)."""
    path: str
    pages: Dict[str, _Page]


def is_page_image(name: str) -> bool:
    """쪽으로 칠 그림 파일의 이름인지 — '.'으로 시작하는 숨김 파일(맥이 압축에 끼워 넣는 '._001.jpg' 등)은 뺀다."""
    return not name.startswith(".") and name.lower().endswith(PAGE_IMAGE_EXTENSIONS)


def is_archive(name: str) -> bool:
    return name.lower().endswith(ARCHIVE_EXTENSIONS)


def split_archive(path: str) -> Optional[Tuple[str, str]]:
    """원고나 쪽의 경로를 (압축 파일, 그 안의 경로)로 — 압축 파일을 지나지 않으면 None. 그 자리에 파일이 있는지는 보지 않는다."""
    if not any(extension in path.lower() for extension in ARCHIVE_EXTENSIONS):
        return None
    parts = os.path.normpath(path).split(os.sep)
    for count in range(1, len(parts) + 1):
        archive = os.sep.join(parts[:count])
        if is_archive(archive) and not os.path.isdir(archive):
            return archive, os.sep.join(parts[count:])
    return None


# ── 압축 파일의 차례 ──

class _Reader(io.FileIO):
    """한 번에 읽는 양을 막는 파일 — 차례의 크기를 터무니없이 적은 압축 파일이 메모리를 다 쓰지 않게."""

    def read(self, size=-1):
        if size > _LARGEST_LISTING:
            raise ArchiveError("압축 파일 안에 파일이 너무 많습니다. 만화 압축 파일이 맞는지 확인하세요.")
        return super().read(size)


@contextlib.contextmanager
def _opened(archive: str):
    """압축 파일을 연다 — zip이 아니거나 상했으면 ArchiveError, 파일이 없거나 열 수 없으면 그 밖의 OSError."""
    with _Reader(archive) as raw:
        try:
            with zipfile.ZipFile(raw) as file:
                yield file
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError, ValueError, OverflowError, struct.error):
            raise ArchiveError(f"압축 파일을 열지 못했습니다. 손상됐거나 ZIP 형식이 아닙니다. {_UNPACK}") from None


def archive_folders(archive: str) -> Dict[str, PageFolder]:
    """압축 파일 안에서 그림이 바로 든 폴더들 — 대소문자를 가리지 않은 경로로 찾는다. 원고로 쓸 수 없는 파일이면 ArchiveError."""
    stat = os.stat(archive)
    return _folders(archive, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=4096)  # 책장의 책보다 적으면 목록을 볼 때마다 모두 다시 읽는다
def _folders(archive: str, _modified: int, _size: int) -> Dict[str, PageFolder]:
    with _opened(archive) as file:
        entries, mark = file.infolist(), file.comment
        if len(entries) > _MOST_ENTRIES:
            raise ArchiveError("압축 파일 안에 파일이 너무 많습니다. 만화 압축 파일이 맞는지 확인하세요.")
        names = _names(entries)
    if mark == EXPORTED_MARK:
        raise ArchiveError("딸깍에서 내보낸 번역본입니다. 원본을 넣어 주세요.")
    folders: Dict[str, PageFolder] = {}
    for at, (entry, name) in enumerate(zip(entries, names)):
        parts = _safe_parts(name)
        if not parts or not is_page_image(parts[-1]):
            continue
        _check_page(entry)
        inner = os.sep.join(parts[:-1])
        pages = folders.setdefault(os.path.normcase(inner), PageFolder(inner, {})).pages
        page, (stem, extension), serial = parts[-1], os.path.splitext(parts[-1]), 2
        # 같은 이름이 또 나오면 나중 것이 고쳐 넣은 것이고, 대소문자 등만 다른 이름이면 다른 쪽이다
        while (known := pages.get(os.path.normcase(page))) and known.written != name:
            page, serial = f"{stem} ({serial}){extension}", serial + 1
        pages[os.path.normcase(page)] = _Page(page, name, at, entry.file_size, entry.CRC)
    if not folders and any(name.lower().endswith(ARCHIVE_EXTENSIONS + PACKED_EXTENSIONS) for name in names):
        raise ArchiveError("압축 파일 안에 압축 파일이 들어 있습니다. 바깥 압축을 풀어 나온 것을 넣어 주세요.")
    return folders


def _names(entries: List[zipfile.ZipInfo]) -> List[str]:
    """항목들에 적힌 이름. 이름의 글자 방식을 적지 않은 압축은 일본어나 한국어 Windows에서 만든 것이 많아, 그 글자로 읽히는지
    파일 전체로 가려 읽는다. 한국어 이름을 일본어로 읽으면 반각 가타카나가 나온다."""
    raw = {at: entry.orig_filename.encode("cp437") for at, entry in enumerate(entries)
           if not entry.flag_bits & _UTF8_NAME and entry.filename == zipfile.ZipInfo(entry.orig_filename).filename}
    names = [entry.filename for entry in entries]
    for encoding, unlikely in (("utf-8", None), ("cp932", _HALF_WIDTH_KANA), ("cp949", None), ("cp932", None)):
        try:
            read = {at: name.decode(encoding) for at, name in raw.items()}
        except UnicodeDecodeError:
            continue
        if not (unlikely and any(map(unlikely.search, read.values()))):
            return [read.get(at, name) for at, name in enumerate(names)]
    return names


def _safe_parts(name: str) -> List[str]:
    """압축 파일에 적힌 이름을 폴더들과 파일 이름으로 — 폴더이거나 밖을 가리키면 빈 목록."""
    parts = re.split(r"[\\/]", name.split("\0")[0])
    if not parts[-1] or any(part.strip() in (".", "..") for part in parts):
        return []
    safe = [re.sub(f"[{re.escape(FORBIDDEN_NAME_CHARS)}\x00-\x1f]", "_", part).rstrip(". ") or "_" for part in parts if part]
    return [f"_{part}" if RESERVED_NAME.fullmatch(part) else part for part in safe]


def _check_page(entry: zipfile.ZipInfo):
    if entry.flag_bits & _ENCRYPTED:
        raise ArchiveError(f"암호가 걸린 압축 파일입니다. {_UNPACK}")
    if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ArchiveError(f"딸깍에서 읽을 수 없는 방식으로 압축한 파일입니다. {_UNPACK}")
    if entry.file_size > _LARGEST_PAGE:
        raise ArchiveError(f"그림 파일 하나가 {_LARGEST_PAGE // 1024 ** 2}MB를 넘습니다. 만화 압축 파일이 맞는지 확인하세요.")


def _find(archive: str, path: str) -> _Page:
    """압축 파일 안의 쪽 — 없으면 FileNotFoundError."""
    inner, name = os.path.split(path)
    folder = archive_folders(archive).get(os.path.normcase(inner))
    page = folder.pages.get(os.path.normcase(name)) if folder else None
    if page is None:
        raise FileNotFoundError(f"압축 파일에 없는 쪽입니다: {path}")
    return page


# ── 쪽 ──

def page_image_names(folder: str) -> List[str]:
    """원고에서 쪽으로 칠 그림 파일의 이름 — 순서는 정하지 않는다. 하위 폴더와 그림이 아닌 파일은 뺀다. 원고를 열 수 없으면
    OSError."""
    inside = split_archive(folder)
    if inside is None:
        with os.scandir(folder) as entries:
            return [entry.name for entry in entries if is_page_image(entry.name) and entry.is_file()]
    archive, inner = inside
    found = archive_folders(archive).get(os.path.normcase(inner))
    if found is None:
        raise FileNotFoundError(f"압축 파일에 그림이 든 폴더가 없습니다: {folder}")
    return [page.name for page in found.pages.values()]


def read_page(path: str) -> bytes:
    """쪽 그림 파일의 내용. 압축 파일에서 그 쪽만 상했으면 빈 내용이다 — 열리지 않는 그림 파일과 똑같이 다루게."""
    inside = split_archive(path)
    if inside is None:
        with open(path, "rb") as f:
            return f.read()
    page = _find(*inside)
    with _opened(inside[0]) as file:
        return _read(file, page)


def read_pages(folder: str, names: Iterable[str]) -> Iterator[Tuple[str, bytes]]:
    """원고의 쪽들을 차례로 (이름, 내용)으로 — 압축 파일을 쪽마다 다시 열지 않는다."""
    inside = split_archive(folder)
    if inside is None:
        for name in names:
            yield name, read_page(os.path.join(folder, name))
        return
    with _opened(inside[0]) as file:
        for name in names:
            yield name, _read(file, _find(inside[0], os.path.join(inside[1], name)))


def _read(file: zipfile.ZipFile, page: _Page) -> bytes:
    entry = file.infolist()[page.at] if page.at < len(file.infolist()) else None
    if entry is None or (entry.file_size, entry.CRC) != (page.size, page.checksum):
        raise FileNotFoundError(f"읽는 사이에 압축 파일이 바뀌었습니다: {file.filename}")
    try:
        with file.open(entry) as f:
            return b"".join(iter(lambda: f.read(1024 * 1024), b""))
    except (zipfile.BadZipFile, zlib.error, EOFError, ValueError, RuntimeError):  # 그 쪽의 머리글이 상하면 이름이나 압축 방식도 못 읽는다
        return b""


def page_stamp(path: str) -> Tuple[int, int]:
    """쪽 그림이 바뀌었는지 볼 때 쓰는 (수정 시각, 크기) — 압축 파일에 든 쪽이면 압축 파일의 수정 시각. 없으면 OSError."""
    inside = split_archive(path)
    stat = os.stat(inside[0] if inside else path)
    return stat.st_mtime_ns, _find(*inside).size if inside else stat.st_size
