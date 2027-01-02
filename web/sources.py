"""원고 — 고른 폴더나 압축 파일(zip · cbz)에서 책 찾기, 끌어다 놓은 것의 위치 찾기, 다시 연결할 것이 같은 원고인지 보기.

압축 파일은 그 안의 폴더들이 압축 파일의 자리에 풀려 있는 것처럼 본다. 원고는 읽기만 한다. 여기서는 어떤 파일도 만들거나
고치지 않는다.
"""
import json
import os
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

from src.checkpoint import META_FILENAME, fingerprint
from src.page_source import (
    ARCHIVE_EXTENSIONS, PACKED_EXTENSIONS, ArchiveError, archive_folders, is_archive, is_page_image, page_image_names,
    read_pages, split_archive,
)
from src.utils import natural_key
from web import windows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK_FILENAME = "book.json"  # 책장에 든 번역본 폴더의 표시이자 책 정보 (web/library.py)
OLD_OUTPUT_SUFFIX = "_번역"  # 예전 방식의 결과 폴더 이름 — 원고 폴더 옆 '<원고 폴더 이름>_번역'
_DEEPEST, _MOST_DIRS = 6, 5000  # 그림을 찾아 내려가는 깊이와 살펴보는 폴더 수의 한도
_TIME_SLACK_MS = 2  # 브라우저와 파일 시스템이 수정 시각을 끊는 자리가 달라 생기는 차이
_DOCUMENTS, _OTHER_IMAGES = (".pdf", ".epub"), (".avif", ".heic", ".heif", ".jxl")
_NEEDS_PAGES = "PDF와 EPUB은 바로 넣을 수 없습니다. 쪽을 그림 파일(jpg, png)로 저장한 뒤 넣어 주세요."
_NEEDS_CONVERTING = "AVIF, HEIC, JXL 그림은 읽을 수 없습니다. JPG나 PNG로 바꾼 뒤 넣어 주세요."
NEEDS_UNPACKING = "RAR과 7Z는 바로 넣을 수 없습니다. 압축을 풀어 폴더로 넣어 주세요. ZIP과 CBZ는 바로 넣을 수 있습니다."


class TooManyFolders(Exception):
    """하위 폴더가 너무 많아 책을 찾다가 그만두었다."""


class Source(NamedTuple):
    """책 한 권의 원고 — folder는 넣을 책장 폴더의 이름(고른 것이 곧 책이면 빈 글). problem이 있으면 그 까닭으로 넣을 수 없는
    것이다. left_out은 책 폴더의 하위 폴더나 책들을 묶은 폴더에 있어 어느 책에도 들지 않는 그림의 (폴더 이름, 그림 수)들."""
    folder: str
    title: str
    path: str
    problem: str = ""
    left_out: Tuple[Tuple[str, int], ...] = ()


class _Image(NamedTuple):
    """그림 하나 — 폴더에 든 것은 경로(path)를, 압축 파일에 든 것은 거기 적힌 CRC-32(crc)를 가진다."""
    size: int
    path: str = ""
    crc: Optional[int] = None

    @property
    def content(self) -> Tuple[int, int]:
        """내용이 같은 그림끼리 같은 값 — 폴더의 그림은 이때 읽는다."""
        if self.crc is not None:
            return self.size, self.crc
        crc = 0
        with open(self.path, "rb") as file:
            while chunk := file.read(1 << 20):
                crc = zlib.crc32(chunk, crc)
        return self.size, crc


@dataclass
class _Dir:
    name: str
    path: str
    images: List[_Image] = field(default_factory=list)  # 바로 든 그림들
    children: List["_Dir"] = field(default_factory=list)  # 그림이 나오는 하위 폴더와 압축 파일만
    problem: str = ""
    packed: bool = False  # 압축 파일인지

    @property
    def pages(self) -> int:
        """바로 든 그림 수."""
        return len(self.images)

    @property
    def most_below(self) -> float:
        """가장 큰 하위 폴더의 그림 수. 압축 파일은 절반으로 친다 — 책 폴더에 그 책을 묶은 것이나 부록을 함께 두기도 한다."""
        return max((max(child.pages, child.most_below) / (2 if child.packed else 1) for child in self.children), default=0)

    @property
    def is_book(self) -> bool:
        """그림이 바로 든 폴더가 책 한 권이다. 바로 든 그림보다 많은 그림이 든 하위 폴더가 있으면 표지만 따로 둔 묶음으로 본다."""
        return self.pages > 0 and self.pages >= self.most_below

    @property
    def pages_in_folders(self) -> int:
        """이 폴더와 그 하위 폴더의 그림 수 — 압축 파일은 풀어 둔 폴더와 같은 것일 때가 많아 세지 않는다."""
        return self.pages + sum(child.pages_in_folders for child in self.children if not child.packed)

    def images_below(self) -> List[_Image]:
        """이 폴더와 그 하위 폴더의 그림들 — pages_in_folders처럼 안에 든 압축 파일은 뺀다."""
        return sum((child.images_below() for child in self.children if not child.packed), list(self.images))

    def has_same_images(self, other: "_Dir") -> bool:
        """같은 책을 풀어 두거나 묶은 것인지 — 든 그림의 내용이 모두 같다. 이름은 보지 않는다 — 압축을 풀면서 깨지기도 하고, 쪽 번호만
        적은 이름은 다른 책끼리도 같다. 그림은 크기가 모두 같을 때만 읽으며, 읽지 못하면 다른 책으로 본다."""
        mine, others = self.images_below(), other.images_below()
        if sorted(image.size for image in mine) != sorted(image.size for image in others):
            return False
        try:
            left = Counter(image.content for image in others)
            for image in mine:
                content = image.content
                if not left[content]:
                    return False
                left[content] -= 1
        except OSError:
            return False
        return True

    def source(self, folder: str, title: str) -> Source:
        """이 폴더나 압축 파일을 책 한 권으로."""
        left = ((child.name, child.pages_in_folders) for child in self.children if not child.packed)
        return Source(folder, title, self.path, self.problem, tuple(each for each in left if each[1]))


def is_result_dir(folder: str) -> bool:
    """번역본이 든 폴더인지 — 원고로 받지 않는다."""
    return any(os.path.isfile(os.path.join(folder, name)) for name in (BOOK_FILENAME, META_FILENAME))


def container(input_dir: str) -> str:
    """원고가 놓인 폴더 — 압축 파일 안의 원고면 그 압축 파일이 놓인 폴더."""
    inside = split_archive(input_dir)
    return os.path.dirname(inside[0] if inside else input_dir)


_NUMBER = r"\d+(?:[.\-~]\d+)*"
_NO_LETTER = r"(?![^\W\d_])"
# 권·화 번호임이 분명한 부분 — '1권', '제3화', '第01巻', 'Vol.3', 'c012'
_VOLUME = re.compile(
    rf"(?:第|(?<![^\W\d_])제)?\s*{_NUMBER}\s*(?:권|화|장|편|부|회|호|집|巻|卷|話|章|編|部|回|号|集|冊){_NO_LETTER}"
    rf"|(?<![A-Za-z])(?:(?:volume|vol|chapter|chap|ch|episode|ep|part|book|season|시즌)[\W_]*|[vcse]){_NUMBER}{_NO_LETTER}", re.IGNORECASE)
_LAST_NUMBER = re.compile(rf"(?:^|(?<=[\W_])){_NUMBER}(?=[\W_]*$)")  # 단위 없이 이름 끝에 띄어 적은 번호 — '작품 03'
_FINISHED = re.compile(r"(?:완결?|完結?)[\W_]*$")
_TAG = re.compile(r"\([^()]*\)|\[[^\[\]]*\]|（[^（）]*）|【[^【】]*】")  # 작가 · 판본 등을 괄호로 묶은 것


def _around_volume(name: str) -> Optional[Tuple[str, str, bool, Tuple[int, ...]]]:
    """이름을 (권·화 번호 앞의 글, 뒤의 글, 번호임이 분명한지, 번호)로 나눈다 — 번호가 없으면 None. 번호가 여럿이면 마지막 것. 괄호로 묶은
    글만 있으면 빈 글로 본다."""
    plain = _FINISHED.sub("", _TAG.sub(lambda tag: " " * len(tag[0]), name))
    marked = list(_VOLUME.finditer(plain))
    number = marked[-1] if marked else _LAST_NUMBER.search(plain)
    if number is None:
        return None
    before = name[:number.start()].strip(" -_.,") if re.search(r"[^\W_]", plain[:number.start()]) else ""
    after = plain[number.end():].strip() if re.search(r"[^\W_]", plain[number.end():]) else ""
    return before, after, bool(marked) or number[0].startswith("0"), tuple(map(int, re.findall(r"\d+", number[0])))


def work_of(input_dir: str) -> Tuple[Optional[Tuple[str, str]], str, Tuple[int, ...]]:
    """원고의 작품 — (같은 작품의 권끼리 같은 값, 원고가 놓인 폴더에서 얻은 작품 이름, 권·화 번호). 같은 작품의 권끼리 같은 값은
    (작품이 놓인 폴더, 작품 이름)이다.

    '작품 1권'은 번호 앞의 글이 작품이고, 번호뿐인 '1권'은 그것이 놓인 폴더가 작품이다. 작품 이름은 폴더에서 얻었을 때만 준다. 이름만
    보고 작품을 알 수 없으면(번호가 없거나 번호로 시작하는 '1권 부제', 바탕 화면에 바로 둔 '1권') (None, 빈 글, 빈 번호)."""
    inside = split_archive(input_dir)
    place = inside[0] if inside else input_dir
    name, from_folder, volume = _composed(_stem(place) if inside else os.path.basename(place)), False, ()
    while True:
        before, after, sure, number = _around_volume(name) or ("", name, False, ())
        if before:
            work, volume = before, number + volume
        elif after or from_folder and not sure:
            work = name if from_folder else ""
        else:  # 번호뿐인 이름
            place = os.path.dirname(place)
            name, from_folder, volume = _composed(os.path.basename(place)), True, number + volume
            if name and not _holds_anything(place):
                continue
            work = ""
        if not work:
            return None, "", ()
        same = " ".join(re.sub(r"[\W_]+", " ", work).split()).casefold() or work
        return (os.path.normcase(os.path.dirname(place)), same), (work if sure else name) if from_folder else "", volume


def _composed(name: str) -> str:
    """맥에서 만들어 자모가 풀린 한글 이름을 붙인 꼴로."""
    return unicodedata.normalize("NFC", name)


def _holds_anything(folder: str) -> bool:
    """작품과 상관없이 무엇이든 두는 곳인지 — 사용자 폴더와 그 바로 아래, 바탕 화면 · 다운로드 · 문서 폴더."""
    home, key = os.path.normcase(os.path.expanduser("~")), os.path.normcase(folder)
    return key == home or os.path.dirname(key) == home or key in map(os.path.normcase, windows.personal_folders())


def follow(before: str, after: str, other: str) -> str:
    """원고가 before에서 after로 옮겨졌을 때 그 옆에 있던 다른 책의 원고 other가 있을 자리 — 옆에 있던 것이 아니면 빈 글.
    같은 폴더, 같은 압축 파일, 압축 파일들이 놓인 같은 폴더 순서로 본다."""
    for place in (os.path.dirname, _archive_or_container, container):
        if os.path.normcase(place(other)) == os.path.normcase(place(before)):
            return os.path.normpath(os.path.join(place(after), os.path.relpath(other, place(other))))
    return ""


def _archive_or_container(input_dir: str) -> str:
    inside = split_archive(input_dir)
    return inside[0] if inside else os.path.dirname(input_dir)


def page_folders(picked: str) -> List[str]:
    """고른 것에서 그림이 바로 든 곳들 — 폴더면 그 폴더, 압축 파일이면 그 안의 폴더들. 쓸 수 없는 압축 파일이면 ArchiveError."""
    if os.path.isdir(picked):
        return [picked] if page_image_names(picked) else []
    if not is_archive(picked):
        raise ArchiveError(NEEDS_UNPACKING)
    return [os.path.join(picked, folder.path) if folder.path else picked for folder in archive_folders(picked).values()]


def find_books(picked: str, one_folder: bool = False) -> List[Source]:
    """고른 폴더나 압축 파일이 가리키는 책들. 그림이 바로 들었으면 그 한 권이고, 아니면 그림이 나오는 곳까지 내려가 찾은 폴더와
    압축 파일마다 한 권이다.

    책 폴더를 묶은 폴더의 이름이 책장 폴더의 이름이 된다. 하위 묶음의 이름에 모두 숫자가 들어 있으면(1권, 2권…) 한 작품을 나눈
    것으로 보고 위 폴더 하나에 모으며, 책 이름에 그 묶음의 이름을 붙인다. one_folder면 늘 그렇게 모은다."""
    budget = [_MOST_DIRS]
    if os.path.isfile(picked):
        found = _look_in_archive(picked, budget)
    else:
        found = _look(_Dir(os.path.basename(picked), picked), _DEEPEST, budget)
    if found.is_book or found.problem:
        return [found.source("", found.name)]
    return _books_below(found, found.name, one_folder)


def _look(folder: _Dir, depth: int, budget: List[int]) -> _Dir:
    """폴더와 그 아래의 그림 수를 센다 — 번역본 폴더와 이 프로그램 폴더, 바로 가기로 이어진 폴더에는 들어가지 않는다. 같은
    자리에 압축을 풀어 둔 폴더가 있는 압축 파일은 뺀다 (_is_unpacked)."""
    _spend(budget)
    below, archives, documents, unreadable = [], [], [], False
    try:
        with os.scandir(folder.path) as entries:
            for entry in entries:
                if entry.is_dir():
                    if not entry.is_symlink() and not entry.is_junction():
                        below.append(_Dir(entry.name, entry.path))
                elif is_page_image(entry.name):
                    folder.images.append(_Image(entry.stat(follow_symlinks=False).st_size, entry.path))
                elif is_packed(entry.name):
                    archives.append(entry.path)
                elif entry.name.lower().endswith(_DOCUMENTS):
                    documents.append(_Dir(entry.name, entry.path, problem=_NEEDS_PAGES))
                elif entry.name.lower().endswith(_OTHER_IMAGES):
                    unreadable = True
    except OSError:  # 열 수 없는 폴더(드라이브 맨 위의 시스템 폴더 등)
        return folder
    if depth:
        for child in below:
            if (child.name.endswith(OLD_OUTPUT_SUFFIX) or is_result_dir(child.path)
                    or os.path.normcase(child.path) == os.path.normcase(ROOT)):
                continue
            _look(child, depth - 1, budget)
            if child.pages or child.children or child.problem:
                folder.children.append(child)
        unpacked = {os.path.normcase(child.name): child for child in folder.children if child.pages or child.most_below}
        for path in archives:
            child = _look_in_archive(path, budget)
            if not _is_unpacked(child, _stem(path), unpacked):
                folder.children.append(child)
    folder.children += documents
    if unreadable and not folder.pages and not folder.children:
        folder.problem = _NEEDS_CONVERTING
    return folder


def _is_unpacked(archive: _Dir, name: str, beside: Dict[str, _Dir]) -> bool:
    """이름이 name인 압축 파일을 풀어 둔 폴더가 옆(beside)에 있는지 — 이름이 같은 폴더에 같은 그림이 들었거나, 압축 파일 안의 폴더마다
    그런 폴더가 있다. 이름만 같고 그림이 다르면 다른 책이다. 쓸 수 없는 압축 파일은 이름만 본다."""
    def unpacked(name: str, part: _Dir) -> bool:
        folder = beside.get(os.path.normcase(name))
        return folder is not None and (bool(part.problem) or folder.has_same_images(part))

    if archive.problem or unpacked(name, archive):
        return unpacked(name, archive)
    inside = [(os.path.basename(archive.path), archive)] if archive.pages else [(each.name, each) for each in archive.children]
    return all(unpacked(*each) for each in inside)


def _spend(budget: List[int], count: int = 1):
    budget[0] -= count
    if budget[0] < 0:
        raise TooManyFolders


def _look_in_archive(path: str, budget: List[int]) -> _Dir:
    """압축 파일 안의 폴더들. 맨 위에 폴더 하나만 들어 있으면 그 폴더가 압축 파일의 이름으로 풀려 있는 것으로 본다."""
    try:
        if not is_archive(path):
            raise ArchiveError(NEEDS_UNPACKING)
        found = archive_folders(path)
    except ArchiveError as error:
        return _Dir(os.path.basename(path), path, problem=str(error), packed=True)
    except OSError:
        return _Dir(os.path.basename(path), path, problem="압축 파일을 열지 못했습니다. 다른 프로그램에서 쓰고 있는지 확인하세요.",
                    packed=True)
    _spend(budget, 1 + len(found))
    top, placed = _Dir(_stem(path), path), {}
    for folder in found.values():
        place, names = top, folder.path.split(os.sep) if folder.path else []
        if len(names) > _DEEPEST:
            continue
        for name in names:
            below = _Dir(name, os.path.join(place.path, name))
            if placed.setdefault(os.path.normcase(below.path), below) is below:
                place.children.append(below)
            place = placed[os.path.normcase(below.path)]
        place.images = [_Image(page.size, crc=page.checksum) for page in folder.pages.values()]
    while not top.pages and len(top.children) == 1:
        top = replace(top.children[0], name=top.name)
    return replace(top, packed=True)


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _books_below(parent: _Dir, folder: str, one_folder: bool, prefix: str = "") -> List[Source]:
    """묶음 폴더(parent) 아래의 책들. 묶음 폴더에 바로 든 그림이 책마다 표지 한 장씩보다 많으면 첫 책의 left_out에 적는다."""
    books = []
    groups = [child for child in parent.children if not child.is_book and not child.problem and child.most_below]
    together = one_folder or all(re.search(r"\d", child.name) for child in groups)
    for child in sorted(parent.children, key=lambda child: natural_key(child.name)):
        if child.is_book or child.problem:
            books.append(child.source(folder, prefix + child.name))
        elif together:
            books += _books_below(child, folder, True, f"{prefix}{child.name} ")
        else:
            books += _books_below(child, child.name, False)
    if books and parent.pages > len(books):
        books[0] = books[0]._replace(left_out=((parent.name, parent.pages), *books[0].left_out))
    return books


def is_packed(name: str) -> bool:
    """압축 파일의 이름인지 — 맥이 끼워 넣는 '._' 파일은 뺀다."""
    return not os.path.basename(name).startswith("._") and name.lower().endswith(ARCHIVE_EXTENSIONS + PACKED_EXTENSIONS)


# ── 끌어다 놓은 것 ──

def locate(items: List[dict], places: List[str]) -> List[Optional[str]]:
    """끌어다 놓은 폴더와 압축 파일마다 이 컴퓨터에서의 위치 — 찾지 못하면 None.

    브라우저는 놓은 것의 위치를 알려 주지 않으므로 {"name": 이름, "files": [[폴더 안 경로, 크기, 수정 시각(ms)], …]}만 받는다
    (압축 파일이면 files는 그 파일 하나이고 경로는 빈 글이다). 끌어온 것은 탐색기에 고른 채로 남아 있으니 그것을 먼저 보고,
    다음에 places(전에 원고를 넣은 상위 폴더)의 바로 아래를 본다. 그림과 압축 파일이 하나도 빠짐없이 같을 때만 그것으로 정한다
    — 이름만 같은 다른 폴더를 넣지 않게."""
    selected = windows.explorer_selection()
    located = []
    for item in items:
        name = os.path.normcase(item["name"])
        near = [path for path in selected if os.path.normcase(os.path.basename(path)) == name]
        near += [os.path.join(place, item["name"]) for place in places]
        files = {path: (size, modified) for path, size, modified in item["files"]}
        located.append(next((path for path in near if _holds(path, files)), None))
    return located


def _holds(place: str, files: dict) -> bool:
    """place(폴더나 압축 파일)의 그림과 압축 파일이 files와 모두 같은지 — 이름과 크기, 수정 시각을 견준다."""
    if os.path.isfile(place):
        return files.keys() == {""} and _same_file(place, files[""])
    found = 0
    for base, _dirs, names in os.walk(place):
        for name in names:
            if not is_page_image(name) and not is_packed(name):
                continue
            path = os.path.join(base, name)
            if not _same_file(path, files.get(os.path.relpath(path, place).replace(os.sep, "/"))):
                return False
            found += 1
    return found > 0 and found == len(files)


def _same_file(path: str, expected: Optional[tuple]) -> bool:
    try:
        stat = os.stat(path)
    except OSError:
        return False
    return (expected is not None and stat.st_size == expected[0]
            and abs(stat.st_mtime_ns // 1_000_000 - expected[1]) <= _TIME_SLACK_MS)


# ── 다시 연결할 원고 ──

def read_meta(output_dir: str) -> dict:
    """번역본 폴더의 진행 기록 — 없거나 읽지 못하면 빈 dict."""
    try:
        with open(os.path.join(output_dir, META_FILENAME), encoding="utf-8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        return {}


def _translated_from(output_dir: str) -> Tuple[Set[str], Dict[str, str]]:
    """번역본의 (원고에 있어야 하는 쪽 이름, 쪽마다 번역할 때의 그림 내용 지문)."""
    meta = read_meta(output_dir)
    recorded = meta.get("page_fingerprints") or {}
    pages = {*(meta.get("pass1_completed_pages") or []), *(meta.get("pass2_completed_pages") or [])}
    if not meta.get("pass1_complete"):  # 번역하다 멈춘 책은 아직 번역하지 않은 쪽도 있어야 한다
        pages.update(recorded)
    return pages, recorded


def is_untouched(output_dir: str) -> bool:
    """아직 한 쪽도 번역하지 않은 책인지."""
    return not os.path.isfile(os.path.join(output_dir, META_FILENAME))


def is_same_source(output_dir: str, folder: str) -> bool:
    """folder가 이 번역본의 원고인지 — 번역한 쪽마다 파일 이름과 그림 내용이 같아야 한다. 견줄 기록이 없으면 False."""
    pages, recorded = _translated_from(output_dir)
    return (bool(pages) and pages <= recorded.keys() and pages <= set(page_image_names(folder))
            and all(fingerprint(data) == recorded[name] for name, data in read_pages(folder, pages)))


def choose(output_dir: str, before: str, folders: List[str]) -> str:
    """한 압축 파일 안의 folders 가운데 이 번역본의 원고 — 정하지 못하면 빈 글. 전의 원고(before)와 압축 파일 안의 경로나 이름이
    같은 것을 먼저 보고, 다르면 번역한 쪽이 모두 같은 것을 찾는다. 견줄 기록이 없는데 여럿이 들어맞으면 정할 수 없다."""
    if len(folders) == 1:
        return folders[0]
    _, inner = split_archive(before) or ("", "")
    name = os.path.normcase(os.path.basename(before))
    alike = ([folder for folder in folders if inner and os.path.normcase(split_archive(folder)[1]) == os.path.normcase(inner)]
             or [folder for folder in folders if os.path.normcase(os.path.basename(folder)) == name])
    same_place = alike[0] if len(alike) == 1 else ""
    if same_place and not mismatch(output_dir, same_place):
        return same_place
    pages, recorded = _translated_from(output_dir)
    if pages and pages <= recorded.keys():
        return next((folder for folder in folders if is_same_source(output_dir, folder)), same_place)
    fitting = [folder for folder in folders if not mismatch(output_dir, folder)]
    return fitting[0] if len(fitting) == 1 else same_place


def mismatch(output_dir: str, folder: str) -> str:
    """folder가 이 번역본의 원고와 어디가 다른지 — 다르지 않으면 빈 글. 지문을 적지 않던 때의 번역본은 이름만 견준다."""
    pages, recorded = _translated_from(output_dir)
    present = set(page_image_names(folder))
    missing = pages - present
    changed = {name for name, data in read_pages(folder, pages & present & recorded.keys()) if fingerprint(data) != recorded[name]}
    if not missing and not changed:
        return ""
    if missing and {recorded.get(name) for name in missing} <= {
            fingerprint(data) for _, data in read_pages(folder, present - pages)}:
        return f"그림은 같지만 파일 이름이 바뀌었습니다. 번역할 때의 이름({_names(missing)})으로 되돌린 뒤 다시 지정하세요."
    if missing == pages:
        return f"이 책의 원본이 아닌 것 같습니다. 번역한 {len(pages)}쪽과 이름이 같은 그림이 하나도 없습니다."
    problems = []
    if missing:
        problems.append(f"{len(pages)}쪽 가운데 {len(missing)}쪽이 없습니다({_names(missing)}).")
    if changed:
        problems.append(f"{len(pages)}쪽 가운데 {len(changed)}쪽은 그림이 다릅니다({_names(changed)}).")
    return "고른 원본에는 " + " ".join(problems)


def _names(names) -> str:
    ordered = sorted(names, key=natural_key)
    return ", ".join(ordered[:3]) + (" 등" if len(ordered) > 3 else "")
