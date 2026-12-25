"""원고 폴더 — 고른 폴더에서 책 찾기, 끌어다 놓은 폴더의 위치 찾기, 다시 연결할 폴더가 같은 원고인지 보기.

원고는 읽기만 한다. 여기서는 어떤 파일도 만들거나 고치지 않는다.
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

from src.checkpoint import META_FILENAME, file_fingerprint
from src.utils import PAGE_IMAGE_EXTENSIONS, natural_key, page_image_names
from web import windows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK_FILENAME = "book.json"  # 책장에 든 번역본 폴더의 표시이자 책 정보 (web/library.py)
OLD_OUTPUT_SUFFIX = "_번역"  # 예전 방식의 결과 폴더 이름 — 원고 폴더 옆 '<원고 폴더 이름>_번역'
_DEEPEST, _MOST_DIRS = 6, 5000  # 그림을 찾아 내려가는 깊이와 살펴보는 폴더 수의 한도
_TIME_SLACK_MS = 2  # 브라우저와 파일 시스템이 수정 시각을 끊는 자리가 달라 생기는 차이


class TooManyFolders(Exception):
    """하위 폴더가 너무 많아 책을 찾다가 그만두었다."""


class Source(NamedTuple):
    """책 한 권의 원고 — folder는 넣을 책장 폴더의 이름(고른 폴더가 곧 책이면 빈 글)."""
    folder: str
    title: str
    path: str


@dataclass
class _Dir:
    name: str
    path: str
    pages: int = 0
    children: List["_Dir"] = field(default_factory=list)  # 그림이 나오는 하위 폴더만

    @property
    def most_below(self) -> int:
        return max((max(child.pages, child.most_below) for child in self.children), default=0)

    @property
    def is_book(self) -> bool:
        """그림이 바로 든 폴더가 책 한 권이다. 바로 든 그림보다 많은 그림이 든 하위 폴더가 있으면 표지만 따로 둔 묶음으로 본다."""
        return self.pages > 0 and self.pages >= self.most_below


def is_result_dir(folder: str) -> bool:
    """번역본이 든 폴더인지 — 원고로 받지 않는다."""
    return any(os.path.isfile(os.path.join(folder, name)) for name in (BOOK_FILENAME, META_FILENAME))


def find_books(picked: str, one_folder: bool = False) -> List[Source]:
    """고른 폴더가 가리키는 책들. 그림이 든 폴더면 그 한 권이고, 아니면 그림이 나오는 곳까지 내려가 찾은 폴더마다 한 권이다.

    책 폴더를 묶은 폴더의 이름이 책장 폴더의 이름이 된다. 하위 묶음의 이름에 모두 숫자가 들어 있으면(1권, 2권…) 한 작품을 나눈
    것으로 보고 위 폴더 하나에 모으며, 책 이름에 그 묶음의 이름을 붙인다. one_folder면 늘 그렇게 모은다."""
    budget = [_MOST_DIRS]
    found = _look(_Dir(os.path.basename(picked), picked), _DEEPEST, budget)
    if found.is_book:
        return [Source("", found.name, found.path)]
    return list(_books_below(found, found.name, one_folder))


def _look(folder: _Dir, depth: int, budget: List[int]) -> _Dir:
    """폴더와 그 아래의 그림 수를 센다 — 번역본 폴더와 이 프로그램 폴더, 바로 가기로 이어진 폴더에는 들어가지 않는다."""
    budget[0] -= 1
    if budget[0] < 0:
        raise TooManyFolders
    below = []
    try:
        with os.scandir(folder.path) as entries:
            for entry in entries:
                if entry.is_dir():
                    if not entry.is_symlink() and not entry.is_junction():
                        below.append(_Dir(entry.name, entry.path))
                elif _is_page(entry.name):
                    folder.pages += 1
    except OSError:  # 열 수 없는 폴더(드라이브 맨 위의 시스템 폴더 등)
        return folder
    if depth:
        for child in below:
            if (child.name.endswith(OLD_OUTPUT_SUFFIX) or is_result_dir(child.path)
                    or os.path.normcase(child.path) == os.path.normcase(ROOT)):
                continue
            _look(child, depth - 1, budget)
            if child.pages or child.children:
                folder.children.append(child)
    return folder


def _books_below(parent: _Dir, folder: str, one_folder: bool, prefix: str = ""):
    together = one_folder or all(re.search(r"\d", child.name) for child in parent.children if not child.is_book)
    for child in sorted(parent.children, key=lambda child: natural_key(child.name)):
        if child.is_book:
            yield Source(folder, prefix + child.name, child.path)
        elif together:
            yield from _books_below(child, folder, True, f"{prefix}{child.name} ")
        else:
            yield from _books_below(child, child.name, False)


def _is_page(name: str) -> bool:
    return not name.startswith(".") and name.lower().endswith(PAGE_IMAGE_EXTENSIONS)


# ── 끌어다 놓은 폴더 ──

def locate(items: List[dict], places: List[str]) -> List[Optional[str]]:
    """끌어다 놓은 폴더마다 이 컴퓨터에서의 위치 — 찾지 못하면 None.

    브라우저는 놓은 폴더의 위치를 알려 주지 않으므로 {"name": 폴더 이름, "files": [[폴더 안 경로, 크기, 수정 시각(ms)], …]}만
    받는다. 끌어온 폴더는 탐색기에 고른 채로 남아 있으니 그 폴더를 먼저 보고, 다음에 places(전에 원고를 넣은 상위 폴더)의 바로
    아래를 본다. 그림 파일이 하나도 빠짐없이 같을 때만 그 폴더로 정한다 — 이름만 같은 다른 폴더를 넣지 않게."""
    selected = windows.explorer_selection()
    located = []
    for item in items:
        name = os.path.normcase(item["name"])
        near = [path for path in selected if os.path.normcase(os.path.basename(path)) == name]
        near += [os.path.join(place, item["name"]) for place in places]
        files = {path: (size, modified) for path, size, modified in item["files"]}
        located.append(next((path for path in near if _holds(path, files)), None))
    return located


def _holds(folder: str, files: dict) -> bool:
    """folder의 그림 파일이 files와 모두 같은지 — 이름과 크기, 수정 시각을 견준다."""
    found = 0
    for base, _dirs, names in os.walk(folder):
        for name in names:
            if not _is_page(name):
                continue
            path = os.path.join(base, name)
            expected = files.get(os.path.relpath(path, folder).replace(os.sep, "/"))
            if expected is None:
                return False
            try:
                stat = os.stat(path)
            except OSError:
                return False
            if stat.st_size != expected[0] or abs(stat.st_mtime_ns // 1_000_000 - expected[1]) > _TIME_SLACK_MS:
                return False
            found += 1
    return found > 0 and found == len(files)


# ── 다시 연결할 폴더 ──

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


def is_same_source(output_dir: str, folder: str) -> bool:
    """folder가 이 번역본의 원고인지 — 번역한 쪽마다 파일 이름과 그림 내용이 같아야 한다. 견줄 기록이 없으면 False."""
    pages, recorded = _translated_from(output_dir)
    return (bool(pages) and pages <= recorded.keys() and pages <= set(page_image_names(folder))
            and all(file_fingerprint(os.path.join(folder, name)) == recorded[name] for name in pages))


def mismatch(output_dir: str, folder: str) -> str:
    """folder가 이 번역본의 원고와 어디가 다른지 — 다르지 않으면 빈 글. 지문을 적지 않던 때의 번역본은 이름만 견준다."""
    pages, recorded = _translated_from(output_dir)
    present = set(page_image_names(folder))
    missing = pages - present
    changed = {name for name in pages & present
               if name in recorded and file_fingerprint(os.path.join(folder, name)) != recorded[name]}
    if not missing and not changed:
        return ""
    if missing and {recorded.get(name) for name in missing} <= {
            file_fingerprint(os.path.join(folder, name)) for name in present - pages}:
        return f"그림은 같지만 파일 이름이 바뀌었습니다. 번역할 때의 이름({_names(missing)})으로 되돌린 뒤 다시 지정하세요."
    if missing == pages:
        return f"이 책의 원본이 아닌 것 같습니다. 번역한 {len(pages)}쪽과 이름이 같은 그림이 하나도 없습니다."
    problems = []
    if missing:
        problems.append(f"{len(pages)}쪽 가운데 {len(missing)}쪽이 없습니다({_names(missing)}).")
    if changed:
        problems.append(f"{len(pages)}쪽 가운데 {len(changed)}쪽은 그림이 다릅니다({_names(changed)}).")
    return "이 폴더에는 " + " ".join(problems)


def _names(names) -> str:
    ordered = sorted(names, key=natural_key)
    return ", ".join(ordered[:3]) + (" 등" if len(ordered) > 3 else "")
