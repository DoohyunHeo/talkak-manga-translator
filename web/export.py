"""번역본 내보내기 — 완성한 쪽의 그림만 CBZ나 ZIP 파일로 묶는다.

파일을 만들어 두지 않고 쪽을 읽는 대로 묶어 조각조각 내주므로, 큰 책도 바로 받기 시작하고 디스크를 더 쓰지 않는다. 번역본
폴더의 기록 파일은 넣지 않는다.
"""
import io
import os
import zipfile
from typing import Iterator, List, NamedTuple

from src.page_source import EXPORTED_MARK
from src.utils import natural_key

FORMATS = ("cbz", "zip")


class Volume(NamedTuple):
    """묶을 책 한 권 — 파일이나 폴더로 쓸 이름과, 완성한 쪽 그림의 경로들(쪽 순서대로)."""
    title: str
    pages: List[str]


class _Outlet:
    """ZipFile이 쓴 것을 모아 두었다가 덜어 가게 하는 파일. ZipFile은 항목을 다 쓴 뒤에 그 머리글로 돌아가 크기를 고쳐 적는데,
    덜어 간 뒤로는 돌아갈 수 없다 — returns가 거짓이면 처음부터 돌아가지 못하는 파일로 알려 크기를 뒤에 적게 한다."""

    def __init__(self, returns: bool):
        self._returns, self._kept, self._taken = returns, io.BytesIO(), 0

    def write(self, data) -> int:
        return self._kept.write(data)

    def tell(self) -> int:
        return self._taken + self._kept.tell()

    def seek(self, position: int):
        if not self._returns:
            raise io.UnsupportedOperation
        self._kept.seek(position - self._taken)

    def flush(self):
        pass

    def take(self) -> bytes:
        data = self._kept.getvalue()
        self._taken, self._kept = self._taken + len(data), io.BytesIO()
        return data


def one_book(volume: Volume) -> Iterator[bytes]:
    """책 한 권을 묶은 파일 — CBZ와 ZIP은 확장자만 다르다."""
    yield from _bundle(_numbered(volume.pages))


def several_books(volumes: List[Volume], file_format: str) -> Iterator[bytes]:
    """여러 권을 묶은 ZIP — cbz면 권마다 CBZ 파일로, zip이면 권마다 폴더로 넣는다."""
    volumes = _distinct(volumes)
    if file_format == "zip":
        yield from _bundle([(f"{volume.title}/{name}", path) for volume in volumes for name, path in _numbered(volume.pages)])
        return
    outlet = _Outlet(returns=False)
    with zipfile.ZipFile(outlet, "w") as bundle:
        bundle.comment = EXPORTED_MARK
        for volume in volumes:
            entry = zipfile.ZipInfo.from_file(volume.pages[0], f"{volume.title}.cbz", strict_timestamps=False)
            entry.file_size = sum(os.path.getsize(path) + 1024 for path in volume.pages)  # 4GB를 넘을지 미리 알린다
            with bundle.open(entry, "w") as inner:
                for piece in one_book(volume):
                    inner.write(piece)
                    yield outlet.take()
    yield outlet.take()


def _bundle(files) -> Iterator[bytes]:
    """(묶음 안 이름, 그림 경로)들을 묶는다 — 그림은 이미 압축된 것이라 다시 압축하지 않는다."""
    outlet = _Outlet(returns=True)
    with zipfile.ZipFile(outlet, "w", zipfile.ZIP_STORED) as bundle:
        bundle.comment = EXPORTED_MARK
        for name, path in files:
            entry = zipfile.ZipInfo.from_file(path, name, strict_timestamps=False)
            with open(path, "rb") as f:
                bundle.writestr(entry, f.read())
            yield outlet.take()
    yield outlet.take()


def _numbered(paths: List[str]):
    """쪽마다 (묶음 안 이름, 경로) — 이름을 글자 순으로만 놓는 뷰어에서 쪽 순서가 바뀔 이름이면 번호를 매긴 이름으로 바꾼다."""
    names = [os.path.basename(path) for path in paths]
    if sorted(names, key=str.lower) != sorted(names, key=natural_key):
        width = max(3, len(str(len(names))))
        names = [f"{number:0{width}}{os.path.splitext(name)[1]}" for number, name in enumerate(names, start=1)]
    return zip(names, paths)


def _distinct(volumes: List[Volume]) -> List[Volume]:
    """이름이 같은 책이 있으면 나중 것에 번호를 붙인다."""
    used, distinct = set(), []
    for volume in volumes:
        title, serial = volume.title, 2
        while title.lower() in used:
            title, serial = f"{volume.title} ({serial})", serial + 1
        used.add(title.lower())
        distinct.append(volume._replace(title=title))
    return distinct
