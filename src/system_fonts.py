"""Windows에 설치된 한글 글꼴 — 글꼴 폴더에 넣지 않아도 고를 수 있게 찾아 준다.

글꼴은 파일 이름으로 가리킨다. 글꼴 폴더에 같은 이름의 파일이 있으면 그 파일이 먼저다. 설치된 글꼴 가운데 한글을 그릴 수
있는 것만 내놓는다(OS/2 표의 한국어 코드 페이지 표시로 본다 — 글자표를 다 읽지 않아 빠르다). 글꼴 묶음(.ttc)은 첫 글꼴만 쓴다.
Windows가 아니면 설치된 글꼴은 없는 것으로 친다.
"""
import logging
import os
import sys
from typing import Dict, List, Optional

from src.font_extensions import FONT_EXTENSIONS

logger = logging.getLogger(__name__)
# 글꼴 파일의 만든 날짜가 이상하다는 경고는 글꼴마다 나와 실행 창을 덮는다 — 그리는 데는 상관없어 끈다
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)

_KOREAN_CODE_PAGES = (1 << 19) | (1 << 21)   # OS/2 ulCodePageRange1의 완성형·조합형
_KOREAN_LANGUAGE = 0x412                     # 이름표의 Windows 한국어
_NAME_FULL, _NAME_FAMILY = 4, 1
_FACES: Dict[tuple, Optional[str]] = {}      # (경로, 크기, 수정 시각) → 화면에 보일 이름 (한글 글꼴이 아니면 None)
# 글씨체 칸의 글꼴 파일이 없을 때 대신 쓸 설치 글꼴 (앞에서부터 있는 것)
_FALLBACKS = {
    "narration": ("batang.ttc", "malgun.ttf"),
    "pop": ("malgunbd.ttf", "malgun.ttf"),
    "angry": ("malgunbd.ttf", "malgun.ttf"),
    "round": ("malgunbd.ttf", "malgun.ttf"),
    "brush": ("malgunbd.ttf", "malgun.ttf"),
}
_FALLBACK_DEFAULT = ("malgun.ttf", "gulim.ttc", "batang.ttc")


def _folders() -> List[str]:
    if sys.platform != "win32":
        return []
    folders = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        folders.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    return [folder for folder in folders if os.path.isdir(folder)]


def _read_label(path: str) -> Optional[str]:
    """한글을 그릴 수 있는 글꼴이면 화면에 보일 이름(한국어 이름이 있으면 그 이름), 아니면 None."""
    from fontTools.ttLib import TTFont
    try:
        with TTFont(path, lazy=True, fontNumber=0) as font:
            os2 = font["OS/2"] if "OS/2" in font else None
            if os2 is None or not (getattr(os2, "ulCodePageRange1", 0) & _KOREAN_CODE_PAGES):
                return None
            names = {}
            for record in font["name"].names:
                if record.nameID in (_NAME_FULL, _NAME_FAMILY):
                    try:
                        text = record.toUnicode().strip()
                    except UnicodeDecodeError:
                        continue
                    if text:
                        korean = record.platformID == 3 and record.langID == _KOREAN_LANGUAGE
                        names.setdefault((record.nameID, korean), text)
            for key in ((_NAME_FULL, True), (_NAME_FAMILY, True), (_NAME_FULL, False), (_NAME_FAMILY, False)):
                if key in names:
                    return names[key]
            return os.path.basename(path)
    except Exception as exc:  # noqa: BLE001 — 못 읽는 글꼴은 목록에서 뺀다
        logger.debug("설치된 글꼴을 읽지 못함 %s: %s", path, exc)
        return None


def _label(path: str) -> Optional[str]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.path.normcase(path), stat.st_size, stat.st_mtime_ns)
    if key not in _FACES:
        _FACES[key] = _read_label(path)
    return _FACES[key]


def installed() -> Dict[str, dict]:
    """설치된 한글 글꼴 {파일 이름: {"path": 경로, "label": 화면에 보일 이름}} — 파일 이름 순."""
    found: Dict[str, dict] = {}
    for folder in _folders():
        try:
            names = sorted(os.listdir(folder), key=str.casefold)
        except OSError:
            continue
        for name in names:
            if not name.lower().endswith(FONT_EXTENSIONS) or name in found:
                continue
            path = os.path.join(folder, name)
            label = _label(path)
            if label:
                found[name] = {"path": path, "label": label}
    return found


def resolve(font_dir: str, name: str) -> str:
    """글꼴 파일 이름 → 경로. 글꼴 폴더의 파일이 먼저고, 없으면 설치된 글꼴, 그것도 없으면 글꼴 폴더 안의 경로 그대로."""
    path = os.path.join(font_dir, name)
    if os.path.isfile(path) or not name or os.path.basename(name) != name:
        return path
    for folder in _folders():
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            return candidate
    return path


def fallback(style: str) -> Optional[str]:
    """그 글씨체 칸에 대신 쓸 설치 글꼴의 경로 (없으면 None)."""
    for name in _FALLBACKS.get(style, ()) + _FALLBACK_DEFAULT:
        for folder in _folders():
            path = os.path.join(folder, name)
            if os.path.isfile(path) and _label(path):
                return path
    return None
