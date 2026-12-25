"""폴더 고르기 창 — Windows의 기본 창을 ctypes로 바로 부른다(따로 설치할 것이 없다). 다른 환경에서는 tkinter를 쓴다."""
import ctypes
import logging
import os
import sys
from ctypes import c_void_p, wintypes
from typing import List

from web import windows

logger = logging.getLogger(__name__)

_CLSID_FILE_OPEN_DIALOG = "DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"
_IID_FILE_OPEN_DIALOG = "D57C7288-D4AD-4768-BE02-9D969532D960"
_IID_SHELL_ITEM = "43826D1E-E718-42EE-BC55-A1E261C37BFE"
# 함수표에서의 자리
_SHOW, _SET_OPTIONS, _GET_OPTIONS, _SET_FOLDER, _SET_TITLE, _GET_RESULTS = 3, 9, 10, 12, 17, 27  # IFileOpenDialog
_NO_CHANGE_DIR, _PICK_FOLDERS, _REAL_PATHS_ONLY, _SEVERAL = 0x8, 0x20, 0x40, 0x200
_CANCELLED = 0x800704C7


class DialogUnavailable(RuntimeError):
    """이 환경에서는 폴더 고르기 창을 열 수 없다."""


def pick(title: str, initial: str = "", several: bool = False) -> List[str]:
    """고른 폴더들의 전체 경로 — 취소하면 빈 목록. initial은 처음 보일 폴더(없는 폴더면 사용자 폴더)."""
    initial = os.path.abspath(initial) if initial and os.path.isdir(initial) else os.path.expanduser("~")
    show = _pick_windows if sys.platform == "win32" else _pick_tkinter
    try:
        paths = windows.on_new_thread(lambda: show(title, initial, several))
    except Exception as error:  # noqa: BLE001 — 부른 쪽에는 한 가지 오류로 알린다
        logger.warning("폴더 고르기 창을 열지 못했습니다: %s", error)
        raise DialogUnavailable from error
    return [os.path.normpath(path) for path in paths]


def _pick_tkinter(title, initial, several):
    """tkinter 창 — 한 번에 하나만 고를 수 있다."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title=title, initialdir=initial)
    finally:
        root.destroy()
    return [folder] if folder else []


def _pick_windows(title, initial, several):
    dialog, start, picked = c_void_p(), c_void_p(), c_void_p()
    with windows.com(), windows.topmost_owner() as owner:
        try:
            dialog = windows.create(_CLSID_FILE_OPEN_DIALOG, _IID_FILE_OPEN_DIALOG)
            options = wintypes.DWORD()
            windows.call(dialog, _GET_OPTIONS, ctypes.byref(options), types=(c_void_p,))
            flags = options.value | _NO_CHANGE_DIR | _PICK_FOLDERS | _REAL_PATHS_ONLY | (_SEVERAL if several else 0)
            windows.call(dialog, _SET_OPTIONS, flags, types=(wintypes.DWORD,))
            windows.call(dialog, _SET_TITLE, title, types=(wintypes.LPCWSTR,))
            try:
                ctypes.OleDLL("shell32").SHCreateItemFromParsingName(
                    wintypes.LPCWSTR(initial), None, windows.guid(_IID_SHELL_ITEM), ctypes.byref(start))
                windows.call(dialog, _SET_FOLDER, start, types=(c_void_p,))
            except OSError:  # 처음 보일 폴더를 못 열어도 고르기는 된다
                pass
            try:
                windows.call(dialog, _SHOW, owner, types=(wintypes.HWND,))
            except OSError as error:
                if error.winerror & 0xFFFFFFFF == _CANCELLED:
                    return []
                raise
            windows.call(dialog, _GET_RESULTS, ctypes.byref(picked), types=(c_void_p,))
            return windows.item_paths(picked)
        finally:
            windows.release(picked, start, dialog)
