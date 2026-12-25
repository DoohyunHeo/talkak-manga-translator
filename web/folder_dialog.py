"""폴더 고르기 창 — Windows의 기본 창을 ctypes로 바로 부른다(따로 설치할 것이 없다). 다른 환경에서는 tkinter를 쓴다.

창은 부를 때마다 새 스레드에서 연다 — 서버가 돌려쓰는 스레드의 COM 상태와 섞이지 않게.
"""
import ctypes
import logging
import os
import sys
import threading
import uuid
from ctypes import c_void_p, wintypes
from typing import List

logger = logging.getLogger(__name__)

_CLSID_FILE_OPEN_DIALOG = "DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"
_IID_FILE_OPEN_DIALOG = "D57C7288-D4AD-4768-BE02-9D969532D960"
_IID_SHELL_ITEM = "43826D1E-E718-42EE-BC55-A1E261C37BFE"
# 함수표에서의 자리
_RELEASE = 2
_SHOW, _SET_OPTIONS, _GET_OPTIONS, _SET_FOLDER, _SET_TITLE, _GET_RESULTS = 3, 9, 10, 12, 17, 27  # IFileOpenDialog
_GET_COUNT, _GET_ITEM_AT = 7, 8  # IShellItemArray
_GET_DISPLAY_NAME = 5  # IShellItem
_NO_CHANGE_DIR, _PICK_FOLDERS, _REAL_PATHS_ONLY, _SEVERAL = 0x8, 0x20, 0x40, 0x200
_FILE_SYSTEM_PATH = 0x80058000
_APARTMENT_THREADED, _IN_PROCESS = 2, 1
_CANCELLED = 0x800704C7
_TOPMOST, _TOOL_WINDOW, _POPUP = 0x8, 0x80, 0x80000000


class DialogUnavailable(RuntimeError):
    """이 환경에서는 폴더 고르기 창을 열 수 없다."""


def pick(title: str, initial: str = "", several: bool = False) -> List[str]:
    """고른 폴더들의 전체 경로 — 취소하면 빈 목록. initial은 처음 보일 폴더(없는 폴더면 사용자 폴더)."""
    initial = os.path.abspath(initial) if initial and os.path.isdir(initial) else os.path.expanduser("~")
    show = _pick_windows if sys.platform == "win32" else _pick_tkinter
    result = {}

    def run():
        try:
            result["paths"] = show(title, initial, several)
        except Exception as error:  # noqa: BLE001 — 부른 스레드에서 한 가지 오류로 알린다
            result["error"] = error

    thread = threading.Thread(target=run, daemon=True, name="folder-dialog")
    thread.start()
    thread.join()
    if "error" in result:
        logger.warning("폴더 고르기 창을 열지 못했습니다: %s", result["error"])
        raise DialogUnavailable from result["error"]
    return [os.path.normpath(path) for path in result["paths"]]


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


def _guid(text):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _method(obj, index, result, *types):
    """COM 객체의 index번째 함수."""
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, c_void_p, *types)(table[index])


def _call(obj, index, *args, types=()):
    """COM 함수를 부른다 — 실패하면 OSError."""
    _method(obj, index, ctypes.HRESULT, *types)(obj, *args)


def _release(*objects):
    for obj in objects:
        if obj:
            _method(obj, _RELEASE, ctypes.c_ulong)(obj)


def _pick_windows(title, initial, several):
    ole32 = ctypes.OleDLL("ole32")
    ole32.CoInitializeEx(None, _APARTMENT_THREADED)
    try:
        return _show_windows(ole32, title, initial, several)
    finally:
        ctypes.WinDLL("ole32").CoUninitialize()  # 돌려주는 값이 없어 OleDLL로 부르지 않는다


def _show_windows(ole32, title, initial, several):
    dialog, start, picked = c_void_p(), c_void_p(), c_void_p()
    owner = _topmost_owner()
    try:
        ole32.CoCreateInstance(_guid(_CLSID_FILE_OPEN_DIALOG), None, _IN_PROCESS, _guid(_IID_FILE_OPEN_DIALOG),
                               ctypes.byref(dialog))
        options = wintypes.DWORD()
        _call(dialog, _GET_OPTIONS, ctypes.byref(options), types=(c_void_p,))
        flags = options.value | _NO_CHANGE_DIR | _PICK_FOLDERS | _REAL_PATHS_ONLY | (_SEVERAL if several else 0)
        _call(dialog, _SET_OPTIONS, flags, types=(wintypes.DWORD,))
        _call(dialog, _SET_TITLE, title, types=(wintypes.LPCWSTR,))
        try:
            ctypes.OleDLL("shell32").SHCreateItemFromParsingName(wintypes.LPCWSTR(initial), None, _guid(_IID_SHELL_ITEM),
                                                                 ctypes.byref(start))
            _call(dialog, _SET_FOLDER, start, types=(c_void_p,))
        except OSError:  # 처음 보일 폴더를 못 열어도 고르기는 된다
            pass
        try:
            _call(dialog, _SHOW, owner, types=(wintypes.HWND,))
        except OSError as error:
            if error.winerror & 0xFFFFFFFF == _CANCELLED:
                return []
            raise
        _call(dialog, _GET_RESULTS, ctypes.byref(picked), types=(c_void_p,))
        return _paths(picked)
    finally:
        _release(picked, start, dialog)
        if owner:
            ctypes.WinDLL("user32").DestroyWindow(wintypes.HWND(owner))


def _topmost_owner():
    """폴더 창의 주인이 될 안 보이는 창 — 항상 위에 두어 폴더 창이 브라우저 뒤에 숨지 않게 한다."""
    create = ctypes.WinDLL("user32").CreateWindowExW
    create.restype = wintypes.HWND
    return create(_TOPMOST | _TOOL_WINDOW, "STATIC", None, _POPUP, 0, 0, 0, 0, None, None, None, None)


def _paths(picked):
    """고른 항목들(IShellItemArray)의 전체 경로."""
    free = ctypes.WinDLL("ole32").CoTaskMemFree
    count = wintypes.DWORD()
    _call(picked, _GET_COUNT, ctypes.byref(count), types=(c_void_p,))
    paths = []
    for index in range(count.value):
        item, name = c_void_p(), c_void_p()
        try:
            _call(picked, _GET_ITEM_AT, index, ctypes.byref(item), types=(wintypes.DWORD, c_void_p))
            _call(item, _GET_DISPLAY_NAME, _FILE_SYSTEM_PATH, ctypes.byref(name), types=(ctypes.c_uint, c_void_p))
            paths.append(ctypes.wstring_at(name.value))
        finally:
            free(name)
            _release(item)
    return paths
