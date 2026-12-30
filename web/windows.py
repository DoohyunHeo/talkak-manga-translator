"""Windows 탐색기에 맡기는 일 — 탐색기에서 고른 항목 읽기, 휴지통으로 보내기. 따로 설치할 것이 없게 ctypes로 바로 부른다.

COM은 서버가 돌려쓰는 스레드의 상태와 섞이지 않게 부를 때마다 새 스레드에서 쓴다 (폴더 고르기 창 web/folder_dialog.py도 같다).
"""
import contextlib
import ctypes
import functools
import logging
import os
import sys
import threading
import time
import uuid
from ctypes import c_void_p, wintypes
from typing import List, Tuple

logger = logging.getLogger(__name__)

_RELEASE = 2  # 함수표에서의 자리
_GET_COUNT, _GET_ITEM_AT = 7, 8  # IShellItemArray
_GET_DISPLAY_NAME = 5  # IShellItem
_FILE_SYSTEM_PATH = 0x80058000
_APARTMENT_THREADED, LOCAL_SERVER, IN_PROCESS = 2, 4, 1
_TOPMOST, _TOOL_WINDOW, _POPUP = 0x8, 0x80, 0x80000000
_UNTIL_CHANGED, _SYSTEM_NEEDED = 0x80000000, 0x1  # SetThreadExecutionState


def keep_awake():
    """부른 스레드가 끝날 때까지 컴퓨터가 저절로 절전에 들어가지 않게 한다 — 모니터는 꺼져도 된다."""
    if sys.platform == "win32":
        ctypes.WinDLL("kernel32").SetThreadExecutionState(wintypes.DWORD(_UNTIL_CHANGED | _SYSTEM_NEEDED))


_PERSONAL_FOLDERS = (  # 바탕 화면 · 다운로드 · 문서
    "B4BFCC3A-DB2C-424C-B029-7FE99A87C641", "374DE290-123F-4565-9164-39C4925E467B", "FDD39AD0-238F-46AF-ADB4-6C85480369C7")


@functools.lru_cache(maxsize=1)
def personal_folders() -> Tuple[str, ...]:
    """바탕 화면 · 다운로드 · 문서 폴더의 위치 — 다른 드라이브나 OneDrive로 옮겨 두었으면 그 자리."""
    found = []
    for folder in _PERSONAL_FOLDERS:
        path = c_void_p()
        if ctypes.WinDLL("shell32").SHGetKnownFolderPath(guid(folder), 0, None, ctypes.byref(path)) == 0 and path:
            found.append(ctypes.wstring_at(path))
        ctypes.WinDLL("ole32").CoTaskMemFree(path)
    return tuple(found)


# ── COM 부르기 ──

def guid(text):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _method(obj, index, result, *types):
    """COM 객체의 index번째 함수."""
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, c_void_p, *types)(table[index])


def call(obj, index, *args, types=()):
    """COM 함수를 부른다 — 실패하면 OSError."""
    _method(obj, index, ctypes.HRESULT, *types)(obj, *args)


def release(*objects):
    for obj in objects:
        if obj:
            _method(obj, _RELEASE, ctypes.c_ulong)(obj)


def create(class_id, interface, where=IN_PROCESS):
    obj = c_void_p()
    ctypes.OleDLL("ole32").CoCreateInstance(guid(class_id), None, where, guid(interface), ctypes.byref(obj))
    return obj


@contextlib.contextmanager
def com():
    """이 스레드에서 COM을 쓰는 동안."""
    ctypes.OleDLL("ole32").CoInitializeEx(None, _APARTMENT_THREADED)
    try:
        yield
    finally:
        ctypes.WinDLL("ole32").CoUninitialize()  # 돌려주는 값이 없어 OleDLL로 부르지 않는다


def on_new_thread(work, timeout=None):
    """work를 새 스레드에서 부르고 그 답을 돌려준다 — 오류는 그대로 내고, timeout초 안에 끝나지 않으면 TimeoutError."""
    result = {}

    def run():
        try:
            result["value"] = work()
        except Exception as error:  # noqa: BLE001 — 부른 스레드에서 다시 낸다
            result["error"] = error

    thread = threading.Thread(target=run, daemon=True, name="windows-shell")
    thread.start()
    thread.join(timeout)
    if "error" in result:
        raise result["error"]
    if "value" not in result:
        raise TimeoutError
    return result["value"]


def item_paths(array):
    """항목들(IShellItemArray)의 전체 경로 — 파일이나 폴더가 아닌 항목(내 PC 등)은 뺀다."""
    free = ctypes.WinDLL("ole32").CoTaskMemFree
    count = wintypes.DWORD()
    call(array, _GET_COUNT, ctypes.byref(count), types=(c_void_p,))
    paths = []
    for index in range(count.value):
        item, name = c_void_p(), c_void_p()
        try:
            call(array, _GET_ITEM_AT, index, ctypes.byref(item), types=(wintypes.DWORD, c_void_p))
            call(item, _GET_DISPLAY_NAME, _FILE_SYSTEM_PATH, ctypes.byref(name), types=(ctypes.c_uint, c_void_p))
            paths.append(ctypes.wstring_at(name.value))
        except OSError:
            pass
        finally:
            free(name)
            release(item)
    return paths


@contextlib.contextmanager
def topmost_owner():
    """탐색기가 띄울 창의 주인이 될 안 보이는 창 — 항상 위에 두어 그 창이 브라우저 뒤에 숨지 않게 한다."""
    make = ctypes.WinDLL("user32").CreateWindowExW
    make.restype = wintypes.HWND
    owner = make(_TOPMOST | _TOOL_WINDOW, "STATIC", None, _POPUP, 0, 0, 0, 0, None, None, None, None)
    try:
        yield owner
    finally:
        if owner:
            ctypes.WinDLL("user32").DestroyWindow(wintypes.HWND(owner))


# ── 탐색기에서 고른 항목 ──

_SHELL_WINDOWS, _I_SHELL_WINDOWS = "9BA05972-F6A8-11CF-A442-00A0C90A8F39", "85CB6900-4D95-11CF-960C-0080C7F4EE85"
_I_SERVICE_PROVIDER = "6D5140C1-7436-11CE-8034-00AA006009FA"
_TOP_LEVEL_BROWSER, _I_SHELL_BROWSER = "4C96BE40-915C-11CF-99D3-00AA004AE837", "000214E2-0000-0000-C000-000000000046"
_I_FOLDER_VIEW, _I_SHELL_ITEM_ARRAY = "CDE725B0-CCC9-4519-917E-325D72FAB4CE", "B63EA76D-1F85-456F-A19C-48159EFA858B"
_COUNT, _ITEM, _FIND_WINDOW = 7, 8, 15  # IShellWindows
_QUERY_INTERFACE, _QUERY_SERVICE, _ACTIVE_VIEW, _ITEMS = 0, 3, 15, 8
_SELECTED = 1
_DESKTOP, _NEED_DISPATCH = 8, 1
_INT32 = 3  # Variant의 종류
_EXPLORER_WAIT_SEC = 5


class _Variant(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_ushort), ("reserved", ctypes.c_ushort * 3), ("value", ctypes.c_longlong),
                ("more", ctypes.c_longlong)]


def explorer_selection() -> List[str]:
    """열려 있는 탐색기 창과 탭, 바탕 화면에서 고른 항목들의 전체 경로 — 읽지 못하면 빈 목록."""
    if sys.platform != "win32":
        return []
    try:
        return on_new_thread(_read_selection, _EXPLORER_WAIT_SEC)
    except (OSError, TimeoutError) as error:
        logger.warning("탐색기에서 고른 항목을 읽지 못했습니다: %s", error or "응답 없음")
        return []


def _read_selection():
    paths = []
    with com():
        shell = create(_SHELL_WINDOWS, _I_SHELL_WINDOWS, IN_PROCESS | LOCAL_SERVER)
        try:
            for window in _explorer_windows(shell):
                try:
                    paths += _selected_in(window)
                except OSError:  # 폴더를 보이지 않는 창이거나 고른 것이 없는 창
                    pass
                finally:
                    release(window)
        finally:
            release(shell)
    return paths


def _explorer_windows(shell):
    """탐색기 창과 탭, 마지막으로 바탕 화면."""
    count = ctypes.c_long()
    call(shell, _COUNT, ctypes.byref(count), types=(c_void_p,))
    for index in range(count.value):
        window = c_void_p()
        call(shell, _ITEM, _Variant(_INT32, value=index), ctypes.byref(window), types=(_Variant, c_void_p))
        if window:
            yield window
    window, handle = c_void_p(), ctypes.c_long()
    call(shell, _FIND_WINDOW, ctypes.byref(_Variant(_INT32)), ctypes.byref(_Variant()), _DESKTOP, ctypes.byref(handle),
         _NEED_DISPATCH, ctypes.byref(window),
         types=(c_void_p, c_void_p, ctypes.c_int, c_void_p, ctypes.c_int, c_void_p))
    if window:
        yield window


def _selected_in(window):
    services, browser, shown, view, items = (c_void_p() for _ in range(5))
    try:
        call(window, _QUERY_INTERFACE, guid(_I_SERVICE_PROVIDER), ctypes.byref(services), types=(c_void_p, c_void_p))
        call(services, _QUERY_SERVICE, guid(_TOP_LEVEL_BROWSER), guid(_I_SHELL_BROWSER), ctypes.byref(browser),
             types=(c_void_p, c_void_p, c_void_p))
        call(browser, _ACTIVE_VIEW, ctypes.byref(shown), types=(c_void_p,))
        call(shown, _QUERY_INTERFACE, guid(_I_FOLDER_VIEW), ctypes.byref(view), types=(c_void_p, c_void_p))
        call(view, _ITEMS, _SELECTED, guid(_I_SHELL_ITEM_ARRAY), ctypes.byref(items),
             types=(ctypes.c_uint, c_void_p, c_void_p))
        return item_paths(items)
    finally:
        release(items, view, shown, browser, services)


# ── 휴지통 ──

_DELETE = 3
# 휴지통으로 · 다시 묻지 않고 · 진행 창과 오류 창 없이. 휴지통에 넣지 못해 아주 지워야 하는 때만 Windows가 사용자에게 묻는다
_TO_RECYCLE_BIN, _NO_CONFIRMATION, _SILENT, _NO_ERROR_WINDOW, _ASK_BEFORE_ERASING = 0x40, 0x10, 0x4, 0x400, 0x4000
_RECYCLE_TRIES = 10


class _FileOperation(ctypes.Structure):
    _fields_ = [("owner", wintypes.HWND), ("operation", wintypes.UINT), ("source", c_void_p), ("target", c_void_p),
                ("flags", ctypes.c_ushort), ("aborted", wintypes.BOOL), ("mappings", c_void_p), ("title", c_void_p)]


def recycle(path: str) -> bool:
    """파일이나 폴더를 휴지통으로 보낸다 — 휴지통에 넣을 수 없는 것을 사용자가 지우지 않겠다고 답하면 False.
    다른 프로그램이 열어 두었거나 이 환경에 휴지통이 없으면 OSError."""
    if sys.platform != "win32":
        raise OSError("휴지통을 쓸 수 없는 환경입니다.")
    return on_new_thread(lambda: _recycle(os.path.abspath(path)))


def _recycle(path):
    names = ctypes.create_unicode_buffer(path + "\0")  # 경로 목록의 끝은 빈 글이 둘이다
    operate = ctypes.WinDLL("shell32").SHFileOperationW
    with com(), topmost_owner() as owner:
        for left in range(_RECYCLE_TRIES - 1, -1, -1):
            request = _FileOperation(owner=owner, operation=_DELETE, source=ctypes.cast(names, c_void_p),
                                     flags=_TO_RECYCLE_BIN | _NO_CONFIRMATION | _SILENT | _NO_ERROR_WINDOW
                                     | _ASK_BEFORE_ERASING)
            code = operate(ctypes.byref(request))
            if request.aborted:
                return False
            if not code:
                return True
            if left:  # 화면이 그 폴더의 그림을 받는 중일 수 있다
                time.sleep(0.1)
    raise OSError(f"휴지통으로 보내지 못했습니다 ({code:#x}).")
