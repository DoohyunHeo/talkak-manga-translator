"""번역 AI 연결 — 설치와 로그인은 launch.ps1이 처음 실행 때 하는 일을 그대로 부르고(-Connect), 어디까지 갔는지 화면에 알린다.

로그인은 그때 열리는 창에서 사용자가 직접 한다. 한 번에 한 AI만 연결한다.
"""
import logging
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from src import translation_cli

logger = logging.getLogger(__name__)

LAUNCHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.ps1")
# 화면에 놓는 순서(launch.ps1의 고르기와 같다) — 이름, launch.ps1이 부르는 이름, 로그인할 계정
_CHOICES = (("claude", "claude", "Claude"), ("codex", "codex", "ChatGPT"), ("antigravity", "agy", "구글"))
_KEYS = {backend: key for backend, key, _ in _CHOICES}


class ConnectError(RuntimeError):
    """연결을 시작할 수 없다."""


class _Connection:
    def __init__(self, backend: str, process: subprocess.Popen, again: bool):
        self.backend = backend
        self.again = again  # 만료된 로그인을 다시 하는 중 — 로그인 창이 닫힐 때까지 기다린다
        self.process = process
        self.cancelled = False
        self.waiter = threading.Thread(target=_wait, args=(self,), daemon=True, name="ai-connect")


_LOGIN_UNFINISHED = 3  # launch.ps1이 다시 로그인하는 창이 로그인을 마치지 않고 닫혔을 때 내는 번호

_lock = threading.Lock()
_current: Optional[_Connection] = None
_failure: Optional[dict] = None  # 마지막 연결이 실패한 까닭 — 다시 연결하면 지운다


def status() -> dict:
    """AI마다 설치·로그인 여부와 직접 연결할 때의 명령, 지금 하는 연결(install = 설치 중, login = 로그인 기다림), 마지막 실패."""
    with _lock:
        current, failure = _current, _failure
    found = translation_cli.detect_backends()
    connecting = current and {"id": current.backend, "stage": "login" if found[current.backend] else "install",
                              "again": current.again}
    return {
        "backends": [{
            "id": backend, "service": translation_cli.BACKEND_SERVICES[backend],
            "label": translation_cli.BACKEND_LABELS[backend], "account": account,
            "found": found[backend] is not None,
            "login": translation_cli.login_state(backend, found[backend]) if found[backend] else None,
            "command": f'powershell -ExecutionPolicy Bypass -File "{LAUNCHER}" -Connect {key}'
                       + (" -Again" if translation_cli.login_was_refused(backend) else ""),
        } for backend, key, account in _CHOICES],
        "connecting": connecting, "failure": failure,
    }


def check_logins(anew: bool = False):
    """설치된 AI의 로그인 상태를 한꺼번에 다시 확인한다 (몇 초). anew면 번역하다가 로그인을 거절당한 AI도 다시 믿어 본다."""
    if anew:
        for backend, _, _ in _CHOICES:
            translation_cli.forget_refusal(backend)
    found = [(backend, path) for backend, path in translation_cli.detect_backends().items() if path]
    if found:
        with ThreadPoolExecutor(max_workers=len(found)) as pool:
            list(pool.map(lambda item: translation_cli.check_login(*item), found))


def start(backend: str):
    """설치돼 있지 않으면 설치하고 로그인 창을 연다 — 끝날 때까지 뒤에서 기다린다."""
    global _current, _failure
    if os.name != "nt" or not os.path.isfile(LAUNCHER):
        raise ConnectError("이 환경에서는 자동으로 연결할 수 없습니다. 아래의 명령으로 직접 연결하세요.")
    command = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0",
                            "powershell.exe"),
               "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", LAUNCHER, "-Connect", _KEYS[backend]]
    path = translation_cli.find_executable(backend)
    if path:
        command += ["-Exe", path]
    again = translation_cli.login_was_refused(backend)
    if again:
        command.append("-Again")
    with _lock:
        if _current and _current.backend == backend:
            return
        if _current:
            raise ConnectError("다른 AI를 연결하고 있습니다. 끝나거나 취소한 뒤에 다시 누르세요.")
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=translation_cli.child_env(backend), creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as error:
            raise ConnectError(f"연결을 시작하지 못했습니다: {error}") from error
        _current, _failure = _Connection(backend, process, again), None
        _current.waiter.start()


def cancel():
    """하던 연결을 그만둔다 — 열어 둔 로그인 창도 닫는다."""
    with _lock:
        current = _current
        if current:
            current.cancelled = True
    if current:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(current.process.pid)], capture_output=True, timeout=15,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        current.waiter.join(10)


def _wait(connection: _Connection):
    global _current, _failure
    message = "연결하지 못했습니다. 다시 시도하세요."
    try:
        output, _ = connection.process.communicate()
        if not connection.cancelled:
            message = _outcome(connection, output)
    except Exception:  # noqa: BLE001 — 까닭을 몰라도 화면이 기다리는 채로 남지 않게 한다
        logger.exception("번역 AI 연결 실패")
    with _lock:
        _current = None
        _failure = {"id": connection.backend, "message": message} if message and not connection.cancelled else None


def _outcome(connection: _Connection, output: bytes) -> str:
    """연결하지 못한 까닭 — 연결됐으면 빈 값."""
    label = translation_cli.BACKEND_LABELS[connection.backend]
    unfinished = "로그인을 확인하지 못했습니다. 로그인 창에서 로그인을 끝까지 마쳤는지 확인하고 다시 누르세요."
    if connection.process.returncode == _LOGIN_UNFINISHED:
        return unfinished
    if connection.process.returncode != 0:
        lines = [line.strip() for line in output.decode("utf-8-sig", errors="replace").splitlines() if line.strip()]
        logger.warning("%s 연결 실패: %s", label, " / ".join(lines[-5:]))
        reason = f" ({lines[-1]})" if lines else ""
        return f"{label}를 준비하지 못했습니다. 인터넷 연결을 확인하고 다시 누르세요.{reason}"
    translation_cli.forget_refusal(connection.backend)
    ok, message = translation_cli.check_login(connection.backend)
    if ok is False:
        return unfinished
    return "" if ok else message
