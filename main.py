"""딸깍 실행 시작점 — 이 컴퓨터에서만 열리는 웹 화면을 띄우고 브라우저를 연다."""
import logging
import os
import socket
import threading
import webbrowser

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

DEFAULT_PORT = 7860


def _configured_port() -> tuple[int, bool]:
    raw = os.environ.get("TALKAK_PORT")
    if raw is None:
        return DEFAULT_PORT, False
    try:
        port = int(raw)
        if 0 <= port <= 65535:
            return port, True
    except ValueError:
        pass
    logger.error("TALKAK_PORT는 0~65535 사이의 정수로 정하세요 (0은 시스템이 선택). 기본 번호를 쓰려면 환경 변수를 제거하세요.")
    raise SystemExit(1)


def _listen_socket() -> socket.socket:
    """웹 화면이 받을 소켓. 기본 번호가 막혀 있으면 이 컴퓨터가 비워 준 번호로 연다 — Windows에서는 Hyper-V·WSL이 포트를
    묶음으로 미리 잡아 두어 기본 번호가 막힐 수 있다. 번호를 TALKAK_PORT로 정했으면 그 번호만 쓴다."""
    requested, explicit = _configured_port()
    for port in (requested,) if explicit else (requested, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except BaseException as exc:
            sock.close()
            if not isinstance(exc, OSError):
                raise
            if explicit:
                logger.error("TALKAK_PORT로 정한 %d번 포트를 열 수 없습니다 (%s). 다른 번호로 정하거나 비워 두세요.",
                             port, exc)
                raise SystemExit(1) from None
            if port == 0:
                raise
            logger.warning("%d번 포트를 열 수 없어 비어 있는 다른 번호로 엽니다 (%s)", port, exc)


def main():
    with _listen_socket() as sock:
        import uvicorn

        from web.server import app

        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        finished = threading.Event()
        launch_browser = os.environ.get("TALKAK_NO_BROWSER") != "1"

        class LauncherServer(uvicorn.Server):
            def _open_browser(self):
                if finished.is_set() or self.should_exit:
                    return
                try:
                    webbrowser.open(url)
                except (OSError, webbrowser.Error) as exc:
                    logger.warning("브라우저를 열 수 없습니다 (%s)", exc)

            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if not self.started or self.should_exit:
                    return
                logger.info("웹 화면: %s (브라우저 창을 닫아도 이 창을 끄기 전까지는 주소로 다시 열 수 있습니다)", url)
                if launch_browser:
                    try:
                        threading.Thread(target=self._open_browser, daemon=True).start()
                    except RuntimeError as exc:
                        logger.warning("브라우저를 열 수 없습니다 (%s)", exc)

        server = LauncherServer(uvicorn.Config(app, log_level="warning"))
        try:
            server.run(sockets=[sock])
        finally:
            finished.set()
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
