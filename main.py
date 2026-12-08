"""딸깍 실행 시작점 — 이 컴퓨터에서만 열리는 웹 화면을 띄우고 브라우저를 연다."""
import logging
import os
import socket
import threading
import webbrowser

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

PORT = int(os.environ.get("TALKAK_PORT", "7860"))


def _listen_socket() -> socket.socket:
    """웹 화면이 받을 소켓. 기본 번호가 막혀 있으면 이 컴퓨터가 비워 준 번호로 연다 — Windows에서는 Hyper-V·WSL이 포트를
    묶음으로 미리 잡아 두어 기본 번호가 막힐 수 있다. 번호를 TALKAK_PORT로 정했으면 그 번호만 쓴다."""
    for port in (PORT, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError as exc:
            sock.close()
            if "TALKAK_PORT" in os.environ:
                logger.error("TALKAK_PORT로 정한 %d번 포트를 열 수 없습니다 (%s). 다른 번호로 정하거나 비워 두세요.",
                             port, exc)
                raise SystemExit(1)
            if port == 0:
                raise
            logger.warning("%d번 포트를 열 수 없어 비어 있는 다른 번호로 엽니다 (%s)", port, exc)


def main():
    import uvicorn

    from web.server import app

    sock = _listen_socket()
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    logger.info("웹 화면: %s (브라우저 창을 닫아도 이 창을 끄기 전까지는 주소로 다시 열 수 있습니다)", url)
    if os.environ.get("TALKAK_NO_BROWSER") != "1":
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])


if __name__ == "__main__":
    main()
