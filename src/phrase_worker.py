"""파이썬 추론 스레드를 막지 않고 CPU 토큰 분석기 하나를 준비한다."""

import atexit
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from collections import namedtuple

_TIMEOUT = 20.0
_Token = namedtuple("_Token", ("form", "tag", "start", "len", "oov"))


def _serve():
    # 비공개 익명 파이프만 쓴다. 입력·진단·토큰을 디스크에 쓰지 않는다.
    from kiwipiepy import Kiwi

    model = Kiwi()
    if model.tokenize(""):
        return
    origin = importlib.util.find_spec("kiwipiepy").origin
    print(json.dumps(os.path.realpath(origin)), flush=True)
    for data in sys.stdin.buffer:
        text = json.loads(data)
        tokens = [(t.form, t.tag, t.start, t.len, getattr(t, "oov", False)) for t in model.tokenize(text)]
        print(json.dumps(tokens, ensure_ascii=True), flush=True)


class _Analyzer:
    """기존 phrase_rules 잠금이 잡혀 있을 때만 호출한다."""

    def __init__(self, origin):
        self._origin = os.path.realpath(origin)
        self._local = None
        self._child = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", os.path.abspath(__file__)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True,
        )
        self._deadline = None
        self._stop = threading.Event()
        try:
            threading.Thread(target=self._guard, args=(self._child,), daemon=True,
                             name="phrase-guard").start()
            atexit.register(self.close)
        except Exception:
            self.close()
            raise

    def _guard(self, child):
        # 호출자가 쓰는 토큰 분석 잠금을 얻지 않는다. 종료하면 파이프 양쪽이 열려
        # 시작·쓰기·읽기가 막혀도 다음 경로로 넘어갈 수 있다.
        while not self._stop.wait(0.25):
            deadline = self._deadline
            if deadline is not None and time.monotonic() >= deadline:
                if deadline == self._deadline:
                    try:
                        child.terminate()
                    except OSError:
                        continue
                    return

    def _exchange(self, text=None):
        child = self._child
        if child is None:
            raise OSError("Tokenizer helper closed")
        self._deadline = time.monotonic() + _TIMEOUT
        try:
            if text is not None:
                child.stdin.write(json.dumps(text, ensure_ascii=True).encode("ascii") + b"\n")
                child.stdin.flush()
            return json.loads(child.stdout.readline())
        finally:
            self._deadline = None

    def close(self):
        child, self._child = self._child, None
        if child is None:
            return
        self._stop.set()
        try:
            child.stdin.close()
            child.wait(timeout=2)
        except (OSError, ValueError, subprocess.SubprocessError):
            try:
                child.terminate()
                child.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
        finally:
            try:
                child.stdout.close()
            except (OSError, ValueError):
                pass

    def connect(self):
        try:
            if self._exchange() == self._origin:
                return self
        except (OSError, ValueError):
            pass
        self.close()
        return None

    def tokenize(self, text):
        if self._child is not None and type(text) is str:
            try:
                return [_Token(*row) for row in self._exchange(text)]
            except (OSError, TypeError, ValueError):
                # 토큰 분석 오류까지 포함해 원래 로컬 경로를 다시 수행한다.
                self.close()
        if self._local is None:
            from kiwipiepy import Kiwi
            self._local = Kiwi()
        return self._local.tokenize(text)


def start():
    if getattr(sys, "frozen", False) or not sys.executable or sys.prefix == sys.base_prefix:
        return None
    try:
        spec = importlib.util.find_spec("kiwipiepy")
        if spec and spec.origin:
            return _Analyzer(spec.origin)
    except (OSError, RuntimeError, ImportError, ValueError):
        pass
    return None


if __name__ == "__main__":
    _serve()
