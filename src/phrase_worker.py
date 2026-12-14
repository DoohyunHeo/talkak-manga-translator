"""Prepare the single CPU tokenizer without blocking the Python inference thread."""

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
    # Private anonymous pipes only. Never write the input, diagnostics, or tokens to disk.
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
    """Called only while holding the existing phrase_rules lock."""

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
        # Never acquire the caller's tokenizer lock. Termination unblocks both
        # pipe directions, so a stuck startup, write or read can fall back.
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
                # Re-run the original local path, including any tokenizer error.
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
