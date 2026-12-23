"""Pass 2 한 번 동안만 쓰는 CPU 식자 작업자. 저장과 상태 반영은 호출자가 순서대로 한다."""
import io
import logging
import os
import pickle
import subprocess
import sys
import threading
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from functools import lru_cache


def worker_count(batch_size):
    # 지우기·저장을 위한 여유를 두고 작은 묶음과 독립 실행 파일은 기존 경로를 쓴다.
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    count = min(4, batch_size, cpus // 3)
    if os.name != "nt" and sys.version_info < (3, 13):
        return 0  # 독립 프로세스에서 공유 메모리 추적 해제를 지원하지 않는다.
    if count < 2 or getattr(sys, "frozen", False) or not sys.executable:
        return 0
    return count


def _settings():
    from src import config

    return pickle.dumps(config.typeset_settings(), protocol=5)


def _pack(page):
    # 실행 전용 필드와 공유 참조도 보존한다. 목록에서 제외된 글의 키는 식자에 쓰이지 않는다.
    view = copy(page)
    view.image_rgb = None
    positions = {id(e): i for i, e in enumerate(page.text_elements())}
    for attr in ("line_keys", "draw_sizes", "copied_from"):
        table = getattr(page, attr)
        setattr(view, attr, {positions[k]: v for k, v in table.items() if k in positions})
    return view


def _restore(page, original):
    keys = list(map(id, page.text_elements()))
    page.image_rgb = original
    for attr in ("line_keys", "draw_sizes", "copied_from"):
        setattr(page, attr, {keys[i]: v for i, v in getattr(page, attr).items()})


def _references(page):
    # working_copy가 그대로 쓰는 상자·LOOK과 copied_from의 대사는 부모의 원래 객체에 연결한다.
    refs = [page.label_boxes, page.panel_boxes, page.untouched_boxes]
    refs.extend(b.bubble_box for b in page.speech_bubbles)
    for element in page.text_elements():
        refs.append(element)
        refs.extend(value for value in vars(element).values() if isinstance(value, (dict, list)))
    return refs


def _report_bytes(report, page):
    index = {id(value): i for i, value in enumerate(_references(page))}
    data = io.BytesIO()
    writer = pickle.Pickler(data, protocol=5)
    writer.persistent_id = lambda value: index.get(id(value))
    writer.dump(report)
    return data.getvalue()


def _report_from(data, page):
    reader = pickle.Unpickler(io.BytesIO(data))
    reader.persistent_load = _references(page).__getitem__
    report = reader.load()
    _restore(report.page, page.image_rgb)
    return report


def _send(stream, obj):
    stream.write(pickle.dumps(obj, protocol=5))
    stream.flush()


RESULT_STOPPED = object()  # 멈춰 달라고 해서 식자하지 않은 쪽


_Token = namedtuple("_Token", ("form", "tag", "start", "len", "oov"))


class _Analyzer:
    """분석기와 사전은 부모의 것을 그대로 쓴다. 반복 낱말은 파이프 왕복을 줄인다."""

    @lru_cache(maxsize=4096)
    def tokenize(self, text):
        _send(sys.stdout.buffer, text)
        return [_Token(*row) for row in pickle.load(sys.stdin.buffer)]


@contextmanager
def _images(shape, name=None):
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory

    # 독립 실행한 자식의 자원 추적기가 부모의 공유 메모리를 지우지 않게 한다.
    options = {"track": False} if sys.version_info >= (3, 13) else {}
    block = SharedMemory(name=name, create=name is None, size=2 * int(np.prod(shape)), **options)
    try:
        yield block.name, np.ndarray((2, *shape), np.uint8, buffer=block.buf)
    finally:
        block.close()
        if name is None:
            block.unlink()


def _render(request):
    from src import break_marks, page_drawer

    payload, name, shape = request
    page = pickle.loads(payload)
    # 원본과 지운 그림 두 칸 중 지운 그림 자리에 최종 RGB를 덮어쓴다.
    with _images(shape, name) as (_, (original, clean)):
        _restore(page, original)
        marks = break_marks.track_typeset_marks()
        final, report = page_drawer.render_page_text(clean, page, final_ground=True)
        clean[:] = final
        work = report.page
        report.page = _pack(work)
        if any(len(getattr(report.page, key)) != len(getattr(work, key))
               for key in ("line_keys", "draw_sizes", "copied_from")):
            return None
        return _report_bytes(report, page), marks.reads, marks.changes


def _serve():
    # Windows spawn이 실행 파일의 진입점과 모델을 다시 불러오지 않도록 독립 실행한다.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import config

    config.install_typeset_settings(*pickle.load(sys.stdin.buffer))
    from src import page_drawer, phrase_rules
    import cv2

    cv2.setNumThreads(1)
    phrase_rules.install_typeset_analyzer(_Analyzer())
    logging.disable(logging.CRITICAL)  # 검수 로그는 부모에서 확정한 쪽만 남긴다.
    _send(sys.stdout.buffer, "torch" not in sys.modules and "torchvision" not in sys.modules)
    while True:
        try:
            request = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            result = _render(request)
        except Exception:
            # 원래 위치에서 재실행하여 예외 종류·부분 변경·취소 순서를 지킨다.
            result = None
        if "torch" in sys.modules or "torchvision" in sys.modules:
            return
        _send(sys.stdout.buffer, result)


class TypesetPool:
    def __init__(self):
        self._local = threading.local()
        self._children = []
        self._ready = set()
        self._jobs = set()
        self._threads = None
        self._closed = threading.Event()

    def start(self, count):
        if count and self._threads is None and not self._closed.is_set():
            try:
                self._settings = _settings()
                self._threads = ThreadPoolExecutor(count, thread_name_prefix="typeset", initializer=self._start)
                for _ in range(count):
                    self._threads.submit(lambda: None)
            except Exception:
                self.close()

    def _start(self):
        self._local.child = None
        try:
            child = subprocess.Popen(
                [sys.executable, "-I", "-B", os.path.abspath(__file__)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), close_fds=True,
            )
            self._children.append(child)
            if self._closed.is_set():
                child.kill()
                return
            child.stdin.write(self._settings)
            child.stdin.flush()
            if pickle.load(child.stdout) is True:
                self._local.child = child
                self._ready.add(child)
        except Exception:
            return

    def _job(self, payload, original, image):
        from src import phrase_rules

        child = self._local.child
        if child is None:
            return None
        with _images(image.shape) as (name, images):
            images[0], images[1] = original, image
            try:
                _send(child.stdin, (payload, name, image.shape))
                result = pickle.load(child.stdout)
                while isinstance(result, str):
                    _send(child.stdin, phrase_rules.typeset_tokens(result))
                    result = pickle.load(child.stdout)
            except Exception:
                self._local.child = None
                child.kill()
                raise
            if result is not None:
                return images[1].copy(), result

    def submit(self, pages, images, *, single=False):
        # 원본 참조는 작업마다 잡아 두어 취소 직후 부모가 page.image_rgb를 놓아도 안전하다.
        jobs = {}
        if self._threads is None or (len(pages) < 2 and not single):
            return jobs
        for page, image in zip(pages, images):
            try:
                original = page.image_rgb
                if (original.shape != image.shape or image.dtype != "uint8" or original.dtype != "uint8"
                        or image.ndim != 3 or image.shape[2] != 3 or not 0 < image.nbytes <= 32 << 20):
                    continue
                payload = pickle.dumps(_pack(page), protocol=5)
                future = self._threads.submit(self._job, payload, original, image)
                self._jobs.add(future)
                jobs[id(page)] = payload, future
            except Exception:
                continue
        return jobs

    def result(self, jobs, page, image, *, should_stop=None):
        """쪽의 (그림, 보고) — 작업자가 하지 못한 쪽은 여기서 그리고, 그 전에 멈춰 달라고 했으면 RESULT_STOPPED."""
        from src import break_marks, page_drawer

        if id(page) in jobs:
            payload, future = jobs.pop(id(page))
            try:
                result = future.result(timeout=120)
                if result is None:
                    raise ValueError("식자 결과 없음")
                final, (data, reads, changes) = result
                report = _report_from(data, page)
                valid = (_settings() == self._settings and pickle.dumps(_pack(page), protocol=5) == payload
                         and break_marks.commit_typeset_marks(reads, changes))
            except TimeoutError:
                # 응답이 끊긴 풀은 다음 쪽마다 기다리지 않고 남은 일을 부모가 수행한다.
                self.close()
                jobs.clear()
                valid = False
            except Exception:
                valid = False
            finally:
                if future.done():
                    self._jobs.discard(future)
            if valid:
                report.log()
                return final, report
        if should_stop is not None and should_stop():
            return RESULT_STOPPED
        return page_drawer.render_page_text(image, page, final_ground=True)

    def close(self):
        self._closed.set()
        if self._threads is not None:
            # 정상 완료는 EOF로 함께 끝낸다. 취소·예외 시에는 남은 파이프 읽기도 깨운다.
            if not self._jobs and len(self._ready) == len(self._children):
                for child in tuple(self._ready):
                    try:
                        child.stdin.close()
                    except OSError:
                        pass
                for child in tuple(self._ready):
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        break
            for child in self._children:
                if child.poll() is None:
                    try:
                        child.kill()
                    except OSError:
                        pass
            self._threads.shutdown(wait=True, cancel_futures=True)
            self._threads = None
            self._jobs.clear()
            for child in self._children:
                child.wait()
                child.stdout.close()
                try:
                    child.stdin.close()
                except OSError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    _serve()
