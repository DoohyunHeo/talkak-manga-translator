"""번역 작업 — 한 번에 하나만 돈다. 파이프라인을 따로 스레드에서 돌리고, 진행 알림을 화면이 그대로
그릴 수 있는 '지금 상태'(단계·묶음·쪽 수·남은 시간·알림·기록)로 모아 둔다.

화면은 이 상태를 SSE로 받아 다시 그리기만 한다. 브라우저를 닫았다 열어도 상태는 여기 남아 있다.
"""
import logging
import os
import threading
import time
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

from src import config, model_files, translation_cli
from src.checkpoint import CheckpointUnreadable
from src.progress import EventLevel, PipelinePhase, ProgressEvent
from web import library
from web.state import app_state

logger = logging.getLogger(__name__)

# 1단계(읽기)의 세부 단계 — 번역을 다 받은 뒤 오는 '저장'(SAVING_JSON)은 단계를 되돌리지 않게 뺀다
_READING = {PipelinePhase.DETECTION, PipelinePhase.OCR, PipelinePhase.PASS1_BATCH}
_LOG_LIMIT = 300
# 번역하지 않는 실행 방식이 끝났을 때의 문구
_DONE_MESSAGES = {"retypeset": "글자를 다시 썼습니다.", "rebreak": "줄바꿈을 다듬어 다시 썼습니다."}
_NOTICE_LIMIT = 30


class Job:
    def __init__(self, book: dict, mode: str, pages: Optional[List[str]] = None):
        self.book_id = book["id"]
        self.title = book["title"]
        self.mode = mode
        self.pages = list(pages or [])   # 고른 쪽만 다시 쓸 때 (번역 고치기)
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.status = "running"          # running / done / incomplete / stopped / error
        self.stage = "preparing"         # preparing / reading / translating / typesetting
        self.substage = ""               # 1단계 안에서: 글자 찾기 / 글자 읽기 / 번역 요청
        self.batch = 0
        self.batches = 0
        self.stage_started_at = self.started_at
        self.pages_done = 0
        self.pages_total = 0
        self.pages_skipped = 0            # 전에 끝내서 이번에 건너뛴 쪽
        self.page_seconds: List[float] = []
        self.check_waiting = False        # 먼저 쓸 쪽을 다 쓰고 의심 대사 확인 답을 기다리는 중 — 남은 시간을 셀 수 없다
        self.done_pages: List[Dict] = []  # 이번 작업에서 새로 끝난 쪽 (화면이 그림을 새로 불러온다)
        self.notices: List[Dict] = []
        self.log: List[str] = []
        self.message = ""
        self.error_kind = ""
        self.activity = "시작하는 중입니다"  # 화면에 보일 '지금 하는 일' 한 줄
        self.translation: Optional[Dict] = None  # 뒤에서 도는 번역 — 보낸·받은 묶음 수 (쪽을 읽는 동안에도 온다)
        self.download: Optional[Dict] = None     # 처음 한 번 받는 모델 파일 — 이름·받은 바이트·몇 번째 파일
        self.version = 0

    def snapshot(self) -> dict:
        now = self.finished_at or time.time()
        eta = None
        # 번역을 받은 쪽부터 쓰는 동안(남은 번역이 있을 때)은 남은 쪽이 번역을 기다리므로 남은 시간을 셀 수 없다
        if (self.stage == "typesetting" and self.page_seconds and self.pages_total and not self.check_waiting
                and not _translation_left(self)):
            recent = self.page_seconds[-12:]
            eta = round(sum(recent) / len(recent) * max(0, self.pages_total - self.pages_done))
        # 이어서 할 때는 전에 끝낸 쪽까지 쳐서 보여 준다 — 책장의 'N / M쪽'과 같은 숫자가 되게
        skipped = self.pages_skipped if self.pages_total else 0
        return {
            "book_id": self.book_id, "title": self.title, "mode": self.mode, "pages": self.pages,
            "started_at": self.started_at,
            "status": self.status, "stopping": self.status == "running" and app_state.stop_requested,
            "stage": self.stage, "substage": self.substage, "batch": self.batch, "batches": self.batches,
            "pages_done": skipped + self.pages_done, "pages_total": skipped + self.pages_total,
            "pages_skipped": self.pages_skipped, "eta_sec": eta,
            "elapsed_sec": round(now - self.started_at), "stage_elapsed_sec": round(now - self.stage_started_at),
            "done_pages": self.done_pages[-400:], "notices": self.notices[-_NOTICE_LIMIT:],
            "log": self.log[-_LOG_LIMIT:], "message": self.message, "error_kind": self.error_kind,
            "activity": self.activity, "translation": self.translation, "download": self.download,
            "version": self.version,
        }


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.current: Optional[Job] = None  # 마지막 작업 — 끝난 뒤에도 화면에 결과를 보인다
        # 차례를 기다리는 책 (책 번호, 실행 방식) — 지금 작업이 끝나면 맨 앞부터 시작한다
        self.queue: List[Tuple[str, str]] = []
        self._queue_version = 0
        self._revision = 0  # 작업이나 대기열이 바뀔 때마다 는다 — 화면에 새 상태를 보낼지 정한다
        self._claim = None  # 대기열 맨 앞 책을 읽고 있는 쪽의 표 — 그사이 대기열이 바뀌면 비운다
        self._active: Optional[Job] = None  # 돌고 있는 작업

    def snapshot_with_revision(self, after_revision: Optional[int] = None) -> Tuple[int, Optional[dict]]:
        """(지금 판 번호, 상태) — after_revision 뒤로 바뀐 것이 없으면 상태는 None."""
        with self._lock:
            revision = self._revision
            if revision == after_revision or self.current is None:
                return revision, None
            state = deepcopy(self.current.snapshot())
            queue = self.queue.copy()
        state["queue"] = self._queue_view(queue)
        return revision, state

    def snapshot(self) -> Optional[dict]:
        return self.snapshot_with_revision()[1]

    def active_book_ids(self) -> Tuple[Optional[str], List[str]]:
        """상태 검사에는 제목이나 작업 기록이 필요 없다."""
        with self._lock:
            running = self._active.book_id if self._active else None
            return running, [book_id for book_id, _ in self.queue]

    def version(self) -> Tuple[int, int]:
        with self._lock:
            return self.current.version if self.current else -1, self._queue_version

    def is_running(self) -> bool:
        return app_state.is_running

    # ── 대기열 ──

    @staticmethod
    def _queue_view(queue: List[Tuple[str, str]]) -> List[dict]:
        if not queue:
            return []
        books = library.books_by_id()
        out = []
        for book_id, mode in queue:
            book = books.get(book_id)
            out.append({"book_id": book_id, "title": book["title"] if book else book_id, "mode": mode})
        return out

    def queue_view(self) -> List[dict]:
        with self._lock:
            queue = self.queue.copy()
        return self._queue_view(queue)

    def _queue_changed_locked(self):
        self._queue_version += 1
        self._revision += 1

    def _clear_queue_locked(self):
        self._claim = None
        if self.queue:
            self.queue.clear()
            self._queue_changed_locked()

    def enqueue(self, books: List[dict], mode: str) -> int:
        """책들을 대기열 뒤에 세운다 (돌고 있거나 이미 기다리는 책은 빼고). 지금 작업이 없으면 맨 앞부터 바로 시작한다."""
        with self._lock:
            running = self._active.book_id if self._active else None
            waiting = {book_id for book_id, _ in self.queue}
            added = 0
            for book in books:
                if book["id"] != running and book["id"] not in waiting and not library.is_moving(book["id"]):
                    self.queue.append((book["id"], mode))
                    waiting.add(book["id"])
                    added += 1
            self._queue_changed_locked()
        self._start_next()
        return added

    def dequeue(self, book_id: str):
        with self._lock:
            retry = self._claim is not None and self.queue[0][0] == book_id
            if retry:
                self._claim = None
            self.queue = [item for item in self.queue if item[0] != book_id]
            self._queue_changed_locked()
        if retry:
            self._start_next()

    def clear_queue(self):
        with self._lock:
            self._clear_queue_locked()

    def _start_next(self):
        """대기열 맨 앞 책을 시작한다 — 책 정보는 잠금을 풀고 읽고, 그사이 대기열이 바뀌었으면 시작하지 않는다."""
        while True:
            with self._lock:
                if not self.queue or self._claim is not None or self._active or app_state.is_running:
                    return
                book_id, mode = self.queue[0]
                claim = self._claim = object()
            try:
                book = library.get_book(book_id)
                job = Job(book, mode) if book is not None and os.path.isdir(book["input_dir"]) else None
            except Exception:  # noqa: BLE001
                with self._lock:
                    if self._claim is claim:
                        self._claim = None
                logger.error("대기열에서 작업을 준비하지 못했습니다.")
                return
            with self._lock:
                if self._claim is not claim:
                    return
                self._claim = None
                if job is None:
                    self.queue.pop(0)
                    self._queue_changed_locked()
                    continue
                if not self._activate_locked(job):
                    return
                self.queue.pop(0)
                self._queue_changed_locked()
            try:
                launched = self._launch(job, book)
            except Exception:  # noqa: BLE001 — 실패한 작업은 이미 종료 상태다.
                return
            if launched:
                try:
                    library.touch(book_id)
                except Exception:  # noqa: BLE001 — 이미 시작된 작업은 이 갱신의 성공 여부와 별개다.
                    logger.error("작업 시작 뒤 최근 사용 상태를 갱신하지 못했습니다.")
                return

    def _activate_locked(self, job: Job) -> bool:
        """job을 돌고 있는 작업으로 삼는다 — 다른 작업이 돌고 있으면 False. 잠금을 잡고 부른다."""
        if self._active or not app_state.acquire():
            return False
        self._active = self.current = job
        self._revision += 1
        return True

    def start(self, book: dict, mode: str, pages: Optional[List[str]] = None) -> Job:
        """책 하나의 작업을 시작한다 (pages를 주면 그 쪽만 식자만 다시). 다른 작업이 돌고 있으면 RuntimeError."""
        job = Job(book, mode, pages)
        with self._lock:
            if library.is_moving(job.book_id):
                raise RuntimeError("책을 다른 폴더로 옮기는 중입니다. 끝난 뒤에 다시 시도하세요.")
            if self._claim is not None or not self._activate_locked(job):
                raise RuntimeError("다른 작업을 하는 중입니다. 끝나거나 멈춘 뒤에 다시 시도하세요.")
        if not self._launch(job, book):
            self._start_next()
        return job

    def _launch(self, job: Job, book: dict) -> bool:
        """자리를 잡은 작업의 스레드를 띄운다 — 그 전에 멈춰 달라고 했으면 멈춘 것으로 끝내고 False."""
        try:
            if not app_state.stop_requested:
                app_state.initialize_pipeline()
            if app_state.stop_requested:
                self._complete(job, "stopped", self._stopped_message(job))
                return False
            threading.Thread(target=self._run, args=(job, book), daemon=True).start()
        except Exception as error:
            try:
                self._complete(job, *self._failure(job, error))
            finally:
                self._complete(job, "error", "", "error")
            raise
        return True

    def stop(self) -> bool:
        with self._lock:
            stopped = app_state.request_stop() if self._active is not None else False
            self._clear_queue_locked()
            if self.current:
                self.current.version += 1
                self._revision += 1
            return stopped

    # ── 작업 스레드 ──

    def _run(self, job: Job, book: dict):
        with self._lock:
            if self._active is not job or job.status != "running":
                return
            stopped = app_state.stop_requested
        pipeline = None
        failure = None
        try:
            if not stopped:
                pipeline = app_state.pipeline
                config._config.INPUT_DIR = book["input_dir"]   # 실행 중에만 — config.json에는 쓰지 않는다
                pipeline.output_dir = book["output_dir"]
                pipeline.run_mode = job.mode
                pipeline.only_pages = set(job.pages) if job.pages else None
                pipeline.callback = lambda event: self._on_event(job, event)
                pipeline.should_stop = lambda: app_state.stop_requested
                if not app_state.stop_requested:
                    pipeline.run()
        except translation_cli.TranslationUnavailable as e:
            logger.error("번역을 시작하거나 이어갈 수 없습니다.")
            failure = "error", str(e), "translation_unavailable", None
        except model_files.ModelDownloadError as e:
            logger.error("모델 준비를 완료하지 못했습니다.")
            failure = "error", str(e), "model_download", None
        except CheckpointUnreadable as e:
            logger.error("저장된 작업을 읽지 못함: %s", e)
            failure = "error", str(e), "error", None
        except Exception as e:  # noqa: BLE001 — 어떤 실패든 화면에 알리고 잠금을 푼다
            failure = self._failure(job, e)
        finally:
            try:
                try:
                    if pipeline is not None:
                        try:
                            pipeline.callback = lambda event: None
                        finally:
                            pipeline.only_pages = None
                except Exception as e:  # noqa: BLE001
                    if failure is None:
                        failure = self._failure(job, e)
                    else:
                        logger.error("실패한 작업의 파이프라인 상태를 정리하지 못했습니다.")
                self._complete(job, *(failure or self._job_outcome(job, book)))
            finally:
                self._complete(job, "error", "", "error")
        self._start_next()

    @staticmethod
    def _stopped_message(job: Job) -> str:
        return ("멈췄습니다. '줄바꿈 다듬기'를 다시 누르면 이어서 합니다." if job.mode == "rebreak"
                else "멈췄습니다. '이어서 번역'을 누르면 멈춘 곳부터 다시 합니다.")

    def _failure(self, job: Job, error: Exception):
        """예상하지 못한 오류를 끝난 상태 (상태, 안내, 오류 종류, 기록에 남길 줄)로."""
        logger.error("작업 실행 중 오류가 발생했습니다.")
        again = "메뉴의 ‘줄바꿈 다듬기’로" if job.mode == "rebreak" else "‘이어서 번역’으로"
        message = (f"작업이 예상치 못하게 멈췄습니다. 진행한 곳까지는 저장되어 있으니 {again} "
                   "다시 시도하세요. 또 멈추면 ‘자세한 기록’의 마지막 줄을 확인하세요.")
        return "error", message, "error", "작업 중 내부 오류가 발생했습니다. 다시 시도해도 반복되면 멈춘 작업 단계와 함께 이 메시지를 알려주세요."

    def _job_outcome(self, job: Job, book: dict):
        """오류 없이 돌아온 작업의 끝난 상태 — 번역을 못 받은 쪽은 식자하지 않으므로 책 전체로(쪽만 다시 쓸 때는 그 쪽들로) 본다."""
        with self._lock:
            stopped, kind = app_state.stop_requested, job.error_kind
        if stopped:
            return "stopped", self._stopped_message(job)
        if kind:
            return "error", ""
        try:
            state = library.book_state(book)
            if job.pages:
                done = {p["name"] for p in state["pages"] if p["typeset"]}
                finished = all(name in done for name in job.pages)
            else:
                finished = state["status"] == "done"
            return "done" if finished else "incomplete", ""
        except Exception as e:  # noqa: BLE001 — 끝난 상태를 읽지 못해도 잠금은 푼다
            logger.error("작업 결과 상태를 확인하지 못했습니다.")
            return "incomplete", ""

    def _complete(self, job: Job, status: str, message: str, error_kind=None, detail=None):
        """작업을 끝낸다 — 두 번 불러도 처음 것만 남는다. 다음 책도 똑같이 실패할 오류면 대기열을 비운다."""
        with self._lock:
            if self._active is not job:
                return
            if status in ("done", "incomplete") and app_state.stop_requested:
                status, message = "stopped", self._stopped_message(job)
            if error_kind is not None:
                job.error_kind = error_kind
            if detail is not None:
                job.log.append(detail)
            job.status = status
            job.message = message or job.message
            job.finished_at = time.time()
            job.version += 1
            self._revision += 1
            if job.error_kind in ("translation_unavailable", "model_download"):
                self._clear_queue_locked()
            self._active = None
            app_state.release()

    def _on_event(self, job: Job, event: ProgressEvent):
        with self._lock:
            if self._active is not job or job.status != "running":
                return
            phase = event.phase
            text = (event.message or "").strip()
            extras = event.extras or {}
            if text and not extras.get("waiting"):  # 번역을 기다리는 동안 2초마다 오는 알림은 기록에 남기지 않는다
                job.log.append(text)
            # 멈춰 달라고 한 뒤의 경고와 끝(COMPLETE) 알림은 결과 문구와 겹치므로 기록에만 남긴다
            if (event.level in (EventLevel.WARNING, EventLevel.ERROR) and text and not app_state.stop_requested
                    and phase != PipelinePhase.COMPLETE):
                job.notices.append({"level": str(event.level), "message": text})
            # 확인 답을 기다린다는 알림 다음에 오는 알림(사전 맞춤·고친 수·나머지 쪽 쓰기)은 기다림이 끝났다는 뜻
            job.check_waiting = phase == PipelinePhase.TRANSLATION and bool(extras.get("review_waiting"))
            if "requests_total" in extras:  # 뒤에서 도는 번역 — 보낸·받은 묶음 수
                job.translation = {"done": extras.get("requests_done", 0), "total": extras["requests_total"]}
            # 처음 한 번 모델 파일을 받는 중 — 다른 알림이 오면 받기는 끝난 것
            job.download = ({"label": extras["download"], "done": extras["done_bytes"], "total": extras["total_bytes"],
                             "index": extras["file_index"], "count": extras["file_count"]}
                            if "download" in extras else None)
            if phase == PipelinePhase.LOADING_MODELS:
                if extras.get("base_font"):
                    # 책 전체 글씨체 기준은 쓰기 준비 — 번역을 기다리는 동안 재면(읽기·번역 단계) 단계를 그대로 둔다.
                    # 그 뒤에도 사전 맞춤 같은 번역 알림이 와서, 쓰기로 넘겼다가 번역으로 되돌아가 보이지 않게
                    if job.stage in ("preparing", "typesetting"):
                        self._enter(job, "typesetting", "지우고 쓰기")
                elif job.stage == "preparing":  # 처음 한 번만 — 나중에 불러오는 모델(지우기 등)은 단계를 되돌리지 않는다
                    self._enter(job, "preparing", "모델 준비")
            elif phase in _READING:
                substage = {PipelinePhase.DETECTION: "글자 찾기", PipelinePhase.OCR: "글자 읽기"}
                self._enter(job, "reading", substage.get(phase, job.substage or "글자 찾기"))
                if phase == PipelinePhase.DETECTION and event.total:
                    job.batch, job.batches = event.current, event.total  # 읽기 묶음 번호
            elif phase == PipelinePhase.TRANSLATION:
                # 쪽을 읽는 동안 뒤에서 도는 번역 알림(reading)은 단계를 바꾸지 않는다 — 번역 칸에 받은 수만 곁들인다.
                # 의심 대사 확인의 답(review_waiting·review_fixed)은 확인할 대사가 없는 쪽을 먼저 쓰는 동안 오므로,
                # 쓰기가 시작된 뒤에는 번역으로 되돌리지 않는다
                if (event.level == EventLevel.INFO and not extras.get("line_tally") and not extras.get("reading")
                        and job.stage != "typesetting"):
                    self._enter(job, "translating", "번역 요청")
            elif phase == PipelinePhase.PASS2_PAGE:
                self._enter(job, "typesetting", "지우고 쓰기")
                if (event.extras or {}).get("restored_from_disk"):
                    job.pages_skipped += 1  # 전에 끝낸 쪽 — 번호가 책 전체 기준이라 진행 수에 섞지 않는다
                else:
                    if event.total:
                        job.pages_total = event.total  # 이번에 쓸 쪽 수
                    if event.page_name and event.level == EventLevel.INFO:
                        job.pages_done = max(job.pages_done, event.current)
                        if event.elapsed_sec:
                            job.page_seconds.append(float(event.elapsed_sec))
                        job.done_pages.append({"name": event.page_name, "at": time.time()})
            elif phase == PipelinePhase.COMPLETE and "stage_seconds" not in extras:  # 시간 기록은 '자세한 기록'에만
                if event.level == EventLevel.INFO and event.current and event.total:
                    job.message = _DONE_MESSAGES.get(job.mode, "번역을 모두 끝냈습니다.")
                elif text:
                    job.message = text
                    if event.level == EventLevel.ERROR:
                        job.error_kind = "error"  # 시작하지 못하고 끝냈다 — 작업을 오류로 마친다
            job.activity = _activity(job, event, text) or job.activity
            job.version += 1
            self._revision += 1

    @staticmethod
    def _enter(job: Job, stage: str, substage: str):
        if job.stage != stage:
            job.stage = stage
            job.stage_started_at = time.time()
        job.substage = substage


def _translation_left(job: Job) -> int:
    """뒤에서 도는 번역 가운데 아직 받지 못한 묶음 수 (번역 정보가 없으면 0)."""
    return max(0, job.translation["total"] - job.translation["done"]) if job.translation else 0


def _activity(job: Job, event: ProgressEvent, text: str) -> str:
    """파이프라인 알림을 '지금 하는 일' 한 줄로 — 개발용 기록 대신 사용자가 알아듣는 말과 숫자로."""
    phase, extras = event.phase, event.extras or {}
    if phase == PipelinePhase.LOADING_MODELS:
        if event.level != EventLevel.INFO:
            return ""
        if "download" in extras:  # 처음 한 번 모델 파일을 받는 중
            if extras["done_bytes"] >= extras["total_bytes"]:
                return f"{extras['download']}를 받았습니다"
            return (f"모델 파일을 받는 중입니다 ({extras['file_index']}/{extras['file_count']}) {extras['download']} "
                    f"{extras['done_bytes'] / 1e6:.0f} / {extras['total_bytes'] / 1e6:.0f}MB")
        if extras.get("base_font"):  # 책 전체로 정하는 글씨체 판정(font_relative) — 기록 파일을 새로 만들 때만 온다
            return "글씨체를 골랐습니다" if event.current else "책 전체를 보고 글씨체를 고르는 중입니다"
        if job.stage == "typesetting":  # 지우기 모델을 다 불러오면 바로 첫 묶음을 지운다
            return "쪽마다 원래 글자를 지우는 중입니다" if event.current else "글자 지우기를 준비하는 중입니다"
        if job.stage == "preparing":
            if event.current:
                return "모델을 다 불러왔습니다"
            if extras.get("first_load"):  # 서버를 켜고 처음 번역할 때만 모델을 읽는다
                return "모델을 불러오는 중입니다. 처음 한 번은 30초쯤 더 걸립니다"
            return "모델을 불러오는 중입니다"
        return ""  # 번역을 기다리는 동안 미리 불러오는 모델 — '지금 하는 일'은 그대로 둔다
    if phase == PipelinePhase.DETECTION:
        if "bubbles" in extras:
            return f"말풍선 {extras['bubbles']}개와 글자 {extras.get('merged_boxes', 0)}곳을 찾았습니다"
        return f"{extras.get('pages', '')}쪽에서 말풍선과 글자를 찾는 중입니다"
    if phase == PipelinePhase.OCR:
        if "kept" in extras:
            return f"글자 {extras['kept']}곳을 읽었습니다"
        return f"글자 {extras.get('target', '')}곳을 읽고 글씨체를 살피는 중입니다"
    if phase == PipelinePhase.TRANSLATION:
        if extras.get("reading"):
            return ""  # 쪽을 읽는 동안에는 '읽는 중' 문구를 그대로 두고, 번역은 번역 칸에 숫자로 보인다
        if "names_fixed" in extras:
            return f"호칭 표기를 통일했습니다 ({extras['names_fixed']}곳)"
        # 번역을 다 받은 뒤 쓰기 전까지의 다듬기 — 의심 대사 확인과 짧은 번역은 함께 돌아서 끝나는 순서가 바뀔 수 있다.
        # 의심 대사가 없으면 확인 알림은 아예 오지 않는다
        if extras.get("review_started"):
            return f"오역일 수 있는 대사 {extras.get('check_items', 0)}곳을 번역 AI에 다시 확인하는 중입니다"
        if extras.get("review_waiting"):
            return "다시 확인한 대사의 응답을 기다리는 중입니다"
        if "review_fixed" in extras:
            fixed = extras["review_fixed"]
            return f"다시 확인한 대사 가운데 {fixed}곳을 고쳤습니다" if fixed else "다시 확인한 대사에는 고칠 곳이 없었습니다"
        if extras.get("fit_started"):
            return "좁은 말풍선에 맞게 더 짧은 번역을 받는 중입니다"
        if "fit_adopted" in extras:
            return f"좁은 말풍선 {extras['fit_adopted']}곳을 더 짧은 번역으로 바꿨습니다"
        # 줄바꿈 다듬기 — 번역문에서 끊어 읽을 자리를 묻고 받는다
        if "break_lines" in extras:
            left = extras["requests_total"] - extras.get("requests_done", 0)
            return (f"대사 {extras['break_lines']}개의 줄바꿈 위치를 번역 AI에 물어보는 중입니다" if left > 0
                    else "줄바꿈 위치를 모두 받았습니다")
        if "break_answered" in extras:
            return (f"대사 {extras['break_marked']}개의 줄바꿈 위치를 받았습니다" if extras["break_answered"]
                    else "새로 물어볼 대사가 없어 글자만 다시 씁니다")
        if "requests_total" in extras:  # 쪽을 다 읽고 남은 번역만 기다리는 중
            left = extras["requests_total"] - extras.get("requests_done", 0)
            return f"남은 번역 {left}묶음을 기다리는 중입니다" if left > 0 else "번역을 다 받았습니다"
        if "texts" in extras:
            return f"대사 {extras['texts']}개의 번역을 요청했습니다. 응답을 기다리는 중입니다"
        if "missing_retry" in extras:
            return "번역에서 빠진 대사를 다시 요청하는 중입니다"
        if "failed_retry" in extras:
            return "지난번에 번역을 못 받은 대사를 다시 요청하는 중입니다"
        return ""
    if phase == PipelinePhase.PASS1_BATCH and event.level == EventLevel.INFO and "pages" in extras:
        return f"{event.current}번째 묶음({extras['pages']}쪽)을 읽었습니다"  # 번역은 뒤에서 따로 돈다
    if phase == PipelinePhase.SAVING_JSON:
        return "번역을 저장했습니다"
    if phase == PipelinePhase.PASS2_PAGE and event.level == EventLevel.INFO:
        if not event.page_name:
            if _translation_left(job):  # 남은 번역을 기다리는 동안 번역을 받은 쪽부터 쓴다
                return "번역을 받은 쪽부터 지우고 쓰는 중입니다"
            if event.current:
                # 의심 대사 확인 답을 받은 뒤 나머지 — 먼저 쓴 쪽 뒤로 이어 센다. 먼저 쓴 쪽 가운데 답으로 대사가 바뀐
                # 쪽은 다시 써서 번호가 그만큼 앞에서 시작한다 (진행 수는 이미 센 데서 줄지 않는다)
                left, redo = job.pages_total - job.pages_done, job.pages_done - event.current
                if redo > 0:
                    return (f"남은 {left}쪽을 쓰고, 대사가 바뀐 {redo}쪽을 다시 쓰는 중입니다" if left > 0
                            else f"대사가 바뀐 {redo}쪽을 다시 쓰는 중입니다")
                return f"남은 {left}쪽을 마저 쓰는 중입니다" if left > 0 else ""
            return "쪽마다 원래 글자를 지우는 중입니다"
        if extras.get("restored_from_disk"):
            return f"전에 끝낸 {job.pages_skipped}쪽은 건너뜁니다"
        return f"지금까지 {job.pages_skipped + job.pages_done}쪽을 끝냈습니다"  # 화면의 'N / M쪽'과 같은 수
    if phase == PipelinePhase.COMPLETE and job.message:
        return job.message
    return ""


jobs = JobManager()
