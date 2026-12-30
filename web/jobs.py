"""번역 작업 — 한 번에 하나만 돈다. 파이프라인을 따로 스레드에서 돌리고, 진행 알림을 화면이 그대로
그릴 수 있는 '지금 상태'(단계·묶음·쪽 수·남은 시간·알림·기록)로 모아 둔다.

화면은 이 상태를 SSE로 받아 다시 그리기만 한다. 브라우저를 닫았다 열어도 상태는 여기 남아 있다.
대기열은 파일(queue.json)에도 적어 두어 프로그램을 껐다 켜도 남는다.
"""
import json
import logging
import os
import threading
import time
import traceback
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src import config, model_files, translation_cli
from src.checkpoint import CheckpointUnreadable
from src.page_source import ArchiveError
from src.progress import EventLevel, GpuMemoryShort, PipelinePhase, ProgressEvent
from src.utils import read_json_to_rewrite, replace_file
from web import library, windows
from web.state import app_state

logger = logging.getLogger(__name__)

# 1단계(읽기)의 세부 단계 — 번역을 다 받은 뒤 오는 '저장'(SAVING_JSON)은 단계를 되돌리지 않게 뺀다
_READING = {PipelinePhase.DETECTION, PipelinePhase.OCR, PipelinePhase.PASS1_BATCH}
_LOG_LIMIT = 300
# 번역하지 않는 실행 방식이 끝났을 때의 문구
_DONE_MESSAGES = {"retypeset": "글자를 다시 썼습니다.", "rebreak": "줄바꿈을 다듬어 다시 썼습니다.",
                  "retranslate": "고른 쪽을 다시 번역했습니다.", "reread": "고른 쪽을 글 찾기부터 다시 번역했습니다."}
_NOTICE_LIMIT = 30
# 실행 방식 — 이어서 번역, 처음부터 다시 번역, 글자만 다시 쓰기, 줄바꿈 다듬기 (pipeline.RunMode)
RUN_MODES = ("resume", "fresh", "retypeset", "rebreak")
# 대기열에만 있는 실행 방식 — 고친 대사가 아직 그림에 들어가지 않은 쪽만 다시 쓴다. 어느 쪽인지는 차례가 왔을 때 결과 폴더의
# 기록에서 읽으므로(library.pages_to_redraw), 기다리는 동안 더 고친 쪽도 함께 쓴다
EDITED = "edited"
# 고른 쪽만 다시 번역하는 실행 방식 — 번역만 새로 받거나(retranslate) 글 찾기부터 다시 한다(reread)
PAGE_MODES = ("retranslate", "reread")
QUEUE_PATH = os.path.join(library.ROOT, "queue.json")
_CODE_DIRS = {os.path.normcase(os.path.normpath(os.path.join(library.ROOT, folder))) for folder in ("", "src", "web")}
_SKIPPED_LIMIT = 50
# 대기열을 멈춘 까닭 — 화면에 그대로 보인다
_PAUSED_BY_USER = "대기열을 멈췄습니다."
_PAUSED_BY_RESTART = "프로그램을 다시 시작해 이전 대기열을 멈춘 상태로 불러왔습니다."
_PAUSED_NO_ANSWER = ("번역 AI가 응답하지 않아 대기열을 멈췄습니다. 사용량 한도에 도달했거나 연결이 끊겼을 수 있습니다. "
                     "잠시 뒤 ‘대기열 계속하기’를 누르세요.")
_NO_DRIVE = "원본이 있는 드라이브({})를 찾지 못했습니다. 드라이브를 연결한 뒤 다시 시도하세요."
_NO_ROOM = "번역본을 저장하는 드라이브({})에 공간이 부족합니다. 공간을 비운 뒤 다시 시도하세요."
_MOVED_AWAY = ("작업하는 동안 번역본 폴더의 이름이나 자리가 바뀌었거나 폴더가 지워져 멈췄습니다. 책장에 이 책이 남아 있으면 ‘이어서 번역’을 눌러 "
               "이어서 하세요.")
_PAUSED_NOT_READY = "다음 책을 시작하지 못해 대기열을 멈췄습니다. 잠시 뒤 ‘대기열 계속하기’를 누르세요."
# 묶음을 이만큼 잇달아 하나도 못 받으면 번역 AI가 답하지 않는 것으로 본다 — 한 묶음만 거절당한 책 때문에 멈추지 않게
_NO_ANSWER_BATCHES = 2
# 고른 쪽을 다시 번역하는 일이 그 쪽에서 끝나지 못한 까닭
_NOT_RECEIVED = "새 번역을 다 받지 못해 전의 번역을 그대로 두었습니다. 잠시 뒤 다시 시도하세요."
_NOT_DRAWN = "새 번역은 저장했지만 아직 그림에 쓰지 못했습니다. 책 화면의 ‘고친 쪽 다시 쓰기’를 누르세요."
_LINES_LEFT = "새 번역은 저장했지만 번역하지 못한 대사가 남아 그림에 쓰지 못했습니다. ‘이어서 번역’을 누르면 남은 대사만 다시 요청합니다."
# 다음 책도 똑같이 실패할 오류 — 대기열을 멈춘다
_STOPPING_ERRORS = ("translation_unavailable", "model_download", "drive_missing", "disk_full", "gpu_memory")


def _no_room(book: dict) -> str:
    return _NO_ROOM.format(os.path.splitdrive(book["output_dir"])[0])


class NotNow(Exception):
    """차례가 온 책을 지금은 시작할 수 없다 — 대기열을 멈추고 이 글을 까닭으로 보인다."""


@dataclass(eq=False)
class Waiting:
    """대기열에서 차례를 기다리는 책 — 책 전체 작업은 한 권에 하나만 선다."""
    book_id: str
    mode: str
    pages: Tuple[str, ...] = ()  # 다시 번역할 쪽 (PAGE_MODES일 때만)
    now: bool = False            # 대기열이 멈춰 있어도 할 일인지 — 방금 화면에서 시킨 쪽

    def record(self) -> dict:
        return {"book_id": self.book_id, "mode": self.mode, **({"pages": list(self.pages)} if self.pages else {})}


class Job:
    def __init__(self, book: dict, mode: str, pages: Optional[List[str]] = None):
        self.book_id = book["id"]
        self.title = book["title"]
        self.mode = mode
        self.pages = list(pages or [])   # 고른 쪽만 다시 쓰거나 다시 번역할 때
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
        self.no_answer = False            # 마지막으로 끝난 번역 묶음의 대사를 하나도 못 받았는지
        self.refusal = ""                 # 번역 AI가 마지막으로 보낸 오류 문장
        self.kept_last = False            # 새 번역을 하나도 받지 못해 전의 번역본을 그대로 두었는지
        self.replaced: Dict[str, bool] = {}  # 대사집을 새 번역으로 바꾼 쪽 — {쪽 이름: 전의 번역이 남아 되돌릴 수 있는지}
        self.why_left: Dict[str, str] = {}   # 고른 쪽 가운데 끝내지 못한 쪽 — {쪽 이름: 까닭}
        self.put_back = False             # 멈추면 대기열 맨 앞에 되돌릴지 (대기열까지 모두 멈출 때)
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
            "done_pages": list(self.done_pages), "notices": self.notices[-_NOTICE_LIMIT:],
            "log": self.log[-_LOG_LIMIT:], "message": self.message, "error_kind": self.error_kind,
            "activity": self.activity, "translation": self.translation, "download": self.download,
            "version": self.version,
        }


def _error_place(error: Exception) -> str:
    """오류의 종류와 난 곳(프로그램 코드의 파일 이름과 줄) — 오류 내용에는 대사나 폴더 경로가 섞일 수 있어 넣지 않는다."""
    frames = traceback.extract_tb(error.__traceback__)
    own = [frame for frame in frames if os.path.normcase(os.path.dirname(frame.filename)) in _CODE_DIRS]
    return " ".join([type(error).__name__, *(f"{os.path.basename(frame.filename)}:{frame.lineno}" for frame in own[-1:])])


def _left_to_do(job: Job) -> Waiting:
    """끝내지 못한 작업을 마저 할 일 — 준비를 마친 뒤에는 이미 한 데를 버리지 않게 이어서 번역으로 한다 (줄바꿈 다듬기는 다시 하면
    이어진다). 고른 쪽의 새 번역을 저장한 뒤에는 글자만 마저 쓴다."""
    if job.pages:
        asking = job.mode in PAGE_MODES and not job.replaced
        return Waiting(job.book_id, job.mode, tuple(job.pages)) if asking else Waiting(job.book_id, EDITED)
    again = job.stage == "preparing" or job.mode == "rebreak" or job.kept_last
    return Waiting(job.book_id, job.mode if again else "resume")


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.current: Optional[Job] = None  # 마지막 작업 — 끝난 뒤에도 화면에 결과를 보인다
        self.queue: List[Waiting] = []  # 지금 작업이 끝나면 맨 앞부터 시작한다
        # 대기열을 멈춘 까닭 (멈추지 않았으면 빈 글) — 멈춘 동안에도 고친 쪽만 다시 쓰는 일(번역 AI를 쓰지 않고 짧다)과 방금 시킨
        # 쪽을 다시 번역하는 일은 한다
        self.paused = ""
        self.skipped: List[Dict] = []  # 끝내지 못하고 넘어간 책 {book_id, title, message} — 사용자가 닫을 때까지 보인다
        # 다시 번역하게 한 쪽마다 마지막 결과 {book_id, page, revision 결과가 나온 판 번호, ok, message, kept 되돌릴 수 있는지}
        self.page_results: List[Dict] = []
        self._queue_version = 0
        self._revision = 0  # 작업이나 대기열이 바뀔 때마다 는다 — 화면에 새 상태를 보낼지 정한다
        self._claim: Optional[Waiting] = None  # 시작하려고 책 정보를 읽고 있는 항목 — 그사이 대기열에서 빠지면 비운다
        self._active: Optional[Job] = None  # 돌고 있는 작업
        self._memory_short = ""  # 바로 앞에서 그래픽카드 메모리가 부족해 멈춘 책
        self._unanswered = 0  # 잇달아 하나도 못 받은 번역 묶음 수 (책이 바뀌어도 이어 센다)
        self._save_lock = threading.Lock()
        self._saved = self._record_locked()  # 파일에 적은 마지막 대기열

    def snapshot_with_revision(self, after_revision: Optional[int] = None) -> Tuple[int, Optional[dict]]:
        """(지금 판 번호, 상태) — after_revision 뒤로 바뀐 것이 없으면 상태는 None. 상태는 {job 마지막 작업(없으면 None),
        queue 기다리는 책, paused 대기열을 멈춘 까닭, skipped 넘어간 책, page_results 다시 번역한 쪽의 결과, revision}."""
        with self._lock:
            revision = self._revision
            if revision == after_revision:
                return revision, None
            job = deepcopy(self.current.snapshot()) if self.current else None
            queue, paused, skipped, results = self.queue.copy(), self.paused, self.skipped.copy(), self.page_results.copy()
        return revision, {"job": job, "queue": self._queue_view(queue, bool(paused)), "paused": paused, "skipped": skipped,
                          "page_results": results, "revision": revision}

    def snapshot(self) -> dict:
        return self.snapshot_with_revision()[1]

    def active_book_ids(self) -> Tuple[Optional[str], List[str]]:
        """상태 검사에는 제목이나 작업 기록이 필요 없다."""
        with self._lock:
            running = self._active.book_id if self._active else None
            return running, [item.book_id for item in self.queue]

    def translating(self, book_id: str) -> bool:
        """이 책의 대사집을 새로 쓰는 작업이 도는 중인지 — 글자만 다시 쓰는 동안에는 대사집이 그대로라 다른 쪽을 고칠 수 있다."""
        with self._lock:
            return self._active is not None and self._active.book_id == book_id and self._active.mode != "retypeset"

    def revision(self) -> int:
        with self._lock:
            return self._revision

    def version(self) -> Tuple[int, int]:
        with self._lock:
            return self.current.version if self.current else -1, self._queue_version

    def is_running(self) -> bool:
        return app_state.is_running

    # ── 대기열 ──

    @staticmethod
    def _queue_view(queue: List[Waiting], paused: bool) -> List[dict]:
        if not queue:
            return []
        books = library.books_by_id()
        out = []
        for item in queue:
            book = books.get(item.book_id)
            out.append({"book_id": item.book_id, "title": book["title"] if book else item.book_id, "mode": item.mode,
                        "pages": list(item.pages),
                        "held": paused and item.mode != EDITED and not item.now})  # 대기열을 다시 돌려야 차례가 온다
        return out

    def _record_locked(self) -> dict:
        return {"running": _left_to_do(self._active).record() if self._active else None,
                "items": [item.record() for item in self.queue], "paused": self.paused, "skipped": self.skipped.copy()}

    def _save(self):
        """대기열을 파일에 적는다 — 바뀐 것이 없으면 쓰지 않는다. 적지 못해도 작업은 이어 간다."""
        with self._save_lock:
            with self._lock:
                record = self._record_locked()
            if record == self._saved:
                return
            try:
                with open(QUEUE_PATH + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(record, f, ensure_ascii=False, indent=1)
                replace_file(QUEUE_PATH + ".tmp", QUEUE_PATH)
                self._saved = record
            except OSError:
                logger.warning("대기열을 파일에 저장하지 못했습니다.")

    def restore(self):
        """프로그램을 켤 때 전의 대기열을 불러온다 — 돌던 책은 맨 앞에 세우고, 저절로 시작하지 않게 멈춰 둔다."""
        try:
            record = read_json_to_rewrite(QUEUE_PATH)
        except OSError:
            logger.warning("이전 대기열을 읽지 못했습니다.")
            return
        if not isinstance(record, dict):
            return
        items, skipped = record.get("items"), record.get("skipped")
        with self._lock:
            for item in [record.get("running"), *(items if isinstance(items, list) else [])]:
                if not isinstance(item, dict) or not isinstance(item.get("book_id"), str):
                    continue
                pages = item.get("pages")
                pages = tuple(name for name in pages if isinstance(name, str)) if isinstance(pages, list) else ()
                if item.get("mode") in (*RUN_MODES, EDITED):
                    self.queue.append(Waiting(item["book_id"], item["mode"]))
                elif item.get("mode") in PAGE_MODES and pages:
                    same = next((i for i in self.queue if (i.book_id, i.mode) == (item["book_id"], item["mode"])), None)
                    if same:  # 돌던 쪽과 기다리던 쪽을 한 줄로
                        same.pages = tuple(dict.fromkeys(same.pages + pages))
                    else:
                        self.queue.append(Waiting(item["book_id"], item["mode"], pages))
            self.skipped = [item for item in (skipped if isinstance(skipped, list) else [])
                            if isinstance(item, dict) and all(isinstance(item.get(key), str)
                                                              for key in ("book_id", "title", "message"))]
            self.paused = str(record.get("paused") or _PAUSED_BY_RESTART)
            self._queue_changed_locked()
        self._save()

    def _queue_changed_locked(self):
        if not self.queue:
            self.paused = ""
        self._queue_version += 1
        self._revision += 1

    def _books_wait_locked(self) -> bool:
        """고친 쪽만 다시 쓰는 일 말고 기다리는 일이 있는지."""
        return any(item.mode != EDITED for item in self.queue)

    def _drop_locked(self, item: Waiting):
        self.queue.remove(item)
        if self._claim is item:
            self._claim = None

    def _drop_covered_locked(self, book_id: str, mode: str):
        """책 전체 작업이 대신하는 기다리는 일을 뺀다 — 고른 쪽을 다시 번역하는 일은 책을 처음부터 다시 번역할 때만."""
        for item in [item for item in self.queue if item.book_id == book_id and (item.mode not in PAGE_MODES or mode == "fresh")]:
            self._drop_locked(item)

    def _forget_skipped_locked(self, book_id: str):
        self.skipped = [item for item in self.skipped if item["book_id"] != book_id]

    def _skip_locked(self, book_id: str, title: str, message: str):
        self._forget_skipped_locked(book_id)
        self.skipped = [*self.skipped, {"book_id": book_id, "title": title, "message": message}][-_SKIPPED_LIMIT:]

    def _tell_pages_locked(self, book_id: str, pages, told):
        """다시 번역하게 한 쪽들의 결과를 적는다 — told(쪽 이름)는 (끝냈는지, 안내, 되돌릴 수 있는지)."""
        rest = [r for r in self.page_results if r["book_id"] != book_id or r["page"] not in pages]
        for name in pages:
            ok, message, kept = told(name)
            rest.append({"book_id": book_id, "page": name, "revision": self._revision + 1, "ok": ok, "message": message,
                         "kept": kept})
        self.page_results = rest[-_SKIPPED_LIMIT:]

    def _put_back_locked(self, job: Job):
        """끝내지 못한 책을 대기열 맨 앞에 되돌린다."""
        if job.pages:
            return  # 고친 쪽은 결과 폴더의 기록에 남아 있고, 다시 번역하던 쪽은 전의 번역이 그대로 있다
        left = _left_to_do(job)
        self._drop_covered_locked(job.book_id, left.mode)
        self.queue.insert(0, left)

    def enqueue(self, books: List[dict], mode: str) -> int:
        """책들을 대기열에 세우고 새로 세운 권 수를 돌려준다. 지금 작업이 없으면 맨 앞부터 바로 시작한다.

        책 전체 작업은 뒤에 선다 (돌고 있거나 이미 기다리는 책은 뺀다). 대기열을 멈춰 두었으면 방금 시킨 책을 맨 앞에 세우고
        대기열을 다시 돌린다 — 번역 AI가 응답하지 않아 멈춘 책 뒤에서 기다리지 않게. 고친 쪽만 다시 쓰는
        일(EDITED)은 금방 끝나므로 책 전체 작업보다 앞에 서고, 그 책이 도는 중이어도 선다 — 도는 사이에 고친 쪽이 있을 수 있다.
        책 전체 작업은 고친 쪽도 함께 다시 쓰므로 한 책이 둘 다 서지는 않는다 — 대기열이 멈춰 있어 언제 할지 모를 때만 따로
        선다."""
        with self._lock:
            running = self._active.book_id if self._active and not self._active.pages else None  # 책 전체를 하는 중인 책
            added, paused = 0, self.paused
            for book in books:
                if library.is_moving(book["id"]):
                    continue
                waiting = [item for item in self.queue if item.book_id == book["id"]]
                if mode == EDITED:
                    if any(item.mode == EDITED or (item.mode in RUN_MODES and not self.paused) for item in waiting):
                        continue
                    ahead = next((i for i, item in enumerate(self.queue) if item.mode != EDITED), len(self.queue))
                    self.queue.insert(ahead, Waiting(book["id"], mode))
                else:
                    if book["id"] == running or any(item.mode in RUN_MODES for item in waiting):
                        continue
                    self._drop_covered_locked(book["id"], mode)
                    self.queue.insert(added if paused else len(self.queue), Waiting(book["id"], mode))
                    self._forget_skipped_locked(book["id"])
                added += 1
            if added and mode != EDITED:
                self.paused = ""
            self._queue_changed_locked()
        self._save()
        self._start_next()
        return added

    def enqueue_pages(self, book: dict, mode: str, names) -> Optional[int]:
        """이 책에서 고른 쪽만 다시 번역하게 세우고 그때의 판 번호를 돌려준다 — 결과(page_results)는 이보다 큰 번호로 나온다. 책 전체
        작업보다 앞에 서고 대기열이 멈춰 있어도 하며, 같은 책의 같은 일이 이미 기다리면 쪽을 보탠다. 지금 바로 그 일을 하고 있는
        쪽은 두 번 하지 않는다. mode는 PAGE_MODES. 폴더를 옮기는 중이면 None."""
        with self._lock:
            if library.is_moving(book["id"]):
                return None
            active = self._active
            doing = set()
            if active and (active.book_id, active.mode) == (book["id"], mode) and not app_state.stop_requested:
                doing = set(active.pages).difference(page["name"] for page in active.done_pages)
            names = [name for name in dict.fromkeys(names) if name not in doing]
            if not names:
                return self._revision
            for item in [item for item in self.queue if item.book_id == book["id"] and item.mode in PAGE_MODES]:
                rest = [name for name in item.pages if name not in names]
                if item.mode == mode:
                    names = rest + names
                if item.mode == mode or not rest:
                    self._drop_locked(item)
                else:  # 옛 쪽 목록으로 시작하려던 참이면 새 목록으로 다시 고르게 새 항목으로 바꾼다
                    self.queue[self.queue.index(item)] = Waiting(item.book_id, item.mode, tuple(rest), item.now)
            ahead = next((i for i, item in enumerate(self.queue) if item.mode in RUN_MODES), len(self.queue))
            self.queue.insert(ahead, Waiting(book["id"], mode, tuple(names), now=True))
            self._forget_skipped_locked(book["id"])
            self._queue_changed_locked()
            asked = self._revision
        self._save()
        self._start_next()
        return asked

    def dequeue(self, book_ids, mode: str = ""):
        """이 책들을 대기열에서 뺀다 — mode를 주면 그 방식으로 기다리는 것만."""
        with self._lock:
            for item in [item for item in self.queue if item.book_id in book_ids and mode in ("", item.mode)]:
                self._drop_locked(item)
            self._queue_changed_locked()
        self._save()
        self._start_next()

    def forget(self, book_ids):
        """책장에서 뺀 책들을 대기열과 끝내지 못한 책의 알림에서 지운다."""
        with self._lock:
            for book_id in book_ids:
                self._forget_skipped_locked(book_id)
        self.dequeue(book_ids)

    def clear_queue(self):
        with self._lock:
            self._claim = None
            self.queue.clear()
            self._queue_changed_locked()
        self._save()

    def reorder(self, order: List[Tuple[str, str]]):
        """기다리는 것을 이 (책, 방식) 순서대로 다시 세운다 — 적지 않은 것은 있던 순서대로 뒤에 선다."""
        place = {key: i for i, key in enumerate(order)}
        with self._lock:
            self.queue.sort(key=lambda item: place.get((item.book_id, item.mode), len(place)))
            self._queue_changed_locked()
        self._save()

    def resume(self):
        """멈춰 둔 대기열을 맨 앞부터 다시 시작한다."""
        with self._lock:
            self.paused = ""
            self._queue_changed_locked()
        self._save()
        self._start_next()

    def wake(self):
        """작업을 막던 일이 끝났다 — 기다리는 책이 있으면 맨 앞부터 시작한다."""
        with self._lock:
            self._revision += 1
        self._start_next()

    def dismiss_skipped(self):
        with self._lock:
            self.skipped = []
            self._revision += 1
        self._save()

    def waiting(self) -> List[Tuple[str, str]]:
        """기다리는 (책 id, 작업 방식)들."""
        with self._lock:
            return [(item.book_id, item.mode) for item in self.queue]

    @staticmethod
    def _prepare(item: Waiting) -> Tuple[Optional[dict], Optional[Job], str]:
        """차례가 온 (책, 그 작업, 건너뛰는 까닭). 책장에서 뺀 책이거나 다시 쓸 쪽이 없으면 작업도 까닭도 없다.
        책이 보이지 않는데 책장에 읽지 못한 곳이 있으면 LibraryError, 원고가 있는 드라이브가 없거나 번역본을 저장할
        공간이 부족하면 NotNow."""
        book = library.get_book(item.book_id)
        if book is None:
            library.check_readable()  # 읽지 못한 책을 없는 책으로 여기지 않게
            book = library.get_book(item.book_id)
        if book is None:
            return None, None, ""
        if not library.has_source(book):
            drive = library.missing_drive(book)
            if drive and item.mode != EDITED:
                raise NotNow(f"대기열을 멈췄습니다. {_NO_DRIVE.format(drive)}")
            return book, None, "원본을 찾지 못해 건너뛰었습니다."
        if library.lacks_room(book):
            if item.mode != EDITED:  # 다음 책도 대개 같은 드라이브에 저장한다
                raise NotNow(f"대기열을 멈췄습니다. {_no_room(book)}")
            return book, None, "번역본을 저장할 공간이 부족해 건너뛰었습니다."
        if item.mode != EDITED:
            return book, Job(book, item.mode, item.pages), ""
        pages = library.pages_to_redraw(book)
        return book, Job(book, "retypeset", pages) if pages else None, ""

    def _next_locked(self) -> Optional[Waiting]:
        return next((item for item in self.queue if not self.paused or item.mode == EDITED or item.now), None)

    def _start_next(self):
        """다음 차례의 책을 시작한다 — 책 정보는 잠금을 풀고 읽고, 그사이 차례가 바뀌었으면 다시 고른다."""
        while True:
            with self._lock:
                item = self._next_locked()
                if item is None or self._claim is not None or self._active or app_state.is_running:
                    return
                self._claim = item
            try:
                book, job, skip = self._prepare(item)
            except Exception as error:  # noqa: BLE001
                logger.error("대기열에서 작업을 준비하지 못했습니다.")
                with self._lock:
                    if self._claim is item:
                        self._claim = None
                self._pause(str(error) if isinstance(error, NotNow)
                            else f"대기열을 멈췄습니다. {error}" if isinstance(error, library.LibraryError)
                            else _PAUSED_NOT_READY)
                return
            with self._lock:
                if self._claim is not item:
                    continue
                self._claim = None
                if self._next_locked() is not item:
                    continue
                if library.is_moving(item.book_id):  # 다 옮기면 wake가 다시 부른다
                    return
                if job is not None and not self._activate_locked(job):
                    return
                self.queue.remove(item)
                if skip:
                    self._skip_locked(item.book_id, book["title"], skip)
                    self._tell_pages_locked(item.book_id, item.pages, lambda name: (False, skip, False))
                self._queue_changed_locked()
            self._save()
            if job is None:
                continue
            try:
                launched = self._launch(job)
            except Exception:  # noqa: BLE001 — 실패한 작업은 이미 종료 상태다.
                self._pause(_PAUSED_NOT_READY)
                return
            if launched:
                if item.mode != EDITED:
                    try:
                        library.touch(item.book_id)
                    except Exception:  # noqa: BLE001 — 이미 시작된 작업은 이 갱신의 성공 여부와 별개다.
                        logger.error("작업 시작 뒤 최근 사용 상태를 갱신하지 못했습니다.")
                return

    def _pause_locked(self, reason: str):
        self.paused = reason
        for item in self.queue:
            item.now = False

    def _pause(self, reason: str):
        with self._lock:
            self._pause_locked(reason)
            self._queue_changed_locked()
        self._save()

    def _activate_locked(self, job: Job) -> bool:
        """job을 돌고 있는 작업으로 삼는다 — 다른 작업이 돌고 있으면 False. 잠금을 잡고 부른다."""
        if self._active or not app_state.acquire():
            return False
        config.apply_chosen()
        self._active = self.current = job
        self._revision += 1
        return True

    def settings_chosen(self):
        """화면에서 설정을 바꿨다 — 도는 작업이 없으면 바로 쓰고, 있으면 그 작업이 끝난 뒤에 쓴다."""
        with self._lock:
            if self._active is None:
                config.apply_chosen()

    def start(self, book: dict, mode: str) -> Job:
        """책 하나의 작업을 시작한다. 다른 작업이 돌고 있으면 RuntimeError."""
        job = Job(book, mode)
        with self._lock:
            if library.is_moving(job.book_id):
                raise RuntimeError("번역본 폴더를 옮기는 중입니다. 끝난 뒤에 다시 시도하세요.")
            if self._claim is not None or not self._activate_locked(job):
                raise RuntimeError("다른 작업을 하는 중입니다. 끝나거나 멈춘 뒤에 다시 시도하세요.")
            self._drop_covered_locked(job.book_id, mode)
            self._forget_skipped_locked(job.book_id)
            self._queue_changed_locked()
        self._save()
        if not self._launch(job):
            self._start_next()
        return job

    def _launch(self, job: Job) -> bool:
        """자리를 잡은 작업의 스레드를 띄운다 — 그 전에 멈춰 달라고 했으면 멈춘 것으로 끝내고 False. 자리를 잡은 뒤에는 책의
        폴더가 바뀌지 않으므로, 준비하는 사이에 이름이나 자리가 바뀌었을 수 있는 책 정보는 여기서 다시 읽는다."""
        try:
            book = library.get_book(job.book_id)
            if book is None:
                self._complete(job, "error", "책장에서 뺀 책이라 번역을 시작하지 않았습니다.", "error")
                return False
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

    def stop(self, skip: bool = False) -> bool:
        """지금 작업을 멈춘다. skip이면 이 책만 멈추고 대기열의 다음 책으로 넘어간다. 아니면 대기열도 멈춰 두고, 기다리는
        책이 있으면 멈춘 책을 맨 앞에 되돌려 계속하기를 누르면 이 책부터 이어서 한다."""
        with self._lock:
            stopped = app_state.request_stop() if self._active is not None else False
            if not skip:
                for item in [item for item in self.queue if item.mode == EDITED]:
                    self._drop_locked(item)  # 멈춘 뒤에 저절로 시작하지 않게 — 고친 쪽은 결과 폴더의 기록에 남아 있다
                if self._active is not None:
                    self._active.put_back = self._books_wait_locked()
                self._pause_locked(self.paused or _PAUSED_BY_USER)
            self._queue_changed_locked()
            if self.current:
                self.current.version += 1
        self._save()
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
            windows.keep_awake()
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
        except GpuMemoryShort as e:
            logger.error("그래픽카드 메모리가 부족합니다.")
            failure = "error", str(e), "gpu_memory", None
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
                outcome = failure or self._job_outcome(job, book)
                if outcome[0] in ("error", "incomplete"):
                    outcome = self._outside_cause(book) or outcome
                self._complete(job, *outcome)
            finally:
                self._complete(job, "error", "", "error")
        self._start_next()

    @staticmethod
    def _outside_cause(book: dict):
        """끝내지 못한 까닭이 책의 내용이 아니라 드라이브나 폴더에 있으면 그 끝난 상태, 아니면 None."""
        drive = library.missing_drive(book)
        if drive:
            return "error", _NO_DRIVE.format(drive), "drive_missing"
        if not os.path.isdir(book["output_dir"]):
            return "error", _MOVED_AWAY, "error"
        return ("error", _no_room(book), "disk_full") if library.lacks_room(book) else None

    @staticmethod
    def _stopped_message(job: Job) -> str:
        if job.mode in PAGE_MODES:
            return ("멈췄습니다. 새 번역은 저장되어 있고, 글자는 아직 다시 쓰지 않았습니다." if job.replaced
                    else "멈췄습니다. 전의 번역을 그대로 두었습니다.")
        if job.pages:
            return "멈췄습니다. 고친 대사는 저장되어 있습니다."
        if job.kept_last:
            return "멈췄습니다. 아직 받은 번역이 없어 전의 번역본을 그대로 두었습니다."
        return ("멈췄습니다. 메뉴의 ‘줄바꿈 다듬기’를 다시 누르면 이어서 합니다." if job.mode == "rebreak"
                else "멈췄습니다. ‘이어서 번역’을 누르면 멈춘 곳부터 다시 합니다.")

    def _failure(self, job: Job, error: Exception):
        """예상하지 못한 오류를 끝난 상태 (상태, 안내, 오류 종류, 기록에 남길 줄)로."""
        place = _error_place(error)
        logger.error("작업 실행 중 오류가 발생했습니다: %s", place)
        again = "메뉴의 ‘줄바꿈 다듬기’로" if job.mode == "rebreak" else "‘이어서 번역’으로"
        if job.mode in PAGE_MODES:
            saved = "새 번역은 저장되어 있으니 책 화면의 ‘고친 쪽 다시 쓰기’로" if job.replaced else "전의 번역은 그대로 있으니"
        else:
            saved = f"진행한 곳까지는 저장되어 있으니 {again}"
        cause = (str(error) if isinstance(error, ArchiveError) else
                 "파일을 읽거나 쓰지 못해 멈췄습니다. 다른 프로그램에서 열어 두었다면 닫으세요."
                 if isinstance(error, PermissionError) else "작업이 예상치 못하게 멈췄습니다.")
        message = f"{cause} {saved} 다시 시도하세요. 또 멈추면 ‘자세한 기록’의 마지막 줄을 확인하세요."
        return "error", message, "error", (f"작업 중 내부 오류가 발생했습니다({place}). 다시 시도해도 반복되면 멈춘 작업 단계와 함께 "
                                           "이 메시지를 알려주세요.")

    def _job_outcome(self, job: Job, book: dict):
        """오류 없이 돌아온 작업의 끝난 상태 — 번역을 못 받은 쪽은 식자하지 않으므로 책 전체로(쪽만 다시 쓸 때는 이번에 그
        쪽들을 모두 새로 썼는지로) 본다."""
        with self._lock:
            stopped, kind = app_state.stop_requested, job.error_kind
            written = {page["name"] for page in job.done_pages}
        if stopped:
            return "stopped", self._stopped_message(job)
        if kind:
            return "error", ""
        if job.kept_last:
            message = (_NOT_RECEIVED if job.mode in PAGE_MODES
                       else "새로 번역한 대사가 하나도 없어 전의 번역본을 그대로 두었습니다.")
            return "error", _with_refusal(message, job), "error"
        left = [name for name in job.pages if name not in written]
        if left and job.mode in PAGE_MODES:
            part = f"고른 {len(job.pages)}쪽 가운데 {len(left)}쪽은 끝내지 못했습니다. " if len(job.pages) > 1 else ""
            job.why_left = self._why_left(job, book, left)
            return "incomplete", part + job.why_left[left[0]]
        try:
            finished = not left if job.pages else library.book_state(book)["status"] == "done"
            return "done" if finished else "incomplete", ""
        except Exception as e:  # noqa: BLE001 — 끝난 상태를 읽지 못해도 잠금은 푼다
            logger.error("작업 결과 상태를 확인하지 못했습니다.")
            return "incomplete", ""

    @staticmethod
    def _why_left(job: Job, book: dict, left: List[str]) -> Dict[str, str]:
        """다시 번역하게 했지만 끝내지 못한 쪽마다의 까닭."""
        try:
            waiting = {page["name"] for page in library.book_state(book)["pages"] if page["failed_lines"]}
        except Exception:  # noqa: BLE001 — 까닭을 가리지 못해도 작업은 끝낸다
            logger.error("끝내지 못한 쪽의 상태를 확인하지 못했습니다.")
            waiting = set()
        return {name: _NOT_RECEIVED if name not in job.replaced else _LINES_LEFT if name in waiting else _NOT_DRAWN
                for name in left}

    def _complete(self, job: Job, status: str, message: str, error_kind=None, detail=None):
        """작업을 끝낸다 — 두 번 불러도 처음 것만 남는다. 다음 책도 똑같이 실패할 오류면 이 책을 대기열 맨 앞에 되돌리고
        대기열을 멈춘다. 이 책만의 오류나 같은 책에서 거듭된 메모리 부족이면 넘어간 책으로 적어 둔다."""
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
            if job.mode in PAGE_MODES:
                written = {page["name"] for page in job.done_pages}
                why = job.why_left if status == "incomplete" else {}
                self._tell_pages_locked(job.book_id, job.pages, lambda name: (
                    name in written, "" if name in written else why.get(name, job.message),
                    job.replaced.get(name, False)))
            pause, short = "", job.error_kind == "gpu_memory"
            if job.error_kind in _STOPPING_ERRORS and not (short and self._memory_short == job.book_id):
                pause = f"대기열을 멈췄습니다. {job.message}"
            elif status in ("incomplete", "error") and job.no_answer and self._unanswered >= _NO_ANSWER_BATCHES:
                pause = _with_refusal(_PAUSED_NO_ANSWER, job)
            self._memory_short = job.book_id if short else ""
            if self.queue:  # 다음 일이 이 작업의 결과를 화면에서 밀어내기 전에 남긴다
                if pause or (status == "stopped" and job.put_back):
                    self._put_back_locked(job)
                    self._pause_locked(pause or self.paused)
                    if job.pages and status == "error":  # 되돌리면 대기열이 멈춰 있어도 바로 다시 돌아 같은 오류가 되풀이된다
                        self._skip_locked(job.book_id, job.title, job.message)
                elif status == "error":
                    self._skip_locked(job.book_id, job.title, detail or job.message or "오류가 발생해 끝내지 못했습니다.")
                elif status == "incomplete" and not job.pages:
                    self._skip_locked(job.book_id, job.title, _with_refusal("끝내지 못한 쪽이 남았습니다.", job))
            self._active = None
            config.apply_chosen()
            app_state.release()
            self._queue_changed_locked()
        self._save()

    def _on_event(self, job: Job, event: ProgressEvent):
        with self._lock:
            if self._active is not job or job.status != "running":
                return
            phase = event.phase
            text = (event.message or "").strip()
            extras = event.extras or {}
            stage = job.stage
            job.refusal = extras.get("reason") or job.refusal
            job.kept_last = job.kept_last or "new_run_undone" in extras
            job.replaced = extras.get("replaced_pages", job.replaced)
            if "batch_failed" in extras:
                job.no_answer = extras["batch_failed"]
                self._unanswered = self._unanswered + 1 if job.no_answer else 0
            if text and not extras.get("waiting"):  # 번역을 기다리는 동안 2초마다 오는 알림은 기록에 남기지 않는다
                job.log.append(text)
            # 멈춰 달라고 한 뒤의 경고와 끝(COMPLETE) 알림은 결과 문구와 겹치므로 기록에만 남긴다
            # 고른 쪽만 다시 번역할 때 답이 오지 않은 대사에는 전의 번역이 남으므로, 남은 대사를 마저 하라는 알림도 기록에만 남긴다
            if (event.level in (EventLevel.WARNING, EventLevel.ERROR) and text and not app_state.stop_requested
                    and phase != PipelinePhase.COMPLETE and not (job.mode in PAGE_MODES and "failed_keys" in extras)):
                job.notices.append({"level": str(event.level), "message": text,
                                    "settings": extras.get("settings", "")})  # 이 알림을 풀 설정 영역 (없으면 빈 값)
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
            entered = job.stage != stage or "replaced_pages" in extras
        if entered:
            self._save()  # 준비를 마치면 꺼졌다 켰을 때 이어서 할 방식이 달라진다

    @staticmethod
    def _enter(job: Job, stage: str, substage: str):
        if job.stage != stage:
            job.stage = stage
            job.stage_started_at = time.time()
        job.substage = substage


def _with_refusal(message: str, job: Job) -> str:
    """안내에 번역 AI가 보낸 오류 문장을 덧붙인다 — 한도가 언제 풀리는지 같은 까닭은 그 문장에만 있다."""
    return f"{message} 번역 AI가 보낸 오류: {job.refusal}" if job.refusal else message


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
