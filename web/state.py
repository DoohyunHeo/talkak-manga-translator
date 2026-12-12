"""앱 전역 상태 관리 모듈"""
import logging
import threading

logger = logging.getLogger(__name__)


class AppState:
    """파이프라인 객체 하나와 실행 상태(실행 중인지, 멈춰 달라고 했는지)를 관리합니다."""

    def __init__(self):
        self.pipeline = None
        self.is_running = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._preloading = False

    def initialize_pipeline(self):
        """파이프라인 객체를 처음 한 번 만듭니다 (모델은 번역을 시작할 때, 또는 preload_models가 미리 읽는다)."""
        from pipeline import MangaTranslationPipeline
        if self.pipeline is None:
            logger.info("파이프라인 초기화 중...")
            self.pipeline = MangaTranslationPipeline()
            logger.info("파이프라인 초기화 완료.")

    def preload_models(self):
        """번역할 책을 넣거나 열 때 부른다 — 읽기 모델을 뒤에서 미리 읽어, 번역을 누른 뒤 기다리는 시간을 줄인다.

        이미 읽었거나 읽는 중이면 아무것도 하지 않는다. 실패해도 조용히 넘어간다 (번역을 시작할 때 다시 읽으며 알린다).
        """
        self.initialize_pipeline()
        with self._lock:
            if self._preloading or "ocr" in self.pipeline.models:
                return
            self._preloading = True

        def work():
            try:
                self.pipeline.preload_models()
            except Exception as e:  # noqa: BLE001 — 미리 읽기는 곁들이는 일
                logger.warning("모델을 미리 읽지 못했습니다 (번역을 시작할 때 다시 읽습니다): %s", e)
            finally:
                with self._lock:
                    self._preloading = False

        threading.Thread(target=work, daemon=True, name="preload").start()

    def acquire(self) -> bool:
        with self._lock:
            if self.is_running:
                return False
            self.is_running = True
            self._stop_event.clear()
            return True

    def release(self):
        with self._lock:
            self.is_running = False

    def request_stop(self) -> bool:
        """실행 중인 파이프라인에 중단 신호를 보냅니다. 신호 성공 여부 반환."""
        with self._lock:
            if not self.is_running:
                return False
            self._stop_event.set()
            return True

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()


app_state = AppState()
