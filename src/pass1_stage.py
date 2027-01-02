import logging
import math
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import cv2

from src import apart_texts, config, detection, extractor, list_rows, page_structure, partition_cells, model_loader, translator
from src.data_models import PageData, TranslationStatus
from src.glossary import read_dictionary, unify_honorifics
from src.kana_hangul import hangul_for_kana
from src.progress import EventLevel, PipelinePhase, ProgressCallback, ProgressEvent, StageClock, noop_callback
from src.text_filters import spoken_words
from src.utils import read_image_bgr

logger = logging.getLogger(__name__)

_WAIT_TICK_SEC = 2.0


def _even_batches(total: int, limit: int) -> List[int]:
    """total쪽을 limit쪽 이하 묶음으로 고르게 나눈 크기들 — 16쪽은 12+4가 아니라 8+8, 25쪽은 9+8+8.

    묶음은 동시에 번역되므로 가장 큰 묶음의 답을 기다린다 — 12+4로 나누면 12쪽 묶음 답이 늦어 전체가 늦어진다.
    """
    if total <= 0:
        return []
    count = math.ceil(total / max(1, int(limit)))
    base, extra = divmod(total, count)
    return [base + (1 if i < extra else 0) for i in range(count)]


@dataclass
class _TranslationJob:
    """번역 창구에 넘긴 쪽 묶음 하나."""
    future: Future
    pages: List[PageData]
    new: bool  # 새로 읽은 쪽만 덧붙인다. 재개한 쪽은 원래 대기·실패였던 대사만 갱신한다.
    retry_targets: tuple = ()


class Pass1Stage:
    """이미지 읽기·탐지·OCR·번역을 진행하고 체크포인트를 재사용한다."""

    def __init__(self, models, output_dir: str, progress_callback: Optional[ProgressCallback] = None,
                 should_stop=None, models_lock=None):
        self.models = models
        # 모델을 읽는 동안 잡는 잠금 — 파이프라인이 뒤에서 미리 읽는 중이면 끝나기를 기다렸다가 그 모델을 쓴다
        self.models_lock = models_lock or threading.Lock()
        self.output_dir = output_dir
        self.callback = progress_callback or noop_callback
        self.should_stop = should_stop or (lambda: False)
        self._pool = None
        self._pool_close_attempted = False
        self._jobs: List[_TranslationJob] = []
        self._page_numbers = {}
        self._reference_pages: List[PageData] = []  # 쪽 몇 장만 다시 번역할 때 요청에 참고로 실을 앞뒤 쪽 (translate_pages)
        self._check = None  # 뒤에서 도는 의심 대사 확인 (start_check가 돌려준 것) — finish_check가 채운다
        self._check_started = 0.0
        self._manual_name_evidence = {}
        self.dictionary_unread = False  # 이번 실행에서 사전을 읽지 못했다고 알렸는지 — 파이프라인이 실행마다 되돌린다
        self.clock = StageClock()  # 파이프라인이 실행마다 바꿔 끼운다
        # 번역 답만 남았을 때 그동안 할 식자 준비 (파이프라인이 넣는다) — 책의 쪽 목록을 받는다
        self.while_translating: Optional[Callable[[List[PageData]], None]] = None
        # 번역 답을 기다리는 동안 번역을 다 받은 쪽을 먼저 지우고 쓰는 일 (파이프라인이 넣는다) — 그 쪽 목록을 받는다
        self.typeset_translated: Optional[Callable[[List[PageData]], None]] = None

    def _begin(self, image_paths):
        # 번역 창구는 실행(책)마다 새로 연다 — 사전은 열 때 파일에서 읽어 그동안 고친 항목도 쓴다
        self._pool = None
        self._pool_close_attempted = False
        self._jobs = []
        self._check = None
        self._manual_name_evidence = {}
        self._reference_pages = []
        self._sent = translator.KeyedItems()  # 이번 실행에서 번역을 보낸 대사 — 다 받은 뒤 의심 대사를 다시 묻는다
        self._spoken = set()  # 이번 실행에서 읽은 말풍선 대사 속 가타카나 낱말 — 크게 외친 같은 낱말을 효과음으로 거르지 않게
        self._stats = Counter()
        self._page_numbers = {os.path.basename(path): number for number, path in enumerate(image_paths, start=1)}

    def run(self, image_paths: Sequence[str], ckpt) -> List[PageData]:
        self._begin(image_paths)
        manual_evidence = {}
        try:
            all_page_data = self._prepare_pass1_data(image_paths, ckpt=ckpt)
            self._release_read_models()
            if self._jobs:
                self._emit_waiting()  # 다 읽었다 — 화면이 식자 준비 전에 바로 '번역 기다리는 중'으로 넘어가게
            if self._jobs and all_page_data and self.while_translating and not self.should_stop():
                try:
                    self.while_translating(all_page_data)
                except Exception as exc:  # noqa: BLE001 — 준비는 식자 단계에서 다시 한다
                    logger.warning(f"번역을 기다리는 동안 식자 준비를 하지 못했습니다: {exc}")
            self._collect_translations(ckpt, wait=True, pages=all_page_data)
            if self._pool is not None:
                self._emit_polished()
                self._unify_names(all_page_data, manual_evidence=manual_evidence, ckpt=ckpt)
            self._start_check()
            if self._check is None:
                self._close_pool()
                self._emit_summary()  # 확인이 돌고 있으면 finish_check가 확인까지 센 뒤에 알린다
            if not all_page_data:
                return []

            json_path = os.path.join(self.output_dir, "translation_data.json")
            # 중단으로 일부만 처리했으면 미완료로 남겨 다음 실행에서 이어간다.
            ckpt.replace_pass1_data(all_page_data, complete=not self.should_stop())
            self.callback(ProgressEvent(PipelinePhase.SAVING_JSON, 1, 1, "JSON 저장 완료"))
            logger.info("번역 데이터를 %s에 저장했습니다.", os.path.basename(json_path))
            if self._check is not None:
                self._manual_name_evidence = manual_evidence
            return all_page_data
        except BaseException:
            self.abort_review()
            raise

    def translate_pages(self, image_paths: Sequence[str], chosen: Dict[str, Optional[PageData]],
                        rest: List[PageData]) -> List[PageData]:
        """고른 쪽만 번역해 돌려준다 — 대사집에는 쓰지 않는다. 멈췄으면 빈 목록.

        chosen은 {쪽 이름: 번역할 대사를 대기로 되돌린 쪽}이고, 쪽이 None이면 글 찾기부터 한다. rest는 책의 나머지 쪽의 사본이다 —
        가까운 쪽의 번역을 요청에 참고로 싣고 호칭 꼴을 맞추는 데 쓰며, 여기에 생긴 변화는 버린다.
        """
        self._begin(image_paths)
        self._spoken |= spoken_words(b for page in rest for b in page.speech_bubbles)
        numbers = self._page_numbers
        kept = [page for page in chosen.values() if page is not None]
        centers = [numbers[name] for name in chosen]
        # 책 전체를 번역할 때 한 묶음에 함께 실리는 쪽 수만큼 앞뒤를 본다
        near = [page for page in rest + kept if page.source_page in numbers
                and min(abs(numbers[page.source_page] - center) for center in centers) <= config.TRANSLATION_BATCH_SIZE // 2]
        self._reference_pages = sorted(near, key=lambda page: numbers[page.source_page])
        manual_evidence = {}
        try:
            for page in kept:
                image = read_image_bgr(next(path for path in image_paths if os.path.basename(path) == page.source_page))
                page.image_rgb = None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            start = 0
            for size in _even_batches(len(kept), config.TRANSLATION_BATCH_SIZE):
                self._send_translation(kept[start:start + size], ckpt=None, new=False)
                start += size
            unread = [path for path in image_paths
                      if (name := os.path.basename(path)) in chosen and chosen[name] is None]
            done = list(kept)
            if unread and not self.should_stop():
                with self.clock.measure("모델 준비"):
                    self._ensure_pass1_models()
                done += self._extract_and_translate_data(unread)
                self._release_read_models()
            if self._jobs:
                self._emit_waiting()
            self._collect_translations(None, wait=True)
            if self.should_stop():
                self.abort_review()
                return []
            book = self.sort_page_data_by_input_order(rest + done, image_paths)
            if self._pool is not None:
                self._emit_polished()
                self._unify_names(book, manual_evidence=manual_evidence)
            self._start_check()
            if self._check is None:
                self._close_pool()
                self._emit_summary()
            else:
                self._manual_name_evidence = manual_evidence
            self.finish_check(book)
            return [] if self.should_stop() else done
        except BaseException:
            self.abort_review()
            raise

    def _release_read_models(self):
        """배치 크기를 줄여 쓰는 설정이면 쪽을 다 읽은 뒤 탐지·OCR 모델을 내린다 — 지우기와 식자가 그 메모리를 쓴다.
        다음 실행의 읽기 단계가 다시 읽는다 (_ensure_pass1_models). 그 밖에는 모델을 두고 글자 읽기에 쓰던 메모리만 돌려준다."""
        if config.BATCH_SCALE >= 100:
            hayai = getattr(self.models.get("ocr"), "hayai", None)
            if hayai is not None:
                hayai.release_buffers()
            return
        with self.models_lock:
            released = [name for name in ("detection", "ocr") if self.models.pop(name, None) is not None]
        if released:
            model_loader.free_unused_memory()

    def _ensure_pass1_models(self):
        """읽기 단계에 필요한 탐지·OCR·크기와 굵기 모델만 불러온다."""
        first_load = "detection" not in self.models or "ocr" not in self.models
        # first_load: 이 프로세스에서 처음 모델을 읽는다 — 화면이 처음 한 번은 오래 걸린다고 알린다
        self.callback(ProgressEvent(PipelinePhase.LOADING_MODELS, 0, 1, "Pass 1 모델 로딩 중...",
                                    extras={"first_load": first_load}))
        with self.models_lock:
            if "detection" not in self.models or "ocr" not in self.models:
                self.models.update(model_loader.load_detection_ocr_models())
        self._translation_pool()
        self.callback(ProgressEvent(PipelinePhase.LOADING_MODELS, 1, 1, "Pass 1 모델 로딩 완료"))

    def dictionary(self):
        """번역에 붙일 사전. 파일이 있는데 읽지 못하면 사전 없이 번역한다고 한 실행에 한 번 알리고 빈 사전을 돌려준다."""
        try:
            return read_dictionary(config.DICTIONARY_PATH)
        except (OSError, ValueError) as exc:
            name = os.path.basename(config.DICTIONARY_PATH)
            logger.warning("사전 파일(%s)을 읽지 못해 사전 없이 번역합니다: %s", name, type(exc).__name__)
            if not self.dictionary_unread:
                self.dictionary_unread = True
                self.callback(ProgressEvent(
                    PipelinePhase.TRANSLATION, 0, 0,
                    f"사전 파일({name})을 읽지 못해 이번 번역에는 사전을 쓰지 않습니다. 설정의 ‘사전’에서 이유를 확인하세요.",
                    level=EventLevel.WARNING, extras={"settings": "dictionary"},
                ))
            return {}

    def _translation_pool(self):
        """이번 실행의 번역 창구 (처음 필요할 때 연다). CLI를 못 찾으면 여기서 알린다."""
        if self._pool is None:
            pool = translator.TranslationPool(
                model_loader.load_translator_session, config.AGY_SESSIONS,
                dictionary=self.dictionary(),
                callback=self.callback, should_stop=self.should_stop,
            )
            try:
                pool.check()
            except Exception:
                pool.close()
                raise
            self._pool = pool
        return self._pool

    def _prepare_pass1_data(self, image_paths, ckpt):
        """체크포인트의 판독 결과를 재사용하고, 없는 페이지의 읽기 작업과 남은 번역을 준비한다."""
        existing_page_data = ckpt.load_pass1_data()
        if existing_page_data:
            existing_page_data = self.sort_page_data_by_input_order(existing_page_data, image_paths)
        expected_pages = {os.path.basename(path) for path in image_paths}
        extracted_names = {page.source_page for page in existing_page_data}
        incomplete_pages = [page for page in existing_page_data if not page.is_translated]

        if extracted_names == expected_pages and not incomplete_pages:
            logger.info(f"완전한 체크포인트 JSON을 재사용합니다: {len(existing_page_data)}페이지")
            return existing_page_data  # run() 끝에서 한 번만 동기화한다

        if existing_page_data:
            logger.info(
                f"Pass 1 체크포인트 재개: 추출 끝난 {len(extracted_names)}페이지(번역 남음 "
                f"{len(incomplete_pages)}), 새로 처리 {len(expected_pages - extracted_names)}페이지"
            )
            ckpt.replace_pass1_data(existing_page_data, complete=False)
        if incomplete_pages:
            self._retranslate_pages(incomplete_pages, ckpt, image_paths)

        remaining_paths = [
            path for path in image_paths
            if os.path.basename(path) not in extracted_names
        ]
        if not remaining_paths or self.should_stop():
            return existing_page_data

        with self.clock.measure("모델 준비"):
            self._ensure_pass1_models()
        new_page_data = self._extract_and_translate_data(remaining_paths, ckpt)
        return self.sort_page_data_by_input_order(existing_page_data + new_page_data, image_paths)

    def _retranslate_pages(self, pages, ckpt, image_paths):
        """추출은 끝났지만 번역이 덜 된 페이지 — OCR을 다시 하지 않고 남은 대사만 다시 요청한다.

        요청은 번역 창구에서 뒤에서 돌고, 그동안 아직 안 읽은 쪽을 읽는다.
        """
        pending = sum(1 for page in pages for element in page.text_elements() if element.needs_translation)
        self.callback(ProgressEvent(
            PipelinePhase.TRANSLATION, 0, len(pages),
            f"지난 실행에서 번역이 안 된 대사 {pending}개를 다시 요청합니다 ({len(pages)}쪽)",
            extras={"failed_retry": pending},
        ))
        paths = {os.path.basename(path): path for path in image_paths}
        start = 0
        for size in _even_batches(len(pages), config.TRANSLATION_BATCH_SIZE):
            if self.should_stop():
                break
            batch = pages[start:start + size]
            for page in batch:
                if any(e.needs_translation and any(c.isdecimal() for c in e.original_text or "")
                       for e in page.freeform_texts):
                    image = read_image_bgr(paths[page.source_page])
                    if image is not None:
                        page.image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self._send_translation(batch, ckpt=ckpt, new=False)
            start += size

    def _send_translation(self, pages, ckpt, new):
        """쪽 묶음의 대사를 번역 창구에 넘긴다 — 답은 뒤에서 받고, 그동안 다음 쪽을 읽는다."""
        numbers = [self._page_numbers.get(page.source_page, index) for index, page in enumerate(pages, start=1)]
        # prepare_items가 요청 없이 제외로 바꾸는 항목도 있다. 기존 완료분은 저장 대상에서 뺀다.
        retry_targets = () if new else tuple(e for page in pages for e in page.text_elements() if e.needs_translation)
        reference = translator.reference_note(self._reference_pages)
        keyed_items = translator.prepare_items(pages, numbers, self._spoken)
        keyed_items.reference = reference
        for page in pages:
            page.image_rgb = None  # 읽는 순서를 정했으니 그림은 더 쓰지 않는다
        if not keyed_items:
            self._finish_pages(pages, ckpt, new, retry_targets)
            return
        pool = self._translation_pool()
        label = translator.pages_label(numbers)
        self._jobs.append(_TranslationJob(pool.submit(keyed_items, label), pages, new, retry_targets))
        self._sent.update(keyed_items)
        self._sent.free |= keyed_items.free
        self._sent.groups.extend(keyed_items.groups)
        self._sent.batches.append(tuple(keyed_items))
        progress = pool.progress()
        self.callback(ProgressEvent(
            PipelinePhase.TRANSLATION, progress["requests_done"], progress["requests_total"],
            f"{label} 대사 {len(keyed_items)}개를 번역기에 보냈습니다",
            extras={**progress, "texts": len(keyed_items), "pages": len(pages)},
        ))

    def _finish_pages(self, pages, ckpt, new, retry_targets=()):
        """번역이 끝난(또는 멈춘) 쪽 묶음을 세고 저장한다."""
        self._count_outcomes(pages)
        if ckpt and new:
            ckpt.mark_pass1_batch_complete(pages)
        elif ckpt and retry_targets:
            ckpt.save_pass1_retries(pages, retry_targets)

    def _collect_translations(self, ckpt, wait=False, pages=None):
        """끝난 번역 요청을 거둬 저장한다. wait=True면 남은 요청이 다 끝날 때까지 기다린다.

        기다리는 동안 남은 요청이 줄 때마다, pages 가운데 돌고 있는 요청에 없는 쪽(번역을 다 받은 쪽)을 typeset_translated에
        넘겨 먼저 지우고 쓰게 한다 — 마지막 요청을 받은 뒤의 쪽은 넘기지 않고(호칭 꼴 맞추기·의심 대사 확인을 먼저
        시작한다), 쓰는 데 든 시간은 '번역'에 넣지 않는다.
        요청 하나가 실행을 멈출 오류(로그인 필요 등)로 끝나면 아직 시작하지 않은 요청은 거두고,
        돌던 요청은 끝까지 받아 저장한 뒤 그 오류를 올린다 — 읽은 쪽은 대기로 남아 다음 실행에서 번역한다.
        """
        error = None
        started = time.perf_counter()
        typesetting = 0.0
        handed = None  # 지난번에 쪽을 넘길 때 돌고 있던 요청 수
        while self._jobs:
            for job in [job for job in self._jobs if job.future.done()]:
                self._jobs.remove(job)
                failure = None if job.future.cancelled() else job.future.exception()
                if failure is not None and error is None:
                    error = failure
                    for other in self._jobs:
                        other.future.cancel()
                self._finish_pages(job.pages, ckpt, job.new, job.retry_targets)
            if not self._jobs or not (wait or error):
                break
            if (wait and pages and error is None and self.typeset_translated and len(self._jobs) != handed
                    and not self.should_stop()):
                handed = len(self._jobs)
                pending = {id(page) for job in self._jobs for page in job.pages}
                began = time.perf_counter()
                try:
                    self.typeset_translated([page for page in pages if id(page) not in pending])
                except Exception as exc:  # noqa: BLE001 — 먼저 못 쓴 쪽은 번역을 다 받은 뒤 식자 단계가 쓴다
                    logger.warning(f"번역을 기다리는 동안 먼저 쓰지 못했습니다: {exc}")
                    pages = None
                typesetting += time.perf_counter() - began
                continue  # 쓰는 동안 끝난 요청부터 거둔다
            futures_wait([job.future for job in self._jobs], timeout=_WAIT_TICK_SEC, return_when=FIRST_COMPLETED)
            if error is None and any(not job.future.done() for job in self._jobs):
                self._emit_waiting(time.perf_counter() - started)
        if wait:
            # 쪽을 다 읽은 뒤 번역만 기다린 시간 — 그사이 먼저 쓴 시간은 지우기·식자에 들어간다
            self.clock.add("번역", time.perf_counter() - started - typesetting)
        if error is not None:
            raise error

    def _emit_waiting(self, elapsed=None):
        """쪽을 다 읽고 번역 답만 기다린다는 알림 — 남은 요청 수와 기다린 시간."""
        progress = self._pool.progress()
        remaining = progress["requests_total"] - progress["requests_done"]
        waited = f", {elapsed:.0f}초" if elapsed is not None else ""
        self.callback(ProgressEvent(
            PipelinePhase.TRANSLATION, progress["requests_done"], progress["requests_total"],
            f"번역 답을 기다리는 중... (남은 요청 {remaining}개{waited})",
            extras={**progress, "waiting": True},
        ))

    def _emit_polished(self):
        """번역 다듬기(설정 POLISH_TRANSLATION)가 고친 대사 수를 알린다 — 고친 대사가 없으면 알리지 않는다."""
        if not self._pool.polished:
            return
        message = f"번역한 티가 나는 대사 {self._pool.polished}곳을 다듬었습니다"
        logger.info(message)
        self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, message, extras={"polished": self._pool.polished}))

    def _unify_names(self, pages, *, manual_evidence=None, ckpt=None):
        """같은 인물의 ちゃん 호칭 꼴(이름만 / 이름 짱)을 책에서 더 많이 쓴 꼴로 맞춘다. 이번 번역에 쓴 사전의 표기는 깨지 않는다.

        ckpt를 주면 대사가 바뀐 쪽 가운데 이미 쓴 쪽(지난 실행에서 완성한 쪽도)을 식자 완료에서 지운다 — 대사집에 저장하기 전에
        지워, 저장한 뒤 바로 멈추거나 꺼져도 다음 실행이 새 대사로 다시 쓴다."""
        before = {page.source_page: page.translation_print for page in pages}
        changes = unify_honorifics(pages, manual_evidence=manual_evidence,
                                   dictionary=self._pool.dictionary if self._pool is not None else None)
        if not changes:
            return
        if ckpt is not None:
            redo = {page.source_page for page in pages if page.translation_print != before[page.source_page]
                    and ckpt.is_pass2_done([page.source_page])}
            if redo:  # 빈 집합을 넘기면 모든 쪽이 지워진다 (reset_pass2)
                ckpt.reset_pass2(redo)
        message = f"호칭 꼴을 대사 {len(changes)}곳에서 맞췄습니다."
        logger.info("호칭 꼴을 대사 %d곳에서 맞췄습니다.", len(changes))
        self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, message, extras={"names_fixed": len(changes)}))

    def _start_check(self):
        """이번 실행에서 번역한 대사 가운데 틀림 의심(translator.check_notes)이 있는 것만 뒤에서 다시 묻는다 (늘 켜짐).

        걸린 대사가 없으면 묻지 않는다. 받은 답은 finish_check가 채우고, 답을 기다리는 동안 파이프라인은 글씨체 판정과
        (켰으면) 짧은 번역을 돌린다.
        """
        if self._pool is None or not self._sent or self.should_stop():
            return
        self._check_started = time.perf_counter()
        try:
            pending = self._pool.start_check(self._sent)
        except Exception as exc:  # noqa: BLE001 — 확인은 다듬기일 뿐, 실패해도 번역은 그대로 쓴다
            logger.warning(f"의심 대사 확인을 하지 못했습니다 — 받은 번역을 그대로 씁니다: {exc}")
            pending = []
        if not pending:
            logger.info("번역에 틀림 의심이 없어 다시 묻지 않습니다")
            return
        self._check = pending
        count = sum(len(subset) for subset, _, _ in pending)
        self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, f"의심스러운 대사 {count}곳을 다시 묻는 중...",
                                    extras={"review_started": True, "check_items": count}))

    def _close_pool(self):
        if self._pool is not None:
            self._pool_close_attempted = True
            self._pool.close()
            if self._pool.submitted:
                logger.info("번역 요청 %d번 (동시에 %d개까지) · 답을 기다린 시간 합 %.0f초 (쪽을 읽는 동안 함께 돌았다)",
                            self._pool.submitted, self._pool.size, self._pool.busy_seconds)
            if self._pool.polish_seconds:
                logger.info("번역 다듬기로 대사 %d곳을 고쳤습니다 · 답을 기다린 시간 합 %.0f초 (위 시간에 들어 있다)",
                            self._pool.polished, self._pool.polish_seconds)

    def abort_review(self):
        """끝내지 못한 확인을 버리고 번역 창구를 닫는다 — 여기서 난 오류는 원래 오류를 가리지 않게 기록만 한다."""
        self._check = None
        self._manual_name_evidence.clear()
        if self._pool is None or self._pool_close_attempted:
            return
        try:
            self._close_pool()
        except BaseException:
            # 기록하다 난 오류까지 삼킨다 — 부른 쪽이 원래 오류를 다시 낸다
            try:
                logger.error("번역 검토 종료 중 내부 오류가 발생했습니다.")
            except BaseException:
                pass
        finally:
            self._pool = None

    def check_pages(self, pages):
        """뒤에서 도는 의심 대사 확인이 다시 묻는 대사가 있는 쪽 이름들 — 확인이 없으면 None.

        이 쪽들은 답을 받은 뒤에 식자한다 (파이프라인이 나머지 쪽을 먼저 지우고 쓴다)."""
        if not self._check:
            return None
        asked = {id(element) for subset, _, _ in self._check for element in subset.values()}
        return {page.source_page for page in pages if any(id(element) in asked for element in page.text_elements())}

    def finish_check(self, pages):
        """뒤에서 돈 의심 대사 확인의 답을 받아 채우고, 번역문에 남은 일본 글자를 한글로 거른다 (확인이 없었어도).

        파이프라인이 글씨체 판정·짧은 번역(켰을 때) 뒤에 부른다. pages는 책의 쪽 (호칭 꼴을 맞추고 거를 범위). 번역이 바뀐
        대사와, 번역할지가 바뀐 쪽 이름을 돌려준다 — 대사집에 저장하는 것은 부르는 쪽이 한다.
        """
        pending, self._check = self._check, None
        manual_evidence, self._manual_name_evidence = self._manual_name_evidence, {}
        try:
            elements = [element for page in pages for element in page.text_elements()]
            before = {id(element): (element.translated_text, element.translation_status) for element in elements}
            if pending is not None:
                waited = time.perf_counter()
                if self._pool.check_waiting(pending):
                    self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, "의심 대사 확인 답을 기다리는 중...",
                                                extras={"review_waiting": True}))
                try:
                    changes = self._pool.finish_check(pending)
                    self._sent.join_parts({id(self._sent[key]) for key, *_ in changes})
                except Exception as exc:  # noqa: BLE001 — 확인은 다듬기일 뿐, 실패해도 번역은 그대로 쓴다
                    logger.warning(f"의심 대사 확인을 하지 못했습니다 — 받은 번역을 그대로 씁니다: {exc}")
                    changes = []
        except BaseException:
            manual_evidence.clear()
            self.abort_review()
            raise
        try:
            if pending is not None:
                self._close_pool()
            if self._pool is not None:  # 확인할 대사가 없었어도, 그사이 짧은 번역으로 바뀐 대사의 호칭까지 맞춘다
                self._unify_names(pages, manual_evidence=manual_evidence)
        finally:
            manual_evidence.clear()
        if pending is not None:
            now = time.perf_counter()
            self.clock.add("의심 대사 확인", now - waited)  # 글씨체 판정·짧은 번역과 함께 돌고 나서 더 기다린 시간만
            for key, old, new, reason in changes:
                logger.info("의심 대사 확인: 기존 %d자 → 변경 %d자",
                            len(old or ""), len(new or ""))
            skipped = sum(1 for change in changes if change[2] is None)
            revived = sum(1 for change in changes if change[1] is None)
            # 대사 집계는 번역을 받을 때 셌다 — 확인이 빼거나 되살린 글자를 옮겨 센다
            self._stats["translated"] += revived - skipped
            self._stats["excluded"] += skipped - revived
            asked = sum(len(subset) for subset, _, _ in pending)
            message = f"의심 대사 {asked}곳 중 {len(changes)}곳을 고쳤습니다"
            logger.info(f"{message} — 확인 {now - self._check_started:.0f}초, 식자 준비 뒤 더 기다린 시간 {now - waited:.0f}초")
            self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, message, elapsed_sec=now - self._check_started,
                                        extras={"review_fixed": len(changes)}))
            self._emit_summary()
        for element in elements:
            if (element.translation_status == TranslationStatus.TRANSLATED
                    and element.translated_text and not element.text_edited):
                fixed = hangul_for_kana(element.translated_text)
                if fixed != element.translated_text:
                    logger.info("번역문에 남은 일본 글자를 한글로 바꿨습니다: %d자 → %d자", len(element.translated_text), len(fixed))
                    element.translated_text = fixed
        changed = [element for element in elements
                   if (element.translated_text, element.translation_status) != before[id(element)]]
        flipped = {page.source_page for page in pages for element in page.text_elements()
                   if element.translation_status != before[id(element)][1]
                   or bool((element.translated_text or "").strip()) != bool((before[id(element)][0] or "").strip())}
        return changed, flipped

    def _count_outcomes(self, pages):
        for page in pages:
            for element in page.text_elements():
                self._stats[element.translation_status.value] += 1

    def _emit_summary(self):
        """이번 실행에서 대사가 어디서 몇 개씩 빠졌는지 한 줄로 알린다 (처리한 게 없으면 생략)."""
        s = self._stats
        if not s:
            return
        parts = []
        if s["boxes"]:
            dropped = s["ocr_empty"] + s["ocr_invalid"] + s["artwork"]
            parts.append(f"글자 박스 {s['boxes']}개 중 {dropped}개 제외 (빈 판독 {s['ocr_empty']} · "
                         f"글자 아님 {s['ocr_invalid']} · 그림으로 판단 {s['artwork']})")
        if s["kept_as_freeform"] or s["merged_blocks"]:
            parts.append(f"말풍선 밖 글자로 살림 {s['kept_as_freeform']} · "
                         f"한 말풍선으로 합친 블록 {s['merged_blocks']}")
        if s["asides"]:
            parts.append(f"본문 곁의 작은 글로 따로 살림 {s['asides']}")
        if s["stray_fragments"]:
            parts.append(f"글로 치지 않은 말풍선 밖 조각 {s['stray_fragments']}")
        parts.append(f"번역 {s['translated']} · 번역 제외 {s['excluded']} · 실패 {s['failed']}")
        message = "대사 집계 — " + " / ".join(parts)
        logger.info(message)
        self.callback(ProgressEvent(
            PipelinePhase.TRANSLATION, 0, 0, message,
            level=EventLevel.WARNING if s["failed"] else EventLevel.INFO,
            extras={**s, "line_tally": True},
        ))

    @staticmethod
    def sort_page_data_by_input_order(page_data_list, image_paths):
        ordered = {page_data.source_page: page_data for page_data in page_data_list}
        return [
            ordered[os.path.basename(path)]
            for path in image_paths
            if os.path.basename(path) in ordered
        ]

    def _extract_and_translate_data(self, image_paths, ckpt=None):
        """쪽을 묶음으로 읽고(탐지·인식·글씨체) 읽은 묶음은 번역 창구에 넘긴 뒤 바로 다음 묶음을 읽는다."""
        pool = self._translation_pool()
        pool.reading = True
        try:
            vl = getattr(self.models.get("ocr"), "vl", None)
            keep = getattr(vl, "keep_weights", None)
            multiple = len(image_paths) > config.TRANSLATION_BATCH_SIZE
            if hasattr(vl, "release_idle"):
                vl.release_idle(force=not multiple or config.BATCH_SCALE != 100)
            with keep() if keep and multiple and config.BATCH_SCALE == 100 else nullcontext():
                return self._read_pages(image_paths, ckpt)
        finally:
            pool.reading = False

    def _read_pages(self, image_paths, ckpt=None):
        all_page_data = []
        # 읽는 묶음 = 번역 묶음 — 12쪽 이하로 고르게 나누고, 한 묶음을 읽으면 바로 번역에 넘긴다
        sizes = _even_batches(len(image_paths), config.TRANSLATION_BATCH_SIZE)
        total_batches = len(sizes)
        starts = [sum(sizes[:n]) for n in range(total_batches)]

        for batch_idx, (i, batch_size) in enumerate(zip(starts, sizes), start=1):
            self._collect_translations(ckpt)  # 끝난 번역은 그때그때 저장한다
            if self.should_stop():
                logger.info("중단 요청: Pass 1을 배치 경계에서 멈춥니다 (%d/%d 배치 완료).",
                            batch_idx - 1, total_batches)
                self.callback(ProgressEvent(
                    PipelinePhase.PASS1_BATCH, batch_idx - 1, total_batches,
                    "중단 요청 — 끝난 배치까지는 저장되었습니다",
                    level=EventLevel.WARNING,
                ))
                break
            logger.info(f"--- Processing Batch {batch_idx}/{total_batches} ---")
            batch_paths = image_paths[i:i + batch_size]
            batch_started_at = time.perf_counter()

            batch_images_rgb, valid_paths = self._load_batch_images(batch_idx, total_batches, batch_paths)
            if not batch_images_rgb:
                continue
            merged_text_items, all_bubbles_by_page, bubble_scores, detection_elapsed = self._detect_batch(
                batch_idx, total_batches, batch_images_rgb)
            processed_text_elements, ocr_elapsed = self._read_batch_text(
                batch_idx, total_batches, batch_images_rgb, merged_text_items)

            untranslated_page_data = page_structure.structure_page_data(
                valid_paths,
                batch_images_rgb,
                all_bubbles_by_page,
                processed_text_elements,
                stats=self._stats,
                bubble_scores_by_page=bubble_scores,
            )

            for page in untranslated_page_data:
                read = getattr(self.models["ocr"], "read", None)
                apart_texts.divide_readings(page, read, config.UNSURE_READING_LEVELS[config.ARTWORK_FILTER][0])
                apart_texts.measure_rows(page, read)

            # 번역은 뒤에서 — 대사집 저장은 번역을 받은 뒤 (_collect_translations)
            self._send_translation(untranslated_page_data, ckpt, new=True)
            all_page_data.extend(untranslated_page_data)

            batch_elapsed = time.perf_counter() - batch_started_at
            self.callback(ProgressEvent(
                PipelinePhase.PASS1_BATCH, batch_idx, total_batches,
                f"{len(valid_paths)}페이지 · {batch_elapsed:.1f}초 "
                f"(탐지 {detection_elapsed:.1f}s + 인식 {ocr_elapsed:.1f}s) — 번역은 뒤에서 이어집니다",
                elapsed_sec=batch_elapsed,
                extras={
                    "pages": len(valid_paths),
                    "detection_sec": round(detection_elapsed, 2),
                    "ocr_sec": round(ocr_elapsed, 2),
                },
            ))

        return all_page_data

    def _load_batch_images(self, batch_idx, total_batches, batch_paths):
        """(읽은 RGB 그림들, 그 경로들) — 읽지 못한 그림은 빼고 알린다."""
        worker_count = min(max(1, int(config.PASS1_IMAGE_LOAD_WORKERS)), len(batch_paths))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            batch_images_bgr = list(executor.map(read_image_bgr, batch_paths))

        failed_count = sum(1 for img in batch_images_bgr if img is None)
        if failed_count > 0:
            failed_names = [
                os.path.basename(p) for p, img in zip(batch_paths, batch_images_bgr) if img is None
            ]
            logger.warning("이미지 %d개를 읽지 못했습니다.", failed_count)
            self.callback(ProgressEvent(
                PipelinePhase.PASS1_BATCH, batch_idx, total_batches,
                f"배치 {batch_idx}: {failed_count}개 이미지 로딩 실패 ({', '.join(failed_names[:3])}"
                f"{'…' if failed_count > 3 else ''})",
                level=EventLevel.WARNING,
                extras={"failed_count": failed_count, "failed_pages": failed_names},
            ))

        batch_images_rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in batch_images_bgr if img is not None]
        valid_paths = [p for p, img in zip(batch_paths, batch_images_bgr) if img is not None]
        return batch_images_rgb, valid_paths

    def _detect_batch(self, batch_idx, total_batches, batch_images_rgb):
        """(합친 글자 항목, 쪽별 말풍선, 쪽별 말풍선 점수, 걸린 초) — 글자·말풍선을 찾고 겹친 글자 상자를 합친다."""
        num_pages = len(batch_images_rgb)
        detection_started_at = time.perf_counter()
        self.callback(ProgressEvent(
            PipelinePhase.DETECTION, batch_idx, total_batches,
            f"배치 {batch_idx}/{total_batches}: {num_pages}페이지 탐지 중...",
            extras={"pages": num_pages},
        ))
        all_text_items, all_bubbles_by_page, bubble_scores = detection.detect_objects(
            self.models["detection"], batch_images_rgb)
        raw_box_count = len(all_text_items)
        bubble_count = sum(len(page_bubbles) for page_bubbles in all_bubbles_by_page)
        merged_text_items = detection.merge_text_boxes(all_text_items)
        merged_text_items = list_rows.split_listed_boxes(merged_text_items, all_text_items, batch_images_rgb)
        merged_text_items = partition_cells.split_partitioned_texts(
            merged_text_items, batch_images_rgb, all_bubbles_by_page, bubble_scores)
        merged_text_items = apart_texts.split_apart_texts(merged_text_items, batch_images_rgb, all_bubbles_by_page)
        merged_text_items = detection.reach_ellipses(merged_text_items, batch_images_rgb, all_bubbles_by_page)
        merged_box_count = len(merged_text_items)
        detection_elapsed = time.perf_counter() - detection_started_at
        self.clock.add("글자 찾기", detection_elapsed)
        self.callback(ProgressEvent(
            PipelinePhase.DETECTION, batch_idx, total_batches,
            f"배치 {batch_idx}: 말풍선 {bubble_count} / 글자 박스 {raw_box_count}→{merged_box_count} 병합",
            elapsed_sec=detection_elapsed,
            extras={
                "pages": num_pages,
                "bubbles": bubble_count,
                "raw_boxes": raw_box_count,
                "merged_boxes": merged_box_count,
            },
        ))
        return merged_text_items, all_bubbles_by_page, bubble_scores, detection_elapsed

    def _read_batch_text(self, batch_idx, total_batches, batch_images_rgb, merged_text_items):
        """(남긴 글자 요소, 걸린 초) — 글자를 읽고 크기·굵기·기울기를 재며, 글자가 아닌 판독은 거른다."""
        merged_box_count = len(merged_text_items)
        ocr_started_at = time.perf_counter()
        self.callback(ProgressEvent(
            PipelinePhase.OCR, batch_idx, total_batches,
            f"배치 {batch_idx}: {merged_box_count}개 글자 조각 인식 + 폰트 분석 중...",
            extras={"target": merged_box_count},
        ))
        self._stats["boxes"] += merged_box_count
        processed_text_elements = extractor.extract_text_properties(
            self.models,
            batch_images_rgb,
            merged_text_items,
            stats=self._stats,
            clock=self.clock,
        )
        processed_text_elements, whole_lines = apart_texts.rejoin_broken_lines(merged_text_items, processed_text_elements)
        if whole_lines:
            processed_text_elements += extractor.extract_text_properties(
                self.models, batch_images_rgb, whole_lines, stats=self._stats, clock=self.clock)
        kept_count = len(processed_text_elements)
        filtered_count = max(0, merged_box_count - kept_count)
        ocr_elapsed = time.perf_counter() - ocr_started_at
        self.callback(ProgressEvent(
            PipelinePhase.OCR, batch_idx, total_batches,
            f"배치 {batch_idx}: 인식 {kept_count}개 / 품질 필터 {filtered_count}개 제외",
            elapsed_sec=ocr_elapsed,
            level=EventLevel.WARNING if filtered_count > 0 and kept_count == 0 else EventLevel.INFO,
            extras={"kept": kept_count, "filtered": filtered_count, "target": merged_box_count},
        ))
        return processed_text_elements, ocr_elapsed
