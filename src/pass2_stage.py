import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event
from typing import Callable, List, Optional, Sequence, Tuple

import cv2

from src import config, inpainter, typeset_pool
from src.data_models import PageData
from src.artwork_guard import protected_artwork_view
from src.progress import EventLevel, PipelinePhase, ProgressCallback, ProgressEvent, StageClock, noop_callback
from src.utils import read_image_bgr, replace_file, write_image_bgr

logger = logging.getLogger(__name__)

SIZES_FILE = "typeset_sizes.json"  # 쪽마다 실제로 그린 글자 크기 — 번역 고치기 화면이 지금 크기로 보여 준다
STYLES_FILE = "typeset_styles.json"  # 쪽마다 대사를 자동으로 그린 모양 — 번역 고치기 화면이 '자동'의 모양으로 보여 준다


def _read_image_rgb(path, *, fingerprints=None):
    """한 작업자에서 읽고 변환하여 묶음에는 RGB 그림만 남긴다."""
    expected = fingerprints.get(os.path.basename(path)) if fingerprints else None
    bgr = read_image_bgr(path, expected_sha1=expected) if expected else read_image_bgr(path)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Pass2Stage:
    """페이지를 작은 묶음으로 나눠 원문 지우기·식자·저장을 실행한다."""

    def __init__(
        self,
        models,
        output_dir: str,
        progress_callback: Optional[ProgressCallback] = None,
        ensure_inpainting_model: Optional[Callable[[], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        clock: Optional[StageClock] = None,
        fingerprints=None,
    ):
        self.models = models
        self.output_dir = output_dir
        self.callback = progress_callback or noop_callback
        self.ensure_inpainting_model = ensure_inpainting_model
        self.should_stop = should_stop or (lambda: False)
        self.clock = clock or StageClock()
        self.fingerprints = fingerprints

    def run(self, pages_to_process: Sequence[PageData], image_paths: Sequence[str], ckpt=None,
            done_before: int = 0, total: Optional[int] = None) -> List[str]:
        """지우기·식자를 하고 결과를 저장한다. 만들지 못한 페이지 이름(원본 없음·원본 읽기 실패·저장 실패)을 돌려준다
        — 완료로 치지 않는다.

        두 번에 나눠 부를 때(의심 대사 확인을 기다리는 동안 먼저 쓴 쪽이 있을 때) 진행 번호는 앞서 끝낸 done_before쪽
        뒤로, 전체 total쪽 가운데로 센다."""
        failed: List[str] = []
        if not pages_to_process:
            return failed

        path_map = {os.path.basename(path): path for path in image_paths}
        processable_pages = [page for page in pages_to_process if page.source_page in path_map]
        failed += [page.source_page for page in pages_to_process if page.source_page not in path_map]
        if not processable_pages:
            logger.warning("Pass 2에서 처리 가능한 페이지가 없습니다.")
            return failed

        # 첫 읽기에 성공할 때까지 기다린다. 멈췄거나 읽을 수 없는 묶음에는 모델이 필요 없다.
        ensure_model = self.ensure_inpainting_model

        microbatch_size = max(1, int(config.PASS2_MICROBATCH_SIZE))
        batch_pages_total = len(processable_pages)
        total_batches = (batch_pages_total + microbatch_size - 1) // microbatch_size
        total_pages = max(int(total or 0), done_before + batch_pages_total)  # 진행 표시의 전체 쪽 수
        completed_pages = done_before

        logger.info(
            "Pass 2 microbatch mode: %d pages, batch size %d",
            batch_pages_total,
            microbatch_size,
        )

        # 같은 객체가 다시 들어오면 앞 묶음이 원본을 놓을 때까지 기다린다.
        unique = len({id(p) for p in processable_pages}) == batch_pages_total
        parallel = total_batches > 1 and unique
        abort = Event()
        pending = None

        def finish_previous():
            nonlocal pending
            if pending is not None:
                pending.result()
                pending = None

        def stopped():
            return abort.is_set() or self.should_stop()

        def draw(loaded_pages, inpainted_images, inpaint_share, tickets):
            nonlocal completed_pages
            try:
                jobs = None
                for page_data, inpainted_image in zip(loaded_pages, inpainted_images):
                    if stopped():
                        break
                    page_started_at = time.perf_counter()
                    with self.clock.measure("식자"):
                        if jobs is None:
                            if tickets:
                                jobs = {}
                                for ticket in tickets:
                                    jobs.update(ticket.result())
                                tickets.clear()
                            else:
                                jobs = pool.submit(loaded_pages, inpainted_images)
                        outcome = pool.result(jobs, page_data, inpainted_image, should_stop=stopped)
                        if outcome is typeset_pool.RESULT_STOPPED:
                            break
                        final_image_rgb, report = outcome

                    if stopped():
                        break
                    output_path = os.path.join(self.output_dir, page_data.source_page)
                    final_image_bgr = cv2.cvtColor(final_image_rgb, cv2.COLOR_RGB2BGR)
                    with self.clock.measure("저장"):
                        saved = write_image_bgr(output_path, final_image_bgr)
                    if not saved:
                        failed.append(page_data.source_page)
                        logger.error("결과 이미지를 저장하지 못했습니다.")
                        self.callback(ProgressEvent(
                            PipelinePhase.PASS2_PAGE, completed_pages, total_pages,
                            f"{page_data.source_page} 저장 실패 — 다음 실행에서 다시 만듭니다",
                            level=EventLevel.WARNING,
                        ))
                        page_data.image_rgb = None
                        continue  # 완료 알림·진행 수·완료 기록은 저장된 쪽만

                    completed_pages += 1
                    self._record_drawn(page_data, report)
                    if ckpt:
                        ckpt.mark_pass2_page_complete(page_data.source_page)
                    page_elapsed = time.perf_counter() - page_started_at + inpaint_share
                    if page_data.erase_guard_holds:
                        self.callback(ProgressEvent(
                            PipelinePhase.PASS2_PAGE, completed_pages, total_pages,
                            "지우기 소유를 확인하지 못한 글은 원문을 남겼습니다",
                            level=EventLevel.WARNING,
                            extras={
                                "erase_guard_held": [key for key, _ in page_data.erase_guard_holds],
                                "erase_guard_clipped_rgb": dict(getattr(report, "erase_guard_clipped_rgb", ())),
                            },
                        ))
                    self.callback(
                        ProgressEvent(
                            PipelinePhase.PASS2_PAGE,
                            completed_pages,
                            total_pages,
                            f"{page_data.source_page} 완료 ({page_elapsed:.1f}초)",
                            page_name=page_data.source_page,
                            elapsed_sec=page_elapsed,
                        )
                    )

                    page_data.image_rgb = None
            finally:
                self._release_batch(loaded_pages)

        # 호출 스레드는 다음 묶음 하나만 지운다. 앞 묶음의 저장이 끝나면 준비된 쪽부터 넘긴다.
        # 첫 지우기와 동시에 작업자를 준비하고, 조정자가 끝난 뒤에만 풀을 닫는다.
        count = typeset_pool.worker_count(min(microbatch_size, batch_pages_total))
        if not unique:
            count = 0
        with typeset_pool.TypesetPool() as pool, ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pass2-draw") as worker:
            try:
                for batch_index, start in enumerate(range(0, batch_pages_total, microbatch_size), start=1):
                    if self.should_stop():
                        break
                    batch_pages = processable_pages[start:start + microbatch_size]
                    logger.info("Pass 2 batch %d/%d: %d pages", batch_index, total_batches, len(batch_pages))
                    loaded_pages, load_failed = self._load_page_batch(batch_pages, path_map)
                    try:
                        if load_failed:
                            finish_previous()
                            failed.extend(load_failed)
                            self._notify_load_failure(load_failed)
                        if not loaded_pages:
                            continue
                        if pending is not None and pending.done():
                            finish_previous()
                        if self.should_stop():
                            break

                        for index, page in enumerate(loaded_pages):
                            view = protected_artwork_view(page)
                            if view is not page:
                                page.image_rgb = None
                                loaded_pages[index] = view

                        if len(loaded_pages) > 1:
                            pool.start(count)
                        if ensure_model:
                            with self.clock.measure("모델 준비"):
                                ensure_model()
                            ensure_model = None
                            if self.should_stop():
                                break

                        started = time.perf_counter()
                        tickets = []

                        def ready(page, image, batch=tickets):
                            # 앞 묶음의 저장·예외 처리와 풀 접근은 같은 조정자에서 직렬화한다.
                            # 식자만 미리 맡긴다. 결과 확정과 취소 확인은 원래 쪽 순서 그대로다.
                            batch.append(worker.submit(pool.submit, [page], [image], single=True))

                        if count and len(loaded_pages) > 1:
                            images = inpainter.inpaint_pages_in_batch(self.models, loaded_pages, on_ready=ready)
                        else:
                            images = inpainter.inpaint_pages_in_batch(self.models, loaded_pages)
                        elapsed = time.perf_counter() - started
                        finish_previous()
                        self.clock.add("지우기", elapsed)
                        share = elapsed / len(loaded_pages)
                        if parallel:
                            pending = worker.submit(draw, loaded_pages, images, share, tickets)
                        else:
                            draw(loaded_pages, images, share, tickets)
                        loaded_pages = []  # 원본 해제는 식자 작업이 맡는다.
                        del images
                    finally:
                        if loaded_pages:
                            self._release_batch(loaded_pages)
                finish_previous()
            finally:
                abort.set()

        if self.should_stop():
            self.callback(ProgressEvent(
                PipelinePhase.PASS2_PAGE, completed_pages, total_pages,
                "멈추는 중입니다. 완성한 쪽까지 저장했습니다.",
                level=EventLevel.WARNING,
            ))
        return failed

    def _record_drawn(self, page_data: PageData, report) -> None:
        """그 쪽에 실제로 그린 글자 크기(SIZES_FILE, px)와 대사마다의 모양(STYLES_FILE)을 결과 폴더에 남긴다 — {쪽: {대사 번호:
        값}}, 대사 번호는 원래 쪽에서의 말풍선 b<순서>·말풍선 밖 f<순서>(번역 고치기 화면과 같은 번호 — 식자용 사본의
        line_keys). 보고서 항목의 번호는 식자한 쪽 자료(report.page)의 목록을 가리킨다.
        모양은 {"style": 자동으로 고른 글씨체 칸, "speech": 대사로 쓸 때의 칸, "size": 그린 크기, "angle": 돌려 그린
        각도 °, "box": 원문 글 상자}에 그린 자리와 방향, 색(PageTypesetReport.drawn)을 더한 것 — 화면은 번호가 밀려도 맞는 글을
        찾도록 상자로 찾는다."""
        received = page_data
        page_data = report.page or page_data
        keys = getattr(page_data, "line_keys", {})
        drawn, angles = {}, {}
        for e in report.elements:
            element = (page_data.speech_bubbles[e.index].text_element if e.kind == "bubble"
                       else page_data.freeform_texts[e.index])
            key = keys.get(id(element), ("b" if e.kind == "bubble" else "f") + str(e.index))
            if key not in report.pieces:
                drawn[key] = int(round(e.plan_after.font_size))
                angles[key] = int(round(e.plan_after.angle))
        # 여러 자리의 부모 크기는 가장 크게 그린 조각의 크기다.
        for key, parts in report.pieces.items():
            drawn[key] = max(part["size"] for part in parts)
        self._record_page(SIZES_FILE, page_data.source_page, drawn)
        numbers = received.line_numbers()
        self._record_page(STYLES_FILE, page_data.source_page, {
            key: {"style": report.auto_styles[key], "speech": element.speech_style, "size": drawn.get(key),
                  "box": [int(v) for v in element.text_box],
                  **({"angle": angles[key]} if key in angles else {}),
                  **report.drawn.get(key, {}),
                  **({"pieces": report.pieces[key]} if key in report.pieces else {})}
            for element in received.text_elements() if (key := numbers[id(element)]) in report.auto_styles})

    def _record_page(self, name: str, page_name: str, values: dict) -> None:
        """결과 폴더의 기록 파일(name)에 쪽 하나의 값을 적는다. 남기지 못해도 식자 결과는 그대로 둔다."""
        path = os.path.join(self.output_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                pages = json.load(f)
        except (FileNotFoundError, ValueError):
            pages = None
        except OSError as e:  # 지금 읽을 수 없는 기록 — 새로 쓰면 다른 쪽의 기록까지 잃는다
            logger.warning("식자 기록 %s을(를) 읽지 못해 이 쪽은 남기지 않습니다: %s (오류 번호 %s)", name, type(e).__name__, e.errno)
            return
        if not isinstance(pages, dict):  # 아직 없거나 깨진 기록 — 새로 쓴다
            pages = {}
        pages[page_name] = values
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(pages, f, ensure_ascii=False)
            replace_file(path + ".tmp", path)
        except OSError as e:
            logger.warning("식자 기록 %s을(를) 남기지 못했습니다: %s (오류 번호 %s)", name, type(e).__name__, e.errno)

    def _load_page_batch(self, batch_pages: Sequence[PageData], path_map) -> Tuple[List[PageData], List[str]]:
        """원본을 읽어 붙인 페이지와 읽지 못한 페이지 이름."""
        batch_entries = []
        missing = []
        for page_data in batch_pages:
            original_path = path_map.get(page_data.source_page)
            if not original_path:
                logger.warning("쪽에 해당하는 원본 경로를 찾을 수 없습니다.")
                missing.append(page_data.source_page)
                continue
            batch_entries.append((page_data, original_path))

        if not batch_entries:
            return [], missing

        worker_count = min(max(1, int(config.PASS2_IMAGE_LOAD_WORKERS)), len(batch_entries))
        paths = [path for _, path in batch_entries]
        read = partial(_read_image_rgb, fingerprints=self.fingerprints)
        if worker_count == 1:
            images_rgb = [read(path) for path in paths]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                images_rgb = list(executor.map(read, paths))

        loaded_pages = []
        failed_names = []
        for (page_data, original_path), image_rgb in zip(batch_entries, images_rgb):
            if image_rgb is None:
                failed_names.append(page_data.source_page)
                logger.warning("원본 이미지를 읽지 못했습니다.")
                continue
            page_data.image_rgb = image_rgb
            loaded_pages.append(page_data)

        return loaded_pages, missing + failed_names

    def _notify_load_failure(self, failed_names):
        logger.warning("%d개의 페이지 로딩에 실패했습니다.", len(failed_names))
        self.callback(ProgressEvent(
            PipelinePhase.PASS2_PAGE, 0, 0,
            f"그림을 읽지 못한 쪽이 있습니다: {', '.join(failed_names[:3])}"
            f"{'…' if len(failed_names) > 3 else ''}",
            level=EventLevel.WARNING,
            extras={"failed_count": len(failed_names), "failed_pages": failed_names},
        ))

    @staticmethod
    def _release_batch(loaded_pages: Sequence[PageData]) -> None:
        for page_data in loaded_pages:
            page_data.image_rgb = None
