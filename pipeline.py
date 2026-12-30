import copy
import logging
import os
import threading
from enum import StrEnum

import numpy as np
import torch

from src import break_request, config, detection, fit_translation, model_files, model_loader, phrase_rules, serialization
from src.checkpoint import CheckpointManager
from src.data_models import TranslationStatus
from src.font_relative import apply_book_styles, harmonize_typeset_freeforms, prepare_book_styles
from src.pass1_stage import Pass1Stage
from src.pass2_stage import Pass2Stage
from src.progress import EventLevel, GpuMemoryShort, ProgressCallback, ProgressEvent, PipelinePhase, StageClock, noop_callback
from src.text_filters import dialogue_size, split_logo_parts
from src.utils import list_page_images, read_image_bgr

logger = logging.getLogger(__name__)


class RunMode(StrEnum):
    """한 번의 실행 방식."""
    RESUME = "resume"        # 이어하기: 끝난 페이지는 건너뛰고 남은 것만 (끝난 책이면 바로 끝남)
    FRESH = "fresh"          # 새로 번역: 기존 대사집은 백업해 두고 처음부터
    RETYPESET = "retypeset"  # 식자만 다시: 저장된 번역으로 지우기·식자만 (번역 요청·1단계 모델 없음)
    REBREAK = "rebreak"      # 줄바꿈 다듬기: 저장된 번역문에 끊어 읽기 표시만 받아 적고 지우기·식자를 다시 (번역은 그대로)
    RETRANSLATE = "retranslate"  # 고른 쪽만 번역을 새로 받아 다시 쓰기: 찾은 글과 읽은 원문, 사람이 고친 번역은 그대로
    REREAD = "reread"        # 고른 쪽만 글 찾기부터 다시 하기


PAGE_MODES = (RunMode.RETRANSLATE, RunMode.REREAD)  # 고른 쪽(only_pages)의 번역을 새로 받는 방식
_ANSWER_FIELDS = ("translated_text", "translation_status", "break_marks", "breaks_choice")  # 번역을 새로 받으면 바뀌는 값

# 책 단위 글씨체 판정(apply_book_styles)이 대사에 쓰는 값 — 의심 대사 확인이 번역할지를 바꾼 쪽은 판정 전 값으로 돌려
# 다시 정한다
_STYLE_FIELDS = ("font_size", "font_char_ratio", "font_style", "font_style_raw", "font_style_scores", "font_style_reason")


def _mostly_inside(box, outer) -> bool:
    """box의 절반 넘게 outer 안에 있는가."""
    width = min(box[2], outer[2]) - max(box[0], outer[0])
    height = min(box[3], outer[3]) - max(box[1], outer[1])
    return min(width, height) > 0 and width * height * 2 > (box[2] - box[0]) * (box[3] - box[1])


def _typeset_view_keeping_logos(page):
    """번역된 대사만 남긴 사본 — 일부만 번역된 도안 로고 조각은 빼서 로고 전체를 원문으로 둔다."""
    view = page.typeset_view()
    logo_parts = split_logo_parts(page, dialogue_size(page.speech_bubbles))
    if logo_parts:
        view.freeform_texts = [t for t in view.freeform_texts if id(t) not in logo_parts]
        logger.info("로고 조각 %d개를 식자에서 제외합니다.", len(logo_parts))
    # 원문으로 둘 글자 자리 — 지우기가 번역된 글자 곁 조각을 더 지울 때 이 자리는 건드리지 않는다 (대사집에는 안 씀)
    erased = view.erase_view()
    kept = {id(e) for e in erased.text_elements()}
    # 사용자가 그 위에 직접 넣은 글이 있으면 그 글의 자리로 보고 함께 지운다
    added = [t.text_box for t in erased.freeform_texts if t.user_added]
    view.untouched_boxes = [e.text_box for e in page.text_elements()
                            if id(e) not in kept and not any(_mostly_inside(e.text_box, box) for box in added)]
    if added:  # 늘 원문으로 두는 번호 칸과 보존 영역도 마찬가지다
        view.label_boxes, view.panel_boxes = ([box for box in boxes if not any(_mostly_inside(box, own) for own in added)]
                                              for boxes in (view.label_boxes, view.panel_boxes))
        view.protected_polygons = [points for points in view.protected_polygons if not any(
            _mostly_inside([*map(min, zip(*points)), *map(max, zip(*points))], own) for own in added)]
    return view


def _translation_print(page):
    """쪽 대사들의 (번역, 번역할지) — 먼저 쓴 쪽의 대사가 그 뒤에 바뀌었는지 견준다."""
    return tuple((element.translated_text, element.translation_status) for element in page.text_elements())


def _ask_again(page) -> dict:
    """쪽의 대사를 번역 전으로 되돌리고 {대사 객체 id: 되돌리기 전 값(_ANSWER_FIELDS)}을 돌려준다 — 사람이 번역을 적은 대사는 그대로
    둔다."""
    before = {}
    for element in page.text_elements():
        if element.user_added or element.auto_text is not None:
            continue
        before[id(element)] = tuple(getattr(element, name) for name in _ANSWER_FIELDS)
        element.translated_text = element.break_marks = element.breaks_choice = None
        element.translation_status = TranslationStatus.PENDING
    return before


def _untranslated_count(page) -> int:
    return sum(element.needs_translation for element in page.text_elements())


def _resized(source: str, result: str) -> bool:
    """원고 그림(source)의 크기가 그 쪽을 전에 쓴 그림(result)과 다른지 — 둘 가운데 읽지 못하는 것이 있으면 False."""
    images = read_image_bgr(source), read_image_bgr(result)
    return all(image is not None for image in images) and images[0].shape != images[1].shape


class MangaTranslationPipeline:
    def __init__(self, progress_callback: ProgressCallback = None):
        """파이프라인을 초기화합니다. 모델은 실행 시점에 지연 로드합니다."""
        self.callback = progress_callback or noop_callback
        # 웹은 실행마다 이 값을 바꿔 끼운 뒤 run()을 부른다
        self.run_mode = RunMode.RESUME
        self.output_dir = config.OUTPUT_DIR
        self.models = {}
        # 1단계 모델을 읽는 동안 잡는다 — 미리 읽기(preload_models)와 실행이 같은 모델을 두 번 읽지 않게
        self.models_lock = threading.Lock()
        self.clock = StageClock()  # 실행마다 새로 만든다
        # UI가 실행 중 중단 신호를 보낼 수 있도록 교체 가능한 콜러블로 둔다.
        # 각 단계는 배치/페이지 경계에서만 확인하므로 체크포인트가 항상 유효하다.
        self.should_stop = None
        # 식자만 다시에서 이 쪽들만 다시 쓴다 (웹의 번역 고치기 — 쪽 이름 집합, 비우면 책 전체). 고른 쪽만 다시 번역할 때는 그 쪽들
        self.only_pages = None
        self.pass1_stage = Pass1Stage(
            models=self.models,
            output_dir=self.output_dir,
            # 웹이 실행마다 self.callback을 바꿔 끼우므로 호출 시점의 것으로 넘긴다
            progress_callback=lambda event: self.callback(event),
            should_stop=self._stop_requested,
            models_lock=self.models_lock,
        )
        self.pass1_stage.while_translating = self._prepare_typesetting
        self.pass1_stage.typeset_translated = self._typeset_translated
        # 번역 답을 기다리는 동안 먼저 쓰기 (run이 실행마다 비운다) — 먼저 쓴 쪽 {이름: 그때의 _translation_print}, 써 본 쪽
        # 이름, 그 실행의 (그림 경로, 체크포인트), 식자 준비를 마친 책의 쪽 (준비 전에는 None)
        self._early = {}
        self._early_tried = set()
        self._early_paths = None
        self._early_book = None
        self._early_styles = None
        self._style_fingerprints = None
        self._new_run = None  # 처음부터 다시 번역하는 책의 기록 — 번역을 하나도 받지 못하고 끝나면 전으로 되돌린다

    def _stop_requested(self) -> bool:
        return bool(self.should_stop and self.should_stop())

    def preload_models(self) -> bool:
        """1단계 모델(글자 찾기·읽기·크기)을 미리 읽고, 빈 쪽으로 글자 찾기를 한 번 돌려 첫 호출 준비까지 치른다.

        프로그램을 켠 뒤 첫 책이 이 시간을 기다리지 않게 뒤에서 부른다. 이미 읽었으면 아무것도 하지 않고 False.
        직접 만든 모델 파일을 아직 받지 않았으면 건너뛴다 — 받기는 번역을 시작할 때 진행 표시와 함께 한다.
        읽는 동안 번역이 시작되면 1단계가 같은 잠금에서 끝나기를 기다렸다가 읽어 둔 모델을 그대로 쓴다.
        """
        if model_files.missing_files():
            return False
        with self.models_lock:
            if "detection" in self.models and "ocr" in self.models:
                return False
            self.models.update(model_loader.load_detection_ocr_models())
            detection.detect_objects(self.models["detection"], [np.full((1600, 1120, 3), 255, np.uint8)])
        logger.info("1단계 모델을 미리 읽어 두었습니다.")
        return True

    def run(self, mode=None):
        """전체 만화 번역 및 식자 프로세스를 실행합니다.

        mode: RunMode (비우면 self.run_mode).
        """
        try:
            try:
                return self._run(mode)
            except BaseException:
                self.pass1_stage.abort_review()
                raise
        except torch.OutOfMemoryError as error:
            model_loader.free_unused_memory()
            raise GpuMemoryShort("그래픽카드 메모리가 부족해 멈췄습니다. 그래픽카드를 쓰는 다른 프로그램을 닫거나, 설정의 ‘컴퓨터’에서 "
                                 "배치 크기를 낮춘 뒤 다시 시도하세요.") from error
        finally:
            self._keep_last_translation()
            # 다음 책이나 새 실행에 이전 판정·원고를 남기지 않는다.
            self._early_styles = None
            self._early_book = None
            self._style_fingerprints = None

    def _run(self, mode):
        mode = RunMode(mode or self.run_mode)
        logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s', datefmt='%H:%M:%S')
        logger.info(f"Using device: {config.DEVICE} / 실행 방식: {mode.value}")
        self.clock = StageClock()
        self.pass1_stage.clock = self.clock
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        os.makedirs(self.output_dir, exist_ok=True)
        # UI에서 실행 중 출력 폴더를 바꿔도 Pass 1 산출물(JSON)이 같은 폴더로 가도록 동기화
        self.pass1_stage.output_dir = self.output_dir
        self.pass1_stage.dictionary_unread = False

        image_paths = list_page_images(config.INPUT_DIR)
        if not image_paths:
            logger.info("입력 폴더에 처리할 이미지가 없습니다.")
            return

        # 릴리즈로 배포하는 모델 파일은 없으면 여기서 받는다 — 처음 실행하는 사람이 손으로 받지 않게
        if not model_files.ensure_model_files(self.callback, self._stop_requested):
            return  # 받는 중에 멈춰 달라고 했다

        only_pages = set(self.only_pages or ()) if mode in (RunMode.RETYPESET, *PAGE_MODES) else set()
        if mode in PAGE_MODES and not only_pages:
            raise ValueError("다시 번역할 쪽을 고르지 않았습니다.")
        ckpt = self._open_checkpoint(image_paths, mode, only_pages)
        self._style_fingerprints = ckpt.page_fingerprints
        self._early, self._early_tried, self._early_paths, self._early_book = {}, set(), (image_paths, ckpt), None
        loaded = self._load_pages(mode, image_paths, ckpt, only_pages)
        if loaded is None:
            return
        all_page_data, book_pages = loaded
        # 먼저 쓴 뒤 인명 표기 맞추기로 대사가 바뀐 쪽은 다시 쓴다 — 여기서 멈추고 나가도 다음 실행이 다시 쓰게 먼저 지운다
        self._drop_changed_early(book_pages, ckpt)
        # 번역한 실행이면 뒤로 보낸 의심 대사 확인을 끝내고 나가야 한다
        translating = mode in (RunMode.RESUME, RunMode.FRESH)
        if not all_page_data:
            if translating:
                self._finish_check_and_redo(book_pages or [], ckpt)
            logger.info("처리할 데이터가 없어 파이프라인을 종료합니다.")
            return

        if self._stop_requested():
            if translating:
                self._finish_check_and_redo(book_pages, ckpt)
            self._emit_stopped()
            return

        all_page_data, untranslated_pages = self._drop_untranslated(all_page_data)
        if untranslated_pages and not all_page_data:
            if translating:
                self._finish_check_and_redo(book_pages, ckpt)
            logger.warning("번역된 페이지가 없어 식자 단계를 건너뜁니다.")
            return

        # 지우기·식자는 번역된 대사만 다룬다 — 번역 제외로 답한 대사는 원문을 그대로 둔다
        all_page_data = [_typeset_view_keeping_logos(page) for page in all_page_data]
        if translating:
            styles = {id(e): tuple(getattr(e, name) for name in _STYLE_FIELDS)
                      for page in book_pages for e in page.text_elements()}
        # 글씨체는 책 단위로 정한다 — 모양 6분류 + 책 기준 굵기 (출력 폴더 font_style.json, 대사집에는 안 씀)
        if mode == RunMode.FRESH and self._early_styles is None:
            phrase_rules.start_preparation()
        self._apply_styles(book_pages, all_page_data)
        early_names = set(self._early)  # 번역 답을 기다리는 동안 먼저 쓴 쪽
        incomplete = bool(self._early_styles and self._early_styles.unreadable)
        if translating:
            # 의심 대사 확인은 Pass 1 끝에서 뒤로 보내 두었다 — 짧은 번역(켰을 때)과 함께 돌고, 답을 기다리는 동안 확인할
            # 대사가 없는 쪽을 먼저 지우고 쓴 뒤 여기서 답을 채운다
            if config.ENABLE_FIT_TRANSLATION and not incomplete:
                prints = {page.source_page: _translation_print(page) for page in book_pages}
                self._fit_translations(book_pages, all_page_data, ckpt)
                self._drop_changed_early(book_pages, ckpt)  # 짧은 번역으로 바뀐 쪽 — 이번 실행에서 먼저 쓴 쪽
                # 지난 실행에서 쓴 쪽도 짧은 번역으로 대사가 바뀌었으면 다시 쓴다
                self._redo_written({page.source_page for page in book_pages
                                    if _translation_print(page) != prints[page.source_page]}, ckpt)
                early_names = set(self._early)
            if not incomplete:
                early_names |= self._typeset_while_checking(book_pages, all_page_data, image_paths, ckpt,
                                                            done_before=len(early_names))
            all_page_data, changed_pages = self._finish_check(book_pages, ckpt, all_page_data, styles)
            # 확인·인명 표기 맞추기로 대사가 바뀐 쪽은 다시 쓴다 — 이번에 먼저 쓴 쪽이든 지난 실행에서 쓴 쪽이든
            early_names -= self._redo_written(changed_pages, ckpt)
        elif mode in PAGE_MODES and config.ENABLE_FIT_TRANSLATION and not incomplete:
            self._fit_translations(book_pages, all_page_data, ckpt, again=only_pages)
        pages_to_process = ckpt.get_pass2_remaining_pages(all_page_data)
        remaining_names = {page.source_page for page in pages_to_process}
        skipped_pages = [page for page in all_page_data
                         if page.source_page not in remaining_names and page.source_page not in early_names]

        if skipped_pages:
            self._emit_skipped_pages(skipped_pages, all_page_data)

        failed_pages = []
        if pages_to_process:
            failed_pages = self._inpaint_and_draw_streaming(pages_to_process, image_paths, ckpt,
                                                            done_before=len(early_names))
        if pages_to_process or early_names:
            self._emit_stage_times(len(pages_to_process) + len(early_names))
        else:
            logger.info("Pass 2 체크포인트가 이미 완료되어 렌더링을 건너뜁니다.")

        if self._stop_requested():
            self._emit_stopped()
            return

        # 모든 입력이 번역·식자·저장까지 끝났을 때만 완료로 기록한다
        complete = (not untranslated_pages and not failed_pages
                    and ckpt.is_pass2_done([os.path.basename(path) for path in image_paths]))
        self._report_finish(ckpt, image_paths, only_pages, failed_pages, complete)

    def _keep_last_translation(self):
        """처음부터 다시 번역했는데 번역을 하나도 받지 못했으면 전의 번역본을 되살리고 알린다."""
        ckpt, self._new_run = self._new_run, None
        try:
            kept = ckpt is not None and ckpt.undo_new_run()
        except Exception:  # noqa: BLE001 — 되살리지 못해도 백업이 남아 있다. 원래 오류를 가리지 않는다
            logger.error("전의 번역본을 되살리지 못했습니다. 번역은 백업 파일에 남아 있습니다.")
            return
        if kept:
            self.callback(ProgressEvent(
                PipelinePhase.LOADING_MODELS, 0, 0,
                "새 번역을 하나도 받지 못해 전의 번역본을 그대로 두었습니다. 다시 번역하려면 ‘처음부터 다시 번역’을 다시 누르세요.",
                level=EventLevel.WARNING, extras={"new_run_undone": True}))

    def _open_checkpoint(self, image_paths, mode, only_pages=()):
        """출력 폴더의 체크포인트를 열고 입력 그림 지문을 맞춘다 — 내용이 바뀐 입력은 알린다(새로 번역이면 알리지 않는다). 글자만 다시
        쓰는 실행은 그 쪽의 번역을 그대로 둔다(_changed_sources). 고른 쪽만 하는 실행은 다른 쪽을 건드리지 않고, 고른 쪽을 다시 번역할
        때는 새 번역을 받은 뒤에 맞춘다(replace_pages)."""
        ckpt = CheckpointManager(self.output_dir, config.INPUT_DIR)
        ckpt.load_or_create(len(image_paths), restart=mode == RunMode.FRESH)
        if mode == RunMode.FRESH:  # 지문을 맞추기 전에 비운다 — 바뀐 쪽이 있으면 읽을 수 없는 대사집을 읽다가 멈춘다
            logger.info("새로 번역: 기존 대사집은 백업하고 처음부터 시작합니다.")
            self._new_run = ckpt
            ckpt.reset_for_new_run()
        changed, absent = ckpt.sync_input_fingerprints(image_paths, () if mode in PAGE_MODES else only_pages or None,
                                                       keep_changed=mode in (RunMode.RETYPESET, RunMode.REBREAK))
        if absent:
            self.callback(ProgressEvent(
                PipelinePhase.LOADING_MODELS, 0, 0,
                f"원고에서 빠진 {len(absent)}쪽은 건너뜁니다. 번역은 남겨 두었으니 그림을 되돌려 놓고 ‘이어서 번역’을 누르면 "
                "다시 번역하지 않고 씁니다",
                level=EventLevel.WARNING, extras={"absent_pages": absent},
            ))
        if changed and mode != RunMode.FRESH:
            self.callback(ProgressEvent(
                PipelinePhase.LOADING_MODELS, 0, 0,
                f"원본 그림이 바뀐 {len(changed)}쪽은 전의 번역을 쓰지 않고 새로 번역합니다. "
                "전의 번역문은 번역본 폴더에 백업했습니다.",
                level=EventLevel.WARNING, extras={"changed_pages": changed},
            ))
        return ckpt

    def _load_pages(self, mode, image_paths, ckpt, only_pages):
        """(식자할 쪽, 책 전체 쪽). 식자만 다시와 줄바꿈 다듬기는 저장된 대사집을, 그 밖에는 1단계(읽기·번역)를 돌려 얻는다.
        저장된 번역이 없거나, 줄바꿈 다듬기가 표시를 받지 못했거나 멈췄으면 알리고 None."""
        if mode in (RunMode.RESUME, RunMode.FRESH):
            all_page_data = self.pass1_stage.run(image_paths, ckpt=ckpt)
            return all_page_data, all_page_data
        rebreak, resized = mode == RunMode.REBREAK, set()
        if mode in PAGE_MODES:
            only_pages &= self._translate_again(mode, image_paths, ckpt, only_pages)
            if not only_pages:
                return None
            ckpt.redraw_pages(only_pages)
        elif rebreak:
            logger.info("줄바꿈 다듬기: 저장된 번역문에 끊어 읽기 표시를 받아 지우기·식자를 다시 합니다 (번역은 그대로).")
        else:
            logger.info("식자만 다시: 저장된 번역으로 지우기·식자만 합니다 (번역 요청 없음)%s.",
                        f" — {len(only_pages)}쪽만" if only_pages else "")
        all_page_data = self.pass1_stage.sort_page_data_by_input_order(ckpt.load_pass1_data(), image_paths)
        if not all_page_data:
            message = (f"저장된 번역이 없어 {'줄바꿈을 다듬을' if rebreak else '글자만 다시 쓸'} 수 없습니다. "
                       "‘번역 시작’이나 ‘이어서 번역’으로 먼저 번역하세요.")
            logger.warning(message)
            self.callback(ProgressEvent(PipelinePhase.COMPLETE, 0, 0, message, level=EventLevel.ERROR))
            return None
        if mode not in PAGE_MODES:
            chosen = only_pages or {page.source_page for page in all_page_data}
            resized = self._changed_sources(image_paths, ckpt, chosen)
            if chosen <= resized:
                return None
            all_page_data = [page for page in all_page_data if page.source_page not in resized]
            # 줄바꿈 표시를 다 받아 적은 뒤에 식자 기록을 지운다 — 묻는 동안 멈추면 책은 앞서 쓴 그대로 남는다
            if rebreak and not self._mark_breaks(all_page_data, ckpt):
                return None
            if only_pages:
                ckpt.redraw_pages(only_pages - resized)
            else:
                ckpt.reset_pass2(chosen - resized if resized else None)
        book_pages = all_page_data  # 글씨체 판정(굵기 기준)은 고른 쪽만이 아니라 늘 책 전체로 한다
        if only_pages:
            all_page_data = [page for page in all_page_data if page.source_page in only_pages]
        missing = 0 if only_pages else len(image_paths) - len(all_page_data) - len(resized)
        if missing:
            self.callback(ProgressEvent(
                PipelinePhase.TRANSLATION, 0, len(image_paths),
                f"아직 번역하지 않은 {missing}쪽은 건너뜁니다. ‘이어서 번역’으로 번역할 수 있습니다.",
                level=EventLevel.WARNING,
            ))
        return all_page_data, book_pages

    def _changed_sources(self, image_paths, ckpt, chosen) -> set:
        """저장된 번역으로 글자만 다시 쓸 때 원고 그림이 번역할 때와 달라진 쪽을 다루고, 그림의 크기까지 달라진 쪽들을 돌려준다 —
        대사의 자리가 맞지 않으므로 쓰지 않는다. 다시 쓸 쪽(chosen)에 달라진 쪽이 있으면 알리고, 하나도 쓸 수 없으면 오류로 알린다."""
        changed = {os.path.basename(path): path for path in image_paths if ckpt.input_changed(os.path.basename(path))}
        resized = {name for name, path in changed.items() if _resized(path, os.path.join(self.output_dir, name))}
        again, left, nothing = chosen & changed.keys() - resized, chosen & resized, chosen <= resized
        if again:
            self.callback(ProgressEvent(
                PipelinePhase.LOADING_MODELS, 0, 0,
                f"원본 그림이 번역할 때와 다른 {len(again)}쪽도 저장된 번역으로 다시 씁니다. 글자 자리가 맞지 않으면 그 쪽을 열어 "
                "‘이 쪽만 다시 번역’을 누르세요.", level=EventLevel.WARNING))
        if left:
            self.callback(ProgressEvent(
                PipelinePhase.COMPLETE if nothing else PipelinePhase.LOADING_MODELS, 0, 0,
                f"원본 그림의 크기가 바뀐 {len(left)}쪽은 글자 자리가 맞지 않아 다시 쓰지 않았습니다. 번역은 그대로 있습니다. 바뀐 그림으로 "
                "번역하려면 그 쪽을 열어 ‘이 쪽만 다시 번역’을 누르세요.",
                level=EventLevel.ERROR if nothing else EventLevel.WARNING))
        return resized

    def _translate_again(self, mode, image_paths, ckpt, only_pages) -> set:
        """고른 쪽만 번역을 새로 받아 대사집의 그 쪽을 바꾸고 바꾼 쪽 이름들을 돌려준다. 번역을 다 받은 뒤에 한 번에 바꿔 쓰므로, 그 전에
        멈추거나 오류가 나면 대사집과 그림은 그대로다. 새 번역을 받지 못한 대사에는 전의 번역을 남긴다. 원고 그림이 바뀐 쪽은 전에
        찾은 글이 맞지 않으므로 글 찾기부터 한다."""
        saved = {page.source_page: page for page in ckpt.load_pass1_data()}
        names = [name for name in map(os.path.basename, image_paths) if name in only_pages]
        if not names:
            raise ValueError("원본 폴더에서 다시 번역할 쪽을 찾지 못했습니다.")
        chosen = {name: saved.get(name) if mode == RunMode.RETRANSLATE and not ckpt.input_changed(name) else None
                  for name in names}
        missing = {name: _untranslated_count(saved[name]) for name in names if name in saved}
        before = {}
        for page in filter(None, chosen.values()):
            before.update(_ask_again(page))
        translated = self.pass1_stage.translate_pages(
            image_paths, chosen, [page for name, page in saved.items() if name not in only_pages])
        if self._stop_requested():
            self._emit_stopped()
            return set()
        changed, kept, asked, silent = [], 0, False, False
        for page in translated:
            lines = [e for e in page.text_elements() if chosen[page.source_page] is None or id(e) in before]
            unanswered = [e for e in lines if e.needs_translation]
            asked = asked or bool(lines)
            if not any(e.translation_status == TranslationStatus.TRANSLATED for e in lines) \
                    and (unanswered or page.source_page in saved):
                silent = silent or bool(lines) and not unanswered
                continue
            for element in unanswered:
                values = before.get(id(element))
                if values and values[1] not in (TranslationStatus.PENDING, TranslationStatus.FAILED):
                    kept += 1
                    for name, value in zip(_ANSWER_FIELDS, values):
                        setattr(element, name, value)
            if lines and _untranslated_count(page) <= missing.get(page.source_page, len(lines)):
                changed.append(page)
        if not asked:
            self.callback(ProgressEvent(
                PipelinePhase.COMPLETE, 0, 0, "새로 번역할 대사가 없어 그대로 두었습니다. 직접 고친 대사는 다시 번역하지 않습니다."
                if before or mode == RunMode.RETRANSLATE else "이 쪽에서 번역할 글을 찾지 못해 그대로 두었습니다.", level=EventLevel.ERROR))
            return set()
        if not changed:
            if silent:
                self.callback(ProgressEvent(
                    PipelinePhase.COMPLETE, 0, 0, "번역 AI가 이 쪽의 글을 모두 번역하지 않을 글로 답해 전의 번역을 그대로 두었습니다.",
                    level=EventLevel.ERROR))
                return set()
            self.callback(ProgressEvent(
                PipelinePhase.LOADING_MODELS, 0, 0, "새 번역을 다 받지 못해 전의 번역을 그대로 두었습니다. 잠시 뒤 다시 번역해 보세요.",
                level=EventLevel.WARNING, extras={"new_run_undone": True}))
            return set()
        if kept:
            self.callback(ProgressEvent(
                PipelinePhase.TRANSLATION, 0, 0, f"대사 {kept}개는 새 번역을 받지 못해 전의 번역을 그대로 두었습니다.",
                level=EventLevel.WARNING))
        replaced = ckpt.replace_pages(changed)
        self.callback(ProgressEvent(PipelinePhase.SAVING_JSON, 0, 0, f"{len(replaced)}쪽의 새 번역을 저장했습니다",
                                    extras={"replaced_pages": replaced}))
        return set(replaced)

    def _mark_breaks(self, book_pages, ckpt) -> bool:
        """줄바꿈 다듬기의 앞 절반 — 번역문에 끊어 읽기 표시를 받아 대사와 대사집에 적는다. 다시 쓸 까닭이 없으면(멈춤,
        물었지만 답을 하나도 못 받음) 알리고 False."""
        with self.clock.measure("끊어 읽기 표시"):
            result = break_request.mark_book(book_pages, ckpt.json_path, model_loader.load_translator_session,
                                             config.AGY_SESSIONS, self.callback, self._stop_requested)
        if self._stop_requested():
            self._emit_stopped()
            return False
        asked, answered = result["asked"], result["answered"]
        if asked and not answered:
            message = "줄바꿈 위치를 받지 못했습니다. 설정의 ‘연결 확인’으로 번역 연결을 확인하고 다시 해 보세요."
            logger.warning(message)
            self.callback(ProgressEvent(PipelinePhase.COMPLETE, 0, 0, message, level=EventLevel.ERROR))
            return False
        if answered < asked:
            self.callback(ProgressEvent(
                PipelinePhase.TRANSLATION, answered, asked,
                f"줄바꿈 위치를 받지 못한 대사 {asked - answered}개는 그대로 둡니다 — "
                "'줄바꿈 다듬기'를 다시 하면 그 대사만 묻습니다",
                level=EventLevel.WARNING, extras={"break_missed": asked - answered},
            ))
        message = (f"대사 {answered}개 가운데 {result['marked']}개에서 줄바꿈 위치를 받았습니다" if asked
                   else "새로 물을 대사가 없어 받아 둔 위치로 글자만 다시 씁니다")
        logger.info(message)
        self.callback(ProgressEvent(PipelinePhase.TRANSLATION, answered, asked, message,
                                    extras={"break_answered": answered, "break_marked": result["marked"]}))
        return True

    def _drop_untranslated(self, all_page_data):
        """(식자할 쪽, 뺀 쪽) — 번역이 덜 된 페이지(실패·대기 대사가 남은 페이지)는 식자하지 않는다. 반쯤 번역된 페이지를
        내보내지 않도록. 체크포인트도 미완료로 남아 재실행 시 남은 대사만 다시 요청한다."""
        untranslated_pages = [page for page in all_page_data if not page.is_translated]
        if not untranslated_pages:
            return all_page_data, untranslated_pages
        names = [page.source_page for page in untranslated_pages]
        logger.warning("번역이 끝나지 않은 %d쪽을 식자에서 제외합니다.", len(names))
        self.callback(ProgressEvent(
            PipelinePhase.TRANSLATION, 0, len(all_page_data),
            f"번역하지 못한 대사가 있는 {len(names)}쪽은 아직 완성하지 않았습니다. ‘이어서 번역’을 누르면 남은 대사만 다시 요청합니다.",
            level=EventLevel.WARNING,
            extras={"untranslated_pages": names},
        ))
        untranslated_names = set(names)
        return [p for p in all_page_data if p.source_page not in untranslated_names], untranslated_pages

    def _report_finish(self, ckpt, image_paths, only_pages, failed_pages, complete):
        """실행을 끝내며 완료 여부를 체크포인트에 남기고 알린다 — 고른 쪽만 다시 쓴 경우는 식자 기록으로 책의 완료를 본다."""
        if only_pages:
            names = [os.path.basename(path) for path in image_paths]
            if not failed_pages and ckpt.is_pass2_done(names):
                ckpt.mark_complete()
            if failed_pages:
                self.callback(ProgressEvent(
                    PipelinePhase.COMPLETE, 1, 1,
                    f"고른 {len(only_pages)}쪽 가운데 {len(failed_pages)}쪽을 만들지 못했습니다 — 다시 실행하면 그 쪽만 처리합니다",
                    level=EventLevel.WARNING,
                ))
            else:
                self.callback(ProgressEvent(PipelinePhase.COMPLETE, 1, 1, f"고른 {len(only_pages)}쪽을 다시 썼습니다"))
            return
        if complete:
            ckpt.mark_complete()
            self.callback(ProgressEvent(PipelinePhase.COMPLETE, 1, 1, "모든 프로세스 완료"))
            logger.info("모든 프로세스 완료.")
        else:
            self.callback(ProgressEvent(
                PipelinePhase.COMPLETE, 1, 1,
                "아직 완성하지 못한 쪽이 있습니다. ‘이어서 번역’을 누르면 남은 쪽만 마저 합니다.",
                level=EventLevel.WARNING,
            ))
            logger.info("일부 페이지 미완료로 종료 (다음 실행에서 이어서 처리).")

    def _fit_translations(self, book_pages, typeset_pages, ckpt, again=()):
        """미처리된 어려운 말풍선의 짧은 번역을 요청한다 (ENABLE_FIT_TRANSLATION). 실패하면 받은 번역을 유지한다. again은 번역을
        새로 받아 전의 처리 이력을 버릴 쪽들."""
        if self._stop_requested():
            return
        self.callback(ProgressEvent(PipelinePhase.TRANSLATION, 0, 0, "좁은 말풍선에 맞춰 짧은 번역을 받는 중...",
                                    extras={"fit_started": True}))
        try:
            fit_translation.forget_pages(self.output_dir, again)
            with self.clock.measure("짧은 번역"):
                record = fit_translation.shorten_hard_bubbles(
                    book_pages, typeset_pages, self.output_dir, config.INPUT_DIR, ckpt.json_path,
                    model_loader.load_translator_session, self.pass1_stage.dictionary(),
                )
        except Exception as exc:  # noqa: BLE001 — 다듬기일 뿐, 실패해도 받은 번역으로 식자한다
            logger.warning("말풍선 번역 줄이기를 완료하지 못했습니다.")
            return
        if record and record["adopted"]:
            self.callback(ProgressEvent(
                PipelinePhase.TRANSLATION, 0, 0,
                f"좁은 말풍선 {record['requested']}곳 중 {len(record['adopted'])}곳을 짧은 번역으로 바꿨습니다",
                extras={"fit_adopted": len(record["adopted"])},
            ))

    def _typeset_while_checking(self, book_pages, typeset_pages, image_paths, ckpt, done_before=0):
        """의심 대사 확인 답을 기다리는 동안, 다시 묻는 대사가 없는 쪽을 먼저 지우고 쓴다 — 끝내고 저장한 쪽 이름.

        확인이 없거나 모든 쪽에 걸렸으면 아무것도 하지 않는다. 멈춤·저장 실패로 못 끝낸 쪽은 체크포인트에 남아 나중
        식자가 다시 한다. 답을 채운 뒤 대사가 바뀐 쪽(확인이 고친 인명 표기를 책 전체에 맞춘 쪽 포함)은 부르는 쪽이 다시
        쓴다. 확인 답을 기다리는 시간과 지우기·식자 시간이 겹친다. 진행 번호는 이번 실행에서 앞서 쓴 done_before쪽 뒤로
        센다."""
        held = self.pass1_stage.check_pages(book_pages)
        if held is None or self._stop_requested():
            return set()
        remaining = ckpt.get_pass2_remaining_pages(typeset_pages)
        early = [page for page in remaining if page.source_page not in held]
        if not early:
            return set()
        logger.info("의심 대사 확인 답을 기다리는 동안 확인할 대사가 없는 %d쪽을 먼저 씁니다 (나중에 쓸 쪽 %d)",
                    len(early), len(remaining) - len(early))
        self._inpaint_and_draw_streaming(early, image_paths, ckpt, done_before=done_before,
                                         total=done_before + len(remaining))
        return {page.source_page for page in early if ckpt.is_pass2_done([page.source_page])}

    @staticmethod
    def _redo_written(changed_pages, ckpt) -> set:
        """대사가 바뀐 쪽 가운데 이미 쓴 쪽을 식자 완료에서 지워 다시 쓰게 한다 — 지운 쪽 이름."""
        redo = {name for name in changed_pages if ckpt.is_pass2_done([name])}
        if redo:  # 빈 집합을 넘기면 모든 쪽이 지워진다 (reset_pass2)
            logger.info("다시 식자할 %d쪽을 체크포인트에서 미완료로 표시합니다.", len(redo))
            ckpt.reset_pass2(redo)
        return redo

    def _finish_check_and_redo(self, book_pages, ckpt):
        """식자 없이 끝내는 길에서 의심 대사 확인의 답을 채운다 — 확인이 대사를 고친 쪽 가운데 이미 쓴 쪽은 다음 실행이 다시
        쓰게 식자 완료에서 지운다 (그러지 않으면 대사집은 고친 번역, 그림은 옛 번역으로 남는다)."""
        _, changed_pages = self._finish_check(book_pages, ckpt)
        self._redo_written(changed_pages, ckpt)

    def _finish_check(self, book_pages, ckpt, typeset_pages=None, styles=None):
        """뒤에서 돈 의심 대사 확인의 답을 채우고 바뀐 번역만 대사집에 쓴다 — (식자용 쪽, 대사가 바뀐 쪽 이름).

        식자용 쪽(typeset_pages)을 주면, 확인이 번역할지를 바꾼(빼거나 되살린) 쪽만 다시 만들어 글씨체 판정 전 값(styles)에서
        다시 판정한 목록을 돌려준다. 대사가 바뀐 쪽에는 번역할지가 바뀐 쪽도 든다."""
        changed, flipped = self.pass1_stage.finish_check(book_pages)
        changed_ids = {id(element) for element in changed}
        changed_pages = set(flipped) | {page.source_page for page in book_pages
                                        if any(id(element) in changed_ids for element in page.text_elements())}
        if changed:
            try:
                serialization.save_translations(book_pages, changed, ckpt.json_path)
            except Exception as exc:  # noqa: BLE001 — 저장을 못 해도 이번 식자는 고친 번역으로 한다
                logger.warning("확인한 번역 변경사항을 저장하지 못했습니다.")
        if not typeset_pages or not flipped:
            return typeset_pages, changed_pages
        pages = {page.source_page: page for page in book_pages}
        rebuilt = []
        for i, view in enumerate(typeset_pages):
            page = pages.get(view.source_page)
            if view.source_page not in flipped or page is None:
                continue
            for element in page.text_elements():
                for name, value in zip(_STYLE_FIELDS, styles.get(id(element), ())):
                    setattr(element, name, value)
            typeset_pages[i] = _typeset_view_keeping_logos(page)
            rebuilt.append(typeset_pages[i])
        if rebuilt:
            logger.info("의심 대사 확인이 번역할지를 바꾼 %d쪽의 식자할 대사를 다시 골랐습니다", len(rebuilt))
            self._apply_styles(book_pages, rebuilt)
        return typeset_pages, changed_pages

    def _emit_stage_times(self, pages):
        """이번 실행에서 단계마다 걸린 시간을 한 줄로 알린다."""
        message = self.clock.summary(pages)
        logger.info(message)
        self.callback(ProgressEvent(PipelinePhase.COMPLETE, 0, 0, message,
                                    extras={"stage_seconds": dict(self.clock.seconds)}))

    def _emit_stopped(self):
        """중단 종료 — 체크포인트는 미완료로 남아 다음 실행에서 이어진다."""
        logger.info("사용자 요청으로 중단되었습니다 (체크포인트 유지).")
        self.callback(ProgressEvent(
            PipelinePhase.COMPLETE, 0, 1,
            "멈췄습니다. 끝낸 쪽까지 저장했고, ‘이어서 번역’을 누르면 이어서 합니다.",
            level=EventLevel.WARNING,
        ))

    def _emit_skipped_pages(self, skipped_pages, all_page_data):
        """체크포인트로 Pass 2를 건너뛴 페이지도 이전 결과를 다시 쓴 쪽으로 알린다 (결과 그림이 디스크에 있는 쪽만).

        디스크의 이전 결과 이미지를 그대로 쓴다 (사용자가 outputs를
        수동으로 지우지 않은 이상 파이프라인은 그 상태를 유지).
        """
        total = len(all_page_data)
        for page_data in skipped_pages:
            output_path = os.path.join(self.output_dir, page_data.source_page)
            if not os.path.exists(output_path):
                continue
            self.callback(ProgressEvent(
                PipelinePhase.PASS2_PAGE, all_page_data.index(page_data) + 1, total,
                f"{page_data.source_page} (이전 결과 재사용)", page_name=page_data.source_page,
                extras={"restored_from_disk": True},
            ))

    def _style_basis(self, book_pages):
        return prepare_book_styles(book_pages, self.output_dir, config.INPUT_DIR, self.callback,
                                   size_model=self.models.get("size"), fingerprints=self._style_fingerprints)

    def _apply_styles(self, book_pages, targets):
        # 식자용 사본은 원래 객체의 크기도 바꾼다. 재판정 때 보정된 크기를 입력으로 재측정하지 않는다.
        if self._early_book is not book_pages or self._early_styles is None:
            # 선행 준비가 없는 경로도 일시적인 원고 판독 실패만 한 번 더 시도한다.
            first_attempt = self._early_styles is None
            self._early_styles = self._style_basis(book_pages)
            if first_attempt and self._early_styles and self._early_styles.unreadable and not self._stop_requested():
                self._early_styles = self._style_basis(book_pages)
            self._early_book = book_pages
        for page in targets:
            harmonize_typeset_freeforms(page, self._early_styles)
        if self._early_styles is None:
            logger.warning("글씨체 판정 모델이 없어 1단계 판정을 그대로 씁니다")
            return
        apply_book_styles(book_pages, targets, self.output_dir, config.INPUT_DIR, self.callback,
                          prepared=self._early_styles)

    def _prepare_typesetting(self, book_pages):
        """쪽을 다 읽고 번역 답만 기다리는 동안 식자 준비 — 책의 글씨체를 판정하고 지우기 모델을 읽는다.

        글씨체 판정의 시작·끝은 알린다 (번역이 남아 있는 동안 화면은 단계를 바꾸지 않고 문구만 바꾼다).
        지우기 모델과 줄 나누기에 쓰는 형태소 분석기는 알림 없이 읽는다. 쓰기 단계는 이 결과(font_style.json, 모델)를
        그대로 쓴다.
        """
        # 기존 취소 확인을 통과한 뒤, 따로 진행할 수 있는 CPU 준비 작업만 병행한다.
        if self.models.get("size") is not None:
            phrase_rules.start_preparation()
        basis = self._style_basis(book_pages)
        self._early_styles = basis
        if basis is None or basis.unreadable:
            return  # 판독을 못 한 쪽이 있다. 먼저 그리지 말고 본 식자에서 누락분만 다시 시도한다.
        if "inpainting" not in self.models:
            self.models.update(model_loader.load_inpainting_model())
        phrase_rules.preload()
        self._early_book = book_pages  # 이제부터 번역을 받은 쪽은 먼저 쓴다

    def _typeset_translated(self, pages):
        """번역 답을 기다리는 동안 번역을 다 받은 쪽을 먼저 지우고 쓴다 (식자 준비를 마친 뒤부터).

        대사 사본으로 쓴다 — 책 단위 글씨체 보정이 대사집 저장에 섞이지 않고, 번역을 다 받은 뒤의 글씨체 판정은 원래
        대사에 한 번만 들어간다. 쓸 때의 번역을 남겨 두어, 그 뒤 대사가 바뀐 쪽은 _drop_changed_early나 의심 대사 확인
        뒤의 다시 쓰기가 다시 쓴다. 저장하지 못한 쪽은 번역을 다 받은 뒤 식자 단계가 다시 한다."""
        if self._early_book is None or self._stop_requested():
            return
        image_paths, ckpt = self._early_paths
        ready = [page for page in pages if page.is_translated and page.source_page not in self._early_tried
                 and not ckpt.is_pass2_done([page.source_page])]
        if not ready:
            return
        self._early_tried |= {page.source_page for page in ready}
        total = len(self._early) + sum(not ckpt.is_pass2_done([page.source_page]) for page in self._early_book)
        views = [_typeset_view_keeping_logos(copy.deepcopy(page)) for page in ready]
        self._apply_styles(self._early_book, views)
        logger.info("번역 답을 기다리는 동안 번역을 받은 %d쪽을 먼저 씁니다", len(ready))
        self._inpaint_and_draw_streaming(views, image_paths, ckpt, done_before=len(self._early), total=total)
        self._early.update({page.source_page: _translation_print(page) for page in ready
                            if ckpt.is_pass2_done([page.source_page])})

    def _drop_changed_early(self, book_pages, ckpt):
        """먼저 쓴 쪽 가운데 그 뒤 대사가 바뀐 쪽을 식자 완료에서 지워 다시 쓰게 한다."""
        pages = {page.source_page: page for page in book_pages}
        changed = {name for name, mark in self._early.items()
                   if name not in pages or _translation_print(pages[name]) != mark}
        if not changed:
            return
        logger.info("먼저 식자한 %d쪽을 재식자 대상으로 돌립니다.", len(changed))
        ckpt.reset_pass2(changed)
        for name in changed:
            del self._early[name]

    def _ensure_inpainting_model(self):
        """Pass 2 렌더링에 필요한 Inpainting 모델만 로드합니다."""
        if "inpainting" in self.models:
            return
        self.callback(ProgressEvent(PipelinePhase.LOADING_MODELS, 0, 1, "Inpainting 모델 로딩 중..."))
        self.models.update(model_loader.load_inpainting_model())
        self.callback(ProgressEvent(PipelinePhase.LOADING_MODELS, 1, 1, "Inpainting 모델 로딩 완료"))

    def _build_pass2_service(self) -> Pass2Stage:
        """Pass 2 실행 책임을 전달하는 서비스를 구성합니다."""
        return Pass2Stage(
            models=self.models,
            output_dir=self.output_dir,
            progress_callback=self.callback,
            ensure_inpainting_model=self._ensure_inpainting_model,
            fingerprints=self._style_fingerprints,
            should_stop=self._stop_requested,
            clock=self.clock,
        )

    def _inpaint_and_draw_streaming(self, pages_to_process, image_paths, ckpt=None, done_before=0, total=None):
        """Pass 2 실행을 전용 서비스에 위임합니다. 만들지 못한 페이지 이름(원본 없음·읽기 실패·저장 실패)을 돌려준다.

        두 번에 나눠 쓸 때는 앞서 끝낸 쪽 수(done_before)와 전체 쪽 수(total)로 진행 번호를 이어 센다."""
        total = max(int(total or 0), done_before + len(pages_to_process))
        # 판정 때 끝내 못 읽은 쪽이 뒤늦게 열려도 미완성 결과를 완료로 남기지 않는다.
        withheld = []
        if self._early_styles and self._early_styles.unreadable:
            blocked = self._early_styles.unreadable
            if self.only_pages:
                self.callback(ProgressEvent(PipelinePhase.PASS2_PAGE, done_before, total,
                                            "글씨체를 정하지 못해 고른 쪽을 다시 쓰지 못했습니다. 전에 만든 그림 파일은 그대로 있습니다.",
                                            level=EventLevel.WARNING))
                return [p.source_page for p in pages_to_process]
            withheld = [p.source_page for p in pages_to_process if p.source_page in blocked]
            if withheld:
                pages_to_process = [p for p in pages_to_process if p.source_page not in blocked]
                self.callback(ProgressEvent(PipelinePhase.PASS2_PAGE, done_before, total,
                                            f"글씨체를 정하지 못한 {len(withheld)}쪽은 건너뜁니다. ‘이어서 번역’을 누르면 다시 시도합니다.",
                                            level=EventLevel.WARNING, extras={"failed_count": len(withheld)}))
                if not pages_to_process:
                    return withheld
            if ckpt is not None:
                # 쪽마다 측정값이 같아도 책 전체의 상대 굵기·크기가 달라질 수 있다.
                ckpt.defer_style_pages(p.source_page for p in pages_to_process)
                self.callback(ProgressEvent(PipelinePhase.PASS2_PAGE, done_before, total,
                                            "글씨체를 정하지 못한 쪽이 있어 이번 결과는 임시입니다. ‘이어서 번역’을 누르면 글씨체를 다시 정합니다.",
                                            level=EventLevel.WARNING))
        # 첫 쪽이 끝나기까지(모델 준비 + 첫 묶음 지우기) 시간이 걸리므로 시작을 먼저 알린다
        self.callback(ProgressEvent(PipelinePhase.PASS2_PAGE, done_before, total,
                                    f"{len(pages_to_process)}쪽 지우고 쓰기를 시작합니다"))
        failed = self._build_pass2_service().run(pages_to_process, image_paths, ckpt, done_before=done_before, total=total)
        return withheld + failed
