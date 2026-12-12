"""줄바꿈 다듬기 — 저장된 번역문에 끊어 읽기 표시를 받아 대사와 대사집에 적는다 (번역문은 그대로 둔다).

묻는 대사는 번역된 대사 가운데 띄어쓰기가 있고 아직 표시를 받지 않은 것이다 (break_marks.wants_break_marks — 번역을 고친
대사는 다시 묻는다). 책의 대사를 쪽 차례대로 묶어 요청 여러 개를 동시에 보내고, 답을 못 받은 묶음의 대사는 그대로 두어
다음에 다시 묻는다.
"""
import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

from src import translator
from src.break_marks import BREAK_MARK, wants_break_marks
from src.data_models import PageData, TextElement, TranslationStatus
from src.progress import EventLevel, PipelinePhase, ProgressEvent
from src.serialization import save_translations

logger = logging.getLogger(__name__)

# 요청 하나에 싣는 대사 수의 상한 — 답은 받은 글을 다시 적는 것이라 대사 수만큼 걸린다
LINES_PER_REQUEST = 60


def lines_to_mark(pages: List[PageData]) -> Dict[str, TextElement]:
    """표시를 물을 대사 — '쪽.번호' → 대사 (쪽 차례, 쪽 안에서는 대사집 차례)."""
    found = {}
    for number, page in enumerate(pages, start=1):
        for index, element in enumerate(page.text_elements(), start=1):
            if (element.translation_status == TranslationStatus.TRANSLATED
                    and wants_break_marks(element.translated_text, element.break_marks)):
                found[f"{number}.{index}"] = element
    return found


def _chunks(items: Dict[str, TextElement]) -> List[Dict[str, TextElement]]:
    """대사를 요청 하나에 실을 만큼씩 고르게 나눈다."""
    keys = list(items)
    count = math.ceil(len(keys) / LINES_PER_REQUEST)
    size = math.ceil(len(keys) / count) if count else 0
    return [{key: items[key] for key in keys[start:start + size]} for start in range(0, len(keys), size or 1)]


def _ask(session_factory: Callable, chunk: Dict[str, TextElement], should_stop: Callable[[], bool]):
    """묶음 하나의 표시를 받는다 — ({id: 표시를 넣은 글}, 요청 기록). 멈춰 달라고 했으면 보내지 않는다."""
    if should_stop():
        return {}, {"status": "stopped", "seconds": 0.0}
    session = session_factory()
    session.key = "끊어 읽기 표시"
    try:
        return translator.request_break_marks(session, {key: element.translated_text for key, element in chunk.items()})
    finally:
        session.close()


def mark_book(pages: List[PageData], json_path: str, session_factory: Callable, size: int,
              callback: Optional[Callable] = None, should_stop: Optional[Callable[[], bool]] = None) -> dict:
    """책의 번역문에 끊어 읽기 표시를 받아 대사(break_marks)에 적고 대사집(json_path)에 쓴다.

    돌려주는 것: {asked 물은 대사 수, answered 답을 받은 대사 수, marked 그 가운데 끊을 자리가 있는 대사 수}.
    요청은 동시에 size개까지 돈다. 번역 CLI를 쓸 수 없는 실패는 그때까지 받은 표시를 쓴 뒤 그대로 올린다.
    """
    callback = callback or (lambda event: None)
    should_stop = should_stop or (lambda: False)
    items = lines_to_mark(pages)
    chunks = _chunks(items)
    result = {"asked": len(items), "answered": 0, "marked": 0}
    if not chunks:
        return result

    def notify(done, message, level=EventLevel.INFO):
        callback(ProgressEvent(PipelinePhase.TRANSLATION, done, len(chunks), message, level=level,
                               extras={"break_lines": len(items), "requests_done": done, "requests_total": len(chunks)}))

    notify(0, f"대사 {len(items)}개의 끊어 읽을 자리를 묻는 중...")
    answered = []
    executor = ThreadPoolExecutor(max_workers=max(1, int(size)), thread_name_prefix="breaks")
    try:
        futures = {executor.submit(_ask, session_factory, chunk, should_stop): chunk for chunk in chunks}
        for done, future in enumerate(as_completed(futures), start=1):
            answers, info = future.result()
            chunk = futures[future]
            for key, marked in answers.items():
                chunk[key].break_marks = marked
                answered.append(chunk[key])
                result["marked"] += BREAK_MARK in marked
            logger.info("끊어 읽기 표시 %d/%d: 대사 %d개 중 %d개 받음 (%s, %.1f초)", done, len(chunks), len(chunk),
                        len(answers), info["status"], info["seconds"])
            notify(done, f"끊어 읽을 자리를 받았습니다 ({done}/{len(chunks)})")
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        if answered:
            save_translations(pages, answered, json_path, fields=("break_marks",))
    result["answered"] = len(answered)
    return result
