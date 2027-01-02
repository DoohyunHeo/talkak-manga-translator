"""배치가 어려운 말풍선의 미처리 후보를 모아 짧은 번역 대안을 받는다.

파이프라인은 ENABLE_FIT_TRANSLATION을 켠 번역 실행에서 이 단계를 호출한다.
식자 계획에서 기준 크기의 _SMALL_RATIO 미만으로 작아진 대사, 가로 배치의 어절 중간 끊김,
강조 대사의 크기 부족을 찾는다. 기준 크기는 원문 크기와 페이지 대사 기준 중 작은 값이다.

처리 이력에 없는 후보에 앞뒤 대사와 실제 글꼴로 잰 줄 용량을 붙여 짧은 대안을 묶어 요청한다.
대안을 다시 배치해 크기·줄바꿈 점수가 나아지는지 검사하고, 새 낱말이 들어온 적격 대안만
별도의 의미 확인 요청에 모은다. 확인할 대안이 없으면 추가 요청을 보내지 않는다.
대사마다 새 낱말이 없는 적격 대안 또는 확인에서 승인된 대안 중 점수가 가장 높은 것을 고르고, 고른 대안들을 함께 넣어
다시 식자해도 나은 것만 채택한다.

원래 번역·대안·채택 여부·확인 결과는 translation_fit.json에 남긴다. 이력의 열쇠는 '쪽 이름:대사 번호'다 (대사 번호는
번역 고치기 화면과 같은 b<순서> — 번역할 대사가 달라지거나 대사가 말풍선 밖 글로 옮겨져도 같은 대사를 가리킨다).
이 파일의 adopted·kept에 있는 대사는 다시 요청하지 않으며, 후속 실행에서 처리 이력에 없는 어려운 말풍선이 발견되면
그 후보들을 새로 요청한다.
"""
import json
import logging
import os
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from src import bubble_jobs, page_drawer, page_sizes, translator
from src.data_models import PageData
from src.reading_order import reading_order
from src.serialization import save_translations
from src.speech_weights import SPEECH_STYLE_STEPS
from src.text_fitting import count_determiner_breaks
from src.text_renderer import measure_text
from src.text_wrapping import count_midword_breaks
from src.utils import read_image_bgr, replace_file

logger = logging.getLogger(__name__)

FIT_FILE = "translation_fit.json"
_SMALL_RATIO = 0.8        # 원문 크기와 쪽 대사 기준 중 작은 값의 이 배 미만
_CONTEXT_LINES = 2        # 앞뒤로 붙이는 대사 수
_ADOPT_MARGIN = 0.1       # 대안 점수가 원래 점수보다 이 값 이상 높아야 채택 후보로 둔다
_ADOPT_GROWTH = 1.1       # 끊김을 줄이지 않는 대안은 글자가 이만큼 커져야 바꾼다 (작아지는 대안은 받지 않는다)


def _erased_look(page: PageData, original: np.ndarray) -> np.ndarray:
    """배치 시험용 사본만 지운다. 읽는 순서는 다시 읽지 않고 같은 원본에서 구한다."""
    image = original.copy()
    for bubble in page.speech_bubbles:
        x1, y1, x2, y2 = (int(v) for v in bubble.text_element.text_box[:4])
        image[max(0, y1):y2, max(0, x1):x2] = 255
    return image


def _layouts(page: PageData, image: np.ndarray):
    """(말풍선 번호 → 식자 검수까지 마친 계획, 식자한 쪽 자료) — 번호는 식자한 쪽 자료(글씨체 맞추기와 안팎 재분류가 끝난
    작업 사본)의 말풍선 번호다. 받은 쪽 자료는 그대로라, 대안을 바꿔 가며 몇 번을 불러도 같은 자료에서 시작한다."""
    _, report = page_drawer.render_page_text(image.copy(), page)
    return {er.index: er.plan_after for er in report.elements if er.kind == "bubble"}, report.page


def _drawn(typeset: PageData, element):
    """식자한 쪽 자료에서 받은 쪽 자료의 대사(element)를 그린 (말풍선 번호, 사본 대사) — 말풍선 대사로 그리지 않았으면
    (None, None)."""
    for index, bubble in enumerate(typeset.speech_bubbles):
        if typeset.copied_from.get(id(bubble.text_element)) is element:
            return index, bubble.text_element
    return None, None


def _drawn_text(element) -> str:
    """식자가 실제로 그리는 글 — 글꼴에 없는 부호와 일본어 조판 부호를 바꾼 글 (bubble_jobs.prepare_element). 계획의 글은
    이 글을 줄바꿈한 것이라, 끊긴 자리는 이 글과 견줘 센다."""
    return bubble_jobs.prepare_element(element, bubble_jobs.element_font_path(element)).translated_text or ""


def _desired_size(element, plan, dialogue_px) -> float:
    if bubble_jobs.is_emphasis(element, dialogue_px):
        return page_sizes.EMPHASIS_MIN * dialogue_px
    base = dialogue_px if element.font_size >= dialogue_px else element.font_size
    return max(float(plan.font_size), float(base))


def _hard_reasons(element, plan, dialogue_px) -> List[str]:
    reasons = []
    # 원문이 쪽 대사보다 작은 대사도 원문 크기에서 한참 작아졌으면
    if plan.font_size < _SMALL_RATIO * min(float(element.font_size), dialogue_px):
        reasons.append("작아짐")
    if not plan.vertical and count_midword_breaks(_drawn_text(element), plan.text):
        reasons.append("어절 끊김")
    if bubble_jobs.is_emphasis(element, dialogue_px) and plan.font_size < page_sizes.EMPHASIS_MIN * dialogue_px:
        reasons.append("강조 부족")
    return reasons


def _score(element, plan, desired) -> float:
    """크기(원하는 크기 대비, 1까지)에서 어절 끊김·관형사 끊김을 뺀 점수."""
    score = min(float(plan.font_size) / desired, 1.0)
    if not plan.vertical:
        text = _drawn_text(element)
        score -= 0.3 * count_midword_breaks(text, plan.text)
        score -= 0.15 * count_determiner_breaks(text, plan.text)
    return score


def _breaks(element, plan) -> int:
    """어절 끊김·관형사 끊김의 수."""
    if plan.vertical:
        return 0
    text = _drawn_text(element)
    return count_midword_breaks(text, plan.text) + count_determiner_breaks(text, plan.text)


def _room(job, size) -> Dict[str, int]:
    """그 크기로 이 말풍선에 들어가는 한 줄 최대 글자 수·최대 줄 수 (실제 글꼴로 잼)."""
    size = max(1, int(round(size)))
    advance = measure_text("가나다라마바사아자차", job.font_path, size, job.style)[0] / 10.0
    one = measure_text("가", job.font_path, size, job.style)[1]
    two = measure_text("가\n가", job.font_path, size, job.style)[1]
    per_line = max(2, int(job.target_width // max(advance, 1.0)))
    lines = max(1, 1 + int(max(0.0, job.target_height - one) // max(two - one, 1.0)))
    return {"max_chars_per_line": per_line, "max_lines": lines, "about_chars": per_line * lines}


def _context(page: PageData) -> Dict[int, tuple]:
    """말풍선 번호 → (앞 대사들, 뒤 대사들) — 읽는 순서."""
    order = [e for e in reading_order(page) if e.translated_text]
    where = {id(b.text_element): i for i, b in enumerate(page.speech_bubbles)}
    out = {}
    for pos, element in enumerate(order):
        if id(element) in where:
            before = [e.translated_text for e in order[max(0, pos - _CONTEXT_LINES):pos]]
            after = [e.translated_text for e in order[pos + 1:pos + 1 + _CONTEXT_LINES]]
            out[where[id(element)]] = (before, after)
    return out


def _read_record(path: str) -> dict:
    """처리 이력 — 없거나 읽을 수 없게 깨졌으면 빈 이력에서 시작한다."""
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except ValueError:
            logger.warning("짧은 번역 처리 이력이 깨져 새로 씁니다")
    return {"requested": 0, "adopted": {}, "kept": {}}


def _write_record(record: dict, path: str) -> None:
    """처리 이력을 임시 파일에 다 쓴 뒤 바꿔치기한다 — 쓰다가 꺼져도 앞선 이력이 깨지지 않는다."""
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    replace_file(path + ".tmp", path)


def forget_pages(output_dir: str, names) -> None:
    """번역이 바뀐 쪽들의 처리 이력을 지운다 — 새 번역도 다시 보게."""
    path = os.path.join(output_dir, FIT_FILE)
    if not names or not os.path.exists(path):
        return
    record = _read_record(path)
    for part in ("adopted", "kept", "answers"):
        record[part] = {key: value for key, value in record.get(part, {}).items() if key.rsplit(":", 1)[0] not in names}
    _write_record(record, path)


def shorten_hard_bubbles(book_pages: List[PageData], typeset_pages: List[PageData], output_dir: str, input_dir: str,
                         json_path: str, session_factory: Callable, dictionary=None,
                         before_save: Optional[Callable] = None) -> Optional[dict]:
    """처리 이력에 없는 어려운 말풍선의 짧은 대안을 받아 나아진 것만 번역에 넣는다. 새 후보가 없으면 None.

    typeset_pages는 글씨체까지 정한 식자용 쪽(대사는 book_pages와 같은 객체). 바꾼 번역은 json_path(대사집)에 저장한다 —
    저장하지 못하면 바꾼 번역을 되돌리고 그 오류를 올린다 (대사집에 없는 번역으로 식자하지 않는다).
    dictionary(원문 → 표기)는 요청에 붙이고, 사전 표기를 뺀 대안은 쓰지 않는다. before_save는 대사집에 저장하기 바로 전에 번역이
    바뀐 쪽 이름들로 부른다.
    """
    record_path = os.path.join(output_dir, FIT_FILE)
    record = _read_record(record_path)
    seen = set(record.get("adopted", {})) | set(record.get("kept", {}))
    candidates = []  # 후보마다: 쪽 번호·말풍선 번호(식자한 쪽 자료의)·이력 열쇠·요청 id·대사·이유·원하는 크기·원래 점수 등
    images = {}
    for page_number, page in enumerate(typeset_pages, start=1):
        if not bubble_jobs.page_dialogue_px(page) or not page.speech_bubbles:
            continue
        # 식자 중 안팎이 바뀔 수 있어 전체 대사의 원래 번호가 모두 확인될 때만 건너뛴다.
        if seen and all(id(e) in page.line_keys and f"{page.source_page}:{page.line_keys[id(e)]}" in seen
                        for e in page.text_elements()):
            continue
        original = cv2.cvtColor(read_image_bgr(os.path.join(input_dir, page.source_page)), cv2.COLOR_BGR2RGB)
        image = _erased_look(page, original)
        plans, typeset = _layouts(page, image)
        # 기준 크기·줄 용량·앞뒤 대사는 식자한 쪽 자료에서 잰다 — 말풍선 번호가 계획의 번호와 같고 글씨체도 그린 그대로다.
        # 줄 용량을 잴 일감은 글씨체를 다시 맞추지 않고 만든다
        dialogue_px = bubble_jobs.page_dialogue_px(typeset)
        if not dialogue_px:
            continue
        gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        jobs = {job.index: job
                for job in bubble_jobs.plan_speech_bubbles(typeset, gray, skip_steps=SPEECH_STYLE_STEPS)}
        context = None
        for index, plan in plans.items():
            drawn = typeset.speech_bubbles[index].text_element  # 맞춘 글씨체를 가진 사본 — 어려운 까닭은 이것으로 본다
            element = typeset.copied_from[id(drawn)]            # 번역을 바꿔 넣을 대사
            line = typeset.line_keys[id(drawn)]
            key = f"{page.source_page}:{line}"
            if (not element.translated_text or element.keeps_breaks or index not in jobs or key in seen
                    or element.text_edited):  # 사람이 적은 번역은 줄이지 않는다
                continue
            reasons = _hard_reasons(drawn, plan, dialogue_px)
            if not reasons:
                continue
            if context is None:
                typeset.image_rgb = original
                context = _context(typeset)
                typeset.image_rgb = None
                images[page_number] = image  # 대안을 다시 배치할 쪽만 유지
            desired = _desired_size(drawn, plan, dialogue_px)
            before, after = context.get(index, ([], []))
            candidates.append(dict(page=page_number, index=index, key=key, line=line, id=f"{page_number}.{index}",
                                   element=element, reasons=reasons, desired=desired,
                                   score=_score(drawn, plan, desired), size=int(plan.font_size),
                                   breaks=_breaks(drawn, plan),
                                   before=before, after=after, room=_room(jobs[index], desired)))
    if not candidates:
        if not os.path.exists(record_path):
            _write_record(record, record_path)
        return None
    items = [dict(id=c["id"], element=c["element"], before=c["before"], after=c["after"], **c["room"])
             for c in candidates]
    session = session_factory()
    session.key = "짧은 번역"
    try:
        answers, info = translator.request_shorter(session, items, dictionary)
    finally:
        session.close()
    record["requested"] = record.get("requested", 0) + len(items)
    record.setdefault("answers", {}).update({c["key"]: answers[c["id"]] for c in candidates if c["id"] in answers})
    record.setdefault("requests", []).append(dict(kind="짧은 번역", items=len(items), **info))
    _evaluate(typeset_pages, candidates, answers, images, dictionary)
    verdicts, info = _confirm(candidates, session_factory)
    if info is not None:
        record["requests"].append(dict(kind="짧은 번역 확인", items=len(verdicts), **info))
    _choose(candidates, verdicts)
    _settle(typeset_pages, candidates, images)
    _note(typeset_pages, candidates, record)
    adopted = [c for c in candidates if c.get("best")]
    if adopted:
        try:
            if before_save is not None:
                before_save({typeset_pages[c["page"] - 1].source_page for c in adopted})
            save_translations(book_pages, [c["element"] for c in adopted], json_path)
        except Exception:
            for c in adopted:
                c["element"].translated_text = c["original"]
            raise
    _write_record(record, record_path)
    logger.info("말풍선에 맞춘 짧은 번역: 어려운 말풍선 %d개 중 %d개를 바꿨습니다", len(candidates), len(adopted))
    return record


def _gain(c, drawn, plan):
    """대안을 넣어 식자한 결과(그린 대사 drawn과 계획 plan)가 원래보다 확실히 나은가 — (나은가, 점수). 글자가
    _ADOPT_GROWTH배 커졌거나 끊김이 줄면서 작아지지 않았고, 점수가 _ADOPT_MARGIN 넘게 올랐을 때 낫다."""
    score = _score(drawn, plan, c["desired"])
    better = (plan.font_size >= _ADOPT_GROWTH * c["size"]
              or (_breaks(drawn, plan) < c["breaks"] and plan.font_size >= c["size"]))
    return better and score >= c["score"] + _ADOPT_MARGIN, score


def _evaluate(pages, candidates, answers, images, dictionary):
    """대안마다 실제로 맞춰 보고 점수가 확실히 오른 대안을 c["qualified"]에 (점수, 번역, 크기, 새 낱말)로 모은다."""
    by_page: Dict[int, list] = {}
    for c in candidates:
        options = [t for t in answers.get(c["id"], []) if translator.acceptable_shorter(c["element"], t, dictionary)]
        c["options"], c["qualified"], c["original"] = options, [], c["element"].translated_text
        if options:
            by_page.setdefault(c["page"], []).append(c)
    for page_number, group in by_page.items():
        page = pages[page_number - 1]
        rounds = max(len(c["options"]) for c in group)
        for k in range(rounds):
            trial = [c for c in group if k < len(c["options"])]
            for c in trial:
                c["element"].translated_text = c["options"][k]
            try:
                plans, typeset = _layouts(page, images[page_number])
            finally:  # 맞춰 보다 실패해도 대안이 실제 번역으로 남지 않게
                for c in trial:
                    c["element"].translated_text = c["original"]
            for c in trial:
                index, drawn = _drawn(typeset, c["element"])
                plan = plans.get(index)
                if plan is None:
                    continue
                better, score = _gain(c, drawn, plan)
                if better:
                    c["qualified"].append((score, c["options"][k], int(plan.font_size),
                                           translator.new_words(c["original"], c["options"][k])))


def _confirm(candidates, session_factory):
    """새 낱말이 든 나은 대안만 모아 한 번 확인 — ({'요청 id/대안': 'ok'|'ng'|'timeout'|'failed'}, 요청 기록).

    확인할 대안이 없으면 요청하지 않는다 ({}, None).
    """
    items = []
    for c in candidates:
        for n, (_, text, _, words) in enumerate(c.get("qualified", [])):
            if words:
                items.append(dict(id=f"{c['id']}/{n}", element=c["element"], short=text))
    if not items:
        return {}, None
    for c in candidates:
        c["element"].translated_text = c["original"]  # 확인은 지금 번역과 견준다
    session = session_factory()
    session.key = "짧은 번역 확인"
    try:
        answers, info = translator.confirm_shorter(session, items)
    finally:
        session.close()
    if answers is None:
        return {item["id"]: info["status"] for item in items}, info
    return {key: "ok" if ok else "ng" for key, ok in answers.items()}, info


def _choose(candidates, verdicts):
    """대사마다 쓸 대안을 고른다 — 나은 대안 가운데 새 낱말이 없거나 확인이 OK인 것 중 점수가 가장 높은 것을 c["best"]에
    (점수, 번역, 크기)로, 없으면 None. 확인 결과는 c["checks"]에 남긴다."""
    for c in candidates:
        checks, usable = [], []
        for n, (score, text, size, words) in enumerate(c.get("qualified", [])):
            verdict = verdicts.get(f"{c['id']}/{n}") if words else None
            if words:
                checks.append(dict(text=text, new_words=words, verdict=verdict or "failed"))
            if not words or verdict == "ok":
                usable.append((score, text, size))
        c["checks"] = checks
        c["best"] = max(usable, key=lambda item: item[0]) if usable else None


def _settle(pages, candidates, images):
    """고른 대안들을 번역에 넣고, 그 조합으로 다시 식자해도 나은 것만 남긴다.

    대안은 같은 쪽의 k번째 대안끼리 함께 넣어 쟀지만(_evaluate) 고르기는 대사마다 한다 — 맞닿은 말풍선은 서로의 크기를
    따라가므로, 함께 쟀던 짝의 대안이 빠지면 쟀던 크기가 나오지 않을 수 있다. 쪽마다 고른 조합으로 다시 식자해 나아지지
    않은 대안을 원래 번역으로 되돌리고(c["dropped"]에 남긴다), 되돌린 것이 없을 때까지 되풀이한다. 남은 대안의 점수와
    크기는 마지막 조합에서 잰 값으로 고친다."""
    by_page: Dict[int, list] = {}
    for c in candidates:
        if c.get("best"):
            c["element"].translated_text = c["best"][1]
            by_page.setdefault(c["page"], []).append(c)
    for page_number, group in by_page.items():
        page = pages[page_number - 1]
        while group:
            plans, typeset = _layouts(page, images[page_number])
            kept = []
            for c in group:
                index, drawn = _drawn(typeset, c["element"])
                plan = plans.get(index)
                better, score = _gain(c, drawn, plan) if plan is not None else (False, 0.0)
                if better:
                    c["best"] = (score, c["best"][1], int(plan.font_size))
                    kept.append(c)
                else:
                    c["element"].translated_text, c["dropped"], c["best"] = c["original"], c["best"][1], None
            if len(kept) == len(group):
                break
            group = kept


def _note(pages, candidates, record):
    """대사마다 채택했는지 그대로 뒀는지를 처리 이력에 적는다 (열쇠는 '쪽 이름:대사 번호')."""
    for c in candidates:
        entry = dict(page=pages[c["page"] - 1].source_page, line=c["line"], original=c["element"].original_text,
                     translation=c["original"], reasons=c["reasons"], size=c["size"], options=c.get("options", []),
                     room=c["room"])
        if c.get("checks"):
            entry["checks"] = c["checks"]
        if c.get("dropped"):
            entry["dropped"] = c["dropped"]
        if c.get("best"):
            _, text, size = c["best"]
            record["adopted"][c["key"]] = dict(entry, adopted=text, new_size=size)
            logger.info(f"짧은 번역을 채택했습니다 ({c['size']}→{size}px)")
        else:
            record["kept"][c["key"]] = entry
