from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Dict, List, Optional

import numpy as np


class TranslationStatus(StrEnum):
    """대사 하나의 번역 상태"""
    PENDING = 'pending'        # 아직 요청 전
    TRANSLATED = 'translated'
    FAILED = 'failed'          # 응답에서 빠졌거나 요청이 실패함 — 다음 실행에서 이 대사만 다시 요청
    EXCLUDED = 'excluded'      # 번역할 수 없다는 답(깨진 글자 등) — 원문을 지우지 않고 둔다


@dataclass
class TextElement:
    """개별 텍스트 요소(말풍선 안 텍스트, 말풍선 밖 텍스트 등)의 정보를 담는 데이터 클래스"""
    text_box: List[int]
    original_text: str
    font_size: int
    font_style: str
    angle: int
    translated_text: Optional[str] = None
    font_char_ratio: Optional[float] = None
    stroke_per_em: Optional[float] = None                  # 크기·굵기 모델이 잰 획 두께 ÷ 글자 칸 — 책 단위 굵기 판정이 쓴다
    font_style_raw: Optional[str] = None                   # 모양 모델이 1위로 본 글씨 모양 (문턱 규칙 전, 책 단위 판정)
    font_style_reason: Optional[str] = None                # 최종 글씨체를 고른 이유
    font_style_scores: Optional[Dict[str, float]] = None   # 모양 모델이 본 상위 3개 글씨 모양 확률
    look: Optional[Dict] = None                            # 원문 글자 모양 실측 — 지우기 때마다 다시 잰다 (font_attributes)
    furigana: Optional[List[str]] = None                   # 후리가나 '본문(읽기)' 목록 — 번역 요청에 인명 읽기로 싣는다
    # 줄바꿈 다듬기로 받은 글 — 번역문의 띄어쓰기 가운데 끊어 읽기 좋은 자리를 표시(|)로 바꾼 것 (끊을 자리가 없으면
    # 번역문 그대로). 표시를 띄어쓰기로 되돌린 글이 translated_text와 같을 때만 식자가 쓴다 (번역문을 고치면 저절로 안 쓴다)
    break_marks: Optional[str] = None
    # 번역 고치기에서 사용자가 정한 글꼴 파일 이름(글꼴 폴더 안)과 글자 크기(px) — 비면 글씨체·원문 크기로 정한다
    font_choice: Optional[str] = None
    size_choice: Optional[int] = None
    # 번역 고치기에서 사용자가 정한 글씨체 칸·기울여 쓰기(켬 True·끔 False)·회전 각도(°, 렌더러 규약) — 비면 책 단위 판정·
    # 뾰족한 말풍선 규칙·원문에서 잰 기울기를 따른다
    style_choice: Optional[str] = None
    slant_choice: Optional[bool] = None
    angle_choice: Optional[float] = None
    detection_score: Optional[float] = None                # 글자 탐지 점수 — 합친 대사는 가장 높은 점수
    # 같은 자리를 말풍선 밖 글자로 읽은 탐지 점수 — 탐지기가 말풍선 밖 글자 쪽을 훨씬 높게 봤지만 말풍선 대사로 남긴 글에만
    # 있다 (page_structure.drop_outvoted_texts). 식자가 이 글의 굵기와 크기를 말풍선 밖 글처럼 다룬다
    outside_score: Optional[float] = None
    translation_status: TranslationStatus = TranslationStatus.PENDING
    # 말풍선 안쪽 모양 (text_fitting.BubbleRoom) — 식자 때 지운 쪽에서 재어 붙이고 대사집에는 쓰지 않는다
    room: Optional[object] = field(default=None, compare=False, repr=False)
    # ── 실행 중 값 ── 책 단위 판정(font_relative.apply_book_styles)이 식자 전에 붙이고 식자가 읽는다. 대사집에는 쓰지 않고
    # 읽지도 않는다. 생성자 인자가 아니라서(init=False) dataclasses.replace로 만든 사본에는 따라가지 않는다 — 대사의 사본은
    # copy_with로 만든다
    stroke_weight: Optional[float] = field(default=None, init=False, compare=False, repr=False)  # 원문 획 굵기 (짧은 조각은 없음)
    boldness: Optional[float] = field(default=None, init=False, compare=False, repr=False)       # 보통 대사에 견준 굵기
    stem_ratio: Optional[float] = field(default=None, init=False, compare=False, repr=False)     # 세로획 배율
    stroke_score: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 세로획 배율을 섞지 않은 굵기 점수
    weight_score: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 말풍선 밖 글의 굵기 점수
    visible_size: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 원문 글자 폭으로 잰 보이는 크기
    judged_size: Optional[float] = field(default=None, init=False, compare=False, repr=False)    # 식자용으로 맞추기 전의 판정 크기
    drawn_cap: Optional[int] = field(default=None, init=False, compare=False, repr=False)        # 그릴 수 있는 가장 큰 크기
    style_inverted: bool = field(default=False, init=False, compare=False, repr=False)           # 어두운 바탕을 뒤집어 잰 흰 글자
    stroke_gain: Optional[float] = field(default=None, init=False, compare=False, repr=False)    # 손글씨·장식 글씨의 획을 키울 몫 (0~1)
    # 글자 읽기(extractor)가 붙이고 쪽 구조화(page_structure)가 읽는다 — 두 판독이 달라 다시 읽었는데 그 판독의 확신이 낮다
    unsure_reading: bool = field(default=False, init=False, compare=False, repr=False)
    # 말풍선 밖 크기를 맞추기 전의 측정값. 옛 대사집에 없으면 저장된 크기를 그대로 쓴다.
    freeform_raw_size: Optional[int] = None

    @property
    def needs_translation(self) -> bool:
        return self.translation_status in (TranslationStatus.PENDING, TranslationStatus.FAILED)

    def copy_with(self, **changes) -> "TextElement":
        """필드 몇 개를 바꾼 사본 — 실행 중 값도 이어받는다."""
        made = replace(self, **changes)
        for f in fields(self):
            if not f.init:
                setattr(made, f.name, getattr(self, f.name))
        return made

    @classmethod
    def from_dict(cls, d: dict) -> "TextElement":
        # 저장할 때와 같은 dataclass 필드 목록을 기준으로 값을 복원한다 (실행 중 값은 뺀다).
        # 필드에 없는 키는 버린다 (그런 키가 든 대사집도 그대로 읽힌다).
        kwargs = {f.name: d[f.name] for f in fields(cls) if f.init and f.name in d}
        # 상태가 없으면 아직 요청 전(PENDING)
        kwargs["translation_status"] = TranslationStatus(d.get("translation_status", TranslationStatus.PENDING.value))
        return cls(**kwargs)


@dataclass
class SpeechBubble:
    """말풍선과 그 안의 텍스트 요소 정보를 담는 데이터 클래스"""
    bubble_box: List[int]
    text_element: TextElement

    @classmethod
    def from_dict(cls, d: dict) -> "SpeechBubble":
        # 필드에 없는 키는 버린다 (그런 키가 든 대사집도 그대로 읽힌다)
        kwargs = {f.name: d[f.name] for f in fields(cls) if f.name in d}
        kwargs["text_element"] = TextElement.from_dict(d["text_element"])
        return cls(**kwargs)


@dataclass
class PageData:
    """페이지 한 장의 모든 정보를 담는 데이터 클래스"""
    source_page: str
    image_rgb: Optional[np.ndarray] = None
    speech_bubbles: List[SpeechBubble] = field(default_factory=list)
    freeform_texts: List[TextElement] = field(default_factory=list)
    # ── 실행 중 값 (대사집에 쓰지 않는다) ──
    # 책 전체 말풍선 대사의 식자 기준 크기 — 말풍선이 적은 쪽의 대사 크기 기준 (font_relative.apply_book_styles가 붙인다)
    book_dialogue_px: Optional[float] = field(default=None, init=False, compare=False, repr=False)
    # 식자용 사본만: {대사 객체 id: 원래 쪽에서의 번호 b<순서>·f<순서>} (typeset_view)
    line_keys: Dict[int, str] = field(default_factory=dict, init=False, compare=False, repr=False)
    # 지우기용 크기와 분리한 식자 보정값: 원래 객체 id → (크기, 글자 비율, 보이는 크기)
    draw_sizes: Dict[int, tuple[int, Optional[float], Optional[float]]] = field(
        default_factory=dict, init=False, compare=False, repr=False)
    # 식자용 사본만: 원문 그대로 둘 글자 상자들 — 지우지 않는다 (pipeline이 붙인다)
    untouched_boxes: List[List[float]] = field(default_factory=list, init=False, compare=False, repr=False)
    # 식자 작업 사본만: {사본 대사 객체 id: 받은 쪽 자료의 대사} (working_copy)
    copied_from: Dict[int, TextElement] = field(default_factory=dict, init=False, compare=False, repr=False)

    @classmethod
    def from_dict(cls, d: dict) -> "PageData":
        kwargs = {f.name: d[f.name] for f in fields(cls) if f.init and f.name in d}
        kwargs["image_rgb"] = None
        kwargs["speech_bubbles"] = [SpeechBubble.from_dict(sb) for sb in d.get("speech_bubbles", [])]
        kwargs["freeform_texts"] = [TextElement.from_dict(ft) for ft in d.get("freeform_texts", [])]
        return cls(**kwargs)

    def text_elements(self) -> List[TextElement]:
        return [bubble.text_element for bubble in self.speech_bubbles] + list(self.freeform_texts)

    @property
    def is_translated(self) -> bool:
        """모든 대사가 번역됐거나 번역 제외로 정해졌는지 (실패·대기가 남으면 False)."""
        return not any(element.needs_translation for element in self.text_elements())

    def typeset_view(self) -> "PageData":
        """번역된 대사만 남긴 사본 — 지우기·식자는 이것만 다룬다 (제외된 대사는 원문 유지).

        사본의 line_keys는 {대사 객체 id: 이 쪽에서의 번호}다 — 말풍선 b<순서>·말풍선 밖 f<순서>(번역 고치기 화면과 같은
        번호)로, 사본에서 순서가 당겨진 대사도 원래 번호로 가리킨다 (대사집에는 쓰지 않는다)."""
        done = TranslationStatus.TRANSLATED
        view = PageData(
            source_page=self.source_page,
            image_rgb=self.image_rgb,
            speech_bubbles=[b for b in self.speech_bubbles if b.text_element.translation_status == done],
            freeform_texts=[t for t in self.freeform_texts if t.translation_status == done],
        )
        view.line_keys = {id(b.text_element): f"b{i}" for i, b in enumerate(self.speech_bubbles)}
        view.line_keys.update({id(t): f"f{i}" for i, t in enumerate(self.freeform_texts)})
        return view

    def working_copy(self) -> "PageData":
        """식자가 고쳐 써도 되는 사본 — 두 목록과 대사 객체가 모두 새것이라, 식자가 글씨체를 맞추거나 대사를 말풍선 밖 글로
        옮겨도 이 쪽 자료에는 남지 않는다 (같은 쪽을 다시 식자해도 처음과 같은 자료에서 시작한다).

        대사의 실행 중 값과 쪽의 실행 중 값은 이어받고, line_keys는 사본 대사의 id로 다시 건다 (번호가 걸리지 않은 대사는
        이 쪽 자료에서의 순서로 — 사본에서 목록을 옮겨도 원래 번호로 가리키게). copied_from으로 사본 대사에서 이 쪽 자료의
        대사를 찾는다."""
        copies = {id(element): element.copy_with() for element in self.text_elements()}
        for key, (size, ratio, visible) in self.draw_sizes.items():
            if key in copies:
                copies[key].font_size, copies[key].font_char_ratio, copies[key].visible_size = size, ratio, visible
        work = PageData(
            source_page=self.source_page,
            image_rgb=self.image_rgb,
            speech_bubbles=[replace(b, text_element=copies[id(b.text_element)]) for b in self.speech_bubbles],
            freeform_texts=[copies[id(t)] for t in self.freeform_texts],
        )
        work.book_dialogue_px = self.book_dialogue_px
        work.untouched_boxes = self.untouched_boxes
        numbers = {id(b.text_element): f"b{i}" for i, b in enumerate(self.speech_bubbles)}
        numbers.update({id(t): f"f{i}" for i, t in enumerate(self.freeform_texts)})
        work.line_keys = {id(copy): self.line_keys.get(key, numbers[key]) for key, copy in copies.items()}
        work.copied_from = {id(copies[id(element)]): element for element in self.text_elements()}
        return work
