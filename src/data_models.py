from copy import copy
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from itertools import count
import math
from numbers import Real
from typing import Dict, List, Optional

import numpy as np

from src.utils import nfkc_without_whitespace


class TranslationStatus(StrEnum):
    """대사 하나의 번역 상태"""
    PENDING = 'pending'        # 아직 요청 전
    TRANSLATED = 'translated'
    FAILED = 'failed'          # 응답에서 빠졌거나 요청이 실패함 — 다음 실행에서 이 대사만 다시 요청
    EXCLUDED = 'excluded'      # 번역할 수 없다는 답(깨진 글자 등) — 원문을 지우지 않고 둔다


# 번역 고치기에서 정하는 글자 모양 — 번역문과 줄 나누기는 빼고
LOOK_CHOICES = ("font_choice", "size_choice", "style_choice", "slant_choice", "angle_choice", "weight_choice", "offset_choice",
                "direction_choice", "width_choice", "color_choice", "rim_choice")

HORIZONTAL, VERTICAL = "horizontal", "vertical"  # direction_choice의 값
NO_RIM = "none"  # rim_choice의 값 — 테두리를 두르지 않는다
AUTO_WEIGHT = "auto"  # weight_choice의 값 — 글씨체만 대사로 정하고(style_choice는 standard) 굵기는 원문 굵기를 따른다


def _is_row(row) -> bool:
    """원문 한 줄의 기록(TextElement.read_rows)이 갖춰졌는가 — 빠지거나 모양이 다른 값이 있으면 쓰지 않는다."""
    def numbers(*values):
        return all(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) for value in values)

    return (isinstance(row, dict) and isinstance(row.get("text"), str) and isinstance(row.get("box"), (list, tuple))
            and len(row["box"]) == 4 and numbers(*row["box"], row.get("height"), row.get("slope")) and row["height"] > 0)


def letters_of(text: str) -> str:
    """글자(문자·숫자·장음)만 남긴 비교용 글 — 부호와 띄어쓰기는 뺀다."""
    return "".join(ch for ch in nfkc_without_whitespace(text) if ch.isalnum() or ch == "ー")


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
    # 가로로 여러 줄을 쓴 말풍선 밖 글의 줄들 — 줄마다 {"text": 원문, "box": 쪽 좌표 상자, "height": 글자 높이, "slope": 기울기}
    # (apart_texts.measure_rows). 이은 글자가 original_text와 같을 때만 쓴다 (source_rows)
    read_rows: Optional[List[Dict]] = None
    # 줄마다 따로인 글이면 번역문을 줄마다 나눈 글 — read_rows와 같은 수이고 앞줄에 이어지는 줄은 빈 글. 나뉘지 않는 글이면 None
    row_texts: Optional[List[str]] = None
    # 번역 고치기에서 사용자가 정한 글꼴 파일 이름(글꼴 폴더 안)과 글자 크기(px) — 비면 글씨체·원문 크기로 정한다
    font_choice: Optional[str] = None
    size_choice: Optional[int] = None
    # 번역 고치기에서 사용자가 정한 글씨체 칸·기울여 쓰기(켬 True·끔 False)·회전 각도(°, 렌더러 규약) — 비면 책 단위 판정·
    # 뾰족한 말풍선 규칙·원문에서 잰 기울기를 따른다
    style_choice: Optional[str] = None
    slant_choice: Optional[bool] = None
    angle_choice: Optional[float] = None
    # 번역 고치기에서 사용자가 줄을 나눠 적은 글인가 — 참이면 번역문의 줄바꿈 그대로 식자한다 (자동 줄바꿈 없이 크기만 맞춘다)
    breaks_choice: Optional[bool] = None
    # 번역 고치기에서 사용자가 정한 굵기(standard·semibold·shouting) — 글씨체까지 대사로 정했으면 여기가 아니라 style_choice에
    # 담고, 글씨체만 대사로 정했으면 AUTO_WEIGHT를 담는다. 비면 원문에서 잰 굵기를 따른다
    weight_choice: Optional[str] = None
    # 번역 고치기에서 사용자가 글을 옮긴 만큼(쪽 화소, 가로·세로) — 식자가 정한 자리에서 그만큼 옮겨 그린다
    offset_choice: Optional[List[int]] = None
    # 번역 고치기에서 사용자가 정한 쓰는 방향(HORIZONTAL·VERTICAL)과 가로로 쓸 때의 글 상자 폭(쪽 화소) — 비면 식자가 정한다
    direction_choice: Optional[str] = None
    width_choice: Optional[int] = None
    # 번역 고치기에서 사용자가 정한 글자색과 테두리색("#rrggbb", 테두리는 NO_RIM이면 없앤다) — 비면 원문 글자 모양을 따른다
    color_choice: Optional[str] = None
    rim_choice: Optional[str] = None
    # 사용자가 번역문을 고치기 전의 자동 번역문 — 고친 적이 없으면 None, 번역이 없던 글에 번역을 적었으면 빈 글
    auto_text: Optional[str] = None
    detection_score: Optional[float] = None                # 글자 탐지 점수 — 합친 대사는 가장 높은 점수
    # 같은 자리를 말풍선 밖 글자로 읽은 탐지 점수 — 탐지기가 말풍선 밖 글자 쪽을 훨씬 높게 봤지만 말풍선 대사로 남긴 글에만
    # 있다 (page_structure.drop_outvoted_texts). 식자가 이 글의 굵기와 크기를 말풍선 밖 글처럼 다룬다
    outside_score: Optional[float] = None
    translation_status: TranslationStatus = TranslationStatus.PENDING
    # 말풍선 안쪽 모양 (text_fitting.BubbleRoom) — 식자 때 지운 쪽에서 재어 붙이고 대사집에는 쓰지 않는다
    room: Optional[object] = field(default=None, compare=False, repr=False)
    ruled_box: Optional[List[int]] = field(default=None, init=False, compare=False, repr=False)  # 지울 때 잰 두 판선 사이 식자 영역
    # ── 실행 중 값 ── 책 단위 판정(font_relative.apply_book_styles)이 식자 전에 붙이고 식자가 읽는다. 대사집에는 쓰지 않고
    # 읽지도 않는다. 생성자 인자가 아니라서(init=False) dataclasses.replace로 만든 사본에는 따라가지 않는다 — 대사의 사본은
    # copy_with로 만든다
    stroke_weight: Optional[float] = field(default=None, init=False, compare=False, repr=False)  # 원문 획 굵기 (짧은 조각은 없음)
    boldness: Optional[float] = field(default=None, init=False, compare=False, repr=False)       # 보통 대사에 견준 굵기
    stem_ratio: Optional[float] = field(default=None, init=False, compare=False, repr=False)     # 세로획 배율
    stroke_score: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 세로획 배율을 섞지 않은 굵기 점수
    weight_score: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 말풍선 밖 글의 굵기 점수
    stem_tier: Optional[str] = field(default=None, init=False, compare=False, repr=False)        # 말풍선 밖 글의 세로획까지 본 굵은 글씨체
    plain_style: Optional[str] = field(default=None, init=False, compare=False, repr=False)      # 세로획까지 보아 굵게 올리기 전의 글씨체
    visible_size: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 원문 글자 폭으로 잰 보이는 크기
    visible_body: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # 보이는 크기를 낸 글꼴의 한글 높이 비
    judged_size: Optional[float] = field(default=None, init=False, compare=False, repr=False)    # 식자용으로 맞추기 전의 판정 크기
    unpressed_size: Optional[float] = field(default=None, init=False, compare=False, repr=False)  # 책 보정 전 크기
    source_glyph_px: Optional[float] = field(default=None, init=False, compare=False, repr=False)  # 원문 글자 폭
    outlier_glyph: Optional[float] = field(default=None, init=False, compare=False, repr=False)  # 식자 뒤 원고와 대조할 폭
    drawn_cap: Optional[int] = field(default=None, init=False, compare=False, repr=False)        # 그릴 수 있는 가장 큰 크기
    speech_style: Optional[str] = field(default=None, init=False, compare=False, repr=False)     # 대사로 쓸 때 원문 굵기에 맞는 글씨체 칸
    style_inverted: bool = field(default=False, init=False, compare=False, repr=False)           # 어두운 바탕을 뒤집어 잰 흰 글자
    ink_scores: Optional[tuple] = field(default=None, init=False, compare=False, repr=False)     # 글씨 모양 모델이 본 원고 글자색의 확률 (검정, 흰색, 유채색)
    stroke_gain: Optional[float] = field(default=None, init=False, compare=False, repr=False)    # 손글씨·장식 글씨의 획을 키울 몫 (0~1)
    auto_style: Optional[str] = field(default=None, init=False, compare=False, repr=False)       # style_choice로 바꾸기 전의 글씨체
    source_angle: Optional[float] = field(default=None, init=False, compare=False, repr=False)   # angle_choice로 바꾸기 전의 기울기
    # 줄마다 나눈 번역의 조각이 맞춰 쓸 (쪽, x, y) — 원문 줄의 왼쪽 끝·가운데·오른쪽 끝과 글자 높이의 가운데 (freeform_rows)
    row_seat: Optional[tuple] = field(default=None, init=False, compare=False, repr=False)
    # 글자 읽기(extractor)가 붙이고 쪽 구조화(page_structure)가 읽는다 — 두 판독이 달라 다시 읽었는데 그 판독의 확신이 낮다
    unsure_reading: bool = field(default=False, init=False, compare=False, repr=False)
    # 글자 읽기가 붙이고 번역할 대사 모으기(translator.prepare_items)가 읽는다 — 부호 없는 가나 한 글자인데 탐지 점수도 확신도 낮다
    faint_kana: bool = field(default=False, init=False, compare=False, repr=False)
    # 말풍선 밖 크기를 맞추기 전의 측정값. 옛 대사집에 없으면 저장된 크기를 그대로 쓴다.
    freeform_raw_size: Optional[int] = None
    # 검증을 마친 여러 역할 분리에서 본문이 아닌 보조 머리말은 본문 크기의 근거로 쓰지 않는다.
    split_size_aux: bool = False
    # 분리한 본문만 줄 간격을 조정할 수 있도록 표시한다.
    split_size_body: bool = False
    # 한 줄에서 갈라 낸 조각이면 그 줄 전체의 상자 (apart_texts) — 크기는 줄 전체에서, 글씨체·굵기는 조각마다 재고, 식자는
    # 같은 줄의 조각을 한 높이에, 저마다 제 상자 왼쪽 끝에서 시작해 쓴다
    line_box: Optional[List[float]] = None
    line_ink: Optional[float] = None
    # 조각을 쓸 글자 가운데 높이(쪽 좌표)와, 같은 줄의 가장 큰 조각에 견준 글자 크기 비 (작은 글씨로 쓴 조각만 1보다 작다)
    line_mid: Optional[float] = None
    bounded_piece: bool = False
    # 영문을 보존하고 남긴 글의 분리 전 글꼴 판정 위치
    style_source_box: Optional[List[float]] = None
    piece_scale: Optional[float] = None
    # 글 찾기가 놓쳐 번역 고치기에서 사용자가 자리와 번역을 직접 넣은 글 — 읽은 원문이 없다 (original_text는 빈 글)
    user_added: bool = False
    # 번역 고치기에서 번역 없이 글자만 지우기로 한 글이면 그 전의 번역(없었으면 빈 글), 아니면 None — translation_status는 EXCLUDED라
    # 번역도 식자도 하지 않고, 지우기만 한다
    erased_text: Optional[str] = None

    @property
    def erase_only(self) -> bool:
        return self.erased_text is not None

    @property
    def needs_translation(self) -> bool:
        return self.translation_status in (TranslationStatus.PENDING, TranslationStatus.FAILED)

    @property
    def is_row_piece(self) -> bool:
        """줄마다 나눈 번역의 조각인가 (freeform_rows.split_translated_rows) — 자리와 기울기는 원문 줄에서 이미 정했다."""
        return len(self.row_texts or ()) == 1

    @property
    def source_rows(self) -> List[Dict]:
        """원문의 줄들 — 재지 않았거나, 갖춰지지 않은 기록이 섞였거나, 잰 뒤에 원문이 바뀌었으면 빈 목록."""
        rows = self.read_rows
        if not isinstance(rows, (list, tuple)) or len(rows) < 2 or not all(map(_is_row, rows)):
            return []
        return rows if letters_of("".join(row["text"] for row in rows)) == letters_of(self.original_text) else []

    @property
    def keeps_breaks(self) -> bool:
        """사용자가 나눈 줄을 그대로 지켜야 하는 글인가."""
        return bool(self.breaks_choice) and "\n" in (self.translated_text or "").strip()

    @property
    def look_chosen(self) -> bool:
        """번역 고치기에서 글자 모양을 하나라도 정한 글인가."""
        return any(getattr(self, name) is not None for name in LOOK_CHOICES)

    @property
    def layout_chosen(self) -> bool:
        """번역 고치기에서 쓰는 방향이나 글 상자 폭을 정한 글인가."""
        return self.direction_choice is not None or self.width_choice is not None

    @property
    def text_edited(self) -> bool:
        """번역문을 사람이 적은 글인가 — 직접 넣었거나 자동 번역문을 고친 글. 글자 모양만 정한 글은 아니다."""
        return self.user_added or self.auto_text is not None

    @property
    def user_edited(self) -> bool:
        """번역 고치기에서 직접 넣었거나 번역문·줄 나누기·글자 모양을 하나라도 고친 글인가."""
        return self.text_edited or self.look_chosen or self.breaks_choice is not None

    @property
    def user_emptied(self) -> bool:
        """번역 고치기에서 자동 번역문을 비워 원문을 그대로 두기로 한 글인가."""
        return self.translation_status == TranslationStatus.EXCLUDED and self.auto_text is not None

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
    # 판독 때 따로 떼어 원문으로 둔 번호 칸. 다시 지울 때도 필요하므로 쪽과 함께 저장한다.
    label_boxes: List[List[float]] = field(default_factory=list)
    # 반전 번호판은 테와 바탕까지 원래 화소를 유지한다.
    panel_boxes: List[List[float]] = field(default_factory=list)
    protected_polygons: List[List[List[int]]] = field(default_factory=list)
    # ── 실행 중 값 (대사집에 쓰지 않는다) ──
    # 대사집을 읽을 때 겹친 글이라 목록에서 뺀 항목 [(목록 이름, 대사집에서의 순서, 항목)] — 저장할 때 제자리에 다시 쓴다
    set_aside: List[tuple] = field(default_factory=list, init=False, compare=False, repr=False)
    # 책 전체 말풍선 대사의 식자 기준 크기 — 말풍선이 적은 쪽의 대사 크기 기준 (font_relative.apply_book_styles가 붙인다)
    book_dialogue_px: Optional[float] = field(default=None, init=False, compare=False, repr=False)
    # 같은 칸에서 글씨체와 굵기를 맞춘 말풍선 번호들
    speech_size_groups: List[List[int]] = field(default_factory=list, init=False, compare=False, repr=False)
    # 식자용 사본만: {대사 객체 id: 원래 쪽에서의 번호 b<순서>·f<순서>} (typeset_view)
    line_keys: Dict[int, str] = field(default_factory=dict, init=False, compare=False, repr=False)
    # 지우기용 크기와 분리한 식자 보정값: 원래 객체 id → (크기, 글자 비율, 보이는 크기). 크기를 정한 글의 값은 그 정한 크기를
    # 걷어 낸 사본(without_choices)만 쓴다
    draw_sizes: Dict[int, tuple[int, Optional[float], Optional[float]]] = field(
        default_factory=dict, init=False, compare=False, repr=False)
    # 식자용 사본만: 원문 그대로 둘 글자 상자들 — 지우지 않는다 (pipeline이 붙인다)
    untouched_boxes: List[List[float]] = field(default_factory=list, init=False, compare=False, repr=False)
    # 지우기 때만 확인한 원키와 원축의 반열림 상자. 대사집에는 쓰지 않는다.
    erase_guard_holds: tuple = field(default=(), init=False, compare=False, repr=False)
    # 식자용 사본만: 식자하지 않고 지우기만 할 (말풍선들, 말풍선 밖 글들, {대사 객체 id: 번호}) (typeset_view)
    erase_only: tuple = field(default=((), (), ()), init=False, compare=False, repr=False)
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

    @property
    def translation_print(self) -> tuple:
        """대사들의 (번역, 번역할지) — 이미 쓴 쪽의 대사가 그 뒤에 바뀌었는지 견준다."""
        return tuple((element.translated_text, element.translation_status) for element in self.text_elements())

    def numbered(self, name: str) -> List[tuple]:
        """목록(speech_bubbles·freeform_texts)의 [(대사집에서의 순서, 항목)] — 읽을 때 뺀 항목(set_aside)의 순서는 건너뛰어,
        겹친 글이 빠지거나 되살아나도 다른 글의 번호가 바뀌지 않는다."""
        gone = {at for kind, at, _ in self.set_aside if kind == name}
        return list(zip((at for at in count() if at not in gone), getattr(self, name)))

    def typeset_view(self) -> "PageData":
        """번역된 대사만 남긴 사본 — 지우기·식자는 이것만 다룬다 (제외된 대사는 원문 유지). 지우기만 할 글은 erase_only에 따로 둔다.

        사본의 line_keys는 {대사 객체 id: 이 쪽에서의 번호}다 — 말풍선 b<순서>·말풍선 밖 f<순서>(번역 고치기 화면과 같은
        번호)로, 사본에서 순서가 당겨진 대사도 원래 번호로 가리킨다 (대사집에는 쓰지 않는다)."""
        done = TranslationStatus.TRANSLATED
        view = PageData(
            source_page=self.source_page,
            image_rgb=self.image_rgb,
            label_boxes=self.label_boxes,
            panel_boxes=self.panel_boxes,
            protected_polygons=self.protected_polygons,
            speech_bubbles=[b for b in self.speech_bubbles if b.text_element.translation_status == done],
            freeform_texts=[t for t in self.freeform_texts if t.translation_status == done],
        )
        view.line_keys = {id(b.text_element): f"b{i}" for i, b in self.numbered("speech_bubbles")}
        view.line_keys.update({id(t): f"f{i}" for i, t in self.numbered("freeform_texts")})
        bubbles = [b for b in self.speech_bubbles if b.text_element.erase_only]
        texts = [t for t in self.freeform_texts if t.erase_only]
        view.erase_only = (bubbles, texts, {id(e): view.line_keys[id(e)] for e in [*(b.text_element for b in bubbles), *texts]})
        return view

    def erase_view(self) -> "PageData":
        """지우기가 볼 쪽 — 지우기만 할 글(erase_only)까지 넣은 사본. 그런 글이 없으면 이 쪽 그대로."""
        bubbles, texts, numbers = self.erase_only
        if not bubbles and not texts:
            return self
        view = copy(self)
        view.speech_bubbles = [*self.speech_bubbles, *bubbles]
        view.freeform_texts = [*self.freeform_texts, *texts]
        view.line_keys = {**self.line_keys, **numbers}
        return view

    def line_numbers(self) -> Dict[int, str]:
        """{대사 객체 id: 번호} — line_keys에 없는 대사는 이 쪽 자료에서의 순서로."""
        numbers = {id(b.text_element): f"b{i}" for i, b in self.numbered("speech_bubbles")}
        numbers.update({id(t): f"f{i}" for i, t in self.numbered("freeform_texts")})
        return {key: self.line_keys.get(key, number) for key, number in numbers.items()}

    def without_choices(self, kept: Optional[Dict[int, TextElement]] = None) -> "PageData":
        """번역 고치기에서 정한 글자 모양(LOOK_CHOICES)을 걷어 낸 식자용 사본. kept는 {대사 객체 id: 그 자리에 둘 대사} —
        정한 모양을 남길 글만 넣는다. 정한 것이 없는 대사는 같은 객체를 그대로 쓴다."""
        plain = {id(e): e if not e.look_chosen else e.copy_with(**dict.fromkeys(LOOK_CHOICES)) for e in self.text_elements()}
        plain.update(kept or {})
        view = PageData(
            source_page=self.source_page,
            image_rgb=self.image_rgb,
            speech_bubbles=[replace(b, text_element=plain[id(b.text_element)]) for b in self.speech_bubbles],
            freeform_texts=[plain[id(t)] for t in self.freeform_texts],
        )
        view.book_dialogue_px = self.book_dialogue_px
        view.label_boxes = self.label_boxes
        view.panel_boxes = self.panel_boxes
        view.protected_polygons = self.protected_polygons
        view.untouched_boxes = self.untouched_boxes
        view.erase_guard_holds = self.erase_guard_holds
        view.line_keys = {id(plain[key]): number for key, number in self.line_numbers().items()}
        view.draw_sizes = {id(plain[key]): sizes for key, sizes in self.draw_sizes.items() if key in plain}
        return view

    def omit_held_erase_owners(self) -> None:
        """식자 작업 사본에서만 지우지 않은 원키를 빼고 나머지 번호는 유지한다."""
        if not self.erase_guard_holds:
            return
        held = {key for key, _ in self.erase_guard_holds}
        boxes = list(self.untouched_boxes)
        seen = {tuple(box) for box in boxes}
        for _, box in self.erase_guard_holds:
            if box not in seen:
                boxes.append(list(box))
                seen.add(box)
        self.untouched_boxes = boxes
        self.freeform_texts = [text for text in self.freeform_texts if self.line_keys.get(id(text)) not in held]
        live = {id(text) for text in self.text_elements()}
        self.line_keys = {key: value for key, value in self.line_keys.items() if key in live}
        self.copied_from = {key: value for key, value in self.copied_from.items() if key in live}

    def working_copy(self) -> "PageData":
        """식자가 고쳐 써도 되는 사본 — 두 목록과 대사 객체가 모두 새것이라, 식자가 글씨체를 맞추거나 대사를 말풍선 밖 글로
        옮겨도 이 쪽 자료에는 남지 않는다 (같은 쪽을 다시 식자해도 처음과 같은 자료에서 시작한다).

        대사의 실행 중 값과 쪽의 실행 중 값은 이어받고, line_keys는 사본 대사의 id로 다시 건다 (번호가 걸리지 않은 대사는
        이 쪽 자료에서의 순서로 — 사본에서 목록을 옮겨도 원래 번호로 가리키게). copied_from으로 사본 대사에서 이 쪽 자료의
        대사를 찾는다."""
        copies = {id(element): element.copy_with() for element in self.text_elements()}
        for key, (size, ratio, visible) in self.draw_sizes.items():
            if key in copies and copies[key].size_choice is None:
                copies[key].font_size, copies[key].font_char_ratio, copies[key].visible_size = size, ratio, visible
        work = PageData(
            source_page=self.source_page,
            image_rgb=self.image_rgb,
            speech_bubbles=[replace(b, text_element=copies[id(b.text_element)]) for b in self.speech_bubbles],
            freeform_texts=[copies[id(t)] for t in self.freeform_texts],
        )
        work.book_dialogue_px = self.book_dialogue_px
        work.label_boxes = self.label_boxes
        work.panel_boxes = self.panel_boxes
        work.protected_polygons = self.protected_polygons
        work.untouched_boxes = self.untouched_boxes
        work.erase_guard_holds = self.erase_guard_holds
        numbers = self.line_numbers()
        work.line_keys = {id(copy): numbers[key] for key, copy in copies.items()}
        work.copied_from = {id(copies[id(element)]): element for element in self.text_elements()}
        return work
