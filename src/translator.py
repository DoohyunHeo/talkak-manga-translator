"""대사 번역을 요청하고 받은 번역을 다듬어 반영한다 — 번역 CLI를 찾고 실행하는 일은 src/translation_cli.py가 맡는다.

- 설정(TRANSLATION_BACKEND)에서 고른 CLI를 쓰고, auto면 설치된 것 중 agy → Claude Code → Codex 순으로 고른다
- 요청마다 새 대화로 보내고 여러 요청을 동시에 돌린다 — 대화를 이어 쓰면 앞 내용이 입력으로 다시 들어가
  요청마다 무거워진다. 사람이 넣은 사전(src/glossary.py)은 그 요청 원문에 나오는 항목만 붙인다
- 대사마다 그림 단서(src/look_cues.py — 말풍선 모양·바탕, 글씨 굵기와 크기)를 함께 실어 말의 세기와 종류를 가리게 한다
- 번역 다듬기를 켜면(POLISH_TRANSLATION) 묶음의 번역을 받은 바로 뒤 그 묶음을 한 번 더 읽혀 번역한 티가 나는 대사만
  고친다 (polish_items) — 실패하면 받은 번역을 그대로 쓴다
- 응답에서 빠진 대사는 한 번 더 요청하고, 그래도 없으면 '실패'로 남겨 다음 실행에서
  그 대사만 다시 요청한다 (대사를 지우지 않는다)
- 한 화를 다 번역하면 프로그램이 찾을 수 있는 틀림 의심(한두 글자 다르게 읽힌 이름, 칸에 잘린 말, 대명사 오독,
  되묻는 말이 된 외침, 번역문에 남은 일본 글자, 사전 표기를 따르지 않은 이름, 다른 대사의 후리가나가 읽기를 알려 준
  이름을 그 소리로 옮기지 않은 대사, 번역 묶음마다 다르게 옮긴 용어·호칭)이 있는 대사만 한 번 더 묻는다
  (의심 대사 확인) — 걸린 대사가 없으면 묻지 않고, 실패하면 받은 번역을 그대로 쓴다
- 받은 번역문은 원문 부호에 맞춘다 — 원문에 없는 감싼 따옴표·쌍점, 원문 끝 뜻 없는 로마자 조각,
  한자 후리가나를 옮긴 괄호 병기를 빼고, 第가 빠진 회차 제목은 '제○화'로 적는다. 끝 마침표·쉼표는
  기본적으로 유지하되 물결표 뒤 마침표·늘임표 뒤 쉼표 등의 정규화 규칙을 적용한다. 짧은 본용언 뒤에 띄어 쓴
  보조용언은 붙인다 (해 줘 → 해줘, phrase_rules.attach_auxiliaries)
- 확인이 원문에 없는 물음표를 붙이거나 대명사를 소리대로(와시·오레) 바꾼 고침은 받지 않는다
- 줄바꿈 다듬기를 고르면 번역문의 띄어쓰기 가운데 끊어 읽기 좋은 자리에 표시만 넣어 받는다 (request_break_marks) —
  글자가 달라진 답은 버린다
"""
import json
import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from textwrap import shorten
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src import config, look_cues
from src.break_marks import cut_rows, mark_breaks, split_break_marks
from src.data_models import PageData, TextElement, TranslationStatus, letters_of
from src.glossary import PRONOUN_TARGETS as _PRONOUN_TARGETS
from src.glossary import (
    dictionary_lines, dictionary_terms, normalize_source, sounds_like, split_spellings, term_appears,
)
from src.kana_hangul import KANA
from src.phrase_rules import attach_auxiliaries
from src.progress import EventLevel, PipelinePhase, ProgressEvent
from src.reading_order import reading_order
from src.term_splits import TermLine, TermSplit, keeps_rest, split_terms
from src.text_filters import (
    dialogue_size, exclusion_reason, faint_mark, lone_dash, numeric_label, spoken_words, split_sfx_parts,
    spread_marks, torn_lettering,
)
from src.translation_cli import TranslationSession, TranslationTimeout, TranslationUnavailable
from src.utils import nfkc_without_whitespace as _nfkc_without_whitespace
from src.word_readings import dictionary_reading, is_own_reading, loose_sound

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
# 사용량 제한·일시 오류는 수십 초 단위로 풀리는 경우가 많아 점증 대기
RETRY_DELAYS = [10, 30]

# 말줄임표 정규화: 여러 점·말줄임표와 점 사이 공백을 U+22EF(⋯)로 통일한다.
_ELLIPSIS_SPACED = re.compile(r'(?<=[.。．・])\s+(?=[.。．・])')
_ELLIPSIS_RUNS = re.compile(
    r'[…‥]+'                      # …  ‥
    r'|[.。．・]{2,}'           # .. .., 。。。, ．．．, ・・・
)

# 전각 영숫자(ＡＢＣ, １２)는 요청 전에 반각으로 — 번역문에 전각 글자가 그대로 옮겨 오지 않게
_FULLWIDTH_ALNUM = re.compile("[０-９Ａ-Ｚａ-ｚ]")

_FORMAT_INSTRUCTION = """## 입력과 출력 형식
- 입력은 JSON 배열이고, 항목마다 id(페이지.번호)와 원문 text가 있습니다. 원문은 글자 인식으로 읽은 것이라
  틀린 글자가 섞일 수 있습니다 — 뜻이 안 통하면 모양이 비슷하고 문맥에 맞는 글자로 짐작해 번역합니다.
- free가 true인 항목은 말풍선 밖 글자(해설·제목·간판·화면 글자·손글씨)입니다. 효과음·장면 소품 글자가 섞이기 쉽습니다.
- look은 그 글이 그림에서 어떻게 보이는지입니다. '가시 말풍선'(가시처럼 뾰족하게 터진 말풍선)·'굵은 글씨'·'큰 글씨'는
  외치거나 힘주어 하는 말, '작은 글씨'는 혼잣말·덧붙이는 말, '네모 상자'·'검은 바탕'은 해설·자막·속말인 경우가
  많습니다. 말의 세기와 종류를 가리는 데 쓰고, 외치는 말이라고 판단되면 원문에 느낌표가 없어도 한국어로 자연스러운 만큼
  외침의 어미나 느낌표로 살립니다.
- ruby는 원문 한자·로마자 약어에 붙은 후리가나를 '본문(읽기)'로 적은 것입니다(글자 인식이라 가끔 틀림). 인명·지명의
  읽기는 짐작하지 말고 후리가나를 따릅니다: 小鳥遊(たかなし) → 타카나시. 특별한 읽기(本気(マジ))도 따릅니다.
  로마자 약어 위의 읽기가 약어의 뜻풀이면 약어는 두고 괄호로 읽기를 옮겨 적어 한국 독자도 뜻을 알게 합니다
  (SP(スペシャル) → SP(스페셜)). 같은 약어가 여러 번 나오면 처음 나온 곳에만 괄호를 답니다. 읽기가 알파벳을
  소리 낸 것뿐이면(DNA(ディーエヌエー)) 괄호를 달지 않고 약어만 씁니다.
  한자 본문 위의 특별한 읽기는 괄호로 둘 다 적지 않고 한 가지 표기만 씁니다 — 괄호 병기는 로마자 약어에만 합니다.
  같은 한자 말이 책의 다른 곳에 읽기 없이 나오면 그곳과 같은 표기(대개 한자 뜻)를 씁니다.
- 출력은 지정된 JSON 형식으로만 합니다. translations 배열에 받은 id를 하나도 빠짐없이 넣고
  text에 한국어 번역을 적습니다. 위 지침에 다른 출력 형식이 적혀 있어도 이 형식을 따릅니다.
- 번역문 안에서 줄을 바꾸지 않습니다.
- 문장 끝 부호는 한국어 정식판처럼 찍습니다: 평서문·명령문은 원문 끝에 。가 없어도 마침표로 끝내고(갈게요.),
  말줄임표·늘임표로 끝난 문장도 '….'·'—.'로 끝내며(그렇구나…. 좋아—.), 묻는 말·권하는 말은 원문에 ?가 없어도
  물음표로 끝냅니다(갈까?). 문장이 끝나지 않은 말(다음 말풍선으로 이어지는 말, ~면·~은·~고로 끊긴 조각)과
  물결표로 끝난 말, 길게 늘인 환호(와아아아)·늘여 외친 구호와 맞장구(만세—·그렇지—), 간판·이름표의 이름에는
  마침표를 찍지 않습니다. 늘임표는 하나(—)만 쓰고 늘임표·말줄임표 뒤에는 쉼표를 찍지 않습니다. 한 번역문의 여러
  문장은 문장마다 끝 부호를 찍고 쉼표로 잇지 않습니다. 부르는 말·감탄사·대답 뒤에는 쉼표를 씁니다(아니, 그게 아니야.).
  원문에 없는 따옴표로 속마음·혼잣말을 감싸지 않고, 원문의 낫표(「」『』)는 다른 따옴표로 바꾸지 않고 그대로 둡니다.
  ♪·♡·☆ 같은 연출 기호도 그대로 둡니다.
  원문이 !로 끝나는 단정·외침은 되묻는 말(~다고?!)로 바꾸지 않습니다. 원문에 없는 쌍점(:)도 넣지 않습니다.
- '번역 불가'에 해당하는 항목은 text를 빈 문자열로 두고 skip을 true로 합니다.
- 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 번역 결과만 답합니다."""

# 줄을 나눠 잰 글이 든 요청에만 붙인다 (_build_prompt)
_ROWS_INSTRUCTION = """## 줄마다 따로인 글
- rows가 있는 항목은 그림에서 가로로 여러 줄에 쓴 글이고, rows는 그 줄들을 위에서부터 적은 것입니다. text는 rows를 이은 글입니다.
- 줄마다 따로인 글이면 답에도 rows를 넣습니다: 줄마다 다른 게시글·댓글·대화, 제목과 그 아래 설명, 회차와 부제, 직함과 이름, 차림표나
  표의 항목, 상태 알림과 안내. 줄마다 같은 머리표(>>, ・, [1])나 이름표(이름:, 나이:)가 붙은 글도 그렇습니다.
  rows에는 받은 줄과 같은 수의 번역을 같은 차례로 적습니다. 바로 앞줄에서 문장이 이어지는 줄은 앞줄에 함께 옮기고 그 자리는 빈
  문자열("")로 둡니다. text에는 rows의 번역을 차례대로 띄어쓰기로 이은 글을 그대로 적습니다.
- 한 문장이나 한 사람의 말이 여러 줄로 나뉜 글이면 rows를 넣지 않습니다. 줄마다 문장이 끝나도 한 사람이 이어서 하는 말이면 한 글입니다.
  헷갈리면 넣지 않습니다.
- rows를 받지 않은 항목의 답에는 rows를 넣지 않습니다."""

_DICTIONARY_HEADER = """## 사전
사용자가 정한 표기입니다. 아래 원문이 나오면 반드시 이 표기를 그대로 씁니다 (조사는 문장에 맞게).
다른 표기가 더 나아 보여도 바꾸지 않습니다."""

_REFERENCE_HEADER = """## 앞뒤 쪽의 번역 (참고)
이 책에서 이미 번역해 둔 대사입니다. 인물 이름과 부르는 말의 표기, 말투를 여기에 맞춥니다. 이 대사들은 답에 넣지 않습니다."""

# 번역 요청 앞에 늘 붙는 고정 규칙 — 프로그램이 결과를 이 규칙대로 다룬다 (사용자가 고치는 번역 지침과 따로)
SYSTEM_RULES = """이 요청은 만화 번역 프로그램이 보냅니다. 당신이 옮긴 글은 프로그램이 원문 글자를 지운 자리에 그대로 써 넣습니다.
아래 '고정 규칙'은 프로그램이 답을 받아 쓰는 데 꼭 필요한 약속이고, 그 뒤의 '번역 지침'은 문체·말투·표기에 관한 것입니다.
둘이 어긋나면 고정 규칙이 먼저입니다.

## 고정 규칙
- 보낸 항목마다 답이 있어야 합니다 — 빠진 항목은 빈칸으로 남아 다시 물어야 합니다. 답의 형식은 요청 끝 안내를 따릅니다.
- 번역문에 줄바꿈을 넣지 않습니다. 줄은 프로그램이 말풍선 모양에 맞춰 나눕니다.
- 원문에 없는 내용을 지어 넣거나 있는 내용을 빼지 않습니다. 말풍선에 들어가야 하니 같은 뜻이면 짧은 쪽을 고릅니다.
- 요청에 '사전'이 붙어 오면 거기 적힌 표기를 씁니다.
- 한 화를 몇 쪽씩 나눠 따로 보냅니다. id 앞 숫자가 같은 항목은 같은 쪽, 곧 한 장면입니다. 번호는 대략 읽는 순서지만
  틀릴 수 있으니 말의 흐름으로 순서를 잡습니다. 한 문장이 말풍선 여러 개로 나뉘어 있으면 이어 읽어 자연스럽게 옮기되,
  항목마다 그 자리에 해당하는 부분만 씁니다.
- 원문은 그림에서 글자를 읽어 낸 것(OCR)이라 비슷하게 생긴 글자로 잘못 읽힌 곳이 있습니다(未와 末, 士와 土, シ와 ツ,
  ソ와 ン, ワ와 フ 등). 말이 안 되는 곳은 문맥에 맞는 글자였다고 보고 옮기며, 잘못 읽힌 글자를 억지로 뜻풀이하지 않습니다.
  끝에 붙은 뜻 없는 로마자 한두 글자는 버립니다. 컷 경계에 잘려 첫 한두 글자만 남은 말은 무슨 말인지 확실할 때만 살려 옮깁니다.

## 옮길 것과 '번역 불가'로 둘 것
'번역 불가'로 둔 글자는 원문 그림이 그대로 남습니다.
- 옮길 것: 인물이 하는 말과 생각(대사·혼잣말·속마음), 사람이 내는 비명·웃음·울음·탄성, 그리고 독자가 읽어야 하는 글
  (작품 제목, 회차·끝 표시, 다음 화 예고, 해설·자막, 표지판·화면·채팅·게시글처럼 줄거리를 따라가는 데 필요한 글).
- '번역 불가':
  - 소리를 흉내 낸 효과음(ドーン, ゴゴゴ, ザワザワ, もぐもぐ)과 모양·움직임·상태를 그린 의태어(ドキドキ, キラキラ, ニヤニヤ,
    ぎゅっ, ぐっ, じー, そわそわ). 말풍선 안에 있어도 마찬가지이고, 말풍선 밖에 작게 쓴 가나 한두 자는 대개 효과음입니다.
    헷갈리면 사람이 입으로 소리 내 하는 말인지로 가립니다.
  - 그림 속 소품에 그려진 글자(포스터·간판·상품 포장·아이콘 속 한두 글자) 가운데 읽지 않아도 되는 것.
  - 숫자만 있는 것, 쪽 번호, 잡지 워터마크·URL, 쪽 위쪽에 되풀이되는 잡지 머리(잡지 이름 로고·발매 요일 안내·영문 표어 —
    엉뚱한 가나로 읽혀 섞여 와도 통째로). 단, 연재작 이름 머리·작품 소개·단행본 발매 안내는 옮깁니다.
  - 문맥을 봐도 무슨 글자인지 알 수 없게 깨진 것, 글자 없이 장식 기호만 있는 것.
- 이 밖에는 옮깁니다. 일부만 읽히면 읽히는 만큼 옮깁니다."""


def system_prompt() -> str:
    """번역 요청 앞에 붙는 지침 — 고정 규칙 + 번역 지침(화면에서 고친 것, 없으면 prompt.txt) + 효과음도 번역하는
    설정이면 SFX_INSTRUCTION."""
    parts = [SYSTEM_RULES, "## 번역 지침\n\n" + config.translation_guide().strip()]
    if config.TRANSLATE_SFX:
        parts.append(SFX_INSTRUCTION)
    return "\n\n".join(parts)


# 효과음도 번역하는 설정(config.TRANSLATE_SFX)이면 번역 지침 끝에 덧붙인다 (system_prompt)
SFX_INSTRUCTION = """## 효과음·의태어도 번역 — 이 책의 설정
이 책은 효과음·의태어도 번역합니다. 고정 규칙에서 '번역 불가'로 두라던 효과음·의태어는
'번역 불가'로 두지 않고 아래대로 옮깁니다. 말풍선 안이든 밖이든 같습니다.
- 소리를 흉내 낸 효과음과 모양·상태·동작을 나타내는 의태어는 한국 만화에서 쓰는 짧은 한국어 의성어·의태어로
  옮깁니다: ドーン → 쾅, ドキドキ → 두근두근, キラキラ → 반짝반짝, ニヤニヤ → 히죽히죽, ザワザワ → 웅성웅성,
  もぐもぐ → 우물우물, ぎゅっ → 꽉, ぐっ → 꾹, ぴくっ → 움찔, じー → 빤히, ぷいっ → 홱
- 일본어 소리를 그대로 적지 않습니다(ドキドキ → 도키도키 ❌). 뜻을 풀어 문장으로 쓰지도 않습니다
  (ぎゅっ → 꽉 ✅ | 꽉 껴안는다 ❌).
- 되풀이·늘임·길이감을 살립니다(ドドドド → 두두두두, ぎゅうう → 꼬오옥). 마침표는 찍지 않고 원문의 !·?·…는 옮깁니다.
- 배경 소품 속 글자와 글자 인식이 깨져 무슨 소리인지 알 수 없는 것은 그대로 '번역 불가'입니다."""

_CHECK_INSTRUCTION = """## 의심 대사 확인
이 책의 번역이 끝났습니다. 아래 JSON 배열의 대사는 프로그램이 틀렸을 수 있다고 찾은 것입니다. 항목마다 원문(text),
지금 번역(ko), 앞뒤 대사(before·after, 읽는 순서의 원문과 번역, 문맥용), 의심한 까닭(why)이 있습니다.
id는 '쪽.번호'이고, free가 true면 말풍선 밖 글자, ruby는 원문 한자·로마자 약어에 붙은 후리가나 '본문(읽기)'입니다
(글자 인식이라 가끔 틀림). 원문도 글자 인식으로 읽은 것이라 틀린 글자가 섞일 수 있습니다.

항목마다 why를 보고, 정말 틀렸을 때만 고친 번역을 fixes에 넣습니다. 확실하지 않거나 지금 번역이 맞으면 넣지 않습니다.
- 글자 인식 오독: 책의 다른 곳과 한두 글자만 다르게 읽힌 이름·앱 이름은 모양이 닮은 글자(シ↔ツ, ソ↔ン, ワ↔フ,
  バ↔ラ, ロ↔口처럼)로 읽은 것인지 문맥으로 보고, 맞으면 그 이름으로 옮깁니다. 엉뚱한 뜻을 그럴듯하게 꾸며 옮기지 않습니다.
- 칸·말풍선에 잘려 첫 한두 글자만 남은 말(ご·あり·すみ)은 문맥상 무슨 말인지 확실하면 되살려 옮깁니다
  (ご → ごめん '미안해', すみ → すみません '죄송해요').
- 1인칭 대명사로 보이는 오독(ワシ가 フシ로 읽힘)은 대명사로 옮깁니다 — 소리대로('와시') 적지 않습니다(나 / 이 몸).
- 번역문에 남은 일본 글자는 한국어 표기로 고칩니다(셰ン론 → 셴론, 카ン나 → 칸나). 한자가 섞였으면 한국어로 옮깁니다
  (攻撃했다 → 공격했다).
- 사전 표기를 따르지 않은 대사는 요청에 붙은 사전의 표기로 고칩니다.
- 책의 다른 대사에서 후리가나로 읽혀 그 소리대로 옮긴 한자 이름(why에 그 읽기가 적힘)은, 그 말이 사람·땅·단체 이름이고
  지금 번역이 다른 소리로 옮겼을 때만 그 읽기의 소리대로 고칩니다. 이미 그 소리로 옮겼거나, 뜻이나 한자음으로 옮기는
  것이 맞는 말(보통 낱말, 한자어 용어)이거나, 그 한자를 그렇게 읽을 수 없는 엉뚱한 읽기(글자 인식 오독)면 고치지 않습니다.
- 책에서 두 표기로 갈린 이름(why에 두 표기가 적힘)은 같은 사람·땅·물건이면 why에 적힌 책의 표기로 맞추고 바로 뒤 조사도
  맞춥니다. 다른 대상을 가리키거나 문장 뜻에 맞춰 달리 옮긴 말이면 고치지 않습니다.
- 책을 나눠 번역하느라 갈린 용어·호칭(why에 '다른 대사에서는 … 옮겼는데'와 그 말을 쓴 가까운 대사가 적힘)은 같은 직함·장소·
  조직·물건·기술·되풀이되는 말이거나 같은 사람이 같은 상대를 부르는 말이면 why에 적힌 말로 맞춥니다. 그 말과 뒤의 조사만
  바꾸고 나머지 문장은 그대로 둡니다. 말하는 사람이나 가리키는 상대가 다르거나, 흔한 낱말을 말하는 사람의 말투(사투리·거친
  말)나 문장에 맞춰 달리 옮긴 것이거나, why가 원문의 말이 아니라 옆말을 짚은 것이면 고치지 않습니다.
- 원문이 !로 끝나는 단정·외침을 되묻는 말('~했다고?!')로 옮겼으면 원문대로 단정으로 고치고, 물음표를 새로 붙이지 않습니다.
  원문이 !로 끝나도 뜻이 물음(~のか!)이면 그대로 둡니다.
- 말풍선 안의 긴 글인데 번역하지 않은 항목(ko가 빈 값)은 인물이 하는 말·생각이면 옮깁니다. 같은 말을 여러 번 되풀이한
  대사는 깨진 글자가 아니라 되풀이해 외는 말이니, 되풀이를 살려 옮깁니다(원문보다 길어지지 않게). 기호만 늘어놓은 글이나
  정말 읽을 수 없는 글, 옷·간판·소품에 적힌 글이면 fixes에 넣지 않습니다.

고칠 때 지킬 것
- 원문에 없는 내용을 더하지 않고, 원래 번역보다 길게 늘이지 않습니다. 번역문 안에서 줄을 바꾸지 않습니다.
- 문장 끝 마침표·쉼표는 지금 번역을 따릅니다. 원문에 없는 따옴표를 붙이지 않습니다.

돌려주는 법
- fixes에는 고칠 항목만 넣습니다: id, 고친 번역문 전체(text), 이유(reason, 짧게). 고칠 것이 없으면 빈 배열입니다.
- 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 결과만 답합니다."""

_POLISH_INSTRUCTION = """## 번역 다듬기
아래 JSON 배열은 만화 한 묶음의 대사입니다. 항목마다 원문(text)과 지금 번역(ko)이 읽는 순서대로 있습니다(id는 '쪽.번호',
free가 true면 말풍선 밖 글자). 한국 독자가 읽을 때 번역한 티가 나는 대사만 골라 고칩니다. 대부분의 대사는 이미 자연스러우니
건드리지 않습니다.

고칠 것
- 일본어 낱말을 그대로 옮긴 말: 입말로 쓰지 않는 한자어를 한자음 그대로 읽은 것, 일본에서만 쓰는 말, 낱말 그대로 옮긴 관용구.
- 일본어 문장 틀을 따라간 말: 한국 사람이라면 그렇게 짜지 않을 문장(~라고 할까, ~느낌이야, ~해 주겠어, ~채로 있다,
  겹친 '의', 어색한 피동, 사물에 붙인 '에게'·'로부터').

고칠 때 지킬 것
- 뜻, 말투(반말·존댓말·사투리·말버릇), 이름·용어 표기는 그대로 둡니다. 원문에 없는 말을 더하지 않고 있는 말을 빼지 않습니다.
- 원래 번역보다 길게 늘이지 않습니다. 번역문 안에서 줄을 바꾸지 않습니다. 문장 끝 부호는 지금 번역을 따릅니다.
- 취향 차이일 뿐이거나 확실하지 않으면 고치지 않습니다.

돌려주는 법
- fixes에는 고칠 항목만 넣습니다: id, 고친 번역문 전체(text), 이유(reason, 짧게). 고칠 것이 없으면 빈 배열입니다.
- 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 결과만 답합니다."""

_SHORTEN_INSTRUCTION = """## 말풍선에 맞춘 짧은 번역
아래 JSON 배열의 대사는 번역은 맞지만 말풍선이 좁아 글자가 작아지거나 낱말이 줄 끝에서 쪼개지는 것들입니다.
항목마다 원문(text), 지금 번역(ko), 앞뒤 대사(before·after, 읽는 순서, 문맥용), 그리고 이 말풍선에 원하는 크기로
넣을 수 있는 길이(max_chars_per_line: 한 줄 최대 글자 수, max_lines: 최대 줄 수, about_chars: 공백 포함 전체 글자 수 안팎)가
있습니다. ruby는 원문 한자·로마자 약어의 후리가나입니다.

항목마다 지금 번역보다 짧은 대안을 2~3개, 짧은 것부터 적어 주세요.
- 뜻·말투(존댓말·반말·사투리·어미)·인명·용어 표기는 지금 번역 그대로 지킵니다. 원문에 없는 말을 더하지 않습니다.
- 원문에 없는 뜻·표현·관용구·감정을 더하지 않습니다(『부탁이야』가 아니잖아 → 『부탁』은 얼어 죽을 ❌). 군더더기 조사·어미·
  겹말을 덜거나, 같은 뜻의 더 짧은 말(준말·동의어·자연스러운 의역)로 바꾸는 건 괜찮습니다(신경 쓰지 마 → 신경 꺼).
- 뜻을 빼지 않습니다 — 부르는 말(야·이 자식아), 맞장구(응), 되풀이(새로고침 새로고침), 대상(다들)도 뜻입니다. 외래어로 바꾸거나
  (새로고침 → 리로드 ❌) 한국어에서 안 쓰는 꼴로 줄이지 않습니다(사과하지 마 → 사과 마 ❌). 줄여도 자연스러운 대사여야 합니다.
- 한 낱말이 max_chars_per_line보다 길면 줄 끝에서 쪼개지므로, 같은 뜻의 더 짧은 말로 쓰거나 앞뒤를 덜어 한 줄에 오게 합니다.
- 문장부호는 지금 번역을 따릅니다 — 끝 마침표·쉼표도 지금 번역대로 두고, 새 물음표·따옴표는 붙이지 않습니다.
  번역문 안에서 줄을 바꾸지 않습니다.
- 더 줄일 수 없으면 texts를 빈 배열로 둡니다.
- 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 결과만 답합니다."""

_CONFIRM_INSTRUCTION = """## 줄인 번역 확인
일본 만화 대사의 한국어 번역을 말풍선에 맞추려고 줄였습니다. 아래 JSON 배열은 그 줄인 번역입니다. 항목마다 일본어 원문(text), 지금 번역(ko), 줄인 번역(short)이 있습니다.
줄인 번역을 그대로 써도 되는지 항목마다 verdict에 OK 또는 NG로만 답하세요.
- NG: 원문에 없는 뜻·관용구·감정·비꼼을 더했다 / 말투(반말·존댓말)·호칭·말하는 사람의 성격이 바뀌었다 / 원문의 핵심 정보가 빠졌다.
- OK: 같은 뜻을 다른 말(동의어·준말·자연스러운 의역)로 짧게 했다.
- 받은 id를 빠짐없이 답합니다. 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 결과만 답합니다."""

_BREAK_INSTRUCTION = """## 끊어 읽기 표시
아래 JSON 배열은 만화 대사의 한국어 번역문입니다. 프로그램이 말풍선 폭에 맞춰 줄을 나눌 때 읽기 좋은 자리를 고를 수 있게,
각 text의 띄어쓰기 가운데 끊어 읽어도 자연스러운 자리만 띄어쓰기 대신 | 로 바꿔 돌려주세요.
- 글자는 한 글자도 바꾸지 않습니다. 띄어쓰기를 | 로 바꾸는 것만 합니다. 낱말 안에는 넣지 않습니다.
- | 를 쓰는 자리: 뜻의 덩어리가 끝나는 곳 — 주어·목적어·부사어 같은 문장 성분 뒤, 이어지는 절 뒤(~고, ~서, ~면, ~니까,
  ~지만), 쉼표와 문장 부호 뒤.
- 띄어쓰기를 그대로 두는 자리: 붙여 읽는 말 사이 — 꾸미는 말과 꾸밈을 받는 말(예쁜 꽃, 그 사람, 무슨 일), 본용언과
  보조용언(먹어 버렸어, 하고 있어, 가지 마, 하지 않아), 의존명사 앞(할 수 있어, 갈 거야, 본 적 없어), 수와 단위(세 명),
  이름과 호칭.
- 예: 오늘은|날씨가 좋으니까|밖에서 먹자. / 그런 건|내가 할 수 있는|일이 아니야. / 잠깐만|기다려 줘.
- translations 배열에 받은 id를 빠짐없이 넣고 text에 표시를 넣은 글을 적습니다. 끊을 자리가 없는 글은 받은 그대로 적습니다.
- 파일을 읽거나 만들지 말고 명령도 실행하지 마세요. 결과만 답합니다."""

# 곁가지 요청(짧은 번역·짧은 번역 확인·의심 대사 확인·끊어 읽기 표시)은 번역 품질 설정과 상관없이 생각을 짧게 — 설정대로
# 생각하면 확인 몇 개에도 몇 분이 걸린다. 시간 한도를 넘거나 실패하면 다시 묻지 않는다 (짧은 번역은 지금 번역, 확인은
# 대안을 버림, 의심 대사는 지금 번역, 끊어 읽기 표시는 표시 없이)
SIDE_EFFORT = "low"
SHORTEN_LIMIT_SEC = 120
CONFIRM_LIMIT_SEC = 60
CHECK_LIMIT_SEC = 90
BREAK_LIMIT_SEC = 180
# 번역 다듬기(설정 POLISH_TRANSLATION)는 묶음의 번역을 받은 바로 뒤 그 묶음을 통째로 다시 읽힌다 — 어색한 줄을 고르는
# 일이라 생각 깊이를 한 단 올려 묻고, 시간 한도를 넘거나 실패하면 다시 묻지 않고 받은 번역을 그대로 쓴다
POLISH_EFFORT = "medium"
POLISH_LIMIT_SEC = 120
# 의심 대사 앞뒤로 붙이는 대사 수 (문맥용)
_CHECK_CONTEXT = 2

# skip 표시 대신 이 문구를 번역으로 적어 보낸 답도 번역하지 않을 대사로 본다
_UNTRANSLATABLE_ANSWERS = {"번역 불가", "(번역 불가)"}
# 깨진 글자 자리에 모델이 말 대신 괄호로 적어 넣은 안내 문구. 원문이 그런 뜻을 적은 글이면 번역이므로 둔다
_FAILURE_CORE = r"(?:\ubc88\uc5ed|\ud310\ub3c5|\ud574\ub3c5|\uc778\uc2dd|\uc2dd\ubcc4)\s*\ubd88\uac00(?:\ub2a5)?"
_FAILURE_PAIRS = (("<", ">"), ("\uff1c", "\uff1e"), ("\u3008", "\u3009"), ("\u300a", "\u300b"),
                  ("[", "]"), ("\uff3b", "\uff3d"), ("\u3010", "\u3011"), ("(", ")"), ("\uff08", "\uff09"))
_FAILURE_NOTE = re.compile(
    "|".join(re.escape(left) + rf"\s*{_FAILURE_CORE}\s*" + re.escape(right) for left, right in _FAILURE_PAIRS)
)
# 명시적으로 인용된 리터럴을 보호할 때만 느슨한 조건을 쓰고, 삭제에는 쓰지 않는다.
_FAILURE_LITERAL = re.compile(
    rf"[{re.escape(''.join(left for left, _ in _FAILURE_PAIRS))}]?\s*{_FAILURE_CORE}\s*"
    rf"[{re.escape(''.join(right for _, right in _FAILURE_PAIRS))}]?"
)
_SOURCE_KOREAN_FAILURE = re.compile(rf"(?<!\w){_FAILURE_CORE}(?!\w)")
_SOURCE_FAILURE = re.compile("不可|不能|不明")


def _is_failure_note(text: str, source: str) -> bool:
    if not source or not _FAILURE_NOTE.fullmatch(text) or _SOURCE_FAILURE.search(source):
        return False
    literal = "".join(text[1:-1].split())
    return not any("".join(match[0].split()) == literal for match in _SOURCE_KOREAN_FAILURE.finditer(source))


def _normalize_ellipsis(text: str) -> str:
    if not text:
        return text
    collapsed = _ELLIPSIS_SPACED.sub('', text)
    return _ELLIPSIS_RUNS.sub('⋯', collapsed)


# 번역문 전체를 감싼 따옴표 — 원문에 따옴표·낫표가 없으면 모델이 속마음 표시로 붙인 것이다
_WRAPPING_QUOTES = (("'", "'"), ("‘", "’"), ('"', '"'), ("“", "”"))
_SOURCE_QUOTES = re.compile("[「」『』\"'“”‘’〝〟]")
# 원문 끝에 붙은 뜻 없는 로마자 조각 — 잘린 글자를 글자 인식이 로마자로 읽은 것 (제목/g, 일본어 바로 뒤 소문자 한 자)
# (w는 웃음 표시라 뺀다)
_SOURCE_LATIN_TAIL = re.compile(r"(?:[/／|｜]\s*[A-Za-z]{1,2}|(?<=[ぁ-ゖァ-ヺ一-鿿])[a-vx-z])\s*$")


# 번역문 속 한글 괄호 — 한자 후리가나의 소리를 덧붙인 것이면 뺀다 (괄호 병기는 로마자 약어 뒤에만 둔다)
_HANGUL_GLOSS = re.compile(r"(?<=[가-힣])\s?[(（]([가-힣 ]{1,12})[)）]")
# 회차 제목 — 글자 인식이 第를 놓쳐도 '제○화'로 (○話 → 제○화)
_SOURCE_EPISODE = re.compile(r"^[^\w第]*(\d+)\s*話")
_COLON = re.compile(r"\s*[:：]\s*")
_COLON_URL = re.compile(
    r"(?i)(?<![a-z0-9+.-])(?:[a-z][a-z0-9+.-]*[:：]//|(?:mailto|tel|urn)[:：]|www\.)"
    r"[^\s<>\"'\u2018\u2019\u201c\u201d\u300c-\u300f]+"
    r"|(?<![a-z0-9.-])(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,63}[:：]\d{1,5}(?!\d)"
)


def _repair_added_colons(text: str) -> str:
    """원문에 없는 쌍점을 띄어쓰기로 — 시각·비율(3:2)과 주소에 든 쌍점은 둔다."""
    if not _COLON.search(text):
        return text
    urls = tuple(m.span() for m in _COLON_URL.finditer(text))

    def repair(match):
        begin, end = match.span()
        if begin and end < len(text) and text[begin - 1].isdecimal() and text[end].isdecimal():
            return match[0]
        delimit = begin + len(match[0]) - len(match[0].lstrip())
        if any(start <= delimit < stop for start, stop in urls):
            return match[0]
        return " "

    updated = _COLON.sub(repair, text)
    return text if updated == text else " ".join(updated.split())


def _drop_ruby_gloss(text: str, readings: Sequence[str]) -> str:
    """한자 후리가나의 소리를 그대로 덧붙인 괄호만 뺀다 — 뜻이나 말버릇을 적은 괄호는 둔다."""
    pairs = [request_text(str(pair)).partition("(") for pair in readings]
    sounds = [reading.rstrip(")") for base, _, reading in pairs if reading and not base.isascii()]
    return _HANGUL_GLOSS.sub(
        lambda m: "" if any(sounds_like(m[1].replace(" ", ""), sound) for sound in sounds) else m[0], text)


# 공백이나 문자열 끝 앞에서 물결표에 붙은 마침표를 제거한다.
_WAVE_PERIOD = re.compile(r"([~〜～])\.+(?=\s|$)")
# 공백·닫는 따옴표나 문자열 끝 앞에서 말줄임표에 붙은 마침표를 제거한다 — 만화 대사는 말줄임표로 끝난 말에 마침표를 찍지 않는다.
_ELLIPSIS_PERIOD = re.compile(r"⋯[.。]+(?=\s|$|[\"'”’」』)])")
# 줄표에 붙은 마침표 하나만 말끝에서 뺀다. 말줄임표나 글에 이어진 점은 그대로 둔다.
_DASH_PERIOD = re.compile(r"(?<![—―])([—―]+)\.(?=[\"'”’」』)\]）】]*(?:\s|$))")
_DASH_BARE_URL = re.compile(
    r"(?i)(?<![a-z0-9.-])(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,63}"
    r"(?::[0-9]{1,5})?[/#?][^\s<>\"'\u2018\u2019\u201c\u201d\u300c-\u300f]+"
)
# 공백이나 문자열 끝 앞에서 늘임표·물결표·말줄임표에 붙은 쉼표를 제거한다.
_MARK_COMMA = re.compile(r"([—―─~〜～…⋯])[,，](?=\s|$)")
# 의문형 어미나 의문사로 끝나는 패턴에 맞으면 마지막 마침표를 물음표로 바꾼다.
_KKA_PERIOD = re.compile(r"([가-힣])까(요?)\.(?=\s|$)")
_WH_JI_PERIOD = re.compile(r"(?<![가-힣])(왜|뭐|누구|어디|언제|어째서)지\.(?=\s|$)")


def _drop_dash_period(text: str) -> str:
    """줄표 뒤의 말끝 점만 정리하고 주소·식별자는 그대로 둔다."""
    if not _DASH_PERIOD.search(text):
        return text
    urls = tuple(m.span() for pattern in (_COLON_URL, _DASH_BARE_URL) for m in pattern.finditer(text))

    def drop(match):
        start = match.start()
        if start:
            previous = unicodedata.normalize("NFKC", text[start - 1])
            if (previous.isascii() and previous.isalnum()) or previous in "_/@\\.":
                return match[0]
        if any(left <= start < right for left, right in urls):
            return match[0]
        return match[1]

    return _DASH_PERIOD.sub(drop, text)


def _question_marks(text: str) -> str:
    """'갈까.'·'왜일까.'·'왜지.'의 마침표를 물음표로 — 'ㄹ까'는 앞 글자 받침이 ㄹ일 때만 ('~니까.'는 그대로)."""
    def kka(match):
        final = (ord(match.group(1)) - 0xAC00) % 28
        return f"{match.group(1)}까{match.group(2)}?" if final == 8 else match.group(0)
    return _WH_JI_PERIOD.sub(r"\1지?", _KKA_PERIOD.sub(kka, text))


# 연속된 느낌표 뒤에 물음표가 붙으면 물음표·느낌표 순으로 바꾸고 각각의 개수는 유지한다.
_EXCLAIM_QUESTION = re.compile(r"[!！][!！?？]*[?？]")
# 촉음으로 끝난 짧은 가나 원문을 판별한다. 이 조건의 번역에 있는 끝 마침표는 느낌표로 바꾼다.
_CLIPPED_CRY = re.compile(r"^[ぁ-ゖァ-ヺー〜~]{1,5}[っッ]$")
_END_PERIOD = re.compile(r"(?<![.…⋯])\.$")


def _question_first(text: str) -> str:
    """'!?'·'!!?'처럼 느낌표 뒤에 붙은 물음표를 앞으로 ('?!'·'?!!')."""
    def ordered(match):
        run = match[0]
        questions = run.count("?") + run.count("？")
        return "?" * questions + "!" * (len(run) - questions)

    return _EXCLAIM_QUESTION.sub(ordered, text)
# 번역문에 섞인 한자 — 소리대로 바꿀 수 없어 의심 대사 확인에만 싣는다 (check_notes)
_HANJA = re.compile("[㐀-䶿一-鿿々〆]")


def clean_translation(original: str, text: str, readings: Sequence[str] = ()) -> str:
    """자동 번역 답의 문장부호를 정리하되 원문과 같은 답의 기존 판정은 지킨다."""
    target = isinstance(text, str) and ("—." in text or "―." in text)
    cleaned, changed = _clean_translation_text(original, text, readings, dash_period=target)
    if changed:
        source = _echo_text(original).casefold()
        if "—" in source or "―" in source:
            previous, _ = _clean_translation_text(original, text, readings, dash_period=False)
            if source in (_echo_text(previous).casefold(), _echo_text(cleaned).casefold()):
                return previous
    return cleaned


def _clean_translation_text(original, text, readings, *, dash_period):
    """번역문을 원문 부호에 맞춘다 — 공백·말줄임표 정리, 전각 물결표는 반각으로, 못 읽었다는 안내 문구, 원문에 없는 감싼 따옴표·끝 로마자 조각·
    쌍점, 한자 후리가나를 옮긴 괄호 병기, 물결표·말줄임표 뒤 마침표, 늘인 소리 뒤 쉼표를 빼고, 묻는 꼴 끝의 마침표를 물음표로,
    '!?'를 '?!'로, 촉음으로 끊긴 짧은 비명 끝의 마침표를 느낌표로, 第가 빠진 회차 제목에 '제'를 붙인다. 짧은 본용언 뒤에
    띄어 쓴 보조용언은 붙인다."""
    text = _WAVE_PERIOD.sub(r"\1", _normalize_ellipsis(" ".join(str(text or "").split()).replace("～", "~")))
    text = _ELLIPSIS_PERIOD.sub("⋯", text)
    changed = False
    if dash_period:
        fixed = _drop_dash_period(text)
        changed = fixed != text
        text = fixed
    text = attach_auxiliaries(_question_first(_question_marks(_MARK_COMMA.sub(r"\1", text))))
    source = request_text(original or "").strip()
    if text not in _UNTRANSLATABLE_ANSWERS and _is_failure_note(text, source):
        return "", changed
    if not text or not source:
        return text, changed
    if _CLIPPED_CRY.match(source):
        text = _END_PERIOD.sub("!", text)
    before_structure = text
    if not re.search("[:：]", source):
        # 채팅 이름 뒤에 모델이 붙인 쌍점 — 원문은 띄어쓰기로만 가른다
        text = _repair_added_colons(text)
    # 원문의 읽기 정보만으로는 번역문 괄호가 어느 말에 딸리는지 알 수 없다.
    if readings and not re.search("[(（]", source):
        text = _drop_ruby_gloss(text, readings)
    episode = _SOURCE_EPISODE.match(source)
    if episode:
        number = episode.group(1)
        title = f"제{number}화"
        text, prefixed = re.subn(rf"(?<![가-힣\d])제\s*{number}\s*화", title, text, count=1)
        if not prefixed:
            text = re.sub(rf"(?<![제\d]){number}\s*화", title, text, count=1)
    if not _SOURCE_QUOTES.search(source):
        for left, right in _WRAPPING_QUOTES:
            inner = text[len(left):-len(right)] if len(text) > 2 else ""
            if text.startswith(left) and text.endswith(right) and inner.strip() and left not in inner and right not in inner:
                inner = inner.strip()
                if _FAILURE_LITERAL.fullmatch(inner):
                    break
                if any(inner.startswith(a) and inner.endswith(b) for a, b in _WRAPPING_QUOTES):
                    break
                text = inner
                break
    tail = _SOURCE_LATIN_TAIL.search(source)
    if tail:
        piece = tail.group().strip()
        if text.endswith(piece) and len(text) > len(piece):
            text = text[:-len(piece)].rstrip()
        else:
            letters = piece.lstrip("/／|｜ ")
            previous = text[-len(letters) - 1] if len(text) > len(letters) else "A"
            if text.endswith(letters) and not (previous.isascii() and previous.isalnum()):
                text = text[:-len(letters)].rstrip()
    if text != before_structure:
        # 위에서 덜어 낸 자리가 말끝이 되었을 수 있어 문장부호를 한 번 더 고른다
        text = _WAVE_PERIOD.sub(r"\1", _normalize_ellipsis(text))
        text = _ELLIPSIS_PERIOD.sub("⋯", text)
        if dash_period:
            fixed = _drop_dash_period(text)
            changed |= fixed != text
            text = fixed
        text = _question_first(_question_marks(_MARK_COMMA.sub(r"\1", text)))
        if _CLIPPED_CRY.match(source):
            text = _END_PERIOD.sub("!", text)
    return text, changed


class _TranslationStopped(Exception):
    """아직 묻지 않은 항목은 실패가 아니라 원래의 대기 상태로 남긴다."""


def _request_with_retry(session: TranslationSession, prompt_builder: Callable[[], str],
                        callback: Optional[Callable] = None, should_stop=None, **options) -> dict:
    """일시 오류는 점증 대기 후 다시 요청한다. 로그인 필요 등은 바로 올려보낸다.

    프롬프트는 시도마다 다시 만든다. options는 session.request에 그대로 넘긴다.
    """
    for attempt in range(MAX_ATTEMPTS):
        if should_stop and should_stop():
            raise _TranslationStopped
        try:
            prompt = prompt_builder()
            if should_stop and should_stop():
                raise _TranslationStopped
            return session.request(prompt, **options)
        except (TranslationUnavailable, _TranslationStopped):
            raise
        except Exception as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            delay = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]
            logger.info(f"번역 요청 오류 (시도 {attempt + 1}/{MAX_ATTEMPTS}). {delay}초 후 재시도...")
            if callback:
                callback(ProgressEvent(
                    PipelinePhase.TRANSLATION, 0, 0,
                    f"번역 요청 오류, {delay}초 후 재시도 ({attempt + 1}/{MAX_ATTEMPTS})...",
                ))
            # 이미 보낸 요청은 끝까지 받되, 대기 중 중단되면 새 요청은 보내지 않는다.
            while delay > 0:
                if should_stop and should_stop():
                    raise _TranslationStopped
                step = min(delay, 0.25) if should_stop else delay
                time.sleep(step)
                delay -= step


class KeyedItems(dict):
    """'쪽.번호' → 대사. free에는 말풍선 밖 글자의 번호를, look에는 번호마다 그림 단서(src/look_cues.py)를 둔다 —
    둘 다 번역 요청에 함께 싣는다. reference는 요청 앞에 붙일 참고 글(reference_note)이다. batches에는 한 요청으로 함께 번역한 번호들을, splits에는
    묶음마다 갈린 말 때문에만 다시 묻는 번호의 갈린 말을 둔다 (check_notes가 채우고 apply_review가 본다)."""

    def __init__(self, *args, free=(), look=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.free = set(free)
        self.look = dict(look or {})
        self.reference = ""
        self.groups = []
        self.batches = []
        self.splits: Dict[str, TermSplit] = {}

    def join_parts(self, changed=None, *, fail_incomplete=True):
        """조각이 모두 끝난 글만 합치고, 빠진 답이 있으면 원래 글을 재시도 대상으로 둔다."""
        for element, parts in self.groups:
            if _has_manual_answer(element):
                continue
            requested = [p for p in parts if not isinstance(p, str)]
            if changed is not None and not any(id(p) in changed for p in requested):
                continue
            if any(p.needs_translation or (p.translation_status == TranslationStatus.TRANSLATED
                                          and not p.translated_text) for p in requested):
                if fail_incomplete:
                    element.translated_text = None
                    element.translation_status = TranslationStatus.FAILED
            elif not requested or any(p.translation_status == TranslationStatus.EXCLUDED for p in requested):
                # 제외된 조각만 원문으로 다시 그리지 않고, 해당 글 전체의 원래 그림을 남긴다.
                element.translated_text = None
                element.translation_status = TranslationStatus.EXCLUDED
            else:
                element.translated_text = " ".join(
                    p if isinstance(p, str) else p.translated_text for p in parts)
                element.translation_status = TranslationStatus.TRANSLATED

    def subset(self, keys) -> "KeyedItems":
        keys = set(keys)
        chosen = KeyedItems(((k, v) for k, v in self.items() if k in keys), free=self.free & keys,
                            look={k: v for k, v in self.look.items() if k in keys})
        chosen.splits = {k: v for k, v in self.splits.items() if k in keys}
        return chosen


def request_text(text: str) -> str:
    """요청에 싣는 원문 — 전각 영숫자를 반각으로 (ＡＢＣ１２ → ABC12)."""
    return _FULLWIDTH_ALNUM.sub(lambda m: chr(ord(m.group()) - 0xFEE0), text or "")


_RUBY_PAIR = re.compile(r"^(.+)\((.+)\)$")


def _ruby_pairs(text: str, pairs: Sequence[str]) -> List[str]:
    """요청에 싣는 후리가나 쌍 — 로마자 약어 본문은 원문 표기(대소문자·반각)로 맞춘다 (ab(…) → AB(…))."""
    lowered = text.lower()
    out = []
    for pair in pairs:
        match = _RUBY_PAIR.match(request_text(pair))
        if match and match.group(1).isascii():
            base = match.group(1)
            at = lowered.find(base.lower())
            if at >= 0:
                pair = f"{text[at:at + len(base)]}({match.group(2)})"
        out.append(pair)
    return out


def _item(key: str, element: TextElement, free: bool, look: str = "") -> dict:
    text = request_text(element.original_text)
    item = {"id": key, "text": text}
    if free:
        item["free"] = True
    if look:
        item["look"] = look
    if element.furigana:
        item["ruby"] = _ruby_pairs(text, element.furigana)
    if element.source_rows:
        item["rows"] = [request_text(row["text"]) for row in element.source_rows]
    return item


def _asks_rows(keyed_items: Dict[str, TextElement]) -> bool:
    """줄마다 나눈 번역도 물을 글이 든 요청인가."""
    return any(element.source_rows for element in keyed_items.values())


def _build_prompt(session: TranslationSession, keyed_items: Dict[str, TextElement], note: str,
                  dictionary=None) -> str:
    free = getattr(keyed_items, "free", set())
    look = getattr(keyed_items, "look", {})
    items = [_item(key, element, key in free, look.get(key, "")) for key, element in keyed_items.items()]
    # 요청마다 새 대화라 지침과 형식을 늘 싣는다
    parts = [session.system_prompt, _FORMAT_INSTRUCTION]
    if _asks_rows(keyed_items):
        parts.append(_ROWS_INSTRUCTION)
    lines = dictionary_lines(dictionary, (request_text(element.original_text) for element in keyed_items.values()))
    if lines:  # 이 요청 원문에 나오는 사전 항목만
        parts.append(_DICTIONARY_HEADER + "\n" + "\n".join(lines))
    parts.append(f"{note}\n{json.dumps(items, ensure_ascii=False)}")
    return "\n\n".join(parts)


def _echo_text(value: str) -> str:
    return _nfkc_without_whitespace(value)


def _has_japanese(text: str) -> bool:
    return any(unicodedata.name(ch, "").startswith(
        ("HIRAGANA LETTER ", "KATAKANA LETTER ", "CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-"))
        for ch in text)


def _has_manual_answer(element: TextElement) -> bool:
    # 번역 전 글꼴만 지정한 글은 옮길 수 있고, 이미 사람이 정한 글·원문 복원은 덮지 않는다.
    return element.auto_text is not None or (element.user_edited and element.translated_text is not None)


def _japanese_echo(original: str, raw, cleaned: str) -> bool:
    """일본어 원문 전체가 그대로 돌아온 답만 골라, 번역 안의 이름이나 일부 표기는 건드리지 않는다."""
    source = _echo_text(original)
    if not _has_japanese(source) or any(unicodedata.name(ch, "").startswith("HANGUL ") for ch in source):
        return False
    return ((isinstance(raw, str) and _echo_text(raw) == source) or _echo_text(cleaned) == source)


def _keeps_dictionary_original(original: str, dictionary) -> bool:
    # 사전이 글 전체의 원문 표기를 명시했을 때는 같은 글을 새로 그리지 않는다.
    source = _echo_text(original)
    return any(source == _echo_text(key) == _echo_text(target)
               for key, target in dictionary_terms(dictionary, [request_text(original)]))


def _echoes_original(original: str, text: str) -> bool:
    """가나·한자 없는 원문을 그대로 옮긴 답은 글자를 다시 그리지 않고 원본을 남긴다."""
    source = _echo_text(original)
    return bool(source) and not _has_japanese(source) and source.casefold() == _echo_text(text).casefold()


def _read_answer(item: dict, element: TextElement, note_excludes: bool = True) -> Optional[Tuple[str, bool]]:
    """번역이나 검토 답 한 줄의 (다듬은 번역문, 번역하지 않을 글인지) — 답으로 볼 수 없으면 None.

    번역하지 않는다는 답은 skip이 참이거나, 번역문 자리에 그 뜻의 문구나 일본어가 없는 원문을 적은 것뿐이다. 그런 표시 없이 번역문이
    비었거나 값의 모양이 다르면 답이 아니다. note_excludes가 거짓이면 글을 못 읽었다는 안내 문구도 답으로 보지 않는다."""
    raw, skip = item.get("text"), item.get("skip")
    if not isinstance(raw, (str, type(None))) or not isinstance(skip, (bool, type(None))):
        return None
    text = clean_translation(element.original_text, raw, element.furigana or ())
    excluded = (skip is True or text in _UNTRANSLATABLE_ANSWERS or _echoes_original(element.original_text, text)
                or note_excludes and _is_failure_note(" ".join((raw or "").split()),
                                                      request_text(element.original_text or "").strip()))
    return (text, excluded) if text or excluded else None


def _row_answer(rows, element: TextElement, text: str) -> Optional[List[str]]:
    """답의 rows로 번역문(text)을 줄마다 나눈 글 — 줄 수가 맞고, 이은 글자가 번역문과 같고, 나눌 줄이 둘 이상일 때만. 그 밖의
    답은 rows가 없던 것과 같이 본다 (None)."""
    source = element.source_rows
    if (not source or not isinstance(rows, list) or len(rows) != len(source) or not all(isinstance(row, str) for row in rows)
            or not letters_of(rows[0]) or letters_of("".join(rows)) != letters_of(text)):
        return None
    spoken = [row for row in rows if row.strip()]
    if len(spoken) < 2 or not all(map(letters_of, spoken)):
        return None
    parts = cut_rows(text, spoken)
    if parts is None:
        return None
    parts = iter(parts)
    return [next(parts) if row.strip() else "" for row in rows]


def _apply_translations(structured: dict, keyed_items: Dict[str, TextElement], dictionary=None, *,
                        accepted_keys=None) -> List[str]:
    """채택한 답의 번호만 돌려준다. 읽을 수 없는 답과 일본어 원문을 그대로 보낸 답은 기존의 누락 재요청에 맡긴다."""
    records = structured.get("translations") if isinstance(structured, dict) else None
    if not isinstance(records, list):
        return []
    answered = []
    accepted = set()
    unknown = 0

    def accept(key):
        answered.append(key)
        accepted.add(key)
        if accepted_keys is not None:
            accepted_keys.add(key)

    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        key = item["id"].strip()
        element = keyed_items.get(key)
        if element is None:
            unknown += 1
            continue
        if key in accepted:
            continue
        if _has_manual_answer(element):
            accept(key)
            continue
        answer = _read_answer(item, element)
        if answer is None:
            continue
        text, excluded = answer
        if not excluded and _japanese_echo(element.original_text, item["text"], text):
            if not _keeps_dictionary_original(element.original_text, dictionary):
                continue
            excluded = True
        if excluded:
            element.translated_text = element.row_texts = None
            element.translation_status = TranslationStatus.EXCLUDED
        else:
            element.translated_text = text
            element.row_texts = _row_answer(item.get("rows"), element, text)
            element.translation_status = TranslationStatus.TRANSLATED
            element.breaks_choice = None
            element.auto_text = None
        accept(key)
    if unknown:
        logger.warning(f"번역 응답에 알 수 없는 번호 {unknown}개가 있습니다")
    return answered


def pages_label(page_numbers: Sequence[int]) -> str:
    """책에서 몇 쪽인지 — 'a~b쪽', 띄엄띄엄이면 'a~b쪽 중 n쪽'."""
    numbers = sorted(set(page_numbers))
    if not numbers:
        return ""
    first, last = numbers[0], numbers[-1]
    span = f"{first}쪽" if first == last else f"{first}~{last}쪽"
    return span if len(numbers) == last - first + 1 else f"{span} 중 {len(numbers)}쪽"


def prepare_items(pages: List[PageData], page_numbers: Optional[Sequence[int]] = None,
                  spoken: Optional[set] = None) -> Dict[str, TextElement]:
    """번역할 대사(대기·실패)를 읽는 순서대로 '쪽.번호'로 모은다. 효과음·부속물·로마자만인 글·빈 판독은 여기서 번역 제외로 둔다.

    읽는 순서는 컷을 나눠 정하므로 쪽 그림(image_rgb)이 있을 때 부른다 (그림이 없으면 줄 순서). 대사마다 그림
    단서(look_cues)도 함께 모은다. spoken은 앞 묶음의 말풍선 대사에 나온 가타카나 낱말(text_filters.spoken_words) — 이 묶음의
    낱말을 더해 두고, 크게 쓴 같은 낱말을 효과음으로 거르지 않는다.
    """
    numbers = page_numbers or range(1, len(pages) + 1)
    keyed_items = KeyedItems()
    skipped = Counter()
    # 말풍선이 적은 쪽은 이번 묶음 전체의 말풍선 대사 크기로 효과음 크기를 잰다
    fallback_size = dialogue_size([b for page in pages for b in page.speech_bubbles])
    common = look_cues.common_stroke(pages)
    spoken = set() if spoken is None else spoken
    spoken |= spoken_words(b for page in pages for b in page.speech_bubbles)
    for page_number, page_data in zip(numbers, pages):
        reference = dialogue_size(page_data.speech_bubbles, fallback_size)
        freeform = {id(element) for element in page_data.freeform_texts}
        looks = look_cues.page_looks(page_data, reference, common)
        # 그림에 흩어 쓴 글씨의 조각들 — 조각만으로는 대사 같아도 원본 그대로 둔다
        scattered = set() if config.TRANSLATE_SFX else (
            split_sfx_parts(page_data.freeform_texts)
            | torn_lettering(page_data.freeform_texts, reference, config.TORN_LETTERING_LEVELS[config.ARTWORK_FILTER]))
        # 탐지 순서가 아니라 읽는 순서로 보낸다 — 앞뒤 대사가 이어져야 문맥이 산다
        for text_idx, element in enumerate(reading_order(page_data), start=1):
            if not element.needs_translation or _has_manual_answer(element):
                continue
            if not (element.original_text or "").strip():
                element.translation_status = TranslationStatus.EXCLUDED  # 읽힌 글자가 없음
                continue
            ratio = element.font_size / reference if reference and element.font_size else None
            # 숫자나 로마자로 쓴 줄을 떼고 남은 글은 간판이나 이름표의 이름이라, 가나로만 남아도 효과음으로 보지 않는다
            parted = element.style_source_box is not None
            reason = exclusion_reason(element.original_text, in_bubble=id(element) not in freeform, size_ratio=ratio,
                                      keep_sfx=config.TRANSLATE_SFX or parted, spoken=spoken)
            drawn = faint_mark(element, ratio) or spread_marks(element, config.LONE_KANA_LEVELS[config.ARTWORK_FILTER][0])
            reason = reason or ("효과음" if id(element) in scattered and not parted else "그림" if drawn
                                else "기호" if lone_dash(element) else None)
            if reason:
                element.translation_status = TranslationStatus.EXCLUDED  # 효과음·부속물은 원본 그대로 둔다
                skipped[reason] += 1
                continue
            key = f"{page_number}.{text_idx}"
            if id(element) in freeform and any(c.isdecimal() for c in element.original_text):
                from src.numeric_parts_geometry import numeric_parts
                parts = numeric_parts(page_data.image_rgb, element)
                if parts:
                    group = []
                    for index, part in enumerate(parts):
                        if numeric_label(part):
                            group.append(part)
                            continue
                        child = f"{key}.{index}"
                        keyed_items[child] = element.copy_with(original_text=part)
                        keyed_items.free.add(child)
                        if id(element) in looks:
                            keyed_items.look[child] = looks[id(element)]
                        group.append(keyed_items[child])
                    keyed_items.groups.append((element, group))
                    continue
            keyed_items[key] = element
            if id(element) in freeform:
                keyed_items.free.add(key)
            if id(element) in looks:
                keyed_items.look[key] = looks[id(element)]
    if skipped:
        logger.info("번역하지 않는 글자: " + ", ".join(f"{reason} {count}개" for reason, count in skipped.items()))
    return keyed_items


def reference_note(pages: Iterable[PageData]) -> str:
    """이미 번역해 둔 대사들을 요청에 참고로 싣는 글 — 쪽 몇 장만 다시 번역할 때 이름 표기와 말투가 책의 나머지와 어긋나지 않게.
    번역한 대사가 없으면 빈 글."""
    lines = [{"text": request_text(element.original_text), "ko": element.translated_text}
             for page in pages for element in reading_order(page)
             if element.translation_status == TranslationStatus.TRANSLATED and element.original_text and element.translated_text]
    return f"{_REFERENCE_HEADER}\n{json.dumps(lines, ensure_ascii=False)}\n\n" if lines else ""


def translate_items(session: TranslationSession, keyed_items: Dict[str, TextElement], label: str = "",
                    dictionary=None, callback: Optional[Callable] = None, should_stop=None):
    """대사 묶음 하나를 번역해 채운다. 빠진 대사는 한 번 더 요청하고, 끝내 못 받은 대사는 '실패'로 둔다.

    실패가 남은 페이지는 식자하지 않고 다음 실행에서 그 대사만 다시 요청한다. dictionary(원문 → 표기)는 요청 원문에
    나오는 항목만 붙인다. 로그인 필요 같은 실패는 그대로 올려 실행을 멈춘다.
    """
    if not keyed_items:
        return
    logger.info(f"{label or '묶음'} 대사 {len(keyed_items)}개 번역 요청 ({session.key or '대화'})...")
    heading = f"## 이번 묶음 — 책의 {label}" if label else "## 이번 묶음"

    def batch_note():
        return (f"{keyed_items.reference}{heading}\n책을 여러 번에 나눠 보냅니다. "
                "사전이 붙어 있으면 그 표기를 그대로 따르세요.")

    def ask(items, note):
        options = {"rows": True} if _asks_rows(items) else {}
        structured = _request_with_retry(session, lambda: _build_prompt(session, items, note(), dictionary),
                                         callback, should_stop, **options)
        got = _apply_translations(structured, items, dictionary, accepted_keys=answered)
        if items and not got:
            logger.warning(f"번역 응답 {len(items)}개에 채택할 답이 없습니다")

    if not isinstance(keyed_items, KeyedItems):
        keyed_items = KeyedItems(keyed_items)
    waiting = keyed_items.subset(key for key, element in keyed_items.items() if not _has_manual_answer(element))
    if not waiting:
        return
    answered, reason = set(), ""
    try:
        ask(waiting, batch_note)
        missing = waiting.subset(key for key, element in waiting.items()
                                 if key not in answered and not _has_manual_answer(element))
        if missing:
            if should_stop and should_stop():
                raise _TranslationStopped
            logger.info(f"누락된 번역 {len(missing)}개를 새 대화로 재요청: {list(missing)[:10]}")
            if callback:
                callback(ProgressEvent(
                    PipelinePhase.TRANSLATION, 0, len(missing),
                    f"누락된 번역 {len(missing)}개 재요청 중...", level=EventLevel.WARNING,
                    extras={"missing_retry": len(missing)},
                ))
            # 빠진 대사는 새 대화로 다시 보낸다 (지침·사전·빠진 대사만)
            ask(missing, batch_note)
    except (_TranslationStopped, TranslationUnavailable) as error:
        if answered:
            changed = {id(keyed_items[key]) for key in answered}
            keyed_items.join_parts(changed, fail_incomplete=False)
        if isinstance(error, TranslationUnavailable):
            raise
        return
    except Exception as e:
        # 첫 응답을 받은 뒤 빠진 항목 요청만 실패했으면 받은 번역은 그대로 둔다
        logger.error(f"번역 요청 실패 ({MAX_ATTEMPTS}회 시도)")
        reason = shorten(getattr(e, "reason", ""), 200, placeholder="…")

    failed = [key for key, element in waiting.items() if key not in answered and not _has_manual_answer(element)]
    for key in failed:
        keyed_items[key].translation_status = TranslationStatus.FAILED
    keyed_items.join_parts()
    if failed and callback:
        callback(ProgressEvent(
            PipelinePhase.TRANSLATION, len(keyed_items) - len(failed), len(keyed_items),
            f"번역하지 못한 대사가 {len(failed)}개 있습니다. ‘이어서 번역’을 누르면 그 대사만 다시 요청합니다."
            + (f" 번역 AI가 보낸 오류: {reason}" if reason else ""),
            level=EventLevel.WARNING, extras={"failed_keys": failed[:20], "reason": reason},
        ))


def _key_order(key: str):
    try:
        return tuple(map(int, key.split(".")))
    except ValueError:
        return 0, 0


_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
# 말 사이에 홀로 낀 인사·사과의 첫 글자 — 칸에 잘린 ごめん·ありがとう·すみません일 수 있다
_CUT_FRAGMENT = re.compile(r"(?<=[てで、!！?？…⋯])(?:ご|あり|すみ)(?=[一-鿿])")
# ワ↔フ 오독으로 대명사 ワシ가 フシ로 읽힌 것 (문장 첫머리·조사 앞)
_PRONOUN_MISREAD = re.compile(r"(?:^|(?<=[!！?？。、…⋯\s]))フシ(?=[はがもの])")


def _near(a: str, b: str) -> bool:
    """두 로마자 낱말이 한두 글자만 다른지 (빠짐·바뀜)."""
    a, b = a.lower(), b.lower()
    if a == b or abs(len(a) - len(b)) > 2:
        return False
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] <= 2 and previous[-1] < min(len(a), len(b)) - 1


_KATAKANA_WORD = re.compile(r"[ァ-ヺー]{2,}")
# 글자 인식이 가타카나를 모양이 닮은 한자로 읽는 것 (ロ → 口, カ → 力) — 이것을 가나로 되돌려 책의 이름과 맞춰 본다
_KANJI_LOOKALIKE = str.maketrans({"口": "ロ", "回": "ロ", "二": "ニ", "力": "カ", "夕": "タ", "工": "エ", "卜": "ト",
                                  "八": "ハ", "一": "ー"})
_KATAKANA_LOOKALIKE_WORD = re.compile(r"[ァ-ヺー口回二力夕工卜八一]{2,}")
_EXCLAIM = re.compile("[!！]")
_REASK = re.compile("[다라냐]고[?？]")  # 단정을 되묻는 말로 바꾼 꼴 (~했다고?!)
_NAME_MIN_COUNT = 3  # 이 번 이상 나온 가타카나 낱말만 '책의 이름'으로 보고 한 글자 다르게 읽힌 것을 의심한다
_NAME_MIN_KANA = 3   # 두 글자 낱말은 한 글자만 달라도 절반이 다르다 — 감탄사·흔한 말(ハイ·オイ·コレ)이 서로 닮은 것으로 걸린다


def _one_kana_off(a: str, b: str) -> bool:
    """길이가 같고(_NAME_MIN_KANA자 이상) 한 글자만 다른 가타카나 낱말인지."""
    return len(a) == len(b) >= _NAME_MIN_KANA and sum(x != y for x, y in zip(a, b)) == 1


# 말풍선 안의 긴 글인데 번역 모델이 '번역 불가'로 돌려준 줄은 한 번 더 묻는다 — 한자가 든 긴 글은 효과음이나 그림 조각보다
# 인물의 말일 때가 많다(같은 말을 여러 번 되풀이한 대사를 깨진 판독으로 보고 건너뛴다). 한자가 없으면 히라가나가 들고 같은
# 소리의 되풀이가 아닌 것만 말로 본다(가타카나나 되풀이로만 된 글은 효과음). 짧은 글(옷·모자·간판의 한자)은 책의 다른
# 말풍선에서 옮긴 말일 때만 묻고, 탐지 점수가 낮은 글(그림을 말풍선으로 잡은 것)은 묻지 않는다. 한 글자뿐인 글은 곧 이어지는
# 대사의 첫소리와 같을 때만(더듬은 말) 묻는다 — 나머지 한 글자는 효과음이나 그림과 갈리지 않는다
_SKIPPED_SPEECH_MIN_LETTERS = 8
_SKIPPED_SPEECH_MIN_SCORE = 0.7
_SKIPPED_SPEECH_KINDS = 0.5   # 한자 없는 글은 서로 다른 글자가 글자 수의 이 배를 넘어야 되풀이가 아닌 말로 본다
_HIRAGANA = re.compile("[%s-%s]" % (chr(0x3041), chr(0x3096)))
_HANGUL = re.compile("[가-힣]")
_SKIPPED_REPEAT_NOTE = "책의 다른 말풍선에서는 옮긴 말인데 번역하지 않음 — 인물이 하는 말이면 옮기기"
_SKIPPED_STUTTER_NOTE = ("말풍선에 한 글자만 있는데 번역하지 않음 — 뒤 대사 '%s'의 첫소리를 더듬은 말로 보임. 맞으면 그 번역의 첫 글자를 "
                         "따라 '%s⋯'로 옮기고, 효과음이면 그대로 두기")
_SKIPPED_SPEECH_NOTE = "말풍선 안의 긴 글인데 번역하지 않음 — 인물이 하는 말이면 옮기기(같은 말을 되풀이한 대사는 되풀이를 살려서)"


def _spoken_text(element: TextElement) -> str:
    """같은 말인지 견줄 때 쓰는, 부호를 뺀 원문."""
    return "".join(ch for ch in request_text(element.original_text) if ch.isalnum())


def _first_sound(element: TextElement) -> str:
    """대사의 첫 글자 — 후리가나가 붙은 한자로 시작하면 그 읽기의 첫 글자."""
    spoken = _spoken_text(element)
    for pair in map(_RUBY_PAIR.match, element.furigana or ()):
        if pair and spoken.startswith(pair[1]):
            return pair[2][:1]
    return spoken[:1]


def _stutter_note(key: str, letter: str, keyed_items: KeyedItems) -> Optional[str]:
    """한 글자(letter)뿐인 글이 같은 쪽에서 곧 이어지는 대사의 첫소리와 같으면 다시 물을 까닭, 아니면 None."""
    place = _key_order(key)
    later = sorted((order, other) for order, other in ((_key_order(other), other) for other in keyed_items)
                   if order[0] == place[0] and order > place)
    for _, other in later[:_CHECK_CONTEXT]:
        element = keyed_items[other]
        first = _HANGUL.search(element.translated_text or "")
        if first and _first_sound(element) == letter:
            return _SKIPPED_STUTTER_NOTE % (request_text(element.original_text), first.group())
    return None


def _skipped_speech(key: str, element: TextElement, keyed_items: KeyedItems, answered=frozenset()) -> Optional[str]:
    """번역 모델이 건너뛴 말풍선 안의 글 가운데 다시 물을 것의 까닭 — 긴 글이거나, 책의 다른 말풍선에서 옮긴 같은 말(answered)이거나,
    뒤 대사의 첫소리를 더듬은 한 글자일 때만, 아니면 None."""
    if element.translation_status != TranslationStatus.EXCLUDED or key in keyed_items.free:
        return None
    if (element.detection_score or 0.0) < _SKIPPED_SPEECH_MIN_SCORE:
        return None
    text, spoken = request_text(element.original_text), _spoken_text(element)
    letter = spoken.replace("ー", "")
    if len(letter) == 1 and _HIRAGANA.fullmatch(letter):
        return _stutter_note(key, letter, keyed_items)
    long = _letters(text) >= _SKIPPED_SPEECH_MIN_LETTERS
    if not _HANJA.search(text):
        said = _HIRAGANA.search(text) and len(set(spoken)) > _SKIPPED_SPEECH_KINDS * len(spoken)
        return _SKIPPED_SPEECH_NOTE if long and said else None
    if long:
        return _SKIPPED_SPEECH_NOTE
    return _SKIPPED_REPEAT_NOTE if spoken in answered else None


def _book_readings(keyed_items: KeyedItems) -> Dict[str, str]:
    """책의 후리가나가 알려 준, 사전과 다르게 읽고 그 소리대로 옮긴 이름 — {한자 말: 읽기}.

    같은 말에 소리가 다른 읽기가 여럿 붙었으면 가장 많은 읽기가 두 번 이상이고 다음 읽기의 두 배 이상일 때만 남긴다
    (글자 인식이 틀린 읽기가 섞인다). 그 읽기가 붙은 대사의 번역이 읽기의 소리대로 적었을 때만 남긴다 — 읽기를 보고도
    뜻이나 한자음으로 옮긴 말(뜻풀이 읽기, 한자어 용어)은 다른 대사에서도 소리대로 옮길 말이 아니다.
    """
    seen: Dict[str, Counter] = {}
    carriers: Dict[str, List[TextElement]] = {}
    for element in keyed_items.values():
        for pair in element.furigana or ():
            match = _RUBY_PAIR.match(pair)
            if match:
                seen.setdefault(match.group(1), Counter())[match.group(2)] += 1
                carriers.setdefault(match.group(1), []).append(element)
    readings = {}
    for base, counter in seen.items():
        by_sound = Counter()
        for reading, count in counter.items():
            by_sound[loose_sound(reading)] += count
        ranked = by_sound.most_common(2)
        if len(ranked) > 1 and not (ranked[0][1] >= 2 and ranked[0][1] >= 2 * ranked[1][1]):
            continue
        reading = max((r for r in counter if loose_sound(r) == ranked[0][0]), key=lambda r: counter[r])
        if (is_own_reading(carriers[base][0].original_text or "", base, reading)
                and any(sounds_like(element.translated_text, reading) for element in carriers[base]
                        if element.translation_status == TranslationStatus.TRANSLATED and element.translated_text)):
            readings[base] = reading
    return readings


def _split_name_notes(done: Dict[str, TextElement], own_readings: Dict[str, str],
                      dictionary=None) -> Tuple[Dict[str, str], Dict[str, str]]:
    """소리대로 옮긴 이름이 책에서 두 표기로 갈렸을 때, 책의 표기와 다르게 적은 대사의 까닭과 {원문의 말: 책의 표기} —
    사전에 있는 말은 뺀다."""
    readings = {}
    for element in done.values():
        for pair in element.furigana or ():
            match = _RUBY_PAIR.match(pair)
            if match and _HIRAGANA.search(match.group(2)):
                readings.setdefault(match.group(1), Counter())[match.group(2)] += 1
    readings = {base: counter.most_common(1)[0][0] for base, counter in readings.items()}
    order = sorted(done, key=_key_order)
    lines = [(key, request_text(done[key].original_text), done[key].translated_text) for key in order]
    notes, spellings = {}, {}
    for split in split_spellings(lines, readings, own_readings, lambda word: dictionary_reading(word, word)):
        if dictionary_terms(dictionary, [split.source]):
            continue
        spellings[split.source] = split.spelling
        for key, other in split.others.items():
            notes.setdefault(key, f"'{split.source}'를 이 책의 다른 대사에서는 '{split.spelling}'({split.count}번)로 적었는데 "
                                  f"여기서는 '{other}' — 같은 이름이면 '{split.spelling}'로")
    return notes, spellings


def _split_term_notes(done: Dict[str, TextElement], batches: Sequence[Iterable[str]], spellings: Dict[str, str],
                      dictionary=None) -> Dict[str, Tuple[str, TermSplit]]:
    """번역 묶음마다 다르게 옮긴 용어·호칭 — 책의 표기를 쓰지 않은 대사의 (까닭, 갈린 말). 사전에 있는 말과, 갈린 이름으로 이미 찾은
    말(spellings)인데 책의 표기를 다르게 고른 것은 뺀다."""
    batch_of = {key: number for number, keys in enumerate(batches) for key in keys}
    lines = []
    for key in sorted(done, key=_key_order):
        element = done[key]
        if key in batch_of:
            readings = dict(match.groups() for match in map(_RUBY_PAIR.match, element.furigana or ()) if match)
            lines.append(TermLine(key, batch_of[key], normalize_source(request_text(element.original_text)),
                                  " ".join(element.translated_text.split()), readings))
    notes = {}
    for split in split_terms(lines):
        if dictionary_terms(dictionary, [split.source]) or any(
                (source in split.source or split.source in source) and spelling != split.spelling
                for source, spelling in spellings.items()):
            continue
        for key in split.keys:
            written = f"'{split.other}'" if split.other in done[key].translated_text else "다른 말"
            near = done[min(split.using, key=lambda other: abs(_key_order(other)[0] - _key_order(key)[0]))]
            notes.setdefault(key, (f"'{split.source}'를 이 책의 다른 대사에서는 '{split.spelling}'({split.count}번)로 옮겼는데 "
                                   f"여기서는 {written} — 같은 것을 가리키면 '{split.spelling}'로. 가까운 대사: "
                                   f"{request_text(near.original_text)} → {near.translated_text}", split))
    return notes


def check_notes(keyed_items: KeyedItems, dictionary=None) -> Dict[str, List[str]]:
    """번역을 마친 대사 가운데 프로그램이 찾을 수 있는 틀림 의심 — {id: [까닭, ...]}.

    책에 더 자주 나온 로마자·가타카나 이름과 한두 글자만 다르게 읽힌 낱말, 가타카나를 닮은 한자로 읽힌 이름,
    칸에 잘린 말의 첫 글자(ご·あり·すみ), 대명사 오독(フシ), 원문은 느낌표뿐인데 되묻는 말이 된 번역, 번역문에 남은
    일본 글자·한자, 원문에 사전 원문이 나오는데 사전 표기를 쓰지 않은 번역, 책의 다른 대사에서 후리가나로 읽혀 그 소리대로
    옮긴 이름(_book_readings)이 후리가나 없이 나왔는데 그 소리로 옮기지 않은 번역, 소리대로 옮긴 이름이 책에서 두 표기로
    갈린 것(_split_name_notes), 번역 묶음마다 다르게 옮긴 용어·호칭(_split_term_notes). 번역한 대사와, 번역 모델이 건너뛴
    말풍선 안의 긴 글과 다른 말풍선에서 옮긴 같은 말(_skipped_speech)을 본다.
    """
    notes: Dict[str, List[str]] = {}
    own_readings = _book_readings(keyed_items)
    done = {key: element for key, element in keyed_items.items()
            if element.translation_status == TranslationStatus.TRANSLATED and element.translated_text}
    where: Dict[str, List[str]] = {}
    for key, element in keyed_items.items():
        text = request_text(element.original_text)
        for word in _LATIN_WORD.findall(text) + _KATAKANA_WORD.findall(text):
            where.setdefault(word, []).append(key)
    for word, keys in where.items():
        if word[0].isascii():
            better = [other for other, other_keys in where.items() if len(other_keys) > len(keys) and _near(word, other)]
        else:
            better = [other for other, other_keys in where.items() if not other[0].isascii()
                      and len(other_keys) >= max(_NAME_MIN_COUNT, 2 * len(keys)) and _one_kana_off(word, other)]
        if better:
            best = max(better, key=lambda other: len(where[other]))
            for key in keys:
                notes.setdefault(key, []).append(f"'{word}'는 책에 {len(where[best])}번 나온 '{best}'를 잘못 읽은 것일 수 있음")
    names = {word for word, keys in where.items() if not word[0].isascii() and len(keys) >= 2}
    for key, element in done.items():
        text = request_text(element.original_text)
        for word in _KATAKANA_LOOKALIKE_WORD.findall(text):
            fixed = word.translate(_KANJI_LOOKALIKE)
            if fixed != word and fixed in names and _KATAKANA_WORD.fullmatch(fixed):
                notes.setdefault(key, []).append(f"'{word}'는 책에 나온 이름 '{fixed}'를 닮은 한자로 잘못 읽은 것일 수 있음")
        fragment = _CUT_FRAGMENT.search(text)
        if fragment:
            notes.setdefault(key, []).append(f"'{fragment.group()}'는 칸에 잘린 말의 첫 글자일 수 있음 — 확실하면 되살려 옮기기")
        misread = _PRONOUN_MISREAD.search(text)
        if misread:
            notes.setdefault(key, []).append(f"'{misread.group()}'는 1인칭 대명사 ワシ를 잘못 읽은 것일 수 있음")
        if (_REASK.search(element.translated_text) and not _QUESTION.search(element.original_text or "")
                and _EXCLAIM.search(element.original_text or "")):
            notes.setdefault(key, []).append("원문은 느낌표뿐인데 번역이 되묻는 말('~다고?')이 됨 — 원문이 단정이면 단정으로")
        if KANA.search(element.translated_text):
            notes.setdefault(key, []).append("번역에 일본 글자가 남음 — 한국어 표기로")
        if _HANJA.search(element.translated_text):
            notes.setdefault(key, []).append("번역에 한자가 남음 — 한국어로 옮기기")
        listed = dictionary_terms(dictionary, [text])
        for source, target in listed:
            if target not in element.translated_text:
                notes.setdefault(key, []).append(f"사전 표기를 따르지 않음 — '{source}'는 '{target}'로")
        for base, reading in own_readings.items():
            if (term_appears(text, base) and not any(base in source for source, _ in listed)
                    and not any(pair.startswith(base + "(") for pair in element.furigana or ())
                    and not sounds_like(element.translated_text, reading)):
                notes.setdefault(key, []).append(
                    f"'{base}'는 이 책의 다른 대사에서 후리가나 '{reading}'로 읽혀 그 소리대로 옮긴 이름 — 여기서 다른 소리로 "
                    "옮겼으면 그 읽기대로")
    split_names, spellings = _split_name_notes(done, own_readings, dictionary)
    split_words = _split_term_notes(done, keyed_items.batches, spellings, dictionary)
    for key, note in split_names.items():
        notes.setdefault(key, []).append(note)
    keyed_items.splits = {key: split for key, (_, split) in split_words.items() if key not in notes}
    for key, (note, _) in split_words.items():
        if key not in split_names:  # 한 대사에는 갈린 까닭 하나만
            notes.setdefault(key, []).append(note)
    flagged ={key: reasons for key, reasons in notes.items() if key in done}
    answered = {_spoken_text(element) for key, element in done.items() if key not in keyed_items.free}
    for key, element in keyed_items.items():
        note = _skipped_speech(key, element, keyed_items, answered)
        if note:
            flagged[key] = [note]
    return flagged


def _check_prompt(session: TranslationSession, keyed_items: KeyedItems, flagged: Dict[str, List[str]],
                  dictionary=None) -> str:
    """의심 대사만 앞뒤 대사와 함께 싣는다 (앞뒤는 같은 쪽에서 읽는 순서로 _CHECK_CONTEXT개씩)."""
    order = sorted(keyed_items, key=_key_order)
    position = {key: i for i, key in enumerate(order)}

    def neighbours(key, step):
        page, found, i = _key_order(key)[0], [], position[key] + step
        while 0 <= i < len(order) and len(found) < _CHECK_CONTEXT and _key_order(order[i])[0] == page:
            element = keyed_items[order[i]]
            found.append({"text": request_text(element.original_text), "ko": element.translated_text or ""})
            i += step
        return found[::-1] if step < 0 else found

    items = []
    for key in sorted(flagged, key=_key_order):
        element = keyed_items[key]
        item = _item(key, element, key in keyed_items.free)
        item["ko"] = element.translated_text or ""
        for side, step in (("before", -1), ("after", 1)):
            context = neighbours(key, step)
            if context:
                item[side] = context
        item["why"] = flagged[key]
        items.append(item)
    parts = [session.system_prompt, _CHECK_INSTRUCTION]
    lines = dictionary_lines(dictionary, (request_text(keyed_items[key].original_text) for key in flagged))
    if lines:
        parts.append(_DICTIONARY_HEADER + "\n" + "\n".join(lines))
    parts.append("## 확인할 대사\n" + json.dumps(items, ensure_ascii=False))
    return "\n\n".join(parts)


def check_items(session: TranslationSession, keyed_items: KeyedItems, prompt: str,
                limit_sec: int = CHECK_LIMIT_SEC) -> Optional[dict]:
    """의심 대사를 한 번 보내 고칠 항목만 받는다 — 곁가지 요청이라 생각을 짧게(SIDE_EFFORT) 하고, limit_sec 안에
    못 받거나 실패하면 다시 묻지 않고 None (지금 번역을 그대로 쓴다)."""
    logger.info(f"의심 대사 {len(keyed_items)}개 확인 요청 ({session.key or '대화'})...")
    session.effort = SIDE_EFFORT
    try:
        return session.request(prompt, review=True, limit_sec=limit_sec)
    except TranslationTimeout:
        logger.warning(f"의심 대사 확인이 {limit_sec}초 안에 오지 않아 지금 번역을 그대로 씁니다")
    except Exception as e:  # noqa: BLE001 — 확인은 다듬기일 뿐, 실패해도 번역은 멈추지 않는다
        logger.warning("의심 대사 확인을 받지 못해 지금 번역을 그대로 씁니다")
    return None


_SENTENCE = re.compile(r"[^.!?。！？⋯…]*[^\s.!?。！？⋯…][^.!?。！？⋯…]*(?:[.!?。！？⋯…]+|$)")
_PUNCT_OR_SPACE = re.compile(r"[\s.,!?。、！？⋯…~〜ー—\-・「」『』()（）'\"“”‘’☆★♡♪]")


def _sentences(text: str) -> int:
    return len(_SENTENCE.findall(text or ""))


def _letters(text: str) -> int:
    return len(_PUNCT_OR_SPACE.sub("", text or ""))


def _adds_content(original: str, before: str, after: str) -> bool:
    """고침이 원문에 없는 말을 덧붙였는지 — 문장이 원문·원래 번역보다 늘었거나, 원래 번역이 원문만큼 긴데
    고친 번역이 훨씬 길어졌으면 뜻을 더한 것으로 본다 (빠진 뜻을 채운 고침은 원래 번역이 짧다)."""
    grown = _letters(after) - _letters(before)
    # 잘려 읽힌 말(ご… → ごめん)을 되살리면 짧은 문장이 하나 는다 — 글자가 거의 늘지 않았으면 받는다
    if _sentences(after) > max(_sentences(before), _sentences(original)) and grown > 2:
        return True
    full = _letters(before) >= 0.6 * _letters(original)
    return full and grown > max(4, 0.35 * _letters(before))


_QUESTION = re.compile("[?？]")
# 대명사를 소리대로 적은 말 ('와시는', '오레가') — 말투 대신 소리로 바꾼 고침은 받지 않는다
_PRONOUN_SOUND = re.compile("(?<![가-힣])(?:" + "|".join(sorted(_PRONOUN_TARGETS, key=len, reverse=True))
                            + ")(?=[는가를도의야이랑한]|[^가-힣]|$)")


def _adds_question(original: str, before: Optional[str], after: str) -> bool:
    """원문·원래 번역에 없던 물음표를 고침이 붙였는지 — 단정·외침이 되묻는 말로 바뀐다."""
    return bool(_QUESTION.search(after)) and not _QUESTION.search(original or "") and not _QUESTION.search(before or "")


def apply_review(structured: dict, keyed_items: KeyedItems, dictionary=None, may_exclude: bool = True,
                 label: str = "의심 대사 확인") -> List[tuple]:
    """확인 응답(고칠 항목만)을 대사에 채운다. 고친 (id, 전, 후, 이유) 목록을 돌려준다.

    보낸 대사(번역함·번역 안 함)만 고친다. 원래 번역보다 훨씬 길어진 답은 말풍선에 안 들어가므로 받지 않고,
    문장이 늘었거나 원문만큼 길던 번역이 크게 불어난 고침은 원문에 없는 말을 더한 것으로 보아 받지 않는다.
    원문에 없는 물음표를 붙이거나, 대명사를 소리대로 적은 고침도 받지 않는다. 원문에 있는 사전 표기를 빼는 답은 고침이든 '번역 안 함'이든
    받지 않는다.
    묶음마다 갈린 말 때문에만 다시 물은 대사는 그 말만 책의 표기로 바꾼 고침만 받는다 (term_splits.keeps_rest).
    may_exclude가 False면 번역한 대사를 '번역 안 함'으로 돌리는 답은 받지 않는다. label은 받지 않은 고침을 적을 때
    붙이는 단계 이름.
    """
    changes = []
    fixes = structured.get("fixes") if isinstance(structured, dict) else None
    for item in fixes if isinstance(fixes, list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        key = item["id"].strip()
        element = keyed_items.get(key)
        if (element is None or _has_manual_answer(element) or
                element.translation_status not in (TranslationStatus.TRANSLATED, TranslationStatus.EXCLUDED)):
            continue
        before = element.translated_text if element.translation_status == TranslationStatus.TRANSLATED else None
        reason = " ".join(str(item.get("reason") or "").split())
        answer = _read_answer(item, element, note_excludes=False)  # 못 읽었다는 문구로 있는 번역을 지우지 않는다
        if answer is None:
            continue
        text, excluded = answer
        if text and text == before:
            continue  # 지금 번역을 그대로 적은 답은 두겠다는 뜻이다 — skip이 함께 와도 번역 안 함으로 돌리지 않는다
        # 새로 번역하는 글자는 원문 길이로, 고치는 번역은 원래 번역 길이로 잰다
        limit = (len(before) * 1.6 + 6) if before is not None else (len(element.original_text or "") * 2 + 6)
        dropped = [target for _, target in (dictionary_terms(dictionary, [request_text(element.original_text)])
                                            if before else [])
                   if target in before and (excluded or target not in text)]
        if dropped:
            logger.info(f"번역 검토: 사전 표기 {len(dropped)}개를 뺀 답은 받지 않습니다")
            continue
        if excluded:
            if before is None or not may_exclude:
                continue
            element.translated_text = None
            element.translation_status = TranslationStatus.EXCLUDED
            changes.append((key, before, None, reason))
        elif len(text) <= limit:
            if _japanese_echo(element.original_text, item["text"], text):
                continue
            if before is not None and _adds_content(element.original_text or "", before, text):
                logger.info("번역 검토: 원문에 없는 말을 더한 고침은 받지 않습니다")
                continue
            if _adds_question(element.original_text, before, text):
                logger.info("번역 검토: 원문에 없는 물음표를 붙인 고침은 받지 않습니다")
                continue
            split = keyed_items.splits.get(key)
            if split and before and not keeps_rest(before, text, split):
                logger.info("번역 검토: 갈린 말을 맞추면서 다른 곳까지 바꾼 고침은 받지 않습니다")
                continue
            if _PRONOUN_SOUND.search(text) and not _PRONOUN_SOUND.search(before or ""):
                logger.info("번역 검토: 대명사를 소리대로 옮긴 고침은 받지 않습니다")
                continue
            element.translated_text = text
            element.translation_status = TranslationStatus.TRANSLATED
            element.breaks_choice = None
            element.auto_text = None
            changes.append((key, before, text, reason))
    return changes


def polish_items(session: TranslationSession, keyed_items: KeyedItems, dictionary=None,
                 limit_sec: int = POLISH_LIMIT_SEC) -> List[tuple]:
    """번역을 마친 묶음을 한 번 더 읽혀 번역한 티가 나는 대사만 고친다 — 고친 (id, 전, 후, 이유) 목록.

    번역된 대사만 읽는 순서대로 보내고(원문·지금 번역), 고치자는 답은 apply_review의 안전장치를 거쳐 채운다 — 다듬기는
    번역할지를 바꾸지 않는다. limit_sec 안에 못 받거나 실패하면 다시 묻지 않고 빈 목록 (받은 번역을 그대로 쓴다).
    """
    if not isinstance(keyed_items, KeyedItems):
        keyed_items = KeyedItems(keyed_items)
    done = keyed_items.subset(key for key, element in keyed_items.items()
                              if element.translation_status == TranslationStatus.TRANSLATED and element.translated_text)
    if not done:
        return []
    items = []
    for key, element in done.items():
        item = {"id": key, "text": request_text(element.original_text), "ko": element.translated_text}
        if key in done.free:
            item["free"] = True
        items.append(item)
    parts = [session.system_prompt, _POLISH_INSTRUCTION]
    lines = dictionary_lines(dictionary, (item["text"] for item in items))
    if lines:
        parts.append(_DICTIONARY_HEADER + "\n" + "\n".join(lines))
    parts.append("## 다듬을 대사\n" + json.dumps(items, ensure_ascii=False))
    logger.info(f"번역 다듬기 — 대사 {len(done)}개를 다시 읽습니다 ({session.key or '대화'})...")
    session.effort = POLISH_EFFORT
    try:
        structured = session.request("\n\n".join(parts), review=True, limit_sec=limit_sec)
    except TranslationTimeout:
        logger.warning(f"번역 다듬기가 {limit_sec}초 안에 오지 않아 받은 번역을 그대로 씁니다")
        return []
    except Exception as e:  # noqa: BLE001 — 다듬기일 뿐, 실패해도 번역은 멈추지 않는다
        logger.warning("번역 다듬기를 받지 못해 받은 번역을 그대로 씁니다")
        return []
    changes = apply_review(structured, done, dictionary, may_exclude=False, label="번역 다듬기")
    keyed_items.join_parts()
    for key, old, new, reason in changes:
        logger.info("번역 다듬기를 적용했습니다")
    return changes


def request_shorter(session: TranslationSession, items: List[dict], dictionary=None,
                    limit_sec: int = SHORTEN_LIMIT_SEC) -> Tuple[Dict[str, List[str]], dict]:
    """배치가 어려운 말풍선 대사들의 짧은 대안을 한 번에 받는다 — ({id: [대안, ...]}, {status, seconds}).

    곁가지 요청이라 생각을 짧게(SIDE_EFFORT) 하고, limit_sec 안에 못 받거나 실패하면 다시 묻지 않고 빈 dict
    (status: timeout·failed) — 지금 번역을 그대로 쓴다.
    items: {id, element(TextElement), before(앞 대사 목록), after(뒤 대사 목록), max_chars_per_line, max_lines, about_chars}
    """
    if not items:
        return {}, {"status": "ok", "seconds": 0.0}
    payload = []
    for item in items:
        element = item["element"]
        entry = _item(item["id"], element, False)
        entry["ko"] = element.translated_text or ""
        for side in ("before", "after"):
            if item.get(side):
                entry[side] = item[side]
        for field in ("max_chars_per_line", "max_lines", "about_chars"):
            entry[field] = item[field]
        payload.append(entry)
    parts = [session.system_prompt, _SHORTEN_INSTRUCTION]
    lines = dictionary_lines(dictionary, (request_text(item["element"].original_text) for item in items))
    if lines:
        parts.append(_DICTIONARY_HEADER + "\n" + "\n".join(lines))
    parts.append("## 줄일 대사\n" + json.dumps(payload, ensure_ascii=False))
    prompt = "\n\n".join(parts)
    logger.info(f"말풍선에 맞춘 짧은 번역 {len(items)}개 요청 ({session.key or '대화'})...")
    session.effort = SIDE_EFFORT
    started = time.time()
    try:
        structured = session.request(prompt, shorten=True, limit_sec=limit_sec)
    except TranslationTimeout:
        logger.warning(f"짧은 번역이 {limit_sec}초 안에 오지 않아 지금 번역을 그대로 씁니다")
        return {}, {"status": "timeout", "seconds": round(time.time() - started, 1)}
    except Exception as e:  # noqa: BLE001 — 다듬기일 뿐, 실패하면 지금 번역을 그대로 쓴다
        logger.warning("짧은 번역을 받지 못해 지금 번역을 그대로 씁니다")
        return {}, {"status": "failed", "seconds": round(time.time() - started, 1)}
    known = {item["id"]: item["element"] for item in items}
    out: Dict[str, List[str]] = {}
    for entry in (structured or {}).get("alternatives", []) or []:
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("id", "")).strip()
        element = known.get(key)
        if element is None:
            continue
        manual = _has_manual_answer(element)
        texts = [
            (_clean_translation_text(element.original_text, text, element.furigana or (), dash_period=False)[0]
             if manual else clean_translation(element.original_text, text, element.furigana or ()))
            for text in (entry.get("texts") or []) if isinstance(text, str)
        ]
        out[key] = [text for text in texts if text]
    return out, {"status": "ok", "seconds": round(time.time() - started, 1)}


_POLITE_END = re.compile(r"(?:요|니다|니까|세요|죠)[\s!?！？.。⋯…~〜—\-]*$")
_SHORTER_MIN_SHARE = 0.6  # 짧은 대안은 지금 번역 글자 수의 이 비율 이상을 남긴다


def confirm_shorter(session: TranslationSession, items: List[dict],
                    limit_sec: int = CONFIRM_LIMIT_SEC) -> Tuple[Optional[Dict[str, bool]], dict]:
    """새 낱말을 들여온 짧은 대안들이 원문 뜻을 지키는지 한 번에 묻는다 — ({id: OK인지}, {status, seconds}).

    번역 지침 없이 확인 지침과 항목만 보내고 생각을 짧게(SIDE_EFFORT) 한다. limit_sec 안에 못 받거나 실패하면
    다시 묻지 않고 None (status: timeout·failed) — 확인이 필요한 대안은 쓰지 않는다.
    items: {id, element(TextElement — 원문·지금 번역), short(줄인 번역)}. 답이 없거나 OK가 아닌 항목은 NG로 본다.
    """
    if not items:
        return {}, {"status": "ok", "seconds": 0.0}
    payload = [{"id": item["id"], "text": request_text(item["element"].original_text),
                "ko": item["element"].translated_text or "", "short": item["short"]} for item in items]
    prompt = "\n\n".join([_CONFIRM_INSTRUCTION, "## 확인할 번역\n" + json.dumps(payload, ensure_ascii=False)])
    logger.info(f"줄인 번역 {len(items)}개 뜻 확인 요청 ({session.key or '대화'})...")
    session.effort = SIDE_EFFORT
    started = time.time()
    try:
        structured = session.request(prompt, confirm=True, limit_sec=limit_sec)
    except TranslationTimeout:
        logger.warning(f"줄인 번역 확인이 {limit_sec}초 안에 오지 않아 새 낱말이 든 대안은 쓰지 않습니다")
        return None, {"status": "timeout", "seconds": round(time.time() - started, 1)}
    except Exception as e:  # noqa: BLE001 — 확인을 못 받으면 확인이 필요한 대안은 쓰지 않는다
        logger.warning("줄인 번역 확인을 받지 못해 새 낱말이 든 대안은 쓰지 않습니다")
        return None, {"status": "failed", "seconds": round(time.time() - started, 1)}
    verdicts = {str(v.get("id", "")).strip(): str(v.get("verdict", "")).strip().upper().startswith("OK")
                for v in (structured or {}).get("verdicts", []) or [] if isinstance(v, dict)}
    return ({item["id"]: verdicts.get(item["id"], False) for item in items},
            {"status": "ok", "seconds": round(time.time() - started, 1)})


def request_break_marks(session: TranslationSession, texts: Dict[str, str],
                        limit_sec: int = BREAK_LIMIT_SEC) -> Tuple[Dict[str, str], dict]:
    """번역문들의 끊어 읽기 표시를 한 번에 받는다 — ({id: 표시를 넣은 글}, {status, seconds}).

    번역 지침 없이 표시 지침과 번역문만 보내고 생각을 짧게(SIDE_EFFORT) 한다. 글자가 달라진 답과 답이 없는 글은 돌려주지
    않는다. 끊을 자리가 없다고 답한 글은 받은 글 그대로 돌려준다. limit_sec 안에 못 받거나 실패하면 다시 묻지 않고 빈 dict
    (status: timeout·failed). 번역 CLI를 쓸 수 없는 실패는 그대로 올린다.
    """
    if not texts:
        return {}, {"status": "ok", "seconds": 0.0}
    payload = [{"id": key, "text": text} for key, text in texts.items()]
    prompt = "\n\n".join([_BREAK_INSTRUCTION, "## 번역문\n" + json.dumps(payload, ensure_ascii=False)])
    logger.info(f"끊어 읽기 표시 {len(texts)}개 요청 ({session.key or '대화'})...")
    session.effort = SIDE_EFFORT
    started = time.time()
    try:
        structured = session.request(prompt, limit_sec=limit_sec)
    except TranslationUnavailable:
        raise
    except TranslationTimeout:
        logger.warning(f"끊어 읽기 표시가 {limit_sec}초 안에 오지 않아 이 묶음은 표시 없이 둡니다")
        return {}, {"status": "timeout", "seconds": round(time.time() - started, 1)}
    except Exception as e:  # noqa: BLE001 — 다듬기일 뿐, 실패하면 표시 없이 둔다
        logger.warning("끊어 읽기 표시를 받지 못해 이 묶음은 표시 없이 둡니다")
        return {}, {"status": "failed", "seconds": round(time.time() - started, 1)}
    out: Dict[str, str] = {}
    changed = 0
    for item in (structured or {}).get("translations", []) or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("id", "")).strip()
        if key not in texts or not isinstance(item.get("text"), str):
            continue
        plain, marked_gaps = split_break_marks(item["text"])
        marked = mark_breaks(texts[key], marked_gaps) if plain == texts[key] else None
        if marked is None:
            changed += 1
        else:
            out[key] = marked
    if changed:
        logger.info(f"끊어 읽기 표시: 글자가 달라진 답 {changed}개는 버렸습니다")
    return out, {"status": "ok", "seconds": round(time.time() - started, 1)}


def acceptable_shorter(element: TextElement, text: str, dictionary=None) -> bool:
    """짧은 대안이 지금 번역의 뜻·표기를 지키는지 — 더 길거나, 물음표·문장·대명사 소리를 더했거나, 존댓말을 반말로 줄였거나,
    사전 표기를 뺐으면 아님. 지금 번역에 없는 낱말을 들여온 대안은 여기서 거르지 않고 new_words로 확인 요청에 올린다."""
    before = element.translated_text or ""
    if not text or text == before or _letters(text) > _letters(before):
        return False
    if _letters(text) < _SHORTER_MIN_SHARE * _letters(before):
        return False  # 이만큼 넘게 줄인 대안은 뜻(되풀이·부르는 말·맞장구)을 뺀 것으로 본다
    if _adds_content(element.original_text or "", before, text) or _adds_question(element.original_text, before, text):
        return False
    if _PRONOUN_SOUND.search(text) and not _PRONOUN_SOUND.search(before):
        return False
    if _POLITE_END.search(before) and not _POLITE_END.search(text):
        return False  # 존댓말을 반말로 줄였다
    for _, target in dictionary_terms(dictionary, [request_text(element.original_text)]):
        if target in before and target not in text:
            return False
    return True


# 짧은 대안의 낱말이 지금 번역에서 왔는지(새 낱말이 있으면 번역기에 뜻 확인을 한 번 더 받는다) — 형태소 분석기 없이 어절 머리(두 글자 어절은 첫 글자, 세 글자 이상은 첫
# 두 글자 = 대개 체언·용언 어간)가 지금 번역(띄어쓰기·부호 뺀 글)에 있는지 본다. 흔한 준말은 본말로도 찾는다
_CONTRACTIONS = {
    "얘": ("이야",), "뭐": ("무엇", "무슨"), "뭔": ("무슨", "무엇", "뭐"), "뭘": ("무엇", "무얼", "뭐"),
    "거": ("것", "걸", "건", "게"), "건": ("것", "거"), "걸": ("것", "거"), "게": ("것", "거"),
    "넌": ("너",), "난": ("나",), "전": ("저",), "맘": ("마음",), "젤": ("제일",), "좀": ("조금",),
    "둘": ("두",), "셋": ("세",), "넷": ("네",), "어찌": ("어떻", "어떡"), "그리": ("그렇",), "이리": ("이렇",),
    "저리": ("저렇",), "근데": ("그런데",),
}
_CONNECTIVES = {"근데", "그런데", "하지만", "그래서", "그리고", "그럼", "그러니까"}
_HANGUL_RUN = re.compile("[가-힣]+")


def _head_in(head: str, base: str) -> bool:
    """어절 머리가 base에 있는지 — 받침 없는 글자는 받침이 붙은 꼴과도 맞는다 (소리 ↔ 소릴, 되나 ↔ 될)."""
    for i in range(len(base) - len(head) + 1):
        for j, ch in enumerate(head):
            other = base[i + j]
            if ch == other:
                continue
            no_final = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 0
            if no_final and "가" <= other <= "힣" and ord(other) - (ord(other) - 0xAC00) % 28 == ord(ch):
                continue
            break
        else:
            return True
    return False


def new_words(before: str, text: str) -> List[str]:
    """짧은 대안(text)에서 지금 번역(before)에 없는 낱말 목록."""
    base = re.sub(r"[^0-9A-Za-z가-힣]", "", before or "").lower()
    found = []
    for token in (text or "").split():
        core = re.sub(r"[^0-9A-Za-z가-힣]", "", token).lower()
        if not core:
            continue
        run = _HANGUL_RUN.match(core)
        if not run:  # 숫자·로마자로 시작하는 낱말은 그대로 있어야 한다
            head = re.match(r"[0-9a-z]+", core).group()
            if head not in base:
                found.append(token)
            continue
        word = run.group()
        if word in _CONNECTIVES:
            continue
        head = word if len(word) == 1 else word[:1] if len(word) == 2 else word[:2]
        if word in base or _head_in(head, base):
            continue
        if any(alt in base for key in (word, head) for alt in _CONTRACTIONS.get(key, ())):
            continue
        found.append(token)
    return found


class TranslationPool:
    """번역 요청을 여러 개 동시에 돌리는 창구 — 요청은 뒤에서 돈다.

    요청마다 새 대화를 열고 해당 묶음과 지침, 그 묶음 원문에 나오는 사전 항목(dictionary: 원문 → 표기)을 전달한다.
    """

    def __init__(self, session_factory: Callable[[], TranslationSession], size: int, dictionary=None,
                 callback: Optional[Callable] = None, should_stop: Optional[Callable[[], bool]] = None):
        self.size = max(1, int(size))  # 동시에 도는 요청 수
        self.dictionary = dictionary or {}
        self.reading = False  # 그래픽카드가 아직 쪽을 읽는 중인지 — 알림에 실어 화면이 단계를 헷갈리지 않게 한다
        self.submitted = 0
        self.finished = 0
        self.busy_seconds = 0.0  # 요청들이 답을 기다린 시간의 합 (동시에 돌아 실제 걸린 시간보다 길다)
        self.polished = 0        # 번역 다듬기가 고친 대사 수
        self.polish_seconds = 0.0  # 번역 다듬기 답을 기다린 시간의 합 (busy_seconds에 들어 있다)
        self._factory = session_factory
        self._callback = callback or (lambda event: None)
        self._should_stop = should_stop or (lambda: False)
        self._lock = threading.Lock()
        self._started = 0
        self._executor = ThreadPoolExecutor(max_workers=self.size, thread_name_prefix="agy")

    def check(self):
        """번역 CLI와 지침을 미리 확인한다 — 못 찾으면 쪽을 읽기 전에 알린다."""
        session = self._factory()
        logger.info("번역 CLI 준비: %s (model=%s, effort=%s) · 요청은 동시에 %d개까지",
                    getattr(session, "name", "번역 CLI"), session.model or "기본",
                    session.effort or "기본", self.size)
        session.close()

    def progress(self) -> dict:
        """화면 알림에 싣는 번역 진행 — 보낸 요청 수, 받은 요청 수, 쪽을 읽는 중인지."""
        with self._lock:
            return {"requests_done": self.finished, "requests_total": self.submitted, "reading": self.reading}

    def _notify(self, event: ProgressEvent):
        event.extras = {**self.progress(), **(event.extras or {})}
        self._callback(event)

    def submit(self, keyed_items: Dict[str, TextElement], label: str) -> Future:
        """대사 묶음을 뒤에서 번역한다. 결과는 대사에 바로 채워지고, 돌려준 Future로 끝났는지 본다."""
        with self._lock:
            self.submitted += 1
        return self._executor.submit(self._run, keyed_items, label)

    def _run(self, keyed_items, label):
        if self._should_stop():
            # 멈춰 달라고 했으면 보내지 않는다 — 대사는 대기로 남아 다음 실행에서 요청한다
            with self._lock:
                self.finished += 1
            return False
        with self._lock:
            self._started += 1
            key = f"r{self._started}"
        started = time.perf_counter()
        session = None
        try:
            session = self._factory()
            session.key = key
            translate_items(session, keyed_items, label=label, dictionary=self.dictionary,
                            callback=self._notify, should_stop=self._should_stop)
            if config.POLISH_TRANSLATION and not self._should_stop():
                self._polish(keyed_items, label, key)
        finally:
            if session is not None:
                session.close()
            with self._lock:
                self.finished += 1
                self.busy_seconds += time.perf_counter() - started
        progress = self.progress()
        # 묶음의 대사를 하나도 못 받았는지 — 몇 줄이 빠진 것과 달리 번역 AI가 답하지 않는 상태(사용량 한도, 연결 끊김)다
        failed = bool(keyed_items) and all(element.translation_status == TranslationStatus.FAILED
                                           for element in keyed_items.values())
        self._notify(ProgressEvent(
            PipelinePhase.TRANSLATION, progress["requests_done"], progress["requests_total"],
            f"{label} 번역을 받았습니다 ({progress['requests_done']}/{progress['requests_total']})",
            extras={"batch_failed": failed},
        ))
        return True

    def _polish(self, keyed_items, label, key):
        """받은 묶음의 번역을 새 대화로 한 번 더 읽혀 다듬는다 (polish_items) — 묶음의 요청이 끝나기 전에 마친다."""
        self._notify(ProgressEvent(PipelinePhase.TRANSLATION, self.finished, self.submitted,
                                   f"{label} 번역을 다듬는 중..."))
        started = time.perf_counter()
        changes, session = [], None
        try:
            session = self._factory()
            session.key = f"{key} 다듬기"
            changes = polish_items(session, keyed_items, self.dictionary)
        except Exception as e:  # noqa: BLE001 — 다듬기일 뿐, 실패해도 받은 번역을 그대로 쓴다
            logger.warning("번역 다듬기를 하지 못해 받은 번역을 그대로 씁니다")
        finally:
            if session is not None:
                session.close()
        with self._lock:
            self.polished += len(changes)
            self.polish_seconds += time.perf_counter() - started

    def start_check(self, keyed_items: KeyedItems) -> List[tuple]:
        """의심 대사(check_notes)만 뒤에서 다시 묻는다 — 걸린 대사가 없으면 요청하지 않고 빈 목록.

        받은 답은 finish_check가 채우므로 그동안 다른 단계(짧은 번역)를 돌린다. 보낼 글과 그때의 번역은 지금 떠 둔다.
        책 전체를 다시 읽히는 검토는 오래 걸리는 데 비해 바로잡는 곳이 드물고 맞는 번역을 틀리게 고치기도 해서
        의심 대사만 묻는다.
        """
        flagged = check_notes(keyed_items, self.dictionary)
        if not flagged:
            return []
        subset = keyed_items.subset(flagged)
        session = self._factory()
        session.key = "의심 대사 확인"
        prompt = _check_prompt(session, keyed_items, flagged, self.dictionary)
        sent = {key: (element.translated_text, element.translation_status) for key, element in subset.items()}
        return [(subset, sent, self._executor.submit(self._request_check, session, subset, prompt))]

    def _request_check(self, session, keyed_items: KeyedItems, prompt: str) -> Optional[dict]:
        started = time.perf_counter()
        try:
            if self._should_stop():
                return None
            return check_items(session, keyed_items, prompt)
        finally:
            session.close()
            with self._lock:
                self.busy_seconds += time.perf_counter() - started

    @staticmethod
    def check_waiting(pending: List[tuple]) -> bool:
        """start_check로 보낸 요청의 답이 아직 오지 않았는지."""
        return any(not future.done() for _, _, future in pending)

    def finish_check(self, pending: List[tuple]) -> List[tuple]:
        """start_check로 보낸 확인 답을 기다려 대사에 채운다 — 고친 (id, 전, 후, 이유) 목록.

        확인은 보낸 번역을 보고 답했다. 보낸 뒤 바뀐 대사(짧은 번역)는 보낸 번역에 대고 답을 채운 뒤, 확인이 고치지
        않은 것만 바뀐 번역으로 되돌린다 — 둘 다 고친 대사는 뜻을 바로잡는 확인 쪽을 쓴다.
        """
        changes = []
        for subset, sent, future in pending:
            try:
                structured = future.result()
            except Exception as e:  # noqa: BLE001 — 확인 실패는 번역을 멈추지 않는다
                logger.warning("의심 대사 확인 실패 — 지금 번역을 그대로 씁니다")
                continue
            if not structured:
                continue
            subset = subset.subset(key for key, element in subset.items() if not _has_manual_answer(element))
            later = {key: (element.translated_text, element.translation_status) for key, element in subset.items()
                     if (element.translated_text, element.translation_status) != sent[key]}
            applied = []
            try:
                for key in later:
                    subset[key].translated_text, subset[key].translation_status = sent[key]
                applied = apply_review(structured, subset, self.dictionary)
            finally:  # 답을 채우지 못해도 견주려고 잠시 넣은 옛 번역을 남기지 않는다
                fixed = {change[0] for change in applied}
                for key, (text, status) in later.items():
                    if key in fixed:
                        logger.info("의심 대사 확인에서 고친 번역을 짧은 대안 대신 씁니다")
                    else:
                        subset[key].translated_text, subset[key].translation_status = text, status
            changes += applied
        return changes

    def close(self):
        """시작하지 않은 요청은 거두고 창구를 닫는다 — 돌던 요청은 끝날 때까지 기다린다."""
        self._executor.shutdown(wait=True, cancel_futures=True)
