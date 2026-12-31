"""책 단위 글씨체 판정 — 글자 조각마다 모양 6분류 모델로 글씨체를 고르고, 굵기는 책 안의 보통체 기준으로 잰다.

- 모양 6분류(보통체·가는명조·손글씨·팝·각진·호러)는 생김새만 본다. 분류마다 저장된 글꼴 설정 키(FONT_MAP)로 옮긴다
  (_SHAPE_TO_FONT_KEY) — 설정에서 고른 글꼴이 그대로 이어진다.
- 모델이 굵은 장식 글씨 두 가지(둥근 글씨·붓글씨)도 가르면, 그렇게 확신한 조각은 그 글꼴 칸으로 쓴다
  (_EXTRA_SHAPE_TO_FONT_KEY). 둥근 글씨는 쪽 단위로 정한다 (_round_lines).
- 가는명조는 확신할 때만(MINCHO_MIN_PROB) 해설 글꼴로, 아니면 보통체. 꼬리 없는 네모 해설 상자(bubble_shape.caption_boxes)와
  말풍선 밖의 보통체(굵지 않은 평문)도 해설 글꼴로 쓴다 — 말풍선 밖 글은 식자가 쪽 안에서 이어 쓴 글끼리 한 번 더 맞춰
  정한다 (freeform_groups.settle_outside_voices). 명조로 쓴 대사가 있는 쪽의 가는
  보통체는 명조로 쓴 다른 대사로 보고(_join_mincho_mates), 명조 확신이 조금 모자란 글도 같은 쪽의 비슷한 명조 글에 맞춘다
  (_join_near_mincho). 설정 '나레이션체를 평문체로'(NARRATION_AS_STANDARD)를 켜면 모두 보통체로 그린다.
- 설정에서 따로 글꼴을 쓰지 않기로 한 글씨체 칸(PLAIN_STYLES)은 보통체로 보고 굵기 판정에 맡긴다.
- 굵기 = 크기·굵기 모델(src/size_model.py)이 잰 획 두께 ÷ 글자 칸 — 원문 획만으로 정한다 (대사집의 stroke_per_em, 없으면
  여기서 모델로 잰다). 글자 폭(세로쓰기 열 폭)과 흰 바탕 여부는 잉크로 잰다(measure_glyph). 보통체 조각의 굵기를 책의 보통
  대사 굵기(가장 흔한 굵기 — 굵은 글씨가 더 흔한 책은 그 아래의 봉우리, regular_weight)로 나눈 배율에 글자 크기를 반영한
  점수(_BoldRule.score)와 세로획 배율(_BoldRule.stem_ratio)의 기하 평균으로 세 단을 가른다 — _JOINT_BOLD 이상이면 굵은 대사
  글꼴(shouting), _JOINT_MIDDLE 이상이거나 점수가 _MIDDLE_SCORE를 넘으면 중간 굵기 대사 글꼴(semibold)이다 (글꼴은
  src/font_family.py). 세로획을 쓸 수 없는 짧은 조각·작은 글·말풍선 밖 글은 점수만으로 가른다(_MIDDLE_SCORE ·
  _BOLD_SCORE). 말풍선 밖 글의 세로획까지 본 칸(stem_tier)은 따로 적어 두고 한 글씨로 쓴 글끼리 굵기를 맞출 때 쓴다
  (freeform_groups.settle_outside_voices). 크게 쓴 글은 같은 배율이어도 더 굵은 글씨로 읽혀 점수를 올리고, 한 글자짜리
  조각은 굵기가 높게 재져 점수를 내린다. 3자 이하·흰 바탕이 아닌 조각(톤·그림·검은 바탕 위)과 작은 글자(1단계 크기가 기준 가운데 값의 0.7배 미만)는 기준에서만 빼고 판정은 한다. 검은 바탕 흰
  글자와 점만 있는 조각은 기준에서 빼고 판정도 하지 않는다.
- 검은·회색 바탕의 흰 글자는 뒤집어서 모델에 넣는다. 그런 조각의 굵기는 크기·굵기 모델이 배운 모양(흰 바탕의 검은 글자)으로
  바꾼 그림에서 다시 재서 판정한다 — 한 색 어두운 바탕의 흰 글자는 뒤집고, 흰 외곽선 두른 검은 글자는 채움만 남긴다
  (이때는 글자 크기와 글자 폭도 그 그림에서 다시 잰다). 그렇게 바꿀 수 없는 조각(줄무늬·그림 바탕)은 판정하지 않는다.
- 조각마다 원문 획 굵기(stroke_weight), 보통 대사에 견준 굵기(boldness — _BoldRule.boldness), 세로획 배율(stem_ratio)을 대사
  객체에 붙인다. 식자가 이어지는 말의 굵기를 맞출 때 쓴다(speech_weights.unify_speech_styles).
- 원문 글의 기울기도 여기서 조각마다 잰다(glyph_metrics.estimate_text_angle) — 식자가 그 각도로 글을 돌려 그린다.
- 조각마다 확률·굵기·기울기를 출력 폴더의 font_style.json에 저장하고, 캐시 표식과 필요한 조각 목록이 맞으면 재사용한다.
  책 단위 글씨체·크기 보정과 기울기는 메모리의 요소에 적용하며 대사집(translation_data.json)에는 쓰지 않는다.
"""
import copy
import hashlib
from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache, wraps
from threading import RLock
from itertools import groupby
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import os
import re
from typing import NamedTuple, Optional

import cv2
import numpy as np
from PIL import Image

from src import config
from src.bubble_shape import CAPTION_SQUARE, CAPTION_SURE, CAPTION_TILTED, caption_boxes
from src.color_stats import is_grayscale
from src.font_attributes import is_hollow_lettering, is_hollow_lettering_wide, outlined_fill_view
from src.font_strokes import OWN_WEIGHT_STYLES
from src.glyph_metrics import estimate_text_angle
from src.progress import PipelinePhase, ProgressEvent
from src.speech_groups import linked_groups, source_px
from src.utils import read_image_bgr, replace_file

logger = logging.getLogger(__name__)

STYLE_FILE = "font_style.json"
_MEASURE_VERSION = 26
_MEASURE_PAD_PX = 8          # 글자 폭은 상자를 이만큼 넓힌 조각에서 잰다 (가장자리에 닿는 바탕 덩어리를 가려내려고)
_INNER_INK_MIN_SHARE = 0.3   # 가장자리에 닿지 않는 잉크가 이 비율 이상 남을 때만 바탕 덩어리를 뺀다
_GLYPH_HINT_RATIO = 1.5
_SIZE_PER_GLYPH = 1.18       # 1단계 글자 크기를 잉크 폭 측정의 보조 기준으로 환산할 때 나누는 값
# 모양 6분류 → 글꼴 설정 키(FONT_MAP)의 여섯 칸: 보통체 → standard, 가는명조 → narration, 손글씨 → handwriting,
# 팝 → pop, 각진 글씨 → angry, 호러 글씨 → scared. 중간 굵기 대사(semibold)와 굵은 대사(shouting)는 굵기 판정이 따로 정한다
_SHAPE_TO_FONT_KEY = {"standard": "standard", "mincho": "narration", "handwriting": "handwriting",
                      "pop": "pop", "angular": "angry", "horror": "scared"}
# 확신하는 조각의 1위 확률이 몰리는 자리는 모델마다 다르고(지금 모델은 보통체 조각의 가운데 값이 0.99), 분류마다도 다르다 —
# 모델 파일을 바꾸면 아래 문턱도 그 모델의 확률에 맞춰 다시 잡는다.
# 가는명조 확률이 이 값 미만이면 보통체로 바꾼다.
MINCHO_MIN_PROB = 0.7
# 손글씨 확률이 이 값 미만이면 보통체로 바꾸고 굵기 판정도 적용한다 (어두운 바탕의 흰 글자를 뒤집어 넣은 조각도 같다).
# 손글씨나 붓글씨가 1위면 둘의 확률을 더해 견준다 (_drawn_share).
HANDWRITING_MIN_PROB = 0.6
# 팝·각진 글씨·호러 확률이 해당 문턱 미만이면 굵은 보통체로 바꾼다. 획이 보통 굵기인 말풍선 대사는 보통체로 둔다 (_choose).
SHAPE_MIN_PROB = {"pop": 0.8, "angular": 0.8, "horror": 0.8}
# 모양 모델이 따로 가르는 굵은 장식 글씨 두 가지 → 글꼴 설정 키: 둥근 글씨 → round, 붓글씨 → brush. 이 분류의 확률은 조각
# 기록의 x에 따로 두고 보통체 확률에 더해 여섯 분류로 판정한다 (굵게 쓸지는 굵기 판정이 정한다). 그 분류의 확률이
# _EXTRA_MIN_PROB의 값 이상일 때만 그 글꼴로 쓴다 (_extra_shape). 이 분류가 없는 모델 파일이면 여섯 칸으로만 판정한다
_EXTRA_SHAPE_TO_FONT_KEY = {"round": "round", "brush": "brush"}
_EXTRA_MIN_PROB = {"round": 0.8, "brush": 0.6}
# 둥근 글씨는 굵은 고딕과 줄 하나만 봐서는 잘 갈리지 않고, 짧은 줄일수록 더 그렇다 — 쪽 단위로 정한다. 그 쪽의 둥근 후보
# (번역할 글 가운데 둥근 글씨 확률이 _EXTRA_MIN_PROB 이상) 가운데 부호를 뺀 글자가 _ROUND_SEED_CHARS 이상인 줄이 둘 이상이거나,
# 하나뿐이면 그 줄의 점수(_round_score)가 _ROUND_SEED_SCORE 이상일 때 그 쪽의 후보를 모두 둥근 글꼴로 쓰고, 아니면 하나도
# 쓰지 않는다 — 한 쪽의 같은 글씨가 서로 다른 글꼴로 갈리지 않게 (_round_lines)
_ROUND_SEED_CHARS = 4
_ROUND_SEED_SCORE = 0.5
# 둥근 후보 한 줄의 점수 = (획 굵기의 로그, 둥근 확률)을 표준화해 계수를 곱해 더한 값의 로지스틱 — 값마다 (평균, 표준편차, 계수)
_ROUND_SCORE_TERMS = ((-1.68953, 0.37020, 1.60740), (0.69213, 0.36478, 0.90419))
_ROUND_SCORE_INTERCEPT = -0.27802
# 같은 쪽에 모델이 확신한 조각이 있는 글꼴로 맞출 조각의 조건 (_join_page_mates) — 1위 분류의 확률 하한과, 글꼴마다 맞출 수 있는
# 원래 칸. 획이 굵은 글꼴은 굵게 쓰려던 조각만 맞춘다. 각진 글씨는 맞추지 않는다 — 문턱 밑의 각진 1위는 굵은 보통체일 때가 많다.
_MATE_MIN_PROB = 0.4
_MATE_FROM = {"round": ("shouting", "semibold"), "brush": ("shouting", "semibold"), "pop": ("shouting", "semibold"),
              "scared": ("standard", "semibold", "shouting"),
              "handwriting": ("standard", "narration", "semibold", "shouting")}
# 같은 쪽에서 되풀이한 대사 — 부호를 뺀 글자가 _SAME_LINE_CHARS 이상 똑같고 획 굵기가 _SAME_LINE_STROKE배 안이면 같은 글씨로 쓴
# 말이다. 모양 모델은 한 줄만 보고 가르므로, 한쪽만 굵은 장식 글씨로 확신하면 다른 쪽도 그 글꼴에 맞춘다 (_join_same_lines)
_SAME_LINE_CHARS = 4
_SAME_LINE_STROKE = 1.15
# 한 글씨로 쓴 글도 모양 모델은 글마다 따로 답해, 확률이 문턱 양쪽으로 흔들리면 한 쪽 안에서 글꼴이 갈린다. 같은 장식 글씨에 함께
# _POOL_MIN_PROB 이상을 주었고 글자색이 같으며 획 굵기는 _POOL_STROKE배, 글자 크기는 _POOL_SIZE배 안인 글은 한 글씨로 보고, 글꼴이
# 갈렸으면 확률을 합쳐 한 번만 판정한다 (_settle_split_shapes). 각진 글씨는 굵은 보통체와 잘 갈리지 않아 묶지 않고, 명조는
# _join_mincho_mates와 _join_near_mincho가 맞춘다
_POOL_MIN_PROB = 0.25
_POOL_STROKE = 1.25
_POOL_SIZE = 1.5
_POOL_SHAPES = ("round", "brush", "handwriting", "pop", "horror")
# 한 글자 대사는 획이 적어 활자도 손글씨·떨리는 글씨로 확신할 때가 있다. 그런 글씨로 따로 쓴 한 글자는 작은 말풍선을 채우거나 크게
# 쓴 것이라, 글 폭이 말풍선 짧은 변의 이 몫에 못 미치고 같은 쪽에 같은 글씨가 없으면 보통 대사로 본다 (_plain_lone_letters)
_LONE_LETTER_FILL = 0.49
_LONE_LETTER_STYLES = ("handwriting", "scared", "pop", "angry")
# 명조로 확신한 대사가 있는 쪽에서 해설 글꼴로 맞출 보통체 대사의 조건 (_join_mincho_mates). 명조 대사는 고딕 대사보다 획이 가늘어,
# 모양 모델이 갈피를 못 잡는 짧은 글도 굵기로는 갈린다. 명조 대사 굵기의 가운데 값에서 그 쪽의 고딕 대사 굵기까지의 거리 가운데
# _THIN_REACH 안에 드는 글만 맞춘다 (_THIN_SHORT_CHARS자까지는 굵기가 높게 재지므로 _THIN_SHORT_REACH). 고딕 대사 굵기는 책의
# 보통 대사 굵기(1)와, 고딕 확률 _THIN_SURE_PROB 이상·_THIN_LONG_CHARS자 이상인 대사 굵기 가운데 가장 가는 것 — 그 거리가
# _THIN_MIN_GAP에 못 미치는 쪽(가는 고딕이나 굵은 명조를 쓰는 쪽)은 굵기로 가를 수 없어 맞추지 않는다
_THIN_REACH = 0.5
_THIN_SHORT_CHARS = 2
_THIN_SHORT_REACH = 0.67
_THIN_SURE_PROB = 0.91
_THIN_LONG_CHARS = 8
_THIN_MIN_GAP = 0.1
# 명조로 확신한 대사가 없는 쪽은 앞뒤 쪽 대사가 모두 명조일 때만(글자 수로 이 비율 이상) 그 굵기에 견준다
_THIN_PAGE_SHARE = 0.75
# 가는 명조를 모양 모델이 손글씨로 보면 명조 확률이 조금 남고(손으로 쓴 글씨에는 거의 남지 않는다) 획도 곁의 명조 대사만큼 가늘다 —
# 같은 쪽에 확실한 명조 대사가 있고 명조 확률이 이 값 이상이면 손글씨 판정도 같은 굵기 기준으로 맞춘다 (_join_mincho_mates)
_THIN_HAND_MINCHO = 0.05
# 모델이 명조를 1위로 보았지만 MINCHO_MIN_PROB에 못 미친 보통체 글은, 확률이 _MATE_MIN_PROB 이상이고 같은 쪽에 글자색이 같고 글자
# 폭이 _NEAR_MINCHO_GLYPH배 안인 확실한 명조 글이 있으면 같은 글씨로 본다 (_join_near_mincho). 가는 고딕도 이만한 명조 확률이
# 나올 때가 있지만, 그런 글은 곁의 명조 글과 크기가 다르다
_NEAR_MINCHO_GLYPH = 1.2
# 네모 상자는 인물의 속말을 담기도 한다. 해설 상자는 문장으로 이어지고 굵은 글이 끼어도 이름·제목이지만, 속말 상자는 놀란 말이
# 굵거나 꾸민 글씨로 섞이고 말끝에 이 부호가 붙는다
_CAPTION_VOICE = re.compile(r"[!?！？…]\s*$")
_CAPTION_SHORT_CHARS = 3   # 해설 상자에 홀로 손글씨로 판정된 글을 다른 상자에 맞출 글자 수 상한
# 책의 다른 쪽에 있는 해설 상자를 근거로 삼으려면 조건을 다 채운 상자가 책에 이만큼은 있어야 한다. 놀람·물음으로 끝나는 상자는
# 속말일 수 있어 근거가 되지 못한다
_CAPTION_BOOK_BOXES = 2
_CAPTION_EXCLAIM = re.compile(r"[!?！？]\s*$")
_CAPTION_RULE = 5          # 네모 상자를 가리는 규칙의 번호 — 규칙을 고치면 올려, 저장해 둔 옛 판정을 다시 재게 한다
_COMMON_BANDWIDTH = 0.04   # 가장 흔한 굵기를 찾을 때 로그 굵기마다 씌우는 가우스 띠 폭
# 보통 대사의 굵기로 볼 수 있는 범위 — 책마다 가장 흔한 굵기는 0.10~0.15에 모인다. 외침이 대부분인 짧은 화처럼 굵은 글씨
# 무리가 가장 흔한 책은 가장 흔한 굵기가 위쪽 끝을 넘는다 — 그때는 이 범위 안에서 가장 흔한 굵기를 보통 대사 굵기로 본다
# (regular_weight). 범위 안에서 다시 찾을 때는 남은 조각이 적어 띠를 넓게 씌우고(_REGULAR_BANDWIDTH), 가장 높은 봉우리의
# _REGULAR_MIN_SHARE배에 못 미치는 봉우리는 보통 대사 무리로 보지 않는다
_REGULAR_MIN_WEIGHT = 0.085
_REGULAR_MAX_WEIGHT = 0.165
_REGULAR_BANDWIDTH = 0.08
_REGULAR_MIN_SHARE = 0.5
# 굵기 점수 = 획 굵기 ÷ '그 글자 크기의 보통 대사라면 재졌을 굵기'. 스캔·축소로 번진 획은 글자가 작을수록 글자 칸에 견줘
# 굵게 재진다 — 재진 굵기를 '번지지 않은 몫 + _BLUR_PX ÷ 글자 크기'로 보고, 번지지 않은 몫은 책에서 가장 흔한 굵기에서
# 기준 크기의 번짐 몫을 뺀 값(가장 흔한 굵기의 _THIN_SHARE_MIN배 아래로는 내리지 않는다)으로 잡는다. 그래서 크게 쓴 글은
# 같은 굵기 배율이어도 점수가 높고 작은 글은 낮다. 세로획을 쓸 수 없는 조각(짧은 조각·작은 글·말풍선 밖 글)은 점수가
# _MIDDLE_SCORE를 넘으면 중간 굵기 대사 글꼴, _BOLD_SCORE를 넘으면 굵은 대사 글꼴로 쓴다
_BLUR_PX = 1.3
_THIN_SHARE_MIN = 0.25
# 기준 크기의 이 배보다 작은 조각은 그 크기의 글로 보고 점수를 낸다 — 작게 쓴 굵은 글씨가 번짐 몫에 묻혀 보통 대사로
# 떨어지지 않게 (작은 글의 점수는 이 크기에서 깎이는 만큼까지만 깎인다)
_SCORE_MIN_SIZE_RATIO = 0.9
_MIDDLE_SCORE = 1.40
_BOLD_SCORE = 1.50
# 손글씨·장식 글씨의 굵기 점수가 이 값 아래면 글꼴 굵기 그대로, _BOLD_SCORE 위면 굵은 대사의 획 폭으로 그리고 그 사이는
# 점수를 따라 키운다
_GAIN_PLAIN_SCORE = 1.10
# 부호를 뺀 글자가 하나뿐인 조각은 같은 글씨여도 굵기가 이 배쯤 높게 재진다 — 굵기 점수를 이 값으로 나눈다
_SINGLE_CHAR_GAIN = 1.2
# 세로획 굵기 — 명조풍 글씨는 가로획이 가늘어 모델이 재는 획 굵기가 보통 대사와 비슷하게 나온다. 눈에 굵게 보이는 것은 세로획이라
# 조각에서 세로획 두께를 따로 재서(measure_stem) 글자 크기로 나눈 값을 책의 보통 대사 세로획(_BoldRule.stem — 굵기 점수가
# _STEM_REGULAR_SCORES 사이인 기준 조각의 가운데 값)과 견준다. 말풍선 대사 가운데 글자 크기가 기준 크기의
# _STEM_MIN_SIZE_RATIO배 이상이고 부호를 뺀 글자가 _STEM_MIN_CHARS 이상인 줄만 세로획을 판정에 쓴다
_STEM_ZOOM = 3             # 세로획을 잴 때 조각을 키우는 배율
_STEM_MIN_PX = 50          # 키운 조각에서 세로획·가로획 화소가 각각 이보다 적으면 재지 않는다
_STEM_REGULAR_SCORES = (0.85, 1.15)
_STEM_MIN_CHARS = 3
# 두 글자 줄은 획이 적어 굵기 점수가 흔들린다 — 세로획으로 굵게 올리지는 않되, 굵기 점수로 굵게 본 줄은 세로획까지 본 굵기가 드는
# 칸까지 내린다
_STEM_PAIR_CHARS = 2
# 한자가 많은 글은 세로획이 가늘게 재진다(획이 빽빽해 한 획이 가늘다) — 같은 말풍선의 조각끼리 견주면 세로획 배율의 로그가
# 한자 비율에 이 기울기로 내려간다. 세로획 배율에 exp(_STEM_KANJI_SLOPE × (한자 비율 − _STEM_KANJI_SHARE))를 곱해
# 한자 비율이 _STEM_KANJI_SHARE(보통 대사의 흔한 값)인 글의 값으로 맞춘다
_STEM_KANJI_SLOPE = 0.15
_STEM_KANJI_SHARE = 0.25
# 작은 글은 번진 몫만큼 세로획이 굵게 재진다 — 보통 대사의 세로획 배율이 글자 크기에 반비례해 오른다. 기준 크기보다 작은 글의
# 세로획 배율은 그 크기의 보통 대사에서 재질 값 (1 + _STEM_BLUR_SHARE × 기준 크기 ÷ 글자 크기) ÷ (1 + _STEM_BLUR_SHARE)로
# 나눠서 견준다. 글자 크기가 기준 크기의 _STEM_MIN_SIZE_RATIO배에 못 미치면 획이 너무 적어 세로획을 보지 않는다
_STEM_BLUR_SHARE = 0.35
_STEM_MIN_SIZE_RATIO = 0.6
# 세로획을 쓸 수 있는 줄의 굵기 칸은 굵기 점수와 세로획 배율의 기하 평균(_BoldRule.boldness)으로 정한다 — _JOINT_MIDDLE
# 이상이면 중간 굵기 대사, _JOINT_BOLD 이상이면 굵은 대사. 굵기 점수는 잰 글자 크기가 크게 나올수록 높아지고 세로획 배율은
# 그만큼 낮아져, 둘을 따로 문턱에 대면 같은 글씨가 크기 측정에 따라 다른 칸으로 갈린다. 기하 평균은 그 흔들림이 상쇄되어 한
# 말풍선의 조각끼리 가장 덜 어긋나고, 눈으로 매긴 굵기와도 가장 잘 맞는다. _JOINT_MIDDLE은 눈으로 '보통'과 '조금 굵음'이
# 갈리는 자리다. _JOINT_BOLD는 '조금 굵음'과 '뚜렷이 굵음'이 반반으로 갈리는 자리(1.35쯤)보다 낮게 잡는다 — 한눈에 굵은
# 글씨(굵은 명조풍 글씨는 가로획이 가늘어 값이 낮게 재진다)가 중간 굵기로 가늘게 나오는 쪽이, 조금 굵은 글씨가 굵게 나오는
# 쪽보다 훨씬 눈에 거슬린다. 굵기 점수가 _MIDDLE_SCORE를 넘는 줄은 기하 평균이 _JOINT_MIDDLE에 못 미쳐도 중간 굵기 대사로
# 쓴다 — 획이 고른 굵은 고딕은 세로획이 보통 대사와 비슷하게 재져 기하 평균만으로는 보통 대사로 떨어진다
_JOINT_MIDDLE = 1.18
_JOINT_BOLD = 1.28
# 그림 위의 말풍선 밖 글은 배경 선이 세로획에 섞여 터무니없이 굵게 재질 때가 있다 — 세로획 배율이 굵기 점수의 이 배를 넘으면 못 잰
# 것으로 본다 (_stem_tier)
_FREE_STEM_MAX_GAP = 1.2
_MIN_BASE_ELEMENTS = 15    # 기준을 잡을 보통체 조각이 이보다 적으면 그 책의 값만으로 기준을 잡지 않는다
# 기준 조각이 모자란 책(한두 쪽만 번역할 때)의 기준 — 여러 책에서 잰 보통 대사의 값(보통 굵기, 기준 글자 크기, 보통 세로획
# 두께 ÷ 글자 크기)에 그 책의 조각으로 잰 값을 섞는다. 조각이 n개면 책 쪽 몫은 n ÷ (n + _MIN_BASE_ELEMENTS)
_STOCK_RULE = (0.12090, 22.0, 0.11332)
# 책 기준에는 1단계 글자 크기가 기준 조각 가운데 값의 이 배 이상인 조각만 — 작은 안내문·크레딧은 가는 글꼴이 많아
# 보통 굵기를 끌어내린다 (판정은 작은 글자도 한다)
_BASE_MIN_SIZE_RATIO = 0.7
_MIN_PLAIN_BG = 0.9        # 잉크 밖이 흰 바탕인 비율이 이보다 낮으면 톤·그림 위 글씨
_VIEW_FALLBACK_SIZE = 20    # 1단계 글자 크기가 없는 조각에서 외곽선을 찾을 때 쓰는 크기
_SHORT_CHARS = 3           # 이 글자 수 이하는 굵기를 믿지 않는다 (책 기준에서 빼고, 맞닿은 말풍선 굵기 맞추기에도 안 쓴다)
_MIN_GLYPH_PX = 12         # 글자 폭이 이보다 작으면 보이는 크기 맞추기(_match_visible_size)를 하지 않는다
_DOTS_ONLY = re.compile(r"[\s・…‥⋯、。.．･]+")  # 점만 있는 조각 — 굵기를 판정하지 않는다
_PUNCT = re.compile(r"[\s・…、。！？!?\-ー―~〜「」『』()（）.,]")


_NORMALIZER_LOCK = RLock()
globals().pop("_NORMALIZE", None)


@lru_cache(maxsize=1)
def _build_normalizer():
    """모델이 실제 입력을 요구할 때만 원래 정규화 변환을 준비한다."""
    import torchvision.transforms as transforms

    return transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def _normalizer():
    with _NORMALIZER_LOCK:
        return _build_normalizer()


def _lazy_no_grad(function):
    """호출 스레드에서 원래와 같은 no_grad 범위를 열고 닫는다."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        import torch

        with torch.no_grad():
            return function(*args, **kwargs)

    return wrapped


def __getattr__(name):
    """기존 이름을 명시적으로 요청한 경우에만 해당 모델 모듈을 가져온다."""
    if name == "_NORMALIZE":
        return _normalizer()
    if name == "torch":
        import torch

        return torch
    if name == "transforms":
        import torchvision.transforms as transforms

        return transforms
    raise AttributeError(f"module 'src.font_relative' has no attribute '{name}'")


def _key(page_name, element):
    return f"{page_name}|{','.join(str(int(round(v))) for v in element.text_box[:4])}"


def _model_stamp(path):
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return [os.path.abspath(path), None]
    return [os.path.abspath(path), stat.st_mtime_ns, stat.st_size, stat.st_ino]


def _stamp():
    return {"measure": _MEASURE_VERSION,
            "models": [_model_stamp(path) for path in (config.FONT_STYLE6_MODEL_PATH,
                        config.FONT_SIZE_MODEL_PATH, config.FONT_WEIGHT_MODEL_PATH)]}


def _compatible_cache(saved, stamp, inputs):
    """v20은 기존 모양 모델 표식과 조각 열쇠로 한 번만 이전한다. 이후에는 입력 지문을 검증한다."""
    empty = {"classes": [], "elements": {}, "inputs": {}}
    if (not isinstance(saved, dict) or not isinstance(saved.get("stamp"), dict)
            or not isinstance(saved.get("elements"), dict)
            or not isinstance(saved.get("classes"), list) or not saved["classes"]
            or not all(isinstance(name, str) for name in saved["classes"])):
        return empty
    previous = saved["stamp"]
    if previous.get("measure") == 20 and "inputs" not in saved and "class_digest" not in saved:
        path = config.FONT_STYLE6_MODEL_PATH
        try:
            mtime = int(os.path.getmtime(path))
        except OSError:
            mtime = 0
        if previous != {"model": os.path.basename(path), "model_mtime": mtime, "measure": 20}:
            return empty
        # v20에는 입력 지문이 없다. 사용자 확인을 거친 옛 조각만 현재 입력에 연결한다.
        # 옛 제외 기록은 너무 작은 조각과 판독 실패를 구분하지 못하므로 별도로 보존한다.
        return {"stamp": previous, "elements": saved["elements"], "classes": saved["classes"],
                "inputs": inputs, "legacy_skipped": saved.get("skipped", [])}
    # 장치와 묶음 크기는 실행 설정이다. 이전 v21의 두 필드만 무시한다.
    comparable = {k: v for k, v in previous.items() if k not in ("device", "batch")}
    if (comparable != stamp or not isinstance(saved.get("inputs"), dict)
            or saved.get("class_digest") != hashlib.sha256(repr(saved["classes"]).encode()).hexdigest()):
        return empty
    return saved


def _source_digest(page, input_dir, fingerprints):
    """메모리 쪽은 파일과 분리한다. 단독 호출은 원고 지문을 직접 확인한다."""
    if page.image_rgb is not None:
        image = np.ascontiguousarray(page.image_rgb)
        return f"{image.dtype}:{image.shape}:{hashlib.sha256(image).hexdigest()}"
    if fingerprints is not None and fingerprints.get(page.source_page):
        return fingerprints[page.source_page]
    from src.checkpoint import file_fingerprint as _file_fingerprint
    try:
        return _file_fingerprint(os.path.join(input_dir, page.source_page))
    except OSError:
        return None


def _box_values(box):
    return tuple(float(v) for v in box[:4])


def _caption_key(bubble):
    # 글자 상자의 int 절삭과 말풍선 면적 계산은 반올림 전 좌표에도 의존한다.
    return repr((_CAPTION_RULE, _box_values(bubble.bubble_box), _box_values(bubble.text_element.text_box)))


def _caption_bubbles(page, gray):
    """쪽의 말풍선마다 네모 해설 상자인가 — {대사 객체의 id: caption_boxes의 값}."""
    bubbles = page.speech_bubbles
    found = caption_boxes(gray, [b.bubble_box for b in bubbles], [b.text_element.text_box for b in bubbles])
    return {id(b.text_element): caption for b, caption in zip(bubbles, found)}


def _measurement_inputs(pages, input_dir, fingerprints):
    """편집기용 기존 키는 유지하되, 측정 입력이 같은 조각만 재사용한다. 원문은 해시로만 남긴다."""
    inputs, sources = {}, {}
    for page in pages:
        if not page.speech_bubbles and not page.freeform_texts:
            continue
        source = sources[page.source_page] = _source_digest(page, input_dir, fingerprints)
        bubbles = {id(b.text_element): _box_values(b.bubble_box) for b in page.speech_bubbles}
        for e in page.text_elements():
            key = _key(page.source_page, e)
            if not source or key in inputs:
                # 원고를 확인할 수 없거나 반올림 좌표가 겹치면 해당 키의 모든 조각을 재측정한다.
                inputs[key] = None
                continue
            values = (source, _box_values(e.text_box), bubbles.get(id(e)), e.original_text,
                      float(e.font_size) if e.font_size is not None else None,
                      float(e.stroke_per_em) if e.stroke_per_em is not None else None)
            inputs[key] = hashlib.sha256(repr(values).encode("utf-8")).hexdigest()
    return inputs, sources


def _usable_measurement(r, classes):
    """신뢰할 수 없는 조각은 굵기 기준·기울기 계산에 넘기지 않고 그 조각만 다시 잰다."""
    if not isinstance(r, dict) or not {"w", "g", "size", "v"} <= r.keys() or type(r.get("tilt")) is not int:
        return False
    if not all(isinstance(r.get(k), bool) for k in ("plain", "short", "dots", "inv")):
        return False
    if any(k in r and not isinstance(r[k], bool) for k in ("hollow", "wv", "sv")):
        return False
    scores, extra = r.get("p"), r.get("x", {})
    if not isinstance(scores, list) or len(scores) != len(classes):
        return False
    if not isinstance(extra, dict) or not extra.keys() <= _EXTRA_SHAPE_TO_FONT_KEY.keys():
        return False

    def finite(v):
        try:
            return type(v) in (int, float) and math.isfinite(v)
        except OverflowError:
            return False

    # 개별 확률은 소수 네 자리 반올림 후 장식체를 합치므로 1을 조금 넘을 수 있다.
    if not all(finite(v) and 0 <= v <= 1 + len(extra) * .0001 for v in (*scores, *extra.values())):
        return False
    if abs(sum(scores) - 1.) > (len(scores) + len(extra)) * .0001:
        return False
    return all(r.get(k) is None or (finite(r[k]) and r[k] > 0)
               for k in ("w", "g", "raw_g", "size", "v", "wg", "ws", "cell"))




# ── 글자 폭·바탕 측정 ──

def _runs(profile):
    runs, start = [], None
    for i, value in enumerate(list(profile) + [False]):
        if value and start is None:
            start = i
        if not value and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _darkness_gray(pil):
    """RGB 세 값 가운데 가장 작은 값 — 보라·빨강 같은 색 잉크도 검정처럼 어둡게 잡힌다 (흑백 그림은 밝기와 같다)."""
    # RGB 사본과 축 축소 임시 배열 없이 채널별 최솟값을 그대로 계산한다.
    rgb = np.asarray(pil if pil.mode == "RGB" else pil.convert("RGB"))
    gray = np.minimum(rgb[..., 0], rgb[..., 1])
    return np.minimum(gray, rgb[..., 2], out=gray)


def _ink(gray):
    """오쓰 문턱으로 가른 잉크와, 밝은 쪽을 잉크로 뒤집었는가 (검은 바탕 흰 글자)."""
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = gray <= threshold  # 순수 흑백이면 문턱이 0이라 '<'로는 잉크가 하나도 안 남는다
    flipped = bool(ink.mean() > 0.5)
    return (~ink if flipped else ink), flipped


def measure_glyph(crop_pil, padded_pil=None, glyph_hint=None):
    """(흰 바탕 위 글씨인가, 글자 폭 px — 세로쓰기 열 폭, 가로쓰기는 줄 높이). 못 재면 글자 폭 None.

    padded_pil(상자를 몇 px 넓힌 조각)이 오면 글자 폭은 거기서 재고, 조각 가장자리에 닿는 잉크 덩어리(톤·집중선·그림
    바탕)는 뺀다 — 테두리 두른 글자는 테두리가 글자를 바탕과 떼어 놓는다. glyph_hint(1단계가 잰 글자 높이)가 오면 글자
    폭이 그 1.5배를 넘을 때(괄호·후리가나·바탕이 한 덩어리로 잡힘) 그 값을 글자 폭으로 쓴다.
    """
    from src.font_analysis import strip_furigana_column
    gray = _darkness_gray(strip_furigana_column(crop_pil))
    ink, flipped = _ink(gray)
    white_bg = float((gray[~ink] > 200).mean()) if (~ink).any() else 0.0
    plain = not flipped and white_bg >= _MIN_PLAIN_BG
    if padded_pil is not None:
        gray = _darkness_gray(strip_furigana_column(padded_pil))
        ink, flipped = _ink(gray)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        h, w = ink.shape
        x, y, bw, bh = stats[:, :4].T
        inner = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
        inner[0] = False
        kept = inner[labels]
        if kept.sum() >= _INNER_INK_MIN_SHARE * ink.sum():
            ink = kept
    if gray.shape[0] < gray.shape[1]:
        ink = ink.T  # 가로쓰기는 돌려서 줄을 열로 본다
    columns = _runs(ink.any(axis=0))
    if not columns or ink.sum() < 30:
        return plain, None
    widest = max(b - a for a, b in columns)
    glyph = float(np.median([b - a for a, b in columns if b - a >= 0.62 * widest]))
    return plain, _limit_glyph(glyph, glyph_hint)


def _limit_glyph(glyph, hint):
    return float(hint) if glyph and hint and glyph > _GLYPH_HINT_RATIO * hint else glyph


_GLYPH_VIEW_MIN_DOT = 0.10   # 한 변이 글자 크기의 이 배인 정사각형보다 작은 잉크 덩어리는 톤 점·티로 보고 뺀다
_GLYPH_VIEW_MIN_INK = 30     # 남은 잉크 화소가 이보다 적으면 그림을 만들지 않는다


def _ink_parts(padded_pil, font_size, dark):
    """조각의 잉크를 덩어리로 나눈다 — (어두운 잉크로 맞춘 회색, 잉크, 덩어리 번호, 가장자리에 닿지 않는 덩어리, 점보다 큰 덩어리)."""
    gray = _darkness_gray(padded_pil)
    ink, flipped = _ink(gray)
    if dark is not None and flipped == dark:
        ink, flipped = ~ink, not flipped
    if flipped:
        gray = 255 - gray
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    h, w = ink.shape
    x, y, bw, bh, area = (stats[:, k] for k in range(5))
    big = area >= _dot_area(font_size)
    inner = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    big[0] = inner[0] = False
    return gray, ink, labels, inner, big


def _dot_area(font_size):
    return max(6, int((_GLYPH_VIEW_MIN_DOT * max(8, font_size or _VIEW_FALLBACK_SIZE)) ** 2))


def _edge_ink_in_box(padded_pil, font_size, box):
    """어두운 바탕 조각의 가장자리에 닿은 흰 덩어리가 글 상자(box: 조각 안의 x1, y1, x2, y2) 안에 점보다 크게 들어와 있는가."""
    _, _, labels, inner, _ = _ink_parts(padded_pil, font_size, dark=False)
    x1, y1, x2, y2 = box
    inside = np.bincount(labels[y1:y2, x1:x2].ravel(), minlength=len(inner))
    inside[0] = 0
    return bool((inside[~inner] >= _dot_area(font_size)).any())


def glyph_view(padded_pil, font_size, dark=None):
    """조각에서 글자 잉크만 흰 바탕에 옮긴 회색 그림 — 잉크를 가르지 못하면 None.

    잉크는 오쓰 문턱으로 가르고, 조각 가장자리에 닿는 덩어리(칸 선·그림·이웃 글)와 작은 점(톤)은 뺀다 — 가장자리에 닿지 않는
    잉크가 _INNER_INK_MIN_SHARE 미만이면 작은 점만 뺀다. 크기·굵기 모델은 흰 바탕의 글자만 배워, 톤·그림이 섞인 조각은
    굵기가 흔들려 재진다.

    dark(글자가 검은가)를 주면 넓이로 가르지 않고 그쪽을 잉크로 본다. 그런 조각은 바탕도 잉크와 같은 밝기라, 가장자리에 닿는
    덩어리는 늘 뺀다 (테두리 두른 글자는 테두리가 바탕과 떼어 놓는다).
    """
    gray, ink, labels, inner, big = _ink_parts(padded_pil, font_size, dark)
    kept = (inner & big)[labels]
    if dark is None and kept.sum() < _INNER_INK_MIN_SHARE * ink.sum():
        kept = big[labels]
    if kept.sum() < _GLYPH_VIEW_MIN_INK:
        return None
    near = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    view = np.full(gray.shape, 255, np.uint8)
    view[near] = gray[near]
    return Image.fromarray(view)


def _run_lengths(ink):
    """잉크 화소마다 그 줄에서 가로로 이어진 잉크의 길이 — 잉크가 아닌 곳은 0."""
    # 양끝에 빈 화소를 두면 행마다 연속 구간의 시작과 끝이 차례대로 짝을 이룬다.
    padded = np.empty((ink.shape[0], ink.shape[1] + 2), dtype=bool)
    padded[:, 0] = padded[:, -1] = False
    padded[:, 1:-1] = ink
    edges = np.flatnonzero(padded[:, 1:] != padded[:, :-1])
    lengths = edges[1::2] - edges[::2]
    result = np.zeros(ink.shape, dtype=np.intp)
    result[ink] = np.repeat(lengths, lengths)
    return result


def interior_stems(image_rgb, element):
    """원문 글 상자의 전체 세로획과 가장자리에 닿은 잉크를 뺀 세로획을 잰다."""
    if image_rgb is None:
        return None
    x, y, right, bottom = (max(0, int(v)) for v in element.text_box[:4])
    crop = image_rgb[y:bottom, x:right]
    if not crop.size:
        return None
    gray = _darkness_gray(Image.fromarray(crop))
    ink, flipped = _ink(gray)
    if flipped or not ink.any():
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, w, h = stats[:, :4].T
    edge = (x == 0) | (y == 0) | (x + w == gray.shape[1]) | (y + h == gray.shape[0])
    edge[0] = False
    removed = edge[labels]
    if (ink & ~removed).sum() < _INNER_INK_MIN_SHARE * ink.sum():
        return None
    raw = measure_stem(Image.fromarray(gray))
    core = measure_stem(Image.fromarray(np.where(removed, 255, gray))) if removed.any() else raw
    return (raw, core) if raw and core else None


def measure_stem(crop_pil):
    """세로획 두께 px — 세로로 이어진 길이가 가로로 이어진 길이의 두 배 이상인 잉크 화소들의 가로 길이 가운데 값. 못 재면 None.

    획이 고른 고딕은 모델이 재는 획 굵기와 나란히 가고, 가로획이 가는 명조풍 글씨는 세로획만 굵게 재진다. 조각을 _STEM_ZOOM배
    키워 재고(작은 쪽의 획은 두세 화소뿐이다), 어두운 바탕의 밝은 글자는 밝은 쪽을 잉크로 본다.
    """
    widths = _stem_widths(crop_pil)
    return float(np.median(widths[0])) / _STEM_ZOOM if widths is not None else None


def _stem_widths(crop_pil):
    """키운 조각의 세로획과 가로획 화소마다 획을 가로지르는 길이를 구한다."""
    gray = _darkness_gray(crop_pil)
    if min(gray.shape) < 6:
        return None
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.resize(gray, None, fx=_STEM_ZOOM, fy=_STEM_ZOOM, interpolation=cv2.INTER_CUBIC) <= threshold
    count = np.count_nonzero(ink)
    if 2 * count > ink.size:
        ink = ~ink
        count = ink.size - count
    if count < 2 * _STEM_MIN_PX:  # 가로·세로 판정이 동시에 성립하는 잉크 화소는 없다.
        return None
    across, down = _run_lengths(ink), _run_lengths(ink.T).T
    upright, level = ink & (down >= 2 * across), ink & (across >= 2 * down)
    if np.count_nonzero(upright) < _STEM_MIN_PX or np.count_nonzero(level) < _STEM_MIN_PX:
        return None
    return across[upright], down[level]


_STEM_CONTRAST = 1.5


def narration_gain(text, image_rgb):
    """원문 그대로는 보통이고 잉크만 남기면 중간인 글에서 가로획이 가늘면 해설체의 획만 키울 몫을 구한다."""
    if (image_rgb is None or text.boldness is None or text.boldness >= _JOINT_MIDDLE
            or not text.weight_score or not text.stem_ratio or text.style_inverted):
        return None
    x, y, right, bottom = (max(0, int(v)) for v in text.text_box[:4])
    crop = image_rgb[y:bottom, x:right]
    if not crop.size:
        return None
    widths = _stem_widths(Image.fromarray(crop))
    if widths is None or np.median(widths[0]) < _STEM_CONTRAST * np.median(widths[1]):
        return None
    return _stroke_gain(math.sqrt(text.weight_score * text.stem_ratio))


_BORDER_RATIO = 0.05       # 바탕 밝기를 볼 조각 테두리 띠 (바깥 5%)
_DARK_BG = 110             # 테두리 밝기 중앙값이 이보다 어두우면 검은 바탕
_LIGHT_BG = 200            # 이 사이면 회색 바탕 — 글자가 바탕보다 밝을 때만 뒤집는다


def to_dark_on_light(crop_pil):
    """검은·회색 바탕의 흰 글자를 흰 바탕 검은 글자로 뒤집는다 (모양 모델은 검은 바탕 글자를 거의 못 봤다).

    (뒤집은 조각, 뒤집었는가). 흰 바탕이거나 글자가 바탕보다 어두우면 그대로 둔다.
    """
    gray = np.asarray(crop_pil.convert("L"))
    h, w = gray.shape
    band = max(1, int(round(min(h, w) * _BORDER_RATIO)))
    border = np.concatenate([gray[:band].ravel(), gray[-band:].ravel(), gray[:, :band].ravel(), gray[:, -band:].ravel()])
    background = float(np.median(border))
    invert = background < _DARK_BG
    if not invert and background < _LIGHT_BG:
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright, dark = gray[gray > threshold], gray[gray <= threshold]
        if bright.size and dark.size:
            # 바탕에서 더 먼 쪽이 글자 — 그쪽이 밝으면 흰 글자
            invert = abs(float(bright.mean()) - background) > abs(float(dark.mean()) - background)
    if not invert:
        return crop_pil, False
    return Image.fromarray(255 - np.asarray(crop_pil.convert("RGB"))), True


# ── 책 전체 측정 ──

_TINTED_INK_SPREAD = 40    # 뒤집은 조각의 잉크에서 RGB 가장 큰 값과 가장 작은 값의 차(가운뎃값)가 이 이상이면 색 글자


def _dark_view(crop, inverted_pil, font_size):
    """어두운 바탕 조각을 크기·굵기 모델이 배운 모양(흰 바탕의 검은 글자)으로 바꾼 (그림, 외곽선 글자였는가).

    흰 외곽선 두른 검은 글자는 채움만 남긴 그림, 한 색 어두운 바탕의 흰 글자는 뒤집은 그림. 색 글자는 뒤집으면 밝기가
    옅어 모델이 획을 가늘게 재므로, 색 잉크도 검정처럼 어두운 회색 그림(_darkness_gray)으로 준다. 그렇게 볼 수 없는
    조각(줄무늬·그림 바탕)은 (None, False)."""
    fill = outlined_fill_view(crop, font_size or _VIEW_FALLBACK_SIZE)
    if fill is not None:
        return Image.fromarray(fill), True
    gray = _darkness_gray(inverted_pil)
    ink, flipped = _ink(gray)
    if not flipped and (~ink).any() and float((gray[~ink] > 200).mean()) >= _MIN_PLAIN_BG:
        rgb = np.asarray(inverted_pil.convert("RGB")).astype(np.int16)
        if float(np.median((rgb.max(axis=2) - rgb.min(axis=2))[ink])) >= _TINTED_INK_SPREAD:
            return Image.fromarray(gray), False
        return inverted_pil, False
    return None, False


def _view_glyph(view, font_size):
    """채움만 남긴 그림에서 잰 글자 폭 — 외곽선까지 잰 폭을 대신한다 (단이 붙어 한 덩어리로 잡히면 글자 크기 기준으로)."""
    return measure_glyph(view, None, font_size / _SIZE_PER_GLYPH if font_size else None)[1]


# 짧은 말풍선 대사의 글자 칸 하한(measure_cell)에서, 가장 큰 잉크 덩어리의 이 배보다 작은 덩어리는 티로 보고 뺀다
_CELL_MIN_PIECE = 0.15
_CELL_PAD_PX = 2   # 글 상자를 이만큼만 넓혀 본다 — 더 넓히면 작은 말풍선의 테두리가 통째로 들어와 글자로 잡힌다
_CELL_LONG = re.compile("[ー―—–~〜～‐-]")   # 한 칸보다 길게 늘여 그리는 부호 — 있으면 칸 수로 나눌 수 없다
_CELL_DOTS = re.compile("[.．・･]{2,3}")       # 한 칸에 찍는 점 두세 개


def measure_cell(image, box, text):
    """한 줄로 쓴 짧은 글의 원문 크기 하한(1단계 글자 크기 눈금) — 잉크 폭과 '잉크 길이 ÷ 칸 수' 가운데 큰 값. 못 재면 None.

    글자의 잉크는 제 칸을 넘지 않으므로 글자 칸은 이 값보다 작을 수 없다. 크기 모델은 획이 성긴 가나 한두 자나 홀로 선 한자를
    실제보다 작게 재는 일이 있어, 그런 글의 크기를 받쳐 주는 데 쓴다. 상자 가장자리에 닿는 잉크(말풍선 테두리)는 빼고, 두 줄로 쓴 것으로 보이면
    재지 않는다."""
    from src.font_analysis import strip_furigana_column
    from src.size_model import EM_PER_FONT_SIZE
    text = _CELL_DOTS.sub("…", re.sub(r"\s", "", text or ""))
    if not text or _CELL_LONG.search(text):
        return None
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    pad = _CELL_PAD_PX
    crop = Image.fromarray(image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad])
    ink, _ = _ink(_darkness_gray(strip_furigana_column(crop)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    h, w = ink.shape
    pieces = [s[:4] for s in stats[1:count] if s[0] > 0 and s[1] > 0 and s[0] + s[2] < w and s[1] + s[3] < h]
    if not pieces:
        return None
    largest = max(max(p[2], p[3]) for p in pieces)
    pieces = [p for p in pieces if max(p[2], p[3]) >= _CELL_MIN_PIECE * largest]
    across = max(p[0] + p[2] for p in pieces) - min(p[0] for p in pieces)
    along = max(p[1] + p[3] for p in pieces) - min(p[1] for p in pieces)
    if along < across:
        across, along = along, across
    along /= len(text)
    if len(text) > 1 and across > 2 * along:
        return None
    return round(float(max(across, along)) / EM_PER_FONT_SIZE, 2)


def _use_model_strokes(records, strokes, unmeasured, views, glyph_views, size_model=None):
    """조각 굵기(w)에 크기·굵기 모델 값(획 두께 ÷ 글자 칸)을 넣는다 — 대사집에 값이 없는 조각(unmeasured)은 여기서 잰다.

    어두운 바탕 조각을 바꾼 그림(views: {열쇠: (그림, 크기도 바꾸는가)})은 그 그림으로 다시 재서 굵기를 바꾸고(wv 표시),
    외곽선 글자와 가장자리의 흰 자국이 걸친 말풍선 글은 글자 크기와 글자 폭도 바꾼다(sv 표시). 짧은 글(short)은 크기를 다시 재지
    않고, 외곽선까지 잰 글자 폭만 채움의 폭으로 바꾼다. 글자 잉크만 남긴 그림(glyph_views: {열쇠: 그림})으로 잰 굵기는 따로
    적는다(wg) — 책 기준을 잡는 굵기(w)는 그대로 둔다."""
    if unmeasured or views or glyph_views:
        from src.size_model import EM_PER_FONT_SIZE, load_size_model
        if size_model is None or not size_model.matches(config.FONT_SIZE_MODEL_PATH, config.DEVICE):
            size_model = load_size_model()
        for key, (_, stroke) in zip(glyph_views, size_model.measure(list(glyph_views.values()))):
            if stroke:
                records[key]["wg"] = round(stroke, 5)
        for key, (_, stroke) in zip(unmeasured, size_model.measure(list(unmeasured.values()))):
            strokes[key] = stroke
        for (key, (view, resize)), (em, stroke) in zip(views.items(), size_model.measure([v for v, _ in views.values()])):
            short = records[key]["short"]
            if resize and short:
                width = measure_glyph(view)[1]
                if width:
                    if "raw_g" in records[key]:
                        records[key]["raw_g"] = width
                    size = records[key]["size"]
                    records[key]["g"] = _limit_glyph(width, size / _SIZE_PER_GLYPH if size else None)
            if not stroke:
                continue
            strokes[key] = stroke
            records[key]["wv"] = True
            if resize and em and not short:
                records[key]["size"] = max(1, int(round(em / EM_PER_FONT_SIZE)))
                records[key]["sv"] = True
                records[key]["g"] = _view_glyph(view, records[key]["size"]) or records[key]["g"]
        del size_model
    for key, stroke in strokes.items():
        records[key]["w"] = round(stroke, 5) if stroke else None


@_lazy_no_grad
def _measure(book_pages, input_dir, size_model=None, *, only=None, captions=None, sources=None, skipped=None):
    import torch

    from src.font_model import clear_book_models
    try:
        return _measure_book(book_pages, input_dir, size_model, only=only, captions=captions,
                             sources=sources, skipped=skipped)
    except RuntimeError as exc:
        # 굵기 모델 로더는 메모리 부족 예외를 원인으로 담아 다시 던진다.
        if isinstance(exc, torch.OutOfMemoryError) or isinstance(exc.__cause__, torch.OutOfMemoryError):
            clear_book_models()
        raise


def _measure_book(book_pages, input_dir, size_model=None, *, only=None, captions=None, sources=None, skipped=None):
    """책 전체 글자 조각의 {열쇠: {p: 분류 확률, w: 굵기, v: 세로획 두께 px, plain: 흰 바탕, short: 3자 이하, tilt: 기울기 °,
    wv·sv: 어두운 바탕 조각을 바꾼 그림으로 굵기·크기를 다시 쟀는가, wg: 밝은 바탕의 말풍선 밖 글을 글자 잉크만 남긴
    그림(glyph_view)으로 잰 굵기, ws: 밝은 바탕의 말풍선 대사를 대사 굵기 모델로 잰 굵기, hollow: 말풍선 대사가 검은
    외곽선만 그린 속 빈 글씨인가}}와 분류 이름."""
    import torch

    from src.font_model import book_style_model, book_weight_model, cuda_autocast_context, resolve_style_name

    # 번역 제외된 글자도 잰다 — 책 기준(굵기·글자 폭)이 그 실행의 번역 결과('번역 불가' 답)에 따라 흔들리지 않게
    wanted = [(page, element) for page in book_pages for element in page.text_elements()
              if only is None or _key(page.source_page, element) in only]
    if not wanted:
        return {}, []
    model = book_style_model()
    if model is None:
        return {}, []
    names = [resolve_style_name(model, i) for i in range(len(model.style_mapping))]
    device = next(model.parameters()).device
    # 책 전체의 입력 텐서를 쌓아 두지 않고 같은 순서·묶음 크기로 판정한다.
    batch_size = max(1, int(config.FONT_MODEL_BATCH_SIZE))
    keys, tensors, records = [], [], {}
    # 기존 변환으로 채널별 256단계 정규화 표를 만든다. 크기 조정과 여백 채우기는 그대로 둔다.
    lut = None
    normalize = globals()["_NORMALIZE"] if "_NORMALIZE" in globals() else _normalizer()
    if torch.get_default_dtype() == torch.float32:
        ramp = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).convert("RGB")
        lut = normalize(ramp).reshape(3, 256).T.contiguous().numpy().reshape(1, 256, 3)

    @torch.inference_mode()
    def classify_batch():
        if not tensors:
            return
        batch = torch.stack(tensors).to(device)
        with cuda_autocast_context():
            answer = {name: torch.softmax(row.float(), dim=1).cpu().numpy() for name, row in model(batch).items()}
        for key, row in zip(keys, answer["style"]):
            records[key]["p"] = [round(float(v), 4) for v in row]
        for key, (dark, light, tint) in zip(keys, answer.get("ink", ())):
            if records[key]["inv"]:  # 뒤집은 그림의 검정은 원고의 흰색이다
                dark, light = light, dark
            if key in grey:  # 흑백 조각에는 유채색 글자가 없다
                dark, light, tint = dark / (dark + light), light / (dark + light), 0.0
            records[key]["ink"] = [round(float(v), 4) for v in (dark, light, tint)]
        keys.clear()
        tensors.clear()

    strokes, unmeasured, views, glyph_views, unclear, grey = {}, {}, {}, {}, {}, set()
    loose = {id(text) for page in book_pages for text in page.freeform_texts}
    speech = {}

    def load_page(page):
        name = page.source_page
        path = os.path.join(input_dir, name)
        expected = (sources or {}).get(name)
        bgr = read_image_bgr(path, expected_sha1=expected) if expected else read_image_bgr(path)
        found = {}
        if bgr is None:
            return None, found
        if captions is not None and not config.NARRATION_AS_STANDARD:
            boxed = None
            for bubble in page.speech_bubbles:
                key = _key(name, bubble.text_element)
                if only is not None and key not in only:
                    continue
                if boxed is None:
                    boxed = _caption_bubbles(page, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                found[key] = [_caption_key(bubble), boxed[id(bubble.text_element)], expected]
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), found

    def crops(executor=None):
        # 현재 쪽의 글자를 재는 동안 다음 원고 한 장만 미리 읽는다. 기록은 원래 순서로 합친다.
        disk = (page for page, _ in wanted if page.image_rgb is None)
        pages = (next(group) for _, group in groupby(disk, key=lambda p: p.source_page))
        cached_page, cached_rgb, future = None, None, None
        for page, element in wanted:
            image = page.image_rgb
            if image is None:
                if page.source_page != cached_page:
                    if future is None:
                        cached_rgb, found = load_page(next(pages))
                    else:
                        cached_rgb, found = future.result()
                    cached_page = page.source_page
                    if captions is not None:
                        captions.update(found)
                    upcoming = next(pages, None) if executor is not None else None
                    future = executor.submit(load_page, upcoming) if upcoming is not None else None
                image = cached_rgb
            if image is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in element.text_box[:4])
            crop = image[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0 or min(crop.shape[:2]) < 4:
                if skipped is not None:
                    skipped.add(_key(page.source_page, element))
                continue
            crop_pil = Image.fromarray(crop)
            key = _key(page.source_page, element)
            pad = _MEASURE_PAD_PX
            padded = Image.fromarray(image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad])
            hint = element.font_size / _SIZE_PER_GLYPH if element.font_size else None
            yield key, element, crop_pil, padded, hint, image, crop

    # 작업자는 서로 독립인 CPU 계측만 한다. 대기열의 크기를 제한하고
    # 원래 순서로 결과를 꺼내 모델 묶음과 저장 기록이 바뀌지 않게 한다.
    def measure_cpu(item):
        _, element, crop_pil, padded, _, _, _ = item
        plain, glyph = measure_glyph(crop_pil, padded)
        stem = measure_stem(crop_pil)
        return plain, glyph, stem, int(round(estimate_text_angle(crop_pil, _char_count(element))))

    def measured():
        workers = min(int(getattr(config, "PASS1_IMAGE_LOAD_WORKERS", 1)), len(wanted), os.cpu_count() or 1)
        if workers <= 1:
            for item in crops():
                yield item, measure_cpu(item)
            return
        pending = deque()
        queued_area = 0
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="font-cpu") as executor:
            for item in crops(executor):
                # 쪽이 바뀌거나 큰 조각의 세 배 획 마스크가 겹치기 전에는 대기분을 비운다.
                # 큰 조각 하나는 홀로 처리할 수 있다.
                area = item[2].width * item[2].height
                # 작업자마다 다음 조각 하나까지 대기시키되 합산 면적 제한은 유지한다.
                while pending and (pending[0][0][5] is not item[5] or len(pending) >= 2 * workers
                                   or queued_area + area > 1024 * 1024):
                    ready, pixels, future = pending.popleft()
                    queued_area -= pixels
                    yield ready, future.result()
                pending.append((item, area, executor.submit(measure_cpu, item)))
                queued_area += area
            while pending:
                ready, _, future = pending.popleft()
                yield ready, future.result()

    for item, (plain, glyph, stem, tilt) in measured():
        key, element, crop_pil, padded, hint, image, crop = item
        records[key] = {"w": None, "plain": plain, "g": _limit_glyph(glyph, hint), "size": element.font_size,
                        "v": round(stem, 2) if stem else None,
                        "short": len(_PUNCT.sub("", element.original_text or "")) <= _SHORT_CHARS,
                        "dots": bool(_DOTS_ONLY.fullmatch(element.original_text or "")),
                        "tilt": tilt}
        if element.freeform_raw_size is not None:
            records[key]["raw_g"] = glyph  # 번역이 끝나고 실제 식자 크기에 맞춰 제한할 수 있게 원폭도 보존
        elif records[key]["short"]:
            records[key]["cell"] = measure_cell(image, element.text_box, element.original_text)
        keys.append(key)
        if is_grayscale(crop):
            grey.add(key)
        strokes[key] = element.stroke_per_em
        if element.stroke_per_em is None:
            unmeasured[key] = crop_pil
        # 학습 때처럼 원래 조각 그대로 (후리가나 열을 떼지 않는다) — 검은·회색 바탕 흰 글자만 뒤집는다
        model_input, records[key]["inv"] = to_dark_on_light(crop_pil)
        square = model.letterbox(model_input.convert("RGB"))
        if lut is None:
            tensors.append(normalize(square))
        else:
            tensors.append(torch.from_numpy(cv2.LUT(np.asarray(square), lut)).permute(2, 0, 1))
        if len(tensors) == batch_size:
            classify_batch()
        if records[key]["inv"]:
            view, outlined = _dark_view(crop, model_input, element.font_size)
            # 뒤집기만 한 짧은 글은 긴 줄표 하나에 굵기가 흔들린다 — 외곽선 글자는 짧아도 채움으로 굵기를 다시 잰다
            if view is not None and (outlined or not records[key]["short"]):
                views[key] = (view, outlined)
            if not outlined:
                left, top = (min(_MEASURE_PAD_PX, max(0, int(v))) for v in element.text_box[:2])
                inside = left, top, left + crop.shape[1], top + crop.shape[0]
                unclear[key] = padded, element.font_size, None if id(element) in loose else inside
            else:
                # 원래 조각에서는 흰 외곽선이 잉크로 잡힌다 — 세로획도 채움만 남긴 그림에서 다시 잰다
                stem = measure_stem(view)
                records[key]["v"] = round(stem, 2) if stem else None
        elif id(element) in loose:
            view = glyph_view(padded, element.font_size)
            if view is not None:
                glyph_views[key] = view
        else:
            speech[key] = crop_pil
            hollow_size = element.font_size or _VIEW_FALLBACK_SIZE
            if is_hollow_lettering(crop, hollow_size) or is_hollow_lettering_wide(image, element.text_box, hollow_size):
                records[key]["hollow"] = True
    classify_batch()
    del model
    for key, (padded, font_size, box) in unclear.items():
        # 그림·톤 위의 글과 짧은 글은 모양 모델이 답한 글자색 쪽의 잉크만 남겨 잰다. 답이 검은 글자면 뒤집은 그림을 쓰지
        # 않는다 — 어두운 바탕에 테두리나 흰 자리를 두고 쓴 검은 글자라, 뒤집으면 글자가 아니라 그 테두리가 재진다.
        # 말풍선 가장자리나 붓 자국이 글 상자에 걸친 글도 잉크만 남겨 크기까지 다시 잰다 — 자국도 글자처럼 흰색이라 함께
        # 재지면 글자가 실제보다 크고 가늘게 나온다
        ink = records[key].get("ink")
        dark = bool(ink) and ink[0] == max(ink)
        resize = key in views and not dark and box is not None and _edge_ink_in_box(padded, font_size, box)
        view = glyph_view(padded, font_size, dark=dark) if ink and (dark or resize or key not in views) else None
        if view is not None:
            views[key] = (view, resize)
            stem = measure_stem(view)
            records[key]["v"] = round(stem, 2) if stem else None
    _use_model_strokes(records, strokes, unmeasured, views, glyph_views, size_model)
    if speech:
        # 밝은 바탕의 말풍선 대사는 대사 굵기 모델로도 잰다 (ws) — 크기·굵기 모델은 같은 글꼴도 든 글자에 따라 굵기를 달리 잰다
        weight_model = book_weight_model()
        for key, (_, stroke) in zip(speech, weight_model.measure(list(speech.values()))):
            if stroke:
                records[key]["ws"] = round(stroke, 5)
        del weight_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _fold_extra_shapes({k: r for k, r in records.items() if "p" in r}, names)


def _fold_extra_shapes(records, names):
    """모양 모델의 분류 가운데 굵은 장식 글씨(_EXTRA_SHAPE_TO_FONT_KEY)의 확률을 조각마다 x({분류: 확률})에 옮겨 적고 보통체
    확률에 더한다. (조각 기록, 남은 분류 이름)을 돌려준다 — 그런 분류가 없는 모델이면 그대로."""
    extra = [i for i, name in enumerate(names) if name in _EXTRA_SHAPE_TO_FONT_KEY]
    if not extra or "standard" not in names:
        return records, names
    keep = [i for i in range(len(names)) if i not in extra]
    standard = keep.index(names.index("standard"))
    for r in records.values():
        p = r["p"]
        r["x"] = {names[i]: p[i] for i in extra}
        folded = [p[i] for i in keep]
        folded[standard] = round(folded[standard] + sum(p[i] for i in extra), 4)
        r["p"] = folded
    return records, [names[i] for i in keep]


def load_or_measure(book_pages, output_dir, input_dir, callback=None, *, size_model=None, fingerprints=None):
    """원고와 측정 입력이 그대로인 조각만 재사용한다. 편집기에서 읽는 elements 키 형식은 유지한다."""
    path = os.path.join(output_dir, STYLE_FILE)
    inputs, sources = _measurement_inputs(book_pages, input_dir, fingerprints)
    stamp = _stamp()
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = None
    saved = _compatible_cache(saved, stamp, inputs)
    names = saved["classes"]
    old = saved["elements"]
    valid = {k for k, digest in inputs.items() if digest and saved["inputs"].get(k) == digest
             and _usable_measurement(old.get(k), names)}
    # 정상 판독된 쪽에서 4px 미만인 조각만 영구 제외한다. 파일 오류는 다음 호출에 다시 시도한다.
    def exclusions(field):
        keys = saved.get(field)
        return {k for k in (keys if isinstance(keys, list) else []) if isinstance(k, str) and inputs.get(k)
                and saved["inputs"].get(k) == inputs[k] and k not in old}

    skipped = exclusions("too_small")
    legacy_skipped = exclusions("legacy_skipped") - skipped
    # 원래 크기가 없는 옛 대사집은 기존 기록을 그대로 쓴다.
    for page in book_pages:
        for text in page.freeform_texts:
            if text.freeform_raw_size is not None:
                key = _key(page.source_page, text)
                if key in valid and "raw_g" not in old[key]:
                    valid.discard(key)
                legacy_skipped.discard(key)
    missing = inputs.keys() - valid - skipped - legacy_skipped
    captions = saved.get("captions")
    captions = {k: v for k, v in captions.items() if k in valid} if isinstance(captions, dict) else {}
    if (names and not missing and valid == old.keys() and saved["inputs"] == inputs
            and saved.get("stamp") == stamp and isinstance(saved.get("too_small"), list)):
        return {**saved, "captions": captions, "too_small": sorted(skipped),
                "legacy_skipped": sorted(legacy_skipped)}
    fresh = {}
    if missing:
        if callback:
            callback(ProgressEvent(PipelinePhase.LOADING_MODELS, 0, len(book_pages), "책의 글씨체를 판정하는 중",
                                   extras={"base_font": True}))
        fresh, new_names = _measure(book_pages, input_dir, size_model, only=missing, captions=captions,
                                    sources=sources, skipped=skipped)
        if valid and new_names and new_names != names:
            # 서로 다른 클래스 순서의 확률을 합치지 않는다.
            valid.clear()
            captions.clear()
            skipped.clear()
            legacy_skipped.clear()
            fresh, new_names = _measure(book_pages, input_dir, size_model, captions=captions,
                                        sources=sources, skipped=skipped)
        if new_names:
            names = new_names
    # 원래 순서로 합치고 지운 쪽은 버린다. 누락된 조각(읽기 실패 등)은 다음 실행에 다시 시도한다.
    elements = {k: old[k] if k in valid else fresh[k] for k in inputs if k in valid or k in fresh}
    record = {"stamp": stamp, "classes": names, "elements": elements, "inputs": inputs, "captions": captions,
              "class_digest": hashlib.sha256(repr(names).encode()).hexdigest(),
              "skipped": sorted(inputs.keys() - elements.keys()), "too_small": sorted(skipped - elements.keys()),
              "legacy_skipped": sorted(legacy_skipped)}
    if elements or skipped or os.path.isfile(path):
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False)
            replace_file(tmp, path)
        except OSError as exc:
            logger.warning("글씨체 판정 기록을 저장하지 못했습니다: %s (오류 번호 %s)", type(exc).__name__, exc.errno)
    if missing and callback:
        callback(ProgressEvent(PipelinePhase.LOADING_MODELS, len(book_pages), len(book_pages),
                               f"글씨체 판정: 새로 {len(fresh)}곳, 재사용 {len(valid)}곳", extras={"base_font": True}))
    return record


def read_tilts(output_dir):
    """출력 폴더 판정 기록의 {조각 열쇠: 원문 기울기 °} — 기록이 없거나 읽지 못하면 빈 dict (재지 않고 읽기만 한다)."""
    try:
        with open(os.path.join(output_dir, STYLE_FILE), encoding="utf-8") as f:
            data = json.load(f)
            elements = data.get("elements") if isinstance(data, dict) else None
    except (OSError, ValueError):
        return {}
    if not isinstance(elements, dict):
        return {}
    return {k: r["tilt"] for k, r in elements.items() if isinstance(r, dict) and type(r.get("tilt")) is int}


def tilt_of(tilts, page_name, element):
    """read_tilts가 준 기록에서 그 글의 원문 기울기 — 기록에 없으면 None."""
    return tilts.get(_key(page_name, element))


def _weighable(r):
    """책 기준을 잡는 데 쓸 조각 — 흰 바탕, 4자 이상."""
    return r["w"] is not None and r["plain"] and not r["short"]


def _judgeable(r):
    """굵기를 판정할 조각 — 짧은 외침·작은 글자·톤 위 글씨도 판정한다 (기준에서만 뺀다).

    어두운 바탕 조각은 모델이 배운 모양으로 바꿔 다시 잰 것(wv)만 판정하고, 점만 있는 조각은 판정하지 않는다.
    """
    return r["w"] is not None and (not r.get("inv") or r.get("wv")) and not r.get("dots")


def _density(log_weights, bandwidth):
    """(굵기 로그값 눈금, 눈금마다 가우스 띠를 씌워 더한 밀도)."""
    v = np.asarray(log_weights)
    grid = np.linspace(v.min() - 0.1, v.max() + 0.1, 400)
    return grid, np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bandwidth) ** 2).sum(axis=1)


def common_weight(log_weights):
    """가장 흔한 굵기 — 굵기 로그값마다 가우스 띠(_COMMON_BANDWIDTH)를 씌워 더한 밀도가 가장 높은 자리."""
    grid, density = _density(log_weights, _COMMON_BANDWIDTH)
    return float(np.exp(grid[int(np.argmax(density))]))


def regular_weight(log_weights):
    """보통 대사의 굵기 — 가장 흔한 굵기. 그 값이 보통 대사로 보기 어렵게 굵으면(_REGULAR_MAX_WEIGHT 초과) 보통 대사 굵기
    범위(_REGULAR_MIN_WEIGHT ~ _REGULAR_MAX_WEIGHT) 안에서 가장 높은 밀도 봉우리를 쓴다. 그런 봉우리가 없거나 가장 높은
    봉우리의 _REGULAR_MIN_SHARE배에 못 미치면 가장 흔한 굵기 그대로."""
    common = common_weight(log_weights)
    if common <= _REGULAR_MAX_WEIGHT:
        return common
    grid, density = _density(log_weights, _REGULAR_BANDWIDTH)
    floor = _REGULAR_MIN_SHARE * density.max()
    lower = [i for i in range(1, len(grid) - 1)
             if density[i - 1] < density[i] >= density[i + 1] and density[i] >= floor
             and _REGULAR_MIN_WEIGHT <= np.exp(grid[i]) <= _REGULAR_MAX_WEIGHT]
    if not lower:
        return common
    return float(np.exp(grid[max(lower, key=lambda i: density[i])]))


class _BoldRule(NamedTuple):
    """책의 굵기 기준 — 가장 흔한 굵기(common), 기준 조각의 1단계 글자 크기 가운데 값(size), 보통 대사의 세로획 두께 ÷ 글자
    크기(stem, 아직 안 쟀으면 None)."""
    common: float
    size: float
    stem: Optional[float] = None

    def score(self, weight, size, chars):
        """굵기 점수 — 그 글자 크기의 보통 대사라면 재졌을 굵기에 견준 배율. 한 글자짜리 조각의 높게 재진 굵기는 바로잡는다.
        size는 그 조각의 1단계 글자 크기(모르면 기준 크기로 본다), chars는 부호를 뺀 글자 수."""
        expected = self.common
        if self.size:
            thin = max(self.common - _BLUR_PX / self.size, _THIN_SHARE_MIN * self.common)
            expected = thin + _BLUR_PX / max(size or self.size, _SCORE_MIN_SIZE_RATIO * self.size)
        score = weight / expected
        return score / _SINGLE_CHAR_GAIN if chars <= 1 else score

    def stem_usable(self, size, chars):
        """세로획을 판정에 쓸 조각인가 — 부호를 뺀 글자가 _STEM_MIN_CHARS 이상이고 글자 크기가 기준 크기의
        _STEM_MIN_SIZE_RATIO배 이상."""
        return chars >= _STEM_MIN_CHARS and (size or self.size) >= _STEM_MIN_SIZE_RATIO * self.size

    def stem_ratio(self, size, stem_px, kanji=None):
        """세로획 배율 — 세로획 두께 ÷ 글자 크기 ÷ 보통 대사의 세로획. 기준 크기보다 작은 글은 번져서 굵게 재지는 만큼
        나누고(_STEM_BLUR_SHARE), kanji(원문의 한자 비율)를 주면 한자가 많아 가늘게 재지는 만큼 바로잡는다
        (_STEM_KANJI_SLOPE). 못 쟀으면 None."""
        size = size or self.size
        if not self.stem or not stem_px or not size:
            return None
        ratio = stem_px / size / self.stem
        if self.size and size < self.size:
            ratio /= (1 + _STEM_BLUR_SHARE * self.size / size) / (1 + _STEM_BLUR_SHARE)
        if kanji is not None:
            ratio *= math.exp(_STEM_KANJI_SLOPE * (kanji - _STEM_KANJI_SHARE))
        return ratio

    def boldness(self, weight, size, chars, stem_px=None, kanji=None):
        """보통 대사에 견준 굵기 — 굵기 점수와 세로획 배율의 기하 평균. 세로획을 못 쟀거나 글자 크기가 기준 크기의
        _STEM_MIN_SIZE_RATIO배에 못 미치면 굵기 점수 그대로."""
        score = self.score(weight, size, chars)
        ratio = self.stem_ratio(size, stem_px, kanji)
        if ratio is None or (size or self.size) < _STEM_MIN_SIZE_RATIO * self.size:
            return score
        return math.sqrt(score * ratio)

    def style(self, weight, size, chars, stem_px=None, kanji=None):
        """그 굵기의 보통체 조각을 쓸 (글꼴 칸, 이유) — 굵게 쓰지 않으면 None.

        stem_px(세로획 두께)를 주었고 세로획을 쓸 수 있는 조각이면(stem_usable) 굵기 점수와 세로획 배율의 기하 평균으로
        가르되 굵기 점수만으로도 중간 굵기 대사가 될 수 있고, 아니면 굵기 점수로 가른다. kanji는 원문의 한자 비율 (세로획
        배율을 바로잡는 데 쓴다)."""
        score = self.score(weight, size, chars)
        ratio = self.stem_ratio(size, stem_px, kanji)
        if ratio is not None and self.stem_usable(size, chars):
            joint = math.sqrt(score * ratio)
            if joint >= _JOINT_BOLD:
                return "shouting", "bold_weight"
            if joint >= _JOINT_MIDDLE or score > _MIDDLE_SCORE:
                return "semibold", "medium_weight"
            return None
        tier = score_tier(score)
        if tier and ratio is not None and chars == _STEM_PAIR_CHARS and self.stem_usable(size, _STEM_MIN_CHARS):
            tier = min(tier, weight_tier(math.sqrt(score * ratio)), key=("standard", "semibold", "shouting").index)
        if tier == "shouting":
            return "shouting", "bold_weight"
        return ("semibold", "medium_weight") if tier == "semibold" else None


def _char_count(element):
    """부호를 뺀 글자 수."""
    return len(_PUNCT.sub("", element.original_text or ""))


_KANJI = re.compile("[%s-%s%s%s]" % (chr(0x4E00), chr(0x9FFF), chr(0x3005), chr(0x3006)))


def weight_tier(boldness):
    """보통 대사에 견준 굵기(boldness)가 드는 굵기 칸의 글씨체 — "standard" / "semibold" / "shouting"."""
    return "shouting" if boldness >= _JOINT_BOLD else "semibold" if boldness >= _JOINT_MIDDLE else "standard"


def score_tier(score):
    """굵기 점수만으로 가른 굵은 글씨체 — "semibold" / "shouting", 굵게 쓰지 않으면 None."""
    return "shouting" if score > _BOLD_SCORE else "semibold" if score > _MIDDLE_SCORE else None


_KATAKANA = re.compile("[%s-%s]" % (chr(0x30A0), chr(0x30FF)))


def text_letters(element):
    """(원문에서 부호를 뺀 글자 수, 그 가운데 가타카나의 비율) — 글자가 없으면 (0, 0.0)."""
    text = _PUNCT.sub("", element.original_text or "")
    return (len(text), len(_KATAKANA.findall(text)) / len(text)) if text else (0, 0.0)


def _kanji_share(element):
    """원문에서 부호를 뺀 글자 가운데 한자의 비율 — 글자가 없으면 None."""
    text = _PUNCT.sub("", element.original_text or "")
    return len(_KANJI.findall(text)) / len(text) if text else None


def _blend(stock, measured, count):
    """기본값과 책에서 잰 값을 로그 눈금에서 섞은 값 — 책 쪽 몫은 count ÷ (count + _MIN_BASE_ELEMENTS). 잰 값이 없으면 기본값."""
    if not measured or count <= 0:
        return stock
    share = count / (count + _MIN_BASE_ELEMENTS)
    return math.exp((1 - share) * math.log(stock) + share * math.log(measured))


def _bold_rule(record, names):
    """책의 굵기 기준(_BoldRule). 보통체 글씨 모양이 없는 모델이면 None.

    기준은 흰 바탕·4자 이상 보통체 조각. 글자 크기 기준은 그 조각들의 1단계 글자 크기 가운데 값이고, 보통 대사의 굵기는 그 가운데
    글자 크기가 가운데 값의 _BASE_MIN_SIZE_RATIO배 이상인 조각의 굵기에서 찾는다 (regular_weight). 보통 대사의 세로획은 기준 조각
    가운데 굵기 점수가 _STEM_REGULAR_SCORES 사이인 것들의 세로획 두께 ÷ 글자 크기의 가운데 값이다. 굵기를 잴 조각이
    _MIN_BASE_ELEMENTS보다 적으면 세 값 모두, 세로획을 잰 조각만 그보다 적으면 세로획만 기본값(_STOCK_RULE)과 섞는다 (_blend).
    """
    standard = names.index("standard") if "standard" in names else None
    if standard is None:
        return None
    base = [r for r in record["elements"].values() if int(np.argmax(r["p"])) == standard and _weighable(r)]
    size = float(np.median([r.get("size") or 0 for r in base])) if base else None
    weights = [r["w"] for r in base if (r.get("size") or 0) >= _BASE_MIN_SIZE_RATIO * size]
    rule = _BoldRule(regular_weight(np.log(weights)), size) if weights else None
    low, high = _STEM_REGULAR_SCORES
    stems = [r["v"] / r["size"] for r in base
             if r.get("v") and r.get("size") and low <= rule.score(r["w"], r["size"], _SHORT_CHARS + 1) <= high] if rule else []
    stem = float(np.median(stems)) if stems else None
    common, stock_size, stock_stem = _STOCK_RULE
    if len(weights) >= _MIN_BASE_ELEMENTS:
        return rule._replace(stem=stem if len(stems) >= _MIN_BASE_ELEMENTS else _blend(stock_stem, stem, len(stems)))
    return _BoldRule(_blend(common, rule and rule.common, len(weights)), _blend(stock_size, size, len(base)),
                     _blend(stock_stem, stem, len(stems)))


def _stroke_gain(score):
    """굵기 점수 → 굵은 대사의 획 폭 쪽으로 키울 몫(0~1). _GAIN_PLAIN_SCORE 아래는 0, _BOLD_SCORE 위는 1."""
    return min(max((score - _GAIN_PLAIN_SCORE) / (_BOLD_SCORE - _GAIN_PLAIN_SCORE), 0.0), 1.0)


def _speech_weight(r):
    """말풍선 대사의 굵기 — 크기·굵기 모델이 잰 굵기(w)와 대사 굵기 모델이 잰 굵기(ws, 밝은 바탕의 대사만 있다) 가운데 큰 쪽.
    두 모델은 같은 글씨를 서로 다르게 낮게 잴 때가 있고, 굵게 쓴 대사가 보통으로 나오는 쪽이 그 반대보다 훨씬 눈에 거슬린다 —
    어느 쪽으로든 굵게 재진 대사는 굵게 쓴다."""
    return max(r["w"], r.get("ws") or 0.0)


def _stem_tier(r, bold_rule, chars, kanji=None):
    """말풍선 밖 글의 굵기 점수와 세로획 배율의 기하 평균으로 가른 굵은 글씨체(weight_tier) — 굵지 않거나 세로획을 쓸 수 없으면 None.
    굵은 명조로 쓴 독백·제목은 가로획이 가늘어 굵기 점수만으로는 보통 글로 떨어진다."""
    score = _free_weight(r, bold_rule, chars)
    ratio = bold_rule.stem_ratio(r.get("size"), r.get("v"), kanji)
    if ratio is None or ratio > _FREE_STEM_MAX_GAP * score or not bold_rule.stem_usable(r.get("size"), chars):
        return None
    return weight_tier(math.sqrt(score * ratio))


def _free_weight(r, bold_rule, chars):
    """말풍선 밖 글의 굵기 점수 — 조각 그대로 잰 굵기(w)와 글자 잉크만 남긴 그림으로 잰 굵기(wg, 밝은 바탕의 글만 있다)
    가운데 큰 쪽의 굵기 점수. 톤·그림 위의 글은 조각 그대로 재면 낮게 재지고, 흰 테두리 두른 글·색 글자·아주 큰 제목은 잉크만
    남기면 낮게 재진다 — 어느 쪽으로든 굵게 재진 글은 굵게 쓴다."""
    return bold_rule.score(max(r["w"], r.get("wg") or 0.0), r.get("size"), chars)


def _round_score(r):
    """둥근 후보 한 줄이 둥근 글씨일 점수(0~1) — 획이 통통할수록, 둥근 확률이 높을수록 높다."""
    values = (math.log(r["w"]), r["x"]["round"])
    z = _ROUND_SCORE_INTERCEPT + sum(coef * (value - mean) / std
                                     for value, (mean, std, coef) in zip(values, _ROUND_SCORE_TERMS))
    return 1.0 / (1.0 + math.exp(-z))


def _round_lines(pages, elements):
    """둥근 글꼴로 쓸 조각의 열쇠 — 쪽마다 둥근 후보를 모두 쓰거나 모두 쓰지 않는다 (기준은 _ROUND_SEED_CHARS의 설명)."""
    from src.data_models import TranslationStatus
    chosen = set()
    if "round" in config.PLAIN_STYLES:
        return chosen
    for page in pages:
        candidates = []
        for element in page.text_elements():
            key = _key(page.source_page, element)
            r = elements.get(key)
            if (r and r.get("w") and (r.get("x") or {}).get("round", 0.0) >= _EXTRA_MIN_PROB["round"]
                    and element.translation_status == TranslationStatus.TRANSLATED):
                candidates.append((key, r, _char_count(element)))
        seeds = [r for _, r, chars in candidates if chars >= _ROUND_SEED_CHARS]
        if len(seeds) > 1 or (len(seeds) == 1 and _round_score(seeds[0]) >= _ROUND_SEED_SCORE):
            chosen.update(key for key, _, _ in candidates)
    return chosen


def _drawn_share(r, names):
    """손으로 쓴 글씨일 확률 — 손글씨와 붓글씨의 합. 굵은 손글씨는 모델이 두 분류에 나눠 답해, 하나씩 보면 확신한 글씨도
    문턱에 못 미친다."""
    hand = r["p"][names.index("handwriting")] if "handwriting" in names else 0.0
    return hand + (r.get("x") or {}).get("brush", 0.0)


def _extra_shape(r, names, round_ok):
    """그 조각을 쓸 굵은 장식 글씨 칸(round·brush) — 그 분류의 확률이 _EXTRA_MIN_PROB 이상이고 쓰기로 한 칸일 때만, 아니면
    None. 둥근 글씨는 쪽 단위 기준을 넘은 줄(round_ok)만 쓰고, 붓글씨가 1위면 손글씨의 확률을 더해 견준다."""
    extra = r.get("x")
    if not extra:
        return None
    shape = max(extra, key=extra.get)
    key = _EXTRA_SHAPE_TO_FONT_KEY[shape]
    prob = _drawn_share(r, names) if _top_shape(r, names)[0] == "brush" else extra[shape]
    if prob < _EXTRA_MIN_PROB[shape] or key in config.PLAIN_STYLES or (shape == "round" and not round_ok):
        return None
    return key


def _top_shape(r, names):
    """모델이 1위로 본 분류와 그 확률 — 보통체에 더해 둔 굵은 장식 글씨의 확률(x)은 도로 떼어 놓고 본다."""
    probs = dict(zip(names, r["p"]))
    extra = r.get("x") or {}
    if "standard" in probs:
        probs["standard"] -= sum(extra.values())
    probs.update(extra)
    shape = max(probs, key=probs.get)
    return shape, probs[shape]


def _settle_split_shapes(choices, elements, names, texts, loose, judge):
    """한 글씨로 쓴 글이 장식 글꼴과 다른 글꼴로 갈렸으면 모양 확률을 글자 수로 가중해 평균하고 그 확률로 다시 판정한다 (묶는
    조건은 _POOL_MIN_PROB의 설명). 합친 확률이 문턱을 넘으면 모두 그 장식 글꼴로 쓰고, 못 넘으면 장식 글꼴로 쓰려던 말풍선 대사를
    굵기 판정에 맡긴다. 말풍선 밖 글은 간판·표지처럼 다른 글씨가 섞여 장식 글꼴에서 내리지는 않는다.

    choices: {열쇠: (글꼴 설정 키, 이유)} — 그 자리에서 고친다. texts: 번역해 식자할 조각 {열쇠: 대사 객체}, loose: 말풍선 밖 글의
    열쇠, judge: (조각 기록, 대사 객체, 말풍선 안인가, 둥근 글꼴을 쓸 수 있는가) → (글꼴 설정 키, 이유). 다시 판정한 조각의 합친
    기록 {열쇠: 기록}을 돌려준다."""
    slots = {_EXTRA_SHAPE_TO_FONT_KEY.get(name) or _SHAPE_TO_FONT_KEY[name] for name in _POOL_SHAPES}
    shares = {}
    for key in texts:
        r = elements[key]
        if r.get("w") and r.get("size") and not r.get("hollow"):
            probs = {**dict(zip(names, r["p"])), **(r.get("x") or {})}
            shares[key] = [probs.get(name, 0.0) for name in _POOL_SHAPES]

    def linked(a, b):
        first, second = elements[a], elements[b]
        return (any(min(pair) >= _POOL_MIN_PROB for pair in zip(shares[a], shares[b]))
                and bool(first.get("inv")) == bool(second.get("inv")) and (a in loose) == (b in loose)
                and max(first["w"], second["w"]) <= _POOL_STROKE * min(first["w"], second["w"])
                and max(first["size"], second["size"]) <= _POOL_SIZE * min(first["size"], second["size"]))

    pooled = {}
    for group in linked_groups(list(shares), linked):
        before = {choices[key][0] for key in group}
        if len(before) == 1 or not before & slots:
            continue
        chars = [max(1, _char_count(texts[key])) for key in group]

        def mean(values, chars=chars):
            return sum(count * value for count, value in zip(chars, values)) / sum(chars)

        extras = [elements[key].get("x") or {} for key in group]
        shape = {"p": [mean(column) for column in zip(*(elements[key]["p"] for key in group))],
                 "x": {name: mean([extra.get(name, 0.0) for extra in extras]) for name in set().union(*extras)}}
        records = {key: {**elements[key], **shape} for key in group}
        settled = {key: judge(records[key], texts[key], key not in loose, "round" in before) for key in group}
        after = {style for style, _ in settled.values()}
        if len(after) > 1 or not after <= slots:
            settled = {key: item for key, item in settled.items() if choices[key][0] in slots and key not in loose}
        choices.update(settled)
        pooled.update({key: records[key] for key in settled})
    # 맞출 글꼴로 확신했던 글이 모두 내려갔으면 그 글꼴에 맞춰 둔 말풍선 대사도 제 판정으로 돌린다
    sure = {choices[key][0] for key in texts if choices[key][1] != "page_mate"}
    for key in texts if pooled else ():
        if choices[key][1] == "page_mate" and choices[key][0] not in sure and key not in loose:
            choices[key] = judge(elements[key], texts[key], True, False)
    return pooled


def _join_page_mates(choices, elements, names, loose, typeset):
    """한 쪽 안에서 같은 글씨가 두 글꼴로 갈리지 않게, 확신이 문턱에 못 미친 조각을 그 쪽에서 모델이 확신한 글꼴에 맞춘다.

    choices: {열쇠: (글꼴 설정 키, 이유)} — 그 자리에서 고친다. loose: 말풍선 밖 글의 열쇠, typeset: 번역해 식자할 조각의
    열쇠 (기준이 되는 것도 맞추는 것도 이 조각뿐이다). 모델이 1위로 본 분류가 같은 쪽에 확신한 조각이 있는 글꼴이고 확률이
    _MATE_MIN_PROB 이상인 조각만 맞춘다 (이유 page_mate). 획이 굵은 글꼴은 굵게 쓰려던 조각만, 손글씨는 말풍선 밖 글만,
    호러는 보통체·굵은 보통체로 쓰려던 조각만 — 가는 글씨가 굵은 글꼴로, 말풍선 안의 보통 대사가 손글씨로 바뀌지 않게."""
    confirmed = {style for key, (style, reason) in choices.items()
                 if key in typeset and reason == "shape_model" and style in _MATE_FROM}
    if not confirmed:
        return
    for key, (style, _) in choices.items():
        r = elements[key]
        if key not in typeset or r.get("hollow"):
            continue
        shape, prob = _top_shape(r, names)
        slot = _EXTRA_SHAPE_TO_FONT_KEY.get(shape) or _SHAPE_TO_FONT_KEY.get(shape)
        if slot not in confirmed or slot == style or prob < _MATE_MIN_PROB or style not in _MATE_FROM[slot]:
            continue
        if slot == "handwriting" and key not in loose:
            continue
        if slot == "pop" and key in loose:
            choices[key] = (style, "pop_size_reference")
            continue
        choices[key] = (slot, "page_mate")


def _join_same_lines(page, choices, elements, typeset):
    """한 쪽에서 똑같이 되풀이한 말풍선 대사가 굵은 장식 글꼴과 굵은 보통체로 갈렸으면 장식 글꼴로 맞춘다 (이유 page_mate).
    choices: {열쇠: (글꼴 설정 키, 이유)}는 그 자리에서 고친다. typeset: 번역해 식자할 조각의 열쇠."""
    lines = {}
    for bubble in page.speech_bubbles:
        element = bubble.text_element
        key = _key(page.source_page, element)
        if key in typeset and key in choices and elements[key].get("w") and _char_count(element) >= _SAME_LINE_CHARS:
            lines.setdefault(_PUNCT.sub("", element.original_text), []).append(key)
    for keys in lines.values():
        for sure in keys:
            slot, reason = choices[sure]
            if reason != "shape_model" or slot not in ("round", "brush", "pop"):
                continue
            for key in keys:
                strokes = elements[sure]["w"], elements[key]["w"]
                if (choices[key][0] in _MATE_FROM[slot] and not elements[key].get("hollow")
                        and max(strokes) <= _SAME_LINE_STROKE * min(strokes)):
                    choices[key] = (slot, "page_mate")


def _plain_lone_letters(page, choices, elements, bold_rule, typeset):
    """여유 있는 말풍선에 든 한 글자 대사만 그 쪽에서 홀로 꾸밈 글씨로 판정됐으면 대사로 되돌린다 (이유 lone_letter, 굵으면 굵기 칸의 이유).
    choices: {열쇠: (글꼴 설정 키, 이유)}는 그 자리에서 고친다. typeset: 번역해 식자할 조각의 열쇠."""
    used = Counter(choices[key][0] for key in typeset if key in choices)
    for bubble in page.speech_bubbles:
        element = bubble.text_element
        key = _key(page.source_page, element)
        style, reason = choices.get(key, ("", ""))
        if (key not in typeset or reason != "shape_model" or used[style] > 1 or _char_count(element) != 1
                or style not in _LONE_LETTER_STYLES):
            continue
        (x1, y1, x2, y2), (left, top, right, bottom) = element.text_box[:4], bubble.bubble_box[:4]
        if x2 - x1 < _LONE_LETTER_FILL * min(right - left, bottom - top):
            tier = _speech_tier(elements[key], bold_rule, 1, True, _kanji_share(element))
            choices[key] = tier or ("standard", "lone_letter")


def _thin_speech(page, elements, names, bold_rule):
    """쪽의 말풍선 대사마다 {열쇠: (보통 대사에 견준 굵기, 글자 수, 모델이 1위로 본 분류, 그 확률, 명조 확률)} — 굵기를 잴 수 없는
    글과 어두운 바탕의 흰 글자는 뺀다."""
    speech = {}
    for bubble in page.speech_bubbles:
        element = bubble.text_element
        key = _key(page.source_page, element)
        r = elements.get(key)
        if r is None or not _judgeable(r) or r.get("inv") or r.get("hollow"):
            continue
        chars = _char_count(element)
        weight = bold_rule.boldness(_speech_weight(r), r.get("size"), chars, r.get("v"), _kanji_share(element))
        top = int(np.argmax(r["p"]))
        speech[key] = (weight, chars, names[top], r["p"][top], r["p"][names.index("mincho")] if "mincho" in names else 0.0)
    return speech


def _join_mincho_mates(choices, speech, around):
    """명조로 확신한 대사가 있는 쪽에서, 획이 그 대사만큼 가는 보통체 대사를 해설 글꼴로 맞춘다 — 한 쪽의 명조 대사 가운데 짧은 글만
    고딕으로 갈리지 않게 (이유 mincho_mate, 기준은 _THIN_REACH의 설명). 명조일 수도 있다고 본 손글씨 대사도 맞춘다 (기준은
    _THIN_HAND_MINCHO의 설명). choices: {열쇠: (글꼴 설정 키, 이유)}는 그 자리에서 고친다.
    speech: 그 쪽의 _thin_speech, around: 앞뒤 쪽의 _thin_speech를 주는 함수."""
    def sure(items):
        return [item for item in items.values() if item[2] == "mincho" and item[3] >= MINCHO_MIN_PROB]

    voices = sure(speech)
    hands = {key for key, item in speech.items() if voices and item[2] == "handwriting" and item[4] >= _THIN_HAND_MINCHO}
    if not any(choices.get(key, ("",))[0] == "standard" or key in hands for key in speech):
        return
    if not voices:
        if min((item[0] for item in speech.values()), default=1.0) > 1.0 - _THIN_MIN_GAP:
            return
        for items in around():
            found = sure(items)
            if not found or (sum(item[1] for item in found)
                             < _THIN_PAGE_SHARE * sum(item[1] for item in items.values())):
                return
            voices += found
    voice = float(np.median([item[0] for item in voices]))
    plain = min([1.0] + [weight for weight, chars, shape, prob, _ in speech.values()
                         if shape == "standard" and prob >= _THIN_SURE_PROB and chars >= _THIN_LONG_CHARS])
    if plain - voice < _THIN_MIN_GAP:
        return
    for key, (weight, chars, shape, *_) in speech.items():
        reach = _THIN_SHORT_REACH if chars <= _THIN_SHORT_CHARS else _THIN_REACH
        style = choices.get(key, ("",))[0]
        if ((style == "standard" and shape in ("standard", "mincho") or key in hands and style in ("standard", "handwriting"))
                and weight <= voice + reach * (plain - voice)):
            choices[key] = ("narration", "mincho_mate")


def _join_near_mincho(page, choices, elements, names):
    """모양 모델이 명조로 조금 덜 확신해 보통체로 둔 글을, 같은 쪽에 같은 글자색·비슷한 크기로 쓴 확실한 명조 글이 있으면 해설 글꼴로
    맞춘다 (이유 mincho_mate, 기준은 _NEAR_MINCHO_GLYPH의 설명). choices: {열쇠: (글꼴 설정 키, 이유)}는 그 자리에서 고친다."""
    if "mincho" not in names:
        return
    mincho = names.index("mincho")
    keys = [key for key in (_key(page.source_page, element) for element in page.text_elements())
            if key in choices and int(np.argmax(elements[key]["p"])) == mincho and elements[key].get("g")]
    sure = [elements[key] for key in keys
            if elements[key]["p"][mincho] >= MINCHO_MIN_PROB and choices[key][0] == "narration"]
    for key in keys:
        r = elements[key]
        if (choices[key] == ("standard", "mincho_threshold") and r["p"][mincho] >= _MATE_MIN_PROB
                and any(bool(r.get("inv")) == bool(mate.get("inv"))
                        and max(r["g"], mate["g"]) <= _NEAR_MINCHO_GLYPH * min(r["g"], mate["g"]) for mate in sure)):
            choices[key] = ("narration", "mincho_mate")


def _speech_tier(r, bold_rule, chars, in_bubble, kanji):
    """대사로 쓸 조각의 굵기에 맞는 (글꼴 설정 키, 이유) — 보통 굵기이거나 굵기를 판정할 수 없으면 None. 인수는 _choose와
    같다."""
    if bold_rule is None or not _judgeable(r):
        return None
    if in_bubble:
        return bold_rule.style(_speech_weight(r), r.get("size"), chars, r.get("v"), kanji)
    tier = score_tier(_free_weight(r, bold_rule, chars))
    return (tier, "bold_weight" if tier == "shouting" else "medium_weight") if tier else None


def _choose(r, names, bold_rule, narration_as_standard, chars=0, in_bubble=False, kanji=None, round_ok=False):
    """조각 하나의 (글꼴 설정 키, 이유). chars는 부호를 뺀 글자 수 (굵기 점수가 쓴다), kanji는 원문의 한자 비율 (세로획
    배율을 바로잡는 데 쓴다). 말풍선 대사(in_bubble)는 굵기 점수와 세로획 배율로 가르고(_BoldRule.style), 말풍선 밖 글은
    말풍선 밖 글의 굵기 점수(_free_weight)만으로 가른다 (score_tier). 속 빈 글씨로 잰 말풍선 대사(hollow)는 모양 모델의
    판정과 상관없이 팝 글꼴로 쓴다. 둥근 글씨·붓글씨로 확신한 조각은 그 글꼴로 쓴다 (_extra_shape, round_ok는 그 조각이
    둥근 글씨의 쪽 단위 기준을 넘었는가)."""
    if in_bubble and r.get("hollow"):
        # 속 빈 글씨는 팝 글꼴로 — 외곽선만 획으로 재져 굵기가 가늘게 나오므로, 팝 글꼴을 쓰지 않기로 했으면 굵은 대사로 쓴다
        return ("shouting", "style_off") if "pop" in config.PLAIN_STYLES else ("pop", "hollow_lettering")
    extra = _extra_shape(r, names, round_ok)
    if extra is not None:
        return extra, "shape_model"
    probs = r["p"]
    shape = names[int(np.argmax(probs))]
    reason = "shape_model"
    if _top_shape(r, names)[0] == "handwriting" and _drawn_share(r, names) >= HANDWRITING_MIN_PROB:
        shape = "handwriting"
    elif shape == "handwriting":
        shape, reason = "standard", "handwriting_threshold"
    if _SHAPE_TO_FONT_KEY.get(shape) in config.PLAIN_STYLES:
        shape, reason = "standard", "style_off"  # 쓰지 않기로 한 글씨체 — 평범한 대사처럼 굵기 판정에 맡긴다
    if shape in SHAPE_MIN_PROB and probs[names.index(shape)] < SHAPE_MIN_PROB[shape]:
        # 장식 글씨로 볼 만큼 확신하진 않아도 굵은 제목·외침 글씨인 것은 맞다 — 가는 보통체로 떨어지지 않게 굵은 보통체로.
        # 말풍선 대사의 재진 굵기가 보통이면 보통체로 두고 굵기 판정에 맡긴다 — 호러·각진 글씨는 가늘게도 쓴다. 팝은 속 빈
        # 글씨가 많아 외곽선만 획으로 재지므로 재진 굵기를 믿지 않는다
        if not (shape != "pop" and in_bubble and bold_rule is not None and _judgeable(r) and _JOINT_MIDDLE > bold_rule.boldness(
                _speech_weight(r), r.get("size"), chars, r.get("v"), kanji)):
            return "shouting", "shape_threshold_bold"
        shape, reason = "standard", "shape_threshold"
    if shape == "mincho":
        if narration_as_standard:
            shape, reason = "standard", "mincho_setting"
        elif probs[names.index("mincho")] < MINCHO_MIN_PROB:
            shape, reason = "standard", "mincho_threshold"
        elif in_bubble and (_speech_tier(r, bold_rule, chars, in_bubble, kanji) or ("",))[0] == "shouting":
            shape, reason = "standard", "bold_weight"  # 해설 글꼴은 가늘다 — 굵은 외침은 모양보다 굵기를 따른다
    bold = _speech_tier(r, bold_rule, chars, in_bubble, kanji) if shape == "standard" else None
    if bold is not None:
        return bold
    return _SHAPE_TO_FONT_KEY.get(shape, "standard"), reason


class _BookStyleBasis(NamedTuple):
    names: list
    elements: dict
    bold_rule: Optional[_BoldRule]
    captions: dict
    unreadable: frozenset


def prepare_book_styles(book_pages, output_dir, input_dir, callback=None, *, size_model=None, fingerprints=None):
    """같은 실행에서 바뀌지 않는 원고 측정값과 굵기 기준만 보관한다."""
    return _style_basis(load_or_measure(book_pages, output_dir, input_dir, callback, size_model=size_model,
                                        fingerprints=fingerprints), book_pages)


def _style_basis(record, book_pages):
    names = record.get("classes") or []
    elements = record.get("elements") or {}
    if not names:
        return None
    # 기록에 남은 지운 쪽·옛 좌표 조각이 굵기 기준을 흔들지 않게 한다.
    current = {_key(page.source_page, element) for page in book_pages for element in page.text_elements()}
    bold_rule = _bold_rule({"elements": {k: r for k, r in elements.items() if k in current}}, names)
    captions = record.get("captions")
    missing = current - elements.keys() - set(record.get("too_small", ())) - set(record.get("legacy_skipped", ()))
    unreadable = frozenset(key.rsplit("|", 1)[0] for key in missing)
    return _BookStyleBasis(names, elements, bold_rule, captions if isinstance(captions, dict) else {}, unreadable)


def recorded_styles(book_pages, page, output_dir, input_dir):
    """출력 폴더의 판정 기록만으로 정한 그 쪽의 글씨체 {대사 객체 id: (글씨체 칸, 대사로 쓸 때의 칸)} — 새로 재지 않고 대사도 고치지 않는다.
    기록이 없거나 읽지 못하면 빈 dict. 쪽 안에서 이웃 글과 맞추는 일은 식자가 하므로 그린 글씨체와 다를 수 있다."""
    try:
        with open(os.path.join(output_dir, STYLE_FILE), encoding="utf-8") as f:
            record = json.load(f)
        names = record["classes"]
        record = {**record, "elements": {k: r for k, r in record["elements"].items() if _usable_measurement(r, names)}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    basis = _style_basis(record, book_pages)
    if basis is None:
        return {}
    view = copy.deepcopy(page)
    apply_book_styles(book_pages, [view], output_dir, input_dir, prepared=basis)
    return {id(element): (judged.font_style, judged.speech_style)
            for element, judged in zip(page.text_elements(), view.text_elements())}


# 자동 보통체가 합산 순위에서만 이긴 검은 대사를 표시한다. 글꼴과 책 기준은 여기서 바꾸지 않는다.
def _folded_decoration(r, names):
    p, extra = r["p"], r.get("x") or {}
    if (len(p) != len(names) or len(names) != 6 or set(names) != set(_SHAPE_TO_FONT_KEY)
            or set(extra) != _EXTRA_SHAPE_TO_FONT_KEY.keys()
            or any(p >= _EXTRA_MIN_PROB[shape] for shape, p in extra.items()) or r.get("hollow") or r.get("inv") or r.get("dots")):
        return False
    if any(not math.isfinite(v) or v < 0 for v in (*p, *extra.values())):
        return False
    score = dict(zip(names, p))
    folded = score["standard"]
    if any(folded - v <= 0.0002 for k, v in score.items() if k != "standard"):
        return False
    score["standard"] = round(folded - sum(extra.values()), 4)
    score.update(extra)
    rank = sorted(score, key=score.get, reverse=True)
    return (0 <= score["standard"] <= 0.05 and rank[0] in {"brush", "horror", "handwriting"}
            and score[rank[0]] - score[rank[1]] > 0.0001
            and sum(score[k] for k in ("brush", "round", "horror", "handwriting")) >= 0.85
            and score["round"] < max(score["brush"], 0.10))


def apply_book_styles(book_pages, target_pages, output_dir, input_dir, callback=None, *,
                      prepared=None, size_model=None) -> None:
    """책 단위 판정을 메모리의 대사 객체에만 적용한다. 모델이 없으면 1단계 판정을 유지한다."""
    from src.data_models import TranslationStatus
    for page in target_pages:
        for element in page.text_elements():
            element.folded_decoration = False
    if prepared is None:
        prepared = prepare_book_styles(book_pages, output_dir, input_dir, callback, size_model=size_model)
    if prepared is None:
        logger.warning("글씨체 판정 모델이 없어 1단계 판정을 그대로 씁니다")
        return
    names, elements, bold_rule, captions, _ = prepared
    if not elements:
        return
    # 조각 자체의 판정을 우선하고, 이전 대사집에 전체 상자만 있으면 그 글꼴 근거를 빌린다.
    inherited = {}
    for page in target_pages:
        for text in page.freeform_texts:
            if text.style_source_box:
                key = _key(page.source_page, text)
                parent = _key(page.source_page, text.copy_with(text_box=text.style_source_box))
                if key not in elements and parent in elements:
                    inherited[key] = {k: v for k, v in elements[parent].items() if k not in ("tilt", "sv")}
    if inherited:
        elements = {**elements, **inherited}
    # 번역 답이 도착하면 둥근 글꼴 후보와 그에 따른 책 기준 크기는 달라질 수 있다.
    narration_as_standard = bool(config.NARRATION_AS_STANDARD)
    changed = 0
    round_keys = _round_lines(book_pages, elements)
    book_size = _book_dialogue_size(book_pages, elements, names, bold_rule, narration_as_standard, round_keys)
    match_mincho = bold_rule is not None and not narration_as_standard and "narration" not in config.PLAIN_STYLES
    order_of = {page.source_page: i for i, page in enumerate(book_pages)}

    def judge(r, element, in_bubble, round_ok):
        return _choose(r, names, bold_rule, narration_as_standard, _char_count(element), in_bubble=in_bubble,
                       kanji=_kanji_share(element), round_ok=round_ok)

    @lru_cache(maxsize=None)
    def thin_speech(i):
        return _thin_speech(book_pages[i], elements, names, bold_rule) if 0 <= i < len(book_pages) else {}

    for page in target_pages:
        page.book_dialogue_px = book_size  # 말풍선이 적은 쪽의 대사 크기 기준 (식자가 쓴다)
        # 번역 고치기에서 번역문을 비운 글도 원문의 글씨는 그대로다 — 식자하지는 않지만 함께 판정해, 고치지 않은 글의 글씨체를 지킨다
        whole = book_pages[order_of[page.source_page]] if page.source_page in order_of else page
        emptied = [text for text in whole.text_elements() if text.user_emptied and text.auto_text]
        silent = {id(text) for text in emptied}
        texts_outside = [*page.freeform_texts, *(text for text in whole.freeform_texts if id(text) in silent)]
        loose = {id(text) for text in texts_outside}
        outside = {_key(page.source_page, text) for text in texts_outside}
        choices, typeset, stems = {}, {}, {}
        for element in [*page.text_elements(), *emptied]:
            key = _key(page.source_page, element)
            r = elements.get(key)
            if r is None:
                continue
            style, reason = judge(r, element, id(element) not in loose, key in round_keys)
            if (style in ("standard", "semibold") and id(element) in loose and bold_rule is not None
                    and _judgeable(r)):
                stems[key] = _stem_tier(r, bold_rule, _char_count(element), _kanji_share(element))
            if style == "standard" and id(element) in loose and not narration_as_standard and not r.get("inv"):
                style = "narration"  # 말풍선 밖 평문(해설·속말)은 해설 글꼴로 — 실제 글자색까지 보고 정하는 것은 settle_outside_voices
            choices[key] = (style, reason)
            if element.translation_status == TranslationStatus.TRANSLATED or id(element) in silent:
                typeset[key] = element
        _plain_lone_letters(page, choices, elements, bold_rule, typeset)
        _join_page_mates(choices, elements, names, outside, typeset)
        _join_same_lines(page, choices, elements, typeset)
        pooled = _settle_split_shapes(choices, elements, names, typeset, outside, judge)
        number = order_of.get(page.source_page)
        if match_mincho and number is not None:
            _join_mincho_mates(choices, _thin_speech(page, elements, names, bold_rule),
                               lambda number=number: (thin_speech(number - 1), thin_speech(number + 1)))
        if not narration_as_standard and "narration" not in config.PLAIN_STYLES:
            _join_near_mincho(page, choices, elements, names)
        for element in page.text_elements():
            key = _key(page.source_page, element)
            r = elements.get(key)
            if r is None:
                continue
            kanji = _kanji_share(element)
            style, reason = choices[key]
            seen = pooled.get(key, r)
            element.folded_decoration = (style == "standard" and reason == "shape_model"
                                         and id(element) not in loose and key in typeset and key not in round_keys
                                         and not element.user_edited and not element.unsure_reading
                                         and element.line_box is None and _folded_decoration(seen, names))
            order = np.argsort(seen["p"])[::-1][:3]
            element.font_style_raw = names[int(order[0])]
            element.font_style_scores = {names[int(i)]: seen["p"][int(i)] for i in order}
            if style == "handwriting" and reason == "shape_model":
                element.font_style_raw = "handwriting"  # 보통체에 더해 둔 붓글씨의 확률이 더 커도 1위는 손글씨다
            if style in _EXTRA_SHAPE_TO_FONT_KEY.values():
                # 굵은 장식 글씨로 쓴 조각은 모델이 1위로 본 것도 그 분류다 (보통체에 더하기 전의 확률)
                shape = max(seen["x"], key=seen["x"].get)
                element.font_style_raw = shape
                element.font_style_scores = {shape: seen["x"][shape], **element.font_style_scores}
            element.font_style_reason = reason
            element.ink_scores = tuple(r["ink"]) if r.get("ink") else None
            element.style_inverted = bool(r.get("inv"))  # 어두운 바탕을 뒤집어 잰 흰 글자 (채팅 화면 줄 묶음에 쓴다)
            # 손글씨·장식 글씨를 굵은 대사의 획 폭 쪽으로 얼마나 키울지 — 글꼴은 그대로 두고 획만 키워 그린다 (text_layout).
            # 말풍선 밖 글은 톤·그림 위에서 낮게 재지므로 굵기 칸을 가를 때와 같은 점수를 쓴다
            element.stroke_gain = (
                _stroke_gain(_free_weight(r, bold_rule, _char_count(element)) if id(element) in loose
                             else bold_rule.score(r["w"], r.get("size"), _char_count(element)))
                if style not in OWN_WEIGHT_STYLES and bold_rule is not None and _judgeable(r) else None)
            # 번역 고치기에서 글씨체만 대사로 정한 글의 굵기 칸
            tier = _speech_tier(r, bold_rule, _char_count(element), id(element) not in loose, kanji)
            element.speech_style = tier[0] if tier else "standard"
            # 원문 획 굵기 — 짧은 조각은 획이 적어 튀므로 없음으로 (이어지는 말의 굵기 맞추기가 쓴다)
            weight = _speech_weight(r) if r.get("w") and id(element) not in loose else r.get("w")
            element.stroke_weight = weight if not r.get("short") else None
            # 보통 대사에 견준 굵기와 세로획 배율 (이어지는 말의 굵기 맞추기가 쓴다) — 굵기를 판정하지 않는 조각은 없음으로
            judged = bold_rule is not None and _judgeable(r)
            element.boldness = (bold_rule.boldness(weight, r.get("size"), _char_count(element), r.get("v"), kanji)
                                if judged else None)
            element.stem_ratio = bold_rule.stem_ratio(r.get("size"), r.get("v"), kanji) if judged else None
            # 세로획 배율을 섞지 않은 굵기 점수 (같은 칸의 굵은 대사 곁 대사를 올릴 때 쓴다)
            element.stroke_score = (bold_rule.score(weight, r.get("size"), _char_count(element))
                                    if judged else None)
            # 말풍선 밖 글의 굵기 점수 (같은 칸 말풍선 밖 글의 굵기 칸 맞추기가 쓴다)
            element.weight_score = (_free_weight(r, bold_rule, _char_count(element))
                                    if judged and id(element) in loose else None)
            element.stem_tier, element.plain_style = stems.get(key), None
            element.angle = r.get("tilt", element.angle)
            if r.get("sv") and r.get("size") and element.font_size and r["size"] != element.font_size:
                if element.font_char_ratio:
                    element.font_char_ratio *= r["size"] / element.font_size
                element.font_size = r["size"]
            if element.font_style != style:
                element.font_style = style
                changed += 1
    logger.info("책 단위 글씨체 판정: %d곳을 바꿈 (굵기 기준 %s)", changed,
                "없음" if bold_rule is None
                else f"가장 흔한 굵기 {bold_rule.common:.4f}, 기준 글자 크기 {bold_rule.size:.0f}")
    if not narration_as_standard:
        _caption_boxes_in_narration(target_pages, input_dir, captions, _book_has_captions(book_pages, captions))
    _raise_short_sizes(target_pages, elements)
    judged = [(element, _exact(element.font_size)) for page in target_pages for element in page.text_elements()]
    _match_visible_size(target_pages, elements)
    matched = [_exact(element.font_size) for element, _ in judged]
    _soften_sizes(target_pages, book_size)
    unsized = {id(b.text_element): page.draw_sizes[id(b.text_element)][0] for page in target_pages
               for b in page.speech_bubbles if id(b.text_element) in page.draw_sizes}
    for (element, raw), old in zip(judged, matched):
        pressed = _exact(unsized.get(id(element), element.font_size))
        element.judged_size = float(raw)
        element.unpressed_size = float(old)
        element.drawn_cap = drawn_size_cap(raw, raw * pressed / old if old and pressed != old else raw)
    _match_line_pieces(target_pages)


# 한 줄에서 갈라 낸 조각끼리 맞추는 값 — 크기와 기울기는 줄 전체에서 재어 같지만, 글자 수에 따라 달라지는 판정이 조각마다
# 갈릴 수 있다. 글씨체와 굵기(_LINE_PIECE_VOICE)는 조각마다 따로 두되 (한 줄에 놓였을 뿐 다른 글씨로 쓴 글일 수 있다), 획 굵기를
# 못 잰 조각만 가장 긴 조각의 것을 따른다 — 못 잰 글은 보통 굵기로 식자되어 곁의 굵은 조각과 갈린다
_LINE_PIECE_FIELDS = ("font_size", "font_char_ratio", "angle", "visible_size", "visible_body", "judged_size",
                      "drawn_cap")
_LINE_PIECE_VOICE = ("font_style", "font_style_raw", "font_style_scores", "font_style_reason", "style_inverted", "ink_scores",
                     "stroke_gain",
                     "speech_style", "stroke_weight", "boldness", "stem_ratio", "stroke_score", "weight_score",
                     "stem_tier")


def _match_line_pieces(pages):
    """한 줄에서 갈라 낸 조각(line_box가 같은 말풍선 밖 글)의 크기·기울기를 원문이 가장 긴 조각의 값으로 맞춘다. 획 굵기를
    못 잰 조각은 글씨체·굵기도 그 조각의 것을 따른다."""
    for page in pages:
        lines = {}
        for text in page.freeform_texts:
            if text.line_box:
                lines.setdefault(tuple(text.line_box), []).append(text)
        for pieces in lines.values():
            lead = max(pieces, key=lambda text: len(text.original_text or ""))
            for text in pieces:
                if text is not lead:
                    unmeasured = text.stroke_weight is None and lead.stroke_weight is not None
                    for name in _LINE_PIECE_FIELDS + (_LINE_PIECE_VOICE if unmeasured else ()):
                        setattr(text, name, getattr(lead, name))


def _book_has_captions(book_pages, captions):
    """책에 조건을 다 채운 네모 해설 상자가 _CAPTION_BOOK_BOXES곳 이상 있는가."""
    keys = {_key(page.source_page, bubble.text_element) for page in book_pages for bubble in page.speech_bubbles}
    sure = sum(1 for key, item in (captions or {}).items()
               if key in keys and isinstance(item, list) and len(item) == 3 and item[1] == CAPTION_SURE)
    return sure >= _CAPTION_BOOK_BOXES


def _caption_boxes_in_narration(pages, input_dir, captions=None, in_book=False):
    """꼬리 없는 네모 해설 상자에 든 보통체 대사를 해설 글꼴로 쓴다. 조건을 다 채운 상자를 해설 글꼴로 쓰는 쪽에서는 이어 붙었거나
    테두리가 거친 상자의 보통체와, 홀로 손글씨로 판정된 짧은 상자도 맞춘다. 속말 상자가 있는 쪽(굵거나 꾸민 글씨의 네모 상자가
    _CAPTION_VOICE로 끝난다)은 모양 모델이 명조로 본 상자가 없으면 그대로 둔다 — 이어지는 속말이 명조와 굵은 고딕으로 갈린다.
    책에 해설 상자가 있으면(in_book) 조건을 다 채운 상자가 없는 쪽도 세로글이 든 각진 상자(CAPTION_SQUARE)를 근거로 맞춘다 — 이어지는
    쪽끼리 해설 글꼴이 갈리지 않게 한다. 이때는 굵거나 꾸민 글씨의 상자가 보통체 상자보다 적어야 한다 — 굵은 상자가 많은 쪽은
    보통체만 바꾸면 한 쪽 안에서 갈린다. 기운 상자(CAPTION_TILTED)의 보통체는 근거로 세지 않고, 해설 글꼴로 맞추는 쪽에서만 함께
    맞춘다. 바꾼 수를 돌려준다."""
    changed = 0
    for page in pages:
        candidates = [b for b in page.speech_bubbles
                      if b.text_element.font_style in ("standard", "narration", "handwriting")
                      and (b.text_element.translated_text or "").strip()]
        if all(b.text_element.font_style == "narration" for b in candidates):
            continue
        levels = {}
        boxed = None
        tried = False
        # 시작 뒤 원고가 바뀌었을 수 있다. 유효한 캡션이 있는 쪽만 압축 데이터 지문으로 재확인한다.
        checked, digest = False, None
        styled = [b for b in page.speech_bubbles
                  if b.text_element.font_style not in ("standard", "narration", "handwriting")
                  and (b.text_element.translated_text or "").strip()]
        styled_ids, voiced, heavy, tilted = {id(b) for b in styled}, 0, 0, []
        for bubble in candidates + styled:
            item = (captions or {}).get(_key(page.source_page, bubble.text_element))
            cached = (isinstance(item, list) and len(item) == 3 and item[0] == _caption_key(bubble)
                      and type(item[1]) is int and item[2])
            if cached and not checked:
                checked = True
                from src.checkpoint import file_fingerprint as _file_fingerprint
                try:
                    digest = _file_fingerprint(os.path.join(input_dir, page.source_page))
                except OSError:
                    digest = None
            if cached and digest == item[2]:
                level = item[1]
            else:
                if not tried:
                    tried = True
                    image = read_image_bgr(os.path.join(input_dir, page.source_page))
                    if image is not None:
                        boxed = _caption_bubbles(page, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                if boxed is None:
                    continue
                level = boxed[id(bubble.text_element)]
            if level == CAPTION_TILTED:
                tilted.append(bubble.text_element)
            elif id(bubble) in styled_ids:
                heavy += bool(level)
                if _CAPTION_VOICE.search(bubble.text_element.original_text or ""):
                    voiced = max(voiced, 2 if level == CAPTION_SURE else int(bool(level)))
            elif level:
                levels.setdefault(bubble.text_element.font_style == "handwriting", []).append((level, bubble.text_element))
        plain, odd = levels.get(False, []), levels.get(True, [])
        sure = any(level == CAPTION_SURE for level, _ in plain)
        if not sure and not (in_book and heavy < len(plain) and any(
                level == CAPTION_SQUARE and not _CAPTION_EXCLAIM.search(element.original_text or "")
                for level, element in plain)):
            continue
        if voiced >= (2 if sure else 1) and not any(element.font_style == "narration" for _, element in plain):
            continue
        for element in [e for _, e in plain] + tilted:
            if element.font_style == "standard":
                element.font_style = "narration"
                changed += 1
        if len(plain) > 1 and len(odd) == 1 and _char_count(odd[0][1]) <= _CAPTION_SHORT_CHARS:
            element = odd[0][1]
            element.font_style, element.font_style_reason, element.stroke_gain = "narration", "caption_mate", None
            changed += 1
    if changed:
        logger.info("네모 해설 상자 %d곳을 해설 글꼴로 씁니다", changed)
    return changed


# 원문 글자 폭과 선택한 글꼴의 한글 몸통 높이 비로 식자 기준 크기를 보정한다.
# 목표 크기는 원문 글자 폭 × _VISIBLE_FILL ÷ 한글 높이 비이며, 현재 크기에 _VISIBLE_CHANGE를 곱한 범위로 제한한다.
# 이후 실제 목표 영역에 맞추는 단계에서는 줄바꿈과 크기를 다시 고른다.
_VISIBLE_FILL = 0.95
_VISIBLE_CHANGE = (1.0, 1.3)  # 현재 크기에서 줄이지 않고 최대 1.3배까지 키운다.
# 한글 높이 비는 두 표본으로 재서 낮은 쪽을 쓴다 — 받침 있는 글자가 많은 표본과, 받침 없는 글자가 실제 글만큼 섞인 흔한 음절
# 표본. 받침 없는 글자를 낮게 그리는 글꼴(손글씨)은 앞의 표본만으로는 실제 글보다 크게 재져 글이 작게 식자된다. 글자 높이가
# 고른 글꼴은 두 값이 비슷하다
_VISIBLE_SAMPLE = "한글식자기준본문"
_VISIBLE_COMMON_SAMPLE = "이다가는하고지에서도아니그리을한사있없것"
_BODY_RATIO_CACHE = {}


def _hangul_body_ratio(style_name):
    """그 글씨체 글꼴로 한글을 그렸을 때 잉크 높이 ÷ 글자 크기 (글꼴 파일·글씨체마다 한 번 잰다)."""
    from src.text_renderer import DEFAULT_STYLES, measure_character_body_size
    font_path = config.FONT_MAP.get(style_name, config.DEFAULT_FONT_PATH)
    # 같은 가족 굵은 파일이 없으면 중간 굵기·굵은 대사도 평범한 대사 글꼴(합성 굵게)이라 파일만으로는 못 가른다 — 그릴 때와
    # 같은 합성 굵기로 재고, 그 굵기도 캐시 열쇠에 넣는다 (설정에서 바꿀 수 있다)
    from src.font_strokes import synthetic_bold_amount
    amount = synthetic_bold_amount(style_name)
    key = (font_path, style_name, amount)
    if key not in _BODY_RATIO_CACHE:
        from dataclasses import replace
        style = DEFAULT_STYLES.get(style_name, DEFAULT_STYLES["standard"])
        if amount is not None:
            style = replace(style, embolden=amount > 0, embolden_amount=amount if amount > 0 else 1.0)
        try:
            bodies = [measure_character_body_size(sample, font_path, 100, style)[1]
                      for sample in (_VISIBLE_SAMPLE, _VISIBLE_COMMON_SAMPLE)]
            body = min((value for value in bodies if value > 0), default=0.0)
            _BODY_RATIO_CACHE[key] = body / 100.0 if body > 0 else None
        except Exception:  # noqa: BLE001 — 글꼴을 못 읽으면 보정하지 않는다
            _BODY_RATIO_CACHE[key] = None
    return _BODY_RATIO_CACHE[key]


def rimless_px(element):
    """원문 글자 크기(source_px) — 외곽선 두른 흰 글자는 글자 폭이 검은 외곽선까지 재질 때가 있어, 1단계 크기로 셈한 글자 폭을
    넘지 않게 한다."""
    size, look = source_px(element), element.look or {}
    if (look.get("outline") and look.get("polarity") == "light" and element.visible_size and element.visible_body
            and element.judged_size):
        size = min(size, _VISIBLE_FILL * element.judged_size / _SIZE_PER_GLYPH / element.visible_body)
    return size


def plain_source_px(element):
    """글씨체가 다른 글끼리 견줄 원문 글자 크기 — 보이는 크기는 쓸 글꼴의 한글 높이로 나눈 값이라 같은 원문도 글씨체에 따라 다르다.
    평범한 대사 글꼴로 썼을 때의 크기로 바꾼다. 원문 글자 폭을 못 쟀으면 1단계 크기."""
    plain = _hangul_body_ratio("standard")
    if not element.visible_size or not element.visible_body or not plain:
        return source_px(element)
    return rimless_px(element) * element.visible_body / plain


def _visible_size(size, glyph, body_ratio):
    """(식자 기준 크기, 원문 글자 폭 기준 크기) — 글자 폭을 못 쟀거나 글꼴의 한글 높이 비를 모르면 (크기 그대로, None)."""
    if not glyph or glyph < _MIN_GLYPH_PX or not body_ratio or not size:
        return size, None
    wanted = _VISIBLE_FILL * glyph / body_ratio
    low, high = _VISIBLE_CHANGE
    return int(round(min(high * size, max(low * size, wanted)))), wanted


def _book_dialogue_size(book_pages, elements, names, bold_rule, narration_as_standard, round_keys=frozenset()):
    """책 전체 말풍선 대사의 식자 기준 크기 가운데 값 (말풍선이 적으면 None). round_keys는 둥근 글꼴로 쓸 조각의 열쇠.

    쪽마다의 대사 크기(_match_visible_size로 고친 크기)와 같은 눈금이 되도록, 판정 기록의 1단계 크기와 글자 폭으로 셈한다 —
    대사 객체의 크기는 읽지도 고치지도 않아, 어느 쪽을 먼저 고쳤는지와 상관없이 값이 같다.
    """
    from src.text_filters import median_size
    sizes = []
    for page in book_pages:
        for bubble in page.speech_bubbles:
            element = bubble.text_element
            key = _key(page.source_page, element)
            r = elements.get(key)
            if r is None:
                sizes.append(element.font_size)
                continue
            style, _ = _choose(r, names, bold_rule, narration_as_standard, _char_count(element), in_bubble=True,
                               kanji=_kanji_share(element), round_ok=key in round_keys)
            sizes.append(_visible_size(r.get("size") or element.font_size, r.get("g"), _hangul_body_ratio(style))[0])
    return median_size(sizes)


def harmonize_typeset_freeforms(page, prepared):
    """번역과 로고 제외가 끝난 뒤 실제로 식자할 자동 크기만 다시 맞춘다. 번역 고치기에서 크기를 정한 글도 묶음에 넣어, 이웃
    글의 크기가 그 글을 고치기 전과 같게 한다 (정한 글 자신은 정한 크기로 그린다)."""
    from src.page_structure import harmonize_text_sizes
    page.draw_sizes.clear()
    texts = [t for t in page.freeform_texts if t.freeform_raw_size is not None and (t.translated_text or "").strip()]
    if not texts:
        return
    sizes = harmonize_text_sizes(texts, lambda t: t.freeform_raw_size)
    for text, size in zip(texts, sizes):
        # 외곽선을 걷어내고 다시 잰 줄의 측정값과 글자 비율은 보존한다.
        if prepared and prepared.elements.get(_key(page.source_page, text), {}).get("sv"):
            continue
        if size != text.font_size:
            page.draw_sizes[id(text)] = size, text.font_char_ratio, None


# 그린 글자 크기는 판정 크기의 이 배를 넘지 않는다 (drawn_cap)
_DRAWN_SIZE_CAP = Fraction(11, 10)


def _exact(size):
    return Fraction(str(size or 0))


def drawn_size_cap(judged, pressed=None):
    """그릴 수 있는 가장 큰 크기 — 판정 크기(judged)와 눌러 쓴 기준(pressed) 가운데 작은 쪽의 _DRAWN_SIZE_CAP배.
    판정 크기보다 작아지지는 않는다."""
    judged = _exact(judged)
    return math.floor(max(judged, min(judged, judged if pressed is None else pressed) * _DRAWN_SIZE_CAP))


def _outlier_glyph(element, record):
    if (not record or not element.font_size or element.look_chosen or element.user_edited
            or element.line_box is not None or record.get("tilt") or record.get("dots")
            or _char_count(element) < 3):
        return None
    glyph = record.get("g") or 0
    raw = record.get("raw_g") or glyph
    # 가나는 한자보다 잉크가 작아, 한자가 없는 글의 글자 폭은 글씨 크기보다 작게 잰다 — 줄일 근거로 쓰지 않는다
    if glyph >= 10 and element.font_size >= 1.5 * glyph and _kanji_share(element):
        return glyph
    if raw >= _MIN_GLYPH_PX and raw / 1.75 <= element.font_size <= 0.7 * raw:
        return raw
    return None


# 짧은 대사의 판정 크기를 글자 칸 하한까지 올렸을 때 이 배보다 적게 커지면 그대로 둔다 — 눈에 띄지 않는 차이다
_SHORT_RAISE_MIN = 1.1


def _raise_short_sizes(target_pages, elements):
    """말풍선 안 짧은 대사가 원문 글자 칸의 하한(cell)보다 작게 재졌으면 그 하한까지 올린다. 바꾼 수를 돌려준다.

    잉크에 그림이 섞였을 수 있어 쪽의 보통 대사 크기를 넘기지는 않는다. 번역 고치기에서 크기를 정한 글은 그대로 둔다."""
    from src.text_filters import dialogue_size
    changed = 0
    for page in target_pages:
        dialogue = dialogue_size(page.speech_bubbles, page.book_dialogue_px)
        if not dialogue:
            continue
        for bubble in page.speech_bubbles:
            element = bubble.text_element
            cell = (elements.get(_key(page.source_page, element)) or {}).get("cell")
            if (not cell or not element.font_size or element.size_choice is not None
                    or element.outside_score is not None):
                continue
            size = int(round(min(cell, dialogue)))
            if size < _SHORT_RAISE_MIN * element.font_size:
                continue
            if element.font_char_ratio:
                element.font_char_ratio *= size / element.font_size
            element.font_size = size
            changed += 1
    if changed:
        logger.info("작게 재진 짧은 대사 %d곳의 크기를 원문 글자 칸에 맞춰 올림", changed)
    return changed


def _match_visible_size(target_pages, elements):
    """식자할 글자 크기를 원문 글자 폭과 글꼴의 한글 높이에 맞춘다. 바꾼 수를 돌려준다."""
    changed = 0
    for page in target_pages:
        for element in page.text_elements():
            r = elements.get(_key(page.source_page, element))
            face = "pop" if element.font_style_reason == "pop_size_reference" else element.font_style
            if id(element) in page.draw_sizes and r:
                # 글자 폭 제한도 식자용 크기로 다시 계산한다. 지우기에는 이전 측정값을 그대로 쓴다.
                size, ratio, _ = page.draw_sizes[id(element)]
                width = _limit_glyph(r.get("raw_g"), size / _SIZE_PER_GLYPH if size else None)
                adjusted, visible = _visible_size(size, width, _hangul_body_ratio(face))
                if ratio and size and adjusted != size:
                    ratio *= adjusted / size
                page.draw_sizes[id(element)] = adjusted, ratio, visible
            element.outlier_glyph = _outlier_glyph(element, r)
            element.source_glyph_px = r.get("g") if r else None
            new_size, wanted = _visible_size(element.font_size, element.source_glyph_px,
                                             _hangul_body_ratio(face))
            if wanted is None:
                continue
            # 식자 키우기 상한의 기준으로 쓴다 (bubble_jobs._reference_size) — 실행 중 값, 대사집에는 쓰지 않는다
            element.visible_size, element.visible_body = wanted, _hangul_body_ratio(face)
            if new_size == element.font_size:
                continue
            if element.font_char_ratio:
                element.font_char_ratio *= new_size / element.font_size
            element.font_size = new_size
            changed += 1
    if changed:
        logger.info("글꼴의 한글 높이에 맞춰 글자 크기 %d곳을 원문 글자 폭 기준으로 고침", changed)
    return changed


# 말풍선 글의 크기는 책의 보통 대사 크기에서 벗어난 만큼을 눌러서 쓴다 — 식자 기준 크기 = 책 대사 크기 × (크기 ÷ 책 대사
# 크기)^_SIZE_SOFTEN_POWER. 사람이 식자한 책은 큰 글씨를 원문 비율보다 덜 키우고 작은 글씨도 덜 줄인다. 한글은 같은 말에
# 글자 수가 늘어, 원문 비율 그대로 키우면 말풍선을 원문보다 꽉 채우고 큰 글씨만 쪽에서 튄다. 1이면 누르지 않는다
_SIZE_SOFTEN_POWER = 0.75


def _soften_sizes(target_pages, book_size):
    """말풍선 글의 식자 기준 크기를 책 대사 크기(book_size) 쪽으로 누른다. 바꾼 수를 돌려준다.

    말풍선 밖 글과 탐지기가 말풍선 밖 글자로 본 말풍선 대사(outside_score)는 그대로 둔다. 번역 고치기에서 크기를 정한 줄도
    그대로 두되, 누른 값을 draw_sizes에 따로 적는다 — 이웃 글의 크기는 그 값으로 맞춘다.
    원문 글자 폭 기준 크기(visible_size)와 글자 높이 비도 같은 배율로 고쳐, 키우기 상한과 줄바꿈 채점이 누른 크기를 기준으로
    삼게 한다."""
    if not book_size or _SIZE_SOFTEN_POWER >= 1.0:
        return 0
    changed = 0
    for page in target_pages:
        for bubble in page.speech_bubbles:
            element = bubble.text_element
            size = float(element.font_size or 0)
            if size <= 0 or element.outside_score is not None:
                continue
            new_size = max(1, int(round(book_size * (size / book_size) ** _SIZE_SOFTEN_POWER)))
            if new_size == size:
                continue
            ratio = new_size / size
            if element.size_choice is not None:
                page.draw_sizes[id(element)] = (new_size, element.font_char_ratio and element.font_char_ratio * ratio,
                                                element.visible_size and element.visible_size * ratio)
                continue
            if element.font_char_ratio:
                element.font_char_ratio *= ratio
            if getattr(element, "visible_size", None):
                element.visible_size *= ratio
            element.font_size = new_size
            changed += 1
    if changed:
        logger.info("말풍선 글 %d곳의 크기를 책 대사 크기(%s) 쪽으로 눌러 씀", changed, book_size)
    return changed

