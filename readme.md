# 딸깍 (talkak-manga-translator)

![Windows 10/11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4) ![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue)

일본 만화 페이지 이미지가 든 폴더를 넣으면 한국어로 번역하고, 원문을 지운 자리에 한글을 다시 써 넣어(식자) 주는 Windows 프로그램입니다.

글자를 찾아 읽고(OCR) 원문을 지워 한글을 얹는 작업은 내 PC에서 돌아갑니다. 번역만 이미 쓰고 있는 AI 구독(Claude, ChatGPT, Gemini 중 하나)으로 보내므로 API 키가 필요 없습니다.

Windows 10/11과 AI 구독 계정 하나가 있으면 됩니다. NVIDIA 그래픽카드가 있으면 훨씬 빠르고, 없으면 CPU로 돌아 많이 느립니다. 아래 순서대로 압축을 풀고 `launch.bat`을 실행하세요.

<!-- 스크린샷: 번역 전 일본어 원문과 번역·식자를 마친 한국어 페이지 비교 -->

## 어떤 결과가 나오나요

만화 폴더를 넣고 번역을 돌리면, 원고 폴더 옆에 `<폴더 이름>_번역` 폴더가 생기며 같은 파일 이름으로 완성된 페이지가 저장됩니다. 번역은 페이지를 한 장씩 떼어 보내지 않고 최대 12페이지씩 묶어 읽는 순서대로 넘깁니다. 앞뒤 장면 문맥을 같이 보므로 말투나 대화 흐름이 자연스럽게 이어집니다.

말풍선 안의 글자는 테두리 선을 살려 지웁니다. 옷이나 스크린톤, 배경 그림 위에 적힌 글자는 주변을 사각형으로 덮어 버리지 않고 글자 획 모양만 따라 지워 뒤의 무늬와 그림을 살립니다. 한글을 얹을 때는 원문 글자의 크기와 굵기, 기울기를 재서 비슷하게 맞춥니다. '먹어 버렸어'나 '할 수 있어'처럼 붙여 읽는 말이 두 줄로 쪼개지거나 문장 부호로 줄이 시작하지 않도록 한국어 줄바꿈 관행도 따릅니다.

배경 효과음과 의태어는 기본적으로 번역하지 않고 원문 그대로 둡니다. 함께 번역하고 싶다면 설정에서 **효과음도 번역하기**를 켜면 됩니다.

## 준비물

| 항목 | 필요한 환경 |
|---|---|
| 운영체제 | Windows 10 / 11 (64비트) |
| 그래픽카드 | NVIDIA, VRAM(그래픽카드 메모리) 6GB 이상 (8GB 이상 권장). 없으면 CPU로 돌지만 많이 느립니다 |
| 디스크 | 약 10GB (프로그램 5GB, 모델 4GB 남짓) |
| 인터넷 | 처음 설치할 때 약 3.3GB, 첫 번역 때 모델 약 4GB 다운로드 |
| 번역 AI | [Antigravity CLI](https://antigravity.google/), [Claude Code](https://github.com/anthropics/claude-code), [Codex CLI](https://github.com/openai/codex) 가운데 하나의 계정. 셋 다 없으면 실행 파일이 무엇을 쓸지 묻고 설치합니다 |

Python이나 필요한 패키지를 미리 설치해 둘 필요는 없습니다.

### 그래픽카드 메모리와 배치 크기

번역하는 동안 VRAM을 5GB쯤 씁니다. 대부분은 모델이 차지하는 몫입니다. 설정의 **배치 크기**는 한 번에 처리하는 양입니다.

| VRAM | 권장 배치 크기 | 비고 |
|---|---|---|
| 6GB 미만 | — | 동작을 확인하지 않았습니다. |
| 6GB | 기본의 1/4 | 글자를 다시 읽을 때만 해당 모델을 그래픽카드에 올립니다. |
| 8GB 이상 | 기본 | 권장 설정입니다. |

RTX 5070 Ti(16GB)에서 화면 등에 쓸 1.5GB를 뺀 뒤 프로그램이 쓸 수 있는 메모리를 각각 4.5GB와 6.5GB로 제한해 20쪽을 끝까지 처리했습니다. 실제 6GB·8GB 카드에서 시험한 것은 아닙니다. 원고나 다른 프로그램에 따라 메모리가 부족할 수 있습니다. 배치 크기를 바꾸면 일부 글자를 다르게 읽을 수도 있습니다.

## 시작하기

1. [ZIP으로 받기](../../archive/refs/heads/master.zip)로 저장소를 내려받아 원하는 곳에 압축을 풉니다(`git clone`도 가능합니다).
2. 폴더 안의 `launch.bat`을 더블클릭합니다. 처음 실행하면 추가 설치에 디스크 공간이 약 10GB 필요하다고 안내한 뒤 설치 여부를 묻고, 설치된 번역 AI가 없으면 Claude, ChatGPT, Gemini 가운데 무엇을 쓸지 고르게 합니다. 필요한 구성을 설치하고(5~20분쯤) 고른 AI의 로그인 창을 띄우며, 로그인을 마치면 브라우저에 딸깍 화면이 열립니다.
3. 처음 켰을 때는 설정을 영역별로 한 번씩 보여 줍니다. 그대로 두고 **다음**으로 넘겨도 되며, 나중에 설정에서 언제든 바꿀 수 있습니다.
4. 책장이 열리면 만화 페이지 이미지가 든 폴더를 고르고 **번역 시작**을 누릅니다.

첫 번역을 시작할 때 글자 읽기와 지우기에 쓰는 모델 파일(약 4GB, 그중 글자 읽기 약 2.73GB)을 한 번 더 내려받습니다. 다음부터는 `launch.bat`을 열면 곧장 실행됩니다. 함께 뜨는 검은 실행 창을 닫으면 프로그램도 꺼집니다. 브라우저 창만 실수로 닫았다면 실행 창에 적힌 주소(기본 `http://127.0.0.1:7860`)로 다시 열 수 있습니다.

<!-- 스크린샷: 책장과 번역 진행 화면 -->

## 번역 AI 연결하기

번역은 각 AI 서비스의 터미널용 프로그램(CLI)을 통해 요청합니다. 아래 셋 가운데 설치된 것을 쓰며, 설정이 '자동'(기본)이면 표에 적힌 순서대로 고릅니다. 설정에서 원하는 AI를 직접 지정할 수도 있습니다.

셋 다 없으면 처음 실행할 때 Claude, ChatGPT(Codex), Gemini(Antigravity) 가운데 고른 프로그램을 설치하고 로그인 창을 띄웁니다. 이미 설치돼 있는데 로그인만 안 되어 있을 때도 로그인 창이 열립니다. 로그인만 직접 하면 창이 닫히고 프로그램이 켜집니다.

| CLI | 직접 로그인하려면 |
|---|---|
| Antigravity CLI | 터미널에서 `agy` 실행 (구글 계정) |
| Claude Code | `claude` 실행 |
| Codex CLI | `codex login` 실행 |

로그인 상태는 설정의 **연결 확인**으로 점검할 수 있습니다. 번역할 수 있는 양은 구독 한도에 달려 있으며, Antigravity CLI는 Gemini AI Pro 구독 기준으로 다섯 시간 한도마다 단행본 5권쯤(약 천 페이지) 번역되는 것 같습니다. 대사가 많은 작품은 한도에 더 빨리 닿습니다.

## 번역하고 다듬기

### 여러 권 정리하고 한꺼번에 맡기기

책장은 원고 폴더가 들어 있는 PC의 실제 폴더 단위로 책을 묶어 둡니다. 작품별로 폴더를 만들어 책 폴더를 가져오거나 다른 폴더로 옮길 수 있고, 옮길 때는 번역 결과 폴더도 함께 이동합니다. 폴더 안에서는 책마다 표지와 진행 상태, 번역하지 못한 대사 수가 보이며, 아직 끝나지 않은 책이 여러 권이면 한꺼번에 차례로 번역을 맡길 수 있습니다. 번역을 돌리는 동안에는 책 화면에서 읽기 → 번역 → 지우고 쓰기 단계와 남은 시간을 확인합니다.

### 말풍선 고치기와 사전 등록

완성된 페이지를 열면 크게 보면서 원본과 비교할 수 있습니다. 번역이나 글씨 모양이 어색한 말풍선이 있으면 그 자리를 눌러 문장이나 글꼴, 크기를 고치세요. 저장하면 번역 AI에 다시 묻지 않고 그 페이지만 몇 초 만에 다시 씁니다.

인물 이름이나 고유 용어가 마음에 들지 않게 번역됐다면, 원문에서 그 단어를 드래그해 사전에 추가할 수 있습니다. 사전에 올린 표기는 앞으로 번역하는 모든 책에 적용됩니다. 전체적인 말투나 호칭 규칙을 바꾸고 싶다면 설정의 번역 지침을 고치면 됩니다.

<!-- 스크린샷: 페이지 보기와 말풍선 번역 고치기 화면 -->

### 글꼴 바꾸기와 다시 쓰기

식자용 한글 글꼴은 프로그램에 들어 있지 않아 처음에는 Windows 기본 글꼴(맑은 고딕, 바탕)로 씁니다. 만화 분위기에 맞는 글꼴을 쓰려면 설정의 글꼴 화면에서 평범한 대사, 굵은 대사, 해설, 손글씨처럼 글씨 모양별로 고르세요. Windows에 이미 설치된 한글 글꼴은 목록에 자동으로 뜨고, 설치 없이 딸깍에서만 쓰려면 **글꼴 폴더 열기**를 눌러 `.ttf`, `.otf`, `.ttc` 파일을 넣으면 됩니다. 글꼴마다 허용 범위가 다르므로 쓰려는 글꼴의 라이선스는 직접 확인해 주세요.

글꼴을 바꾼 뒤 이미 번역한 책에 적용하고 싶을 때는 책 화면 메뉴(⋯)의 **글자만 다시 쓰기**를 씁니다. 저장해 둔 번역은 그대로 두고 글자만 새로 얹기 때문에 번역을 다시 요청하지 않습니다. 줄이 어색한 자리에서 끊긴다면 같은 메뉴의 **줄바꿈 다듬기**를 누르세요. 번역 문장은 유지한 채 번역 AI에 끊어 읽기 좋은 위치만 물어 다시 씁니다. AI 사용량이 조금 들며, 말풍선이 좁아 어쩔 수 없는 자리는 남을 수 있습니다. 효과음 설정을 바꿨거나 아예 새로 번역하고 싶을 때는 **처음부터 다시 번역**을 고르면 됩니다.

## 문제가 생겼을 때

### 번역이 중간에 멈췄을 때

프로그램을 껐다가 다시 켜도 처음부터 할 필요는 없습니다. 책 화면에서 **이어서 번역**을 누르면 멈춘 곳부터 마저 진행하고, 번역에 실패한 대사가 남아 있으면 그 대사만 다시 요청합니다.

### 모델 파일을 받다가 멈췄을 때

모델은 두 곳에서 내려받습니다.

- 직접 학습한 모델 네 개(글자 찾기, 글씨 모양, 글자 크기·굵기, 대사 굵기 — 합쳐 약 365MB)는 [Releases](../../releases)의 `models-v1`에서 받아 프로그램 폴더의 `data/models`에 저장합니다.
- 글자 읽기 모델(`Hayai OCR 2.7 Supernova`, `Manga OCR Base CPT v2`, `PaddleOCR-VL 1.8 만화판`)과 글자 모양 마스크(`comic-text-mask`)는 Hugging Face 기본 캐시 폴더에, 만화 특화 지우기 모델(`AnimeMangaInpainting`)은 `data/models/anime_lama`에 내려받습니다.

인터넷 연결을 확인하고 번역을 다시 시작하면 이미 받아 둔 파일은 건너뛰고 없는 모델만 다시 받습니다. 직접 학습한 모델 네 개가 계속 안 받아지면 위 Releases의 `models-v1`에서 직접 내려받아 `data/models` 폴더에 넣어도 됩니다.

### 7860번이 아닌 주소로 열릴 때

다른 프로그램이 7860번 포트를 쓰고 있으면 비어 있는 번호를 골라 엽니다. 실제 주소는 실행 창에 표시되며, 특정 번호로 고정하려면 환경 변수 `TALKAK_PORT`를 지정하세요.

## 직접 설치하기

`launch.bat`을 쓰지 않고 터미널에서 직접 환경을 잡으려면 Python 3.11~3.13이 필요합니다. NVIDIA 그래픽카드가 없는 환경이라면 아래 `pip install` 줄에서 `--extra-index-url` 부분을 빼고 실행하세요.

```bash
git clone https://github.com/DoohyunHeo/talkak-manga-translator.git
cd talkak-manga-translator
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python main.py
```

화면은 빌드한 결과(`web/dist`)를 함께 넣어 두어 Node 없이 실행됩니다. 화면 원본(`web/frontend`)을 고쳤을 때만 그 폴더에서 `npm install`과 `npm run build`를 실행하세요.

## 학습 자료와 저작권

직접 학습한 모델 가운데 글자 찾기 모델과 글자 크기·굵기 모델은 [Manga109](http://www.manga109.org/) 데이터셋으로 학습했습니다. 글자 찾기 모델에는 페이지 이미지를, 크기·굵기 모델에는 글자 조각을 썼습니다. Manga109는 학술 목적으로 공개된 데이터셋이며 실린 만화의 저작권은 각 작가에게 있습니다. 이 프로젝트는 비영리로 공개하고, 모델 파일은 상업적으로 쓰지 않습니다.

- Y. Matsui, K. Ito, Y. Aramaki, A. Fujimoto, T. Ogawa, T. Yamasaki, K. Aizawa, "Sketch-based Manga Retrieval using Manga109 Dataset", *Multimedia Tools and Applications*, 2017.
- K. Aizawa, A. Fujimoto, A. Otsubo, T. Ogawa, Y. Matsui, K. Tsubota, H. Ikuta, "Building a Manga Dataset "Manga109" with Annotations for Multimedia Applications", *IEEE MultiMedia*, 2020.

## 이용 안내

입력 이미지에 대한 권리는 사용자에게 있습니다. 권리를 갖고 있거나 허락받은 작품을 개인적이고 합법적인 범위 안에서 이용해 주세요.

## 기반 기술

- 주 판독: [Hayai OCR 2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) · Apache-2.0. 이 판의 모델 코드와 [SigLIP2 설정](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c)을 사용합니다. SigLIP2 가중치는 별도로 받지 않습니다.
- 확인 판독: [Manga OCR Base CPT v2](https://huggingface.co/muscgab/manga-ocr-base-CPT/tree/783a691a35530dd6d09ca6331b5d58ba9e17bc39) · **CC BY-NC-SA 4.0**(저작자 표시·비영리·동일조건 변경허락).
- 다시 읽기: [PaddleOCR-VL 1.8 만화판](https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft/tree/f5dd948d65cc616b2f19ceb039a4b7a0c7bfa049/v1.1) · Apache-2.0. 저장소의 v1.1 폴더를 사용합니다.

[RF-DETR](https://github.com/roboflow/rf-detr) · [comic-text-mask](https://huggingface.co/TareHimself/comic-text-mask) · [AnimeMangaInpainting (LaMa)](https://huggingface.co/dreMaz/AnimeMangaInpainting) · [skia-python](https://github.com/kyamagu/skia-python) · [Kiwi](https://github.com/bab2min/Kiwi)

## 라이선스

코드는 [GPL-3.0](LICENSE)으로 공개합니다. 직접 학습한 모델은 위 학습 자료의 조건에 따라 비영리로만 사용합니다. 외부 모델은 각 모델의 라이선스를 따라야 하며, CPT v2는 상업적 이용을 허용하지 않습니다.
