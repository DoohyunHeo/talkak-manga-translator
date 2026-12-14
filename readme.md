# 딸깍 (talkak-manga-translator)

일본 만화 쪽 그림이 든 폴더를 넣으면, 한국어로 번역하고 식자까지 마친 쪽을 돌려주는 Windows용 프로그램입니다.

글자를 찾아 읽고, 여러 쪽을 묶어 문맥째 번역하고, 원문을 지운 자리에 원문과 비슷한 크기·굵기로 한글을 다시 써 넣습니다. 번역은 이미 쓰고 있는 AI 구독(Antigravity·Claude Code·Codex)으로 하므로 API 키가 필요 없습니다.

<p>
  <img alt="Windows 10/11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4">
  <img alt="License GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-blue">
</p>

## 무엇을 해 주나

- **폴더를 고르고 버튼 한 번** — 만화 쪽 그림이 든 폴더를 고르고 **번역 시작**을 누르면 끝까지 알아서 합니다. 결과는 그 폴더 옆 `<폴더 이름>_번역`에 같은 파일 이름으로 저장됩니다.
- **원문 글씨를 따라가는 식자** — 원문 글자의 크기·굵기·기울기를 재서 그대로 따라 쓰고, 한국어 줄바꿈 관행(붙여 읽는 말은 한 줄에, 문장 부호로 줄을 시작하지 않기)을 지킵니다.
- **문맥을 보는 번역** — 최대 12쪽씩 묶어 읽는 순서대로 번역합니다. 이름·용어를 사전에 추가하면 모든 책에서 그 표기로 번역합니다.
- **깨끗한 지우기** — 말풍선 안은 흔적 없이, 그림 위에 쓰인 글은 글자 모양대로만 지워 뒤의 그림을 살립니다.
- **그 자리에서 고치기** — 쪽 위의 말풍선을 눌러 번역·글꼴·크기를 고치면 그 쪽만 몇 초 만에 다시 씁니다. 번역을 다시 요청하지 않습니다.
- **이어서 하기** — 중간에 꺼도 멈춘 곳부터 이어집니다.

효과음(배경 의성어)은 기본으로 번역하지 않고 원문 그대로 둡니다. 설정에서 켤 수 있습니다.

## 준비물

| | |
|---|---|
| 운영체제 | Windows 10 / 11 (64비트) |
| 그래픽 카드 | NVIDIA, VRAM 6GB 이상(8GB 이상 권장). 없으면 CPU로 돌지만 많이 느립니다 |
| 디스크 | 약 10GB (프로그램 5GB, 모델 4GB 남짓) |
| 인터넷 | 처음 설치할 때 약 3.3GB, 처음 사용할 때 모델 약 4GB를 받습니다 |
| 번역 AI | [Antigravity CLI](https://antigravity.google/), [Claude Code](https://github.com/anthropics/claude-code), [Codex CLI](https://github.com/openai/codex) 가운데 하나의 계정. 셋 다 없으면 실행 파일이 무엇을 쓸지 묻고 설치합니다 |

미리 설치할 것은 없습니다. Python을 비롯해 필요한 것은 실행 파일이 모두 받아 이 폴더 안에 설치합니다.

### 그래픽 카드 메모리와 배치 크기

| 그래픽카드 메모리 | 설정 → 배치 크기 | 안내 |
|---|---|---|
| 6GB 미만 | — | 동작을 확인하지 않았습니다. |
| 6GB | 기본의 1/4 | 글자를 다시 읽을 때만 해당 모델을 그래픽카드에 올립니다. |
| 8GB 이상 | 기본 | 권장 설정입니다. |

RTX 5070 Ti(16GB)에서 화면 등에 쓸 1.5GB를 뺀 뒤 프로그램이 쓸 수 있는 메모리를 각각 4.5GB와 6.5GB로 제한해 20쪽을 끝까지 처리했습니다. 실제 6GB·8GB 카드에서 시험한 것은 아닙니다. 원고나 다른 프로그램에 따라 메모리가 부족할 수 있습니다. 배치 크기를 바꾸면 일부 글자를 다르게 읽을 수도 있습니다.

## 시작하기

1. 이 저장소를 받습니다. [ZIP으로 받기](../../archive/refs/heads/master.zip)를 눌러 받은 뒤 원하는 곳에 풉니다. (`git clone`도 됩니다.)
2. 폴더 안의 **`launch.bat`** 을 더블클릭합니다. 처음에는 추가 설치에 디스크 공간이 약 10GB 필요하다고 알리고 설치할지 묻고, 번역에 쓸 AI(Claude · ChatGPT · Gemini)를 고르게 합니다. 그 뒤로는 필요한 것을 알아서 내려받아 설치하고(5~20분쯤), 고른 AI의 로그인 창을 띄운 다음 켜집니다.
3. 처음 켰을 때는 설정을 영역별로 한 번씩 확인합니다. 그대로 두고 **다음**으로 넘겨도 되고, 나중에 설정에서 언제든 바꿀 수 있습니다.
4. 책장이 열리면 **새 책**을 눌러 만화 쪽 그림이 든 폴더를 고르고 **번역 시작**을 누릅니다.

처음 사용할 때는 모델 파일(약 4GB, 그중 글자 읽기 약 2.73GB)을 한 번 더 내려받습니다. 자체 모델이 이미 있으면 번역을 누르기 전에 읽기 모델을 미리 받을 수 있습니다. 다음부터는 `launch.bat`만 누르면 바로 열립니다.

검은 실행 창을 닫으면 프로그램도 꺼집니다. 브라우저 창만 닫았다면 실행 창에 적힌 주소(기본 `http://127.0.0.1:7860`)로 다시 열 수 있습니다.

## 번역 AI 연결하기

번역은 아래 셋 가운데 설치돼 있는 것이 맡습니다. 설정의 '자동'(기본)은 이 순서로 고르고, 직접 고를 수도 있습니다.

셋 다 없으면 실행 파일이 Claude · ChatGPT(Codex) · Gemini(Antigravity) 가운데 무엇을 쓸지 묻고, 고른 것을 설치한 뒤 로그인 창을 띄웁니다. 그 AI의 계정으로 로그인하면 창이 닫히고 프로그램이 켜집니다. 로그인만은 본인이 해야 합니다. 설치돼 있는데 로그인이 안 돼 있을 때도 실행 파일이 로그인 창을 띄웁니다.

| CLI | 직접 로그인하려면 |
|---|---|
| Antigravity CLI | 터미널에서 `agy` 실행 (구글 계정) |
| Claude Code | `claude` 실행 |
| Codex CLI | `codex login` 실행 |

로그인이 풀렸으면 첫 화면이 알려 줍니다.

번역할 수 있는 양은 구독 한도에 달려 있습니다. Antigravity CLI는 Gemini AI Pro 구독 기준으로 다섯 시간 한도마다 단행본 5권쯤(약 천 쪽) 번역되는 것 같습니다. 대사가 많은 작품은 한도에 더 빨리 도달합니다.

## 글꼴

식자용 한글 글꼴은 들어 있지 않습니다. 처음에는 Windows에 설치된 글꼴(맑은 고딕, 바탕)로 씁니다.

만화다운 느낌을 내려면 원하는 글꼴을 준비해 **설정 → 글꼴**에서 글씨 모양별(평범한 대사·굵은 대사·해설·손글씨 등)로 고르세요.

- Windows에 설치된 한글 글꼴은 목록에 자동으로 표시됩니다.
- 설치하지 않고 쓰려면 **글꼴 폴더 열기**를 눌러 `.ttf`·`.otf` 파일을 넣습니다.

글꼴마다 쓸 수 있는 범위가 다르니, 쓰려는 글꼴의 라이선스는 직접 확인해 주세요.

## 쓰는 법

- **책장** — 책이 폴더별로 묶여 쌓입니다. 책장의 폴더는 원고 폴더가 놓인 실제 폴더이고, **새 폴더**로 위치와 이름을 정해 새로 만들 수 있습니다. 폴더 안에서 **책 가져오기**를 누르면 고른 책 폴더(한 권이든, 여러 권이 든 폴더든)를 그 폴더 안으로 옮겨 오고, **책 옮기기**로 책을 다른 폴더로 옮깁니다. 옮길 때는 번역 결과 폴더도 함께 옮깁니다. 폴더를 열면 책마다 표지와 진행 상태, 번역하지 못한 대사 수가 보이고, 남은 책을 한 번에 차례로 번역할 수 있습니다.
- **책 화면** — 읽기 → 번역 → 지우고 쓰기 세 단계의 진행과 남은 시간을 보여 줍니다. 멈춘 책은 **이어서 번역**으로 잇습니다. 메뉴(⋯)에는 **글자만 다시 쓰기**, **줄바꿈 다듬기**, **처음부터 다시 번역**이 있습니다.
- **쪽 보기** — 한 쪽씩 크게 보고, 막대를 밀어 원본과 비교합니다.
- **번역 고치기** — 말풍선을 눌러 번역을 고치고 그 쪽만 다시 씁니다. 원문에서 이름을 드래그하면 사전에 추가할 수 있습니다.
- **설정** — 번역 AI, 번역 지침, 사전, 글꼴, 글자 쓰기 방식을 바꿉니다.

## 자주 묻는 질문

**중간에 껐는데 처음부터 다시 하나요?**
아니요. 책 화면에서 **이어서 번역**을 누르면 멈춘 곳부터 이어집니다. 번역에 실패한 대사가 있으면 그 대사만 다시 요청합니다.

**번역은 그대로 두고 글꼴만 바꿔 다시 쓰고 싶어요.**
설정에서 글꼴을 바꾼 뒤 책 화면 메뉴(⋯)의 **글자만 다시 쓰기**를 누르세요. 번역을 다시 요청하지 않습니다.

**줄이 어색한 곳에서 바뀌어요.**
책 화면 메뉴(⋯)의 **줄바꿈 다듬기**를 누르면 번역 AI에 줄을 바꾸기 좋은 위치를 물어 다시 씁니다. 번역은 바뀌지 않고, 번역 AI 사용량이 조금 듭니다. 말풍선이 좁아 어쩔 수 없는 곳은 남을 수 있습니다.

**효과음은 왜 안 바뀌나요?**
기본 설정이 효과음·의태어를 원문 그대로 두는 것입니다. 설정에서 **효과음도 번역하기**를 켜고 번역하면 함께 번역합니다.

**모델 파일을 받다가 멈췄어요.**
인터넷 연결을 확인하고 다시 번역을 시작하면 못 받은 파일만 다시 받습니다. 직접 학습한 네 모델은 [Releases](../../releases)의 `models-v1`에서 받아 `data/models` 폴더에 넣을 수 있습니다. 글자 읽기·지우기 모델은 별도입니다. 아래 모델 링크가 열리는지 확인한 뒤 다시 시도하세요.

**화면이 7860번이 아닌 주소로 열려요.**
그 번호를 다른 프로그램이 쓰고 있으면 비어 있는 번호로 엽니다. 실제 주소는 실행 창에 적힙니다. 번호를 정하려면 환경 변수 `TALKAK_PORT`를 쓰세요.

## 직접 설치하기

`launch.bat`이 하는 일을 손으로 하려면 다음과 같습니다. Python 3.11~3.13이 있어야 합니다. NVIDIA 그래픽 카드가 없으면 `--extra-index-url` 부분을 빼세요.

```bash
git clone https://github.com/DoohyunHeo/talkak-manga-translator.git
cd talkak-manga-translator
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python main.py
```

화면은 빌드한 결과(`web/dist`)를 함께 넣어 두어 Node 없이 실행됩니다. 화면 원본(`web/frontend`)을 고쳤을 때만 그 폴더에서 `npm install`과 `npm run build`를 실행하세요.

## 모델과 학습 자료

직접 학습한 모델 네 개(글자 찾기, 글씨 모양, 글자 크기·굵기, 대사 굵기)는 첫 번역 때 [Releases](../../releases)의 `models-v1`에서 내려받습니다. 읽기·지우기 모델은 Hugging Face에서 내려받습니다.

**글자 찾기 모델과 글자 크기·굵기 모델의 학습에는 [Manga109](http://www.manga109.org/) 데이터셋을 사용했습니다.** 글자 찾기 모델은 쪽 그림을, 크기·굵기 모델은 글자 조각을 썼습니다. Manga109는 학술 목적으로 공개된 데이터셋이고, 실린 만화의 저작권은 각 작가에게 있습니다. 이 프로젝트는 비영리로 공개하며, 모델 파일은 상업적으로 쓰지 않습니다.

- Y. Matsui, K. Ito, Y. Aramaki, A. Fujimoto, T. Ogawa, T. Yamasaki, K. Aizawa, "Sketch-based Manga Retrieval using Manga109 Dataset", *Multimedia Tools and Applications*, 2017.
- K. Aizawa, A. Fujimoto, A. Otsubo, T. Ogawa, Y. Matsui, K. Tsubota, H. Ikuta, "Building a Manga Dataset "Manga109" with Annotations for Multimedia Applications", *IEEE MultiMedia*, 2020.

## 이용 안내

입력 이미지에 대한 권리는 사용자에게 있습니다. 권리를 갖고 있거나 허락받은 작품을, 개인적이고 합법적인 범위 안에서 이용해 주세요.

## 기반 기술

- 주 판독: [Hayai OCR 2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) · Apache-2.0. 이 판의 모델 코드와 [SigLIP2 설정](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c)을 사용합니다. SigLIP2 가중치는 별도로 받지 않습니다.
- 확인 판독: [Manga OCR Base CPT v2](https://huggingface.co/muscgab/manga-ocr-base-CPT/tree/783a691a35530dd6d09ca6331b5d58ba9e17bc39) · **CC BY-NC-SA 4.0**(저작자 표시·비영리·동일조건 변경허락).
- 다시 읽기: [PaddleOCR-VL 1.8 만화판](https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft/tree/f5dd948d65cc616b2f19ceb039a4b7a0c7bfa049/v1.1) · Apache-2.0. 저장소의 v1.1 폴더를 사용합니다.

[RF-DETR](https://github.com/roboflow/rf-detr) · [comic-text-mask](https://huggingface.co/TareHimself/comic-text-mask) · [AnimeMangaInpainting (LaMa)](https://huggingface.co/dreMaz/AnimeMangaInpainting) · [skia-python](https://github.com/kyamagu/skia-python) · [Kiwi](https://github.com/bab2min/Kiwi)

## 라이선스

코드는 [GPL-3.0](LICENSE)으로 공개합니다. 직접 학습한 모델은 위 학습 자료의 조건에 따라 비영리로만 사용합니다. 외부 모델은 각 모델의 라이선스를 따라야 하며, CPT v2는 상업적 이용을 허용하지 않습니다.
