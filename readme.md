# 딸깍 (TALKAK)

![Windows 10/11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4) ![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue) ![Built with DINOv3](https://img.shields.io/badge/Built%20with-DINOv3-555555)

일본 만화 폴더나 압축 파일(ZIP·CBZ)을 넣고 **딸깍** 한 번만 누르면 바로 읽을 만한 수준의 한국어 번역본을 만들어 주는 Windows용 만화 번역기입니다.

글자 찾기·읽기·원문 지우기·한글 식자는 내 PC에서 돌아가고, 번역만 이미 쓰고 있는 AI 구독(**Claude · ChatGPT · Gemini** 중 하나)으로 연결해 별도 API 키가 필요 없습니다.

---

## 시작하기

1. **[ZIP으로 받기](../../archive/refs/heads/master.zip)**로 내려받아 `C:\TALKAK`처럼 짧은 위치에 압축을 풉니다. 압축을 풀지 않고 ZIP 안에서 실행하면 시작되지 않습니다.
2. 폴더 안의 **`launch.bat`**을 더블클릭합니다.
   - 인터넷에서 받은 파일이라는 경고가 뜨면 **실행**(또는 **추가 정보 → 실행**)을 누릅니다.
   - 처음 실행할 때 필요한 프로그램(약 3GB)을 자동으로 내려받아 설치하고(5~20분), 사용할 번역 AI의 로그인 창을 띄웁니다. Windows에 Microsoft Visual C++ 런타임이 없으면 함께 설치하며, 이때 관리자 승인 창이 한 번 뜹니다.
3. 브라우저에 딸깍 화면이 열리면 만화 폴더나 압축 파일(ZIP·CBZ)을 화면에 끌어다 놓거나 **만화 넣기**로 고른 뒤 **번역 시작**을 누릅니다.
   - 여러 권을 한꺼번에 넣어도 되고, 권마다 나뉜 작품 폴더를 통째로 넣어도 됩니다. RAR·7Z는 압축을 풀어 폴더로 넣어 주세요.
   - 원본은 지금 자리에 그대로 두고, 번역본은 딸깍 폴더 안의 `책장\<폴더>\<책>` 폴더에 같은 파일 이름으로 저장됩니다.
4. 다 된 번역본은 책 화면의 **더 보기(⋯)**에서 CBZ나 ZIP 파일로 내보낼 수 있습니다. 폴더 화면의 **더 보기(⋯)**에서는 번역을 끝낸 책을 한 번에 내보냅니다.

> 첫 번역 시작 시 이미지 처리 모델(약 3.3GB)을 한 번만 자동 다운로드합니다. 이후부터는 `launch.bat` 실행 시 바로 켜집니다.  
> **새 버전으로 바꿀 때**는 딸깍을 끄고, 새로 받은 ZIP의 내용을 **쓰던 폴더에 덮어쓰세요**. 번역한 책과 설정, 사전은 지워지지 않습니다. 다른 폴더에 새로 풀었다면 빈 책장의 **이전 딸깍 폴더에서 가져오기**로 옮겨 올 수 있습니다.
>
> 1.0.4까지 원본 폴더 옆(`<폴더 이름>_번역`)에 저장된 번역본은 책장에 뜨는 안내에서 **책장으로 옮기기**를 누르면 한곳에 모입니다. 옮기지 않아도 그대로 읽고 이어서 번역할 수 있습니다.
>
> 검은 실행 창을 닫으면 프로그램이 종료되며, 브라우저 탭만 닫혔다면 `http://127.0.0.1:7860`(또는 실행 창에 표시된 주소)으로 다시 열면 됩니다.

---

## 시스템 요구사항

Python이나 개발 도구를 미리 설치할 필요는 없습니다.

| 항목 | 최소 사양 | 권장 사양 |
|---|---|---|
| **운영체제** | Windows 10 / 11 (64비트) | Windows 10 / 11 (64비트) |
| **CPU** | 4코어 이상 | 6코어 이상 |
| **RAM** | 16GB | 16GB ~ 32GB |
| **그래픽카드 (GPU)** | NVIDIA VRAM 6GB *(설정: 배치 크기 1/4)* | NVIDIA VRAM 8GB 이상 *(12GB 이상 쾌적)* |
| **디스크 여유 공간** | 약 10GB *(프로그램 약 5GB + 모델 약 3.3GB)* | 약 10GB 이상 |
| **번역 AI** | Claude · ChatGPT · Gemini 중 1개 계정 | 동일 |

- NVIDIA 그래픽카드가 없어도 CPU로 동작하지만 처리 속도가 크게 느려집니다.
- 모델은 처음 번역할 때 한 번 받습니다. 받는 동안 진행 상황이 화면에 표시됩니다.
- 모델 가운데 약 2.7GB는 프로그램 폴더가 아니라 사용자 폴더(보통 C 드라이브의 `.cache\huggingface`)에 저장됩니다.
- VRAM이 6GB인 경우 설정에서 **배치 크기**를 낮추면(`기본의 1/4`) 메모리 부족을 줄일 수 있습니다.

---

## 번역 AI 연결

처음 화면이나 설정의 **번역**에서 쓸 AI의 **설치하고 로그인**을 누르면, 필요한 도구를 설치하고 로그인 창을 엽니다. 그 창에서 로그인하면 자동으로 연결됩니다. 둘 이상 연결했다면 **번역에 쓸 AI**에서 고를 수 있습니다.

도구를 이미 직접 설치해 로그인했다면 그대로 사용합니다.

| 번역 AI | 도구 | 도구를 직접 설치했을 때의 로그인 명령 |
|---|---|---|
| **Claude** | [Claude Code](https://github.com/anthropics/claude-code) | `claude` |
| **ChatGPT** | [Codex CLI](https://github.com/openai/codex) | `codex login` |
| **Gemini** | [Antigravity CLI](https://antigravity.google/) | `agy` |

- 번역 가능 분량은 사용 중인 구독 한도에 따릅니다. (월 3만 원대 구독 기준 5시간 한도당 단행본 약 5권, 약 1,000쪽 수준)

---

## 사용 팁

- **여러 권 한꺼번에 번역**: 작품별 폴더로 책을 정리하고, 미완료된 여러 권을 대기열에 올려 차례로 번역할 수 있습니다. **책 고르기**로 원하는 책만 골라 번역하거나, 글자만 다시 쓰거나, 다른 폴더로 옮기거나, 책장에서 뺄 수도 있습니다. 대기열은 순서를 바꾸거나 멈췄다가 이어서 할 수 있고, 프로그램을 껐다 켜도 남습니다. 책이 8권 이상이면 이름으로 찾는 칸이 나타납니다.
- **읽기 화면**: 읽던 쪽부터 이어 읽고, 마지막 쪽에서 다음 권으로 넘어갑니다. 원본과 번역본을 바꿔 가며 보거나 나란히 볼 수 있습니다.
  - 넘기기: `←` `→` · `Space`(다음) · `Shift`+`Space`(이전) · `Home` / `End`(첫 쪽 / 마지막 쪽)
  - 비교: `V`(번역 ↔ 원본)
  - 크기: `+` `-` · `0`(쪽 전체) · `Ctrl`+마우스 휠 · 그림 두 번 클릭. 확대한 쪽은 끌어서 옮깁니다.
- **페이지 위 직접 수정**: 읽기 화면에서 말풍선을 클릭해 문장·글꼴·크기·굵기·색·기울기·회전 각도·가로세로 방향을 바꿀 수 있습니다. 파란 상자를 드래그하면 위치가 옮겨지고, 좌우 손잡이를 드래그하면 글 상자 폭이 바뀝니다. Enter 줄바꿈이 그대로 유지되며, 저장(`Ctrl`+`S`) 시 AI 재호출 없이 몇 초 만에 해당 페이지만 다시 씁니다.
  - 번역에서 빠진 글자는 **빠진 대사 넣기**로 그 자리에 상자를 그리고 번역을 직접 넣습니다.
  - 광고나 낙서처럼 필요 없는 글자는 **번역 없이 글자만 지우기**를 켜면 지우기만 합니다.
  - **여러 대사 한꺼번에 바꾸기**로 대사를 여러 개 골라 원문으로 두거나 글자만 지울 수 있습니다.
- **한 쪽만 다시 번역**: 읽기 화면 위쪽 **이 쪽** 메뉴의 **이 쪽만 다시 번역**에서 번역만 다시 받거나, 글 찾기부터 다시 할 수 있습니다. 새 번역이 마음에 들지 않으면 같은 메뉴의 **다시 번역하기 전으로 되돌리기**를 누르세요.
- **손볼 쪽만 골라 보기**: 완성하지 못한 쪽이나 고친 내용을 아직 반영하지 않은 쪽이 있으면, 책 화면과 읽기 화면에서 그 쪽만 골라 볼 수 있습니다.
- **용어 사전**: 원문 단어를 드래그해 사전에 등록하면 이후 번역과 현재 책에 통일된 표기를 적용할 수 있습니다.
- **효과음**: 의성어·의태어는 원문 그대로 둡니다. 설정의 **효과음도 번역하기**를 켜면 한국어로 바꾸지만, 아직 실험적 기능이라 일부는 원문으로 남습니다.
- **글꼴 변경 및 재식자**: Windows 설치 글꼴이 자동 표시되며, **글꼴 폴더 열기**에 `.ttf`/`.otf`/`.ttc` 파일을 넣어 딸깍 전용으로 쓸 수 있습니다. 글꼴을 바꾼 뒤에는 메뉴(⋯)의 **글자만 다시 쓰기**로 AI 호출 없이 재식자합니다. *(사용하는 글꼴 라이선스는 직접 확인해 주세요.)*
- **맞닿은 말풍선 크기**: 서로 붙은 말풍선의 글자 크기를 작은 쪽에 맞출지, 큰 쪽에 맞출지, 그대로 둘지 설정의 **글자 쓰기**에서 고릅니다.

---

## 문제 해결

- **번역이 중간에 멈췄어요**: 책 화면에서 **이어서 번역**을 누르면 멈춘 곳부터 마저 진행하고 실패한 대사만 다시 번역합니다. 같은 대사가 계속 실패하면 **직접 입력**을 눌러 번역을 적거나 원문으로 두면 그 쪽이 완성됩니다.
- **번역 AI 로그인이 풀렸어요**: 설정의 **번역**에서 **로그인**을 눌러 다시 로그인하세요. 그 뒤 책 화면의 **이어서 번역**을 누르고, 여러 권을 번역하던 중이면 **대기열 계속하기**를 누르세요.
- **그래픽카드 메모리가 부족하다고 나와요**: 그래픽카드를 쓰는 다른 프로그램을 닫거나, 설정의 **컴퓨터**에서 배치 크기를 낮춘 뒤 다시 시도하세요.
- **원본을 찾지 못했다고 나와요**: 원본을 옮기거나 이름을 바꾸면 나오는 안내입니다. 번역본은 그대로 읽을 수 있습니다. 이어서 번역하거나 고치려면 책 화면의 더 보기(⋯)에서 **원본 위치 다시 지정**으로 지금 위치를 골라 주세요.
- **모델 다운로드가 끊겼어요**: 번역을 다시 누르면 빠진 파일만 이어서 받습니다. 직접 학습한 모델 5종(약 366MB)이 계속 안 받아지면 [Releases (`models-v1`)](../../releases/tag/models-v1)에서 직접 받아 `data/models` 폴더에 넣으세요.
- **7860 포트가 이미 사용 중이에요**: 빈 포트로 자동 실행되며 실행 창에 주소가 표시됩니다. 포트를 고정하려면 환경 변수 `TALKAK_PORT`를 지정하세요.

<details>
<summary>개발자용: 터미널에서 직접 설치·실행하기</summary>

Python 3.11~3.13이 필요합니다. NVIDIA GPU가 없으면 `--extra-index-url` 옵션을 빼고 설치하세요.

```bash
git clone https://github.com/DoohyunHeo/talkak-manga-translator.git
cd talkak-manga-translator
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python main.py
```

웹 화면은 빌드 결과(`web/dist`)가 포함되어 있어 Node 없이 실행됩니다. `web/frontend`를 수정한 경우에만 해당 폴더에서 `npm install && npm run build`를 실행하세요.

</details>

---

## 라이선스 · 학습 자료 · 기반 기술

- **코드 라이선스**: [GPL-3.0](LICENSE). 이 저장소의 코드에 적용되며, 모델 파일은 코드와 별개로 아래 조건을 따릅니다.
- **직접 학습 모델 (비영리 전용)**: 글자 탐지·크기·굵기·글씨 모양·글자 마스크 모델 학습에 학술용 데이터셋 [Manga109](http://www.manga109.org/)와 비공개 만화 원고 자료를 사용했습니다. 글자 마스크 모델은 [comic-text-mask](https://huggingface.co/TareHimself/comic-text-mask)(MIT)를 바탕으로 재학습했습니다. 모델 파일은 상업적으로 사용할 수 없습니다.
  - Y. Matsui et al., *"Sketch-based Manga Retrieval using Manga109 Dataset"*, Multimedia Tools and Applications, 2017.
  - K. Aizawa et al., *"Building a Manga Dataset 'Manga109' with Annotations for Multimedia Applications"*, IEEE MultiMedia, 2020.
- **Built with DINOv3**: 글씨 모양, 글자 크기·굵기, 대사 굵기 모델은 Meta의 [DINOv3](https://github.com/facebookresearch/dinov3)를 바탕으로 학습했으며 [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license)를 따릅니다. 이 모델 파일을 다시 배포할 때도 같은 조건이 적용됩니다. 해당 파일과 조건은 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES/NOTICE.txt)에 정리했습니다.
- **외부 모델 및 라이브러리**:
  - 주 판독: [Hayai OCR 2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) (Apache-2.0, [SigLIP2 설정](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c) 참조)
  - 확인 판독: [Manga OCR Base CPT v2](https://huggingface.co/muscgab/manga-ocr-base-CPT/tree/783a691a35530dd6d09ca6331b5d58ba9e17bc39) (**CC BY-NC-SA 4.0 · 비영리**)
  - 재판독: [PaddleOCR-VL 1.8 만화판](https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft/tree/f5dd948d65cc616b2f19ceb039a4b7a0c7bfa049/v1.1) (Apache-2.0)
  - 기타: [RF-DETR](https://github.com/roboflow/rf-detr) · [AnimeMangaInpainting (LaMa)](https://huggingface.co/dreMaz/AnimeMangaInpainting) · [skia-python](https://github.com/kyamagu/skia-python) · [Kiwi](https://github.com/bab2min/Kiwi)
- **이용 안내**: 입력 이미지의 권리는 사용자에게 있으며, 허락된 작품을 개인적·합법적 범위 안에서 이용해 주세요.
