"""모델 파일을 번역을 시작할 때 진행을 알리며 받는다 — 처음 실행하는 사람이 손으로 받지 않게.

직접 만든 모델은 GitHub 릴리즈에서 받아 제자리(data/models)에 둔다. Hugging Face의 모델(읽기·지우기)은 큰 가중치 파일만 여기서
미리 받고, 설정 같은 작은 파일은 각 모듈이 읽을 때 받는다. 릴리즈에서 받는 곳은 모델 전용 릴리즈 태그(RELEASE_TAG) 하나에 고정한다 — 프로그램을 새로
릴리즈해도 모델을 다시 올리지 않고, 모델이 바뀌면 그 릴리즈의 파일을 새 이름의 파일로 바꿔 올리고 여기 이름·크기·해시를
고친다 (이름이 같으면 먼저 받은 사람의 옛 파일이 그대로 남는다).

이미 있는 파일은 절대 덮어쓰지 않는다(새로 학습한 모델을 그 자리에 두고 시험하는 경우가 있다). 없는 파일만
받아서 해시가 맞을 때만 제자리로 옮긴다. 릴리즈를 올릴 때는 `python -m src.model_files`로 지금 파일의
크기·해시를 찍어 MODEL_FILES에 옮긴다.
"""
import hashlib
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from src import config
from src.progress import PipelinePhase, ProgressEvent
from src.utils import replace_file

logger = logging.getLogger(__name__)

RELEASE_TAG = "models-v1"
RELEASE_BASE = f"https://github.com/DoohyunHeo/talkak-manga-translator/releases/download/{RELEASE_TAG}"
_CHUNK = 1 << 20
_ATTEMPTS = 3
_PROGRESS_EVERY_SEC = 0.5


class ModelDownloadError(RuntimeError):
    """모델 파일을 받지 못했다 — 화면에 그대로 보여 줄 수 있는 문장을 담는다."""


class _Stopped(Exception):
    """받는 중에 멈춰 달라고 했다."""


@dataclass(frozen=True)
class ModelFile:
    config_field: str   # 이 파일의 경로를 담은 config 필드
    asset: str          # 릴리즈에 올린 파일 이름
    size: int
    sha256: str
    label: str          # 화면에 보일 이름


MODEL_FILES: List[ModelFile] = [
    ModelFile("MODEL_PATH", "MangaTextDetector-RFDETR.pt", 137876924,
              "faaf4f2b7cab91a1869504f006e982ff6232aac2481c61ded9c3428b5d757965", "글자 찾기 모델"),
    ModelFile("FONT_STYLE6_MODEL_PATH", "font_style8_analyzer_v3.pth", 59771315,
              "82e6ee4afb0efce3d60ea35c232c8dacdcdf018d6d95fb5b5243a161066c29ff", "글씨 모양 모델"),
    ModelFile("FONT_SIZE_MODEL_PATH", "font_size_weight.pth", 55698927,
              "dec7436e36d066085fa9c88aaad526177b98f56936675026bb6bce27096f2c34", "글자 크기·굵기 모델"),
    ModelFile("FONT_WEIGHT_MODEL_PATH", "font_weight.pth", 55697987,
              "724aae23b6e101294dcd31d433e888b9bd9b9e3c681e54a2b8537b7557886373", "대사 굵기 모델"),
    ModelFile("TEXT_MASK_MODEL_PATH", "comic_text_mask_manga_v2.pt", 57604192,
              "7e94a50681ee73c9b94cddd062a75ded6ada78deeac09051b5a186c8bfefd8e4", "글자 모양 모델"),
]


# Hugging Face 모델의 (저장소, 판)
HAYAI_MODEL = ("JustANormalTinkerer/hayai-ocr-v2.7-supernova", "90fc61482c33858ee9ea227cd797f6fdff33345c")
CPT_MODEL = ("muscgab/manga-ocr-base-CPT", "783a691a35530dd6d09ca6331b5d58ba9e17bc39")
VL_MODEL = ("sorryhyun/paddleocr-vl-1.8-manga-ft", "f5dd948d65cc616b2f19ceb039a4b7a0c7bfa049")
VL_SUBFOLDER = "v1.1"
LAMA_MODEL = ("dreMaz/AnimeMangaInpainting", None)
LAMA_FILENAME = "lama_large_512px.ckpt"


@dataclass(frozen=True)
class HubFile:
    model: Tuple[str, Optional[str]]
    filename: str
    size: int
    label: str
    config_field: str = ""  # 비우면 Hugging Face 캐시에, 아니면 이 config 필드의 폴더에 둔다

    def ready(self) -> bool:
        if self.config_field:
            return os.path.exists(getattr(config, self.config_field))
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(self.model[0], self.filename, revision=self.model[1]), str)


HUB_FILES: List[HubFile] = [
    HubFile(HAYAI_MODEL, "model.safetensors", 633564960, "글자 읽기 모델"),
    HubFile(CPT_MODEL, "model.safetensors", 446168608, "글자 확인 모델"),
    HubFile(VL_MODEL, f"{VL_SUBFOLDER}/model.safetensors", 1636208082, "글자 다시 읽기 모델"),
    HubFile(LAMA_MODEL, LAMA_FILENAME, 204544673, "글자 지우기 모델", "INPAINT_MANGA_MODEL_PATH"),
]


def missing_files() -> list:
    """아직 받지 않은 모델 파일."""
    return [*(item for item in MODEL_FILES if not os.path.exists(getattr(config, item.config_field))),
            *(item for item in HUB_FILES if not item.ready())]


def ensure_model_files(callback: Optional[Callable[[ProgressEvent], None]] = None,
                       should_stop: Optional[Callable[[], bool]] = None) -> bool:
    """없는 모델 파일을 받는다. 다 있으면(또는 다 받으면) True, 멈춰 달라고 해서 그만두면 False.

    받지 못하면 ModelDownloadError를 낸다 — 이미 받은 파일은 그대로 둔다.
    """
    todo = missing_files()
    for index, item in enumerate(todo, start=1):
        if should_stop and should_stop():
            return False
        download = _download_from_hub if isinstance(item, HubFile) else _download
        if not download(item, index, len(todo), callback, should_stop):
            return False
    return True


def _emit(callback, item, index, count, done, message=""):
    if callback:
        callback(ProgressEvent(PipelinePhase.LOADING_MODELS, done, item.size, message, extras={
            "download": item.label, "file_index": index, "file_count": count,
            "done_bytes": done, "total_bytes": item.size,
        }))


def _download(item: ModelFile, index: int, count: int, callback, should_stop) -> bool:
    path = getattr(config, item.config_field)
    url = f"{RELEASE_BASE}/{item.asset}"
    part = path + ".part"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _emit(callback, item, index, count, 0, f"모델 파일 받는 중 ({index}/{count}): {item.asset}")
    last_error = None
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            digest, done, last_sent = hashlib.sha256(), 0, 0.0
            request = urllib.request.Request(url, headers={"User-Agent": "talkak-manga-translator"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                while True:
                    if should_stop and should_stop():
                        out.close()
                        os.remove(part)
                        return False
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if time.monotonic() - last_sent >= _PROGRESS_EVERY_SEC:
                        _emit(callback, item, index, count, done)  # 문구 없는 진행 알림은 '자세한 기록'에 남지 않는다
                        last_sent = time.monotonic()
            if done != item.size or digest.hexdigest() != item.sha256:
                raise ValueError(f"받은 파일이 맞지 않습니다 (크기 {done}/{item.size})")
            replace_file(part, path)
            _emit(callback, item, index, count, item.size, f"모델 파일을 받았습니다: {item.asset}")
            logger.info("모델 파일을 받았습니다: %s -> %s", url, path)
            return True
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 404:
                break  # 릴리즈에 파일이 없다 — 다시 해도 같다
        except (urllib.error.URLError, OSError, ValueError) as e:
            last_error = e
        logger.warning("모델 파일 받기 실패 (%d/%d): %s — %s", attempt, _ATTEMPTS, url, last_error)
        if os.path.exists(part):
            os.remove(part)
        if attempt < _ATTEMPTS:
            time.sleep(2 * attempt)
    raise ModelDownloadError(_message(item, last_error)) from last_error


def _progress_bar(report):
    """huggingface_hub이 받은 만큼 알리는 진행 막대 — 그리지 않고 report(받은 바이트 수)를 부른다."""
    class Bar:
        def __init__(self, *_, total=None, initial=0, **__):
            self.total, self.written, self.received = total, initial or 0, initial or 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __getattr__(self, name):  # 막대의 모양을 바꾸는 함수들
            return lambda *_, **__: None

        def update(self, count=1):
            self.written += count or 0
            report(max(self.written, self.received))

        def update_transfer(self, count):
            self.received += count or 0
            report(max(self.written, self.received))
    return Bar


def _download_from_hub(item: HubFile, index: int, count: int, callback, should_stop) -> bool:
    from huggingface_hub import hf_hub_download

    last_sent, caller = 0.0, threading.get_ident()

    def report(done):
        nonlocal last_sent
        # 라이브러리가 제 스레드에서 알리는 받기는 오류로 끊을 수 없다 — 그때는 이 파일을 다 받은 뒤에 멈춘다
        if should_stop and should_stop() and threading.get_ident() == caller:
            raise _Stopped
        if time.monotonic() - last_sent >= _PROGRESS_EVERY_SEC:
            _emit(callback, item, index, count, min(done, item.size - 1))
            last_sent = time.monotonic()

    place = {"local_dir": os.path.dirname(getattr(config, item.config_field)) or "."} if item.config_field else {}
    _emit(callback, item, index, count, 0, f"모델 파일 받는 중 ({index}/{count}): {item.label}")
    last_error = None
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            hf_hub_download(item.model[0], item.filename, revision=item.model[1], tqdm_class=_progress_bar(report), **place)
            if should_stop and should_stop():
                return False
            _emit(callback, item, index, count, item.size, f"모델 파일을 받았습니다: {item.label}")
            return True
        except _Stopped:
            return False
        except Exception as e:  # noqa: BLE001 — 라이브러리의 연결 오류는 갈래가 많다
            last_error = e
            logger.warning("모델 파일 받기 실패 (%d/%d): %s — %s", attempt, _ATTEMPTS, item.label, e)
        if should_stop and should_stop():
            return False
        if attempt < _ATTEMPTS:
            time.sleep(2 * attempt)
    if getattr(last_error, "errno", None) == 28:
        raise ModelDownloadError(_message(item, last_error)) from last_error
    refused = getattr(getattr(last_error, "response", None), "status_code", None) in (401, 403, 404)
    raise ModelDownloadError(f"{item.label} 파일을 " + ("내려받을 곳에서 받을 수 없습니다. 잠시 뒤에 다시 시도하세요." if refused else
                             "받지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요.")) from last_error


def _message(item: ModelFile, error) -> str:
    if isinstance(error, urllib.error.HTTPError) and error.code == 404:
        return (f"{item.label} 파일을 내려받을 곳에서 찾지 못했습니다. 잠시 뒤에 다시 시도하거나, "
                f"GitHub 릴리즈({RELEASE_TAG})에서 {item.asset}를 받아 data/models 폴더에 넣으세요.")
    if isinstance(error, OSError) and not isinstance(error, urllib.error.URLError) and getattr(error, "errno", None) == 28:
        return f"{item.label} 파일을 저장할 공간이 부족합니다. 디스크 공간을 비운 뒤 다시 시도하세요."
    if isinstance(error, ValueError):  # 크기·해시가 맞지 않음 — 받다 깨졌거나 릴리즈 파일이 바뀌었다
        return (f"{item.label} 파일을 받았지만 내용이 맞지 않습니다. 잠시 뒤에 다시 시도하고, 계속되면 "
                f"GitHub 릴리즈({RELEASE_TAG})에서 {item.asset}를 받아 data/models 폴더에 넣으세요.")
    return f"{item.label} 파일을 받지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요."


if __name__ == "__main__":
    # 릴리즈에 올릴 지금 파일의 크기·해시 — MODEL_FILES에 옮겨 적는다
    for item in MODEL_FILES:
        path = getattr(config, item.config_field)
        if not os.path.exists(path):
            print(f"# 없음: {path}", file=sys.stderr)
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(_CHUNK), b""):
                digest.update(block)
        print(f'ModelFile("{item.config_field}", "{item.asset}", {os.path.getsize(path)}, "{digest.hexdigest()}", "{item.label}"),')
