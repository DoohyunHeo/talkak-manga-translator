"""웹 화면 서버 — FastAPI. 빌드한 화면(web/dist)과 화면이 쓰는 API(/api)를 내준다.

이 컴퓨터(127.0.0.1)에서만 열고, 다른 사이트가 이 서버를 부르지 못하게 Host·Origin 머리글을 확인한다.
그림은 책장에 든 책의 원고와 번역본의 쪽 그림만 내준다.
"""
import asyncio
import contextlib
import errno
import hashlib
import json
import logging
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlparse

import cv2
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders

from src import config, translation_cli
from src.font_family import MIDDLE_SHARE
from src.page_source import ArchiveError, page_stamp, read_page, split_archive
from src.utils import list_page_images, natural_key, read_image_bgr, write_image_bgr
from web import ai_connect, editor, export, folder_dialog, library, old_library, sources
from web.jobs import EDITED, PAGE_MODES, RUN_MODES, jobs
from web.state import app_state

logger = logging.getLogger(__name__)

DIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
THUMB_DIR = os.path.join(tempfile.gettempdir(), "talkak_thumbs")
THUMB_LIMIT = 200 * 1024 * 1024  # THUMB_DIR에 남겨 둘 크기의 상한(바이트)
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# 파일의 종류를 Windows 레지스트리에서 읽는데, 다른 프로그램이 그 값을 바꾼 컴퓨터에서는 브라우저가 화면 코드를 실행하지 않는다
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

# 화면의 설정 이름 → config 필드. 저장되는 설정(config.USER_SETTINGS)은 빠짐없이 여기 있어야 한다
SETTING_FIELDS = {
    "translation_backend": "TRANSLATION_BACKEND",
    "translation_models": "TRANSLATION_MODELS",
    "translation_efforts": "TRANSLATION_EFFORTS",
    "sessions": "AGY_SESSIONS",
    "agy_path": "AGY_PATH",
    "fonts": "FONT_MAP",
    "plain_styles": "PLAIN_STYLES",
    "bold_font": "BOLD_FONT_CHOICE",
    "middle_font": "MIDDLE_FONT_CHOICE",
    "bold_from_standard": "BOLD_FROM_STANDARD",
    "bold_embolden": "BOLD_EMBOLDEN",
    "freeform_rim": "FREEFORM_RIM_SCALE",
    "freeform_fit_mode": "FREEFORM_FIT_MODE",
    "freeform_shrink_min": "FREEFORM_SHRINK_MIN",
    "freeform_widen_max": "FREEFORM_WIDEN_MAX",
    "dialogue_width": "DIALOGUE_WIDTH",
    "vertical_text": "ENABLE_VERTICAL_TEXT",
    "batch_scale": "BATCH_SCALE",
    "narration_as_standard": "NARRATION_AS_STANDARD",
    "fit_translation": "ENABLE_FIT_TRANSLATION",
    "polish_translation": "POLISH_TRANSLATION",
    "translate_sfx": "TRANSLATE_SFX",
    "slant_exclamations": "SLANT_EXCLAMATIONS",
    "pair_size_mode": "PAIR_SIZE_MODE",
    "artwork_filter": "ARTWORK_FILTER",
    "translation_guide": "TRANSLATION_GUIDE",
}
if set(SETTING_FIELDS.values()) != config.USER_SETTINGS:
    raise RuntimeError(f"화면에 없는 저장 설정이 있습니다: {sorted(config.USER_SETTINGS - set(SETTING_FIELDS.values()))}")

# 글꼴 칸(FONT_MAP 키)과 화면에 보일 이름·미리보기 문구 — 칸은 원문 글씨의 생김새(모양 판정, src/font_relative.py)를
# 따른다. 굵은 대사(shouting)와 중간 굵기 대사(semibold)는 이 칸이 아니라 bold_font·middle_font로 고른다 — 고르지 않으면
# 평범한 대사 글꼴의 같은 가족 글꼴로 정해진다 (config의 normalize_settings)
FONT_STYLES = [(style, editor.STYLE_LABELS[style], sample) for style, sample in (
    ("standard", "오늘도 잘 부탁해"), ("narration", "그날, 모든 것이 바뀌었다."), ("handwriting", "몰래 먹어야지"),
    ("pop", "짜잔!"), ("angry", "웃기지 마!"), ("scared", "같이 놀자… 영원히"),
    ("round", "우와, 대단해!"), ("brush", "각오해라!"),
)]

# 번역에 쓸 AI(번역 CLI)와 생각 깊이의 화면 이름
TRANSLATION_CHOICE_LABELS = {"auto": "자동 (연결된 것 중에서)",
                             **{backend: f"{service} ({translation_cli.BACKEND_LABELS[backend]})"
                                for backend, service in translation_cli.BACKEND_SERVICES.items()}}
EFFORT_LABELS = {"low": "빠르게", "medium": "보통", "high": "꼼꼼하게", "xhigh": "더 꼼꼼하게",
                 "max": "아주 꼼꼼하게", "ultra": "가장 꼼꼼하게"}
# 그림을 글자로 잡은 상자 거르기 세기의 화면 이름 (config.ARTWORK_FILTER_LEVELS의 키)
ARTWORK_FILTER_LABELS = {"off": "끔", "weak": "약하게", "normal": "보통", "strong": "강하게"}
# 배치 크기의 화면 이름 (config.BATCH_SCALES)
BATCH_SCALE_LABELS = {100: "기본", 75: "기본의 3/4", 50: "기본의 절반", 25: "기본의 1/4"}
# 말풍선 밖 글이 자리보다 길 때 먼저 할 일의 화면 이름 (config.FREEFORM_FIT_MODES)
FREEFORM_FIT_LABELS = {"shrink": "글자 줄이기", "widen": "자리 넓히기"}
# 맞닿은 말풍선 글자 크기 맞추기 방식의 화면 이름 (config.PAIR_SIZE_MODES)
PAIR_SIZE_LABELS = {"small": "작은 쪽에 맞춤 (기본)", "large": "큰 쪽에 맞춤", "none": "보정 안 함 (말풍선마다 따로)"}

def _trim_thumbnails():
    """화면용으로 줄여 둔 그림이 THUMB_LIMIT를 넘으면 먼저 만든 것부터 지운다 — 지운 그림은 그 쪽을 다시 볼 때 새로 만들어진다."""
    try:
        files = [(entry.stat(), entry.path) for entry in os.scandir(THUMB_DIR) if entry.is_file(follow_symlinks=False)]
    except OSError:  # 아직 만든 그림이 없다
        return
    total = 0
    for stat, path in sorted(files, key=lambda item: item[0].st_mtime, reverse=True):
        total += stat.st_size
        if total > THUMB_LIMIT:
            try:
                os.remove(path)
            except OSError:  # 다른 프로그램이 열어 둔 그림은 다음에 켤 때 지운다
                pass


def _warm_translation_options():
    ai_connect.check_logins()
    for backend, path in translation_cli.detect_backends().items():
        if path:
            translation_cli.backend_options(backend, path)


@contextlib.asynccontextmanager
async def _lifespan(_app):
    _trim_thumbnails()  # 화면이 그림을 부르기 전에 — 내주려던 그림을 지우지 않게
    app_state.initialize_pipeline()  # 모델은 번역할 책을 넣거나 열 때 뒤에서, 늦어도 번역을 시작할 때 읽는다
    old_library.tidy()
    jobs.restore()
    # 로그인된 번역 CLI를 쓰고 설정에서 모델을 바로 고를 수 있게, 로그인 상태와 모델 목록을 뒤에서 미리 읽어 둔다 (몇 초)
    threading.Thread(target=_warm_translation_options, daemon=True).start()
    yield


app = FastAPI(title="TALKAK", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)


class _OnlyThisComputer:
    """이 컴퓨터에서 연 화면의 요청만 받고, 다른 사이트가 화면을 틀 안에 넣지 못하게 한다. 답을 보내다가 난 오류는 그대로 올려
    보내 연결이 끊기게 한다 — 받다 만 파일이 다 받은 것으로 보이지 않게."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        host = urlparse("//" + (headers.get("host") or "")).hostname or ""
        origin = headers.get("origin")
        if host not in _LOCAL_HOSTS or (origin and urlparse(origin).hostname not in _LOCAL_HOSTS):
            return await PlainTextResponse("딸깍을 실행한 컴퓨터에서만 열 수 있습니다.", status_code=403)(scope, receive, send)
        if "\\" in scope["path"]:  # 다른 사이트의 그림 주소로도 올 수 있다 — 네트워크 경로(\\서버\공유)를 열어 보지 않게
            return await PlainTextResponse("없는 주소입니다.", status_code=404)(scope, receive, send)

        async def send_unframed(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Frame-Options"] = "DENY"
            await send(message)

        with config.for_screen():
            await self.app(scope, receive, send_unframed)


app.add_middleware(_OnlyThisComputer)


def _error(status: int, message: str):
    raise HTTPException(status_code=status, detail=message)


def _book_or_404(book_id: str) -> dict:
    book = library.get_book(book_id)
    if not book:
        _error(404, "책장에 없는 책입니다.")
    return book


def _books_or_404(book_ids: list) -> list:
    """고른 책들 — 그사이 책장에서 없어진 책은 빼고, 하나도 남지 않았으면 404."""
    indexed = library.books_by_id()
    books = [indexed[book_id] for book_id in dict.fromkeys(book_ids) if book_id in indexed]
    if not books:
        _error(404, "책장에 없는 책입니다.")
    return books


# ── 시스템 ──

@app.get("/api/system")
def system():
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 — 그래픽카드 이름은 곁들이는 정보
        pass
    path = translation_cli.find_agy_executable()
    active = translation_cli.resolve_backend()
    return {"agy_found": path is not None, "agy_path": path,
            # 설정에서 고른(자동이면 설치된 것 중 고른) 번역 CLI — 번역 연결 여부는 이것으로 본다
            "translation_found": active is not None,
            "translation_backend": active[0] if active else None,
            "translation_login": translation_cli.login_state(*active) if active else None,  # 아직 모르면 None
            "gpu": gpu, "busy": jobs.is_running(), "notices": _setting_notices()}


@app.get("/api/ai")
def ai_status():
    """번역 AI마다의 연결 상태 (web/ai_connect.status)."""
    return ai_connect.status()


@app.post("/api/ai/check")
def check_ai(body: dict = Body(default={})):
    """설치된 번역 AI의 로그인 상태를 다시 확인한다 — 번역 요청은 보내지 않는다. anew면 번역하다가 로그인을 거절당한 AI도 다시
    믿어 본다."""
    ai_connect.check_logins(anew=body.get("anew") is True)
    return ai_connect.status()


@app.post("/api/ai/{backend}/connect")
def connect_ai(backend: str):
    """번역 AI를 설치하고(없을 때) 로그인 창을 연다. 끝났는지는 /api/ai로 본다."""
    if backend not in config.TRANSLATION_BACKENDS:
        _error(404, "연결할 수 없는 AI입니다.")
    try:
        ai_connect.start(backend)
    except ai_connect.ConnectError as e:
        _error(409, str(e))
    return ai_connect.status()


@app.delete("/api/ai/connect")
def cancel_ai():
    ai_connect.cancel()
    return ai_connect.status()


@app.post("/api/dialog/folder")
def pick_folder(body: dict = Body(default={})):
    """이 컴퓨터의 폴더 고르기 창 — 고른 경로 path(취소하면 null)와 고른 경로 모두 paths. archives를 켜면 폴더가 아니라
    압축 파일을 고른다. title은 창 제목, initial은 처음 보일 폴더(비우면 마지막으로 원고를 넣은 곳), several을 켜면 여러
    개를 한 번에 고를 수 있고, preload를 끄면 읽기 모델을 미리 읽지 않는다."""
    if body.get("preload", True):
        app_state.preload_models()  # 새 책을 고르는 동안 읽기 모델을 미리 읽어 둔다
    try:
        paths = folder_dialog.pick(str(body.get("title") or "만화 폴더 고르기")[:60],
                                   str(body.get("initial") or next(iter(_source_places()), "")),
                                   several=body.get("several") is True, archives=body.get("archives") is True)
    except folder_dialog.DialogUnavailable:
        _error(501, "고르기 창을 열 수 없습니다. 경로를 직접 입력하세요.")
    return {"path": paths[0] if paths else None, "paths": paths}


# ── 설정 ──

def _bold_embolden_amount():
    """굵은 대사에 더하는 합성 굵기 배율 (그릴 때와 같은 판단, 자동이면 글꼴로 정한 값). 글꼴을 못 읽으면 0."""
    try:
        from src.font_strokes import bold_embolden_amount
        return float(bold_embolden_amount())
    except Exception:  # noqa: BLE001 — 설정 화면은 글꼴 판단 실패로 막지 않는다
        return 0.0


def _middle_embolden_amount():
    """중간 굵기 대사에 더하는 합성 굵기 배율 (그릴 때와 같은 판단). 글꼴을 못 읽으면 0."""
    try:
        from src.font_strokes import middle_embolden_amount
        return float(middle_embolden_amount())
    except Exception:  # noqa: BLE001 — 설정 화면은 글꼴 판단 실패로 막지 않는다
        return 0.0


def _horizontal_scale(style):
    """말풍선 안 보통 크기 대사를 그 글씨체로 그릴 때의 장평 (미리보기가 따른다). 못 읽으면 1.0."""
    try:
        from src.text_layout import base_bubble_style
        return float(base_bubble_style(style).horizontal_scale)
    except Exception:  # noqa: BLE001 — 설정 화면은 미리보기 값 때문에 막지 않는다
        return 1.0


def _allowed_efforts(backend: str, model: str) -> list:
    """그 모델에서 고를 수 있는 생각 깊이 (이름에 수준이 붙은 모델은 CLI 전체 값 — 저장만 하고 쓰지 않는다)."""
    options = translation_cli.backend_options(backend)
    entry = next((m for m in options["models"] if m["id"] == model), None)
    return (entry or {}).get("efforts") or options["efforts"]


def _translation_backends(found: dict, wait: bool) -> list:
    """번역 CLI마다 설치 여부·위치와 고를 수 있는 모델·생각 깊이 (읽기 전용, 자동이 고르는 순서). wait가 False면 모델
    목록을 아직 읽지 않은 CLI는 빈 목록에 ready를 False로 준다. failed는 목록을 읽지 못해 기본 모델만 있다는 뜻."""
    with ThreadPoolExecutor(max_workers=len(found)) as pool:  # 모델 목록 명령이 CLI마다 몇 초씩 걸린다
        options = dict(zip(found, pool.map(lambda b: translation_cli.backend_options(b, found[b], wait), found)))
    return [{"id": backend, "label": translation_cli.BACKEND_LABELS[backend], "found": path is not None, "path": path,
             "ready": options[backend] is not None, "failed": bool((options[backend] or {}).get("failed")),
             "models": (options[backend] or {}).get("models", []),
             "efforts": [{"id": e, "label": EFFORT_LABELS.get(e, e)} for e in (options[backend] or {}).get("efforts", [])]}
            for backend, path in found.items()]


def _per_backend(value, what: str):
    if not isinstance(value, dict) or not set(value) <= set(config.TRANSLATION_BACKENDS):
        _error(400, f"{what} 값의 형식이 올바르지 않습니다.")
    return value.items()


def _lost_font(c, style: str) -> str:
    """그 칸에 골랐지만 지금은 없는 글꼴 파일의 이름 (없으면 빈 글)."""
    return os.path.basename(c.lost_choices().get(style, ""))


def _setting_notices() -> list:
    """고른 설정을 쓰지 못해 다른 값으로 대신하는 것 — message는 알릴 글, settings는 고칠 설정 화면의 영역(빈 글 = 모든 영역)."""
    c = config.current()
    notices = []
    if c.STARTED_FROM_BROKEN_FILE:
        notices.append({"settings": "", "message": "설정 파일이 깨져 있어 모든 설정을 기본값으로 시작했습니다. 번역 AI와 글꼴을 다시 "
                        "확인하세요. 깨진 파일은 프로그램 폴더에 ‘config.json.날짜.corrupt’로 남겨 두었습니다."})
    unused = {*c.PLAIN_STYLES, *(["shouting"] if c.BOLD_FROM_STANDARD else [])}
    lost = [f"{label} ‘{_lost_font(c, style)}’" for style, label in editor.STYLE_LABELS.items()
            if style in c.lost_choices() and style not in unused]
    if lost:
        notices.append({"settings": "fonts", "message": f"고른 글꼴 파일을 찾지 못해 다른 글꼴로 씁니다: {', '.join(lost)}. 파일을 "
                        "글꼴 폴더에 다시 넣거나 다른 글꼴을 고르세요."})
    return notices


def _recheck_fonts():
    """글꼴 파일이 그사이 없어졌거나 돌아왔으면 쓸 글꼴을 다시 정한다."""
    with _settings_lock:
        chosen = config.draft()
        before = dict(chosen.FONT_MAP), dict(chosen.LOST_FONTS)
        chosen.normalize_settings()
        if (chosen.FONT_MAP, chosen.LOST_FONTS) != before:
            try:
                config.choose(chosen)
            except OSError:
                logger.warning("글꼴이 바뀐 것을 설정 파일에 저장하지 못했습니다.", exc_info=True)
            else:
                jobs.settings_chosen()


def _settings():
    c = config.current()
    found = translation_cli.detect_backends()
    active = translation_cli.resolve_backend()
    return {
        "notices": _setting_notices(),
        # 번역에 쓸 AI: 고른 값(auto·antigravity·claude·codex), 지금 쓰는 CLI, CLI마다 고른 모델·생각 깊이
        "translation_backend": c.TRANSLATION_BACKEND,
        "translation_choices": [{"id": k, "label": v} for k, v in TRANSLATION_CHOICE_LABELS.items()],
        "translation_active": active[0] if active else None,
        "translation_models": dict(c.TRANSLATION_MODELS),
        "translation_efforts": dict(c.TRANSLATION_EFFORTS),
        "translation_effort_default": config.DEFAULT_TRANSLATION_EFFORT,  # 읽기 전용 — 화면의 권장 표시가 따른다
        # 모델 목록은 기다리지 않는다 — 아직 못 읽은 것은 화면이 /api/settings/translation-backends로 따로 받는다
        "translation_backends": _translation_backends(found, wait=False),
        "sessions": int(c.AGY_SESSIONS),
        "sessions_range": list(config.AGY_SESSIONS_RANGE),
        "sessions_default": config.PipelineConfig.AGY_SESSIONS,
        "agy_path": c.AGY_PATH,
        "vertical_text": bool(c.ENABLE_VERTICAL_TEXT),
        # 배치 크기(기본 크기의 %) — 기본 크기는 그래픽카드 메모리 16GB에 맞춘 값이다
        "batch_scale": {"value": int(c.BATCH_SCALE), "default": config.PipelineConfig.BATCH_SCALE,
                        "choices": [{"id": k, "label": BATCH_SCALE_LABELS[k]} for k in config.BATCH_SCALES]},
        "narration_as_standard": bool(c.NARRATION_AS_STANDARD),
        "fit_translation": bool(c.ENABLE_FIT_TRANSLATION),
        # 묶음마다 번역을 한 번 더 읽혀 번역한 티가 나는 대사를 다듬는지 — 다음 번역부터 따른다
        "polish_translation": bool(c.POLISH_TRANSLATION),
        # 효과음·의태어도 번역하는지 — 다음 번역부터 따른다 (이미 번역한 책은 처음부터 다시 번역해야 바뀐다)
        "translate_sfx": bool(c.TRANSLATE_SFX),
        "slant_exclamations": bool(c.SLANT_EXCLAMATIONS),
        "pair_size_mode": {"value": c.PAIR_SIZE_MODE, "default": config.PipelineConfig.PAIR_SIZE_MODE,
                           "choices": [{"id": k, "label": v} for k, v in PAIR_SIZE_LABELS.items()]},
        # 그림을 글자로 잡은 상자 거르기 세기 (id는 config.ARTWORK_FILTER_LEVELS의 키) — 다음 번역부터 따른다
        "artwork_filter": {"value": c.ARTWORK_FILTER, "default": config.PipelineConfig.ARTWORK_FILTER,
                           "choices": [{"id": k, "label": v} for k, v in ARTWORK_FILTER_LABELS.items()]},
        # 번역 지침(문체): 지금 쓰는 지침, 기본 지침(prompt.txt), 고친 지침을 쓰는지, 최대 글자 수 — 다음 번역부터 따른다.
        # 빠짐없이 번역·번역하지 않을 글자·사전 표기 같은 고정 규칙은 여기에 없고 번역할 때 따로 붙는다 (translator.SYSTEM_RULES)
        "translation_guide": {"value": config.translation_guide(), "default": c.DEFAULT_TRANSLATION_GUIDE,
                              "custom": bool(c.TRANSLATION_GUIDE), "max": config.TRANSLATION_GUIDE_MAX},
        # 굵은 대사를 따로 글꼴 없이 평범한 대사 글꼴로 그리고 굵기만 합성 굵게로 키우는지 (켜면 bold_font.choice는 쓰지
        # 않는다)
        "bold_from_standard": bool(c.BOLD_FROM_STANDARD),
        # horizontal_scale(읽기 전용)은 그 글씨체의 장평 — 미리보기가 따른다. can_turn_off(읽기 전용)는 따로 글꼴을 쓰지 않게
        # 끌 수 있는 칸인지, off는 지금 꺼 두었는지 — 끈 칸의 글은 평범한 대사처럼 굵기에 따라 대사 글꼴로 쓴다 (저장할 때는
        # plain_styles에 {칸: 끌지}). lost(읽기 전용)는 골랐지만 파일이 없어 file로 대신하는 글꼴
        "fonts": [{"style": style, "label": label, "sample": sample,
                   "file": os.path.basename(c.FONT_MAP.get(style, "")), "lost": _lost_font(c, style),
                   "horizontal_scale": _horizontal_scale(style),
                   "can_turn_off": style in config.PLAIN_STYLE_CHOICES,
                   "off": style in c.PLAIN_STYLES} for style, label, sample in FONT_STYLES],
        # 굵은 대사 글꼴: 고른 파일 이름(choice, 빈 값 = 자동), 실제로 그릴 글꼴 폴더의 파일 이름·굵기(읽기 전용), 같은
        # 가족 굵은 파일이 없어 합성 굵게로 그리는지, 굵은 파일에 합성 굵게를 더하는지(파일이 보통 글꼴보다 획이 1.25배
        # 굵지 않을 때 — font_strokes.needs_synthetic_bold), 굵은 대사의 장평
        "bold_font": {"choice": os.path.basename(c.BOLD_FONT_CHOICE) if c.BOLD_FONT_CHOICE else "",
                      "lost": _lost_font(c, "shouting"),
                      "file": os.path.basename(c.BOLD_FONT.source) if c.BOLD_FONT else "",
                      "weight": c.BOLD_FONT.weight if c.BOLD_FONT else 0,
                      "synthetic": bool(c.BOLD_FONT.synthetic) if c.BOLD_FONT else True,
                      "emboldened": _bold_embolden_amount() > 0,
                      "horizontal_scale": _horizontal_scale("shouting")},
        # 중간 굵기 대사 글꼴: 고른 파일 이름(choice, 빈 값 = 따로 글꼴을 쓰지 않음), 실제로 그릴 글꼴 폴더의 파일
        # 이름·굵기(읽기 전용), 평범한 대사 글꼴에 합성 굵게를 더해 그리는지와 그 배율(embolden, 0이면 글꼴 파일 그대로),
        # 그 배율이 굵은 대사 합성 굵기를 얼마만큼 따라가는지(share — 굵은 대사 두께 막대를 끄는 동안의 미리보기가 쓴다),
        # 중간 굵기 대사의 장평
        "middle_font": {"choice": os.path.basename(c.MIDDLE_FONT_CHOICE) if c.MIDDLE_FONT_CHOICE else "",
                        "lost": _lost_font(c, "semibold"),
                        "file": os.path.basename(c.MIDDLE_FONT.source) if c.MIDDLE_FONT else "",
                        "weight": c.MIDDLE_FONT.weight if c.MIDDLE_FONT else 0,
                        "synthetic": bool(c.MIDDLE_FONT.synthetic) if c.MIDDLE_FONT else True,
                        "embolden": _middle_embolden_amount(),
                        "share": MIDDLE_SHARE,
                        "horizontal_scale": _horizontal_scale("semibold")},
        # 굵은 대사 합성 굵기: 지금 그릴 배율(value — 자동이면 글꼴로 정한 값), 자동인지, 고를 수 있는 최대값
        "bold_embolden": {"value": _bold_embolden_amount(), "auto": c.BOLD_EMBOLDEN < 0,
                          "max": config.BOLD_EMBOLDEN_MAX, "step": 0.1},
        # 말풍선 밖 글자 테두리 굵기 배율 (1 = 자동으로 정한 두께 그대로, 0 = 테두리 없음)
        "freeform_rim": {"value": float(c.FREEFORM_RIM_SCALE), "max": config.FREEFORM_RIM_SCALE_MAX, "step": 0.1},
        # 말풍선 밖 가로 글이 원래 자리에 원문 크기로 안 들어갈 때: 먼저 할 일(글자 줄이기·자리 넓히기), 먼저 줄일 때 줄일 수
        # 있는 한도(원문 크기의 %), 자리를 넓힐 수 있는 한도(원래 상자 폭의 배, 1 = 넓히지 않음) — 예시 그림은
        # /api/settings/freeform-preview. 다시 식자해야 이미 만든 쪽에 반영된다
        "freeform_fit_mode": {"value": c.FREEFORM_FIT_MODE, "default": config.PipelineConfig.FREEFORM_FIT_MODE,
                              "choices": [{"id": k, "label": v} for k, v in FREEFORM_FIT_LABELS.items()]},
        "freeform_shrink_min": {"value": int(c.FREEFORM_SHRINK_MIN), "range": list(config.FREEFORM_SHRINK_RANGE),
                                "default": config.PipelineConfig.FREEFORM_SHRINK_MIN, "step": 5},
        "freeform_widen_max": {"value": float(c.FREEFORM_WIDEN_MAX), "range": list(config.FREEFORM_WIDEN_RANGE),
                               "default": config.PipelineConfig.FREEFORM_WIDEN_MAX, "step": 0.1},
        # 평범한·굵은 대사의 장평 (글자 가로 폭 %, 100 = 글꼴 그대로) — fonts[].horizontal_scale·bold_font도 이 값을 따른다
        "dialogue_width": {"value": int(c.DIALOGUE_WIDTH), "range": list(config.DIALOGUE_WIDTH_RANGE),
                           "default": config.PipelineConfig.DIALOGUE_WIDTH, "step": 1},
        # 고를 수 있는 글꼴 파일 이름(글꼴 폴더 + Windows에 설치된 한글 글꼴)과, 설치된 글꼴의 화면 이름
        "font_files": editor.font_files(),
        "font_labels": editor.font_labels(),
    }


@app.get("/api/settings")
def get_settings():
    _recheck_fonts()
    return _settings()


@app.get("/api/settings/translation-backends")
def get_translation_backends(again: bool = False):
    """번역 CLI마다 고를 수 있는 모델·생각 깊이 — 목록을 다 읽을 때까지 기다린다 (몇 초). again이면 읽지 못한 목록을 다시 읽는다."""
    if again:
        translation_cli.forget_failed_options()
    return {"translation_backends": _translation_backends(translation_cli.detect_backends(), wait=True)}


_SWITCHES = {  # 화면의 켜고 끄는 설정 → config 필드
    "vertical_text": "ENABLE_VERTICAL_TEXT", "narration_as_standard": "NARRATION_AS_STANDARD",
    "fit_translation": "ENABLE_FIT_TRANSLATION", "slant_exclamations": "SLANT_EXCLAMATIONS",
    "bold_from_standard": "BOLD_FROM_STANDARD", "translate_sfx": "TRANSLATE_SFX",
    "polish_translation": "POLISH_TRANSLATION",
}


_settings_lock = threading.Lock()  # 겹쳐 온 저장이 서로의 고침을 지우지 않게


@app.put("/api/settings")
def put_settings(body: dict = Body(...)):
    """설정을 바꿔 저장한다. 작업하는 동안 바꾼 설정은 그 작업에는 쓰지 않고 다음 작업부터 쓴다."""
    with _settings_lock:
        chosen = config.draft()  # 사본을 고친다 — 하나라도 틀리면 아무것도 바뀌지 않는다
        _apply_settings(chosen, body)
        chosen.normalize_settings()
        config.choose(chosen)
        jobs.settings_chosen()
    return _settings()


def _apply_settings(c, body: dict):
    if "translation_backend" in body:
        if body["translation_backend"] not in config.TRANSLATION_BACKEND_CHOICES:
            _error(400, "번역에 쓸 AI 값이 올바르지 않습니다.")
        c.TRANSLATION_BACKEND = body["translation_backend"]
    if "translation_models" in body:
        for backend, model in _per_backend(body["translation_models"], "모델"):
            model = str(model or "").strip()
            known = {m["id"] for m in translation_cli.backend_options(backend)["models"]}
            if model != c.TRANSLATION_MODELS.get(backend) and model not in known:
                _error(400, f"{translation_cli.BACKEND_LABELS[backend]}에서 고를 수 있는 모델이 아닙니다.")
            c.TRANSLATION_MODELS[backend] = model
            allowed = _allowed_efforts(backend, model)
            if c.TRANSLATION_EFFORTS.get(backend) not in allowed:  # 새 모델이 받지 않는 생각 깊이는 기본으로
                default = config.DEFAULT_TRANSLATION_EFFORT
                c.TRANSLATION_EFFORTS[backend] = default if default in allowed else allowed[0]
    if "translation_efforts" in body:
        for backend, effort in _per_backend(body["translation_efforts"], "생각 깊이"):
            if effort not in _allowed_efforts(backend, c.TRANSLATION_MODELS.get(backend, "")):
                _error(400, "이 모델에서 고를 수 없는 생각 깊이입니다.")
            c.TRANSLATION_EFFORTS[backend] = effort
    if "sessions" in body:
        low, high = config.AGY_SESSIONS_RANGE
        value = body["sessions"]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            _error(400, f"번역 동시 진행은 {low}~{high}묶음 가운데서 고르세요.")
        c.AGY_SESSIONS = value
    if "agy_path" in body:
        path = str(body["agy_path"] or "").strip().strip('"')
        if path and path != c.AGY_PATH and not os.path.isfile(path):
            _error(400, "그 위치에 파일이 없습니다. agy.exe까지 모두 적었는지 확인하세요.")
        c.AGY_PATH = path
    for key, field_name in _SWITCHES.items():
        if key in body:
            if not isinstance(body[key], bool):
                _error(400, "켜고 끄는 설정 값이 올바르지 않습니다.")
            setattr(c, field_name, body[key])
    if "batch_scale" in body:
        value = body["batch_scale"]
        if isinstance(value, bool) or value not in config.BATCH_SCALES:
            _error(400, "배치 크기 값이 올바르지 않습니다.")
        c.BATCH_SCALE = value
    if "artwork_filter" in body:
        if body["artwork_filter"] not in config.ARTWORK_FILTER_LEVELS:
            _error(400, "그림 거르기 세기 값이 올바르지 않습니다.")
        c.ARTWORK_FILTER = body["artwork_filter"]
    if "pair_size_mode" in body:
        if body["pair_size_mode"] not in config.PAIR_SIZE_MODES:
            _error(400, "맞닿은 말풍선 크기 맞추기 값이 올바르지 않습니다.")
        c.PAIR_SIZE_MODE = body["pair_size_mode"]
    if "translation_guide" in body:  # 비우거나 기본 지침과 같으면 기본 지침을 쓴다 (기본 지침이 바뀌어도 따라간다)
        if not isinstance(body["translation_guide"], str):
            _error(400, "번역 지침 값이 올바르지 않습니다.")
        guide = body["translation_guide"].replace("\r\n", "\n").strip()
        if len(guide) > config.TRANSLATION_GUIDE_MAX:
            _error(400, f"번역 지침은 {config.TRANSLATION_GUIDE_MAX:,}자까지 쓸 수 있습니다.")
        c.TRANSLATION_GUIDE = "" if guide == c.DEFAULT_TRANSLATION_GUIDE else guide
    if "fonts" in body:
        files = set(editor.font_files())
        styles = {style for style, _, _ in FONT_STYLES}
        for style, filename in (body["fonts"] or {}).items():
            if style in ("shouting", "semibold"):
                continue  # 굵은 대사·중간 굵기 대사 글꼴은 bold_font·middle_font로 고른다
            if style not in styles or filename not in files:
                _error(400, f"글꼴 파일을 찾지 못했습니다: {filename}")
            c.FONT_MAP[style] = editor.font_path(filename)
            c.note_lost_font(style)
    if "plain_styles" in body:  # {글씨체 칸: 따로 글꼴을 쓰지 않을지} — 적은 칸만 바꾼다
        chosen = set(c.PLAIN_STYLES)
        if not isinstance(body["plain_styles"], dict):
            _error(400, "글씨체를 끄는 설정 값이 올바르지 않습니다.")
        for style, off in body["plain_styles"].items():
            if style not in config.PLAIN_STYLE_CHOICES or not isinstance(off, bool):
                _error(400, "글씨체를 끄는 설정 값이 올바르지 않습니다.")
            (chosen.add if off else chosen.discard)(style)
        c.PLAIN_STYLES = sorted(chosen)
    if "bold_font" in body:  # 파일 이름, 빈 값 = 평범한 대사 글꼴의 같은 가족 굵은 글꼴
        filename = str(body["bold_font"] or "")
        if filename and filename not in set(editor.font_files()):
            _error(400, f"글꼴 파일을 찾지 못했습니다: {filename}")
        c.BOLD_FONT_CHOICE = editor.font_path(filename) if filename else ""
        c.note_lost_font("shouting")
    if "middle_font" in body:  # 파일 이름, 빈 값 = 따로 글꼴을 쓰지 않고 평범한 대사 글꼴에서 굵기만 키우기
        filename = str(body["middle_font"] or "")
        if filename and filename not in set(editor.font_files()):
            _error(400, f"글꼴 파일을 찾지 못했습니다: {filename}")
        c.MIDDLE_FONT_CHOICE = editor.font_path(filename) if filename else ""
        c.note_lost_font("semibold")
    if "bold_embolden" in body:  # 배율 0~최대, null = 자동
        value = body["bold_embolden"]
        if value is None:
            c.BOLD_EMBOLDEN = -1.0
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= config.BOLD_EMBOLDEN_MAX:
            _error(400, f"합성 굵기는 0~{config.BOLD_EMBOLDEN_MAX:g} 사이로 고르세요.")
        else:
            c.BOLD_EMBOLDEN = round(float(value), 2)
    if "dialogue_width" in body:  # 장평 %
        low, high = config.DIALOGUE_WIDTH_RANGE
        value = body["dialogue_width"]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            _error(400, f"장평은 {low}~{high}% 사이로 고르세요.")
        c.DIALOGUE_WIDTH = value
    if "freeform_rim" in body:  # 배율 0~최대
        value = body["freeform_rim"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= config.FREEFORM_RIM_SCALE_MAX:
            _error(400, f"테두리 굵기는 0~{config.FREEFORM_RIM_SCALE_MAX:g}배 사이로 고르세요.")
        c.FREEFORM_RIM_SCALE = round(float(value), 2)
    if any(key in body for key in ("freeform_fit_mode", "freeform_shrink_min", "freeform_widen_max")):
        fit = _freeform_fit(body.get("freeform_fit_mode"), body.get("freeform_shrink_min"),
                            body.get("freeform_widen_max"))
        c.FREEFORM_FIT_MODE, c.FREEFORM_SHRINK_MIN, c.FREEFORM_WIDEN_MAX = fit.mode, fit.shrink_min, fit.widen_max


def _freeform_fit(mode=None, shrink_min=None, widen_max=None):
    """말풍선 밖 글 맞춤 설정 (text_layout.FreeformFit) — 빠진 값은 지금 설정, 고를 수 없는 값이면 400."""
    from src.text_layout import FreeformFit
    c = config.current()
    mode = c.FREEFORM_FIT_MODE if mode is None else mode
    shrink_min = c.FREEFORM_SHRINK_MIN if shrink_min is None else shrink_min
    widen_max = c.FREEFORM_WIDEN_MAX if widen_max is None else widen_max
    if mode not in config.FREEFORM_FIT_MODES:
        _error(400, "말풍선 밖 글이 길 때 먼저 시도할 방법 값이 올바르지 않습니다.")
    low, high = config.FREEFORM_SHRINK_RANGE
    if isinstance(shrink_min, bool) or not isinstance(shrink_min, int) or not low <= shrink_min <= high:
        _error(400, f"글자를 줄일 수 있는 한도는 원문 크기의 {low}~{high}% 사이로 고르세요.")
    low, high = config.FREEFORM_WIDEN_RANGE
    if isinstance(widen_max, bool) or not isinstance(widen_max, (int, float)) or not low <= widen_max <= high:
        _error(400, f"자리를 넓힐 수 있는 한도는 원래 폭의 {low:g}~{high:g}배 사이로 고르세요.")
    return FreeformFit(mode, shrink_min, round(float(widen_max), 2))


_FONT_TYPES = {".ttf": "font/ttf", ".otf": "font/otf", ".ttc": "font/collection"}
_PREVIEW_MAX_CHARS = 40
_PREVIEW_PX = (8, 96)


@app.post("/api/fonts/open")
def open_font_folder():
    """글꼴 폴더를 탐색기로 연다 (없으면 만든다) — 글꼴 파일을 넣고 돌아오면 화면이 목록을 다시 읽는다."""
    folder = os.path.abspath(config.current().FONT_DIR)
    os.makedirs(folder, exist_ok=True)
    _open_in_file_manager(folder)
    return {"ok": True}


@app.get("/api/fonts/{filename}")
def font_file(filename: str):
    if filename not in editor.font_files():
        _error(404, "글꼴 파일이 없습니다.")
    return FileResponse(editor.font_path(filename),
                        media_type=_FONT_TYPES.get(os.path.splitext(filename)[1].lower(), "application/octet-stream"),
                        headers={"Cache-Control": "max-age=86400"})


@app.get("/api/fonts/{filename}/preview")
def font_preview(filename: str, text: str = "", px: int = 32, embolden: float = 0.0, scale: float = 1.0):
    """그 글꼴로 글 한 줄을 식자와 같은 그리기로 그린 PNG — 글자 모양이 알파(색은 검정), 바탕은 투명, 여백 없이 자른다.
    브라우저가 글꼴 파일을 읽지 못해 미리보기를 그릴 수 없을 때 쓴다. embolden = 합성 굵기 배율(0이면 없음),
    scale = 장평."""
    if filename not in editor.font_files():
        _error(404, "글꼴 파일이 없습니다.")
    text = " ".join(str(text or "").split())[:_PREVIEW_MAX_CHARS]
    if not text:
        _error(400, "미리 볼 글을 입력하세요.")
    px = min(max(int(px), _PREVIEW_PX[0]), _PREVIEW_PX[1])
    embolden = min(max(float(embolden), 0.0), config.BOLD_EMBOLDEN_MAX)
    scale = min(max(float(scale), 0.5), 1.5)
    from dataclasses import replace as replace_style
    from io import BytesIO
    from src.text_renderer import DEFAULT_STYLES, compose_text_layer
    style = replace_style(DEFAULT_STYLES["standard"], color=(0, 0, 0), stroke_width=0.0, horizontal_scale=scale,
                          embolden=embolden > 0, embolden_amount=embolden if embolden > 0 else 1.0)
    layer, _, _, _ = compose_text_layer(text, 0, 0, editor.font_path(filename), px, style)
    box = layer.getchannel("A").getbbox()
    if box:
        layer = layer.crop(box)
    buffer = BytesIO()
    layer.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/settings/freeform-preview")
def freeform_preview(mode: str = None, shrink: int = None, widen: float = None):
    """말풍선 밖 글 맞춤 설정의 예시 — 칸 하나에 원문 세로 글이 있던 좁은 자리(점선 상자)를 두고 예시 문장을 그 설정으로
    식자한 그림(PNG data URL, 넓힌 자리는 실선 상자)과, 그린 글자 크기(원문 크기의 %)·글 폭(원래 자리의 배). 값을 비우면
    지금 설정. 화면은 같은 칸·자리에 원문을 그려 둔 그림(jp-samples/fit-source.png)을 옆에 놓는다."""
    import base64
    from io import BytesIO
    from src import page_drawer
    image, size_percent, width_ratio = page_drawer.draw_freeform_fit_example(_freeform_fit(mode, shrink, widen))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return {"image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            "size_percent": size_percent, "width_ratio": width_ratio}


# ── 책장 ──

@app.get("/api/books")
def books():
    running, queued = jobs.active_book_ids()
    return {"books": library.summaries(),
            # 책장 폴더 (책이 없는 빈 폴더도 든다) — 책마다 든 폴더는 folder_id (폴더에 넣지 않은 책은 빈 글)
            "folders": library.list_folders(),
            "running_book": running, "queued_books": queued}


def _source_places() -> list:
    """원고가 놓여 있던 폴더들 — 최근에 넣은 책의 것부터."""
    recent = sorted(library.list_books(), key=lambda book: book["added_at"], reverse=True)
    return list(dict.fromkeys(sources.container(book["input_dir"]) for book in recent if book["input_dir"]))


def _sources_in(path: str, one_folder: bool) -> list:
    """원고로 넣으려고 고른 폴더나 압축 파일에서 찾은 책들 — 책이 없으면 까닭을 담은 LibraryError."""
    picked = path.strip().strip('"')
    if not picked:
        raise library.LibraryError("만화 그림이 든 폴더나 압축 파일(zip, cbz)의 경로를 입력하세요.")
    if not os.path.exists(picked):
        raise library.LibraryError("그 경로에서 아무것도 찾지 못했습니다. 경로를 다시 확인하세요.")
    if os.path.isfile(picked) and not sources.is_packed(picked):
        raise library.LibraryError("만화 그림이 든 폴더나 압축 파일(zip, cbz)을 넣어 주세요.")
    picked = library.normalize(picked)
    if sources.is_result_dir(picked):
        raise library.LibraryError("번역본이 저장된 폴더입니다. 원본 그림이 든 폴더를 넣어 주세요.")
    try:
        found = sources.find_books(picked, one_folder)
        if not found:
            raise library.LibraryError(f"이 {'압축 파일' if os.path.isfile(picked) else '폴더'}에는 만화 그림 파일(jpg, png, webp 등)이 없습니다.")
    except sources.TooManyFolders:
        raise library.LibraryError("하위 폴더가 너무 많아 책을 다 찾지 못했습니다. 작품 폴더를 골라 주세요.") from None
    except OSError:
        raise library.LibraryError("폴더를 열지 못했습니다. 폴더 권한을 확인하세요.") from None
    return found


def _add_books(paths: list, folder_id) -> dict:
    """고른 폴더와 압축 파일들에서 찾은 책을 모두 책장에 넣은 결과 (library.add_books) — 책마다 지금 상태로."""
    folder = _folder_or_404(folder_id) if folder_id else None
    # 원고와 그 옆의 예전 번역본(_번역)을 함께 골랐으면 번역본은 원고를 넣을 때 따라온다
    paths = [str(path) for path in paths]
    beside = {path + sources.OLD_OUTPUT_SUFFIX for path in paths}
    found, failed = [], []
    for path in paths:
        if path in beside:
            continue
        try:
            found += _sources_in(path, one_folder=folder is not None)
        except library.LibraryError as error:
            failed.append({"title": os.path.basename(path.rstrip("\\/")), "message": str(error)})
    result = library.add_books(found, folder)
    if result["added"] or result["resumed"]:
        app_state.preload_models()
    named = {"failed": failed + result.pop("failed"), "left_out": result.pop("left_out")}
    return {**{kind: [library.summary(book) for book in books] for kind, books in result.items()},
            **{kind: [{**each, "title": each["title"].encode("utf-8", "replace").decode("utf-8")} for each in items]
               for kind, items in named.items()}}


@app.post("/api/books")
def add_books(body: dict = Body(...)):
    """고른 폴더와 압축 파일들(paths)의 책을 책장에 넣는다 — folder_id를 주면 그 책장 폴더에. 원고는 제자리에 두고 위치만
    적는다."""
    paths = body.get("paths")
    if not isinstance(paths, list) or not paths:
        _error(400, "넣을 폴더나 압축 파일을 고르세요.")
    return _add_books(paths, body.get("folder_id"))


def _dropped_items(items) -> list:
    """끌어다 놓은 폴더와 압축 파일들 — 모양이 다르면 400."""
    try:
        return [{"name": str(item["name"]),
                 "files": [(str(path), int(size), int(modified)) for path, size, modified in item["files"]]}
                for item in items]
    except (TypeError, KeyError, ValueError):
        _error(400, "놓은 것의 정보를 읽지 못했습니다.")


@app.post("/api/books/dropped")
def add_dropped_books(body: dict = Body(...)):
    """화면에 끌어다 놓은 폴더와 압축 파일들(items)의 위치를 찾아 책을 넣는다 (sources.locate). 찾지 못한 것의 이름은 missing."""
    items = _dropped_items(body.get("items"))
    located = sources.locate(items, _source_places())
    return {**_add_books([path for path in located if path], body.get("folder_id")),
            "missing": [item["name"] for item, path in zip(items, located) if path is None]}


@contextlib.contextmanager
def _arranging(book_ids):
    """이 책들의 번역본 폴더를 옮기거나 빼는 동안 — 작업 중인 책이 있으면 409. 그사이 차례가 온 책은 끝난 뒤에 시작한다."""
    ids = set(book_ids)
    if any(library.is_moving(book_id) for book_id in ids):
        _error(409, "번역본 폴더를 옮기는 중인 책입니다. 끝난 뒤에 다시 시도하세요.")
    try:
        with library.moving(ids):
            running, _ = jobs.active_book_ids()
            if running in ids:
                _error(409, "번역하는 중인 책은 옮기거나 뺄 수 없습니다. 끝나거나 멈춘 뒤에 다시 시도하세요.")
            yield
    finally:
        jobs.wake()


@app.post("/api/books/move")
def move_books(body: dict = Body(...)):
    """책들(book_ids)의 번역본을 책장의 다른 폴더(folder_id, 비우면 폴더 밖)로 옮긴다. 원고는 그대로 둔다. 번역하는 중인 책은
    옮기지 않고 failed로 알린다."""
    book_ids = _book_ids(body)
    running, _ = jobs.active_book_ids()
    folder = _folder_or_404(body.get("folder_id")) if body.get("folder_id") else None
    moved, failed = [], []
    with _arranging(book_id for book_id in book_ids if book_id != running):
        for book in _books_or_404(book_ids):
            if book["id"] == running:
                failed.append({"title": book["title"], "message": "번역하는 중이라 옮기지 않았습니다. 끝나거나 멈춘 뒤에 옮기세요."})
                continue
            try:
                moved.append(old_library.bring(book, folder["title"] if folder else "") if book["old"]
                             else library.move_book(book, folder))
            except (library.LibraryError, OSError) as error:
                failed.append({"title": book["title"], "message": str(error) if isinstance(error, library.LibraryError)
                               else "번역본 폴더를 옮기지 못했습니다."})
    return {"books": [library.summary(book) for book in moved], "failed": failed}


@app.post("/api/books/remove")
def remove_books(body: dict = Body(...)):
    """책들(book_ids)의 번역본을 휴지통으로 보내 책장에서 뺀다. 원고는 그대로 둔다. 번역하는 중인 책은 빼지 않고 failed로 알린다."""
    book_ids = _book_ids(body)
    running, _ = jobs.active_book_ids()
    removed, failed = [], []
    with _arranging(book_id for book_id in book_ids if book_id != running):
        for book in _books_or_404(book_ids):
            if book["id"] == running:
                failed.append({"title": book["title"], "message": "번역하는 중이라 빼지 않았습니다. 끝나거나 멈춘 뒤에 빼세요."})
                continue
            try:
                library.remove_book(book)
                removed.append(book["id"])
            except (library.LibraryError, OSError) as error:
                failed.append({"title": book["title"], "message": str(error) if isinstance(error, library.LibraryError)
                               else "번역본을 휴지통으로 보내지 못했습니다."})
    if removed:
        jobs.forget(set(removed))
    return {"removed": removed, "failed": failed}


@app.get("/api/books/{book_id}")
def book(book_id: str):
    state = library.book_state(_book_or_404(book_id))
    if state["status"] == "new":  # 아직 번역하지 않은 책을 열었다 — 곧 번역을 누를 테니 읽기 모델을 미리 읽어 둔다
        app_state.preload_models()
    return state


@app.delete("/api/books/{book_id}")
def remove_book(book_id: str):
    """번역본을 휴지통으로 보내 책장에서 뺀다. 원고는 그대로 둔다."""
    with _arranging([book_id]):
        library.remove_book(_book_or_404(book_id))
    jobs.forget({book_id})
    return {"ok": True}


@app.put("/api/books/{book_id}/title")
def rename_book(book_id: str, body: dict = Body(...)):
    """책 이름(번역본 폴더의 이름)을 바꾼다 — 책 번호는 그대로다."""
    book = _book_or_404(book_id)
    if book["old"]:
        _error(409, "먼저 책장으로 옮긴 뒤에 이름을 바꾸세요.")
    with _arranging([book_id]):
        renamed = library.rename_book(_book_or_404(book_id), body.get("title"))
    return library.book_state(renamed)


@app.put("/api/books/{book_id}/source")
def link_source(book_id: str, body: dict = Body(...)):
    """원고의 위치(path — 폴더나 압축 파일)를 다시 정한다 — 번역한 쪽의 그림이 모두 그대로일 때만. 하나라도 빠지거나 다르면
    바꾸지 않고 까닭을 알린다. 그대로 이어서 번역하면 그 쪽의 번역을 잃기 때문이다. 함께 옮겨진 다른 권도 연결한다(linked_beside권)."""
    book = _book_or_404(book_id)
    picked = str(body.get("path") or "").strip().strip('"')
    if not os.path.exists(picked):
        _error(400, "그 경로에서 아무것도 찾지 못했습니다. 경로를 다시 확인하세요.")
    picked = library.normalize(picked)
    with _arranging([book_id]):
        library.refuse_unusable(picked)
        try:
            folders = [] if sources.is_result_dir(picked) else sources.page_folders(picked)
            if not folders:
                _error(400, "원본 그림이 바로 들어 있는 폴더나 압축 파일(zip, cbz)을 고르세요.")
            used = {os.path.normcase(other["input_dir"]): other["title"] for other in library.list_books() if other["id"] != book_id}
            free = [folder for folder in folders if os.path.normcase(folder) not in used]
            if not free:
                _error(409, f"‘{used[os.path.normcase(folders[0])]}’에서 쓰고 있는 원본입니다.")
            folder = sources.choose(book["output_dir"], book["input_dir"], free)
            if not folder:
                _error(409, "압축 파일에 든 만화 가운데 이 책의 원본을 찾지 못했습니다. 아직 번역하지 않은 책이면 ‘만화 넣기’로 새로 넣으세요.")
            difference = sources.mismatch(book["output_dir"], folder)
        except ArchiveError as error:
            _error(409, str(error))
        except OSError:
            _error(409, "고른 원본의 그림을 읽지 못했습니다. 다른 프로그램에서 열어 두었는지 확인한 뒤 다시 시도하세요.")
        if difference:
            _error(409, difference + " 원본의 위치는 바꾸지 않았습니다. 고른 것으로 새로 번역하려면 ‘만화 넣기’로 새 책으로 넣으세요.")
        linked = library.link_source(book, folder)
        return {**library.book_state(linked[0]), "linked_beside": len(linked) - 1}


# ── 책장 폴더 ──

def _folder_or_404(folder_id: str) -> dict:
    folder = library.get_folder(str(folder_id))
    if not folder:
        _error(404, "책장에 없는 폴더입니다.")
    return folder


@app.post("/api/folders")
def create_folder(body: dict = Body(...)):
    """책장 폴더를 만든다."""
    return library.create_folder(body.get("name"))


@app.put("/api/folders/{folder_id}/title")
def rename_folder(folder_id: str, body: dict = Body(...)):
    """책장 폴더의 이름을 바꾼다 — 폴더 번호도 바뀐다."""
    folder = _folder_or_404(folder_id)
    if folder["old"]:
        _error(409, "아직 책장으로 옮기지 않은 책이 들어 있습니다. 옮긴 뒤에 이름을 바꾸세요.")
    with _arranging(book["id"] for book in library.folder_books(folder_id)):
        return library.rename_folder(folder, body.get("title"))


@app.delete("/api/folders/{folder_id}")
def remove_folder(folder_id: str):
    """책장 폴더와 그 안의 번역본을 휴지통으로 보낸다. 원고는 그대로 둔다."""
    folder = _folder_or_404(folder_id)
    ids = {book["id"] for book in library.folder_books(folder_id)}
    with _arranging(ids):
        library.remove_folder(folder)
    jobs.forget(ids)
    return {"ok": True}


@app.post("/api/folders/{folder_id}/open")
def open_shelf_folder(folder_id: str):
    """책장 폴더를 탐색기로 연다."""
    folder = _folder_or_404(folder_id)
    if not os.path.isdir(folder["dir"]):
        _error(404, "아직 책장으로 옮기지 않은 폴더입니다.")
    _open_in_file_manager(folder["dir"])
    return {"ok": True}


# ── 예전 방식의 책 ──

@app.get("/api/old-library")
def old_library_status():
    """아직 책장으로 옮기지 않은 예전 방식의 책 (old_library.status)."""
    return old_library.status()


@app.post("/api/old-library/move")
def move_old_library():
    """예전 방식의 책을 뒤에서 한 권씩 책장으로 옮긴다."""
    old_library.start(jobs.wake)
    return old_library.status()


@app.post("/api/old-library/look")
def look_in_old_program(body: dict = Body(...)):
    """이전 딸깍 폴더(path)에서 가져올 수 있는 책 수와 크기, 사전 항목 수, 설정이 있는지."""
    found = old_library.look_in(str(body.get("path") or ""))
    return {**found, "books": len(found["books"])}


@app.post("/api/old-library/carry")
def carry_from_old_program(body: dict = Body(...)):
    """이전 딸깍 폴더(path)의 사전과 설정을 가져오고 책을 뒤에서 한 권씩 책장으로 옮긴다."""
    if jobs.is_running():
        _error(409, "번역하는 동안에는 가져올 수 없습니다. 끝나거나 멈춘 뒤에 다시 시도하세요.")
    found = old_library.look_in(str(body.get("path") or ""))
    old_library.carry_from(found)
    jobs.settings_chosen()
    if found["books"]:
        old_library.start(jobs.wake)
    return old_library.status()


@app.post("/api/books/{book_id}/open")
def open_folder(book_id: str, body: dict = Body(default={})):
    """원고(which가 input)나 번역본 폴더를 탐색기로 연다 — 원고가 압축 파일이면 그 파일이 놓인 폴더를 열고 파일을 골라 둔다."""
    book = _book_or_404(book_id)
    of_source = body.get("which") == "input"
    folder = book["input_dir"] if of_source else book["output_dir"]
    inside = split_archive(folder) if of_source else None
    if not (os.path.isfile(inside[0]) if inside else os.path.isdir(folder)):
        _error(404, "원본을 찾지 못했습니다." if of_source
               else "아직 번역본 폴더가 없습니다. 번역을 시작하면 만들어집니다.")
    _open_in_file_manager(os.path.dirname(inside[0]) if inside else folder, select=inside[0] if inside else "")
    return {"ok": True}


def _open_in_file_manager(folder: str, select: str = ""):
    """이 컴퓨터의 파일 탐색기로 폴더를 연다. select는 그 안에서 골라 둘 파일(Windows에서만)."""
    if select and sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{select}"')  # noqa: S603 — 파일 이름에는 따옴표를 쓸 수 없다
    elif sys.platform == "win32":
        # 끝에 \를 붙여야 늘 폴더가 열린다 — 없으면 Windows가 폴더 옆에 있는 같은 이름의 실행 파일(.exe 등)을 실행한다
        os.startfile(os.path.join(folder, ""))  # noqa: S606 — 이 컴퓨터의 탐색기로 연다
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])


@app.get("/api/books/{book_id}/pages/{name}/{kind}")
def page_image(request: Request, book_id: str, name: str, kind: str, w: int = 0, v: str = ""):
    book = _book_or_404(book_id)
    if kind not in ("original", "translated"):
        _error(404, "그림을 찾을 수 없습니다.")
    if name not in library.page_names(book):
        _error(404, "쪽을 찾을 수 없습니다.")
    path = os.path.join(book["input_dir"] if kind == "original" else book["output_dir"], name)
    try:
        stamp = page_stamp(path)
    except OSError:
        _error(404, "아직 만들지 않은 쪽입니다.")
    # 버전이 붙은 주소만 오래 둔다 — 같은 이름으로 원고를 바꿔도 화면이 옛 그림을 보여 주지 않게 나머지는 매번 묻는다
    cache = {"Cache-Control": "max-age=31536000, immutable" if v else "no-cache"}
    served = path if w <= 0 else _thumbnail(path, stamp, min(w, 1600))
    etag = f'"{hashlib.sha1(f"{served}|{stamp}".encode("utf-8")).hexdigest()}"'
    # 화면에 있는 그림과 같으면 그림 없이 '바뀌지 않음'(304)만 돌려준다
    if etag in [tag.strip(" W/") for tag in request.headers.get("if-none-match", "").split(",")]:
        return Response(status_code=304, headers={"ETag": etag, **cache})
    if w <= 0 and split_archive(path):
        try:
            image = read_page(path)
        except OSError:
            _error(409, "원본 압축 파일을 읽지 못했습니다. 다른 프로그램에서 쓰고 있는지 확인하세요.")
        return Response(image, media_type=mimetypes.guess_type(name)[0], headers={"ETag": etag, **cache})
    return FileResponse(served, media_type=None if w <= 0 else "image/jpeg", headers={"ETag": etag, **cache})


def _thumbnail(path: str, stamp: tuple, width: int) -> str:
    os.makedirs(THUMB_DIR, exist_ok=True)
    key = hashlib.sha1(f"{path}|{stamp}|{width}".encode("utf-8")).hexdigest()
    target = os.path.join(THUMB_DIR, key + ".jpg")
    if not os.path.exists(target):
        image = read_image_bgr(path)
        if image is None:
            _error(404, "그림을 읽지 못했습니다.")
        h, w = image.shape[:2]
        if w > width:
            image = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        # 다 쓴 뒤에 제 이름을 붙인다 — 덜 쓴 그림을 내주면 브라우저가 깨진 그림을 오래 붙든다. 같은 그림을 함께 만들던
        # 다른 요청이 먼저 끝냈으면 그것을 쓴다
        if not write_image_bgr(target, image, [cv2.IMWRITE_JPEG_QUALITY, 85]) and not os.path.exists(target):
            _error(500, "그림을 줄이지 못했습니다.")
    return target


# ── 내보내기 ──

def _volume(book: dict) -> export.Volume:
    """책에서 내보낼 것 — 화면에 보이는 쪽 가운데 완성한 쪽만."""
    pages = [page["name"] for page in library.book_state(book)["pages"] if page["typeset"]]
    return export.Volume(book["title"], [os.path.join(book["output_dir"], name) for name in pages])


def _download(pieces, filename: str):
    return StreamingResponse(pieces, media_type="application/vnd.comicbook+zip" if filename.endswith(".cbz") else "application/zip",
                             headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}"})


def _format_or_400(name: str) -> str:
    if name not in export.FORMATS:
        _error(400, "내보낼 수 없는 형식입니다.")
    return name


@app.get("/api/books/{book_id}/export/{file_format}")
def export_book(book_id: str, file_format: str):
    """책의 완성한 쪽을 CBZ나 ZIP 파일 하나로 내려받는다."""
    file_format, volume = _format_or_400(file_format), _volume(_book_or_404(book_id))
    if not volume.pages:
        _error(409, "아직 완성한 쪽이 없습니다.")
    return _download(export.one_book(volume), f"{volume.title}.{file_format}")


@app.get("/api/folders/{folder_id}/export/{file_format}")
def export_folder(folder_id: str, file_format: str):
    """책장 폴더에서 모든 쪽을 완성한 책들을 ZIP 파일 하나로 내려받는다 (export.several_books)."""
    file_format, folder = _format_or_400(file_format), _folder_or_404(folder_id)
    books = sorted(library.folder_books(folder_id), key=lambda book: natural_key(book["title"]))
    volumes = [_volume(book) for book in books if library.summary(book)["complete"]]
    if not volumes:
        _error(409, "아직 모든 쪽을 완성한 책이 없습니다.")
    return _download(export.several_books(volumes, file_format), f"{folder['title']}.zip")


@app.put("/api/books/{book_id}/reading")
def remember_reading(book_id: str, body: dict = Body(...)):
    """읽던 쪽(page)을 적어 둔다 — 다음에 이어 읽게."""
    book = _book_or_404(book_id)
    if body.get("page") not in library.page_names(book):
        _error(404, "쪽을 찾을 수 없습니다.")
    try:
        library.remember_reading(book, body["page"])
    except OSError:
        _error(500, "읽던 쪽을 적어 두지 못했습니다.")
    return {"ok": True}


# ── 번역 고치기 ──

def _page_or_404(book: dict, name: str):
    if name not in {os.path.basename(p) for p in list_page_images(book["input_dir"])}:
        _error(404, "쪽을 찾을 수 없습니다.")


def _need_editable(book_id: str):
    """대사를 고칠 수 없는 때면 오류로 답한다 — 다른 책을 작업하는 동안과, 이 책의 글자만 다시 쓰는 동안에는 고칠 수 있다."""
    if library.is_moving(book_id):
        _error(409, "번역본 폴더를 옮기는 중입니다. 끝난 뒤에 고치세요.")
    if jobs.translating(book_id):
        _error(409, "이 책을 번역하는 동안에는 고칠 수 없습니다. 끝난 뒤에 고치세요.")


@app.get("/api/books/{book_id}/lines/{name}")
def page_lines(book_id: str, name: str):
    book = _book_or_404(book_id)
    _page_or_404(book, name)
    return editor.page_lines(book, name)


@app.put("/api/books/{book_id}/lines/{name}")
def save_page_lines(book_id: str, name: str, body: dict = Body(...)):
    book = _book_or_404(book_id)
    _page_or_404(book, name)
    _need_editable(book_id)
    edits = body.get("edits") or {}
    if not isinstance(edits, dict):
        _error(400, "수정 내용의 형식이 올바르지 않습니다.")
    try:
        changed, left = editor.save_page_lines(book, name, edits, body.get("version"))
    except editor.Conflict:
        _error(409, "그사이 번역 내용이 바뀌어 저장하지 못했습니다. 입력한 내용은 그대로 있으니 확인하고 다시 저장하세요.")
    except KeyError as e:
        _error(404, str(e.args[0]) if e.args else "대사를 찾을 수 없습니다.")
    except ValueError as e:  # 글꼴 파일이 없거나 글자 크기가 범위 밖
        _error(400, str(e))
    # 편집 화면은 다시 쓴 뒤 대사를 새로 받는다. 기존 호출자에게는 계속 전체 내용을 준다.
    if body.get("compact") is True:
        return {"changed": changed, "left": left, "version": editor.version(book["output_dir"])}
    return {"changed": changed, **editor.page_lines(book, name)}


def _request_redraw(book: dict, name: str):
    try:
        editor.request_redraw(book, name)
    except KeyError as e:
        _error(404, e.args[0])
    except ValueError as e:
        _error(409, str(e))


@app.post("/api/books/{book_id}/retypeset/{name}")
def retypeset_page(book_id: str, name: str):
    """이 쪽을 저장된 번역으로 다시 쓴다 (번역 요청 없음). 다른 작업이 돌고 있으면 그 작업이 끝난 뒤에 쓴다. 화면이 이 요청
    뒤의 작업 상태를 받았는지 알 수 있게 그때의 판 번호(revision)를 돌려준다."""
    book = _book_or_404(book_id)
    _page_or_404(book, name)
    if library.is_moving(book_id):
        _error(409, "번역본 폴더를 옮기는 중입니다. 끝난 뒤에 다시 시도하세요.")
    _request_redraw(book, name)
    jobs.enqueue([book], EDITED)
    return {"revision": jobs.revision()}


@app.post("/api/books/{book_id}/retranslate/{name}")
def retranslate_page(book_id: str, name: str, body: dict = Body(default={})):
    """이 쪽만 번역을 새로 받아 다시 쓴다 — mode가 reread면 글 찾기부터 한다. 새 번역을 다 받을 때까지 전의 번역과 그림을 그대로
    두고, 다른 쪽은 건드리지 않는다. 다른 작업이 돌고 있으면 그 작업이 끝난 뒤에 한다."""
    book = _book_or_404(book_id)
    _page_or_404(book, name)
    mode = body.get("mode") or PAGE_MODES[0]
    if mode not in PAGE_MODES:
        _error(400, "실행 방식이 올바르지 않습니다.")
    if library.lacks_room(book):
        _error(507, "번역본을 저장할 공간이 부족합니다. 책장이 있는 드라이브의 공간을 비운 뒤 다시 시도하세요.")
    _require_ai([(book, mode)])
    asked = jobs.enqueue_pages(book, mode, [name])
    if asked is None:
        _error(409, "번역본 폴더를 옮기는 중입니다. 끝난 뒤에 다시 시도하세요.")
    return {"revision": asked}


@app.post("/api/books/{book_id}/restore/{name}")
def restore_page(book_id: str, name: str):
    """이 쪽을 다시 번역하기 전의 대사로 되돌려 다시 쓴다 (번역 요청 없음). 한 번 더 부르면 새 번역으로 돌아온다. left는 번역하지
    못한 대사 수 — 남아 있으면 다 채운 뒤에 쓴다."""
    book = _book_or_404(book_id)
    _page_or_404(book, name)
    _need_editable(book_id)
    try:
        left = editor.restore_replaced(book, name)
    except KeyError as e:
        _error(404, e.args[0])
    if not left:
        jobs.enqueue([book], EDITED)
    return {"revision": jobs.revision(), "left": left}


# ── 사전 ──

def _dictionary_terms() -> list:
    try:
        return editor.dictionary_entries()
    except editor.DictionaryUnreadable as e:
        _error(500, str(e))


@app.get("/api/dictionary")
def dictionary():
    """사람이 넣은 사전 — 번역 요청의 원문에 나오는 항목이 그 요청에 붙는다 (모든 책)."""
    return {"terms": _dictionary_terms()}


@app.post("/api/books/{book_id}/dictionary/guess")
def guess_dictionary_rendering(book_id: str, body: dict = Body(...)):
    """이 책이 원문을 어떻게 옮겼는지 짐작한다 — 사전에 넣을 때 함께 바꿀 표기를 미리 보여 주려고."""
    book = _book_or_404(book_id)
    source, target = body.get("source"), body.get("target") or ""
    if not isinstance(source, str) or not isinstance(target, str):
        _error(400, "원문을 선택하세요.")
    return editor.guess_book_rendering(book, source, target)


@app.post("/api/dictionary")
def add_dictionary_entry(body: dict = Body(...)):
    """사전에 '원문 → 표기'를 넣는다. book_id와 old(그 책에서 쓴 표기)를 주면 그 책 대사의 old를 새 표기로 바꾸고
    대사가 바뀐 쪽과 pages(함께 다시 쓸 쪽 — 번역 고치기에서 막 저장한 쪽)를 다시 쓴다 (번역 요청 없음).
    다른 작업이 돌고 있으면 그 작업이 끝난 뒤에 쓴다."""
    source, target, old = body.get("source"), body.get("target"), body.get("old") or ""
    extra = body.get("pages") or []
    if (not isinstance(source, str) or not isinstance(target, str) or not isinstance(old, str)
            or not isinstance(extra, list) or not all(isinstance(name, str) for name in extra)):
        _error(400, "원문과 표기를 입력하세요.")
    book = _book_or_404(str(body["book_id"])) if body.get("book_id") else None
    if book is not None:
        if old or extra:
            _need_editable(book["id"])
        for name in extra:
            _page_or_404(book, name)
            _request_redraw(book, name)
    try:
        result = editor.add_dictionary_entry(source, target, book, old, body.get("version"))
    except editor.Conflict:
        _error(409, "그사이 번역 내용이 바뀌어 저장하지 못했습니다. 입력한 내용은 그대로 있으니 확인하고 다시 저장하세요.")
    except ValueError as e:
        _error(400, str(e))
    if result["pages"] or extra:
        result["pages"] = sorted({*result["pages"], *extra})
        jobs.enqueue([book], EDITED)
    return {**result, "terms": _dictionary_terms(), "revision": jobs.revision()}


@app.delete("/api/dictionary")
def remove_dictionary_entry(body: dict = Body(...)):
    """사전 항목 하나를 지운다 — 이미 번역한 대사는 그대로 둔다."""
    source = body.get("source")
    try:
        removed = isinstance(source, str) and editor.remove_dictionary_entry(source)
    except ValueError as e:
        _error(400, str(e))
    if not removed:
        _error(404, "사전에 없는 원문입니다.")
    return {"terms": _dictionary_terms()}


# ── 번역 작업 ──

_AI_NEEDED = 428  # 번역 AI를 연결해야 할 수 있는 일 — 화면이 이 번호를 보고 연결하러 가는 길을 붙인다


def _require_ai(work: list):
    """(책, 작업 방식)들이 번역 AI를 쓰면 연결돼 있는지 먼저 본다 — 쪽을 읽은 뒤에야 로그인 때문에 멈추지 않게."""
    work = [(book, mode) for book, mode in work if mode not in ("retypeset", EDITED)]
    if not work:
        return
    if not translation_cli.resolve_backend():
        _error(_AI_NEEDED, translation_cli.missing_backend_message())
    if not any(_asks_ai(book, mode) for book, mode in work):
        return
    # 로그인된 것으로 확인한 적이 없으면 지금 확인한다. 자동이면 로그인되지 않은 것이 뒤로 밀려 다음 AI가 나온다
    checked = {}
    while (active := translation_cli.resolve_backend()) not in checked:
        if translation_cli.login_state(*active):
            return
        ok, checked[active] = translation_cli.check_login(*active, timeout_sec=20)
        if ok is not False:
            return
    _error(_AI_NEEDED, checked[active])


def _asks_ai(book: dict, mode: str) -> bool:
    """이 작업이 번역 AI에 요청할 것이 있는지 — 이어서 하는 책은 번역을 이미 다 받았을 수 있다."""
    if mode != "resume":
        return True
    state = library.book_state(book)
    return state["translated_count"] < state["page_count"] or state["failed_lines"] > 0


@app.post("/api/books/{book_id}/run")
def run_book(book_id: str, body: dict = Body(default={})):
    book = _book_or_404(book_id)
    mode = body.get("mode") or "resume"
    if mode not in RUN_MODES:
        _error(400, "실행 방식이 올바르지 않습니다.")
    if not library.has_source(book):
        _error(400, "원본을 찾지 못했습니다. ‘원본 위치 다시 지정’으로 연결하세요.")
    if library.lacks_room(book):
        _error(507, "번역본을 저장할 공간이 부족합니다. 책장이 있는 드라이브의 공간을 비운 뒤 다시 시도하세요.")
    _require_ai([(book, mode)])
    try:
        jobs.start(book, mode)
    except RuntimeError as e:
        _error(409, str(e))
    library.touch(book_id)
    return jobs.snapshot()


def _book_ids(body: dict) -> list:
    book_ids = body.get("book_ids") or []
    if not isinstance(book_ids, list) or not book_ids:
        _error(400, "작업할 책을 선택하세요.")
    return [str(book_id) for book_id in book_ids]


@app.post("/api/queue")
def enqueue_books(body: dict = Body(...)):
    """책 여러 권을 차례로 작업하게 줄 세운다 — 돌고 있는 작업이 없으면 맨 앞 책부터 바로 시작한다. mode가 edited면 고친
    대사가 아직 그림에 들어가지 않은 쪽만 다시 쓴다. 원고를 찾지 못한 책은 빼고 그 제목을 missing으로 돌려준다."""
    book_ids = _book_ids(body)
    mode = body.get("mode") or "resume"
    if mode not in (*RUN_MODES, EDITED):
        _error(400, "실행 방식이 올바르지 않습니다.")
    books = _books_or_404(book_ids)
    ready = [book for book in books if library.has_source(book)]
    missing = [book["title"] for book in books if book not in ready]
    if not ready:
        _error(400, f"원본을 찾지 못했습니다: {', '.join(missing)}")
    _require_ai([(book, mode) for book in ready])
    return {"added": jobs.enqueue(ready, mode), "missing": missing, **jobs.snapshot()}


@app.post("/api/queue/order")
def order_queue(body: dict = Body(...)):
    """기다리는 것을 items([{book_id, mode}])의 순서대로 다시 세운다."""
    try:
        order = [(str(item["book_id"]), str(item["mode"])) for item in body["items"]]
    except (TypeError, KeyError):
        _error(400, "순서를 읽지 못했습니다. 새로 고친 뒤 다시 시도하세요.")
    jobs.reorder(order)
    return jobs.snapshot()


@app.post("/api/queue/resume")
def resume_queue():
    """멈춰 둔 대기열을 다시 시작한다."""
    indexed = library.books_by_id()
    _require_ai([(indexed[book_id], mode) for book_id, mode in jobs.waiting() if book_id in indexed])
    jobs.resume()
    return jobs.snapshot()


@app.delete("/api/queue/skipped")
def dismiss_skipped_books():
    """넘어간 책 알림을 닫는다."""
    jobs.dismiss_skipped()
    return jobs.snapshot()


@app.delete("/api/queue")
def clear_queue():
    jobs.clear_queue()
    return jobs.snapshot()


@app.delete("/api/queue/{book_id}")
def dequeue_book(book_id: str, mode: str = ""):
    jobs.dequeue({book_id}, mode)
    return jobs.snapshot()


@app.post("/api/job/stop")
def stop_job(body: dict = Body(default={})):
    """지금 작업을 멈춘다. then이 next면 이 책만 멈추고 대기열의 다음 책으로 넘어가고, 아니면 대기열도 멈춰 둔다."""
    return {"ok": jobs.stop(skip=body.get("then") == "next")}


@app.get("/api/job/events")
async def job_events(request: Request):
    """지금 작업 상태가 바뀔 때마다 한 번씩 보낸다 (SSE)."""
    async def stream():
        last, idle = None, 0
        while not await request.is_disconnected():
            revision, payload = jobs.snapshot_with_revision(after_revision=last)
            if revision != last:
                last, idle = revision, 0
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            else:
                idle += 1
                if idle % 40 == 0:
                    yield ": keep-alive\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    return JSONResponse({"message": exc.detail}, status_code=exc.status_code)


@app.exception_handler(library.LibraryError)
@app.exception_handler(editor.BookUnreadable)
@app.exception_handler(ArchiveError)
async def _library_error(request: Request, exc: Exception):
    return JSONResponse({"message": str(exc)}, status_code=409)


@app.exception_handler(OSError)
async def _file_error(request: Request, exc: OSError):
    logger.warning("파일을 읽거나 쓰지 못했습니다 (%s %s, %s)", type(exc).__name__, exc.errno,
                   getattr(request.scope.get("route"), "path", ""))
    return JSONResponse({"message": "저장 공간이 부족합니다. 공간을 비운 뒤 다시 시도하세요." if exc.errno == errno.ENOSPC else
                         "파일을 읽거나 쓰지 못했습니다. 다른 프로그램에서 열어 두었다면 닫고 다시 시도하세요."}, status_code=500)


if os.path.isdir(DIST_DIR):
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="ui")
