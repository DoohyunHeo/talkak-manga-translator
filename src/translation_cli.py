"""번역 CLI(Antigravity CLI·Claude Code·Codex CLI)를 찾고 로그인을 확인하고 요청 세션을 연다.

세션은 요청마다 새 대화를 열어 하위 프로세스로 실행하고, 응답 형식(JSON 스키마)을 붙여 받은 결과를 dict로 돌려준다.
고를 수 있는 모델과 생각 깊이도 CLI에 물어 알려 준다.
"""
import copy
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from src import config

logger = logging.getLogger(__name__)

_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "skip": {"type": "boolean"},
                },
                "required": ["id", "text"],
            },
        },
    },
    "required": ["translations"],
}


def _with_rows(schema: dict) -> dict:
    """번역 답의 항목마다 줄별 번역(rows)도 적을 수 있는 형식."""
    made = copy.deepcopy(schema)
    made["properties"]["translations"]["items"]["properties"]["rows"] = {"type": "array", "items": {"type": "string"}}
    return made


_ROWS_SCHEMA = _with_rows(_RESPONSE_SCHEMA)

_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "skip": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "text"],
            },
        },
    },
    "required": ["fixes"],
}

_SHORTEN_SCHEMA = {
    "type": "object",
    "properties": {
        "alternatives": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "texts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "texts"],
            },
        },
    },
    "required": ["alternatives"],
}

_CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "verdict": {"type": "string"}},
                "required": ["id", "verdict"],
            },
        },
    },
    "required": ["verdicts"],
}

_AUTH_HINTS = ("authentication required", "sign in", "log in", "login")
# 다시 로그인해야만 풀리는 거절
_LOGIN_GONE = re.compile(r"\b401\b|expired|revoked|not logged in|(sign|log) in again|authentication required|authentication_error"
                         r"|invalid api key", re.I)
# 로그인을 갱신하다 연결이 끊긴 것 같은 잠깐의 오류 — 위의 거절이 아닐 때만 본다
_CONNECTION_LOST = re.compile(r"network|\b(dis)?connect|econn|fetch failed|timed? ?out|deadline|unreachable|unavailable|socket"
                              r"|getaddrinfo|enotfound|\b5\d\d\b", re.I)
_MODEL_LEVEL_SUFFIX = re.compile(r"-(low|medium|high|xhigh|max)$", re.I)

# 번역 CLI 이름 (로그·안내 문구)과 그 CLI로 쓰는 AI 서비스 이름
BACKEND_LABELS = {"antigravity": "Antigravity CLI", "claude": "Claude Code", "codex": "Codex CLI"}
BACKEND_SERVICES = {"claude": "Claude", "codex": "ChatGPT", "antigravity": "Gemini"}
# 로그인 안내 — 다시 시도해도 소용없어 실행을 멈추고 알린다
_LOGIN_HELP = {backend: f"{service} 로그인이 필요합니다. 설정의 ‘번역’에서 로그인하세요."
               for backend, service in BACKEND_SERVICES.items()}
_UNCHECKED = "로그인 상태를 확인하지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요."


class TranslationRefused(RuntimeError):
    """번역 AI가 오류로 답했다 — reason은 그 오류 문장."""

    def __init__(self, status, reason: str):
        super().__init__(f"번역 요청 실패 ({status}): {reason}")
        self.reason = reason


class TranslationUnavailable(RuntimeError):
    """다시 시도해도 소용없는 실패 (CLI 없음·로그인 필요) — 실행을 멈추고 알린다."""


class TranslationTimeout(RuntimeError):
    """시간 한도 안에 답이 오지 않았다 — 곁가지 요청(짧은 번역·확인)은 다시 묻지 않고 건너뛴다."""


def find_agy_executable() -> Optional[str]:
    """설정의 경로(그 자리에 파일이 있을 때), PATH, 기본 설치 위치 순으로 agy 실행 파일을 찾는다."""
    configured = str(config.AGY_PATH or "").strip()
    if configured and os.path.isfile(configured):
        return configured
    found = shutil.which("agy")
    if found:
        return found
    default = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
    return default if os.path.isfile(default) else None


def _find_cli(name: str, defaults: Sequence[str]) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    return next((path for path in defaults if path and os.path.isfile(path)), None)


def find_claude_executable() -> Optional[str]:
    """PATH, 기본 설치 위치(홈 폴더의 .local/bin, npm 전역) 순으로 Claude Code 실행 파일을 찾는다."""
    local_bin = os.path.join(os.path.expanduser("~"), ".local", "bin")
    npm = os.environ.get("APPDATA")
    return _find_cli("claude", [os.path.join(local_bin, "claude.exe"), os.path.join(local_bin, "claude"),
                                os.path.join(npm, "npm", "claude.cmd") if npm else ""])


def find_codex_executable() -> Optional[str]:
    """PATH, 실행 파일(launch)이 프로그램 폴더 안에 받아 둔 것, npm 전역 설치 위치 순으로 Codex CLI 실행 파일을 찾는다."""
    bundled = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".runtime", "codex", "codex.exe")
    npm = os.environ.get("APPDATA")
    return _find_cli("codex", [bundled, os.path.join(npm, "npm", "codex.cmd") if npm else ""])


# npm 전역 설치의 껍데기(.cmd)가 인자를 그대로 넘겨 부르는 파일
_SHIM_TARGET = re.compile(r'"%(?:~dp0|dp0%)\\?([^"%]+\.(?:exe|[cm]?js))"\s+%\*', re.I)


def _launch_prefix(executable: str) -> List[str]:
    """실행 명령 앞부분. npm 껍데기는 껍데기에 적힌 실행 파일이나 스크립트(node로)를 바로 부른다 — .cmd를 거치면
    cmd.exe가 경로와 인자(스키마 JSON 등)를 다시 해석한다. 적힌 파일을 못 찾으면 껍데기를 그대로 부른다."""
    if not executable.lower().endswith(".cmd"):
        return [executable]
    try:
        with open(executable, encoding="utf-8", errors="replace") as f:
            target = _SHIM_TARGET.search(f.read())
    except OSError:
        target = None
    folder = os.path.dirname(executable)
    path = os.path.normpath(os.path.join(folder, target[1])) if target else ""
    if not os.path.isfile(path):
        return [executable]
    if path.lower().endswith(".exe"):
        return [path]
    node = os.path.join(folder, "node.exe")
    if not os.path.isfile(node):
        node = shutil.which("node")
    return [node, path] if node else [executable]


# 이 프로그램을 Claude Code 안에서 띄웠을 때 물려받는 바깥 대화 표시 — 번역 요청은 따로 선 대화여야 한다
_CLAUDE_PARENT_ENV = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")


def child_env(backend: str) -> Optional[dict]:
    if backend != "claude":
        return None  # 그대로 물려준다
    return {name: value for name, value in os.environ.items() if name not in _CLAUDE_PARENT_ENV}


def _kill_tree(proc: subprocess.Popen):
    """시간을 넘긴 CLI를 끈다 — npm 껍데기(node)가 띄운 실제 CLI까지 (Windows는 taskkill /T)."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.communicate(timeout=10)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


def _run_quick(cmd: List[str], timeout_sec: int, env: Optional[dict] = None) -> Tuple[int, str, str]:
    """짧은 CLI 명령(로그인 상태·모델 목록) — (종료 코드, 표준 출력, 오류 출력). 시간을 넘기면 자식까지 끄고 TimeoutExpired."""
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        out, err = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        raise
    return proc.returncode, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")


_LOGIN_CHECKS = {"antigravity": ["models"], "claude": ["auth", "status", "--json"], "codex": ["login", "status"]}
_login_states: Dict[Tuple[str, str], Optional[bool]] = {}  # (이름, 실행 파일) → 마지막으로 확인한 로그인 여부
# 번역 요청에서 로그인을 거절당한 AI — 상태 명령은 저장된 로그인이 있는지만 보아 만료된 로그인도 로그인됐다고 답한다
_refused_logins = set()


def _login_refused(backend: str, message: str) -> TranslationUnavailable:
    if _CONNECTION_LOST.search(message) and not _LOGIN_GONE.search(message):
        return TranslationUnavailable(_UNCHECKED)
    _refused_logins.add(backend)  # 로그인하라고 안내하면 설정에도 로그인 단추가 있어야 한다
    return TranslationUnavailable(_LOGIN_HELP[backend])


def login_was_refused(backend: str) -> bool:
    return backend in _refused_logins


def forget_refusal(backend: str):
    """다시 로그인했거나 다시 확인해 달라고 했다 — 상태 명령의 답을 다시 믿는다."""
    _refused_logins.discard(backend)


def login_state(backend: str, executable: str) -> Optional[bool]:
    """마지막으로 확인한 로그인 여부 — 아직 확인하지 않았거나 확인하지 못했으면 None."""
    return False if backend in _refused_logins else _login_states.get((backend, executable))


def check_login(backend: str, executable: Optional[str] = None, timeout_sec: int = 60) -> Tuple[Optional[bool], str]:
    """(로그인 여부, 안내 문구) — 확인하지 못하면 None. 번역 요청은 보내지 않는다 (agy는 모델 목록, Claude Code·Codex는
    로그인 상태 명령)."""
    executable = executable or find_executable(backend)
    if not executable:
        return False, f"{BACKEND_LABELS[backend]}를 찾지 못했습니다."
    ok, message = _check_login(backend, executable, timeout_sec)
    key = (backend, executable)
    if ok:
        with _options_lock:
            _, options = _options_cache.get(key, (0, {}))
            if _login_states.get(key) is False or options.get("failed"):
                _options_cache.pop(key, None)  # 로그인하기 전에 읽지 못한 모델 목록을 다시 읽게 한다
    _login_states[key] = ok
    return ok, message


def _check_login(backend: str, executable: str, timeout_sec: int) -> Tuple[Optional[bool], str]:
    command = _launch_prefix(executable) + _LOGIN_CHECKS[backend]
    try:
        code, out, err = _run_quick(command, timeout_sec, env=child_env(backend))
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("%s 로그인 확인 실패: %s", BACKEND_LABELS[backend], type(e).__name__)
        return None, _UNCHECKED
    ok = code == 0
    if ok and backend == "claude":
        # 상태 JSON에는 계정 정보가 들어 있어 로그인 여부만 본다
        ok = bool((_json_from_text(out) or {}).get("loggedIn"))
    if ok and backend in _refused_logins:
        return False, _LOGIN_HELP[backend]
    if ok:
        return True, "로그인되어 있습니다."
    if backend == "antigravity" and not any(hint in err.lower() for hint in _AUTH_HINTS):
        # 모델 목록은 로그인 말고 인터넷 연결 때문에도 실패한다
        logger.warning("%s 로그인 확인 실패: %s", BACKEND_LABELS[backend], _agy_error(err) or f"exit {code}")
        return None, _UNCHECKED
    return False, _LOGIN_HELP[backend]


def _agy_error(stderr_text: str) -> str:
    """stderr의 'AGY_ERROR: {...}' 줄에서 오류 문구를 꺼낸다 (없으면 빈 문자열)."""
    for line in reversed(stderr_text.splitlines()):
        if "AGY_ERROR:" in line:
            payload = line.split("AGY_ERROR:", 1)[1].strip()
            try:
                data = json.loads(payload)
                return str(data.get("message") or data.get("error") or payload)
            except json.JSONDecodeError:
                return payload
    return ""


def _parse_stream(stdout_text: str):
    """stream-json 출력에서 결과 이벤트를 꺼낸다. 결과 이벤트가 없으면 None."""
    result = None
    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "result":
            result = event.get("result") or {}
    return result


def _stream_events(stdout_text: str) -> List[str]:
    """stream-json 출력에 온 이벤트 종류와 개수 (온 차례대로, 예: ['init', 'message×12', 'result'])."""
    counts: Dict[str, int] = {}
    for line in stdout_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            name = str(json.loads(line).get("event") or "?")
        except (json.JSONDecodeError, AttributeError):
            continue
        counts[name] = counts.get(name, 0) + 1
    return [name if count == 1 else f"{name}×{count}" for name, count in counts.items()]


def _parse_json_text(text: str) -> Optional[dict]:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


class AntigravitySession:
    """Antigravity CLI(agy) 번역 요청 — 요청마다 새 대화로 보낸다 (지침이 요청마다 실린다)."""

    backend = "antigravity"
    name = BACKEND_LABELS["antigravity"]

    def __init__(self, executable: str, system_prompt: str, model: str = "", effort: str = "",
                 timeout_sec: int = 600):
        self.executable = executable
        self.system_prompt = (system_prompt or "").strip()
        self.model = (model or "").strip()
        self.effort = (effort or "").strip().lower()
        self.timeout_sec = max(30, int(timeout_sec or 600))
        self.key = ""  # 번역 창구가 붙이는 요청 이름 — 기록에서 요청을 가른다
        self.last_events: List[str] = []  # 마지막 응답에서 받은 이벤트 종류 (쓸 번역이 없을 때 원인 확인용)
        self.last_response = ""  # 마지막 응답 본문 앞부분
        # 에이전트가 프로젝트 파일을 건드리지 않도록 빈 작업 폴더에서 실행한다
        self._workdir = tempfile.mkdtemp(prefix="talkak_agy_")
        self._schema_paths = {kind: self._write_schema(f"{kind}_schema.json", schema) for kind, schema in _SCHEMAS.items()}

    def _write_schema(self, name: str, schema: dict) -> str:
        path = os.path.join(self._workdir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema, f, ensure_ascii=False)
        return path

    def _command(self, schema_path: str, timeout_sec: Optional[int] = None) -> List[str]:
        # 대사 목록은 명령줄 길이 제한(Windows 약 32K자)을 넘기 쉬워 표준 입력(stream-json)으로 보낸다.
        # --sandbox: 에이전트의 터미널 명령 실행을 막는다 (번역에는 도구가 필요 없다).
        cmd = [
            self.executable,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--json-schema", schema_path,
            "--disable-slash-commands",
            "--sandbox",
            "--print-timeout", f"{int(timeout_sec or self.timeout_sec)}s",
        ]
        if self.model:
            cmd += ["--model", self.model]
        # 이름에 수준이 붙은 모델(gemini-3.8-flash-high 등)에 --effort를 같이 주면 CLI가 충돌로 거절한다.
        if self.effort and not _MODEL_LEVEL_SUFFIX.search(self.model):
            cmd += ["--effort", self.effort]
        # -p는 바로 뒤 값을 프롬프트로 삼으므로 빈 값으로 맨 끝에 둔다 (실제 프롬프트는 표준 입력)
        return cmd + ["-p="]

    def close(self):
        """빈 작업 폴더를 치운다 (대화 자체는 CLI 쪽에 남는다)."""
        shutil.rmtree(self._workdir, ignore_errors=True)

    def request(self, prompt: str, review: bool = False, shorten: bool = False, confirm: bool = False,
                limit_sec: Optional[int] = None, rows: bool = False) -> dict:
        """프롬프트 한 번을 보내고 스키마대로 받은 결과(dict)를 돌려준다. 실패하면 예외.

        review=True면 고칠 항목만 받는 형식(의심 대사 확인)으로, rows=True면 줄마다 나눈 번역도 받는 형식으로 받는다.
        limit_sec를 주면 그 시간 안에 끝내고 넘기면 TranslationTimeout을 올린다 (없으면 설정의 번역 시간 한도).
        기다리는 동안의 알림은 번역 창구를 기다리는 쪽(파이프라인)이 낸다 — 대화 여러 개가 동시에 돈다.
        """
        limit = int(limit_sec or self.timeout_sec)
        started = time.time()
        proc = subprocess.Popen(
            self._command(self._schema_paths[_schema_kind(review, shorten, confirm, rows)], limit), cwd=self._workdir,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        payload = (json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            out, err = proc.communicate(input=payload, timeout=limit + (5 if limit_sec else 60))
        except subprocess.TimeoutExpired:
            _kill_tree(proc)  # 자식 프로세스가 출력 통로를 쥐고 있어도 기다림이 끝나게 함께 끈다
            raise TranslationTimeout(f"번역 응답이 {limit}초 안에 오지 않았습니다")

        stdout_text = out.decode("utf-8", errors="replace")
        stderr_text = err.decode("utf-8", errors="replace")
        result = _parse_stream(stdout_text)
        self.last_events = _stream_events(stdout_text)
        self.last_response = str((result or {}).get("response") or "")[:300]
        status = str((result or {}).get("status", "")).upper()
        if proc.returncode != 0 or status != "SUCCESS":
            stderr_lines = [line for line in stderr_text.splitlines()
                            if line.strip() and "logging before google.Init" not in line]
            message = ((result or {}).get("error") or _agy_error(stderr_text)
                       or "\n".join(stderr_lines)[-500:] or f"exit {proc.returncode}")
            if any(hint in str(message).lower() for hint in _AUTH_HINTS):
                raise _login_refused("antigravity", str(message))
            if limit_sec and time.time() - started >= limit - 1:
                raise TranslationTimeout(f"번역 응답이 {limit}초 안에 오지 않았습니다")
            raise TranslationRefused(status or proc.returncode, str(message))

        usage = result.get("usage") or {}
        logger.info("번역 응답 %.1f초 (%s), 입력 토큰 %s / 출력 토큰 %s", time.time() - started, self.key or "대화",
                    usage.get("input_tokens", "?"), usage.get("output_tokens", "?"))
        structured = result.get("structured_output")
        if not isinstance(structured, dict):
            # 스키마가 적용되지 않은 응답 대비: 본문 전체를 JSON으로 읽어 본다
            structured = _json_from_text(str(result.get("response") or "")) or {}
        return structured


_SCHEMAS = {"response": _RESPONSE_SCHEMA, "rows": _ROWS_SCHEMA, "review": _REVIEW_SCHEMA, "shorten": _SHORTEN_SCHEMA,
            "confirm": _CONFIRM_SCHEMA}


def _schema_kind(review: bool, shorten: bool, confirm: bool, rows: bool = False) -> str:
    return "confirm" if confirm else "shorten" if shorten else "review" if review else "rows" if rows else "response"


_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _json_from_text(text: str) -> Optional[dict]:
    """응답 본문을 JSON으로 — 코드 울타리(```json)나 앞뒤 군말이 붙어 있으면 첫 { 부터 마지막 } 까지."""
    text = (text or "").strip()
    value = _parse_json_text(text) or _parse_json_text(_JSON_FENCE.sub("", text))
    if value is None and "{" in text:
        value = _parse_json_text(text[text.find("{"):text.rfind("}") + 1])
    return value


def _last_json_object(text: str) -> Optional[dict]:
    """출력 전체, 안 되면 마지막 JSON 줄 (앞에 경고 줄이 섞여 있어도)."""
    value = _parse_json_text((text or "").strip())
    if value is not None:
        return value
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            value = _parse_json_text(line)
            if value is not None:
                return value
    return None


def _strict_schema(schema):
    """엄격 스키마 — 객체마다 모든 속성을 required에 넣고 추가 속성을 막는다. 원래 선택이던 속성은 null도 받는다
    (Codex CLI가 요구한다. 받은 null은 _drop_nulls로 빼 다른 CLI와 같은 모양으로 만든다)."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if isinstance(out.get("properties"), dict):
        required = set(out.get("required") or ())
        properties = {}
        for name, sub in out["properties"].items():
            sub = _strict_schema(sub)
            if name not in required:
                kind = sub.get("type")
                sub = ({**sub, "type": [kind, "null"]} if isinstance(kind, str)
                       else {"anyOf": [sub, {"type": "null"}]})
            properties[name] = sub
        out.update(properties=properties, required=list(properties), additionalProperties=False)
    if isinstance(out.get("items"), dict):
        out["items"] = _strict_schema(out["items"])
    return out


def _drop_nulls(value):
    if isinstance(value, dict):
        return {key: _drop_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_nulls(item) for item in value]
    return value


def _tail(text: str, lines: int = 5) -> str:
    return "\n".join([line for line in (text or "").splitlines() if line.strip()][-lines:])


class _SingleShotSession:
    """요청마다 새 대화를 여는 번역 CLI(Claude Code·Codex)의 공통 틀 — AntigravitySession과 같은 모양이다.

    요청마다 지침이 실린다. 프로젝트 파일을 건드리지 않도록 빈 임시 폴더에서 도구 없이 실행하고, 프롬프트는 표준 입력으로
    보낸다 (명령줄 길이 제한).
    """

    backend = ""
    name = ""

    def __init__(self, executable: str, system_prompt: str, model: str = "", effort: str = "",
                 timeout_sec: int = 600):
        self.executable = executable
        self.system_prompt = (system_prompt or "").strip()
        self.model = (model or "").strip()
        self.effort = (effort or "").strip().lower()
        self.timeout_sec = max(30, int(timeout_sec or 600))
        self.key = ""  # 번역 창구가 붙이는 요청 이름
        self.last_events: List[str] = []  # 마지막 응답에서 받은 이벤트 종류 (쓸 번역이 없을 때 원인 확인용)
        self.last_response = ""  # 마지막 응답 본문 앞부분
        self._prefix = _launch_prefix(executable)
        self._workdir = tempfile.mkdtemp(prefix=f"talkak_{self.backend}_")

    def close(self):
        """빈 작업 폴더를 치운다."""
        shutil.rmtree(self._workdir, ignore_errors=True)

    def _run(self, cmd: List[str], prompt: str, limit: int) -> Tuple[int, str, str]:
        proc = subprocess.Popen(cmd, cwd=self._workdir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=child_env(self.backend),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            out, err = proc.communicate(input=prompt.encode("utf-8"), timeout=limit)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            raise TranslationTimeout(f"번역 응답이 {limit}초 안에 오지 않았습니다")
        return proc.returncode, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")

    def _failure(self, message: str, auth_hints: Sequence[str], status) -> Exception:
        if any(hint in message.lower() for hint in auth_hints):
            return _login_refused(self.backend, message)
        return TranslationRefused(status, message[-500:])

    def _log_usage(self, started: float, input_tokens, output_tokens):
        logger.info("번역 응답 %.1f초 (%s), 입력 토큰 %s / 출력 토큰 %s", time.time() - started, self.key or "대화",
                    input_tokens, output_tokens)


# Claude Code의 기본 시스템 프롬프트(코딩 도우미 설명)를 대신하는 한 줄 — 지침·형식은 요청 본문에 실린다
_CLAUDE_SYSTEM_PROMPT = "사용자 메시지에 적힌 지침대로 답합니다. 답은 지정된 JSON 형식으로만 합니다."
_CLAUDE_AUTH_HINTS = ("not logged in", "/login", "invalid api key", "oauth", "authentication_error", "failed to authenticate")


class ClaudeCodeSession(_SingleShotSession):
    """Claude Code(claude -p) 번역 요청 — 도구·슬래시 명령·MCP·세션 저장을 끄고, 전역·프로젝트 설정(CLAUDE.md·훅)을
    읽지 않는다. --bare는 쓰지 않는다 (API 키만 받아 구독 로그인으로는 못 쓴다)."""

    backend = "claude"
    name = BACKEND_LABELS["claude"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._system_path = os.path.join(self._workdir, "system_prompt.txt")
        with open(self._system_path, "w", encoding="utf-8") as f:
            f.write(_CLAUDE_SYSTEM_PROMPT)

    def _command(self, schema: dict) -> List[str]:
        cmd = self._prefix + [
            "-p", "--output-format", "json",
            "--json-schema", json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
            "--system-prompt-file", self._system_path,
            "--tools", "", "--disable-slash-commands", "--no-session-persistence", "--strict-mcp-config",
            "--setting-sources", "",
        ]
        if self.effort:
            cmd += ["--effort", self.effort]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def request(self, prompt: str, review: bool = False, shorten: bool = False, confirm: bool = False,
                limit_sec: Optional[int] = None, rows: bool = False) -> dict:
        """AntigravitySession.request와 같다 — 스키마대로 받은 결과(dict). 실패하면 예외."""
        limit = int(limit_sec or self.timeout_sec)
        started = time.time()
        code, out, err = self._run(self._command(_SCHEMAS[_schema_kind(review, shorten, confirm, rows)]), prompt, limit)
        data = _last_json_object(out) or {}
        self.last_events = [str(data.get("subtype") or "결과 없음")] + (
            [f"turn×{data['num_turns']}"] if data.get("num_turns") else [])
        self.last_response = str(data.get("result") or "")[:300]
        if code != 0 or not data or data.get("is_error"):
            message = str(data.get("result") or "") or _tail(err) or _tail(out) or f"exit {code}"
            raise self._failure(message, _CLAUDE_AUTH_HINTS, data.get("subtype") or code)
        usage = data.get("usage") or {}
        # 입력 토큰 = 새로 읽은 것 + 캐시에 쓴 것 + 캐시에서 읽은 것
        inputs = sum(int(usage.get(name) or 0) for name in
                     ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) if usage else "?"
        self._log_usage(started, inputs, usage.get("output_tokens", "?"))
        structured = data.get("structured_output")
        if not isinstance(structured, dict):
            # 스키마가 적용되지 않은 응답 대비: 본문을 JSON으로 읽어 본다
            structured = _json_from_text(str(data.get("result") or "")) or {}
        return structured


# 명령 실행·그림·브라우저·앱·여러 에이전트 같은 도구와 기술(skill) 사용 안내를 끈다 — 번역에는 도구가 필요 없다.
# -c로 주면 모르는 이름은 CLI가 조용히 넘기므로 버전이 바뀌어도 실행이 막히지 않는다 (--disable은 모르는 이름이면 멈춘다)
_CODEX_OFF = (
    "features.shell_tool=false", "features.unified_exec=false", "features.view_image=false",
    "features.image_generation=false", "features.browser_use=false", "features.computer_use=false",
    "features.apps=false", "features.plugins=false", "features.multi_agent=false", "features.goals=false",
    "features.hooks=false", "agents.enabled=false", "skills.include_instructions=false",
    # 웹 검색은 기본으로 켜져 있어 따로 끈다
    "web_search=disabled",
)
_CODEX_AUTH_HINTS = ("not logged in", "codex login", "please log in", "unauthorized", "authentication required",
                     "sign in")


def _codex_error(event: dict) -> str:
    if event.get("type") == "error":
        return str(event.get("message") or "")
    error = event.get("error")
    return str(error.get("message") or "") if isinstance(error, dict) else str(error or "")


def _codex_event_names(events: List[dict]) -> List[str]:
    counts: Dict[str, int] = {}
    for event in events:
        name = str(event.get("type") or "?")
        item = event.get("item")
        if isinstance(item, dict) and item.get("type"):
            name += f":{item['type']}"
        counts[name] = counts.get(name, 0) + 1
    return [name if count == 1 else f"{name}×{count}" for name, count in counts.items()]


class CodexSession(_SingleShotSession):
    """Codex CLI(codex exec) 번역 요청 — 전역 설정(config.toml)·규칙 파일을 읽지 않고 세션을 저장하지 않으며,
    빈 임시 폴더에서 읽기 전용으로 실행한다. 스키마는 엄격 규칙(모든 속성 required·추가 속성 금지)으로 바꿔 보낸다."""

    backend = "codex"
    name = BACKEND_LABELS["codex"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._schema_paths = {}
        for kind, schema in _SCHEMAS.items():
            path = os.path.join(self._workdir, f"{kind}_schema.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_strict_schema(schema), f, ensure_ascii=False)
            self._schema_paths[kind] = path
        self._answer_path = os.path.join(self._workdir, "answer.json")

    def _command(self, kind: str) -> List[str]:
        cmd = self._prefix + [
            "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
            "-s", "read-only", "-C", self._workdir, "--color", "never", "--json",
            "--output-schema", self._schema_paths[kind], "--output-last-message", self._answer_path,
        ]
        for option in _CODEX_OFF:
            cmd += ["-c", option]
        if self.effort:
            cmd += ["-c", f"model_reasoning_effort={self.effort}"]
        if self.model:
            cmd += ["-m", self.model]
        return cmd + ["-"]  # 프롬프트는 표준 입력

    def request(self, prompt: str, review: bool = False, shorten: bool = False, confirm: bool = False,
                limit_sec: Optional[int] = None, rows: bool = False) -> dict:
        """AntigravitySession.request와 같다 — 스키마대로 받은 결과(dict). 실패하면 예외."""
        limit = int(limit_sec or self.timeout_sec)
        if os.path.exists(self._answer_path):
            os.remove(self._answer_path)
        started = time.time()
        code, out, err = self._run(self._command(_schema_kind(review, shorten, confirm, rows)), prompt, limit)
        events = [event for event in (_parse_json_text(line.strip()) for line in out.splitlines()
                                      if line.strip().startswith("{")) if event]
        self.last_events = _codex_event_names(events)
        text = ""
        if os.path.exists(self._answer_path):
            with open(self._answer_path, encoding="utf-8", errors="replace") as f:
                text = f.read().strip()
        if not text:
            text = next((str(event["item"].get("text") or "") for event in reversed(events)
                         if event.get("type") == "item.completed" and isinstance(event.get("item"), dict)
                         and event["item"].get("type") == "agent_message"), "")
        self.last_response = text[:300]
        errors = [_codex_error(event) for event in events if event.get("type") in ("error", "turn.failed")]
        failed = any(event.get("type") == "turn.failed" for event in events)
        if code != 0 or failed or not text:
            message = "; ".join(m for m in errors if m) or _tail(err) or f"exit {code}"
            raise self._failure(message, _CODEX_AUTH_HINTS, code)
        usage = next((event.get("usage") for event in reversed(events)
                      if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict)), {})
        self._log_usage(started, usage.get("input_tokens", "?"), usage.get("output_tokens", "?"))
        return _drop_nulls(_json_from_text(text) or {})


# 세 세션 모두 request(prompt, review/shorten/confirm/rows, limit_sec)·close()와 key·name·last_events·last_response가 같다
TranslationSession = Union[AntigravitySession, ClaudeCodeSession, CodexSession]


# ── 번역 CLI 고르기 ──

_SESSION_TYPES = {"antigravity": AntigravitySession, "claude": ClaudeCodeSession, "codex": CodexSession}
_FINDERS = {"antigravity": find_agy_executable, "claude": find_claude_executable, "codex": find_codex_executable}


def find_executable(backend: str) -> Optional[str]:
    return _FINDERS[backend]()


def detect_backends() -> Dict[str, Optional[str]]:
    """설치된 번역 CLI — {이름: 실행 파일 경로(없으면 None)}, auto가 고르는 순서대로."""
    return {backend: find_executable(backend) for backend in config.TRANSLATION_BACKENDS}


def resolve_backend(choice: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """설정에서 고른 번역 CLI의 (이름, 실행 파일). auto면 설치된 것 중 agy → Claude Code → Codex 순으로 고르되, 로그인되지
    않은 것으로 확인된 CLI는 뒤로 미룬다. 못 찾으면 None."""
    choice = choice or config.TRANSLATION_BACKEND
    names = config.TRANSLATION_BACKENDS if choice == "auto" else (choice,)
    installed = [(name, find_executable(name)) for name in names if name in _FINDERS]
    installed = [found for found in installed if found[1]]
    return next((found for found in installed if login_state(*found) is not False), installed[0] if installed else None)


def missing_backend_message(choice: Optional[str] = None) -> str:
    """번역 CLI가 없을 때의 안내 — 설치와 로그인은 설정의 ‘번역’에서 한다."""
    choice = choice or config.TRANSLATION_BACKEND
    if choice in BACKEND_LABELS:
        return (f"설정에서 고른 {BACKEND_LABELS[choice]}가 이 컴퓨터에 없습니다. 설정의 ‘번역’에서 설치하거나 다른 AI를 "
                "고르세요.")
    return f"번역에 쓸 AI가 없습니다. 설정의 ‘번역’에서 {' · '.join(BACKEND_SERVICES.values())} 가운데 하나를 연결하세요."


def create_session(backend: str, executable: str, system_prompt: str, model: str = "", effort: str = "",
                   timeout_sec: int = 600):
    """고른 번역 CLI의 요청 세션 — 셋 다 request(prompt, review/shorten/confirm/rows, limit_sec)·close()가 같다."""
    return _SESSION_TYPES[backend](executable, system_prompt, model=model, effort=effort, timeout_sec=timeout_sec)


# Claude Code에는 모델 목록 명령이 없어 도움말(--model)에 적힌 별칭만 둔다 — 별칭은 그 계열의 최신 모델이다
_CLAUDE_MODEL_ALIASES = (("fable", "Fable"), ("opus", "Opus"), ("sonnet", "Sonnet"))
_OPTIONS_TTL_SEC = 1800
_options_cache: Dict[Tuple[str, str], Tuple[float, dict]] = {}
_options_lock = threading.Lock()
_listing = {backend: threading.Lock() for backend in config.TRANSLATION_BACKENDS}  # 같은 목록 명령을 겹쳐 실행하지 않게


def _agy_models(executable: str) -> List[dict]:
    code, out, err = _run_quick([executable, "models"], 60)
    if code != 0:
        raise RuntimeError(_agy_error(err) or f"exit {code}")
    models = []
    for line in out.splitlines():
        model, _, label = line.strip().partition("\t")
        if label.strip() and config.valid_model_name(model):
            entry = {"id": model, "label": label.strip()}
            if _MODEL_LEVEL_SUFFIX.search(model):
                entry["efforts"] = []  # 이름에 수준이 붙은 모델 — --effort를 같이 주면 CLI가 거절한다
            models.append(entry)
    return models


def _codex_models(executable: str) -> List[dict]:
    code, out, _ = _run_quick(_launch_prefix(executable) + ["debug", "models"], 60)
    catalog = _parse_json_text(out) if code == 0 else None
    if not isinstance(catalog, dict):
        raise RuntimeError(f"모델 목록을 읽지 못했습니다 (exit {code})")
    listed = [m for m in catalog.get("models") or [] if isinstance(m, dict) and m.get("visibility") == "list"
              and config.valid_model_name(str(m.get("slug") or ""))]
    models = []
    for model in sorted(listed, key=lambda m: m.get("priority") or 0):
        levels = [str(level.get("effort") if isinstance(level, dict) else level)
                  for level in model.get("supported_reasoning_levels") or []]
        models.append({"id": model["slug"], "label": str(model.get("display_name") or model["slug"]),
                       "efforts": [level for level in config.TRANSLATION_EFFORT_LEVELS["codex"] if level in levels]})
    return models


def _cached_options(key: Tuple[str, str]) -> Optional[dict]:
    with _options_lock:
        hit = _options_cache.get(key)
        return hit[1] if hit and time.time() < hit[0] else None


def backend_options(backend: str, executable: Optional[str] = None, wait: bool = True) -> Optional[dict]:
    """고를 수 있는 모델과 생각 깊이 — {"models": [{"id", "label"[, "efforts"]}], "efforts": [...]}.

    models의 첫 항목(id "")은 CLI 기본 모델이다. 모델 목록은 CLI가 알려 주는 것(agy models, codex debug models)이고,
    목록 명령이 없는 Claude Code는 도움말에 적힌 별칭만 둔다. 모델에 efforts가 있으면 그 모델은 그 값만 받는다
    (빈 목록 = 이름에 수준이 붙어 생각 깊이를 따로 주지 않는 모델). efforts는 기본 모델이 받는 값 — Codex는 목록의
    모든 모델이 받는 값이다. 목록은 잠시 기억해 둔다 (명령마다 몇 초 걸린다). wait가 False면 명령을 실행해야 하는
    목록은 기다리지 않고 None. 목록을 읽지 못했으면 failed가 True이고 models에는 CLI 기본 모델만 있다.
    """
    executable = executable or find_executable(backend)
    key = (backend, executable or "")
    options = _cached_options(key)
    if options is not None:
        return options
    if not wait and executable and backend != "claude":
        return None
    with _listing[backend]:
        return _cached_options(key) or _read_options(key)


def forget_failed_options():
    """읽지 못한 모델 목록을 다음에 다시 읽게 한다."""
    with _options_lock:
        for key in [key for key, (_, options) in _options_cache.items() if options.get("failed")]:
            del _options_cache[key]


def _read_options(key: Tuple[str, str]) -> dict:
    """CLI에 모델 목록을 물어 기억해 둔다."""
    backend, executable = key
    options = {"models": [{"id": "", "label": "기본"}], "efforts": list(config.TRANSLATION_EFFORT_LEVELS[backend])}
    keep = _OPTIONS_TTL_SEC
    try:
        if backend == "claude":
            options["models"] += [{"id": alias, "label": label} for alias, label in _CLAUDE_MODEL_ALIASES]
        elif executable and backend == "antigravity":
            options["models"] += _agy_models(executable)
        elif executable and backend == "codex":
            models = _codex_models(executable)
            options["models"] += models
            common = [level for level in options["efforts"] if all(level in m["efforts"] for m in models)]
            options["efforts"] = common or options["efforts"]
        if executable and len(options["models"]) < 2:
            raise RuntimeError("모델 목록이 비었습니다")
    except (OSError, RuntimeError, subprocess.TimeoutExpired, AttributeError, TypeError, ValueError) as e:  # 목록의 모양이 바뀌었을 때도
        logger.info("%s 모델 목록을 읽지 못했습니다: %s", BACKEND_LABELS[backend], e)
        options["failed"] = True
        keep = 60  # 로그인 전일 수 있어 곧 다시 본다
    with _options_lock:
        _options_cache[key] = (time.time() + keep, options)
    return options
