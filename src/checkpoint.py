import contextlib
import copy
import hashlib
import json
import logging
import os
import shutil
import time
from typing import Dict, List, Optional, Tuple

from src import edited_pages, replaced_pages
from src.data_models import PageData, TranslationStatus
from src.page_source import read_page
from src.serialization import (
    InvalidPageData, load_page_data_json, append_page_data_json, save_page_data_json,
    save_translations,
)
from src.utils import replace_file

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION = 1
META_FILENAME = "checkpoint_meta.json"


def fingerprint(page: bytes) -> str:
    """입력 이미지 내용 지문 — 같은 이름에 다른 그림이 들어오면 달라진다."""
    return hashlib.sha1(page).hexdigest()


def _file_fingerprint(path: str) -> str:
    return fingerprint(read_page(path))

# 다른 모듈에서도 원래 이름과 같은 객체를 사용한다.
file_fingerprint = _file_fingerprint


class CheckpointUnreadable(RuntimeError):
    """저장된 진행 기록이나 번역을 읽을 수 없거나 지금 원고의 것이 아니어서 이어서 할 수 없다 — 글은 화면에 그대로 보인다."""


def _restore_checkpoint_names(archived):
    """백업으로 옮긴 파일들을 원래 이름으로 되돌린다."""
    for path, backup in reversed(archived):
        try:
            os.rename(backup, path)
        except OSError:
            logger.error("백업한 체크포인트를 되돌리지 못했습니다.")


def _archive_checkpoint(paths, suffix):
    """파일들을 아직 없는 백업 이름으로 옮긴다 — 하나라도 못 옮기면 옮긴 것을 되돌리고 오류를 낸다."""
    serial = 0
    while True:
        tag = suffix if not serial else f"{suffix}.{serial}"
        if not any(os.path.lexists(path + tag) for path in paths):
            break
        serial += 1
    archived = []
    try:
        for path in paths:
            os.rename(path, path + tag)
            archived.append((path, path + tag))
    except OSError:
        _restore_checkpoint_names(archived)
        raise
    return archived


def _checkpoint_metadata_valid(meta):
    """이어하기에 쓰는 항목들이 저장할 때의 꼴 그대로인지."""
    for name in ("pass1_completed_pages", "pass2_completed_pages", "provisional_style_pages"):
        values = meta.get(name, [] if name == "provisional_style_pages" else None)
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            return False
    if any(name in meta and type(meta[name]) is not bool
           for name in ("pass1_complete", "pass2_complete")):
        return False
    if any(name in meta and not isinstance(meta[name], str) for name in ("input_dir", "output_dir")):
        return False
    if "total_images" in meta and type(meta["total_images"]) is not int:
        return False
    fingerprints = meta.get("page_fingerprints")
    return fingerprints is None or (
        isinstance(fingerprints, dict)
        and all(isinstance(key, str) and isinstance(value, str) for key, value in fingerprints.items())
    )


def _checkpoint_has_progress(meta):
    """한 쪽이라도 끝난 기록이 있는지."""
    return bool(meta and any(meta.get(name) for name in (
        "pass1_completed_pages", "pass2_completed_pages", "pass1_complete", "pass2_complete",
    )))


def _translated(pages) -> bool:
    """번역을 받은 대사가 하나라도 있는지."""
    return any(element.translation_status == TranslationStatus.TRANSLATED for page in pages for element in page.text_elements())


class CheckpointManager:
    """파이프라인 체크포인트 관리자. 중단된 작업을 재개할 수 있도록 메타데이터를 관리합니다."""

    def __init__(self, output_dir: str, input_dir: str):
        self.output_dir = output_dir
        self.input_dir = input_dir
        self.meta_path = os.path.join(output_dir, META_FILENAME)
        self.json_path = os.path.join(output_dir, "translation_data.json")
        self._meta: Optional[dict] = None
        self._inputs = {}  # 이번 실행에서 확인한 원고 그림의 지문 — {쪽 이름: 지문}
        self._before = None  # 새로 번역하기 전의 (기록, {파일: 대사집과 전 대사의 내용}, 번역이 있는 쪽) — undo_new_run
        self._edited = {}  # 대사를 고쳐 이번 실행에서 다시 그릴 쪽 — {이름: 고친 때} (src/edited_pages.py)

    def load_or_create(self, total_images: int, restart: bool = False) -> dict:
        """기존 체크포인트를 로드하거나 새로 생성합니다.

        스키마 버전이 다르면 백업해 두고 새로 시작한다. 읽을 수 없는 기록 옆에 번역이 남아 있으면 그대로 두고
        CheckpointUnreadable을 내며, 처음부터 다시 할 때(restart)만 둘 다 백업하고 새로 시작한다.
        """
        self._edited = edited_pages.read(self.output_dir)  # 대사집보다 먼저 읽는다 — 여기 있는 쪽은 고친 대사로 그리게 된다
        archived = []
        try:
            stream = open(self.meta_path, 'r', encoding='utf-8')
        except FileNotFoundError:
            stream = None
        if stream is not None:
            with stream:
                try:
                    meta = json.load(stream)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    meta = None
            version = meta.get("version") if isinstance(meta, dict) else None
            if type(version) is int and version >= 0 and version != CHECKPOINT_VERSION:
                archived = self._backup_incompatible(version)
            elif type(version) is int and version == CHECKPOINT_VERSION and _checkpoint_metadata_valid(meta):
                self._meta = meta
                self._saved_checkpoint_progress = _checkpoint_has_progress(meta)
                logger.info("기존 체크포인트를 로드했습니다.")
                return self._meta
            else:
                paths = self._active_paths()
                if len(paths) > 1 and not restart:
                    raise CheckpointUnreadable(
                        "저장된 진행 기록을 읽을 수 없어 멈췄습니다. 받아 둔 번역은 그대로 있습니다. "
                        "‘처음부터 다시 번역’을 누르면 지금 파일을 백업해 두고 새로 시작합니다."
                    )
                archived = _archive_checkpoint(paths, ".vunreadable.bak")
                logger.warning("체크포인트 메타를 읽지 못해 백업하고 새로 시작합니다.")

        previous_meta = self._meta
        self._meta = {
            "version": CHECKPOINT_VERSION,
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "total_images": total_images,
            "pass1_completed_pages": [],
            "pass1_complete": False,
            "pass2_completed_pages": [],
            "pass2_complete": False,
        }
        try:
            self._save_meta()
        except OSError:
            self._meta = previous_meta
            _restore_checkpoint_names(archived)
            raise
        self._saved_checkpoint_progress = False
        logger.info("새 체크포인트를 생성했습니다.")
        return self._meta

    def _active_paths(self):
        """백업할 파일들 — 도중에 꺼져도 번역만 새 기록 옆에 남지 않게 번역 파일부터 옮긴다."""
        try:
            os.stat(self.json_path)
        except FileNotFoundError:
            return [self.meta_path]
        return [self.json_path, self.meta_path]

    def _backup_incompatible(self, found_version):
        """버전이 맞지 않는 체크포인트 파일들을 .bak으로 옮겨 수동 복구 여지를 남긴다."""
        suffix = f".v{found_version}.bak" if 0 <= found_version <= 9999 else ".vincompatible.bak"
        archived = _archive_checkpoint(self._active_paths(), suffix)
        logger.warning(
            "체크포인트 버전 불일치 (파일=%s, 현재=%s): 기존 체크포인트를 백업으로 옮기고 새로 시작합니다.",
            found_version, CHECKPOINT_VERSION,
        )
        return archived

    def _save_meta(self):
        """메타데이터를 디스크에 저장합니다. 실행 중에 결과 폴더의 이름이 바뀌었으면 새로 만들지 않고 OSError."""
        tmp_path = self.meta_path + ".tmp"
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)
        replace_file(tmp_path, self.meta_path)  # 웹 화면이 책 상태를 읽는 순간과 겹쳐도 실패하지 않게

    def sync_input_fingerprints(self, image_paths, only=None, keep_changed=False) -> Tuple[List[str], List[str]]:
        """입력 파일 내용 지문을 기록하고, 내용이 달라진 페이지를 체크포인트에서 뺀다. (달라진 쪽, 새로 빠진 쪽) 이름을 돌려준다.

        다른 책을 같은 출력 폴더로 돌리거나 파일을 바꿔 넣으면 이름이 같아도 지문이 달라져
        그 페이지는 처음부터 다시 처리된다. 지문이 없는 예전 체크포인트는 지금 파일을
        그대로 믿고 지문만 기록한다.

        전에 번역했는데 지금 폴더에 그림이 없는 쪽은 끝난 쪽에서만 빼고 번역은 대사집에 남긴다 — 그림이 돌아오면 다시
        번역하지 않고 글자만 쓴다. 저장된 쪽이 폴더에 하나도 없으면 다른 원고로 보고 CheckpointUnreadable.

        only를 주면 그 쪽들만 맞춘다 — 고른 쪽만 다시 쓰거나 다시 번역하는 실행이 다른 쪽의 번역을 빼지 않게. 다른 쪽은 책 전체를
        하는 다음 실행이 맞춘다.

        keep_changed는 저장된 번역으로 글자만 다시 쓰는 실행 — 새로 번역하지 않으므로 달라진 쪽의 번역도 빼지 않고, 그 번역을 만든
        그림의 지문을 그대로 두어(input_changed) 다음 번역이 알아보게 한다.
        """
        saved = {page.source_page for page in self.load_pass1_data()}
        absent = saved - {os.path.basename(path) for path in image_paths}
        if saved and absent == saved:
            raise CheckpointUnreadable(
                "원고에서 전에 번역한 쪽을 하나도 찾지 못해 멈췄습니다. 다른 그림이 들어 있거나 그림 파일 이름이 바뀌지 "
                "않았는지 확인하세요. 받아 둔 번역은 그대로 있습니다. 지금 그림으로 새로 번역하려면 ‘처음부터 다시 번역’을 "
                "누르세요. 전의 번역은 백업해 둡니다."
            )
        absent = sorted(absent.intersection(self._meta["pass1_completed_pages"]))  # 전에 이미 빠진 쪽은 다시 알리지 않는다
        current = {os.path.basename(path): _file_fingerprint(path) for path in image_paths}
        stored = self._meta.get("page_fingerprints") or {}
        self._inputs = current
        changed = sorted(name for name, fingerprint in current.items()
                         if name in stored and stored[name] != fingerprint)
        if only is not None:
            left = set(changed).difference(only)
            changed, absent = [name for name in changed if name in only], []
            current = {name: fingerprint for name, fingerprint in current.items() if name not in left}
        if keep_changed:
            left = saved.intersection(changed)
            changed, current = [], {name: fingerprint for name, fingerprint in current.items() if name not in left}
        if changed or absent:
            self._backup_translations()  # 파일을 다시 저장만 한 경우에도 번역을 되살릴 수 있게
            undone = {*changed, *absent}
            for key in ("pass1_completed_pages", "pass2_completed_pages"):
                self._meta[key] = [name for name in self._meta.get(key, []) if name not in undone]
        if absent:
            logger.warning("원고에서 빠진 %d쪽의 번역은 남겨 둡니다.", len(absent))
        if changed:
            dropped = set(changed)
            with edited_pages.editing():  # 글자만 다시 쓰는 동안에는 다른 쪽의 대사를 고칠 수 있다
                pages = [page for page in self.load_pass1_data() if page.source_page not in dropped]
                save_page_data_json(pages, self.json_path)
            self._meta["pass1_complete"] = False
            self._meta["pass2_complete"] = False
            logger.warning("내용이 바뀐 입력 %d페이지는 처음부터 다시 처리합니다.", len(changed))
        # 앞서 책 기준 일부를 읽지 못한 채 그린 쪽은 다시 판정한다. 번역 기록은 그대로 둔다.
        provisional = self._meta.pop("provisional_style_pages", None) if only is None else None
        if isinstance(provisional, list) and provisional:
            pending = {p for p in provisional if isinstance(p, str)}
            self._meta["pass2_completed_pages"] = [
                p for p in self._meta.get("pass2_completed_pages", []) if p not in pending
            ]
            self._meta["pass2_complete"] = False
        # 지금 폴더에 없는 쪽의 지문도 남긴다 — 다른 그림을 같은 이름으로 다시 넣으면 옛 번역을 쓰지 않게
        self._meta["page_fingerprints"] = {**stored, **current}
        self._meta["input_dir"] = self.input_dir
        self._save_meta()
        return changed, absent

    @property
    def page_fingerprints(self):
        """이번 실행 시작 때 확인한 입력 지문 사본. 판정에서 같은 원고를 두 번 읽지 않는다."""
        return dict(self._inputs)

    def input_changed(self, name: str) -> bool:
        """이 쪽의 원고 그림이 저장된 번역을 만들 때의 그림과 다른지."""
        return name in self._inputs and (self._meta.get("page_fingerprints") or {}).get(name) != self._inputs[name]

    # --- Pass 1 ---

    def mark_pass1_batch_complete(self, page_data_list: List[PageData]):
        """Pass 1 배치 완료를 기록하고 JSON에 증분 저장합니다."""
        new_pages = [pd.source_page for pd in page_data_list]
        self._meta["pass1_completed_pages"].extend(new_pages)
        append_page_data_json(page_data_list, self.json_path)
        replaced_pages.forget(self.output_dir, new_pages)
        self._save_meta()
        logger.info(f"체크포인트 업데이트: Pass 1 {len(self._meta['pass1_completed_pages'])}페이지 완료")

    def save_pass1_retries(self, pages: List[PageData], targets):
        """재개 중 이미 받은 답만 기존 대사집에 병합한다. 쪽 목록과 미응답 항목은 그대로 둔다."""
        received = [element for element in targets if not element.needs_translation]
        if received:
            save_translations(pages, received, self.json_path)

    def load_pass1_data(self) -> List[PageData]:
        """저장된 Pass 1 결과를 JSON에서 로드합니다. 읽을 수 없을 때 끝난 쪽이 없으면 옆으로 옮기고 빈 목록, 있으면 그대로
        두고 CheckpointUnreadable."""
        try:
            return load_page_data_json(self.json_path, strict=True)
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, UnicodeDecodeError, InvalidPageData):
            has_progress = getattr(self, "_saved_checkpoint_progress", False) or _checkpoint_has_progress(self._meta)
            if self._meta is None:
                try:
                    os.stat(self.meta_path)
                except FileNotFoundError:
                    pass
                else:
                    has_progress = True
            if has_progress:
                raise CheckpointUnreadable(
                    "저장된 번역을 읽을 수 없어 멈췄습니다. 파일은 그대로 두었습니다. "
                    "‘처음부터 다시 번역’을 누르면 지금 파일을 백업해 두고 새로 시작합니다."
                ) from None
            _archive_checkpoint([self.json_path], ".corrupt")
            logger.warning("대사집을 읽지 못해 백업으로 옮기고 새로 시작합니다.")
            return []

    def replace_pass1_data(self, page_data_list: List[PageData], complete: bool):
        """이 쪽들을 현재 상태로 대사집에 쓰고 메타데이터를 동기화합니다. 대사집의 다른 쪽(원고 폴더에서 빠진 쪽)은 뒤에 남깁니다."""
        source_pages = [pd.source_page for pd in page_data_list]
        source_names = set(source_pages)
        others = [page for page in self.load_pass1_data() if page.source_page not in source_names]
        save_page_data_json(page_data_list + others, self.json_path)
        self._meta["pass1_completed_pages"] = source_pages
        self._meta["pass1_complete"] = complete
        self._meta["pass2_completed_pages"] = [
            page for page in self._meta.get("pass2_completed_pages", [])
            if page in source_names
        ]
        self._meta["pass2_complete"] = complete and (
            len(self._meta["pass2_completed_pages"]) == len(source_pages)
        )
        self._save_meta()
        logger.info(
            f"체크포인트 동기화: Pass 1 {len(source_pages)}페이지, complete={complete}"
        )

    def replace_pages(self, pages: List[PageData]) -> Dict[str, bool]:
        """이 쪽들만 새 번역으로 바꾸고 {쪽 이름: 전의 번역이 남아 되돌릴 수 있는지}를 돌려준다. 다른 쪽은 지금 대사집에 있는
        그대로 둔다. 새 그림이 나올 때까지는 전의 그림이 그 쪽의 번역본으로 남는다."""
        with edited_pages.editing():
            replaced = replaced_pages.put(self.output_dir, self.json_path, self.load_pass1_data(), pages)
            self._edited = edited_pages.read(self.output_dir)
        done = self._meta["pass1_completed_pages"]
        done.extend(name for name in replaced if name not in done)
        self._meta["page_fingerprints"] = {**(self._meta.get("page_fingerprints") or {}),
                                           **{name: self._inputs[name] for name in replaced if name in self._inputs}}
        self._save_meta()
        logger.info("체크포인트: %d쪽의 번역을 바꿨습니다.", len(replaced))
        return replaced

    def reset_for_new_run(self):
        """새 번역 실행을 위해 체크포인트 상태를 초기화합니다."""
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            pages = load_page_data_json(self.json_path)
            if _translated(pages):
                with open(self.json_path, "rb") as f:
                    files = {self.json_path: f.read()}
                replaced = os.path.join(self.output_dir, replaced_pages.FILENAME)
                with contextlib.suppress(OSError), open(replaced, "rb") as f:
                    files[replaced] = f.read()
                self._before = copy.deepcopy(self._meta), files, {p.source_page for p in pages if _translated([p])}
        self._backup_translations()  # 기록을 비우기 전에 — 백업하지 못하면(디스크가 꽉 찼을 때 등) 아무것도 바꾸지 않고 멈춘다
        self._meta["pass1_completed_pages"] = []
        self._meta["pass1_complete"] = False
        self._meta["pass2_completed_pages"] = []
        self._meta["pass2_complete"] = False
        self._save_meta()
        save_page_data_json([], self.json_path)

        logger.info("체크포인트를 새 실행 상태로 초기화했습니다.")

    def undo_new_run(self) -> bool:
        """새로 번역했지만 번역을 하나도 받지 못하고 끝났으면 기록과 대사집을 그 전으로 되돌린다 — 전의 번역본을 계속 읽을 수 있게.
        되돌렸으면 True."""
        before, self._before = self._before, None
        if before is None or self._meta.get("pass2_complete"):
            return False
        meta, files, spoken = before
        with edited_pages.editing():
            with open(self.json_path, "rb") as f:
                emptied = f.read() != files[self.json_path]  # 비우다가 멈췄으면 대사집은 그대로이고 기록만 비었다
            if emptied:
                if _translated(self.load_pass1_data()):
                    return False
                for path, saved in files.items():
                    with open(path + ".tmp", "wb") as f:
                        f.write(saved)
                    replace_file(path + ".tmp", path)
        redrawn = spoken.intersection(self._meta["pass2_completed_pages"])  # 그사이 대사 없이 새로 쓴 쪽은 다시 쓰게 한다
        self._meta = meta
        if redrawn:
            meta["pass2_completed_pages"] = [name for name in meta["pass2_completed_pages"] if name not in redrawn]
            meta["pass2_complete"] = False
        self._save_meta()
        logger.info("새 번역을 받지 못해 전의 번역본을 그대로 두었습니다.")
        return True

    def _backup_translations(self):
        """새로 번역하기 전에 기존 대사집을 시각이 붙은 사본으로 남긴다 (번역에는 시간·사용량이 든다)."""
        if not os.path.exists(self.json_path) or os.path.getsize(self.json_path) <= 2:
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = os.path.join(self.output_dir, f"translation_data.{stamp}.bak.json")
        shutil.copy2(self.json_path, backup)
        logger.info("기존 대사집을 백업했습니다.")

    # --- Pass 2 ---

    def reset_pass2(self, pages=None):
        """Pass 2(식자)만 초기화 — 번역 데이터는 보존한 채 재식자를 위해. pages를 주면 그 쪽들만."""
        if pages:
            drop = set(pages)
            self._meta["pass2_completed_pages"] = [
                page for page in self._meta.get("pass2_completed_pages", []) if page not in drop
            ]
        else:
            self._meta["pass2_completed_pages"] = []
        self._meta["pass2_complete"] = False
        self._save_meta()
        logger.info("체크포인트: Pass 2 초기화%s (번역 데이터는 보존)", f" — {len(pages)}쪽" if pages else "")

    def redraw_pages(self, pages):
        """이 쪽들만 다시 그리게 한다. 대사를 고친 쪽은 이미 다시 그릴 쪽이라 완료 기록을 두어, 새 그림이 나올 때까지 전의
        그림을 그 쪽의 번역본으로 보인다."""
        rest = set(pages) - set(self._edited)
        if rest:  # 빈 집합을 넘기면 모든 쪽이 지워진다
            self.reset_pass2(rest)

    def _pass2_written(self, name) -> bool:
        """식자 완료로 적혀 있고 결과 그림도 결과 폴더에 있는지 — 결과를 지운 쪽과 그 뒤 대사를 고친 쪽은 다시 만든다."""
        return (name not in self._edited
                and name in self._meta.get("pass2_completed_pages", [])
                and os.path.exists(os.path.join(self.output_dir, name)))

    def is_pass2_done(self, names) -> bool:
        """이 쪽들이 모두 식자까지 끝났는지."""
        return all(self._pass2_written(name) for name in names)

    def get_pass2_remaining_pages(self, all_page_data: List[PageData]) -> List[PageData]:
        """Pass 2에서 아직 결과가 없는 페이지 — 완료로 적혀 있어도 결과 그림이 없으면 다시 만든다."""
        remaining = [pd for pd in all_page_data if not self._pass2_written(pd.source_page)]
        skipped = len(all_page_data) - len(remaining)
        if skipped > 0:
            logger.info(f"Pass 2: {skipped}페이지 스킵 (체크포인트), {len(remaining)}페이지 처리 예정")
        return remaining

    def defer_style_pages(self, pages):
        """부분 판정으로 그린 결과는 이번 실행에서만 쓴다. 완료 기록보다 먼저 남겨 중단에도 보존한다."""
        pending = set(self._meta.get("provisional_style_pages", []))
        pending.update(pages)
        if pending:
            self._meta["provisional_style_pages"] = sorted(pending)
            self._meta["pass2_complete"] = False
            self._save_meta()

    def mark_pass2_page_complete(self, source_page: str):
        if source_page not in self._meta["pass2_completed_pages"]:  # 결과를 지워 다시 만든 쪽은 이미 적혀 있다
            self._meta["pass2_completed_pages"].append(source_page)
        self._save_meta()
        edited_at = self._edited.pop(source_page, None)
        if edited_at is not None:
            edited_pages.clear(self.output_dir, source_page, edited_at)

    def mark_complete(self):
        if self._meta.get("provisional_style_pages"):
            return
        self._meta["pass2_complete"] = True
        self._save_meta()
        logger.info("체크포인트: 전체 파이프라인 완료")
