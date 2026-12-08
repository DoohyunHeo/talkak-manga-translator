"""굵은 대사 글꼴과 중간 굵기 대사 글꼴 — 화면에서 고른 글꼴(config.BOLD_FONT_CHOICE·MIDDLE_FONT_CHOICE, chosen_bold·
chosen_middle), 고르지 않았으면 평범한 대사 글꼴의 같은 가족 글꼴(bold_partner·middle_partner).

어느 대사를 굵게 쓸지는 책 기준으로 코드가 정한다(src/font_relative.py) — 여기서는 그 대사를 그릴 글꼴만 정한다.
config의 normalize_settings가 설정을 읽거나 바꿀 때마다 FONT_MAP["shouting"]·FONT_MAP["semibold"]를 다시 정한다.

- 가족 이름은 이름표 16(없으면 1)의 모든 언어 이름, 굵기는 OS/2 usWeightClass(가변 글꼴은 굵기 축 기본값)로 본다.
  기울임·폭이 같은 글꼴만 같은 가족으로 친다.
- 굵은 대사 목표 굵기 = max(600, 보통 굵기 + 200)에 가장 가까운, 보통보다 굵은 파일 (거리가 같으면 더 굵은 쪽).
- 중간 굵기 대사 목표 굵기 = 보통 굵기에서 굵은 대사 굵기로 가는 길의 MIDDLE_SHARE 지점에 가장 가까운, 둘 사이 굵기의 파일.
- 가변 글꼴은 목표 굵기의 고정 글꼴을 임시 폴더에 만들고, 같은 원본 파일·굵기이면 재사용한다.
- 같은 가족에 맞는 파일이 없으면 보통 글꼴 그대로 — 합성 굵게(embolden)로 그린다 (굵기는 font_strokes의
  bold_embolden_amount·middle_embolden_amount).
"""
import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

FONT_EXTENSIONS = (".ttf", ".otf", ".ttc")
# 굵은 대사 목표는 보통 굵기에 _BOLD_STEP을 더한 값과 _BOLD_WEIGHT 중 큰 값이다.
# 합성 굵기는 BOLD_EMBOLDEN을 따르고, 자동이면 font_strokes.needs_synthetic_bold가 정한다.
_BOLD_WEIGHT = 600     # 굵은 대사 목표 굵기의 하한
_BOLD_STEP = 200       # 보통 굵기에 더할 목표 굵기 차이
_INSTANCE_DIR = os.path.join(tempfile.gettempdir(), "talkak_fonts")
_FACES = {}            # (절대 경로, 크기, 수정 시각) → _Face 또는 None (못 읽는 글꼴)


@dataclass(frozen=True)
class BoldFont:
    path: str        # 굵은 대사를 그릴 글꼴 파일 (합성이면 보통 글꼴 그대로, 가변 글꼴이면 만든 고정 글꼴)
    source: str      # 글꼴 폴더에 있는 원래 파일 (화면에 보일 이름)
    weight: int      # 굵기 (합성이면 보통 글꼴의 굵기)
    synthetic: bool  # 같은 가족 굵은 파일이 없어 보통 글꼴을 합성 굵게로 그린다


@dataclass(frozen=True)
class _Face:
    families: frozenset
    weight: int
    italic: bool
    width: int
    axis: Optional[Tuple[float, float]]  # 굵기 축 (최소, 최대) — 가변 글꼴만


def _read_face(path: str) -> Optional[_Face]:
    from fontTools.ttLib import TTFont
    try:
        with TTFont(path, lazy=True, fontNumber=0) as font:
            def family(name_id):
                names = set()
                for record in font["name"].names:
                    if record.nameID == name_id:
                        try:
                            names.add("".join(record.toUnicode().split()).casefold())
                        except UnicodeDecodeError:
                            continue
                return {name for name in names if name}

            families = family(16) or family(1)
            os2 = font["OS/2"] if "OS/2" in font else None
            axis = default = None
            if "fvar" in font:
                for a in font["fvar"].axes:
                    if a.axisTag == "wght":
                        axis, default = (a.minValue, a.maxValue), a.defaultValue
            weight = int(default if default is not None else (os2.usWeightClass if os2 else 400))
            italic = bool((os2.fsSelection & 1) if os2 else 0) or bool(font["head"].macStyle & 2)
            width = int(os2.usWidthClass) if os2 else 5
    except Exception as exc:  # noqa: BLE001 — 못 읽는 글꼴은 후보에서 뺀다
        logger.debug("글꼴 이름표를 읽지 못함 %s: %s", path, exc)
        return None
    return _Face(frozenset(families), weight, italic, width, axis) if families else None


def _face(path: str) -> Optional[_Face]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns)
    if key not in _FACES:
        _FACES[key] = _read_face(path)
    return _FACES[key]


def _candidates(regular_path: str, font_dir: str):
    folders = [font_dir, os.path.dirname(regular_path)]
    seen = set()
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            key = os.path.normcase(os.path.abspath(path))
            if name.lower().endswith(FONT_EXTENSIONS) and key not in seen and os.path.isfile(path):
                seen.add(key)
                yield path


def _static_instance(path: str, weight: int) -> Optional[str]:
    """가변 글꼴의 한 굵기를 고정 글꼴 파일로 (임시 폴더에 한 번 만들어 둔다). 못 만들면 None."""
    stat = os.stat(path)
    digest = hashlib.sha1(f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:10]
    stem, ext = os.path.splitext(os.path.basename(path))
    out = os.path.join(_INSTANCE_DIR, f"{stem}-wght{weight}-{digest}{ext}")
    if os.path.exists(out):
        return out
    tmp = f"{out}.{os.getpid()}.tmp"
    try:
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer
        logger.info("가변 글꼴 %s의 굵기 %d 글꼴을 만드는 중 (처음 한 번)", os.path.basename(path), weight)
        os.makedirs(_INSTANCE_DIR, exist_ok=True)
        with TTFont(path) as font:
            instancer.instantiateVariableFont(font, {"wght": weight}, inplace=True)
            font.save(tmp)
        os.replace(tmp, out)
        return out
    except Exception as exc:  # noqa: BLE001 — 못 만들면 합성 굵게로 그린다
        logger.warning("가변 글꼴 %s의 굵기 %d 글꼴을 만들지 못해 합성 굵게로 그립니다: %s", path, weight, exc)
        if os.path.exists(tmp):
            os.remove(tmp)
        return None


def _bold_target(regular_path: str) -> int:
    """굵은 대사 목표 굵기 — 평범한 대사 글꼴보다 _BOLD_STEP 굵게, _BOLD_WEIGHT 이상."""
    regular = _face(regular_path) if regular_path else None
    return max(_BOLD_WEIGHT, (regular.weight if regular else 400) + _BOLD_STEP)


def chosen_bold(path: str, regular_path: str) -> BoldFont:
    """화면에서 고른 굵은 대사 글꼴 — 가변 글꼴이면 목표 굵기(_bold_target)의 고정 글꼴로, 그 밖에는 그 파일 그대로.
    합성 굵기를 자동으로 두면, 고른 파일이 평범한 대사 글꼴보다 충분히 굵지 않을 때 그릴 때 합성 굵게를 더한다
    (font_strokes.needs_synthetic_bold)."""
    face = _face(path)
    if face is None:
        return BoldFont(path, path, 400, False)
    if face.axis:
        weight = int(min(max(_bold_target(regular_path), face.axis[0]), face.axis[1]))
        instance = _static_instance(path, weight)
        if instance is not None:
            return BoldFont(instance, path, weight, False)
    return BoldFont(path, path, face.weight, False)


def standard_bold(regular_path: str) -> BoldFont:
    """굵은 대사도 평범한 대사 글꼴 파일로 — 두께는 합성 굵게로만 키운다 (설정 '평범한 대사 글꼴로 두께만 키우기')."""
    regular = _face(regular_path) if regular_path else None
    return BoldFont(regular_path, regular_path, regular.weight if regular else 400, True)


def bold_partner(regular_path: str, font_dir: str) -> BoldFont:
    """평범한 대사 글꼴(regular_path)의 같은 가족 굵은 글꼴을 글꼴 폴더(와 그 글꼴이 있는 폴더)에서 고른다."""
    regular = _face(regular_path) if regular_path else None
    if regular is None:
        return BoldFont(regular_path, regular_path, 400, True)
    target = _bold_target(regular_path)
    best = None
    for path in _candidates(regular_path, font_dir):
        face = _face(path)
        if (face is None or not (face.families & regular.families)
                or face.italic != regular.italic or face.width != regular.width):
            continue
        weight = int(min(max(target, face.axis[0]), face.axis[1])) if face.axis else face.weight
        if weight <= regular.weight:
            continue
        # 목표에 가까운 것 → 더 굵은 것 → 고정 글꼴(만들 필요 없음) → 파일 이름 순
        rank = (abs(weight - target), -weight, face.axis is not None, os.path.basename(path).casefold())
        if best is None or rank < best[0]:
            best = (rank, path, weight, face.axis is not None)
    if best is None:
        return BoldFont(regular_path, regular_path, regular.weight, True)
    _, path, weight, variable = best
    if variable:
        instance = _static_instance(path, weight)
        if instance is None:
            return BoldFont(regular_path, regular_path, regular.weight, True)
        return BoldFont(instance, path, weight, False)
    return BoldFont(path, path, weight, False)


# 중간 굵기 대사는 평범한 대사에서 굵은 대사로 가는 굵기의 이 지점으로 쓴다 (0 = 평범한 대사, 1 = 굵은 대사). 가운데(0.5)로
# 쓰면 평범한 대사 글꼴이 가늘 때 보통 굵기 글씨처럼 읽혀, 원문에서 눈에 띄게 굵은 줄의 강조가 드러나지 않는다
MIDDLE_SHARE = 0.75


def _middle_target(regular_path: str, bold: Optional[BoldFont]) -> int:
    """중간 굵기 대사 목표 굵기 — 평범한 대사 글꼴에서 굵은 대사 글꼴로 가는 길의 MIDDLE_SHARE 지점 (굵은 쪽 굵기를 모르면
    _BOLD_STEP을 그 길로 본다)."""
    regular = _face(regular_path) if regular_path else None
    weight = regular.weight if regular else 400
    span = bold.weight - weight if bold is not None and not bold.synthetic and bold.weight > weight else _BOLD_STEP
    return weight + int(round(MIDDLE_SHARE * span))


def chosen_middle(path: str, regular_path: str, bold: Optional[BoldFont]) -> BoldFont:
    """화면에서 고른 중간 굵기 대사 글꼴 — 가변 글꼴이면 목표 굵기(_middle_target)의 고정 글꼴로, 그 밖에는 그 파일 그대로."""
    face = _face(path)
    if face is None:
        return BoldFont(path, path, 400, False)
    if face.axis:
        weight = int(min(max(_middle_target(regular_path, bold), face.axis[0]), face.axis[1]))
        instance = _static_instance(path, weight)
        if instance is not None:
            return BoldFont(instance, path, weight, False)
    return BoldFont(path, path, face.weight, False)


def middle_partner(regular_path: str, bold: Optional[BoldFont], font_dir: str) -> BoldFont:
    """평범한 대사 글꼴(regular_path)과 굵은 대사 글꼴(bold) 사이 굵기의 같은 가족 글꼴을 글꼴 폴더(와 그 글꼴이 있는
    폴더)에서 고른다. 없으면 평범한 대사 글꼴 그대로 (synthetic=True — 합성 굵게로 그린다)."""
    regular = _face(regular_path) if regular_path else None
    weight = regular.weight if regular else 400
    plain = BoldFont(regular_path, regular_path, weight, True)
    if regular is None or bold is None or bold.synthetic or bold.weight <= weight:
        return plain
    target = _middle_target(regular_path, bold)
    best = None
    for path in _candidates(regular_path, font_dir):
        face = _face(path)
        if (face is None or not (face.families & regular.families)
                or face.italic != regular.italic or face.width != regular.width):
            continue
        between = int(min(max(target, face.axis[0]), face.axis[1])) if face.axis else face.weight
        if not weight < between < bold.weight:
            continue
        # 목표에 가까운 것 → 고정 글꼴(만들 필요 없음) → 파일 이름 순
        rank = (abs(between - target), face.axis is not None, os.path.basename(path).casefold())
        if best is None or rank < best[0]:
            best = (rank, path, between, face.axis is not None)
    if best is None:
        return plain
    _, path, between, variable = best
    if variable:
        instance = _static_instance(path, between)
        return plain if instance is None else BoldFont(instance, path, between, False)
    return BoldFont(path, path, between, False)
