import hashlib
import io
import json
import os
import re
import tempfile
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.page_source import page_image_names, read_page


def replace_file(src: str, dst: str, attempts: int = 20, wait_sec: float = 0.05):
    """os.replace와 같지만, Windows에서 누가 dst를 잠깐 열어 두고 있으면(웹 화면이 상태를 읽는 중,
    백신 검사 등) 조금 기다렸다 다시 해 본다. 끝내 안 되면 마지막 오류를 그대로 낸다."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(wait_sec)


def load_torchscript(path: str, device):
    """TorchScript로 굳힌 모델을 읽는다. torch는 경로를 받으면 한글이 든 폴더(한글 Windows 계정의 사용자 폴더 등)의
    파일을 열지 못하므로, 파일은 여기서 열고 내용만 넘긴다."""
    import torch
    with open(path, "rb") as f:
        return torch.jit.load(f, map_location=device).eval()


def read_json_patiently(path: str, attempts: int = 20, wait_sec: float = 0.05):
    """JSON 파일을 읽는다 — 없으면 None. 다른 프로그램이 잠깐 잡고 있으면 기다렸다 다시 읽고, 끝내 못 읽으면 OSError,
    내용이 깨졌으면 ValueError를 그대로 낸다."""
    for attempt in range(attempts):
        try:
            with open(path, encoding="utf-8-sig") as f:  # 메모장 등으로 고쳐 저장하면 맨 앞에 BOM이 붙기도 한다
                return json.load(f)
        except FileNotFoundError:
            return None
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(wait_sec)


def set_aside_broken(path: str):
    """내용이 깨진 파일을 지우지 않고 옆에 옮겨 둔다."""
    replace_file(path, f"{path}.{time.strftime('%Y%m%d-%H%M%S')}.corrupt")


def read_json_to_rewrite(path: str):
    """고쳐서 다시 쓸 JSON 파일을 읽는다 — 없으면 None. 끝내 못 읽으면 OSError를 그대로 낸다 (빈 내용으로 여기고
    저장하면 있던 내용이 모두 사라진다). 깨진 파일은 옆에 옮겨 두고 None."""
    try:
        return read_json_patiently(path)
    except ValueError:
        set_aside_broken(path)
        return None


_DIGIT_RUNS = re.compile(r"(\d+)")


def natural_key(name: str):
    """이름 속 숫자를 수로 견주는 정렬 열쇠 — '2'가 '10'보다 앞에 온다. 숫자 앞의 0이나 대소문자만 다른 이름은
    이름 그대로 견줘 순서가 늘 같다."""
    parts = _DIGIT_RUNS.split(name)
    return [int(part) if index % 2 else part.lower() for index, part in enumerate(parts)], name


def nfkc_without_whitespace(value):
    """호환 문자를 정규화한 뒤 모든 공백을 없앤 비교용 문자열."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value or ""))


def list_page_images(folder):
    """원고(폴더나 압축 파일)에서 쪽으로 칠 그림 파일의 경로를 이름의 숫자 순으로 — 원고가 없거나 쓸 수 없는 압축 파일이면
    빈 목록. 있는 폴더를 열 수 없으면 OSError."""
    try:
        names = page_image_names(folder) if folder else []
    except OSError:
        if os.path.isdir(folder):
            raise
        return []
    return [os.path.join(folder, name) for name in sorted(names, key=natural_key)]


_JPEG_START, _JPEG_END = b"\xff\xd8", b"\xff\xd9"


def _on_white_paper(image_bgr, data):
    """투명한 곳이 있는 그림(PNG·WebP)을 흰 종이에 놓은 모습으로 바꾼다 — 투명도를 버리고 읽으면 투명한 곳에 숨은 색(흔히
    검정)이 드러나 흰 종이가 까맣게 된다. 투명한 곳이 없으면 받은 그림을 그대로 돌려준다."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
                return image_bgr
            layer = ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):  # 촬영 정보(EXIF)가 깨지면 SyntaxError
        return image_bgr
    if layer.getextrema()[3][0] == 255:
        return image_bgr
    paper = Image.new("RGBA", layer.size, "white")
    paper.alpha_composite(layer)
    return cv2.cvtColor(np.asarray(paper.convert("RGB")), cv2.COLOR_RGB2BGR)


def decode_image_bgr(data):
    """그림 파일의 내용(uint8 배열)을 BGR 그림으로 — 읽을 수 없으면 None. 받다가 끝이 잘린 JPEG는 받은 데까지 읽는다."""
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None and data[:2].tobytes() == _JPEG_START:
            image = cv2.imdecode(np.append(data, np.frombuffer(_JPEG_END, np.uint8)), cv2.IMREAD_COLOR)
    except cv2.error:  # 크기가 터무니없이 크게 적힌 그림
        return None
    return None if image is None else _on_white_paper(image, data)


def read_image_bgr(path, *, expected_sha1=None):
    """cv2.imread와 같지만 한글·일본어 등이 든 경로와 압축 파일에 든 쪽도 읽는다 (실패하면 None)."""
    try:
        data = np.frombuffer(read_page(path), dtype=np.uint8)
    except OSError:
        return None
    # 비교하는 바이트와 실제 디코딩하는 바이트는 같아야 한다. 파일을 두 번 열지 않는다.
    if expected_sha1 and hashlib.sha1(data).hexdigest() != expected_sha1:
        return None
    return decode_image_bgr(data)


def write_image_bgr(path, image_bgr, params=()) -> bool:
    """cv2.imwrite와 같지만 비ASCII 경로도 쓰고, 성공 여부를 돌려준다."""
    ok, buffer = cv2.imencode(os.path.splitext(path)[1] or ".png", image_bgr, list(params))
    if not ok:
        return False
    temp_path = None
    try:
        target = os.path.abspath(os.fsdecode(path))
        with tempfile.NamedTemporaryFile(mode="wb", dir=os.path.dirname(target),
                                         prefix=".image-", suffix=".tmp", delete=False) as temp:
            temp_path = temp.name
            if temp.write(memoryview(buffer).cast("B")) != buffer.nbytes:
                return False
        replace_file(temp_path, target)
        temp_path = None
    except OSError:
        return False
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
    return True


class Letterbox:
    """글씨체 모델 입력 크기에 맞게 줄이고 남는 곳을 회색으로 채워 가운데에 놓는다.
    작은 조각은 max_scale배까지만 키운다 (1이면 키우지 않는다)."""
    def __init__(self, new_shape=(256, 256), color=(128, 128, 128), max_scale=1.0):
        self.new_shape = new_shape
        self.color = color
        self.max_scale = max_scale

    def __call__(self, img):
        shape = img.size
        r = min(self.new_shape[0] / shape[0], self.new_shape[1] / shape[1])
        r = min(r, self.max_scale)
        new_unpad = (int(round(shape[0] * r)), int(round(shape[1] * r)))
        dw, dh = (self.new_shape[0] - new_unpad[0]) // 2, (self.new_shape[1] - new_unpad[1]) // 2
        if r > 1.0:
            img = Image.fromarray(cv2.resize(np.asarray(img), new_unpad, interpolation=cv2.INTER_CUBIC))
        elif shape != new_unpad:
            img = img.resize(new_unpad, Image.Resampling.LANCZOS)
        new_image = Image.new("RGB", self.new_shape, self.color)
        new_image.paste(img, (dw, dh))
        return new_image


def calculate_iou(box_a, box_b):
    """두 바운딩 박스(x1, y1, x2, y2)의 IoU를 계산합니다."""
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    denominator = float(box_a_area + box_b_area - inter_area)
    if denominator == 0:
        return 0.0

    iou = inter_area / denominator
    return iou


def merge_boxes(boxes):
    """여러 바운딩 박스를 모두 포함하는 가장 작은 단일 박스를 반환합니다."""
    min_x = min(box[0] for box in boxes)
    min_y = min(box[1] for box in boxes)
    max_x = max(box[2] for box in boxes)
    max_y = max(box[3] for box in boxes)
    return np.array([min_x, min_y, max_x, max_y])


def rects_intersect(rect1, rect2):
    """두 사각형(x1, y1, x2, y2)이 겹치는지 확인하는 함수"""
    return not (rect1[2] < rect2[0] or rect1[0] > rect2[2] or rect1[3] < rect2[1] or rect1[1] > rect2[3])


def is_box_inside(inner_box, outer_box):
    """두 바운딩 박스(x1, y1, x2, y2)에 대해 inner_box가 outer_box 내부에 완전히 포함되는지 확인합니다."""
    return inner_box[0] >= outer_box[0] and \
           inner_box[1] >= outer_box[1] and \
           inner_box[2] <= outer_box[2] and \
           inner_box[3] <= outer_box[3]
