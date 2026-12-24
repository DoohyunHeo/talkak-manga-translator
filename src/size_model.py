"""원문 글자 칸 크기(em)·획 굵기 모델 — 글자 상자 조각을 보고 원문 글자 한 칸의 크기(px)와 획 굵기를 잰다.

조각을 회색으로 바꿔 가로세로 비를 지키며 SIZE×SIZE 흰 바탕 가운데에 꽉 차게 넣고, 모델이 내는 '넣은 그림 좌표의 글자 칸
크기의 로그'를 넣은 배율로 나눠 원래 픽셀로 돌린다. 굵기는 '획 두께 ÷ 글자 칸'의 로그 — 넣은 배율과 상관없는 값이라
그대로 쓴다. 바탕은 convnext_tiny(features_only)의 마지막 특징 평균, 머리는 크기·굵기 값 하나씩.
"""
import logging
import os

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

from src import config

logger = logging.getLogger(__name__)

SIZE = 320
BACKBONE = "convnext_tiny.dinov3_lvd1689m"
BATCH = 32
# 글자 칸 크기 ÷ 이 값 = 1단계 글자 크기(font_size) 눈금 (잉크 높이 × 1.18로 재던 크기와 같은 눈금)
EM_PER_FONT_SIZE = 0.953
_MIN_CROP_PX = 4


def _size_model_batch():
    return config.scaled_model_batch(BATCH)


class _SizeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model(BACKBONE, pretrained=False, features_only=True)
        channels = self.model.feature_info.channels()[-1]
        self.head = nn.Linear(channels, 1)
        self.head_w = nn.Linear(channels, 1)

    def forward(self, x):
        pooled = self.model(x)[-1].mean(dim=(2, 3))
        return self.head(pooled).squeeze(1), self.head_w(pooled).squeeze(1)


# 회색 화소의 모든 가능한 값에 기존 실수 변환을 같은 순서로 적용한다.
_NORMALIZED = ((np.arange(256, dtype=np.float32) / 255.0) - 0.5) / 0.25


def _letterbox(crop, canvas):
    """흰 바탕에 회색 조각을 넣고 배율을 돌려준다."""
    gray = crop.convert("L")
    w, h = gray.size
    scale = SIZE / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    x, y = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[y:y + nh, x:x + nw] = np.asarray(gray.resize((nw, nh), Image.BILINEAR))
    return scale


def _checkpoint_key(path):
    stat = os.stat(path)
    return os.path.abspath(path), stat.st_mtime_ns, stat.st_size


class SizeModel:
    def __init__(self, path, device):
        self._checkpoint = _checkpoint_key(path)
        self.device = device
        self.half = str(device).startswith("cuda")
        net = _SizeNet()
        net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
        net = net.to(device).eval()
        self.net = net.half() if self.half else net

    def matches(self, path, device):
        """같은 장치·정밀도와 같은 체크포인트를 사용하는 경우에만 재사용한다."""
        try:
            return (str(self.device) == str(device) and self.half == str(device).startswith("cuda")
                    and self._checkpoint == _checkpoint_key(path))
        except (OSError, TypeError):
            return False

    def measure(self, crops):
        """조각마다 (원문 글자 칸 크기 px, 획 두께 ÷ 글자 칸). 너무 작은 조각은 (None, None)."""
        out = [(None, None)] * len(crops)
        todo = [i for i, c in enumerate(crops) if c is not None and min(c.size) >= _MIN_CROP_PX]
        BATCH = _size_model_batch() if todo else 1
        if not todo:
            return out
        table = torch.from_numpy(_NORMALIZED).to(self.device)
        if self.half:
            table = table.half()
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            # 한 묶음의 바탕을 한 번만 만들고 장치로는 화소당 한 바이트만 보낸다.
            pixels = np.full((len(chunk), SIZE, SIZE), 255, dtype=np.uint8)
            scales = [_letterbox(crops[i], pixels[j]) for j, i in enumerate(chunk)]
            indices = torch.from_numpy(pixels).to(self.device).int().flatten()
            x = table.index_select(0, indices).view(-1, 1, SIZE, SIZE).repeat(1, 3, 1, 1)
            del indices
            with torch.inference_mode():
                size_logs, weight_logs = self.net(x)
            for i, value, weight, scale in zip(chunk, size_logs.float().cpu().numpy(), weight_logs.float().cpu().numpy(), scales):
                out[i] = (float(np.exp(value)) / scale, float(np.exp(weight)))
        return out


def load_size_model():
    """글자 칸 크기·굵기 모델 — 파일이 없거나 읽지 못하면 이유를 담아 멈춘다 (글자 크기·굵기를 이 모델만으로 잰다)."""
    path = config.FONT_SIZE_MODEL_PATH
    if not path or not os.path.exists(path):
        raise RuntimeError(f"글자 크기·굵기 모델 파일이 없습니다: {path} — 프로그램을 다시 시작하면 내려받습니다")
    try:
        model = SizeModel(path, config.DEVICE)
    except Exception as e:  # noqa: BLE001 — 깨진 파일은 원인을 붙여 알린다
        raise RuntimeError(f"글자 크기·굵기 모델을 읽지 못했습니다: {path} ({e}) — 파일을 지우고 다시 시작하면 다시 내려받습니다") from e
    logger.info("글자 크기 모델 로드 완료: %s", path)
    return model


def load_weight_model():
    """대사 굵기 모델 — 그물은 크기·굵기 모델과 같고, 같은 대사 조각의 두 쪽이 같은 굵기를 내도록 다듬은 것이다 (굵기만 쓴다).
    파일이 없거나 읽지 못하면 이유를 담아 멈춘다."""
    path = config.FONT_WEIGHT_MODEL_PATH
    if not path or not os.path.exists(path):
        raise RuntimeError(f"대사 굵기 모델 파일이 없습니다: {path} — 프로그램을 다시 시작하면 내려받습니다")
    try:
        model = SizeModel(path, config.DEVICE)
    except Exception as e:  # noqa: BLE001 — 깨진 파일은 원인을 붙여 알린다
        raise RuntimeError(f"대사 굵기 모델을 읽지 못했습니다: {path} ({e}) — 파일을 지우고 다시 시작하면 다시 내려받습니다") from e
    logger.info("대사 굵기 모델 로드 완료: %s", path)
    return model
