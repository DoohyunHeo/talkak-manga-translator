"""글씨 모양 모델 — 구조, 체크포인트 읽기, 분류 번호를 글씨 모양 이름으로 바꾸기."""
import logging
import os
from contextlib import nullcontext
from threading import Lock
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from src import config
from src.utils import Letterbox

logger = logging.getLogger(__name__)


class TimmSpatialBackbone(nn.Module):
    """CNN의 features_only 출력과 토큰 모델의 forward_features 출력을 공간 특징 맵으로 맞춘다.

    체크포인트의 backbone.model.* 키를 읽도록 학습 때와 같은 모듈 구조를 유지한다.
    """

    def __init__(self, backbone_name: str):
        super().__init__()
        self.backbone_name = backbone_name
        self.uses_features_only = False

        if self._prefer_token_adapter(backbone_name):
            self.model = self._create_token_backbone(backbone_name)
            self.out_channels = int(getattr(self.model, 'num_features'))
        else:
            try:
                self.model = timm.create_model(backbone_name, pretrained=False, features_only=True)
                self.out_channels = int(self.model.feature_info.channels()[-1])
                self.uses_features_only = True
            except RuntimeError:
                raise  # RuntimeError는 그대로 전달하고, 다른 예외일 때만 토큰 모델로 다시 만든다.
            except Exception:
                self.model = self._create_token_backbone(backbone_name)
                self.out_channels = int(getattr(self.model, 'num_features'))

    @staticmethod
    def _prefer_token_adapter(backbone_name: str) -> bool:
        lowered = backbone_name.lower()
        token_markers = ('dinov2', 'eva02', 'siglip', 'beit', 'deit', 'vit_', 'naflexvit')
        return any(marker in lowered for marker in token_markers)

    @staticmethod
    def _create_token_backbone(backbone_name: str):
        return timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            global_pool='',
            dynamic_img_size=True,
        )

    def _infer_token_grid(self, token_count: int, input_hw: Tuple[int, int]) -> Tuple[int, int] | None:
        patch_embed = getattr(self.model, 'patch_embed', None)
        if patch_embed is not None:
            grid_size = getattr(patch_embed, 'grid_size', None)
            if isinstance(grid_size, tuple) and len(grid_size) == 2 and grid_size[0] * grid_size[1] == token_count:
                return int(grid_size[0]), int(grid_size[1])

            patch_size = getattr(patch_embed, 'patch_size', None)
            if isinstance(patch_size, tuple) and len(patch_size) == 2:
                grid_h = max(1, input_hw[0] // patch_size[0])
                grid_w = max(1, input_hw[1] // patch_size[1])
                if grid_h * grid_w == token_count:
                    return grid_h, grid_w
            elif isinstance(patch_size, int) and patch_size > 0:
                grid_h = max(1, input_hw[0] // patch_size)
                grid_w = max(1, input_hw[1] // patch_size)
                if grid_h * grid_w == token_count:
                    return grid_h, grid_w

        side = int(round(token_count ** 0.5))
        if side * side == token_count:
            return side, side
        return None

    def _to_spatial_map(self, feats, input_hw: Tuple[int, int]) -> torch.Tensor:
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]

        if feats.dim() == 4:
            if feats.shape[1] == self.out_channels:
                return feats
            if feats.shape[-1] == self.out_channels:
                return feats.permute(0, 3, 1, 2).contiguous()

        if feats.dim() == 3:
            num_prefix_tokens = int(getattr(self.model, 'num_prefix_tokens', 0) or 0)
            if num_prefix_tokens > 0 and feats.shape[1] > num_prefix_tokens:
                feats = feats[:, num_prefix_tokens:, :]

            batch_size, token_count, channels = feats.shape
            if channels != self.out_channels:
                raise ValueError(
                    f"Unexpected token feature shape for {self.backbone_name}: {tuple(feats.shape)} "
                    f"(expected channel dim {self.out_channels})"
                )

            grid = self._infer_token_grid(token_count, input_hw)
            if grid is None:
                pooled = feats.mean(dim=1)
                return pooled.unsqueeze(-1).unsqueeze(-1)

            grid_h, grid_w = grid
            return feats.transpose(1, 2).reshape(batch_size, channels, grid_h, grid_w).contiguous()

        if feats.dim() == 2:
            return feats.unsqueeze(-1).unsqueeze(-1)

        raise ValueError(f"Unsupported feature shape from {self.backbone_name}: {tuple(feats.shape)}")

    def forward(self, x, stages=False):
        """마지막 특징 맵. stages=True면 단계별 특징 맵 목록도 함께 준다."""
        if self.uses_features_only:
            feats = self.model(x)
        else:
            feats = self.model.forward_features(x)
        last = self._to_spatial_map(feats, x.shape[-2:])
        return (last, feats) if stages else last


class _InkBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.near = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = nn.GroupNorm(1, width)
        self.up = nn.Conv2d(width, 3 * width, 1)
        self.down = nn.Conv2d(3 * width, width, 1)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(self.near(x)))))


class InkBranch(nn.Module):
    """글자 속을 채운 색을 검정 · 흰색 · 유채색으로 가른다. 몸통의 앞 세 단계 특징을 한 크기로 모으고, 글자가 있는 자리에
    무게를 두어 읽는다. 몸통과 글씨체 머리는 건드리지 않으므로 글씨체 답은 가지가 없을 때와 같다."""

    def __init__(self, width=128, depth=3, stage_channels=(96, 192, 384)):
        super().__init__()
        self.take = nn.ModuleList(nn.Conv2d(channels, width, 1) for channels in stage_channels)
        self.blocks = nn.Sequential(*(_InkBlock(width) for _ in range(depth)))
        self.where = nn.Conv2d(width, 1, 1)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 3)

    def forward(self, stages):
        size = stages[0].shape[-2:]
        x = sum(F.interpolate(take(stage), size=size, mode="nearest") for take, stage in zip(self.take, stages))
        x = self.blocks(x)
        weight = self.where(x).flatten(2).softmax(-1)
        return self.out(self.norm((x.flatten(2) * weight).sum(-1)))


class FontClassifierModel(nn.Module):
    def __init__(
        self,
        num_classes,
        style_mapping=None,
        backbone_name='convnextv2_tiny.fcmae_ft_in1k',
        dropout=0.4,
        ink=0,
    ):
        super(FontClassifierModel, self).__init__()
        self.backbone = TimmSpatialBackbone(backbone_name)
        last_ch = self.backbone.out_channels
        self.pool_avg = nn.AdaptiveAvgPool2d((1, 1))
        self.neck = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(last_ch, 512),
            nn.ReLU(inplace=True),
        )
        self.head_style = nn.Linear(512, num_classes)
        self.ink = nn.ModuleList(InkBranch() for _ in range(ink))
        self.style_mapping = style_mapping

    def forward(self, x):
        feats, stages = self.backbone(x, stages=True)
        pooled_avg = torch.flatten(self.pool_avg(feats), 1)
        answer = {"style": self.head_style(self.neck(pooled_avg))}
        if self.ink:  # 따로 가르친 가지들의 확률을 평균한다. 가지마다 다른 실수가 지워진다
            answer["ink"] = torch.stack([branch(stages).float().softmax(-1) for branch in self.ink]).mean(0).log()
        return answer


def _infer_num_style_classes(checkpoint):
    style_mapping = checkpoint.get("style_mapping")
    if style_mapping:
        return len(style_mapping)

    state_dict = checkpoint.get("model_state_dict", {})
    style_weight = state_dict.get("head_style.weight")
    if style_weight is not None:
        return int(style_weight.shape[0])

    raise KeyError("Unable to infer style class count from checkpoint.")


def load_font_checkpoint(model_path, role):
    """글씨 모양 모델 체크포인트를 읽어 장치에 올린다. 경로가 비었거나 파일이 없으면 None."""
    if not model_path:
        logger.info(f"Skipping font {role} checkpoint load: empty path.")
        return None
    if not os.path.exists(model_path):
        logger.info(f"Skipping font {role} checkpoint load: '{model_path}' does not exist.")
        return None

    # 체크포인트를 CPU 모형 옆에서 채운 뒤 완성된 모형을 한 번만 옮긴다.
    location = config.DEVICE
    if str(location).startswith("cuda") and hasattr(torch, "get_default_device") and torch.get_default_device().type == "cpu":
        location = "cpu"
    checkpoint = torch.load(model_path, map_location=location)
    style_mapping = checkpoint.get("style_mapping", {})
    num_classes = _infer_num_style_classes(checkpoint)
    backbone = checkpoint.get("backbone", "convnextv2_tiny.fcmae_ft_in1k")

    font_model = FontClassifierModel(
        num_classes,
        style_mapping,
        backbone_name=backbone,
        ink=len({key.split(".")[1] for key in checkpoint["model_state_dict"] if key.startswith("ink.")}),
    )
    # 입력 칸 크기와 작은 조각을 키우는 한도는 모델마다 다르다. 적혀 있지 않은 옛 모델은 224칸에 키우지 않고 넣는다
    side = int(checkpoint.get("input_size", 224))
    font_model.letterbox = Letterbox((side, side), max_scale=float(checkpoint.get("input_max_scale", 1.0)))
    font_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    font_model.to(config.DEVICE)
    font_model.eval()

    state_dict = checkpoint.get("model_state_dict", {})
    logger.info(
        "Font model loaded. "
        f"role={role}, path={model_path}, backbone={backbone}, "
        f"style_head={'O' if 'head_style.weight' in state_dict else 'X'}"
    )
    return font_model


_book_models = {}
_book_models_lock = Lock()


def clear_book_models():
    """책 사이에 보관한 모양·굵기 모델의 참조를 놓는다."""
    with _book_models_lock:
        _book_models.clear()


def _book_model(role, path, load):
    # 역할마다 한 개만 보관한다. 배치를 줄인 설정에서는 측정 뒤 바로 놓는다.
    with _book_models_lock:
        if config.BATCH_SCALE < 100:
            _book_models.clear()
            return load()
        try:
            stat = os.stat(path) if path else None
        except OSError:
            stat = None
        if stat is None:
            _book_models.pop(role, None)
            return load()

        device = torch.device(config.DEVICE)
        dtype = torch.get_default_dtype()
        if device.type == "cuda":
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if role == "weight":
                dtype = torch.float16
        key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size, stat.st_ino, device, dtype)
        cached = _book_models.get(role)
        if cached is not None and cached[0] == key:
            return cached[1]

        del cached
        _book_models.pop(role, None)
        model = load()
        if model is not None:
            _book_models[role] = key, model
        return model


def book_style_model():
    path = config.FONT_STYLE6_MODEL_PATH
    return _book_model("style6", path, lambda: load_font_checkpoint(path, "style6"))


def book_weight_model():
    from src.size_model import load_weight_model
    return _book_model("weight", config.FONT_WEIGHT_MODEL_PATH, load_weight_model)


def resolve_style_name(font_model, predicted_index):
    """분류 번호를 글씨 모양 이름으로 — 모델에 이름표가 없거나 번호가 없으면 standard."""
    style_mapping = getattr(font_model, "style_mapping", {}) or {}
    if not style_mapping:
        return "standard"

    index_int = int(predicted_index)
    if index_int in style_mapping:
        return style_mapping[index_int]

    index_str = str(index_int)
    if index_str in style_mapping:
        return style_mapping[index_str]

    return "standard"


def cuda_autocast_context():
    """CUDA에서는 반정밀도 자동 변환, 그 밖에는 아무것도 하지 않는 문맥."""
    if config.DEVICE != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)
