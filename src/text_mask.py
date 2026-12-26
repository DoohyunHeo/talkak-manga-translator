"""글자 모양 마스크 — comic-text-mask (TareHimself, MIT, UNet·ResNet18 57MB).

말풍선 밖 글자는 이 모양대로 지우고, 말풍선 안팎 글자 모두 원문 글자 모양(극성·외곽선) 실측과
말풍선 안 남은 글자 조각 흡수에 쓴다 (src/inpainter.py).

글자 조각을 384 정사각에 비율을 지켜 넣고(남는 곳은 0) 글자일 확률이 문턱(0.5)을 넘는 픽셀을 글자로 본다.
정규화는 모델 안에 들어 있어 uint8 RGB를 그대로 넣는다. 검증한 버전으로 고정한다.
길쭉한 조각(긴 변 > 짧은 변 2배)은 통째로 줄이면 작은 글자가 뭉개지므로, 짧은 변의 2배 길이 조각으로
반씩 겹쳐 잘라 따로 보고 합친다.
"""
import json

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from src.utils import load_torchscript

TEXT_MASK_MODEL = ("TareHimself/comic-text-mask", "ebd37f1a9ae9298519678fb96a796573fb602977")


def _download(filename):
    """받아 둔 파일을 먼저 쓰고, 없으면 내려받는다."""
    repo, revision = TEXT_MASK_MODEL
    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True)
    except Exception:  # noqa: BLE001 — 받아 둔 파일이 없으면 아래에서 내려받는다
        return hf_hub_download(repo, filename, revision=revision)


def _tiles(h, w):
    """조각을 나눠 볼 영역들 (y1, y2, x1, x2) — 길쭉하지 않으면 통째로 하나."""
    short, long_ = min(h, w), max(h, w)
    if long_ <= 2 * short:
        return [(0, h, 0, w)]
    tile, step = 2 * short, short
    starts = list(range(0, long_ - tile + 1, step))
    if starts[-1] != long_ - tile:
        starts.append(long_ - tile)
    if w >= h:
        return [(0, h, s, s + tile) for s in starts]
    return [(s, s + tile, 0, w) for s in starts]


class TextMaskModel:
    """글자 조각 여러 개를 한 번에 본다. 기본 묶음은 16장이다."""

    BATCH = 16

    def __init__(self, device):
        with open(_download("tm_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.size = int(meta["imgsz"])
        self.threshold = float(meta["threshold"])
        self.device = device
        self.model = load_torchscript(_download("model.pt"), device)

    def _submit_tiles(self, images):
        """조각 묶음을 차례로 넣고 마지막 묶음의 완료를 기다릴 함수를 돌려준다."""
        masks = []
        exact_threshold = float(np.float32(self.threshold)) == self.threshold
        cuda = str(self.device).startswith("cuda") and exact_threshold
        pending = None

        def collect(mask, places, ready):
            if ready is not None:
                ready.synchronize()
                mask = mask.numpy()
            for p, (oy, ox, nh, nw, h, w) in zip(mask, places):
                local = p[oy:oy + nh, ox:ox + nw]
                masks.append(cv2.resize(local, (w, h), interpolation=cv2.INTER_NEAREST) > 0)

        from src.config import scaled_model_batch

        batch_size = scaled_model_batch(self.BATCH) if len(images) else self.BATCH
        for start in range(0, len(images), batch_size):
            group = images[start:start + batch_size]
            places = []
            # 한 묶음에 한 번만 할당하고 패딩과 크기 조절 결과를 그 자리에 쓴다.
            host = torch.empty((len(group), self.size, self.size, 3), dtype=torch.uint8,
                               device="cpu", pin_memory=cuda)
            squares = host.numpy()
            squares.fill(0)
            for square, image in zip(squares, group):
                h, w = image.shape[:2]
                scale = self.size / max(h, w)
                nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
                oy, ox = (self.size - nh) // 2, (self.size - nw) // 2
                region = square[oy:oy + nh, ox:ox + nw]
                if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
                    cv2.resize(image, (nw, nh), dst=region, interpolation=cv2.INTER_AREA)
                else:
                    region[:] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
                places.append((oy, ox, nh, nw, h, w))
            batch = host.permute(0, 3, 1, 2).to(self.device, non_blocking=cuda)
            with torch.inference_mode():
                prob = self.model(batch)[:, 0].float()
                if prob.is_cuda and exact_threshold:
                    mask = (prob > self.threshold).byte().to("cpu", non_blocking=True)
                    ready = torch.cuda.current_stream(prob.device).record_event()
                else:
                    mask = (prob.cpu().numpy() > self.threshold).astype(np.uint8)
                    ready = None
            # 다음 묶음을 제출한 뒤 이전 판정만 기다린다.
            if pending is not None:
                collect(*pending)
            pending = mask, places, ready

        def finish():
            nonlocal pending
            if pending is not None:
                collect(*pending)
                pending = None
            return masks

        return finish

    def submit_masks(self, crops):
        """추론을 먼저 제출한다. 반환한 함수는 마스크를 쓸 때 한 번만 부른다."""
        jobs = [(index, area) for index, crop in enumerate(crops) for area in _tiles(*crop.shape[:2])]
        receive = self._submit_tiles([crops[index][y1:y2, x1:x2] for index, (y1, y2, x1, x2) in jobs])
        shapes = [crop.shape[:2] for crop in crops]

        def finish():
            masks = [np.zeros(shape, bool) for shape in shapes]
            for (index, (y1, y2, x1, x2)), piece in zip(jobs, receive()):
                masks[index][y1:y2, x1:x2] |= piece
            return masks

        return finish

    def __call__(self, crops):
        """그림마다 원래 크기의 글자 마스크를 돌려준다."""
        return self.submit_masks(crops)()
