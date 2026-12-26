"""말풍선·텍스트 영역 탐지 (RF-DETR) + 겹치는 박스 병합."""
import logging
from collections import defaultdict, deque

import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm

from src import config
from src.reading_order import is_spread
from src.utils import calculate_iou, load_torchscript, merge_boxes

logger = logging.getLogger(__name__)

# 탐지 모델 분류 번호 → 파이프라인 분류 (말풍선 / 말풍선 안 글자 / 말풍선 밖 글자)
_CLASSES = {0: "bubble", 1: "text", 2: "free_text"}
_RESOLUTION = 960          # 학습 해상도 — 쪽을 이 크기 정사각으로 줄여 추론한다
_MEANS = (0.485, 0.456, 0.406)
_STDS = (0.229, 0.224, 0.225)
_NUM_SELECT = 300          # 점수 높은 (질의, 분류) 짝을 이만큼 고른 뒤 기준 점수로 거른다
# 펼침면의 한 면에서 찾은 상자가 가운데 금에 이만큼(면 폭 대비) 가까이 닿으면 금에서 잘린 것으로 본다
_CUT_MARGIN = 0.01


class RFDETRDetector:
    """TorchScript로 굳힌 RF-DETR 탐지기 — 쪽을 학습 해상도 정사각으로 줄여 추론하고 원본 좌표로 되돌린다.

    학습 때와 같은 숫자가 나오도록 행렬 곱은 TF32("high")로, 굳힌 그래프는 자동 최적화 없이 돌린다.
    자동 최적화는 두 번째 실행부터 계산을 묶어 값이 조금 바뀌어, 기준 언저리 상자가 실행마다 달라진다.
    """

    def __init__(self, path, device):
        self.device = device
        self.model = load_torchscript(path, device)

    def predict(self, image_rgb, threshold):
        """[(분류, xyxy, 점수)] — 점수가 threshold를 넘는 것만, 점수 높은 순.

        두 쪽을 담은 펼침면은 한 면씩 찾는다 — 통째로 정사각에 맞추면 글자가 옆으로 절반이 되도록 눌려 놓치는 글이 는다.
        """
        h, w = image_rgb.shape[:2]
        if not is_spread(w, h):
            return self._predict_page(image_rgb, threshold)
        middle = w // 2
        found = []
        for left, right in ((middle, w), (0, middle)):
            found += [(name, box + np.array([left, 0, left, 0], dtype=box.dtype), score)
                      for name, box, score in self._predict_page(image_rgb[:, left:right], threshold)]
        margin = middle * _CUT_MARGIN
        if any(min(abs(box[0] - middle), abs(box[2] - middle)) <= margin for _, box, _ in found):
            found = _join_across(found, self._predict_page(image_rgb, threshold), middle, margin)
        return sorted(found, key=lambda item: -item[2])

    @torch.inference_mode()
    def _predict_page(self, image_rgb, threshold):
        h, w = image_rgb.shape[:2]
        chw = torch.from_numpy(np.ascontiguousarray(image_rgb).transpose(2, 0, 1)).to(self.device)
        x = chw.to(dtype=torch.float32, memory_format=torch.contiguous_format)
        # 숫자로 나누면 GPU가 역수 곱하기로 계산해 값이 조금 달라진다 — 텐서로 나눈다
        x = x.div_(torch.tensor(255.0, device=self.device))
        x = TF.resize(x, [_RESOLUTION, _RESOLUTION], antialias=False)
        x = TF.normalize(x, _MEANS, _STDS)[None]
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            with torch.jit.optimized_execution(False):
                boxes, logits = self.model(x)[:2]
        finally:
            torch.set_float32_matmul_precision(precision)
        prob = logits.sigmoid().reshape(1, -1)
        order = torch.argsort(prob, dim=1, descending=True, stable=True)[:, :_NUM_SELECT]
        scores = prob.gather(1, order)[0]
        num_classes = logits.shape[2]
        query, label = (order // num_classes)[0], (order % num_classes)[0]
        cx, cy, bw, bh = boxes[0].unbind(-1)
        bw, bh = bw.clamp(min=0.0), bh.clamp(min=0.0)
        xyxy = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)[query]
        scale = torch.tensor([w, h, w, h], dtype=xyxy.dtype, device=xyxy.device)
        xyxy = (xyxy * scale).clamp_min(0.0).clamp(max=scale)
        # 후보 수가 고정된 채로 옮겨 가변 길이 색인마다 장치를 기다리지 않는다.
        keep = (scores > threshold).cpu().numpy()
        return [(_CLASSES.get(int(c)), box, float(s))
                for box, c, s in zip(xyxy.cpu().numpy()[keep], label.cpu().numpy()[keep], scores.cpu().numpy()[keep])]


def _join_across(found, whole, middle, margin):
    """두 면의 가운데 금에서 잘린 상자들을, 같은 자리를 펼침면에서 통째로 찾은 상자로 바꾼다 — 통째로 찾은 것이 없으면 둔다."""
    for name, box, score in whole:
        if not box[0] < middle - margin < middle + margin < box[2]:
            continue
        pieces = [i for i, (other, part, _) in enumerate(found)
                  if other == name and min(abs(part[0] - middle), abs(part[2] - middle)) <= margin
                  and _covered(part, box) >= 0.5]
        if pieces:
            found = [item for i, item in enumerate(found) if i not in pieces] + [(name, box, score)]
    return found


def _covered(part, box):
    """part 넓이 가운데 box에 든 비율."""
    w = min(part[2], box[2]) - max(part[0], box[0])
    h = min(part[3], box[3]) - max(part[1], box[1])
    area = (part[2] - part[0]) * (part[3] - part[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def detect_objects(detection_model, batch_images_rgb):
    """쪽마다 글자·말풍선을 찾는다 → (글자 항목 목록, 쪽별 말풍선 목록, 쪽별 말풍선 점수 목록)."""
    logger.info(f"Detecting objects for {len(batch_images_rgb)} pages...")
    all_text_items = []
    all_bubbles_by_page = [[] for _ in batch_images_rgb]
    all_bubble_scores_by_page = [[] for _ in batch_images_rgb]
    for page_idx, image_rgb in enumerate(tqdm(batch_images_rgb, desc="Detection")):
        for class_name, coords, score in detection_model.predict(image_rgb, config.DETECTION_CONF_THRESHOLD):
            if class_name == "bubble":
                all_bubbles_by_page[page_idx].append(coords.astype(int))
                all_bubble_scores_by_page[page_idx].append(score)
            elif class_name in ("text", "free_text"):
                all_text_items.append({"page_idx": page_idx, "box": coords, "class_name": class_name,
                                       "score": score})
    return all_text_items, all_bubbles_by_page, all_bubble_scores_by_page


def merge_text_boxes(text_items):
    """같은 페이지·분류 안에서 겹치는 글자 상자를 연결 무리별로 합친다."""
    logger.info(f"Merging overlapping boxes from {len(text_items)} detected text objects...")
    grouped_items = defaultdict(list)
    for item in text_items:
        grouped_items[(item["page_idx"], item["class_name"])].append(item)

    final_items = []
    for (page_idx, class_name), items in grouped_items.items():
        if len(items) < 2:
            final_items.extend(items)
            continue

        num_items = len(items)
        adj_matrix = np.zeros((num_items, num_items))
        for i in range(num_items):
            for j in range(i + 1, num_items):
                iou = calculate_iou(items[i]["box"], items[j]["box"])
                if iou > config.TEXT_MERGE_OVERLAP_THRESHOLD:
                    adj_matrix[i, j] = adj_matrix[j, i] = 1

        visited = [False] * num_items
        for i in range(num_items):
            if visited[i]:
                continue

            component = []
            q = deque([i])
            visited[i] = True
            while q:
                u = q.popleft()
                component.append(u)
                for v in range(num_items):
                    if adj_matrix[u, v] and not visited[v]:
                        visited[v] = True
                        q.append(v)

            if len(component) > 1:
                cluster_items = [items[k] for k in component]
                merged_box = merge_boxes([item["box"] for item in cluster_items])
                merged = {
                    "page_idx": page_idx, "box": merged_box, "class_name": class_name,
                    "score": max(item.get("score", 1.0) for item in cluster_items),
                }
                if class_name == "free_text":
                    merged["source_boxes"] = [item["box"] for item in cluster_items]
                final_items.append(merged)
            else:
                final_items.append(items[component[0]])

    logger.info(f"Box merge reduced the set to {len(final_items)} objects.")
    return final_items
