"""말풍선·텍스트 영역 탐지 (RF-DETR) + 겹치는 박스 병합."""
import logging
from collections import defaultdict, deque

import cv2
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


# 말줄임표만 있는 세로줄: 점 사이는 글자 크기의 이 배, 점 사이의 하한과 상한은 지름의 배, 글 상자에서 떨어진 거리의 상한은 글자 크기의 배
_ELLIPSIS_STEP = 0.33
_ELLIPSIS_SPACING = (1.15, 4.5)
_ELLIPSIS_REACH = 0.9
_ELLIPSIS_INK = 128
_ELLIPSIS_PAPER = (215, 0.985)   # 점 둘레의 화소가 이 비율 이상 이 밝기를 넘어야 흰 종이 위의 점이다
_ELLIPSIS_MARGIN = 12
_ELLIPSIS_OWN = 0.7            # 글 상자가 점줄에서 글자 크기의 이 배 안에 들면 그 줄만 든 상자다


def _ellipsis_columns(gray):
    """흰 종이 위에 같은 크기의 둥근 점이 세로로 곧고 고르게 셋 이상 늘어선 자리들 [(왼쪽, 위, 오른쪽, 아래, 점 사이)]."""
    count, labels, stats, centers = cv2.connectedComponentsWithStats((gray < _ELLIPSIS_INK).astype(np.uint8), connectivity=8)
    u, v, w, h, area = stats.T
    x, y = centers.T
    big, small = np.maximum(w, h).astype(int), np.minimum(w, h)
    dots = (small >= 2) & (big <= 1.5 * small + 1) & (area >= 0.6 * w * h)
    dots[0] = False
    dots, columns = sorted(np.flatnonzero(dots), key=lambda i: y[i]), []
    while dots:
        run = [dots.pop(0)]
        for i in dots:
            last = run[-1]
            size, step = max(big[i], big[last]), y[i] - y[last]
            if (abs(x[i] - x[last]) <= 0.35 * size + 0.5 and abs(big[i] - big[last]) <= 0.35 * size + 1
                    and _ELLIPSIS_SPACING[0] * size <= step <= _ELLIPSIS_SPACING[1] * size
                    and (len(run) < 2 or abs(step - y[last] + y[run[-2]]) <= 0.15 * step + 0.6)):
                run.append(i)
        if len(run) < 3:
            continue
        dots = [i for i in dots if i not in run]
        step = (y[run[-1]] - y[run[0]]) / (len(run) - 1)
        left, top, right, bottom = u[run].min(), v[run].min(), (u + w)[run].max(), (v + h)[run].max()
        side, end = max(2, int(round(0.6 * step))), int(0.6 * step)
        if left < side or top < end or right + side > gray.shape[1] or bottom + end > gray.shape[0]:
            continue
        around = np.s_[top - end:bottom + end, left - side:right + side]
        own = cv2.dilate(np.isin(labels[around], run).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if (gray[around][~own] >= _ELLIPSIS_PAPER[0]).mean() >= _ELLIPSIS_PAPER[1]:
            columns.append((left, top, right, bottom, step))
    return columns


def _holds_only(item, column):
    """그 말줄임표 줄(왼쪽, 위, 오른쪽, 아래, 글자 크기)만 든 글 상자인가."""
    a, t, c, d, em = column
    x1, y1, x2, y2 = (float(v) for v in item["box"][:4])
    room = _ELLIPSIS_OWN * em
    return (item.get("line_box") is None and a - room <= x1 <= a and c <= x2 <= c + room
            and t - room <= y1 <= t + 1 and d - 1 <= y2 <= d + room)


def reach_ellipses(text_items, batch_images_rgb, bubbles_by_page):
    """말줄임표만 있는 옆줄이 말풍선 글 상자에서 빠졌으면 상자를 그 줄까지 넓힌다 — 빠진 줄은 번역에 들지 못하고 지우다 만 점으로
    남는다. 그 줄만 따로 찾은 상자는 부호뿐이라 읽은 뒤에 버려지므로, 넓힌 상자에 합치고 목록에서 뺀다. 점이 많이 섞이면 글자
    크기가 잘못 재지므로 크기를 잴 상자(measure_box)로는 넓히기 전 상자를 남긴다."""
    boxes, joined = defaultdict(list), set()
    for item in text_items:
        boxes[item["page_idx"]].append(item)
    for item in text_items:
        x1, y1, x2, y2 = (float(v) for v in item["box"][:4])
        if item["class_name"] != "text" or item.get("line_box") is not None:
            continue
        holders = [b for b in bubbles_by_page[item["page_idx"]]
                   if b[0] <= (x1 + x2) / 2 <= b[2] and b[1] <= (y1 + y2) / 2 <= b[3]]
        if not holders:
            continue
        bubble = min(holders, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        image = batch_images_rgb[item["page_idx"]]
        left, top = (max(0, int(v) - _ELLIPSIS_MARGIN) for v in bubble[:2])
        gray = cv2.cvtColor(image[top:int(bubble[3]) + _ELLIPSIS_MARGIN, left:int(bubble[2]) + _ELLIPSIS_MARGIN], cv2.COLOR_RGB2GRAY)
        columns = [(a + left, t + top, c + left, d + top, step / _ELLIPSIS_STEP) for a, t, c, d, step in _ellipsis_columns(gray)]
        if any(_holds_only(item, column) for column in columns):
            continue
        grown = [x1, y1, x2, y2]
        for column in columns:
            a, t, c, d, em = column
            middle, gap = (a + c) / 2, max(a - x2, x1 - c)
            over = [o for o in boxes[item["page_idx"]] if o is not item
                    and o["box"][0] < c and a < o["box"][2] and o["box"][1] < d and t < o["box"][3]]
            if (x1 <= middle <= x2 or not -0.2 * em <= gap <= _ELLIPSIS_REACH * em or min(d, y2) <= max(t, y1)
                    or not (bubble[0] <= middle <= bubble[2] and bubble[1] <= t and d <= bubble[3])
                    or not all(_holds_only(o, column) for o in over)):
                continue
            joined.update(map(id, over))
            pad = 0.3 * em
            grown = [min(grown[0], a - pad), min(grown[1], t - 2), max(grown[2], c + pad), max(grown[3], d + 2)]
        if grown != [x1, y1, x2, y2]:
            height, width = image.shape[:2]
            item["measure_box"] = item["box"].copy()
            item["box"] = np.array([max(0, grown[0]), max(0, grown[1]), min(width, grown[2]), min(height, grown[3])],
                                   dtype=np.asarray(item["box"]).dtype)
    return [item for item in text_items if id(item) not in joined]
