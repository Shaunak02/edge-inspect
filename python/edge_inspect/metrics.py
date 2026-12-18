"""Detection mAP without Ultralytics, defined as Ultralytics 8.4.236 computes it.

The C++ engine's output (edge_inspect --json) and the other model files (FP16, INT8) are scored with
this module, so their numbers are comparable with the training results of M1, which Ultralytics
computed. python/tests/test_metrics.py checks it against Ultralytics' own functions.

Definition (ultralytics/utils/metrics.py: _match_iou, ap_per_class, compute_ap):
- IoU thresholds 0.50, 0.55, ..., 0.95. Per image and threshold, predictions are visited by
  descending score; each takes the unmatched ground-truth box of its class with the highest IoU, and
  is a true positive if that IoU reaches the threshold (COCO's greedy matching).
- Per class: predictions of all images sorted by descending score, precision/recall curve, precision
  envelope, AP = mean precision at recall 0, 0.01, ..., 1 (the first detection reaching each recall;
  0 beyond the highest recall).
- mAP50 = mean AP at IoU 0.5 over the classes that have ground truth; mAP50-95 = mean over all ten
  thresholds.

Scored with this module, the engine's detections give test mAP50 0.7759 against 0.7751 from
`yolo val`, because the inputs differ, not the metric: the engine clips boxes to the image and keeps
one class per box; Ultralytics' validation keeps unclipped boxes and several classes per box. Fed
with detections made Ultralytics' way, this module reproduces its numbers exactly (0.7751 / 0.4609
test, 0.7408 / 0.4083 val; docs/decisions.md, M4c).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from edge_inspect.data.classes import CLASS_NAMES

F64 = npt.NDArray[np.float64]
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


@dataclass(frozen=True)
class ImageEval:
    """Ground truth and predictions of one image, boxes x1, y1, x2, y2 in image pixels."""

    gt_boxes: F64  # [G, 4]
    gt_classes: npt.NDArray[np.int64]  # [G]
    pred_boxes: F64  # [P, 4]
    pred_scores: F64  # [P]
    pred_classes: npt.NDArray[np.int64]  # [P]


def iou_matrix(a: F64, b: F64) -> F64:
    """IoU of every box in a [N, 4] with every box in b [M, 4] -> [N, M]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    # Ultralytics adds eps = 1e-7 to the union; kept so that results agree to the last digit.
    result: F64 = inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)
    return result


def match_predictions(image: ImageEval) -> npt.NDArray[np.bool_]:
    """True-positive flags [P, 10]: per IoU threshold, which predictions found a partner."""
    correct = np.zeros((len(image.pred_scores), len(IOU_THRESHOLDS)), dtype=bool)
    if len(image.gt_classes) == 0 or len(image.pred_scores) == 0:
        return correct
    order = np.argsort(-image.pred_scores, kind="stable")  # Ultralytics gets them in this order
    iou = iou_matrix(image.gt_boxes, image.pred_boxes[order])  # rows: ground truth
    iou *= image.gt_classes[:, None] == image.pred_classes[order][None, :]
    matched = np.zeros((len(image.gt_classes), len(IOU_THRESHOLDS)), dtype=bool)
    columns = np.arange(len(IOU_THRESHOLDS))
    for j in np.flatnonzero((iou >= IOU_THRESHOLDS[0]).any(axis=0)):
        available = np.where(matched, 0.0, iou[:, j, None])  # [G, 10]
        best = available.argmax(axis=0)  # per threshold: the best free ground-truth box
        hits = available[best, columns] >= IOU_THRESHOLDS
        correct[order[j]] = hits
        matched[best, columns] |= hits
    return correct


def compute_ap(recall: F64, precision: F64) -> float:
    """COCO AP: mean of the precision envelope at 101 recall points."""
    envelope = np.concatenate(([1.0], precision, [0.0, 0.0]))
    np.maximum.accumulate(envelope[::-1], out=envelope[::-1])
    return float(envelope[1 + np.searchsorted(recall, RECALL_POINTS)].mean())


def average_precision(images: Iterable[ImageEval]) -> tuple[F64, npt.NDArray[np.int64]]:
    """AP per class and threshold [C, 10], and the classes C that have ground truth."""
    tps, scores, pred_classes, gt_classes = [], [], [], []
    for image in images:
        tps.append(match_predictions(image))
        scores.append(image.pred_scores)
        pred_classes.append(image.pred_classes)
        gt_classes.append(image.gt_classes)
    if not gt_classes:
        return np.zeros((0, len(IOU_THRESHOLDS))), np.zeros(0, dtype=np.int64)
    tp = np.concatenate(tps)
    score = np.concatenate(scores)
    pred_cls = np.concatenate(pred_classes)
    classes, counts = np.unique(np.concatenate(gt_classes), return_counts=True)
    ap = np.zeros((len(classes), len(IOU_THRESHOLDS)))
    for ci, (c, n_gt) in enumerate(zip(classes, counts, strict=True)):
        idx = np.flatnonzero(pred_cls == c)
        if not idx.size:
            continue
        idx = idx[np.argsort(-score[idx], kind="stable")]
        for t in range(len(IOU_THRESHOLDS)):
            ranks = np.flatnonzero(tp[idx, t]) + 1  # positions of the true positives
            tpc = np.arange(1, ranks.size + 1)
            ap[ci, t] = compute_ap(tpc / n_gt, tpc / ranks)
    return ap, classes.astype(np.int64)


def summarize(
    images: Sequence[ImageEval], class_names: Sequence[str] = CLASS_NAMES
) -> dict[str, Any]:
    """mAP50 and mAP50-95, overall and per class, rounded like the M1 reports."""
    ap, classes = average_precision(images)
    return {
        "images": len(images),
        "instances": int(sum(len(i.gt_classes) for i in images)),
        "mAP50": round(float(ap[:, 0].mean()), 4) if len(classes) else 0.0,
        "mAP50-95": round(float(ap.mean()), 4) if len(classes) else 0.0,
        "per_class": {
            class_names[c]: {"mAP50": round(float(a[0]), 4), "mAP50-95": round(float(a.mean()), 4)}
            for c, a in zip(classes, ap, strict=True)
        },
    }


def load_ground_truth(
    label_file: Path, width: int, height: int
) -> tuple[F64, npt.NDArray[np.int64]]:
    """YOLO label file (class cx cy w h, normalized) -> boxes x1, y1, x2, y2 in pixels, classes."""
    rows = np.loadtxt(label_file, ndmin=2) if label_file.stat().st_size else np.zeros((0, 5))
    scale = np.array([width, height, width, height], dtype=np.float64)
    xywh = rows[:, 1:5] * scale
    boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    return boxes, rows[:, 0].astype(np.int64)
