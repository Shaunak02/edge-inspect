"""metrics.py: hand-checked cases, and agreement with Ultralytics' own functions."""

from pathlib import Path

import numpy as np
import pytest

from edge_inspect.metrics import (
    IOU_THRESHOLDS,
    ImageEval,
    average_precision,
    compute_ap,
    iou_matrix,
    load_ground_truth,
    match_predictions,
    summarize,
)


def make_image(gt: list[list[float]], pred: list[list[float]]) -> ImageEval:
    """gt rows [x1, y1, x2, y2, class], pred rows [x1, y1, x2, y2, score, class]."""
    g = np.asarray(gt, dtype=np.float64).reshape(-1, 5)
    p = np.asarray(pred, dtype=np.float64).reshape(-1, 6)
    return ImageEval(
        g[:, :4], g[:, 4].astype(np.int64), p[:, :4], p[:, 4], p[:, 5].astype(np.int64)
    )


def test_iou_matrix() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=np.float64)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]], atol=1e-6)


def test_perfect_predictions_give_map_1() -> None:
    image = make_image(
        [[0, 0, 10, 10, 0], [20, 20, 40, 40, 1]], [[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.8, 1]]
    )
    result = summarize([image])
    assert result["mAP50"] == 1.0
    assert result["mAP50-95"] == 1.0


def test_wrong_class_is_not_a_match() -> None:
    image = make_image([[0, 0, 10, 10, 0]], [[0, 0, 10, 10, 0.9, 1]])
    assert not match_predictions(image).any()
    assert summarize([image])["mAP50"] == 0.0


def test_each_ground_truth_box_is_matched_once() -> None:
    # Two predictions on one box: the higher score is the true positive, the other a false positive.
    image = make_image([[0, 0, 10, 10, 0]], [[0, 0, 10, 10, 0.5, 0], [0, 0, 10, 10, 0.9, 0]])
    correct = match_predictions(image)
    assert correct[1].all()
    assert not correct[0].any()


def test_iou_threshold_steps() -> None:
    # IoU 0.78 is a true positive at thresholds 0.50 ... 0.75 and not above. (Exactly 0.80 would
    # fall just below 0.80: the union gets 1e-7 added, as in Ultralytics.)
    image = make_image([[0, 0, 10, 10, 0]], [[0, 0, 10, 7.8, 0.9, 0]])
    expected = IOU_THRESHOLDS <= 0.75 + 1e-9
    np.testing.assert_array_equal(match_predictions(image)[0], expected)


def test_compute_ap_half_recall() -> None:
    # One of two boxes found with precision 1: AP = 51 of 101 recall points reach it.
    assert compute_ap(np.array([0.5]), np.array([1.0])) == pytest.approx(51 / 101)


def test_load_ground_truth(tmp_path: Path) -> None:
    label = tmp_path / "a.txt"
    label.write_text("2 0.5 0.5 0.2 0.4\n")
    boxes, classes = load_ground_truth(label, 200, 100)
    np.testing.assert_allclose(boxes, [[80, 30, 120, 70]])
    assert classes.tolist() == [2]
    (tmp_path / "empty.txt").write_text("")
    boxes, classes = load_ground_truth(tmp_path / "empty.txt", 200, 100)
    assert boxes.shape == (0, 4)
    assert classes.shape == (0,)


def random_images(seed: int, n: int = 40) -> list[ImageEval]:
    """Ground truth plus noisy, partly wrong predictions, like a real detector's output."""
    rng = np.random.default_rng(seed)
    images = []
    for _ in range(n):
        g = int(rng.integers(0, 5))
        xy = rng.uniform(0, 150, (g, 2))
        gt = np.concatenate([xy, xy + rng.uniform(10, 50, (g, 2))], axis=1)
        gt_cls = rng.integers(0, 3, g)
        pred = gt + rng.normal(0, 3, gt.shape)  # near misses
        pred_cls = np.where(rng.uniform(size=g) < 0.85, gt_cls, rng.integers(0, 3, g))
        extra = int(rng.integers(0, 4))  # false positives
        xy = rng.uniform(0, 150, (extra, 2))
        pred = np.concatenate([pred, np.concatenate([xy, xy + 20], axis=1)])
        pred_cls = np.concatenate([pred_cls, rng.integers(0, 3, extra)])
        scores = rng.uniform(0.001, 1, len(pred))
        order = np.argsort(-scores)
        images.append(ImageEval(gt, gt_cls, pred[order], scores[order], pred_cls[order]))
    return images


@pytest.mark.needs_ultralytics
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_ultralytics(seed: int) -> None:
    import torch
    from ultralytics.utils.metrics import _match_iou, ap_per_class, box_iou

    images = random_images(seed)
    thresholds = torch.linspace(0.5, 0.95, 10).numpy()
    tps = []
    for im in images:
        iou = box_iou(
            torch.from_numpy(im.gt_boxes).float(), torch.from_numpy(im.pred_boxes).float()
        )
        iou = (iou * torch.from_numpy(im.gt_classes[:, None] == im.pred_classes[None, :])).numpy()
        tps.append(_match_iou(iou, thresholds))
        np.testing.assert_array_equal(tps[-1], match_predictions(im))
    result = ap_per_class(
        np.concatenate(tps),
        np.concatenate([im.pred_scores for im in images]),
        np.concatenate([im.pred_classes for im in images]),
        np.concatenate([im.gt_classes for im in images]),
    )
    ap_theirs, classes_theirs = result[5], result[6]
    ap_ours, classes_ours = average_precision(images)
    np.testing.assert_array_equal(classes_ours, classes_theirs)
    np.testing.assert_allclose(ap_ours, ap_theirs, atol=1e-12)
