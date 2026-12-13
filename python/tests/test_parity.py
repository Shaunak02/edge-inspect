"""parity.py matching and statistics helpers (no model needed)."""

import numpy as np

from edge_inspect.parity import (
    MAP_TOL,
    SCORE_TOL,
    DiffStats,
    MatchSummary,
    map_check,
    match_detections,
)
from edge_inspect.reference import Detections


def f32(values: list[float]) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    return np.asarray(values, dtype=np.float32)


def dets(rows: list[tuple[float, float, float, float, float, int]]) -> Detections:
    """rows of (x1, y1, x2, y2, score, class_id)."""
    a = np.asarray([r[:5] for r in rows], dtype=np.float32).reshape(-1, 5)
    return Detections(
        boxes=a[:, :4].copy(),
        scores=a[:, 4].copy(),
        class_ids=np.asarray([r[5] for r in rows], dtype=np.int64),
    )


def test_match_pairs_same_class_by_best_overlap() -> None:
    a = dets([(0, 0, 10, 10, 0.9, 0), (50, 50, 60, 60, 0.8, 1)])
    b = dets([(50, 50, 60, 60, 0.8, 1), (0, 0, 10, 10.1, 0.9, 0), (0, 0, 10, 10, 0.5, 2)])
    pairs, only_a, only_b = match_detections(a, b)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (1, 0)]
    assert pairs[1][2] == 1.0
    assert only_a == []
    assert only_b == [2]  # class 2 has no partner


def test_match_does_not_pair_other_class_or_disjoint_boxes() -> None:
    a = dets([(0, 0, 10, 10, 0.9, 0)])
    assert match_detections(a, dets([(0, 0, 10, 10, 0.9, 1)]))[1] == [0]
    assert match_detections(a, dets([(20, 20, 30, 30, 0.9, 0)]))[1] == [0]


def test_summary_passes_on_identical_detections() -> None:
    a = dets([(0, 0, 10, 10, 0.9, 0), (20, 20, 40, 40, 0.3, 4)])
    s = MatchSummary(conf=0.25)
    s.add("img", a, a)
    assert s.passed
    assert s.to_dict()["matched"] == 2
    assert s.to_dict()["min_iou"] == 1.0


def test_summary_fails_on_low_iou_or_score_diff() -> None:
    s = MatchSummary(conf=0.25)
    s.add("img", dets([(0, 0, 10, 10, 0.9, 0)]), dets([(0, 0, 10, 9, 0.9, 0)]))  # IoU 0.9
    assert not s.passed
    assert s.to_dict()["failures_low_iou"] == 1
    s = MatchSummary(conf=0.25)
    s.add("img", dets([(0, 0, 10, 10, 0.9, 0)]), dets([(0, 0, 10, 10, 0.9 + 2 * SCORE_TOL, 0)]))
    assert not s.passed


def test_summary_tolerates_unmatched_only_near_conf_threshold() -> None:
    near = MatchSummary(conf=0.25)
    near.add("img", dets([(0, 0, 10, 10, 0.2504, 0)]), dets([]))
    assert near.passed
    assert near.unmatched[0]["near_conf"]
    far = MatchSummary(conf=0.25)
    far.add("img", dets([]), dets([(0, 0, 10, 10, 0.6, 3)]))
    assert not far.passed
    assert far.unmatched == [
        {"image": "img", "side": "b", "class_id": 3, "score": 0.6, "near_conf": False}
    ]


def test_diff_stats_max_and_mean() -> None:
    d = DiffStats()
    d.add(f32([1, 2, 3]), f32([1, 2.5, 2]))
    d.add(f32([0]), f32([0]))
    assert d.to_dict() == {"max_abs": 1.0, "mean_abs": 0.375}


def test_map_check_tolerance() -> None:
    ok = map_check({"mAP50": 0.775, "mAP50-95": 0.461}, {"mAP50": 0.7751, "mAP50-95": 0.461})
    assert ok["pass"]
    bad = map_check(
        {"mAP50": 0.775, "mAP50-95": 0.461}, {"mAP50": 0.775 + MAP_TOL, "mAP50-95": 0.461}
    )
    assert not bad["pass"]
