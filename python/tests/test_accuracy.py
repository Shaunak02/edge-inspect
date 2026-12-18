"""accuracy.py on a tiny generated split: scoring an edge_inspect --json run."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from edge_inspect.accuracy import evaluate_run, main
from edge_inspect.metrics import summarize


@pytest.fixture
def split(tmp_path: Path) -> Path:
    """data/images/test/{a,b}.jpg (200 x 100) with one labelled box each."""
    for folder in ("images/test", "labels/test"):
        (tmp_path / folder).mkdir(parents=True)
    for name, label in (("a", "0 0.5 0.5 0.2 0.4"), ("b", "3 0.25 0.25 0.1 0.1")):
        cv2.imwrite(str(tmp_path / "images" / "test" / f"{name}.jpg"), np.zeros((100, 200, 3)))
        (tmp_path / "labels" / "test" / f"{name}.txt").write_text(label + "\n")
    return tmp_path


def run_file(detections: dict[str, list[list[float]]], **changes: Any) -> dict[str, Any]:
    return {
        "format_version": 1,
        "backend": "onnxruntime-cpu",
        "model": "m.onnx",
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300,
        "images": [{"file": f, "ms": 1.0, "detections": d} for f, d in detections.items()],
    } | changes


def test_perfect_run_scores_1(split: Path) -> None:
    # Label a: centre (100, 50), size 40 x 40 -> box 80, 30, 120, 70.
    # Label b: centre (50, 25), size 20 x 10 -> box 40, 20, 60, 30.
    run = run_file({"a.jpg": [[80, 30, 120, 70, 0.9, 0]], "b.jpg": [[40, 20, 60, 30, 0.8, 3]]})
    result = summarize(evaluate_run(run, split, "test"))
    assert result["mAP50"] == 1.0
    assert result["instances"] == 2
    assert set(result["per_class"]) == {"crazing", "pitted_surface"}


def test_run_must_use_validation_thresholds(split: Path) -> None:
    run = run_file({"a.jpg": [], "b.jpg": []}, conf=0.25)
    with pytest.raises(ValueError, match="conf"):
        evaluate_run(run, split, "test")


def test_run_must_contain_every_image(split: Path) -> None:
    with pytest.raises(ValueError, match="lacks 1 image"):
        evaluate_run(run_file({"a.jpg": []}), split, "test")


def test_cli_writes_report(split: Path, tmp_path: Path) -> None:
    run = tmp_path / "run.json"
    run.write_text(json.dumps(run_file({"a.jpg": [[80, 30, 120, 70, 0.9, 0]], "b.jpg": []})))
    out = tmp_path / "accuracy.json"
    args = ["--run", str(run), "--data", str(split), "--device", "Test GPU", "--out", str(out)]
    assert main(args) == 0
    report = json.loads(out.read_text())
    assert report["device"] == "Test GPU"
    assert report["results"][0]["engine"] == "onnxruntime-cpu"
    assert report["results"][0]["mAP50"] == pytest.approx(0.5)  # one of two classes found


def test_cli_usage_error(split: Path) -> None:
    assert main(["--onnx", "missing.onnx", "--data", str(split)]) == 2
