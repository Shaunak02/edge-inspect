"""compare.py on hand-written result files."""

import json
from pathlib import Path
from typing import Any

import pytest

from edge_inspect.compare import compare_runs, latency_ms, main

BOX = [10.0, 10.0, 50.0, 60.0]


def run_result(*images: list[list[float]], ms: float = 5.0, **changes: Any) -> dict[str, Any]:
    return {
        "format_version": 1,
        "backend": "test",
        "model": "m.onnx",
        "conf": 0.25,
        "iou": 0.5,
        "max_det": 1000,
        "images": [{"file": f"{i}.png", "ms": ms, "detections": d} for i, d in enumerate(images)],
    } | changes


def test_equal_runs_are_identical() -> None:
    run = run_result([[*BOX, 0.9, 2], [*BOX, 0.5, 1]], [])
    result = compare_runs(run, run, 1e-3)
    assert result["identical"]
    assert (result["matched"], result["unmatched"]) == (2, 0)


@pytest.mark.parametrize(
    "changed",
    [
        [[*BOX, 0.8, 2]],  # score
        [[10.0, 10.0, 50.0, 70.0, 0.9, 2]],  # box
        [[*BOX, 0.9, 3]],  # class
        [],  # missing
    ],
)
def test_differences_are_found(changed: list[list[float]]) -> None:
    assert not compare_runs(run_result([[*BOX, 0.9, 2]]), run_result(changed), 1e-3)["identical"]


def test_missing_detection_at_the_threshold_is_tolerated() -> None:
    result = compare_runs(run_result([[*BOX, 0.2504, 2]]), run_result([]), 1e-3)
    assert result["identical"]
    assert result["unmatched"] == 1


def test_latency_is_the_median_after_warmup() -> None:
    run = run_result([], [], [], [])
    for image, ms in zip(run["images"], (900.0, 1.0, 2.0, 30.0), strict=True):
        image["ms"] = ms
    assert latency_ms(run, 1) == 2.0
    assert latency_ms(run, 10) is None


def test_main_exit_codes_and_report(tmp_path: Path) -> None:
    def write(name: str, run: dict[str, Any]) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(run), encoding="utf-8")
        return str(path)

    ref = write("ref.json", run_result([[*BOX, 0.9, 2]]))
    other = write("other.json", run_result([[*BOX, 0.7, 2]]))
    out = tmp_path / "report.json"
    assert main([ref, ref]) == 0
    assert main([ref, other, "--out", str(out)]) == 1
    assert main([ref, other, "--report-only"]) == 0
    assert len(json.loads(out.read_text("utf-8"))["runs"]) == 2
    assert main([ref, write("conf.json", run_result([[*BOX, 0.9, 2]], conf=0.3))]) == 2
    assert main([ref, write("images.json", run_result([], []))]) == 2
    assert main([ref, write("bad.json", {})]) == 2
    assert main([ref, str(tmp_path / "missing.json")]) == 2
