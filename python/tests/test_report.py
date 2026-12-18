"""report.py: table contents, and that README.md matches the committed result files."""

import json
from pathlib import Path
from typing import Any

import pytest

from edge_inspect.report import END, START, main, precision, replace_block, tables

REPO = Path(__file__).resolve().parents[2]


def bench(device: str, backend: str, model: str) -> dict[str, Any]:
    one = {"batch": 1, "p50": 2.0, "p95": 3.0, "images_per_s": 500.0,
           "rounds_p50": {"per_round": [2.0, 2.1], "spread": 0.05}}  # fmt: skip
    eight = {"batch": 8, "p50": 8.0, "p95": 9.0, "images_per_s": 1000.0,
             "rounds_p50": {"per_round": [8.0], "spread": 0.0}}  # fmt: skip
    return {
        "host": {"device": device},
        "results": [
            {
                "backend": backend,
                "model": model,
                "model_ms": [one, eight],
                "detect_ms": {"fps": {"per_round": [100.0, 110.0, 120.0]}},
                "pipeline": {"fps": {"per_round": [150.0, 160.0, 170.0]}},
            }
        ],
    }


def test_precision_from_file_name() -> None:
    assert precision("yolo11n.onnx") == "FP32"
    assert precision("yolo11n.fp16.onnx") == "FP16"
    assert precision("yolo11n.int8.onnx") == "INT8"
    assert precision("yolo11n.int8-asym.onnx") == "INT8 (uint8 act.)"


def test_tables(tmp_path: Path) -> None:
    (tmp_path / "bench_x.json").write_text(json.dumps(bench("Tesla T4", "tensorrt", "m.int8.onnx")))
    accuracy = {"device": "Tesla T4", "split": "test",
                "results": [{"engine": "tensorrt", "model": "m.int8.onnx", "mAP50": 0.7,
                             "mAP50-95": 0.4}]}  # fmt: skip
    (tmp_path / "accuracy_x.json").write_text(json.dumps(accuracy))
    text = tables(tmp_path)
    assert "| Tesla T4 | tensorrt | INT8 | 0.7000 | 0.4000 |" in text
    assert "| Tesla T4 | tensorrt | INT8 | 2.00 | 3.00 | 1000 | 110 | 160 | 5 % |" in text


def test_empty_results(tmp_path: Path) -> None:
    text = tables(tmp_path)
    assert "No accuracy results yet" in text
    assert "No speed results yet" in text


def test_replace_block() -> None:
    text = f"intro\n{START}\nold\n{END}\nrest\n"
    assert replace_block(text, "new") == f"intro\n{START}\n\nnew\n\n{END}\nrest\n"
    with pytest.raises(ValueError, match="markers"):
        replace_block("no markers", "new")


def test_readme_is_up_to_date() -> None:
    """Fails if README.md does not show what benchmarks/results/ contains."""
    args = ["--check", "--results", str(REPO / "benchmarks" / "results")]
    assert main([*args, "--readme", str(REPO / "README.md")]) == 0
