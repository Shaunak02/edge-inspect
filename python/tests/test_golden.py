"""tests/golden/ stays consistent with the reference pipeline (CI) and with the model (local)."""

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from edge_inspect.golden import (
    LETTERBOX_CASES,
    SYNTHETIC_DETECTION_CASES,
    synthetic_image,
    verify,
)
from edge_inspect.reference import preprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "tests" / "golden"
MODEL_ONNX = REPO_ROOT / "models" / "yolo11n.onnx"


def manifest() -> Any:
    return json.loads((GOLDEN / "manifest.json").read_text(encoding="utf-8"))


def test_golden_files_match_reference_pipeline() -> None:
    assert verify(GOLDEN) == []


def test_raw_files_have_the_declared_size_and_shape() -> None:
    for case in manifest()["detections"]:
        raw = case["raw"]
        assert raw["shape"] == [1, 10, 1701]
        assert (raw["dtype"], raw["byte_order"]) == ("float32", "little")
        assert (GOLDEN / raw["file"]).stat().st_size == 4 * int(np.prod(raw["shape"]))


def test_no_neu_det_pixels_are_stored() -> None:
    m = manifest()
    for case in m["detections"]:
        assert (case["image"] is None) == (case["source"] != "synthetic"), case["name"]
    stored = {p.relative_to(GOLDEN).as_posix() for p in GOLDEN.rglob("*.png")}
    allowed = {c["image"] for c in m["detections"] if c["image"]}
    allowed |= {c[k] for c in m["letterbox"] for k in ("input", "output")}
    assert stored == allowed


def test_letterbox_inputs_are_reproducible_from_the_generator() -> None:
    cases = {c["name"]: c for c in manifest()["letterbox"]}
    assert list(cases) == [name for name, *_ in LETTERBOX_CASES]
    for i, (name, h, w, gray) in enumerate(LETTERBOX_CASES):
        stored = cv2.imread(str(GOLDEN / cases[name]["input"]), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(stored, synthetic_image(h, w, seed=i, gray=gray)), name


def test_verify_detects_a_changed_raw_output(tmp_path: Path) -> None:
    copy = tmp_path / "golden"
    shutil.copytree(GOLDEN, copy)
    case = next(c for c in manifest()["detections"] if c["expected"]["predict"]["input_space"])
    path = copy / case["raw"]["file"]
    raw = np.frombuffer(path.read_bytes(), dtype="<f4").copy()
    raw[4 * 1701 : 10 * 1701] = 0  # all class scores of the image -> no detections
    path.write_bytes(raw.tobytes())
    assert any(case["name"] in p for p in verify(copy))


@pytest.mark.needs_model
def test_model_reproduces_raw_outputs_of_synthetic_images() -> None:
    from edge_inspect.runners import onnx_runner

    run = onnx_runner(MODEL_ONNX, threads=1)
    cases = [c for c in manifest()["detections"] if c["image"]]
    assert [c["name"] for c in cases] == [name for name, *_ in SYNTHETIC_DETECTION_CASES]
    for case in cases:
        img = cv2.imread(str(GOLDEN / case["image"]), cv2.IMREAD_COLOR)
        x, _ = preprocess(np.asarray(img, dtype=np.uint8))
        stored = np.frombuffer((GOLDEN / case["raw"]["file"]).read_bytes(), dtype="<f4")
        np.testing.assert_allclose(run(x).ravel(), stored, rtol=0, atol=1e-3, err_msg=case["name"])
