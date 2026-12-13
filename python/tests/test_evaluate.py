"""evaluate.py without ultralytics: JSON building is tested with fake metrics."""

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.evaluate import (
    build_report,
    check_model_classes,
    default_output,
    main,
    metrics_to_dict,
    splits_fingerprint,
    write_report,
)


@dataclass
class FakeBox:
    """Shaped like ultralytics' metrics.box; class 3 (pitted_surface) has no instances."""

    map50: float = 0.781234
    map: float = 0.452
    mp: float = 0.7
    mr: float = 0.65
    ap_class_index: Sequence[int] = field(default_factory=lambda: [0, 1, 2, 4, 5])
    ap50: Sequence[float] = field(default_factory=lambda: [0.41, 0.82, 0.93, 0.71, 0.95])
    ap: Sequence[float] = field(default_factory=lambda: [0.15, 0.44, 0.61, 0.35, 0.62])
    p: Sequence[float] = field(default_factory=lambda: [0.5, 0.8, 0.9, 0.7, 0.9])
    r: Sequence[float] = field(default_factory=lambda: [0.4, 0.7, 0.9, 0.6, 0.95])


@pytest.fixture
def splits_dir(tmp_path: Path) -> Path:
    d = tmp_path / "splits"
    d.mkdir()
    for s in ("train", "val", "test"):
        (d / f"{s}.txt").write_text(f"{s}_1.jpg\n", encoding="utf-8")
    return d


def test_metrics_overall_rounded_and_per_class_mapped_by_index() -> None:
    m = metrics_to_dict(FakeBox())
    assert m["overall"] == {"mAP50": 0.7812, "mAP50-95": 0.452, "precision": 0.7, "recall": 0.65}
    assert list(m["per_class"]) == list(CLASS_NAMES)
    assert m["per_class"]["rolled-in_scale"]["mAP50"] == 0.71  # index 3 in arrays, class 4
    assert m["per_class"]["pitted_surface"] == {
        "mAP50": None,
        "mAP50-95": None,
        "precision": None,
        "recall": None,
    }


def test_check_model_classes() -> None:
    assert check_model_classes(dict(enumerate(CLASS_NAMES))) is None
    coco_like = {i: f"class{i}" for i in range(80)}
    message = check_model_classes(coco_like)
    assert message is not None
    assert "do not match" in message
    assert "..." in message
    assert check_model_classes(dict(enumerate(reversed(CLASS_NAMES)))) is not None  # order matters


def test_splits_fingerprint_changes_with_content(splits_dir: Path) -> None:
    before = splits_fingerprint(splits_dir)
    assert before == splits_fingerprint(splits_dir)
    (splits_dir / "test.txt").write_text("test_2.jpg\n", encoding="utf-8")
    assert splits_fingerprint(splits_dir) != before


def test_report_roundtrips_as_json(tmp_path: Path, splits_dir: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake weights")
    report = build_report(
        model_name="yolo11n",
        split="test",
        metrics=metrics_to_dict(FakeBox()),
        imgsz=256,
        weights=weights,
        splits_dir=splits_dir,
        environment={"ultralytics": "8.4.236"},
        speed_ms={"inference": 1.23456},
    )
    out = tmp_path / "results" / "train_yolo11n.json"
    write_report(report, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["model"] == "yolo11n"
    assert loaded["split"] == "test"
    assert loaded["overall"]["mAP50"] == 0.7812
    assert loaded["weights"]["file"] == "best.pt"
    assert len(loaded["weights"]["sha256"]) == 64
    assert loaded["speed_ms_per_image"] == {"inference": 1.2346}
    assert b"\r\n" not in out.read_bytes()


def test_default_output_keeps_m1_name_for_test_and_suffixes_val() -> None:
    assert default_output("yolo11n", "test") == Path("benchmarks/results/train_yolo11n.json")
    assert default_output("yolo11s", "val") == Path("benchmarks/results/train_yolo11s_val.json")


def test_main_rejects_unknown_split() -> None:
    with pytest.raises(SystemExit):
        main(["--weights", "w.pt", "--model-name", "x", "--split", "train"])


def test_main_missing_weights_is_usage_error(tmp_path: Path) -> None:
    assert main(["--weights", str(tmp_path / "nope.pt"), "--model-name", "x"]) == 2


def test_main_without_ultralytics_is_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    weights, data = tmp_path / "best.pt", tmp_path / "d.yaml"
    weights.write_bytes(b"x")
    data.write_text("names: {}\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # makes `import ultralytics` fail
    argv = ["--weights", str(weights), "--data", str(data), "--model-name", "x"]
    assert main(argv) == 2
    assert "[train]" in capsys.readouterr().err
