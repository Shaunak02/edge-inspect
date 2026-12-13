"""Evaluate a trained YOLO model on the val or test split and write a JSON result file.

    python -m edge_inspect.evaluate --weights models/yolo11n.pt --model-name yolo11n \
        [--split val|test] [--data data/neu_det/neu_det.yaml] [--imgsz 256] [--out <json>]

Model selection uses the val split; the test split is reported once for the chosen model.

Reports mAP50 and mAP50-95 (plus precision/recall), overall and per class, together with what is
needed to reproduce the numbers: ultralytics/torch versions, GPU, git commit, split-list hash,
weights hash and the validation thresholds.

Requires the [train] extra (ultralytics). The JSON-building part does not, so CI unit-tests it.
Exit codes: 0 OK, 2 usage error (missing files or ultralytics not installed).
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.data.split import SPLIT_NAMES

# Ultralytics' validation defaults, passed explicitly so they are recorded in the result.
VAL_CONF = 0.001  # low threshold: mAP integrates over the whole precision/recall curve
VAL_IOU = 0.7  # NMS IoU threshold during validation


class BoxMetrics(Protocol):
    """The subset of ultralytics.utils.metrics.Metric (metrics.box) that is used here.

    Per-class arrays (p, r, ap50, ap) are indexed like ap_class_index: classes without any
    ground-truth instance in the split are absent.
    """

    @property
    def map50(self) -> float: ...
    @property
    def map(self) -> float: ...
    @property
    def mp(self) -> float: ...
    @property
    def mr(self) -> float: ...
    @property
    def p(self) -> Sequence[float]: ...
    @property
    def r(self) -> Sequence[float]: ...
    @property
    def ap50(self) -> Sequence[float]: ...
    @property
    def ap(self) -> Sequence[float]: ...
    @property
    def ap_class_index(self) -> Sequence[int]: ...


def _r(x: float) -> float:
    return round(float(x), 4)


def metrics_to_dict(box: BoxMetrics, class_names: Sequence[str] = CLASS_NAMES) -> dict[str, Any]:
    """Overall and per-class metrics; classes absent from the split get None values."""
    per_class: dict[str, dict[str, float | None]] = {
        name: {"mAP50": None, "mAP50-95": None, "precision": None, "recall": None}
        for name in class_names
    }
    for i, cls in enumerate(box.ap_class_index):
        per_class[class_names[int(cls)]] = {
            "mAP50": _r(box.ap50[i]),
            "mAP50-95": _r(box.ap[i]),
            "precision": _r(box.p[i]),
            "recall": _r(box.r[i]),
        }
    return {
        "overall": {
            "mAP50": _r(box.map50),
            "mAP50-95": _r(box.map),
            "precision": _r(box.mp),
            "recall": _r(box.mr),
        },
        "per_class": per_class,
    }


def check_model_classes(
    model_names: Mapping[int, str], class_names: Sequence[str] = CLASS_NAMES
) -> str | None:
    """Return an error message if the model was not trained on our classes (e.g. COCO weights)."""
    actual = [model_names[i] for i in sorted(model_names)]
    if actual != list(class_names):
        shown = actual[:8] + (["..."] if len(actual) > 8 else [])
        return f"model classes {shown} do not match NEU-DET classes {list(class_names)}"
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def splits_fingerprint(splits_dir: Path) -> str:
    """SHA-256 over the split lists (in train/val/test order): identifies the exact split."""
    h = hashlib.sha256()
    for split in SPLIT_NAMES:
        h.update(f"{split}\n".encode())
        h.update((splits_dir / f"{split}.txt").read_bytes())
    return h.hexdigest()


def git_commit() -> str | None:
    """Current commit hash, suffixed with '-dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}-dirty" if dirty else commit


def default_output(model_name: str, split: str) -> Path:
    """benchmarks/results/train_<model>.json for test (M1 names), train_<model>_val.json for val."""
    suffix = "" if split == "test" else f"_{split}"
    return Path("benchmarks/results") / f"train_{model_name}{suffix}.json"


def build_report(
    *,
    model_name: str,
    split: str,
    metrics: Mapping[str, Any],
    imgsz: int,
    weights: Path,
    splits_dir: Path,
    environment: Mapping[str, Any],
    speed_ms: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "split": split,
        "imgsz": imgsz,
        "val_conf": VAL_CONF,
        "val_iou": VAL_IOU,
        **metrics,
        "speed_ms_per_image": {k: _r(v) for k, v in (speed_ms or {}).items()},
        "weights": {"file": weights.name, "sha256": sha256_file(weights)},
        "splits_sha256": splits_fingerprint(splits_dir),
        "git_commit": git_commit(),
        "environment": dict(environment),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.evaluate",
        description="Evaluate a YOLO model on a NEU-DET split (val or test).",
    )
    p.add_argument("--weights", type=Path, required=True, help="trained weights (best.pt)")
    p.add_argument("--model-name", required=True, help="e.g. yolo11n; used in the output name")
    p.add_argument("--split", choices=("val", "test"), default="test", help="val: model selection")
    p.add_argument("--data", type=Path, default=Path("data/neu_det/neu_det.yaml"))
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default=None, help="e.g. 0 or cpu (default: auto)")
    p.add_argument("--splits-dir", type=Path, default=Path("configs/splits"))
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: benchmarks/results/train_<model>[_val].json",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path, flag in ((args.weights, "--weights"), (args.data, "--data")):
        if not path.is_file():
            print(f"error: {flag} {path} not found", file=sys.stderr)
            return 2
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError:
        print('error: ultralytics not installed; pip install -e ".[train]"', file=sys.stderr)
        return 2

    model = YOLO(str(args.weights))
    problem = check_model_classes(model.names)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    results = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=VAL_CONF,
        iou=VAL_IOU,
        plots=False,
        project="runs/eval",
        name=f"{args.model_name}_{args.split}",
        exist_ok=True,
    )

    cuda = torch.cuda.is_available()
    environment = {
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if cuda else platform.processor() or "cpu",
        "python": platform.python_version(),
    }
    report = build_report(
        model_name=args.model_name,
        split=args.split,
        metrics=metrics_to_dict(results.box),
        imgsz=args.imgsz,
        weights=args.weights,
        splits_dir=args.splits_dir,
        environment=environment,
        speed_ms=results.speed,
    )
    out: Path = args.out or default_output(args.model_name, args.split)
    write_report(report, out)
    overall = report["overall"]
    print(
        f"{args.model_name} ({args.split}): mAP50 {overall['mAP50']}, "
        f"mAP50-95 {overall['mAP50-95']} -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
