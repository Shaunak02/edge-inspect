"""mAP of a model file, or of a run of the C++ engine, on a NEU-DET split.

    python -m edge_inspect.accuracy --onnx models/yolo11n.int8.onnx --split val
    python -m edge_inspect.accuracy --run cpu.json gpu.json --split test [--out report.json]

--onnx runs the Python reference pipeline (reference.py, ONNX Runtime on the CPU) on each model
file. --run scores the detections that `edge_inspect --json` runs wrote; they must use the
validation thresholds (--conf 0.001 --iou 0.7 --max-det 300) and contain every image of the split.
The metric is defined in metrics.py. Exit codes: 0 OK, 2 usage error.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from edge_inspect.evaluate import VAL_CONF, VAL_IOU
from edge_inspect.metrics import ImageEval, load_ground_truth, summarize

VAL_MAX_DET = 300  # Ultralytics' validation default
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def split_images(data: Path, split: str) -> list[Path]:
    images = sorted(p for p in (data / "images" / split).iterdir() if p.suffix in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"no images in {data / 'images' / split}")
    return images


def image_eval(image: Path, data: Path, split: str, rows: Sequence[Sequence[float]]) -> ImageEval:
    """Ground truth of one image plus predictions given as rows [x1, y1, x2, y2, score, class]."""
    with Image.open(image) as im:
        width, height = im.size
    gt_boxes, gt_classes = load_ground_truth(
        data / "labels" / split / f"{image.stem}.txt", width, height
    )
    pred = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    return ImageEval(gt_boxes, gt_classes, pred[:, :4], pred[:, 4], pred[:, 5].astype(np.int64))


def evaluate_onnx(onnx: Path, data: Path, split: str) -> list[ImageEval]:
    """Python reference pipeline at the validation thresholds."""
    import cv2

    from edge_inspect.reference import detect
    from edge_inspect.runners import onnx_runner

    run = onnx_runner(onnx)
    result = []
    for path in split_images(data, split):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {path}")
        d = detect(
            np.asarray(img, dtype=np.uint8), run, conf=VAL_CONF, iou=VAL_IOU, max_det=VAL_MAX_DET
        )
        rows = np.column_stack([d.boxes, d.scores, d.class_ids]).tolist()
        result.append(image_eval(path, data, split, rows))
    return result


def evaluate_run(run: dict[str, Any], data: Path, split: str) -> list[ImageEval]:
    """Detections of an edge_inspect --json run."""
    expected = {"conf": VAL_CONF, "iou": VAL_IOU, "max_det": VAL_MAX_DET}
    for key, value in expected.items():
        if not np.isclose(run[key], value):
            raise ValueError(f"the run used {key} {run[key]}; mAP needs {value} (see --help)")
    by_name = {image["file"]: image["detections"] for image in run["images"]}
    images = split_images(data, split)
    missing = [p.name for p in images if p.name not in by_name]
    if missing:
        raise ValueError(f"the run lacks {len(missing)} image(s) of the split, e.g. {missing[0]}")
    return [image_eval(p, data, split, by_name[p.name]) for p in images]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.accuracy",
        description="mAP of model files or of edge_inspect --json runs on a NEU-DET split.",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path, nargs="+", help="model files (Python pipeline)")
    source.add_argument("--run", type=Path, nargs="+", help="result files of edge_inspect --json")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--data", type=Path, default=Path("data/neu_det"))
    p.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    p.add_argument("--device", default="", help="device name for the report, e.g. Tesla T4")
    return p


def score(args: argparse.Namespace, path: Path) -> dict[str, Any]:
    if args.onnx:
        if not path.is_file():
            raise ValueError(f"--onnx {path} not found")
        images = evaluate_onnx(path, args.data, args.split)
        source = {"engine": "python-reference (onnxruntime-cpu)", "model": path.name}
    else:
        run = json.loads(path.read_text("utf-8"))
        images = evaluate_run(run, args.data, args.split)
        source = {"engine": run["backend"], "model": run["model"]}
    return {**source, **summarize(images)}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = []
    try:
        for path in args.onnx or args.run:
            r = score(args, path)
            print(f"{r['engine']:36s} {r['model']:20s} ({args.split}): ", end="")
            print(f"mAP50 {r['mAP50']:.4f}, mAP50-95 {r['mAP50-95']:.4f}")
            results.append(r)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.out:
        report = {
            "format_version": 1,
            "device": args.device,
            "split": args.split,
            "results": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
