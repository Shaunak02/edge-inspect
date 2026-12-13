"""Parity of the ONNX model with PyTorch, and of the reference pipeline with Ultralytics.

    python -m edge_inspect.parity [--weights models/yolo11n.pt] [--onnx models/yolo11n.onnx]
        [--data data/neu_det] [--out benchmarks/results/parity_onnx.json]

Inputs: the test split, plus padded crops of its first images (NEU-DET images are square, so
letterbox padding is otherwise never exercised). All runs on CPU. Four checks:

1. raw outputs: PyTorch vs ONNX Runtime on identical input tensors; max/mean |diff| reported
   separately for box rows (pixels) and score rows (probabilities). Informational.
2. detections: reference decode + NMS on both raw outputs (predict thresholds). Every detection
   must have a partner with the same class, IoU > 0.99 and |score diff| < 1e-3.
3. mAP: Ultralytics val (default settings) of the .pt and of the .onnx on the test split;
   |diff| < 0.002. For NEU-DET's square images val feeds exactly the engine's input (256 + 16 px
   border = 288). The .pt without the border (rect=False, plain 256) is recorded for comparison.
4. reference vs Ultralytics: our full pipeline vs Ultralytics' own building blocks in val order
   (LetterBox to 256, LetterBox to 288 without scaling = border, /255, non_max_suppression,
   scale_boxes with ratio_pad), both on ONNX Runtime outputs; same matching rule as 2.
   (Ultralytics' predict cannot add a fixed border, so it is not used here.)

A detection without a partner is tolerated only if its score is within the score tolerance of
the confidence threshold (it can legitimately fall on either side). Exit codes: 0 all checks
pass, 1 a check fails, 2 usage error. Needs the [train] and [export] extras.
"""

import argparse
import json
import platform
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from edge_inspect.evaluate import VAL_CONF, VAL_IOU, git_commit, sha256_file
from edge_inspect.reference import (
    CONTENT_SIZE,
    INPUT_SIZE,
    PREDICT_CONF,
    PREDICT_IOU,
    PREDICT_MAX_DET,
    Detections,
    box_iou,
    decode,
    nms,
    preprocess,
    unletterbox,
)

IOU_MIN = 0.99  # matched detections must overlap more than this
SCORE_TOL = 1e-3  # and differ in score by less than this
MAP_TOL = 0.002  # |mAP(onnx) - mAP(pytorch)| must be below this
N_CROPPED = 10  # test images also checked as two non-square crops each

U8 = npt.NDArray[np.uint8]


@dataclass
class MatchSummary:
    """Accumulated result of matching detections A against B over many images."""

    conf: float
    detections_a: int = 0
    detections_b: int = 0
    matched: int = 0
    min_iou: float = 1.0
    max_score_diff: float = 0.0
    low_iou_failures: int = 0
    unmatched: list[dict[str, Any]] = field(default_factory=list)

    def add(self, image: str, a: Detections, b: Detections) -> None:
        self.detections_a += len(a)
        self.detections_b += len(b)
        pairs, only_a, only_b = match_detections(a, b)
        for i, j, iou in pairs:
            self.matched += 1
            self.min_iou = min(self.min_iou, iou)
            self.max_score_diff = max(self.max_score_diff, abs(float(a.scores[i] - b.scores[j])))
            if iou <= IOU_MIN:
                self.low_iou_failures += 1
        for side, dets, idx in (("a", a, only_a), ("b", b, only_b)):
            for k in idx:
                self.unmatched.append(
                    {
                        "image": image,
                        "side": side,
                        "class_id": int(dets.class_ids[k]),
                        "score": round(float(dets.scores[k]), 6),
                        "near_conf": bool(abs(float(dets.scores[k]) - self.conf) < SCORE_TOL),
                    }
                )

    @property
    def passed(self) -> bool:
        return (
            self.low_iou_failures == 0
            and self.max_score_diff < SCORE_TOL
            and all(u["near_conf"] for u in self.unmatched)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "conf": self.conf,
            "detections_a": self.detections_a,
            "detections_b": self.detections_b,
            "matched": self.matched,
            "min_iou": round(self.min_iou, 6),
            "max_score_diff": float(f"{self.max_score_diff:.3e}"),
            "failures_low_iou": self.low_iou_failures,
            "unmatched": self.unmatched,
            "pass": self.passed,
        }


def match_detections(
    a: Detections, b: Detections
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Pair each detection of A (by descending score) with the unused same-class detection of B
    that overlaps it most. Returns (pairs (i, j, iou), unmatched A indices, unmatched B indices).
    A detection with no overlapping same-class partner (IoU 0) stays unmatched.
    """
    used = np.zeros(len(b), dtype=bool)
    pairs: list[tuple[int, int, float]] = []
    only_a: list[int] = []
    for i in np.argsort(-a.scores, kind="stable"):
        candidates = np.flatnonzero((b.class_ids == a.class_ids[i]) & ~used)
        if len(candidates) == 0:
            only_a.append(int(i))
            continue
        ious = box_iou(a.boxes[i], b.boxes[candidates])
        best = int(np.argmax(ious))
        if ious[best] <= 0:
            only_a.append(int(i))
            continue
        used[candidates[best]] = True
        pairs.append((int(i), int(candidates[best]), float(ious[best])))
    return pairs, only_a, [int(j) for j in np.flatnonzero(~used)]


@dataclass
class DiffStats:
    """Running max and mean of |a - b|."""

    max_abs: float = 0.0
    total: float = 0.0
    count: int = 0

    def add(self, a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> None:
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if d.size:
            self.max_abs = max(self.max_abs, float(d.max()))
            self.total += float(d.sum())
            self.count += d.size

    def to_dict(self) -> dict[str, float]:
        mean = self.total / self.count if self.count else 0.0
        return {"max_abs": float(f"{self.max_abs:.3e}"), "mean_abs": float(f"{mean:.3e}")}


def map_check(pytorch: Mapping[str, float], onnx: Mapping[str, float]) -> dict[str, Any]:
    diff = {k: round(abs(onnx[k] - pytorch[k]), 6) for k in pytorch}
    return {
        "pytorch": dict(pytorch),
        "onnx": dict(onnx),
        "abs_diff": diff,
        "tolerance": MAP_TOL,
        "pass": all(d < MAP_TOL for d in diff.values()),
    }


def parity_inputs(images_dir: Path, n_cropped: int = N_CROPPED) -> Iterator[tuple[str, U8]]:
    """Test images (BGR, as cv2.imread IMREAD_COLOR), then two non-square crops of the first few."""
    import cv2

    paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    if not paths:
        raise FileNotFoundError(f"no images in {images_dir}")
    for p in paths:
        yield p.name, np.asarray(cv2.imread(str(p), cv2.IMREAD_COLOR), dtype=np.uint8)
    for p in paths[:n_cropped]:
        img = np.asarray(cv2.imread(str(p), cv2.IMREAD_COLOR), dtype=np.uint8)
        h, w = img.shape[:2]
        yield f"{p.name}[wide]", np.ascontiguousarray(img[h // 10 : h - h // 4, :])
        yield f"{p.name}[tall]", np.ascontiguousarray(img[:, w // 8 : w - w // 3])


def _ultralytics_blocks(img: U8, run_onnx: Any) -> Detections:
    """Ultralytics' own preprocessing and postprocessing around the ONNX model, in val order."""
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    to_content = LetterBox(CONTENT_SIZE, auto=False)
    add_border = LetterBox(INPUT_SIZE, auto=False, scaleup=False)  # val's LetterBox(batch shape)
    p1 = to_content.get_params({"img": img})
    content = to_content(image=img)
    p2 = add_border.get_params({"img": content})
    canvas = add_border(image=content)
    x = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1)[::-1]))[None]
    x = x.float().div_(255)  # as BasePredictor._normalize_batch
    out = torch.from_numpy(run_onnx(x.numpy()))
    det = non_max_suppression(out, PREDICT_CONF, PREDICT_IOU, max_det=PREDICT_MAX_DET)[0]
    h, w = img.shape[:2]
    new_w, new_h = p1["new_unpad"]
    ratio_pad = ((new_h / h, new_w / w), (p1["left"] + p2["left"], p1["top"] + p2["top"]))
    boxes = scale_boxes((INPUT_SIZE, INPUT_SIZE), det[:, :4].clone(), (h, w), ratio_pad=ratio_pad)
    return Detections(
        boxes=np.asarray(boxes.numpy(), dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(det[:, 4].numpy(), dtype=np.float32),
        class_ids=np.asarray(det[:, 5].numpy(), dtype=np.int64),
    )


def _val_metrics(model_path: Path, data_yaml: Path, *, rect: bool) -> dict[str, float]:
    from ultralytics import YOLO

    results = YOLO(str(model_path), task="detect").val(
        data=str(data_yaml),
        split="test",
        imgsz=256,
        batch=32,
        device="cpu",
        conf=VAL_CONF,
        iou=VAL_IOU,
        rect=rect,
        plots=False,
        verbose=False,
        project="runs/parity",
        name=f"{model_path.suffix.lstrip('.')}_rect{int(rect)}",
        exist_ok=True,
    )
    return {
        "mAP50": round(float(results.box.map50), 6),
        "mAP50-95": round(float(results.box.map), 6),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.parity",
        description="Check ONNX vs PyTorch and reference vs Ultralytics on the test split.",
    )
    p.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    p.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    p.add_argument("--data", type=Path, default=Path("data/neu_det"))
    p.add_argument("--out", type=Path, default=Path("benchmarks/results/parity_onnx.json"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_yaml = args.data / "neu_det.yaml"
    for path, flag in ((args.weights, "--weights"), (args.onnx, "--onnx"), (data_yaml, "--data")):
        if not path.is_file():
            print(f"error: {flag}: {path} not found", file=sys.stderr)
            return 2
    try:
        import onnxruntime
        import torch
        import ultralytics

        from edge_inspect.runners import onnx_runner, torch_runner
    except ImportError as e:
        print(f'error: {e.name} missing; pip install -e ".[train,export]"', file=sys.stderr)
        return 2

    run_onnx = onnx_runner(args.onnx)
    run_torch = torch_runner(args.weights)
    box_diff, score_diff = DiffStats(), DiffStats()
    torch_vs_onnx = MatchSummary(conf=PREDICT_CONF)
    ref_vs_ultra = MatchSummary(conf=PREDICT_CONF)
    n_inputs = 0

    for name, img in parity_inputs(args.data / "images" / "test"):
        n_inputs += 1
        x, info = preprocess(img)
        raw_t, raw_o = run_torch(x)[0], run_onnx(x)[0]
        box_diff.add(raw_t[:4], raw_o[:4])
        score_diff.add(raw_t[4:], raw_o[4:])
        dets_t = nms(decode(raw_t, PREDICT_CONF), PREDICT_IOU, PREDICT_MAX_DET)
        dets_o = nms(decode(raw_o, PREDICT_CONF), PREDICT_IOU, PREDICT_MAX_DET)
        torch_vs_onnx.add(name, dets_t, dets_o)
        ours = Detections(unletterbox(dets_o.boxes, info), dets_o.scores, dets_o.class_ids)
        ref_vs_ultra.add(name, ours, _ultralytics_blocks(img, run_onnx))

    maps = map_check(
        _val_metrics(args.weights, data_yaml, rect=True),
        _val_metrics(args.onnx, data_yaml, rect=True),
    )
    maps["input"] = (
        "288 x 288: letterbox 256 + 16 px border (Ultralytics val default, as the engine)"
    )
    maps["pytorch_plain_256_no_border"] = _val_metrics(args.weights, data_yaml, rect=False)
    checks = {
        "raw_outputs": {
            "inputs": n_inputs,
            "box_rows_px": box_diff.to_dict(),
            "score_rows": score_diff.to_dict(),
        },
        "detections_pytorch_vs_onnx": {"a": "pytorch", "b": "onnx", **torch_vs_onnx.to_dict()},
        "map_pytorch_vs_onnx": maps,
        "reference_vs_ultralytics": {
            "a": "reference (onnxruntime)",
            "b": "ultralytics building blocks (LetterBox x2, non_max_suppression, scale_boxes)",
            **ref_vs_ultra.to_dict(),
        },
    }
    passed = torch_vs_onnx.passed and maps["pass"] and ref_vs_ultra.passed
    report = {
        "pass": passed,
        "criteria": {
            "iou_min": IOU_MIN,
            "score_tol": SCORE_TOL,
            "map_tol": MAP_TOL,
            "predict_thresholds": {"conf": PREDICT_CONF, "iou": PREDICT_IOU},
        },
        "inputs": {
            "split": "test",
            "images": n_inputs - 2 * N_CROPPED,
            "padded_crops": 2 * N_CROPPED,
        },
        **checks,
        "onnx": {"file": args.onnx.name, "sha256": sha256_file(args.onnx)},
        "weights": {"file": args.weights.name, "sha256": sha256_file(args.weights)},
        "environment": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__,
            "device": platform.processor() or "cpu",
            "python": platform.python_version(),
        },
        "git_commit": git_commit(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    raw = checks["raw_outputs"]
    print(
        f"raw outputs ({n_inputs} inputs): boxes {raw['box_rows_px']}, scores {raw['score_rows']}"
    )
    for key in ("detections_pytorch_vs_onnx", "reference_vs_ultralytics"):
        c = checks[key]
        print(
            f"{key}: {c['matched']} matched of {c['detections_a']}/{c['detections_b']}, "
            f"min IoU {c['min_iou']}, max score diff {c['max_score_diff']}, "
            f"unmatched {len(c['unmatched'])} -> {'PASS' if c['pass'] else 'FAIL'}"
        )
    print(f"mAP: {maps['pytorch']} vs {maps['onnx']} -> {'PASS' if maps['pass'] else 'FAIL'}")
    print(f"{'PASS' if passed else 'FAIL'} -> {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
