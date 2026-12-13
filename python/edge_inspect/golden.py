"""Golden files for the C++ engine tests (tests/golden/, format in tests/golden/README.md).

    python -m edge_inspect.golden [--onnx models/yolo11n.onnx] [--data data/neu_det]
        [--out tests/golden]

Three kinds of cases, all produced by the reference pipeline (reference.py):
- letterbox: synthetic images -> expected 288 x 288 canvas (preprocessing, no model needed)
- detections from NEU-DET test images: raw ONNX output + expected detections. NO image pixels
  (NEU-DET's licence is unclear); the C++ test feeds the raw output to its postprocessing.
- detections from synthetic images: image + raw output + expected detections, so the C++ engine
  can also be checked end to end (needs the model, so local only).

verify() recomputes everything that does not need the model from the stored inputs; CI runs it,
so the golden files can never drift from the reference pipeline.
Generating needs the model, the prepared dataset and the [export] extra; verifying only cv2.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.evaluate import VAL_CONF, VAL_IOU, sha256_file
from edge_inspect.reference import (
    BORDER,
    CONTENT_SIZE,
    PREDICT_CONF,
    PREDICT_IOU,
    PREDICT_MAX_DET,
    Detections,
    LetterboxInfo,
    decode,
    letterbox,
    nms,
    preprocess,
    unletterbox,
)

FORMAT_VERSION = 1
VAL_MAX_DET = 300
THRESHOLDS = {
    "predict": {"conf": PREDICT_CONF, "iou": PREDICT_IOU, "max_det": PREDICT_MAX_DET},
    "val": {"conf": VAL_CONF, "iou": VAL_IOU, "max_det": VAL_MAX_DET},
}
# (name, height, width, grayscale): square NEU-like, both padding directions, a half-to-even
# rounding case, a 1-pixel-high image, an image that needs no resize, and odd padding.
LETTERBOX_CASES = [
    ("square_200_gray", 200, 200, True),
    ("wide_100x200", 100, 200, False),
    ("tall_300x120", 300, 120, False),
    ("round_half_even_512x5", 512, 5, False),  # scale 0.5: 2.5 -> 2 (std::round gives 3)
    ("thin_1x999", 1, 999, False),
    ("exact_256", 256, 256, False),
    ("odd_pad_101x256_gray", 101, 256, True),
]
SYNTHETIC_DETECTION_CASES = [
    ("synthetic_scratches_200", 200, 200),
    ("synthetic_wide_150x220", 150, 220),
]

U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]


def synthetic_image(h: int, w: int, seed: int, gray: bool) -> U8:
    """Deterministic test pattern: gradient + 7 px checkerboard + a filled rectangle.

    High-frequency content makes off-by-one resize or padding errors visible; no randomness
    beyond the seeded rectangle, so PNGs stay small.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 40 + 150 * (xx / max(w - 1, 1)) * 0.6 + 150 * (yy / max(h - 1, 1)) * 0.4
    base = base // 16 * 16  # quantized gradient: compresses well, still many distinct edges
    checker = ((xx // 7 + yy // 7) % 2) * 30
    img: U8 = np.clip(base + checker, 0, 255).astype(np.uint8)
    y0, x0 = int(rng.integers(0, max(h // 2, 1))), int(rng.integers(0, max(w // 2, 1)))
    img[y0 : y0 + max(h // 4, 1), x0 : x0 + max(w // 4, 1)] = 230
    if gray:
        return img
    bgr: U8 = np.stack([img, np.roll(img, 3, axis=1), 255 - img], axis=2)  # distinct channels
    return np.ascontiguousarray(bgr)


def synthetic_defect_image(h: int, w: int, seed: int) -> U8:
    """Grayscale steel-like texture with a few dark scratch-like lines (BGR, 3 equal channels)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    texture = 120 + 12 * np.sin(xx / 3.0) * np.cos(yy / 5.0)
    img = np.clip(texture, 0, 255).astype(np.uint8)
    for _ in range(3):
        x = int(rng.integers(w // 8, w - w // 8))
        y0, y1 = sorted(int(v) for v in rng.integers(0, h, 2))
        cv2.line(img, (x, y0), (x + int(rng.integers(-8, 9)), y1 + h // 4), 40, 2)
    bgr: U8 = np.ascontiguousarray(np.asarray(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), np.uint8))
    return bgr


def _det_rows(d: Detections) -> list[list[float]]:
    """[x1, y1, x2, y2, score, class_id] per detection; floats are exact float32 values."""
    return [
        [*(float(v) for v in box), float(score), int(cls)]
        for box, score, cls in zip(d.boxes, d.scores, d.class_ids, strict=True)
    ]


def _info_dict(info: LetterboxInfo) -> dict[str, int]:
    return {k: int(getattr(info, k)) for k in LetterboxInfo.__dataclass_fields__}


def expected_detections(raw: F32, info: LetterboxInfo) -> dict[str, Any]:
    """Reference results for one raw output [1, 4 + nc, A] at predict and val thresholds."""
    out: dict[str, Any] = {}
    for name, t in THRESHOLDS.items():
        kept = nms(decode(raw[0], float(t["conf"])), float(t["iou"]), int(t["max_det"]))
        entry: dict[str, Any] = {**t, "input_space": _det_rows(kept)}
        if name == "predict":
            original = Detections(unletterbox(kept.boxes, info), kept.scores, kept.class_ids)
            entry["original_space"] = _det_rows(original)
        out[name] = entry
    return out


def _write_bin(path: Path, array: F32) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return {"dtype": "float32", "byte_order": "little", "shape": list(array.shape)}


def _read_bin(path: Path, shape: Sequence[int]) -> F32:
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape).astype(np.float32)


def _write_png(path: Path, img: U8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")


def _read_png(path: Path) -> U8:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"could not read {path}")
    return np.asarray(img, dtype=np.uint8)


def pick_neu_images(images_dir: Path, run_model: Any) -> list[Path]:
    """Per class, the first test image (sorted by name) with >= 2 predict detections (else >= 1).

    Several detections per image give NMS and the matching something to do.
    """
    picked: list[Path] = []
    for cls in CLASS_NAMES:
        candidates = sorted(images_dir.glob(f"{cls}_*.jpg"))
        fallback = None
        for p in candidates:
            x, _ = preprocess(np.asarray(cv2.imread(str(p), cv2.IMREAD_COLOR), dtype=np.uint8))
            n = len(nms(decode(run_model(x)[0])))
            if n >= 2:
                picked.append(p)
                break
            if n == 1 and fallback is None:
                fallback = p
        else:
            if fallback is not None:
                picked.append(fallback)
    return picked


def generate(onnx_path: Path, data_dir: Path, out: Path) -> dict[str, Any]:
    from edge_inspect.runners import onnx_runner

    run = onnx_runner(onnx_path, threads=1)
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "generated_by": "python -m edge_inspect.golden",
        "model": {"file": onnx_path.name, "sha256": sha256_file(onnx_path)},
        "preprocess": {"letterbox_size": CONTENT_SIZE, "border": BORDER},
        "letterbox": [],
        "detections": [],
    }
    for i, (name, h, w, gray) in enumerate(LETTERBOX_CASES):
        img = synthetic_image(h, w, seed=i, gray=gray)
        canvas, info = letterbox(img, CONTENT_SIZE, BORDER)
        _write_png(out / "letterbox" / f"{name}.in.png", img)
        _write_png(out / "letterbox" / f"{name}.out.png", canvas)
        manifest["letterbox"].append(
            {
                "name": name,
                "input": f"letterbox/{name}.in.png",
                "input_shape": list(img.shape),
                "output": f"letterbox/{name}.out.png",
                "output_shape": list(canvas.shape),
                "info": _info_dict(info),
            }
        )

    sources: list[tuple[str, str, U8, bool]] = []
    for p in pick_neu_images(data_dir / "images" / "test", run):
        img = np.asarray(cv2.imread(str(p), cv2.IMREAD_COLOR), dtype=np.uint8)
        sources.append((f"neu_{p.stem}", f"NEU-DET test image {p.name}", img, False))
    for i, (name, h, w) in enumerate(SYNTHETIC_DETECTION_CASES):
        sources.append((name, "synthetic", synthetic_defect_image(h, w, seed=100 + i), True))

    for name, source, img, store_image in sources:
        x, info = preprocess(img)
        raw = run(x)
        case: dict[str, Any] = {
            "name": name,
            "source": source,
            "image": None,
            "raw": {"file": f"detections/{name}.raw.bin"},
            "info": _info_dict(info),
        }
        case["raw"].update(_write_bin(out / case["raw"]["file"], raw))
        if store_image:
            case["image"] = f"images/{name}.png"
            _write_png(out / case["image"], img)
        case["expected"] = expected_detections(raw, info)
        manifest["detections"].append(case)

    (out / "manifest.json").write_text(_dumps(manifest), encoding="utf-8", newline="\n")
    return manifest


def _dumps(obj: Any) -> str:
    """Indented JSON with arrays of plain numbers on one line (one detection per line)."""
    text = json.dumps(obj, indent=1)
    flat = re.sub(
        r"\[\s*((?:-?[\d.eE+-]+,\s*)*-?[\d.eE+-]+)\s*\]",
        lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]",
        text,
    )
    return flat + "\n"


def _same_rows(actual: list[list[float]], expected: list[list[float]]) -> bool:
    a = np.asarray(actual, dtype=np.float32).reshape(-1, 6)
    e = np.asarray(expected, dtype=np.float32).reshape(-1, 6)
    return a.shape == e.shape and bool(np.array_equal(a, e))


def verify(golden_dir: Path) -> list[str]:
    """Recompute every model-free expectation from the stored inputs; return the problems."""
    manifest: Mapping[str, Any] = json.loads((golden_dir / "manifest.json").read_text("utf-8"))
    problems: list[str] = []
    if manifest["format_version"] != FORMAT_VERSION:
        problems.append(f"format_version {manifest['format_version']} != {FORMAT_VERSION}")
    for case in manifest["letterbox"]:
        img = _read_png(golden_dir / case["input"])
        canvas, info = letterbox(img, CONTENT_SIZE, BORDER)
        if list(img.shape) != case["input_shape"]:
            problems.append(f"{case['name']}: input shape {img.shape}")
        if not np.array_equal(canvas, _read_png(golden_dir / case["output"])):
            problems.append(f"{case['name']}: letterbox canvas differs")
        if _info_dict(info) != case["info"]:
            problems.append(f"{case['name']}: letterbox info {_info_dict(info)}")
    for case in manifest["detections"]:
        raw = _read_bin(golden_dir / case["raw"]["file"], case["raw"]["shape"])
        info = LetterboxInfo(**case["info"])
        expected = expected_detections(raw, info)
        for t in THRESHOLDS:
            for space in ("input_space", "original_space"):
                if space in case["expected"][t] and not _same_rows(
                    expected[t][space], case["expected"][t][space]
                ):
                    problems.append(f"{case['name']}: {t} {space} detections differ")
        if case["image"] is not None:
            img = _read_png(golden_dir / case["image"])
            if case["source"] != "synthetic":
                problems.append(f"{case['name']}: only synthetic images may be stored")
            _, info2 = preprocess(img)
            if _info_dict(info2) != case["info"]:
                problems.append(f"{case['name']}: image letterbox info differs")
    return problems


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.golden",
        description="Write golden files for the C++ engine tests.",
    )
    p.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    p.add_argument("--data", type=Path, default=Path("data/neu_det"))
    p.add_argument("--out", type=Path, default=Path("tests/golden"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path, flag in ((args.onnx, "--onnx"), (args.data / "images" / "test", "--data")):
        if not path.exists():
            print(f"error: {flag}: {path} not found", file=sys.stderr)
            return 2
    manifest = generate(args.onnx, args.data, args.out)
    problems = verify(args.out)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    n_det = sum(len(c["expected"]["predict"]["input_space"]) for c in manifest["detections"])
    print(
        f"{len(manifest['letterbox'])} letterbox cases, {len(manifest['detections'])} detection "
        f"cases ({n_det} detections at predict thresholds) -> {args.out}"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
