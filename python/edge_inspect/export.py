"""Export trained YOLO weights to ONNX for the C++ engine and describe the result in model.json.

    python -m edge_inspect.export --weights models/yolo11n.pt [--imgsz 288] [--opset 17]

The model input is 288 x 288: the image is letterboxed to 256 (the training size) and framed by a
16 px border (docs/model_io.md, decisions.md M2b).

Steps:
1. Ultralytics export with dynamic=True, simplify=True (onnxslim) and nms=False. Ultralytics can
   only make batch, height and width dynamic together.
2. Fix height and width to imgsz and slim again: the anchor-grid arithmetic that depended on H/W
   (Shape/Range/Expand) folds into constants, leaving only the batch dimension dynamic.
3. onnx.checker (full check), our own I/O contract check (docs/model_io.md), and an ONNX Runtime
   run at batch 1 and batch 4 (batch 4 must equal four batch-1 runs).
4. Write models/model.json: hashes, opset, I/O names/shapes/dtypes, classes and library versions.

Requires the [train] and [export] extras. The graph-level helpers only need onnx (CI tests them).
Exit codes: 0 OK, 1 the exported graph violates the contract, 2 usage error.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.evaluate import check_model_classes, git_commit, sha256_file
from edge_inspect.reference import BORDER, CONTENT_SIZE, INPUT_SIZE, PAD_VALUE

OPSET = 17  # supported by ONNX Runtime, OpenVINO and TensorRT 10 (parser: opsets 9-20)
DETECT_STRIDES = (8, 16, 32)  # YOLO11 detect head: P3, P4, P5
INPUT_NAME = "images"
OUTPUT_NAME = "output0"
BATCH_DIM = "batch"
FORBIDDEN_OPS = frozenset({"NonMaxSuppression", "TopK"})  # NMS must stay outside the graph


def num_anchors(imgsz: int, strides: Sequence[int] = DETECT_STRIDES) -> int:
    """Anchor points of the detect head: one per grid cell per stride (1344 for 256 px)."""
    for s in strides:
        if imgsz % s:
            raise ValueError(f"imgsz {imgsz} is not a multiple of stride {s}")
    return sum((imgsz // s) ** 2 for s in strides)


def _dims(value_info: onnx.ValueInfoProto) -> list[int | str]:
    """Shape as a list: int for fixed dims, the name for symbolic ones ('' if unnamed)."""
    return [
        d.dim_value if d.HasField("dim_value") else d.dim_param
        for d in value_info.type.tensor_type.shape.dim
    ]


def _dtype(value_info: onnx.ValueInfoProto) -> str:
    return str(onnx.helper.tensor_dtype_to_np_dtype(value_info.type.tensor_type.elem_type))


def fix_spatial_dims(model: onnx.ModelProto, imgsz: int, anchors: int) -> None:
    """Make the input [batch, C, imgsz, imgsz] and the output [batch, K, anchors], in place."""
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    in_dims[2].dim_value = imgsz
    in_dims[3].dim_value = imgsz
    out_dims = model.graph.output[0].type.tensor_type.shape.dim
    out_dims[2].dim_value = anchors


def describe_io(model: onnx.ModelProto) -> dict[str, list[dict[str, Any]]]:
    """Names, shapes and dtypes of the graph inputs and outputs."""
    return {
        kind: [{"name": v.name, "shape": _dims(v), "dtype": _dtype(v)} for v in values]
        for kind, values in (("inputs", model.graph.input), ("outputs", model.graph.output))
    }


def opset_version(model: onnx.ModelProto) -> int:
    return int(next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")))


def check_contract(
    model: onnx.ModelProto, *, imgsz: int, num_classes: int, opset: int
) -> list[str]:
    """Problems that would break the C++ engine's assumptions (docs/model_io.md); [] if none."""
    problems: list[str] = []
    io = describe_io(model)
    expected = {
        "inputs": [{"name": INPUT_NAME, "shape": [BATCH_DIM, 3, imgsz, imgsz], "dtype": "float32"}],
        "outputs": [
            {
                "name": OUTPUT_NAME,
                "shape": [BATCH_DIM, 4 + num_classes, num_anchors(imgsz)],
                "dtype": "float32",
            }
        ],
    }
    for kind in ("inputs", "outputs"):
        if io[kind] != expected[kind]:
            problems.append(f"{kind} {io[kind]} != expected {expected[kind]}")
    if (actual := opset_version(model)) != opset:
        problems.append(f"opset {actual} != {opset}")
    if found := sorted({n.op_type for n in model.graph.node} & FORBIDDEN_OPS):
        problems.append(f"graph contains {found}: NMS must not be in the graph")
    return problems


def build_manifest(
    *,
    onnx_path: Path,
    weights: Path,
    model: onnx.ModelProto,
    imgsz: int,
    class_names: Sequence[str],
    versions: Mapping[str, str],
) -> dict[str, Any]:
    io = describe_io(model)
    return {
        "onnx": {"file": onnx_path.name, "sha256": sha256_file(onnx_path)},
        "weights": {"file": weights.name, "sha256": sha256_file(weights)},
        "opset": opset_version(model),
        "ir_version": model.ir_version,
        "imgsz": imgsz,
        "preprocess": {
            "letterbox_size": CONTENT_SIZE,
            "border": BORDER,
            "pad_value": PAD_VALUE,
            "channel_order": "RGB",
            "scale": "x / 255",
        },
        "strides": list(DETECT_STRIDES),
        "num_anchors": num_anchors(imgsz),
        "input": io["inputs"][0],
        "output": io["outputs"][0],
        "output_layout": "per anchor: cx, cy, w, h (input px), then one sigmoid score per class",
        "nms_in_graph": False,
        "class_names": list(class_names),
        "versions": dict(versions),
        "git_commit": git_commit(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.export",
        description="Export YOLO weights to ONNX (batch-dynamic, no NMS) and write model.json.",
    )
    p.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    p.add_argument("--imgsz", type=int, default=INPUT_SIZE, help="model input size")
    p.add_argument("--opset", type=int, default=OPSET)
    p.add_argument(
        "--manifest", type=Path, default=None, help="default: model.json next to the weights"
    )
    return p


def _verify_with_onnxruntime(path: Path, imgsz: int) -> tuple[list[int], float]:
    """Run batch 1 and 4; return the batch-4 output shape and max |batch4 - 4 x batch1|."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((4, 3, imgsz, imgsz), dtype=np.float32)
    batched = session.run(None, {INPUT_NAME: x})[0]
    singles = np.concatenate([session.run(None, {INPUT_NAME: x[i : i + 1]})[0] for i in range(4)])
    return list(batched.shape), float(np.abs(batched - singles).max())


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.weights.is_file():
        print(f"error: --weights {args.weights} not found", file=sys.stderr)
        return 2
    try:
        import onnxruntime
        import onnxslim
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as e:
        print(f'error: {e.name} missing; pip install -e ".[train,export]"', file=sys.stderr)
        return 2

    yolo = YOLO(str(args.weights))
    if problem := check_model_classes(yolo.names):
        print(f"error: {problem}", file=sys.stderr)
        return 2
    strides = tuple(int(s) for s in yolo.model.stride.tolist())
    if strides != DETECT_STRIDES:
        print(f"error: model strides {strides} != {DETECT_STRIDES}", file=sys.stderr)
        return 2

    onnx_path = Path(
        yolo.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=True,
            simplify=True,
            nms=False,
            batch=1,
            device="cpu",
        )
    )
    model = onnx.load(str(onnx_path))
    fix_spatial_dims(model, args.imgsz, num_anchors(args.imgsz))
    model = onnxslim.slim(model)  # folds the H/W-dependent shape arithmetic into constants
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(onnx_path))

    problems = check_contract(
        model, imgsz=args.imgsz, num_classes=len(CLASS_NAMES), opset=args.opset
    )
    shape4, batch_diff = _verify_with_onnxruntime(onnx_path, args.imgsz)
    if shape4 != [4, 4 + len(CLASS_NAMES), num_anchors(args.imgsz)]:
        problems.append(f"ONNX Runtime batch-4 output shape {shape4}")
    if batch_diff > 1e-4:
        problems.append(f"batch 4 differs from 4 x batch 1 by {batch_diff:.2e}")

    io = describe_io(model)
    for kind, values in io.items():
        for v in values:
            print(f"{kind[:-1]:6s} {v['name']:8s} {v['shape']} {v['dtype']}")
    print(f"opset {opset_version(model)}, batch-4 vs 4 x batch-1 max diff {batch_diff:.2e}")
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1

    manifest = build_manifest(
        onnx_path=onnx_path,
        weights=args.weights,
        model=model,
        imgsz=args.imgsz,
        class_names=CLASS_NAMES,
        versions={
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxslim": onnxslim.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
    )
    manifest_path: Path = args.manifest or args.weights.parent / "model.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{onnx_path} ({manifest['onnx']['sha256'][:12]}...) -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
