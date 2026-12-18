"""Quantize the exported ONNX model to INT8 (post-training, static, QDQ format).

    python -m edge_inspect.int8 [--onnx models/yolo11n.onnx] [--out models/yolo11n.int8.onnx]
        [--method minmax] [--calib-images 256] [--data data/neu_det] [--exclude NODE ...]
        [--asymmetric]

INT8 stores weights and activations as 8-bit integers with one scale per tensor (weights: per output
channel). The activation scales come from calibration: the FP32 model runs on --calib-images images
of the train split (never val or test) and the observed value ranges are turned into scales.

The result is a QDQ model: QuantizeLinear/DequantizeLinear pairs around every quantized input.
ONNX Runtime and OpenVINO run those layers with integer kernels, and TensorRT 11 takes the INT8
precision from the pairs (it has no INT8 switch, as for FP16; docs/decisions.md, M4b). TensorRT
decides three settings:
- symmetric scales (zero point 0) for activations and weights,
- biases stay float32 (TensorRT does not read quantized biases),
- only Conv and MatMul are quantized (where INT8 saves time); everything else stays FP32.

--asymmetric writes yolo11n.int8-asym.onnx for OpenVINO: uint8 activations with a zero point
(weights stay symmetric int8). OpenVINO 2026.5 runs the symmetric file wrongly: test mAP50 0.01
instead of 0.77. Any single quantized layer works, but the error grows with the number of quantized
layers in the middle of the network, and uint8 activations avoid it (docs/decisions.md, M4c).
TensorRT accepts only the symmetric form, so there are two files.

Ten of the 90 Conv/MatMul layers stay FP32 (default_exclude). They were found by quantizing one
layer at a time and measuring the change of the output on train images, then checked on the val
split; the calibration method was chosen there too (docs/decisions.md, M4c). Needs the [export]
extra and data/neu_det. Exit codes: 0 OK, 1 the graph violates the contract, 2 usage error.
"""

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import onnx

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.export import check_contract, opset_version
from edge_inspect.reference import F32, INPUT_SIZE, preprocess

METHODS = ("minmax", "entropy", "percentile")
QUANTIZED_OPS = ("Conv", "MatMul")
# The most sensitive layers stay FP32 (names as in the Ultralytics export of YOLO11):
FP32_PREFIXES = ("/model.0/", "/model.1/", "/model.2/")  # the first three blocks: fine detail
FP32_NODES = (
    "/model.23/dfl/conv/Conv",  # turns 16 bin probabilities into a box side; needs their resolution
    "/model.23/cv3.1/cv3.1.2/Conv",  # class scores of the middle scale: the most sensitive output
)


def default_exclude(model: onnx.ModelProto) -> list[str]:
    """Names of the Conv/MatMul nodes that stay FP32: see FP32_PREFIXES, FP32_NODES, and every
    MatMul (the attention block multiplies softmax probabilities, which are never negative, so
    symmetric INT8 would waste half its range on them)."""
    names = []
    for node in model.graph.node:
        if node.op_type not in QUANTIZED_OPS:
            continue
        if (
            node.op_type == "MatMul"
            or node.name.startswith(FP32_PREFIXES)
            or node.name in FP32_NODES
        ):
            names.append(node.name)
    return names


def calibration_images(data: Path, count: int) -> list[Path]:
    """count images of the train split, evenly spread over the sorted file list (deterministic)."""
    images = sorted((data / "images" / "train").glob("*.jpg"))
    if len(images) < count:
        found = f"found {len(images)} in {data / 'images' / 'train'}"
        raise ValueError(f"need {count} calibration images, {found}")
    picks = np.linspace(0, len(images) - 1, count).round().astype(int)
    return [images[i] for i in picks]


def load_inputs(paths: Sequence[Path]) -> list[F32]:
    inputs = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {path}")
        inputs.append(preprocess(np.asarray(img, dtype=np.uint8))[0])
    return inputs


def quantize(
    onnx_in: Path,
    onnx_out: Path,
    inputs: Sequence[F32],
    method: str,
    exclude: Sequence[str],
    asymmetric: bool = False,
) -> None:
    """Writes the QDQ INT8 model. inputs: preprocessed calibration images [1, 3, 288, 288].
    asymmetric: uint8 activations with a zero point (for OpenVINO) instead of symmetric int8."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self._items = iter(inputs)

        def get_next(self) -> dict[str, F32] | None:
            x = next(self._items, None)
            return None if x is None else {"images": x}

    calibrate = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }[method]
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        # Shape inference and basic graph clean-up, as ONNX Runtime recommends before quantizing.
        quant_pre_process(str(onnx_in), str(prepared), skip_symbolic_shape=True)
        quantize_static(
            str(prepared),
            str(onnx_out),
            Reader(),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=list(QUANTIZED_OPS),
            per_channel=True,
            activation_type=QuantType.QUInt8 if asymmetric else QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=calibrate,
            nodes_to_exclude=list(exclude),
            extra_options={
                "ActivationSymmetric": not asymmetric,
                "WeightSymmetric": True,
                "QuantizeBias": False,
                "CalibPercentile": 99.999,
            },
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.int8",
        description="Quantize the exported ONNX model to INT8 (QDQ, calibrated on train images).",
    )
    p.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    p.add_argument("--out", type=Path, default=None, help="default: <model>.int8.onnx")
    p.add_argument("--data", type=Path, default=Path("data/neu_det"))
    p.add_argument("--method", choices=METHODS, default="minmax")
    p.add_argument("--calib-images", type=int, default=256)
    p.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="node names kept in FP32 (default: default_exclude(), 10 layers)",
    )
    p.add_argument(
        "--asymmetric",
        action="store_true",
        help="uint8 activations, for OpenVINO (default output: <model>.int8-asym.onnx)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.onnx.is_file():
        print(f"error: --onnx {args.onnx} not found", file=sys.stderr)
        return 2
    model = onnx.load(str(args.onnx))
    names = {n.name for n in model.graph.node}
    exclude: list[str] = default_exclude(model) if args.exclude is None else args.exclude
    unknown = [n for n in exclude if n not in names]
    if unknown:
        print(f"error: no node named {unknown[0]} in {args.onnx}", file=sys.stderr)
        return 2
    try:
        inputs = load_inputs(calibration_images(args.data, args.calib_images))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    suffix = ".int8-asym.onnx" if args.asymmetric else ".int8.onnx"
    out: Path = args.out or args.onnx.with_suffix(suffix)
    quantize(args.onnx, out, inputs, args.method, exclude, args.asymmetric)
    quantized = onnx.load(str(out))
    onnx.checker.check_model(quantized, full_check=True)
    problems = check_contract(
        quantized, imgsz=INPUT_SIZE, num_classes=len(CLASS_NAMES), opset=opset_version(model)
    )
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    sizes = [f"{p.stat().st_size / 1e6:.1f} MB" for p in (args.onnx, out)]
    print(f"{args.onnx} ({sizes[0]}) -> {out} ({sizes[1]})")
    print(f"{args.method} calibration on {len(inputs)} images, {len(exclude)} layers kept in FP32")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
