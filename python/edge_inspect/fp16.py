"""Convert the exported ONNX model to FP16 (half precision) for GPU inference.

    python -m edge_inspect.fp16 [--onnx models/yolo11n.onnx] [--out models/yolo11n.fp16.onnx]

TensorRT 11 takes each tensor's precision from the model file (older versions had a builder switch
for FP16), so the FP16 engine needs an FP16 model. Every other runtime can use the same file.

The input and output stay float32, so the model keeps the I/O contract of docs/model_io.md.
Everything in between is FP16. Keeping the final box arithmetic in float32 was tried and did not
help (docs/decisions.md, M4b).

Needs the [export] extra. Exit codes: 0 OK, 1 the converted graph violates the contract, 2 usage
error.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import onnx

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.export import check_contract, opset_version
from edge_inspect.reference import INPUT_SIZE


def sort_nodes(model: onnx.ModelProto) -> None:
    """Restore the topological node order that ONNX requires, in place (stable)."""
    graph = model.graph
    known = {v.name for v in graph.input} | {t.name for t in graph.initializer} | {""}
    pending = list(graph.node)
    ordered: list[onnx.NodeProto] = []
    while pending:
        waiting = []
        for node in pending:
            if all(name in known for name in node.input):
                known |= set(node.output)
                ordered.append(node)
            else:
                waiting.append(node)
        if len(waiting) == len(pending):
            raise ValueError("the graph has a cycle or an undefined input")
        pending = waiting
    del graph.node[:]
    graph.node.extend(ordered)


def to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """FP16 copy of the model with float32 input and output."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    copy = onnx.ModelProto()
    copy.CopyFrom(model)  # the converter changes its argument
    converted: onnx.ModelProto = convert_float_to_float16(copy, keep_io_types=True)
    sort_nodes(converted)  # the converter appends its Cast nodes at the end
    onnx.checker.check_model(converted, full_check=True)
    return converted


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.fp16",
        description="Convert the exported ONNX model to FP16 (float32 input/output).",
    )
    p.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    p.add_argument("--out", type=Path, default=None, help="default: <model>.fp16.onnx")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.onnx.is_file():
        print(f"error: --onnx {args.onnx} not found", file=sys.stderr)
        return 2
    out: Path = args.out or args.onnx.with_suffix(".fp16.onnx")
    model = onnx.load(str(args.onnx))
    converted = to_fp16(model)
    problems = check_contract(
        converted, imgsz=INPUT_SIZE, num_classes=len(CLASS_NAMES), opset=opset_version(model)
    )
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1
    onnx.save(converted, str(out))
    sizes = [f"{p.stat().st_size / 1e6:.1f} MB" for p in (args.onnx, out)]
    print(f"{args.onnx} ({sizes[0]}) -> {out} ({sizes[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
