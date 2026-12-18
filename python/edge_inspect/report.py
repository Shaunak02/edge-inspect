"""Benchmark tables for the README, generated from the result files in benchmarks/results/.

    python -m edge_inspect.report            # print the tables
    python -m edge_inspect.report --write    # replace them in README.md

Reads every accuracy_*.json (python -m edge_inspect.accuracy) and bench_*.json (edge_inspect_bench).
The README holds the tables between the markers below; python/tests/test_report.py fails if they
differ from what the committed result files give, so the README cannot drift from the measurements.
Exit codes: 0 OK, 1 README out of date (--check), 2 usage error.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

START = "<!-- benchmark-tables:start (python -m edge_inspect.report --write) -->"
END = "<!-- benchmark-tables:end -->"
BACKEND_ORDER = ("onnxruntime-cpu", "openvino-cpu", "onnxruntime-cuda", "tensorrt")


def precision(model: str) -> str:
    """Precision from the model file name: yolo11n.onnx, yolo11n.fp16.onnx, yolo11n.int8.onnx."""
    if ".int8-asym." in model:
        return "INT8 (uint8 act.)"
    for tag in ("fp16", "int8"):
        if f".{tag}." in model:
            return tag.upper()
    return "FP32"


def sort_key(device: str, backend: str, model: str) -> tuple[str, int, str]:
    rank = BACKEND_ORDER.index(backend) if backend in BACKEND_ORDER else len(BACKEND_ORDER)
    order = {"FP32": "0", "FP16": "1", "INT8": "2", "INT8 (uint8 act.)": "3"}
    return device, rank, order.get(precision(model), model)


def load(results: Path, prefix: str) -> list[dict[str, Any]]:
    files = sorted(results.glob(f"{prefix}_*.json"))
    return [json.loads(f.read_text("utf-8")) for f in files]


def accuracy_table(reports: Sequence[dict[str, Any]]) -> str:
    rows = []
    for report in reports:
        for r in report["results"]:
            key = sort_key(report.get("device", ""), r["engine"], r["model"])
            rows.append((key, report, r))
    if not rows:
        return "_No accuracy results yet._"
    split = {report["split"] for _, report, _ in rows}
    lines = [
        f"Split: {', '.join(sorted(split))}. mAP of the engine's own detections "
        "(conf 0.001, IoU 0.7, max 300 per image), scored by `edge_inspect.metrics`.",
        "",
        "| Device | Backend | Precision | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|",
    ]
    for _, report, r in sorted(rows, key=lambda row: row[0]):
        lines.append(
            f"| {report.get('device', '?')} | {r['engine']} | {precision(r['model'])} "
            f"| {r['mAP50']:.4f} | {r['mAP50-95']:.4f} |"
        )
    return "\n".join(lines)


def speed_table(benches: Sequence[dict[str, Any]]) -> str:
    rows = []
    batches: set[int] = set()
    for bench in benches:
        for r in bench["results"]:
            rows.append((sort_key(bench["host"]["device"], r["backend"], r["model"]), bench, r))
            batches |= {m["batch"] for m in r["model_ms"]}
    if not rows:
        return "_No speed results yet._"
    big = max(batches)
    lines = [
        "Model: `IBackend::infer` alone, median and 95th percentile of single calls. "
        f"Images/s: at batch {big}. detect(): letterbox + model + NMS frame after frame. "
        "Pipeline: the same frames with the three stages on three threads. "
        "Spread: slowest against fastest round median (batch 1); above about 10 % the machine "
        "changed speed during the run.",
        "",
        "| Device | Backend | Precision | Model p50 ms | Model p95 ms "
        f"| Images/s (batch {big}) | detect() FPS | Pipeline FPS | Spread |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, bench, r in sorted(rows, key=lambda row: row[0]):
        by_batch = {m["batch"]: m for m in r["model_ms"]}
        one = by_batch.get(1)
        p50 = f"{one['p50']:.2f}" if one else "-"
        p95 = f"{one['p95']:.2f}" if one else "-"
        spread = f"{one['rounds_p50']['spread'] * 100:.0f} %" if one else "-"
        images = f"{by_batch[big]['images_per_s']:.0f}" if big in by_batch else "-"
        detect = median(r["detect_ms"]["fps"]["per_round"])
        pipeline = median(r["pipeline"]["fps"]["per_round"])
        lines.append(
            f"| {bench['host']['device']} | {r['backend']} | {precision(r['model'])} | {p50} "
            f"| {p95} | {images} | {detect:.0f} | {pipeline:.0f} | {spread} |"
        )
    return "\n".join(lines)


def tables(results: Path) -> str:
    return "\n".join(
        [
            "### Accuracy",
            "",
            accuracy_table(load(results, "accuracy")),
            "",
            "### Speed",
            "",
            speed_table(load(results, "bench")),
        ]
    )


def replace_block(text: str, block: str) -> str:
    start, end = text.find(START), text.find(END)
    if start < 0 or end < start:
        raise ValueError("README.md has no benchmark-tables markers")
    return text[: start + len(START)] + "\n\n" + block + "\n\n" + text[end:]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.report",
        description="Benchmark tables for the README from benchmarks/results/.",
    )
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="update the tables in the README")
    mode.add_argument("--check", action="store_true", help="exit 1 if the README is out of date")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        block = tables(args.results)
        if not (args.write or args.check):
            print(block)
            return 0
        text = args.readme.read_text("utf-8")
        updated = replace_block(text, block)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.check:
        if updated != text:
            print("README.md tables are out of date: python -m edge_inspect.report --write")
            return 1
        return 0
    args.readme.write_text(updated, encoding="utf-8", newline="\n")
    print(f"updated {args.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
