"""Compare the detections of several engine runs with those of a reference run.

    edge_inspect --no-save --json ref.json  --backend onnxruntime ... *.jpg
    edge_inspect --no-save --json trt.json  --backend tensorrt ...    *.jpg
    python -m edge_inspect.compare ref.json trt.json [...] [--out report.json]

Detections are matched as in the parity check (same class, highest IoU). A run passes if every pair
has IoU > 0.99 and |score difference| < the tolerance, and every detection without a partner has
a score within the tolerance of the confidence threshold. --score-tol applies to all runs; with
--report-only the differences are reported but never fail (FP16 models are not expected to be
identical).

The latency is the median of detect() in the program, after the first --warmup images. It shows
the order of magnitude; the real benchmark is M5. Exit codes: 0 OK, 1 a run differs, 2 usage
error.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from edge_inspect.parity import IOU_MIN, SCORE_TOL, match_detections
from edge_inspect.reference import Detections


def load_run(path: Path) -> dict[str, Any]:
    run: dict[str, Any] = json.loads(path.read_text("utf-8"))
    if run.get("format_version") != 1:
        raise ValueError(f"{path}: not a result file of edge_inspect --json")
    return run


def to_detections(rows: Sequence[Sequence[float]]) -> Detections:
    """Rows [x1, y1, x2, y2, score, class_id] -> Detections."""
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    return Detections(a[:, :4].astype(np.float32), a[:, 4].astype(np.float32), a[:, 5].astype(int))


def latency_ms(run: dict[str, Any], warmup: int) -> float | None:
    times = [image["ms"] for image in run["images"][warmup:]]
    return round(median(times), 2) if times else None


def compare_runs(ref: dict[str, Any], run: dict[str, Any], score_tol: float) -> dict[str, Any]:
    """Summary of the differences between two runs over the same images."""
    if [i["file"] for i in ref["images"]] != [i["file"] for i in run["images"]]:
        raise ValueError("the runs do not contain the same images")
    for key in ("conf", "iou", "max_det"):
        if ref[key] != run[key]:
            raise ValueError(f"the runs used different thresholds ({key})")
    matched = unmatched = unmatched_far = 0
    ious: list[float] = [1.0]
    score_diffs: list[float] = [0.0]
    for image_a, image_b in zip(ref["images"], run["images"], strict=True):
        a, b = to_detections(image_a["detections"]), to_detections(image_b["detections"])
        pairs, only_a, only_b = match_detections(a, b)
        matched += len(pairs)
        for i, j, iou in pairs:
            ious.append(iou)
            score_diffs.append(abs(float(a.scores[i] - b.scores[j])))
        for score in [*a.scores[only_a], *b.scores[only_b]]:
            unmatched += 1
            unmatched_far += abs(float(score) - ref["conf"]) >= score_tol
    return {
        "matched": matched,
        "unmatched": unmatched,
        "unmatched_far_from_threshold": unmatched_far,
        "min_iou": round(min(ious), 6),
        "max_score_diff": float(f"{max(score_diffs):.3e}"),
        "identical": min(ious) > IOU_MIN and max(score_diffs) < score_tol and unmatched_far == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.compare",
        description="Compare edge_inspect --json results with a reference run.",
    )
    p.add_argument("reference", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--score-tol", type=float, default=SCORE_TOL)
    p.add_argument("--report-only", action="store_true", help="never fail on differences")
    p.add_argument("--warmup", type=int, default=20, help="images left out of the latency")
    p.add_argument("--out", type=Path, default=None, help="also write the report as JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ref = load_run(args.reference)
        rows = [{"backend": ref["backend"], "model": ref["model"], "reference": True}]
        rows[0]["latency_ms"] = latency_ms(ref, args.warmup)
        for path in args.runs:
            run = load_run(path)
            rows.append(
                {
                    "backend": run["backend"],
                    "model": run["model"],
                    "latency_ms": latency_ms(run, args.warmup),
                    **compare_runs(ref, run, args.score_tol),
                }
            )
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"{'backend':18s}{'model':22s}{'ms':>7s}{'matched':>9s}{'unmatched':>11s}  result")
    for r in rows:
        result = "reference" if "reference" in r else "same" if r["identical"] else "differs"
        if "matched" in r:
            result += f" (min IoU {r['min_iou']:.4f}, max score diff {r['max_score_diff']:.1e})"
        counts = f"{r.get('matched', '-'):>9}{r.get('unmatched', '-'):>11}"
        print(f"{r['backend']:18s}{r['model']:22s}{r['latency_ms'] or 0:7.2f}{counts}  {result}")
    if args.out:
        report = {"images": len(ref["images"]), "score_tol": args.score_tol, "runs": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if args.report_only or all(r.get("identical", True) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
