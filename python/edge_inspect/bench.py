"""CPU latency of the model in Python: PyTorch vs ONNX Runtime, batch 1, model inference only.

    python -m edge_inspect.bench [--threads 4,1] [--warmup 50] [--runs 500] [--label i5-7300HQ]

Times only the model call on a fixed [1, 3, 288, 288] input (pre- and postprocessing are timed
in the C++ pipeline, M5). Each configuration: warm-up runs, then timed runs with
time.perf_counter_ns; reports p50/p95/p99/mean/std/min/max in ms and FPS (1000 / mean).

Writes benchmarks/results/latency_python_<label>.json. The label defaults to the CPU model
(e.g. i5-7300HQ); the machine's host name is never recorded. On Windows the power plan and
whether the machine runs on mains power are recorded too: on battery, laptop CPUs are throttled.
Needs the [train] and [export] extras.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from edge_inspect.evaluate import git_commit, sha256_file

WARMUP = 50
RUNS = 500

F32 = npt.NDArray[np.float32]


def cpu_name() -> str:
    """Marketing name of the CPU, e.g. 'Intel(R) Core(TM) i5-7300HQ CPU @ 2.50GHz'."""
    if sys.platform == "win32":
        import winreg

        try:
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown-cpu"


def host_label(cpu: str) -> str:
    """Short file-name-safe label from the CPU name: 'i5-7300HQ', 'ryzen-7-5800h', 'xeon-...'."""
    if m := re.search(r"\b(i[3579]-\d{4,5}[A-Z]*)\b", cpu):
        return m.group(1)
    if m := re.search(r"\b(?:Core\s+)?(Ultra\s+\d+\s+\d{3}[A-Z]*)\b", cpu):
        return re.sub(r"\s+", "-", m.group(1)).lower()
    if m := re.search(r"Ryzen\s+\d+\s+(?:PRO\s+)?\w+", cpu):
        return re.sub(r"\s+", "-", m.group(0)).lower()
    cleaned = re.sub(r"\((R|TM)\)|\bCPU\b|@.*$", "", cpu, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")[:40] or "unknown-cpu"


def power_info() -> dict[str, Any]:
    """Windows only: active power plan name and whether the machine is on mains (AC) power."""
    if sys.platform != "win32":
        return {}
    import ctypes

    class _PowerStatus(ctypes.Structure):
        _fields_ = (
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        )

    info: dict[str, Any] = {}
    status = _PowerStatus()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        info["on_ac_power"] = {0: False, 1: True}.get(status.ACLineStatus)
    try:
        out = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, text=True, check=True
        ).stdout
        if m := re.search(r"\((.+)\)", out):
            info["power_plan"] = m.group(1)
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def summarize(times_ns: Sequence[int]) -> dict[str, Any]:
    """Latency statistics in milliseconds (percentiles: linear interpolation) and FPS."""
    ms = np.asarray(times_ns, dtype=np.float64) / 1e6
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    mean = float(ms.mean())
    return {
        "latency_ms": {
            "p50": round(float(p50), 3),
            "p95": round(float(p95), 3),
            "p99": round(float(p99), 3),
            "mean": round(mean, 3),
            "std": round(float(ms.std()), 3),
            "min": round(float(np.min(ms)), 3),
            "max": round(float(np.max(ms)), 3),
        },
        "fps": round(1000.0 / mean, 1),
        "runs": len(ms),
    }


def time_runner(run: Callable[[F32], F32], x: F32, warmup: int, runs: int) -> list[int]:
    for _ in range(warmup):
        run(x)
    times: list[int] = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        run(x)
        times.append(time.perf_counter_ns() - t0)
    return times


def parse_threads(text: str) -> list[int]:
    values = [int(v) for v in text.split(",") if v.strip()]
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"expected positive integers like 4,1, got {text!r}")
    return values


def build_report(
    *,
    label: str,
    cpu: str,
    results: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    artefacts: Mapping[str, Mapping[str, str]],
    versions: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "label": label,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "power": power_info(),
        "settings": dict(settings),
        "results": [dict(r) for r in results],
        **{k: dict(v) for k, v in artefacts.items()},
        "versions": dict(versions),
        "git_commit": git_commit(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.bench",
        description="CPU latency: PyTorch vs ONNX Runtime, batch 1, model only.",
    )
    p.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    p.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    p.add_argument(
        "--threads",
        type=parse_threads,
        default=[os.cpu_count() or 1, 1],
        help="comma-separated intra-op thread counts (default: logical CPUs, then 1)",
    )
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--runs", type=int, default=RUNS)
    p.add_argument("--label", default=None, help="default: derived from the CPU model")
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/results"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path, flag in ((args.weights, "--weights"), (args.onnx, "--onnx")):
        if not path.is_file():
            print(f"error: {flag} {path} not found", file=sys.stderr)
            return 2
    try:
        import onnxruntime
        import torch

        from edge_inspect.golden import synthetic_defect_image
        from edge_inspect.reference import preprocess
        from edge_inspect.runners import onnx_runner, torch_runner
    except ImportError as e:
        print(f'error: {e.name} missing; pip install -e ".[train,export]"', file=sys.stderr)
        return 2

    cpu = cpu_name()
    label = args.label or host_label(cpu)
    x, _ = preprocess(synthetic_defect_image(200, 200, seed=100))  # fixed, realistic input
    results = []
    for threads in args.threads:
        for engine, make in (("onnxruntime", onnx_runner), ("pytorch", torch_runner)):
            path = args.onnx if engine == "onnxruntime" else args.weights
            run = make(path, threads)
            stats = summarize(time_runner(run, x, args.warmup, args.runs))
            result: dict[str, Any] = {"engine": engine, "threads": threads, **stats}
            if engine == "pytorch":  # guard against libraries resetting the thread count
                result["threads_effective"] = torch.get_num_threads()
            results.append(result)
            lat = stats["latency_ms"]
            print(
                f"{engine:12s} threads={threads}: p50 {lat['p50']:.2f} ms, p95 {lat['p95']:.2f}, "
                f"p99 {lat['p99']:.2f}, {stats['fps']} FPS"
            )

    report = build_report(
        label=label,
        cpu=cpu,
        results=results,
        settings={
            "scope": "model inference only (no pre-/postprocessing), batch 1",
            "input_shape": list(x.shape),
            "warmup": args.warmup,
            "runs": args.runs,
            "timer": "time.perf_counter_ns",
            "onnxruntime": "CPUExecutionProvider, ORT_ENABLE_ALL, sequential, inter-op 1",
            "pytorch": "AutoBackend, fused, float32, inference_mode, torch.set_num_threads",
        },
        artefacts={
            "onnx": {"file": args.onnx.name, "sha256": sha256_file(args.onnx)},
            "weights": {"file": args.weights.name, "sha256": sha256_file(args.weights)},
        },
        versions={
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__,
        },
    )
    out = args.out_dir / f"latency_python_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{cpu} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
