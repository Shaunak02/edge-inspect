"""bench.py helpers (no model needed)."""

import argparse
import json
from typing import Any

import numpy as np
import pytest

from edge_inspect.bench import build_report, host_label, parse_threads, summarize, time_runner


@pytest.mark.parametrize(
    ("cpu", "label"),
    [
        ("Intel(R) Core(TM) i5-7300HQ CPU @ 2.50GHz", "i5-7300HQ"),
        ("13th Gen Intel(R) Core(TM) i7-13700H", "i7-13700H"),
        ("Intel(R) Core(TM) Ultra 7 155H", "ultra-7-155h"),
        ("AMD Ryzen 7 5800H with Radeon Graphics", "ryzen-7-5800h"),
        ("Intel(R) Xeon(R) CPU @ 2.20GHz", "intel-xeon"),
        ("", "unknown-cpu"),
    ],
)
def test_host_label(cpu: str, label: str) -> None:
    assert host_label(cpu) == label


def test_summarize_percentiles_and_fps() -> None:
    times_ns = [int(ms * 1e6) for ms in range(1, 101)]  # 1 .. 100 ms
    s = summarize(times_ns)
    assert s["latency_ms"]["p50"] == 50.5
    assert s["latency_ms"]["p99"] == 99.01
    assert s["latency_ms"]["min"] == 1.0
    assert s["latency_ms"]["mean"] == 50.5
    assert s["fps"] == round(1000 / 50.5, 1)
    assert s["runs"] == 100


def test_time_runner_runs_warmup_plus_timed() -> None:
    calls = []

    def run(x: Any) -> Any:
        calls.append(1)
        return x

    times = time_runner(run, np.zeros(1, dtype=np.float32), warmup=3, runs=5)
    assert len(times) == 5
    assert len(calls) == 8
    assert all(t >= 0 for t in times)


def test_parse_threads() -> None:
    assert parse_threads("4,1") == [4, 1]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_threads("0")


def test_report_is_json_and_has_no_host_name() -> None:
    import platform

    report = build_report(
        label="i5-7300HQ",
        cpu="Intel(R) Core(TM) i5-7300HQ CPU @ 2.50GHz",
        results=[{"engine": "onnxruntime", "threads": 4, **summarize([1_000_000] * 3)}],
        settings={"runs": 3},
        artefacts={"onnx": {"file": "m.onnx", "sha256": "0" * 64}},
        versions={"python": "3.12"},
    )
    text = json.dumps(report)
    assert json.loads(text)["results"][0]["fps"] == 1000.0
    node = platform.node()
    assert not node or node not in text
