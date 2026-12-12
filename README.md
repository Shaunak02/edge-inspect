# edge-inspect

Steel surface defect detection, from training to a multi-backend C++ inference engine.

A YOLO detector trained on the NEU-DET steel defect dataset (6 classes: crazing, inclusion, patches,
pitted surface, rolled-in scale, scratches) is exported to ONNX and served by a C++17 engine with
interchangeable backends (ONNX Runtime, OpenVINO, TensorRT). The project publishes an
accuracy/latency benchmark comparing a laptop CPU with a cloud GPU (T4).

> Status: early development (milestone M0, repository and tooling).

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Repository skeleton, build, tests, CI | in progress |
| M1 | Data preparation and training (Colab) | |
| M2 | ONNX export and Python/ONNX parity check | |
| M3 | C++ inference engine with ONNX Runtime (CPU) | |
| M4 | OpenVINO (CPU) and ONNX Runtime CUDA / TensorRT FP16/INT8 (T4) | |
| M5 | Threaded pipeline and benchmark | |
| M6 | README, demo GIF, release v0.1 | |

## Build (C++)

Requires CMake >= 3.24, Ninja and a C++17 compiler (MSVC 2022+ or GCC 11+).

```sh
cmake --preset linux-dev        # or windows-dev (from a Developer PowerShell)
cmake --build --preset linux-dev
ctest --preset linux-dev
```

## Python

```sh
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

## Data

The NEU-DET images are not part of this repository. A download/convert script will be added in M1.

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
