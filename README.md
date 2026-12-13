# edge-inspect

[![CI](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

Steel surface defect detection, from training to a multi-backend C++ inference engine.

A YOLO detector trained on the NEU-DET steel defect dataset (6 classes: crazing, inclusion, patches,
pitted surface, rolled-in scale, scratches) is exported to ONNX and served by a C++17 engine with
interchangeable backends (ONNX Runtime, OpenVINO, TensorRT). The project publishes an
accuracy/latency benchmark comparing a laptop CPU with a cloud GPU (T4).

> Status: early development (milestone M2, ONNX export and parity check).

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Repository skeleton, build, tests, CI | done |
| M1 | Data preparation and training (Colab) | done |
| M2 | ONNX export and Python/ONNX parity check | in progress |
| M3 | C++ inference engine with ONNX Runtime (CPU) | |
| M4 | OpenVINO (CPU) and ONNX Runtime CUDA / TensorRT FP16/INT8 (T4) | |
| M5 | Threaded pipeline and benchmark | |
| M6 | README, demo GIF, release v0.1 | |

## Results so far

NEU-DET, `imgsz=256`, Ultralytics 8.4.236. The model is chosen on the **val split** (270 images,
652 boxes); the **test split** (270 images, 629 boxes) is reported once, for the chosen model and
for reference. Per-class numbers and provenance: [benchmarks/results/](benchmarks/results/).

| Model | Params | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---|---|---|---|---|
| **YOLO11n** | 2.6 M | 0.741 | 0.408 | **0.775** | **0.461** |
| YOLO11s | 9.4 M | 0.743 | 0.412 | 0.779 | 0.453 |

YOLO11s is not meaningfully better on val (+0.002 mAP50) but needs 2.8x the CPU inference time, so
**YOLO11n is the model deployed** in the C++ engine. The weakest classes are crazing and rolled-in
scale (mAP50 about 0.4-0.55 on both splits). Val was run on a laptop CPU and test on a T4; re-running
test on the CPU reproduces the T4 numbers exactly. Latency follows in M4/M5.

The exported ONNX model and the exact pre- and post-processing the C++ engine must implement are
described in [docs/model_io.md](docs/model_io.md).

## Build (C++)

Requires CMake >= 3.24, Ninja and a C++17 compiler (MSVC 2022+ or GCC 11+).

```sh
cmake --preset linux-dev        # or windows-dev (from an x64 developer shell, see below)
cmake --build --preset linux-dev
ctest --preset linux-dev
```

On Windows the build needs the **64-bit** MSVC environment. The default "Developer PowerShell"
is 32-bit; use the "x64 Native Tools Command Prompt", or in any PowerShell:

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
```

## Python

```sh
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Training, evaluation and ONNX export need the `train` and `export` extras (CPU torch is enough for
evaluation and export: `pip install torch --index-url https://download.pytorch.org/whl/cpu`):

```sh
pip install -e ".[dev,train,export]"
python -m edge_inspect.evaluate --weights models/yolo11n.pt --model-name yolo11n --split val
python -m edge_inspect.export --weights models/yolo11n.pt   # -> models/yolo11n.onnx, model.json
```

`models/` and `data/` are gitignored: weights, exports and NEU-DET images are never committed.
Tests that need them are marked (`needs_model`, `needs_data`, `needs_ultralytics`) and skipped
with a reason when they are missing, as in CI.

## Data

The NEU-DET images are not part of this repository. Download the dataset yourself (e.g. the Kaggle
"NEU surface defect database" zip), then convert it to YOLO format:

```sh
python -m edge_inspect.data.prepare --src path/to/neu-det.zip --out data/neu_det
```

The train/val/test split is fixed by the committed lists in `configs/splits/`.

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
