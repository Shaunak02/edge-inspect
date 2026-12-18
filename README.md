# edge-inspect

[![CI](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

Steel surface defect detection, from training to a multi-backend C++ inference engine.

A YOLO detector trained on the NEU-DET steel defect dataset (6 classes: crazing, inclusion, patches,
pitted surface, rolled-in scale, scratches) is exported to ONNX and served by a C++17 engine with
interchangeable backends (ONNX Runtime, OpenVINO, TensorRT). The project publishes an
accuracy/latency benchmark comparing a laptop CPU with a cloud GPU (T4).

> Status: early development (M4: the C++ engine runs with ONNX Runtime and OpenVINO on the CPU and
> with ONNX Runtime CUDA and TensorRT on an NVIDIA T4; INT8 is next).

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Repository skeleton, build, tests, CI | done |
| M1 | Data preparation and training (Colab) | done |
| M2 | ONNX export and Python/ONNX parity check | done |
| M3 | C++ inference engine with ONNX Runtime (CPU) | done |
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
test on the CPU reproduces the T4 numbers exactly.

### ONNX export and parity

The model is exported to ONNX (opset 17, batch-dynamic, no NMS in the graph) with a 288 x 288
input: the image is letterboxed to 256 and framed by a 16 px border. This is the input Ultralytics'
validation uses, so the published mAP holds for the engine. Without the border, val mAP50 drops from
0.741 to 0.713. Pre- and postprocessing are specified in [docs/model_io.md](docs/model_io.md),
and checked by [benchmarks/results/parity_onnx.json](benchmarks/results/parity_onnx.json)
(test split plus 20 padded crops, CPU):

| Check | Result |
|---|---|
| Raw outputs, PyTorch vs ONNX Runtime | max abs diff 0.002 px (boxes), 1.1e-5 (scores) |
| Detections after NMS, PyTorch vs ONNX Runtime | 700/700 matched, min IoU 0.99999, max score diff 3.8e-6 |
| Test mAP50 / mAP50-95, PyTorch vs ONNX | 0.7751 / 0.4609 vs 0.7751 / 0.4609 |
| NumPy reference pipeline vs Ultralytics | 700/700 identical |

### Python CPU latency (model only)

Intel Core i5-7300HQ (4 cores, 2017 laptop), Windows 10, mains power, batch 1, 288 x 288 input,
50 warm-up and 500 timed runs. Inference only; pre- and postprocessing are timed in the C++
pipeline (M5). Source: [latency_python_i5-7300HQ.json](benchmarks/results/latency_python_i5-7300HQ.json).

| Engine | Threads | p50 ms | p95 ms | p99 ms | FPS (mean) |
|---|---|---|---|---|---|
| ONNX Runtime 1.32 | 4 | 11.9 | 19.3 | 33.5 | 78 |
| PyTorch 2.15 | 4 | 30.2 | 44.0 | 107.9 | 29 |
| ONNX Runtime 1.32 | 1 | 24.1 | 29.5 | 30.9 | 40 |
| PyTorch 2.15 | 1 | 40.1 | 48.6 | 52.0 | 24 |

ONNX Runtime is 2.5x faster than PyTorch at the median on 4 threads. The p99 tails come from a
desktop laptop with the "Balanced" power plan and other programs running, not an isolated
benchmark machine.

### C++ engine on a GPU (Colab T4)

All 270 test images through the `edge_inspect` program, compared with ONNX Runtime on the CPU
([notebooks/02_gpu_backends_colab.ipynb](notebooks/02_gpu_backends_colab.ipynb), source:
[gpu_backends_t4.json](benchmarks/results/gpu_backends_t4.json)). Tesla T4, driver 580, TensorRT
11.5, ONNX Runtime 1.32. A detection matches if it has the same class, IoU > 0.99 and a score within
1e-3.

| Engine | Model | ms / image | Detections vs CPU |
|---|---|---|---|
| ONNX Runtime CPU (Colab, 2 vCPUs) | FP32 | 19.5 | reference (670) |
| ONNX Runtime CUDA | FP32 | 3.7 | 670/670 matched, max score diff 4.3e-6 |
| TensorRT | FP32 | 2.8 | 670/670 matched, max score diff 4.1e-6 |
| TensorRT | FP16 | 3.1 | 670 paired, 3 extra, min IoU 0.70, max score diff 0.02 |

The times are the median of one `detect()` call (preprocessing, model, NMS; batch 1, after 20
warm-up images), a rough indication only. FP16 is not faster here, probably because the small
model's GPU work is only part of the time; M5 measures the model alone. FP16 accuracy on the test
split (ONNX Runtime CPU): mAP50 0.7742 against 0.7751 for FP32.

## Build (C++)

Requires CMake >= 3.24, Ninja, a C++17 compiler (MSVC 2022+ or GCC 11+) and
[vcpkg](https://learn.microsoft.com/vcpkg/). C++ dependencies (OpenCV, GoogleTest, CLI11, spdlog,
nlohmann-json) come from vcpkg in manifest mode: `vcpkg.json` lists them and pins all versions
with `builtin-baseline`. The first configure builds them (OpenCV takes a while); later builds
reuse vcpkg's binary cache. ONNX Runtime 1.32.0 is the official prebuilt release, downloaded
and hash-checked by CMake into `third_party/` (or set `ONNXRUNTIME_ROOT` to an extracted copy).

One-time vcpkg setup (any folder works; check out the commit from `vcpkg.json`):

```sh
git clone https://github.com/microsoft/vcpkg <dir>/vcpkg
git -C <dir>/vcpkg checkout <builtin-baseline from vcpkg.json>
<dir>/vcpkg/bootstrap-vcpkg.sh -disableMetrics     # Windows: bootstrap-vcpkg.bat
export VCPKG_ROOT=<dir>/vcpkg                      # Windows: a user environment variable
```

Then:

```sh
cmake --preset linux-dev        # or windows-dev (from an x64 developer shell, see below)
cmake --build --preset linux-dev
ctest --preset linux-dev
```

`-DEDGE_WITH_OPENVINO=ON` adds the OpenVINO backend (official 2026.5.1 release, also downloaded and
hash-checked; about 240 MB, 1 GB extracted on Windows). `-DEDGE_THIRD_PARTY_DIR=<dir>` puts the
downloads on another drive. `-DEDGE_WITH_ORT=OFF` builds without ONNX Runtime. Tests that need the exported model are
skipped unless `EDGE_MODEL_PATH` points to `models/yolo11n.onnx`.

### GPU backends (Linux, NVIDIA)

Two more backends need an NVIDIA GPU with driver 580 or newer (CUDA 13):

| CMake option | Backend name | Needs |
|---|---|---|
| `-DEDGE_ORT_CUDA=ON` | `onnxruntime-cuda` | CUDA 13 and cuDNN 9 libraries at run time (ONNX Runtime's GPU package is downloaded) |
| `-DEDGE_WITH_TENSORRT=ON` | `tensorrt` | TensorRT 11: `libnvinfer-dev` and `libnvonnxparsers-dev` from NVIDIA's apt repository, and the CUDA headers and runtime |

[notebooks/02_gpu_backends_colab.ipynb](notebooks/02_gpu_backends_colab.ipynb) installs all of this
on a Colab T4, runs the tests and compares every backend with the CPU. The GPU tests only run when
`EDGE_TEST_GPU` is set.

TensorRT compiles the model for the GPU at start-up; `--engine-cache <dir>` keeps the result for the
next start. For half precision, use an FP16 model:
`python -m edge_inspect.fp16` writes `models/yolo11n.fp16.onnx`.

### Run it

```sh
build/linux-dev/bin/edge_inspect --model models/yolo11n.onnx photo.jpg
```

This prints every defect (class, score, box) and saves a copy of the image with the boxes drawn to
`out/`. `--backend openvino` selects the engine; `--help` lists all options. Use the `release`
preset for speed: OpenVINO's debug libraries on Windows need over 10 s to load the model. The model file is not in
the repository; the Python section below shows how to export it. In C++ code:

```cpp
edge_inspect::Detector detector(
    edge_inspect::make_backend("onnxruntime", "models/yolo11n.onnx"));
for (const edge_inspect::Detection& d : detector.detect(image)) { /* d.box, d.score, d.class_id */ }
```

### Windows developer shell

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
python -m edge_inspect.parity    # -> benchmarks/results/parity_onnx.json
python -m edge_inspect.fp16      # -> models/yolo11n.fp16.onnx (for TensorRT)
python -m edge_inspect.golden    # -> tests/golden/ (reference data for the C++ tests)
python -m edge_inspect.bench     # -> benchmarks/results/latency_python_<cpu>.json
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
