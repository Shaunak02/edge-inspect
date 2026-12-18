# edge-inspect

[![CI](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shaunak02/edge-inspect/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

Steel surface defect detection, from training to a multi-backend C++ inference engine.

A YOLO11n detector trained on the NEU-DET steel defect dataset (6 classes: crazing, inclusion,
patches, pitted surface, rolled-in scale, scratches) is exported to ONNX and served by a C++17
engine with four interchangeable backends: ONNX Runtime and OpenVINO on the CPU, ONNX Runtime CUDA
and TensorRT on an NVIDIA GPU, each in FP32, FP16 and INT8. The project measures accuracy and speed
on a laptop CPU and a cloud GPU (T4).

![The edge_inspect program on one test image per class](docs/images/demo.gif)

*The `edge_inspect` program on one test image per class (OpenVINO, laptop CPU). The demo is text
only because the NEU-DET photos may not be republished.*

## Highlights

- **One engine, four backends, chosen by name at run time** behind a small `IBackend` interface.
  Pre- and postprocessing are shared, so the backends are compared on equal terms.
- **Checked at every step**: the Python reference pipeline against Ultralytics, the C++ engine
  against golden files (identical letterbox canvas, same detections), every GPU backend against the
  CPU (670 of 670 test detections matched), and the mAP of the engine's own output.
- **FP16 and INT8 models** for TensorRT 11, which takes the precision from the model file. INT8 keeps
  10 of 90 layers in FP32, chosen by a per-layer sensitivity analysis.
- **Threaded pipeline**: preprocessing, inference and postprocessing on three threads with bounded
  queues (back-pressure), results in input order, errors of any stage reach the caller.
- **Benchmark tool** with alternating rounds that reveal thermal throttling, plus Google Benchmark
  micro-benchmarks of the code around the network.
- **Windows (MSVC) and Linux (GCC)** in CI with warnings as errors; the GPU part runs on Colab
  through a notebook, and CI compiles it against NVIDIA's headers.

## Results

NEU-DET test split: 270 images, 629 boxes. The tables below are generated from
[benchmarks/results/](benchmarks/results/) (method: [benchmarks/README.md](benchmarks/README.md)).

<!-- benchmark-tables:start (python -m edge_inspect.report --write) -->

### Accuracy

Split: test. mAP of the engine's own detections (conf 0.001, IoU 0.7, max 300 per image), scored by `edge_inspect.metrics`.

| Device | Backend | Precision | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Core i5-7300HQ | onnxruntime-cpu | FP32 | 0.7759 | 0.4617 |
| Core i5-7300HQ | onnxruntime-cpu | FP16 | 0.7750 | 0.4606 |
| Core i5-7300HQ | onnxruntime-cpu | INT8 | 0.7737 | 0.4515 |
| Core i5-7300HQ | onnxruntime-cpu | INT8 (uint8 act.) | 0.7725 | 0.4568 |
| Core i5-7300HQ | openvino-cpu | FP32 | 0.7759 | 0.4617 |
| Core i5-7300HQ | openvino-cpu | FP16 | 0.7748 | 0.4599 |
| Core i5-7300HQ | openvino-cpu | INT8 (uint8 act.) | 0.7676 | 0.4562 |
| Tesla T4 | onnxruntime-cuda | FP32 | 0.7759 | 0.4617 |
| Tesla T4 | onnxruntime-cuda | FP16 | 0.7749 | 0.4604 |
| Tesla T4 | tensorrt | FP32 | 0.7759 | 0.4617 |
| Tesla T4 | tensorrt | FP16 | 0.7747 | 0.4598 |
| Tesla T4 | tensorrt | INT8 | 0.7682 | 0.4526 |

### Speed

Model: `IBackend::infer` alone, median and 95th percentile of single calls. Images/s: at batch 8. detect(): letterbox + model + NMS frame after frame. Pipeline: the same frames with the three stages on three threads. Spread: slowest against fastest round median (batch 1); above about 10 % the machine changed speed during the run.

| Device | Backend | Precision | Model p50 ms | Model p95 ms | Images/s (batch 8) | detect() FPS | Pipeline FPS | Spread |
|---|---|---|---|---|---|---|---|---|
| Core i5-7300HQ | onnxruntime-cpu | FP32 | 9.42 | 11.98 | 115 | 89 | 91 | 3 % |
| Core i5-7300HQ | onnxruntime-cpu | FP16 | 9.03 | 11.63 | 123 | 92 | 95 | 3 % |
| Core i5-7300HQ | onnxruntime-cpu | INT8 | 19.34 | 29.85 | 64 | 46 | 46 | 3 % |
| Core i5-7300HQ | onnxruntime-cpu | INT8 (uint8 act.) | 12.30 | 15.84 | 92 | 71 | 72 | 2 % |
| Core i5-7300HQ | openvino-cpu | FP32 | 8.91 | 16.40 | 126 | 99 | 103 | 79 % |
| Core i5-7300HQ | openvino-cpu | FP16 | 8.76 | 10.76 | 125 | 99 | 102 | 2 % |
| Core i5-7300HQ | openvino-cpu | INT8 (uint8 act.) | 7.30 | 9.61 | 166 | 115 | 120 | 2 % |
| Tesla T4 | onnxruntime-cuda | FP32 | 2.99 | 4.72 | 871 | 254 | 211 | 31 % |
| Tesla T4 | onnxruntime-cuda | FP16 | 4.21 | 5.70 | 1317 | 238 | 254 | 31 % |
| Tesla T4 | tensorrt | FP32 | 2.04 | 2.09 | 1137 | 356 | 461 | 2 % |
| Tesla T4 | tensorrt | FP16 | 1.54 | 2.14 | 2008 | 443 | 515 | 36 % |
| Tesla T4 | tensorrt | INT8 | 2.64 | 3.88 | 1365 | 290 | 327 | 39 % |

<!-- benchmark-tables:end -->

What the laptop numbers show (5 alternating rounds on mains power,
[bench_i5-7300HQ.json](benchmarks/results/bench_i5-7300HQ.json)):

- **OpenVINO INT8 is the fastest CPU setup**: 7.3 ms per image, 1.2x faster than FP32 at batch 1
  and 1.3x at batch 8, for 0.008 less test mAP50.
- **INT8 is slower than FP32 in ONNX Runtime on this CPU** (19.3 ms symmetric, 12.3 ms with uint8
  activations, against 9.4 ms). The i5-7300HQ has no VNNI instructions, so ONNX Runtime's int8
  kernels gain little, and the quantize/dequantize steps of the QDQ model cost extra; signed int8
  activations take its slowest path. The symmetric model exists for TensorRT.
- **FP16 changes nothing on the CPU**: neither runtime computes in half precision on this processor.
  The FP16 model is for the GPU.
- **The pipeline adds 0-5 %**: the network takes about 85 % of a frame (letterbox 0.8 ms, NMS and
  decode 0.03 ms), and the backends already use all four cores, so overlapping the stages has
  little to hide. On a GPU, where the CPU is free during inference, the overlap matters more.
- The OpenVINO FP32 row has a large spread because two of five batch-1 rounds were slow (15.6 and
  13.8 ms against 8.7-8.9 ms); its median is unaffected. The same happened in one round each for
  OpenVINO FP16 `detect()` and OpenVINO INT8 at batch 8.

What the T4 numbers show (one Colab session, 3 rounds,
[bench_t4.json](benchmarks/results/bench_t4.json)). Colab shares the machine, and four rows have
one round of three that differs from the others, hence their spread; the points below hold in
every round unless noted:

- **TensorRT FP16 is the fastest**: 1.5 ms per image at batch 1, about 2000 images/s at batch 8,
  for 0.001 less mAP50 than FP32. TensorRT is faster than ONNX Runtime CUDA in FP32 and FP16.
- **TensorRT INT8 is slower than FP16** (2.6 ms against 1.5 ms). Probably because TensorRT 11 runs each
  layer in the precision of the model file: the layers that stay unquantized run in FP32, and every
  switch between int8 and FP32 costs a conversion, which for a small model at 288 x 288 outweighs
  the int8 gain. An INT8 model with its other layers in FP16 would be the next thing to try.
- **ONNX Runtime CUDA gains from FP16 only at batch 8** (1317 against 871 images/s). At batch 1
  its median is slower than FP32 (4.2 against 3.0 ms; one round was the other way round).
- **Batching pays on the GPU**: at batch 8 TensorRT FP16 processes an image in 0.5 ms instead of
  1.5 ms; on the laptop CPU batching gains little.
- **The pipeline matters more on the GPU**: letterboxing takes 1.0 ms on Colab's CPU, a third of a
  TensorRT FP32 frame, and the pipeline hides it (356 to 461 FPS). With ONNX Runtime CUDA the pipeline
  was slower than `detect()` in two of three rounds; with only two CPU cores, its own CPU work
  probably competes with the preprocessing thread.

### Training (Ultralytics validation)

`imgsz=256`, Ultralytics 8.4.236. The model is chosen on the **val split** (270 images, 652
boxes); the **test split** is reported once, for the chosen model and for reference.

| Model | Params | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---|---|---|---|---|
| **YOLO11n** | 2.6 M | 0.741 | 0.408 | **0.775** | **0.461** |
| YOLO11s | 9.4 M | 0.743 | 0.412 | 0.779 | 0.453 |

YOLO11s is not meaningfully better on val (+0.002 mAP50) but needs 2.8x the CPU inference time, so
**YOLO11n is the model deployed** in the C++ engine. The weakest classes are crazing and rolled-in
scale (mAP50 about 0.4-0.55 on both splits). The engine's own detections score 0.7759 / 0.4617 on
test: it clips boxes to the image and keeps one class per box, which `yolo val` does not
(docs/decisions.md, M4c).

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

### GPU detections against the CPU

All 270 test images through the `edge_inspect` program on a Colab T4, compared with ONNX Runtime on
the CPU ([gpu_backends_t4.json](benchmarks/results/gpu_backends_t4.json); TensorRT 11.5, ONNX
Runtime 1.32, driver 580). A detection matches if it has the same class, IoU > 0.99 and a score
within 1e-3.

| Engine | Model | Detections vs CPU (670) |
|---|---|---|
| ONNX Runtime CUDA | FP32 | 670 matched, max score diff 4.3e-6 |
| TensorRT | FP32 | 670 matched, max score diff 4.6e-6 |
| ONNX Runtime CUDA | FP16 | 670 paired, 3 unpaired, min IoU 0.85, max score diff 0.016 |
| TensorRT | FP16 | 670 paired, 4 unpaired, min IoU 0.70, max score diff 0.017 |
| TensorRT | INT8 | 640 paired, 49 unpaired, min IoU 0.22, max score diff 0.27 |

FP32 on the GPU gives the CPU's detections. FP16 and INT8 round, so scores move and detections near
the 0.25 score threshold appear or disappear; INT8 moves scores by up to 0.27. Whether that matters
is what the mAP in the accuracy table shows: 0.7747 (TensorRT FP16) and 0.7682 (TensorRT INT8)
against 0.7759.

### Python CPU latency (model only)

Intel Core i5-7300HQ (4 cores, 2017 laptop), Windows 10, mains power, batch 1, 288 x 288 input,
50 warm-up and 500 timed runs. Source:
[latency_python_i5-7300HQ.json](benchmarks/results/latency_python_i5-7300HQ.json).

| Engine | Threads | p50 ms | p95 ms | p99 ms | FPS (mean) |
|---|---|---|---|---|---|
| ONNX Runtime 1.32 | 4 | 11.9 | 19.3 | 33.5 | 78 |
| PyTorch 2.15 | 4 | 30.2 | 44.0 | 107.9 | 29 |
| ONNX Runtime 1.32 | 1 | 24.1 | 29.5 | 30.9 | 40 |
| PyTorch 2.15 | 1 | 40.1 | 48.6 | 52.0 | 24 |

ONNX Runtime is 2.5x faster than PyTorch at the median on 4 threads. The p99 tails come from a
desktop laptop with the "Balanced" power plan and other programs running, not an isolated
benchmark machine.

## How it works

```mermaid
flowchart LR
  img["image (any size,<br/>gray or BGR)"] --> lb["letterbox to 256<br/>+ 16 px border"]
  lb --> inf["IBackend::infer<br/>ONNX Runtime / OpenVINO /<br/>ORT CUDA / TensorRT"]
  inf --> dec["decode<br/>(score > conf)"]
  dec --> nms["class-aware NMS"]
  nms --> un["unletterbox<br/>boxes in image pixels"]
```

The model contract (tensor layout, letterbox rounding, decode, NMS order, mapping back) is written
down in [docs/model_io.md](docs/model_io.md). A NumPy reference implementation
(`python/edge_inspect/reference.py`) produces golden files, and the C++ tests compare against them:
the letterbox canvas must be identical pixel for pixel, the detections equal.

The threaded pipeline (`edge_inspect/pipeline.hpp`) overlaps the three steps on a stream of frames:

```mermaid
flowchart LR
  src["source()"] --> pre["preprocess thread"]
  pre -- "bounded queue" --> infer["inference<br/>(calling thread,<br/>batches waiting frames)"]
  infer -- "bounded queue" --> post["postprocess thread"]
  post --> sink["sink(), in input order"]
```

A full queue makes the stage before it wait, so a fast stage cannot run ahead and fill the memory.
The first exception of any stage closes all queues, stops the threads and is rethrown by `run()`.
Design decisions with their measurements are in [docs/decisions.md](docs/decisions.md).

### Repository layout

| Path | Content |
|---|---|
| `cpp/include/edge_inspect/` | public headers: `Detector`, `IBackend`, `Pipeline`, `BoundedQueue`, letterbox, postprocessing |
| `cpp/src/` | engine and backends (`backends/`), pipeline (`pipeline/`) |
| `cpp/apps/` | `edge_inspect` (command line) and `edge_inspect_bench` |
| `cpp/bench/` | Google Benchmark micro-benchmarks |
| `cpp/tests/` | GoogleTest: golden files, backends, pipeline, queue |
| `python/edge_inspect/` | data preparation, training evaluation, export, parity, FP16/INT8, mAP, reports |
| `notebooks/` | Colab: training (01), GPU backends and benchmark (02) |
| `benchmarks/` | result files and the benchmark method |
| `docs/` | model contract, decisions, images |

## Build (C++)

Requires CMake >= 3.24, Ninja, a C++17 compiler (MSVC 2022+ or GCC 11+) and
[vcpkg](https://learn.microsoft.com/vcpkg/). C++ dependencies (OpenCV, GoogleTest, Google Benchmark,
CLI11, spdlog, nlohmann-json) come from vcpkg in manifest mode: `vcpkg.json` lists them and pins all
versions with `builtin-baseline`. The first configure builds them (OpenCV takes a while); later
builds reuse vcpkg's binary cache. ONNX Runtime 1.32.0 is the official prebuilt release, downloaded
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
downloads on another drive. `-DEDGE_WITH_ORT=OFF` builds without ONNX Runtime,
`-DEDGE_BUILD_BENCHMARKS=OFF` without the benchmark programs. Tests that need the exported model
are skipped unless `EDGE_MODEL_PATH` points to `models/yolo11n.onnx`.

### GPU backends (Linux, NVIDIA)

Two more backends need an NVIDIA GPU with driver 580 or newer (CUDA 13):

| CMake option | Backend name | Needs |
|---|---|---|
| `-DEDGE_ORT_CUDA=ON` | `onnxruntime-cuda` | CUDA 13 and cuDNN 9 libraries at run time (ONNX Runtime's GPU package is downloaded) |
| `-DEDGE_WITH_TENSORRT=ON` | `tensorrt` | TensorRT 11: `libnvinfer-dev` and `libnvonnxparsers-dev` from NVIDIA's apt repository, and the CUDA headers and runtime |

[notebooks/02_gpu_backends_colab.ipynb](notebooks/02_gpu_backends_colab.ipynb) installs all of this
on a Colab T4, runs the tests, compares every backend with the CPU, measures mAP and runs the
benchmark. The GPU tests only run when `EDGE_TEST_GPU` is set.

TensorRT compiles the model for the GPU at start-up; `--engine-cache <dir>` keeps the result for the
next start. TensorRT 11 takes the precision from the model file: use `models/yolo11n.fp16.onnx`
or `models/yolo11n.int8.onnx` (see Python below).

### Run it

```sh
build/linux-dev/bin/edge_inspect --model models/yolo11n.onnx photo.jpg
```

This prints every defect (class, score, box) and saves a copy of the image with the boxes drawn to
`out/`. `--backend openvino` selects the engine, `--json FILE` writes all detections to a file;
`--help` lists all options. Use the `release` preset for speed: OpenVINO's debug libraries on
Windows need over 10 s to load the model. The model file is not in the repository; the Python
section below shows how to export it. In C++ code:

```cpp
edge_inspect::Detector detector(
    edge_inspect::make_backend("onnxruntime", "models/yolo11n.onnx"));
for (const edge_inspect::Detection& d : detector.detect(image)) { /* d.box, d.score, d.class_id */ }

// A stream of frames on three threads; results arrive in input order:
edge_inspect::Pipeline pipeline(std::move(detector));
pipeline.run(next_frame, [](edge_inspect::FrameResult&& r) { /* r.index, r.detections */ });
```

### Benchmark

```sh
build/release/bin/edge_inspect_bench --run onnxruntime=models/yolo11n.onnx \
    --run openvino=models/yolo11n.onnx --batch 1,8 --rounds 3 --out bench.json \
    data/neu_det/images/test/*.jpg
build/release/bin/edge_inspect_micro_bench     # letterbox, decode, NMS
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
python -m edge_inspect.fp16      # -> models/yolo11n.fp16.onnx
python -m edge_inspect.int8      # -> models/yolo11n.int8.onnx (TensorRT, ONNX Runtime)
python -m edge_inspect.int8 --asymmetric   # -> models/yolo11n.int8-asym.onnx (OpenVINO)
python -m edge_inspect.golden    # -> tests/golden/ (reference data for the C++ tests)
python -m edge_inspect.bench     # -> benchmarks/results/latency_python_<cpu>.json
python -m edge_inspect.accuracy --run run.json --split test   # mAP of an edge_inspect --json run
python -m edge_inspect.report --write   # README tables from benchmarks/results/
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

## Limitations

- NEU-DET is small (1,800 gray 200 x 200 images, 6 classes). The model is not tested on other
  steel surfaces or cameras.
- OpenVINO 2026.5 runs the symmetric INT8 model wrongly; it gets its own INT8 file with uint8
  activations (docs/decisions.md, M4c).
- GPU numbers come from a shared cloud T4 (Colab), which varies between sessions and rounds.
- The INT8 model does not make TensorRT faster than FP16 on the T4 (see the T4 notes above).
- There are no prebuilt binaries: build from source (above).

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Repository skeleton, build, tests, CI | done |
| M1 | Data preparation and training (Colab) | done |
| M2 | ONNX export and Python/ONNX parity check | done |
| M3 | C++ inference engine with ONNX Runtime (CPU) | done |
| M4 | OpenVINO (CPU), ONNX Runtime CUDA and TensorRT (T4), FP16 and INT8 | done |
| M5 | Threaded pipeline and benchmark | done |
| M6 | README, demo GIF, release v0.1 | done |

Changes per version: [CHANGELOG.md](CHANGELOG.md).

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
