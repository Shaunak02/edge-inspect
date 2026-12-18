# Changelog

All notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-18

First release.

### Added

- Data preparation for NEU-DET with fixed train/val/test splits (`edge_inspect.data.prepare`).
- YOLO11n training (Colab notebook) and evaluation: test mAP50 0.775, mAP50-95 0.461.
- ONNX export with a written model contract (docs/model_io.md), a NumPy reference pipeline,
  PyTorch/ONNX parity check and golden files for the C++ tests.
- FP16 model (`edge_inspect.fp16`) and INT8 models (`edge_inspect.int8`, symmetric for TensorRT and
  ONNX Runtime, `--asymmetric` for OpenVINO), with a sensitivity-based choice of FP32 layers.
- mAP of the engine's own detections (`edge_inspect.accuracy`, `edge_inspect.metrics`), matching
  Ultralytics' validation.
- C++17 engine: letterbox, decode, class-aware NMS, `Detector`, and the `IBackend` interface with
  ONNX Runtime (CPU, CUDA), OpenVINO (CPU) and TensorRT backends, selectable by name.
- Threaded `Pipeline` with bounded queues, in-order results, batching and error propagation.
- `edge_inspect` command-line program, `edge_inspect_bench` benchmark and Google Benchmark
  micro-benchmarks.
- Colab notebook for the GPU backends: build, tests, comparison with the CPU, mAP and benchmark.
- README tables generated from `benchmarks/results/` (`edge_inspect.report`), demo GIF.
- CI on Windows (MSVC) and Linux (GCC) with warnings as errors, plus a compile check of the GPU
  backends.

[0.1.0]: https://github.com/Shaunak02/edge-inspect/releases/tag/v0.1.0
