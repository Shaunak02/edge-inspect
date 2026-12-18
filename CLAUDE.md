# edge-inspect

Portfolio project: YOLO steel-defect detector (NEU-DET) -> ONNX -> multi-backend C++17 inference engine
(ONNX Runtime, OpenVINO, TensorRT) with a published accuracy/latency benchmark (laptop CPU vs cloud GPU).
Goal: show ML + modern C++ + deployment engineering for CV/ML jobs in Germany. Licence: AGPL-3.0.

## How to work with me (the owner)
- I am using this project to LEARN and must explain every line in interviews.
- Plan first: propose design + file list, wait for my OK before writing code.
- Since M3b (2026-12-15) Claude writes all code, including the core C++ pieces (NMS, letterbox,
  decoding, IBackend, thread-safe queue). I am new to C++, so comment the non-obvious lines
  (why, not what) and explain each piece in plain words when handing it over.
- Keep changes small: one milestone step per session, ending with passing tests and a commit.
- Record non-obvious decisions in docs/decisions.md.
- Do not add Co-Authored-By trailers (or any AI attribution) to commits or PR descriptions.

## Environment
- Local machine: Windows 10, native (no WSL, no Docker). Shell: PowerShell / Git Bash.
  Toolchain: Visual Studio 2026 Build Tools (v18, MSVC 14.52, "Desktop development with C++"), CMake, Ninja,
  vcpkg in manifest mode (vcpkg.json) for C++ dependencies. Python 3.12 in a .venv.
- Local GPU (GTX 1050, driver 442 / CUDA 10.2) is NOT used. Local work is CPU only:
  ONNX Runtime CPU and OpenVINO CPU (Intel i5 7th gen).
- All GPU work runs on a cloud T4 (Google Colab or Kaggle, Linux): training, ONNX Runtime CUDA EP,
  TensorRT FP16/INT8. Provide notebooks in notebooks/ that clone the repo, build and run there.
- So the code MUST be cross-platform (MSVC on Windows, GCC on Linux):
  std::filesystem for paths, no POSIX-only APIs, helper scripts in Python (not bash/PowerShell).
- CMake options: EDGE_WITH_ORT=ON, EDGE_WITH_OPENVINO=OFF, EDGE_WITH_TENSORRT=OFF by default.
- CI: GitHub Actions on windows-latest AND ubuntu-latest. Dockerfiles are built in CI only.
- NEU-DET images must never be committed (unclear licence). Data goes in data/ (gitignored);
  scripts/get_data.py downloads/converts it.

## Stack and conventions
- C++17, CMake >= 3.24 with CMakePresets.json (windows-dev, linux-dev, release), OpenCV,
  ONNX Runtime C++ API, OpenVINO, TensorRT (optional), GoogleTest, Google Benchmark, CLI11, spdlog, yaml-cpp.
- C++ style: clang-format (Google base, 100 cols), clang-tidy, RAII, no raw new/delete, const-correct.
  Errors: exceptions at API boundaries, no silent failures. Warnings as errors in CI (/W4, -Wall -Wextra).
- Python 3.12 (requires >= 3.11), Ultralytics, onnx, onnxslim, onnxruntime, pycocotools. ruff + mypy. Package under python/edge_inspect.
- Tests must pass before a commit: `ctest --preset <preset>` and `pytest`.

## Layout
python/edge_inspect/   data prep, train, export, eval, parity check
cpp/include/edge_inspect/  public headers (Detector, IBackend, Pipeline, NMS)
cpp/src/backends/      ort_backend, openvino_backend, trt_backend
cpp/src/pipeline/      bounded queues, capture, postprocess
cpp/apps/              edge_inspect CLI, benchmark tool
cpp/bench/             Google Benchmark micro-benchmarks
cpp/tests/             GoogleTest
notebooks/             Colab/Kaggle: train, GPU build + benchmark
configs/ benchmarks/results/ scripts/ docker/ docs/

## Milestones
M0 repo+tooling | M1 data+training (Colab) | M2 ONNX export+parity | M3 C++ ORT engine (CPU) |
M4 OpenVINO (local) + ORT CUDA/TensorRT (Colab) | M5 threaded pipeline+benchmark | M6 README, GIF, release v0.1
Current milestone: M6 done (v0.1.0); open: CPU speed benchmark on mains power, GPU benchmark run on Colab
