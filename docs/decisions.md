# Decisions

Non-obvious choices, newest last. Format: date, decision, why.

## 2026-12-12 (M0)

- **Native Windows, no WSL2.** Local development uses MSVC directly; Linux is covered by CI
  (ubuntu-latest), the Docker image and Colab/Kaggle. Code therefore must compile with both MSVC
  and GCC.
- **Toolchain on the dev machine is Visual Studio 2026 Build Tools (v18, MSVC 14.52)** with its
  bundled CMake 4.x and Ninja, not VS 2022. Nothing in the project depends on the VS version; CI
  uses whatever windows-latest ships.
- **GoogleTest via FetchContent (pinned tag), not vcpkg, for now.** It is the only C++ dependency
  in M0 and FetchContent needs no extra setup. When OpenCV and ONNX Runtime arrive (M3) all C++
  dependencies move to vcpkg manifest mode, GoogleTest included, so there is a single mechanism.
- **Presets: `windows-dev`, `linux-dev` (Debug) and `release`.** Separate dev presets because the
  compiler flags and generator environment differ; `release` is generic (RelWithDebInfo is not
  used; benchmarks need real Release).
- **Warnings as errors only in CI** (`EDGE_WARNINGS_AS_ERRORS=ON`), so a new compiler warning does
  not block local iteration but cannot be merged.
- **CI: C++ on windows-latest and ubuntu-latest; Python only on ubuntu-latest.** The Python code
  is platform-independent; running it twice would only cost CI minutes.
- **Python 3.12** (local venv and CI), `requires-python >= 3.11`. 3.12 is what the dev machine has
  and what Colab currently ships; Ultralytics, PyTorch, onnxruntime and OpenVINO all support it.
- **Helper scripts are Python** (e.g. `scripts/check_env.py` instead of a `.sh`), so they run
  unchanged on Windows and Linux.
- **`check_env.py` never fails.** The local GTX 1050 (driver 442, CUDA 10.2) cannot run cu126 PyTorch
  wheels; "no GPU" is the expected local result. The script is meant for Colab/Kaggle T4 sessions.
- **Dockerfile is built in CI only** (no Docker on the dev machine).
