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

## 2026-12-13 (M1a: data preparation)

- **Model: YOLO11 (n and s), not YOLO26.** YOLO26 is NMS-free (end-to-end output). YOLO11 outputs
  raw candidates `[1, 4+nc, N]`, so decoding and NMS are done in our C++ engine (M3), which is a core
  part of what this project demonstrates. Ultralytics is AGPL-3.0, same as this project.
- **Image size 256.** NEU-DET images are 200x200; 256 is the next multiple of 32 (the YOLO stride),
  so nothing is downscaled and CPU latency stays low.
- **Own 70/15/15 split, stratified by class, seed 42; the Kaggle train/validation split is ignored.**
  We need a held-out test split for the published numbers. NEU-DET has one defect class per image,
  so the stratum is the image's (majority) class from the XML, not the file name.
  300 images/class -> 210/45/45.
- **Committed split lists (`configs/splits/*.txt`) are the source of truth.** The split algorithm
  runs only with `prepare --make-split`; otherwise prepare fails if the dataset does not match the
  lists. This makes the split immune to RNG, filesystem-order or code changes.
- **No `path:` in `configs/neu_det.yaml`.** Ultralytics resolves a relative `path:` against its
  global datasets_dir; without it, paths are relative to the yaml. prepare copies the yaml into the
  output folder.
- **Validation: hard errors vs warnings.** Boxes overflowing the image by <= 2 px are clipped with a
  warning (NEU-DET has known off-by-one boxes); larger overflows are errors. The real image size
  (read with Pillow) wins over the XML `<size>`. Files are paired by stem, recursively, so any
  folder layout works.
- **Preview grid is gitignored** (`docs/images/preview_*.png`): it contains NEU-DET pixels. Count and
  box-size charts contain no pixels and are committed.
- **No .rar support** (would need a non-stdlib dependency); zip/tar are extracted with path-traversal
  checks (manual check for zip, `filter="data"` for tar).
- **`.gitignore` patterns anchored to the root** (`/data/`, not `data/`): the unanchored pattern also
  ignored `python/edge_inspect/data/`.
- **VOC box convention: 0-based pixel edges, xmax exclusive** (width = `xmax - xmin`, centre =
  `(xmin + xmax) / 2`). Matches the validator's [0, W] range and YOLO's continuous coordinates; the
  VOC devkit's 1-based inclusive indices differ by < 1 px on 200 px images. `voc_to_yolo` raises on
  contract violations instead of clamping (validation must run first).

## 2026-12-13 (M1b: training and evaluation tooling)

- **`ultralytics==8.4.236` pinned in a `[train]` extra.** Results JSONs record the exact version;
  torch is not pinned because Colab/Kaggle ship their own CUDA build (ultralytics needs >= 1.8).
  CI never installs `[train]`; evaluate.py imports ultralytics lazily.
- **Fine-tune COCO-pretrained YOLO11n/s**, 150 epochs, patience 50, batch 64, seed 42,
  `deterministic=True`. 1,260 training images are too few to train from scratch.
- **Runs live in Google Drive with a `DONE` marker.** Colab disconnects; re-running the notebook
  resumes from `last.pt`. Ultralytics raises when resuming a finished run, so the notebook writes
  `DONE` after a run completes and skips it next time.
- **Evaluation on the test split with conf 0.001 / IoU 0.7** (Ultralytics' val defaults, passed
  explicitly and recorded in the JSON). The JSON also stores weights SHA-256, split-list SHA-256,
  git commit (`-dirty` if uncommitted changes), library versions and GPU, so every number can be
  traced to its inputs. Per-class values are `null` for classes absent from the split.
- **evaluate.py refuses weights whose class names are not NEU-DET's** (found in a smoke test: COCO
  weights produced a plausible-looking all-zero report instead of an error).
- **Result JSONs are committed by hand** (downloaded from Drive): the notebook has no push access to
  the repo, which keeps tokens out of Colab.
- **Notebook outputs are stripped by `nbstripout`** (pre-commit), so no Drive paths or logs enter git.

## 2026-12-13 (M1c: training results)

- **Results** (test split, 270 images / 652 boxes): YOLO11n mAP50 0.775 / mAP50-95 0.461; YOLO11s
  0.779 / 0.453. In line with published NEU-DET results (~0.75-0.80 mAP50). Weak classes are
  crazing (~0.47-0.50) and rolled-in scale (~0.53-0.55): low-contrast textures with fuzzy extents,
  where box boundaries are ambiguous even for annotators (hence also the low mAP50-95).
- **YOLO11n is the model to deploy (M2-M5).** The s model (3.6x the parameters) gains +0.004 mAP50
  and loses 0.008 mAP50-95: within noise for a 270-image test set. More capacity does not help with
  1,260 training images; latency and CPU deployment favour n. YOLO11s stays as a GPU comparison point.
- **Result JSONs record `edef587-dirty`.** Cause: the notebook ran prepare with the default
  `--figures-dir docs/images`, rewriting the two committed chart PNGs (Colab's matplotlib renders
  them byte-differently). The code that trained and evaluated was exactly `edef587`; the split hash
  matches the committed lists. Fixed: the notebook now writes charts to Drive. The JSONs are kept
  as produced rather than edited by hand.
- **Colab now runs Python 3.13 and torch 2.14 + CUDA 13.0** (not 3.12 as assumed in M0). Fine for
  `requires-python >= 3.11`; relevant in M4: ONNX Runtime CUDA EP and TensorRT builds must match
  CUDA 13 on Colab.
