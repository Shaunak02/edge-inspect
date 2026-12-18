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

- **Results** (test split, 270 images / 629 boxes; "652" in the first version was wrong, see M2a): YOLO11n mAP50 0.775 / mAP50-95 0.461; YOLO11s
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

## 2026-12-13 (M2a: val metrics, ONNX export, model contract, reference pipeline)

- **Model choice is made on val; test is reported once.** M1c compared n and s on the test split,
  which is a methodology error (test then also selects the model). Val (laptop CPU):
  YOLO11n mAP50 0.741 / mAP50-95 0.408, YOLO11s 0.743 / 0.412: a tie within noise, while s needs
  2.8x the CPU inference time (35.9 vs 12.8 ms/image in Ultralytics' val timing). **YOLO11n stays.**
  Val also picked the best epoch during training, so val numbers are slightly optimistic; test is
  the unbiased number.
- **Val results in separate files** (`train_<model>_val.json`, `evaluate.py --split val`): each
  file describes one run in one environment (val on CPU, test on a T4).
- **Correction: the test split has 629 boxes, not 652** (652 is val). The result JSONs record no
  box counts, and the M1c text used the wrong number. Re-running test on the CPU with the same weights
  (same SHA-256) reproduces the T4 numbers to all 4 decimals, so the JSONs are genuine test results.
- **Opset 17.** Inside the supported range of all three runtimes: ONNX Runtime (any recent
  release), OpenVINO (2024+ reads up to opset 20) and the TensorRT 10 ONNX parser (opsets 9-20,
  tested with ONNX 1.16). It is also what Ultralytics used before torch 2.4. Newer opsets bring
  nothing for this model. Ultralytics' own notes mention problems with newer ones (ORT CUDA has no
  Resize-19 kernel; static INT8 quantization rejects opset >= 21). M4 confirms the choice on the
  real OpenVINO and TensorRT runtimes.
- **Batch-only dynamic shape, done as a post-process.** Ultralytics' `dynamic=True` makes batch,
  height and width dynamic together. export.py then fixes H and W to 256 and runs onnxslim again:
  all H/W-dependent shape arithmetic (Shape/Range/Expand/Gather) folds into constants. Checked:
  batch 4 equals four batch-1 runs bitwise, and a 320 x 320 input is rejected. A static export with
  the batch dim edited afterwards would be wrong (Reshape constants bake in batch 1).
- **Simplifier is onnxslim, not onnxsim**: Ultralytics 8.4 uses onnxslim for `simplify=True`.
  CLAUDE.md updated.
- **`[export]` extra pinned** (onnx 1.23.2, onnxslim 0.1.99, onnxruntime 1.32.0). CI installs it
  (small, CPU-only) so the graph helpers are tested. The C++ engine in M3 uses ONNX Runtime 1.32.0
  as well, so the Python parity numbers and the C++ results come from the same runtime release.
- **`models/model.json` is the model's description; Ultralytics' ONNX metadata is left as written.**
  The metadata still says `dynamic: True` (the export argument). Ultralytics' ONNX backend treats
  any model with a symbolic batch dim as dynamic anyway, so editing it would change nothing.
- **Re-exporting gives a different ONNX file hash** (Ultralytics writes the export date into the
  metadata); the weights are identical. So `model.json` and later artefacts (golden files, parity
  report) record the SHA-256 of the exact `.onnx` they were made from, not "the model".
- **The engine always letterboxes to the full 256 x 256.** Ultralytics' `predict` defaults to
  `rect=True`, which pads non-square images only to a multiple of 32. A fixed input shape is needed
  for TensorRT engines and batching. Identical on NEU-DET (square images). Comparisons with
  Ultralytics use `predict(..., rect=False)`.
- **Class-aware NMS is computed exactly per class**, not with Ultralytics' coordinate offset
  (`class * 7680` px added in float32 on CPU). The offset costs precision: a measured box with
  exact IoU 0.500046 became 0.499963 and survived NMS in Ultralytics. The reference matches
  Ultralytics' NMS run in float64 exactly; the C++ engine follows the reference.
- **Letterbox rounding is round-half-to-even** (Python's `round`). C++ must use `std::nearbyint`
  on doubles, not `std::round` (example: 301 px at scale 0.5 becomes 150, not 151). Tested.
- **`opencv-python` is a core dependency** (not `-headless`): `cv2.resize(INTER_LINEAR)` is needed
  to match Ultralytics' letterbox bit-for-bit, and ultralytics itself depends on `opencv-python`
  (two cv2 packages in one environment conflict).
- **Python `decode` and `nms` written by Claude, at the owner's request** (the plan had the owner
  write them). The C++ versions in M3 stay owner-written per CLAUDE.md, with the Python reference
  and its tests as the spec.
- **Tests that need local artefacts use markers** (`needs_ultralytics`, `needs_model`,
  `needs_data`, root `conftest.py`); they are skipped with a reason in CI. Comparisons with
  Ultralytics (letterbox and scale_boxes bit-identical, decode+NMS identical) therefore run
  locally only.
- **mypy treats ultralytics, torch, onnxruntime and onnxslim as `Any`** (`follow_imports = "skip"`):
  they are installed locally but not in CI, and mypy must give the same result in both.
  `python/tests` became a package (`__init__.py`) so the two `conftest.py` files do not clash.

## 2026-12-13 (M2b: engine input, parity, golden files, Python latency)

- **Ultralytics' val runs NEU-DET at 288 x 288, not 256.** `Model.val` defaults to `rect=True`;
  val batches are padded to `ceil(shape * imgsz / 32 + 0.5) * 32` (`pad = 0.5`), which is 288 for
  square images. The 256 px image sits in a 16 px border of 114. Found when the 256-input ONNX
  model rejected val's 288 batches. So every mAP published so far (M1 test, M2a val) was measured
  with that border.
- **The engine input is 288: letterbox to 256, then a 16 px border (owner's decision;
  supersedes the M2a entry "always letterboxes to the full 256 x 256").** Measured
  on val (YOLO11n, CPU), because the input variant is a model-selection choice:

  | Input | val mAP50 | val mAP50-95 | CPU inference |
  |---|---|---|---|
  | plain 256 | 0.713 | 0.402 | 10.0 ms |
  | **256 + 16 px border = 288** | **0.741** | **0.408** | 13.5 ms |
  | scaled to 288, no border | 0.681 | 0.368 | 14.4 ms |

  The border is worth +0.027 val mAP50, more than YOLO11n vs YOLO11s; simply scaling up hurts.
  Cost: about 35% more compute. On test, plain 256 would give 0.754 / 0.438 instead of
  0.775 / 0.461. Why the border helps is not verified. A plausible cause: many NEU-DET boxes
  touch the image edge, and the border gives the network context there.
- **Parity criteria and results** (`benchmarks/results/parity_onnx.json`, test split plus 20
  padded crops). Raw outputs are reported but have no pass threshold. Detections must match one
  to one: same class, IoU > 0.99, score difference < 1e-3. An unmatched detection is tolerated
  only if its score is within 1e-3 of the confidence threshold. Test mAP must agree within
  0.002. Results: 700/700 matched (min IoU 0.99999, max score diff 3.8e-6), and mAP is identical
  to 4 decimals (0.7751 / 0.4609).
- **The reference is compared with Ultralytics' building blocks, not with `predict`.** In predict
  mode `rect=True` means "pad to a multiple of 32", and no predict option adds the val border.
  parity.py therefore chains Ultralytics' `LetterBox(256)`, `LetterBox(288, scaleup=False)`,
  `/255`, `non_max_suppression` and `scale_boxes(ratio_pad=...)`, which is the val order.
- **PyTorch is run through Ultralytics' `AutoBackend` (Conv+BN fused)**, i.e. exactly what
  Ultralytics runs for a `.pt`. AutoBackend resets torch's thread count (`select_device`), so the
  runner sets it afterwards and the benchmark records the effective value. Found because
  PyTorch at "4 threads" was as slow as at 1.
- **Golden file format: raw little-endian float32 `.bin` (no header) + PNG + `manifest.json`.**
  The C++ side needs no `.npy` parser. Expected detections are JSON numbers that are exact float32
  values written as doubles. NEU-DET cases store only the raw output (one test image per class).
  Images are stored only for synthetic cases. Total about 0.9 MB, mostly the eight 68 KB raw
  tensors. `*.bin` is marked binary in `.gitattributes`, so git never touches line endings. CI
  recomputes every model-free expectation (`verify()`), and a tampered raw file is detected.
- **The letterbox rounding case is a 512 x 5 image** (scale 0.5: 2.5 -> 2 with round-half-even,
  3 with `std::round`). A half-pixel case needs a side of at least 512 at target 256.
- **The Python latency covers only the model call**, batch 1, on a fixed synthetic input; pre- and
  postprocessing are timed in the C++ pipeline (M5). The file is labelled with the CPU model
  (`i5-7300HQ`), never the host name. The power plan and mains power are recorded (Windows),
  because laptop throttling dominates the tails. The committed run used the "Balanced" plan with
  other programs running: medians are representative, p99 is not.

## 2026-12-14 (M3a: C++ build system)

- **vcpkg in manifest mode, `builtin-baseline` d07e37a (vcpkg master, 2026-12-12).** The baseline
  pins every port version (OpenCV 4.14.0, gtest 1.18.0, CLI11 2.7.2, spdlog 1.17.0, nlohmann-json
  3.12.0). vcpkg is a separate clone at that commit (`VCPKG_ROOT`), not a submodule: CI and Docker
  read the commit from `vcpkg.json`, so there is one source of truth. Locally, vcpkg and its caches
  live on D: (C: had under 4 GB free).
- **ONNX Runtime: the official prebuilt release, not the vcpkg port.** Checked: the vcpkg port
  does provide 1.32.0 (port-version 1), so by the rule "vcpkg only if it has exactly that version"
  vcpkg would apply. It was overruled (agreed with the owner), because the port builds ORT from
  source with about 20 vcpkg dependencies (protobuf, abseil, onnx, eigen, re2, ...). That is the same
  version number but not the same binary as the Python wheel used for the parity runs, and it means
  about an hour of compiling per cache miss. M4 also needs ORT with CUDA/TensorRT on Colab, which
  ships as official prebuilt packages. The release archive's SHA-256 (from the GitHub release API)
  is checked on download (`cmake/FetchONNXRuntime.cmake`). `cmake/FindONNXRuntime.cmake` checks
  the `VERSION_NUMBER` file (`EXACT 1.32.0`), and a test checks the loaded DLL's version.
  Windows has an older `onnxruntime.dll` in System32 (WinML); ours is copied next to the
  executables, which Windows searches first.
- **OpenCV with `default-features: false`**, plus jpeg, png, highgui (and win32ui on Windows).
  No GTK on Linux: it would pull a large GUI stack into a headless CI/Docker build. No ffmpeg until
  M5 needs video files. The port has no switches for the small standard modules (features2d,
  flann, photo, ...), so they are built but not linked.
- **OpenCV versions differ: C++ 4.14 (vcpkg has no OpenCV 5), Python 5.1 (opencv-python).** The
  golden letterbox canvases come from Python. `Golden.OpenCvResizeMatchesPythonOpenCv` checks that
  this build's `cv::resize(INTER_LINEAR)` reproduces the resized region of every golden canvas
  bit-exactly. If it ever fails, pin opencv-python to the C++ version and regenerate the golden
  files.
- **Linux uses an overlay triplet `x64-linux-release`** (static libraries, Release only): it
  halves the dependency build time. Debug code linking Release libraries is ABI-safe with GCC. On
  Windows both configurations are built, because MSVC Debug code cannot link Release C++
  libraries (`_ITERATOR_DEBUG_LEVEL`/CRT mismatch).
- **CI binary caching: the `files` provider plus `actions/cache`.** vcpkg's GitHub Actions cache
  provider (`x-gha`) was removed in 2025. NuGet on GitHub Packages would need a personal access
  token. The cache folder is restored by prefix and saved only when vcpkg added archives (for
  example after a baseline update or a runner compiler update, which changes the ABI hash), so
  unchanged runs do not upload hundreds of MB. vcpkg is fetched as a shallow clone of the baseline
  commit, which is enough because only the baseline versions are used (tested locally).
- **Docker builds the vcpkg packages in a layer that depends only on the manifest**
  (`vcpkg.json`, `vcpkg-configuration.json`, triplets). In CI, buildx's GitHub cache
  (`type=gha`) keeps that layer, so source changes do not rebuild OpenCV.
- **Golden-file readers are test code with their own types** (`cpp/tests/golden.hpp`), independent
  of the engine's future `LetterboxInfo` and detection types, so tests compare the engine against
  data, not against itself. JSON numbers are read as `double` and cast to `float` (exact).
  `std::getenv` triggers MSVC's C4996 under `/W4 /WX`, so Windows uses `_dupenv_s`.
- **`gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)`:** the test executable is listed when ctest
  runs, after the DLLs have been copied, instead of right after linking.

## 2026-12-15 (M3b: letterbox and postprocessing in C++)

- **Change of working mode:** the owner is new to C++ and asked Claude to write the remaining code,
  including the core pieces that CLAUDE.md originally reserved for the owner. CLAUDE.md is updated;
  the code carries comments on every non-obvious line instead.
- **Exact equality against the golden files, no tolerance.** The C++ code repeats the reference's
  float32 operations in the same order, and x86-64 compilers neither keep excess precision nor fuse
  multiply-adds by default, so all 8 detection cases (predict and val thresholds, input and
  original space) and all 7 letterbox canvases match bit for bit on MSVC.
- **unletterbox divides in float32 by the gain cast to float**, because NumPy 2 converts the Python
  float scalar to float32 before dividing a float32 array (NEP 50). Measured on 100,000 random
  coordinates: dividing in double and rounding afterwards differs in the last bit for 19-28 % of
  values, depending on the gain.
- **NMS uses `std::stable_sort` on the candidates** (decode keeps anchor order), which reproduces
  the reference's tie rule (equal scores: lower anchor index first). It only scans later entries
  for suppression: earlier ones are already kept or suppressed. O(n^2) is fine: at most 1701
  candidates (in practice a few hundred at conf 0.001).
- **API:** `letterbox()` returns the canvas and writes `LetterboxInfo` through a reference, which
  is assigned last so a throwing call leaves it unchanged. `to_input()` writes into a caller-owned
  float buffer, so the backend can later fill its input tensor without a copy. `nms()` takes its
  vector by value (callers can move it in). `max_det == 0` returns no detections. OpenCV is a
  PUBLIC dependency of the library because `cv::Mat` appears in `letterbox.hpp`.

## 2026-12-15 (M3c: backend interface and ONNX Runtime backend)

- **`IBackend` only runs the network** (float NCHW batch in, raw output out). Letterbox, decode and
  NMS are shared code outside it, so the M4 backends differ only in the runtime and the benchmark
  compares like with like. Sizes are read from the model (`ModelShape`), not hard-coded.
- **The ONNX Runtime backend is exposed through a factory** (`make_ort_backend`), and the library
  links ONNX Runtime privately. Users of the library do not need its headers.
- **No extra copies:** the input and output tensors wrap the caller's buffers. The output is a
  reusable `std::vector<float>`, so repeated calls with the same batch size do not reallocate it.
- **Session settings equal the Python runner's** (all graph optimizations, sequential execution,
  optional intra-op thread count), so C++ and Python latencies are comparable.
- **Signature checks at load time:** one float32 input `[N, C, H, W]`, one float32 output
  `[N, K, A]`, only N may be dynamic. A wrong model fails when loaded, with its path in the message.
- **CI tests use a generated model.** The trained model is never committed, so tests that need it
  are skipped in CI. `cpp/tests/toy_model.cpp` writes a weightless one-node (Reshape) `.onnx` at
  run time, which tests loading, batching and error handling on both platforms. Encoding the
  protobuf by hand takes about 40 lines and avoids a protobuf/onnx dependency and a committed
  `.onnx` file.
- **Tolerances with the real model** (local, `EDGE_MODEL_PATH`): raw output 1e-3, boxes 1e-2 px,
  scores 1e-4. ORT's kernels depend on the CPU's instruction set, so exact equality is not
  guaranteed on other machines. On the machine that made the golden files, the largest raw
  difference is below 1e-6.
- **The tests do not use GoogleMock.** vcpkg's `gmock.dll` contains its own copy of GoogleTest. With
  both DLLs linked on Windows, tests register in one copy while `gtest_main` runs the other, and
  the executable reports no tests.

## 2026-12-15 (M3d: Detector and command-line program)

- **`Detector` receives its backend from outside** (dependency injection) instead of creating it
  from a model path. It does not depend on ONNX Runtime, M4 adds backends without changing it, and
  tests pass a fake backend that replays the golden raw outputs. So CI checks the whole pipeline
  exactly, without the trained model.
- **Class names are a constant in C++** (`class_names.hpp`): the project has one dataset, and the
  engine should not need a second file next to the model. Unknown ids are shown as "class N".
- **The program is built only with `EDGE_WITH_ORT=ON`** (its only backend until M4). The CMake target
  is `edge_inspect_cli` because the library target is already named `edge_inspect`.
- **Results go to stdout, logs to stderr**, so the output can be piped. Image files are read and
  written through `std::filesystem::path` plus `cv::imdecode`/`imencode`, because `cv::imread` fails
  on Windows for names outside the system code page.
- **Small images are enlarged before drawing** (longer side at least 640 px): on a 200 x 200 image the
  labels would cover the defects.
- The printed time is one `detect()` call, a rough indication only. M5 does the real benchmark.

## 2026-12-15 (M4a: OpenVINO backend)

- **OpenVINO 2026.5.1 as the official prebuilt archive,** like ONNX Runtime, although the vcpkg port
  has the same version. The port compiles the whole toolkit; the archive is what users deploy. On
  Linux the Ubuntu 22.04 package is used everywhere, because it needs the oldest glibc (Colab, CI and
  Docker all run it).
- **Backends are created by name** (`make_backend("openvino", ...)`), which replaces the public
  `make_ort_backend`. Signature and argument checks are shared (`signature.cpp`), so all backends
  accept and reject the same models with the same messages. `backend_test.cpp` runs every test for
  every backend in the build.
- **OpenVINO compiles one model per batch size.** The exported model has a dynamic batch, and
  OpenVINO is slower with dynamic shapes: median 10.4 ms against 9.7 ms at batch 1 (i5-7300HQ, 3
  alternating rounds of 150 runs). The backend therefore fixes the batch size before compiling and
  keeps the result. ONNX Runtime does not gain from a fixed batch (less than 1 %), so it keeps the
  dynamic model.
- **float32 is requested explicitly.** On newer CPUs OpenVINO would switch to bf16, and the benchmark
  would then compare different precisions.
- **Result:** ONNX Runtime and OpenVINO give identical program output on all 270 test images (670
  detections; scores to 2 decimals, boxes to 0.1 px).
- **Runtime libraries.** OpenVINO loads its CPU plugin and ONNX reader by name at run time. On Windows
  they are copied next to the programs, all of which now go to `<build>/bin` so the files (270 MB in
  Debug) exist once per build. The Linux archive has no RPATH, so `libtbb.so` would not be found
  without `setupvars.sh`; our programs carry a `DT_RPATH` instead (`--disable-new-dtags`).
- **No latency ranking yet.** During these measurements the laptop slowed from about 10 to 16 ms for
  both engines, probably thermal throttling. M5 needs alternating runs and a check for this.

## 2026-12-15 (M4b: ONNX Runtime CUDA and TensorRT backends)

- **Versions follow Colab,** the only GPU machine of the project: CUDA 13, TensorRT 11.5, ONNX Runtime
  1.32.0 in its `gpu_cuda13` package (the same version as on the CPU). The T4 (Turing) is still
  supported by TensorRT 11.5.
- **The precision comes from the model file.** TensorRT 11 only builds strongly typed networks; the
  FP16 switch of older versions is gone. `edge_inspect.fp16` therefore writes a second model,
  `yolo11n.fp16.onnx`. Input and output stay float32, so the C++ code is the same for both. INT8
  works the same way but needs calibration and an accuracy check, so it is a separate step (M4c).
- **The whole network is FP16.** Keeping the final box arithmetic in float32 was tried and did not
  help (270 test images, ONNX Runtime CPU):

  | Model | mAP50 | mAP50-95 |
  |---|---|---|
  | FP32 | 0.7751 | 0.4609 |
  | FP16 | 0.7742 | 0.4597 |
  | FP16, box arithmetic in FP32 | 0.7741 | 0.4588 |

  At the default thresholds, 669 of 670 FP32 detections have a partner in the FP16 run.
- **TensorRT builds one engine per batch size,** like the OpenVINO backend. Engines can be cached on
  disk. The file name contains the model's hash, the batch size, the TensorRT version and the GPU,
  because an engine is only valid for that combination. An unreadable cache file is rebuilt.
- **`infer()` copies through ordinary memory and waits for the GPU.** This keeps `IBackend` the same
  for every engine. Pinned memory or overlapping copies are possible optimizations, to be decided
  with measurements in M5.
- **Our own `FindTensorRT.cmake`:** TensorRT's CMake package requires all its optional parts, and
  CMake's `FindCUDAToolkit` requires the `nvcc` compiler. The project needs neither.
- **CI compiles the GPU code but cannot run it.** GitHub's standard runners have no GPU. The job
  downloads only NVIDIA's headers and uses empty stand-ins for TensorRT's 2 GB library. The tests run
  on Colab (`EDGE_TEST_GPU=1`), so a GPU failure is only seen there.
- **GPU tolerances are wider** than on the CPU (raw output and boxes 0.1 px, scores 1e-3), because GPU
  kernels add numbers in another order. They were chosen before the first GPU run.
- **`edge_inspect --json` and `edge_inspect.compare`** check whole programs against each other with the
  matching rule of the parity check (IoU > 0.99, score difference < 1e-3). On the laptop, OpenVINO
  matches ONNX Runtime for all 670 detections (largest score difference 3.1e-6).
- **Colab has CUDA 12 and 13 libraries with the same file names.** The notebook installs the ones ONNX
  Runtime asks for into a separate folder and searches it first.
- **First GPU run (Colab T4, `benchmarks/results/gpu_backends_t4.json`):** ONNX Runtime CUDA and
  TensorRT FP32 match the CPU on all 670 test detections (largest score difference 4.3e-6, far
  inside the chosen tolerances). TensorRT FP16 pairs all 670 and adds 3. Per image: CPU 19.5 ms,
  ONNX Runtime CUDA 3.7 ms, TensorRT FP32 2.8 ms, FP16 3.1 ms. That FP16 is not faster is not
  explained yet. The times include pre- and postprocessing on the CPU, and the FP16 model has extra
  casts for its float32 input and output. M5 measures the model alone before drawing conclusions.
- **A test read freed memory and passed on Windows by luck:** `GetTensorTypeAndShapeInfo()` returns a
  view into an `Ort::TypeInfo`, and the test called it on a temporary. Only the Linux run showed it.

## 2026-12-18 (M4c: INT8, and mAP of the engine's own output)

- **mAP without Ultralytics (`edge_inspect.metrics`).** The C++ engine's detections and the FP16/INT8
  files must be scored with the same metric as the M1 training results. The module re-implements
  Ultralytics 8.4.236 (COCO-style greedy matching, 101-point AP); a test compares it with
  Ultralytics' own functions on random data. Fed with detections made Ultralytics' way (several
  classes per box, unclipped boxes), it reproduces `yolo val` exactly: test 0.7751 / 0.4609, val
  0.7408 / 0.4083. The engine's own detections score 0.7759 / 0.4617 on test, because it clips boxes
  to the image (0.0007 of the 0.0008) and keeps one class per box.
- **INT8 is a QDQ model, written by ONNX Runtime's static quantization.** TensorRT 11 has no INT8
  switch; it reads the precision from QuantizeLinear/DequantizeLinear pairs, as it reads FP16 from
  the file. TensorRT also decides: symmetric scales (zero point 0), biases left in float32, and only
  Conv and MatMul quantized.
- **Calibration on 256 train images,** evenly spread over the sorted file list. Val and test are
  never used for calibration.
- **Layers kept in FP32, chosen in two steps.** First a sensitivity analysis on train images: each of
  the 90 Conv/MatMul layers quantized alone, change of the raw output measured on 32 calibration
  images. The first three blocks (fine detail at high resolution) and the DFL convolution change the
  boxes most, one head convolution changes the class scores most. Then candidate sets were compared
  on the val split (minmax calibration):

  | Kept in FP32 | Layers | val mAP50 | val mAP50-95 |
  |---|---|---|---|
  | nothing | 0 | 0.7018 | 0.3630 |
  | DFL | 1 | 0.7027 | 0.3745 |
  | DFL, MatMuls | 3 | 0.7066 | 0.3804 |
  | DFL, MatMuls, first three blocks | 9 | 0.7294 | 0.4013 |
  | **same + class-score conv `cv3.1.2` (chosen)** | **10** | **0.7329** | **0.4034** |
  | 15 most sensitive by score and by box | 21 | 0.7340 | 0.4067 |
  | (FP32 model) | 90 | 0.7418 | 0.4087 |

  Ten layers recover most of the loss; 21 gain another 0.001 mAP50 for twice as many FP32 layers.
  Minmax and entropy calibration gave the same result; percentile (99.999) was 0.006 lower.
- **The attention MatMuls stay FP32:** they multiply softmax probabilities, which are never negative,
  so symmetric INT8 wastes half of its 256 levels on them.
- **OpenVINO needs a second INT8 file.** OpenVINO 2026.5 runs the symmetric INT8 model wrongly
  (test mAP50 0.012, while ONNX Runtime gets 0.774 from the same file). Quantizing one layer, or
  only the head, is fine; quantizing either half of the layers between blocks 10 and 16 lowers mAP50
  to 0.65 and 0.59 (on every third test image), both halves together collapse it: an error that accumulates, not one broken layer.
  With uint8 activations and a zero point (`--asymmetric`, `yolo11n.int8-asym.onnx`) OpenVINO
  gives test mAP50 0.768. The cause inside OpenVINO was not found. TensorRT accepts only the
  symmetric form, hence two files.
- **Test results (CPU, the engine's own output), reported once after the choices above:**

  | Engine | Model | test mAP50 | test mAP50-95 |
  |---|---|---|---|
  | ONNX Runtime | FP32 | 0.7759 | 0.4617 |
  | ONNX Runtime | FP16 | 0.7750 | 0.4606 |
  | ONNX Runtime | INT8 | 0.7737 | 0.4515 |
  | OpenVINO | FP32 | 0.7759 | 0.4617 |
  | OpenVINO | FP16 | 0.7748 | 0.4599 |
  | OpenVINO | INT8 (uint8 activations) | 0.7676 | 0.4562 |

  INT8 costs 0.002 mAP50 and 0.010 mAP50-95 on ONNX Runtime: boxes get slightly less precise, the
  defects are still found.

## 2026-12-18 (M5: threaded pipeline and benchmark)

- **Three stages, three threads, two bounded queues.** Preprocessing (source + letterbox), inference
  and postprocessing (decode, NMS, unletterbox) run at the same time on different frames, so the
  throughput is set by the slowest stage instead of the sum. One thread per stage plus FIFO queues
  keeps the input order without sequence numbers or reordering.
- **Inference runs on the thread that calls `run()`.** The backend is only ever used from the thread
  that owns it; some runtimes (CUDA contexts) prefer that.
- **Bounded queues give back-pressure.** A full queue makes the producer wait, so a fast stage cannot
  fill the memory with frames. Capacity 4 by default: more frames in flight only add latency.
- **Batching takes what is waiting and never waits for more** (`max_batch`). Waiting for a full batch
  would add latency whenever frames arrive slowly.
- **Errors stop everything and reach the caller.** The first exception of any stage is stored, every
  queue is closed (waiting threads wake up and leave), the threads are joined, and `run()` rethrows
  it. A guard joins the threads also when `run()` itself is left by an exception, because destroying
  a joinable `std::thread` terminates the program.
- **`Detector` exposes its steps** (`preprocess`, `postprocess`, `backend().infer`), so the pipeline and
  `detect()` share one implementation. The steps only read the options and the model's shape, so
  they may run on other threads while the backend runs.
- **The pipeline tests need no timing.** A fake backend picks its output from the input image, so
  the order of results is checked; batching is forced by holding the first inference until enough
  frames wait, instead of by sleeping.
- **Benchmark (`edge_inspect_bench`):** the model alone, `detect()` frame after frame, and the
  pipeline, for every backend/model pair on images in memory. The pairs take turns in three rounds,
  and the spread of the round medians is reported, because the laptop slowed from 10 to 16 ms
  during M4a without warning. Method: benchmarks/README.md.
- **Google Benchmark for the code around the network** (`edge_inspect_micro_bench`): letterbox,
  input conversion, decode and NMS, at the inference and at the evaluation thresholds.
- **Laptop speed (i5-7300HQ, mains power, 5 rounds).** Model alone at batch 1: ONNX Runtime FP32
  9.4 ms, FP16 9.0, INT8 19.3, INT8 uint8 activations 12.3; OpenVINO FP32 8.9, FP16 8.8, INT8 7.3.
  ONNX Runtime's INT8 is slower than FP32 here: without VNNI the int8 kernels gain little and the
  QDQ conversions cost extra. OpenVINO fuses them and wins. The pipeline gains only 0-5 % over
  `detect()` because the network is about 85 % of a frame and already uses all cores. A first run
  with 3 rounds varied by up to 34 % between rounds and was not published.

## 2026-12-18 (M6: README, demo, release v0.1)

- **README tables are generated, not typed.** `python -m edge_inspect.report --write` fills the block
  between the `benchmark-tables` markers from `benchmarks/results/*.json`, and a test fails when the
  README no longer matches the files. So a published number always has a result file behind it.
- **The demo GIF shows the program's text output, not pictures.** NEU-DET images may not be
  republished (unclear licence), and an image with boxes drawn on it is still the image. The GIF is
  rendered from the real stdout of `edge_inspect` (`scripts/make_demo_gif.py`), so it cannot show
  anything the program did not print.
- **No speed numbers measured on battery.** The laptop throttles on battery; such runs are not
  published (benchmarks/README.md). The CPU speed results are added when measured on mains power.
- **Version 0.1.0** in CMake, vcpkg.json and pyproject.toml; changes are listed in CHANGELOG.md.
- **T4 results (Colab, one session).** All six GPU runs work. mAP50: ONNX Runtime CUDA and TensorRT
  FP32 0.7759 (as on the CPU), FP16 0.7749 / 0.7747, TensorRT INT8 0.7682. Model alone at batch 1:
  TensorRT FP16 1.5 ms, FP32 2.0, INT8 2.6; ONNX Runtime CUDA FP32 3.0, FP16 4.2. INT8 is slower
  than FP16, probably because TensorRT 11 runs the unquantized layers of the QDQ model in FP32 and
  converts between precisions. Four of five T4 rows have one differing round of three (Colab is
  shared); they are published with their spread, and the README draws only conclusions that hold
  in every round or says so. Re-running costs a Colab session and would not remove the sharing.
