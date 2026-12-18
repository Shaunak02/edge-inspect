# Benchmarks

How the numbers in the main [README](../README.md) are produced. Every table there is generated
from the JSON files in [results/](results/) by `python -m edge_inspect.report --write`, and a test
(`python/tests/test_report.py`) fails if the README and the files disagree.

## Result files

| File | Made by | Content |
|---|---|---|
| `train_<model>[_val].json` | `edge_inspect.evaluate` (M1) | Ultralytics validation of the PyTorch weights |
| `parity_onnx.json` | `edge_inspect.parity` (M2) | PyTorch vs ONNX Runtime: raw outputs, detections, mAP |
| `latency_python_<cpu>.json` | `edge_inspect.bench` (M2) | Python model latency, ONNX Runtime vs PyTorch |
| `gpu_backends_t4.json` | notebook 02 | detections of every GPU backend against ONNX Runtime on the CPU |
| `accuracy_<device>.json` | `edge_inspect.accuracy` | mAP of the C++ engine's own detections |
| `bench_<device>.json` | `edge_inspect_bench` | latency and throughput of the C++ engine |

## Accuracy

The C++ program runs over the 270 test images with the validation thresholds and writes its
detections to a file; `edge_inspect.accuracy` scores them:

```sh
edge_inspect --no-save --conf 0.001 --iou 0.7 --max-det 300 --backend openvino \
    --model models/yolo11n.onnx --json run.json data/neu_det/images/test/*.jpg
python -m edge_inspect.accuracy --run run.json --split test --device "Core i5-7300HQ" \
    --out benchmarks/results/accuracy_i5-7300HQ.json
```

`edge_inspect.metrics` computes mAP as Ultralytics 8.4 does. Fed with detections made the
Ultralytics way, it reproduces `yolo val` exactly (test mAP50 0.7751, mAP50-95 0.4609). The engine
scores 0.7759 / 0.4617 because it clips boxes to the image and keeps one class per box
(docs/decisions.md, M4c). All rows of the accuracy table use the engine's way, so they compare
precisions and backends, not evaluation tools.

## Speed

```sh
edge_inspect_bench --run onnxruntime=models/yolo11n.onnx --run openvino=models/yolo11n.onnx \
    --batch 1,8 --rounds 3 --device "Core i5-7300HQ" \
    --out benchmarks/results/bench_i5-7300HQ.json data/neu_det/images/test/*.jpg
```

For every backend/model pair, on the test images held in memory:

- **model:** `IBackend::infer` alone. 30 untimed calls, then 300 images per round as single calls
  (batch 1) or 37 calls of 8 (batch 8). Median, 95th and 99th percentile of the call times.
- **detect():** letterbox, model and NMS for one frame after another (500 frames per round), as the
  `edge_inspect` program does it.
- **pipeline:** the same 500 frames through `Pipeline`: preprocessing, inference and postprocessing
  on three threads with bounded queues between them, so that they overlap.
- **rounds:** all pairs take turns, three times. If the machine changes speed (heat, power saving,
  other programs), all pairs are affected alike, and the spread of the per-round medians shows it.
  The README reports it per row.

Inputs are real test images, because INT8 and FP16 results depend on the values. Images are decoded
before timing, so disk and JPEG decoding are not measured.

## Rules for publishing numbers

- Laptop: mains power. Battery operation slows the processor; such runs are not published.
- A spread above about 10 % means the machine changed speed during the run: measure again.
- Each GPU number comes from one Colab session; the notebook records the GPU, driver, TensorRT
  version and commit next to the results.
- Micro-benchmarks of the code around the network (letterbox, decode, NMS) are in
  `edge_inspect_micro_bench` (Google Benchmark); they are not part of the tables.
