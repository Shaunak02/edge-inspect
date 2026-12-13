# Model I/O contract

What the C++ engine must do around `models/yolo11n.onnx` to reproduce the Python results exactly.
The NumPy reference implementation is [`python/edge_inspect/reference.py`](../python/edge_inspect/reference.py).
Its tests compare it with Ultralytics. The reference and the C++ engine are tested against the
same golden files (`tests/golden/`, M2b).

Every rule below was checked in the Ultralytics **8.4.236** source; the citations are
`file:line` in the `ultralytics` package. Checked end to end, the reference pipeline with ONNX
Runtime reproduces `YOLO("yolo11n.onnx").predict(..., rect=False)` exactly on all 270 test images
and on non-square crops. Boxes match with IoU 1.000000, and scores are identical.

## 1. The model file

| | |
|---|---|
| File | `models/yolo11n.onnx` (never committed; `python -m edge_inspect.export`) |
| Description | `models/model.json`: SHA-256, opset, shapes, class names, library versions |
| Opset | 17 (default domain) |
| NMS in graph | no: NMS is done by the engine (section 5) |

| | Name | Shape | Type |
|---|---|---|---|
| Input | `images` | `[N, 3, 256, 256]` | float32 |
| Output | `output0` | `[N, 10, 1344]` | float32 |

Only `N` (batch) is dynamic. Height and width are fixed to 256, so the engine always feeds a full
256 x 256 letterbox. Batch 4 gives bitwise the same output as four batch-1 runs on ONNX Runtime CPU.

Classes (output order): `0 crazing, 1 inclusion, 2 patches, 3 pitted_surface, 4 rolled-in_scale,
5 scratches`.

## 2. Preprocessing: image to input tensor

1. **Read as 3-channel BGR uint8.** Ultralytics reads images with `cv2.imread(path, IMREAD_COLOR)`
   (`utils/patches.py:23`). This replicates a grayscale image into 3 identical channels. NEU-DET JPEGs
   decode as 200 x 200 x 3. A single-channel input gets the same treatment (`cv2.COLOR_GRAY2BGR`).
2. **Letterbox to 256 x 256** (`data/augment.py:1680` `LetterBox`, defaults `auto=False`,
   `scaleup=True`, `center=True`, `padding_value=114`, `INTER_LINEAR`). For an `h x w` image:

   ```text
   r      = min(256 / h, 256 / w)                       # double; scales up as well as down
   new_w  = max(round(w * r), 1),  new_h = max(round(h * r), 1)
   dw     = (256 - new_w) / 2,     dh    = (256 - new_h) / 2
   top    = round(dh - 0.1),       bottom = round(dh + 0.1)
   left   = round(dw - 0.1),       right  = round(dw + 0.1)
   ```

   (`augment.py:1797`, `:1803`, `:1816`)

   - **`round` is Python's `round`: round half to even.** In C++ use `std::nearbyint` (with the
     default rounding mode) on a `double`, **not** `std::round`. Example: `h=512, w=301`
     gives `r=0.5` and `w*r=150.5`, so `new_w=150`; `std::round` would give 151.
   - The `-0.1`/`+0.1` puts the extra pixel of an odd padding at the bottom/right
     (`dh = 77.5` gives `top=77, bottom=78`).
   - Resize only if `(new_h, new_w) != (h, w)`: `cv2.resize(img, {new_w, new_h}, INTER_LINEAR)`
     (`augment.py:1845`).
   - Pad with `cv2.copyMakeBorder(..., BORDER_CONSTANT, (114, 114, 114))` (`augment.py:1853`).
   - NEU-DET images are 200 x 200, so they are **resized to 256 x 256 with no padding**. Padding
     only occurs for non-square inputs (synthetic tests, other cameras).
3. **To tensor** (`engine/predictor.py:203-204`): HWC to CHW, **BGR to RGB** (channel 0 of the tensor
   is the image's R), `float32`, then **divide by 255** (division, not multiplication by `1/255`;
   the results can differ in the last bit). Layout NCHW, contiguous.

> Ultralytics' `Model.predict` defaults to `rect=True` (`engine/model.py:546`). Then `.pt` models
> and batch-dynamic ONNX models are padded only up to a multiple of 32 (a 150 x 200 image becomes
> 192 x 256), not to 256 x 256. The engine always uses the full 256 letterbox, because the ONNX
> input is fixed at 256 and TensorRT engines and batches need one shape. On NEU-DET (square
> images) both give the same result. To compare Ultralytics with the engine on other images, call
> `predict(..., rect=False)`.

## 3. Output layout

`output0[n]` is `[10, 1344]`: **channel-major**, one column per anchor. For anchor `a`:

| Row | Meaning |
|---|---|
| 0, 1 | box centre `cx, cy` in **letterboxed input pixels** (0-256) |
| 2, 3 | box width and height `w, h` in input pixels |
| 4-9 | score of each of the 6 classes, **already passed through the sigmoid** (0-1) |

There is **no objectness channel** (YOLOv8/11 heads are anchor-free and objectness-free): the
head returns `cat(boxes, scores.sigmoid())` (`nn/modules/head.py:217`). Boxes are already decoded
(distribution focal loss, anchor points and strides are inside the graph).

Anchors: `1344 = 32*32 + 16*16 + 8*8`, from strides 8, 16, 32 in that order, row-major within each
grid. The engine does not need the anchor positions; the order only matters for tie-breaking.

In memory, the value for row `k`, anchor `a` of batch item `n` is at
`out[(n * 10 + k) * 1344 + a]`.

## 4. Decode (`reference.decode`)

For each anchor (`utils/nms.py:93` and following):

1. `score = max(class scores)`, `class_id = argmax` (first class on ties).
2. Keep the anchor only if **`score > conf`** (strictly greater).
3. Box to corners (`utils/ops.py:359` `xywh2xyxy`, float32):
   `x1 = cx - w/2, y1 = cy - h/2, x2 = cx + w/2, y2 = cy + h/2`.

One label per box (Ultralytics' `multi_label=False`, the predict default).

## 5. NMS (`reference.nms`)

Greedy, **class-aware**, on the decoded candidates of one image:

1. Sort candidates by descending score (stable: lower anchor index first on ties).
2. Walk the list. Keep a box unless an already kept box **of the same class** overlaps it with
   **IoU > iou** (strictly greater, as `torchvision.ops.nms`).
3. Stop after `max_det` kept boxes. Output is in descending score order.

IoU uses continuous coordinates: `area = (x2 - x1) * (y2 - y1)`, no `+1`; IoU is 0 if the union is 0.

Ultralytics gets class-awareness by shifting each box by `class_id * 7680` px and running one
NMS (`utils/nms.py:25`, `max_wh`). On CPU this happens in float32. Near the threshold the shift
changes the IoU slightly: a measured case had exact IoU 0.500046, which became 0.499963 after the
shift for class 5. The engine computes exact per-class IoU like the reference, so it can differ from
Ultralytics in such borderline cases. The reference agrees exactly with Ultralytics' NMS run in
float64. `max_nms = 30000` (the candidate cap before NMS) never applies: there are only 1344 anchors.

## 6. Back to the original image (`reference.unletterbox`)

Same order of operations as `utils/ops.py:216` `scale_boxes`, using the letterbox values from
section 2:

```text
gain_x = new_w / w,   gain_y = new_h / h            # per axis: new_w and new_h were rounded
x = (x - left) / gain_x,   y = (y - top) / gain_y   # for x1, x2 and y1, y2
clip x to [0, w], y to [0, h]                       # utils/ops.py:284 clip_boxes
```

Output boxes are `x1, y1, x2, y2` floats in original-image pixels (0 to `w`, 0 to `h`; continuous
coordinates, so a box covering the whole image is `0, 0, w, h`).

## 7. Thresholds

| Use | conf | IoU | max_det | Source |
|---|---|---|---|---|
| **Inference (engine default)** | **0.25** | **0.5** | **1000** | `engine/predictor.py:169`, `utils/__init__.py:978-979` |
| mAP evaluation | 0.001 | 0.7 | 300 | Ultralytics val defaults (`evaluate.py` passes them) |

In 8.4.236 the predict IoU default is `PREDICT_IOU = 0.5` (its comment says it gives the best COCO F1
at conf 0.25). 0.7 is the val default. The engine takes all three as configuration values; the
defaults above apply when they are not set.
