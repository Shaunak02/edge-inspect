# Golden files

Reference data for the C++ engine tests, produced by the Python reference pipeline
(`python/edge_inspect/reference.py`, contract in [docs/model_io.md](../../docs/model_io.md)).
Regenerate with `python -m edge_inspect.golden` (needs `models/yolo11n.onnx` and `data/neu_det`).
CI recomputes everything that does not need the model (`python/tests/test_golden.py`), so these
files cannot drift from the reference.

No NEU-DET pixels are stored: NEU-DET cases contain only the model's raw output. All stored
images are synthetic.

## Files

| Path | Content |
|---|---|
| `manifest.json` | describes every case (below) |
| `letterbox/<name>.in.png` | synthetic input image (8-bit, 1 channel = grayscale or 3 channels = BGR) |
| `letterbox/<name>.out.png` | expected preprocessed canvas, 288 x 288 x 3 BGR |
| `detections/<name>.raw.bin` | raw model output `output0` |
| `images/<name>.png` | synthetic input image of an end-to-end case (3-channel BGR) |

PNG is lossless; read it with `cv2::imread(path, cv2::IMREAD_UNCHANGED)` and compare
pixel-for-pixel.

**`.raw.bin` format:** the tensor's bytes only, no header. float32, little-endian, C order (last
index fastest), shape `[1, 10, 1701]` as given in the manifest. Value `(n, k, a)` is at float
index `(n * 10 + k) * 1701 + a`. Size: 68,040 bytes.

## manifest.json

```text
format_version   1
model            {file, sha256}: the exact .onnx file the raw outputs came from
preprocess       {letterbox_size: 256, border: 16}
letterbox[]      {name, input, input_shape [h, w(, c)], output, output_shape [288, 288, 3],
                  info {orig_h, orig_w, new_h, new_w, top, bottom, left, right}}
detections[]     {name, source, image (path or null), raw {file, dtype, byte_order, shape},
                  info {...as above, for this image},
                  expected {predict {conf, iou, max_det, input_space [...], original_space [...]},
                            val     {conf, iou, max_det, input_space [...]}}}
```

- `info.top` etc. are the total padding on each side, **including the 16 px border**. The resize
  target is `new_w x new_h`. Gains for mapping back are `new_w / orig_w` and `new_h / orig_h`.
- A detection is `[x1, y1, x2, y2, score, class_id]`. The numbers are exact float32 values
  written as decimal doubles. Parse them as `double` and cast to `float` to get the bit-exact
  float32. Detections are in descending score order (the NMS output order).
- `input_space`: pixels of the 288 x 288 model input (after decode and NMS). `original_space`:
  after mapping back to the original image and clipping (section 6 of model_io.md).
- `predict` uses the engine defaults (conf 0.25, IoU 0.5, max_det 1000). `val` (conf 0.001,
  IoU 0.7, max_det 300) gives many more candidates, so NMS is exercised harder.

## Cases

| Kind | Cases | What it tests |
|---|---|---|
| letterbox | square gray 200, wide 100x200, tall 300x120, 512x5 (rounding 2.5 -> 2), 1x999, exact 256, gray 101x256 (odd padding) | resize, padding split, border, gray to BGR, round half to even |
| detections, NEU-DET | one test image per class (raw output only) | decode, NMS, mapping back on real model outputs |
| detections, synthetic | 200x200 and 150x220 (padding) with image | the same, plus the full pipeline including the model |

Expected C++ results:
- **letterbox:** identical canvas and identical `info`.
- **postprocessing from `.raw.bin`:** the same detections. Use an exact `==` on class and order,
  and allow a float tolerance of about 1e-4 px for boxes and 1e-6 for scores, because C++ may
  evaluate float expressions in a different order.
- **end to end on the synthetic images (needs the model, local only):** raw output within 1e-3 of
  `.raw.bin`, and the same detections.
