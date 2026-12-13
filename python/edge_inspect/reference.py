"""NumPy reference pipeline for the exported model: the spec the C++ engine is tested against.

    image (BGR or gray, any size) -> preprocess (letterbox to 256 + 16 px border = 288, to_input)
        -> ONNX model -> decode -> nms -> unletterbox -> detections in original-image pixels

Each step reproduces Ultralytics 8.4.236; docs/model_io.md cites the source of every rule. The
border reproduces Ultralytics' val input for NEU-DET images (rect batches padded by half a stride),
on which all published mAP numbers are measured. Arithmetic follows the same types as
Ultralytics: letterbox geometry in Python float64 with Python's round() (round half to even), box
math in float32.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

PAD_VALUE = 114  # LetterBox(padding_value=114)
CONTENT_SIZE = 256  # the image is letterboxed to this size (training imgsz) ...
BORDER = 16  # ... then framed by this many pad pixels on every side (half a stride of 32)
INPUT_SIZE = CONTENT_SIZE + 2 * BORDER  # 288: the model's fixed input height and width
PREDICT_CONF = 0.25  # Ultralytics predict default (val uses 0.001)
PREDICT_IOU = 0.5  # Ultralytics PREDICT_IOU (val uses 0.7)
PREDICT_MAX_DET = 1000  # Ultralytics PREDICT_MAX_DET (val uses 300)

F32 = npt.NDArray[np.float32]
U8 = npt.NDArray[np.uint8]
I64 = npt.NDArray[np.int64]
ModelFn = Callable[[F32], F32]  # [1, 3, S, S] float32 -> [1, 4 + nc, A] float32


@dataclass(frozen=True)
class LetterboxInfo:
    """Geometry of one letterbox: original size, resized (unpadded) size and padding, in pixels.

    top/bottom/left/right are the total padding on each side, including any border.
    """

    orig_h: int
    orig_w: int
    new_h: int
    new_w: int
    top: int
    bottom: int
    left: int
    right: int

    @property
    def gain_x(self) -> float:
        """Per-axis scale (differs from gain_y by the rounding of new_w/new_h)."""
        return self.new_w / self.orig_w

    @property
    def gain_y(self) -> float:
        return self.new_h / self.orig_h


@dataclass(frozen=True)
class Detections:
    """N detections: boxes [N, 4] as x1, y1, x2, y2 (float32), scores [N], class_ids [N]."""

    boxes: F32
    scores: F32
    class_ids: I64

    def __len__(self) -> int:
        return len(self.scores)


def letterbox_info(h: int, w: int, size: int = 256, border: int = 0) -> LetterboxInfo:
    """Letterbox geometry for an h x w image (LetterBox.get_params, auto=False, center=True).

    Scales up as well as down. Python's round() rounds halves to even (150.5 -> 150); the
    +-0.1 on the padding puts an odd padding's extra pixel at the bottom/right. border adds that
    many pixels on every side (canvas size + 2 * border).
    """
    if h <= 0 or w <= 0:
        raise ValueError(f"image size must be positive, got {w}x{h}")
    r = min(size / h, size / w)
    new_w, new_h = max(round(w * r), 1), max(round(h * r), 1)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    return LetterboxInfo(
        orig_h=h,
        orig_w=w,
        new_h=new_h,
        new_w=new_w,
        top=round(dh - 0.1) + border,
        bottom=round(dh + 0.1) + border,
        left=round(dw - 0.1) + border,
        right=round(dw + 0.1) + border,
    )


def letterbox(
    img: U8, size: int = 256, border: int = 0, pad_value: int = PAD_VALUE
) -> tuple[U8, LetterboxInfo]:
    """Resize (bilinear, aspect ratio kept) and pad an image to size x size, plus a border.

    img: H x W x 3 uint8 BGR, or H x W uint8 grayscale (replicated to 3 channels, as
    cv2.imread(IMREAD_COLOR) does). Returns the (size + 2 * border)^2 x 3 BGR canvas and its
    geometry. With border=0 this is Ultralytics' LetterBox(size, auto=False).
    """
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got {img.dtype}")
    if img.ndim == 2:
        img = np.asarray(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected H x W or H x W x 3 image, got shape {img.shape}")
    h, w = img.shape[:2]
    info = letterbox_info(h, w, size, border)
    if (info.new_h, info.new_w) != (h, w):
        resized = cv2.resize(img, (info.new_w, info.new_h), interpolation=cv2.INTER_LINEAR)
        img = np.asarray(resized, dtype=np.uint8)
    canvas = cv2.copyMakeBorder(
        img,
        info.top,
        info.bottom,
        info.left,
        info.right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return np.ascontiguousarray(canvas, dtype=np.uint8), info


def preprocess(img: U8) -> tuple[F32, LetterboxInfo]:
    """The engine's preprocessing: letterbox to 256, 16 px border -> [1, 3, 288, 288] input."""
    canvas, info = letterbox(img, CONTENT_SIZE, BORDER)
    return to_input(canvas), info


def to_input(canvas_bgr: U8) -> F32:
    """Letterboxed BGR canvas (S x S x 3 uint8) -> input [1, 3, S, S] float32 RGB in [0, 1]."""
    chw_rgb = canvas_bgr.transpose(2, 0, 1)[::-1]  # HWC -> CHW, then BGR -> RGB
    x = chw_rgb.astype(np.float32) / np.float32(255.0)  # division, as Ultralytics does
    return np.ascontiguousarray(x[None])


def decode(output: F32, conf: float = PREDICT_CONF) -> Detections:
    """Raw output of one image [4 + nc, A] -> candidate detections (before NMS).

    Rows 0-3 are cx, cy, w, h in input pixels; rows 4.. are per-class sigmoid scores (no
    objectness). An anchor is a candidate if its best class score is > conf (strictly). Its score
    is that best score and its class the first class reaching it. Boxes become x1, y1, x2, y2.
    Candidates keep anchor order.
    """
    if output.ndim != 2 or output.shape[0] < 5:
        raise ValueError(f"expected [4 + nc, anchors], got shape {output.shape}")
    pred = output.astype(np.float32, copy=False).T  # [A, 4 + nc]
    class_scores = pred[:, 4:]
    best = class_scores.max(axis=1)
    keep = best > np.float32(conf)
    xywh = pred[keep, :4]
    half_wh = xywh[:, 2:] / np.float32(2.0)
    boxes = np.concatenate([xywh[:, :2] - half_wh, xywh[:, :2] + half_wh], axis=1)
    return Detections(
        boxes=boxes.astype(np.float32),
        scores=best[keep],
        class_ids=class_scores[keep].argmax(axis=1).astype(np.int64),
    )


def box_iou(box: F32, boxes: F32) -> F32:
    """IoU of one x1, y1, x2, y2 box with each of boxes [N, 4]; 0 where the union is empty."""
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, np.float32(0.0))
    return iou.astype(np.float32)


def nms(dets: Detections, iou: float = PREDICT_IOU, max_det: int = PREDICT_MAX_DET) -> Detections:
    """Greedy class-aware non-maximum suppression.

    Visit boxes by descending score (ties: lower index first). Keep a box unless an already kept
    box of the same class overlaps it with IoU > iou (strictly). Boxes of different classes never
    suppress each other. Stop after max_det kept boxes. Result is sorted by descending score.
    """
    order = np.argsort(-dets.scores, kind="stable")
    suppressed = np.zeros(len(dets), dtype=bool)
    keep: list[int] = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        if len(keep) == max_det:
            break
        same_class = dets.class_ids == dets.class_ids[i]
        suppressed |= same_class & (box_iou(dets.boxes[i], dets.boxes) > np.float32(iou))
    idx = np.asarray(keep, dtype=np.int64)
    return Detections(
        boxes=dets.boxes[idx].reshape(-1, 4),
        scores=dets.scores[idx],
        class_ids=dets.class_ids[idx],
    )


def unletterbox(boxes: F32, info: LetterboxInfo) -> F32:
    """Boxes x1, y1, x2, y2 in letterboxed-input pixels -> original-image pixels, clipped.

    Same order of operations as ultralytics.utils.ops.scale_boxes: subtract the padding, divide
    by the per-axis gain, then clip x to [0, orig_w] and y to [0, orig_h].
    """
    out = boxes.astype(np.float32, copy=True).reshape(-1, 4)
    for axis, pad, gain, limit in (
        (0, info.left, info.gain_x, info.orig_w),
        (1, info.top, info.gain_y, info.orig_h),
    ):
        for col in (axis, axis + 2):
            if pad:
                out[:, col] -= pad
            if gain != 1:
                out[:, col] /= gain
            np.clip(out[:, col], 0, limit, out=out[:, col])
    return out


def detect(
    img: U8,
    run_model: ModelFn,
    *,
    conf: float = PREDICT_CONF,
    iou: float = PREDICT_IOU,
    max_det: int = PREDICT_MAX_DET,
) -> Detections:
    """Full pipeline for one image; run_model maps [1, 3, 288, 288] float32 -> [1, 4 + nc, A]."""
    x, info = preprocess(img)
    kept = nms(decode(run_model(x)[0], conf), iou, max_det)
    return Detections(unletterbox(kept.boxes, info), kept.scores, kept.class_ids)
