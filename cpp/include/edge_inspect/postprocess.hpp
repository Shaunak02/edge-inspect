// Postprocessing: raw model output -> detections in original-image pixels.
//
// Specification: docs/model_io.md, sections 3-6. Reference implementation:
// python/edge_inspect/reference.py (decode, box_iou, nms, unletterbox). The C++ results must match
// the golden files in tests/golden/detections/ exactly.
//
// Pipeline for one image: unletterbox(nms(decode(output, ...), ...), info).
#pragma once

#include "edge_inspect/letterbox.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace edge_inspect {

// One detected defect. box is x1, y1, x2, y2 (top-left and bottom-right corner, continuous pixel
// coordinates); score is the class probability (0-1); class_id indexes the class names.
struct Detection {
  std::array<float, 4> box{};
  float score = 0.0F;
  int class_id = 0;
};

// Default thresholds for inference (model_io.md, section 7). mAP evaluation uses 0.001 / 0.7 / 300.
inline constexpr float kDefaultConf = 0.25F;
inline constexpr float kDefaultIou = 0.5F;
inline constexpr std::size_t kDefaultMaxDet = 1000;

// Raw output of one image -> candidate detections, before NMS.
// out: channels x anchors floats, channel-major (value of channel k, anchor a at out[k * anchors
// + a]). Channels 0-3 are cx, cy, w, h in input pixels, the rest are per-class scores.
// An anchor is kept if its best class score is > conf (strictly). Candidates keep anchor order.
// Throws std::invalid_argument if out is null, channels < 5 or anchors < 0.
[[nodiscard]] std::vector<Detection> decode(const float* out, int channels, int anchors,
                                            float conf = kDefaultConf);

// Intersection over union of two x1, y1, x2, y2 boxes; 0 if the union is empty.
[[nodiscard]] float box_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept;

// Greedy class-aware non-maximum suppression. Visits candidates by descending score (ties: lower
// index first) and keeps a box unless an already kept box of the same class overlaps it with
// IoU > iou (strictly). Stops after max_det kept boxes. Result is in descending score order.
[[nodiscard]] std::vector<Detection> nms(std::vector<Detection> candidates, float iou = kDefaultIou,
                                         std::size_t max_det = kDefaultMaxDet);

// Boxes in model-input pixels -> original-image pixels: subtract the padding, divide by the
// per-axis scale, clip to the image. Throws std::invalid_argument if info has a non-positive size.
void unletterbox(std::vector<Detection>& dets, const LetterboxInfo& info);

}  // namespace edge_inspect
