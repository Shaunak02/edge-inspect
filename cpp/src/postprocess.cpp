#include "edge_inspect/postprocess.hpp"

#include <algorithm>
#include <stdexcept>

// All box arithmetic is float32 in the same order of operations as the NumPy reference, so the
// results match the golden files bit for bit (x86-64 compilers evaluate float as float; no
// excess precision, no fused multiply-add by default).

namespace edge_inspect {

std::vector<Detection> decode(const float* out, int channels, int anchors, float conf) {
  if (out == nullptr) {
    throw std::invalid_argument("decode: output is null");
  }
  if (channels < 5 || anchors < 0) {
    throw std::invalid_argument("decode: expected [4 + classes, anchors] with classes >= 1");
  }
  const auto n = static_cast<std::size_t>(anchors);
  const auto num_classes = static_cast<std::size_t>(channels) - 4;
  // Channel k of anchor a is at out[k * n + a]: one row per channel ("channel-major").
  const auto at = [out, n](std::size_t k, std::size_t a) { return out[k * n + a]; };

  std::vector<Detection> candidates;
  for (std::size_t a = 0; a < n; ++a) {
    // Best class: strict > keeps the first class on ties, as numpy's argmax.
    float best = at(4, a);
    std::size_t best_class = 0;
    for (std::size_t c = 1; c < num_classes; ++c) {
      const float s = at(4 + c, a);
      if (s > best) {
        best = s;
        best_class = c;
      }
    }
    if (!(best > conf)) {  // keep only score > conf (strictly); also drops NaN
      continue;
    }
    const float cx = at(0, a);
    const float cy = at(1, a);
    const float half_w = at(2, a) / 2.0F;
    const float half_h = at(3, a) / 2.0F;
    Detection d;
    d.box = {cx - half_w, cy - half_h, cx + half_w, cy + half_h};
    d.score = best;
    d.class_id = static_cast<int>(best_class);
    candidates.push_back(d);
  }
  return candidates;
}

float box_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
  const float iw = std::max(std::min(a[2], b[2]) - std::max(a[0], b[0]), 0.0F);
  const float ih = std::max(std::min(a[3], b[3]) - std::max(a[1], b[1]), 0.0F);
  const float inter = iw * ih;
  const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
  const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
  const float uni = area_a + area_b - inter;  // same order as the reference
  return uni > 0.0F ? inter / uni : 0.0F;
}

std::vector<Detection> nms(std::vector<Detection> candidates, float iou, std::size_t max_det) {
  // candidates is taken by value: the caller can std::move its vector in, and we may reorder it.
  // stable_sort keeps the original (anchor) order among equal scores: the reference's tie rule.
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Detection& x, const Detection& y) { return x.score > y.score; });

  std::vector<Detection> kept;
  std::vector<bool> suppressed(candidates.size(), false);
  for (std::size_t i = 0; i < candidates.size() && kept.size() < max_det; ++i) {
    if (suppressed[i]) {
      continue;
    }
    const Detection& d = candidates[i];
    kept.push_back(d);
    // Only lower-scored boxes (later in the list) can still be suppressed by d.
    for (std::size_t j = i + 1; j < candidates.size(); ++j) {
      if (!suppressed[j] && candidates[j].class_id == d.class_id &&
          box_iou(d.box, candidates[j].box) > iou) {
        suppressed[j] = true;
      }
    }
  }
  return kept;
}

void unletterbox(std::vector<Detection>& dets, const LetterboxInfo& info) {
  if (info.orig_w <= 0 || info.orig_h <= 0 || info.new_w <= 0 || info.new_h <= 0) {
    throw std::invalid_argument("unletterbox: letterbox info has a non-positive size");
  }
  // The scale is computed in double and then used as float32: NumPy divides a float32 array by a
  // Python float in float32 (the scalar is converted first). Dividing in double would differ in
  // the last bit for some values.
  const auto gain_x = static_cast<float>(static_cast<double>(info.new_w) / info.orig_w);
  const auto gain_y = static_cast<float>(static_cast<double>(info.new_h) / info.orig_h);
  const auto left = static_cast<float>(info.left);
  const auto top = static_cast<float>(info.top);
  const auto max_x = static_cast<float>(info.orig_w);
  const auto max_y = static_cast<float>(info.orig_h);

  const auto to_x = [&](float x) { return std::clamp((x - left) / gain_x, 0.0F, max_x); };
  const auto to_y = [&](float y) { return std::clamp((y - top) / gain_y, 0.0F, max_y); };
  for (Detection& d : dets) {
    d.box = {to_x(d.box[0]), to_y(d.box[1]), to_x(d.box[2]), to_y(d.box[3])};
  }
}

}  // namespace edge_inspect
