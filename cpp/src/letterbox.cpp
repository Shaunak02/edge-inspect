#include "edge_inspect/letterbox.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace edge_inspect {
namespace {

// Python's round(): round half to even (150.5 -> 150, 151.5 -> 152). std::nearbyint rounds in the
// current floating-point rounding mode, which is round-to-nearest-even unless a program changes
// it. std::round would round halves away from zero (150.5 -> 151) and break the golden files.
int round_half_even(double v) { return static_cast<int>(std::nearbyint(v)); }

}  // namespace

LetterboxInfo letterbox_info(int h, int w, int size, int border) {
  if (h <= 0 || w <= 0) {
    throw std::invalid_argument("letterbox: image size must be positive, got " + std::to_string(w) +
                                "x" + std::to_string(h));
  }
  if (size <= 0 || border < 0) {
    throw std::invalid_argument("letterbox: invalid size or border");
  }
  // All geometry in double, as in Ultralytics (Python floats).
  const double r = std::min(static_cast<double>(size) / h, static_cast<double>(size) / w);
  LetterboxInfo info;
  info.orig_h = h;
  info.orig_w = w;
  info.new_w = std::max(round_half_even(w * r), 1);
  info.new_h = std::max(round_half_even(h * r), 1);
  const double dw = (size - info.new_w) / 2.0;
  const double dh = (size - info.new_h) / 2.0;
  // -0.1 / +0.1: an odd padding puts its extra pixel at the bottom / right (77.5 -> 77 and 78).
  info.top = round_half_even(dh - 0.1) + border;
  info.bottom = round_half_even(dh + 0.1) + border;
  info.left = round_half_even(dw - 0.1) + border;
  info.right = round_half_even(dw + 0.1) + border;
  return info;
}

cv::Mat letterbox(const cv::Mat& img, LetterboxInfo& info) {
  if (img.empty()) {
    throw std::invalid_argument("letterbox: empty image");
  }
  if (img.depth() != CV_8U || (img.channels() != 1 && img.channels() != 3)) {
    throw std::invalid_argument("letterbox: expected an 8-bit gray or BGR image");
  }

  // Gray -> 3 identical channels, as cv::imread(IMREAD_COLOR) does in Ultralytics. cv::Mat is a
  // reference-counted handle: "bgr = img" shares the pixels, it does not copy them.
  cv::Mat bgr;
  if (img.channels() == 1) {
    cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
  } else {
    bgr = img;
  }

  const LetterboxInfo geometry = letterbox_info(bgr.rows, bgr.cols);

  // Resize only if the size changes (as Ultralytics): resizing to the same size is not
  // guaranteed to be a bit-exact copy.
  cv::Mat resized = bgr;
  if (geometry.new_h != bgr.rows || geometry.new_w != bgr.cols) {
    cv::resize(bgr, resized, cv::Size(geometry.new_w, geometry.new_h), 0.0, 0.0, cv::INTER_LINEAR);
  }

  cv::Mat canvas;
  cv::copyMakeBorder(resized, canvas, geometry.top, geometry.bottom, geometry.left, geometry.right,
                     cv::BORDER_CONSTANT, cv::Scalar::all(kPadValue));

  info = geometry;  // written last: on an exception, info is left unchanged
  return canvas;
}

void to_input(const cv::Mat& canvas, float* dst) {
  if (canvas.empty() || canvas.type() != CV_8UC3) {
    throw std::invalid_argument("to_input: expected a non-empty CV_8UC3 (BGR) image");
  }
  if (dst == nullptr) {
    throw std::invalid_argument("to_input: dst is null");
  }
  const auto plane = static_cast<std::size_t>(canvas.rows) * static_cast<std::size_t>(canvas.cols);
  float* const r_plane = dst;  // tensor channel 0 is red: the canvas is BGR, so swap here
  float* const g_plane = dst + plane;
  float* const b_plane = dst + 2 * plane;

  std::size_t i = 0;  // pixel index within a plane (row-major)
  for (int y = 0; y < canvas.rows; ++y) {
    // Row by row: a cv::Mat row is contiguous even when the whole Mat is not (e.g. a ROI).
    const auto* row = canvas.ptr<cv::Vec3b>(y);
    for (int x = 0; x < canvas.cols; ++x, ++i) {
      const cv::Vec3b& px = row[x];  // px[0] = B, px[1] = G, px[2] = R
      // Divide by 255 (not multiply by 1/255): as Ultralytics, bit-exact in float32.
      r_plane[i] = static_cast<float>(px[2]) / 255.0F;
      g_plane[i] = static_cast<float>(px[1]) / 255.0F;
      b_plane[i] = static_cast<float>(px[0]) / 255.0F;
    }
  }
}

}  // namespace edge_inspect
