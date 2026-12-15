// Letterbox preprocessing: image (BGR or gray, any size) -> 288 x 288 model input.
//
// Specification: docs/model_io.md, section 2. Reference implementation:
// python/edge_inspect/reference.py (letterbox_info, letterbox, to_input). The golden files in
// tests/golden/letterbox/ were produced by that reference; the C++ output must match them exactly.
#pragma once

#include <opencv2/core/mat.hpp>

namespace edge_inspect {

// Geometry of one letterbox, in pixels. top/bottom/left/right are the total padding on each side,
// including the border, so top + new_h + bottom == left + new_w + right == size + 2 * border.
struct LetterboxInfo {
  int orig_h = 0;  // original image size
  int orig_w = 0;
  int new_h = 0;  // size after resizing, before padding
  int new_w = 0;
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
};

inline constexpr int kContentSize = 256;  // the image is letterboxed to this size (training size)
inline constexpr int kBorder = 16;        // then framed by this many pixels on every side
inline constexpr int kInputSize = kContentSize + 2 * kBorder;  // 288: the model's input size
inline constexpr int kPadValue = 114;                          // gray value of all padding

// Letterbox geometry for an h x w image: scale to fit size x size keeping the aspect ratio
// (up or down), centre it, then add border pixels on every side. Rounding is round-half-to-even,
// as Python's round() in Ultralytics. Throws std::invalid_argument if h or w is not positive.
[[nodiscard]] LetterboxInfo letterbox_info(int h, int w, int size = kContentSize,
                                           int border = kBorder);

// Resizes (bilinear) and pads an 8-bit image to the 288 x 288 x 3 BGR canvas the model expects.
// img: CV_8UC3 (BGR) or CV_8UC1 (gray, replicated to 3 channels). Writes the geometry to info
// (needed later by unletterbox). Throws std::invalid_argument for an empty or unsupported image.
[[nodiscard]] cv::Mat letterbox(const cv::Mat& img, LetterboxInfo& info);

// Converts a BGR canvas (CV_8UC3, H x W) to the model's input layout: float32, RGB channel order,
// planar (CHW), values divided by 255. dst must have room for 3 * H * W floats; for the 288 x 288
// canvas that is one image of the [N, 3, 288, 288] input tensor.
void to_input(const cv::Mat& canvas, float* dst);

}  // namespace edge_inspect
