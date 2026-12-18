// Detector: the public API that runs the whole pipeline on an image.
//
//   Detector detector(make_backend("onnxruntime", "models/yolo11n.onnx"));
//   for (const Detection& d : detector.detect(image)) { ... }
#pragma once

#include "edge_inspect/backend.hpp"
#include "edge_inspect/letterbox.hpp"
#include "edge_inspect/postprocess.hpp"

#include <opencv2/core/mat.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace edge_inspect {

// Thresholds; the defaults are those of docs/model_io.md, section 7.
struct DetectorOptions {
  float conf = kDefaultConf;             // keep boxes with score > conf
  float iou = kDefaultIou;               // NMS: suppress same-class overlaps with IoU > iou
  std::size_t max_det = kDefaultMaxDet;  // at most this many detections per image
};

class Detector {
 public:
  // Takes ownership of the backend. Throws std::invalid_argument if it is null, if its model does
  // not take 3 x 288 x 288 input or has no classes, or if a threshold is outside [0, 1].
  explicit Detector(std::unique_ptr<IBackend> backend, const DetectorOptions& options = {});

  // Finds defects in an 8-bit BGR or gray image of any size. Boxes are in pixels of that image,
  // sorted by descending score. Not thread-safe: use one Detector per thread.
  // Equivalent to preprocess, backend().infer and postprocess in a row.
  [[nodiscard]] std::vector<Detection> detect(const cv::Mat& image);

  // The steps of detect() on their own, for the threaded Pipeline (pipeline.hpp). They only read
  // the options and the model's shape, so they may run on other threads while the backend runs.
  // preprocess: writes shape().input_size() floats to input and returns the letterbox geometry.
  // postprocess: one image's raw output (shape().output_size() floats) -> detections.
  [[nodiscard]] LetterboxInfo preprocess(const cv::Mat& image, float* input) const;
  [[nodiscard]] std::vector<Detection> postprocess(const float* output,
                                                   const LetterboxInfo& info) const;

  [[nodiscard]] const IBackend& backend() const noexcept { return *backend_; }
  [[nodiscard]] IBackend& backend() noexcept { return *backend_; }
  [[nodiscard]] const DetectorOptions& options() const noexcept { return options_; }
  [[nodiscard]] int num_classes() const noexcept { return backend_->shape().output_channels - 4; }

 private:
  std::unique_ptr<IBackend> backend_;
  DetectorOptions options_;
  std::vector<float> input_;  // reused for every image, so detect() does not reallocate them
  std::vector<float> output_;
};

}  // namespace edge_inspect
