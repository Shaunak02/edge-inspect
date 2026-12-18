#include "edge_inspect/detector.hpp"

#include "edge_inspect/letterbox.hpp"

#include <stdexcept>
#include <utility>

namespace edge_inspect {
namespace {

bool in_unit_range(float v) { return v >= 0.0F && v <= 1.0F; }  // false for NaN

}  // namespace

Detector::Detector(std::unique_ptr<IBackend> backend, const DetectorOptions& options)
    : backend_(std::move(backend)), options_(options) {
  if (!backend_) {
    throw std::invalid_argument("Detector: backend is null");
  }
  const ModelShape& s = backend_->shape();
  if (s.input_channels != 3 || s.input_height != kInputSize || s.input_width != kInputSize) {
    throw std::invalid_argument("Detector: the model's input must be 3 x 288 x 288");
  }
  if (s.output_channels < 5) {
    throw std::invalid_argument("Detector: the model's output must have 4 + classes channels");
  }
  if (!in_unit_range(options_.conf) || !in_unit_range(options_.iou)) {
    throw std::invalid_argument("Detector: conf and iou must be between 0 and 1");
  }
  input_.resize(s.input_size());
}

std::vector<Detection> Detector::detect(const cv::Mat& image) {
  const LetterboxInfo info = preprocess(image, input_.data());
  backend_->infer(input_.data(), 1, output_);
  return postprocess(output_.data(), info);
}

LetterboxInfo Detector::preprocess(const cv::Mat& image, float* input) const {
  LetterboxInfo info;
  to_input(letterbox(image, info), input);
  return info;
}

std::vector<Detection> Detector::postprocess(const float* output, const LetterboxInfo& info) const {
  const ModelShape& s = backend_->shape();
  std::vector<Detection> detections = nms(
      decode(output, s.output_channels, s.anchors, options_.conf), options_.iou, options_.max_det);
  unletterbox(detections, info);
  return detections;
}

}  // namespace edge_inspect
