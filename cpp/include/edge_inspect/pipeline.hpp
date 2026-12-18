// Threaded pipeline: preprocessing, inference and postprocessing of a stream of images run at the
// same time, on three threads connected by bounded queues.
//
//   source -> [preprocess thread] -> queue -> [inference: calling thread] -> queue
//          -> [postprocess thread] -> sink
//
// While the network works on frame n, frame n + 1 is being letterboxed and frame n - 1 decoded.
// Throughput is then limited by the slowest stage instead of the sum of all three. Each stage has
// one thread and the queues are first-in-first-out, so results come out in input order.
//
//   Pipeline pipeline(Detector(make_backend("openvino", model)));
//   pipeline.run(source, [](FrameResult r) { ... });
#pragma once

#include "edge_inspect/detector.hpp"

#include <opencv2/core/mat.hpp>

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace edge_inspect {

struct PipelineOptions {
  // Frames that may wait between two stages. Small: more frames in flight only add latency.
  std::size_t queue_capacity = 4;
  // The inference stage takes up to this many waiting frames as one batch (never waits for more).
  // 1: lowest latency. Larger values help GPUs when frames arrive faster than single inferences.
  int max_batch = 1;
};

// Milliseconds spent on one frame, measured with std::chrono::steady_clock.
struct FrameTimes {
  double preprocess_ms = 0.0;   // letterbox and conversion (source() itself not included)
  double infer_ms = 0.0;        // the whole batch this frame was part of
  double postprocess_ms = 0.0;  // decode, NMS, unletterbox
  double latency_ms = 0.0;      // from source() returning the image until the sink is called
  int batch = 1;                // size of that batch
};

struct FrameResult {
  std::size_t index = 0;  // position in the input, counted from 0
  std::vector<Detection> detections;
  FrameTimes times;
};

struct PipelineStats {
  std::size_t frames = 0;
  double seconds = 0.0;  // wall time of run()
};

// Returns the next image, or std::nullopt when there are no more. Called on the preprocessing
// thread, one call at a time.
using FrameSource = std::function<std::optional<cv::Mat>()>;
// Receives the results in input order, on the postprocessing thread, one call at a time.
using ResultSink = std::function<void(FrameResult&&)>;

class Pipeline {
 public:
  // Throws std::invalid_argument if queue_capacity is 0 or max_batch < 1.
  explicit Pipeline(Detector detector, const PipelineOptions& options = {});

  // Processes every image of source; returns when all results reached the sink. If source, the
  // backend or sink throws, the other stages stop and run() rethrows the first exception.
  // A Pipeline runs one stream at a time; do not call run() from several threads at once.
  PipelineStats run(const FrameSource& source, const ResultSink& sink);

  [[nodiscard]] const Detector& detector() const noexcept { return detector_; }
  // For using the detector directly between runs, never while run() is running.
  [[nodiscard]] Detector& detector() noexcept { return detector_; }

 private:
  Detector detector_;
  PipelineOptions options_;
};

}  // namespace edge_inspect
