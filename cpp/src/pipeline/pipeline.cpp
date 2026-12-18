#include "edge_inspect/pipeline.hpp"

#include "edge_inspect/bounded_queue.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace edge_inspect {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// A frame between preprocessing and inference.
struct Prepared {
  std::size_t index = 0;
  Clock::time_point start;  // when source() returned the image
  LetterboxInfo info;
  std::vector<float> input;
  double preprocess_ms = 0.0;
};

// A frame between inference and postprocessing.
struct Inferred {
  std::size_t index = 0;
  Clock::time_point start;
  LetterboxInfo info;
  std::vector<float> output;  // this frame's part of the batch output
  FrameTimes times;
};

// Keeps the first exception of any thread. failed() is checked by the stages to stop early.
class FirstError {
 public:
  void set(std::exception_ptr error) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!error_) {
      error_ = std::move(error);
    }
    failed_ = true;
  }
  [[nodiscard]] bool failed() const noexcept { return failed_; }
  void rethrow_if_set() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (error_) {
      std::rethrow_exception(error_);
    }
  }

 private:
  mutable std::mutex mutex_;
  std::exception_ptr error_;
  std::atomic<bool> failed_{false};  // read without the mutex by the stage loops
};

// Joins a thread when leaving the scope early (an exception): first stop() closes the queues, so
// the thread cannot stay blocked in push() or pop(), then join(). Destroying a joinable std::thread
// would terminate the program. On the normal path run() joins the threads itself.
template <typename Stop>
class JoinGuard {
 public:
  JoinGuard(std::thread& thread, Stop stop) : thread_(thread), stop_(std::move(stop)) {}
  ~JoinGuard() {
    if (thread_.joinable()) {
      stop_();
      thread_.join();
    }
  }
  JoinGuard(const JoinGuard&) = delete;
  JoinGuard& operator=(const JoinGuard&) = delete;
  JoinGuard(JoinGuard&&) = delete;
  JoinGuard& operator=(JoinGuard&&) = delete;

 private:
  std::thread& thread_;
  Stop stop_;
};

}  // namespace

Pipeline::Pipeline(Detector detector, const PipelineOptions& options)
    : detector_(std::move(detector)), options_(options) {
  if (options_.queue_capacity == 0 || options_.max_batch < 1) {
    throw std::invalid_argument("Pipeline: queue_capacity must be >= 1 and max_batch >= 1");
  }
}

PipelineStats Pipeline::run(const FrameSource& source, const ResultSink& sink) {
  const auto run_start = Clock::now();
  const ModelShape& shape = detector_.backend().shape();
  BoundedQueue<Prepared> prepared(options_.queue_capacity);
  BoundedQueue<Inferred> inferred(options_.queue_capacity);
  FirstError errors;
  // On an error every queue is closed: threads waiting in push() or pop() wake up and stop.
  const auto fail = [&] {
    errors.set(std::current_exception());
    prepared.close();
    inferred.close();
  };

  // Stage 1: images from the source, letterboxed into input tensors.
  std::thread preprocess_thread([&] {
    try {
      for (std::size_t index = 0; !errors.failed(); ++index) {
        std::optional<cv::Mat> image = source();
        if (!image) {
          break;
        }
        Prepared frame;
        frame.index = index;
        frame.start = Clock::now();
        frame.input.resize(shape.input_size());
        frame.info = detector_.preprocess(*image, frame.input.data());
        frame.preprocess_ms = ms_since(frame.start);
        if (!prepared.push(std::move(frame))) {
          break;  // closed because another stage failed
        }
      }
    } catch (...) {
      fail();
    }
    prepared.close();  // normal end: the inference stage finishes the remaining frames
  });
  const auto close_all = [&] {
    prepared.close();
    inferred.close();
  };
  const JoinGuard join_preprocess(preprocess_thread, close_all);

  // Stage 3: detections from the raw outputs, handed to the sink in input order.
  std::size_t frames = 0;  // written by this thread only, read after join()
  std::thread postprocess_thread([&] {
    try {
      while (std::optional<Inferred> frame = inferred.pop()) {
        if (errors.failed()) {
          break;
        }
        const auto start = Clock::now();
        FrameResult result;
        result.index = frame->index;
        result.detections = detector_.postprocess(frame->output.data(), frame->info);
        result.times = frame->times;
        result.times.postprocess_ms = ms_since(start);
        result.times.latency_ms = ms_since(frame->start);
        sink(std::move(result));
        ++frames;
      }
    } catch (...) {
      fail();
    }
  });
  const JoinGuard join_postprocess(postprocess_thread, close_all);

  // Stage 2 on this thread: the backend is only ever used by the thread that runs the pipeline.
  try {
    const auto max_batch = static_cast<std::size_t>(options_.max_batch);
    std::vector<Prepared> batch;
    std::vector<float> batch_input;
    std::vector<float> batch_output;
    bool open = true;
    while (open) {
      std::optional<Prepared> first = prepared.pop();
      if (!first || errors.failed()) {
        break;
      }
      batch.clear();
      batch.push_back(std::move(*first));
      // Take frames that are already waiting, but do not wait for more: that would add latency.
      while (batch.size() < max_batch) {
        std::optional<Prepared> more = prepared.try_pop();
        if (!more) {
          break;
        }
        batch.push_back(std::move(*more));
      }

      const float* input = batch.front().input.data();
      if (batch.size() > 1) {  // the backend needs the images one after another in one buffer
        batch_input.resize(batch.size() * shape.input_size());
        for (std::size_t k = 0; k < batch.size(); ++k) {
          std::copy(batch[k].input.begin(), batch[k].input.end(),
                    batch_input.begin() + static_cast<std::ptrdiff_t>(k * shape.input_size()));
        }
        input = batch_input.data();
      }
      const auto start = Clock::now();
      detector_.backend().infer(input, static_cast<int>(batch.size()), batch_output);
      const double infer_ms = ms_since(start);

      for (std::size_t k = 0; k < batch.size() && open; ++k) {
        Inferred frame;
        frame.index = batch[k].index;
        frame.start = batch[k].start;
        frame.info = batch[k].info;
        const auto begin =
            batch_output.begin() + static_cast<std::ptrdiff_t>(k * shape.output_size());
        frame.output.assign(begin, begin + static_cast<std::ptrdiff_t>(shape.output_size()));
        frame.times.preprocess_ms = batch[k].preprocess_ms;
        frame.times.infer_ms = infer_ms;
        frame.times.batch = static_cast<int>(batch.size());
        open = inferred.push(std::move(frame));
      }
    }
  } catch (...) {
    fail();
  }
  inferred.close();  // normal end: postprocessing finishes the remaining frames
  prepared.close();  // after an early stop: lets the preprocessing thread leave push()

  preprocess_thread.join();
  postprocess_thread.join();
  errors.rethrow_if_set();
  return {frames, std::chrono::duration<double>(Clock::now() - run_start).count()};
}

}  // namespace edge_inspect
