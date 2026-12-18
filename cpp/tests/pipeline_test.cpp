// Pipeline with a fake backend: same results as Detector::detect, in input order, also in batches,
// and errors of any stage reach the caller.
#include "edge_inspect/pipeline.hpp"

#include "edge_inspect/letterbox.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "golden.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace edge_inspect {
namespace {

constexpr ModelShape kYolo{3, kInputSize, kInputSize, 10, 1701};
constexpr int kKinds = 3;  // different fake images and outputs

// Image k is uniformly gray with value 40 * (k + 1), so the backend can tell which image it got.
cv::Mat image_of_kind(int k) { return {200, 200, CV_8UC3, cv::Scalar::all(40.0 * (k + 1))}; }

// Replays a golden raw output per image kind; it reads the kind from the centre pixel of the input.
class FakeBackend final : public IBackend {
 public:
  explicit FakeBackend(std::vector<std::vector<float>> raws) : raws_(std::move(raws)) {}

  [[nodiscard]] std::string_view name() const noexcept override { return "fake"; }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return kYolo; }
  void infer(const float* input, int batch, std::vector<float>& output) override {
    before_infer();
    batches.push_back(batch);
    if (fail_at_call >= 0 && static_cast<int>(batches.size()) > fail_at_call) {
      throw std::runtime_error("backend failed");
    }
    output.clear();
    const std::size_t centre = (kInputSize / 2) * kInputSize + kInputSize / 2;
    for (int n = 0; n < batch; ++n) {
      const float value = input[static_cast<std::size_t>(n) * kYolo.input_size() + centre];
      const int kind = static_cast<int>(std::lround(value * 255.0F / 40.0F)) - 1;
      const auto& raw = raws_.at(static_cast<std::size_t>(kind));
      output.insert(output.end(), raw.begin(), raw.end());
    }
  }

  std::function<void()> before_infer = [] {};
  std::vector<int> batches;  // batch size of every call (only touched by the inference thread)
  int fail_at_call = -1;     // >= 0: throw on that call (counted from 0)

 private:
  std::vector<std::vector<float>> raws_;
};

std::vector<std::vector<float>> golden_raws() {
  std::vector<std::vector<float>> raws;
  for (const auto& c : test::load_manifest().detections) {
    raws.push_back(test::read_raw_f32(c.raw, c.raw_shape));
    if (raws.size() == kKinds) {
      break;
    }
  }
  return raws;
}

// Source of n images, kinds 0, 1, 2, 0, 1, ...
FrameSource source_of(int n, std::atomic<int>& produced) {
  return [n, &produced]() -> std::optional<cv::Mat> {
    if (produced >= n) {
      return std::nullopt;
    }
    return image_of_kind(produced++ % kKinds);
  };
}

void expect_same(const std::vector<Detection>& a, const std::vector<Detection>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].box, b[i].box);
    EXPECT_EQ(a[i].score, b[i].score);
    EXPECT_EQ(a[i].class_id, b[i].class_id);
  }
}

std::vector<std::vector<Detection>> expected_per_kind() {
  Detector reference(std::make_unique<FakeBackend>(golden_raws()));
  std::vector<std::vector<Detection>> expected;
  for (int k = 0; k < kKinds; ++k) {
    expected.push_back(reference.detect(image_of_kind(k)));
  }
  return expected;
}

TEST(Pipeline, SameResultsAsDetectorInInputOrder) {
  const auto expected = expected_per_kind();
  ASSERT_FALSE(expected[0].empty());
  Pipeline pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())));
  std::atomic<int> produced{0};
  std::vector<FrameResult> results;
  const PipelineStats stats = pipeline.run(
      source_of(20, produced), [&](FrameResult&& r) { results.push_back(std::move(r)); });

  EXPECT_EQ(stats.frames, 20U);
  EXPECT_GT(stats.seconds, 0.0);
  ASSERT_EQ(results.size(), 20U);
  for (std::size_t i = 0; i < results.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(results[i].index, i);
    expect_same(results[i].detections, expected[i % kKinds]);
    EXPECT_EQ(results[i].times.batch, 1);
    EXPECT_GE(results[i].times.latency_ms,
              results[i].times.infer_ms + results[i].times.postprocess_ms);
  }
}

TEST(Pipeline, BatchesWaitingFramesWithSameResults) {
  const auto expected = expected_per_kind();
  auto backend = std::make_unique<FakeBackend>(golden_raws());
  FakeBackend& fake = *backend;
  std::atomic<int> produced{0};
  // The first inference waits until 6 frames have been produced, so later batches find frames
  // waiting. (No timing assumptions: the test does not depend on how fast the machine is.)
  std::mutex mutex;
  std::condition_variable enough;
  bool first_call = true;
  fake.before_infer = [&] {
    if (std::exchange(first_call, false)) {
      std::unique_lock<std::mutex> lock(mutex);
      enough.wait_for(lock, std::chrono::seconds(10), [&] { return produced >= 6; });
    }
  };
  Pipeline pipeline(Detector(std::move(backend)), {8, 4});
  const FrameSource counting = [&, inner = source_of(12, produced)]() {
    std::optional<cv::Mat> image = inner();
    {
      // Taking the mutex orders this with the waiting thread's check, so no wake-up is lost.
      const std::lock_guard<std::mutex> lock(mutex);
    }
    enough.notify_all();
    return image;
  };
  std::vector<FrameResult> results;
  pipeline.run(counting, [&](FrameResult&& r) { results.push_back(std::move(r)); });

  ASSERT_EQ(results.size(), 12U);
  for (std::size_t i = 0; i < results.size(); ++i) {
    EXPECT_EQ(results[i].index, i);
    expect_same(results[i].detections, expected[i % kKinds]);
  }
  EXPECT_EQ(fake.batches.front(), 1);
  // When the first call went on, frame 5 was being prepared, so frames 1-4 were waiting.
  EXPECT_EQ(fake.batches.at(1), 4);
  EXPECT_LE(*std::max_element(fake.batches.begin(), fake.batches.end()), 4);
}

TEST(Pipeline, EmptySourceGivesNoFrames) {
  Pipeline pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())));
  bool called = false;
  const PipelineStats stats =
      pipeline.run([] { return std::optional<cv::Mat>(); }, [&](FrameResult&&) { called = true; });
  EXPECT_EQ(stats.frames, 0U);
  EXPECT_FALSE(called);
}

TEST(Pipeline, SourceErrorReachesCaller) {
  Pipeline pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())));
  int calls = 0;
  const FrameSource failing = [&]() -> std::optional<cv::Mat> {
    if (++calls == 5) {
      throw std::runtime_error("cannot read image 5");
    }
    return image_of_kind(0);
  };
  int results = 0;
  try {
    pipeline.run(failing, [&](FrameResult&&) { ++results; });
    FAIL() << "expected an exception";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "cannot read image 5");
  }
  EXPECT_LE(results, 4);
}

TEST(Pipeline, BackendErrorReachesCaller) {
  auto backend = std::make_unique<FakeBackend>(golden_raws());
  backend->fail_at_call = 3;
  Pipeline pipeline(Detector(std::move(backend)));
  std::atomic<int> produced{0};
  int results = 0;
  EXPECT_THROW(pipeline.run(source_of(1000, produced), [&](FrameResult&&) { ++results; }),
               std::runtime_error);
  EXPECT_LE(results, 3);
  EXPECT_LT(produced, 1000);  // the source was stopped early
}

TEST(Pipeline, SinkErrorReachesCaller) {
  Pipeline pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())));
  std::atomic<int> produced{0};
  EXPECT_THROW(pipeline.run(source_of(1000, produced),
                            [](FrameResult&& r) {
                              if (r.index == 2) {
                                throw std::logic_error("sink failed");
                              }
                            }),
               std::logic_error);
  EXPECT_LT(produced, 1000);
}

TEST(Pipeline, RunsAgainAfterAnError) {
  auto backend = std::make_unique<FakeBackend>(golden_raws());
  FakeBackend& fake = *backend;
  fake.fail_at_call = 0;
  Pipeline pipeline(Detector(std::move(backend)));
  std::atomic<int> produced{0};
  EXPECT_THROW(pipeline.run(source_of(5, produced), [](FrameResult&&) {}), std::runtime_error);
  fake.fail_at_call = -1;
  produced = 0;
  std::size_t n = 0;
  EXPECT_EQ(pipeline.run(source_of(5, produced), [&](FrameResult&&) { ++n; }).frames, 5U);
  EXPECT_EQ(n, 5U);
}

TEST(Pipeline, RejectsInvalidOptions) {
  EXPECT_THROW(Pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())), {0, 1}),
               std::invalid_argument);
  EXPECT_THROW(Pipeline(Detector(std::make_unique<FakeBackend>(golden_raws())), {4, 0}),
               std::invalid_argument);
}

}  // namespace
}  // namespace edge_inspect
