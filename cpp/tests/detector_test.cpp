// Detector with a fake backend that replays stored model outputs: tests the whole pipeline around
// the network without a model file or ONNX Runtime, so it runs in every CI job.
#include "edge_inspect/detector.hpp"

#include "edge_inspect/class_names.hpp"
#include "edge_inspect/letterbox.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "golden.hpp"
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace edge_inspect {
namespace {

constexpr ModelShape kYolo{3, kInputSize, kInputSize, 10, 1701};

class FakeBackend final : public IBackend {
 public:
  explicit FakeBackend(std::vector<float> raw, const ModelShape& shape = kYolo)
      : raw_(std::move(raw)), shape_(shape) {}

  [[nodiscard]] std::string_view name() const noexcept override { return "fake"; }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return shape_; }
  void infer(const float* input, int batch, std::vector<float>& output) override {
    EXPECT_EQ(batch, 1);
    last_input.assign(input, input + shape_.input_size());
    output = raw_;
  }

  std::vector<float> last_input;  // what the detector passed to the network

 private:
  std::vector<float> raw_;
  ModelShape shape_;
};

TEST(Detector, MatchesGoldenDetections) {
  for (const test::GoldenDetectionCase& c : test::load_manifest().detections) {
    SCOPED_TRACE(c.name);
    // NEU-DET images are not in the repository; with a fake network only the size matters.
    const cv::Mat image = c.image ? test::read_png(*c.image)
                                  : cv::Mat(c.info.orig_h, c.info.orig_w, CV_8UC1, cv::Scalar(90));
    auto backend = std::make_unique<FakeBackend>(test::read_raw_f32(c.raw, c.raw_shape));
    const FakeBackend& fake = *backend;  // stays valid: the detector keeps the object alive
    Detector detector(std::move(backend));
    const std::vector<Detection> dets = detector.detect(image);

    ASSERT_TRUE(c.predict.original_space.has_value());
    const auto& expected = *c.predict.original_space;
    ASSERT_EQ(dets.size(), expected.size());
    for (std::size_t i = 0; i < dets.size(); ++i) {
      EXPECT_EQ(dets[i].box, expected[i].box) << "detection " << i;
      EXPECT_EQ(dets[i].score, expected[i].score) << "detection " << i;
      EXPECT_EQ(dets[i].class_id, expected[i].class_id) << "detection " << i;
    }

    LetterboxInfo info;
    std::vector<float> input(kYolo.input_size());
    to_input(letterbox(image, info), input.data());
    EXPECT_EQ(fake.last_input, input);
  }
}

TEST(Detector, OptionsReachDecodeAndNms) {
  const auto manifest = test::load_manifest();
  const auto& c = manifest.detections.front();
  const auto raw = test::read_raw_f32(c.raw, c.raw_shape);
  const cv::Mat image(c.info.orig_h, c.info.orig_w, CV_8UC3, cv::Scalar::all(0));

  Detector val(std::make_unique<FakeBackend>(raw),
               {c.val.conf, c.val.iou, static_cast<std::size_t>(c.val.max_det)});
  EXPECT_EQ(val.detect(image).size(), c.val.input_space.size());
  Detector one(std::make_unique<FakeBackend>(raw), {0.001F, 0.7F, 1});
  EXPECT_EQ(one.detect(image).size(), 1U);
  Detector none(std::make_unique<FakeBackend>(raw), {1.0F, 0.5F, 1000});
  EXPECT_TRUE(none.detect(image).empty());
}

TEST(Detector, RejectsInvalidConfiguration) {
  const auto make = [](const ModelShape& shape, const DetectorOptions& options = {}) {
    return Detector(std::make_unique<FakeBackend>(std::vector<float>{}, shape), options);
  };
  EXPECT_NO_THROW((void)make(kYolo));
  EXPECT_THROW(Detector(nullptr), std::invalid_argument);
  EXPECT_THROW((void)make({3, 640, 640, 10, 8400}), std::invalid_argument);
  EXPECT_THROW((void)make({3, kInputSize, kInputSize, 4, 1701}), std::invalid_argument);
  EXPECT_THROW((void)make(kYolo, {1.5F, 0.5F, 10}), std::invalid_argument);
  EXPECT_THROW((void)make(kYolo, {0.5F, std::numeric_limits<float>::quiet_NaN(), 10}),
               std::invalid_argument);
}

TEST(Detector, RejectsEmptyImage) {
  Detector detector(std::make_unique<FakeBackend>(std::vector<float>(kYolo.output_size())));
  EXPECT_THROW((void)detector.detect(cv::Mat()), std::invalid_argument);
}

TEST(Detector, OneNamePerClass) {
  const Detector detector(std::make_unique<FakeBackend>(std::vector<float>{}));
  EXPECT_EQ(static_cast<std::size_t>(detector.num_classes()), kClassNames.size());
}

}  // namespace
}  // namespace edge_inspect
