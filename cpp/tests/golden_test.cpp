// Loads every golden file and checks it is complete and self-consistent. Also checks that this
// build's OpenCV resizes exactly like the OpenCV that produced the golden files in Python.
#include "golden.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <set>
#include <string>
#include <vector>

namespace edge_inspect::test {
namespace {

constexpr int kInputSize = 288;  // 256 letterbox + 2 x 16 px border
constexpr int kNumClasses = 6;
constexpr std::int64_t kNumAnchors = 1701;

const GoldenManifest& manifest() {
  static const GoldenManifest m = load_manifest();
  return m;
}

std::vector<int> mat_shape(const cv::Mat& m) {
  if (m.channels() == 1) {
    return {m.rows, m.cols};
  }
  return {m.rows, m.cols, m.channels()};
}

void expect_info_fills_input(const GoldenLetterboxInfo& info, const std::string& name) {
  EXPECT_EQ(info.top + info.new_h + info.bottom, kInputSize) << name;
  EXPECT_EQ(info.left + info.new_w + info.right, kInputSize) << name;
  EXPECT_GE(info.top, manifest().border) << name;
  EXPECT_GE(info.left, manifest().border) << name;
}

void expect_valid(const std::vector<GoldenDetection>& dets, float conf, const std::string& what) {
  for (std::size_t i = 0; i < dets.size(); ++i) {
    const GoldenDetection& d = dets[i];
    EXPECT_GT(d.score, conf) << what;  // decode keeps score > conf (strictly)
    EXPECT_LE(d.score, 1.0F) << what;
    EXPECT_GE(d.class_id, 0) << what;
    EXPECT_LT(d.class_id, kNumClasses) << what;
    EXPECT_LE(d.box[0], d.box[2]) << what;
    EXPECT_LE(d.box[1], d.box[3]) << what;
    if (i > 0) {
      EXPECT_GE(dets[i - 1].score, d.score) << what << ": not in descending score order";
    }
  }
}

TEST(Golden, ManifestHeader) {
  const GoldenManifest& m = manifest();
  EXPECT_EQ(m.format_version, 1);
  EXPECT_EQ(m.model_sha256.size(), 64U);
  EXPECT_EQ(m.letterbox_size, 256);
  EXPECT_EQ(m.border, 16);
  EXPECT_EQ(m.letterbox_size + 2 * m.border, kInputSize);
  EXPECT_EQ(m.letterbox.size(), 7U);
  EXPECT_EQ(m.detections.size(), 8U);
}

TEST(Golden, EveryLetterboxCaseLoads) {
  for (const GoldenLetterboxCase& c : manifest().letterbox) {
    SCOPED_TRACE(c.name);
    const cv::Mat input = read_png(c.input);
    const cv::Mat output = read_png(c.output);
    EXPECT_EQ(input.depth(), CV_8U);
    EXPECT_EQ(mat_shape(input), c.input_shape);
    EXPECT_EQ(output.type(), CV_8UC3);
    EXPECT_EQ(mat_shape(output), c.output_shape);
    EXPECT_EQ(c.output_shape, (std::vector<int>{kInputSize, kInputSize, 3}));
    EXPECT_EQ(c.info.orig_h, input.rows);
    EXPECT_EQ(c.info.orig_w, input.cols);
    expect_info_fills_input(c.info, c.name);
  }
}

TEST(Golden, EveryDetectionCaseLoads) {
  std::set<std::string> names;
  for (const GoldenDetectionCase& c : manifest().detections) {
    SCOPED_TRACE(c.name);
    EXPECT_TRUE(names.insert(c.name).second) << "duplicate case name";
    EXPECT_EQ(c.raw_shape, (std::vector<std::int64_t>{1, 4 + kNumClasses, kNumAnchors}));
    const std::vector<float> raw = read_raw_f32(c.raw, c.raw_shape);
    ASSERT_EQ(raw.size(), static_cast<std::size_t>(10 * kNumAnchors));
    for (const float v : raw) {
      ASSERT_TRUE(std::isfinite(v));
    }
    expect_info_fills_input(c.info, c.name);

    // Only synthetic cases may carry an image: no NEU-DET pixels in the repository.
    EXPECT_EQ(c.image.has_value(), c.source == "synthetic");
    if (c.image) {
      const cv::Mat img = read_png(*c.image);
      EXPECT_EQ(img.rows, c.info.orig_h);
      EXPECT_EQ(img.cols, c.info.orig_w);
    }

    EXPECT_FLOAT_EQ(c.predict.conf, 0.25F);
    EXPECT_FLOAT_EQ(c.predict.iou, 0.5F);
    EXPECT_EQ(c.predict.max_det, 1000);
    EXPECT_FLOAT_EQ(c.val.conf, 0.001F);
    EXPECT_FLOAT_EQ(c.val.iou, 0.7F);
    EXPECT_EQ(c.val.max_det, 300);
    EXPECT_FALSE(c.predict.input_space.empty());
    ASSERT_TRUE(c.predict.original_space.has_value());
    EXPECT_EQ(c.predict.original_space->size(), c.predict.input_space.size());
    EXPECT_FALSE(c.val.original_space.has_value());
    EXPECT_GE(c.val.input_space.size(), c.predict.input_space.size());
    expect_valid(c.predict.input_space, c.predict.conf, "predict");
    expect_valid(c.val.input_space, c.val.conf, "val");
  }
}

TEST(Golden, ReadRawRejectsWrongShape) {
  const GoldenDetectionCase& c = manifest().detections.front();
  EXPECT_THROW((void)read_raw_f32(c.raw, {1, 10, 1700}), std::runtime_error);
}

// Not a test of the engine's letterbox (that is M3b): it checks the OpenCV primitive. The golden
// canvases were made with Python's OpenCV; if this build's cv::resize (INTER_LINEAR) differs from
// it, no letterbox implementation can match the golden files bit-exactly.
TEST(Golden, OpenCvResizeMatchesPythonOpenCv) {
  for (const GoldenLetterboxCase& c : manifest().letterbox) {
    SCOPED_TRACE(c.name);
    cv::Mat input = read_png(c.input);
    if (input.channels() == 1) {
      cv::cvtColor(input, input, cv::COLOR_GRAY2BGR);
    }
    cv::Mat resized = input;
    if (input.rows != c.info.new_h || input.cols != c.info.new_w) {
      cv::resize(input, resized, cv::Size(c.info.new_w, c.info.new_h), 0.0, 0.0, cv::INTER_LINEAR);
    }
    const cv::Mat canvas = read_png(c.output);
    const cv::Mat region = canvas(cv::Rect(c.info.left, c.info.top, c.info.new_w, c.info.new_h));
    cv::Mat diff;
    cv::absdiff(resized, region, diff);
    double max_diff = 0.0;
    cv::minMaxLoc(diff.reshape(1), nullptr, &max_diff);
    EXPECT_EQ(max_diff, 0.0) << "OpenCV " << CV_VERSION << " resize differs from the golden file";
  }
}

}  // namespace
}  // namespace edge_inspect::test
