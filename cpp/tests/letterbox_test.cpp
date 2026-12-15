// Letterbox and to_input against the golden files (made by python/edge_inspect/reference.py) and
// hand-computed cases. Geometry and canvases must match exactly.
#include "edge_inspect/letterbox.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "golden.hpp"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace edge_inspect {
namespace {

using test::GoldenLetterboxInfo;

const test::GoldenManifest& manifest() {
  static const test::GoldenManifest m = test::load_manifest();
  return m;
}

void expect_info_eq(const LetterboxInfo& a, const GoldenLetterboxInfo& e) {
  EXPECT_EQ(a.orig_h, e.orig_h);
  EXPECT_EQ(a.orig_w, e.orig_w);
  EXPECT_EQ(a.new_h, e.new_h);
  EXPECT_EQ(a.new_w, e.new_w);
  EXPECT_EQ(a.top, e.top);
  EXPECT_EQ(a.bottom, e.bottom);
  EXPECT_EQ(a.left, e.left);
  EXPECT_EQ(a.right, e.right);
}

TEST(Letterbox, ConstantsMatchGoldenFiles) {
  EXPECT_EQ(kContentSize, manifest().letterbox_size);
  EXPECT_EQ(kBorder, manifest().border);
  EXPECT_EQ(kInputSize, 288);
}

TEST(Letterbox, GeometryMatchesGolden) {
  for (const test::GoldenLetterboxCase& c : manifest().letterbox) {
    SCOPED_TRACE(c.name);
    expect_info_eq(letterbox_info(c.info.orig_h, c.info.orig_w), c.info);
  }
  for (const test::GoldenDetectionCase& c : manifest().detections) {
    SCOPED_TRACE(c.name);
    expect_info_eq(letterbox_info(c.info.orig_h, c.info.orig_w), c.info);
  }
}

TEST(Letterbox, CanvasMatchesGoldenExactly) {
  for (const test::GoldenLetterboxCase& c : manifest().letterbox) {
    SCOPED_TRACE(c.name);
    LetterboxInfo info;
    const cv::Mat canvas = letterbox(test::read_png(c.input), info);
    const cv::Mat expected = test::read_png(c.output);
    expect_info_eq(info, c.info);
    ASSERT_EQ(canvas.type(), CV_8UC3);
    ASSERT_EQ(canvas.size(), expected.size());
    EXPECT_EQ(cv::norm(canvas, expected, cv::NORM_INF), 0.0);
  }
}

TEST(Letterbox, SyntheticDetectionImagesGiveGoldenGeometry) {
  for (const test::GoldenDetectionCase& c : manifest().detections) {
    if (!c.image) {
      continue;  // NEU-DET cases have no image in the repository
    }
    SCOPED_TRACE(c.name);
    LetterboxInfo info;
    const cv::Mat canvas = letterbox(test::read_png(*c.image), info);
    expect_info_eq(info, c.info);
    EXPECT_EQ(canvas.rows, kInputSize);
    EXPECT_EQ(canvas.cols, kInputSize);
  }
}

// model_io.md, section 2: w * r = 150.5 must round to 150 (half to even), not 151.
TEST(Letterbox, RoundsHalfToEven) {
  const LetterboxInfo info = letterbox_info(512, 301);
  EXPECT_EQ(info.new_h, 256);
  EXPECT_EQ(info.new_w, 150);
  EXPECT_EQ(info.left, 53 + kBorder);  // (256 - 150) / 2 = 53
  EXPECT_EQ(info.right, 53 + kBorder);
  EXPECT_EQ(info.top, kBorder);
  EXPECT_EQ(info.bottom, kBorder);
}

// An odd padding (155 px) puts the extra pixel at the bottom.
TEST(Letterbox, OddPaddingExtraPixelAtBottomRight) {
  const LetterboxInfo tall = letterbox_info(101, 256, 256, 0);
  EXPECT_EQ(tall.new_h, 101);
  EXPECT_EQ(tall.top, 77);
  EXPECT_EQ(tall.bottom, 78);
  const LetterboxInfo wide = letterbox_info(256, 101, 256, 0);
  EXPECT_EQ(wide.left, 77);
  EXPECT_EQ(wide.right, 78);
}

TEST(Letterbox, SmallImagesAreScaledUp) {
  const LetterboxInfo info = letterbox_info(10, 20);
  EXPECT_EQ(info.new_w, 256);
  EXPECT_EQ(info.new_h, 128);
}

TEST(Letterbox, RejectsInvalidInput) {
  EXPECT_THROW((void)letterbox_info(0, 10), std::invalid_argument);
  EXPECT_THROW((void)letterbox_info(10, -1), std::invalid_argument);

  LetterboxInfo info;
  info.orig_h = 42;  // must stay unchanged when letterbox throws
  EXPECT_THROW((void)letterbox(cv::Mat(), info), std::invalid_argument);
  EXPECT_THROW((void)letterbox(cv::Mat(4, 4, CV_32FC3, cv::Scalar::all(0)), info),
               std::invalid_argument);
  EXPECT_THROW((void)letterbox(cv::Mat(4, 4, CV_8UC4, cv::Scalar::all(0)), info),
               std::invalid_argument);
  EXPECT_EQ(info.orig_h, 42);
}

TEST(ToInput, PlanarRgbDividedBy255) {
  // 2 x 3 BGR image with distinct values per pixel and channel.
  cv::Mat canvas(2, 3, CV_8UC3);
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 3; ++x) {
      const int base = 10 * (y * 3 + x);
      canvas.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(base), static_cast<uchar>(base + 1),
                                             static_cast<uchar>(base + 2));  // B, G, R
    }
  }
  canvas.at<cv::Vec3b>(1, 2) = cv::Vec3b(0, kPadValue, 255);

  std::vector<float> t(3 * 6, -1.0F);
  to_input(canvas, t.data());

  for (std::size_t i = 0; i < 5; ++i) {  // pixel i = row-major index
    const auto base = static_cast<float>(10 * i);
    EXPECT_EQ(t[0 * 6 + i], (base + 2.0F) / 255.0F) << "R plane, pixel " << i;
    EXPECT_EQ(t[1 * 6 + i], (base + 1.0F) / 255.0F) << "G plane, pixel " << i;
    EXPECT_EQ(t[2 * 6 + i], base / 255.0F) << "B plane, pixel " << i;
  }
  EXPECT_EQ(t[0 * 6 + 5], 1.0F);
  EXPECT_EQ(t[1 * 6 + 5], 114.0F / 255.0F);
  EXPECT_EQ(t[2 * 6 + 5], 0.0F);
}

TEST(ToInput, WorksOnNonContiguousRoi) {
  cv::Mat big(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
  big(cv::Rect(1, 1, 2, 2)).setTo(cv::Scalar(30, 20, 10));
  const cv::Mat roi = big(cv::Rect(1, 1, 2, 2));
  ASSERT_FALSE(roi.isContinuous());
  std::vector<float> t(3 * 4);
  to_input(roi, t.data());
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(t[i], 10.0F / 255.0F);
    EXPECT_EQ(t[4 + i], 20.0F / 255.0F);
    EXPECT_EQ(t[8 + i], 30.0F / 255.0F);
  }
}

TEST(ToInput, RejectsInvalidInput) {
  std::vector<float> t(3 * 4);
  EXPECT_THROW(to_input(cv::Mat(), t.data()), std::invalid_argument);
  EXPECT_THROW(to_input(cv::Mat(2, 2, CV_8UC1, cv::Scalar(0)), t.data()), std::invalid_argument);
  EXPECT_THROW(to_input(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(0)), nullptr),
               std::invalid_argument);
}

}  // namespace
}  // namespace edge_inspect
