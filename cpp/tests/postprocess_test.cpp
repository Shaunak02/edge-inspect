// decode, NMS and unletterbox against the golden files (made by python/edge_inspect/reference.py
// from real model outputs) and hand-computed cases. Results must match exactly.
#include "edge_inspect/postprocess.hpp"

#include <gtest/gtest.h>

#include "golden.hpp"
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge_inspect {
namespace {

constexpr int kChannels = 10;  // 4 box values + 6 classes
constexpr int kAnchors = 1701;

const test::GoldenManifest& manifest() {
  static const test::GoldenManifest m = test::load_manifest();
  return m;
}

LetterboxInfo to_info(const test::GoldenLetterboxInfo& g) {
  LetterboxInfo i;
  i.orig_h = g.orig_h;
  i.orig_w = g.orig_w;
  i.new_h = g.new_h;
  i.new_w = g.new_w;
  i.top = g.top;
  i.bottom = g.bottom;
  i.left = g.left;
  i.right = g.right;
  return i;
}

void expect_same(const std::vector<Detection>& actual,
                 const std::vector<test::GoldenDetection>& expected, const std::string& what) {
  ASSERT_EQ(actual.size(), expected.size()) << what;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    for (std::size_t k = 0; k < 4; ++k) {
      EXPECT_EQ(actual[i].box[k], expected[i].box[k])
          << what << ", detection " << i << ", box " << k;
    }
    EXPECT_EQ(actual[i].score, expected[i].score) << what << ", detection " << i;
    EXPECT_EQ(actual[i].class_id, expected[i].class_id) << what << ", detection " << i;
  }
}

std::vector<Detection> run(const std::vector<float>& raw, const test::GoldenExpected& t) {
  return nms(decode(raw.data(), kChannels, kAnchors, t.conf), t.iou,
             static_cast<std::size_t>(t.max_det));
}

TEST(Postprocess, MatchesGoldenAtPredictThresholds) {
  for (const test::GoldenDetectionCase& c : manifest().detections) {
    SCOPED_TRACE(c.name);
    const std::vector<float> raw = test::read_raw_f32(c.raw, c.raw_shape);
    std::vector<Detection> dets = run(raw, c.predict);
    expect_same(dets, c.predict.input_space, "input space");
    ASSERT_TRUE(c.predict.original_space.has_value());
    unletterbox(dets, to_info(c.info));
    expect_same(dets, *c.predict.original_space, "original space");
  }
}

TEST(Postprocess, MatchesGoldenAtValThresholds) {
  for (const test::GoldenDetectionCase& c : manifest().detections) {
    SCOPED_TRACE(c.name);
    const std::vector<float> raw = test::read_raw_f32(c.raw, c.raw_shape);
    expect_same(run(raw, c.val), c.val.input_space, "input space");
  }
}

// Builds a channel-major [4 + classes, anchors] output from per-anchor rows.
std::vector<float> make_output(const std::vector<std::vector<float>>& anchors) {
  const std::size_t channels = anchors.front().size();
  const std::size_t n = anchors.size();
  std::vector<float> out(channels * n);
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t k = 0; k < channels; ++k) {
      out[k * n + a] = anchors[a][k];
    }
  }
  return out;
}

TEST(Decode, ChannelMajorLayoutAndCorners) {
  //                       cx    cy    w     h    class 0  class 1
  const auto out =
      make_output({{10.F, 20.F, 4.F, 6.F, 0.10F, 0.90F}, {50.F, 60.F, 8.F, 2.F, 0.80F, 0.30F}});
  const std::vector<Detection> d = decode(out.data(), 6, 2, 0.25F);
  ASSERT_EQ(d.size(), 2U);
  EXPECT_EQ(d[0].box, (std::array<float, 4>{8.F, 17.F, 12.F, 23.F}));
  EXPECT_EQ(d[0].score, 0.90F);
  EXPECT_EQ(d[0].class_id, 1);
  EXPECT_EQ(d[1].box, (std::array<float, 4>{46.F, 59.F, 54.F, 61.F}));
  EXPECT_EQ(d[1].class_id, 0);
}

TEST(Decode, ScoreMustBeStrictlyAboveConf) {
  const auto out = make_output({{0.F, 0.F, 1.F, 1.F, 0.25F}, {0.F, 0.F, 1.F, 1.F, 0.2500001F}});
  const std::vector<Detection> d = decode(out.data(), 5, 2, 0.25F);
  ASSERT_EQ(d.size(), 1U);
  EXPECT_EQ(d[0].score, 0.2500001F);
}

TEST(Decode, TiedClassScoresPickFirstClass) {
  const auto out = make_output({{0.F, 0.F, 1.F, 1.F, 0.1F, 0.7F, 0.7F}});
  const std::vector<Detection> d = decode(out.data(), 7, 1, 0.25F);
  ASSERT_EQ(d.size(), 1U);
  EXPECT_EQ(d[0].class_id, 1);
}

TEST(Decode, RejectsInvalidInput) {
  const std::vector<float> out(10);
  EXPECT_THROW((void)decode(nullptr, 5, 2, 0.25F), std::invalid_argument);
  EXPECT_THROW((void)decode(out.data(), 4, 2, 0.25F), std::invalid_argument);
  EXPECT_THROW((void)decode(out.data(), 5, -1, 0.25F), std::invalid_argument);
  EXPECT_TRUE(decode(out.data(), 5, 0, 0.25F).empty());
}

TEST(BoxIou, KnownValues) {
  const std::array<float, 4> a{0.F, 0.F, 2.F, 2.F};
  EXPECT_EQ(box_iou(a, a), 1.0F);
  EXPECT_EQ(box_iou(a, {1.F, 0.F, 3.F, 2.F}), 2.0F / 6.0F);              // overlap 2, union 6
  EXPECT_EQ(box_iou(a, {5.F, 5.F, 6.F, 6.F}), 0.0F);                     // disjoint
  EXPECT_EQ(box_iou(a, {2.F, 0.F, 4.F, 2.F}), 0.0F);                     // touching edges
  EXPECT_EQ(box_iou({1.F, 1.F, 1.F, 1.F}, {1.F, 1.F, 1.F, 1.F}), 0.0F);  // empty union
}

Detection det(std::array<float, 4> box, float score, int class_id) {
  Detection d;
  d.box = box;
  d.score = score;
  d.class_id = class_id;
  return d;
}

TEST(Nms, SuppressesOverlapsOfSameClassOnly) {
  const std::vector<Detection> c{det({0, 0, 10, 10}, 0.6F, 0),  //
                                 det({1, 0, 11, 10}, 0.9F, 0),  // IoU with first: 90 / 110
                                 det({1, 0, 11, 10}, 0.5F, 1)};
  const std::vector<Detection> k = nms(c, 0.5F, 100);
  ASSERT_EQ(k.size(), 2U);
  EXPECT_EQ(k[0].score, 0.9F);  // descending score order
  EXPECT_EQ(k[1].class_id, 1);  // other class: never suppressed
}

TEST(Nms, IouEqualToThresholdIsKept) {
  // Overlap 2 x 2 = 4, union 6 + 6 - 4 = 8: IoU exactly 0.5, which does not suppress (IoU > iou).
  const std::vector<Detection> c{det({0, 0, 2, 3}, 0.9F, 0), det({0, 1, 2, 4}, 0.8F, 0)};
  ASSERT_EQ(box_iou(c[0].box, c[1].box), 0.5F);
  EXPECT_EQ(nms(c, 0.5F, 100).size(), 2U);
  EXPECT_EQ(nms(c, 0.49F, 100).size(), 1U);
}

TEST(Nms, EqualScoresKeepInputOrder) {
  const std::vector<Detection> c{det({0, 0, 1, 1}, 0.7F, 0), det({5, 5, 6, 6}, 0.7F, 0),
                                 det({0, 0, 1, 1}, 0.7F, 0)};  // duplicate of the first
  const std::vector<Detection> k = nms(c, 0.5F, 100);
  ASSERT_EQ(k.size(), 2U);
  EXPECT_EQ(k[0].box[0], 0.F);  // the first one wins; its duplicate is suppressed
  EXPECT_EQ(k[1].box[0], 5.F);
}

TEST(Nms, StopsAtMaxDet) {
  std::vector<Detection> c;
  for (int i = 0; i < 5; ++i) {
    const auto x = static_cast<float>(10 * i);
    c.push_back(det({x, 0, x + 1, 1}, 0.1F * static_cast<float>(i + 1), 0));
  }
  const std::vector<Detection> k = nms(c, 0.5F, 3);
  ASSERT_EQ(k.size(), 3U);
  EXPECT_EQ(k[0].score, 0.5F);
  EXPECT_TRUE(nms({}, 0.5F, 3).empty());
  EXPECT_TRUE(nms(c, 0.5F, 0).empty());
}

TEST(Unletterbox, SubtractsPaddingDividesByGainAndClips) {
  // 100 x 200 image: scaled by 1.28 to 128 x 256, padded to 288 (top 80, left 16).
  const LetterboxInfo info = letterbox_info(100, 200);
  ASSERT_EQ(info.top, 80);
  ASSERT_EQ(info.left, 16);
  std::vector<Detection> d{det({16.F, 80.F, 272.F, 208.F}, 0.9F, 0),  // the whole image
                           det({0.F, 0.F, 288.F, 288.F}, 0.8F, 0)};   // beyond it: clipped
  unletterbox(d, info);
  EXPECT_EQ(d[0].box, (std::array<float, 4>{0.F, 0.F, 200.F, 100.F}));
  EXPECT_EQ(d[1].box, (std::array<float, 4>{0.F, 0.F, 200.F, 100.F}));
}

TEST(Unletterbox, RejectsInvalidInfo) {
  std::vector<Detection> d;
  EXPECT_THROW(unletterbox(d, LetterboxInfo{}), std::invalid_argument);
}

}  // namespace
}  // namespace edge_inspect
