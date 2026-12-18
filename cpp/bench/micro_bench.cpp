// Micro-benchmarks (Google Benchmark) of the code around the network: letterbox, input conversion,
// decode and NMS. Inputs are a NEU-DET-sized image and a real raw output from tests/golden/.
//
//   build/<preset>/bin/edge_inspect_micro_bench [--benchmark_filter=Nms]
#include "edge_inspect/letterbox.hpp"
#include "edge_inspect/postprocess.hpp"

#include <benchmark/benchmark.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ei = edge_inspect;

constexpr int kChannels = 10;  // yolo11n: 4 box values + 6 classes
constexpr int kAnchors = 1701;

// The first NEU-DET raw output of the golden files (68,040 bytes of float32, no header).
const std::vector<float>& raw_output() {
  static const std::vector<float> raw = [] {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(
             std::filesystem::path(EDGE_GOLDEN_DIR) / "detections")) {
      if (entry.path().extension() == ".bin") {
        files.push_back(entry.path());
      }
    }
    if (files.empty()) {
      throw std::runtime_error("no .raw.bin file in tests/golden/detections");
    }
    std::sort(files.begin(), files.end());
    std::vector<float> values(static_cast<std::size_t>(kChannels) * kAnchors);
    std::ifstream file(files.front(), std::ios::binary);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!file) {
      throw std::runtime_error("cannot read " + files.front().u8string());
    }
    return values;
  }();
  return raw;
}

cv::Mat neu_sized_image() {  // 200 x 200 gray, the NEU-DET format, with some texture
  cv::Mat image(200, 200, CV_8UC1);
  cv::randu(image, cv::Scalar(60), cv::Scalar(200));
  return image;
}

void BM_Letterbox(benchmark::State& state) {
  const cv::Mat image = neu_sized_image();
  ei::LetterboxInfo info;
  for (auto _ : state) {
    benchmark::DoNotOptimize(ei::letterbox(image, info));
  }
}
BENCHMARK(BM_Letterbox);

void BM_ToInput(benchmark::State& state) {
  ei::LetterboxInfo info;
  const cv::Mat canvas = ei::letterbox(neu_sized_image(), info);
  std::vector<float> input(3U * ei::kInputSize * ei::kInputSize);
  for (auto _ : state) {
    ei::to_input(canvas, input.data());
    benchmark::ClobberMemory();  // the result counts as used
  }
}
BENCHMARK(BM_ToInput);

// Arg: confidence threshold in thousandths. 250: inference default; 1: mAP evaluation.
void BM_Decode(benchmark::State& state) {
  const float conf = static_cast<float>(state.range(0)) / 1000.0F;
  for (auto _ : state) {
    benchmark::DoNotOptimize(ei::decode(raw_output().data(), kChannels, kAnchors, conf));
  }
  state.counters["candidates"] =
      static_cast<double>(ei::decode(raw_output().data(), kChannels, kAnchors, conf).size());
}
BENCHMARK(BM_Decode)->Arg(250)->Arg(1);

void BM_Nms(benchmark::State& state) {
  const float conf = static_cast<float>(state.range(0)) / 1000.0F;
  const std::vector<ei::Detection> candidates =
      ei::decode(raw_output().data(), kChannels, kAnchors, conf);
  const float iou = state.range(0) == 1 ? 0.7F : ei::kDefaultIou;
  const std::size_t max_det = state.range(0) == 1 ? 300 : ei::kDefaultMaxDet;
  for (auto _ : state) {
    benchmark::DoNotOptimize(ei::nms(candidates, iou, max_det));
  }
  state.counters["candidates"] = static_cast<double>(candidates.size());
}
BENCHMARK(BM_Nms)->Arg(250)->Arg(1);

}  // namespace

BENCHMARK_MAIN();
