// Readers for the golden files in tests/golden/ (format: tests/golden/README.md).
//
// The golden files are produced by the Python reference pipeline (python/edge_inspect/golden.py).
// These types are test-only and deliberately independent of the engine's own types, so the tests
// compare the engine against data, not against itself.
#pragma once

#include <opencv2/core/mat.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace edge_inspect::test {

// Letterbox geometry; padding values include the 16 px border (model_io.md, section 2).
struct GoldenLetterboxInfo {
  int orig_h = 0;
  int orig_w = 0;
  int new_h = 0;
  int new_w = 0;
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
};

// One detection: x1, y1, x2, y2, score (exact float32 values), class id.
struct GoldenDetection {
  std::array<float, 4> box{};
  float score = 0.0F;
  int class_id = 0;
};

// Expected NMS output at one set of thresholds, in descending score order.
struct GoldenExpected {
  float conf = 0.0F;
  float iou = 0.0F;
  int max_det = 0;
  std::vector<GoldenDetection> input_space;                    // model input pixels (288 x 288)
  std::optional<std::vector<GoldenDetection>> original_space;  // only for "predict"
};

struct GoldenLetterboxCase {
  std::string name;
  std::filesystem::path input;   // absolute path of the input PNG
  std::vector<int> input_shape;  // [h, w] (grayscale) or [h, w, 3] (BGR)
  std::filesystem::path output;  // absolute path of the expected 288 x 288 x 3 BGR canvas
  std::vector<int> output_shape;
  GoldenLetterboxInfo info;
};

struct GoldenDetectionCase {
  std::string name;
  std::string source;                          // "synthetic" or "NEU-DET test image <file>"
  std::optional<std::filesystem::path> image;  // synthetic cases only (no NEU-DET pixels)
  std::filesystem::path raw;                   // raw model output, little-endian float32
  std::vector<std::int64_t> raw_shape;         // [1, 10, 1701]
  GoldenLetterboxInfo info;
  GoldenExpected predict;  // conf 0.25, IoU 0.5, max_det 1000
  GoldenExpected val;      // conf 0.001, IoU 0.7, max_det 300
};

struct GoldenManifest {
  int format_version = 0;
  std::string model_sha256;  // the .onnx the raw outputs came from
  int letterbox_size = 0;    // 256
  int border = 0;            // 16
  std::vector<GoldenLetterboxCase> letterbox;
  std::vector<GoldenDetectionCase> detections;
};

// tests/golden/ in the source tree (set by CMake).
[[nodiscard]] std::filesystem::path golden_dir();

// Parses manifest.json; relative paths in it are resolved against dir. Throws std::runtime_error
// if the file is missing, malformed or has an unsupported format_version.
[[nodiscard]] GoldenManifest load_manifest(const std::filesystem::path& dir = golden_dir());

// Reads a headerless little-endian float32 file. Throws if its size does not match the shape.
[[nodiscard]] std::vector<float> read_raw_f32(const std::filesystem::path& path,
                                              const std::vector<std::int64_t>& shape);

// Reads a PNG unchanged (1 channel stays 1 channel). Throws if it cannot be read.
[[nodiscard]] cv::Mat read_png(const std::filesystem::path& path);

// Value of an environment variable; empty if it is not set or has no text.
[[nodiscard]] std::optional<std::string> env(const char* name);

// Value of the environment variable EDGE_MODEL_PATH, if set and non-empty. Tests that need
// models/yolo11n.onnx call GTEST_SKIP() when this is empty (the model is never committed).
[[nodiscard]] std::optional<std::filesystem::path> model_path_from_env();

}  // namespace edge_inspect::test
