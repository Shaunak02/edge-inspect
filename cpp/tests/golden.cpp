#include "golden.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#ifndef EDGE_GOLDEN_DIR
#error "EDGE_GOLDEN_DIR must be defined by the build system"
#endif

namespace edge_inspect::test {
namespace {

using nlohmann::json;
namespace fs = std::filesystem;

constexpr int kSupportedFormatVersion = 1;

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + path.string());
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

GoldenLetterboxInfo parse_info(const json& j) {
  GoldenLetterboxInfo info;
  info.orig_h = j.at("orig_h").get<int>();
  info.orig_w = j.at("orig_w").get<int>();
  info.new_h = j.at("new_h").get<int>();
  info.new_w = j.at("new_w").get<int>();
  info.top = j.at("top").get<int>();
  info.bottom = j.at("bottom").get<int>();
  info.left = j.at("left").get<int>();
  info.right = j.at("right").get<int>();
  return info;
}

// Rows are [x1, y1, x2, y2, score, class_id]. The numbers are float32 values written as
// decimal doubles: reading a double and casting to float restores the float32 bit-exactly.
std::vector<GoldenDetection> parse_detections(const json& rows) {
  std::vector<GoldenDetection> out;
  out.reserve(rows.size());
  for (const json& row : rows) {
    if (row.size() != 6) {
      throw std::runtime_error("detection row must have 6 values: " + row.dump());
    }
    GoldenDetection d;
    for (std::size_t i = 0; i < 4; ++i) {
      d.box[i] = static_cast<float>(row[i].get<double>());
    }
    d.score = static_cast<float>(row[4].get<double>());
    d.class_id = row[5].get<int>();
    out.push_back(d);
  }
  return out;
}

GoldenExpected parse_expected(const json& j) {
  GoldenExpected e;
  e.conf = static_cast<float>(j.at("conf").get<double>());
  e.iou = static_cast<float>(j.at("iou").get<double>());
  e.max_det = j.at("max_det").get<int>();
  e.input_space = parse_detections(j.at("input_space"));
  if (j.contains("original_space")) {
    e.original_space = parse_detections(j.at("original_space"));
  }
  return e;
}

bool is_little_endian() {
  const std::uint32_t one = 1;
  unsigned char first = 0;
  std::memcpy(&first, &one, 1);
  return first == 1;
}

}  // namespace

fs::path golden_dir() { return fs::path(EDGE_GOLDEN_DIR); }

GoldenManifest load_manifest(const fs::path& dir) {
  const fs::path file = dir / "manifest.json";
  json j;
  try {
    j = json::parse(read_text(file));
  } catch (const json::exception& e) {
    throw std::runtime_error(file.string() + ": " + e.what());
  }

  GoldenManifest m;
  m.format_version = j.at("format_version").get<int>();
  if (m.format_version != kSupportedFormatVersion) {
    throw std::runtime_error(file.string() + ": unsupported format_version " +
                             std::to_string(m.format_version));
  }
  m.model_sha256 = j.at("model").at("sha256").get<std::string>();
  m.letterbox_size = j.at("preprocess").at("letterbox_size").get<int>();
  m.border = j.at("preprocess").at("border").get<int>();

  for (const json& c : j.at("letterbox")) {
    GoldenLetterboxCase lc;
    lc.name = c.at("name").get<std::string>();
    lc.input = dir / c.at("input").get<std::string>();
    lc.input_shape = c.at("input_shape").get<std::vector<int>>();
    lc.output = dir / c.at("output").get<std::string>();
    lc.output_shape = c.at("output_shape").get<std::vector<int>>();
    lc.info = parse_info(c.at("info"));
    m.letterbox.push_back(std::move(lc));
  }

  for (const json& c : j.at("detections")) {
    GoldenDetectionCase dc;
    dc.name = c.at("name").get<std::string>();
    dc.source = c.at("source").get<std::string>();
    if (!c.at("image").is_null()) {
      dc.image = dir / c.at("image").get<std::string>();
    }
    const json& raw = c.at("raw");
    if (raw.at("dtype").get<std::string>() != "float32" ||
        raw.at("byte_order").get<std::string>() != "little") {
      throw std::runtime_error(dc.name + ": raw output must be little-endian float32");
    }
    dc.raw = dir / raw.at("file").get<std::string>();
    dc.raw_shape = raw.at("shape").get<std::vector<std::int64_t>>();
    dc.info = parse_info(c.at("info"));
    dc.predict = parse_expected(c.at("expected").at("predict"));
    dc.val = parse_expected(c.at("expected").at("val"));
    m.detections.push_back(std::move(dc));
  }
  return m;
}

std::vector<float> read_raw_f32(const fs::path& path, const std::vector<std::int64_t>& shape) {
  if (!is_little_endian()) {
    throw std::runtime_error("read_raw_f32 assumes a little-endian host");
  }
  std::int64_t count = 1;
  for (const std::int64_t d : shape) {
    if (d <= 0) {
      throw std::runtime_error(path.string() + ": shape dimensions must be positive");
    }
    count *= d;
  }
  const std::string bytes = read_text(path);
  const auto expected_bytes = static_cast<std::size_t>(count) * sizeof(float);
  if (bytes.size() != expected_bytes) {
    throw std::runtime_error(path.string() + ": " + std::to_string(bytes.size()) +
                             " bytes, expected " + std::to_string(expected_bytes));
  }
  std::vector<float> values(static_cast<std::size_t>(count));
  std::memcpy(values.data(), bytes.data(), expected_bytes);
  return values;
}

cv::Mat read_png(const fs::path& path) {
  cv::Mat img = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (img.empty()) {
    throw std::runtime_error("cannot read image " + path.string());
  }
  return img;
}

std::optional<std::string> env(const char* name) {
#ifdef _MSC_VER
  // std::getenv is flagged as unsafe by MSVC (C4996); _dupenv_s is the documented replacement.
  char* value = nullptr;
  std::size_t length = 0;
  if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) {
    return std::nullopt;
  }
  std::string text(value);
  std::free(value);
#else
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  std::string text(value);
#endif
  if (text.empty()) {
    return std::nullopt;
  }
  return text;
}

std::optional<fs::path> model_path_from_env() {
  const auto value = env("EDGE_MODEL_PATH");
  return value ? std::optional<fs::path>(*value) : std::nullopt;
}

}  // namespace edge_inspect::test
