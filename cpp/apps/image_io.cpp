#include "image_io.hpp"

#include "edge_inspect/class_names.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace edge_inspect::app {

// cv::imread/imwrite take a char* path, which breaks on Windows for names outside the system code
// page (e.g. "Prüfung" on some systems). So the files go through std::filesystem::path instead.
cv::Mat read_image(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot open image: " + path.u8string());
  }
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file),
                                std::istreambuf_iterator<char>()};
  cv::Mat image;
  if (!bytes.empty()) {
    image = cv::imdecode(bytes, cv::IMREAD_COLOR);
  }
  if (image.empty()) {
    throw std::runtime_error("not a supported image (JPEG or PNG): " + path.u8string());
  }
  return image;
}

void write_png(const std::filesystem::path& path, const cv::Mat& image) {
  std::vector<uchar> bytes;
  if (!cv::imencode(".png", image, bytes)) {
    throw std::runtime_error("cannot encode image: " + path.u8string());
  }
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),  // NOLINT: stream API wants char*
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) {
    throw std::runtime_error("cannot write image: " + path.u8string());
  }
}

std::string class_label(int class_id) {
  if (class_id >= 0 && static_cast<std::size_t>(class_id) < kClassNames.size()) {
    return std::string(kClassNames[static_cast<std::size_t>(class_id)]);
  }
  return "class " + std::to_string(class_id);
}

cv::Mat draw_detections(const cv::Mat& image, const std::vector<Detection>& dets) {
  constexpr int kMinSide = 640;  // enlarge until the longer side has at least this many pixels
  static const std::array<cv::Scalar, 6> colors{
      cv::Scalar(60, 60, 230), cv::Scalar(60, 170, 60),  cv::Scalar(220, 130, 30),
      cv::Scalar(0, 140, 240), cv::Scalar(190, 60, 170), cv::Scalar(150, 140, 0)};  // BGR

  const int longer = std::max(image.cols, image.rows);
  const int scale = std::max(1, (kMinSide + longer - 1) / longer);  // rounded up
  cv::Mat canvas;
  cv::resize(image, canvas, cv::Size(), scale, scale, cv::INTER_CUBIC);

  const auto to_px = [scale](float v) {
    return static_cast<int>(std::lround(v * static_cast<float>(scale)));
  };
  // Lowest score first, so the most confident boxes end up on top.
  for (auto d = dets.rbegin(); d != dets.rend(); ++d) {
    const cv::Scalar& color = colors[static_cast<std::size_t>(d->class_id) % colors.size()];
    const cv::Point top_left(to_px(d->box[0]), to_px(d->box[1]));
    const cv::Point bottom_right(to_px(d->box[2]), to_px(d->box[3]));
    cv::rectangle(canvas, top_left, bottom_right, color, 2);

    std::array<char, 16> score{};
    std::snprintf(score.data(), score.size(), " %.2f", static_cast<double>(d->score));
    const std::string text = class_label(d->class_id) + score.data();
    int baseline = 0;
    const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    // Label above the box, moved inside the image if there is no room.
    const int x = std::clamp(top_left.x, 0, std::max(0, canvas.cols - size.width - 4));
    const int y = std::max(top_left.y, size.height + baseline + 2);
    cv::rectangle(canvas, cv::Point(x, y - size.height - baseline - 2),
                  cv::Point(x + size.width + 4, y), color, cv::FILLED);
    cv::putText(canvas, text, cv::Point(x + 2, y - baseline), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar::all(255), 1, cv::LINE_AA);
  }
  return canvas;
}

}  // namespace edge_inspect::app
