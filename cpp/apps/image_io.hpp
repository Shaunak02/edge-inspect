// Image files and drawing for the command-line program.
#pragma once

#include "edge_inspect/postprocess.hpp"

#include <opencv2/core/mat.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace edge_inspect::app {

// Reads an image as 8-bit BGR. Throws std::runtime_error if it cannot be read or decoded.
[[nodiscard]] cv::Mat read_image(const std::filesystem::path& path);

// Writes a PNG. Throws std::runtime_error on failure.
void write_png(const std::filesystem::path& path, const cv::Mat& image);

// "scratches", or "class 7" for an id without a name.
[[nodiscard]] std::string class_label(int class_id);

// A copy of the image with boxes and labels. Small images are enlarged first (NEU-DET images are
// only 200 x 200), otherwise the labels would cover the defects.
[[nodiscard]] cv::Mat draw_detections(const cv::Mat& image, const std::vector<Detection>& dets);

}  // namespace edge_inspect::app
