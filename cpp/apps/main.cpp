// edge_inspect: finds steel surface defects in images.
//
//   edge_inspect --model models/yolo11n.onnx photo.jpg
//
// Results go to stdout, log messages and errors to stderr. Exit code 0: success; 1: error while
// running; other values: wrong arguments (from CLI11).
#include "edge_inspect/backend_factory.hpp"
#include "edge_inspect/detector.hpp"
#include "edge_inspect/version.hpp"

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "image_io.hpp"
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ei = edge_inspect;

struct Arguments {
  fs::path model = "models/yolo11n.onnx";
  std::vector<fs::path> images;
  fs::path output_dir = "out";
  bool no_save = false;
  fs::path json;  // empty: no JSON file
  ei::DetectorOptions detector;
  std::string backend = ei::available_backends().front();
  ei::BackendOptions backend_options;
};

// One output file per image; fails before any work if two images would overwrite each other.
std::vector<fs::path> output_paths(const Arguments& args) {
  std::vector<fs::path> paths;
  std::set<fs::path> seen;
  for (const fs::path& image : args.images) {
    fs::path name = image.stem();
    name += "_detections.png";
    paths.push_back(args.output_dir / name);
    if (!seen.insert(paths.back()).second) {
      throw std::runtime_error("two images would be saved as " + paths.back().u8string() +
                               "; run them separately or use --no-save");
    }
  }
  return paths;
}

// Results with full precision, for python -m edge_inspect.compare.
void write_json(const Arguments& args, std::string_view backend, const nlohmann::json& images) {
  const nlohmann::json result{{"format_version", 1},
                              {"backend", backend},
                              {"model", args.model.filename().u8string()},
                              {"conf", args.detector.conf},
                              {"iou", args.detector.iou},
                              {"max_det", args.detector.max_det},
                              {"images", images}};
  std::ofstream file(args.json, std::ios::binary);
  file << result.dump() << '\n';
  file.close();
  if (!file) {
    throw std::runtime_error("cannot write " + args.json.u8string());
  }
  spdlog::info("saved {}", args.json.u8string());
}

void run(const Arguments& args) {
  const std::vector<fs::path> outputs = args.no_save ? std::vector<fs::path>{} : output_paths(args);
  ei::Detector detector(ei::make_backend(args.backend, args.model, args.backend_options),
                        args.detector);
  spdlog::info("loaded {} ({})", args.model.u8string(), detector.backend().name());
  if (!args.no_save) {
    fs::create_directories(args.output_dir);
  }

  nlohmann::json json_images = nlohmann::json::array();
  for (std::size_t i = 0; i < args.images.size(); ++i) {
    const cv::Mat image = ei::app::read_image(args.images[i]);
    const auto start = std::chrono::steady_clock::now();
    const std::vector<ei::Detection> dets = detector.detect(image);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;

    std::printf("%s: %zu defect(s), %.1f ms\n", args.images[i].u8string().c_str(), dets.size(),
                elapsed.count());
    nlohmann::json rows = nlohmann::json::array();
    for (const ei::Detection& d : dets) {
      rows.push_back({d.box[0], d.box[1], d.box[2], d.box[3], d.score, d.class_id});
      std::printf("  %-16s %.2f  box x1=%.1f y1=%.1f x2=%.1f y2=%.1f\n",
                  ei::app::class_label(d.class_id).c_str(), static_cast<double>(d.score),
                  static_cast<double>(d.box[0]), static_cast<double>(d.box[1]),
                  static_cast<double>(d.box[2]), static_cast<double>(d.box[3]));
    }
    json_images.push_back({{"file", args.images[i].filename().u8string()},
                           {"ms", elapsed.count()},
                           {"detections", rows}});
    if (!args.no_save) {
      ei::app::write_png(outputs[i], ei::app::draw_detections(image, dets));
      spdlog::info("saved {}", outputs[i].u8string());
    }
  }
  if (!args.json.empty()) {
    write_json(args, detector.backend().name(), json_images);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    spdlog::set_default_logger(spdlog::stderr_color_mt("edge_inspect"));
    spdlog::set_pattern("[%^%l%$] %v");
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);  // no debug chatter

    Arguments args;
    CLI::App app{"Finds steel surface defects in images (YOLO11n)."};
    argv = app.ensure_utf8(argv);  // Windows: arguments as UTF-8, whatever the system code page
    app.set_version_flag("--version", std::string(ei::version()));
    app.add_option("images", args.images, "Images to inspect (JPEG or PNG)")->required();
    app.add_option("-m,--model", args.model, "Exported .onnx model")->capture_default_str();
    app.add_option("-b,--backend", args.backend, "Inference engine")
        ->check(CLI::IsMember(ei::available_backends()))
        ->capture_default_str();
    app.add_option("-o,--output-dir", args.output_dir, "Folder for images with drawn boxes")
        ->capture_default_str();
    app.add_flag("--no-save", args.no_save, "Only print the results");
    app.add_option("--json", args.json, "Also write the results to this JSON file");
    app.add_option("--engine-cache", args.backend_options.engine_cache_dir,
                   "Folder for compiled TensorRT engines, to start faster next time");
    app.add_option("--conf", args.detector.conf, "Minimum score")
        ->check(CLI::Range(0.0, 1.0))
        ->capture_default_str();
    app.add_option("--iou", args.detector.iou, "NMS overlap threshold")
        ->check(CLI::Range(0.0, 1.0))
        ->capture_default_str();
    app.add_option("--max-det", args.detector.max_det, "Maximum detections per image")
        ->capture_default_str();
    app.add_option("--threads", args.backend_options.threads,
                   "CPU threads (0: the backend's default)")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    CLI11_PARSE(app, argc, argv);

    run(args);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
