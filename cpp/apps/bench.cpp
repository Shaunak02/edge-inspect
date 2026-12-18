// edge_inspect_bench: latency and throughput of every backend/model pair on the same images.
//
//   edge_inspect_bench --run onnxruntime=models/yolo11n.onnx --run openvino=models/yolo11n.onnx
//       --out benchmarks/results/bench_cpu.json data/neu_det/images/test/*.jpg
//
// Three measurements per pair, all on images held in memory (no disk access while timing):
//   model     IBackend::infer alone, per batch size (--batch): the network's speed
//   detect    Detector::detect frame after frame: preprocessing + network + postprocessing
//   pipeline  the threaded Pipeline over the same frames: what overlapping the stages gains
// The pairs take turns, --rounds times. If the machine slows down (heat, power saving), every pair
// is affected alike, and the spread of the per-round medians in the output shows it.
#include "edge_inspect/backend_factory.hpp"
#include "edge_inspect/detector.hpp"
#include "edge_inspect/pipeline.hpp"
#include "edge_inspect/version.hpp"

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <spdlog/spdlog.h>

#include "image_io.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define EDGE_HAS_CPUID 1
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#define EDGE_HAS_CPUID 1
#endif

namespace {

namespace ei = edge_inspect;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using json = nlohmann::json;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// The processor's name as it reports it, e.g. "Intel(R) Core(TM) i5-7300HQ CPU @ 2.50GHz".
std::string cpu_name() {
#ifdef EDGE_HAS_CPUID
  std::array<unsigned int, 12> words{};
  for (unsigned int i = 0; i < 3; ++i) {
    const unsigned int leaf = 0x80000002U + i;  // the brand string, 16 bytes per leaf
    unsigned int* r = &words[static_cast<std::size_t>(i) * 4];
#ifdef _MSC_VER
    std::array<int, 4> regs{};
    __cpuid(regs.data(), static_cast<int>(leaf));
    for (std::size_t k = 0; k < 4; ++k) {
      r[k] = static_cast<unsigned int>(regs[k]);
    }
#else
    if (__get_cpuid(leaf, &r[0], &r[1], &r[2], &r[3]) == 0) {
      return "unknown CPU";
    }
#endif
  }
  std::string name(reinterpret_cast<const char*>(words.data()), sizeof(words));
  name = name.c_str();  // cut at the first terminating zero
  const auto first = name.find_first_not_of(' ');
  return first == std::string::npos ? "unknown CPU" : name.substr(first);
#else
  return "unknown CPU";
#endif
}

const char* os_name() {
#if defined(_WIN32)
  return "Windows";
#elif defined(__linux__)
  return "Linux";
#else
  return "other";
#endif
}

// Percentiles by sorting (nearest rank), mean and minimum, in milliseconds.
json summarize(std::vector<double> ms) {
  if (ms.empty()) {
    return json::object();
  }
  std::sort(ms.begin(), ms.end());
  const auto at = [&](double q) {
    const auto rank = static_cast<std::size_t>(q * static_cast<double>(ms.size() - 1) + 0.5);
    return ms[std::min(rank, ms.size() - 1)];
  };
  const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / static_cast<double>(ms.size());
  return {{"n", ms.size()},  {"p50", at(0.50)}, {"p95", at(0.95)},
          {"p99", at(0.99)}, {"mean", mean},    {"min", ms.front()}};
}

double median(std::vector<double> v) { return summarize(std::move(v)).value("p50", 0.0); }

struct Config {
  std::string backend;
  fs::path model;
  std::optional<ei::Pipeline> pipeline;  // owns the Detector and its backend
  // Measurements of all rounds: model time per batch size, detect, pipeline.
  std::vector<std::vector<double>> model_ms;         // [batch index] -> call times
  std::vector<std::vector<double>> model_round_p50;  // [batch index] -> per-round medians
  std::vector<double> detect_ms;
  std::vector<double> detect_round_fps;
  std::vector<double> pipeline_latency_ms;
  std::vector<double> pipeline_round_fps;
  std::array<std::vector<double>, 3> stage_ms;  // preprocess, inference, postprocess
};

struct Arguments {
  std::vector<std::string> runs;
  std::vector<fs::path> images;
  std::vector<int> batches{1};
  int iterations = 300;
  int warmup = 30;
  int rounds = 3;
  int frames = 500;
  int pipeline_batch = 1;
  ei::BackendOptions backend_options;
  std::string device;
  fs::path out;
};

// The network alone: `iterations` images as calls of `batch` images each.
void measure_model(Config& c, const std::vector<std::vector<float>>& inputs, const Arguments& args,
                   std::size_t batch_index) {
  ei::IBackend& backend = c.pipeline->detector().backend();
  const auto batch = static_cast<std::size_t>(args.batches[batch_index]);
  const std::size_t per_image = backend.shape().input_size();
  std::vector<float> input(batch * per_image);
  for (std::size_t k = 0; k < batch; ++k) {  // real images, so INT8 and FP16 see real values
    const auto& image = inputs[k % inputs.size()];
    std::copy(image.begin(), image.end(),
              input.begin() + static_cast<std::ptrdiff_t>(k * per_image));
  }
  std::vector<float> output;
  for (int i = 0; i < args.warmup; ++i) {
    backend.infer(input.data(), static_cast<int>(batch), output);
  }
  const int calls = std::max(10, args.iterations / static_cast<int>(batch));
  std::vector<double> times;
  for (int i = 0; i < calls; ++i) {
    const auto start = Clock::now();
    backend.infer(input.data(), static_cast<int>(batch), output);
    times.push_back(ms_since(start));
  }
  c.model_round_p50[batch_index].push_back(median(times));
  c.model_ms[batch_index].insert(c.model_ms[batch_index].end(), times.begin(), times.end());
}

// Detector::detect frame after frame, then the same frames through the Pipeline.
void measure_end_to_end(Config& c, const std::vector<cv::Mat>& images, const Arguments& args) {
  ei::Detector& detector = c.pipeline->detector();
  for (int i = 0; i < args.warmup; ++i) {
    (void)detector.detect(images[static_cast<std::size_t>(i) % images.size()]);
  }
  const auto start = Clock::now();
  for (int i = 0; i < args.frames; ++i) {
    const auto frame_start = Clock::now();
    (void)detector.detect(images[static_cast<std::size_t>(i) % images.size()]);
    c.detect_ms.push_back(ms_since(frame_start));
  }
  c.detect_round_fps.push_back(args.frames / (ms_since(start) / 1000.0));

  int next = 0;
  const ei::FrameSource source = [&]() -> std::optional<cv::Mat> {
    if (next >= args.frames) {
      return std::nullopt;
    }
    return images[static_cast<std::size_t>(next++) % images.size()];  // shares the pixels
  };
  const ei::PipelineStats stats = c.pipeline->run(source, [&](ei::FrameResult&& r) {
    c.pipeline_latency_ms.push_back(r.times.latency_ms);
    c.stage_ms[0].push_back(r.times.preprocess_ms);
    c.stage_ms[1].push_back(r.times.infer_ms);
    c.stage_ms[2].push_back(r.times.postprocess_ms);
  });
  c.pipeline_round_fps.push_back(static_cast<double>(stats.frames) / stats.seconds);
}

json spread(const std::vector<double>& per_round) {
  const auto [lo, hi] = std::minmax_element(per_round.begin(), per_round.end());
  // Relative difference of the slowest and the fastest round; large values mean the machine's
  // speed changed during the benchmark.
  return {{"per_round", per_round}, {"spread", *lo > 0 ? (*hi - *lo) / *lo : 0.0}};
}

json report(const std::vector<Config>& configs, const Arguments& args) {
  json results = json::array();
  for (const Config& c : configs) {
    json model = json::array();
    for (std::size_t b = 0; b < args.batches.size(); ++b) {
      json entry = summarize(c.model_ms[b]);
      entry["batch"] = args.batches[b];
      entry["ms_per_image"] = entry["p50"].get<double>() / args.batches[b];
      entry["images_per_s"] = 1000.0 * args.batches[b] / entry["p50"].get<double>();
      entry["rounds_p50"] = spread(c.model_round_p50[b]);
      model.push_back(entry);
    }
    json detect = summarize(c.detect_ms);
    detect["fps"] = spread(c.detect_round_fps);
    json pipeline = {{"latency_ms", summarize(c.pipeline_latency_ms)},
                     {"fps", spread(c.pipeline_round_fps)},
                     {"stage_p50_ms",
                      {{"preprocess", median(c.stage_ms[0])},
                       {"inference", median(c.stage_ms[1])},
                       {"postprocess", median(c.stage_ms[2])}}}};
    results.push_back({{"backend", c.pipeline->detector().backend().name()},
                       {"model", c.model.filename().u8string()},
                       {"model_ms", model},
                       {"detect_ms", detect},
                       {"pipeline", pipeline}});
  }
  return {{"format_version", 1},
          {"tool", "edge_inspect_bench"},
          {"version", std::string(ei::version())},
          {"host",
           {{"cpu", cpu_name()},
            {"logical_cpus", std::thread::hardware_concurrency()},
            {"os", os_name()},
            {"device", args.device.empty() ? cpu_name() : args.device}}},
          {"settings",
           {{"images", args.images.size()},
            {"iterations", args.iterations},
            {"warmup", args.warmup},
            {"rounds", args.rounds},
            {"frames", args.frames},
            {"pipeline_batch", args.pipeline_batch},
            {"threads", args.backend_options.threads}}},
          {"results", results}};
}

void print_summary(const json& r) {
  std::printf("%-18s %-20s %6s %9s %9s %10s %11s %8s\n", "backend", "model", "batch", "p50 ms",
              "p95 ms", "img/s", "detect fps", "pipe fps");
  for (const json& c : r["results"]) {
    for (const json& m : c["model_ms"]) {
      std::printf("%-18s %-20s %6d %9.2f %9.2f %10.1f %11.1f %8.1f\n",
                  c["backend"].get<std::string>().c_str(), c["model"].get<std::string>().c_str(),
                  m["batch"].get<int>(), m["p50"].get<double>(), m["p95"].get<double>(),
                  m["images_per_s"].get<double>(),
                  median(c["detect_ms"]["fps"]["per_round"].get<std::vector<double>>()),
                  median(c["pipeline"]["fps"]["per_round"].get<std::vector<double>>()));
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    spdlog::set_pattern("[%^%l%$] %v");
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);

    Arguments args;
    CLI::App app{"Measures the latency and throughput of edge_inspect's backends."};
    argv = app.ensure_utf8(argv);
    app.set_version_flag("--version", std::string(ei::version()));
    app.add_option("--run", args.runs, "backend=model.onnx, repeat for several (required)")
        ->required();
    app.add_option("images", args.images, "Images to use (read into memory first)")->required();
    app.add_option("--batch", args.batches, "Batch sizes for the model measurement")
        ->delimiter(',')
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--iterations", args.iterations, "Images per model measurement and round")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--warmup", args.warmup, "Untimed calls before each measurement")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    app.add_option("--rounds", args.rounds, "Times every measurement is repeated, alternating")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--frames", args.frames, "Frames per detect and pipeline measurement")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--pipeline-batch", args.pipeline_batch, "Largest batch in the pipeline")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--threads", args.backend_options.threads, "CPU threads; 0: runtime default")
        ->check(CLI::NonNegativeNumber)
        ->capture_default_str();
    app.add_option("--engine-cache", args.backend_options.engine_cache_dir,
                   "Folder for compiled TensorRT engines");
    app.add_option("--device", args.device, "Name of the device for the report (default: CPU)");
    app.add_option("--out", args.out, "Write the results to this JSON file");
    CLI11_PARSE(app, argc, argv);

    // Check every argument before the slow work (reading images, loading models).
    std::vector<std::pair<std::string, fs::path>> pairs;
    for (const std::string& run : args.runs) {
      const auto eq = run.find('=');
      if (eq == std::string::npos || eq == 0 || eq + 1 == run.size()) {
        throw std::invalid_argument("--run expects backend=model.onnx, got '" + run + "'");
      }
      pairs.emplace_back(run.substr(0, eq), fs::u8path(run.substr(eq + 1)));
    }

    std::vector<cv::Mat> images;
    for (const fs::path& path : args.images) {
      images.push_back(ei::app::read_image(path));
    }

    std::vector<Config> configs;
    for (const auto& [backend, model] : pairs) {
      Config c;
      c.backend = backend;
      c.model = model;
      spdlog::info("loading {} with {}", c.model.u8string(), c.backend);
      c.pipeline.emplace(ei::Detector(ei::make_backend(c.backend, c.model, args.backend_options)),
                         ei::PipelineOptions{4, args.pipeline_batch});
      c.model_ms.resize(args.batches.size());
      c.model_round_p50.resize(args.batches.size());
      configs.push_back(std::move(c));
    }

    // Model inputs: the test images, letterboxed once.
    std::vector<std::vector<float>> inputs;
    const ei::Detector& any = configs.front().pipeline->detector();
    for (const cv::Mat& image : images) {
      std::vector<float> input(any.backend().shape().input_size());
      (void)any.preprocess(image, input.data());
      inputs.push_back(std::move(input));
    }

    for (int round = 1; round <= args.rounds; ++round) {
      for (Config& c : configs) {
        spdlog::info("round {}/{}: {} {}", round, args.rounds, c.backend, c.model.u8string());
        for (std::size_t b = 0; b < args.batches.size(); ++b) {
          measure_model(c, inputs, args, b);
        }
        measure_end_to_end(c, images, args);
      }
    }

    const json result = report(configs, args);
    print_summary(result);
    if (!args.out.empty()) {
      if (args.out.has_parent_path()) {
        fs::create_directories(args.out.parent_path());
      }
      std::ofstream file(args.out, std::ios::binary);
      file << result.dump(2) << '\n';
      file.close();
      if (!file) {
        throw std::runtime_error("cannot write " + args.out.u8string());
      }
      spdlog::info("saved {}", args.out.u8string());
    }
    return 0;
  } catch (const std::exception& e) {
    spdlog::error("{}", e.what());
    return 1;
  }
}
