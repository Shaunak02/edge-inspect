// Creates a backend by name. Which ones exist depends on the build options:
//   "onnxruntime"       CPU         EDGE_WITH_ORT
//   "openvino"          CPU         EDGE_WITH_OPENVINO
//   "onnxruntime-cuda"  NVIDIA GPU  EDGE_WITH_ORT and EDGE_ORT_CUDA
//   "tensorrt"          NVIDIA GPU  EDGE_WITH_TENSORRT
// Users of the library need no headers of the runtimes themselves.
#pragma once

#include "edge_inspect/backend.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace edge_inspect {

struct BackendOptions {
  int threads = 0;  // CPU threads for one inference; 0: the runtime's default
  // TensorRT only: folder for compiled engines, so they are built once; empty: no cache.
  std::filesystem::path engine_cache_dir;
};

// Names accepted by make_backend in this build. Creating a GPU backend fails without a GPU.
[[nodiscard]] std::vector<std::string> available_backends();

// Loads an .onnx model with one float32 input [N, C, H, W] and one float32 output
// [N, 4 + classes, anchors]. N may be dynamic or fixed; all other sizes must be fixed.
// Throws std::invalid_argument for an unknown backend or bad options and std::runtime_error if
// the file is missing, cannot be loaded or has a different signature.
[[nodiscard]] std::unique_ptr<IBackend> make_backend(std::string_view name,
                                                     const std::filesystem::path& model,
                                                     const BackendOptions& options = {});

}  // namespace edge_inspect
