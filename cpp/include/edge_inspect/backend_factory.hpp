// Creates a backend by name. Which ones exist depends on the build options (EDGE_WITH_ORT,
// EDGE_WITH_OPENVINO). Users of the library need no headers of the runtimes themselves.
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
};

// Names accepted by make_backend in this build, e.g. {"onnxruntime", "openvino"}.
[[nodiscard]] std::vector<std::string> available_backends();

// Loads an .onnx model with one float32 input [N, C, H, W] and one float32 output
// [N, 4 + classes, anchors]. N may be dynamic or fixed; all other sizes must be fixed.
// Throws std::invalid_argument for an unknown backend or bad options and std::runtime_error if
// the file is missing, cannot be loaded or has a different signature.
[[nodiscard]] std::unique_ptr<IBackend> make_backend(std::string_view name,
                                                     const std::filesystem::path& model,
                                                     const BackendOptions& options = {});

}  // namespace edge_inspect
