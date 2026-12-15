// ONNX Runtime backend (CPU). Available only when built with EDGE_WITH_ORT=ON.
//
// Only a factory function is public, so users of the library do not need ONNX Runtime's headers.
#pragma once

#include "edge_inspect/backend.hpp"

#include <filesystem>
#include <memory>

namespace edge_inspect {

struct OrtOptions {
  int threads = 0;  // threads used inside one operator; 0: ONNX Runtime's default (physical cores)
};

// Loads an .onnx model with one float32 input [N, C, H, W] and one float32 output
// [N, 4 + classes, anchors]. N may be dynamic or fixed; all other sizes must be fixed.
// Throws std::invalid_argument for bad options and std::runtime_error if the file is missing,
// cannot be loaded or has a different signature.
[[nodiscard]] std::unique_ptr<IBackend> make_ort_backend(const std::filesystem::path& model,
                                                         const OrtOptions& options = {});

}  // namespace edge_inspect
