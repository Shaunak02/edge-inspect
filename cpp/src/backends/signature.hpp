// Model checks shared by all backends, so every runtime accepts and rejects the same models.
#pragma once

#include "edge_inspect/backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace edge_inspect::detail {

inline constexpr std::int64_t kDynamic = -1;  // a dimension without a fixed size

struct TensorInfo {
  std::string name;
  bool is_float32 = false;
  std::vector<std::int64_t> dims;
};

struct Signature {
  ModelShape shape;
  std::int64_t fixed_batch = kDynamic;  // the only batch size the model accepts, or kDynamic
};

// Checks input [N, C, H, W] and output [N, K, A]. Throws std::runtime_error if they differ.
[[nodiscard]] Signature check_signature(const TensorInfo& input, const TensorInfo& output);

// Checks the arguments of IBackend::infer. Throws std::invalid_argument.
void check_infer_arguments(const Signature& signature, const float* input, int batch);

}  // namespace edge_inspect::detail
