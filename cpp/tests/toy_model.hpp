// Writes a tiny .onnx file, so the backend is really tested in CI, where the trained model is not
// available (weights and exports are never committed). The model has no weights: a single Reshape
// node copies the input [N, C, H, W] to the output [N, K, A] (C * H * W == K * A).
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace edge_inspect::test {

struct ToyModel {
  // ONNX TensorProto data types.
  static constexpr int kFloat = 1;
  static constexpr int kDouble = 11;

  std::vector<std::int64_t> input{-1, 3, 4, 4};  // -1: dynamic
  std::vector<std::int64_t> output{-1, 6, 8};
  int data_type = kFloat;
};

void write_toy_model(const std::filesystem::path& path, const ToyModel& model = {});

}  // namespace edge_inspect::test
