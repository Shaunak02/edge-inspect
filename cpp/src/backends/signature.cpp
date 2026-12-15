#include "signature.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace edge_inspect::detail {
namespace {

// float32, the expected number of dimensions, every size fixed except the batch.
void check_tensor(const TensorInfo& tensor, const std::string& kind, std::size_t rank) {
  const std::string what = kind + " '" + tensor.name + "'";
  if (!tensor.is_float32) {
    throw std::runtime_error(what + " is not float32");
  }
  if (tensor.dims.size() != rank) {
    throw std::runtime_error(what + " has " + std::to_string(tensor.dims.size()) +
                             " dimensions, expected " + std::to_string(rank));
  }
  for (std::size_t i = 1; i < rank; ++i) {
    if (tensor.dims[i] <= 0 || tensor.dims[i] > std::numeric_limits<int>::max()) {
      throw std::runtime_error(what + ": dimension " + std::to_string(i) + " is not fixed");
    }
  }
}

}  // namespace

Signature check_signature(const TensorInfo& input, const TensorInfo& output) {
  check_tensor(input, "input", 4);
  check_tensor(output, "output", 3);
  Signature s;
  s.fixed_batch = input.dims[0];
  s.shape.input_channels = static_cast<int>(input.dims[1]);
  s.shape.input_height = static_cast<int>(input.dims[2]);
  s.shape.input_width = static_cast<int>(input.dims[3]);
  s.shape.output_channels = static_cast<int>(output.dims[1]);
  s.shape.anchors = static_cast<int>(output.dims[2]);
  return s;
}

void check_infer_arguments(const Signature& signature, const float* input, int batch) {
  if (input == nullptr || batch <= 0) {
    throw std::invalid_argument("infer: input is null or batch is not positive");
  }
  if (signature.fixed_batch != kDynamic && batch != signature.fixed_batch) {
    throw std::invalid_argument("infer: the model has a fixed batch size of " +
                                std::to_string(signature.fixed_batch) + ", got " +
                                std::to_string(batch));
  }
}

}  // namespace edge_inspect::detail
