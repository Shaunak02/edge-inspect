#include "edge_inspect/ort_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace edge_inspect {
namespace {

constexpr std::int64_t kDynamic = -1;  // how ONNX Runtime reports a dimension without fixed size

// Same settings as the Python runner (python/edge_inspect/runners.py), so latency is comparable.
Ort::SessionOptions make_session_options(const OrtOptions& options) {
  if (options.threads < 0) {
    throw std::invalid_argument("ONNX Runtime backend: threads must be >= 0");
  }
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  if (options.threads > 0) {
    so.SetIntraOpNumThreads(options.threads);
    so.SetInterOpNumThreads(1);
  }
  return so;
}

// Dimensions of a tensor, checked: float32, the expected rank, every size fixed except the batch.
std::vector<std::int64_t> checked_dims(const Ort::TypeInfo& type, std::size_t rank,
                                       const std::string& what) {
  if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
    throw std::runtime_error(what + " is not a tensor");
  }
  const auto info = type.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::runtime_error(what + " is not float32");
  }
  std::vector<std::int64_t> dims = info.GetShape();
  if (dims.size() != rank) {
    throw std::runtime_error(what + " has " + std::to_string(dims.size()) +
                             " dimensions, expected " + std::to_string(rank));
  }
  for (std::size_t i = 1; i < dims.size(); ++i) {
    if (dims[i] <= 0 || dims[i] > std::numeric_limits<int>::max()) {
      throw std::runtime_error(what + ": dimension " + std::to_string(i) + " is not fixed");
    }
  }
  return dims;
}

class OrtBackend final : public IBackend {
 public:
  OrtBackend(const std::filesystem::path& model, const OrtOptions& options)
      : env_(ORT_LOGGING_LEVEL_WARNING, "edge_inspect"),
        // path::c_str() is wchar_t on Windows and char on Linux, exactly what ORT expects.
        session_(env_, model.c_str(), make_session_options(options)),
        memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
      throw std::runtime_error("expected exactly one input and one output");
    }
    const Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

    const auto in = checked_dims(session_.GetInputTypeInfo(0), 4, "input '" + input_name_ + "'");
    const auto out =
        checked_dims(session_.GetOutputTypeInfo(0), 3, "output '" + output_name_ + "'");
    fixed_batch_ = in[0];
    shape_.input_channels = static_cast<int>(in[1]);
    shape_.input_height = static_cast<int>(in[2]);
    shape_.input_width = static_cast<int>(in[3]);
    shape_.output_channels = static_cast<int>(out[1]);
    shape_.anchors = static_cast<int>(out[2]);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "onnxruntime-cpu"; }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return shape_; }

  void infer(const float* input, int batch, std::vector<float>& output) override {
    if (input == nullptr || batch <= 0) {
      throw std::invalid_argument("infer: input is null or batch is not positive");
    }
    if (fixed_batch_ != kDynamic && batch != fixed_batch_) {
      throw std::invalid_argument("infer: the model has a fixed batch size of " +
                                  std::to_string(fixed_batch_) + ", got " + std::to_string(batch));
    }
    const auto n = static_cast<std::size_t>(batch);
    output.resize(n * shape_.output_size());

    const std::array<std::int64_t, 4> in_dims{batch, shape_.input_channels, shape_.input_height,
                                              shape_.input_width};
    const std::array<std::int64_t, 3> out_dims{batch, shape_.output_channels, shape_.anchors};
    try {
      // Both tensors only wrap existing memory: ORT reads our input and writes straight into
      // output, without a copy. The API takes a non-const pointer for inputs too, but ORT does
      // not modify them, so the const_cast is safe.
      const Ort::Value in = Ort::Value::CreateTensor<float>(
          memory_, const_cast<float*>(input),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
          n * shape_.input_size(), in_dims.data(), in_dims.size());
      Ort::Value out = Ort::Value::CreateTensor<float>(memory_, output.data(), output.size(),
                                                       out_dims.data(), out_dims.size());
      const char* in_name = input_name_.c_str();
      const char* out_name = output_name_.c_str();
      session_.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, &out, 1);
    } catch (const Ort::Exception& e) {
      throw std::runtime_error(std::string("ONNX Runtime inference failed: ") + e.what());
    }
  }

 private:
  // Order matters: members are destroyed in reverse order, and the session must go before env_.
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_;
  std::string input_name_;
  std::string output_name_;
  std::int64_t fixed_batch_ = kDynamic;
  ModelShape shape_;
};

}  // namespace

std::unique_ptr<IBackend> make_ort_backend(const std::filesystem::path& model,
                                           const OrtOptions& options) {
  if (!std::filesystem::is_regular_file(model)) {
    throw std::runtime_error("model file not found: " + model.u8string());
  }
  try {
    return std::make_unique<OrtBackend>(model, options);
  } catch (const std::invalid_argument&) {
    throw;  // bad options: the caller's mistake, not a problem with the file
  } catch (const std::exception& e) {
    // Ort::Exception or a failed signature check: add which file it was.
    throw std::runtime_error("cannot load " + model.u8string() + ": " + e.what());
  }
}

}  // namespace edge_inspect
