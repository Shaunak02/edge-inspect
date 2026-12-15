// ONNX Runtime backend (CPU, or NVIDIA GPU through the CUDA execution provider).
#include <onnxruntime_cxx_api.h>

#include "backends.hpp"
#include "signature.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace edge_inspect::detail {
namespace {

// Same settings as the Python runner (python/edge_inspect/runners.py), so latency is comparable.
Ort::SessionOptions make_session_options(const BackendOptions& options, bool cuda) {
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  if (options.threads > 0) {
    so.SetIntraOpNumThreads(options.threads);
    so.SetInterOpNumThreads(1);
  }
  if (cuda) {
    // Throws if the GPU or a CUDA library is missing. GPU 0, other settings at their defaults.
    so.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
  }
  return so;
}

TensorInfo tensor_info(const std::string& name, const Ort::TypeInfo& type) {
  TensorInfo t;
  t.name = name;
  if (type.GetONNXType() == ONNX_TYPE_TENSOR) {
    const auto info = type.GetTensorTypeAndShapeInfo();
    t.is_float32 = info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    t.dims = info.GetShape();  // -1 for dynamic dimensions
  }
  return t;
}

class OrtBackend final : public IBackend {
 public:
  OrtBackend(const std::filesystem::path& model, const BackendOptions& options, bool cuda)
      : cuda_(cuda),
        env_(ORT_LOGGING_LEVEL_WARNING, "edge_inspect"),
        // path::c_str() is wchar_t on Windows and char on Linux, exactly what ORT expects.
        session_(env_, model.c_str(), make_session_options(options, cuda)),
        memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
      throw std::runtime_error("expected exactly one input and one output");
    }
    const Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

    signature_ = check_signature(tensor_info(input_name_, session_.GetInputTypeInfo(0)),
                                 tensor_info(output_name_, session_.GetOutputTypeInfo(0)));
  }

  [[nodiscard]] std::string_view name() const noexcept override {
    return cuda_ ? "onnxruntime-cuda" : "onnxruntime-cpu";
  }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return signature_.shape; }

  void infer(const float* input, int batch, std::vector<float>& output) override {
    check_infer_arguments(signature_, input, batch);
    const ModelShape& s = signature_.shape;
    const auto n = static_cast<std::size_t>(batch);
    output.resize(n * s.output_size());

    const std::array<std::int64_t, 4> in_dims{batch, s.input_channels, s.input_height,
                                              s.input_width};
    const std::array<std::int64_t, 3> out_dims{batch, s.output_channels, s.anchors};
    try {
      // Both tensors only wrap existing memory: ORT reads our input and writes straight into
      // output, without a copy (with CUDA it copies to and from the GPU itself). The API takes a
      // non-const pointer for inputs too, but ORT does not modify them, so the const_cast is safe.
      const Ort::Value in = Ort::Value::CreateTensor<float>(
          memory_, const_cast<float*>(input),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
          n * s.input_size(), in_dims.data(), in_dims.size());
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
  bool cuda_;
  // Order matters: members are destroyed in reverse order, and the session must go before env_.
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_;
  std::string input_name_;
  std::string output_name_;
  Signature signature_;
};

}  // namespace

std::unique_ptr<IBackend> make_ort_backend(const std::filesystem::path& model,
                                           const BackendOptions& options) {
  return std::make_unique<OrtBackend>(model, options, false);
}

std::unique_ptr<IBackend> make_ort_cuda_backend(const std::filesystem::path& model,
                                                const BackendOptions& options) {
  return std::make_unique<OrtBackend>(model, options, true);
}

}  // namespace edge_inspect::detail
