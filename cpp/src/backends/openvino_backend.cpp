// OpenVINO backend (CPU).
#include <openvino/openvino.hpp>

#include "backends.hpp"
#include "signature.hpp"
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>

namespace edge_inspect::detail {
namespace {

template <typename Port>  // an input or output of the model
TensorInfo tensor_info(const Port& port) {
  TensorInfo t;
  t.name = port.get_any_name();
  t.is_float32 = port.get_element_type() == ov::element::f32;
  const ov::PartialShape shape = port.get_partial_shape();
  if (shape.rank().is_static()) {
    for (const ov::Dimension& d : shape) {
      t.dims.push_back(d.is_static() ? d.get_length() : kDynamic);
    }
  }
  return t;
}

class OpenVinoBackend final : public IBackend {
 public:
  OpenVinoBackend(const std::filesystem::path& path, const BackendOptions& options) {
    model_ = core_.read_model(path);
    if (model_->inputs().size() != 1 || model_->outputs().size() != 1) {
      throw std::runtime_error("expected exactly one input and one output");
    }
    signature_ = check_signature(tensor_info(model_->input()), tensor_info(model_->output()));

    // LATENCY: use all threads for one request at a time, as ONNX Runtime does.
    properties_.insert(ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    // Newer CPUs would silently use 16-bit floats (bf16); all backends must compute in float32.
    properties_.insert(ov::hint::inference_precision(ov::element::f32));
    if (options.threads > 0) {
      properties_.insert(ov::inference_num_threads(options.threads));
    }
    // Compile now, so that errors show up here and the first infer() is not slow.
    (void)request_for(signature_.fixed_batch == kDynamic ? 1 : signature_.fixed_batch);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "openvino-cpu"; }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return signature_.shape; }

  void infer(const float* input, int batch, std::vector<float>& output) override {
    check_infer_arguments(signature_, input, batch);
    const ModelShape& s = signature_.shape;
    const auto n = static_cast<std::size_t>(batch);
    output.resize(n * s.output_size());
    const auto dim = [](int v) { return static_cast<std::size_t>(v); };
    try {
      // The tensors only wrap existing memory, so nothing is copied on our side.
      const ov::Tensor in(
          ov::element::f32,
          ov::Shape{n, dim(s.input_channels), dim(s.input_height), dim(s.input_width)}, input);
      const ov::Tensor out(ov::element::f32, ov::Shape{n, dim(s.output_channels), dim(s.anchors)},
                           output.data());
      ov::InferRequest& request = request_for(batch);
      request.set_input_tensor(in);
      request.set_output_tensor(out);
      request.infer();
    } catch (const ov::Exception& e) {
      throw std::runtime_error(std::string("OpenVINO inference failed: ") + e.what());
    }
  }

 private:
  // The request for one batch size, compiled when that size is first used. A model compiled with
  // a dynamic batch is about 8 % slower at batch 1 (docs/decisions.md, M4a), and real programs use
  // only one or two sizes.
  ov::InferRequest& request_for(std::int64_t batch) {
    const auto found = requests_.find(batch);
    if (found != requests_.end()) {
      return found->second;
    }
    const ModelShape& s = signature_.shape;
    const std::shared_ptr<ov::Model> fixed = model_->clone();  // reshape changes the model itself
    fixed->reshape(ov::PartialShape{batch, s.input_channels, s.input_height, s.input_width});
    ov::InferRequest request =
        core_.compile_model(fixed, "CPU", properties_).create_infer_request();
    return requests_.emplace(batch, std::move(request)).first->second;
  }

  // Order matters: members are destroyed in reverse order, and the requests must go before core_.
  ov::Core core_;
  ov::AnyMap properties_;
  std::shared_ptr<ov::Model> model_;
  std::map<std::int64_t, ov::InferRequest> requests_;
  Signature signature_;
};

}  // namespace

std::unique_ptr<IBackend> make_openvino_backend(const std::filesystem::path& model,
                                                const BackendOptions& options) {
  return std::make_unique<OpenVinoBackend>(model, options);
}

}  // namespace edge_inspect::detail
