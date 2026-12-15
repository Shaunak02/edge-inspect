// Inference backend interface (implementations: see backend_factory.hpp).
//
// A backend only runs the network: float tensor in, float tensor out. Everything around it
// (letterbox.hpp, postprocess.hpp) is shared, so all backends are compared on equal terms.
#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace edge_inspect {

// Tensor sizes of a loaded model for one image, i.e. without the batch dimension.
// For yolo11n.onnx: input 3 x 288 x 288, output 10 x 1701 (docs/model_io.md, section 1).
struct ModelShape {
  int input_channels = 0;
  int input_height = 0;
  int input_width = 0;
  int output_channels = 0;  // 4 box values + number of classes
  int anchors = 0;

  // Number of floats per image.
  [[nodiscard]] std::size_t input_size() const noexcept {
    return static_cast<std::size_t>(input_channels) * static_cast<std::size_t>(input_height) *
           static_cast<std::size_t>(input_width);
  }
  [[nodiscard]] std::size_t output_size() const noexcept {
    return static_cast<std::size_t>(output_channels) * static_cast<std::size_t>(anchors);
  }
};

class IBackend {
 public:
  // Virtual: deleting a backend through an IBackend pointer must run the derived destructor,
  // which releases the runtime's session.
  virtual ~IBackend() = default;

  // A backend owns a runtime session, so it cannot be copied. Pass it as std::unique_ptr<IBackend>.
  IBackend(const IBackend&) = delete;
  IBackend& operator=(const IBackend&) = delete;
  IBackend(IBackend&&) = delete;
  IBackend& operator=(IBackend&&) = delete;

  // Short identifier for logs and benchmark tables, e.g. "onnxruntime-cpu".
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;

  [[nodiscard]] virtual const ModelShape& shape() const noexcept = 0;

  // Runs the network on a batch.
  // input:  batch * shape().input_size() floats, NCHW (written by to_input, one image after
  // another). output: resized to batch * shape().output_size() floats; image n starts at n *
  // output_size().
  //         Reuse the same vector between calls to avoid reallocating it.
  // Throws std::invalid_argument for bad arguments and std::runtime_error if inference fails.
  // The first call with a new batch size can be slow (some runtimes compile for each size).
  // Do not call it from several threads at once: not every runtime allows that.
  virtual void infer(const float* input, int batch, std::vector<float>& output) = 0;

 protected:
  IBackend() = default;  // only derived classes construct it
};

}  // namespace edge_inspect
