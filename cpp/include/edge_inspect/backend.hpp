// Inference backend interface (ONNX Runtime now; OpenVINO and TensorRT in M4).
#pragma once

namespace edge_inspect {

// TODO(M3c, owner): IBackend, the interface every inference backend implements:
//   - takes a float32 NCHW batch [N, 3, 288, 288] and returns the raw output [N, 10, 1701]
//   - reports its input/output shapes so the engine can check them against docs/model_io.md
//   - RAII ownership of the runtime session; errors as exceptions at the API boundary
// The ONNX Runtime implementation goes to cpp/src/backends/ (built only with EDGE_WITH_ORT).

}  // namespace edge_inspect
