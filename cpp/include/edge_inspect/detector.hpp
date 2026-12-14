// Detector: the public API that runs the whole pipeline on an image.
#pragma once

namespace edge_inspect {

// TODO(M3d, owner): Detector, combining letterbox.hpp, backend.hpp and postprocess.hpp:
//   - constructed from a model path and thresholds (defaults: conf 0.25, IoU 0.5, max_det 1000,
//     docs/model_io.md section 7)
//   - detect(image) -> detections in original-image pixels
// Tests: tests/golden/ synthetic end-to-end cases (need EDGE_MODEL_PATH).

}  // namespace edge_inspect
