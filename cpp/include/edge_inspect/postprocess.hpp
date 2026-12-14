// Postprocessing: raw model output -> detections in original-image pixels.
#pragma once

namespace edge_inspect {

// TODO(M3b, owner): as specified in docs/model_io.md, sections 3-6 (reference:
// python/edge_inspect/reference.py decode, box_iou, nms, unletterbox):
//   - decode: [4 + nc, anchors] channel-major output -> candidates with score > conf (strict)
//   - nms: greedy, class-aware, IoU > threshold suppresses, max_det, descending score order
//   - unletterbox: subtract padding, divide by per-axis gain, clip to the original image
// Tests: tests/golden/ detection cases (predict and val thresholds).

}  // namespace edge_inspect
