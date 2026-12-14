// Letterbox preprocessing: image (BGR or gray, any size) -> 288 x 288 model input.
#pragma once

namespace edge_inspect {

// TODO(M3b, owner): letterbox geometry and preprocessing, as specified in docs/model_io.md,
// section 2 (reference: python/edge_inspect/reference.py letterbox_info, letterbox, preprocess,
// to_input):
//   - geometry for an h x w image: resize target (round half to even), padding split, 16 px border
//   - resize (INTER_LINEAR) and pad with 114 to 288 x 288, grayscale -> 3 channels
//   - BGR -> RGB, HWC -> CHW, / 255 -> float32 NCHW tensor
// Tests: tests/golden/ letterbox cases (canvas and geometry must match exactly).

}  // namespace edge_inspect
