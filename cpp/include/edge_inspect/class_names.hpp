// Names of the NEU-DET defect classes, in the model's output order (docs/model_io.md, section 1).
#pragma once

#include <array>
#include <string_view>

namespace edge_inspect {

inline constexpr std::array<std::string_view, 6> kClassNames{
    "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"};

}  // namespace edge_inspect
