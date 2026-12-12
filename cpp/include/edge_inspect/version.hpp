#pragma once

#include <string_view>

namespace edge_inspect {

// Library version as "MAJOR.MINOR.PATCH", taken from project() in CMakeLists.txt.
[[nodiscard]] std::string_view version() noexcept;

}  // namespace edge_inspect
