#include "edge_inspect/version.hpp"

#ifndef EDGE_INSPECT_VERSION
#error "EDGE_INSPECT_VERSION must be defined by the build system"
#endif

namespace edge_inspect {

std::string_view version() noexcept { return EDGE_INSPECT_VERSION; }

}  // namespace edge_inspect
