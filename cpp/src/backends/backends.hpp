// Constructors of the individual backends, called only by backend_factory.cpp. Each is defined
// only if its build option is on. They may throw the runtime's own exceptions; the factory
// converts them.
#pragma once

#include "edge_inspect/backend_factory.hpp"

namespace edge_inspect::detail {

[[nodiscard]] std::unique_ptr<IBackend> make_ort_backend(const std::filesystem::path& model,
                                                         const BackendOptions& options);
[[nodiscard]] std::unique_ptr<IBackend> make_ort_cuda_backend(const std::filesystem::path& model,
                                                              const BackendOptions& options);
[[nodiscard]] std::unique_ptr<IBackend> make_tensorrt_backend(const std::filesystem::path& model,
                                                              const BackendOptions& options);
[[nodiscard]] std::unique_ptr<IBackend> make_openvino_backend(const std::filesystem::path& model,
                                                              const BackendOptions& options);

}  // namespace edge_inspect::detail
