#include "edge_inspect/backend_factory.hpp"

#include "backends.hpp"
#include <stdexcept>

namespace edge_inspect {
namespace {

struct Entry {
  std::string_view name;
  std::unique_ptr<IBackend> (*make)(const std::filesystem::path&, const BackendOptions&);
};

// The backends compiled into this build; the first one is the program's default.
const std::vector<Entry>& registry() {
  static const std::vector<Entry> entries{
#ifdef EDGE_WITH_ORT
      {"onnxruntime", detail::make_ort_backend},
#endif
#ifdef EDGE_WITH_OPENVINO
      {"openvino", detail::make_openvino_backend},
#endif
#ifdef EDGE_ORT_CUDA
      {"onnxruntime-cuda", detail::make_ort_cuda_backend},
#endif
#ifdef EDGE_WITH_TENSORRT
      {"tensorrt", detail::make_tensorrt_backend},
#endif
  };
  return entries;
}

}  // namespace

std::vector<std::string> available_backends() {
  std::vector<std::string> names;
  for (const Entry& e : registry()) {
    names.emplace_back(e.name);
  }
  return names;
}

std::unique_ptr<IBackend> make_backend(std::string_view name, const std::filesystem::path& model,
                                       const BackendOptions& options) {
  const Entry* entry = nullptr;
  std::string known;
  for (const Entry& e : registry()) {
    if (e.name == name) {
      entry = &e;
    }
    known += " " + std::string(e.name);
  }
  if (entry == nullptr) {
    throw std::invalid_argument("backend '" + std::string(name) +
                                "' is not in this build; available:" + known);
  }
  if (options.threads < 0) {
    throw std::invalid_argument("threads must be >= 0");
  }
  if (!std::filesystem::is_regular_file(model)) {
    throw std::runtime_error("model file not found: " + model.u8string());
  }
  try {
    return entry->make(model, options);
  } catch (const std::exception& e) {  // the runtime's own exception or a failed signature check
    throw std::runtime_error("cannot load " + model.u8string() + ": " + e.what());
  }
}

}  // namespace edge_inspect
