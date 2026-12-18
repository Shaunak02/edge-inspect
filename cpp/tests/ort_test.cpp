// ONNX Runtime build smoke tests (compiled only with EDGE_WITH_ORT=ON).
#include <gtest/gtest.h>
#include <onnxruntime_cxx_api.h>

#include "golden.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace edge_inspect::test {
namespace {

// The engine must run the same ONNX Runtime release as the Python parity runs
// (benchmarks/results/parity_onnx.json). This also catches the older onnxruntime.dll that
// Windows ships in System32 being loaded instead of ours.
TEST(OnnxRuntime, RuntimeVersionIsPinned) { EXPECT_EQ(Ort::GetVersionString(), "1.32.0"); }

TEST(OnnxRuntime, CpuProviderIsAvailable) {
  const std::vector<std::string> providers = Ort::GetAvailableProviders();
  EXPECT_NE(std::find(providers.begin(), providers.end(), "CPUExecutionProvider"), providers.end());
}

// Needs the exported model (never committed): set EDGE_MODEL_PATH=<repo>/models/yolo11n.onnx.
TEST(OnnxRuntime, ModelMatchesIoContract) {
  const auto model = model_path_from_env();
  if (!model) {
    GTEST_SKIP() << "EDGE_MODEL_PATH not set";
  }
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "edge_inspect_tests");
  Ort::SessionOptions options;
  // path::c_str() is wchar_t on Windows and char on Linux, matching ORTCHAR_T.
  Ort::Session session(env, model->c_str(), options);
  Ort::AllocatorWithDefaultOptions allocator;

  ASSERT_EQ(session.GetInputCount(), 1U);
  ASSERT_EQ(session.GetOutputCount(), 1U);
  EXPECT_EQ(std::string(session.GetInputNameAllocated(0, allocator).get()), "images");
  EXPECT_EQ(std::string(session.GetOutputNameAllocated(0, allocator).get()), "output0");

  // The TypeInfo objects must outlive the views below: GetTensorTypeAndShapeInfo() does not copy,
  // and reading it from a temporary reads freed memory (it failed this way on Linux).
  const Ort::TypeInfo input_type = session.GetInputTypeInfo(0);
  const Ort::TypeInfo output_type = session.GetOutputTypeInfo(0);
  const auto input = input_type.GetTensorTypeAndShapeInfo();
  const auto output = output_type.GetTensorTypeAndShapeInfo();
  EXPECT_EQ(input.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  EXPECT_EQ(output.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  // -1: the dynamic batch dimension (docs/model_io.md, section 1).
  EXPECT_EQ(input.GetShape(), (std::vector<std::int64_t>{-1, 3, 288, 288}));
  EXPECT_EQ(output.GetShape(), (std::vector<std::int64_t>{-1, 10, 1701}));
}

}  // namespace
}  // namespace edge_inspect::test
