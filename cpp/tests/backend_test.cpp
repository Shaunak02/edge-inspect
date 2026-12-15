// The same tests for every backend in this build: a generated weightless model (runs everywhere,
// including CI) and the real model compared with the Python results (needs EDGE_MODEL_PATH).
#include "edge_inspect/backend_factory.hpp"
#include "edge_inspect/letterbox.hpp"
#include "edge_inspect/postprocess.hpp"

#include <gtest/gtest.h>

#include "golden.hpp"
#include "toy_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge_inspect {
namespace {

namespace fs = std::filesystem;

// ---- Generated model -----------------------------------------------------------------------

class BackendToy : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    // One file per test: ctest may run tests in parallel.
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string name = std::string("edge_inspect_") + test->name() + ".onnx";
    std::replace(name.begin(), name.end(), '/', '_');  // the name is "Test/backend"
    path_ = fs::temp_directory_path() / name;
  }
  void TearDown() override {
    std::error_code ignored;
    fs::remove(path_, ignored);
  }

  fs::path path_;
};

TEST_P(BackendToy, ReportsNameAndShape) {
  test::write_toy_model(path_);
  const std::unique_ptr<IBackend> backend = make_backend(GetParam(), path_);
  EXPECT_EQ(backend->name(), GetParam() + "-cpu");
  const ModelShape& s = backend->shape();
  EXPECT_EQ(s.input_channels, 3);
  EXPECT_EQ(s.input_height, 4);
  EXPECT_EQ(s.input_width, 4);
  EXPECT_EQ(s.output_channels, 6);
  EXPECT_EQ(s.anchors, 8);
  EXPECT_EQ(s.input_size(), 48U);
  EXPECT_EQ(s.output_size(), 48U);
}

TEST_P(BackendToy, RunsDifferentBatchSizesIntoReusedBuffer) {
  test::write_toy_model(path_);
  const auto backend = make_backend(GetParam(), path_, BackendOptions{1});
  std::vector<float> output;
  for (const int batch : {1, 3, 2}) {
    std::vector<float> input(static_cast<std::size_t>(batch) * 48);
    std::iota(input.begin(), input.end(), static_cast<float>(batch));
    backend->infer(input.data(), batch, output);
    EXPECT_EQ(output, input) << "batch " << batch;  // the model only reshapes
  }
}

TEST_P(BackendToy, FixedBatchModelRejectsOtherBatchSizes) {
  test::write_toy_model(path_, {{2, 3, 4, 4}, {2, 6, 8}});
  const auto backend = make_backend(GetParam(), path_);
  const std::vector<float> input(3 * 48, 1.0F);
  std::vector<float> output;
  backend->infer(input.data(), 2, output);
  EXPECT_EQ(output.size(), 96U);
  EXPECT_THROW(backend->infer(input.data(), 3, output), std::invalid_argument);
}

TEST_P(BackendToy, RejectsInvalidArguments) {
  test::write_toy_model(path_);
  EXPECT_THROW((void)make_backend(GetParam(), path_, BackendOptions{-1}), std::invalid_argument);
  const auto backend = make_backend(GetParam(), path_);
  const std::vector<float> input(48);
  std::vector<float> output;
  EXPECT_THROW(backend->infer(nullptr, 1, output), std::invalid_argument);
  EXPECT_THROW(backend->infer(input.data(), 0, output), std::invalid_argument);
}

// The error message of a failed load; empty if the model was accepted.
std::string load_error(const std::string& backend, const fs::path& path) {
  try {
    (void)make_backend(backend, path);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

void expect_contains(const std::string& text, const std::string& part) {
  EXPECT_NE(text.find(part), std::string::npos) << "'" << part << "' not in '" << text << "'";
}

TEST_P(BackendToy, RejectsModelsWithAnotherSignature) {
  test::write_toy_model(path_, {{-1, 3, 4, 4}, {-1, 6, 8}, test::ToyModel::kDouble});
  expect_contains(load_error(GetParam(), path_), "input 'x' is not float32");
  test::write_toy_model(path_, {{-1, 3, 16}, {-1, 6, 8}});
  expect_contains(load_error(GetParam(), path_), "input 'x' has 3 dimensions, expected 4");
  test::write_toy_model(path_, {{-1, 3, 4, 4}, {-1, 48}});
  expect_contains(load_error(GetParam(), path_), "output 'y' has 2 dimensions, expected 3");
  test::write_toy_model(path_, {{-1, 3, -1, 4}, {-1, 6, 8}});
  expect_contains(load_error(GetParam(), path_), "input 'x': dimension 2 is not fixed");
}

TEST_P(BackendToy, MissingOrCorruptFileNamesThePath) {
  const std::string file = path_.filename().string();
  expect_contains(load_error(GetParam(), path_), "not found");
  expect_contains(load_error(GetParam(), path_), file);
  std::ofstream(path_) << "not a model";
  expect_contains(load_error(GetParam(), path_), "cannot load");
  expect_contains(load_error(GetParam(), path_), file);
}

// ---- Real model ----------------------------------------------------------------------------

// Tolerances for the real model. The golden outputs come from the same ONNX Runtime version, but
// its kernels depend on the CPU's instruction set, so other machines may differ slightly.
constexpr float kRawTol = 1e-3F;  // tests/golden/README.md
constexpr float kBoxTol = 1e-2F;  // pixels
constexpr float kScoreTol = 1e-4F;

class BackendModel : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    const auto model = test::model_path_from_env();
    if (!model) {
      GTEST_SKIP() << "EDGE_MODEL_PATH not set";
    }
    backend_ = make_backend(GetParam(), *model);
    for (const auto& c : test::load_manifest().detections) {
      if (c.image) {
        cases_.push_back(c);
      }
    }
    ASSERT_FALSE(cases_.empty());
  }

  std::unique_ptr<IBackend> backend_;
  std::vector<test::GoldenDetectionCase> cases_;  // those with an image in the repository
};

TEST_P(BackendModel, ShapeMatchesIoContract) {
  const ModelShape& s = backend_->shape();
  EXPECT_EQ(s.input_channels, 3);
  EXPECT_EQ(s.input_height, kInputSize);
  EXPECT_EQ(s.input_width, kInputSize);
  EXPECT_EQ(s.output_channels, 10);
  EXPECT_EQ(s.anchors, 1701);
}

TEST_P(BackendModel, ImageToDetectionsMatchesPython) {
  const ModelShape& s = backend_->shape();
  std::vector<float> input(s.input_size());
  std::vector<float> output;
  for (const auto& c : cases_) {
    SCOPED_TRACE(c.name);
    LetterboxInfo info;
    to_input(letterbox(test::read_png(*c.image), info), input.data());
    backend_->infer(input.data(), 1, output);

    const std::vector<float> raw = test::read_raw_f32(c.raw, c.raw_shape);
    ASSERT_EQ(output.size(), raw.size());
    float max_diff = 0.0F;
    for (std::size_t i = 0; i < raw.size(); ++i) {
      ASSERT_TRUE(std::isfinite(output[i]));
      max_diff = std::max(max_diff, std::abs(output[i] - raw[i]));
    }
    EXPECT_LE(max_diff, kRawTol);
    RecordProperty("max_raw_diff_" + c.name, std::to_string(max_diff));

    std::vector<Detection> dets = nms(decode(output.data(), s.output_channels, s.anchors));
    unletterbox(dets, info);
    ASSERT_TRUE(c.predict.original_space.has_value());
    const auto& expected = *c.predict.original_space;
    ASSERT_EQ(dets.size(), expected.size());
    for (std::size_t i = 0; i < dets.size(); ++i) {
      EXPECT_EQ(dets[i].class_id, expected[i].class_id) << "detection " << i;
      EXPECT_NEAR(dets[i].score, expected[i].score, kScoreTol) << "detection " << i;
      for (std::size_t k = 0; k < 4; ++k) {
        EXPECT_NEAR(dets[i].box[k], expected[i].box[k], kBoxTol) << "detection " << i;
      }
    }
  }
}

TEST_P(BackendModel, BatchGivesTheSameResultAsSingleImages) {
  const ModelShape& s = backend_->shape();
  const std::size_t n = cases_.size();
  std::vector<float> batch_input(n * s.input_size());
  std::vector<float> singles;
  std::vector<float> output;
  for (std::size_t i = 0; i < n; ++i) {
    LetterboxInfo info;
    float* image_input = batch_input.data() + i * s.input_size();
    to_input(letterbox(test::read_png(*cases_[i].image), info), image_input);
    backend_->infer(image_input, 1, output);
    singles.insert(singles.end(), output.begin(), output.end());
  }
  backend_->infer(batch_input.data(), static_cast<int>(n), output);
  ASSERT_EQ(output.size(), singles.size());
  float max_diff = 0.0F;
  for (std::size_t i = 0; i < output.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(output[i] - singles[i]));
  }
  EXPECT_LE(max_diff, kRawTol);
}

// ---- Instantiation and factory -------------------------------------------------------------

std::string param_name(const ::testing::TestParamInfo<std::string>& info) { return info.param; }

INSTANTIATE_TEST_SUITE_P(All, BackendToy, ::testing::ValuesIn(available_backends()), param_name);
INSTANTIATE_TEST_SUITE_P(All, BackendModel, ::testing::ValuesIn(available_backends()), param_name);
// A build without any backend is allowed; then there is nothing to instantiate.
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(BackendToy);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(BackendModel);

TEST(BackendFactory, ListsExactlyTheBackendsOfThisBuild) {
  std::vector<std::string> expected;
#ifdef EDGE_WITH_ORT
  expected.emplace_back("onnxruntime");
#endif
#ifdef EDGE_WITH_OPENVINO
  expected.emplace_back("openvino");
#endif
  EXPECT_EQ(available_backends(), expected);
}

TEST(BackendFactory, RejectsUnknownBackend) {
  EXPECT_THROW((void)make_backend("no-such-backend", "model.onnx"), std::invalid_argument);
}

}  // namespace
}  // namespace edge_inspect
