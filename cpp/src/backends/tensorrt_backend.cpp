// TensorRT backend (NVIDIA GPU).
//
// TensorRT compiles a model into an "engine" for one GPU type. That takes from seconds to minutes,
// so engines can be cached on disk (BackendOptions::engine_cache_dir). The precision is that of the
// .onnx file: TensorRT 11 has no FP16 switch (docs/decisions.md, M4b).
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include "backends.hpp"
#include "signature.hpp"
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

namespace edge_inspect::detail {
namespace {

void check_cuda(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

// TensorRT reports problems through this callback, not through its return values. The error
// messages are kept and become part of the exception.
class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity != Severity::kERROR && severity != Severity::kINTERNAL_ERROR) {
      return;
    }
    try {
      errors_ += std::string("\n  ") + message;
    } catch (...) {  // out of memory: losing a message is better than terminating
    }
  }
  [[nodiscard]] std::string take_errors() { return std::exchange(errors_, {}); }

 private:
  std::string errors_;
};

// Takes ownership of an object created by TensorRT; its functions return null on failure.
template <typename T>
std::unique_ptr<T> own(T* object, const char* what, Logger& logger) {
  if (object == nullptr) {
    throw std::runtime_error(std::string("TensorRT: ") + what + " failed" + logger.take_errors());
  }
  return std::unique_ptr<T>(object);
}

// Memory on the GPU, freed automatically.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&data_, bytes), "cudaMalloc"); }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&&) = delete;
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;
  [[nodiscard]] void* get() const noexcept { return data_; }

 private:
  void* data_ = nullptr;
};

// A queue of GPU work, executed in order.
class Stream {
 public:
  Stream() { check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate"); }
  ~Stream() { cudaStreamDestroy(stream_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&&) = delete;
  Stream& operator=(Stream&&) = delete;
  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

std::vector<char> read_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot open " + path.u8string());
  }
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// FNV-1a: a small hash that tells different model files apart (not a security feature).
std::string hash_hex(const std::vector<char>& bytes) {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char c : bytes) {
    h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
  }
  char text[17] = {};
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
  return text;
}

std::string gpu_name() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    throw std::runtime_error("no usable NVIDIA GPU found");
  }
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  return properties.name;
}

TensorInfo tensor_info(const nvinfer1::ITensor& tensor) {
  TensorInfo t;
  t.name = tensor.getName();
  t.is_float32 = tensor.getType() == nvinfer1::DataType::kFLOAT;
  const nvinfer1::Dims dims = tensor.getDimensions();
  for (int i = 0; i < dims.nbDims; ++i) {
    t.dims.push_back(dims.d[i]);  // -1 for dynamic dimensions
  }
  return t;
}

// The network read from the .onnx file, with its batch size fixed. Declaration order matters:
// the network must be destroyed before its builder, the parser before the network.
struct ParsedModel {
  std::unique_ptr<nvinfer1::IBuilder> builder;
  std::unique_ptr<nvinfer1::INetworkDefinition> network;
  std::unique_ptr<nvonnxparser::IParser> parser;
  TensorInfo input;  // as written in the file, before the batch size was fixed
};

ParsedModel parse_model(const std::vector<char>& onnx, std::int64_t batch, Logger& logger) {
  ParsedModel m;
  m.builder = own(nvinfer1::createInferBuilder(logger), "createInferBuilder", logger);
  m.network = own(m.builder->createNetworkV2(0), "createNetworkV2", logger);
  m.parser = own(nvonnxparser::createParser(*m.network, logger), "createParser", logger);
  if (!m.parser->parse(onnx.data(), onnx.size())) {
    throw std::runtime_error("TensorRT cannot parse the model" + logger.take_errors());
  }
  if (m.network->getNbInputs() != 1 || m.network->getNbOutputs() != 1) {
    throw std::runtime_error("expected exactly one input and one output");
  }
  nvinfer1::ITensor* input = m.network->getInput(0);
  m.input = tensor_info(*input);
  nvinfer1::Dims dims = input->getDimensions();
  if (dims.nbDims > 0 && dims.d[0] == kDynamic) {
    // Fixed shapes give faster engines, and TensorRT then also knows the output size.
    dims.d[0] = batch;
    input->setDimensions(dims);
  }
  return m;
}

// One compiled engine with everything needed to run it at one batch size.
class Engine {
 public:
  Engine(nvinfer1::IRuntime& runtime, const void* blob, std::size_t size, const Signature& s,
         std::string input_name, std::string output_name, std::size_t batch, Logger& logger)
      : engine_(own(runtime.deserializeCudaEngine(blob, size), "deserializeCudaEngine", logger)),
        context_(own(engine_->createExecutionContext(), "createExecutionContext", logger)),
        input_bytes_(batch * s.shape.input_size() * sizeof(float)),
        output_bytes_(batch * s.shape.output_size() * sizeof(float)),
        input_(input_bytes_),
        output_(output_bytes_) {
    if (!context_->setTensorAddress(input_name.c_str(), input_.get()) ||
        !context_->setTensorAddress(output_name.c_str(), output_.get())) {
      throw std::runtime_error("TensorRT: setTensorAddress failed" + logger.take_errors());
    }
  }

  // Copy to the GPU, run, copy back. These calls only queue work; the last one waits for it.
  void run(const float* input, float* output, Logger& logger) {
    check_cuda(
        cudaMemcpyAsync(input_.get(), input, input_bytes_, cudaMemcpyHostToDevice, stream_.get()),
        "copy to GPU");
    if (!context_->enqueueV3(stream_.get())) {
      throw std::runtime_error("TensorRT inference failed" + logger.take_errors());
    }
    check_cuda(cudaMemcpyAsync(output, output_.get(), output_bytes_, cudaMemcpyDeviceToHost,
                               stream_.get()),
               "copy from GPU");
    check_cuda(cudaStreamSynchronize(stream_.get()), "waiting for the GPU");
  }

 private:
  // Destroyed in reverse order: the context before the engine it belongs to.
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::size_t input_bytes_;
  std::size_t output_bytes_;
  DeviceBuffer input_;
  DeviceBuffer output_;
  Stream stream_;
};

class TensorRtBackend final : public IBackend {
 public:
  TensorRtBackend(const std::filesystem::path& model, const BackendOptions& options)
      : gpu_(gpu_name()),
        onnx_(read_file(model)),
        cache_dir_(options.engine_cache_dir),
        runtime_(own(nvinfer1::createInferRuntime(logger_), "createInferRuntime", logger_)) {
    const ParsedModel parsed = parse_model(onnx_, 1, logger_);
    const TensorInfo output = tensor_info(*parsed.network->getOutput(0));
    signature_ = check_signature(parsed.input, output);
    input_name_ = parsed.input.name;
    output_name_ = output.name;
    // Compile now, so that errors show up here and the first infer() is not slow.
    (void)engine_for(signature_.fixed_batch == kDynamic ? 1 : signature_.fixed_batch);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "tensorrt"; }
  [[nodiscard]] const ModelShape& shape() const noexcept override { return signature_.shape; }

  void infer(const float* input, int batch, std::vector<float>& output) override {
    check_infer_arguments(signature_, input, batch);
    output.resize(static_cast<std::size_t>(batch) * signature_.shape.output_size());
    engine_for(batch).run(input, output.data(), logger_);
  }

 private:
  Engine& engine_for(std::int64_t batch) {
    const auto found = engines_.find(batch);
    if (found != engines_.end()) {
      return found->second;
    }
    const auto add = [&](const void* blob, std::size_t size) -> Engine& {
      return engines_
          .try_emplace(batch, *runtime_, blob, size, signature_, input_name_, output_name_,
                       static_cast<std::size_t>(batch), logger_)
          .first->second;
    };

    const std::filesystem::path cache_file = cache_path(batch);
    if (!cache_file.empty() && std::filesystem::is_regular_file(cache_file)) {
      try {
        const std::vector<char> blob = read_file(cache_file);
        return add(blob.data(), blob.size());
      } catch (const std::runtime_error&) {
        (void)logger_.take_errors();  // unusable file (e.g. incomplete): build and replace it
      }
    }

    const ParsedModel parsed = parse_model(onnx_, batch, logger_);
    const auto config = own(parsed.builder->createBuilderConfig(), "createBuilderConfig", logger_);
    const auto blob = own(parsed.builder->buildSerializedNetwork(*parsed.network, *config),
                          "building the engine", logger_);
    if (!cache_file.empty()) {
      write_cache(cache_file, *blob);
    }
    return add(blob->data(), blob->size());
  }

  // An engine only fits one model, batch size, TensorRT version and GPU: all are in the name.
  [[nodiscard]] std::filesystem::path cache_path(std::int64_t batch) const {
    if (cache_dir_.empty()) {
      return {};
    }
    std::string gpu = gpu_;
    for (char& c : gpu) {
      if (std::isalnum(static_cast<unsigned char>(c)) == 0) {
        c = '-';
      }
    }
    return cache_dir_ / (hash_hex(onnx_) + "_b" + std::to_string(batch) + "_trt" +
                         std::to_string(NV_TENSORRT_VERSION) + "_" + gpu + ".engine");
  }

  static void write_cache(const std::filesystem::path& path, const nvinfer1::IHostMemory& blob) {
    std::filesystem::create_directories(path.parent_path());
    // Write under another name first: an interrupted write never leaves a broken .engine file.
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    file.write(static_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    file.close();
    if (!file) {
      throw std::runtime_error("cannot write " + temporary.u8string());
    }
    std::filesystem::rename(temporary, path);
  }

  // Order matters: members are destroyed in reverse order. Engines must go before the runtime, and
  // everything from TensorRT before the logger.
  Logger logger_;
  std::string gpu_;
  std::vector<char> onnx_;
  std::filesystem::path cache_dir_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::map<std::int64_t, Engine> engines_;
  Signature signature_;
  std::string input_name_;
  std::string output_name_;
};

}  // namespace

std::unique_ptr<IBackend> make_tensorrt_backend(const std::filesystem::path& model,
                                                const BackendOptions& options) {
  return std::make_unique<TensorRtBackend>(model, options);
}

}  // namespace edge_inspect::detail
