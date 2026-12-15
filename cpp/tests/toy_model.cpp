#include "toy_model.hpp"

#include <fstream>
#include <stdexcept>
#include <string>

// An .onnx file is a protobuf message. Protobuf's wire format is simple enough to write by hand,
// which avoids a dependency on the protobuf and onnx libraries: each field is a key
// (field number << 3 | wire type) followed by a varint (type 0) or a length and bytes (type 2).
// Field numbers below are from onnx.proto.

namespace edge_inspect::test {
namespace {

std::string varint(std::uint64_t v) {  // 7 bits per byte, high bit set = more bytes follow
  std::string s;
  while (v >= 0x80U) {
    s.push_back(static_cast<char>((v & 0x7FU) | 0x80U));
    v >>= 7U;
  }
  s.push_back(static_cast<char>(v));
  return s;
}

std::string field(unsigned number, std::int64_t value) {
  return varint(number << 3U) + varint(static_cast<std::uint64_t>(value));
}

std::string field(unsigned number, const std::string& bytes) {  // string or nested message
  return varint((number << 3U) | 2U) + varint(bytes.size()) + bytes;
}

// ValueInfoProto: the name, type and shape of a graph input or output.
std::string value_info(const std::string& name, int type, const std::vector<std::int64_t>& dims) {
  std::string shape;
  for (const std::int64_t d : dims) {
    shape += field(1, d < 0 ? field(2, std::string("batch")) : field(1, d));
  }
  const std::string tensor = field(1, std::int64_t{type}) + field(2, shape);
  return field(1, name) + field(2, field(1, tensor));
}

}  // namespace

void write_toy_model(const std::filesystem::path& path, const ToyModel& model) {
  // Reshape's target shape is a constant int64 tensor; a leading 0 means "copy that dimension".
  std::string target;
  for (std::size_t i = 0; i < model.output.size(); ++i) {
    target += varint(i == 0 ? 0U : static_cast<std::uint64_t>(model.output[i]));
  }
  const std::string shape_tensor = field(1, static_cast<std::int64_t>(model.output.size())) +
                                   field(2, std::int64_t{7}) +  // data_type INT64
                                   field(7, target) + field(8, std::string("target"));
  const std::string node = field(1, std::string("x")) + field(1, std::string("target")) +
                           field(2, std::string("y")) + field(4, std::string("Reshape"));
  const std::string graph = field(1, node) + field(2, std::string("toy")) + field(5, shape_tensor) +
                            field(11, value_info("x", model.data_type, model.input)) +
                            field(12, value_info("y", model.data_type, model.output));
  const std::string opset = field(1, std::string()) + field(2, std::int64_t{17});
  const std::string bytes = field(1, std::int64_t{8}) +  // ir_version, as in yolo11n.onnx
                            field(7, graph) + field(8, opset);

  std::ofstream file(path, std::ios::binary);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) {
    throw std::runtime_error("cannot write " + path.string());
  }
}

}  // namespace edge_inspect::test
