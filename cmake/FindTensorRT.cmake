# FindTensorRT
# ------------
# Finds TensorRT (with its ONNX parser) and the CUDA runtime library. Works with NVIDIA's apt
# packages (libnvinfer-dev, libnvonnxparsers-dev) and with the .tar package (set TensorRT_ROOT).
# CUDA is searched in CUDA_HOME, CUDA_PATH and /usr/local/cuda.
#
# TensorRT's own CMake package is not used: it requires all of TensorRT's optional parts.
# FindCUDAToolkit is not used: it requires the nvcc compiler, which this project does not need.
#
# Result: TensorRT_FOUND, TensorRT_VERSION, imported target TensorRT::TensorRT

find_path(TensorRT_INCLUDE_DIR NAMES NvInfer.h HINTS ENV TensorRT_ROOT)
find_path(TensorRT_PARSER_INCLUDE_DIR NAMES NvOnnxParser.h HINTS "${TensorRT_INCLUDE_DIR}")
find_library(TensorRT_LIBRARY NAMES nvinfer HINTS ENV TensorRT_ROOT)
find_library(TensorRT_PARSER_LIBRARY NAMES nvonnxparser HINTS ENV TensorRT_ROOT)

set(_cuda_hints ENV CUDA_HOME ENV CUDA_PATH)
find_path(TensorRT_CUDA_INCLUDE_DIR NAMES cuda_runtime_api.h
  HINTS ${_cuda_hints} PATHS /usr/local/cuda PATH_SUFFIXES include)
find_library(TensorRT_CUDART_LIBRARY NAMES cudart
  HINTS ${_cuda_hints} PATHS /usr/local/cuda PATH_SUFFIXES lib64 lib lib/x64)

if(TensorRT_INCLUDE_DIR AND EXISTS "${TensorRT_INCLUDE_DIR}/NvInferVersion.h")
  file(STRINGS "${TensorRT_INCLUDE_DIR}/NvInferVersion.h" _trt_lines
    REGEX "#define TRT_(MAJOR|MINOR|PATCH)_ENTERPRISE[ \t]+[0-9]+")
  foreach(part MAJOR MINOR PATCH)
    string(REGEX MATCH "TRT_${part}_ENTERPRISE[ \t]+([0-9]+)" _ "${_trt_lines}")
    set(_trt_${part} "${CMAKE_MATCH_1}")
  endforeach()
  set(TensorRT_VERSION "${_trt_MAJOR}.${_trt_MINOR}.${_trt_PATCH}")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TensorRT
  REQUIRED_VARS TensorRT_INCLUDE_DIR TensorRT_PARSER_INCLUDE_DIR TensorRT_LIBRARY
                TensorRT_PARSER_LIBRARY TensorRT_CUDA_INCLUDE_DIR TensorRT_CUDART_LIBRARY
  VERSION_VAR TensorRT_VERSION
)

if(TensorRT_FOUND AND NOT TARGET TensorRT::TensorRT)
  # Imported include directories count as system headers: no warnings from NVIDIA's code.
  add_library(TensorRT::TensorRT INTERFACE IMPORTED)
  set_target_properties(TensorRT::TensorRT PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES
      "${TensorRT_INCLUDE_DIR};${TensorRT_PARSER_INCLUDE_DIR};${TensorRT_CUDA_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES
      "${TensorRT_PARSER_LIBRARY};${TensorRT_LIBRARY};${TensorRT_CUDART_LIBRARY}"
  )
endif()

mark_as_advanced(TensorRT_INCLUDE_DIR TensorRT_PARSER_INCLUDE_DIR TensorRT_LIBRARY
  TensorRT_PARSER_LIBRARY TensorRT_CUDA_INCLUDE_DIR TensorRT_CUDART_LIBRARY)
