cmake_minimum_required(VERSION 3.24)

project(edge_inspect VERSION 0.0.1 LANGUAGES CXX)

# CMake >= 3.27: find_package(ONNXRuntime) also searches the upper-case ONNXRUNTIME_ROOT, which is
# what FetchONNXRuntime.cmake sets. NEW makes that explicit and silences the dev warning.
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()

# ONNX Runtime, OpenVINO and TensorRT only ship 64-bit libraries. Fail early instead of at link time.
# (Common cause on Windows: the default "Developer PowerShell" sets up the 32-bit x86 toolchain.)
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR
    "edge_inspect requires a 64-bit compiler. On Windows use the x64 developer environment, e.g.\n"
    "  Enter-VsDevShell -VsInstallPath <VS path> -DevCmdArguments '-arch=x64 -host_arch=x64'\n"
    "or the 'x64 Native Tools Command Prompt'. Then delete build/ and configure again.")
endif()

# ---- Options -----------------------------------------------------------------
option(EDGE_WITH_ORT "Build the ONNX Runtime backend" ON)
option(EDGE_WITH_OPENVINO "Build the OpenVINO backend" OFF)
option(EDGE_WITH_TENSORRT "Build the TensorRT backend" OFF)
option(EDGE_BUILD_TESTS "Build the unit tests" ON)
option(EDGE_ORT_DOWNLOAD "Download the pinned ONNX Runtime release if it is not found" ON)
option(EDGE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (on in CI)" OFF)

# ---- Global settings ---------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)  # -std=c++17, not -std=gnu++17
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clang-tidy / clangd

# Warning flags as an INTERFACE target, linked privately to our own targets only,
# so they never leak onto third-party code (e.g. GoogleTest).
add_library(edge_warnings INTERFACE)
if(MSVC)
  target_compile_options(edge_warnings INTERFACE /W4 /permissive- /utf-8)
  if(EDGE_WARNINGS_AS_ERRORS)
    target_compile_options(edge_warnings INTERFACE /WX)
  endif()
else()
  target_compile_options(edge_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
  if(EDGE_WARNINGS_AS_ERRORS)
    target_compile_options(edge_warnings INTERFACE -Werror)
  endif()
endif()

# ---- Dependencies ------------------------------------------------------------
# Everything except ONNX Runtime comes from vcpkg (manifest mode: vcpkg.json). The vcpkg toolchain
# file (set in CMakePresets.json) installs the manifest's packages during the first configure and
# makes find_package() find them.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)

# ONNX Runtime: the official prebuilt release, the same version as the Python parity runs
# (pyproject.toml [export] extra). See docs/decisions.md (M3a).
set(EDGE_ORT_VERSION 1.32.0)
if(EDGE_WITH_ORT)
  find_package(ONNXRuntime ${EDGE_ORT_VERSION} EXACT QUIET)
  if(NOT ONNXRuntime_FOUND)
    if(NOT EDGE_ORT_DOWNLOAD)
      message(FATAL_ERROR "ONNX Runtime ${EDGE_ORT_VERSION} not found: set ONNXRUNTIME_ROOT or "
                          "EDGE_ORT_DOWNLOAD=ON (or EDGE_WITH_ORT=OFF)")
    endif()
    include(FetchONNXRuntime)
    edge_fetch_onnxruntime(${EDGE_ORT_VERSION})
    find_package(ONNXRuntime ${EDGE_ORT_VERSION} EXACT REQUIRED)
  endif()
  message(STATUS "ONNX Runtime ${ONNXRuntime_VERSION}: ${ONNXRuntime_ROOT}")
endif()

# ---- Library -----------------------------------------------------------------
add_library(edge_inspect STATIC
  cpp/src/letterbox.cpp
  cpp/src/postprocess.cpp
  cpp/src/version.cpp
)
target_include_directories(edge_inspect PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(edge_inspect PUBLIC cxx_std_17)
# OpenCV is PUBLIC: cv::Mat appears in the public header letterbox.hpp.
target_link_libraries(edge_inspect PUBLIC opencv_core opencv_imgproc PRIVATE edge_warnings)
target_compile_definitions(edge_inspect PRIVATE
  EDGE_INSPECT_VERSION="${PROJECT_VERSION}"
)
if(EDGE_WITH_ORT)
  target_sources(edge_inspect PRIVATE cpp/src/backends/ort_backend.cpp)
  # PRIVATE: our public headers do not include ONNX Runtime's.
  target_link_libraries(edge_inspect PRIVATE onnxruntime::onnxruntime)
  target_compile_definitions(edge_inspect PUBLIC EDGE_WITH_ORT=1)
endif()

# ---- Tests -------------------------------------------------------------------
if(EDGE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
