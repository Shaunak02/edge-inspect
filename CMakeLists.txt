cmake_minimum_required(VERSION 3.24)

project(edge_inspect VERSION 0.1.0 LANGUAGES CXX)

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
option(EDGE_ORT_CUDA "Add the ONNX Runtime CUDA backend (Linux, CUDA 13)" OFF)
option(EDGE_WITH_OPENVINO "Build the OpenVINO backend" OFF)
option(EDGE_WITH_TENSORRT "Build the TensorRT backend" OFF)
option(EDGE_BUILD_TESTS "Build the unit tests" ON)
option(EDGE_BUILD_APPS "Build the command-line program (needs at least one backend)" ON)
option(EDGE_BUILD_BENCHMARKS "Build the benchmark programs" ON)
option(EDGE_ORT_DOWNLOAD "Download the pinned ONNX Runtime release if it is not found" ON)
option(EDGE_OPENVINO_DOWNLOAD "Download the pinned OpenVINO release if it is not found" ON)
set(EDGE_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH
    "Folder for downloaded runtimes (OpenVINO on Windows needs about 1 GB)")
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
find_package(Threads REQUIRED)  # std::thread in the pipeline (-pthread on Linux)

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
    edge_fetch_onnxruntime(${EDGE_ORT_VERSION} ${EDGE_ORT_CUDA})
    find_package(ONNXRuntime ${EDGE_ORT_VERSION} EXACT REQUIRED)
  endif()
  message(STATUS "ONNX Runtime ${ONNXRuntime_VERSION}: ${ONNXRuntime_ROOT}")
  if(EDGE_ORT_CUDA AND NOT EXISTS "${ONNXRuntime_ROOT}/lib/libonnxruntime_providers_cuda.so")
    message(FATAL_ERROR "EDGE_ORT_CUDA=ON, but ${ONNXRuntime_ROOT} is a CPU package. Use a new build "
                        "folder, or set ONNXRUNTIME_ROOT to a GPU package.")
  endif()
elseif(EDGE_ORT_CUDA)
  message(FATAL_ERROR "EDGE_ORT_CUDA=ON needs EDGE_WITH_ORT=ON")
endif()

# OpenVINO: also the official prebuilt release. See docs/decisions.md (M4a).
set(EDGE_OPENVINO_VERSION 2026.5.1)
if(EDGE_WITH_OPENVINO)
  find_package(OpenVINO ${EDGE_OPENVINO_VERSION} EXACT CONFIG QUIET COMPONENTS Runtime ONNX)
  if(NOT OpenVINO_FOUND)
    if(NOT EDGE_OPENVINO_DOWNLOAD)
      message(FATAL_ERROR "OpenVINO ${EDGE_OPENVINO_VERSION} not found: set OpenVINO_DIR or "
                          "EDGE_OPENVINO_DOWNLOAD=ON (or EDGE_WITH_OPENVINO=OFF)")
    endif()
    include(FetchOpenVINO)
    edge_fetch_openvino(${EDGE_OPENVINO_VERSION})
    find_package(OpenVINO ${EDGE_OPENVINO_VERSION} EXACT CONFIG REQUIRED COMPONENTS Runtime ONNX)
  endif()
  message(STATUS "OpenVINO ${OpenVINO_VERSION}: ${OpenVINO_DIR}")
endif()

# TensorRT: installed by the user (NVIDIA's apt repository), 11.x only. TensorRT 10 and older choose
# the precision differently (docs/decisions.md, M4b).
if(EDGE_WITH_TENSORRT)
  find_package(TensorRT 11 REQUIRED)
  message(STATUS "TensorRT ${TensorRT_VERSION}: ${TensorRT_LIBRARY}")
endif()

# ---- Library -----------------------------------------------------------------
add_library(edge_inspect STATIC
  cpp/src/backends/backend_factory.cpp
  cpp/src/backends/signature.cpp
  cpp/src/detector.cpp
  cpp/src/letterbox.cpp
  cpp/src/pipeline/pipeline.cpp
  cpp/src/postprocess.cpp
  cpp/src/version.cpp
)
target_include_directories(edge_inspect PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(edge_inspect PUBLIC cxx_std_17)
# OpenCV is PUBLIC: cv::Mat appears in the public header letterbox.hpp.
target_link_libraries(edge_inspect PUBLIC opencv_core opencv_imgproc Threads::Threads
  PRIVATE edge_warnings)
target_compile_definitions(edge_inspect PRIVATE
  EDGE_INSPECT_VERSION="${PROJECT_VERSION}"
)
if(EDGE_WITH_ORT)
  target_sources(edge_inspect PRIVATE cpp/src/backends/ort_backend.cpp)
  # PRIVATE: our public headers do not include ONNX Runtime's.
  target_link_libraries(edge_inspect PRIVATE onnxruntime::onnxruntime)
  target_compile_definitions(edge_inspect PUBLIC EDGE_WITH_ORT=1)
  if(EDGE_ORT_CUDA)
    target_compile_definitions(edge_inspect PUBLIC EDGE_ORT_CUDA=1)
  endif()
endif()
if(EDGE_WITH_TENSORRT)
  target_sources(edge_inspect PRIVATE cpp/src/backends/tensorrt_backend.cpp)
  target_link_libraries(edge_inspect PRIVATE TensorRT::TensorRT)
  target_compile_definitions(edge_inspect PUBLIC EDGE_WITH_TENSORRT=1)
endif()
if(EDGE_WITH_OPENVINO)
  target_sources(edge_inspect PRIVATE cpp/src/backends/openvino_backend.cpp)
  target_link_libraries(edge_inspect PRIVATE openvino::runtime)
  target_compile_definitions(edge_inspect PUBLIC EDGE_WITH_OPENVINO=1)
endif()

# ---- Runtime libraries of the backends -----------------------------------------
# All executables go to <build>/bin, so the backends' DLLs are needed only once.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

if(WIN32)
  # Windows has no RPATH: DLLs must sit next to the executable. vcpkg's toolchain copies its own
  # (OpenCV, ...); these are the others. Note that C:\Windows\System32 contains an older
  # onnxruntime.dll (WinML); the application directory wins.
  set(runtime_dlls "")
  if(EDGE_WITH_ORT)
    list(APPEND runtime_dlls "$<TARGET_FILE:onnxruntime::onnxruntime>")
  endif()
  if(EDGE_WITH_OPENVINO)
    # OpenVINO loads the CPU plugin and the ONNX reader by name at run time, from the folder of
    # openvino.dll, so the linker does not know about them. Debug code needs the debug DLLs:
    # OpenVINO's C++ API passes std:: types, whose layout differs between the two on MSVC.
    set(d "$<$<CONFIG:Debug>:d>")
    set(tbb_d "$<$<CONFIG:Debug>:_debug>")
    set(tbb_bin "${OpenVINO_DIR}/../3rdparty/tbb/bin")
    list(APPEND runtime_dlls
      "$<TARGET_FILE:openvino::runtime>"
      "$<TARGET_FILE:openvino::frontend::onnx>"
      "$<TARGET_FILE_DIR:openvino::runtime>/openvino_intel_cpu_plugin${d}.dll"
      "${tbb_bin}/tbb12${tbb_d}.dll"
      "${tbb_bin}/tbbbind_2_5${tbb_d}.dll"
    )
  endif()
  if(runtime_dlls)
    set(stamp "${PROJECT_BINARY_DIR}/runtime_dlls.stamp")
    add_custom_command(OUTPUT "${stamp}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              ${runtime_dlls} "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
      COMMAND ${CMAKE_COMMAND} -E touch "${stamp}"
      DEPENDS ${runtime_dlls}
      COMMENT "Copying backend DLLs"
      VERBATIM
    )
    add_custom_target(edge_runtime_dlls DEPENDS "${stamp}")
  endif()
endif()

# Call for every executable: makes the backends' shared libraries loadable from the build tree.
function(edge_setup_executable target)
  if(TARGET edge_runtime_dlls)
    add_dependencies(${target} edge_runtime_dlls)
  endif()
  if(EDGE_WITH_OPENVINO AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The archive's libopenvino.so needs libtbb.so but contains no search path. The executable's
    # DT_RPATH also applies to libraries of libraries; the newer DT_RUNPATH (Ubuntu's default)
    # does not, hence --disable-new-dtags.
    set_property(TARGET ${target} APPEND PROPERTY
      BUILD_RPATH "${OpenVINO_DIR}/../3rdparty/tbb/lib")
    target_link_options(${target} PRIVATE "LINKER:--disable-new-dtags")
  endif()
endfunction()

# ---- Tests and apps ----------------------------------------------------------
if(EDGE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
if(EDGE_BUILD_APPS AND (EDGE_WITH_ORT OR EDGE_WITH_OPENVINO OR EDGE_WITH_TENSORRT))
  add_subdirectory(cpp/apps)
endif()
if(EDGE_BUILD_BENCHMARKS)
  add_subdirectory(cpp/bench)  # micro-benchmarks; they need no backend
endif()
