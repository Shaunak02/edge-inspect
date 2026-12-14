# FindONNXRuntime
# ---------------
# Finds an extracted official ONNX Runtime release package (the onnxruntime-<os>-x64-<version>
# archive from github.com/microsoft/onnxruntime/releases). Search order: the ONNXRUNTIME_ROOT
# CMake variable, the ONNXRUNTIME_ROOT environment variable, then the default system paths.
#
# Supports version checks, e.g. find_package(ONNXRuntime 1.32.0 EXACT REQUIRED). The version is
# read from the package's VERSION_NUMBER file.
#
# Result:
#   ONNXRuntime_FOUND, ONNXRuntime_VERSION, ONNXRuntime_ROOT
#   ONNXRuntime_RUNTIME_LIBRARY  the .dll/.so to ship next to executables
#   imported target onnxruntime::onnxruntime (shared library, C and C++ API headers)

find_path(ONNXRuntime_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_ROOT} ENV ONNXRUNTIME_ROOT
  PATH_SUFFIXES include include/onnxruntime
)
find_library(ONNXRuntime_LIBRARY  # import library (.lib) on Windows, shared object on Linux
  NAMES onnxruntime
  HINTS ${ONNXRUNTIME_ROOT} ENV ONNXRUNTIME_ROOT
  PATH_SUFFIXES lib lib64
)

if(ONNXRuntime_INCLUDE_DIR)
  get_filename_component(ONNXRuntime_ROOT "${ONNXRuntime_INCLUDE_DIR}/.." ABSOLUTE)
  if(EXISTS "${ONNXRuntime_ROOT}/VERSION_NUMBER")
    file(STRINGS "${ONNXRuntime_ROOT}/VERSION_NUMBER" ONNXRuntime_VERSION LIMIT_COUNT 1)
    string(STRIP "${ONNXRuntime_VERSION}" ONNXRuntime_VERSION)
  endif()
endif()

if(WIN32 AND ONNXRuntime_LIBRARY)
  get_filename_component(_ort_lib_dir "${ONNXRuntime_LIBRARY}" DIRECTORY)
  find_file(ONNXRuntime_RUNTIME_LIBRARY onnxruntime.dll HINTS "${_ort_lib_dir}" NO_DEFAULT_PATH)
  set(_ort_runtime_var ONNXRuntime_RUNTIME_LIBRARY)
else()
  set(ONNXRuntime_RUNTIME_LIBRARY "${ONNXRuntime_LIBRARY}")
  set(_ort_runtime_var ONNXRuntime_LIBRARY)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime
  REQUIRED_VARS ONNXRuntime_INCLUDE_DIR ONNXRuntime_LIBRARY ${_ort_runtime_var}
  VERSION_VAR ONNXRuntime_VERSION
)

if(ONNXRuntime_FOUND AND NOT TARGET onnxruntime::onnxruntime)
  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  # Imported include directories are treated as system headers by consumers, so ORT's headers
  # are not compiled with our warnings-as-errors flags.
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRuntime_INCLUDE_DIR}"
    IMPORTED_LOCATION "${ONNXRuntime_RUNTIME_LIBRARY}"
  )
  if(WIN32)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES IMPORTED_IMPLIB "${ONNXRuntime_LIBRARY}")
  endif()
endif()

mark_as_advanced(ONNXRuntime_INCLUDE_DIR ONNXRuntime_LIBRARY ONNXRuntime_RUNTIME_LIBRARY)
