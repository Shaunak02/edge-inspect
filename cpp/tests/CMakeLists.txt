find_package(GTest CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(edge_inspect_tests
  golden.cpp
  golden_test.cpp
  headers_test.cpp
  letterbox_test.cpp
  postprocess_test.cpp
  version_test.cpp
)
target_link_libraries(edge_inspect_tests PRIVATE
  edge_inspect
  edge_warnings
  GTest::gtest_main
  nlohmann_json::nlohmann_json
  opencv_core
  opencv_imgproc
  opencv_imgcodecs
)
if(EDGE_WITH_ORT)
  target_sources(edge_inspect_tests PRIVATE ort_backend_test.cpp ort_test.cpp toy_model.cpp)
  # ort_test.cpp calls ONNX Runtime directly; the library links it only privately.
  target_link_libraries(edge_inspect_tests PRIVATE onnxruntime::onnxruntime)
endif()
target_compile_definitions(edge_inspect_tests PRIVATE
  EDGE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden"
)

# Windows has no RPATH: DLLs must sit next to the executable. vcpkg's toolchain copies its own
# DLLs (OpenCV, ...); this copies the remaining imported ones (onnxruntime.dll). Note that
# C:\Windows\System32 contains an older onnxruntime.dll (WinML); the application directory wins.
if(WIN32)
  add_custom_command(TARGET edge_inspect_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:edge_inspect_tests> $<TARGET_FILE_DIR:edge_inspect_tests>
    COMMAND_EXPAND_LISTS
  )
endif()

include(GoogleTest)
# PRE_TEST: list the tests when ctest runs, after all DLLs are in place.
gtest_discover_tests(edge_inspect_tests DISCOVERY_MODE PRE_TEST)
