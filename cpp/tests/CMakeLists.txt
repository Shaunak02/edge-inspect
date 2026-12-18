find_package(GTest CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(edge_inspect_tests
  backend_test.cpp
  bounded_queue_test.cpp
  detector_test.cpp
  golden.cpp
  golden_test.cpp
  headers_test.cpp
  letterbox_test.cpp
  pipeline_test.cpp
  postprocess_test.cpp
  toy_model.cpp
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
  target_sources(edge_inspect_tests PRIVATE ort_test.cpp)
  # ort_test.cpp calls ONNX Runtime directly; the library links it only privately.
  target_link_libraries(edge_inspect_tests PRIVATE onnxruntime::onnxruntime)
endif()
target_compile_definitions(edge_inspect_tests PRIVATE
  EDGE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden"
)

edge_setup_executable(edge_inspect_tests)

include(GoogleTest)
# PRE_TEST: list the tests when ctest runs, after all DLLs are in place.
gtest_discover_tests(edge_inspect_tests DISCOVERY_MODE PRE_TEST)
