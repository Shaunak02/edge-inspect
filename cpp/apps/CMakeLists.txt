find_package(CLI11 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)

# The library target is already called edge_inspect, so only the file gets that name.
add_executable(edge_inspect_cli image_io.cpp main.cpp)
set_target_properties(edge_inspect_cli PROPERTIES OUTPUT_NAME edge_inspect)
target_link_libraries(edge_inspect_cli PRIVATE
  edge_inspect
  edge_warnings
  CLI11::CLI11
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  opencv_imgcodecs
)
edge_setup_executable(edge_inspect_cli)

# Smoke tests without a model. ctest checks the printed text.
if(EDGE_BUILD_TESTS)
  add_test(NAME Cli.Version COMMAND edge_inspect_cli --version)
  set_tests_properties(Cli.Version PROPERTIES PASS_REGULAR_EXPRESSION "^${PROJECT_VERSION}")
  add_test(NAME Cli.MissingModel COMMAND edge_inspect_cli --no-save -m no_such_model.onnx x.png)
  set_tests_properties(Cli.MissingModel PROPERTIES
    PASS_REGULAR_EXPRESSION "error: model file not found: no_such_model.onnx")
  add_test(NAME Cli.InvalidThreshold COMMAND edge_inspect_cli --conf 2 x.png)
  set_tests_properties(Cli.InvalidThreshold PROPERTIES PASS_REGULAR_EXPRESSION "--conf")
endif()
