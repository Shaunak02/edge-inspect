find_package(benchmark CONFIG REQUIRED)

add_executable(edge_inspect_micro_bench micro_bench.cpp)
target_link_libraries(edge_inspect_micro_bench PRIVATE
  edge_inspect
  edge_warnings
  benchmark::benchmark
)
target_compile_definitions(edge_inspect_micro_bench PRIVATE
  EDGE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden"
)
edge_setup_executable(edge_inspect_micro_bench)

# Smoke test: every benchmark runs once, briefly.
if(EDGE_BUILD_TESTS)
  add_test(NAME MicroBench.Runs COMMAND edge_inspect_micro_bench --benchmark_min_time=0.001s)
  set_tests_properties(MicroBench.Runs PROPERTIES PASS_REGULAR_EXPRESSION "BM_Nms/1")
endif()
