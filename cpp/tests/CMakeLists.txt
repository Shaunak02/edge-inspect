include(FetchContent)

# Pinned tag + URL archive (faster than git clone). See docs/decisions.md: moves to vcpkg in M3.
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# On MSVC, use the same (dynamic) CRT as our targets, otherwise linking fails.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(edge_inspect_tests
  version_test.cpp
)
target_link_libraries(edge_inspect_tests PRIVATE edge_inspect edge_warnings GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(edge_inspect_tests)
