# Like vcpkg's x64-linux (static libraries), but builds Release only: halves the dependency build
# time. Our Debug builds link the Release libraries; on Linux this is ABI-safe (no debug CRT).
# Not used on Windows: MSVC Debug code cannot link Release C++ libraries (_ITERATOR_DEBUG_LEVEL).
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
set(VCPKG_BUILD_TYPE release)
