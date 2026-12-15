# edge_fetch_onnxruntime(<version> <cuda>)
# ----------------------------------------
# Downloads the official ONNX Runtime release package for this platform and sets ONNXRUNTIME_ROOT in
# the caller's scope. <cuda> ON: the package with the CUDA 13 execution provider (Linux only).
#
# Only the pinned version below is known: a version bump must add its hashes here (copy them from
# the "digest" field of the GitHub release API, or compute them from the downloaded archive).
# See docs/decisions.md (M3a) for why the prebuilt package is used instead of the vcpkg port.

include(FetchArchive)

function(edge_fetch_onnxruntime version cuda)
  if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    set(platform "win-x64")
    set(ext "zip")
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(platform "linux-x64")
    set(ext "tgz")
  else()
    message(FATAL_ERROR "No ONNX Runtime package known for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; "
                        "set ONNXRUNTIME_ROOT to an extracted release package")
  endif()

  if(cuda)
    if(NOT platform STREQUAL "linux-x64")
      message(FATAL_ERROR "EDGE_ORT_CUDA is only supported on Linux")
    endif()
    string(APPEND platform "-gpu_cuda13")
  endif()

  set(_hash_1.32.0_linux-x64-gpu_cuda13
      "f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0")
  set(_hash_1.32.0_win-x64 "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127")
  set(_hash_1.32.0_linux-x64 "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503")
  set(hash "${_hash_${version}_${platform}}")
  if(NOT hash)
    message(FATAL_ERROR "No SHA-256 for ONNX Runtime ${version} (${platform}) in ${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
  endif()

  set(name "onnxruntime-${platform}-${version}")
  edge_fetch_archive("ONNX Runtime ${version}"
    "https://github.com/microsoft/onnxruntime/releases/download/v${version}/${name}.${ext}"
    "${hash}" "${name}" "VERSION_NUMBER")
  set(ONNXRUNTIME_ROOT "${EDGE_THIRD_PARTY_DIR}/${name}" PARENT_SCOPE)
endfunction()
