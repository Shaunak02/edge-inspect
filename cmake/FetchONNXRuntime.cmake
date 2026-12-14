# edge_fetch_onnxruntime(<version>)
# ---------------------------------
# Downloads the official ONNX Runtime CPU release package for this platform into
# <source>/third_party/ (gitignored, shared by all build directories), verifies its SHA-256 and
# sets ONNXRUNTIME_ROOT in the caller's scope. Does nothing if the package is already there.
#
# Only the pinned version below is known: a version bump must add its hashes here (copy them from
# the "digest" field of the GitHub release API, or compute them from the downloaded archive).
# See docs/decisions.md (M3a) for why the prebuilt package is used instead of the vcpkg port.

function(edge_fetch_onnxruntime version)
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

  set(_hash_1.32.0_win-x64 "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127")
  set(_hash_1.32.0_linux-x64 "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503")
  set(hash "${_hash_${version}_${platform}}")
  if(NOT hash)
    message(FATAL_ERROR "No SHA-256 for ONNX Runtime ${version} (${platform}) in ${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
  endif()

  set(name "onnxruntime-${platform}-${version}")
  set(third_party "${PROJECT_SOURCE_DIR}/third_party")
  set(root "${third_party}/${name}")
  if(NOT EXISTS "${root}/VERSION_NUMBER")
    set(url "https://github.com/microsoft/onnxruntime/releases/download/v${version}/${name}.${ext}")
    set(archive "${third_party}/${name}.${ext}")
    # file(DOWNLOAD) waits forever on a stalled connection unless INACTIVITY_TIMEOUT is set.
    foreach(attempt RANGE 1 3)
      message(STATUS "Downloading ONNX Runtime ${version} (attempt ${attempt}/3): ${url}")
      file(DOWNLOAD "${url}" "${archive}"
        EXPECTED_HASH SHA256=${hash}
        TLS_VERIFY ON
        INACTIVITY_TIMEOUT 60
        TIMEOUT 1800
        STATUS status
      )
      list(GET status 0 code)
      if(code EQUAL 0)
        break()
      endif()
      file(REMOVE "${archive}")
      message(WARNING "Downloading ${url} failed: ${status}")
    endforeach()
    if(NOT code EQUAL 0)
      message(FATAL_ERROR "Could not download ONNX Runtime ${version}; set ONNXRUNTIME_ROOT to an "
                          "extracted release package instead")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${third_party}")
    file(REMOVE "${archive}")
  endif()
  set(ONNXRUNTIME_ROOT "${root}" PARENT_SCOPE)
endfunction()
