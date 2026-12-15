# edge_fetch_openvino(<version>)
# ------------------------------
# Downloads the official OpenVINO archive for this platform and sets OpenVINO_DIR (the folder with
# OpenVINOConfig.cmake) in the caller's scope, so find_package(OpenVINO CONFIG) finds it.
#
# Linux uses the Ubuntu 22.04 package: it needs the oldest glibc, so it also runs on newer
# distributions (CI, Docker) and on Colab. Hashes: the .sha256 files next to the archives.

include(FetchArchive)

function(edge_fetch_openvino version)
  set(_build_2026.5.1 "2026.5.1.23908.ab249a03430")
  if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    set(platform "windows")
    set(folder "windows")
    set(ext "zip")
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(platform "ubuntu22")
    set(folder "linux")
    set(ext "tgz")
  else()
    message(FATAL_ERROR "No OpenVINO package known for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; "
                        "set OpenVINO_DIR to <package>/runtime/cmake")
  endif()

  set(_hash_2026.5.1_windows "4a54ac06632cf29b26a9803c287e3a390975c1e6475a3eac94d5ab4e5f3bb6c7")
  set(_hash_2026.5.1_ubuntu22 "df010f3d9f592166884921520bc1474400cd921f0a267a3c9e00e4165c52b6cb")
  set(hash "${_hash_${version}_${platform}}")
  if(NOT hash)
    message(FATAL_ERROR "No SHA-256 for OpenVINO ${version} (${platform}) in ${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
  endif()

  set(name "openvino_toolkit_${platform}_${_build_${version}}_x86_64")
  edge_fetch_archive("OpenVINO ${version}"
    "https://storage.openvinotoolkit.org/repositories/openvino/packages/${version}/${folder}/${name}.${ext}"
    "${hash}" "${name}" "runtime/cmake/OpenVINOConfig.cmake"
    "${name}/runtime/*")  # skip the Python bindings, samples and docs
  set(OpenVINO_DIR "${EDGE_THIRD_PARTY_DIR}/${name}/runtime/cmake" PARENT_SCOPE)
endfunction()
