# edge_fetch_archive(<label> <url> <sha256> <directory> <marker> [<pattern>...])
# -----------------------------------------------------------------------------
# Downloads a .zip/.tgz into EDGE_THIRD_PARTY_DIR (gitignored, shared by all build directories),
# verifies its SHA-256 and extracts it. Does nothing if <directory>/<marker> already exists.
# <directory> is the archive's top-level folder; <marker> is a file inside it. The optional
# patterns limit what is extracted.

function(edge_fetch_archive label url sha256 directory marker)
  if(EXISTS "${EDGE_THIRD_PARTY_DIR}/${directory}/${marker}")
    return()
  endif()
  get_filename_component(file_name "${url}" NAME)
  set(archive "${EDGE_THIRD_PARTY_DIR}/${file_name}")
  # file(DOWNLOAD) waits forever on a stalled connection unless INACTIVITY_TIMEOUT is set.
  foreach(attempt RANGE 1 3)
    message(STATUS "Downloading ${label} (attempt ${attempt}/3): ${url}")
    file(DOWNLOAD "${url}" "${archive}"
      EXPECTED_HASH SHA256=${sha256}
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
    message(FATAL_ERROR "Could not download ${label}")
  endif()
  set(patterns "")
  if(ARGN)
    set(patterns PATTERNS ${ARGN})
  endif()
  file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${EDGE_THIRD_PARTY_DIR}" ${patterns})
  file(REMOVE "${archive}")
  if(NOT EXISTS "${EDGE_THIRD_PARTY_DIR}/${directory}/${marker}")
    message(FATAL_ERROR "${label}: ${directory}/${marker} is missing after extraction")
  endif()
endfunction()
