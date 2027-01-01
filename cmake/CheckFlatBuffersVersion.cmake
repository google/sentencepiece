# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include_guard(GLOBAL)

# Returns the executable path of an IMPORTED target (if available), without
# using the deprecated LOCATION property.
function(spm_get_imported_executable_path TARGET_NAME OUT_VAR)
  set(_path "")
  if (TARGET "${TARGET_NAME}")
    get_target_property(_is_imported "${TARGET_NAME}" IMPORTED)
    if (_is_imported)
      get_target_property(_path "${TARGET_NAME}" IMPORTED_LOCATION)
      if (NOT _path)
        set(_path "")
        if (CMAKE_BUILD_TYPE)
          string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_cfg)
          get_target_property(_path "${TARGET_NAME}" "IMPORTED_LOCATION_${_build_cfg}")
        endif()
      endif()
      if (NOT _path)
        set(_path "")
        get_target_property(_configs "${TARGET_NAME}" IMPORTED_CONFIGURATIONS)
        if (_configs)
          foreach(_cfg IN LISTS _configs)
            string(TOUPPER "${_cfg}" _cfg_upper)
            get_target_property(_path "${TARGET_NAME}" "IMPORTED_LOCATION_${_cfg_upper}")
            if (_path)
              break()
            endif()
          endforeach()
        endif()
      endif()
      if (NOT _path)
        set(_path "")
      endif()
    endif()
  endif()
  set(${OUT_VAR} "${_path}" PARENT_SCOPE)
endfunction()

# Verifies that the selected flatc binary reports the same MAJOR.MINOR.REVISION
# version as the FlatBuffers headers (flatbuffers/base.h). FlatBuffers enforces
# an exact match via static_assert in generated headers; catching mismatches at
# configure time avoids opaque compile-time failures.
function(spm_verify_flatc_version FLATC_EXE FLATBUFFERS_TARGET FALLBACK_SOURCE_DIR)
  if (NOT FLATC_EXE)
    return()
  endif()

  if (NOT EXISTS "${FLATC_EXE}")
    unset(_spm_resolved_flatc CACHE)
    find_program(_spm_resolved_flatc NAMES "${FLATC_EXE}")
    if (_spm_resolved_flatc)
      set(FLATC_EXE "${_spm_resolved_flatc}")
      unset(_spm_resolved_flatc CACHE)
    else()
      unset(_spm_resolved_flatc CACHE)
      return()
    endif()
  endif()

  set(_fb_base_h "")
  if (FLATBUFFERS_TARGET AND TARGET "${FLATBUFFERS_TARGET}")
    get_target_property(_inc_dirs "${FLATBUFFERS_TARGET}" INTERFACE_INCLUDE_DIRECTORIES)
    if (_inc_dirs)
      foreach(_dir IN LISTS _inc_dirs)
        string(REGEX REPLACE "^\\$<BUILD_INTERFACE:([^>]+)>$" "\\1" _candidate_dir "${_dir}")
        if (NOT _candidate_dir MATCHES "\\$<" AND EXISTS "${_candidate_dir}/flatbuffers/base.h")
          set(_fb_base_h "${_candidate_dir}/flatbuffers/base.h")
          break()
        endif()
      endforeach()
    endif()
  endif()

  if (NOT _fb_base_h AND FALLBACK_SOURCE_DIR AND EXISTS "${FALLBACK_SOURCE_DIR}/include/flatbuffers/base.h")
    set(_fb_base_h "${FALLBACK_SOURCE_DIR}/include/flatbuffers/base.h")
  endif()

  if (NOT _fb_base_h)
    return()
  endif()

  file(READ "${_fb_base_h}" _base_h_content)
  string(REGEX MATCH "(^|\n)[ \t]*#[ \t]*define[ \t]+FLATBUFFERS_VERSION_MAJOR[ \t]+([0-9]+)" _ "${_base_h_content}")
  set(_hdr_major "${CMAKE_MATCH_2}")
  string(REGEX MATCH "(^|\n)[ \t]*#[ \t]*define[ \t]+FLATBUFFERS_VERSION_MINOR[ \t]+([0-9]+)" _ "${_base_h_content}")
  set(_hdr_minor "${CMAKE_MATCH_2}")
  string(REGEX MATCH "(^|\n)[ \t]*#[ \t]*define[ \t]+FLATBUFFERS_VERSION_REVISION[ \t]+([0-9]+)" _ "${_base_h_content}")
  set(_hdr_rev "${CMAKE_MATCH_2}")

  if ("${_hdr_major}" STREQUAL "" OR "${_hdr_minor}" STREQUAL "" OR "${_hdr_rev}" STREQUAL "")
    return()
  endif()
  set(_hdr_version "${_hdr_major}.${_hdr_minor}.${_hdr_rev}")

  execute_process(
    COMMAND "${FLATC_EXE}" --version
    RESULT_VARIABLE _flatc_rc
    OUTPUT_VARIABLE _flatc_stdout
    ERROR_VARIABLE _flatc_stderr
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )

  if (NOT _flatc_rc EQUAL 0)
    return()
  endif()

  set(_flatc_output "${_flatc_stdout}\n${_flatc_stderr}")
  if (_flatc_output MATCHES "flatc[ \t]+version[ \t]+([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    set(_flatc_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
  elseif (_flatc_stdout MATCHES "([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    set(_flatc_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
  elseif (_flatc_stderr MATCHES "([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    set(_flatc_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
  else()
    return()
  endif()

  if (NOT _flatc_version STREQUAL _hdr_version)
    message(FATAL_ERROR
      "FlatBuffers version mismatch: flatc (${FLATC_EXE}) is version ${_flatc_version}, "
      "but FlatBuffers headers (${_fb_base_h}) are version ${_hdr_version}. "
      "FlatBuffers requires flatc and headers to have the exact same version. "
      "To use the system FlatBuffers package (both headers and flatc), set "
      "-DSPM_FLATBUFFERS_PROVIDER=package (and omit FETCHCONTENT_SOURCE_DIR_FLATBUFFERS). "
      "Otherwise, unset SPM_FLATC_EXECUTABLE so CMake builds the matching flatc from source.")
  endif()

  message(STATUS "Verified FlatBuffers flatc (${_flatc_version}) matches headers (${_hdr_version})")
endfunction()
