if(NOT KERNELDEC_NVCC)
    find_program(_kerneldec_nvcc NAMES nvcc
        HINTS "${KERNELDEC_CUDA_ROOT}/bin" "$ENV{CUDA_PATH}/bin"
    )
    if(NOT _kerneldec_nvcc)
        message(FATAL_ERROR
            "CUDA compiler validation requires NVCC. Set KERNELDEC_NVCC or KERNELDEC_CUDA_ROOT."
        )
    endif()
    set(KERNELDEC_NVCC "${_kerneldec_nvcc}" CACHE FILEPATH
        "NVCC executable for optional CUDA validation" FORCE
    )
endif()
if(NOT EXISTS "${KERNELDEC_NVCC}" OR IS_DIRECTORY "${KERNELDEC_NVCC}")
    message(FATAL_ERROR "KERNELDEC_NVCC must name an NVCC executable: ${KERNELDEC_NVCC}")
endif()
message(STATUS "CUDA compiler validation: enabled (${KERNELDEC_NVCC})")

if(KERNELDEC_LEGACY_NVCC STREQUAL "")
    set(_kerneldec_has_legacy_nvcc 0)
    message(STATUS "Legacy warp validation: compile only (ptxas on original PTX only; no GPU differential)")
else()
    if(NOT EXISTS "${KERNELDEC_LEGACY_NVCC}" OR IS_DIRECTORY "${KERNELDEC_LEGACY_NVCC}")
        message(FATAL_ERROR "KERNELDEC_LEGACY_NVCC must name an NVCC executable: ${KERNELDEC_LEGACY_NVCC}")
    endif()
    set(_kerneldec_has_legacy_nvcc 1)
    message(STATUS "Legacy warp validation: compute_60 (${KERNELDEC_LEGACY_NVCC})")
endif()

if(NOT KERNELDEC_NVDISASM STREQUAL "")
    if(NOT EXISTS "${KERNELDEC_NVDISASM}" OR IS_DIRECTORY "${KERNELDEC_NVDISASM}")
        message(FATAL_ERROR "KERNELDEC_NVDISASM must name an nvdisasm executable: ${KERNELDEC_NVDISASM}")
    endif()
    message(STATUS "Offline machine-code validation: enabled (${KERNELDEC_NVDISASM})")
endif()

set(_kerneldec_output_dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
set(_kerneldec_fixtures vector_add_u32 semantics_probe block_reduce_mix)
list(APPEND _kerneldec_fixtures lineinfo_calls)
list(APPEND _kerneldec_fixtures struct_params)
list(APPEND _kerneldec_fixtures struct_calls)
list(APPEND _kerneldec_fixtures legacy_storage)
list(APPEND _kerneldec_fixtures cutlass_mma cub_block_scan thrust_transform triton_masked)
list(APPEND _kerneldec_fixtures loop_shapes)
# The GPU differential links every combination of original and recompiled caller and library.
set(_kerneldec_rdc_fixtures linked_module linked_module_library)
list(APPEND _kerneldec_fixtures ${_kerneldec_rdc_fixtures})
set(_kerneldec_fixture_dir "${PROJECT_SOURCE_DIR}/tests/fixtures")

add_test(NAME cuda_compile_emitted
    COMMAND "${CMAKE_COMMAND}"
        "-DKERNELDEC_EXECUTABLE=$<TARGET_FILE:kerneldec>"
        "-DKERNELDEC_PROBE_GENERATOR=$<TARGET_FILE:kerneldec_generate_probes>"
        "-DKERNELDEC_NVCC=${KERNELDEC_NVCC}"
        "-DKERNELDEC_LEGACY_NVCC=${KERNELDEC_LEGACY_NVCC}"
        "-DKERNELDEC_NVDISASM=${KERNELDEC_NVDISASM}"
        "-DKERNELDEC_FIXTURES=${_kerneldec_fixtures}"
        "-DKERNELDEC_RDC_FIXTURES=${_kerneldec_rdc_fixtures}"
        "-DKERNELDEC_FIXTURE_DIR=${_kerneldec_fixture_dir}"
        "-DKERNELDEC_OUTPUT_DIR=${_kerneldec_output_dir}"
        "-DKERNELDEC_WINDOWS_HOST=${CMAKE_HOST_WIN32}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/compile_emitted.cmake"
)
set_tests_properties(cuda_compile_emitted PROPERTIES
    FIXTURES_SETUP kerneldec_cuda_output
    LABELS cuda
    TIMEOUT 3600
)

if(NOT KERNELDEC_GPU_TESTS)
    message(STATUS "CUDA GPU validation: skipped (KERNELDEC_GPU_TESTS=OFF)")
    return()
endif()

get_filename_component(_kerneldec_nvcc_bin "${KERNELDEC_NVCC}" DIRECTORY)
get_filename_component(_kerneldec_nvcc_root "${_kerneldec_nvcc_bin}" DIRECTORY)
find_path(KERNELDEC_CUDA_INCLUDE_DIR cuda.h
    HINTS "${KERNELDEC_CUDA_ROOT}/include" "${_kerneldec_nvcc_root}/include"
        "$ENV{CUDA_PATH}/include"
    REQUIRED
)
message(STATUS "CUDA GPU validation: enabled (headers: ${KERNELDEC_CUDA_INCLUDE_DIR}; driver/device checked at execution)")

add_executable(kerneldec_cuda_tests driver_test.cc)
target_compile_features(kerneldec_cuda_tests PRIVATE cxx_std_23)
target_include_directories(kerneldec_cuda_tests SYSTEM PRIVATE "${KERNELDEC_CUDA_INCLUDE_DIR}")
target_link_libraries(kerneldec_cuda_tests PRIVATE kerneldec_semantic_probes GTest::gtest_main ${CMAKE_DL_LIBS})
kerneldec_target_warnings(kerneldec_cuda_tests)
add_dependencies(kerneldec_cuda_tests kerneldec kerneldec_generate_probes)
foreach(fixture IN LISTS _kerneldec_fixtures)
    string(TOUPPER "${fixture}" fixture_definition)
    target_compile_definitions(kerneldec_cuda_tests PRIVATE
        KERNELDEC_${fixture_definition}_ORIGINAL_PTX="${_kerneldec_fixture_dir}/${fixture}.ptx"
        KERNELDEC_${fixture_definition}_RECOMPILED_PTX="${_kerneldec_output_dir}/${fixture}.decompiled.ptx"
    )
endforeach()
target_compile_definitions(kerneldec_cuda_tests PRIVATE
    KERNELDEC_PROBE_DIR="${_kerneldec_output_dir}"
    KERNELDEC_HAS_LEGACY_NVCC=${_kerneldec_has_legacy_nvcc}
)

add_test(NAME cuda_gpu_differential COMMAND kerneldec_cuda_tests --gtest_color=no)
set_tests_properties(cuda_gpu_differential PROPERTIES
    FIXTURES_REQUIRED kerneldec_cuda_output
    LABELS "cuda;gpu"
    SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
    TIMEOUT 3600
)
