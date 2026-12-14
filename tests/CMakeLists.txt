if(KERNELDEC_GPU_TESTS AND NOT KERNELDEC_CUDA_TESTS)
    message(FATAL_ERROR "KERNELDEC_GPU_TESTS requires KERNELDEC_CUDA_TESTS=ON.")
endif()
option(KERNELDEC_FETCH_GTEST "Fetch GoogleTest when no suitable package is installed" ON)

find_package(GTest 1.17 CONFIG QUIET)
if(NOT GTest_FOUND)
    if(NOT KERNELDEC_FETCH_GTEST)
        message(FATAL_ERROR
            "Tests require GoogleTest >= 1.17. Install its CMake package and set "
            "CMAKE_PREFIX_PATH or GTest_DIR, enable KERNELDEC_FETCH_GTEST, or "
            "configure with BUILD_TESTING=OFF."
        )
    endif()

    include(FetchContent)
    set(BUILD_GMOCK OFF CACHE BOOL "Build GoogleMock" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest" FORCE)
    if(WIN32)
        set(gtest_force_shared_crt ON CACHE BOOL "Use the parent project's CRT" FORCE)
    endif()
    FetchContent_Declare(googletest
        URL https://codeload.github.com/google/googletest/zip/52eb8108c5bdec04579160ae17225d66034bd723
        URL_HASH SHA256=9a56a54ae784394ff664cd55e8f4c9a03b503ebf0cb99576321c78ab3d87ca84
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
endif()

add_library(kerneldec_semantic_probes STATIC
    semantics/probes.cc
    semantics/forms/memory.cc
    semantics/forms/memory_matrix.cc
    semantics/forms/cache.cc
    semantics/forms/pack.cc
    semantics/forms/move.cc
    semantics/forms/special_registers.cc
    semantics/forms/arithmetic.cc
    semantics/forms/logic.cc
    semantics/forms/funnel.cc
    semantics/forms/compare.cc
    semantics/forms/convert.cc
    semantics/forms/control.cc
    semantics/forms/atomic.cc
    semantics/forms/async_copy.cc
    semantics/forms/mbarrier.cc
    semantics/forms/bulk.cc
    semantics/forms/bits.cc
    semantics/forms/tensor.cc
    semantics/forms/wgmma.cc
    semantics/forms/tcgen05.cc
    semantics/forms/warp.cc
    semantics/forms/float_arithmetic.cc
    semantics/forms/mixed.cc
    semantics/forms/half.cc
    semantics/forms/call.cc
    semantics/forms/video.cc
    semantics/forms/packed_integer.cc
    semantics/forms/stack.cc
    semantics/forms/cluster.cc
    semantics/forms/multimem.cc
    semantics/forms/fabric.cc
    semantics/forms/approximation.cc
    semantics/forms/legacy.cc
    semantics/forms/l2_hint.cc
    semantics/forms/trace.cc
    semantics/forms/sparse.cc
    semantics/forms/launch_control.cc
    semantics/forms/texture.cc
    semantics/forms/surface.cc
    semantics/forms/declarations.cc
)
target_compile_features(kerneldec_semantic_probes PUBLIC cxx_std_23)
target_include_directories(kerneldec_semantic_probes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
kerneldec_target_warnings(kerneldec_semantic_probes)

add_library(kerneldec_probe_checks STATIC
    semantics/entry_opcodes.cc
    semantics/inventory.cc
    semantics/machine.cc
    semantics/memory_roundtrip.cc
)
target_link_libraries(kerneldec_probe_checks PRIVATE kerneldec::core kerneldec_semantic_probes)
target_include_directories(kerneldec_probe_checks PRIVATE "${PROJECT_SOURCE_DIR}/src")
kerneldec_target_warnings(kerneldec_probe_checks)

add_executable(kerneldec_generate_probes semantics/generate.cc)
target_link_libraries(kerneldec_generate_probes PRIVATE kerneldec_semantic_probes kerneldec_probe_checks)
kerneldec_target_warnings(kerneldec_generate_probes)

add_executable(kerneldec_tests
    support/source_test.cc
    ptx/lexer_test.cc
    ptx/module_header_test.cc
    ptx/module_test.cc
    ptx/lift_test.cc
    cuda/emit_test.cc
    cuda/constant_folding_test.cc
    cuda/indexed_test.cc
    cuda/loop_recovery_test.cc
    cuda/parameter_layout_test.cc
    cuda/readable_expression_test.cc
    cuda/records_test.cc
    cli/command_test.cc
    semantics/probes_test.cc
    semantics/inventory_test.cc
    semantics/machine_test.cc
    semantics/memory_roundtrip_test.cc
    families/special_registers_test.cc
    families/atomic_test.cc
    families/async_copy_test.cc
    families/mbarrier_test.cc
    families/bulk_test.cc
    families/bits_test.cc
    families/funnel_test.cc
    families/logic_test.cc
    families/arithmetic_test.cc
    families/float_convert_test.cc
    families/half_test.cc
    families/tensor_test.cc
    families/wgmma_test.cc
    families/tcgen05_test.cc
    families/warp_test.cc
    families/compare_test.cc
    families/memory_test.cc
    families/cache_test.cc
    families/pack_test.cc
    families/move_test.cc
    families/float_arithmetic_test.cc
    families/mixed_test.cc
    families/call_test.cc
    families/video_test.cc
    families/packed_integer_test.cc
    families/stack_test.cc
    families/cluster_test.cc
    families/multimem_test.cc
    families/fabric_test.cc
    families/approximation_test.cc
    families/legacy_test.cc
    families/l2_hint_test.cc
    families/trace_test.cc
    families/sparse_test.cc
    families/launch_control_test.cc
    families/texture_test.cc
    families/surface_test.cc
    families/control_test.cc
    families/symbols_test.cc
)
target_link_libraries(kerneldec_tests PRIVATE kerneldec_cli kerneldec_semantic_probes kerneldec_probe_checks GTest::gtest_main)
target_include_directories(kerneldec_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(kerneldec_tests PRIVATE
    KERNELDEC_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures"
)
kerneldec_target_warnings(kerneldec_tests)

include(GoogleTest)
gtest_discover_tests(kerneldec_tests DISCOVERY_MODE PRE_TEST)

# Every accepted global or generic ld/st variant needs its own probe.
add_test(NAME probe_inventory COMMAND kerneldec_generate_probes --inventory)
set_tests_properties(probe_inventory PROPERTIES TIMEOUT 900)

if(KERNELDEC_CUDA_TESTS)
    add_subdirectory(integration)
else()
    message(STATUS "CUDA compiler validation: skipped (KERNELDEC_CUDA_TESTS=OFF)")
    message(STATUS "CUDA GPU validation: skipped (KERNELDEC_GPU_TESTS=OFF)")
endif()
