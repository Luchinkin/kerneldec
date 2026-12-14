cmake_minimum_required(VERSION 3.25)

project(kerneldec LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

function(kerneldec_target_warnings target)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_library(kerneldec_core STATIC
    src/support/source.cc
    src/ptx/lexer.cc
    src/ptx/module_header.cc
    src/ptx/types.cc
    src/ptx/decode.cc
    src/ptx/decode/memory.cc
    src/ptx/decode/move.cc
    src/ptx/decode/special_registers.cc
    src/ptx/decode/arithmetic.cc
    src/ptx/decode/logic.cc
    src/ptx/decode/funnel.cc
    src/ptx/decode/compare.cc
    src/ptx/decode/convert.cc
    src/ptx/decode/control.cc
    src/ptx/decode/atomic.cc
    src/ptx/decode/async_copy.cc
    src/ptx/decode/cache.cc
    src/ptx/decode/pack.cc
    src/ptx/decode/mbarrier.cc
    src/ptx/decode/bulk.cc
    src/ptx/decode/bits.cc
    src/ptx/decode/tensor.cc
    src/ptx/decode/wgmma.cc
    src/ptx/decode/tcgen05.cc
    src/ptx/decode/warp.cc
    src/ptx/decode/float_arithmetic.cc
    src/ptx/decode/mixed.cc
    src/ptx/decode/half.cc
    src/ptx/decode/call.cc
    src/ptx/decode/video.cc
    src/ptx/decode/packed_integer.cc
    src/ptx/decode/stack.cc
    src/ptx/decode/texture.cc
    src/ptx/decode/surface.cc
    src/ptx/decode/cluster.cc
    src/ptx/decode/multimem.cc
    src/ptx/decode/fabric.cc
    src/ptx/decode/approximation.cc
    src/ptx/decode/legacy.cc
    src/ptx/decode/l2_hint.cc
    src/ptx/decode/trace.cc
    src/ptx/decode/sparse.cc
    src/ptx/decode/launch_control.cc
    src/ptx/module.cc
    src/ptx/target.cc
    src/ptx/instruction_table.cc
    src/ptx/lift.cc
    src/ptx/lift/memory.cc
    src/ptx/lift/move.cc
    src/ptx/lift/special_registers.cc
    src/ptx/lift/arithmetic.cc
    src/ptx/lift/logic.cc
    src/ptx/lift/funnel.cc
    src/ptx/lift/compare.cc
    src/ptx/lift/convert.cc
    src/ptx/lift/control.cc
    src/ptx/lift/atomic.cc
    src/ptx/lift/async_copy.cc
    src/ptx/lift/cache.cc
    src/ptx/lift/pack.cc
    src/ptx/lift/mbarrier.cc
    src/ptx/lift/bulk.cc
    src/ptx/lift/bits.cc
    src/ptx/lift/tensor.cc
    src/ptx/lift/wgmma.cc
    src/ptx/lift/tcgen05.cc
    src/ptx/lift/warp.cc
    src/ptx/lift/float_arithmetic.cc
    src/ptx/lift/mixed.cc
    src/ptx/lift/half.cc
    src/ptx/lift/call.cc
    src/ptx/lift/video.cc
    src/ptx/lift/packed_integer.cc
    src/ptx/lift/stack.cc
    src/ptx/lift/texture.cc
    src/ptx/lift/surface.cc
    src/ptx/lift/cluster.cc
    src/ptx/lift/multimem.cc
    src/ptx/lift/fabric.cc
    src/ptx/lift/approximation.cc
    src/ptx/lift/legacy.cc
    src/ptx/lift/l2_hint.cc
    src/ptx/lift/trace.cc
    src/ptx/lift/sparse.cc
    src/ptx/lift/launch_control.cc
    src/cuda/emit.cc
    src/cuda/structure/analysis.cc
    src/cuda/structure/control_flow.cc
    src/cuda/structure/parameters.cc
    src/cuda/structure/records.cc
    src/cuda/render/values.cc
    src/cuda/render/arithmetic.cc
    src/cuda/render/logic.cc
    src/cuda/render/funnel.cc
    src/cuda/render/compare.cc
    src/cuda/render/memory.cc
    src/cuda/render/atomic.cc
    src/cuda/render/async_copy.cc
    src/cuda/render/cache.cc
    src/cuda/render/mbarrier.cc
    src/cuda/render/bulk.cc
    src/cuda/render/bits.cc
    src/cuda/render/float_convert.cc
    src/cuda/render/tensor.cc
    src/cuda/render/wgmma.cc
    src/cuda/render/tcgen05.cc
    src/cuda/render/warp.cc
    src/cuda/render/move.cc
    src/cuda/render/float_arithmetic.cc
    src/cuda/render/mixed.cc
    src/cuda/render/half.cc
    src/cuda/render/call.cc
    src/cuda/render/video.cc
    src/cuda/render/packed_integer.cc
    src/cuda/render/stack.cc
    src/cuda/render/texture.cc
    src/cuda/render/surface.cc
    src/cuda/render/cluster.cc
    src/cuda/render/multimem.cc
    src/cuda/render/fabric.cc
    src/cuda/render/approximation.cc
    src/cuda/render/legacy.cc
    src/cuda/render/l2_hint.cc
    src/cuda/render/trace.cc
    src/cuda/render/sparse.cc
    src/cuda/render/launch_control.cc
)
add_library(kerneldec::core ALIAS kerneldec_core)
target_include_directories(kerneldec_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(kerneldec_core PUBLIC cxx_std_23)
kerneldec_target_warnings(kerneldec_core)

add_library(kerneldec_cli STATIC
    src/cli/command.cc
    src/cli/io.cc
)
target_link_libraries(kerneldec_cli PUBLIC kerneldec::core)
kerneldec_target_warnings(kerneldec_cli)

add_executable(kerneldec src/cli/main.cc)
target_link_libraries(kerneldec PRIVATE kerneldec_cli)
kerneldec_target_warnings(kerneldec)

include(CTest)
option(KERNELDEC_CUDA_TESTS "Compile freshly decompiled CUDA with NVCC" OFF)
option(KERNELDEC_GPU_TESTS "Run CUDA Driver API differential tests" OFF)
set(KERNELDEC_NVCC "" CACHE FILEPATH "NVCC executable for optional CUDA validation")
set(KERNELDEC_LEGACY_NVCC "" CACHE FILEPATH "Optional NVCC supporting compute_60 for legacy warp validation")
set(KERNELDEC_NVDISASM "" CACHE FILEPATH "Optional nvdisasm for paired machine-code checks on compile-only probes")
set(KERNELDEC_CUDA_ROOT "" CACHE PATH "CUDA SDK root for optional validation")
if(BUILD_TESTING)
    add_subdirectory(tests)
else()
    message(STATUS "CUDA compiler validation: skipped (BUILD_TESTING=OFF)")
    message(STATUS "CUDA GPU validation: skipped (BUILD_TESTING=OFF)")
endif()
