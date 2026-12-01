cmake_minimum_required(VERSION 3.24)
project(RHENIUM VERSION 1.0.0 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_definitions(-DRHENIUM_VERSION_STRING="RHENIUM v1.0")
add_definitions(-DRHEN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

enable_testing()

# Authoritative C-ABI boundary header
add_library(rhen_c_abi INTERFACE)
target_include_directories(rhen_c_abi INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
)

# Block 2: rhen_core (16KB Bit-Plane Format + Metal 3 LUT-GEMM + MTLIOCommandQueue + White-Box Probes)
add_library(rhen_core STATIC
    rhen_core/src/rhen_c_abi_anchor.c
    rhen_core/bitplane_format/rhen_bitplane.cpp
    rhen_core/metal_lut_kernels/metal_lut_engine.mm
    rhen_core/async_refiner/nvme_io_streamer.mm
    rhen_core/whitebox_probes/whitebox_probes.cpp
)
target_include_directories(rhen_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core
)
target_compile_options(rhen_core PRIVATE -O3 -fobjc-arc)
target_link_libraries(rhen_core PUBLIC
    "-framework Foundation"
    "-framework Metal"
    "-framework Accelerate"
)

# Block 2 Hardware & Unit Test Suite (CTest)
add_executable(test_rhen_core rhen_core/tests/test_rhen_core.cpp)
target_link_libraries(test_rhen_core PRIVATE rhen_core)
add_test(NAME block2_rhen_core_tests COMMAND test_rhen_core)

# Block 2 Live Apple Silicon M3 Pro Benchmark Runner
add_executable(block2_rhen_core_bench benchmarks/block2_rhen_core_bench.cpp)
target_link_libraries(block2_rhen_core_bench PRIVATE rhen_core)
