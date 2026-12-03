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

# Compute exact LOC of rhen_verify/ Zero-AI TCB at configure time (matches `wc -l`, strictly < 1,500 LOC)
file(GLOB RHEN_VERIFY_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/rhen_verify/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/rhen_verify/*.cpp"
)
set(RHEN_VERIFY_TOTAL_LOC 0)
foreach(VF ${RHEN_VERIFY_SOURCES})
    file(READ "${VF}" VF_CONTENT)
    string(REGEX MATCHALL "\n" VF_NEWLINES "${VF_CONTENT}")
    list(LENGTH VF_NEWLINES VF_LEN)
    math(EXPR RHEN_VERIFY_TOTAL_LOC "${RHEN_VERIFY_TOTAL_LOC} + ${VF_LEN}")
endforeach()
if(RHEN_VERIFY_TOTAL_LOC GREATER_EQUAL 1500)
    message(FATAL_ERROR "rhen_verify TCB exceeded 1,500 LOC ceiling (${RHEN_VERIFY_TOTAL_LOC} lines)!")
endif()

# Optional Z3 C-API auto-detection for symbolic_engine
find_path(Z3_INCLUDE_DIR NAMES z3.h PATHS /opt/homebrew/include /usr/local/include)
find_library(Z3_LIBRARY NAMES z3 PATHS /opt/homebrew/lib /usr/local/lib)

# Audited NIST Post-Quantum Cryptography (liboqs: FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA)
find_path(OQS_INCLUDE_DIR NAMES oqs/oqs.h
    PATHS
        "${CMAKE_CURRENT_SOURCE_DIR}/build/third_party/liboqs/include"
        /opt/homebrew/opt/liboqs/include
        /opt/homebrew/include
        /usr/local/opt/liboqs/include
        /usr/local/include
)
find_library(OQS_LIBRARY NAMES oqs
    PATHS
        "${CMAKE_CURRENT_SOURCE_DIR}/build/third_party/liboqs/lib"
        /opt/homebrew/opt/liboqs/lib
        /opt/homebrew/lib
        /usr/local/opt/liboqs/lib
        /usr/local/lib
)
if(NOT OQS_INCLUDE_DIR OR NOT OQS_LIBRARY)
    message(FATAL_ERROR "liboqs not found! Required for RHENIUM v1.0 NIST PQC (ML-KEM-768, ML-DSA-65, SLH-DSA).")
endif()
get_filename_component(OQS_LIBRARY_DIR "${OQS_LIBRARY}" DIRECTORY)

add_library(rhen_pqc SHARED
    rhen_pqc/rhen_pqc.cpp
)
target_include_directories(rhen_pqc PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/rhen_pqc"
    "${OQS_INCLUDE_DIR}"
)
target_compile_options(rhen_pqc PRIVATE -O3)
target_link_libraries(rhen_pqc PUBLIC "${OQS_LIBRARY}")
set_target_properties(rhen_pqc PROPERTIES
    BUILD_RPATH "${OQS_LIBRARY_DIR}"
    INSTALL_RPATH "${OQS_LIBRARY_DIR}"
)

# Authoritative C-ABI boundary header
add_library(rhen_c_abi INTERFACE)
target_include_directories(rhen_c_abi INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
)

# Die 2: Reference-counted 16KB Copy-on-Write Paged KV-Tree
add_library(rhen_kv_tree STATIC
    rhen_core/ir_vm/cow_kv_tree.cpp
)
target_include_directories(rhen_kv_tree PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core
)
target_compile_options(rhen_kv_tree PRIVATE -O3)

# Block 3 Die 4: Pure In-Process C++20 Symbolic Engine (PDA Masker + E-Graph/CDCL/CEGIS + Skill Vault)
add_library(symbolic_engine STATIC
    symbolic_engine/pda_masker/pda_logit_masker.cpp
    symbolic_engine/cegis_egraph/cegis_egraph.cpp
    symbolic_engine/skill_vault/skill_vault.cpp
)
target_include_directories(symbolic_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/symbolic_engine
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core
)
target_compile_options(symbolic_engine PRIVATE -O3)
target_link_libraries(symbolic_engine PUBLIC rhen_kv_tree)
if(Z3_INCLUDE_DIR AND Z3_LIBRARY)
    target_compile_definitions(symbolic_engine PUBLIC RHEN_HAS_Z3=1)
    target_include_directories(symbolic_engine PUBLIC ${Z3_INCLUDE_DIR})
    target_link_libraries(symbolic_engine PUBLIC ${Z3_LIBRARY})
endif()

# Block 2 + Block 3: rhen_core (16KB Bit-Plane + Metal 3 LUT-GEMM v2 + Hybrid NVMe + White-Box Probes + RHEN-IR SSA VM)
add_library(rhen_core STATIC
    rhen_core/src/rhen_c_abi_anchor.c
    rhen_core/bitplane_format/rhen_bitplane.cpp
    rhen_core/metal_lut_kernels/metal_lut_engine.mm
    rhen_core/async_refiner/nvme_io_streamer.mm
    rhen_core/whitebox_probes/whitebox_probes.cpp
    rhen_core/ir_vm/rhen_ir_vm.cpp
)
target_include_directories(rhen_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core
    ${CMAKE_CURRENT_SOURCE_DIR}/symbolic_engine
)
target_compile_options(rhen_core PRIVATE -O3 -fobjc-arc)
target_link_libraries(rhen_core PUBLIC
    rhen_kv_tree
    symbolic_engine
    "-framework Foundation"
    "-framework Metal"
    "-framework Accelerate"
)

# Block 5 (G3): 3D Vertical Stacked Evolutionary Model C++20/C-ABI Hook (librhen_stack.dylib)
add_library(rhen_stack SHARED
    rhen_stack/rhen_vertical_stack.cpp
)
target_include_directories(rhen_stack PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_stack
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core
)
target_compile_options(rhen_stack PRIVATE -O3)
target_link_libraries(rhen_stack PUBLIC rhen_core)

# Block 3 Die 5: Zero-AI Formal Verifier Microkernel (< 1,500 LOC Pure C++20 — ZERO AI/Metal/Network libs)
add_library(rhen_verifier_lib STATIC
    rhen_verify/rhen_verifier.cpp
)
target_include_directories(rhen_verifier_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_verify
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
)
target_compile_options(rhen_verifier_lib PRIVATE -O3)
target_compile_definitions(rhen_verifier_lib PUBLIC RHEN_VERIFY_TCB_LOC=${RHEN_VERIFY_TOTAL_LOC})

add_executable(rhen-verify
    rhen_verify/main.cpp
)
target_compile_options(rhen-verify PRIVATE -O3)
target_compile_definitions(rhen-verify PRIVATE RHEN_VERIFY_TCB_LOC=${RHEN_VERIFY_TOTAL_LOC})
target_link_libraries(rhen-verify PRIVATE rhen_verifier_lib)

# Block 2 Hardware & Unit Test Suite (CTest)
add_executable(test_rhen_core rhen_core/tests/test_rhen_core.cpp)
target_link_libraries(test_rhen_core PRIVATE rhen_core)
add_test(NAME block2_rhen_core_tests COMMAND test_rhen_core)

# Block 3 VM, Symbolic Engine & Adversarial rhen-verify Test Suite (CTest)
add_executable(test_block3_and_verify tests/test_block3_and_verify.cpp)
target_compile_definitions(test_block3_and_verify PRIVATE
    RHEN_VERIFY_BIN_PATH="$<TARGET_FILE:rhen-verify>"
    RHEN_VERIFY_TCB_LOC=${RHEN_VERIFY_TOTAL_LOC}
)
target_link_libraries(test_block3_and_verify PRIVATE rhen_core rhen_verifier_lib)
add_test(NAME block3_vm_symbolic_and_verify_tests COMMAND test_block3_and_verify)

# P0.5 NIST Post-Quantum Cryptography Test Suite (CTest) & Live M3 Pro Benchmark Runner
add_executable(test_rhen_pqc rhen_pqc/tests/test_rhen_pqc.cpp)
target_link_libraries(test_rhen_pqc PRIVATE rhen_pqc)
set_target_properties(test_rhen_pqc PROPERTIES BUILD_RPATH "${OQS_LIBRARY_DIR}")
add_test(NAME p0_5_rhen_pqc_nist_tests COMMAND test_rhen_pqc)

add_executable(pqc_m3_pro_bench benchmarks/pqc_m3_pro_bench.cpp)
target_link_libraries(pqc_m3_pro_bench PRIVATE rhen_pqc)
set_target_properties(pqc_m3_pro_bench PROPERTIES BUILD_RPATH "${OQS_LIBRARY_DIR}")

# Block 2 Live Apple Silicon M3 Pro Benchmark Runner
add_executable(block2_rhen_core_bench benchmarks/block2_rhen_core_bench.cpp)
target_link_libraries(block2_rhen_core_bench PRIVATE rhen_core)

# Block 3 Live Apple Silicon M3 Pro Benchmark Runner
add_executable(block3_vm_and_verify_bench benchmarks/block3_vm_and_verify_bench.cpp)
target_compile_definitions(block3_vm_and_verify_bench PRIVATE
    RHEN_VERIFY_BIN_PATH="$<TARGET_FILE:rhen-verify>"
    RHEN_VERIFY_TCB_LOC=${RHEN_VERIFY_TOTAL_LOC}
)
target_link_libraries(block3_vm_and_verify_bench PRIVATE rhen_core rhen_verifier_lib)
