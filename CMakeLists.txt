cmake_minimum_required(VERSION 3.24)
project(RHENIUM VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_definitions(-DRHENIUM_VERSION_STRING="RHENIUM v1.0")

# Block 1 exports the authoritative C-ABI boundary header for Swift 6 & C++20 interop.
# Blocks 2-4 link rhen_core, symbolic_engine, rhen-verify (<1,500 LOC Zero-AI TCB), and self_heal.
add_library(rhen_c_abi INTERFACE)
target_include_directories(rhen_c_abi INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/rhen_core/include
)
