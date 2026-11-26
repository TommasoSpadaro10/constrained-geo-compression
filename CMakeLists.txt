cmake_minimum_required(VERSION 3.20)
project(neural_network C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Abilita ottimizzazioni HPC e istruzioni hardware x86_64 (AVX2, FMA, BMI2)
include(CheckCCompilerFlag)
check_c_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
if(COMPILER_SUPPORTS_AVX2)
    add_compile_options(-O3 -mavx2 -mfma -mbmi2)
endif()

include_directories(include)

# C Math, Space-Filling & Implicit Operator Kernels
add_library(nn_kernels STATIC
    src/activation_kernels.c
    src/space_filling_kernels.c
    src/implicit_operators_kernels.c
    src/router_kernels.c
    src/neural_inference_kernels.c
)
target_link_libraries(nn_kernels PUBLIC m)

# C++ Neuron & Scientific Engine
add_library(nn_engine STATIC src/neuron.cpp)
# NOTE: src/constrained_solver.cpp deve essere creato separatamente
target_link_libraries(nn_engine PUBLIC nn_kernels)

# Main Executable
add_executable(neural_network src/main.cpp)
target_link_libraries(neural_network PRIVATE nn_engine)

# QA Verification & Benchmark Suite (CTest)
enable_testing()
add_executable(test_milestones tests/test_milestones.cpp)
target_link_libraries(test_milestones PRIVATE nn_engine)
add_test(NAME MilestoneVerificationSuite COMMAND test_milestones)
