cmake_minimum_required(VERSION 3.20)
project(neural_network C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release build if not specified, and always enable -O3 for non-Debug builds
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

add_compile_options($<$<NOT:$<CONFIG:Debug>>:-O3>)

# Explicitly probe x86_64 hardware extensions (AVX2, FMA, BMI2)
include(CheckCCompilerFlag)
check_c_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
check_c_compiler_flag("-mfma"  COMPILER_SUPPORTS_FMA)
check_c_compiler_flag("-mbmi2" COMPILER_SUPPORTS_BMI2)

if(COMPILER_SUPPORTS_AVX2)
    add_compile_options(-mavx2)
endif()
if(COMPILER_SUPPORTS_FMA)
    add_compile_options(-mfma)
endif()
if(COMPILER_SUPPORTS_BMI2)
    add_compile_options(-mbmi2)
endif()

include_directories(include)

# Optional OpenMP multi-threading for Compute-Bound Conv1D/Conv2D & Batched GEMM kernels
find_package(OpenMP)

# Compile C11 kernels once as PIC object files and reuse in STATIC + SHARED targets
add_library(nn_kernels_obj OBJECT
    src/activation_kernels.c
    src/space_filling_kernels.c
    src/implicit_operators_kernels.c
    src/router_kernels.c
    src/neural_inference_kernels.c
)
set_target_properties(nn_kernels_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(nn_kernels_obj PRIVATE NN_DEFAULT_HW_PROFILE_PATH="${CMAKE_SOURCE_DIR}/models/hw_profile.json")
if(OpenMP_C_FOUND)
    target_link_libraries(nn_kernels_obj PRIVATE OpenMP::OpenMP_C)
endif()

# C Math, Space-Filling & Implicit Operator Kernels (STATIC)
add_library(nn_kernels STATIC $<TARGET_OBJECTS:nn_kernels_obj>)
target_link_libraries(nn_kernels PUBLIC m)
if(OpenMP_C_FOUND)
    target_link_libraries(nn_kernels PUBLIC OpenMP::OpenMP_C)
endif()

# Shared library for Python ctypes / PyTorch autograd bridge (SHARED)
add_library(nn_kernels_shared SHARED $<TARGET_OBJECTS:nn_kernels_obj>)
target_link_libraries(nn_kernels_shared PUBLIC m)
if(OpenMP_C_FOUND)
    target_link_libraries(nn_kernels_shared PUBLIC OpenMP::OpenMP_C)
endif()

# C++ Neuron, Constrained Solver & Scientific Engine
add_library(nn_engine STATIC
    src/neuron.cpp
    src/constrained_solver.cpp
)
target_link_libraries(nn_engine PUBLIC nn_kernels)
if(OpenMP_CXX_FOUND)
    target_link_libraries(nn_engine PUBLIC OpenMP::OpenMP_CXX)
endif()

# Main Executable
add_executable(neural_network src/main.cpp)
target_link_libraries(neural_network PRIVATE nn_engine)

# QA Verification & Benchmark Suite (CTest)
enable_testing()
add_executable(test_milestones tests/test_milestones.cpp)
target_link_libraries(test_milestones PRIVATE nn_engine)
add_test(NAME MilestoneVerificationSuite COMMAND test_milestones)

# Milestone 5: Use-Case Benchmarks
add_executable(bench_tomography benchmarks/01_static_tomography/bench_tomography.cpp)
target_link_libraries(bench_tomography PRIVATE nn_engine)
add_test(NAME BenchmarkStaticTomography COMMAND bench_tomography)

add_executable(bench_drone_swarm benchmarks/02_drone_swarm_mapping/bench_drone_swarm.cpp)
target_link_libraries(bench_drone_swarm PRIVATE nn_engine)
add_test(NAME BenchmarkDroneSwarmMapping COMMAND bench_drone_swarm)

add_executable(bench_roofline benchmarks/03_roofline_profiler/bench_roofline.cpp)
target_link_libraries(bench_roofline PRIVATE nn_engine)
add_test(NAME BenchmarkRooflineProfiler COMMAND bench_roofline)

add_executable(bench_wine_inference benchmarks/04_wine_inference/bench_wine_inference.cpp)
target_link_libraries(bench_wine_inference PRIVATE nn_engine)
add_test(NAME BenchmarkWineInference COMMAND bench_wine_inference)

find_package(ZLIB)
find_library(ZSTD_LIB NAMES zstd)
if(ZLIB_FOUND AND ZSTD_LIB)
    add_executable(bench_octomap_swarm benchmarks/05_real_octomap_swarm/bench_octomap_swarm.cpp)
    target_link_libraries(bench_octomap_swarm PRIVATE nn_engine ZLIB::ZLIB ${ZSTD_LIB})
    add_test(NAME BenchmarkRealOctoMapSwarm COMMAND bench_octomap_swarm)
endif()

# Optional Third-Party DOE Benchmark (Official LLNL ZFP + Argonne SZ3 on SDRBench Hurricane-ISABEL)
set(TP_INSTALL_DIR "${CMAKE_SOURCE_DIR}/third_party/install")
find_path(ZFP_INCLUDE_DIR NAMES zfp.h PATHS "${TP_INSTALL_DIR}/include")
find_path(SZ3_INCLUDE_DIR NAMES SZ3/api/sz.hpp PATHS "${TP_INSTALL_DIR}/include")
find_library(ZFP_LIB NAMES zfp PATHS "${TP_INSTALL_DIR}/lib" "${TP_INSTALL_DIR}/lib64")
if(ZFP_INCLUDE_DIR AND SZ3_INCLUDE_DIR AND ZFP_LIB AND ZSTD_LIB)
    add_executable(bench_sdrbench benchmarks/06_sdrbench_third_party/bench_sdrbench.cpp)
    target_include_directories(bench_sdrbench PRIVATE "${ZFP_INCLUDE_DIR}" "${SZ3_INCLUDE_DIR}")
    target_link_libraries(bench_sdrbench PRIVATE nn_engine "${ZFP_LIB}" "${ZSTD_LIB}")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(bench_sdrbench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME BenchmarkSDRBenchThirdParty COMMAND bench_sdrbench)
endif()


# Decode-variant experiment harness (evaluates one CNNW v6 weight file on the fixed decode-eval dataset vs ZFP + linear baseline)
if(ZFP_INCLUDE_DIR AND ZFP_LIB)
    add_executable(bench_decode_variant benchmarks/07_decode_variants/bench_decode_variant.cpp)
    target_include_directories(bench_decode_variant PRIVATE "${ZFP_INCLUDE_DIR}")
    target_link_libraries(bench_decode_variant PRIVATE nn_engine "${ZFP_LIB}")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(bench_decode_variant PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# Clinical Medical MRI Benchmark (Stanford Raw Complex k-Space Acceleration + IXI 3D Brain Volumetric Compression vs ZFP/SZ3/OpenJPEG/Zstd)
find_path(OPENJPEG_INCLUDE_DIR NAMES openjpeg.h PATHS "${TP_INSTALL_DIR}/include/openjpeg-2.5" "${TP_INSTALL_DIR}/include")
find_library(OPENJPEG_LIB NAMES openjp2 PATHS "${TP_INSTALL_DIR}/lib" "${TP_INSTALL_DIR}/lib64")
if(ZFP_INCLUDE_DIR AND SZ3_INCLUDE_DIR AND ZFP_LIB AND ZSTD_LIB)
    add_executable(bench_medical_mri benchmarks/08_medical_mri/bench_medical_mri.cpp)
    target_include_directories(bench_medical_mri PRIVATE "${ZFP_INCLUDE_DIR}" "${SZ3_INCLUDE_DIR}")
    target_link_libraries(bench_medical_mri PRIVATE nn_engine "${ZFP_LIB}" "${ZSTD_LIB}")
    if(OPENJPEG_INCLUDE_DIR AND OPENJPEG_LIB)
        target_include_directories(bench_medical_mri PRIVATE "${OPENJPEG_INCLUDE_DIR}")
        target_link_libraries(bench_medical_mri PRIVATE "${OPENJPEG_LIB}")
        target_compile_definitions(bench_medical_mri PRIVATE CGC_HAVE_OPENJPEG=1 OPJ_STATIC=1)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(bench_medical_mri PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(EXISTS "${CMAKE_SOURCE_DIR}/benchmarks/08_medical_mri/medical_mri_heldout.bin")
        add_test(NAME BenchmarkMedicalMRI COMMAND bench_medical_mri --ctest-fast)
    endif()

    if(EXISTS "${CMAKE_SOURCE_DIR}/benchmarks/09_mri_variants/bench_mri_variant.cpp")
        add_executable(bench_mri_variant benchmarks/09_mri_variants/bench_mri_variant.cpp)
        target_include_directories(bench_mri_variant PRIVATE "${ZFP_INCLUDE_DIR}")
        target_link_libraries(bench_mri_variant PRIVATE nn_engine "${ZFP_LIB}")
        if(OPENJPEG_INCLUDE_DIR AND OPENJPEG_LIB)
            target_include_directories(bench_mri_variant PRIVATE "${OPENJPEG_INCLUDE_DIR}")
            target_link_libraries(bench_mri_variant PRIVATE "${OPENJPEG_LIB}")
            target_compile_definitions(bench_mri_variant PRIVATE CGC_HAVE_OPENJPEG=1 OPJ_STATIC=1)
        endif()
        if(OpenMP_CXX_FOUND)
            target_link_libraries(bench_mri_variant PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()
endif()
