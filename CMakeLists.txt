cmake_minimum_required(VERSION 3.20)
project(neural_network C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories(include)

# C Math Kernels
add_library(nn_kernels STATIC src/activation_kernels.c)
target_link_libraries(nn_kernels m)

# C++ Neuron Engine
add_library(nn_engine STATIC src/neuron.cpp)
target_link_libraries(nn_engine PUBLIC nn_kernels)

# Benchmark / Test Executable
add_executable(neural_network src/main.cpp)
target_link_libraries(neural_network PRIVATE nn_engine)
