cmake_minimum_required(VERSION 3.18)
project(FloodVisionCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# T4 / RTX 20xx = 75, RTX 30xx = 86, RTX 40xx = 89. Adjust for your lab GPU.
set(CMAKE_CUDA_ARCHITECTURES 75)

add_executable(floodvision_cuda cuda/floodvision.cu)
target_compile_options(floodvision_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
