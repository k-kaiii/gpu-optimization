cmake_minimum_required(VERSION 3.24)

option(ZBUFFER_CPU_ONLY "Build without CUDA (CPU single-thread + OpenMP only)" OFF)

if(ZBUFFER_CPU_ONLY)
    project(zbuffer_bench LANGUAGES CXX)
else()
    # RTX 30-series laptop GPUs (including the 3050 Ti) are compute capability 8.6.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(zbuffer_bench LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

set(SOURCES src/main.cpp src/scene.cpp src/cpu_raster.cpp)
if(NOT ZBUFFER_CPU_ONLY)
    list(APPEND SOURCES src/gpu_raster.cu)
endif()

add_executable(zbuffer_bench ${SOURCES})
target_link_libraries(zbuffer_bench PRIVATE OpenMP::OpenMP_CXX)

if(ZBUFFER_CPU_ONLY)
    target_compile_definitions(zbuffer_bench PRIVATE ZBUFFER_CPU_ONLY)
endif()

# The CPU and GPU images must match bit-for-bit, so the host compiler must not fuse
# multiply + add into one fused multiply-add instruction (MSVC: /fp:precise does not
# contract unless /fp:contract is given; GCC and Clang need -ffp-contract=off) (the device code already uses
# explicitly rounded __fmul_rn / __fadd_rn). Optimization stays on.
if(MSVC)
    target_compile_options(zbuffer_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise>)
else()
    target_compile_options(zbuffer_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -ffp-contract=off>)
endif()
if(NOT ZBUFFER_CPU_ONLY)
    target_compile_options(zbuffer_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
endif()
