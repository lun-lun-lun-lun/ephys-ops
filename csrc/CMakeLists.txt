cmake_minimum_required(VERSION 3.18)
project(ephys_ops_native LANGUAGES C)

option(EPHYS_OPS_ENABLE_OPENMP "Enable OpenMP multi-core parallelism for Stage 1 & 2" ON)
option(EPHYS_OPS_ENABLE_CUDA   "Build Stage 3b NVIDIA CUDA Gromov-Wasserstein backend" OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(ephys_ops SHARED
    ephys_artifact.c
    ephys_sort.c
)
target_compile_definitions(ephys_ops PRIVATE EPHYS_OPS_BUILD_DLL)

if(MSVC)
    target_compile_options(ephys_ops PRIVATE /O2 /arch:AVX2 /W3)
else()
    target_compile_options(ephys_ops PRIVATE -O3 -march=native -Wall -Wextra)
    target_link_libraries(ephys_ops PRIVATE m)
endif()

if(EPHYS_OPS_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        target_link_libraries(ephys_ops PRIVATE OpenMP::OpenMP_C)
    endif()
endif()

if(EPHYS_OPS_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    add_library(ephys_ops_cuda SHARED ephys_gw_cuda.cu)
    target_compile_definitions(ephys_ops_cuda PRIVATE EPHYS_OPS_BUILD_DLL)
    target_link_libraries(ephys_ops_cuda PRIVATE CUDA::cublas)
    set_target_properties(ephys_ops_cuda PROPERTIES CUDA_ARCHITECTURES "75;80;86;89;90")
endif()
