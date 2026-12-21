cmake_minimum_required(VERSION 3.10)
project(drone_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(DRONE_GPU_ENABLE_CUDA "Build CUDA sm_53 library if nvcc is available" ON)
set(DRONE_CUDA_ARCH "sm_53" CACHE STRING "Target CUDA arch (sm_53 = Jetson Nano Tegra X1 Maxwell)")

set(KERNEL_E_SOURCES
    src/icp_cpu.cpp
    src/gridmap_cpu.cpp
)

set(CPU_SOURCES
    src/common_cpu.cpp
    src/ir_tone_cpu.cpp
    src/csm_cpu.cpp
    src/depth_cpu.cpp
    src/belly_cpu.cpp
    ${KERNEL_E_SOURCES}
)

add_library(drone_gpu_cpu SHARED ${CPU_SOURCES})
target_include_directories(drone_gpu_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(drone_gpu_cpu PRIVATE
    -O3 -Wall -Wextra -Werror -fno-math-errno
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    target_compile_options(drone_gpu_cpu PRIVATE -mcpu=cortex-a57 -ftree-vectorize)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(drone_gpu_cpu PRIVATE -march=native -ftree-vectorize)
endif()
target_link_libraries(drone_gpu_cpu PRIVATE m)

set_target_properties(drone_gpu_cpu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(DRONE_GPU_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 14)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        set(CUDA_SOURCES
            src/ir_tone_cuda.cu
            src/csm_cuda.cu
            src/depth_cuda.cu
            src/belly_cuda.cu
            ${KERNEL_E_SOURCES}
        )

        add_library(drone_gpu_cuda SHARED ${CUDA_SOURCES})
        target_include_directories(drone_gpu_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
            set(DRONE_NVCC_HOST_FLAGS "-fPIC,-O3,-Wall,-Wextra,-mcpu=cortex-a57")
            target_compile_options(drone_gpu_cuda PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fno-math-errno -mcpu=cortex-a57 -ftree-vectorize>
            )
        else()
            set(DRONE_NVCC_HOST_FLAGS "-fPIC,-O3,-Wall,-Wextra")
            target_compile_options(drone_gpu_cuda PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fno-math-errno -ftree-vectorize>
            )
        endif()
        target_compile_options(drone_gpu_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-arch=${DRONE_CUDA_ARCH} -O3 --use_fast_math -Xcompiler ${DRONE_NVCC_HOST_FLAGS}>
        )
        set_target_properties(drone_gpu_cuda PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            CUDA_SEPARABLE_COMPILATION OFF
        )
        message(STATUS "drone_gpu: CUDA enabled (arch=${DRONE_CUDA_ARCH}, compiler=${CMAKE_CUDA_COMPILER})")
    else()
        message(STATUS "drone_gpu: nvcc not found; building libdrone_gpu_cpu.so only")
    endif()
endif()
