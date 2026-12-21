# Standalone Makefile for real/jetson/gpu/ (laptop x86_64 or Jetson Nano aarch64/sm_53)
# Targets:
#   make cpu   -> libdrone_gpu_cpu.so  (C++14 + NEON/AVX2, zero CUDA dependency)
#   make cuda  -> libdrone_gpu_cuda.so (CUDA 10.2, -arch=sm_53 for Jetson Nano Maxwell + Kernel E C++14)
#   make all   -> builds cpu, and cuda automatically if nvcc is present
#   make clean -> removes build artifacts

CXX      ?= g++
NVCC     ?= $(shell which nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc))
ARCH     := $(shell uname -m)
CUDA_ARCH ?= sm_53

INCFLAGS := -Iinclude
CXXFLAGS := -std=c++14 -O3 -fPIC -Wall -Wextra -Werror -fno-math-errno -ftree-vectorize
ifeq ($(ARCH),aarch64)
  CXXFLAGS += -mcpu=cortex-a57
  NVCC_HOST_FLAGS := -fPIC,-O3,-Wall,-Wextra,-mcpu=cortex-a57
else ifeq ($(ARCH),x86_64)
  CXXFLAGS += -march=native
  NVCC_HOST_FLAGS := -fPIC,-O3,-Wall,-Wextra
else
  NVCC_HOST_FLAGS := -fPIC,-O3,-Wall,-Wextra
endif

NVCCFLAGS := -std=c++14 -arch=$(CUDA_ARCH) -O3 --use_fast_math -Xcompiler $(NVCC_HOST_FLAGS)

KERNEL_E_SRCS := src/icp_cpu.cpp src/gridmap_cpu.cpp
CPU_SRCS      := src/common_cpu.cpp src/ir_tone_cpu.cpp src/csm_cpu.cpp src/depth_cpu.cpp src/belly_cpu.cpp $(KERNEL_E_SRCS)
CUDA_SRCS     := src/ir_tone_cuda.cu src/csm_cuda.cu src/depth_cuda.cu src/belly_cuda.cu $(KERNEL_E_SRCS)

CPU_LIB   := libdrone_gpu_cpu.so
CUDA_LIB  := libdrone_gpu_cuda.so

.PHONY: all cpu cuda clean

all: cpu
ifneq ($(strip $(NVCC)),)
	$(MAKE) cuda
else
	@echo "[drone_gpu] nvcc not found; built $(CPU_LIB) only (CUDA skipped)"
endif

cpu: $(CPU_LIB)

$(CPU_LIB): $(CPU_SRCS) include/drone_gpu_api.h
	$(CXX) $(CXXFLAGS) $(INCFLAGS) -shared -o $@ $(CPU_SRCS) -lm

cuda: $(CUDA_LIB)

$(CUDA_LIB): $(CUDA_SRCS) include/drone_gpu_api.h src/cuda_common.cuh
	@test -n "$(NVCC)" || { echo "ERROR: nvcc not found (expected /usr/local/cuda/bin/nvcc on Jetson Nano)"; exit 1; }
	$(NVCC) $(NVCCFLAGS) $(INCFLAGS) --shared -o $@ $(CUDA_SRCS) -lcudart

clean:
	rm -f $(CPU_LIB) $(CUDA_LIB)
