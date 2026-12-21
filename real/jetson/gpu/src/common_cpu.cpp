/*
 * common_cpu.cpp - CPU backend introspection & lifecycle for libdrone_gpu_cpu.so
 */
#include "drone_gpu_api.h"
#include <cstdio>
#include <cstring>

extern "C" {

int drone_gpu_abi_version(void) {
    return DRONE_GPU_ABI_VERSION;
}

uint32_t drone_gpu_capabilities(void) {
    uint32_t caps = DRONE_CAP_CPU_CPP;
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
    caps |= DRONE_CAP_NEON;
#endif
#if defined(__AVX2__)
    caps |= DRONE_CAP_AVX2;
#endif
#if defined(_OPENMP)
    caps |= DRONE_CAP_OPENMP;
#endif
    return caps;
}

const char* drone_gpu_backend_name(void) {
    return "cpp_cpu";
}

int drone_gpu_device_info(char* name_buf, int name_buf_len,
                          int* cc_major, int* cc_minor,
                          int* sm_count, size_t* total_mem_bytes) {
    if (name_buf && name_buf_len > 0) {
        const char* label = "CPU C++14";
#if defined(__aarch64__)
        label = "ARM64 Cortex-A57 C++14/NEON";
#elif defined(__AVX2__)
        label = "x86_64 C++14/AVX2";
#endif
        std::snprintf(name_buf, static_cast<size_t>(name_buf_len), "%s", label);
    }
    if (cc_major) *cc_major = 0;
    if (cc_minor) *cc_minor = 0;
    if (sm_count) *sm_count = 0;
    if (total_mem_bytes) *total_mem_bytes = 0;
    return 0;
}

int drone_gpu_shutdown(void) {
    return 0;
}

}  // extern "C"
