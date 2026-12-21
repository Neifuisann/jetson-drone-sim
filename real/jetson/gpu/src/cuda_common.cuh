/*
 * cuda_common.cuh - Tegra X1 Maxwell (sm_53, CUDA 10.2) memory, stream, error & lifecycle helpers.
 *
 * Key architectural rules for Jetson Nano (Tegra X1, GM20B, sm_53, 4 GB LPDDR4):
 *   1. sm_53 has NO hardware I/O cache coherency (added in Xavier sm_72+).
 *      - Use cudaMalloc (device memory -> 256 KB L2 + 48 KB/SM __ldg() read-only cache)
 *        for any multi-read / random-access table (CSM distance LUT, BnB pyramids,
 *        CLAHE tile CDFs, depth histograms) AND for ALL atomic counters/reductions!
 *      - NEVER issue atomicAdd/atomicMin/atomicMax on cudaHostAllocMapped pointers on sm_53:
 *        mapped-host atomics bypass L2 and serialize across uncached LPDDR4 transactions.
 *      - Use cudaHostAllocMapped ONLY for streaming single-pass read-once/write-once
 *        buffers, always paired with explicit cudaStreamSynchronize before CPU access.
 *      - NEVER use cudaMallocManaged on sm_53 (page-fault storms under CUDA 10.2).
 *   2. Dedicated per-module non-blocking cudaStream_t avoids serializing against TensorRT
 *      or other perception modules and eliminates cross-module stream races.
 *   3. NEVER invoke cudaFree / cudaFreeHost / cudaStreamDestroy from C++ function-local static
 *      destructors during __cxa_finalize (libcudart may already be unloaded on L4T R32.7.1 /
 *      CUDA 10.2). Allocate module workspaces as leaky heap singletons and register explicit
 *      cleanup hooks invoked only by drone_gpu_shutdown().
 *   4. Always check cudaGetLastError() after every kernel launch and guard sm_53 hardware
 *      grid limits (maxGridSize.y == 65535).
 */
#ifndef DRONE_CUDA_COMMON_CUH
#define DRONE_CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#define DRONE_SM53_MAX_GRID_Y 65535
#define DRONE_SM53_MAX_GRID_Z 65535

#define DRONE_CUDA_CHECK(call)                                                     \
    do {                                                                           \
        cudaError_t _err = (call);                                                 \
        if (_err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "drone_gpu CUDA error %s:%d: %s\n",               \
                         __FILE__, __LINE__, cudaGetErrorString(_err));            \
            return -1;                                                             \
        }                                                                          \
    } while (0)

#define DRONE_CUDA_CHECK_LAUNCH()                                                  \
    do {                                                                           \
        cudaError_t _lerr = cudaGetLastError();                                    \
        if (_lerr != cudaSuccess) {                                                \
            std::fprintf(stderr, "drone_gpu CUDA launch error %s:%d: %s\n",        \
                         __FILE__, __LINE__, cudaGetErrorString(_lerr));           \
            return -1;                                                             \
        }                                                                          \
    } while (0)

namespace drone_cuda {

/* Portable host/device finiteness check (works on CUDA 10.2 sm_53 + host g++ -std=c++14). */
#ifdef __CUDA_ARCH__
__device__ inline bool d_isfinite(float x) {
    return ::isfinite(x) != 0;
}
#else
inline bool d_isfinite(float x) {
    return std::isfinite(x);
}
#endif

/* RAII guard ensuring cudaStreamSynchronize(stream) runs before returning on ANY error path
 * after async copies or kernel launches have been enqueued on `stream`. */
struct StreamErrorSyncGuard {
    cudaStream_t stream;
    bool active;

    explicit StreamErrorSyncGuard(cudaStream_t s) : stream(s), active(true) {}
    void disarm() { active = false; }
    ~StreamErrorSyncGuard() {
        if (active) {
            (void)cudaStreamSynchronize(stream);
        }
    }
};

/* Reusable grow-only device buffer (cudaMalloc -> L2 + __ldg() cached on sm_53) */
template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    ~DeviceBuf() { release(); }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }

    cudaError_t ensure(size_t n) {
        if (n <= cap && ptr != nullptr) return cudaSuccess;
        release();
        if (n == 0) return cudaSuccess;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T));
        if (err == cudaSuccess) cap = n;
        return err;
    }
};

/* Reusable grow-only zero-copy mapped pinned buffer for single-pass streaming (NO atomics!) */
template <typename T>
struct MappedStreamBuf {
    T* h_ptr = nullptr;
    T* d_ptr = nullptr;
    size_t cap = 0;

    ~MappedStreamBuf() { release(); }

    void release() {
        if (h_ptr) {
            cudaFreeHost(h_ptr);
            h_ptr = nullptr;
            d_ptr = nullptr;
            cap = 0;
        }
    }

    cudaError_t ensure(size_t n) {
        if (n <= cap && h_ptr != nullptr) return cudaSuccess;
        release();
        if (n == 0) return cudaSuccess;
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&h_ptr),
                                        n * sizeof(T),
                                        cudaHostAllocMapped);
        if (err != cudaSuccess) {
            h_ptr = nullptr;
            return err;
        }
        err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptr), h_ptr, 0);
        if (err != cudaSuccess) {
            cudaFreeHost(h_ptr);
            h_ptr = nullptr;
            d_ptr = nullptr;
            return err;
        }
        cap = n;
        return cudaSuccess;
    }
};

/* Reusable grow-only pinned host staging buffer (for async H2D / D2H summary transfers) */
template <typename T>
struct PinnedHostBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    ~PinnedHostBuf() { release(); }

    void release() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }

    cudaError_t ensure(size_t n) {
        if (n <= cap && ptr != nullptr) return cudaSuccess;
        release();
        if (n == 0) return cudaSuccess;
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr),
                                        n * sizeof(T),
                                        cudaHostAllocDefault);
        if (err == cudaSuccess) cap = n;
        else ptr = nullptr;
        return err;
    }
};

/* Ensure cudaDeviceMapHost is requested once before primary context creation.
 * If another library (e.g. TensorRT) already initialized the context, clear
 * cudaErrorSetOnActiveProcess so it never leaks into later cudaGetLastError() checks. */
inline void init_device_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        // Let ROS and the capture thread run while this thread waits for the GPU.
        cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync);
        (void)cudaGetLastError();
    });
}

/* Per-module dedicated non-blocking stream (held inside heap-allocated leaky workspace). */
struct ModuleStream {
    cudaStream_t s = nullptr;

    cudaStream_t get() {
        if (!s) {
            init_device_once();
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();
                s = nullptr;
            }
        }
        return s;
    }

    void release() {
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
            (void)cudaGetLastError();
            s = nullptr;
        }
    }
};

/* Explicit shutdown registry (heap-allocated so it never runs during __cxa_finalize). */
typedef void (*ShutdownFn)(void);

struct ShutdownRegistry {
    std::mutex mu;
    std::vector<ShutdownFn> fns;
};

inline ShutdownRegistry& get_shutdown_registry() {
    static ShutdownRegistry* reg = new ShutdownRegistry();
    return *reg;
}

inline void register_shutdown_hook(ShutdownFn fn) {
    if (!fn) return;
    ShutdownRegistry& reg = get_shutdown_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (size_t i = 0; i < reg.fns.size(); ++i) {
        if (reg.fns[i] == fn) return;
    }
    reg.fns.push_back(fn);
}

inline void run_shutdown_hooks() {
    ShutdownRegistry& reg = get_shutdown_registry();
    std::vector<ShutdownFn> copy;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        copy = reg.fns;
    }
    for (size_t i = 0; i < copy.size(); ++i) {
        if (copy[i]) copy[i]();
    }
}

}  // namespace drone_cuda

#endif /* DRONE_CUDA_COMMON_CUH */
