/*
 * belly_cuda.cu - Maxwell (sm_53, CUDA 10.2) kernels for belly_flow.py hotspots:
 *   1) drone_belly_local_min_eig_u8  (5x5 Sobel Shi-Tomasi min-eigenvalue, optional 3x3 blur)
 *   2) drone_belly_patch_ncc_u8      ((2*half+1)^2 zero-mean normalized cross-correlation)
 *   3) drone_belly_specular_mask_u8  (1/4-scale specular glare mask + composite)
 *
 * Hardened for Tegra X1 sm_53:
 *   - Eliminates 193-float per-thread register spill in k_belly_min_eig via 3-row rolling buffer
 *     (24 floats total -> 100% register-resident, zero local-memory spill).
 *   - Small-point fast path: routes n_pts < 512 directly to host C++14 (avoids 230-460 KB frame
 *     H2D memcpy + kernel launch + sync for ~80-160 belly flow corners).
 *   - 1/4-scale dilation split (16x fewer threads) + shared-memory block reductions into
 *     L2-cached DeviceBuf (ZERO mapped-host atomics).
 *   - Leaky heap workspace + dedicated module stream + cudaGetLastError() after every launch.
 */
#include "drone_gpu_api.h"
#include "cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

static const float kEigScale = 1.0f / ((4.0f * 255.0f) * (4.0f * 255.0f) * 25.0f);
static const int kBellyGpuMinPts = 512;

/* Host C++14 fast path for n_pts < 512 (zero frame copy / GPU launch overhead) */
void belly_local_min_eig_host(
    const uint8_t* img_u8, int width, int height,
    const float* pts_xy, int n_pts, int blur3,
    float* out_eigs) {
    const int pad = blur3 ? 4 : 3;
    for (int i = 0; i < n_pts; ++i) {
        const float px = pts_xy[2 * i];
        const float py = pts_xy[2 * i + 1];
        if (!std::isfinite(px) || !std::isfinite(py)) {
            out_eigs[i] = 0.0f;
            continue;
        }
        const float rx = std::rint(px);
        const float ry = std::rint(py);
        if (rx < static_cast<float>(pad) || rx >= static_cast<float>(width - pad) ||
            ry < static_cast<float>(pad) || ry >= static_cast<float>(height - pad)) {
            out_eigs[i] = 0.0f;
            continue;
        }
        const int xi = static_cast<int>(rx);
        const int yi = static_cast<int>(ry);
        float row0[7], row1[7], row2[7];
        float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
        for (int r = 0; r < 7; ++r) {
            float cur[7];
            if (blur3) {
                const uint8_t* r0 = img_u8 + (yi - 4 + r) * width + (xi - 4);
                const uint8_t* r1 = r0 + width;
                const uint8_t* r2 = r1 + width;
                float v0 = (static_cast<float>(r0[0]) + 2.0f * static_cast<float>(r1[0]) + static_cast<float>(r2[0])) * 0.25f;
                float v1 = (static_cast<float>(r0[1]) + 2.0f * static_cast<float>(r1[1]) + static_cast<float>(r2[1])) * 0.25f;
                for (int dx = 0; dx < 7; ++dx) {
                    const float v2 = (static_cast<float>(r0[dx + 2]) + 2.0f * static_cast<float>(r1[dx + 2]) + static_cast<float>(r2[dx + 2])) * 0.25f;
                    cur[dx] = (v0 + 2.0f * v1 + v2) * 0.25f;
                    v0 = v1;
                    v1 = v2;
                }
            } else {
                const uint8_t* rp = img_u8 + (yi - 3 + r) * width + (xi - 3);
                for (int dx = 0; dx < 7; ++dx) cur[dx] = static_cast<float>(rp[dx]);
            }
            if (r == 0) {
                for (int dx = 0; dx < 7; ++dx) row0[dx] = cur[dx];
            } else if (r == 1) {
                for (int dx = 0; dx < 7; ++dx) row1[dx] = cur[dx];
            } else {
                for (int dx = 0; dx < 7; ++dx) row2[dx] = cur[dx];
                for (int dx = 0; dx < 5; ++dx) {
                    const float gx = (row0[dx + 2] + 2.0f * row1[dx + 2] + row2[dx + 2]) -
                                     (row0[dx]     + 2.0f * row1[dx]     + row2[dx]);
                    const float gy = (row2[dx]     + 2.0f * row2[dx + 1] + row2[dx + 2]) -
                                     (row0[dx]     + 2.0f * row0[dx + 1] + row0[dx + 2]);
                    sxx += gx * gx;
                    syy += gy * gy;
                    sxy += gx * gy;
                }
                for (int dx = 0; dx < 7; ++dx) {
                    row0[dx] = row1[dx];
                    row1[dx] = row2[dx];
                }
            }
        }
        const float tr = sxx + syy;
        const float diff = sxx - syy;
        const float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * sxy * sxy));
        out_eigs[i] = 0.5f * (tr - disc) * kEigScale;
    }
}

void belly_patch_ncc_host(
    const uint8_t* g0, const uint8_t* g1, int width, int height,
    const float* p0_xy, const float* p1_xy, int n_pts, int half,
    float* out_ncc) {
    const int side = 2 * half + 1;
    const float inv_n = 1.0f / static_cast<float>(side * side);
    for (int i = 0; i < n_pts; ++i) {
        const float fx0 = p0_xy[2 * i];
        const float fy0 = p0_xy[2 * i + 1];
        const float fx1 = p1_xy[2 * i];
        const float fy1 = p1_xy[2 * i + 1];
        if (!std::isfinite(fx0) || !std::isfinite(fy0) ||
            !std::isfinite(fx1) || !std::isfinite(fy1)) {
            out_ncc[i] = 0.0f;
            continue;
        }
        const float rx0 = std::rint(fx0);
        const float ry0 = std::rint(fy0);
        const float rx1 = std::rint(fx1);
        const float ry1 = std::rint(fy1);
        if (rx0 < static_cast<float>(half) || rx0 >= static_cast<float>(width - half) ||
            ry0 < static_cast<float>(half) || ry0 >= static_cast<float>(height - half) ||
            rx1 < static_cast<float>(half) || rx1 >= static_cast<float>(width - half) ||
            ry1 < static_cast<float>(half) || ry1 >= static_cast<float>(height - half)) {
            out_ncc[i] = 0.0f;
            continue;
        }
        const int x0 = static_cast<int>(rx0);
        const int y0 = static_cast<int>(ry0);
        const int x1 = static_cast<int>(rx1);
        const int y1 = static_cast<int>(ry1);
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int dy = -half; dy <= half; ++dy) {
            const uint8_t* r0 = g0 + (y0 + dy) * width + (x0 - half);
            const uint8_t* r1 = g1 + (y1 + dy) * width + (x1 - half);
            for (int dx = 0; dx < side; ++dx) {
                sum0 += static_cast<float>(r0[dx]);
                sum1 += static_cast<float>(r1[dx]);
            }
        }
        const float m0 = sum0 * inv_n;
        const float m1 = sum1 * inv_n;
        float v0 = 0.0f, v1 = 0.0f, cov = 0.0f;
        for (int dy = -half; dy <= half; ++dy) {
            const uint8_t* r0 = g0 + (y0 + dy) * width + (x0 - half);
            const uint8_t* r1 = g1 + (y1 + dy) * width + (x1 - half);
            for (int dx = 0; dx < side; ++dx) {
                const float a = static_cast<float>(r0[dx]) - m0;
                const float b = static_cast<float>(r1[dx]) - m1;
                v0 += a * a;
                v1 += b * b;
                cov += a * b;
            }
        }
        const float denom = std::sqrt(v0 * v1);
        out_ncc[i] = (denom > 1e-6f) ? (cov / denom) : 0.0f;
    }
}

/* Compact 3-row rolling register buffer (24 floats vs 193 floats -> ZERO local memory spill on sm_53!) */
__global__ void k_belly_min_eig(
    const uint8_t* __restrict__ img, int width, int height,
    const float* __restrict__ pts_xy, int n_pts, int blur3,
    float* __restrict__ out_eigs) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_pts) return;
    const int pad = blur3 ? 4 : 3;
    const float px = pts_xy[2 * i];
    const float py = pts_xy[2 * i + 1];
    if (!drone_cuda::d_isfinite(px) || !drone_cuda::d_isfinite(py)) {
        out_eigs[i] = 0.0f;
        return;
    }
    const float rx = rintf(px);
    const float ry = rintf(py);
    if (rx < static_cast<float>(pad) || rx >= static_cast<float>(width - pad) ||
        ry < static_cast<float>(pad) || ry >= static_cast<float>(height - pad)) {
        out_eigs[i] = 0.0f;
        return;
    }
    const int xi = __float2int_rn(rx);
    const int yi = __float2int_rn(ry);

    float row0[7], row1[7], row2[7];
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;

    for (int r = 0; r < 7; ++r) {
        float cur[7];
        if (blur3) {
            const uint8_t* r0 = img + (yi - 4 + r) * width + (xi - 4);
            const uint8_t* r1 = r0 + width;
            const uint8_t* r2 = r1 + width;
            float v0 = (static_cast<float>(__ldg(&r0[0])) +
                        2.0f * static_cast<float>(__ldg(&r1[0])) +
                        static_cast<float>(__ldg(&r2[0]))) * 0.25f;
            float v1 = (static_cast<float>(__ldg(&r0[1])) +
                        2.0f * static_cast<float>(__ldg(&r1[1])) +
                        static_cast<float>(__ldg(&r2[1]))) * 0.25f;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) {
                const float v2 = (static_cast<float>(__ldg(&r0[dx + 2])) +
                                  2.0f * static_cast<float>(__ldg(&r1[dx + 2])) +
                                  static_cast<float>(__ldg(&r2[dx + 2]))) * 0.25f;
                cur[dx] = (v0 + 2.0f * v1 + v2) * 0.25f;
                v0 = v1;
                v1 = v2;
            }
        } else {
            const uint8_t* rp = img + (yi - 3 + r) * width + (xi - 3);
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) {
                cur[dx] = static_cast<float>(__ldg(&rp[dx]));
            }
        }

        if (r == 0) {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) row0[dx] = cur[dx];
        } else if (r == 1) {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) row1[dx] = cur[dx];
        } else {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) row2[dx] = cur[dx];
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 5; ++dx) {
                const float gx = (row0[dx + 2] + 2.0f * row1[dx + 2] + row2[dx + 2]) -
                                 (row0[dx]     + 2.0f * row1[dx]     + row2[dx]);
                const float gy = (row2[dx]     + 2.0f * row2[dx + 1] + row2[dx + 2]) -
                                 (row0[dx]     + 2.0f * row0[dx + 1] + row0[dx + 2]);
                sxx += gx * gx;
                syy += gy * gy;
                sxy += gx * gy;
            }
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int dx = 0; dx < 7; ++dx) {
                row0[dx] = row1[dx];
                row1[dx] = row2[dx];
            }
        }
    }

    const float tr = sxx + syy;
    const float diff = sxx - syy;
    const float disc = sqrtf(fmaxf(0.0f, diff * diff + 4.0f * sxy * sxy));
    out_eigs[i] = 0.5f * (tr - disc) * kEigScale;
}

__global__ void k_belly_patch_ncc(
    const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
    int width, int height,
    const float* __restrict__ p0_xy, const float* __restrict__ p1_xy,
    int n_pts, int half, float* __restrict__ out_ncc) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_pts) return;
    const float fx0 = p0_xy[2 * i];
    const float fy0 = p0_xy[2 * i + 1];
    const float fx1 = p1_xy[2 * i];
    const float fy1 = p1_xy[2 * i + 1];
    if (!drone_cuda::d_isfinite(fx0) || !drone_cuda::d_isfinite(fy0) ||
        !drone_cuda::d_isfinite(fx1) || !drone_cuda::d_isfinite(fy1)) {
        out_ncc[i] = 0.0f;
        return;
    }
    const float rx0 = rintf(fx0);
    const float ry0 = rintf(fy0);
    const float rx1 = rintf(fx1);
    const float ry1 = rintf(fy1);
    if (rx0 < static_cast<float>(half) || rx0 >= static_cast<float>(width - half) ||
        ry0 < static_cast<float>(half) || ry0 >= static_cast<float>(height - half) ||
        rx1 < static_cast<float>(half) || rx1 >= static_cast<float>(width - half) ||
        ry1 < static_cast<float>(half) || ry1 >= static_cast<float>(height - half)) {
        out_ncc[i] = 0.0f;
        return;
    }
    const int x0 = __float2int_rn(rx0);
    const int y0 = __float2int_rn(ry0);
    const int x1 = __float2int_rn(rx1);
    const int y1 = __float2int_rn(ry1);
    const int side = 2 * half + 1;
    const float inv_n = 1.0f / static_cast<float>(side * side);
    float s0 = 0.0f, s1 = 0.0f;
    for (int dy = -half; dy <= half; ++dy) {
        const uint8_t* r0 = g0 + (y0 + dy) * width + (x0 - half);
        const uint8_t* r1 = g1 + (y1 + dy) * width + (x1 - half);
        for (int dx = 0; dx < side; ++dx) {
            s0 += static_cast<float>(__ldg(&r0[dx]));
            s1 += static_cast<float>(__ldg(&r1[dx]));
        }
    }
    const float m0 = s0 * inv_n;
    const float m1 = s1 * inv_n;
    float v0 = 0.0f, v1 = 0.0f, cov = 0.0f;
    for (int dy = -half; dy <= half; ++dy) {
        const uint8_t* r0 = g0 + (y0 + dy) * width + (x0 - half);
        const uint8_t* r1 = g1 + (y1 + dy) * width + (x1 - half);
        for (int dx = 0; dx < side; ++dx) {
            const float a = static_cast<float>(__ldg(&r0[dx])) - m0;
            const float b = static_cast<float>(__ldg(&r1[dx])) - m1;
            v0 += a * a;
            v1 += b * b;
            cov += a * b;
        }
    }
    const float denom = sqrtf(v0 * v1);
    out_ncc[i] = (denom > 1e-6f) ? (cov / denom) : 0.0f;
}

__global__ void k_belly_downscale_q4(
    const uint8_t* __restrict__ img, int width, int height,
    uint8_t* __restrict__ small, int sw, int sh) {
    const int sx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int sy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (sx >= sw || sy >= sh) return;
    const int px0 = (sx * width) / sw;
    const int px1 = max(px0 + 1, ((sx + 1) * width) / sw);
    const int py0 = (sy * height) / sh;
    const int py1 = max(py0 + 1, ((sy + 1) * height) / sh);
    int sum = 0, cnt = 0;
    for (int py = py0; py < py1; ++py) {
        for (int px = px0; px < px1; ++px) {
            sum += __ldg(&img[py * width + px]);
            ++cnt;
        }
    }
    small[sy * sw + sx] = static_cast<uint8_t>((sum + cnt / 2) / cnt);
}

/* Block-reduced glare detection into L2-cached DeviceBuf (NO early return before __syncthreads!) */
__global__ void k_belly_glare_detect_s(
    const uint8_t* __restrict__ small, int sw, int sh,
    uint8_t* __restrict__ glare_s, int32_t* __restrict__ d_ng /* device mem [1] */) {
    __shared__ int32_t s_ng;
    const bool is_t0 = (threadIdx.x == 0 && threadIdx.y == 0);
    if (is_t0) s_ng = 0;
    __syncthreads();

    const int sx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int sy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (sx < sw && sy < sh) {
        int acc = 0;
        for (int ky = -4; ky <= 4; ++ky) {
            int yy = sy + ky;
            if (yy < 0) yy = -yy;
            if (yy >= sh) yy = 2 * sh - 2 - yy;
            yy = max(0, min(sh - 1, yy));
            for (int kx = -4; kx <= 4; ++kx) {
                int xx = sx + kx;
                if (xx < 0) xx = -xx;
                if (xx >= sw) xx = 2 * sw - 2 - xx;
                xx = max(0, min(sw - 1, xx));
                acc += __ldg(&small[yy * sw + xx]);
            }
        }
        const int bg = (acc + 40) / 81;
        const int sv = static_cast<int>(__ldg(&small[sy * sw + sx]));
        const uint8_t hit = (sv >= 218 || (sv >= 172 && (sv - bg) >= 26)) ? 255 : 0;
        glare_s[sy * sw + sx] = hit;
        if (hit) atomicAdd(&s_ng, 1);
    }
    __syncthreads();

    if (is_t0 && s_ng > 0 && d_ng != nullptr) {
        atomicAdd(d_ng, s_ng);
    }
}

/* 1/4-scale 7x7 elliptical dilation on sw x sh (16x fewer threads than full-res!) +
 * block-level shared-memory count -> single L2-cached DeviceBuf atomic per block. */
__global__ void k_belly_dilate_small(
    const uint8_t* __restrict__ glare_s, int sw, int sh,
    uint8_t* __restrict__ glare_dil, int32_t* __restrict__ d_ndil /* device mem [1] */) {
    __shared__ int32_t s_ndil;
    const bool is_t0 = (threadIdx.x == 0 && threadIdx.y == 0);
    if (is_t0) s_ndil = 0;
    __syncthreads();

    const int sx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int sy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (sx < sw && sy < sh) {
        bool hit = false;
        const int y0 = max(0, sy - 3);
        const int y1 = min(sh - 1, sy + 3);
        const int x0 = max(0, sx - 3);
        const int x1 = min(sw - 1, sx + 3);
        for (int ny = y0; ny <= y1 && !hit; ++ny) {
            const int dy = ny - sy;
            const int dy2 = dy * dy;
            const uint8_t* grow = glare_s + ny * sw;
            for (int nx = x0; nx <= x1; ++nx) {
                const int dx = nx - sx;
                if (dx * dx + dy2 <= 9 && __ldg(&grow[nx]) != 0) {
                    hit = true;
                    break;
                }
            }
        }
        glare_dil[sy * sw + sx] = hit ? 255 : 0;
        if (hit) atomicAdd(&s_ndil, 1);
    }
    __syncthreads();

    if (is_t0 && s_ndil > 0 && d_ndil != nullptr) {
        atomicAdd(d_ndil, s_ndil);
    }
}

/* Full-res mask composite from pre-dilated 1/4-scale mask (1 lookup/px, ZERO loops, ZERO atomics). */
__global__ void k_belly_composite_mask(
    const uint8_t* __restrict__ glare_dil, int sw, int sh,
    const uint8_t* __restrict__ base_mask, int width, int height,
    uint8_t* __restrict__ out_mask, uint8_t* __restrict__ out_glare_opt) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;
    const int sx = min(sw - 1, (x * sw) / width);
    const int sy = min(sh - 1, (y * sh) / height);
    const uint8_t g = __ldg(&glare_dil[sy * sw + sx]);
    out_mask[y * width + x] = g ? 0 : __ldg(&base_mask[y * width + x]);
    if (out_glare_opt) out_glare_opt[y * width + x] = g;
}

struct BellyCudaWorkspace {
    std::mutex mu;
    drone_cuda::ModuleStream stream;
    drone_cuda::MappedStreamBuf<uint8_t> g0_m, g1_m, base_m, out_m, glare_m;
    drone_cuda::MappedStreamBuf<float> p0_m, p1_m, out_f;
    drone_cuda::DeviceBuf<uint8_t> small_d, glare_s_d, glare_dil_d;
    /* All atomic counters live in L2-cached DeviceBuf; small D2H into pinned host buffer */
    drone_cuda::DeviceBuf<int32_t> d_counters;
    drone_cuda::PinnedHostBuf<int32_t> h_counters;

    void release_all() {
        stream.release();
        g0_m.release();
        g1_m.release();
        base_m.release();
        out_m.release();
        glare_m.release();
        p0_m.release();
        p1_m.release();
        out_f.release();
        small_d.release();
        glare_s_d.release();
        glare_dil_d.release();
        d_counters.release();
        h_counters.release();
    }
};

BellyCudaWorkspace* g_belly_ws = nullptr;
std::once_flag g_belly_ws_once;

void belly_ws_shutdown() {
    if (!g_belly_ws) return;
    std::lock_guard<std::mutex> lk(g_belly_ws->mu);
    g_belly_ws->release_all();
}

/* Heap-allocated leaky singleton: never destroyed at __cxa_finalize after libcudart unloads. */
BellyCudaWorkspace& get_belly_ws() {
    std::call_once(g_belly_ws_once, []() {
        g_belly_ws = new BellyCudaWorkspace();
        drone_cuda::register_shutdown_hook(belly_ws_shutdown);
    });
    return *g_belly_ws;
}

}  // namespace

extern "C" {

int drone_belly_local_min_eig_u8(
    const uint8_t* img_u8, int width, int height,
    const float* pts_xy, int n_pts, int blur3,
    float* out_eigs) {
    if (!img_u8 || !pts_xy || !out_eigs || width <= 0 || height <= 0 || n_pts < 0) return -1;
    if (n_pts == 0) return 0;

    /* Small-point fast path: avoids 230-460 KB frame memcpy + GPU launch/sync for ~80-160 corners */
    if (n_pts < kBellyGpuMinPts) {
        belly_local_min_eig_host(img_u8, width, height, pts_xy, n_pts, blur3, out_eigs);
        return 0;
    }

    BellyCudaWorkspace& ws = get_belly_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    DRONE_CUDA_CHECK(ws.g0_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.p0_m.ensure(static_cast<size_t>(n_pts) * 2));
    DRONE_CUDA_CHECK(ws.out_f.ensure(static_cast<size_t>(n_pts)));
    std::memcpy(ws.g0_m.h_ptr, img_u8, n_px);
    std::memcpy(ws.p0_m.h_ptr, pts_xy, static_cast<size_t>(n_pts) * 2 * sizeof(float));

    k_belly_min_eig<<<(n_pts + 127) / 128, 128, 0, stream>>>(
        ws.g0_m.d_ptr, width, height, ws.p0_m.d_ptr, n_pts, blur3, ws.out_f.d_ptr);
    DRONE_CUDA_CHECK_LAUNCH();
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(out_eigs, ws.out_f.h_ptr, static_cast<size_t>(n_pts) * sizeof(float));
    return 0;
}

int drone_belly_patch_ncc_u8(
    const uint8_t* g0, const uint8_t* g1, int width, int height,
    const float* p0_xy, const float* p1_xy, int n_pts, int half,
    float* out_ncc) {
    if (!g0 || !g1 || !p0_xy || !p1_xy || !out_ncc ||
        width <= 0 || height <= 0 || n_pts < 0 || half <= 0 || half > 15) return -1;
    if (n_pts == 0) return 0;

    /* Small-point fast path: avoids 460 KB dual-frame memcpy + GPU launch/sync for ~80-160 corners */
    if (n_pts < kBellyGpuMinPts) {
        belly_patch_ncc_host(g0, g1, width, height, p0_xy, p1_xy, n_pts, half, out_ncc);
        return 0;
    }

    BellyCudaWorkspace& ws = get_belly_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    DRONE_CUDA_CHECK(ws.g0_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.g1_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.p0_m.ensure(static_cast<size_t>(n_pts) * 2));
    DRONE_CUDA_CHECK(ws.p1_m.ensure(static_cast<size_t>(n_pts) * 2));
    DRONE_CUDA_CHECK(ws.out_f.ensure(static_cast<size_t>(n_pts)));
    std::memcpy(ws.g0_m.h_ptr, g0, n_px);
    std::memcpy(ws.g1_m.h_ptr, g1, n_px);
    std::memcpy(ws.p0_m.h_ptr, p0_xy, static_cast<size_t>(n_pts) * 2 * sizeof(float));
    std::memcpy(ws.p1_m.h_ptr, p1_xy, static_cast<size_t>(n_pts) * 2 * sizeof(float));

    k_belly_patch_ncc<<<(n_pts + 127) / 128, 128, 0, stream>>>(
        ws.g0_m.d_ptr, ws.g1_m.d_ptr, width, height,
        ws.p0_m.d_ptr, ws.p1_m.d_ptr, n_pts, half, ws.out_f.d_ptr);
    DRONE_CUDA_CHECK_LAUNCH();
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(out_ncc, ws.out_f.h_ptr, static_cast<size_t>(n_pts) * sizeof(float));
    return 0;
}

int drone_belly_specular_mask_u8(
    const uint8_t* img_u8, const uint8_t* base_mask,
    int width, int height,
    uint8_t* out_mask, uint8_t* out_glare_opt,
    float* out_spec_frac, int32_t* out_has_glare) {
    if (!img_u8 || !base_mask || !out_mask || width <= 0 || height <= 0) return -1;
    if (out_spec_frac) *out_spec_frac = 0.0f;
    if (out_has_glare) *out_has_glare = 0;

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (width < 32 || height < 32) {
        if (out_mask != base_mask) std::memcpy(out_mask, base_mask, n_px);
        if (out_glare_opt) std::memset(out_glare_opt, 0, n_px);
        return 0;
    }

    const int gy_f = (height + 15) / 16;
    if (gy_f > DRONE_SM53_MAX_GRID_Y) return -1;

    const int sw = std::max(4, width / 4);
    const int sh = std::max(4, height / 4);
    const size_t ssz = static_cast<size_t>(sw) * static_cast<size_t>(sh);

    BellyCudaWorkspace& ws = get_belly_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();

    DRONE_CUDA_CHECK(ws.g0_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.small_d.ensure(ssz));
    DRONE_CUDA_CHECK(ws.glare_s_d.ensure(ssz));
    DRONE_CUDA_CHECK(ws.glare_dil_d.ensure(ssz));
    DRONE_CUDA_CHECK(ws.d_counters.ensure(2));
    DRONE_CUDA_CHECK(ws.h_counters.ensure(2));

    std::memcpy(ws.g0_m.h_ptr, img_u8, n_px);
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.d_counters.ptr, 0, 2 * sizeof(int32_t), stream));

    dim3 blk(16, 16);
    dim3 grd_s(static_cast<unsigned int>((sw + 15) / 16),
               static_cast<unsigned int>((sh + 15) / 16));
    k_belly_downscale_q4<<<grd_s, blk, 0, stream>>>(
        ws.g0_m.d_ptr, width, height, ws.small_d.ptr, sw, sh);
    DRONE_CUDA_CHECK_LAUNCH();

    k_belly_glare_detect_s<<<grd_s, blk, 0, stream>>>(
        ws.small_d.ptr, sw, sh, ws.glare_s_d.ptr, &ws.d_counters.ptr[0]);
    DRONE_CUDA_CHECK_LAUNCH();

    DRONE_CUDA_CHECK(cudaMemcpyAsync(&ws.h_counters.ptr[0], &ws.d_counters.ptr[0],
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (ws.h_counters.ptr[0] == 0) {
        if (out_mask != base_mask) std::memcpy(out_mask, base_mask, n_px);
        if (out_glare_opt) std::memset(out_glare_opt, 0, n_px);
        return 0;
    }

    DRONE_CUDA_CHECK(ws.base_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.out_m.ensure(n_px));
    std::memcpy(ws.base_m.h_ptr, base_mask, n_px);
    if (out_glare_opt) DRONE_CUDA_CHECK(ws.glare_m.ensure(n_px));

    /* Dilate 1/4-scale mask first (16x fewer threads), then composite full-res with 1 lookup/px */
    k_belly_dilate_small<<<grd_s, blk, 0, stream>>>(
        ws.glare_s_d.ptr, sw, sh, ws.glare_dil_d.ptr, &ws.d_counters.ptr[1]);
    DRONE_CUDA_CHECK_LAUNCH();

    dim3 grd_f(static_cast<unsigned int>((width + 15) / 16),
               static_cast<unsigned int>(gy_f));
    k_belly_composite_mask<<<grd_f, blk, 0, stream>>>(
        ws.glare_dil_d.ptr, sw, sh, ws.base_m.d_ptr, width, height,
        ws.out_m.d_ptr, out_glare_opt ? ws.glare_m.d_ptr : nullptr);
    DRONE_CUDA_CHECK_LAUNCH();

    DRONE_CUDA_CHECK(cudaMemcpyAsync(&ws.h_counters.ptr[1], &ws.d_counters.ptr[1],
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::memcpy(out_mask, ws.out_m.h_ptr, n_px);
    if (out_glare_opt) std::memcpy(out_glare_opt, ws.glare_m.h_ptr, n_px);
    if (out_spec_frac) *out_spec_frac = static_cast<float>(ws.h_counters.ptr[1]) / static_cast<float>(ssz);
    if (out_has_glare) *out_has_glare = 1;
    return 0;
}

}  // extern "C"
