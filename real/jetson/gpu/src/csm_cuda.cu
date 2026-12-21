/*
 * csm_cuda.cu - Maxwell (sm_53, CUDA 10.2) GPU Correlative Scan Matcher (CSM) &
 *               Multi-Resolution Branch-and-Bound (BnB) Frontier Scorer.
 *
 * Architecture tuned for Jetson Nano GM20B (1 SM x 128 FP32 cores, 64 KB shmem,
 * 48 KB read-only __ldg() cache, 256 KB L2, 25.6 GB/s LPDDR4):
 *   - Map LUT & BnB pyramid levels live persistently in cudaMalloc device memory
 *     (400x400 u8 LUT = 160 KB -> 100% L2 resident on sm_53!).
 *   - Each block handles one yaw angle x 128 (dx, dy) translation hypotheses,
 *     cooperatively loading rotated scan points into __shared__ int32_t (2 KB, OOB-safe).
 *   - Guards sm_53 maxGridSize.y == 65535 via yaw-slice chunking.
 *   - Lazily uploads static ix_pts/iy_pts ONCE on first >= 64-node GPU launch per BnB search.
 *   - Uses leaky heap workspace + dedicated module stream + mutex-guarded map upload.
 */
#include "drone_gpu_api.h"
#include "cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

static const double kPi = 3.14159265358979323846;
static const int kScanTile = 256;

inline double wrap_rad_h(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

/* Dense grid search kernel (integer-aligned cell offsets, float32 LUT).
 * Grid: (ceil(M / 128), yaw_chunk <= 65535), Block: 128 threads. */
__global__ void k_csm_grid_aligned_f32(
    const float* __restrict__ d_lut, int nx, int ny,
    const float* __restrict__ d_scan_xy, int n_pts,
    float center_x, float center_y, float ox, float oy, float inv_res,
    const int32_t* __restrict__ d_rx, int n_x,
    const int32_t* __restrict__ d_ry, int n_y,
    const float* __restrict__ d_cos, const float* __restrict__ d_sin,
    int ia_offset,
    float* __restrict__ d_vol) {
    __shared__ int32_t s_ix[kScanTile];
    __shared__ int32_t s_iy[kScanTile];
    const int32_t kOobCoord = -1073741824;

    const int ia = ia_offset + static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int M = n_x * n_y;
    const float cs = d_cos[ia];
    const float sn = d_sin[ia];
    const float bx_off = center_x - ox;
    const float by_off = center_y - oy;

    int32_t dx_c = 0, dy_c = 0;
    if (m < M) {
        dx_c = d_rx[m / n_y];
        dy_c = d_ry[m % n_y];
    }

    float sum = 0.0f;
    for (int base = 0; base < n_pts; base += kScanTile) {
        const int cnt = min(kScanTile, n_pts - base);
        for (int p = static_cast<int>(threadIdx.x); p < cnt; p += static_cast<int>(blockDim.x)) {
            const float lx = __ldg(&d_scan_xy[2 * (base + p)]);
            const float ly = __ldg(&d_scan_xy[2 * (base + p) + 1]);
            const float wx = cs * lx - sn * ly + bx_off;
            const float wy = sn * lx + cs * ly + by_off;
            const float fx_f = floorf(wx * inv_res);
            const float fy_f = floorf(wy * inv_res);
            if (drone_cuda::d_isfinite(fx_f) && drone_cuda::d_isfinite(fy_f) &&
                fx_f >= -536870912.0f && fx_f <= 536870912.0f &&
                fy_f >= -536870912.0f && fy_f <= 536870912.0f) {
                s_ix[p] = static_cast<int32_t>(fx_f);
                s_iy[p] = static_cast<int32_t>(fy_f);
            } else {
                s_ix[p] = kOobCoord;
                s_iy[p] = kOobCoord;
            }
        }
        __syncthreads();

        if (m < M) {
            for (int p = 0; p < cnt; ++p) {
                const int32_t ix0 = s_ix[p];
                if (ix0 == kOobCoord) continue;
                const int32_t gx = ix0 + dx_c;
                const int32_t gy = s_iy[p] + dy_c;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny)) {
                    sum += __ldg(&d_lut[gy * nx + gx]);
                }
            }
        }
        __syncthreads();
    }

    if (m < M) {
        d_vol[static_cast<size_t>(ia) * M + m] = sum;
    }
}

/* Dense grid search kernel (integer-aligned cell offsets, uint8 LUT -> 100% L2 resident on sm_53!). */
__global__ void k_csm_grid_aligned_u8(
    const uint8_t* __restrict__ d_lut, int nx, int ny,
    const float* __restrict__ d_scan_xy, int n_pts,
    float center_x, float center_y, float ox, float oy, float inv_res,
    const int32_t* __restrict__ d_rx, int n_x,
    const int32_t* __restrict__ d_ry, int n_y,
    const float* __restrict__ d_cos, const float* __restrict__ d_sin,
    int ia_offset,
    float* __restrict__ d_vol) {
    __shared__ int32_t s_ix[kScanTile];
    __shared__ int32_t s_iy[kScanTile];
    const int32_t kOobCoord = -1073741824;

    const int ia = ia_offset + static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int M = n_x * n_y;
    const float cs = d_cos[ia];
    const float sn = d_sin[ia];
    const float bx_off = center_x - ox;
    const float by_off = center_y - oy;

    int32_t dx_c = 0, dy_c = 0;
    if (m < M) {
        dx_c = d_rx[m / n_y];
        dy_c = d_ry[m % n_y];
    }

    uint32_t sum = 0;
    for (int base = 0; base < n_pts; base += kScanTile) {
        const int cnt = min(kScanTile, n_pts - base);
        for (int p = static_cast<int>(threadIdx.x); p < cnt; p += static_cast<int>(blockDim.x)) {
            const float lx = __ldg(&d_scan_xy[2 * (base + p)]);
            const float ly = __ldg(&d_scan_xy[2 * (base + p) + 1]);
            const float wx = cs * lx - sn * ly + bx_off;
            const float wy = sn * lx + cs * ly + by_off;
            const float fx_f = floorf(wx * inv_res);
            const float fy_f = floorf(wy * inv_res);
            if (drone_cuda::d_isfinite(fx_f) && drone_cuda::d_isfinite(fy_f) &&
                fx_f >= -536870912.0f && fx_f <= 536870912.0f &&
                fy_f >= -536870912.0f && fy_f <= 536870912.0f) {
                s_ix[p] = static_cast<int32_t>(fx_f);
                s_iy[p] = static_cast<int32_t>(fy_f);
            } else {
                s_ix[p] = kOobCoord;
                s_iy[p] = kOobCoord;
            }
        }
        __syncthreads();

        if (m < M) {
            for (int p = 0; p < cnt; ++p) {
                const int32_t ix0 = s_ix[p];
                if (ix0 == kOobCoord) continue;
                const int32_t gx = ix0 + dx_c;
                const int32_t gy = s_iy[p] + dy_c;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny)) {
                    sum += static_cast<uint32_t>(__ldg(&d_lut[gy * nx + gx]));
                }
            }
        }
        __syncthreads();
    }

    if (m < M) {
        d_vol[static_cast<size_t>(ia) * M + m] = static_cast<float>(sum);
    }
}

/* Exact float grid search kernel for arbitrary (non-cell-aligned) xs, ys */
__global__ void k_csm_grid_float(
    const float* __restrict__ d_lut_f, const uint8_t* __restrict__ d_lut_u,
    int is_u8, int nx, int ny,
    const float* __restrict__ d_scan_xy, int n_pts,
    float center_x, float center_y, float ox, float oy, float inv_res,
    const float* __restrict__ d_xs, int n_x,
    const float* __restrict__ d_ys, int n_y,
    const float* __restrict__ d_cos, const float* __restrict__ d_sin,
    int ia_offset,
    float* __restrict__ d_vol) {
    __shared__ float s_rx[kScanTile];
    __shared__ float s_ry[kScanTile];

    const int ia = ia_offset + static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int M = n_x * n_y;
    const float cs = d_cos[ia];
    const float sn = d_sin[ia];

    float dx_w = 0.0f, dy_w = 0.0f;
    if (m < M) {
        dx_w = center_x + d_xs[m / n_y] - ox;
        dy_w = center_y + d_ys[m % n_y] - oy;
    }

    float sum = 0.0f;
    for (int base = 0; base < n_pts; base += kScanTile) {
        const int cnt = min(kScanTile, n_pts - base);
        for (int p = static_cast<int>(threadIdx.x); p < cnt; p += static_cast<int>(blockDim.x)) {
            const float lx = __ldg(&d_scan_xy[2 * (base + p)]);
            const float ly = __ldg(&d_scan_xy[2 * (base + p) + 1]);
            s_rx[p] = cs * lx - sn * ly;
            s_ry[p] = sn * lx + cs * ly;
        }
        __syncthreads();

        if (m < M) {
            for (int p = 0; p < cnt; ++p) {
                const float gx_f = floorf((dx_w + s_rx[p]) * inv_res);
                const float gy_f = floorf((dy_w + s_ry[p]) * inv_res);
                if (gx_f >= 0.0f && gx_f < static_cast<float>(nx) &&
                    gy_f >= 0.0f && gy_f < static_cast<float>(ny)) {
                    const int gx = static_cast<int>(gx_f);
                    const int gy = static_cast<int>(gy_f);
                    sum += is_u8 ? static_cast<float>(__ldg(&d_lut_u[gy * nx + gx]))
                                 : __ldg(&d_lut_f[gy * nx + gx]);
                }
            }
        }
        __syncthreads();
    }

    if (m < M) {
        d_vol[static_cast<size_t>(ia) * M + m] = sum;
    }
}

/* BnB frontier node scorer: 1 thread per node for large frontiers */
__global__ void k_bnb_score_nodes_f32(
    const float* __restrict__ d_pyr, int nx_p, int ny_p,
    const int32_t* __restrict__ d_ix, const int32_t* __restrict__ d_iy,
    int n_angles, int n_pts,
    const int32_t* __restrict__ d_ia, const int32_t* __restrict__ d_bx, const int32_t* __restrict__ d_by,
    int n_nodes, float* __restrict__ d_out) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= n_nodes) return;
    const int ia = d_ia[k];
    if (ia < 0 || ia >= n_angles) { d_out[k] = 0.0f; return; }
    const int32_t bx = d_bx[k];
    const int32_t by = d_by[k];
    const int32_t* pxr = d_ix + static_cast<size_t>(ia) * n_pts;
    const int32_t* pyr = d_iy + static_cast<size_t>(ia) * n_pts;
    float sum = 0.0f;
    for (int p = 0; p < n_pts; ++p) {
        const int32_t gx = __ldg(&pxr[p]) + bx;
        const int32_t gy = __ldg(&pyr[p]) + by;
        if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
            static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
            sum += __ldg(&d_pyr[gy * nx_p + gx]);
        }
    }
    d_out[k] = sum;
}

__global__ void k_bnb_score_nodes_u8(
    const uint8_t* __restrict__ d_pyr, int nx_p, int ny_p,
    const int32_t* __restrict__ d_ix, const int32_t* __restrict__ d_iy,
    int n_angles, int n_pts,
    const int32_t* __restrict__ d_ia, const int32_t* __restrict__ d_bx, const int32_t* __restrict__ d_by,
    int n_nodes, float* __restrict__ d_out) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= n_nodes) return;
    const int ia = d_ia[k];
    if (ia < 0 || ia >= n_angles) { d_out[k] = 0.0f; return; }
    const int32_t bx = d_bx[k];
    const int32_t by = d_by[k];
    const int32_t* pxr = d_ix + static_cast<size_t>(ia) * n_pts;
    const int32_t* pyr = d_iy + static_cast<size_t>(ia) * n_pts;
    uint32_t sum = 0;
    for (int p = 0; p < n_pts; ++p) {
        const int32_t gx = __ldg(&pxr[p]) + bx;
        const int32_t gy = __ldg(&pyr[p]) + by;
        if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
            static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
            sum += static_cast<uint32_t>(__ldg(&d_pyr[gy * nx_p + gx]));
        }
    }
    d_out[k] = static_cast<float>(sum);
}

struct CsmCudaWorkspace {
    std::mutex mu;
    drone_cuda::ModuleStream stream;
    drone_cuda::DeviceBuf<float> scan_xy;
    drone_cuda::DeviceBuf<int32_t> rx, ry;
    drone_cuda::DeviceBuf<float> xs_f, ys_f, cs, sn;
    drone_cuda::MappedStreamBuf<float> vol;
    drone_cuda::DeviceBuf<int32_t> ix_pts, iy_pts, ia_arr, bx_arr, by_arr;
    drone_cuda::PinnedHostBuf<int32_t> h_ix_pts, h_iy_pts, h_ia, h_bx, h_by;
    drone_cuda::MappedStreamBuf<float> node_scores;

    void release_all() {
        stream.release();
        scan_xy.release();
        rx.release();
        ry.release();
        xs_f.release();
        ys_f.release();
        cs.release();
        sn.release();
        vol.release();
        ix_pts.release();
        iy_pts.release();
        ia_arr.release();
        bx_arr.release();
        by_arr.release();
        h_ix_pts.release();
        h_iy_pts.release();
        h_ia.release();
        h_bx.release();
        h_by.release();
        node_scores.release();
    }
};

CsmCudaWorkspace* g_csm_ws = nullptr;
std::once_flag g_csm_ws_once;

void csm_ws_shutdown() {
    if (!g_csm_ws) return;
    std::lock_guard<std::mutex> lk(g_csm_ws->mu);
    g_csm_ws->release_all();
}

/* Heap-allocated leaky singleton: never destroyed at __cxa_finalize after libcudart unloads. */
CsmCudaWorkspace& get_csm_ws() {
    std::call_once(g_csm_ws_once, []() {
        g_csm_ws = new CsmCudaWorkspace();
        drone_cuda::register_shutdown_hook(csm_ws_shutdown);
    });
    return *g_csm_ws;
}

}  // namespace

struct DroneCsmMap {
    int nx, ny;
    float origin_x, origin_y, res, inv_res;
    int is_u8;
    float score_scale;
    int max_depth, pad, nx_p, ny_p, oob_idx;
    /* Persistent GPU device memory (L2 / __ldg() cached on sm_53) */
    drone_cuda::DeviceBuf<float> d_lut_f32;
    drone_cuda::DeviceBuf<uint8_t> d_lut_u8;
    std::vector<drone_cuda::DeviceBuf<float>> d_pyr_f32;
    std::vector<drone_cuda::DeviceBuf<uint8_t>> d_pyr_u8;
    /* Host copy kept for tiny probes (< 64 nodes) where CPU beats GPU launch latency */
    std::vector<std::vector<float>> h_pyr_f32;
    std::vector<std::vector<uint8_t>> h_pyr_u8;
};

namespace {

inline void bnb_score_nodes_cpu_small(
    const DroneCsmMap* map, int level_h,
    const int32_t* ix_pts, const int32_t* iy_pts,
    int n_angles, int n_pts,
    const int32_t* ia_arr, const int32_t* bx_arr, const int32_t* by_arr,
    int n_nodes, float* out_scores) {
    const int nx_p = map->nx_p, ny_p = map->ny_p;
    for (int k = 0; k < n_nodes; ++k) {
        const int ia = ia_arr[k];
        if (ia < 0 || ia >= n_angles) { out_scores[k] = 0.0f; continue; }
        const int32_t bx = bx_arr[k], by = by_arr[k];
        const int32_t* pxr = ix_pts + static_cast<size_t>(ia) * n_pts;
        const int32_t* pyr = iy_pts + static_cast<size_t>(ia) * n_pts;
        if (map->is_u8) {
            const uint8_t* p_u = map->h_pyr_u8[level_h].data();
            uint64_t sum = 0;
            for (int p = 0; p < n_pts; ++p) {
                const int32_t gx = pxr[p] + bx, gy = pyr[p] + by;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
                    sum += p_u[gy * nx_p + gx];
                }
            }
            out_scores[k] = static_cast<float>(sum);
        } else {
            const float* p_f = map->h_pyr_f32[level_h].data();
            float sum = 0.0f;
            for (int p = 0; p < n_pts; ++p) {
                const int32_t gx = pxr[p] + bx, gy = pyr[p] + by;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
                    sum += p_f[gy * nx_p + gx];
                }
            }
            out_scores[k] = sum;
        }
    }
}

/* Score BnB frontier on GPU, lazily uploading ws.ix_pts / ws.iy_pts ONLY on the first
 * >= 64-node GPU launch (eliminates async H2D DMA race when all levels hit < 64 CPU fast path).
 * Caller holds ws.mu. */
int bnb_score_nodes_preuploaded_locked(
    CsmCudaWorkspace& ws,
    const DroneCsmMap* map, int level_h,
    const int32_t* h_ix_pts, const int32_t* h_iy_pts,
    int n_angles, int n_pts,
    const int32_t* ia_arr, const int32_t* bx_arr, const int32_t* by_arr,
    int n_nodes, float* out_scores,
    bool& pts_uploaded) {
    if (n_nodes == 0) return 0;
    if (n_nodes < 64) {
        bnb_score_nodes_cpu_small(map, level_h, h_ix_pts, h_iy_pts, n_angles, n_pts,
                                  ia_arr, bx_arr, by_arr, n_nodes, out_scores);
        return 0;
    }

    cudaStream_t stream = ws.stream.get();
    drone_cuda::StreamErrorSyncGuard sync_guard(stream);

    if (!pts_uploaded) {
        const size_t n_ap = static_cast<size_t>(n_angles) * static_cast<size_t>(n_pts);
        DRONE_CUDA_CHECK(ws.h_ix_pts.ensure(n_ap));
        DRONE_CUDA_CHECK(ws.h_iy_pts.ensure(n_ap));
        DRONE_CUDA_CHECK(ws.ix_pts.ensure(n_ap));
        DRONE_CUDA_CHECK(ws.iy_pts.ensure(n_ap));
        if (h_ix_pts != ws.h_ix_pts.ptr) {
            std::memcpy(ws.h_ix_pts.ptr, h_ix_pts, n_ap * sizeof(int32_t));
        }
        if (h_iy_pts != ws.h_iy_pts.ptr) {
            std::memcpy(ws.h_iy_pts.ptr, h_iy_pts, n_ap * sizeof(int32_t));
        }
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.ix_pts.ptr, ws.h_ix_pts.ptr, n_ap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.iy_pts.ptr, ws.h_iy_pts.ptr, n_ap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        pts_uploaded = true;
    }

    const size_t nn = static_cast<size_t>(n_nodes);
    DRONE_CUDA_CHECK(ws.h_ia.ensure(nn));
    DRONE_CUDA_CHECK(ws.h_bx.ensure(nn));
    DRONE_CUDA_CHECK(ws.h_by.ensure(nn));
    DRONE_CUDA_CHECK(ws.ia_arr.ensure(nn));
    DRONE_CUDA_CHECK(ws.bx_arr.ensure(nn));
    DRONE_CUDA_CHECK(ws.by_arr.ensure(nn));
    DRONE_CUDA_CHECK(ws.node_scores.ensure(nn));

    std::memcpy(ws.h_ia.ptr, ia_arr, nn * sizeof(int32_t));
    std::memcpy(ws.h_bx.ptr, bx_arr, nn * sizeof(int32_t));
    std::memcpy(ws.h_by.ptr, by_arr, nn * sizeof(int32_t));

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.ia_arr.ptr, ws.h_ia.ptr, nn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.bx_arr.ptr, ws.h_bx.ptr, nn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.by_arr.ptr, ws.h_by.ptr, nn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const int blk = 128;
    const int grd = (n_nodes + blk - 1) / blk;
    if (map->is_u8) {
        k_bnb_score_nodes_u8<<<grd, blk, 0, stream>>>(
            map->d_pyr_u8[level_h].ptr, map->nx_p, map->ny_p,
            ws.ix_pts.ptr, ws.iy_pts.ptr, n_angles, n_pts,
            ws.ia_arr.ptr, ws.bx_arr.ptr, ws.by_arr.ptr,
            n_nodes, ws.node_scores.d_ptr);
    } else {
        k_bnb_score_nodes_f32<<<grd, blk, 0, stream>>>(
            map->d_pyr_f32[level_h].ptr, map->nx_p, map->ny_p,
            ws.ix_pts.ptr, ws.iy_pts.ptr, n_angles, n_pts,
            ws.ia_arr.ptr, ws.bx_arr.ptr, ws.by_arr.ptr,
            n_nodes, ws.node_scores.d_ptr);
    }
    DRONE_CUDA_CHECK_LAUNCH();
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    sync_guard.disarm();
    std::memcpy(out_scores, ws.node_scores.h_ptr, nn * sizeof(float));
    return 0;
}

}  // namespace

extern "C" {

DroneCsmMap* drone_csm_map_create(
    const void* lut_data, int is_u8, float score_scale,
    int nx, int ny, float origin_x, float origin_y, float res,
    int max_depth) {
    if (!lut_data || nx <= 0 || ny <= 0 || !std::isfinite(res) || res <= 0.0f) return nullptr;
    if (!std::isfinite(origin_x) || !std::isfinite(origin_y)) return nullptr;

    DroneCsmMap* m = new DroneCsmMap();
    m->nx = nx;
    m->ny = ny;
    m->origin_x = origin_x;
    m->origin_y = origin_y;
    m->res = res;
    m->inv_res = 1.0f / res;
    m->is_u8 = is_u8 ? 1 : 0;
    m->score_scale = (std::isfinite(score_scale) && score_scale > 0.0f)
                         ? score_scale
                         : (m->is_u8 ? 255.0f : 1.0f);
    m->max_depth = std::max(0, std::min(8, max_depth));
    m->pad = 1 << m->max_depth;
    m->nx_p = nx + 2 * m->pad;
    m->ny_p = ny + 2 * m->pad;
    m->oob_idx = m->nx_p * m->ny_p;

    const size_t n_base = static_cast<size_t>(nx) * static_cast<size_t>(ny);

    /* Build host pyramid unlocked so map creation never blocks ongoing CSM searches */
    if (m->is_u8) {
        const uint8_t* src = static_cast<const uint8_t*>(lut_data);
        m->h_pyr_u8.resize(static_cast<size_t>(m->max_depth + 1));
        m->d_pyr_u8.resize(static_cast<size_t>(m->max_depth + 1));
        std::vector<uint8_t> cur(static_cast<size_t>(m->oob_idx), 0);
        for (int y = 0; y < ny; ++y) {
            std::memcpy(cur.data() + static_cast<size_t>(y + m->pad) * m->nx_p + m->pad,
                        src + static_cast<size_t>(y) * nx, static_cast<size_t>(nx));
        }
        std::vector<uint8_t> tmp(static_cast<size_t>(m->oob_idx)), nxt(static_cast<size_t>(m->oob_idx));
        for (int h = 0; h <= m->max_depth; ++h) {
            m->h_pyr_u8[h] = cur;
            if (h < m->max_depth) {
                const int step = 1 << h;
                for (int y = 0; y < m->ny_p; ++y) {
                    const uint8_t* cr = cur.data() + static_cast<size_t>(y) * m->nx_p;
                    uint8_t* tr = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p - step; ++x) tr[x] = cr[x] > cr[x + step] ? cr[x] : cr[x + step];
                    for (int x = std::max(0, m->nx_p - step); x < m->nx_p; ++x) tr[x] = cr[x];
                }
                for (int y = 0; y < m->ny_p - step; ++y) {
                    const uint8_t* tr0 = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    const uint8_t* tr1 = tmp.data() + static_cast<size_t>(y + step) * m->nx_p;
                    uint8_t* nr = nxt.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p; ++x) nr[x] = tr0[x] > tr1[x] ? tr0[x] : tr1[x];
                }
                for (int y = std::max(0, m->ny_p - step); y < m->ny_p; ++y) {
                    std::memcpy(nxt.data() + static_cast<size_t>(y) * m->nx_p,
                                tmp.data() + static_cast<size_t>(y) * m->nx_p, static_cast<size_t>(m->nx_p));
                }
                cur.swap(nxt);
            }
        }

        CsmCudaWorkspace& ws = get_csm_ws();
        std::lock_guard<std::mutex> lk(ws.mu);
        cudaStream_t stream = ws.stream.get();
        if (m->d_lut_u8.ensure(n_base) != cudaSuccess ||
            cudaMemcpyAsync(m->d_lut_u8.ptr, src, n_base, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            delete m;
            return nullptr;
        }
        for (int h = 0; h <= m->max_depth; ++h) {
            if (m->d_pyr_u8[h].ensure(static_cast<size_t>(m->oob_idx)) != cudaSuccess ||
                cudaMemcpyAsync(m->d_pyr_u8[h].ptr, m->h_pyr_u8[h].data(), static_cast<size_t>(m->oob_idx),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                delete m;
                return nullptr;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            delete m;
            return nullptr;
        }
    } else {
        const float* src = static_cast<const float*>(lut_data);
        m->h_pyr_f32.resize(static_cast<size_t>(m->max_depth + 1));
        m->d_pyr_f32.resize(static_cast<size_t>(m->max_depth + 1));
        std::vector<float> cur(static_cast<size_t>(m->oob_idx), 0.0f);
        for (int y = 0; y < ny; ++y) {
            std::memcpy(cur.data() + static_cast<size_t>(y + m->pad) * m->nx_p + m->pad,
                        src + static_cast<size_t>(y) * nx, static_cast<size_t>(nx) * sizeof(float));
        }
        std::vector<float> tmp(static_cast<size_t>(m->oob_idx)), nxt(static_cast<size_t>(m->oob_idx));
        for (int h = 0; h <= m->max_depth; ++h) {
            m->h_pyr_f32[h] = cur;
            if (h < m->max_depth) {
                const int step = 1 << h;
                for (int y = 0; y < m->ny_p; ++y) {
                    const float* cr = cur.data() + static_cast<size_t>(y) * m->nx_p;
                    float* tr = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p - step; ++x) tr[x] = cr[x] > cr[x + step] ? cr[x] : cr[x + step];
                    for (int x = std::max(0, m->nx_p - step); x < m->nx_p; ++x) tr[x] = cr[x];
                }
                for (int y = 0; y < m->ny_p - step; ++y) {
                    const float* tr0 = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    const float* tr1 = tmp.data() + static_cast<size_t>(y + step) * m->nx_p;
                    float* nr = nxt.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p; ++x) nr[x] = tr0[x] > tr1[x] ? tr0[x] : tr1[x];
                }
                for (int y = std::max(0, m->ny_p - step); y < m->ny_p; ++y) {
                    std::memcpy(nxt.data() + static_cast<size_t>(y) * m->nx_p,
                                tmp.data() + static_cast<size_t>(y) * m->nx_p,
                                static_cast<size_t>(m->nx_p) * sizeof(float));
                }
                cur.swap(nxt);
            }
        }

        CsmCudaWorkspace& ws = get_csm_ws();
        std::lock_guard<std::mutex> lk(ws.mu);
        cudaStream_t stream = ws.stream.get();
        if (m->d_lut_f32.ensure(n_base) != cudaSuccess ||
            cudaMemcpyAsync(m->d_lut_f32.ptr, src, n_base * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            delete m;
            return nullptr;
        }
        for (int h = 0; h <= m->max_depth; ++h) {
            if (m->d_pyr_f32[h].ensure(static_cast<size_t>(m->oob_idx)) != cudaSuccess ||
                cudaMemcpyAsync(m->d_pyr_f32[h].ptr, m->h_pyr_f32[h].data(),
                                static_cast<size_t>(m->oob_idx) * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                delete m;
                return nullptr;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            delete m;
            return nullptr;
        }
    }
    return m;
}

void drone_csm_map_destroy(DroneCsmMap* map) {
    delete map;
}

int drone_csm_search_grid(
    const DroneCsmMap* map,
    const float* scan_xy, int n_pts,
    float center_x, float center_y, float center_yaw,
    const float* xs, int n_x,
    const float* ys, int n_y,
    const float* yaws, int n_yaw,
    float* out_vol,
    DroneCsmPose* out_best,
    DroneCsmPose* out_topk, int max_topk, int* out_n_topk,
    float nms_xy, float nms_yaw_rad) {
    if (!map || !scan_xy || !xs || !ys || !yaws ||
        n_pts <= 0 || n_x <= 0 || n_y <= 0 || n_yaw <= 0) return -1;
    if (!std::isfinite(center_x) || !std::isfinite(center_y) || !std::isfinite(center_yaw)) return -1;
    for (int i = 0; i < n_x; ++i) {
        if (!std::isfinite(xs[i])) return -1;
    }
    for (int j = 0; j < n_y; ++j) {
        if (!std::isfinite(ys[j])) return -1;
    }
    for (int ia = 0; ia < n_yaw; ++ia) {
        if (!std::isfinite(yaws[ia])) return -1;
    }

    std::vector<float> valid_xy;
    valid_xy.reserve(static_cast<size_t>(n_pts) * 2);
    for (int i = 0; i < n_pts; ++i) {
        if (std::isfinite(scan_xy[2 * i]) && std::isfinite(scan_xy[2 * i + 1])) {
            valid_xy.push_back(scan_xy[2 * i]);
            valid_xy.push_back(scan_xy[2 * i + 1]);
        }
    }
    const int n_valid = static_cast<int>(valid_xy.size() / 2);
    if (n_valid == 0) return -1;

    std::vector<int32_t> h_rx(static_cast<size_t>(n_x)), h_ry(static_cast<size_t>(n_y));
    bool int_aligned = true;
    for (int i = 0; i < n_x; ++i) {
        const float rf = xs[i] * map->inv_res;
        const float rr = std::rint(rf);
        if (!std::isfinite(rf) || std::fabs(rr) > 1e7f || std::fabs(rf - rr) >= 1e-3f) { int_aligned = false; break; }
        h_rx[i] = static_cast<int32_t>(rr);
    }
    if (int_aligned) {
        for (int j = 0; j < n_y; ++j) {
            const float rf = ys[j] * map->inv_res;
            const float rr = std::rint(rf);
            if (!std::isfinite(rf) || std::fabs(rr) > 1e7f || std::fabs(rf - rr) >= 1e-3f) { int_aligned = false; break; }
            h_ry[j] = static_cast<int32_t>(rr);
        }
    }

    std::vector<double> angs(static_cast<size_t>(n_yaw));
    std::vector<float> h_cos(static_cast<size_t>(n_yaw)), h_sin(static_cast<size_t>(n_yaw));
    for (int ia = 0; ia < n_yaw; ++ia) {
        angs[ia] = wrap_rad_h(static_cast<double>(center_yaw) + static_cast<double>(yaws[ia]));
        h_cos[ia] = static_cast<float>(std::cos(angs[ia]));
        h_sin[ia] = static_cast<float>(std::sin(angs[ia]));
    }

    const int M = n_x * n_y;
    const size_t vol_sz = static_cast<size_t>(n_yaw) * static_cast<size_t>(M);

    CsmCudaWorkspace& ws = get_csm_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();
    drone_cuda::StreamErrorSyncGuard sync_guard(stream);

    DRONE_CUDA_CHECK(ws.scan_xy.ensure(static_cast<size_t>(n_valid) * 2));
    DRONE_CUDA_CHECK(ws.cs.ensure(static_cast<size_t>(n_yaw)));
    DRONE_CUDA_CHECK(ws.sn.ensure(static_cast<size_t>(n_yaw)));
    DRONE_CUDA_CHECK(ws.vol.ensure(vol_sz));

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.scan_xy.ptr, valid_xy.data(),
                                     static_cast<size_t>(n_valid) * 2 * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.cs.ptr, h_cos.data(),
                                     static_cast<size_t>(n_yaw) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.sn.ptr, h_sin.data(),
                                     static_cast<size_t>(n_yaw) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));

    dim3 blk(128);
    const unsigned int grd_x = static_cast<unsigned int>((M + 127) / 128);

    if (int_aligned) {
        DRONE_CUDA_CHECK(ws.rx.ensure(static_cast<size_t>(n_x)));
        DRONE_CUDA_CHECK(ws.ry.ensure(static_cast<size_t>(n_y)));
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.rx.ptr, h_rx.data(), static_cast<size_t>(n_x) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.ry.ptr, h_ry.data(), static_cast<size_t>(n_y) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        /* Guard Maxwell sm_53 maxGridSize.y == 65535 via yaw chunking */
        for (int ia0 = 0; ia0 < n_yaw; ia0 += DRONE_SM53_MAX_GRID_Y) {
            const int chunk = std::min(DRONE_SM53_MAX_GRID_Y, n_yaw - ia0);
            dim3 grd(grd_x, static_cast<unsigned int>(chunk));
            if (map->is_u8) {
                k_csm_grid_aligned_u8<<<grd, blk, 0, stream>>>(
                    map->d_lut_u8.ptr, map->nx, map->ny,
                    ws.scan_xy.ptr, n_valid,
                    center_x, center_y, map->origin_x, map->origin_y, map->inv_res,
                    ws.rx.ptr, n_x, ws.ry.ptr, n_y, ws.cs.ptr, ws.sn.ptr, ia0, ws.vol.d_ptr);
            } else {
                k_csm_grid_aligned_f32<<<grd, blk, 0, stream>>>(
                    map->d_lut_f32.ptr, map->nx, map->ny,
                    ws.scan_xy.ptr, n_valid,
                    center_x, center_y, map->origin_x, map->origin_y, map->inv_res,
                    ws.rx.ptr, n_x, ws.ry.ptr, n_y, ws.cs.ptr, ws.sn.ptr, ia0, ws.vol.d_ptr);
            }
            DRONE_CUDA_CHECK_LAUNCH();
        }
    } else {
        DRONE_CUDA_CHECK(ws.xs_f.ensure(static_cast<size_t>(n_x)));
        DRONE_CUDA_CHECK(ws.ys_f.ensure(static_cast<size_t>(n_y)));
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.xs_f.ptr, xs, static_cast<size_t>(n_x) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.ys_f.ptr, ys, static_cast<size_t>(n_y) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
        for (int ia0 = 0; ia0 < n_yaw; ia0 += DRONE_SM53_MAX_GRID_Y) {
            const int chunk = std::min(DRONE_SM53_MAX_GRID_Y, n_yaw - ia0);
            dim3 grd(grd_x, static_cast<unsigned int>(chunk));
            k_csm_grid_float<<<grd, blk, 0, stream>>>(
                map->d_lut_f32.ptr, map->d_lut_u8.ptr, map->is_u8, map->nx, map->ny,
                ws.scan_xy.ptr, n_valid,
                center_x, center_y, map->origin_x, map->origin_y, map->inv_res,
                ws.xs_f.ptr, n_x, ws.ys_f.ptr, n_y, ws.cs.ptr, ws.sn.ptr, ia0, ws.vol.d_ptr);
            DRONE_CUDA_CHECK_LAUNCH();
        }
    }

    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    sync_guard.disarm();
    const float* vol = ws.vol.h_ptr;
    if (out_vol) std::memcpy(out_vol, vol, vol_sz * sizeof(float));

    float best_sc = -1.0f;
    int best_ia = 0, best_m = 0;
    for (int ia = 0; ia < n_yaw; ++ia) {
        const float* vrow = vol + static_cast<size_t>(ia) * M;
        for (int m = 0; m < M; ++m) {
            if (vrow[m] > best_sc) { best_sc = vrow[m]; best_ia = ia; best_m = m; }
        }
    }
    if (out_best) {
        out_best->score = best_sc;
        out_best->x = center_x + xs[best_m / n_y];
        out_best->y = center_y + ys[best_m % n_y];
        out_best->yaw = static_cast<float>(angs[best_ia]);
    }
    if (out_topk && max_topk > 0) {
        struct Cand { float s; int ia; int m; };
        std::vector<Cand> cands;
        const float min_keep = best_sc * 0.70f;
        for (int ia = 0; ia < n_yaw; ++ia) {
            const float* vrow = vol + static_cast<size_t>(ia) * M;
            int am = 0;
            float bs = vrow[0];
            for (int m = 1; m < M; ++m) { if (vrow[m] > bs) { bs = vrow[m]; am = m; } }
            if (bs >= min_keep) { Cand c = {bs, ia, am}; cands.push_back(c); }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
        int n_out = 0;
        for (size_t k = 0; k < cands.size() && n_out < max_topk; ++k) {
            const float cx_ = center_x + xs[cands[k].m / n_y];
            const float cy_ = center_y + ys[cands[k].m % n_y];
            const float ca_ = static_cast<float>(angs[cands[k].ia]);
            bool dup = false;
            for (int p = 0; p < n_out; ++p) {
                if (std::fabs(cx_ - out_topk[p].x) < nms_xy &&
                    std::fabs(cy_ - out_topk[p].y) < nms_xy &&
                    std::fabs(wrap_rad_h(ca_ - out_topk[p].yaw)) < nms_yaw_rad) {
                    dup = true; break;
                }
            }
            if (!dup) {
                out_topk[n_out].score = cands[k].s;
                out_topk[n_out].x = cx_;
                out_topk[n_out].y = cy_;
                out_topk[n_out].yaw = ca_;
                ++n_out;
            }
        }
        if (out_n_topk) *out_n_topk = n_out;
    } else if (out_n_topk) {
        *out_n_topk = 0;
    }
    return 0;
}

int drone_csm_bnb_score_nodes(
    const DroneCsmMap* map, int level_h,
    const int32_t* ix_pts, const int32_t* iy_pts,
    int n_angles, int n_pts,
    const int32_t* ia_arr, const int32_t* bx_arr, const int32_t* by_arr,
    int n_nodes,
    float* out_scores) {
    if (!map || !ix_pts || !iy_pts || !ia_arr || !bx_arr || !by_arr || !out_scores) return -1;
    if (level_h < 0 || level_h > map->max_depth || n_angles <= 0 || n_pts <= 0 || n_nodes < 0) return -1;
    if (n_nodes == 0) return 0;

    if (n_nodes < 64) {
        bnb_score_nodes_cpu_small(map, level_h, ix_pts, iy_pts, n_angles, n_pts,
                                  ia_arr, bx_arr, by_arr, n_nodes, out_scores);
        return 0;
    }

    CsmCudaWorkspace& ws = get_csm_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    bool pts_uploaded = false;
    return bnb_score_nodes_preuploaded_locked(
        ws, map, level_h, ix_pts, iy_pts, n_angles, n_pts,
        ia_arr, bx_arr, by_arr, n_nodes, out_scores, pts_uploaded);
}

int drone_csm_bnb_search(
    const DroneCsmMap* map,
    const float* scan_xy, int n_pts,
    float prior_x, float prior_y, float prior_yaw,
    float xy_rad, float yaw_deg, float ang_step_deg,
    int h_leaf, int h_root, float min_score_frac, int k_probe,
    DroneCsmPose* out_best, int* out_matched,
    int* out_nodes_eval, int* out_total_leaf, int* out_n_angles,
    DroneCsmPose* out_topk, int max_topk, int* out_n_topk,
    float topk_margin, float nms_xy, float nms_yaw_deg) {
    if (!map || !scan_xy || n_pts <= 0 || !out_best || !out_matched) return -1;
    if (!std::isfinite(prior_x) || !std::isfinite(prior_y) || !std::isfinite(prior_yaw) ||
        !std::isfinite(xy_rad) || xy_rad < 0.0f || !std::isfinite(yaw_deg) || yaw_deg < 0.0f) return -1;

    std::vector<double> lx, ly;
    lx.reserve(static_cast<size_t>(n_pts));
    ly.reserve(static_cast<size_t>(n_pts));
    double d_max = 1.5;
    for (int i = 0; i < n_pts; ++i) {
        const double px = scan_xy[2 * i], py = scan_xy[2 * i + 1];
        if (std::isfinite(px) && std::isfinite(py)) {
            lx.push_back(px); ly.push_back(py);
            const double r = std::hypot(px, py);
            if (r > d_max) d_max = r;
        }
    }
    const int n_valid = static_cast<int>(lx.size());
    if (n_valid == 0) return -1;
    d_max = std::min(8.0, d_max);

    const int hl = std::max(0, std::min(h_leaf, map->max_depth));
    const double leaf_res = static_cast<double>(1 << hl) * static_cast<double>(map->res);
    double ang_step_rad;
    if (ang_step_deg <= 0.0f) {
        const double cos_v = std::max(-1.0, std::min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)));
        ang_step_rad = std::max(kPi / 180.0, std::min(6.0 * kPi / 180.0, std::acos(cos_v)));
    } else {
        ang_step_rad = std::max(static_cast<double>(ang_step_deg) * kPi / 180.0, 0.25 * kPi / 180.0);
    }

    std::vector<double> angs;
    const double y_rad = static_cast<double>(yaw_deg) * kPi / 180.0;
    if (yaw_deg >= 179.9f) {
        const int n_a = std::max(1, static_cast<int>(std::llround(2.0 * kPi / ang_step_rad)));
        angs.resize(static_cast<size_t>(n_a));
        for (int i = 0; i < n_a; ++i) angs[i] = static_cast<double>(prior_yaw) - kPi + (2.0 * kPi * i) / n_a;
    } else if (yaw_deg <= 1e-6f) {
        angs.push_back(static_cast<double>(prior_yaw));
    } else {
        const int n_half = std::max(1, static_cast<int>(std::ceil(y_rad / ang_step_rad)));
        angs.resize(static_cast<size_t>(2 * n_half + 1));
        for (int i = -n_half; i <= n_half; ++i) angs[i + n_half] = static_cast<double>(prior_yaw) + i * ang_step_rad;
    }
    const int n_a = static_cast<int>(angs.size());

    const int cx0 = static_cast<int>(std::floor((static_cast<double>(prior_x) - map->origin_x) * map->inv_res)) + map->pad;
    const int cy0 = static_cast<int>(std::floor((static_cast<double>(prior_y) - map->origin_y) * map->inv_res)) + map->pad;
    const int rad_cells = static_cast<int>(std::ceil(static_cast<double>(xy_rad) * map->inv_res));
    int H = (h_root < 0) ? map->max_depth : std::max(hl, std::min(h_root, map->max_depth));
    if (rad_cells < (1 << hl)) H = hl;
    const int step_H = 1 << H;

    std::vector<int32_t> xs_root, ys_root;
    for (int x = cx0 - rad_cells; x <= cx0 + rad_cells; x += step_H) xs_root.push_back(x);
    for (int y = cy0 - rad_cells; y <= cy0 + rad_cells; y += step_H) ys_root.push_back(y);

    std::vector<int32_t> ia_f, bx_f, by_f;
    ia_f.reserve(static_cast<size_t>(n_a) * xs_root.size() * ys_root.size());
    bx_f.reserve(static_cast<size_t>(n_a) * xs_root.size() * ys_root.size());
    by_f.reserve(static_cast<size_t>(n_a) * xs_root.size() * ys_root.size());
    for (int ia = 0; ia < n_a; ++ia)
        for (size_t iy = 0; iy < ys_root.size(); ++iy)
            for (size_t ix = 0; ix < xs_root.size(); ++ix) {
                ia_f.push_back(ia); bx_f.push_back(xs_root[ix]); by_f.push_back(ys_root[iy]);
            }

    const int leaf_step = 1 << hl;
    const int total_leaf = n_a *
        static_cast<int>(xs_root.size() * (step_H / leaf_step)) *
        static_cast<int>(ys_root.size() * (step_H / leaf_step));
    const float floor_score = std::max(0.0f, min_score_frac) * map->score_scale * static_cast<float>(n_valid);
    float best_score = floor_score;
    const float prune_eps = 1e-5f * map->score_scale;
    bool has_best = false;
    int best_ia = 0, best_bx = 0, best_by = 0, nodes_eval = 0;

    std::vector<float> scores, lb_scores, leaf_scores;
    std::vector<int32_t> leaf_ia, leaf_bx, leaf_by;
    const int want_topk = (out_topk && max_topk > 0) ? max_topk : 0;

    {
        /* Prepare rotated scan offsets (ix_pts, iy_pts) in pinned host workspace and lazily
         * upload to device inside bnb_score_nodes_preuploaded_locked ONLY on the first
         * >= 64-node GPU launch (eliminates async H2D DMA race when all levels hit < 64 CPU path). */
        CsmCudaWorkspace& ws = get_csm_ws();
        std::lock_guard<std::mutex> lk(ws.mu);

        const size_t n_ap = static_cast<size_t>(n_a) * static_cast<size_t>(n_valid);
        DRONE_CUDA_CHECK(ws.h_ix_pts.ensure(n_ap));
        DRONE_CUDA_CHECK(ws.h_iy_pts.ensure(n_ap));

        const double inv_res = static_cast<double>(map->inv_res);
        for (int ia = 0; ia < n_a; ++ia) {
            const double ca = std::cos(angs[ia]), sa = std::sin(angs[ia]);
            int32_t* pxr = ws.h_ix_pts.ptr + static_cast<size_t>(ia) * n_valid;
            int32_t* pyr = ws.h_iy_pts.ptr + static_cast<size_t>(ia) * n_valid;
            for (int p = 0; p < n_valid; ++p) {
                pxr[p] = static_cast<int32_t>(std::floor((ca * lx[p] - sa * ly[p]) * inv_res));
                pyr[p] = static_cast<int32_t>(std::floor((sa * lx[p] + ca * ly[p]) * inv_res));
            }
        }
        bool pts_uploaded = false;

        for (int h = H; h >= hl; --h) {
            const int n_nodes = static_cast<int>(ia_f.size());
            if (n_nodes == 0) break;
            scores.resize(static_cast<size_t>(n_nodes));
            if (bnb_score_nodes_preuploaded_locked(
                    ws, map, h, ws.h_ix_pts.ptr, ws.h_iy_pts.ptr, n_a, n_valid,
                    ia_f.data(), bx_f.data(), by_f.data(), n_nodes, scores.data(),
                    pts_uploaded) != 0) {
                return -1;
            }
            nodes_eval += n_nodes;
            if (h == hl) {
                int im = 0;
                for (int i = 1; i < n_nodes; ++i) if (scores[i] > scores[im]) im = i;
                if (scores[im] >= best_score) {
                    best_score = scores[im]; has_best = true;
                    best_ia = ia_f[im]; best_bx = bx_f[im]; best_by = by_f[im];
                }
                if (want_topk > 0) { leaf_scores = scores; leaf_ia = ia_f; leaf_bx = bx_f; leaf_by = by_f; }
                break;
            }
            const int kp = std::min(std::max(0, k_probe), n_nodes);
            if (kp > 0) {
                std::vector<int> idx(static_cast<size_t>(n_nodes));
                for (int i = 0; i < n_nodes; ++i) idx[i] = i;
                if (kp < n_nodes) {
                    std::nth_element(idx.begin(), idx.begin() + (n_nodes - kp), idx.end(),
                                     [&](int a, int b) { return scores[a] < scores[b]; });
                }
                const int start_k = n_nodes - kp;
                const int mid_off = std::max(0, (1 << (h - 1)) - (1 << hl));
                std::vector<int32_t> p_ia(static_cast<size_t>(kp)), p_bx(static_cast<size_t>(kp)), p_by(static_cast<size_t>(kp));
                for (int j = 0; j < kp; ++j) {
                    int id = idx[start_k + j];
                    p_ia[j] = ia_f[id]; p_bx[j] = bx_f[id] + mid_off; p_by[j] = by_f[id] + mid_off;
                }
                lb_scores.resize(static_cast<size_t>(kp));
                if (bnb_score_nodes_preuploaded_locked(
                        ws, map, hl, ws.h_ix_pts.ptr, ws.h_iy_pts.ptr, n_a, n_valid,
                        p_ia.data(), p_bx.data(), p_by.data(), kp, lb_scores.data(),
                        pts_uploaded) != 0) {
                    return -1;
                }
                nodes_eval += kp;
                int j_lb = 0;
                for (int j = 1; j < kp; ++j) if (lb_scores[j] > lb_scores[j_lb]) j_lb = j;
                if (lb_scores[j_lb] > best_score) {
                    best_score = lb_scores[j_lb]; has_best = true;
                    best_ia = p_ia[j_lb]; best_bx = p_bx[j_lb]; best_by = p_by[j_lb];
                }
            }
            const float prune_thr = (want_topk > 1 ? std::max(floor_score, best_score * topk_margin) : best_score) - prune_eps;
            std::vector<int> kept;
            kept.reserve(static_cast<size_t>(n_nodes));
            for (int i = 0; i < n_nodes; ++i) if (scores[i] >= prune_thr) kept.push_back(i);
            if (kept.empty()) { ia_f.clear(); break; }
            if (want_topk > 1 && kept.size() > 4096) {
                std::nth_element(kept.begin(), kept.begin() + (kept.size() - 4096), kept.end(),
                                 [&](int a, int b) { return scores[a] < scores[b]; });
                kept.erase(kept.begin(), kept.begin() + (kept.size() - 4096));
            }
            const int half = 1 << (h - 1);
            const size_t nk = kept.size();
            std::vector<int32_t> n_ia(4 * nk), n_bx(4 * nk), n_by(4 * nk);
            for (size_t i = 0; i < nk; ++i) {
                int id = kept[i]; int32_t ia = ia_f[id], bx = bx_f[id], by = by_f[id];
                n_ia[i] = ia;          n_bx[i] = bx;          n_by[i] = by;
                n_ia[nk + i] = ia;     n_bx[nk + i] = bx + half; n_by[nk + i] = by;
                n_ia[2 * nk + i] = ia; n_bx[2 * nk + i] = bx;    n_by[2 * nk + i] = by + half;
                n_ia[3 * nk + i] = ia; n_bx[3 * nk + i] = bx + half; n_by[3 * nk + i] = by + half;
            }
            ia_f.swap(n_ia); bx_f.swap(n_bx); by_f.swap(n_by);
        }
    }

    if (out_nodes_eval) *out_nodes_eval = nodes_eval;
    if (out_total_leaf) *out_total_leaf = total_leaf;
    if (out_n_angles) *out_n_angles = n_a;
    if (!has_best) {
        *out_matched = 0;
        out_best->score = 0.0f; out_best->x = prior_x; out_best->y = prior_y; out_best->yaw = prior_yaw;
        if (out_n_topk) *out_n_topk = 0;
        return 0;
    }

    const double half_leaf = 0.5 * static_cast<double>(1 << hl);
    *out_matched = 1;
    out_best->score = best_score / (map->score_scale * static_cast<float>(n_valid));
    out_best->x = static_cast<float>(map->origin_x + (best_bx - map->pad + half_leaf) * map->res);
    out_best->y = static_cast<float>(map->origin_y + (best_by - map->pad + half_leaf) * map->res);
    out_best->yaw = static_cast<float>(wrap_rad_h(angs[best_ia]));

    if (want_topk > 0) {
        int n_out = 1;
        out_topk[0] = *out_best;
        if (want_topk > 1 && !leaf_scores.empty()) {
            const float thr_k = std::max(floor_score, best_score * topk_margin);
            std::vector<int> c_idx;
            for (size_t i = 0; i < leaf_scores.size(); ++i) if (leaf_scores[i] >= thr_k) c_idx.push_back(static_cast<int>(i));
            if (c_idx.size() > 256) {
                std::nth_element(c_idx.begin(), c_idx.begin() + (c_idx.size() - 256), c_idx.end(),
                                 [&](int a, int b) { return leaf_scores[a] < leaf_scores[b]; });
                c_idx.erase(c_idx.begin(), c_idx.begin() + (c_idx.size() - 256));
            }
            std::sort(c_idx.begin(), c_idx.end(), [&](int a, int b) { return leaf_scores[a] > leaf_scores[b]; });
            const double nms_yaw_rad = static_cast<double>(nms_yaw_deg) * kPi / 180.0;
            for (size_t k = 0; k < c_idx.size() && n_out < want_topk; ++k) {
                int id = c_idx[k];
                double cx_ = map->origin_x + (leaf_bx[id] - map->pad + half_leaf) * map->res;
                double cy_ = map->origin_y + (leaf_by[id] - map->pad + half_leaf) * map->res;
                double ca_ = wrap_rad_h(angs[leaf_ia[id]]);
                bool dup = false;
                for (int p = 0; p < n_out; ++p) {
                    if (std::fabs(cx_ - out_topk[p].x) < nms_xy &&
                        std::fabs(cy_ - out_topk[p].y) < nms_xy &&
                        std::fabs(wrap_rad_h(ca_ - out_topk[p].yaw)) < nms_yaw_rad) { dup = true; break; }
                }
                if (!dup) {
                    out_topk[n_out].score = leaf_scores[id] / (map->score_scale * static_cast<float>(n_valid));
                    out_topk[n_out].x = static_cast<float>(cx_);
                    out_topk[n_out].y = static_cast<float>(cy_);
                    out_topk[n_out].yaw = static_cast<float>(ca_);
                    ++n_out;
                }
            }
        }
        if (out_n_topk) *out_n_topk = n_out;
    } else if (out_n_topk) {
        *out_n_topk = 0;
    }
    return 0;
}

}  // extern "C"
