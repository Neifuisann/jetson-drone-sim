/*
 * depth_cuda.cu - Maxwell (sm_53, CUDA 10.2) fused D430 Depth kernels:
 *   1) drone_depth_obstacles_u16     (3D levelled polar obstacle bins + flying-pixel / IR-sat filter)
 *   2) drone_depth_virtual_lidar_u16 (levelled virtual 2D LiDAR slice in yaw-only body FLU)
 *
 * Hardened for Tegra X1 sm_53:
 *   - ZERO atomics on mapped host memory (shared-memory block reduction -> L2-cached DeviceBuf +
 *     single 4-byte async D2H copy).
 *   - Consistent fly_cnt parity across CPU/CUDA/NumPy: both IR-sat and flying-pixel rejections are
 *     evaluated and counted strictly AFTER the height-band filter (lo_lim < d_l < h_lim).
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

static const uint16_t kUnknown = 65535;
static const float kRadToDeg = 57.2957795130823208768f;

__device__ inline bool d_is_flying_pixel(
    const uint16_t* __restrict__ depth, int w, int h, int x, int y,
    int step, uint16_t z_mm, int grad_mm, float rel_frac, int min_nbrs) {
    const float thr_f = fmaxf(static_cast<float>(grad_mm), rel_frac * static_cast<float>(z_mm));
    const int thr = static_cast<int>(thr_f);
    int agree = 0;
    const int z_i = static_cast<int>(z_mm);
    if (x - step >= 0) {
        const uint16_t nz = __ldg(&depth[y * w + (x - step)]);
        if (nz > 0 && abs(static_cast<int>(nz) - z_i) <= thr) ++agree;
    }
    if (x + step < w) {
        const uint16_t nz = __ldg(&depth[y * w + (x + step)]);
        if (nz > 0 && abs(static_cast<int>(nz) - z_i) <= thr) ++agree;
    }
    if (y - step >= 0) {
        const uint16_t nz = __ldg(&depth[(y - step) * w + x]);
        if (nz > 0 && abs(static_cast<int>(nz) - z_i) <= thr) ++agree;
    }
    if (y + step < h) {
        const uint16_t nz = __ldg(&depth[(y + step) * w + x]);
        if (nz > 0 && abs(static_cast<int>(nz) - z_i) <= thr) ++agree;
    }
    return agree < min_nbrs;
}

/* Block-reduced fly_cnt into L2-cached DeviceBuf (NO early returns before __syncthreads()!). */
__global__ void k_depth_obstacles_accum(
    const uint16_t* __restrict__ depth,
    const uint8_t* __restrict__ ir_opt,
    int width, int height, int step,
    float inv_fx, float inv_fy, float cx, float cy, float scale,
    float cq, float sq, int has_mp,
    float cr, float sr, float cp, float sp,
    float lo_lim, float h_lim, float floor_slope,
    float rmin, float rmax, float rmax_clear, int rmax_cm,
    float k_rad, float b_off, int n_bins, int stride,
    int use_fly, int fly_grad_mm, float fly_rel_frac, int fly_min_nbrs,
    int use_ir_sat, int ir_sat_thr,
    int32_t* __restrict__ d_n_conf,
    int32_t* __restrict__ d_cnt_guard,
    int32_t* __restrict__ d_cnt_obs,
    int32_t* __restrict__ d_hist,
    int32_t* __restrict__ d_fly_cnt /* device mem [1] */) {
    __shared__ int32_t s_fly;
    const bool is_t0 = (threadIdx.x == 0 && threadIdx.y == 0);
    if (is_t0) s_fly = 0;
    __syncthreads();

    const int ix = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int iy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int x = ix * step;
    const int y = iy * step;

    do {
        if (x >= width || y >= height) break;
        const uint16_t z_mm = __ldg(&depth[y * width + x]);
        if (z_mm == 0) break;

        const float rx = (static_cast<float>(x) - cx) * inv_fx;
        const float yn = (static_cast<float>(y) - cy) * inv_fy;
        const float fb_y = has_mp ? (cq - sq * yn) : 1.0f;
        const float db_y = has_mp ? (sq + cq * yn) : yn;
        const float zf = static_cast<float>(z_mm);
        const float d_l = zf * scale * (-sp * fb_y + cp * cr * db_y + cp * sr * rx);
        if (!(d_l > lo_lim && d_l < h_lim)) break;

        /* Consistent with depth_cpu.cpp & accel.py: count both IR-sat and flying-pixel
         * rejections strictly AFTER the height-band filter (lo_lim < d_l < h_lim). */
        if (use_ir_sat && static_cast<int>(__ldg(&ir_opt[y * width + x])) >= ir_sat_thr) {
            atomicAdd(&s_fly, 1);
            break;
        }
        if (use_fly && d_is_flying_pixel(depth, width, height, x, y, step, z_mm,
                                         fly_grad_mm, fly_rel_frac, fly_min_nbrs)) {
            atomicAdd(&s_fly, 1);
            break;
        }

        const float zv = zf * scale;
        const float u_fl = cp * fb_y + sp * cr * db_y + sp * sr * rx;
        const float u_r1 = cr * rx - sr * db_y;
        const float rng = zv * hypotf(u_fl, u_r1);
        if (floor_slope > 0.0f && !(d_l < (h_lim - floor_slope * rng))) break;

        const int b = static_cast<int>(floorf(atan2f(u_r1, u_fl) * k_rad + b_off));
        if (b < 0 || b >= n_bins) break;

        if (rng > rmin && rng < rmax_clear) atomicAdd(&d_n_conf[b], 1);
        if (rng < rmax) atomicAdd(&d_cnt_guard[b], 1);
        if (rng > rmin && rng < rmax) {
            atomicAdd(&d_cnt_obs[b], 1);
            int cm = static_cast<int>(rng * 100.0f);
            cm = max(0, min(rmax_cm, cm));
            atomicAdd(&d_hist[b * stride + cm], 1);
        }
    } while (0);

    __syncthreads();
    if (is_t0 && s_fly > 0 && d_fly_cnt != nullptr) {
        atomicAdd(d_fly_cnt, s_fly);
    }
}

__global__ void k_depth_obstacles_select(
    const int32_t* __restrict__ d_n_conf,
    const int32_t* __restrict__ d_cnt_guard,
    const int32_t* __restrict__ d_cnt_obs,
    const int32_t* __restrict__ d_hist,
    int n_bins, int stride, int kth, int min_pts, uint16_t clear_cm,
    uint16_t* __restrict__ d_out72) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= 72) return;
    uint16_t val = kUnknown;
    if (b < n_bins) {
        if (d_n_conf[b] >= min_pts && d_cnt_guard[b] < 1) {
            val = clear_cm;
        }
        const int c_obs = d_cnt_obs[b];
        const int min_obs = min(kth, min_pts);
        if (c_obs >= min_obs) {
            const int target = min(kth, c_obs);
            const int32_t* hrow = d_hist + b * stride;
            int acc = 0;
            for (int cm = 0; cm < stride; ++cm) {
                acc += hrow[cm];
                if (acc >= target) {
                    val = static_cast<uint16_t>(cm);
                    break;
                }
            }
        }
    }
    d_out72[b] = val;
}

__global__ void k_depth_vlidar_accum(
    const uint16_t* __restrict__ depth,
    const uint8_t* __restrict__ ir_opt,
    int width, int height, int step,
    float inv_fx, float inv_fy, float cx, float cy, float scale,
    float cq, float sq, int has_mp,
    float cr, float sr, float cp, float sp,
    float h_cam, float h_lidar, float cam_dx_lvl,
    float z_band_lo, float z_band_hi, float floor_margin, float floor_slope,
    float rmin, float rmax, int rmax_cm,
    float ang_min, float inv_dang, int n_rays, int stride,
    int use_fly, int fly_grad_mm, float fly_rel_frac, int fly_min_nbrs,
    int use_ir_sat, int ir_sat_thr,
    int32_t* __restrict__ d_ray_cnt,
    int32_t* __restrict__ d_ray_hist) {
    const int ix = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int iy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int x = ix * step;
    const int y = iy * step;
    if (x >= width || y >= height) return;

    const uint16_t z_mm = __ldg(&depth[y * width + x]);
    if (z_mm == 0) return;

    const float rx = (static_cast<float>(x) - cx) * inv_fx;
    const float yn = (static_cast<float>(y) - cy) * inv_fy;
    const float fb_y = has_mp ? (cq - sq * yn) : 1.0f;
    const float db_y = has_mp ? (sq + cq * yn) : yn;
    const float zf = static_cast<float>(z_mm);
    const float d_l = zf * scale * (-sp * fb_y + cp * cr * db_y + cp * sr * rx);
    const float z_above_floor = h_cam - d_l;
    const float z_rel_lidar = z_above_floor - h_lidar;
    if (z_rel_lidar < z_band_lo || z_rel_lidar > z_band_hi) return;
    if (z_above_floor <= floor_margin) return;

    if (use_ir_sat && static_cast<int>(__ldg(&ir_opt[y * width + x])) >= ir_sat_thr) return;
    if (use_fly && d_is_flying_pixel(depth, width, height, x, y, step, z_mm,
                                     fly_grad_mm, fly_rel_frac, fly_min_nbrs)) {
        return;
    }

    const float zv = zf * scale;
    const float x_flu = zv * (cp * fb_y + sp * cr * db_y + sp * sr * rx) + cam_dx_lvl;
    const float y_flu = -zv * (cr * rx - sr * db_y);
    const float rng = hypotf(x_flu, y_flu);
    if (!(rng > rmin && rng < rmax)) return;
    if (floor_slope > 0.0f && z_above_floor <= (floor_margin + floor_slope * rng)) return;

    const float ang = atan2f(y_flu, x_flu);
    const int b = static_cast<int>(floorf((ang - ang_min) * inv_dang));
    if (b < 0 || b >= n_rays) return;

    int cm = static_cast<int>(rng * 100.0f + 0.5f);
    cm = max(0, min(rmax_cm, cm));
    atomicAdd(&d_ray_cnt[b], 1);
    atomicAdd(&d_ray_hist[b * stride + cm], 1);
}

__global__ void k_depth_vlidar_select(
    const int32_t* __restrict__ d_ray_cnt,
    const int32_t* __restrict__ d_ray_hist,
    int n_rays, int stride, int ray_min_pts,
    float* __restrict__ d_ray_r) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n_rays) return;
    const int cnt = d_ray_cnt[b];
    if (cnt < ray_min_pts) {
        d_ray_r[b] = -1.0f;
        return;
    }
    const int target = max(1, static_cast<int>(0.35f * static_cast<float>(cnt)) + 1);
    const int32_t* hrow = d_ray_hist + b * stride;
    int acc = 0;
    float r_m = -1.0f;
    for (int cm = 0; cm < stride; ++cm) {
        acc += hrow[cm];
        if (acc >= target) {
            r_m = static_cast<float>(cm) * 0.01f;
            break;
        }
    }
    d_ray_r[b] = r_m;
}

struct DepthCudaWorkspace {
    std::mutex mu;
    drone_cuda::ModuleStream stream;
    drone_cuda::MappedStreamBuf<uint16_t> depth_m;
    drone_cuda::MappedStreamBuf<uint8_t> ir_m;
    /* All atomics and outputs live in L2-cached DeviceBuf; small D2H into pinned host buffers */
    drone_cuda::DeviceBuf<int32_t> n_conf, cnt_guard, cnt_obs, hist, d_fly_cnt;
    drone_cuda::DeviceBuf<uint16_t> d_out72;
    drone_cuda::PinnedHostBuf<int32_t> h_fly_cnt;
    drone_cuda::PinnedHostBuf<uint16_t> h_out72;
    drone_cuda::DeviceBuf<int32_t> ray_cnt, ray_hist;
    drone_cuda::DeviceBuf<float> d_ray_r;
    drone_cuda::PinnedHostBuf<float> h_ray_r;

    void release_all() {
        stream.release();
        depth_m.release();
        ir_m.release();
        n_conf.release();
        cnt_guard.release();
        cnt_obs.release();
        hist.release();
        d_fly_cnt.release();
        d_out72.release();
        h_fly_cnt.release();
        h_out72.release();
        ray_cnt.release();
        ray_hist.release();
        d_ray_r.release();
        h_ray_r.release();
    }
};

DepthCudaWorkspace* g_depth_ws = nullptr;
std::once_flag g_depth_ws_once;

void depth_ws_shutdown() {
    if (!g_depth_ws) return;
    std::lock_guard<std::mutex> lk(g_depth_ws->mu);
    g_depth_ws->release_all();
}

/* Heap-allocated leaky singleton: never destroyed at __cxa_finalize after libcudart unloads. */
DepthCudaWorkspace& get_depth_ws() {
    std::call_once(g_depth_ws_once, []() {
        g_depth_ws = new DepthCudaWorkspace();
        drone_cuda::register_shutdown_hook(depth_ws_shutdown);
    });
    return *g_depth_ws;
}

}  // namespace

extern "C" {

int drone_depth_obstacles_u16(
    const uint16_t* depth_u16, const uint8_t* ir_u8_opt,
    int width, int height,
    float roll, float pitch, float hagl,
    const DroneDepthConfig* cfg,
    uint16_t* out_dist72,
    int32_t* out_filtered_fly_pts) {
    if (!out_dist72) return -1;
    for (int i = 0; i < 72; ++i) out_dist72[i] = kUnknown;
    if (out_filtered_fly_pts) *out_filtered_fly_pts = 0;
    if (!depth_u16 || !cfg || width <= 0 || height <= 0) return -1;
    if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(hagl) || hagl < 0.0f) return 0;

    const int step = std::max(1, cfg->step);
    const int n_bins = std::max(1, std::min(72, cfg->n_bins));
    const int rmax_cm = std::max(1, static_cast<int>(cfg->rmax * 100.0f));
    const int stride = rmax_cm + 1;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);

    const int n_cols = (width + step - 1) / step;
    const int n_rows = (height + step - 1) / step;
    const int gy = (n_rows + 15) / 16;
    if (gy > DRONE_SM53_MAX_GRID_Y) return -1;

    DepthCudaWorkspace& ws = get_depth_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();

    DRONE_CUDA_CHECK(ws.depth_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.n_conf.ensure(72));
    DRONE_CUDA_CHECK(ws.cnt_guard.ensure(72));
    DRONE_CUDA_CHECK(ws.cnt_obs.ensure(72));
    DRONE_CUDA_CHECK(ws.hist.ensure(static_cast<size_t>(n_bins * stride)));
    DRONE_CUDA_CHECK(ws.d_fly_cnt.ensure(1));
    DRONE_CUDA_CHECK(ws.d_out72.ensure(72));
    DRONE_CUDA_CHECK(ws.h_fly_cnt.ensure(1));
    DRONE_CUDA_CHECK(ws.h_out72.ensure(72));

    std::memcpy(ws.depth_m.h_ptr, depth_u16, n_px * sizeof(uint16_t));
    const bool use_ir_sat = (ir_u8_opt != nullptr && cfg->ir_sat_thr > 0 && cfg->ir_sat_thr <= 255);
    if (use_ir_sat) {
        DRONE_CUDA_CHECK(ws.ir_m.ensure(n_px));
        std::memcpy(ws.ir_m.h_ptr, ir_u8_opt, n_px);
    }

    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.n_conf.ptr, 0, 72 * sizeof(int32_t), stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.cnt_guard.ptr, 0, 72 * sizeof(int32_t), stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.cnt_obs.ptr, 0, 72 * sizeof(int32_t), stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.hist.ptr, 0, static_cast<size_t>(n_bins * stride) * sizeof(int32_t), stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.d_fly_cnt.ptr, 0, sizeof(int32_t), stream));

    const float sx = (cfg->calib_w > 0) ? (static_cast<float>(width) / static_cast<float>(cfg->calib_w)) : 1.0f;
    const float sy = (cfg->calib_h > 0) ? (static_cast<float>(height) / static_cast<float>(cfg->calib_h)) : 1.0f;
    const float inv_fx = 1.0f / (cfg->fx * sx);
    const float inv_fy = 1.0f / (cfg->fy * sy);
    const float cx = cfg->cx * sx;
    const float cy = cfg->cy * sy;
    const float cq = std::cos(cfg->mount_pitch_rad), sq = std::sin(cfg->mount_pitch_rad);
    const float cr = std::cos(roll), sr = std::sin(roll);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float h_cam = (cfg->cam_dx != 0.0f) ? (hagl + sp * cfg->cam_dx + cp * cr * cfg->cam_dz) : (hagl + cfg->cam_dz);
    const float k_rad = kRadToDeg / cfg->inc_deg;
    const float b_off = 0.5f - cfg->off_deg / cfg->inc_deg;
    const int use_fly = (cfg->fly_min_nbrs > 0 && (cfg->fly_grad_mm > 0 || cfg->fly_rel_frac > 0.0f)) ? 1 : 0;

    dim3 blk(16, 16);
    dim3 grd(static_cast<unsigned int>((n_cols + 15) / 16), static_cast<unsigned int>(gy));

    k_depth_obstacles_accum<<<grd, blk, 0, stream>>>(
        ws.depth_m.d_ptr, use_ir_sat ? ws.ir_m.d_ptr : nullptr,
        width, height, step,
        inv_fx, inv_fy, cx, cy, cfg->scale,
        cq, sq, (cfg->mount_pitch_rad != 0.0f) ? 1 : 0,
        cr, sr, cp, sp,
        -cfg->above, h_cam - cfg->floor_margin, std::max(0.0f, cfg->floor_slope),
        cfg->rmin, cfg->rmax, cfg->rmax_clear, rmax_cm,
        k_rad, b_off, n_bins, stride,
        use_fly, cfg->fly_grad_mm, cfg->fly_rel_frac, cfg->fly_min_nbrs,
        use_ir_sat ? 1 : 0, cfg->ir_sat_thr,
        ws.n_conf.ptr, ws.cnt_guard.ptr, ws.cnt_obs.ptr, ws.hist.ptr, ws.d_fly_cnt.ptr);
    DRONE_CUDA_CHECK_LAUNCH();

    k_depth_obstacles_select<<<1, 128, 0, stream>>>(
        ws.n_conf.ptr, ws.cnt_guard.ptr, ws.cnt_obs.ptr, ws.hist.ptr,
        n_bins, stride, cfg->kth, cfg->min_pts, static_cast<uint16_t>(rmax_cm + 1),
        ws.d_out72.ptr);
    DRONE_CUDA_CHECK_LAUNCH();

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_out72.ptr, ws.d_out72.ptr, 72 * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_fly_cnt.ptr, ws.d_fly_cnt.ptr, sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::memcpy(out_dist72, ws.h_out72.ptr, 72 * sizeof(uint16_t));
    if (out_filtered_fly_pts) *out_filtered_fly_pts = ws.h_fly_cnt.ptr[0];
    return 0;
}

int drone_depth_virtual_lidar_u16(
    const uint16_t* depth_u16, const uint8_t* ir_u8_opt,
    int width, int height,
    float roll, float pitch, float hagl,
    const DroneDepthConfig* cfg,
    float lidar_z, float z_band_lo, float z_band_hi,
    int n_rays, int ray_min_pts,
    float* out_xy, float* out_ranges, float* out_angles,
    int max_rays, int* out_n_valid) {
    if (out_n_valid) *out_n_valid = 0;
    if (!depth_u16 || !cfg || !out_xy || !out_ranges || !out_angles ||
        width <= 0 || height <= 0 || n_rays <= 0 || max_rays <= 0) return -1;
    if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(hagl) || hagl < 0.0f) return 0;

    const int step = std::max(1, cfg->step);
    const int rmax_cm = std::max(1, static_cast<int>(cfg->rmax * 100.0f));
    const int stride = rmax_cm + 1;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);

    const int n_cols = (width + step - 1) / step;
    const int n_rows = (height + step - 1) / step;
    const int gy = (n_rows + 15) / 16;
    if (gy > DRONE_SM53_MAX_GRID_Y) return -1;

    DepthCudaWorkspace& ws = get_depth_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();

    DRONE_CUDA_CHECK(ws.depth_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.ray_cnt.ensure(static_cast<size_t>(n_rays)));
    DRONE_CUDA_CHECK(ws.ray_hist.ensure(static_cast<size_t>(n_rays * stride)));
    DRONE_CUDA_CHECK(ws.d_ray_r.ensure(static_cast<size_t>(n_rays)));
    DRONE_CUDA_CHECK(ws.h_ray_r.ensure(static_cast<size_t>(n_rays)));

    std::memcpy(ws.depth_m.h_ptr, depth_u16, n_px * sizeof(uint16_t));
    const bool use_ir_sat = (ir_u8_opt != nullptr && cfg->ir_sat_thr > 0 && cfg->ir_sat_thr <= 255);
    if (use_ir_sat) {
        DRONE_CUDA_CHECK(ws.ir_m.ensure(n_px));
        std::memcpy(ws.ir_m.h_ptr, ir_u8_opt, n_px);
    }
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.ray_cnt.ptr, 0, static_cast<size_t>(n_rays) * sizeof(int32_t), stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.ray_hist.ptr, 0, static_cast<size_t>(n_rays * stride) * sizeof(int32_t), stream));

    const float sx = (cfg->calib_w > 0) ? (static_cast<float>(width) / static_cast<float>(cfg->calib_w)) : 1.0f;
    const float sy = (cfg->calib_h > 0) ? (static_cast<float>(height) / static_cast<float>(cfg->calib_h)) : 1.0f;
    const float inv_fx = 1.0f / (cfg->fx * sx);
    const float inv_fy = 1.0f / (cfg->fy * sy);
    const float cx = cfg->cx * sx;
    const float cy = cfg->cy * sy;
    const float hfov_rad = 2.0f * std::atan(std::max(cx, static_cast<float>(width) - cx) * inv_fx);
    const float ang_min = -0.5f * hfov_rad;
    const float d_ang = hfov_rad / static_cast<float>(n_rays);
    const float cq = std::cos(cfg->mount_pitch_rad), sq = std::sin(cfg->mount_pitch_rad);
    const float cr = std::cos(roll), sr = std::sin(roll);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float h_cam = (cfg->cam_dx != 0.0f) ? (hagl + sp * cfg->cam_dx + cp * cr * cfg->cam_dz) : (hagl + cfg->cam_dz);
    const int use_fly = (cfg->fly_min_nbrs > 0 && (cfg->fly_grad_mm > 0 || cfg->fly_rel_frac > 0.0f)) ? 1 : 0;

    dim3 blk(16, 16);
    dim3 grd(static_cast<unsigned int>((n_cols + 15) / 16), static_cast<unsigned int>(gy));

    k_depth_vlidar_accum<<<grd, blk, 0, stream>>>(
        ws.depth_m.d_ptr, use_ir_sat ? ws.ir_m.d_ptr : nullptr,
        width, height, step,
        inv_fx, inv_fy, cx, cy, cfg->scale,
        cq, sq, (cfg->mount_pitch_rad != 0.0f) ? 1 : 0,
        cr, sr, cp, sp,
        h_cam, hagl + lidar_z, cp * cfg->cam_dx,
        z_band_lo, z_band_hi, cfg->floor_margin, std::max(0.0f, cfg->floor_slope),
        cfg->rmin, cfg->rmax, rmax_cm,
        ang_min, 1.0f / d_ang, n_rays, stride,
        use_fly, cfg->fly_grad_mm, cfg->fly_rel_frac, cfg->fly_min_nbrs,
        use_ir_sat ? 1 : 0, cfg->ir_sat_thr,
        ws.ray_cnt.ptr, ws.ray_hist.ptr);
    DRONE_CUDA_CHECK_LAUNCH();

    k_depth_vlidar_select<<<(n_rays + 127) / 128, 128, 0, stream>>>(
        ws.ray_cnt.ptr, ws.ray_hist.ptr, n_rays, stride, std::max(1, ray_min_pts), ws.d_ray_r.ptr);
    DRONE_CUDA_CHECK_LAUNCH();

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_ray_r.ptr, ws.d_ray_r.ptr,
                                     static_cast<size_t>(n_rays) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));

    int n_out = 0;
    for (int b = 0; b < n_rays && n_out < max_rays; ++b) {
        const float r_m = ws.h_ray_r.ptr[b];
        if (r_m > 0.0f) {
            const float ang = ang_min + (static_cast<float>(b) + 0.5f) * d_ang;
            out_ranges[n_out] = r_m;
            out_angles[n_out] = ang;
            out_xy[2 * n_out] = r_m * std::cos(ang);
            out_xy[2 * n_out + 1] = r_m * std::sin(ang);
            ++n_out;
        }
    }
    if (out_n_valid) *out_n_valid = n_out;
    return 0;
}

}  // extern "C"
