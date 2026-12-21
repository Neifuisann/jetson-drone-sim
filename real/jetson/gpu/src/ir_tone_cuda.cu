/*
 * ir_tone_cuda.cu - Maxwell (sm_53, CUDA 10.2) kernels for fused IR Photometric Log-LUT +
 *                   8x8 Tile-CLAHE + Glare Detection + Saturated-Depth Masking.
 *
 * Also exports CUDA backend introspection & explicit shutdown (drone_gpu_abi_version,
 * capabilities, device_info, drone_gpu_shutdown).
 * Compile target: nvcc -arch=sm_53 -O3 --use_fast_math -std=c++14
 */
#include "drone_gpu_api.h"
#include "cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#define DRONE_IR_CUDA_HOST_HELPERS
namespace {

inline int clamp_int_h(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline uint8_t clamp_u8_h(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }
inline bool ptrs_overlap_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    if (!a || !b || n == 0) return false;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return (ua < ub + n) && (ub < ua + n);
}

static const int kFastDxH[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
static const int kFastDyH[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

inline bool is_fast9_h(const uint8_t* row_ptr, int stride, int thr) {
    const int p = static_cast<int>(row_ptr[0]);
    if (p >= 248) return false;
    const int hi = p + thr, lo = p - thr;
    const int c0 = row_ptr[-3 * stride], c4 = row_ptr[3], c8 = row_ptr[3 * stride], c12 = row_ptr[-3];
    if (((c0 > hi) + (c4 > hi) + (c8 > hi) + (c12 > hi) < 2) &&
        ((c0 < lo) + (c4 < lo) + (c8 < lo) + (c12 < lo) < 2)) return false;
    uint32_t mh = 0, ml = 0;
    for (int k = 0; k < 16; ++k) {
        const int v = row_ptr[kFastDyH[k] * stride + kFastDxH[k]];
        if (v > hi) mh |= (1u << k);
        if (v < lo) ml |= (1u << k);
    }
    const uint32_t h32 = mh | (mh << 16);
    uint32_t h = h32 & (h32 >> 1); h &= (h >> 2); h &= (h >> 4);
    if ((h & (h32 >> 8) & 0xFFFFu) != 0u) return true;
    const uint32_t l32 = ml | (ml << 16);
    uint32_t l = l32 & (l32 >> 1); l &= (l >> 2); l &= (l >> 4);
    return (l & (l32 >> 8) & 0xFFFFu) != 0u;
}

void build_ellipse_h(int rx, int ry, std::vector<std::pair<int, int>>& offs) {
    offs.clear();
    for (int dy = -ry; dy <= ry; ++dy) {
        for (int dx = -rx; dx <= rx; ++dx) {
            const float nx = rx > 0 ? static_cast<float>(dx) / rx : 0.0f;
            const float ny = ry > 0 ? static_cast<float>(dy) / ry : 0.0f;
            if (nx * nx + ny * ny <= 1.0001f) offs.push_back(std::make_pair(dx, dy));
        }
    }
}

void dilate_bin_h(const uint8_t* src, uint8_t* dst, int w, int h,
                  const std::vector<std::pair<int, int>>& offs) {
    std::memset(dst, 0, static_cast<size_t>(w * h));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (!src[y * w + x]) continue;
            for (size_t k = 0; k < offs.size(); ++k) {
                const int nx = x + offs[k].first, ny = y + offs[k].second;
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) dst[ny * w + nx] = 255;
            }
        }
    }
}

void apply_glare_clamp_host(
    const uint8_t* raw_src, uint8_t* out, int w, int h,
    int glare_thr, int gx0, int gy0, int gx1, int gy1,
    float glare_blob_max_frac, float glare_blob_min_density) {
    const int y0 = std::max(0, gy0 - 40), y1 = std::min(h, gy1 + 41);
    const int x0 = std::max(0, gx0 - 40), x1 = std::min(w, gx1 + 41);
    const int rw = x1 - x0, rh = y1 - y0;
    if (rw < 4 || rh < 4) return;
    const int sw = std::max(4, (rw + 3) / 4), sh = std::max(4, (rh + 3) / 4);
    const int ssz = sw * sh;
    std::vector<uint8_t> g_area(static_cast<size_t>(ssz), 0), g_sm(static_cast<size_t>(ssz), 0);
    for (int sy = 0; sy < sh; ++sy) {
        const int py0 = y0 + (sy * rh) / sh, py1 = std::max(py0 + 1, y0 + ((sy + 1) * rh) / sh);
        for (int sx = 0; sx < sw; ++sx) {
            const int px0 = x0 + (sx * rw) / sw, px1 = std::max(px0 + 1, x0 + ((sx + 1) * rw) / sw);
            int cnt = 0, hit = 0;
            for (int py = py0; py < py1; ++py)
                for (int px = px0; px < px1; ++px) { ++cnt; if (raw_src[py * w + px] >= glare_thr) ++hit; }
            if (hit > 0) {
                g_area[sy * sw + sx] = static_cast<uint8_t>((hit * 255 + cnt / 2) / cnt);
                g_sm[sy * sw + sx] = 255;
            }
        }
    }
    std::vector<std::pair<int, int>> k_in, k_ring;
    build_ellipse_h(3, 3, k_in); build_ellipse_h(2, 2, k_ring);
    std::vector<uint8_t> in_sm(static_cast<size_t>(ssz), 0), out_sm(static_cast<size_t>(ssz), 0);
    dilate_bin_h(g_sm.data(), in_sm.data(), sw, sh, k_in);
    if (glare_blob_max_frac > 0.0f && glare_blob_max_frac < 1.0f) {
        const float max_area = glare_blob_max_frac * static_cast<float>(w * h) / 16.0f;
        std::vector<int> vis(static_cast<size_t>(ssz), 0), comp, queue;
        for (int idx = 0; idx < ssz; ++idx) {
            if (!in_sm[idx] || vis[idx]) continue;
            comp.clear(); queue.clear(); vis[idx] = 1; queue.push_back(idx);
            size_t qh = 0; int asum = 0;
            while (qh < queue.size()) {
                int cur = queue[qh++]; comp.push_back(cur); asum += g_area[cur];
                int cx = cur % sw, cy = cur / sw;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = cy + dy; if (ny < 0 || ny >= sh) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = cx + dx; if (nx < 0 || nx >= sw) continue;
                        int ni = ny * sw + nx;
                        if (in_sm[ni] && !vis[ni]) { vis[ni] = 1; queue.push_back(ni); }
                    }
                }
            }
            if (static_cast<float>(comp.size()) > max_area &&
                static_cast<float>(asum) / (255.0f * static_cast<float>(comp.size())) < glare_blob_min_density) {
                for (size_t k = 0; k < comp.size(); ++k) in_sm[comp[k]] = 0;
            }
        }
    }
    dilate_bin_h(in_sm.data(), out_sm.data(), sw, sh, k_ring);
    int rhist[256] = {0}, rcnt = 0;
    for (int sy = 0; sy < sh; ++sy) {
        int py = clamp_int_h(y0 + (sy * rh) / sh, y0, y1 - 1);
        for (int sx = 0; sx < sw; ++sx) {
            if (out_sm[sy * sw + sx] && !in_sm[sy * sw + sx]) {
                int px = clamp_int_h(x0 + (sx * rw) / sw, x0, x1 - 1);
                ++rhist[out[py * w + px]]; ++rcnt;
            }
        }
    }
    int fill_val = 128;
    if (rcnt > 0) {
        int acc = 0, half_c = rcnt / 2;
        for (int b = 0; b < 256; ++b) { acc += rhist[b]; if (acc > half_c) { fill_val = b; break; } }
    }
    static const float kG7[7] = {0.03663f, 0.11128f, 0.21675f, 0.27068f, 0.21675f, 0.11128f, 0.03663f};
    std::vector<float> tmp_g(static_cast<size_t>(ssz), 0.0f);
    std::vector<uint8_t> a_sm(static_cast<size_t>(ssz), 0);
    for (int sy = 0; sy < sh; ++sy)
        for (int sx = 0; sx < sw; ++sx) {
            float acc = 0.0f;
            for (int k = -3; k <= 3; ++k) acc += kG7[k + 3] * in_sm[sy * sw + clamp_int_h(sx + k, 0, sw - 1)];
            tmp_g[sy * sw + sx] = acc;
        }
    for (int sy = 0; sy < sh; ++sy)
        for (int sx = 0; sx < sw; ++sx) {
            float acc = 0.0f;
            for (int k = -3; k <= 3; ++k) acc += kG7[k + 3] * tmp_g[clamp_int_h(sy + k, 0, sh - 1) * sw + sx];
            a_sm[sy * sw + sx] = clamp_u8_h(static_cast<int>(acc + 0.5f));
        }
    const float sc_x = static_cast<float>(sw) / static_cast<float>(rw);
    const float sc_y = static_cast<float>(sh) / static_cast<float>(rh);
    // Precompute horizontal weights once per image, not once per row.
    std::vector<int> xlo(rw), xhi(rw);
    std::vector<float> xweight(rw);
    for (int rx = 0; rx < rw; ++rx) {
        const float fx = (static_cast<float>(rx) + 0.5f) * sc_x - 0.5f;
        xlo[rx] = clamp_int_h(static_cast<int>(std::floor(fx)), 0, sw - 1);
        xhi[rx] = std::min(xlo[rx] + 1, sw - 1);
        xweight[rx] = std::max(0.0f, std::min(1.0f, fx - static_cast<float>(xlo[rx])));
    }
    for (int ry = 0; ry < rh; ++ry) {
        float fy = (static_cast<float>(ry) + 0.5f) * sc_y - 0.5f;
        int sy0 = clamp_int_h(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int sy1 = clamp_int_h(sy0 + 1, 0, sh - 1);
        float wy = std::max(0.0f, std::min(1.0f, fy - static_cast<float>(sy0)));
        uint8_t* orow = out + (y0 + ry) * w + x0;
        // Outside the nonzero alpha support the blend is exactly the identity.
        int lo = 0, hi = sw - 1;
        while (lo < sw && !(a_sm[sy0 * sw + lo] | a_sm[sy1 * sw + lo])) ++lo;
        if (lo == sw) continue;
        while (hi > lo && !(a_sm[sy0 * sw + hi] | a_sm[sy1 * sw + hi])) --hi;
        int first = static_cast<int>(std::lower_bound(xhi.begin(), xhi.end(), lo) - xhi.begin());
        int last = static_cast<int>(std::upper_bound(xlo.begin(), xlo.end(), hi) - xlo.begin());
        for (int rx = first; rx < last; ++rx) {
            int sx0 = xlo[rx], sx1 = xhi[rx];
            float wx = xweight[rx];
            float top = static_cast<float>(a_sm[sy0 * sw + sx0]) * (1.0f - wx) +
                        static_cast<float>(a_sm[sy0 * sw + sx1]) * wx;
            float bot = static_cast<float>(a_sm[sy1 * sw + sx0]) * (1.0f - wx) +
                        static_cast<float>(a_sm[sy1 * sw + sx1]) * wx;
            int av = static_cast<int>(top * (1.0f - wy) + bot * wy + 0.5f);
            if (av > 0) {
                int ov = orow[rx];
                orow[rx] = static_cast<uint8_t>((ov * (255 - av) + fill_val * av + 127) / 255);
            }
        }
    }
}

__constant__ uint8_t c_ir_lut[256];

/* Pass 1: One block per CLAHE tile (e.g. 8x8 = 64 blocks x 256 threads).
 * Computes LUT-mapped 256-bin histogram in shared memory, applies OpenCV-exact clip +
 * excess redistribution + Hillis-Steele CDF scan, and tracks raw glare pixel count + bbox
 * into L2-cached device memory d_glare_stats (NEVER mapped host memory). */
__global__ void k_clahe_tile_hist_cdf(
    const uint8_t* __restrict__ src,
    int width, int height,
    int tiles_x, int tiles_y,
    float clahe_clip,
    int glare_thr,
    uint8_t* __restrict__ d_tile_luts,
    int32_t* __restrict__ d_glare_stats /* device mem: [cnt, x0, y0, x1, y1] */) {
    __shared__ uint8_t local_lut[256];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_scan[256];
    __shared__ int32_t s_gcnt;
    __shared__ int32_t s_gx0, s_gy0, s_gx1, s_gy1;

    const int tid = threadIdx.x;
    local_lut[tid] = c_ir_lut[tid];
    s_hist[tid] = 0;
    if (tid == 0) {
        s_gcnt = 0;
        s_gx0 = width;
        s_gy0 = height;
        s_gx1 = -1;
        s_gy1 = -1;
    }
    __syncthreads();

    const int ti = blockIdx.x;
    const int tj = blockIdx.y;
    const int tw = width / tiles_x;
    const int th = height / tiles_y;
    const int x_start = ti * tw;
    const int x_end = (ti == tiles_x - 1) ? width : (ti + 1) * tw;
    const int y_start = tj * th;
    const int y_end = (tj == tiles_y - 1) ? height : (tj + 1) * th;
    const int tile_w = x_end - x_start;
    const int tile_h = y_end - y_start;
    const int tile_px = tile_w * tile_h;
    const bool check_glare = (glare_thr > 0 && glare_thr <= 255);

    int32_t l_gcnt = 0;
    int32_t l_gx0 = width, l_gy0 = height, l_gx1 = -1, l_gy1 = -1;

    for (int idx = tid; idx < tile_px; idx += blockDim.x) {
        const int lx = idx % tile_w;
        const int ly = idx / tile_w;
        const int gx = x_start + lx;
        const int gy = y_start + ly;
        const uint8_t raw = __ldg(&src[gy * width + gx]);
        const uint8_t v = local_lut[raw];
        atomicAdd(&s_hist[v], 1u);
        if (check_glare && static_cast<int>(raw) >= glare_thr) {
            ++l_gcnt;
            if (gx < l_gx0) l_gx0 = gx;
            if (gx > l_gx1) l_gx1 = gx;
            if (gy < l_gy0) l_gy0 = gy;
            if (gy > l_gy1) l_gy1 = gy;
        }
    }
    if (l_gcnt > 0) {
        atomicAdd(&s_gcnt, l_gcnt);
        atomicMin(&s_gx0, l_gx0);
        atomicMin(&s_gy0, l_gy0);
        atomicMax(&s_gx1, l_gx1);
        atomicMax(&s_gy1, l_gy1);
    }
    __syncthreads();

    if (tid == 0 && s_gcnt > 0 && d_glare_stats != nullptr) {
        atomicAdd(&d_glare_stats[0], s_gcnt);
        atomicMin(&d_glare_stats[1], s_gx0);
        atomicMin(&d_glare_stats[2], s_gy0);
        atomicMax(&d_glare_stats[3], s_gx1);
        atomicMax(&d_glare_stats[4], s_gy1);
    }

    /* Clip histogram at clip_lim and sum clipped excess via shared reduction */
    const uint32_t clip_lim = max(1u, static_cast<uint32_t>(clahe_clip * static_cast<float>(tile_px) / 256.0f));
    uint32_t h_val = s_hist[tid];
    uint32_t excess = 0;
    if (h_val > clip_lim) {
        excess = h_val - clip_lim;
        h_val = clip_lim;
    }
    s_scan[tid] = excess;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_scan[tid] += s_scan[tid + stride];
        __syncthreads();
    }

    const uint32_t total_clipped = s_scan[0];
    /* CRITICAL P0 WAR barrier: every warp must finish reading s_scan[0] BEFORE Warp 0
     * overwrites s_scan[0] with h_val below! */
    __syncthreads();

    const uint32_t redist = total_clipped >> 8;
    const uint32_t residual = total_clipped - (redist << 8);
    h_val += redist;
    if (residual > 0) {
        const uint32_t step = max(256u / residual, 1u);
        if ((static_cast<uint32_t>(tid) % step) == 0 && (static_cast<uint32_t>(tid) / step) < residual) {
            h_val += 1u;
        }
    }

    /* 256-thread inclusive Hillis-Steele prefix sum for tile CDF */
    s_scan[tid] = h_val;
    __syncthreads();
    for (int offset = 1; offset < 256; offset <<= 1) {
        uint32_t add_v = (tid >= offset) ? s_scan[tid - offset] : 0u;
        __syncthreads();
        s_scan[tid] += add_v;
        __syncthreads();
    }

    const float scale = 255.0f / static_cast<float>(tile_px);
    const int cdf_u8 = __float2int_rn(static_cast<float>(s_scan[tid]) * scale);
    d_tile_luts[(tj * tiles_x + ti) * 256 + tid] =
        static_cast<uint8_t>(cdf_u8 < 0 ? 0 : (cdf_u8 > 255 ? 255 : cdf_u8));
}

/* Pass 2: Fused LUT + bilinear tile CDF interpolation (ZERO intermediate full-frame buffer!).
 * d_tile_luts is 16 KB (8x8x256 B) -> 100% resident in Maxwell's 48 KB read-only __ldg() cache. */
__global__ void k_lut_clahe_interp(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width, int height,
    int tiles_x, int tiles_y,
    const uint8_t* __restrict__ d_tile_luts, int tw, int th) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float txf = static_cast<float>(x) / static_cast<float>(tw) - 0.5f;
    const float tyf = static_cast<float>(y) / static_cast<float>(th) - 0.5f;

    int x1 = static_cast<int>(floorf(txf));
    float xa = txf - static_cast<float>(x1);
    int x2 = x1 + 1;
    if (x1 < 0) { x1 = 0; x2 = 0; xa = 0.0f; }
    else if (x2 >= tiles_x) { x1 = tiles_x - 1; x2 = tiles_x - 1; xa = 0.0f; }

    int y1 = static_cast<int>(floorf(tyf));
    float ya = tyf - static_cast<float>(y1);
    int y2 = y1 + 1;
    if (y1 < 0) { y1 = 0; y2 = 0; ya = 0.0f; }
    else if (y2 >= tiles_y) { y1 = tiles_y - 1; y2 = tiles_y - 1; ya = 0.0f; }

    const uint8_t v = c_ir_lut[__ldg(&src[y * width + x])];
    const int r1 = y1 * tiles_x * 256;
    const int r2 = y2 * tiles_x * 256;
    const float tl = static_cast<float>(__ldg(&d_tile_luts[r1 + x1 * 256 + v]));
    const float tr = static_cast<float>(__ldg(&d_tile_luts[r1 + x2 * 256 + v]));
    const float bl = static_cast<float>(__ldg(&d_tile_luts[r2 + x1 * 256 + v]));
    const float br = static_cast<float>(__ldg(&d_tile_luts[r2 + x2 * 256 + v]));

    const float top = tl * (1.0f - xa) + tr * xa;
    const float bot = bl * (1.0f - xa) + br * xa;
    const int out_v = __float2int_rn(top * (1.0f - ya) + bot * ya);
    dst[y * width + x] = static_cast<uint8_t>(out_v < 0 ? 0 : (out_v > 255 ? 255 : out_v));
}

/* LUT-only kernel with block-level shared-memory glare reduction -> L2-cached DeviceBuf atomics
 * (zero per-pixel global atomics; zero early returns before __syncthreads!). */
__global__ void k_lut_only_glare(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int width, int height,
    int glare_thr,
    int32_t* __restrict__ d_glare_stats /* device mem [5] */) {
    __shared__ int32_t s_gcnt;
    __shared__ int32_t s_gx0, s_gy0, s_gx1, s_gy1;

    const bool is_t0 = (threadIdx.x == 0 && threadIdx.y == 0);
    if (is_t0) {
        s_gcnt = 0;
        s_gx0 = width;
        s_gy0 = height;
        s_gx1 = -1;
        s_gy1 = -1;
    }
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const uint8_t raw = __ldg(&src[y * width + x]);
        dst[y * width + x] = c_ir_lut[raw];
        if (glare_thr > 0 && static_cast<int>(raw) >= glare_thr && d_glare_stats != nullptr) {
            atomicAdd(&s_gcnt, 1);
            atomicMin(&s_gx0, x);
            atomicMin(&s_gy0, y);
            atomicMax(&s_gx1, x);
            atomicMax(&s_gy1, y);
        }
    }
    __syncthreads();

    if (is_t0 && s_gcnt > 0 && d_glare_stats != nullptr) {
        atomicAdd(&d_glare_stats[0], s_gcnt);
        atomicMin(&d_glare_stats[1], s_gx0);
        atomicMin(&d_glare_stats[2], s_gy0);
        atomicMax(&d_glare_stats[3], s_gx1);
        atomicMax(&d_glare_stats[4], s_gy1);
    }
}

/* 1/4-scale circular dilation on sw x sh (16x fewer threads than full-res!) +
 * block-level shared-memory count -> single L2-cached DeviceBuf atomic per block. */
__global__ void k_sat_dilate_small(
    const uint8_t* __restrict__ small_in,
    uint8_t* __restrict__ small_dil,
    int sw, int sh, int r,
    int32_t* __restrict__ d_dil_cnt /* device mem [1] */) {
    __shared__ int32_t s_cnt;
    const bool is_t0 = (threadIdx.x == 0 && threadIdx.y == 0);
    if (is_t0) s_cnt = 0;
    __syncthreads();

    const int sx = blockIdx.x * blockDim.x + threadIdx.x;
    const int sy = blockIdx.y * blockDim.y + threadIdx.y;
    if (sx < sw && sy < sh) {
        bool hit = false;
        if (r <= 0) {
            hit = (__ldg(&small_in[sy * sw + sx]) != 0);
        } else {
            const int r2 = r * r;
            const int y0 = max(0, sy - r);
            const int y1 = min(sh - 1, sy + r);
            const int x0 = max(0, sx - r);
            const int x1 = min(sw - 1, sx + r);
            for (int ny = y0; ny <= y1 && !hit; ++ny) {
                const int dy = ny - sy;
                const int dy2 = dy * dy;
                const uint8_t* srow = small_in + ny * sw;
                for (int nx = x0; nx <= x1; ++nx) {
                    const int dx = nx - sx;
                    if (dx * dx + dy2 <= r2 && __ldg(&srow[nx]) != 0) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        small_dil[sy * sw + sx] = hit ? 255 : 0;
        if (hit) atomicAdd(&s_cnt, 1);
    }
    __syncthreads();

    if (is_t0 && s_cnt > 0 && d_dil_cnt != nullptr) {
        atomicAdd(d_dil_cnt, s_cnt);
    }
}

/* Full-res depth zeroing from pre-dilated 1/4-scale mask (1 L1/L2 lookup per pixel, ZERO loops, ZERO atomics). */
__global__ void k_sat_apply_depth(
    const uint16_t* __restrict__ depth_in,
    uint16_t* __restrict__ depth_out,
    const uint8_t* __restrict__ small_dil,
    int width, int height, int sw) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const uint8_t hit = __ldg(&small_dil[(y >> 2) * sw + (x >> 2)]);
    depth_out[y * width + x] = hit ? 0 : __ldg(&depth_in[y * width + x]);
}

struct IrCudaWorkspace {
    std::mutex mu;
    drone_cuda::ModuleStream stream;
    drone_cuda::MappedStreamBuf<uint8_t> src_m, src2_m;
    drone_cuda::MappedStreamBuf<uint8_t> dst_m, dst2_m;
    drone_cuda::DeviceBuf<uint8_t> tile_luts, tile_luts2;
    /* All atomic counters live in L2-cached DeviceBuf; transferred via 20-40B async D2H */
    drone_cuda::DeviceBuf<int32_t> d_glare_stats;
    drone_cuda::PinnedHostBuf<int32_t> h_glare_init;
    drone_cuda::PinnedHostBuf<int32_t> h_glare_out;
    drone_cuda::MappedStreamBuf<uint16_t> depth_in_m;
    drone_cuda::MappedStreamBuf<uint16_t> depth_out_m;
    drone_cuda::PinnedHostBuf<uint8_t> small_h;
    drone_cuda::DeviceBuf<uint8_t> small_d, small_dil_d;
    drone_cuda::DeviceBuf<int32_t> d_dil_cnt;
    drone_cuda::PinnedHostBuf<int32_t> h_dil_cnt;

    void release_all() {
        stream.release();
        src_m.release();
        src2_m.release();
        dst_m.release();
        dst2_m.release();
        tile_luts.release();
        tile_luts2.release();
        d_glare_stats.release();
        h_glare_init.release();
        h_glare_out.release();
        depth_in_m.release();
        depth_out_m.release();
        small_h.release();
        small_d.release();
        small_dil_d.release();
        d_dil_cnt.release();
        h_dil_cnt.release();
    }
};

IrCudaWorkspace* g_ir_ws = nullptr;
std::once_flag g_ir_ws_once;

void ir_ws_shutdown() {
    if (!g_ir_ws) return;
    std::lock_guard<std::mutex> lk(g_ir_ws->mu);
    g_ir_ws->release_all();
}

/* Heap-allocated leaky singleton: never destroyed at __cxa_finalize after libcudart unloads. */
IrCudaWorkspace& get_ir_ws() {
    std::call_once(g_ir_ws_once, []() {
        g_ir_ws = new IrCudaWorkspace();
        drone_cuda::register_shutdown_hook(ir_ws_shutdown);
    });
    return *g_ir_ws;
}

int enqueue_ir_lut_clahe_locked(
    cudaStream_t stream,
    const uint8_t* d_src, uint8_t* d_dst,
    int width, int height,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr,
    drone_cuda::DeviceBuf<uint8_t>& tile_luts,
    int32_t* d_glare5) {
    const int gx = (width + 15) / 16;
    const int gy = (height + 15) / 16;
    if (gy > DRONE_SM53_MAX_GRID_Y || tiles_y > DRONE_SM53_MAX_GRID_Y) return -1;
    dim3 blk2d(16, 16);
    dim3 grd2d(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));

    if (clahe_clip <= 0.0f || tiles_x <= 1 || tiles_y <= 1 ||
        width < tiles_x || height < tiles_y) {
        k_lut_only_glare<<<grd2d, blk2d, 0, stream>>>(
            d_src, d_dst, width, height, glare_thr, d_glare5);
        DRONE_CUDA_CHECK_LAUNCH();
    } else {
        DRONE_CUDA_CHECK(tile_luts.ensure(static_cast<size_t>(tiles_x * tiles_y * 256)));
        dim3 grd_tiles(static_cast<unsigned int>(tiles_x), static_cast<unsigned int>(tiles_y));
        k_clahe_tile_hist_cdf<<<grd_tiles, 256, 0, stream>>>(
            d_src, width, height, tiles_x, tiles_y,
            clahe_clip, glare_thr, tile_luts.ptr, d_glare5);
        DRONE_CUDA_CHECK_LAUNCH();
        k_lut_clahe_interp<<<grd2d, blk2d, 0, stream>>>(
            d_src, d_dst, width, height, tiles_x, tiles_y, tile_luts.ptr, width / tiles_x, height / tiles_y);
        DRONE_CUDA_CHECK_LAUNCH();
    }
    return 0;
}

}  // namespace

extern "C" {

int drone_gpu_abi_version(void) {
    return DRONE_GPU_ABI_VERSION;
}

uint32_t drone_gpu_capabilities(void) {
    uint32_t caps = DRONE_CAP_CPU_CPP | DRONE_CAP_CUDA_GPU;
#if defined(__aarch64__)
    caps |= DRONE_CAP_NEON;
#endif
    return caps;
}

const char* drone_gpu_backend_name(void) {
    return "cuda_sm53";
}

int drone_gpu_device_info(char* name_buf, int name_buf_len,
                          int* cc_major, int* cc_minor,
                          int* sm_count, size_t* total_mem_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    if (name_buf && name_buf_len > 0) {
        std::snprintf(name_buf, static_cast<size_t>(name_buf_len), "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (sm_count) *sm_count = prop.multiProcessorCount;
    if (total_mem_bytes) *total_mem_bytes = prop.totalGlobalMem;
    return 0;
}

int drone_gpu_shutdown(void) {
    drone_cuda::run_shutdown_hooks();
    return 0;
}

int drone_ir_lut_clahe_u8(
    const uint8_t* src, uint8_t* dst, int width, int height,
    const uint8_t* lut256,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr, float glare_max_frac,
    int32_t* out_glare_count, int32_t out_glare_bbox[4]) {
    if (!src || !dst || !lut256 || width <= 0 || height <= 0) return -1;
    (void)glare_max_frac;

    IrCudaWorkspace& ws = get_ir_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    cudaStream_t stream = ws.stream.get();
    drone_cuda::StreamErrorSyncGuard sync_guard(stream);

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    DRONE_CUDA_CHECK(ws.src_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.dst_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.d_glare_stats.ensure(10));
    DRONE_CUDA_CHECK(ws.h_glare_init.ensure(10));
    DRONE_CUDA_CHECK(ws.h_glare_out.ensure(10));

    std::memcpy(ws.src_m.h_ptr, src, n_px);
    ws.h_glare_init.ptr[0] = 0;
    ws.h_glare_init.ptr[1] = width;
    ws.h_glare_init.ptr[2] = height;
    ws.h_glare_init.ptr[3] = -1;
    ws.h_glare_init.ptr[4] = -1;

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.d_glare_stats.ptr, ws.h_glare_init.ptr,
                                     5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_ir_lut, lut256, 256, 0,
                                             cudaMemcpyHostToDevice, stream));

    if (enqueue_ir_lut_clahe_locked(stream, ws.src_m.d_ptr, ws.dst_m.d_ptr,
                                    width, height, clahe_clip, tiles_x, tiles_y,
                                    glare_thr, ws.tile_luts, ws.d_glare_stats.ptr) != 0) {
        (void)cudaStreamSynchronize(stream);
        sync_guard.disarm();
        return -1;
    }

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_glare_out.ptr, ws.d_glare_stats.ptr,
                                     5 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    sync_guard.disarm();

    std::memcpy(dst, ws.dst_m.h_ptr, n_px);
    const int32_t gcnt = ws.h_glare_out.ptr[0];
    if (out_glare_count) *out_glare_count = gcnt;
    if (out_glare_bbox) {
        out_glare_bbox[0] = (gcnt > 0) ? ws.h_glare_out.ptr[1] : 0;
        out_glare_bbox[1] = (gcnt > 0) ? ws.h_glare_out.ptr[2] : 0;
        out_glare_bbox[2] = (gcnt > 0) ? ws.h_glare_out.ptr[3] : 0;
        out_glare_bbox[3] = (gcnt > 0) ? ws.h_glare_out.ptr[4] : 0;
    }
    return 0;
}

int drone_mask_saturated_depth_u16(
    const uint16_t* depth_in, const uint8_t* ir_u8,
    uint16_t* depth_out, int width, int height,
    int thr, float grow_px, float* out_masked_frac) {
    if (!depth_in || !ir_u8 || !depth_out || width <= 0 || height <= 0) return -1;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (thr <= 0 || thr > 255) {
        if (depth_out != depth_in) std::memcpy(depth_out, depth_in, n_px * sizeof(uint16_t));
        if (out_masked_frac) *out_masked_frac = 0.0f;
        return 0;
    }

    const int sw = (width + 3) / 4;
    const int sh = (height + 3) / 4;
    const size_t ssz = static_cast<size_t>(sw) * static_cast<size_t>(sh);

    /* Fast 1/4-scale CPU pre-scan (~19 KB -> < 0.01 ms): avoids 307 KB H2D + GPU launch/sync
     * whenever n_sat == 0, AND avoids uploading full-res ir_u8 even when n_sat > 0! */
    IrCudaWorkspace& ws = get_ir_ws();
    std::lock_guard<std::mutex> lk(ws.mu);
    DRONE_CUDA_CHECK(ws.small_h.ensure(ssz));

    int n_sat = 0;
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* irow = ir_u8 + (sy * 4) * width;
        uint8_t* srow = ws.small_h.ptr + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            const uint8_t v = (static_cast<int>(irow[sx * 4]) >= thr) ? 255 : 0;
            srow[sx] = v;
            if (v) ++n_sat;
        }
    }

    if (n_sat == 0) {
        if (depth_out != depth_in) std::memcpy(depth_out, depth_in, n_px * sizeof(uint16_t));
        if (out_masked_frac) *out_masked_frac = 0.0f;
        return 0;
    }

    const int gy_f = (height + 15) / 16;
    if (gy_f > DRONE_SM53_MAX_GRID_Y) return -1;

    cudaStream_t stream = ws.stream.get();
    drone_cuda::StreamErrorSyncGuard sync_guard(stream);
    DRONE_CUDA_CHECK(ws.small_d.ensure(ssz));
    DRONE_CUDA_CHECK(ws.small_dil_d.ensure(ssz));
    DRONE_CUDA_CHECK(ws.d_dil_cnt.ensure(1));
    DRONE_CUDA_CHECK(ws.h_dil_cnt.ensure(1));
    DRONE_CUDA_CHECK(ws.depth_in_m.ensure(n_px));
    DRONE_CUDA_CHECK(ws.depth_out_m.ensure(n_px));

    std::memcpy(ws.depth_in_m.h_ptr, depth_in, n_px * sizeof(uint16_t));
    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.small_d.ptr, ws.small_h.ptr, ssz,
                                     cudaMemcpyHostToDevice, stream));
    DRONE_CUDA_CHECK(cudaMemsetAsync(ws.d_dil_cnt.ptr, 0, sizeof(int32_t), stream));

    const int r = std::max(0, static_cast<int>(std::ceil(grow_px / 4.0f)));
    dim3 blk(16, 16);
    dim3 grd_s(static_cast<unsigned int>((sw + 15) / 16),
               static_cast<unsigned int>((sh + 15) / 16));
    k_sat_dilate_small<<<grd_s, blk, 0, stream>>>(
        ws.small_d.ptr, ws.small_dil_d.ptr, sw, sh, r, ws.d_dil_cnt.ptr);
    DRONE_CUDA_CHECK_LAUNCH();

    dim3 grd_f(static_cast<unsigned int>((width + 15) / 16),
               static_cast<unsigned int>(gy_f));
    k_sat_apply_depth<<<grd_f, blk, 0, stream>>>(
        ws.depth_in_m.d_ptr, ws.depth_out_m.d_ptr, ws.small_dil_d.ptr, width, height, sw);
    DRONE_CUDA_CHECK_LAUNCH();

    DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_dil_cnt.ptr, ws.d_dil_cnt.ptr, sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
    sync_guard.disarm();

    std::memcpy(depth_out, ws.depth_out_m.h_ptr, n_px * sizeof(uint16_t));
    if (out_masked_frac) {
        *out_masked_frac = static_cast<float>(ws.h_dil_cnt.ptr[0]) / static_cast<float>(ssz);
    }
    return 0;
}

int drone_ir_roi_metrics_u8(
    const uint8_t* img, int width, int height,
    int roi_x0, int roi_y0, int roi_x1, int roi_y1,
    int compute_grad, int compute_texture,
    DroneIrMetrics* out_metrics) {
    if (!img || !out_metrics || width <= 0 || height <= 0) return -1;
    std::memset(out_metrics, 0, sizeof(DroneIrMetrics));
    out_metrics->p50_roi = std::numeric_limits<float>::quiet_NaN();
    out_metrics->mean_full = std::numeric_limits<float>::quiet_NaN();
    out_metrics->grad_score = std::numeric_limits<float>::quiet_NaN();

    const int x0 = clamp_int_h(roi_x0, 0, width), y0 = clamp_int_h(roi_y0, 0, height);
    const int x1 = clamp_int_h(roi_x1, x0, width), y1 = clamp_int_h(roi_y1, y0, height);
    uint64_t fsum = 0; int fcnt = 0;
    for (int y = 0; y < height; y += 4) {
        const uint8_t* row = img + y * width;
        for (int x = 0; x < width; x += 4) { fsum += row[x]; ++fcnt; }
    }
    if (fcnt > 0) out_metrics->mean_full = static_cast<float>(static_cast<double>(fsum) / fcnt);

    int hist[256] = {0}, rcnt = 0;
    for (int y = y0; y < y1; y += 4) {
        const uint8_t* row = img + y * width;
        for (int x = x0; x < x1; x += 4) { ++hist[row[x]]; ++rcnt; }
    }
    if (rcnt > 0) {
        const int mid = rcnt / 2; int acc = 0, lo_b = 0, hi_b = 0; bool got_lo = false;
        if (rcnt & 1) {
            for (int b = 0; b < 256; ++b) { acc += hist[b]; if (acc >= mid + 1) { lo_b = b; break; } }
            out_metrics->p50_roi = static_cast<float>(lo_b);
        } else {
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (!got_lo && acc >= mid) { lo_b = b; got_lo = true; }
                if (acc >= mid + 1) { hi_b = b; break; }
            }
            out_metrics->p50_roi = 0.5f * static_cast<float>(lo_b + hi_b);
        }
        int sc = 0; for (int b = 250; b < 256; ++b) sc += hist[b];
        out_metrics->sat_frac_roi = static_cast<float>(sc) / rcnt;
    }

    if (compute_grad) {
        const int sw = (x1 - x0 + 3) / 4, sh = (y1 - y0 + 3) / 4;
        if (sw >= 3 && sh >= 3) {
            std::vector<uint8_t> sub(static_cast<size_t>(sw * sh));
            for (int sy = 0; sy < sh; ++sy)
                for (int sx = 0; sx < sw; ++sx) sub[sy * sw + sx] = img[(y0 + sy * 4) * width + (x0 + sx * 4)];
            std::vector<float> gmag(static_cast<size_t>(sw * sh), 0.0f);
            for (int sy = 0; sy < sh; ++sy) {
                const int ym1 = sy == 0 ? 1 : sy - 1, yp1 = sy == sh - 1 ? sh - 2 : sy + 1;
                for (int sx = 0; sx < sw; ++sx) {
                    bool sat = false;
                    for (int dy = std::max(0, sy - 1); dy <= std::min(sh - 1, sy + 1) && !sat; ++dy)
                        for (int dx = std::max(0, sx - 1); dx <= std::min(sw - 1, sx + 1); ++dx)
                            if (sub[dy * sw + dx] >= 250) { sat = true; break; }
                    if (sat) continue;
                    const int xm1 = sx == 0 ? 1 : sx - 1, xp1 = sx == sw - 1 ? sw - 2 : sx + 1;
                    float gx = (sub[ym1 * sw + xp1] + 2.0f * sub[sy * sw + xp1] + sub[yp1 * sw + xp1]) -
                               (sub[ym1 * sw + xm1] + 2.0f * sub[sy * sw + xm1] + sub[yp1 * sw + xm1]);
                    float gy = (sub[yp1 * sw + xm1] + 2.0f * sub[yp1 * sw + sx] + sub[yp1 * sw + xp1]) -
                               (sub[ym1 * sw + xm1] + 2.0f * sub[ym1 * sw + sx] + sub[ym1 * sw + xp1]);
                    gmag[sy * sw + sx] = std::sqrt(gx * gx + gy * gy);
                }
            }
            const size_t k0 = static_cast<size_t>(0.70 * static_cast<double>(gmag.size()));
            if (k0 < gmag.size()) {
                std::nth_element(gmag.begin(), gmag.begin() + static_cast<std::ptrdiff_t>(k0), gmag.end());
                double s = 0.0; for (size_t i = k0; i < gmag.size(); ++i) s += gmag[i];
                out_metrics->grad_score = static_cast<float>(s / static_cast<double>(gmag.size() - k0));
            } else out_metrics->grad_score = 0.0f;
        }
    }

    if (compute_texture && width >= 32 && height >= 32) {
        const int hw = width / 2, hh = height / 2;
        std::vector<uint8_t> himg(static_cast<size_t>(hw * hh));
        for (int y = 0; y < hh; ++y) {
            const uint8_t* r0 = img + (2 * y) * width; const uint8_t* r1 = r0 + width;
            for (int x = 0; x < hw; ++x)
                himg[y * hw + x] = static_cast<uint8_t>((r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2);
        }
        int cc[20] = {0}, cn[20] = {0}, tot_c = 0; double cg[20] = {0.0};
        for (int y = 3; y < hh - 3; y += 2) {
            int gy = clamp_int_h((y * 4) / hh, 0, 3);
            const uint8_t* row = himg.data() + y * hw;
            for (int x = 3; x < hw - 3; x += 2) {
                int gx = clamp_int_h((x * 5) / hw, 0, 4), cid = gy * 5 + gx;
                cg[cid] += std::abs(static_cast<int>(row[x + 1]) - row[x - 1]) +
                           std::abs(static_cast<int>(row[x + hw]) - row[x - hw]);
                ++cn[cid];
                if (is_fast9_h(row + x, hw, 10)) { ++cc[cid]; ++tot_c; }
            }
        }
        out_metrics->fast_corner_est = tot_c * 4;
        int pop = 0; float s_all = 0, sl = 0, sc = 0, sr = 0;
        for (int gy = 0; gy < 4; ++gy) {
            for (int gx = 0; gx < 5; ++gx) {
                int cid = gy * 5 + gx;
                float mg = cn[cid] > 0 ? static_cast<float>(cg[cid] / cn[cid]) : 0.0f;
                float rich = 100.0f * (0.65f * std::min(1.0f, cc[cid] / 12.0f) + 0.35f * std::min(1.0f, mg / 28.0f));
                out_metrics->grid_richness[cid] = rich; s_all += rich;
                if (rich >= 18.0f) ++pop;
                if (gx <= 1) sl += rich; else if (gx == 2) sc += rich; else sr += rich;
            }
        }
        out_metrics->texture_score = (s_all / 20.0f) * (0.5f + 0.5f * (pop / 20.0f));
        out_metrics->left_richness = sl / 8.0f;
        out_metrics->center_richness = sc / 4.0f;
        out_metrics->right_richness = sr / 8.0f;
    }
    return 0;
}

/* Pipelined stereo pair LUT+CLAHE: 1 LUT upload, back-to-back L+R GPU enqueue,
 * CPU ROI/texture metrics overlapped while GPU runs, 1 single cudaStreamSynchronize! */
int drone_ir_process_pair_u8(
    const uint8_t* src1, const uint8_t* src2,
    uint8_t* dst1, uint8_t* dst2,
    int width, int height,
    const uint8_t* lut256,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr, float glare_max_frac,
    float glare_blob_max_frac, float glare_blob_min_density,
    int apply_glare_clamp,
    int roi_x0, int roi_y0, int roi_x1, int roi_y1,
    int compute_texture,
    DroneIrMetrics* out_metrics) {
    if (!src1 || !dst1 || !lut256 || width <= 0 || height <= 0) return -1;
    const bool has_r = (src2 != nullptr && dst2 != nullptr);
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);

    const int max_glare = static_cast<int>(glare_max_frac * static_cast<float>(width * height));
    int32_t gcnt1 = 0, gcnt2 = 0;
    int32_t gbox1[4] = {0, 0, 0, 0}, gbox2[4] = {0, 0, 0, 0};
    std::vector<uint8_t> raw1_copy, raw2_copy;

    {
        IrCudaWorkspace& ws = get_ir_ws();
        std::lock_guard<std::mutex> lk(ws.mu);
        cudaStream_t stream = ws.stream.get();
        drone_cuda::StreamErrorSyncGuard sync_guard(stream);

        DRONE_CUDA_CHECK(ws.src_m.ensure(n_px));
        DRONE_CUDA_CHECK(ws.dst_m.ensure(n_px));
        DRONE_CUDA_CHECK(ws.d_glare_stats.ensure(10));
        DRONE_CUDA_CHECK(ws.h_glare_init.ensure(10));
        DRONE_CUDA_CHECK(ws.h_glare_out.ensure(10));
        if (has_r) {
            DRONE_CUDA_CHECK(ws.src2_m.ensure(n_px));
            DRONE_CUDA_CHECK(ws.dst2_m.ensure(n_px));
        }

        std::memcpy(ws.src_m.h_ptr, src1, n_px);
        ws.h_glare_init.ptr[0] = 0;
        ws.h_glare_init.ptr[1] = width;
        ws.h_glare_init.ptr[2] = height;
        ws.h_glare_init.ptr[3] = -1;
        ws.h_glare_init.ptr[4] = -1;
        if (has_r) {
            std::memcpy(ws.src2_m.h_ptr, src2, n_px);
            ws.h_glare_init.ptr[5] = 0;
            ws.h_glare_init.ptr[6] = width;
            ws.h_glare_init.ptr[7] = height;
            ws.h_glare_init.ptr[8] = -1;
            ws.h_glare_init.ptr[9] = -1;
        }

        const size_t n_stats = has_r ? 10 : 5;
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.d_glare_stats.ptr, ws.h_glare_init.ptr,
                                         n_stats * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        DRONE_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_ir_lut, lut256, 256, 0,
                                                 cudaMemcpyHostToDevice, stream));

        if (enqueue_ir_lut_clahe_locked(stream, ws.src_m.d_ptr, ws.dst_m.d_ptr,
                                        width, height, clahe_clip, tiles_x, tiles_y,
                                        glare_thr, ws.tile_luts, &ws.d_glare_stats.ptr[0]) != 0) {
            (void)cudaStreamSynchronize(stream);
            sync_guard.disarm();
            return -1;
        }
        if (has_r) {
            if (enqueue_ir_lut_clahe_locked(stream, ws.src2_m.d_ptr, ws.dst2_m.d_ptr,
                                            width, height, clahe_clip, tiles_x, tiles_y,
                                            glare_thr, ws.tile_luts2, &ws.d_glare_stats.ptr[5]) != 0) {
                (void)cudaStreamSynchronize(stream);
                sync_guard.disarm();
                return -1;
            }
        }
        DRONE_CUDA_CHECK(cudaMemcpyAsync(ws.h_glare_out.ptr, ws.d_glare_stats.ptr,
                                         n_stats * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

        /* Overlap CPU ROI/texture metrics on src1 while Maxwell GPU runs L+R asynchronously! */
        if (out_metrics) {
            drone_ir_roi_metrics_u8(src1, width, height, roi_x0, roi_y0, roi_x1, roi_y1,
                                    0, compute_texture, out_metrics);
        }

        /* Single sync barrier for the entire stereo pair */
        DRONE_CUDA_CHECK(cudaStreamSynchronize(stream));
        sync_guard.disarm();

        gcnt1 = ws.h_glare_out.ptr[0];
        if (gcnt1 > 0) {
            gbox1[0] = ws.h_glare_out.ptr[1];
            gbox1[1] = ws.h_glare_out.ptr[2];
            gbox1[2] = ws.h_glare_out.ptr[3];
            gbox1[3] = ws.h_glare_out.ptr[4];
        }
        if (has_r) {
            gcnt2 = ws.h_glare_out.ptr[5];
            if (gcnt2 > 0) {
                gbox2[0] = ws.h_glare_out.ptr[6];
                gbox2[1] = ws.h_glare_out.ptr[7];
                gbox2[2] = ws.h_glare_out.ptr[8];
                gbox2[3] = ws.h_glare_out.ptr[9];
            }
        }

        /* Preserve raw input before writing dst1/dst2 if caller aliased src==dst and glare clamp will run */
        if (apply_glare_clamp && glare_thr > 0 && gcnt1 > 0 && gcnt1 < max_glare &&
            (ptrs_overlap_u8(src1, dst1, n_px) || (has_r && ptrs_overlap_u8(src1, dst2, n_px)))) {
            raw1_copy.assign(ws.src_m.h_ptr, ws.src_m.h_ptr + n_px);
        }
        if (has_r && apply_glare_clamp && glare_thr > 0 && gcnt2 > 0 && gcnt2 < max_glare &&
            (ptrs_overlap_u8(src2, dst2, n_px) || ptrs_overlap_u8(src2, dst1, n_px))) {
            raw2_copy.assign(ws.src2_m.h_ptr, ws.src2_m.h_ptr + n_px);
        }

        std::memcpy(dst1, ws.dst_m.h_ptr, n_px);
        if (has_r) {
            std::memcpy(dst2, ws.dst2_m.h_ptr, n_px);
        }
    }

    int glare_applied = 0;
    if (apply_glare_clamp && glare_thr > 0 && gcnt1 > 0 && gcnt1 < max_glare) {
        const uint8_t* raw1 = raw1_copy.empty() ? src1 : raw1_copy.data();
        apply_glare_clamp_host(raw1, dst1, width, height, glare_thr,
                               gbox1[0], gbox1[1], gbox1[2], gbox1[3],
                               glare_blob_max_frac, glare_blob_min_density);
        glare_applied = 1;
    }
    if (has_r && apply_glare_clamp && glare_thr > 0 && gcnt2 > 0 && gcnt2 < max_glare) {
        const uint8_t* raw2 = raw2_copy.empty() ? src2 : raw2_copy.data();
        apply_glare_clamp_host(raw2, dst2, width, height, glare_thr,
                               gbox2[0], gbox2[1], gbox2[2], gbox2[3],
                               glare_blob_max_frac, glare_blob_min_density);
        glare_applied = 1;
    }
    if (out_metrics) {
        out_metrics->glare_pixels = gcnt1;
        out_metrics->glare_applied = glare_applied;
    }
    return 0;
}

}  // extern "C"
