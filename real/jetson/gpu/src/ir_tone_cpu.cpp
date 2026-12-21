/*
 * ir_tone_cpu.cpp - Fused C++14 IR Photometric Log-LUT + Tile-CLAHE + Glare Soft-Clamp +
 *                   ROI Metering + Visual Texture/FAST Richness + Saturated-Depth Masking.
 *
 * Designed for ARM64 Cortex-A57 (Jetson Nano, NEON auto-vectorized) and x86_64 (AVX2).
 * Zero OpenCV dependency: matches rs_ir_pub.ToneMapper / roi_stats / roi_gradient_score /
 * mask_saturated_depth numerically while eliminating Python/OpenCV multi-pass overhead.
 */
#include "drone_gpu_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline bool ptrs_overlap_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    if (!a || !b || n == 0) return false;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return (ua < ub + n) && (ub < ua + n);
}

/* Fast Bresenham circle offsets (radius 3, 16 pixels) for FAST-9 corner estimation at half-res */
static const int kFastDx[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
static const int kFastDy[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

inline bool is_fast9_corner(const uint8_t* row_ptr, int stride, int thr) {
    const int p = static_cast<int>(row_ptr[0]);
    if (p >= 248) return false;  /* ignore saturated glare rims */
    const int hi = p + thr;
    const int lo = p - thr;
    /* Necessary compass pre-check for FAST-9: any 9-pixel contiguous arc hits >= 2 of {0,4,8,12} */
    const int c0 = static_cast<int>(row_ptr[-3 * stride]);
    const int c4 = static_cast<int>(row_ptr[3]);
    const int c8 = static_cast<int>(row_ptr[3 * stride]);
    const int c12 = static_cast<int>(row_ptr[-3]);
    const int n_hi = (c0 > hi) + (c4 > hi) + (c8 > hi) + (c12 > hi);
    const int n_lo = (c0 < lo) + (c4 < lo) + (c8 < lo) + (c12 < lo);
    if (n_hi < 2 && n_lo < 2) return false;

    uint32_t mask_hi = 0, mask_lo = 0;
    for (int k = 0; k < 16; ++k) {
        const int v = static_cast<int>(row_ptr[kFastDy[k] * stride + kFastDx[k]]);
        if (v > hi) mask_hi |= (1u << k);
        if (v < lo) mask_lo |= (1u << k);
    }
    /* Duplicate 16 bits into 32 bits; 4 bitwise ops detect any contiguous wrap-around run >= 9 */
    const uint32_t h32 = mask_hi | (mask_hi << 16);
    uint32_t h = h32 & (h32 >> 1);
    h &= (h >> 2);
    h &= (h >> 4);
    if ((h & (h32 >> 8) & 0xFFFFu) != 0u) return true;

    const uint32_t l32 = mask_lo | (mask_lo << 16);
    uint32_t l = l32 & (l32 >> 1);
    l &= (l >> 2);
    l &= (l >> 4);
    return (l & (l32 >> 8) & 0xFFFFu) != 0u;
}

/* Circular structuring element offsets for dilation radius r */
void build_ellipse_offsets(int rx, int ry, std::vector<std::pair<int, int>>& offs) {
    offs.clear();
    const float frx = static_cast<float>(rx);
    const float fry = static_cast<float>(ry);
    for (int dy = -ry; dy <= ry; ++dy) {
        for (int dx = -rx; dx <= rx; ++dx) {
            const float nx = (rx > 0) ? (static_cast<float>(dx) / frx) : 0.0f;
            const float ny = (ry > 0) ? (static_cast<float>(dy) / fry) : 0.0f;
            if (nx * nx + ny * ny <= 1.0001f) {
                offs.push_back(std::make_pair(dx, dy));
            }
        }
    }
}

void dilate_binary(const uint8_t* src, uint8_t* dst, int w, int h,
                   const std::vector<std::pair<int, int>>& offs) {
    std::memset(dst, 0, static_cast<size_t>(w * h));
    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = src + y * w;
        for (int x = 0; x < w; ++x) {
            if (!srow[x]) continue;
            for (size_t k = 0; k < offs.size(); ++k) {
                const int nx = x + offs[k].first;
                const int ny = y + offs[k].second;
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                    dst[ny * w + nx] = 255;
                }
            }
        }
    }
}

/* Compact specular glare soft-clamp matching rs_ir_pub.ToneMapper.process() 1/4-scale fast path */
void apply_glare_soft_clamp_cpu(
    const uint8_t* raw_src, uint8_t* out, int w, int h,
    int glare_thr, int gx0, int gy0, int gx1, int gy1,
    float glare_blob_max_frac, float glare_blob_min_density) {
    const int y0 = std::max(0, gy0 - 40);
    const int y1 = std::min(h, gy1 + 41);
    const int x0 = std::max(0, gx0 - 40);
    const int x1 = std::min(w, gx1 + 41);
    const int rw = x1 - x0;
    const int rh = y1 - y0;
    if (rw < 4 || rh < 4) return;

    const int sw = std::max(4, (rw + 3) / 4);
    const int sh = std::max(4, (rh + 3) / 4);
    const int ssz = sw * sh;

    /* 1/4-scale INTER_AREA equivalent: mean of glare pixels in each cell */
    std::vector<uint8_t> g_area(static_cast<size_t>(ssz), 0);
    std::vector<uint8_t> g_sm(static_cast<size_t>(ssz), 0);
    for (int sy = 0; sy < sh; ++sy) {
        const int py0 = y0 + (sy * rh) / sh;
        const int py1 = std::max(py0 + 1, y0 + ((sy + 1) * rh) / sh);
        for (int sx = 0; sx < sw; ++sx) {
            const int px0 = x0 + (sx * rw) / sw;
            const int px1 = std::max(px0 + 1, x0 + ((sx + 1) * rw) / sw);
            int cnt = 0, hit = 0;
            for (int py = py0; py < py1; ++py) {
                const uint8_t* row = raw_src + py * w;
                for (int px = px0; px < px1; ++px) {
                    ++cnt;
                    if (static_cast<int>(row[px]) >= glare_thr) ++hit;
                }
            }
            if (hit > 0) {
                g_area[sy * sw + sx] = static_cast<uint8_t>((hit * 255 + cnt / 2) / cnt);
                g_sm[sy * sw + sx] = 255;
            }
        }
    }

    /* Dilate inner mask (7x7 ellipse) */
    std::vector<std::pair<int, int>> k_in, k_ring;
    build_ellipse_offsets(3, 3, k_in);
    build_ellipse_offsets(2, 2, k_ring);
    std::vector<uint8_t> in_sm(static_cast<size_t>(ssz), 0);
    dilate_binary(g_sm.data(), in_sm.data(), sw, sh, k_in);

    /* Reject large sparse merged regions (8-connected BFS) */
    if (glare_blob_max_frac > 0.0f && glare_blob_max_frac < 1.0f) {
        const float max_area = glare_blob_max_frac * static_cast<float>(w * h) / 16.0f;
        std::vector<int> vis(static_cast<size_t>(ssz), 0);
        std::vector<int> comp;
        std::vector<int> queue;
        comp.reserve(static_cast<size_t>(ssz));
        queue.reserve(static_cast<size_t>(ssz));
        for (int idx = 0; idx < ssz; ++idx) {
            if (!in_sm[idx] || vis[idx]) continue;
            comp.clear();
            queue.clear();
            vis[idx] = 1;
            queue.push_back(idx);
            size_t qh = 0;
            int area_sum_g = 0;
            while (qh < queue.size()) {
                const int cur = queue[qh++];
                comp.push_back(cur);
                area_sum_g += static_cast<int>(g_area[cur]);
                const int cx = cur % sw;
                const int cy = cur / sw;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = cy + dy;
                    if (ny < 0 || ny >= sh) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = cx + dx;
                        if (nx < 0 || nx >= sw) continue;
                        const int ni = ny * sw + nx;
                        if (in_sm[ni] && !vis[ni]) {
                            vis[ni] = 1;
                            queue.push_back(ni);
                        }
                    }
                }
            }
            if (static_cast<float>(comp.size()) > max_area) {
                const float dens = static_cast<float>(area_sum_g) /
                                   (255.0f * static_cast<float>(comp.size()));
                if (dens < glare_blob_min_density) {
                    for (size_t k = 0; k < comp.size(); ++k) in_sm[comp[k]] = 0;
                }
            }
        }
    }

    /* Ring median fill value */
    std::vector<uint8_t> out_sm(static_cast<size_t>(ssz), 0);
    dilate_binary(in_sm.data(), out_sm.data(), sw, sh, k_ring);
    int ring_hist[256] = {0};
    int ring_cnt = 0;
    for (int sy = 0; sy < sh; ++sy) {
        const int py = clamp_int(y0 + (sy * rh) / sh, y0, y1 - 1);
        for (int sx = 0; sx < sw; ++sx) {
            const int si = sy * sw + sx;
            if (out_sm[si] && !in_sm[si]) {
                const int px = clamp_int(x0 + (sx * rw) / sw, x0, x1 - 1);
                ++ring_hist[out[py * w + px]];
                ++ring_cnt;
            }
        }
    }
    int fill_val = 128;
    if (ring_cnt > 0) {
        const int half_c = ring_cnt / 2;
        int acc = 0;
        for (int b = 0; b < 256; ++b) {
            acc += ring_hist[b];
            if (acc > half_c) {
                fill_val = b;
                break;
            }
        }
    }

    /* Separable 7-tap Gaussian blur (sigma = 1.75) on in_sm */
    static const float kG7[7] = {0.03663f, 0.11128f, 0.21675f, 0.27068f, 0.21675f, 0.11128f, 0.03663f};
    std::vector<float> tmp_g(static_cast<size_t>(ssz), 0.0f);
    std::vector<uint8_t> a_sm(static_cast<size_t>(ssz), 0);
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* row = in_sm.data() + sy * sw;
        float* trow = tmp_g.data() + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            float acc = 0.0f;
            for (int k = -3; k <= 3; ++k) {
                const int xx = clamp_int(sx + k, 0, sw - 1);
                acc += kG7[k + 3] * static_cast<float>(row[xx]);
            }
            trow[sx] = acc;
        }
    }
    for (int sy = 0; sy < sh; ++sy) {
        uint8_t* arow = a_sm.data() + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            float acc = 0.0f;
            for (int k = -3; k <= 3; ++k) {
                const int yy = clamp_int(sy + k, 0, sh - 1);
                acc += kG7[k + 3] * tmp_g[yy * sw + sx];
            }
            arow[sx] = clamp_u8(static_cast<int>(acc + 0.5f));
        }
    }

    /* Bilinear upscale of a_sm to (rw, rh) and integer blend into out */
    const float sc_x = static_cast<float>(sw) / static_cast<float>(rw);
    const float sc_y = static_cast<float>(sh) / static_cast<float>(rh);
    for (int ry = 0; ry < rh; ++ry) {
        const float fy = (static_cast<float>(ry) + 0.5f) * sc_y - 0.5f;
        const int sy0 = clamp_int(static_cast<int>(std::floor(fy)), 0, sh - 1);
        const int sy1 = clamp_int(sy0 + 1, 0, sh - 1);
        const float wy = std::max(0.0f, std::min(1.0f, fy - static_cast<float>(sy0)));
        const uint8_t* r0 = a_sm.data() + sy0 * sw;
        const uint8_t* r1 = a_sm.data() + sy1 * sw;
        uint8_t* orow = out + (y0 + ry) * w + x0;
        for (int rx = 0; rx < rw; ++rx) {
            const float fx = (static_cast<float>(rx) + 0.5f) * sc_x - 0.5f;
            const int sx0 = clamp_int(static_cast<int>(std::floor(fx)), 0, sw - 1);
            const int sx1 = clamp_int(sx0 + 1, 0, sw - 1);
            const float wx = std::max(0.0f, std::min(1.0f, fx - static_cast<float>(sx0)));
            const float top = static_cast<float>(r0[sx0]) * (1.0f - wx) + static_cast<float>(r0[sx1]) * wx;
            const float bot = static_cast<float>(r1[sx0]) * (1.0f - wx) + static_cast<float>(r1[sx1]) * wx;
            const int av = static_cast<int>(top * (1.0f - wy) + bot * wy + 0.5f);
            if (av > 0) {
                const int ov = static_cast<int>(orow[rx]);
                orow[rx] = static_cast<uint8_t>((ov * (255 - av) + fill_val * av + 127) / 255);
            }
        }
    }
}

}  // namespace

extern "C" {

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

    const int x0 = clamp_int(roi_x0, 0, width);
    const int y0 = clamp_int(roi_y0, 0, height);
    const int x1 = clamp_int(roi_x1, x0, width);
    const int y1 = clamp_int(roi_y1, y0, height);

    /* Full-frame ::4 mean */
    uint64_t full_sum = 0;
    int full_cnt = 0;
    for (int y = 0; y < height; y += 4) {
        const uint8_t* row = img + y * width;
        for (int x = 0; x < width; x += 4) {
            full_sum += row[x];
            ++full_cnt;
        }
    }
    if (full_cnt > 0) {
        out_metrics->mean_full = static_cast<float>(static_cast<double>(full_sum) / static_cast<double>(full_cnt));
    }

    /* ROI ::4 exact uint8 histogram median + saturation fraction */
    int hist[256] = {0};
    int roi_cnt = 0;
    for (int y = y0; y < y1; y += 4) {
        const uint8_t* row = img + y * width;
        for (int x = x0; x < x1; x += 4) {
            ++hist[row[x]];
            ++roi_cnt;
        }
    }
    if (roi_cnt > 0) {
        const int mid = roi_cnt / 2;
        int acc = 0;
        int lo_bin = 0, hi_bin = 0;
        bool got_lo = false;
        if (roi_cnt & 1) {
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (acc >= mid + 1) {
                    lo_bin = hi_bin = b;
                    break;
                }
            }
            out_metrics->p50_roi = static_cast<float>(lo_bin);
        } else {
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (!got_lo && acc >= mid) {
                    lo_bin = b;
                    got_lo = true;
                }
                if (acc >= mid + 1) {
                    hi_bin = b;
                    break;
                }
            }
            out_metrics->p50_roi = 0.5f * static_cast<float>(lo_bin + hi_bin);
        }
        int sat_cnt = 0;
        for (int b = 250; b < 256; ++b) sat_cnt += hist[b];
        out_metrics->sat_frac_roi = static_cast<float>(sat_cnt) / static_cast<float>(roi_cnt);
    }

    /* Zhang et al. (ICRA 2017) saturation-masked upper-quantile Sobel gradient on ::4 ROI */
    if (compute_grad) {
        const int sw = (x1 - x0 + 3) / 4;
        const int sh = (y1 - y0 + 3) / 4;
        if (sw >= 3 && sh >= 3) {
            std::vector<uint8_t> sub(static_cast<size_t>(sw * sh));
            for (int sy = 0; sy < sh; ++sy) {
                const uint8_t* row = img + (y0 + sy * 4) * width;
                uint8_t* drow = sub.data() + sy * sw;
                for (int sx = 0; sx < sw; ++sx) drow[sx] = row[x0 + sx * 4];
            }
            std::vector<float> gmag(static_cast<size_t>(sw * sh), 0.0f);
            for (int sy = 0; sy < sh; ++sy) {
                const int ym1 = (sy == 0) ? 1 : (sy - 1);  /* BORDER_REFLECT_101 matching cv2.Sobel */
                const int yp1 = (sy == sh - 1) ? (sh - 2) : (sy + 1);
                for (int sx = 0; sx < sw; ++sx) {
                    /* 3x3 dilated saturation mask (>= 250) */
                    bool sat = false;
                    const int d_y0 = std::max(0, sy - 1), d_y1 = std::min(sh - 1, sy + 1);
                    const int d_x0 = std::max(0, sx - 1), d_x1 = std::min(sw - 1, sx + 1);
                    for (int dy = d_y0; dy <= d_y1 && !sat; ++dy) {
                        for (int dx = d_x0; dx <= d_x1; ++dx) {
                            if (sub[dy * sw + dx] >= 250) { sat = true; break; }
                        }
                    }
                    if (sat) {
                        gmag[sy * sw + sx] = 0.0f;
                        continue;
                    }
                    const int xm1 = (sx == 0) ? 1 : (sx - 1);
                    const int xp1 = (sx == sw - 1) ? (sw - 2) : (sx + 1);
                    const float p00 = sub[ym1 * sw + xm1], p01 = sub[ym1 * sw + sx], p02 = sub[ym1 * sw + xp1];
                    const float p10 = sub[sy * sw + xm1],                            p12 = sub[sy * sw + xp1];
                    const float p20 = sub[yp1 * sw + xm1], p21 = sub[yp1 * sw + sx], p22 = sub[yp1 * sw + xp1];
                    const float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
                    const float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);
                    gmag[sy * sw + sx] = std::sqrt(gx * gx + gy * gy);
                }
            }
            const size_t k0 = static_cast<size_t>(0.70 * static_cast<double>(gmag.size()));
            if (k0 < gmag.size()) {
                std::nth_element(gmag.begin(), gmag.begin() + static_cast<std::ptrdiff_t>(k0), gmag.end());
                double sum = 0.0;
                for (size_t i = k0; i < gmag.size(); ++i) sum += static_cast<double>(gmag[i]);
                out_metrics->grad_score = static_cast<float>(sum / static_cast<double>(gmag.size() - k0));
            } else {
                out_metrics->grad_score = 0.0f;
            }
        }
    }

    /* 4x5 grid visual texture & FAST-9 corner richness on 1/2-res (matches OpenVINS 320x240 grid) */
    if (compute_texture && width >= 32 && height >= 32) {
        const int hw = width / 2;
        const int hh = height / 2;
        std::vector<uint8_t> half_img(static_cast<size_t>(hw * hh));
        for (int y = 0; y < hh; ++y) {
            const uint8_t* r0 = img + (2 * y) * width;
            const uint8_t* r1 = r0 + width;
            uint8_t* dst = half_img.data() + y * hw;
            for (int x = 0; x < hw; ++x) {
                const int s = static_cast<int>(r0[2 * x]) + static_cast<int>(r0[2 * x + 1]) +
                              static_cast<int>(r1[2 * x]) + static_cast<int>(r1[2 * x + 1]);
                dst[x] = static_cast<uint8_t>((s + 2) >> 2);
            }
        }
        int cell_corners[20] = {0};
        double cell_grad[20] = {0.0};
        int cell_cnt[20] = {0};
        int total_corners = 0;
        for (int y = 3; y < hh - 3; y += 2) {
            const int gy = clamp_int((y * 4) / hh, 0, 3);
            const uint8_t* row = half_img.data() + y * hw;
            for (int x = 3; x < hw - 3; x += 2) {
                const int gx = clamp_int((x * 5) / hw, 0, 4);
                const int cid = gy * 5 + gx;
                const int dx = std::abs(static_cast<int>(row[x + 1]) - static_cast<int>(row[x - 1]));
                const int dy = std::abs(static_cast<int>(row[x + hw]) - static_cast<int>(row[x - hw]));
                cell_grad[cid] += static_cast<double>(dx + dy);
                ++cell_cnt[cid];
                if (is_fast9_corner(row + x, hw, 10)) {
                    ++cell_corners[cid];
                    ++total_corners;
                }
            }
        }
        /* Scale by 4 because we sampled every 2nd half-res pixel */
        out_metrics->fast_corner_est = total_corners * 4;
        int populated_cells = 0;
        float sum_rich = 0.0f;
        float sum_l = 0.0f, sum_c = 0.0f, sum_r = 0.0f;
        for (int gy = 0; gy < 4; ++gy) {
            for (int gx = 0; gx < 5; ++gx) {
                const int cid = gy * 5 + gx;
                const float mean_g = (cell_cnt[cid] > 0)
                    ? static_cast<float>(cell_grad[cid] / static_cast<double>(cell_cnt[cid]))
                    : 0.0f;
                /* 10 corners/cell (=40 full) + 25 mean grad -> 100 richness */
                const float c_score = std::min(1.0f, static_cast<float>(cell_corners[cid]) / 12.0f);
                const float g_score = std::min(1.0f, mean_g / 28.0f);
                const float rich = 100.0f * (0.65f * c_score + 0.35f * g_score);
                out_metrics->grid_richness[cid] = rich;
                sum_rich += rich;
                if (rich >= 18.0f) ++populated_cells;
                if (gx <= 1) sum_l += rich;
                else if (gx == 2) sum_c += rich;
                else sum_r += rich;
            }
        }
        const float cov = static_cast<float>(populated_cells) / 20.0f;
        out_metrics->texture_score = (sum_rich / 20.0f) * (0.5f + 0.5f * cov);
        out_metrics->left_richness = sum_l / 8.0f;
        out_metrics->center_richness = sum_c / 4.0f;
        out_metrics->right_richness = sum_r / 8.0f;
    }
    return 0;
}

int drone_ir_lut_clahe_u8(
    const uint8_t* src, uint8_t* dst, int width, int height,
    const uint8_t* lut256,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr, float glare_max_frac,
    int32_t* out_glare_count, int32_t out_glare_bbox[4]) {
    if (!src || !dst || !lut256 || width <= 0 || height <= 0) return -1;

    const int n_px = width * height;
    int32_t g_cnt = 0;
    int32_t gx0 = width, gy0 = height, gx1 = -1, gy1 = -1;
    const bool check_glare = (glare_thr > 0 && glare_thr <= 255);

    /* Fast LUT-only path when CLAHE disabled */
    if (clahe_clip <= 0.0f || tiles_x <= 1 || tiles_y <= 1 ||
        width < tiles_x || height < tiles_y) {
        if (!check_glare) {
            for (int i = 0; i < n_px; ++i) dst[i] = lut256[src[i]];
        } else {
            for (int y = 0; y < height; ++y) {
                const uint8_t* srow = src + y * width;
                uint8_t* drow = dst + y * width;
                for (int x = 0; x < width; ++x) {
                    const uint8_t raw = srow[x];
                    drow[x] = lut256[raw];
                    if (static_cast<int>(raw) >= glare_thr) {
                        ++g_cnt;
                        if (x < gx0) gx0 = x;
                        if (x > gx1) gx1 = x;
                        if (y < gy0) gy0 = y;
                        if (y > gy1) gy1 = y;
                    }
                }
            }
        }
        if (out_glare_count) *out_glare_count = g_cnt;
        if (out_glare_bbox) {
            out_glare_bbox[0] = (g_cnt > 0) ? gx0 : 0;
            out_glare_bbox[1] = (g_cnt > 0) ? gy0 : 0;
            out_glare_bbox[2] = (g_cnt > 0) ? gx1 : 0;
            out_glare_bbox[3] = (g_cnt > 0) ? gy1 : 0;
        }
        return 0;
    }

    /* Fused LUT + Tile-CLAHE (OpenCV-compatible):
     * Pass 1: Build per-tile LUT-mapped histograms & CDFs (no intermediate full-frame buffer!).
     *         Simultaneously accumulate glare pixel count & tight bounding box. */
    const int tx = tiles_x;
    const int ty = tiles_y;
    const int tw = width / tx;
    const int th = height / ty;
    std::vector<uint8_t> tile_luts(static_cast<size_t>(tx * ty * 256));

    for (int j = 0; j < ty; ++j) {
        const int y_start = j * th;
        const int y_end = (j == ty - 1) ? height : (j + 1) * th;
        for (int i = 0; i < tx; ++i) {
            const int x_start = i * tw;
            const int x_end = (i == tx - 1) ? width : (i + 1) * tw;
            int hist[256] = {0};
            const int tile_px = (y_end - y_start) * (x_end - x_start);
            for (int y = y_start; y < y_end; ++y) {
                const uint8_t* srow = src + y * width;
                for (int x = x_start; x < x_end; ++x) {
                    const uint8_t raw = srow[x];
                    ++hist[lut256[raw]];
                    if (check_glare && static_cast<int>(raw) >= glare_thr) {
                        ++g_cnt;
                        if (x < gx0) gx0 = x;
                        if (x > gx1) gx1 = x;
                        if (y < gy0) gy0 = y;
                        if (y > gy1) gy1 = y;
                    }
                }
            }
            const int clip_lim = std::max(1, static_cast<int>(clahe_clip * static_cast<float>(tile_px) / 256.0f));
            int clipped = 0;
            for (int b = 0; b < 256; ++b) {
                if (hist[b] > clip_lim) {
                    clipped += hist[b] - clip_lim;
                    hist[b] = clip_lim;
                }
            }
            const int redist = clipped / 256;
            int residual = clipped - redist * 256;
            for (int b = 0; b < 256; ++b) hist[b] += redist;
            if (residual > 0) {
                const int step = std::max(256 / residual, 1);
                for (int b = 0; b < 256 && residual > 0; b += step) {
                    ++hist[b];
                    --residual;
                }
            }
            uint8_t* tlut = tile_luts.data() + (j * tx + i) * 256;
            const float scale = 255.0f / static_cast<float>(tile_px);
            int sum = 0;
            for (int b = 0; b < 256; ++b) {
                sum += hist[b];
                tlut[b] = clamp_u8(static_cast<int>(std::rint(static_cast<float>(sum) * scale)));
            }
        }
    }

    /* Precompute Q8 fixed-point horizontal interpolation tables (zero float / rint in inner loop) */
    std::vector<int> x1_tab(static_cast<size_t>(width));
    std::vector<int> x2_tab(static_cast<size_t>(width));
    std::vector<int> wx_tab(static_cast<size_t>(width));
    const float inv_tw = 1.0f / static_cast<float>(tw);
    const float inv_th = 1.0f / static_cast<float>(th);
    for (int x = 0; x < width; ++x) {
        const float txf = static_cast<float>(x) * inv_tw - 0.5f;
        int ix1 = static_cast<int>(std::floor(txf));
        float xa = txf - static_cast<float>(ix1);
        int ix2 = ix1 + 1;
        if (ix1 < 0) { ix1 = 0; ix2 = 0; xa = 0.0f; }
        else if (ix2 >= tx) { ix1 = tx - 1; ix2 = tx - 1; xa = 0.0f; }
        x1_tab[x] = ix1 * 256;
        x2_tab[x] = ix2 * 256;
        wx_tab[x] = static_cast<int>(xa * 256.0f + 0.5f);
    }

    /* Pass 2: Fused LUT lookup + Q8xQ8 integer bilinear tile CDF interpolation (no branches/libm) */
    for (int y = 0; y < height; ++y) {
        const float tyf = static_cast<float>(y) * inv_th - 0.5f;
        int iy1 = static_cast<int>(std::floor(tyf));
        float ya = tyf - static_cast<float>(iy1);
        int iy2 = iy1 + 1;
        if (iy1 < 0) { iy1 = 0; iy2 = 0; ya = 0.0f; }
        else if (iy2 >= ty) { iy1 = ty - 1; iy2 = ty - 1; ya = 0.0f; }
        const int wy = static_cast<int>(ya * 256.0f + 0.5f);
        const int omy = 256 - wy;
        const uint8_t* row_t1 = tile_luts.data() + iy1 * tx * 256;
        const uint8_t* row_t2 = tile_luts.data() + iy2 * tx * 256;
        const uint8_t* srow = src + y * width;
        uint8_t* drow = dst + y * width;
        const int* x1p = x1_tab.data();
        const int* x2p = x2_tab.data();
        const int* wxp = wx_tab.data();
        for (int x = 0; x < width; ++x) {
            const int v = static_cast<int>(lut256[srow[x]]);
            const int o1 = x1p[x] + v;
            const int o2 = x2p[x] + v;
            const int wx = wxp[x];
            const int omx = 256 - wx;
            const int top = static_cast<int>(row_t1[o1]) * omx + static_cast<int>(row_t1[o2]) * wx;
            const int bot = static_cast<int>(row_t2[o1]) * omx + static_cast<int>(row_t2[o2]) * wx;
            drow[x] = static_cast<uint8_t>((top * omy + bot * wy + 32768) >> 16);
        }
    }

    (void)glare_max_frac;
    if (out_glare_count) *out_glare_count = g_cnt;
    if (out_glare_bbox) {
        out_glare_bbox[0] = (g_cnt > 0) ? gx0 : 0;
        out_glare_bbox[1] = (g_cnt > 0) ? gy0 : 0;
        out_glare_bbox[2] = (g_cnt > 0) ? gx1 : 0;
        out_glare_bbox[3] = (g_cnt > 0) ? gy1 : 0;
    }
    return 0;
}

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

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    const bool has_r = (src2 != nullptr && dst2 != nullptr);

    /* Guard against in-place src==dst aliasing before LUT/CLAHE overwrites raw input */
    std::vector<uint8_t> raw1_copy, raw2_copy;
    const uint8_t* raw1 = src1;
    if (ptrs_overlap_u8(src1, dst1, n_px) || (has_r && ptrs_overlap_u8(src1, dst2, n_px))) {
        raw1_copy.assign(src1, src1 + n_px);
        raw1 = raw1_copy.data();
    }
    const uint8_t* raw2 = src2;
    if (has_r && (ptrs_overlap_u8(src2, dst2, n_px) || ptrs_overlap_u8(src2, dst1, n_px))) {
        raw2_copy.assign(src2, src2 + n_px);
        raw2 = raw2_copy.data();
    }

    int32_t gcnt1 = 0, gcnt2 = 0;
    int32_t gbox1[4] = {0, 0, 0, 0}, gbox2[4] = {0, 0, 0, 0};
    const int rc1 = drone_ir_lut_clahe_u8(
        raw1, dst1, width, height, lut256, clahe_clip, tiles_x, tiles_y,
        glare_thr, glare_max_frac, &gcnt1, gbox1);
    if (rc1 != 0) return rc1;

    const int max_glare = static_cast<int>(glare_max_frac * static_cast<float>(width * height));
    int glare_applied = 0;
    if (apply_glare_clamp && glare_thr > 0 && gcnt1 > 0 && gcnt1 < max_glare) {
        apply_glare_soft_clamp_cpu(
            raw1, dst1, width, height, glare_thr,
            gbox1[0], gbox1[1], gbox1[2], gbox1[3],
            glare_blob_max_frac, glare_blob_min_density);
        glare_applied = 1;
    }

    if (has_r) {
        const int rc2 = drone_ir_lut_clahe_u8(
            raw2, dst2, width, height, lut256, clahe_clip, tiles_x, tiles_y,
            glare_thr, glare_max_frac, &gcnt2, gbox2);
        if (rc2 != 0) return rc2;
        if (apply_glare_clamp && glare_thr > 0 && gcnt2 > 0 && gcnt2 < max_glare) {
            apply_glare_soft_clamp_cpu(
                raw2, dst2, width, height, glare_thr,
                gbox2[0], gbox2[1], gbox2[2], gbox2[3],
                glare_blob_max_frac, glare_blob_min_density);
            glare_applied = 1;
        }
    }

    if (out_metrics) {
        drone_ir_roi_metrics_u8(
            raw1, width, height, roi_x0, roi_y0, roi_x1, roi_y1,
            0, compute_texture, out_metrics);
        out_metrics->glare_pixels = gcnt1;
        out_metrics->glare_applied = glare_applied;
    }
    return 0;
}

int drone_mask_saturated_depth_u16(
    const uint16_t* depth_in, const uint8_t* ir_u8,
    uint16_t* depth_out, int width, int height,
    int thr, float grow_px, float* out_masked_frac) {
    if (!depth_in || !ir_u8 || !depth_out || width <= 0 || height <= 0) return -1;
    if (thr <= 0 || thr > 255) {
        if (depth_out != depth_in) {
            std::memcpy(depth_out, depth_in, static_cast<size_t>(width * height) * sizeof(uint16_t));
        }
        if (out_masked_frac) *out_masked_frac = 0.0f;
        return 0;
    }

    const int sw = (width + 3) / 4;
    const int sh = (height + 3) / 4;
    std::vector<uint8_t> small(static_cast<size_t>(sw * sh), 0);
    int n_sat = 0;
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* irow = ir_u8 + (sy * 4) * width;
        uint8_t* srow = small.data() + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            if (static_cast<int>(irow[sx * 4]) >= thr) {
                srow[sx] = 255;
                ++n_sat;
            }
        }
    }
    if (depth_out != depth_in) {
        std::memcpy(depth_out, depth_in, static_cast<size_t>(width * height) * sizeof(uint16_t));
    }
    if (n_sat == 0) {
        if (out_masked_frac) *out_masked_frac = 0.0f;
        return 0;
    }

    const int r = std::max(0, static_cast<int>(std::ceil(grow_px / 4.0f)));
    std::vector<uint8_t> dil(static_cast<size_t>(sw * sh), 0);
    if (r > 0) {
        std::vector<std::pair<int, int>> offs;
        build_ellipse_offsets(r, r, offs);
        dilate_binary(small.data(), dil.data(), sw, sh, offs);
    } else {
        dil = small;
    }

    int frac_n = 0;
    int bx0 = sw, by0 = sh, bx1 = -1, by1 = -1;
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* drow = dil.data() + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            if (drow[sx]) {
                ++frac_n;
                if (sx < bx0) bx0 = sx;
                if (sx > bx1) bx1 = sx;
                if (sy < by0) by0 = sy;
                if (sy > by1) by1 = sy;
            }
        }
    }
    if (frac_n > 0) {
        for (int sy = by0; sy <= by1; ++sy) {
            const uint8_t* drow = dil.data() + sy * sw;
            const int py0 = sy * 4;
            const int py1 = std::min(height, py0 + 4);
            for (int sx = bx0; sx <= bx1; ++sx) {
                if (!drow[sx]) continue;
                const int px0 = sx * 4;
                const int px1 = std::min(width, px0 + 4);
                for (int py = py0; py < py1; ++py) {
                    uint16_t* orow = depth_out + py * width;
                    for (int px = px0; px < px1; ++px) orow[px] = 0;
                }
            }
        }
    }
    if (out_masked_frac) {
        *out_masked_frac = static_cast<float>(frac_n) / static_cast<float>(sw * sh);
    }
    return 0;
}

}  // extern "C"
