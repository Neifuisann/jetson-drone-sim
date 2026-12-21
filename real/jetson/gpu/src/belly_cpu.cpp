/*
 * belly_cpu.cpp - Fused C++14 kernels for belly_flow.py hotspots:
 *   1) drone_belly_local_min_eig_u8  (exact match to belly_flow._local_min_eig)
 *   2) drone_belly_patch_ncc_u8      (exact match to belly_flow._patch_ncc)
 *   3) drone_belly_specular_mask_u8  (fused 1/4-scale specular glare mask)
 *
 * Eliminates per-frame NumPy meshgrid + 3D fancy-indexing allocations on Jetson Nano.
 */
#include "drone_gpu_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static const float kEigScale = 1.0f / ((4.0f * 255.0f) * (4.0f * 255.0f) * 25.0f);

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace

extern "C" {

int drone_belly_local_min_eig_u8(
    const uint8_t* img_u8, int width, int height,
    const float* pts_xy, int n_pts, int blur3,
    float* out_eigs) {
    if (!img_u8 || !pts_xy || !out_eigs || width <= 0 || height <= 0 || n_pts < 0) return -1;

    const int pad = blur3 ? 4 : 3;
    const int pdim = 2 * pad + 1;  /* 9 when blur3 else 7 */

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

        float p7[7][7];
        if (blur3) {
            float raw[9][9];
            for (int dy = 0; dy < 9; ++dy) {
                const uint8_t* row = img_u8 + (yi - 4 + dy) * width + (xi - 4);
                for (int dx = 0; dx < 9; ++dx) raw[dy][dx] = static_cast<float>(row[dx]);
            }
            float tmp[7][9];
            for (int dy = 0; dy < 7; ++dy) {
                for (int dx = 0; dx < 9; ++dx) {
                    tmp[dy][dx] = (raw[dy][dx] + 2.0f * raw[dy + 1][dx] + raw[dy + 2][dx]) * 0.25f;
                }
            }
            for (int dy = 0; dy < 7; ++dy) {
                for (int dx = 0; dx < 7; ++dx) {
                    p7[dy][dx] = (tmp[dy][dx] + 2.0f * tmp[dy][dx + 1] + tmp[dy][dx + 2]) * 0.25f;
                }
            }
        } else {
            for (int dy = 0; dy < 7; ++dy) {
                const uint8_t* row = img_u8 + (yi - 3 + dy) * width + (xi - 3);
                for (int dx = 0; dx < 7; ++dx) p7[dy][dx] = static_cast<float>(row[dx]);
            }
        }
        (void)pdim;

        float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
        for (int dy = 0; dy < 5; ++dy) {
            for (int dx = 0; dx < 5; ++dx) {
                const float gx = (p7[dy][dx + 2] + 2.0f * p7[dy + 1][dx + 2] + p7[dy + 2][dx + 2]) -
                                 (p7[dy][dx]     + 2.0f * p7[dy + 1][dx]     + p7[dy + 2][dx]);
                const float gy = (p7[dy + 2][dx] + 2.0f * p7[dy + 2][dx + 1] + p7[dy + 2][dx + 2]) -
                                 (p7[dy][dx]     + 2.0f * p7[dy][dx + 1]     + p7[dy][dx + 2]);
                sxx += gx * gx;
                syy += gy * gy;
                sxy += gx * gy;
            }
        }
        const float tr = sxx + syy;
        const float diff = sxx - syy;
        const float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * sxy * sxy));
        out_eigs[i] = 0.5f * (tr - disc) * kEigScale;
    }
    return 0;
}

int drone_belly_patch_ncc_u8(
    const uint8_t* g0, const uint8_t* g1, int width, int height,
    const float* p0_xy, const float* p1_xy, int n_pts, int half,
    float* out_ncc) {
    if (!g0 || !g1 || !p0_xy || !p1_xy || !out_ncc ||
        width <= 0 || height <= 0 || n_pts < 0 || half <= 0 || half > 15) return -1;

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
        /* Single-pass mean & covariance in float64/float32 for numerical stability */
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

    /* Fast early-out: max pixel < 172 -> zero specular glare */
    uint8_t mx = 0;
    for (size_t i = 0; i < n_px; ++i) {
        if (img_u8[i] > mx) {
            mx = img_u8[i];
            if (mx >= 172) break;
        }
    }
    if (mx < 172) {
        if (out_mask != base_mask) std::memcpy(out_mask, base_mask, n_px);
        if (out_glare_opt) std::memset(out_glare_opt, 0, n_px);
        return 0;
    }

    /* 1/4-scale area downscale (fast shift path for exact multiples of 4: 640x360, 640x480) */
    const int sw = std::max(4, width / 4);
    const int sh = std::max(4, height / 4);
    const int ssz = sw * sh;
    std::vector<uint8_t> small(static_cast<size_t>(ssz));
    if ((width & 3) == 0 && (height & 3) == 0 && sw == width / 4 && sh == height / 4) {
        for (int sy = 0; sy < sh; ++sy) {
            const uint8_t* r0 = img_u8 + (sy * 4) * width;
            const uint8_t* r1 = r0 + width;
            const uint8_t* r2 = r1 + width;
            const uint8_t* r3 = r2 + width;
            uint8_t* srow = small.data() + sy * sw;
            for (int sx = 0; sx < sw; ++sx) {
                const int x = sx * 4;
                const int sum =
                    r0[x] + r0[x + 1] + r0[x + 2] + r0[x + 3] +
                    r1[x] + r1[x + 1] + r1[x + 2] + r1[x + 3] +
                    r2[x] + r2[x + 1] + r2[x + 2] + r2[x + 3] +
                    r3[x] + r3[x + 1] + r3[x + 2] + r3[x + 3];
                srow[sx] = static_cast<uint8_t>((sum + 8) >> 4);
            }
        }
    } else {
        for (int sy = 0; sy < sh; ++sy) {
            const int py0 = (sy * height) / sh;
            const int py1 = std::max(py0 + 1, ((sy + 1) * height) / sh);
            for (int sx = 0; sx < sw; ++sx) {
                const int px0 = (sx * width) / sw;
                const int px1 = std::max(px0 + 1, ((sx + 1) * width) / sw);
                int sum = 0, cnt = 0;
                for (int py = py0; py < py1; ++py) {
                    const uint8_t* row = img_u8 + py * width;
                    for (int px = px0; px < px1; ++px) {
                        sum += row[px];
                        ++cnt;
                    }
                }
                small[sy * sw + sx] = static_cast<uint8_t>((sum + cnt / 2) / cnt);
            }
        }
    }

    /* Separable 9x9 box filter (BORDER_REFLECT_101 matching cv2.boxFilter) */
    std::vector<int32_t> tmp_x(static_cast<size_t>(ssz));
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* row = small.data() + sy * sw;
        int32_t* drow = tmp_x.data() + sy * sw;
        for (int sx = 0; sx < sw; ++sx) {
            int32_t acc = 0;
            for (int k = -4; k <= 4; ++k) {
                int xx = sx + k;
                if (xx < 0) xx = -xx;
                if (xx >= sw) xx = 2 * sw - 2 - xx;
                xx = clamp_i(xx, 0, sw - 1);
                acc += row[xx];
            }
            drow[sx] = acc;
        }
    }
    std::vector<uint8_t> glare_s(static_cast<size_t>(ssz), 0);
    int n_g = 0;
    for (int sy = 0; sy < sh; ++sy) {
        for (int sx = 0; sx < sw; ++sx) {
            int32_t acc = 0;
            for (int k = -4; k <= 4; ++k) {
                int yy = sy + k;
                if (yy < 0) yy = -yy;
                if (yy >= sh) yy = 2 * sh - 2 - yy;
                yy = clamp_i(yy, 0, sh - 1);
                acc += tmp_x[yy * sw + sx];
            }
            const int bg = (acc + 40) / 81;
            const int sv = static_cast<int>(small[sy * sw + sx]);
            if (sv >= 218 || (sv >= 172 && (sv - bg) >= 26)) {
                glare_s[sy * sw + sx] = 255;
                ++n_g;
            }
        }
    }

    if (n_g == 0) {
        if (out_mask != base_mask) std::memcpy(out_mask, base_mask, n_px);
        if (out_glare_opt) std::memset(out_glare_opt, 0, n_px);
        return 0;
    }

    /* 7x7 elliptical dilation on 1/4-scale glare mask */
    std::vector<uint8_t> dil_s(static_cast<size_t>(ssz), 0);
    int n_dil = 0;
    for (int sy = 0; sy < sh; ++sy) {
        for (int sx = 0; sx < sw; ++sx) {
            if (!glare_s[sy * sw + sx]) continue;
            for (int dy = -3; dy <= 3; ++dy) {
                const int ny = sy + dy;
                if (ny < 0 || ny >= sh) continue;
                for (int dx = -3; dx <= 3; ++dx) {
                    if (dx * dx + dy * dy > 9) continue;
                    const int nx = sx + dx;
                    if (nx >= 0 && nx < sw && !dil_s[ny * sw + nx]) {
                        dil_s[ny * sw + nx] = 255;
                        ++n_dil;
                    }
                }
            }
        }
    }

    /* Nearest-neighbor upscale + mask composition (fast 4x4 unrolled path when divisible by 4) */
    if ((width & 3) == 0 && (height & 3) == 0 && sw == width / 4 && sh == height / 4) {
        for (int y = 0; y < height; ++y) {
            const uint8_t* drow = dil_s.data() + (y >> 2) * sw;
            const uint8_t* brow = base_mask + y * width;
            uint8_t* mrow = out_mask + y * width;
            uint8_t* grow = out_glare_opt ? (out_glare_opt + y * width) : nullptr;
            for (int sx = 0; sx < sw; ++sx) {
                const uint8_t g = drow[sx];
                const int x = sx * 4;
                if (g) {
                    mrow[x] = mrow[x + 1] = mrow[x + 2] = mrow[x + 3] = 0;
                    if (grow) grow[x] = grow[x + 1] = grow[x + 2] = grow[x + 3] = 255;
                } else {
                    mrow[x] = brow[x]; mrow[x + 1] = brow[x + 1];
                    mrow[x + 2] = brow[x + 2]; mrow[x + 3] = brow[x + 3];
                    if (grow) grow[x] = grow[x + 1] = grow[x + 2] = grow[x + 3] = 0;
                }
            }
        }
    } else {
        for (int y = 0; y < height; ++y) {
            const int sy = std::min(sh - 1, (y * sh) / height);
            const uint8_t* drow = dil_s.data() + sy * sw;
            const uint8_t* brow = base_mask + y * width;
            uint8_t* mrow = out_mask + y * width;
            uint8_t* grow = out_glare_opt ? (out_glare_opt + y * width) : nullptr;
            for (int x = 0; x < width; ++x) {
                const int sx = std::min(sw - 1, (x * sw) / width);
                const uint8_t g = drow[sx];
                mrow[x] = g ? 0 : brow[x];
                if (grow) grow[x] = g;
            }
        }
    }

    if (out_spec_frac) *out_spec_frac = static_cast<float>(n_dil) / static_cast<float>(ssz);
    if (out_has_glare) *out_has_glare = 1;
    return 0;
}

}  // extern "C"
