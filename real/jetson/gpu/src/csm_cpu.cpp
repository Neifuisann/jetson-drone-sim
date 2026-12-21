/*
 * csm_cpu.cpp - Persistent Correlative Scan Matcher (CSM) & Exact Multi-Resolution
 *               Branch-and-Bound (BnB) 2D Grid Search in C++14 (CPU fallback & reference).
 *
 * Numerically matches real/loopclose/scan_loc.py (_search_vol, _bnb_score_nodes,
 * bnb_search_batched) for both float32 and uint8 LUTs/pyramids.
 */
#include "drone_gpu_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static const double kPi = 3.14159265358979323846;

inline double wrap_rad(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

struct CandIdx {
    float score;
    int ia;
    int idx;
};

}  // namespace

struct DroneCsmMap {
    int nx;
    int ny;
    float origin_x;
    float origin_y;
    float res;
    float inv_res;
    int is_u8;
    float score_scale;
    int max_depth;
    int pad;
    int nx_p;
    int ny_p;
    int oob_idx;
    std::vector<float> lut_f32;
    std::vector<uint8_t> lut_u8;
    std::vector<std::vector<float>> pyr_f32;
    std::vector<std::vector<uint8_t>> pyr_u8;
};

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
    if (m->is_u8) {
        const uint8_t* src = static_cast<const uint8_t*>(lut_data);
        m->lut_u8.assign(src, src + n_base);
        m->pyr_u8.resize(static_cast<size_t>(m->max_depth + 1));
        std::vector<uint8_t> cur(static_cast<size_t>(m->oob_idx), 0);
        for (int y = 0; y < ny; ++y) {
            std::memcpy(cur.data() + static_cast<size_t>(y + m->pad) * m->nx_p + m->pad,
                        src + static_cast<size_t>(y) * nx,
                        static_cast<size_t>(nx));
        }
        std::vector<uint8_t> tmp(static_cast<size_t>(m->oob_idx));
        std::vector<uint8_t> nxt(static_cast<size_t>(m->oob_idx));
        for (int h = 0; h <= m->max_depth; ++h) {
            m->pyr_u8[h].resize(static_cast<size_t>(m->oob_idx + 1), 0);
            std::memcpy(m->pyr_u8[h].data(), cur.data(), static_cast<size_t>(m->oob_idx));
            if (h < m->max_depth) {
                const int step = 1 << h;
                for (int y = 0; y < m->ny_p; ++y) {
                    const uint8_t* cr = cur.data() + static_cast<size_t>(y) * m->nx_p;
                    uint8_t* tr = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p - step; ++x) {
                        tr[x] = cr[x] > cr[x + step] ? cr[x] : cr[x + step];
                    }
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
                                tmp.data() + static_cast<size_t>(y) * m->nx_p,
                                static_cast<size_t>(m->nx_p));
                }
                cur.swap(nxt);
            }
        }
    } else {
        const float* src = static_cast<const float*>(lut_data);
        m->lut_f32.assign(src, src + n_base);
        m->pyr_f32.resize(static_cast<size_t>(m->max_depth + 1));
        std::vector<float> cur(static_cast<size_t>(m->oob_idx), 0.0f);
        for (int y = 0; y < ny; ++y) {
            std::memcpy(cur.data() + static_cast<size_t>(y + m->pad) * m->nx_p + m->pad,
                        src + static_cast<size_t>(y) * nx,
                        static_cast<size_t>(nx) * sizeof(float));
        }
        std::vector<float> tmp(static_cast<size_t>(m->oob_idx));
        std::vector<float> nxt(static_cast<size_t>(m->oob_idx));
        for (int h = 0; h <= m->max_depth; ++h) {
            m->pyr_f32[h].resize(static_cast<size_t>(m->oob_idx + 1), 0.0f);
            std::memcpy(m->pyr_f32[h].data(), cur.data(),
                        static_cast<size_t>(m->oob_idx) * sizeof(float));
            if (h < m->max_depth) {
                const int step = 1 << h;
                for (int y = 0; y < m->ny_p; ++y) {
                    const float* cr = cur.data() + static_cast<size_t>(y) * m->nx_p;
                    float* tr = tmp.data() + static_cast<size_t>(y) * m->nx_p;
                    for (int x = 0; x < m->nx_p - step; ++x) {
                        tr[x] = cr[x] > cr[x + step] ? cr[x] : cr[x + step];
                    }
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

    /* Filter finite scan points */
    std::vector<float> lx, ly;
    lx.reserve(static_cast<size_t>(n_pts));
    ly.reserve(static_cast<size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        const float px = scan_xy[2 * i];
        const float py = scan_xy[2 * i + 1];
        if (std::isfinite(px) && std::isfinite(py)) {
            lx.push_back(px);
            ly.push_back(py);
        }
    }
    const int n_valid = static_cast<int>(lx.size());
    if (n_valid == 0) return -1;

    const int nx = map->nx;
    const int ny = map->ny;
    const float ox = map->origin_x;
    const float oy = map->origin_y;
    const float inv_res = map->inv_res;
    const int M = n_x * n_y;

    /* Check if xs, ys align to integer map cell offsets (fast integer LUT path) */
    std::vector<int32_t> rx(static_cast<size_t>(n_x)), ry(static_cast<size_t>(n_y));
    bool int_aligned = true;
    int max_rx = 0, max_ry = 0;
    for (int i = 0; i < n_x; ++i) {
        const float rf = xs[i] * inv_res;
        const float rr = std::rint(rf);
        if (!std::isfinite(rf) || std::fabs(rr) > 1e7f || std::fabs(rf - rr) >= 1e-3f) { int_aligned = false; break; }
        rx[i] = static_cast<int32_t>(rr);
        max_rx = std::max(max_rx, std::abs(rx[i]));
    }
    if (int_aligned) {
        for (int j = 0; j < n_y; ++j) {
            const float rf = ys[j] * inv_res;
            const float rr = std::rint(rf);
            if (!std::isfinite(rf) || std::fabs(rr) > 1e7f || std::fabs(rf - rr) >= 1e-3f) { int_aligned = false; break; }
            ry[j] = static_cast<int32_t>(rr);
            max_ry = std::max(max_ry, std::abs(ry[j]));
        }
    }

    std::vector<double> angs(static_cast<size_t>(n_yaw));
    for (int ia = 0; ia < n_yaw; ++ia) {
        angs[ia] = wrap_rad(static_cast<double>(center_yaw) + static_cast<double>(yaws[ia]));
    }

    std::vector<float> tmp_vol;
    float* vol = out_vol;
    if (!vol) {
        tmp_vol.resize(static_cast<size_t>(n_yaw) * static_cast<size_t>(M));
        vol = tmp_vol.data();
    }

    const float* lut_f = map->is_u8 ? nullptr : map->lut_f32.data();
    const uint8_t* lut_u = map->is_u8 ? map->lut_u8.data() : nullptr;

    std::vector<int32_t> ix0(static_cast<size_t>(n_valid));
    std::vector<int32_t> iy0(static_cast<size_t>(n_valid));
    std::vector<float> rpx(static_cast<size_t>(n_valid));
    std::vector<float> rpy(static_cast<size_t>(n_valid));

    float best_sc = -1.0f;
    int best_ia = 0, best_m = 0;

    for (int ia = 0; ia < n_yaw; ++ia) {
        const float cs = static_cast<float>(std::cos(angs[ia]));
        const float sn = static_cast<float>(std::sin(angs[ia]));
        float* vrow = vol + static_cast<size_t>(ia) * M;

        if (int_aligned) {
            int n_inb = 0;
            const float bx_off = center_x - ox;
            const float by_off = center_y - oy;
            for (int p = 0; p < n_valid; ++p) {
                const float wx = cs * lx[p] - sn * ly[p] + bx_off;
                const float wy = sn * lx[p] + cs * ly[p] + by_off;
                const float fx = std::floor(wx * inv_res);
                const float fy = std::floor(wy * inv_res);
                if (fx >= static_cast<float>(-max_rx) && fx <= static_cast<float>(nx + max_rx - 1) &&
                    fy >= static_cast<float>(-max_ry) && fy <= static_cast<float>(ny + max_ry - 1)) {
                    ix0[n_inb] = static_cast<int32_t>(fx);
                    iy0[n_inb] = static_cast<int32_t>(fy);
                    ++n_inb;
                }
            }
            for (int ix = 0; ix < n_x; ++ix) {
                const int32_t dx_c = rx[ix];
                for (int iy = 0; iy < n_y; ++iy) {
                    const int32_t dy_c = ry[iy];
                    float s = 0.0f;
                    if (!map->is_u8) {
                        for (int p = 0; p < n_inb; ++p) {
                            const int32_t gx = ix0[p] + dx_c;
                            const int32_t gy = iy0[p] + dy_c;
                            if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx) &&
                                static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny)) {
                                s += lut_f[gy * nx + gx];
                            }
                        }
                    } else {
                        uint32_t su = 0;
                        for (int p = 0; p < n_inb; ++p) {
                            const int32_t gx = ix0[p] + dx_c;
                            const int32_t gy = iy0[p] + dy_c;
                            if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx) &&
                                static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny)) {
                                su += lut_u[gy * nx + gx];
                            }
                        }
                        s = static_cast<float>(su);
                    }
                    const int m = ix * n_y + iy;
                    vrow[m] = s;
                    if (s > best_sc) {
                        best_sc = s;
                        best_ia = ia;
                        best_m = m;
                    }
                }
            }
        } else {
            for (int p = 0; p < n_valid; ++p) {
                rpx[p] = cs * lx[p] - sn * ly[p];
                rpy[p] = sn * lx[p] + cs * ly[p];
            }
            for (int ix = 0; ix < n_x; ++ix) {
                const float dx_w = center_x + xs[ix] - ox;
                for (int iy = 0; iy < n_y; ++iy) {
                    const float dy_w = center_y + ys[iy] - oy;
                    float s = 0.0f;
                    for (int p = 0; p < n_valid; ++p) {
                        const float gx_f = std::floor((dx_w + rpx[p]) * inv_res);
                        const float gy_f = std::floor((dy_w + rpy[p]) * inv_res);
                        if (gx_f >= 0.0f && gx_f < static_cast<float>(nx) &&
                            gy_f >= 0.0f && gy_f < static_cast<float>(ny)) {
                            const int32_t gx = static_cast<int32_t>(gx_f);
                            const int32_t gy = static_cast<int32_t>(gy_f);
                            s += map->is_u8 ? static_cast<float>(lut_u[gy * nx + gx]) : lut_f[gy * nx + gx];
                        }
                    }
                    const int m = ix * n_y + iy;
                    vrow[m] = s;
                    if (s > best_sc) {
                        best_sc = s;
                        best_ia = ia;
                        best_m = m;
                    }
                }
            }
        }
    }

    if (out_best) {
        const int bix = best_m / n_y;
        const int biy = best_m % n_y;
        out_best->score = best_sc;
        out_best->x = center_x + xs[bix];
        out_best->y = center_y + ys[biy];
        out_best->yaw = static_cast<float>(angs[best_ia]);
    }

    if (out_topk && max_topk > 0) {
        /* Collect per-angle peak + global peaks for NMS */
        std::vector<CandIdx> cands;
        cands.reserve(static_cast<size_t>(n_yaw * 4));
        const float min_keep = best_sc * 0.70f;
        for (int ia = 0; ia < n_yaw; ++ia) {
            const float* vrow = vol + static_cast<size_t>(ia) * M;
            int argm = 0;
            float best_a = vrow[0];
            for (int m = 1; m < M; ++m) {
                if (vrow[m] > best_a) { best_a = vrow[m]; argm = m; }
            }
            if (best_a >= min_keep) {
                CandIdx c = {best_a, ia, argm};
                cands.push_back(c);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const CandIdx& a, const CandIdx& b) {
            return a.score > b.score;
        });
        int n_out = 0;
        for (size_t k = 0; k < cands.size() && n_out < max_topk; ++k) {
            const int ix = cands[k].idx / n_y;
            const int iy = cands[k].idx % n_y;
            const float cx_ = center_x + xs[ix];
            const float cy_ = center_y + ys[iy];
            const float ca_ = static_cast<float>(angs[cands[k].ia]);
            bool dup = false;
            for (int p = 0; p < n_out; ++p) {
                if (std::fabs(cx_ - out_topk[p].x) < nms_xy &&
                    std::fabs(cy_ - out_topk[p].y) < nms_xy &&
                    std::fabs(wrap_rad(static_cast<double>(ca_ - out_topk[p].yaw))) < static_cast<double>(nms_yaw_rad)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out_topk[n_out].score = cands[k].score;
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

    const int nx_p = map->nx_p;
    const int ny_p = map->ny_p;
    if (map->is_u8) {
        const uint8_t* pyr = map->pyr_u8[level_h].data();
        for (int k = 0; k < n_nodes; ++k) {
            const int ia = ia_arr[k];
            if (ia < 0 || ia >= n_angles) { out_scores[k] = 0.0f; continue; }
            const int32_t bx = bx_arr[k];
            const int32_t by = by_arr[k];
            const int32_t* px_row = ix_pts + static_cast<size_t>(ia) * n_pts;
            const int32_t* py_row = iy_pts + static_cast<size_t>(ia) * n_pts;
            uint64_t sum = 0;
            for (int p = 0; p < n_pts; ++p) {
                const int32_t gx = px_row[p] + bx;
                const int32_t gy = py_row[p] + by;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
                    sum += pyr[gy * nx_p + gx];
                }
            }
            out_scores[k] = static_cast<float>(sum);
        }
    } else {
        const float* pyr = map->pyr_f32[level_h].data();
        for (int k = 0; k < n_nodes; ++k) {
            const int ia = ia_arr[k];
            if (ia < 0 || ia >= n_angles) { out_scores[k] = 0.0f; continue; }
            const int32_t bx = bx_arr[k];
            const int32_t by = by_arr[k];
            const int32_t* px_row = ix_pts + static_cast<size_t>(ia) * n_pts;
            const int32_t* py_row = iy_pts + static_cast<size_t>(ia) * n_pts;
            float sum = 0.0f;
            for (int p = 0; p < n_pts; ++p) {
                const int32_t gx = px_row[p] + bx;
                const int32_t gy = py_row[p] + by;
                if (static_cast<uint32_t>(gx) < static_cast<uint32_t>(nx_p) &&
                    static_cast<uint32_t>(gy) < static_cast<uint32_t>(ny_p)) {
                    sum += pyr[gy * nx_p + gx];
                }
            }
            out_scores[k] = sum;
        }
    }
    return 0;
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
        const double px = scan_xy[2 * i];
        const double py = scan_xy[2 * i + 1];
        if (std::isfinite(px) && std::isfinite(py)) {
            lx.push_back(px);
            ly.push_back(py);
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
        for (int i = 0; i < n_a; ++i) {
            angs[i] = static_cast<double>(prior_yaw) - kPi + (2.0 * kPi * i) / static_cast<double>(n_a);
        }
    } else if (yaw_deg <= 1e-6f) {
        angs.push_back(static_cast<double>(prior_yaw));
    } else {
        const int n_half = std::max(1, static_cast<int>(std::ceil(y_rad / ang_step_rad)));
        angs.resize(static_cast<size_t>(2 * n_half + 1));
        for (int i = -n_half; i <= n_half; ++i) {
            angs[i + n_half] = static_cast<double>(prior_yaw) + i * ang_step_rad;
        }
    }
    const int n_a = static_cast<int>(angs.size());

    /* Precompute rotated integer cell offsets */
    std::vector<int32_t> ix_pts(static_cast<size_t>(n_a) * n_valid);
    std::vector<int32_t> iy_pts(static_cast<size_t>(n_a) * n_valid);
    const double inv_res = static_cast<double>(map->inv_res);
    for (int ia = 0; ia < n_a; ++ia) {
        const double ca = std::cos(angs[ia]);
        const double sa = std::sin(angs[ia]);
        int32_t* pxr = ix_pts.data() + static_cast<size_t>(ia) * n_valid;
        int32_t* pyr = iy_pts.data() + static_cast<size_t>(ia) * n_valid;
        for (int p = 0; p < n_valid; ++p) {
            const double rx = ca * lx[p] - sa * ly[p];
            const double ry = sa * lx[p] + ca * ly[p];
            pxr[p] = static_cast<int32_t>(std::floor(rx * inv_res));
            pyr[p] = static_cast<int32_t>(std::floor(ry * inv_res));
        }
    }

    const int cx0 = static_cast<int>(std::floor((static_cast<double>(prior_x) - map->origin_x) * inv_res)) + map->pad;
    const int cy0 = static_cast<int>(std::floor((static_cast<double>(prior_y) - map->origin_y) * inv_res)) + map->pad;
    const int rad_cells = static_cast<int>(std::ceil(static_cast<double>(xy_rad) * inv_res));
    int H = (h_root < 0) ? map->max_depth : std::max(hl, std::min(h_root, map->max_depth));
    if (rad_cells < (1 << hl)) H = hl;
    const int step_H = 1 << H;

    std::vector<int32_t> xs_root, ys_root;
    for (int x = cx0 - rad_cells; x <= cx0 + rad_cells; x += step_H) xs_root.push_back(x);
    for (int y = cy0 - rad_cells; y <= cy0 + rad_cells; y += step_H) ys_root.push_back(y);
    const int n_xy = static_cast<int>(xs_root.size() * ys_root.size());

    std::vector<int32_t> ia_f, bx_f, by_f;
    ia_f.reserve(static_cast<size_t>(n_a) * n_xy);
    bx_f.reserve(static_cast<size_t>(n_a) * n_xy);
    by_f.reserve(static_cast<size_t>(n_a) * n_xy);
    for (int ia = 0; ia < n_a; ++ia) {
        for (size_t iy = 0; iy < ys_root.size(); ++iy) {
            for (size_t ix = 0; ix < xs_root.size(); ++ix) {
                ia_f.push_back(ia);
                bx_f.push_back(xs_root[ix]);
                by_f.push_back(ys_root[iy]);
            }
        }
    }

    const int leaf_step = 1 << hl;
    const int total_leaf = n_a *
        static_cast<int>(xs_root.size() * (step_H / leaf_step)) *
        static_cast<int>(ys_root.size() * (step_H / leaf_step));
    const float floor_score = std::max(0.0f, min_score_frac) * map->score_scale * static_cast<float>(n_valid);
    float best_score = floor_score;
    const float prune_eps = 1e-5f * map->score_scale;
    bool has_best = false;
    int best_ia = 0, best_bx = 0, best_by = 0;
    int nodes_eval = 0;

    std::vector<float> scores, lb_scores, leaf_scores;
    std::vector<int32_t> leaf_ia, leaf_bx, leaf_by;
    const int want_topk = (out_topk && max_topk > 0) ? max_topk : 0;

    for (int h = H; h >= hl; --h) {
        const int n_nodes = static_cast<int>(ia_f.size());
        if (n_nodes == 0) break;
        scores.resize(static_cast<size_t>(n_nodes));
        drone_csm_bnb_score_nodes(
            map, h, ix_pts.data(), iy_pts.data(), n_a, n_valid,
            ia_f.data(), bx_f.data(), by_f.data(), n_nodes, scores.data());
        nodes_eval += n_nodes;

        if (h == hl) {
            int im = 0;
            for (int i = 1; i < n_nodes; ++i) {
                if (scores[i] > scores[im]) im = i;
            }
            if (scores[im] >= best_score) {
                best_score = scores[im];
                has_best = true;
                best_ia = ia_f[im];
                best_bx = bx_f[im];
                best_by = by_f[im];
            }
            if (want_topk > 0) {
                leaf_scores = scores;
                leaf_ia = ia_f;
                leaf_bx = bx_f;
                leaf_by = by_f;
            }
            break;
        }

        /* Probe top-k_probe nodes at leaf resolution to tighten lower bound */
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
            std::vector<int32_t> p_ia(kp), p_bx(kp), p_by(kp);
            for (int j = 0; j < kp; ++j) {
                const int id = idx[start_k + j];
                p_ia[j] = ia_f[id];
                p_bx[j] = bx_f[id] + mid_off;
                p_by[j] = by_f[id] + mid_off;
            }
            lb_scores.resize(static_cast<size_t>(kp));
            drone_csm_bnb_score_nodes(
                map, hl, ix_pts.data(), iy_pts.data(), n_a, n_valid,
                p_ia.data(), p_bx.data(), p_by.data(), kp, lb_scores.data());
            nodes_eval += kp;
            int j_lb = 0;
            for (int j = 1; j < kp; ++j) {
                if (lb_scores[j] > lb_scores[j_lb]) j_lb = j;
            }
            if (lb_scores[j_lb] > best_score) {
                best_score = lb_scores[j_lb];
                has_best = true;
                best_ia = p_ia[j_lb];
                best_bx = p_bx[j_lb];
                best_by = p_by[j_lb];
            }
        }

        const float prune_thr = (want_topk > 1
            ? std::max(floor_score, best_score * topk_margin)
            : best_score) - prune_eps;

        std::vector<int> kept;
        kept.reserve(static_cast<size_t>(n_nodes));
        for (int i = 0; i < n_nodes; ++i) {
            if (scores[i] >= prune_thr) kept.push_back(i);
        }
        if (kept.empty()) {
            ia_f.clear();
            break;
        }
        if (want_topk > 1 && kept.size() > 4096) {
            std::nth_element(kept.begin(), kept.begin() + (kept.size() - 4096), kept.end(),
                             [&](int a, int b) { return scores[a] < scores[b]; });
            kept.erase(kept.begin(), kept.begin() + (kept.size() - 4096));
        }

        const int half = 1 << (h - 1);
        const size_t nk = kept.size();
        std::vector<int32_t> n_ia(4 * nk), n_bx(4 * nk), n_by(4 * nk);
        for (size_t i = 0; i < nk; ++i) {
            const int id = kept[i];
            const int32_t ia = ia_f[id], bx = bx_f[id], by = by_f[id];
            n_ia[i]          = ia; n_bx[i]          = bx;        n_by[i]          = by;
            n_ia[nk + i]     = ia; n_bx[nk + i]     = bx + half; n_by[nk + i]     = by;
            n_ia[2 * nk + i] = ia; n_bx[2 * nk + i] = bx;        n_by[2 * nk + i] = by + half;
            n_ia[3 * nk + i] = ia; n_bx[3 * nk + i] = bx + half; n_by[3 * nk + i] = by + half;
        }
        ia_f.swap(n_ia);
        bx_f.swap(n_bx);
        by_f.swap(n_by);
    }

    if (out_nodes_eval) *out_nodes_eval = nodes_eval;
    if (out_total_leaf) *out_total_leaf = total_leaf;
    if (out_n_angles) *out_n_angles = n_a;

    if (!has_best) {
        *out_matched = 0;
        out_best->score = 0.0f;
        out_best->x = prior_x;
        out_best->y = prior_y;
        out_best->yaw = prior_yaw;
        if (out_n_topk) *out_n_topk = 0;
        return 0;
    }

    const double half_leaf = 0.5 * static_cast<double>(1 << hl);
    const double wx = static_cast<double>(map->origin_x) +
                      (static_cast<double>(best_bx - map->pad) + half_leaf) * static_cast<double>(map->res);
    const double wy = static_cast<double>(map->origin_y) +
                      (static_cast<double>(best_by - map->pad) + half_leaf) * static_cast<double>(map->res);
    const double wyaw = wrap_rad(angs[best_ia]);
    *out_matched = 1;
    out_best->score = best_score / (map->score_scale * static_cast<float>(n_valid));
    out_best->x = static_cast<float>(wx);
    out_best->y = static_cast<float>(wy);
    out_best->yaw = static_cast<float>(wyaw);

    if (want_topk > 0) {
        int n_out = 1;
        out_topk[0] = *out_best;
        if (want_topk > 1 && !leaf_scores.empty()) {
            const float thr_k = std::max(floor_score, best_score * topk_margin);
            std::vector<int> c_idx;
            for (size_t i = 0; i < leaf_scores.size(); ++i) {
                if (leaf_scores[i] >= thr_k) c_idx.push_back(static_cast<int>(i));
            }
            if (c_idx.size() > 256) {
                std::nth_element(c_idx.begin(), c_idx.begin() + (c_idx.size() - 256), c_idx.end(),
                                 [&](int a, int b) { return leaf_scores[a] < leaf_scores[b]; });
                c_idx.erase(c_idx.begin(), c_idx.begin() + (c_idx.size() - 256));
            }
            std::sort(c_idx.begin(), c_idx.end(),
                      [&](int a, int b) { return leaf_scores[a] > leaf_scores[b]; });
            const double nms_yaw_rad = static_cast<double>(nms_yaw_deg) * kPi / 180.0;
            for (size_t k = 0; k < c_idx.size() && n_out < want_topk; ++k) {
                const int id = c_idx[k];
                const double cx_ = static_cast<double>(map->origin_x) +
                                   (static_cast<double>(leaf_bx[id] - map->pad) + half_leaf) * map->res;
                const double cy_ = static_cast<double>(map->origin_y) +
                                   (static_cast<double>(leaf_by[id] - map->pad) + half_leaf) * map->res;
                const double ca_ = wrap_rad(angs[leaf_ia[id]]);
                bool dup = false;
                for (int p = 0; p < n_out; ++p) {
                    if (std::fabs(cx_ - out_topk[p].x) < static_cast<double>(nms_xy) &&
                        std::fabs(cy_ - out_topk[p].y) < static_cast<double>(nms_xy) &&
                        std::fabs(wrap_rad(ca_ - out_topk[p].yaw)) < nms_yaw_rad) {
                        dup = true;
                        break;
                    }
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
