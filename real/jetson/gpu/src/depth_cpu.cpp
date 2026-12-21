/*
 * depth_cpu.cpp - Fused C++14 D430 Depth -> 3D Levelled Polar Obstacle Bins +
 *                 Flying-Pixel / IR-Saturation Outlier Filter + Virtual 2D LiDAR Slice (FLU).
 *
 * Matches real/jetson/depth_obstacle.py (Obstacles.distances) numerically when outlier filter
 * flags are 0, and adds fused flying-pixel / sunlit-doorway filtering + virtual 2D LiDAR slice
 * output for sparse-scan SLAM fusion (>6 m).
 */
#include "drone_gpu_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static const uint16_t kUnknown = 65535;
static const float kRadToDeg = 57.2957795130823208768f;

inline bool is_flying_pixel(const uint16_t* depth, int w, int h, int x, int y,
                            int step, uint16_t z_mm, int grad_mm, float rel_frac, int min_nbrs) {
    if (min_nbrs <= 0 || (grad_mm <= 0 && rel_frac <= 0.0f)) return false;
    const float thr_f = std::max(static_cast<float>(grad_mm), rel_frac * static_cast<float>(z_mm));
    const int thr = static_cast<int>(thr_f);
    int agree = 0;
    const int dx[4] = {-step, step, 0, 0};
    const int dy[4] = {0, 0, -step, step};
    for (int k = 0; k < 4; ++k) {
        const int nx = x + dx[k];
        const int ny = y + dy[k];
        if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
            const uint16_t nz = depth[ny * w + nx];
            if (nz > 0 && std::abs(static_cast<int>(nz) - static_cast<int>(z_mm)) <= thr) {
                ++agree;
            }
        }
    }
    return agree < min_nbrs;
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
    if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(hagl) || hagl < 0.0f) {
        return 0;
    }

    const int step = std::max(1, cfg->step);
    const int n_bins = std::max(1, std::min(72, cfg->n_bins));
    const int rmax_cm = std::max(1, static_cast<int>(cfg->rmax * 100.0f));
    const uint16_t clear_cm = static_cast<uint16_t>(rmax_cm + 1);
    const float sx = (cfg->calib_w > 0) ? (static_cast<float>(width) / static_cast<float>(cfg->calib_w)) : 1.0f;
    const float sy = (cfg->calib_h > 0) ? (static_cast<float>(height) / static_cast<float>(cfg->calib_h)) : 1.0f;
    const float fx = cfg->fx * sx;
    const float fy = cfg->fy * sy;
    const float cx = cfg->cx * sx;
    const float cy = cfg->cy * sy;
    const float inv_fx = 1.0f / fx;
    const float inv_fy = 1.0f / fy;
    const float scale = cfg->scale;

    const float cq = std::cos(cfg->mount_pitch_rad);
    const float sq = std::sin(cfg->mount_pitch_rad);
    const float cr = std::cos(roll);
    const float sr = std::sin(roll);
    const float cp = std::cos(pitch);
    const float sp = std::sin(pitch);

    const float h_cam = (cfg->cam_dx != 0.0f)
        ? (hagl + sp * cfg->cam_dx + cp * cr * cfg->cam_dz)
        : (hagl + cfg->cam_dz);
    const float h_lim = h_cam - cfg->floor_margin;
    const float lo_lim = -cfg->above;
    const float floor_slope = std::max(0.0f, cfg->floor_slope);
    const float rmin = cfg->rmin;
    const float rmax = cfg->rmax;
    const float rmax_clear = cfg->rmax_clear;
    const float k_rad = kRadToDeg / cfg->inc_deg;
    const float b_off = 0.5f - cfg->off_deg / cfg->inc_deg;

    /* Precompute row-wise (fb_y, db_y, dl_y, fl_y) and col-wise (rb_x) */
    const int n_rows = (height + step - 1) / step;
    const int n_cols = (width + step - 1) / step;
    std::vector<float> rb_x(static_cast<size_t>(n_cols));
    for (int ix = 0; ix < n_cols; ++ix) {
        rb_x[ix] = (static_cast<float>(ix * step) - cx) * inv_fx;
    }

    const int stride = rmax_cm + 1;
    std::vector<int32_t> n_conf(static_cast<size_t>(n_bins), 0);
    std::vector<int32_t> cnt_guard(static_cast<size_t>(n_bins), 0);
    std::vector<int32_t> cnt_obs(static_cast<size_t>(n_bins), 0);
    std::vector<int32_t> hist(static_cast<size_t>(n_bins * stride), 0);

    const bool use_fly = (cfg->fly_min_nbrs > 0 && (cfg->fly_grad_mm > 0 || cfg->fly_rel_frac > 0.0f));
    const bool use_ir_sat = (ir_u8_opt != nullptr && cfg->ir_sat_thr > 0 && cfg->ir_sat_thr <= 255);
    int32_t filtered_fly = 0;

    const float c_dl_x = cp * sr * scale;
    const float c_fl_x = sp * sr;

    for (int iy = 0; iy < n_rows; ++iy) {
        const int y = iy * step;
        const float yn = (static_cast<float>(y) - cy) * inv_fy;
        const float fb_y = (cfg->mount_pitch_rad != 0.0f) ? (cq - sq * yn) : 1.0f;
        const float db_y = (cfg->mount_pitch_rad != 0.0f) ? (sq + cq * yn) : yn;
        const float dl_y = (-sp * fb_y + cp * cr * db_y) * scale;
        const float fl_y = cp * fb_y + sp * cr * db_y;
        const float r1_y = -sr * db_y;

        const uint16_t* drow = depth_u16 + y * width;
        const uint8_t* irow = use_ir_sat ? (ir_u8_opt + y * width) : nullptr;

        for (int ix = 0; ix < n_cols; ++ix) {
            const int x = ix * step;
            const uint16_t z_mm = drow[x];
            if (z_mm == 0) continue;
            const float rx = rb_x[ix];
            const float zf = static_cast<float>(z_mm);
            const float d_l = zf * (dl_y + c_dl_x * rx);
            if (!(d_l > lo_lim && d_l < h_lim)) continue;

            /* Consistent with depth_cuda.cu & accel.py: count both IR-sat and flying-pixel
             * rejections strictly AFTER the height-band filter (lo_lim < d_l < h_lim). */
            if (use_ir_sat && static_cast<int>(irow[x]) >= cfg->ir_sat_thr) {
                ++filtered_fly;
                continue;
            }
            if (use_fly && is_flying_pixel(depth_u16, width, height, x, y, step, z_mm,
                                           cfg->fly_grad_mm, cfg->fly_rel_frac, cfg->fly_min_nbrs)) {
                ++filtered_fly;
                continue;
            }

            const float zv = zf * scale;
            const float u_fl = fl_y + c_fl_x * rx;
            const float u_r1 = cr * rx + r1_y;
            const float rng = zv * std::hypot(u_fl, u_r1);
            if (floor_slope > 0.0f && !(d_l < (h_lim - floor_slope * rng))) continue;

            const int b = static_cast<int>(std::floor(std::atan2(u_r1, u_fl) * k_rad + b_off));
            if (b < 0 || b >= n_bins) continue;

            if (rng > rmin && rng < rmax_clear) ++n_conf[b];
            if (rng < rmax) ++cnt_guard[b];
            if (rng > rmin && rng < rmax) {
                ++cnt_obs[b];
                int cm = static_cast<int>(rng * 100.0f);
                if (cm < 0) cm = 0;
                else if (cm > rmax_cm) cm = rmax_cm;
                ++hist[b * stride + cm];
            }
        }
    }

    const int min_obs = std::min(cfg->kth, cfg->min_pts);
    for (int b = 0; b < n_bins; ++b) {
        if (n_conf[b] >= cfg->min_pts && cnt_guard[b] < 1) {
            out_dist72[b] = clear_cm;
        }
        if (cnt_obs[b] >= min_obs) {
            const int target = std::min(cfg->kth, cnt_obs[b]);
            const int32_t* hrow = hist.data() + b * stride;
            int acc = 0;
            for (int cm = 0; cm < stride; ++cm) {
                acc += hrow[cm];
                if (acc >= target) {
                    out_dist72[b] = static_cast<uint16_t>(cm);
                    break;
                }
            }
        }
    }
    if (out_filtered_fly_pts) *out_filtered_fly_pts = filtered_fly;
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
    if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(hagl) || hagl < 0.0f) {
        return 0;
    }

    const int step = std::max(1, cfg->step);
    const float sx = (cfg->calib_w > 0) ? (static_cast<float>(width) / static_cast<float>(cfg->calib_w)) : 1.0f;
    const float sy = (cfg->calib_h > 0) ? (static_cast<float>(height) / static_cast<float>(cfg->calib_h)) : 1.0f;
    const float fx = cfg->fx * sx;
    const float fy = cfg->fy * sy;
    const float cx = cfg->cx * sx;
    const float cy = cfg->cy * sy;
    const float inv_fx = 1.0f / fx;
    const float inv_fy = 1.0f / fy;
    const float scale = cfg->scale;

    const float hfov_rad = 2.0f * std::atan(std::max(cx, static_cast<float>(width) - cx) * inv_fx);
    const float ang_min = -0.5f * hfov_rad;
    const float d_ang = hfov_rad / static_cast<float>(n_rays);
    const float inv_dang = 1.0f / d_ang;

    const float cq = std::cos(cfg->mount_pitch_rad);
    const float sq = std::sin(cfg->mount_pitch_rad);
    const float cr = std::cos(roll);
    const float sr = std::sin(roll);
    const float cp = std::cos(pitch);
    const float sp = std::sin(pitch);

    const float h_cam = (cfg->cam_dx != 0.0f)
        ? (hagl + sp * cfg->cam_dx + cp * cr * cfg->cam_dz)
        : (hagl + cfg->cam_dz);
    const float h_lidar = hagl + lidar_z;
    const float cam_dx_lvl = cp * cfg->cam_dx;
    const float rmin = cfg->rmin;
    const float rmax = cfg->rmax;
    const float floor_slope = std::max(0.0f, cfg->floor_slope);

    const int n_rows = (height + step - 1) / step;
    const int n_cols = (width + step - 1) / step;
    std::vector<float> rb_x(static_cast<size_t>(n_cols));
    for (int ix = 0; ix < n_cols; ++ix) {
        rb_x[ix] = (static_cast<float>(ix * step) - cx) * inv_fx;
    }

    /* Per-ray range buckets for robust median extraction */
    std::vector<std::vector<float>> ray_r(static_cast<size_t>(n_rays));
    for (int i = 0; i < n_rays; ++i) ray_r[i].reserve(64);

    const bool use_fly = (cfg->fly_min_nbrs > 0 && (cfg->fly_grad_mm > 0 || cfg->fly_rel_frac > 0.0f));
    const bool use_ir_sat = (ir_u8_opt != nullptr && cfg->ir_sat_thr > 0 && cfg->ir_sat_thr <= 255);
    const float c_dl_x = cp * sr * scale;
    const float c_fl_x = sp * sr;

    for (int iy = 0; iy < n_rows; ++iy) {
        const int y = iy * step;
        const float yn = (static_cast<float>(y) - cy) * inv_fy;
        const float fb_y = (cfg->mount_pitch_rad != 0.0f) ? (cq - sq * yn) : 1.0f;
        const float db_y = (cfg->mount_pitch_rad != 0.0f) ? (sq + cq * yn) : yn;
        const float dl_y = (-sp * fb_y + cp * cr * db_y) * scale;
        const float fl_y = cp * fb_y + sp * cr * db_y;
        const float r1_y = -sr * db_y;

        const uint16_t* drow = depth_u16 + y * width;
        const uint8_t* irow = use_ir_sat ? (ir_u8_opt + y * width) : nullptr;

        for (int ix = 0; ix < n_cols; ++ix) {
            const int x = ix * step;
            const uint16_t z_mm = drow[x];
            if (z_mm == 0) continue;
            if (use_ir_sat && static_cast<int>(irow[x]) >= cfg->ir_sat_thr) continue;

            const float rx = rb_x[ix];
            const float zf = static_cast<float>(z_mm);
            const float d_l = zf * (dl_y + c_dl_x * rx);
            const float z_above_floor = h_cam - d_l;
            const float z_rel_lidar = z_above_floor - h_lidar;
            if (z_rel_lidar < z_band_lo || z_rel_lidar > z_band_hi) continue;
            if (z_above_floor <= cfg->floor_margin) continue;

            if (use_fly && is_flying_pixel(depth_u16, width, height, x, y, step, z_mm,
                                           cfg->fly_grad_mm, cfg->fly_rel_frac, cfg->fly_min_nbrs)) {
                continue;
            }

            const float zv = zf * scale;
            const float x_flu = zv * (fl_y + c_fl_x * rx) + cam_dx_lvl;
            const float y_flu = -zv * (cr * rx + r1_y);  /* FLU left = -FRD right */
            const float rng = std::hypot(x_flu, y_flu);
            if (!(rng > rmin && rng < rmax)) continue;
            if (floor_slope > 0.0f && z_above_floor <= (cfg->floor_margin + floor_slope * rng)) continue;

            const float ang = std::atan2(y_flu, x_flu);  /* REP-103 CCW rad */
            const int b = static_cast<int>(std::floor((ang - ang_min) * inv_dang));
            if (b >= 0 && b < n_rays) {
                ray_r[b].push_back(rng);
            }
        }
    }

    const int min_p = std::max(1, ray_min_pts);
    int n_out = 0;
    for (int b = 0; b < n_rays && n_out < max_rays; ++b) {
        std::vector<float>& vec = ray_r[b];
        if (static_cast<int>(vec.size()) < min_p) continue;
        /* Robust 35th-percentile range (closest wall surface, immune to background leakage & stray spikes) */
        const size_t k = std::min(vec.size() - 1, static_cast<size_t>(0.35 * static_cast<double>(vec.size())));
        std::nth_element(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(k), vec.end());
        const float r_med = vec[k];
        const float ang = ang_min + (static_cast<float>(b) + 0.5f) * d_ang;
        out_ranges[n_out] = r_med;
        out_angles[n_out] = ang;
        out_xy[2 * n_out] = r_med * std::cos(ang);
        out_xy[2 * n_out + 1] = r_med * std::sin(ang);
        ++n_out;
    }
    if (out_n_valid) *out_n_valid = n_out;
    return 0;
}

}  // extern "C"
