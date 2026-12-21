/*
 * icp_cpu.cpp - Kernel E: Pure C++14 2D Point-to-Line ICP, Multi-Hypothesis Staged ICP,
 *               and 72-bin 3-Neighbor Polar Occlusion/Pierce Metrics.
 *
 * Linked into BOTH libdrone_gpu_cpu.so and libdrone_gpu_cuda.so so LiDAR scan-to-map ICP
 * runs at native C++14 speed with ZERO extra CUDA context RAM (~55-65 MB saved on Nano).
 *
 * Numerically matches real/loopclose/scan_loc.py:
 *   - icp()                -> drone_csm_icp_2d()         (parity <= 1e-4 m / 1e-4 rad; typically ~1e-12)
 *   - _scan_polar_metrics() -> drone_scan_polar_metrics() (bit-close parity, < 0.05 ms laptop)
 *   - batch K-hypothesis   -> drone_csm_icp_multihyp_2d() (optional 0.90 -> 0.45 -> 0.20 m coarse-to-fine)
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
static const double kTwoPi = 6.28318530717958647692;

inline double wrap_pi(double a) {
    double r = std::fmod(a + kPi, kTwoPi);
    if (r < 0.0) r += kTwoPi;
    return r - kPi;
}

struct EigCol {
    double lm;
    double vx, vy, vz;
};

/* Exact 3x3 cyclic Jacobi symmetric eigensolver matching scan_loc._eigh3_sym().
 * Returns 3 eigenpairs sorted ascending by eigenvalue. */
inline void eigh3_sym(double h00, double h01, double h02,
                      double h11, double h12, double h22,
                      EigCol cols[3]) {
    double a00 = h00, a01 = h01, a02 = h02;
    double a11 = h11, a12 = h12, a22 = h22;
    double v00 = 1.0, v01 = 0.0, v02 = 0.0;
    double v10 = 0.0, v11 = 1.0, v12 = 0.0;
    double v20 = 0.0, v21 = 0.0, v22 = 1.0;
    const double tol = 1e-13 * std::max(1.0, std::fabs(a00) + std::fabs(a11) + std::fabs(a22));

    for (int sweep = 0; sweep < 8; ++sweep) {
        if (std::fabs(a01) <= tol && std::fabs(a02) <= tol && std::fabs(a12) <= tol) break;
        if (std::fabs(a01) > tol) {
            const double tau = (a11 - a00) / (2.0 * a01);
            const double hyp = std::hypot(1.0, tau);
            const double t = (tau >= 0.0) ? (1.0 / (tau + hyp)) : (-1.0 / (-tau + hyp));
            const double c = 1.0 / std::hypot(1.0, t);
            const double s = t * c;
            const double na00 = a00 - t * a01;
            const double na11 = a11 + t * a01;
            const double na02 = c * a02 - s * a12;
            const double na12 = s * a02 + c * a12;
            a00 = na00; a11 = na11; a01 = 0.0; a02 = na02; a12 = na12;
            double nv0 = c * v00 - s * v01, nv1 = s * v00 + c * v01; v00 = nv0; v01 = nv1;
            nv0 = c * v10 - s * v11; nv1 = s * v10 + c * v11; v10 = nv0; v11 = nv1;
            nv0 = c * v20 - s * v21; nv1 = s * v20 + c * v21; v20 = nv0; v21 = nv1;
        }
        if (std::fabs(a02) > tol) {
            const double tau = (a22 - a00) / (2.0 * a02);
            const double hyp = std::hypot(1.0, tau);
            const double t = (tau >= 0.0) ? (1.0 / (tau + hyp)) : (-1.0 / (-tau + hyp));
            const double c = 1.0 / std::hypot(1.0, t);
            const double s = t * c;
            const double na00 = a00 - t * a02;
            const double na22 = a22 + t * a02;
            const double na01 = c * a01 - s * a12;
            const double na12 = s * a01 + c * a12;
            a00 = na00; a22 = na22; a02 = 0.0; a01 = na01; a12 = na12;
            double nv0 = c * v00 - s * v02, nv2 = s * v00 + c * v02; v00 = nv0; v02 = nv2;
            nv0 = c * v10 - s * v12; nv2 = s * v10 + c * v12; v10 = nv0; v12 = nv2;
            nv0 = c * v20 - s * v22; nv2 = s * v20 + c * v22; v20 = nv0; v22 = nv2;
        }
        if (std::fabs(a12) > tol) {
            const double tau = (a22 - a11) / (2.0 * a12);
            const double hyp = std::hypot(1.0, tau);
            const double t = (tau >= 0.0) ? (1.0 / (tau + hyp)) : (-1.0 / (-tau + hyp));
            const double c = 1.0 / std::hypot(1.0, t);
            const double s = t * c;
            const double na11 = a11 - t * a12;
            const double na22 = a22 + t * a12;
            const double na01 = c * a01 - s * a02;
            const double na02 = s * a01 + c * a02;
            a11 = na11; a22 = na22; a12 = 0.0; a01 = na01; a02 = na02;
            double nv1 = c * v01 - s * v02, nv2 = s * v01 + c * v02; v01 = nv1; v02 = nv2;
            nv1 = c * v11 - s * v12; nv2 = s * v11 + c * v12; v11 = nv1; v12 = nv2;
            nv1 = c * v21 - s * v22; nv2 = s * v21 + c * v22; v21 = nv1; v22 = nv2;
        }
    }

    cols[0] = {a00, v00, v10, v20};
    cols[1] = {a11, v01, v11, v21};
    cols[2] = {a22, v02, v12, v22};
    if (cols[0].lm > cols[1].lm) std::swap(cols[0], cols[1]);
    if (cols[1].lm > cols[2].lm) std::swap(cols[1], cols[2]);
    if (cols[0].lm > cols[1].lm) std::swap(cols[0], cols[1]);
}

inline double exact_median(std::vector<double>& vals) {
    const size_t n = vals.size();
    if (n == 0) return 1e9;
    const size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    const double hi = vals[mid];
    if (n & 1u) return hi;
    double lo = vals[0];
    for (size_t i = 1; i < mid; ++i) {
        if (vals[i] > lo) lo = vals[i];
    }
    return 0.5 * (lo + hi);
}

struct IcpScratch {
    std::vector<int32_t> act_oid;
    std::vector<double> act_Wx, act_Wy, act_rx, act_ry;
    std::vector<double> d50_vals;

    void reserve(size_t n) {
        act_oid.reserve(n);
        act_Wx.reserve(n);
        act_Wy.reserve(n);
        act_rx.reserve(n);
        act_ry.reserve(n);
        d50_vals.reserve(n);
    }
};

void init_empty_icp_result(DroneIcpResult* out) {
    std::memset(out, 0, sizeof(DroneIcpResult));
    out->med_res = 1e9;
    out->rmse = 1e9;
}

void init_empty_polar(DronePolarMetrics* out) {
    std::memset(out, 0, sizeof(DronePolarMetrics));
    out->med_res = 1e9;
    out->oob_frac = 1.0;
    out->polar_pierce = 1.0;
    out->polar_conflict = 1.0;
    out->polar_miss_env = 1.0;
}

inline bool validate_map_for_icp(const DroneIcpMapView* map) {
    if (!map) return false;
    if (map->nx <= 0 || map->ny <= 0 || !std::isfinite(map->res) || map->res <= 0.0) return false;
    if (!std::isfinite(map->origin_x) || !std::isfinite(map->origin_y)) return false;
    if (!map->dist_flat || !map->oid_flat || map->n_occ <= 0) return false;
    if (!map->qx || !map->qy || !map->nx_a || !map->ny_a ||
        !map->n_ok || !map->nnx || !map->nny || !map->lu_base) return false;
    return true;
}

inline bool validate_icp_cfg(const DroneIcpConfig* cfg) {
    if (!cfg) return false;
    if (cfg->iters < 1 || cfg->min_pts < 1) return false;
    if (!std::isfinite(cfg->gate) || cfg->gate <= 0.0) return false;
    if (!std::isfinite(cfg->c) || cfg->c <= 0.0) return false;
    if (!std::isfinite(cfg->sigma_r) || cfg->sigma_r < 0.0) return false;
    if (!std::isfinite(cfg->l_char) || cfg->l_char <= 0.0) return false;
    if (cfg->has_lam_min && (!std::isfinite(cfg->lam_min) || cfg->lam_min <= 0.0)) return false;
    return true;
}

/* Core point-to-line ICP matching scan_loc.icp() on pre-cleaned scan points (Lx, Ly). */
void icp_run_one(
    const DroneIcpMapView* map,
    const double* Lx, const double* Ly, int n_L,
    double prior_x, double prior_y, double prior_yaw,
    const DroneIcpConfig* cfg,
    IcpScratch& sc,
    DroneIcpResult* out) {
    init_empty_icp_result(out);
    if (n_L < cfg->min_pts) return;
    if (!std::isfinite(prior_x) || !std::isfinite(prior_y) || !std::isfinite(prior_yaw)) return;

    const double ox = map->origin_x;
    const double oy = map->origin_y;
    const double inv_res = 1.0 / map->res;
    const int nx_m = map->nx;
    const int ny_m = map->ny;
    const int n_occ = map->n_occ;
    const float* dist_flat = map->dist_flat;
    const int32_t* oid_flat = map->oid_flat;
    const double* qx_t = map->qx;
    const double* qy_t = map->qy;
    const double* nx_t = map->nx_a;
    const double* ny_t = map->ny_a;
    const uint8_t* nok_t = map->n_ok;
    const double* nnx_t = map->nnx;
    const double* nny_t = map->nny;
    const uint8_t* lu_t = map->lu_base;

    double px = prior_x, py = prior_y, pyaw = prior_yaw;
    const double p0x = px, p0y = py, p0yaw = pyaw;
    double gate = cfg->gate;
    const double l_char = cfg->l_char;
    const double inv_l = 1.0 / l_char;
    const bool use_gm = (cfg->kernel_id == DRONE_ICP_KERNEL_GM);
    const double k_target = use_gm ? ((std::fabs(cfg->c - 0.1) < 1e-9) ? 0.085 : cfg->c) : cfg->c;
    const int min_pts = cfg->min_pts;
    const bool zhang_remap = (cfg->zhang_remap != 0);

    double thr = 5.0;
    EigCol cols[3] = {{0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
    int n_use = 0;
    int iters_done = 0;

    for (int it = 0; it < cfg->iters; ++it) {
        const double cs = std::cos(pyaw);
        const double sn = std::sin(pyaw);

        sc.act_oid.clear();
        sc.act_Wx.clear();
        sc.act_Wy.clear();
        sc.act_rx.clear();
        sc.act_ry.clear();

        const float gate_f32 = static_cast<float>(gate);
        int n_ok_sum = 0;
        for (int i = 0; i < n_L; ++i) {
            const double lx = Lx[i];
            const double ly = Ly[i];
            const double rx = cs * lx - sn * ly;
            const double ry = sn * lx + cs * ly;
            const double wx = rx + px;
            const double wy = ry + py;
            const double fx = std::floor((wx - ox) * inv_res);
            const double fy = std::floor((wy - oy) * inv_res);
            if (fx >= 0.0 && fx < static_cast<double>(nx_m) &&
                fy >= 0.0 && fy < static_cast<double>(ny_m)) {
                const int fi = static_cast<int>(fy) * nx_m + static_cast<int>(fx);
                if (dist_flat[fi] < gate_f32) {
                    const int32_t oid = oid_flat[fi];
                    if (oid >= 0 && oid < n_occ) {
                        sc.act_oid.push_back(oid);
                        sc.act_Wx.push_back(wx);
                        sc.act_Wy.push_back(wy);
                        sc.act_rx.push_back(rx);
                        sc.act_ry.push_back(ry);
                        if (nok_t[oid]) ++n_ok_sum;
                    }
                }
            }
        }

        n_use = static_cast<int>(sc.act_oid.size());
        if (n_use < min_pts) return;

        bool parallel_corridor = false;
        if (n_ok_sum >= min_pts) {
            double a2 = 0.0, b2 = 0.0, c2 = 0.0;
            for (int k = 0; k < n_use; ++k) {
                const int32_t oid = sc.act_oid[k];
                const double ux = nnx_t[oid];
                const double uy = nny_t[oid];
                a2 += ux * ux;
                b2 += ux * uy;
                c2 += uy * uy;
            }
            const double tr2 = a2 + c2;
            const double diff2 = a2 - c2;
            const double disc2 = std::sqrt(std::max(0.0, diff2 * diff2 + 4.0 * b2 * b2));
            const double e0 = 0.5 * (tr2 - disc2);
            const double e1 = 0.5 * (tr2 + disc2);
            if (e1 > 1e-6 && (e0 / e1) < 0.04) {
                parallel_corridor = true;
            }
        }

        double c_it;
        if (use_gm) {
            if (it < 2) c_it = std::max(k_target, std::max(0.50 * gate, 0.16));
            else if (it == 2) c_it = std::max(k_target, std::max(0.35 * gate, 0.11));
            else c_it = std::max(k_target, 1e-4);
        } else {
            c_it = std::max(k_target, std::max(0.4 * gate, 1e-4));
        }
        const double inv_c2 = 1.0 / (c_it * c_it);

        h00 = h01 = h02 = h11 = h12 = h22 = 0.0;
        double g0 = 0.0, g1 = 0.0, g2 = 0.0;
        double w_pts = 0.0;
        int n_lu = 0, n_pp = 0;

        for (int k = 0; k < n_use; ++k) {
            const int32_t oid = sc.act_oid[k];
            const double dWx = sc.act_Wx[k] - qx_t[oid];
            const double dWy = sc.act_Wy[k] - qy_t[oid];
            const double rx = sc.act_rx[k];
            const double ry = sc.act_ry[k];
            const bool is_line = (lu_t[oid] != 0) || (parallel_corridor && nok_t[oid] != 0);

            if (is_line) {
                const double nlx = nx_t[oid];
                const double nly = ny_t[oid];
                const double jl2 = (-ry * nlx + rx * nly) * inv_l;
                const double rl = nlx * dWx + nly * dWy;
                const double denom = 1.0 + rl * rl * inv_c2;
                const double wl = use_gm ? (1.0 / (denom * denom)) : (1.0 / denom);
                const double wnx = wl * nlx;
                const double wny = wl * nly;
                const double wj2 = wl * jl2;
                h00 += wnx * nlx;
                h01 += wnx * nly;
                h02 += wnx * jl2;
                h11 += wny * nly;
                h12 += wny * jl2;
                h22 += wj2 * jl2;
                g0 += wnx * rl;
                g1 += wny * rl;
                g2 += wj2 * rl;
                w_pts += wl;
                ++n_lu;
            } else {
                const double d0 = 1.0 + dWx * dWx * inv_c2;
                const double d1 = 1.0 + dWy * dWy * inv_c2;
                const double w0 = use_gm ? (1.0 / (d0 * d0)) : (1.0 / d0);
                const double w1 = use_gm ? (1.0 / (d1 * d1)) : (1.0 / d1);
                const double j0z = -ry * inv_l;
                const double j1z = rx * inv_l;
                const double w0j = w0 * j0z;
                const double w1j = w1 * j1z;
                h00 += w0;
                h11 += w1;
                h02 += w0j;
                h12 += w1j;
                h22 += w0j * j0z + w1j * j1z;
                g0 += w0 * dWx;
                g1 += w1 * dWy;
                g2 += w0j * dWx + w1j * dWy;
                w_pts += 0.5 * (w0 + w1);
                ++n_pp;
            }
        }

        if (!cfg->has_lam_min) {
            thr = std::max(5.0, 0.10 * w_pts);
        } else if (n_lu > n_pp) {
            thr = std::min(cfg->lam_min, std::max(5.0, 0.08 * w_pts));
        } else if (n_L < 120) {
            thr = std::min(cfg->lam_min, std::max(5.0, 0.12 * w_pts));
        } else {
            thr = cfg->lam_min;
        }

        eigh3_sym(h00, h01, h02, h11, h12, h22, cols);

        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        if (zhang_remap) {
            const double u0 = px - p0x;
            const double u1 = py - p0y;
            const double u2 = wrap_pi(pyaw - p0yaw) * l_char;
            double ur0 = 0.0, ur1 = 0.0, ur2 = 0.0;
            for (int c_i = 0; c_i < 3; ++c_i) {
                if (cols[c_i].lm >= thr && cols[c_i].lm > 1e-12) {
                    const double vx = cols[c_i].vx, vy = cols[c_i].vy, vz = cols[c_i].vz;
                    const double fac = (vx * g0 + vy * g1 + vz * g2) / cols[c_i].lm;
                    const double proj = (vx * u0 + vy * u1 + vz * u2) - fac;
                    ur0 += proj * vx;
                    ur1 += proj * vy;
                    ur2 += proj * vz;
                }
            }
            s0 = ur0 - u0;
            s1 = ur1 - u1;
            s2 = ur2 - u2;
        } else {
            for (int c_i = 0; c_i < 3; ++c_i) {
                if (cols[c_i].lm >= thr && cols[c_i].lm > 1e-12) {
                    const double vx = cols[c_i].vx, vy = cols[c_i].vy, vz = cols[c_i].vz;
                    const double fac = (vx * g0 + vy * g1 + vz * g2) / cols[c_i].lm;
                    s0 -= vx * fac;
                    s1 -= vy * fac;
                    s2 -= vz * fac;
                }
            }
        }

        const double st2 = s2 * inv_l;
        px += s0;
        py += s1;
        pyaw = wrap_pi(pyaw + st2);
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pyaw)) {
            init_empty_icp_result(out);
            return;
        }
        gate = (gate * 0.7 < 0.2) ? 0.2 : (gate * 0.7);
        iters_done = it + 1;
        if (std::hypot(s0, s1) < 1e-3 && std::fabs(st2) < 1e-4) break;
    }

    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pyaw) || !std::isfinite(thr)) {
        init_empty_icp_result(out);
        return;
    }

    /* Post-convergence residuals & inlier evaluation */
    const double cs = std::cos(pyaw);
    const double sn = std::sin(pyaw);
    int n_d10 = 0;
    sc.d50_vals.clear();
    double sum_d2 = 0.0;
    for (int i = 0; i < n_L; ++i) {
        const double wx = cs * Lx[i] - sn * Ly[i] + px;
        const double wy = sn * Lx[i] + cs * Ly[i] + py;
        const double fx = std::floor((wx - ox) * inv_res);
        const double fy = std::floor((wy - oy) * inv_res);
        if (fx >= 0.0 && fx < static_cast<double>(nx_m) &&
            fy >= 0.0 && fy < static_cast<double>(ny_m)) {
            const int fi = static_cast<int>(fy) * nx_m + static_cast<int>(fx);
            const float df = dist_flat[fi];
            const double d = static_cast<double>(df);
            if (df < 0.1f) ++n_d10;
            if (std::isfinite(d) && d < 0.50) {
                sc.d50_vals.push_back(d);
                sum_d2 += d * d;
            }
        }
    }

    out->ok = 1;
    out->pose[0] = px;
    out->pose[1] = py;
    out->pose[2] = pyaw;
    out->n_use = n_use;
    out->n_d10 = n_d10;
    out->n_d50 = static_cast<int32_t>(sc.d50_vals.size());
    out->iters = iters_done;
    out->inl10 = static_cast<double>(n_d10) / static_cast<double>(n_L);
    out->med_res = (out->n_d50 > 0) ? exact_median(sc.d50_vals) : 1e9;
    out->rmse = (out->n_d50 > 0) ? std::sqrt(sum_d2 / static_cast<double>(out->n_d50)) : 1e9;
    out->thr = thr;

    int rank = 0;
    double var_s[3];
    const double var_ok = cfg->sigma_r * cfg->sigma_r * 2.5;
    for (int j = 0; j < 3; ++j) {
        out->lam[j] = cols[j].lm;
        if (cols[j].lm >= thr) {
            ++rank;
            var_s[j] = var_ok;
        } else {
            var_s[j] = 1e4;
        }
    }
    out->rank = rank;

    /* V * diag(var_s) * V^T scaled by [1, 1, inv_l] */
    const double V[3][3] = {
        {cols[0].vx, cols[1].vx, cols[2].vx},
        {cols[0].vy, cols[1].vy, cols[2].vy},
        {cols[0].vz, cols[1].vz, cols[2].vz}
    };
    const double scv[3] = {1.0, 1.0, inv_l};
    for (int r = 0; r < 3; ++r) {
        for (int c_i = 0; c_i < 3; ++c_i) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += V[r][k] * var_s[k] * V[c_i][k];
            out->cov[r * 3 + c_i] = s * scv[r] * scv[c_i];
        }
    }

    const double tr2 = h00 + h11;
    const double diff2 = h00 - h11;
    const double disc2 = std::sqrt(std::max(0.0, diff2 * diff2 + 4.0 * h01 * h01));
    const double lxy0 = 0.5 * (tr2 - disc2);
    const double lxy1 = 0.5 * (tr2 + disc2);
    out->lxy[0] = lxy0;
    out->lxy[1] = lxy1;

    out->has_u_perp = 0;
    out->u_perp[0] = 0.0;
    out->u_perp[1] = 0.0;
    if (rank == 2 && lxy1 >= thr && std::fabs(V[2][0]) < 0.5) {
        const double v0x = V[0][0], v0y = V[1][0];
        const double vn = std::hypot(v0x, v0y);
        if (vn > 1e-6) {
            if ((std::fabs(V[2][0]) * inv_l / vn) < 0.30) {
                const double ux = -v0y / vn;
                const double uy = v0x / vn;
                if ((ux * (h00 * ux + h01 * uy) + uy * (h01 * ux + h11 * uy)) >= thr) {
                    out->has_u_perp = 1;
                    out->u_perp[0] = ux;
                    out->u_perp[1] = uy;
                }
            }
        } else if (lxy0 < thr) {
            double dx_ = h01, dy_ = lxy1 - h00;
            if (std::hypot(dx_, dy_) < 1e-12) {
                dx_ = lxy1 - h11;
                dy_ = h01;
            }
            const double dn = std::hypot(dx_, dy_) + 1e-15;
            out->has_u_perp = 1;
            out->u_perp[0] = dx_ / dn;
            out->u_perp[1] = dy_ / dn;
        }
    }
}

/* Precompute body-frame polar scan minimum range per bin (pose-invariant!). */
void precompute_scan_polar_r(
    const double* Lx, const double* Ly, int n_L,
    int n_bins, std::vector<double>& r_sc) {
    const double kInf = std::numeric_limits<double>::infinity();
    r_sc.assign(static_cast<size_t>(n_bins), kInf);
    const double n_bins_d = static_cast<double>(n_bins);
    for (int i = 0; i < n_L; ++i) {
        const double lx = Lx[i], ly = Ly[i];
        const double r2 = lx * lx + ly * ly;
        if (r2 >= 0.1225 && r2 <= 132.25) {
            const double r = std::sqrt(r2);
            const double a = std::atan2(ly, lx);
            int b = static_cast<int>(std::floor((a + kPi) / (2.0 * kPi) * n_bins_d)) % n_bins;
            if (b < 0) b += n_bins;
            if (r < r_sc[b]) r_sc[b] = r;
        }
    }
}

/* Fast 72-bin 3-neighbor polar occlusion/pierce + chamfer GM metrics matching scan_loc._scan_polar_metrics(). */
void compute_polar_metrics_internal(
    const DroneIcpMapView* map,
    const double* Lx, const double* Ly, int n_L,
    const std::vector<double>& r_sc,
    double px, double py, double pyaw,
    int n_bins,
    bool do_polar,
    std::vector<double>& d_band_scratch,
    std::vector<double>& r_map_scratch,
    DronePolarMetrics* out) {
    init_empty_polar(out);
    if (!map || map->nx <= 0 || map->ny <= 0 || !std::isfinite(map->res) || map->res <= 0.0 ||
        !map->dist_flat || n_bins < 1 || n_L <= 0) return;
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pyaw)) return;

    const double c = std::cos(pyaw);
    const double s = std::sin(pyaw);
    const double ox = map->origin_x;
    const double oy = map->origin_y;
    const double inv_res = 1.0 / map->res;
    const int nx_m = map->nx;
    const int ny_m = map->ny;
    const float* dist_flat = map->dist_flat;

    int n_inl10 = 0, n_inl15 = 0, n_oob = 0;
    int az_bins[12] = {0};
    double gm_sum = 0.0;
    d_band_scratch.clear();

    for (int i = 0; i < n_L; ++i) {
        const double lx = Lx[i], ly = Ly[i];
        const double wx = c * lx - s * ly + px;
        const double wy = s * lx + c * ly + py;
        const double fx = std::floor((wx - ox) * inv_res);
        const double fy = std::floor((wy - oy) * inv_res);
        if (std::isfinite(fx) && std::isfinite(fy) &&
            fx >= 0.0 && fx < static_cast<double>(nx_m) &&
            fy >= 0.0 && fy < static_cast<double>(ny_m)) {
            const int fi = static_cast<int>(fy) * nx_m + static_cast<int>(fx);
            const double d = static_cast<double>(dist_flat[fi]);
            if (std::isfinite(d)) {
                if (d < 0.105) ++n_inl10;
                if (d < 0.155) {
                    ++n_inl15;
                    const double ang = std::atan2(ly, lx);
                    int b12 = static_cast<int>(std::floor((ang + kPi) / (2.0 * kPi) * 12.0)) % 12;
                    if (b12 < 0) b12 += 12;
                    ++az_bins[b12];
                }
                if (d < 0.50) {
                    d_band_scratch.push_back(d);
                    const double t = d * 10.0;  /* d / 0.10 */
                    const double denom = 1.0 + t * t;
                    gm_sum += 1.0 / (denom * denom);
                }
            }
        } else {
            ++n_oob;
        }
    }

    int az_sec = 0;
    for (int b = 0; b < 12; ++b) if (az_bins[b] >= 2) ++az_sec;

    out->n_L = n_L;
    out->n_inl10 = n_inl10;
    out->n_inl15 = n_inl15;
    out->inl10 = static_cast<double>(n_inl10) / static_cast<double>(n_L);
    out->inl15 = static_cast<double>(n_inl15) / static_cast<double>(n_L);
    out->chamfer_gm = gm_sum / static_cast<double>(n_L);
    out->med_res = (d_band_scratch.size() >= 8) ? exact_median(d_band_scratch) : 1e9;
    out->az_sectors = az_sec;
    out->oob_frac = static_cast<double>(n_oob) / static_cast<double>(n_L);

    if (!do_polar || !map->occ_pts_xy || map->n_occ_pts <= 0) {
        return;
    }

    const double kInf = std::numeric_limits<double>::infinity();
    r_map_scratch.assign(static_cast<size_t>(n_bins), kInf);
    const double* occ_xy = map->occ_pts_xy;
    const int n_occ_pts = map->n_occ_pts;
    const double n_bins_d = static_cast<double>(n_bins);

    for (int i = 0; i < n_occ_pts; ++i) {
        const double dmx = occ_xy[2 * i] - px;
        const double dmy = occ_xy[2 * i + 1] - py;
        const double r2 = dmx * dmx + dmy * dmy;
        /* Cheap squared-range pre-filter [0.35^2, 11.5^2] avoids sqrt/atan2 for out-of-range cells */
        if (r2 < 0.1225 || r2 > 132.25) continue;
        const double bmx = c * dmx + s * dmy;
        const double bmy = -s * dmx + c * dmy;
        const double rm = std::sqrt(r2);
        const double am = std::atan2(bmy, bmx);
        int bm = static_cast<int>(std::floor((am + kPi) / (2.0 * kPi) * n_bins_d)) % n_bins;
        if (bm < 0) bm += n_bins;
        if (rm < r_map_scratch[bm]) r_map_scratch[bm] = rm;
    }

    int nb = 0;
    int cnt_agree = 0, cnt_pierce = 0, cnt_short = 0, cnt_ok_env = 0;
    for (int b = 0; b < n_bins; ++b) {
        const double rm = r_map_scratch[b];
        const double rs = r_sc[b];
        if (std::isfinite(rm) && std::isfinite(rs)) {
            ++nb;
            const int bm1 = (b == 0) ? (n_bins - 1) : (b - 1);
            const int bp1 = (b == n_bins - 1) ? 0 : (b + 1);
            const double rm_m1 = r_map_scratch[bm1];
            const double rm_p1 = r_map_scratch[bp1];
            const double rmin3 = std::min(rm, std::min(rm_m1, rm_p1));
            const double rm_m1_f = std::isfinite(rm_m1) ? rm_m1 : 0.0;
            const double rm_p1_f = std::isfinite(rm_p1) ? rm_p1 : 0.0;
            const double rmax3 = std::max(rm, std::max(rm_m1_f, rm_p1_f));
            if (std::fabs(rs - rm) <= 0.20) ++cnt_agree;
            if (rs > (rmax3 + 0.55)) ++cnt_pierce;
            if (rs < (rmin3 - 0.55)) ++cnt_short;
            if (rs >= (rmin3 - 0.22) && rs <= (rmax3 + 0.22)) ++cnt_ok_env;
        }
    }

    out->polar_nb = nb;
    if (nb >= 8) {
        const double nb_d = static_cast<double>(nb);
        out->polar_agree = static_cast<double>(cnt_agree) / nb_d;
        out->polar_pierce = static_cast<double>(cnt_pierce) / nb_d;
        out->polar_short = static_cast<double>(cnt_short) / nb_d;
        out->polar_conflict = out->polar_pierce + out->polar_short;
        out->polar_miss_env = 1.0 - static_cast<double>(cnt_ok_env) / nb_d;
    } else {
        out->polar_agree = 0.0;
        out->polar_pierce = 1.0;
        out->polar_short = 0.0;
        out->polar_conflict = 1.0;
        out->polar_miss_env = 1.0;
    }
}

}  // namespace

extern "C" {

int drone_csm_icp_2d(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double prior_pose[3],
    const DroneIcpConfig* cfg,
    DroneIcpResult* out_res) {
    if (!out_res) return -1;
    init_empty_icp_result(out_res);
    if (!validate_map_for_icp(map) || !validate_icp_cfg(cfg) || !scan_xy || !prior_pose || n_pts <= 0) {
        return 0;  /* ok=0 matches scan_loc.icp() returning None on invalid/empty input */
    }

    std::vector<double> Lx, Ly;
    Lx.reserve(static_cast<size_t>(n_pts));
    Ly.reserve(static_cast<size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        const double x = scan_xy[2 * i];
        const double y = scan_xy[2 * i + 1];
        if (std::isfinite(x) && std::isfinite(y) && std::fabs(x) < 1e100 && std::fabs(y) < 1e100) {
            Lx.push_back(x);
            Ly.push_back(y);
        }
    }
    const int n_L = static_cast<int>(Lx.size());
    if (n_L < cfg->min_pts) return 0;

    IcpScratch sc;
    sc.reserve(static_cast<size_t>(n_L));
    icp_run_one(map, Lx.data(), Ly.data(), n_L,
                prior_pose[0], prior_pose[1], prior_pose[2],
                cfg, sc, out_res);
    return 0;
}

int drone_scan_polar_metrics(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double pose[3],
    int n_bins,
    DronePolarMetrics* out_metrics) {
    if (!out_metrics) return -1;
    init_empty_polar(out_metrics);
    if (!map || !scan_xy || !pose || n_pts <= 0 || n_bins < 1) return 0;

    std::vector<double> Lx, Ly;
    Lx.reserve(static_cast<size_t>(n_pts));
    Ly.reserve(static_cast<size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        const double x = scan_xy[2 * i];
        const double y = scan_xy[2 * i + 1];
        if (std::isfinite(x) && std::isfinite(y) && std::fabs(x) < 1e100 && std::fabs(y) < 1e100) {
            Lx.push_back(x);
            Ly.push_back(y);
        }
    }
    const int n_L = static_cast<int>(Lx.size());
    if (n_L == 0) return 0;

    std::vector<double> r_sc, d_band, r_map;
    d_band.reserve(static_cast<size_t>(n_L));
    precompute_scan_polar_r(Lx.data(), Ly.data(), n_L, n_bins, r_sc);
    compute_polar_metrics_internal(
        map, Lx.data(), Ly.data(), n_L, r_sc,
        pose[0], pose[1], pose[2], n_bins, true,
        d_band, r_map, out_metrics);
    return 0;
}

int drone_csm_icp_multihyp_2d(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double* hyp_poses, int n_hyp,
    const DroneIcpConfig* icp_cfg,
    const DroneMultiHypConfig* mh_cfg,
    DroneIcpResult* out_results,
    DronePolarMetrics* out_polar_opt,
    double* out_scores_opt,
    int32_t* out_best_idx,
    int32_t* out_n_valid) {
    if (out_best_idx) *out_best_idx = -1;
    if (out_n_valid) *out_n_valid = 0;
    if (!out_results || n_hyp < 0) return -1;
    for (int k = 0; k < n_hyp; ++k) {
        init_empty_icp_result(&out_results[k]);
        if (out_polar_opt) init_empty_polar(&out_polar_opt[k]);
        if (out_scores_opt) out_scores_opt[k] = -1e9;
    }
    if (n_hyp == 0) return 0;
    if (!validate_map_for_icp(map) || !validate_icp_cfg(icp_cfg) || !scan_xy || !hyp_poses || n_pts <= 0) {
        return 0;
    }

    /* Filter scan ONCE across all K hypotheses */
    std::vector<double> Lx, Ly;
    Lx.reserve(static_cast<size_t>(n_pts));
    Ly.reserve(static_cast<size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        const double x = scan_xy[2 * i];
        const double y = scan_xy[2 * i + 1];
        if (std::isfinite(x) && std::isfinite(y) && std::fabs(x) < 1e100 && std::fabs(y) < 1e100) {
            Lx.push_back(x);
            Ly.push_back(y);
        }
    }
    const int n_L = static_cast<int>(Lx.size());
    if (n_L < icp_cfg->min_pts) return 0;

    /* Resolve multi-hypothesis schedule & scoring settings */
    const bool use_c2f = (mh_cfg && mh_cfg->use_coarse_to_fine != 0);
    int n_stages = 0;
    double stage_gates[4] = {0.90, 0.45, 0.20, 0.20};
    int stage_iters[4] = {5, 5, 10, 0};
    if (use_c2f) {
        if (mh_cfg->n_stages > 0) {
            n_stages = std::min(4, static_cast<int>(mh_cfg->n_stages));
            for (int s = 0; s < n_stages; ++s) {
                stage_gates[s] = (std::isfinite(mh_cfg->stage_gates[s]) && mh_cfg->stage_gates[s] > 0.0)
                                     ? mh_cfg->stage_gates[s] : 0.20;
                stage_iters[s] = (mh_cfg->stage_iters[s] > 0) ? mh_cfg->stage_iters[s] : 5;
            }
        } else {
            n_stages = 3;
        }
    }

    const bool want_polar = (!mh_cfg || mh_cfg->compute_polar != 0);
    const bool do_polar_rays = want_polar && (map->occ_pts_xy != nullptr && map->n_occ_pts > 0);
    const int polar_bins = (mh_cfg && mh_cfg->polar_bins >= 8) ? mh_cfg->polar_bins : 72;
    const int min_rank = (mh_cfg && mh_cfg->min_rank >= 0) ? mh_cfg->min_rank : 2;
    const double pierce_w = (mh_cfg && std::isfinite(mh_cfg->polar_pierce_weight) && mh_cfg->polar_pierce_weight >= 0.0)
                                ? mh_cfg->polar_pierce_weight : 0.65;
    const double max_pierce = (mh_cfg && std::isfinite(mh_cfg->max_polar_pierce) && mh_cfg->max_polar_pierce > 0.0)
                                  ? mh_cfg->max_polar_pierce : 0.0;

    /* Precompute pose-invariant scan polar bins ONCE */
    std::vector<double> r_sc, d_band, r_map;
    if (want_polar) {
        d_band.reserve(static_cast<size_t>(n_L));
    }
    if (do_polar_rays) {
        precompute_scan_polar_r(Lx.data(), Ly.data(), n_L, polar_bins, r_sc);
    }

    IcpScratch sc;
    sc.reserve(static_cast<size_t>(n_L));

    int best_idx = -1;
    double best_score = -1e18;
    int n_valid = 0;

    for (int k = 0; k < n_hyp; ++k) {
        const double hx = hyp_poses[3 * k];
        const double hy = hyp_poses[3 * k + 1];
        const double hyaw = hyp_poses[3 * k + 2];
        DroneIcpResult& res = out_results[k];

        if (!use_c2f) {
            icp_run_one(map, Lx.data(), Ly.data(), n_L, hx, hy, hyaw, icp_cfg, sc, &res);
        } else {
            double cur_x = hx, cur_y = hy, cur_yaw = hyaw;
            int total_iters = 0;
            bool ok_all = true;
            DroneIcpResult stage_res;
            for (int st = 0; st < n_stages; ++st) {
                DroneIcpConfig scfg = *icp_cfg;
                scfg.gate = stage_gates[st];
                scfg.iters = stage_iters[st];
                /* Coarse stage (gate > 0.5 m) uses Cauchy for wide capture basin; final tight stages
                 * honor icp_cfg->kernel_id (e.g. GM for bystander immunity). */
                if (st == 0 && stage_gates[st] > 0.50) {
                    scfg.kernel_id = DRONE_ICP_KERNEL_CAUCHY;
                }
                icp_run_one(map, Lx.data(), Ly.data(), n_L, cur_x, cur_y, cur_yaw, &scfg, sc, &stage_res);
                if (!stage_res.ok) {
                    ok_all = false;
                    break;
                }
                cur_x = stage_res.pose[0];
                cur_y = stage_res.pose[1];
                cur_yaw = stage_res.pose[2];
                total_iters += stage_res.iters;
            }
            if (ok_all) {
                res = stage_res;
                res.iters = total_iters;
            } else {
                init_empty_icp_result(&res);
            }
        }

        if (!res.ok) continue;
        ++n_valid;

        double comp_sc = 0.0;
        bool eligible = (res.rank >= min_rank);
        if (want_polar) {
            DronePolarMetrics pm;
            compute_polar_metrics_internal(
                map, Lx.data(), Ly.data(), n_L, r_sc,
                res.pose[0], res.pose[1], res.pose[2],
                polar_bins, do_polar_rays, d_band, r_map, &pm);
            if (out_polar_opt) out_polar_opt[k] = pm;

            /* Composite hypothesis score: Chamfer GM + inl10 - polar pierce/short/oob penalties */
            comp_sc = pm.chamfer_gm + 0.35 * res.inl10 - 0.20 * pm.oob_frac;
            if (do_polar_rays && pm.polar_nb >= 8) {
                comp_sc -= pierce_w * pm.polar_pierce + 0.15 * pm.polar_short;
            }
            if (eligible && max_pierce > 0.0 && do_polar_rays && pm.polar_nb >= 8 && pm.polar_pierce > max_pierce) {
                eligible = false;
            }
        } else {
            /* Match accel.py pure-Python fallback identically when compute_polar=False */
            comp_sc = res.inl10;
        }
        if (res.rank == 3) comp_sc += 0.05;
        if (out_scores_opt) out_scores_opt[k] = comp_sc;

        if (eligible && comp_sc > best_score) {
            best_score = comp_sc;
            best_idx = k;
        }
    }

    if (out_best_idx) *out_best_idx = best_idx;
    if (out_n_valid) *out_n_valid = n_valid;
    return 0;
}

}  // extern "C"
