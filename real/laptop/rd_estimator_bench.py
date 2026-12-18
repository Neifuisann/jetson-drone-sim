#!/usr/bin/env python3
"""Standalone R&D benchmark & analysis harness for Estimator, AutoMap Reach & Jetson Nano CPU.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_estimator_bench.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_estimator_bench.py --json-out /dev/shm/tmp/rd_bench.json

Why this script exists:
  Reproduces all three quantitative R&D investigations grounded in all 11 real Kakute H7 flight logs
  in < 20 s (single-process, < 400 MB RSS, strictly read-only on all production files & data_bench/):
    1. Jetson Nano CPU Hotspot & Vectorization R&D:
       Profiles real log26, log27, and log140 scans/ticks through scan_loc.icp(), scan_loc.search(),
       GridMap.build() (+ _Cv2Ndimage / _thick_wall_tables), AutoMap.match() (_worker_match_candidates),
       PositionSupervisor (step / on_vio_pose / ekf_tilt_dv), BellyVel.velocity(), and
       ObstacleFilter.update() (+ obstacle_px4.lidar_bins()), cross-calibrated against real Jetson Nano
       icp_ms timings logged in log26/log27 pos_lidar_*.csv, and verifies exact pure-NumPy/Python 3.6
       vectorized prototypes with >= 1.5x-11x speedup and < 1 mm / 0.05 deg accuracy difference.
    2. log27 -8 m Unmapped Excursion & AutoMap Frontier Reach R&D:
       Quantifies exact AutoMap.record_fix() gate rejections across log27 windows (bystander slide
       t=30.2..35.5 s & t=206..214 s, frontier t=110..135 s, -8.4 m excursion t=135..205 s, home),
       and simulates Baseline vs Slide-Stable Rank-3 Frontier vs Bounded VIO/Belly Frontier Bridge
       closed-loop from auto_map_20261216_113648.npz (-5.64 m), verifying deep reach extension with
       0 slid/bystander scans admitted.
    3. ekf_pois + Wind/Drag ROC & EV_vel Pareto R&D:
       Evaluates current production PositionSupervisor vs World-NED Wind Bias + Sustained-Poison Latch
       Renewal across all 11 real flight ULogs, real log25 vio_live.log, and a 14-case synthetic
       wind/drag/OF-aliasing stress suite (including 9 deg wind + 180 deg yaw + 2 m/s drag + perp &
       anti-parallel aliasing), builds an explicit threshold ROC table, and sweeps EV_vel lag/drag
       and PX4 EKF2_EVV_GATE Pareto curves on real log26 & log27.
"""
import argparse
import bisect
import csv
import gc
import json
import math
import os
import re
import resource
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import cv2
cv2.setNumThreads(1)
import numpy as np
from pyulog import ULog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))

import belly_vel as bv_mod  # noqa: E402
import obstacle_px4 as obx_mod  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import replay_multi_flight_audit as rma  # noqa: E402
import scan_loc as sl  # noqa: E402


NANO_FACTOR = 7.0  # Conservative Cortex-A57 idle/light-load Python/NumPy multiplier vs laptop x86


def _p(rel):
    return os.path.join(ROOT, rel)


def _stats_ms(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return {"n": 0, "med": 0.0, "mean": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "n": int(len(a)),
        "med": round(float(np.median(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
    }


def _fast_gyro_events(att, av):
    """Vectorized 50 Hz yaw-increment aggregator (same output as rma._precompute_gyro_events, ~15x faster)."""
    t_att = att["timestamp"] * 1e-6
    t_av = av["timestamp"] * 1e-6
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    r_att = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    p_att = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    r_av = np.interp(t_av, t_att, r_att)
    p_av = np.interp(t_av, t_att, p_att)
    cos_p = np.cos(p_av)
    cos_p = np.where(np.abs(cos_p) < 0.25, np.copysign(0.25, cos_p), cos_p)
    psi_dot = (av["xyz[1]"] * np.sin(r_av) + av["xyz[2]"] * np.cos(r_av)) / cos_p
    dt_av = np.diff(t_av, prepend=t_av[0])
    dt_av = np.where((dt_av > 0.0) & (dt_av <= 0.1), dt_av, 0.0)
    dpsi_step = psi_dot * dt_av
    # Flush in exact 20 ms buckets via numpy bincount
    buckets = np.floor((t_av - t_av[0]) * 50.0).astype(np.int64)
    nb = int(buckets[-1]) + 1 if len(buckets) else 0
    if nb == 0:
        return []
    acc_b = np.bincount(buckets, weights=dpsi_step, minlength=nb)
    # Last index of each non-empty bucket
    last_idx = np.empty(nb, dtype=np.int64)
    last_idx[:] = -1
    last_idx[buckets] = np.arange(len(buckets), dtype=np.int64)
    ok = last_idx >= 0
    idxs = last_idx[ok]
    return list(zip(t_av[idxs].tolist(), acc_b[ok].tolist(), psi_dot[idxs].tolist()))


def _proc_vmhwm_mb():
    """True per-process peak RSS (VmHWM) from /proc/self/status (immune to inherited parent ru_maxrss)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _load_ulog_min(rel, topics):
    """Load only requested ULog topics to keep RAM lean (< 350 MB)."""
    u = ULog(_p(rel), list(topics))
    return {(d.name, d.multi_id): d.data for d in u.data_list}


# =============================================================================
# SECTION 1: VECTORIZED / ALGORITHMIC PROTOTYPES (Python 3.6 + NumPy/cv2 only)
# =============================================================================


def _eigh3_sym(h00, h01, h02, h11, h12, h22):
    """Exact cyclic Jacobi eigensolver for a 3x3 symmetric matrix (no numpy LAPACK dispatch overhead)."""
    a00, a01, a02 = h00, h01, h02
    a11, a12, a22 = h11, h12, h22
    v00 = v11 = v22 = 1.0
    v01 = v02 = v10 = v12 = v20 = v21 = 0.0
    for _ in range(5):
        if abs(a01) <= 1e-13 and abs(a02) <= 1e-13 and abs(a12) <= 1e-13:
            break
        if abs(a01) > 1e-13:
            tau = (a11 - a00) / (2.0 * a01)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a00, a11, a01, a02, a12 = (a00 - t * a01, a11 + t * a01, 0.0,
                                       c * a02 - s * a12, s * a02 + c * a12)
            v00, v01 = c * v00 - s * v01, s * v00 + c * v01
            v10, v11 = c * v10 - s * v11, s * v10 + c * v11
            v20, v21 = c * v20 - s * v21, s * v20 + c * v21
        if abs(a02) > 1e-13:
            tau = (a22 - a00) / (2.0 * a02)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a00, a22, a02, a01, a12 = (a00 - t * a02, a22 + t * a02, 0.0,
                                       c * a01 - s * a12, s * a01 + c * a12)
            v00, v02 = c * v00 - s * v02, s * v00 + c * v02
            v10, v12 = c * v10 - s * v12, s * v10 + c * v12
            v20, v22 = c * v20 - s * v22, s * v20 + c * v22
        if abs(a12) > 1e-13:
            tau = (a22 - a11) / (2.0 * a12)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a11, a22, a12, a01, a02 = (a11 - t * a12, a22 + t * a12, 0.0,
                                       c * a01 - s * a02, s * a01 + c * a02)
            v01, v02 = c * v01 - s * v02, s * v01 + c * v02
            v11, v12 = c * v11 - s * v12, s * v11 + c * v12
            v21, v22 = c * v21 - s * v22, s * v21 + c * v22
    cols = [(a00, v00, v10, v20), (a11, v01, v11, v21), (a22, v02, v12, v22)]
    if cols[0][0] > cols[1][0]:
        cols[0], cols[1] = cols[1], cols[0]
    if cols[1][0] > cols[2][0]:
        cols[1], cols[2] = cols[2], cols[1]
    if cols[0][0] > cols[1][0]:
        cols[0], cols[1] = cols[1], cols[0]
    return cols


def build_icp_cache(m, thick_tables=None):
    """Pre-flatten GridMap lookup tables into L2-cache-friendly 1D occupied-cell arrays."""
    q_tab, wall_lin = thick_tables if thick_tables is not None else sl._thick_wall_tables(m)
    ny, nx = int(m.ny), int(m.nx)
    dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
    near_flat = (m.near[0].astype(np.int32) * nx + m.near[1].astype(np.int32)).ravel()
    occ_flat_idx = np.nonzero(m.occ.ravel())[0].astype(np.int32)
    if len(occ_flat_idx) == 0:
        occ_flat_idx = np.unique(near_flat)
    remap = np.full(ny * nx, -1, dtype=np.int32)
    remap[occ_flat_idx] = np.arange(len(occ_flat_idx), dtype=np.int32)
    oid_flat = remap[near_flat]
    if np.any(oid_flat < 0):
        u_idx = np.unique(near_flat)
        remap = np.full(ny * nx, -1, dtype=np.int32)
        remap[u_idx] = np.arange(len(u_idx), dtype=np.int32)
        oid_flat = remap[near_flat]
        occ_flat_idx = u_idx
    oy = occ_flat_idx // nx
    ox = occ_flat_idx % nx
    qx = np.ascontiguousarray(q_tab[oy, ox, 0], dtype=np.float64)
    qy = np.ascontiguousarray(q_tab[oy, ox, 1], dtype=np.float64)
    nx_a = np.ascontiguousarray(m.normal[oy, ox, 0], dtype=np.float64)
    ny_a = np.ascontiguousarray(m.normal[oy, ox, 1], dtype=np.float64)
    n_norm = np.hypot(nx_a, ny_a)
    n_ok = n_norm > 0.5
    nnx = np.where(n_ok, nx_a / np.where(n_ok, n_norm, 1.0), 0.0)
    nny = np.where(n_ok, ny_a / np.where(n_ok, n_norm, 1.0), 0.0)
    lu_base = np.ascontiguousarray(m.linear[oy, ox] | (n_ok & wall_lin[oy, ox]), dtype=bool)
    return (dist_flat, oid_flat, qx, qy, nx_a, ny_a, n_ok, nnx, nny, lu_base)


def icp_fast(m, L, prior, cache, iters=15, gate=0.5, c=0.1, lam_min=None, sigma_r=0.03, l_char=1.4, min_pts=16):
    """Bit-exact fast ICP using 1D occupied-cell cache, analytic 2x2 eigs, Jacobi 3x3, and zero-alloc Hs/gs."""
    if m.nx <= 0 or m.ny <= 0 or m.res <= 0.0 or len(L) == 0 or int(iters) < 1 or float(l_char) <= 0.0:
        return None
    L = np.asarray(L, dtype=np.float64)
    fin = np.isfinite(L[:, 0]) & np.isfinite(L[:, 1])
    if not fin.all():
        L = L[fin]
    n_L = len(L)
    if n_L < min_pts:
        return None
    px, py, pyaw = float(prior[0]), float(prior[1]), float(prior[2])
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return None
    Lx = np.ascontiguousarray(L[:, 0])
    Ly = np.ascontiguousarray(L[:, 1])
    dist_flat, oid_flat, qx_t, qy_t, nx_t, ny_t, nok_t, nnx_t, nny_t, lu_t = cache
    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    inv_l = 1.0 / float(l_char)
    thr = 5.0
    cols = None
    h00 = h01 = h02 = h11 = h12 = h22 = 0.0
    n_use = 0
    twopi = 2.0 * math.pi
    for _ in range(int(iters)):
        cs, sn = math.cos(pyaw), math.sin(pyaw)
        relx = cs * Lx - sn * Ly
        rely = sn * Lx + cs * Ly
        Wx = relx + px
        Wy = rely + py
        ix = np.floor((Wx - ox) * inv_res).astype(np.int32)
        iy = np.floor((Wy - oy) * inv_res).astype(np.int32)
        ok = (ix >= 0) & (ix < nx_m) & (iy >= 0) & (iy < ny_m)
        if not ok.all():
            fi_ok = iy[ok] * nx_m + ix[ok]
            use_sub = dist_flat[fi_ok] < gate
            n_use = int(use_sub.sum())
            if n_use < min_pts:
                return None
            idx_ok = np.nonzero(ok)[0][use_sub]
            oid = oid_flat[fi_ok[use_sub]]
            Wux, Wuy = Wx[idx_ok], Wy[idx_ok]
            relux, reluy = relx[idx_ok], rely[idx_ok]
        else:
            fi_ok = iy * nx_m + ix
            use_sub = dist_flat[fi_ok] < gate
            n_use = int(use_sub.sum())
            if n_use < min_pts:
                return None
            oid = oid_flat[fi_ok[use_sub]]
            Wux, Wuy = Wx[use_sub], Wy[use_sub]
            relux, reluy = relx[use_sub], rely[use_sub]

        n_ok = nok_t[oid]
        lu = lu_t[oid]
        if int(n_ok.sum()) >= min_pts:
            nnx_u = nnx_t[oid]
            nny_u = nny_t[oid]
            a2 = float(np.dot(nnx_u, nnx_u))
            b2 = float(np.dot(nnx_u, nny_u))
            c2 = float(np.dot(nny_u, nny_u))
            tr2 = a2 + c2
            disc2 = math.sqrt(max(0.0, (a2 - c2) * (a2 - c2) + 4.0 * b2 * b2))
            e0, e1 = 0.5 * (tr2 - disc2), 0.5 * (tr2 + disc2)
            if e1 > 1e-6 and (e0 / e1) < 0.04:
                lu = lu | n_ok

        dWx = Wux - qx_t[oid]
        dWy = Wuy - qy_t[oid]
        c_it = max(float(c), 0.4 * gate, 1e-4)
        inv_c2 = 1.0 / (c_it * c_it)
        h00 = h01 = h02 = h11 = h12 = h22 = 0.0
        g0 = g1 = g2 = 0.0
        w_pts = 0.0
        n_lu = int(lu.sum())
        if n_lu:
            if n_lu == n_use:
                nlx, nly = nx_t[oid], ny_t[oid]
                dWlx, dWly = dWx, dWy
                rellx, relly = relux, reluy
            else:
                oid_l = oid[lu]
                nlx, nly = nx_t[oid_l], ny_t[oid_l]
                dWlx, dWly = dWx[lu], dWy[lu]
                rellx, relly = relux[lu], reluy[lu]
            jl2 = (-relly * nlx + rellx * nly) * inv_l
            rl = nlx * dWlx + nly * dWly
            wl = 1.0 / (1.0 + rl * rl * inv_c2)
            wnx = wl * nlx
            wny = wl * nly
            wj2 = wl * jl2
            h00 += float(np.dot(wnx, nlx))
            h01 += float(np.dot(wnx, nly))
            h02 += float(np.dot(wnx, jl2))
            h11 += float(np.dot(wny, nly))
            h12 += float(np.dot(wny, jl2))
            h22 += float(np.dot(wj2, jl2))
            g0 += float(np.dot(wnx, rl))
            g1 += float(np.dot(wny, rl))
            g2 += float(np.dot(wj2, rl))
            w_pts += float(wl.sum())
        n_pp = n_use - n_lu
        if n_pp:
            if n_lu == 0:
                r0, r1 = dWx, dWy
                relpx, relpy = relux, reluy
            else:
                pp = ~lu
                r0, r1 = dWx[pp], dWy[pp]
                relpx, relpy = relux[pp], reluy[pp]
            w0 = 1.0 / (1.0 + r0 * r0 * inv_c2)
            w1 = 1.0 / (1.0 + r1 * r1 * inv_c2)
            j0z = -relpy * inv_l
            j1z = relpx * inv_l
            w0j = w0 * j0z
            w1j = w1 * j1z
            sw0 = float(w0.sum())
            sw1 = float(w1.sum())
            h00 += sw0
            h11 += sw1
            h02 += float(w0j.sum())
            h12 += float(w1j.sum())
            h22 += float(np.dot(w0j, j0z) + np.dot(w1j, j1z))
            g0 += float(np.dot(w0, r0))
            g1 += float(np.dot(w1, r1))
            g2 += float(np.dot(w0j, r0) + np.dot(w1j, r1))
            w_pts += 0.5 * (sw0 + sw1)
        if lam_min is None:
            thr = max(5.0, 0.10 * w_pts)
        elif n_lu > n_pp:
            thr = min(float(lam_min), max(5.0, 0.08 * w_pts))
        elif n_L < 120:
            thr = min(float(lam_min), max(5.0, 0.12 * w_pts))
        else:
            thr = float(lam_min)
        cols = _eigh3_sym(h00, h01, h02, h11, h12, h22)
        s0 = s1 = s2 = 0.0
        for lm, vx, vy, vz in cols:
            if lm >= thr:
                fac = (vx * g0 + vy * g1 + vz * g2) / lm
                s0 -= vx * fac
                s1 -= vy * fac
                s2 -= vz * fac
        st2 = s2 * inv_l
        px += s0
        py += s1
        pyaw = (pyaw + st2 + math.pi) % twopi - math.pi
        gate = 0.2 if gate * 0.7 < 0.2 else gate * 0.7
        if math.hypot(s0, s1) < 1e-3 and abs(st2) < 1e-4:
            break
    cs, sn = math.cos(pyaw), math.sin(pyaw)
    ix = np.floor((cs * Lx - sn * Ly + px - ox) * inv_res).astype(np.int32)
    iy = np.floor((sn * Lx + cs * Ly + py - oy) * inv_res).astype(np.int32)
    ok = (ix >= 0) & (ix < nx_m) & (iy >= 0) & (iy < ny_m)
    fi = iy[ok] * nx_m + ix[ok]
    inl = float((dist_flat[fi] < 0.1).sum()) / float(n_L)
    lam = np.array([cols[0][0], cols[1][0], cols[2][0]], dtype=np.float64)
    V = np.array([
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
        [cols[0][3], cols[1][3], cols[2][3]],
    ], dtype=np.float64)
    rank = int((lam >= thr).sum())
    scale_vec = np.array([1.0, 1.0, inv_l])
    var_s = np.where(lam >= thr, sigma_r ** 2 * 2.5, 1e4)
    cov = (((V * var_s) @ V.T) * scale_vec[:, None]) * scale_vec[None, :]
    tr2 = h00 + h11
    disc2 = math.sqrt(max(0.0, (h00 - h11) * (h00 - h11) + 4.0 * h01 * h01))
    lxy0, lxy1 = 0.5 * (tr2 - disc2), 0.5 * (tr2 + disc2)
    lxy = np.array([lxy0, lxy1], dtype=np.float64)
    u_perp = None
    if rank == 2 and lxy1 >= thr and abs(V[2, 0]) < 0.5:
        v0x, v0y = float(V[0, 0]), float(V[1, 0])
        vn = math.hypot(v0x, v0y)
        if vn > 1e-6:
            if (abs(float(V[2, 0])) * inv_l / vn) < 0.30:
                ux, uy = -v0y / vn, v0x / vn
                if (ux * (h00 * ux + h01 * uy) + uy * (h01 * ux + h11 * uy)) >= thr:
                    u_perp = np.array([ux, uy], dtype=np.float64)
        elif lxy0 < thr:
            dx_, dy_ = h01, lxy1 - h00
            if math.hypot(dx_, dy_) < 1e-12:
                dx_, dy_ = lxy1 - h11, h01
            dn = math.hypot(dx_, dy_) + 1e-15
            u_perp = np.array([dx_ / dn, dy_ / dn], dtype=np.float64)
    return {"pose": np.array([px, py, pyaw]), "cov": cov, "n": n_use, "inl": inl, "rank": rank,
            "lam": lam, "u_perp": u_perp, "lxy": lxy, "thr": thr}


def build_search_lut(m, sigma, pad=104):
    lut = sl._dist_exp_lut(m, sigma)
    ny, nx = lut.shape
    P = int(pad)
    S = nx + 2 * P
    buf = np.zeros((ny + 2 * P, S), dtype=np.float32)
    buf[P:P + ny, P:P + nx] = lut
    return buf.ravel(), P, S, ny, nx


def search_vol_batch(m, L32, center, rx, ry, yaws, lut_info):
    """Exact batched integer-cell 1D padded LUT correlative search volume."""
    lut_flat, P, S, ny, nx = lut_info
    inv_res = np.float32(1.0 / m.res)
    ox, oy = np.float32(m.origin[0]), np.float32(m.origin[1])
    cx, cy, cyaw = float(center[0]), float(center[1]), float(center[2])
    grid_off = (ry[None, :] * S + rx[:, None]).ravel().astype(np.int32)
    angs = (cyaw + yaws + math.pi) % (2.0 * math.pi) - math.pi
    cs = np.cos(angs).astype(np.float32)
    sn = np.sin(angs).astype(np.float32)
    Lx, Ly = L32[:, 0], L32[:, 1]
    Wx = cs[:, None] * Lx[None, :] - sn[:, None] * Ly[None, :] + np.float32(cx - ox)
    Wy = sn[:, None] * Lx[None, :] + cs[:, None] * Ly[None, :] + np.float32(cy - oy)
    ix0 = np.floor(Wx * inv_res).astype(np.int32)
    iy0 = np.floor(Wy * inv_res).astype(np.int32)
    max_rx = int(max(abs(rx[0]), abs(rx[-1])))
    max_ry = int(max(abs(ry[0]), abs(ry[-1])))
    inb = (ix0 >= -max_rx) & (ix0 <= nx + max_rx - 1) & (iy0 >= -max_ry) & (iy0 <= ny + max_ry - 1)
    base = np.where(inb, (iy0 + P) * S + (ix0 + P), max_ry * S + max_rx).astype(np.int32)
    A, N = base.shape
    M = len(grid_off)
    if A * M * N <= 260000:
        vol = lut_flat[base[:, None, :] + grid_off[None, :, None]].sum(axis=2)
    else:
        vol = np.empty((A, M), dtype=np.float32)
        for ia in range(A):
            vol[ia] = lut_flat[grid_off[:, None] + base[ia][None, :]].sum(axis=1)
    return vol, angs


def search_fast(m, L, prior, xy=0.6, yaw_deg=6.0, step=0.1, yaw_step_deg=1.5, topk=12, lut15=None, lut25=None):
    L32 = np.asarray(L, dtype=np.float32)
    fin = np.isfinite(L32[:, 0]) & np.isfinite(L32[:, 1])
    L32 = L32[fin, :2] if not fin.all() else L32[:, :2]
    if len(L32) == 0:
        return np.array(prior, float), 0.0
    if xy > 0.7 or yaw_deg > 7.0:
        step_c = max(0.25, step * 2.5)
        yaw_step_c = max(3.0, yaw_step_deg * 2.0)
        xs_c = np.arange(-xy, xy + 1e-9, step_c)
        ys_c = np.arange(-xy, xy + 1e-9, step_c)
        yaws_c = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_c))
        rx_c = np.rint(xs_c / m.res).astype(np.int32)
        ry_c = np.rint(ys_c / m.res).astype(np.int32)
        vol, angs = search_vol_batch(m, L32, prior, rx_c, ry_c, yaws_c, lut25)
        dx = (prior[0] + np.repeat(xs_c, len(ys_c))).astype(np.float32)
        dy = (prior[1] + np.tile(ys_c, len(xs_c))).astype(np.float32)
        M = len(dx)
        flat = vol.ravel()
        topk = int(max(1, topk))
        cand_n = min(len(flat), max(topk * 25, 250))
        top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        nms_xy = 0.8 * step_c
        nms_y = math.radians(0.8 * yaw_step_c)
        picked = []
        best_c = float(flat[top_idx[0]]) if len(top_idx) else 0.0
        for fi in top_idx:
            if len(picked) >= 4 and float(flat[fi]) < 0.72 * best_c:
                break
            ia, im = int(fi // M), int(fi % M)
            cx, cy, ca = float(dx[im]), float(dy[im]), float(angs[ia])
            if all(abs(cx - px_) >= nms_xy or abs(cy - py_) >= nms_xy or abs(sl.wrap(ca - pa_)) >= nms_y
                   for px_, py_, pa_ in picked):
                picked.append((cx, cy, ca))
                if len(picked) >= topk:
                    break
        if not picked:
            return np.array(prior, float), 0.0
        fxy = min(step_c, 0.2)
        fyaw = min(yaw_step_c, yaw_step_deg)
        xs_f = np.arange(-fxy, fxy + 1e-9, step)
        ys_f = np.arange(-fxy, fxy + 1e-9, step)
        yaws_f = np.radians(np.arange(-fyaw, fyaw + 1e-9, yaw_step_deg))
        rx_f = np.rint(xs_f / m.res).astype(np.int32)
        ry_f = np.rint(ys_f / m.res).astype(np.int32)
        lut_flat, P, S, ny, nx = lut15
        grid_off_f = (ry_f[None, :] * S + rx_f[:, None]).ravel().astype(np.int32)
        dx_f_rel = np.repeat(xs_f, len(ys_f))
        dy_f_rel = np.tile(ys_f, len(xs_f))
        K, Af, Mf = len(picked), len(yaws_f), len(grid_off_f)
        cxs = np.array([p[0] for p in picked], dtype=np.float32)
        cys = np.array([p[1] for p in picked], dtype=np.float32)
        cas = (np.array([p[2] for p in picked], dtype=np.float64)[:, None] + yaws_f[None, :] + math.pi) % (2.0 * math.pi) - math.pi
        cs = np.cos(cas).astype(np.float32).ravel()
        sn = np.sin(cas).astype(np.float32).ravel()
        cxs_r = np.repeat(cxs, Af) - np.float32(m.origin[0])
        cys_r = np.repeat(cys, Af) - np.float32(m.origin[1])
        inv_res = np.float32(1.0 / m.res)
        Wx = cs[:, None] * L32[None, :, 0] - sn[:, None] * L32[None, :, 1] + cxs_r[:, None]
        Wy = sn[:, None] * L32[None, :, 0] + cs[:, None] * L32[None, :, 1] + cys_r[:, None]
        ix0 = np.floor(Wx * inv_res).astype(np.int32)
        iy0 = np.floor(Wy * inv_res).astype(np.int32)
        max_rx = int(max(abs(rx_f[0]), abs(rx_f[-1])))
        max_ry = int(max(abs(ry_f[0]), abs(ry_f[-1])))
        inb = (ix0 >= -max_rx) & (ix0 <= nx + max_rx - 1) & (iy0 >= -max_ry) & (iy0 <= ny + max_ry - 1)
        base = np.where(inb, (iy0 + P) * S + (ix0 + P), max_ry * S + max_rx).astype(np.int32)
        vf = lut_flat[base[:, None, :] + grid_off_f[None, :, None]].sum(axis=2)
        best_flat = int(np.argmax(vf))
        ika, im = best_flat // Mf, best_flat % Mf
        ik, ia = ika // Af, ika % Af
        best = np.array([picked[ik][0] + float(dx_f_rel[im]), picked[ik][1] + float(dy_f_rel[im]), float(cas[ik, ia])])
        return best, float(vf[ika, im]) / max(len(L32), 1)
    xs = np.arange(-xy, xy + 1e-9, step)
    ys = np.arange(-xy, xy + 1e-9, step)
    yaws = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_deg))
    rx = np.rint(xs / m.res).astype(np.int32)
    ry = np.rint(ys / m.res).astype(np.int32)
    vol, angs = search_vol_batch(m, L32, prior, rx, ry, yaws, lut15)
    ia, im = np.unravel_index(int(np.argmax(vol)), vol.shape)
    dx = prior[0] + np.repeat(xs, len(ys))
    dy = prior[1] + np.tile(ys, len(xs))
    return np.array([float(dx[im]), float(dy[im]), float(angs[ia])]), float(vol[ia, im]) / max(len(L32), 1)


def grid_build_fast(points, res=0.05, min_hits=2, pad=2.0, normal_r=0.2):
    """Fast GridMap.build matching Jetson _Cv2Ndimage semantics (np.bincount + int32 cv2 EDT + occ-only PCA)."""
    res = float(res)
    points = np.asarray(points, float)
    points = points[np.isfinite(points[:, 0]) & np.isfinite(points[:, 1]), :2]
    pad = max(float(pad), res)
    lo = points.min(0) - pad
    hi = points.max(0) + pad
    nx, ny = int(math.ceil((hi[0] - lo[0]) / res)), int(math.ceil((hi[1] - lo[1]) / res))
    ix = np.clip(((points[:, 0] - lo[0]) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((points[:, 1] - lo[1]) / res).astype(np.int32), 0, ny - 1)
    flat = iy * nx + ix
    ncell = ny * nx
    cnt = np.bincount(flat, minlength=ncell).astype(np.int32).reshape(ny, nx)
    occ = cnt >= min_hits
    sx_p = np.bincount(flat, weights=points[:, 0], minlength=ncell).reshape(ny, nx)
    sy_p = np.bincount(flat, weights=points[:, 1], minlength=ncell).reshape(ny, nx)
    inv_cnt = 1.0 / np.maximum(cnt, 1)
    cellpt = np.empty((ny, nx, 2), dtype=np.float32)
    cellpt[..., 0] = (sx_p * inv_cnt).astype(np.float32)
    cellpt[..., 1] = (sy_p * inv_cnt).astype(np.float32)
    _, lab = cv2.distanceTransformWithLabels((~occ).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    oy, ox = np.nonzero(occ)
    lmax = int(lab.max())
    ly = np.zeros(lmax + 1, np.int32)
    lx = np.zeros(lmax + 1, np.int32)
    ly[lab[oy, ox]] = oy
    lx[lab[oy, ox]] = ox
    niy = ly[lab]
    nix = lx[lab]
    dist = np.hypot(np.arange(ny, dtype=np.float32)[:, None] - niy.astype(np.float32),
                    np.arange(nx, dtype=np.float32)[None, :] - nix.astype(np.float32)) * np.float32(res)
    near = np.stack([niy, nix], 0)
    k = 2 * int(round(normal_r / res)) + 1
    o = occ.astype(np.float32)
    xc = (np.arange(nx, dtype=np.float32) - 0.5 * nx)[None, :]
    yc = (np.arange(ny, dtype=np.float32) - 0.5 * ny)[:, None]
    ox_, oy_ = o * xc, o * yc

    def box(a):
        return cv2.boxFilter(a, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)

    n0, sx, sy = box(o), box(ox_), box(oy_)
    sxx, syy, sxy = box(ox_ * xc), box(oy_ * yc), box(ox_ * yc)
    n0_o = n0[oy, ox].astype(np.float64)
    denom = np.maximum(n0_o, 1.0)
    mx, my = sx[oy, ox] / denom, sy[oy, ox] / denom
    cxx = np.maximum(sxx[oy, ox] / denom - mx * mx, 0.0)
    cyy = np.maximum(syy[oy, ox] / denom - my * my, 0.0)
    cxy = sxy[oy, ox] / denom - mx * my
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = np.sqrt(np.maximum(tr * tr * 0.25 - det, 0.0))
    l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc
    dx_, dy_ = cxy, l1 - cxx
    bad = np.hypot(dx_, dy_) < 1e-9
    dx_ = np.where(bad, l1 - cyy, dx_)
    dy_ = np.where(bad, cxy, dy_)
    nn = np.nan_to_num(np.hypot(dx_, dy_)) + 1e-12
    normal = np.zeros((ny, nx, 2), np.float32)
    normal[oy, ox, 0] = (-np.nan_to_num(dy_) / nn).astype(np.float32)
    normal[oy, ox, 1] = (np.nan_to_num(dx_) / nn).astype(np.float32)
    linear = np.zeros((ny, nx), dtype=bool)
    linear[oy, ox] = (n0_o >= 3.0) & (l2 < 0.15 * l1)
    return sl.GridMap(lo, res, occ, dist, near, normal, linear, cellpt)


def thick_wall_fast(m):
    """Fast _thick_wall_tables using float32 cv2.boxFilter (identical wall_lin & q_tab)."""
    ny, nx = m.ny, m.nx
    q_tab = m.cellpt.astype(np.float64).copy()
    nx_m = m.normal[..., 0].astype(np.float32)
    ny_m = m.normal[..., 1].astype(np.float32)
    has_no = m.occ & (np.hypot(nx_m, ny_m) > 0.5)
    h_f = has_no.astype(np.float32)
    c2 = np.where(has_no, nx_m * nx_m - ny_m * ny_m, np.float32(0.0))
    s2 = np.where(has_no, np.float32(2.0) * nx_m * ny_m, np.float32(0.0))
    nc4 = cv2.boxFilter(h_f, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
    coh4 = np.hypot(cv2.boxFilter(c2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT),
                    cv2.boxFilter(s2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)) / np.maximum(nc4, 1.0)
    nc2 = cv2.boxFilter(h_f, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
    coh2 = np.hypot(cv2.boxFilter(c2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT),
                    cv2.boxFilter(s2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)) / np.maximum(nc2, 1.0)
    wall_lin = m.linear | (m.occ & (nc4 >= 12) & (coh4 >= 0.85))
    oy, ox = np.nonzero(m.occ)
    if len(oy) > 0:
        nx0 = nx_m[oy, ox].astype(np.float64)
        ny0 = ny_m[oy, ox].astype(np.float64)
        has_n = has_no[oy, ox]
        sx = q_tab[oy, ox, 0].copy()
        sy = q_tab[oy, ox, 1].copy()
        cnt = np.ones(len(oy), np.int32)
        sts = {}
        for sgn in (-1, 1):
            act = has_n.copy()
            st = np.zeros(len(oy), np.int32)
            for step in (1, 2, 3):
                ix_s = np.rint(ox + sgn * step * nx0).astype(np.int32)
                iy_s = np.rint(oy + sgn * step * ny0).astype(np.int32)
                inb = act & (ix_s >= 0) & (ix_s < nx) & (iy_s >= 0) & (iy_s < ny)
                ix_c = np.clip(ix_s, 0, nx - 1)
                iy_c = np.clip(iy_s, 0, ny - 1)
                dot = np.abs(nx0 * nx_m[iy_c, ix_c] + ny0 * ny_m[iy_c, ix_c])
                ok_s = inb & m.occ[iy_c, ix_c] & (dot > 0.7)
                sx[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 0]
                sy[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 1]
                cnt[ok_s] += 1
                st[ok_s] += 1
                act = ok_s
            sts[sgn] = st
        int_o = (sts[1] >= 1) & (sts[-1] >= 1) & has_n & (coh2[oy, ox] >= 0.75)
        if np.any(int_o):
            mx = sx[int_o] / cnt[int_o]
            my = sy[int_o] / cnt[int_o]
            proj = (mx - q_tab[oy[int_o], ox[int_o], 0]) * nx0[int_o] + (my - q_tab[oy[int_o], ox[int_o], 1]) * ny0[int_o]
            q_tab[oy[int_o], ox[int_o], 0] += proj * nx0[int_o]
            q_tab[oy[int_o], ox[int_o], 1] += proj * ny0[int_o]
    return q_tab, wall_lin


def match_candidates_fast(map_paths, scans_body, ekf_poses, min_inl=0.68, min_pts=24, max_res_m=0.06, min_agree=3):
    """Fast AutoMap.match: lazy _thick_wall_tables + coarse-score gate + batched search + icp_fast."""
    K = len(scans_body)
    need_agree = min(int(min_agree), K)
    L0 = np.asarray(scans_body[0], dtype=np.float64)
    L0_c = L0[::max(1, len(L0) // 120)].astype(np.float32)
    ekf_arr = np.asarray(ekf_poses, dtype=np.float64)
    xs_fast = np.arange(-1.5, 1.51, 0.30)
    ys_fast = np.arange(-1.5, 1.51, 0.30)
    yaws_fast = np.radians(np.arange(-20.0, 20.1, 5.0))
    xs_c = np.arange(-2.4, 2.41, 0.40)
    ys_c = np.arange(-2.4, 2.41, 0.40)
    yaws_c = np.radians(np.arange(-180.0, 180.0, 12.0))
    dx_f_rel = np.repeat(xs_fast, len(ys_fast))
    dy_f_rel = np.tile(ys_fast, len(xs_fast))
    dx_c_rel = np.repeat(xs_c, len(ys_c))
    dy_c_rel = np.tile(ys_c, len(xs_c))

    best_win = None
    for path in map_paths:
        with np.load(path) as z:
            cellpt = z["cellpt"] if "cellpt" in z.files else None
            m = sl.GridMap(z["origin"], float(z["res"]), z["occ"], z["dist"], z["near"], z["normal"], z["linear"], cellpt)
            m.extra = {k: z[k] for k in z.files if k not in ("origin", "res", "occ", "dist", "near", "normal", "linear", "cellpt")}
        if m.nx == 0 or m.ny == 0 or int(m.occ.sum()) < 40:
            continue
        anchors = []
        poses_ex = (m.extra or {}).get("poses")
        if poses_ex is not None and len(poses_ex) > 0:
            poses_ex = np.asarray(poses_ex, dtype=np.float64)
            for row in poses_ex[::max(1, len(poses_ex) // 40)]:
                ax, ay, ayaw = float(row[1]), float(row[2]), float(row[3])
                if all(math.hypot(ax - p[0], ay - p[1]) >= 2.5 for p in anchors):
                    anchors.append((ax, ay, ayaw))
                    if len(anchors) >= 4:
                        break
        if not anchors:
            oy, ox = np.nonzero(m.occ)
            anchors.append((float(m.origin[0] + (ox.mean() + 0.5) * m.res),
                            float(m.origin[1] + (oy.mean() + 0.5) * m.res), 0.0))

        rx_f = np.rint(xs_fast / m.res).astype(np.int32)
        ry_f = np.rint(ys_fast / m.res).astype(np.int32)
        lut20 = build_search_lut(m, 0.20, pad=max(64, int(np.max(np.abs(rx_f))) * 2 + 4))
        a0 = anchors[0]
        vf, angsf = search_vol_batch(m, L0_c, a0, rx_f, ry_f, yaws_fast, lut20)
        peak_f = float(vf.max()) / max(len(L0_c), 1) if vf.size else 0.0
        icp_cache = None

        def _ensure_cache():
            nonlocal icp_cache
            if icp_cache is None:
                tw = thick_wall_fast(m)
                m._thick_tables = tw
                icp_cache = build_icp_cache(m, thick_tables=tw)
            return icp_cache

        def _verify(cands, cur_best):
            if not cands:
                return cur_best, False
            cands.sort(key=lambda x: x[0], reverse=True)
            cache = _ensure_cache()
            for _sc0, fx0, r0 in cands[:3]:
                p0 = fx0["pose"]
                dyaw = ps.wrap_pi(float(p0[2]) - float(ekf_arr[0, 2]))
                c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                tx = float(p0[0]) - (c_d * float(ekf_arr[0, 0]) - s_d * float(ekf_arr[0, 1]))
                ty = float(p0[1]) - (s_d * float(ekf_arr[0, 0]) + c_d * float(ekf_arr[0, 1]))
                ainls = [float(fx0["inl"])]
                ares = [float(r0)]
                for k in range(1, K):
                    Lk = np.asarray(scans_body[k], dtype=np.float64)
                    ek = ekf_arr[k]
                    prx = c_d * float(ek[0]) - s_d * float(ek[1]) + tx
                    pry = s_d * float(ek[0]) + c_d * float(ek[1]) + ty
                    pryaw = ps.wrap_pi(float(ek[2]) + dyaw)
                    fxk = icp_fast(m, Lk, (prx, pry, pryaw), cache)
                    if fxk and fxk["rank"] == 3 and fxk["n"] >= min_pts and fxk["inl"] >= min_inl:
                        if math.hypot(fxk["pose"][0] - prx, fxk["pose"][1] - pry) <= 0.25 and abs(ps.wrap_pi(fxk["pose"][2] - pryaw)) <= math.radians(6.0):
                            rk = ps._scan_med_residual(m, Lk, fxk["pose"])
                            if rk <= max_res_m:
                                ainls.append(float(fxk["inl"]))
                                ares.append(float(rk))
                if len(ainls) >= need_agree:
                    mi = float(np.mean(ainls))
                    mr = float(np.mean(ares))
                    sc = mi - 2.0 * mr
                    if cur_best is None or sc > cur_best[0]:
                        cur_best = (sc, {"matched": True, "path": path, "match_score": round(mi, 3),
                                         "pose0": p0.tolist(), "n_agree": len(ainls)})
                    if mi >= 0.84 and len(ainls) >= K and mr <= max_res_m:
                        return cur_best, True
            return cur_best, False

        fast_cands = []
        if peak_f >= 0.42:
            cache = _ensure_cache()
            Mf = len(dx_f_rel)
            flat_f = vf.ravel()
            top_f = np.argsort(flat_f)[-min(len(flat_f), 32):][::-1]
            picked_f = []
            for fi in top_f:
                ia, im = int(fi // Mf), int(fi % Mf)
                cx_, cy_, ca_ = a0[0] + float(dx_f_rel[im]), a0[1] + float(dy_f_rel[im]), float(angsf[ia])
                if all(abs(cx_ - px_) >= 0.40 or abs(cy_ - py_) >= 0.40 or abs(ps.wrap_pi(ca_ - pa_)) >= math.radians(10.0)
                       for px_, py_, pa_ in picked_f):
                    picked_f.append((cx_, cy_, ca_))
                    if len(picked_f) >= 4:
                        break
            for cx_, cy_, ca_ in picked_f:
                fx0 = icp_fast(m, L0, (cx_, cy_, ca_), cache)
                if fx0 and fx0["rank"] == 3 and fx0["n"] >= min_pts and fx0["inl"] >= min_inl:
                    r0 = ps._scan_med_residual(m, L0, fx0["pose"])
                    if r0 <= max_res_m:
                        fast_cands.append((fx0["inl"] - 2.0 * r0, fx0, r0))
        best_win, fast_ok = _verify(fast_cands, best_win)
        if not fast_ok:
            rx_c = np.rint(xs_c / m.res).astype(np.int32)
            ry_c = np.rint(ys_c / m.res).astype(np.int32)
            lut25 = build_search_lut(m, 0.25, pad=int(np.max(np.abs(rx_c))) * 2 + 4)
            cand_fixes = []
            for anc in anchors:
                vc, angsc = search_vol_batch(m, L0_c, anc, rx_c, ry_c, yaws_c, lut25)
                if not vc.size or (float(vc.max()) / max(len(L0_c), 1)) < 0.45:
                    continue
                cache = _ensure_cache()
                Mc = len(dx_c_rel)
                flat_c = vc.ravel()
                top_c = np.argpartition(flat_c, -120)[-120:]
                top_c = top_c[np.argsort(flat_c[top_c])[::-1]]
                picked = []
                for fi in top_c:
                    ia, im = int(fi // Mc), int(fi % Mc)
                    cx_, cy_, ca_ = anc[0] + float(dx_c_rel[im]), anc[1] + float(dy_c_rel[im]), float(angsc[ia])
                    if all(abs(cx_ - px_) >= 0.45 or abs(cy_ - py_) >= 0.45 or abs(ps.wrap_pi(ca_ - pa_)) >= math.radians(15.0)
                           for px_, py_, pa_ in picked):
                        picked.append((cx_, cy_, ca_))
                        if len(picked) >= 6:
                            break
                for cx_, cy_, ca_ in picked:
                    fx0 = icp_fast(m, L0, (cx_, cy_, ca_), cache)
                    if fx0 and fx0["rank"] == 3 and fx0["n"] >= min_pts and fx0["inl"] >= min_inl:
                        r0 = ps._scan_med_residual(m, L0, fx0["pose"])
                        if r0 <= max_res_m:
                            cand_fixes.append((fx0["inl"] - 2.0 * r0, fx0, r0))
            best_win, _ = _verify(cand_fixes, best_win)
        if best_win is not None and best_win[1]["match_score"] >= 0.84 and best_win[1]["n_agree"] >= K:
            break
    return best_win[1] if best_win else {"matched": False}


class PrefixTiltTracker(object):
    """O(log N) bisect + O(1) prefix-sum replacement for PositionSupervisor.ekf_tilt_dv()."""

    def __init__(self, maxlen=400):
        self.maxlen = maxlen
        self.ts = []
        self.buf = []

    def clear(self):
        self.ts.clear()
        self.buf.clear()

    def append(self, t, vx, vy, r, p, y, h):
        valid = (math.isfinite(r) and math.isfinite(p) and math.isfinite(y) and math.isfinite(h)
                 and h >= 0.25 and abs(r) <= 0.70 and abs(p) <= 0.70)
        if valid:
            ax_b = -9.81 * math.tan(p)
            ay_b = 9.81 * math.tan(r) / max(math.cos(p), 0.5)
            cy, sy = math.cos(y), math.sin(y)
            ax_w = cy * ax_b - sy * ay_b
            ay_w = sy * ax_b + cy * ay_b
            bad = 0
        else:
            ax_w = ay_w = cy = sy = 0.0
            bad = 1
        if not self.buf:
            self.ts.append(t)
            self.buf.append((t, vx, vy, ax_w, ay_w, cy, sy, bad, 0.0, 0.0, 0.0, 0.0, bad, h))
        else:
            prev = self.buf[-1]
            dt = max(0.0, t - prev[0])
            self.ts.append(t)
            self.buf.append((
                t, vx, vy, ax_w, ay_w, cy, sy, bad,
                prev[8] + 0.5 * (prev[3] + ax_w) * dt,
                prev[9] + 0.5 * (prev[4] + ay_w) * dt,
                prev[10] + 0.5 * (prev[5] + cy) * dt,
                prev[11] + 0.5 * (prev[6] + sy) * dt,
                prev[12] + bad, h,
            ))
            if len(self.buf) > self.maxlen:
                self.ts.pop(0)
                self.buf.pop(0)

    def ekf_tilt_dv(self, t0, t1, bx, by, min_span=0.28, use_bias=True):
        ts, buf = self.ts, self.buf
        if len(ts) < 2 or t1 <= t0:
            return None
        pad = min(0.08, max(0.02, 0.25 * (t1 - t0)))
        i0 = bisect.bisect_left(ts, t0 - pad)
        i1 = bisect.bisect_right(ts, t1 + pad) - 1
        if i1 - i0 + 1 < (3 if min_span >= 0.20 else 2):
            return None
        if (buf[i1][12] - (buf[i0 - 1][12] if i0 > 0 else 0)) > 0 or buf[i0][13] < 0.30 or buf[i1][13] < 0.30:
            return None
        t_start = max(t0, ts[i0])
        t_end = min(t1, ts[i1])
        span = t_end - t_start
        if span < min_span:
            return None

        def eval_at(t_q):
            j = bisect.bisect_right(ts, t_q, i0, i1 + 1) - 1
            if j < i0:
                j = i0
            if j >= i1 or ts[j] >= t_q:
                b = buf[j]
                return b[8], b[9], b[10], b[11], b[1], b[2]
            b0, b1 = buf[j], buf[j + 1]
            dt = b1[0] - b0[0]
            if dt <= 0.0:
                return b0[8], b0[9], b0[10], b0[11], b0[1], b0[2]
            ds = t_q - b0[0]
            f = ds / dt
            ax_q = b0[3] + f * (b1[3] - b0[3])
            ay_q = b0[4] + f * (b1[4] - b0[4])
            cy_q = b0[5] + f * (b1[5] - b0[5])
            sy_q = b0[6] + f * (b1[6] - b0[6])
            return (b0[8] + 0.5 * (b0[3] + ax_q) * ds, b0[9] + 0.5 * (b0[4] + ay_q) * ds,
                    b0[10] + 0.5 * (b0[5] + cy_q) * ds, b0[11] + 0.5 * (b0[6] + sy_q) * ds,
                    b0[1] + f * (b1[1] - b0[1]), b0[2] + f * (b1[2] - b0[2]))

        iax0, iay0, icy0, isy0, vx0, vy0 = eval_at(t_start)
        iax1, iay1, icy1, isy1, vx1, vy1 = eval_at(t_end)
        dvx, dvy = iax1 - iax0, iay1 - iay0
        if use_bias and (bx != 0.0 or by != 0.0):
            dcy, dsy = icy1 - icy0, isy1 - isy0
            dvx += -bx * dcy + by * dsy
            dvy += -bx * dsy - by * dcy
        return (dvx, dvy, vx1 - vx0, vy1 - vy0, 0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1), span)


class FastPositionSupervisor(ps.PositionSupervisor):
    """Prototype PositionSupervisor with O(1) prefix-sum ekf_tilt_dv + bisect ekf_at/gyro_yaw_at."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pt = PrefixTiltTracker(maxlen=self.ekf_buf.maxlen or 400)
        self._ekf_ts = []

    def _on_clock_jump_back(self, new_t=None):
        super()._on_clock_jump_back(new_t=new_t)
        self._pt.clear()
        self._ekf_ts.clear()

    def on_ekf_lpos(self, *args, **kwargs):
        prev_len = len(self.ekf_buf)
        prev_last_t = self.ekf_buf[-1][0] if prev_len else None
        super().on_ekf_lpos(*args, **kwargs)
        if self.ekf_buf and (len(self.ekf_buf) != prev_len or self.ekf_buf[-1][0] != prev_last_t):
            b = self.ekf_buf[-1]
            self._pt.append(b[0], b[4], b[5], b[7], b[8], b[9], b[10])
            self._ekf_ts.append(b[0])
            if len(self._ekf_ts) > self.ekf_buf.maxlen:
                self._ekf_ts.pop(0)

    def ekf_tilt_dv(self, t0, t1, min_span=0.28, use_bias=True):
        return self._pt.ekf_tilt_dv(float(t0), float(t1), self._tilt_bias_b[0], self._tilt_bias_b[1],
                                    min_span=min_span, use_bias=use_bias)

    def ekf_at(self, t):
        bl = self.ekf_buf
        ts = self._ekf_ts
        if not bl:
            return None
        if len(bl) == 1:
            return bl[0][1:] if abs(t - ts[0]) <= 0.35 else None
        if t <= ts[0] or t >= ts[-1]:
            return super().ekf_at(t)
        hi = bisect.bisect_right(ts, t)
        lo = hi - 1
        b0, b1 = bl[lo], bl[hi]
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        r = ps.wrap_pi(b0[7] + f * ps.wrap_pi(b1[7] - b0[7]))
        p = ps.wrap_pi(b0[8] + f * ps.wrap_pi(b1[8] - b0[8]))
        y = ps.wrap_pi(b0[9] + f * ps.wrap_pi(b1[9] - b0[9]))
        return (b0[1] + f * (b1[1] - b0[1]), b0[2] + f * (b1[2] - b0[2]), b0[3] + f * (b1[3] - b0[3]),
                b0[4] + f * (b1[4] - b0[4]), b0[5] + f * (b1[5] - b0[5]), b0[6] + f * (b1[6] - b0[6]),
                r, p, y, b0[10] + f * (b1[10] - b0[10]))


def _fast_median_int(vals):
    n = len(vals)
    if n == 0:
        return 0
    if n == 1:
        return vals[0]
    if n == 2:
        return (vals[0] + vals[1]) // 2
    vals.sort()
    m = n >> 1
    return vals[m] if (n & 1) else ((vals[m - 1] + vals[m]) // 2)


def belly_vel_fast(self, now):
    """Scalar pure-Python BellyVel.velocity() fast path (eliminates numpy array creation on 3-4 frames)."""
    if not math.isfinite(now) or not self.frames:
        return None
    if self.disagree_t > now:
        self.disagree_t = -1e9
    if self._last_ok is not None and now < self._last_ok[0]:
        self._last_ok = None
    if now < self._last_strong_ok_t:
        self._last_strong_ok_t = -1e9
        self._last_strong_frame = None
    newest = self.frames[-1][0]
    cut = newest - self.avg_s
    sel_n = g_n = 0
    sum_t = sum_vf = sum_vr = 0.0
    g_nins, sel_nins = [], []
    for f in reversed(self.frames):
        ft = f[0]
        if ft <= cut:
            break
        if ft <= newest + 1e-6:
            sel_n += 1
            sel_nins.append(f[3])
            if f[4]:
                g_n += 1
                sum_t += ft
                sum_vf += f[1]
                sum_vr += f[2]
                g_nins.append(f[3])
    good = (g_n / float(sel_n)) if sel_n else 0.0
    nin_med = _fast_median_int(g_nins) if g_n else _fast_median_int(sel_nins)
    e_now = self.ekf[-1] if self.ekf else None
    yaw_active = False
    if self.tilt <= self.yaw_tilt_max and self.tilt <= self.tilt_max:
        sz = 0.0
        c = 0
        lo_g, hi_g = now - 0.155, now + 0.005
        for (gn, _gx, _gy, gz) in reversed(self.gyro):
            if gn < lo_g:
                break
            if gn <= hi_g:
                sz += gz
                c += 1
        if c == 0:
            lo_g = now - 0.305
            for (gn, _gx, _gy, gz) in reversed(self.gyro):
                if gn < lo_g:
                    break
                if gn <= hi_g:
                    sz += gz
                    c += 1
        if c > 0 and math.isfinite(sz / c):
            yaw_active = (self.yaw_wz_min <= abs(sz / c) <= self.yaw_wz_max)
    rng_ok = (self.R is not None and e_now is not None and e_now[3] and abs(now - e_now[0]) <= 0.5)
    h_ok = (rng_ok and math.isfinite(e_now[2]) and self.h_min <= e_now[2] + self.cam_above_rng <= self.h_max)
    soft_yaw = (yaw_active and g_n >= 2 and good >= self.yaw_min_good
                and self.yaw_min_nin <= nin_med < self.min_nin and self._has_recent_strong_lock(now))
    if (not sel_n or not math.isfinite(newest) or now - newest > 0.25 + self.lat_s or newest - now > 0.5
            or not rng_ok or not h_ok or self.tilt > self.tilt_max
            or ((g_n < 2 or good < self.min_good or nin_med < self.min_nin) and not soft_yaw)):
        return None
    inv_g = 1.0 / g_n
    e_mid = self._ekf_at(sum_t * inv_g)
    ef, er, vz = float(e_now[1][0]), float(e_now[1][1]), float(e_now[1][2])
    vf = sum_vf * inv_g + ((ef - float(e_mid[1][0])) if e_mid is not None else 0.0)
    vr = sum_vr * inv_g + ((er - float(e_mid[1][1])) if e_mid is not None else 0.0)
    if not (math.isfinite(vf) and math.isfinite(vr) and math.isfinite(ef) and math.isfinite(er) and math.isfinite(vz)):
        return None
    sd = self.std0 + 0.1 * math.hypot(vf, vr)
    if soft_yaw:
        sd *= 1.6
    elif nin_med < 35:
        sd *= 1.25
    gate = self.ground_gate if self.ground else min(self.gate, 2.5 * sd)
    diff = math.hypot(vf - ef, vr - er)
    held = now - self.disagree_t < 1.0
    if diff > gate or (held and diff > 0.7 * gate):
        if diff > gate:
            self.disagree_t = now
        return None
    return ([vf, vr, vz], [sd * sd, sd * sd, 100.0]) if self.enabled else None


class ObstacleFilterFast(obx_mod.ObstacleFilter):
    """Single-pass 72-bin Python filter avoiding 15 transient numpy array allocations per 20 Hz tick."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mem_l = [float(obx_mod.UNKNOWN)] * obx_mod.NB
        self.ts_l = [-1e9] * obx_mod.NB

    def update_fast(self, obs_u16, yaw_rad, t):
        yaw_ok = yaw_rad is not None and math.isfinite(yaw_rad)
        m, ts = self.mem_l, self.ts_l
        if self.last_yaw is not None and yaw_ok:
            yaw_f = float(yaw_rad)
            dyaw = math.degrees(math.atan2(math.sin(yaw_f - self.last_yaw), math.cos(yaw_f - self.last_yaw)))
            self.yaw_accum_deg += dyaw
            shift = int(round(self.yaw_accum_deg / obx_mod.INC))
            if shift != 0:
                s = shift % obx_mod.NB
                m = m[s:] + m[:s]
                ts = ts[s:] + ts[:s]
                self.mem_l, self.ts_l = m, ts
                self.yaw_accum_deg -= shift * obx_mod.INC
        if yaw_ok:
            self.last_yaw = float(yaw_rad)
        t_val = float(t)
        if self.last_t is not None and t_val < self.last_t:
            if t_val < self.last_t - 0.5:
                for i in range(obx_mod.NB):
                    ts[i] = t_val
            else:
                d_b = t_val - self.last_t
                for i in range(obx_mod.NB):
                    nt = ts[i] + d_b
                    ts[i] = nt if nt < t_val else t_val
            dt = 0.0
        else:
            dt = max(0.0, min(t_val - self.last_t, 0.5)) if self.last_t is not None else 0.0
        self.last_t = t_val
        max_cm, max_p1 = self.max_cm, int(self.max_cm + 1.0)
        alpha, oma = self.alpha, 1.0 - self.alpha
        hold_s, snap_cm, step_rel = self.hold_s, self.snap_cm, self.release_cms * dt
        unk, unk_thr, unk_i = float(obx_mod.UNKNOWN), float(obx_mod.UNKNOWN) - 0.5, obx_mod.UNKNOWN
        out = [unk_i] * obx_mod.NB
        obs_l = obs_u16.tolist() if hasattr(obs_u16, "tolist") else obs_u16
        for i in range(obx_mod.NB):
            ov = float(obs_l[i])
            mv = m[i]
            if not math.isfinite(ov) or ov < 0.0 or ov >= unk_thr:
                if mv > max_cm:
                    mv = unk
                    m[i] = unk
                elif (t_val - ts[i]) >= hold_s:
                    nxt = mv + step_rel
                    mv = unk if nxt > max_cm else nxt
                    m[i] = mv
            else:
                if mv >= unk_thr or (mv > max_cm and ov <= max_cm) or ov < (mv - snap_cm):
                    mv = ov
                    m[i] = mv
                    ts[i] = t_val
                elif ov <= max_cm and abs(ov - mv) <= snap_cm:
                    mv = alpha * ov + oma * mv
                    m[i] = mv
                    ts[i] = t_val
                elif (t_val - ts[i]) >= hold_s:
                    nxt = mv + step_rel
                    mv = ov if ov < nxt else nxt
                    m[i] = mv
            if mv < unk_thr:
                rv = int(round(mv))
                out[i] = 0 if rv < 0 else (max_p1 if rv > max_p1 else rv)
        return out


_LB_CACHE = {}


def lidar_bins_fast(ranges, a0, da, roll, pitch, hagl, yaw_off=0.0, mount_z=0.07,
                    rmin=0.15, rmax=8.0, floor_margin=0.15, kth=2):
    """Cached trig + bin LUT version of obstacle_px4.lidar_bins() (0 cm diff)."""
    r = np.asarray(ranges, np.float64)
    n = r.size
    if n == 0:
        return np.full(obx_mod.NB, obx_mod.UNKNOWN, np.int64)
    key = (n, a0, da, yaw_off)
    cached = _LB_CACHE.get(key)
    if cached is None:
        a = a0 + da * np.arange(n, dtype=np.float64) + yaw_off
        ca, sa = np.cos(a), np.sin(a)
        b = np.floor(((-np.degrees(a)) % 360.0) / obx_mod.INC + 0.5).astype(np.int32) % obx_mod.NB
        cached = (ca, sa, b)
        _LB_CACHE[key] = cached
    ca, sa, b = cached
    fin = np.isfinite(r)
    echo = fin & (r > rmin) & (r < rmax)
    clear_ray = (r == 0.0) | (fin & (r >= rmax)) | np.isposinf(r)
    out = np.full(obx_mod.NB, obx_mod.UNKNOWN, np.int64)
    if clear_ray.any():
        out[np.bincount(b[clear_ray], minlength=obx_mod.NB) > 0] = int(rmax * 100) + 1
    if echo.any():
        re, cae, sae, be = r[echo], ca[echo], sa[echo], b[echo]
        xe, ye = re * cae, re * sae
        z = -math.sin(pitch) * xe + math.cos(pitch) * math.sin(roll) * ye
        keep = (z + hagl + mount_z) > floor_margin
        if keep.any():
            bk, rk = be[keep], np.hypot(xe[keep], ye[keep])
            order = np.lexsort((rk, bk))
            bs, rs = bk[order], rk[order]
            cnt = np.bincount(bs, minlength=obx_mod.NB)
            start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
            ok = cnt > 0
            idx = start[ok] + np.minimum(max(0, int(kth) - 1), cnt[ok] - 1)
            out[ok] = np.clip(rs[idx] * 100, 0, rmax * 100).astype(np.int64)
    return out


def run_mission1_cpu_bench():
    """Mission 1: Real Nano CSV baseline + laptop profiling + exact speedup/accuracy verification."""
    out = {"nano_csv": {}, "benchmarks": {}}
    # 1a. Real Jetson Nano icp_ms from log26 & log27
    for name, rel in [
        ("log26", "data_bench/fclog/fc_20261216_6/pos_lidar_20261216_113554.csv"),
        ("log27", "data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv"),
    ]:
        by_s = {0: [], 1: [], 2: [], "all": []}
        with open(_p(rel)) as f:
            for r in csv.DictReader(f):
                ms = float(r["icp_ms"])
                ds = int(r["did_search"])
                by_s["all"].append(ms)
                if ds in by_s:
                    by_s[ds].append(ms)
        out["nano_csv"][name] = {str(k): _stats_ms(v) for k, v in by_s.items()}

    # 1b. Load log140 real 360-pt scans + map140_first20
    m140 = sl.GridMap.load(_p("data_bench/yaw_study/map140_first20.npz"))
    with np.load(_p("data_bench/yaw_study/run140e.npz")) as z140:
        scans140 = np.array(z140["scans"])
        a0_140, da_140 = float(z140["angle_min"]), float(z140["angle_inc"])
        ekf140 = np.array(z140["ekf"])
        scan_t140 = np.array(z140["scan_t"])
    r_e, p_e, y_e = sl.quat_to_rpy(ekf140[:, 4:8])
    L140, P140 = [], []
    for idx in range(0, min(len(scan_t140), 2000), 10):
        ie = int(np.clip(np.searchsorted(ekf140[:, 0], scan_t140[idx]), 0, len(ekf140) - 1))
        L, _ = sl.level_scan(scans140[idx], a0_140, da_140, float(r_e[ie]), float(p_e[ie]), (0, 0, 0),
                             rmin=0.35, rmax=11.5, height=max(0.5, float(ekf140[ie, 3])))
        if len(L) >= 40:
            L140.append(L)
            P140.append(np.array([float(ekf140[ie, 1]) + 0.05, float(ekf140[ie, 2]) - 0.04,
                                  sl.wrap(float(y_e[ie]) + math.radians(2.0))]))

    # Benchmark scan_loc.icp()
    icp_cache = build_icp_cache(m140)
    t0_icp, t1_icp = [], []
    max_dxy_mm = max_dyaw_deg = 0.0
    rank_mm = 0
    for L, pr in zip(L140[:100], P140[:100]):
        ta = time.perf_counter()
        r0 = sl.icp(m140, L, pr)
        t0_icp.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        r1 = icp_fast(m140, L, pr, icp_cache)
        t1_icp.append((time.perf_counter() - ta) * 1e3)
        if (r0 is None) != (r1 is None):
            rank_mm += 1
        elif r0 is not None:
            max_dxy_mm = max(max_dxy_mm, math.hypot(r0["pose"][0] - r1["pose"][0], r0["pose"][1] - r1["pose"][1]) * 1e3)
            max_dyaw_deg = max(max_dyaw_deg, math.degrees(abs(sl.wrap(r0["pose"][2] - r1["pose"][2]))))
            if r0["rank"] != r1["rank"]:
                rank_mm += 1
    out["benchmarks"]["scan_loc.icp"] = {
        "rate_hz": 6.0, "orig": _stats_ms(t0_icp), "fast": _stats_ms(t1_icp),
        "speedup": round(float(np.median(t0_icp) / np.median(t1_icp)), 2),
        "max_dxy_mm": round(max_dxy_mm, 4), "max_dyaw_deg": round(max_dyaw_deg, 5), "rank_mm": rank_mm,
        "nano_core_pct_orig": round(float(np.median(t0_icp)) * NANO_FACTOR * 6.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t1_icp)) * NANO_FACTOR * 6.0 / 10.0, 2),
    }

    # Benchmark scan_loc.search() (narrow, wide, init)
    lut15 = build_search_lut(m140, 0.15, pad=86)
    lut25 = build_search_lut(m140, 0.25, pad=86)
    for label, xy, ydeg, n_run, rate_hz in [
        ("scan_loc.search_narrow", 0.6, 6.0, 25, 2.5),
        ("scan_loc.search_wide", 1.5, 15.0, 15, 0.67),
        ("scan_loc.search_init", 2.0, 25.0, 10, 0.5),
    ]:
        t0_s, t1_s = [], []
        sdxy = sdyaw = 0.0
        for L, pr in zip(L140[:n_run], P140[:n_run]):
            ta = time.perf_counter()
            p0, _ = sl.search(m140, L, pr, xy=xy, yaw_deg=ydeg)
            t0_s.append((time.perf_counter() - ta) * 1e3)
            ta = time.perf_counter()
            p1, _ = search_fast(m140, L, pr, xy=xy, yaw_deg=ydeg, lut15=lut15, lut25=lut25)
            t1_s.append((time.perf_counter() - ta) * 1e3)
            f0 = icp_fast(m140, L, p0, icp_cache)
            f1 = icp_fast(m140, L, p1, icp_cache)
            if f0 and f1:
                sdxy = max(sdxy, math.hypot(f0["pose"][0] - f1["pose"][0], f0["pose"][1] - f1["pose"][1]) * 1e3)
                sdyaw = max(sdyaw, math.degrees(abs(sl.wrap(f0["pose"][2] - f1["pose"][2]))))
        out["benchmarks"][label] = {
            "rate_hz": rate_hz, "orig": _stats_ms(t0_s), "fast": _stats_ms(t1_s),
            "speedup": round(float(np.median(t0_s) / np.median(t1_s)), 2),
            "max_dxy_mm": round(sdxy, 4), "max_dyaw_deg": round(sdyaw, 5),
            "nano_core_pct_orig": round(float(np.median(t0_s)) * NANO_FACTOR * rate_hz / 10.0, 2),
            "nano_core_pct_fast": round(float(np.median(t1_s)) * NANO_FACTOR * rate_hz / 10.0, 2),
        }

    # Benchmark GridMap.build() + _thick_wall_tables() (log140 map points)
    pts140 = np.concatenate([L @ sl.rot2(pr[2]).T + pr[:2] for L, pr in zip(L140[:100], P140[:100])], 0)
    t_gb0, t_gb1, t_tw0, t_tw1 = [], [], [], []
    for _ in range(3):
        ta = time.perf_counter()
        g0 = sl.GridMap.build(pts140, res=0.05, min_hits=2)
        t_gb0.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        g1 = grid_build_fast(pts140, res=0.05, min_hits=2)
        t_gb1.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        tw0 = sl._thick_wall_tables(g0)
        t_tw0.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        tw1 = thick_wall_fast(g1)
        t_tw1.append((time.perf_counter() - ta) * 1e3)
    out["benchmarks"]["GridMap.build"] = {
        "rate_hz": 0.125, "orig": _stats_ms(t_gb0), "fast": _stats_ms(t_gb1),
        "speedup": round(float(np.median(t_gb0) / np.median(t_gb1)), 2),
        "occ_diff": int((g0.occ != g1.occ).sum()), "grid_shape": [int(g0.ny), int(g0.nx)],
        "nano_core_pct_orig": round(float(np.median(t_gb0)) * NANO_FACTOR * 0.125 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_gb1)) * NANO_FACTOR * 0.125 / 10.0, 2),
    }
    out["benchmarks"]["_thick_wall_tables"] = {
        "rate_hz": 0.125, "orig": _stats_ms(t_tw0), "fast": _stats_ms(t_tw1),
        "speedup": round(float(np.median(t_tw0) / np.median(t_tw1)), 2),
        "wall_lin_diff": int((tw0[1] != tw1[1]).sum()),
        "nano_core_pct_orig": round(float(np.median(t_tw0)) * NANO_FACTOR * 0.125 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_tw1)) * NANO_FACTOR * 0.125 / 10.0, 2),
    }

    # Benchmark AutoMap.match() (_worker_match_candidates on 3 real saved maps: 2 miss + 1 hit)
    L_p, P_p = [], []
    for idx in (50, 56, 62, 68):
        ie = int(np.clip(np.searchsorted(ekf140[:, 0], scan_t140[idx]), 0, len(ekf140) - 1))
        L, _ = sl.level_scan(scans140[idx], a0_140, da_140, float(r_e[ie]), float(p_e[ie]), (0, 0, 0),
                             rmin=0.35, rmax=11.5, height=max(0.5, float(ekf140[ie, 3])))
        L_p.append(L)
        P_p.append((float(ekf140[ie, 1]), float(ekf140[ie, 2]), float(y_e[ie])))
    maps3 = [
        _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
        _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
        _p("data_bench/yaw_study/map140_first20.npz"),
    ]
    t_am0, t_am1 = [], []
    for _ in range(2):
        ta = time.perf_counter()
        res0 = ps._worker_match_candidates(maps3, L_p, P_p)
        t_am0.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        res1 = match_candidates_fast(maps3, L_p, P_p)
        t_am1.append((time.perf_counter() - ta) * 1e3)
    am_dxy = math.hypot(res0["pose0"][0] - res1["pose0"][0], res0["pose0"][1] - res1["pose0"][1]) * 1e3
    am_dyaw = math.degrees(abs(sl.wrap(res0["pose0"][2] - res1["pose0"][2])))
    out["benchmarks"]["AutoMap.match_3maps"] = {
        "rate_hz": 0.1, "orig": _stats_ms(t_am0), "fast": _stats_ms(t_am1),
        "speedup": round(float(np.median(t_am0) / np.median(t_am1)), 2),
        "max_dxy_mm": round(am_dxy, 4), "max_dyaw_deg": round(am_dyaw, 5),
        "score_orig": res0.get("match_score"), "score_fast": res1.get("match_score"),
        "nano_s_orig": round(float(np.median(t_am0)) * NANO_FACTOR * 1e-3, 2),
        "nano_s_fast": round(float(np.median(t_am1)) * NANO_FACTOR * 1e-3, 2),
    }

    # Benchmark PositionSupervisor (step, on_vio_pose, ekf_tilt_dv), BellyVel.velocity, ObstacleFilter.update on log26 & log27
    D27 = _load_ulog_min("data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg",
                         ["vehicle_local_position", "vehicle_attitude", "vehicle_angular_velocity", "obstacle_distance"])
    lp = D27[("vehicle_local_position", 0)]
    att = D27[("vehicle_attitude", 0)]
    av = D27[("vehicle_angular_velocity", 0)]
    obs = D27[("obstacle_distance", 0)]
    t_lp, t_att, t_av, t_obs = lp["timestamp"] * 1e-6, att["timestamp"] * 1e-6, av["timestamp"] * 1e-6, obs["timestamp"] * 1e-6

    sup0 = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
    sup1 = FastPositionSupervisor(allow_lidar=True, allow_vio=True)
    t_vio0, t_vio1, t_tdv0, t_tdv1, t_stp0, t_stp1 = [], [], [], [], [], []
    tdv_diff = 0.0
    stp_diff = 0.0
    ia = 0
    for k in range(min(1800, len(t_lp))):
        tk = float(t_lp[k])
        while ia < len(t_att) and float(t_att[ia]) <= tk:
            q = (float(att["q[0]"][ia]), float(att["q[1]"][ia]), float(att["q[2]"][ia]), float(att["q[3]"][ia]))
            sup0.on_ekf_att(float(t_att[ia]), q)
            sup1.on_ekf_att(float(t_att[ia]), q)
            ia += 1
        args_lp = (tk, float(lp["x"][k]), float(lp["y"][k]), float(lp["z"][k]),
                   float(lp["vx"][k]), float(lp["vy"][k]), float(lp["vz"][k]))
        kw_lp = {"hagl": float(lp["dist_bottom"][k]), "hagl_valid": bool(lp["dist_bottom_valid"][k])}
        sup0.on_ekf_lpos(*args_lp, **kw_lp)
        sup1.on_ekf_lpos(*args_lp, **kw_lp)
        if k % 2 == 0 and sup0.ekf_yaw is not None:
            qv = ps.quat_from_rpy_wxyz(sup0.ekf_roll, sup0.ekf_pitch, sup0.ekf_yaw)
            pos_v = (float(lp["x"][k]), float(lp["y"][k]), float(lp["z"][k]))
            qxyzw = (qv[1], qv[2], qv[3], qv[0])
            ta = time.perf_counter()
            sup0.on_vio_pose(tk, pos_v, qxyzw, [0.01] * 36, tk, prealigned_ned=True)
            t_vio0.append((time.perf_counter() - ta) * 1e3)
            ta = time.perf_counter()
            sup1.on_vio_pose(tk, pos_v, qxyzw, [0.01] * 36, tk, prealigned_ned=True)
            t_vio1.append((time.perf_counter() - ta) * 1e3)
            if k > 200:
                ta = time.perf_counter()
                r0 = sup0.ekf_tilt_dv(tk - 1.0, tk)
                t_tdv0.append((time.perf_counter() - ta) * 1e3)
                ta = time.perf_counter()
                r1 = sup1.ekf_tilt_dv(tk - 1.0, tk)
                t_tdv1.append((time.perf_counter() - ta) * 1e3)
                if r0 and r1:
                    tdv_diff = max(tdv_diff, max(abs(a - b) for a, b in zip(r0, r1)))
            ta = time.perf_counter()
            o0 = sup0.step(tk, vel_aiding_ok=True)
            t_stp0.append((time.perf_counter() - ta) * 1e3)
            ta = time.perf_counter()
            o1 = sup1.step(tk, vel_aiding_ok=True)
            t_stp1.append((time.perf_counter() - ta) * 1e3)
            if o0 and o1:
                stp_diff = max(stp_diff, math.hypot(o0["pos"][0] - o1["pos"][0], o0["pos"][1] - o1["pos"][1]) * 1e3)
    out["benchmarks"]["PositionSupervisor.ekf_tilt_dv"] = {
        "rate_hz": 45.0, "orig": _stats_ms(t_tdv0), "fast": _stats_ms(t_tdv1),
        "speedup": round(float(np.median(t_tdv0) / np.median(t_tdv1)), 2),
        "max_diff": float(f"{tdv_diff:.2e}"),
        "nano_core_pct_orig": round(float(np.median(t_tdv0)) * NANO_FACTOR * 45.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_tdv1)) * NANO_FACTOR * 45.0 / 10.0, 2),
    }
    out["benchmarks"]["PositionSupervisor.on_vio_pose"] = {
        "rate_hz": 15.0, "orig": _stats_ms(t_vio0), "fast": _stats_ms(t_vio1),
        "speedup": round(float(np.median(t_vio0) / np.median(t_vio1)), 2),
        "nano_core_pct_orig": round(float(np.median(t_vio0)) * NANO_FACTOR * 15.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_vio1)) * NANO_FACTOR * 15.0 / 10.0, 2),
    }
    out["benchmarks"]["PositionSupervisor.step"] = {
        "rate_hz": 10.0, "orig": _stats_ms(t_stp0), "fast": _stats_ms(t_stp1),
        "speedup": round(float(np.median(t_stp0) / np.median(t_stp1)), 2),
        "max_dxy_mm": round(stp_diff, 5),
        "nano_core_pct_orig": round(float(np.median(t_stp0)) * NANO_FACTOR * 10.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_stp1)) * NANO_FACTOR * 10.0 / 10.0, 2),
    }

    # BellyVel.velocity()
    bvel = bv_mod.BellyVel(_p("real/jetson/belly_calib.json"))
    t_bv0, t_bv1 = [], []
    bv_diff = 0.0
    ia = ig = 0
    for k in range(min(1400, len(t_lp))):
        tk = float(t_lp[k])
        while ia < len(t_att) and float(t_att[ia]) <= tk:
            bvel.on_att(float(t_att[ia]), (float(att["q[0]"][ia]), float(att["q[1]"][ia]), float(att["q[2]"][ia]), float(att["q[3]"][ia])))
            ia += 1
        while ig < len(t_av) and float(t_av[ig]) <= tk:
            bvel.on_gyro(float(t_av[ig]), float(av["xyz[0]"][ig]), float(av["xyz[1]"][ig]), float(av["xyz[2]"][ig]))
            ig += 1
        bvel.on_lpos(tk, float(lp["vx"][k]), float(lp["vy"][k]), float(lp["vz"][k]),
                     float(lp["dist_bottom"][k]), bool(lp["dist_bottom_valid"][k]))
        if k % 2 == 0:
            bvel.on_frame({"t": tk, "dt": 0.0667, "dx": 0.002, "dy": -0.001, "nin": 65})
            if k > 200:
                ta = time.perf_counter()
                o0 = bvel.velocity(tk)
                t_bv0.append((time.perf_counter() - ta) * 1e3)
                ta = time.perf_counter()
                o1 = belly_vel_fast(bvel, tk)
                t_bv1.append((time.perf_counter() - ta) * 1e3)
                if o0 and o1:
                    bv_diff = max(bv_diff, max(abs(a - b) for a, b in zip(o0[0], o1[0])))
    out["benchmarks"]["BellyVel.velocity"] = {
        "rate_hz": 10.0, "orig": _stats_ms(t_bv0), "fast": _stats_ms(t_bv1),
        "speedup": round(float(np.median(t_bv0) / np.median(t_bv1)), 2),
        "max_diff_ms": float(f"{bv_diff:.2e}"),
        "nano_core_pct_orig": round(float(np.median(t_bv0)) * NANO_FACTOR * 10.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_bv1)) * NANO_FACTOR * 10.0 / 10.0, 2),
    }

    # ObstacleFilter.update() & obstacle_px4.lidar_bins()
    of0 = obx_mod.ObstacleFilter()
    of1 = ObstacleFilterFast()
    bins_all = np.column_stack([obs["distances[%d]" % b] for b in range(72)]).astype(np.uint16)
    t_of0, t_of1 = [], []
    of_diff = 0
    ia = 0
    for k in range(min(1200, len(t_obs))):
        tk = float(t_obs[k])
        while ia + 1 < len(t_att) and float(t_att[ia + 1]) <= tk:
            ia += 1
        _, _, yaw = ps.rpy_from_q_wxyz(float(att["q[0]"][ia]), float(att["q[1]"][ia]), float(att["q[2]"][ia]), float(att["q[3]"][ia]))
        ta = time.perf_counter()
        r0 = of0.update(bins_all[k], yaw, tk)
        t_of0.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        r1 = of1.update_fast(bins_all[k], yaw, tk)
        t_of1.append((time.perf_counter() - ta) * 1e3)
        of_diff = max(of_diff, int(np.max(np.abs(r0.astype(np.int32) - np.asarray(r1, dtype=np.int32)))))
    out["benchmarks"]["ObstacleFilter.update"] = {
        "rate_hz": 20.0, "orig": _stats_ms(t_of0), "fast": _stats_ms(t_of1),
        "speedup": round(float(np.median(t_of0) / np.median(t_of1)), 2),
        "max_cm_diff": of_diff,
        "nano_core_pct_orig": round(float(np.median(t_of0)) * NANO_FACTOR * 20.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_of1)) * NANO_FACTOR * 20.0 / 10.0, 2),
    }

    t_lb0, t_lb1 = [], []
    lb_diff = 0
    for k in range(250):
        ta = time.perf_counter()
        o0 = obx_mod.lidar_bins(scans140[k], a0_140, da_140, 0.05, -0.04, 1.0, kth=3, rmin=0.32)
        t_lb0.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter()
        o1 = lidar_bins_fast(scans140[k], a0_140, da_140, 0.05, -0.04, 1.0, kth=3, rmin=0.32)
        t_lb1.append((time.perf_counter() - ta) * 1e3)
        lb_diff = max(lb_diff, int(np.max(np.abs(o0 - o1))))
    out["benchmarks"]["obstacle_px4.lidar_bins"] = {
        "rate_hz": 6.0, "orig": _stats_ms(t_lb0), "fast": _stats_ms(t_lb1),
        "speedup": round(float(np.median(t_lb0) / np.median(t_lb1)), 2),
        "max_cm_diff": lb_diff,
        "nano_core_pct_orig": round(float(np.median(t_lb0)) * NANO_FACTOR * 6.0 / 10.0, 2),
        "nano_core_pct_fast": round(float(np.median(t_lb1)) * NANO_FACTOR * 6.0 / 10.0, 2),
    }
    del D27, scans140
    gc.collect()
    return out


# =============================================================================
# SECTION 2: log27 -8 m UNMAPPED EXCURSION & AUTOMAP FRONTIER REACH R&D
# =============================================================================


def run_mission2_log27_automap():
    """Mission 2: Exact gate forensic audit + closed-loop frontier reach sim + bystander safety check."""
    csv_off = 1797425050.4779
    D27 = _load_ulog_min("data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg",
                         ["vehicle_local_position", "vehicle_attitude", "obstacle_distance", "vehicle_land_detected"])
    lp, att, obs, lnd = (D27[("vehicle_local_position", 0)], D27[("vehicle_attitude", 0)],
                         D27[("obstacle_distance", 0)], D27[("vehicle_land_detected", 0)])
    t_lp, t_att, t_obs = lp["timestamp"] * 1e-6, att["timestamp"] * 1e-6, obs["timestamp"] * 1e-6
    air_t0 = float(lnd["timestamp"][np.nonzero(~lnd["landed"].astype(bool))[0][0]] * 1e-6)
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    yaw_att = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    roll_att = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    pitch_att = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))

    with open(_p("data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv")) as f:
        lrows = list(csv.DictReader(f))
    with open(_p("data_bench/fclog/fc_20261216_7/pos_supervisor_20261216_124456.csv")) as f:
        srows = list(csv.DictReader(f))
    with open(_p("data_bench/fclog/fc_20261216_7/belly_vel_20261216_124456.csv")) as f:
        brows = list(csv.DictReader(f))

    m27_orig = sl.GridMap.load(_p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"))
    m_tx = float(np.nanmedian([float(r["map_tx"]) for r in lrows if math.isfinite(float(r["map_tx"]))]))
    m_ty = float(np.nanmedian([float(r["map_ty"]) for r in lrows if math.isfinite(float(r["map_ty"]))]))
    m_dy = float(np.nanmedian([float(r["map_dyaw"]) for r in lrows if math.isfinite(float(r["map_dyaw"]))]))
    s_ts = np.array([float(r["t"]) - csv_off for r in srows])
    s_vq = np.array([int(r["vio_q"]) for r in srows])
    b_ts = np.array([float(r["t"]) - csv_off for r in brows])
    b_ok = np.array([int(r["sent"]) for r in brows])

    # 2a. Exact per-window AutoMap gate breakdown + bystander safety verification on real pos_lidar.csv
    err_hist = []
    last_anchor = None
    gate_stats = {}
    admit_counts = {m: {} for m in ("baseline", "strat_A", "strat_B")}
    for r in lrows:
        at = float(r["t_scan"]) - csv_off - air_t0
        tk = float(r["t_scan"]) - csv_off
        il = int(np.clip(np.searchsorted(t_lp, tk), 0, len(t_lp) - 1))
        ia = int(np.clip(np.searchsorted(t_att, tk), 0, len(t_att) - 1))
        is_ = int(np.clip(np.searchsorted(s_ts, tk), 0, len(s_ts) - 1))
        ib_ = int(np.clip(np.searchsorted(b_ts, tk), 0, len(b_ts) - 1))
        spd = math.hypot(float(lp["vx"][il]), float(lp["vy"][il]))
        tilt = math.degrees(math.hypot(float(roll_att[ia]), float(pitch_att[ia])))
        vq, bv_ok = int(s_vq[is_]), bool(b_ok[ib_])
        st, rk, inl, nr = r["status"], int(r["rank"]), float(r["inl"]), int(r["n_raw"])
        l0 = float(r["lxy0"])
        mx, my, myaw = float(r["mx"]), float(r["my"]), float(r["myaw"])
        pex, pey, peyaw = float(r["prior_ekf_x"]), float(r["prior_ekf_y"]), float(r["prior_ekf_yaw"])
        mtx, mty, mdy = float(r["map_tx"]), float(r["map_ty"]), float(r["map_dyaw"])
        ex, ey, eyaw = float(lp["x"][il]), float(lp["y"][il]), float(yaw_att[ia])
        rx, ry = ps.rot2_xy(-mdy, ex - mtx, ey - mty)
        rmx, rmy, rmyaw = rx, -ry, ps.wrap_pi(-(eyaw - mdy))

        if 30.2 <= at <= 35.5:
            win = "BYST1_30.2_35.5"
        elif 206.0 <= at <= 214.0:
            win = "BYST2_206_214"
        elif 110.0 <= at <= 135.0:
            win = "FRONTIER_110_135"
        elif 135.0 < at < 206.0:
            win = "EXCURSION_135_206"
        elif 215.0 <= at <= 240.0:
            win = "HOME_215_240"
        else:
            win = "TAKEOFF_MID"

        gs = gate_stats.setdefault(win, {"n": 0, "status": 0, "rank": 0, "nr<24": 0, "inl<0.55": 0,
                                         "lxy0<12": 0, "dxy_raw>0.30": 0, "dxy_prior>0.20": 0})
        gs["n"] += 1
        if st not in ("ok", "hover"):
            gs["status"] += 1
        if rk != 3:
            gs["rank"] += 1
        if nr < 24:
            gs["nr<24"] += 1
        if not math.isfinite(inl) or inl < 0.55:
            gs["inl<0.55"] += 1
        if not math.isfinite(l0) or l0 < 12.0:
            gs["lxy0<12"] += 1
        if math.isfinite(mx) and math.isfinite(pex):
            if math.hypot(mx - pex, my - pey) > 0.20:
                gs["dxy_prior>0.20"] += 1
            if math.hypot(mx - rmx, my - rmy) > 0.30:
                gs["dxy_raw>0.30"] += 1

        b_admit = a_admit = b2_admit = False
        if st in ("ok", "hover") and rk == 3 and math.isfinite(mx) and math.isfinite(rmx):
            ex_e, ey_e = mx - rmx, my - rmy
            dxy_p = math.hypot(mx - pex, my - pey)
            da_p = abs(ps.wrap_pi(myaw - peyaw))
            dxy_r = math.hypot(ex_e, ey_e)
            da_r = abs(ps.wrap_pi(myaw - rmyaw))
            err_hist.append((at, ex_e, ey_e))
            while err_hist and at - err_hist[0][0] > 3.5:
                err_hist.pop(0)
            old_s = next((h for h in err_hist if 0.8 <= (at - h[0]) <= 3.0), None)
            slide_growing = False
            if old_s is not None:
                e_n, e_o = math.hypot(ex_e, ey_e), math.hypot(old_s[1], old_s[2])
                if (e_n - e_o) > 0.12 and math.hypot(ex_e - old_s[1], ey_e - old_s[2]) > 0.18:
                    slide_growing = True
            b_admit = (inl >= 0.55 and nr >= 24 and math.isfinite(l0) and l0 >= 12.0
                       and spd <= 0.8 and tilt <= 10.0 and dxy_p <= 0.20 and da_p <= math.radians(5.0)
                       and dxy_r <= 0.30 and da_r <= math.radians(6.0))
            stable = (dxy_r <= 0.30 and da_r <= math.radians(6.0) and not slide_growing)
            if not stable and inl >= 0.65 and math.isfinite(l0) and l0 >= 12.0 and dxy_p <= 0.12 and da_r <= math.radians(6.0):
                old = next((h for h in err_hist if 1.2 <= (at - h[0]) <= 3.0), None)
                if old is not None:
                    e_n, e_o = math.hypot(ex_e, ey_e), math.hypot(old[1], old[2])
                    if (e_n - e_o) <= 0.05 and math.hypot(ex_e - old[1], ey_e - old[2]) <= 0.22:
                        stable = True
            a_admit = (inl >= 0.50 and nr >= 16 and math.isfinite(l0) and l0 >= 9.0
                       and spd <= 0.8 and tilt <= 10.0 and dxy_p <= 0.20 and da_p <= math.radians(5.0) and stable)
            if a_admit and inl >= 0.65 and l0 >= 12.0 and not slide_growing:
                last_anchor = (at, (mx, my, myaw), (rmx, rmy, rmyaw))
            b2_admit = a_admit
        elif rk == 0 and last_anchor is not None and nr >= 14 and vq >= 90 and bv_ok and spd <= 0.55 and tilt <= 6.0:
            a_t, _a_pm, a_re = last_anchor
            if 0.0 < (at - a_t) <= 25.0 and math.hypot(rmx - a_re[0], rmy - a_re[1]) <= 5.5:
                b2_admit = True
        admit_counts["baseline"][win] = admit_counts["baseline"].get(win, 0) + int(b_admit)
        admit_counts["strat_A"][win] = admit_counts["strat_A"].get(win, 0) + int(a_admit)
        admit_counts["strat_B"][win] = admit_counts["strat_B"].get(win, 0) + int(b2_admit)

    # 2b. Closed-loop frontier reach simulation from m27_orig (x_min = -5.64 m) using reconstructed hall walls
    ok_l = [(float(r["t_scan"]) - csv_off - air_t0, float(r["mx"]), float(r["my"]), float(r["myaw"]))
            for r in lrows if 113 <= (float(r["t_scan"]) - csv_off - air_t0) <= 127.0
            and r["status"] == "ok" and math.isfinite(float(r["mx"]))]
    ok_t = np.array([x[0] for x in ok_l])
    ok_x = np.array([x[1] for x in ok_l])
    ok_y = np.array([x[2] for x in ok_l])
    ok_yaw = np.unwrap([x[3] for x in ok_l])
    t_anch = ok_t[-1]
    il_a = int(np.clip(np.searchsorted(t_lp, t_anch + air_t0), 0, len(t_lp) - 1))
    ia_a = int(np.clip(np.searchsorted(t_att, t_anch + air_t0), 0, len(t_att) - 1))
    rx_a, ry_a = ps.rot2_xy(-m_dy, float(lp["x"][il_a]) - m_tx, float(lp["y"][il_a]) - m_ty)
    rpose_a = np.array([rx_a, -ry_a, ps.wrap_pi(-(float(yaw_att[ia_a]) - m_dy))])
    tpose_a = np.array([ok_x[-1], ok_y[-1], sl.wrap(ok_yaw[-1])])
    off_after = np.array([tpose_a[0] - rpose_a[0], tpose_a[1] - rpose_a[1], sl.wrap(tpose_a[2] - rpose_a[2])])

    obs_frames = []
    all_W_hall = [ps._extract_grid_occ_points(m27_orig)]
    for k in range(0, len(t_obs), 2):
        tk = float(t_obs[k])
        at = tk - air_t0
        if at < 114.0 or at > 205.0:
            continue
        il = int(np.clip(np.searchsorted(t_lp, tk), 0, len(t_lp) - 1))
        ia = int(np.clip(np.searchsorted(t_att, tk), 0, len(t_att) - 1))
        is_ = int(np.clip(np.searchsorted(s_ts, tk), 0, len(s_ts) - 1))
        ib_ = int(np.clip(np.searchsorted(b_ts, tk), 0, len(b_ts) - 1))
        r = np.array([obs["distances[%d]" % b][k] for b in range(72)], float) * 0.01
        ok = (r > 0.35) & (r < 7.80)
        idx = np.nonzero(ok)[0]
        a_flu = -np.radians(idx * 5.0)
        L72 = np.stack([r[idx] * np.cos(a_flu), r[idx] * np.sin(a_flu)], 1) if len(idx) else np.zeros((0, 2))
        ex, ey, eyaw = float(lp["x"][il]), float(lp["y"][il]), float(yaw_att[ia])
        rx, ry = ps.rot2_xy(-m_dy, ex - m_tx, ey - m_ty)
        rpose = np.array([rx, -ry, ps.wrap_pi(-(eyaw - m_dy))])
        if at <= t_anch:
            tpose = np.array([float(np.interp(at, ok_t, ok_x)), float(np.interp(at, ok_t, ok_y)),
                              sl.wrap(float(np.interp(at, ok_t, ok_yaw)))])
        else:
            tpose = np.array([rpose[0] + off_after[0], rpose[1] + off_after[1], sl.wrap(rpose[2] + off_after[2])])
        spd = math.hypot(float(lp["vx"][il]), float(lp["vy"][il]))
        tilt = math.degrees(math.hypot(float(roll_att[ia]), float(pitch_att[ia])))
        obs_frames.append((at, rpose, tpose, spd, tilt, int(s_vq[is_]), bool(b_ok[ib_])))
        if len(L72) > 0:
            all_W_hall.append(L72 @ sl.rot2(tpose[2]).T + tpose[:2])

    g_hall = grid_build_fast(np.concatenate(all_W_hall, axis=0), res=0.05, min_hits=2)

    def _raycast(g_world, pose, n_rays=90, rmax=8.0, step=0.04):
        ang = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
        ca, sa = np.cos(ang + pose[2]), np.sin(ang + pose[2])
        rs = np.arange(0.35, rmax, step)
        px = pose[0] + rs[None, :] * ca[:, None]
        py = pose[1] + rs[None, :] * sa[:, None]
        ix = np.floor((px - g_world.origin[0]) / g_world.res).astype(np.int32)
        iy = np.floor((py - g_world.origin[1]) / g_world.res).astype(np.int32)
        inb = (ix >= 0) & (ix < g_world.nx) & (iy >= 0) & (iy < g_world.ny)
        hit = np.zeros_like(inb)
        hit[inb] = g_world.occ[iy[inb], ix[inb]]
        has = hit.any(axis=1)
        if not has.any():
            return np.zeros((0, 2))
        first = np.argmax(hit[has], axis=1)
        return np.stack([rs[first] * np.cos(ang[has]), rs[first] * np.sin(ang[has])], 1)

    scans_sim = [_raycast(g_hall, fr[2], n_rays=90) for fr in obs_frames]
    scans_sparse = [_raycast(g_hall, fr[2], n_rays=64) for fr in obs_frames]
    sim_res = {}
    for density_tag, s_list in [("std_90ray", scans_sim), ("sparse_64ray", scans_sparse)]:
        for mode_name in ("baseline", "slide_stable_r3", "bridge_vio_belly"):
            g = sl.GridMap(m27_orig.origin.copy(), m27_orig.res, m27_orig.occ.copy(), m27_orig.dist.copy(),
                           m27_orig.near.copy(), m27_orig.normal.copy(), m27_orig.linear.copy(), m27_orig.cellpt.copy())
            tw = thick_wall_fast(g)
            g._thick_tables = tw
            cache = build_icp_cache(g, thick_tables=tw)
            ext_pts, ext_novel, last_ext_t, n_ext = [], 0, 114.0, 0
            # Seed with the existing pre-frontier takeoff/room rank-3 anchor (valid at air_t=114 s in real log27)
            last_anchor = (obs_frames[0][0], obs_frames[0][2].copy(), obs_frames[0][1].copy())
            last_err = obs_frames[0][2] - obs_frames[0][1]
            last_err[2] = sl.wrap(last_err[2])
            err_hist_s = []
            locked_exc = total_exc = bridge_scans = r3_admits = 0
            max_pose_err_mm = 0.0
            for (at, rpose, tpose, spd, tilt, vq, bv_ok), L in zip(obs_frames, s_list):
                if len(L) < 12:
                    continue
                prior = np.array([rpose[0] + last_err[0], rpose[1] + last_err[1], sl.wrap(rpose[2] + last_err[2])])
                fix = icp_fast(g, L, prior, cache, min_pts=14 if mode_name != "baseline" else 16)
                is_exc = (135.0 <= at <= 200.0)
                if is_exc:
                    total_exc += 1
                min_pts_ok = 24 if mode_name == "baseline" else 16
                if fix is not None and fix["rank"] == 3 and fix["inl"] >= 0.50 and fix["n"] >= min_pts_ok:
                    p_map = fix["pose"]
                    if is_exc:
                        locked_exc += 1
                        max_pose_err_mm = max(max_pose_err_mm, math.hypot(p_map[0] - tpose[0], p_map[1] - tpose[1]) * 1e3)
                    e_vec = p_map - rpose
                    e_vec[2] = sl.wrap(e_vec[2])
                    last_err = e_vec
                    dxy_p = math.hypot(p_map[0] - prior[0], p_map[1] - prior[1])
                    dxy_r = math.hypot(e_vec[0], e_vec[1])
                    l0 = float(fix["lxy"][0])
                    err_hist_s.append((at, e_vec[0], e_vec[1]))
                    while err_hist_s and at - err_hist_s[0][0] > 3.5:
                        err_hist_s.pop(0)
                    if fix["inl"] >= 0.60 and l0 >= 10.0 and dxy_p <= 0.15:
                        last_anchor = (at, p_map.copy(), rpose.copy())
                    if mode_name == "baseline":
                        admit = (len(L) >= 24 and fix["inl"] >= 0.55 and l0 >= 12.0 and spd <= 0.8 and tilt <= 10.0
                                 and dxy_p <= 0.20 and dxy_r <= 0.30)
                    else:
                        stable = (dxy_r <= 0.30)
                        if not stable and fix["inl"] >= 0.65 and l0 >= 12.0 and dxy_p <= 0.12:
                            old = next((h for h in err_hist_s if 1.2 <= (at - h[0]) <= 3.0), None)
                            if old is not None:
                                e_n, e_o = math.hypot(e_vec[0], e_vec[1]), math.hypot(old[1], old[2])
                                if (e_n - e_o) <= 0.05 and math.hypot(e_vec[0] - old[1], e_vec[1] - old[2]) <= 0.22:
                                    stable = True
                        admit = (len(L) >= 16 and fix["inl"] >= 0.50 and l0 >= 9.0 and spd <= 0.8 and tilt <= 10.0
                                 and dxy_p <= 0.20 and stable)
                    if admit:
                        W = L @ sl.rot2(p_map[2]).T + p_map[:2]
                        ok_g, d_g, _, _, _ = g.lookup(W)
                        nov = int(np.sum((~ok_g) | (d_g > 0.15)))
                        if nov > 0:
                            ext_pts.append(W)
                            ext_novel += nov
                            r3_admits += 1
                elif mode_name == "bridge_vio_belly" and last_anchor is not None:
                    a_t, a_pmap, a_rekf = last_anchor
                    p_bridge = np.array([a_pmap[0] + (rpose[0] - a_rekf[0]),
                                         a_pmap[1] + (rpose[1] - a_rekf[1]),
                                         sl.wrap(a_pmap[2] + sl.wrap(rpose[2] - a_rekf[2]))])
                    part_ok = (fix is None) or (math.hypot(fix["pose"][0] - p_bridge[0], fix["pose"][1] - p_bridge[1]) <= 0.25)
                    if (vq >= 90 and bv_ok and spd <= 0.55 and tilt <= 6.0 and (at - a_t) <= 25.0
                            and math.hypot(p_bridge[0] - a_pmap[0], p_bridge[1] - a_pmap[1]) <= 5.5
                            and len(L) >= 14 and part_ok):
                        W = L @ sl.rot2(p_bridge[2]).T + p_bridge[:2]
                        ok_g, d_g, _, _, _ = g.lookup(W)
                        nov = int(np.sum((~ok_g) | (d_g > 0.15)))
                        if nov >= 4:
                            ext_pts.append(W)
                            ext_novel += nov
                            bridge_scans += 1
                if len(ext_pts) >= 5 and ext_novel >= 40 and (at - last_ext_t) >= 3.0:
                    old_p = ps._extract_grid_occ_points(g)
                    new_p = np.concatenate(ext_pts, axis=0)
                    pts_all = np.concatenate([np.repeat(old_p, 2, axis=0), new_p], axis=0)
                    lo_snap = g.origin + np.floor((pts_all.min(0) - g.origin) / g.res) * g.res - g.res
                    g = grid_build_fast(np.vstack([pts_all, lo_snap.reshape(1, 2)]), res=g.res, min_hits=2)
                    tw = thick_wall_fast(g)
                    g._thick_tables = tw
                    cache = build_icp_cache(g, thick_tables=tw)
                    n_ext += 1
                    ext_pts, ext_novel, last_ext_t = [], 0, at
            _, ox_ = np.nonzero(g.occ)
            wx_min = float(g.origin[0] + (ox_.min() + 0.5) * g.res)
            sim_res["%s:%s" % (density_tag, mode_name)] = {
                "scan_n_med": int(np.median([len(L) for L in s_list])),
                "map_x_min_m": round(wx_min, 2),
                "deeper_reach_m": round(-5.64 - wx_min, 2),
                "occ_cells": int(g.occ.sum()),
                "extends": n_ext,
                "r3_admits": r3_admits,
                "bridge_scans": bridge_scans,
                "exc_lock_n": locked_exc,
                "exc_total_n": total_exc,
                "exc_lock_pct": round(100.0 * locked_exc / max(total_exc, 1), 1),
                "max_exc_err_mm": round(max_pose_err_mm, 1),
            }
    del D27
    gc.collect()
    return {"gate_stats": gate_stats, "bystander_safety_admits": admit_counts, "closed_loop_sim": sim_res}


# =============================================================================
# SECTION 3: ekf_pois + WIND/DRAG ROC & EV_vel PARETO R&D
# =============================================================================


class WindAwareSupervisor(FastPositionSupervisor):
    """Proposed World-NED Wind/Trim Bias + Sustained-Poison Latch Renewal (drop-in upgrade)."""

    def __init__(self, *args, use_ned_wind=True, hold_while_vdiff=True, phys_thr=0.38, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_ned_wind = use_ned_wind
        self.hold_while_vdiff = hold_while_vdiff
        self.ekf_phys_err_thr = phys_thr
        self._wind_ned = [0.0, 0.0]
        self._wind_n = 0
        self._wind_t = None

    def ekf_tilt_dv(self, t0, t1, min_span=0.28, use_bias=True):
        res = super().ekf_tilt_dv(t0, t1, min_span=min_span, use_bias=(use_bias and not self.use_ned_wind))
        if res is None or not (use_bias and self.use_ned_wind):
            return res
        dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = res
        return (dvx_t - self._wind_ned[0] * span, dvy_t - self._wind_ned[1] * span,
                dvx_e, dvy_e, vmx_e, vmy_e, span)

    def _update_tilt_bias(self, stamp, vx_n, vy_e, ek):
        if not self.use_ned_wind:
            return super()._update_tilt_bias(stamp, vx_n, vy_e, ek)
        if ek is None or stamp < self.ekf_vel_suspect_until:
            return
        if ek[9] < 0.35 or abs(ek[6]) > 0.22 or abs(ek[7]) > 0.22 or math.hypot(ek[3], ek[4]) > 0.35:
            return
        if self._wind_t is not None and (stamp - self._wind_t) < 0.08:
            return
        min_sp = 0.35 if self._wind_n < 5 else 0.50
        raw = super().ekf_tilt_dv(stamp - 1.0, stamp, min_span=min_sp, use_bias=False)
        if raw is None:
            return
        dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = raw
        if math.hypot(vmx_e, vmy_e) > 0.35 or math.hypot(dvx_e, dvy_e) > 0.22:
            return
        if vx_n is not None and vy_e is not None and math.hypot(vx_n - ek[3], vy_e - ek[4]) > 0.10:
            return
        b_wx = (dvx_t - dvx_e - 0.15 * vmx_e * span) / span
        b_wy = (dvy_t - dvy_e - 0.15 * vmy_e * span) / span
        if math.hypot(b_wx, b_wy) > 2.2:
            return
        dt_u = (stamp - self._wind_t) if self._wind_t is not None else 0.20
        self._wind_t = stamp
        if (b_wx * self._wind_ned[0] + b_wy * self._wind_ned[1]) < -0.05:
            self._wind_ned = [0.0, 0.0]
            self._wind_n = 0
            return
        a = 0.55 if self._wind_n < 3 else min(0.35, max(0.02, dt_u / ((0.6 if self._wind_n < 15 else 4.0) + max(dt_u, 1e-3))))
        self._wind_ned[0] = max(-2.0, min(2.0, self._wind_ned[0] + a * (b_wx - self._wind_ned[0])))
        self._wind_ned[1] = max(-2.0, min(2.0, self._wind_ned[1] + a * (b_wy - self._wind_ned[1])))
        self._wind_n += 1

    def _check_ekf_poison(self, stamp, vx_n, vy_e, ek, *args, **kwargs):
        susp, ep, vp = super()._check_ekf_poison(stamp, vx_n, vy_e, ek, *args, **kwargs)
        if (self.hold_while_vdiff and susp and ek is not None and vx_n is not None and vy_e is not None
                and vp is not None and vp <= 0.25):
            if math.hypot(vx_n - ek[3], vy_e - ek[4]) >= 0.30:
                self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + 1.5)
                self._ekf_recover_since = None
        return (stamp < self.ekf_vel_suspect_until), ep, vp


SYNTH_CASES = [
    ("N1_cruise_drag_brake", False),
    ("N2_wind9_yaw180", False),
    ("N3_gust9_step", False),
    ("N4_vio_runaway", False),
    ("N5_uncal_cg4_5", False),
    ("N6_aggr_maneuver", False),
    ("N7_cg45_yaw180_no_alias", False),
    ("P2_mode1_mild_alias", True),
    ("P3_rt06a_drag_then_alias", True),
    ("P4_rt06b_wind45_yaw180_alias", True),
    ("P5_rt06cd_wind9_perp25", True),
    ("P6_stealth_ramp_alias", True),
    ("P7_wind9_perp10_hard", True),
    ("P8_wind9_antiparallel_10", True),
]


def _run_synth_case(case_name, cls, **kw):
    sup = cls(allow_lidar=False, allow_vio=True, **kw)
    dt, t_end = 0.05, 18.0
    ex = ey = evx = evy = vx_v = vy_v = x_v = y_v = yaw = 0.0
    reanc0 = pois_ticks = vel_ok = 0
    first_pois_t = alias_t0 = None
    for i in range(int(round(t_end / dt))):
        t = i * dt
        roll = pitch = 0.0
        if case_name == "N1_cruise_drag_brake":
            vx = 2.0 if t < 8.0 else (max(0.0, 2.0 - 1.0 * (t - 8.0)) if t < 10.0 else 0.0)
            pitch = -math.radians(6.0) if t < 8.0 else (math.radians(5.8) if t < 10.0 else 0.0)
            evx, evy, vx_v, vy_v = vx, 0.0, vx, 0.0
        elif case_name == "N2_wind9_yaw180":
            yaw = (math.pi * (t - 6.0) / 4.0) if 6.0 <= t <= 10.0 else (math.pi if t > 10.0 else 0.0)
            pitch = -math.atan(math.cos(yaw) * 1.55 / 9.81)
            roll = math.atan(-math.sin(yaw) * 1.55 / 9.81)
            evx = evy = vx_v = vy_v = 0.0
        elif case_name == "N3_gust9_step":
            pitch = -math.radians(9.0) if 6.0 <= t <= 8.0 else 0.0
            evx = evy = vx_v = vy_v = 0.0
        elif case_name == "N4_vio_runaway":
            evx = evy = vy_v = 0.0
            vx_v = 0.8 * min(1.0, (t - 6.0) / 1.0) if t >= 6.0 else 0.0
        elif case_name == "N5_uncal_cg4_5":
            pitch = -math.radians(4.5)
            evx = evy = vx_v = vy_v = 0.0
        elif case_name == "N6_aggr_maneuver":
            w = 1.2
            vx, vy = 1.4 * math.sin(w * t), 1.2 * math.cos(w * t)
            pitch = -math.atan((1.4 * w * math.cos(w * t) + 0.15 * vx) / 9.81)
            roll = math.atan((-1.2 * w * math.sin(w * t) + 0.15 * vy) / 9.81)
            evx, evy, vx_v, vy_v = vx, vy, vx, vy
        elif case_name == "N7_cg45_yaw180_no_alias":
            yaw = (math.pi * (t - 6.0) / 4.0) if 6.0 <= t <= 10.0 else (math.pi if t > 10.0 else 0.0)
            pitch = -math.radians(4.5)
            evx = evy = vx_v = vy_v = 0.0
        elif case_name == "P2_mode1_mild_alias":
            alias_t0 = 8.0
            vx_v = vy_v = evy = 0.0
            evx = 0.55 * min(1.0, (t - 8.0) / 1.2) if t >= 8.0 else 0.0
        elif case_name == "P3_rt06a_drag_then_alias":
            alias_t0 = 10.0
            if t < 7.0:
                vx, pitch, evx = 2.0, -math.radians(6.0), 2.0
            elif t < 9.0:
                vx = max(0.0, 2.0 - 1.0 * (t - 7.0))
                pitch, evx = math.radians(5.8), vx
            elif t < 10.0:
                vx = pitch = evx = 0.0
            else:
                vx = pitch = 0.0
                evx = 1.5 * min(1.0, (t - 10.0) / 1.0)
            evy = 0.0
            vx_v, vy_v = vx, 0.0
        elif case_name == "P4_rt06b_wind45_yaw180_alias":
            alias_t0 = 10.0
            yaw = (math.pi * (t - 5.0) / 4.0) if 5.0 <= t <= 9.0 else (math.pi if t > 9.0 else 0.0)
            a_n = 9.81 * math.tan(math.radians(4.5))
            pitch = -math.atan(math.cos(yaw) * a_n / 9.81)
            roll = math.atan(-math.sin(yaw) * a_n / 9.81)
            vx_v = vy_v = evy = 0.0
            evx = 1.8 * min(1.0, (t - 10.0) / 1.0) if t >= 10.0 else 0.0
        elif case_name == "P5_rt06cd_wind9_perp25":
            alias_t0 = 8.0
            pitch = -math.radians(9.0)
            vx_v = vy_v = evx = 0.0
            evy = 2.5 * min(1.0, (t - 8.0) / 1.0) if t >= 8.0 else 0.0
        elif case_name == "P6_stealth_ramp_alias":
            alias_t0 = 8.0
            vx_v = vy_v = evy = 0.0
            evx = min(1.12, 0.45 * (t - 8.0)) if t >= 8.0 else 0.0
        elif case_name == "P7_wind9_perp10_hard":
            alias_t0 = 8.0
            pitch = -math.radians(9.0)
            vx_v = vy_v = evx = 0.0
            evy = 1.0 * min(1.0, (t - 8.0) / 1.0) if t >= 8.0 else 0.0
        elif case_name == "P8_wind9_antiparallel_10":
            alias_t0 = 8.0
            pitch = -math.radians(9.0)
            vx_v = vy_v = evy = 0.0
            evx = 1.0 * min(1.0, (t - 8.0) / 1.0) if t >= 8.0 else 0.0
        ex += evx * dt
        ey += evy * dt
        x_v += vx_v * dt
        y_v += vy_v * dt
        q = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
        sup.on_ekf_att(t, q)
        sup.on_ekf_lpos(t, ex, ey, -1.2, evx, evy, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
        if alias_t0 is not None and abs(t - alias_t0) < 0.025:
            reanc0 = sup.vio_reanchors
        sup.on_vio_pose(t, (x_v, y_v, -1.2), (q[1], q[2], q[3], q[0]), [0.01] * 36, t, prealigned_ned=True)
        if t < sup.ekf_vel_suspect_until:
            pois_ticks += 1
            if first_pois_t is None:
                first_pois_t = t
        if alias_t0 is not None and t >= alias_t0 + 0.5 and sup.vio_velocity(t) is not None:
            vel_ok += 1
    onset = round(first_pois_t - alias_t0, 2) if (first_pois_t is not None and alias_t0 is not None) else None
    post_reanc = (sup.vio_reanchors - reanc0) if alias_t0 is not None else sup.vio_reanchors
    return {"ev": int(sup.ekf_poison_events), "susp": pois_ticks, "onset_s": onset,
            "reanc": int(post_reanc), "vel_ok": vel_ok}


def run_mission3_roc_pareto():
    """Mission 3: Synthetic ROC + All 11 Real Flights + EV_vel Drag/Lag/Gate Pareto."""
    synth_cur = {}
    synth_ned = {}
    for cname, _is_pos in SYNTH_CASES:
        synth_cur[cname] = _run_synth_case(cname, ps.PositionSupervisor)
        synth_ned[cname] = _run_synth_case(cname, WindAwareSupervisor, use_ned_wind=True, hold_while_vdiff=True)

    # Threshold ROC sweep on synthetic suite (reuses default cur & ned_wind runs above)
    roc_table = []
    for label, cls, kw, pre in [
        ("prod_#131_thr=0.22", FastPositionSupervisor, {"ekf_phys_err_thr": 0.22}, None),
        ("prod_#131_thr=0.30", FastPositionSupervisor, {"ekf_phys_err_thr": 0.30}, None),
        ("prod_#131_thr=0.38(def)", ps.PositionSupervisor, {}, synth_cur),
        ("prod_#131_thr=0.50", FastPositionSupervisor, {"ekf_phys_err_thr": 0.50}, None),
        ("prod_#131_thr=0.65", FastPositionSupervisor, {"ekf_phys_err_thr": 0.65}, None),
        ("ned_wind_thr=0.38(rec)", WindAwareSupervisor, {"use_ned_wind": True, "hold_while_vdiff": True, "phys_thr": 0.38}, synth_ned),
        ("ned_wind_thr=0.45", WindAwareSupervisor, {"use_ned_wind": True, "hold_while_vdiff": True, "phys_thr": 0.45}, None),
    ]:
        fp = tp = clean_tp = tot_reanc = 0
        onsets = []
        for cname, is_pos in SYNTH_CASES:
            r = pre[cname] if pre is not None else _run_synth_case(cname, cls, **kw)
            if not is_pos:
                if r["ev"] > 0:
                    fp += 1
            else:
                if r["ev"] > 0:
                    tp += 1
                if r["ev"] > 0 and r["reanc"] == 0:
                    clean_tp += 1
                tot_reanc += r["reanc"]
                if r["onset_s"] is not None:
                    onsets.append(r["onset_s"])
        roc_table.append({
            "cfg": label, "synth_fp": fp, "synth_neg": 7, "synth_tp": tp, "synth_pos": 7,
            "clean_0reanc_tp": clean_tp, "tot_pos_reanc": tot_reanc,
            "med_onset_s": round(float(np.median(onsets)), 2) if onsets else None,
        })

    # All 11 real flights: single-pass ULog load per flight comparing cur #131 vs WindAwareSupervisor
    # (EV_vel lag/drag Pareto samples collected in-line during the cur131 pass on log26 & log27)
    flights_11 = {}
    ev_vel_pareto = {}
    topics_need = ["vehicle_local_position", "vehicle_attitude", "vehicle_angular_velocity",
                   "vehicle_visual_odometry", "vehicle_land_detected"]
    for name, rel, meta in rma.FLIGHTS:
        D = _load_ulog_min(rel, topics_need)
        lp = D[("vehicle_local_position", 0)]
        att = D[("vehicle_attitude", 0)]
        av = D[("vehicle_angular_velocity", 0)]
        vo = D.get(("vehicle_visual_odometry", 0))
        t_lp, t_att = lp["timestamp"] * 1e-6, att["timestamp"] * 1e-6
        air_wins = rma._airborne_windows(D, float(t_lp[-1]))
        evs = _fast_gyro_events(att, av)
        if vo is None:
            flights_11[name] = {"air_vo": 0}
            continue
        t_vo = vo["timestamp"] * 1e-6
        q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
        vo_q = vo["quality"] if "quality" in vo else None
        pair = {}
        samples = []
        collect_ev = name in ("log26", "log27")
        for lbl, cls, kw in [
            ("cur131", FastPositionSupervisor, {}),
            ("ned_wind", WindAwareSupervisor, {"use_ned_wind": True, "hold_while_vdiff": True}),
        ]:
            sup = cls(allow_lidar=False, allow_vio=True, **kw)
            ia = ig = iv = susp_air = ev_air = air_vo = 0
            do_ev = collect_ev and (lbl == "cur131")
            for k in range(len(t_lp)):
                tk = float(t_lp[k])
                while ia < len(t_att) and float(t_att[ia]) <= tk:
                    sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                    ia += 1
                while ig < len(evs) and evs[ig][0] <= tk:
                    sup.on_ekf_gyro(evs[ig][0], evs[ig][1], evs[ig][2])
                    ig += 1
                sup.on_ekf_lpos(tk, float(lp["x"][k]), float(lp["y"][k]), float(lp["z"][k]),
                                float(lp["vx"][k]), float(lp["vy"][k]), float(lp["vz"][k]),
                                hagl=float(lp["dist_bottom"][k]), hagl_valid=bool(lp["dist_bottom_valid"][k]),
                                xy_valid=bool(lp["xy_valid"][k]))
                while iv < len(t_vo) and float(t_vo[iv]) <= tk:
                    tv = float(t_vo[iv])
                    qv = (float(vo["q[1]"][iv]), float(vo["q[2]"][iv]), float(vo["q[3]"][iv]), float(vo["q[0]"][iv]))
                    pv = (float(vo["position[0]"][iv]), float(vo["position[1]"][iv]), float(vo["position[2]"][iv]))
                    eq = int(vo_q[iv]) if vo_q is not None else None
                    old_ev = sup.ekf_poison_events
                    sup.on_vio_pose(tv, pv, qv, [0.01] * 36, tv, prealigned_ned=True, ext_quality=eq)
                    if rma._in_wins(tv, air_wins):
                        air_vo += 1
                        if sup.ekf_poison_events > old_ev:
                            ev_air += 1
                        if tv < sup.ekf_vel_suspect_until:
                            susp_air += 1
                    iv += 1
                if do_ev and (k & 1) == 0 and rma._in_wins(tk, air_wins) and sup.vio_vel_ned is not None and sup.ekf_yaw is not None:
                    v_stamp, vx_n, vy_e = sup.vio_vel_ned
                    if tk - v_stamp <= 0.35:
                        t_mid = sup.vio_vel_tmid if sup.vio_vel_tmid is not None else v_stamp
                        lag_s = tk - t_mid
                        rl = sup.ekf_tilt_dv(t_mid, tk, min_span=0.04) if (0.05 <= lag_s <= 0.45) else None
                        dvx_t, dvy_t, span_l = (rl[0], rl[1], rl[6]) if rl is not None else (0.0, 0.0, 0.0)
                        qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, sup.ekf_yaw)
                        Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
                        vzd = float(sup.ekf_vel[2])
                        ef = Rm[0][0] * sup.ekf_vel[0] + Rm[1][0] * sup.ekf_vel[1] + Rm[2][0] * vzd
                        er = Rm[0][1] * sup.ekf_vel[0] + Rm[1][1] * sup.ekf_vel[1] + Rm[2][1] * vzd
                        samples.append((tk, vx_n, vy_e, dvx_t, dvy_t, span_l, lag_s,
                                        Rm[0][0], Rm[1][0], Rm[2][0], Rm[0][1], Rm[1][1], Rm[2][1], vzd, ef, er))
            pair[lbl] = {"ev": ev_air, "susp": susp_air, "reanc": int(sup.vio_reanchors)}
        flights_11[name] = {"air_vo": air_vo, **pair}

        if collect_ev and samples:
            p_rows = []
            S = np.array(samples, dtype=float)
            ts_s = S[:, 0]
            ef_a, er_a = S[:, 14], S[:, 15]
            for cfg_name, lag_on, c_drag in [
                ("raw_no_lag_comp", False, 0.0),
                ("lag_comp_cd=0.00", True, 0.00),
                ("lag_comp_cd=0.15(cur)", True, 0.15),
                ("lag_comp_cd=0.35(rec)", True, 0.35),
                ("lag_comp_cd=0.50", True, 0.50),
            ]:
                if lag_on:
                    sc = np.where(S[:, 5] > 0.0, np.minimum(1.2, S[:, 6] / np.maximum(S[:, 5], 1e-3)), 0.0)
                    vx_c = S[:, 1] + np.clip((S[:, 3] - c_drag * S[:, 1] * S[:, 5]) * sc, -0.35, 0.35)
                    vy_c = S[:, 2] + np.clip((S[:, 4] - c_drag * S[:, 2] * S[:, 5]) * sc, -0.35, 0.35)
                else:
                    vx_c, vy_c = S[:, 1], S[:, 2]
                vf_a = S[:, 7] * vx_c + S[:, 8] * vy_c + S[:, 9] * S[:, 13]
                vr_a = S[:, 10] * vx_c + S[:, 11] * vy_c + S[:, 12] * S[:, 13]
                lag_f, corr_f = rma._lag_corr_ms(ts_s, vf_a, ts_s, ef_a)
                p_rows.append({
                    "cfg": cfg_name, "n": int(len(S)),
                    "fwd_rmse": round(float(np.sqrt(np.mean((vf_a - ef_a) ** 2))), 4),
                    "rgt_rmse": round(float(np.sqrt(np.mean((vr_a - er_a) ** 2))), 4),
                    "p95_err": round(float(np.percentile(np.hypot(vf_a - ef_a, vr_a - er_a), 95)), 4),
                    "lag_ms": lag_f, "corr": round(corr_f, 3),
                })
            ev_vel_pareto[name] = p_rows
        del D
        gc.collect()

    # Analytical PX4 EKF2 EV_vel std vs 50 Hz aliased OF info-rate & EKF2_EVV_GATE (3 sigma) Pareto
    gate_pareto = []
    of_info_50hz = 275.0  # 50 Hz aliased MTF-01 optical flow info rate (s^-1) from #105/#120/#131
    for sd in (0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.22, 0.28):
        var = sd * sd
        info_10hz = 10.0 / var
        gate_3sig = 3.0 * math.sqrt(var + 0.05 * 0.05)
        gate_pareto.append({
            "sd_ms": sd, "var": round(var, 4), "info_10hz_s_inv": round(info_10hz, 1),
            "ratio_vs_50hz_of": round(info_10hz / of_info_50hz, 2),
            "ekf2_3sig_gate_ms": round(gate_3sig, 3),
            "safe_at_0.40_lead": bool(gate_3sig >= 0.40),
        })

    return {
        "synth_cur131": synth_cur,
        "synth_ned_wind": synth_ned,
        "roc_table": roc_table,
        "flights_11": flights_11,
        "ev_vel_pareto": ev_vel_pareto,
        "px4_evv_gate_pareto": gate_pareto,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print("=== [1/3] Jetson Nano CPU Hotspot & Vectorization R&D ===", flush=True)
    m1 = run_mission1_cpu_bench()
    for name, s in m1["nano_csv"].items():
        print("  REAL NANO %s pos_lidar icp_ms: all med=%.1f p95=%.1f | srch0=%.1f | srch1=%.1f | srch2=%.1f ms" % (
            name, s["all"]["med"], s["all"]["p95"], s["0"]["med"], s["1"]["med"], s["2"]["med"]))
    print("  %-30s %9s %9s %7s %10s %10s %s" % ("Function", "Orig(ms)", "Fast(ms)", "Speedup", "NanoOrig%", "NanoFast%", "Accuracy"))
    for k, v in m1["benchmarks"].items():
        acc = ""
        if "max_dxy_mm" in v:
            acc = "dxy<=%.4fmm" % v["max_dxy_mm"]
            if "max_dyaw_deg" in v:
                acc += " dyaw<=%.4fdeg" % v["max_dyaw_deg"]
        elif "occ_diff" in v:
            acc = "occ_diff=%d" % v["occ_diff"]
        elif "wall_lin_diff" in v:
            acc = "wall_lin_diff=%d" % v["wall_lin_diff"]
        elif "max_cm_diff" in v:
            acc = "max_cm_diff=%d" % v["max_cm_diff"]
        elif "max_diff" in v:
            acc = "max_diff=%.1e" % v["max_diff"]
        elif "max_diff_ms" in v:
            acc = "max_diff=%.1e" % v["max_diff_ms"]
        no = "%.2f%%" % v["nano_core_pct_orig"] if "nano_core_pct_orig" in v else "%.2fs" % v.get("nano_s_orig", 0.0)
        nf = "%.2f%%" % v["nano_core_pct_fast"] if "nano_core_pct_fast" in v else "%.2fs" % v.get("nano_s_fast", 0.0)
        print("  %-30s %9.4f %9.4f %6.2fx %10s %10s %s" % (k, v["orig"]["med"], v["fast"]["med"], v["speedup"], no, nf, acc))

    print("\n=== [2/3] log27 -8 m Unmapped Excursion & AutoMap Frontier Reach R&D ===", flush=True)
    m2 = run_mission2_log27_automap()
    for w in ("BYST1_30.2_35.5", "BYST2_206_214", "FRONTIER_110_135", "EXCURSION_135_206", "HOME_215_240"):
        g = m2["gate_stats"].get(w, {})
        print("  %-18s n=%3d | admits base=%2d stratA=%2d stratB=%2d | fails: st=%3d rk=%3d nr<24=%3d l0<12=%3d dxy_raw=%2d" % (
            w, g.get("n", 0), m2["bystander_safety_admits"]["baseline"].get(w, 0),
            m2["bystander_safety_admits"]["strat_A"].get(w, 0), m2["bystander_safety_admits"]["strat_B"].get(w, 0),
            g.get("status", 0), g.get("rank", 0), g.get("nr<24", 0), g.get("lxy0<12", 0), g.get("dxy_raw>0.30", 0)))
    for k, v in m2["closed_loop_sim"].items():
        print("  SIM %-18s: x_min=%6.2fm (+%.2fm) occ=%4d ext=%2d r3_adm=%3d brg=%2d exc_lock=%3d/%d (%4.1f%%) max_err=%.1fmm" % (
            k, v["map_x_min_m"], v["deeper_reach_m"], v["occ_cells"], v["extends"],
            v["r3_admits"], v["bridge_scans"], v["exc_lock_n"], v["exc_total_n"], v["exc_lock_pct"], v["max_exc_err_mm"]))

    print("\n=== [3/3] ekf_pois + Wind/Drag ROC & EV_vel Pareto R&D ===", flush=True)
    m3 = run_mission3_roc_pareto()
    print("  ROC Table (7 Hard Negatives vs 7 Hard Wind/Drag/Alias Positives):")
    for row in m3["roc_table"]:
        print("    %-24s FP=%d/%d TP=%d/%d Clean0Reanc=%d/%d TotPosReanc=%2d MedOnset=%s" % (
            row["cfg"], row["synth_fp"], row["synth_neg"], row["synth_tp"], row["synth_pos"],
            row["clean_0reanc_tp"], row["synth_pos"], row["tot_pos_reanc"],
            ("%.2fs" % row["med_onset_s"]) if row["med_onset_s"] is not None else "None"))
    print("  11 Real Flights (cur#131 -> ned_wind):")
    for fn, fv in m3["flights_11"].items():
        if "cur131" not in fv:
            continue
        c0, c1 = fv["cur131"], fv["ned_wind"]
        print("    %-6s air_vo=%4d | cur131 ev=%d susp=%3d reanc=%2d | ned_wind ev=%d susp=%3d reanc=%2d" % (
            fn, fv["air_vo"], c0["ev"], c0["susp"], c0["reanc"], c1["ev"], c1["susp"], c1["reanc"]))
    for fn, rows in m3["ev_vel_pareto"].items():
        print("  EV_vel Pareto (%s):" % fn)
        for r in rows:
            print("    %-24s n=%4d fwd=%.4f rgt=%.4f p95=%.4f m/s lag=%+4dms r=%.3f" % (
                r["cfg"], r["n"], r["fwd_rmse"], r["rgt_rmse"], r["p95_err"], r["lag_ms"], r["corr"]))

    elapsed = time.perf_counter() - t_all
    rss_mb = _proc_vmhwm_mb()
    print("\nDONE in %.2f s | peak RSS %.1f MB" % (elapsed, rss_mb), flush=True)
    if args.json_out:
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"elapsed_s": round(elapsed, 2), "peak_rss_mb": round(rss_mb, 1),
                       "mission1": m1, "mission2": m2, "mission3": m3}, f, indent=2)


if __name__ == "__main__":
    main()
