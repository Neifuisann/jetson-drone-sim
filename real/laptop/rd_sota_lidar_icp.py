#!/usr/bin/env python3
"""SOTA Degeneracy-Aware 2D Lidar ICP, Cross-Flight Relocalization & Branch-and-Bound R&D Harness.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_lidar_icp.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_lidar_icp.py --track all --json
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_lidar_icp.py --json-out /dev/shm/tmp/sota_lidar.json

Why this harness exists:
  Prototypes and quantitatively benchmarks SOTA 2D lidar registration and relocalization
  algorithms against current production real/loopclose/scan_loc.py and AutoMap in
  real/jetson/pos_supervisor.py (all prototypes strictly Python 3.6.9 + NumPy/OpenCV):

  Track A — Cross-Flight Warm-Start & Dynamic-Clutter Relocalization:
    Compares current AutoMap (_worker_match_candidates, min_inl=0.60, unidirectional EDT)
    against SOTA Dual-Tier Polar-Visibility Consistency + Multi-Scale GM Chamfer +
    12-Sector Azimuthal Diversity + lxy0 Structural Gate across:
      - All 12 real Dec-16 same-room cross-flight pairs (m_0754, m_0854, fc4, fc7)
      - All 28 guaranteed-different-room pairs (sim_map1, synth_sq, synth_l, log140)
      - 24-heading 0..360 deg rotated takeoffs (log140, run1831)
      - 20-50% moved furniture & 1-3 walking bystanders (0 deg and rotated)

  Track B — Degeneracy-Aware Robust 2D ICP:
    Compares production scan_loc.icp() (Cauchy c=0.10, fixed shrinking gate, single lam>=thr)
    against:
      1. KISS-ICP (Vizzo et al., RA-L 2023): Geman-McClure kernel (k_min=0.08 m for 5 cm grid)
         + online adaptive sigma_t
      2. Zhang/Kaess/Singh (ICRA 2016): Prior-anchored subspace solution remapping
      3. X-ICP (Tuna et al., T-RO 2023): Per-correspondence strong-alignment localizability
         (|n_i . v_j| >= cos(45 deg)) + absolute beam-count 3-tier constrained nullspace QP
      4. Hybrid KISS + X-ICP: Geman-McClure kernel + X-ICP localizability & constrained DoF
    Evaluated on:
      - B1: Real log140 360-pt indoor flight (run140e.npz vs map140_slam.npz ref, 987 scans)
      - B2: Simulated indoor flight with exact mm Gazebo ground truth (room2 vs map1_truth)
      - B3: log27 bystander-pull replay (L27-3 near-wall arc, single & chained prior feedback)
      - B4: Corridor degeneracy stress (B4a grazing/near-wall clutter fake-rank-3 + B4b wide-gate
            early-iteration doorway slide + RT-04 off-center circular room)
      - B5: Realistic capture basin (B5a moderate +-0.20 m/4 deg + B5b hard +-0.30 m/7 deg)

  Track C — Cartographer (Hess ICRA 2016) / Olson (ICRA 2009) 2D Branch-and-Bound Matcher:
    Compares production scan_loc._search_vol() / search() AND apples-to-apples brute-force
    at identical leaf resolution against pure-NumPy dyadic max-pooled PrecomputationGrid2D
    pyramid + Exact DFS B&B and Exact Vectorized Frontier B&B across:
      - C1: Local relock (+-0.6 m, +-6 deg)
      - C2: Wide acquisition (+-2.0 m, +-25 deg)
      - C3: AutoMap 360-deg search (+-2.4 m, 360 deg; both 0.20 m/6 deg & 0.10 m/4 deg)
      - C4: Whole-hall unknown-origin global search (+-6.0 m, 360 deg)
      - C5: Multi-map pool scaling (1, 3, 5, 8 saved maps, worst-case target LAST, 96 deg rotated)

Read-only on all production files and data_bench/. Temp files only in /dev/shm/tmp/ and removed in finally:.
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))

import pos_supervisor as ps  # noqa: E402
from scan_loc import (  # noqa: E402
    GridMap,
    _eigh3_sym,
    _icp_cache,
    _search_vol,
    icp as icp_prod,
    interp_pose,
    level_scan,
    poses_of,
    rot2,
    search as search_prod,
)

NANO_SCALE = 7.0  # Empirical Cortex-A57 single-core NumPy slowdown factor vs laptop


def _p(rel):
    return os.path.join(ROOT, rel)


def _r(val, digits=3):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), digits)


def _wrap_pi(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _map_occ_pts(g):
    cached = getattr(g, "_sota_occ_pts", None)
    if cached is not None:
        return cached
    oy, ox = np.nonzero(g.occ)
    if len(oy) == 0:
        pts = np.zeros((0, 2), dtype=np.float64)
    else:
        pts = np.stack([g.origin[0] + (ox + 0.5) * g.res, g.origin[1] + (oy + 0.5) * g.res], 1)
    g._sota_occ_pts = pts
    return pts


def _raycast_pts(pts_w, pose, n_rays=180, rmin=0.35, rmax=11.5):
    if len(pts_w) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    rel = pts_w - np.asarray(pose[:2], dtype=np.float64)
    L_all = rel @ rot2(-float(pose[2])).T
    r = np.hypot(L_all[:, 0], L_all[:, 1])
    ok = (r >= rmin) & (r <= rmax)
    if not np.any(ok):
        return np.zeros((0, 2), dtype=np.float32)
    L_all, r = L_all[ok], r[ok]
    ang = np.arctan2(L_all[:, 1], L_all[:, 0])
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * n_rays).astype(np.int32) % n_rays
    best_r = np.full(n_rays, 1e9)
    best_i = np.full(n_rays, -1, dtype=np.int32)
    for i in range(len(r)):
        b = int(bins[i])
        if r[i] < best_r[b]:
            best_r[b] = r[i]
            best_i[b] = i
    sel = best_i[best_i >= 0]
    return L_all[sel].astype(np.float32)


def _build_probes_from_map(g, n_rays=180, idx_span=20):
    pts = _map_occ_pts(g)
    poses = (g.extra or {}).get("poses")
    if poses is not None and len(poses) >= 4:
        idxs = np.linspace(0, min(len(poses) - 1, idx_span), 4, dtype=int)
        ekfs = [tuple(float(v) for v in poses[i, 1:4]) for i in idxs]
    else:
        ekfs = [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.10, 0.05, 0.02), (0.10, 0.10, 0.04)]
    scans = [_raycast_pts(pts, p, n_rays=n_rays) for p in ekfs]
    return scans, ekfs


def _rotate_probe_bundle(base_scans, base_ekfs, yaw_rad):
    R_inv = rot2(-yaw_rad)
    rot_scans = [(np.asarray(s, dtype=np.float64) @ R_inv.T).astype(np.float32) for s in base_scans]
    e0 = np.asarray(base_ekfs[0][:2], dtype=np.float64)
    y0 = float(base_ekfs[0][2])
    rot_ekfs = []
    for ex, ey, eyaw in base_ekfs:
        rel = R_inv @ (np.array([ex, ey], dtype=np.float64) - e0)
        rot_ekfs.append((float(rel[0]), float(rel[1]), _wrap_pi(float(eyaw) - y0)))
    return rot_scans, rot_ekfs


def _perturb_moved_furniture(scans, frac, rng):
    if frac <= 0.0:
        return [s.copy() for s in scans]
    n_cl = 3
    w_each = 2.0 * math.pi * (frac / n_cl)
    centers = rng.uniform(-math.pi, math.pi, size=n_cl)
    dr_vals = rng.choice([-1.0, 1.0], size=n_cl) * rng.uniform(0.75, 1.85, size=n_cl)
    out = []
    for L in scans:
        Lc = np.asarray(L, dtype=np.float64).copy()
        ang = np.arctan2(Lc[:, 1], Lc[:, 0])
        r = np.hypot(Lc[:, 0], Lc[:, 1])
        for c, dr in zip(centers, dr_vals):
            d_ang = np.abs(np.arctan2(np.sin(ang - c), np.cos(ang - c)))
            m = d_ang <= 0.5 * w_each
            if np.any(m):
                r_new = np.clip(r[m] + dr, 0.55, 10.5)
                sc = r_new / np.maximum(r[m], 1e-3)
                Lc[m] *= sc[:, None]
        out.append(Lc.astype(np.float32))
    return out


def _perturb_walking_bystanders(scans, n_byst, rng):
    if n_byst <= 0:
        return [s.copy() for s in scans]
    specs = []
    for _ in range(n_byst):
        a0 = float(rng.uniform(-math.pi, math.pi))
        r0 = float(rng.uniform(1.3, 3.0))
        va = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.42))
        vr = float(rng.uniform(-0.25, 0.35))
        specs.append((a0, r0, va, vr))
    out = []
    for k, L in enumerate(scans):
        Lc = np.asarray(L, dtype=np.float64).copy()
        ang = np.arctan2(Lc[:, 1], Lc[:, 0])
        r = np.hypot(Lc[:, 0], Lc[:, 1])
        extra = []
        for a0, r0, va, vr in specs:
            ak = _wrap_pi(a0 + k * va)
            rk = max(0.75, min(5.5, r0 + k * vr))
            half_w = math.atan2(0.28, rk)
            d_ang = np.abs(np.arctan2(np.sin(ang - ak), np.cos(ang - ak)))
            occ = (d_ang <= half_w) & (r > rk)
            if np.any(occ):
                sc = (rk + rng.normal(0.0, 0.02, size=int(occ.sum()))) / np.maximum(r[occ], 1e-3)
                Lc[occ] *= sc[:, None]
            for da_ in np.linspace(-half_w, half_w, 5):
                rk_j = rk + float(rng.normal(0.0, 0.015))
                extra.append([rk_j * math.cos(ak + da_), rk_j * math.sin(ak + da_)])
        if extra:
            Lc = np.vstack([Lc, np.asarray(extra, dtype=np.float64)])
        out.append(Lc.astype(np.float32))
    return out


def _make_synthetic_distinct_rooms(tmp_dir):
    pts_a = []
    for s in np.linspace(-4.0, 4.0, 161):
        pts_a.extend([[s, -4.0], [s, 4.0], [-4.0, s], [4.0, s]])
    for px, py in [(-1.8, -1.5), (2.2, -1.2), (1.5, 2.3), (-2.4, 1.9)]:
        for s in np.linspace(-0.35, 0.35, 15):
            pts_a.extend([[px + s, py - 0.35], [px + s, py + 0.35], [px - 0.35, py + s], [px + 0.35, py + s]])
    pa = np.repeat(np.asarray(pts_a, dtype=float), 2, axis=0)
    ga = GridMap.build(pa, res=0.05, min_hits=2)
    path_a = os.path.join(tmp_dir, "synth_square_pillars.npz")
    ga.save(path_a, rmax=np.array(11.5), poses=np.array([[0.0, 0.0, 0.0, 0.0]]))

    pts_b = []
    for s in np.linspace(-3.0, 7.0, 201):
        pts_b.append([s, -3.0])
    for s in np.linspace(-3.0, 1.0, 81):
        pts_b.append([s, 3.0])
    for s in np.linspace(-3.0, 3.0, 121):
        pts_b.append([-3.0, s])
    for s in np.linspace(3.0, 9.0, 121):
        pts_b.append([1.0, s])
    for s in np.linspace(1.0, 7.0, 121):
        pts_b.append([s, 9.0])
    for s in np.linspace(-3.0, 9.0, 241):
        pts_b.append([7.0, s])
    pb = np.repeat(np.asarray(pts_b, dtype=float), 2, axis=0)
    gb = GridMap.build(pb, res=0.05, min_hits=2)
    path_b = os.path.join(tmp_dir, "synth_l_gallery.npz")
    gb.save(path_b, rmax=np.array(11.5), poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
    return path_a, path_b


def _load_real_log140_probes():
    r140 = np.load(_p("data_bench/yaw_study/run140e.npz"))
    m140 = GridMap.load(_p("data_bench/yaw_study/map140_first20.npz"), precompute_tables=False)
    a0, da = float(r140["angle_min"]), float(r140["angle_inc"])
    st4, ek4 = r140["scan_t"], r140["ekf"]
    k4 = int(np.searchsorted(st4, m140.extra["poses"][0, 0] + 2.0))
    scans, ekfs = [], []
    for j in range(4):
        k = k4 + j * 3
        ie = int(np.clip(np.searchsorted(ek4[:, 0], st4[k]), 0, len(ek4) - 1))
        sc = np.nan_to_num(r140["scans"][k].astype(float), nan=0.0)
        L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
        scans.append(L.astype(np.float32))
        ekfs.append((float(ek4[ie, 1]), -float(ek4[ie, 2]), -float(ek4[ie, 7])))
    return scans, ekfs


def _load_real_run1831_probes():
    r18 = np.load(_p("data_bench/flight_20261212_1831/run.npz"))
    sm18 = GridMap.load(_p("data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz"), precompute_tables=False)
    a0, da = float(r18["angle_min"]), float(r18["angle_inc"])
    st18, vio18 = r18["scan_t"], r18["vio"]
    k0 = int(np.searchsorted(st18, sm18.extra["poses"][0, 0]))
    scans, ekfs = [], []
    for j in range(4):
        k = min(len(st18) - 1, k0 + j * 3)
        sc = np.nan_to_num(r18["scans"][k].astype(float), nan=0.0)
        L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
        scans.append(L.astype(np.float32))
        iv = int(np.clip(np.searchsorted(vio18[:, 0], st18[k]), 0, len(vio18) - 1))
        ekfs.append((float(vio18[iv, 1]), float(vio18[iv, 2]), 0.0))
    return scans, ekfs


# ============================================================================
# PROTOTYPE A — SOTA Polar-Visibility & Multi-Scale GM Chamfer Relocalization
# ============================================================================


def sota_scan_metrics(m, L, pose, n_bins=72):
    """Compute SOTA physical & polar-visibility consistency metrics (Python 3.6.9 + NumPy, ~0.12 ms).

    Key physical principle (Millane IROS 2019 / Tipaldi IJRR 2013 / Biber RSS 2005):
      Project both static map occupied cells and live scan beams into 72 5-deg polar bins
      from candidate pose (px, py, yaw), with 3-bin (+-5 deg) neighbor bounds to immunize
      against shallow grazing walls & doorway corners:
        - polar_agree : fraction of mutually observed bins matching within 0.20 m
        - polar_pierce: fraction of mutually observed bins where scan punches > 0.55 m
                        STRAIGHT THROUGH the mapped static wall (wrong-room signature!)
        - polar_short : fraction of mutually observed bins where scan terminates > 0.55 m
                        short of the mapped wall in empty space (smaller-box wrong-room OR clutter)
        - polar_conflict = polar_pierce + polar_short (total bidirectional free-space contradiction;
                        ignores unmapped wings where r_map == inf!)
    """
    L_arr = np.asarray(L, dtype=np.float64)
    n_L = len(L_arr)
    if n_L == 0 or m.nx <= 0 or m.ny <= 0:
        return {
            "n_L": 0, "n_inl10": 0, "n_inl15": 0, "inl10": 0.0, "inl15": 0.0,
            "chamfer_gm": 0.0, "med_res": 1e9, "az_sectors": 0, "oob_frac": 1.0,
            "polar_nb": 0, "polar_agree": 0.0, "polar_pierce": 1.0,
            "polar_short": 0.0, "polar_conflict": 1.0, "polar_miss_env": 1.0,
        }
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = math.cos(pyaw), math.sin(pyaw)
    rx = c * L_arr[:, 0] - s * L_arr[:, 1]
    ry = s * L_arr[:, 0] + c * L_arr[:, 1]
    Wx = rx + px
    Wy = ry + py

    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    dist_flat = getattr(m, "_sota_dist_flat", None)
    if dist_flat is None:
        dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
        m._sota_dist_flat = dist_flat

    fx = np.floor((Wx - ox) * inv_res)
    fy = np.floor((Wy - oy) * inv_res)
    ok = (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
    d = np.full(n_L, 1e9, dtype=np.float64)
    if np.any(ok):
        fi = fy[ok].astype(np.int32) * nx_m + fx[ok].astype(np.int32)
        d[ok] = dist_flat[fi].astype(np.float64)

    m10 = ok & (d < 0.105)
    m15 = ok & (d < 0.155)
    n_inl10 = int(m10.sum())
    n_inl15 = int(m15.sum())
    inl10 = float(n_inl10) / float(n_L)
    inl15 = float(n_inl15) / float(n_L)
    oob_frac = float((~ok).sum()) / float(n_L)

    gm_vals = np.where(ok & (d < 0.50), 1.0 / ((1.0 + (d / 0.10) ** 2) ** 2), 0.0)
    chamfer_gm = float(gm_vals.mean())

    in_band = ok & (d < 0.50)
    med_res = float(np.median(d[in_band])) if int(in_band.sum()) >= 8 else 1e9

    if n_inl15 > 0:
        ang = np.arctan2(L_arr[m15, 1], L_arr[m15, 0])
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 12.0).astype(np.int32) % 12
        az_sectors = int((np.bincount(bins, minlength=12) >= 2).sum())
    else:
        az_sectors = 0

    # Polar bidirectional visibility consistency (72 5-deg bins, 3-bin grazing envelope)
    pts_w = _map_occ_pts(m)
    r_map = np.full(n_bins, np.inf, dtype=np.float64)
    if len(pts_w) > 0:
        dmx = pts_w[:, 0] - px
        dmy = pts_w[:, 1] - py
        # Rotate into robot FLU frame
        bmx = c * dmx + s * dmy
        bmy = -s * dmx + c * dmy
        rm = np.hypot(bmx, bmy)
        okm = (rm >= 0.35) & (rm <= 11.5)
        if np.any(okm):
            am = np.arctan2(bmy[okm], bmx[okm])
            bm = np.floor((am + math.pi) / (2.0 * math.pi) * float(n_bins)).astype(np.int32) % n_bins
            np.minimum.at(r_map, bm, rm[okm])

    rs = np.hypot(L_arr[:, 0], L_arr[:, 1])
    oks = (rs >= 0.35) & (rs <= 11.5)
    r_sc = np.full(n_bins, np.inf, dtype=np.float64)
    if np.any(oks):
        as_ = np.arctan2(L_arr[oks, 1], L_arr[oks, 0])
        bs = np.floor((as_ + math.pi) / (2.0 * math.pi) * float(n_bins)).astype(np.int32) % n_bins
        np.minimum.at(r_sc, bs, rs[oks])

    both = np.isfinite(r_map) & np.isfinite(r_sc)
    nb = int(both.sum())
    if nb >= 8:
        r_map_b = r_map[both]
        r_sc_b = r_sc[both]
        dr = r_sc_b - r_map_b
        r_map_min3 = np.minimum(r_map, np.minimum(np.roll(r_map, 1), np.roll(r_map, -1)))
        r_map_max3 = np.maximum(r_map, np.maximum(np.roll(r_map, 1), np.roll(r_map, -1)))
        polar_agree = float((np.abs(dr) <= 0.20).mean())
        polar_pierce = float((r_sc_b > (r_map_max3[both] + 0.55)).mean())
        polar_short = float((r_sc_b < (r_map_min3[both] - 0.55)).mean())
        polar_conflict = polar_pierce + polar_short
        ok_env = (r_sc_b >= (r_map_min3[both] - 0.22)) & (r_sc_b <= (r_map_max3[both] + 0.22))
        polar_miss_env = 1.0 - float(ok_env.mean())
    else:
        polar_agree = 0.0
        polar_pierce = 1.0
        polar_short = 0.0
        polar_conflict = 1.0
        polar_miss_env = 1.0

    return {
        "n_L": n_L, "n_inl10": n_inl10, "n_inl15": n_inl15,
        "inl10": inl10, "inl15": inl15, "chamfer_gm": chamfer_gm,
        "med_res": med_res, "az_sectors": az_sectors, "oob_frac": oob_frac,
        "polar_nb": nb, "polar_agree": polar_agree, "polar_pierce": polar_pierce,
        "polar_short": polar_short, "polar_conflict": polar_conflict,
        "polar_miss_env": polar_miss_env,
    }


def sota_match_candidates(map_paths, scans_body, ekf_poses, mode="dual_tier",
                          min_pts=24, min_agree=3, peak_c_thr=0.32, icp_fn=None):
    """SOTA cross-flight & clutter-tolerant AutoMap candidate matcher (Python 3.6.9 + NumPy).

    Modes for rigorous ablation:
      - "single_042_plain" : lowered inl10>=0.42 + lxy0>=12, NO polar visibility (shows FP risk!)
      - "polar_pierce_only": inl10>=0.42 + polar_pierce<=0.20 only (kills larger-scan FP)
      - "dual_tier"        : SOTA Dual-Tier Polar-Visibility Gate:
          Tier 1 (High-Inlier Clutter-Tolerant Lock):
            rank==3, lxy0>=12, inl10>=0.60, med_res<=0.055, polar_pierce<=0.24
          Tier 2 (Partial-Overlap Cross-Flight Polar-Consistency Lock):
            rank==3, lxy0>=14, inl10>=0.40, inl15>=0.46, med_res<=0.075, az_sectors>=6,
            polar_nb>=18, polar_agree>=0.52, polar_pierce<=0.18, polar_conflict<=0.21
      - "dual_tier_strict" : Tighter Tier-2 (polar_conflict<=0.18, polar_agree>=0.56, lxy0>=15)
    """
    t0 = time.time()
    if icp_fn is None:
        icp_fn = icp_prod
    K = len(scans_body)
    if K == 0 or not map_paths:
        return {"matched": False, "candidates_checked": 0, "elapsed": time.time() - t0}
    need_agree = min(int(min_agree), K)
    L0 = np.asarray(scans_body[0], dtype=np.float64)
    if len(L0) < min_pts:
        return {"matched": False, "candidates_checked": 0, "elapsed": time.time() - t0}
    step0 = max(1, len(L0) // 120)
    L0_c = L0[::step0]
    ekf_arr = np.asarray(ekf_poses, dtype=np.float64)

    xs_fast = np.arange(-1.5, 1.51, 0.30)
    ys_fast = np.arange(-1.5, 1.51, 0.30)
    yaws_fast = np.radians(np.arange(-20.0, 20.1, 5.0))
    xs_c = np.arange(-2.4, 2.41, 0.40)
    ys_c = np.arange(-2.4, 2.41, 0.40)
    yaws_c = np.radians(np.arange(-180.0, 180.0, 12.0))
    xs_ref = np.array([-0.20, 0.0, 0.20])
    ys_ref = np.array([-0.20, 0.0, 0.20])
    yaws_ref = np.radians(np.array([-6.0, -3.0, 0.0, 3.0, 6.0]))

    best_win = None
    checked = 0

    for path in map_paths:
        try:
            m = GridMap.load(path, precompute_tables=False)
        except Exception:
            continue
        if m.nx == 0 or m.ny == 0 or int(m.occ.sum()) < 40:
            continue
        checked += 1

        anchors = []
        poses_ex = (m.extra or {}).get("poses")
        if poses_ex is not None and len(poses_ex) > 0:
            poses_ex = np.asarray(poses_ex, dtype=np.float64)
            if poses_ex.ndim == 2 and poses_ex.shape[1] >= 4:
                fin_p = np.isfinite(poses_ex[:, 1:4]).all(axis=1)
                valid_p = poses_ex[fin_p, 1:4]
                if len(valid_p) > 0:
                    sub = valid_p[::max(1, len(valid_p) // 120)]
                    anchors.append((float(sub[0, 0]), float(sub[0, 1]), float(sub[0, 2])))
                    dmin = np.hypot(sub[:, 0] - anchors[0][0], sub[:, 1] - anchors[0][1])
                    while len(anchors) < 8:
                        i_far = int(np.argmax(dmin))
                        if float(dmin[i_far]) < 2.8:
                            break
                        ap = (float(sub[i_far, 0]), float(sub[i_far, 1]), float(sub[i_far, 2]))
                        anchors.append(ap)
                        dmin = np.minimum(dmin, np.hypot(sub[:, 0] - ap[0], sub[:, 1] - ap[1]))
        if not anchors:
            oy, ox = np.nonzero(m.occ)
            anchors.append((float(m.origin[0] + (ox.mean() + 0.5) * m.res),
                            float(m.origin[1] + (oy.mean() + 0.5) * m.res), 0.0))

        def _eval_fix(Lk, fx):
            if fx is None or fx["rank"] != 3 or fx["n"] < min_pts:
                return None
            lxy = fx.get("lxy")
            lxy0 = float(lxy[0]) if (lxy is not None and math.isfinite(float(lxy[0]))) else 0.0
            mt = sota_scan_metrics(m, Lk, fx["pose"])
            if mode == "single_042_plain":
                ok_g = (lxy0 >= 12.0 and mt["inl10"] >= 0.42 and mt["inl15"] >= 0.48 and mt["med_res"] <= 0.055)
            elif mode == "polar_pierce_only":
                ok_g = (lxy0 >= 12.0 and mt["inl10"] >= 0.42 and mt["inl15"] >= 0.48
                        and mt["med_res"] <= 0.075 and mt["polar_pierce"] <= 0.20)
            elif mode == "dual_tier_strict":
                tier1 = (mt["inl10"] >= 0.60 and mt["med_res"] <= 0.055 and mt["polar_miss_env"] <= 0.32)
                tier2 = (lxy0 >= 14.0 and mt["inl10"] >= 0.40 and mt["inl15"] >= 0.46
                         and mt["med_res"] <= 0.075 and mt["az_sectors"] >= 6
                         and mt["polar_nb"] >= 18 and mt["polar_agree"] >= 0.53
                         and mt["polar_pierce"] <= 0.18 and mt["polar_miss_env"] <= 0.20)
                ok_g = tier1 or tier2
            else:  # dual_tier (default: SOTA Polar-Envelope Dual-Tier)
                tier1 = (mt["inl10"] >= 0.60 and mt["med_res"] <= 0.055 and mt["polar_miss_env"] <= 0.34)
                tier2 = (lxy0 >= 12.0 and mt["inl10"] >= 0.39 and mt["inl15"] >= 0.45
                         and mt["med_res"] <= 0.080 and mt["az_sectors"] >= 5
                         and mt["polar_nb"] >= 18 and mt["polar_agree"] >= 0.52
                         and mt["polar_pierce"] <= 0.18 and mt["polar_miss_env"] <= 0.21)
                ok_g = tier1 or tier2
            if not ok_g:
                return None
            sc = mt["chamfer_gm"] + 0.40 * mt["inl10"] + 0.25 * mt["polar_agree"] - 2.0 * mt["med_res"] - 0.8 * mt["polar_miss_env"]
            return sc, mt

        def _verify(cands, cur_best):
            if not cands:
                return cur_best, False
            cands.sort(key=lambda x: x[0], reverse=True)
            uniq = []
            for sc0, fx0, mt0 in cands:
                p0 = fx0["pose"]
                if all(math.hypot(p0[0] - q[1]["pose"][0], p0[1] - q[1]["pose"][1]) >= 0.25
                       or abs(_wrap_pi(p0[2] - q[1]["pose"][2])) >= math.radians(8.0) for q in uniq):
                    uniq.append((sc0, fx0, mt0))
                    if len(uniq) >= 4:
                        break
            verified_strong = False
            for sc0, fx0, mt0 in uniq:
                p0 = fx0["pose"]
                dyaw = _wrap_pi(float(p0[2]) - float(ekf_arr[0, 2]))
                c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                tx = float(p0[0]) - (c_d * float(ekf_arr[0, 0]) - s_d * float(ekf_arr[0, 1]))
                ty = float(p0[1]) - (s_d * float(ekf_arr[0, 0]) + c_d * float(ekf_arr[0, 1]))
                agree_scores = [float(sc0)]
                agree_inls = [float(mt0["inl10"])]
                agree_res = [float(mt0["med_res"])]
                agree_conf = [float(mt0["polar_conflict"])]
                for k in range(1, K):
                    Lk = np.asarray(scans_body[k], dtype=np.float64)
                    if len(Lk) < min_pts:
                        continue
                    ek = ekf_arr[k]
                    prx = c_d * float(ek[0]) - s_d * float(ek[1]) + tx
                    pry = s_d * float(ek[0]) + c_d * float(ek[1]) + ty
                    pryaw = _wrap_pi(float(ek[2]) + dyaw)
                    fxk = icp_fn(m, Lk, (prx, pry, pryaw))
                    evk = _eval_fix(Lk, fxk)
                    if evk is None:
                        continue
                    sck, mtk = evk
                    dxy = math.hypot(float(fxk["pose"][0]) - prx, float(fxk["pose"][1]) - pry)
                    da = abs(_wrap_pi(float(fxk["pose"][2]) - pryaw))
                    if dxy > 0.25 or da > math.radians(6.0):
                        continue
                    agree_scores.append(float(sck))
                    agree_inls.append(float(mtk["inl10"]))
                    agree_res.append(float(mtk["med_res"]))
                    agree_conf.append(float(mtk["polar_conflict"]))
                if len(agree_inls) >= need_agree:
                    mean_sc = float(np.mean(agree_scores))
                    mean_inl = float(np.mean(agree_inls))
                    mean_res = float(np.mean(agree_res))
                    mean_conf = float(np.mean(agree_conf))
                    if cur_best is None or mean_sc > cur_best[0]:
                        cur_best = (mean_sc, {
                            "matched": True,
                            "path": path,
                            "pose0": [float(p0[0]), float(p0[1]), float(p0[2])],
                            "match_score": round(mean_inl, 3),
                            "sota_score": round(mean_sc, 3),
                            "mean_res_m": round(mean_res, 4),
                            "mean_polar_conflict": round(mean_conf, 3),
                            "n_agree": len(agree_inls),
                        })
                    if mean_inl >= 0.80 and len(agree_inls) >= K and mean_res <= 0.055:
                        verified_strong = True
                if (cur_best is not None and cur_best[1]["match_score"] >= 0.84
                        and cur_best[1]["n_agree"] >= K and cur_best[1]["mean_res_m"] <= 0.055):
                    verified_strong = True
                    break
            return cur_best, verified_strong

        fast_cands = []
        a0 = anchors[0]
        vol_f, dxf, dyf, angsf = _search_vol(m, L0_c, a0, xs_fast, ys_fast, yaws_fast, sigma=0.20)
        peak_f = float(vol_f.max()) / max(len(L0_c), 1) if vol_f.size > 0 else 0.0
        if vol_f.size > 0 and peak_f >= peak_c_thr:
            Mf = len(dxf)
            flat_f = vol_f.ravel()
            top_f = np.argsort(flat_f)[-min(len(flat_f), 32):][::-1]
            picked_f = []
            for fi in top_f:
                ia, im = int(fi // Mf), int(fi % Mf)
                cx_, cy_, ca_ = float(dxf[im]), float(dyf[im]), float(angsf[ia])
                if all(abs(cx_ - px_) >= 0.40 or abs(cy_ - py_) >= 0.40
                       or abs(_wrap_pi(ca_ - pa_)) >= math.radians(10.0) for px_, py_, pa_ in picked_f):
                    picked_f.append((cx_, cy_, ca_))
                    if len(picked_f) >= 4:
                        break
            for cx_, cy_, ca_ in picked_f:
                fx0 = icp_fn(m, L0, (cx_, cy_, ca_))
                ev0 = _eval_fix(L0, fx0)
                if ev0 is not None:
                    fast_cands.append((ev0[0], fx0, ev0[1]))

        best_win, fast_verified = _verify(fast_cands, best_win)
        if not fast_verified:
            cand_fixes = []
            for anc in anchors:
                vol, dx, dy, angs = _search_vol(m, L0_c, anc, xs_c, ys_c, yaws_c, sigma=0.25)
                if vol.size == 0 or (float(vol.max()) / max(len(L0_c), 1)) < peak_c_thr:
                    continue
                M = len(dx)
                flat = vol.ravel()
                topk = 8
                cand_n = min(len(flat), 160)
                top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
                top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
                picked = []
                for fi in top_idx:
                    ia, im = int(fi // M), int(fi % M)
                    cx_, cy_, ca_ = float(dx[im]), float(dy[im]), float(angs[ia])
                    if all(abs(cx_ - px_) >= 0.45 or abs(cy_ - py_) >= 0.45
                           or abs(_wrap_pi(ca_ - pa_)) >= math.radians(15.0) for px_, py_, pa_ in picked):
                        picked.append((cx_, cy_, ca_))
                        if len(picked) >= topk:
                            break
                for cx_, cy_, ca_ in picked:
                    p_seed = (cx_, cy_, ca_)
                    vr, dxr, dyr, angsr = _search_vol(m, L0_c, p_seed, xs_ref, ys_ref, yaws_ref, sigma=0.14)
                    if vr.size > 0:
                        fr = int(np.argmax(vr))
                        iar, imr = int(fr // len(dxr)), int(fr % len(dxr))
                        p_seed = (float(dxr[imr]), float(dyr[imr]), float(angsr[iar]))
                    fx0 = icp_fn(m, L0, p_seed)
                    ev0 = _eval_fix(L0, fx0)
                    if ev0 is not None:
                        cand_fixes.append((ev0[0], fx0, ev0[1]))
            best_win, _ = _verify(cand_fixes, best_win)

        if (best_win is not None and best_win[1]["match_score"] >= 0.84
                and best_win[1]["n_agree"] >= K and best_win[1]["mean_res_m"] <= 0.055):
            break

    if best_win is None:
        return {"matched": False, "candidates_checked": checked, "elapsed": time.time() - t0}
    out = dict(best_win[1])
    out["candidates_checked"] = checked
    out["elapsed"] = time.time() - t0
    return out


# ============================================================================
# PROTOTYPE B — SOTA Degeneracy-Aware Robust 2D ICP
# ============================================================================


class KissAdaptiveThreshold(object):
    """KISS-ICP (Vizzo et al., RA-L 2023) adaptive sigma_t with 5 cm grid quantization floor (k_min=0.08 m)."""

    def __init__(self, initial_sigma=0.25, min_motion_th=0.05, r_eff=3.0,
                 sigma_min=0.12, sigma_max=0.50, k_min=0.08, k_max=0.14):
        self.initial_sigma = float(initial_sigma)
        self.min_motion_th = float(min_motion_th)
        self.r_eff = float(r_eff)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.model_sse = 0.0
        self.num_samples = 0

    def sigma(self):
        if self.num_samples < 1:
            return self.initial_sigma
        s = math.sqrt(self.model_sse / float(self.num_samples))
        return max(self.sigma_min, min(self.sigma_max, s))

    def gate_and_kernel(self):
        sig = self.sigma()
        tau = max(0.22, min(0.80, 3.0 * sig))
        k_gm = max(self.k_min, min(self.k_max, sig / 3.0))
        return tau, k_gm

    def update(self, prior, pose):
        dxy = math.hypot(float(pose[0]) - float(prior[0]), float(pose[1]) - float(prior[1]))
        da = abs(_wrap_pi(float(pose[2]) - float(prior[2])))
        delta = dxy + 2.0 * self.r_eff * math.sin(0.5 * da)
        if delta > self.min_motion_th:
            self.model_sse += delta * delta
            self.num_samples += 1


def _solve_constrained_3x3(H, g, u_cur, C_rows, damp_dirs=None, damp_alpha=0.0):
    """Exact closed-form equality-constrained 3x3 Gauss-Newton step (Python 3.6.9)."""
    H_reg = H.copy()
    g_reg = g.copy()
    if damp_dirs and damp_alpha > 0.0:
        for vd in damp_dirs:
            H_reg = H_reg + damp_alpha * np.outer(vd, vd)
            g_reg = g_reg + damp_alpha * (float(np.dot(vd, u_cur)) * vd)

    k_c = len(C_rows)
    if k_c >= 3:
        return -u_cur.copy()
    if k_c == 0:
        try:
            return -np.linalg.solve(H_reg + 1e-6 * np.eye(3), g_reg)
        except np.linalg.LinAlgError:
            return np.zeros(3, dtype=np.float64)

    C_list = []
    for row in C_rows:
        v = np.asarray(row, dtype=np.float64).copy()
        for q in C_list:
            v = v - float(np.dot(v, q)) * q
        nv = float(np.linalg.norm(v))
        if nv > 1e-9:
            C_list.append(v / nv)
    k_c = len(C_list)
    if k_c == 0:
        try:
            return -np.linalg.solve(H_reg + 1e-6 * np.eye(3), g_reg)
        except np.linalg.LinAlgError:
            return np.zeros(3, dtype=np.float64)
    if k_c >= 3:
        return -u_cur.copy()

    C = np.vstack(C_list)
    du0 = -(C.T @ (C @ u_cur))

    Z_cols = []
    for basis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        v = basis.copy()
        for q in C_list:
            v = v - float(np.dot(v, q)) * q
        for z in Z_cols:
            v = v - float(np.dot(v, z)) * z
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            Z_cols.append(v / nv)
            if len(Z_cols) == 3 - k_c:
                break
    if not Z_cols:
        return du0
    Z = np.column_stack(Z_cols)
    H_z = Z.T @ H_reg @ Z + 1e-6 * np.eye(Z.shape[1])
    g_z = Z.T @ (g_reg + H_reg @ du0)
    try:
        z_sol = -np.linalg.solve(H_z, g_z)
    except np.linalg.LinAlgError:
        z_sol = np.zeros(Z.shape[1], dtype=np.float64)
    return du0 + Z @ z_sol


def icp_sota(m, L, prior, mode="hybrid_kiss_xicp", iters=15, gate=0.5, c=0.1,
             sigma_r=0.03, l_char=1.4, min_pts=16, kiss_tracker=None):
    """Unified SOTA 2D ICP prototype supporting 5 variants (Python 3.6.9 + NumPy):

      mode="kiss_gm_stateless": Drop-in stateless annealed Geman-McClure (k=0.085 m)
      mode="kiss_gm_adapt"    : KISS-ICP (Vizzo RA-L 2023) GM + online adaptive sigma_t
      mode="zhang_remap"      : Zhang/Kaess/Singh (ICRA 2016) prior-anchored solution remapping
      mode="xicp_localiz"     : X-ICP (Tuna T-RO 2023) absolute strong-alignment localizability + QP
      mode="hybrid_kiss_xicp" : Geman-McClure + X-ICP localizability & constrained partial-DoF QP
    """
    if m.nx <= 0 or m.ny <= 0 or m.res <= 0.0 or len(L) == 0 or int(iters) < 1 or float(l_char) <= 0.0:
        return None
    L = np.asarray(L, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] < 2:
        return None
    fin = np.isfinite(L[:, 0]) & np.isfinite(L[:, 1])
    if not fin.all():
        L = L[fin]
    n_L = len(L)
    if n_L < min_pts:
        return None
    p0x, p0y, p0yaw = float(prior[0]), float(prior[1]), float(prior[2])
    if not (math.isfinite(p0x) and math.isfinite(p0y) and math.isfinite(p0yaw)):
        return None
    px, py, pyaw = p0x, p0y, p0yaw

    Lx = np.ascontiguousarray(L[:, 0])
    Ly = np.ascontiguousarray(L[:, 1])
    dist_flat, oid_flat, qx_t, qy_t, nx_t, ny_t, nok_t, nnx_t, nny_t, lu_t = _icp_cache(m)
    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    inv_l = 1.0 / float(l_char)
    twopi = 2.0 * math.pi

    use_gm = mode in ("kiss_gm_stateless", "kiss_gm_adapt", "hybrid_kiss_xicp", "gnc_gm_zhang")
    use_gnc = mode == "gnc_gm_zhang"
    use_zhang = mode in ("zhang_remap", "gnc_gm_zhang")
    use_xicp = mode in ("xicp_localiz", "hybrid_kiss_xicp")

    if mode in ("kiss_gm_adapt", "hybrid_kiss_xicp") and kiss_tracker is not None:
        gate_cur, k_target = kiss_tracker.gate_and_kernel()
        gate_min = 0.20
    else:
        gate_cur = float(gate)
        gate_min = 0.20
        k_target = 0.085 if use_gm else float(c)

    thr = 5.0
    cols = None
    h00 = h01 = h02 = h11 = h12 = h22 = 0.0
    n_use = 0
    loc_state = ("full", "full", "full")
    vt0_last = np.array([1.0, 0.0], dtype=np.float64)
    vt1_last = np.array([0.0, 1.0], dtype=np.float64)
    L_strong_last = (0.0, 0.0, 0.0)
    prev_step = 1.0
    gnc_gm_iters = 0

    for it in range(int(iters)):
        cs, sn = math.cos(pyaw), math.sin(pyaw)
        relx = cs * Lx - sn * Ly
        rely = sn * Lx + cs * Ly
        Wx = relx + px
        Wy = rely + py
        fx = np.floor((Wx - ox) * inv_res)
        fy = np.floor((Wy - oy) * inv_res)
        ok = (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
        if not ok.all():
            ix_ok = fx[ok].astype(np.int32)
            iy_ok = fy[ok].astype(np.int32)
            fi_ok = iy_ok * nx_m + ix_ok
            use_sub = dist_flat[fi_ok] < gate_cur
            n_use = int(use_sub.sum())
            if n_use < min_pts:
                return None
            idx_ok = np.nonzero(ok)[0][use_sub]
            oid = oid_flat[fi_ok[use_sub]]
            Wux, Wuy = Wx[idx_ok], Wy[idx_ok]
            relux, reluy = relx[idx_ok], rely[idx_ok]
        else:
            fi_ok = fy.astype(np.int32) * nx_m + fx.astype(np.int32)
            use_sub = dist_flat[fi_ok] < gate_cur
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

        # Step-gated Graduated Non-Convexity (Yang et al., RA-L 2020): stay in wide-basin Cauchy
        # until coarse alignment enters the basin (prev_step <= 0.015 m and gate_cur <= 0.26 m),
        # then graduate to sharp Geman-McClure (k=0.085 m) for final polishing!
        if use_gnc:
            gm_active = (gnc_gm_iters > 0) or (it >= 3 and gate_cur <= 0.26 and prev_step <= 0.015)
        else:
            gm_active = use_gm
        if gm_active and use_gnc:
            gnc_gm_iters += 1
        if gm_active:
            if (not use_gnc) and it < 2:
                c_it = max(k_target, 0.50 * gate_cur, 0.16)
            elif (not use_gnc) and it == 2:
                c_it = max(k_target, 0.35 * gate_cur, 0.11)
            else:
                c_it = max(k_target, 0.085)
        else:
            c_it = max(float(c), 0.4 * gate_cur, 1e-4)
        inv_c2 = 1.0 / (c_it * c_it)

        h00 = h01 = h02 = h11 = h12 = h22 = 0.0
        g0 = g1 = g2 = 0.0
        w_pts = 0.0
        n_lu = int(lu.sum())

        nlx = nly = wl = rellx = relly = None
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
            denom = 1.0 + rl * rl * inv_c2
            wl = (1.0 / (denom * denom)) if gm_active else (1.0 / denom)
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
        w_pp_sum = 0.0
        if n_pp:
            if n_lu == 0:
                r0, r1 = dWx, dWy
                relpx, relpy = relux, reluy
            else:
                pp = ~lu
                r0, r1 = dWx[pp], dWy[pp]
                relpx, relpy = relux[pp], reluy[pp]
            d0 = 1.0 + r0 * r0 * inv_c2
            d1 = 1.0 + r1 * r1 * inv_c2
            if gm_active:
                w0 = 1.0 / (d0 * d0)
                w1 = 1.0 / (d1 * d1)
            else:
                w0 = 1.0 / d0
                w1 = 1.0 / d1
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
            w_pp_sum = 0.5 * (sw0 + sw1)
            w_pts += w_pp_sum

        thr = max(5.0, 0.10 * w_pts)
        cols = _eigh3_sym(h00, h01, h02, h11, h12, h22)
        u_cur = np.array([px - p0x, py - p0y, _wrap_pi(pyaw - p0yaw) * float(l_char)], dtype=np.float64)

        if use_xicp:
            # X-ICP (Tuna et al., T-RO 2023): absolute strong-alignment contribution counts!
            # Uses line-only H_tt_line for principal corridor axes so scattered point-to-point
            # clutter near walls cannot distort wall eigenvectors or fake rank-3!
            if n_lu >= 12:
                nn_norm = np.hypot(nlx, nly)
                ok_nn = nn_norm > 0.5
                unx = np.where(ok_nn, nlx / np.where(ok_nn, nn_norm, 1.0), 0.0)
                uny = np.where(ok_nn, nly / np.where(ok_nn, nn_norm, 1.0), 0.0)
                hl00 = float(np.dot(wl * unx, unx))
                hl01 = float(np.dot(wl * unx, uny))
                hl11 = float(np.dot(wl * uny, uny))
            else:
                hl00, hl01, hl11 = h00, h01, h11
                unx = uny = None
            tr2 = hl00 + hl11
            disc2 = math.sqrt(max(0.0, (hl00 - hl11) * (hl00 - hl11) + 4.0 * hl01 * hl01))
            lxy1_i = 0.5 * (tr2 + disc2)
            dx_, dy_ = hl01, lxy1_i - hl00
            if math.hypot(dx_, dy_) < 1e-12:
                dx_, dy_ = lxy1_i - hl11, hl01
            dn_ = math.hypot(dx_, dy_)
            vt1 = np.array([dx_ / dn_, dy_ / dn_], dtype=np.float64) if dn_ >= 1e-12 else np.array([1.0, 0.0])
            vt0 = np.array([-vt1[1], vt1[0]], dtype=np.float64)
            vt0_last, vt1_last = vt0, vt1

            # Per-correspondence strong alignment (>= cos(45 deg) = 0.7071)
            # Point-to-point clutter/corners capped at 0.25x so 10 clutter pts in a corridor cannot spoof a wall!
            pp_c = 0.25 * w_pp_sum
            if n_lu >= 12 and unx is not None:
                a0 = np.abs(unx * vt0[0] + uny * vt0[1])
                a1 = np.abs(unx * vt1[0] + uny * vt1[1])
                L_t0 = float(np.sum(wl[a0 >= 0.7071] * a0[a0 >= 0.7071])) + pp_c
                L_t1 = float(np.sum(wl[a1 >= 0.7071] * a1[a1 >= 0.7071])) + pp_c
                r_rel = np.maximum(np.hypot(rellx, relly), 0.5)
                tau_unit = np.abs(-relly * unx + rellx * uny) / r_rel
                L_rot = float(np.sum(wl[tau_unit >= 0.25] * tau_unit[tau_unit >= 0.25])) + 0.5 * pp_c
            else:
                L_t0 = w_pp_sum
                L_t1 = w_pp_sum
                L_rot = w_pp_sum

            lam0_3, v0x_3, v0y_3, v0z_3 = cols[0]
            vn_xy = math.hypot(v0x_3, v0y_3)
            rot_null_dom = (lam0_3 < thr) and (abs(v0z_3) >= 0.50 or (vn_xy > 1e-6 and (abs(v0z_3) * inv_l / vn_xy) >= 0.30))

            # Absolute effective-beam thresholds (Tuna T-RO 2023): immune to large-scan ratio distortion!
            k_none_t = 4.5
            k_part_t = 8.0
            k_none_r = 4.0
            k_part_r = 7.0

            def _tier(val, kn, kp):
                if val < kn:
                    return "none"
                if val < kp:
                    return "partial"
                return "full"

            st0 = _tier(L_t0, k_none_t, k_part_t)
            st1 = _tier(L_t1, k_none_t, k_part_t)
            str_ = "none" if rot_null_dom else _tier(L_rot, k_none_r, k_part_r)
            loc_state = (st0, st1, str_)
            L_strong_last = (L_t0, L_t1, L_rot)

            C_rows = []
            damp_dirs = []
            if st0 == "none":
                C_rows.append(np.array([vt0[0], vt0[1], 0.0], dtype=np.float64))
            elif st0 == "partial":
                damp_dirs.append(np.array([vt0[0], vt0[1], 0.0], dtype=np.float64))
            if st1 == "none":
                C_rows.append(np.array([vt1[0], vt1[1], 0.0], dtype=np.float64))
            elif st1 == "partial":
                damp_dirs.append(np.array([vt1[0], vt1[1], 0.0], dtype=np.float64))
            if str_ == "none":
                if rot_null_dom:
                    C_rows.append(np.array([v0x_3, v0y_3, v0z_3], dtype=np.float64))
                else:
                    C_rows.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
            elif str_ == "partial":
                damp_dirs.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))

            H_mat = np.array([[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]], dtype=np.float64)
            g_vec = np.array([g0, g1, g2], dtype=np.float64)
            du = _solve_constrained_3x3(H_mat, g_vec, u_cur, C_rows, damp_dirs=damp_dirs, damp_alpha=2.5)
            s0, s1, s2 = float(du[0]), float(du[1]), float(du[2])
        elif use_zhang:
            # Zhang, Kaess & Singh (ICRA 2016) Solution Remapping anchored to x_prior:
            u_rem = np.zeros(3, dtype=np.float64)
            for lm, vx, vy, vz in cols:
                if lm >= thr:
                    v = np.array([vx, vy, vz], dtype=np.float64)
                    fac = (vx * g0 + vy * g1 + vz * g2) / lm
                    u_rem += float(np.dot(v, u_cur - v * fac)) * v
            du = u_rem - u_cur
            s0, s1, s2 = float(du[0]), float(du[1]), float(du[2])
        else:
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
        prev_step = math.hypot(s0, s1)
        gate_cur = gate_min if gate_cur * 0.7 < gate_min else gate_cur * 0.7
        if (not use_gnc or gnc_gm_iters >= 2) and prev_step < 1e-3 and abs(st2) < 1e-4:
            break

    cs, sn = math.cos(pyaw), math.sin(pyaw)
    fx = np.floor((cs * Lx - sn * Ly + px - ox) * inv_res)
    fy = np.floor((sn * Lx + cs * Ly + py - oy) * inv_res)
    ok = (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
    fi = fy[ok].astype(np.int32) * nx_m + fx[ok].astype(np.int32)
    inl = float((dist_flat[fi] < 0.105).sum()) / float(n_L)

    lam = np.array([cols[0][0], cols[1][0], cols[2][0]], dtype=np.float64)
    V = np.array([
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
        [cols[0][3], cols[1][3], cols[2][3]],
    ], dtype=np.float64)
    tr2 = h00 + h11
    disc2 = math.sqrt(max(0.0, (h00 - h11) * (h00 - h11) + 4.0 * h01 * h01))
    lxy = np.array([0.5 * (tr2 - disc2), 0.5 * (tr2 + disc2)], dtype=np.float64)

    if use_xicp:
        n_none = sum(1 for st_ in loc_state if st_ == "none")
        rank_out = max(0, 3 - n_none)
        if loc_state[0] == "none" and loc_state[1] != "none" and loc_state[2] != "none":
            u_perp_out = vt1_last.copy()
        elif loc_state[1] == "none" and loc_state[0] != "none" and loc_state[2] != "none":
            u_perp_out = vt0_last.copy()
        else:
            u_perp_out = None
    else:
        rank_out = int((lam >= thr).sum())
        u_perp_out = None
        if rank_out == 2 and lxy[1] >= thr and abs(V[2, 0]) < 0.5:
            v0x, v0y = float(V[0, 0]), float(V[1, 0])
            vn = math.hypot(v0x, v0y)
            if vn > 1e-6 and (abs(float(V[2, 0])) * inv_l / vn) < 0.30:
                ux, uy = -v0y / vn, v0x / vn
                if (ux * (h00 * ux + h01 * uy) + uy * (h01 * ux + h11 * uy)) >= thr:
                    u_perp_out = np.array([ux, uy], dtype=np.float64)

    var_s = np.where(lam >= thr, sigma_r ** 2 * 2.5, 1e4)
    scale_vec = np.array([1.0, 1.0, inv_l])
    cov_s = (V * var_s) @ V.T
    cov = (cov_s * scale_vec[:, None]) * scale_vec[None, :]
    pose_out = np.array([px, py, pyaw], dtype=np.float64)

    if mode in ("kiss_gm_adapt", "hybrid_kiss_xicp") and kiss_tracker is not None and rank_out >= 2 and inl >= 0.55:
        kiss_tracker.update(prior, pose_out)

    return {
        "pose": pose_out, "cov": cov, "n": n_use, "inl": inl, "rank": rank_out,
        "lam": lam, "u_perp": u_perp_out, "lxy": lxy, "thr": thr,
        "loc_state": loc_state, "L_strong": L_strong_last,
    }


# ============================================================================
# PROTOTYPE C — Cartographer (Hess ICRA 2016) / Olson (ICRA 2009) B&B
# ============================================================================


class BnBPyramid(object):
    """PrecomputationGrid2D max-pooled pyramid via O(H*N) dyadic max-doubling (Python 3.6.9)."""

    def __init__(self, m, sigma=0.20, max_depth=5):
        t0 = time.time()
        self.origin = np.asarray(m.origin, dtype=np.float64)
        self.res = float(m.res)
        self.inv_res = 1.0 / self.res
        self.nx = int(m.nx)
        self.ny = int(m.ny)
        self.sigma = float(sigma)
        self.max_depth = int(max_depth)
        self.pad = 1 << self.max_depth
        self.ny_p = self.ny + 2 * self.pad
        self.nx_p = self.nx + 2 * self.pad
        self.oob_idx = self.ny_p * self.nx_p

        base = np.exp(-0.5 * (m.dist.astype(np.float32) / np.float32(sigma)) ** 2)
        g_pad = np.zeros((self.ny_p, self.nx_p), dtype=np.float32)
        g_pad[self.pad:self.pad + self.ny, self.pad:self.pad + self.nx] = base

        self.levels_flat = []
        cur = g_pad
        for h in range(self.max_depth + 1):
            flat = np.empty(self.oob_idx + 1, dtype=np.float32)
            flat[:-1] = cur.ravel()
            flat[-1] = 0.0
            self.levels_flat.append(flat)
            if h < self.max_depth:
                step = 1 << h
                tmp = cur.copy()
                tmp[:, :-step] = np.maximum(cur[:, :-step], cur[:, step:])
                nxt = tmp.copy()
                nxt[:-step, :] = np.maximum(tmp[:-step, :], tmp[step:, :])
                cur = nxt
        self.build_ms = (time.time() - t0) * 1e3
        self.ram_kb = sum(a.nbytes for a in self.levels_flat) / 1024.0


def _bnb_precompute_scans(pyr, L, angs):
    Lx = np.ascontiguousarray(L[:, 0], dtype=np.float64)
    Ly = np.ascontiguousarray(L[:, 1], dtype=np.float64)
    ca = np.cos(angs)[:, None]
    sa = np.sin(angs)[:, None]
    rx = ca * Lx[None, :] - sa * Ly[None, :]
    ry = sa * Lx[None, :] + ca * Ly[None, :]
    return np.floor(rx * pyr.inv_res).astype(np.int32), np.floor(ry * pyr.inv_res).astype(np.int32)


def _bnb_score_nodes(pyr, h, ix_pts, iy_pts, ia_arr, bx_arr, by_arr):
    px = ix_pts[ia_arr] + bx_arr[:, None]
    py = iy_pts[ia_arr] + by_arr[:, None]
    ok = (px >= 0) & (px < pyr.nx_p) & (py >= 0) & (py < pyr.ny_p)
    flat_idx = np.where(ok, py * pyr.nx_p + px, pyr.oob_idx)
    return pyr.levels_flat[h][flat_idx].sum(axis=1)


def bnb_search_batched(pyr, L, prior, xy=2.4, yaw_deg=180.0, ang_step_deg=None,
                       h_leaf=1, h_root=None, min_score_frac=0.35, k_probe=16):
    """Exact Vectorized Frontier Branch-and-Bound 2D Correlative Scan Matcher (Python 3.6.9)."""
    t0 = time.time()
    L = np.asarray(L, dtype=np.float64)
    n_pts = len(L)
    if n_pts == 0:
        return None
    leaf_res = float(1 << h_leaf) * pyr.res
    if ang_step_deg is None:
        d_max = min(8.0, max(1.5, float(np.hypot(L[:, 0], L[:, 1]).max())))
        cos_v = max(-1.0, min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)))
        ang_step_rad = max(math.radians(1.0), min(math.radians(6.0), math.acos(cos_v)))
    else:
        ang_step_rad = math.radians(float(ang_step_deg))

    y_rad = math.radians(float(yaw_deg))
    if float(yaw_deg) >= 179.9:
        n_ang = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    else:
        n_half = max(1, int(math.ceil(y_rad / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-n_half * ang_step_rad, n_half * ang_step_rad, 2 * n_half + 1)

    ix_pts, iy_pts = _bnb_precompute_scans(pyr, L, angs)
    cx0 = int(math.floor((float(prior[0]) - pyr.origin[0]) * pyr.inv_res)) + pyr.pad
    cy0 = int(math.floor((float(prior[1]) - pyr.origin[1]) * pyr.inv_res)) + pyr.pad
    rad_cells = int(math.ceil(float(xy) * pyr.inv_res))
    H = pyr.max_depth if h_root is None else min(int(h_root), pyr.max_depth)
    step_H = 1 << H
    xs_root = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_root, ys_root, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_xy = len(bx_1)
    n_a = len(angs)

    ia_f = np.repeat(np.arange(n_a, dtype=np.int32), n_xy)
    bx_f = np.tile(bx_1, n_a)
    by_f = np.tile(by_1, n_a)

    leaf_step = 1 << h_leaf
    total_leaf_grid = int(n_a * (len(xs_root) * (step_H // leaf_step)) * (len(ys_root) * (step_H // leaf_step)))
    nodes_eval = 0
    best_score = float(min_score_frac) * float(n_pts)
    best_node = None

    for h in range(H, h_leaf - 1, -1):
        if len(ia_f) == 0:
            break
        scores = _bnb_score_nodes(pyr, h, ix_pts, iy_pts, ia_f, bx_f, by_f)
        nodes_eval += len(ia_f)
        if h == h_leaf:
            im = int(np.argmax(scores))
            sc_m = float(scores[im])
            if sc_m >= best_score:
                best_score = sc_m
                best_node = (int(ia_f[im]), int(bx_f[im]), int(by_f[im]))
            break

        kp = min(int(k_probe), len(scores))
        if kp > 0:
            top_k = np.argpartition(scores, -kp)[-kp:] if kp < len(scores) else np.arange(len(scores))
            mid_off = max(0, (1 << (h - 1)) - (1 << h_leaf))
            sc_lb = _bnb_score_nodes(pyr, h_leaf, ix_pts, iy_pts,
                                     ia_f[top_k], bx_f[top_k] + mid_off, by_f[top_k] + mid_off)
            nodes_eval += len(top_k)
            j_lb = int(np.argmax(sc_lb))
            if float(sc_lb[j_lb]) > best_score:
                best_score = float(sc_lb[j_lb])
                tk = int(top_k[j_lb])
                best_node = (int(ia_f[tk]), int(bx_f[tk] + mid_off), int(by_f[tk] + mid_off))

        keep = scores >= (best_score - 1e-5)
        if not np.any(keep):
            ia_f = ia_f[:0]
            break
        ia_k, bx_k, by_k = ia_f[keep], bx_f[keep], by_f[keep]
        half = 1 << (h - 1)
        ia_f = np.concatenate([ia_k, ia_k, ia_k, ia_k])
        bx_f = np.concatenate([bx_k, bx_k + half, bx_k, bx_k + half])
        by_f = np.concatenate([by_k, by_k, by_k + half, by_k + half])

    elapsed_ms = (time.time() - t0) * 1e3
    if best_node is None:
        return {
            "pose": np.array(prior, dtype=np.float64), "score": 0.0, "matched": False,
            "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
            "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
            "n_angles": n_a,
        }
    ia_b, bx_b, by_b = best_node
    half_leaf = 0.5 * float(1 << h_leaf)
    wx = pyr.origin[0] + (float(bx_b - pyr.pad) + half_leaf) * pyr.res
    wy = pyr.origin[1] + (float(by_b - pyr.pad) + half_leaf) * pyr.res
    return {
        "pose": np.array([wx, wy, _wrap_pi(angs[ia_b])], dtype=np.float64),
        "score": float(best_score) / float(n_pts), "matched": True,
        "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
        "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
        "n_angles": n_a,
    }


def bnb_search_dfs(pyr, L, prior, xy=2.4, yaw_deg=180.0, ang_step_deg=None,
                   h_leaf=1, h_root=None, min_score_frac=0.35):
    """Faithful Cartographer Algorithm 2 (Hess et al., ICRA 2016) DFS B&B."""
    t0 = time.time()
    L = np.asarray(L, dtype=np.float64)
    n_pts = len(L)
    if n_pts == 0:
        return None
    leaf_res = float(1 << h_leaf) * pyr.res
    if ang_step_deg is None:
        d_max = min(8.0, max(1.5, float(np.hypot(L[:, 0], L[:, 1]).max())))
        cos_v = max(-1.0, min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)))
        ang_step_rad = max(math.radians(1.0), min(math.radians(6.0), math.acos(cos_v)))
    else:
        ang_step_rad = math.radians(float(ang_step_deg))

    y_rad = math.radians(float(yaw_deg))
    if float(yaw_deg) >= 179.9:
        n_ang = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    else:
        n_half = max(1, int(math.ceil(y_rad / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-n_half * ang_step_rad, n_half * ang_step_rad, 2 * n_half + 1)

    ix_pts, iy_pts = _bnb_precompute_scans(pyr, L, angs)
    cx0 = int(math.floor((float(prior[0]) - pyr.origin[0]) * pyr.inv_res)) + pyr.pad
    cy0 = int(math.floor((float(prior[1]) - pyr.origin[1]) * pyr.inv_res)) + pyr.pad
    rad_cells = int(math.ceil(float(xy) * pyr.inv_res))
    H = pyr.max_depth if h_root is None else min(int(h_root), pyr.max_depth)
    step_H = 1 << H
    xs_root = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_root, ys_root, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_xy = len(bx_1)
    n_a = len(angs)
    leaf_step = 1 << h_leaf
    total_leaf_grid = int(n_a * (len(xs_root) * (step_H // leaf_step)) * (len(ys_root) * (step_H // leaf_step)))

    ia_r = np.repeat(np.arange(n_a, dtype=np.int32), n_xy)
    bx_r = np.tile(bx_1, n_a)
    by_r = np.tile(by_1, n_a)
    sc_r = _bnb_score_nodes(pyr, H, ix_pts, iy_pts, ia_r, bx_r, by_r)
    nodes_eval = len(ia_r)

    best_score = float(min_score_frac) * float(n_pts)
    best_node = None
    order = np.argsort(sc_r)[::-1]
    nx_p, ny_p, oob_idx = pyr.nx_p, pyr.ny_p, pyr.oob_idx
    levels_flat = pyr.levels_flat

    stack = []
    for idx in order:
        sc = float(sc_r[idx])
        if sc <= best_score:
            break
        stack.append((sc, H, int(ia_r[idx]), int(bx_r[idx]), int(by_r[idx])))
    stack.reverse()

    dx4 = np.array([0, 1, 0, 1], dtype=np.int32)
    dy4 = np.array([0, 0, 1, 1], dtype=np.int32)

    while stack:
        sc_ub, h, ia, bx, by = stack.pop()
        if sc_ub <= best_score + 1e-6:
            continue
        if h == h_leaf:
            best_score = sc_ub
            best_node = (ia, bx, by)
            continue
        h_next = h - 1
        half = 1 << h_next
        cbx = bx + dx4 * half
        cby = by + dy4 * half
        px = ix_pts[ia][None, :] + cbx[:, None]
        py = iy_pts[ia][None, :] + cby[:, None]
        ok = (px >= 0) & (px < nx_p) & (py >= 0) & (py < ny_p)
        fidx = np.where(ok, py * nx_p + px, oob_idx)
        csc = levels_flat[h_next][fidx].sum(axis=1)
        nodes_eval += 4
        for j in np.argsort(csc):
            sj = float(csc[j])
            if sj > best_score + 1e-6:
                stack.append((sj, h_next, ia, int(cbx[j]), int(cby[j])))

    elapsed_ms = (time.time() - t0) * 1e3
    if best_node is None:
        return {
            "pose": np.array(prior, dtype=np.float64), "score": 0.0, "matched": False,
            "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
            "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
            "n_angles": n_a,
        }
    ia_b, bx_b, by_b = best_node
    half_leaf = 0.5 * float(1 << h_leaf)
    wx = pyr.origin[0] + (float(bx_b - pyr.pad) + half_leaf) * pyr.res
    wy = pyr.origin[1] + (float(by_b - pyr.pad) + half_leaf) * pyr.res
    return {
        "pose": np.array([wx, wy, _wrap_pi(angs[ia_b])], dtype=np.float64),
        "score": float(best_score) / float(n_pts), "matched": True,
        "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
        "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
        "n_angles": n_a,
    }


# ============================================================================
# BENCHMARK A — Cross-Flight Warm-Start, ROC & Dynamic Clutter
# ============================================================================


def run_track_a(tmp_dir):
    dec16_paths = {
        "m_0754": _p("data_bench/jetson_20261216_2/auto_map_20261216_075409.npz"),
        "m_0854": _p("data_bench/jetson_20261216_3/auto_map_20261216_085451.npz"),
        "fc4":    _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
        "fc7":    _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
    }
    dec16_maps = {k: GridMap.load(v, precompute_tables=False) for k, v in dec16_paths.items()}
    synth_sq, synth_l = _make_synthetic_distinct_rooms(tmp_dir)
    distinct_maps = {
        "sim_map1": _p("data_bench/sim_lidar/map1_truth.npz"),
        "synth_sq": synth_sq,
        "synth_l":  synth_l,
        "log140":   _p("data_bench/yaw_study/map140_first20.npz"),
    }
    probes_dec16 = {k: _build_probes_from_map(g, n_rays=180) for k, g in dec16_maps.items()}
    probes_dist = {k: _build_probes_from_map(GridMap.load(v, precompute_tables=False), n_rays=180)
                   for k, v in distinct_maps.items()}

    diag_same = {}
    for a in dec16_paths:
        sc_a, ek_a = probes_dec16[a]
        for b, gb in dec16_maps.items():
            if a == b:
                continue
            fx = icp_prod(gb, sc_a[0], ek_a[0])
            if fx is not None:
                mt = sota_scan_metrics(gb, sc_a[0], fx["pose"])
                diag_same["%s->%s" % (a, b)] = {
                    "lxy0": _r(float(fx["lxy"][0]), 1),
                    "inl10": _r(mt["inl10"], 3),
                    "inl15": _r(mt["inl15"], 3),
                    "med_cm": _r(mt["med_res"] * 100.0, 2),
                    "p_agree": _r(mt["polar_agree"], 3),
                    "p_pierce": _r(mt["polar_pierce"], 3),
                    "p_short": _r(mt["polar_short"], 3),
                    "p_conf": _r(mt["polar_conflict"], 3),
                    "az_sec": int(mt["az_sectors"]),
                }

    configs = [
        ("prod_060",          None),
        ("single_042_plain",  "single_042_plain"),
        ("polar_pierce_only", "polar_pierce_only"),
        ("sota_dual_tier",    "dual_tier"),
        ("sota_dual_strict",  "dual_tier_strict"),
    ]
    roc = []
    for cname, mode_name in configs:
        tp = fn = fp = tn = 0
        tp_list, fp_list, lats = [], [], []
        for a in dec16_paths:
            sc_a, ek_a = probes_dec16[a]
            for b, bp in dec16_paths.items():
                if a == b:
                    continue
                res = (ps._worker_match_candidates([bp], sc_a, ek_a) if mode_name is None
                       else sota_match_candidates([bp], sc_a, ek_a, mode=mode_name))
                lats.append(1000.0 * res["elapsed"])
                if res["matched"]:
                    p0 = res["pose0"]
                    err_xy = math.hypot(p0[0] - ek_a[0][0], p0[1] - ek_a[0][1])
                    err_yaw = abs(math.degrees(_wrap_pi(p0[2] - ek_a[0][2])))
                    if err_xy <= 0.35 and err_yaw <= 8.0:
                        tp += 1
                        tp_list.append("%s->%s(%.2f)" % (a, b, res["match_score"]))
                    else:
                        fp += 1
                        fp_list.append("%s->%s_WRONG(%.2fm)" % (a, b, err_xy))
                else:
                    fn += 1
            for dn, dp in distinct_maps.items():
                res = (ps._worker_match_candidates([dp], sc_a, ek_a) if mode_name is None
                       else sota_match_candidates([dp], sc_a, ek_a, mode=mode_name))
                if res["matched"]:
                    fp += 1
                    fp_list.append("%s->%s(%.2f,c=%.2f)" % (a, dn, res["match_score"], res.get("mean_polar_conflict", -1.0)))
                else:
                    tn += 1
        for d1 in distinct_maps:
            sc1, ek1 = probes_dist[d1]
            for d2, dp2 in distinct_maps.items():
                if d1 == d2:
                    continue
                res = (ps._worker_match_candidates([dp2], sc1, ek1) if mode_name is None
                       else sota_match_candidates([dp2], sc1, ek1, mode=mode_name))
                if res["matched"]:
                    fp += 1
                    fp_list.append("%s->%s(%.2f,c=%.2f)" % (d1, d2, res["match_score"], res.get("mean_polar_conflict", -1.0)))
                else:
                    tn += 1
        roc.append({
            "config": cname,
            "same_room_tp": tp, "same_room_total": tp + fn,
            "diff_room_fp": fp, "diff_room_total": fp + tn,
            "fp_rate_pct": _r(100.0 * fp / max(fp + tn, 1), 1),
            "lat_med_ms": _r(float(np.median(lats)), 1),
            "tp_cases": tp_list,
            "fp_cases": fp_list,
        })

    # Dynamic Clutter & Walking Bystanders + 24-Heading 360-deg Rotated Takeoffs
    m140_p = _p("data_bench/yaw_study/map140_first20.npz")
    fc7_p = dec16_paths["fc7"]
    l140_sc, l140_ek = _load_real_log140_probes()
    fc7_sc, fc7_ek = probes_dec16["fc7"]
    gt140 = np.array(ps._worker_match_candidates([m140_p], l140_sc, l140_ek)["pose0"], dtype=float)
    gt7 = np.array(ps._worker_match_candidates([fc7_p], fc7_sc, fc7_ek)["pose0"], dtype=float)

    def _eval_batch(mp, gt, trials, fn):
        ok = miss = flk = 0
        xy_e, lats = [], []
        for sc, ek, yaw_rad in trials:
            res = fn(mp, sc, ek)
            lats.append(1000.0 * res["elapsed"])
            if not res["matched"]:
                miss += 1
            else:
                p = np.array(res["pose0"], dtype=float)
                dxy = math.hypot(p[0] - gt[0], p[1] - gt[1])
                dy = abs(math.degrees(_wrap_pi(p[2] - (gt[2] + yaw_rad))))
                if dxy > 0.30 or dy > 8.0:
                    flk += 1
                else:
                    ok += 1
                    xy_e.append(dxy * 100.0)
        return {
            "ok": ok, "n": len(trials), "miss": miss, "false_lock": flk,
            "xy_med_cm": _r(float(np.median(xy_e)) if xy_e else None, 2),
            "lat_med_ms": _r(float(np.median(lats)), 1),
        }

    fn_prod = lambda mp, sc, ek: ps._worker_match_candidates([mp], sc, ek)
    fn_dual = lambda mp, sc, ek: sota_match_candidates([mp], sc, ek, mode="dual_tier")
    fn_str = lambda mp, sc, ek: sota_match_candidates([mp], sc, ek, mode="dual_tier_strict")

    clutter = {}
    for pct in (20, 30, 40, 50):
        rng = np.random.default_rng(100 + pct)
        trials = []
        for _ in range(5):
            cl = _perturb_moved_furniture(l140_sc, pct / 100.0, rng)
            for deg in (0, 90, 135):
                rad = math.radians(deg)
                rsc, rek = _rotate_probe_bundle(cl, l140_ek, rad)
                trials.append((rsc, rek, rad))
        clutter["log140_furn_%dpct" % pct] = {
            "prod_060": _eval_batch(m140_p, gt140, trials, fn_prod),
            "sota_dual_tier": _eval_batch(m140_p, gt140, trials, fn_dual),
            "sota_dual_strict": _eval_batch(m140_p, gt140, trials, fn_str),
        }

    for tag, mp, gt, bsc, bek in [("log140", m140_p, gt140, l140_sc, l140_ek), ("fc7", fc7_p, gt7, fc7_sc, fc7_ek)]:
        for nb in (1, 2, 3):
            rng = np.random.default_rng(300 + nb)
            trials = []
            for _ in range(5):
                bs = _perturb_walking_bystanders(bsc, nb, rng)
                for deg in (0, 90):
                    rad = math.radians(deg)
                    rsc, rek = _rotate_probe_bundle(bs, bek, rad)
                    trials.append((rsc, rek, rad))
            clutter["%s_byst_%d" % (tag, nb)] = {
                "prod_060": _eval_batch(mp, gt, trials, fn_prod),
                "sota_dual_tier": _eval_batch(mp, gt, trials, fn_dual),
                "sota_dual_strict": _eval_batch(mp, gt, trials, fn_str),
            }

    rot_check = {}
    for dname, mp, bsc, bek in [
        ("log140_real360", m140_p, l140_sc, l140_ek),
        ("run1831_real360", _p("data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz"), *_load_real_run1831_probes()),
    ]:
        gt = np.array(ps._worker_match_candidates([mp], bsc, bek)["pose0"], dtype=float)
        trials = []
        for deg in range(0, 360, 15):
            rad = math.radians(deg)
            rsc, rek = _rotate_probe_bundle(bsc, bek, rad)
            trials.append((rsc, rek, rad))
        rot_check[dname] = {
            "prod_060": _eval_batch(mp, gt, trials, fn_prod),
            "sota_dual_tier": _eval_batch(mp, gt, trials, fn_dual),
        }

    return {
        "dec16_diag_same_room": diag_same,
        "cross_room_roc": roc,
        "clutter_and_bystanders": clutter,
        "rotated_360_check": rot_check,
    }


# ============================================================================
# BENCHMARK B — SOTA Degeneracy-Aware Robust 2D ICP
# ============================================================================


def _run_icp_mode(mode, m, L, prior, tracker=None, gate=0.5):
    if mode == "baseline_cauchy":
        return icp_prod(m, L, prior, gate=gate)
    return icp_sota(m, L, prior, mode=mode, gate=gate, kiss_tracker=tracker)


def run_track_b():
    modes = ["baseline_cauchy", "kiss_gm_stateless", "kiss_gm_adapt",
             "zhang_remap", "xicp_localiz", "hybrid_kiss_xicp", "gnc_gm_zhang"]

    # ---- B1: Real log140 full flight (987 real 360-pt scans vs SLAM map ref) ----
    r140 = np.load(_p("data_bench/yaw_study/run140e.npz"))
    m140_slam = GridMap.load(_p("data_bench/yaw_study/map140_slam.npz"), precompute_tables=False)
    _icp_cache(m140_slam)
    a0, da = float(r140["angle_min"]), float(r140["angle_inc"])
    st4 = r140["scan_t"]
    slam_p = m140_slam.extra["poses"]
    t_lo, t_hi = float(slam_p[0, 0]), float(slam_p[-1, 0])
    idx_140 = [k for k in range(0, len(st4), 3) if t_lo <= st4[k] <= t_hi]
    scans_140 = []
    rng_b1 = np.random.default_rng(42)
    for k in idx_140:
        j = int(np.clip(np.searchsorted(slam_p[:, 0], st4[k]), 0, len(slam_p) - 1))
        gt = slam_p[j, 1:4].astype(np.float64)
        sc = np.nan_to_num(r140["scans"][k].astype(float), nan=0.0)
        L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
        if len(L) >= 24:
            pr = gt + np.array([rng_b1.normal(0.0, 0.06), rng_b1.normal(0.0, 0.06),
                                math.radians(rng_b1.normal(0.0, 2.0))])
            pr[2] = _wrap_pi(pr[2])
            scans_140.append((L, gt, pr))

    b1_res = {}
    for md in modes:
        tr = KissAdaptiveThreshold(initial_sigma=0.25) if md in ("kiss_gm_adapt", "hybrid_kiss_xicp") else None
        xy_e, yaw_e, ms_l = [], [], []
        r3 = r2 = fail = 0
        for L, gt, pr in scans_140:
            t0 = time.time()
            fx = _run_icp_mode(md, m140_slam, L, pr, tracker=tr)
            ms_l.append((time.time() - t0) * 1e3)
            if fx is None:
                fail += 1
                continue
            if fx["rank"] == 3:
                r3 += 1
            elif fx["rank"] == 2:
                r2 += 1
            xy_e.append(math.hypot(fx["pose"][0] - gt[0], fx["pose"][1] - gt[1]) * 100.0)
            yaw_e.append(abs(math.degrees(_wrap_pi(fx["pose"][2] - gt[2]))))
        b1_res[md] = {
            "n_scans": len(scans_140), "r3": r3, "r2": r2, "fail": fail,
            "xy_med_cm": _r(float(np.median(xy_e)), 2),
            "xy_p95_cm": _r(float(np.percentile(xy_e, 95)), 2),
            "yaw_med_deg": _r(float(np.median(yaw_e)), 2),
            "yaw_p95_deg": _r(float(np.percentile(yaw_e, 95)), 2),
            "ms_med": _r(float(np.median(ms_l)), 3),
            "nano_est_ms": _r(float(np.median(ms_l)) * NANO_SCALE, 2),
        }

    # ---- B2: Exact mm Gazebo Ground Truth (room2 vs map1_truth) ----
    m_sim = GridMap.load(_p("data_bench/sim_lidar/map1_truth.npz"), precompute_tables=False)
    _icp_cache(m_sim)
    r_sim = np.load(_p("data_bench/sim_lidar/room2.npz"))
    Tt, Xt = poses_of(r_sim["truth"])
    st_s = r_sim["scan_t"]
    a0_s, da_s = float(r_sim["angle_min"]), float(r_sim["angle_inc"])
    rng_b2 = np.random.default_rng(77)
    scans_sim = []
    for k in range(0, len(st_s), 5):
        if st_s[k] < Tt[0] or st_s[k] > Tt[-1]:
            continue
        p6 = interp_pose(np.array([st_s[k]]), Tt, Xt)[0]
        if p6[2] < 0.6:
            continue
        L, _ = level_scan(r_sim["scans"][k].astype(float), a0_s, da_s, p6[3], p6[4],
                          (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=p6[2])
        if len(L) >= 24:
            gt = np.array([p6[0], p6[1], p6[5]], dtype=np.float64)
            pr = gt + np.array([rng_b2.normal(0.0, 0.08), rng_b2.normal(0.0, 0.08),
                                math.radians(rng_b2.normal(0.0, 3.0))])
            pr[2] = _wrap_pi(pr[2])
            scans_sim.append((L, gt, pr))
            if len(scans_sim) >= 120:
                break

    b2_res = {}
    for md in modes:
        tr = KissAdaptiveThreshold(initial_sigma=0.25) if md in ("kiss_gm_adapt", "hybrid_kiss_xicp") else None
        xy_e, yaw_e, ms_l = [], [], []
        r3 = fail = 0
        for L, gt, pr in scans_sim:
            t0 = time.time()
            fx = _run_icp_mode(md, m_sim, L, pr, tracker=tr)
            ms_l.append((time.time() - t0) * 1e3)
            if fx is None:
                fail += 1
                continue
            if fx["rank"] == 3:
                r3 += 1
            xy_e.append(math.hypot(fx["pose"][0] - gt[0], fx["pose"][1] - gt[1]) * 100.0)
            yaw_e.append(abs(math.degrees(_wrap_pi(fx["pose"][2] - gt[2]))))
        b2_res[md] = {
            "n_scans": len(scans_sim), "r3": r3, "fail": fail,
            "xy_rmse_cm": _r(math.sqrt(float(np.mean(np.square(xy_e)))), 2),
            "xy_med_cm": _r(float(np.median(xy_e)), 2),
            "xy_p95_cm": _r(float(np.percentile(xy_e, 95)), 2),
            "yaw_med_deg": _r(float(np.median(yaw_e)), 2),
            "ms_med": _r(float(np.median(ms_l)), 3),
        }

    # ---- B3: log27 Bystander Pull (L27-3 near-wall arc, single & chained prior) ----
    m_fc7 = GridMap.load(_p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"), precompute_tables=False)
    _icp_cache(m_fc7)
    fc7_pts = _map_occ_pts(m_fc7)
    l27_poses = []
    with open(_p("data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv")) as f:
        for i, row in enumerate(csv.DictReader(f)):
            if 3 <= i < 43 and row["status"] == "ok":
                l27_poses.append((float(row["mx"]), float(row["my"]), float(row["myaw"])))

    rng_b3 = np.random.default_rng(2703)
    byst_trials = []
    for idx_f, gt_p in enumerate(l27_poses):
        L_clean = _raycast_pts(fc7_pts, gt_p, n_rays=64).astype(np.float64)
        ang = np.arctan2(L_clean[:, 1], L_clean[:, 0])
        r = np.hypot(L_clean[:, 0], L_clean[:, 1])
        arc_center = math.pi + 0.15 * math.sin(0.15 * idx_f)
        d_ang = np.abs(np.arctan2(np.sin(ang - arc_center), np.cos(ang - arc_center)))
        hit = d_ang <= math.radians(52.0)
        L_pert = L_clean.copy()
        if np.any(hit):
            shift_m = 0.16 + 0.08 * (float(idx_f) / max(len(l27_poses), 1))
            r_new = np.maximum(0.60, r[hit] - shift_m)
            L_pert[hit] *= (r_new / np.maximum(r[hit], 1e-3))[:, None]
        extra = []
        for a_b in np.linspace(arc_center - 0.5, arc_center + 0.5, 12):
            rb = 1.65 + float(rng_b3.normal(0.0, 0.015))
            extra.append([rb * math.cos(a_b), rb * math.sin(a_b)])
        L_pert = np.vstack([L_pert, np.asarray(extra, dtype=np.float64)])
        pr = np.array([gt_p[0] + rng_b3.normal(0.0, 0.03), gt_p[1] + rng_b3.normal(0.0, 0.03),
                       _wrap_pi(gt_p[2] + math.radians(rng_b3.normal(0.0, 1.0)))])
        byst_trials.append((m_fc7, L_pert, np.array(gt_p), pr))

    b3_res = {}
    for md in modes:
        tr = KissAdaptiveThreshold(initial_sigma=0.22) if md in ("kiss_gm_adapt", "hybrid_kiss_xicp") else None
        pull_single, pull_chain = [], []
        chain_err = np.zeros(2, dtype=np.float64)
        for m_u, L_p, gt, pr in byst_trials:
            fx = _run_icp_mode(md, m_u, L_p, pr, tracker=tr)
            if fx is not None:
                pull_single.append(math.hypot(fx["pose"][0] - gt[0], fx["pose"][1] - gt[1]) * 100.0)
            pr_ch = np.array([gt[0] + chain_err[0], gt[1] + chain_err[1], gt[2]])
            fx_ch = _run_icp_mode(md, m_u, L_p, pr_ch, tracker=tr)
            if fx_ch is not None:
                e_xy = fx_ch["pose"][:2] - gt[:2]
                chain_err = 0.70 * e_xy
                pull_chain.append(float(np.linalg.norm(e_xy)) * 100.0)
        b3_res[md] = {
            "single_med_cm": _r(float(np.median(pull_single)), 2),
            "single_p95_cm": _r(float(np.percentile(pull_single, 95)), 2),
            "single_max_cm": _r(float(np.max(pull_single)), 2),
            "chained_p95_cm": _r(float(np.percentile(pull_chain, 95)), 2),
            "chained_max_cm": _r(float(np.max(pull_chain)), 2),
        }

    # ---- B4: Hard Corridor Degeneracy Stress (B4a Clutter Fake-Rank-3 + B4b Wide-Gate Slide + RT-04 Circle) ----
    # B4a: Parallel 16 m x 2.8 m corridor with 3 small corridor posts/trashcans along one wall (non-linear
    #      point-to-point clusters where e0/e1 > 0.04 -> exposes fake-rank-3 & longitudinal slide in
    #      raw-eigenvalue ICP when a moving person/clutter shifts near those posts!)
    pts_corr = []
    rng_c = np.random.default_rng(909)
    for s in np.linspace(-8.0, 8.0, 641):
        w_n = 0.025 * math.sin(1.7 * s)
        pts_corr.append([s, -1.4 + w_n])
        pts_corr.append([s, 1.4 - w_n])
    # Add 4 small 15x15 cm non-linear wall-side posts/boxes along the corridor (creates realistic non-linear
    # point-to-point cells right beside the corridor walls, matching log27 hall shelves/table legs!)
    for px_b, py_b in [(-3.0, -1.10), (-1.5, 1.05), (0.5, -1.10), (2.2, 1.05)]:
        for ox_b in (-0.05, 0.0, 0.05):
            for oy_b in (-0.05, 0.0, 0.05):
                pts_corr.append([px_b + ox_b, py_b + oy_b])
    m_corr = GridMap.build(np.repeat(np.asarray(pts_corr, dtype=float), 2, axis=0), res=0.05, min_hits=2)
    _icp_cache(m_corr)
    corr_pts_w = _map_occ_pts(m_corr)

    # B4b: Wide-gate early-iteration doorway slide trap (Zhang ICRA 2016 showcase!)
    pts_trap = []
    for s in np.linspace(-6.0, 6.0, 481):
        pts_trap.append([s, -1.4])
        pts_trap.append([s, 1.4])
    # A perpendicular cross-partition stub (1.0 m wide) at x = 2.0
    for dy_d in np.linspace(0.4, 1.4, 25):
        pts_trap.append([2.0, dy_d])
    m_trap = GridMap.build(np.repeat(np.asarray(pts_trap, dtype=float), 2, axis=0), res=0.05, min_hits=2)
    _icp_cache(m_trap)
    trap_pts_w = _map_occ_pts(m_trap)

    # RT-04 off-center circular room
    angs_circ = np.linspace(0.0, 2.0 * math.pi, 450, endpoint=False)
    pts_circ = np.stack([3.5 * np.cos(angs_circ), 3.5 * np.sin(angs_circ)], 1)
    m_circ = GridMap.build(np.repeat(pts_circ, 2, axis=0), res=0.05, min_hits=2)
    _icp_cache(m_circ)
    circ_pts_w = _map_occ_pts(m_circ)

    # B4a trials: drone flies through cluttered corridor while posts are shifted/occluded by +18 cm longitudinal clutter!
    corr_clutter_trials = []
    for i in range(20):
        gt = np.array([-1.0 + 0.08 * i, float(rng_c.uniform(-0.20, 0.20)), math.radians(float(rng_c.uniform(-6.0, 6.0)))])
        L_c = _raycast_pts(corr_pts_w, gt, n_rays=120).astype(np.float64)
        L_w = L_c @ rot2(gt[2]).T + gt[:2]
        # Shift hits near the small posts longitudinally by +0.16 m + add 16 clutter returns around the posts
        # (inside 0.20 m gate of non-linear post cells -> triggers fake rank-3 & longitudinal slide in baseline!)
        near_post = (np.abs(L_w[:, 1]) < 1.25)
        if np.any(near_post):
            L_w[near_post, 0] += 0.15
        extra_list = []
        for px_b, py_b in [(-3.0, -1.10), (-1.5, 1.05), (0.5, -1.10), (2.2, 1.05)]:
            for _ in range(4):
                extra_list.append([px_b + 0.14 + float(rng_c.normal(0.0, 0.015)),
                                   py_b + float(rng_c.normal(0.0, 0.03))])
        L_all_w = np.vstack([L_w, np.asarray(extra_list, dtype=np.float64)])
        L_body = (L_all_w - gt[:2]) @ rot2(-gt[2]).T
        pr = gt + np.array([0.0, rng_c.uniform(-0.14, 0.14), math.radians(rng_c.uniform(-3.0, 3.0))])
        corr_clutter_trials.append((L_body, gt, pr))

    # B4b trials: 28 returns of a moved partition/bystander 0.34 m in front of x=2.0 partition
    # (inside iter-0 gate=0.50 m -> pulls baseline longitudinally on iter 0-1 before dropping out at gate=0.20 m!)
    trap_trials = []
    for i in range(20):
        gt = np.array([0.0, float(rng_c.uniform(-0.20, 0.20)), math.radians(float(rng_c.uniform(-4.0, 4.0)))])
        L_t = _raycast_pts(trap_pts_w, gt, n_rays=120).astype(np.float64)
        L_tw = L_t @ rot2(gt[2]).T + gt[:2]
        keep = ~((np.abs(L_tw[:, 0] - 2.0) < 0.15) & (L_tw[:, 1] > 0.30))
        door_w = np.column_stack([
            np.full(28, 1.66) + rng_c.normal(0.0, 0.01, size=28),
            np.linspace(0.42, 1.38, 28),
        ])
        L_all_w = np.vstack([L_tw[keep], door_w])
        L_body = (L_all_w - gt[:2]) @ rot2(-gt[2]).T
        pr = gt + np.array([0.0, rng_c.uniform(-0.14, 0.14), math.radians(rng_c.uniform(-3.0, 3.0))])
        trap_trials.append((L_body, gt, pr))

    circ_trials = []
    for i in range(20):
        ang_p = 2.0 * math.pi * i / 20.0
        gt = np.array([1.65 * math.cos(ang_p), 1.65 * math.sin(ang_p), _wrap_pi(ang_p + 0.3)])
        L_ci = _raycast_pts(circ_pts_w, gt, n_rays=140).astype(np.float64)
        pr = gt + np.array([0.08, -0.06, math.radians(5.0)])
        circ_trials.append((L_ci, gt, pr))

    b4_res = {}
    for md in modes:
        r2_cl = fake_r3_cl = 0
        slide_cl, trans_cl = [], []
        for L_c, gt, pr in corr_clutter_trials:
            fx = _run_icp_mode(md, m_corr, L_c, pr)
            if fx is None:
                continue
            if fx["rank"] == 2:
                r2_cl += 1
            elif fx["rank"] == 3:
                fake_r3_cl += 1
            slide_cl.append(abs(float(fx["pose"][0]) - float(pr[0])) * 100.0)
            trans_cl.append(abs(float(fx["pose"][1]) - float(gt[1])) * 100.0)

        r2_tr = 0
        slide_tr, trans_tr = [], []
        for L_t, gt, pr in trap_trials:
            fx = _run_icp_mode(md, m_trap, L_t, pr)
            if fx is None:
                continue
            if fx["rank"] == 2:
                r2_tr += 1
            slide_tr.append(abs(float(fx["pose"][0]) - float(pr[0])) * 100.0)
            trans_tr.append(abs(float(fx["pose"][1]) - float(gt[1])) * 100.0)

        circ_fp = 0
        for L_ci, gt, pr in circ_trials:
            fx = _run_icp_mode(md, m_circ, L_ci, pr)
            if fx is not None and fx.get("u_perp") is not None:
                circ_fp += 1

        b4_res[md] = {
            "clutter_r2_pct": _r(100.0 * r2_cl / len(corr_clutter_trials), 1),
            "clutter_fake_r3_pct": _r(100.0 * fake_r3_cl / len(corr_clutter_trials), 1),
            "clutter_slide_p95_cm": _r(float(np.percentile(slide_cl, 95)), 2),
            "clutter_slide_max_cm": _r(float(np.max(slide_cl)), 2),
            "clutter_trans_med_cm": _r(float(np.median(trans_cl)), 2),
            "trap_r2_pct": _r(100.0 * r2_tr / len(trap_trials), 1),
            "trap_slide_med_cm": _r(float(np.median(slide_tr)), 2),
            "trap_slide_max_cm": _r(float(np.max(slide_tr)), 2),
            "trap_trans_med_cm": _r(float(np.median(trans_tr)), 2),
            "circ_rt04_fp": circ_fp,
            "circ_rt04_total": len(circ_trials),
        }

    # ---- B5: Realistic Capture Basin (B5a Moderate +-0.20 m/4 deg, B5b Hard +-0.30 m/7 deg) ----
    rng_b5 = np.random.default_rng(505)
    b5_res = {}
    for btag, xy_rng, deg_rng, g_init in [
        ("b5a_mod_20cm_4deg", (0.12, 0.22), (2.5, 4.5), 0.50),
        ("b5b_hard_30cm_7deg", (0.20, 0.30), (5.0, 7.5), 0.70),
    ]:
        trials_b5 = []
        for L, gt, _ in scans_140[:60]:
            ang_e = float(rng_b5.uniform(-math.pi, math.pi))
            r_e = float(rng_b5.uniform(xy_rng[0], xy_rng[1]))
            da_ = math.radians(float(rng_b5.choice([-1.0, 1.0]) * rng_b5.uniform(deg_rng[0], deg_rng[1])))
            pr = np.array([gt[0] + r_e * math.cos(ang_e), gt[1] + r_e * math.sin(ang_e), _wrap_pi(gt[2] + da_)])
            trials_b5.append((L, gt, pr))
        res_sub = {}
        for md in modes:
            conv = 0
            errs = []
            for L, gt, pr in trials_b5:
                fx = _run_icp_mode(md, m140_slam, L, pr, gate=g_init)
                if fx is not None:
                    e = math.hypot(fx["pose"][0] - gt[0], fx["pose"][1] - gt[1]) * 100.0
                    da_e = abs(math.degrees(_wrap_pi(fx["pose"][2] - gt[2])))
                    errs.append(e)
                    if e <= 15.0 and da_e <= 3.5:
                        conv += 1
            res_sub[md] = {
                "converged": conv, "total": len(trials_b5),
                "conv_pct": _r(100.0 * conv / len(trials_b5), 1),
                "err_med_cm": _r(float(np.median(errs)) if errs else None, 2),
            }
        b5_res[btag] = res_sub

    return {
        "b1_log140_real": b1_res,
        "b2_sim_mm_truth": b2_res,
        "b3_log27_bystander_pull": b3_res,
        "b4_corridor_degeneracy_and_rt04": b4_res,
        "b5_capture_basin": b5_res,
    }


# ============================================================================
# BENCHMARK C — Cartographer / Olson 2D Branch-and-Bound Correlative Matcher
# ============================================================================


def run_track_c():
    m140 = GridMap.load(_p("data_bench/yaw_study/map140_first20.npz"), precompute_tables=False)
    m_fc7 = GridMap.load(_p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"), precompute_tables=False)
    m_sim = GridMap.load(_p("data_bench/sim_lidar/map1_truth.npz"), precompute_tables=False)

    l140_sc, l140_ek = _load_real_log140_probes()
    L0_full = np.asarray(l140_sc[0], dtype=np.float64)
    L0_c = L0_full[::max(1, len(L0_full) // 120)]
    gt140 = np.array(ps._worker_match_candidates([_p("data_bench/yaw_study/map140_first20.npz")], l140_sc, l140_ek)["pose0"],
                     dtype=np.float64)

    pyr_stats = {}
    for tag, g in [("map140_f20", m140), ("fc7_dec16", m_fc7), ("sim_map1", m_sim)]:
        p = BnBPyramid(g, sigma=0.20, max_depth=5)
        pyr_stats[tag] = {
            "grid_shape": [int(g.ny), int(g.nx)],
            "build_ms": _r(p.build_ms, 2),
            "nano_build_ms": _r(p.build_ms * NANO_SCALE, 1),
            "ram_kb": _r(p.ram_kb, 1),
        }

    pyr140 = BnBPyramid(m140, sigma=0.20, max_depth=5)
    pr_test = np.array([gt140[0] + 0.45, gt140[1] - 0.35, _wrap_pi(gt140[2] + math.radians(14.0))])
    res_bat = bnb_search_batched(pyr140, L0_c, pr_test, xy=1.2, yaw_deg=24.0, ang_step_deg=3.0, h_leaf=1, h_root=4, min_score_frac=0.2)
    res_dfs = bnb_search_dfs(pyr140, L0_c, pr_test, xy=1.2, yaw_deg=24.0, ang_step_deg=3.0, h_leaf=1, h_root=4, min_score_frac=0.2)
    angs_bf = pr_test[2] + np.radians(np.arange(-24.0, 24.1, 3.0))
    ix_bf, iy_bf = _bnb_precompute_scans(pyr140, L0_c, angs_bf)
    cx0 = int(math.floor((pr_test[0] - pyr140.origin[0]) * pyr140.inv_res)) + pyr140.pad
    cy0 = int(math.floor((pr_test[1] - pyr140.origin[1]) * pyr140.inv_res)) + pyr140.pad
    rad_c = int(math.ceil(1.2 * pyr140.inv_res))
    xs_root = np.arange(cx0 - rad_c, cx0 + rad_c + 1, 16, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_c, cy0 + rad_c + 1, 16, dtype=np.int32)
    xs_bf = np.arange(xs_root[0], xs_root[-1] + 16, 2, dtype=np.int32)
    ys_bf = np.arange(ys_root[0], ys_root[-1] + 16, 2, dtype=np.int32)
    bxg, byg = np.meshgrid(xs_bf, ys_bf, indexing="xy")
    bx1, by1 = bxg.ravel(), byg.ravel()
    bf_best = 0.0
    for ia in range(len(angs_bf)):
        sc_a = _bnb_score_nodes(pyr140, 1, ix_bf, iy_bf, np.full(len(bx1), ia, dtype=np.int32), bx1, by1)
        m_a = float(sc_a.max()) / float(len(L0_c))
        if m_a > bf_best:
            bf_best = m_a
    soundness = {
        "brute_force_opt": _r(bf_best, 5),
        "bnb_batched_opt": _r(res_bat["score"], 5),
        "bnb_dfs_opt": _r(res_dfs["score"], 5),
        "batched_exact_match": abs(bf_best - res_bat["score"]) < 1e-4,
        "dfs_exact_match": abs(bf_best - res_dfs["score"]) < 1e-4,
    }

    # Search regimes: compare Production heuristic, Apples-to-Apples Brute-Force at SAME leaf res,
    # Exact Batched B&B, and Exact DFS B&B!
    rng_c = np.random.default_rng(2016)
    regimes = {}
    for rname, xy_w, yaw_w, ang_s, h_l, h_r in [
        ("c1_relock_0.6m_6deg",       0.6,   6.0, 2.0, 1, 3),
        ("c2_wide_2.0m_25deg",        2.0,  25.0, 3.0, 1, 4),
        ("c3a_360_2.4m_20cm_6deg",    2.4, 180.0, 6.0, 2, 4),
        ("c3b_360_2.4m_10cm_4deg",    2.4, 180.0, 4.0, 1, 4),
        ("c4_hall_6.0m_20cm_6deg",    6.0, 180.0, 6.0, 2, 5),
    ]:
        n_tr = 8 if yaw_w < 90.0 else 6
        trials = []
        for _ in range(n_tr):
            dx_ = float(rng_c.uniform(-0.65 * xy_w, 0.65 * xy_w))
            dy_ = float(rng_c.uniform(-0.65 * xy_w, 0.65 * xy_w))
            da_ = math.radians(float(rng_c.uniform(-0.85 * yaw_w, 0.85 * yaw_w)))
            trials.append(np.array([gt140[0] + dx_, gt140[1] + dy_, _wrap_pi(gt140[2] + da_)]))

        # 1. Production search_prod (or AutoMap coarse+fine heuristic)
        prod_ms, prod_hit = [], 0
        for pr in trials:
            t0 = time.time()
            if yaw_w < 90.0:
                p_est, _ = search_prod(m140, L0_c, pr, xy=xy_w, yaw_deg=yaw_w)
            else:
                xs_c = np.arange(-xy_w, xy_w + 1e-6, 0.40)
                ys_c = np.arange(-xy_w, xy_w + 1e-6, 0.40)
                yaws_c = np.radians(np.arange(-180.0, 180.0, 12.0))
                vol, dx, dy, angs = _search_vol(m140, L0_c, pr, xs_c, ys_c, yaws_c, sigma=0.25)
                fi = int(np.argmax(vol))
                ia, im = int(fi // len(dx)), int(fi % len(dx))
                p_seed = (float(dx[im]), float(dy[im]), float(angs[ia]))
                vr, dxr, dyr, angsr = _search_vol(m140, L0_c, p_seed,
                                                  np.array([-0.20, 0.0, 0.20]),
                                                  np.array([-0.20, 0.0, 0.20]),
                                                  np.radians(np.array([-6.0, -3.0, 0.0, 3.0, 6.0])), sigma=0.14)
                fr = int(np.argmax(vr))
                iar, imr = int(fr // len(dxr)), int(fr % len(dxr))
                p_est = np.array([float(dxr[imr]), float(dyr[imr]), float(angsr[iar])])
            prod_ms.append((time.time() - t0) * 1e3)
            fx = icp_prod(m140, L0_full, p_est)
            pf = fx["pose"] if fx is not None else p_est
            if math.hypot(pf[0] - gt140[0], pf[1] - gt140[1]) <= 0.15 and abs(math.degrees(_wrap_pi(pf[2] - gt140[2]))) <= 5.0:
                prod_hit += 1

        # 2. Apples-to-Apples Exhaustive _search_vol at IDENTICAL leaf resolution (1 timed trial for big grids)
        leaf_step_m = float(1 << h_l) * m140.res
        xs_eq = np.arange(-xy_w, xy_w + 1e-6, leaf_step_m)
        ys_eq = np.arange(-xy_w, xy_w + 1e-6, leaf_step_m)
        yaws_eq = (np.radians(np.arange(-180.0, 180.0, ang_s)) if yaw_w >= 179.9
                   else np.radians(np.arange(-yaw_w, yaw_w + 1e-6, ang_s)))
        t_eq = time.time()
        _search_vol(m140, L0_c, trials[0], xs_eq, ys_eq, yaws_eq, sigma=0.20)
        eq_bf_ms = (time.time() - t_eq) * 1e3

        # 3. Exact Batched B&B & Exact DFS B&B
        bat_ms, bat_prune, bat_hit = [], [], 0
        dfs_ms, dfs_prune, dfs_hit = [], [], 0
        for pr in trials:
            rb = bnb_search_batched(pyr140, L0_c, pr, xy=xy_w, yaw_deg=yaw_w,
                                    ang_step_deg=ang_s, h_leaf=h_l, h_root=h_r, min_score_frac=0.35)
            bat_ms.append(rb["ms"])
            bat_prune.append(rb["prune_pct"])
            fx = icp_prod(m140, L0_full, rb["pose"])
            pf = fx["pose"] if fx is not None else rb["pose"]
            if math.hypot(pf[0] - gt140[0], pf[1] - gt140[1]) <= 0.15 and abs(math.degrees(_wrap_pi(pf[2] - gt140[2]))) <= 5.0:
                bat_hit += 1

            rd = bnb_search_dfs(pyr140, L0_c, pr, xy=xy_w, yaw_deg=yaw_w,
                                ang_step_deg=ang_s, h_leaf=h_l, h_root=h_r, min_score_frac=0.35)
            dfs_ms.append(rd["ms"])
            dfs_prune.append(rd["prune_pct"])
            fx_d = icp_prod(m140, L0_full, rd["pose"])
            pf_d = fx_d["pose"] if fx_d is not None else rd["pose"]
            if math.hypot(pf_d[0] - gt140[0], pf_d[1] - gt140[1]) <= 0.15 and abs(math.degrees(_wrap_pi(pf_d[2] - gt140[2]))) <= 5.0:
                dfs_hit += 1

        p_med = float(np.median(prod_ms))
        b_med = float(np.median(bat_ms))
        d_med = float(np.median(dfs_ms))
        regimes[rname] = {
            "n_trials": n_tr,
            "prod_ms_med": _r(p_med, 2),
            "prod_nano_ms": _r(p_med * NANO_SCALE, 1),
            "prod_hit": "%d/%d" % (prod_hit, n_tr),
            "same_res_bf_ms": _r(eq_bf_ms, 2),
            "bnb_bat_ms_med": _r(b_med, 2),
            "bnb_bat_nano_ms": _r(b_med * NANO_SCALE, 1),
            "spd_vs_prod": _r(p_med / max(b_med, 1e-6), 2),
            "spd_vs_same_bf": _r(eq_bf_ms / max(b_med, 1e-6), 2),
            "bnb_bat_prune_pct": _r(float(np.median(bat_prune)), 2),
            "bnb_bat_hit": "%d/%d" % (bat_hit, n_tr),
            "bnb_dfs_ms_med": _r(d_med, 2),
            "bnb_dfs_prune_pct": _r(float(np.median(dfs_prune)), 2),
            "bnb_dfs_hit": "%d/%d" % (dfs_hit, n_tr),
        }

    # C5: Multi-Map Pool Scaling (1, 3, 5, 8 maps, target LAST, 96 deg rotated — with verified lock!)
    rsc, rek = _rotate_probe_bundle(l140_sc, l140_ek, math.radians(96.0))
    L_rot = np.asarray(rsc[0], dtype=np.float64)
    L_rot_c = L_rot[::max(1, len(L_rot) // 120)]
    distractors = [
        _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
        _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
        _p("data_bench/jetson_20261216_2/auto_map_20261216_075409.npz"),
        _p("data_bench/jetson_20261216_3/auto_map_20261216_085451.npz"),
        _p("data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz"),
        _p("data_bench/flight_20261212_2000/vio_px4/selfmap_20261212_130053.npz"),
        _p("data_bench/sim_lidar/map1_truth.npz"),
    ]
    m140_p = _p("data_bench/yaw_study/map140_first20.npz")
    ekf_arr = np.asarray(rek, dtype=np.float64)
    pool_scaling = {}
    for n_maps in (1, 3, 5, 8):
        pool = distractors[:n_maps - 1] + [m140_p]
        t0 = time.time()
        rp = ps._worker_match_candidates(pool, rsc, rek)
        prod_pool_ms = (time.time() - t0) * 1e3

        # Cold-load + pyramid (max_depth=4) + exact batched B&B (h_leaf=2, 6 deg) + ICP + 4-scan consensus
        t1 = time.time()
        bnb_matched = False
        bnb_err_cm = None
        for mp in pool:
            gm = GridMap.load(mp, precompute_tables=False)
            pyr = BnBPyramid(gm, sigma=0.22, max_depth=4)
            poses_ex = (gm.extra or {}).get("poses")
            a0_p = tuple(float(v) for v in poses_ex[0, 1:4]) if (poses_ex is not None and len(poses_ex) > 0) else (0.0, 0.0, 0.0)
            rb = bnb_search_batched(pyr, L_rot_c, a0_p, xy=2.4, yaw_deg=180.0,
                                    ang_step_deg=6.0, h_leaf=2, h_root=4, min_score_frac=0.42)
            if not rb["matched"]:
                continue
            fx = icp_prod(gm, L_rot, rb["pose"])
            if fx is None or fx["rank"] != 3 or fx["inl"] < 0.60:
                continue
            mt = sota_scan_metrics(gm, L_rot, fx["pose"])
            if mt["med_res"] > 0.055 or mt["polar_pierce"] > 0.24:
                continue
            # 4-scan EKF consensus verification (matching production!)
            p0 = fx["pose"]
            dyaw = _wrap_pi(float(p0[2]) - float(ekf_arr[0, 2]))
            cd, sd = math.cos(dyaw), math.sin(dyaw)
            tx = float(p0[0]) - (cd * float(ekf_arr[0, 0]) - sd * float(ekf_arr[0, 1]))
            ty = float(p0[1]) - (sd * float(ekf_arr[0, 0]) + cd * float(ekf_arr[0, 1]))
            n_ok = 1
            for k in range(1, len(rsc)):
                ek = ekf_arr[k]
                prk = (cd * ek[0] - sd * ek[1] + tx, sd * ek[0] + cd * ek[1] + ty, _wrap_pi(ek[2] + dyaw))
                fxk = icp_prod(gm, rsc[k], prk)
                if fxk is not None and fxk["rank"] == 3 and fxk["inl"] >= 0.60:
                    if math.hypot(fxk["pose"][0] - prk[0], fxk["pose"][1] - prk[1]) <= 0.25:
                        n_ok += 1
            if n_ok >= 3:
                bnb_matched = True
                bnb_err_cm = math.hypot(p0[0] - gt140[0], p0[1] - gt140[1]) * 100.0
                break
        bnb_pool_ms = (time.time() - t1) * 1e3
        pool_scaling["pool_%d_maps" % n_maps] = {
            "prod_ms": _r(prod_pool_ms, 1),
            "prod_nano_s": _r(prod_pool_ms * NANO_SCALE / 1000.0, 2),
            "prod_matched": bool(rp["matched"]),
            "bnb_ms": _r(bnb_pool_ms, 1),
            "bnb_nano_s": _r(bnb_pool_ms * NANO_SCALE / 1000.0, 2),
            "bnb_speedup": _r(prod_pool_ms / max(bnb_pool_ms, 1e-6), 2),
            "bnb_matched": bnb_matched,
            "bnb_err_cm": _r(bnb_err_cm, 2),
        }

    return {
        "pyramid_build": pyr_stats,
        "exact_soundness": soundness,
        "search_regimes": regimes,
        "pool_scaling_96deg": pool_scaling,
    }


def _print_report(out):
    print("=" * 98)
    print("WAVE 4 TRACK 1 — SOTA 2D LIDAR ICP, CROSS-FLIGHT RELOC & BRANCH-AND-BOUND A/B REPORT")
    print("=" * 98)
    if "track_a" in out:
        ta = out["track_a"]
        print("\n[TRACK A] Cross-Flight Warm-Start ROC (12 Dec-16 Same-Room vs 28 Distinct-Room Pairs)")
        print("  %-18s  %8s  %8s  %7s  %8s  %s" % ("Config", "Same-TP", "Diff-FP", "FP%", "Med ms", "FP Cases"))
        for r in ta["cross_room_roc"]:
            print("  %-18s  %3d/%-4d  %3d/%-4d  %6.1f%%  %7.1f  %s" % (
                r["config"], r["same_room_tp"], r["same_room_total"],
                r["diff_room_fp"], r["diff_room_total"], r["fp_rate_pct"], r["lat_med_ms"],
                ", ".join(r["fp_cases"]) if r["fp_cases"] else "NONE"))
        print("\n[TRACK A] Dec-16 Same-Room Polar-Visibility Diagnostics (at true pose):")
        print("  %-16s  %5s  %5s  %5s  %6s  %6s  %6s  %6s  %6s" % (
            "Pair", "lxy0", "inl10", "inl15", "medcm", "pAgr", "pPrc", "pShrt", "pConf"))
        for k, v in ta["dec16_diag_same_room"].items():
            print("  %-16s  %5.1f  %5.3f  %5.3f  %6.2f  %6.3f  %6.3f  %6.3f  %6.3f" % (
                k, v["lxy0"], v["inl10"], v["inl15"], v["med_cm"],
                v["p_agree"], v["p_pierce"], v["p_short"], v["p_conf"]))
        print("\n[TRACK A] Dynamic Clutter & Walking Bystanders (OK/N, false-locks):")
        print("  %-20s  %-15s  %-15s  %-15s" % ("Scenario", "prod_060", "sota_dual_tier", "sota_dual_str"))
        for k, v in ta["clutter_and_bystanders"].items():
            p_, d1, d2 = v["prod_060"], v["sota_dual_tier"], v["sota_dual_strict"]
            print("  %-20s  %2d/%-2d (FL=%d)     %2d/%-2d (FL=%d)     %2d/%-2d (FL=%d)" % (
                k, p_["ok"], p_["n"], p_["false_lock"],
                d1["ok"], d1["n"], d1["false_lock"],
                d2["ok"], d2["n"], d2["false_lock"]))
        print("\n[TRACK A] 24-Heading 0..360 deg Rotated Takeoffs:")
        for k, v in ta["rotated_360_check"].items():
            print("  %-16s  prod_060=%2d/%d (FL=%d)   sota_dual_tier=%2d/%d (FL=%d)" % (
                k, v["prod_060"]["ok"], v["prod_060"]["n"], v["prod_060"]["false_lock"],
                v["sota_dual_tier"]["ok"], v["sota_dual_tier"]["n"], v["sota_dual_tier"]["false_lock"]))

    if "track_b" in out:
        tb = out["track_b"]
        print("\n[TRACK B1] Real log140 360-pt Indoor Flight (987 scans vs SLAM map ref):")
        print("  %-18s  %7s  %7s  %7s  %7s  %7s  %8s" % (
            "ICP Mode", "R3/N", "xyMedcm", "xyP95cm", "ywMed", "ms", "Nano ms"))
        for k, v in tb["b1_log140_real"].items():
            print("  %-18s  %3d/%-3d %7.2f  %7.2f  %6.2fd  %6.3f  %7.2f" % (
                k, v["r3"], v["n_scans"], v["xy_med_cm"], v["xy_p95_cm"],
                v["yaw_med_deg"], v["ms_med"], v["nano_est_ms"]))
        print("\n[TRACK B2] Exact mm Gazebo Ground Truth (room2 vs map1_truth, 120 scans):")
        print("  %-18s  %7s  %8s  %7s  %7s  %7s" % ("ICP Mode", "R3/N", "RMSEcm", "Medcm", "P95cm", "ywMed"))
        for k, v in tb["b2_sim_mm_truth"].items():
            print("  %-18s  %3d/%-3d %8.2f  %7.2f  %7.2f  %6.2fd" % (
                k, v["r3"], v["n_scans"], v["xy_rmse_cm"], v["xy_med_cm"],
                v["xy_p95_cm"], v["yaw_med_deg"]))
        print("\n[TRACK B3] log27 Bystander Pull (L27-3 near-wall arc, single & chained prior):")
        print("  %-18s  %8s  %8s  %8s  %9s  %9s" % (
            "ICP Mode", "sMedcm", "sP95cm", "sMaxcm", "chP95cm", "chMaxcm"))
        for k, v in tb["b3_log27_bystander_pull"].items():
            print("  %-18s  %8.2f  %8.2f  %8.2f  %9.2f  %9.2f" % (
                k, v["single_med_cm"], v["single_p95_cm"], v["single_max_cm"],
                v["chained_p95_cm"], v["chained_max_cm"]))
        print("\n[TRACK B4] Corridor Degeneracy Stress (Clutter Fake-R3 + Wide-Gate Doorway Trap + RT-04):")
        print("  %-18s  %7s  %7s  %8s  %8s  %8s  %8s  %7s" % (
            "ICP Mode", "ClR2%", "ClFkR3%", "ClSld95", "TrR2%", "TrSldMd", "TrSldMx", "RT04FP"))
        for k, v in tb["b4_corridor_degeneracy_and_rt04"].items():
            print("  %-18s  %6.1f%%  %6.1f%%  %7.2fcm %6.1f%%  %7.2fcm %7.2fcm  %2d/%-2d" % (
                k, v["clutter_r2_pct"], v["clutter_fake_r3_pct"], v["clutter_slide_p95_cm"],
                v["trap_r2_pct"], v["trap_slide_med_cm"], v["trap_slide_max_cm"],
                v["circ_rt04_fp"], v["circ_rt04_total"]))
        print("\n[TRACK B5] Realistic Capture Basin on Real log140:")
        for btag, sub in tb["b5_capture_basin"].items():
            print("  -- %s --" % btag)
            for k, v in sub.items():
                print("    %-18s  %2d/%-2d (%5.1f%%)  med=%.2f cm" % (
                    k, v["converged"], v["total"], v["conv_pct"], v["err_med_cm"]))

    if "track_c" in out:
        tc = out["track_c"]
        print("\n[TRACK C] Precomputed Pyramid Build (max_depth=5) & Soundness Check:")
        for k, v in tc["pyramid_build"].items():
            print("  %-14s  grid=%s  build=%.2f ms (Nano ~%.1f ms)  RAM=%.1f KB" % (
                k, v["grid_shape"], v["build_ms"], v["nano_build_ms"], v["ram_kb"]))
        s_ = tc["exact_soundness"]
        print("  Exactness vs Brute-Force: BF=%.5f  Batched=%.5f (exact=%s)  DFS=%.5f (exact=%s)" % (
            s_["brute_force_opt"], s_["bnb_batched_opt"], s_["batched_exact_match"],
            s_["bnb_dfs_opt"], s_["dfs_exact_match"]))
        print("\n[TRACK C] Search Regime Speed & Accuracy (Prod vs Same-Res Brute-Force vs Batched B&B vs DFS):")
        print("  %-24s  %7s  %8s  %7s  %7s  %7s  %7s  %6s" % (
            "Regime", "ProdMs", "SameBFms", "BatBnB", "vsBF", "Prune%", "DFSBnB", "Hit"))
        for k, v in tc["search_regimes"].items():
            print("  %-24s  %6.2f  %8.1f  %6.2f  %6.1fx  %6.2f%%  %6.2f  %s" % (
                k, v["prod_ms_med"], v["same_res_bf_ms"], v["bnb_bat_ms_med"],
                v["spd_vs_same_bf"], v["bnb_bat_prune_pct"], v["bnb_dfs_ms_med"], v["bnb_bat_hit"]))
        print("\n[TRACK C] Multi-Map Pool Scaling (Target LAST, 96 deg rotated, 4-scan verified):")
        print("  %-14s  %8s  %8s  %8s  %8s  %6s  %7s  %7s" % (
            "Pool", "Prod ms", "ProdNano", "BnB ms", "BnBNano", "SpdUp", "Match", "Err cm"))
        for k, v in tc["pool_scaling_96deg"].items():
            print("  %-14s  %7.1f  %7.2fs  %7.1f  %7.2fs  %5.2fx  %-7s  %s" % (
                k, v["prod_ms"], v["prod_nano_s"], v["bnb_ms"], v["bnb_nano_s"],
                v["bnb_speedup"], str(v["bnb_matched"]),
                ("%.2f" % v["bnb_err_cm"]) if v["bnb_err_cm"] is not None else "n/a"))


def main():
    ap = argparse.ArgumentParser(description="Wave 4 Track 1 SOTA 2D Lidar ICP & Reloc A/B Benchmark")
    ap.add_argument("--track", choices=("all", "a", "b", "c"), default="all")
    ap.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    ap.add_argument("--json-out", default="", help="Write JSON output to file path")
    args = ap.parse_args()

    tmp_dir = "/dev/shm/tmp/rd_sota_lidar_%d" % os.getpid()
    os.makedirs(tmp_dir, exist_ok=True)
    t_start = time.time()
    out = {"track": args.track}
    try:
        if args.track in ("all", "a"):
            out["track_a"] = run_track_a(tmp_dir)
        if args.track in ("all", "b"):
            out["track_b"] = run_track_b()
        if args.track in ("all", "c"):
            out["track_c"] = run_track_c()
        out["total_elapsed_s"] = _r(time.time() - t_start, 2)
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w") as f:
                json.dump(out, f, indent=2)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            _print_report(out)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
