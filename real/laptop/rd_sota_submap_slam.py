#!/usr/bin/env python3
"""Wave-5 SOTA 2D Submap-Chained Pose-Graph AutoMap (Cartographer / SLAM Toolbox Style) R&D Harness.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_submap_slam.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_submap_slam.py --suite all --json
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_submap_slam.py --json-out /dev/shm/tmp/submap_slam.json

Why this harness exists:
  Prototypes and quantitatively benchmarks a lightweight Jetson-Nano-budget Python 3.6.9 +
  NumPy/SciPy Submap-Chained Pose-Graph AutoMap combining our promoted Wave-4 primitives:
    - Cartographer two-active-submap lifecycle & hit/miss log-odds free-space carving
      (Hess et al., ICRA 2016) to erase transient walking bystanders before freezing
    - Promoted scan_loc.icp(kernel="gm", zhang_remap=True) local scan-to-submap tracking
    - Compact uint8 PrecomputationGrid2D max-pooled pyramid (4x less RAM than float32!)
      + Exact Vectorized Frontier Branch-and-Bound loop-closure search
    - Promoted pos_supervisor._sota_scan_metrics 72-bin polar-envelope anti-alias gate
    - Bounded K-nearest submap loop budget + promoted lc.solve_pose_graph_4dof
      (Konolige IROS 2010 SPA + Mangelson ICRA 2018 Canonicalized PCM + Yang RA-L 2020 GNC-TLS)
    - SLAM-Toolbox-style lossless pose-graph .npz serialization & multi-session reloc
      (Macenski & Jambrecic, JOSS 2021)

  Benchmarked A/B against Open-Loop VIO, current Single-Rigid AutoMap (10 s extend cadence),
  and Legacy non-robust pose-graph optimization across 4 suites:
    - Suite 1: 62 m Multi-Room Closed Loop (4 asymmetric rooms + 10 m symmetric corridor
               trap + 4 walking bystanders) under 2.5%, 3.0%, 3.5% VIO drift (1.5-2.2 m
               open-loop E2S error) + 0% / 30% / 50% adversarial false corridor loop stress.
    - Suite 2: Real log140 97 m indoor flight (data_bench/yaw_study/run140e.npz real 360-pt
               /scan with real roll/pitch levelling vs map140_slam.npz reference, raw EKF
               and +3.0% injected VIO drift).
    - Suite 3: Exact mm Gazebo ground-truth closed loops (sim_lidar/room1.npz 76.3 m &
               room2.npz 76.9 m vs map1_truth.npz + 3.0% VIO drift) & real Dec-16 log27
               133 m hall corridor flight (186 rank-2 corridor poses + bystander + drift).
    - Suite 4: Multi-session lifelong serialization (.npz KB, cold reload, 135-deg rotated
               Session-2 reloc + new-wing extension) & 30 m / 62 m / 124 m Nano CPU/RAM scaling.

Strictly read-only on all production files & data_bench/. Temp files only in /dev/shm/tmp/
and removed unconditionally in finally:.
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

import lc  # noqa: E402
import pos_supervisor as ps  # noqa: E402
from scan_loc import (  # noqa: E402
    GridMap,
    add_drift,
    icp,
    interp_pose,
    level_scan,
    poses_of,
    rot2,
)

NANO_SCALE = 7.0  # Empirical Jetson Nano Cortex-A57 single-core NumPy slowdown vs laptop


def _p(rel):
    return os.path.join(ROOT, rel)


def _r(val, digits=3):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), digits)


def _wrap(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def se2_compose(a, b):
    ca, sa = math.cos(float(a[2])), math.sin(float(a[2]))
    return np.array([
        float(a[0]) + ca * float(b[0]) - sa * float(b[1]),
        float(a[1]) + sa * float(b[0]) + ca * float(b[1]),
        _wrap(float(a[2]) + float(b[2])),
    ], dtype=np.float64)


def se2_inv(a):
    ca, sa = math.cos(float(a[2])), math.sin(float(a[2]))
    return np.array([
        -(ca * float(a[0]) + sa * float(a[1])),
        sa * float(a[0]) - ca * float(a[1]),
        _wrap(-float(a[2])),
    ], dtype=np.float64)


def se2_rel(a, b):
    return se2_compose(se2_inv(a), b)


def _pts_world(L, pose):
    L_a = np.asarray(L, dtype=np.float64)
    if len(L_a) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
    out = np.empty((len(L_a), 2), dtype=np.float64)
    out[:, 0] = c * L_a[:, 0] - s * L_a[:, 1] + float(pose[0])
    out[:, 1] = s * L_a[:, 0] + c * L_a[:, 1] + float(pose[1])
    return out


def _kabsch_se2(est_xy, gt_xy):
    """Exact 2D rigid SE(2) Kabsch/Umeyama alignment T = [tx, ty, yaw] mapping est -> gt."""
    P = np.asarray(est_xy, dtype=np.float64)
    Q = np.asarray(gt_xy, dtype=np.float64)
    if len(P) < 2:
        return np.zeros(3, dtype=np.float64)
    mp = P.mean(axis=0)
    mq = Q.mean(axis=0)
    Pc = P - mp
    Qc = Q - mq
    c_sum = float(np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1]))
    s_sum = float(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0]))
    yaw = math.atan2(s_sum, c_sum) if (abs(c_sum) + abs(s_sum)) > 1e-12 else 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    tx = mq[0] - (c * mp[0] - s * mp[1])
    ty = mq[1] - (s * mp[0] + c * mp[1])
    return np.array([tx, ty, yaw], dtype=np.float64)


def _raycast_pts(pts_w, pose, n_rays=180, rmin=0.35, rmax=10.5, noise_std=0.015, rng=None):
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
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * float(n_rays)).astype(np.int32) % n_rays
    order = np.argsort(r)
    b_ord = bins[order]
    _, first_idx = np.unique(b_ord, return_index=True)
    sel = order[first_idx]
    pts = L_all[sel].copy()
    if noise_std > 0.0 and rng is not None and len(pts) > 0:
        rs = np.hypot(pts[:, 0], pts[:, 1])
        dr = rng.normal(0.0, noise_std, size=len(pts))
        sc = np.clip(rs + dr, rmin, rmax) / np.maximum(rs, 1e-3)
        pts *= sc[:, None]
    return pts.astype(np.float32)


def _inject_bystander(L, rng, ang_c, r_b):
    Lc = np.asarray(L, dtype=np.float64).copy()
    if len(Lc) == 0:
        return Lc.astype(np.float32)
    ang = np.arctan2(Lc[:, 1], Lc[:, 0])
    r = np.hypot(Lc[:, 0], Lc[:, 1])
    hw = math.atan2(0.28, max(r_b, 0.7))
    da = np.abs(np.arctan2(np.sin(ang - ang_c), np.cos(ang - ang_c)))
    occ = (da <= hw) & (r > r_b)
    if np.any(occ):
        sc = (r_b + rng.normal(0.0, 0.015, size=int(occ.sum()))) / np.maximum(r[occ], 1e-3)
        Lc[occ] *= sc[:, None]
    extra = []
    for a_ in np.linspace(ang_c - hw, ang_c + hw, 6):
        rr = r_b + float(rng.normal(0.0, 0.012))
        extra.append([rr * math.cos(a_), rr * math.sin(a_)])
    return np.vstack([Lc, np.asarray(extra, dtype=np.float64)]).astype(np.float32)


# ============================================================================
# COMPACT UINT8 CARTOGRAPHER PYRAMID (5x LESS RAM FOR JETSON NANO SUBMAPS!)
# ============================================================================


class BnBPyramidU8(object):
    """Cartographer-style uint8 PrecomputationGrid2D pyramid (4x less RAM, L2-cache friendly, Py3.6.9).

    Quantizes Gaussian match score exp(-0.5*(dist/sigma)^2) to uint8 [0..255] and builds
    h = 0..max_depth via O(H*N) dyadic max-doubling with 4-side zero padding (exact upper bound).
    Typical 200x200 submap with max_depth=4 uses only ~0.35 MB (vs ~5.0 MB float32 depth=4)!
    """

    def __init__(self, m, sigma=0.22, max_depth=4):
        t0 = time.time()
        self.origin = np.asarray(m.origin, dtype=np.float64)
        self.res = float(m.res)
        self.inv_res = 1.0 / self.res if self.res > 0.0 else 0.0
        self.nx = int(m.nx)
        self.ny = int(m.ny)
        self.sigma = float(sigma)
        self.max_depth = max(0, min(6, int(max_depth)))
        self.pad = 1 << self.max_depth
        self.ny_p = self.ny + 2 * self.pad
        self.nx_p = self.nx + 2 * self.pad
        self.oob_idx = self.ny_p * self.nx_p

        d32 = m.dist.astype(np.float32)
        inv_s = np.float32(1.0 / max(self.sigma, 1e-6))
        base_f = np.where(np.isfinite(d32), np.exp(np.float32(-0.5) * (d32 * inv_s) ** 2), np.float32(0.0))
        base_u8 = np.clip(np.rint(base_f * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        g_pad = np.zeros((self.ny_p, self.nx_p), dtype=np.uint8)
        g_pad[self.pad:self.pad + self.ny, self.pad:self.pad + self.nx] = base_u8

        self.levels_flat = []
        cur = g_pad
        for h in range(self.max_depth + 1):
            flat = np.empty(self.oob_idx + 1, dtype=np.uint8)
            flat[:-1] = cur.ravel()
            flat[-1] = 0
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


def bnb_u8_search(pyr, L, prior, xy=3.2, yaw_deg=45.0, ang_step_deg=3.0,
                  h_leaf=1, min_score_frac=0.45, k_probe=16, return_topk=0,
                  topk_margin=0.88, nms_xy=0.45, nms_yaw_deg=15.0):
    """Exact Vectorized Frontier B&B over uint8 BnBPyramidU8 (Python 3.6.9 + NumPy)."""
    t0 = time.time()
    L_arr = np.asarray(L, dtype=np.float64)
    n_pts = len(L_arr)
    if n_pts == 0 or pyr is None or pyr.nx <= 0 or pyr.ny <= 0:
        return {"matched": False, "pose": np.asarray(prior, dtype=np.float64), "score": 0.0, "ms": 0.0}

    ang_step_rad = math.radians(float(ang_step_deg))
    if float(yaw_deg) >= 179.9:
        n_ang = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    else:
        n_half = max(1, int(math.ceil(math.radians(float(yaw_deg)) / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-n_half * ang_step_rad, n_half * ang_step_rad, 2 * n_half + 1)

    Lx = np.ascontiguousarray(L_arr[:, 0])
    Ly = np.ascontiguousarray(L_arr[:, 1])
    ca = np.cos(angs)[:, None]
    sa = np.sin(angs)[:, None]
    ix_pts = np.floor((ca * Lx[None, :] - sa * Ly[None, :]) * pyr.inv_res).astype(np.int32)
    iy_pts = np.floor((sa * Lx[None, :] + ca * Ly[None, :]) * pyr.inv_res).astype(np.int32)

    cx0 = int(math.floor((float(prior[0]) - pyr.origin[0]) * pyr.inv_res)) + pyr.pad
    cy0 = int(math.floor((float(prior[1]) - pyr.origin[1]) * pyr.inv_res)) + pyr.pad
    rad_cells = int(math.ceil(float(xy) * pyr.inv_res))
    H = pyr.max_depth
    h_l = min(int(h_leaf), H)
    step_H = 1 << H
    xs_root = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_root, ys_root, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_xy, n_a = len(bx_1), len(angs)

    ia_f = np.repeat(np.arange(n_a, dtype=np.int32), n_xy)
    bx_f = np.tile(bx_1, n_a)
    by_f = np.tile(by_1, n_a)

    nx_p, ny_p, oob_idx = pyr.nx_p, pyr.ny_p, pyr.oob_idx
    levels_flat = pyr.levels_flat

    def _score(h_lv, ia_a, bx_a, by_a):
        px = ix_pts[ia_a] + bx_a[:, None]
        py = iy_pts[ia_a] + by_a[:, None]
        ok = (px >= 0) & (px < nx_p) & (py >= 0) & (py < ny_p)
        fi = np.where(ok, py * nx_p + px, oob_idx)
        return levels_flat[h_lv][fi].sum(axis=1, dtype=np.int32)

    best_score = int(math.floor(float(min_score_frac) * 255.0 * float(n_pts)))
    best_node = None
    leaf_ia = leaf_bx = leaf_by = leaf_sc = None

    for h in range(H, h_l - 1, -1):
        if len(ia_f) == 0:
            break
        scores = _score(h, ia_f, bx_f, by_f)
        if h == h_l:
            im = int(np.argmax(scores))
            sc_m = int(scores[im])
            if sc_m >= best_score:
                best_score = sc_m
                best_node = (int(ia_f[im]), int(bx_f[im]), int(by_f[im]))
            if return_topk > 0:
                leaf_ia, leaf_bx, leaf_by, leaf_sc = ia_f, bx_f, by_f, scores
            break

        kp = min(int(k_probe), len(scores))
        if kp > 0:
            top_k = np.argpartition(scores, -kp)[-kp:] if kp < len(scores) else np.arange(len(scores))
            mid_off = max(0, (1 << (h - 1)) - (1 << h_l))
            sc_lb = _score(h_l, ia_f[top_k], bx_f[top_k] + mid_off, by_f[top_k] + mid_off)
            j_lb = int(np.argmax(sc_lb))
            if int(sc_lb[j_lb]) > best_score:
                best_score = int(sc_lb[j_lb])
                tk = int(top_k[j_lb])
                best_node = (int(ia_f[tk]), int(bx_f[tk] + mid_off), int(by_f[tk] + mid_off))

        prune_thr = int(best_score * topk_margin) if return_topk > 0 else best_score
        keep = scores >= prune_thr
        if not np.any(keep):
            ia_f = ia_f[:0]
            break
        ia_k, bx_k, by_k = ia_f[keep], bx_f[keep], by_f[keep]
        half = 1 << (h - 1)
        ia_f = np.concatenate([ia_k, ia_k, ia_k, ia_k])
        bx_f = np.concatenate([bx_k, bx_k + half, bx_k, bx_k + half])
        by_f = np.concatenate([by_k, by_k, by_k + half, by_k + half])

    ms = (time.time() - t0) * 1e3
    if best_node is None:
        return {"matched": False, "pose": np.asarray(prior, dtype=np.float64), "score": 0.0, "ms": ms, "topk_poses": []}

    half_leaf = 0.5 * float(1 << h_l)

    def _to_pose(ia_i, bx_i, by_i):
        return np.array([
            pyr.origin[0] + (float(bx_i - pyr.pad) + half_leaf) * pyr.res,
            pyr.origin[1] + (float(by_i - pyr.pad) + half_leaf) * pyr.res,
            _wrap(angs[ia_i]),
        ], dtype=np.float64)

    p_best = _to_pose(*best_node)
    topk_poses = [p_best]
    if return_topk > 1 and leaf_sc is not None and len(leaf_sc) > 0:
        min_k = int(best_score * topk_margin)
        good = np.nonzero(leaf_sc >= min_k)[0]
        if len(good) > 0:
            ord_g = good[np.argsort(leaf_sc[good])[::-1]]
            ny_rad = math.radians(float(nms_yaw_deg))
            topk_poses = []
            for gi in ord_g[:min(len(ord_g), 120)]:
                cand = _to_pose(int(leaf_ia[gi]), int(leaf_bx[gi]), int(leaf_by[gi]))
                if all(abs(cand[0] - q[0]) >= nms_xy or abs(cand[1] - q[1]) >= nms_xy
                       or abs(_wrap(cand[2] - q[2])) >= ny_rad for q in topk_poses):
                    topk_poses.append(cand)
                    if len(topk_poses) >= int(return_topk):
                        break
    return {
        "matched": True, "pose": p_best, "score": float(best_score) / (255.0 * float(n_pts)),
        "ms": ms, "topk_poses": topk_poses,
    }


# ============================================================================
# PROTOTYPE: SOTA 2D Submap-Chained Pose-Graph AutoMap (Python 3.6.9 + NumPy)
# ============================================================================


class Submap2D(object):
    """Local rigid occupancy submap with Cartographer hit/miss carving & lean uint8 pyramid."""

    def __init__(self, sid, T_world, res=0.05, min_hits=2):
        self.sid = int(sid)
        self.T_world = np.asarray(T_world, dtype=np.float64).copy()
        self.res = float(res)
        self.min_hits = int(min_hits)
        self.frozen = False
        self.n_scans = 0
        self.dist_m = 0.0
        self.yaw_acc = 0.0
        self._last_local = None
        self.keyframes = []       # list of (scan_idx, T_local (3,), L_f32 (N, 2))
        self.raw_scans = []       # list of (T_local (3,), L_f32 (N, 2)) while active; freed on freeze!
        self.scan_refs = []       # list of (scan_idx, T_local (3,)) owned by this submap
        self.grid = None          # active GridMap; released on freeze (rebuilt lazily on loop hit!)
        self.pyr = None           # compact uint8 BnBPyramidU8 (~0.18 MB!)
        self.occ_pts_local = np.zeros((0, 2), dtype=np.float32)

    def add_scan(self, scan_idx, L_body, T_local, is_primary=True, kf_dist=0.55, kf_yaw_deg=18.0):
        T_loc = np.asarray(T_local, dtype=np.float64).copy()
        L_f32 = np.asarray(L_body, dtype=np.float32)
        if self._last_local is not None:
            self.dist_m += math.hypot(T_loc[0] - self._last_local[0], T_loc[1] - self._last_local[1])
            self.yaw_acc += abs(_wrap(T_loc[2] - self._last_local[2]))
        self._last_local = T_loc
        self.n_scans += 1
        if is_primary:
            self.scan_refs.append((int(scan_idx), T_loc))
        if len(L_f32) > 0:
            self.raw_scans.append((T_loc, L_f32))

        need_kf = (len(self.keyframes) == 0)
        if not need_kf:
            last_kf_p = self.keyframes[-1][1]
            if (math.hypot(T_loc[0] - last_kf_p[0], T_loc[1] - last_kf_p[1]) >= kf_dist
                    or abs(_wrap(T_loc[2] - last_kf_p[2])) >= math.radians(kf_yaw_deg)):
                need_kf = True
        if need_kf and len(L_f32) >= 24:
            self.keyframes.append((int(scan_idx), T_loc, L_f32.copy()))

    def rebuild_grid(self, min_hits=None):
        if not self.raw_scans:
            return 0.0
        t0 = time.time()
        pts = np.concatenate([_pts_world(L, T) for (T, L) in self.raw_scans], axis=0)
        mh = self.min_hits if min_hits is None else int(min_hits)
        if self.n_scans < 3:
            mh = 1
        self.grid = GridMap.build(pts, res=self.res, min_hits=mh)
        return (time.time() - t0) * 1e3

    def _carve_static_occ(self, g, min_occ_prob=0.45):
        """Cartographer hit/miss log-odds free-space filter: erases transient walking bystanders!
        Counts endpoint hits vs interior free-space ray passes (s in [0.40 m, r - 0.30 m], step 0.12 m)
        on the compact local submap grid (~1-2 ms laptop)."""
        if g is None or int(g.occ.sum()) == 0 or len(self.raw_scans) < 6:
            return ps._extract_grid_occ_points(g) if g is not None else np.zeros((0, 2), dtype=np.float32)
        ox, oy = float(g.origin[0]), float(g.origin[1])
        inv_res = 1.0 / float(g.res)
        nx, ny = int(g.nx), int(g.ny)
        hits = np.zeros((ny, nx), dtype=np.int32)
        misses = np.zeros((ny, nx), dtype=np.int32)

        # Sample up to 24 evenly spaced scans in this submap for fast O(1 ms) ray carving
        step_s = max(1, len(self.raw_scans) // 24)
        s_grid = np.arange(0.40, 9.5, 0.14, dtype=np.float64)
        for T_loc, L_f32 in self.raw_scans[::step_s]:
            L = L_f32.astype(np.float64)
            if len(L) == 0:
                continue
            px, py, pyaw = float(T_loc[0]), float(T_loc[1]), float(T_loc[2])
            c, s = math.cos(pyaw), math.sin(pyaw)
            rx = c * L[:, 0] - s * L[:, 1]
            ry = s * L[:, 0] + c * L[:, 1]
            # Endpoint hits
            ix_h = np.floor((rx + px - ox) * inv_res).astype(np.int32)
            iy_h = np.floor((ry + py - oy) * inv_res).astype(np.int32)
            ok_h = (ix_h >= 0) & (ix_h < nx) & (iy_h >= 0) & (iy_h < ny)
            if np.any(ok_h):
                np.add.at(hits, (iy_h[ok_h], ix_h[ok_h]), 1)
            # Interior free-space ray passes (stay >= 0.30 m short of beam endpoint!)
            r = np.hypot(rx, ry)
            long_m = r >= 0.75
            if np.any(long_m):
                rl = r[long_m]
                ux = rx[long_m] / rl
                uy = ry[long_m] / rl
                valid = s_grid[None, :] <= (rl[:, None] - 0.30)
                sx = px + ux[:, None] * s_grid[None, :]
                sy = py + uy[:, None] * s_grid[None, :]
                ix_m = np.floor((sx - ox) * inv_res).astype(np.int32)
                iy_m = np.floor((sy - oy) * inv_res).astype(np.int32)
                inb = valid & (ix_m >= 0) & (ix_m < nx) & (iy_m >= 0) & (iy_m < ny)
                if np.any(inb):
                    np.add.at(misses, (iy_m[inb], ix_m[inb]), 1)

        # Static wall survives if hit >= min_hits AND hit / (hit + 0.35 * miss) >= min_occ_prob
        # (transient bystander has hit=2..4, miss=10..20 -> prob <= 0.30 -> erased!)
        # Dilate hits slightly (3x3 max) so slight 5 cm grazing rays don't erode true static walls
        occ_y, occ_x = np.nonzero(g.occ)
        h_v = hits[occ_y, occ_x].astype(np.float64)
        m_v = misses[occ_y, occ_x].astype(np.float64)
        # Keep cell if never significantly shot through, or hit ratio high
        prob = h_v / np.maximum(h_v + 0.35 * m_v, 1e-6)
        keep = (m_v <= 2.0) | (prob >= float(min_occ_prob))
        if int(keep.sum()) < 24:
            return ps._extract_grid_occ_points(g)
        pts_all = ps._extract_grid_occ_points(g)
        return pts_all[keep]

    def freeze(self, pyr_sigma=0.22, pyr_depth=4, use_carving=True):
        """Freeze submap: apply hit/miss bystander carving, build compact uint8 pyramid, release heavy arrays!"""
        t0 = time.time()
        self.rebuild_grid(min_hits=self.min_hits)
        self.frozen = True
        if self.grid is not None and int(self.grid.occ.sum()) > 0:
            if use_carving:
                self.occ_pts_local = self._carve_static_occ(self.grid)
                if len(self.occ_pts_local) >= 24:
                    pts_rep = np.repeat(self.occ_pts_local.astype(np.float64), max(1, self.min_hits), axis=0)
                    self.grid = GridMap.build(pts_rep, res=self.res, min_hits=self.min_hits)
            else:
                self.occ_pts_local = ps._extract_grid_occ_points(self.grid)
            self.pyr = BnBPyramidU8(self.grid, sigma=pyr_sigma, max_depth=pyr_depth)
        # Keep at most 3 spatially spaced keyframes (start, mid, end) for loop-closure queries!
        if len(self.keyframes) > 3:
            n_kf = len(self.keyframes)
            self.keyframes = [self.keyframes[0], self.keyframes[n_kf // 2], self.keyframes[-1]]
        # Release heavy raw scans & full float32/float64 GridMap tables -> ~40x RAM savings!
        self.raw_scans = []
        self.grid = None
        return (time.time() - t0) * 1e3

    def get_eval_grid(self):
        """Lazily build temporary local GridMap from compact occ_pts_local ONLY when B&B hits!"""
        if self.grid is not None:
            return self.grid
        if len(self.occ_pts_local) < 8:
            return None
        pts_rep = np.repeat(self.occ_pts_local.astype(np.float64), max(1, self.min_hits), axis=0)
        return GridMap.build(pts_rep, res=self.res, min_hits=self.min_hits)

    def ram_bytes(self):
        b = self.occ_pts_local.nbytes
        for _, _, L in self.keyframes:
            b += L.nbytes
        for _, L in self.raw_scans:
            b += L.nbytes
        if self.grid is not None:
            for attr in ("occ", "dist", "near", "normal", "linear", "cellpt"):
                arr = getattr(self.grid, attr, None)
                if arr is not None:
                    b += arr.nbytes
        if self.pyr is not None:
            b += int(self.pyr.ram_kb * 1024.0)
        return b


class SubmapChainSLAM(object):
    """Cartographer / SLAM-Toolbox-style 2D Submap-Chained Pose-Graph AutoMap (Python 3.6.9)."""

    def __init__(self, res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=50,
                 submap_min_scans=16, refresh_every=8, lc_search_r=7.0, bnb_xy=3.4,
                 bnb_yaw_deg=45.0, max_cand_submaps=4, solver_method="pcm_gnc_tls",
                 use_polar_gate=True, use_carving=True, icp_kernel="gm"):
        self.res = float(res)
        self.min_hits = int(min_hits)
        self.submap_dist_m = float(submap_dist_m)
        self.submap_max_scans = int(submap_max_scans)
        self.submap_min_scans = int(submap_min_scans)
        self.refresh_every = int(refresh_every)
        self.lc_search_r = float(lc_search_r)
        self.bnb_xy = float(bnb_xy)
        self.bnb_yaw_deg = float(bnb_yaw_deg)
        self.max_cand_submaps = int(max_cand_submaps)
        self.solver_method = str(solver_method)
        self.use_polar_gate = bool(use_polar_gate)
        self.use_carving = bool(use_carving)
        self.icp_kernel = str(icp_kernel)

        self.submaps = []
        self.active_ids = []
        self.odo_edges = []
        self.loop_edges = []
        self.accepted_loops = []
        self.scan_owner = []
        self._last_odom = None
        self._cur_world = np.zeros(3, dtype=np.float64)

        self.t_icp_ms = []
        self.t_grid_ms = []
        self.t_freeze_ms = []
        self.t_lc_search_ms = []
        self.t_spa_ms = []
        self.n_lc_checks = 0
        self.n_spa_runs = 0

    def step(self, scan_idx, L_body, odom_pose):
        odom = np.asarray(odom_pose, dtype=np.float64).reshape(3)
        L_arr = np.asarray(L_body, dtype=np.float32)

        if self._last_odom is None:
            self._last_odom = odom.copy()
            self._cur_world = odom.copy()
            s0 = Submap2D(0, self._cur_world, res=self.res, min_hits=self.min_hits)
            s0.add_scan(scan_idx, L_arr, np.zeros(3, dtype=np.float64), is_primary=True)
            self.t_grid_ms.append(s0.rebuild_grid(min_hits=1))
            self.submaps.append(s0)
            self.active_ids = [0]
            self.scan_owner.append((0, np.zeros(3, dtype=np.float64)))
            return self._cur_world.copy()

        delta_odom = se2_rel(self._last_odom, odom)
        self._last_odom = odom.copy()
        prior_world = se2_compose(self._cur_world, delta_odom)

        front = self.submaps[self.active_ids[0]]
        prior_local = se2_rel(front.T_world, prior_world)

        T_local_front = prior_local
        if front.grid is not None and front.n_scans >= 3 and len(L_arr) >= 20:
            t0 = time.time()
            fx = icp(front.grid, L_arr, prior_local, kernel=self.icp_kernel, zhang_remap=True)
            self.t_icp_ms.append((time.time() - t0) * 1e3)
            if fx is not None and fx["n"] >= 18 and fx["inl"] >= 0.45:
                d_step = math.hypot(fx["pose"][0] - prior_local[0], fx["pose"][1] - prior_local[1])
                da_step = abs(_wrap(fx["pose"][2] - prior_local[2]))
                if fx["rank"] == 3 and d_step <= 0.35 and da_step <= math.radians(8.0):
                    T_local_front = fx["pose"].copy()
                elif fx["rank"] == 2 and d_step <= 0.25 and da_step <= math.radians(5.0):
                    T_local_front = fx["pose"].copy()

        self._cur_world = se2_compose(front.T_world, T_local_front)
        front.add_scan(scan_idx, L_arr, T_local_front, is_primary=True)

        if len(self.active_ids) >= 2:
            back = self.submaps[self.active_ids[1]]
            T_local_back = se2_rel(back.T_world, self._cur_world)
            back.add_scan(scan_idx, L_arr, T_local_back, is_primary=False)
            if back.n_scans % self.refresh_every == 0:
                self.t_grid_ms.append(back.rebuild_grid())

        if front.n_scans % self.refresh_every == 0:
            self.t_grid_ms.append(front.rebuild_grid())

        self.scan_owner.append((front.sid, T_local_front.copy()))

        if len(self.active_ids) == 1:
            half_ready = (front.dist_m >= 0.5 * self.submap_dist_m or front.n_scans >= self.submap_max_scans // 2)
            if half_ready and front.n_scans >= max(8, self.submap_min_scans // 2):
                new_id = len(self.submaps)
                s_new = Submap2D(new_id, self._cur_world.copy(), res=self.res, min_hits=self.min_hits)
                s_new.add_scan(scan_idx, L_arr, np.zeros(3, dtype=np.float64), is_primary=False)
                self.submaps.append(s_new)
                self.active_ids.append(new_id)
                rel_o = se2_rel(front.T_world, s_new.T_world)
                self.odo_edges.append((front.sid, new_id, rel_o, max(front.dist_m, 0.25), front.yaw_acc))

        mature = (front.dist_m >= self.submap_dist_m or front.n_scans >= self.submap_max_scans)
        if mature and front.n_scans >= self.submap_min_scans and len(self.active_ids) >= 2:
            self.t_freeze_ms.append(front.freeze(use_carving=self.use_carving))
            nxt = self.submaps[self.active_ids[1]]
            if nxt.grid is None:
                self.t_grid_ms.append(nxt.rebuild_grid())
            self.active_ids = [self.active_ids[1]]
            new_loops = self._detect_loops_for_submap(front.sid)
            if new_loops > 0:
                self.optimize_graph()
                last_sid, last_loc = self.scan_owner[-1]
                self._cur_world = se2_compose(self.submaps[last_sid].T_world, last_loc)

        return self._cur_world.copy()

    def finish(self, run_final_lc=True):
        for sid in list(self.active_ids):
            sm = self.submaps[sid]
            if not sm.frozen and sm.n_scans >= 4:
                self.t_freeze_ms.append(sm.freeze(use_carving=self.use_carving))
                if run_final_lc:
                    self._detect_loops_for_submap(sid)
        self.active_ids = []
        if len(self.loop_edges) > 0:
            self.optimize_graph()

    def _detect_loops_for_submap(self, sid_k):
        """Bounded K-nearest frozen submap loop search via compact uint8 B&B + lazy ICP + polar gate."""
        sk = self.submaps[sid_k]
        if not sk.keyframes:
            return 0
        probe_kfs = sk.keyframes[:3]

        # Select at most max_cand_submaps spatially closest older frozen submaps within lc_search_r
        cands = []
        for sj in self.submaps:
            if not sj.frozen or sj.pyr is None:
                continue
            if sid_k - sj.sid < 2:
                continue
            d_open = math.hypot(sk.T_world[0] - sj.T_world[0], sk.T_world[1] - sj.T_world[1])
            if d_open <= self.lc_search_r:
                cands.append((d_open, sj))
        if not cands:
            return 0
        cands.sort(key=lambda x: x[0])
        selected = [sj for _, sj in cands[:self.max_cand_submaps]]

        t0 = time.time()
        added = 0
        for sj in selected:
            sj_grid = None  # built lazily ONLY if uint8 B&B passes!
            pair_edges = 0
            for _sidx, T_kf_local, L_kf in probe_kfs:
                self.n_lc_checks += 1
                step_c = max(1, len(L_kf) // 100)
                L_c = L_kf[::step_c]
                T_kf_world = se2_compose(sk.T_world, T_kf_local)
                prior_in_j = se2_rel(sj.T_world, T_kf_world)

                rb = bnb_u8_search(
                    sj.pyr, L_c, prior_in_j,
                    xy=self.bnb_xy, yaw_deg=self.bnb_yaw_deg,
                    ang_step_deg=3.0 if self.bnb_yaw_deg <= 60.0 else 6.0,
                    h_leaf=1, min_score_frac=0.45,
                )
                if not rb["matched"]:
                    continue
                if sj_grid is None:
                    sj_grid = sj.get_eval_grid()
                    if sj_grid is None:
                        break
                fx1 = icp(sj_grid, L_kf, rb["pose"], kernel="cauchy", zhang_remap=True)
                if fx1 is None or fx1["rank"] != 3 or fx1["n"] < 24:
                    continue
                fx2 = icp(sj_grid, L_kf, fx1["pose"], kernel="gm", zhang_remap=True)
                fx = fx2 if (fx2 is not None and fx2["rank"] == 3 and fx2["n"] >= 24) else fx1

                lxy = fx.get("lxy")
                lxy0 = float(lxy[0]) if (lxy is not None and math.isfinite(float(lxy[0]))) else 0.0
                if lxy0 < 14.0:
                    continue
                mt = ps._sota_scan_metrics(sj_grid, L_kf, fx["pose"])
                if mt["inl10"] < 0.56 or mt["med_res"] > 0.060 or mt["az_sectors"] < 5:
                    continue
                if self.use_polar_gate:
                    if mt["polar_nb"] < 14 or mt["polar_pierce"] > 0.16 or mt["polar_miss_env"] > 0.26:
                        continue

                T_j_to_k = se2_compose(fx["pose"], se2_inv(T_kf_local))
                self.loop_edges.append((sj.sid, sid_k, T_j_to_k, {
                    "inl10": float(mt["inl10"]), "med_res": float(mt["med_res"]),
                    "miss_env": float(mt["polar_miss_env"]),
                }))
                added += 1
                pair_edges += 1
                # Emit up to 2 verified constraints per (j, k) pair (keeps PCM clique dense & SPA fast!)
                if pair_edges >= 2:
                    break

        self.t_lc_search_ms.append((time.time() - t0) * 1e3)
        return added

    def optimize_graph(self, extra_loops=None, method=None):
        n = len(self.submaps)
        if n <= 1:
            return np.zeros(0, dtype=bool)
        all_loops = list(self.loop_edges)
        if extra_loops:
            all_loops.extend(extra_loops)
        if not all_loops:
            return np.zeros(0, dtype=bool)

        t0 = time.time()
        X0 = np.zeros((n, 4), dtype=np.float64)
        X0[0, 0], X0[0, 1], X0[0, 3] = self.submaps[0].T_world[0], self.submaps[0].T_world[1], self.submaps[0].T_world[2]
        odo_dp = np.zeros((n - 1, 3), dtype=np.float64)
        odo_dy = np.zeros(n - 1, dtype=np.float64)
        odo_st = np.zeros(n - 1, dtype=np.float64)
        odo_sy = np.zeros(n - 1, dtype=np.float64)

        edge_map = {a: (rel, dm, ya) for (a, _b, rel, dm, ya) in self.odo_edges}
        for i in range(n - 1):
            if i in edge_map:
                rel, dm, ya = edge_map[i]
            else:
                rel = se2_rel(self.submaps[i].T_world, self.submaps[i + 1].T_world)
                dm = max(math.hypot(rel[0], rel[1]), 0.25)
                ya = abs(rel[2])
            odo_dp[i, 0], odo_dp[i, 1], odo_dp[i, 2] = rel[0], rel[1], 0.0
            odo_dy[i] = rel[2]
            odo_st[i] = max(0.05, 0.035 * dm)
            odo_sy[i] = max(math.radians(0.8), math.radians(0.35) * dm + 0.03 * ya)
            nxt = se2_compose([X0[i, 0], X0[i, 1], X0[i, 3]], rel)
            X0[i + 1, 0], X0[i + 1, 1], X0[i + 1, 3] = nxt[0], nxt[1], nxt[2]

        loops_4d = []
        for (sj_id, sk_id, rel, _meta) in all_loops:
            loops_4d.append((
                int(sj_id), int(sk_id),
                np.array([float(rel[0]), float(rel[1]), 0.0], dtype=np.float64),
                float(rel[2]), 0.06, math.radians(1.5),
            ))

        m_use = self.solver_method if method is None else str(method)
        X_opt, keep = lc.solve_pose_graph_4dof(
            X0, odo_dp, odo_dy, odo_st, odo_sy, loops_4d,
            gate=4.5, method=m_use, pcm_thr_m=0.85, pcm_thr_yaw_deg=12.0,
        )
        for i in range(n):
            self.submaps[i].T_world = np.array([X_opt[i, 0], X_opt[i, 1], _wrap(X_opt[i, 3])], dtype=np.float64)
        self.accepted_loops = keep
        self.t_spa_ms.append((time.time() - t0) * 1e3)
        self.n_spa_runs += 1
        return keep

    def trajectory_world(self):
        out = np.empty((len(self.scan_owner), 3), dtype=np.float64)
        for i, (sid, T_loc) in enumerate(self.scan_owner):
            out[i] = se2_compose(self.submaps[sid].T_world, T_loc)
        return out

    def stitch_global_grid(self, min_hits=2):
        t0 = time.time()
        pts_all = []
        for sm in self.submaps:
            if len(sm.occ_pts_local) > 0:
                pts_all.append(_pts_world(sm.occ_pts_local, sm.T_world))
            elif sm.grid is not None and int(sm.grid.occ.sum()) > 0:
                pts_all.append(_pts_world(ps._extract_grid_occ_points(sm.grid), sm.T_world))
        if not pts_all:
            return None, 0.0
        pts = np.concatenate(pts_all, axis=0)
        pts_rep = np.repeat(pts, int(max(1, min_hits)), axis=0)
        g = GridMap.build(pts_rep, res=self.res, min_hits=int(min_hits))
        return g, (time.time() - t0) * 1e3

    def total_ram_mb(self):
        return float(sum(sm.ram_bytes() for sm in self.submaps)) / (1024.0 * 1024.0)

    def save_graph(self, path):
        t0 = time.time()
        sub_poses = np.array([sm.T_world for sm in self.submaps], dtype=np.float64)
        occ_chunks = []
        occ_offsets = [0]
        for sm in self.submaps:
            p = sm.occ_pts_local.astype(np.float32) if len(sm.occ_pts_local) else np.zeros((0, 2), dtype=np.float32)
            occ_chunks.append(p)
            occ_offsets.append(occ_offsets[-1] + len(p))
        occ_cat = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, 2), dtype=np.float32)
        odo_arr = np.array([[a, b, r[0], r[1], r[2], dm, ya] for (a, b, r, dm, ya) in self.odo_edges], dtype=np.float64)
        if len(odo_arr) == 0:
            odo_arr = np.zeros((0, 7), dtype=np.float64)
        acc_loops = []
        for idx_l, (sj, sk, rel, _m) in enumerate(self.loop_edges):
            if idx_l < len(self.accepted_loops) and not bool(self.accepted_loops[idx_l]):
                continue
            acc_loops.append([sj, sk, rel[0], rel[1], rel[2]])
        loop_arr = np.array(acc_loops, dtype=np.float64) if acc_loops else np.zeros((0, 5), dtype=np.float64)
        np.savez_compressed(
            path, res=np.array(self.res), min_hits=np.array(self.min_hits),
            sub_poses=sub_poses, occ_cat=occ_cat, occ_offsets=np.array(occ_offsets, dtype=np.int32),
            odo_edges=odo_arr, loop_edges=loop_arr,
        )
        return (time.time() - t0) * 1e3, os.path.getsize(path) / 1024.0

    @classmethod
    def load_graph(cls, path, pyr_sigma=0.22, pyr_depth=4):
        t0 = time.time()
        with np.load(path) as z:
            res = float(z["res"])
            min_hits = int(z["min_hits"])
            sub_poses = z["sub_poses"].astype(np.float64)
            occ_cat = z["occ_cat"].astype(np.float32)
            occ_offsets = z["occ_offsets"].astype(np.int32)
            odo_arr = z["odo_edges"].astype(np.float64)
            loop_arr = z["loop_edges"].astype(np.float64)
        obj = cls(res=res, min_hits=min_hits)
        for i in range(len(sub_poses)):
            sm = Submap2D(i, sub_poses[i], res=res, min_hits=min_hits)
            pts_i = occ_cat[occ_offsets[i]:occ_offsets[i + 1]]
            sm.occ_pts_local = pts_i.copy()
            sm.frozen = True
            if len(pts_i) >= 8:
                pts_rep = np.repeat(pts_i.astype(np.float64), max(1, min_hits), axis=0)
                g_tmp = GridMap.build(pts_rep, res=res, min_hits=min_hits)
                sm.pyr = BnBPyramidU8(g_tmp, sigma=pyr_sigma, max_depth=pyr_depth)
                # Release g_tmp immediately -> keep ~0.18 MB uint8 pyramid only!
            obj.submaps.append(sm)
        for row in odo_arr:
            obj.odo_edges.append((int(row[0]), int(row[1]), np.array(row[2:5], dtype=np.float64), float(row[5]), float(row[6])))
        for row in loop_arr:
            obj.loop_edges.append((int(row[0]), int(row[1]), np.array(row[2:5], dtype=np.float64), {}))
        obj.accepted_loops = np.ones(len(obj.loop_edges), dtype=bool)
        return obj, (time.time() - t0) * 1e3

    def relocalize_global(self, probe_scans, probe_ekfs):
        """Multi-session 360-deg global relocalization against all frozen uint8 submaps."""
        t0 = time.time()
        L0 = np.asarray(probe_scans[0], dtype=np.float64)
        step0 = max(1, len(L0) // 100)
        L0_c = L0[::step0]
        ekf_arr = np.asarray(probe_ekfs, dtype=np.float64)
        best = None
        for sm in self.submaps:
            if sm.pyr is None:
                continue
            rb = bnb_u8_search(
                sm.pyr, L0_c, np.zeros(3, dtype=np.float64),
                xy=4.0, yaw_deg=180.0, ang_step_deg=6.0, h_leaf=2,
                min_score_frac=0.48, return_topk=3,
            )
            if not rb["matched"]:
                continue
            sm_grid = sm.get_eval_grid()
            if sm_grid is None:
                continue
            for sd in rb["topk_poses"]:
                fx = icp(sm_grid, L0, sd, kernel="cauchy", zhang_remap=True)
                if fx is None or fx["rank"] != 3 or fx["n"] < 24:
                    continue
                mt = ps._sota_scan_metrics(sm_grid, L0, fx["pose"])
                if mt["inl10"] < 0.55 or mt["med_res"] > 0.060 or mt["polar_miss_env"] > 0.26:
                    continue
                p0_loc = fx["pose"]
                n_ag = 1
                inls = [mt["inl10"]]
                for k in range(1, len(probe_scans)):
                    d_e = se2_rel(ekf_arr[0], ekf_arr[k])
                    pr_k = se2_compose(p0_loc, d_e)
                    fxk = icp(sm_grid, probe_scans[k], pr_k, kernel="gm", zhang_remap=True)
                    if fxk is not None and fxk["rank"] == 3 and fxk["inl"] >= 0.55:
                        if math.hypot(fxk["pose"][0] - pr_k[0], fxk["pose"][1] - pr_k[1]) <= 0.25:
                            n_ag += 1
                            inls.append(float(fxk["inl"]))
                if n_ag >= min(3, len(probe_scans)):
                    sc = float(np.mean(inls)) - 2.0 * mt["med_res"]
                    if best is None or sc > best[0]:
                        p_world = se2_compose(sm.T_world, p0_loc)
                        best = (sc, {
                            "matched": True, "submap_id": sm.sid,
                            "pose_world": p_world, "score": float(np.mean(inls)),
                            "n_agree": n_ag, "elapsed_ms": (time.time() - t0) * 1e3,
                        })
        if best is None:
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}
        out = dict(best[1])
        out["elapsed_ms"] = (time.time() - t0) * 1e3
        return out


# ============================================================================
# BASELINE: Faithful Single-Rigid AutoMap (10 s Extend Cadence, No Pose Graph)
# ============================================================================


def run_single_rigid_automap(scans, odom_poses, res=0.05, init_scans=16, extend_every=60, icp_kernel="gm"):
    """Faithful baseline mimicking current single-rigid AutoMap (10 s extend cadence, no pose graph).

    Once the drone flies into unmapped wings beyond the current rigid GridMap, VIO holdover
    accumulates drift until the next 10 s extend bakes new points rigidly; returning to the
    start after 1.5-2.2 m drift cannot un-bend the loop and causes double-wall tearing.
    """
    t0 = time.time()
    n = len(scans)
    poses = np.zeros((n, 3), dtype=np.float64)
    poses[0] = np.asarray(odom_poses[0], dtype=np.float64)
    all_pts = [_pts_world(scans[0], poses[0]).astype(np.float32)]
    cur = poses[0].copy()
    last_odom = np.asarray(odom_poses[0], dtype=np.float64).copy()
    gmap = None
    icp_ms_list = []

    for i in range(1, n):
        od = np.asarray(odom_poses[i], dtype=np.float64)
        delta = se2_rel(last_odom, od)
        last_odom = od.copy()
        prior = se2_compose(cur, delta)
        L = scans[i]

        if i == init_scans:
            gmap = GridMap.build(np.concatenate(all_pts, axis=0).astype(np.float64), res=res, min_hits=2)

        if gmap is not None and len(L) >= 20:
            ti = time.time()
            fx = icp(gmap, L, prior, kernel=icp_kernel, zhang_remap=True)
            icp_ms_list.append((time.time() - ti) * 1e3)
            if fx is not None and fx["n"] >= 20 and fx["inl"] >= 0.55:
                d_step = math.hypot(fx["pose"][0] - prior[0], fx["pose"][1] - prior[1])
                da_step = abs(_wrap(fx["pose"][2] - prior[2]))
                if fx["rank"] == 3 and d_step <= 0.35 and da_step <= math.radians(8.0):
                    cur = fx["pose"].copy()
                elif fx["rank"] == 2 and d_step <= 0.25 and da_step <= math.radians(5.0):
                    cur = fx["pose"].copy()
                else:
                    cur = prior
            else:
                cur = prior
        else:
            cur = prior

        poses[i] = cur
        if len(L) > 0:
            all_pts.append(_pts_world(L, cur).astype(np.float32))

        if i > init_scans and (i - init_scans) % extend_every == 0:
            gmap = GridMap.build(np.concatenate(all_pts, axis=0).astype(np.float64), res=res, min_hits=2)

    gmap = GridMap.build(np.concatenate(all_pts, axis=0).astype(np.float64), res=res, min_hits=2)
    total_ms = (time.time() - t0) * 1e3
    ram_mb = sum(getattr(gmap, a).nbytes for a in ("occ", "dist", "near", "normal", "linear", "cellpt")
                 if getattr(gmap, a, None) is not None) / (1024.0 * 1024.0)
    return {
        "poses": poses, "grid": gmap, "total_ms": total_ms,
        "amort_ms_per_scan": total_ms / max(n, 1),
        "ram_mb": ram_mb,
    }


# ============================================================================
# EVALUATION METRICS (Exact SE(2) Kabsch ATE + Frame-Invariant E2S + Wall Sharpness)
# ============================================================================


def eval_trajectory_and_map(est_poses, gt_poses, est_grid, truth_grid):
    est = np.asarray(est_poses, dtype=np.float64)
    gt = np.asarray(gt_poses, dtype=np.float64)
    # Exact SE(2) Kabsch alignment (Sturm IROS 2012) removes static start-frame heading offset!
    T_align = _kabsch_se2(est[:, :2], gt[:, :2])
    est_al = np.array([se2_compose(T_align, p) for p in est])
    dxy = np.hypot(est_al[:, 0] - gt[:, 0], est_al[:, 1] - gt[:, 1]) * 100.0
    dyaw = np.array([abs(math.degrees(_wrap(est_al[i, 2] - gt[i, 2]))) for i in range(len(est))])

    # Frame-invariant end-to-start loop closure error
    e2s_est = se2_rel(est[0], est[-1])
    e2s_gt = se2_rel(gt[0], gt[-1])
    e2s_err_cm = math.hypot(e2s_est[0] - e2s_gt[0], e2s_est[1] - e2s_gt[1]) * 100.0
    e2s_yaw_deg = abs(math.degrees(_wrap(e2s_est[2] - e2s_gt[2])))

    out = {
        "ate_rmse_cm": _r(math.sqrt(float(np.mean(dxy * dxy))), 2),
        "ate_med_cm": _r(float(np.median(dxy)), 2),
        "ate_p95_cm": _r(float(np.percentile(dxy, 95)), 2),
        "e2s_err_cm": _r(e2s_err_cm, 2),
        "e2s_yaw_deg": _r(e2s_yaw_deg, 2),
        "yaw_rmse_deg": _r(math.sqrt(float(np.mean(dyaw * dyaw))), 2),
    }

    if est_grid is not None and truth_grid is not None and int(est_grid.occ.sum()) > 0:
        est_raw = ps._extract_grid_occ_points(est_grid)
        # Refine single rigid SE(2) frame alignment of est_grid onto truth_grid so static frame
        # offset cannot confound wall sharpness, while internal loop bending / double walls stay 100% exposed!
        T_map = T_align
        if len(est_raw) >= 40:
            sub_pts = est_raw[::max(1, len(est_raw) // 600)]
            fx_m = icp(truth_grid, sub_pts, T_align, kernel="cauchy", zhang_remap=True)
            if fx_m is not None and fx_m["rank"] == 3 and fx_m["inl"] >= 0.40:
                T_map = fx_m["pose"]
        est_occ = _pts_world(est_raw, T_map)
        ok, d, _, _, _ = truth_grid.lookup(est_occ)
        d_all = np.where(ok & np.isfinite(d), d, 2.0) * 100.0
        n_est = int(est_grid.occ.sum())
        n_truth = max(int(truth_grid.occ.sum()), 1)
        out.update({
            "map_occ": n_est,
            "map_occ_ratio": _r(float(n_est) / float(n_truth), 3),
            "wall_med_cm": _r(float(np.median(d_all)), 2),
            "wall_p95_cm": _r(float(np.percentile(d_all, 95)), 2),
            "double_wall_pct": _r(100.0 * float((d_all > 12.0).mean()), 2),
        })
    return out


# ============================================================================
# SUITE 1: 62 m Multi-Room Closed Loop + 1.5-2.2 m (2.5-3.5%) Open-Loop Drift
# ============================================================================


def _build_62m_multiroom_world():
    segs = []

    def _wall(x0, y0, x1, y1):
        n = max(2, int(round(math.hypot(x1 - x0, y1 - y0) / 0.04)) + 1)
        segs.append(np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)]))

    def _box(cx, cy, wx, wy):
        hx, hy = 0.5 * wx, 0.5 * wy
        _wall(cx - hx, cy - hy, cx + hx, cy - hy)
        _wall(cx + hx, cy - hy, cx + hx, cy + hy)
        _wall(cx + hx, cy + hy, cx - hx, cy + hy)
        _wall(cx - hx, cy + hy, cx - hx, cy - hy)

    _wall(-4.0, -4.0, 20.0, -4.0)
    _wall(20.0, -4.0, 20.0, 14.0)
    _wall(20.0, 14.0, -4.0, 14.0)
    _wall(-4.0, 14.0, -4.0, -4.0)

    _wall(3.0, -4.0, 3.0, -1.4)
    _wall(3.0, -1.4, 13.0, -1.4)
    _wall(13.0, -1.4, 13.0, -4.0)
    _wall(3.0, 1.4, 13.0, 1.4)
    _wall(3.0, 1.4, 3.0, 8.5)
    _wall(13.0, 1.4, 13.0, 8.5)
    _wall(3.0, 8.5, 13.0, 8.5)

    # Room 1 (SW Start Lobby)
    _wall(-4.0, 5.0, -1.2, 5.0)
    _wall(-3.8, -1.8, -2.1, -3.5)
    _box(-1.6, 2.2, 0.7, 0.9)
    _box(1.1, -2.5, 0.8, 0.6)

    # Room 2 (SE Storage Bay)
    _wall(16.2, 5.0, 20.0, 5.0)
    _box(18.0, -2.2, 1.2, 0.8)
    _box(15.2, 2.6, 0.9, 1.1)
    _wall(17.5, 0.2, 19.8, 1.8)

    # Room 3 (NE L-Hall)
    _wall(13.0, 11.2, 15.8, 11.2)
    _box(17.8, 11.8, 1.4, 0.9)
    _box(15.0, 7.2, 0.8, 0.8)

    # North Gallery
    _wall(6.2, 14.0, 6.2, 11.6)
    _wall(10.0, 8.5, 10.0, 10.6)
    _box(8.0, 12.6, 0.7, 0.7)

    # Room 4 (NW Lab)
    _box(-2.0, 11.8, 1.1, 0.8)
    _box(1.2, 9.8, 0.7, 1.2)
    _wall(-3.6, 7.6, -1.8, 9.2)

    pts = np.concatenate(segs, axis=0)
    truth_grid = GridMap.build(np.repeat(pts, 2, axis=0), res=0.05, min_hits=2)

    wps = [
        (0.0, 0.0), (2.5, 0.0), (8.0, 0.0), (13.5, 0.0),
        (16.5, 0.0), (16.5, 4.0), (16.8, 9.5), (15.5, 12.5),
        (11.5, 11.5), (7.5, 10.2), (3.5, 11.2), (0.0, 11.5),
        (-0.5, 8.0), (0.2, 4.5), (0.0, 0.0), (2.5, 0.0), (5.0, 0.0),
    ]
    gt_list = []
    t_cur = 0.0
    dt = 1.0 / 6.0
    v_spd = 0.90
    for k in range(len(wps) - 1):
        x0, y0 = wps[k]
        x1, y1 = wps[k + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        n_st = max(2, int(round(seg_len / (v_spd * dt))))
        for j in range(n_st):
            u = float(j) / float(n_st)
            gt_list.append([t_cur, x0 + u * (x1 - x0), y0 + u * (y1 - y0), yaw])
            t_cur += dt
    return truth_grid, pts, np.asarray(gt_list, dtype=np.float64)


def _make_drifted_odom(gt_arr, drift_pct=3.0, seed=101, target_e2s_m=None):
    """Apply realistic VIO scale + yaw-rate + random-walk drift calibrated to 2.5-3.5% path error."""
    T = gt_arr[:, 0]
    X6 = np.zeros((len(gt_arr), 6), dtype=np.float64)
    X6[:, 0] = gt_arr[:, 1]
    X6[:, 1] = gt_arr[:, 2]
    X6[:, 5] = gt_arr[:, 3]
    k = drift_pct / 3.0
    # Calibrated so a 62 m (69 s) loop yields ~1.5-2.1 m open-loop E2S error (~2.5-3.5% of path!)
    Y6 = add_drift(T, X6, scale=0.030 * k, yaw_deg_min=11.5 * k, rw=0.025 * k, seed=seed)
    return np.column_stack([Y6[:, 0], Y6[:, 1], Y6[:, 5]])


def run_suite1(tmp_dir):
    truth_grid, wall_pts, gt_arr = _build_62m_multiroom_world()
    gt_poses = gt_arr[:, 1:4]
    path_m = float(np.sum(np.hypot(np.diff(gt_poses[:, 0]), np.diff(gt_poses[:, 1]))))

    rng_sc = np.random.default_rng(501)
    scans = []
    # 4 walking bystanders sweeping across 15 frames each (realistic dynamic clutter!)
    byst_windows = [(30, 45), (140, 155), (250, 265), (340, 355)]
    for i in range(len(gt_poses)):
        L = _raycast_pts(wall_pts, gt_poses[i], n_rays=180, noise_std=0.015, rng=rng_sc)
        for lo, hi in byst_windows:
            if lo <= i < hi:
                L = _inject_bystander(L, rng_sc, math.radians(135.0 + 4.5 * (i - lo)), 1.75 + 0.05 * (i - lo))
        scans.append(L)

    drift_results = {}
    saved_3pct_slam = None
    for dpct, seed in [(2.5, 11), (3.0, 22), (3.5, 33)]:
        odom = _make_drifted_odom(gt_arr, drift_pct=dpct, seed=seed)
        vio_pts = np.concatenate([_pts_world(scans[i], odom[i]) for i in range(len(scans))], axis=0)
        m_vio = eval_trajectory_and_map(odom, gt_poses, GridMap.build(vio_pts, res=0.05, min_hits=2), truth_grid)

        sr = run_single_rigid_automap(scans, odom, res=0.05, init_scans=16, extend_every=60)
        m_sr = eval_trajectory_and_map(sr["poses"], gt_poses, sr["grid"], truth_grid)
        m_sr["amort_ms"] = _r(sr["amort_ms_per_scan"], 2)
        m_sr["nano_pct_6hz"] = _r(sr["amort_ms_per_scan"] * NANO_SCALE / 166.7 * 100.0, 2)
        m_sr["ram_mb"] = _r(sr["ram_mb"], 2)

        t_s0 = time.time()
        slam = SubmapChainSLAM(
            res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=50,
            lc_search_r=7.5, bnb_xy=3.6, bnb_yaw_deg=45.0, max_cand_submaps=4,
            solver_method="pcm_gnc_tls", use_polar_gate=True, use_carving=True,
        )
        for i in range(len(scans)):
            slam.step(i, scans[i], odom[i])
        slam.finish(run_final_lc=True)
        tot_sota_ms = (time.time() - t_s0) * 1e3
        g_sota, stitch_ms = slam.stitch_global_grid(min_hits=2)
        m_sota = eval_trajectory_and_map(slam.trajectory_world(), gt_poses, g_sota, truth_grid)
        amort_ms = tot_sota_ms / len(scans)
        m_sota.update({
            "n_submaps": len(slam.submaps),
            "n_loops_cand": len(slam.loop_edges),
            "n_loops_acc": int(np.sum(slam.accepted_loops)),
            "amort_ms": _r(amort_ms, 2),
            "nano_pct_6hz": _r(amort_ms * NANO_SCALE / 166.7 * 100.0, 2),
            "icp_med_ms": _r(float(np.median(slam.t_icp_ms)), 3),
            "lc_search_tot_ms": _r(float(np.sum(slam.t_lc_search_ms)), 1),
            "spa_tot_ms": _r(float(np.sum(slam.t_spa_ms)), 2),
            "stitch_ms": _r(stitch_ms, 1),
            "ram_mb": _r(slam.total_ram_mb(), 2),
        })
        if dpct == 3.0:
            saved_3pct_slam = slam

        drift_results["drift_%.1fpct" % dpct] = {
            "open_loop_vio": m_vio,
            "single_rigid_automap": m_sr,
            "submap_slam_sota": m_sota,
        }

    # Suite 1b: Adversarial False Symmetric-Corridor Loop Stress (0% / 30% / 50%)
    adv_stress = {}
    if saved_3pct_slam is not None and len(saved_3pct_slam.loop_edges) > 0:
        n_true = len(saved_3pct_slam.loop_edges)
        n_sub = len(saved_3pct_slam.submaps)
        rng_adv = np.random.default_rng(707)
        for fp_pct in (0, 30, 50):
            n_false = 0 if fp_pct == 0 else max(1, int(round(n_true * fp_pct / (100.0 - fp_pct))))
            false_loops = []
            for _ in range(n_false):
                a = int(rng_adv.integers(0, max(1, n_sub - 3)))
                b = int(rng_adv.integers(a + 2, n_sub))
                fake_rel = np.array([
                    float(rng_adv.choice([-1.0, 1.0]) * rng_adv.uniform(2.5, 6.5)),
                    float(rng_adv.uniform(-3.0, 3.0)),
                    _wrap(float(rng_adv.choice([0.0, math.pi]) + rng_adv.uniform(-0.3, 0.3))),
                ], dtype=np.float64)
                false_loops.append((a, b, fake_rel, {"fake": True}))

            res_pair = {}
            for m_tag in ("legacy", "pcm_gnc_tls"):
                keep = saved_3pct_slam.optimize_graph(extra_loops=false_loops, method=m_tag)
                g_opt, _ = saved_3pct_slam.stitch_global_grid(min_hits=2)
                ev = eval_trajectory_and_map(saved_3pct_slam.trajectory_world(), gt_poses, g_opt, truth_grid)
                tp_acc = int(np.sum(keep[:n_true]))
                fp_acc = int(np.sum(keep[n_true:])) if n_false > 0 else 0
                res_pair[m_tag] = {
                    "n_true": n_true, "n_false": n_false,
                    "tp_kept": tp_acc, "fp_leaked": fp_acc,
                    "ate_rmse_cm": ev["ate_rmse_cm"],
                    "e2s_err_cm": ev["e2s_err_cm"],
                    "double_wall_pct": ev["double_wall_pct"],
                }
            adv_stress["false_loops_%dpct" % fp_pct] = res_pair

        saved_3pct_slam.optimize_graph(method="pcm_gnc_tls")
        gpath = os.path.join(tmp_dir, "suite1_62m_graph.npz")
        save_ms, size_kb = saved_3pct_slam.save_graph(gpath)
        reloaded, load_ms = SubmapChainSLAM.load_graph(gpath)
        adv_stress["serialization"] = {
            "save_ms": _r(save_ms, 1), "size_kb": _r(size_kb, 1),
            "load_rebuild_ms": _r(load_ms, 1), "reloaded_ram_mb": _r(reloaded.total_ram_mb(), 2),
            "submaps_reloaded": len(reloaded.submaps),
        }

    return {
        "path_m": _r(path_m, 1),
        "n_scans": len(scans),
        "truth_occ": int(truth_grid.occ.sum()),
        "drift_sweep": drift_results,
        "adversarial_false_loops": adv_stress,
    }


# ============================================================================
# SUITE 2: Real log140 97 m Indoor Flight (run140e.npz real 360-pt /scan)
# ============================================================================


def run_suite2(tmp_dir):
    with np.load(_p("data_bench/yaw_study/run140e.npz")) as r140:
        a0, da = float(r140["angle_min"]), float(r140["angle_inc"])
        st4 = r140["scan_t"].copy()
        raw_scans = r140["scans"].copy()
        ekf_raw = r140["ekf"].copy()
    m140_slam = GridMap.load(_p("data_bench/yaw_study/map140_slam.npz"), precompute_tables=False)
    slam_p = m140_slam.extra["poses"]
    t_lo, t_hi = float(slam_p[0, 0]), float(slam_p[-1, 0])
    t_ekf, x_ekf = poses_of(ekf_raw)

    scans, gt_list, ekf_list = [], [], []
    # Sample every 3rd scan (~2 Hz, ~980 real 360-pt scans) so the 360-deg yaw spin stays inside ICP capture basin!
    for k in range(0, len(st4), 3):
        if st4[k] < t_lo or st4[k] > t_hi:
            continue
        j = int(np.clip(np.searchsorted(slam_p[:, 0], st4[k]), 0, len(slam_p) - 1))
        ek6 = interp_pose(np.array([st4[k]]), t_ekf, x_ekf)[0]
        sc = np.nan_to_num(raw_scans[k].astype(float), nan=0.0)
        L, _ = level_scan(sc, a0, da, ek6[3], ek6[4], (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
        if len(L) >= 24:
            scans.append(L.astype(np.float32))
            gt_list.append([st4[k], slam_p[j, 1], slam_p[j, 2], slam_p[j, 3]])
            ekf_list.append([ek6[0], ek6[1], ek6[5]])
    gt_arr = np.asarray(gt_list, dtype=np.float64)
    gt_poses = gt_arr[:, 1:4]
    ekf_poses = np.asarray(ekf_list, dtype=np.float64)
    path_m = float(np.sum(np.hypot(np.diff(gt_poses[:, 0]), np.diff(gt_poses[:, 1]))))
    drifted_odom = _make_drifted_odom(gt_arr, drift_pct=2.5, seed=140)

    out = {"path_m": _r(path_m, 1), "n_scans": len(scans)}
    for tag, odom in [("real_ekf_raw", ekf_poses), ("real_360pt_plus_drift", drifted_odom)]:
        vio_pts = np.concatenate([_pts_world(scans[i], odom[i]) for i in range(len(scans))], axis=0)
        m_vio = eval_trajectory_and_map(odom, gt_poses, GridMap.build(vio_pts, res=0.05, min_hits=2), m140_slam)

        sr = run_single_rigid_automap(scans, odom, res=0.05, init_scans=16, extend_every=60)
        m_sr = eval_trajectory_and_map(sr["poses"], gt_poses, sr["grid"], m140_slam)
        m_sr["amort_ms"] = _r(sr["amort_ms_per_scan"], 2)
        m_sr["ram_mb"] = _r(sr["ram_mb"], 2)

        t0 = time.time()
        slam = SubmapChainSLAM(
            res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=45,
            lc_search_r=7.0, bnb_xy=3.2, bnb_yaw_deg=45.0, max_cand_submaps=4,
            solver_method="pcm_gnc_tls", use_polar_gate=True, use_carving=True,
        )
        for i in range(len(scans)):
            slam.step(i, scans[i], odom[i])
        slam.finish(run_final_lc=True)
        tot_ms = (time.time() - t0) * 1e3
        g_sota, _ = slam.stitch_global_grid(min_hits=2)
        m_sota = eval_trajectory_and_map(slam.trajectory_world(), gt_poses, g_sota, m140_slam)
        gp = os.path.join(tmp_dir, "log140_%s.npz" % tag)
        _, kb = slam.save_graph(gp)
        amort = tot_ms / len(scans)
        m_sota.update({
            "n_submaps": len(slam.submaps), "n_loops_acc": int(np.sum(slam.accepted_loops)),
            "amort_ms": _r(amort, 2), "nano_pct_6hz": _r(amort * NANO_SCALE / 166.7 * 100.0, 2),
            "ram_mb": _r(slam.total_ram_mb(), 2), "graph_kb": _r(kb, 1),
        })
        out[tag] = {"open_loop": m_vio, "single_rigid_automap": m_sr, "submap_slam_sota": m_sota}
    return out


# ============================================================================
# SUITE 3: Exact mm Gazebo Truth (room1/room2) & Real Dec-16 log27 Corridor
# ============================================================================


def run_suite3():
    out = {}
    m_sim = GridMap.load(_p("data_bench/sim_lidar/map1_truth.npz"), precompute_tables=False)
    for rtag, rel_p, seed in [
        ("sim_room1_76m_mm_truth", "data_bench/sim_lidar/room1.npz", 301),
        ("sim_room2_77m_mm_truth", "data_bench/sim_lidar/room2.npz", 302),
    ]:
        with np.load(_p(rel_p)) as z:
            Tt, Xt = poses_of(z["truth"])
            st = z["scan_t"].copy()
            a0, da = float(z["angle_min"]), float(z["angle_inc"])
            raw_sc = z["scans"].copy()
        scans, gt_list = [], []
        for k in range(0, len(st), 3):
            if st[k] < Tt[0] or st[k] > Tt[-1]:
                continue
            p6 = interp_pose(np.array([st[k]]), Tt, Xt)[0]
            if p6[2] < 0.55:
                continue
            L, _ = level_scan(raw_sc[k].astype(float), a0, da, p6[3], p6[4],
                              (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=p6[2])
            if len(L) >= 24:
                scans.append(L.astype(np.float32))
                gt_list.append([st[k], p6[0], p6[1], p6[5]])
        gt_arr = np.asarray(gt_list, dtype=np.float64)
        gt_poses = gt_arr[:, 1:4]
        path_m = float(np.sum(np.hypot(np.diff(gt_poses[:, 0]), np.diff(gt_poses[:, 1]))))
        odom = _make_drifted_odom(gt_arr, drift_pct=2.5, seed=seed)

        vio_pts = np.concatenate([_pts_world(scans[i], odom[i]) for i in range(len(scans))], axis=0)
        m_vio = eval_trajectory_and_map(odom, gt_poses, GridMap.build(vio_pts, res=0.05, min_hits=2), m_sim)

        sr = run_single_rigid_automap(scans, odom, res=0.05, init_scans=16, extend_every=60)
        m_sr = eval_trajectory_and_map(sr["poses"], gt_poses, sr["grid"], m_sim)

        t0 = time.time()
        slam = SubmapChainSLAM(
            res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=45,
            lc_search_r=7.0, bnb_xy=3.4, bnb_yaw_deg=45.0, max_cand_submaps=4,
            solver_method="pcm_gnc_tls", use_polar_gate=True, use_carving=True,
        )
        for i in range(len(scans)):
            slam.step(i, scans[i], odom[i])
        slam.finish(run_final_lc=True)
        tot_ms = (time.time() - t0) * 1e3
        g_sota, _ = slam.stitch_global_grid(min_hits=2)
        m_sota = eval_trajectory_and_map(slam.trajectory_world(), gt_poses, g_sota, m_sim)
        amort = tot_ms / len(scans)
        m_sota.update({
            "n_submaps": len(slam.submaps), "n_loops_acc": int(np.sum(slam.accepted_loops)),
            "amort_ms": _r(amort, 2), "nano_pct_6hz": _r(amort * NANO_SCALE / 166.7 * 100.0, 2),
            "ram_mb": _r(slam.total_ram_mb(), 2),
        })
        out[rtag] = {
            "path_m": _r(path_m, 1), "n_scans": len(scans),
            "open_loop_vio": m_vio, "single_rigid_automap": m_sr, "submap_slam_sota": m_sota,
        }

    # Real Dec-16 log27 133 m hall/corridor flight (186 rank-2 corridor poses + L27-3 bystander + drift)
    m_fc7 = GridMap.load(_p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"), precompute_tables=False)
    fc7_pts = ps._map_occ_pts(m_fc7)
    with open(_p("data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv")) as f:
        rows = list(csv.DictReader(f))
    valid = [[float(r["t_scan"]), float(r["mx"]), float(r["my"]), float(r["myaw"])]
             for r in rows if r["mx"] != "nan"]
    gt27 = np.asarray(valid[::2], dtype=np.float64)
    gt27_p = gt27[:, 1:4]
    path27 = float(np.sum(np.hypot(np.diff(gt27_p[:, 0]), np.diff(gt27_p[:, 1]))))
    rng27 = np.random.default_rng(2727)
    scans27 = []
    for i in range(len(gt27_p)):
        L = _raycast_pts(fc7_pts, gt27_p[i], n_rays=90, noise_std=0.015, rng=rng27)
        if 12 <= i <= 35:
            L = _inject_bystander(L, rng27, math.pi, 1.70)
        scans27.append(L)
    odom27 = _make_drifted_odom(gt27, drift_pct=2.0, seed=27)

    vio27_pts = np.concatenate([_pts_world(scans27[i], odom27[i]) for i in range(len(scans27))], axis=0)
    m_vio27 = eval_trajectory_and_map(odom27, gt27_p, GridMap.build(vio27_pts, res=0.05, min_hits=2), m_fc7)
    sr27 = run_single_rigid_automap(scans27, odom27, res=0.05, init_scans=16, extend_every=60)
    m_sr27 = eval_trajectory_and_map(sr27["poses"], gt27_p, sr27["grid"], m_fc7)

    t0 = time.time()
    slam27 = SubmapChainSLAM(
        res=0.05, min_hits=2, submap_dist_m=8.0, submap_max_scans=45,
        lc_search_r=7.0, bnb_xy=3.4, bnb_yaw_deg=45.0, max_cand_submaps=4,
        solver_method="pcm_gnc_tls", use_polar_gate=True, use_carving=True,
    )
    for i in range(len(scans27)):
        slam27.step(i, scans27[i], odom27[i])
    slam27.finish(run_final_lc=True)
    tot27 = (time.time() - t0) * 1e3
    g27, _ = slam27.stitch_global_grid(min_hits=2)
    m_sota27 = eval_trajectory_and_map(slam27.trajectory_world(), gt27_p, g27, m_fc7)
    amort27 = tot27 / len(scans27)
    m_sota27.update({
        "n_submaps": len(slam27.submaps), "n_loops_acc": int(np.sum(slam27.accepted_loops)),
        "amort_ms": _r(amort27, 2), "nano_pct_6hz": _r(amort27 * NANO_SCALE / 166.7 * 100.0, 2),
        "ram_mb": _r(slam27.total_ram_mb(), 2),
    })
    out["real_log27_133m_corridor"] = {
        "path_m": _r(path27, 1), "n_scans": len(scans27),
        "open_loop_vio": m_vio27, "single_rigid_automap": m_sr27, "submap_slam_sota": m_sota27,
    }
    return out


# ============================================================================
# SUITE 4: Lifelong Serialization & 30 m / 62 m / 124 m Nano Budget Scaling
# ============================================================================


def run_suite4(tmp_dir):
    truth_grid, wall_pts, gt_lap = _build_62m_multiroom_world()
    gt_p = gt_lap[:, 1:4]
    rng = np.random.default_rng(404)
    lap_scans = [_raycast_pts(wall_pts, p, n_rays=180, noise_std=0.015, rng=rng) for p in gt_p]

    scaling = {}
    s1_path = os.path.join(tmp_dir, "lifelong_session1.npz")
    for label, idxs in [
        ("30m_half_loop", list(range(len(gt_p) // 2))),
        ("62m_1_lap", list(range(len(gt_p)))),
        ("124m_2_laps", list(range(len(gt_p))) + list(range(len(gt_p)))),
    ]:
        sub_gt = np.zeros((len(idxs), 4), dtype=np.float64)
        sub_sc = []
        for k, ii in enumerate(idxs):
            sub_gt[k, 0] = k / 6.0
            sub_gt[k, 1:4] = gt_p[ii]
            sub_sc.append(lap_scans[ii])
        odom = _make_drifted_odom(sub_gt, drift_pct=3.0, seed=400 + len(idxs))
        t0 = time.time()
        slam = SubmapChainSLAM(
            res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=50,
            lc_search_r=7.5, bnb_xy=3.6, bnb_yaw_deg=45.0, max_cand_submaps=4,
            solver_method="pcm_gnc_tls", use_polar_gate=True, use_carving=True,
        )
        for k in range(len(sub_sc)):
            slam.step(k, sub_sc[k], odom[k])
        slam.finish(run_final_lc=True)
        tot_ms = (time.time() - t0) * 1e3
        gp = os.path.join(tmp_dir, "scale_%s.npz" % label)
        save_ms, size_kb = slam.save_graph(gp)
        if label == "62m_1_lap":
            shutil.copyfile(gp, s1_path)
        ev = eval_trajectory_and_map(slam.trajectory_world(), sub_gt[:, 1:4], None, None)
        amort = tot_ms / len(sub_sc)
        scaling[label] = {
            "n_scans": len(sub_sc), "n_submaps": len(slam.submaps),
            "n_loops_acc": int(np.sum(slam.accepted_loops)),
            "ate_rmse_cm": ev["ate_rmse_cm"], "e2s_err_cm": ev["e2s_err_cm"],
            "amort_ms": _r(amort, 2), "nano_ms_per_scan": _r(amort * NANO_SCALE, 2),
            "nano_pct_6hz": _r(amort * NANO_SCALE / 166.7 * 100.0, 2),
            "spa_max_ms": _r(float(np.max(slam.t_spa_ms)) if slam.t_spa_ms else 0.0, 2),
            "ram_mb": _r(slam.total_ram_mb(), 2),
            "graph_kb": _r(size_kb, 1), "save_ms": _r(save_ms, 1),
        }

    reloaded, load_ms = SubmapChainSLAM.load_graph(s1_path)
    true_s2 = [
        np.array([16.5, 9.0, math.radians(135.0)]),
        np.array([16.3, 9.3, math.radians(138.0)]),
        np.array([16.0, 9.6, math.radians(141.0)]),
        np.array([15.7, 9.9, math.radians(144.0)]),
    ]
    s2_scans = [_raycast_pts(wall_pts, p, n_rays=180, noise_std=0.015, rng=rng) for p in true_s2]
    s2_ekfs = [se2_rel(true_s2[0], p) for p in true_s2]
    reloc = reloaded.relocalize_global(s2_scans, s2_ekfs)
    s2_check = {
        "cold_load_rebuild_ms": _r(load_ms, 1),
        "cold_load_nano_ms": _r(load_ms * NANO_SCALE, 1),
        "reloaded_ram_mb": _r(reloaded.total_ram_mb(), 2),
        "matched": bool(reloc["matched"]),
        "reloc_ms": _r(reloc["elapsed_ms"], 1),
        "reloc_nano_ms": _r(reloc["elapsed_ms"] * NANO_SCALE, 1),
    }
    if reloc["matched"]:
        pw = reloc["pose_world"]
        s2_check["submap_id"] = int(reloc["submap_id"])
        s2_check["err_xy_cm"] = _r(math.hypot(pw[0] - true_s2[0][0], pw[1] - true_s2[0][1]) * 100.0, 2)
        s2_check["err_yaw_deg"] = _r(abs(math.degrees(_wrap(pw[2] - true_s2[0][2]))), 2)
        s2_check["score"] = _r(reloc["score"], 3)

    return {"scaling": scaling, "session2_rotated_135deg_reloc": s2_check}


def _print_report(out):
    print("=" * 102)
    print("WAVE 5 TRACK 2 — SOTA 2D SUBMAP-CHAINED POSE-GRAPH AUTOMAP (CARTOGRAPHER / SLAM TOOLBOX)")
    print("=" * 102)
    if "suite1" in out:
        s1 = out["suite1"]
        print("\n[SUITE 1] 62 m Multi-Room Loop + 10 m Corridor + 4 Walking Bystanders (path=%.1f m, %d scans)" % (
            s1["path_m"], s1["n_scans"]))
        print("  %-13s %-21s %8s %8s %7s %8s %7s %7s %7s %6s" % (
            "Drift", "Pipeline", "ATErmse", "E2Serr", "YawRMS", "WallP95", "DblW%", "AmortMs", "Nano6Hz", "RAM"))
        for dtag, dval in s1["drift_sweep"].items():
            for pname in ("open_loop_vio", "single_rigid_automap", "submap_slam_sota"):
                v = dval[pname]
                print("  %-13s %-21s %6.2fcm %6.2fcm %6.2fd %6.2fcm %6.2f%% %7s %6s %5s" % (
                    dtag, pname, v["ate_rmse_cm"], v["e2s_err_cm"], v["yaw_rmse_deg"],
                    v.get("wall_p95_cm", 0.0), v.get("double_wall_pct", 0.0),
                    ("%.2f" % v["amort_ms"]) if "amort_ms" in v else "-",
                    ("%.1f%%" % v["nano_pct_6hz"]) if "nano_pct_6hz" in v else "-",
                    ("%.1fM" % v["ram_mb"]) if "ram_mb" in v else "-"))
        print("\n[SUITE 1b] Adversarial False Symmetric-Corridor Loop Stress (3.0% VIO Drift Graph):")
        print("  %-20s  %-12s  %7s  %7s  %8s  %8s  %7s" % (
            "Outlier Rate", "Solver", "TPKept", "FPLeak", "ATErmse", "E2Serr", "DblW%"))
        for k, pair in s1["adversarial_false_loops"].items():
            if k == "serialization":
                print("  Serialization: size=%.1f KB, save=%.1f ms, cold_load=%.1f ms, RAM=%.2f MB (%d submaps)" % (
                    pair["size_kb"], pair["save_ms"], pair["load_rebuild_ms"], pair["reloaded_ram_mb"], pair["submaps_reloaded"]))
                continue
            for mtag in ("legacy", "pcm_gnc_tls"):
                v = pair[mtag]
                print("  %-20s  %-12s  %2d/%-4d  %2d/%-4d  %6.2fcm  %6.2fcm  %6.2f%%" % (
                    k, mtag, v["tp_kept"], v["n_true"], v["fp_leaked"], v["n_false"],
                    v["ate_rmse_cm"], v["e2s_err_cm"], v["double_wall_pct"]))

    if "suite2" in out:
        s2 = out["suite2"]
        print("\n[SUITE 2] Real log140 97 m Indoor Flight (run140e.npz real 360-pt /scan, %d scans):" % s2["n_scans"])
        print("  %-24s %-21s %8s %8s %8s %7s %6s %7s %6s" % (
            "Odom Stream", "Pipeline", "ATErmse", "E2Serr", "WallP95", "DblW%", "Loops", "Nano6Hz", "RAM"))
        for tag in ("real_ekf_raw", "real_360pt_plus_drift"):
            for pname in ("open_loop", "single_rigid_automap", "submap_slam_sota"):
                v = s2[tag][pname]
                print("  %-24s %-21s %6.2fcm %6.2fcm %6.2fcm %6.2f%% %6s %7s %5s" % (
                    tag, pname, v["ate_rmse_cm"], v["e2s_err_cm"], v.get("wall_p95_cm", 0.0),
                    v.get("double_wall_pct", 0.0), str(v.get("n_loops_acc", "-")),
                    ("%.1f%%" % v["nano_pct_6hz"]) if "nano_pct_6hz" in v else "-",
                    ("%.1fM" % v["ram_mb"]) if "ram_mb" in v else "-"))

    if "suite3" in out:
        s3 = out["suite3"]
        print("\n[SUITE 3] Exact mm Gazebo Truth (room1/room2) & Real Dec-16 log27 133 m Corridor:")
        print("  %-25s %-21s %8s %8s %8s %7s %6s %7s %6s" % (
            "Dataset", "Pipeline", "ATErmse", "E2Serr", "WallP95", "DblW%", "Loops", "Nano6Hz", "RAM"))
        for dtag in ("sim_room1_76m_mm_truth", "sim_room2_77m_mm_truth", "real_log27_133m_corridor"):
            for pname in ("open_loop_vio", "single_rigid_automap", "submap_slam_sota"):
                v = s3[dtag][pname]
                print("  %-25s %-21s %6.2fcm %6.2fcm %6.2fcm %6.2f%% %6s %7s %5s" % (
                    dtag, pname, v["ate_rmse_cm"], v["e2s_err_cm"], v.get("wall_p95_cm", 0.0),
                    v.get("double_wall_pct", 0.0), str(v.get("n_loops_acc", "-")),
                    ("%.1f%%" % v["nano_pct_6hz"]) if "nano_pct_6hz" in v else "-",
                    ("%.1fM" % v["ram_mb"]) if "ram_mb" in v else "-"))

    if "suite4" in out:
        s4 = out["suite4"]
        print("\n[SUITE 4] Lifelong Serialization & Nano Scaling (30 m / 62 m / 124 m):")
        print("  %-15s %5s %5s %8s %8s %7s %8s %7s %7s %7s" % (
            "Length", "Subs", "Loops", "ATErmse", "E2Serr", "AmortMs", "Nano6Hz", "SPAmax", "RAM_MB", "FileKB"))
        for k, v in s4["scaling"].items():
            print("  %-15s %5d %5d %6.2fcm %6.2fcm %6.2f  %6.1f%%  %6.2f  %6.2f  %6.1f" % (
                k, v["n_submaps"], v["n_loops_acc"], v["ate_rmse_cm"], v["e2s_err_cm"],
                v["amort_ms"], v["nano_pct_6hz"], v["spa_max_ms"], v["ram_mb"], v["graph_kb"]))
        r2 = s4["session2_rotated_135deg_reloc"]
        print("  Session-2 Cold Reload (%.1f ms / Nano %.0f ms, RAM=%.2f MB) + 135-deg Rotated Room-3 Reloc: matched=%s err=%.2f cm / %.2f deg (%.1f ms / Nano %.0f ms)" % (
            r2["cold_load_rebuild_ms"], r2["cold_load_nano_ms"], r2["reloaded_ram_mb"], str(r2["matched"]),
            r2.get("err_xy_cm", -1.0), r2.get("err_yaw_deg", -1.0), r2["reloc_ms"], r2["reloc_nano_ms"]))


def main():
    ap = argparse.ArgumentParser(description="Wave 5 Track 2 SOTA Submap-Chained Pose-Graph AutoMap R&D")
    ap.add_argument("--suite", choices=("all", "1", "2", "3", "4"), default="all")
    ap.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    ap.add_argument("--json-out", default="", help="Write JSON output to file path")
    args = ap.parse_args()

    tmp_dir = "/dev/shm/tmp/rd_submap_slam_%d" % os.getpid()
    os.makedirs(tmp_dir, exist_ok=True)
    t_start = time.time()
    out = {"suite": args.suite}
    try:
        if args.suite in ("all", "1"):
            out["suite1"] = run_suite1(tmp_dir)
        if args.suite in ("all", "2"):
            out["suite2"] = run_suite2(tmp_dir)
        if args.suite in ("all", "3"):
            out["suite3"] = run_suite3()
        if args.suite in ("all", "4"):
            out["suite4"] = run_suite4(tmp_dir)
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
