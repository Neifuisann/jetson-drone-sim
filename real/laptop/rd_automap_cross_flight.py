#!/usr/bin/env python3
"""Cross-Flight Real-Scan AutoMap Multi-Session Relocalization & Dynamic-Clutter Stress R&D.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_automap_cross_flight.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_automap_cross_flight.py --json
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_automap_cross_flight.py --json-out /dev/shm/tmp/am_rd.json

Why this harness exists:
  Stress-tests AutoMap (real/jetson/pos_supervisor.py) + GridMap/icp/_search_vol
  (real/loopclose/scan_loc.py) across real multi-flight recordings:
    - Dec-16 real hall auto_maps: jetson_20261216_2 (0754), jetson_20261216_3 (0854),
      fc_20261216_4 (fc4 / log25), fc_20261216_7 (fc7 / log26+27)
    - fc_20261216_6/7 pos_lidar CSVs & vio_live.log live AutoMap outcomes
    - log140 real 360-pt /scan (data_bench/yaw_study/run140e.npz + map140_first20/60.npz)
    - flight_20261212_1831 real 360-pt /scan (run.npz + selfmap_20261212_113203.npz)
    - Distinct distractors: data_bench/sim_lidar/map1_truth.npz + synthetic distinct rooms

  Benchmarks 5 suites and compares current production vs lightweight prototype fixes:
    1. Cross-flight warm-start (fc4 <-> fc7, all 4 Dec-16 maps) + cross-room false-lock ROC.
    2. 0..360 deg rotated takeoff yaw sweep (24 headings every 15 deg + 1-deg dead-zone scan)
       + moving rotated takeoff prior_from_hint() verification.
    3. 20-50% moved furniture & 1-3 walking bystanders (0 deg and rotated takeoffs).
    4. Multi-wing extended-map anchor coverage (fc7 & 5-wing 16 m corridor) + pool latency scaling.
    5. 5-flight sequential AutoMap.run_extend() accumulation (occ growth, wall sharpness,
       transient bystander baking, poses cap bug, .npz size, validation ICP, false-lock drift).

Read-only on all production files and data_bench/. Cleans up /dev/shm/tmp/rd_automap_* in finally:.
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
from scan_loc import GridMap, _search_vol, _thick_wall_tables, icp, level_scan, map_rmax, rot2  # noqa: E402


def _p(rel):
    return os.path.join(ROOT, rel)


def _r(val, digits=3):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), digits)


def _raycast_pts(pts_w, pose, n_rays=180, rmin=0.35, rmax=11.5):
    """Nearest-hit polar raycast of map occupied cells from pose=(x, y, yaw) in map FLU."""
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


def _map_occ_pts(g):
    oy, ox = np.nonzero(g.occ)
    if len(oy) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack([g.origin[0] + (ox + 0.5) * g.res, g.origin[1] + (oy + 0.5) * g.res], 1)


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
    """Rotate drone takeoff heading by +yaw_rad in map FLU while preserving exact relative EKF motion."""
    R_inv = rot2(-yaw_rad)
    rot_scans = [(np.asarray(s, dtype=np.float64) @ R_inv.T).astype(np.float32) for s in base_scans]
    e0 = np.asarray(base_ekfs[0][:2], dtype=np.float64)
    y0 = float(base_ekfs[0][2])
    rot_ekfs = []
    for ex, ey, eyaw in base_ekfs:
        rel = R_inv @ (np.array([ex, ey], dtype=np.float64) - e0)
        rot_ekfs.append((float(rel[0]), float(rel[1]), ps.wrap_pi(float(eyaw) - y0)))
    return rot_scans, rot_ekfs


def _perturb_moved_furniture(scans, frac, rng):
    """Perturb `frac` (0..0.5) of beams as moved furniture (2-3 contiguous angular clusters shifted 0.7..2.0 m)."""
    if frac <= 0.0:
        return [s.copy() for s in scans]
    # Pick 3 fixed angular cluster centers for the session so moved furniture is spatially consistent across the 4 probes!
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
    """Insert `n_byst` walking 0.55 m-wide bystanders at 1.2..3.2 m sweeping across the 4-scan probe window."""
    if n_byst <= 0:
        return [s.copy() for s in scans]
    specs = []
    for _ in range(n_byst):
        a0 = float(rng.uniform(-math.pi, math.pi))
        r0 = float(rng.uniform(1.3, 3.0))
        va = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.42))  # rad per probe step (0.4 s)
        vr = float(rng.uniform(-0.25, 0.35))
        specs.append((a0, r0, va, vr))
    out = []
    for k, L in enumerate(scans):
        Lc = np.asarray(L, dtype=np.float64).copy()
        ang = np.arctan2(Lc[:, 1], Lc[:, 0])
        r = np.hypot(Lc[:, 0], Lc[:, 1])
        extra = []
        for a0, r0, va, vr in specs:
            ak = ps.wrap_pi(a0 + k * va)
            rk = max(0.75, min(5.5, r0 + k * vr))
            half_w = math.atan2(0.28, rk)  # 0.56 m torso width
            d_ang = np.abs(np.arctan2(np.sin(ang - ak), np.cos(ang - ak)))
            occ = (d_ang <= half_w) & (r > rk)
            if np.any(occ):
                sc = (rk + rng.normal(0.0, 0.02, size=int(occ.sum()))) / np.maximum(r[occ], 1e-3)
                Lc[occ] *= sc[:, None]
            # Also add 5 torso returns even if background was open space
            for da_ in np.linspace(-half_w, half_w, 5):
                rk_j = rk + float(rng.normal(0.0, 0.015))
                extra.append([rk_j * math.cos(ak + da_), rk_j * math.sin(ak + da_)])
        if extra:
            Lc = np.vstack([Lc, np.asarray(extra, dtype=np.float64)])
        out.append(Lc.astype(np.float32))
    return out


def _proto_match_candidates(map_paths, scans_body, ekf_poses, min_inl=0.68, min_pts=24,
                            max_res_m=0.06, min_agree=3, fine_refine=True, max_anchors=8,
                            min_lxy0=0.0, peak_c_thr=0.45):
    """Prototype improved _worker_match_candidates() testing AM-01 (fine local refinement around coarse peaks),
    AM-02 (optional min_inl + lxy0 geometry gate), and AM-05 (farthest-point multi-wing anchors)."""
    t0 = time.time()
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

        # AM-05: Farthest-point spatial anchor sampling starting from poses[0] (preserves fast takeoff anchor)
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
                    while len(anchors) < int(max_anchors):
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

        def _fx_ok(fx):
            if fx is None or fx["rank"] != 3 or fx["n"] < min_pts or fx["inl"] < min_inl:
                return False
            if min_lxy0 > 0.0:
                lxy = fx.get("lxy")
                if lxy is None or not math.isfinite(float(lxy[0])) or float(lxy[0]) < min_lxy0:
                    return False
            return True

        def _verify(cands, cur_best):
            if not cands:
                return cur_best, False
            cands.sort(key=lambda x: x[0], reverse=True)
            uniq = []
            for sc0, fx0, r0 in cands:
                p0 = fx0["pose"]
                if all(math.hypot(p0[0] - q[1]["pose"][0], p0[1] - q[1]["pose"][1]) >= 0.25
                       or abs(ps.wrap_pi(p0[2] - q[1]["pose"][2])) >= math.radians(8.0) for q in uniq):
                    uniq.append((sc0, fx0, r0))
                    if len(uniq) >= 3:
                        break
            verified_strong = False
            for _sc0, fx0, r0 in uniq:
                p0 = fx0["pose"]
                dyaw = ps.wrap_pi(float(p0[2]) - float(ekf_arr[0, 2]))
                c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                tx = float(p0[0]) - (c_d * float(ekf_arr[0, 0]) - s_d * float(ekf_arr[0, 1]))
                ty = float(p0[1]) - (s_d * float(ekf_arr[0, 0]) + c_d * float(ekf_arr[0, 1]))
                agree_inls = [float(fx0["inl"])]
                agree_res = [float(r0)]
                for k in range(1, K):
                    Lk = np.asarray(scans_body[k], dtype=np.float64)
                    if len(Lk) < min_pts:
                        continue
                    ek = ekf_arr[k]
                    prx = c_d * float(ek[0]) - s_d * float(ek[1]) + tx
                    pry = s_d * float(ek[0]) + c_d * float(ek[1]) + ty
                    pryaw = ps.wrap_pi(float(ek[2]) + dyaw)
                    fxk = icp(m, Lk, (prx, pry, pryaw))
                    if not _fx_ok(fxk):
                        continue
                    dxy = math.hypot(float(fxk["pose"][0]) - prx, float(fxk["pose"][1]) - pry)
                    da = abs(ps.wrap_pi(float(fxk["pose"][2]) - pryaw))
                    if dxy > 0.25 or da > math.radians(6.0):
                        continue
                    rk = ps._scan_med_residual(m, Lk, fxk["pose"])
                    if rk > max_res_m:
                        continue
                    agree_inls.append(float(fxk["inl"]))
                    agree_res.append(float(rk))
                if len(agree_inls) >= need_agree:
                    mean_inl = float(np.mean(agree_inls))
                    mean_res = float(np.mean(agree_res))
                    score = mean_inl - 2.0 * mean_res
                    if cur_best is None or score > cur_best[0]:
                        cur_best = (score, {
                            "matched": True, "path": path,
                            "pose0": [float(p0[0]), float(p0[1]), float(p0[2])],
                            "match_score": round(mean_inl, 3), "mean_res_m": round(mean_res, 4),
                            "n_agree": len(agree_inls), "anchors_n": len(anchors),
                        })
                    if mean_inl >= max(0.80, min_inl + 0.08) and len(agree_inls) >= K and mean_res <= max_res_m:
                        verified_strong = True
                if (cur_best is not None and cur_best[1]["match_score"] >= 0.84
                        and cur_best[1]["n_agree"] >= K and cur_best[1]["mean_res_m"] <= max_res_m):
                    verified_strong = True
                    break
            return cur_best, verified_strong

        fast_cands = []
        a0 = anchors[0]
        vol_f, dxf, dyf, angsf = _search_vol(m, L0_c, a0, xs_fast, ys_fast, yaws_fast, sigma=0.20)
        peak_f = float(vol_f.max()) / max(len(L0_c), 1) if vol_f.size > 0 else 0.0
        if vol_f.size > 0 and peak_f >= min(0.42, peak_c_thr):
            Mf = len(dxf)
            flat_f = vol_f.ravel()
            top_f = np.argsort(flat_f)[-min(len(flat_f), 32):][::-1]
            picked_f = []
            for fi in top_f:
                ia, im = int(fi // Mf), int(fi % Mf)
                cx_, cy_, ca_ = float(dxf[im]), float(dyf[im]), float(angsf[ia])
                if all(abs(cx_ - px_) >= 0.40 or abs(cy_ - py_) >= 0.40
                       or abs(ps.wrap_pi(ca_ - pa_)) >= math.radians(10.0) for px_, py_, pa_ in picked_f):
                    picked_f.append((cx_, cy_, ca_))
                    if len(picked_f) >= 4:
                        break
            for cx_, cy_, ca_ in picked_f:
                fx0 = icp(m, L0, (cx_, cy_, ca_))
                if not _fx_ok(fx0):
                    continue
                r0 = ps._scan_med_residual(m, L0, fx0["pose"])
                if r0 <= max_res_m:
                    fast_cands.append((fx0["inl"] - 2.0 * r0, fx0, r0))

        best_win, fast_verified = _verify(fast_cands, best_win)
        if not fast_verified:
            cand_fixes = []
            for anc in anchors:
                vol, dx, dy, angs = _search_vol(m, L0_c, anc, xs_c, ys_c, yaws_c, sigma=0.25)
                if vol.size == 0 or (float(vol.max()) / max(len(L0_c), 1)) < peak_c_thr:
                    continue
                M = len(dx)
                flat = vol.ravel()
                cand_n = min(len(flat), 120)
                top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
                top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
                picked = []
                for fi in top_idx:
                    ia, im = int(fi // M), int(fi % M)
                    cx_, cy_, ca_ = float(dx[im]), float(dy[im]), float(angs[ia])
                    if all(abs(cx_ - px_) >= 0.45 or abs(cy_ - py_) >= 0.45
                           or abs(ps.wrap_pi(ca_ - pa_)) >= math.radians(15.0) for px_, py_, pa_ in picked):
                        picked.append((cx_, cy_, ca_))
                        if len(picked) >= 6:
                            break
                for cx_, cy_, ca_ in picked:
                    p_seed = (cx_, cy_, ca_)
                    if fine_refine:
                        # AM-01 fix: 3x3x5 fine search (+-0.20 m, +-6 deg step 3 deg) eliminates mid-bin ICP stall
                        vr, dxr, dyr, angsr = _search_vol(m, L0_c, p_seed, xs_ref, ys_ref, yaws_ref, sigma=0.14)
                        if vr.size > 0:
                            fr = int(np.argmax(vr))
                            iar, imr = fr // len(dxr), fr % len(dxr)
                            p_seed = (float(dxr[imr]), float(dyr[imr]), float(angsr[iar]))
                    fx0 = icp(m, L0, p_seed)
                    if not _fx_ok(fx0):
                        continue
                    r0 = ps._scan_med_residual(m, L0, fx0["pose"])
                    if r0 <= max_res_m:
                        cand_fixes.append((fx0["inl"] - 2.0 * r0, fx0, r0))
            best_win, _ = _verify(cand_fixes, best_win)

        if (best_win is not None and best_win[1]["match_score"] >= 0.84
                and best_win[1]["n_agree"] >= K and best_win[1]["mean_res_m"] <= max_res_m):
            break

    if best_win is None:
        return {"matched": False, "candidates_checked": checked, "elapsed": time.time() - t0}
    out = dict(best_win[1])
    out["candidates_checked"] = checked
    out["elapsed"] = time.time() - t0
    return out


def _make_synthetic_distinct_rooms(tmp_dir):
    """Build two guaranteed-distinct synthetic rooms (square+pillars, L-room) for zero-ambiguity false-lock tests."""
    # Room A: 8x8 m square room with 4 asymmetric pillars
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

    # Room B: L-shaped gallery (0..10 x -3..3 plus 4..10 x 3..9)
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


def _suite1_cross_flight_and_roc(tmp_dir):
    """Suite 1: Real Dec-16 cross-flight warm-start (fc4 <-> fc7 + 0754/0854), fc6/fc7 CSVs, and false-lock ROC."""
    dec16_paths = {
        "m_0754": _p("data_bench/jetson_20261216_2/auto_map_20261216_075409.npz"),
        "m_0854": _p("data_bench/jetson_20261216_3/auto_map_20261216_085451.npz"),
        "fc4":    _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
        "fc7":    _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
    }
    dec16_maps = {k: GridMap.load(v, precompute_tables=False) for k, v in dec16_paths.items()}

    # 1a. Occupied-cell cloud overlap among all 4 Dec-16 same-room auto_maps
    overlap = {}
    for a, ga in dec16_maps.items():
        pa = ps._extract_grid_occ_points(ga).astype(np.float64)
        for b, gb in dec16_maps.items():
            if a == b:
                continue
            fx = icp(gb, pa, (0.0, 0.0, 0.0))
            if fx is not None:
                p = fx["pose"]
                W = pa @ rot2(p[2]).T + p[:2]
                ok1, d1, _, _, _ = gb.lookup(W)
                overlap[f"{a}->{b}"] = {
                    "inl10": _r(float((ok1 & (d1 < 0.10)).mean()), 3),
                    "inl15": _r(float((ok1 & (d1 < 0.15)).mean()), 3),
                    "med_cm": _r(float(np.median(d1[ok1 & (d1 < 0.5)]) * 100.0), 1),
                    "dxy_cm": _r(math.hypot(p[0], p[1]) * 100.0, 1),
                    "dyaw_deg": _r(math.degrees(p[2]), 2),
                }

    # 1b. Live fc6/fc7 pos_lidar.csv cross-session telemetry summary
    csv_stats = {}
    for tag, rel in [("fc6_log26", "data_bench/fclog/fc_20261216_6/pos_lidar_20261216_113554.csv"),
                     ("fc7_log27", "data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv")]:
        with open(_p(rel)) as f:
            rows = list(csv.DictReader(f))
        ok = [r for r in rows if r["status"] == "ok" and int(r["rank"]) == 3]
        inls = [float(r["inl"]) for r in ok]
        lxy0s = [float(r["lxy0"]) for r in ok if r["lxy0"] != "nan"]
        icps = [float(r["icp_ms"]) for r in rows]
        csv_stats[tag] = {
            "scans": len(rows),
            "ok_r3": len(ok),
            "ok_r3_pct": _r(100.0 * len(ok) / max(len(rows), 1), 1),
            "inl_med": _r(float(np.median(inls)), 3),
            "inl_p10": _r(float(np.percentile(inls, 10)), 3),
            "lxy0_med": _r(float(np.median(lxy0s)), 1),
            "icp_ms_med": _r(float(np.median(icps)), 1),
            "icp_ms_p95": _r(float(np.percentile(icps, 95)), 1),
        }

    # 1c. Guaranteed-distinct rooms + real same-room cross-flight probes -> ROC across configs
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

    # Evaluate prod vs prototype configs on:
    #   - 12 same-room Dec-16 cross-flight pairs (all a != b among m_0754, m_0854, fc4, fc7)
    #   - 28 guaranteed-different-room pairs (4 Dec-16 x 4 distinct + 4 distinct x 3 other distinct)
    configs = [
        ("prod_068",       dict(min_inl=0.68, max_res_m=0.06, min_lxy0=0.0,  fine_refine=False, peak_c_thr=0.45)),
        ("proto_060_lxy0", dict(min_inl=0.60, max_res_m=0.06, min_lxy0=0.0,  fine_refine=True,  peak_c_thr=0.42)),
        ("proto_055_lxy15",dict(min_inl=0.55, max_res_m=0.05, min_lxy0=15.0, fine_refine=True,  peak_c_thr=0.40)),
        ("proto_050_lxy0", dict(min_inl=0.50, max_res_m=0.06, min_lxy0=0.0,  fine_refine=True,  peak_c_thr=0.38)),
        ("proto_050_lxy20",dict(min_inl=0.50, max_res_m=0.05, min_lxy0=20.0, fine_refine=True,  peak_c_thr=0.38)),
    ]
    roc = []
    fc4_fc7_detail = {}
    for cname, cfg in configs:
        tp = fn = fp = tn = 0
        fp_cases = []
        tp_cases = []
        for a in dec16_paths:
            sc_a, ek_a = probes_dec16[a]
            for b, bp in dec16_paths.items():
                if a == b:
                    continue
                if cname == "prod_068":
                    res = ps._worker_match_candidates([bp], sc_a, ek_a)
                else:
                    res = _proto_match_candidates([bp], sc_a, ek_a, **cfg)
                if res["matched"]:
                    p0 = res["pose0"]
                    err_xy = math.hypot(p0[0] - ek_a[0][0], p0[1] - ek_a[0][1])
                    err_yaw = abs(math.degrees(ps.wrap_pi(p0[2] - ek_a[0][2])))
                    if err_xy <= 0.35 and err_yaw <= 8.0:
                        tp += 1
                        tp_cases.append(f"{a}->{b}({res['match_score']:.2f})")
                    else:
                        fp += 1
                        fp_cases.append(f"{a}->{b}_WRONG_POSE(dxy={err_xy:.2f}m,dy={err_yaw:.0f}d)")
                else:
                    fn += 1
                if (a, b) in (("fc4", "fc7"), ("fc7", "fc4")):
                    fc4_fc7_detail[f"{cname}:{a}->{b}"] = {
                        "matched": bool(res["matched"]),
                        "score": res.get("match_score"),
                        "res_cm": _r(100.0 * res["mean_res_m"], 2) if res.get("mean_res_m") is not None else None,
                        "ms": _r(1000.0 * res["elapsed"], 1),
                    }
            # Distractors: Dec-16 probes against distinct rooms
            for dn, dp in distinct_maps.items():
                if cname == "prod_068":
                    res = ps._worker_match_candidates([dp], sc_a, ek_a)
                else:
                    res = _proto_match_candidates([dp], sc_a, ek_a, **cfg)
                if res["matched"]:
                    fp += 1
                    fp_cases.append(f"{a}->{dn}({res['match_score']:.2f},{res['mean_res_m']*100:.1f}cm)")
                else:
                    tn += 1
        # Distinct rooms against each other
        for d1 in distinct_maps:
            sc1, ek1 = probes_dist[d1]
            for d2, dp2 in distinct_maps.items():
                if d1 == d2:
                    continue
                if cname == "prod_068":
                    res = ps._worker_match_candidates([dp2], sc1, ek1)
                else:
                    res = _proto_match_candidates([dp2], sc1, ek1, **cfg)
                if res["matched"]:
                    fp += 1
                    fp_cases.append(f"{d1}->{d2}({res['match_score']:.2f})")
                else:
                    tn += 1
        roc.append({
            "config": cname,
            "same_room_tp": tp, "same_room_total": tp + fn,
            "diff_room_fp": fp, "diff_room_total": fp + tn,
            "fp_rate_pct": _r(100.0 * fp / max(fp + tn, 1), 1),
            "tp_examples": tp_cases,
            "fp_examples": fp_cases,
        })
    return {
        "dec16_cell_overlap": overlap,
        "live_csv_stats": csv_stats,
        "fc4_fc7_detail": fc4_fc7_detail,
        "cross_room_roc": roc,
    }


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


def _suite2_rotated_takeoff_yaw():
    """Suite 2: Full 0..360 deg (24 headings, every 15 deg) rotated takeoff yaw stress test + 1-deg dead-zone scan."""
    datasets = [
        ("log140_real360", _p("data_bench/yaw_study/map140_first20.npz"), *_load_real_log140_probes()),
        ("run1831_real360", _p("data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz"), *_load_real_run1831_probes()),
        ("fc4_dec16", _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
         *_build_probes_from_map(GridMap.load(_p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"), precompute_tables=False))),
        ("fc7_dec16", _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
         *_build_probes_from_map(GridMap.load(_p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"), precompute_tables=False))),
    ]

    summary = {}
    for dname, mpath, b_scans, b_ekfs in datasets:
        res0 = ps._worker_match_candidates([mpath], b_scans, b_ekfs)
        gt_p0 = np.array(res0["pose0"], dtype=float)
        for mode_name, fn in [
            ("prod", lambda sc, ek: ps._worker_match_candidates([mpath], sc, ek)),
            ("proto_fine_ref", lambda sc, ek: _proto_match_candidates([mpath], sc, ek, fine_refine=True)),
        ]:
            ok = miss = flk = 0
            misses = []
            xy_errs, yaw_errs, lats = [], [], []
            for deg in range(0, 360, 15):
                rad = math.radians(deg)
                r_sc, r_ek = _rotate_probe_bundle(b_scans, b_ekfs, rad)
                res = fn(r_sc, r_ek)
                lats.append(1000.0 * res["elapsed"])
                if not res["matched"]:
                    miss += 1
                    misses.append(deg)
                else:
                    p = np.array(res["pose0"], dtype=float)
                    dxy = math.hypot(p[0] - gt_p0[0], p[1] - gt_p0[1])
                    dy = abs(math.degrees(ps.wrap_pi(p[2] - (gt_p0[2] + rad))))
                    if dxy > 0.25 or dy > 8.0:
                        flk += 1
                    else:
                        ok += 1
                        xy_errs.append(dxy * 100.0)
                        yaw_errs.append(dy)
            summary[f"{dname}:{mode_name}"] = {
                "ok": ok, "total": 24, "miss": miss, "false_lock": flk,
                "missed_degs": misses,
                "xy_err_p95_cm": _r(float(np.percentile(xy_errs, 95)) if xy_errs else None, 2),
                "yaw_err_p95_deg": _r(float(np.percentile(yaw_errs, 95)) if yaw_errs else None, 2),
                "lat_med_ms": _r(float(np.median(lats)), 1),
                "lat_p95_ms": _r(float(np.percentile(lats, 95)), 1),
            }

    # Fine 1-deg dead-zone scan (84..96 deg) on log140_real360
    _, m140_p, l140_sc, l140_ek = datasets[0]
    gt140 = np.array(ps._worker_match_candidates([m140_p], l140_sc, l140_ek)["pose0"], dtype=float)
    deadzone_prod_miss = []
    deadzone_proto_miss = []
    for deg in range(84, 97):
        rad = math.radians(deg)
        rsc, rek = _rotate_probe_bundle(l140_sc, l140_ek, rad)
        rp = ps._worker_match_candidates([m140_p], rsc, rek)
        if not rp["matched"]:
            deadzone_prod_miss.append(deg)
        rf = _proto_match_candidates([m140_p], rsc, rek, fine_refine=True)
        if not rf["matched"]:
            deadzone_proto_miss.append(deg)

    # Verify AutoMap.add_probe -> run_match -> prior_from_hint on moving +96 deg rotated takeoff
    m140 = GridMap.load(m140_p, precompute_tables=False)
    pts140 = _map_occ_pts(m140)
    true_ps = [(0.0, 0.0, math.radians(96.0)), (0.0, 0.25, math.radians(96.0)),
               (0.0, 0.50, math.radians(96.0)), (-0.20, 0.70, math.radians(106.0))]
    am = ps.AutoMap(mode="auto", map_dir="", probe_scans=4, probe_dt=0.4)
    am.candidates = [m140_p]
    am.status = "searching"
    p0_t = true_ps[0]
    for j, pm in enumerate(true_ps):
        d_ef = rot2(-p0_t[2]) @ (np.array(pm[:2]) - np.array(p0_t[:2]))
        y_ef = ps.wrap_pi(pm[2] - p0_t[2])
        ek = (float(d_ef[0]), -float(d_ef[1]), -1.2, 0.0, 0.0, 0.0, 0.0, 0.0, -y_ef, 1.2)
        am.add_probe(10.0 + j * 0.5, _raycast_pts(pts140, pm), ek)
    ok_h, _, _ = am.run_match(worker=None)
    hint_check = {"matched": bool(ok_h)}
    if ok_h:
        pm5 = (-0.5, 1.0, math.radians(120.0))
        d5 = rot2(-p0_t[2]) @ (np.array(pm5[:2]) - np.array(p0_t[:2]))
        y5 = ps.wrap_pi(pm5[2] - p0_t[2])
        pr5 = am.prior_from_hint((float(d5[0]), -float(d5[1]), -1.2, 0.0, 0.0, 0.0, 0.0, 0.0, -y5, 1.2))
        hint_check["err_xy_cm"] = _r(math.hypot(pr5[0] - pm5[0], pr5[1] - pm5[1]) * 100.0, 2)
        hint_check["err_yaw_deg"] = _r(abs(math.degrees(ps.wrap_pi(pr5[2] - pm5[2]))), 2)

    return {
        "yaw_24_heading_sweep": summary,
        "log140_deadzone_84_96_deg": {
            "prod_missed_degs": deadzone_prod_miss,
            "proto_fine_missed_degs": deadzone_proto_miss,
        },
        "moving_rotated_prior_from_hint": hint_check,
    }


def _suite3_clutter_and_bystanders():
    """Suite 3: 20-50% moved furniture & 1-3 walking bystanders on real log140 360-pt scans + fc7 (0 deg & rotated)."""
    m140_p = _p("data_bench/yaw_study/map140_first20.npz")
    fc7_p = _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz")
    l140_sc, l140_ek = _load_real_log140_probes()
    fc7_sc, fc7_ek = _build_probes_from_map(GridMap.load(fc7_p, precompute_tables=False))
    gt140 = np.array(ps._worker_match_candidates([m140_p], l140_sc, l140_ek)["pose0"], dtype=float)
    gt7 = np.array(ps._worker_match_candidates([fc7_p], fc7_sc, fc7_ek)["pose0"], dtype=float)

    def _eval_batch(mpath, gt, base_sc, base_ek, trials, mode_fn):
        ok = miss = flk = 0
        xy_e, yaw_e, lats = [], [], []
        for sc, ek, yaw_rad in trials:
            res = mode_fn(mpath, sc, ek)
            lats.append(1000.0 * res["elapsed"])
            if not res["matched"]:
                miss += 1
            else:
                p = np.array(res["pose0"], dtype=float)
                dxy = math.hypot(p[0] - gt[0], p[1] - gt[1])
                dy = abs(math.degrees(ps.wrap_pi(p[2] - (gt[2] + yaw_rad))))
                if dxy > 0.30 or dy > 8.0:
                    flk += 1
                else:
                    ok += 1
                    xy_e.append(dxy * 100.0)
                    yaw_e.append(dy)
        return {
            "ok": ok, "n": len(trials), "miss": miss, "false_lock": flk,
            "xy_med_cm": _r(float(np.median(xy_e)) if xy_e else None, 2),
            "yaw_med_deg": _r(float(np.median(yaw_e)) if yaw_e else None, 2),
            "lat_med_ms": _r(float(np.median(lats)), 1),
        }

    fn_prod = lambda mp, sc, ek: ps._worker_match_candidates([mp], sc, ek)
    fn_proto60 = lambda mp, sc, ek: _proto_match_candidates(
        [mp], sc, ek, min_inl=0.60, max_res_m=0.05, min_lxy0=0.0, fine_refine=True, peak_c_thr=0.40)
    fn_proto55 = lambda mp, sc, ek: _proto_match_candidates(
        [mp], sc, ek, min_inl=0.55, max_res_m=0.05, min_lxy0=15.0, fine_refine=True, peak_c_thr=0.38)

    results = {}
    # 3a. Moved furniture 20/30/40/50% across 5 seeds x {0 deg, 90 deg, 135 deg} = 15 trials per level on log140
    for pct in (20, 30, 40, 50):
        rng = np.random.default_rng(100 + pct)
        trials = []
        for seed_i in range(5):
            cl = _perturb_moved_furniture(l140_sc, pct / 100.0, rng)
            for deg in (0, 90, 135):
                rad = math.radians(deg)
                rsc, rek = _rotate_probe_bundle(cl, l140_ek, rad)
                trials.append((rsc, rek, rad))
        results[f"log140_furniture_{pct}pct"] = {
            "prod": _eval_batch(m140_p, gt140, l140_sc, l140_ek, trials, fn_prod),
            "proto_060_fine": _eval_batch(m140_p, gt140, l140_sc, l140_ek, trials, fn_proto60),
            "proto_055_fine": _eval_batch(m140_p, gt140, l140_sc, l140_ek, trials, fn_proto55),
        }

    # 3b. Walking bystanders (1, 2, 3) across 5 seeds x {0 deg, 90 deg} = 10 trials per level on log140 & fc7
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
            results[f"{tag}_bystanders_{nb}"] = {
                "prod": _eval_batch(mp, gt, bsc, bek, trials, fn_prod),
                "proto_060_fine": _eval_batch(mp, gt, bsc, bek, trials, fn_proto60),
                "proto_055_fine": _eval_batch(mp, gt, bsc, bek, trials, fn_proto55),
            }

    # 3c. Combined stress: 25% moved furniture + 1 walking bystander + rotated {45, 90, 180, 270} deg (12 trials)
    rng = np.random.default_rng(777)
    comb = []
    for _ in range(3):
        c1 = _perturb_moved_furniture(l140_sc, 0.25, rng)
        c2 = _perturb_walking_bystanders(c1, 1, rng)
        for deg in (45, 90, 180, 270):
            rad = math.radians(deg)
            rsc, rek = _rotate_probe_bundle(c2, l140_ek, rad)
            comb.append((rsc, rek, rad))
    results["log140_combined_25pct_1byst_rot"] = {
        "prod": _eval_batch(m140_p, gt140, l140_sc, l140_ek, comb, fn_prod),
        "proto_060_fine": _eval_batch(m140_p, gt140, l140_sc, l140_ek, comb, fn_proto60),
        "proto_055_fine": _eval_batch(m140_p, gt140, l140_sc, l140_ek, comb, fn_proto55),
    }
    return results


def _suite4_anchors_and_pool_scaling(tmp_dir):
    """Suite 4: Multi-wing anchor starvation (AM-05) & multi-map candidate pool latency scaling."""
    # Build a 5-wing 16 m multi-room map (x in [-2, 16], asymmetric side bays every 3.5 m so every wing is rank-3!)
    pts = []
    for s in np.linspace(-2.0, 16.0, 361):
        pts.extend([[s, -2.5], [s, 2.5]])
    for s in np.linspace(-2.5, 2.5, 101):
        pts.extend([[-2.0, s], [16.0, s]])
    # Unique asymmetric furniture/partitions in each wing (x = 0, 3.5, 7.0, 10.5, 14.0)
    wing_xs = [0.0, 3.5, 7.0, 10.5, 14.0]
    bays = [(-1.0, 1.4, 0.8), (2.3, -1.5, 1.1), (5.8, 1.2, 1.4), (9.1, -1.1, 0.9), (12.6, 1.5, 1.2)]
    for bx, by, bw in bays:
        for s in np.linspace(0.0, bw, 25):
            pts.extend([[bx + s, by], [bx, by + (s if by < 0 else -s) * 0.6]])
    g5 = GridMap.build(np.repeat(np.asarray(pts, dtype=float), 2, axis=0), res=0.05, min_hits=2)
    # Chronological pose trajectory across 5 flights: Flights 1-4 cluster in x=0..9 m, Flight 5 explores x=14 m
    poses = []
    t_ = 0.0
    for wx in [0.0, 2.6, 5.2, 7.8, 10.4, 14.0]:
        for j in range(15):
            poses.append([t_, wx + 0.03 * j, 0.0, 0.0])
            t_ += 0.2
    map5_p = os.path.join(tmp_dir, "multiwing_5flight.npz")
    g5.save(map5_p, rmax=np.array(11.5), poses=np.asarray(poses, dtype=float))
    pts5 = _map_occ_pts(g5)

    wing_res = {}
    for idx, wx in enumerate(wing_xs, 1):
        p_t = (wx, 0.0, math.radians(30.0))  # slight 30-deg rotation to test full-search path too
        L = _raycast_pts(pts5, p_t, n_rays=180)
        sc = [L] * 4
        ek = [(0.0, 0.0, 0.0)] * 4
        rp = ps._worker_match_candidates([map5_p], sc, ek)
        rf = _proto_match_candidates([map5_p], sc, ek, fine_refine=True, max_anchors=8)
        ep = math.hypot(rp["pose0"][0] - wx, rp["pose0"][1]) if rp["matched"] else None
        ef = math.hypot(rf["pose0"][0] - wx, rf["pose0"][1]) if rf["matched"] else None
        wing_res[f"wing{idx}_x{wx:.1f}m"] = {
            "prod_matched": bool(rp["matched"]), "prod_err_m": _r(ep, 3),
            "proto_matched": bool(rf["matched"]), "proto_err_m": _r(ef, 3),
        }

    # Pool latency scaling (1, 3, 5, 8 saved maps — worst case: target map LAST in pool, rotated 96 deg!)
    m140_p = _p("data_bench/yaw_study/map140_first20.npz")
    l140_sc, l140_ek = _load_real_log140_probes()
    rsc, rek = _rotate_probe_bundle(l140_sc, l140_ek, math.radians(96.0))
    distractors = [
        _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz"),
        _p("data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz"),
        _p("data_bench/jetson_20261216_2/auto_map_20261216_075409.npz"),
        _p("data_bench/jetson_20261216_3/auto_map_20261216_085451.npz"),
        _p("data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz"),
        _p("data_bench/flight_20261212_2000/vio_px4/selfmap_20261212_130053.npz"),
        _p("data_bench/sim_lidar/map1_truth.npz"),
    ]
    pool_lat = {}
    for n_maps in (1, 3, 5, 8):
        pool = distractors[:n_maps - 1] + [m140_p]
        r_p = ps._worker_match_candidates(pool, rsc, rek)
        r_f = _proto_match_candidates(pool, rsc, rek, fine_refine=True, max_anchors=8)
        pool_lat[f"pool_{n_maps}_maps"] = {
            "prod_matched": bool(r_p["matched"]), "prod_ms": _r(1000.0 * r_p["elapsed"], 1),
            "prod_nano_est_s": _r(7.0 * r_p["elapsed"], 2),
            "proto_matched": bool(r_f["matched"]), "proto_ms": _r(1000.0 * r_f["elapsed"], 1),
            "proto_nano_est_s": _r(7.0 * r_f["elapsed"], 2),
        }
    return {"multiwing_16m_anchors": wing_res, "pool_latency_scaling_target_last_96deg": pool_lat}


def _suite5_sequential_5flight_accumulation(tmp_dir):
    """Suite 5: 5-flight sequential AutoMap.run_extend() accumulation (prod vs novel-only + min_hits_new=4 + poses fix)."""
    base_p = _p("data_bench/yaw_study/map140_first20.npz")
    dist_p = _p("data_bench/sim_lidar/map1_truth.npz")
    r140 = np.load(_p("data_bench/yaw_study/run140e.npz"))
    a0, da = float(r140["angle_min"]), float(r140["angle_inc"])
    st4 = r140["scan_t"]
    off4 = float(np.load(_p("data_bench/yaw_study/off.npy")))

    # Held-out clean validation scans
    val_scans = []
    for tu in np.linspace(95.0, 240.0, 15):
        k = int(np.clip(np.searchsorted(st4 - off4, tu), 0, len(st4) - 1))
        sc = np.nan_to_num(r140["scans"][k].astype(float), nan=0.0)
        L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
        if len(L) >= 30:
            val_scans.append(L)

    # Distinct distractor probe (sim_map1) to test if thickening increases false-lock risk
    sim_sc, sim_ek = _build_probes_from_map(GridMap.load(dist_p, precompute_tables=False))

    def _measure(g, p_path, all_byst_pts):
        occ = g.occ
        n_occ = int(occ.sum())
        lin_pct = 100.0 * float(g.linear[occ].mean()) if n_occ else 0.0
        oy, ox = np.nonzero(occ)
        pad = np.pad(occ.astype(np.int32), 2)
        nbr = np.zeros(len(oy), dtype=np.int32)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nbr += pad[oy + 2 + dy, ox + 2 + dx]
        thick_cm = float(np.median(nbr)) / 5.0 * 5.0  # cells * 5 cm
        poses = (g.extra or {}).get("poses")
        n_pos = len(poses) if poses is not None else 0
        sz_kb = os.path.getsize(p_path) / 1024.0
        inls, ress = [], []
        prev_p = (0.0, 0.0, 0.0)
        for Lv in val_scans:
            fx = icp(g, Lv, prev_p)
            if fx and fx["rank"] == 3:
                inls.append(fx["inl"])
                ress.append(ps._scan_med_residual(g, Lv, fx["pose"]) * 100.0)
                prev_p = fx["pose"]
        ghosts = 0
        if all_byst_pts:
            bp_all = np.vstack(all_byst_pts)
            okb, db, _, _, _ = g.lookup(bp_all)
            ghosts = int((okb & (db < 0.08)).sum())
        t_ld0 = time.time()
        _ = GridMap.load(p_path, precompute_tables=False)
        load_ms = (time.time() - t_ld0) * 1000.0
        flk = ps._worker_match_candidates([p_path], sim_sc, sim_ek)
        return {
            "occ": n_occ, "lin_pct": _r(lin_pct, 2), "wall_thick_cm": _r(thick_cm, 1),
            "poses": n_pos, "size_kb": _r(sz_kb, 1), "load_ms": _r(load_ms, 1),
            "byst_ghost_cells": ghosts,
            "val_inl_med": _r(float(np.median(inls)) if inls else 0.0, 3),
            "val_res_med_cm": _r(float(np.median(ress)) if ress else 99.0, 2),
            "distractor_false_lock": bool(flk["matched"]),
        }

    segs = [(105, 165), (165, 225), (225, 285), (285, 360), (360, 440)]
    out = {}
    for mode in ("prod", "proto_novel_h3"):
        work_p = os.path.join(tmp_dir, f"seq_{mode}.npz")
        shutil.copy2(base_p, work_p)
        gmap = GridMap.load(work_p)
        rng = np.random.default_rng(7)
        all_byst = []
        trace = [_measure(gmap, work_p, all_byst)]
        for fi, (t_a, t_b) in enumerate(segs, 1):
            am = ps.AutoMap(mode="auto", map_dir=tmp_dir, extend_period_s=4.0, extend_min_scans=5)
            am.status = "matched"
            am.active_map_path = work_p
            am.active_map = os.path.basename(work_p)
            k_a = int(np.searchsorted(st4 - off4, t_a))
            k_b = int(np.searchsorted(st4 - off4, t_b))
            cur_p = np.array([0.0, 0.0, 0.0])
            for k in range(k_a, min(k_b, k_a + 100), 2):
                sc = np.nan_to_num(r140["scans"][k].astype(float), nan=0.0)
                L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
                if len(L) < 24:
                    continue
                fx = icp(gmap, L, cur_p)
                if fx and fx["rank"] == 3 and fx["inl"] >= 0.60:
                    cur_p = fx["pose"]
                    break
            # Transient bystander standing 2.0 m away for 2 scans (~0.7 s) then walking away
            b_ang = math.radians(fi * 65.0)
            b_pts_w = np.array([[cur_p[0] + 2.0 * math.cos(b_ang) + 0.05 * j,
                                 cur_p[1] + 2.0 * math.sin(b_ang) + 0.05 * m]
                                for j in range(-2, 3) for m in range(-1, 2)], dtype=float)
            all_byst.append(b_pts_w)
            for step_i, k in enumerate(range(k_a, k_b, 2)):
                tu = float(st4[k] - off4)
                sc = np.nan_to_num(r140["scans"][k].astype(float), nan=0.0)
                L, _ = level_scan(sc, a0, da, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=1.2)
                if len(L) < 24:
                    continue
                fx = icp(gmap, L, cur_p)
                if fx is None or fx["rank"] != 3 or fx["inl"] < 0.50:
                    continue
                cur_p = fx["pose"]
                L_ext = L.copy()
                if step_i < 2:
                    bp_loc = (b_pts_w - cur_p[:2]) @ rot2(-cur_p[2]).T
                    L_ext = np.vstack([L_ext, bp_loc])
                noisy_p = cur_p + np.array([rng.normal(0, 0.025), rng.normal(0, 0.025), rng.normal(0, math.radians(0.6))])
                trig = am.record_fix(tu, L_ext, noisy_p, noisy_p, "ok", 3, fx["inl"], 0.25, 3.0, gmap,
                                     lxy=fx.get("lxy"), raw_ekf=noisy_p)
                if mode == "proto_novel_h3" and am._ext_pts:
                    # Prototype AM-03 fix: keep ONLY novel points (d > 0.15 m) so jittered walls never thicken old walls!
                    W_last = am._ext_pts[-1]
                    ok_w, d_w, _, _, _ = gmap.lookup(W_last.astype(np.float64))
                    am._ext_pts[-1] = W_last[(~ok_w) | (d_w > 0.15)]
                if trig:
                    if mode == "prod":
                        ok_e, g_new, _ = am.run_extend(tu, gmap, worker=None)
                    else:
                        # Prototype AM-03: novel-only points + min_hits=3 (rejects 2-scan transient bystanders & keeps sharp walls)
                        old_p = ps._extract_grid_occ_points(gmap)
                        new_p = np.concatenate([w for w in am._ext_pts if len(w) > 0], axis=0) if am._ext_pts else np.zeros((0, 2), np.float32)
                        old_poses = (gmap.extra or {}).get("poses")
                        new_poses = np.asarray(am._ext_poses, dtype=np.float64)
                        all_p = np.concatenate([old_poses, new_poses], 0) if (old_poses is not None and len(old_poses) > 0) else new_poses
                        if len(all_p) > 2000:
                            all_p = all_p[np.linspace(0, len(all_p) - 1, 2000, dtype=int)]
                        res_e = ps._worker_extend_grid(old_p, new_p, all_p, res=gmap.res, min_hits=3,
                                                       save_path=work_p, orig_occ_count=int(gmap.occ.sum()),
                                                       rmax=11.5, old_origin=gmap.origin)
                        am._ext_pts, am._ext_poses, am._ext_novel_counts = [], [], []
                        am._ext_scans, am._ext_novel_pts, am._last_extend_t = 0, 0, tu
                        ok_e = bool(res_e.get("ok"))
                        g_new = ps._payload_to_grid(res_e, poses_f64=all_p) if ok_e else None
                    if ok_e and g_new is not None:
                        gmap = g_new
            trace.append(_measure(gmap, work_p, all_byst))
        out[mode] = trace

    # Explicit AM-04 poses-cap bug verification
    poses_cap_bug = {
        str(n): {"prod_step": max(1, n // 2000), "prod_saved_rows": len(range(0, n, max(1, n // 2000))),
                 "proto_linspace_rows": min(n, 2000)}
        for n in (2000, 2001, 2500, 3999, 4000)
    }
    return {"flights_0_to_5": out, "poses_cap_bug": poses_cap_bug}


def run_benchmark():
    t0 = time.time()
    tmp_dir = f"/dev/shm/tmp/rd_automap_{os.getpid()}"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        s1 = _suite1_cross_flight_and_roc(tmp_dir)
        s2 = _suite2_rotated_takeoff_yaw()
        s3 = _suite3_clutter_and_bystanders()
        s4 = _suite4_anchors_and_pool_scaling(tmp_dir)
        s5 = _suite5_sequential_5flight_accumulation(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "runtime_s": round(time.time() - t0, 2),
        "suite1_cross_flight_roc": s1,
        "suite2_rotated_yaw_360": s2,
        "suite3_clutter_bystanders": s3,
        "suite4_anchors_pool_scaling": s4,
        "suite5_5flight_accumulation": s5,
    }


def _print_report(res):
    print("=" * 112)
    print("CROSS-FLIGHT REAL-SCAN AUTOMAP MULTI-SESSION & CLUTTER STRESS R&D (runtime %.2f s)" % res["runtime_s"])
    print("=" * 112)

    s1 = res["suite1_cross_flight_roc"]
    print("\n[Suite 1] Dec-16 Same-Room Cross-Flight Warm-Start & Cross-Room False-Lock ROC")
    for k in ("fc4->fc7", "fc7->fc4", "fc4->m_0854", "m_0754->fc7"):
        v = s1["dec16_cell_overlap"][k]
        print("  cell overlap %-12s: <10cm=%.3f <15cm=%.3f med=%.1fcm dxy=%.1fcm dyaw=%+.2fdeg"
              % (k, v["inl10"], v["inl15"], v["med_cm"], v["dxy_cm"], v["dyaw_deg"]))
    for tag, st in s1["live_csv_stats"].items():
        print("  live CSV %-10s: scans=%d ok_r3=%d (%.1f%%) inl_med=%.3f p10=%.3f lxy0=%.1f icp_ms med=%.1f p95=%.1f"
              % (tag, st["scans"], st["ok_r3"], st["ok_r3_pct"], st["inl_med"], st["inl_p10"],
                 st["lxy0_med"], st["icp_ms_med"], st["icp_ms_p95"]))
    for row in s1["cross_room_roc"]:
        print("  ROC %-16s: same_room TP=%2d/%2d | diff_room FP=%2d/%2d (%.1f%%) | FPs=%s"
              % (row["config"], row["same_room_tp"], row["same_room_total"],
                 row["diff_room_fp"], row["diff_room_total"], row["fp_rate_pct"], row["fp_examples"][:3]))

    s2 = res["suite2_rotated_yaw_360"]
    print("\n[Suite 2] 0..360 deg Rotated Takeoff Yaw Sweep (24 headings every 15 deg)")
    for k, v in s2["yaw_24_heading_sweep"].items():
        print("  %-32s: ok=%2d/24 miss=%2d flk=%d p95=(%scm, %sdeg) lat med=%.1fms p95=%.1fms missed=%s"
              % (k, v["ok"], v["miss"], v["false_lock"], v["xy_err_p95_cm"], v["yaw_err_p95_deg"],
                 v["lat_med_ms"], v["lat_p95_ms"], v["missed_degs"]))
    dz = s2["log140_deadzone_84_96_deg"]
    print("  log140 1-deg deadzone (84..96 deg): prod missed=%s | proto_fine missed=%s"
          % (dz["prod_missed_degs"], dz["proto_fine_missed_degs"]))
    print("  moving +96 deg prior_from_hint: %s" % s2["moving_rotated_prior_from_hint"])

    s3 = res["suite3_clutter_bystanders"]
    print("\n[Suite 3] 20-50% Moved Furniture & 1-3 Walking Bystanders (0 deg + rotated takeoffs)")
    for k, v in s3.items():
        p, p60, p55 = v["prod"], v["proto_060_fine"], v["proto_055_fine"]
        print("  %-31s | prod(0.68): %2d/%2d (flk=%d) | proto(0.60+fine): %2d/%2d (flk=%d) | proto(0.55+lxy15): %2d/%2d (flk=%d)"
              % (k, p["ok"], p["n"], p["false_lock"], p60["ok"], p60["n"], p60["false_lock"],
                 p55["ok"], p55["n"], p55["false_lock"]))

    s4 = res["suite4_anchors_pool_scaling"]
    print("\n[Suite 4] 5-Wing 16 m Multi-Flight Anchor Starvation & Pool Latency Scaling")
    for wk, wv in s4["multiwing_16m_anchors"].items():
        print("  %-16s | prod(max4_chron): matched=%-5s err=%s m | proto(max8_fps): matched=%-5s err=%s m"
              % (wk, wv["prod_matched"], wv["prod_err_m"], wv["proto_matched"], wv["proto_err_m"]))
    for pk, pv in s4["pool_latency_scaling_target_last_96deg"].items():
        print("  %-14s | prod: matched=%-5s %5.1fms (Nano~%.2fs) | proto: matched=%-5s %5.1fms (Nano~%.2fs)"
              % (pk, pv["prod_matched"], pv["prod_ms"], pv["prod_nano_est_s"],
                 pv["proto_matched"], pv["proto_ms"], pv["proto_nano_est_s"]))

    s5 = res["suite5_5flight_accumulation"]
    print("\n[Suite 5] 5-Flight Sequential AutoMap.run_extend() Accumulation (log140 360-pt + 1 bystander/flight)")
    for mode, trace in s5["flights_0_to_5"].items():
        print("  Mode: %s" % mode)
        for fi, t in enumerate(trace):
            print("    F%d: occ=%4d lin=%4.1f%% thick=%4.1fcm ghosts=%2d poses=%3d sz=%5.1fKB load=%4.1fms val_inl=%.3f res=%.1fcm dist_flk=%s"
                  % (fi, t["occ"], t["lin_pct"], t["wall_thick_cm"], t["byst_ghost_cells"], t["poses"],
                     t["size_kb"], t["load_ms"], t["val_inl_med"], t["val_res_med_cm"], t["distractor_false_lock"]))
    print("  AM-04 poses cap check: %s" % {k: (v["prod_saved_rows"], v["proto_linspace_rows"]) for k, v in s5["poses_cap_bug"].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print full JSON report to stdout")
    ap.add_argument("--json-out", default="", help="write JSON report to PATH")
    a = ap.parse_args()
    res = run_benchmark()
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=2)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
