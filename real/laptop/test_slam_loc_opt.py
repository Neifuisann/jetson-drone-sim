#!/usr/bin/env python3
"""Unit, adversarial, and offline real-bag replay tests for slam-lead localization & fusion upgrades.

Covers:
  1. Strict Python 3.6 AST compatibility across all modified Jetson/shared modules.
  2. Adaptive multi-scan super-scan accumulation (ScanWindowBuffer + KISS-ICP voxel_downsample_2d)
     and D430 virtual 2D LiDAR slice fusion (merge_virtual_lidar + gpu.accel.depth_virtual_lidar).
  3. Native C++/CUDA CSM hook parity against pure-NumPy fallback in scan_loc.py.
  4. Spatial-keyframe LocalSubmapOdom under sparse scans, injected EKF drift, and frontier motion.
  5. Safe VIO-anchored AutoMap.record_frontier_scan online extension & anti-smear adversarial gates.
  6. PositionSupervisor degraded-usable 'lidar_odom' state machine, belly_vel cross-check, & telemetry.
  7. ShadowXY extended 15-25 s blackout bridging via belly_vel + lidar_odom.
  8. Multi-session pose-graph map merging (scan_loc.merge_sessions_to_map).
  9. Real offline replays on Flight #11 (rec_20261209_103835 / 104202 / 103727), Flight #10
     (20261219_193936), historical log85/log86 (hall_flight_map_20261205_r11.npz), and room2.npz.
"""
import ast
import math
import os
import sys
import tempfile
import time

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "real", "loopclose"))
sys.path.insert(0, os.path.join(REPO, "real", "jetson"))

import pos_supervisor as ps
import scan_loc as sl
from xy_fusion import ShadowXY


# ---------------------------------------------------------------- helpers


def _make_rect_walls(x0, x1, y0, y1, step=0.05):
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)
    pts = []
    for x in xs:
        pts.append((x, y0))
        pts.append((x, y1))
    for y in ys:
        pts.append((x0, y))
        pts.append((x1, y))
    return np.asarray(pts, dtype=np.float64)


def _raycast_room(walls_pts, pose, n_rays=72, rng=None, drop_prob=0.0, noise=0.01, rmax=11.0):
    """Simulate a 2D body-FLU LiDAR scan from wall point cloud with optional stochastic dropout."""
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    dx = walls_pts[:, 0] - px
    dy = walls_pts[:, 1] - py
    c, s = math.cos(-pyaw), math.sin(-pyaw)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    r = np.hypot(bx, by)
    ang = np.arctan2(by, bx)
    ok = (r >= 0.35) & (r <= rmax)
    bx, by, r, ang = bx[ok], by[ok], r[ok], ang[ok]
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * n_rays).astype(np.int32) % n_rays
    hits = []
    for b in range(n_rays):
        m = bins == b
        if not np.any(m):
            continue
        if rng is not None and drop_prob > 0.0 and rng.random() < drop_prob:
            continue
        j = int(np.argmin(r[m]))
        hx = float(bx[m][j])
        hy = float(by[m][j])
        if rng is not None and noise > 0.0:
            hx += float(rng.normal(0.0, noise))
            hy += float(rng.normal(0.0, noise))
        hits.append((hx, hy))
    return np.asarray(hits, dtype=np.float64) if hits else np.zeros((0, 2), dtype=np.float64)


def _feed_ekf(sup, t, x=0.0, y=0.0, z=-1.2, vx=0.0, vy=0.0, vz=0.0, roll=0.0, pitch=0.0, yaw=0.0, hagl=1.2):
    qw, qx, qy, qz = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
    sup.on_ekf_att(t, (qw, qx, qy, qz))
    sup.on_ekf_lpos(t, x, y, z, vx, vy, vz, hagl=hagl, hagl_valid=True, xy_valid=True)


# ---------------------------------------------------------------- 1. Py3.6 AST check


class TestPy36Compatibility:
    FILES = [
        "real/loopclose/scan_loc.py",
        "real/jetson/lidar_loc.py",
        "real/jetson/pos_supervisor.py",
        "real/jetson/xy_fusion.py",
    ]

    @pytest.mark.parametrize("rel_path", FILES)
    def test_strict_python36_ast(self, rel_path):
        full = os.path.join(REPO, rel_path)
        assert os.path.isfile(full), "missing %s" % full
        with open(full, "r", encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=full)
        named_expr = getattr(ast, "NamedExpr", None)
        match_node = getattr(ast, "Match", None)
        for node in ast.walk(tree):
            if named_expr is not None:
                assert not isinstance(node, named_expr), "%s uses Python 3.8+ walrus := at line %d" % (
                    rel_path, getattr(node, "lineno", -1))
            if match_node is not None:
                assert not isinstance(node, match_node), "%s uses Python 3.10+ match at line %d" % (
                    rel_path, getattr(node, "lineno", -1))
            if isinstance(node, ast.FunctionDef):
                assert not getattr(node.args, "posonlyargs", []), "%s uses Python 3.8+ '/' args at line %d" % (
                    rel_path, node.lineno)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pymavlink", "%s imports pymavlink" % rel_path
            if isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    for alias in node.names:
                        assert alias.name != "annotations", "%s uses Python 3.7+ future annotations" % rel_path
                assert node.module != "pymavlink", "%s imports pymavlink" % rel_path
        # Check for Python 3.8+ f-string debug specifier (=) via raw source tokens inside JoinedStr
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                for v in node.values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.rstrip().endswith("="):
                        # Only flag if immediately followed by a FormattedValue
                        idx = node.values.index(v)
                        if idx + 1 < len(node.values) and isinstance(node.values[idx + 1], ast.FormattedValue):
                            pytest.fail("%s may use Python 3.8+ f-string '=' at line %d" % (rel_path, node.lineno))


# ---------------------------------------------------------------- 2. Super-scan & virtual lidar


class TestSparseSuperScanAndVirtualLidar:
    def test_voxel_downsample_preserves_newest_and_dedups(self):
        pts = np.array([
            [1.03, 2.05],   # voxel (17, 34) (newest -> kept)
            [1.04, 2.06],   # voxel (17, 34) (older -> dropped)
            [1.05, 2.07],   # voxel (17, 34) (older -> dropped)
            [2.50, -3.10],  # voxel (41, -52)
            [float("nan"), 0.0],
            [1e120, 0.0],
        ], dtype=np.float64)
        out = sl.voxel_downsample_2d(pts, voxel_size=0.06)
        assert len(out) == 2
        assert np.allclose(out[0], [1.03, 2.05])
        assert np.allclose(out[1], [2.50, -3.10])
        assert len(sl.voxel_downsample_2d(np.zeros((0, 2)), voxel_size=0.06)) == 0

    def test_scan_window_dense_passthrough_and_sparse_accumulation(self):
        wb = sl.ScanWindowBuffer(max_scans=5, max_age_s=1.0, dense_thr=36, voxel_size=0.06)
        # Dense scan >= 36 pts passes straight through with zero windowing overhead
        L_dense = np.column_stack([np.linspace(1.0, 5.0, 40), np.zeros(40)])
        out_d, meta_d = wb.push_and_build(1.0, L_dense, (0.0, 0.0, 0.0))
        assert not meta_d["used_window"]
        assert len(out_d) == 40
        assert np.allclose(out_d, L_dense)

        # Sparse scans across moving/rotating trajectory accumulate into current body FLU frame
        wb.reset()
        walls = _make_rect_walls(-2.0, 10.0, -3.0, 3.0, step=0.05)
        rng = np.random.default_rng(7)
        n_single_list, n_super_list = [], []
        for k in range(5):
            t = 10.0 + k * 0.16
            pose = (0.15 * k, 0.05 * k, 0.08 * k)
            L_k = _raycast_room(walls, pose, n_rays=72, rng=rng, drop_prob=0.80, noise=0.005)
            L_sup, meta = wb.push_and_build(t, L_k, pose, epoch=1)
            n_single_list.append(len(L_k))
            n_super_list.append(len(L_sup))
        assert n_super_list[-1] > 2.2 * n_single_list[-1], "expected super-scan growth: %s vs %s" % (
            n_super_list, n_single_list)
        assert meta["used_window"] and meta["n_scans"] == 5

        # Epoch change or clock jump clears buffer cleanly
        L_tiny = np.array([[2.0, 0.0], [2.5, 0.5]])
        out_ep, meta_ep = wb.push_and_build(10.80, L_tiny, (0.6, 0.2, 0.32), epoch=2)
        assert not meta_ep["used_window"] and len(out_ep) == 2

        out_back, meta_back = wb.push_and_build(9.0, L_tiny, (0.6, 0.2, 0.32), epoch=2)
        assert not meta_back["used_window"] and len(out_back) == 2

    def test_merge_virtual_lidar_gating_dedup_and_accel_integration(self):
        # Dense real scan (>= 20) ignores virtual rays completely
        L_dense = np.column_stack([np.full(22, 3.0), np.linspace(-2.0, 2.0, 22)])
        L_virt = np.array([[2.0, 0.0], [2.5, 0.3], [7.0, 0.0]])
        merged, added = sl.merge_virtual_lidar(L_dense, L_virt, max_range=5.5, sparse_thr=20)
        assert added == 0 and len(merged) == 22

        # Sparse real scan (< 20): real bin takes precedence, > 5.5 m dropped, uncovered bins added
        L_sparse = np.array([[3.0, 0.0], [3.0, 0.5], [3.0, -0.5]])  # angles ~ 0, +9.5 deg, -9.5 deg
        L_v = np.array([
            [2.0, 0.01],   # same angular bin as (3.0, 0.0) -> skipped!
            [2.5, 1.5],    # ~31 deg -> added!
            [2.5, -1.5],   # ~-31 deg -> added!
            [6.5, 0.8],    # > max_range 5.5 m -> skipped!
            [0.20, 0.0],   # < min_range 0.35 m -> skipped!
        ])
        m2, n_add = sl.merge_virtual_lidar(L_sparse, L_v, max_range=5.5, min_range=0.35, bin_deg=3.0, sparse_thr=20)
        assert n_add == 2 and len(m2) == 5

        # End-to-end integration with real/jetson/gpu/accel.py depth_virtual_lidar on synthetic wall depth image
        from gpu import accel as gacc
        # Synthetic 480x640 uint16 depth image of a vertical wall at 3.0 m ahead
        d_img = np.full((480, 640), 3000, dtype=np.uint16)
        pts_v, rng_v, ang_v = gacc.depth_virtual_lidar(d_img, roll=0.0, pitch=0.0, hagl=1.2)
        assert len(pts_v) >= 15
        assert np.all(pts_v[:, 0] > 2.0) and np.all(pts_v[:, 0] < 4.0)
        m3, n_add3 = sl.merge_virtual_lidar(L_sparse, pts_v, max_range=5.5, sparse_thr=20)
        assert n_add3 >= 10 and len(m3) >= 13

    def test_adaptive_gate(self):
        ag = sl.AdaptiveGate(initial_sigma=0.18, gate_min=0.45, gate_max=0.95)
        g0 = ag.gate()
        assert 0.45 <= g0 <= 0.95
        for _ in range(30):
            ag.update(0.05, 0.0)
        assert ag.gate() <= g0
        for _ in range(25):
            ag.update(0.40, 0.05)
        assert ag.gate() > 0.70
        ag.update(float("nan"), float("inf"))
        assert math.isfinite(ag.gate())


# ---------------------------------------------------------------- 3. Native GPU/C++ CSM parity


class TestGpuCsmHookParity:
    def test_search_vol_and_bnb_parity_with_numpy(self):
        walls = _make_rect_walls(-4.0, 4.0, -3.0, 3.0, step=0.05)
        g = sl.GridMap.build(np.repeat(walls, 2, axis=0), res=0.05, min_hits=2)
        L = _raycast_room(walls, (0.5, -0.3, 0.2), n_rays=90)
        prior = np.array([0.0, 0.0, 0.0])
        xs = np.arange(-0.8, 0.801, 0.10)
        ys = np.arange(-0.8, 0.801, 0.10)
        yaws = np.radians(np.arange(-16.0, 16.01, 2.0))

        # Reset cache so native backend is probed cleanly
        sl._GPU_ACCEL_CACHE[0], sl._GPU_ACCEL_CACHE[1] = False, None
        acc = sl._get_gpu_accel()
        v_nat, _, _, _ = sl._search_vol(g, L, prior, xs, ys, yaws, sigma=0.15)
        pyr = sl.bnb_pyramid(g, sigma=0.20, max_depth=4)
        rb_nat = sl.bnb_search_batched(pyr, L, prior, xy=2.0, yaw_deg=25.0, ang_step_deg=3.0)

        # Pure-NumPy fallback comparison
        sl._GPU_ACCEL_CACHE[0], sl._GPU_ACCEL_CACHE[1] = True, None
        try:
            v_np, _, _, _ = sl._search_vol(g, L, prior, xs, ys, yaws, sigma=0.15)
            rb_np = sl.bnb_search_batched(pyr, L, prior, xy=2.0, yaw_deg=25.0, ang_step_deg=3.0)
        finally:
            sl._GPU_ACCEL_CACHE[0], sl._GPU_ACCEL_CACHE[1] = False, None

        assert float(np.max(np.abs(v_nat - v_np))) < 1e-3
        assert np.allclose(rb_nat["pose"], rb_np["pose"], atol=1e-4)
        assert abs(rb_nat["score"] - rb_np["score"]) < 1e-3
        if acc is not None:
            assert acc.get_backend() in ("cpp_cpu", "cuda_sm53")


# ---------------------------------------------------------------- 4. LocalSubmapOdom


class TestLocalSubmapOdom:
    def test_hover_under_injected_ekf_drift_with_sparse_scans(self):
        walls = _make_rect_walls(-2.0, 12.0, -3.5, 3.5, step=0.05)
        rng = np.random.default_rng(42)
        lo = sl.LocalSubmapOdom(win_scans=5)
        true_pose = np.array([8.0, 0.5, 0.1])

        # Anchor silently for 1.5 s (0 ICP cost) before blackout
        for k in range(10):
            t = k * 0.16
            L = _raycast_room(walls, true_pose, n_rays=72, rng=rng, drop_prob=0.78, noise=0.01)
            lo.anchor(t, true_pose, true_pose, L_body=L, epoch=0)
        assert lo.grid is None  # lazy build — zero ICP/grid work while anchored

        # 30 s hover blackout with +0.10 m/s (+3.0 m total!) injected EKF drift
        n_r3 = 0
        sig_prev = 0.0
        for k in range(180):
            t = 1.6 + k * 0.16
            dt_b = t - 1.6
            drifted_odom = np.array([true_pose[0] + 0.10 * dt_b, true_pose[1] - 0.04 * dt_b, true_pose[2]])
            L = _raycast_room(walls, true_pose, n_rays=72, rng=rng, drop_prob=0.78, noise=0.01)
            res = lo.step(t, L, drifted_odom, epoch=0)
            assert res is not None
            assert res["sigma_xy"] >= sig_prev - 1e-9
            sig_prev = res["sigma_xy"]
            if res["rank"] == 3:
                n_r3 += 1
        final_err = math.hypot(lo.cur_pose[0] - true_pose[0], lo.cur_pose[1] - true_pose[1])
        raw_drift = math.hypot(0.10 * (180 * 0.16), -0.04 * (180 * 0.16))
        assert n_r3 >= 140, "expected >= 78%% rank-3 matches on sparse hover, got %d/180" % n_r3
        assert final_err < 0.35, "expected < 0.35 m drift vs %.2f m EKF drift, got %.3f m" % (raw_drift, final_err)

    def test_reset_of_the_ekf_onto_our_own_position_keeps_the_submap(self):
        # Flight #13: PX4 reset onto the lidar odometry, the submap was thrown away and "none" lasted 21 s
        walls, rng = _make_rect_walls(-2.0, 12.0, -3.5, 3.5, step=0.05), np.random.default_rng(3)
        true_pose = np.array([8.0, 0.5, 0.1])

        def fly(epoch_after):
            lo = sl.LocalSubmapOdom(win_scans=5)
            scan = lambda: _raycast_room(walls, true_pose, n_rays=72, rng=rng, drop_prob=0.7, noise=0.01)  # noqa: E731
            for k in range(10):
                lo.anchor(k * 0.16, true_pose, true_pose, L_body=scan(), epoch=0, frame=0)
            res = None
            for k in range(60):
                off = np.array([0.9, -0.4, 0.0]) if k < 30 else np.zeros(3)   # EKF 1 m off, then reset onto our position
                res = lo.step(1.6 + 0.16 * k, scan(), true_pose + off, epoch=0 if k < 30 else epoch_after, frame=int(k >= 30))
                if k == 0:
                    lo.cur_pose = true_pose.copy()                             # the 1 m came slowly, before this
            return res, lo

        res, lo = fly(0)
        assert res is not None and res["rank"] >= 2
        assert math.hypot(*(lo.cur_pose[:2] - true_pose[:2])) < 0.15
        assert fly(1)[0] is None                                               # any other reset still voids it

    def test_moving_frontier_and_adversarial_resets(self):
        walls = _make_rect_walls(-2.0, 14.0, -3.0, 3.0, step=0.05)
        # Add interior pillar so corridor stays rank-3 during travel
        pillar = _make_rect_walls(5.5, 6.2, -0.5, 0.5, step=0.05)
        walls = np.vstack([walls, pillar])
        rng = np.random.default_rng(11)
        lo = sl.LocalSubmapOdom(win_scans=5)
        for k in range(6):
            p = np.array([1.0 + 0.05 * k, 0.0, 0.0])
            lo.anchor(k * 0.16, p, p, L_body=_raycast_room(walls, p, n_rays=72, rng=rng, drop_prob=0.75), epoch=0)
        n_ok = 0
        for k in range(60):
            t = 1.0 + k * 0.16
            p_true = np.array([1.3 + 0.10 * k, 0.0, 0.0])
            # Small +0.02 m/s drift
            p_odom = np.array([p_true[0] + 0.02 * (t - 1.0), 0.0, 0.0])
            L = _raycast_room(walls, p_true, n_rays=72, rng=rng, drop_prob=0.75, noise=0.01)
            res = lo.step(t, L, p_odom, epoch=0)
            if res is not None and res["rank"] >= 2:
                n_ok += 1
        assert n_ok >= 45
        # Adversarial epoch change / clock jump / unphysical 5 m jump resets safely
        assert lo.step(10.8, np.array([[2.0, 0.0]]), (7.3, 0.0, 0.0), epoch=1) is None
        assert lo.cur_pose is None
        lo.anchor(20.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), L_body=np.array([[2.0, 0.0]]))
        assert lo.step(20.2, np.array([[2.0, 0.0]]), (5.0, 0.0, 0.0), epoch=0) is None
        assert lo.cur_pose is None

    def test_unmatched_clutter_does_not_poison_grid_or_evict_anchors(self):
        """Regression for #36 item 2: rk == 0 ICP-failed clutter must never bake into self.grid or evict anchors."""
        walls = _make_rect_walls(-3.0, 3.0, -3.0, 3.0, step=0.05)
        lo = sl.LocalSubmapOdom(win_scans=1, max_kf=20)
        for k in range(6):
            t = k * 0.2
            L = _raycast_room(walls, (0.0, 0.0, 0.0), n_rays=72)
            lo.anchor(t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), L_body=L, epoch=0)
        # First clean step builds self.grid from the 6 room anchors
        L_clean = _raycast_room(walls, (0.0, 0.0, 0.0), n_rays=72)
        r0 = lo.step(1.2, L_clean, (0.0, 0.0, 0.0), epoch=0)
        assert r0 is not None and r0["rank"] == 3 and lo.grid is not None
        n_kf_before = len(lo.kfs)
        occ_before = int(lo.grid.occ.sum())
        orig_ts = {kf[0] for kf in lo.kfs}

        # Inject 30 scans of unmatched r = 1.0 m ghost clutter circle with +0.15 m/scan drift
        angs = np.linspace(-math.pi, math.pi, 48, endpoint=False)
        L_clutter = np.column_stack([np.cos(angs), np.sin(angs)])
        ranks = []
        for k in range(30):
            t = 1.4 + k * 0.2
            res = lo.step(t, L_clutter, (0.15 * (k + 1), 0.0, 0.0), epoch=0)
            assert res is not None
            ranks.append(res["rank"])
        assert all(rk == 0 for rk in ranks), "clutter self-locked: ranks=%s" % ranks
        assert len(lo.kfs) == n_kf_before, "rk==0 clutter added keyframes: %d -> %d" % (n_kf_before, len(lo.kfs))
        assert int(lo.grid.occ.sum()) == occ_before, "rk==0 clutter poisoned occ: %d -> %d" % (occ_before, int(lo.grid.occ.sum()))
        assert orig_ts.issubset({kf[0] for kf in lo.kfs}), "rk==0 clutter evicted clean anchors"


# ---------------------------------------------------------------- 5. AutoMap frontier extension


class TestAutoMapFrontierExtension:
    def test_frontier_growth_and_anti_smear_gates(self):
        # Takeoff-only map covers x in [-3, 3], y in [-3, 3]; real room extends to x = -9 m
        walls_init = _make_rect_walls(-3.0, 3.0, -3.0, 3.0, step=0.05)
        # Remove west wall at x=-3 so real room continues smoothly to -9 m
        walls_init = walls_init[walls_init[:, 0] > -2.9]
        walls_full = _make_rect_walls(-9.0, 3.0, -3.0, 3.0, step=0.05)
        g = sl.GridMap.build(np.repeat(walls_init, 3, axis=0), res=0.05, min_hits=2)
        orig_occ = int(g.occ.sum())

        with tempfile.TemporaryDirectory() as td:
            p_npz = os.path.join(td, "hall.npz")
            g.save(p_npz)
            am = ps.AutoMap(mode="auto", map_dir=td, extend_period_s=3.0)
            am.status = "matched"
            am.active_map = "hall.npz"
            am.active_map_path = p_npz
            assert am.max_occ == 8000

            pose_ok = (-4.5, 0.0, math.pi)
            L_ok = _raycast_room(walls_full, pose_ok, n_rays=90)

            # Anti-smear gate 1: ekf_suspect rejected
            assert not am.record_frontier_scan(10.0, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, ekf_suspect=True,
                                               dt_since_r3=3.0, dist_since_r3=2.0)
            # Gate 2: low VIO quality / low features / high physics error rejected
            assert not am.record_frontier_scan(10.2, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=70, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            assert not am.record_frontier_scan(10.4, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=6, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            assert not am.record_frontier_scan(10.6, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.35, dt_since_r3=3.0, dist_since_r3=2.0)
            # Gate 3: drift budget exceeded (> 12 s or > 6 m since last rank-3) rejected
            assert not am.record_frontier_scan(10.8, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=15.0, dist_since_r3=2.0)
            assert not am.record_frontier_scan(11.0, L_ok, pose_ok, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=4.0, dist_since_r3=7.0)
            # Gate 4: high dynamics (speed / tilt / yaw rate) rejected
            assert not am.record_frontier_scan(11.2, L_ok, pose_ok, 1.2, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            assert not am.record_frontier_scan(11.4, L_ok, pose_ok, 0.3, 14.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            assert not am.record_frontier_scan(11.6, L_ok, pose_ok, 0.3, 3.0, math.radians(25.0), g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            # Gate 5: drifted VIO pose disagreeing with existing walls (> 6 cm overlap residual) rejected!
            pose_drifted = (-2.0, 0.25, math.pi)
            L_from_true = _raycast_room(walls_full, (-2.0, 0.0, math.pi), n_rays=90)
            assert not am.record_frontier_scan(11.8, L_from_true, pose_drifted, 0.3, 3.0, 0.05, g,
                                               vio_q=95, vio_n_feat=16, vio_phys_err=0.05, dt_since_r3=3.0, dist_since_r3=2.0)
            assert am._ext_scans == 0  # ZERO corrupted scans buffered!

            # Now feed 8 clean frontier scans at (-4.5, 0) -> must trigger extension & grow map into -9 m wing!
            triggered = False
            for k in range(10):
                t = 20.0 + k * 0.5
                if am.record_frontier_scan(t, L_ok, pose_ok, 0.3, 3.0, 0.03, g,
                                           vio_q=95, vio_n_feat=16, vio_phys_err=0.05,
                                           dt_since_r3=3.0, dist_since_r3=2.5):
                    triggered = True
                    break
            assert triggered
            ok_e, g_new, _msg = am.run_extend(25.0, g)
            assert ok_e and g_new is not None
            assert int(g_new.occ.sum()) > orig_occ + 50
            # Subsequent scan in the newly extended west wing now gets rank-3 ICP!
            fx = sl.icp(g_new, L_ok, (-4.4, 0.1, math.pi + 0.03))
            assert fx is not None and fx["rank"] == 3 and fx["inl"] >= 0.85


# ---------------------------------------------------------------- 6. PositionSupervisor lidar_odom


class TestPositionSupervisorLidarOdomAndTelemetry:
    def test_no_cold_start_and_clean_vio_to_lidar_odom_handoff(self):
        sup = ps.PositionSupervisor(rate_hz=10.0, odom_bridge_max_s=25.0)
        _feed_ekf(sup, 1.0, x=0.0, y=0.0)
        # Feeding lidar_odom while active_source == "none" must NEVER cold-start EV_pos!
        st = sup.on_lidar_odom(1.0, 0.0, 0.0, 0.0, 0.40, 0.80, 35, 3, 0.5, 0.1, now=1.0)
        assert st == "ok"
        assert sup.step(1.0, vel_aiding_ok=True) is None
        assert sup.active_source == "none"

        # Anchor via healthy VIO from t=2.0..4.0 s (past vio_settle_s=0.8 + vio_q_hold=0.5)
        sup.on_features("msckf", 10, 2.0)
        sup.on_features("slam", 6, 2.0)
        assert sup.vio_n_feat(2.0) == 16
        out = None
        for k in range(21):
            t = 2.0 + 0.1 * k
            _feed_ekf(sup, t, x=0.05 * k, y=0.0, vx=0.5, vy=0.0)
            sup.on_features("msckf", 12, t)
            sup.on_vio_pose(t, (0.05 * k, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t)
            out = sup.step(t, vel_aiding_ok=True)
        assert out is not None and out["source"] == "vio"

        # VIO drops at t=4.1 s; feed local-submap lidar_odom for 20 s -> continuous 'lidar_odom' without step!
        prev_xy = sup.last_pub_xy
        for k in range(1, 200):
            t = 4.0 + 0.1 * k
            age = 0.1 * k
            # Slight EKF drift (+0.02 m/s), true pose stays at x=1.0
            _feed_ekf(sup, t, x=1.0 + 0.02 * age, y=0.0, vx=0.02, vy=0.0)
            if k % 2 == 1:
                sig = min(0.88, 0.38 + 0.02 * age)
                st = sup.on_lidar_odom(t, 1.0, 0.0, 0.0, sig, 0.78, 36, 3, age, 0.1, now=t)
                assert st == "ok"
            out = sup.step(t, vel_aiding_ok=True)
            assert out is not None
            if age > 0.6:
                assert out["source"] == "lidar_odom"
                assert 55 <= out["quality"] <= 75
                assert 0.38 <= out["pos_std"] <= 0.90
                assert math.isclose(out["yaw_std"], 0.22, abs_tol=1e-6)
                step_d = math.hypot(out["pos"][0] - prev_xy[0], out["pos"][1] - prev_xy[1])
                assert step_d < 0.06, "step jump on lidar_odom tick: %.3f m" % step_d
            prev_xy = out["pos"][:2]

        # Past odom_bridge_max_s (25.0 s): drops cleanly to 'none' (no infinite holdover chaining!)
        t_exp = 30.0
        _feed_ekf(sup, t_exp, x=1.5, y=0.0, vx=0.0, vy=0.0)
        assert sup.on_lidar_odom(t_exp, 1.0, 0.0, 0.0, 0.70, 0.80, 36, 3, 26.0, 0.5, now=t_exp) == "bounds"
        assert sup.step(t_exp, vel_aiding_ok=True) is None
        assert sup.active_source == "none"

    def test_lidar_odom_vel_gate_and_priority(self):
        sup = ps.PositionSupervisor(rate_hz=10.0)
        _feed_ekf(sup, 1.0, x=0.0, y=0.0, vx=0.0, vy=0.0)
        # Belly says stationary (0, 0)
        sup.filter_belly_vel(1.0, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(1.0, 0.0, 0.0, 0.0, 0.40, 0.80, 36, 3, 1.0, 0.1, now=1.0) == "ok"
        _feed_ekf(sup, 1.5, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.filter_belly_vel(1.5, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        # Corridor slide jump of +0.8 m in 0.5 s (1.6 m/s vs belly 0 m/s) -> rejected by vel_gate!
        assert sup.on_lidar_odom(1.5, 0.8, 0.0, 0.0, 0.40, 0.80, 36, 3, 1.5, 0.9, now=1.5) == "vel_gate"
        assert sup.lidar_odom_fix is None
        # Low rank / low inl / NaN rejected
        assert sup.on_lidar_odom(1.6, 0.0, 0.0, 0.0, 0.40, 0.80, 36, 2, 1.6, 0.1, now=1.6) == "low_rank"
        assert sup.on_lidar_odom(1.6, float("nan"), 0.0, 0.0, 0.40, 0.80, 36, 3, 1.6, 0.1, now=1.6) == "bad_fix"
        # EKF suspect rejected
        _feed_ekf(sup, 2.0, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.ekf_vel_suspect_until = 5.0
        assert sup.on_lidar_odom(2.0, 0.0, 0.0, 0.0, 0.40, 0.80, 36, 3, 2.0, 0.1, now=2.0) == "ekf_suspect"


# ---------------------------------------------------------------- 7. ShadowXY extended bridging


class TestShadowXYExtendedBridging:
    def test_belly_and_lidar_odom_bridge_18s_and_expire_past_25s(self):
        sh = ShadowXY(stale_vio=0.5, stale_lidar=1.2, bridge=2.5, bridge_odom=25.0)
        # Unanchored belly_vel / lidar_odom must NEVER cold-start an estimate
        sh.position(0.5, 0.5, 0.0, 0.0, 0)
        sh.belly_vel(0.5, 0.5, 0.0, 0.0, 0.0)
        assert sh.estimate(0.5) is None

        # Anchor with lidar at t=1.0 s
        for i in range(1, 51):
            t = 0.5 + 0.01 * i
            sh.position(t, t, 0.0, 0.0, 0)
        sh.lidar(1.0, {"t": 1.0, "x": 0.0, "y": 0.0, "rank": 3, "inl": 0.90})
        assert sh.estimate(1.0) is not None

        # 18 s VIO+lidar blackout with EKF drifting +0.05 m/s while true drone sits at (0, 0)
        for i in range(1, 1801):
            t = 1.0 + 0.01 * i
            drift = 0.05 * (t - 1.0)
            sh.position(t, t, drift, 0.0, 0)
            if i % 10 == 0:
                sh.belly_vel(t, t, 0.0, 0.0, 0.0, std_v=0.15)
            if i % 20 == 0:
                sh.lidar_odom(t, {"t": t, "x": 0.0, "y": 0.0, "rank": 3, "inl": 0.80})
        est = sh.estimate(19.0)
        assert est is not None, "ShadowXY must stay bridged across 18 s blackout"
        assert abs(est[0]) < 0.25, "expected drift rejected (< 0.25 m vs 0.90 m EKF drift), got %.3f m" % est[0]
        assert sh.belly_steps > 100 and sh.odom_fixes > 50

        # Continue past bridge_odom (25 s) -> expires cleanly!
        for i in range(1801, 2601):
            t = 1.0 + 0.01 * i
            sh.position(t, t, 0.05 * (t - 1.0), 0.0, 0)
            if i % 10 == 0:
                sh.belly_vel(t, t, 0.0, 0.0, 0.0, std_v=0.15)
        assert sh.estimate(27.0) is None

    def test_belly_vel_no_double_count_during_healthy_vio_and_fc_latency(self):
        """Regression for #36 item 1: FC-latency timestamping, zero VIO double-count, and bridge_odom=0 disable."""
        I2 = ((1.0, 0.0), (0.0, 1.0))
        # (b) 5 s of 15 Hz healthy VIO + 30 Hz belly_vel: belly must NOT double-integrate while VIO is fresh!
        sh_vio = ShadowXY(stale_vio=0.5, stale_lidar=1.2, bridge=2.5, bridge_odom=25.0)
        sh_both = ShadowXY(stale_vio=0.5, stale_lidar=1.2, bridge=2.5, bridge_odom=25.0)
        for i in range(1, 301):
            n = i / 60.0
            t_fc = n - 0.015  # 15 ms live FC sample lag
            ekf_x = 0.05 * t_fc
            for s in (sh_vio, sh_both):
                s.position(n, t_fc, ekf_x, 0.0, 0)
            if i % 4 == 0:  # 15 Hz healthy VIO reporting true speed 0.20 m/s (+0.15 m/s vs EKF)
                t_v = t_fc - 0.02
                if sh_vio.at(t_v) is not None:
                    sh_vio.vio(n, t_v, (0.20 * t_v, 0.0), I2, 1, 100)
                    sh_both.vio(n, t_v, (0.20 * t_v, 0.0), I2, 1, 100)
            if i % 2 == 0 and sh_both.fc:  # 30 Hz belly_vel using FC-clamped exposure timestamp
                fc_last = sh_both.fc[-1][0]
                t_bv = min(fc_last, max(sh_both.fc[0][0], n - 0.06))
                if t_bv > sh_both.tb:
                    sh_both.belly_vel(n, t_bv, 0.20, 0.0, 0.0, std_v=0.15)
        assert sh_both.belly_steps == 0, "belly_vel double-counted during healthy VIO (%d steps)" % sh_both.belly_steps
        assert abs(sh_both.dx - sh_vio.dx) < 1e-12
        skipped_before = sh_both.skipped

        # (a) During a real outage with 15 ms FC lag, FC-clamped exposure timestamp succeeds with 0 outage skips!
        for i in range(301, 661):
            n = i / 60.0
            t_fc = n - 0.015
            sh_both.position(n, t_fc, 0.05 * t_fc, 0.0, 0)
            if i % 6 == 0 and sh_both.fc:  # 10 Hz pos_supervisor tick()
                fc_last = sh_both.fc[-1][0]
                t_bv = min(fc_last, max(sh_both.fc[0][0], n - 0.06))
                if t_bv > sh_both.tb:
                    sh_both.belly_vel(n, t_bv, 0.20, 0.0, 0.0, std_v=0.15)
        assert sh_both.belly_steps >= 45 and (sh_both.skipped - skipped_before) == 0
        assert sh_both.estimate(660 / 60.0) is not None

        # (c) bridge_odom=0 disables extended bridging past standard bridge (2.5 s)
        sh_off = ShadowXY(stale_vio=0.5, stale_lidar=1.2, bridge=2.5, bridge_odom=0.0)
        for i in range(1, 51):
            t = 0.02 * i
            sh_off.position(t, t, 0.0, 0.0, 0)
        sh_off.lidar(1.0, {"t": 1.0, "x": 0.0, "y": 0.0, "rank": 3, "inl": 0.90})
        for i in range(51, 220):
            t = 0.02 * i
            sh_off.position(t, t, 0.0, 0.0, 0)
            if i % 5 == 0:
                sh_off.belly_vel(t, t, 0.0, 0.0, 0.0, std_v=0.15)
        assert sh_off.estimate(4.38) is None


# ---------------------------------------------------------------- 8. Multi-session map merge


class TestMultiSessionMerge:
    def test_rotated_two_session_merge(self):
        # Full L-shaped hall: main room [-4, 4] x [-3, 3] + west wing [-10, -4] x [-2.5, 2.5]
        w1 = _make_rect_walls(-4.0, 4.0, -3.0, 3.0, step=0.05)
        w1 = w1[~((w1[:, 0] < -3.95) & (np.abs(w1[:, 1]) < 2.45))]
        w2 = _make_rect_walls(-10.0, -4.0, -2.5, 2.5, step=0.05)
        w2 = w2[~((w2[:, 0] > -4.05) & (np.abs(w2[:, 1]) < 2.45))]
        walls_true = np.vstack([w1, w2])

        # Session 1 explores east/center [-3..2] in world frame
        s1_scans = []
        for k in range(30):
            p = np.array([2.0 - 0.16 * k, 0.2 * math.sin(0.3 * k), 0.05 * k])
            L = _raycast_room(walls_true, p, n_rays=90)
            s1_scans.append((float(k) * 0.2, L, p))

        # Session 2 starts at a DIFFERENT origin and rotated by +35 deg, explores center -> west wing [-9 m]
        T_s2_to_w = np.array([-2.2, 0.4, math.radians(35.0)])
        T_w_to_s2 = sl._se2_inv(T_s2_to_w)
        s2_scans = []
        for k in range(40):
            p_w = np.array([-1.0 - 0.20 * k, 0.2 * math.cos(0.25 * k), math.pi + 0.04 * k])
            p_s2 = sl._se2_compose(T_w_to_s2, p_w)
            L = _raycast_room(walls_true, p_w, n_rays=90)
            s2_scans.append((100.0 + float(k) * 0.2, L, p_s2))

        g_merged, summary = sl.merge_sessions_to_map(
            [{"label": "s1", "scans": s1_scans}, {"label": "s2", "scans": s2_scans}],
            res=0.05, min_hits=2, window_scans=3,
        )
        assert g_merged is not None
        assert summary["n_merged"] == 2
        T_est = np.asarray(summary["sessions"][1]["T_align"])
        assert math.hypot(T_est[0] - T_s2_to_w[0], T_est[1] - T_s2_to_w[1]) < 0.20
        assert abs(sl._wrap_scalar(T_est[2] - T_s2_to_w[2])) < math.radians(3.0)
        # Verify localization deep in the west wing at (-8.5, 0.0) works cleanly on the merged map
        L_west = _raycast_room(walls_true, (-8.5, 0.0, math.pi), n_rays=90)
        fx = sl.icp(g_merged, L_west, (-8.3, 0.15, math.pi + 0.05))
        assert fx is not None and fx["rank"] == 3 and fx["inl"] >= 0.85


# ---------------------------------------------------------------- 9. Real offline bag replays


def _has_rosbag2():
    try:
        import rosbag2_py  # noqa: F401
        from px4_msgs.msg import VehicleLocalPosition  # noqa: F401
        return True
    except Exception:
        return False


def _load_real_bag(bag_dir, rmin=0.35, rmax=11.5, min_hagl=0.35):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    lpos_t = next((k for k in ("/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_local_position") if k in types), None)
    att_t = next((k for k in ("/fmu/out/vehicle_attitude", "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_odometry_v1") if k in types), None)
    want = [x for x in ("/scan", lpos_t, att_t) if x is not None]
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    cls = {k: get_message(types[k]) for k in want}

    lpos, att, scans = [], [], []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t_bag = t_ns * 1e-9
        m = deserialize_message(data, cls[topic])
        if topic == lpos_t:
            if not (getattr(m, "xy_valid", True) and math.isfinite(m.x) and math.isfinite(m.y)):
                continue
            hagl = float(m.dist_bottom) if (getattr(m, "dist_bottom_valid", False) and math.isfinite(m.dist_bottom)) else max(0.0, -float(m.z))
            lpos.append((t_bag, float(m.x), float(m.y), float(m.vx), float(m.vy), hagl))
        elif topic == att_t:
            q = m.q
            if all(math.isfinite(float(v)) for v in q):
                r, p, y = ps.rpy_from_q_wxyz(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                att.append((t_bag, r, p, y))
        elif topic == "/scan":
            t_s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if abs(t_s - t_bag) > 5.0:
                t_s = t_bag
            st = float(getattr(m, "scan_time", 0.0))
            scans.append((t_s, np.asarray(m.ranges, dtype=np.float64), float(m.angle_min), float(m.angle_increment), st))
    lpos = np.asarray(lpos, dtype=np.float64)
    att = np.asarray(att, dtype=np.float64)
    lt, at, yaw_u = lpos[:, 0], att[:, 0], np.unwrap(att[:, 3])
    out = []
    for (t_s, rngs, a0, da, st) in scans:
        if t_s < max(lt[0], at[0]) or t_s > min(lt[-1], at[-1]):
            continue
        x = float(np.interp(t_s, lt, lpos[:, 1]))
        y = float(np.interp(t_s, lt, lpos[:, 2]))
        vx = float(np.interp(t_s, lt, lpos[:, 3]))
        vy = float(np.interp(t_s, lt, lpos[:, 4]))
        hagl = float(np.interp(t_s, lt, lpos[:, 5]))
        if hagl < min_hagl:
            continue
        roll = float(np.interp(t_s, at, att[:, 1]))
        pitch = float(np.interp(t_s, at, att[:, 2]))
        yaw = float(sl._wrap_scalar(np.interp(t_s, at, yaw_u)))
        L, beam_a = sl.level_scan(rngs, a0, da, roll, -pitch, (0.0, 0.0, 0.23), rmin=rmin, rmax=rmax, height=hagl)
        y0 = float(np.interp(max(at[0], t_s - 0.08), at, yaw_u))
        y1 = float(np.interp(min(at[-1], t_s + 0.08), at, yaw_u))
        wz = (y1 - y0) / max(min(at[-1], t_s + 0.08) - max(at[0], t_s - 0.08), 1e-3)
        if 0.03 < st < 0.50 and len(L):
            L = ps.deskew_scan_yaw(L, beam_a, wz, st, yaw_off=0.0, ref_frac=0.5)
        out.append({
            "t": t_s, "L": L, "pose_flu": np.array([x, -y, sl._wrap_scalar(-yaw)], dtype=np.float64),
            "ekf_ned": (x, y, vx, vy, roll, pitch, yaw, hagl, wz), "r_home": math.hypot(x, y),
        })
    return out


F9_114213 = os.path.join(REPO, "data_bench/flight_sessions/20261219_184113/jetson/rec_20261219_114213")
F11_103727 = os.path.join(REPO, "data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_103727")
F11_103835 = os.path.join(REPO, "data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_103835")
F11_104202 = os.path.join(REPO, "data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_104202")
F11_AUTOMAP = os.path.join(REPO, "data_bench/flight_sessions/20261219_202902/jetson/auto_map_20261209_103711.npz")
F10_124008 = os.path.join(REPO, "data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124008")
F10_124210 = os.path.join(REPO, "data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124210")
F10_124500 = os.path.join(REPO, "data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124500")
HALL_MAP = os.path.join(REPO, "data_bench/hall_flight_map_20261205_r11.npz")
LOG85_BAG = os.path.join(REPO, "data_bench/rec_20261204_131232")
LOG86_BAG = os.path.join(REPO, "data_bench/rec_20261205_091851")
ROOM2_NPZ = os.path.join(REPO, "data_bench/sim_lidar/room2.npz")
MAP1_SLAM = os.path.join(REPO, "data_bench/sim_lidar/map1_slam.npz")


class TestRealBagReplays:
    @pytest.mark.skipif(not (os.path.isfile(ROOM2_NPZ) and os.path.isfile(MAP1_SLAM)), reason="sim_lidar data absent")
    def test_room2_sim_zero_regression(self):
        m = sl.GridMap.load(MAP1_SLAM)
        z = np.load(ROOM2_NPZ, allow_pickle=True)
        scans = z["scans"]
        scan_t = z["scan_t"]
        Tt, Xt = sl.poses_of(z["truth"])
        valid_idx = np.nonzero((scan_t >= Tt[0] + 0.5) & (scan_t <= Tt[-1] - 0.5))[0]
        PT = sl.interp_pose(scan_t[valid_idx], Tt, Xt)
        a0, da = float(z["angle_min"]), float(z["angle_inc"])
        air = [k for k in range(len(valid_idx)) if PT[k, 2] >= 0.4]
        assert len(air) >= 50
        sample = air[::max(1, len(air) // 50)][:50]
        sess_r2 = []
        for k in sample:
            p_t = np.array([float(PT[k, 0]), float(PT[k, 1]), float(PT[k, 5])])
            L, _ = sl.level_scan(scans[valid_idx[k]], a0, da, float(PT[k, 3]), float(PT[k, 4]), (0.0, 0.0, 0.23), rmin=0.15)
            sess_r2.append((float(scan_t[valid_idx[k]]), L, p_t))
        T_m_t, _inl, _nag = sl._align_session_to_map(m, sess_r2, min_inl=0.60, min_agree=3)
        assert T_m_t is not None
        wb = sl.ScanWindowBuffer(max_scans=5, dense_thr=36)
        r3_ok = 0
        for (t_s, L, p_t) in sess_r2:
            L_in, meta = wb.push_and_build(t_s, L, p_t)
            assert not meta["used_window"]  # sim scans are dense -> zero regression/overhead
            fx = sl.icp(m, L_in, sl._se2_compose(T_m_t, p_t))
            if fx is not None and fx["rank"] == 3 and fx["inl"] >= 0.70:
                r3_ok += 1
        assert r3_ok >= 45

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(F11_103835) and os.path.isdir(F10_124210)),
                        reason="ROS 2 px4_msgs or Flight #10/#11 bags absent")
    def test_flight11_cross_session_past_6m_and_blackout_bridge(self):
        # 1. Cross-session 3-flight Flight #10 carved pose-graph merged map -> Flight #11 rec_20261209_103835
        #    (Carving removes ~4,700 transient bystander/smear cells: ~8200 uncarved -> ~3509 clean static wall cells)
        m_f10, info10 = sl.merge_sessions_to_map([F10_124008, F10_124210, F10_124500],
                                                 res=0.05, min_hits=2, window_scans=5)
        assert m_f10 is not None and info10["n_merged"] == 3 and 3000 <= info10["occ"] <= 6500
        scans_f11 = _load_real_bag(F11_103835)
        assert len(scans_f11) > 800

        T_al, _inl, _nag = sl._align_session_to_map(
            m_f10, [(s["t"], s["L"], s["pose_flu"]) for s in scans_f11], min_inl=0.50, min_agree=2,
        )
        assert T_al is not None, "failed to align F11_103835 to cross-session F10 merged map"

        def _closed_loop_band_rates(gmap, scans, T0, win, use_m2=False):
            wb = sl.ScanWindowBuffer(max_scans=win, dense_thr=36)
            fuser = sl.Fuser()
            fuser.init(sl._se2_compose(T0, scans[0]["pose_flu"]), scans[0]["pose_flu"], scans[0]["t"])
            lost = 0
            c_2_8, ok_2_8, c_near, ok_near, c_drop16 = 0, 0, 0, 0, 0
            for s in scans:
                L_in, _ = wb.push_and_build(s["t"], s["L"], s["pose_flu"])
                in_2_8 = (2.0 <= s["r_home"] < 8.0)
                in_near = (s["r_home"] < 2.0)
                if in_2_8:
                    c_2_8 += 1
                elif in_near:
                    c_near += 1
                if len(L_in) < 16:
                    if s["r_home"] >= 2.0:
                        c_drop16 += 1
                    lost += 1
                    continue
                fuser.predict(s["t"])
                pr = fuser.apply(s["pose_flu"])
                fx = sl.icp(gmap, L_in, pr, min_pts=16, kernel=("cauchy" if lost >= 3 else "gm"))
                acc_ok = (fx is not None and fx["rank"] == 3 and fx["inl"] >= 0.50 and fx["n"] >= 18)
                if (not acc_ok) and use_m2:
                    if fx is not None and fx["rank"] == 3 and fx["n"] >= 16:
                        pm = sl._scan_polar_metrics(gmap, L_in, fx["pose"])
                        if sl.accept_partial_overlap(fx, polar=pm, min_inl=0.50):
                            acc_ok = True
                    if not acc_ok:
                        mh = sl.icp_multihyp(L_in, gmap, pr, compute_polar=True)
                        if mh is not None and mh["rank"] == 3 and mh["n"] >= 16:
                            pm_m = mh.get("polar")
                            dxy_m = math.hypot(mh["pose"][0] - pr[0], mh["pose"][1] - pr[1])
                            da_m = abs(sl._wrap_scalar(mh["pose"][2] - pr[2]))
                            if (dxy_m <= 1.15 and da_m <= math.radians(18.0)
                                    and sl.accept_partial_overlap(mh, polar=pm_m, min_inl=0.50)
                                    and (pm_m is None or pm_m["pierce"] <= 0.20)):
                                fx = mh
                                acc_ok = True
                if (not acc_ok) and lost >= 3:
                    if ps._scan_overlaps_map_bbox(gmap, L_in, pr, 1.2, 15.0):
                        p_s, _ = sl.search(gmap, L_in, pr, xy=1.2, yaw_deg=15.0)
                        fx_s = sl.icp(gmap, L_in, p_s, min_pts=16, kernel="cauchy")
                        if fx_s is not None and fx_s["rank"] == 3 and fx_s["inl"] >= 0.50 and fx_s["n"] >= 18:
                            fx = fx_s
                            acc_ok = True
                if acc_ok and fx is not None:
                    if in_2_8:
                        ok_2_8 += 1
                    elif in_near:
                        ok_near += 1
                    if fuser.update(s["t"], fx, s["pose_flu"]) == "reset":
                        fuser.init(fx["pose"], s["pose_flu"], s["t"])
                    lost = 0
                else:
                    lost += 1
            return ok_2_8 / max(c_2_8, 1), ok_near / max(c_near, 1), c_drop16

        r28_w1, near_w1, drop_w1 = _closed_loop_band_rates(m_f10, scans_f11, T_al, 1, use_m2=False)
        r28_w5, near_w5, drop_w5 = _closed_loop_band_rates(m_f10, scans_f11, T_al, 5, use_m2=True)
        assert drop_w1 > 200 and drop_w5 == 0, "expected pre-ICP sparse drops eliminated: %d -> %d" % (drop_w1, drop_w5)
        assert r28_w5 > r28_w1 + 0.10 and r28_w5 >= 2.5 * r28_w1, (
            "expected major 2-8 m gain on carved F10: W=1=%.1f%% vs W=5+M2=%.1f%%" % (
                100.0 * r28_w1, 100.0 * r28_w5))
        assert near_w5 >= near_w1 - 0.02, "0-2 m regression: W=1=%.1f%% vs W=5+M2=%.1f%%" % (
            100.0 * near_w1, 100.0 * near_w5)

        # 2. Exact Flight #11 RTH 2 blackout (55 s at 9.1-10.2 m, SW wing, zero prior map, +3.95 m drift)
        seg = scans_f11[380:735]
        blackout_t = seg[12]["t"]
        lo = sl.LocalSubmapOdom(win_scans=5)
        sup = ps.PositionSupervisor(rate_hz=10.0, odom_bridge_max_s=25.0)
        sh = ShadowXY(stale_vio=0.5, stale_lidar=1.2, bridge=2.5, bridge_odom=25.0)
        n_r3, n_tot, n_odom_active, n_25s, errs_o, errs_d = 0, 0, 0, 0, [], []
        for s in seg:
            t = s["t"]
            ek = s["ekf_ned"]
            dt_b = max(0.0, t - blackout_t)
            drift_x = 0.07 * dt_b
            qw, qx, qy, qz = ps.quat_from_rpy_wxyz(ek[4], ek[5], ek[6])
            sup.on_ekf_att(t, (qw, qx, qy, qz))
            sup.on_ekf_lpos(t, ek[0] + drift_x, ek[1], -ek[7], ek[2] + (0.07 if dt_b > 0 else 0.0), ek[3], 0.0,
                            hagl=ek[7], hagl_valid=True, xy_valid=True)
            sh.position(t, t, ek[0] + drift_x, ek[1], 0)
            od_flu = (ek[0] + drift_x, -ek[1], sl._wrap_scalar(-ek[6]))
            if t < blackout_t:
                sup.on_features("msckf", 16, t)
                sup.on_vio_pose(t, (ek[0], ek[1], -ek[7]), (qx, qy, qz, qw), [0.01] * 36, t)
                sup.step(t, vel_aiding_ok=True)
                sh.on_vio(t, t, sup)
                lo.anchor(t, s["pose_flu"], od_flu, L_body=s["L"])
            else:
                R_nb = ps.mat_from_quat(qx, qy, qz, qw)
                vf = R_nb[0][0] * ek[2] + R_nb[1][0] * ek[3]
                vr = R_nb[0][1] * ek[2] + R_nb[1][1] * ek[3]
                sup.filter_belly_vel(t, ([vf, vr, 0.0], [0.0225, 0.0225, 100.0]))
                sh.belly_vel(t, t, vf, vr, ek[6], std_v=0.15)
                res = lo.step(t, s["L"], od_flu)
                n_tot += 1
                if res is not None and res["rank"] == 3:
                    n_r3 += 1
                    p = res["pose"]
                    st_lo = sup.on_lidar_odom(t, float(p[0]), -float(p[1]), sl._wrap_scalar(-float(p[2])),
                                              res["sigma_xy"], res["inl"], res["n"], res["rank"],
                                              res["age_s"], res["dist_m"], now=t)
                    if st_lo == "ok" and sup.lidar_odom_fix is not None:
                        sh.lidar_odom(t, sup.lidar_odom_fix)
                    errs_d.append(abs(drift_x))
                    errs_o.append(math.hypot(float(p[0]) - ek[0], -float(p[1]) - ek[1]))
                out = sup.step(t, vel_aiding_ok=True)
                if dt_b <= 24.5:
                    n_25s += 1
                    if out is not None and out["source"] == "lidar_odom":
                        n_odom_active += 1
        assert n_r3 >= 0.90 * n_tot, "expected >=90%% rank-3 on RTH 2 blackout, got %d/%d" % (n_r3, n_tot)
        assert n_odom_active >= 0.90 * n_25s, "expected >=90%% lidar_odom bridge active, got %d/%d" % (n_odom_active, n_25s)
        assert errs_o[-1] < 0.30 and errs_o[-1] < 0.10 * errs_d[-1], "expected >90%% drift cut: %.3f vs %.3f m" % (
            errs_o[-1], errs_d[-1])

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(LOG85_BAG) and os.path.isfile(HALL_MAP)),
                        reason="ROS 2 px4_msgs or log85/hall_map absent")
    def test_log85_cross_day_no_regression(self):
        gm = sl.GridMap.load(HALL_MAP)
        scans = _load_real_bag(LOG85_BAG)[:400]
        T, _inl, _nag = sl._align_session_to_map(
            gm, [(s["t"], s["L"], s["pose_flu"]) for s in scans], min_inl=0.50, min_agree=2,
        )
        assert T is not None
        wb1 = sl.ScanWindowBuffer(max_scans=1, dense_thr=36)
        wb5 = sl.ScanWindowBuffer(max_scans=5, dense_thr=36)
        ok1 = ok5 = 0
        for s in scans:
            pr = sl._se2_compose(T, s["pose_flu"])
            L1, _ = wb1.push_and_build(s["t"], s["L"], s["pose_flu"])
            L5, _ = wb5.push_and_build(s["t"], s["L"], s["pose_flu"])
            if len(L1) >= 16:
                f1 = sl.icp(gm, L1, pr, min_pts=16, kernel="gm")
                if f1 is not None and f1["rank"] == 3 and f1["inl"] >= 0.50:
                    ok1 += 1
            if len(L5) >= 16:
                f5 = sl.icp(gm, L5, pr, min_pts=16, kernel="gm")
                if f5 is not None and f5["rank"] == 3 and f5["inl"] >= 0.50:
                    ok5 += 1
        assert ok5 >= ok1 - 5, "log85 regression: W=1=%d vs W=5=%d" % (ok1, ok5)

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(LOG86_BAG) and os.path.isfile(HALL_MAP)),
                        reason="ROS 2 px4_msgs or log86/hall_map absent")
    def test_log86_cross_day_no_regression(self):
        gm = sl.GridMap.load(HALL_MAP)
        scans = _load_real_bag(LOG86_BAG)[:400]
        T, _inl, _nag = sl._align_session_to_map(
            gm, [(s["t"], s["L"], s["pose_flu"]) for s in scans], min_inl=0.50, min_agree=2,
        )
        assert T is not None
        wb5 = sl.ScanWindowBuffer(max_scans=5, dense_thr=36)
        ok5 = 0
        for s in scans:
            pr = sl._se2_compose(T, s["pose_flu"])
            L5, _ = wb5.push_and_build(s["t"], s["L"], s["pose_flu"])
            if len(L5) >= 16:
                f5 = sl.icp(gm, L5, pr, min_pts=16, kernel="gm")
                if f5 is not None and f5["rank"] == 3 and f5["inl"] >= 0.50:
                    ok5 += 1
        assert ok5 >= 390, "log86 cross-day regression: got %d/400 rank-3 locks" % ok5


# ---------------------------------------------------------------- 10. Milestone 2 breakthrough tests


def _make_asymmetric_l_room(step=0.05):
    """Asymmetric L-shaped room with interior pillar for unambiguous 3-DOF SE(2) localization."""
    pts = []
    # Outer L-boundary: x in [-4, 6], y in [-3, 5] minus quadrant (x > 1, y > 1)
    for x in np.arange(-4.0, 6.0 + 1e-6, step):
        pts.append((x, -3.0))
    for x in np.arange(-4.0, 1.0 + 1e-6, step):
        pts.append((x, 5.0))
    for x in np.arange(1.0, 6.0 + 1e-6, step):
        pts.append((x, 1.0))
    for y in np.arange(-3.0, 5.0 + 1e-6, step):
        pts.append((-4.0, y))
    for y in np.arange(-3.0, 1.0 + 1e-6, step):
        pts.append((6.0, y))
    for y in np.arange(1.0, 5.0 + 1e-6, step):
        pts.append((1.0, y))
    # Interior asymmetric column at (-1.5, -1.0)
    for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
        pts.append((-1.5 + 0.35 * math.cos(a), -1.0 + 0.35 * math.sin(a)))
    return np.asarray(pts, dtype=np.float64)


class TestMilestone2Breakthrough:
    def test_cpp14_kernel_e_icp_polar_edt_parity_and_speedup(self, monkeypatch):
        walls = _make_asymmetric_l_room(step=0.05)
        pts_build = np.repeat(walls, 2, axis=0)

        # 1. Exact Felzenszwalb-Huttenlocher EDT via C++14 GridMap.build() vs brute-force truth
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        g_cpp = sl.GridMap.build(pts_build, res=0.05, min_hits=2)
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        g_py = sl.GridMap.build(pts_build, res=0.05, min_hits=2)

        assert np.array_equal(g_cpp.occ, g_py.occ)
        oy, ox = np.nonzero(g_cpp.occ)
        # Verify exact Euclidean distance on 60 free-space probe cells
        rng = np.random.default_rng(123)
        fy, fx_i = np.nonzero(~g_cpp.occ)
        pick = rng.choice(len(fy), size=min(60, len(fy)), replace=False)
        for idx in pick:
            iy, ix = int(fy[idx]), int(fx_i[idx])
            d_exact = float(np.sqrt(np.min((ox - ix) ** 2 + (oy - iy) ** 2))) * float(g_cpp.res)
            assert abs(float(g_cpp.dist[iy, ix]) - d_exact) <= 1e-4, (
                "C++14 EDT mismatch at (%d,%d): %.5f vs exact %.5f" % (ix, iy, g_cpp.dist[iy, ix], d_exact))

        # 2. _thick_wall_tables parity between C++14 and Python
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        t_cpp = sl._thick_wall_tables(g_cpp)
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        g_py_tw = sl.GridMap(g_cpp.origin.copy(), g_cpp.res, g_cpp.occ.copy(), g_cpp.dist.copy(),
                             g_cpp.near.copy(), g_cpp.normal.copy(), g_cpp.linear.copy(), g_cpp.cellpt)
        t_py = sl._thick_wall_tables(g_py_tw)
        assert np.allclose(t_cpp[0], t_py[0], atol=1e-4)
        assert np.allclose(t_cpp[1], t_py[1], atol=1e-4)

        # 3. icp() + _scan_polar_metrics() exact schema and <= 1e-4 m parity under SCAN_LOC_NO_GPU_ICP
        pose_true = np.array([0.0, -0.5, 0.25], dtype=np.float64)
        L = _raycast_room(walls, pose_true, n_rays=90, rng=np.random.default_rng(7), noise=0.005)
        prior = pose_true + np.array([0.18, -0.14, math.radians(4.0)])

        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        r_py = sl.icp(g_cpp, L, prior)
        pm_py = sl._scan_polar_metrics(g_cpp, L, r_py["pose"])

        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        r_cpp = sl.icp(g_cpp, L, prior)
        pm_cpp = sl._scan_polar_metrics(g_cpp, L, r_cpp["pose"])

        assert r_py is not None and r_cpp is not None
        for k in ("pose", "cov", "rank", "inl", "rmse", "lam", "lxy", "thr", "u_perp",
                  "iters", "n_d10", "n_d50", "inl_vis", "med_res"):
            assert k in r_py and k in r_cpp, "missing icp() contract key %s" % k
        assert math.hypot(r_cpp["pose"][0] - r_py["pose"][0], r_cpp["pose"][1] - r_py["pose"][1]) <= 1e-4
        assert abs(sl._wrap_scalar(r_cpp["pose"][2] - r_py["pose"][2])) <= 1e-4
        assert r_cpp["n_d10"] == r_py["n_d10"] and r_cpp["n_d50"] == r_py["n_d50"]
        assert abs(r_cpp["inl_vis"] - float(r_cpp["n_d10"]) / max(r_cpp["n_d50"], 1)) <= 1e-12
        assert abs(r_cpp["med_res"] - r_py["med_res"]) <= 1e-4
        for k in pm_py:
            assert abs(float(pm_cpp[k]) - float(pm_py[k])) <= 1e-4, "polar parity diff on %s" % k

        # Verify C++14 ICP is faster than Python fallback over 40 calls
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        t0 = time.perf_counter()
        for _ in range(40):
            sl.icp(g_cpp, L, prior)
        dt_py = time.perf_counter() - t0
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        t0 = time.perf_counter()
        for _ in range(40):
            sl.icp(g_cpp, L, prior)
        dt_cpp = time.perf_counter() - t0
        assert dt_cpp < dt_py, "expected C++14 ICP faster than Python: %.3f ms vs %.3f ms" % (
            dt_cpp * 1e3 / 40.0, dt_py * 1e3 / 40.0)

    def test_accept_partial_overlap_contract_and_adversarial(self):
        # 1. Full overlap passes when rank >= min_rank, med_res <= max_med_res, and polar clean
        res_full = {
            "pose": np.zeros(3), "rank": 3, "inl": 0.62,
            "n_d10": 10, "n_d50": 15, "inl_vis": 0.67, "med_res": 0.04,
        }
        assert sl.accept_partial_overlap(res_full) is True
        assert sl.accept_partial_overlap(res_full, polar={"pierce": 0.08}) is True

        # 2. Valid boundary partial overlap (inl < 0.50, strong visible subset, low pierce)
        res_po = {
            "pose": np.zeros(3), "rank": 3, "inl": 0.34,
            "n_d10": 18, "n_d50": 24, "inl_vis": 0.75, "med_res": 0.045,
        }
        assert sl.accept_partial_overlap(res_po, polar={"pierce": 0.08}) is True
        assert sl.accept_partial_overlap(res_po, polar={"polar_pierce": 0.12}) is True
        assert sl.accept_partial_overlap(res_po, polar=None) is True

        # 3. Wall-piercing false alias MUST be rejected on BOTH partial AND full-overlap branches
        assert sl.accept_partial_overlap(res_po, polar={"pierce": 0.35}) is False
        assert sl.accept_partial_overlap(res_po, polar={"polar_pierce": 0.25}) is False
        assert sl.accept_partial_overlap(res_full, polar={"pierce": 0.35}) is False
        assert sl.accept_partial_overlap(res_full, polar={"polar_pierce": 0.25}) is False

        # 4. Fail-closed on empty polar={}, low rank (rank=1 / missing), and high med_res on BOTH branches
        assert sl.accept_partial_overlap(res_full, polar={}) is False
        assert sl.accept_partial_overlap(res_po, polar={}) is False
        assert sl.accept_partial_overlap(dict(res_full, rank=1), polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(dict(res_po, rank=1), polar={"pierce": 0.0}) is False
        res_no_rank = dict(res_full)
        res_no_rank.pop("rank")
        assert sl.accept_partial_overlap(res_no_rank, polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(dict(res_full, med_res=0.095), polar={"pierce": 0.0}) is False

        # 5. Weak overlap / high residual rejected
        assert sl.accept_partial_overlap(dict(res_po, n_d10=10), polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(dict(res_po, inl_vis=0.55), polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(dict(res_po, med_res=0.095), polar={"pierce": 0.0}) is False

        # 6. NaN / Inf / None / malformed inputs strictly rejected
        assert sl.accept_partial_overlap(None) is False
        assert sl.accept_partial_overlap(dict(res_full, inl=float("nan"))) is False
        assert sl.accept_partial_overlap(dict(res_po, med_res=float("inf")), polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(dict(res_po, inl_vis=float("nan")), polar={"pierce": 0.0}) is False
        assert sl.accept_partial_overlap(res_po, polar={"pierce": float("nan")}) is False
        assert sl.accept_partial_overlap(res_po, polar={"pierce": -0.1}) is False
        assert sl.accept_partial_overlap(dict(res_full, pose=np.array([0.0, float("nan"), 0.0]))) is False
        assert sl.accept_partial_overlap(dict(res_full, pose=[])) is False

    def test_icp_multihyp_prior_drift_recovery_and_fallback_parity(self, monkeypatch):
        walls = _make_asymmetric_l_room(step=0.05)
        g = sl.GridMap.build(np.repeat(walls, 2, axis=0), res=0.05, min_hits=2)
        pose_true = np.array([-0.5, 0.2, 0.35], dtype=np.float64)
        L = _raycast_room(walls, pose_true, n_rays=90, rng=np.random.default_rng(19), noise=0.008)

        # Prior drifted by 0.75 m / +7 deg (breaks standard 0.50 m single-seed ICP)
        prior_drifted = pose_true + np.array([0.55, -0.51, math.radians(7.0)])
        assert math.hypot(prior_drifted[0] - pose_true[0], prior_drifted[1] - pose_true[1]) >= 0.74

        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        t0 = time.perf_counter()
        mh_cpp = sl.icp_multihyp(L, g, prior_drifted)
        dt_ms = (time.perf_counter() - t0) * 1e3

        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        mh_py = sl.icp_multihyp(L, g, prior_drifted)
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")

        assert mh_cpp is not None and mh_py is not None
        for k in ("pose", "cov", "rank", "inl", "rmse", "lam", "lxy", "thr", "u_perp",
                  "iters", "n_d10", "n_d50", "inl_vis", "med_res", "polar", "hyp_idx"):
            assert k in mh_cpp and k in mh_py, "missing icp_multihyp key %s" % k
        assert "pierce" in mh_cpp["polar"] and mh_cpp["polar"]["pierce"] <= 0.10
        assert 0 <= mh_cpp["hyp_idx"] < 7
        err_xy = math.hypot(mh_cpp["pose"][0] - pose_true[0], mh_cpp["pose"][1] - pose_true[1])
        err_yaw = abs(sl._wrap_scalar(mh_cpp["pose"][2] - pose_true[2]))
        assert err_xy < 0.08 and err_yaw < math.radians(2.0), (
            "icp_multihyp failed 0.75m/7deg recovery: dxy=%.3fm dyaw=%.2fdeg" % (err_xy, math.degrees(err_yaw)))
        assert math.hypot(mh_cpp["pose"][0] - mh_py["pose"][0], mh_cpp["pose"][1] - mh_py["pose"][1]) <= 1e-4
        assert dt_ms < 10.0, "C++14 icp_multihyp unexpectedly slow: %.2f ms" % dt_ms

    def test_local_submap_odom_rank2_corridor_and_export_rigid_submap(self):
        # Long straight 2.4 m wide corridor along X (rank == 2 along-track unobservable!)
        xs = np.arange(-2.0, 22.0 + 1e-6, 0.05)
        corridor = np.vstack([
            np.column_stack([xs, np.full_like(xs, -1.2)]),
            np.column_stack([xs, np.full_like(xs, 1.2)]),
        ])
        lo = sl.LocalSubmapOdom(win_scans=3, kf_dist=0.4)
        rng = np.random.default_rng(42)
        p0 = np.array([2.0, 0.0, 0.0], dtype=np.float64)
        L0 = _raycast_room(corridor, p0, n_rays=72, rng=rng, noise=0.005, rmax=8.0)
        lo.anchor(0.0, p0, p0, L_body=L0)
        assert lo.last_pose is not None and np.allclose(lo.last_pose, lo.cur_pose)

        # Fly 5 m down corridor with injected +0.06 m/s cross-track Y drift while X EKF is accurate
        n_r2 = 0
        final_true = None
        for k in range(1, 31):
            t = k * 0.2
            p_true = np.array([2.0 + 0.16 * k, 0.0, 0.0], dtype=np.float64)
            final_true = p_true
            p_odom = np.array([p_true[0], 0.06 * t, 0.0], dtype=np.float64)  # +0.36 m Y drift!
            Lk = _raycast_room(corridor, p_true, n_rays=72, rng=rng, noise=0.005, rmax=8.0)
            res = lo.step(t, Lk, p_odom)
            if res is not None and res["rank"] == 2:
                n_r2 += 1
        assert n_r2 >= 15, "expected rank-2 corridor bridging matches, got %d" % n_r2
        # Cross-track Y drift (0.36 m injected) must be corrected while preserving along-track X
        assert abs(float(lo.last_pose[1]) - float(final_true[1])) < 0.12
        assert abs(float(lo.last_pose[0]) - float(final_true[0])) < 0.35

        # Ghost-wall keyframe poisoning guard: feed a wild rotated scan -> must NOT corrupt keyframe count
        kf_before = len(lo.kfs)
        L_bogus = np.column_stack([np.linspace(0.5, 4.0, 40), np.full(40, 0.0)])
        lo.step(6.2, L_bogus, np.array([final_true[0] + 0.2, 0.36, 0.0]))
        assert len(lo.kfs) == kf_before

        # export_rigid_submap() contract: shape (M, 2), float64, M <= max_pts, transformed into body FLU
        sub = lo.export_rigid_submap(max_pts=180, voxel_m=0.06)
        assert isinstance(sub, np.ndarray) and sub.dtype == np.float64 and sub.ndim == 2 and sub.shape[1] == 2
        assert 20 <= len(sub) <= 180
        # In body frame at y ~= 0, yaw ~= 0, corridor walls must sit near |y| ~= 1.2 m
        assert float(np.median(np.abs(sub[:, 1]))) == pytest.approx(1.2, abs=0.15)

    def test_relocalize_submap_to_global_verified_and_adversarial(self):
        walls = _make_asymmetric_l_room(step=0.05)
        g = sl.GridMap.build(np.repeat(walls, 2, axis=0), res=0.05, min_hits=2)
        rng = np.random.default_rng(77)

        # Build rigid local submap via LocalSubmapOdom across 6 poses inside the L-room
        lo = sl.LocalSubmapOdom(win_scans=3, kf_dist=0.35)
        traj = [
            (-1.0, 0.5, 0.1), (-0.5, 0.3, 0.15), (0.0, 0.0, 0.2),
            (0.6, -0.3, 0.1), (1.2, -0.6, 0.0), (1.8, -0.8, -0.1),
        ]
        L0 = _raycast_room(walls, traj[0], n_rays=80, rng=rng, noise=0.008)
        lo.anchor(0.0, traj[0], traj[0], L_body=L0)
        for k, pt in enumerate(traj[1:], start=1):
            Lk = _raycast_room(walls, pt, n_rays=80, rng=rng, noise=0.008)
            lo.step(k * 0.4, Lk, pt)
        sub_pts = lo.export_rigid_submap(max_pts=300, voxel_m=0.06)
        assert len(sub_pts) >= 80
        true_end = np.asarray(lo.last_pose, dtype=np.float64)

        # Perturb global prior by (1.5 m, -0.9 m, +20 deg) within (xy_win=2.4 m, yaw_win_deg=30 deg)
        prior_bad = true_end + np.array([1.5, -0.9, math.radians(20.0)])
        rel = sl.relocalize_submap_to_global(sub_pts, g, prior_bad, xy_win=2.4, yaw_win_deg=30.0)
        assert rel is not None, "relocalize_submap_to_global failed to recover rigid submap"
        assert rel["rank"] == 3
        assert rel["polar"]["pierce"] <= 0.18
        assert math.hypot(rel["pose"][0] - true_end[0], rel["pose"][1] - true_end[1]) < 0.12
        assert abs(sl._wrap_scalar(rel["pose"][2] - true_end[2])) < math.radians(3.0)

        # Adversarial 1: tiny 8-pt scan must return None
        assert sl.relocalize_submap_to_global(sub_pts[:8], g, prior_bad) is None
        # Adversarial 2: pure rank-2 corridor map must NOT produce a global rank-3 relock
        xs = np.arange(-5.0, 15.0 + 1e-6, 0.05)
        g_corr = sl.GridMap.build(np.repeat(np.vstack([
            np.column_stack([xs, np.full_like(xs, -1.2)]),
            np.column_stack([xs, np.full_like(xs, 1.2)]),
        ]), 2, axis=0), res=0.05, min_hits=2)
        L_corr = _raycast_room(sl._grid_occ_pts(g_corr), (4.0, 0.0, 0.0), n_rays=72, rmax=8.0)
        assert sl.relocalize_submap_to_global(L_corr, g_corr, (4.5, 0.1, 0.05)) is None

    def test_lidar_loc_match_scan_to_map_pipeline(self):
        import lidar_loc as ll

        walls = _make_asymmetric_l_room(step=0.05)
        g = sl.GridMap.build(np.repeat(walls, 2, axis=0), res=0.05, min_hits=2)
        pose_true = np.array([-0.5, 0.2, 0.35], dtype=np.float64)
        L = _raycast_room(walls, pose_true, n_rays=90, rng=np.random.default_rng(5), noise=0.008)

        # 1. Standard ICP
        fx, ok, meth = ll.match_scan_to_map(g, L, L, pose_true + np.array([0.1, -0.1, 0.03]),
                                            pose_true, 1.0)
        assert ok and fx is not None and meth == "icp"

        # 2. Prior-drift recovery via icp_multihyp (0.70 m / 6 deg)
        pr_drift = pose_true + np.array([0.52, -0.47, math.radians(6.0)])
        fx_m, ok_m, meth_m = ll.match_scan_to_map(g, L, L, pr_drift, pose_true, 2.0,
                                                  use_multihyp=True, use_partial_overlap=True)
        assert ok_m and fx_m is not None and meth_m in ("icp", "multihyp", "partial")
        assert math.hypot(fx_m["pose"][0] - pose_true[0], fx_m["pose"][1] - pose_true[1]) < 0.08

        # 3. Partial-overlap acceptance: add 65% unmapped exterior points -> inl < 0.50, inl_vis >= 0.70
        unmapped = np.column_stack([np.linspace(6.5, 11.0, len(L) * 2), np.full(len(L) * 2, 0.0)])
        L_part = np.vstack([L, unmapped])
        fx_p, ok_p, meth_p = ll.match_scan_to_map(g, L_part, L_part, pose_true + np.array([0.05, -0.05, 0.01]),
                                                  pose_true, 3.0, use_partial_overlap=True)
        assert ok_p and fx_p is not None and fx_p["inl"] < 0.50 and meth_p == "partial"

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(F9_114213) and os.path.isdir(F10_124008)
                             and os.path.isdir(F11_103727) and os.path.isdir(F11_103835)),
                        reason="ROS 2 px4_msgs or Flight #9/#10/#11 bags absent")
    def test_carved_multi_session_f9_f10_merge_and_past_6m_breakthrough(self):
        # 1. Carved F9 + F10 merge: verify clean alignment (zero -134 deg false alias) and zero corridor ghosts
        g_m, info = sl.merge_sessions_to_map(
            [F9_114213, F10_124008, F10_124210, F10_124500],
            res=0.05, min_hits=2, window_scans=5, carve=True,
        )
        assert g_m is not None and info["n_merged"] == 4 and info["occ"] >= 4500
        for sr in info["sessions"]:
            assert abs(math.degrees(sr["T_align"][2])) <= 20.0, (
                "bogus yaw alignment on %s: %.1f deg" % (sr["label"], math.degrees(sr["T_align"][2])))

        # Zero occupied ghost cells inside the drone's 0.35 m swept flight corridor
        poses_g = g_m.extra["poses"][:, 1:3]
        occ_w = sl._grid_occ_pts(g_m, dtype=np.float64)
        d_corr = np.sqrt(
            ((occ_w[:, None, 0] - poses_g[None, ::4, 0]) ** 2
             + (occ_w[:, None, 1] - poses_g[None, ::4, 1]) ** 2).min(axis=1)
        )
        assert int((d_corr < 0.35).sum()) == 0, "carved map retained %d flight-corridor ghosts" % int((d_corr < 0.35).sum())

        # Home scan F11_103727[10] polar_pierce at standard 7.5 m home automap range must be <= 0.05 (0.000)
        sc27 = _load_real_bag(F11_103727)
        T27, _i27, _n27 = sl._align_session_to_map(
            g_m, [(s["t"], s["L"], s["pose_flu"]) for s in sc27], min_inl=0.50, min_agree=2,
        )
        assert T27 is not None
        p10 = sl._se2_compose(T27, sc27[10]["pose_flu"])
        fx10 = sl.icp(g_m, sc27[10]["L"], p10)
        assert fx10 is not None and fx10["rank"] == 3
        L75 = sc27[10]["L"][np.hypot(sc27[10]["L"][:, 0], sc27[10]["L"][:, 1]) <= 7.5]
        pm75 = sl._scan_polar_metrics(g_m, L75, fx10["pose"])
        assert pm75["polar_pierce"] <= 0.05, "expected carved home polar_pierce <= 0.05, got %.4f" % pm75["polar_pierce"]

        # 2. Reverse order F10 + F9: F9 must STILL align cleanly (ZERO bogus -134 deg alias!)
        g_rev, info_rev = sl.merge_sessions_to_map(
            [F10_124008, F10_124210, F10_124500, F9_114213],
            res=0.05, min_hits=2, window_scans=5, carve=True,
        )
        assert g_rev is not None and info_rev["n_merged"] == 4
        f9_rep = info_rev["sessions"][-1]
        assert abs(math.degrees(f9_rep["T_align"][2])) <= 15.0, (
            "reverse-order F9 bogus alignment: %.1f deg" % math.degrees(f9_rep["T_align"][2]))

        # 3. Flight #11 rec_20261209_103835 closed-loop past-6 m breakthrough on carved F9+F10
        sc35 = _load_real_bag(F11_103835)
        T35, _i35, _n35 = sl._align_session_to_map(
            g_m, [(s["t"], s["L"], s["pose_flu"]) for s in sc35], min_inl=0.50, min_agree=2,
        )
        assert T35 is not None
        wb = sl.ScanWindowBuffer(max_scans=5, dense_thr=36)
        fuser = sl.Fuser()
        fuser.init(sl._se2_compose(T35, sc35[0]["pose_flu"]), sc35[0]["pose_flu"], sc35[0]["t"])
        lo = sl.LocalSubmapOdom(win_scans=5)
        lost = 0
        c02 = ok02 = c68 = ok68 = c813 = ok813 = 0
        for s in sc35:
            r = s["r_home"]
            if r < 2.0:
                c02 += 1
            elif 6.0 <= r < 8.0:
                c68 += 1
            elif r >= 8.0:
                c813 += 1
            L_in, _ = wb.push_and_build(s["t"], s["L"], s["pose_flu"])
            if len(L_in) < 16:
                if lo.cur_pose is not None:
                    lo.step(s["t"], s["L"], s["pose_flu"])
                lost += 1
                continue
            fuser.predict(s["t"])
            pr = fuser.apply(s["pose_flu"])
            fx = sl.icp(g_m, L_in, pr, min_pts=16, kernel=("cauchy" if lost >= 3 else "gm"))
            acc_ok = False
            if fx is not None and fx["rank"] >= 2 and fx["n"] >= 16:
                if fx["inl"] >= 0.50:
                    acc_ok = True
                else:
                    pm = sl._scan_polar_metrics(g_m, L_in, fx["pose"])
                    if sl.accept_partial_overlap(fx, polar=pm, min_inl=0.50):
                        acc_ok = True
            if not acc_ok:
                mh = sl.icp_multihyp(L_in, g_m, pr, compute_polar=True)
                if mh is not None and mh["rank"] >= 2 and mh["n"] >= 16:
                    pm_m = mh.get("polar")
                    dxy_m = math.hypot(mh["pose"][0] - pr[0], mh["pose"][1] - pr[1])
                    da_m = abs(sl._wrap_scalar(mh["pose"][2] - pr[2]))
                    if (dxy_m <= 1.15 and da_m <= math.radians(18.0)
                            and sl.accept_partial_overlap(mh, polar=pm_m, min_inl=0.50)
                            and (pm_m is None or pm_m["pierce"] <= 0.20)):
                        fx = mh
                        acc_ok = True
            if (not acc_ok) and lost >= 3 and ps._scan_overlaps_map_bbox(g_m, L_in, pr, 1.2, 15.0):
                p_s, _ = sl.search(g_m, L_in, pr, xy=1.2, yaw_deg=15.0)
                fx_s = sl.icp(g_m, L_in, p_s, min_pts=16, kernel="cauchy")
                if fx_s is not None and fx_s["rank"] == 3 and fx_s["n"] >= 16:
                    pm_s = sl._scan_polar_metrics(g_m, L_in, fx_s["pose"])
                    if sl.accept_partial_overlap(fx_s, polar=pm_s, min_inl=0.50) and (
                            pm_s["polar_nb"] < 8 or pm_s["polar_pierce"] <= 0.20):
                        fx = fx_s
                        acc_ok = True
            if (not acc_ok) and lo.cur_pose is not None:
                lo.step(s["t"], s["L"], s["pose_flu"])
                if lost >= 6 and lost % 6 == 0 and len(lo.kfs) >= 4:
                    sp = lo.export_rigid_submap()
                    if len(sp) >= 32:
                        rel = sl.relocalize_submap_to_global(sp, g_m, pr, xy_win=2.4, yaw_win_deg=30.0)
                        if rel is not None:
                            pm_l = sl._scan_polar_metrics(g_m, L_in, rel["pose"])
                            if pm_l["polar_nb"] < 8 or pm_l["polar_pierce"] <= 0.25:
                                fx = rel
                                acc_ok = True
            if acc_ok and fx is not None and fx["rank"] == 3:
                if r < 2.0:
                    ok02 += 1
                elif 6.0 <= r < 8.0:
                    ok68 += 1
                elif r >= 8.0:
                    ok813 += 1
                if fuser.update(s["t"], fx, s["pose_flu"]) == "reset":
                    fuser.init(fx["pose"], s["pose_flu"], s["t"])
                lo.anchor(s["t"], fx["pose"], s["pose_flu"], L_body=s["L"])
                lost = 0
            else:
                lost += 1
        assert ok02 / max(c02, 1) >= 0.75, "0-2 m lock rate too low: %d/%d" % (ok02, c02)
        assert ok68 / max(c68, 1) >= 0.25, "6-8 m breakthrough too low: %d/%d" % (ok68, c68)
        assert ok813 / max(c813, 1) >= 0.10, "8-13 m breakthrough too low: %d/%d" % (ok813, c813)


# ---------------------------------------------------------------- 11. Milestone 2 Gate-2 hardening regressions


class TestMilestone2Gate2Hardening:
    def test_accel_pure_numpy_edt_with_scipy_and_cv2_blocked(self):
        """Zero scipy imports in real/jetson/gpu/accel.py and exact 4-sweep 8SED EDT with scipy+cv2 blocked."""
        import subprocess

        accel_path = os.path.join(REPO, "real", "jetson", "gpu", "accel.py")
        with open(accel_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=accel_path, feature_version=(3, 6))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "scipy", "accel.py imports scipy at line %d" % node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "scipy", "accel.py imports scipy at line %d" % node.lineno

        probe = """
import os, sys
import numpy as np

class _BlockScipyCv2:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in ("scipy", "cv2"):
            raise ImportError("blocked: " + fullname)
        return None

sys.meta_path.insert(0, _BlockScipyCv2())
sys.path.insert(0, %r)
from gpu import accel

assert accel.cv2 is None
occ = np.zeros((64, 72), dtype=bool)
occ[8, 8:60] = True
occ[8:52, 8] = True
occ[52, 8:36] = True
occ[28:52, 36] = True
occ[28, 36:60] = True
occ[8:29, 60] = True
occ[18:21, 22:25] = True

d_np, near_np, norm_np, lin_np = accel.gridmap_edt_normals(occ, 0.05, backend="cpu")
d_cpp, near_cpp, norm_cpp, lin_cpp = accel.gridmap_edt_normals(occ, 0.05, backend="cpp")
oy, ox = np.nonzero(occ)
yy, xx = np.mgrid[0:64, 0:72]
d_bf = (np.sqrt(((yy[..., None] - oy[None, None, :]) ** 2 + (xx[..., None] - ox[None, None, :]) ** 2).min(axis=2)) * 0.05).astype(np.float32)

assert float(np.max(np.abs(d_np - d_bf))) <= 1e-6
assert float(np.max(np.abs(d_np - d_cpp))) <= 1e-6
assert np.array_equal(lin_np, lin_cpp)
assert near_np.shape == (2, 64, 72) and norm_np.shape == (64, 72, 2)
""" % os.path.join(REPO, "real", "jetson")
        p = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        assert p.returncode == 0, "pure-NumPy EDT probe failed:\n%s\n%s" % (p.stdout, p.stderr)

    def test_gapped_wall_masked_inf_polar_parity_and_attack_1e_1g_blocked(self, monkeypatch):
        """Masked-inf r_map_max3 has 0.0 diff C++ vs Python; relocalize blocks Attack 1e and 1g aliases."""
        # Attack 1e: room [-4, 4] x [-3, 3] with a gapped partition wall at x = 1.5 m
        room_outer = _make_rect_walls(-4.0, 4.0, -3.0, 3.0, step=0.05)
        part_pts = np.array(
            [(1.5, y) for y in np.arange(-2.8, 2.81, 0.05) if ((y + 3.0) % 0.45) < 0.20],
            dtype=np.float64,
        )
        g_1e = sl.GridMap.build(np.repeat(np.vstack([room_outer, part_pts]), 2, axis=0), res=0.05, min_hits=2)
        L_1e = _raycast_room(room_outer, (0.0, 0.0, 0.0), n_rays=144, noise=0.0)

        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        pm_cpp = sl._scan_polar_metrics(g_1e, L_1e, (0.0, 0.0, 0.0))
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
        pm_py = sl._scan_polar_metrics(g_1e, L_1e, (0.0, 0.0, 0.0))
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")

        for k in pm_py:
            assert float(pm_cpp[k]) == pytest.approx(float(pm_py[k]), abs=1e-12), "C++/Py polar mismatch on %s" % k
        assert pm_cpp["polar_pierce"] > 0.05, "masked-inf r_map_max3 failed to detect gapped partition pierce"
        assert sl._scan_polar_pierce_strict(g_1e, L_1e, (0.0, 0.0, 0.0)) > 0.20
        assert sl.relocalize_submap_to_global(L_1e, g_1e, (0.0, 0.0, 0.0), xy_win=1.5, yaw_win_deg=15.0) is None

        # Attack 1g: 3-wall room alias (shared N/S/W walls, 4th east wall displaced to x=+7 vs mapped x=+3)
        g_1g = sl.GridMap.build(np.repeat(_make_rect_walls(-3.0, 3.0, -2.5, 2.5, step=0.05), 2, axis=0),
                                res=0.05, min_hits=2)
        room_long = _make_rect_walls(-3.0, 7.0, -2.5, 2.5, step=0.05)
        for xp in (-2.0, -1.5, -1.0, 0.0):
            L_1g = _raycast_room(room_long, (xp, 0.0, 0.0), n_rays=144, noise=0.0)
            assert sl.relocalize_submap_to_global(L_1g, g_1g, (xp, 0.0, 0.0), xy_win=2.0, yaw_win_deg=20.0) is None

        # Attack 1g-doorway: 180-deg yaw alias piercing solid west wall through east doorway
        door_map = _make_rect_walls(-3.0, 3.0, -2.5, 2.5, step=0.05)
        door_map = door_map[~((door_map[:, 0] > 2.95) & (np.abs(door_map[:, 1]) < 1.2))]
        ext_wing = _make_rect_walls(3.0, 8.0, -2.5, 2.5, step=0.05)
        ext_wing = ext_wing[~((ext_wing[:, 0] < 3.05) & (np.abs(ext_wing[:, 1]) < 1.2))]
        g_door = sl.GridMap.build(np.repeat(door_map, 2, axis=0), res=0.05, min_hits=2)
        L_door = _raycast_room(np.vstack([door_map, ext_wing]), (0.0, 0.0, 0.0), n_rays=144, noise=0.0)
        assert sl.relocalize_submap_to_global(L_door, g_door, (0.0, 0.0, math.pi), xy_win=1.5, yaw_win_deg=25.0) is None
        # True orientation still relocalizes cleanly!
        rel_ok = sl.relocalize_submap_to_global(L_door, g_door, (0.3, -0.2, 0.15), xy_win=1.5, yaw_win_deg=25.0)
        assert rel_ok is not None and math.hypot(rel_ok["pose"][0], rel_ok["pose"][1]) < 0.10

    def test_local_submap_odom_monotonic_sigma_pinned_anchors_and_sweeping_clutter(self):
        """B2+B4: strictly monotonic sigma_xy across rk=0->3 transitions, pinned anchor survival, and 60-frame sweeping clutter."""
        walls = _make_rect_walls(-3.0, 3.0, -3.0, 3.0, step=0.05)
        lo = sl.LocalSubmapOdom(win_scans=1, max_kf=10)
        for k in range(6):
            L0 = _raycast_room(walls, (0.0, 0.0, 0.0), n_rays=90, noise=0.0)
            lo.anchor(k * 0.2, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), L_body=L0, epoch=0)
        pinned_ts = {kf[0] for kf in lo.kfs if kf[3]}
        assert len(pinned_ts) == 6

        # First clean step builds grid
        r0 = lo.step(1.2, _raycast_room(walls, (0.0, 0.0, 0.0), n_rays=90, noise=0.0), (0.0, 0.0, 0.0), epoch=0)
        assert r0 is not None and r0["rank"] == 3
        occ0 = int(lo.grid.occ.sum())
        kf0 = len(lo.kfs)
        sig_prev = r0["sigma_xy"]

        # 1. Force rk=0 (empty scan) -> rk=3 (clean scan) transitions: sigma_xy must NEVER drop!
        t_cur = 1.2
        for _ in range(5):
            t_cur += 0.2
            r_miss = lo.step(t_cur, np.zeros((0, 2)), (0.0, 0.0, 0.0), epoch=0)
            assert r_miss["rank"] == 0 and r_miss["sigma_xy"] >= sig_prev - 1e-12
            sig_prev = r_miss["sigma_xy"]
        for _ in range(5):
            t_cur += 0.2
            r_hit = lo.step(t_cur, _raycast_room(walls, (0.0, 0.0, 0.0), n_rays=90, noise=0.0), (0.0, 0.0, 0.0), epoch=0)
            assert r_hit["rank"] == 3 and r_hit["sigma_xy"] >= sig_prev - 1e-12
            sig_prev = r_hit["sigma_xy"]

        # 2. 60 frames of sweeping interior bystander clutter during hover: 0 new KFs, 0 occ poisoning, 0 anchor evictions
        for k in range(60):
            t_cur += 0.2
            xc = 1.0 + 1.0 * (0.5 + 0.5 * math.sin(k * 0.2))
            clutter = np.column_stack([np.full(22, xc), np.linspace(-1.2, 1.2, 22)])
            L_mix = _raycast_room(np.vstack([walls, clutter]), (0.0, 0.0, 0.0), n_rays=90, noise=0.0)
            res = lo.step(t_cur, L_mix, (0.01 * k, 0.0, 0.0), epoch=0)
            assert res["sigma_xy"] >= sig_prev - 1e-12
            sig_prev = res["sigma_xy"]
        assert len(lo.kfs) == kf0
        assert int(lo.grid.occ.sum()) == occ0
        assert pinned_ts.issubset({kf[0] for kf in lo.kfs})

        # 3. 60 frames of oscillating +-0.40 m travel (> kf_dist) with small max_kf=10: ALL pinned anchors survive!
        for k in range(60):
            t_cur += 0.2
            xp = 0.40 * math.sin(k * 0.35)
            xc = 1.2 + 0.6 * math.cos(k * 0.25)
            clutter = np.column_stack([np.full(22, xc), np.linspace(-1.0, 1.0, 22)])
            L_mix = _raycast_room(np.vstack([walls, clutter]), (xp, 0.0, 0.0), n_rays=90, noise=0.0)
            res = lo.step(t_cur, L_mix, (xp, 0.0, 0.0), epoch=0)
            assert res["sigma_xy"] >= sig_prev - 1e-12
            sig_prev = res["sigma_xy"]
        assert pinned_ts.issubset({kf[0] for kf in lo.kfs}), "pinned anchors were evicted under sweeping clutter"

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(F11_103835)),
                        reason="ROS 2 px4_msgs or Flight #11 bag absent")
    def test_local_submap_odom_flight11_rth2_full_55s_monotonic_and_no_collapse(self):
        """Real Flight #11 RTH 2 55 s blackout: >= 90% r2/r3 tracking, <= 0.25 m drift, 0 sigma drops, no occ collapse."""
        scans_f11 = _load_real_bag(F11_103835)
        seg = scans_f11[380:735]
        blackout_t = seg[12]["t"]
        lo = sl.LocalSubmapOdom(win_scans=5)
        n_tot = n_r23 = sig_drops = 0
        prev_sig = 0.0
        prev_occ = 0
        occ_collapses = 0
        errs = []
        for s in seg:
            t = s["t"]
            ek = s["ekf_ned"]
            dt_b = max(0.0, t - blackout_t)
            drift_x = 0.07 * dt_b
            od_flu = (ek[0] + drift_x, -ek[1], sl._wrap_scalar(-ek[6]))
            if t < blackout_t:
                lo.anchor(t, s["pose_flu"], od_flu, L_body=s["L"])
            else:
                res = lo.step(t, s["L"], od_flu)
                n_tot += 1
                assert res is not None
                if res["sigma_xy"] < prev_sig - 1e-12:
                    sig_drops += 1
                prev_sig = res["sigma_xy"]
                if lo.grid is not None:
                    cur_occ = int(lo.grid.occ.sum())
                    if prev_occ > 0 and cur_occ < int(0.60 * prev_occ):
                        occ_collapses += 1
                    prev_occ = cur_occ
                if res["rank"] in (2, 3):
                    n_r23 += 1
                    p = res["pose"]
                    errs.append(math.hypot(float(p[0]) - ek[0], -float(p[1]) - ek[1]))
        assert sig_drops == 0, "LocalSubmapOdom sigma_xy dropped %d times" % sig_drops
        assert n_r23 >= 0.90 * n_tot, "expected >= 90%% rank-2/3 tracking, got %d/%d" % (n_r23, n_tot)
        assert errs[-1] <= 0.25, "expected final drift <= 0.25 m, got %.3f m" % errs[-1]
        assert occ_collapses == 0 and prev_occ >= 150, (
            "submap grid collapsed during sparse rebuild: collapses=%d final_occ=%d" % (occ_collapses, prev_occ))

    def test_merge_sessions_seed_gridmap_preserved_and_backend_switch_no_recursion(self, monkeypatch):
        """MF-8 & NTH-8: seed GridMap walls survive carving; mid-process DRONE_GPU_BACKEND=numpy has zero recursion."""
        # 1. Seed GridMap has a partition wall at x = 1.5 m that newer session rays shoot straight through;
        #    merge_sessions_to_map(..., carve=True) must preserve seed GridMap walls (protected from miss-carving)!
        room_outer = _make_rect_walls(-4.0, 4.0, -3.0, 3.0, step=0.05)
        seed_wall = np.column_stack([np.full(40, 1.5), np.linspace(-1.5, 1.5, 40)])
        g_seed = sl.GridMap.build(np.repeat(np.vstack([room_outer, seed_wall]), 2, axis=0), res=0.05, min_hits=2)

        # Second scan session operates on room_outer only (rays pass across x=1.5 m > 20 times!)
        sess_scans = []
        for k in range(25):
            p = np.array([-2.0 + 0.05 * math.sin(k * 0.3), -0.8 + 0.06 * k, 0.05 * math.cos(k * 0.2)])
            L = _raycast_room(room_outer, p, n_rays=90, noise=0.0)
            sess_scans.append((float(k) * 0.2, L, p))

        g_merged, summary = sl.merge_sessions_to_map(
            [g_seed, {"label": "s2", "scans": sess_scans}],
            res=0.05, min_hits=2, window_scans=1, close_loop=False, carve=True,
        )
        assert summary["n_merged"] == 2
        occ_pts = sl._grid_occ_pts(g_merged, dtype=np.float64)
        # Seed partition wall cells near x = 1.5, |y| <= 1.4 MUST survive miss carving!
        kept_seed = int(((np.abs(occ_pts[:, 0] - 1.5) <= 0.10) & (np.abs(occ_pts[:, 1]) <= 1.4)).sum())
        assert kept_seed >= 25, "seed GridMap partition wall was carved away (only %d cells left)" % kept_seed

        # 2. Mid-process DRONE_GPU_BACKEND=numpy switch must NOT trigger infinite recursion
        L_test = _raycast_room(room_outer, (0.0, 0.0, 0.0), n_rays=72, noise=0.0)
        monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
        monkeypatch.setenv("DRONE_GPU_BACKEND", "cpp")
        r_cpp = sl.icp(g_seed, L_test, (0.1, -0.1, 0.05))
        assert r_cpp is not None and r_cpp["rank"] == 3

        monkeypatch.setenv("DRONE_GPU_BACKEND", "numpy")
        assert sl._get_gpu_icp_accel() is None
        r_np = sl.icp(g_seed, L_test, (0.1, -0.1, 0.05))
        pm_np = sl._scan_polar_metrics(g_seed, L_test, r_np["pose"])
        assert r_np is not None and r_np["rank"] == 3
        assert math.hypot(r_np["pose"][0] - r_cpp["pose"][0], r_np["pose"][1] - r_cpp["pose"][1]) <= 1e-4
        assert pm_np["polar_nb"] >= 8

    @pytest.mark.skipif(not (_has_rosbag2() and os.path.isdir(F11_103727)),
                        reason="ROS 2 px4_msgs or Flight #11 bag absent")
    def test_extract_bag_session_half_scan_timestamp_alignment(self):
        """MF-8: _extract_bag_session(deskew=True) interpolates poses at mid-scan ts + 0.5 * scan_time."""
        s_deskew = sl._extract_bag_session(F11_103727, mount=(0.0, 0.0, 0.23), rmax=11.5, deskew=True)
        s_raw = sl._extract_bag_session(F11_103727, mount=(0.0, 0.0, 0.23), rmax=11.5, deskew=False)
        assert len(s_deskew) >= 20 and len(s_raw) >= 20
        # Pair each raw scan timestamp with the nearest deskewed timestamp: offset must be ~+0.5 * scan_time (~0.083 s)
        t_desk = np.array([x[0] for x in s_deskew], dtype=np.float64)
        t_raw = np.array([x[0] for x in s_raw], dtype=np.float64)
        dts = []
        for tr in t_raw[:30]:
            j = int(np.argmin(np.abs(t_desk - (tr + 0.083))))
            dt = float(t_desk[j] - tr)
            if 0.01 < dt < 0.25:
                dts.append(dt)
        assert len(dts) >= 15
        med_dt = float(np.median(dts))
        assert 0.06 <= med_dt <= 0.11, "expected mid-scan +0.5*scan_time (~0.083 s) shift, got %.4f s" % med_dt

    def test_lidar_loc_and_cmd_loc_prior_orig_preservation_submap_relock_and_lock_hygiene(self, monkeypatch):
        """MF-3: prior_orig preserved across search(), submap_relock recovers Fuser, anchor() outside lock."""
        import lidar_loc as ll

        walls = _make_asymmetric_l_room(step=0.05)
        g = sl.GridMap.build(np.repeat(walls, 2, axis=0), res=0.05, min_hits=2)
        pose_true = np.array([-0.5, 0.2, 0.35], dtype=np.float64)
        L = _raycast_room(walls, pose_true, n_rays=90, noise=0.0)
        prior_in = pose_true + np.array([0.45, -0.40, math.radians(5.0)])

        # 1. Poison search() to return a wildly bogus pose (+5 m away); match_scan_to_map MUST still
        #    pass original `prior_orig` (NOT the bogus search pose!) into icp_multihyp().
        seen_mh_priors = []
        orig_mh = ll.icp_multihyp

        def _spy_mh(pts, gmap, pose_prior, *args, **kwargs):
            seen_mh_priors.append(np.asarray(pose_prior, dtype=np.float64).copy())
            return orig_mh(pts, gmap, pose_prior, *args, **kwargs)

        monkeypatch.setattr(ll, "search", lambda m, L_, pr, **kw: (np.array([9.0, 9.0, 2.0]), 0.0))
        monkeypatch.setattr(ll, "icp_multihyp", _spy_mh)
        fx, ok, meth = ll.match_scan_to_map(
            g, L, L, prior_in, pose_true, 5.0,
            need_search=True, use_multihyp=True, use_partial_overlap=True,
        )
        assert ok and fx is not None and meth == "multihyp"
        assert len(seen_mh_priors) == 1
        assert np.allclose(seen_mh_priors[0], prior_in, atol=1e-12), "prior_orig was overwritten by search()"
        assert math.hypot(fx["pose"][0] - pose_true[0], fx["pose"][1] - pose_true[1]) < 0.08

        # 2. update_fuser_with_match: a globally verified submap_relock rejected by Mahalanobis gate after
        #    large VIO drift MUST immediately re-init Fuser (status == "init") instead of staying stuck rejected!
        fz = sl.Fuser()
        fz.init(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 1.0)
        st = {"z0": 0.0, "search": True, "fix": 0, "ok": 0, "rej": 0, "lost": 0, "lost_streak": 10, "ms": [], "last": None}
        rel_fix = {
            "pose": np.array([3.5, -2.0, 0.3], dtype=np.float64),
            "cov": np.diag([0.04, 0.04, 0.01]),
            "rank": 3, "inl": 0.85,
        }
        # First confirm standard fz.update() WOULD reject this large 4.0 m jump
        fz_probe = sl.Fuser()
        fz_probe.init(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 1.0)
        assert fz_probe.update(10.0, rel_fix, np.array([0.0, 0.0, 0.0])) == "rejected"

        status, do_anchor = ll.update_fuser_with_match(
            fz, st, rel_fix, True, "submap_relock", np.array([0.0, 0.0, 0.0]), 10.0, has_submap_odom=True,
        )
        assert status == "init" and do_anchor is True
        assert st["search"] is False and st["lost_streak"] == 0 and st["ok"] == 1
        assert np.allclose(fz.apply(np.array([0.0, 0.0, 0.0])), rel_fix["pose"], atol=1e-6)

        # 3. Lock hygiene in lidar_loc.py: submap_odom.anchor() must NOT appear inside any `with lock:` block
        ll_path = os.path.join(REPO, "real", "jetson", "lidar_loc.py")
        with open(ll_path, "r", encoding="utf-8") as fh:
            ll_tree = ast.parse(fh.read(), filename=ll_path, feature_version=(3, 6))
        found_anchor = False
        for node in ast.walk(ll_tree):
            if isinstance(node, ast.With):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "anchor":
                        pytest.fail("lidar_loc.py calls .anchor() inside a `with lock:` block at line %d" % sub.lineno)
            if isinstance(node, ast.Attribute) and node.attr == "anchor":
                found_anchor = True
        assert found_anchor, "lidar_loc.py must call submap_odom.anchor() outside lock"

        # 4. cmd_loc in scan_loc.py also preserves prior_orig before search() and re-inits Fuser on submap_relock
        sl_path = os.path.join(REPO, "real", "loopclose", "scan_loc.py")
        with open(sl_path, "r", encoding="utf-8") as fh:
            sl_src = fh.read()
        cmd_loc_sec = sl_src.split("def cmd_loc(a):", 1)[1].split("def _extract_bag_session(", 1)[0]
        assert "prior_orig =" in cmd_loc_sec
        assert "icp_multihyp(L, m, prior_orig" in cmd_loc_sec
        assert 'if method == "submap_relock" and r in ("rejected", "reset"):' in cmd_loc_sec

    def test_scan_polar_metrics_exact_72_bin_edges_zero_diff(self, monkeypatch):
        """B3 regression: exact 5-deg bin edges (incl. k=56, 100.0 deg) match C++ vs Python to 0.0."""
        room = _make_rect_walls(-3.0, 3.0, -2.5, 2.5, step=0.05)
        gmap = sl.GridMap.build(room, res=0.05, min_hits=1)
        angs = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        # Cast exact 5-deg rays onto the symmetric 6x5 m room boundary (hits land squarely on 72 bin edges)
        pts = []
        for a in angs:
            ca, sa = math.cos(float(a)), math.sin(float(a))
            tx = (3.0 / abs(ca)) if abs(ca) > 1e-12 else 1e9
            ty = (2.5 / abs(sa)) if abs(sa) > 1e-12 else 1e9
            r = min(tx, ty)
            pts.append((r * ca, r * sa))
        L_edge = np.array(pts, dtype=np.float64)
        # Include a wall-piercing ray directly on k=56 (100.0 deg) to catch bin-index drift
        L_edge[56] = (4.5 * math.cos(float(angs[56])), 4.5 * math.sin(float(angs[56])))
        # Also test off-edge angles
        angs_off = angs + 0.00317
        L_off = np.column_stack([2.0 * np.cos(angs_off), 2.0 * np.sin(angs_off)])

        for label, L_in in (("exact_72_edges", L_edge), ("off_edge", L_off)):
            monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "0")
            monkeypatch.setenv("DRONE_GPU_BACKEND", "cpp")
            pm_cpp = sl._scan_polar_metrics(gmap, L_in, (0.0, 0.0, 0.0), n_bins=72)
            monkeypatch.setenv("SCAN_LOC_NO_GPU_ICP", "1")
            pm_py = sl._scan_polar_metrics(gmap, L_in, (0.0, 0.0, 0.0), n_bins=72)
            for k in ("n_L", "n_inl10", "n_inl15", "az_sectors", "polar_nb"):
                assert pm_cpp[k] == pm_py[k], "%s mismatch on %s: cpp=%r py=%r" % (label, k, pm_cpp[k], pm_py[k])
            for k in ("inl10", "inl15", "chamfer_gm", "med_res", "oob_frac",
                      "polar_agree", "polar_pierce", "polar_short", "polar_conflict", "polar_miss_env"):
                assert pm_cpp[k] == pm_py[k], "%s mismatch on %s: cpp=%r py=%r" % (label, k, pm_cpp[k], pm_py[k])

    def test_lidar_odom_bounds_terminal_latch_and_vel_gate_hysteresis(self):
        """B2 regression: bounds expiration latches terminal (no zombie resurrection); 1 marginal vel_gate rides over."""
        sup = ps.PositionSupervisor(rate_hz=10.0, odom_bridge_max_s=45.0, odom_bridge_max_std=1.10)
        # Anchor via healthy VIO from t=1.0..2.5 s
        for k in range(16):
            t = 1.0 + 0.1 * k
            _feed_ekf(sup, t, x=0.0, y=0.0, vx=0.0, vy=0.0)
            sup.on_features("msckf", 14, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t)
            sup.step(t, vel_aiding_ok=True)
        assert sup.active_source == "vio"

        # Transition into lidar_odom bridge after VIO drops
        t = 3.2
        _feed_ekf(sup, t, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.filter_belly_vel(t, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t, 0.0, 0.0, 0.0, 0.45, 0.80, 36, 3, 0.5, 0.1, now=t) == "ok"
        assert sup.step(t, vel_aiding_ok=True)["source"] == "lidar_odom"

        # Single marginal vel_gate glitch (dt=0.16s, dv=0.92 vs thr=0.85 -> 1.08x <= 1.5x): rejected, bridge preserved
        t_j = 3.36
        _feed_ekf(sup, t_j, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.filter_belly_vel(t_j, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_j, 0.1472, 0.0, 0.0, 0.46, 0.80, 36, 3, 0.66, 0.25, now=t_j) == "vel_gate"
        assert sup.lidar_odom_fix is not None
        # Next valid scan passes and clears consecutive vel_gate counter
        t_ok = 3.52
        _feed_ekf(sup, t_ok, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.filter_belly_vel(t_ok, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_ok, 0.01, 0.0, 0.0, 0.47, 0.80, 36, 3, 0.82, 0.25, now=t_ok) == "ok"

        # Two consecutive marginal vel_gate glitches drop the bridge immediately on the 2nd
        for idx, dt_v in enumerate((0.16, 0.32), start=1):
            tv = t_ok + dt_v
            _feed_ekf(sup, tv, x=0.0, y=0.0, vx=0.0, vy=0.0)
            sup.filter_belly_vel(tv, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
            dx_v = 0.1472 if idx == 1 else 0.2944
            assert sup.on_lidar_odom(tv, 0.01 + dx_v, 0.0, 0.0, 0.48, 0.80, 36, 3, 0.82 + dt_v, 0.4, now=tv) == "vel_gate"
        assert sup.lidar_odom_fix is None

        # Re-establish bridge, then trigger bounds expiration via sigma_xy > odom_bridge_max_std
        t_re = 4.0
        _feed_ekf(sup, t_re, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.filter_belly_vel(t_re, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_re, 0.0, 0.0, 0.0, 0.50, 0.80, 36, 3, 1.3, 0.4, now=t_re) == "ok"
        assert sup.on_lidar_odom(4.2, 0.0, 0.0, 0.0, 1.15, 0.80, 36, 3, 1.5, 0.4, now=4.2) == "bounds"
        out_b = sup.step(4.2, vel_aiding_ok=True)
        assert out_b is None or out_b["source"] != "lidar_odom"
        assert sup.active_source != "lidar_odom"

        # Subsequent healthy-looking odom scans (even with lower sigma_xy & reset age) MUST NOT resurrect!
        for k in range(15):
            tz = 4.4 + 0.2 * k
            _feed_ekf(sup, tz, x=0.0, y=0.0, vx=0.0, vy=0.0)
            sup.filter_belly_vel(tz, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
            assert sup.on_lidar_odom(tz, 0.0, 0.0, 0.0, 0.40, 0.90, 40, 3, 0.2 + 0.1 * k, 0.1, now=tz) == "bounds"
            out_z = sup.step(tz, vel_aiding_ok=False)
            assert out_z is None or out_z["source"] != "lidar_odom"
            assert sup.active_source != "lidar_odom"
        assert sup.active_source == "none"

        # After healthy VIO takeover, bridge latch clears for a future blackout
        for k in range(16):
            tv = 8.0 + 0.1 * k
            _feed_ekf(sup, tv, x=0.0, y=0.0, vx=0.0, vy=0.0)
            sup.on_features("msckf", 14, tv)
            sup.on_vio_pose(tv, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, tv)
            sup.step(tv, vel_aiding_ok=True)
        assert sup.active_source == "vio"
        t_new = 9.6
        _feed_ekf(sup, t_new, x=0.0, y=0.0, vx=0.0, vy=0.0)
        assert sup.on_lidar_odom(t_new, 0.0, 0.0, 0.0, 0.42, 0.85, 36, 3, 0.2, 0.05, now=t_new) == "ok"


class TestSearchWideU8Bnb:
    def test_search_wide_u8_bnb_native_and_fallback(self, monkeypatch):
        """Regression for Flight #12 (2026-12-20) 1059.8 ms init_wait BnB stall.

        scan_loc.search() with xy >= 1.2 / yaw_deg >= 15 should route through
        bnb_pyramid_u8 + bnb_u8_search (hitting C++ csm_bnb_search and releasing
        the GIL), and stay accurate when SCAN_LOC_NO_GPU_CSM=1 forces Python fallback.
        """
        walls = _make_rect_walls(-3.0, 5.0, -2.5, 3.5, step=0.05)
        pillar = _make_rect_walls(1.6, 2.3, 1.0, 1.8, step=0.05)
        walls = np.vstack([walls, pillar])
        gmap = sl.GridMap.build(walls, res=0.05, pad=1.0)
        true_pose = np.array([0.8, 0.4, math.radians(15.0)], dtype=np.float64)
        L = _raycast_room(walls, true_pose, n_rays=72, rng=np.random.default_rng(7), noise=0.01)
        prior = true_pose + np.array([-0.9, 0.7, math.radians(-18.0)], dtype=np.float64)

        # Native C++ / auto backend
        monkeypatch.delenv("SCAN_LOC_NO_GPU_CSM", raising=False)
        sl.bnb_pyramid_u8(gmap, sigma=0.20, max_depth=4)
        t0 = time.time()
        p_nat, s_nat = sl.search(gmap, L, prior, xy=2.0, yaw_deg=25.0)
        ms_nat = (time.time() - t0) * 1e3
        assert math.hypot(p_nat[0] - true_pose[0], p_nat[1] - true_pose[1]) < 0.20
        assert abs(ps.wrap_pi(p_nat[2] - true_pose[2])) < math.radians(5.1)
        assert s_nat > 0.0
        assert ms_nat < 250.0, "wide search too slow: %.1f ms" % ms_nat

        # Pure-Python fallback parity
        monkeypatch.setenv("SCAN_LOC_NO_GPU_CSM", "1")
        p_py, s_py = sl.search(gmap, L, prior, xy=2.0, yaw_deg=25.0)
        assert math.hypot(p_py[0] - true_pose[0], p_py[1] - true_pose[1]) < 0.20
        assert abs(ps.wrap_pi(p_py[2] - true_pose[2])) < math.radians(5.1)
        assert abs(s_nat - s_py) < 0.05

    def test_search_wide_flight12_real_map(self, monkeypatch):
        map_path = os.path.join(
            REPO, "data_bench", "flight_sessions", "20261220_161906", "jetson", "auto_map_20261216_101648.npz"
        )
        if not os.path.exists(map_path):
            pytest.skip("Flight #12 map not present")
        gmap = sl.GridMap.load(map_path)
        ys, xs = np.where(gmap.occ)
        wx = gmap.origin[0] + (xs + 0.5) * gmap.res
        wy = gmap.origin[1] + (ys + 0.5) * gmap.res
        d = np.hypot(wx, wy)
        sel = np.where((d > 1.0) & (d < 8.0))[0]
        L = np.column_stack([wx[sel[::max(1, len(sel) // 60)]], wy[sel[::max(1, len(sel) // 60)]]])
        prior = np.array([0.8, -0.5, math.radians(12.0)])
        monkeypatch.delenv("SCAN_LOC_NO_GPU_CSM", raising=False)
        sl.bnb_pyramid_u8(gmap, sigma=0.20, max_depth=4)
        t0 = time.time()
        p, s = sl.search(gmap, L, prior, xy=2.0, yaw_deg=25.0)
        ms = (time.time() - t0) * 1e3
        assert math.hypot(p[0], p[1]) < 0.20
        assert abs(ps.wrap_pi(p[2])) < math.radians(5.0)
        assert s > 0.70
        assert ms < 100.0, "Flight #12 map wide search took %.1f ms" % ms

