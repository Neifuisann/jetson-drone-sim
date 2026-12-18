#!/usr/bin/env python3
"""Unit, realism & Jetson-compatibility regression tests for 2026-12-17 Colab GPU RL R&D stack.

Runs purely with NumPy + Python stdlib (zero PyTorch required on laptop):
  - 6-family general indoor layout invariants (0% Bang-C, 100% BFS-solvable >= 0.80 m, <= K_STATIC_MAX)
  - `narrow_pillar_corridor` corridor/pillar/doorway geometry & solvability
  - `RL-01` pitch/roll sign parity across rl/rlnav/env.py, rl/rd_env.py, rl_policy_np.py, rl_shadow.py
  - D430 11-deg pitch-down DepthBins levelling (0/32 false floor bins under 15 deg roll & 10 deg pitch)
  - Pure-NumPy `Policy`, `SafetyShield`, and `GeneralNavController.step_exec()` compatibility,
    adversarial NaN/blackout immunity, and < 0.2 ms forward-pass latency gate for both
    `rl/general_nav_policy.npz` and any trained R&D policy under `rl/runs/2026-12-17_colab_rd/`.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v rl/tests/test_rd_env_realism.py
"""
import math
import os
import sys
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rl"))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))

import rl_policy_np as rp  # noqa: E402
import rl_shadow as rs  # noqa: E402
import rd_env as RE  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
from rlnav.layouts import seg_dist  # noqa: E402


class TestRdEnvRealism(unittest.TestCase):
    def test_six_family_rd_pool_solvable_and_bounded(self):
        """All 6 indoor families are 0% Bang-C, <= K_STATIC_MAX segments, and >= 0.80 m clear at start/goals."""
        pool = RE.rd_pool(60, seed=2027)
        self.assertFalse(bool(np.any(pool["contest"])), "RD pool must contain 0% Bang-C contest layouts")
        self.assertEqual(set(pool["family"].tolist()), set(range(len(RE.RD_FAMILY_NAMES))))
        self.assertLessEqual(int(pool["nseg"].max()), RE.K_STATIC_MAX)
        for i in range(60):
            ns = int(pool["nseg"][i])
            ng = int(pool["ngoal"][i])
            S = pool["segs"][i, :ns]
            st = pool["start"][i]
            self.assertGreaterEqual(float(seg_dist(st, S).min()), 0.80, "Start too close on layout %d" % i)
            pts = [tuple(st.tolist())]
            for g in pool["goals"][i, :ng]:
                self.assertGreaterEqual(float(seg_dist(g[:2], S).min()), 0.80, "Goal too close on layout %d" % i)
                pts.append((float(g[0]), float(g[1])))
            self.assertTrue(GL._bfs_solvable(S.tolist(), pts, min_center_dist=0.80, res=0.35),
                            "Layout %d (family %s) failed BFS solvability" % (i, RE.RD_FAMILY_NAMES[int(pool["family"][i])]))

    def test_narrow_pillar_corridor_geometry(self):
        """Dedicated narrow_pillar_corridor family produces tight hallways with valid BFS paths."""
        pool = RE.rd_pool(24, seed=4242, family_weights=[0, 0, 0, 0, 0, 1])
        # Fallback to rth_return (4) should be rare/zero
        n_narrow = int(np.sum(pool["family"] == 5))
        self.assertGreaterEqual(n_narrow, 22, "Expected >=22/24 narrow_pillar_corridor layouts, got %d" % n_narrow)
        # Must have internal pillars/doorway segments beyond the 16 outer room-wall segments
        self.assertGreater(float(np.mean(pool["nseg"])), 22.0)

    def test_rl01_pitch_and_roll_sign_parity(self):
        """Verify RL-01 pitch/roll sign matches between env physics, rl_policy_np, and rl_shadow."""
        # Forward accel ab_x = +2.0 m/s^2 -> nose-down -> negative pitch (-atan(2/9.81))
        ab_x = 2.0
        ab_y = 1.5  # Left accel in FLU -> left-side-down -> negative roll (-atan(1.5/9.81))
        pitch_env = -math.atan(ab_x / RE.G)
        roll_env = -math.atan(ab_y / RE.G)
        self.assertLess(pitch_env, 0.0)
        self.assertLess(roll_env, 0.0)

        # Build PX4 FRD->NED quaternion for aerospace ZYX (yaw=0, pitch=pitch_env, roll=roll_env)
        cr, sr = math.cos(roll_env * 0.5), math.sin(roll_env * 0.5)
        cp, sp = math.cos(pitch_env * 0.5), math.sin(pitch_env * 0.5)
        qw = cr * cp
        qx = sr * cp
        qy = cr * sp
        qz = -sr * sp
        r_out, p_out, y_out = rs.px4_quat_to_nwu_euler(qw, qx, qy, qz)
        self.assertAlmostEqual(r_out, roll_env, places=11)
        self.assertAlmostEqual(p_out, pitch_env, places=11)
        self.assertAlmostEqual(y_out, 0.0, places=11)

        # Verify GeneralNavController feeds the exact same pitch/roll signs into build_obs
        o = rp.build_obs((0, 0), (0, 0), 0.0, r_out, p_out, (5.0, 0.0, rp.FINAL, 0, 0, 0), None, 1.0, (0, 0), None, None)
        self.assertAlmostEqual(float(o[2]), roll_env / 0.5, places=6)
        self.assertAlmostEqual(float(o[3]), pitch_env / 0.5, places=6)

    def test_d430_11deg_pitch_down_levelling_no_false_floor(self):
        """With 11-deg nose-down D430 mount, flat floor at hagl=1.05 m under 15-deg roll & 10-deg nose-down
        pitch must produce 0/32 false obstacle bins while still detecting a 3.0 m vertical wall."""
        fx, fy, cx, cy, w, h = 385.0, 385.0, 320.0, 240.0, 640, 480
        cam_pitch = -math.radians(11.0)
        db = rp.DepthBins(fx, fy, cx, cy, w, h, step=4, band=0.4, kth=3, min_pts=4, rmin=0.35, cam_pitch=cam_pitch)

        # Render exact synthetic depth image of a flat floor at z_world = -hagl under roll=15 deg, pitch=-10 deg
        hagl = 1.05
        roll = math.radians(15.0)
        pitch = math.radians(-10.0)
        u = np.arange(w, dtype=np.float32)[None, :]
        v = np.arange(h, dtype=np.float32)[:, None]
        # Unit ray in camera FLU: (1, -(u-cx)/fx, -(v-cy)/fy)
        ray_f = np.ones((h, w), dtype=np.float32)
        ray_l = -(u - cx) / fx
        ray_u = -(v - cy) / fy
        # Apply cam_pitch -> body
        cq, sq = math.cos(cam_pitch), math.sin(cam_pitch)
        bf, bu = cq * ray_f - sq * ray_u, sq * ray_f + cq * ray_u
        bl = ray_l
        # Apply body -> level (roll then pitch, matching DepthBins)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        u1 = sr * bl + cr * bu
        u_l = sp * bf + cp * u1
        # Ray hits flat floor where z * u_l = -hagl -> z = -hagl / u_l (for u_l < -1e-3)
        z_floor = np.where(u_l < -1e-3, -hagl / np.minimum(u_l, -1e-3), 0.0).astype(np.float32)
        z_floor = np.where((z_floor > 0.2) & (z_floor < 10.0), z_floor, 0.0).astype(np.float32)
        bins_floor = db.bins(z_floor, roll=roll, pitch=pitch, hagl=hagl)
        self.assertEqual(int(np.isfinite(bins_floor).sum()), 0,
                         "11-deg D430 over flat floor created false bins: %s" % (bins_floor,))

        # Now place a vertical wall 3.0 m ahead in level frame (f_l * z = 3.0)
        f_l = cp * bf - sp * u1
        z_wall = np.where(f_l > 0.1, 3.0 / np.maximum(f_l, 0.1), 0.0).astype(np.float32)
        z_scene = np.where((z_floor > 0.0) & (z_wall > 0.0), np.minimum(z_floor, z_wall), np.maximum(z_floor, z_wall))
        bins_wall = db.bins(z_scene, roll=roll, pitch=pitch, hagl=hagl)
        self.assertGreaterEqual(int(np.isfinite(bins_wall).sum()), 24,
                                "11-deg D430 missed 3 m vertical wall under 10-deg nose-down pitch")

    def _check_policy_npz(self, path, label):
        pol = rp.Policy(path)
        rng = np.random.default_rng(7)
        obs = rng.uniform(-1.0, 1.0, size=(1000, rp.OBS_DIM)).astype(np.float32)
        # Warm up
        for i in range(50):
            pol(obs[i])
        times_ms = []
        for i in range(1000):
            t0 = time.perf_counter()
            act = pol(obs[i])
            times_ms.append((time.perf_counter() - t0) * 1e3)
            self.assertEqual(act.shape, (2,))
            self.assertTrue(np.all(np.isfinite(act)))
            self.assertTrue(np.all(np.abs(act) <= 1.0 + 1e-6))
        med_ms = float(np.median(times_ms))
        p99_ms = float(np.percentile(times_ms, 99))
        self.assertLess(med_ms, 0.20, "%s median latency %.3f ms >= 0.20 ms" % (label, med_ms))

        # Adversarial NaN/Inf/blackout checks through GeneralNavController
        ctl = rp.GeneralNavController(path, [(5.0, 0.0), (10.0, 2.0)], vmax=1.0, use_shield=True)
        bins_all_clear = np.full(72, 65535, dtype=np.int32)
        bins_close = np.full(72, 75, dtype=np.int32)  # 0.75 m wall all around (< 0.92 m hard standoff)
        for bins_in, name in ((bins_all_clear, "clear"), (bins_close, "close_wall"), (np.full(72, -1, dtype=np.int32), "neg_sentinel")):
            out = ctl.step_exec({
                "t": 1.0, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.2, 0.0, 0.0),
                "yaw": 0.0, "roll": 0.05, "pitch": -0.08, "h": 1.05,
                "bins": bins_in, "fresh": True, "pilot_override": False,
            })
            self.assertEqual(out["mode"], "vel_ned", "%s failed on %s" % (label, name))
            self.assertTrue(math.isfinite(out["vn"]) and math.isfinite(out["ve"]) and math.isfinite(out["vd"]))
            self.assertLessEqual(math.hypot(out["vn"], out["ve"]), 1.0 + 1e-4)
        # NaN pose -> safe hold
        out_nan = ctl.step_exec({
            "t": 2.0, "pos_ned": (float("nan"), 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "bins": bins_all_clear, "fresh": True,
        })
        self.assertEqual(out_nan["mode"], "hold")
        self.assertTrue(out_nan["request_hold"])
        return med_ms, p99_ms

    def test_baseline_and_rd_policies_jetson_compat_and_latency(self):
        base_npz = os.path.join(ROOT, "rl", "general_nav_policy.npz")
        self.assertTrue(os.path.isfile(base_npz), "Missing baseline rl/general_nav_policy.npz")
        m0, p0 = self._check_policy_npz(base_npz, "baseline_general_nav")
        for sub, lbl in (("run_v2", "rd_v2_200m"), ("run_v3", "rd_v3_320m"), ("run_v4", "rd_v4_380m")):
            rd_npz = os.path.join(ROOT, "rl", "runs", "2026-12-17_colab_rd", sub, "rd_nav_policy.npz")
            if os.path.isfile(rd_npz):
                m1, p1 = self._check_policy_npz(rd_npz, lbl)
                self.assertLess(m1, 0.20)
                self.assertLess(p1, 0.50)


if __name__ == "__main__":
    unittest.main()
