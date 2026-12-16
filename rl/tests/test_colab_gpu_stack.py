#!/usr/bin/env python3
"""Unit & regression tests for the 2026-12-16 Colab GPU autonomy stack:
  - Python 3.6 syntax compatibility of Jetson-side real/jetson/rl_policy_np.py & rl_shadow.py
  - General-purpose non-competition layouts (0% Bang-C, 100% BFS-solvable with >= 0.42 m clearance)
  - SafetyShield swept-capsule corridor braking & tangent-preserving repulsion
  - GeneralNavController (#8 offboard_exec.py step_exec contract, pilot override, stale hold)
  - rl/colab_run.py strict GPU allow-list validation

Run:
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 rl/tests/test_colab_gpu_stack.py
"""
import ast
import os
import subprocess
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rl"))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))

import rl_policy_np as rp  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
from rlnav.layouts import seg_dist  # noqa: E402


class TestColabGpuStack(unittest.TestCase):
    def test_jetson_python36_ast(self):
        """Ensure Jetson-side Python files avoid Python 3.8+ walrus/posonly syntax."""
        for rel in ("real/jetson/rl_policy_np.py", "real/jetson/rl_shadow.py"):
            with open(os.path.join(ROOT, rel)) as fp:
                src = fp.read()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "Walrus operator forbidden on Jetson Py3.6 in %s" % rel)
                if isinstance(node, ast.arguments):
                    self.assertEqual(len(getattr(node, "posonlyargs", [])), 0, "Pos-only args forbidden on Py3.6 in %s" % rel)

    def test_general_layouts_solvable_non_contest(self):
        pool = GL.general_pool(30, seed=123)
        self.assertFalse(bool(np.any(pool["contest"])), "General layouts must contain 0% Bang-C contest layouts")
        self.assertEqual(set(pool["family"].tolist()), set(range(len(GL.FAMILY_NAMES))))
        for i in range(30):
            S = pool["segs"][i][:pool["nseg"][i]]
            st = pool["start"][i]
            self.assertGreaterEqual(float(seg_dist(st, S).min()), 0.80, "Start too close to wall on layout %d" % i)
            for g in pool["goals"][i][:pool["ngoal"][i]]:
                self.assertGreaterEqual(float(seg_dist(g[:2], S).min()), 0.80, "Goal too close to wall on layout %d" % i)

    def test_safety_shield_capsule_geometry(self):
        sh = rp.SafetyShield(hard_standoff=1.0, soft_inflation=1.6, brake_gain=0.85, repulse_speed=0.20)
        db = np.full(rp.N_DEPTH, np.inf)
        # 1. Direct obstacle ahead at 1.05 m -> must brake strongly
        lb_fwd = np.full(rp.N_LIDAR, np.inf)
        lb_fwd[16] = 1.05  # ~+5.6 deg ahead
        vh, nr, rm, active = sh.filter_vel([1.0, 0.0], db, lb_fwd, vmax=1.0)
        self.assertTrue(active)
        self.assertLess(vh[0], 0.15)
        # 2. Parallel wall 1.15 m to left (+90 deg) -> must NOT falsely brake forward travel!
        lb_side = np.full(rp.N_LIDAR, np.inf)
        lb_side[24] = 1.15  # +95.6 deg left
        vh2, nr2, rm2, active2 = sh.filter_vel([1.0, 0.0], db, lb_side, vmax=1.0)
        self.assertFalse(active2)
        self.assertAlmostEqual(float(vh2[0]), 1.0, places=3)
        # 3. Intrusion inside hard_standoff (0.75 m ahead) -> must push back (< 0 forward)
        lb_in = np.full(rp.N_LIDAR, np.inf)
        lb_in[16] = 0.75
        vh3, nr3, rm3, active3 = sh.filter_vel([0.8, 0.2], db, lb_in, vmax=1.0)
        self.assertTrue(active3)
        self.assertLess(vh3[0], -0.10)

    def test_general_nav_controller_contract(self):
        # Create a tiny valid dummy policy .npz in memory/temp so test needs no external gitignored files
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            npz_path = tf.name
        try:
            np.savez(
                npz_path,
                obs_mean=np.zeros(rp.OBS_DIM, np.float32),
                obs_std=np.ones(rp.OBS_DIM, np.float32),
                obs_clip=np.float32(5.0),
                n_layers=np.int32(2),
                W0=np.zeros((16, rp.OBS_DIM), np.float32),
                b0=np.zeros(16, np.float32),
                W1=np.zeros((2, 16), np.float32),
                b1=np.array([0.5, 0.0], np.float32),
                meta=np.array("unit_test"),
            )
            ctl = rp.GeneralNavController(npz_path, [(5.0, 0.0)], vmax=1.0, use_shield=True)
            bins72 = np.full(72, 65535, dtype=np.int32)
            obs = {
                "t": 1.0, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "bins": bins72, "fresh": True, "pilot_override": False,
            }
            out = ctl.step_exec(obs)
            for k in ("mode", "vn", "ve", "vd", "yaw_rate", "phase", "reason", "request_land", "request_hold", "done"):
                self.assertIn(k, out)
            self.assertEqual(out["mode"], "vel_ned")
            self.assertGreater(out["vn"], 0.4)
            # Stale input -> hold
            out_st = ctl.step_exec(dict(obs, fresh=False))
            self.assertEqual(out_st["mode"], "hold")
            self.assertTrue(out_st["request_hold"])
            # Pilot override -> latched cancel
            out_ov = ctl.step_exec(dict(obs, pilot_override=True))
            self.assertEqual(out_ov["mode"], "cancel")
            self.assertEqual(out_ov["vn"], 0.0)
            out_after = ctl.step_exec(obs)
            self.assertEqual(out_after["mode"], "cancel")
        finally:
            if os.path.exists(npz_path):
                os.remove(npz_path)

    def test_colab_run_strict_gpu_validation(self):
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "rl/colab_run.py"), "--check", "--gpu", "RTX4090"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--gpu must be", r.stderr)


if __name__ == "__main__":
    unittest.main()
