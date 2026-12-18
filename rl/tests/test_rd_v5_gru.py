#!/usr/bin/env python3
"""Unit & Jetson-compatibility regression tests for Wave-4 v5 Recurrent GRU-128 stack.

Runs purely with NumPy + Python stdlib (zero PyTorch required on laptop):
  - Strict Python 3.6.9 AST compliance for `rl/rd_v5_policy_np.py`
  - `RecurrentPolicyNP` hidden-state dynamics, deterministic reset(), NaN/bounds safety
  - Pure-NumPy latency gate (< 0.25 ms laptop median -> < 1.8 ms Jetson Nano)
  - Drop-in compatibility with production `real/jetson/rl_policy_np.GeneralNavController`
    (including `RL-MEM-01` `DepthObstacleMemory` + `SafetyShield`)
  - If a trained `rd_v5_gru_policy.npz` exists under `rl/runs/2026-12-17_colab_rd/`, verifies it too.
"""
import ast
import math
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rl"))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))

import rd_v5_policy_np as V5NP  # noqa: E402


def _make_dummy_v5_npz(path, seed=123):
    rng = np.random.default_rng(seed)
    E, H, D = 128, 128, 128
    np.savez(
        path,
        arch=np.array("gru_v5"),
        obs_mean=np.zeros(81, dtype=np.float32),
        obs_std=np.ones(81, dtype=np.float32),
        enc_w=(rng.normal(0, 0.1, size=(E, 81))).astype(np.float32),
        enc_b=np.zeros(E, dtype=np.float32),
        gru_w_ih=(rng.normal(0, 0.1, size=(3 * H, E))).astype(np.float32),
        gru_b_ih=np.zeros(3 * H, dtype=np.float32),
        gru_w_hh=(rng.normal(0, 0.1, size=(3 * H, H))).astype(np.float32),
        gru_b_hh=np.zeros(3 * H, dtype=np.float32),
        head_w0=(rng.normal(0, 0.1, size=(D, E + H))).astype(np.float32),
        head_b0=np.zeros(D, dtype=np.float32),
        head_w1=(rng.normal(0, 0.05, size=(2, D))).astype(np.float32),
        head_b1=np.zeros(2, dtype=np.float32),
        meta=np.array("synthetic_unit_test_v5"),
    )


class TestRdV5Gru(unittest.TestCase):
    def test_strict_python36_ast(self):
        p = os.path.join(ROOT, "rl", "rd_v5_policy_np.py")
        with open(p, "r") as fp:
            src = fp.read()
        ast.parse(src, filename=p, feature_version=(3, 6))

    def test_recurrent_policy_state_reset_and_latency(self):
        with tempfile.TemporaryDirectory() as td:
            npz = os.path.join(td, "dummy_v5.npz")
            _make_dummy_v5_npz(npz)
            pol = V5NP.RecurrentPolicyNP(npz)
            rng = np.random.default_rng(7)
            seq = rng.uniform(-1.0, 1.0, size=(32, 81)).astype(np.float32)

            pol.reset()
            out1 = np.stack([pol(seq[k]) for k in range(32)])
            # Hidden state must actually evolve (same input after state evolution differs from t=0)
            self.assertGreater(float(np.linalg.norm(pol.h)), 1e-3)
            # Resetting reproduces exact bit-identical sequence
            pol.reset()
            out2 = np.stack([pol(seq[k]) for k in range(32)])
            self.assertTrue(np.allclose(out1, out2, atol=1e-7))
            self.assertTrue(np.all(np.isfinite(out1)))
            self.assertTrue(np.all(np.abs(out1) <= 1.0 + 1e-6))

            # Direct NaN / Inf obs must return finite [0, 0] and NEVER poison recurrent hidden state h
            h_before = pol.h.copy()
            bad = seq[0].copy()
            bad[12] = float("nan")
            a_nan = pol(bad)
            self.assertTrue(np.allclose(a_nan, np.zeros(2, dtype=np.float32)))
            self.assertTrue(np.allclose(pol.h, h_before))
            bad_inf = seq[0].copy()
            bad_inf[3] = float("inf")
            self.assertTrue(np.allclose(pol(bad_inf), np.zeros(2, dtype=np.float32)))
            self.assertTrue(np.allclose(pol.h, h_before))
            a_next = pol(seq[0])
            self.assertTrue(np.all(np.isfinite(a_next)))

            # Latency benchmark (1,000 steps)
            obs_b = rng.uniform(-1.0, 1.0, size=(1000, 81)).astype(np.float32)
            for i in range(50):
                pol(obs_b[i])
            times_ms = []
            for i in range(1000):
                t0 = time.perf_counter()
                pol(obs_b[i])
                times_ms.append((time.perf_counter() - t0) * 1e3)
            med_ms = float(np.median(times_ms))
            self.assertLess(med_ms, 0.25, "v5 GRU median latency %.3f ms >= 0.25 ms" % med_ms)

    def test_dropin_general_nav_controller_with_rl_mem01(self):
        with tempfile.TemporaryDirectory() as td:
            npz = os.path.join(td, "dummy_v5.npz")
            _make_dummy_v5_npz(npz)
            ctl = V5NP.make_v5_general_nav_controller(npz, [(5.0, 0.0), (10.0, 1.0)], vmax=1.0, use_shield=True)
            bins_clear = np.full(72, 65535, dtype=np.int32)
            bins_close = np.full(72, 80, dtype=np.int32)
            for t_i, b in enumerate((bins_clear, bins_close, np.full(72, -1, dtype=np.int32))):
                out = ctl.step_exec({
                    "t": 1.0 + 0.05 * t_i, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.2, 0.0, 0.0),
                    "yaw": 0.0, "roll": 0.05, "pitch": -0.08, "h": 1.05,
                    "bins": b, "fresh": True, "pilot_override": False,
                })
                self.assertEqual(out["mode"], "vel_ned")
                self.assertTrue(math.isfinite(out["vn"]) and math.isfinite(out["ve"]))
                self.assertLessEqual(math.hypot(out["vn"], out["ve"]), 1.0 + 1e-4)
            # NaN pose -> safe hold
            out_nan = ctl.step_exec({
                "t": 2.0, "pos_ned": (float("nan"), 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "bins": bins_clear, "fresh": True,
            })
            self.assertEqual(out_nan["mode"], "hold")
            self.assertTrue(out_nan["request_hold"])

    def test_trained_v5_policy_if_present(self):
        for sub in ("run_v5_gru", "run_v5_gru_b"):
            p = os.path.join(ROOT, "rl", "runs", "2026-12-17_colab_rd", sub, "rd_v5_gru_policy.npz")
            if os.path.isfile(p):
                pol = V5NP.RecurrentPolicyNP(p)
                rng = np.random.default_rng(11)
                obs_b = rng.uniform(-1.0, 1.0, size=(1000, 81)).astype(np.float32)
                for i in range(50):
                    pol(obs_b[i])
                times_ms = []
                for i in range(1000):
                    t0 = time.perf_counter()
                    a = pol(obs_b[i])
                    times_ms.append((time.perf_counter() - t0) * 1e3)
                    self.assertTrue(np.all(np.isfinite(a)))
                self.assertLess(float(np.median(times_ms)), 0.25)


if __name__ == "__main__":
    unittest.main()
