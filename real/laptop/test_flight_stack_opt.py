#!/usr/bin/env python3
"""Offline/unit regression tests for the 2026-12-16 flight-stack & dashboard optimizations.

Run (with Qt offscreen for headless flight_console test):
  QT_QPA_PLATFORM=offscreen python3 -m unittest -v real/laptop/test_flight_stack_opt.py

Covers:
  1. Python 3.6 compatibility AST audit of all edited Jetson scripts (plus stdlib-only bench_ctl.py)
  2. _SelfMapWorker off-GIL subprocess build + 20 Hz tick jitter benchmark (eliminates 967-2014 ms EV freezes)
  3. PositionSupervisor lidar_drop_grace_s (eliminates sub-1 Hz lidar<->VIO re-anchor churn)
  4. eval_land_state tipped-over crash floor-slide latch (fixes log0 324.5-330.2 s slide)
  5. parse_esc_status (v1.17 8-ESC & v1.18 12-ESC layouts, true overheat vs AM32 EDT ADC drift)
  6. BellyVel async CSV logging, dt_max=0.22, valid-frame nin_med, min_nin=25 gate & std inflation
  7. ObstacleFilter backward clock-jump immunity & write_state metrics (min_cm, min_deg, max_gap_ms)
  8. bench_ctl.py offboard HTTP proxy (200, 409 pass-through, 503 offline) & /flight schema
  9. preflight.py (remote_id_unhealthy ignored, esc_dds_check AM32 drift, offboard_dds_check)
 10. flight_console.py headless Qt render (AM32 suspect ESC vs real overheat, RTH/Mission UI, V/cell, clock skew)
 11. px4_log_metrics.py & flight_report.py regression checks on Dec 14-15 logs (if data_bench present)
"""
import ast
import collections
import http.server
import json
import math
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _d in (JETSON_DIR, LAPTOP_DIR, LOOPCLOSE_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)


class TestJetsonPy36Compat(unittest.TestCase):
    JETSON_FILES = [
        os.path.join(JETSON_DIR, "pos_supervisor.py"),
        os.path.join(JETSON_DIR, "belly_vel.py"),
        os.path.join(JETSON_DIR, "obstacle_px4.py"),
        os.path.join(JETSON_DIR, "bench_ctl.py"),
        os.path.join(JETSON_DIR, "rs_ir_pub.py"),
        os.path.join(JETSON_DIR, "belly_flow.py"),
    ]

    def test_python36_ast_and_no_pymavlink(self):
        fstring_eq_re = re.compile(r'f(["\']).*\{[^}]*=[^=][^}]*\}.*\1')
        for path in self.JETSON_FILES:
            with open(path, encoding="utf-8") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "walrus operator in %s" % path)
                if isinstance(node, ast.arguments):
                    posonly = getattr(node, "posonlyargs", [])
                    self.assertEqual(len(posonly), 0, "posonlyargs in %s" % path)
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    names = [a.name for a in node.names]
                    self.assertNotIn("annotations", names, "future annotations (3.7+) in %s" % path)
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith("pymavlink"), "pymavlink in %s" % path)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("pymavlink"), "pymavlink in %s" % path)
            self.assertIsNone(fstring_eq_re.search(src), "f-string '=' specifier (3.8+) in %s" % path)

    def test_bench_ctl_stdlib_only(self):
        path = os.path.join(JETSON_DIR, "bench_ctl.py")
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        tree = ast.parse(src, filename=path)
        stdlib = getattr(sys, "stdlib_module_names", None)
        if not stdlib:
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    self.assertIn(top, stdlib, "non-stdlib import %s in bench_ctl.py" % top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, "non-stdlib import %s in bench_ctl.py" % top)


class TestSelfMapWorkerOffGil(unittest.TestCase):
    def test_off_gil_build_no_main_loop_stall(self):
        # Run in a fresh single-threaded subprocess (exact mirror of pos_supervisor.py startup before rclpy)
        script = r"""
import math, os, shutil, sys, tempfile, threading, time
import numpy as np
sys.path.insert(0, __JETSON__)
sys.path.insert(0, __LOOPCLOSE__)
import pos_supervisor as ps

# Start worker BEFORE any threads or cv2 import in parent
worker = ps._SelfMapWorker()
td = tempfile.mkdtemp(prefix="selfmap_test_")
save_p = os.path.join(td, "self_map_test.npz")
try:
    sm = ps.SelfMap(seconds=1.0, max_seconds=10.0, min_scans=10,
                    max_speed=1.0, max_tilt=15.0, min_hagl=0.3)
    ang = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rng = np.random.default_rng(42)
    for i in range(200):
        px = 1.5 * math.sin(i * 0.04)
        py = 1.2 * math.cos(i * 0.03)
        yaw = 0.3 * math.sin(i * 0.025)
        c, s = math.cos(yaw), math.sin(yaw)
        pts = []
        for a_i in range(360):
            dx = c * ca[a_i] - s * sa[a_i]
            dy = s * ca[a_i] + c * sa[a_i]
            ts = []
            if abs(dx) > 1e-6:
                for bx in (-6.0, 6.0):
                    u = (bx - px) / dx
                    if u > 0.2: ts.append(u)
            if abs(dy) > 1e-6:
                for by in (-5.0, 5.0):
                    u = (by - py) / dy
                    if u > 0.2: ts.append(u)
            r = min(ts) + float(rng.normal(0.0, 0.01))
            pts.append([r * ca[a_i], r * sa[a_i]])
        # ek tuple: (x, y, z, vx, vy, vz, roll, pitch, yaw, hagl) in NED; map is (x, -y, -yaw)
        ek = (px, -py, -1.0, 0.05, 0.0, 0.0, 0.01, -0.01, -yaw, 1.0)
        ok = sm.add(100.0 + i * 0.16, np.asarray(pts, dtype=np.float32), ek)
        assert ok, "SelfMap.add rejected valid hover scan"

    done = threading.Event()
    res = {}
    def _bg():
        try:
            t0 = time.monotonic()
            res["grid"] = sm.build(worker=worker, save_path=save_p)
            res["build_s"] = time.monotonic() - t0
        except Exception as exc:
            res["err"] = repr(exc)
        finally:
            done.set()

    th = threading.Thread(target=_bg, daemon=True)
    th.start()
    ticks = []
    t_prev = time.monotonic()
    while not done.is_set():
        time.sleep(0.02)  # 50 Hz main loop
        now = time.monotonic()
        ticks.append((now - t_prev) * 1e3)
        t_prev = now
        if len(ticks) > 500:
            break
    th.join(timeout=15.0)
    assert done.is_set(), "SelfMap build timed out"
    assert "err" not in res, "Build error: " + str(res.get("err"))
    g = res["grid"]
    assert g is not None, "GridMap returned None"
    assert os.path.exists(save_p), "Saved .npz missing"
    assert hasattr(g, "_thick_tables") and len(g._thick_tables) == 2, "thick tables missing"
    max_gap_ms = max(ticks) if ticks else 0.0
    assert max_gap_ms < 80.0, f"Main-thread tick stalled {max_gap_ms:.1f} ms"
    print(f"BENCH_OK build_s={res['build_s']:.3f} cells={g.occ.shape} max_gap_ms={max_gap_ms:.1f} ticks={len(ticks)}")
finally:
    worker.close()
    shutil.rmtree(td, ignore_errors=True)
""".replace("__JETSON__", repr(JETSON_DIR)).replace("__LOOPCLOSE__", repr(LOOPCLOSE_DIR))
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, "Subprocess failed:\nSTDOUT:\n%s\nSTDERR:\n%s" % (p.stdout, p.stderr))
        self.assertIn("BENCH_OK", p.stdout)
        print("  " + p.stdout.strip())


class TestPositionSupervisorAndLandAndEsc(unittest.TestCase):
    def _make_sup(self, lidar_drop_grace_s=0.35):
        import pos_supervisor as ps
        return ps.PositionSupervisor(
            lidar_stale_s=1.2,
            lidar_drop_grace_s=lidar_drop_grace_s,
            allow_vio=True,
            allow_lidar=True,
        )

    def test_lidar_drop_grace_prevents_reanchor_churn(self):
        q_id = np.array([1.0, 0.0, 0.0, 0.0])
        q_xyzw = np.array([0.0, 0.0, 0.0, 1.0])

        def run_sim(grace_s):
            sup = self._make_sup(lidar_drop_grace_s=grace_s)
            t = 100.0
            # Warm up both lidar (rank=3) and VIO for 3 s at 10 Hz
            for k in range(30):
                t += 0.1
                x = 0.02 * k
                sup.on_ekf_att(t, q_id)
                sup.on_ekf_lpos(t, x, 0.0, -1.0, 0.2, 0.0, 0.0, 1.0, True, True, 0, 0, 0)
                sup.on_features("slam", 40, t)
                sup.on_vio_pose(t, np.array([x, 0.0, -1.0]), q_xyzw, None, t, prealigned_ned=True)
                sup.on_lidar_fix(t, (x, 0.0, 0.0), 3, 0.80, 220, t)
                sup.step(t)
            self.assertEqual(sup.active_source, "lidar")
            re_before = sup.reanchors
            switches = 0
            grace_inflated = 0
            # Periodic 1.4 s lidar gaps (> 1.2 s lidar_stale_s, <= 1.2 + 0.35 = 1.55 s grace)
            for cycle in range(5):
                for j in range(14):
                    t += 0.1
                    x = 0.6 + 0.01 * (cycle * 20 + j)
                    sup.on_ekf_att(t, q_id)
                    sup.on_ekf_lpos(t, x, 0.0, -1.0, 0.1, 0.0, 0.0, 1.0, True, True, 0, 0, 0)
                    sup.on_features("slam", 40, t)
                    sup.on_vio_pose(t, np.array([x, 0.0, -1.0]), q_xyzw, None, t, prealigned_ned=True)
                    prev_s = sup.active_source
                    out = sup.step(t)
                    if sup.active_source != prev_s:
                        switches += 1
                    if out is not None and j >= 12 and out["source"] == "lidar" and out["pos_std"] >= 0.35:
                        grace_inflated += 1
                        self.assertFalse(out["hover_hold"])
                # Lidar returns for 0.6 s
                for j in range(6):
                    t += 0.1
                    x = 0.6 + 0.01 * (cycle * 20 + 14 + j)
                    sup.on_ekf_att(t, q_id)
                    sup.on_ekf_lpos(t, x, 0.0, -1.0, 0.1, 0.0, 0.0, 1.0, True, True, 0, 0, 0)
                    sup.on_features("slam", 40, t)
                    sup.on_vio_pose(t, np.array([x, 0.0, -1.0]), q_xyzw, None, t, prealigned_ned=True)
                    sup.on_lidar_fix(t, (x, 0.0, 0.0), 3, 0.80, 220, t)
                    prev_s = sup.active_source
                    sup.step(t)
                    if sup.active_source != prev_s:
                        switches += 1
            return sup.reanchors - re_before, switches, grace_inflated

        re_old, sw_old, _ = run_sim(0.0)
        re_new, sw_new, grace_seen = run_sim(0.35)
        self.assertGreater(sw_old, 0, "Expected lidar<->vio switches without grace")
        self.assertEqual(sw_new, 0, "Expected 0 switches with 0.35 s lidar_drop_grace_s")
        self.assertEqual(re_new, 0, "Expected 0 re-anchors with 0.35 s lidar_drop_grace_s")
        self.assertGreater(grace_seen, 0, "Grace window pos_std>=0.35 was never exercised")

        # Sustained drop (> 1.2 + 0.35 = 1.55 s) MUST cleanly fall back to VIO
        sup = self._make_sup(lidar_drop_grace_s=0.35)
        t = 200.0
        for k in range(25):
            t += 0.1
            sup.on_ekf_att(t, q_id)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True, 0, 0, 0)
            sup.on_features("slam", 40, t)
            sup.on_vio_pose(t, np.array([0.0, 0.0, -1.0]), q_xyzw, None, t, prealigned_ned=True)
            sup.on_lidar_fix(t, (0.0, 0.0, 0.0), 3, 0.80, 220, t)
            sup.step(t)
        self.assertEqual(sup.active_source, "lidar")
        for k in range(20):  # 2.0 s drop
            t += 0.1
            sup.on_ekf_att(t, q_id)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True, 0, 0, 0)
            sup.on_features("slam", 40, t)
            sup.on_vio_pose(t, np.array([0.0, 0.0, -1.0]), q_xyzw, None, t, prealigned_ned=True)
            sup.step(t)
        self.assertEqual(sup.active_source, "vio")

    def test_eval_land_state_crash_latch(self):
        import pos_supervisor as ps
        sup = types.SimpleNamespace(ekf_hagl=1.1, ekf_hagl_valid=True, ekf_tilt_deg=4.0)
        st = {"airborne": False, "parked": False, "hold_prev": False}
        now = 1000.0
        fcs_air = {
            "status": {"arming_state": 2, "nav_state": 2, "_t": now},
            "land": {"landed": False, "ground_contact": False, "_t": now},
        }
        # Normal flight at 1.1 m
        hold, gnd, zero = ps.eval_land_state(st, fcs_air, sup, now_w=now)
        self.assertEqual((hold, gnd, zero), (False, False, False))
        self.assertTrue(st["airborne"])

        # Normal low hover at 0.20 m upright (tilt=5 deg) -> ground gate on, NOT crash-latched
        sup.ekf_hagl = 0.20
        sup.ekf_tilt_deg = 5.0
        hold, gnd, zero = ps.eval_land_state(st, fcs_air, sup, now_w=now)
        self.assertEqual((hold, gnd, zero), (False, True, False))

        # log0 crash impact: POSCTL, still armed, landed=False, HAGL=0.11 m, tilt=34.5 deg
        sup.ekf_hagl = 0.11
        sup.ekf_tilt_deg = 34.5
        hold, gnd, zero = ps.eval_land_state(st, fcs_air, sup, now_w=now)
        self.assertEqual((hold, gnd, zero), (True, True, True))

        # Disarm on floor -> stays parked
        fcs_dis = {
            "status": {"arming_state": 1, "nav_state": 2, "_t": now},
            "land": {"landed": True, "ground_contact": True, "_t": now},
        }
        hold, gnd, zero = ps.eval_land_state(st, fcs_dis, sup, now_w=now)
        self.assertEqual((hold, gnd, zero), (True, False, True))
        self.assertTrue(st["parked"])

        # Carried / lifted to 0.40 m -> park ends
        sup.ekf_hagl = 0.40
        hold, gnd, zero = ps.eval_land_state(st, fcs_dis, sup, now_w=now)
        self.assertEqual((hold, gnd, zero), (False, False, False))

    def test_parse_esc_status_layouts_and_am32_drift(self):
        import pos_supervisor as ps
        def mk_esc_msg(n_total, temps, volts, rpms=None, online=0x0f):
            escs = []
            for i in range(n_total):
                if i < len(temps):
                    escs.append(types.SimpleNamespace(
                        esc_temperature=temps[i],
                        esc_voltage=volts[i],
                        esc_rpm=(rpms[i] if rpms else 5000),
                        failures=0,
                    ))
                else:
                    escs.append(types.SimpleNamespace(
                        esc_temperature=0.0, esc_voltage=0.0, esc_rpm=0, failures=0))
            return types.SimpleNamespace(esc=escs, esc_count=len(temps), esc_online_flags=online)

        # v1.17 layout (8 ESCs), healthy
        m17 = mk_esc_msg(8, [58.0, 61.0, 59.0, 60.0], [15.5, 15.6, 15.5, 15.6])
        r = ps.parse_esc_status(m17, bat_v=15.55)
        self.assertEqual(r["warn"], "ok")
        self.assertFalse(r["edt_suspect"])
        self.assertEqual(r["max_c"], 61.0)

        # v1.18 layout (12 ESCs), true overheat (ESC_V matches FC bat_v)
        m18_hot = mk_esc_msg(12, [95.0, 102.0, 91.0, 96.0], [15.1, 15.0, 15.1, 15.1])
        r_hot = ps.parse_esc_status(m18_hot, bat_v=15.05)
        self.assertEqual(r_hot["warn"], "crit")
        self.assertFalse(r_hot["edt_suspect"])
        self.assertEqual(r_hot["max_idx"], 2)

        # v1.18 layout (12 ESCs), log13 AM32 Issue #376 ADC drift (ESC_V=21.0 V vs bat_v=14.66 V)
        m18_drift = mk_esc_msg(12, [111.0, 103.0, 97.0, 106.0], [21.0, 20.4, 19.9, 20.6])
        r_dr = ps.parse_esc_status(m18_drift, bat_v=14.66)
        self.assertTrue(r_dr["edt_suspect"])
        self.assertEqual(r_dr["warn"], "suspect")
        self.assertEqual(r_dr["max_c"], 111.0)
        self.assertGreater(r_dr["edt_v_ratio"], 1.35)

        # v1.18 layout (12 ESCs), patched AM32 F4A_4IN1_F421 (NO_VOLTAGE_SENSE -> esc_voltage=0.00 V,
        # clean 30-45 C temps from 2026-12-16 bench verification): MUST NOT flag edt_suspect!
        m18_patched = mk_esc_msg(12, [45.0, 39.0, 30.0, 42.0], [0.0, 0.0, 0.0, 0.0],
                                 rpms=[3600, 3471, 3385, 3442])
        r_pat = ps.parse_esc_status(m18_patched, bat_v=16.50)
        self.assertFalse(r_pat["edt_suspect"])
        self.assertEqual(r_pat["warn"], "ok")
        self.assertEqual(r_pat["max_c"], 45.0)
        self.assertEqual(r_pat["volts_v"], [None, None, None, None])

    def test_smooth_battery_current_suppresses_log17_ripple_without_bias(self):
        import pos_supervisor as ps
        rng = np.random.default_rng(17)
        # Synthetic log17-like 5 Hz current noise (mean 20.25 A, std 12.75 A, occasional negative spikes)
        raw = 20.25 + rng.normal(0.0, 12.75, size=500)
        filt = None
        out = []
        for x in raw:
            filt = ps.smooth_battery_current(filt, float(x), dt=0.2, tau=1.0)
            out.append(filt)
        arr = np.asarray(out[30:])
        self.assertLess(float(np.std(arr)), 5.0, "EMA did not suppress ripple enough")
        self.assertAlmostEqual(float(np.mean(arr)), float(np.mean(raw[30:])), delta=0.6)
        # Disarmed low current settles cleanly around 2.1 A (no stale 22.5 A jump)
        filt_pre = None
        for _ in range(25):
            filt_pre = ps.smooth_battery_current(filt_pre, 2.1, dt=0.2, tau=1.0)
        self.assertAlmostEqual(filt_pre, 2.1, delta=0.05)


class TestBellyVel(unittest.TestCase):
    def _make_calib(self, td):
        p = os.path.join(td, "belly_calib.json")
        with open(p, "w") as fp:
            json.dump({
                "k": 500.0,
                "Q": [[1.0, 0.0], [0.0, 1.0]],
                "Ag": [[0.0, 0.0], [0.0, 0.0]],
                "lever_wz": [0.0, 0.0],
            }, fp)
        return p

    def test_async_csv_dtmax_nin_gate_and_std_inflation(self):
        import belly_vel as bv_mod
        td = tempfile.mkdtemp(prefix="belly_test_")
        try:
            cal = self._make_calib(td)
            log_p = os.path.join(td, "belly_vel.csv")
            bv = bv_mod.BellyVel(cal, enabled=True, log_path=log_p)
            self.assertAlmostEqual(bv.dt_max, 0.22)
            self.assertAlmostEqual(bv.avg_s, 0.25)
            self.assertEqual(bv.min_nin, 25)
            self.assertAlmostEqual(bv.min_good, 0.50)

            t0 = 1000.0
            for k in range(30):
                tk = t0 + k * 0.05
                bv.on_att(tk, [1.0, 0.0, 0.0, 0.0])
                bv.on_gyro(tk, 0.0, 0.0, 0.0)
                bv.on_lpos(tk, 0.2, 0.0, 0.0, 1.0, True)

            # 1) 3 valid frames (including dt=0.19 s > old 0.15 s) + 1 NaN keyframe reset
            t_f = t0 + 1.0
            bv.on_frame({"t": t_f, "dt": 0.19, "dx": 18.0, "dy": 0.0, "nin": 80})
            bv.on_frame({"t": t_f + 0.067, "dt": 0.067, "dx": float("nan"), "dy": float("nan"), "nin": 0})
            bv.on_frame({"t": t_f + 0.133, "dt": 0.067, "dx": 6.5, "dy": 0.0, "nin": 85})
            bv.on_frame({"t": t_f + 0.200, "dt": 0.067, "dx": 6.5, "dy": 0.0, "nin": 90})
            res_hi = bv.velocity(t_f + 0.22)
            self.assertIsNotNone(res_hi, "Expected valid vel (got why=%s)" % bv.why)
            self.assertEqual(bv.why, "ok")
            var_hi = res_hi[1][0]

            # 2) nin=20 (< min_nin=25) MUST still be rejected
            bv.frames.clear()
            for j in range(4):
                bv.on_frame({"t": t_f + j * 0.067, "dt": 0.067, "dx": 6.5, "dy": 0.0, "nin": 20})
            res_lo = bv.velocity(t_f + 0.22)
            self.assertIsNone(res_lo)
            self.assertEqual(bv.why, "tracking weak")

            # 3) 25 <= nin < 35 accepted with 1.25x std inflation (~1.56x variance)
            bv.frames.clear()
            for j in range(4):
                bv.on_frame({"t": t_f + j * 0.067, "dt": 0.067, "dx": 6.5, "dy": 0.0, "nin": 30})
            res_mid = bv.velocity(t_f + 0.22)
            self.assertIsNotNone(res_mid, "Expected valid vel at nin=30 (why=%s)" % bv.why)
            self.assertGreater(res_mid[1][0], var_hi * 1.45)

            bv.close()
            self.assertTrue(os.path.exists(log_p))
            with open(log_p) as fp:
                lines = fp.read().strip().splitlines()
            self.assertGreaterEqual(len(lines), 4)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestObstacleFilterAndState(unittest.TestCase):
    def test_backward_clock_jump_does_not_freeze_obstacle(self):
        import obstacle_px4 as op
        flt = op.ObstacleFilter(max_cm=800, hold_s=1.0, release_cms=150.0)
        obs_hit = np.full(72, 801, dtype=np.uint16)
        obs_hit[0] = 120
        obs_clear = np.full(72, 801, dtype=np.uint16)

        t0 = 1797334600.0
        out1 = flt.update(obs_hit, 0.0, t0)
        self.assertEqual(int(out1[0]), 120)

        # Jump wall clock backward by 442,595 s (as in sess229)
        t_jump = t0 - 442595.0
        flt.update(obs_clear, 0.0, t_jump)
        # Run 10 Hz updates for 6.5 s (1 s hold + 5.5 s release at 150 cm/s > 681 cm)
        out_after = None
        for k in range(1, 66):
            out_after = flt.update(obs_clear, 0.0, t_jump + k * 0.1)
        self.assertEqual(int(out_after[0]), 801, "Obstacle stayed stuck after backward clock jump!")

    def test_write_state_metrics(self):
        import obstacle_px4 as op
        td = tempfile.mkdtemp(prefix="obs_test_")
        try:
            p = os.path.join(td, ".obstacles.json")
            now_m = time.monotonic()
            st = {
                "t0": now_m - 2.0,
                "h_state": collections.deque([now_m - 0.1 * i for i in range(20)]),
                "h_lidar": collections.deque([now_m - 0.16 * i for i in range(12)]),
                "h_depth_in": collections.deque([now_m - 0.067 * i for i in range(30)]),
                "h_depth": collections.deque([now_m - 0.13 * i for i in range(15)]),
                "h_gaps": collections.deque([(now_m - 0.5, 0.1423), (now_m - 0.2, 0.105)]),
                "prev_b64": None,
            }
            obs = np.full(72, 801, dtype=np.uint16)
            obs[18] = 95  # 90 deg right, 95 cm
            op.write_state(p, st, obs, True, True)
            with open(p) as fp:
                d = json.load(fp)
            self.assertEqual(d["min_cm"], 95)
            self.assertEqual(d["min_deg"], 90)
            self.assertAlmostEqual(d["max_gap_ms"], 142.3)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestBenchCtlProxy(unittest.TestCase):
    def test_proxy_offboard_and_flight_state(self):
        import bench_ctl as bc

        class MockOffboard(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(ln) if ln else b"{}"
                if self.path == "/rth/start":
                    code, body = 200, {"ok": True, "mode": "rth", "echo": json.loads(raw.decode() or "{}")}
                elif self.path == "/mission/start":
                    code, body = 409, {"ok": False, "error": "not armed"}
                else:
                    code, body = 404, {"ok": False, "error": "unknown"}
                b = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        srv = socketserver.TCPServer(("127.0.0.1", 0), MockOffboard)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        td = tempfile.mkdtemp(prefix="benchctl_test_")
        old_url = bc.OFFBOARD_URL
        old_shm = bc.SHM_DIR
        old_data = bc.DATA
        try:
            bc.OFFBOARD_URL = "http://127.0.0.1:%d" % port
            bc.SHM_DIR = td
            bc.DATA = td
            with open(os.path.join(td, ".offboard.json"), "w") as fp:
                json.dump({"t": time.time(), "state": "idle", "ready": {"ok": True}}, fp)

            code, data = bc.proxy_offboard("/rth/start", {"dry_run": True})
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertTrue(data["echo"]["dry_run"])

            code409, data409 = bc.proxy_offboard("/mission/start", {})
            self.assertEqual(code409, 409)
            self.assertEqual(data409["error"], "not armed")

            fl = bc.flight_state()
            self.assertIn("offboard", fl)
            self.assertEqual(fl["offboard"]["state"], "idle")
            self.assertIn("jetson_clock_s", fl)
            self.assertIsInstance(fl["jetson_clock_s"], float)

            # Offline proxy returns 503 cleanly
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)
            code503, data503 = bc.proxy_offboard("/rth/start", {})
            self.assertEqual(code503, 503)
            self.assertFalse(data503["ok"])
        finally:
            bc.OFFBOARD_URL = old_url
            bc.SHM_DIR = old_shm
            bc.DATA = old_data
            shutil.rmtree(td, ignore_errors=True)

    def test_belly_mkv_health_clock_jump_stall_detection(self):
        import bench_ctl as bc
        td = tempfile.mkdtemp(prefix="belly_mkv_test_")
        try:
            now = time.time()
            # 1) Empty dir -> ok
            lvl, _ = bc.belly_mkv_health(td, now=now)
            self.assertEqual(lvl, "ok")

            # 2) Growing non-zero mkv -> ok
            p_ok = os.path.join(td, "belly_20261216_120000_0000.mkv")
            with open(p_ok, "wb") as fp:
                fp.write(b"x" * 65536)
            os.utime(p_ok, (now - 1.0, now - 1.0))
            lvl, det = bc.belly_mkv_health(td, now=now)
            self.assertEqual(lvl, "ok")
            self.assertIn("belly_20261216_120000_0000.mkv", det)

            # 3) Stuck at 0 B for >= 5 s (2026-12-16 +7-day clock jump stall) -> warn
            p_zero = os.path.join(td, "belly_20261216_120100_0000.mkv")
            with open(p_zero, "wb") as fp:
                pass
            os.utime(p_zero, (now - 8.0, now - 8.0))
            # Make sure p_zero is newer than p_ok
            os.utime(p_ok, (now - 20.0, now - 20.0))
            lvl, det = bc.belly_mkv_health(td, now=now)
            self.assertEqual(lvl, "warn")
            self.assertIn("0 B", det)

            # 4) Non-zero file unchanged for >= 10 s -> warn
            with open(p_zero, "wb") as fp:
                fp.write(b"x" * 1024)
            os.utime(p_zero, (now - 15.0, now - 15.0))
            lvl, det = bc.belly_mkv_health(td, now=now)
            self.assertEqual(lvl, "warn")
            self.assertIn("unchanged", det)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_lidar_maps_skips_hidden_and_tmp(self):
        import bench_ctl as bc
        td = tempfile.mkdtemp(prefix="lmaps_test_")
        old_data = bc.DATA
        try:
            bc.DATA = td
            for fn in ("hall.npz", "auto_map_20261216.npz", ".tmp_123_hall.npz", "hall.npz.tmp.npz", "notes.txt"):
                with open(os.path.join(td, fn), "wb") as fp:
                    fp.write(b"0" * 16)
            got = bc.lidar_maps()
            self.assertEqual(got, ["auto_map_20261216.npz", "hall.npz"])
        finally:
            bc.DATA = old_data
            shutil.rmtree(td, ignore_errors=True)

    def test_autostart_resolve_lidar_map_auto_and_none(self):
        import bench_ctl as bc
        td = tempfile.mkdtemp(prefix="lmap_resolve_")
        try:
            with open(os.path.join(td, "hall.npz"), "wb") as fp:
                fp.write(b"0" * 32)
            # Headless boot (vio_autostart.py sends lidar_map="" + autostart=True) without pick -> auto
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "", "autostart": True}, data_dir=td), ("auto", None))
            # Headless boot with pick="auto" -> auto (not silently downgraded to none!)
            with open(os.path.join(td, ".lidar_map_pick"), "w") as fp:
                json.dump({"lidar_map": "auto", "t": time.time()}, fp)
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "", "autostart": True}, data_dir=td), ("auto", None))
            # Headless boot with pick="none" -> honors explicit user opt-out
            with open(os.path.join(td, ".lidar_map_pick"), "w") as fp:
                json.dump({"lidar_map": "none", "t": time.time()}, fp)
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "", "autostart": True}, data_dir=td), ("none", None))
            # Headless boot with deleted .npz in pick -> falls back cleanly to auto
            with open(os.path.join(td, ".lidar_map_pick"), "w") as fp:
                json.dump({"lidar_map": "deleted_room.npz", "t": time.time()}, fp)
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "", "autostart": True}, data_dir=td), ("auto", None))
            # Explicit file, auto, none, legacy empty, and path-traversal rejection
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "hall.npz", "autostart": True}, data_dir=td), ("hall.npz", None))
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": ""}, data_dir=td), ("auto", None))
            self.assertEqual(bc.resolve_lidar_map({}, data_dir=td), ("auto", None))
            self.assertEqual(bc.resolve_lidar_map({"lidar_map": "none"}, data_dir=td), ("none", None))
            val, err = bc.resolve_lidar_map({"lidar_map": "../etc/passwd"}, data_dir=td)
            self.assertIsNone(val)
            self.assertIn("bad lidar_map", err)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestAutoMapOffGil(unittest.TestCase):
    def test_auto_map_match_reject_extend_and_jitter(self):
        """End-to-end off-GIL Auto-Map test in a clean single-threaded subprocess:
        (a) picks right room out of 3 candidates (+ skips corrupt file) at rotated 135-deg heading with 50 Hz max_gap < 30 ms,
        (b) rejects all saved maps in a brand-new room -> builds fresh SelfMap -> next flight matches it,
        (c) online extends map with a new wing atomically preserving original cells & rejecting bad poses/outliers."""
        script = r"""
import math, os, shutil, sys, tempfile, threading, time
import numpy as np
sys.path.insert(0, __JETSON__)
sys.path.insert(0, __LOOPCLOSE__)
import pos_supervisor as ps
from scan_loc import GridMap

def raycast_segments(segs, pose, n_rays=360, rng=None):
    px, py, yaw = pose
    ang = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for i in range(n_rays):
        dx = c * ca[i] - s * sa[i]
        dy = s * ca[i] + c * sa[i]
        best_t = 11.5
        for (x1, y1, x2, y2) in segs:
            sx, sy = x2 - x1, y2 - y1
            den = dx * sy - dy * sx
            if abs(den) < 1e-9:
                continue
            rx, ry = x1 - px, y1 - py
            t = (rx * sy - ry * sx) / den
            u = (rx * dy - ry * dx) / den
            if t > 0.25 and 0.0 <= u <= 1.0 and t < best_t:
                best_t = t
        if best_t < 11.4:
            r = best_t + (float(rng.normal(0.0, 0.008)) if rng is not None else 0.0)
            pts.append([r * ca[i], r * sa[i]])
    return np.asarray(pts, dtype=np.float32)

def rect_segs(x0, x1, y0, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]

# Room A: asymmetric 7x5 m room with interior L-partition wall
segs_a = rect_segs(-3.5, 3.5, -2.5, 2.5) + [(1.0, 0.5, 1.0, 2.5), (1.0, 0.5, 2.2, 0.5)]
# Room A extended: East wall opens into a new 3 m wing [3.5..6.5, -1.5..1.5]
segs_a_ext = [(-3.5, -2.5, 3.5, -2.5), (3.5, -2.5, 3.5, -1.5), (3.5, -1.5, 6.5, -1.5),
              (6.5, -1.5, 6.5, 1.5), (6.5, 1.5, 3.5, 1.5), (3.5, 1.5, 3.5, 2.5),
              (3.5, 2.5, -3.5, 2.5), (-3.5, 2.5, -3.5, -2.5),
              (1.0, 0.5, 1.0, 2.5), (1.0, 0.5, 2.2, 0.5)]
# Room B distractor: narrow 10x3.2 m hall with angled stub
segs_b = rect_segs(-5.0, 5.0, -1.6, 1.6) + [(-1.5, -1.6, -1.5, -0.3)]
# Room C distractor: small 4.2x4.0 m square
segs_c = rect_segs(-2.1, 2.1, -2.0, 2.0)
# Brand-new Room D (not in saved maps): 9.5x7.2 m room with diagonal chamfer
segs_d = [(-4.7, -3.6, 4.8, -3.6), (4.8, -3.6, 4.8, 1.6), (4.8, 1.6, 2.8, 3.6),
          (2.8, 3.6, -4.7, 3.6), (-4.7, 3.6, -4.7, -3.6)]

def build_and_save(segs, path, seed=1):
    rng = np.random.default_rng(seed)
    pts_all, poses = [], []
    for k in range(30):
        p = (0.3 * math.sin(k * 0.2), 0.3 * math.cos(k * 0.17), 0.1 * k)
        L = raycast_segments(segs, p, n_rays=360, rng=rng)
        c, s = math.cos(p[2]), math.sin(p[2])
        W = np.stack([c * L[:, 0] - s * L[:, 1] + p[0], s * L[:, 0] + c * L[:, 1] + p[1]], 1)
        pts_all.append(W)
        poses.append((10.0 + k * 0.2, p[0], p[1], p[2]))
    g = GridMap.build(np.concatenate(pts_all, 0), res=0.05, min_hits=2)
    ps._atomic_save_grid(g, path, poses=np.array(poses, float), rmax=11.5)
    return g

worker = ps._SelfMapWorker()
td = tempfile.mkdtemp(prefix="automap_test_")
try:
    pa = os.path.join(td, "room_a.npz")
    pb = os.path.join(td, "room_b_distractor.npz")
    pc = os.path.join(td, "room_c_distractor.npz")
    pbad = os.path.join(td, "corrupt_tiny.npz")
    ga_orig = build_and_save(segs_a, pa, seed=1)
    build_and_save(segs_b, pb, seed=2)
    build_and_save(segs_c, pc, seed=3)
    with open(pbad, "wb") as fp:
        fp.write(b"not a valid npz")

    # (a) Auto-pick RIGHT room (Room A) from rotated 135-deg heading + offset, concurrently with 50 Hz loop
    am = ps.AutoMap(mode="auto", map_dir=td, probe_scans=4, probe_dt=0.3)
    assert len(am.candidates) == 3, f"expected 3 valid candidates, got {am.candidates}"
    rng = np.random.default_rng(10)
    # True map poses rotated ~135 deg & shifted from (0,0,0), while EKF starts at (0,0,0) in its own frame
    yaw0 = math.radians(135.0)
    true_poses = [(-1.1, -0.7, yaw0), (-0.8, -0.5, yaw0 + 0.08), (-0.5, -0.3, yaw0 + 0.14), (-0.2, -0.2, yaw0 + 0.20)]
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)
    for idx, tp in enumerate(true_poses):
        L = raycast_segments(segs_a, tp, n_rays=360, rng=rng)
        # Express EKF pose in arbitrary startup frame (rotated relative to map!)
        dx, dy = tp[0] - true_poses[0][0], tp[1] - true_poses[0][1]
        ex = c0 * dx - s0 * dy
        ey = s0 * dx + c0 * dy
        eyaw = ps.wrap_pi(tp[2] - yaw0)
        ek = (ex, -ey, -1.0, 0.1, 0.0, 0.0, 0.01, -0.01, -eyaw, 1.0)
        assert am.add_probe(100.0 + idx * 0.5, L, ek)
    assert am.probe_ready(102.0)

    done = threading.Event()
    mres = {}
    def _do_match():
        try:
            mres["out"] = am.run_match(worker=worker)
        except Exception as exc:
            mres["err"] = repr(exc)
        finally:
            done.set()

    th = threading.Thread(target=_do_match, daemon=True)
    th.start()
    ticks = []
    t_prev = time.monotonic()
    while not done.is_set():
        time.sleep(0.02)  # 50 Hz loop
        now = time.monotonic()
        ticks.append((now - t_prev) * 1e3)
        t_prev = now
        if len(ticks) > 800:
            break
    th.join(timeout=20.0)
    assert done.is_set() and "err" not in mres, f"match failed: {mres}"
    matched, g_matched, info = mres["out"]
    max_gap_ms = max(ticks) if ticks else 0.0
    assert matched and g_matched is not None, f"failed to match room_a: {info}"
    assert am.active_map == "room_a.npz", f"picked wrong map: {am.active_map}"
    assert am.status == "matched" and 1 <= am.candidates_checked <= 3
    assert am.match_score >= 0.85, f"low score {am.match_score}"
    p0_est = info["pose0"]
    pos_err = math.hypot(p0_est[0] - true_poses[0][0], p0_est[1] - true_poses[0][1])
    yaw_err_deg = abs(math.degrees(ps.wrap_pi(p0_est[2] - true_poses[0][2])))
    assert pos_err < 0.12 and yaw_err_deg < 3.0, f"pose err {pos_err:.3f}m / {yaw_err_deg:.2f}deg"
    assert max_gap_ms < 30.0, f"50 Hz loop stalled {max_gap_ms:.1f} ms during off-GIL match"

    # (b) Reject ALL saved maps in brand-new Room D -> build fresh SelfMap -> next flight matches it!
    am_new = ps.AutoMap(mode="auto", map_dir=td, probe_scans=4, probe_dt=0.3, max_search_attempts=1)
    sm = ps.SelfMap(seconds=1.0, max_seconds=10.0, min_scans=12, max_speed=1.0, max_tilt=15.0, min_hagl=0.3)
    for idx in range(15):
        tp = (0.2 * math.sin(idx * 0.3), 0.2 * math.cos(idx * 0.25), 0.05 * idx)
        L = raycast_segments(segs_d, tp, n_rays=360, rng=rng)
        ek = (tp[0], -tp[1], -1.0, 0.05, 0.0, 0.0, 0.01, -0.01, -tp[2], 1.0)
        am_new.add_probe(200.0 + idx * 0.5, L, ek)
        sm.add(200.0 + idx * 0.5, L, ek)
    m_d, g_d, info_d = am_new.run_match(worker=worker)
    assert not m_d and g_d is None, f"falsely matched brand-new room D: {info_d}"
    assert am_new.status == "building", f"expected fallback status=building, got {am_new.status}"
    new_path = am_new.new_save_path()
    assert new_path.startswith(td) and os.path.basename(new_path).startswith("auto_map_")
    g_built = sm.build(worker=worker, save_path=new_path)
    assert g_built is not None and os.path.isfile(new_path)
    am_new.on_self_map_built(new_path, g_built)
    assert am_new.status == "ready" and am_new.active_map == os.path.basename(new_path)

    # Next flight in Room D must automatically discover & match the newly saved auto_map_*.npz!
    am_next = ps.AutoMap(mode="auto", map_dir=td, probe_scans=4, probe_dt=0.3)
    yaw_d0 = math.radians(-70.0)
    cd0, sd0 = math.cos(-yaw_d0), math.sin(-yaw_d0)
    for idx in range(4):
        tp = (0.4 + 0.2 * idx, -0.3 + 0.1 * idx, yaw_d0 + 0.05 * idx)
        L = raycast_segments(segs_d, tp, n_rays=360, rng=rng)
        dx, dy = tp[0] - 0.4, tp[1] - (-0.3)
        ex = cd0 * dx - sd0 * dy
        ey = sd0 * dx + cd0 * dy
        eyaw = ps.wrap_pi(tp[2] - yaw_d0)
        ek = (ex, -ey, -1.0, 0.05, 0.0, 0.0, 0.01, -0.01, -eyaw, 1.0)
        am_next.add_probe(300.0 + idx * 0.5, L, ek)
    m_next, _, _ = am_next.run_match(worker=worker)
    assert m_next and am_next.active_map == os.path.basename(new_path), f"next flight missed saved room D: {am_next.active_map}"

    # (c) Online map extension: preserve Room A cells + add East wing atomically; reject bad poses & huge outliers
    orig_occ = int(g_matched.occ.sum())
    assert am.lock_pending and not am.frozen  # nothing is written before the lock is confirmed (2026-12-22)
    am.lock_pending = False
    am.extend_period_s = 1.0
    am.extend_min_scans = 10
    am.extend_min_novel_pts = 50
    # Feed bad poses first (diverged prior, low inl, rank 2) -> MUST be rejected (0 points buffered)
    L_dummy = raycast_segments(segs_a_ext, (3.2, 0.0, 0.0), n_rays=360, rng=rng)
    assert not am.record_fix(400.0, L_dummy, (5.0, 0.0, 0.0), (3.2, 0.0, 0.0), "ok", 3, 0.95, 0.1, 2.0, g_matched)
    assert not am.record_fix(400.2, L_dummy, (3.2, 0.0, 0.0), (3.2, 0.0, 0.0), "ok", 2, 0.95, 0.1, 2.0, g_matched)
    assert not am.record_fix(400.4, L_dummy, (3.2, 0.0, 0.0), (3.2, 0.0, 0.0), "ok", 3, 0.50, 0.1, 2.0, g_matched)
    assert am._ext_scans == 0, f"bad fixes leaked into buffer: {am._ext_scans}"

    # Feed 12 valid rank-3 scans peering into the new East wing [3.5..6.5]
    due = False
    for idx in range(12):
        p = (2.8 + 0.1 * (idx % 4), 0.15 * math.sin(idx), 0.05 * math.cos(idx))
        Lw = raycast_segments(segs_a_ext, p, n_rays=360, rng=rng)
        due = am.record_fix(410.0 + idx * 0.2, Lw, p, p, "ok", 3, 0.90, 0.2, 3.0, g_matched) or due
    assert due, f"extend not triggered: scans={am._ext_scans} novel={am._ext_novel_pts}"
    ok_e, g_ext, msg_e = am.run_extend(413.0, g_matched, worker=worker)
    assert ok_e and g_ext is not None, f"extend failed: {msg_e}"
    assert am.updates == 1 and int(g_ext.occ.sum()) > orig_occ + 40, f"occ {orig_occ} -> {int(g_ext.occ.sum())}"
    # Verify original Room A wall cells are preserved in g_ext AND new wing walls (x > 5.0 m) exist
    old_pts = ps._extract_grid_occ_points(g_matched)
    ok_old, d_old, _, _, _ = g_ext.lookup(old_pts.astype(np.float64))
    preserved_frac = float(np.mean(ok_old & (d_old <= 0.06)))
    assert preserved_frac >= 0.98, f"original cells lost: preserved={preserved_frac:.3f}"
    new_pts_all = ps._extract_grid_occ_points(g_ext)
    assert int(np.sum(new_pts_all[:, 0] > 5.5)) > 30, "new East wing walls missing in extended map"
    # Verify atomic save on disk (reloadable, no leftover .tmp_* files)
    g_disk = GridMap.load(pa)
    assert int(g_disk.occ.sum()) == int(g_ext.occ.sum())
    assert not any(".tmp_" in fn for fn in os.listdir(td))

    # Sanity check: 1,000 zero-novel scans in an already-mapped room must keep _ext_pts at 0 (bounded RAM)
    # and 250 low-novelty scans must never exceed max_ext_scans!
    L_zero = raycast_segments(segs_a, (0.0, 0.0, 0.0), rng=np.random.default_rng(77))
    for i in range(1000):
        trig0 = am.record_fix(50.0 + 0.1 * i, L_zero, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                              "ok", 3, 0.96, 0.1, 1.0, g_ext)
        assert not trig0
    assert len(am._ext_pts) == 0 and am._ext_scans == 0, f"zero-novel bloat: {len(am._ext_pts)}"

    am_cap = ps.AutoMap(mode="auto", map_dir=td, extend_period_s=5.0, extend_min_scans=15,
                        extend_min_novel_pts=9999, max_ext_scans=60)
    am_cap.status = "matched"
    am_cap.active_map_path = pa
    L_stray = np.vstack([L_zero, np.array([[9.5, 9.5]], dtype=np.float32)])
    for i in range(250):
        am_cap.record_fix(100.0 + 0.1 * i, L_stray, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                          "ok", 3, 0.95, 0.1, 1.0, g_ext)
    assert len(am_cap._ext_pts) <= 60 and am_cap._ext_scans == len(am_cap._ext_pts)
    assert am_cap._ext_novel_pts == sum(am_cap._ext_novel_counts)

    # Sanity check: outrageous outlier points (+500 m) MUST fail extend without corrupting pa on disk!
    st_before = os.stat(pa)
    bad_out, bad_g = worker.extend_grid(
        old_pts, np.array([[500.0, 500.0]] * 20, dtype=np.float32),
        np.zeros((0, 4)), res=0.05, min_hits=2, save_path=pa, orig_occ_count=int(g_ext.occ.sum()),
    )
    assert not bad_out.get("ok") and bad_g is None and "bounds_exceeded" in str(bad_out.get("reason"))
    st_after = os.stat(pa)
    assert st_after.st_size == st_before.st_size and st_after.st_mtime == st_before.st_mtime

    print(f"AUTOMAP_OK match_gap_ms={max_gap_ms:.1f} score={am.match_score:.3f} pos_err={pos_err:.3f}m occ={orig_occ}->{int(g_ext.occ.sum())} preserved={preserved_frac:.3f}")
finally:
    worker.close()
    shutil.rmtree(td, ignore_errors=True)
""".replace("__JETSON__", repr(JETSON_DIR)).replace("__LOOPCLOSE__", repr(LOOPCLOSE_DIR))
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, "Auto-Map test failed:\nSTDOUT:\n%s\nSTDERR:\n%s" % (p.stdout, p.stderr))
        self.assertIn("AUTOMAP_OK", p.stdout)
        print("  " + p.stdout.strip())


class TestPreflightAndFlightConsole(unittest.TestCase):
    def test_preflight_remote_id_esc_and_offboard_checks(self):
        import preflight as pf
        self.assertIn("remote_id_unhealthy", pf.FS_NORMAL)

        # ESC check: AM32 drift -> info (never false red!)
        c_sus = pf.esc_dds_check({"esc": {
            "age": 0.1, "max_c": 111.0, "max_idx": 1, "temps_c": [111.0, 103.0, 97.0, 106.0],
            "edt_suspect": True, "edt_v_ratio": 1.43, "warn": "suspect",
        }})
        self.assertEqual(c_sus["level"], "info")
        self.assertIn("AM32", c_sus["detail"])

        # ESC check: real overheat -> fail
        c_hot = pf.esc_dds_check({"esc": {
            "age": 0.1, "max_c": 103.0, "max_idx": 2, "temps_c": [92.0, 103.0, 90.0, 91.0],
            "edt_suspect": False, "edt_v_ratio": 1.01, "warn": "crit",
        }})
        self.assertEqual(c_hot["level"], "fail")

        # Offboard check: offline / ready / waiting / FAULT
        self.assertEqual(pf.offboard_dds_check({})["level"], "info")
        self.assertEqual(pf.offboard_dds_check({"offboard": {
            "t": time.time(), "age": 0.1, "state": "idle", "ready": {"ok": True, "failures": []},
        }})["level"], "ok")
        self.assertEqual(pf.offboard_dds_check({"offboard": {
            "t": time.time(), "age": 0.1, "state": "idle", "ready": {"ok": False, "failures": ["no_home"]},
        }})["level"], "info")
        self.assertEqual(pf.offboard_dds_check({"offboard": {
            "t": time.time(), "age": 0.1, "state": "FAULT", "last_reason": "ekf_reset",
        }})["level"], "warn")

        # fc_dds_checks with remote_id_unhealthy=True stays ok
        fl = {"running": True, "vio_px4": {"age": 0.1, "att_deg": [0.5, -0.5, 0.0], "belly": {"why": "ok ground", "on": True}, "fc": {
            "status": {"arming_state": 1, "nav_state": 2, "pre_flight_checks_pass": True, "failsafe": False, "age": 0.1},
            "failsafe": {"set": ["remote_id_unhealthy", "global_position_invalid"], "age": 0.1},
            "ekf": {"cs_tilt_align": True, "cs_yaw_align": True, "cs_ev_pos": True, "cs_ev_vel": True, "cs_ev_yaw": True, "cs_rng_hgt": True, "age": 0.1},
            "battery": {"connected": True, "cell_count": 4, "voltage_v": 16.5, "current_a": 1.2, "remaining": 0.95, "age": 0.1},
            "rc": {"age": 0.1, "valid": True, "data_source": 1, "throttle": -1.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "rng": {"dist_bottom": 0.12, "dist_bottom_valid": True, "age": 0.1},
            "land": {"landed": True, "age": 0.1},
            "esc": {"age": 0.1, "max_c": 42.0, "max_idx": 1, "temps_c": [42, 41, 40, 41], "edt_suspect": False, "edt_v_ratio": 1.0, "warn": "ok"},
        }}}
        old_get = pf.http_get
        try:
            pf.http_get = lambda path, timeout=3: (fl, "mock")
            rows = {r["name"]: r for r in pf.fc_dds_checks()}
        finally:
            pf.http_get = old_get
        self.assertEqual(rows["FC failsafe flags"]["level"], "ok")
        self.assertEqual(rows["ESCs (DDS)"]["level"], "ok")
        self.assertIn("Offboard / Autonomy", rows)

    def test_motor_test_bdshot_rpm_and_current_fallback(self):
        import preflight as pf
        # 1) Exact 2026-12-16 real bench case: patched AM32 BDShot300 ESCs with negative Jetson-rail delta_a
        res_real = [
            {"motor": 1, "delta_a": -4.52, "rpm": 3600, "temp_c": 45.0, "ack": [0, 0], "ok_ack": True},
            {"motor": 2, "delta_a": -0.39, "rpm": 3471, "temp_c": 39.0, "ack": [0, 0], "ok_ack": True},
            {"motor": 3, "delta_a": 0.12, "rpm": 3385, "temp_c": 30.0, "ack": [0, 0], "ok_ack": True},
            {"motor": 4, "delta_a": 0.21, "rpm": 3442, "temp_c": 42.0, "ack": [0, 0], "ok_ack": True},
        ]
        passed, summary = pf.evaluate_motor_test_results(res_real)
        self.assertTrue(passed, "BDShot symmetric RPM test should pass despite negative delta_a: %s" % summary)
        self.assertNotIn("BAD", summary)
        self.assertIn("3600 rpm", summary)
        self.assertIn("-4.52 A", summary)

        # 2) Dead/slow motor on BDShot must still FAIL with BAD(rpm)
        res_bad_rpm = [
            {"motor": 1, "delta_a": 0.15, "rpm": 3500, "temp_c": 40.0, "ack": [0], "ok_ack": True},
            {"motor": 2, "delta_a": 0.15, "rpm": 0, "temp_c": 40.0, "ack": [0], "ok_ack": True},
            {"motor": 3, "delta_a": 0.15, "rpm": 3450, "temp_c": 40.0, "ack": [0], "ok_ack": True},
            {"motor": 4, "delta_a": 0.15, "rpm": 3480, "temp_c": 40.0, "ack": [0], "ok_ack": True},
        ]
        passed_b, summary_b = pf.evaluate_motor_test_results(res_bad_rpm)
        self.assertFalse(passed_b)
        self.assertIn("BAD(rpm)", summary_b)

        # 3) Non-BDShot fallback (no RPM) requires delta_a >= 0.08 A
        res_no_rpm_ok = [
            {"motor": i + 1, "delta_a": 0.12, "rpm": None, "temp_c": None, "ack": [0], "ok_ack": True}
            for i in range(4)
        ]
        self.assertTrue(pf.evaluate_motor_test_results(res_no_rpm_ok)[0])

        res_no_rpm_bad = [
            {"motor": 1, "delta_a": 0.02, "rpm": None, "temp_c": None, "ack": [0], "ok_ack": True},
            {"motor": 2, "delta_a": 0.12, "rpm": None, "temp_c": None, "ack": [0], "ok_ack": True},
            {"motor": 3, "delta_a": 0.12, "rpm": None, "temp_c": None, "ack": [0], "ok_ack": True},
            {"motor": 4, "delta_a": 0.12, "rpm": None, "temp_c": None, "ack": [0], "ok_ack": True},
        ]
        passed_nr, summary_nr = pf.evaluate_motor_test_results(res_no_rpm_bad)
        self.assertFalse(passed_nr)
        self.assertIn("M1 +0.02 A BAD", summary_nr)

    def test_flight_console_headless_qt_render(self):
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["FLIGHT_NO_AUTO_AP"] = "1"
        script = r"""
import os, shutil, sys, tempfile, time
sys.path.insert(0, %r)
import preflight as pf
td = tempfile.mkdtemp(prefix="fc_qt_test_")
pf.SESS_DIR = td
from PyQt5 import QtWidgets
import flight_console as fc_mod

# Prevent background network/video threads & speech subprocesses during unit test
for cls in (fc_mod.FrameSource, fc_mod.Poller, fc_mod.IrPoller, fc_mod.FlightPoller):
    cls.start = lambda self: None
fc_mod.say = lambda *a, **kw: None

app = QtWidgets.QApplication([])
win = fc_mod.Main()
win.timer.stop()
win.st = {"vio_running": True}
try:
    now = time.time()
    fc_suspect = {
        "status": {"arming_state": 2, "nav_state": 14, "pre_flight_checks_pass": True, "failsafe": False, "age": 0.1},
        "battery": {"connected": True, "cell_count": 4, "voltage_v": 14.2, "current_a": 21.0, "remaining": 0.25, "age": 0.1},
        "rng": {"dist_bottom": 1.1, "dist_bottom_valid": True, "age": 0.1},
        "ekf": {"cs_ev_pos": True, "cs_ev_vel": True, "cs_ev_yaw": True, "cs_rng_hgt": True, "age": 0.1},
        "esc": {"age": 0.1, "max_c": 111.0, "max_idx": 1, "temps_c": [111.0, 103.0, 97.0, 106.0], "edt_suspect": True, "edt_v_ratio": 1.43, "warn": "suspect"},
    }
    d1 = {
        "running": True,
        "jetson_clock_s": now - 120.0,
        "vio_px4": {
            "age": 0.05, "source": "lidar", "rate_hz": 10.0, "ekf_pos": [1.2, -0.5, -1.1],
            "ekf_vel": [0.2, 0.0, 0.0], "att_deg": [1.0, -2.0, 45.0], "reanchors": 2,
            "belly": {"on": True, "why": "ok", "nin": 120, "v": [0.2, 0.0]},
            "self_map": {"state": "ready", "builds": 3, "scans": 120},
            "fc": fc_suspect,
        },
        "offboard": {
            "t": now, "age": 0.1, "state": "mission", "active_mode": "mission", "dry_run": False,
            "ready": {"ok": True, "failures": []},
            "mission": {"name": "demo", "phase": "transit", "task_idx": 1, "task_count": 3,
                        "waypoints_ned": [[0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [2.0, 2.0, -1.0]]},
            "rth": {"phase": "idle"},
        },
        "obstacles": {"age": 0.1, "bins": [801]*72, "inc_deg": 5.0, "min_cm": 110, "min_deg": 15, "max_gap_ms": 120.0, "rate_hz": 9.7},
    }
    b_txt, b_lvl = win._battery(fc_suspect, True)
    assert "3.55/c" in b_txt, f"bad battery text: {b_txt}"
    assert b_lvl == "fail", f"expected fail for 3.55 V/c armed, got {b_lvl}"

    # Verify _bat_current_str: disarmed MUST ignore stale 22.5 A current_average_a and use current_filt_a;
    # armed shows current_filt_a + (avg 20.5 A)
    bat_dis = {"current_a": 7.9, "current_filt_a": 2.13, "current_average_a": 22.5}
    s_dis = win._bat_current_str(bat_dis, armed=False)
    assert s_dis == "2.13 A", f"disarmed current should not show stale 22.5 A avg: {s_dis}"
    bat_air = {"current_a": 54.0, "current_filt_a": 20.34, "current_average_a": 20.47}
    s_air = win._bat_current_str(bat_air, armed=True)
    assert "20.34 A" in s_air and "avg 20.5 A" in s_air, f"armed current formatting bad: {s_air}"

    e_txt, e_lvl, e_alm = win._esc_hud(fc_suspect)
    assert e_txt == "ESC 111C?" and e_lvl == "info" and e_alm is None, f"AM32 drift bad: {e_txt} {e_lvl} {e_alm}"

    fc_hot = dict(fc_suspect)
    fc_hot["esc"] = {"age": 0.1, "max_c": 102.0, "max_idx": 2, "temps_c": [90, 102, 88, 91], "edt_suspect": False, "edt_v_ratio": 1.0, "warn": "crit"}
    e2_txt, e2_lvl, e2_alm = win._esc_hud(fc_hot)
    assert e2_lvl == "fail" and e2_alm is not None and e2_alm[1] == "fail", f"Real overheat bad: {e2_txt} {e2_lvl} {e2_alm}"

    win.resize(1280, 800)
    win.show()
    win.on_flight(d1)
    win.tick()
    warns = [w[0] for w in win._warnings()]
    assert any("CLOCK" in w.upper() for w in warns), f"Expected Jetson clock warning, got {warns}"
    assert not any("ESC" in w.upper() for w in warns), f"AM32 drift raised warning banner: {warns}"
    assert len(win.map.waypoints) == 3, f"Waypoints not loaded into MapModel: {win.map.waypoints}"
    app.processEvents()
    pix = win.grab()
    assert pix.width() > 0 and pix.height() > 0
    # Verify Auto-Map default dropdown & HUD rendering
    assert fc_mod.DEFAULT_LIDAR_MAP == "auto", f"DEFAULT_LIDAR_MAP={fc_mod.DEFAULT_LIDAR_MAP}"
    win._sync_lidar_maps({"lidar_maps": ["room_a.npz", "auto_map_20261216.npz"], "vio_running": False})
    assert win.lidar_map.currentText() == "auto", f"dropdown default not auto: {win.lidar_map.currentText()}"
    d_am = dict(d1)
    d_am["vio_px4"] = dict(d1["vio_px4"], auto_map={
        "mode": "auto", "status": "matched", "active_map": "room_a.npz",
        "candidates_checked": 2, "match_score": 0.92, "updates": 1, "info": "matched room_a.npz",
    })
    win._t_labels = 0.0
    win.on_flight(d_am)
    win.tick()
    assert "room_a.npz" in win.lbl["auto_map"].text() and "+1 upd" in win.lbl["auto_map"].text(), win.lbl["auto_map"].text()
    app.processEvents()
    pix_am = win.grab()
    assert pix_am.width() > 0 and pix_am.height() > 0
    # Also verify real overheat paints warning banner without raising
    d2 = dict(d1)
    d2["vio_px4"] = dict(d1["vio_px4"], fc=fc_hot)
    win.on_flight(d2)
    win.tick()
    warns2 = [w[0] for w in win._warnings()]
    assert any("ESC HOT" in w for w in warns2), f"Expected ESC HOT banner for real overheat, got {warns2}"
    app.processEvents()
    pix2 = win.grab()
    assert pix2.width() > 0 and pix2.height() > 0
    print("QT_HEADLESS_OK", flush=True)
finally:
    try: win.slog.f.close()
    except Exception: pass
    shutil.rmtree(td, ignore_errors=True)
""" % LAPTOP_DIR
        p = subprocess.run([sys.executable, "-c", script], env=env,
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, "Headless Qt failed:\nSTDOUT:\n%s\nSTDERR:\n%s" % (p.stdout, p.stderr))
        self.assertIn("QT_HEADLESS_OK", p.stdout)


class TestNanoCpuOpt(unittest.TestCase):
    def test_rs_ir_pub_tonemap_roi_stats_and_image_buf_exact(self):
        import cv2
        import rs_ir_pub as rip

        rng = np.random.default_rng(123)
        roi = rip.parse_roi("0.10,0.25,0.90,0.875", 640, 480)
        x0, y0, x1, y1 = roi

        # 1) Exact roi_stats match vs reference np.median / np.mean
        for _ in range(10):
            im = rng.integers(0, 256, size=(480, 640), dtype=np.uint8)
            p50, sat, mean = rip.roi_stats(im, roi)
            sub = im[y0:y1:4, x0:x1:4]
            self.assertEqual(p50, float(np.median(sub)))
            self.assertAlmostEqual(sat, float((sub >= 250).mean()), places=12)
            self.assertAlmostEqual(mean, float(im[::4, ::4].mean()), places=9)

        # 2) Bit-for-bit ToneMapper.process match (clean, 1/4-scale ring-median + Gaussian feathered glare,
        #    fractional thr, clahe=0, dst=None vs dst=view)
        k_inner_q = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_ring_q = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        def ref_process(tm_obj, img_u8, lut):
            out = cv2.LUT(img_u8, lut)
            if tm_obj._clahe is not None:
                out = tm_obj._clahe.apply(out)
            if 0.0 < tm_obj.glare_thr <= 255.0 and int(img_u8.max()) >= tm_obj.glare_thr:
                glare_m = img_u8 >= tm_obj.glare_thr
                n_glare = int(np.count_nonzero(glare_m))
                if 0 < n_glare < int(0.25 * img_u8.size):
                    h, w = img_u8.shape[:2]
                    ys = np.flatnonzero(glare_m.any(axis=1))
                    xs = np.flatnonzero(glare_m.any(axis=0))
                    ry0, ry1 = max(0, int(ys[0]) - 40), min(h, int(ys[-1]) + 41)
                    rx0, rx1 = max(0, int(xs[0]) - 40), min(w, int(xs[-1]) + 41)
                    gm_roi = glare_m[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
                    o_roi = out[ry0:ry1, rx0:rx1]
                    rh, rw = gm_roi.shape[:2]
                    sh, sw = max(4, (rh + 3) // 4), max(4, (rw + 3) // 4)
                    g_sm = cv2.resize(gm_roi, (sw, sh), interpolation=cv2.INTER_AREA)
                    _, g_sm = cv2.threshold(g_sm, 0, 255, cv2.THRESH_BINARY)
                    in_sm = cv2.dilate(g_sm, k_inner_q)
                    out_sm = cv2.dilate(in_sm, k_ring_q)
                    ring_sm = (out_sm > 0) & (in_sm == 0)
                    o_sm = cv2.resize(o_roi, (sw, sh), interpolation=cv2.INTER_NEAREST)
                    fill_val = int(np.median(o_sm[ring_sm])) if ring_sm.any() else 128
                    a_sm = cv2.GaussianBlur(in_sm, (7, 7), 1.75)
                    a_u8 = cv2.resize(a_sm, (rw, rh), interpolation=cv2.INTER_LINEAR)
                    nz = a_u8 > 0
                    if nz.any():
                        av = a_u8[nz].astype(np.uint16)
                        ov = o_roi[nz].astype(np.uint16)
                        o_roi[nz] = ((ov * (255 - av) + fill_val * av + 127) // 255).astype(np.uint8)
            return out

        clean = np.clip(rng.normal(85, 25, size=(480, 640)), 18, 220).astype(np.uint8)
        glare = clean.copy()
        glare[20:60, 260:380] = 252
        glare[15:40, 50:110] = 231
        for clahe_c, gthr in ((1.2, 230.0), (1.2, 230.5), (0.0, 230.0), (1.2, 0.0)):
            tm = rip.ToneMapper(c=8.0, headroom=16.0, clahe_clip=clahe_c, glare_thr=gthr)
            lut = tm.lut(85.0, 12000.0, 64.0)
            for im in (clean, glare):
                ref = ref_process(tm, im, lut)
                got = tm.process(im, lut)
                self.assertTrue(np.array_equal(ref, got), "ToneMapper mismatch clahe=%s thr=%s" % (clahe_c, gthr))
            # Value semantics: calling process(dst=None) twice must not alias the first output
            o1 = tm.process(clean, lut)
            o1_copy = o1.copy()
            o2 = tm.process(glare, lut)
            self.assertTrue(np.array_equal(o1, o1_copy))
            self.assertFalse(np.array_equal(o1, o2))

        # 3) _ImageBuf zero-copy dst write & fill_from (mono8 + 16UC1 + resize)
        class FakeStamp(object):
            def __init__(self):
                self.sec = 0
                self.nanosec = 0

        class FakeHeader(object):
            def __init__(self):
                self.stamp = FakeStamp()
                self.frame_id = ""

        class FakeImage(object):
            def __init__(self):
                self.header = FakeHeader()
                self.height = self.width = self.step = 0
                self.encoding = ""
                self._data = None

            @property
            def data(self):
                return self._data

            @data.setter
            def data(self, value):
                import array as _arr
                # Mirror ROS 2 Jazzy's Image.data setter which copies into a fresh array('B')
                self._data = _arr.array("B", value)

        tm = rip.ToneMapper(c=8.0, headroom=16.0, clahe_clip=1.2, glare_thr=230.0)
        lut = tm.lut(85.0, 12000.0, 64.0)
        ib = rip._ImageBuf(FakeImage, 640, 480, "camera_infra1_optical_frame", "mono8", 1)
        tm.process(glare, lut, dst=ib.view)
        msg = ib.stamp(1765860000.25)
        self.assertEqual(msg.header.stamp.sec, 1765860000)
        self.assertEqual(msg.header.stamp.nanosec, 250000000)
        self.assertEqual(bytes(msg.data), ref_process(tm, glare, lut).tobytes())

        depth = rng.integers(0, 6000, size=(480, 640), dtype=np.uint16)
        ib_d = rip._ImageBuf(FakeImage, 640, 480, "camera_infra1_optical_frame", "16UC1", 2)
        msg_d = ib_d.fill_from(depth, 1765860001.5, 640, 480)
        self.assertEqual(bytes(msg_d.data), depth.tobytes())
        # Dynamic resize check
        ib_d.ensure(320, 240)
        self.assertEqual((ib_d.msg.width, ib_d.msg.height, ib_d.msg.step), (320, 240, 640))

    def test_belly_flow_rays_and_tracker_exact_and_clock_jump(self):
        import cv2
        import belly_flow as bf

        # 1) Trig-free rays_xy matches exact atan2/cos/sin formula (including exact center & >70 deg edge)
        pts = np.array([
            [319.5, 179.5],  # exact optical center (r == 0)
            [320.0, 180.0],
            [100.0, 80.0],
            [590.0, 310.0],
            [0.0, 0.0],      # corner near/past 70 deg
            [639.0, 359.0],
        ], dtype=np.float64)
        got_xy, got_ok = bf.rays_xy(pts, 640, 360)
        f = (640 / 2.0) / math.radians(75)
        dx, dy = pts[:, 0] - (640 / 2.0 - 0.5), pts[:, 1] - (360 / 2.0 - 0.5)
        th = np.hypot(dx, dy) / f
        az = np.arctan2(dy, dx)
        ref_ok = th < math.radians(70)
        t = np.tan(np.minimum(th, math.radians(70)))
        ref_xy = np.stack([t * np.cos(az), t * np.sin(az)], 1)
        self.assertTrue(np.array_equal(got_ok, ref_ok))
        self.assertTrue(np.allclose(got_xy, ref_xy, atol=1e-12))

        # 2) Tracker tracks textured moving floor & handles backward clock jump cleanly
        cv2.setNumThreads(1)
        rng = np.random.default_rng(9)
        canvas = np.clip(rng.normal(128, 30, size=(500, 800)), 0, 255).astype(np.uint8)
        for y in range(0, 500, 32):
            cv2.line(canvas, (0, y), (800, y), 40, 2)
        for x in range(0, 800, 32):
            cv2.line(canvas, (x, 0), (x, 500), 40, 2)
        for _ in range(300):
            cv2.circle(canvas, (int(rng.integers(10, 790)), int(rng.integers(10, 490))), 3, 230, -1)

        tr = bf.Tracker(640, 360)
        dx0, dy0, dyaw0, nin0 = tr.step(canvas[50:410, 60:700], 10.0)
        self.assertTrue(math.isnan(dx0) and nin0 == 0)
        tracked_n = 0
        for i in range(1, 16):
            # Shift window +4 px/frame in x, +2 px/frame in y (planar crop under 150-deg fisheye -> central inliers)
            fr = canvas[50 + 2 * i:410 + 2 * i, 60 + 4 * i:700 + 4 * i]
            # Simulate a backward clock jump on frame 10 -> keyframe must still renew cleanly
            ts = 10.0 + i / 15.0 if i < 10 else 2.0 + (i - 10) / 15.0
            dx_, dy_, dyaw_, nin_ = tr.step(fr, ts)
            self.assertTrue(math.isfinite(dx_) and math.isfinite(dy_) and math.isfinite(dyaw_))
            self.assertGreaterEqual(nin_, 20)
            self.assertGreater(dx_, 0.0)  # consistent +x floor translation sign
            self.assertGreater(dy_, 0.0)  # consistent +y floor translation sign
            self.assertLess(abs(math.degrees(dyaw_)), 1.0)
            if i == 10:
                self.assertEqual(tr.key_t, 2.0, "backward clock jump did not trigger keyframe renewal")
            tracked_n += 1
        self.assertEqual(tracked_n, 15)


class TestRealFlightReports(unittest.TestCase):
    DATA_ROOT = "/home/neifui/Desktop/jetson/data_bench"

    def test_dec14_15_flight_reports(self):
        if not os.path.isdir(self.DATA_ROOT):
            self.skipTest("data_bench not available on this host")
        import flight_report as fr

        # 1) log0 crash
        r0 = fr.analyze_flight(
            os.path.join(self.DATA_ROOT, "fclog/fc_20261214/log0_20000101_070532.ulg"),
            os.path.join(self.DATA_ROOT, "flight_sessions/20261214_171519/console.jsonl"),
        )
        self.assertEqual(r0["ekf"]["resets"]["xy"], 5)
        self.assertGreater(r0["control"]["asymmetric_sat_samples"], 50)
        self.assertGreater(r0["control"]["max_tilt_deg"], 50.0)
        self.assertGreater(r0["ev"]["max_gap_ms"], 1000.0)

        # 2) sess229 clean flight + clock skew + yaw trim
        r229 = fr.analyze_flight(
            os.path.join(self.DATA_ROOT, "fclog/fc_20261214/sess229_log100.ulg"),
            os.path.join(self.DATA_ROOT, "flight_sessions/20261214_203256/console.jsonl"),
        )
        self.assertEqual(r229["ekf"]["resets"]["xy"], 2)
        self.assertLess(r229["console"]["jetson_clock_skew_s"], -100000.0)
        self.assertGreater(r229["ev"]["max_gap_ms"], 1900.0)

        # 3) log13 AM32 EDT drift + BAT1_A_PER_V + FC CPU
        r13 = fr.analyze_flight(
            os.path.join(self.DATA_ROOT, "fclog/fc_20261215/log13_20000101_070700.ulg"),
            os.path.join(self.DATA_ROOT, "flight_sessions/20261215_183633/console.jsonl"),
        )
        self.assertEqual(r13["ekf"]["resets"]["xy"], 1)
        self.assertEqual(r13["esc"]["verdict"], "AM32_EDT_DRIFT_SUSPECT")
        self.assertTrue(r13["esc"]["edt_suspect"])
        self.assertGreaterEqual(r13["cpu"]["load_p95_pct"], 75.0)
        self.assertLess(r13["battery"]["hover_i_med_a"], 10.0)

        # 4) log17 (2026-12-16): patched AM32 ESCs clean (OK, 89 C, 0.00 V), old stack Build #1 1796 ms gap
        p17 = os.path.join(self.DATA_ROOT, "fclog/fc_20261216/log17_20000101_070604.ulg")
        c17 = os.path.join(self.DATA_ROOT, "flight_sessions/20261216_120847/console.jsonl")
        if os.path.exists(p17):
            r17 = fr.analyze_flight(p17, c17 if os.path.exists(c17) else None)
            self.assertEqual(r17["esc"]["verdict"], "OK")
            self.assertFalse(r17["esc"]["edt_suspect"])
            self.assertAlmostEqual(r17["esc"]["max_temp_c"], 89.0, delta=0.5)
            self.assertGreater(r17["ev"]["max_gap_ms"], 1700.0)
            self.assertGreaterEqual(r17["cpu"]["load_p95_pct"], 75.0)


class TestAutoFlightLog(unittest.TestCase):
    def test_detect_flight_state(self):
        import bench_ctl as bc
        t = 1000.0
        self.assertEqual(bc.detect_flight_state(None, now=t), ("unknown", ""))
        self.assertEqual(bc.detect_flight_state({"t": t - 5.0, "fc": {"status": {"age": 0.1, "arming_state": 2}}}, now=t), ("unknown", ""))
        self.assertEqual(bc.detect_flight_state({"t": t - 0.1, "fc": {"status": {"age": 0.2, "arming_state": 2}}}, now=t), ("flying", "armed"))
        self.assertEqual(
            bc.detect_flight_state(
                {"t": t - 0.1, "fc": {"status": {"age": 0.2, "arming_state": 1},
                                      "rng": {"age": 0.1, "dist_bottom_valid": True, "dist_bottom": 1.2}}},
                now=t,
            ),
            ("disarmed", "disarmed"),
        )
        self.assertEqual(
            bc.detect_flight_state(
                {"t": t - 0.1, "fc": {"status": {"age": 5.0, "arming_state": 1},
                                      "rng": {"age": 0.1, "dist_bottom_valid": True, "dist_bottom": 0.85}}},
                now=t,
            ),
            ("flying", "airborne"),
        )

    def test_recorder_auto_start_stop_and_override(self):
        import bench_ctl as bc
        rec = bc.Recorder()
        started = []
        stopped = []

        class _FakeProc:
            def __init__(self):
                self._alive = True

            def poll(self):
                return None if self._alive else 0

        def fake_start(max_s, images=False, auto=False, reason=None):
            rec.proc = _FakeProc()
            rec.t0 = time.time()
            rec.name = "rec_fake"
            rec.max_s = max_s
            rec.auto_started = bool(auto)
            rec._auto_disarmed_since = None
            started.append((max_s, images, auto, reason))
            return True, rec.name

        def fake_stop(reason="button"):
            was_auto = rec.auto_started
            rec.auto_started = False
            rec._auto_disarmed_since = None
            if reason == "button" and was_auto:
                rec._auto_suppressed = True
            rec.proc = None
            stopped.append(reason)
            return True, {"name": "rec_fake", "stop": reason}

        rec.start = fake_start
        rec.stop = fake_stop

        t = 2000.0
        vp_armed = {"t": t, "fc": {"status": {"age": 0.1, "arming_state": 2}}}
        vp_dis = {"t": t, "fc": {"status": {"age": 0.1, "arming_state": 1}}}
        # Bench mode does not auto-start
        self.assertEqual(rec.step_auto_log(True, {"mode": "bench"}, vp_armed, now=t), "noop")
        self.assertEqual(len(started), 0)
        # Flight mode + armed auto-starts with 600 s max, no IR
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, vp_armed, now=t), "started")
        self.assertEqual(started[-1], (600, False, True, "armed"))
        self.assertTrue(rec.status()["auto_started"])
        # Disarm < 8 s does not stop yet
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 1.0, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 1.0), "noop")
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 7.5, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 7.5), "noop")
        self.assertEqual(len(stopped), 0)
        # At >= 8 s disarmed, auto-stops cleanly
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 9.1, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 9.1), "stopped")
        self.assertEqual(stopped[-1], "auto: disarmed")
        # Manual stop while armed suppresses restart until disarm
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 10.0, "fc": {"status": {"age": 0.1, "arming_state": 2}}}, now=t + 10.0), "started")
        rec.stop("button")
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 11.0, "fc": {"status": {"age": 0.1, "arming_state": 2}}}, now=t + 11.0), "noop")
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 12.0, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 12.0), "noop")
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 13.0, "fc": {"status": {"age": 0.1, "arming_state": 2}}}, now=t + 13.0), "started")
        # Manual recording is never auto-stopped on disarm
        rec.stop("button")
        rec.start(600, images=False, auto=False)
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 20.0, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 20.0), "noop")
        self.assertEqual(rec.step_auto_log(True, {"mode": "flight"}, {"t": t + 35.0, "fc": {"status": {"age": 0.1, "arming_state": 1}}}, now=t + 35.0), "noop")
        self.assertTrue(rec.active())


class TestDriftAndSelfHitFixes(unittest.TestCase):
    def test_lidar_rmin_clears_frame_self_hits(self):
        import obstacle_px4 as ox
        # 360 rays (1 deg), mostly 3.0 m walls, with 0.13-0.24 m self-hits at 110-115 deg and real 0.45 m wall at 0 deg
        r = np.full(360, 3.0, dtype=np.float64)
        r[110:116] = [0.12, 0.13, 0.14, 0.18, 0.22, 0.24]
        r[0:5] = 0.45
        b_old = ox.lidar_bins(r, 0.0, math.radians(1.0), 0.0, 0.0, 1.15, rmin=0.15, kth=3)
        b_new = ox.lidar_bins(r, 0.0, math.radians(1.0), 0.0, 0.0, 1.15, rmin=0.32, kth=3)
        self.assertLess(int(np.min(b_old[b_old < ox.CLEAR])), 30)
        self.assertGreaterEqual(int(np.min(b_new[b_new < ox.CLEAR])), 44)
        self.assertLessEqual(int(np.min(b_new[b_new < ox.CLEAR])), 46)

    def test_hover_calm_suppresses_relock_rubberband_and_climb_jump(self):
        import pos_supervisor as ps
        sup = ps.PositionSupervisor(rate_hz=10.0)
        self.assertAlmostEqual(sup.pos_std_vio, 0.35, places=3)
        t = 100.0
        q0 = (1.0, 0.0, 0.0, 0.0)
        # Seed steady EKF & lidar lock at (0, 0)
        for i in range(5):
            ti = t + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        # Inject 0.60 m unpaid relock offset while hovering hands-off (sticks centred, speed=0)
        sup.corr_xy = [0.60, 0.0]
        c0 = math.hypot(*sup.corr_xy)
        for i in range(10):
            ti = t + 0.5 + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.60, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        c_hover = math.hypot(*sup.corr_xy)
        # Over 1.0 s hands-off hover, corr_xy drained <= 0.025 m (not 0.36 m!)
        self.assertLess(c0 - c_hover, 0.025)
        # Now pilot moves sticks -> corr_xy drains quickly (> 0.20 m over 1.0 s)
        for i in range(10):
            ti = t + 1.5 + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.1, 0.4, 0.0, 0.0, hagl=1.1, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.5, 0.0)
            sup.on_lidar_fix(ti, (0.60, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        c_moved = math.hypot(*sup.corr_xy)
        self.assertGreater(c_hover - c_moved, 0.20)
        # Rising-edge hover_calm absorbs open innovation back into corr_xy (no post-stop rubber-band)
        # while auto_nav=True (OFFBOARD/RTH) bypasses hover_calm so autonomy converges to exact map home.
        sup.corr_xy = [0.50, 0.0]
        ti_stop = t + 2.5
        sup.on_ekf_att(ti_stop, q0)
        sup.on_ekf_lpos(ti_stop, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True)
        sup.on_rc(ti_stop, 0.0, 0.0, 0.0)
        sup.on_lidar_fix(ti_stop, (0.60, 0.0, 0.0), 3, 0.90, 80, now=ti_stop)
        out_stop = sup.step(ti_stop)
        self.assertIsNotNone(out_stop)
        self.assertLess(abs(out_stop["pos"][0]), 0.01)
        sup.auto_nav = True
        c_before_auto = math.hypot(*sup.corr_xy)
        for i in range(10):
            ti = t + 2.6 + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.60, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        self.assertGreater(c_before_auto - math.hypot(*sup.corr_xy), 0.20)
        # Sudden 0.25 m vertical-climb lidar step (under lidar_max_step) while hovering hands-off stays <= 0.02 m lead
        sup2 = ps.PositionSupervisor(rate_hz=10.0)
        for i in range(4):
            ti = t + i * 0.1
            sup2.on_ekf_att(ti, q0)
            sup2.on_ekf_lpos(ti, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup2.on_rc(ti, 0.0, 0.0, 0.0)
            st = sup2.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            self.assertEqual(st, ("init_wait", "init")[i] if i < 2 else "ok")
            sup2.step(ti)
        ti2 = t + 0.4
        sup2.on_ekf_att(ti2, q0)
        sup2.on_ekf_lpos(ti2, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
        sup2.on_rc(ti2, 0.0, 0.0, 0.0)
        self.assertEqual(sup2.on_lidar_fix(ti2, (0.25, 0.0, 0.0), 3, 0.90, 80, now=ti2), "ok")
        out = sup2.step(ti2)
        self.assertIsNotNone(out)
        self.assertLess(abs(out["pos"][0]), 0.02)
        self.assertGreater(abs(sup2.corr_xy[0]), 0.23)

    def test_extend_grid_origin_alignment_prevents_occ_shrunk(self):
        import pos_supervisor as ps
        from scan_loc import GridMap
        # Build dense room walls with adjacent occupied cells
        xs = np.linspace(-2.0, 2.0, 81)
        walls = np.vstack([
            np.column_stack([xs, np.full_like(xs, -2.0)]),
            np.column_stack([xs, np.full_like(xs,  2.0)]),
            np.column_stack([np.full_like(xs, -2.0), xs]),
            np.column_stack([np.full_like(xs,  2.0), xs]),
        ])
        pts0 = np.repeat(walls, 3, axis=0)
        g0 = GridMap.build(pts0, res=0.05, min_hits=2)
        orig_occ = int(g0.occ.sum())
        old_pts = ps._extract_grid_occ_points(g0)
        # New scans shift min_x by half a cell (-0.025 m) + extend one wall by 1 m
        xs_new = np.linspace(-2.025, 3.0, 40)
        new_pts = np.repeat(np.column_stack([xs_new, np.full_like(xs_new, -2.025)]), 3, axis=0)
        res = ps._worker_extend_grid(old_pts, new_pts, np.zeros((2, 4)), res=0.05, min_hits=2,
                                     save_path=None, orig_occ_count=orig_occ, old_origin=g0.origin)
        self.assertTrue(res.get("ok"), "extend failed: %s" % res)
        self.assertGreater(res["occ_count"], orig_occ)

    def test_automap_probe_gates_clear_stale_and_early_exit(self):
        import pos_supervisor as ps
        from scan_loc import GridMap
        with tempfile.TemporaryDirectory() as td:
            # Build 2 distinct rooms (newest = room1 matching our hover probes, older = room2)
            xs = np.linspace(-2.5, 2.5, 101)
            w1 = np.vstack([
                np.column_stack([xs, np.full_like(xs, -2.0)]),
                np.column_stack([xs, np.full_like(xs,  2.5)]),
                np.column_stack([np.full_like(xs, -2.5), np.linspace(-2.0, 2.5, 101)]),
                np.column_stack([np.full_like(xs,  2.5), np.linspace(-2.0, 2.5, 101)]),
                np.column_stack([np.full(80, 1.0), np.linspace(-1.2, 2.5, 80)]),  # a bare rectangle fits turned by 180 deg
            ])
            w2 = np.vstack([
                np.column_stack([xs, np.full_like(xs, -4.0)]),
                np.column_stack([xs, np.full_like(xs,  4.0)]),
                np.column_stack([np.full_like(xs, -1.5), np.linspace(-4.0, 4.0, 101)]),
                np.column_stack([np.full_like(xs,  1.5), np.linspace(-4.0, 4.0, 101)]),
            ])
            p2 = os.path.join(td, "older_room.npz")
            p1 = os.path.join(td, "newest_room.npz")
            g2 = GridMap.build(np.repeat(w2, 3, axis=0), res=0.05, min_hits=2)
            g1 = GridMap.build(np.repeat(w1, 3, axis=0), res=0.05, min_hits=2)
            ps._atomic_save_grid(g2, p2, poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
            os.utime(p2, (1000.0, 1000.0))
            ps._atomic_save_grid(g1, p1, poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
            os.utime(p1, (2000.0, 2000.0))

            am = ps.AutoMap(mode="auto", map_dir=td, probe_scans=4, probe_dt=0.3, max_search_attempts=2)
            self.assertEqual(os.path.basename(am.candidates[0]), "newest_room.npz")
            # Low altitude (0.55 m < 0.75 m) and fast climb (|vz|=0.50 > 0.30) must be rejected
            ek_low = (0.0, 0.0, -0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55)
            ek_climb = (0.0, 0.0, -1.0, 0.0, 0.0, -0.50, 0.0, 0.0, 0.0, 1.0)
            ek_ok = (0.0, 0.0, -1.1, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.1)
            self.assertFalse(am.add_probe(10.0, w1[::4].astype(np.float32), ek_low))
            self.assertFalse(am.add_probe(10.5, w1[::4].astype(np.float32), ek_climb))
            self.assertEqual(len(am._probes), 0)

            # Failed attempt #1 (wrong geometry) must clear _probes so attempt #2 never reuses stale scans
            wrong_scan = (w1[::4] * 0.45 + np.array([0.8, -0.6])).astype(np.float32)
            for i in range(4):
                self.assertTrue(am.add_probe(20.0 + i * 0.5, wrong_scan, ek_ok))
            matched1, _, _r1 = am.run_match(worker=None)
            self.assertFalse(matched1, am.info + str({k: v for k, v in _r1.items() if k in ("path", "sota_score", "margin", "pose0", "n_pts", "mean_polar_conflict")}))
            self.assertEqual(len(am._probes), 0)

            # 4 fresh steady hover scans from room 1. Both maps are searched: they are equally full, so either could win
            for i in range(4):
                self.assertTrue(am.add_probe(35.0 + i * 0.5, w1[::4].astype(np.float32), ek_ok))
            self.assertTrue(am.probe_ready(37.0))
            matched2, g_hit, res2 = am.run_match(worker=None)
            self.assertTrue(matched2 and g_hit is not None, f"expected match on attempt #2: {res2}")
            self.assertEqual(am.active_map, "newest_room.npz")
            self.assertEqual(res2.get("candidates_checked"), 2)

    def test_vio_velocity_fallback_frame_and_lead_clamp(self):
        """Fix 1 (log25): OpenVINS velocity fallback rotates NED->FRD, checks features, and clamps lead."""
        import pos_supervisor as ps
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True, vio_vel_fallback=True)
        yaw = math.pi / 2.0  # nose pointing East (+Y_ned)
        q_wxyz = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
        q_xyzw = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
        # Fly East at +0.60 m/s (body forward = +0.60, right = 0.0)
        for k in range(40):
            t = 1.0 + k * 0.05
            ey = 0.60 * (t - 1.0)
            sup.on_ekf_att(t, q_wxyz)
            sup.on_ekf_lpos(t, 0.0, ey, -1.2, 0.0, 0.60, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
            sup.on_features("msckf", 16, t)
            sup.on_vio_pose(t, (0.0, ey, -1.2), q_xyzw, None, t, prealigned_ned=True)
        t_now = 1.0 + 39 * 0.05
        out = sup.step(t_now)
        self.assertIsNotNone(out)
        bv = sup.vio_velocity(t_now)
        self.assertIsNotNone(bv)
        vel, var = bv
        self.assertAlmostEqual(vel[0], 0.60, delta=0.05)  # East -> body forward
        self.assertAlmostEqual(vel[1], 0.00, delta=0.05)
        self.assertAlmostEqual(var[2], 100.0, delta=1e-6)
        # Low features must suppress VIO velocity fallback
        sup.on_features("msckf", 4, t_now)
        self.assertIsNone(sup.vio_velocity(t_now))
        sup.on_features("msckf", 16, t_now)
        # Large disagreement when EKF is NOT suspect must withhold velocity (protects healthy EKF)
        sup.ekf_vel = [0.0, -0.50, 0.0]  # diff = 1.10 m/s > 0.55 m/s
        sup.ekf_vel_suspect_until = -1e9
        self.assertIsNone(sup.vio_velocity(t_now))
        # Large disagreement when EKF IS suspect must clamp to max_lead = 0.55 m/s toward VIO
        sup.ekf_vel_suspect_until = t_now + 5.0
        bv2 = sup.vio_velocity(t_now)
        self.assertIsNotNone(bv2)
        self.assertAlmostEqual(bv2[0][0], -0.50 + 0.55, delta=0.03)

    def test_ekf_poison_guard_protects_healthy_vio_log25(self):
        """Fix 2 (log25): F=ma tilt arbiter keeps truthful OpenVINS locked when flow poisons EKF2 vx."""
        import pos_supervisor as ps
        def run(thr, vfb):
            sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True,
                                        ekf_phys_err_thr=thr, vio_vel_fallback=vfb)
            x_true, vx_true = 0.0, -0.75
            x_ekf, vx_ekf = 0.0, -0.75
            re_before = None
            vio_ok = 0
            vel_ok = 0
            for k in range(180):
                t = 1.0 + k * 0.05
                # Nose up +2.5 deg while flying backwards; after t=5.0s bogus flow drags EKF vx positive!
                pitch = math.radians(2.5) if 4.5 <= t <= 6.5 else math.radians(0.8)
                q_wxyz = ps.quat_from_rpy_wxyz(0.0, pitch, 0.0)
                q_xyzw = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
                ax = -9.81 * math.tan(pitch) - 0.15 * vx_true
                vx_true += ax * 0.05
                x_true += vx_true * 0.05
                if t < 5.0:
                    vx_ekf, x_ekf = vx_true, x_true
                else:
                    # Flow poison pulls EKF vx from -0.85 -> +0.40 m/s despite nose-up pitch
                    vx_ekf = min(0.40, vx_ekf + 0.60 * 0.05)
                    x_ekf += vx_ekf * 0.05
                sup.on_ekf_att(t, q_wxyz)
                sup.on_ekf_lpos(t, x_ekf, 0.0, -1.2, vx_ekf, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
                sup.on_features("msckf", 18, t)
                sup.on_vio_pose(t, (x_true, 0.0, -1.2), q_xyzw, None, t, prealigned_ned=True)
                if k % 2 == 0:
                    if t >= 5.0 and re_before is None:
                        re_before = sup.reanchors
                    out = sup.step(t)
                    if t >= 5.0:
                        if out and out["source"] == "vio":
                            vio_ok += 1
                        if sup.vio_velocity(t) is not None:
                            vel_ok += 1
            return sup.reanchors - (re_before or 0), vio_ok, vel_ok, sup.ekf_poison_events

        old_re, old_vio, old_vel, old_pois = run(0.0, False)
        new_re, new_vio, new_vel, new_pois = run(0.38, True)
        self.assertGreaterEqual(old_re, 2, "baseline must reproduce log25 VIO re-anchors")
        self.assertEqual(new_re, 0, f"Fix 2 must avoid re-anchoring healthy VIO onto poisoned EKF (got {new_re})")
        self.assertGreaterEqual(new_pois, 1)
        self.assertEqual(new_vio, 50)
        self.assertEqual(new_vel, 50)

    def test_ekf_poison_guard_still_catches_vio_runaway_log79(self):
        """Fix 2 must NOT suppress real OpenVINS hover runaways (log79/80) or steady hover creep."""
        import pos_supervisor as ps
        for mode in ("accel_runaway", "steady_creep"):
            sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True,
                                        ekf_phys_err_thr=0.38, vio_vel_fallback=True)
            q_wxyz = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
            q_xyzw = (0.0, 0.0, 0.0, 1.0)
            x_vio = 0.0
            caught = False
            for k in range(140):
                t = 1.0 + k * 0.05
                sup.on_ekf_att(t, q_wxyz)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
                sup.on_features("msckf", 18, t)
                if t >= 3.5:
                    if mode == "accel_runaway":
                        x_vio += min(1.0, 0.8 * (t - 3.5)) * 0.05
                    else:
                        x_vio += 0.40 * 0.05
                sup.on_vio_pose(t, (x_vio, 0.0, -1.2), q_xyzw, None, t, prealigned_ned=True)
                if sup.vio_state and str(sup.vio_state.get("why", "")).startswith("drift"):
                    caught = True
                    self.assertIsNone(sup.vio_velocity(t))
                    break
            self.assertTrue(caught, f"Fix 2 failed to catch VIO {mode} while hovering flat")
            self.assertEqual(sup.ekf_poison_events, 0)

    def test_log26_hover_drift_not_swallowed_into_corr(self):
        """Flight #6 Seg 6 regression: real slow drift (5-7 cm 5 Hz lidar steps) during hands-off hover
        must pass through to pub_xy and NOT get swallowed into growing corr_xy or pin wrong-sign ep."""
        import pos_supervisor as ps
        sup = ps.PositionSupervisor(rate_hz=10.0)
        q0 = (1.0, 0.0, 0.0, 0.0)
        t = 100.0
        # Seed steady lidar lock at (0, 0.05) NED (map_y=-0.05) while EKF is at (0, 0.50) via relock (corr_y=-0.45 m)
        for i in range(4):
            ti = t + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.50, -1.17, 0.0, 0.0, 0.0, hagl=1.17, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, -0.50, 0.0), 3, 0.70, 40, now=ti)
            sup.step(ti)
        # Simulate Flight #6 Seg 6: map_to_ekf = identity, lidar ref is at +0.05 NED while EKF is at +0.50 NED
        # and a brief wrong-sign open innovation (+0.05 m -> last_pub_y = ref_y - corr_y = +0.55)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_last_good_err = (t + 0.3, 0.0, -0.45, 0.0)
        sup.corr_xy = [0.0, -0.50]
        sup.last_pub_xy = [0.0, 0.55]
        sup.last_ekf_xy = [0.0, 0.50]
        c_init = abs(sup.corr_xy[1])
        # Real drone drifts -18 cm in NED Y over 6 scans (-3 cm per 0.2 s lidar scan = 15 cm/s real hover drift,
        # cleanly within v_eff*dt=3.6 cm/tick while staying inside max_lead=0.25 m)
        ref_y_ned = 0.05
        out_last = None
        for k in range(12):
            ti = t + 0.5 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.50, -1.17, 0.0, -0.02, 0.0, hagl=1.17, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            if k % 2 == 0:
                ref_y_ned -= 0.03
                st = sup.on_lidar_fix(ti, (0.0, -ref_y_ned, 0.0), 3, 0.68, 40, now=ti)
                self.assertEqual(st, "ok")
            out_last = sup.step(ti)
        # corr_xy must NOT grow (actually shrinks at v_corr_hover!) and pub_y tracks full -18 cm drift (~0.37)
        self.assertLess(abs(sup.corr_xy[1]), c_init,
                        f"real hover drift swallowed into corr_xy: {c_init:.3f} -> {abs(sup.corr_xy[1]):.3f}")
        self.assertIsNotNone(out_last)
        self.assertLess(out_last["pos"][1], 0.40,
                        f"pub_y stayed pinned on wrong side instead of tracking -18 cm drift: {out_last['pos'][1]:.3f}")

    def test_log26_locked_lidar_skips_search_and_blocks_alias(self):
        """Flight #6 regression: never run wide grid search when local ICP already has a valid locked fix,
        and reject corridor-alias search candidates > 0.35 m from prior_ekf while locked."""
        import pos_supervisor as ps
        good_fix = {"pose": np.array([-0.60, -0.45, 0.0]), "rank": 3, "inl": 0.62, "n": 32}
        self.assertFalse(ps._should_lidar_search(False, good_fix, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(False, {"pose": np.zeros(3), "rank": 3, "inl": 0.42, "n": 32}, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(False, {"pose": np.zeros(3), "rank": 2, "inl": 0.62, "n": 32}, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(True, good_fix, False, 0.50, 24))
        self.assertFalse(ps._should_lidar_search(True, good_fix, True, 0.50, 24))
        # Corridor alias 0.60 m ahead with higher inl=0.72 MUST be rejected when locked!
        alias_fix = {"pose": np.array([0.00, -0.45, 0.0]), "rank": 3, "inl": 0.72, "n": 36}
        prior = np.array([-0.60, -0.45, 0.0])
        self.assertFalse(ps._accept_search_fix(False, good_fix, alias_fix, prior, 0.50))
        # Close genuine improvement (0.10 m away, +0.12 inl) IS accepted
        close_better = {"pose": np.array([-0.52, -0.45, 0.0]), "rank": 3, "inl": 0.74, "n": 38}
        self.assertTrue(ps._accept_search_fix(False, good_fix, close_better, prior, 0.50))
        # When lost (need_search=True), far genuine relock IS accepted
        self.assertTrue(ps._accept_search_fix(True, good_fix, alias_fix, prior, 0.50))

    def test_log26_automap_frontier_extension_accepts_partial_inl(self):
        """Flight #6 regression: AutoMap.record_fix must accept rank-3 frontier scans (inl=0.58, lxy0>=12,
        dxy<=0.20) so the map grows past takeoff, while rejecting weak lxy0<12, inl<0.55, or dxy>0.20."""
        import pos_supervisor as ps
        from scan_loc import GridMap
        xs = np.linspace(-2.0, 2.0, 41)
        pts = np.repeat(np.vstack([np.column_stack([xs, np.full_like(xs, -2.0)]),
                                   np.column_stack([np.full_like(xs, 2.0), xs])]), 2, axis=0)
        g = GridMap.build(pts, res=0.05, min_hits=2)
        am = ps.AutoMap(mode="auto", map_dir="/tmp", extend_period_s=8.0, extend_min_scans=4, extend_min_novel_pts=20)
        am.on_self_map_built("/tmp/dummy_frontier.npz", g)
        # Frontier scan with 30 points beyond existing walls (x=-4.0)
        L_front = np.column_stack([np.full(30, -4.0), np.linspace(-1.5, 1.5, 30)])
        # Rejected: weak 2D geometry lxy0 < 12
        self.assertFalse(am.record_fix(10.0, L_front, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "ok", 3, 0.62, 0.2, 2.0, g, lxy=(8.0, 25.0)))
        # Rejected: dxy > 0.20 m
        self.assertFalse(am.record_fix(10.2, L_front, (0.25, 0.0, 0.0), (0.0, 0.0, 0.0), "ok", 3, 0.62, 0.2, 2.0, g, lxy=(18.0, 25.0)))
        # Rejected: inl < 0.55
        self.assertFalse(am.record_fix(10.4, L_front, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "ok", 3, 0.50, 0.2, 2.0, g, lxy=(18.0, 25.0)))
        self.assertEqual(am._ext_scans, 0)
        # Accepted: frontier scan with inl=0.60, lxy0=18.0, dxy=0.05 -> buffers and triggers after 8 s
        triggered = False
        for k in range(10):
            triggered = am.record_fix(20.0 + k * 1.0, L_front, (0.05, 0.0, 0.0), (0.0, 0.0, 0.0),
                                      "ok", 3, 0.60, 0.2, 2.0, g, lxy=(18.0, 25.0)) or triggered
        self.assertTrue(triggered, "AutoMap frontier extension failed to trigger on inl=0.60 rank-3 scans")

    def test_log26_vel_aided_holdover_prevents_src_none(self):
        """Flight #6 Drop1/Drop2 regression: with healthy belly_vel (vel_aiding_ok=True), holdover lasts up to
        holdover_vel_s=9.0 s at pos_std=1.50 m so PX4 does not drop EV_pos and trigger xy_reset_counter++;
        without belly_vel, holdover still expires at holdover_s=2.5 s."""
        import pos_supervisor as ps
        q0 = (1.0, 0.0, 0.0, 0.0)
        for vel_ok, expected_at_6s in [(True, "holdover"), (False, None)]:
            sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True, holdover_s=2.5, holdover_vel_s=9.0)
            for k in range(30):
                t = 1.0 + k * 0.1
                sup.on_ekf_att(t, q0)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
                sup.on_features("msckf", 16, t)
                sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True)
                sup.step(t, vel_aiding_ok=vel_ok)
            # Now VIO drops features for 6.0 s
            out_6s = None
            for k in range(60):
                t = 4.0 + k * 0.1
                sup.on_ekf_att(t, q0)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
                sup.on_features("msckf", 4, t)
                out_6s = sup.step(t, vel_aiding_ok=vel_ok)
            if expected_at_6s is None:
                self.assertIsNone(out_6s)
            else:
                self.assertIsNotNone(out_6s)
                self.assertEqual(out_6s["source"], expected_at_6s)
                self.assertAlmostEqual(out_6s["pos_var"][0], 1.50 * 1.50, places=2)

    def test_log26_vio_vel_tilt_lag_compensation(self):
        """Flight #6 regression: vio_velocity() compensates ~250 ms OpenVINS lag using pure attitude tilt F=ma
        and stays immune to poisoned EKF velocity."""
        import pos_supervisor as ps
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True, vio_vel_fallback=True, ekf_phys_err_thr=0.38)
        pitch = -math.radians(8.0)  # nose down -> a_x = -g*tan(pitch) = +1.379 m/s^2
        q0_wxyz = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        q0_xyzw = (0.0, 0.0, 0.0, 1.0)
        q_wxyz = ps.quat_from_rpy_wxyz(0.0, pitch, 0.0)
        q_xyzw = (0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))
        a_x = -9.81 * math.tan(pitch)
        x_true = 0.0
        vx_true = 0.0
        # 1.5 s steady settle first (clears vio_settle_s=0.8 + vio_q_hold=0.5), then 0.8 s forward acceleration
        for k in range(48):
            t = 1.0 + k * 0.05
            accel = (t >= 2.5)
            if accel:
                vx_true += a_x * 0.05
                x_true += vx_true * 0.05
            sup.on_ekf_att(t, q_wxyz if accel else q0_wxyz)
            sup.on_ekf_lpos(t, x_true, 0.0, -1.2, vx_true, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, t)
            # Feed delayed OpenVINS poses only up to t=3.15 (200 ms lag at t_now=3.35!)
            if t <= 3.151:
                sup.on_vio_pose(t, (x_true, 0.0, -1.2), q_xyzw if accel else q0_xyzw, None, t, prealigned_ned=True)
        t_now = 1.0 + 47 * 0.05  # 3.35 s
        self.assertIsNotNone(sup.vio_vel_ned)
        raw_v = sup.vio_vel_ned[1]  # velocity at t_mid ≈ 3.06 s (lag ~0.29 s!)
        res = sup.vio_velocity(t_now)
        self.assertIsNotNone(res)
        vf_comp = res[0][0]
        # True velocity at t_now=3.35 is vx_true; compensated vf_comp must be MUCH closer to vx_true than raw_v
        err_raw = abs(raw_v - vx_true)
        err_comp = abs(vf_comp - vx_true)
        self.assertGreater(err_raw, 0.25)
        self.assertLess(err_comp, 0.12, f"tilt lag comp failed: raw={raw_v:.3f}, comp={vf_comp:.3f}, true={vx_true:.3f}")

    def test_audit_fast_hit_does_not_skip_360_on_false_L0_symmetry(self):
        """Teamwork audit [HIGH] regression: _worker_match_candidates must NOT skip the 360-deg / all-anchor
        search based on single-scan L0 at anchors[0] when multi-scan consensus fails; rotated takeoff at
        (3.0, 0.0, pi) must still match the true pose."""
        import tempfile
        import pos_supervisor as ps
        from scan_loc import GridMap
        # Asymmetric L-room: identical box walls near (0,0,0) and (3,0,pi) on L0, PLUS a big side room
        # opening only at x=[1.2..2.4], y=[+2.0..+5.0] and solid west/east asymmetry so (0,0,0) gets a
        # high-inl false peak on L0 (triggers fast_hit if unchecked!) yet FAILS consensus as the drone moves
        # 1.5 m forward along +x_body (which is -x in map from (3,0,pi), entering the x=1.5 alcove!).
        segs = [
            (np.linspace(-2.0, 5.0, 141), np.full(141, -2.0)),  # south wall
            (np.linspace(-2.0, 1.0, 61),  np.full(61,   2.0)),  # north wall west
            (np.linspace(2.6,  5.0, 49),  np.full(49,   2.0)),  # north wall east
            (np.full(61,  1.0), np.linspace(2.0, 5.0, 61)),     # alcove west wall
            (np.full(61,  2.6), np.linspace(2.0, 5.0, 61)),     # alcove east wall
            (np.linspace(1.0,  2.6, 33),  np.full(33,   5.0)),  # alcove far north wall
            (np.full(81, -2.0), np.linspace(-2.0, 2.0, 81)),    # west wall
            (np.full(81,  5.0), np.linspace(-2.0, 2.0, 81)),    # east wall
        ]
        walls = np.vstack([np.column_stack(s) for s in segs])
        g = GridMap.build(np.repeat(walls, 3, axis=0), res=0.05, min_hits=2)
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "asym_room.npz")
            poses_saved = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 0.0, 0.0]], dtype=np.float64)
            g.save(mp, poses=poses_saved, rmax=np.array(11.5))

            def ray_scan(px, py, pyaw):
                dx = walls[:, 0] - px
                dy = walls[:, 1] - py
                c, s = math.cos(-pyaw), math.sin(-pyaw)
                bx = c * dx - s * dy
                by = s * dx + c * dy
                ang = np.arctan2(by, bx)
                rng = np.hypot(bx, by)
                bins = {}
                for i in range(len(walls)):
                    if 0.35 <= rng[i] <= 10.0:
                        b = int(round(math.degrees(ang[i]) / 4.0))
                        if b not in bins or rng[i] < bins[b][0]:
                            bins[b] = (rng[i], (bx[i], by[i]))
                return np.array([v[1] for v in bins.values()], dtype=np.float32)

            # Take off rotated 180 deg at (3.0, 0.0, pi) and fly into the alcove (x=1.8, y=+2.0 -> body +x=+1.2, -y=-2.0)
            true_poses = [
                (3.0, 0.0, math.pi),
                (2.2, 0.0, math.pi),
                (1.8, 1.2, math.pi),
                (1.8, 2.5, math.pi),
            ]
            ekf_poses = [
                (0.0, 0.0, 0.0),
                (0.8, 0.0, 0.0),
                (1.2, -1.2, 0.0),
                (1.2, -2.5, 0.0),
            ]
            scans = [ray_scan(*p) for p in true_poses]
            res = ps._worker_match_candidates([mp], scans, ekf_poses, min_inl=0.68, min_pts=24, max_res_m=0.06, min_agree=3)
            self.assertTrue(res.get("matched"), f"rotated takeoff failed to match: {res}")
            p0 = res["pose0"]
            self.assertLess(math.hypot(p0[0] - 3.0, p0[1] - 0.0), 0.15)
            self.assertLess(abs(ps.wrap_pi(p0[2] - math.pi)), math.radians(5.0))

    def test_audit_hover_jitter_respects_v_nudge_at_10hz_and_20hz(self):
        """Teamwork audit [MEDIUM] regression: alternating 9 cm lidar hover jitter at 10 Hz and 20 Hz must
        never exceed v_eff (dt-scaled rate limit; no 0.05 m/tick floor bypass)."""
        import pos_supervisor as ps
        q0 = (1.0, 0.0, 0.0, 0.0)
        for rate_hz in (10.0, 20.0):
            dt = 1.0 / rate_hz
            sup = ps.PositionSupervisor(rate_hz=rate_hz, v_nudge=0.05)  # v_nudge_max=0.05
            t = 100.0
            for i in range(4):
                ti = t + i * dt
                sup.on_ekf_att(ti, q0)
                sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
                sup.on_rc(ti, 0.0, 0.0, 0.0)
                sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.85, 50, now=ti)
                sup.step(ti)
            prev_out = sup.last_pub_xy
            max_rate = 0.0
            for k in range(20):
                ti = t + (4 + k) * dt
                sup.on_ekf_att(ti, q0)
                sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
                sup.on_rc(ti, 0.0, 0.0, 0.0)
                # Alternating +/-4.5 cm = 9 cm jitter steps
                jx = 0.045 if (k % 2 == 0) else -0.045
                sup.on_lidar_fix(ti, (jx, 0.0, 0.0), 3, 0.80, 50, now=ti)
                out = sup.step(ti)
                self.assertIsNotNone(out)
                step_m = math.hypot(out["pos"][0] - prev_out[0], out["pos"][1] - prev_out[1])
                max_rate = max(max_rate, step_m / dt)
                prev_out = list(out["pos"][:2])
            self.assertLessEqual(max_rate, 0.055, f"rate={rate_hz}Hz exceeded v_nudge=0.05: max_rate={max_rate:.3f} m/s")

    def test_audit_locked_rank2_and_none_search_blocks_corridor_alias(self):
        """Teamwork audit [LOW-MEDIUM] regression: when locked (need_search=False), _accept_search_fix must
        reject a +0.80 m corridor alias even when local ICP degraded to rank=2 or None."""
        import pos_supervisor as ps
        prior = np.array([-0.60, -0.45, 0.0])
        alias = {"pose": np.array([+0.20, -0.45, 0.0]), "rank": 3, "inl": 0.78, "n": 40}  # +0.80 m away
        close = {"pose": np.array([-0.50, -0.45, 0.0]), "rank": 3, "inl": 0.72, "n": 36}  # +0.10 m away
        r2_fix = {"pose": np.array([-0.60, -0.45, 0.0]), "rank": 2, "inl": 0.62, "n": 28}
        self.assertFalse(ps._accept_search_fix(False, r2_fix, alias, prior, 0.50))
        self.assertFalse(ps._accept_search_fix(False, None, alias, prior, 0.50))
        self.assertTrue(ps._accept_search_fix(False, r2_fix, close, prior, 0.50))
        self.assertTrue(ps._accept_search_fix(False, None, close, prior, 0.50))
        self.assertTrue(ps._accept_search_fix(True, r2_fix, alias, prior, 0.50))

    def test_log31_inplace_yaw_relaxes_lidar_pos_std_and_keeps_hover_calm(self):
        """log31 (2026-12-18) Turn #1 regression: pure yaw-stick rotation keeps xy_sticks_centred=True
        (hover_calm jump damping stays active), relaxes lidar pos_std to pos_std_lidar_yaw (0.90 m)
        while keeping yaw_std=0.10 rad tight, respects 10/6 deg/s hysteresis, and immediately tightens
        back when moving, auto_nav=True, or EKF velocity is suspect."""
        import pos_supervisor as ps
        dt = 0.1
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        q_yaw = lambda y: (math.cos(0.5 * y), 0.0, 0.0, math.sin(0.5 * y))
        t = 10.0
        # 1. Establish steady rank-3 hover lock
        for k in range(8):
            ti = t + k * dt
            sup.on_ekf_att(ti, q_yaw(0.0))
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.85, 50, now=ti)
            out = sup.step(ti, vel_aiding_ok=True)
        self.assertTrue(sup.hover_hold)
        self.assertTrue(sup.xy_sticks_centred)
        self.assertTrue(sup.sticks_centred)
        self.assertAlmostEqual(out["pos_std"], 0.20, places=3)

        # 2. Pure yaw rotation (+20 deg/s, roll=0, pitch=0, yaw=+0.45):
        #    sticks_centred=False (leaves hover_hold), xy_sticks_centred=True (keeps hover_calm),
        #    and lidar pos_std relaxes to 0.90 m while yaw_std stays 0.10 rad!
        yaw_rad = 0.0
        t = 10.8
        for k in range(10):
            ti = t + k * dt
            yaw_rad += math.radians(20.0) * dt
            sup.on_ekf_att(ti, q_yaw(yaw_rad))
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.02, -0.02, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.45)
            sup.on_lidar_fix(ti, (0.0, 0.0, -yaw_rad), 3, 0.82, 48, now=ti)
            out = sup.step(ti, vel_aiding_ok=True)
        self.assertFalse(sup.hover_hold)
        self.assertFalse(sup.sticks_centred)
        self.assertTrue(sup.xy_sticks_centred)
        self.assertTrue(sup._prev_hover_calm)
        self.assertAlmostEqual(out["pos_std"], 0.90, places=3)
        self.assertAlmostEqual(out["yaw_std"], 0.10, places=3)

        # 3. Sudden 0.25 m lidar clutter jump during pure yaw must be damped by hover_calm (<= 0.01 m/s)
        prev_xy = list(out["pos"][:2])
        ti = t + 10 * dt
        yaw_rad += math.radians(20.0) * dt
        sup.on_ekf_att(ti, q_yaw(yaw_rad))
        sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.02, -0.02, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(ti, 0.0, 0.0, 0.45)
        sup.on_lidar_fix(ti, (-0.25, 0.0, -yaw_rad), 3, 0.65, 38, now=ti)
        out_j = sup.step(ti, vel_aiding_ok=True)
        self.assertLessEqual(math.hypot(out_j["pos"][0] - prev_xy[0], out_j["pos"][1] - prev_xy[1]), 0.005)
        self.assertAlmostEqual(out_j["pos_std"], 0.90, places=3)

        # 4. Hysteresis: slowing yaw to 7 deg/s (>= 6 deg/s) keeps pos_std=0.90; stopping (< 6 deg/s) tightens back
        ti += dt
        yaw_rad += math.radians(7.0) * dt
        sup.on_ekf_att(ti, q_yaw(yaw_rad))
        sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.01, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(ti, 0.0, 0.0, 0.15)
        sup.on_lidar_fix(ti, (0.0, 0.0, -yaw_rad), 3, 0.82, 48, now=ti)
        out_h = sup.step(ti, vel_aiding_ok=True)
        self.assertAlmostEqual(out_h["pos_std"], 0.90, places=3)

        # Guardrails: EKF vel suspect, auto_nav=True, or XY stick deflection immediately re-tighten lidar pos_std
        ti += dt
        yaw_rad += math.radians(20.0) * dt
        sup.ekf_vel_suspect_until = ti + 5.0
        sup.on_ekf_att(ti, q_yaw(yaw_rad))
        sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.01, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(ti, 0.0, 0.0, 0.45)
        sup.on_lidar_fix(ti, (0.0, 0.0, -yaw_rad), 3, 0.82, 48, now=ti)
        out_s = sup.step(ti, vel_aiding_ok=True)
        self.assertLessEqual(out_s["pos_std"], 0.221)
        sup.ekf_vel_suspect_until = -1e18

        ti += dt
        yaw_rad += math.radians(20.0) * dt
        sup.auto_nav = True
        sup.on_ekf_att(ti, q_yaw(yaw_rad))
        sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.01, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(ti, 0.0, 0.0, 0.45)
        sup.on_lidar_fix(ti, (0.0, 0.0, -yaw_rad), 3, 0.82, 48, now=ti)
        out_a = sup.step(ti, vel_aiding_ok=True)
        self.assertLessEqual(out_a["pos_std"], 0.221)
        sup.auto_nav = False

        ti += dt
        yaw_rad += math.radians(20.0) * dt
        sup.on_ekf_att(ti, q_yaw(yaw_rad))
        sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.01, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(ti, 0.35, 0.0, 0.45)  # roll stick deflected
        sup.on_lidar_fix(ti, (0.0, 0.0, -yaw_rad), 3, 0.82, 48, now=ti)
        out_m = sup.step(ti, vel_aiding_ok=True)
        self.assertLessEqual(out_m["pos_std"], 0.221)

        # Rank-2 corridor cross-wall std_c also relaxes during manual in-place yaw
        sup2 = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        t2 = 20.0
        for k in range(3):
            sup2.on_ekf_att(t2 + k * dt, q_yaw(0.0))
            sup2.on_ekf_lpos(t2 + k * dt, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup2.on_lidar_fix(t2 + k * dt, (0.0, 0.0, 0.0), 3, 0.85, 50, now=t2 + k * dt)
            sup2.step(t2 + k * dt, vel_aiding_ok=True)
        y2 = 0.0
        for k in range(3, 8):
            t2k = t2 + k * dt
            y2 += math.radians(20.0) * dt
            sup2.on_ekf_att(t2k, q_yaw(y2))
            sup2.on_ekf_lpos(t2k, 0.0, 0.0, -1.2, 0.01, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup2.on_rc(t2k, 0.0, 0.0, 0.45)
            sup2.on_lidar_fix(t2k, (0.0, 0.0, -y2), 2, 0.80, 40, now=t2k, u_perp=(0.0, 1.0), lxy=(2.0, 30.0))
            out_r2 = sup2.step(t2k, vel_aiding_ok=True)
        self.assertEqual(out_r2["source"], "lidar_r2")
        self.assertAlmostEqual(math.sqrt(out_r2["pos_var"][1]), 0.90, places=2)

    def test_log31_belly_vel_soft_nin_hysteresis_and_cold_start_guard(self):
        """Flight #2 (log31) regression: BellyVel keeps min_nin=25 for cold-start acquisition (blocks
        white-floor false starts), bridges non-yaw dips to 20 <= nin < 25 after a strong lock at 1.45x std
        ('ok soft') without refreshing strong-lock age, and hard-times-out after soft_hold_s=3.0 s."""
        import belly_vel as bv_mod
        calib = os.path.join(REPO, "real/jetson/belly_calib.json")
        bv = bv_mod.BellyVel(calib, enabled=True)
        self.assertEqual(bv.min_nin, 25)
        self.assertEqual(bv.soft_min_nin, 20)
        self.assertAlmostEqual(bv.soft_hold_s, 3.0)
        dt = 2.0 / 30.0
        t0 = 2000.0
        for k in range(30):
            tk = t0 + k * 0.02
            bv.on_att(tk, (1.0, 0.0, 0.0, 0.0))
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, 1.2, True)
        # 1) Cold-start at nin=21 (no prior strong lock) MUST be rejected
        for j in range(4):
            bv.on_frame({"t": t0 + 0.15 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
        self.assertIsNone(bv.velocity(t0 + 0.40))
        self.assertEqual(bv.why, "tracking weak")
        # 2) Strong lock at nin=45 succeeds as "ok"
        for j in range(4):
            bv.on_frame({"t": t0 + 0.45 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 45})
        for k in range(20):
            tk = t0 + 0.60 + k * 0.02
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, 1.2, True)
        r_hi = bv.velocity(t0 + 0.70)
        self.assertIsNotNone(r_hi)
        self.assertEqual(bv.why, "ok")
        var_hi = r_hi[1][0]
        # 3) Dip to nin=21 with good=1.00 within 3.0 s -> "ok soft" with 1.45x std (~2.10x var)
        t_cur = t0 + 0.70
        for step in range(1, 26):  # +0.1..+2.5 s (< 3.0 s)
            t_cur = t0 + 0.70 + step * 0.10
            bv.on_gyro(t_cur, 0.0, 0.0, 0.0)
            bv.on_lpos(t_cur, 0.0, 0.0, 0.0, 1.2, True)
            bv.on_frame({"t": t_cur - dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
            bv.on_frame({"t": t_cur + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
            r_s = bv.velocity(t_cur)
            self.assertIsNotNone(r_s, "Expected soft lock at +%.1fs (why=%s)" % (step * 0.1, bv.why))
            if step >= 4:
                self.assertEqual(bv.why, "ok soft")
                self.assertGreater(r_s[1][0], var_hi * 1.95)
        # 4) Beyond soft_hold_s=3.0 s without nin>=25 -> hard timeout back to "tracking weak"
        for step in range(26, 35):  # +2.6..+3.4 s
            t_cur = t0 + 0.70 + step * 0.10
            bv.on_gyro(t_cur, 0.0, 0.0, 0.0)
            bv.on_lpos(t_cur, 0.0, 0.0, 0.0, 1.2, True)
            bv.on_frame({"t": t_cur - dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
            bv.on_frame({"t": t_cur + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
            r_to = bv.velocity(t_cur)
        self.assertIsNone(r_to, "soft_nin must hard-timeout after soft_hold_s=3.0 s")
        self.assertEqual(bv.why, "tracking weak")

    def test_log31_vio_dim_room_feature_curve_and_gentle_std(self):
        """Flight #2 (log31) regression: vio_feat_min=2 / vio_feat_good=8 keeps n<=4 rejected, allows n=5
        to stay usable at gentle pos_std=0.45 m, and recovers cleanly at n=6 (q=66 >= q_recover=65)."""
        import pos_supervisor as ps
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True)
        self.assertEqual(sup.vio_feat_min, 2)
        self.assertEqual(sup.vio_feat_good, 8)
        q0 = (1.0, 0.0, 0.0, 0.0)
        # Warm up with n=8 (q=100) past settle_s=0.8 s and q_hold=0.5 s
        for k in range(25):
            t = 10.0 + k * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 8, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True)
            out = sup.step(t, vel_aiding_ok=True)
        self.assertIsNotNone(out)
        self.assertEqual(out["source"], "vio")
        self.assertLessEqual(out["pos_std"], 0.351)
        # Drop to n=5 -> q=50 stays usable (zero holdover) with gentle pos_std=0.45 m
        for k in range(25, 35):
            t = 10.0 + k * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 5, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True)
            out = sup.step(t, vel_aiding_ok=True)
        self.assertEqual(out["source"], "vio")
        self.assertAlmostEqual(out["pos_std"], 0.45, places=2)
        # Drop to n=4 -> q=33 MUST be rejected (falls to holdover)
        for k in range(35, 42):
            t = 10.0 + k * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 4, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True)
            out = sup.step(t, vel_aiding_ok=True)
        self.assertEqual(out["source"], "holdover")
        # Recover at n=6 (q=66 >= 65) after q_hold=0.5 s -> back to "vio" at gentle pos_std=0.45 m
        for k in range(42, 52):
            t = 10.0 + k * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 6, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True)
            out = sup.step(t, vel_aiding_ok=True)
        self.assertEqual(out["source"], "vio")
        self.assertAlmostEqual(out["pos_std"], 0.45, places=2)

    def test_log31_automap_repeatable_cell_gating_stops_1cell_spam(self):
        """Flight #2 (log31) regression: AutoMap must not trigger rebuilds on scattered 1-hit transient rays
        that produce < extend_min_new_cells repeatable occupied cells, while still triggering promptly on
        real frontier walls and decrementing hit counts accurately on eviction."""
        import pos_supervisor as ps
        from scan_loc import GridMap
        xs = np.linspace(-2.0, 2.0, 41)
        pts = np.repeat(np.vstack([np.column_stack([xs, np.full_like(xs, -2.0)]),
                                   np.column_stack([np.full_like(xs, 2.0), xs])]), 2, axis=0)
        g = GridMap.build(pts, res=0.05, min_hits=2)
        am = ps.AutoMap(mode="auto", map_dir="/tmp", extend_period_s=4.0, extend_min_scans=5,
                        extend_min_novel_pts=40, max_ext_scans=12)
        am.on_self_map_built("/tmp/dummy_cells.npz", g)
        # 1) 15 scans each with 10 distinct 1-hit stray points (>100 raw novel pts, 0 repeatable cells) -> NEVER triggers
        base_wall = np.column_stack([xs[:20], np.full(20, -2.0)])
        for k in range(15):
            stray = np.column_stack([np.full(10, -4.0 - 0.20 * k), np.linspace(-1.0, 1.0, 10)])
            L = np.vstack([base_wall, stray])
            trig = am.record_fix(10.0 + k * 0.5, L, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                 "ok", 3, 0.65, 0.1, 1.0, g, lxy=(18.0, 30.0))
            self.assertFalse(trig, "1-hit transient rays falsely triggered AutoMap rebuild at k=%d" % k)
        self.assertEqual(am._ext_ready_cells, 0)
        self.assertLessEqual(len(am._ext_cell_sets), 12)
        # 2) 5 scans observing 12 repeatable frontier cells -> triggers fast_frontier cleanly
        wall_new = np.column_stack([np.full(12, -3.5), np.linspace(-0.6, 0.6, 12)])
        L_real = np.vstack([base_wall, wall_new])
        triggered = False
        for k in range(5):
            trig = am.record_fix(30.0 + k * 0.8, L_real, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                 "ok", 3, 0.65, 0.1, 1.0, g, lxy=(18.0, 30.0))
            triggered = triggered or trig
        self.assertTrue(triggered, "Genuine 12-cell repeatable wall failed to trigger AutoMap")
        self.assertGreaterEqual(am._ext_ready_cells, 10)

    def test_log31_sparse_locked_r3_and_bbox_overlap_skip(self):
        """Flight #2 (log31) regression: locked high-inl well-conditioned sparse rank-3 scans (18 <= n < 24)
        maintain lidar lock at gentle pos_std=0.28 m without triggering wide search, while weak/lost sparse
        scans stay strictly rejected; _scan_overlaps_map_bbox skips searches far outside the map."""
        import pos_supervisor as ps
        from scan_loc import GridMap
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        q0 = (1.0, 0.0, 0.0, 0.0)
        # Lock map_to_ekf with 2 normal rank-3 scans
        for k in range(3):
            t = 10.0 + k * 0.2
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(t, (0.0, 0.0, 0.0), 3, 0.85, 40, now=t, lxy=(20.0, 30.0), thr=5.0)
            sup.step(t, vel_aiding_ok=True)
        self.assertFalse(sup.lidar_lost)
        # 1) Locked sparse rank-3 (n=19, inl=0.72, lxy0=9.0 >= 1.5*5.0) -> accepted ("ok") at pos_std=0.28 m
        t1 = 10.8
        sup.on_ekf_att(t1, q0)
        sup.on_ekf_lpos(t1, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        st_ok = sup.on_lidar_fix(t1, (0.02, 0.0, 0.0), 3, 0.72, 19, now=t1, lxy=(9.0, 20.0), thr=5.0)
        self.assertEqual(st_ok, "ok")
        out = sup.step(t1, vel_aiding_ok=True)
        self.assertEqual(out["source"], "lidar")
        self.assertFalse(out["hover_hold"])
        self.assertAlmostEqual(out["pos_std"], 0.28, places=2)
        self.assertFalse(ps._should_lidar_search(
            False, {"pose": np.zeros(3), "rank": 3, "inl": 0.72, "n": 19, "lxy": (9.0, 20.0), "thr": 5.0},
            False, 0.50, 24))
        # 2) Same n=19 with weak geometry (lxy0=6.0 < 1.5*5.0) or low inl (0.60 < 0.65) -> rejected ("bad_fix")
        for dt_k, inl_k, lxy_k in ((0.2, 0.72, (6.0, 20.0)), (0.4, 0.60, (10.0, 20.0))):
            sup.on_ekf_att(t1 + dt_k, q0)
            sup.on_ekf_lpos(t1 + dt_k, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            self.assertEqual(sup.on_lidar_fix(t1 + dt_k, (0.02, 0.0, 0.0), 3, inl_k, 19, now=t1 + dt_k,
                                              lxy=lxy_k, thr=5.0), "bad_fix")
        # 3) While lidar_lost=True (relock): n=19 MUST remain strictly rejected!
        sup.lidar_lost = True
        sup.on_ekf_att(t1 + 0.6, q0)
        sup.on_ekf_lpos(t1 + 0.6, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        self.assertEqual(sup.on_lidar_fix(t1 + 0.6, (0.02, 0.0, 0.0), 3, 0.85, 19, now=t1 + 0.6,
                                          lxy=(12.0, 20.0), thr=5.0), "bad_fix")
        # 4) _scan_overlaps_map_bbox: inside map -> True, 6 m outside -> False
        xs = np.linspace(-2.0, 2.0, 41)
        pts = np.repeat(np.vstack([np.column_stack([xs, np.full_like(xs, -2.0)]),
                                   np.column_stack([np.full_like(xs, 2.0), xs])]), 2, axis=0)
        g = GridMap.build(pts, res=0.05, min_hits=2)
        L_ring = np.column_stack([1.5 * np.cos(np.linspace(0, 2 * math.pi, 36, endpoint=False)),
                                  1.5 * np.sin(np.linspace(0, 2 * math.pi, 36, endpoint=False))])
        self.assertTrue(ps._scan_overlaps_map_bbox(g, L_ring, (0.0, 0.0, 0.0), 0.6, 6.0))
        self.assertFalse(ps._scan_overlaps_map_bbox(g, L_ring, (-8.0, 0.0, 0.0), 0.6, 6.0))

    def test_log32_obstacle_lidar_persist_blocks_1scan_rear_self_hit(self):
        """Flight #3 (log32 CP#7) regression: single-scan 47 cm rear self-hit at 180 deg must be blocked by
        both lidar_rmin=0.50 and persist_lidar_close(), while real approaching walls pass with 0 ms extra lag."""
        import obstacle_px4 as op
        # 1) rmin=0.50 drops 37-47 cm rear mast rays directly
        n = 360
        ranges = np.full(n, 5.0, dtype=np.float64)
        ranges[178:184] = [0.473, 0.379, 0.373, 0.48, 0.49, 0.45]
        bins_50 = op.lidar_bins(ranges, 0.0, 2.0 * math.pi / n, 0.0, 0.0, 1.2, rmin=0.50, kth=3)
        self.assertGreaterEqual(int(bins_50[36]), 500, "rmin=0.50 failed to drop 37-49 cm self-hit rays")
        # 2) persist_lidar_close blocks a 1-scan sudden jump 120 -> 55 cm at 180 deg (bin 36)
        prev = np.full(op.NB, 801, dtype=np.int64)
        prev[35:38] = 120
        glitch = prev.copy()
        glitch[36] = 55
        out1 = op.persist_lidar_close(glitch, prev, dyaw_deg=0.0, close_cm=85)
        self.assertEqual(int(out1[36]), 120, "1-scan sudden close glitch leaked through persist_lidar_close!")
        # 3) Confirmed on 2nd consecutive scan -> passes immediately
        out2 = op.persist_lidar_close(glitch, glitch, dyaw_deg=0.0, close_cm=85)
        self.assertEqual(int(out2[36]), 55)
        # 4) Real approaching wall (prev=110 cm < 85+35=120 cm -> curr=75 cm) passes with 0-scan extra lag!
        prev_app = np.full(op.NB, 801, dtype=np.int64)
        prev_app[0] = 110
        curr_app = prev_app.copy()
        curr_app[0] = 75
        out_app = op.persist_lidar_close(curr_app, prev_app, dyaw_deg=0.0, close_cm=85)
        self.assertEqual(int(out_app[0]), 75, "Approaching wall was delayed by persist_lidar_close!")

    def test_log32_tonemapper_sunlight_doorway_stays_sharp_and_fast_ae(self):
        """Flight #3 (log32) regression: ToneMapper keeps sunlit outdoor doorway (>5% frame) sharp instead of
        smearing into blurry grey, still soft-clamps compact <5% lamp glares, and AutoExposure marks dark
        indoor return (ratio ~2.5) urgent with stronger highlight drop."""
        import types
        import threading
        import cv2
        import rs_ir_pub as rip
        rng = np.random.default_rng(3201)
        img = np.clip(rng.normal(60, 12, size=(240, 320)), 20, 120).astype(np.uint8)
        # Sunlit doorway covering 15% of frame (120x100 = 12000 / 76800 = 15.6%) with bright 240-255 edge
        img[40:160, 110:210] = 250
        img[70:130, 140:180] = 235  # indoor/outdoor window mullion contrast
        tm = rip.ToneMapper()
        self.assertAlmostEqual(tm.glare_thr, 248.0)
        self.assertAlmostEqual(tm.glare_max_frac, 0.05)
        lut = tm.lut(65.0, 12000.0, 32.0)
        out = tm.process(img, lut)
        # Sunlit doorway must remain bright & crisp (not overwritten with dark indoor median ~60-120!)
        self.assertGreater(float(np.median(out[45:65, 115:205])), 190.0,
                           "ToneMapper painted over sunlit doorway with dark grey blur!")
        # Compact 2% lamp glare spot (>= 248 DN) IS still suppressed
        lamp = np.clip(rng.normal(60, 8, size=(240, 320)), 20, 120).astype(np.uint8)
        lamp[20:55, 140:180] = 252  # 35x40 = 1400 / 76800 = 1.8% < 5%
        out_l = tm.process(lamp, lut)
        self.assertLess(float(np.median(out_l[25:50, 145:175])), 170.0,
                        "Compact 1.8% lamp glare spot was not soft-clamped!")
        # AutoExposure urgent response on indoor dark return (p50=42 -> ratio~2.5) and heavy sat_roi=0.30
        a = types.SimpleNamespace(
            ae_exp_min=50.0, ae_exp_knee=12000.0, ae_exp_max=14000.0,
            ae_gain_base=16.0, ae_gain_max=248.0, ae_target=80.0,
            ae_sat_max=0.08, alt_ae_gap=1.5, alternate=True,
        )
        ae = rip.AutoExposure(a, lambda: None, threading.Lock())
        try:
            ae.cmd = (2000, 16)
            ae.t_cmd = None
            # Single frame at p50=42 (ratio ~ 2.49 > 2.0) -> immediately urgent (no 3-frame oor_streak wait!)
            ae.update(42.0, 0.0, 2000.0, 16.0)
            self.assertGreater(ae.cmd[0], 3500, "Dark indoor return (p50=42) did not trigger immediate urgent AE step!")
            # Heavy sunlight sat_roi=0.30 -> drops by <= 0.45x in one step
            ae.cmd = (12000, 16)
            ae.t_cmd = None
            ae.update(80.0, 0.30, 12000.0, 16.0)
            self.assertLessEqual(ae.cmd[0], 5600, "Heavy sunlight sat_roi=0.30 did not step down by 0.45x!")
        finally:
            ae.stop()

    def test_log32_strong_relock_ydlidar_50ray_no_thrash(self):
        """Flight #3 (log32 t=397..411 s) regression: 50-ray YDLIDAR S2 return-to-desk relock (n=50, inl=0.94,
        lxy0=22.0 >= 3*5.0) must open decaying prior headroom without relock-drop thrashing, while a weak
        corridor alias (n=30, inl=0.73) keeps prior capped at 0.45 m."""
        import pos_supervisor as ps
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        for k in range(2):
            t = 397.0 + k * 0.2
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 1.55, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st = sup.on_lidar_fix(t, (0.0, 0.0, 0.0), 3, 0.94, 50, now=t, lxy=(22.0, 44.0), thr=5.0)
        self.assertEqual(st, "relock")
        sup.on_ekf_att(397.4, q0)
        sup.on_ekf_lpos(397.4, 1.50, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        prior, need_s, _ = sup.map_prior_from_ekf(397.4)
        self.assertFalse(need_s)
        self.assertLess(abs(float(prior[0])), 0.12, "50-ray strong relock snapped prior away to %.2f m!" % prior[0])

        # Weak corridor alias (n=30, inl=0.73) MUST stay capped at lidar_prior_err_cap=0.45 m
        sup2 = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        sup2.map_to_ekf = (0.0, 0.0, 0.0)
        sup2.lidar_lost = True
        for k in range(2):
            t = 194.0 + k * 0.2
            sup2.on_ekf_att(t, q0)
            sup2.on_ekf_lpos(t, 1.70, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st2 = sup2.on_lidar_fix(t, (0.0, 0.0, 0.0), 3, 0.73, 30, now=t, lxy=(21.7, 24.9), thr=5.0)
        self.assertEqual(st2, "relock")
        self.assertAlmostEqual(sup2._lidar_prior_allow[1], sup2.lidar_prior_err_cap, places=3)

    def test_log33_deskew_scan_yaw_45dps_and_gyro_rate(self):
        """Flight #4 (log33 -> 45 deg/s yaw) regression: deskew_scan_yaw removes +-3.75 deg / +-26 cm
        intra-scan rotational smear of a 6 Hz CW YDLIDAR S2 revolution for both CW and CCW spins,
        stays a no-op in --sim (scan_time=0) and at rest, and scan_yaw_rate_ned averages gyro_buf."""
        import pos_supervisor as ps
        import scan_loc as sl

        # Build a clean 8 m x 8 m square room (walls at x=+-4, y=+-4) and simulate a 6 Hz CW scan at +-45 deg/s
        half = 4.0
        n_rays = 180
        angles = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
        scan_time = 1.0 / 6.0
        for wz_deg in (45.0, -45.0, 60.0):
            wz_ned = math.radians(wz_deg)
            wz_flu = -wz_ned
            # For each CW lidar beam at CCW angle a, its measurement time relative to scan midpoint is dt_i
            frac = ((-angles) / (2.0 * math.pi)) % 1.0
            dt_i = (frac - 0.5) * scan_time
            # World ray angle when beam fires: beam_world = body_yaw_flu(t_i) + a = wz_flu * dt_i + a
            world_a = wz_flu * dt_i + angles
            ca, sa = np.cos(world_a), np.sin(world_a)
            rx = np.where(np.abs(ca) > 1e-9, half / np.abs(ca), 1e9)
            ry = np.where(np.abs(sa) > 1e-9, half / np.abs(sa), 1e9)
            ranges = np.minimum(rx, ry)
            L_raw = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
            # Raw skewed points deviate sharply from the x=+-4 / y=+-4 walls (up to ~26-35 cm at corners!)
            err_raw = np.minimum(np.abs(np.abs(L_raw[:, 0]) - half), np.abs(np.abs(L_raw[:, 1]) - half))
            self.assertGreater(float(np.max(err_raw)), 0.18, "Synthetic %g deg/s scan should smear >18 cm" % wz_deg)

            L_fix = ps.deskew_scan_yaw(L_raw, angles, wz_ned, scan_time, yaw_off=0.0, ref_frac=0.5)
            err_fix = np.minimum(np.abs(np.abs(L_fix[:, 0]) - half), np.abs(np.abs(L_fix[:, 1]) - half))
            self.assertLess(float(np.max(err_fix)), 1e-6, "Deskewed %g deg/s scan residual %.4f m!" % (wz_deg, float(np.max(err_fix))))

        # Edge cases: sim (scan_time=0), stationary (<0.5 deg), NaN, empty
        L0 = np.array([[2.0, 0.0], [0.0, 2.0]])
        a0 = np.array([0.0, math.pi * 0.5])
        self.assertTrue(np.array_equal(ps.deskew_scan_yaw(L0, a0, 1.0, 0.0), L0))
        self.assertTrue(np.array_equal(ps.deskew_scan_yaw(L0, a0, 0.01, scan_time), L0))
        self.assertTrue(np.array_equal(ps.deskew_scan_yaw(L0, a0, float("nan"), scan_time), L0))
        self.assertEqual(len(ps.deskew_scan_yaw(np.zeros((0, 2)), np.zeros(0), 1.0, scan_time)), 0)

        # PositionSupervisor.scan_yaw_rate_ned averages gyro_buf over [t_start, t_start + scan_time]
        sup = ps.PositionSupervisor(rate_hz=10.0)
        wz_true = math.radians(45.0)
        for k in range(40):
            tk = 10.0 + k * 0.01
            sup.on_ekf_gyro(tk, wz_true * 0.01, wz_true)
        wz_got = sup.scan_yaw_rate_ned(10.05, scan_time)
        self.assertAlmostEqual(wz_got, wz_true, places=3)
        # Fallback to ekf_yaw_rate when gyro_buf does not cover t_start
        sup2 = ps.PositionSupervisor(rate_hz=10.0)
        sup2.ekf_yaw_rate = -0.65
        self.assertAlmostEqual(sup2.scan_yaw_rate_ned(100.0, scan_time), -0.65, places=6)


class TestBrightDoorwayDepth(unittest.TestCase):
    """2026-12-19 sess257 (data_bench/flight_sessions/20261219_162122): facing a sunlit doorway at x = -5.8 m, depth-only
    front bins jumped 83 / 105 / 152 / 283 cm between frames while the lidar saw 10.2-10.7 m, and PX4
    (CP_DIST 1.2) held the drone on full forward stick. Desk capture depth_cap_desk.npz: the IR glare fill
    greyed a ~13 % region identically in both cameras."""

    def test_persist_depth_rejects_range_flicker_and_keeps_real_wall(self):
        import obstacle_px4 as op
        # front bin 71 as logged in sess257 t = 104.6-111.0 s (cm, one value per depth frame)
        seq = [154, 151, 82, 152, 281, 155, 283, 105]
        prev = None
        outs = []
        for v in seq:
            cur = np.full(op.NB, op.CLEAR, np.int64)
            cur[71] = v
            outs.append(int(op.persist_depth(cur, prev, 0.0)[71]))
            prev = cur
        lidar = np.full(op.NB, 801, np.int64)  # lidar: nothing within 8 m ahead
        for i, o in enumerate(outs[1:], 1):
            prev_v, cur_v = seq[i - 1], seq[i]
            if abs(prev_v - cur_v) > max(30, 0.25 * min(prev_v, cur_v)):
                self.assertEqual(o, op.UNKNOWN, "flicker %d -> %d confirmed" % (prev_v, cur_v))
                d = np.full(op.NB, op.UNKNOWN, np.int64)
                d[71] = o
                self.assertEqual(int(op.merge(lidar, d, max_cm=800)[71]), 801, "lidar must decide")
        # none of the near (< CP_DIST 1.2 m) phantom values survives
        self.assertFalse(any(o < 120 for o in outs))
        # a real wall approached at 1 m/s (13 cm per 0.13 s frame) is confirmed every frame after the first
        prev = None
        for k, v in enumerate([300, 287, 274, 261, 248, 235]):
            cur = np.full(op.NB, op.CLEAR, np.int64)
            cur[0] = v
            o = int(op.persist_depth(cur, prev, 0.0)[0])
            if k:
                self.assertEqual(o, max(v, v + 13))
            prev = cur
        # yaw-compensated confirmation still works (existing behaviour)
        a = np.full(op.NB, op.CLEAR, np.int64)
        a[0] = 120
        b = np.full(op.NB, op.CLEAR, np.int64)
        b[70] = 130
        self.assertEqual(int(op.persist_depth(b, a, dyaw_deg=10.0)[70]), 130)

    def test_mask_saturated_depth(self):
        import rs_ir_pub as rip
        depth = np.full((480, 640), 1500, np.uint16)
        ir = np.full((480, 640), 90, np.uint8)
        out, f = rip.mask_saturated_depth(depth, ir, 250, 8)
        self.assertIs(out, depth)
        self.assertEqual(f, 0.0)
        ir[200:240, 300:360] = 255  # sunlit patch
        buf = np.empty_like(depth)
        out, f = rip.mask_saturated_depth(depth, ir, 250, 8, out=buf)
        self.assertIs(out, buf)
        self.assertTrue((out[200:240, 300:360] == 0).all())
        self.assertTrue((out[196, 330] == 0) and (out[244, 330] == 0), "rim not grown")
        self.assertEqual(int(out[100, 100]), 1500)
        self.assertEqual(int(out[300, 330]), 1500)
        self.assertTrue(0.008 < f < 0.03, f)
        self.assertEqual(int(depth[220, 330]), 1500, "input must not be modified")
        # off / mismatched shapes pass through
        self.assertIs(rip.mask_saturated_depth(depth, ir, 0, 8)[0], depth)
        self.assertIs(rip.mask_saturated_depth(depth, ir[:240], 250, 8)[0], depth)

    def test_second_peak_threshold_applied_with_camera_settings(self):
        import rs_ir_pub as rip

        class DC(object):
            deepSeaSecondPeakThreshold = 325

        class Adv(object):
            def __init__(self, dev):
                self.dev = dev

            def is_enabled(self):
                return self.dev["adv"]

            def get_depth_control(self):
                dc = DC()
                dc.deepSeaSecondPeakThreshold = self.dev["sp"]
                return dc

            def set_depth_control(self, dc):
                self.dev["sp"] = dc.deepSeaSecondPeakThreshold

        fake_rs = types.SimpleNamespace(rs400_advanced_mode=Adv)
        old_rs = rip.rs
        rip.rs = fake_rs
        try:
            cam = rip.Camera.__new__(rip.Camera)
            dev = {"adv": True, "sp": 325}
            cam._set_second_peak(dev, 645)
            self.assertEqual(dev["sp"], 645)
            dev = {"adv": False, "sp": 325}
            cam._set_second_peak(dev, 645)  # advanced mode off: warn, leave it
            self.assertEqual(dev["sp"], 325)
        finally:
            rip.rs = old_rs
        a = rip.parse_args([]) if hasattr(rip, "parse_args") else None
        if a is not None:
            self.assertEqual(a.depth_second_peak, 645)
            self.assertEqual(a.depth_sat_thr, 250)

    def test_glare_fill_keeps_texture_of_large_scattered_glare(self):
        import cv2
        import rs_ir_pub as rip
        rng = np.random.default_rng(7)
        img = np.clip(rng.normal(90, 30, size=(480, 640)), 20, 230).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        # far windows between people: sparse saturated pixels over a 280 x 160 region (~15 % of the frame)
        reg = (slice(90, 250), slice(150, 430))
        sp = rng.random((160, 280)) < 0.04
        img[reg][sp] = 255
        # one compact ceiling lamp elsewhere
        img[30:42, 540:556] = 255
        tm = rip.ToneMapper(clahe_clip=1.2, glare_thr=248.0)
        lut = tm.lut(90.0, 12000.0, 64.0)
        base = rip.ToneMapper(clahe_clip=1.2, glare_thr=0.0)
        ref = base.process(img, base.lut(90.0, 12000.0, 64.0))
        got = tm.process(img, lut)
        lap = lambda im: float(np.abs(cv2.Laplacian(im[110:230, 170:410], cv2.CV_32F)).mean())
        self.assertGreater(lap(got), 0.8 * lap(ref), "large scattered glare region was flattened")
        old = rip.ToneMapper(clahe_clip=1.2, glare_thr=248.0, glare_blob_max_frac=0.0)
        self.assertLess(lap(old.process(img, old.lut(90.0, 12000.0, 64.0))), 0.5 * lap(ref),
                        "test does not reproduce the old haze")
        # the compact lamp is still filled (no 255 left there)
        self.assertLess(int(got[30:42, 540:556].max()), 250)


class TestRthAsyncPlanAndTakeover(unittest.TestCase):
    """2026-12-19 RTH review fixes before the first automatic RTH (docs/rth-precision-land.md):
    A* off the 20 Hz tick (Nano: a failed plan held the tick up to 0.9 s), stick takeover -> Position,
    offboard_node started dry-run with the stack."""

    @classmethod
    def setUpClass(cls):
        if JETSON_DIR not in sys.path:
            sys.path.insert(0, JETSON_DIR)
        laptop_dir = os.path.dirname(os.path.abspath(__file__))
        if laptop_dir not in sys.path:
            sys.path.insert(0, laptop_dir)
        import rth
        import offboard_exec as oe
        import test_adversarial_nav_ui as adv
        cls.rth, cls.oe, cls.adv = rth, oe, adv

    class _LatencyWorker(object):
        """Deterministic stand-in for rth._PlanWorker: a request's result appears `lag` take() calls
        (= 20 Hz ticks) after submit, planned on the map as it was at submit time."""

        def __init__(self, rth_mod, lag, stale_offset=None):
            self.rth, self.lag, self.stale_offset = rth_mod, int(lag), stale_offset
            self.pending = None
            self.ticks = 0
            self.submits = 0
            self.last_ms = None

        def submit(self, owner, seq, omap, cur, plan_tgt, goal_pos, has_crumb, cfg):
            self.submits += 1
            snap = self.rth._snapshot_map(omap)
            self.pending = (self.ticks + self.lag, owner, seq, snap, np.array(cur, float),
                            np.array(plan_tgt, float), np.array(goal_pos, float), has_crumb, dict(cfg))

        def cancel_owner(self, owner):
            if self.busy(owner):
                self.pending = None

        def busy(self, owner):
            return self.pending is not None and self.pending[1] == owner

        def take(self, owner):
            self.ticks += 1
            p = self.pending
            if p is None or p[1] != owner or self.ticks < p[0]:
                return None
            self.pending = None
            _, _, seq, snap, cur, tgt, goal, crumb, cfg = p
            wps, status = self.rth.plan_with_fallbacks(snap, cur, tgt, goal, crumb, cfg)
            if self.stale_offset is not None:
                cur = cur + np.asarray(self.stale_offset, float)
            return (seq, cur, tgt, wps, status)

    def _with_worker(self, worker):
        rth = self.rth
        saved = (rth._WORKER, rth.RTH_DEFAULTS["async_plan"])
        rth._WORKER = worker
        rth.RTH_DEFAULTS["async_plan"] = True

        def restore():
            rth._WORKER, rth.RTH_DEFAULTS["async_plan"] = saved
        self.addCleanup(restore)

    def _sim(self, walls, start_ne, max_s=60.0):
        sim = self.adv.TestRthAndClosedLoopAdversarial("test_closed_loop_rth_pillar_detour_and_tier1_pad_landing")
        return sim._sim_rth(start_ne=start_ne, start_yaw=0.0, start_h=1.05, walls=walls, max_s=max_s)

    def test_detour_lands_with_nano_plan_latency(self):
        """Pillar between drone and home, every plan arriving 8 ticks (0.4 s, Nano p95 in clutter) late:
        still detours with >= 0.70 m clearance and lands home; the main loop never ran A* itself."""
        w = self._LatencyWorker(self.rth, lag=8)
        self._with_worker(w)
        ctrl, pos, _h, _yaw, _t, min_clr, _ph = self._sim([(1.8, 2.6, -0.5, 0.5)], (4.5, 0.0))
        self.assertEqual(ctrl.phase, "land", "phase=%s reason=%s" % (ctrl.phase, ctrl.reason))
        self.assertGreaterEqual(min_clr, 0.70)
        self.assertLessEqual(float(np.linalg.norm(pos)), 0.15)
        self.assertGreater(w.submits, 0, "async path not exercised")

    def test_dead_end_still_holds_with_plan_latency(self):
        w = self._LatencyWorker(self.rth, lag=8)
        self._with_worker(w)
        ctrl, _pos, _h, _yaw, _t, min_clr, _ph = self._sim([(1.5, 2.0, -12.0, 12.0)], (4.0, 0.0), max_s=45.0)
        self.assertEqual(ctrl.phase, "hold")
        self.assertGreaterEqual(min_clr, 0.70)

    def test_stale_plan_is_never_flown(self):
        """Every result claims it was planned 1 m from where the drone is: none may be followed. The drone
        must not push into the pillar while it waits (hover), and never closer than the old clearance."""
        w = self._LatencyWorker(self.rth, lag=2, stale_offset=(1.0, 0.0))
        self._with_worker(w)
        ctrl, _pos, _h, _yaw, _t, min_clr, _ph = self._sim([(1.8, 2.6, -0.5, 0.5)], (4.5, 0.0), max_s=30.0)
        self.assertGreater(w.submits, 0)
        self.assertFalse(ctrl._detour_wps, "a stale plan was accepted")
        self.assertGreaterEqual(min_clr, 0.70)
        self.assertNotEqual(ctrl.phase, "land")

    def test_real_worker_keeps_step_fast_and_survives_planner_error(self):
        rth = self.rth
        w = rth._PlanWorker()
        omap = rth._ObstacleMap() if hasattr(rth, "_ObstacleMap") else None
        self.assertIsNotNone(omap)
        cfg = dict(rth.RTH_DEFAULTS)
        orig = rth.plan_with_fallbacks
        calls = []

        def slow(*a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("boom")
            time.sleep(0.25)
            return orig(*a, **k)
        rth.plan_with_fallbacks = slow
        self.addCleanup(setattr, rth, "plan_with_fallbacks", orig)
        t0 = time.perf_counter()
        w.submit(7, 1, omap, (0.0, 0.0), (3.0, 0.0), (3.0, 0.0), False, cfg)
        self.assertLess(time.perf_counter() - t0, 0.05, "submit blocked on the planner")
        self.assertTrue(w.busy(7))
        self.assertFalse(w.busy(8))
        deadline = time.time() + 3.0
        got = None
        while got is None and time.time() < deadline:
            got = w.take(7)
            time.sleep(0.01)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 1)
        self.assertEqual(got[4], "ok")
        w.submit(7, 2, omap, (0.0, 0.0), (3.0, 0.0), (3.0, 0.0), False, cfg)
        got = None
        deadline = time.time() + 3.0
        while got is None and time.time() < deadline:
            got = w.take(7)
            time.sleep(0.01)
        self.assertTrue(str(got[4]).startswith("error"), got)
        w.submit(7, 3, omap, (0.0, 0.0), (3.0, 0.0), (3.0, 0.0), False, cfg)
        got = None
        deadline = time.time() + 3.0
        while got is None and time.time() < deadline:
            got = w.take(7)
            time.sleep(0.01)
        self.assertEqual((got[0], got[4]), (3, "ok"), "worker thread died after a planner exception")

    def test_sync_mode_default_and_vectorised_shortcut_identical(self):
        rth = self.rth
        self.assertFalse(rth.RTH_DEFAULTS["async_plan"], "library default must stay synchronous")
        rng = np.random.RandomState(3)
        for _ in range(400):
            yaw = rng.uniform(-math.pi, math.pi)
            ang = yaw + rth._BIN_ANGLES
            dirs = np.column_stack((np.cos(ang), np.sin(ang)))
            bins = rng.choice([801, 65535, 120, 250, 60, 400], size=72).astype(np.int64)
            clear = np.where(bins == 65535, 0.0, bins * 0.01)
            U = rng.normal(size=(5, 2))
            U /= np.linalg.norm(U, axis=1)[:, None]
            sm, bu = rth.corridor_clearance_multi(dirs, bins, clear, U, 1.25)
            for i in range(5):
                s1, b1 = rth.corridor_clearance(dirs, bins, clear, U[i], 1.25)
                self.assertEqual(bool(b1), bool(bu[i]))
                self.assertAlmostEqual(s1, sm[i], places=9)

    # --- stick takeover -> Position ----------------------------------------------------------------

    def _live_rth(self, dry_run=False, shadow_follow=False):
        oe, adv = self.oe, self.adv
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=dry_run, dry_run_shadow_follow=shadow_follow), transport=tr)
        adv._seed_ready_exec(ex, t=10.0, pos=(3.0, 0.0, -1.0))
        if dry_run:
            ok, msg = ex.start_rth(10.0)
            self.assertTrue(ok, msg)
            t = 10.0
            for i in range(1, 61):  # the 2.0 s pre-stream runs in dry-run too
                t = 10.0 + 0.05 * i
                adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_POSCTL)
                ex.step(t)
                if ex.state == oe.STATE_ACTIVE_RTH:
                    break
        else:
            t = adv._enter_offboard_live(ex, 10.0, is_rth=True)
        return ex, tr, t

    def test_stick_takeover_in_offboard_switches_fc_to_position(self):
        oe, adv = self.oe, self.adv
        ex, tr, t = self._live_rth()
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        n_sp, n_cmd = len(tr.setpoints), len(tr.commands)
        t += 0.05
        adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_OFFBOARD, rc=(0.0, 0.4, 0.0, 0.0),
                           sticks_moving=True)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        new_cmds = tr.commands[n_cmd:]
        modes = [c for c in new_cmds if c["command"] == oe.CMD_DO_SET_MODE]
        self.assertEqual(len(modes), 1, new_cmds)
        self.assertEqual(tuple(modes[0]["params"][:3]), oe.PX4_MODE_POSCTL)
        self.assertEqual(len(tr.setpoints), n_sp, "no setpoint on the override tick")
        # nothing more is streamed afterwards
        n_sp = len(tr.setpoints)
        for i in range(10):
            t += 0.05
            adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_POSCTL)
            ex.step(t)
        self.assertEqual(len(tr.setpoints), n_sp)

    def test_pilot_mode_flip_is_not_overridden(self):
        """Pilot flipped SB (FC already left Offboard): no DO_SET_MODE may fight the pilot's choice."""
        oe, adv = self.oe, self.adv
        ex, tr, t = self._live_rth()
        n_cmd = len(tr.commands)
        t += 0.05
        adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_AUTO_LAND)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertFalse([c for c in tr.commands[n_cmd:] if c["command"] == oe.CMD_DO_SET_MODE])

    def test_dry_run_cancel_publishes_nothing_and_shadow_follow(self):
        oe, adv = self.oe, self.adv
        # plain dry-run: sticks cancel the shadow RTH, nothing published
        ex, tr, t = self._live_rth(dry_run=True)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        t += 0.05
        adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_POSCTL, rc=(0.0, 0.4, 0.0, 0.0),
                           sticks_moving=True)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertEqual((len(tr.setpoints), len(tr.commands)), (0, 0))
        # dry-run + shadow-follow: sticks do NOT cancel, a mode change still does
        ex, tr, t = self._live_rth(dry_run=True, shadow_follow=True)
        for i in range(20):
            t += 0.05
            adv._refresh_telem(ex, t, pos=(3.0 - 0.02 * i, 0.0, -1.0), nav=oe.NAV_POSCTL,
                               rc=(0.0, 0.4, 0.0, 0.0), sticks_moving=True)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        t += 0.05
        adv._refresh_telem(ex, t, pos=(2.6, 0.0, -1.0), nav=oe.NAV_AUTO_LAND)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertEqual((len(tr.setpoints), len(tr.commands)), (0, 0))

    def test_shadow_follow_ignored_when_live(self):
        oe, adv = self.oe, self.adv
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, dry_run_shadow_follow=True), transport=tr)
        adv._seed_ready_exec(ex, t=10.0, pos=(3.0, 0.0, -1.0))
        t = adv._enter_offboard_live(ex, 10.0, is_rth=True)
        t += 0.05
        adv._refresh_telem(ex, t, pos=(3.0, 0.0, -1.0), nav=oe.NAV_OFFBOARD, rc=(0.0, 0.4, 0.0, 0.0),
                           sticks_moving=True)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)

    # --- launch ------------------------------------------------------------------------------------

    def test_vio_bench_starts_offboard_node_dry_run(self):
        src = open(os.path.join(JETSON_DIR, "vio_bench.sh")).read()
        self.assertIn('OFFBOARD=1\n', src)
        m = re.search(r'^OFFBOARD_ARGS="([^"]*)"', src, re.M)
        self.assertIsNotNone(m)
        self.assertNotIn("--enable-live", m.group(1), "offboard_node must default to dry-run")
        self.assertIn("python3 /scripts/offboard_node.py $OFFBOARD_ARGS", src)
        node = open(os.path.join(JETSON_DIR, "offboard_node.py")).read()
        self.assertIn('rth_mod.RTH_DEFAULTS["async_plan"] = not args.sync_plan', node)
        self.assertIn('dry_run=(not args.enable_live)', node)



class TestFlight9Fixes(unittest.TestCase):
    """2026-12-19 fixes after shadow-RTH flight #9 (sess258/log100): home blocked -> wait then hold near home,
    console live switch (one flight), dry-run landing ends as "would land", RTH refusal lists real blockers."""

    @classmethod
    def setUpClass(cls):
        for d in (JETSON_DIR, os.path.dirname(os.path.abspath(__file__))):
            if d not in sys.path:
                sys.path.insert(0, d)
        import rth
        import offboard_exec as oe
        import offboard_node as on
        import test_adversarial_nav_ui as adv
        cls.rth, cls.oe, cls.on, cls.adv = rth, oe, on, adv

    def _sim(self, walls, start=(3.7, 0.0), max_s=120.0, walls_after=None, t_switch=None):
        """Closed-loop 20 Hz RTH (like adv._sim_rth) whose walls can change at t_switch (a person walking away)."""
        adv, rth = self.adv, self.rth
        ctrl = rth.Return(0.0, height=1.05)
        pos = np.array(start, dtype=np.float64)
        yaw, h, dt = math.pi, 1.05, 0.05
        min_clr, path_len, t = 9.0, 0.0, 0.0
        for i in range(int(max_s / dt)):
            t = i * dt
            w = walls_after if (t_switch is not None and t >= t_switch) else walls
            bins = adv._raycast_72_bins(pos, yaw, w)
            if w:
                min_clr = min(min_clr, adv._min_wall_dist(pos, w))
            v = ctrl.step(t, -pos, yaw, h, bins, mapped=None, fix=None, fresh=True)
            self.assertTrue(np.isfinite(v).all())
            if ctrl.phase in ("land", "hold", "cancel"):
                break
            path_len += float(np.hypot(v[0], v[1])) * dt
            pos = pos + v[:2] * dt
            h = max(0.15, h - v[2] * dt)
            yaw = rth.wrap(yaw + v[3] * dt)
        return ctrl, pos, t, min_clr, path_len

    def test_obstacle_near_home_holds_near_home_quickly(self):
        # 0.4 x 0.9 m box whose near face is 1.0 m from home, between the drone and home (flight #9 replay case)
        box = [(1.0, 1.4, -0.45, 0.45)]
        ctrl, pos, t, min_clr, path_len = self._sim(box)
        self.assertEqual(ctrl.phase, "hold", (ctrl.phase, ctrl.reason))
        self.assertTrue(ctrl.reason.startswith("home blocked"), ctrl.reason)
        self.assertLess(t, 50.0, "took %.1f s (was 77 s before the fix)" % t)
        self.assertLess(path_len, 12.0, "wandered %.1f m (was 16 m)" % path_len)
        self.assertLess(float(np.hypot(*pos)), 1.6, "held %.2f m from home" % float(np.hypot(*pos)))
        self.assertGreaterEqual(min_clr, 0.70)
        self.assertTrue(any("home blocked" in e for e in ctrl.events))

    def test_person_walks_away_from_home_then_lands(self):
        person = [(0.6, 0.9, -0.15, 0.15)]  # 0.6 m from home, leaves after 12 s
        ctrl, pos, t, min_clr, _ = self._sim(person, walls_after=[], t_switch=12.0)
        self.assertEqual(ctrl.phase, "land", (ctrl.phase, ctrl.reason, ctrl.events[-4:]))
        self.assertLess(float(np.hypot(*pos)), 0.15)
        self.assertTrue(any("home clear again" in e for e in ctrl.events), ctrl.events)

    def test_wall_just_inside_standoff_keeps_old_behaviour(self):
        # nearest wall 1.10 m from home: plannable (>= min_standoff 1.04), so no home-blocked state
        wall = [(-1.5, -1.1, -3.0, 3.0)]
        ctrl, _pos, _t, _clr, _ = self._sim(wall, start=(3.0, 0.0), max_s=60.0)
        self.assertFalse(any("home blocked" in e for e in ctrl.events), ctrl.events)

    def test_obstacle_distance_sweep_near_home(self):
        """Obstacle d m from home (wall beside home, or 0.9 m box between drone and home): below min_standoff
        (1.04 m) RTH holds near home quickly; from 1.05 m it lands within the 0.30 m Tier 3 limit. Before the
        2026-12-19 fixes: wall 1.05 m and every box <= 1.3 m ended in a hold (occlusion shadow over home,
        0.12 m arrival unreachable past the shield)."""
        for d in (0.9, 1.0, 1.05, 1.1, 1.2, 1.3):
            for lab, walls, st in (("wall", [(-d - 0.4, -d, -3.0, 3.0)], (3.0, 0.0)),
                                   ("box", [(d, d + 0.4, -0.45, 0.45)], (3.7, 0.0))):
                ctrl, pos, t, min_clr, path_len = self._sim(walls, start=st, max_s=90.0)
                where = "%s %.2f m: %s %s t=%.1f home %.2f" % (lab, d, ctrl.phase, ctrl.reason, t, np.hypot(*pos))
                self.assertGreaterEqual(min_clr, 0.70, where)
                if d < 1.04:
                    self.assertEqual(ctrl.phase, "hold", where)
                    self.assertTrue(ctrl.reason.startswith("home blocked"), where)
                    self.assertLess(t, 40.0, where)
                    self.assertLess(float(np.hypot(*pos)), 1.0, where)
                else:
                    self.assertEqual(ctrl.phase, "land", where)
                    self.assertLessEqual(float(np.hypot(*pos)), 0.30, where)

    def test_rth_started_next_to_home_lands(self):
        """Start 0.2 m from home before any progress was recorded: the near-home arrival check once did
        float - None (TypeError on every tick) - found in the flight #9 room replay."""
        for start in ((0.2, 0.0), (0.0, 0.25), (0.05, 0.05)):
            ctrl, pos, _t, _clr, _ = self._sim([], start=start, max_s=40.0)
            self.assertEqual(ctrl.phase, "land", (start, ctrl.phase, ctrl.reason))
            self.assertLess(float(np.hypot(*pos)), 0.15)

    def test_home_boxed_in_holds_near_home(self):
        # Home boxed in on three sides 0.8 m out, drone starts behind the closed side: hold at a free spot near home.
        walls = [(-0.9, -0.8, -0.9, 0.9), (0.8, 0.9, -0.9, 0.9), (-0.9, 0.9, 0.8, 0.9)]
        ctrl, pos, t, min_clr, path_len = self._sim(walls, start=(0.0, 3.0), max_s=120.0)
        self.assertEqual(ctrl.phase, "hold", (ctrl.phase, ctrl.reason))
        self.assertTrue(ctrl.reason.startswith("home blocked"), ctrl.reason)
        self.assertLess(t, 60.0, "%.1f s %s" % (t, ctrl.reason))
        self.assertLessEqual(float(np.hypot(*pos)), 2.7)
        self.assertGreaterEqual(min_clr, 0.70)

    # --- executive -------------------------------------------------------------------------------

    def _ready_exec(self, dry_run=True):
        oe, adv = self.oe, self.adv
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=dry_run), transport=oe.MockTransport())
        return ex

    def test_live_switch_rules_and_one_flight(self):
        oe, adv = self.oe, self.adv
        ex = self._ready_exec()
        ex.update_status(1.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        ok, msg = ex.set_live(1.0, True)
        self.assertTrue(ok, msg)
        self.assertFalse(ex.cfg.dry_run)
        self.assertFalse(ex.status(1.0)["dry_run"])
        self.assertTrue(ex.status(1.0)["live_one_flight"])
        # fly: arm, then disarm -> dry-run again
        ex.update_status(2.0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
        self.assertFalse(ex.cfg.dry_run)
        ok, msg = ex.set_live(2.5, True)  # already live; re-arming LIVE in the air is refused
        self.assertFalse(ok)
        ex.update_status(3.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        self.assertTrue(ex.cfg.dry_run, "LIVE must end at disarm")
        # never while armed
        ex.update_status(4.0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
        ok, msg = ex.set_live(4.0, True)
        self.assertFalse(ok)
        self.assertTrue(ex.cfg.dry_run)
        # never while a task runs (either direction)
        ex2 = self._ready_exec(dry_run=False)
        adv._seed_ready_exec(ex2, t=10.0, pos=(3.0, 0.0, -1.0))
        adv._enter_offboard_live(ex2, 10.0, is_rth=True)
        ok, msg = ex2.set_live(13.0, False)
        self.assertFalse(ok, msg)
        self.assertFalse(ex2.cfg.dry_run)

    def test_live_switch_http_route(self):
        oe, on = self.oe, self.on
        ex = self._ready_exec()
        ex.update_status(1.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        br = on.CommandBridge(ex, lambda: 1.0)
        code, obj = br.handle("POST", "/live/set", {"live": "yes"})
        self.assertEqual(code, 400)
        code, obj = br.handle("POST", "/live/set", {"live": True})
        self.assertEqual((code, obj["dry_run"]), (200, False))
        code, obj = br.handle("POST", "/live/set", {"live": False})
        self.assertEqual((code, obj["dry_run"]), (200, True))
        import bench_ctl
        self.assertIn("/live/set", bench_ctl.OFFBOARD_PROXY_PATHS if hasattr(bench_ctl, "OFFBOARD_PROXY_PATHS")
                      else open(os.path.join(JETSON_DIR, "bench_ctl.py")).read())

    def test_dry_run_landing_ends_idle_not_fault(self):
        oe = self.oe
        ex = self._ready_exec(dry_run=True)
        ex.state = oe.STATE_ACTIVE_RTH
        ex._initiate_landing(5.0, "rth_land")
        self.assertEqual(ex.state, oe.STATE_IDLE)
        self.assertIn("would command Auto.Land", ex.last_reason)
        self.assertEqual((len(ex.transport.commands), len(ex.transport.setpoints)), (0, 0))
        ex_live = self._ready_exec(dry_run=False)
        ex_live.state = oe.STATE_ACTIVE_RTH
        ex_live._initiate_landing(5.0, "rth_land")
        self.assertEqual(ex_live.state, oe.STATE_LANDING)

    def test_rth_refusal_lists_only_blockers(self):
        """Flight #9: refused for position, but the message also showed the 3.75 V mission reserve."""
        oe, adv = self.oe, self.adv
        ex = self._ready_exec()
        adv._seed_ready_exec(ex, t=10.0, pos=(3.0, 0.0, -1.0))
        t = 10.05
        ex.update_battery(t, 4 * 3.63, 0.5, cell_count=4)   # below mission reserve, above critical
        ex.update_vio(t, 33, lag_ms=0.0, source="none")      # the real blocker
        ok, msg = ex.start_rth(t)
        self.assertFalse(ok)
        self.assertIn("vio_ok", msg)
        self.assertNotIn("battery_ok", msg)
        ex.update_vio(t + 0.05, 95, lag_ms=20.0, source="lidar")
        ok, msg = ex.start_rth(t + 0.05)
        self.assertTrue(ok, "RTH must not be battery-gated above critical: %s" % msg)



class TestFlight10Fixes(unittest.TestCase):
    """2026-12-19 fixes after the first live RTHs (flight #10, sess259/log100-102): climb to the cruise height
    first, no yaw chase near home, no pad steps without a pad camera, RTH-controlled Tier 3 descent to 0.70 m,
    and land instead of HOLDING when position is lost over the checked home spot."""

    @classmethod
    def setUpClass(cls):
        for d in (JETSON_DIR, os.path.dirname(os.path.abspath(__file__))):
            if d not in sys.path:
                sys.path.insert(0, d)
        import rth
        import offboard_exec as oe
        import test_adversarial_nav_ui as adv
        cls.rth, cls.oe, cls.adv = rth, oe, adv

    def _sim(self, start, yaw0, h0, height, params=None, walls=(), walk=0.0, seed=0, max_s=90.0):
        adv, rth = self.adv, self.rth
        rng = np.random.RandomState(seed)
        ctrl = rth.Return(0.0, height=height, params=params)
        pos = np.array(start, dtype=np.float64)
        yaw, h, dt = yaw0, h0, 0.05
        d = np.zeros(2)
        log = []
        for i in range(int(max_s / dt)):
            t = i * dt
            if np.hypot(*pos) < 1.5 and walk > 0:
                d += rng.normal(0.0, walk * math.sqrt(dt), 2)
            est = pos + d
            v = ctrl.step(t, -est, yaw, h, adv._raycast_72_bins(pos, yaw, list(walls)), mapped=None, fix=None, fresh=True)
            self.assertTrue(np.isfinite(v).all())
            log.append((t, ctrl.phase, h, float(np.hypot(v[0], v[1])), float(v[2]), float(v[3]), float(np.hypot(*est))))
            if ctrl.phase in ("land", "hold", "cancel"):
                break
            pos = pos + v[:2] * dt
            h = h - v[2] * dt
            yaw = rth.wrap(yaw + v[3] * dt)
        return ctrl, log

    def test_climbs_to_cruise_height_before_moving(self):
        ctrl, log = self._sim((4.0, 0.0), math.pi, 1.2, 1.5, params={"pad_available": False})
        self.assertEqual(ctrl.phase, "land", ctrl.reason)
        moving = [r for r in log if r[3] > 0.05]
        self.assertTrue(moving)
        self.assertGreaterEqual(moving[0][2], 1.42, "moved off at %.2f m" % moving[0][2])
        cruise = [r[2] for r in log if r[1] in ("retrace", "return") and r[3] > 0.2]
        self.assertGreater(min(cruise), 1.40)
        # higher than requested: keep it; above the cap: come down to 2.5 m
        for h0, want in ((2.0, 2.0), (2.8, 2.5)):
            c = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
            c.step(0.0, np.array([-3.0, 0.0]), 0.0, h0, self.adv._raycast_72_bins((3.0, 0.0), 0.0, []), fresh=True)
            self.assertAlmostEqual(c.height, want, places=2)

    def test_no_yaw_chase_near_home_without_pad(self):
        """RTH 2: 200 deg spin 0.3-0.5 m from home while the estimate wandered. Now: heading held within 1 m."""
        for seed in range(4):
            ctrl, log = self._sim((0.7, 0.3), 2.0, 1.5, 1.5, params={"pad_available": False}, walk=0.10, seed=seed)
            turn = sum(abs(r[5]) * 0.05 for r in log if r[6] < 1.0)
            self.assertEqual(ctrl.phase, "land", (seed, ctrl.reason))
            self.assertLess(math.degrees(turn), 2.0, "seed %d turned %.0f deg near home" % (seed, math.degrees(turn)))

    def test_no_pad_skips_align_and_descends_to_handover(self):
        ctrl, log = self._sim((3.0, 1.0), 2.5, 1.2, 1.5, params={"pad_available": False})
        phases = [r[1] for r in log]
        self.assertEqual(ctrl.phase, "land", ctrl.reason)
        self.assertNotIn("align", phases)
        t_arr = next(r[0] for r in log if r[1] == "acquire")
        self.assertLess(log[-1][0] - t_arr, 3.0, "arrival -> land %.1f s" % (log[-1][0] - t_arr))
        self.assertLessEqual(log[-1][2], 0.76)
        self.assertGreaterEqual(log[-1][2], 0.65)
        self.assertLessEqual(max(r[4] for r in log), 0.50 + 1e-9)
        self.assertTrue(any("no pad camera" in e for e in ctrl.events))

    def test_pad_available_keeps_align(self):
        ctrl, log = self._sim((3.0, 1.0), 2.5, 1.05, 1.05)
        self.assertIn("align", [r[1] for r in log])

    def test_clearance_change_during_descent_lands(self):
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
        clear = self.adv._raycast_72_bins((0.0, 0.0), 0.0, [])
        h, t = 1.5, 0.0
        while ctrl.phase != "land" and t < 10.0:
            bins = clear.copy()
            if ctrl._t3_desc and h < 1.2:
                bins[10] = 90  # something 0.9 m away appears during the descent
            v = ctrl.step(t, np.array([0.02, 0.0]), 0.0, h, bins, fresh=True)
            self.assertNotEqual(ctrl.phase, "hold", ctrl.reason)
            h -= v[2] * 0.05
            t += 0.05
        self.assertEqual(ctrl.phase, "land")
        self.assertTrue(any("clearance changed during the descent" in e for e in ctrl.events), ctrl.events)
        self.assertGreater(h, 0.9)

    # --- executive -------------------------------------------------------------------------------

    def _live_rth(self, pos, height_m=1.5):
        oe, adv = self.oe, self.adv
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        adv._seed_ready_exec(ex, t=10.0, pos=pos)
        t = adv._enter_offboard_live(ex, 10.0, is_rth=True, height_m=height_m)
        return ex, t

    def _lose_position(self, ex, t, secs):
        for _ in range(int(secs / 0.05)):
            t += 0.05
            self.adv._refresh_telem(ex, t)
            ex.update_vio(t, quality=55, lag_ms=0.0, source="holdover")
            ex.step(t)
            if ex.state in (self.oe.STATE_LANDING, self.oe.STATE_HOLDING):
                break
        return t

    def test_position_loss_over_checked_home_spot_lands(self):
        oe = self.oe
        ex, t = self._live_rth((0.05, 0.0, -1.0), height_m=1.05)  # the mock holds 1.05 m
        for _ in range(10):  # arrive -> acquire, spot checked (the mock never descends)
            t += 0.05
            self.adv._refresh_telem(ex, t)
            ex.step(t)
        self.assertFalse(ex.rth_ctrl._pad_available, "no update_rth_perception -> no pad steps")
        self.assertEqual(ex.rth_ctrl.phase, "acquire")
        self._lose_position(ex, t, 6.0)
        self.assertEqual(ex.state, oe.STATE_LANDING, ex.last_reason)
        self.assertIn("position lost over the checked home spot", ex.last_reason)

    def test_position_loss_away_from_home_still_holds(self):
        oe = self.oe
        ex, t = self._live_rth((2.0, 0.0, -1.0))
        self._lose_position(ex, t, 6.0)
        self.assertEqual(ex.state, oe.STATE_HOLDING, ex.last_reason)

    def test_perception_feed_turns_pad_steps_on(self):
        oe = self.oe
        ex, t = self._live_rth((2.0, 0.0, -1.0))
        t += 0.05
        ex.update_rth_perception(mapped=None, pad_fix=None, overhead_clear=False, t=t)
        self.adv._refresh_telem(ex, t)
        ex.step(t)
        self.assertTrue(ex.rth_ctrl._pad_available)

    def test_console_requests_1p5_m(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight_console.py")).read()
        self.assertIn("RTH_HEIGHT_M = 1.5", src)
        self.assertIn('{"height_m": RTH_HEIGHT_M', src)



class TestScSwitchRth(unittest.TestCase):
    """SC switch on the transmitter (2026-12-19): SC into up starts RTH (live even with the console in dry-run),
    SC leaving up cancels it to Position; edge-triggered; RTH-started Auto.Land is aborted too, a critical-battery
    landing is not."""

    @classmethod
    def setUpClass(cls):
        for d in (JETSON_DIR, os.path.dirname(os.path.abspath(__file__))):
            if d not in sys.path:
                sys.path.insert(0, d)
        import offboard_exec as oe
        import test_adversarial_nav_ui as adv
        cls.oe, cls.adv = oe, adv

    def _exec(self, dry_run=True, pos=(3.0, 0.0, -1.0)):
        oe = self.oe
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=dry_run), transport=oe.MockTransport())
        self.adv._seed_ready_exec(ex, t=10.0, pos=pos)
        return ex

    def _tick(self, ex, t, sc, nav=None, rc=(0.0, 0.0, 0.0, 0.0), sticks_moving=False):
        oe = self.oe
        if nav is None:
            nav = oe.NAV_OFFBOARD if (ex._mode_cmd_sent_t is not None or ex.state == oe.STATE_ACTIVE_RTH) else oe.NAV_POSCTL
        self.adv._refresh_telem(ex, t, nav=nav, rc=rc, sticks_moving=sticks_moving)
        ex.update_rc(t, rc[0], rc[1], rc[2], rc[3], valid=True, aux=(sc, 0.0, 0.0, 0.0, 0.0, 0.0),
                     sticks_moving=sticks_moving)
        if ex._mode_cmd_sent_t is not None and not ex._mode_cmd_acked:
            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
        ex.step(t)

    def _fly_sc(self, ex, t, seq):
        for sc, n in seq:
            for _ in range(n):
                t += 0.05
                self._tick(ex, t, sc)
        return t

    def _modes(self, ex, since=0):
        return [tuple(c["params"][:3]) for c in ex.transport.commands[since:] if c["command"] == self.oe.CMD_DO_SET_MODE]

    def test_sc_rth_starts_outside_the_fence_and_moves_home(self):
        """Flight #14 run 2 (2026-12-23): SC refused twice at 15.30 and 15.35 m from home, fence 15.0 m."""
        oe = self.oe
        ex = self._exec(dry_run=True, pos=(15.35, 0.0, -1.4))
        ex.home.update(n=0.0, e=0.0)
        t = self._fly_sc(ex, 10.0, [(0.0, 5), (1.0, 60)])
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH, ex.last_reason)
        self.assertGreater(ex._fence_radius(), 15.35)
        # the way back may lead outwards first (round a corner): not clamped, but still limited
        v = ex._apply_safety_shield(t, 0.3, 0.0, 0.0, 0.0)
        self.assertNotIn("geofence_xy_clamp", v[4])
        ex._lpos["x"] = 15.35 + ex.cfg.geofence_rth_margin_m
        self.assertIn("geofence_xy_clamp", ex._apply_safety_shield(t, 0.3, 0.0, 0.0, 0.0)[4])
        ex._lpos["x"] = 15.35
        # a mission or idle state keeps the normal fence
        ex.state = oe.STATE_ACTIVE_MISSION
        self.assertEqual(ex._fence_radius(), 15.0)
        self.assertIn("geofence_xy_clamp", ex._apply_safety_shield(t, 0.3, 0.0, 0.0, 0.0)[4])

    def test_rth_outside_the_fence_still_needs_height_limits_and_missions_the_radius(self):
        oe = self.oe
        ex = self._exec(dry_run=True, pos=(15.35, 0.0, -3.6))  # too high
        ex.home.update(n=0.0, e=0.0)
        ex._lpos["dist_bottom"] = 3.6
        ok, msg = ex.start_rth(10.0)
        self.assertFalse(ok)
        self.assertIn("geofence_ok", msg)
        ex = self._exec(dry_run=True, pos=(15.35, 0.0, -1.4))
        ex.home.update(n=0.0, e=0.0)
        self.assertTrue(any(f.startswith("geofence_ok") for f in ex.check_entry_ready(10.0)["failures"]))

    def test_sc_up_starts_live_rth_and_middle_cancels(self):
        oe = self.oe
        ex = self._exec(dry_run=True)
        t = self._fly_sc(ex, 10.0, [(0.0, 5), (1.0, 60)])
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH, ex.last_reason)
        self.assertFalse(ex.cfg.dry_run, "an SC RTH is live")
        self.assertTrue(ex.status(t)["rc_rth"]["active"])
        self.assertGreater(len(ex.transport.setpoints), 0, "setpoints really sent")
        n = len(ex.transport.commands)
        t = self._fly_sc(ex, t, [(0.0, 4)])
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertIn("SC switch left up", ex.last_reason)
        self.assertEqual(self._modes(ex, n), [oe.PX4_MODE_POSCTL])
        ex.update_status(t + 0.1, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        self.assertTrue(ex.cfg.dry_run, "back to dry-run at disarm")

    def test_sc_already_up_does_nothing_until_cycled(self):
        oe = self.oe
        ex = self._exec()
        t = self._fly_sc(ex, 10.0, [(1.0, 40)])
        self.assertEqual(ex.state, oe.STATE_IDLE)
        t = self._fly_sc(ex, t, [(0.0, 5), (1.0, 5)])
        self.assertIn(ex.state, (oe.STATE_ENTERING, oe.STATE_ACTIVE_RTH))

    def test_stick_cancel_then_sc_needs_cycle(self):
        oe = self.oe
        ex = self._exec(dry_run=False)
        t = self._fly_sc(ex, 10.0, [(0.0, 3), (1.0, 60)])
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        t += 0.05
        self._tick(ex, t, 1.0, rc=(0.0, 0.4, 0.0, 0.0), sticks_moving=True)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        t = self._fly_sc(ex, t, [(1.0, 20)])
        self.assertEqual(ex.state, oe.STATE_CANCELLED, "SC still up: no restart")
        t = self._fly_sc(ex, t, [(0.0, 5), (1.0, 5)])
        self.assertIn(ex.state, (oe.STATE_ENTERING, oe.STATE_ACTIVE_RTH))

    def test_sc_up_refused_on_ground_stays_dry_run(self):
        oe = self.oe
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=True), transport=oe.MockTransport())
        self.adv._seed_ready_exec(ex, t=10.0)
        ex.update_land_detected(10.0, landed=True, ground_contact=True)
        t = 10.0
        for sc in (0.0, 0.0, 1.0, 1.0, 1.0, 1.0):
            t += 0.05
            self.adv._refresh_telem(ex, t, nav=oe.NAV_POSCTL, landed=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(sc, 0, 0, 0, 0, 0))
            ex.step(t)
        self.assertNotIn(ex.state, (oe.STATE_ENTERING, oe.STATE_ACTIVE_RTH))
        self.assertTrue(ex.cfg.dry_run)
        self.assertTrue(any("SC up: RTH refused" in e for e in ex.events), list(ex.events)[-3:])

    def test_sc_middle_aborts_rth_auto_land_not_battery_land(self):
        oe = self.oe
        ex = self._exec(dry_run=False)
        t = self._fly_sc(ex, 10.0, [(0.0, 3), (1.0, 60)])
        ex._initiate_landing(t, "rth_land")
        ex._land_accepted = True
        n = len(ex.transport.commands)
        for _ in range(4):
            t += 0.05
            self._tick(ex, t, 0.0, nav=oe.NAV_AUTO_LAND)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertEqual(self._modes(ex, n), [oe.PX4_MODE_POSCTL])
        # critical-battery landing: SC to middle does not abort it
        ex2 = self._exec(dry_run=False)
        t = self._fly_sc(ex2, 10.0, [(0.0, 3), (1.0, 60)])
        ex2._initiate_landing(t, "critical_battery_land")
        ex2._land_accepted = True
        n = len(ex2.transport.commands)
        for _ in range(4):
            t += 0.05
            self._tick(ex2, t, 0.0, nav=oe.NAV_AUTO_LAND)
        self.assertEqual(ex2.state, oe.STATE_LANDING)
        self.assertEqual(self._modes(ex2, n), [])

    def test_one_bad_rc_frame_does_not_cancel_the_landing(self):
        """Flight #14 run 2 (2026-12-23), sess265_log101: aux1 1.0 -> -1.0 -> 1.0 within 8 ms while RTH was landing."""
        oe = self.oe
        ex = self._exec(dry_run=False)
        t = self._fly_sc(ex, 10.0, [(0.0, 3), (1.0, 60)])
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        t = self._fly_sc(ex, t, [(-1.0, 1), (1.0, 6), (0.53, 1), (1.0, 6), (-1.0, 2), (1.0, 2)])
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        ex._initiate_landing(t, "rth_land")
        ex._land_accepted = True
        n = len(ex.transport.commands)
        for sc in (1.0, -1.0, 1.0, 1.0, 1.0, 1.0):
            t += 0.05
            self._tick(ex, t, sc, nav=oe.NAV_AUTO_LAND)
        self.assertEqual(ex.state, oe.STATE_LANDING)
        self.assertEqual(self._modes(ex, n), [])

    def test_bad_rc_frame_does_not_start_rth(self):
        ex = self._exec(dry_run=True)
        self._fly_sc(ex, 10.0, [(0.0, 5), (1.0, 1), (0.0, 10)])
        self.assertEqual(ex.state, self.oe.STATE_IDLE)

    def test_switch_off_when_unmapped_index(self):
        oe = self.oe
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=True, rc_rth_aux_index=None), transport=oe.MockTransport())
        self.adv._seed_ready_exec(ex, t=10.0, pos=(3.0, 0.0, -1.0))
        t = self._fly_sc(ex, 10.0, [(0.0, 3), (1.0, 10)])
        self.assertEqual(ex.state, oe.STATE_IDLE)



class TestHomeAnchorFlight12(unittest.TestCase):
    """2026-12-21: flight #12 RTH 3 (sess261/log102, bag rec_20261220_092257) handed off to Auto.Land 0.19 m from
    EKF home and landed ~1.1 m from the take-off spot. The lidar home snapshot matches return scans to the scans taken
    while hovering after take-off; RTH aims at home + the measured EKF error (rth.py home_shift)."""

    FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "flight12_home_anchor.npz")

    @classmethod
    def setUpClass(cls):
        for d in (JETSON_DIR, os.path.join(os.path.dirname(JETSON_DIR), "loopclose"),
                  os.path.dirname(os.path.abspath(__file__))):
            if d not in sys.path:
                sys.path.insert(0, d)
        import home_anchor
        import rth
        import offboard_exec as oe
        import test_adversarial_nav_ui as adv
        cls.ha, cls.rth, cls.oe, cls.adv = home_anchor, rth, oe, adv

    def _replay(self, k):
        D = np.load(self.FIX)
        rows, pts = D["f%d_rows" % k], D["f%d_pts" % k]
        A = self.ha.HomeScanAnchor()
        out, i0 = [], 0
        A.max_cap = 0
        for r in rows:
            n_p = int(r[7])
            L = pts[i0:i0 + n_p].astype(np.float64)
            i0 += n_p
            st = A.on_scan(r[0], L, (r[1], r[2]), r[3], r[4], r[5], bool(r[6]))
            A.max_cap = max(A.max_cap, A.n_cap)
            out.append((r[0], st, A.err, A.inside, (r[1], r[2])))
        return A, out

    def test_flight12_rth3_locks_on_the_real_error(self):
        """Independent scan-to-scan ICP (start-hover cloud, scipy) put RTH 3's EKF error at ~(-1.1, +0.22) m N/E."""
        A, out = self._replay(3)
        self.assertGreaterEqual(A.max_cap, 12)
        locks = [o for o in out if o[1] == "lock" and o[0] > 50.0]
        self.assertTrue(locks, "no lock on RTH 3")
        t_lock, err = locks[0][0], locks[0][2]
        self.assertLess(t_lock, 84.0, "lock at %.1f s, RTH reached home at 83.1 s" % t_lock)
        self.assertLess(math.hypot(err[0] + 1.15, err[1] - 0.25), 0.20, err)
        for o in locks:
            self.assertLess(math.hypot(o[2][0] + 1.15, o[2][1] - 0.25), 0.25, o)

    def test_flight12_rth2_locks_and_rth1_stays_small(self):
        _, out2 = self._replay(2)
        locks2 = [o for o in out2 if o[1] == "lock" and o[0] > 50.0]
        self.assertTrue(locks2)
        self.assertLess(locks2[0][0], 86.0)
        for o in locks2:  # scipy reference ~(-0.23, +0.26)
            self.assertLess(math.hypot(o[2][0] + 0.23, o[2][1] - 0.30), 0.25, o)
        _, out1 = self._replay(1)
        for o in out1:  # RTH 1 "landed OK"; the hall has a second ICP minimum 0.5-0.6 m north
            if o[1] == "lock" and o[0] > 50.0:
                self.assertLess(math.hypot(*o[2]), 0.50, o)

    def test_no_lock_outside_the_radius_and_reset_on_disarm(self):
        for k in (1, 2, 3):
            A, out = self._replay(k)
            for o in out:
                if o[1] == "far":
                    self.assertIsNone(o[2])
            A.on_scan(200.0, np.zeros((5, 2)), (0.0, 0.0), 0.0, 0.0, 0.0, False)
            self.assertIsNone(A.grid)
            self.assertFalse(A.status()["ok"])

    def test_search_must_outscore_the_uncorrected_match_before_first_lock(self):
        anchor = self.ha.HomeScanAnchor()
        anchor.grid = object()
        anchor.centre = (0.0, 0.0)
        anchor._search = lambda *args, **kw: (np.array([0.8, 0.0, 0.0]), None)

        def icp(grid, points, prior):
            count = 50 if prior[0] > 0.5 else 48
            return {"pose": prior, "rank": 3, "n": 80, "inl": count / 80,
                    "n_d10": count, "inl_vis": 0.8, "med_res": 0.03}

        anchor._icp = icp
        for t in (1.0, 1.3, 1.6):
            result = anchor.on_scan(t, np.zeros((80, 2)), (0.0, 0.0), 0.0, 1.0, 0.0, True)
            self.assertEqual(result, "ambig")
        self.assertFalse(anchor.status()["ok"])

    def test_synthetic_room_offsets(self):
        """Box room 6 x 4 m with an inner corner; EKF offset (0.8, -0.4) on return -> lock within 0.10 m."""
        rng = np.random.RandomState(3)
        walls = [((-2.0, 4.0), (-1.5, -1.5)), ((-2.0, 4.0), (2.5, 2.5)), ((-2.0, -2.0), (-1.5, 2.5)),
                 ((4.0, 4.0), (-1.5, 2.5)), ((1.0, 2.0), (1.0, 1.0)), ((1.0, 1.0), (1.0, 2.5))]

        def scan(px, py, yaw):
            out = []
            for a in np.radians(np.arange(0, 360, 2.0)):
                c, s_ = math.cos(a + yaw), math.sin(a + yaw)
                best = 9.0
                for (x0, x1), (y0, y1) in walls:
                    if abs(x1 - x0) < 1e-9 and abs(c) > 1e-9:
                        tt = (x0 - px) / c
                        yy = py + tt * s_
                        if tt > 0 and min(y0, y1) <= yy <= max(y0, y1):
                            best = min(best, tt)
                    if abs(y1 - y0) < 1e-9 and abs(s_) > 1e-9:
                        tt = (y0 - py) / s_
                        xx = px + tt * c
                        if tt > 0 and min(x0, x1) <= xx <= max(x0, x1):
                            best = min(best, tt)
                if best < 8.5:
                    r = best + rng.normal(0, 0.01)
                    out.append((r * math.cos(a), r * math.sin(a)))
            return np.array(out)

        for off in ((0.8, -0.4), (0.0, 0.0)):
            A = self.ha.HomeScanAnchor()
            t = 0.0
            for i in range(20):  # hover over the take-off spot (FLU x = N, y = -E)
                t += 0.17
                A.on_scan(t, scan(0.0, 0.0, 0.0), (0.0, 0.0), 0.0, 1.2, 0.0, True)
            A.force_finish()
            self.assertIsNotNone(A.grid)
            st = None
            for i in range(30):  # back near home, truth (0.3, -0.2) N/E, EKF = truth + off
                t += 0.17
                tn, te = 0.3, -0.2
                st = A.on_scan(t, scan(tn, -te, -0.3), (tn + off[0], te + off[1]), 0.3, 1.2, 0.1, True)
            self.assertTrue(A.locked, st)
            self.assertLess(math.hypot(A.err[0] - off[0], A.err[1] - off[1]), 0.10, (off, A.err))

    def _rth_run(self, d, shift_from=1.5, shift_after_acquire=False, pending_s=0.0, max_s=90.0):
        """Return via step_exec; estimate = truth + d. The snapshot error (d) is fed within shift_from m of home."""
        rth, adv = self.rth, self.adv
        ctrl = rth.Return(0.0, height=1.5, params={"pad_available": False})
        pos = np.array([4.0, 0.0])
        yaw, h, dt = math.pi, 1.5, 0.05
        t_acq = None
        log = []
        for i in range(int(max_s / dt)):
            t = i * dt
            est = pos + np.asarray(d)
            near = np.hypot(*pos) < shift_from
            if ctrl.phase == "acquire" and t_acq is None:
                t_acq = t
            give = near and (not shift_after_acquire or (t_acq is not None and t - t_acq >= pending_s))
            obs = {"t": t, "pos_ned": (est[0], est[1], -h), "yaw": yaw, "h": h,
                   "bins": adv._raycast_72_bins(pos, yaw, []), "home": {"valid": True, "n": 0.0, "e": 0.0},
                   "fresh": True, "bins_fresh": True, "h_valid": True, "vio_required": False,
                   "home_shift": tuple(d) if give else None,
                   "home_pending": bool(near and not give)}
            out = ctrl.step_exec(obs)
            v = np.array([out["vn"], out["ve"], out["vd"], out["yaw_rate"]])
            log.append((t, ctrl.phase, float(np.hypot(*pos))))
            if ctrl.phase in ("land", "hold", "cancel"):
                break
            pos = pos + v[:2] * dt
            h = h - v[2] * dt
            yaw = rth.wrap(yaw + v[3] * dt)
        return ctrl, pos, log

    def test_rth_lands_on_the_real_home_with_the_shift(self):
        d = (-1.15, 0.25)  # flight #12 RTH 3
        ctrl, pos, _ = self._rth_run(d, shift_from=0.0)  # never fed: the flown behaviour
        self.assertEqual(ctrl.phase, "land", ctrl.reason)
        self.assertGreater(np.hypot(*pos), 1.0)
        ctrl, pos, log = self._rth_run(d)
        self.assertEqual(ctrl.phase, "land", ctrl.reason)
        self.assertLess(np.hypot(*pos), 0.32, pos)
        self.assertTrue(any("lidar pictures" in e for e in ctrl.events))

    def test_rth_late_lock_in_acquire_flies_back_instead_of_holding(self):
        for d in ((-1.15, 0.25), (-0.23, 0.30)):
            ctrl, pos, log = self._rth_run(d, shift_after_acquire=True, pending_s=2.4)
            self.assertEqual(ctrl.phase, "land", (d, ctrl.reason))
            self.assertLess(np.hypot(*pos), 0.32, (d, pos))
            phases = [r[1] for r in log]
            i_acq = phases.index("acquire")
            if math.hypot(*d) > 0.25:
                self.assertIn("return", phases[i_acq:], d)

    def test_rth_pending_wait_is_bounded(self):
        """Snapshot matching but never locking (RTH 1's two-minima hall): descend after home_anchor_wait_s."""
        ctrl, pos, log = self._rth_run((0.0, 0.0), shift_after_acquire=True, pending_s=1e9)
        self.assertEqual(ctrl.phase, "land", ctrl.reason)
        t_acq = next(r[0] for r in log if r[1] == "acquire")
        self.assertLess(log[-1][0] - t_acq, 3.0 + 3.0)

    def test_home_shift_below_hover_floor_keeps_the_existing_hold(self):
        ctrl = self.rth.Return(0.0, height=1.05, params={"pad_available": False})
        ctrl.phase = "acquire"
        ctrl.arrival = 10.0
        out = ctrl.step_exec({
            "t": 10.1, "pos_ned": (0.0, 0.0, -0.45), "yaw": 0.0, "h": 0.45,
            "bins": np.full(72, 800, dtype=np.uint16),
            "home": {"valid": True, "n": 0.0, "e": 0.0},
            "fresh": True, "bins_fresh": True, "h_valid": True,
            "vio_required": False, "home_shift": (0.46, 0.0),
        })
        self.assertEqual(ctrl.phase, "hold")
        self.assertEqual((out["vn"], out["ve"], out["vd"]), (0.0, 0.0, 0.0))

    def test_shift_frozen_once_descending(self):
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
        ctrl._t3_desc = True
        ctrl._update_home_shift(0.0, (1.0, 0.0), True)
        self.assertEqual(list(ctrl._home_shift), [0.0, 0.0])
        self.assertFalse(ctrl._home_pending)
        ctrl._t3_desc = False
        ctrl._update_home_shift(0.0, (5.0, 0.0), False)  # above home_shift_max_m
        self.assertEqual(list(ctrl._home_shift), [0.0, 0.0])
        ctrl._update_home_shift(0.0, (float("nan"), 0.0), False)
        self.assertEqual(list(ctrl._home_shift), [0.0, 0.0])

    def test_executive_home_anchor_gating(self):
        ex = self.oe.OffboardExecutive(self.oe.ExecConfig())
        self.assertEqual(ex._home_anchor_obs(10.0), (None, False))
        ha = {"ok": True, "ready": True, "inside": True, "err_n": -1.2, "err_e": 0.25, "lock_age_s": 0.3,
              "snap_age_s": 0.2}
        ex.update_home_anchor(10.0, ha)
        self.assertEqual(ex._home_anchor_obs(10.2), ((-1.2, 0.25), False))
        self.assertEqual(ex._home_anchor_obs(12.0), (None, False))  # file not refreshed
        ex.update_home_anchor(10.0, dict(ha, lock_age_s=3.0))
        self.assertEqual(ex._home_anchor_obs(10.1), (None, True))  # old lock: matching, not locked now
        ex.update_home_anchor(10.0, dict(ha, ok=False))
        self.assertEqual(ex._home_anchor_obs(10.1), (None, True))
        ex.update_home_anchor(10.0, dict(ha, ok=False, inside=False))
        self.assertEqual(ex._home_anchor_obs(10.1), (None, False))
        ex.update_home_anchor(10.0, dict(ha, err_n=3.0))
        self.assertEqual(ex._home_anchor_obs(10.1), (None, True))
        ex.cfg.home_anchor_enabled = False
        ex.update_home_anchor(10.0, ha)
        self.assertEqual(ex._home_anchor_obs(10.1), (None, False))


class TestFlight13Fixes(unittest.TestCase):
    """2026-12-21 flight #13 (sess262/log100-101): Auto-Map took a 581-cell map over the 4892-cell hall map, lidar
    position ended ~4 m from home and RTH stood still 38 s and 16.5 s with only belly velocity left. Fixtures: both
    maps and the first 9 s of scans of both flights (EKF poses, map frame FLU)."""

    FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "flight13_automap.npz")

    @classmethod
    def setUpClass(cls):
        TestHomeAnchorFlight12.setUpClass.__func__(cls)
        import nav_primitives
        import offboard_node
        import pos_supervisor
        from scan_loc import GridMap
        cls.nav, cls.node, cls.ps = nav_primitives, offboard_node, pos_supervisor
        cls.D = np.load(cls.FIX)
        cls.tmp = tempfile.mkdtemp()
        for name, mt in (("hall", 1000.0), ("small", 2000.0)):  # the small map is the newest, as in the flight
            g = GridMap.build(np.repeat(cls.D[name + "_mm"] * 1e-3, 3, axis=0), res=0.05, min_hits=2)
            q = cls.D[name + "_poses"].astype(float)
            p = os.path.join(cls.tmp, name + ".npz")
            cls.ps._atomic_save_grid(g, p, poses=np.column_stack([np.arange(len(q)), q]))
            os.utime(p, (mt, mt))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _scans(self, k):
        rows, mm = self.D["f%d_rows" % k], self.D["f%d_mm" % k]
        i = np.concatenate([[0], np.cumsum(rows[:, 5].astype(int))])
        for j, r in enumerate(rows):
            ek = (r[1], -r[2], -r[4], 0.0, 0.0, 0.0, 0.0, 0.0, -r[3], r[4])
            yield float(r[0]), (mm[i[j]:i[j + 1]] * 1e-3).astype(np.float32), ek

    def _auto(self, k, t_from, **kw):
        kw.setdefault("probe_scans", 8)  # the fixture is 9 s long, the default 12 scans need 5 s
        am = self.ps.AutoMap(mode="auto", map_dir=self.tmp, **kw)
        for t, L, ek in self._scans(k):
            if t < t_from:
                continue
            am.add_probe(t, L, ek)
            if am.probe_ready(t):
                am.run_match()
                if am.status != "searching":
                    break
        return am

    # --- Auto-Map --------------------------------------------------------------------------------

    def test_hall_map_wins_over_the_newer_small_map(self):
        for k in (1, 2):
            for t_from in (0.0, 0.5, 1.0, 2.0):
                am = self._auto(k, t_from)
                self.assertEqual((am.status, am.active_map), ("matched", "hall.npz"), (k, t_from, am.info))
                x, y, yaw = am.prior_from_hint((0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 1.0))
                self.assertLess(math.hypot(x + 0.4, y + 0.1), 0.8, (k, t_from, x, y))
                self.assertLess(abs(self.ps.wrap_pi(yaw - math.radians(186.0))), math.radians(10.0), (k, t_from, yaw))

    def test_small_map_is_kept_aside_then_taken(self):
        ps = self.ps
        am = ps.AutoMap(mode="auto", map_dir=self.tmp)
        small, hall = [os.path.join(self.tmp, n) for n in ("small.npz", "hall.npz")]
        asked = []

        def fake(paths, scans, ekfs, **kw):
            asked.append(list(paths))
            if small not in paths:
                return {"matched": False, "candidates_checked": 1, "elapsed": 0.1}
            return {"matched": True, "path": small, "pose0": [0, 0, 0], "ekf0": [0, 0, 0], "match_score": 0.85,
                    "fuller_paths": [hall], "candidates_checked": 2, "elapsed": 0.1}

        ek = (0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1)
        L = np.ones((40, 2), np.float32)
        with mock.patch.object(ps, "_worker_match_candidates", fake), \
                mock.patch.object(ps, "_payload_to_grid", lambda r: "grid"):
            t = 0.0
            while am.status == "searching" and t < 60.0:
                t += 0.2
                if am.pending_due(t):
                    am.adopt_pending()
                    break
                am.add_probe(t, L, ek)
                if am.probe_ready(t):
                    am.run_match()
                self.assertTrue(am.status != "searching" or am.hold_self_map(t))
        self.assertEqual((am.status, am.active_map), ("matched", "small.npz"))
        self.assertLess(t, 18.0)  # first search after 12 scans (4.8 s) + fuller_wait_s 12 s
        self.assertEqual(asked[0], [small, hall])
        self.assertTrue(len(asked) >= 2 and all(a == [hall] for a in asked[1:]), asked)

    def test_new_small_map_waits_for_the_saved_ones_but_not_forever(self):
        am = self.ps.AutoMap(mode="auto", map_dir=self.tmp)
        self.assertTrue(am.hold_self_map(100.0))      # nothing tried yet
        am._first_search_t, am._search_attempts = 100.0, 3
        self.assertTrue(am.hold_self_map(120.0))
        self.assertFalse(am.hold_self_map(131.0))     # search_hold_s used up
        am._search_attempts = am.max_search_attempts
        self.assertFalse(am.hold_self_map(101.0))

    def test_largest_map_never_drops_out_of_the_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            for i, size in enumerate((90000, 5000, 5000, 5000, 5000, 5000, 5000)):  # the largest is the oldest
                p = os.path.join(td, "m%d.npz" % i)
                with open(p, "wb") as f:
                    f.write(b"x" * size)
                os.utime(p, (1000.0 + i, 1000.0 + i))
            got = [os.path.basename(p) for p in self.ps.discover_candidate_maps(td, max_candidates=5)]
        self.assertEqual(got, ["m6.npz", "m5.npz", "m4.npz", "m3.npz", "m0.npz"])

    def test_fuller_map_rule(self):
        w = self.ps._fuller_map_wins
        self.assertTrue(w(4892, 0.70, 0.9, 781, 0.85, 1.2))
        self.assertFalse(w(781, 0.85, 1.2, 4892, 0.70, 0.9))
        self.assertFalse(w(4892, 0.60, 0.9, 781, 0.85, 1.2))  # too much worse: probably another place
        self.assertTrue(w(1000, 0.80, 1.1, 900, 0.85, 1.0))   # similar size: by score, as before

    # --- RTH on belly velocity -------------------------------------------------------------------

    def _move(self, ex, t):
        """Telemetry of a drone that flies the last command exactly."""
        lp, c = ex._lpos, ex._last_cmd_out
        v, w = (c["vel_ned"], c["yawspeed"] or 0.0) if c and c["vel_ned"] else ((0.0, 0.0, 0.0), 0.0)
        pos = [lp[k] + v[i] * 0.05 for i, k in enumerate("xyz")]
        self.adv._refresh_telem(ex, t, pos=pos, vel=v, yaw=self.rth.wrap(lp["heading"] + w * 0.05), h=-pos[2],
                                bins=np.full(72, 1200, dtype=np.uint16))  # open hall

    def _outage(self, ex, t, secs, vel_src="belly", source="none", suspect=False):
        """Position lost for `secs`; stops when the executive leaves RTH."""
        cmds = []
        for _ in range(int(round(secs / 0.05))):
            t += 0.05
            self._move(ex, t)
            ex.update_vio(t, quality=0, lag_ms=0.0, source=source, vel_src=vel_src, ekf_vel_suspect=suspect)
            ex.step(t)
            cmds.append(ex._last_cmd_out)
            if ex.state != self.oe.STATE_ACTIVE_RTH:
                break
        return t, cmds

    def _rth(self):
        ex, t = TestFlight10Fixes._live_rth(self, (6.0, 0.0, -1.5))
        ex.rth_ctrl = self.rth.Return(0.0, height=1.5)  # drop the 5 m ring _live_rth put round the drone
        for _ in range(20):
            t += 0.05
            self._move(ex, t)
            ex.step(t)
        self.assertEqual(ex.state, self.oe.STATE_ACTIVE_RTH)
        return ex, t

    def test_rth_goes_on_slowly_on_belly_velocity_then_holds(self):
        ex, t0 = self._rth()
        t, cmds = self._outage(ex, t0, 60.0)
        self.assertEqual(ex.state, self.oe.STATE_HOLDING, ex.last_reason)
        # 30 s of allowance, then the usual 5 s drop timeout
        self.assertAlmostEqual(t - t0, 35.0, delta=1.0)
        aided = cmds[20:int(29.0 / 0.05)]
        speed = [math.hypot(*c["vel_ned"][:2]) for c in aided]
        self.assertLessEqual(max(speed), 0.30 + 1e-6)
        self.assertTrue(max(speed) > 0.1 or max(abs(c["yawspeed"]) for c in aided) > 0.05, "RTH stood still")
        self.assertLessEqual(max(abs(c["yawspeed"]) for c in aided), 0.5 * 0.244 + 1e-6)
        end = [math.hypot(*c["vel_ned"][:2]) for c in cmds[-60:]]
        self.assertLess(max(end), 0.05, "still moving after the allowance ran out")

    def test_no_belly_velocity_or_a_suspect_ekf_still_holds(self):
        for kw in ({"vel_src": "none"}, {"vel_src": "vio"}, {"suspect": True}, {"source": "land"}):
            ex, t0 = self._rth()
            t, cmds = self._outage(ex, t0, 20.0, **kw)
            self.assertEqual(ex.state, self.oe.STATE_HOLDING, kw)
            self.assertLess(t - t0, 6.0, kw)

    def test_one_bad_velocity_reading_does_not_stop_rth_on_a_lidar_position(self):
        # Flight #15 run 3 (2026-12-23 16:51): the 6 s ekf_vel_suspect latch outlasted the 5 s drop timeout.
        ex, t0 = self._rth()
        t, cmds = self._outage(ex, t0, 6.5, source="lidar", suspect=True)
        self.assertEqual(ex.state, self.oe.STATE_ACTIVE_RTH, ex.last_reason)
        self.assertLessEqual(max(math.hypot(*c["vel_ned"][:2]) for c in cmds[20:]), ex.cfg.vio_degraded_speed_ms + 1e-6)
        ex, t0 = self._rth()  # lasting: it still holds
        t, _ = self._outage(ex, t0, 20.0, source="lidar", suspect=True)
        self.assertEqual(ex.state, self.oe.STATE_HOLDING)
        self.assertAlmostEqual(t - t0, 9.0, delta=1.0)
        ex, t0 = self._rth()  # VIO or lidar odometry is no map position: as before
        t, _ = self._outage(ex, t0, 20.0, source="lidar_odom", suspect=True)
        self.assertLess(t - t0, 6.0)

    def test_mission_never_goes_on_with_belly_velocity(self):
        ex, t = self._rth()
        ex.state = self.oe.STATE_ACTIVE_MISSION
        for _ in range(int(6.0 / 0.05)):
            t += 0.05
            ex.update_vio(t, quality=0, source="none", vel_src="belly")
            ex._check_vio_health(t)
        self.assertEqual(ex.state, self.oe.STATE_HOLDING)

    def test_mission_goes_on_with_belly_velocity_only_when_asked(self):
        ex, t0 = self._rth()
        ex.state, ex.cfg.vel_aid_mission, t = self.oe.STATE_ACTIVE_MISSION, True, t0
        while ex.state == self.oe.STATE_ACTIVE_MISSION and t < t0 + 60.0:
            t += 0.05
            ex.update_vio(t, quality=0, source="none", vel_src="belly")
            ex._check_vio_health(t)
        self.assertEqual(ex.state, self.oe.STATE_HOLDING)
        self.assertAlmostEqual(t - t0, 35.0, delta=1.0)   # the same allowance as RTH

    def test_fc_failsafe_is_not_reported_as_the_pilot(self):
        for failsafe, word in ((True, "FC failsafe"), (False, "pilot_override")):
            ex, t = self._rth()
            self._move(ex, t + 0.05)
            ex.update_status(t + 0.05, self.oe.ARMING_STATE_ARMED, 1, failsafe=failsafe)  # Altitude
            ex.step(t + 0.05)
            self.assertEqual(ex.state, self.oe.STATE_CANCELLED)
            self.assertTrue(ex.last_reason.startswith(word), ex.last_reason)

    def test_flickering_position_does_not_renew_the_allowance(self):
        ex, t = self._rth()
        for _ in range(6):
            t, _ = self._outage(ex, t, 9.0)
            if ex.state != self.oe.STATE_ACTIVE_RTH:
                break
            t += 0.05
            self._move(ex, t)   # one healthy tick
            ex.step(t)
        self.assertEqual(ex.state, self.oe.STATE_HOLDING)
        self.assertGreater(ex._vel_aid_used, 29.0)

    def test_vel_src_comes_from_the_supervisor_file(self):
        ex = self.oe.OffboardExecutive(self.oe.ExecConfig())
        self.node.ingest_vio_json(ex, {"q": 0, "lag_ms": 5.0, "source": "none", "vel_src": "belly"}, 50.0)
        self.assertTrue(ex._vel_aided(50.1))
        self.assertFalse(ex._vel_aided(51.5))
        self.node.ingest_vio_json(ex, {"q": 0, "lag_ms": 5.0, "source": "none", "vel_src": "none"}, 51.5)
        self.assertFalse(ex._vel_aided(51.5))

    # --- commit 6a95e1c (same flight) --------------------------------------------------------------

    def test_near_home_yaw_held_with_breadcrumbs_and_pad_guidance_on(self):
        """The target at crumb 0 is home itself; it used to switch the near-home yaw hold off (150-230 deg spins)."""
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": True})
        ctrl.set_breadcrumbs([(0.0, 0.0), (0.4, 0.2), (0.7, 0.3)], home_ne=(0.0, 0.0))
        pos, yaw, turn = np.array([0.7, 0.3]), 2.0, 0.0
        for i in range(600):
            v = ctrl.step(i * 0.05, -pos, yaw, 1.5, self.adv._raycast_72_bins(pos, yaw, []), fresh=True)
            if ctrl.phase not in ("face", "return", "retrace"):
                break
            turn += abs(v[3]) * 0.05
            pos, yaw = pos + v[:2] * 0.05, self.rth.wrap(yaw + v[3] * 0.05)
        self.assertIn(ctrl.phase, ("acquire", "align"), ctrl.reason)
        self.assertLess(math.degrees(turn), 5.0)

    def test_no_acquire_return_ping_pong_at_30_cm(self):
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
        ctrl.phase, ctrl.arrival, ctrl._acquire_home_shift = "acquire", 0.0, np.zeros(2)
        clear = self.adv._raycast_72_bins((0.0, 0.0), 0.0, [])
        ctrl.step(0.05, np.array([0.28, 0.0]), 0.0, 1.5, clear, fresh=True)
        self.assertNotEqual(ctrl.phase, "return")
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
        ctrl.phase, ctrl.arrival, ctrl._acquire_home_shift = "acquire", 0.0, np.zeros(2)
        ctrl.step(0.05, np.array([0.50, 0.0]), 0.0, 1.5, clear, fresh=True)
        self.assertEqual(ctrl.phase, "return")

    def test_turn_takes_the_short_way_below_160_deg(self):
        ap = self.nav.ActivePerceptionYaw()
        tex = {"t": 1.0, "tex": 25.0, "L": 5.0, "C": 25.0, "R": 60.0}  # richer to the right
        for deg in (-120.0, -150.0, -158.0):
            self.assertEqual(ap.choose_turn_dir(0.0, math.radians(deg), ir_tex=tex, now_t=1.05), -1, deg)
        self.assertEqual(ap.choose_turn_dir(0.0, math.radians(150.0), ir_tex=dict(tex, L=60.0, R=5.0), now_t=1.05), 1)

    def test_textured_scene_keeps_the_turn_rate_up(self):
        ap = self.nav.ActivePerceptionYaw()
        tex = {"t": 1.0, "tex": 30.0, "L": 40.0, "C": 40.0, "R": 40.0}
        kw = dict(pos_source="vio", vio_quality=50, n_feat=5, now_t=1.05)
        self.assertGreaterEqual(ap.evaluate(ir_tex=tex, **kw)["yaw_scale"], 0.55 - 1e-9)
        self.assertLess(ap.evaluate(ir_tex=dict(tex, tex=10.0), **kw)["yaw_scale"], 0.40)

    def test_home_anchor_ignores_fast_scans(self):
        A = self.ha.HomeScanAnchor()
        A.grid, A.centre = object(), (0.0, 0.0)
        L = np.ones((80, 2))
        self.assertEqual(A.on_scan(1.0, L, (0.0, 0.0), 0.0, 1.0, 0.50, True), "fast")
        self.assertEqual(A.stats["match"], 0)

    def test_home_shift_deadband_once_locked(self):
        ctrl = self.rth.Return(0.0, height=1.5, params={"pad_available": False})
        ctrl._update_home_shift(0.0, (0.40, 0.0), False)
        s0 = ctrl._home_shift.copy()
        self.assertAlmostEqual(float(s0[0]), 0.40, delta=0.01)
        ctrl._update_home_shift(0.1, (0.45, 0.0), False)   # 5 cm jitter
        self.assertEqual(list(ctrl._home_shift), list(s0))
        ctrl._update_home_shift(0.2, (0.60, 0.0), False)
        self.assertGreater(float(ctrl._home_shift[0]), 0.41)


if __name__ == "__main__":
    unittest.main()


def _v_air(source="vio", am=None, armed=2, landed=False):
    return {"t": 0.0, "age": 0.1, "source": source, "auto_map": am or {},
            "fc": {"land": {"landed": landed}, "status": {"arming_state": armed, "age": 0.1}}}


class TestFlight14Console(unittest.TestCase):
    """What the pilot must see and hear on flight #14 (2026-12-23): map lock, lost position, why RTH waits."""

    def setUp(self):
        import flight_console as fc
        self.fc = fc

    def test_map_note(self):
        mn = self.fc.map_note
        full = {"status": "matched", "active_map": "hall_ba_20261222.npz", "lock": "sure"}
        self.assertEqual(mn(full), ("", True))
        self.assertFalse(mn(dict(full, lock="checking"))[1])
        self.assertIn("SMALL", mn(dict(full, active_map="auto_map_20261219_124037.npz"))[0])
        self.assertEqual(mn({"status": "searching"}), ("", False))

    def test_map_callout_once_and_only_in_the_air(self):
        m = self.fc.RthVoiceMonitor()
        said = lambda v: [x for _k, x, _p, _c in m._map_callout(v)]  # noqa: E731
        hall = {"status": "matched", "active_map": "hall_ba_20261222.npz", "lock": "checking"}
        self.assertEqual(said(_v_air(am=hall)), [])
        hall = dict(hall, lock="sure")
        self.assertEqual(said(_v_air(am=hall, landed=True)), [])
        self.assertEqual(said(_v_air(am=hall)), ["Lidar map matched."])
        self.assertEqual(said(_v_air(am=hall)), [])
        self.assertEqual(said(_v_air(am=dict(hall, active_map="auto_map_1.npz"))), ["Small map only. Stay close."])
        self.assertEqual(said(_v_air(am=hall, armed=1, landed=True)), [])
        self.assertEqual(said(_v_air(am=hall)), ["Lidar map matched."])           # next flight

    def test_silent_escs_are_called_out(self):
        """2026-12-23 20:37: third arming refused, and nothing said that the ESCs waited in their bootloader."""
        m = self.fc.RthVoiceMonitor()
        v = _v_air(am={}, armed=1, landed=True)
        v["fc"].update(failsafe={"set": ["fd_motor_failure"]}, battery={"voltage_v": 15.4, "connected": True})
        self.assertEqual(m._esc_callout(v, 100.0), [])
        self.assertIn("Unplug the battery", m._esc_callout(v, 104.5)[0][1])
        v["fc"]["battery"]["voltage_v"] = 0.4                                     # USB only: no ESC power, nothing wrong
        self.assertEqual(m._esc_callout(v, 110.0), [])
        v["fc"].update(failsafe={"set": []}, battery={"voltage_v": 15.4})
        self.assertEqual(m._esc_callout(v, 120.0) + m._esc_callout(v, 130.0), [])

    def test_lidar_odometry_is_a_position(self):
        # the console said "Position aid lost." and showed EV UNKNOWN on it
        import position_status as p
        st = p.position_status({"age": 0.1, "source": "lidar_odom", "q": 60, "rate_hz": 10.0})
        self.assertEqual((st.state, st.label), ("tracking", "LIDAR ODOM"))
        self.assertIsNone(p.position_announcement("tracking", st.state))

    def test_rth_note_and_refusal(self):
        self.assertEqual(self.fc.rth_note({}), "")
        t = self.fc.rth_note({"crumb": [12, 1.0, 2.0], "detour": [[1, 2], [3, 4]], "no_way_s": 4.2})
        self.assertEqual(t, ", crumb 12, detour 2 pt, NO WAY 4 s")
        self.assertEqual(self.fc.concise_rth_reason("position comes from lidar odometry alone (no VIO, no map fix): wait"),
                         "V I O not ready")

    def test_jetson_clock_is_set_by_itself(self):
        """14 days behind on 2026-12-23. Never armed, recording, or with VIO running and the FC state unknown."""
        fc, calls = self.fc, []

        class Win(object):
            _auto_clock = fc.Main._auto_clock
            busy, _clock_busy, _clock_off_t, _clock_next_t = False, False, None, 0.0
            st, _rec = {"vio_running": True}, {}
            slog = types.SimpleNamespace(write=lambda *a: None)
            say_sig = types.SimpleNamespace(emit=lambda s: calls.append(s))

            def rec(self):
                return self._rec

            def msg(self, s):
                pass

        def fl(off, arming=1):
            return {"jetson_clock_s": time.time() - off,
                    "vio_px4": {"fc": {"status": {"arming_state": arming, "age": 0.1}}} if arming else None}
        w = Win()
        with mock.patch.object(fc.threading, "Thread") as th:
            for bad in (fl(1.0), fl(1e6, 2), fl(1e6, None), {}):
                w._auto_clock(bad, 100.0)
                self.assertFalse(w._auto_clock(bad, 110.0))
            w._rec = {"active": True}
            w._auto_clock(fl(1e6), 100.0)
            self.assertFalse(w._auto_clock(fl(1e6), 110.0))
            w._rec = {}
            self.assertFalse(w._auto_clock(fl(1e6), 120.0), "seen off for 3 s first")
            self.assertTrue(w._auto_clock(fl(1e6), 124.0))
            self.assertFalse(w._auto_clock(fl(1e6), 130.0), "one at a time")
            run = th.call_args[1]["target"]
        with mock.patch.object(fc.subprocess, "run", return_value=types.SimpleNamespace(returncode=3, stdout="x\n!! One time only: ssh")) as sp:
            run()
        self.assertEqual(sp.call_args[0][0][-1], "--clock")
        self.assertIn("One time only", calls[-1])
        with mock.patch.object(fc.threading, "Thread"):
            self.assertFalse(w._auto_clock(fl(1e6), 1e6), "not installed on the Jetson: said once")

    def test_fc_logs_are_found_by_path_and_size(self):
        import fc_logs as fl
        card = {"ls -l /fs/microsd/log": "/fs/microsd/log:\n drw-rw-rw-       0 sess9/\n drw-rw-rw-       0 sess265/\n"
                                         " drw-rw-rw-       0 2026-12-24/\n -rw-rw-rw-      12 x.txt\nnsh> ",
                # a size of 8 digits touches the mode bits: the first version lost every log over 10 MB
                "ls -l /fs/microsd/log/sess265": " -rw-rw-rw-15252835 log100.ulg\n -rw-rw-rw-  404251 log102.ulg\nnsh> ",
                "ls -l /fs/microsd/log/2026-12-24": " -rw-rw-rw- 8104118 09_10_11.ulg\r\nnsh> ", "ls -l /fs/microsd/log/sess9": ""}
        logs = fl.card_logs(card.__getitem__)
        self.assertEqual(logs, {"sess265/log100.ulg": 15252835, "sess265/log102.ulg": 404251, "2026-12-24/09_10_11.ulg": 8104118})
        self.assertEqual(fl.match_ids({"a": 5, "b": 7, "c": 9}, {0: 7, 1: 5, 2: 9, 3: 9}), {"a": 1, "b": 0})

    def test_fc_logs_of_one_boot_are_matched_together(self):
        import fc_logs as fl
        seen = [dict(wall=1000.0 + t, len=n, jetson=None, session="s") for t, n in ((0, 59.4), (122, 110.1), (291, 110.4), (900, 30.0))]
        arms = [(40.0, 59.0), (162.3, 109.2), (331.2, 111.3), (939.5, 80.0)]  # the console lost the end of the last flight
        self.assertEqual({i: c["wall"] for i, c in fl.match_boot(arms, seen).items()}, {0: 1000.0, 1: 1122.0, 2: 1291.0, 3: 1900.0})
        self.assertEqual(fl.match_boot([(5.0, 77.0)], seen), {})

    def test_hall_map_verdict(self):
        import preflight as pf
        h, o = pf.HALL_MAP, pf.OLD_HALL_MAP
        self.assertEqual(pf.hall_map_verdict([h, "auto_map_1.npz"])[0], pf.OK)
        self.assertEqual(pf.hall_map_verdict(["auto_map_1.npz"])[0], pf.FAIL)
        self.assertEqual(pf.hall_map_verdict([h, o])[0], pf.FAIL)
        self.assertEqual(pf.hall_map_verdict(["a%d.npz" % i for i in range(5)] + [h])[0], pf.FAIL)
        self.assertEqual(pf.hall_map_verdict([h], "1", "2")[0], pf.WARN)       # the copy without the take-off spot
        self.assertEqual(pf.hall_map_verdict([h], "2", "2")[0], pf.OK)
        self.assertEqual(pf.hall_map_verdict([h], None, "2")[0], pf.OK)
        with mock.patch.object(pf, "ssh", return_value=(0, "%s\nauto_map_1.npz\nabc  %s\n" % (h, h))), \
                mock.patch.object(pf, "HALL_MAP_FILE", __file__):
            self.assertEqual(pf.hall_map_check()["level"], pf.WARN)

