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
    # Note: do not call win.close() since Main.closeEvent calls os._exit(0)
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
            matched1, _, _ = am.run_match(worker=None)
            self.assertFalse(matched1)
            self.assertEqual(len(am._probes), 0)

            # Now feed 4 fresh steady hover scans from room 1 -> early-exits after checking ONLY 1/2 maps!
            for i in range(4):
                self.assertTrue(am.add_probe(35.0 + i * 0.5, w1[::4].astype(np.float32), ek_ok))
            self.assertTrue(am.probe_ready(37.0))
            matched2, g_hit, res2 = am.run_match(worker=None)
            self.assertTrue(matched2 and g_hit is not None, f"expected match on attempt #2: {res2}")
            self.assertEqual(am.active_map, "newest_room.npz")
            self.assertEqual(res2.get("candidates_checked"), 1)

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


if __name__ == "__main__":
    unittest.main()
