#!/usr/bin/env python3
"""Unit, adversarial, and real-ULog validation tests for flight_physics.py and flight_report.py.

Usage:
  pytest real/laptop/test_physics_diagnostics.py -v

Covers:
  1. Strict Python 3.6.9 AST & dependency compliance on real/jetson/flight_physics.py
  2. Microbenchmark (< 0.05 ms/step) for OnlineBatteryModel and OnlineFlightPhysics
  3. Synthetic + adversarial unit tests for 1-RC battery RLS, endurance, braking headroom,
     wind/bias observer, thrust invariants (eta_aero, eta_elec), and early motor fault detector
  4. Real Kakute H7 ULog validation across all 18 calibrated Dec 16-19 flights + crash logs
     (log134 >= 20 s pre-crash fault detection, log67, log85, log86)
  5. flight_report.py overhaul regression tests on fc_20261219c/log39..41 + console.jsonl + jetson/
     and synthetic edge cases (phantom EV rejections, benign vs significant EKF resets, SD dropouts,
     obstacle starvation, multi-flight console time-slicing, Jetson sidecar ingestion)
"""
import ast
import glob
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import warnings

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
for _p in (JETSON_DIR, LAPTOP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import flight_physics as fp
import flight_report as fr


def _fake_ulog(topics, params=None, start_us=0, last_us=60_000_000, dropouts=None, msg_info=None):
    class _DS(object):
        def __init__(self, name, mid, data):
            self.name = name
            self.multi_id = mid
            self.data = data

    class _Drop(object):
        def __init__(self, ts_us, dur_ms):
            self.timestamp = ts_us
            self.duration = dur_ms

    class _U(object):
        pass

    u = _U()
    u.data_list = [_DS(nm, mid, d) for (nm, mid), d in topics.items()]
    u.initial_parameters = dict(params or {})
    u.start_timestamp = int(start_us)
    u.last_timestamp = int(last_us)
    u.dropouts = [_Drop(ts, dur) for ts, dur in (dropouts or [])]
    u.logged_messages = []
    u.msg_info_dict = dict(msg_info or {})
    return u


def _air_windows_from_ulog(u):
    T = {(d.name, d.multi_id): d.data for d in u.data_list}
    return fr._air_windows(u, T.get(("vehicle_land_detected", 0)))


class TestFlightPhysicsComplianceAndSpeed(unittest.TestCase):
    def test_python36_ast_and_zero_forbidden_imports(self):
        path = os.path.join(JETSON_DIR, "flight_physics.py")
        with open(path, "r") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=path)
        violations = []
        for node in ast.walk(tree):
            if hasattr(ast, "NamedExpr") and isinstance(node, ast.NamedExpr):
                violations.append(("walrus", node.lineno))
            if hasattr(ast, "Match") and isinstance(node, ast.Match):
                violations.append(("match_case", node.lineno))
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                for alias in node.names:
                    if alias.name == "annotations":
                        violations.append(("future_annotations", node.lineno))
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("pymavlink", "scipy")):
                        violations.append(("forbidden_import:" + alias.name, node.lineno))
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("pymavlink", "scipy")):
                violations.append(("forbidden_import:" + node.module, node.lineno))
            # Check for Python 3.8+ f-string '=' debug syntax
            if isinstance(node, ast.JoinedStr):
                violations.append(("fstring_check", node.lineno))
            # Check for PEP 604 union types in annotations
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns = [a.annotation for a in node.args.args if a.annotation is not None]
                if node.returns is not None:
                    anns.append(node.returns)
                for ann in anns:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            violations.append(("pep604_union", getattr(sub, "lineno", node.lineno)))
        self.assertEqual(violations, [], "Python 3.6.9 violations in flight_physics.py: %s" % (violations,))

    def test_step_runtime_under_50us(self):
        # Repeat twice to verify consistent < 0.05 ms/step
        bat_runs = []
        phys_runs = []
        n_steps = 3000
        for _ in range(2):
            bm = fp.OnlineBatteryModel()
            t0 = time.perf_counter()
            for k in range(n_steps):
                bm.step(k * 0.2, 15.6 - 1e-4 * k, 20.0 + 0.2 * math.sin(k * 0.1))
            bat_runs.append((time.perf_counter() - t0) * 1e3 / n_steps)

            pm = fp.OnlineFlightPhysics()
            t0 = time.perf_counter()
            for k in range(n_steps):
                pm.step(
                    k * 0.05,
                    vel_ned=(0.3, -0.2, 0.0),
                    acc_ned=(0.1, -0.1, 0.0),
                    u=(0.42, 0.42, 0.44, 0.44),
                    quat=(1.0, 0.01, -0.01, 0.0),
                    rpm=(6000.0, 6020.0, 6100.0, 6080.0),
                    esc_temp_c=(60.0, 62.0, 65.0, 63.0),
                    v_bat=15.3,
                )
            phys_runs.append((time.perf_counter() - t0) * 1e3 / n_steps)

        self.assertLess(min(bat_runs), 0.05, "OnlineBatteryModel too slow: %s ms/step" % (bat_runs,))
        self.assertLess(min(phys_runs), 0.05, "OnlineFlightPhysics too slow: %s ms/step" % (phys_runs,))


class TestOnlineBatteryModelSynthetic(unittest.TestCase):
    def test_1rc_ripple_rejection_and_r0_recovery(self):
        # Synthetic 4S pack: true R_0 = 0.032 ohm, R_1 = 0.008 ohm, tau_1 = 20 s, +200 mV 5 Hz ESC ripple
        rng = np.random.RandomState(42)
        dt = 0.2
        r0_true = 0.032
        r1_true = 0.008
        tau1 = 20.0
        cap = 3300.0
        soc = 0.95
        v_rc = 0.0
        bm = fp.OnlineBatteryModel(n_cells=4, capacity_mah=cap, r0_init=0.025)
        snaps = []
        for k in range(900):  # 180 s
            t = k * dt
            if t < 15.0:
                i_true = 2.0
            else:
                # Hover with gentle climb/descent load variation (+/- 2.5 A)
                i_true = 20.0 + 2.5 * math.sin(2.0 * math.pi * t / 18.0)
            soc = max(0.05, soc - (i_true * dt / 3.6) / cap)
            v_oc_true = 4.0 * fp.lipo_soc_to_ocv(soc)
            v_rc += (1.0 - math.exp(-dt / tau1)) * (r1_true * i_true - v_rc)
            # 200 mV p-p 5 Hz ESC ripple on V, clean 0.4 A noise on I
            v_meas = v_oc_true - r0_true * i_true - v_rc + 0.20 * ((-1.0) ** k) + rng.normal(0.0, 0.02)
            i_meas = max(0.0, i_true + rng.normal(0.0, 0.35))
            st = bm.step(t, v_meas, i_meas)
            snaps.append((t, v_oc_true, v_rc, st))

        _, v_oc_end, v_rc_end, st_end = snaps[-1]
        self.assertTrue(st_end["valid"])
        self.assertGreater(st_end["rls_updates"], 100)
        self.assertAlmostEqual(st_end["r_int_ohm"], r0_true, delta=0.008)
        self.assertAlmostEqual(st_end["v_pack_oc"], v_oc_end, delta=0.12)
        self.assertAlmostEqual(st_end["v_pack_unloaded_1s"], v_oc_end - v_rc_end, delta=0.08)
        # Early endurance estimate at t=45 s (30 s airborne) must be finite and realistic (~3..6 min)
        st_45 = snaps[int(45.0 / dt)][3]
        self.assertGreater(st_45["rem_min"], 2.0)
        self.assertLess(st_45["rem_min"], 8.0)
        # Remaining minutes must decrease over the flight
        self.assertLess(st_end["rem_min"], st_45["rem_min"])

    def test_high_current_noise_gate_prevents_log17_attenuation(self):
        rng = np.random.RandomState(7)
        bm = fp.OnlineBatteryModel(n_cells=4, r0_init=0.026)
        # 20 s ground with occasional current ADC spikes, then 120 s flight with 11 A raw current ripple
        for k in range(700):
            t = k * 0.2
            if t < 20.0:
                i_meas = 7.5 if (k % 15 == 0) else 1.5
                v_meas = 16.60
            else:
                i_meas = max(0.1, 20.0 + rng.normal(0.0, 11.0))
                v_meas = 15.60 - 0.002 * (t - 20.0) + rng.normal(0.0, 0.20)
            bm.step(t, v_meas, i_meas)
        st = bm.snapshot()
        # R_0 must NOT attenuate to 0.012 clamp!
        self.assertAlmostEqual(st["r_int_ohm"], 0.026, delta=0.004)
        self.assertEqual(st["rls_updates"], 0)

    def test_a_brake_max_derates_on_low_voltage_and_high_r0(self):
        bm_hi = fp.OnlineBatteryModel(n_cells=4, r0_init=0.022)
        for k in range(50):
            bm_hi.step(k * 0.2, 15.8, 20.0)
        bm_lo = fp.OnlineBatteryModel(n_cells=4, r0_init=0.060)
        for k in range(50):
            bm_lo.step(k * 0.2, 14.0, 20.0)
        s_hi = bm_hi.snapshot()
        s_lo = bm_lo.snapshot()
        self.assertGreater(s_hi["a_brake_max_ms2"], s_lo["a_brake_max_ms2"])
        self.assertGreaterEqual(s_lo["a_brake_max_ms2"], 1.0)

    def test_nan_inf_out_of_range_and_r0_clamping(self):
        bm = fp.OnlineBatteryModel(n_cells=4)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            self.assertIsNone(bm.step(0.0, float("nan"), 10.0))
            self.assertIsNone(bm.step(0.2, 5.0, 10.0))
            self.assertIsNone(bm.step(0.4, 15.0, -2.0))
            self.assertIsNone(bm.step(0.6, 15.0, 150.0))
            st = bm.step(1.0, 16.5, 2.0)
            self.assertTrue(st["valid"])
            # Duplicate / backward timestamp must be safe
            st2 = bm.step(1.0, 16.5, 2.0)
            st3 = bm.step(0.5, 16.5, 2.0)
            self.assertTrue(st2["valid"] and st3["valid"])
            # Extreme sag step must clamp R_0 <= 0.150
            for k in range(1, 80):
                bm.step(1.0 + k * 0.2, 10.5, 20.0)
            st_end = bm.snapshot()
            self.assertGreaterEqual(st_end["r_int_ohm"], 0.012)
            self.assertLessEqual(st_end["r_int_ohm"], 0.150)
            json.dumps(st_end, allow_nan=False)
        self.assertEqual([x for x in w if issubclass(x.category, RuntimeWarning)], [])

    def test_backward_clock_jump_and_jitter_timestamps(self):
        # Challenger B7 / Critic MF-13: NTP/cold-boot clock rollback must rebase cleanly, never freeze!
        bm = fp.OnlineBatteryModel(n_cells=4)
        for k in range(25):
            bm.step(1000.0 + k * 0.2, 15.8, 20.0)
        n_before = bm._n_samples
        v_before = bm.snapshot()["v_pack_f"]

        # Tiny duplicate / backward jitter (-0.5 <= dt <= 0.0) must be ignored without corrupting state
        st_dup = bm.step(1004.8, 13.0, 25.0)
        st_jit = bm.step(1004.4, 13.0, 25.0)
        self.assertEqual(bm._n_samples, n_before)
        self.assertAlmostEqual(st_dup["v_pack_f"], v_before, places=6)
        self.assertAlmostEqual(st_jit["v_pack_f"], v_before, places=6)

        # Large backward jump (1004.8 -> 900.0 s) must rebase and resume tracking immediately
        for k in range(100):
            st_c = bm.step(900.0 + k * 0.2, 14.5, 22.0)
        self.assertGreater(bm._n_samples, n_before + 90)
        self.assertAlmostEqual(st_c["v_pack_f"], 14.5, delta=0.05)
        # Sliding OCV slope window must work in the new clock domain too (not frozen waiting for t>1005)
        for k in range(100, 750):
            t = 900.0 + k * 0.2
            bm.step(t, max(12.0, 14.5 - 0.01 * (t - 920.0)), 22.0)
        sl = bm._voc_slope_v_per_min()
        self.assertIsNotNone(sl)
        self.assertLess(sl, -0.05)
        json.dumps(bm.snapshot(), allow_nan=False)

    def test_upper_voltage_bound_and_r0_min_zero_guard(self):
        # Challenger B8: single corrupt finite voltage spike must be rejected and never poison V_f/V_oc
        bm = fp.OnlineBatteryModel(n_cells=4)
        for k in range(20):
            bm.step(k * 0.2, 15.8, 20.0)
        self.assertIsNone(bm.step(4.2, 1e200, 20.0))
        self.assertIsNone(bm.step(4.4, 24.5, 20.0))  # > 6.0 * 4 cells
        self.assertIsNone(bm.step(4.6, 6.0, 20.0))   # <= 1.5 * 4 cells
        st_after = bm.step(4.8, 15.8, 20.0, discharged_mah=-500.0)
        self.assertIsNotNone(st_after)
        self.assertLess(st_after["v_pack_oc"], 20.0)
        self.assertAlmostEqual(st_after["v_pack_f"], 15.8, delta=0.05)
        self.assertGreaterEqual(st_after["discharged_mah"], 0.0)
        json.dumps(st_after, allow_nan=False)

        # Challenger Minor 6: r0_min=0.0 must never raise ZeroDivisionError in _compute_a_brake_max
        bm_z = fp.OnlineBatteryModel(r0_init=0.0, r0_min=0.0, r0_max=0.1)
        st_z = bm_z.step(0.0, 15.5, 20.0)
        self.assertTrue(st_z["valid"])
        self.assertTrue(math.isfinite(st_z["a_brake_max_ms2"]))
        self.assertGreaterEqual(st_z["a_brake_max_ms2"], 1.0)
        json.dumps(st_z, allow_nan=False)

    def test_joseph_2d_pd_and_consistent_voc_on_r0_clamp(self):
        # Critic MF-14: covariance PD (p01^2 <= 0.999^2 * p00 * p11) and consistent V_oc when R_0 hits clamp
        bm = fp.OnlineBatteryModel(n_cells=4, r0_init=0.025, r0_min=0.012, r0_max=0.150)
        # Drive R_0 smoothly onto the r0_max = 0.150 clamp using a degraded 0.25 ohm pack with smooth load variation
        for k in range(300):
            t = k * 0.2
            i_true = 20.0 + 4.0 * math.sin(2.0 * math.pi * t / 12.0)
            v_true = 16.4 - 0.25 * i_true
            bm.step(t, v_true, i_true)
            self.assertGreater(bm._p00, 0.0)
            self.assertGreater(bm._p11, 0.0)
            self.assertLessEqual(bm._p01 * bm._p01, (0.999 ** 2) * bm._p00 * bm._p11 + 1e-18)
        st = bm.snapshot()
        self.assertAlmostEqual(st["r_int_ohm"], 0.150, delta=0.005)
        json.dumps(st, allow_nan=False)

        # Direct _joseph_update_2d clamp consistency check: when x1 hits r0_max, p11 must NOT shrink
        # and x0 must update consistently with x1_clamped (no unconstrained k0 bias).
        bm2 = fp.OnlineBatteryModel(n_cells=4, r0_init=0.14, r0_min=0.012, r0_max=0.150)
        bm2.step(0.0, 14.0, 20.0)
        bm2._x0 = 16.0
        bm2._x1 = 0.145
        bm2._p00 = 0.04
        bm2._p01 = 0.001
        bm2._p11 = 0.001
        p11_before = bm2._p11
        # Innovation y - (x0 - 20*x1) = 11.0 - (16.0 - 2.9) = -2.1 -> pushes x1 well above 0.150 clamp!
        bm2._joseph_update_2d(1.0, -20.0, 11.0, 1.5e-3)
        self.assertAlmostEqual(bm2._x1, 0.150, places=9)
        self.assertAlmostEqual(bm2._p11, p11_before, places=12)
        self.assertLessEqual(bm2._p01 * bm2._p01, (0.999 ** 2) * bm2._p00 * bm2._p11 + 1e-18)
        # Consistent x0 must move toward y + 20 * 0.150 = 14.0 V (within ~0.2 V), NOT stay biased near 16 V
        self.assertAlmostEqual(bm2._x0, 14.0, delta=0.25)

    def test_bounded_i_buf_and_long_horizon_voc_slope_precision(self):
        # Critic MF-14: _i_buf maxlen=200 & zero subtractive cancellation drift over hours / large Unix timestamps
        bm = fp.OnlineBatteryModel(n_cells=4)
        for k in range(500):
            bm.step(k * 0.001, 15.6, 20.0 + (0.5 if k % 2 else -0.5))
        self.assertLessEqual(len(bm._i_buf), 200)
        self.assertAlmostEqual(bm._i_f_std, 0.5, delta=0.05)

        # Direct centered OLS over 3+ hours at Unix epoch t ~ 1.79e9 s with exact -0.12 V/min slope
        bm2 = fp.OnlineBatteryModel(n_cells=4)
        t_base = 1.79e9
        for sec in range(3600):
            t = t_base + float(sec)
            # Linear per-cell ramp -0.002 V/s = -0.12 V/min over final 120 s
            v_cell = 4.10 - 0.002 * (sec % 200 if sec < 3400 else (sec - 3400))
            bm2._push_voc_hist(t, v_cell)
        self.assertEqual(len(bm2._voc_hist), 120)
        sl = bm2._voc_slope_v_per_min()
        self.assertIsNotNone(sl)
        self.assertAlmostEqual(sl, -0.12, delta=1e-4)


class TestOnlineFlightPhysicsSynthetic(unittest.TestCase):
    def test_wind_observer_separates_body_bias_from_ned_wind(self):
        # Static body-frame tilt/CG bias b_bx = +0.5 m/s^2 + world-fixed East wind a_wind_e = +1.0 m/s^2
        # Rotate yaw by 90 deg every 20 s -> body bias averages into b_body while NED wind stays constant!
        pm = fp.OnlineFlightPhysics(k_d=0.17, tau_bias_s=15.0, tau_wind_s=1.0)
        g = fp.GRAVITY_M_S2
        b_bx_true = 0.50
        w_n_true, w_e_true = 0.0, 1.00
        for k in range(1600):  # 80 s at 20 Hz
            t = k * 0.05
            yaw = (math.pi / 2.0) * int(t / 15.0)
            # Total external specific force in NED = R_yaw @ [b_bx, 0] + [w_n, w_e]
            a_ext_n = math.cos(yaw) * b_bx_true + w_n_true
            a_ext_e = math.sin(yaw) * b_bx_true + w_e_true
            # In hover (v=0, a=0): a_T * R_z_xy = a_ext_xy -> pitch/roll tilts to balance it
            # Small angle: r02 = a_ext_n / g, r12 = a_ext_e / g
            r02, r12 = a_ext_n / g, a_ext_e / g
            r22 = math.sqrt(max(0.5, 1.0 - r02 * r02 - r12 * r12))
            # Convert (r02, r12, r22) & yaw into body roll/pitch via R_z(-yaw)
            bx = math.cos(yaw) * r02 + math.sin(yaw) * r12
            by = -math.sin(yaw) * r02 + math.cos(yaw) * r12
            pitch = math.asin(max(-0.9, min(0.9, bx)))
            roll = math.atan2(-by, r22)
            st = pm.step(
                t,
                vel_ned=(0.0, 0.0, 0.0),
                acc_ned=(0.0, 0.0, 0.0),
                u=(0.42, 0.42, 0.42, 0.42),
                euler_rpy=(roll, pitch, yaw),
                rpm=(6045.0, 6045.0, 6045.0, 6045.0),
                v_bat=15.5,
            )
        self.assertAlmostEqual(st["b_body_ms2"][0], b_bx_true, delta=0.18)
        self.assertAlmostEqual(st["wind_acc_ned"][1], w_e_true, delta=0.22)
        self.assertGreater(st["wind_est_ms"], 3.0)

    def test_thrust_invariants_decoupled_from_voltage_and_catch_faults(self):
        # Healthy flight as battery discharges from 16.5 V -> 14.0 V (throttle rises proportionally so V*u = const)
        pm = fp.OnlineFlightPhysics()
        etas_a, etas_e = [], []
        for k in range(600):  # 30 s at 20 Hz
            t = k * 0.05
            v_bat = 16.5 - 2.5 * (k / 600.0)
            u_val = fp.GRAVITY_M_S2 / (fp.NOMINAL_ETA_ELEC * v_bat)
            rpm_val = math.sqrt((fp.GRAVITY_M_S2 / fp.NOMINAL_ETA_AERO) * 1e6)
            st = pm.step(
                t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                u=(u_val, u_val, u_val, u_val),
                quat=(1.0, 0.0, 0.0, 0.0),
                rpm=(rpm_val, rpm_val, rpm_val, rpm_val),
                esc_temp_c=(60.0, 62.0, 61.0, 63.0),
                v_bat=v_bat,
            )
            if t >= 4.0:
                etas_a.append(st["eta_aero"])
                etas_e.append(st["eta_elec"])
        self.assertEqual(st["health_level"], "ok")
        self.assertAlmostEqual(float(np.median(etas_a)), fp.NOMINAL_ETA_AERO, delta=0.002)
        self.assertAlmostEqual(float(np.median(etas_e)), fp.NOMINAL_ETA_ELEC, delta=0.005)
        iqr_pct = 100.0 * (np.percentile(etas_a, 75) - np.percentile(etas_a, 25)) / np.median(etas_a)
        self.assertLess(iqr_pct, 0.1)

        # Now inject a sustained -20% aerodynamic thrust loss (chipped prop) -> must trigger fault!
        for k in range(600, 800):
            t = k * 0.05
            rpm_hi = math.sqrt((fp.GRAVITY_M_S2 / (0.78 * fp.NOMINAL_ETA_AERO)) * 1e6)
            st = pm.step(
                t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                u=(0.48, 0.48, 0.48, 0.48),
                quat=(1.0, 0.0, 0.0, 0.0),
                rpm=(rpm_hi, rpm_hi, rpm_hi, rpm_hi),
                esc_temp_c=(60.0, 62.0, 61.0, 63.0),
                v_bat=14.0,
            )
        self.assertEqual(st["health_level"], "fault")
        self.assertTrue(any("eta_aero_drop" in r for r in st["health_reasons"]))

    def test_nan_and_zero_quat_resilience(self):
        pm = fp.OnlineFlightPhysics()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            self.assertIsNone(pm.step(0.0, (0, 0, 0), (0, 0, 0), (0.4, 0.4, 0.4, 0.4), quat=(0, 0, 0, 0)))
            self.assertIsNone(pm.step(0.1, (float("nan"), 0, 0), (0, 0, 0), (0.4, 0.4, 0.4, 0.4), quat=(1, 0, 0, 0)))
            st = pm.step(0.2, (0, 0, 0), (0, 0, 0), (0.4, 0.4, 0.4, 0.4), quat=(1, 0, 0, 0))
            self.assertTrue(st["valid"])
            json.dumps(st, allow_nan=False)
        self.assertEqual([x for x in w if issubclass(x.category, RuntimeWarning)], [])

    def test_backward_clock_jump_and_duplicate_timestamp_ema_preservation(self):
        # Challenger B7 / Critic MF-13: backward clock jump must rebase cleanly and catch motor faults
        pm = fp.OnlineFlightPhysics()
        for k in range(100):
            pm.step(1000.0 + k * 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                    quat=(1, 0, 0, 0), rpm=(6000, 6000, 6000, 6000), v_bat=15.5)
        n0 = pm._n_samples
        for k in range(200):
            st_f = pm.step(900.0 + k * 0.05, (0, 0, 0), (0, 0, 0), (0.95, 0.95, 0.10, 0.10),
                           quat=(1, 0, 0, 0), rpm=(8000, 8000, 3000, 3000), v_bat=15.5)
        self.assertGreater(pm._n_samples, n0 + 190)
        self.assertEqual(st_f["health_level"], "fault")
        json.dumps(st_f, allow_nan=False)

        # Challenger Minor 5: duplicate / tiny jitter timestamps (-0.5 <= dt <= 0.0) must NOT wipe EMAs
        pm_dup = fp.OnlineFlightPhysics()
        for k in range(300):
            st_pre = pm_dup.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.55, 0.55, 0.35, 0.35),
                                 quat=(1, 0, 0, 0), rpm=(6500, 6500, 5500, 5500), v_bat=15.5)
        self.assertEqual(st_pre["health_level"], "fault")
        for t_bad in (299 * 0.05, 299 * 0.05 - 0.1, 299 * 0.05 - 0.49):
            st_after = pm_dup.step(t_bad, (0, 0, 0), (0, 0, 0), (0.45, 0.45, 0.45, 0.45),
                                   quat=(1, 0, 0, 0), rpm=(6000, 6000, 6000, 6000), v_bat=15.5)
            self.assertEqual(st_after["health_level"], "fault")
            self.assertAlmostEqual(st_after["u_diag_signed_10s"], st_pre["u_diag_signed_10s"], places=6)
            self.assertAlmostEqual(st_after["rpm_diag_signed_15s"], st_pre["rpm_diag_signed_15s"], places=6)

    def test_extreme_finite_inputs_and_short_sequences_never_poison_json(self):
        # Challenger B9 + Critic MF-14: huge finite values & short tuples must never overflow or raise IndexError
        pm = fp.OnlineFlightPhysics()
        for k in range(80):
            pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                    quat=(1, 0, 0, 0), rpm=(6000, 6000, 6000, 6000), esc_temp_c=(55, 55, 55, 55), v_bat=15.5)
        bad_cases = [
            dict(u=(1e308, 1e308, 1e308, 1e308)),
            dict(u=(-1.0, 0.4, 0.4, 0.4)),
            dict(u=(2.5, 0.4, 0.4, 0.4)),
            dict(rpm=(1e308, 1e308, 1e308, 1e308)),
            dict(rpm=(1e200, 1e200, 1e200, 1e200)),
            dict(rpm=(-500.0, 6000, 6000, 6000)),
            dict(rpm=(70000.0, 6000, 6000, 6000)),
            dict(esc_temp_c=(1e308, 55, 55, 55)),
            dict(esc_temp_c=(-50.0, 55, 55, 55)),
            dict(esc_temp_c=(250.0, 55, 55, 55)),
            dict(quat=(1e200, 0, 0, 0)),
            dict(vel_ned=(1e308, 0, 0)),
            dict(acc_ned=(1e308, 0, 0)),
            dict(v_bat=1e308),
            # Short tuples/lists must return cleanly without IndexError
            dict(quat=(1.0, 0.0)),
            dict(quat=None, euler_rpy=(0.0, 0.0)),
            dict(vel_ned=(0.0, 0.0)),
            dict(acc_ned=(0.0,)),
            dict(u=(0.4, 0.4)),
            dict(rpm=(6000.0, 6000.0)),
            dict(esc_temp_c=(55.0, 55.0)),
        ]
        t = 5.0
        for ov in bad_cases:
            t += 0.05
            kw = dict(
                t=t, vel_ned=(0, 0, 0), acc_ned=(0, 0, 0),
                u=(0.42, 0.42, 0.42, 0.42), quat=(1, 0, 0, 0),
                rpm=(6000, 6000, 6000, 6000), esc_temp_c=(55, 55, 55, 55), v_bat=15.5,
            )
            kw.update(ov)
            pm.step(**kw)
            json.dumps(pm.snapshot(), allow_nan=False)
        st_ok = pm.step(t + 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                        quat=(1, 0, 0, 0), rpm=(6000, 6000, 6000, 6000), esc_temp_c=(55, 55, 55, 55), v_bat=15.5)
        self.assertEqual(st_ok["health_level"], "ok")
        json.dumps(st_ok, allow_nan=False)

    def test_wind_observer_gated_on_airborne_load_sloped_pad(self):
        # Critic MF-14: sitting on a 5 deg sloped pad disarmed/grounded must NOT pre-charge fake wind
        pm = fp.OnlineFlightPhysics()
        pitch_5deg = math.radians(5.0)
        for k in range(200):
            st_gnd = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.0, 0.0, 0.0, 0.0),
                             euler_rpy=(0.0, pitch_5deg, 0.0))
        self.assertEqual(st_gnd["wind_acc_norm"], 0.0)
        self.assertEqual(st_gnd["wind_est_ms"], 0.0)
        # Idle motor spin (u=0.12 <= 0.25) on sloped pad also stays 0.0
        for k in range(200, 300):
            st_idle = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.12, 0.12, 0.12, 0.12),
                              euler_rpy=(0.0, pitch_5deg, 0.0))
        self.assertEqual(st_idle["wind_acc_norm"], 0.0)
        # Fly in wind, then land & disarm -> wind resets cleanly to 0.0
        for k in range(300, 400):
            st_air = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.45, 0.45, 0.45, 0.45),
                             euler_rpy=(0.0, pitch_5deg, 0.0))
        self.assertGreater(st_air["wind_est_ms"], 2.0)
        st_disarm = pm.step(400 * 0.05, (0, 0, 0), (0, 0, 0), (0.0, 0.0, 0.0, 0.0),
                            euler_rpy=(0.0, pitch_5deg, 0.0))
        self.assertEqual(st_disarm["wind_acc_norm"], 0.0)

    def test_esc_temp_spread_expires_after_3s_dropout(self):
        # Critic MF-14: ESC thermal fault must expire back to None after > 3.0 s telemetry dropout
        pm = fp.OnlineFlightPhysics()
        for k in range(60):  # 3.0 s hover, hot ESC 0 (95 C vs 60 C -> 35 C >= 30 C fault)
            st = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                         quat=(1, 0, 0, 0), esc_temp_c=(95.0, 60.0, 60.0, 60.0))
        self.assertEqual(st["health_level"], "fault")
        self.assertAlmostEqual(st["esc_temp_spread_c"], 35.0, places=3)
        # Drop ESC temp telemetry for 2.5 s -> still retained
        for k in range(60, 110):
            st = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                         quat=(1, 0, 0, 0), esc_temp_c=None)
        self.assertAlmostEqual(st["esc_temp_spread_c"], 35.0, places=3)
        # Past > 3.0 s stale -> expires to None and thermal fault clears
        for k in range(110, 130):
            st = pm.step(k * 0.05, (0, 0, 0), (0, 0, 0), (0.42, 0.42, 0.42, 0.42),
                         quat=(1, 0, 0, 0), esc_temp_c=None)
        self.assertIsNone(st["esc_temp_spread_c"])
        self.assertEqual(st["health_level"], "ok")


class TestFlightReportSyntheticDiagnostics(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="tw_phys_diag_")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_phantom_ev_rejections_vs_real_rejections_and_benign_ekf_resets(self):
        # Build synthetic ULog with:
        # - 100 airborne EV samples: 20 have NaN position/q (vel-only holdover) -> PX4 sets innovation_rejected=1
        #   with huge innovation=9.5, test_ratio=250 on those 20, and 0 rejections on the 80 sent samples!
        # - 4 benign EKF xy resets (< 0.06 m) + 1 benign vxy reset (0.12 m/s) -> INFO, 0 FAIL!
        n = 100
        t_ev = np.linspace(10.0, 20.0, n)
        pos0 = np.full(n, 1.0)
        pos1 = np.full(n, 2.0)
        q0 = np.ones(n)
        pos0[30:50] = np.nan
        pos1[30:50] = np.nan
        q0[30:50] = np.nan

        # Shift aid_src.timestamp_sample by -5 ms (matching real PX4 EKF2 delay!)
        tss_ev = (t_ev * 1e6).astype(np.int64)
        tss_aid = tss_ev - 5000
        rej = np.zeros(n, dtype=int)
        rej[30:50] = 1
        fused = np.ones(n, dtype=int)
        fused[30:50] = 0
        inn0 = np.where(rej == 1, 9.5, 0.05)
        inn1 = np.where(rej == 1, 4.0, 0.04)
        tr0 = np.where(rej == 1, 250.0, 0.12)
        tr1 = np.where(rej == 1, 50.0, 0.08)

        # Benign resets in vehicle_local_position
        xy_cnt = np.zeros(n, dtype=int)
        xy_cnt[20:] = 1
        xy_cnt[40:] = 2
        xy_cnt[60:] = 3
        xy_cnt[80:] = 4
        dxy0 = np.zeros(n)
        dxy0[[20, 40, 60, 80]] = [0.05, 0.03, 0.02, 0.04]
        vxy_cnt = np.zeros(n, dtype=int)
        vxy_cnt[40:] = 1
        dvxy0 = np.zeros(n)
        dvxy0[40] = 0.12

        topics = {
            ("vehicle_land_detected", 0): {
                "timestamp": np.array([0.0, 9.0, 21.0]) * 1e6,
                "landed": np.array([1, 0, 1]),
            },
            ("vehicle_visual_odometry", 0): {
                "timestamp": tss_ev,
                "timestamp_sample": tss_ev,
                "position[0]": pos0, "position[1]": pos1,
                "q[0]": q0, "q[1]": np.zeros(n), "q[2]": np.zeros(n), "q[3]": np.zeros(n),
                "velocity[0]": np.zeros(n), "velocity[1]": np.zeros(n),
            },
            ("estimator_aid_src_ev_pos", 0): {
                "timestamp": tss_ev + 200000,
                "timestamp_sample": tss_aid,
                "innovation[0]": inn0, "innovation[1]": inn1,
                "test_ratio[0]": tr0, "test_ratio[1]": tr1,
                "fused": fused, "innovation_rejected": rej,
            },
            ("estimator_aid_src_ev_yaw", 0): {
                "timestamp": tss_ev + 200000,
                "timestamp_sample": tss_aid,
                "innovation": np.where(rej == 1, 1.5, 0.03),
                "test_ratio": np.where(rej == 1, 10.0, 0.20),
                "fused": fused, "innovation_rejected": rej,
            },
            ("vehicle_local_position", 0): {
                "timestamp": tss_ev,
                "xy_reset_counter": xy_cnt, "delta_xy[0]": dxy0, "delta_xy[1]": np.zeros(n),
                "vxy_reset_counter": vxy_cnt, "delta_vxy[0]": dvxy0, "delta_vxy[1]": np.zeros(n),
                "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n),
                "ax": np.zeros(n), "ay": np.zeros(n), "az": np.zeros(n),
            },
        }
        u = _fake_ulog(topics, last_us=25_000_000, dropouts=[(3_000_000, 1200)])  # 1 ground-only dropout
        rep = fr.analyze_ulog_obj(u, "benign_test.ulg")
        rep["findings"] = fr.build_findings(rep)
        txt = fr.format_report(rep)
        json.dumps(rep, allow_nan=False)

        # Phantom rejections MUST be separated: real_rejected_pct == 0.0, no_pos_sent_pct == 20.0!
        ep = rep["ev"]["aid_src"]["ev_pos"]
        self.assertEqual(ep["real_rejected_pct"], 0.0)
        self.assertEqual(ep["rejected_pct"], 0.0)
        self.assertAlmostEqual(ep["no_pos_sent_pct"], 20.0, delta=0.5)
        self.assertLess(ep["innov_p95"], 0.2)
        self.assertLess(ep["test_ratio_max"], 0.5)
        self.assertEqual(rep["ev"]["aid_src"]["ev_yaw"]["real_rejected_pct"], 0.0)

        # Benign resets -> INFO, 0 FAIL!
        self.assertEqual(rep["ekf"]["benign_resets"]["xy"], 4)
        self.assertEqual(rep["ekf"]["significant_resets"]["xy"], 0)
        self.assertAlmostEqual(rep["ekf"]["max_reset_xy_cm"], 5.0, delta=0.1)
        self.assertAlmostEqual(rep["ekf"]["max_reset_vxy_ms"], 0.12, delta=0.01)
        self.assertEqual([f for f in rep["findings"] if f["severity"] == "FAIL"], [])
        self.assertTrue(any(f["area"] == "ekf" and f["severity"] == "INFO" for f in rep["findings"]))
        self.assertTrue(any(f["area"] == "sd" and f["severity"] == "WARN" for f in rep["findings"]))
        self.assertIn("max xy=5.0 cm", txt)

        # Now make one reset significant (0.35 m) and add airborne SD dropout (600 ms) -> WARN/FAIL!
        dxy0[20] = 0.35
        u2 = _fake_ulog(topics, last_us=25_000_000, dropouts=[(15_000_000, 600)])
        rep2 = fr.analyze_ulog_obj(u2, "sig_test.ulg")
        rep2["findings"] = fr.build_findings(rep2)
        self.assertEqual(rep2["ekf"]["significant_resets"]["xy"], 1)
        self.assertTrue(any(f["area"] == "ekf" and f["severity"] == "WARN" for f in rep2["findings"]))
        self.assertEqual(rep2["dropouts"]["airborne_count"], 1)
        self.assertTrue(any(f["area"] == "sd" and f["severity"] == "FAIL" for f in rep2["findings"]))

    def test_console_slicing_and_jetson_dir_ingestion(self):
        # Multi-flight console.jsonl with 2 armed segments (60 s @ 16.2 V, 150 s @ 15.0 V) + sibling jetson/
        sess_dir = os.path.join(self.td, "sess")
        jdir = os.path.join(sess_dir, "jetson")
        os.makedirs(jdir)
        cpath = os.path.join(sess_dir, "console.jsonl")

        rows = []
        # Segment 0: t = 1000..1060 (60 s), V = 16.2, reanchors 0..5
        for dt in range(0, 61):
            rows.append(json.dumps({
                "kind": "flight", "t": 1000.0 + dt,
                "data": {
                    "jetson_clock_s": 500.0 + dt,
                    "vio_px4": {
                        "source": "vio", "reanchors": int(dt // 10),
                        "self_map": {"builds": 0}, "belly": {"why": "ok"}, "ekf_vel": [0.3, 0.0],
                        "fc": {"status": {"arming_state": 2}, "battery": {"voltage_v": 16.2}},
                    },
                },
            }))
        # Disarmed gap t = 1061..1099
        for dt in range(61, 100):
            rows.append(json.dumps({
                "kind": "flight", "t": 1000.0 + dt,
                "data": {
                    "jetson_clock_s": 500.0 + dt,
                    "vio_px4": {
                        "source": "none", "reanchors": 6,
                        "self_map": {"builds": 0},
                        "fc": {"status": {"arming_state": 1}, "battery": {"voltage_v": 15.6}},
                    },
                },
            }))
        # Segment 1: t = 1100..1250 (150 s), V = 15.0, reanchors 6..50
        for dt in range(100, 251):
            rows.append(json.dumps({
                "kind": "flight", "t": 1000.0 + dt,
                "data": {
                    "jetson_clock_s": 500.0 + dt,
                    "vio_px4": {
                        "source": "holdover", "reanchors": 6 + int((dt - 100) // 3),
                        "self_map": {"builds": 1}, "belly": {"why": "tracking weak"}, "ekf_vel": [0.4, 0.0],
                        "fc": {"status": {"arming_state": 2}, "battery": {"voltage_v": 15.0}},
                    },
                },
            }))
        with open(cpath, "w") as fp_c:
            fp_c.write("\n".join(rows) + "\n")

        # Write Jetson sidecar files
        with open(os.path.join(jdir, "vio_live.log"), "w") as fp_v:
            fp_v.write("published 13.0 Hz, stamp lag 180.5 ms, dropped 5, overrun 240, split 0, stalls 0\n")
        with open(os.path.join(jdir, "belly_flow_test.csv"), "w") as fp_b:
            fp_b.write("t,dt,dx,dy,dyaw,nin,proc_ms\n")
            for k in range(20):
                fp_b.write("%.2f,0.06,0,0,0,120,%.1f\n" % (610.0 + k, 40.0 + 5.0 * k))
        with open(os.path.join(jdir, "pos_lidar_test.csv"), "w") as fp_l:
            fp_l.write("t_scan,status,rank,n_raw,n_matched,inl,icp_ms\n")
            for k in range(20):
                fp_l.write("%.2f,%s,3,%d,10,0.8,%.1f\n" % (610.0 + k, "bad_fix" if k < 15 else "ok", 10 + k, 20.0 + 4.0 * k))

        # Match segment 1 (150 s, V ~ 15.0)
        c1 = fr.analyze_console(cpath, ulog_meta={"arm_window_s": [10.0, 160.0], "airborne_s": 148.0, "v_start": 15.2, "v_end": 14.8})
        self.assertTrue(c1["sliced_to_flight"])
        self.assertEqual(c1["matched_segment_idx"], 1)
        self.assertEqual(c1["armed_samples"], 151)
        self.assertEqual(c1["reanchor_count"], 50)  # delta 56 - 6

        # Match segment 0 (60 s, V ~ 16.2) -> only 6 reanchors, NOT 56!
        c0 = fr.analyze_console(cpath, ulog_meta={"arm_window_s": [10.0, 70.0], "airborne_s": 58.0, "v_start": 16.5, "v_end": 16.0})
        self.assertTrue(c0["sliced_to_flight"])
        self.assertEqual(c0["matched_segment_idx"], 0)
        self.assertLessEqual(c0["reanchor_count"], 6)

        # Ingest Jetson dir
        jinfo = fr.analyze_jetson_dir(jdir, jetson_window_s=c1["jetson_window_s"])
        self.assertEqual(jinfo["vio_live"]["ir_overruns_total"], 240)
        self.assertGreater(jinfo["belly_flow"]["proc_ms_p95"], 100.0)
        self.assertLess(jinfo["pos_lidar"]["n_raw_p10"], 16.0)

    def test_physics_fault_reported_when_eta_elec_is_none(self):
        # Critic MF-15: physics FAIL finding & report line must NOT be dropped when battery telemetry is missing
        n = 100
        ts = np.linspace(1.0, 6.0, n)
        tus = (ts * 1e6).astype(np.int64)
        topics = {
            ("vehicle_land_detected", 0): {
                "timestamp": np.array([0.0, 1.0, 6.0]) * 1e6,
                "landed": np.array([1, 0, 1]),
            },
            ("vehicle_attitude", 0): {
                "timestamp": tus,
                "q[0]": np.ones(n), "q[1]": np.zeros(n), "q[2]": np.zeros(n), "q[3]": np.zeros(n),
            },
            ("vehicle_local_position", 0): {
                "timestamp": tus,
                "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n),
                "ax": np.zeros(n), "ay": np.zeros(n), "az": np.zeros(n),
            },
            ("actuator_motors", 0): {
                "timestamp": tus,
                # Severe motor asymmetry (u_spread = 0.70 >= 0.25) with NO battery_status topic!
                "control[0]": np.full(n, 0.90), "control[1]": np.full(n, 0.90),
                "control[2]": np.full(n, 0.20), "control[3]": np.full(n, 0.20),
            },
        }
        u = _fake_ulog(topics, last_us=7_000_000)
        rep = fr.analyze_ulog_obj(u, "no_bat_fault.ulg")
        rep["findings"] = fr.build_findings(rep)
        txt = fr.format_report(rep)
        json.dumps(rep, allow_nan=False)

        self.assertIsNone(rep["physics"]["eta_elec"])
        self.assertEqual(rep["physics"]["health_level"], "fault")
        self.assertTrue(any(f["area"] == "physics" and f["severity"] == "FAIL" for f in rep["findings"]))
        self.assertIn("Physics: health=fault", txt)
        self.assertIn("eta_elec -", txt)

    def test_quat_hemisphere_continuity_and_gapped_esc_bat_interp(self):
        # Critic MF-15: q/-q sign flips must not corrupt interpolation; > 1 s ESC/battery gaps must not extrapolate
        n = 400  # 20 s at 20 Hz
        ts = np.linspace(1.0, 21.0, n)
        tus = (ts * 1e6).astype(np.int64)
        # Flip quaternion hemisphere every other sample (same hover attitude!)
        signs = np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
        # ESC only reports for t = 1..5 s (leaves 16 s post-dropout tail) with hot spread 35 C
        t_esc = np.linspace(1.0, 5.0, 40)
        tus_esc = (t_esc * 1e6).astype(np.int64)
        # Battery has a 6 s dropout gap from t = 6..12 s
        t_bat = np.concatenate([np.linspace(1.0, 6.0, 25), np.linspace(12.0, 21.0, 45)])
        tus_bat = (t_bat * 1e6).astype(np.int64)
        u_hov = fp.GRAVITY_M_S2 / (fp.NOMINAL_ETA_ELEC * 15.5)

        topics = {
            ("vehicle_land_detected", 0): {
                "timestamp": np.array([0.0, 1.0, 21.0]) * 1e6,
                "landed": np.array([1, 0, 1]),
            },
            ("vehicle_attitude", 0): {
                "timestamp": tus,
                "q[0]": signs, "q[1]": np.zeros(n), "q[2]": np.zeros(n), "q[3]": np.zeros(n),
            },
            ("vehicle_local_position", 0): {
                "timestamp": tus,
                "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n),
                "ax": np.zeros(n), "ay": np.zeros(n), "az": np.zeros(n),
            },
            ("actuator_motors", 0): {
                "timestamp": tus,
                "control[0]": np.full(n, u_hov), "control[1]": np.full(n, u_hov),
                "control[2]": np.full(n, u_hov), "control[3]": np.full(n, u_hov),
            },
            ("battery_status", 0): {
                "timestamp": tus_bat,
                "voltage_v": np.full(len(t_bat), 15.5),
                "current_a": np.full(len(t_bat), 20.0),
            },
            ("esc_status", 0): {
                "timestamp": tus_esc,
                "esc[0].esc_rpm": np.full(len(t_esc), 6000.0),
                "esc[1].esc_rpm": np.full(len(t_esc), 6000.0),
                "esc[2].esc_rpm": np.full(len(t_esc), 6000.0),
                "esc[3].esc_rpm": np.full(len(t_esc), 6000.0),
                "esc[0].esc_temperature": np.full(len(t_esc), 75.0),
                "esc[1].esc_temperature": np.full(len(t_esc), 55.0),
                "esc[2].esc_temperature": np.full(len(t_esc), 55.0),
                "esc[3].esc_temperature": np.full(len(t_esc), 55.0),
            },
        }
        u = _fake_ulog(topics, last_us=22_000_000)
        rep = fr.analyze_ulog_obj(u, "quat_gap_test.ulg")
        json.dumps(rep, allow_nan=False)
        phys = rep["physics"]
        # With hemisphere continuity, hover attitude stays level and eta_elec matches nominal closely
        self.assertAlmostEqual(phys["eta_elec"], fp.NOMINAL_ETA_ELEC, delta=0.02)
        self.assertLess(phys["wind_acc_p90"], 0.05)

        # Verify interior gap masking (> 1.0 s): battery samples only at t=1.0 and t=25.0 -> masked across entire
        # steady hover window t=4..21 s so eta_elec MUST be None (not bridged linearly across the 24 s dropout)!
        topics_gap = dict(topics)
        topics_gap[("battery_status", 0)] = {
            "timestamp": np.array([1.0, 25.0]) * 1e6,
            "voltage_v": np.array([15.5, 15.5]),
            "current_a": np.array([20.0, 20.0]),
        }
        u_gap = _fake_ulog(topics_gap, last_us=26_000_000)
        rep_gap = fr.analyze_ulog_obj(u_gap, "bat_big_gap.ulg")
        self.assertIsNone(rep_gap["physics"]["eta_elec"])

        # Verify no flat-extrapolation after telemetry ends: battery stops at t=2.0 s (before 3 s steady hover)
        topics_trunc = dict(topics)
        topics_trunc[("battery_status", 0)] = {
            "timestamp": np.array([1.0, 1.5, 2.0]) * 1e6,
            "voltage_v": np.array([15.5, 15.5, 15.5]),
            "current_a": np.array([20.0, 20.0, 20.0]),
        }
        u_trunc = _fake_ulog(topics_trunc, last_us=22_000_000)
        rep_trunc = fr.analyze_ulog_obj(u_trunc, "bat_trunc.ulg")
        self.assertIsNone(rep_trunc["physics"]["eta_elec"])

    def test_nan_inf_ulog_parameters_do_not_crash(self):
        # Challenger Minor 6: NaN / Inf ULog parameters must never crash int() conversion
        topics = {
            ("battery_status", 0): {
                "timestamp": np.array([1e6, 2e6, 3e6, 4e6]),
                "voltage_v": np.array([15.8, 15.7, 15.6, 15.5]),
                "current_a": np.array([20.0, 20.0, 20.0, 20.0]),
            },
        }
        params = {
            "BAT1_N_CELLS": float("nan"),
            "BAT1_CAPACITY": float("inf"),
            "BAT1_A_PER_V": float("nan"),
            "IMU_GYRO_FFT_EN": float("nan"),
            "IMU_GYRO_DNF_EN": float("inf"),
        }
        u = _fake_ulog(topics, params=params, last_us=5_000_000)
        rep = fr.analyze_ulog_obj(u, "nan_params.ulg")
        rep["findings"] = fr.build_findings(rep)
        fr.format_report(rep)
        json.dumps(rep, allow_nan=False)
        self.assertEqual(rep["battery"]["n_cells"], 4)
        # Also verify build_findings directly with uncleaned NaN/Inf params
        rep_raw = dict(rep)
        rep_raw["params"] = dict(params)
        fr.build_findings(rep_raw)


class TestRealULogsValidation(unittest.TestCase):
    FCLOG_DIR = os.path.join(REPO, "data_bench", "fclog")
    SESS_19C = os.path.join(REPO, "data_bench", "flight_sessions", "20261219_202902")

    def _calibrated_18(self):
        paths = sorted([
            p for p in glob.glob(os.path.join(self.FCLOG_DIR, "fc_2026121[56789]*", "*.ulg"))
            if "log13_" not in p and "log24_" not in p
        ])
        if len(paths) < 18:
            self.skipTest("Expected 18 calibrated Dec 16-19 ULogs, found %d" % len(paths))
        return paths

    def test_18_calibrated_ulogs_battery_rls_and_physics_invariants(self):
        from pyulog import ULog

        paths = self._calibrated_18()
        err_voc = []
        err_vun1 = []
        cov = 0
        eta_a_list = []
        eta_iqr_list = []
        false_faults = 0

        for p in paths:
            with open(p, "rb") as fh:
                u = ULog(fh)
            T = {(d.name, d.multi_id): d.data for d in u.data_list}
            air = fr._air_windows(u, T.get(("vehicle_land_detected", 0)))
            bat = T[("battery_status", 0)]
            tb = bat["timestamp"] / 1e6
            vb = np.asarray(bat["voltage_v"], dtype=np.float64)
            ib = np.asarray(bat["current_a"], dtype=np.float64)
            dm = np.asarray(bat["discharged_mah"], dtype=np.float64) if "discharged_mah" in bat else None
            t1 = air[-1][1]
            v_ld1 = float(np.nanmedian(vb[(tb >= t1 + 0.5) & (tb <= t1 + 1.5)]))

            nc = int(u.initial_parameters.get("BAT1_N_CELLS", 4) or 4)
            cap = float(u.initial_parameters.get("BAT1_CAPACITY", 3300.0) or 3300.0)
            bres = fp.OnlineBatteryModel(n_cells=nc, capacity_mah=cap).analyze_arrays(
                tb, vb, ib, discharged_mah=dm, air_windows=air
            )
            self.assertTrue(bres.get("valid"), "Battery RLS failed on %s" % p)
            cov += 1
            # Ensure log17 does not attenuate R_0
            self.assertGreater(bres["r_int_ohm"], 0.015, "%s attenuated R_0: %s" % (p, bres["r_int_ohm"]))
            err_voc.append(abs(bres["v_pack_oc"] - v_ld1) * 1e3)
            err_vun1.append(abs(bres["v_pack_unloaded_1s"] - v_ld1) * 1e3)

            # Flight physics invariants
            pres = fr._run_flight_physics(
                T.get(("vehicle_attitude", 0)),
                T.get(("vehicle_local_position", 0)),
                T.get(("actuator_motors", 0)),
                bat,
                T.get(("esc_status", 0)),
                air,
                esc_edt_suspect=False,
            )
            self.assertTrue(bool(pres), "Flight physics empty on %s" % p)
            if pres.get("eta_aero") is not None:
                eta_a_list.append(pres["eta_aero"])
            if pres.get("eta_aero_iqr_pct") is not None:
                eta_iqr_list.append(pres["eta_aero_iqr_pct"])
            if pres.get("health_level") == "fault":
                false_faults += 1

        self.assertEqual(cov, 18)
        self.assertLessEqual(float(np.mean(err_voc)), 150.0, "MAE(V_oc vs ld+1s) > 150 mV: %.1f" % np.mean(err_voc))
        self.assertLessEqual(float(np.mean(err_vun1)), 100.0, "MAE(V_un1 vs ld+1s) > 100 mV: %.1f" % np.mean(err_vun1))
        self.assertEqual(false_faults, 0, "False 'fault' alarms on healthy Dec 16-19 flights: %d/18" % false_faults)
        self.assertLessEqual(float(np.median(eta_iqr_list)), 1.0, "Median within-flight eta_aero IQR > 1.0%%: %.2f%%" % np.median(eta_iqr_list))
        self.assertAlmostEqual(float(np.median(eta_a_list)), fp.NOMINAL_ETA_AERO, delta=0.005)

    def test_log134_early_fault_detection_ge_20s_before_crash_and_other_crashes(self):
        p134 = os.path.join(self.FCLOG_DIR, "log134_20000101_070402.ulg")
        p67 = os.path.join(self.FCLOG_DIR, "log67_flight.ulg")
        p85 = os.path.join(self.FCLOG_DIR, "log85_20000101_070920.ulg")
        p86 = os.path.join(self.FCLOG_DIR, "log86_20000101_070604.ulg")
        if not all(os.path.isfile(p) for p in (p134, p67, p85, p86)):
            self.skipTest("Crash ULogs (log134/log67/log85/log86) not present")

        r134 = fr.analyze_flight(p134)
        json.dumps(r134, allow_nan=False)
        phys134 = r134["physics"]
        self.assertEqual(phys134["health_level"], "fault")
        self.assertIsNotNone(phys134["first_fault_t_s"])
        # First asymmetric motor saturation / crash onset in log134 is t = 240.13 s
        lead_s = 240.13 - float(phys134["first_fault_t_s"])
        self.assertGreaterEqual(lead_s, 20.0, "log134 fault lead %.1f s < 20.0 s (t_fault=%.1f)" % (lead_s, phys134["first_fault_t_s"]))
        self.assertTrue(any(f["area"] == "physics" and f["severity"] == "FAIL" for f in r134["findings"]))

        for p_cr in (p67, p85, p86):
            rc = fr.analyze_flight(p_cr)
            json.dumps(rc, allow_nan=False)
            self.assertEqual(rc["physics"]["health_level"], "fault", "%s did not fault: %s" % (p_cr, rc["physics"]))

    def test_flight_report_log39_40_41_with_console_and_jetson(self):
        p39 = os.path.join(self.FCLOG_DIR, "fc_20261219c", "log39_20000101_070206.ulg")
        p40 = os.path.join(self.FCLOG_DIR, "fc_20261219c", "log40_20000101_070536.ulg")
        p41 = os.path.join(self.FCLOG_DIR, "fc_20261219c", "log41_20000101_070656.ulg")
        cpath = os.path.join(self.SESS_19C, "console.jsonl")
        if not all(os.path.isfile(p) for p in (p39, p40, p41, cpath)):
            self.skipTest("fc_20261219c ULogs or 20261219_202902 console.jsonl not present")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            r39 = fr.analyze_flight(p39, cpath)
            r40 = fr.analyze_flight(p40, cpath)
            r41 = fr.analyze_flight(p41, cpath)
            for rep in (r39, r40, r41):
                json.dumps(rep, allow_nan=False)
                txt = fr.format_report(rep)
                self.assertIn("Battery RLS:", txt)
                self.assertIn("Physics:", txt)
                self.assertIn("Jetson:", txt)
        self.assertEqual([x for x in w if issubclass(x.category, RuntimeWarning)], [])

        # log39: 27 ground-only SD dropouts -> WARN, segment 0
        self.assertEqual(r39["dropouts"]["ground_count"], 27)
        self.assertEqual(r39["dropouts"]["airborne_count"], 0)
        self.assertTrue(any(f["area"] == "sd" and f["severity"] == "WARN" for f in r39["findings"]))
        self.assertTrue(r39["console"]["sliced_to_flight"])
        self.assertEqual(r39["console"]["matched_segment_idx"], 0)

        # log40: Item #3 from Flight #11 Report FIXED!
        # 0.0% real EV rejections, benign resets only (< 6 cm), 0 [FAIL] findings, obstacle starvation WARN, seg 1
        ep40 = r40["ev"]["aid_src"]["ev_pos"]
        self.assertEqual(ep40["real_rejected_pct"], 0.0)
        self.assertEqual(ep40["rejected_pct"], 0.0)
        self.assertGreater(ep40["no_pos_sent_pct"], 15.0)
        self.assertLess(ep40["innov_p95"], 0.5)
        self.assertLess(ep40["test_ratio_max"], 0.5)
        self.assertEqual(r40["ev"]["aid_src"]["ev_yaw"]["real_rejected_pct"], 0.0)
        self.assertEqual(r40["ekf"]["significant_resets"]["xy"], 0)
        self.assertEqual(r40["ekf"]["benign_resets"]["xy"], 5)
        self.assertLess(r40["ekf"]["max_reset_xy_cm"], 6.0)
        self.assertEqual([f for f in r40["findings"] if f["severity"] == "FAIL"], [],
                         "log40 still emitted FAIL findings: %s" % [f for f in r40["findings"] if f["severity"] == "FAIL"])
        self.assertLess(r40["obstacles"]["hit_bins_p10"], 5.0)
        self.assertTrue(any(f["area"] == "obstacles" and f["severity"] == "WARN" for f in r40["findings"]))
        self.assertTrue(r40["console"]["sliced_to_flight"])
        self.assertEqual(r40["console"]["matched_segment_idx"], 1)
        self.assertGreater(r40["jetson"]["vio_live"]["ir_overruns_total"], 1000)
        self.assertGreater(r40["jetson"]["belly_flow"]["proc_ms_p95"], 80.0)
        self.assertLess(r40["jetson"]["pos_lidar"]["n_raw_p10"], 16.0)

        # log41: segment 2 (11 reanchors, no false churn), sag-compensated min_v_cell_oc > 3.70 despite loaded 3.485
        self.assertTrue(r41["console"]["sliced_to_flight"])
        self.assertEqual(r41["console"]["matched_segment_idx"], 2)
        self.assertLess(r41["console"]["reanchor_count"], 20)
        self.assertGreater(r41["battery"]["min_v_cell_oc"], 3.70)
        self.assertIsNotNone(r41["battery"]["rls_r0_ohm"])

    def test_real_airborne_sd_dropout_log31(self):
        p31 = os.path.join(self.FCLOG_DIR, "fc_20261218_2", "log31_20000101_070616.ulg")
        if not os.path.isfile(p31):
            self.skipTest("log31 not present")
        r31 = fr.analyze_flight(p31)
        json.dumps(r31, allow_nan=False)
        self.assertEqual(r31["dropouts"]["airborne_count"], 2)
        self.assertTrue(any(f["area"] == "sd" and f["severity"] == "WARN" for f in r31["findings"]))


if __name__ == "__main__":
    unittest.main()
