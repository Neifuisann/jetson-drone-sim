#!/usr/bin/env python3
"""Comprehensive unit tests for M4 sitl-stress harness, catalog, metrics, driver, and plotter."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image as PilImage

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from e2e_3motor import sitl_driver  # noqa: E402
from e2e_3motor.catalog import (  # noqa: E402
    build_catalog,
    expand_sitl_dependencies,
    filter_cases,
    format_dry_run_plan,
)
from e2e_3motor.sitl_driver import (  # noqa: E402
    GazeboTransportHelper,
    LOGGER_TOPICS,
    MavlinkDriver,
    RosOffboardBridge,
    apply_wrench_verified,
    build_logger_topics_text,
    decode_gz_image,
)
from e2e_3motor.ulog_metrics import (  # noqa: E402
    _find_t_phys_fail_sitl,
    _first_sustained_true,
    _moving_avg,
    compute_res_single,
    evaluate_gates,
    extract_ulog_metrics,
    parse_ulog_spec,
)
import plot_3motor_diag  # noqa: E402
from plot_3motor_diag import _find_sibling_summary, plot_batch_summary, plot_single_diag  # noqa: E402
import test_3motor_land as harness  # noqa: E402


def _ds(name, data_dict, multi_id=0):
    return SimpleNamespace(name=name, multi_id=multi_id, data={k: np.asarray(v) for k, v in data_dict.items()})


def _make_synthetic_sitl_ulog(
    fail_motor=3,
    gz_lag_s=0.65,
    flip=False,
    disarm_delay_s=0.012,
    sim_gz_fail_tel=1,
    armed_end_s=None,
    drift_x=0.30,
    drift_y=0.25,
    nan_poison=False,
):
    """Build a physically consistent synthetic SITL ULog for unit testing extract_ulog_metrics."""
    dt = 0.004  # 250 Hz
    t = np.arange(0.0, 22.0, dt)
    n = len(t)
    t_us = (t * 1e6).astype(np.uint64)

    t_param = 10.0
    t_fail = t_param + gz_lag_s
    t_detect = t_fail + 0.048
    t_td = 14.500
    t_contact_4cm = t_fail + (t_td - t_fail) * (1.0 - 0.04 / 1.8)
    t_cut = t_contact_4cm + disarm_delay_s
    t_armed_off = armed_end_s if armed_end_s is not None else t_cut

    z_agl = np.zeros(n)
    vz = np.zeros(n)
    x_ned = np.zeros(n)
    y_ned = np.zeros(n)
    for k, ti in enumerate(t):
        if ti < 2.0:
            z_agl[k] = 0.0
        elif ti < 6.0:
            z_agl[k] = 1.8 * (ti - 2.0) / 4.0
            vz[k] = -1.8 / 4.0
        elif ti < t_fail:
            z_agl[k] = 1.8
        elif ti < t_td:
            frac = (ti - t_fail) / (t_td - t_fail)
            z_agl[k] = max(0.0, 1.8 * (1.0 - frac))
            vz[k] = 0.78
            x_ned[k] = drift_x * frac
            y_ned[k] = drift_y * frac
        else:
            z_agl[k] = 0.0
            x_ned[k] = drift_x
            y_ned[k] = drift_y

    z_gt = -(z_agl + 0.24)
    armed = ((t >= 1.5) & (t < t_armed_off)).astype(int)

    tilt_rad = np.zeros(n)
    wz = np.zeros(n)
    for k, ti in enumerate(t):
        if t_fail <= ti < t_td:
            tilt_rad[k] = np.radians(18.0)
            wz[k] = 16.5
        elif ti >= t_td:
            tilt_rad[k] = np.radians(175.0 if flip else 3.0)
            wz[k] = 0.0

    q0 = np.cos(tilt_rad / 2.0)
    q1 = np.sin(tilt_rad / 2.0)
    q2 = np.zeros(n)
    q3 = np.zeros(n)

    ctrl = np.full((n, 4), 0.45)
    ctrl[t < 1.5, :] = 0.0
    ctrl[t >= t_cut, :] = np.nan
    m_lag = (t >= t_fail) & (t < t_detect)
    ctrl[m_lag, fail_motor - 1] = 0.85
    ctrl[m_lag, [1, 0, 3, 2][fail_motor - 1]] = 0.25
    m_ftc = (t >= t_detect) & (t < t_cut)
    ctrl[m_ftc, fail_motor - 1] = np.nan

    esc_rpm = np.full((n, 4), 650.0)
    esc_rpm[t < 1.5, :] = 0.0
    if sim_gz_fail_tel != 0:
        esc_rpm[t >= t_fail, fail_motor - 1] = 50.0
    else:
        # Blinded mode (SIM_GZ_FAIL_TEL=0): rpm echoes cmd until t_detect!
        esc_rpm[t >= t_detect, fail_motor - 1] = 0.0
    esc_rpm[t >= t_cut, :] = 0.0

    ax = np.zeros(n)
    ay = np.zeros(n)
    az = np.full(n, -9.80665)
    az[(t >= t_fail) & (t < t_detect)] = -5.5
    az[(t >= t_td) & (t <= t_td + 0.04)] = -24.0  # ~2.45 g

    if nan_poison:
        az[int(12.0 / dt)] = np.nan
        q1[int(12.5 / dt)] = np.nan

    fd_motor = (t >= t_detect).astype(int)
    fd_mask = np.where(t >= t_detect, 1 << (fail_motor - 1), 0)
    rst_zero = np.zeros(n, dtype=int)

    data_list = [
        _ds("actuator_armed", {"timestamp": t_us, "armed": armed, "kill": np.zeros(n, dtype=int)}),
        _ds("actuator_motors", {
            "timestamp": t_us,
            "control[0]": ctrl[:, 0], "control[1]": ctrl[:, 1],
            "control[2]": ctrl[:, 2], "control[3]": ctrl[:, 3],
        }),
        _ds("esc_status", {
            "timestamp": t_us,
            "esc[0].esc_rpm": esc_rpm[:, 0], "esc[1].esc_rpm": esc_rpm[:, 1],
            "esc[2].esc_rpm": esc_rpm[:, 2], "esc[3].esc_rpm": esc_rpm[:, 3],
        }),
        _ds("failure_detector_status", {
            "timestamp": t_us, "fd_motor": fd_motor, "motor_failure_mask": fd_mask,
        }),
        _ds("vehicle_local_position_groundtruth", {
            "timestamp": t_us, "x": x_ned, "y": y_ned, "z": z_gt, "vz": vz,
        }),
        _ds("vehicle_local_position", {
            "timestamp": t_us, "x": x_ned, "y": y_ned, "z": z_gt, "vz": vz,
            "xy_reset_counter": rst_zero, "vxy_reset_counter": rst_zero, "heading_reset_counter": rst_zero,
        }),
        _ds("vehicle_attitude_groundtruth", {
            "timestamp": t_us, "q[0]": q0, "q[1]": q1, "q[2]": q2, "q[3]": q3,
        }),
        _ds("vehicle_angular_velocity", {
            "timestamp": t_us, "xyz[0]": np.zeros(n), "xyz[1]": np.zeros(n), "xyz[2]": wz,
            "xyz_derivative[0]": np.zeros(n), "xyz_derivative[1]": np.zeros(n), "xyz_derivative[2]": np.zeros(n),
        }),
        _ds("sensor_combined", {
            "timestamp": t_us,
            "accelerometer_m_s2[0]": ax, "accelerometer_m_s2[1]": ay, "accelerometer_m_s2[2]": az,
        }),
        _ds("vehicle_land_detected", {
            "timestamp": t_us, "landed": (1 - armed),
        }),
    ]
    return SimpleNamespace(
        data_list=data_list,
        initial_parameters={
            "FT_3MOT_EN": 1, "SIM_GZ_FAIL_MOT": 0, "THR_MDL_FAC": 0.75,
            "SIM_GZ_FAIL_TEL": sim_gz_fail_tel,
        },
        changed_parameters=[(int(t_param * 1e6), "SIM_GZ_FAIL_MOT", fail_motor)],
    )


class TestE2E3MotorUnit(unittest.TestCase):
    def test_catalog_completeness_tiers_1_to_4_and_urgent_altitudes(self):
        cases = build_catalog()
        ids = [c.case_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate case_ids in catalog")

        t1 = filter_cases(cases, tiers=["tier1"])
        for feat in [f"F{i}" for i in range(1, 11)]:
            cnt = sum(1 for c in t1 if c.feature == feat)
            self.assertGreaterEqual(cnt, 5, f"Tier 1 feature {feat} has < 5 cases ({cnt})")

        # T1_F7_04 and T1_F10_05 must have requires_m3=False
        by_id = {c.case_id: c for c in cases}
        self.assertFalse(by_id["T1_F7_04"].requires_m3)
        self.assertFalse(by_id["T1_F10_05"].requires_m3)

        t2 = filter_cases(cases, tiers=["tier2"])
        self.assertGreaterEqual(len(t2), 25)
        self.assertEqual(by_id["T2_ALT_01"].pair_baseline_id, "T4_BASE_M1_1p05m")
        self.assertEqual(by_id["T2_ALT_05"].target_alt_m, 1.5)
        self.assertEqual(by_id["T2_ALT_06"].target_alt_m, 2.0)
        self.assertEqual(by_id["T2_ALT_07"].target_alt_m, 4.0)
        self.assertAlmostEqual(by_id["T2_PART_03"].fail_lvl, 0.85)
        self.assertFalse(by_id["T2_PART_03"].expect_fault)
        self.assertAlmostEqual(by_id["T2_PART_06"].fail_lvl, 0.50)
        self.assertTrue(by_id["T2_PART_06"].expect_fault)

        t3 = filter_cases(cases, tiers=["tier3"])
        self.assertGreaterEqual(len(t3), 20)
        t4 = filter_cases(cases, tiers=["tier4"])
        self.assertEqual(len(t4), 39)
        t4_leg = filter_cases(cases, tiers=["tier4_legacy"])
        self.assertEqual(len(t4_leg), 4)

        hover_16 = [c for c in t4 if c.case_id.startswith("T4_HOVER_")]
        self.assertEqual(len(hover_16), 16)
        self.assertEqual({c.target_alt_m for c in hover_16}, {1.8, 4.0})
        low_4 = [c for c in t4 if c.case_id.startswith("T4_LOW_")]
        base_4 = [c for c in t4 if c.case_id.startswith("T4_BASE_")]
        self.assertEqual(len(low_4), 4)
        self.assertEqual(len(base_4), 4)
        self.assertEqual(len([c for c in t4 if c.case_id.startswith("T4_WIND_MOVE_")]), 2)
        self.assertEqual(len([c for c in t4 if c.case_id.startswith("T4_PARTIAL_")]), 2)
        self.assertEqual(len([c for c in t4 if c.case_id.startswith("T4_HEALTHY_")]), 2)
        self.assertEqual(len([c for c in t4 if c.case_id.startswith("T4_OFFLINE_")]), 9)

        # Dependency prepending for standalone tier2 (T2_ALT_01..04 need T4_BASE_M1..4_1p05m)
        dep_t2 = expand_sitl_dependencies(t2, cases)
        dep_ids = [c.case_id for c in dep_t2]
        for mot in (1, 2, 3, 4):
            self.assertLess(dep_ids.index(f"T4_BASE_M{mot}_1p05m"), dep_ids.index(f"T2_ALT_0{mot}"))

    def test_dry_run_plan_includes_wrench_and_params(self):
        cases = build_catalog()
        wind_case = [c for c in cases if c.case_id == "T4_WIND_MOVE_M1"][0]
        plan = format_dry_run_plan(wind_case)
        self.assertIn("SIM_GZ_FAIL_MOT=1", plan)
        self.assertIn("SIM_GZ_FAIL_TEL=0", plan)
        self.assertIn("MPC_THR_HOVER", plan)
        self.assertIn("ApplyLinkWrench", plan)
        self.assertIn("4.646N", plan)

        ceil_case = [c for c in cases if c.case_id == "T4_HOVER_M1_4p0m_s1"][0]
        ceil_plan = format_dry_run_plan(ceil_case)
        self.assertIn("'EKF2_RNG_A_HMAX': 12.0", ceil_plan)

    def test_parse_ulog_spec_windows(self):
        self.assertEqual(parse_ulog_spec("a/b/c.ulg"), ("a/b/c.ulg", None, None))
        self.assertEqual(parse_ulog_spec("a/b/c.ulg@140.7,351.55"), ("a/b/c.ulg", 140.7, 351.55))
        self.assertEqual(parse_ulog_spec("a/b/c.ulg@10.0,"), ("a/b/c.ulg", 10.0, None))
        self.assertEqual(parse_ulog_spec("a/b/c.ulg@,50.0"), ("a/b/c.ulg", None, 50.0))

    def test_logger_topics_line_length_lt_75(self):
        txt = build_logger_topics_text()
        lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), len(LOGGER_TOPICS))
        for line in lines:
            self.assertLess(len(line), 75)
            self.assertTrue(line.endswith(" 0 0"))

    def test_synthetic_sitl_metrics_and_gzbridge_lag(self):
        u = _make_synthetic_sitl_ulog(fail_motor=3, gz_lag_s=0.65, flip=False, disarm_delay_s=0.012, sim_gz_fail_tel=1)
        m = extract_ulog_metrics(
            "synthetic.ulg",
            case_id="T4_HOVER_M3_1p8m_s1",
            tier="tier4",
            feature="F6",
            mode="sitl",
            fail_motor_1based=3,
            ulog_obj=u,
        )
        self.assertTrue(m["passed"], f"Expected PASS, got reasons: {m['failure_reasons']}")
        self.assertEqual(m["detected_motor"], 3)
        self.assertAlmostEqual(m["t_param_fail_s"], 10.0, places=2)
        self.assertAlmostEqual(m["t_fail_s"], 10.65, delta=0.02)
        self.assertGreater(m["gz_param_lag_ms"], 600.0)
        self.assertAlmostEqual(m["detection_latency_ms"], 48.0, delta=6.0)
        self.assertAlmostEqual(m["disarm_latency_ms"], 12.0, delta=6.0)
        self.assertLess(m["final_tilt_deg"], 5.0)
        self.assertAlmostEqual(m["stabilized_spinning_tilt_deg"], 18.0, delta=1.0)
        self.assertAlmostEqual(m["steady_yaw_rate_rad_s"], 16.5, delta=0.5)
        self.assertAlmostEqual(m["peak_yaw_rate_rad_s"], 16.5, delta=0.5)
        self.assertAlmostEqual(m["min_moment_balance_spin_rad_s"], 19.09, delta=0.2)
        self.assertFalse(m["flip_detected"])
        self.assertAlmostEqual(m["touchdown_vz_mps"], 0.78, delta=0.05)
        self.assertAlmostEqual(m["xy_drift_m"], math.hypot(0.30, 0.25), delta=0.05)
        self.assertEqual(m["ekf_resets_during_3mot"], 0)
        self.assertEqual(m["false_positives"], 0)
        self.assertEqual(m["res_false_positives"], 0)

    def test_sim_gz_fail_tel_0_ignores_echoed_esc_rpm_and_preserves_res_fp_0(self):
        # Under SIM_GZ_FAIL_TEL=0, esc_rpm only drops at t_detect; t_fail_s must stay t_param=10.0,
        # and t_fail_hint=None must still yield res_false_positives==0 (compute_res_single runs AFTER _find_t_fail_sitl).
        u = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, sim_gz_fail_tel=0)
        m = extract_ulog_metrics(
            "synthetic_tel0.ulg",
            case_id="T4_HOVER_M1_1p8m_s1",
            mode="sitl",
            fail_motor_1based=1,
            t_fail_hint=None,
            ulog_obj=u,
        )
        self.assertTrue(m["passed"], m["failure_reasons"])
        self.assertAlmostEqual(m["t_fail_s"], 10.0, delta=0.01)
        self.assertIsNone(m["t_rpm_drop_s"])
        self.assertAlmostEqual(m["detection_latency_ms"], 48.0, delta=6.0)
        self.assertEqual(m["res_false_positives"], 0)

    def test_nan_poisoning_and_json_allow_nan_false(self):
        u = _make_synthetic_sitl_ulog(fail_motor=3, gz_lag_s=0.0, sim_gz_fail_tel=0, nan_poison=True)
        m = extract_ulog_metrics(
            "synthetic_nan.ulg", case_id="T_NAN", mode="sitl", fail_motor_1based=3, ulog_obj=u
        )
        # Strict JSON serialization must succeed with allow_nan=False
        s = json.dumps(m, allow_nan=False)
        self.assertNotIn("NaN", s)
        self.assertEqual(m["res_false_positives"], 0)

        # NaN passed directly into evaluate_gates must FAIL (never bypass via NaN < thresh == False)
        bad_nan = {
            "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": float("nan"),
            "flip_detected": False, "final_tilt_deg": float("nan"), "cut_to_touchdown_ms": 10.0,
            "disarm_latency_ms": 10.0, "touchdown_vz_mps": float("nan"), "xy_drift_m": float("nan"),
            "false_positives": 0, "res_false_positives": 0,
        }
        ok, reasons = evaluate_gates(bad_nan, expect_fault=True)
        self.assertFalse(ok)
        self.assertGreaterEqual(len(reasons), 4)

    def test_proactive_cut_vs_late_disarm_and_xy_drift_gates(self):
        base_ok = {
            "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": 60.0,
            "flip_detected": False, "max_tilt_deg": 20.0, "final_tilt_deg": 4.0,
            "stabilized_spinning_tilt_deg": 18.0, "actuator_armed_hz": 50.0,
            "disarm_latency_ms": -40.0, "motors_cutoff_latency_ms": -40.0, "cut_to_touchdown_ms": -40.0,
            "cut_alt_m": 0.12, "cut_vz_mps": 0.65, "z_agl_at_disarm_m": 0.12,
            "ground_active_cmd_max": 0.0, "ground_prop_strike_spin": False,
            "touchdown_vz_mps": 1.05, "touchdown_impact_g": 2.4,
            "xy_drift_m": 1.2, "final_xy_drift_m": 1.1,
            "false_positives": 0, "res_false_positives": 0,
        }
        ok, reasons = evaluate_gates(base_ok, expect_fault=True)
        self.assertTrue(ok, reasons)

        # Late disarm (200 ms) at >= 20 Hz must NEVER be masked by early cutoff
        late_arm = dict(base_ok, disarm_latency_ms=200.0, motors_cutoff_latency_ms=-40.0, cut_to_touchdown_ms=-40.0)
        ok_late, r_late = evaluate_gates(late_arm, expect_fault=True)
        self.assertFalse(ok_late)
        self.assertTrue(any("disarm_latency_ms" in r for r in r_late))

        # Premature high mid-air disarm (cut_alt_m = 0.50 > 0.30) must fail
        midair = dict(base_ok, cut_alt_m=0.50, z_agl_at_disarm_m=0.50)
        ok_mid, r_mid = evaluate_gates(midair, expect_fault=True)
        self.assertFalse(ok_mid)
        self.assertTrue(any("cut_alt_m" in r for r in r_mid))

        # Excessive cut_vz_mps (> 1.1) or touchdown_vz_mps (>= 1.2) must fail
        fast_td = dict(base_ok, touchdown_vz_mps=1.35)
        ok_ftd, _ = evaluate_gates(fast_td, expect_fault=True)
        self.assertFalse(ok_ftd)

        # Horizontal radial XY drift >= 3.0 m must fail when max_xy_drift_m=3.0, pass when None (move+gust)
        drift_bad = dict(base_ok, xy_drift_m=3.05)
        ok_dr, r_dr = evaluate_gates(drift_bad, expect_fault=True, max_xy_drift_m=3.0)
        self.assertFalse(ok_dr)
        self.assertTrue(any("xy_drift_m" in r for r in r_dr))
        ok_mv, _ = evaluate_gates(drift_bad, expect_fault=True, max_xy_drift_m=None)
        self.assertTrue(ok_mv)

    def test_unarmed_sitl_and_unexpected_t_detect_and_empty_baseline_rejected(self):
        # Empty baseline_metrics={} must explicitly fail
        good = {
            "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": 60.0,
            "flip_detected": False, "final_tilt_deg": 4.0, "cut_to_touchdown_ms": 10.0,
            "disarm_latency_ms": 10.0, "touchdown_vz_mps": 3.5, "touchdown_impact_g": 16.0,
            "xy_drift_m": 0.5, "false_positives": 0, "res_false_positives": 0,
        }
        ok_empty, r_empty = evaluate_gates(good, expect_fault=True, baseline_metrics={})
        self.assertFalse(ok_empty)
        self.assertTrue(any("baseline_metrics" in r for r in r_empty))

        # expect_fault=False must reject t_detect_s != None even if detected_motor is None
        ok_tdet, _ = evaluate_gates(
            {"mode": "sitl", "armed_flight_s": 10.0, "max_z_agl_m": 1.8, "t_detect_s": 10.05,
             "detected_motor": None, "false_positives": 0, "res_false_positives": 0},
            expect_fault=False,
        )
        self.assertFalse(ok_tdet)

        # Unarmed SITL ULog must fail on expect_fault=False
        ok_unarm, r_unarm = evaluate_gates(
            {"mode": "sitl", "armed_flight_s": 0.2, "max_z_agl_m": 0.0,
             "detected_motor": None, "t_detect_s": None, "false_positives": 0, "res_false_positives": 0},
            expect_fault=False,
        )
        self.assertFalse(ok_unarm)
        self.assertTrue(any("unarmed" in r for r in r_unarm))

    def test_gate_rejects_flip_and_slow_disarm(self):
        u_flip = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=True, disarm_delay_s=0.250)
        m = extract_ulog_metrics(
            "synthetic_flip.ulg", case_id="T1_F3_03", tier="tier1", feature="F3",
            mode="sitl", fail_motor_1based=1, ulog_obj=u_flip,
        )
        self.assertFalse(m["passed"])
        self.assertTrue(m["flip_detected"])
        self.assertTrue(any("flip_detected" in r for r in m["failure_reasons"]))
        self.assertTrue(any("disarm_latency_ms" in r for r in m["failure_reasons"]))

    def test_gate_relative_baseline_improvement(self):
        base = {"touchdown_vz_mps": 3.34, "touchdown_impact_g": 16.5}
        good = {
            "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": 60.0,
            "flip_detected": False, "max_tilt_deg": 18.0, "final_tilt_deg": 4.0,
            "stabilized_spinning_tilt_deg": None, "disarm_latency_ms": 14.0,
            "motors_cutoff_latency_ms": 12.0, "cut_to_touchdown_ms": 12.0, "z_agl_at_disarm_m": 0.02,
            "touchdown_vz_mps": 0.95, "touchdown_impact_g": 3.1, "xy_drift_m": 0.8,
            "false_positives": 0, "res_false_positives": 0,
        }
        ok, reasons = evaluate_gates(good, expect_fault=True, baseline_metrics=base)
        self.assertTrue(ok, reasons)

        worse = dict(good, touchdown_vz_mps=3.50)
        ok2, reasons2 = evaluate_gates(worse, expect_fault=True, baseline_metrics=base)
        self.assertFalse(ok2)
        self.assertTrue(any("baseline" in r for r in reasons2))

    def test_res_single_identifies_correct_motor_on_synthetic_loss(self):
        u = _make_synthetic_sitl_ulog(fail_motor=3, gz_lag_s=0.0)
        ri = compute_res_single(u, t_fail_hint=10.0)
        self.assertTrue(ri["valid"])
        m_post = (ri["t"] >= 10.02) & (ri["t"] <= 10.045)
        peak_per_motor = np.max(ri["res_single"][m_post], axis=0)
        self.assertEqual(int(np.argmax(peak_per_motor)) + 1, 3)

    def test_sitl_driver_type_mask_param1_101_pump_timeout_decode_and_t2_part_03(self):
        # 1. decode_gz_image buffer check + 5 formats
        for pf, ch in ((1, 1), (3, 3), (8, 3), (4, 4), (5, 4)):
            arr = decode_gz_image(SimpleNamespace(width=4, height=3, pixel_format_type=pf, data=b"\x10" * (4 * 3 * ch)))
            self.assertEqual(arr.shape, (3, 4, 3))
        self.assertIsNone(decode_gz_image(SimpleNamespace(width=4, height=3, pixel_format_type=3, data=b"\x10" * 5)))

        # 2. send_pos_target_ned type_mask & inject_failure_pre_m3 param1=101
        drv = MavlinkDriver.__new__(MavlinkDriver)
        drv.boot_s = 1.0
        drv.mavutil = SimpleNamespace(mavlink=SimpleNamespace(MAV_FRAME_LOCAL_NED=1))
        sent = []
        drv.m = SimpleNamespace(
            target_system=1, target_component=1,
            mav=SimpleNamespace(
                set_position_target_local_ned_send=lambda *a: sent.append(("sp", a[4])),
                command_long_send=lambda *a: sent.append(("cmd", a[2], a[4])),
            ),
            recv_match=lambda **kw: None,
        )
        drv.send_pos_target_ned(0, 0, -1.8, vx=1.0, use_vel=True)
        drv.send_pos_target_ned(0, 0, -1.8, use_vel=False)
        drv.inject_failure_pre_m3(2)
        self.assertEqual(sent[0], ("sp", (64 | 128 | 256 | 1 | 2 | 2048)))  # Z hold preserved!
        self.assertEqual(sent[1], ("sp", (64 | 128 | 256 | 8 | 16 | 32 | 2048)))
        self.assertEqual(sent[2], ("cmd", 420, 101))  # FAILURE_UNIT_SYSTEM_MOTOR = 101

        # 3. pump() wall-clock timeout
        with self.assertRaises(TimeoutError):
            drv.pump(5.0, wall_timeout_s=0.05)

        # 4. T2_PART_03 (fail_motor=1, expect_fault=False) commands NAV_LAND after fault
        cases = build_catalog()
        t2_p3 = [c for c in cases if c.case_id == "T2_PART_03"][0]
        cmds = []

        class _FakeMav:
            boot_s = 2.0
            armed = True
            pos_ned = (0.0, 0.0, -1.8)
            yaw_rad = 0.0
            sp_count = 0
            mavutil = SimpleNamespace(mavlink=SimpleNamespace(
                MAV_CMD_DO_SET_MODE=176, MAV_CMD_COMPONENT_ARM_DISARM=400,
                MAV_CMD_NAV_LAND=21, MAV_PARAM_TYPE_INT32=6,
            ))

            def pump(self, sim_seconds=0.0, sp_cb=None, wall_timeout_s=None):
                self.boot_s += sim_seconds
                if sp_cb is not None:
                    sp_cb(self.boot_s)

            def send_pos_target_ned(self, *a, **kw):
                self.sp_count += 1

            def probe_m3_params(self):
                return {
                    "firmware_mode": "post_m3", "has_ft_3mot": True, "has_sim_gz_fail": True,
                    "found": {"FT_3MOT_EN": (1, 6), "SIM_GZ_FAIL_TEL": (0, 6)},
                    "optional_found": {}, "missing": [],
                }

            def param_set(self, *a):
                return 0

            def cmd(self, cid, *p):
                cmds.append(cid)
                if cid == 21:
                    self.armed = False

        fake_mav = _FakeMav()
        fake_gz = mock.MagicMock()
        fake_gz.save_snapshot.return_value = None
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=fake_mav), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz), \
                 mock.patch.object(sitl_driver, "RosOffboardBridge", side_effect=RuntimeError("no ros")):
                sitl_driver.run_sitl_case(t2_p3, out_dir=td)
        self.assertIn(21, cmds, "T2_PART_03 must issue MAV_CMD_NAV_LAND")
        self.assertGreaterEqual(fake_mav.sp_count, 4)

    def test_plotter_empty_and_corrupt_snapshot_resilience_and_batch_4x2(self):
        with tempfile.TemporaryDirectory() as td:
            sum_path = os.path.join(td, "summary.json")
            png_path = os.path.join(td, "batch.png")
            # Empty runs must render placeholder PNG cleanly instead of raising ValueError
            with open(sum_path, "w") as f:
                json.dump({"runs": []}, f)
            plot_batch_summary(sum_path, png_path)
            self.assertTrue(os.path.exists(png_path))

            # Non-empty 4x2 batch summary
            with open(sum_path, "w") as f:
                json.dump({
                    "runs": [
                        {"case_id": "C1", "detection_latency_ms": 60.0, "cut_to_touchdown_ms": -25.0,
                         "cut_alt_m": 0.12, "cut_vz_mps": 0.65, "touchdown_vz_mps": 0.78,
                         "final_tilt_deg": 4.0, "xy_drift_m": 0.6, "peak_yaw_rate_rad_s": 16.0,
                         "steady_yaw_rate_rad_s": 14.5, "max_braking_decel_mps2": 4.2, "passed": True},
                        {"case_id": "C2", "detection_latency_ms": None, "disarm_latency_ms": 9400.0,
                         "touchdown_vz_mps": 3.40, "final_tilt_deg": 35.0, "is_baseline": True, "passed": False},
                    ]
                }, f)
            plot_batch_summary(sum_path, png_path)
            with PilImage.open(png_path) as im:
                self.assertGreaterEqual(im.width, 1400)
                self.assertGreaterEqual(im.height, 1200)

            # Corrupt 0-byte snapshot + narrow window missing esc_status must not crash plot_single_diag
            bad_snap = os.path.join(td, "corrupt.png")
            with open(bad_snap, "wb"):
                pass
            diag_png = os.path.join(td, "diag_corrupt.png")
            log85 = os.path.join(os.path.dirname(SCRIPTS_DIR), "data_bench/fclog/log85_20000101_070920.ulg@10.0,15.0")
            if os.path.exists(log85.split("@")[0]):
                plot_single_diag(log85, diag_png, snapshots=[bad_snap])
                self.assertTrue(os.path.exists(diag_png))

    def test_shell_cli_and_world_propagation_and_host_checks_genuine(self):
        sh_path = os.path.join(SCRIPTS_DIR, "test_3motor_land.sh")
        r_list = subprocess.run([sh_path, "--list", "--tier=tier4"], capture_output=True, text=True, check=True)
        self.assertIn("T4_HOVER_M1_1p8m_s1", r_list.stdout)
        self.assertIn("T4_HOVER_M1_4p0m_s1", r_list.stdout)
        r_dry = subprocess.run([sh_path, "--dry-run", "--tier=tier3", "--case=T3_19"],
                               capture_output=True, text=True, check=True)
        self.assertIn("world=indoor_1k", r_dry.stdout)
        self.assertIn("0 SITL processes launched", r_dry.stdout)
        r_miss = subprocess.run([sh_path, "--tier"], capture_output=True, text=True, check=False)
        self.assertEqual(r_miss.returncode, 2)

        # Verify run_host_check generates real artifacts in an empty out_dir (not passing via stub)
        cases = {c.case_id: c for c in build_catalog()}
        with tempfile.TemporaryDirectory() as td:
            res_schema = harness.run_host_check(cases["T1_F8_02"], td)
            self.assertTrue(res_schema["passed"], res_schema)
            self.assertTrue(os.path.isfile(os.path.join(td, "T1_F8_02/schema_probe.json")))

            res_mon = harness.run_host_check(cases["T1_F8_05"], td)
            self.assertTrue(res_mon["passed"], res_mon)
            self.assertTrue(os.path.isfile(os.path.join(td, "T1_F8_05/montage_check.png")))

            res_batch = harness.run_host_check(cases["T1_F9_04"], td)
            self.assertTrue(res_batch["passed"], res_batch)
            self.assertTrue(os.path.isfile(os.path.join(td, "T1_F9_04/batch_summary.png")))

            res_m2 = harness.run_host_check(cases["T1_F7_04"], td)
            self.assertTrue(res_m2["passed"], res_m2)

            # Real post-M3 tree has holybro_kakuteh7_default built with FT_3MOT_EN -> PASS
            res_kfw = harness.run_host_check(cases["T1_F7_02"], td)
            self.assertEqual(res_kfw["status"], "PASS", res_kfw)
            self.assertTrue(res_kfw["passed"])

            # Mocked empty root exercises PRE_M3_PARAM_MISSING guard deterministically
            with tempfile.TemporaryDirectory() as empty_root:
                with mock.patch.object(harness, "ROOT", empty_root):
                    res_kfw_miss = harness.run_host_check(cases["T1_F7_02"], td)
                    self.assertEqual(res_kfw_miss["status"], "PRE_M3_PARAM_MISSING")
                    res_patch_miss = harness.run_host_check(cases["T1_F10_01"], td)
                    self.assertEqual(res_patch_miss["status"], "PRE_M3_PARAM_MISSING")

    def test_pre_m3_param_probe_returns_missing_status(self):
        fake_mav = mock.MagicMock()
        fake_mav.probe_m3_params.return_value = {
            "firmware_mode": "pre_m3",
            "has_ft_3mot": False,
            "has_sim_gz_fail": True,
            "found": {"SIM_GZ_FAIL_MOT": (0, 6)},
            "optional_found": {},
            "missing": ["FT_3MOT_EN"],
        }
        cases = build_catalog()
        c_m3 = [c for c in cases if c.case_id == "T4_HOVER_M1_1p8m_s1"][0]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=fake_mav):
                res = sitl_driver.run_sitl_case(c_m3, out_dir=td, allow_pre_m3_fallback=False)
        self.assertEqual(res["status"], "PRE_M3_PARAM_MISSING")
        self.assertFalse(res["passed"])
        self.assertIn("FT_3MOT_EN", res["missing_params"])

    def test_late_disarm_fails_at_2hz_actuator_armed_and_missing_aa_in_sitl(self):
        base_ok = {
            "mode": "sitl", "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": 60.0,
            "flip_detected": False, "max_tilt_deg": 20.0, "final_tilt_deg": 4.0,
            "stabilized_spinning_tilt_deg": 18.0, "actuator_armed_hz": 2.0,
            "t_touchdown_s": 14.5,
            "disarm_latency_ms": -40.0, "motors_cutoff_latency_ms": -40.0, "cut_to_touchdown_ms": -40.0,
            "cut_alt_m": 0.12, "cut_vz_mps": 0.65, "z_agl_at_disarm_m": 0.12,
            "ground_active_cmd_max": 0.0, "ground_prop_strike_spin": False,
            "touchdown_vz_mps": 1.05, "touchdown_impact_g": 2.4,
            "xy_drift_m": 1.2, "final_xy_drift_m": 1.1,
            "false_positives": 0, "res_false_positives": 0,
        }
        # Late disarm (200 ms) at real PX4 2.0 Hz actuator_armed rate MUST fail even with proactive cut (-40 ms)
        late_2hz = dict(base_ok, actuator_armed_hz=2.0, disarm_latency_ms=200.0, cut_to_touchdown_ms=-40.0)
        ok_2hz, r_2hz = evaluate_gates(late_2hz, expect_fault=True)
        self.assertFalse(ok_2hz)
        self.assertTrue(any("disarm_latency_ms" in r for r in r_2hz), r_2hz)

        # Missing actuator_armed in SITL when t_touchdown_s is present must also fail
        no_aa = dict(base_ok, actuator_armed_hz=0.0, disarm_latency_ms=None)
        ok_noaa, r_noaa = evaluate_gates(no_aa, expect_fault=True)
        self.assertFalse(ok_noaa)
        self.assertTrue(any("disarm_latency_ms" in r for r in r_noaa), r_noaa)

        # Full extract_ulog_metrics check with 2.0 Hz actuator_armed, proactive cutoff (-40 ms), late disarm (+200 ms)
        u = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        t_aa_2hz = np.arange(0.0, 22.0, 0.5)
        t_td_approx = 14.400
        t_dis_late = t_td_approx + 0.200
        # Insert immediate transition sample at t_dis_late like Commander.cpp
        t_aa_all = np.sort(np.append(t_aa_2hz, t_dis_late))
        armed_2hz = ((t_aa_all >= 1.5) & (t_aa_all < t_dis_late)).astype(int)
        u.data_list = [
            _ds("actuator_armed", {"timestamp": (t_aa_all * 1e6).astype(np.uint64), "armed": armed_2hz, "kill": np.zeros(len(t_aa_all), dtype=int)})
            if d.name == "actuator_armed" else d
            for d in u.data_list
        ]
        m = extract_ulog_metrics("syn_2hz_late.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u)
        self.assertLess(m["actuator_armed_hz"], 3.0)
        self.assertGreater(m["actuator_armed_hz"], 1.5)
        self.assertLess(m["cut_to_touchdown_ms"], 0.0)
        self.assertGreater(m["disarm_latency_ms"], 150.0)
        self.assertFalse(m["passed"])
        self.assertTrue(any("disarm_latency_ms" in r for r in m["failure_reasons"]), m["failure_reasons"])

    def test_t2_part_03_post_t_param_residual_spike_fails_and_4nan_disarm_ignored(self):
        # Synthetic T2_PART_03: fail_motor=1, expect_fault=False, SIM_GZ_FAIL_MOT=1 at 10.0s, fd_motor=0,
        # but with a real single-motor residual spike at 10.50..10.70 s -> must FAIL res_false_positives & residual detection!
        dt = 0.004
        t = np.arange(0.0, 16.0, dt)
        n = len(t)
        t_us = (t * 1e6).astype(np.uint64)
        armed = ((t >= 1.5) & (t < 15.0)).astype(int)
        z_agl = np.where(t < 2.0, 0.0, np.where(t < 5.0, 1.8 * (t - 2.0) / 3.0, np.where(t < 13.5, 1.8, 0.0)))
        ctrl = np.full((n, 4), 0.45)
        ctrl[t < 1.5, :] = 0.0
        ctrl[t >= 15.0, :] = 0.0
        # Inject post-t_param single-motor residual spike at 10.50..10.70 s (M1 commanded high while thrust absent)
        m_spike = (t >= 10.50) & (t < 10.70)
        ctrl[m_spike, 0] = 0.85
        az = np.full(n, -9.80665)
        q0 = np.ones(n)
        q_zero = np.zeros(n)
        rst = np.zeros(n, dtype=int)
        u = SimpleNamespace(
            data_list=[
                _ds("actuator_armed", {"timestamp": t_us, "armed": armed, "kill": rst}),
                _ds("actuator_motors", {
                    "timestamp": t_us,
                    "control[0]": ctrl[:, 0], "control[1]": ctrl[:, 1],
                    "control[2]": ctrl[:, 2], "control[3]": ctrl[:, 3],
                }),
                _ds("failure_detector_status", {"timestamp": t_us, "fd_motor": rst, "motor_failure_mask": rst}),
                _ds("vehicle_local_position_groundtruth", {"timestamp": t_us, "x": q_zero, "y": q_zero, "z": -(z_agl + 0.24), "vz": q_zero}),
                _ds("vehicle_local_position", {
                    "timestamp": t_us, "x": q_zero, "y": q_zero, "z": -(z_agl + 0.24), "vz": q_zero,
                    "xy_reset_counter": rst, "vxy_reset_counter": rst, "heading_reset_counter": rst,
                }),
                _ds("vehicle_attitude_groundtruth", {"timestamp": t_us, "q[0]": q0, "q[1]": q_zero, "q[2]": q_zero, "q[3]": q_zero}),
                _ds("vehicle_angular_velocity", {
                    "timestamp": t_us, "xyz[0]": q_zero, "xyz[1]": q_zero, "xyz[2]": q_zero,
                    "xyz_derivative[0]": q_zero, "xyz_derivative[1]": q_zero, "xyz_derivative[2]": q_zero,
                }),
                _ds("sensor_combined", {"timestamp": t_us, "accelerometer_m_s2[0]": q_zero, "accelerometer_m_s2[1]": q_zero, "accelerometer_m_s2[2]": az}),
                _ds("vehicle_land_detected", {"timestamp": t_us, "landed": 1 - armed}),
            ],
            initial_parameters={"FT_3MOT_EN": 1, "SIM_GZ_FAIL_MOT": 0, "THR_MDL_FAC": 0.75, "SIM_GZ_FAIL_TEL": 0},
            changed_parameters=[(int(10.0 * 1e6), "SIM_GZ_FAIL_MOT", 1)],
        )
        m = extract_ulog_metrics("t2_part_03_spike.ulg", case_id="T2_PART_03", mode="sitl", fail_motor_1based=1, expect_fault=False, ulog_obj=u)
        self.assertGreaterEqual(m["res_false_positives"], 1)
        self.assertIsNotNone(m["res_t_detect_s"])
        self.assertEqual(m["res_detected_motor"], 1)
        self.assertFalse(m["passed"])
        self.assertTrue(any("res_false_positives" in r for r in m["failure_reasons"]))
        self.assertTrue(any("unexpected residual" in r for r in m["failure_reasons"]))

        # evaluate_gates must also reject unexpected res_t_detect_s / res_detected_motor when expect_fault=False
        ok_rdet, r_rdet = evaluate_gates(
            {"mode": "sitl", "armed_flight_s": 10.0, "max_z_agl_m": 1.8, "false_positives": 0,
             "res_false_positives": 0, "res_t_detect_s": 10.55, "res_detected_motor": 1},
            expect_fault=False,
        )
        self.assertFalse(ok_rdet)
        self.assertTrue(any("unexpected residual" in r for r in r_rdet))

        # Clean T2_PART_03 where all 4 actuator_motors emit NaN simultaneously right before armed->0 must NOT set t_detect_s
        ctrl_clean = np.full((n, 4), 0.45)
        ctrl_clean[t < 1.5, :] = 0.0
        ctrl_clean[(t >= 14.996) & (t < 15.004), :] = np.nan
        ctrl_clean[t >= 15.004, :] = 0.0
        u.data_list = [
            _ds("actuator_motors", {
                "timestamp": t_us,
                "control[0]": ctrl_clean[:, 0], "control[1]": ctrl_clean[:, 1],
                "control[2]": ctrl_clean[:, 2], "control[3]": ctrl_clean[:, 3],
            }) if d.name == "actuator_motors" else (
                _ds("sensor_combined", {"timestamp": t_us, "accelerometer_m_s2[0]": q_zero, "accelerometer_m_s2[1]": q_zero, "accelerometer_m_s2[2]": np.full(n, -9.80665)})
                if d.name == "sensor_combined" else d
            )
            for d in u.data_list
        ]
        m_clean = extract_ulog_metrics("t2_part_03_4nan.ulg", case_id="T2_PART_03", mode="sitl", fail_motor_1based=1, expect_fault=False, ulog_obj=u)
        self.assertIsNone(m_clean["t_detect_s"])
        self.assertIsNone(m_clean["detected_motor"])
        self.assertTrue(m_clean["passed"], m_clean["failure_reasons"])

    def test_firmware_mode_pre_m3_without_ft_3mot_en(self):
        u_pre = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, sim_gz_fail_tel=0)
        u_pre.initial_parameters = {"SIM_GZ_FAIL_MOT": 0, "THR_MDL_FAC": 0.75, "SIM_GZ_FAIL_TEL": 0}
        m_pre = extract_ulog_metrics("pre_m3.ulg", mode="sitl", fail_motor_1based=1, is_baseline=True, ulog_obj=u_pre)
        self.assertEqual(m_pre["firmware_mode"], "pre_m3")

        u_post = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, sim_gz_fail_tel=0)
        m_post = extract_ulog_metrics("post_m3.ulg", mode="sitl", fail_motor_1based=1, is_baseline=True, ulog_obj=u_post)
        self.assertEqual(m_post["firmware_mode"], "post_m3")

    def test_plotter_zero_byte_invalid_json_and_signed_zero_brake(self):
        with tempfile.TemporaryDirectory() as td:
            empty_json = os.path.join(td, "empty.json")
            with open(empty_json, "w"):
                pass
            png1 = os.path.join(td, "empty_batch.png")
            plot_batch_summary(empty_json, png1)
            self.assertTrue(os.path.isfile(png1) and os.path.getsize(png1) > 1000)

            bad_json = os.path.join(td, "bad.json")
            with open(bad_json, "w") as f:
                f.write("{corrupt json")
            png2 = os.path.join(td, "bad_batch.png")
            plot_batch_summary(bad_json, png2)
            self.assertTrue(os.path.isfile(png2) and os.path.getsize(png2) > 1000)

            # Signed-zero max_braking_decel_mps2 = -0.023 on log86 must format as 0.0 m/s^2, not -0.0 m/s^2
            log86 = os.path.join(os.path.dirname(SCRIPTS_DIR), "data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0")
            if os.path.exists(log86.split("@")[0]):
                import matplotlib.axes
                titles = []
                orig_set_title = matplotlib.axes.Axes.set_title

                def _spy_title(ax_self, label, *args, **kwargs):
                    titles.append(str(label))
                    return orig_set_title(ax_self, label, *args, **kwargs)

                png_z = os.path.join(td, "log86_zero.png")
                with mock.patch.object(matplotlib.axes.Axes, "set_title", _spy_title):
                    plot_single_diag(log86, png_z, t_fail_hint=351.65, fail_motor=1)
                self.assertTrue(any("max brake=0.0 m/s^2" in t for t in titles), titles)
                self.assertFalse(any("max brake=-0.0 m/s^2" in t for t in titles), titles)

    def test_duplicate_timestamps_produce_zero_runtime_warnings(self):
        # Construct duplicate timestamps in angular_velocity (no xyz_derivative), distance_sensor, and lp_gt
        t = np.array([0.0, 1.5, 2.0, 2.0, 4.0, 6.0, 10.0, 10.0, 10.05, 11.0, 12.5, 12.5, 14.5, 16.0])
        n = len(t)
        t_us = (t * 1e6).astype(np.uint64)
        armed = ((t >= 1.5) & (t < 14.5)).astype(int)
        z_agl = np.array([0.0, 0.0, 0.2, 0.2, 1.0, 1.8, 1.8, 1.8, 1.75, 1.2, 0.5, 0.5, 0.0, 0.0])
        vz = np.array([0.0, 0.0, -0.4, -0.4, -0.4, 0.0, 0.0, 0.0, 0.5, 0.7, 0.7, 0.7, 0.0, 0.0])
        ctrl = np.full((n, 4), 0.45)
        ctrl[t < 1.5, :] = 0.0
        ctrl[t >= 14.5, :] = np.nan
        q0 = np.ones(n)
        qz = np.zeros(n)
        rst = np.zeros(n, dtype=int)
        u_dist = SimpleNamespace(
            data_list=[
                _ds("actuator_armed", {"timestamp": t_us, "armed": armed, "kill": rst}),
                _ds("actuator_motors", {
                    "timestamp": t_us,
                    "control[0]": ctrl[:, 0], "control[1]": ctrl[:, 1],
                    "control[2]": ctrl[:, 2], "control[3]": ctrl[:, 3],
                }),
                _ds("distance_sensor", {"timestamp": t_us, "current_distance": z_agl + 0.1}),
                _ds("vehicle_attitude", {"timestamp": t_us, "q[0]": q0, "q[1]": qz, "q[2]": qz, "q[3]": qz}),
                _ds("vehicle_angular_velocity", {"timestamp": t_us, "xyz[0]": qz, "xyz[1]": qz, "xyz[2]": qz}),
                _ds("sensor_combined", {"timestamp": t_us, "accelerometer_m_s2[0]": qz, "accelerometer_m_s2[1]": qz, "accelerometer_m_s2[2]": np.full(n, -9.80665)}),
                _ds("vehicle_land_detected", {"timestamp": t_us, "landed": 1 - armed}),
            ],
            initial_parameters={"THR_MDL_FAC": 0.0},
            changed_parameters=[],
        )
        u_gt = SimpleNamespace(
            data_list=u_dist.data_list + [
                _ds("vehicle_local_position_groundtruth", {"timestamp": t_us, "x": qz, "y": qz, "z": -(z_agl + 0.24), "vz": vz}),
            ],
            initial_parameters={"FT_3MOT_EN": 1, "THR_MDL_FAC": 0.75},
            changed_parameters=[(int(10.0 * 1e6), "SIM_GZ_FAIL_MOT", 1)],
        )
        with tempfile.TemporaryDirectory() as td:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                extract_ulog_metrics("dup_dist.ulg", mode="offline_ulog", expect_fault=False, ulog_obj=u_dist)
                extract_ulog_metrics("dup_gt.ulg", mode="sitl", fail_motor_1based=1, t_fail_hint=10.0, is_baseline=True, ulog_obj=u_gt)
                with mock.patch("plot_3motor_diag.ULog", return_value=u_dist):
                    plot_single_diag("dup_dist.ulg", os.path.join(td, "dup.png"))
            rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(len(rt_warns), 0, [str(w.message) for w in rt_warns])

    def test_negative_cut_vz_ascending_fails_gate(self):
        base_ok = {
            "expected_motor": 1, "detected_motor": 1, "detection_latency_ms": 60.0,
            "flip_detected": False, "max_tilt_deg": 20.0, "final_tilt_deg": 4.0,
            "stabilized_spinning_tilt_deg": 18.0, "actuator_armed_hz": 2.0,
            "disarm_latency_ms": -40.0, "motors_cutoff_latency_ms": -40.0, "cut_to_touchdown_ms": -40.0,
            "cut_alt_m": 0.12, "cut_vz_mps": -2.5, "z_agl_at_disarm_m": 0.12,
            "ground_active_cmd_max": 0.0, "ground_prop_strike_spin": False,
            "touchdown_vz_mps": 1.05, "touchdown_impact_g": 2.4,
            "xy_drift_m": 1.2, "final_xy_drift_m": 1.1,
            "false_positives": 0, "res_false_positives": 0,
        }
        ok_asc, r_asc = evaluate_gates(base_ok, expect_fault=True)
        self.assertFalse(ok_asc)
        self.assertTrue(any("cut_vz_mps" in r for r in r_asc), r_asc)

        # Small negative jitter within [-0.5, 1.1] passes
        ok_jit, r_jit = evaluate_gates(dict(base_ok, cut_vz_mps=-0.2), expect_fault=True)
        self.assertTrue(ok_jit, r_jit)

    def test_ground_prop_strike_spin_passive_bounce_vs_powered_and_flip(self):
        # 1. Passive rigid-skid slap (>3g bounce) with ao=0, am<=0.01, upright, no flip -> MUST NOT flag
        u_passive = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        sc = [d for d in u_passive.data_list if d.name == "sensor_combined"][0]
        t_sc = sc.data["timestamp"].astype(float) * 1e-6
        t_td = 14.400
        m_bounce = (t_sc >= t_td + 0.28) & (t_sc <= t_td + 0.30)
        sc.data["accelerometer_m_s2[2]"][m_bounce] = -44.0  # ~4.49 g rigid skid slap
        ao_zero = _ds("actuator_outputs", {
            "timestamp": sc.data["timestamp"],
            "output[0]": np.where((t_sc >= 1.5) & (t_sc < 14.36), 750.0, 0.0),
            "output[1]": np.where((t_sc >= 1.5) & (t_sc < 14.36), 750.0, 0.0),
            "output[2]": np.where((t_sc >= 1.5) & (t_sc < 14.36), 750.0, 0.0),
            "output[3]": np.where((t_sc >= 1.5) & (t_sc < 14.36), 750.0, 0.0),
        })
        u_passive.data_list.append(ao_zero)
        m_pass = extract_ulog_metrics("passive_bounce.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_passive)
        self.assertTrue(m_pass["passed"], m_pass["failure_reasons"])
        self.assertFalse(m_pass["ground_prop_strike_spin"])
        self.assertGreater(m_pass["post_touchdown_flip_g"], 3.0)
        self.assertEqual(m_pass["ground_active_ao_max"], 0.0)

        # 2. Normalized actuator_outputs (<=2.0) active on ground (>0.05) -> MUST flag True
        u_norm = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        t_us = u_norm.data_list[0].data["timestamp"]
        t_n = t_us.astype(float) * 1e-6
        ao_norm = _ds("actuator_outputs", {
            "timestamp": t_us,
            "output[0]": np.where((t_n >= 1.5) & (t_n < 15.2), 0.45, 0.0),
            "output[1]": np.where((t_n >= 1.5) & (t_n < 15.2), 0.45, 0.0),
            "output[2]": np.zeros(len(t_n)),
            "output[3]": np.zeros(len(t_n)),
        })
        u_norm.data_list.append(ao_norm)
        m_norm = extract_ulog_metrics("norm_ao.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_norm)
        self.assertTrue(m_norm["ground_prop_strike_spin"])
        self.assertAlmostEqual(m_norm["ground_active_ao_max"], 0.45, places=2)

        # 3. Unpowered ground flip (final_tilt >= 20 deg + >3g impact) with ao=0 -> MUST flag True
        u_unpow_flip = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=True, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        sc_f = [d for d in u_unpow_flip.data_list if d.name == "sensor_combined"][0]
        t_f = sc_f.data["timestamp"].astype(float) * 1e-6
        sc_f.data["accelerometer_m_s2[2]"][(t_f >= 14.80) & (t_f <= 14.82)] = -50.0
        u_unpow_flip.data_list.append(_ds("actuator_outputs", {
            "timestamp": t_us,
            "output[0]": np.zeros(len(t_n)), "output[1]": np.zeros(len(t_n)),
            "output[2]": np.zeros(len(t_n)), "output[3]": np.zeros(len(t_n)),
        }))
        m_uflip = extract_ulog_metrics("unpow_flip.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_unpow_flip)
        self.assertTrue(m_uflip["ground_prop_strike_spin"])

    def test_first_impact_touchdown_on_flipped_rebound_vs_upright(self):
        # Construct flipped rebound baseline (T4_BASE_M1_1p05m pattern):
        # First crash at t=10.80 s (acc_g ~ 100g) while z_agl=0.35 m, rebounds to 3.0 m, z_agl<=0.04 at t=14.80 s
        dt = 0.004
        t = np.arange(0.0, 18.0, dt)
        n = len(t)
        t_us = (t * 1e6).astype(np.uint64)
        t_fail = 10.0
        t_crash = 10.80
        z_agl = np.zeros(n)
        vz = np.zeros(n)
        for k, ti in enumerate(t):
            if 2.0 <= ti < 6.0:
                z_agl[k] = 1.05 * (ti - 2.0) / 4.0
            elif 6.0 <= ti < t_fail:
                z_agl[k] = 1.05
            elif t_fail <= ti < t_crash:
                frac = (ti - t_fail) / (t_crash - t_fail)
                z_agl[k] = 1.05 - 0.70 * frac
                vz[k] = 2.95
            elif t_crash <= ti < 14.80:
                # Rebound arc up to 3.0 m before hitting z<=0.04 at 14.80 s
                frac = (ti - t_crash) / (14.80 - t_crash)
                z_agl[k] = max(0.041, 0.35 + 2.65 * math.sin(math.pi * frac)) if frac < 0.99 else 0.02
                vz[k] = 0.40
            else:
                z_agl[k] = 0.0

        armed = ((t >= 1.5) & (t < 16.0)).astype(int)
        tilt_rad = np.where(t >= t_crash, np.radians(130.0), np.where(t >= t_fail, np.radians(70.0), 0.0))
        az = np.full(n, -9.80665)
        az[(t >= t_crash) & (t <= t_crash + 0.012)] = -1000.0  # >100 g first crash
        rst = np.zeros(n, dtype=int)
        ctrl = np.full((n, 4), 0.45)
        u_reb = SimpleNamespace(
            data_list=[
                _ds("actuator_armed", {"timestamp": t_us, "armed": armed, "kill": rst}),
                _ds("actuator_motors", {
                    "timestamp": t_us, "control[0]": ctrl[:, 0], "control[1]": ctrl[:, 1],
                    "control[2]": ctrl[:, 2], "control[3]": ctrl[:, 3],
                }),
                _ds("vehicle_local_position_groundtruth", {"timestamp": t_us, "x": np.zeros(n), "y": np.zeros(n), "z": -(z_agl + 0.24), "vz": vz}),
                _ds("vehicle_attitude_groundtruth", {"timestamp": t_us, "q[0]": np.cos(tilt_rad / 2), "q[1]": np.sin(tilt_rad / 2), "q[2]": np.zeros(n), "q[3]": np.zeros(n)}),
                _ds("vehicle_angular_velocity", {"timestamp": t_us, "xyz[0]": np.zeros(n), "xyz[1]": np.zeros(n), "xyz[2]": np.zeros(n)}),
                _ds("sensor_combined", {"timestamp": t_us, "accelerometer_m_s2[0]": np.zeros(n), "accelerometer_m_s2[1]": np.zeros(n), "accelerometer_m_s2[2]": az}),
                _ds("vehicle_land_detected", {"timestamp": t_us, "landed": 1 - armed}),
            ],
            initial_parameters={"FT_3MOT_EN": 0, "SIM_GZ_FAIL_MOT": 0, "THR_MDL_FAC": 0.75},
            changed_parameters=[(int(t_fail * 1e6), "SIM_GZ_FAIL_MOT", 1)],
        )
        m_reb = extract_ulog_metrics("rebound.ulg", mode="sitl", fail_motor_1based=1, is_baseline=True, ulog_obj=u_reb)
        self.assertAlmostEqual(m_reb["t_touchdown_s"], t_crash, delta=0.02)
        self.assertAlmostEqual(m_reb["touchdown_vz_mps"], 2.95, delta=0.05)
        self.assertGreater(m_reb["touchdown_impact_g"], 90.0)

        # Upright landing with >4g impact within 0.15s of t_z04 keeps t_z04 identically
        u_up = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        sc_u = [d for d in u_up.data_list if d.name == "sensor_combined"][0]
        t_u = sc_u.data["timestamp"].astype(float) * 1e-6
        sc_u.data["accelerometer_m_s2[2]"][(t_u >= 14.38) & (t_u <= 14.42)] = -50.0  # 5.1g right around z<=0.04
        m_up = extract_ulog_metrics("upright_imp.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_up)
        self.assertGreater(m_up["t_touchdown_s"], 14.39)
        self.assertLess(m_up["t_touchdown_s"], 14.43)

    def test_partial_loss_dual_physical_onset_reporting_and_catalog_gates(self):
        # Catalog verification: partial loss cases vs 100%-kill cases
        by_id = {c.case_id: c for c in build_catalog()}
        for cid in ("T4_PARTIAL_M1_20pct", "T4_PARTIAL_M3_20pct", "T2_PART_01", "T2_PART_02"):
            self.assertEqual(by_id[cid].max_detect_ms, 180.0, cid)
            self.assertEqual(by_id[cid].max_phys_detect_ms, 120.0, cid)
        self.assertEqual(by_id["T2_PART_06"].max_detect_ms, 250.0)
        self.assertEqual(by_id["T2_PART_06"].max_phys_detect_ms, 200.0)
        for cid in ("T4_HOVER_M1_1p8m_s1", "T1_F5_01", "T1_F4_05"):
            self.assertEqual(by_id[cid].max_detect_ms, 120.0, cid)
            self.assertIsNone(by_id[cid].max_phys_detect_ms, cid)

        # Synthetic 20% partial loss with 40ms physical lag in xyz_derivative and 148ms param-to-detect
        u = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        u.initial_parameters["SIM_GZ_FAIL_LVL"] = 0.20
        av = [d for d in u.data_list if d.name == "vehicle_angular_velocity"][0]
        fd = [d for d in u.data_list if d.name == "failure_detector_status"][0]
        am = [d for d in u.data_list if d.name == "actuator_motors"][0]
        t_av = av.data["timestamp"].astype(float) * 1e-6
        t_param = 10.0
        t_phys = 10.040
        t_det = 10.148
        # Motor 1 loss: M3_MIX[:,0] = [-1, +1] -> dwx > 0, dwy < 0
        av.data["xyz_derivative[0]"][t_av >= t_phys] = 2.0
        av.data["xyz_derivative[1]"][t_av >= t_phys] = -2.0
        fd.data["fd_motor"] = (t_av >= t_det).astype(int)
        fd.data["motor_failure_mask"] = np.where(t_av >= t_det, 1, 0)
        for col in ("control[0]", "control[1]", "control[2]", "control[3]"):
            am.data[col][(t_av >= t_param) & (t_av < t_det)] = 0.45
        am.data["control[0]"][(t_av >= t_det) & (t_av < 14.3)] = np.nan

        m_ok = extract_ulog_metrics(
            "partial_20pct.ulg", case_id="T4_PARTIAL_M1_20pct", mode="sitl",
            fail_motor_1based=1, max_detect_ms=180.0, max_phys_detect_ms=120.0, ulog_obj=u,
        )
        self.assertTrue(m_ok["passed"], m_ok["failure_reasons"])
        self.assertAlmostEqual(m_ok["sim_gz_fail_lvl"], 0.20, places=3)
        self.assertAlmostEqual(m_ok["t_param_fail_s"], t_param, delta=0.005)
        self.assertAlmostEqual(m_ok["t_phys_fail_s"], t_phys, delta=0.020)
        self.assertGreater(m_ok["gz_phys_lag_ms"], 15.0)
        self.assertAlmostEqual(m_ok["detection_latency_ms"], 148.0, delta=6.0)
        self.assertLessEqual(m_ok["phys_detection_latency_ms"], 120.0)

        # Must fail if max_phys_detect_ms is tighter than phys_detection_latency_ms
        m_strict = extract_ulog_metrics(
            "partial_strict.ulg", case_id="T4_PARTIAL_M1_20pct", mode="sitl",
            fail_motor_1based=1, max_detect_ms=180.0, max_phys_detect_ms=50.0, ulog_obj=u,
        )
        self.assertFalse(m_strict["passed"])
        self.assertTrue(any("phys_detection_latency_ms" in r for r in m_strict["failure_reasons"]))

    def test_aggressive_healthy_bounded_xy_clear_wrench_and_teardown_order(self):
        cases = {c.case_id: c for c in build_catalog()}
        aggr = cases["T4_HEALTHY_AGGR_SLEW"]
        events = []

        class _FakeMav:
            boot_s = 2.0
            armed = True
            pos_ned = (0.0, 0.0, -1.8)
            yaw_rad = 0.0
            att_rp_deg = (0.5, 5.0)
            imu_acc_xy = (2.1, 0.0)
            mavutil = SimpleNamespace(mavlink=SimpleNamespace(
                MAV_CMD_DO_SET_MODE=176, MAV_CMD_COMPONENT_ARM_DISARM=400,
                MAV_CMD_NAV_LAND=21, MAV_PARAM_TYPE_INT32=6,
            ))

            def __init__(self):
                self.m = SimpleNamespace(close=lambda: events.append("mav_close"))
                self.sp_hist = []

            def pump(self, sim_seconds=0.0, sp_cb=None, wall_timeout_s=None):
                self.boot_s += sim_seconds
                if sp_cb is not None:
                    sp_cb(self.boot_s)
                if len(self.sp_hist) > 0 and self.boot_s > 25.0:
                    self.armed = False

            def send_pos_target_ned(self, x, y, z, vx=0, vy=0, vz=0, yaw=0, yawspeed=0, use_vel=False, use_yawspeed=False):
                self.sp_hist.append((use_vel, x, y, vx, vy, yawspeed))

            def probe_m3_params(self):
                return {
                    "firmware_mode": "post_m3", "has_ft_3mot": True, "has_sim_gz_fail": True,
                    "found": {"FT_3MOT_EN": (1, 6), "SIM_GZ_FAIL_TEL": (0, 6)},
                    "optional_found": {}, "missing": [],
                }

            def param_set(self, *a):
                return 0

            def cmd(self, cid, *p):
                events.append(("cmd", cid))
                if cid == 21:
                    self.armed = False

        class _FakeGz:
            def __init__(self):
                self.odom_rows = [(1.0, 0.0, 0.0, 0.24, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
                self._vel_idx = 0

            def wait_wrench_connected(self, timeout_s=10.0):
                return True

            def get_latest_odom_vel_xy(self):
                self._vel_idx += 1
                return (0.0, 0.0) if (self._vel_idx % 2 == 1) else (0.5, 0.0)

            def set_wrench(self, fx, fy, fz=0.0):
                events.append(("set_wrench", round(fx, 2), round(fy, 2)))

            def clear_wrench(self):
                events.append("clear_wrench")

            def save_snapshot(self, out_path):
                return None

            def save_odom_csv(self, out_path):
                events.append("save_odom_csv")

            def close(self):
                events.append("gz_close")

        class _FakeRos:
            def publish(self, x, y, z, vx=0.0, vy=0.0, vz=0.0, yaw=0.0, yawspeed=0.0, use_vel=False):
                fake_mav.sp_hist.append((use_vel, x, y, vx, vy, yawspeed))

            def close(self):
                events.append("ros_close")

        fake_mav = _FakeMav()
        fake_gz = _FakeGz()
        fake_ros = _FakeRos()
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=fake_mav), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz), \
                 mock.patch.object(sitl_driver, "RosOffboardBridge", return_value=fake_ros), \
                 mock.patch.object(sitl_driver.time, "sleep", lambda s: None):
                sitl_driver.run_sitl_case(aggr, out_dir=td)

        # Alternating gusts (+6.19 -> -6.19) and clear_wrench BEFORE MAV_CMD_NAV_LAND (21)
        wrench_sets = [e for e in events if isinstance(e, tuple) and e[0] == "set_wrench"]
        self.assertGreaterEqual(len(wrench_sets), 2)
        self.assertGreater(wrench_sets[0][1], 5.0)
        self.assertLess(wrench_sets[1][1], -5.0)
        nav_land_idx = events.index(("cmd", 21))
        clear_idxs = [i for i, e in enumerate(events) if e == "clear_wrench"]
        self.assertTrue(any(ci < nav_land_idx for ci in clear_idxs), events)
        # Position recenter (use_vel=False) executed before NAV_LAND
        self.assertFalse(fake_mav.sp_hist[-1][0])
        # Exact teardown order: save_odom_csv -> ros_close -> gz_close -> mav_close
        self.assertLess(events.index("save_odom_csv"), events.index("ros_close"))
        self.assertLess(events.index("ros_close"), events.index("gz_close"))
        self.assertLess(events.index("gz_close"), events.index("mav_close"))

        # Teardown also runs in finally if mid-flight RuntimeError occurs
        events_err = []
        fake_mav_err = _FakeMav()
        fake_mav_err.m = SimpleNamespace(close=lambda: events_err.append("mav_close"))
        fake_gz_err = _FakeGz()
        fake_gz_err.wait_wrench_connected = lambda timeout_s=10.0: False
        fake_gz_err.close = lambda: events_err.append("gz_close")
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=fake_mav_err), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz_err):
                with self.assertRaises(RuntimeError):
                    sitl_driver.run_sitl_case(aggr, out_dir=td)
        self.assertEqual(events_err, ["gz_close", "mav_close"])

    def test_apply_wrench_verified_retries_and_raises_on_unengaged(self):
        calls = []
        gz_mock = mock.MagicMock()
        gz_mock.set_wrench.side_effect = lambda fx, fy, fz=0.0: calls.append(("set", fx, fy))
        gz_mock.clear_wrench.side_effect = lambda: calls.append("clear")
        # Attempt 1 fails (dv=0, tilt=0, imu=0), Attempt 2 succeeds (dv=0.5)
        vel_seq = iter([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.5, 0.0)])
        gz_mock.get_latest_odom_vel_xy.side_effect = lambda: next(vel_seq)
        mav_mock = SimpleNamespace(att_rp_deg=(0.0, 0.0), imu_acc_xy=(0.0, 0.0), pump=lambda dt, sp_cb=None: None)
        with mock.patch.object(sitl_driver.time, "sleep", lambda s: None):
            apply_wrench_verified(gz_mock, mav_mock, 6.195, 0.0, 2.0, need_clear=False, max_attempts=3)
        self.assertEqual(calls, [("set", 6.195, 0.0), "clear", ("set", 6.195, 0.0)])

        # Always-zero feedback raises RuntimeError after 3 attempts
        gz_bad = mock.MagicMock()
        gz_bad.get_latest_odom_vel_xy.return_value = (0.0, 0.0)
        with mock.patch.object(sitl_driver.time, "sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                apply_wrench_verified(gz_bad, mav_mock, 6.195, 0.0, 2.0, need_clear=False, max_attempts=3)
        self.assertEqual(gz_bad.set_wrench.call_count, 3)

    def test_mavlink_pump_drains_buffered_packets_before_computing_end(self):
        drv = MavlinkDriver.__new__(MavlinkDriver)
        drv.boot_s = 5.0
        drv.armed = False
        drv.rng_m = None
        drv.pos_ned = None
        drv.vel_ned = None
        drv.yaw_rad = 0.0
        drv.att_rp_deg = None
        drv.imu_acc_xy = None
        drv.nav_state_custom = None
        drv.mavutil = SimpleNamespace(mavlink=SimpleNamespace(MAV_TYPE_GCS=6, MAV_MODE_FLAG_SAFETY_ARMED=128))

        def _mk_msg(boot_ms):
            return SimpleNamespace(time_boot_ms=boot_ms, get_type=lambda: "ATTITUDE", yaw=0.0, roll=0.0, pitch=0.0)

        # Two stale buffered packets up to 9.0s, then live packets advancing from 9.0 -> 9.6s
        queued = [_mk_msg(7000), _mk_msg(9000)]
        live = [_mk_msg(9200), _mk_msg(9600)]

        def _recv_match(blocking=True, timeout=0.02):
            if not blocking:
                return queued.pop(0) if queued else None
            return live.pop(0) if live else None

        drv.m = SimpleNamespace(target_system=1, recv_match=_recv_match)
        drv.pump(0.5, wall_timeout_s=2.0)
        self.assertGreaterEqual(drv.boot_s, 9.5)

    def test_gazebo_transport_helper_close_and_ros_offboard_close_idempotent(self):
        unsub = []
        gz = GazeboTransportHelper.__new__(GazeboTransportHelper)
        gz._lock = sitl_driver.threading.Lock()
        gz._closed = False
        gz._subscribed_topics = ["/sim/ground_truth/odom", "/camera/infra1/image"]
        gz._latest_odom_vel_xy = None
        gz.odom_rows = []
        gz.latest_infra1 = None
        gz.latest_observer = None
        gz.node = SimpleNamespace(unsubscribe=lambda t: unsub.append(t))
        gz.pub_wrench = object()
        gz.clr_wrench = object()

        with mock.patch.object(sitl_driver.time, "sleep", lambda s: None):
            gz.close()
            gz.close()  # idempotent
        self.assertTrue(gz._closed)
        self.assertEqual(unsub, ["/sim/ground_truth/odom", "/camera/infra1/image"])
        self.assertIsNone(gz.node)
        self.assertIsNone(gz.pub_wrench)
        self.assertIsNone(gz.clr_wrench)

        # Late callback after close() is ignored
        gz._on_odom(SimpleNamespace())
        self.assertEqual(len(gz.odom_rows), 0)

        # RosOffboardBridge.close() destroys publishers, node, and calls try_shutdown
        destroyed = []
        ros = RosOffboardBridge.__new__(RosOffboardBridge)
        ros.pub_mode = "pm"
        ros.pub_sp = "ps"
        ros.node = SimpleNamespace(
            destroy_publisher=lambda p: destroyed.append(("pub", p)),
            destroy_node=lambda: destroyed.append(("node", True)),
        )
        ros._rclpy = SimpleNamespace(ok=lambda: True, try_shutdown=lambda: destroyed.append(("try_shutdown", True)))
        ros.close()
        self.assertEqual(destroyed, [("pub", "pm"), ("pub", "ps"), ("node", True), ("try_shutdown", True)])
        self.assertIsNone(ros.node)

    def test_plotter_malformed_json_shapes_no_attribute_error(self):
        with tempfile.TemporaryDirectory() as td:
            for idx, payload in enumerate(([1, 2, 3], {"foo": "bar"}, {"runs": None}, {"runs": ["bad", 42]})):
                jp = os.path.join(td, f"bad_{idx}.json")
                pp = os.path.join(td, f"bad_{idx}.png")
                with open(jp, "w") as f:
                    json.dump(payload, f)
                plot_batch_summary(jp, pp)
                self.assertTrue(os.path.isfile(pp) and os.path.getsize(pp) > 1000)

    def test_shell_empty_equals_option_fails_fast_exit_2(self):
        sh_path = os.path.join(SCRIPTS_DIR, "test_3motor_land.sh")
        for opt in ("--tier=", "--case=", "--out-dir=", "--world="):
            res = subprocess.run([sh_path, opt], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 2, f"{opt} returned {res.returncode}: {res.stderr}")

    def test_host_checks_zero_resource_warnings(self):
        cases = {c.case_id: c for c in build_catalog()}
        with tempfile.TemporaryDirectory() as td:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                for cid in ("T1_F1_03", "T1_F3_01", "T1_F7_01", "T1_F7_02", "T1_F7_03", "T1_F7_04"):
                    res = harness.run_host_check(cases[cid], td)
                    self.assertTrue(res["passed"], f"{cid}: {res}")
            res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
            self.assertEqual(len(res_warns), 0, [str(w.message) for w in res_warns])

    def test_ao_dis_prefault_isolation_and_normalized_ao_thresh(self):
        # 1. Post-disarm stuck PWM (1100 us for 7.0s vs 1000 us pre-arm for 1.5s) must NOT inflate ao_dis
        u_pwm = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        t_us = u_pwm.data_list[0].data["timestamp"]
        t_n = t_us.astype(float) * 1e-6
        t_cut = 14.360
        pwm_out = np.where(t_n < 1.5, 1000.0, np.where(t_n < t_cut, 1500.0, 1100.0))
        u_pwm.data_list.append(_ds("actuator_outputs", {
            "timestamp": t_us,
            "output[0]": pwm_out, "output[1]": pwm_out, "output[2]": pwm_out, "output[3]": pwm_out,
        }))
        m_pwm = extract_ulog_metrics("pwm_stuck_1100.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_pwm)
        self.assertTrue(m_pwm["ground_prop_strike_spin"], m_pwm)
        self.assertAlmostEqual(m_pwm["ground_active_ao_max"], 1100.0, places=1)
        self.assertFalse(m_pwm["passed"])
        self.assertTrue(any("ground_prop_strike_spin" in r for r in m_pwm["failure_reasons"]), m_pwm["failure_reasons"])

        # Fallback when pre-fault disarmed slice has 0 samples (all pre-fault samples armed)
        u_no_pre = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        aa_np = [d for d in u_no_pre.data_list if d.name == "actuator_armed"][0]
        aa_np.data["armed"] = (t_n < t_cut).astype(int)
        pwm_clean = np.where(t_n < t_cut, 1500.0, 1000.0)
        u_no_pre.data_list.append(_ds("actuator_outputs", {
            "timestamp": t_us,
            "output[0]": pwm_clean, "output[1]": pwm_clean, "output[2]": pwm_clean, "output[3]": pwm_clean,
        }))
        m_nopre = extract_ulog_metrics("pwm_fallback.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_no_pre)
        self.assertFalse(m_nopre["ground_prop_strike_spin"])
        self.assertTrue(m_nopre["passed"], m_nopre["failure_reasons"])

        # 2. Normalized [0..1] actuator_outputs must NOT trigger mid-air t_ao_cut
        u_norm = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        norm_out = np.where(t_n < 1.5, 0.0, np.where(t_n < t_cut, 0.45, 0.0))
        u_norm.data_list.append(_ds("actuator_outputs", {
            "timestamp": t_us,
            "output[0]": norm_out, "output[1]": norm_out, "output[2]": norm_out, "output[3]": norm_out,
        }))
        m_norm = extract_ulog_metrics("norm_clean.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u_norm)
        self.assertTrue(m_norm["passed"], m_norm["failure_reasons"])
        self.assertGreater(m_norm["cut_to_touchdown_ms"], -120.0)
        self.assertLessEqual(m_norm["cut_alt_m"], 0.30)
        self.assertFalse(m_norm["ground_prop_strike_spin"])

    def test_midair_4p5g_spike_does_not_snap_t_touchdown(self):
        u = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        sc = [d for d in u.data_list if d.name == "sensor_combined"][0]
        t_sc = sc.data["timestamp"].astype(float) * 1e-6
        # Inject a 4.5 g mid-air spike at t=11.5s (where z_agl ~ 1.2 m > 0.70 m)
        sc.data["accelerometer_m_s2[2]"][(t_sc >= 11.496) & (t_sc <= 11.508)] = -44.2
        m = extract_ulog_metrics("midair_spike.ulg", mode="sitl", fail_motor_1based=1, ulog_obj=u)
        self.assertTrue(m["passed"], m["failure_reasons"])
        self.assertGreater(m["t_touchdown_s"], 14.30)
        self.assertLess(m["t_touchdown_s"], 14.55)

    def test_t_phys_fail_sitl_uses_pre_p95_and_rejects_tail_single_sample(self):
        # 1. _first_sustained_true(..., allow_tail=False) rejects 1-sample tail spike
        t_arr = np.arange(0.0, 1.0, 0.004)
        cond_tail = np.zeros(len(t_arr), dtype=bool)
        cond_tail[-1] = True
        self.assertIsNotNone(_first_sustained_true(t_arr, cond_tail, 0, min_dur_s=0.012, allow_tail=True))
        self.assertIsNone(_first_sustained_true(t_arr, cond_tail, 0, min_dur_s=0.012, allow_tail=False))

        # 2. Pre-fault 3.0 rad/s^2 single-sample vibration spike must NOT mask 1.5 rad/s^2 physical onset
        u = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        av = [d for d in u.data_list if d.name == "vehicle_angular_velocity"][0]
        t_av = av.data["timestamp"].astype(float) * 1e-6
        t_param = 10.0
        # Inject 1-sample 3.0 rad/s^2 spike at t=9.70s (survives 20ms moving avg as ~0.6, or wider burst below p95)
        # Motor 1: proj = 0.5*(dwx - dwy); set dwx=6.0, dwy=-6.0 at single sample -> proj=6.0 before smooth
        idx_spike = int(np.argmin(np.abs(t_av - 9.70)))
        av.data["xyz_derivative[0]"][idx_spike] = 6.0
        av.data["xyz_derivative[1]"][idx_spike] = -6.0
        t_phys = 10.040
        av.data["xyz_derivative[0]"][t_av >= t_phys] = 1.5
        av.data["xyz_derivative[1]"][t_av >= t_phys] = -1.5
        t_found = _find_t_phys_fail_sitl(u, fail_motor=1, t_param=t_param)
        self.assertIsNotNone(t_found)
        self.assertAlmostEqual(t_found, t_phys, delta=0.025)

        # 3. 1-sample spike right at window end (t=10.300s) must return None (allow_tail=False)
        u_tail = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        av_t = [d for d in u_tail.data_list if d.name == "vehicle_angular_velocity"][0]
        idx_end = int(np.argmin(np.abs(t_av - (t_param + 0.30))))
        av_t.data["xyz_derivative[0]"][idx_end] = 5.0
        av_t.data["xyz_derivative[1]"][idx_end] = -5.0
        self.assertIsNone(_find_t_phys_fail_sitl(u_tail, fail_motor=1, t_param=t_param))

    def test_plot_single_diag_metrics_override_renders_status_fail_and_sibling_lookup(self):
        # Synthetic failing SITL case (stabilized_spinning_tilt_deg = 34.5 >= 30.0 -> FAIL)
        u_fail = _make_synthetic_sitl_ulog(fail_motor=2, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        att = [d for d in u_fail.data_list if d.name == "vehicle_attitude_groundtruth"][0]
        t_att = att.data["timestamp"].astype(float) * 1e-6
        m_spin = (t_att >= 12.0) & (t_att <= 12.4)
        tilt_high = np.radians(34.5)
        att.data["q[0]"][m_spin] = math.cos(tilt_high / 2.0)
        att.data["q[1]"][m_spin] = math.sin(tilt_high / 2.0)

        m_fail = extract_ulog_metrics(
            "T1_F5_02_syn.ulg", case_id="T1_F5_02", tier="tier1", feature="F5",
            mode="sitl", fail_motor_1based=2, ulog_obj=u_fail,
        )
        self.assertEqual(m_fail["status"], "FAIL")
        self.assertFalse(m_fail["passed"])

        import matplotlib.figure
        suptitles = []
        orig_suptitle = matplotlib.figure.Figure.suptitle

        def _spy_suptitle(fig_self, t, *args, **kwargs):
            suptitles.append(str(t))
            return orig_suptitle(fig_self, t, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            ulg_fake = os.path.join(td, "T1_F5_02.ulg")
            with open(ulg_fake, "wb"):
                pass
            sum_path = os.path.join(td, "summary.json")
            m_disk = dict(m_fail, ulog_path=ulg_fake)
            with open(sum_path, "w") as f:
                json.dump(m_disk, f, allow_nan=False)

            png_fail = os.path.join(td, "T1_F5_02_diag.png")
            with mock.patch("plot_3motor_diag.ULog", return_value=u_fail), \
                 mock.patch.object(matplotlib.figure.Figure, "suptitle", _spy_suptitle):
                ret = plot_single_diag(
                    ulg_fake, png_fail, t_fail_hint=m_fail["t_fail_s"], fail_motor=2, metrics_override=m_fail
                )
            self.assertEqual(ret["status"], "FAIL")
            self.assertTrue(os.path.isfile(png_fail))
            self.assertTrue(any("status=FAIL" in s for s in suptitles), suptitles)
            self.assertFalse(any("status=PASS" in s for s in suptitles), suptitles)

            # Standalone sibling summary.json lookup matches matching ULog and rejects mismatched fail_motor
            found = _find_sibling_summary(ulg_fake, t_fail_hint=m_fail["t_fail_s"], fail_motor=2)
            self.assertIsNotNone(found)
            self.assertEqual(found["status"], "FAIL")
            self.assertIsNone(_find_sibling_summary(ulg_fake, fail_motor=4))

    def test_find_sibling_summary_rejects_corrupt_and_mismatched_entries(self):
        with tempfile.TemporaryDirectory() as td:
            ulg = os.path.join(td, "log85.ulg")
            with open(ulg, "wb"):
                pass
            sum_path = os.path.join(td, "summary.json")

            def _write_raw(raw_text: str) -> None:
                with open(sum_path, "w") as f:
                    f.write(raw_text)

            # 1. Corrupt / non-finite t_fail_s must never crash or bypass t_fail_hint
            for bad_tf in ('"bad"', "[1]", "NaN", "true", "null"):
                _write_raw(f'{{"status": "PASS", "ulog_path": {json.dumps(ulg)}, "t_fail_s": {bad_tf}}}')
                self.assertIsNone(_find_sibling_summary(f"{ulg}@10.0,15.0", t_fail_hint=10.0), bad_tf)
                _write_raw(f'{{"status": "PASS", "ulog_path": {json.dumps(ulg)}, "window": [10.0, 15.0], "t_fail_s": {bad_tf}}}')
                self.assertIsNone(_find_sibling_summary(f"{ulg}@10.0,15.0", t_fail_hint=10.0), f"win+{bad_tf}")
            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "t_fail_s": 10.0}))
            self.assertIsNone(_find_sibling_summary(ulg, t_fail_hint=float("nan")))

            # 2. Symmetric window matching (unsliced vs sliced, int/float equivalence, corrupt window)
            _write_raw(json.dumps({"status": "FAIL", "ulog_path": ulg, "window": [10.0, 12.0]}))
            self.assertIsNone(_find_sibling_summary(ulg))  # sliced summary must NOT match unsliced spec
            self.assertIsNotNone(_find_sibling_summary(f"{ulg}@10.0,12.0"))

            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "window": [10, 12]}))
            self.assertIsNotNone(_find_sibling_summary(f"{ulg}@10.0,12.0"))

            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "window": None}))
            self.assertIsNone(_find_sibling_summary(f"{ulg}@10.0,12.0"))  # unsliced summary must NOT match sliced spec
            self.assertIsNotNone(_find_sibling_summary(ulg))

            for bad_win in ('["bad", 12.0]', '[NaN, 12.0]', '[true, 12.0]', '"oops"', '[10.0]'):
                _write_raw(f'{{"status": "PASS", "ulog_path": {json.dumps(ulg)}, "window": {bad_win}}}')
                self.assertIsNone(_find_sibling_summary(f"{ulg}@10.0,12.0"), bad_win)

            # 3. expected_motor=null / bool / missing must NOT match fail_motor > 0
            for bad_mot in (None, True, 2):
                _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "expected_motor": bad_mot}))
                self.assertIsNone(_find_sibling_summary(ulg, fail_motor=1), repr(bad_mot))
            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "expected_motor": 1}))
            self.assertIsNotNone(_find_sibling_summary(ulg, fail_motor=1))

            # 4. Empty, null, or missing ulog_path must NOT match
            for bad_ep in ({"status": "PASS", "ulog_path": ""}, {"status": "PASS", "ulog_path": None}, {"status": "PASS"}):
                _write_raw(json.dumps(bad_ep))
                self.assertIsNone(_find_sibling_summary(ulg), repr(bad_ep))

            # 5. Batch runs[] skips mismatched/corrupt entries and picks the exact matching run
            _write_raw(json.dumps({
                "runs": [
                    {"status": "FAIL", "ulog_path": "", "window": None, "expected_motor": 1},
                    {"status": "FAIL", "ulog_path": ulg, "window": [10.0, 12.0], "expected_motor": None, "t_fail_s": "bad"},
                    {"status": "PASS", "ulog_path": ulg, "window": [10.0, 12.0], "expected_motor": 1, "t_fail_s": 10.2},
                ]
            }))
            matched = _find_sibling_summary(f"{ulg}@10.0,12.0", t_fail_hint=10.0, fail_motor=1)
            self.assertIsNotNone(matched)
            self.assertEqual(matched["status"], "PASS")

            # 6. Unconditional t_fail_s rejection when t_fail_hint=None + fail_motor=True rejection
            for bad_tf in ('"bad"', "[1]", "NaN", "Infinity", "true"):
                _write_raw(f'{{"status": "FAIL", "ulog_path": {json.dumps(ulg)}, "t_fail_s": {bad_tf}}}')
                self.assertIsNone(_find_sibling_summary(ulg), f"t_fail_hint=None must reject {bad_tf}")
            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "t_fail_s": None}))
            self.assertIsNotNone(_find_sibling_summary(ulg))
            _write_raw(json.dumps({"status": "PASS", "ulog_path": ulg, "expected_motor": 1}))
            self.assertIsNone(_find_sibling_summary(ulg, fail_motor=True))

    def test_find_sibling_summary_path_disambiguation_and_symlink_realpath(self):
        with tempfile.TemporaryDirectory() as td:
            dir_a = os.path.join(td, "dirA")
            dir_b = os.path.join(td, "dirB")
            dir_real = os.path.join(td, "real_logs")
            os.makedirs(dir_a)
            os.makedirs(dir_b)
            os.makedirs(dir_real)
            ulg_a = os.path.join(dir_a, "flight.ulg")
            ulg_b = os.path.join(dir_b, "flight.ulg")
            ulg_real = os.path.join(dir_real, "real_flight.ulg")
            for p in (ulg_a, ulg_b, ulg_real):
                with open(p, "wb"):
                    pass
            sum_a = os.path.join(dir_a, "summary.json")

            # Exact dirA match wins over earlier colliding dirB/flight.ulg
            with open(sum_a, "w") as f:
                json.dump({
                    "runs": [
                        {"status": "FAIL", "ulog_path": ulg_b, "case_id": "WRONG_DIR_B", "window": None},
                        {"status": "PASS", "ulog_path": ulg_a, "case_id": "RIGHT_DIR_A", "window": None},
                    ]
                }, f)
            hit = _find_sibling_summary(ulg_a)
            self.assertIsNotNone(hit)
            self.assertEqual(hit["case_id"], "RIGHT_DIR_A")

            # dirB/flight.ulg alone (abs or relative) must NOT match dirA/flight.ulg
            for bad_ep in (ulg_b, os.path.join("dirB", "flight.ulg")):
                with open(sum_a, "w") as f:
                    json.dump({"runs": [{"status": "FAIL", "ulog_path": bad_ep, "case_id": "WRONG_DIR_B"}]}, f)
                self.assertIsNone(_find_sibling_summary(ulg_a), bad_ep)

            # Symlinked flight_link.ulg -> ulg_real matches summary.json entry pointing to realpath
            ulg_link = os.path.join(dir_a, "flight_link.ulg")
            os.symlink(ulg_real, ulg_link)
            with open(sum_a, "w") as f:
                json.dump({
                    "runs": [
                        {"status": "FAIL", "ulog_path": ulg_b, "case_id": "WRONG_DIR_B"},
                        {"status": "PASS", "ulog_path": ulg_real, "case_id": "SYMLINK_REAL"},
                    ]
                }, f)
            hit_sym = _find_sibling_summary(ulg_link)
            self.assertIsNotNone(hit_sym)
            self.assertEqual(hit_sym["case_id"], "SYMLINK_REAL")

            # Dual-symlink disambiguation: dirA/sym.ulg and dirB/sym.ulg both point to ulg_real;
            # exact abs_path (dirA) MUST beat dirB regardless of runs[] order.
            sym_a = os.path.join(dir_a, "dual_sym.ulg")
            sym_b = os.path.join(dir_b, "dual_sym.ulg")
            os.symlink(ulg_real, sym_a)
            os.symlink(ulg_real, sym_b)
            for runs_order in (
                [
                    {"status": "FAIL", "ulog_path": sym_b, "case_id": "WRONG_SYM_B"},
                    {"status": "PASS", "ulog_path": sym_a, "case_id": "RIGHT_SYM_A"},
                ],
                [
                    {"status": "PASS", "ulog_path": sym_a, "case_id": "RIGHT_SYM_A"},
                    {"status": "FAIL", "ulog_path": sym_b, "case_id": "WRONG_SYM_B"},
                ],
            ):
                with open(sum_a, "w") as f:
                    json.dump({"runs": runs_order}, f)
                hit_dual = _find_sibling_summary(sym_a)
                self.assertIsNotNone(hit_dual)
                self.assertEqual(hit_dual["case_id"], "RIGHT_SYM_A")

    def test_plot_single_diag_corrupt_timestamps_zero_preservation_and_negative_min_mb(self):
        u_neg = _make_synthetic_sitl_ulog(fail_motor=1, gz_lag_s=0.0, flip=False, disarm_delay_s=-0.040, sim_gz_fail_tel=0)
        av = [d for d in u_neg.data_list if d.name == "vehicle_angular_velocity"][0]
        t_av = av.data["timestamp"].astype(float) * 1e-6
        # Long pre-fault wz=0.0 + negative post-fault wz=-16.5 (overall median ~0.0, post-fault median < -1.0)
        av.data["xyz[2]"] = np.where((t_av >= 10.0) & (t_av < 14.3), -16.5, 0.0)

        import matplotlib.axes
        hlines = []
        vlines = []
        orig_axhline = matplotlib.axes.Axes.axhline
        orig_axvline = matplotlib.axes.Axes.axvline

        def _spy_axhline(ax_self, y=0, *args, **kwargs):
            hlines.append((float(y), kwargs.get("label")))
            return orig_axhline(ax_self, y=y, *args, **kwargs)

        def _spy_axvline(ax_self, x=0, *args, **kwargs):
            vlines.append((float(x), kwargs.get("label")))
            return orig_axvline(ax_self, x=x, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            ulg_p = os.path.join(td, "neg_spin.ulg")
            with open(ulg_p, "wb"):
                pass

            # 1. Corrupt timestamps in metrics_override + negative post-fault spin -> -19.1 rad/s line, no crash
            bad_override = {
                "status": "FAIL",
                "t_fail_s": 10.0,
                "t_detect_s": "bad",
                "res_t_detect_s": 10.05,
                "t_cut_s": [1],
                "t_touchdown_s": float("nan"),
                "t_disarm_s": "bad",
                "t_motors_cutoff_s": 14.0,
                "min_moment_balance_spin_rad_s": 19.0955,
                "false_positives": 0,
                "res_false_positives": 0,
            }
            out_png1 = os.path.join(td, "corrupt_events.png")
            with mock.patch("plot_3motor_diag.ULog", return_value=u_neg), \
                 mock.patch.object(matplotlib.axes.Axes, "axhline", _spy_axhline), \
                 mock.patch.object(matplotlib.axes.Axes, "axvline", _spy_axvline):
                ret1 = plot_single_diag(ulg_p, out_png1, metrics_override=bad_override)
            self.assertEqual(ret1["status"], "FAIL")
            self.assertTrue(os.path.isfile(out_png1))
            mb_lines = [y for y, lbl in hlines if lbl and "min MB spin" in lbl]
            self.assertTrue(mb_lines and all(y < -18.0 for y in mb_lines), mb_lines)

            # 2. Corrupt t_fail_s="bad" in metrics_override & t_detect_s=0.0 / t_disarm_s=0.0 preservation
            vlines.clear()
            zero_override = {
                "status": "FAIL",
                "t_fail_s": "bad",
                "t_detect_s": 0.0,
                "res_t_detect_s": 5.0,
                "t_disarm_s": 0.0,
                "t_motors_cutoff_s": 5.0,
            }
            out_png2 = os.path.join(td, "zero_preserve.png")
            with mock.patch("plot_3motor_diag.ULog", return_value=u_neg), \
                 mock.patch.object(matplotlib.axes.Axes, "axvline", _spy_axvline):
                plot_single_diag(ulg_p, out_png2, metrics_override=zero_override)
            self.assertTrue(os.path.isfile(out_png2))
            det_xs = [x for x, lbl in vlines if lbl == "t_detect"]
            dis_xs = [x for x, lbl in vlines if lbl == "t_disarm"]
            self.assertEqual(det_xs, [0.0], f"Expected t_detect=0.0 preserved, got {det_xs}")
            self.assertEqual(dis_xs, [0.0], f"Expected t_disarm=0.0 preserved, got {dis_xs}")

    def test_moving_avg_and_short_7sample_ulog_no_index_error(self):
        self.assertEqual(len(_moving_avg(np.array([]), 10)), 0)
        arr7 = np.arange(7, dtype=float)
        self.assertEqual(len(_moving_avg(arr7, 10)), 7)
        arr7_nan = np.full(7, np.nan)
        self.assertEqual(len(_moving_avg(arr7_nan, 10)), 7)
        arr7_part = np.array([1.0, np.nan, 3.0, np.nan, 5.0, 6.0, 7.0])
        out_part = _moving_avg(arr7_part, 10)
        self.assertEqual(len(out_part), 7)
        self.assertTrue(np.all(np.isfinite(out_part)))

        for all_nan in (False, True):
            dt = 0.004  # win=10 > N=7
            t = np.arange(7, dtype=float) * dt
            t_us = (t * 1e6).astype(np.uint64)
            val = np.full(7, np.nan) if all_nan else np.full(7, 0.45)
            wz_val = np.full(7, np.nan) if all_nan else np.zeros(7)
            az_val = np.full(7, np.nan) if all_nan else np.full(7, -9.80665)
            q_val = np.full(7, np.nan) if all_nan else np.ones(7)
            q0_val = np.full(7, np.nan) if all_nan else np.zeros(7)
            z_val = np.full(7, np.nan) if all_nan else np.full(7, -1.5)
            u_short = SimpleNamespace(
                data_list=[
                    _ds("actuator_armed", {"timestamp": t_us, "armed": np.ones(7, dtype=int), "kill": np.zeros(7, dtype=int)}),
                    _ds("actuator_motors", {
                        "timestamp": t_us, "control[0]": val, "control[1]": val, "control[2]": val, "control[3]": val,
                    }),
                    _ds("vehicle_angular_velocity", {
                        "timestamp": t_us, "xyz[0]": wz_val, "xyz[1]": wz_val, "xyz[2]": wz_val,
                        "xyz_derivative[0]": wz_val, "xyz_derivative[1]": wz_val, "xyz_derivative[2]": wz_val,
                    }),
                    _ds("sensor_combined", {
                        "timestamp": t_us, "accelerometer_m_s2[0]": wz_val, "accelerometer_m_s2[1]": wz_val, "accelerometer_m_s2[2]": az_val,
                    }),
                    _ds("vehicle_attitude_groundtruth", {
                        "timestamp": t_us, "q[0]": q_val, "q[1]": q0_val, "q[2]": q0_val, "q[3]": q0_val,
                    }),
                    _ds("vehicle_local_position_groundtruth", {
                        "timestamp": t_us, "x": wz_val, "y": wz_val, "z": z_val, "vz": wz_val,
                    }),
                ],
                initial_parameters={"FT_3MOT_EN": 1, "THR_MDL_FAC": 0.75},
                changed_parameters=[],
            )
            res = compute_res_single(u_short)
            self.assertTrue(res["valid"])
            self.assertEqual(res["res_single"].shape, (7, 4))
            m = extract_ulog_metrics("short7.ulg", mode="sitl", fail_motor_1based=1, t_fail_hint=0.004, ulog_obj=u_short)
            json.dumps(m, allow_nan=False)

    def test_audit_main_repo_catches_batch_leaks_and_ignores_legit_files(self):
        cases = {c.case_id: c for c in build_catalog()}

        def _git(repo, *args):
            r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, f"git {args} failed: {r.stderr}")
            return r

        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as out_td:
            main_repo = os.path.join(td, "jetson_mock")
            px4_repo = os.path.join(main_repo, "PX4-Autopilot")
            os.makedirs(px4_repo)
            for repo in (main_repo, px4_repo):
                _git(repo, "init")
                _git(repo, "config", "user.email", "test@example.com")
                _git(repo, "config", "user.name", "Test User")

            # Seed legitimate pre-existing layout (tracked, gitignored, untracked user files, .px4 binary)
            os.makedirs(os.path.join(main_repo, "docs"), exist_ok=True)
            os.makedirs(os.path.join(main_repo, "scripts"), exist_ok=True)
            os.makedirs(os.path.join(main_repo, "logs"), exist_ok=True)
            os.makedirs(os.path.join(main_repo, "real/firmware/px4_kakuteh7"), exist_ok=True)
            os.makedirs(os.path.join(main_repo, "pcb/4_layersV3"), exist_ok=True)
            with open(os.path.join(main_repo, ".gitignore"), "w") as f:
                f.write("/still.json\n/logs/\n/real/firmware/px4_kakuteh7/*.px4\n/PX4-Autopilot/\n")
            with open(os.path.join(main_repo, "docs/gotchas.md"), "w") as f:
                f.write("# Gotchas\nNo 3-motor artifacts here.\n")
            with open(os.path.join(main_repo, "scripts/sim.sh"), "w") as f:
                f.write("#!/usr/bin/env bash\necho sim\n")
            with open(os.path.join(main_repo, "real/firmware/px4_kakuteh7/ekf2_of_terr.patch"), "w") as f:
                f.write("--- a/ekf2.cpp\n+++ b/ekf2.cpp\n@@ -1 +1 @@\n+int ekf_ok = 1;\n")
            _git(main_repo, "add", ".gitignore", "docs/gotchas.md", "scripts/sim.sh", "real/firmware/px4_kakuteh7/ekf2_of_terr.patch")
            _git(main_repo, "commit", "-m", "init main")

            with open(os.path.join(px4_repo, "README.md"), "w") as f:
                f.write("PX4 mock\n")
            _git(px4_repo, "add", "README.md")
            _git(px4_repo, "commit", "-m", "init px4")

            # Untracked user PCB file + gitignored still.json + ap_batch log + .px4 binary containing random '3mot' bytes
            with open(os.path.join(main_repo, "pcb/4_layersV3/4_layersV3.kicad_pcb"), "w") as f:
                f.write("(kicad_pcb (version 20240108))\n")
            with open(os.path.join(main_repo, "still.json"), "w") as f:
                json.dump({"imu_bias": [0.0, 0.0, 0.0]}, f)
            with open(os.path.join(main_repo, "logs/ap_batch_qmin.log"), "w") as f:
                f.write("ardupilot batch log\n")
            with open(os.path.join(main_repo, "real/firmware/px4_kakuteh7/kakute_stock.px4"), "wb") as f:
                f.write(b"PX4FW\x00random3motbytes\x01\x02")

            with mock.patch.object(harness, "MAIN_REPO", main_repo):
                ok, detail = harness._audit_main_repo()
                self.assertTrue(ok, detail)
                for cid in ("T1_F1_01", "T1_F10_05"):
                    res = harness.run_host_check(cases[cid], out_td)
                    self.assertTrue(res["passed"], f"{cid}: {res}")

                # 1. Root leaked batch_*.{json,png} (empty, PNG, metric payload) -> MUST FAIL
                for leak_name, leak_bytes in (
                    ("batch_empty.json", b""),
                    ("batch_missing_file.png", b"\x89PNG\r\n\x1a\n"),
                    ("batch_runs_neg_cut.json", b'{"runs": [{"cut_to_touchdown_ms": -84.0}]}'),
                ):
                    lp = os.path.join(main_repo, leak_name)
                    with open(lp, "wb") as f:
                        f.write(leak_bytes)
                    ok_l, det_l = harness._audit_main_repo()
                    self.assertFalse(ok_l, f"Failed to catch {leak_name}: {det_l}")
                    for cid in ("T1_F1_01", "T1_F10_05"):
                        res_l = harness.run_host_check(cases[cid], out_td)
                        self.assertFalse(res_l["passed"], f"{cid} missed {leak_name}: {res_l}")
                    os.unlink(lp)

                # 2. Renamed content leak inside tracked subdir -> MUST FAIL
                renamed_json = os.path.join(main_repo, "docs/unrelated.json")
                with open(renamed_json, "w") as f:
                    json.dump({"cut_to_touchdown_ms": -84.0}, f)
                ok_r, det_r = harness._audit_main_repo()
                self.assertFalse(ok_r, det_r)
                os.unlink(renamed_json)

                # 3. Nested batch_summary.png inside new untracked directory -> MUST FAIL
                nested_dir = os.path.join(main_repo, "tmp_out")
                os.makedirs(nested_dir, exist_ok=True)
                nested_png = os.path.join(nested_dir, "batch_summary.png")
                with open(nested_png, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")
                ok_n, det_n = harness._audit_main_repo()
                self.assertFalse(ok_n, det_n)
                os.unlink(nested_png)
                os.rmdir(nested_dir)

                # 4. Arbitrary root stray .png -> MUST FAIL
                stray_png = os.path.join(main_repo, "random_plot.png")
                with open(stray_png, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")
                ok_s, det_s = harness._audit_main_repo()
                self.assertFalse(ok_s, det_s)
                os.unlink(stray_png)

                # 5. Tracked diff injection adding FT_3MOT_EN -> MUST FAIL
                sim_sh = os.path.join(main_repo, "scripts/sim.sh")
                with open(sim_sh, "a") as f:
                    f.write("export PX4_PARAM_FT_3MOT_EN=1\n")
                ok_d, det_d = harness._audit_main_repo()
                self.assertFalse(ok_d, det_d)
                _git(main_repo, "checkout", "--", "scripts/sim.sh")

                # 6. Untracked & gitignored *.patch with bare FT_3MOT / SIM_GZ_FAIL (no trailing '_') -> MUST FAIL
                untracked_patch = os.path.join(main_repo, "real/firmware/px4_kakuteh7/extra_bare.patch")
                for token in ("FT_3MOT", "SIM_GZ_FAIL"):
                    with open(untracked_patch, "w", encoding="utf-8") as f:
                        f.write(f"--- a/src.cpp\n+++ b/src.cpp\n+/* {token} feature */\n")
                    ok_p, det_p = harness._audit_main_repo()
                    self.assertFalse(ok_p, f"Untracked patch with bare {token} missed: {det_p}")
                    self.assertIn(f"fs_patch_content:real/firmware/px4_kakuteh7/extra_bare.patch:{token}", det_p)
                    os.unlink(untracked_patch)

                gitignore_path = os.path.join(main_repo, ".gitignore")
                with open(gitignore_path, "r", encoding="utf-8") as f:
                    orig_gitignore = f.read()
                with open(gitignore_path, "a", encoding="utf-8") as f:
                    f.write("/real/firmware/px4_kakuteh7/ignored_bare.patch\n")
                _git(main_repo, "add", ".gitignore")
                _git(main_repo, "commit", "-m", "ignore test patch")

                ignored_patch = os.path.join(main_repo, "real/firmware/px4_kakuteh7/ignored_bare.patch")
                for token in ("FT_3MOT", "SIM_GZ_FAIL"):
                    with open(ignored_patch, "w", encoding="utf-8") as f:
                        f.write(f"--- a/src.cpp\n+++ b/src.cpp\n+/* {token} */\n")
                    ok_ip, det_ip = harness._audit_main_repo()
                    self.assertFalse(ok_ip, f"Gitignored patch with bare {token} missed: {det_ip}")
                    self.assertIn(f"fs_patch_content:real/firmware/px4_kakuteh7/ignored_bare.patch:{token}", det_ip)
                    os.unlink(ignored_patch)

                with open(gitignore_path, "w", encoding="utf-8") as f:
                    f.write(orig_gitignore)
                _git(main_repo, "add", ".gitignore")
                _git(main_repo, "commit", "-m", "restore gitignore")

                # 7. Untracked text file with bare FT_3MOT (no trailing '_') -> MUST FAIL
                bare_txt = os.path.join(main_repo, "docs/bare_note.txt")
                with open(bare_txt, "w", encoding="utf-8") as f:
                    f.write("enable FT_3MOT flag\n")
                ok_bt, det_bt = harness._audit_main_repo()
                self.assertFalse(ok_bt, det_bt)
                self.assertIn("main_untracked_content:docs/bare_note.txt:FT_3MOT", det_bt)
                os.unlink(bare_txt)

                # 8. Untracked non-ASCII UTF-8 filename containing forbidden metric -> MUST FAIL
                utf8_json = os.path.join(main_repo, "docs/café_notes.json")
                with open(utf8_json, "w", encoding="utf-8") as f:
                    json.dump({"cut_to_touchdown_ms": -10}, f)
                ok_u, det_u = harness._audit_main_repo()
                self.assertFalse(ok_u, f"UTF-8 untracked filename missed: {det_u}")
                self.assertIn("main_untracked_content:docs/café_notes.json:cut_to_touchdown_ms", det_u)
                os.unlink(utf8_json)

                # Clean again -> PASS
                ok_clean, det_clean = harness._audit_main_repo()
                self.assertTrue(ok_clean, det_clean)

    def test_output_path_guard_rejects_main_repo_and_allows_worktree(self):
        with tempfile.TemporaryDirectory() as td:
            mock_main = os.path.join(td, "jetson_main")
            mock_root = os.path.join(td, "jetson_wt_3motor")
            os.makedirs(mock_main, exist_ok=True)
            os.makedirs(mock_root, exist_ok=True)

            bad_out_dir = os.path.join(mock_main, "logs_leak")
            bad_png = os.path.join(mock_main, "batch_leak.png")
            link_to_main = os.path.join(mock_root, "escape_link")
            os.symlink(mock_main, link_to_main)
            bad_via_symlink = os.path.join(link_to_main, "sneaky.png")
            good_out_dir = os.path.join(mock_root, "logs_ok")
            good_png = os.path.join(mock_root, "ok.png")

            dummy_json = os.path.join(mock_root, "dummy_summary.json")
            with open(dummy_json, "w") as f:
                json.dump({"runs": []}, f)

            with mock.patch.object(plot_3motor_diag, "MAIN_REPO", mock_main), \
                 mock.patch.object(plot_3motor_diag, "WT_ROOT", mock_root), \
                 mock.patch.object(harness, "MAIN_REPO", mock_main), \
                 mock.patch.object(harness, "ROOT", mock_root):
                with self.assertRaises(ValueError):
                    plot_single_diag("unused.ulg", bad_png)
                with self.assertRaises(ValueError):
                    plot_single_diag("unused.ulg", bad_via_symlink)
                with self.assertRaises(ValueError):
                    plot_batch_summary(dummy_json, bad_png)
                with self.assertRaises(ValueError):
                    plot_batch_summary(dummy_json, bad_via_symlink)
                with mock.patch.object(sys, "argv", ["plot_3motor_diag.py", "--batch-summary", dummy_json, "--out", bad_png]):
                    with self.assertRaises(ValueError):
                        plot_3motor_diag.main()

                # Worktree output path succeeds for plot_batch_summary
                plot_batch_summary(dummy_json, good_png)
                self.assertTrue(os.path.isfile(good_png))

                # test_3motor_land guards
                with self.assertRaises(ValueError):
                    harness.write_batch_outputs([], bad_out_dir)
                cases = {c.case_id: c for c in build_catalog()}
                with self.assertRaises(ValueError):
                    harness.run_host_check(cases["T1_F1_03"], bad_out_dir)
                with mock.patch.object(sys, "argv", ["test_3motor_land.py", "--offline-only", "--tier", "tier4", "--out-dir", bad_out_dir]):
                    with self.assertRaises(ValueError):
                        harness.main()
                with mock.patch.object(sys, "argv", ["test_3motor_land.py", "--offline-only", "--tier", "tier4", "--out-dir", link_to_main]):
                    with self.assertRaises(ValueError):
                        harness.main()

                # Worktree out_dir succeeds
                sp = harness.write_batch_outputs([], good_out_dir)
                self.assertTrue(os.path.isfile(sp))

    def test_pre_arm_ekf2_z_vz_settle_gate(self):
        cases = {c.case_id: c for c in build_catalog()}
        c_test = cases["T2_PART_03"]

        class _SettleFakeMav:
            def __init__(self, settle_after_pumps=None, final_pos=(0.0, 0.0, -0.05), final_vel=(0.0, 0.0, 0.01)):
                self.boot_s = 1.0
                self.armed = False
                self.pos_ned = (0.0, 0.0, 1.72)
                self.vel_ned = (0.0, 0.0, -2.50)
                self.yaw_rad = 0.0
                self.pump_calls = 0
                self.settle_after_pumps = settle_after_pumps
                self.final_pos = final_pos
                self.final_vel = final_vel
                self.cmds = []
                self.mavutil = SimpleNamespace(mavlink=SimpleNamespace(
                    MAV_CMD_DO_SET_MODE=176, MAV_CMD_COMPONENT_ARM_DISARM=400,
                    MAV_CMD_NAV_LAND=21, MAV_PARAM_TYPE_INT32=6,
                ))

            def pump(self, sim_seconds=0.0, sp_cb=None, wall_timeout_s=None):
                self.pump_calls += 1
                self.boot_s += sim_seconds
                if self.settle_after_pumps is not None and self.pump_calls >= self.settle_after_pumps:
                    self.pos_ned = self.final_pos
                    self.vel_ned = self.final_vel
                if sp_cb is not None:
                    sp_cb(self.boot_s)

            def send_pos_target_ned(self, *a, **kw):
                pass

            def probe_m3_params(self):
                return {
                    "firmware_mode": "post_m3", "has_ft_3mot": True, "has_sim_gz_fail": True,
                    "found": {"FT_3MOT_EN": (1, 6), "SIM_GZ_FAIL_TEL": (0, 6)},
                    "optional_found": {}, "missing": [],
                }

            def param_set(self, *a):
                return 0

            def cmd(self, cid, *p):
                self.cmds.append(cid)
                if cid == 400 and p and p[0] == 1:
                    self.armed = True
                elif cid == 21:
                    self.armed = False

        # 1. Settles from +1.72 m / -2.50 m/s within +2.0 s -> proceeds and arms cleanly
        mav_ok = _SettleFakeMav(settle_after_pumps=4, final_pos=(0.0, 0.0, -0.05), final_vel=(0.0, 0.0, 0.01))
        fake_gz = mock.MagicMock()
        fake_gz.save_snapshot.return_value = None
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=mav_ok), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz), \
                 mock.patch.object(sitl_driver, "RosOffboardBridge", side_effect=RuntimeError("no ros")):
                sitl_driver.run_sitl_case(c_test, out_dir=td)
        self.assertIn(400, mav_ok.cmds)

        # 2. Persistent |pos_ned[2]| >= 0.35 m -> raises RuntimeError before arming
        mav_bad_z = _SettleFakeMav(settle_after_pumps=None)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=mav_bad_z), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz), \
                 mock.patch.object(sitl_driver, "RosOffboardBridge", side_effect=RuntimeError("no ros")):
                with self.assertRaises(RuntimeError) as ctx:
                    sitl_driver.run_sitl_case(c_test, out_dir=td)
        self.assertIn("Pre-arm EKF2 Z failed to settle", str(ctx.exception))
        self.assertNotIn(400, mav_bad_z.cmds)

        # 3. |pos_ned[2]| < 0.35 m but |vel_ned[2]| >= 0.15 m/s -> raises RuntimeError before arming
        mav_bad_vz = _SettleFakeMav(settle_after_pumps=1, final_pos=(0.0, 0.0, 0.10), final_vel=(0.0, 0.0, 0.36))
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sitl_driver, "MavlinkDriver", return_value=mav_bad_vz), \
                 mock.patch.object(sitl_driver, "GazeboTransportHelper", return_value=fake_gz), \
                 mock.patch.object(sitl_driver, "RosOffboardBridge", side_effect=RuntimeError("no ros")):
                with self.assertRaises(RuntimeError) as ctx2:
                    sitl_driver.run_sitl_case(c_test, out_dir=td)
        self.assertIn("Pre-arm EKF2 Z failed to settle", str(ctx2.exception))
        self.assertNotIn(400, mav_bad_vz.cmds)


if __name__ == "__main__":
    unittest.main()
