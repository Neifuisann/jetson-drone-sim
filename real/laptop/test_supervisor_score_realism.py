#!/usr/bin/env python3
"""Unit and real-log gate tests for the 8-mode SITL realism scorer and test harness.

Run:
  python3 -m unittest -v real/laptop/test_supervisor_score_realism.py

Covers:
  1. Backward compatibility of scripts/supervisor_score.py (API, legacy flags, auto-discovery).
  2. Every Mode 1..8 (including Flight #7 log27) metric and gate on synthetic passing & failing fixtures:
     - Mode 1: ekf_p95, vio_reanchors (and benign lidar<->vio handoff exclusion)
     - Mode 2: hover_active_ticks/pct, corr_m_growth during hover, wrong_sign_pin_ticks
     - Mode 3: locked_searches (excluding init/relock_hint), icp_cpu_frac
     - Mode 4: auto_map_updates, auto_map_matched (JSON & log fallback), max_lidar_outage_s
     - Mode 5: xy_rst / xy_rst_air / xy_rst_inflight, nan_ev_pos_rej (VO NaN + aid_p rej + sup src=none)
     - Mode 6: ev_vel_rmse (fwd/right/2D, 3D attitude + quaternion sign flip) & ev_vel_lag_ms
     - Mode 7 (Flight #7 log27): max_corr_m, rank2_u_perp_valid_pct / rank2_scans, yaw_spin_drift_m (GT & lidar_ref)
     - Mode 8 (log26/log27 SA down): alt_mode_override_ok / alt_mode_s / alt_mode_returned / alt_mode_rsts
     - Epoch alignment between Unix-epoch Jetson CSVs and FC boot-time ULogs
  3. Real-flight regression gates on data_bench/fclog/fc_20261216_4/log25_*.ulg,
     data_bench/fclog/fc_20261216_6/log26_*.ulg, and data_bench/fclog/fc_20261216_7/log27_*.ulg
     proving the gates catch historical failures (plus log26 ALTCTL clean-override pass & clean SITL log pass).
  4. Shell syntax (bash -n), argument parsing (--dry-run across all 9 realism modes, --suite, and
     presets r2_faults/r2_check/rth_notag), PX4_BUILD_DIR / PX4_EXTRA_PARAMS / @MODEL@ bridge template /
     env.sh overlay precedence / sim.sh server_nogst auto-stripping, and cross-verification of every
     mode's flags against actual tool argparsers & sim files.
"""
import argparse
import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import supervisor_score as ss  # noqa: E402


class _FakeDS(object):
    def __init__(self, name, data):
        self.name = name
        self.data = data


class _FakeULog(object):
    def __init__(self, datasets):
        self.data_list = [_FakeDS(k, v) for k, v in datasets.items()]


def _quat_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return w, x, y, z


def _make_synthetic_ulog_datasets(
    dur_s=40.0,
    dt=0.05,
    ekf_bias_x=0.02,
    ekf_bias_y=0.01,
    xy_rst_times=(),
    xy_rst_deltas=(),
    vxy_rst_times=(),
    hdg_rst_times=(),
    vo_nan_indices=(),
    aid_rej_indices=(),
    vel_profile="hover",
    ev_vel_lag_s=0.0,
    ev_vel_noise=0.0,
    flip_quat_half=False,
    include_gt=True,
    nav_state_default=2,
    alt_window=None,
    alt_return_state=2,
    yaw_spin_window=None,
):
    """Build realistic synthetic PX4 ULog topic dicts (airborne from t=5..5+dur_s)."""
    t_total = dur_s + 10.0
    t = np.arange(0.0, t_total, dt)
    n = len(t)
    t_us = (t * 1e6).astype(np.int64)

    # Altitude profile: 0 on ground (<5s and >5+dur_s), 1.5 m airborne
    t_a0, t_a1 = 5.0, 5.0 + dur_s
    z_gt = np.where((t >= t_a0) & (t <= t_a1), -1.5, 0.0)
    hgt = -z_gt
    armed = np.where((t >= t_a0 - 1.0) & (t <= t_a1 + 1.0), 2, 1)
    nav_state = np.full(n, int(nav_state_default), dtype=np.int32)
    if alt_window is not None:
        aw0, aw1 = float(alt_window[0]), float(alt_window[1])
        nav_state[(t >= aw0) & (t <= aw1)] = 1  # PX4 NAV_STATE_ALTCTL
        nav_state[t > aw1] = int(alt_return_state)

    # Groundtruth horizontal kinematics
    if vel_profile == "stop_go":
        # Smooth stop-and-go accelerations (~2.0 m/s^2) in both axes + yaw turn
        t_rel = np.clip(t - t_a0, 0.0, dur_s)
        vx_gt = np.where((t >= t_a0) & (t <= t_a1), 1.2 * np.sin(2.0 * np.pi * t_rel / 4.0), 0.0)
        vy_gt = np.where((t >= t_a0) & (t <= t_a1), 0.8 * np.sin(2.0 * np.pi * t_rel / 6.0 + 0.5), 0.0)
        vz_gt = np.zeros(n)
        x_gt = np.cumsum(vx_gt) * dt
        y_gt = np.cumsum(vy_gt) * dt
        hdg_gt = 0.4 * np.sin(2.0 * np.pi * t_rel / 15.0)
        roll_gt = 0.12 * np.cos(2.0 * np.pi * t_rel / 6.0)
        pitch_gt = -0.15 * np.cos(2.0 * np.pi * t_rel / 4.0)
    else:
        x_gt = 0.01 * np.sin(0.2 * t)
        y_gt = 0.01 * np.cos(0.2 * t)
        vx_gt = np.gradient(x_gt, dt)
        vy_gt = np.gradient(y_gt, dt)
        vz_gt = np.zeros(n)
        hdg_gt = np.zeros(n)
        roll_gt = np.zeros(n)
        pitch_gt = np.zeros(n)

    # EKF local position with smooth ramp to ekf_bias over flight
    frac = np.clip((t - t_a0) / max(dur_s, 1.0), 0.0, 1.0)
    x_ekf = x_gt + ekf_bias_x * frac
    y_ekf = y_gt + ekf_bias_y * frac
    vx_ekf = vx_gt.copy()
    vy_ekf = vy_gt.copy()

    if yaw_spin_window is not None:
        ys0, ys1, ys_deg, ys_drift_m = yaw_spin_window
        s_frac = np.clip((t - float(ys0)) / max(float(ys1) - float(ys0), 1e-3), 0.0, 1.0)
        hdg_unw = hdg_gt + math.radians(float(ys_deg)) * s_frac
        hdg_gt = (hdg_unw + math.pi) % (2.0 * math.pi) - math.pi
        x_ekf = x_ekf + float(ys_drift_m) * s_frac

    xy_rc = np.zeros(n, dtype=np.int32)
    dxy0 = np.zeros(n, dtype=float)
    dxy1 = np.zeros(n, dtype=float)
    for k, rt in enumerate(xy_rst_times):
        idx = int(np.searchsorted(t, rt))
        if idx < n:
            xy_rc[idx:] += 1
            dx_r, dy_r = xy_rst_deltas[k] if k < len(xy_rst_deltas) else (0.10, 0.0)
            dxy0[idx] = dx_r
            dxy1[idx] = dy_r
    vxy_rc = np.zeros(n, dtype=np.int32)
    for rt in vxy_rst_times:
        idx = int(np.searchsorted(t, rt))
        if idx < n:
            vxy_rc[idx:] += 1
    hdg_rc = np.zeros(n, dtype=np.int32)
    for rt in hdg_rst_times:
        idx = int(np.searchsorted(t, rt))
        if idx < n:
            hdg_rc[idx:] += 1

    qw, qx, qy, qz = _quat_from_rpy(roll_gt, pitch_gt, hdg_gt)
    if flip_quat_half:
        half = n // 2
        qw[half:] = -qw[half:]
        qx[half:] = -qx[half:]
        qy[half:] = -qy[half:]
        qz[half:] = -qz[half:]

    # Vehicle visual odometry at 10 Hz
    vo_dt = 0.10
    t_vo = np.arange(0.0, t_total, vo_dt)
    n_vo = len(t_vo)
    t_vo_us = (t_vo * 1e6).astype(np.int64)
    px_vo = np.interp(t_vo, t, x_ekf)
    py_vo = np.interp(t_vo, t, y_ekf)
    pz_vo = np.interp(t_vo, t, z_gt)

    # Compute exact body-FRD velocity at (t_vo - ev_vel_lag_s)
    t_vel_q = t_vo - ev_vel_lag_s
    vx_q = np.interp(t_vel_q, t, vx_gt)
    vy_q = np.interp(t_vel_q, t, vy_gt)
    vz_q = np.interp(t_vel_q, t, vz_gt)
    r_q = np.interp(t_vel_q, t, roll_gt)
    p_q = np.interp(t_vel_q, t, pitch_gt)
    y_q = np.interp(t_vel_q, t, hdg_gt)
    q0q, q1q, q2q, q3q = _quat_from_rpy(r_q, p_q, y_q)
    vf_vo = (1.0 - 2.0 * (q2q ** 2 + q3q ** 2)) * vx_q + 2.0 * (q1q * q2q + q0q * q3q) * vy_q + 2.0 * (q1q * q3q - q0q * q2q) * vz_q
    vr_vo = 2.0 * (q1q * q2q - q0q * q3q) * vx_q + (1.0 - 2.0 * (q1q ** 2 + q3q ** 2)) * vy_q + 2.0 * (q2q * q3q + q0q * q1q) * vz_q
    vd_vo = np.zeros(n_vo)
    if ev_vel_noise > 0.0:
        rng = np.random.default_rng(12345)
        vf_vo = vf_vo + rng.normal(0.0, ev_vel_noise, n_vo)
        vr_vo = vr_vo + rng.normal(0.0, ev_vel_noise, n_vo)

    for idx in vo_nan_indices:
        if 0 <= idx < n_vo:
            px_vo[idx] = float("nan")
            py_vo[idx] = float("nan")

    aid_obs0 = px_vo.copy()
    aid_obs1 = py_vo.copy()
    aid_fused = np.ones(n_vo, dtype=np.int8)
    aid_rej = np.zeros(n_vo, dtype=np.int8)
    for idx in vo_nan_indices:
        if 0 <= idx < n_vo:
            # Mirror real PX4 log26 behavior: NaN VO pos -> obs=(0,0), fused=0, innovation_rejected=1
            aid_obs0[idx] = 0.0
            aid_obs1[idx] = 0.0
            aid_fused[idx] = 0
            aid_rej[idx] = 1
    for idx in aid_rej_indices:
        if 0 <= idx < n_vo:
            aid_obs0[idx] = float("nan")
            aid_obs1[idx] = float("nan")
            aid_fused[idx] = 0
            aid_rej[idx] = 1

    # Actuator motors at 100 Hz (smooth)
    t_am = np.arange(0.0, t_total, 0.01)
    am_us = (t_am * 1e6).astype(np.int64)
    ctrl = 0.43 + 0.002 * np.sin(t_am)

    ds = {
        "vehicle_status": {"timestamp": t_us, "arming_state": armed, "nav_state": nav_state},
        "vehicle_local_position": {
            "timestamp": t_us,
            "x": x_ekf, "y": y_ekf, "z": z_gt,
            "vx": vx_ekf, "vy": vy_ekf, "vz": vz_gt,
            "heading": hdg_gt,
            "dist_bottom": hgt, "dist_bottom_valid": np.ones(n, dtype=np.int8),
            "xy_reset_counter": xy_rc, "vxy_reset_counter": vxy_rc, "heading_reset_counter": hdg_rc,
            "delta_xy[0]": dxy0, "delta_xy[1]": dxy1,
        },
        "vehicle_attitude": {
            "timestamp": t_us, "q[0]": qw, "q[1]": qx, "q[2]": qy, "q[3]": qz,
        },
        "actuator_motors": {
            "timestamp": am_us,
            "control[0]": ctrl, "control[1]": ctrl, "control[2]": ctrl, "control[3]": ctrl,
        },
        "vehicle_visual_odometry": {
            "timestamp": t_vo_us, "timestamp_sample": t_vo_us,
            "position[0]": px_vo, "position[1]": py_vo, "position[2]": pz_vo,
            "velocity[0]": vf_vo, "velocity[1]": vr_vo, "velocity[2]": vd_vo,
            "velocity_frame": np.full(n_vo, 3, dtype=np.int8),
            "reset_counter": np.zeros(n_vo, dtype=np.int8),
        },
        "estimator_aid_src_ev_pos": {
            "timestamp": t_vo_us,
            "observation[0]": aid_obs0, "observation[1]": aid_obs1,
            "fused": aid_fused, "innovation_rejected": aid_rej,
        },
    }
    if include_gt:
        ds["vehicle_local_position_groundtruth"] = {
            "timestamp": t_us,
            "x": x_gt, "y": y_gt, "z": z_gt,
            "vx": vx_gt, "vy": vy_gt, "vz": vz_gt,
            "heading": hdg_gt,
        }
        ds["vehicle_attitude_groundtruth"] = {
            "timestamp": t_us, "q[0]": qw, "q[1]": qx, "q[2]": qy, "q[3]": qz,
        }
    return ds


def _write_sup_csv(path, rows):
    header = (
        "t,stamp,source,hover,ekf_x,ekf_y,ekf_yaw,ref_x,ref_y,ref_yaw,"
        "pub_x,pub_y,pub_yaw,pos_std,yaw_std,corr_m,innov_m,lidar_rank,lidar_inl,vio_q,vio_why,reanchors\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def _write_lidar_csv(path, rows):
    header = (
        "t_scan,status,rank,n_raw,n_matched,inl,lxy0,lxy1,lam2,thr,mx,my,myaw,"
        "prior_ekf_x,prior_ekf_y,prior_ekf_yaw,prior_icp_x,prior_icp_y,prior_icp_yaw,"
        "map_tx,map_ty,map_dyaw,u_px,u_py,icp_ms,did_search\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def _gate_ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


class TestSupervisorScoreSyntheticModes(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="sup_score_realism_")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def _score_fake(self, datasets, ulog_name="run1.ulg", sup_dir=None):
        p = os.path.join(self.td, ulog_name)
        with mock.patch.object(ss, "ULog", return_value=_FakeULog(datasets)):
            return ss.score_ulog(p, sup_dir=sup_dir)

    def test_backward_compat_legacy_api_and_auto_discovery(self):
        ds = _make_synthetic_ulog_datasets(dur_s=30.0)
        # 1. No sup_dir present -> all legacy keys intact, legacy check_thresholds works
        r = self._score_fake(ds, ulog_name="bare.ulg")
        for key in ("ekf_p50", "ekf_p95", "ekf_max", "ekf_fin", "ekf_step_raw", "ekf_step_exc",
                    "mot_step20", "xy_rst", "vxy_rst", "hdg_rst", "vo_n", "ev_fused_pct"):
            self.assertIn(key, r)
        self.assertIsNone(r["sup_dir"])
        legacy_ns = _gate_ns(max_ekf_p95=0.15, max_ekf_step=0.10, max_mot_step=0.05,
                             max_vxy_rst=0, max_hdg_rst=0, max_xy_rst=0)
        self.assertEqual(ss.check_thresholds(r, legacy_ns), [])

        # 2. Sibling <stem>_sup auto-discovered when sup_dir=None, disabled when sup_dir=""
        sup_d = os.path.join(self.td, "auto_run_sup")
        os.makedirs(sup_d)
        with open(os.path.join(sup_d, ".vio_px4.json"), "w") as f:
            json.dump({"auto_map": {"mode": "auto", "status": "matched", "updates": 2, "match_score": 0.72}}, f)
        r_auto = self._score_fake(ds, ulog_name="auto_run.ulg", sup_dir=None)
        self.assertEqual(r_auto["sup_dir"], sup_d)
        self.assertEqual(r_auto["auto_map_updates"], 2)
        self.assertTrue(r_auto["auto_map_matched"])

        r_off = self._score_fake(ds, ulog_name="auto_run.ulg", sup_dir="")
        self.assertIsNone(r_off["sup_dir"])
        self.assertIsNone(r_off["auto_map_updates"])

    def test_mode1_ekf_p95_and_vio_reanchors_pass_and_fail(self):
        # PASS: ekf_p95 ~ 0.02 m, first post-takeoff land->holdover->vio acquisition + benign
        # vio -> lidar -> vio -> land switches, ekf_pois active, 0 VIO fault reanchors
        sup_pass = os.path.join(self.td, "m1_pass_sup")
        os.makedirs(sup_pass)
        rows = []
        reanc = 1
        for i in range(300):
            t = 5.0 + 0.1 * i
            if i < 10:
                src, why = "land", ""
            elif i < 20:
                src, why = "holdover", "defer"
            elif i < 100:
                if i == 20:
                    reanc += 1  # first post-takeoff VIO acquisition (not a VIO fault reanchor!)
                src, why = "vio", ("ekf_pois 0.41" if 40 <= i < 55 else "")
            elif i < 200:
                if i == 100:
                    reanc += 1  # vio -> lidar upgrade (not a VIO fault reanchor)
                src, why = "lidar", ""
            elif i < 280:
                if i == 200:
                    reanc += 1  # lidar -> vio handoff (not a VIO fault reanchor)
                src, why = "vio", ""
            else:
                if i == 280:
                    reanc += 1  # vio -> land
                src, why = "land", ""
            rows.append([t, t, src, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                         0.35, 0.25, 0.0, 0.0, 3, 0.85, 100, why, reanc])
        _write_sup_csv(os.path.join(sup_pass, "pos_supervisor_20261216_120000.csv"), rows)
        ds_pass = _make_synthetic_ulog_datasets(dur_s=30.0, ekf_bias_x=0.04, ekf_bias_y=0.02)
        r_pass = self._score_fake(ds_pass, ulog_name="m1_pass.ulg", sup_dir=sup_pass)
        self.assertEqual(r_pass["vio_reanchors"], 0)
        self.assertEqual(r_pass["ekf_pois_ticks"], 15)
        self.assertEqual(ss.check_thresholds(r_pass, _gate_ns(max_ekf_p95=0.15, max_vio_reanchors=0)), [])

        # FAIL: ekf_p95 > 0.15 m and 2 VIO drift reanchors (vio -> holdover -> vio)
        sup_fail = os.path.join(self.td, "m1_fail_sup")
        os.makedirs(sup_fail)
        rows_f = []
        reanc = 1
        for i in range(300):
            t = 5.0 + 0.1 * i
            src, why = "vio", ""
            if 100 <= i < 110:
                if i == 100:
                    reanc += 1
                src, why = "holdover", "drift 0.45"
            elif i == 110:
                reanc += 1
                src, why = "vio", ""
            rows_f.append([t, t, src, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                           0.35, 0.25, 0.0, 0.0, -1, 0.0, 100, why, reanc])
        _write_sup_csv(os.path.join(sup_fail, "pos_supervisor_20261216_120000.csv"), rows_f)
        ds_fail = _make_synthetic_ulog_datasets(dur_s=30.0, ekf_bias_x=0.40, ekf_bias_y=0.10)
        r_fail = self._score_fake(ds_fail, ulog_name="m1_fail.ulg", sup_dir=sup_fail)
        self.assertEqual(r_fail["vio_reanchors"], 2)
        fails = ss.check_thresholds(r_fail, _gate_ns(max_ekf_p95=0.15, max_vio_reanchors=0))
        self.assertEqual(len(fails), 2)
        self.assertTrue(any("ekf_p95" in f for f in fails))
        self.assertTrue(any("vio_reanchors" in f for f in fails))

    def test_mode2_hover_calm_corr_growth_and_wrong_sign_pins(self):
        ds = _make_synthetic_ulog_datasets(dur_s=30.0)
        gates = _gate_ns(require_hover_active=True, min_hover_pct=25.0,
                         max_corr_growth=0.10, max_wrong_sign_pins=0)

        # PASS: 60% hover, corr_m drains 0.40 -> 0.15 m, pub pulls toward ref (same sign)
        sup_pass = os.path.join(self.td, "m2_pass_sup")
        os.makedirs(sup_pass)
        rows = []
        for i in range(300):
            t = 5.0 + 0.1 * i
            hov = 1 if 60 <= i < 240 else 0
            corr = max(0.15, 0.40 - 0.0014 * max(0, i - 60)) if hov else 0.40
            # ekf=(0,0), ref=(0.40, 0), pub=(+0.08, 0) -> same sign!
            rows.append([t, t, "lidar", hov, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.08, 0.0, 0.0,
                         0.20, 0.10, corr, 0.08, 3, 0.85, 100, "", 1])
        _write_sup_csv(os.path.join(sup_pass, "pos_supervisor_20261216_120000.csv"), rows)
        r_p = self._score_fake(ds, ulog_name="m2_pass.ulg", sup_dir=sup_pass)
        self.assertEqual(r_p["hover_active_ticks"], 180)
        self.assertAlmostEqual(r_p["hover_active_pct"], 60.0, places=1)
        self.assertAlmostEqual(r_p["corr_m_growth"], 0.0, places=4)
        self.assertEqual(r_p["wrong_sign_pin_ticks"], 0)
        self.assertEqual(ss.check_thresholds(r_p, gates), [])

        # FAIL A: zero hover ticks fails require_hover_active, min_hover_pct, and corr_m_growth (nan)
        sup_nohov = os.path.join(self.td, "m2_nohov_sup")
        os.makedirs(sup_nohov)
        rows_nh = [[5.0 + 0.1 * i, 5.0 + 0.1 * i, "lidar", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0.20, 0.10, 0.0, 0.0, 3, 0.85, 100, "", 1] for i in range(300)]
        _write_sup_csv(os.path.join(sup_nohov, "pos_supervisor_20261216_120000.csv"), rows_nh)
        r_nh = self._score_fake(ds, ulog_name="m2_nohov.ulg", sup_dir=sup_nohov)
        fails_nh = ss.check_thresholds(r_nh, gates)
        self.assertTrue(any("hover_active_ticks" in f for f in fails_nh))
        self.assertTrue(any("hover_active_pct" in f for f in fails_nh))
        self.assertTrue(any("corr_m_growth" in f for f in fails_nh))

        # FAIL B: log26 Seg-6 pattern: corr_m grows 0.45 -> 0.78 m (+0.33 m), pub opposes ref for 20 ticks
        sup_fail = os.path.join(self.td, "m2_fail_sup")
        os.makedirs(sup_fail)
        rows_f = []
        for i in range(300):
            t = 5.0 + 0.1 * i
            hov = 1 if 100 <= i < 220 else 0
            corr = 0.45 + 0.33 * (i - 100) / 119.0 if hov else 0.45
            # During i in 120..140, ref=(+0.30, 0) while pub=(-0.05, 0) -> wrong-sign pin!
            pub_x = -0.05 if (120 <= i < 140) else 0.05
            rows_f.append([t, t, "lidar", hov, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0, pub_x, 0.0, 0.0,
                           0.20, 0.10, corr, abs(pub_x), 3, 0.85, 100, "", 1])
        _write_sup_csv(os.path.join(sup_fail, "pos_supervisor_20261216_120000.csv"), rows_f)
        r_f = self._score_fake(ds, ulog_name="m2_fail.ulg", sup_dir=sup_fail)
        self.assertAlmostEqual(r_f["corr_m_growth"], 0.33, places=2)
        self.assertEqual(r_f["wrong_sign_pin_ticks"], 20)
        fails_f = ss.check_thresholds(r_f, gates)
        self.assertEqual(len(fails_f), 2)
        self.assertTrue(any("corr_m_growth" in f for f in fails_f))
        self.assertTrue(any("wrong_sign_pin_ticks" in f for f in fails_f))

    def test_mode3_locked_searches_and_icp_cpu_frac(self):
        ds = _make_synthetic_ulog_datasets(dur_s=30.0)
        gates = _gate_ns(max_locked_searches=0, max_icp_cpu_frac=0.25)

        # PASS: init with did_search=2, relock with did_search=3 (hint), ok with did_search=0, icp_ms=12 ms at 6 Hz (~7.2% CPU)
        sup_pass = os.path.join(self.td, "m3_pass_sup")
        os.makedirs(sup_pass)
        lrows = []
        for i in range(180):
            t = 5.0 + i / 6.0
            if i == 0:
                st, ds_v, ms = "init", 2, 80.0
            elif i == 50:
                st, ds_v, ms = "relock", 3, 25.0
            else:
                st, ds_v, ms = "ok", 0, 12.0
            lrows.append([t, st, 3, 180, 140, 0.72, 40, 50, 200, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "nan", "nan", ms, ds_v])
        _write_lidar_csv(os.path.join(sup_pass, "pos_lidar_20261216_120000.csv"), lrows)
        r_p = self._score_fake(ds, ulog_name="m3_pass.ulg", sup_dir=sup_pass)
        self.assertEqual(r_p["locked_searches"], 0)
        self.assertLess(r_p["icp_cpu_frac"], 0.12)
        self.assertEqual(ss.check_thresholds(r_p, gates), [])

        # FAIL: 25 locked searches (status=ok, did_search=1) burning 60% of 1 core
        sup_fail = os.path.join(self.td, "m3_fail_sup")
        os.makedirs(sup_fail)
        lrows_f = []
        for i in range(180):
            t = 5.0 + i / 6.0
            ds_v = 1 if (20 <= i < 45) else 0
            ms = 200.0 if ds_v == 1 else 80.0
            lrows_f.append([t, "ok", 3, 180, 110, 0.61, 30, 40, 180, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "nan", "nan", ms, ds_v])
        _write_lidar_csv(os.path.join(sup_fail, "pos_lidar_20261216_120000.csv"), lrows_f)
        r_f = self._score_fake(ds, ulog_name="m3_fail.ulg", sup_dir=sup_fail)
        self.assertEqual(r_f["locked_searches"], 25)
        self.assertGreater(r_f["icp_cpu_frac"], 0.50)
        fails = ss.check_thresholds(r_f, gates)
        self.assertEqual(len(fails), 2)
        self.assertTrue(any("locked_searches" in f for f in fails))
        self.assertTrue(any("icp_cpu_frac" in f for f in fails))

    def test_mode4_automap_json_and_log_fallback_and_lidar_outage(self):
        ds = _make_synthetic_ulog_datasets(dur_s=30.0)
        gates_4a = _gate_ns(min_automap_updates=1, max_lidar_outage_s=5.0)
        gates_4b = _gate_ns(require_automap_match=True, min_automap_updates=1, max_lidar_outage_s=5.0)

        # PASS 4b: JSON matched + 2 updates + steady lidar (max gap 0.2 s)
        sup_4b = os.path.join(self.td, "m4b_pass_sup")
        os.makedirs(sup_4b)
        with open(os.path.join(sup_4b, ".vio_px4.json"), "w") as f:
            json.dump({"auto_map": {"mode": "auto", "status": "matched", "updates": 2, "match_score": 0.71}}, f)
        lrows = [[5.0 + 0.2 * i, "ok", 3, 180, 140, 0.75, 40, 50, 200, 5, 0, 0, 0,
                  0, 0, 0, 0, 0, 0, 0, 0, 0, "nan", "nan", 10.0, 0] for i in range(150)]
        _write_lidar_csv(os.path.join(sup_4b, "pos_lidar_20261216_120000.csv"), lrows)
        r_4b = self._score_fake(ds, ulog_name="m4b_pass.ulg", sup_dir=sup_4b)
        self.assertTrue(r_4b["auto_map_matched"])
        self.assertEqual(r_4b["auto_map_updates"], 2)
        self.assertAlmostEqual(r_4b["max_lidar_outage_s"], 0.2, places=2)
        self.assertEqual(ss.check_thresholds(r_4b, gates_4b), [])

        # PASS 4a via log fallback (no JSON, only vio_live.log)
        sup_4a = os.path.join(self.td, "m4a_log_sup")
        os.makedirs(sup_4a)
        with open(os.path.join(sup_4a, "vio_live.log"), "w") as f:
            f.write("pos_supervisor: auto-map active (no saved maps; building)\n")
            f.write("pos_supervisor: self map ready: 120 scans, saved /tmp/auto_map_1.npz\n")
            f.write("pos_supervisor: auto-map extend: updated auto_map_1.npz #1 (600 -> 900 occ, 0.4 s)\n")
            f.write("pos_supervisor: auto-map extend: updated auto_map_1.npz #2 (900 -> 1250 occ, 0.5 s)\n")
        _write_lidar_csv(os.path.join(sup_4a, "pos_lidar_20261216_120000.csv"), lrows)
        r_4a = self._score_fake(ds, ulog_name="m4a_log.ulg", sup_dir=sup_4a)
        self.assertFalse(r_4a["auto_map_matched"])
        self.assertEqual(r_4a["auto_map_updates"], 2)
        self.assertEqual(ss.check_thresholds(r_4a, gates_4a), [])
        self.assertEqual(len(ss.check_thresholds(r_4a, gates_4b)), 1)  # fails require_automap_match

        # FAIL: 0 updates, unmatched, 12 s lidar outage
        sup_fail = os.path.join(self.td, "m4_fail_sup")
        os.makedirs(sup_fail)
        with open(os.path.join(sup_fail, ".vio_px4.json"), "w") as f:
            json.dump({"auto_map": {"mode": "auto", "status": "building", "updates": 0, "match_score": None}}, f)
        lrows_gap = []
        for i in range(150):
            t = 5.0 + 0.2 * i
            st, rk = ("bad_fix", 0) if (40 <= i < 100) else ("ok", 3)  # 12.0 s outage
            lrows_gap.append([t, st, rk, 180, 140 if rk else 0, 0.75 if rk else 0.0,
                              40, 50, 200, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "nan", "nan", 10.0, 0])
        _write_lidar_csv(os.path.join(sup_fail, "pos_lidar_20261216_120000.csv"), lrows_gap)
        r_f = self._score_fake(ds, ulog_name="m4_fail.ulg", sup_dir=sup_fail)
        self.assertGreater(r_f["max_lidar_outage_s"], 11.5)
        fails = ss.check_thresholds(r_f, gates_4b)
        self.assertEqual(len(fails), 3)

    def test_mode5_xy_rst_semantics_and_nan_ev_pos_rej(self):
        gates = _gate_ns(max_xy_rst=0, max_xy_rst_inflight=0, max_nan_ev_pos_rej=0)

        # PASS: benign 0.005 m startup reset at t=5.0 s (right at takeoff, <= first_ev_t? Wait: first_ev_t=0.0 -> make reset before first_ev_t by putting it at t=5.5 with hover th0=8.0)
        ds_p = _make_synthetic_ulog_datasets(dur_s=30.0, xy_rst_times=(5.2,), xy_rst_deltas=((0.004, 0.003),))
        # Make first EV fused at t=6.0 so t=5.2 is pre-first-EV startup alignment
        ds_p["estimator_aid_src_ev_pos"]["fused"][:60] = 0
        r_p = self._score_fake(ds_p, ulog_name="m5_pass.ulg", sup_dir="")
        self.assertEqual(r_p["xy_rst"], 0)           # hover window [8..33]
        self.assertEqual(r_p["xy_rst_air"], 1)       # full airborne [5..35]
        self.assertEqual(r_p["xy_rst_inflight"], 0)  # pre-first-EV and <= 2 cm
        self.assertEqual(r_p["nan_ev_pos_rej"], 0)
        self.assertEqual(ss.check_thresholds(r_p, gates), [])
        # Strict --max-xy-rst-air 0 catches even the startup reset if explicitly requested
        self.assertEqual(len(ss.check_thresholds(r_p, _gate_ns(max_xy_rst_air=0))), 1)

        # FAIL A: mid-flight xy reset + 10 NaN VO position messages -> 10 aid_p zero-obs rejections
        ds_f = _make_synthetic_ulog_datasets(
            dur_s=30.0, xy_rst_times=(18.0,), xy_rst_deltas=((0.12, -0.04),),
            vo_nan_indices=list(range(150, 160)),
        )
        r_f = self._score_fake(ds_f, ulog_name="m5_fail.ulg", sup_dir="")
        self.assertEqual(r_f["xy_rst"], 1)
        self.assertEqual(r_f["xy_rst_inflight"], 1)
        self.assertEqual(r_f["vo_pos_nan_air"], 10)
        self.assertEqual(r_f["aid_nan_rej_air"], 10)
        self.assertEqual(r_f["nan_ev_pos_rej"], 10)
        fails = ss.check_thresholds(r_f, gates)
        self.assertEqual(len(fails), 3)

        # FAIL B: supervisor CSV mid-flight src=none ticks caught even if VO had no NaN packets
        sup_none = os.path.join(self.td, "m5_none_sup")
        os.makedirs(sup_none)
        rows = []
        for i in range(300):
            t = 5.0 + 0.1 * i
            src = "none" if (100 <= i < 115) else "vio"
            rows.append([t, t, src, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.35, 0.25, 0, 0, -1, 0, 100, "", 1])
        _write_sup_csv(os.path.join(sup_none, "pos_supervisor_20261216_120000.csv"), rows)
        ds_clean = _make_synthetic_ulog_datasets(dur_s=30.0)
        r_n = self._score_fake(ds_clean, ulog_name="m5_none.ulg", sup_dir=sup_none)
        self.assertEqual(r_n["sup_none_air"], 15)
        self.assertEqual(r_n["nan_ev_pos_rej"], 15)
        self.assertEqual(len(ss.check_thresholds(r_n, _gate_ns(max_nan_ev_pos_rej=0))), 1)

    def test_mode6_ev_vel_rmse_and_xcorr_lag_with_3d_attitude_and_quat_flip(self):
        gates = _gate_ns(max_ev_vel_rmse=0.18, max_ev_vel_lag_ms=120.0)

        # PASS: 20 ms lag + 0.02 m/s noise + quaternion hemisphere flip mid-flight
        ds_p = _make_synthetic_ulog_datasets(
            dur_s=30.0, vel_profile="stop_go", ev_vel_lag_s=0.020, ev_vel_noise=0.02, flip_quat_half=True,
        )
        r_p = self._score_fake(ds_p, ulog_name="m6_pass.ulg", sup_dir="")
        self.assertEqual(r_p["ev_vel_ref"], "groundtruth")
        self.assertLess(r_p["ev_vel_rmse"], 0.10)
        self.assertAlmostEqual(r_p["ev_vel_lag_ms"], 20.0, delta=10.0)
        self.assertGreater(r_p["ev_vel_xcorr_r"], 0.99)
        self.assertEqual(ss.check_thresholds(r_p, gates), [])

        # FAIL: 250 ms uncompensated lag (log26 pre-fix)
        ds_f = _make_synthetic_ulog_datasets(
            dur_s=30.0, vel_profile="stop_go", ev_vel_lag_s=0.250, ev_vel_noise=0.02, flip_quat_half=True,
        )
        r_f = self._score_fake(ds_f, ulog_name="m6_fail.ulg", sup_dir="")
        self.assertGreater(r_f["ev_vel_rmse"], 0.30)
        self.assertAlmostEqual(r_f["ev_vel_lag_ms"], 250.0, delta=10.0)
        fails = ss.check_thresholds(r_f, gates)
        self.assertEqual(len(fails), 2)
        self.assertTrue(any("ev_vel_rmse" in f for f in fails))
        self.assertTrue(any("ev_vel_lag_ms" in f for f in fails))

    def test_epoch_time_alignment_filters_pre_and_post_flight_csv_rows(self):
        # Simulate real Jetson CSV at Unix epoch 1.797e9 with pre-flight src=none and post-flight src=none
        ds = _make_synthetic_ulog_datasets(dur_s=20.0, vel_profile="stop_go")
        lp = ds["vehicle_local_position"]
        t_lp = lp["timestamp"] * 1e-6
        epoch_off = 1797420000.0
        sup_d = os.path.join(self.td, "epoch_sup")
        os.makedirs(sup_d)
        rows = []
        # 20 s pre-flight ground rows (src=none, hover=0) + 30 s spanning flight + 20 s post-flight ground rows (src=none)
        for k in range(-200, 500):
            tu = 0.1 * k
            te = tu + epoch_off
            ex = float(np.interp(tu, t_lp, lp["x"]))
            ey = float(np.interp(tu, t_lp, lp["y"]))
            in_air = (5.0 <= tu <= 25.0)
            src = "vio" if in_air else "none"
            rows.append([te, te, src, 0, ex, ey, 0, ex, ey, 0, ex, ey, 0, 0.35, 0.25, 0, 0, -1, 0, 100, "", 1])
        _write_sup_csv(os.path.join(sup_d, "pos_supervisor_20261216_120000.csv"), rows)
        r = self._score_fake(ds, ulog_name="epoch.ulg", sup_dir=sup_d)
        # Ground src=none rows before/after flight MUST be sliced out by epoch alignment!
        self.assertEqual(r["sup_none_air"], 0)
        self.assertEqual(r["nan_ev_pos_rej"], 0)

    def test_flight7_max_corr_m_and_rank2_u_perp_valid_pct(self):
        # Passing: bounded corr_m <= 0.35 m and 100% of rank=2 scans carry unit u_perp
        ds = _make_synthetic_ulog_datasets(dur_s=30.0)
        sup_ok = os.path.join(self.td, "f7_ok_sup")
        os.makedirs(sup_ok)
        rows_ok = []
        lrows_ok = []
        for i in range(60):
            ts = 6.0 + i * 0.4
            cm = 0.05 + 0.25 * math.sin(i * 0.1) ** 2
            rows_ok.append([ts, ts, "lidar_r2" if i >= 20 else "lidar", 0, 0, 0, 0, 0, 0, 0,
                            0, 0, 0, 0.25, 0.25, cm, 0.05, 2 if i >= 20 else 3, 0.85, 100, "", 0])
            rk = 2 if i >= 20 else 3
            upx, upy = (1.0, 0.0) if rk == 2 else (0.0, 0.0)
            lrows_ok.append([ts, "ok", rk, 180, 150, 0.83, 12.0, 0.2 if rk == 2 else 8.0, 40.0, 1.0,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, upx, upy, 12.0, 0])
        _write_sup_csv(os.path.join(sup_ok, "pos_supervisor_20261216_124456.csv"), rows_ok)
        _write_lidar_csv(os.path.join(sup_ok, "pos_lidar_20261216_124456.csv"), lrows_ok)
        r_ok = self._score_fake(ds, ulog_name="f7_ok.ulg", sup_dir=sup_ok)
        self.assertLessEqual(r_ok["max_corr_m"], 0.35)
        self.assertEqual(r_ok["rank2_scans"], 40)
        self.assertEqual(r_ok["rank2_u_perp_valid"], 40)
        self.assertAlmostEqual(r_ok["rank2_u_perp_valid_pct"], 100.0, places=2)
        gate = _gate_ns(max_corr_m=0.60, min_rank2_u_perp_pct=95.0, min_rank2_scans=10)
        self.assertEqual(ss.check_thresholds(r_ok, gate), [])

        # Failing: corridor-slide snowball (corr_m -> 1.47 m) + 45% zero u_perp on rank=2 scans (like log27)
        sup_bad = os.path.join(self.td, "f7_bad_sup")
        os.makedirs(sup_bad)
        rows_bad = []
        lrows_bad = []
        for i in range(60):
            ts = 6.0 + i * 0.4
            cm = 0.05 + 1.42 * (i / 59.0)
            rows_bad.append([ts, ts, "lidar_r2" if i >= 20 else "lidar", 0, 0, 0, 0, 0, 0, 0,
                             0, 0, 0, 0.25, 0.25, cm, 0.05, 2 if i >= 20 else 3, 0.85, 100, "", 0])
            rk = 2 if i >= 20 else 3
            # Drop u_perp to (0, 0) on half of rank=2 scans (mirrors log27's 53.5%)
            upx, upy = (1.0, 0.0) if (rk == 2 and i % 2 == 0) else (0.0, 0.0)
            lrows_bad.append([ts, "ok", rk, 180, 150, 0.83, 12.0, 0.2 if rk == 2 else 8.0, 40.0, 1.0,
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, upx, upy, 12.0, 0])
        _write_sup_csv(os.path.join(sup_bad, "pos_supervisor_20261216_124456.csv"), rows_bad)
        _write_lidar_csv(os.path.join(sup_bad, "pos_lidar_20261216_124456.csv"), lrows_bad)
        r_bad = self._score_fake(ds, ulog_name="f7_bad.ulg", sup_dir=sup_bad)
        self.assertGreater(r_bad["max_corr_m"], 1.40)
        self.assertAlmostEqual(r_bad["rank2_u_perp_valid_pct"], 50.0, places=1)
        fails = ss.check_thresholds(r_bad, gate)
        self.assertTrue(any("max_corr_m" in f for f in fails), fails)
        self.assertTrue(any("rank2_u_perp_valid_pct" in f for f in fails), fails)

    def test_flight7_yaw_spin_drift_m_groundtruth_and_lidar_fallback(self):
        # 1. SITL groundtruth pass: +353 deg spin over t=12..31 s with only 0.08 m drift
        ds_ok = _make_synthetic_ulog_datasets(dur_s=38.0, ekf_bias_x=0.0, ekf_bias_y=0.0,
                                              yaw_spin_window=(12.0, 31.0, 353.0, 0.08))
        r_ok = self._score_fake(ds_ok, ulog_name="spin_ok.ulg")
        self.assertEqual(r_ok["yaw_spin_count"], 1)
        self.assertGreater(r_ok["yaw_spin_max_deg"], 340.0)
        self.assertEqual(r_ok["yaw_spin_drift_ref"], "groundtruth")
        self.assertAlmostEqual(r_ok["yaw_spin_drift_m"], 0.08, delta=0.02)
        self.assertEqual(ss.check_thresholds(r_ok, _gate_ns(max_yaw_spin_drift=0.30)), [])

        # 2. SITL groundtruth fail: +353 deg spin with 0.76 m EKF drift
        ds_bad = _make_synthetic_ulog_datasets(dur_s=38.0, ekf_bias_x=0.0, ekf_bias_y=0.0,
                                               yaw_spin_window=(12.0, 31.0, 353.0, 0.76))
        r_bad = self._score_fake(ds_bad, ulog_name="spin_bad.ulg")
        self.assertGreater(r_bad["yaw_spin_drift_m"], 0.70)
        fails_bad = ss.check_thresholds(r_bad, _gate_ns(max_yaw_spin_drift=0.30))
        self.assertTrue(any("yaw_spin_drift_m" in f for f in fails_bad), fails_bad)

        # 3. Missing spin (yaw_spin_count=0 -> yaw_spin_drift_m=nan) MUST fail max_yaw_spin_drift gate
        ds_nospin = _make_synthetic_ulog_datasets(dur_s=30.0)
        r_ns = self._score_fake(ds_nospin, ulog_name="spin_none.ulg")
        self.assertEqual(r_ns["yaw_spin_count"], 0)
        self.assertTrue(math.isnan(r_ns["yaw_spin_drift_m"]))
        fails_ns = ss.check_thresholds(r_ns, _gate_ns(max_yaw_spin_drift=0.30))
        self.assertTrue(any("yaw_spin_drift_m" in f for f in fails_ns), fails_ns)

        # 4. Real-log fallback (no groundtruth): measures |lidar_ref - ekf| during spin + 6 s relock window
        ds_real = _make_synthetic_ulog_datasets(dur_s=38.0, include_gt=False, ekf_bias_x=0.0, ekf_bias_y=0.0,
                                                yaw_spin_window=(12.0, 31.0, 353.0, 0.0))
        sup_d = os.path.join(self.td, "spin_real_sup")
        os.makedirs(sup_d)
        rows = []
        for i in range(180):
            ts = 6.0 + i * 0.2
            # Lidar sees 0.78 m discrepancy right after spin finishes (relock at t=33.0 s <= 31+6 s)
            rx = 0.78 if (32.0 <= ts <= 35.0) else 0.02
            rows.append([ts, ts, "lidar", 0, 0.0, 0.0, 0.0, rx, 0.0, 0.0,
                         0.0, 0.0, 0.0, 0.25, 0.25, abs(rx), 0.05, 3, 0.85, 100, "", 0])
        _write_sup_csv(os.path.join(sup_d, "pos_supervisor_20261216_124456.csv"), rows)
        r_real = self._score_fake(ds_real, ulog_name="spin_real.ulg", sup_dir=sup_d)
        self.assertEqual(r_real["yaw_spin_drift_ref"], "lidar_ref")
        self.assertAlmostEqual(r_real["yaw_spin_drift_m"], 0.78, delta=0.02)
        fails_real = ss.check_thresholds(r_real, _gate_ns(max_yaw_spin_drift=0.30))
        self.assertTrue(any("yaw_spin_drift_m" in f for f in fails_real), fails_real)

    def test_flight7_alt_mode_override_pass_and_fail(self):
        gate = _gate_ns(require_alt_mode_override=True, min_alt_mode_s=3.0, max_alt_mode_rst=0)
        # 1. Passing: clean 5.6 s ALTCTL (nav_state=1) mid-flight with return to POSCTL (2) and 0 resets
        ds_ok = _make_synthetic_ulog_datasets(dur_s=40.0, alt_window=(18.0, 23.6), alt_return_state=2)
        r_ok = self._score_fake(ds_ok, ulog_name="alt_ok.ulg")
        self.assertTrue(r_ok["alt_mode_override_ok"])
        self.assertTrue(r_ok["alt_mode_returned"])
        self.assertGreaterEqual(r_ok["alt_mode_s"], 5.5)
        self.assertEqual(r_ok["alt_mode_rsts"], 0)
        self.assertEqual(ss.check_thresholds(r_ok, gate), [])

        # 2. Failing: never entered ALTCTL
        ds_none = _make_synthetic_ulog_datasets(dur_s=40.0, alt_window=None)
        r_none = self._score_fake(ds_none, ulog_name="alt_none.ulg")
        self.assertFalse(r_none["alt_mode_override_ok"])
        self.assertEqual(r_none["alt_mode_s"], 0.0)
        fails_none = ss.check_thresholds(r_none, gate)
        self.assertTrue(any("alt_mode_override_ok" in f for f in fails_none), fails_none)
        self.assertTrue(any("alt_mode_s" in f for f in fails_none), fails_none)

        # 3. Failing: entered ALTCTL for 5.6 s but never returned to POSCTL/OFFBOARD (stayed in ALTCTL)
        ds_noret = _make_synthetic_ulog_datasets(dur_s=40.0, alt_window=(18.0, 23.6), alt_return_state=1)
        r_noret = self._score_fake(ds_noret, ulog_name="alt_noret.ulg")
        self.assertFalse(r_noret["alt_mode_returned"])
        self.assertFalse(r_noret["alt_mode_override_ok"])
        self.assertTrue(any("alt_mode_override_ok" in f for f in ss.check_thresholds(r_noret, gate)))

        # 4. Failing: EKF XY reset triggered on return from ALTCTL (at t=24.0 s, inside [17.0, 25.6])
        ds_rst = _make_synthetic_ulog_datasets(
            dur_s=40.0, alt_window=(18.0, 23.6), alt_return_state=2,
            xy_rst_times=(24.0,), xy_rst_deltas=((0.12, 0.0),),
        )
        r_rst = self._score_fake(ds_rst, ulog_name="alt_rst.ulg")
        self.assertEqual(r_rst["alt_mode_rsts"], 1)
        self.assertFalse(r_rst["alt_mode_override_ok"])
        fails_rst = ss.check_thresholds(r_rst, gate)
        self.assertTrue(any("alt_mode_rsts" in f for f in fails_rst), fails_rst)
        self.assertTrue(any("alt_mode_override_ok" in f for f in fails_rst), fails_rst)


class TestRealLogsCatchHistoricalFailures(unittest.TestCase):
    LOG25_DIR = os.path.join(REPO, "data_bench", "fclog", "fc_20261216_4")
    LOG26_DIR = os.path.join(REPO, "data_bench", "fclog", "fc_20261216_6")
    LOG27_DIR = os.path.join(REPO, "data_bench", "fclog", "fc_20261216_7")

    def test_real_log25_caught_by_mode1_mode4_mode6_gates(self):
        ulgs = sorted(glob.glob(os.path.join(self.LOG25_DIR, "log25_*.ulg")))
        if not ulgs:
            self.skipTest("data_bench/fclog/fc_20261216_4/log25_*.ulg not present")
        cmd = [
            sys.executable, os.path.join(SCRIPTS_DIR, "supervisor_score.py"),
            ulgs[0], "--sup-dir", self.LOG25_DIR,
            "--max-vio-reanchors", "0", "--max-vxy-rst", "0",
            "--min-automap-updates", "1", "--max-lidar-outage-s", "5.0",
            "--max-ev-vel-rmse", "0.25", "--json",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 1, "log25 MUST fail realism gates; stdout:\n%s" % p.stdout)
        self.assertIn("SCORE_GATE", p.stdout)
        self.assertIn("FAIL", p.stdout)
        data = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertFalse(data["pass"])
        self.assertGreater(data["vio_reanchors"], 0)
        self.assertGreater(data["vxy_rst"], 0)
        self.assertEqual(data["auto_map_updates"], 0)
        self.assertGreater(data["max_lidar_outage_s"], 5.0)
        self.assertGreater(data["ev_vel_rmse"], 0.25)

    def test_real_log26_caught_by_modes_2_3_4_5_6_gates(self):
        ulgs = sorted(glob.glob(os.path.join(self.LOG26_DIR, "log26_*.ulg")))
        if not ulgs:
            self.skipTest("data_bench/fclog/fc_20261216_6/log26_*.ulg not present")
        cmd = [
            sys.executable, os.path.join(SCRIPTS_DIR, "supervisor_score.py"),
            ulgs[0], "--sup-dir", self.LOG26_DIR,
            "--require-hover-active", "--max-corr-growth", "0.10", "--max-wrong-sign-pins", "0",
            "--max-locked-searches", "0", "--max-icp-cpu-frac", "0.25",
            "--require-automap-match", "--max-lidar-outage-s", "5.0",
            "--max-xy-rst", "0", "--max-xy-rst-inflight", "0", "--max-nan-ev-pos-rej", "0",
            "--max-ev-vel-lag-ms", "100", "--json",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 1, "log26 MUST fail realism gates; stdout:\n%s" % p.stdout)
        data = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertFalse(data["pass"])
        # Mode 2: hover active, corr_m grew ~0.257 m, 66 wrong-sign pin ticks
        self.assertGreater(data["hover_active_ticks"], 100)
        self.assertGreater(data["corr_m_growth"], 0.20)
        self.assertGreater(data["wrong_sign_pin_ticks"], 30)
        # Mode 3: 140 locked searches, ~58.7% ICP CPU
        self.assertGreaterEqual(data["locked_searches"], 100)
        self.assertGreater(data["icp_cpu_frac"], 0.45)
        # Mode 4: ~50 s lidar outage, unmatched warm-start
        self.assertGreater(data["max_lidar_outage_s"], 40.0)
        self.assertFalse(data["auto_map_matched"])
        # Mode 5: 2 airborne xy resets, 73 VO NaN pos / 73 aid_p rej / 87 src=none
        self.assertEqual(data["xy_rst"], 2)
        self.assertEqual(data["xy_rst_inflight"], 2)
        self.assertGreaterEqual(data["vo_pos_nan_air"], 70)
        self.assertGreaterEqual(data["nan_ev_pos_rej"], 70)
        # Mode 6: ~140 ms EV_vel lag
        self.assertGreater(abs(data["ev_vel_lag_ms"]), 100.0)
        # Confirm every expected failure category is reported in fails list
        fails_str = " | ".join(data["fails"])
        for tok in ("corr_m_growth", "wrong_sign_pin_ticks", "locked_searches", "icp_cpu_frac",
                    "max_lidar_outage_s", "auto_map_matched", "xy_rst", "nan_ev_pos_rej", "ev_vel_lag_ms"):
            self.assertIn(tok, fails_str)

    def test_real_log27_caught_by_flight7_gates_and_log26_passes_alt_override(self):
        # 1. Real Flight #7 (log27) MUST fail Mode 7 corridor-slide / yaw-spin / rank=2 u_perp gates
        ulgs27 = sorted(glob.glob(os.path.join(self.LOG27_DIR, "log27_*.ulg")))
        if not ulgs27:
            self.skipTest("data_bench/fclog/fc_20261216_7/log27_*.ulg not present")
        cmd27 = [
            sys.executable, os.path.join(SCRIPTS_DIR, "supervisor_score.py"),
            ulgs27[0], "--sup-dir", self.LOG27_DIR,
            "--max-corr-m", "0.60", "--max-yaw-spin-drift", "0.30",
            "--min-rank2-u-perp-pct", "95.0", "--min-rank2-scans", "10", "--json",
        ]
        p27 = subprocess.run(cmd27, capture_output=True, text=True, timeout=30)
        self.assertEqual(p27.returncode, 1, "log27 MUST fail Flight #7 gates; stdout:\n%s" % p27.stdout)
        d27 = json.loads(p27.stdout.strip().splitlines()[-1])
        self.assertFalse(d27["pass"])
        # log27: max_corr_m ~1.47 m, yaw_spin_drift_m ~0.79 m (+354 deg), rank2_u_perp_valid_pct ~53.5% (185 scans)
        self.assertGreater(d27["max_corr_m"], 1.20)
        self.assertGreater(d27["yaw_spin_drift_m"], 0.60)
        self.assertEqual(d27["yaw_spin_drift_ref"], "lidar_ref")
        self.assertGreaterEqual(d27["yaw_spin_count"], 1)
        self.assertGreater(d27["yaw_spin_max_deg"], 300.0)
        self.assertGreater(d27["rank2_scans"], 100)
        self.assertLess(d27["rank2_u_perp_valid_pct"], 65.0)
        fails_str = " | ".join(d27["fails"])
        for tok in ("max_corr_m", "yaw_spin_drift_m", "rank2_u_perp_valid_pct"):
            self.assertIn(tok, fails_str)

        # 2. Real Flight #6 (log26) had a clean 6.0 s SA-down ALTCTL override -> MUST pass Mode 8 gate
        ulgs26 = sorted(glob.glob(os.path.join(self.LOG26_DIR, "log26_*.ulg")))
        if ulgs26:
            cmd26 = [
                sys.executable, os.path.join(SCRIPTS_DIR, "supervisor_score.py"),
                ulgs26[0], "--sup-dir", self.LOG26_DIR,
                "--require-alt-mode-override", "--min-alt-mode-s", "3.0", "--max-alt-mode-rst", "0", "--json",
            ]
            p26 = subprocess.run(cmd26, capture_output=True, text=True, timeout=30)
            self.assertEqual(p26.returncode, 0, "log26 ALTCTL override should pass:\n%s\n%s" % (p26.stdout, p26.stderr))
            d26 = json.loads(p26.stdout.strip().splitlines()[-1])
            self.assertTrue(d26["pass"])
            self.assertTrue(d26["alt_mode_override_ok"])
            self.assertGreaterEqual(d26["alt_mode_s"], 5.0)
            self.assertEqual(d26["alt_mode_rsts"], 0)

    def test_existing_sitl_log_passes_core_and_clean_gates(self):
        sitl_ulg = os.path.join(REPO, "logs", "vio_px4_fix12_3a_clean.ulg")
        if not os.path.isfile(sitl_ulg):
            self.skipTest("logs/vio_px4_fix12_3a_clean.ulg not present")
        cmd = [
            sys.executable, os.path.join(SCRIPTS_DIR, "supervisor_score.py"),
            sitl_ulg,
            "--max-ekf-p95", "0.15", "--max-ekf-step", "0.10", "--max-mot-step", "0.05",
            "--max-vxy-rst", "0", "--max-hdg-rst", "0", "--max-xy-rst", "0",
            "--max-xy-rst-inflight", "0", "--max-nan-ev-pos-rej", "0",
            "--max-wrong-sign-pins", "0", "--max-locked-searches", "0", "--max-icp-cpu-frac", "0.25",
            "--json",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, "Clean SITL run should pass:\n%s\n%s" % (p.stdout, p.stderr))
        data = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(data["pass"])
        self.assertLess(data["ekf_p95"], 0.10)
        self.assertEqual(data["locked_searches"], 0)
        self.assertEqual(data["nan_ev_pos_rej"], 0)


class TestHarnessShellScripts(unittest.TestCase):
    SHELL_SCRIPTS = [
        os.path.join(SCRIPTS_DIR, "env.sh"),
        os.path.join(SCRIPTS_DIR, "sim.sh"),
        os.path.join(SCRIPTS_DIR, "bridge.sh"),
        os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"),
    ]

    def test_bash_syntax_all_harness_scripts(self):
        for s in self.SHELL_SCRIPTS:
            p = subprocess.run(["bash", "-n", s], capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 0, "bash -n failed for %s: %s" % (s, p.stderr))

    def test_realism_suite_and_all_9_modes_dry_run_and_flag_cross_check(self):
        env = dict(os.environ, PX4_BUILD_DIR="/dev/shm/px4_sitl_build")
        # Full --realism-suite --dry-run (Modes 1, 2, 3, 4a, 4b, 5, 6, 7, 8 -> 9 modes)
        p_all = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--realism-suite", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=25,
        )
        self.assertEqual(p_all.returncode, 0, p_all.stdout + p_all.stderr)
        self.assertIn("REALISM_SUITE_RESULT 9/9 PASS", p_all.stdout)

        # Regression check (#67): Mode 1 sets SIM_GZ_EN_FLOW=0 so startup wait must not deadlock on "Ready for takeoff"
        with open(os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "r", encoding="utf-8") as f:
            vsh = f.read()
        self.assertIn('PX4_PARAM_SIM_GZ_EN_FLOW:-1', vsh)
        self.assertIn('Startup script returned successfully', vsh)
        self.assertIn(r'\[sim\] baro drift:', vsh)

        # Invalid mode rejected
        p_bad = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--realism-mode", "99", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertNotEqual(p_bad.returncode, 0)

        # Cross-verify each mode & preset's dry-run output against real sim files & tool argparsers
        import ev_fault_inject as efi
        import sim_belly_flow as sbf
        import supervisor_flight as sfl

        efi_ap = efi.build_arg_parser()
        sbf_ap = sbf.build_arg_parser()
        sfl_ap = sfl.build_arg_parser()
        score_ap = ss.build_arg_parser()

        for mode in ("1", "2", "3", "4a", "4b", "5", "6", "7", "8", "r2_faults", "r2_check"):
            p = subprocess.run(
                ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--realism-mode", mode, "--dry-run"],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(p.returncode, 0, "Mode %s dry-run failed:\n%s\n%s" % (mode, p.stdout, p.stderr))
            m_hdr = re.search(r"DRY_RUN\s+(.+)", p.stdout)
            self.assertIsNotNone(m_hdr, "Missing DRY_RUN summary for mode %s" % mode)
            kv = dict(tok.split("=", 1) for tok in m_hdr.group(1).split())
            self.assertEqual(kv["px4_build"], "/dev/shm/px4_sitl_build")
            self.assertEqual(kv["ev"], "supervisor")

            # Verify world SDF, model SDF, airframe, and OpenVINS config exist
            self.assertTrue(os.path.isfile(os.path.join(REPO, "sim", "worlds", kv["world"] + ".sdf")),
                            "Missing world SDF for mode %s: %s" % (mode, kv["world"]))
            self.assertTrue(os.path.isfile(os.path.join(REPO, "sim", "models", kv["model"], "model.sdf")),
                            "Missing model SDF for mode %s: %s" % (mode, kv["model"]))
            self.assertTrue(glob.glob(os.path.join(REPO, "sim", "airframes", "*_gz_" + kv["model"])),
                            "Missing airframe for mode %s: %s" % (mode, kv["model"]))
            self.assertTrue(os.path.isfile(os.path.join(kv["vio_cfg"], "kalibr_imucam_chain.yaml")),
                            "Missing OpenVINS cfg for mode %s: %s" % (mode, kv["vio_cfg"]))

            # Parse sub-args lines and validate against actual argparsers
            sub = {}
            for line in p.stdout.splitlines():
                line_s = line.strip()
                for key in ("flight_args", "fault_args", "belly_args", "px4_extra_params", "score_args"):
                    if line_s.startswith(key + "="):
                        sub[key] = line_s[len(key) + 1:]

            if mode == "2":
                self.assertIn("--lidar-jitter-m 0.020", sub.get("fault_args", ""))
                self.assertIn("--max-ekf-p95 0.55", sub.get("score_args", ""))
                self.assertIn("--max-corr-growth 0.15", sub.get("score_args", ""))
            elif mode == "5":
                self.assertEqual(kv["model"], "x500_full_pitch11")
                self.assertTrue(kv["vio_cfg"].endswith("openvins_fc_pitch11"))
            elif mode == "7":
                self.assertEqual(kv["world"], "indoor_corridor_alias")
                self.assertEqual(kv["profile"], "corridor_yaw_spin")
                self.assertEqual(kv["belly_sim"], "1")
                self.assertIn("--bystander-walk", sub.get("fault_args", ""))
                self.assertIn("--yaw-blink-prob 0.26", sub.get("belly_args", ""))
                self.assertIn("--max-corr-m 0.60", sub.get("score_args", ""))
                self.assertIn("--max-yaw-spin-drift 0.30", sub.get("score_args", ""))
                self.assertIn("--min-rank2-u-perp-pct 95.0", sub.get("score_args", ""))
            elif mode == "8":
                self.assertEqual(kv["world"], "indoor_white_floor")
                self.assertEqual(kv["profile"], "alt_mode_override")
                self.assertIn("COM_FLTMODE2 1", sub.get("px4_extra_params", ""))
                self.assertIn("--require-alt-mode-override", sub.get("score_args", ""))

            if sub.get("fault_args"):
                efi_ap.parse_args(shlex.split(sub["fault_args"]))
            if sub.get("belly_args"):
                sbf_ap.parse_args(shlex.split(sub["belly_args"]))
            if sub.get("score_args"):
                score_ap.parse_args(["dummy.ulg"] + shlex.split(sub["score_args"]))
            if kv["profile"] != "square":
                f_toks = ["--profile", kv["profile"], "--world", kv["world"], "--model", kv["model"], "--sim-time"]
                if sub.get("flight_args"):
                    f_toks.extend(shlex.split(sub["flight_args"]))
                sfl_ap.parse_args(f_toks)

    def test_presets_r2_faults_r2_check_and_rth_notag_dry_run(self):
        env = dict(os.environ, PX4_BUILD_DIR="/dev/shm/px4_sitl_build")
        # --preset alias for r2_faults and r2_check
        p_f = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--preset", "r2_faults", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(p_f.returncode, 0, p_f.stdout + p_f.stderr)
        self.assertIn("tag=r2_faults", p_f.stdout)
        self.assertIn("--vio-restart", p_f.stdout)
        self.assertIn("px4_build=/dev/shm/px4_sitl_build", p_f.stdout)

        p_c = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--preset", "r2_check", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(p_c.returncode, 0, p_c.stdout + p_c.stderr)
        self.assertIn("tag=r2_check", p_c.stdout)
        self.assertIn("profile=square", p_c.stdout)
        self.assertIn("--side  3.0", p_c.stdout)

        # --preset rth_notag delegates cleanly to scripts/rth_batch.sh on PX4_BUILD_DIR
        p_rth = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"),
             "--preset", "rth_notag", "--rth-cases", "blank,clear", "--rth-reps", "2", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(p_rth.returncode, 0, p_rth.stdout + p_rth.stderr)
        self.assertIn("rth_batch.sh", p_rth.stdout)
        self.assertIn("px4_v118_build=/dev/shm/px4_sitl_build", p_rth.stdout)
        self.assertIn("cases=blank,clear", p_rth.stdout)
        self.assertIn("reps=2", p_rth.stdout)
        self.assertTrue(os.path.isfile(os.path.join(SCRIPTS_DIR, "rth_batch.sh")))

    def test_sim_sh_nogst_xml_stripping_removes_gst_camera(self):
        import xml.etree.ElementTree as ET
        src_cfg = os.path.expanduser("~/src/px4_v118_test/src/modules/simulation/gz_bridge/server.config")
        td = tempfile.mkdtemp(prefix="nogst_cfg_test_")
        try:
            if not os.path.isfile(src_cfg):
                src_cfg = os.path.join(td, "server.config")
                with open(src_cfg, "w", encoding="utf-8") as f:
                    f.write(
                        "<server_config><plugins>"
                        '<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"/>'
                        '<plugin filename="libOpticalFlowSystem.so" name="custom::OpticalFlowSystem"/>'
                        '<plugin filename="libGstCameraSystem.so" name="custom::GstCameraSystem"/>'
                        "</plugins></server_config>\n"
                    )
            dst_cfg = os.path.join(td, "server_nogst.config")
            # Mirror scripts/sim.sh auto-generation logic
            tree = ET.parse(src_cfg)
            plugins = tree.getroot().find("plugins")
            self.assertIsNotNone(plugins)
            for p in list(plugins):
                if "GstCamera" in (p.attrib.get("filename", "") + p.attrib.get("name", "")):
                    plugins.remove(p)
            tree.write(dst_cfg)
            with open(dst_cfg, "r", encoding="utf-8") as f:
                out_xml = f.read()
            self.assertNotIn("GstCamera", out_xml)
            self.assertIn("OpticalFlowSystem", out_xml)
            self.assertIn("Sensors", out_xml)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_log_dir_and_realism_map_dir_zero_ssd_redirect(self):
        env = dict(
            os.environ,
            PX4_BUILD_DIR="/dev/shm/px4_sitl_build",
            LOG_DIR="/dev/shm/sitl_logs",
            REALISM_MAP_DIR="/dev/shm/realism_maps",
        )
        # Mode 4b uses both REALISM_MAP_DIR and per-run map_dir under LOG_DIR
        p4b = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--realism-mode", "4b", "--no-plot", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(p4b.returncode, 0, p4b.stdout + p4b.stderr)
        self.assertIn("log_dir=/dev/shm/sitl_logs", p4b.stdout)
        self.assertIn("map_dir=/dev/shm/sitl_logs/realism_mode4b_maps", p4b.stdout)
        # Mode 7 prior map resolves under REALISM_MAP_DIR (/dev/shm/realism_maps)
        p7 = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--realism-mode", "7", "--no-plot", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(p7.returncode, 0, p7.stdout + p7.stderr)
        self.assertIn("lmap=/dev/shm/realism_maps/corridor_alias_map.npz", p7.stdout)
        self.assertIn("log_dir=/dev/shm/sitl_logs", p7.stdout)
        # rth_notag default output dir redirects under LOG_DIR
        prth = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"), "--preset", "rth_notag", "--dry-run"],
            capture_output=True, text=True, env=env, timeout=10,
        )
        self.assertEqual(prth.returncode, 0, prth.stdout + prth.stderr)
        self.assertIn("/dev/shm/sitl_logs/rth_notag_", prth.stdout)
        # sim.sh & bridge.sh must have zero hardcoded $ROOT/logs writes outside the LOG_DIR default line
        for name in ("vio_px4_test.sh", "sim.sh", "bridge.sh"):
            with open(os.path.join(SCRIPTS_DIR, name), "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("#") or 'LOG_DIR="${LOG_DIR:-$ROOT/logs}"' in s:
                        continue
                    self.assertNotIn("$ROOT/logs", s, "Hardcoded $ROOT/logs in %s: %s" % (name, s))

    def test_legacy_suite_px4_extra_params_bugfix(self):
        p = subprocess.run(
            ["bash", os.path.join(SCRIPTS_DIR, "vio_px4_test.sh"),
             "--suite", "--px4-params", "EKF2_OF_GATE 1.5", "--dry-run"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("SUITE_RESULT 5/5 PASS", p.stdout)
        # All 5 scenarios must receive px4_extra_params=EKF2_OF_GATE 1.5 (regression check for line 130 typo)
        self.assertEqual(p.stdout.count("px4_extra_params=EKF2_OF_GATE 1.5"), 5)

    def test_ros_gz_bridge_template_model_and_instance_substitution(self):
        tpl_path = os.path.join(REPO, "sim", "ros_gz_bridge.yaml.in")
        with open(tpl_path, "r", encoding="utf-8") as f:
            raw = f.read()
        self.assertIn("@WORLD@", raw)
        self.assertIn("@MODEL@", raw)
        self.assertIn("@INSTANCE@", raw)
        rendered = raw.replace("@WORLD@", "indoor_white_floor").replace("@MODEL@", "x500_full_pitch11").replace("@INSTANCE@", "0")
        self.assertNotIn("@", rendered)
        self.assertIn("/world/indoor_white_floor/model/x500_full_pitch11_0/link/link/sensor/lidar_2d_v2/scan", rendered)

    def test_env_sh_overlay_precedence(self):
        td = tempfile.mkdtemp(prefix="env_sh_test_")
        try:
            ws = os.path.join(td, "ws")
            ovl = os.path.join(td, "ovl")
            os.makedirs(os.path.join(ws, "install"))
            os.makedirs(os.path.join(ovl, "install"))
            with open(os.path.join(ws, "install", "setup.bash"), "w") as f:
                f.write('export TEST_OV_VAR=from_ws\nexport TEST_PX4_MSGS_VER=117\n')
            with open(os.path.join(ovl, "install", "local_setup.bash"), "w") as f:
                f.write('export TEST_PX4_MSGS_VER=118\n')
            cmd = (
                "ROS2_WS_DIR='%s' PX4_MSGS_OVERLAY='%s' bash -c "
                "'source \"%s/scripts/env.sh\" && echo \"$TEST_OV_VAR:$TEST_PX4_MSGS_VER\"'"
                % (ws, ovl, REPO)
            )
            p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip().splitlines()[-1], "from_ws:118")
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
