#!/usr/bin/env python3
"""Dual-IMU health, vibration, impact, and gyro-watchdog monitor for Kakute H7 (PX4 v1.18).

On the Kakute H7 with SENS_IMU_MODE=1 and EKF2_MULTI_IMU=0/1, PX4 uses ICM-42688-P
(instance 0, ~7915 Hz raw wideband) as primary gyro and BMI088 (instance 1, ~401 Hz raw
hardware-LPF damped) as primary accelerometer. This leaves ICM-42688-P accel and BMI088
gyro idle/hot-standby. This module turns that unused half into a real-time safety monitor
using only the two 10 Hz /fmu/out/vehicle_imu_status{0,1} streams (~2.6 KB/s on TELEM2;
no 250 Hz rclpy callbacks on the Jetson Nano).

Usage (standalone ROS 2 node on Jetson or laptop):
  python3 real/jetson/imu_health.py [--state-file /dev/shm/drone_vio/.imu_health.json]
                                    [--rate 10.0] [--hf-accel] [--bench]

Why each default is what it is (verified across 26 real Kakute H7 ULogs, 2026-12-02..16;
see docs/dual-imu-health.md and docs/journal/2026-12_dual-imu-health.md):
  vib_warn_m_s2 = 3.5 (sustained 3.0 s airborne)
      Across 13 healthy flights (3,882 s airborne; log17, log13, sess229, log140..148,
      log127, log85, log94, log95), max 3 s sustained airborne ICM accel_vibration_metric
      is 2.25 m/s^2 on Dec 14-16 flights (2.63 m/s^2 during log94 landing deceleration).
      Pre-soft-mount high-vibration flight log77 sustained 4.38 m/s^2 -> caught as warn.
  vib_crit_m_s2 = 5.5 (sustained 2.0 s airborne)
      Never reached in any healthy flight (including pre-soft-mount log77 at 4.38 m/s^2);
      catches chipped/cracked prop or loose mount mid-flight -> rth_now.
  vib_rel_warn = 2.5x baseline (floor 2.5 m/s^2, 3.5 s), vib_rel_crit = 3.5x (floor 4.5 m/s^2, 2.5 s)
      Quiet airframes (log142/145 baseline 0.53-0.67 m/s^2) stay <= 2.04x in cruise;
      relative trigger catches sudden mid-flight prop damage earlier than fixed 3.5 m/s^2.
  vib_ratio_warn = 7.0 (with icm_vib >= 2.5 m/s^2, 3.0 s)
      Healthy ICM/BMI vibration ratio is 2.7-5.9 in cruise; ratio >= 7.0 flags high-frequency
      (>200 Hz) bearing/frame resonance above BMI088's internal hardware LPF.
  impact_clip_delta = 4, impact_std_m_s2 = 45.0, impact_diff_m_s2 = 12.0, impact_vib_m_s2 = 7.0
      Across all 13 healthy flights and every normal landing: 0 ICM accel clips,
      max icm_std = 32.4 m/s^2, max |mean_a_icm - mean_a_bmi| = 3.8 m/s^2, max icm_vib = 5.23 m/s^2.
      Across all 10 real crash impacts (log0, log67, log86, log79, log80, log82, log128..139):
      9/10 clip 16-237 times on ICM (0-2 on BMI), icm_std jumps to 56-85 m/s^2 within 100 ms,
      |mean_a_icm - mean_a_bmi| hits 25-43 m/s^2, and 10/10 reach icm_vib 7.08-11.78 m/s^2.
      Evaluated while armed OR within 3.0 s of last airborne sample so kill-switch drops are caught.
  gyro_diff_window_s = 2.5, gyro_warn_rads = 0.15 (1.0 s), gyro_fault_rads = 0.30 (1.0 s)
      vehicle_imu_status.mean_gyro is raw (uncalibrated), carrying ~0.013 rad/s static offset
      between ICM and BMI plus 15-25 ms BMI088 group delay. Debiasing on ground while disarmed
      and taking a 2.5 s per-axis rolling median rejects touchdown bounce spikes (log85 drops
      0.775 -> 0.063 rad/s). Worst of 13 healthy flights (3,882 s) is 0.102 rad/s (Dec 14-16 <= 0.081).
  gyro_freeze_s = 1.5
      In 26 real flights, airborne mean_gyro is never bit-identical across consecutive samples
      (max 0 consecutive repeats). Frozen gyro while other IMU varies -> immediate fault -> rth_now.

Python 3.6 compatible; stdlib + numpy only for core logic, zero pymavlink, atomic /dev/shm JSON.
"""
import argparse
from collections import deque
import json
import math
import os
import struct
import sys
import time

import numpy as np

GRAVITY_M_S2 = 9.80665
DEFAULT_STATE_FILE = "/dev/shm/drone_vio/.imu_health.json"
_HDR_LE = b"\x00\x01\x00\x00"


class ImuStatusSample(object):
    """Lightweight container for one px4_msgs/VehicleImuStatus message (Python 3.6 safe)."""

    __slots__ = (
        "timestamp_s",
        "accel_device_id",
        "gyro_device_id",
        "accel_clipping",
        "gyro_clipping",
        "accel_error_count",
        "gyro_error_count",
        "accel_rate_hz",
        "gyro_rate_hz",
        "accel_raw_rate_hz",
        "gyro_raw_rate_hz",
        "accel_vibration_metric",
        "gyro_vibration_metric",
        "delta_angle_coning_metric",
        "mean_accel",
        "mean_gyro",
        "var_accel",
        "var_gyro",
        "temperature_accel",
        "temperature_gyro",
    )

    def __init__(
        self,
        timestamp_s,
        accel_vibration_metric=0.0,
        gyro_vibration_metric=0.0,
        mean_accel=(0.0, 0.0, -GRAVITY_M_S2),
        mean_gyro=(0.0, 0.0, 0.0),
        var_accel=(0.0, 0.0, 0.0),
        var_gyro=(0.0, 0.0, 0.0),
        accel_clipping=(0, 0, 0),
        gyro_clipping=(0, 0, 0),
        accel_error_count=0,
        gyro_error_count=0,
        accel_device_id=0,
        gyro_device_id=0,
        accel_rate_hz=0.0,
        gyro_rate_hz=0.0,
        accel_raw_rate_hz=0.0,
        gyro_raw_rate_hz=0.0,
        delta_angle_coning_metric=0.0,
        temperature_accel=float("nan"),
        temperature_gyro=float("nan"),
    ):
        self.timestamp_s = float(timestamp_s)
        self.accel_device_id = int(accel_device_id)
        self.gyro_device_id = int(gyro_device_id)
        self.accel_clipping = (
            int(accel_clipping[0]),
            int(accel_clipping[1]),
            int(accel_clipping[2]),
        )
        self.gyro_clipping = (
            int(gyro_clipping[0]),
            int(gyro_clipping[1]),
            int(gyro_clipping[2]),
        )
        self.accel_error_count = int(accel_error_count)
        self.gyro_error_count = int(gyro_error_count)
        self.accel_rate_hz = float(accel_rate_hz)
        self.gyro_rate_hz = float(gyro_rate_hz)
        self.accel_raw_rate_hz = float(accel_raw_rate_hz)
        self.gyro_raw_rate_hz = float(gyro_raw_rate_hz)
        self.accel_vibration_metric = float(accel_vibration_metric)
        self.gyro_vibration_metric = float(gyro_vibration_metric)
        self.delta_angle_coning_metric = float(delta_angle_coning_metric)
        self.mean_accel = (
            float(mean_accel[0]),
            float(mean_accel[1]),
            float(mean_accel[2]),
        )
        self.mean_gyro = (
            float(mean_gyro[0]),
            float(mean_gyro[1]),
            float(mean_gyro[2]),
        )
        self.var_accel = (
            float(var_accel[0]),
            float(var_accel[1]),
            float(var_accel[2]),
        )
        self.var_gyro = (
            float(var_gyro[0]),
            float(var_gyro[1]),
            float(var_gyro[2]),
        )
        self.temperature_accel = float(temperature_accel)
        self.temperature_gyro = float(temperature_gyro)

    @property
    def accel_clip_total(self):
        return self.accel_clipping[0] + self.accel_clipping[1] + self.accel_clipping[2]

    @property
    def accel_std_m_s2(self):
        v = max(0.0, self.var_accel[0]) + max(0.0, self.var_accel[1]) + max(0.0, self.var_accel[2])
        return math.sqrt(v)

    @property
    def gyro_var_sum(self):
        return max(0.0, self.var_gyro[0]) + max(0.0, self.var_gyro[1]) + max(0.0, self.var_gyro[2])


class DualImuHealthConfig(object):
    """Calibrated thresholds for Kakute H7 dual-IMU health monitoring."""

    def __init__(self, **overrides):
        # Vibration thresholds (ICM-42688-P wideband vs BMI088 damped)
        self.vib_warn_m_s2 = 3.5
        self.vib_warn_hold_s = 3.0
        self.vib_crit_m_s2 = 5.5
        self.vib_crit_hold_s = 2.0
        self.vib_rel_warn_ratio = 2.5
        self.vib_rel_warn_floor_m_s2 = 2.5
        self.vib_rel_warn_hold_s = 3.5
        self.vib_rel_crit_ratio = 3.5
        self.vib_rel_crit_floor_m_s2 = 4.5
        self.vib_rel_crit_hold_s = 2.5
        self.vib_ratio_warn = 7.0
        self.vib_ratio_warn_min_icm = 2.5
        self.vib_ratio_warn_hold_s = 3.0
        self.vib_std_crit_m_s2 = 38.0
        self.vib_std_crit_hold_s = 2.0
        self.vib_clips_warn = 5
        self.vib_clips_crit = 25
        self.vib_recover_factor = 0.85
        self.vib_recover_hold_s = 3.0
        self.vib_baseline_start_s = 3.0
        self.vib_baseline_end_s = 18.0
        self.vib_baseline_min_samples = 5
        self.vib_min_motor_std = 1.5
        self.vib_min_motor_metric = 0.30
        self.vib_ratio_bmi_floor = 0.05

        # Fast impact / collision thresholds (ICM accel vs BMI accel)
        self.impact_clip_delta = 4
        self.impact_std_m_s2 = 45.0
        self.impact_accel_diff_m_s2 = 12.0
        self.impact_vib_m_s2 = 7.0
        self.impact_hf_excess_m_s2 = 45.0
        self.impact_mean_excess_m_s2 = 16.0
        self.impact_recently_airborne_s = 3.0
        self.touchdown_vib_jump_m_s2 = 1.0
        self.touchdown_impulse_m_s2 = 8.0
        self.touchdown_hard_m_s2 = 20.0

        # Gyro divergence / bias-drift / freeze thresholds
        self.gyro_pair_max_skew_s = 0.25
        self.gyro_window_s = 2.5
        self.gyro_bias_window_s = 5.0
        self.gyro_min_samples = 3
        self.gyro_warn_rads = 0.15
        self.gyro_warn_hold_s = 1.0
        self.gyro_fault_rads = 0.30
        self.gyro_fault_hold_s = 1.0
        self.gyro_recover_factor = 0.80
        self.gyro_recover_hold_s = 2.0
        self.gyro_freeze_s = 1.5
        self.gyro_freeze_min_samples = 3
        self.gyro_freeze_eps = 1e-7
        self.gyro_other_active_delta = 1e-4
        self.gyro_other_active_var = 1e-6
        self.gyro_err_warn = 5
        self.gyro_err_fault = 20
        self.ground_still_gyro_max = 0.15
        self.stream_stale_s = 1.0
        self.stream_init_grace_s = 2.0

        for k, v in overrides.items():
            if not hasattr(self, k):
                raise ValueError("Unknown DualImuHealthConfig key: %s" % (k,))
            setattr(self, k, v)


def _norm3(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _median_list(vals):
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


class DualImuHealthMonitor(object):
    """Pure-Python/NumPy real-time dual-IMU health monitor (zero ROS / pymavlink deps)."""

    def __init__(self, config=None):
        self.cfg = config if config is not None else DualImuHealthConfig()
        self._icm = None
        self._bmi = None
        self._first_sample_t = None
        self._ever_dual_ok = False
        self._slot_map = {0: "icm", 1: "bmi"}
        self._auto_routed = False

        # Flight state
        self._armed = False
        self._landed = True
        self._takeoff_t = None
        self._last_airborne_t = None

        # Pre-arm static calibration offsets (raw mean_gyro/mean_accel difference ICM - BMI)
        self._cal_gyro_buf = deque(maxlen=40)
        self._cal_accel_buf = deque(maxlen=40)
        self._gyro_bias_cal = (0.0, 0.0, 0.0)
        self._accel_bias_cal = (0.0, 0.0, 0.0)
        self._cal_locked = False

        # Vibration tracking
        self._vib_baseline_buf = []
        self._vib_baseline = None
        self._prev_icm_clip_total = None
        self._flight_icm_clips = 0
        self._last_icm_clip_delta = 0
        self._prev_icm_vib = 0.0
        self._vib_status = "ok"
        self._vib_warn_since = None
        self._vib_crit_since = None
        self._vib_rel_warn_since = None
        self._vib_rel_crit_since = None
        self._vib_ratio_since = None
        self._vib_std_crit_since = None
        self._vib_ok_since = None

        # Impact & touchdown tracking
        self._hf_accel_excess = 0.0
        self._impact_detected = False
        self._impact_reason = ""
        self._impact_count = 0
        self._last_touchdown_impulse = 0.0
        self._touchdown_detected = False
        self._touchdown_hard = False

        # Gyro divergence & freeze tracking (tuple deques: zero NumPy alloc per step)
        self._gyro_diff_buf = deque(maxlen=64)  # (t_s, dx, dy, dz)
        self._gyro_bias_buf = deque(maxlen=128)  # (t_s, dx, dy, dz)
        self._gyro_bias_sum = [0.0, 0.0, 0.0]
        self._last_paired_icm_t = -1.0
        self._last_paired_bmi_t = -1.0
        self._gyro_status = "ok"
        self._gyro_diff_rads = 0.0
        self._gyro_inst_diff_rads = 0.0
        self._gyro_bias_delta_rads = 0.0
        self._gyro_warn_since = None
        self._gyro_fault_since = None
        self._gyro_ok_since = None
        self._gyro_frozen = False
        self._icm_prev_gyro = None
        self._bmi_prev_gyro = None
        self._icm_freeze_since = None
        self._icm_freeze_count = 0
        self._bmi_freeze_since = None
        self._bmi_freeze_count = 0
        self._prev_gyro_err_sum = None
        self._flight_gyro_err_delta = 0

        # Last evaluated snapshot
        self._last_accel_diff_shock = 0.0
        self._last_step_ms = 0.0
        self._last_state = None

    def reset_flight(self):
        """Reset per-flight latches and baselines on a fresh arm."""
        self._takeoff_t = None
        self._last_airborne_t = None
        self._vib_baseline_buf = []
        self._vib_baseline = None
        self._flight_icm_clips = 0
        self._last_icm_clip_delta = 0
        self._vib_status = "ok"
        self._vib_warn_since = None
        self._vib_crit_since = None
        self._vib_rel_warn_since = None
        self._vib_rel_crit_since = None
        self._vib_ratio_since = None
        self._vib_std_crit_since = None
        self._vib_ok_since = None
        self._impact_detected = False
        self._impact_reason = ""
        self._impact_count = 0
        self._touchdown_detected = False
        self._touchdown_hard = False
        self._gyro_status = "ok"
        self._gyro_diff_buf.clear()
        self._gyro_bias_buf.clear()
        self._gyro_bias_sum = [0.0, 0.0, 0.0]
        self._gyro_diff_rads = 0.0
        self._gyro_bias_delta_rads = 0.0
        self._gyro_warn_since = None
        self._gyro_fault_since = None
        self._gyro_ok_since = None
        self._gyro_frozen = False
        self._icm_freeze_since = None
        self._icm_freeze_count = 0
        self._bmi_freeze_since = None
        self._bmi_freeze_count = 0
        self._flight_gyro_err_delta = 0

    def set_flight_state(self, armed, landed, t_s=None):
        """Update vehicle armed/landed state."""
        armed_b = bool(armed)
        landed_b = bool(landed)
        if armed_b and not self._armed:
            self.reset_flight()
            self._cal_locked = True
        elif not armed_b and self._armed:
            self._cal_locked = False
        self._armed = armed_b
        self._landed = landed_b
        if t_s is not None:
            t_f = float(t_s)
            if self._first_sample_t is None:
                self._first_sample_t = t_f
            if armed_b and not landed_b:
                if self._takeoff_t is None:
                    self._takeoff_t = t_f
                self._last_airborne_t = t_f

    def update_highrate_accel(self, t_s, ax, ay, az):
        """Optional high-rate (50-250 Hz) primary accel peak excess tracker."""
        del t_s
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        excess = abs(mag - GRAVITY_M_S2)
        if excess > self._hf_accel_excess:
            self._hf_accel_excess = excess

    def _maybe_auto_route(self, slot, sample):
        if self._auto_routed:
            return
        r = sample.accel_raw_rate_hz
        if r <= 0.0:
            return
        if slot == 0 and r < 1000.0 and self._bmi is not None and self._bmi.accel_raw_rate_hz > 1000.0:
            self._slot_map = {0: "bmi", 1: "icm"}
            self._icm, self._bmi = self._bmi, self._icm
            self._auto_routed = True
        elif slot == 1 and r > 1000.0 and self._icm is not None and self._icm.accel_raw_rate_hz < 1000.0:
            self._slot_map = {0: "bmi", 1: "icm"}
            self._icm, self._bmi = self._bmi, self._icm
            self._auto_routed = True
        elif self._icm is not None and self._bmi is not None:
            if self._icm.accel_raw_rate_hz > 1000.0 and 0.0 < self._bmi.accel_raw_rate_hz < 1000.0:
                self._auto_routed = True

    def update_imu(self, slot, sample):
        """Ingest one VehicleImuStatus sample for slot 0 (ICM) or slot 1 (BMI)."""
        role = self._slot_map.get(int(slot), "icm" if int(slot) == 0 else "bmi")
        if role == "icm":
            if self._icm is not None:
                self._prev_icm_vib = self._icm.accel_vibration_metric
            clip_tot = sample.accel_clip_total
            if self._prev_icm_clip_total is None:
                self._last_icm_clip_delta = 0
            else:
                self._last_icm_clip_delta = max(0, clip_tot - self._prev_icm_clip_total)
            self._prev_icm_clip_total = clip_tot
            self._icm = sample
        else:
            self._bmi = sample

        self._maybe_auto_route(int(slot), sample)

        # Track airborne timestamps using sample clock if set_flight_state didn't have t_s
        t_s = sample.timestamp_s
        if self._first_sample_t is None:
            self._first_sample_t = t_s
        if self._armed and not self._landed:
            if self._takeoff_t is None:
                self._takeoff_t = t_s
            self._last_airborne_t = t_s

        # Track cumulative gyro driver errors while armed
        if self._icm is not None and self._bmi is not None:
            err_sum = self._icm.gyro_error_count + self._bmi.gyro_error_count
            if self._prev_gyro_err_sum is not None and self._armed:
                self._flight_gyro_err_delta += max(0, err_sum - self._prev_gyro_err_sum)
            self._prev_gyro_err_sum = err_sum
            self._pair_dual_imu(t_s)

    def _pair_dual_imu(self, t_s):
        """Pair asynchronous ICM and BMI updates immediately when timestamps align."""
        cfg = self.cfg
        icm = self._icm
        bmi = self._bmi
        if icm is None or bmi is None:
            return
        skew_s = abs(icm.timestamp_s - bmi.timestamp_s)
        if skew_s > cfg.gyro_pair_max_skew_s:
            return
        if (
            icm.timestamp_s == self._last_paired_icm_t
            and bmi.timestamp_s == self._last_paired_bmi_t
        ):
            return
        self._last_paired_icm_t = icm.timestamp_s
        self._last_paired_bmi_t = bmi.timestamp_s

        mg_i = icm.mean_gyro
        mg_b = bmi.mean_gyro
        ma_i_v = icm.mean_accel
        ma_b_v = bmi.mean_accel
        airborne = bool(self._armed and not self._landed)

        # Update static offset calibration ONLY while disarmed and still
        if (
            not self._cal_locked
            and not self._armed
            and _norm3(mg_i) < cfg.ground_still_gyro_max
            and _norm3(mg_b) < cfg.ground_still_gyro_max
        ):
            self._cal_gyro_buf.append((mg_i[0] - mg_b[0], mg_i[1] - mg_b[1], mg_i[2] - mg_b[2]))
            self._cal_accel_buf.append((ma_i_v[0] - ma_b_v[0], ma_i_v[1] - ma_b_v[1], ma_i_v[2] - ma_b_v[2]))
            if len(self._cal_gyro_buf) >= 3:
                self._gyro_bias_cal = (
                    _median_list([v[0] for v in self._cal_gyro_buf]),
                    _median_list([v[1] for v in self._cal_gyro_buf]),
                    _median_list([v[2] for v in self._cal_gyro_buf]),
                )
                self._accel_bias_cal = (
                    _median_list([v[0] for v in self._cal_accel_buf]),
                    _median_list([v[1] for v in self._cal_accel_buf]),
                    _median_list([v[2] for v in self._cal_accel_buf]),
                )

        bg = self._gyro_bias_cal
        dx = (mg_i[0] - mg_b[0]) - bg[0]
        dy = (mg_i[1] - mg_b[1]) - bg[1]
        dz = (mg_i[2] - mg_b[2]) - bg[2]
        self._gyro_inst_diff_rads = math.sqrt(dx * dx + dy * dy + dz * dz)
        self._gyro_diff_buf.append((t_s, dx, dy, dz))

        if len(self._gyro_bias_buf) == self._gyro_bias_buf.maxlen:
            old = self._gyro_bias_buf[0]
            self._gyro_bias_sum[0] -= old[1]
            self._gyro_bias_sum[1] -= old[2]
            self._gyro_bias_sum[2] -= old[3]
        self._gyro_bias_buf.append((t_s, dx, dy, dz))
        self._gyro_bias_sum[0] += dx
        self._gyro_bias_sum[1] += dy
        self._gyro_bias_sum[2] += dz

        # Prune sliding time windows
        cutoff_g = t_s - cfg.gyro_window_s
        while len(self._gyro_diff_buf) > 1 and self._gyro_diff_buf[0][0] < cutoff_g:
            self._gyro_diff_buf.popleft()
        cutoff_b = t_s - cfg.gyro_bias_window_s
        while len(self._gyro_bias_buf) > 1 and self._gyro_bias_buf[0][0] < cutoff_b:
            old = self._gyro_bias_buf.popleft()
            self._gyro_bias_sum[0] -= old[1]
            self._gyro_bias_sum[1] -= old[2]
            self._gyro_bias_sum[2] -= old[3]

        n_g = len(self._gyro_diff_buf)
        if n_g >= cfg.gyro_min_samples:
            mx = _median_list([v[1] for v in self._gyro_diff_buf])
            my = _median_list([v[2] for v in self._gyro_diff_buf])
            mz = _median_list([v[3] for v in self._gyro_diff_buf])
            self._gyro_diff_rads = math.sqrt(mx * mx + my * my + mz * mz)
        else:
            self._gyro_diff_rads = 0.0

        n_b = len(self._gyro_bias_buf)
        if n_b >= cfg.gyro_min_samples:
            inv_nb = 1.0 / float(n_b)
            bx = self._gyro_bias_sum[0] * inv_nb
            by = self._gyro_bias_sum[1] * inv_nb
            bz = self._gyro_bias_sum[2] * inv_nb
            self._gyro_bias_delta_rads = math.sqrt(bx * bx + by * by + bz * bz)
        else:
            self._gyro_bias_delta_rads = 0.0

        # Gyro freeze detection while airborne
        if airborne:
            if self._icm_prev_gyro is not None:
                p0 = self._icm_prev_gyro
                icm_delta = math.sqrt(
                    (mg_i[0] - p0[0]) ** 2 + (mg_i[1] - p0[1]) ** 2 + (mg_i[2] - p0[2]) ** 2
                )
            else:
                icm_delta = 1.0
            if self._bmi_prev_gyro is not None:
                p1 = self._bmi_prev_gyro
                bmi_delta = math.sqrt(
                    (mg_b[0] - p1[0]) ** 2 + (mg_b[1] - p1[1]) ** 2 + (mg_b[2] - p1[2]) ** 2
                )
            else:
                bmi_delta = 1.0

            icm_active = (icm_delta > cfg.gyro_other_active_delta) or (
                icm.gyro_var_sum > cfg.gyro_other_active_var
            )
            bmi_active = (bmi_delta > cfg.gyro_other_active_delta) or (
                bmi.gyro_var_sum > cfg.gyro_other_active_var
            )

            if (
                self._icm_prev_gyro is not None
                and icm_delta < cfg.gyro_freeze_eps
                and icm.gyro_var_sum < 1e-8
                and bmi_active
            ):
                if self._icm_freeze_since is None:
                    self._icm_freeze_since = t_s
                self._icm_freeze_count += 1
            else:
                self._icm_freeze_since = None
                self._icm_freeze_count = 0

            if (
                self._bmi_prev_gyro is not None
                and bmi_delta < cfg.gyro_freeze_eps
                and bmi.gyro_var_sum < 1e-8
                and icm_active
            ):
                if self._bmi_freeze_since is None:
                    self._bmi_freeze_since = t_s
                self._bmi_freeze_count += 1
            else:
                self._bmi_freeze_since = None
                self._bmi_freeze_count = 0

            icm_frz = (
                self._icm_freeze_since is not None
                and self._icm_freeze_count >= cfg.gyro_freeze_min_samples
                and (t_s - self._icm_freeze_since) >= cfg.gyro_freeze_s
            )
            bmi_frz = (
                self._bmi_freeze_since is not None
                and self._bmi_freeze_count >= cfg.gyro_freeze_min_samples
                and (t_s - self._bmi_freeze_since) >= cfg.gyro_freeze_s
            )
            if icm_frz or bmi_frz:
                self._gyro_frozen = True
        else:
            self._icm_freeze_since = None
            self._icm_freeze_count = 0
            self._bmi_freeze_since = None
            self._bmi_freeze_count = 0

        self._icm_prev_gyro = mg_i
        self._bmi_prev_gyro = mg_b

        ba = self._accel_bias_cal
        adx = (ma_i_v[0] - ma_b_v[0]) - ba[0]
        ady = (ma_i_v[1] - ma_b_v[1]) - ba[1]
        adz = (ma_i_v[2] - ma_b_v[2]) - ba[2]
        self._last_accel_diff_shock = math.sqrt(adx * adx + ady * ady + adz * adz)

    def _is_recently_airborne(self, t_s):
        if self._armed and not self._landed:
            return True
        if self._last_airborne_t is not None:
            return (t_s - self._last_airborne_t) <= self.cfg.impact_recently_airborne_s
        return False

    @staticmethod
    def _timer_active(since, now_s, hold_s, cond):
        if cond:
            if since is None:
                since = now_s
            return since, (now_s - since) >= hold_s
        return None, False

    def step(self, t_s=None):
        """Evaluate all dual-IMU health monitors and return the JSON-ready status dict."""
        t_perf0 = time.perf_counter()
        cfg = self.cfg

        if t_s is None:
            if self._icm is not None and self._bmi is not None:
                t_s = max(self._icm.timestamp_s, self._bmi.timestamp_s)
            elif self._icm is not None:
                t_s = self._icm.timestamp_s
            elif self._bmi is not None:
                t_s = self._bmi.timestamp_s
            else:
                t_s = 0.0
        t_s = float(t_s)

        icm = self._icm
        bmi = self._bmi
        icm_age = (t_s - icm.timestamp_s) if icm is not None else 999.0
        bmi_age = (t_s - bmi.timestamp_s) if bmi is not None else 999.0
        dual_ok = (
            icm is not None
            and bmi is not None
            and icm_age <= cfg.stream_stale_s
            and bmi_age <= cfg.stream_stale_s
        )
        if dual_ok:
            self._ever_dual_ok = True
        stream_stale_alarm = (
            self._armed
            and not dual_ok
            and (
                self._ever_dual_ok
                or (
                    self._first_sample_t is not None
                    and (t_s - self._first_sample_t) >= cfg.stream_init_grace_s
                )
            )
        )

        airborne = bool(self._armed and not self._landed)
        recently_air = self._is_recently_airborne(t_s)

        icm_vib = icm.accel_vibration_metric if icm is not None else 0.0
        bmi_vib = bmi.accel_vibration_metric if bmi is not None else 0.0
        vib_ratio = icm_vib / max(bmi_vib, cfg.vib_ratio_bmi_floor) if icm is not None else 0.0
        icm_std = icm.accel_std_m_s2 if icm is not None else 0.0
        bmi_std = bmi.accel_std_m_s2 if bmi is not None else 0.0

        # Accumulate in-flight / recently-airborne ICM accel clips
        clip_delta = self._last_icm_clip_delta
        self._last_icm_clip_delta = 0
        if (self._armed or recently_air) and clip_delta > 0:
            self._flight_icm_clips += clip_delta

        # ------------------------------------------------------------------
        # 1. Dual-IMU gyro & accel pairing (also runs inside update_imu())
        # ------------------------------------------------------------------
        icm_mean_excess = 0.0
        if icm is not None:
            ma_i = icm.mean_accel
            icm_mean_excess = abs(math.sqrt(ma_i[0] * ma_i[0] + ma_i[1] * ma_i[1] + ma_i[2] * ma_i[2]) - GRAVITY_M_S2)

        if dual_ok:
            self._pair_dual_imu(t_s)
        accel_diff_shock = self._last_accel_diff_shock if dual_ok else 0.0

        # ------------------------------------------------------------------
        # 2. Fast High-G Impact / Collision & Touchdown Detector (ICM vs BMI)
        # ------------------------------------------------------------------
        hf_excess = self._hf_accel_excess
        self._hf_accel_excess = 0.0
        std_excess = max(0.0, icm_std - 20.0)
        impulse_m_s2 = max(icm_mean_excess, accel_diff_shock, hf_excess, std_excess)
        self._last_touchdown_impulse = impulse_m_s2

        vib_jump = icm_vib - self._prev_icm_vib if icm is not None else 0.0
        if (self._armed or recently_air) and not self._impact_detected:
            if (
                vib_jump >= cfg.touchdown_vib_jump_m_s2
                or hf_excess >= cfg.touchdown_impulse_m_s2
                or accel_diff_shock >= 2.0
            ):
                self._touchdown_detected = True
                if impulse_m_s2 >= cfg.touchdown_hard_m_s2:
                    self._touchdown_hard = True

        if self._armed or recently_air:
            hit_reasons = []
            if clip_delta >= cfg.impact_clip_delta:
                hit_reasons.append("icm_clips=%d" % (clip_delta,))
            if icm_std >= cfg.impact_std_m_s2:
                hit_reasons.append("icm_std=%.1f" % (icm_std,))
            if accel_diff_shock >= cfg.impact_accel_diff_m_s2:
                hit_reasons.append("accel_diff=%.1f" % (accel_diff_shock,))
            if icm_vib >= cfg.impact_vib_m_s2:
                hit_reasons.append("icm_vib=%.2f" % (icm_vib,))
            if hf_excess >= cfg.impact_hf_excess_m_s2:
                hit_reasons.append("hf_accel=%.1f" % (hf_excess,))
            if icm_mean_excess >= cfg.impact_mean_excess_m_s2 and (
                accel_diff_shock >= 6.0 or icm_std >= 35.0 or clip_delta > 0
            ):
                hit_reasons.append("mean_accel=%.1f" % (icm_mean_excess,))

            if hit_reasons:
                if not self._impact_detected:
                    self._impact_count += 1
                    self._impact_reason = ",".join(hit_reasons)
                self._impact_detected = True

        # ------------------------------------------------------------------
        # 3. Prop / Bearing Vibration Monitor (sustained airborne ICM accel)
        # ------------------------------------------------------------------
        motors_active = airborne and (
            icm_std >= cfg.vib_min_motor_std or icm_vib >= cfg.vib_min_motor_metric
        )
        if motors_active and self._takeoff_t is not None and self._vib_baseline is None:
            air_elapsed = t_s - self._takeoff_t
            if cfg.vib_baseline_start_s <= air_elapsed <= cfg.vib_baseline_end_s:
                self._vib_baseline_buf.append(icm_vib)
            if (
                air_elapsed > cfg.vib_baseline_end_s
                and len(self._vib_baseline_buf) >= cfg.vib_baseline_min_samples
            ):
                self._vib_baseline = float(_median_list(self._vib_baseline_buf))

        vib_bl = self._vib_baseline
        vib_rel = (icm_vib / max(vib_bl, 0.5)) if vib_bl is not None else 1.0

        if motors_active:
            self._vib_warn_since, w_abs = self._timer_active(
                self._vib_warn_since, t_s, cfg.vib_warn_hold_s, icm_vib >= cfg.vib_warn_m_s2
            )
            self._vib_crit_since, c_abs = self._timer_active(
                self._vib_crit_since, t_s, cfg.vib_crit_hold_s, icm_vib >= cfg.vib_crit_m_s2
            )
            rel_w_cond = (
                vib_bl is not None
                and icm_vib >= max(cfg.vib_rel_warn_floor_m_s2, cfg.vib_rel_warn_ratio * vib_bl)
            )
            rel_c_cond = (
                vib_bl is not None
                and icm_vib >= max(cfg.vib_rel_crit_floor_m_s2, cfg.vib_rel_crit_ratio * vib_bl)
            )
            self._vib_rel_warn_since, w_rel = self._timer_active(
                self._vib_rel_warn_since, t_s, cfg.vib_rel_warn_hold_s, rel_w_cond
            )
            self._vib_rel_crit_since, c_rel = self._timer_active(
                self._vib_rel_crit_since, t_s, cfg.vib_rel_crit_hold_s, rel_c_cond
            )
            ratio_cond = (
                dual_ok
                and vib_ratio >= cfg.vib_ratio_warn
                and icm_vib >= cfg.vib_ratio_warn_min_icm
            )
            self._vib_ratio_since, w_ratio = self._timer_active(
                self._vib_ratio_since, t_s, cfg.vib_ratio_warn_hold_s, ratio_cond
            )
            self._vib_std_crit_since, c_std = self._timer_active(
                self._vib_std_crit_since, t_s, cfg.vib_std_crit_hold_s, icm_std >= cfg.vib_std_crit_m_s2
            )

            w_clips = self._flight_icm_clips >= cfg.vib_clips_warn
            c_clips = self._flight_icm_clips >= cfg.vib_clips_crit

            if c_abs or c_rel or c_std or c_clips:
                self._vib_status = "critical"
                self._vib_ok_since = None
            elif w_abs or w_rel or w_ratio or w_clips:
                if self._vib_status != "critical":
                    self._vib_status = "warn"
                self._vib_ok_since = None
            else:
                # Hysteresis recovery only when cleanly below thresholds
                below_warn = (
                    icm_vib < cfg.vib_warn_m_s2 * cfg.vib_recover_factor
                    and (
                        vib_bl is None
                        or icm_vib
                        < max(cfg.vib_rel_warn_floor_m_s2, cfg.vib_rel_warn_ratio * vib_bl)
                        * cfg.vib_recover_factor
                    )
                    and (not dual_ok or vib_ratio < cfg.vib_ratio_warn * cfg.vib_recover_factor)
                    and not w_clips
                )
                below_crit = (
                    icm_vib < cfg.vib_crit_m_s2 * cfg.vib_recover_factor
                    and icm_std < cfg.vib_std_crit_m_s2 * cfg.vib_recover_factor
                    and not c_clips
                )
                if self._vib_status == "critical" and below_crit:
                    self._vib_ok_since, rec = self._timer_active(
                        self._vib_ok_since, t_s, cfg.vib_recover_hold_s, True
                    )
                    if rec:
                        self._vib_status = "warn"
                        self._vib_ok_since = None
                elif self._vib_status == "warn" and below_warn:
                    self._vib_ok_since, rec = self._timer_active(
                        self._vib_ok_since, t_s, cfg.vib_recover_hold_s, True
                    )
                    if rec:
                        self._vib_status = "ok"
                        self._vib_ok_since = None
                else:
                    self._vib_ok_since = None
        else:
            # Clear pending sustain timers when not actively flying
            self._vib_warn_since = None
            self._vib_crit_since = None
            self._vib_rel_warn_since = None
            self._vib_rel_crit_since = None
            self._vib_ratio_since = None
            self._vib_std_crit_since = None
            if not self._armed:
                self._vib_status = "ok"

        # ------------------------------------------------------------------
        # 4. Gyro Divergence / Bias-Drift / Freeze Watchdog (ICM vs BMI)
        # ------------------------------------------------------------------
        if self._armed and not self._impact_detected:
            self._gyro_warn_since, gw = self._timer_active(
                self._gyro_warn_since,
                t_s,
                cfg.gyro_warn_hold_s,
                self._gyro_diff_rads >= cfg.gyro_warn_rads,
            )
            self._gyro_fault_since, gf = self._timer_active(
                self._gyro_fault_since,
                t_s,
                cfg.gyro_fault_hold_s,
                self._gyro_diff_rads >= cfg.gyro_fault_rads,
            )
            if gf or self._gyro_frozen or self._flight_gyro_err_delta >= cfg.gyro_err_fault:
                self._gyro_status = "fault"
                self._gyro_ok_since = None
            elif gw or self._flight_gyro_err_delta >= cfg.gyro_err_warn:
                if self._gyro_status != "fault":
                    self._gyro_status = "warn"
                self._gyro_ok_since = None
            else:
                below_gw = (
                    self._gyro_diff_rads < cfg.gyro_warn_rads * cfg.gyro_recover_factor
                    and self._flight_gyro_err_delta < cfg.gyro_err_warn
                )
                below_gf = (
                    self._gyro_diff_rads < cfg.gyro_fault_rads * cfg.gyro_recover_factor
                    and not self._gyro_frozen
                    and self._flight_gyro_err_delta < cfg.gyro_err_fault
                )
                if self._gyro_status == "fault" and below_gf:
                    self._gyro_ok_since, rec = self._timer_active(
                        self._gyro_ok_since, t_s, cfg.gyro_recover_hold_s, True
                    )
                    if rec:
                        self._gyro_status = "warn"
                        self._gyro_ok_since = None
                elif self._gyro_status == "warn" and below_gw:
                    self._gyro_ok_since, rec = self._timer_active(
                        self._gyro_ok_since, t_s, cfg.gyro_recover_hold_s, True
                    )
                    if rec:
                        self._gyro_status = "ok"
                        self._gyro_ok_since = None
                else:
                    self._gyro_ok_since = None
        elif not self._armed:
            self._gyro_warn_since = None
            self._gyro_fault_since = None
            self._gyro_ok_since = None
            self._gyro_status = "ok"

        # ------------------------------------------------------------------
        # 5. Unified Action Arbiter (ok | warn_inspect | abort_mission | rth_now)
        # ------------------------------------------------------------------
        reasons = []
        if self._impact_detected:
            recommend_action = "abort_mission"
            reasons.append("impact:%s" % (self._impact_reason,))
        elif self._vib_status == "critical" or self._gyro_status == "fault":
            recommend_action = "rth_now"
            if self._vib_status == "critical":
                reasons.append("vib_critical:%.2fm/s2" % (icm_vib,))
            if self._gyro_status == "fault":
                if self._gyro_frozen:
                    reasons.append("gyro_frozen")
                else:
                    reasons.append("gyro_fault:%.3frad/s" % (self._gyro_diff_rads,))
        elif (
            self._vib_status == "warn"
            or self._gyro_status == "warn"
            or stream_stale_alarm
        ):
            recommend_action = "warn_inspect"
            if self._vib_status == "warn":
                reasons.append("vib_warn:%.2fm/s2" % (icm_vib,))
            if self._gyro_status == "warn":
                reasons.append("gyro_warn:%.3frad/s" % (self._gyro_diff_rads,))
            if stream_stale_alarm:
                reasons.append("dual_imu_stale")
        else:
            recommend_action = "ok"

        step_ms = (time.perf_counter() - t_perf0) * 1000.0
        self._last_step_ms = step_ms

        icm_temp = icm.temperature_gyro if (icm is not None and math.isfinite(icm.temperature_gyro)) else None
        state = {
            "timestamp_s": round(t_s, 3),
            "vib_status": self._vib_status,
            "icm_vib_m_s2": round(icm_vib, 3),
            "bmi_vib_m_s2": round(bmi_vib, 3),
            "vib_ratio": round(vib_ratio, 3),
            "icm_clips": int(self._flight_icm_clips),
            "gyro_diff_rads": round(self._gyro_diff_rads, 4),
            "gyro_status": self._gyro_status,
            "impact_detected": bool(self._impact_detected),
            "touchdown_impulse_m_s2": round(self._last_touchdown_impulse, 2),
            "recommend_action": recommend_action,
            # Extended diagnostics
            "icm_std_m_s2": round(icm_std, 2),
            "bmi_std_m_s2": round(bmi_std, 2),
            "vib_baseline_m_s2": round(vib_bl, 3) if vib_bl is not None else None,
            "vib_relative_ratio": round(vib_rel, 3),
            "icm_clip_delta": int(clip_delta),
            "accel_diff_shock_m_s2": round(accel_diff_shock, 2),
            "hf_accel_excess_m_s2": round(hf_excess, 2),
            "impact_reason": self._impact_reason,
            "impact_count": int(self._impact_count),
            "touchdown_detected": bool(self._touchdown_detected),
            "touchdown_hard": bool(self._touchdown_hard),
            "gyro_inst_diff_rads": round(self._gyro_inst_diff_rads, 4),
            "gyro_bias_delta_rads": round(self._gyro_bias_delta_rads, 4),
            "gyro_frozen": bool(self._gyro_frozen),
            "gyro_bias_cal_rads": [round(float(x), 5) for x in self._gyro_bias_cal],
            "gyro_error_delta": int(self._flight_gyro_err_delta),
            "armed": bool(self._armed),
            "landed": bool(self._landed),
            "airborne": bool(airborne),
            "dual_imu_ok": bool(dual_ok),
            "icm_age_s": round(icm_age, 3),
            "bmi_age_s": round(bmi_age, 3),
            "icm_temp_c": round(icm_temp, 1) if icm_temp is not None else None,
            "step_ms": round(step_ms, 4),
            "reason": "; ".join(reasons) if reasons else "nominal",
        }
        self._last_state = state
        return state


def write_state_atomic(state, path=DEFAULT_STATE_FILE):
    """Atomically write JSON status to tmpfs (/dev/shm); never fsyncs SD card."""
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    tmp_path = "%s.tmp.%d" % (path, os.getpid())
    payload = json.dumps(state, separators=(",", ":"), sort_keys=True)
    with open(tmp_path, "w") as fh:
        fh.write(payload)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Fast self-verifying CDR unpacker for px4_msgs/VehicleImuStatus (optional ROS 2)
# ---------------------------------------------------------------------------
def _find_unique(buf, pat, label):
    idx = buf.find(pat)
    if idx < 0:
        raise RuntimeError("imu_health CDR: cannot locate %s" % (label,))
    if buf.find(pat, idx + 1) >= 0:
        raise RuntimeError("imu_health CDR: ambiguous offset for %s" % (label,))
    return idx


class VehicleImuStatusCdrParser(object):
    """Self-verifying fast CDR unpacker for px4_msgs/VehicleImuStatus."""

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message

        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.accel_device_id = 0x12345678
        m.gyro_device_id = 0x23456789
        m.accel_clipping = [11, 22, 33]
        m.gyro_clipping = [44, 55, 66]
        m.accel_error_count = 777
        m.gyro_error_count = 888
        m.accel_rate_hz = 250.5
        m.gyro_rate_hz = 251.5
        m.accel_raw_rate_hz = 7915.25
        m.gyro_raw_rate_hz = 7916.25
        m.accel_vibration_metric = 1.625
        m.gyro_vibration_metric = 0.0625
        m.delta_angle_coning_metric = 0.015625
        m.mean_accel = [0.25, -0.5, -9.75]
        m.mean_gyro = [0.125, -0.25, 0.375]
        m.var_accel = [12.5, 13.5, 14.5]
        m.var_gyro = [0.001, 0.002, 0.003]
        m.temperature_accel = 42.5
        m.temperature_gyro = 43.5
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("imu_health CDR: non-CDR_LE encapsulation")

        self.min_len = len(raw)
        self._o_ts = _find_unique(raw, struct.pack("<Q", m.timestamp), "timestamp")
        self._o_aid = _find_unique(raw, struct.pack("<I", m.accel_device_id), "accel_device_id")
        self._o_gid = _find_unique(raw, struct.pack("<I", m.gyro_device_id), "gyro_device_id")
        self._o_aclip = _find_unique(raw, struct.pack("<3I", 11, 22, 33), "accel_clipping")
        self._o_gclip = _find_unique(raw, struct.pack("<3I", 44, 55, 66), "gyro_clipping")
        self._o_aerr = _find_unique(raw, struct.pack("<I", 777), "accel_error_count")
        self._o_gerr = _find_unique(raw, struct.pack("<I", 888), "gyro_error_count")
        self._o_arate = _find_unique(raw, struct.pack("<f", 250.5), "accel_rate_hz")
        self._o_grate = _find_unique(raw, struct.pack("<f", 251.5), "gyro_rate_hz")
        self._o_araw = _find_unique(raw, struct.pack("<f", 7915.25), "accel_raw_rate_hz")
        self._o_graw = _find_unique(raw, struct.pack("<f", 7916.25), "gyro_raw_rate_hz")
        self._o_avib = _find_unique(raw, struct.pack("<f", 1.625), "accel_vibration_metric")
        self._o_gvib = _find_unique(raw, struct.pack("<f", 0.0625), "gyro_vibration_metric")
        self._o_con = _find_unique(raw, struct.pack("<f", 0.015625), "delta_angle_coning_metric")
        self._o_ma = _find_unique(raw, struct.pack("<3f", 0.25, -0.5, -9.75), "mean_accel")
        self._o_mg = _find_unique(raw, struct.pack("<3f", 0.125, -0.25, 0.375), "mean_gyro")
        self._o_va = _find_unique(raw, struct.pack("<3f", 12.5, 13.5, 14.5), "var_accel")
        self._o_vg = _find_unique(raw, struct.pack("<3f", 0.001, 0.002, 0.003), "var_gyro")
        self._o_ta = _find_unique(raw, struct.pack("<f", 42.5), "temperature_accel")
        self._o_tg = _find_unique(raw, struct.pack("<f", 43.5), "temperature_gyro")

        # Round-trip self-test
        s = self.unpack(raw)
        assert abs(s.timestamp_s - (m.timestamp * 1e-6)) < 1e-3
        assert s.accel_clipping == (11, 22, 33)
        assert abs(s.accel_vibration_metric - 1.625) < 1e-6
        assert abs(s.mean_gyro[2] - 0.375) < 1e-6
        assert abs(s.var_accel[1] - 13.5) < 1e-6

    def unpack(self, raw):
        ts_us = struct.unpack_from("<Q", raw, self._o_ts)[0]
        return ImuStatusSample(
            timestamp_s=ts_us * 1e-6,
            accel_device_id=struct.unpack_from("<I", raw, self._o_aid)[0],
            gyro_device_id=struct.unpack_from("<I", raw, self._o_gid)[0],
            accel_clipping=struct.unpack_from("<3I", raw, self._o_aclip),
            gyro_clipping=struct.unpack_from("<3I", raw, self._o_gclip),
            accel_error_count=struct.unpack_from("<I", raw, self._o_aerr)[0],
            gyro_error_count=struct.unpack_from("<I", raw, self._o_gerr)[0],
            accel_rate_hz=struct.unpack_from("<f", raw, self._o_arate)[0],
            gyro_rate_hz=struct.unpack_from("<f", raw, self._o_grate)[0],
            accel_raw_rate_hz=struct.unpack_from("<f", raw, self._o_araw)[0],
            gyro_raw_rate_hz=struct.unpack_from("<f", raw, self._o_graw)[0],
            accel_vibration_metric=struct.unpack_from("<f", raw, self._o_avib)[0],
            gyro_vibration_metric=struct.unpack_from("<f", raw, self._o_gvib)[0],
            delta_angle_coning_metric=struct.unpack_from("<f", raw, self._o_con)[0],
            mean_accel=struct.unpack_from("<3f", raw, self._o_ma),
            mean_gyro=struct.unpack_from("<3f", raw, self._o_mg),
            var_accel=struct.unpack_from("<3f", raw, self._o_va),
            var_gyro=struct.unpack_from("<3f", raw, self._o_vg),
            temperature_accel=struct.unpack_from("<f", raw, self._o_ta)[0],
            temperature_gyro=struct.unpack_from("<f", raw, self._o_tg)[0],
        )


def sample_from_ros_msg(msg):
    """Convert a deserialized px4_msgs/VehicleImuStatus message to ImuStatusSample."""
    return ImuStatusSample(
        timestamp_s=float(msg.timestamp) * 1e-6,
        accel_device_id=int(msg.accel_device_id),
        gyro_device_id=int(msg.gyro_device_id),
        accel_clipping=(int(msg.accel_clipping[0]), int(msg.accel_clipping[1]), int(msg.accel_clipping[2])),
        gyro_clipping=(int(msg.gyro_clipping[0]), int(msg.gyro_clipping[1]), int(msg.gyro_clipping[2])),
        accel_error_count=int(msg.accel_error_count),
        gyro_error_count=int(msg.gyro_error_count),
        accel_rate_hz=float(msg.accel_rate_hz),
        gyro_rate_hz=float(msg.gyro_rate_hz),
        accel_raw_rate_hz=float(msg.accel_raw_rate_hz),
        gyro_raw_rate_hz=float(msg.gyro_raw_rate_hz),
        accel_vibration_metric=float(msg.accel_vibration_metric),
        gyro_vibration_metric=float(msg.gyro_vibration_metric),
        delta_angle_coning_metric=float(msg.delta_angle_coning_metric),
        mean_accel=(float(msg.mean_accel[0]), float(msg.mean_accel[1]), float(msg.mean_accel[2])),
        mean_gyro=(float(msg.mean_gyro[0]), float(msg.mean_gyro[1]), float(msg.mean_gyro[2])),
        var_accel=(float(msg.var_accel[0]), float(msg.var_accel[1]), float(msg.var_accel[2])),
        var_gyro=(float(msg.var_gyro[0]), float(msg.var_gyro[1]), float(msg.var_gyro[2])),
        temperature_accel=float(msg.temperature_accel),
        temperature_gyro=float(msg.temperature_gyro),
    )


def extrapolate_px4_time(last_rx_ts_s, last_rx_wall, now_wall):
    """Advance PX4 timestamp via host monotonic wall clock so dual-IMU dropout ages out."""
    if last_rx_ts_s is None or last_rx_wall is None:
        return None
    return float(last_rx_ts_s) + max(0.0, float(now_wall) - float(last_rx_wall))


def _px4_topic_variants(base, msg_cls):
    """Return unversioned + versioned PX4 DDS topic names matching msg_cls.MESSAGE_VERSION."""
    ver = int(getattr(msg_cls, "MESSAGE_VERSION", 0))
    names = [base]
    if ver > 0:
        names.append("%s_v%d" % (base, ver))
    return names


def run_ros_node(args):
    """Run DualImuHealthMonitor as a lightweight ROS 2 node."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from px4_msgs.msg import (
        VehicleAcceleration,
        VehicleImuStatus,
        VehicleLandDetected,
        VehicleStatus,
    )

    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class DualImuHealthNode(Node):
        def __init__(self):
            super().__init__("imu_health")
            self.mon = DualImuHealthMonitor()
            self.state_file = args.state_file
            self._armed = False
            self._landed = True
            self._last_rx_ts_s = None
            self._last_rx_wall = None
            self._cdr = VehicleImuStatusCdrParser(VehicleImuStatus) if not args.no_raw_cdr else None
            self._last_action = "ok"

            t0 = args.topic0
            t1 = args.topic1
            if self._cdr is not None:
                self.create_subscription(VehicleImuStatus, t0, lambda b: self._on_raw(0, b), qos, raw=True)
                self.create_subscription(VehicleImuStatus, t1, lambda b: self._on_raw(1, b), qos, raw=True)
            else:
                self.create_subscription(VehicleImuStatus, t0, lambda m: self._on_msg(0, m), qos)
                self.create_subscription(VehicleImuStatus, t1, lambda m: self._on_msg(1, m), qos)

            for name in _px4_topic_variants("/fmu/out/vehicle_status", VehicleStatus):
                self.create_subscription(VehicleStatus, name, self._on_status, qos)
            for name in _px4_topic_variants("/fmu/out/vehicle_land_detected", VehicleLandDetected):
                self.create_subscription(VehicleLandDetected, name, self._on_land, qos)

            if args.hf_accel:
                self.create_subscription(VehicleAcceleration, "/fmu/out/vehicle_acceleration", self._on_accel, qos)

            period = 1.0 / max(1.0, float(args.rate))
            self.create_timer(period, self._on_timer)
            self.get_logger().info(
                "imu_health started: %s + %s -> %s (%.1f Hz, raw_cdr=%s)"
                % (t0, t1, self.state_file, args.rate, self._cdr is not None)
            )

        def _note_rx_ts(self, ts_s):
            if ts_s > 0.0:
                t_f = float(ts_s)
                if (
                    self._last_rx_ts_s is None
                    or t_f >= self._last_rx_ts_s
                    or (self._last_rx_ts_s - t_f) > 5.0
                ):
                    self._last_rx_ts_s = t_f
                    self._last_rx_wall = time.monotonic()

        def _on_raw(self, slot, raw_bytes):
            if len(raw_bytes) < self._cdr.min_len:
                return
            sample = self._cdr.unpack(raw_bytes)
            self._note_rx_ts(sample.timestamp_s)
            self.mon.update_imu(slot, sample)

        def _on_msg(self, slot, msg):
            sample = sample_from_ros_msg(msg)
            self._note_rx_ts(sample.timestamp_s)
            self.mon.update_imu(slot, sample)

        def _on_status(self, msg):
            ts_s = float(msg.timestamp) * 1e-6
            self._note_rx_ts(ts_s)
            self._armed = int(msg.arming_state) == int(VehicleStatus.ARMING_STATE_ARMED)
            self.mon.set_flight_state(self._armed, self._landed, ts_s)

        def _on_land(self, msg):
            ts_s = float(msg.timestamp) * 1e-6
            self._note_rx_ts(ts_s)
            self._landed = bool(msg.landed)
            self.mon.set_flight_state(self._armed, self._landed, ts_s)

        def _on_accel(self, msg):
            ts_s = float(msg.timestamp) * 1e-6
            self._note_rx_ts(ts_s)
            self.mon.update_highrate_accel(
                ts_s,
                float(msg.xyz[0]),
                float(msg.xyz[1]),
                float(msg.xyz[2]),
            )

        def _on_timer(self):
            t_now = extrapolate_px4_time(self._last_rx_ts_s, self._last_rx_wall, time.monotonic())
            st = self.mon.step(t_now)
            write_state_atomic(st, self.state_file)
            act = st["recommend_action"]
            if act != self._last_action:
                self.get_logger().warn(
                    "imu_health action %s -> %s (%s)" % (self._last_action, act, st["reason"])
                )
                self._last_action = act

    rclpy.init()
    node = DualImuHealthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_benchmark(n_steps=2000):
    """Benchmark DualImuHealthMonitor step() latency (must stay << 0.5 ms/step)."""
    mon = DualImuHealthMonitor()
    mon.set_flight_state(False, True, 0.0)
    rng = np.random.RandomState(42)
    times_ms = []
    for k in range(n_steps):
        t = k * 0.1
        if k == 20:
            mon.set_flight_state(True, False, t)
        g_true = rng.normal(0.0, 0.05, size=3)
        s0 = ImuStatusSample(
            timestamp_s=t,
            accel_raw_rate_hz=7915.0,
            accel_vibration_metric=1.5 + float(rng.normal(0.0, 0.1)),
            mean_accel=(0.0, 0.0, -9.81),
            mean_gyro=(float(g_true[0] - 0.002), float(g_true[1] + 0.011), float(g_true[2] - 0.006)),
            var_accel=(40.0, 45.0, 80.0),
            var_gyro=(0.002, 0.002, 0.001),
            temperature_gyro=45.0,
        )
        s1 = ImuStatusSample(
            timestamp_s=t - 0.02,
            accel_raw_rate_hz=401.0,
            accel_vibration_metric=0.40 + float(rng.normal(0.0, 0.03)),
            mean_accel=(0.0, 0.0, -9.81),
            mean_gyro=(float(g_true[0]), float(g_true[1]), float(g_true[2])),
            var_accel=(0.2, 0.2, 0.3),
            var_gyro=(0.0005, 0.0005, 0.0002),
        )
        t0 = time.perf_counter()
        mon.update_imu(0, s0)
        mon.update_imu(1, s1)
        st = mon.step(t)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    print(
        "imu_health bench (%d steps): med=%.4f ms p95=%.4f ms p99=%.4f ms max=%.4f ms | last_action=%s"
        % (n_steps, float(np.median(arr)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99)), float(np.max(arr)), st["recommend_action"])
    )
    return float(np.percentile(arr, 99))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kakute H7 dual-IMU health monitor")
    ap.add_argument("--state-file", default=DEFAULT_STATE_FILE, help="Atomic /dev/shm JSON output path")
    ap.add_argument("--topic0", default="/fmu/out/vehicle_imu_status0", help="ICM-42688-P status topic")
    ap.add_argument("--topic1", default="/fmu/out/vehicle_imu_status1", help="BMI088 status topic")
    ap.add_argument("--rate", type=float, default=10.0, help="Monitor evaluation/write rate (Hz)")
    ap.add_argument("--hf-accel", action="store_true", help="Also subscribe to /fmu/out/vehicle_acceleration")
    ap.add_argument("--no-raw-cdr", action="store_true", help="Disable fast raw CDR unpacker")
    ap.add_argument("--bench", action="store_true", help="Run offline pure-NumPy CPU latency benchmark")
    args = ap.parse_args(argv)
    if args.bench:
        p99 = run_benchmark()
        sys.exit(0 if p99 < 0.5 else 1)
    run_ros_node(args)


if __name__ == "__main__":
    main()
