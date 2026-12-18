#!/usr/bin/env python3
"""2026-12-16 11-Flight Real Kakute H7 + 16 kHz AM32 System Identification.

Fits real Kakute H7 dynamics, airframe drag, hover thrust, battery discharge,
dual-IMU vibration (ICM42688P vs BMI088), and MTF-01P / OpenVINS noise stats
across all 11 real flight ULogs (Dec 16 cohort: log17, 19, 20, 25, 26, 27;
Dec 15 reference: log13; earlier Kakute H7 flights: log79, 80, 85, 140),
directly comparing against rl/sysid_kakute_h7_20261215.json.

Defaults and why:
  --dt 0.05 (20 Hz)   matches vehicle_local_position, trajectory_setpoint, and
                      rl/colab_sysid.py so tau/delay/Kp/Ki/c_drag compare apples-to-apples.
  --margin-s 3.0      excludes takeoff/touchdown ground-effect transients (same as colab_sysid.py).
  crash trim 25 deg   stops 1.5 s before severe roll/pitch (>25 deg, e.g. log25/log80) so
                      crash kinematics never corrupt free-flight dynamics or drag fits.
  pure NumPy + SciPy  runs single-process in < 20 s and < 350 MB RAM without PyTorch/GPU.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning real/laptop/rd_sysid_20261216.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sysid_20261216.py --json-out /tmp/sysid_20261216.json
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt, lfilter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))

import replay_multi_flight_audit as rma  # noqa: E402
from pyulog import ULog  # noqa: E402

G = 9.80665
DEC16_NAMES = ("log17", "log19", "log20", "log25", "log26", "log27")
DEC16_LONG_NAMES = ("log17", "log19", "log20", "log26", "log27")
DEC15_REF_PATH = os.path.join(ROOT, "rl", "sysid_kakute_h7_20261215.json")

ULOG_TOPICS = [
    "vehicle_land_detected",
    "vehicle_status",
    "vehicle_attitude",
    "vehicle_attitude_setpoint",
    "vehicle_local_position",
    "vehicle_local_position_setpoint",
    "trajectory_setpoint",
    "vehicle_angular_velocity",
    "vehicle_torque_setpoint",
    "vehicle_thrust_setpoint",
    "vehicle_acceleration",
    "vehicle_rates_setpoint",
    "actuator_motors",
    "battery_status",
    "hover_thrust_estimate",
    "esc_status",
    "vehicle_imu_status",
    "sensors_status_imu",
    "sensor_gyro_fft",
    "estimator_aid_src_ev_pos",
    "estimator_aid_src_ev_vel",
    "estimator_aid_src_optical_flow",
    "vehicle_optical_flow",
    "distance_sensor",
    "vehicle_visual_odometry",
]


def _proc_vmhwm_mb():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(float(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _quat_to_euler_zyx(q0, q1, q2, q3):
    roll = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    return roll, pitch, yaw


def _interp_finite(t_g, t_s, v_s):
    m = np.isfinite(v_s)
    if not np.any(m):
        return np.zeros_like(t_g)
    return np.interp(t_g, t_s[m], v_s[m])


def _merged_airborne_intervals(land, t_last):
    lt = land["timestamp"] * 1e-6
    lv = land["landed"].astype(bool)
    air = []
    for k in range(len(lt)):
        if not lv[k]:
            t1 = float(lt[k + 1]) if k + 1 < len(lt) else float(t_last)
            if air and abs(air[-1][1] - float(lt[k])) < 1e-3:
                air[-1] = (air[-1][0], t1)
            else:
                air.append((float(lt[k]), t1))
    return air


def _imu_label(dev_id):
    dev_type = (int(dev_id) >> 16) & 0xFF
    if dev_type == 0x26:
        return "ICM42688P"
    if dev_type == 0x6A:
        return "BMI088"
    return "0x%02x" % dev_type


def extract_flight(name, rel_path, dt=0.05, margin_s=3.0):
    """Extract uniform 20 Hz clean airborne arrays + battery, IMU, ESC, and sensor stats."""
    full_path = os.path.join(ROOT, rel_path)
    u = ULog(full_path, ULOG_TOPICS)
    T = {(x.name, x.multi_id): x.data for x in u.data_list}
    t_last = u.last_timestamp * 1e-6
    p = u.initial_parameters

    land = T[("vehicle_land_detected", 0)]
    air = _merged_airborne_intervals(land, t_last)
    if not air:
        raise ValueError("No airborne interval in %s" % name)
    total_air_s = sum(b - a for a, b in air)
    t_a, t_b = max(air, key=lambda ab: ab[1] - ab[0])

    att = T[("vehicle_attitude", 0)]
    t_att = att["timestamp"] * 1e-6
    r_att, p_att, y_att = _quat_to_euler_zyx(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])

    # Trim crash tail (>25 deg roll/pitch) matching rl/colab_sysid.py
    eff_margin = min(margin_s, max(1.0, 0.15 * (t_b - t_a)))
    in_seg = (t_att >= t_a + eff_margin) & (t_att <= t_b - 0.5)
    crash_idx = np.flatnonzero(in_seg & ((np.abs(r_att) > math.radians(25.0)) | (np.abs(p_att) > math.radians(25.0))))
    t_end_clean = t_b - eff_margin
    trimmed_crash = False
    if len(crash_idx) > 0:
        t_crash = float(t_att[crash_idx[0]])
        if t_crash < t_end_clean:
            t_end_clean = max(t_a + eff_margin + 3.0, t_crash - 1.5)
            trimmed_crash = True

    t0 = t_a + eff_margin
    if t_end_clean <= t0 + 1.0:
        t0, t_end_clean = t_a + 0.5, max(t_a + 1.5, t_b - 0.5)
    grid = np.arange(t0, t_end_clean, dt)

    lp = T[("vehicle_local_position", 0)]
    t_lp = lp["timestamp"] * 1e-6
    sp = T.get(("vehicle_local_position_setpoint", 0))
    tsp = T.get(("trajectory_setpoint", 0))
    asp = T[("vehicle_attitude_setpoint", 0)]
    t_asp = asp["timestamp"] * 1e-6
    r_sp, p_sp, y_sp = _quat_to_euler_zyx(asp["q_d[0]"], asp["q_d[1]"], asp["q_d[2]"], asp["q_d[3]"])

    st = T[("vehicle_status", 0)]
    t_st = st["timestamp"] * 1e-6
    nav_idx = np.clip(np.searchsorted(t_st, grid, side="right") - 1, 0, len(t_st) - 1)
    nav_state = st["nav_state"][nav_idx].astype(np.int32)

    x_lp = np.interp(grid, t_lp, lp["x"]).astype(np.float64)
    y_lp = np.interp(grid, t_lp, lp["y"]).astype(np.float64)
    z_lp = np.interp(grid, t_lp, lp["z"]).astype(np.float64)
    vx_lp = np.interp(grid, t_lp, lp["vx"]).astype(np.float64)
    vy_lp = np.interp(grid, t_lp, lp["vy"]).astype(np.float64)
    vz_lp = np.interp(grid, t_lp, lp["vz"]).astype(np.float64)

    if sp is not None and len(sp["timestamp"]) > 5:
        t_sp = sp["timestamp"] * 1e-6
        vel_sp = np.stack([
            _interp_finite(grid, t_sp, sp["vx"]),
            _interp_finite(grid, t_sp, sp["vy"]),
            _interp_finite(grid, t_sp, sp["vz"]),
        ], axis=1)
    else:
        vel_sp = np.zeros((len(grid), 3), dtype=np.float64)

    if tsp is not None and len(tsp["timestamp"]) > 5:
        t_tsp = tsp["timestamp"] * 1e-6
        traj_vel = np.stack([
            _interp_finite(grid, t_tsp, tsp["velocity[0]"]),
            _interp_finite(grid, t_tsp, tsp["velocity[1]"]),
            _interp_finite(grid, t_tsp, tsp["velocity[2]"]),
        ], axis=1)
    else:
        traj_vel = np.zeros((len(grid), 3), dtype=np.float64)

    att_g = np.stack([
        np.interp(grid, t_att, r_att),
        np.interp(grid, t_att, p_att),
        np.interp(grid, t_att, np.unwrap(y_att)),
    ], axis=1)
    att_sp_g = np.stack([
        np.interp(grid, t_asp, r_sp),
        np.interp(grid, t_asp, p_sp),
        np.interp(grid, t_asp, np.unwrap(y_sp)),
    ], axis=1)
    thrust_sp_g = np.interp(grid, t_asp, -asp["thrust_body[2]"])

    # Battery & hover thrust
    bat = T[("battery_status", 0)]
    t_bat = bat["timestamp"] * 1e-6
    v_bat = bat["voltage_v"]
    c_bat = bat["current_a"]
    volt_g = np.interp(grid, t_bat, v_bat)
    curr_g = np.interp(grid, t_bat, c_bat)
    pre_m = (t_bat < t_a - 1.0) & (v_bat > 10.0)
    v_pre = float(np.median(v_bat[pre_m])) if np.any(pre_m) else float(v_bat[0])
    i_pre = float(np.median(c_bat[pre_m])) if np.any(pre_m) else 0.0
    mah_end = float(np.max(bat["discharged_mah"])) if "discharged_mah" in bat else 0.0
    cells = int(bat["cell_count"][0]) if "cell_count" in bat and int(bat["cell_count"][0]) > 0 else 4

    ht = T.get(("hover_thrust_estimate", 0))
    if ht is not None and len(ht["timestamp"]) > 5:
        t_ht = ht["timestamp"] * 1e-6
        ht_val = np.interp(grid, t_ht, ht["hover_thrust"])
        ht_ok = np.interp(grid, t_ht, ht["valid"].astype(np.float64)) > 0.5
    else:
        ht_val = np.zeros(len(grid), dtype=np.float64)
        ht_ok = np.zeros(len(grid), dtype=bool)

    # ESC status (AM32 16 kHz diagnostic)
    esc = T.get(("esc_status", 0))
    esc_stats = None
    if esc is not None and len(esc["timestamp"]) > 20:
        t_esc = esc["timestamp"] * 1e-6
        me = (t_esc >= t0) & (t_esc <= t_end_clean)
        if np.any(me):
            rpms = [float(np.median(esc["esc[%d].esc_rpm" % i][me])) for i in range(4)]
            tmps_start = [float(np.median(esc["esc[%d].esc_temperature" % i][me][:20])) for i in range(4)]
            tmps_max = [float(np.max(esc["esc[%d].esc_temperature" % i][me])) for i in range(4)]
            v0_esc = [float(np.median(esc["esc[%d].esc_voltage" % i][me][:20])) for i in range(4)]
            v1_esc = [float(np.median(esc["esc[%d].esc_voltage" % i][me][-20:])) for i in range(4)]
            cur_esc = [float(np.median(esc["esc[%d].esc_current" % i][me])) for i in range(4)]
            esc_stats = {
                "rpm_med_mean": round(float(np.mean(rpms)), 1),
                "rpm_per_motor": [round(r, 0) for r in rpms],
                "temp_start_max_c": round(max(tmps_start), 1),
                "temp_peak_c": round(max(tmps_max), 1),
                "esc_v_start_mean": round(float(np.mean(v0_esc)), 2),
                "esc_v_end_mean": round(float(np.mean(v1_esc)), 2),
                "esc_v_delta": round(float(np.mean(v1_esc) - np.mean(v0_esc)), 2),
                "esc_curr_sum_med_a": round(float(np.sum(cur_esc)), 2),
            }

    # Dual-IMU vibration metrics (strictly airborne!)
    imu_stats = {}
    ssi = T.get(("sensors_status_imu", 0))
    if ssi is not None and len(ssi["timestamp"]) > 5:
        ts_i = ssi["timestamp"] * 1e-6
        mi = (ts_i >= t0) & (ts_i <= t_end_clean)
        if np.any(mi):
            pa = int(ssi["accel_device_id_primary"][mi][-1])
            pg = int(ssi["gyro_device_id_primary"][mi][-1])
            imu_stats["primary_accel"] = _imu_label(pa)
            imu_stats["primary_gyro"] = _imu_label(pg)
            imu_stats["accel_incons_med_mps2"] = round(float(np.median(ssi["accel_inconsistency_m_s_s[0]"][mi])), 4)
            imu_stats["accel_incons_p95_mps2"] = round(float(np.percentile(ssi["accel_inconsistency_m_s_s[0]"][mi], 95)), 4)
            if "gyro_inconsistency_rad_s[0]" in ssi:
                imu_stats["gyro_incons_med_rads"] = round(float(np.median(ssi["gyro_inconsistency_rad_s[0]"][mi])), 5)
    for mid in (0, 1):
        im = T.get(("vehicle_imu_status", mid))
        if im is None or len(im["timestamp"]) < 5:
            continue
        ti = im["timestamp"] * 1e-6
        mi = (ti >= t0) & (ti <= t_end_clean)
        if not np.any(mi):
            continue
        lbl = _imu_label(im["accel_device_id"][0])
        av = im["accel_vibration_metric"][mi]
        gv = im["gyro_vibration_metric"][mi] if "gyro_vibration_metric" in im else np.zeros_like(av)
        aclip = int(sum(int(im["accel_clipping[%d]" % j][mi][-1] - im["accel_clipping[%d]" % j][mi][0]) for j in range(3)))
        gclip = int(sum(int(im["gyro_clipping[%d]" % j][mi][-1] - im["gyro_clipping[%d]" % j][mi][0]) for j in range(3)))
        imu_stats[lbl] = {
            "accel_vib_med_mps2": round(float(np.median(av)), 3),
            "accel_vib_p95_mps2": round(float(np.percentile(av, 95)), 3),
            "gyro_vib_med_rads": round(float(np.median(gv)), 5),
            "gyro_vib_p95_rads": round(float(np.percentile(gv, 95)), 5),
            "accel_clips": max(0, aclip),
            "gyro_clips": max(0, gclip),
        }
    fft = T.get(("sensor_gyro_fft", 0))
    if fft is not None and len(fft["timestamp"]) > 10:
        tf = fft["timestamp"] * 1e-6
        mf = (tf >= t0) & (tf <= t_end_clean)
        if np.any(mf):
            fx = fft["peak_frequencies_x[0]"][mf]
            fy = fft["peak_frequencies_y[0]"][mf]
            sx = fft["peak_snr_x[0]"][mf]
            f_all = np.concatenate([fx[(fx > 15.0) & np.isfinite(fx)], fy[(fy > 15.0) & np.isfinite(fy)]])
            s_ok = sx[np.isfinite(sx) & (sx > 0.0)]
            if len(f_all):
                imu_stats["gyro_fft_peak_hz_med"] = round(float(np.median(f_all)), 1)
            if len(s_ok):
                imu_stats["gyro_fft_snr_db_med"] = round(float(np.median(s_ok)), 1)

    # MTF-01P (Optical Flow + Rangefinder) & OpenVINS / EV stats
    sensor_stats = {
        "airborne_s": round(float(total_air_s), 1),
        "clean_fit_s": round(float(t_end_clean - t0), 1),
        "trimmed_crash": bool(trimmed_crash),
        "path_flown_m": round(float(np.sum(np.hypot(np.diff(x_lp), np.diff(y_lp)))), 2),
        "max_spd_mps": round(float(np.max(np.hypot(vx_lp, vy_lp))), 2),
        "p95_spd_mps": round(float(np.percentile(np.hypot(vx_lp, vy_lp), 95)), 2),
    }
    aof = T.get(("estimator_aid_src_optical_flow", 0))
    if aof is not None and len(aof["timestamp"]) > 10:
        tf = aof["timestamp"] * 1e-6
        mf = (tf >= t0) & (tf <= t_end_clean)
        if np.any(mf):
            in0, in1 = aof["innovation[0]"][mf], aof["innovation[1]"][mf]
            ok = np.isfinite(in0) & np.isfinite(in1)
            sensor_stats["flow_fused_pct"] = round(float(100.0 * np.mean(aof["fused"][mf])), 2)
            sensor_stats["flow_rej_pct"] = round(float(100.0 * np.mean(aof["innovation_rejected"][mf])), 2)
            if np.any(ok):
                sensor_stats["flow_innov_std_rads"] = round(float(np.sqrt(0.5 * (np.var(in0[ok]) + np.var(in1[ok])))), 4)
                sensor_stats["flow_innov_p95_rads"] = round(float(np.percentile(np.hypot(in0[ok], in1[ok]), 95)), 4)
    vof = T.get(("vehicle_optical_flow", 0))
    if vof is not None and len(vof["timestamp"]) > 10:
        tf = vof["timestamp"] * 1e-6
        mf = (tf >= t0) & (tf <= t_end_clean)
        if np.any(mf):
            qof = vof["quality"][mf]
            sensor_stats["of_qual_med"] = float(np.median(qof))
            sensor_stats["of_qual_p10"] = float(np.percentile(qof, 10))
            sensor_stats["of_rate_hz"] = round(float(1.0 / max(np.median(np.diff(tf[mf])), 1e-4)), 1)
    ds = T.get(("distance_sensor", 0))
    if ds is not None and len(ds["timestamp"]) > 10:
        td = ds["timestamp"] * 1e-6
        md = (td >= t0) & (td <= t_end_clean)
        if np.any(md) and np.sum(md) > 5:
            dd = ds["current_distance"][md]
            d_diff = np.diff(dd)
            sensor_stats["rng_rate_hz"] = round(float(1.0 / max(np.median(np.diff(td[md])), 1e-4)), 1)
            sensor_stats["rng_diff_std_m"] = round(float(np.std(d_diff)), 4)
            sensor_stats["rng_jumps_gt10cm"] = int(np.sum(np.abs(d_diff) > 0.10))
    evp = T.get(("estimator_aid_src_ev_pos", 0))
    if evp is not None and len(evp["timestamp"]) > 10:
        te = evp["timestamp"] * 1e-6
        me = (te >= t0) & (te <= t_end_clean)
        if np.any(me):
            inn = np.hypot(evp["innovation[0]"][me], evp["innovation[1]"][me])
            inn_f = inn[np.isfinite(inn)]
            sensor_stats["ev_pos_fused_pct"] = round(float(100.0 * np.mean(evp["fused"][me])), 2)
            sensor_stats["ev_pos_rej_pct"] = round(float(100.0 * np.mean(evp["innovation_rejected"][me])), 2)
            if len(inn_f):
                sensor_stats["ev_pos_innov_med_m"] = round(float(np.median(inn_f)), 4)
                sensor_stats["ev_pos_innov_p95_m"] = round(float(np.percentile(inn_f, 95)), 4)
            d_ms = (evp["timestamp"][me] - evp["timestamp_sample"][me]) * 1e-3
            sensor_stats["ev_pos_delay_med_ms"] = round(float(np.median(d_ms)), 1)
    evv = T.get(("estimator_aid_src_ev_vel", 0))
    if evv is not None and len(evv["timestamp"]) > 10:
        te = evv["timestamp"] * 1e-6
        me = (te >= t0) & (te <= t_end_clean)
        if np.any(me):
            ix, iy = evv["innovation[0]"][me], evv["innovation[1]"][me]
            ok = np.isfinite(ix) & np.isfinite(iy)
            sensor_stats["ev_vel_fused_pct"] = round(float(100.0 * np.mean(evv["fused"][me])), 2)
            if np.any(ok):
                sensor_stats["ev_vel_innov_rms_mps"] = round(float(np.sqrt(0.5 * np.mean(ix[ok] ** 2 + iy[ok] ** 2))), 4)
    vo = T.get(("vehicle_visual_odometry", 0))
    if vo is not None and len(vo["timestamp"]) > 10:
        tv = vo["timestamp"] * 1e-6
        mv = (tv >= t0) & (tv <= t_end_clean)
        if np.any(mv):
            pok = np.isfinite(vo["position[0]"][mv]) & np.isfinite(vo["position[1]"][mv])
            sensor_stats["vo_pos_finite_pct"] = round(float(100.0 * np.mean(pok)), 2)
            if "quality" in vo:
                q = vo["quality"][mv]
                sensor_stats["vo_q_med"] = float(np.median(q))
                sensor_stats["vo_q_lt50_pct"] = round(float(100.0 * np.mean(q < 50)), 2)
            dtv = np.diff(tv[mv])
            if len(dtv):
                sensor_stats["vo_rate_hz"] = round(float(1.0 / max(np.median(dtv), 1e-4)), 2)
                sensor_stats["vo_max_gap_ms"] = round(float(1e3 * np.max(dtv)), 1)

    # Inner-loop torque->ang_accel lag (lightweight px4_sysid.py equivalent on 200 Hz grid)
    inner_loop = _fit_inner_rate_lag(T, t0, t_end_clean)

    params_sel = {k: float(p[k]) for k in (
        "MPC_XY_VEL_P_ACC", "MPC_XY_VEL_I_ACC", "MPC_XY_VEL_D_ACC", "MPC_ACC_HOR", "MPC_JERK_MAX",
        "MPC_TILTMAX_AIR", "BAT1_A_PER_V", "BAT_V_OFFS_CURR", "EKF2_OF_GATE", "EKF2_OF_N_MIN", "EKF2_OF_N_MAX",
    ) if k in p}

    return {
        "name": name,
        "dt": float(dt),
        "t": grid - t_a,
        "pos": np.stack([x_lp, y_lp, z_lp], axis=1),
        "vel": np.stack([vx_lp, vy_lp, vz_lp], axis=1),
        "vel_sp": vel_sp,
        "traj_vel": traj_vel,
        "att": att_g,
        "att_sp": att_sp_g,
        "thrust_sp": thrust_sp_g,
        "volt": volt_g,
        "curr": curr_g,
        "v_pre": v_pre,
        "i_pre": i_pre,
        "mah_end": mah_end,
        "cells": cells,
        "hover_thrust": ht_val,
        "hover_thrust_ok": ht_ok,
        "nav_state": nav_state,
        "esc_stats": esc_stats,
        "imu_stats": imu_stats,
        "sensor_stats": sensor_stats,
        "inner_loop": inner_loop,
        "params": params_sel,
    }


def _fit_inner_rate_lag(T, t0, t1):
    """Instrumental-variable (IV) roll/pitch torque->ang_accel (K_iv, tau, delay) at 200 Hz (px4_sysid.py method)."""
    av = T.get(("vehicle_angular_velocity", 0))
    ts = T.get(("vehicle_torque_setpoint", 0))
    rs = T.get(("vehicle_rates_setpoint", 0))
    if av is None or ts is None or rs is None or "xyz_derivative[0]" not in av or (t1 - t0) < 15.0:
        return None
    ta = av["timestamp_sample"] * 1e-6
    tt = ts["timestamp"] * 1e-6
    tr = rs["timestamp"] * 1e-6
    g_lo = max(t0 + 1.0, float(ta[0]) + 0.5, float(tt[0]) + 0.5, float(tr[0]) + 0.5)
    g_hi = min(t1 - 1.0, float(ta[-1]) - 0.5, float(tt[-1]) - 0.5, float(tr[-1]) - 0.5)
    if g_hi - g_lo < 10.0:
        return None
    dt_i = 0.005  # 200 Hz
    g = np.arange(g_lo, g_hi, dt_i)
    bf, af = butter(2, 8.0 / (0.5 / dt_i))
    res = {}
    taus = np.arange(0.010, 0.095, 0.005)
    dels = np.arange(0.000, 0.055, 0.005)
    for ax_i, ax_name in ((0, "roll"), (1, "pitch")):
        u = ts["xyz[%d]" % ax_i]
        y = av["xyz_derivative[%d]" % ax_i]
        z_raw = rs[ax_name]
        ug = u[np.clip(np.searchsorted(tt, g, side="right") - 1, 0, len(u) - 1)]
        yg = np.interp(g, ta, y)
        zg = np.gradient(filtfilt(bf, af, np.interp(g, tr, z_raw)), dt_i)
        yf = filtfilt(bf, af, yg)[40:-40]
        zv = zg[40:-40]
        zv = zv - zv.mean()
        if np.std(yf) < 0.05 or np.std(zv) < 0.05:
            continue
        uf_base = filtfilt(bf, af, ug)
        yc = yf - yf.mean()
        y_var = max(float(np.dot(yc, yc)), 1e-12)
        best = None
        for tau in taus:
            a = dt_i / (tau + dt_i)
            xf = lfilter([a], [1.0, -(1.0 - a)], uf_base, zi=[uf_base[0] * (1.0 - a)])[0]
            for d in dels:
                k = int(round(d / dt_i))
                xd = np.concatenate([np.full(k, xf[0]), xf[:len(xf) - k]]) if k else xf
                xc = xd[40:-40]
                xc = xc - xc.mean()
                denom = float(np.dot(zv, xc))
                if abs(denom) < 1e-9:
                    continue
                K = float(np.dot(zv, yc) / denom)
                if K <= 0.0 or K > 800.0:
                    continue
                r = yc - K * xc
                sse = float(np.dot(r, r))
                if best is None or sse < best[0]:
                    best = (sse, tau, d, K)
        if best is not None:
            sse, tau, d, K = best
            r2 = 1.0 - sse / y_var
            res[ax_name] = {"tau_ms": round(tau * 1e3, 1), "d_ms": round(d * 1e3, 1),
                            "K_iv": round(K, 1), "r2": round(r2, 3)}
    return res if res else None


def _shift_np(U, delay_steps):
    T = U.shape[0]
    t_idx = np.clip(np.arange(T, dtype=np.float64) - delay_steps, 0.0, float(T - 1))
    i0 = np.floor(t_idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, T - 1)
    frac = (t_idx - i0)[:, None]
    return U[i0] * (1.0 - frac) + U[i1] * frac


def fit_first_order_np(u_list, y_list, m_list, dt, tau_bounds=(0.02, 1.0), delay_bounds=(0.0, 0.30)):
    """Exact causal discrete exponential 1st-order + pure delay fit via 2D grid + Nelder-Mead."""
    def eval_pair(tau, delay):
        if tau < tau_bounds[0] or tau > tau_bounds[1] or delay < delay_bounds[0] or delay > delay_bounds[1]:
            return 1e9, []
        r = math.exp(-dt / tau)
        a = 1.0 - r
        dsteps = delay / dt
        tot_sq = 0.0
        tot_n = 0.0
        per_f = []
        for U, Y, M in zip(u_list, y_list, m_list):
            T = U.shape[0]
            Ud = _shift_np(U, dsteps)
            P = np.empty_like(Ud)
            for d in range(U.shape[1]):
                P[:, d] = lfilter([a], [1.0, -r], Ud[:, d], zi=[Ud[0, d] * r])[0]
            me = M.copy()
            me[:min(20, T)] = 0.0
            w = float(np.sum(me))
            if w < 1.0:
                per_f.append(0.0)
                continue
            sq = float(np.sum(np.mean((P - Y) ** 2, axis=1) * me))
            tot_sq += sq
            tot_n += w
            per_f.append(math.sqrt(sq / w))
        return tot_sq / max(tot_n, 1.0), per_f

    # Coarse 2D grid search avoids all local minima cleanly
    best_mse, best_p = 1e9, (0.08, 0.10)
    for tau in np.linspace(tau_bounds[0], min(0.5, tau_bounds[1]), 17):
        for delay in np.linspace(delay_bounds[0], delay_bounds[1], 13):
            mse, _ = eval_pair(float(tau), float(delay))
            if mse < best_mse:
                best_mse, best_p = mse, (float(tau), float(delay))
    res = minimize(lambda x: eval_pair(x[0], x[1])[0], list(best_p), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 250})
    tau_b, del_b = float(res.x[0]), float(res.x[1])
    mse_b, per_f = eval_pair(tau_b, del_b)
    raw_sq = raw_n = 0.0
    for U, Y, M in zip(u_list, y_list, m_list):
        me = M.copy()
        me[:min(20, len(me))] = 0.0
        raw_sq += float(np.sum(np.mean((U - Y) ** 2, axis=1) * me))
        raw_n += float(np.sum(me))
    return {
        "tau_s": round(tau_b, 4),
        "delay_s": round(del_b, 4),
        "rms": round(math.sqrt(mse_b), 4),
        "raw_unlagged_rms": round(math.sqrt(raw_sq / max(raw_n, 1.0)), 4),
        "per_flight_rms": [round(x, 4) for x in per_f],
    }


def _sim_cascade_flight(U, V, M, dt, kp, ki, tau, acc, jerk, delay, cdrag, sub=3):
    """Exact 60 Hz (sub=3) PX4 v1.18 cascade rollout matching rl/colab_sysid.py & rl/rlnav/env.py."""
    dts = dt / sub
    a_lean = G * math.tan(math.radians(15.0))
    kv = jerk / max(acc, 1e-3)
    Ud = _shift_np(U, delay / dt)
    ux = Ud[:, 0].tolist()
    uy = Ud[:, 1].tolist()
    vx_t = V[:, 0].tolist()
    vy_t = V[:, 1].tolist()
    mv = M.tolist()
    T = len(ux)
    vx, vy = vx_t[0], vy_t[0]
    vsx, vsy = vx, vy
    asx = asy = Ix = Iy = aax = aay = 0.0
    att_a = min(1.0, dts / max(tau, 1e-3))
    jm = jerk * dts
    hypot = math.hypot
    sq = 0.0
    wn = 0.0
    for k in range(T):
        vcx, vcy = ux[k], uy[k]
        for _ in range(sub):
            adx, ady = (vcx - vsx) * kv, (vcy - vsy) * kv
            an = hypot(adx, ady)
            if an > acc:
                s = acc / an
                adx *= s
                ady *= s
            djx, djy = adx - asx, ady - asy
            jn = hypot(djx, djy)
            if jn > jm:
                s = jm / jn
                djx *= s
                djy *= s
            asx += djx
            asy += djy
            vsx += asx * dts
            vsy += asy * dts
            ex, ey = vsx - vx, vsy - vy
            Ix += ki * ex * dts
            Iy += ki * ey * dts
            In = hypot(Ix, Iy)
            if In > 3.0:
                s = 3.0 / In
                Ix *= s
                Iy *= s
            acx, acy = asx + kp * ex + Ix, asy + kp * ey + Iy
            acn = hypot(acx, acy)
            if acn > a_lean:
                s = a_lean / acn
                acx *= s
                acy *= s
            aax += (acx - aax) * att_a
            aay += (acy - aay) * att_a
            vx += (aax - cdrag * vx) * dts
            vy += (aay - cdrag * vy) * dts
        mk = mv[k]
        if mk > 0.0 and k >= 20:
            dx, dy = vx - vx_t[k], vy - vy_t[k]
            sq += 0.5 * (dx * dx + dy * dy) * mk
            wn += mk
    return sq, wn


def _sim_cascade_windows_vec(Wu, Wv, Wm, dt, kp, ki, tau, acc, jerk, delay, cdrag):
    """Vectorized 20 Hz cascade across all (W, L, 2) windows simultaneously (~30x faster than Python loop)."""
    W, L, _ = Wu.shape
    a_lean = G * math.tan(math.radians(15.0))
    kv = jerk / max(acc, 1e-3)
    att_a = min(1.0, dt / max(tau, 1e-3))
    jm = jerk * dt
    t_idx = np.clip(np.arange(L, dtype=np.float64) - (delay / dt), 0.0, float(L - 1))
    i0 = np.floor(t_idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, L - 1)
    frac = (t_idx - i0)[None, :, None]
    Ud = Wu[:, i0, :] * (1.0 - frac) + Wu[:, i1, :] * frac
    v = Wv[:, 0, :].copy()
    vs = v.copy()
    as_ = np.zeros_like(v)
    I = np.zeros_like(v)
    aa = np.zeros_like(v)
    sq = 0.0
    wn = float(np.sum(Wm[:, 10:]))
    for k in range(L):
        ad = (Ud[:, k, :] - vs) * kv
        an = np.hypot(ad[:, 0], ad[:, 1])[:, None]
        ad *= np.minimum(1.0, acc / np.maximum(an, 1e-9))
        dj = ad - as_
        jn = np.hypot(dj[:, 0], dj[:, 1])[:, None]
        as_ += dj * np.minimum(1.0, jm / np.maximum(jn, 1e-9))
        vs += as_ * dt
        e = vs - v
        I += ki * e * dt
        In = np.hypot(I[:, 0], I[:, 1])[:, None]
        I *= np.minimum(1.0, 3.0 / np.maximum(In, 1e-9))
        ac = as_ + kp * e + I
        acn = np.hypot(ac[:, 0], ac[:, 1])[:, None]
        ac *= np.minimum(1.0, a_lean / np.maximum(acn, 1e-9))
        aa += (ac - aa) * att_a
        v += (aa - cdrag * v) * dt
        if k >= 10:
            d = v - Wv[:, k, :]
            sq += float(np.sum(0.5 * (d[:, 0] ** 2 + d[:, 1] ** 2) * Wm[:, k]))
    return sq / max(wn, 1.0)


def fit_px4_cascade_np(flights, fit_idx, val_idx):
    """Fast vectorized window optimization + exact 60 Hz continuous rollout verification."""
    dt = flights[0]["dt"]
    lo = np.array([0.5, 0.02, 0.04, 0.5, 1.0, 0.00, 0.00])
    hi = np.array([5.0, 3.00, 0.60, 3.5, 12.0, 0.25, 0.60])

    # Build 12 s (240-step) POSCTL windows across fit_idx (identical to rl/colab_sysid.py:530-545)
    win_len, stride = 240, 160
    Wu_l, Wv_l, Wm_l = [], [], []
    for fi in fit_idx:
        f = flights[fi]
        U, V = f["vel_sp"][:, :2], f["vel"][:, :2]
        M = (f["nav_state"] == 2).astype(np.float64)
        for s0 in range(0, max(1, len(U) - win_len + 1), stride):
            s1 = s0 + win_len
            if s1 <= len(U) and float(np.mean(M[s0:s1])) > 0.8:
                Wu_l.append(U[s0:s1])
                Wv_l.append(V[s0:s1])
                Wm_l.append(M[s0:s1])
    Wu = np.stack(Wu_l, axis=0)
    Wv = np.stack(Wv_l, axis=0)
    Wm = np.stack(Wm_l, axis=0)

    def eval_win(prm):
        if np.any(prm < lo) or np.any(prm > hi):
            return 1e9
        return _sim_cascade_windows_vec(Wu, Wv, Wm, dt, *prm)

    def eval_full(prm, indices, sub=3):
        if np.any(prm < lo) or np.any(prm > hi):
            return 1e9
        sq = wn = 0.0
        for fi in indices:
            f = flights[fi]
            m = (f["nav_state"] == 2).astype(np.float64)
            s, w = _sim_cascade_flight(f["vel_sp"][:, :2], f["vel"][:, :2], m, dt, *prm, sub=sub)
            sq += s
            wn += w
        return sq / max(wn, 1.0)

    seeds = [
        np.array([2.23, 0.17, 0.126, 1.91, 11.2, 0.040, 0.23]),
        np.array([1.80, 0.40, 0.15, 1.80, 6.0, 0.040, 0.15]),
        np.array([2.50, 0.25, 0.10, 2.20, 9.0, 0.050, 0.30]),
    ]
    cands = []
    for s in seeds:
        r = minimize(eval_win, s, method="Nelder-Mead",
                     options={"xatol": 5e-3, "fatol": 1e-6, "maxiter": 160})
        cands.append((float(r.fun), np.clip(r.x, lo, hi)))
    cands.sort(key=lambda x: x[0])
    # Rank top 2 on full 60 Hz continuous rollout + brief 60 Hz polish
    best_x = min((c[1] for c in cands[:2]), key=lambda p_: eval_full(p_, fit_idx, sub=3))
    r_fin = minimize(lambda x: eval_full(x, fit_idx, sub=3), best_x, method="Nelder-Mead",
                     options={"xatol": 4e-3, "fatol": 1e-6, "maxiter": 40})
    bp = np.clip(r_fin.x, lo, hi)
    mse_fit = eval_full(bp, fit_idx, sub=3)
    mse_val = eval_full(bp, val_idx, sub=3) if val_idx else mse_fit
    dec15_prm = np.array([2.2339, 0.1738, 0.1263, 1.9077, 11.2378, 0.0395, 0.2345])
    nom_prm = np.array([1.80, 0.40, 0.24, 1.50, 2.00, 0.033, 0.0])
    names = ("kp", "ki", "tau", "acc", "jerk", "delay", "c_drag")
    out = {k: round(float(v), 4) for k, v in zip(names, bp)}
    out["n_windows"] = int(len(Wu))
    out["rms_train_mps"] = round(math.sqrt(mse_fit), 4)
    out["rms_val_mps"] = round(math.sqrt(mse_val), 4)
    out["rms_dec15_ref_on_train_mps"] = round(math.sqrt(eval_full(dec15_prm, fit_idx, sub=3)), 4)
    out["rms_dec15_ref_on_val_mps"] = round(math.sqrt(eval_full(dec15_prm, val_idx, sub=3)), 4) if val_idx else None
    out["rms_env_fc_px4_train_mps"] = round(math.sqrt(eval_full(nom_prm, fit_idx, sub=3)), 4)
    out["per_flight_rms_mps"] = {flights[fi]["name"]: round(math.sqrt(eval_full(bp, [fi], sub=3)), 4)
                                 for fi in range(len(flights))}
    return out


def fit_drag_and_fma_check(flights):
    """Fit raw, body-trim-removed, and integrated 0.5 s F=ma linear/quadratic drag c_d."""
    per_flight = {}
    A_raw, T_raw, V_raw = [], [], []
    A_deb, T_deb, V_deb = [], [], []
    # Also collect 0.5 s integrated F=ma tuples (dv_e, dv_t, v_mean, span) mimicking pos_supervisor.ekf_tilt_dv
    int_dve, int_dvt, int_vm, int_sp = [], [], [], []

    for f in flights:
        dt = f["dt"]
        m = f["nav_state"] == 2
        if np.sum(m) < 60:
            continue
        v = f["vel"][:, :2]
        a = np.gradient(v, dt, axis=0)
        roll, pitch, yaw = f["att"][:, 0], f["att"][:, 1], f["att"][:, 2]
        a_fwd, a_rgt = -G * np.tan(pitch), G * np.tan(roll)
        cy, sy = np.cos(yaw), np.sin(yaw)
        a_tilt = np.stack([cy * a_fwd - sy * a_rgt, sy * a_fwd + cy * a_rgt], axis=1)
        idx = np.flatnonzero(m)
        idx = idx[(idx > 5) & (idx < len(v) - 5)]
        Ai, Ti, Vi = a[idx], a_tilt[idx], v[idx]

        # Estimate constant body-frame hover CG trim bias on near-hover samples (|v| < 0.25 m/s)
        hov = np.hypot(Vi[:, 0], Vi[:, 1]) < 0.25
        if np.sum(hov) >= 20:
            res_n = Ti[hov, 0] - Ai[hov, 0]
            res_e = Ti[hov, 1] - Ai[hov, 1]
            cy_h, sy_h = cy[idx[hov]], sy[idx[hov]]
            bx = float(np.median(cy_h * res_n + sy_h * res_e))
            by = float(np.median(-sy_h * res_n + cy_h * res_e))
        else:
            bx = by = 0.0
        # Subtract body trim bias in NED
        b_ned = np.stack([cy[idx] * bx - sy[idx] * by, sy[idx] * bx + cy[idx] * by], axis=1)
        Ti_deb = Ti - b_ned

        # Per-flight fixed k_g=1 linear drag (raw and trim-removed)
        c1_raw = float(np.dot(Vi.ravel(), (Ti - Ai).ravel()) / max(np.dot(Vi.ravel(), Vi.ravel()), 1e-9))
        c1_deb = float(np.dot(Vi.ravel(), (Ti_deb - Ai).ravel()) / max(np.dot(Vi.ravel(), Vi.ravel()), 1e-9))
        X_f = np.stack([Ti_deb.ravel(), -Vi.ravel()], axis=1)
        b_f, _, _, _ = np.linalg.lstsq(X_f, Ai.ravel(), rcond=None)
        per_flight[f["name"]] = {
            "n_samples": int(len(idx)),
            "body_trim_mps2": [round(bx, 4), round(by, 4)],
            "body_trim_deg": round(math.degrees(math.atan(math.hypot(bx, by) / G)), 2),
            "c_d_raw_kg1_s1": round(c1_raw, 4),
            "c_d_trim_removed_kg1_s1": round(c1_deb, 4),
            "tilt_gain_kg_trim_rem": round(float(b_f[0]), 4),
            "c_d_free_kg_s1": round(float(b_f[1]), 4),
        }
        A_raw.append(Ai)
        T_raw.append(Ti)
        V_raw.append(Vi)
        A_deb.append(Ai)
        T_deb.append(Ti_deb)
        V_deb.append(Vi)

        # Integrated 0.50 s (10-step) window F=ma check matching pos_supervisor.ekf_tilt_dv
        W = int(round(0.50 / dt))
        a_tilt_deb_full = a_tilt - np.stack([cy * bx - sy * by, sy * bx + cy * by], axis=1)
        for k in range(W, len(v) - 1, 2):
            if np.all(m[k - W:k + 1]):
                dve = v[k] - v[k - W]
                dvt = np.trapz(a_tilt_deb_full[k - W:k + 1], dx=dt, axis=0)
                vm = 0.5 * (v[k] + v[k - W])
                int_dve.append(dve)
                int_dvt.append(dvt)
                int_vm.append(vm)
                int_sp.append(W * dt)

    def _pool_stats(As, Ts, Vs):
        A = np.concatenate(As, axis=0)
        AT = np.concatenate(Ts, axis=0)
        V = np.concatenate(Vs, axis=0)
        spd = np.hypot(V[:, 0], V[:, 1])[:, None]
        X_lin = np.stack([AT.ravel(), -V.ravel()], axis=1)
        bl, _, _, _ = np.linalg.lstsq(X_lin, A.ravel(), rcond=None)
        y_d = (AT - A).ravel()
        c1 = float(np.dot(V.ravel(), y_d) / max(np.dot(V.ravel(), V.ravel()), 1e-9))
        X_q = np.stack([V.ravel(), (spd * V).ravel()], axis=1)
        bq, _, _, _ = np.linalg.lstsq(X_q, y_d, rcond=None)
        return {
            "n_samples": int(len(A)),
            "tilt_gain_kg": round(float(bl[0]), 4),
            "c_drag_lin_free_s1": round(float(bl[1]), 4),
            "c_drag_lin_fixed_kg1_s1": round(c1, 4),
            "c_drag_quad_lin_s1": round(float(bq[0]), 4),
            "c_drag_quad_m1": round(float(bq[1]), 4),
            "accel_rms_nodrag_mps2": round(float(np.sqrt(np.mean((A - AT) ** 2))), 4),
            "accel_rms_lin_drag_mps2": round(float(np.sqrt(np.mean((A - (AT - c1 * V)) ** 2))), 4),
            "accel_rms_free_kg_mps2": round(float(np.sqrt(np.mean((A.ravel() - X_lin.dot(bl)) ** 2))), 4),
        }

    # Sweep pos_supervisor drag_cd across 0.5 s integrated F=ma windows
    DVE = np.asarray(int_dve)
    DVT = np.asarray(int_dvt)
    VM = np.asarray(int_vm)
    SP = np.asarray(int_sp)[:, None]
    cd_sweep = []
    for cd in (0.00, 0.08, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        err = np.hypot(DVE[:, 0] - (DVT[:, 0] - cd * VM[:, 0] * SP[:, 0]),
                       DVE[:, 1] - (DVT[:, 1] - cd * VM[:, 1] * SP[:, 0]))
        cd_sweep.append({
            "drag_cd": cd,
            "n_windows": int(len(err)),
            "err_med_mps": round(float(np.median(err)), 4),
            "err_p95_mps": round(float(np.percentile(err, 95)), 4),
            "err_p99_mps": round(float(np.percentile(err, 99)), 4),
            "err_max_mps": round(float(np.max(err)), 4),
            "gt_0p38_count": int(np.sum(err > 0.38)),
            "gt_0p38_pct": round(float(100.0 * np.mean(err > 0.38)), 3),
        })
    return {
        "pooled_raw": _pool_stats(A_raw, T_raw, V_raw),
        "pooled_trim_removed": _pool_stats(A_deb, T_deb, V_deb),
        "per_flight": per_flight,
        "pos_supervisor_0p5s_fma_sweep": cd_sweep,
    }


def fit_battery_hover(flights):
    """Per-flight and pooled battery discharge (V/min, R_int, endurance) + hover_thrust(V) = a/V + b."""
    per_f = {}
    ht_v, ht_u = [], []
    slopes_dec16 = []
    r_ints_dec16 = []
    for f in flights:
        t_min = f["t"] / 60.0
        v, c = f["volt"], f["curr"]
        m = (v > 12.0) & (f["nav_state"] == 2)
        if np.sum(m) < 20:
            m = v > 12.0
        dur_min = float(t_min[m][-1] - t_min[m][0]) if np.sum(m) >= 2 else 0.0
        slope = float(np.polyfit(t_min[m], v[m], 1)[0]) if dur_min >= 0.5 else None
        v_start = float(np.median(v[m][:min(40, int(np.sum(m)))]))
        v_end = float(np.median(v[m][-min(40, int(np.sum(m))):]))
        i_start = float(np.median(c[m][:min(40, int(np.sum(m)))]))
        sag_v = float(f["v_pre"] - v_start)
        di = float(i_start - f["i_pre"])
        r_int = (sag_v / di) if di > 12.0 else None
        ok_ht = m & f["hover_thrust_ok"] & (f["hover_thrust"] > 0.2) & (f["hover_thrust"] < 0.8)
        ht_med = float(np.median(f["hover_thrust"][ok_ht])) if np.any(ok_ht) else None
        if np.any(ok_ht) and f["name"] in DEC16_NAMES:
            ht_v.append(v[ok_ht])
            ht_u.append(f["hover_thrust"][ok_ht])
        if f["name"] in DEC16_LONG_NAMES and slope is not None:
            slopes_dec16.append(slope)
            if r_int is not None:
                r_ints_dec16.append(r_int)
        cells = f["cells"]
        per_f[f["name"]] = {
            "cells": cells,
            "v_pre_v": round(f["v_pre"], 3),
            "v_hover_start_v": round(v_start, 3),
            "v_hover_end_v": round(v_end, 3),
            "v_min_v": round(float(np.min(v[m])), 3),
            "v_min_per_cell_v": round(float(np.min(v[m]) / cells), 3),
            "init_sag_v": round(sag_v, 3),
            "slope_v_per_min": round(slope, 4) if slope is not None else None,
            "curr_med_a": round(float(np.median(c[m])), 2),
            "r_int_ohm": round(r_int, 4) if r_int is not None else None,
            "hover_thrust_med": round(ht_med, 4) if ht_med is not None else None,
            "discharged_mah": round(f["mah_end"], 0),
            "bat1_a_per_v": f["params"].get("BAT1_A_PER_V"),
        }

    ht_model = None
    if ht_v:
        Va, Ua = np.concatenate(ht_v), np.concatenate(ht_u)
        X = np.stack([1.0 / Va, np.ones_like(Va)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(X, Ua, rcond=None)
        a_c, b_c = float(coef[0]), float(coef[1])
        rms = float(np.sqrt(np.mean((Ua - (a_c / Va + b_c)) ** 2)))
        u16 = a_c / 16.0 + b_c
        u144 = a_c / 14.4 + b_c
        ht_model = {
            "a": round(a_c, 4), "b": round(b_c, 4), "rms": round(rms, 4),
            "u_hover_at_16.0V": round(u16, 4), "u_hover_at_14.4V": round(u144, 4),
            "t2w_at_16.0V": round(1.0 / u16, 2), "t2w_at_14.4V": round(1.0 / u144, 2),
        }
    mean_slope = float(np.mean(slopes_dec16)) if slopes_dec16 else -0.30
    v_start_mean = float(np.mean([per_f[n]["v_hover_start_v"] for n in DEC16_LONG_NAMES if n in per_f]))
    t_360 = (14.4 - v_start_mean) / mean_slope if mean_slope < -1e-4 else None
    t_350 = (14.0 - v_start_mean) / mean_slope if mean_slope < -1e-4 else None
    return {
        "per_flight": per_f,
        "dec16_hover_thrust_model": ht_model,
        "dec16_slope_v_per_min_mean": round(mean_slope, 4),
        "dec16_v_hover_start_mean": round(v_start_mean, 3),
        "dec16_r_int_ohm_mean": round(float(np.mean(r_ints_dec16)), 4) if r_ints_dec16 else None,
        "dec16_est_time_to_3p60Vcell_min": round(t_360, 2) if t_360 is not None else None,
        "dec16_est_time_to_3p50Vcell_min": round(t_350, 2) if t_350 is not None else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    with open(DEC15_REF_PATH, "r") as f:
        dec15_ref = json.load(f)

    flights = []
    by_name = {}
    for name, rel, _meta in rma.FLIGHTS:
        fl = extract_flight(name, rel)
        flights.append(fl)
        by_name[name] = fl
        gc.collect()

    dec16 = [by_name[n] for n in DEC16_NAMES]
    dec16_long = [by_name[n] for n in DEC16_LONG_NAMES]
    log13 = [by_name["log13"]]

    # 1. 1st-order + pure delay fits (Dec 16 pooled vs Dec 15 log13)
    def _pack(flist, uk, yk, cols):
        us, ys, ms = [], [], []
        for f in flist:
            us.append(f[uk][:, cols])
            ys.append(f[yk][:, cols])
            ms.append((f["nav_state"] == 2).astype(np.float64))
        return us, ys, ms

    dyn = {
        "dec16_att_rp_1st": fit_first_order_np(*_pack(dec16, "att_sp", "att", slice(0, 2)), 0.05),
        "dec16_vel_xy_from_vel_sp": fit_first_order_np(*_pack(dec16, "vel_sp", "vel", slice(0, 2)), 0.05),
        "dec16_vel_xy_from_traj_sp": fit_first_order_np(*_pack(dec16, "traj_vel", "vel", slice(0, 2)), 0.05),
        "dec16_vel_z_1st": fit_first_order_np(*_pack(dec16, "vel_sp", "vel", slice(2, 3)), 0.05),
        "log13_vel_xy_from_vel_sp": fit_first_order_np(*_pack(log13, "vel_sp", "vel", slice(0, 2)), 0.05),
        "log13_att_rp_1st": fit_first_order_np(*_pack(log13, "att_sp", "att", slice(0, 2)), 0.05),
        "dec16_px4_cascade_cv": fit_px4_cascade_np(dec16_long, [0, 1, 2, 3], [4]),  # train log17,19,20,26 -> val log27
        "dec16_px4_cascade_pooled": fit_px4_cascade_np(dec16_long, [0, 1, 2, 3, 4], []),
        "log13_px4_cascade": fit_px4_cascade_np(log13, [0], []),
    }

    # 2. Real airframe drag & pos_supervisor drag_cd=0.15 cross-check
    drag_dec16 = fit_drag_and_fma_check(dec16)
    drag_all11 = fit_drag_and_fma_check(flights)

    # 3. Battery & hover thrust
    bat_hover = fit_battery_hover(flights)

    # 4. Dual-IMU vibration summary (ICM42688P vs BMI088)
    imu_summary = {f["name"]: f["imu_stats"] for f in flights}
    esc_summary = {f["name"]: f["esc_stats"] for f in flights if f["esc_stats"] is not None}
    inner_summary = {f["name"]: f["inner_loop"] for f in flights if f["inner_loop"] is not None}
    sensor_summary = {f["name"]: f["sensor_stats"] for f in flights}

    elapsed = time.perf_counter() - t_start
    rss_mb = _proc_vmhwm_mb()

    # Concise terminal summary
    print("=== 2026-12-16 11-Flight Real Kakute H7 + 16 kHz AM32 SysID ===")
    print("  Dynamics (Dec 16 6-flight vs Dec 15 ref json):")
    print("    att_rp 1st-ord : tau=%.4fs del=%.4fs rms=%.4f rad  (Dec15 ref: tau=%.4fs del=%.4fs)" % (
        dyn["dec16_att_rp_1st"]["tau_s"], dyn["dec16_att_rp_1st"]["delay_s"], dyn["dec16_att_rp_1st"]["rms"],
        dec15_ref["attitude_rp_1st_order"]["tau_s"], dec15_ref["attitude_rp_1st_order"]["delay_s"]))
    print("    vel_xy (vel_sp): tau=%.4fs del=%.4fs rms=%.4f m/s  (Dec15 ref: tau=%.4fs del=%.4fs; log13 fit: %.4f/%.4f)" % (
        dyn["dec16_vel_xy_from_vel_sp"]["tau_s"], dyn["dec16_vel_xy_from_vel_sp"]["delay_s"],
        dyn["dec16_vel_xy_from_vel_sp"]["rms"],
        dec15_ref["vel_xy_1st_order_from_vel_sp"]["tau_s"], dec15_ref["vel_xy_1st_order_from_vel_sp"]["delay_s"],
        dyn["log13_vel_xy_from_vel_sp"]["tau_s"], dyn["log13_vel_xy_from_vel_sp"]["delay_s"]))
    print("    vel_xy (traj)  : tau=%.4fs del=%.4fs rms=%.4f m/s  (Dec15 ref: tau=%.4fs del=%.4fs)" % (
        dyn["dec16_vel_xy_from_traj_sp"]["tau_s"], dyn["dec16_vel_xy_from_traj_sp"]["delay_s"],
        dyn["dec16_vel_xy_from_traj_sp"]["rms"],
        dec15_ref["vel_xy_1st_order_from_traj_sp"]["tau_s"], dec15_ref["vel_xy_1st_order_from_traj_sp"]["delay_s"]))
    print("    vel_z 1st-ord  : tau=%.4fs del=%.4fs rms=%.4f m/s  (Dec15 ref: tau=%.4fs del=%.4fs)" % (
        dyn["dec16_vel_z_1st"]["tau_s"], dyn["dec16_vel_z_1st"]["delay_s"], dyn["dec16_vel_z_1st"]["rms"],
        dec15_ref["vel_z_1st_order"]["tau_s"], dec15_ref["vel_z_1st_order"]["delay_s"]))
    c_p = dyn["dec16_px4_cascade_pooled"]
    c_cv = dyn["dec16_px4_cascade_cv"]
    c_15 = dec15_ref["px4_cascade_pooled"]
    print("    PX4 cascade Dec16 pooled: kp=%.3f ki=%.3f tau=%.3fs acc=%.2f jerk=%.2f del=%.3fs cd=%.3f rms=%.4f m/s (Dec15 ref on Dec16=%.4f)" % (
        c_p["kp"], c_p["ki"], c_p["tau"], c_p["acc"], c_p["jerk"], c_p["delay"], c_p["c_drag"],
        c_p["rms_train_mps"], c_p["rms_dec15_ref_on_train_mps"]))
    print("    PX4 cascade Dec16 CV    : val(log27)=%.4f m/s (Dec15 ref on log27=%.4f; nominal=%.4f)" % (
        c_cv["rms_val_mps"], c_cv["rms_dec15_ref_on_val_mps"], c_cv["rms_env_fc_px4_train_mps"]))
    print("    PX4 cascade Dec15 ref   : kp=%.3f ki=%.3f tau=%.3fs acc=%.2f jerk=%.2f del=%.3fs cd=%.3f" % (
        c_15["kp"], c_15["ki"], c_15["tau"], c_15["acc"], c_15["jerk"], c_15["delay"], c_15["c_drag"]))

    dr0 = drag_dec16["pooled_raw"]
    dr1 = drag_dec16["pooled_trim_removed"]
    da1 = drag_all11["pooled_trim_removed"]
    print("\n  Airframe Linear Drag c_d (cross-checking pos_supervisor drag_cd=0.15):")
    print("    Dec16 raw        (n=%d): kg=%.4f c_d_free=%.4f c_d(kg=1)=%.4f s^-1 quad=%.4f m^-1 rms=%.4f->%.4f m/s^2" % (
        dr0["n_samples"], dr0["tilt_gain_kg"], dr0["c_drag_lin_free_s1"], dr0["c_drag_lin_fixed_kg1_s1"],
        dr0["c_drag_quad_m1"], dr0["accel_rms_nodrag_mps2"], dr0["accel_rms_lin_drag_mps2"]))
    print("    Dec16 trim-rem   (n=%d): kg=%.4f c_d_free=%.4f c_d(kg=1)=%.4f s^-1 quad=%.4f m^-1 rms=%.4f->%.4f m/s^2" % (
        dr1["n_samples"], dr1["tilt_gain_kg"], dr1["c_drag_lin_free_s1"], dr1["c_drag_lin_fixed_kg1_s1"],
        dr1["c_drag_quad_m1"], dr1["accel_rms_nodrag_mps2"], dr1["accel_rms_lin_drag_mps2"]))
    print("    All-11 trim-rem  (n=%d): kg=%.4f c_d_free=%.4f c_d(kg=1)=%.4f s^-1 (Dec15 ref: kg=%.4f cd_free=%.4f cd_kg1=%.4f)" % (
        da1["n_samples"], da1["tilt_gain_kg"], da1["c_drag_lin_free_s1"], da1["c_drag_lin_fixed_kg1_s1"],
        dec15_ref["aero_drag"]["tilt_gain_kg"], dec15_ref["aero_drag"]["c_drag_lin_free_s1"],
        dec15_ref["aero_drag"]["c_drag_lin_fixed_kg1_s1"]))
    print("    0.5 s F=ma residual sweep (Dec 16, trim-removed):")
    for row in drag_dec16["pos_supervisor_0p5s_fma_sweep"]:
        print("      drag_cd=%.2f -> med=%.4f p95=%.4f p99=%.4f max=%.4f m/s | >0.38: %d (%.3f%%)" % (
            row["drag_cd"], row["err_med_mps"], row["err_p95_mps"], row["err_p99_mps"],
            row["err_max_mps"], row["gt_0p38_count"], row["gt_0p38_pct"]))

    hm = bat_hover["dec16_hover_thrust_model"]
    print("\n  Battery & Hover Thrust (Dec 16 vs Dec 15 ref):")
    print("    Dec16 slope=%.4f V/min (Dec15: %.4f) | R_int=%.4f ohm | to 3.60V/c=%.2f min, 3.50V/c=%.2f min" % (
        bat_hover["dec16_slope_v_per_min_mean"], dec15_ref["battery_hover"]["hover_slope_v_per_min_mean"],
        bat_hover["dec16_r_int_ohm_mean"] or 0.0,
        bat_hover["dec16_est_time_to_3p60Vcell_min"] or 0.0,
        bat_hover["dec16_est_time_to_3p50Vcell_min"] or 0.0))
    if hm:
        print("    u_hover(V) = %.4f/V %+.4f (rms=%.4f) -> 16.0V: %.4f (T/W=%.2f), 14.4V: %.4f (T/W=%.2f)" % (
            hm["a"], hm["b"], hm["rms"], hm["u_hover_at_16.0V"], hm["t2w_at_16.0V"],
            hm["u_hover_at_14.4V"], hm["t2w_at_14.4V"]))

    print("\n  Dual-IMU Airborne Vibration (ICM42688P vs BMI088) & Sensor Summary:")
    for f in flights:
        im = f["imu_stats"]
        s = f["sensor_stats"]
        icm = im.get("ICM42688P", {})
        bmi = im.get("BMI088", {})
        print("    %-6s air=%5.1fs | ICM avib=%4.2f gvib=%.4f | BMI avib=%4.2f gvib=%.4f | OF=%.1f%% std=%.3f | VO q=%s gap=%.0fms" % (
            f["name"], s["airborne_s"],
            icm.get("accel_vib_med_mps2", -1), icm.get("gyro_vib_med_rads", -1),
            bmi.get("accel_vib_med_mps2", -1), bmi.get("gyro_vib_med_rads", -1),
            s.get("flow_fused_pct", -1), s.get("flow_innov_std_rads", -1),
            s.get("vo_q_med", "-"), s.get("vo_max_gap_ms", -1)))

    print("\nDONE in %.2f s | peak RSS %.1f MB" % (elapsed, rss_mb))

    if args.json_out:
        out = {
            "elapsed_s": round(elapsed, 2),
            "peak_rss_mb": rss_mb,
            "dec15_ref_path": "rl/sysid_kakute_h7_20261215.json",
            "dynamics": dyn,
            "drag_dec16": drag_dec16,
            "drag_all11": drag_all11,
            "battery_hover": bat_hover,
            "imu_vibration": imu_summary,
            "esc_am32": esc_summary,
            "inner_loop_rate": inner_summary,
            "sensor_stats": sensor_summary,
        }
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
