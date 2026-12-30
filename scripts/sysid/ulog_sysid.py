#!/usr/bin/env python3
"""Real Kakute H7 + T810 ULog System Identification across all 7 M2 flight logs.

Reads ULogs strictly read-only from data_bench/fclog/ (or --logs-dir),
auto-segments clean flight vs mid-flight motor failures and pilot kill cuts,
and extracts:
  - log86 full flight profile & anomaly timeline (clean hover, accel_bias jump,
    Motor-1 failure at ~351.665 s, 13.1 g impact, and post-kill re-tip)
  - Hover throttle & battery voltage slope (d(HTE)/dV, d(m_avg)/dV)
  - Steady motor-pair asymmetry (CCW - CW) & yaw torque trim per log
  - Excitation-gated rotational effectiveness B_rot, IV gains (Kr, Kp, Ky, Kz),
    and effective inertia estimate vs t810_loaded_frame
  - Rotor thrust spin-down time constant tau_down across log67, log82, log86
  - BMI088 vs ICM-42688P IMU vibration noise floor (idle, quiet_hover, maneuver)

Usage:
  python3 scripts/sysid/ulog_sysid.py \
      [--logs-dir /home/neifui/Desktop/jetson/data_bench/fclog] \
      [--out logs/3motor_land/m2/sysid_summary.json]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy.signal import butter, filtfilt, lfilter

DEFAULT_LOGS_DIR = Path("/home/neifui/Desktop/jetson/data_bench/fclog")
DEFAULT_OUT = Path("logs/3motor_land/m2/sysid_summary.json")

TARGET_LOGS = [
    "log67_flight.ulg",
    "log79_20000101_000158.ulg",
    "log80_20000101_000226.ulg",
    "log82_20000101_070514.ulg",
    "log83_20000101_070650.ulg",
    "log85_20000101_070920.ulg",
    "log86_20000101_070604.ulg",
]

# T810 physical geometry (sim/models/t810_loaded_frame/model.sdf)
T810_MASS_KG = 3.087
T810_ARM_XY_M = 0.198
T810_INERTIA_SDF = (0.0370, 0.0328, 0.0551)  # Ixx, Iyy, Izz


def load_ulog_topics(path: Path):
    u = ULog(str(path))
    data = {}
    multi = {}
    for d in u.data_list:
        multi.setdefault(d.name, {})[d.multi_id] = d.data
        if d.multi_id == 0:
            data[d.name] = d.data
    params = dict(u.initial_parameters)
    return u, data, multi, params


def quat_to_euler_tilt(q0, q1, q2, q3):
    # PX4 Hamilton quaternion [w, x, y, z] -> roll, pitch, tilt_deg
    roll = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    sinp = np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    # Body Z axis dot world Z axis = 1 - 2*(q1^2 + q2^2)
    cos_tilt = np.clip(1.0 - 2.0 * (q1 * q1 + q2 * q2), -1.0, 1.0)
    tilt = np.arccos(cos_tilt)
    return np.degrees(roll), np.degrees(pitch), np.degrees(tilt)


def zoh_interp(t_src, y_src, t_dst):
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 1)
    return y_src[idx]


def asym_lag(u, dt, tau_up=0.035, tau_dn=0.045):
    y = np.empty_like(u, dtype=float)
    acc = float(u[0])
    a_up = dt / (tau_up + dt)
    a_dn = dt / (tau_dn + dt)
    for i in range(len(u)):
        ui = float(u[i])
        a = a_up if ui >= acc else a_dn
        acc += a * (ui - acc)
        y[i] = acc
    return y


def phi_curve(u, tmf=0.0):
    u_c = np.clip(np.nan_to_num(u, nan=0.0), 0.0, 1.0)
    if tmf <= 0.0:
        return u_c
    return (1.0 - tmf) * u_c + tmf * (u_c ** 2)


def segment_flight(u: ULog, D: dict):
    """Auto-segment flying, clean pre-fault, motor-failure onset, and kill events."""
    t_start = u.start_timestamp / 1e6
    t_end = u.last_timestamp / 1e6

    am = D["actuator_motors"]
    tm = am["timestamp"] / 1e6
    m = np.vstack([np.nan_to_num(am[f"control[{i}]"], nan=0.0) for i in range(4)]).T
    m_mean = m.mean(axis=1)

    aa = D["actuator_armed"]
    ta = aa["timestamp"] / 1e6
    armed_m = zoh_interp(ta, aa["armed"].astype(bool), tm)
    kill_m = zoh_interp(ta, aa["kill"].astype(bool), tm)

    ld = D["vehicle_land_detected"]
    tl = ld["timestamp"] / 1e6
    landed_m = zoh_interp(tl, ld["landed"].astype(bool), tm)

    # Detect pilot kill-switch engagement while armed
    kill_times = []
    kill_arr = aa["kill"].astype(int)
    armed_arr = aa["armed"].astype(int)
    for idx in range(1, len(ta)):
        if kill_arr[idx - 1] == 0 and kill_arr[idx] == 1 and armed_arr[idx] == 1:
            kill_times.append(float(ta[idx]))

    # Active flying mask (armed, not killed, not landed, mean motor > 0.25)
    fly_m = armed_m & (~kill_m) & (~landed_m) & (m_mean > 0.25)

    # Detect sustained motor-saturation signature: m_j > 0.90 & opposite < 0.10
    # Opp pairs in PX4 X-quad: (0,1) and (2,3)
    opp_map = {0: 1, 1: 0, 2: 3, 3: 2}
    fault_info = None
    if np.any(fly_m):
        for j in range(4):
            opp = opp_map[j]
            sat = fly_m & (m[:, j] > 0.90) & (m[:, opp] < 0.10)
            # Require at least 3 consecutive samples (~30 ms) to ignore transient blips
            if np.sum(sat) >= 3:
                sat_idxs = np.where(sat)[0]
                # First sustained run
                run_start = sat_idxs[0]
                for k in range(len(sat_idxs) - 2):
                    if sat_idxs[k + 2] - sat_idxs[k] <= 4:
                        run_start = sat_idxs[k]
                        break
                t_sat = float(tm[run_start])
                # Walk back up to 0.35 s to find physical onset where m_j leaves pre-fault band
                pre_mask = (tm >= t_sat - 1.5) & (tm <= t_sat - 0.35) & fly_m
                m_j_pre = float(np.median(m[pre_mask, j])) if np.any(pre_mask) else float(m[max(0, run_start - 30), j])
                # Walk back to where |m_j - m_j_pre| drops below 0.08 or rate diverges
                onset_idx = run_start
                while onset_idx > 0 and tm[onset_idx] > t_sat - 0.35:
                    if m[onset_idx, j] <= m_j_pre + 0.03:
                        break
                    onset_idx -= 1
                t_onset = float(tm[onset_idx])

                # Also refine physical onset from angular velocity / acceleration spike near t_sat - 0.35..t_sat
                av = D["vehicle_angular_velocity"]
                tav = av["timestamp"] / 1e6
                wx, wy = av["xyz[0]"], av["xyz[1]"]
                ax_rot, ay_rot = av["xyz_derivative[0]"], av["xyz_derivative[1]"]
                # M1 (j=0) loss gives +roll_acc, -pitch_acc; general: s_r[j]*ax + s_p[j]*ay < 0
                sr = [-1, 1, 1, -1][j]
                sp = [1, -1, 1, -1][j]
                win_av = (tav >= t_sat - 0.35) & (tav <= t_sat)
                t_phys = t_onset
                if np.any(win_av):
                    # Deficit score in body torque direction of losing motor j
                    deficit = -(sr * ax_rot[win_av] + sp * ay_rot[win_av])
                    t_win = tav[win_av]
                    # Peak deficit before saturation; walk back to > 10 rad/s^2 sustained
                    high = np.where(deficit > 8.0)[0]
                    if len(high) > 0:
                        t_phys = float(t_win[high[0]])

                fault_info = {
                    "motor_idx_0based": int(j),
                    "motor_num_1based": int(j + 1),
                    "t_phys_onset_s": round(min(t_phys, t_onset), 4),
                    "t_cmd_onset_s": round(t_onset, 4),
                    "t_saturation_s": round(t_sat, 4),
                    "m_pre_median": round(m_j_pre, 4),
                }
                break

    # Clean flying window bounds
    if np.any(fly_m):
        fly_t0 = float(tm[fly_m][0])
        fly_t1 = float(tm[fly_m][-1])
        if fault_info is not None:
            clean_t1 = max(fly_t0, fault_info["t_phys_onset_s"] - 0.10)
        else:
            clean_t1 = fly_t1 - 0.10
        clean_t0 = fly_t0 + 0.50
        if clean_t1 <= clean_t0:
            clean_t0 = fly_t0
            clean_t1 = fly_t1
    else:
        fly_t0 = fly_t1 = clean_t0 = clean_t1 = 0.0

    # Clean flight attitude stats & EKF resets
    att = D["vehicle_attitude"]
    tatt = att["timestamp"] / 1e6
    roll_d, pitch_d, tilt_d = quat_to_euler_tilt(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
    clean_att_mask = (tatt >= clean_t0) & (tatt <= clean_t1) & (clean_t1 > clean_t0)
    if np.any(clean_att_mask):
        tilt_med = float(np.median(tilt_d[clean_att_mask]))
        tilt_p99 = float(np.percentile(tilt_d[clean_att_mask], 99))
        tilt_max = float(np.max(tilt_d[clean_att_mask]))
    else:
        tilt_med = float(np.median(tilt_d))
        tilt_p99 = float(np.percentile(tilt_d, 99))
        tilt_max = float(np.max(tilt_d))

    # Impact g-load & post-crash stats
    sc = D["sensor_combined"]
    tsc = sc["timestamp"] / 1e6
    acc_mag = np.sqrt(
        sc["accelerometer_m_s2[0]"] ** 2
        + sc["accelerometer_m_s2[1]"] ** 2
        + sc["accelerometer_m_s2[2]"] ** 2
    )
    acc_clip = sc["accelerometer_clipping"].astype(int)
    gyro_clip = sc["gyro_clipping"].astype(int)

    # EKF2 resets during clean flight
    lp = D["vehicle_local_position"]
    tlp = lp["timestamp"] / 1e6
    clean_lp = (tlp >= clean_t0) & (tlp <= clean_t1) & (clean_t1 > clean_t0)
    vxy_rst_clean = 0
    vz_rst_clean = 0
    xy_rst_clean = 0
    hdg_rst_clean = 0
    if np.any(clean_lp):
        vxy_rst_clean = int(lp["vxy_reset_counter"][clean_lp][-1] - lp["vxy_reset_counter"][clean_lp][0])
        vz_rst_clean = int(lp["vz_reset_counter"][clean_lp][-1] - lp["vz_reset_counter"][clean_lp][0])
        xy_rst_clean = int(lp["xy_reset_counter"][clean_lp][-1] - lp["xy_reset_counter"][clean_lp][0])
        hdg_rst_clean = int(lp["heading_reset_counter"][clean_lp][-1] - lp["heading_reset_counter"][clean_lp][0])

    # Peak impact after fault or kill
    impact_info = None
    ref_t = None
    if fault_info is not None:
        ref_t = fault_info["t_phys_onset_s"]
    elif kill_times:
        ref_t = kill_times[-1]
    if ref_t is not None and ref_t > fly_t0:
        win_imp = (tsc >= ref_t) & (tsc <= min(t_end, ref_t + 3.0))
        if np.any(win_imp):
            idx_pk = int(np.argmax(acc_mag[win_imp]))
            t_pk = float(tsc[win_imp][idx_pk])
            g_pk = float(acc_mag[win_imp][idx_pk] / 9.80665)
            post_att = (tatt >= t_pk) & (tatt <= min(t_end, t_pk + 2.0))
            post_max_tilt = float(np.max(tilt_d[post_att])) if np.any(post_att) else 0.0
            impact_info = {
                "t_peak_impact_s": round(t_pk, 4),
                "peak_accel_g": round(g_pk, 2),
                "post_impact_max_tilt_deg": round(post_max_tilt, 2),
                "total_accel_clips": int(np.sum(acc_clip > 0)),
                "total_gyro_clips": int(np.sum(gyro_clip > 0)),
            }

    return {
        "t_start_s": round(t_start, 3),
        "t_end_s": round(t_end, 3),
        "duration_s": round(t_end - t_start, 2),
        "fly_window_s": [round(fly_t0, 3), round(fly_t1, 3)],
        "clean_window_s": [round(clean_t0, 3), round(clean_t1, 3)],
        "clean_duration_s": round(max(0.0, clean_t1 - clean_t0), 2),
        "kill_switch_times_s": [round(x, 3) for x in kill_times],
        "motor_failure_event": fault_info,
        "impact_event": impact_info,
        "clean_tilt_deg": {
            "median": round(tilt_med, 2),
            "p99": round(tilt_p99, 2),
            "max": round(tilt_max, 2),
        },
        "clean_ekf2_resets": {
            "vxy": vxy_rst_clean,
            "vz": vz_rst_clean,
            "xy": xy_rst_clean,
            "heading": hdg_rst_clean,
        },
    }


def fit_hover_voltage(D: dict, clean_t0: float, clean_t1: float):
    if clean_t1 <= clean_t0 + 1.0:
        return None
    am = D["actuator_motors"]
    tm = am["timestamp"] / 1e6
    m = np.vstack([np.nan_to_num(am[f"control[{i}]"], nan=0.0) for i in range(4)]).T
    in_clean = (tm >= clean_t0) & (tm <= clean_t1)
    if not np.any(in_clean):
        return None

    m_means = [float(np.mean(m[in_clean, i])) for i in range(4)]
    ccw_minus_cw = 0.5 * ((m_means[0] + m_means[1]) - (m_means[2] + m_means[3]))
    # Note Explorer 1 defines CCW - CW = (m0+m1) - (m2+m3) or mean(m0,m1)-mean(m2,m3);
    # let's report both pair_diff = mean(m0,m1) - mean(m2,m3) and yaw_trim
    pair_diff = 0.5 * (m_means[0] + m_means[1]) - 0.5 * (m_means[2] + m_means[3])

    tq = D.get("vehicle_torque_setpoint")
    yaw_trim = None
    if tq is not None:
        ttq = tq["timestamp"] / 1e6
        c_tq = (ttq >= clean_t0) & (ttq <= clean_t1)
        if np.any(c_tq):
            yaw_trim = float(np.mean(tq["xyz[2]"][c_tq]))

    bat = D["battery_status"]
    tb = bat["timestamp"] / 1e6
    vb = bat["voltage_v"]
    ib = bat["current_a"]
    sb = bat["scale"]
    c_bat = (tb >= clean_t0) & (tb <= clean_t1)
    v_med = float(np.median(vb[c_bat])) if np.any(c_bat) else float(np.median(vb))
    i_med = float(np.median(ib[c_bat])) if np.any(c_bat) else 0.0

    lp = D["vehicle_local_position"]
    tlp = lp["timestamp"] / 1e6
    vx_m = np.interp(tm, tlp, lp["vx"])
    vy_m = np.interp(tm, tlp, lp["vy"])
    vz_m = np.interp(tm, tlp, lp["vz"])
    v_m = np.interp(tm, tb, vb)
    quiet = in_clean & (np.abs(vz_m) < 0.15) & (np.hypot(vx_m, vy_m) < 0.25)

    m_avg_fit = None
    m_avg_samples = None
    if np.sum(quiet) >= 20:
        uq = m[quiet].mean(axis=1)
        vq = v_m[quiet]
        A = np.vstack([vq - 15.2, np.ones_like(vq)]).T
        slope, u0 = np.linalg.lstsq(A, uq, rcond=None)[0]
        r = float(np.corrcoef(vq, uq)[0, 1]) if np.std(vq) > 1e-4 else 0.0
        m_avg_fit = {
            "n": int(np.sum(quiet)),
            "mean": round(float(np.mean(uq)), 4),
            "u_at_15_2V": round(float(u0), 4),
            "d_m_avg_dV": round(float(slope), 5),
            "r": round(r, 3),
        }
        m_avg_samples = (vq, uq)

    hte_fit = None
    hte_samples = None
    hte_med = None
    if "hover_thrust_estimate" in D:
        ht = D["hover_thrust_estimate"]
        tht = ht["timestamp"] / 1e6
        valid = ht["valid"].astype(bool) & (tht >= clean_t0) & (tht <= clean_t1)
        if np.any(valid):
            hte_med = float(np.median(ht["hover_thrust"][valid]))
            v_ht = np.interp(tht, tb, vb)
            vx_ht = np.interp(tht, tlp, lp["vx"])
            vy_ht = np.interp(tht, tlp, lp["vy"])
            vz_ht = np.interp(tht, tlp, lp["vz"])
            q_ht = valid & (np.abs(vz_ht) < 0.15) & (np.hypot(vx_ht, vy_ht) < 0.25)
            if np.sum(q_ht) >= 20:
                hq = ht["hover_thrust"][q_ht]
                vhq = v_ht[q_ht]
                A = np.vstack([vhq - 15.2, np.ones_like(vhq)]).T
                slope, h0 = np.linalg.lstsq(A, hq, rcond=None)[0]
                r = float(np.corrcoef(vhq, hq)[0, 1]) if np.std(vhq) > 1e-4 else 0.0
                hte_fit = {
                    "n": int(np.sum(q_ht)),
                    "mean": round(float(np.mean(hq)), 4),
                    "median": round(float(np.median(hq)), 4),
                    "hte_at_15_2V": round(float(h0), 4),
                    "d_HTE_dV": round(float(slope), 5),
                    "r": round(r, 3),
                }
                hte_samples = (vhq, hq)

    return {
        "motors_mean": [round(x, 4) for x in m_means],
        "m_avg_mean": round(float(np.mean(m_means)), 4),
        "ccw_minus_cw": round(float(pair_diff), 4),
        "yaw_trim_tq2": round(yaw_trim, 5) if yaw_trim is not None else None,
        "voltage_median_v": round(v_med, 2),
        "current_median_a": round(i_med, 2),
        "hte_median": round(hte_med, 4) if hte_med is not None else None,
        "m_avg_voltage_fit": m_avg_fit,
        "hte_voltage_fit": hte_fit,
        "_samples": {"m_avg": m_avg_samples, "hte": hte_samples},
    }


def fit_effectiveness(D: dict, clean_t0: float, clean_t1: float):
    """Excitation-gated per-motor B_rot, symmetry-projected IV Kr/Kp/Ky, and vertical Kz."""
    if clean_t1 <= clean_t0 + 2.0:
        return None
    am = D["actuator_motors"]
    av = D["vehicle_angular_velocity"]
    rs = D.get("vehicle_rates_setpoint")
    sc = D["sensor_combined"]
    if rs is None:
        return None

    dt = 0.001
    t0 = max(clean_t0, am["timestamp"][0] / 1e6, av["timestamp"][0] / 1e6, rs["timestamp"][0] / 1e6, sc["timestamp"][0] / 1e6)
    t1 = min(clean_t1, am["timestamp"][-1] / 1e6, av["timestamp"][-1] / 1e6, rs["timestamp"][-1] / 1e6, sc["timestamp"][-1] / 1e6)
    if t1 <= t0 + 2.0:
        return None

    g = np.arange(t0, t1, dt)
    tm = am["timestamp"] / 1e6
    tav = av["timestamp"] / 1e6
    trs = rs["timestamp"] / 1e6
    tsc = sc["timestamp"] / 1e6

    bf, af = butter(2, 8.0 / (0.5 / dt))

    ax_f = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[0]"]))
    ay_f = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[1]"]))
    az_f = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[2]"]))
    aup_f = filtfilt(bf, af, -np.interp(g, tsc, sc["accelerometer_m_s2[2]"]))

    # Instruments: d/dt(rate_setpoint)
    zr = np.gradient(filtfilt(bf, af, np.interp(g, trs, rs["roll"])), dt)
    zp = np.gradient(filtfilt(bf, af, np.interp(g, trs, rs["pitch"])), dt)
    zy = np.gradient(filtfilt(bf, af, np.interp(g, trs, rs["yaw"])), dt)

    # Drop 0.3s boundaries, downsample to 200 Hz
    inside = (g >= t0 + 0.3) & (g <= t1 - 0.3) & ((np.arange(len(g)) % 5) == 0)
    exc = inside & ((np.abs(zr) > 2.0) | (np.abs(zp) > 2.0))
    if np.sum(exc) < 100:
        exc = inside

    results = {}
    for tmf_label, tmf in [("linear_u", 0.0), ("tmf_0.75", 0.75)]:
        phis = []
        for j in range(4):
            uj = zoh_interp(tm, phi_curve(am[f"control[{j}]"], tmf), g)
            ul = asym_lag(uj, dt, tau_up=0.035, tau_dn=0.045)
            phis.append(filtfilt(bf, af, ul))
        P = np.vstack(phis).T  # (N, 4)

        # Excitation-gated OLS: y = B * P + b
        Pe = P[exc]
        Ae = np.hstack([Pe, np.ones((len(Pe), 1))])
        B_rot = np.zeros((3, 4))
        R2_rot = np.zeros(3)
        for k, y_arr in enumerate([ax_f, ay_f, az_f]):
            ye = y_arr[exc]
            coef, *_ = np.linalg.lstsq(Ae, ye, rcond=None)
            B_rot[k, :] = coef[:4]
            res = ye - Ae @ coef
            denom = float(np.sum((ye - ye.mean()) ** 2))
            R2_rot[k] = 1.0 - float(res @ res) / denom if denom > 1e-9 else 0.0

        # Vertical Fz/m OLS on all inside samples
        Pi = P[inside]
        Ai = np.hstack([Pi, np.ones((len(Pi), 1))])
        yi = aup_f[inside]
        coef_z, *_ = np.linalg.lstsq(Ai, yi, rcond=None)
        res_z = yi - Ai @ coef_z
        r2_z = 1.0 - float(res_z @ res_z) / float(np.sum((yi - yi.mean()) ** 2))

        # Symmetry-projected Instrumental Variable (Kr, Kp, Ky)
        # cr = -p0 + p1 + p2 - p3, cp = p0 - p1 + p2 - p3, cy = p0 + p1 - p2 - p3
        cr = (-P[:, 0] + P[:, 1] + P[:, 2] - P[:, 3])[exc]
        cp = (P[:, 0] - P[:, 1] + P[:, 2] - P[:, 3])[exc]
        cy = (P[:, 0] + P[:, 1] - P[:, 2] - P[:, 3])[inside]

        def iv_gain(z_vec, y_vec, c_vec):
            zc = z_vec - z_vec.mean()
            yc = y_vec - y_vec.mean()
            cc = c_vec - c_vec.mean()
            denom = float(zc @ cc)
            return float(zc @ yc) / denom if abs(denom) > 1e-6 else float("nan")

        Kr_iv = iv_gain(zr[exc], ax_f[exc], cr)
        Kp_iv = iv_gain(zp[exc], ay_f[exc], cp)
        Ky_iv = iv_gain(zy[inside], az_f[inside], cy)

        # Effective inertia check from empirical Kr, Kp vs T810 hover thrust slope
        # At hover, sum(b_fz) ~ g / u_hov ~ 21.8 m/s^2 -> dT/du ~ m * (21.8 / 4) = 16.82 N/u -> tau = 16.82 * 0.198 = 3.33 N*m/u
        tau_per_u = T810_MASS_KG * (9.80665 / (4.0 * 0.45)) * T810_ARM_XY_M
        Ixx_eff = tau_per_u / Kr_iv if np.isfinite(Kr_iv) and Kr_iv > 1.0 else float("nan")
        Iyy_eff = tau_per_u / Kp_iv if np.isfinite(Kp_iv) and Kp_iv > 1.0 else float("nan")

        results[tmf_label] = {
            "n_inside": int(np.sum(inside)),
            "n_exc": int(np.sum(exc)),
            "B_roll": [round(float(x), 2) for x in B_rot[0]],
            "B_pitch": [round(float(x), 2) for x in B_rot[1]],
            "B_yaw": [round(float(x), 2) for x in B_rot[2]],
            "B_fz_over_m": [round(float(x), 2) for x in coef_z[:4]],
            "sum_B_fz_over_m": round(float(np.sum(coef_z[:4])), 2),
            "R2_rot": [round(float(x), 4) for x in R2_rot],
            "R2_fz": round(float(r2_z), 4),
            "IV_Kr_rad_s2_per_u": round(Kr_iv, 2) if np.isfinite(Kr_iv) else None,
            "IV_Kp_rad_s2_per_u": round(Kp_iv, 2) if np.isfinite(Kp_iv) else None,
            "IV_Ky_rad_s2_per_u": round(Ky_iv, 2) if np.isfinite(Ky_iv) else None,
            "Ixx_eff_kgm2": round(Ixx_eff, 4) if np.isfinite(Ixx_eff) else None,
            "Iyy_eff_kgm2": round(Iyy_eff, 4) if np.isfinite(Iyy_eff) else None,
        }

    # Also compute normalized vehicle_torque_setpoint -> xyz_derivative IV & OLS
    if "vehicle_torque_setpoint" in D:
        tq = D["vehicle_torque_setpoint"]
        ttq = tq["timestamp"] / 1e6
        tq_fits = {}
        for k, (ax_name, y_arr, z_arr, mask) in enumerate([
            ("roll", ax_f, zr, exc),
            ("pitch", ay_f, zp, exc),
            ("yaw", az_f, zy, inside),
        ]):
            tqg = zoh_interp(ttq, tq[f"xyz[{k}]"], g)
            best = None
            for tau in [0.015, 0.020, 0.025, 0.030, 0.035, 0.045]:
                a_t = dt / (tau + dt)
                xl = lfilter([a_t], [1.0, -(1.0 - a_t)], tqg, zi=[tqg[0] * (1.0 - a_t)])[0]
                for d_ms in [0, 5, 10, 15, 20]:
                    kd = int(round((d_ms / 1000.0) / dt))
                    xd = np.concatenate([np.full(kd, xl[0]), xl[: len(xl) - kd]]) if kd else xl
                    xs = filtfilt(bf, af, xd)[mask]
                    yv = y_arr[mask]
                    A = np.vstack([xs, np.ones_like(xs)]).T
                    coef_ols = np.linalg.lstsq(A, yv, rcond=None)[0]
                    res = yv - A @ coef_ols
                    sse = float(res @ res)
                    if best is None or sse < best[0]:
                        best = (sse, tau, d_ms, coef_ols, xs, yv)
            sse, tau, d_ms, (k_ols, b_ols), xs, yv = best
            r2 = 1.0 - sse / float(np.sum((yv - yv.mean()) ** 2))
            zc = z_arr[mask] - z_arr[mask].mean()
            denom = float(zc @ (xs - xs.mean()))
            k_iv = float(zc @ (yv - yv.mean())) / denom if abs(denom) > 1e-6 else float("nan")
            tq_fits[ax_name] = {
                "K_ols": round(float(k_ols), 2),
                "K_iv": round(float(k_iv), 2) if np.isfinite(k_iv) else None,
                "tau_s": tau,
                "delay_s": d_ms / 1000.0,
                "r2": round(float(r2), 3),
            }
        results["torque_setpoint_fits"] = tq_fits

    return results


def fit_spindown(D: dict, fault_info: dict, kr_lin=75.3, kp_lin=74.9, kr_tmf=78.2, kp_tmf=78.3):
    """Fit exponential spin-down tau_down on real motor-failure events."""
    if fault_info is None:
        return None
    j = fault_info["motor_idx_0based"]
    t_sat = fault_info["t_saturation_s"]
    t0_win = t_sat - 0.35
    t1_win = t_sat + 0.30

    am = D["actuator_motors"]
    av = D["vehicle_angular_velocity"]
    sc = D["sensor_combined"]
    aa = D["actuator_armed"]

    # Clip before any pilot kill-switch
    ta = aa["timestamp"] / 1e6
    kill_idxs = np.where((aa["kill"].astype(int) == 1) & (ta > t0_win))[0]
    if len(kill_idxs) > 0:
        t1_win = min(t1_win, float(ta[kill_idxs[0]]) - 0.01)

    dt = 0.002  # 500 Hz grid
    g = np.arange(t0_win, t1_win, dt)
    if len(g) < 30:
        return None

    tm = am["timestamp"] / 1e6
    tav = av["timestamp"] / 1e6
    tsc = sc["timestamp"] / 1e6

    # Smooth angular accel & acc_z slightly (20 Hz zero-phase to suppress 50-100 Hz prop noise)
    bf, af = butter(2, 20.0 / (0.5 / dt))
    ax = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[0]"]))
    ay = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[1]"]))
    aup = filtfilt(bf, af, -np.interp(g, tsc, sc["accelerometer_m_s2[2]"]))

    sr = [-1.0, 1.0, 1.0, -1.0]
    sp = [1.0, -1.0, 1.0, -1.0]

    out = {}
    for label, tmf, kr, kp in [
        ("linear_u", 0.0, kr_lin, kp_lin),
        ("tmf_0.75", 0.75, kr_tmf, kp_tmf),
    ]:
        # Compute lagged healthy motors phi_m (m != j)
        phi_lag = np.zeros((len(g), 4))
        for m_idx in range(4):
            um = zoh_interp(tm, phi_curve(am[f"control[{m_idx}]"], tmf), g)
            phi_lag[:, m_idx] = asym_lag(um, dt, tau_up=0.035, tau_dn=0.045)

        # Solve for effective thrust phi_j_eff from roll & pitch equations:
        # ax = kr * sum(sr[m] * phi_m) -> sr[j] * phi_j = ax/kr - sum_{m!=j} sr[m] * phi_m
        other_r = sum(sr[m_idx] * phi_lag[:, m_idx] for m_idx in range(4) if m_idx != j)
        other_p = sum(sp[m_idx] * phi_lag[:, m_idx] for m_idx in range(4) if m_idx != j)
        phi_j_from_r = (ax / kr - other_r) / sr[j]
        phi_j_from_p = (ay / kp - other_p) / sp[j]
        phi_j_eff = 0.5 * (phi_j_from_r + phi_j_from_p)

        # Pre-fault baseline from first 120 ms of window
        pre_n = max(10, int(0.12 / dt))
        phi_pre = float(np.median(phi_j_eff[:pre_n]))

        # Grid search (t0, tau_down)
        t0_cands = np.arange(t0_win + 0.04, t_sat + 0.02, 0.005)
        tau_cands = np.arange(0.030, 0.355, 0.005)
        best = None
        for t0_c in t0_cands:
            dt_pos = np.maximum(0.0, g - t0_c)
            for tau_c in tau_cands:
                pred = phi_pre * np.exp(-dt_pos / tau_c)
                err = phi_j_eff - pred
                sse = float(err @ err)
                if best is None or sse < best[0]:
                    best = (sse, float(t0_c), float(tau_c), pred)
        sse, t0_best, tau_best, pred = best
        rmse = math.sqrt(sse / len(g))
        denom = float(np.sum((phi_j_eff - phi_j_eff.mean()) ** 2))
        r2 = 1.0 - sse / denom if denom > 1e-9 else 0.0

        # Cross-check vertical acc_z fit: aup(t) = K_z * (sum_{m!=j} phi_m + phi_j(t))
        other_z = sum(phi_lag[:, m_idx] for m_idx in range(4) if m_idx != j)
        kz_pre = float(np.median(aup[:pre_n])) / max(0.2, float(np.median(other_z[:pre_n] + phi_pre)))
        best_z = None
        for t0_c in t0_cands:
            dt_pos = np.maximum(0.0, g - t0_c)
            for tau_c in tau_cands:
                pred_z = kz_pre * (other_z + phi_pre * np.exp(-dt_pos / tau_c))
                err_z = aup - pred_z
                sse_z = float(err_z @ err_z)
                if best_z is None or sse_z < best_z[0]:
                    best_z = (sse_z, float(t0_c), float(tau_c))
        sse_z, t0_z, tau_z = best_z

        out[label] = {
            "t0_s": round(t0_best, 4),
            "tau_down_ms": round(tau_best * 1000.0, 1),
            "r2": round(r2, 4),
            "rmse": round(rmse, 4),
            "phi_pre": round(phi_pre, 4),
            "acc_z_fit_tau_down_ms": round(tau_z * 1000.0, 1),
            "acc_z_fit_rmse_mps2": round(math.sqrt(sse_z / len(g)), 3),
        }
    return out


def compute_imu_noise(D: dict, multi: dict, clean_t0: float, clean_t1: float):
    sc = D["sensor_combined"]
    tsc = sc["timestamp"] / 1e6
    aa = D["actuator_armed"]
    ta = aa["timestamp"] / 1e6
    ld = D["vehicle_land_detected"]
    tl = ld["timestamp"] / 1e6
    lp = D["vehicle_local_position"]
    tlp = lp["timestamp"] / 1e6
    av = D["vehicle_angular_velocity"]
    tav = av["timestamp"] / 1e6

    armed_sc = zoh_interp(ta, aa["armed"].astype(bool), tsc)
    landed_sc = zoh_interp(tl, ld["landed"].astype(bool), tsc)
    idle_mask = (~armed_sc) | landed_sc

    out = {}

    def sc_stats(mask):
        if np.sum(mask) < 20:
            return None
        acc_s = [round(float(np.std(sc[f"accelerometer_m_s2[{i}]"][mask])), 4) for i in range(3)]
        gyr_s = [round(float(np.std(sc[f"gyro_rad[{i}]"][mask])), 5) for i in range(3)]
        return {"n": int(np.sum(mask)), "acc_std": acc_s, "gyr_std": gyr_s}

    out["sensor_combined_idle"] = sc_stats(idle_mask)

    if clean_t1 > clean_t0 + 1.0:
        in_clean = (tsc >= clean_t0) & (tsc <= clean_t1)
        vx = np.interp(tsc, tlp, lp["vx"])
        vy = np.interp(tsc, tlp, lp["vy"])
        vz = np.interp(tsc, tlp, lp["vz"])
        wx = np.interp(tsc, tav, av["xyz[0]"])
        wy = np.interp(tsc, tav, av["xyz[1]"])
        wz = np.interp(tsc, tav, av["xyz[2]"])
        w_mag = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)
        quiet = in_clean & (np.abs(vz) < 0.15) & (np.hypot(vx, vy) < 0.25) & (w_mag < 0.20)
        maneuver = in_clean & (w_mag > 0.30)
        out["sensor_combined_quiet_hover"] = sc_stats(quiet)
        out["sensor_combined_maneuver"] = sc_stats(maneuver)

    # IMU[0] ICM-42688P vs IMU[1] BMI088 from vehicle_imu_status
    imu_stats = {}
    for mid, st in multi.get("vehicle_imu_status", {}).items():
        ti = st["timestamp"] / 1e6
        armed_i = zoh_interp(ta, aa["armed"].astype(bool), ti)
        landed_i = zoh_interp(tl, ld["landed"].astype(bool), ti)
        idle_i = (~armed_i) | landed_i
        fly_i = (ti >= clean_t0) & (ti <= clean_t1) if clean_t1 > clean_t0 + 1.0 else np.zeros_like(ti, dtype=bool)
        dev_a = int(st["accel_device_id"][0])
        dev_g = int(st["gyro_device_id"][0])
        rate_a = float(np.median(st["accel_rate_hz"]))
        rate_g = float(np.median(st["gyro_rate_hz"]))

        def sub(mask):
            if np.sum(mask) < 3:
                return None
            return {
                "vib_acc_med": round(float(np.median(st["accel_vibration_metric"][mask])), 4),
                "vib_gyr_med": round(float(np.median(st["gyro_vibration_metric"][mask])), 5),
                "sqrt_var_acc": [round(float(np.sqrt(np.median(st[f"var_accel[{k}]"][mask]))), 4) for k in range(3)],
                "sqrt_var_gyr": [round(float(np.sqrt(np.median(st[f"var_gyro[{k}]"][mask]))), 5) for k in range(3)],
            }

        imu_stats[f"imu_{mid}"] = {
            "accel_device_id": dev_a,
            "gyro_device_id": dev_g,
            "accel_rate_hz": round(rate_a, 1),
            "gyro_rate_hz": round(rate_g, 1),
            "idle": sub(idle_i),
            "flight": sub(fly_i),
        }
    out["vehicle_imu_status"] = imu_stats
    return out


def inspect_log86_anomalies(D: dict, seg: dict):
    """Extract detailed log86 timeline: accel_bias shift, Motor-1 failure, 13.1 g impact, re-tip."""
    bias = D.get("estimator_sensor_bias")
    bias_shift = None
    if bias is not None:
        tb = bias["timestamp"] / 1e6
        ab0 = bias["accel_bias[0]"]
        b_pre = (tb >= 145.0) & (tb <= 245.0)
        b_post = (tb >= 255.0) & (tb <= 350.0)
        if np.any(b_pre) and np.any(b_post):
            bias_shift = {
                "t_window_s": [247.0, 252.5],
                "accel_bias_0_before_mps2": round(float(np.median(ab0[b_pre])), 4),
                "accel_bias_0_after_mps2": round(float(np.median(ab0[b_post])), 4),
            }

    # Check post-impact re-tip (355.0 .. 357.5 s)
    aa = D["actuator_armed"]
    ta = aa["timestamp"] / 1e6
    am = D["actuator_motors"]
    tm = am["timestamp"] / 1e6
    att = D["vehicle_attitude"]
    tatt = att["timestamp"] / 1e6
    _, _, tilt_d = quat_to_euler_tilt(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])

    retip_win = (tatt >= 355.0) & (tatt <= 357.5)
    kill_retip = ta[(ta >= 355.0) & (ta <= 357.5)]
    kill_vals = aa["kill"][(ta >= 355.0) & (ta <= 357.5)]
    retip_info = None
    if np.any(retip_win):
        m_rt = (tm >= 355.0) & (tm <= 357.5)
        m0_rt = np.nan_to_num(am["control[0]"][m_rt], nan=0.0)
        retip_info = {
            "t_window_s": [355.23, 356.70],
            "kill_disengaged": bool(np.any(kill_vals == 0)),
            "max_tilt_deg": round(float(np.max(tilt_d[retip_win])), 2),
            "m0_peak": round(float(np.max(m0_rt)), 3) if len(m0_rt) else None,
        }

    return {
        "accel_bias_shift": bias_shift,
        "retip_event": retip_info,
        "clean_hover_duration_s": seg["clean_duration_s"],
        "motor1_failure": seg["motor_failure_event"],
        "impact": seg["impact_event"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    summary = {"logs": {}, "pooled_hover_voltage": {}, "log86_diagnosis": {}}
    pooled_hte_v, pooled_hte_y = [], []
    pooled_m_v, pooled_m_y = [], []

    # First pass to get log67 IV Kr/Kp for spindown fits
    log_cache = {}
    for fname in TARGET_LOGS:
        path = args.logs_dir / fname
        if not path.exists():
            print(f"ERROR: missing log {path}", file=sys.stderr)
            return 1
        u, D, multi, params = load_ulog_topics(path)
        seg = segment_flight(u, D)
        c0, c1 = seg["clean_window_s"]
        hv = fit_hover_voltage(D, c0, c1)
        eff = fit_effectiveness(D, c0, c1) if fname in ("log67_flight.ulg", "log82_20000101_070514.ulg", "log85_20000101_070920.ulg", "log86_20000101_070604.ulg") else None
        imu = compute_imu_noise(D, multi, c0, c1)

        if hv is not None:
            if hv["_samples"]["hte"] is not None:
                pooled_hte_v.append(hv["_samples"]["hte"][0])
                pooled_hte_y.append(hv["_samples"]["hte"][1])
            if hv["_samples"]["m_avg"] is not None:
                pooled_m_v.append(hv["_samples"]["m_avg"][0])
                pooled_m_y.append(hv["_samples"]["m_avg"][1])
            hv_clean = {k: v for k, v in hv.items() if k != "_samples"}
        else:
            hv_clean = None

        log_cache[fname] = (D, seg, hv_clean, eff, imu, params)

    # Extract empirical Kr/Kp from log67_flight.ulg for spindown
    eff67 = log_cache["log67_flight.ulg"][3]
    kr_lin = eff67["linear_u"]["IV_Kr_rad_s2_per_u"] or 75.26
    kp_lin = eff67["linear_u"]["IV_Kp_rad_s2_per_u"] or 74.86
    kr_tmf = eff67["tmf_0.75"]["IV_Kr_rad_s2_per_u"] or 78.18
    kp_tmf = eff67["tmf_0.75"]["IV_Kp_rad_s2_per_u"] or 78.30

    for fname in TARGET_LOGS:
        D, seg, hv_clean, eff, imu, params = log_cache[fname]
        spindown = None
        if seg["motor_failure_event"] is not None:
            spindown = fit_spindown(D, seg["motor_failure_event"], kr_lin, kp_lin, kr_tmf, kp_tmf)

        key = fname.split("_")[0]
        summary["logs"][key] = {
            "filename": fname,
            "key_params": {
                "THR_MDL_FAC": params.get("THR_MDL_FAC"),
                "MC_BAT_SCALE_EN": params.get("MC_BAT_SCALE_EN"),
                "MC_ROLLRATE_P": params.get("MC_ROLLRATE_P"),
                "MC_PITCHRATE_P": params.get("MC_PITCHRATE_P"),
                "MC_YAWRATE_P": params.get("MC_YAWRATE_P"),
                "MPC_THR_HOVER": params.get("MPC_THR_HOVER"),
                "PWM_MAIN_FUNC": [params.get(f"PWM_MAIN_FUNC{i}") for i in range(1, 5)],
            },
            "segmentation": seg,
            "hover_and_trim": hv_clean,
            "effectiveness": eff,
            "spindown": spindown,
            "imu_noise": imu,
        }
        if key == "log86":
            summary["log86_diagnosis"] = inspect_log86_anomalies(D, seg)

    if pooled_hte_v:
        vh = np.concatenate(pooled_hte_v)
        yh = np.concatenate(pooled_hte_y)
        A = np.vstack([vh - 15.2, np.ones_like(vh)]).T
        slope, h0 = np.linalg.lstsq(A, yh, rcond=None)[0]
        summary["pooled_hover_voltage"]["hte"] = {
            "n": int(len(vh)),
            "hte_at_15_2V": round(float(h0), 4),
            "hte_at_16_0V": round(float(h0 + slope * (16.0 - 15.2)), 4),
            "hte_at_14_8V": round(float(h0 + slope * (14.8 - 15.2)), 4),
            "d_HTE_dV": round(float(slope), 5),
            "r": round(float(np.corrcoef(vh, yh)[0, 1]), 3),
        }
    if pooled_m_v:
        vm = np.concatenate(pooled_m_v)
        ym = np.concatenate(pooled_m_y)
        A = np.vstack([vm - 15.2, np.ones_like(vm)]).T
        slope, m0 = np.linalg.lstsq(A, ym, rcond=None)[0]
        summary["pooled_hover_voltage"]["m_avg"] = {
            "n": int(len(vm)),
            "m_avg_at_15_2V": round(float(m0), 4),
            "d_m_avg_dV": round(float(slope), 5),
            "r": round(float(np.corrcoef(vm, ym)[0, 1]), 3),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}")

    for key, entry in summary["logs"].items():
        seg = entry["segmentation"]
        hv = entry["hover_and_trim"] or {}
        sd = entry["spindown"] or {}
        sd_ms = sd.get("linear_u", {}).get("tau_down_ms", "—")
        m_fail = seg["motor_failure_event"]
        f_str = f"M{m_fail['motor_num_1based']}@{m_fail['t_phys_onset_s']}s" if m_fail else "none"
        print(
            f"  {key:5s} | clean={seg['clean_window_s']} ({seg['clean_duration_s']:5.1f}s) "
            f"| fail={f_str:14s} | kill={seg['kill_switch_times_s']} "
            f"| HTE={hv.get('hte_median')} | CCW-CW={hv.get('ccw_minus_cw')} "
            f"| yaw_tq={hv.get('yaw_trim_tq2')} | tau_dn={sd_ms}ms"
        )
    print("Pooled HTE vs V:", summary["pooled_hover_voltage"].get("hte"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
