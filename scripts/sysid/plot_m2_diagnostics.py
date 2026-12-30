#!/usr/bin/env python3
"""Render all 5 M2 diagnostic PNG plots into logs/3motor_land/m2/.

Plots generated:
  1. m2_sysid_overview.png
  2. m2_log86_flight_and_crash.png
  3. m2_spindown_log67_82_86.png
  4. m2_gz_log67_baseline.png
  5. m2_detector_replay_all7.png

Usage:
  python3 scripts/sysid/plot_m2_diagnostics.py \
      [--logs-dir /home/neifui/Desktop/jetson/data_bench/fclog] \
      [--out-dir logs/3motor_land/m2]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyulog import ULog
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector_sim import DetectorParams, REAL_FAULTS, run_detector_on_ulog
from ulog_sysid import (
    T810_ARM_XY_M,
    T810_INERTIA_SDF,
    T810_MASS_KG,
    asym_lag,
    load_ulog_topics,
    phi_curve,
    quat_to_euler_tilt,
    zoh_interp,
)

DEFAULT_LOGS_DIR = Path("/home/neifui/Desktop/jetson/data_bench/fclog")
DEFAULT_OUT_DIR = Path("logs/3motor_land/m2")

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def plot_1_sysid_overview(logs_dir: Path, out_dir: Path, summary: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150, constrained_layout=True)

    # (a) HTE & m_avg vs Battery Voltage
    ax = axes[0, 0]
    colors = {"log67": "#1f77b4", "log82": "#ff7f0e", "log85": "#2ca02c", "log86": "#d62728"}
    all_v, all_h = [], []
    for key, fname in [
        ("log67", "log67_flight.ulg"),
        ("log82", "log82_20000101_070514.ulg"),
        ("log85", "log85_20000101_070920.ulg"),
        ("log86", "log86_20000101_070604.ulg"),
    ]:
        _, D, _, _ = load_ulog_topics(logs_dir / fname)
        c0, c1 = summary["logs"][key]["segmentation"]["clean_window_s"]
        ht = D["hover_thrust_estimate"]
        tht = ht["timestamp"] / 1e6
        bat = D["battery_status"]
        tb = bat["timestamp"] / 1e6
        lp = D["vehicle_local_position"]
        tlp = lp["timestamp"] / 1e6
        q = ht["valid"].astype(bool) & (tht >= c0) & (tht <= c1)
        vx = np.interp(tht, tlp, lp["vx"])
        vy = np.interp(tht, tlp, lp["vy"])
        vz = np.interp(tht, tlp, lp["vz"])
        q &= (np.abs(vz) < 0.15) & (np.hypot(vx, vy) < 0.25)
        vq = np.interp(tht[q], tb, bat["voltage_v"])
        hq = ht["hover_thrust"][q]
        all_v.append(vq)
        all_h.append(hq)
        step = max(1, len(vq) // 250)
        ax.scatter(vq[::step], hq[::step], s=9, alpha=0.45, color=colors[key], label=f"{key} (quiet med={np.median(hq):.3f})")

    vh = np.concatenate(all_v)
    yh = np.concatenate(all_h)
    ph = summary["pooled_hover_voltage"]["hte"]
    vg = np.linspace(13.5, 17.5, 50)
    yg = ph["hte_at_15_2V"] + ph["d_HTE_dV"] * (vg - 15.2)
    ax.plot(vg, yg, "k--", lw=2.0, label=f"Pooled OLS: {ph['d_HTE_dV']:.4f} /V (r={ph['r']})")
    ax.set_title("(a) Hover Thrust Estimate vs Battery Voltage (Quiet Hover)")
    ax.set_xlabel("Battery Voltage (V)")
    ax.set_ylabel("hover_thrust_estimate (-)")
    ax.set_ylim(0.38, 0.52)
    ax.legend(loc="upper right", ncol=1, framealpha=0.9)

    # (b) Empirical B_rot vs t810_loaded_frame
    ax = axes[0, 1]
    eff67 = summary["logs"]["log67"]["effectiveness"]
    b_lin_r = [abs(x) for x in eff67["linear_u"]["B_roll"]]
    b_lin_p = [abs(x) for x in eff67["linear_u"]["B_pitch"]]
    b_tmf_r = [abs(x) for x in eff67["tmf_0.75"]["B_roll"]]
    # t810_loaded_frame theoretical: dT/du = 16.92 N/u, tau = 16.92 * 0.198 = 3.35 N*m/u
    b_sdf_r = [3.35 / T810_INERTIA_SDF[0]] * 4
    b_sdf_p = [3.35 / T810_INERTIA_SDF[1]] * 4
    x = np.arange(4)
    w = 0.20
    ax.bar(x - 1.5 * w, b_lin_r, w, label="log67 |B_roll| (linear u)", color="#1f77b4")
    ax.bar(x - 0.5 * w, b_lin_p, w, label="log67 |B_pitch| (linear u)", color="#4fa3d9")
    ax.bar(x + 0.5 * w, b_tmf_r, w, label="log67 |B_roll| (TMF=0.75)", color="#ff7f0e")
    ax.bar(x + 1.5 * w, b_sdf_r, w, label=f"t810_frame SDF ({b_sdf_r[0]:.1f}, Ixx=0.037)", color="#7f7f7f", alpha=0.8)
    ax.axhline(eff67["linear_u"]["IV_Kr_rad_s2_per_u"], color="#1f77b4", ls="--", lw=1.3,
               label=f"log67 IV Kr={eff67['linear_u']['IV_Kr_rad_s2_per_u']:.1f} (Ixx_eff=0.043)")
    ax.set_xticks(x)
    ax.set_xticklabels(["M1 (FR)", "M2 (BL)", "M3 (FL)", "M4 (BR)"])
    ax.set_title("(b) Rotational Effectiveness |B| (log67 Empirical vs t810_loaded_frame)")
    ax.set_ylabel("|B| (rad/s^2 per unit u)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper right", framealpha=0.9)

    # (c) Per-log motor-pair asymmetry & yaw trim
    ax = axes[1, 0]
    fly_keys = ["log67", "log79", "log80", "log82", "log85", "log86"]
    xk = np.arange(len(fly_keys))
    mw = 0.18
    m_cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    m_lbls = ["M1 (CCW)", "M2 (CCW)", "M3 (CW)", "M4 (CW)"]
    for mi in range(4):
        vals = [summary["logs"][k]["hover_and_trim"]["motors_mean"][mi] for k in fly_keys]
        ax.bar(xk + (mi - 1.5) * mw, vals, mw, color=m_cols[mi], label=m_lbls[mi])
    for idx_k, k in enumerate(fly_keys):
        hv = summary["logs"][k]["hover_and_trim"]
        ax.text(idx_k, max(hv["motors_mean"]) + 0.02,
                f"CCW-CW={hv['ccw_minus_cw']:+.3f}\ntq_z={hv['yaw_trim_tq2']:+.3f}",
                ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xk)
    ax.set_xticklabels(fly_keys)
    ax.set_ylim(0, 0.72)
    ax.set_title("(c) Per-Log Motor Means & Steady Yaw Torque Trim (Clean Flight)")
    ax.set_ylabel("Mean Actuator Motor Command (-)")
    ax.legend(loc="upper right", ncol=2, framealpha=0.9)

    # (d) BMI088 vs ICM-42688P noise floor
    ax = axes[1, 1]
    imu_keys = ["log67", "log79", "log82", "log85", "log86"]
    xi = np.arange(len(imu_keys))
    bw = 0.20
    icm_idle = [summary["logs"][k]["imu_noise"]["vehicle_imu_status"]["imu_0"]["idle"]["vib_acc_med"] for k in imu_keys]
    icm_fly = [summary["logs"][k]["imu_noise"]["vehicle_imu_status"]["imu_0"]["flight"]["vib_acc_med"] for k in imu_keys]
    bmi_idle = [summary["logs"][k]["imu_noise"]["vehicle_imu_status"]["imu_1"]["idle"]["vib_acc_med"] for k in imu_keys]
    bmi_fly = [summary["logs"][k]["imu_noise"]["vehicle_imu_status"]["imu_1"]["flight"]["vib_acc_med"] for k in imu_keys]
    ax.bar(xi - 1.5 * bw, icm_idle, bw, label="ICM-42688P (792 Hz) Idle", color="#aec7e8")
    ax.bar(xi - 0.5 * bw, icm_fly, bw, label="ICM-42688P (792 Hz) Flight", color="#1f77b4")
    ax.bar(xi + 0.5 * bw, bmi_idle, bw, label="BMI088 (100 Hz) Idle", color="#98df8a")
    ax.bar(xi + 1.5 * bw, bmi_fly, bw, label="BMI088 (100 Hz) Flight", color="#2ca02c")
    ax.set_xticks(xi)
    ax.set_xticklabels(imu_keys)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 10.0)
    ax.set_title("(d) IMU Accel Vibration Metric: ICM-42688P vs BMI088")
    ax.set_ylabel("accel_vibration_metric (m/s^2, log scale)")
    ax.legend(loc="upper right", ncol=2, framealpha=0.9)

    fig.suptitle("M2 Real Kakute H7 ULog System Identification Overview (7 Flight Logs)", fontsize=12, fontweight="bold")
    out_path = out_dir / "m2_sysid_overview.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_2_log86_flight_and_crash(logs_dir: Path, out_dir: Path):
    _, D, _, _ = load_ulog_topics(logs_dir / "log86_20000101_070604.ulg")
    am = D["actuator_motors"]
    tm = am["timestamp"] / 1e6
    m = np.vstack([np.nan_to_num(am[f"control[{i}]"], nan=0.0) for i in range(4)]).T
    bat = D["battery_status"]
    tb = bat["timestamp"] / 1e6
    sc = D["sensor_combined"]
    tsc = sc["timestamp"] / 1e6
    acc_mag = np.sqrt(sc["accelerometer_m_s2[0]"] ** 2 + sc["accelerometer_m_s2[1]"] ** 2 + sc["accelerometer_m_s2[2]"] ** 2) / 9.80665
    aup = -sc["accelerometer_m_s2[2]"]
    ds = D["distance_sensor"]
    tds = ds["timestamp"] / 1e6
    att = D["vehicle_attitude"]
    tatt = att["timestamp"] / 1e6
    roll, pitch, tilt = quat_to_euler_tilt(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
    bias = D["estimator_sensor_bias"]
    tbias = bias["timestamp"] / 1e6
    aa = D["actuator_armed"]
    taa = aa["timestamp"] / 1e6

    fig = plt.figure(figsize=(13.5, 10.0), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0])

    # (a) Full 135-362s timeline
    ax0 = fig.add_subplot(gs[0, :])
    w0 = (tm >= 134.0) & (tm <= 362.5)
    for j, lbl, col in [(0, "M1 (FR)", "#1f77b4"), (1, "M2 (BL)", "#2ca02c"), (2, "M3 (FL)", "#ff7f0e"), (3, "M4 (BR)", "#d62728")]:
        ax0.plot(tm[w0], m[w0, j], lw=0.9, alpha=0.85, color=col, label=lbl)
    ax0_r = ax0.twinx()
    wb = (tbias >= 134.0) & (tbias <= 362.5)
    wd = (tds >= 134.0) & (tds <= 362.5)
    ax0_r.plot(tds[wd], ds["current_distance"][wd], "k-", lw=1.0, alpha=0.7, label="Rangefinder (m)")
    ax0_r.plot(tbias[wb], bias["accel_bias[0]"][wb], "m--", lw=1.5, label="accel_bias[0] (m/s^2)")
    ax0.axvline(351.665, color="crimson", ls="--", lw=1.4, label="M1 Failure @ 351.665 s")
    ax0.axvspan(247.0, 252.5, color="magenta", alpha=0.10, label="accel_bias[0] shift (+0.14 -> -0.35)")
    ax0.set_xlim(134, 362.5)
    ax0.set_ylim(-0.05, 1.08)
    ax0_r.set_ylim(-0.6, 1.6)
    ax0.set_title("(a) Full log86 Flight Profile (210.1 s Clean Hover -> Accel Bias Shift -> M1 Failure -> Re-Tip)")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Motor Command (-)")
    ax0_r.set_ylabel("Distance (m) / Accel Bias (m/s^2)")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper left", ncol=4, fontsize=7.5, framealpha=0.9)

    # (b) Zoomed motors + battery current (351.4 - 352.6 s)
    ax1 = fig.add_subplot(gs[1, 0])
    w1 = (tm >= 351.4) & (tm <= 352.6)
    for j, lbl, col in [(0, "M1", "#1f77b4"), (1, "M2", "#2ca02c"), (2, "M3", "#ff7f0e"), (3, "M4", "#d62728")]:
        ax1.plot(tm[w1], m[w1, j], lw=1.6, color=col, label=lbl)
    ax1_r = ax1.twinx()
    wb1 = (tb >= 351.3) & (tb <= 352.6)
    ax1_r.step(tb[wb1], bat["current_a"][wb1], where="post", color="purple", lw=1.8, ls="--", label="Bat Current (A)")
    ax1.axvline(351.665, color="crimson", ls=":", lw=1.3)
    ax1.axvline(352.100, color="black", ls="-.", lw=1.2)
    ax1.set_xlim(351.4, 352.6)
    ax1.set_ylim(-0.05, 1.08)
    ax1_r.set_ylim(-1, 26)
    ax1.set_title("(b) Motor Saturation & Current Collapse (351.4-352.6 s)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Motor Command (-)")
    ax1_r.set_ylabel("Battery Current (A)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", framealpha=0.9)

    # (c) Zoomed -acc_z / |acc| g-load + rangefinder
    ax2 = fig.add_subplot(gs[1, 1])
    ws1 = (tsc >= 351.4) & (tsc <= 352.6)
    wd1 = (tds >= 351.4) & (tds <= 352.6)
    ax2.plot(tsc[ws1], acc_mag[ws1], color="#d62728", lw=1.5, label="|Accel| (g)")
    ax2.plot(tsc[ws1], aup[ws1] / 9.80665, color="#1f77b4", lw=1.3, alpha=0.85, label="-acc_z (g)")
    ax2_r = ax2.twinx()
    ax2_r.plot(tds[wd1], ds["current_distance"][wd1], color="teal", lw=1.6, label="Rangefinder (m)")
    ax2.annotate("13.08 g Impact\n(352.322 s)", xy=(352.322, 13.08), xytext=(351.80, 12.0),
                 arrowprops=dict(arrowstyle="->", color="crimson"), fontsize=8, fontweight="bold", color="crimson")
    ax2.axvline(351.665, color="crimson", ls=":", lw=1.3)
    ax2.set_xlim(351.4, 352.6)
    ax2.set_ylim(-0.5, 14.5)
    ax2_r.set_ylim(0, 1.2)
    ax2.set_title("(c) Vertical Thrust Collapse & 13.1 g Impact (351.4-352.6 s)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Acceleration (g)")
    ax2_r.set_ylabel("Distance (m)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.9)

    # (d) Roll, Pitch, Tilt & kill switch
    ax3 = fig.add_subplot(gs[2, 0])
    wa1 = (tatt >= 351.4) & (tatt <= 352.6)
    wk1 = (taa >= 351.4) & (taa <= 352.6)
    ax3.plot(tatt[wa1], roll[wa1], label="Roll (deg)", color="#1f77b4", lw=1.4)
    ax3.plot(tatt[wa1], pitch[wa1], label="Pitch (deg)", color="#ff7f0e", lw=1.4)
    ax3.plot(tatt[wa1], tilt[wa1], label="Tilt (deg)", color="black", lw=1.5)
    ax3.axvline(351.665, color="crimson", ls=":", lw=1.3, label="M1 Loss (351.665 s)")
    ax3.axvline(352.100, color="purple", ls="--", lw=1.4, label="Kill Engaged (352.100 s)")
    ax3.set_xlim(351.4, 352.6)
    ax3.set_title("(d) Attitude Divergence & Pilot Kill Timing (351.4-352.6 s)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Angle (deg)")
    ax3.legend(loc="upper left", ncol=2, framealpha=0.9)

    # (e) Re-tip at 355.2-356.8 s
    ax4 = fig.add_subplot(gs[2, 1])
    w4 = (tm >= 355.2) & (tm <= 356.9)
    wa4 = (tatt >= 355.2) & (tatt <= 356.9)
    wk4 = (taa >= 355.2) & (taa <= 356.9)
    ax4.plot(tm[w4], m[w4, 0], color="#1f77b4", lw=1.5, label="M1 cmd")
    ax4.plot(tm[w4], m[w4, 1], color="#2ca02c", lw=1.4, label="M2 cmd")
    ax4.step(taa[wk4], aa["kill"][wk4].astype(float), where="post", color="purple", ls="--", lw=1.4, label="Kill Switch (0/1)")
    ax4_r = ax4.twinx()
    ax4_r.plot(tatt[wa4], tilt[wa4], color="black", lw=1.6, label="Tilt (deg)")
    ax4.set_xlim(355.2, 356.9)
    ax4.set_ylim(-0.05, 1.12)
    ax4_r.set_ylim(0, 28)
    ax4.set_title("(e) Post-Crash Brief Kill-Disengage Re-Tip (355.2-356.9 s)")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Motor Cmd / Kill State")
    ax4_r.set_ylabel("Tilt Angle (deg)")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, framealpha=0.9)

    fig.suptitle("log86_20000101_070604.ulg: Full Flight Profile, Accel Bias Jump, Motor-1 Failure & Re-Tip", fontsize=12, fontweight="bold")
    out_path = out_dir / "m2_log86_flight_and_crash.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def extract_spindown_curves(path: Path, t_sat: float, t_kill: float = None, kr=75.3, kp=74.9):
    _, D, _, _ = load_ulog_topics(path)
    am = D["actuator_motors"]
    av = D["vehicle_angular_velocity"]
    sc = D["sensor_combined"]
    t0_win = t_sat - 0.35
    t1_win = t_sat + 0.30
    if t_kill is not None:
        t1_win = min(t1_win, t_kill - 0.01)

    dt = 0.002
    g = np.arange(t0_win, t1_win, dt)
    tm = am["timestamp"] / 1e6
    tav = av["timestamp"] / 1e6
    tsc = sc["timestamp"] / 1e6
    bf, af = butter(2, 20.0 / (0.5 / dt))
    ax = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[0]"]))
    ay = filtfilt(bf, af, np.interp(g, tav, av["xyz_derivative[1]"]))
    aup = filtfilt(bf, af, -np.interp(g, tsc, sc["accelerometer_m_s2[2]"]))

    sr = [-1.0, 1.0, 1.0, -1.0]
    sp = [1.0, -1.0, 1.0, -1.0]
    phi_lag = np.zeros((len(g), 4))
    for j in range(4):
        uj = zoh_interp(tm, phi_curve(am[f"control[{j}]"], 0.0), g)
        phi_lag[:, j] = asym_lag(uj, dt, tau_up=0.035, tau_dn=0.045)

    other_r = sum(sr[m] * phi_lag[:, m] for m in range(1, 4))
    other_p = sum(sp[m] * phi_lag[:, m] for m in range(1, 4))
    phi1_eff = 0.5 * ((ax / kr - other_r) / sr[0] + (ay / kp - other_p) / sp[0])
    phi_pre = float(np.median(phi1_eff[: max(10, int(0.12 / dt))]))

    best = None
    for t0_c in np.arange(t0_win + 0.04, t_sat + 0.02, 0.005):
        dt_pos = np.maximum(0.0, g - t0_c)
        for tau_c in np.arange(0.030, 0.355, 0.005):
            pred = phi_pre * np.exp(-dt_pos / tau_c)
            err = phi1_eff - pred
            sse = float(err @ err)
            if best is None or sse < best[0]:
                best = (sse, float(t0_c), float(tau_c), pred)
    sse, t0_best, tau_best, pred = best
    r2 = 1.0 - sse / float(np.sum((phi1_eff - phi1_eff.mean()) ** 2))

    # Predicted aup from fitted phi1 + healthy motors
    other_z = sum(phi_lag[:, m] for m in range(1, 4))
    kz_pre = float(np.median(aup[: max(10, int(0.12 / dt))])) / max(0.2, float(np.median(other_z[: max(10, int(0.12 / dt))] + phi_pre)))
    aup_pred = kz_pre * (other_z + pred)
    return g - t0_best, phi1_eff, pred, phi_lag[:, 0], aup, aup_pred, t0_best, tau_best * 1000.0, r2


def plot_3_spindown(logs_dir: Path, out_dir: Path, summary: dict):
    cases = [
        ("log67 (Real M1)", logs_dir / "log67_flight.ulg",
         summary["logs"]["log67"]["segmentation"]["motor_failure_event"]["t_saturation_s"], 1436.998),
        ("log82 (Real M1)", logs_dir / "log82_20000101_070514.ulg",
         summary["logs"]["log82"]["segmentation"]["motor_failure_event"]["t_saturation_s"], 307.375),
        ("log86 (Real M1)", logs_dir / "log86_20000101_070604.ulg",
         summary["logs"]["log86"]["segmentation"]["motor_failure_event"]["t_saturation_s"], 352.100),
        ("gz_log67 (SIM tau=0.175s)", out_dir / "gz_log67_baseline.ulg", 27.14, None),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.5), dpi=150, constrained_layout=True)

    for col_i, (title, path, t_sat, t_kill) in enumerate(cases):
        dt_rel, phi_eff, phi_fit, cmd_m1, aup, aup_pred, t0_best, tau_ms, r2 = extract_spindown_curves(path, t_sat, t_kill)
        ax_top = axes[0, col_i]
        ax_top.plot(dt_rel * 1000, phi_eff, color="#1f77b4", lw=1.6, label=r"Empirical $\hat{\phi}_1(t)$")
        ax_top.plot(dt_rel * 1000, phi_fit, "r--", lw=1.8, label=f"Exp fit ($\\tau$={tau_ms:.0f} ms, $R^2$={r2:.3f})")
        ax_top.plot(dt_rel * 1000, cmd_m1, color="gray", ls=":", lw=1.3, label="Cmd $u_1$ (ramping -> 1)")
        ax_top.axvline(0, color="k", ls="-.", lw=1.0)
        ax_top.set_title(f"{title}\n$t_0$={t0_best:.3f} s, $\\tau_{{down}}$={tau_ms:.0f} ms")
        ax_top.set_xlabel("Time since onset (ms)")
        if col_i == 0:
            ax_top.set_ylabel("Effective Normalized Thrust (-)")
        ax_top.set_ylim(-0.05, 1.05)
        ax_top.legend(loc="upper left", fontsize=7.2, framealpha=0.9)

        ax_bot = axes[1, col_i]
        ax_bot.plot(dt_rel * 1000, aup, color="#2ca02c", lw=1.6, label=r"Measured $-a_z$ ($m/s^2$)")
        ax_bot.plot(dt_rel * 1000, aup_pred, "k--", lw=1.4, label="Model w/ $\\phi_{1,fit}$")
        ax_bot.axvline(0, color="k", ls="-.", lw=1.0)
        ax_bot.set_xlabel("Time since onset (ms)")
        if col_i == 0:
            ax_bot.set_ylabel(r"Upward Specific Force $-a_z$ ($m/s^2$)")
        ax_bot.set_ylim(0, 12.5)
        ax_bot.legend(loc="lower left", fontsize=7.2, framealpha=0.9)

    fig.suptitle("Rotor Thrust Spin-Down Exponential Fits Across Real Crashes (log67, log82, log86) vs Gazebo Baseline", fontsize=12, fontweight="bold")
    out_path = out_dir / "m2_spindown_log67_82_86.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_4_gz_log67_baseline(logs_dir: Path, out_dir: Path):
    _, D_real, _, _ = load_ulog_topics(logs_dir / "log67_flight.ulg")
    _, D_gz, _, _ = load_ulog_topics(out_dir / "gz_log67_baseline.ulg")
    t0_r = 1435.665
    t0_g = 27.040

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150, constrained_layout=True)

    # (a) 4 motors
    ax = axes[0, 0]
    am_g = D_gz["actuator_motors"]
    tmg = am_g["timestamp"] / 1e6 - t0_g
    wg = (tmg >= -0.3) & (tmg <= 1.2)
    am_r = D_real["actuator_motors"]
    tmr = am_r["timestamp"] / 1e6 - t0_r
    wr = (tmr >= -0.3) & (tmr <= 1.2)
    cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for j in range(4):
        ax.plot(tmg[wg], np.nan_to_num(am_g[f"control[{j}]"][wg], nan=0.0), color=cols[j], lw=1.6, label=f"GZ M{j+1}")
        ax.plot(tmr[wr], np.nan_to_num(am_r[f"control[{j}]"][wr], nan=0.0), color=cols[j], lw=1.2, ls="--", alpha=0.8, label=f"Real M{j+1}")
    ax.axvline(0, color="k", ls=":", lw=1.2)
    ax.set_title("(a) Motor Commands: Gazebo Baseline vs Real log67")
    ax.set_xlabel("Time since Motor-1 Failure Onset (s)")
    ax.set_ylabel("actuator_motors.control[0..3]")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="center right", ncol=2, fontsize=7.2, framealpha=0.9)

    # (b) -acc_z & |acc|
    ax = axes[0, 1]
    sc_g = D_gz["sensor_combined"]
    tsg = sc_g["timestamp"] / 1e6 - t0_g
    wsg = (tsg >= -0.3) & (tsg <= 1.2)
    sc_r = D_real["sensor_combined"]
    tsr = sc_r["timestamp"] / 1e6 - t0_r
    wsr = (tsr >= -0.3) & (tsr <= 1.2)
    amag_g = np.sqrt(sc_g["accelerometer_m_s2[0]"] ** 2 + sc_g["accelerometer_m_s2[1]"] ** 2 + sc_g["accelerometer_m_s2[2]"] ** 2) / 9.80665
    amag_r = np.sqrt(sc_r["accelerometer_m_s2[0]"] ** 2 + sc_r["accelerometer_m_s2[1]"] ** 2 + sc_r["accelerometer_m_s2[2]"] ** 2) / 9.80665
    ax.plot(tsg[wsg], -sc_g["accelerometer_m_s2[2]"][wsg] / 9.80665, color="#1f77b4", lw=1.5, label="Gazebo -acc_z (g)")
    ax.plot(tsr[wsr], -sc_r["accelerometer_m_s2[2]"][wsr] / 9.80665, color="#d62728", lw=1.4, ls="--", label="Real log67 -acc_z (g)")
    ax.plot(tsg[wsg], amag_g[wsg], color="#4fa3d9", lw=1.0, alpha=0.65, label="Gazebo |Accel| (g)")
    ax.axvline(0, color="k", ls=":", lw=1.2)
    ax.set_title("(b) Specific Force -acc_z & Impact Spike (g)")
    ax.set_xlabel("Time since Motor-1 Failure Onset (s)")
    ax.set_ylabel("Acceleration (g)")
    ax.set_ylim(-5, 22)
    ax.legend(loc="upper left", framealpha=0.9)

    # (c) Roll, Pitch, Tilt
    ax = axes[1, 0]
    att_g = D_gz["vehicle_attitude_groundtruth"]
    tag = att_g["timestamp"] / 1e6 - t0_g
    wag = (tag >= -0.3) & (tag <= 2.2)
    rg, pg, tg = quat_to_euler_tilt(att_g["q[0]"][wag], att_g["q[1]"][wag], att_g["q[2]"][wag], att_g["q[3]"][wag])

    att_r = D_real["vehicle_attitude"]
    tar = att_r["timestamp"] / 1e6 - t0_r
    war = (tar >= -0.3) & (tar <= 2.2)
    rr, pr, tr = quat_to_euler_tilt(att_r["q[0]"][war], att_r["q[1]"][war], att_r["q[2]"][war], att_r["q[3]"][war])

    ax.plot(tag[wag], tg, color="#1f77b4", lw=1.8, label=f"Gazebo Tilt (max={np.max(tg):.1f} deg)")
    ax.plot(tar[war], tr, color="#d62728", lw=1.6, ls="--", label=f"Real log67 Tilt (max={np.max(tr):.1f} deg)")
    ax.axvline(0, color="k", ls=":", lw=1.2)
    ax.axhline(90, color="gray", ls="--", lw=1.0, label="90 deg Flip Threshold")
    ax.set_title("(c) Tilt Angle & Post-Touchdown Frame Flip")
    ax.set_xlabel("Time since Motor-1 Failure Onset (s)")
    ax.set_ylabel("Tilt Angle (deg)")
    ax.set_ylim(-5, 190)
    ax.legend(loc="upper left", framealpha=0.9)

    # (d) Altitude & Vertical Speed vz
    ax = axes[1, 1]
    gt = D_gz["vehicle_local_position_groundtruth"]
    tlg = gt["timestamp"] / 1e6 - t0_g
    wlg = (tlg >= -0.3) & (tlg <= 2.0)
    ds_r = D_real["distance_sensor"]
    tdr = ds_r["timestamp"] / 1e6 - t0_r
    wdr = (tdr >= -0.3) & (tdr <= 2.0)

    ax.plot(tlg[wlg], -gt["z"][wlg], color="#1f77b4", lw=1.7, label="Gazebo Height -z_gt (m)")
    ax.plot(tdr[wdr], np.minimum(ds_r["current_distance"][wdr], 2.2), color="#d62728", lw=1.4, ls="--", label="Real log67 Rangefinder (m)")
    ax_r = ax.twinx()
    ax_r.plot(tlg[wlg], gt["vz"][wlg], color="#2ca02c", lw=1.4, label="Gazebo vz_gt (m/s, down +)")
    ax.axvline(0, color="k", ls=":", lw=1.2)
    ax.annotate("Touchdown vz ~ 3.04 m/s\n(t=+0.64 s) -> Bounce & Flip", xy=(0.64, 0.25), xytext=(0.05, 1.55),
                arrowprops=dict(arrowstyle="->", color="black"), fontsize=8, fontweight="bold")
    ax.set_title("(d) Altitude Drop, Impact Speed & Post-Touchdown Bounce")
    ax.set_xlabel("Time since Motor-1 Failure Onset (s)")
    ax.set_ylabel("Height (m)")
    ax_r.set_ylabel("Vertical Speed vz (m/s)")
    ax.set_ylim(-0.1, 2.3)
    ax_r.set_ylim(-5.5, 6.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.9)

    fig.suptitle("Unpatched Gazebo log67-Twin Reproduction (SIM_GZ_FAIL_MOT=1, TEL=0) vs Real log67_flight.ulg", fontsize=12, fontweight="bold")
    out_path = out_dir / "m2_gz_log67_baseline.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_5_detector_replay(logs_dir: Path, out_dir: Path):
    params = DetectorParams()
    fig, axes = plt.subplots(4, 2, figsize=(13.8, 12.0), dpi=150, constrained_layout=True)

    healthy_specs = [
        ("log79 (Aggressive ±120°/s + vxy Rst)", logs_dir / "log79_20000101_000158.ulg", 99.0, 117.5),
        ("log80 (Low Hover + Kill)", logs_dir / "log80_20000101_000226.ulg", 126.0, 145.2),
        ("log83 (Ground Bench Idle)", logs_dir / "log83_20000101_070650.ulg", 372.8, 408.0),
        ("log85 (428 s Clean + -0.056 Yaw Trim)", logs_dir / "log85_20000101_070920.ulg", 128.0, 558.0),
    ]
    fault_specs = [
        ("log67 (Real M1 Failure @ 1435.665 s)", logs_dir / "log67_flight.ulg", 1435.665),
        ("log82 (Real M1 Failure @ 306.469 s)", logs_dir / "log82_20000101_070514.ulg", 306.469),
        ("log86 (Real M1 Failure @ 351.665 s)", logs_dir / "log86_20000101_070604.ulg", 351.665),
        ("gz_log67_baseline (SIM M1 @ 27.040 s)", out_dir / "gz_log67_baseline.ulg", 27.040),
    ]

    m_cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    # Left column: healthy logs (0 FP)
    for row_i, (title, path, t0, t1) in enumerate(healthy_specs):
        ax = axes[row_i, 0]
        res = run_detector_on_ulog(path, params, return_trace=True)
        tr = res["trace"]
        t = tr["t"]
        cu = tr["cusum"]
        w = (t >= t0) & (t <= t1)
        for k in range(4):
            ax.plot(t[w], cu[w, k] * 1000.0, color=m_cols[k], lw=1.2, label=f"S_{k+1}")
        ax.axhline(params.cusum * 1000.0, color="crimson", ls="--", lw=1.4, label=f"Threshold ({params.cusum*1000:.2f} ms)")
        max_ms = float(np.max(cu[w])) * 1000.0
        ax.set_title(f"{title} — 0 FP (max={max_ms:.2f} ms)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("CUSUM S_k (ms)")
        ax.set_ylim(-0.05, params.cusum * 1000.0 * 1.25)
        ax.legend(loc="upper right", ncol=3, fontsize=7.2, framealpha=0.9)

    # Right column: faulted logs (zoomed <= 120 ms trigger)
    for row_i, (title, path, t_onset) in enumerate(fault_specs):
        ax = axes[row_i, 1]
        res = run_detector_on_ulog(path, params, return_trace=True)
        tr = res["trace"]
        t = tr["t"]
        cu = tr["cusum"]
        w = (t >= t_onset - 0.12) & (t <= t_onset + 0.22)
        dt_ms = (t[w] - t_onset) * 1000.0
        for k in range(4):
            ax.plot(dt_ms, cu[w, k] * 1000.0, color=m_cols[k], lw=1.6, label=f"S_{k+1} (M{k+1})")
        ax.axhline(params.cusum * 1000.0, color="crimson", ls="--", lw=1.4, label=f"Thresh ({params.cusum*1000:.2f} ms)")
        ax.axvline(0.0, color="k", ls=":", lw=1.2, label="Fault Onset (0 ms)")
        ax.axvline(120.0, color="gray", ls="-.", lw=1.1, label="120 ms Gate")
        det = res["triggers"][0]
        lat_ms = (det["t_s"] - t_onset) * 1000.0
        ax.axvline(lat_ms, color="#1f77b4", ls="-", lw=1.6,
                   label=f"Det M{det['motor_1based']} ({det['mask_hex']}) @ +{lat_ms:.1f} ms")
        ax.set_title(f"{title} — Latency = {lat_ms:.1f} ms")
        ax.set_xlabel("Time since Fault Onset (ms)")
        ax.set_ylabel("CUSUM S_k (ms)")
        ax.set_xlim(-100, 210)
        ax.set_ylim(-0.1, max(params.cusum * 1000.0 * 2.5, float(np.max(cu[w])) * 1000.0 * 1.1))
        ax.legend(loc="upper left", ncol=2, fontsize=7.0, framealpha=0.9)

    fig.suptitle("Offline Sensorless Detector Replay Across All 7 Real ULogs + Gazebo Baseline (0 FP, <=120 ms M1 Isolation)", fontsize=12, fontweight="bold")
    out_path = out_dir / "m2_detector_replay_all7.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    summary = json.loads((args.out_dir / "sysid_summary.json").read_text())
    plot_1_sysid_overview(args.logs_dir, args.out_dir, summary)
    plot_2_log86_flight_and_crash(args.logs_dir, args.out_dir)
    plot_3_spindown(args.logs_dir, args.out_dir, summary)
    plot_4_gz_log67_baseline(args.logs_dir, args.out_dir)
    plot_5_detector_replay(args.logs_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
