#!/usr/bin/env python3
"""Multimodal diagnostic plotter for PX4 3-motor emergency landing (single ULog & batch summary).

Usage:
  python3 scripts/plot_3motor_diag.py --ulog <path[@t0,t1]> --out <out.png> \
      [--t-fail <s_abs>] [--fail-motor <1..4>] [--baseline-log67 <path[@t0,t1]>] \
      [--snapshots img1.png img2.png ...] [--title "Case Title"]
  python3 scripts/plot_3motor_diag.py --batch-summary <summary.json> --out <batch.png>
"""
import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PilImage
from pyulog import ULog

ROOT_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if ROOT_SCRIPTS not in sys.path:
    sys.path.insert(0, ROOT_SCRIPTS)

from e2e_3motor.ulog_metrics import (  # noqa: E402
    _is_finite_num,
    _nanmedian_or_none,
    _nanmin_or_none,
    _safe_gradient,
    compute_res_single,
    extract_ulog_metrics,
    get_ds,
    lookup_zoh,
    parse_ulog_spec,
    q_to_euler_deg,
    q_to_tilt_deg,
)

MOTOR_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#ff7f0e")
MOTOR_LABELS = ("M1 (FR CCW)", "M2 (BL CCW)", "M3 (FL CW)", "M4 (BR CW)")
MAIN_REPO = "/home/neifui/Desktop/jetson"
WT_ROOT = os.path.abspath(os.path.join(ROOT_SCRIPTS, ".."))


def _assert_not_in_main_repo(out_path: str, label: str = "output path") -> str:
    real_target = os.path.realpath(out_path)
    real_main = os.path.realpath(MAIN_REPO)
    real_root = os.path.realpath(WT_ROOT)
    in_root = (real_target == real_root) or real_target.startswith(real_root + os.sep)
    in_main = (real_target == real_main) or real_target.startswith(real_main + os.sep)
    if in_main and not in_root:
        raise ValueError(
            f"Refusing to write {label} inside MAIN_REPO ({MAIN_REPO}): {out_path!r} -> {real_target!r}"
        )
    return out_path


def _rolling_median(x: np.ndarray, win: int = 5) -> np.ndarray:
    if len(x) < 3 or win <= 1:
        return x.copy()
    half = win // 2
    out = np.empty_like(x, dtype=float)
    for i in range(len(x)):
        seg = x[max(0, i - half) : min(len(x), i + half + 1)]
        fin = seg[np.isfinite(seg)]
        out[i] = float(np.median(fin)) if len(fin) > 0 else np.nan
    return out


def _load_series(
    spec: str,
    t_fail_hint: Optional[float] = None,
    fail_motor: int = 0,
    metrics_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    path, t0, t1 = parse_ulog_spec(spec)
    u = ULog(path)
    t_fail_hint_clean = float(t_fail_hint) if _is_finite_num(t_fail_hint) else None
    fail_motor_clean = 0 if isinstance(fail_motor, bool) else int(fail_motor)
    if metrics_override is not None:
        metrics = dict(metrics_override)
    else:
        metrics = extract_ulog_metrics(
            path,
            case_id=os.path.basename(path),
            fail_motor_1based=fail_motor_clean,
            t_fail_hint=t_fail_hint_clean,
            t0=t0,
            t1=t1,
            expect_fault=(fail_motor_clean > 0 or t_fail_hint_clean is not None),
            is_baseline=True,
            ulog_obj=u,
        )
    raw_t_fail = metrics.get("t_fail_s")
    if _is_finite_num(raw_t_fail):
        t_fail_for_res: Optional[float] = float(raw_t_fail)
    elif ("t_fail_s" not in metrics or raw_t_fail is not None) and t_fail_hint_clean is not None:
        t_fail_for_res = t_fail_hint_clean
    else:
        t_fail_for_res = None
    res_info = compute_res_single(u, t0=t0, t1=t1, t_fail_hint=t_fail_for_res)

    am = get_ds(u, "actuator_motors")
    av = get_ds(u, "vehicle_angular_velocity")
    sc = get_ds(u, "sensor_combined")
    att = get_ds(u, "vehicle_attitude_groundtruth") or get_ds(u, "vehicle_attitude")
    lp_gt = get_ds(u, "vehicle_local_position_groundtruth")
    lp = lp_gt or get_ds(u, "vehicle_local_position")
    dist = get_ds(u, "distance_sensor")
    aa = get_ds(u, "actuator_armed")
    esc = get_ds(u, "esc_status")

    if t_fail_for_res is not None:
        t_ref = t_fail_for_res
    elif _is_finite_num(t0):
        t_ref = float(t0)
    elif am is not None and len(am.data["timestamp"]) > 0:
        t_ref = float(am.data["timestamp"][0]) * 1e-6
    else:
        t_ref = 0.0

    def win_slice(ts: np.ndarray) -> np.ndarray:
        m = np.ones(len(ts), dtype=bool)
        if t0 is not None:
            m &= ts >= t0
        if t1 is not None:
            m &= ts <= t1
        return m

    out: Dict[str, Any] = {
        "path": path,
        "t0": t0,
        "t1": t1,
        "t_ref": t_ref,
        "has_fault_ref": (t_fail_for_res is not None),
        "metrics": metrics,
        "res_info": res_info,
    }

    if am is not None and len(am.data["timestamp"]) > 0:
        t_am = am.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_am)
        if np.any(m):
            out["t_am"] = t_am[m] - t_ref
            out["u_raw"] = np.column_stack([am.data[f"control[{i}]"].astype(float)[m] for i in range(4)])

    if av is not None and len(av.data["timestamp"]) > 0:
        t_av = av.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_av)
        if np.any(m):
            out["t_av"] = t_av[m] - t_ref
            out["w_xyz"] = np.column_stack([av.data[f"xyz[{i}]"].astype(float)[m] for i in range(3)])

    if att is not None and len(att.data["timestamp"]) > 0:
        t_att = att.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_att)
        if np.any(m):
            q0 = att.data["q[0]"].astype(float)[m]
            q1 = att.data["q[1]"].astype(float)[m]
            q2 = att.data["q[2]"].astype(float)[m]
            q3 = att.data["q[3]"].astype(float)[m]
            r_deg, p_deg, _ = q_to_euler_deg(q0, q1, q2, q3)
            out["t_att"] = t_att[m] - t_ref
            out["roll_deg"] = r_deg
            out["pitch_deg"] = p_deg
            out["tilt_deg"] = q_to_tilt_deg(q1, q2)

    if sc is not None and len(sc.data["timestamp"]) > 0:
        t_sc = sc.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_sc)
        if np.any(m):
            ax = sc.data["accelerometer_m_s2[0]"].astype(float)[m]
            ay = sc.data["accelerometer_m_s2[1]"].astype(float)[m]
            az = sc.data["accelerometer_m_s2[2]"].astype(float)[m]
            out["t_sc"] = t_sc[m] - t_ref
            out["acc_g"] = np.sqrt(ax * ax + ay * ay + az * az) / 9.80665

    # Prefer groundtruth AGL in SITL; for real ULogs prefer distance_sensor / dist_bottom over baro-drifted -z
    if lp is not None and len(lp.data["timestamp"]) > 0:
        t_lp = lp.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_lp)
        if np.any(m):
            out["t_lp_xy"] = t_lp[m] - t_ref
            out["x_enu"] = lp.data["y"].astype(float)[m]
            out["y_enu"] = lp.data["x"].astype(float)[m]
            if lp_gt is not None:
                z_up = -lp.data["z"].astype(float)
                if aa is not None and len(aa.data["timestamp"]) > 0:
                    t_aa = aa.data["timestamp"].astype(float) * 1e-6
                    pre_arm_mask = lookup_zoh(t_aa, aa.data["armed"].astype(float), t_lp, 0.0) < 0.5
                else:
                    pre_arm_mask = np.zeros(len(t_lp), dtype=bool)
                z_rest = _nanmedian_or_none(z_up, pre_arm_mask)
                if z_rest is None:
                    z_rest = _nanmin_or_none(z_up) or 0.0
                out["t_lp"] = out["t_lp_xy"]
                out["z_agl"] = (z_up - z_rest)[m]
                out["vz"] = lp.data["vz"].astype(float)[m]
    if "t_lp" not in out and dist is not None and len(dist.data["timestamp"]) > 0:
        t_d = dist.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_d)
        if np.any(m):
            d_raw = dist.data["current_distance"].astype(float)
            if aa is not None and len(aa.data["timestamp"]) > 0:
                t_aa = aa.data["timestamp"].astype(float) * 1e-6
                pre_arm_mask = lookup_zoh(t_aa, aa.data["armed"].astype(float), t_d, 0.0) < 0.5
            else:
                pre_arm_mask = np.zeros(len(t_d), dtype=bool)
            d_rest = _nanmedian_or_none(d_raw, pre_arm_mask)
            if d_rest is None:
                d_rest = _nanmin_or_none(d_raw) or 0.0
            z_agl_full = np.where(np.isfinite(d_raw), np.maximum(0.0, d_raw - d_rest), np.nan)
            z_agl_med = _rolling_median(z_agl_full, 5)
            vz_full = -_safe_gradient(z_agl_med, t_d) if len(t_d) > 2 else np.zeros_like(z_agl_full)
            out["t_lp"] = t_d[m] - t_ref
            out["z_agl"] = z_agl_full[m]
            out["vz"] = vz_full[m]
    elif "t_lp" not in out and lp is not None and len(lp.data["timestamp"]) > 0:
        t_lp = lp.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_lp)
        if np.any(m):
            out["t_lp"] = t_lp[m] - t_ref
            if "dist_bottom" in lp.data and "dist_bottom_valid" in lp.data:
                z_agl = np.where(lp.data["dist_bottom_valid"] > 0, lp.data["dist_bottom"], -lp.data["z"])
            else:
                z_agl = -lp.data["z"].astype(float)
            out["z_agl"] = z_agl[m]
            out["vz"] = lp.data["vz"].astype(float)[m]

    if aa is not None and len(aa.data["timestamp"]) > 0:
        t_aa = aa.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_aa)
        if np.any(m):
            out["t_aa"] = t_aa[m] - t_ref
            out["armed"] = aa.data["armed"].astype(float)[m]

    if esc is not None and len(esc.data["timestamp"]) > 0 and "esc[0].esc_rpm" in esc.data:
        t_e = esc.data["timestamp"].astype(float) * 1e-6
        m = win_slice(t_e)
        if np.any(m):
            rpms = np.column_stack([esc.data[f"esc[{i}].esc_rpm"].astype(float)[m] for i in range(4)])
            fin = rpms[np.isfinite(rpms)]
            if len(fin) > 0 and float(np.max(fin)) > 50.0:
                out["t_esc"] = t_e[m] - t_ref
                out["esc_rpm_norm"] = rpms / max(float(np.max(fin)), 1.0)

    return out


def _draw_event_vlines(ax: plt.Axes, metrics: Dict[str, Any], t_ref: float, x_bounds: Optional[Tuple[float, float]] = None, show_legend: bool = False) -> None:
    def _first_finite(*vals: Any) -> Optional[float]:
        for v in vals:
            if _is_finite_num(v):
                return float(v)
        return None

    events = [
        ("t_fail", _first_finite(metrics.get("t_fail_s")), "#111111", "-"),
        ("t_detect", _first_finite(metrics.get("t_detect_s"), metrics.get("res_t_detect_s")), "#9467bd", "--"),
        ("t_cut", _first_finite(metrics.get("t_cut_s")), "#17becf", "--"),
        ("t_touchdown", _first_finite(metrics.get("t_touchdown_s")), "#8c564b", "-."),
        ("t_disarm", _first_finite(metrics.get("t_disarm_s"), metrics.get("t_motors_cutoff_s")), "#e377c2", ":"),
    ]
    for label, t_abs, color, ls in events:
        if _is_finite_num(t_abs):
            tr = float(t_abs) - t_ref
            if x_bounds is not None and not (x_bounds[0] - 0.05 <= tr <= x_bounds[1] + 0.05):
                continue
            ax.axvline(tr, color=color, linestyle=ls, linewidth=1.2, alpha=0.85, label=label if show_legend else None)


def plot_single_diag(
    ulog_spec: str,
    out_png: str,
    t_fail_hint: Optional[float] = None,
    fail_motor: int = 0,
    baseline_log67_spec: Optional[str] = None,
    snapshots: Optional[List[str]] = None,
    title: Optional[str] = None,
    metrics_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _assert_not_in_main_repo(out_png, "out_png")
    s = _load_series(
        ulog_spec,
        t_fail_hint=t_fail_hint,
        fail_motor=fail_motor,
        metrics_override=metrics_override,
    )
    base = None
    if baseline_log67_spec:
        base = _load_series(baseline_log67_spec, t_fail_hint=1435.622, fail_motor=1)

    m = s["metrics"]
    t_ref = s["t_ref"]
    has_fault_ref = bool(s.get("has_fault_ref", _is_finite_num(m.get("t_fail_s"))))
    x_label_short = "t - t_fail [s]" if has_fault_ref else "t - t_start [s]"
    x_label_long = "Time relative to fault onset t - t_fail [s]" if has_fault_ref else "Time from window start t - t_start [s]"

    x_cands = [s[k] for k in ("t_am", "t_av", "t_att", "t_sc", "t_lp") if k in s and len(s[k]) > 0]
    x_bounds = (min(float(a[0]) for a in x_cands), max(float(a[-1]) for a in x_cands)) if x_cands else None
    has_snaps = bool(snapshots and [p for p in snapshots if os.path.exists(p)])

    fig = plt.figure(figsize=(15, 13.5 if has_snaps else 11.2), dpi=120)
    nrows = 5 if has_snaps else 4
    height_ratios = [1.0, 1.0, 1.0, 1.0, 0.95] if has_snaps else [1.0, 1.0, 1.0, 1.0]
    gs = gridspec.GridSpec(nrows, 2, figure=fig, height_ratios=height_ratios, hspace=0.44, wspace=0.26)

    # Panel 1: 4-motor commands + NaN cutoff + event markers
    ax1 = fig.add_subplot(gs[0, 0])
    if "t_am" in s:
        t_am = s["t_am"]
        u_raw = s["u_raw"]
        for i in range(4):
            u_i = u_raw[:, i]
            nan_m = ~np.isfinite(u_i)
            u_plot = np.where(nan_m, 0.0, u_i)
            ax1.plot(t_am, u_plot, color=MOTOR_COLORS[i], linewidth=1.3, label=MOTOR_LABELS[i])
            if np.any(nan_m):
                pts = t_am[nan_m][::max(1, int(np.sum(nan_m) // 12))]
                ax1.scatter(pts, np.zeros(len(pts)), marker="x", color=MOTOR_COLORS[i], s=28, zorder=5)
                ax1.annotate("NaN cutoff", xy=(t_am[np.flatnonzero(nan_m)[0]], 0.02),
                             xytext=(t_am[np.flatnonzero(nan_m)[0]] + 0.15, 0.14),
                             fontsize=7.5, color=MOTOR_COLORS[i],
                             arrowprops=dict(arrowstyle="->", color=MOTOR_COLORS[i], lw=0.8))
    _draw_event_vlines(ax1, m, t_ref, x_bounds=x_bounds, show_legend=True)
    ax1.set_title("1. Motor Commands (M1-M4) & Fault Timeline", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Normalized Cmd [0-1]")
    ax1.set_ylim(-0.06, 1.32)
    ax1.grid(alpha=0.3)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="upper right", fontsize=6.5, ncol=3, framealpha=0.9)

    # Panel 2: Residual res_single + optional normalized esc_rpm
    ax2 = fig.add_subplot(gs[0, 1])
    ri = s["res_info"]
    if ri.get("valid"):
        t_r = ri["t"] - t_ref
        mask_r = ri["win_mask"]
        res_win = ri["res_single"][mask_r]
        for i in range(4):
            ax2.plot(t_r[mask_r], res_win[:, i], color=MOTOR_COLORS[i], linewidth=1.25, label=f"res M{i+1}")
        ax2.axhline(0.48, color="#444444", linestyle="--", linewidth=1.0, label="thresh 0.48")
        fin_res = res_win[np.isfinite(res_win)]
        if len(fin_res) > 0:
            rmin, rmax = float(np.min(fin_res)), float(np.max(fin_res))
            if rmin < -1.6 or rmax > 3.2:
                ax2.text(0.98, 0.04, f"impact peak clipped (min={rmin:.1f}, max={rmax:.1f})",
                         transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.0,
                         color="#555555", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85))
    if "t_esc" in s:
        for i in range(4):
            ax2.plot(s["t_esc"], s["esc_rpm_norm"][:, i], color=MOTOR_COLORS[i], linestyle=":", alpha=0.55,
                     linewidth=0.9, label="esc_rpm (norm)" if i == 0 else None)
    _draw_event_vlines(ax2, m, t_ref, x_bounds=x_bounds)
    ax2.set_title("2. 3-Ch Smoothed Residual (T_cmd - T_est)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Residual (norm hover thrust)")
    ax2.set_ylim(-1.6, 3.6)
    ax2.grid(alpha=0.3)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="upper left", fontsize=6.8, ncol=3, framealpha=0.9)

    # Panel 3: Roll, Pitch & Body-Z Tilt (deg) + gates + baseline log67
    ax3 = fig.add_subplot(gs[1, 0])
    tilt_vals = [30.0]
    if "t_att" in s:
        ax3.plot(s["t_att"], s["roll_deg"], color="#1f77b4", alpha=0.65, linewidth=1.0, label="roll")
        ax3.plot(s["t_att"], s["pitch_deg"], color="#ff7f0e", alpha=0.65, linewidth=1.0, label="pitch")
        ax3.plot(s["t_att"], s["tilt_deg"], color="#111111", linewidth=1.6, label="body-Z tilt")
        for arr in (s["roll_deg"], s["pitch_deg"], s["tilt_deg"]):
            fin = arr[np.isfinite(arr)]
            if len(fin) > 0:
                tilt_vals.extend([float(np.min(fin)), float(np.max(fin))])
    if base is not None and "t_att" in base:
        ax3.plot(base["t_att"], base["tilt_deg"], color="#888888", linestyle="--", linewidth=1.2, label="log67 tilt (flip)")
        fin_b = base["tilt_deg"][np.isfinite(base["tilt_deg"])]
        if len(fin_b) > 0:
            tilt_vals.append(float(np.max(fin_b)))
    ax3.axhline(20.0, color="#2ca02c", linestyle="--", linewidth=1.0, label="20 deg final gate")
    ax3.axhline(30.0, color="#d62728", linestyle=":", linewidth=1.0, label="30 deg spin gate")
    _draw_event_vlines(ax3, m, t_ref, x_bounds=x_bounds)
    y3_lo = min(-5.0, min(tilt_vals) - 5.0)
    y3_hi = max(38.0, max(tilt_vals) * 1.25)
    ax3.set_ylim(y3_lo, y3_hi)
    ax3.set_title("3. Attitude: Roll, Pitch & Body-Z Tilt", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Angle [deg]")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper left", fontsize=6.8, ncol=3, framealpha=0.9)

    # Panel 4: Angular rates (wx, wy, wz) + min moment-balance spin ref
    ax4 = fig.add_subplot(gs[1, 1])
    w_vals = []
    if "t_av" in s:
        ax4.plot(s["t_av"], s["w_xyz"][:, 0], color="#1f77b4", linewidth=1.0, label="wx (roll)")
        ax4.plot(s["t_av"], s["w_xyz"][:, 1], color="#ff7f0e", linewidth=1.0, label="wy (pitch)")
        ax4.plot(s["t_av"], s["w_xyz"][:, 2], color="#2ca02c", linewidth=1.5, label="wz (yaw spin)")
        fin_w = s["w_xyz"][np.isfinite(s["w_xyz"])]
        if len(fin_w) > 0:
            w_vals.extend([float(np.min(fin_w)), float(np.max(fin_w))])
    mb_spin = m.get("min_moment_balance_spin_rad_s")
    if _is_finite_num(mb_spin):
        sign_wz = 1.0
        if "w_xyz" in s and len(s["w_xyz"]) > 0:
            wz_arr = s["w_xyz"][:, 2]
            if has_fault_ref and "t_av" in s and len(s["t_av"]) == len(wz_arr):
                t_av_arr = s["t_av"]
                t_td_m = m.get("t_touchdown_s")
                if _is_finite_num(t_td_m) and float(t_td_m) > t_ref:
                    m_post_wz = (t_av_arr >= 0.0) & (t_av_arr <= float(t_td_m) - t_ref) & np.isfinite(wz_arr)
                else:
                    m_post_wz = (t_av_arr >= 0.0) & np.isfinite(wz_arr)
                post_wz = wz_arr[m_post_wz]
                if len(post_wz) == 0:
                    post_wz = wz_arr[(t_av_arr >= 0.0) & np.isfinite(wz_arr)]
                active_wz = post_wz[np.abs(post_wz) > 1.0]
                fin_wz = active_wz if len(active_wz) > 0 else (post_wz if len(post_wz) > 0 else wz_arr[np.isfinite(wz_arr)])
            else:
                fin_wz = wz_arr[np.isfinite(wz_arr)]
            if len(fin_wz) > 0 and float(np.median(fin_wz)) < -1.0:
                sign_wz = -1.0
        mb_val = sign_wz * float(mb_spin)
        ax4.axhline(mb_val, color="#9467bd", linestyle="--", linewidth=1.0, label=f"min MB spin ({abs(mb_val):.1f} rad/s)")
        w_vals.append(mb_val)
    _draw_event_vlines(ax4, m, t_ref, x_bounds=x_bounds)
    if w_vals:
        lo4, hi4 = min(w_vals), max(w_vals)
        span4 = max(2.0, hi4 - lo4)
        ax4.set_ylim(lo4 - 0.12 * span4, hi4 + 0.30 * span4)
    pk_wz = m.get("peak_yaw_rate_rad_s")
    st_wz = m.get("steady_yaw_rate_rad_s")
    pk_str = f"peak={pk_wz:.1f}" if _is_finite_num(pk_wz) else "peak=n/a"
    st_str = f"steady={st_wz:.1f}" if _is_finite_num(st_wz) else "steady=n/a"
    ax4.set_title(f"4. Body Angular Rates ({pk_str}, {st_str} rad/s)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Angular Rate [rad/s]")
    ax4.grid(alpha=0.3)
    if ax4.get_legend_handles_labels()[0]:
        ax4.legend(loc="upper left", fontsize=6.8, ncol=2, framealpha=0.9)

    # Panel 5: Altitude & Vertical Speed vz vs unpatched log67 + proactive cut marker
    ax5 = fig.add_subplot(gs[2, 0])
    ax5_r = ax5.twinx()
    l1, l2, l3, l5 = [], [], [], []
    if "t_lp" in s:
        l1 = ax5.plot(s["t_lp"], s["z_agl"], color="#1f77b4", linewidth=1.5, label="alt AGL [m]")
        l2 = ax5_r.plot(s["t_lp"], s["vz"], color="#d62728", linewidth=1.3, label="vz down [m/s]")
        fin_z = s["z_agl"][np.isfinite(s["z_agl"])]
        if len(fin_z) > 0:
            ax5.set_ylim(-0.1, max(1.5, float(np.max(fin_z)) * 1.32))
    if base is not None and "t_lp" in base:
        t_td_b = base["metrics"].get("t_touchdown_s")
        if _is_finite_num(t_td_b):
            m_b = base["t_lp"] <= (float(t_td_b) - base["t_ref"] + 0.25)
        else:
            m_b = np.ones(len(base["t_lp"]), dtype=bool)
        if np.any(m_b):
            l3 = ax5_r.plot(base["t_lp"][m_b], base["vz"][m_b], color="#888888", linestyle="--",
                            linewidth=1.1, label="log67 vz (3.34 m/s)")
    if _is_finite_num(m.get("t_cut_s")) and _is_finite_num(m.get("cut_alt_m")):
        cut_tr = float(m["t_cut_s"]) - t_ref
        cut_h = float(m["cut_alt_m"])
        cut_vz = m.get("cut_vz_mps")
        cut_lbl = f"cut ({cut_h:.2f}m, {cut_vz:.2f}m/s)" if _is_finite_num(cut_vz) else f"cut ({cut_h:.2f}m)"
        sc_cut = ax5.scatter([cut_tr], [cut_h], marker="D", color="#17becf", edgecolor="#111111", s=45, zorder=6, label=cut_lbl)
        l5 = [sc_cut]
    l4 = [ax5_r.axhline(1.2, color="#d62728", linestyle=":", linewidth=1.0, label="vz gate 1.2 m/s")]
    ax5_r.set_ylim(-1.5, 5.5)
    _draw_event_vlines(ax5, m, t_ref, x_bounds=x_bounds)
    brk = m.get("max_braking_decel_mps2")
    if _is_finite_num(brk):
        brk_disp = 0.0 if abs(float(brk)) < 0.05 else float(brk)
        brk_str = f" | max brake={brk_disp:.1f} m/s^2"
    else:
        brk_str = ""
    ax5.set_title(f"5. Altitude AGL & Descent vz{brk_str}", fontsize=10, fontweight="bold")
    ax5.set_ylabel("Altitude AGL [m]", color="#1f77b4")
    ax5_r.set_ylabel("Vertical Speed Down [m/s]", color="#d62728")
    ax5.grid(alpha=0.3)
    lines = l1 + l2 + l3 + l4 + l5
    if lines:
        ax5.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=6.6, ncol=2, framealpha=0.9)

    # Panel 6: XY Drift Footprint (ENU) with strict 3.0 m circle
    ax6 = fig.add_subplot(gs[2, 1])
    rmax = 0.0
    theta = np.linspace(0, 2 * np.pi, 120)
    ax6.plot(3.0 * np.cos(theta), 3.0 * np.sin(theta), color="#d62728", linestyle="--", linewidth=1.2, label="3.0 m gate")
    if "x_enu" in s and len(s["x_enu"]) > 2:
        t_lp_xy = s.get("t_lp_xy", s.get("t_lp"))
        m_fail = (t_lp_xy >= 0.0) if has_fault_ref else np.ones(len(t_lp_xy), dtype=bool)
        if not np.any(m_fail):
            m_fail = np.ones(len(t_lp_xy), dtype=bool)
        xe = s["x_enu"][m_fail]
        yn = s["y_enu"][m_fail]
        fin_xy = np.isfinite(xe) & np.isfinite(yn)
        if np.any(fin_xy):
            xe = xe[fin_xy] - xe[fin_xy][0]
            yn = yn[fin_xy] - yn[fin_xy][0]
            ax6.plot(xe, yn, color="#1f77b4", linewidth=1.5, label="ENU track")
            ax6.scatter([xe[0]], [yn[0]], color="#2ca02c", s=45, zorder=5, label="start / t_fail")
            ax6.scatter([xe[-1]], [yn[-1]], color="#d62728", marker="x", s=55, zorder=5, label="end / touchdown")
            rmax = float(np.max(np.hypot(xe, yn)))
            rfin = m.get("final_xy_drift_m")
            fin_lbl = f", fin {rfin:.2f} m" if _is_finite_num(rfin) else ""
            ax6.plot(rmax * np.cos(theta), rmax * np.sin(theta), color="#777777", linestyle=":", linewidth=1.0,
                     label=f"max {rmax:.2f} m{fin_lbl}")
    lim6 = max(3.35, rmax * 1.18)
    ax6.set_xlim(-lim6, lim6)
    ax6.set_ylim(-lim6, lim6)
    ax6.set_aspect("equal", adjustable="box")
    ax6.set_title("6. XY Drift Footprint (Relative ENU, 3.0 m Gate)", fontsize=10, fontweight="bold")
    ax6.set_xlabel("East [m]")
    ax6.set_ylabel("North [m]")
    ax6.grid(alpha=0.3)
    ax6.legend(loc="upper right", fontsize=6.8, framealpha=0.9)

    # Panel 7: Impact G-load & Disarm Cutoff vs log67
    ax7 = fig.add_subplot(gs[3, :])
    l7_all = []
    if "t_sc" in s:
        l7_all.extend(ax7.plot(s["t_sc"], s["acc_g"], color="#d62728", linewidth=1.3, label="|accel| [g]"))
    if base is not None and "t_sc" in base:
        l7_all.extend(ax7.plot(base["t_sc"], base["acc_g"], color="#888888", linestyle="--", linewidth=1.1,
                               label="log67 |accel| (16.7 g / 7.3 g flip)"))
    if "t_aa" in s:
        ax7_r = ax7.twinx()
        l7_all.extend(ax7_r.step(s["t_aa"], s["armed"], where="post", color="#2ca02c", linewidth=1.3, alpha=0.8, label="armed [0/1]"))
        ax7_r.set_ylabel("Armed", color="#2ca02c")
        ax7_r.set_ylim(-0.1, 1.3)
    _draw_event_vlines(ax7, m, t_ref, x_bounds=x_bounds)
    imp_txt = f"impact={m.get('touchdown_impact_g'):.2f}g" if _is_finite_num(m.get("touchdown_impact_g")) else "impact=n/a"
    cut_ms_val = m.get("cut_to_touchdown_ms") if _is_finite_num(m.get("cut_to_touchdown_ms")) else m.get("disarm_latency_ms")
    cut_txt = f"cut={cut_ms_val:.1f}ms" if _is_finite_num(cut_ms_val) else "cut=n/a"
    gsp_val = m.get("ground_spin_rad_s")
    gsp_txt = f"gnd_spin={gsp_val:.2f}rad/s" if _is_finite_num(gsp_val) else "gnd_spin=n/a"
    det_val = m.get("detection_latency_ms") if _is_finite_num(m.get("detection_latency_ms")) else m.get("res_detect_latency_ms")
    det_txt = f"detect={det_val:.1f}ms" if _is_finite_num(det_val) else "detect=n/a"
    ax7.set_title(f"7. Touchdown Impact G-Load & Motor Cut ({det_txt}, {cut_txt}, {gsp_txt}, {imp_txt})",
                  fontsize=10, fontweight="bold")
    ax7.set_ylabel("Acceleration [g]")
    ax7.grid(alpha=0.3)
    if l7_all:
        ax7.legend(l7_all, [ln.get_label() for ln in l7_all], loc="upper left", fontsize=7.2, ncol=3, framealpha=0.9)

    for ax in (ax1, ax2, ax3, ax4, ax5):
        ax.set_xlabel(x_label_short, fontsize=8)
        if x_bounds is not None:
            ax.set_xlim(x_bounds[0], x_bounds[1])
    ax7.set_xlabel(x_label_long, fontsize=8)
    if x_bounds is not None:
        ax7.set_xlim(x_bounds[0], x_bounds[1])

    # Panel 8: Gazebo Camera Snapshot Montage (when supplied)
    if has_snaps:
        valid_snaps = [p for p in snapshots if os.path.exists(p)][:5]
        sub_gs = gridspec.GridSpecFromSubplotSpec(1, len(valid_snaps), subplot_spec=gs[4, :], wspace=0.08)
        for idx, spath in enumerate(valid_snaps):
            axs = fig.add_subplot(sub_gs[0, idx])
            try:
                with PilImage.open(spath) as pim:
                    img = np.asarray(pim.convert("RGB"))
                axs.imshow(img)
            except Exception as exc:
                axs.set_facecolor("#eeeeee")
                axs.text(0.5, 0.5, f"Unreadable\n({type(exc).__name__})", transform=axs.transAxes,
                         ha="center", va="center", fontsize=8, color="#aa2222")
            axs.set_title(os.path.splitext(os.path.basename(spath))[0], fontsize=8)
            axs.axis("off")

    hdr = title or f"3-Motor FTC Diagnostic: {os.path.basename(s['path'])}"
    hte_val = m.get("hte_median")
    hte_str = f"{hte_val:.3f}" if _is_finite_num(hte_val) else "n/a"
    xyd_val = m.get("xy_drift_m")
    xyd_str = f"{xyd_val:.2f}m" if _is_finite_num(xyd_val) else "n/a"
    status_str = f"status={m.get('status')} | FP={m.get('false_positives',0)}/{m.get('res_false_positives',0)} | HTE={hte_str} | drift={xyd_str}"
    suptitle_color = "#b22222" if m.get("status") == "FAIL" else "#111111"
    fig.suptitle(f"{hdr}\n{status_str}", fontsize=11.5, fontweight="bold", y=0.992, color=suptitle_color)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.subplots_adjust(top=0.92, bottom=0.05, left=0.06, right=0.94)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return m


def _plot_bar_panel(
    ax: plt.Axes,
    x: np.ndarray,
    vals: List[Optional[float]],
    colors: List[str],
    hatches: List[str],
    title: str,
    ylabel: str,
    gate_val: Optional[float] = None,
    gate_label: Optional[str] = None,
    zero_line: bool = False,
    symlog: bool = False,
    annot_vals: Optional[List[Optional[str]]] = None,
) -> None:
    finite_idx = [i for i, v in enumerate(vals) if _is_finite_num(v)]
    for i in finite_idx:
        ax.bar(x[i], float(vals[i]), color=colors[i], hatch=hatches[i], edgecolor="#222222", linewidth=0.5, alpha=0.88)
        if annot_vals and annot_vals[i]:
            ax.text(x[i], float(vals[i]), annot_vals[i], ha="center", va="bottom", fontsize=6.2, color="#222222")
    if symlog:
        ax.set_yscale("symlog", linthresh=40.0)
    if zero_line:
        ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.7)
    if gate_val is not None:
        ax.axhline(gate_val, color="#d62728", linestyle="--", linewidth=1.1, label=gate_label or f"gate {gate_val}")
    for i in range(len(vals)):
        if i not in finite_idx:
            ax.text(x[i], 0.0, "N/A", ha="center", va="bottom", fontsize=6.8, color="#666666", fontweight="bold")
    if not finite_idx:
        ax.set_ylim(0.0, 1.0)
    elif not symlog:
        fvals = [float(vals[i]) for i in finite_idx]
        hi_cands = list(fvals)
        if gate_val is not None:
            hi_cands.append(float(gate_val))
        lo_v = min(0.0, min(fvals))
        hi_v = max(hi_cands)
        if hi_v > 0.0:
            ax.set_ylim(lo_v * 1.12 if lo_v < 0.0 else 0.0, hi_v * 1.24)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if gate_val is not None:
        ax.legend(fontsize=7.5, loc="upper right")


def plot_batch_summary(summary_json_path: str, out_png: str) -> None:
    _assert_not_in_main_repo(out_png, "out_png")
    data: Any = None
    try:
        with open(summary_json_path) as f:
            raw = f.read().strip()
        if raw:
            data = json.loads(raw)
    except (OSError, json.JSONDecodeError, ValueError):
        data = None
    raw_runs = data.get("runs") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    runs = [r for r in raw_runs if isinstance(r, dict)] if isinstance(raw_runs, list) else []
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    if not runs:
        fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
        ax.axis("off")
        ax.text(0.5, 0.5, "No runs in summary.json", ha="center", va="center", fontsize=14, color="#555555")
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
        return

    labels = [r.get("case_id", f"case_{i}") for i, r in enumerate(runs)]
    x = np.arange(len(labels))

    def get_opt(r: Dict[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            v = r.get(k)
            if _is_finite_num(v):
                return float(v)
        return None

    det_ms = [get_opt(r, "detection_latency_ms", "res_detect_latency_ms") for r in runs]
    cut_ms = [get_opt(r, "cut_to_touchdown_ms", "disarm_latency_ms") for r in runs]
    vz = [get_opt(r, "touchdown_vz_mps") for r in runs]
    fin_tilt = [get_opt(r, "final_tilt_deg") for r in runs]
    xy_drift = [get_opt(r, "xy_drift_m") for r in runs]
    cut_alt = [get_opt(r, "cut_alt_m") for r in runs]
    cut_vz_ann = [
        f"{r['cut_vz_mps']:.1f}m/s" if _is_finite_num(r.get("cut_vz_mps")) else None for r in runs
    ]
    pk_spin = [get_opt(r, "peak_yaw_rate_rad_s") for r in runs]
    st_spin = [get_opt(r, "steady_yaw_rate_rad_s") for r in runs]
    brk_decel = [get_opt(r, "max_braking_decel_mps2") for r in runs]

    colors: List[str] = []
    hatches: List[str] = []
    for r in runs:
        if r.get("is_baseline"):
            colors.append("#ff7f0e")
            hatches.append("//")
        elif r.get("passed"):
            colors.append("#2ca02c")
            hatches.append("")
        else:
            colors.append("#d62728")
            hatches.append("")

    fig, axes = plt.subplots(4, 2, figsize=(15.5, 14.0), dpi=120)
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8 = axes.ravel()

    _plot_bar_panel(ax1, x, det_ms, colors, hatches, "1. Detection Latency [ms]", "ms",
                    gate_val=120.0, gate_label="120 ms gate")
    _plot_bar_panel(ax2, x, cut_ms, colors, hatches, "2. Motor Cut / Disarm Latency [ms] (symlog)", "ms",
                    gate_val=30.0, gate_label="30 ms gate", zero_line=True, symlog=True)
    _plot_bar_panel(ax3, x, vz, colors, hatches, "3. Touchdown Vertical Speed [m/s]", "m/s",
                    gate_val=1.2, gate_label="1.2 m/s gate")
    _plot_bar_panel(ax4, x, fin_tilt, colors, hatches, "4. Final Resting Tilt [deg]", "deg",
                    gate_val=20.0, gate_label="20 deg gate")
    _plot_bar_panel(ax5, x, xy_drift, colors, hatches, "5. Max Radial XY Drift [m]", "m",
                    gate_val=3.0, gate_label="3.0 m gate")
    _plot_bar_panel(ax6, x, cut_alt, colors, hatches, "6. Proactive Motor Cut Height AGL [m]", "m",
                    gate_val=0.30, gate_label="0.30 m ceiling", annot_vals=cut_vz_ann)

    # Panel 7: Peak vs Steady Yaw Spin Rate
    has_spin = False
    for i in range(len(runs)):
        pk = pk_spin[i]
        st = st_spin[i]
        if pk is None and st is None:
            ax7.text(x[i], 0.0, "N/A", ha="center", va="bottom", fontsize=6.8, color="#666666", fontweight="bold")
            continue
        has_spin = True
        if pk is not None and st is not None:
            ax7.bar(x[i] - 0.18, pk, width=0.35, color=colors[i], hatch=hatches[i], edgecolor="#222222", alpha=0.90)
            ax7.bar(x[i] + 0.18, st, width=0.35, color=colors[i], hatch="..", edgecolor="#222222", alpha=0.55)
        elif pk is not None:
            ax7.bar(x[i], pk, width=0.55, color=colors[i], hatch=hatches[i], edgecolor="#222222", alpha=0.90)
        elif st is not None:
            ax7.bar(x[i], st, width=0.55, color=colors[i], hatch="..", edgecolor="#222222", alpha=0.55)
    mb_vals = [float(r["min_moment_balance_spin_rad_s"]) for r in runs if _is_finite_num(r.get("min_moment_balance_spin_rad_s"))]
    mb_ref = float(np.median(mb_vals)) if mb_vals else 19.09
    ax7.axhline(mb_ref, color="#9467bd", linestyle="--", linewidth=1.1, label=f"min MB spin ({mb_ref:.1f} rad/s)")
    if not has_spin:
        ax7.set_ylim(0.0, mb_ref * 1.25)
    ax7.set_title("7. Peak (left) & Steady (right) Yaw Spin [rad/s]", fontweight="bold", fontsize=10)
    ax7.set_ylabel("rad/s")
    ax7.grid(alpha=0.3)
    ax7.legend(fontsize=7.5, loc="upper right")

    _plot_bar_panel(ax8, x, brk_decel, colors, hatches, "8. Max Vertical Braking Deceleration [m/s^2]", "m/s^2")

    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.0)

    n_pass = sum(1 for r in runs if r.get("passed"))
    leg_patches = [
        mpatches.Patch(facecolor="#2ca02c", edgecolor="#222222", label="FTC PASS"),
        mpatches.Patch(facecolor="#d62728", edgecolor="#222222", label="FTC FAIL"),
        mpatches.Patch(facecolor="#ff7f0e", edgecolor="#222222", hatch="//", label="Baseline / Real Crash"),
    ]
    fig.legend(handles=leg_patches, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=3, fontsize=9.0, framealpha=0.92)
    fig.suptitle(f"3-Motor FTC Batch Summary ({n_pass}/{len(runs)} Passed)", fontsize=12.5, fontweight="bold", y=0.988)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _find_sibling_summary(
    ulog_spec: str,
    t_fail_hint: Optional[float] = None,
    fail_motor: int = 0,
) -> Optional[Dict[str, Any]]:
    """Look up a matching scored summary.json next to the ULog when plotting standalone."""
    if isinstance(fail_motor, bool) or not isinstance(fail_motor, int) or fail_motor < 0:
        return None
    if t_fail_hint is not None:
        if isinstance(t_fail_hint, bool):
            return None
        try:
            hint_val = float(t_fail_hint)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(hint_val):
            return None
    else:
        hint_val = None

    path, t0, t1 = parse_ulog_spec(ulog_spec)
    abs_path = os.path.abspath(path)
    real_path = os.path.realpath(path)
    abs_dir = os.path.dirname(abs_path)
    real_dir = os.path.realpath(abs_dir)
    base_name = os.path.basename(abs_path)
    cand = os.path.join(abs_dir, "summary.json")
    if not os.path.isfile(cand):
        return None
    try:
        with open(cand) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return None

    def _matches(entry: Any, match_mode: str) -> bool:
        if not isinstance(entry, dict) or "status" not in entry:
            return False
        ep = entry.get("ulog_path")
        if not isinstance(ep, str) or not ep:
            return False
        ep_abs = os.path.abspath(ep)
        ep_real = os.path.realpath(ep)
        if match_mode == "abs":
            if ep_abs != abs_path:
                return False
        elif match_mode == "real":
            if ep_real != real_path:
                return False
        elif match_mode == "basename":
            if ep_abs == abs_path or ep_real == real_path:
                return False
            if os.path.basename(ep_abs) != base_name:
                return False
            if os.path.isabs(ep):
                if os.path.dirname(ep_abs) != abs_dir:
                    return False
            else:
                ep_dir = os.path.normpath(os.path.dirname(ep))
                if ep_dir not in ("", "."):
                    ep_parent_abs = os.path.dirname(ep_abs)
                    if os.path.exists(ep_parent_abs):
                        if ep_parent_abs != abs_dir and os.path.realpath(ep_parent_abs) != real_dir:
                            return False
                    elif not (abs_dir == ep_dir or abs_dir.endswith(os.sep + ep_dir)):
                        return False
        else:
            return False
        win = entry.get("window")
        if isinstance(win, list) and len(win) == 2:
            if isinstance(win[0], bool) or isinstance(win[1], bool):
                return False
            try:
                w0 = float(win[0]) if win[0] is not None else None
                w1 = float(win[1]) if win[1] is not None else None
            except (TypeError, ValueError):
                return False
            if (w0 is not None and not math.isfinite(w0)) or (w1 is not None and not math.isfinite(w1)):
                return False
            entry_win = (w0, w1)
        elif win is None:
            entry_win = (None, None)
        else:
            return False
        if entry_win != (t0, t1):
            return False
        if fail_motor > 0:
            em = entry.get("expected_motor")
            if isinstance(em, bool) or em != fail_motor:
                return False
        et = entry.get("t_fail_s")
        et_f: Optional[float] = None
        if et is not None:
            if isinstance(et, bool):
                return False
            try:
                et_f = float(et)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(et_f):
                return False
        if hint_val is not None:
            if et_f is None or abs(et_f - hint_val) > 1.0:
                return False
        return True

    candidates: List[Any] = []
    if isinstance(data, dict):
        candidates.append(data)
        if isinstance(data.get("runs"), list):
            candidates.extend(data["runs"])

    for match_mode in ("abs", "real", "basename"):
        for entry in candidates:
            if _matches(entry, match_mode):
                return entry
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ulog", help="ULog path with optional @t0,t1 slice")
    ap.add_argument("--out", required=True, help="Output PNG path")
    ap.add_argument("--t-fail", type=float, default=None, help="Failure onset timestamp (ULog seconds)")
    ap.add_argument("--fail-motor", type=int, default=0, help="Failed motor index 1..4 (0=none)")
    ap.add_argument("--baseline-log67", default=None, help="Optional unpatched log67 ULog spec for overlay")
    ap.add_argument("--snapshots", nargs="*", default=None, help="Optional Gazebo camera snapshot PNG paths")
    ap.add_argument("--title", default=None, help="Optional plot title")
    ap.add_argument("--batch-summary", default=None, help="Render batch comparison PNG from summary.json")
    args = ap.parse_args()
    _assert_not_in_main_repo(args.out, "--out")

    if args.batch_summary:
        plot_batch_summary(args.batch_summary, args.out)
        print(f"[plot_3motor_diag] wrote batch summary plot -> {args.out}")
        return 0
    if not args.ulog:
        ap.error("--ulog or --batch-summary is required")
    sibling_metrics = _find_sibling_summary(args.ulog, t_fail_hint=args.t_fail, fail_motor=args.fail_motor)
    m = plot_single_diag(
        args.ulog,
        args.out,
        t_fail_hint=args.t_fail,
        fail_motor=args.fail_motor,
        baseline_log67_spec=args.baseline_log67,
        snapshots=args.snapshots,
        title=args.title,
        metrics_override=sibling_metrics,
    )
    print(f"[plot_3motor_diag] wrote {args.out} (status={m['status']}, res_lat_ms={m.get('res_detect_latency_ms')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
