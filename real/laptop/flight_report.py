#!/usr/bin/env python3
"""Post-flight health report combining a PX4 ULog (.ulg) and an optional console.jsonl.

Usage:
  python3 real/laptop/flight_report.py <log.ulg> [--console <console.jsonl>] [--jetson-dir <dir>] [--json]

Designed for Kakute H7 + PX4 v1.18 + Jetson VIO/lidar/belly-vel flights. Checks the failure modes
seen in the 2026-12-14..19 flights:
  - EV/VIO stream gaps (>200 ms, >400 ms, >500 ms), NaN outages, real vs phantom EV rejections, and benign vs significant EKF2 resets
  - SelfMap build stalls, lidar<->VIO re-anchor churn, multi-flight console time-slicing, and belly-vel weak-tracking while moving
  - Obstacle_distance rate, gaps >300 ms, closest point, and lidar/obstacle bin starvation (p10/p50 hit bins)
  - SD-card dropouts partitioned into airborne vs ground-only windows
  - Motor saturation, asymmetric cutout / impact signatures, torque trim, IMU clipping & dual-IMU vibration ratio (ICM42688P vs BMI088)
  - Online 1-RC battery RLS (R_0, R_dc, resting V_oc, sag-compensated min_v_cell_oc, OCV-SoC endurance, braking headroom) + pack aging
  - Online flight physics: specific-force wind observer, voltage/RPM-decoupled thrust invariants (eta_aero, eta_elec), and early motor/ESC fault monitor
  - ESC telemetry with AM32 Issue #376 EDT voltage-vs-FC-voltage ADC drift discrimination & BLDC prop-slip / link-loss / desync monitor
  - Goertzel 34-47 / 58-72 Hz structural resonance & Antoni Spectral Kurtosis shock monitor
  - FC CPU load (med/p95/max), SPI1 DMA offload guidance, and FFT notch safety (41-67 Hz Tarot T810 modes)
  - Console poll stalls, link RTT, Jetson clock skew, and optional Jetson sidecar logs (vio_live.log, belly_flow CSV, pos_lidar CSV)
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
from pyulog import ULog

_JETSON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "jetson"))
if _JETSON_DIR not in sys.path:
    sys.path.insert(0, _JETSON_DIR)
try:
    from imu_health import BldcPropSlipMonitor, GoertzelResonanceMonitor
except ImportError:
    BldcPropSlipMonitor = None
    GoertzelResonanceMonitor = None
try:
    from flight_physics import OnlineBatteryModel, OnlineFlightPhysics
except ImportError:
    OnlineBatteryModel = None
    OnlineFlightPhysics = None


NAV_NAMES = {
    0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "MISSION", 4: "LOITER",
    5: "RTL", 14: "OFFBOARD", 15: "STAB", 17: "TAKEOFF", 18: "LAND",
    19: "DESCEND", 20: "TERMINATION",
}
_IMU_DEVTYPES = {0x26: "ICM42688P", 0x6A: "BMI088", 0x66: "BMI088"}


def _imu_label(dev_id, idx):
    if isinstance(dev_id, (int, np.integer)) and int(dev_id) > 0:
        dt = (int(dev_id) >> 16) & 0xFF
        if dt in _IMU_DEVTYPES:
            return _IMU_DEVTYPES[dt]
    return "imu%d" % idx


def _topic(topics, name, i=0):
    return topics.get((name, i))


def _ts(d):
    return d["timestamp"] / 1e6


def _is_num(x):
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def _param_int(params, key, default, lo=None, hi=None):
    val = params.get(key) if isinstance(params, dict) else None
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(fv):
        return default
    iv = int(round(fv))
    if lo is not None and iv < lo:
        return default
    if hi is not None and iv > hi:
        return default
    return iv


def _param_float(params, key, default):
    val = params.get(key) if isinstance(params, dict) else None
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _finite(arr):
    a = np.asarray(arr, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _rfloat(val, ndigits):
    if val is None:
        return None
    v = float(val)
    return round(v, ndigits) if math.isfinite(v) else None


def _arr1d(d, key):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        return None
    try:
        return np.asarray(d[key], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None


def _run_bldc_prop_slip(esc, mot, bat):
    """Run BldcPropSlipMonitor on ULog esc_status + actuator_motors + battery_status.
    Remaps PX4 esc_status slot j -> motor index k = actuator_function - 101 (incl. online_flags bits).
    Safely handles truncated columns, NaN online flags, and unsorted timestamps.
    Returns {} when BDShot airborne telemetry is absent or insufficient."""
    if BldcPropSlipMonitor is None or not isinstance(esc, dict) or not isinstance(mot, dict) or not isinstance(bat, dict):
        return {}
    t_es_raw = _arr1d(esc, "timestamp")
    t_am_raw = _arr1d(mot, "timestamp")
    t_bs_raw = _arr1d(bat, "timestamp")
    vb_raw = _arr1d(bat, "voltage_v")
    if t_es_raw is None or t_am_raw is None or t_bs_raw is None or vb_raw is None:
        return {}
    u_cols = [_arr1d(mot, "control[%d]" % k) for k in range(4)]
    rpm_cols = [_arr1d(esc, "esc[%d].esc_rpm" % j) for j in range(4)]
    if any(c is None for c in u_cols) or any(c is None for c in rpm_cols):
        return {}

    n_es = min([len(t_es_raw)] + [len(c) for c in rpm_cols])
    n_am = min([len(t_am_raw)] + [len(c) for c in u_cols])
    n_bs = min(len(t_bs_raw), len(vb_raw))
    if n_es < 2 or n_am < 2 or n_bs < 2:
        return {}

    t_es_all = t_es_raw[:n_es] * 1e-6
    ok_es = np.isfinite(t_es_all)
    if int(np.sum(ok_es)) < 2:
        return {}
    idx_es = np.where(ok_es)[0]
    ord_es = idx_es[np.argsort(t_es_all[idx_es], kind="mergesort")]
    t_es = t_es_all[ord_es]
    n_es_s = len(t_es)

    t_am_all = t_am_raw[:n_am] * 1e-6
    ok_m = np.isfinite(t_am_all)
    t_bs_all = t_bs_raw[:n_bs] * 1e-6
    vb_all = vb_raw[:n_bs]
    ok_b = np.isfinite(t_bs_all) & np.isfinite(vb_all)
    if int(np.sum(ok_m)) < 2 or not ok_b.any():
        return {}
    idx_m = np.where(ok_m)[0]
    ord_m = idx_m[np.argsort(t_am_all[idx_m], kind="mergesort")]
    t_am_s = t_am_all[ord_m]
    idx_b = np.where(ok_b)[0]
    ord_b = idx_b[np.argsort(t_bs_all[idx_b], kind="mergesort")]
    t_bs_s = t_bs_all[ord_b]
    vb_s = vb_all[ord_b]

    u_raw = np.zeros((4, n_es_s), dtype=np.float64)
    for k in range(4):
        uk = np.nan_to_num(u_cols[k][ord_m], nan=0.0, posinf=0.0, neginf=0.0)
        u_raw[k] = np.interp(t_es, t_am_s, uk)
    v_es = np.interp(t_es, t_bs_s, vb_s)

    # Remap ESC slots via PX4 actuator_function (101..104 -> motor 0..3); fall back to identity if absent
    slot_to_k = {}
    mid = n_es_s // 2
    for j in range(4):
        fn_arr = _arr1d(esc, "esc[%d].actuator_function" % j)
        if fn_arr is not None and len(fn_arr) >= n_es:
            fn_sub = fn_arr[ord_es]
            fn_val = int(fn_sub[mid]) if np.isfinite(fn_sub[mid]) else 0
            if not (101 <= fn_val <= 104):
                valid_fn = [int(x) for x in fn_sub if np.isfinite(x) and 101 <= int(x) <= 104]
                fn_val = valid_fn[0] if valid_fn else 0
            if 101 <= fn_val <= 104:
                slot_to_k[j] = fn_val - 101
    if len(slot_to_k) != 4 or len(set(slot_to_k.values())) != 4:
        slot_to_k = {j: j for j in range(4)}

    rpm = np.zeros((4, n_es_s), dtype=np.float64)
    err_cols = [_arr1d(esc, "esc[%d].esc_errorcount" % j) for j in range(4)]
    has_err = all(c is not None and len(c) >= n_es for c in err_cols)
    err = np.zeros((4, n_es_s), dtype=np.float64) if has_err else None

    onl_arr = _arr1d(esc, "esc_online_flags")
    onl_m = None
    onl_int = None
    ok_onl = None
    if onl_arr is not None and len(onl_arr) >= n_es:
        onl_sub = onl_arr[ord_es]
        ok_onl = np.isfinite(onl_sub) & (onl_sub >= 0.0) & (onl_sub <= 65535.0)
        if ok_onl.any():
            onl_int = np.rint(np.where(ok_onl, onl_sub, 0.0)).astype(np.int64)
            onl_m = np.zeros(n_es_s, dtype=np.int64)

    for j, k in slot_to_k.items():
        rpm[k] = rpm_cols[j][ord_es]
        if err is not None:
            err[k] = err_cols[j][ord_es]
        if onl_m is not None:
            onl_m |= (((onl_int >> j) & 1) << k)

    if onl_m is not None and ok_onl is not None and not np.all(ok_onl):
        onl_m = np.where(ok_onl, onl_m.astype(np.float64), np.nan)

    rpm_fin = rpm[np.isfinite(rpm)]
    if not len(rpm_fin) or float(np.max(np.abs(rpm_fin))) < 500.0:
        return {}
    res = BldcPropSlipMonitor().analyze_arrays(t_es, u_raw, v_es, rpm, err_count=err, online_flags=onl_m)
    has_loaded = bool(np.any(u_raw >= 0.25))
    return res if ((has_loaded and res.get("n_samples", 0) > 0) or res.get("events") or res.get("status") != "ok") else {}


def _run_goertzel_resonance(av, mot=None, air=None):
    """Run GoertzelResonanceMonitor on airborne vehicle_angular_velocity xyz[0..1].
    Slices airborne samples by mean actuator_motors throttle > 0.25 (matching imu_health validation),
    falling back to vehicle_land_detected windows if actuator_motors is absent.
    Safely handles truncated columns and unsorted timestamps."""
    if GoertzelResonanceMonitor is None or not isinstance(av, dict):
        return {}
    t_g_raw = _arr1d(av, "timestamp")
    wx_raw = _arr1d(av, "xyz[0]")
    wy_raw = _arr1d(av, "xyz[1]")
    if t_g_raw is None or wx_raw is None or wy_raw is None:
        return {}
    n_av = min(len(t_g_raw), len(wx_raw), len(wy_raw))
    if n_av < 128:
        return {}
    t_g_all = t_g_raw[:n_av] * 1e-6
    ok_g = np.isfinite(t_g_all)
    if int(np.sum(ok_g)) < 128:
        return {}
    idx_g = np.where(ok_g)[0]
    ord_g = idx_g[np.argsort(t_g_all[idx_g], kind="mergesort")]
    t_g = t_g_all[ord_g]
    wx = wx_raw[ord_g]
    wy = wy_raw[ord_g]

    sub_t = sub_x = sub_y = None
    if isinstance(mot, dict):
        t_am_raw = _arr1d(mot, "timestamp")
        u_cols = [_arr1d(mot, "control[%d]" % k) for k in range(4)]
        if t_am_raw is not None and all(c is not None for c in u_cols):
            n_am = min([len(t_am_raw)] + [len(c) for c in u_cols])
            if n_am >= 2:
                t_am_all = t_am_raw[:n_am] * 1e-6
                ok_m = np.isfinite(t_am_all)
                if int(np.sum(ok_m)) >= 2:
                    idx_m = np.where(ok_m)[0]
                    ord_m = idx_m[np.argsort(t_am_all[idx_m], kind="mergesort")]
                    um = 0.25 * sum(
                        np.nan_to_num(u_cols[k][ord_m], nan=0.0, posinf=0.0, neginf=0.0)
                        for k in range(4)
                    )
                    idx = np.where(np.interp(t_g, t_am_all[ord_m], um) > 0.25)[0]
                    if len(idx) >= 128:
                        s0, s1 = int(idx[0]), int(idx[-1]) + 1
                        sub_t, sub_x, sub_y = t_g[s0:s1], wx[s0:s1], wy[s0:s1]
    if sub_t is None and air:
        m_a = _mask(t_g, air, 0.0)
        if int(np.sum(m_a)) >= 128:
            sub_t, sub_x, sub_y = t_g[m_a], wx[m_a], wy[m_a]
    if sub_t is None:
        return {}
    res = GoertzelResonanceMonitor().analyze_arrays(sub_t, sub_x, sub_y)
    return res if res.get("n_blocks", 0) > 0 else {}


def _run_battery_rls(bat, params, air):
    """Run OnlineBatteryModel (1-RC RLS + LiPo OCV-SoC endurance) on ULog battery_status."""
    if OnlineBatteryModel is None or not isinstance(bat, dict):
        return {}
    tb_raw = _arr1d(bat, "timestamp")
    vb_raw = _arr1d(bat, "voltage_v")
    ib_raw = _arr1d(bat, "current_a")
    if tb_raw is None or vb_raw is None or ib_raw is None:
        return {}
    n = min(len(tb_raw), len(vb_raw), len(ib_raw))
    if n < 3:
        return {}
    tb = tb_raw[:n] * 1e-6
    vb = vb_raw[:n]
    ib = ib_raw[:n]
    dm_raw = _arr1d(bat, "discharged_mah")
    dm = dm_raw[:n] if (dm_raw is not None and len(dm_raw) >= n) else None

    # Gate out miscalibrated current sensors (e.g. log13 BAT1_A_PER_V=19.8 -> hover I ~ 7 A)
    if air:
        m_air = _mask(tb, air, 2.0)
        if not m_air.any():
            m_air = _mask(tb, air, 0.0)
        if m_air.any():
            i_air = _finite(ib[m_air])
            v_air = _finite(vb[m_air])
            air_dur = sum(b - a for a, b in air)
            if air_dur > 10.0 and len(i_air) and len(v_air):
                if float(np.median(i_air)) < 10.0 and float(np.median(v_air)) > 10.0:
                    return {}

    n_cells = _param_int(params, "BAT1_N_CELLS", 4, lo=1, hi=24)
    cap_mah = _param_float(params, "BAT1_CAPACITY", 3300.0)
    if cap_mah < 300.0:
        cap_mah = 3300.0
    res = OnlineBatteryModel(n_cells=n_cells, capacity_mah=cap_mah).analyze_arrays(
        tb, vb, ib, discharged_mah=dm, air_windows=air
    )
    if not res.get("valid"):
        return {}
    return {
        "rls_r0_ohm": _rfloat(res.get("r_int_ohm"), 4),
        "rls_r1_ohm": _rfloat(res.get("r_1_ohm"), 4),
        "rls_r_dc_ohm": _rfloat(res.get("r_dc_ohm"), 4),
        "rls_r0_per_cell_mohm": _rfloat(res.get("r_int_per_cell_mohm"), 1),
        "v_oc_end": _rfloat(res.get("v_pack_oc"), 2),
        "v_unloaded_1s_end": _rfloat(res.get("v_pack_unloaded_1s"), 2),
        "min_v_cell_oc": _rfloat(res.get("min_v_cell_oc"), 3),
        "rem_min_end": _rfloat(res.get("rem_min"), 2),
        "a_brake_max_ms2": _rfloat(res.get("a_brake_max_ms2"), 2),
        "rls_updates": int(res.get("rls_updates", 0)),
    }


def _run_flight_physics(att, lp, mot, bat, esc, air, esc_edt_suspect=False):
    """Run OnlineFlightPhysics on synchronized 20 Hz airborne ULog telemetry."""
    if OnlineFlightPhysics is None or not air:
        return {}
    if not (isinstance(att, dict) and isinstance(lp, dict) and isinstance(mot, dict)):
        return {}
    ta = _arr1d(att, "timestamp")
    tl = _arr1d(lp, "timestamp")
    tm = _arr1d(mot, "timestamp")
    if ta is None or tl is None or tm is None:
        return {}
    q_cols = [_arr1d(att, "q[%d]" % i) for i in range(4)]
    v_cols = [_arr1d(lp, k) for k in ("vx", "vy", "vz")]
    a_cols = [_arr1d(lp, k) for k in ("ax", "ay", "az")]
    u_cols = [_arr1d(mot, "control[%d]" % i) for i in range(4)]
    if any(c is None for c in q_cols + v_cols + a_cols + u_cols):
        return {}

    def _sorted_clean(t_raw, cols):
        n = min([len(t_raw)] + [len(c) for c in cols])
        if n < 2:
            return None, None
        ts = t_raw[:n] * 1e-6
        ok = np.isfinite(ts)
        if int(np.sum(ok)) < 2:
            return None, None
        idx = np.where(ok)[0]
        ord_i = idx[np.argsort(ts[idx], kind="mergesort")]
        return ts[ord_i], [c[:n][ord_i] for c in cols]

    ta_s, q_s = _sorted_clean(ta, q_cols)
    tl_s, va_s = _sorted_clean(tl, v_cols + a_cols)
    tm_s, u_s = _sorted_clean(tm, u_cols)
    if ta_s is None or tl_s is None or tm_s is None:
        return {}

    t_lo = max(float(ta_s[0]), float(tl_s[0]), float(tm_s[0]))
    t_hi = min(float(ta_s[-1]), float(tl_s[-1]), float(tm_s[-1]))
    ts_list = []
    for a0, b0 in air:
        lo = max(a0, t_lo)
        hi = min(b0, t_hi)
        if hi - lo >= 0.5:
            ts_list.append(np.arange(lo, hi, 0.05, dtype=np.float64))
    if not ts_list:
        return {}
    t_grid = np.concatenate(ts_list)
    if len(t_grid) < 5:
        return {}

    def _interp_col(t_src, col):
        ok = np.isfinite(col)
        if int(np.sum(ok)) < 2:
            return np.full(len(t_grid), np.nan, dtype=np.float64)
        return np.interp(t_grid, t_src[ok], col[ok])

    def _interp_col_gapped(t_src, col, max_gap_s=1.0):
        """Interpolate col onto t_grid while masking gaps > max_gap_s and out-of-span extrapolation."""
        ok = np.isfinite(col)
        if int(np.sum(ok)) < 2:
            return np.full(len(t_grid), np.nan, dtype=np.float64)
        ts = t_src[ok]
        vs = col[ok]
        out = np.interp(t_grid, ts, vs)
        idx = np.searchsorted(ts, t_grid, side="right")
        i_lo = np.clip(idx - 1, 0, len(ts) - 1)
        i_hi = np.clip(idx, 0, len(ts) - 1)
        gap = ts[i_hi] - ts[i_lo]
        out_of_span = (t_grid < ts[0] - 1e-6) | (t_grid > ts[-1] + 1e-6)
        in_big_gap = (
            (gap > max_gap_s)
            & (np.abs(t_grid - ts[i_lo]) > 1e-6)
            & (np.abs(ts[i_hi] - t_grid) > 1e-6)
        )
        out[out_of_span | in_big_gap] = np.nan
        return out

    # Enforce quaternion hemisphere continuity (dot(q[k], q[k-1]) >= 0) before component interpolation
    q_mat = np.vstack(q_s).astype(np.float64)
    ok_q = np.all(np.isfinite(q_mat), axis=0)
    if int(np.sum(ok_q)) < 2:
        return {}
    ta_q = ta_s[ok_q]
    q_clean = q_mat[:, ok_q].copy()
    dots = np.sum(q_clean[:, 1:] * q_clean[:, :-1], axis=0)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q_clean[:, 1:] *= flips[None, :]
    q_arr = np.vstack([np.interp(t_grid, ta_q, q_clean[i]) for i in range(4)])

    vel_arr = np.vstack([_interp_col(tl_s, c) for c in va_s[:3]])
    acc_arr = np.vstack([_interp_col(tl_s, c) for c in va_s[3:]])
    u_arr = np.vstack([_interp_col(tm_s, c) for c in u_s])

    vb_arr = None
    if isinstance(bat, dict):
        tb_raw = _arr1d(bat, "timestamp")
        vb_raw = _arr1d(bat, "voltage_v")
        if tb_raw is not None and vb_raw is not None:
            tb_s, vbs = _sorted_clean(tb_raw, [vb_raw])
            if tb_s is not None:
                vb_arr = _interp_col_gapped(tb_s, vbs[0], max_gap_s=1.0)

    rpm_arr = None
    temp_arr = None
    if isinstance(esc, dict):
        te_raw = _arr1d(esc, "timestamp")
        rpm_cols = [_arr1d(esc, "esc[%d].esc_rpm" % j) for j in range(4)]
        if te_raw is not None and all(c is not None for c in rpm_cols):
            te_s, r_s = _sorted_clean(te_raw, rpm_cols)
            if te_s is not None:
                # Remap PX4 ESC slots via actuator_function (101..104 -> motor 0..3)
                slot_to_k = {}
                mid = len(te_s) // 2
                n_es = min([len(te_raw)] + [len(c) for c in rpm_cols])
                ok_e = np.isfinite(te_raw[:n_es])
                ord_e = np.where(ok_e)[0][np.argsort(te_raw[:n_es][ok_e], kind="mergesort")]
                for j in range(4):
                    fn_arr = _arr1d(esc, "esc[%d].actuator_function" % j)
                    if fn_arr is not None and len(fn_arr) >= n_es:
                        fn_sub = fn_arr[ord_e]
                        fv = int(fn_sub[mid]) if np.isfinite(fn_sub[mid]) else 0
                        if not (101 <= fv <= 104):
                            valid_fn = [int(x) for x in fn_sub if np.isfinite(x) and 101 <= int(x) <= 104]
                            fv = valid_fn[0] if valid_fn else 0
                        if 101 <= fv <= 104:
                            slot_to_k[j] = fv - 101
                if len(slot_to_k) != 4 or len(set(slot_to_k.values())) != 4:
                    slot_to_k = {j: j for j in range(4)}

                r_fin = np.concatenate([_finite(c) for c in r_s])
                if len(r_fin) and float(np.max(np.abs(r_fin))) > 500.0:
                    rpm_arr = np.full((4, len(t_grid)), np.nan, dtype=np.float64)
                    for j, k in slot_to_k.items():
                        rpm_arr[k] = _interp_col_gapped(te_s, r_s[j], max_gap_s=1.0)
                t_cols = [_arr1d(esc, "esc[%d].esc_temperature" % j) for j in range(4)]
                if all(c is not None and len(c) >= n_es for c in t_cols):
                    temp_arr = np.full((4, len(t_grid)), np.nan, dtype=np.float64)
                    for j, k in slot_to_k.items():
                        temp_arr[k] = _interp_col_gapped(te_s, t_cols[j][:n_es][ord_e], max_gap_s=1.0)

    res = OnlineFlightPhysics(esc_edt_suspect=esc_edt_suspect).analyze_arrays(
        t_grid, q_arr, vel_arr, acc_arr, u_arr, rpm=rpm_arr, esc_temp_c=temp_arr, v_bat=vb_arr
    )
    if not res.get("valid"):
        return {}
    return {
        "eta_aero": _rfloat(res.get("eta_aero"), 4),
        "eta_aero_iqr_pct": _rfloat(res.get("eta_aero_iqr_pct"), 2),
        "eta_elec": _rfloat(res.get("eta_elec"), 4),
        "wind_acc_p50": _rfloat(res.get("wind_acc_p50"), 3),
        "wind_acc_p90": _rfloat(res.get("wind_acc_p90"), 3),
        "wind_est_p90_ms": _rfloat(res.get("wind_est_p90_ms"), 2),
        "b_body_ms2": [_rfloat(x, 3) for x in (res.get("b_body_ms2") or [0.0, 0.0])],
        "motor_u_spread_p90": _rfloat(res.get("motor_u_spread_p90"), 3),
        "motor_diag_imbalance_p90": _rfloat(res.get("motor_diag_imbalance_p90"), 3),
        "rpm_spread_p90": _rfloat(res.get("rpm_spread_p90"), 1),
        "esc_temp_spread_c": _rfloat(res.get("esc_temp_spread_c"), 1),
        "esc_temp_spread_max_c": _rfloat(res.get("esc_temp_spread_max_c"), 1),
        "health_level": res.get("health_level", "ok"),
        "health_reasons": list(res.get("health_reasons") or []),
        "first_warn_t_s": _rfloat(res.get("first_warn_t_s"), 2),
        "first_fault_t_s": _rfloat(res.get("first_fault_t_s"), 2),
    }


def _match_ev_aid_sent(ev, a, ma, key):
    """Cross-match estimator_aid_src_ev_* against vehicle_visual_odometry by timestamp_sample.

    PX4 EKF2 logs innovation_rejected=1 on aid_src_ev_pos/ev_yaw even when the Jetson intentionally
    sent NaN position/q (vel-only holdover mode) and shifts aid_src.timestamp_sample by ~5 ms.
    Returns boolean mask `sent` (len == sum(ma)) indicating whether a finite measurement was sent.
    """
    n_a = int(np.sum(ma))
    if n_a == 0 or not isinstance(ev, dict):
        return np.ones(n_a, dtype=bool)
    ev_ts_key = "timestamp_sample" if ("timestamp_sample" in ev and "timestamp_sample" in a) else "timestamp"
    if ev_ts_key not in ev or ev_ts_key not in a:
        return np.ones(n_a, dtype=bool)
    ev_tss_raw = _arr1d(ev, ev_ts_key)
    a_tss_raw = _arr1d(a, ev_ts_key)
    if ev_tss_raw is None or a_tss_raw is None or len(ev_tss_raw) == 0:
        return np.ones(n_a, dtype=bool)
    a_tss = a_tss_raw[ma]

    # Build finite-sent validity array on vehicle_visual_odometry
    if key == "ev_pos":
        if "position[0]" not in ev or "position[1]" not in ev:
            return np.ones(n_a, dtype=bool)
        p0, p1 = _arr1d(ev, "position[0]"), _arr1d(ev, "position[1]")
        n_ev = min(len(ev_tss_raw), len(p0), len(p1))
        fin_ev = np.isfinite(p0[:n_ev]) & np.isfinite(p1[:n_ev])
    elif key == "ev_yaw":
        q_cols = [_arr1d(ev, "q[%d]" % j) for j in range(4)]
        if any(c is None for c in q_cols):
            return np.ones(n_a, dtype=bool)
        n_ev = min([len(ev_tss_raw)] + [len(c) for c in q_cols])
        fin_ev = np.ones(n_ev, dtype=bool)
        for c in q_cols:
            fin_ev &= np.isfinite(c[:n_ev])
    elif key == "ev_vel":
        if "velocity[0]" not in ev or "velocity[1]" not in ev:
            return np.ones(n_a, dtype=bool)
        v0, v1 = _arr1d(ev, "velocity[0]"), _arr1d(ev, "velocity[1]")
        n_ev = min(len(ev_tss_raw), len(v0), len(v1))
        fin_ev = np.isfinite(v0[:n_ev]) & np.isfinite(v1[:n_ev])
    else:
        return np.ones(n_a, dtype=bool)

    if n_ev == 0:
        return np.ones(n_a, dtype=bool)
    ev_tss = ev_tss_raw[:n_ev]
    ok_ev = np.isfinite(ev_tss)
    if not ok_ev.any():
        return np.ones(n_a, dtype=bool)
    idx_ev = np.where(ok_ev)[0]
    ord_ev = idx_ev[np.argsort(ev_tss[idx_ev], kind="mergesort")]
    ev_sorted = ev_tss[ord_ev]
    fin_sorted = fin_ev[ord_ev]

    pos = np.searchsorted(ev_sorted, a_tss)
    i0 = np.clip(pos - 1, 0, len(ev_sorted) - 1)
    i1 = np.clip(pos, 0, len(ev_sorted) - 1)
    d0 = np.abs(ev_sorted[i0] - a_tss)
    d1 = np.abs(ev_sorted[i1] - a_tss)
    best = np.where(d0 <= d1, i0, i1)
    best_d = np.minimum(d0, d1)
    matched = np.isfinite(a_tss) & (best_d <= 40000.0)  # <= 40 ms accounts for ~5 ms EKF2 EV delay
    # If timestamps don't overlap at all (synthetic test with unrelated clocks), fall back to sent=True
    if not matched.any():
        return np.ones(n_a, dtype=bool)
    return matched & fin_sorted[best]


_BENIGN_RESET_LIMITS = {
    "xy": 0.15,   # m
    "vxy": 0.30,  # m/s
    "z": 0.15,    # m
    "vz": 0.30,   # m/s
    "hdg": 5.0,   # deg
}


def _is_benign_reset(lbl, delta):
    if delta is None or not _is_num(delta):
        return False
    lim = _BENIGN_RESET_LIMITS.get(lbl)
    if lim is None:
        return False
    return abs(float(delta)) < lim


def _air_windows(u, land):
    air = []
    if land is None or "timestamp" not in land or "landed" not in land:
        return air
    lt = _ts(land)
    lv = land["landed"].astype(bool)
    for k in range(len(lt)):
        if not lv[k]:
            t1 = lt[k + 1] if k + 1 < len(lt) else u.last_timestamp / 1e6
            if air and abs(air[-1][1] - lt[k]) < 1e-6:
                air[-1] = (air[-1][0], t1)
            else:
                air.append((float(lt[k]), float(t1)))
    return air


def _window_masks(tt, air, margin=0.0):
    if not air:
        return [np.ones(len(tt), bool)]
    out = []
    for a, b in air:
        if b - a > 2.0 * margin:
            out.append((tt > a + margin) & (tt < b - margin))
        else:
            out.append((tt >= a) & (tt <= b))
    return out


def _mask(tt, air, margin=0.0):
    if not air:
        return np.ones(len(tt), bool)
    m = np.zeros(len(tt), bool)
    for wm in _window_masks(tt, air, margin):
        m |= wm
    return m


def _window_diffs(tt, air, margin=0.0):
    """Per-airborne-window consecutive timestamp deltas (avoids hallucinating landed pauses as gaps)."""
    dts, starts = [], []
    for wm in _window_masks(tt, air, margin):
        sub = tt[wm]
        if len(sub) >= 2:
            d = np.diff(sub)
            ok = np.isfinite(d) & (d >= 0.0)
            if ok.any():
                dts.append(d[ok])
                starts.append(sub[:-1][ok])
    if not dts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.concatenate(dts), np.concatenate(starts)


def _quat_roll_pitch_deg(q0, q1, q2, q3):
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q3 = np.asarray(q3, dtype=np.float64)
    n = np.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    ok = np.isfinite(n) & (n > 1e-9)
    if not np.any(ok):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    q0, q1, q2, q3 = q0[ok] / n[ok], q1[ok] / n[ok], q2[ok] / n[ok], q3[ok] / n[ok]
    r = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
    p = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    return np.degrees(r), np.degrees(p)


def analyze_ulog(path):
    with open(path, "rb") as fh:
        u = ULog(fh)
    return analyze_ulog_obj(u, path)


def analyze_ulog_obj(u, path=""):
    T = {(d.name, d.multi_id): d.data for d in u.data_list}
    params = dict(u.initial_parameters)
    land = _topic(T, "vehicle_land_detected")
    st = _topic(T, "vehicle_status")
    lp = _topic(T, "vehicle_local_position")
    ds = _topic(T, "distance_sensor")
    ad = _topic(T, "vehicle_air_data")
    ev = _topic(T, "vehicle_visual_odometry")
    obs = _topic(T, "obstacle_distance")
    mot = _topic(T, "actuator_motors")
    tq = _topic(T, "vehicle_torque_setpoint")
    cas = _topic(T, "control_allocator_status")
    bat = _topic(T, "battery_status")
    esc = _topic(T, "esc_status")
    cpu = _topic(T, "cpuload")
    att = _topic(T, "vehicle_attitude")
    av = _topic(T, "vehicle_angular_velocity")

    air = _air_windows(u, land)
    air_s = round(sum(b - a for a, b in air), 2)
    dur_s = round(max(0.0, (u.last_timestamp - u.start_timestamp) / 1e6), 2)
    air_dropouts = [d for d in u.dropouts if any(a <= d.timestamp / 1e6 <= b for a, b in air)]
    gnd_dropouts = [d for d in u.dropouts if not any(a <= d.timestamp / 1e6 <= b for a, b in air)]
    dropouts = {
        "count": len(u.dropouts),
        "total_ms": int(sum(d.duration for d in u.dropouts)),
        "airborne_count": len(air_dropouts),
        "airborne_ms": int(sum(d.duration for d in air_dropouts)),
        "ground_count": len(gnd_dropouts),
        "ground_ms": int(sum(d.duration for d in gnd_dropouts)),
    }

    nav_states = []
    arm_window_s = None
    if st is not None and len(st.get("timestamp", [])):
        t_st = _ts(st)
        if "nav_state" in st:
            m_st = _mask(t_st, air, 0.0)
            for s in sorted(set(st["nav_state"][m_st].tolist())):
                if _is_num(s):
                    si = int(round(float(s)))
                    nav_states.append(NAV_NAMES.get(si, str(si)))
        if "arming_state" in st:
            arm_idx = np.where(np.asarray(st["arming_state"]) == 2)[0]
            if len(arm_idx):
                arm_window_s = [round(float(t_st[arm_idx[0]]), 2), round(float(t_st[arm_idx[-1]]), 2)]

    msg_info = getattr(u, "msg_info_dict", None) or {}
    time_ref_utc = _param_int(msg_info, "time_ref_utc", 0, lo=0)

    def _clean_param(v):
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            return fv if math.isfinite(fv) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    out = {
        "file": os.path.basename(path) if path else "",
        "path": os.path.abspath(path) if path else "",
        "duration_s": dur_s,
        "airborne_s": air_s,
        "airborne_windows_s": [[round(a, 2), round(b, 2)] for a, b in air],
        "arm_window_s": arm_window_s,
        "time_ref_utc": time_ref_utc,
        "nav_states": nav_states,
        "dropouts": dropouts,
        "params": {k: _clean_param(params[k]) for k in (
            "COM_OF_LOSS_T", "COM_OBL_RC_ACT", "MAN_OVERRIDE_SPD", "CP_DIST",
            "MPC_XY_VEL_MAX", "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN",
            "EKF2_HGT_REF", "EKF2_RNG_CTRL", "EKF2_BARO_CTRL",
            "IMU_GYRO_DNF_EN", "IMU_GYRO_FFT_EN", "DSHOT_BIDIR_EDT",
            "BAT1_N_CELLS", "BAT1_A_PER_V", "BAT1_CAPACITY",
        ) if k in params},
    }

    # --- EKF2 resets & height hold ---
    ekf = {
        "resets": {},
        "benign_resets": {},
        "significant_resets": {},
        "reset_events": [],
        "max_reset_xy_cm": 0.0,
        "max_reset_vxy_ms": 0.0,
        "max_reset_z_cm": 0.0,
        "max_reset_hdg_deg": 0.0,
    }
    if lp is not None and len(lp.get("timestamp", [])):
        tl = _ts(lp)
        ml = _mask(tl, air, 0.0)
        win_idxs = [np.where(wm)[0] for wm in _window_masks(tl, air, 0.0)]
        if any(len(idx) > 1 for idx in win_idxs):
            def _mag_xy(k):
                if "delta_xy[0]" in lp and "delta_xy[1]" in lp:
                    return _rfloat(np.hypot(lp["delta_xy[0]"][k], lp["delta_xy[1]"][k]), 4)
                return None

            def _mag_vxy(k):
                if "delta_vxy[0]" in lp and "delta_vxy[1]" in lp:
                    return _rfloat(np.hypot(lp["delta_vxy[0]"][k], lp["delta_vxy[1]"][k]), 4)
                return None

            def _mag_1(field, nd, deg=False):
                def _fn(k):
                    if field not in lp:
                        return None
                    v = float(lp[field][k])
                    return _rfloat(np.degrees(v) if deg else v, nd)
                return _fn

            max_abs = {"xy": 0.0, "vxy": 0.0, "z": 0.0, "vz": 0.0, "hdg": 0.0}
            for cnt_k, lbl, mag_fn in (
                ("xy_reset_counter", "xy", _mag_xy),
                ("vxy_reset_counter", "vxy", _mag_vxy),
                ("z_reset_counter", "z", _mag_1("delta_z", 4)),
                ("vz_reset_counter", "vz", _mag_1("delta_vz", 4)),
                ("heading_reset_counter", "hdg", _mag_1("delta_heading", 2, deg=True)),
            ):
                if cnt_k not in lp:
                    continue
                cnt_tot = 0
                cnt_ben = 0
                cnt_sig = 0
                for idx in win_idxs:
                    if len(idx) <= 1:
                        continue
                    steps = np.where(np.diff(lp[cnt_k][idx]) != 0)[0]
                    cnt_tot += int(len(steps))
                    for s_i in steps:
                        kk = int(idx[s_i + 1])
                        dval = mag_fn(kk)
                        ben = _is_benign_reset(lbl, dval)
                        if ben:
                            cnt_ben += 1
                        else:
                            cnt_sig += 1
                        if dval is not None and math.isfinite(dval):
                            max_abs[lbl] = max(max_abs[lbl], abs(float(dval)))
                        ekf["reset_events"].append({
                            "type": lbl,
                            "t_s": round(float(tl[kk]), 2),
                            "delta": dval,
                            "benign": ben,
                        })
                ekf["resets"][lbl] = cnt_tot
                ekf["benign_resets"][lbl] = cnt_ben
                ekf["significant_resets"][lbl] = cnt_sig
            ekf["max_reset_xy_cm"] = _rfloat(100.0 * max_abs["xy"], 2)
            ekf["max_reset_vxy_ms"] = _rfloat(max_abs["vxy"], 3)
            ekf["max_reset_z_cm"] = _rfloat(100.0 * max_abs["z"], 2)
            ekf["max_reset_hdg_deg"] = _rfloat(max_abs["hdg"], 2)
        if ds is not None and len(ds.get("timestamp", [])) > 2 and ml.any() and "dist_bottom" in lp:
            tds = _ts(ds)
            dds = np.asarray(ds["current_distance"], dtype=np.float64)
            ok_ds = np.isfinite(tds) & np.isfinite(dds)
            if ok_ds.sum() > 2:
                dr = np.interp(tl[ml], tds[ok_ds], dds[ok_ds])
                err = _finite(np.abs(lp["dist_bottom"][ml] - dr))
                if len(err):
                    ekf["hagl_vs_rng_med_m"] = _rfloat(np.median(err), 4)
                    ekf["hagl_vs_rng_p95_m"] = _rfloat(np.percentile(err, 95), 4)
        if ad is not None and ds is not None and len(ds.get("timestamp", [])) > 2 and "baro_alt_meter" in ad:
            ta = _ts(ad)
            ma = _mask(ta, air, 2.0)
            tds = _ts(ds)
            dds = np.asarray(ds["current_distance"], dtype=np.float64)
            ok_ds = np.isfinite(tds) & np.isfinite(dds)
            if ma.sum() >= 10 and ok_ds.sum() > 2:
                rr = np.interp(ta[ma], tds[ok_ds], dds[ok_ds])
                diff = _finite(ad["baro_alt_meter"][ma] - rr)
                if len(diff) >= 10:
                    n_e = min(50, len(diff))
                    ekf["baro_drift_m"] = _rfloat(diff[-n_e:].mean() - diff[:n_e].mean(), 3)
    out["ekf"] = ekf

    # --- EV / VIO ---
    ev_info = {}
    if ev is not None and len(ev.get("timestamp", [])):
        tev = _ts(ev)
        mev = _mask(tev, air, 0.0)
        dt, tsub = _window_diffs(tev, air, 0.0)
        if mev.sum() > 2 and len(dt) > 0:
            gaps_400 = [
                {"t_s": round(float(tsub[i]), 2), "gap_ms": round(float(1e3 * dt[i]), 1)}
                for i in np.where(dt > 0.40)[0]
            ]
            pos_nan = np.isnan(ev["position[0]"][mev]) | np.isnan(ev["position[1]"][mev])
            vel_nan = np.isnan(ev["velocity[0]"][mev]) | np.isnan(ev["velocity[1]"][mev])
            ev_info = {
                "hz": round(float(1.0 / max(float(np.median(dt)), 1e-6)), 2),
                "gaps_gt_200ms": int(np.sum(dt > 0.20)),
                "gaps_gt_400ms": int(np.sum(dt > 0.40)),
                "gaps_gt_500ms": int(np.sum(dt > 0.50)),
                "max_gap_ms": round(float(1e3 * dt.max()), 1),
                "max_gap_t_s": round(float(tsub[int(np.argmax(dt))]), 2),
                "large_gaps": gaps_400[:10],
                "pos_nan_pct": round(float(100.0 * pos_nan.mean()), 2),
                "vel_nan_pct": round(float(100.0 * vel_nan.mean()), 2),
            }
        aids = {}
        for topic_name, key in (
            ("estimator_aid_src_ev_pos", "ev_pos"),
            ("estimator_aid_src_ev_vel", "ev_vel"),
            ("estimator_aid_src_ev_yaw", "ev_yaw"),
        ):
            a = _topic(T, topic_name)
            if a is None or not len(a.get("timestamp", [])):
                continue
            ma = _mask(_ts(a), air, 0.0)
            if not ma.any():
                continue
            if "innovation[0]" in a and "innovation[1]" in a:
                inn = np.hypot(a["innovation[0]"][ma], a["innovation[1]"][ma])
                tr = np.maximum(a["test_ratio[0]"][ma], a["test_ratio[1]"][ma])
            elif "innovation" in a:
                inn = np.abs(a["innovation"][ma])
                tr = a["test_ratio"][ma]
            else:
                continue
            sent = _match_ev_aid_sent(ev, a, ma, key)
            n_tot = int(len(sent))
            n_sent = int(np.sum(sent))
            no_sent_pct = _rfloat(100.0 * float(np.mean(~sent)), 2) if n_tot else 0.0

            fused_raw = np.asarray(a["fused"][ma], dtype=np.float64) if "fused" in a else np.zeros(n_tot)
            rej_raw = np.asarray(a["innovation_rejected"][ma], dtype=np.float64) if "innovation_rejected" in a else np.zeros(n_tot)
            fused_fin = _finite(fused_raw)
            rej_fin = _finite(rej_raw)
            raw_rej_pct = _rfloat(100.0 * rej_fin.mean(), 2) if len(rej_fin) else 0.0

            if n_sent > 0:
                rej_sent = _finite(rej_raw[sent])
                fused_sent = _finite(fused_raw[sent])
                real_rej_pct = _rfloat(100.0 * rej_sent.mean(), 2) if len(rej_sent) else 0.0
                real_fused_pct = _rfloat(100.0 * fused_sent.mean(), 2) if len(fused_sent) else 0.0
                inn_sent = _finite(inn[sent])
                tr_sent = _finite(tr[sent])
            else:
                real_rej_pct = 0.0
                real_fused_pct = 0.0
                inn_sent = np.zeros(0, dtype=np.float64)
                tr_sent = np.zeros(0, dtype=np.float64)

            aid_rec = {
                "fused_pct": _rfloat(100.0 * fused_fin.mean(), 2) if len(fused_fin) else 0.0,
                "real_fused_pct": real_fused_pct,
                "rejected_pct": real_rej_pct,
                "real_rejected_pct": real_rej_pct,
                "raw_rejected_pct": raw_rej_pct,
                "no_sent_pct": no_sent_pct,
                "innov_p95": _rfloat(np.percentile(inn_sent, 95), 4) if len(inn_sent) else None,
                "test_ratio_max": _rfloat(tr_sent.max(), 2) if len(tr_sent) else None,
            }
            if key == "ev_pos":
                aid_rec["no_pos_sent_pct"] = no_sent_pct
            aids[key] = aid_rec
        if aids:
            ev_info["aid_src"] = aids
    out["ev"] = ev_info

    # --- Obstacles ---
    obs_info = {}
    if obs is not None and len(obs.get("timestamp", [])):
        tobs = _ts(obs)
        mobs = _mask(tobs, air, 0.0)
        dto, _ = _window_diffs(tobs, air, 0.0)
        if mobs.sum() > 2 and len(dto) > 0:
            dcols = [obs["distances[%d]" % j][mobs] for j in range(72) if ("distances[%d]" % j) in obs]
            min_cm = None
            hit_p10 = None
            hit_p50 = None
            hit_min = None
            starved_pct = None
            if dcols and "min_distance" in obs and "max_distance" in obs:
                mat = np.vstack(dcols)
                valid = (mat >= obs["min_distance"][mobs][None, :]) & (mat < obs["max_distance"][mobs][None, :]) & (mat < 65535)
                hits = valid.sum(axis=0).astype(np.float64)
                if len(hits):
                    hit_p10 = _rfloat(np.percentile(hits, 10), 1)
                    hit_p50 = _rfloat(np.percentile(hits, 50), 1)
                    hit_min = int(hits.min())
                    starved_pct = _rfloat(100.0 * float(np.mean(hits < 8.0)), 1)
                if valid.any():
                    min_cm = int(mat[valid].min())
            obs_info = {
                "hz": round(float(1.0 / max(float(np.median(dto)), 1e-6)), 2),
                "gaps_gt_300ms": int(np.sum(dto > 0.30)),
                "max_gap_ms": round(float(1e3 * dto.max()), 1),
                "min_cm": min_cm,
                "hit_bins_p10": hit_p10,
                "hit_bins_p50": hit_p50,
                "hit_bins_min": hit_min,
                "starved_scans_pct": starved_pct,
            }
    out["obstacles"] = obs_info

    # --- Motors, IMU clipping, crash/impact signatures ---
    ctrl = {}
    if mot is not None and len(mot.get("timestamp", [])) and all(("control[%d]" % i) in mot for i in range(4)):
        tm = _ts(mot)
        mm = _mask(tm, air, 2.0)
        mm_full = _mask(tm, air, 0.0)
        if mm.any():
            m_means, m_p99s = [], []
            for i in range(4):
                fv = _finite(mot["control[%d]" % i][mm])
                m_means.append(_rfloat(fv.mean(), 3) if len(fv) else None)
                m_p99s.append(_rfloat(np.percentile(fv, 99), 3) if len(fv) else None)
            ctrl["motors_mean"] = m_means
            ctrl["motors_p99"] = m_p99s
        if mm_full.any():
            m_maxs = []
            for i in range(4):
                fv = _finite(mot["control[%d]" % i][mm_full])
                m_maxs.append(_rfloat(fv.max(), 3) if len(fv) else None)
            ctrl["motors_max"] = m_maxs
            m_mat = np.vstack([mot["control[%d]" % i][mm_full] for i in range(4)]).astype(np.float64)
            any_fin = np.any(np.isfinite(m_mat), axis=0)
            if any_fin.any():
                sub = m_mat[:, any_fin]
                sat_hi = np.nanmax(sub, axis=0) >= 0.98
                sat_lo = np.nanmin(sub, axis=0) <= 0.02
                ctrl["asymmetric_sat_samples"] = int(np.sum(sat_hi & sat_lo))
            else:
                ctrl["asymmetric_sat_samples"] = 0
    if tq is not None and len(tq.get("timestamp", [])) and all(("xyz[%d]" % i) in tq for i in range(3)):
        mt = _mask(_ts(tq), air, 2.0)
        if mt.any():
            means = []
            for i in range(3):
                fv = _finite(tq["xyz[%d]" % i][mt])
                means.append(_rfloat(fv.mean(), 4) if len(fv) else None)
            ctrl["torque_mean_xyz"] = means
    if cas is not None and len(cas.get("timestamp", [])) and "torque_setpoint_achieved" in cas:
        mc = _mask(_ts(cas), air, 0.0)
        if mc.any():
            fv = _finite(cas["torque_setpoint_achieved"][mc])
            if len(fv):
                ctrl["torque_unachieved_pct"] = _rfloat(100.0 * (1.0 - fv.mean()), 2)
    if att is not None and len(att.get("timestamp", [])) and all(("q[%d]" % i) in att for i in range(4)):
        ta = _ts(att)
        ma = _mask(ta, air, 0.0)
        if ma.any():
            r_deg, p_deg = _quat_roll_pitch_deg(*[att["q[%d]" % i][ma] for i in range(4)])
            if len(r_deg):
                ctrl["max_tilt_deg"] = _rfloat(max(float(np.max(np.abs(r_deg))), float(np.max(np.abs(p_deg)))), 1)
    clips = {}
    imu_info = {}
    _imu_raw = {}
    for i in (0, 1):
        s = _topic(T, "vehicle_imu_status", i)
        if s is None or not len(s.get("timestamp", [])):
            continue
        if all(("accel_clipping[%d]" % a) in s and len(s["accel_clipping[%d]" % a]) > 0 for a in range(3)):
            clips["imu%d" % i] = [
                int(round(float(s["accel_clipping[%d]" % a][-1]))) if _is_num(s["accel_clipping[%d]" % a][-1]) else 0
                for a in range(3)
            ]
        ti = _ts(s)
        mi = _mask(ti, air, 2.0)
        if not mi.any():
            mi = _mask(ti, air, 0.0)
        if not mi.any():
            continue
        acc_id = (
            int(s["accel_device_id"][0])
            if ("accel_device_id" in s and len(s["accel_device_id"]) and _is_num(s["accel_device_id"][0]))
            else 0
        )
        gyr_id = (
            int(s["gyro_device_id"][0])
            if ("gyro_device_id" in s and len(s["gyro_device_id"]) and _is_num(s["gyro_device_id"][0]))
            else 0
        )
        av_f = _finite(s["accel_vibration_metric"][mi]) if "accel_vibration_metric" in s else np.zeros(0)
        gv_f = _finite(s["gyro_vibration_metric"][mi]) if "gyro_vibration_metric" in s else np.zeros(0)
        cv_f = _finite(s["delta_angle_coning_metric"][mi]) if "delta_angle_coning_metric" in s else np.zeros(0)
        tv_f = _finite(s["temperature_accel"][mi]) if "temperature_accel" in s else np.zeros(0)
        a_med = float(np.median(av_f)) if len(av_f) else None
        g_med = float(np.median(gv_f)) if len(gv_f) else None
        _imu_raw[i] = (a_med, g_med)
        imu_info["imu%d" % i] = {
            "label": _imu_label(acc_id or gyr_id, i),
            "accel_device_id": acc_id,
            "gyro_device_id": gyr_id,
            "accel_vib_m_s2": _rfloat(a_med, 3),
            "gyro_vib_rad_s": _rfloat(g_med, 4),
            "coning_metric": _rfloat(np.median(cv_f), 5) if len(cv_f) else None,
            "temp_med_c": _rfloat(np.median(tv_f), 1) if len(tv_f) else None,
            "accel_clipping": clips.get("imu%d" % i),
        }
    if 0 in _imu_raw and 1 in _imu_raw:
        a0, g0 = _imu_raw[0]
        a1, g1 = _imu_raw[1]
        imu_info["accel_vib_ratio_0_1"] = _rfloat(a0 / a1, 2) if (a0 is not None and a1 is not None and a1 > 1e-6) else None
        imu_info["gyro_vib_ratio_0_1"] = _rfloat(g0 / g1, 2) if (g0 is not None and g1 is not None and g1 > 1e-6) else None
    ctrl["imu_accel_clipping"] = clips
    out["control"] = ctrl
    out["imu"] = imu_info

    # --- Battery & pack aging (R_int, steady-hover V/min slope, endurance to 3.60 V/cell) ---
    bat_info = {}
    if bat is not None and len(bat.get("timestamp", [])):
        tb = _ts(bat)
        mb = _mask(tb, air, 2.0)
        mb_full = _mask(tb, air, 0.0)
        n_cells = _param_int(params, "BAT1_N_CELLS", 4, lo=1, hi=24)
        a_per_v = _param_float(params, "BAT1_A_PER_V", 0.0)
        bat_info["n_cells"] = n_cells
        bat_info["bat1_a_per_v"] = _rfloat(a_per_v, 3)
        if air and "voltage_v" in bat:
            pre = (tb > air[0][0] - 15.0) & (tb < air[0][0] - 1.5)
            if not pre.any():
                pre = tb < air[0][0] - 1.0
            if pre.any():
                fv = _finite(bat["voltage_v"][pre])
                if len(fv):
                    bat_info["pre_arm_v"] = _rfloat(np.median(fv), 2)
            early = (tb > air[0][0] + 3.0) & (tb < air[0][0] + 15.0)
            if pre.any() and early.any():
                pv_f = _finite(bat["voltage_v"][pre])
                ev_f = _finite(bat["voltage_v"][early])
                if len(pv_f) and len(ev_f):
                    sag_v = float(np.median(pv_f)) - float(np.median(ev_f))
                    if math.isfinite(sag_v) and sag_v > 0.0:
                        bat_info["takeoff_sag_v"] = _rfloat(sag_v, 3)
                    if "current_a" in bat and math.isfinite(sag_v) and sag_v > 0.05:
                        pi_f = _finite(bat["current_a"][pre])
                        ei_f = _finite(bat["current_a"][early])
                        if len(pi_f) and len(ei_f):
                            ei_med = float(np.median(ei_f))
                            di = ei_med - float(np.median(pi_f))
                            # Gate on plausible load step (>=10 A) & hover current (>=12 A) to exclude bad BAT1_A_PER_V (log13)
                            if math.isfinite(di) and di >= 10.0 and ei_med >= 12.0:
                                r_int = sag_v / di
                                bat_info["r_int_ohm"] = _rfloat(r_int, 4)
                                bat_info["r_int_per_cell_mohm"] = _rfloat(1000.0 * r_int / max(n_cells, 1), 1)
        if mb_full.any() and "voltage_v" in bat:
            v_f = _finite(bat["voltage_v"][mb_full])
            if len(v_f):
                bat_info["start_v"] = _rfloat(v_f[0], 2)
                bat_info["end_v"] = _rfloat(v_f[-1], 2)
                vmin = float(v_f.min())
                bat_info["min_v"] = _rfloat(vmin, 2)
                bat_info["min_v_per_cell"] = _rfloat(vmin / max(n_cells, 1), 3)
        if mb.any():
            if "current_a" in bat:
                c_m = _finite(bat["current_a"][mb])
                if len(c_m):
                    bat_info["hover_i_med_a"] = _rfloat(np.median(c_m), 2)
                    bat_info["hover_i_max_a"] = _rfloat(c_m.max(), 2)
            if "discharged_mah" in bat:
                mah_f = _finite(bat["discharged_mah"][mb])
                if len(mah_f):
                    bat_info["discharged_mah"] = _rfloat(mah_f[-1] - mah_f[0], 1)
            if "voltage_v" in bat:
                vv_all = np.asarray(bat["voltage_v"], dtype=np.float64)
                if air:
                    w_a, w_b = max(air, key=lambda ab: ab[1] - ab[0])
                    m0 = 15.0 if (w_b - w_a) >= 75.0 else 2.0
                    m_sl = (tb > w_a + m0) & (tb < w_b - 2.0)
                else:
                    w_a = float(tb[mb][0])
                    m_sl = mb
                ok_sl = m_sl & np.isfinite(tb) & np.isfinite(vv_all)
                if ok_sl.sum() > 10 and (tb[ok_sl][-1] - tb[ok_sl][0]) > 30.0:
                    t_sl = tb[ok_sl]
                    v_sl = vv_all[ok_sl]
                    t0 = float(t_sl[0])
                    span_s = float(t_sl[-1] - t0)
                    slope_s, v_fit0 = np.polyfit(t_sl - t0, v_sl, 1)
                    slope_min = float(slope_s) * 60.0
                    bat_info["v_slope_v_per_min"] = _rfloat(slope_min, 3)
                    if air and span_s >= 60.0 and math.isfinite(slope_min) and slope_min < -0.02:
                        v_thr = 3.60 * max(n_cells, 1)
                        end_min = ((t0 - w_a) / 60.0) + max(0.0, (float(v_fit0) - v_thr) / (-slope_min))
                        v_fit_end = float(v_fit0) + float(slope_s) * span_s
                        rem_min = max(0.0, (v_fit_end - v_thr) / (-slope_min))
                        bat_info["est_endurance_3_60v_min"] = _rfloat(end_min, 2)
                        bat_info["est_rem_3_60v_min"] = _rfloat(rem_min, 2)
        rls_res = _run_battery_rls(bat, params, air)
        if rls_res:
            bat_info.update(rls_res)
    out["battery"] = bat_info

    # --- ESC telemetry & AM32 EDT drift discrimination ---
    esc_info = {}
    if esc is not None and len(esc.get("timestamp", [])):
        te = _ts(esc)
        me = _mask(te, air, 0.0)
        if me.any():
            bat_at_e = None
            if bat is not None and len(bat.get("timestamp", [])) and "voltage_v" in bat:
                tb_e = _ts(bat)
                vb_e = np.asarray(bat["voltage_v"], dtype=np.float64)
                ok_b = np.isfinite(tb_e) & np.isfinite(vb_e)
                if ok_b.any():
                    bat_at_e = np.interp(te[me], tb_e[ok_b], vb_e[ok_b])
            per_esc = []
            max_ratio = None
            min_ratio = None
            max_abs_diff = None
            max_t = None
            corrs = []
            for idx in range(4):
                tk = "esc[%d].esc_temperature" % idx
                vk = "esc[%d].esc_voltage" % idx
                rk = "esc[%d].esc_rpm" % idx
                if tk not in esc:
                    continue
                tv = np.asarray(esc[tk][me], dtype=np.float64)
                vv = np.asarray(esc[vk][me], dtype=np.float64) if vk in esc else None
                rv = np.asarray(esc[rk][me], dtype=np.float64) if rk in esc else None
                tv_f = _finite(tv)
                tmed_i = _rfloat(np.median(tv_f), 1) if len(tv_f) else None
                tmax_i = _rfloat(tv_f.max(), 1) if len(tv_f) else None
                if tmax_i is not None:
                    max_t = tmax_i if max_t is None else max(max_t, tmax_i)
                rec = {"idx": idx, "temp_med_c": tmed_i, "temp_max_c": tmax_i}
                if rv is not None:
                    rv_f = _finite(rv)
                    if len(rv_f):
                        rec["rpm_med"] = int(round(float(np.median(rv_f))))
                        rec["rpm_max"] = int(round(float(rv_f.max())))
                if vv is not None and bat_at_e is not None:
                    ok = np.isfinite(bat_at_e) & np.isfinite(vv) & (bat_at_e > 5.0) & (vv > 1.0)
                    if ok.any():
                        rat = vv[ok] / bat_at_e[ok]
                        diff = np.abs(vv[ok] - bat_at_e[ok])
                        p95_r = float(np.percentile(rat, 95))
                        p05_r = float(np.percentile(rat, 5))
                        p95_d = float(np.percentile(diff, 95))
                        max_ratio = p95_r if max_ratio is None else max(max_ratio, p95_r)
                        min_ratio = p05_r if min_ratio is None else min(min_ratio, p05_r)
                        max_abs_diff = p95_d if max_abs_diff is None else max(max_abs_diff, p95_d)
                        rec["esc_v_med"] = _rfloat(np.median(vv[ok]), 2)
                        rec["v_ratio_p95"] = _rfloat(p95_r, 3)
                        ok_c = ok & np.isfinite(tv)
                        if ok_c.sum() > 20:
                            rat_c = vv[ok_c] / bat_at_e[ok_c]
                            if np.std(rat_c) > 1e-4 and np.std(tv[ok_c]) > 0.5:
                                c = float(np.corrcoef(rat_c, tv[ok_c])[0, 1])
                                if math.isfinite(c):
                                    rec["corr_vratio_temp"] = round(c, 3)
                                    corrs.append(c)
                per_esc.append(rec)
            has_v = (min_ratio is not None and max_ratio is not None)
            edt_suspect = bool(has_v and ((max_ratio > 1.10) or (min_ratio < 0.90) or (max_abs_diff > 1.5)))
            verdict = "OK"
            if edt_suspect:
                verdict = "AM32_EDT_DRIFT_SUSPECT"
            elif max_t is not None and max_t >= 100.0:
                verdict = "OVERHEAT_CRIT"
            elif max_t is not None and max_t >= 90.0:
                verdict = "OVERHEAT_WARN"
            esc_info = {
                "verdict": verdict,
                "edt_suspect": edt_suspect,
                "max_temp_c": max_t,
                "v_ratio_range": [round(min_ratio, 3), round(max_ratio, 3)] if has_v else None,
                "v_abs_diff_p95_v": round(max_abs_diff, 2) if max_abs_diff is not None else None,
                "corr_vratio_temp_med": _rfloat(np.median(corrs), 3) if corrs else None,
                "escs": per_esc,
            }
    out["esc"] = esc_info
    out["propulsion"] = _run_bldc_prop_slip(esc, mot, bat)
    out["resonance"] = _run_goertzel_resonance(av, mot, air)
    out["physics"] = _run_flight_physics(
        att, lp, mot, bat, esc, air, esc_edt_suspect=bool(esc_info.get("edt_suspect"))
    )

    # --- CPU & logged messages ---
    cpu_info = {}
    if cpu is not None and len(cpu.get("timestamp", [])) and "load" in cpu:
        mcpu = _mask(_ts(cpu), air, 0.0)
        if mcpu.any():
            ld = _finite(100.0 * cpu["load"][mcpu])
            ram = _finite(100.0 * cpu["ram_usage"][mcpu]) if "ram_usage" in cpu else np.zeros(0)
            if len(ld):
                cpu_info = {
                    "load_med_pct": _rfloat(np.median(ld), 1),
                    "load_p95_pct": _rfloat(np.percentile(ld, 95), 1),
                    "load_max_pct": _rfloat(ld.max(), 1),
                    "ram_med_pct": _rfloat(np.median(ram), 1) if len(ram) else None,
                }
    out["cpu"] = cpu_info

    dds_disconnects = 0
    dds_disconnects_air = 0
    esc_temp_warns = 0
    warn_samples = []
    for lm in u.logged_messages:
        txt = lm.message or ""
        t_lm = lm.timestamp / 1e6
        in_air = any(a <= t_lm <= b for a, b in air)
        if "No ping response" in txt:
            dds_disconnects += 1
            if in_air:
                dds_disconnects_air += 1
        if "ESC" in txt and ("temp" in txt.lower() or "over" in txt.lower()):
            esc_temp_warns += 1
        lvl = ord(lm.log_level) if isinstance(lm.log_level, str) and len(lm.log_level) == 1 else lm.log_level
        if isinstance(lvl, int) and lvl <= 52 and len(warn_samples) < 12:  # <= WARNING ('4' = ASCII 52)
            warn_samples.append({"t_s": round(t_lm, 2), "msg": txt})
    out["logged_messages"] = {
        "dds_no_ping_count": dds_disconnects,
        "dds_no_ping_airborne": dds_disconnects_air,
        "esc_temp_warn_count": esc_temp_warns,
        "sample_warnings": warn_samples,
    }
    return out


def _extract_console_armed_segments(flights):
    """Extract contiguous armed segments from console.jsonl flight records."""
    segs = []
    in_arm = False
    cur = None
    last_arm_t = None
    last_reanchor_before = 0
    last_builds_before = 0

    for idx, r in enumerate(flights):
        t = float(r["t"]) if _is_num(r.get("t")) else None
        if t is None:
            continue
        d = r.get("data") or {}
        jt = float(d["jetson_clock_s"]) if _is_num(d.get("jetson_clock_s")) else None
        vp = d.get("vio_px4") or {}
        fc = vp.get("fc") or {}
        st = fc.get("status") or {}
        bat = fc.get("battery") or {}
        bv = float(bat["voltage_v"]) if _is_num(bat.get("voltage_v")) else None
        armed = (st.get("arming_state") == 2)
        try:
            reanc = int(vp.get("reanchors") or 0)
        except (TypeError, ValueError, OverflowError):
            reanc = 0
        sm = vp.get("self_map") or {}
        try:
            blds = int(sm.get("builds") or 0)
        except (TypeError, ValueError, OverflowError):
            blds = 0

        if armed:
            if not in_arm:
                # Merge brief (< 3.5 s) telemetry hiccup into previous segment
                if segs and (t - segs[-1]["t1"]) < 3.5:
                    cur = segs.pop()
                else:
                    cur = {
                        "t0": t, "t1": t, "j0": jt, "j1": jt,
                        "vs": [], "n": 0,
                        "reanchor_base": last_reanchor_before,
                        "builds_base": last_builds_before,
                    }
                in_arm = True
            cur["t1"] = t
            if jt is not None:
                if cur["j0"] is None:
                    cur["j0"] = jt
                cur["j1"] = jt
            if bv is not None and bv > 6.0:
                cur["vs"].append(bv)
            cur["n"] += 1
            last_arm_t = t
        else:
            if in_arm and cur is not None:
                segs.append(cur)
                cur = None
                in_arm = False
            last_reanchor_before = max(last_reanchor_before, reanc)
            last_builds_before = max(last_builds_before, blds)

    if in_arm and cur is not None:
        segs.append(cur)

    for s in segs:
        s["dur_s"] = max(0.0, s["t1"] - s["t0"])
        s["v_med"] = float(np.median(s["vs"])) if s["vs"] else None
    return segs


def _match_console_segment(segs, ulog_meta):
    """Match a ULog flight to one armed segment in a multi-flight console.jsonl."""
    if not segs or not isinstance(ulog_meta, dict):
        return None
    arm_w = ulog_meta.get("arm_window_s")
    ref_dur = None
    if isinstance(arm_w, (list, tuple)) and len(arm_w) == 2:
        ref_dur = max(0.0, float(arm_w[1]) - float(arm_w[0]))
    if ref_dur is None or ref_dur < 1.0:
        ref_dur = float(ulog_meta.get("airborne_s") or 0.0)
    if ref_dur < 2.0:
        return None

    utc_s = float(ulog_meta.get("time_ref_utc") or 0) / 1e6
    bat_v_ref = None
    v_start = ulog_meta.get("v_start")
    v_end = ulog_meta.get("v_end")
    if _is_num(v_start) and _is_num(v_end):
        bat_v_ref = 0.5 * (float(v_start) + float(v_end))
    elif _is_num(v_start):
        bat_v_ref = float(v_start)

    best_idx = None
    best_score = None
    for i, s in enumerate(segs):
        dur_err = abs(s["dur_s"] - ref_dur)
        score = dur_err
        if utc_s > 1e9:
            # Prefer UTC overlap when PX4 had valid wall-clock UTC
            if not (s["t0"] - 120.0 <= utc_s <= s["t1"] + 120.0):
                score += 1000.0
        if bat_v_ref is not None and s["v_med"] is not None:
            score += 12.0 * abs(s["v_med"] - bat_v_ref)
        if best_score is None or score < best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None
    dur_err_best = abs(segs[best_idx]["dur_s"] - ref_dur)
    if dur_err_best > max(15.0, 0.35 * ref_dur):
        return None
    return best_idx


def analyze_console(path, ulog_meta=None):
    records = []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except Exception:
                pass
    flights_all = [r for r in records if r.get("kind") == "flight"]
    if not flights_all:
        return {"file": os.path.basename(path), "flight_samples": 0}

    segs = _extract_console_armed_segments(flights_all)
    sliced = False
    matched_idx = None
    reanchor_base = 0
    builds_base = 0
    win_bounds = None
    jetson_win = None
    flights = flights_all

    if ulog_meta is not None and len(segs) >= 2:
        matched_idx = _match_console_segment(segs, ulog_meta)
        if matched_idx is not None:
            seg = segs[matched_idx]
            lo = seg["t0"] - 10.0
            hi = seg["t1"] + 10.0
            if matched_idx > 0:
                lo = max(lo, 0.5 * (segs[matched_idx - 1]["t1"] + seg["t0"]))
            if matched_idx + 1 < len(segs):
                hi = min(hi, 0.5 * (seg["t1"] + segs[matched_idx + 1]["t0"]))
            sub = [r for r in flights_all if _is_num(r.get("t")) and lo <= float(r["t"]) <= hi]
            if sub:
                flights = sub
                sliced = True
                reanchor_base = seg["reanchor_base"]
                builds_base = seg["builds_base"]
                win_bounds = [round(lo, 1), round(hi, 1)]
                if seg["j0"] is not None and seg["j1"] is not None:
                    jetson_win = [round(seg["j0"] - 5.0, 1), round(seg["j1"] + 5.0, 1)]
    elif len(segs) == 1 and segs[0]["j0"] is not None and segs[0]["j1"] is not None:
        jetson_win = [round(segs[0]["j0"] - 5.0, 1), round(segs[0]["j1"] + 5.0, 1)]

    ts = [float(r["t"]) for r in flights if _is_num(r.get("t"))]
    poll_dt = np.diff(ts) if len(ts) > 1 else np.array([])
    poll_dt_pos = poll_dt[poll_dt >= 0.0] if len(poll_dt) else np.array([])
    rtts = []
    skews = []
    armed_n = 0
    src_counts = {}
    reanchor_max = 0
    map_builds_max = 0
    belly_moving = 0
    belly_weak_moving = 0
    belly_still = 0
    belly_weak_still = 0
    prev_src = None
    src_switches = 0

    for r in flights:
        lk = r.get("link") or {}
        if _is_num(lk.get("rtt_ms")):
            rtts.append(float(lk["rtt_ms"]))
        if _is_num(r.get("jetson_clock_skew_s")):
            skews.append(float(r["jetson_clock_skew_s"]))

        d = r.get("data") or {}
        vp = d.get("vio_px4") or {}
        if _is_num(d.get("jetson_clock_s")) and _is_num(r.get("t")):
            skews.append(float(d["jetson_clock_s"]) - float(r["t"]))
        elif _is_num(vp.get("t")) and _is_num(r.get("t")):
            skews.append(float(vp["t"]) - float(r["t"]))

        fc = vp.get("fc") or {}
        st = fc.get("status") or {}
        armed = (st.get("arming_state") == 2)
        if not armed:
            continue
        armed_n += 1
        src = vp.get("source") or "unknown"
        src_counts[src] = src_counts.get(src, 0) + 1
        if prev_src is not None and src != prev_src:
            src_switches += 1
        prev_src = src
        try:
            reanchor_max = max(reanchor_max, int(vp.get("reanchors") or 0))
        except (TypeError, ValueError, OverflowError):
            pass
        sm = vp.get("self_map") or {}
        try:
            map_builds_max = max(map_builds_max, int(sm.get("builds") or 0))
        except (TypeError, ValueError, OverflowError):
            pass

        bel = vp.get("belly") or {}
        bwhy = str(bel.get("why") or "")
        ev_v = vp.get("ekf_vel")
        if isinstance(ev_v, (list, tuple)) and len(ev_v) >= 2 and all(_is_num(x) for x in ev_v[:2]):
            spd = math.hypot(float(ev_v[0]), float(ev_v[1]))
            if spd >= 0.15:
                belly_moving += 1
                if "weak" in bwhy:
                    belly_weak_moving += 1
            else:
                belly_still += 1
                if "weak" in bwhy:
                    belly_weak_still += 1

    reanchor_cnt = max(0, reanchor_max - reanchor_base) if sliced else reanchor_max
    builds_cnt = max(0, map_builds_max - builds_base) if sliced else map_builds_max

    out = {
        "file": os.path.basename(path),
        "flight_samples": len(flights),
        "armed_samples": armed_n,
        "duration_s": round(max(0.0, ts[-1] - ts[0]), 1) if len(ts) > 1 else 0.0,
        "poll_gaps_gt_1_5s": int(np.sum(poll_dt_pos > 1.5)) if len(poll_dt_pos) else 0,
        "poll_max_gap_s": round(float(poll_dt_pos.max()), 2) if len(poll_dt_pos) else 0.0,
        "link_rtt_ms": {
            "p50": round(float(np.median(rtts)), 1),
            "p95": round(float(np.percentile(rtts, 95)), 1),
            "max": round(float(max(rtts)), 1),
        } if rtts else None,
        "jetson_clock_skew_s": round(float(np.median(skews)), 1) if skews else None,
        "armed_sources": src_counts,
        "armed_source_switches": src_switches,
        "reanchor_count": reanchor_cnt,
        "self_map_builds": builds_cnt,
        "belly_weak_moving_pct": round(100.0 * belly_weak_moving / belly_moving, 1) if belly_moving else None,
        "belly_weak_still_pct": round(100.0 * belly_weak_still / belly_still, 1) if belly_still else None,
        "sliced_to_flight": sliced,
        "total_segments": len(segs),
    }
    if sliced:
        out["matched_segment_idx"] = matched_idx
        out["window_s"] = win_bounds
        out["reanchor_cumulative_max"] = reanchor_max
    if jetson_win is not None:
        out["jetson_window_s"] = jetson_win
    return out


def analyze_jetson_dir(jdir, jetson_window_s=None):
    """Ingest Jetson sidecar logs (vio_live.log, belly_flow_*.csv, pos_lidar_*.csv)."""
    if not jdir or not os.path.isdir(jdir):
        return {}
    out = {"dir": os.path.abspath(jdir)}

    # 1. vio_live.log: IR camera overruns, drops, stalls, stamp lag
    vio_log = os.path.join(jdir, "vio_live.log")
    if os.path.isfile(vio_log):
        overruns = []
        drops = []
        stalls = []
        lags = []
        try:
            with open(vio_log, "r", errors="ignore") as fp:
                for line in fp:
                    m = re.search(
                        r"dropped\s+(\d+),\s+overrun\s+(\d+),\s+split\s+(\d+),\s+stalls\s+(\d+)",
                        line,
                    )
                    if m:
                        drops.append(int(m.group(1)))
                        overruns.append(int(m.group(2)))
                        stalls.append(int(m.group(4)))
                    ml = re.search(r"stamp lag\s+([0-9.]+)\s*ms", line)
                    if ml:
                        v = float(ml.group(1))
                        if math.isfinite(v):
                            lags.append(v)
        except OSError:
            pass
        if overruns or lags:
            out["vio_live"] = {
                "status_lines": len(overruns),
                "ir_overruns_total": max(overruns) if overruns else 0,
                "ir_dropped_total": max(drops) if drops else 0,
                "ir_stalls_total": max(stalls) if stalls else 0,
                "stamp_lag_p50_ms": _rfloat(np.percentile(lags, 50), 1) if lags else None,
                "stamp_lag_p95_ms": _rfloat(np.percentile(lags, 95), 1) if lags else None,
            }

    def _in_win(t_val):
        if jetson_window_s is None:
            return True
        return jetson_window_s[0] <= t_val <= jetson_window_s[1]

    # 2. belly_flow_*.csv: proc_ms p50/p95/max
    bf_files = sorted(glob.glob(os.path.join(jdir, "belly_flow_*.csv")))
    if bf_files:
        pms_all = []
        pms_win = []
        nin_all = []
        nin_win = []
        for bf in bf_files:
            try:
                with open(bf, "r", errors="ignore") as fp:
                    rdr = csv.DictReader(fp)
                    for row in rdr:
                        try:
                            pm = float(row.get("proc_ms", "nan"))
                            if not math.isfinite(pm):
                                continue
                            tv = float(row.get("t", "nan"))
                            ni = float(row.get("nin", "nan"))
                        except (TypeError, ValueError):
                            continue
                        pms_all.append(pm)
                        if math.isfinite(ni):
                            nin_all.append(ni)
                        if math.isfinite(tv) and _in_win(tv):
                            pms_win.append(pm)
                            if math.isfinite(ni):
                                nin_win.append(ni)
            except OSError:
                pass
        use_win = (jetson_window_s is not None and len(pms_win) >= 10)
        pms = np.asarray(pms_win if use_win else pms_all, dtype=np.float64)
        nins = np.asarray(nin_win if use_win else nin_all, dtype=np.float64)
        if len(pms):
            out["belly_flow"] = {
                "files": [os.path.basename(f) for f in bf_files],
                "samples": int(len(pms)),
                "sliced": bool(use_win),
                "proc_ms_p50": _rfloat(np.percentile(pms, 50), 1),
                "proc_ms_p95": _rfloat(np.percentile(pms, 95), 1),
                "proc_ms_max": _rfloat(float(np.max(pms)), 1),
                "nin_p50": _rfloat(np.percentile(nins, 50), 1) if len(nins) else None,
            }

    # 3. pos_lidar_*.csv: icp_ms p50/p90/max, n_raw p10/p50
    pl_files = sorted(glob.glob(os.path.join(jdir, "pos_lidar_*.csv")))
    if pl_files:
        icp_all, icp_win = [], []
        nr_all, nr_win = [], []
        st_all, st_win = {}, {}
        for pf in pl_files:
            try:
                with open(pf, "r", errors="ignore") as fp:
                    rdr = csv.DictReader(fp)
                    for row in rdr:
                        s_val = str(row.get("status") or "").strip()
                        try:
                            tv = float(row.get("t_scan", "nan"))
                            im = float(row.get("icp_ms", "nan"))
                            nr = float(row.get("n_raw", "nan"))
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(im):
                            icp_all.append(im)
                        if math.isfinite(nr):
                            nr_all.append(nr)
                        if s_val:
                            st_all[s_val] = st_all.get(s_val, 0) + 1
                        if math.isfinite(tv) and _in_win(tv):
                            if math.isfinite(im):
                                icp_win.append(im)
                            if math.isfinite(nr):
                                nr_win.append(nr)
                            if s_val:
                                st_win[s_val] = st_win.get(s_val, 0) + 1
            except OSError:
                pass
        use_win = (jetson_window_s is not None and len(icp_win) >= 10)
        icp = np.asarray(icp_win if use_win else icp_all, dtype=np.float64)
        nr = np.asarray(nr_win if use_win else nr_all, dtype=np.float64)
        sts = st_win if use_win else st_all
        if len(icp) or len(nr):
            n_st = sum(sts.values())
            ok_cnt = sts.get("ok", 0) + sts.get("init", 0) + sts.get("relock", 0)
            bad_cnt = sts.get("bad_fix", 0)
            out["pos_lidar"] = {
                "files": [os.path.basename(f) for f in pl_files],
                "scans": int(max(len(icp), len(nr), n_st)),
                "sliced": bool(use_win),
                "icp_ms_p50": _rfloat(np.percentile(icp, 50), 1) if len(icp) else None,
                "icp_ms_p90": _rfloat(np.percentile(icp, 90), 1) if len(icp) else None,
                "icp_ms_max": _rfloat(float(np.max(icp)), 1) if len(icp) else None,
                "n_raw_p10": _rfloat(np.percentile(nr, 10), 1) if len(nr) else None,
                "n_raw_p50": _rfloat(np.percentile(nr, 50), 1) if len(nr) else None,
                "ok_pct": _rfloat(100.0 * ok_cnt / n_st, 1) if n_st else None,
                "bad_fix_pct": _rfloat(100.0 * bad_cnt / n_st, 1) if n_st else None,
                "status_counts": sts,
            }

    return out if len(out) > 1 else {}


def build_findings(rep):
    findings = []
    def add(sev, area, msg):
        findings.append({"severity": sev, "area": area, "message": msg})

    # --- SD-card dropouts (distinguish airborne vs ground-only) ---
    drp = rep.get("dropouts") or {}
    air_d_cnt = int(drp.get("airborne_count", 0))
    air_d_ms = int(drp.get("airborne_ms", 0))
    gnd_d_cnt = int(drp.get("ground_count", drp.get("count", 0) - air_d_cnt))
    gnd_d_ms = int(drp.get("ground_ms", drp.get("total_ms", 0) - air_d_ms))
    if air_d_cnt > 0:
        sev_d = "FAIL" if (air_d_ms >= 500 or air_d_cnt >= 5) else "WARN"
        add(sev_d, "sd", "airborne SD-card dropouts: %d (%d ms); ground: %d (%d ms)" % (
            air_d_cnt, air_d_ms, gnd_d_cnt, gnd_d_ms))
    elif gnd_d_cnt > 0:
        sev_d = "WARN" if (gnd_d_ms >= 1000 or gnd_d_cnt >= 10) else "INFO"
        add(sev_d, "sd", "ground-only SD-card dropouts: %d (%d ms, 0 airborne)" % (gnd_d_cnt, gnd_d_ms))

    # --- EKF2 resets (partition benign re-anchors vs significant jumps) ---
    ekf = rep.get("ekf") or {}
    rst = ekf.get("resets") or {}
    sig_rst = ekf.get("significant_resets")
    ben_rst = ekf.get("benign_resets")
    if isinstance(sig_rst, dict):
        sig_tot = sum(sig_rst.values())
        ben_tot = sum((ben_rst or {}).values())
    else:
        sig_tot = sum(rst.values())
        ben_tot = 0
        sig_rst = rst
    max_xy_cm = ekf.get("max_reset_xy_cm")
    max_vxy = ekf.get("max_reset_vxy_ms")
    mag_note = ""
    if max_xy_cm is not None or max_vxy is not None:
        mag_note = " (max xy=%.1f cm, vxy=%.3f m/s)" % (
            float(max_xy_cm or 0.0), float(max_vxy or 0.0))
    if sig_tot > 0:
        sig_str = ", ".join("%s=%d" % (k, v) for k, v in sig_rst.items() if v)
        add("WARN" if sig_tot <= 2 else "FAIL", "ekf",
            "significant airborne EKF resets: %s%s" % (sig_str, mag_note))
    elif ben_tot > 0:
        ben_str = ", ".join("%s=%d" % (k, v) for k, v in (ben_rst or {}).items() if v)
        add("INFO", "ekf",
            "benign airborne EKF re-anchor resets: %s%s — all <15 cm / <0.30 m/s / <5 deg" % (
                ben_str, mag_note))
    else:
        add("PASS", "ekf", "0 airborne EKF resets")

    # --- EV / VIO stream gaps & real rejections ---
    ev = rep.get("ev") or {}
    if ev and "hz" in ev:
        g500 = ev.get("gaps_gt_500ms")
        if g500 is None:
            g500 = ev.get("gaps_gt_400ms", 0) if (ev.get("max_gap_ms") or 0.0) > 500.0 else 0
        if g500 > 0:
            add("FAIL", "ev", "EV stream had %d gaps >500 ms (max %.0f ms at %.1f s)" % (
                g500, ev["max_gap_ms"], ev["max_gap_t_s"]))
        elif ev.get("gaps_gt_400ms", 0) > 0:
            add("WARN", "ev", "EV stream had %d gaps 400-500 ms (max %.0f ms at %.1f s)" % (
                ev["gaps_gt_400ms"], ev["max_gap_ms"], ev["max_gap_t_s"]))
        elif ev.get("gaps_gt_200ms", 0) > 0:
            add("WARN", "ev", "EV stream had %d gaps >200 ms (max %.0f ms)" % (
                ev["gaps_gt_200ms"], ev["max_gap_ms"]))
        else:
            add("PASS", "ev", "EV stream %.1f Hz, max gap %.0f ms" % (ev["hz"], ev["max_gap_ms"]))
        if ev.get("pos_nan_pct", 0.0) > 2.0:
            add("WARN", "ev", "EV position NaN %.1f%% of airborne samples" % ev["pos_nan_pct"])
        for ak, adict in (ev.get("aid_src") or {}).items():
            r_rej = adict.get("real_rejected_pct", adict.get("rejected_pct", 0.0))
            if r_rej is not None and r_rej > 5.0:
                add("WARN", "ev", "%s real innovation rejections %.1f%% (p95_innov=%s, max_tr=%s)" % (
                    ak, r_rej, adict.get("innov_p95"), adict.get("test_ratio_max")))

    # --- Obstacles & lidar bin starvation ---
    obs = rep.get("obstacles") or {}
    if obs and "hz" in obs:
        if obs.get("gaps_gt_300ms", 0) > 0:
            add("WARN", "obstacles", "obstacle_distance had %d gaps >300 ms (max %.0f ms)" % (
                obs["gaps_gt_300ms"], obs["max_gap_ms"]))
        else:
            add("PASS", "obstacles", "obstacle_distance %.1f Hz, max gap %.0f ms, min %s cm" % (
                obs["hz"], obs["max_gap_ms"], obs["min_cm"]))
        hp10 = obs.get("hit_bins_p10")
        hp50 = obs.get("hit_bins_p50")
        if hp10 is not None and hp10 < 5.0:
            add("WARN", "obstacles",
                "lidar/obstacle bin starvation: p10 %.1f / p50 %.1f hit bins per scan (%.1f%% <8 bins)" % (
                    hp10, float(hp50 or 0.0), float(obs.get("starved_scans_pct") or 0.0)))

    ctrl = rep.get("control") or {}
    if ctrl.get("asymmetric_sat_samples", 0) > 0 or (ctrl.get("max_tilt_deg") or 0) > 45.0:
        add("FAIL", "control", "crash/cutout signature: asymmetric motor saturation %d samples, max tilt %.1f deg" % (
            ctrl.get("asymmetric_sat_samples", 0), ctrl.get("max_tilt_deg") or 0.0))
    tq_xyz = ctrl.get("torque_mean_xyz")
    if tq_xyz and len(tq_xyz) >= 3 and tq_xyz[2] is not None and abs(tq_xyz[2]) > 0.025:
        add("WARN", "control", "large yaw torque trim %.4f (check motor alignment/ESC balance)" % tq_xyz[2])

    p = rep.get("params") or {}
    fft_en = p.get("IMU_GYRO_FFT_EN")
    dnf_en = p.get("IMU_GYRO_DNF_EN")
    if (_is_num(fft_en) and int(round(float(fft_en))) == 0) or (
            _is_num(dnf_en) and not (int(round(float(dnf_en))) & 2)):
        add("WARN", "imu",
            "IMU_GYRO_FFT_EN=%s, IMU_GYRO_DNF_EN=%s: FFT notch OFF excites Tarot T810 41-46 / 61-67 Hz "
            "frame modes (log19/20: 3.8x motor chatter, 4.2x ICM42688P vib for only 2.0%% CPU); keep "
            "IMU_GYRO_FFT_EN=1 and use SPI1 DMA for FC CPU relief" % (fft_en, dnf_en))

    imu = rep.get("imu") or {}
    im0, im1 = imu.get("imu0"), imu.get("imu1")
    if isinstance(im0, dict) and isinstance(im1, dict):
        a0, a1 = im0.get("accel_vib_m_s2"), im1.get("accel_vib_m_s2")
        g0, g1 = im0.get("gyro_vib_rad_s"), im1.get("gyro_vib_rad_s")
        a_rat = imu.get("accel_vib_ratio_0_1")
        g_rat = imu.get("gyro_vib_ratio_0_1")
        l0, l1 = im0.get("label") or "imu0", im1.get("label") or "imu1"
        high_vib = bool(
            (a0 is not None and a0 >= 2.5)
            or (g0 is not None and g0 >= 0.15)
            or (g_rat is not None and g_rat >= 15.0 and g0 is not None and g0 >= 0.12)
        )
        add("WARN" if high_vib else "PASS", "imu",
            "dual-IMU vib %s/%s: acc %s/%s m/s2 (%sx), gyro %s/%s rad/s (%sx)%s" % (
                l0, l1, a0, a1, a_rat if a_rat is not None else "-",
                g0, g1, g_rat if g_rat is not None else "-",
                " — elevated frame resonance (verify IMU_GYRO_FFT_EN=1)" if high_vib else ""))

    bat = rep.get("battery") or {}
    if bat.get("min_v_per_cell") is not None:
        vpc = bat["min_v_per_cell"]
        if vpc < 3.55:
            oc_note = (" (sag-comp OCV min %.3f V/c)" % bat["min_v_cell_oc"]) if bat.get("min_v_cell_oc") is not None else ""
            add("WARN", "battery", "battery dipped to %.2f V (%.2f V/cell)%s" % (bat["min_v"], vpc, oc_note))
        if rep.get("airborne_s", 0) > 10 and (bat.get("hover_i_med_a") or 99) < 12.0 and (bat.get("min_v") or 0) > 10.0:
            add("WARN", "battery", "hover current %.1f A implausibly low for 4S quad (BAT1_A_PER_V=%.1f; recalibrate with clamp meter)" % (
                bat["hover_i_med_a"], bat.get("bat1_a_per_v") or 0.0))
    r_cell = bat.get("r_int_per_cell_mohm")
    v_sl = bat.get("v_slope_v_per_min")
    end_360 = bat.get("est_endurance_3_60v_min")
    if r_cell is not None or end_360 is not None:
        aging_warn = bool(
            (r_cell is not None and r_cell >= 12.0)
            or (v_sl is not None and v_sl <= -0.38)
            or (end_360 is not None and end_360 < 4.5)
        )
        aging_info = bool(
            (r_cell is not None and r_cell >= 9.0)
            or (end_360 is not None and end_360 < 5.5)
        )
        if aging_warn or aging_info:
            parts = []
            if bat.get("r_int_ohm") is not None and r_cell is not None:
                parts.append("R_int %.4f ohm (%.1f mOhm/cell)" % (bat["r_int_ohm"], r_cell))
            if v_sl is not None:
                parts.append("slope %.3f V/min" % v_sl)
            if end_360 is not None:
                parts.append("est %.2f min to 3.60 V/cell" % end_360)
            add("WARN" if aging_warn else "INFO", "battery",
                "pack aging: %s" % ", ".join(parts))

    esc = rep.get("esc") or {}
    if esc:
        v = esc.get("verdict")
        tmax_s = ("%.1f C" % esc["max_temp_c"]) if esc.get("max_temp_c") is not None else "n/a"
        vr = esc.get("v_ratio_range")
        if v == "AM32_EDT_DRIFT_SUSPECT":
            vr_s = ("esc_V/bat_V %.2f..%.2fx" % (vr[0], vr[1])) if vr else "esc_V/bat_V n/a"
            add("INFO", "esc", "ESC temp %s max is AM32 EDT ADC drift suspect (%s, corr=%s)" % (
                tmax_s, vr_s, esc.get("corr_vratio_temp_med")))
        elif v in ("OVERHEAT_WARN", "OVERHEAT_CRIT"):
            if vr:
                v_note = "with valid ESC voltage (esc_V/bat_V %.2f..%.2fx)" % (vr[0], vr[1])
            else:
                v_note = "(no ESC voltage sense)"
            add("FAIL" if v == "OVERHEAT_CRIT" else "WARN", "esc",
                "ESC overheat %s %s" % (tmax_s, v_note))
        else:
            if vr:
                add("PASS", "esc", "ESC max %s, esc_V/bat_V %.2f..%.2fx" % (tmax_s, vr[0], vr[1]))
            else:
                add("PASS", "esc", "ESC max %s (no ESC voltage sense)" % tmax_s)

    prop = rep.get("propulsion") or {}
    if prop and (prop.get("n_samples", 0) > 0 or prop.get("events")):
        pst = prop.get("status", "ok")
        if pst == "fault":
            ev_s = ", ".join(
                "M%s %s @ %.2f s" % (e.get("motor"), e.get("kind"), float(e.get("t_s", 0.0)))
                for e in (prop.get("events") or [])[:4]
            )
            add("FAIL", "propulsion",
                "BLDC propulsion fault (slip=%s, desync=%s, link_loss=%s; %s; RMSE %.1f RPM)" % (
                    prop.get("prop_slip_motors"), prop.get("desync_motors"),
                    prop.get("link_loss_motors"), ev_s or "latched", float(prop.get("rmse_rpm", 0.0))))
        elif pst == "warn":
            add("WARN", "propulsion",
                "incipient BLDC anomaly (max_z +%.2f/-%.2f, max_err %.1f Hz, RMSE %.1f RPM)" % (
                    float(prop.get("max_z_pos", 0.0)), float(prop.get("max_z_neg", 0.0)),
                    float(prop.get("max_err_rate_hz", 0.0)), float(prop.get("rmse_rpm", 0.0))))
        else:
            add("PASS", "propulsion",
                "BDShot propulsion healthy (0 slip/desync/link-loss, RMSE %.1f RPM, max_z +%.2f/-%.2f)" % (
                    float(prop.get("rmse_rpm", 0.0)), float(prop.get("max_z_pos", 0.0)),
                    float(prop.get("max_z_neg", 0.0))))

    phys = rep.get("physics") or {}
    if phys and phys.get("health_level"):
        hl = phys.get("health_level", "ok")
        reasons_s = ", ".join(phys.get("health_reasons") or [])
        ea_s = phys["eta_aero"] if phys.get("eta_aero") is not None else "n/a"
        ee_s = phys["eta_elec"] if phys.get("eta_elec") is not None else "n/a"
        if hl == "fault":
            t_f = (" @ %.1f s" % phys["first_fault_t_s"]) if phys.get("first_fault_t_s") is not None else ""
            add("FAIL", "physics",
                "online flight-physics motor/thrust fault%s (%s; eta_aero=%s, eta_elec=%s)" % (
                    t_f, reasons_s or "fault", ea_s, ee_s))
        elif hl == "warn":
            add("WARN", "physics",
                "online flight-physics warning (%s; eta_aero=%s, eta_elec=%s)" % (
                    reasons_s or "warn", ea_s, ee_s))
        else:
            add("PASS", "physics",
                "thrust invariants nominal (eta_aero=%s, eta_elec=%s, wind_p90=%s m/s2, u_spr_p90=%s)" % (
                    ea_s, ee_s,
                    phys.get("wind_acc_p90"), phys.get("motor_u_spread_p90")))

    res = rep.get("resonance") or {}
    if res and res.get("n_blocks", 0) > 0:
        if res.get("resonance_detected"):
            add("WARN", "resonance",
                "Goertzel structural resonance %.1f Hz at %.2f s (latency %.2f s, p95 %.4f rad/s, min SK %.2f — verify IMU_GYRO_FFT_EN=1)" % (
                    float(res.get("resonance_peak_hz", 0.0)),
                    float(res.get("resonance_t_s") or 0.0),
                    float(res.get("resonance_latency_s") or 0.0),
                    float(res.get("p95_rms_rads", 0.0)),
                    float(res.get("min_sk_resonant", 0.0))))
        elif res.get("shock_detected"):
            add("WARN", "resonance",
                "Goertzel transient shock at %.2f s (max SK %.1f, p95 %.4f rad/s)" % (
                    float(res.get("shock_t_s") or 0.0),
                    float(res.get("max_sk", 0.0)),
                    float(res.get("p95_rms_rads", 0.0))))
        elif res.get("status") == "warn":
            add("WARN", "resonance",
                "elevated 34-47/58-72 Hz modal energy (p95 %.4f rad/s, peak %.1f Hz)" % (
                    float(res.get("p95_rms_rads", 0.0)), float(res.get("resonance_peak_hz", 0.0))))
        else:
            add("PASS", "resonance",
                "no 34-47/58-72 Hz resonance or shock (p95 %.4f rad/s, max SK %.1f)" % (
                    float(res.get("p95_rms_rads", 0.0)), float(res.get("max_sk", 0.0))))

    cpu = rep.get("cpu") or {}
    if cpu and cpu.get("load_p95_pct") is not None:
        if cpu["load_p95_pct"] >= 75.0:
            extra = " (enable SPI1 DMA for SD offload; keep IMU_GYRO_FFT_EN=1 for 41-67 Hz modes)" if (
                _is_num(fft_en) and int(round(float(fft_en))) == 1) else ""
            add("WARN", "cpu", "FC CPU load med %.1f%% p95 %.1f%% max %.1f%%%s" % (
                cpu["load_med_pct"], cpu["load_p95_pct"], cpu["load_max_pct"], extra))
        else:
            add("PASS", "cpu", "FC CPU load med %.1f%% p95 %.1f%% max %.1f%%" % (
                cpu["load_med_pct"], cpu["load_p95_pct"], cpu["load_max_pct"]))

    lm = rep.get("logged_messages") or {}
    if lm.get("dds_no_ping_airborne", 0) > 0:
        add("FAIL", "dds", "uxrce_dds_client logged %d airborne 'No ping response' disconnects (%d total)" % (
            lm["dds_no_ping_airborne"], lm["dds_no_ping_count"]))
    elif lm.get("dds_no_ping_count", 0) > 0:
        add("INFO", "dds", "uxrce_dds_client logged %d pre-arm/ground 'No ping response' reconnect(s) (0 airborne)" % (
            lm["dds_no_ping_count"]))

    con = rep.get("console")
    if con and con.get("flight_samples", 0) > 0:
        if con.get("jetson_clock_skew_s") is not None and abs(con["jetson_clock_skew_s"]) > 5.0:
            add("WARN", "console", "Jetson clock skew %.1f s vs laptop" % con["jetson_clock_skew_s"])
        if con.get("reanchor_count", 0) > 30:
            add("WARN", "supervisor", "high lidar<->VIO re-anchor churn: %d re-anchors" % con["reanchor_count"])
        if (con.get("belly_weak_moving_pct") or 0) > 15.0:
            add("WARN", "belly", "belly vel 'tracking weak' on %.1f%% of moving armed samples" % con["belly_weak_moving_pct"])

    jet = rep.get("jetson") or {}
    if jet:
        vl = jet.get("vio_live") or {}
        if vl.get("ir_overruns_total", 0) > 100:
            add("WARN", "jetson", "vio_live.log reported %d IR frame overruns (%d dropped, lag p95=%s ms)" % (
                vl["ir_overruns_total"], vl.get("ir_dropped_total", 0), vl.get("stamp_lag_p95_ms")))
        bf = jet.get("belly_flow") or {}
        if (bf.get("proc_ms_p95") or 0.0) > 80.0:
            add("WARN", "jetson", "belly_flow proc_ms p50=%.1f p95=%.1f max=%.1f ms" % (
                bf.get("proc_ms_p50") or 0.0, bf["proc_ms_p95"], bf.get("proc_ms_max") or 0.0))
        pl = jet.get("pos_lidar") or {}
        if pl.get("n_raw_p10") is not None and pl["n_raw_p10"] < 16.0:
            add("WARN", "jetson", "pos_lidar scan starvation: n_raw p10=%.1f p50=%.1f (bad_fix=%.1f%%, icp_ms p90=%s)" % (
                pl["n_raw_p10"], pl.get("n_raw_p50") or 0.0,
                pl.get("bad_fix_pct") or 0.0, pl.get("icp_ms_p90")))
        elif (pl.get("icp_ms_p90") or 0.0) > 80.0:
            add("WARN", "jetson", "pos_lidar high ICP latency: p50=%.1f p90=%.1f max=%.1f ms" % (
                pl.get("icp_ms_p50") or 0.0, pl["icp_ms_p90"], pl.get("icp_ms_max") or 0.0))
    return findings


def analyze_flight(ulog_path, console_path=None, jetson_dir=None):
    rep = analyze_ulog(ulog_path)
    jetson_win = None
    if console_path:
        bat = rep.get("battery") or {}
        ulog_meta = {
            "arm_window_s": rep.get("arm_window_s"),
            "airborne_s": rep.get("airborne_s"),
            "time_ref_utc": rep.get("time_ref_utc"),
            "v_start": bat.get("pre_arm_v") if bat.get("pre_arm_v") is not None else bat.get("start_v"),
            "v_end": bat.get("end_v"),
        }
        con = analyze_console(console_path, ulog_meta=ulog_meta)
        rep["console"] = con
        jetson_win = con.get("jetson_window_s")
        if jetson_dir is None:
            cand = os.path.join(os.path.dirname(os.path.abspath(console_path)), "jetson")
            if os.path.isdir(cand):
                jetson_dir = cand
    if jetson_dir:
        jinfo = analyze_jetson_dir(jetson_dir, jetson_window_s=jetson_win)
        if jinfo:
            rep["jetson"] = jinfo
    rep["findings"] = build_findings(rep)
    return rep


def format_report(rep):
    lines = []
    lines.append("=== Flight Report: %s ===" % rep["file"])
    drp = rep["dropouts"]
    drp_detail = ""
    if "airborne_count" in drp:
        drp_detail = " [air %d/%dms, gnd %d/%dms]" % (
            drp["airborne_count"], drp["airborne_ms"], drp["ground_count"], drp["ground_ms"])
    lines.append("Timeline: dur %.1f s | airborne %.1f s | nav %s | SD dropouts %d (%d ms)%s" % (
        rep["duration_s"], rep["airborne_s"], ",".join(rep["nav_states"]) or "none",
        drp["count"], drp["total_ms"], drp_detail))
    ekf = rep.get("ekf") or {}
    rst = ekf.get("resets") or {}
    rst_mag = ""
    if ekf.get("max_reset_xy_cm") or ekf.get("max_reset_vxy_ms"):
        rst_mag = " (max xy=%.1f cm, vxy=%.3f m/s)" % (
            float(ekf.get("max_reset_xy_cm") or 0.0), float(ekf.get("max_reset_vxy_ms") or 0.0))
    lines.append("EKF2: resets %s%s | |dist_bottom-rng| med %s p95 %s m | baro drift %s m" % (
        " ".join("%s=%d" % (k, v) for k, v in rst.items()) or "n/a",
        rst_mag,
        ekf.get("hagl_vs_rng_med_m", "-"), ekf.get("hagl_vs_rng_p95_m", "-"),
        ekf.get("baro_drift_m", "-")))
    ev = rep.get("ev") or {}
    if ev:
        if "hz" in ev:
            lines.append("EV/VIO: %.1f Hz | gaps >200ms=%d >400ms=%d max=%.0f ms (@%.1fs) | NaN pos=%.1f%% vel=%.1f%%" % (
                ev["hz"], ev["gaps_gt_200ms"], ev["gaps_gt_400ms"], ev["max_gap_ms"], ev["max_gap_t_s"],
                ev["pos_nan_pct"], ev["vel_nan_pct"]))
        for k, a in (ev.get("aid_src") or {}).items():
            ns_s = (" no_sent %.1f%%" % a["no_sent_pct"]) if (a.get("no_sent_pct") or 0.0) > 0.0 else ""
            lines.append("  %s: fused %.1f%% real_rej %.1f%%%s p95_innov %s max_tr %s" % (
                k, a["fused_pct"], a.get("real_rejected_pct", a["rejected_pct"]), ns_s,
                a["innov_p95"], a["test_ratio_max"]))
    obs = rep.get("obstacles") or {}
    if obs and "hz" in obs:
        hits_s = ""
        if obs.get("hit_bins_p10") is not None and obs.get("hit_bins_p50") is not None:
            hits_s = " | hits p10/p50 %.1f/%.1f bins" % (obs["hit_bins_p10"], obs["hit_bins_p50"])
        lines.append("Obstacles: %.1f Hz | gaps >300ms=%d max=%.0f ms | min %s cm%s" % (
            obs["hz"], obs["gaps_gt_300ms"], obs["max_gap_ms"], obs["min_cm"], hits_s))
    ctrl = rep.get("control") or {}
    if ctrl:
        lines.append("Control: motors mean %s max %s | yaw_trim %s | max_tilt %s deg | clip %s" % (
            ctrl.get("motors_mean"), ctrl.get("motors_max"),
            (ctrl.get("torque_mean_xyz") or [None, None, None])[2],
            ctrl.get("max_tilt_deg"), ctrl.get("imu_accel_clipping")))
    imu = rep.get("imu") or {}
    if isinstance(imu.get("imu0"), dict) and isinstance(imu.get("imu1"), dict):
        im0, im1 = imu["imu0"], imu["imu1"]
        lines.append("IMU: %s/%s acc %s/%s m/s2 (%sx) | gyro %s/%s rad/s (%sx)" % (
            im0.get("label", "imu0"), im1.get("label", "imu1"),
            im0.get("accel_vib_m_s2", "-"), im1.get("accel_vib_m_s2", "-"),
            imu.get("accel_vib_ratio_0_1", "-"),
            im0.get("gyro_vib_rad_s", "-"), im1.get("gyro_vib_rad_s", "-"),
            imu.get("gyro_vib_ratio_0_1", "-")))
    bat = rep.get("battery") or {}
    if bat.get("min_v") is not None:
        aging_parts = []
        if bat.get("r_int_ohm") is not None and bat.get("r_int_per_cell_mohm") is not None:
            aging_parts.append("R_int %.4f ohm (%.1f mOhm/c)" % (bat["r_int_ohm"], bat["r_int_per_cell_mohm"]))
        if bat.get("est_endurance_3_60v_min") is not None:
            aging_parts.append("est %.2f min to 3.60 V/c" % bat["est_endurance_3_60v_min"])
        aging_s = (" | " + " | ".join(aging_parts)) if aging_parts else ""
        oc_s = (" (OC min %.3f V/c)" % bat["min_v_cell_oc"]) if bat.get("min_v_cell_oc") is not None else ""
        lines.append("Battery: pre %s V | air %s->%s V (min %s V = %s V/c%s) | I_med %s A | %s mAh | slope %s V/min%s" % (
            bat.get("pre_arm_v", "-"), bat.get("start_v"), bat.get("end_v"),
            bat.get("min_v"), bat.get("min_v_per_cell"), oc_s,
            bat.get("hover_i_med_a", "-"), bat.get("discharged_mah", "-"), bat.get("v_slope_v_per_min", "-"),
            aging_s))
        if bat.get("rls_r0_ohm") is not None:
            lines.append("Battery RLS: R0 %.4f ohm (Rdc %.4f) | V_oc_end %s V | min_v_cell_oc %s V/c | rem_end %s min | a_brake_max %s m/s2" % (
                bat["rls_r0_ohm"], bat.get("rls_r_dc_ohm") or bat["rls_r0_ohm"],
                bat.get("v_oc_end", "-"), bat.get("min_v_cell_oc", "-"),
                bat.get("rem_min_end", "-"), bat.get("a_brake_max_ms2", "-")))
    esc = rep.get("esc") or {}
    if esc:
        tmax_s = ("%.1f C" % esc["max_temp_c"]) if esc.get("max_temp_c") is not None else "n/a"
        vr = esc.get("v_ratio_range")
        vr_s = ("%.2f..%.2fx" % (vr[0], vr[1])) if vr else "n/a"
        lines.append("ESC: verdict=%s | max %s | esc_V/bat_V %s | corr=%s" % (
            esc["verdict"], tmax_s, vr_s, esc.get("corr_vratio_temp_med")))
    prop = rep.get("propulsion") or {}
    if prop and (prop.get("n_samples", 0) > 0 or prop.get("events")):
        lines.append("Propulsion (BLDC): status=%s | slip=%s desync=%s link_loss=%s | RMSE %.1f RPM | max_z +%.2f/-%.2f | max_err %.1f Hz" % (
            prop.get("status"), prop.get("prop_slip_motors"), prop.get("desync_motors"),
            prop.get("link_loss_motors"), float(prop.get("rmse_rpm", 0.0)),
            float(prop.get("max_z_pos", 0.0)), float(prop.get("max_z_neg", 0.0)),
            float(prop.get("max_err_rate_hz", 0.0))))
    phys = rep.get("physics") or {}
    if phys and phys.get("health_level"):
        def _fmt_opt(key):
            val = phys.get(key)
            return val if val is not None else "-"
        lines.append(
            "Physics: health=%s | eta_aero %s (IQR %s%%) | eta_elec %s | wind_p90 %s m/s2 (%s m/s) | "
            "u_spr_p90 %s | rpm_spr_p90 %s | esc_T_spr %s C" % (
                phys.get("health_level", "ok"),
                _fmt_opt("eta_aero"), _fmt_opt("eta_aero_iqr_pct"),
                _fmt_opt("eta_elec"),
                _fmt_opt("wind_acc_p90"), _fmt_opt("wind_est_p90_ms"),
                _fmt_opt("motor_u_spread_p90"),
                _fmt_opt("rpm_spread_p90"),
                _fmt_opt("esc_temp_spread_c"),
            )
        )
    res = rep.get("resonance") or {}
    if res and res.get("n_blocks", 0) > 0:
        res_t = ("%.2f s" % res["resonance_t_s"]) if res.get("resonance_t_s") is not None else "-"
        lines.append("Resonance (Goertzel): status=%s | res=%s (%.1f Hz @ %s) | shock=%s (max SK %.1f) | p95 %.4f rad/s" % (
            res.get("status"), res.get("resonance_detected"), float(res.get("resonance_peak_hz", 0.0)),
            res_t, res.get("shock_detected"), float(res.get("max_sk", 0.0)),
            float(res.get("p95_rms_rads", 0.0))))
    cpu = rep.get("cpu") or {}
    if cpu and cpu.get("load_med_pct") is not None:
        ram_s = ("%.1f%%" % cpu["ram_med_pct"]) if cpu.get("ram_med_pct") is not None else "n/a"
        lines.append("CPU: med %.1f%% p95 %.1f%% max %.1f%% | RAM %s" % (
            cpu["load_med_pct"], cpu["load_p95_pct"], cpu["load_max_pct"], ram_s))
    con = rep.get("console")
    if con:
        seg_s = (" [seg %d/%d]" % (con["matched_segment_idx"] + 1, con["total_segments"])) if con.get("sliced_to_flight") else ""
        lines.append("Console%s: %d samples (%d armed) | sources %s | switches %d | reanchors %d | builds %d | belly_weak_moving %s%%" % (
            seg_s, con["flight_samples"], con.get("armed_samples", 0), con.get("armed_sources"),
            con.get("armed_source_switches", 0), con.get("reanchor_count", 0),
            con.get("self_map_builds", 0), con.get("belly_weak_moving_pct")))
    jet = rep.get("jetson") or {}
    if jet:
        jparts = []
        vl = jet.get("vio_live") or {}
        if vl:
            jparts.append("IR overruns=%d dropped=%d lag_p95=%s ms" % (
                vl.get("ir_overruns_total", 0), vl.get("ir_dropped_total", 0), vl.get("stamp_lag_p95_ms", "-")))
        bf = jet.get("belly_flow") or {}
        if bf:
            jparts.append("belly_flow proc_ms p50/p95/max=%s/%s/%s" % (
                bf.get("proc_ms_p50", "-"), bf.get("proc_ms_p95", "-"), bf.get("proc_ms_max", "-")))
        pl = jet.get("pos_lidar") or {}
        if pl:
            jparts.append("pos_lidar icp_ms p50/p90/max=%s/%s/%s n_raw p10/p50=%s/%s" % (
                pl.get("icp_ms_p50", "-"), pl.get("icp_ms_p90", "-"), pl.get("icp_ms_max", "-"),
                pl.get("n_raw_p10", "-"), pl.get("n_raw_p50", "-")))
        if jparts:
            lines.append("Jetson: " + " | ".join(jparts))
    lines.append("Findings:")
    for f in rep["findings"]:
        lines.append("  [%s] (%s) %s" % (f["severity"], f["area"], f["message"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Combined PX4 ULog + console.jsonl + Jetson post-flight report")
    ap.add_argument("ulog", help="Path to PX4 .ulg file")
    ap.add_argument("--console", help="Optional path to flight_console console.jsonl")
    ap.add_argument("--jetson-dir", help="Optional path to Jetson sidecar log dir (auto-detected beside --console)")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = ap.parse_args(argv)
    rep = analyze_flight(args.ulog, args.console, jetson_dir=args.jetson_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep))


if __name__ == "__main__":
    main()
