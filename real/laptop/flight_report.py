#!/usr/bin/env python3
"""Post-flight health report combining a PX4 ULog (.ulg) and an optional console.jsonl.

Usage:
  python3 real/laptop/flight_report.py <log.ulg> [--console <console.jsonl>] [--json]

Designed for Kakute H7 + PX4 v1.18 + Jetson VIO/lidar/belly-vel flights. Checks the failure modes
seen in the 2026-12-14..15 flights:
  - EV/VIO stream gaps (>200 ms, >400 ms), NaN outages, and EKF2 resets
  - SelfMap build stalls, lidar<->VIO re-anchor churn, and belly-vel weak-tracking while moving
  - Obstacle_distance rate, gaps >300 ms, and closest point
  - Motor saturation, asymmetric cutout / impact signatures, torque trim, IMU clipping & dual-IMU vibration ratio (ICM42688P vs BMI088)
  - Battery sag curve, pack aging (R_int, V/min slope, endurance to 3.60 V/cell), per-cell minimum, and BAT1_A_PER_V scale sanity
  - ESC telemetry with AM32 Issue #376 EDT voltage-vs-FC-voltage ADC drift discrimination & BLDC prop-slip / link-loss / desync monitor
  - Goertzel 34-47 / 58-72 Hz structural resonance & Antoni Spectral Kurtosis shock monitor
  - FC CPU load (med/p95/max), SPI1 DMA offload guidance, and FFT notch safety (41-67 Hz Tarot T810 modes)
  - Console poll stalls, link RTT, and Jetson clock skew
"""
import argparse
import json
import math
import os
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
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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
    dropouts = {"count": len(u.dropouts), "total_ms": int(sum(d.duration for d in u.dropouts))}

    nav_states = []
    if st is not None and "nav_state" in st and len(st["timestamp"]):
        m_st = _mask(_ts(st), air, 0.0)
        for s in sorted(set(st["nav_state"][m_st].tolist())):
            nav_states.append(NAV_NAMES.get(int(s), str(int(s))))

    out = {
        "file": os.path.basename(path) if path else "",
        "path": os.path.abspath(path) if path else "",
        "duration_s": dur_s,
        "airborne_s": air_s,
        "airborne_windows_s": [[round(a, 2), round(b, 2)] for a, b in air],
        "nav_states": nav_states,
        "dropouts": dropouts,
        "params": {k: (params[k] if not isinstance(params[k], float) or math.isfinite(params[k]) else None) for k in (
            "COM_OF_LOSS_T", "COM_OBL_RC_ACT", "MAN_OVERRIDE_SPD", "CP_DIST",
            "MPC_XY_VEL_MAX", "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN",
            "EKF2_HGT_REF", "EKF2_RNG_CTRL", "EKF2_BARO_CTRL",
            "IMU_GYRO_DNF_EN", "IMU_GYRO_FFT_EN", "DSHOT_BIDIR_EDT",
            "BAT1_N_CELLS", "BAT1_A_PER_V", "BAT1_CAPACITY",
        ) if k in params},
    }

    # --- EKF2 resets & height hold ---
    ekf = {"resets": {}, "reset_events": []}
    if lp is not None and len(lp.get("timestamp", [])):
        tl = _ts(lp)
        ml = _mask(tl, air, 0.0)
        win_idxs = [np.where(wm)[0] for wm in _window_masks(tl, air, 0.0)]
        if any(len(idx) > 1 for idx in win_idxs):
            def _mag_xy(k):
                if "delta_xy[0]" in lp and "delta_xy[1]" in lp:
                    return _rfloat(np.hypot(lp["delta_xy[0]"][k], lp["delta_xy[1]"][k]), 3)
                return None

            def _mag_vxy(k):
                if "delta_vxy[0]" in lp and "delta_vxy[1]" in lp:
                    return _rfloat(np.hypot(lp["delta_vxy[0]"][k], lp["delta_vxy[1]"][k]), 3)
                return None

            def _mag_1(field, nd, deg=False):
                def _fn(k):
                    if field not in lp:
                        return None
                    v = float(lp[field][k])
                    return _rfloat(np.degrees(v) if deg else v, nd)
                return _fn

            for cnt_k, lbl, mag_fn in (
                ("xy_reset_counter", "xy", _mag_xy),
                ("vxy_reset_counter", "vxy", _mag_vxy),
                ("z_reset_counter", "z", _mag_1("delta_z", 3)),
                ("vz_reset_counter", "vz", _mag_1("delta_vz", 3)),
                ("heading_reset_counter", "hdg", _mag_1("delta_heading", 2, deg=True)),
            ):
                if cnt_k not in lp:
                    continue
                cnt_tot = 0
                for idx in win_idxs:
                    if len(idx) <= 1:
                        continue
                    steps = np.where(np.diff(lp[cnt_k][idx]) != 0)[0]
                    cnt_tot += int(len(steps))
                    for s_i in steps:
                        kk = int(idx[s_i + 1])
                        ekf["reset_events"].append({
                            "type": lbl, "t_s": round(float(tl[kk]), 2), "delta": mag_fn(kk),
                        })
                ekf["resets"][lbl] = cnt_tot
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
            fin = np.isfinite(inn)
            trf = _finite(tr)
            fused_arr = _finite(a["fused"][ma]) if "fused" in a else np.zeros(0)
            rej_arr = _finite(a["innovation_rejected"][ma]) if "innovation_rejected" in a else np.zeros(0)
            aids[key] = {
                "fused_pct": _rfloat(100.0 * fused_arr.mean(), 2) if len(fused_arr) else 0.0,
                "rejected_pct": _rfloat(100.0 * rej_arr.mean(), 2) if len(rej_arr) else 0.0,
                "innov_p95": _rfloat(np.percentile(inn[fin], 95), 4) if fin.any() else None,
                "test_ratio_max": _rfloat(trf.max(), 2) if len(trf) else None,
            }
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
            if dcols and "min_distance" in obs and "max_distance" in obs:
                mat = np.vstack(dcols)
                valid = (mat >= obs["min_distance"][mobs][None, :]) & (mat < obs["max_distance"][mobs][None, :]) & (mat < 65535)
                if valid.any():
                    min_cm = int(mat[valid].min())
            obs_info = {
                "hz": round(float(1.0 / max(float(np.median(dto)), 1e-6)), 2),
                "gaps_gt_300ms": int(np.sum(dto > 0.30)),
                "max_gap_ms": round(float(1e3 * dto.max()), 1),
                "min_cm": min_cm,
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
            clips["imu%d" % i] = [int(s["accel_clipping[%d]" % a][-1]) for a in range(3)]
        ti = _ts(s)
        mi = _mask(ti, air, 2.0)
        if not mi.any():
            mi = _mask(ti, air, 0.0)
        if not mi.any():
            continue
        acc_id = int(s["accel_device_id"][0]) if ("accel_device_id" in s and len(s["accel_device_id"])) else 0
        gyr_id = int(s["gyro_device_id"][0]) if ("gyro_device_id" in s and len(s["gyro_device_id"])) else 0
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
        n_cells = int(params.get("BAT1_N_CELLS", 4) or 4)
        a_per_v = float(params.get("BAT1_A_PER_V", 0.0) or 0.0)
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


def analyze_console(path):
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
    flights = [r for r in records if r.get("kind") == "flight"]
    if not flights:
        return {"file": os.path.basename(path), "flight_samples": 0}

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
        except (TypeError, ValueError):
            pass
        sm = vp.get("self_map") or {}
        try:
            map_builds_max = max(map_builds_max, int(sm.get("builds") or 0))
        except (TypeError, ValueError):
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
        "reanchor_count": reanchor_max,
        "self_map_builds": map_builds_max,
        "belly_weak_moving_pct": round(100.0 * belly_weak_moving / belly_moving, 1) if belly_moving else None,
        "belly_weak_still_pct": round(100.0 * belly_weak_still / belly_still, 1) if belly_still else None,
    }
    return out


def build_findings(rep):
    findings = []
    def add(sev, area, msg):
        findings.append({"severity": sev, "area": area, "message": msg})

    ekf = rep.get("ekf") or {}
    rst = ekf.get("resets") or {}
    tot_rst = sum(rst.values())
    if tot_rst > 0:
        add("WARN" if tot_rst <= 2 else "FAIL", "ekf",
            "airborne EKF resets: %s" % ", ".join("%s=%d" % (k, v) for k, v in rst.items() if v))
    else:
        add("PASS", "ekf", "0 airborne EKF resets")

    ev = rep.get("ev") or {}
    if ev and "hz" in ev:
        if ev.get("gaps_gt_400ms", 0) > 0:
            add("FAIL", "ev", "EV stream had %d gaps >400 ms (max %.0f ms at %.1f s)" % (
                ev["gaps_gt_400ms"], ev["max_gap_ms"], ev["max_gap_t_s"]))
        elif ev.get("gaps_gt_200ms", 0) > 0:
            add("WARN", "ev", "EV stream had %d gaps >200 ms (max %.0f ms)" % (
                ev["gaps_gt_200ms"], ev["max_gap_ms"]))
        else:
            add("PASS", "ev", "EV stream %.1f Hz, max gap %.0f ms" % (ev["hz"], ev["max_gap_ms"]))
        if ev.get("pos_nan_pct", 0.0) > 2.0:
            add("WARN", "ev", "EV position NaN %.1f%% of airborne samples" % ev["pos_nan_pct"])

    obs = rep.get("obstacles") or {}
    if obs and "hz" in obs:
        if obs.get("gaps_gt_300ms", 0) > 0:
            add("WARN", "obstacles", "obstacle_distance had %d gaps >300 ms (max %.0f ms)" % (
                obs["gaps_gt_300ms"], obs["max_gap_ms"]))
        else:
            add("PASS", "obstacles", "obstacle_distance %.1f Hz, max gap %.0f ms, min %s cm" % (
                obs["hz"], obs["max_gap_ms"], obs["min_cm"]))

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
    if (isinstance(fft_en, (int, float)) and int(round(fft_en)) == 0) or (
            isinstance(dnf_en, (int, float)) and not (int(round(dnf_en)) & 2)):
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
            add("WARN", "battery", "battery dipped to %.2f V (%.2f V/cell)" % (bat["min_v"], vpc))
        if rep.get("airborne_s", 0) > 10 and (bat.get("hover_i_med_a") or 99) < 12.0 and (bat.get("min_v") or 0) > 10.0:
            add("WARN", "battery", "hover current %.1f A implausibly low for 4S quad (BAT1_A_PER_V=%.1f; recalibrate with clamp meter)" % (
                bat["hover_i_med_a"], bat.get("bat1_a_per_v", 0.0)))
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
                isinstance(fft_en, (int, float)) and int(round(fft_en)) == 1) else ""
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
    return findings


def analyze_flight(ulog_path, console_path=None):
    rep = analyze_ulog(ulog_path)
    if console_path:
        rep["console"] = analyze_console(console_path)
    rep["findings"] = build_findings(rep)
    return rep


def format_report(rep):
    lines = []
    lines.append("=== Flight Report: %s ===" % rep["file"])
    lines.append("Timeline: dur %.1f s | airborne %.1f s | nav %s | SD dropouts %d (%d ms)" % (
        rep["duration_s"], rep["airborne_s"], ",".join(rep["nav_states"]) or "none",
        rep["dropouts"]["count"], rep["dropouts"]["total_ms"]))
    ekf = rep.get("ekf") or {}
    rst = ekf.get("resets") or {}
    lines.append("EKF2: resets %s | |dist_bottom-rng| med %s p95 %s m | baro drift %s m" % (
        " ".join("%s=%d" % (k, v) for k, v in rst.items()) or "n/a",
        ekf.get("hagl_vs_rng_med_m", "-"), ekf.get("hagl_vs_rng_p95_m", "-"),
        ekf.get("baro_drift_m", "-")))
    ev = rep.get("ev") or {}
    if ev:
        if "hz" in ev:
            lines.append("EV/VIO: %.1f Hz | gaps >200ms=%d >400ms=%d max=%.0f ms (@%.1fs) | NaN pos=%.1f%% vel=%.1f%%" % (
                ev["hz"], ev["gaps_gt_200ms"], ev["gaps_gt_400ms"], ev["max_gap_ms"], ev["max_gap_t_s"],
                ev["pos_nan_pct"], ev["vel_nan_pct"]))
        for k, a in (ev.get("aid_src") or {}).items():
            lines.append("  %s: fused %.1f%% rej %.1f%% p95_innov %s max_tr %s" % (
                k, a["fused_pct"], a["rejected_pct"], a["innov_p95"], a["test_ratio_max"]))
    obs = rep.get("obstacles") or {}
    if obs and "hz" in obs:
        lines.append("Obstacles: %.1f Hz | gaps >300ms=%d max=%.0f ms | min %s cm" % (
            obs["hz"], obs["gaps_gt_300ms"], obs["max_gap_ms"], obs["min_cm"]))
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
        lines.append("Battery: pre %s V | air %s->%s V (min %s V = %s V/c) | I_med %s A | %s mAh | slope %s V/min%s" % (
            bat.get("pre_arm_v", "-"), bat.get("start_v"), bat.get("end_v"),
            bat.get("min_v"), bat.get("min_v_per_cell"),
            bat.get("hover_i_med_a", "-"), bat.get("discharged_mah", "-"), bat.get("v_slope_v_per_min", "-"),
            aging_s))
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
        lines.append("Console: %d samples (%d armed) | sources %s | switches %d | reanchors %d | builds %d | belly_weak_moving %s%%" % (
            con["flight_samples"], con.get("armed_samples", 0), con.get("armed_sources"),
            con.get("armed_source_switches", 0), con.get("reanchor_count", 0),
            con.get("self_map_builds", 0), con.get("belly_weak_moving_pct")))
    lines.append("Findings:")
    for f in rep["findings"]:
        lines.append("  [%s] (%s) %s" % (f["severity"], f["area"], f["message"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Combined PX4 ULog + console.jsonl post-flight report")
    ap.add_argument("ulog", help="Path to PX4 .ulg file")
    ap.add_argument("--console", help="Optional path to flight_console console.jsonl")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = ap.parse_args(argv)
    rep = analyze_flight(args.ulog, args.console)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep))


if __name__ == "__main__":
    main()
