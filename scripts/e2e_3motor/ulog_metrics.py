#!/usr/bin/env python3
"""ULog metric extractor, window slicer, and 3-channel residual detector for 3-motor landing."""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyulog import ULog

M3_MIX = np.array(
    [
        [-1.0, 1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
    ],
    dtype=float,
)
OPP_MOTOR = (1, 0, 3, 2)
ADJ_MOTORS = ((2, 3), (2, 3), (0, 1), (0, 1))
DEFAULT_INERTIA = (0.0370, 0.0328, 0.0551)
DEFAULT_ARM_L = 0.198
DEFAULT_ARM_R = math.hypot(DEFAULT_ARM_L, DEFAULT_ARM_L)  # 0.28001 m
DEFAULT_MASS_REAL = 3.087
DEFAULT_MASS_SITL = 3.0973


def _is_finite_num(v: Any) -> bool:
    return v is not None and not isinstance(v, bool) and isinstance(v, (int, float, np.number)) and math.isfinite(float(v))


def _finite_interp(tq: np.ndarray, ts: np.ndarray, vals: np.ndarray, default: float = np.nan) -> np.ndarray:
    if len(tq) == 0:
        return np.array([], dtype=float)
    fin = np.isfinite(ts) & np.isfinite(vals)
    if not np.any(fin):
        return np.full(len(tq), default, dtype=float)
    return np.interp(tq, ts[fin], vals[fin])


def _safe_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Compute dy/dt guarding duplicate/non-increasing timestamps and short arrays without RuntimeWarnings."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    n = len(y_arr)
    if n < 2 or len(t_arr) != n:
        return np.zeros(n, dtype=float)
    if np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr)) and np.all(np.diff(t_arr) > 1e-9):
        return np.gradient(y_arr, t_arr)
    fin = np.isfinite(t_arr) & np.isfinite(y_arr)
    idx_fin = np.flatnonzero(fin)
    if len(idx_fin) < 2:
        return np.zeros(n, dtype=float)
    t_f = t_arr[idx_fin]
    y_f = y_arr[idx_fin]
    keep = np.empty(len(t_f), dtype=bool)
    keep[0] = True
    last_t = float(t_f[0])
    for i in range(1, len(t_f)):
        if float(t_f[i]) > last_t + 1e-9:
            keep[i] = True
            last_t = float(t_f[i])
        else:
            keep[i] = False
    t_u = t_f[keep]
    y_u = y_f[keep]
    if len(t_u) < 2:
        return np.zeros(n, dtype=float)
    grad_u = np.gradient(y_u, t_u)
    out = _finite_interp(t_arr, t_u, grad_u, default=np.nan)
    out[~np.isfinite(y_arr)] = np.nan
    return out


def _nanmedian_or_none(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[float]:
    if len(arr) == 0:
        return None
    vals = arr if mask is None else arr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if len(vals) > 0 else None


def _nanmax_or_none(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[float]:
    if len(arr) == 0:
        return None
    vals = arr if mask is None else arr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.max(vals)) if len(vals) > 0 else None


def _nanmin_or_none(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[float]:
    if len(arr) == 0:
        return None
    vals = arr if mask is None else arr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.min(vals)) if len(vals) > 0 else None


def _nanpercentile_or_none(arr: np.ndarray, q: float, mask: Optional[np.ndarray] = None) -> Optional[float]:
    if len(arr) == 0:
        return None
    vals = arr if mask is None else arr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.percentile(vals, q)) if len(vals) > 0 else None


def parse_ulog_spec(spec: str) -> Tuple[str, Optional[float], Optional[float]]:
    """Parse 'path/to/log.ulg@t0,t1' into (path, t0, t1)."""
    if "@" not in spec:
        return spec, None, None
    path, win = spec.rsplit("@", 1)
    parts = win.split(",", 1)
    t0 = float(parts[0]) if parts[0].strip() else None
    t1 = float(parts[1]) if len(parts) > 1 and parts[1].strip() else None
    return path, t0, t1


def get_ds(u: Any, name: str, multi_id: int = 0) -> Optional[Any]:
    for d in getattr(u, "data_list", []):
        if d.name == name and getattr(d, "multi_id", 0) == multi_id:
            return d
    for d in getattr(u, "data_list", []):
        if d.name == name:
            return d
    return None


def lookup_nearest_idx(ts_ref: np.ndarray, ts_q: np.ndarray, max_dt: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    if len(ts_ref) == 0 or len(ts_q) == 0:
        return np.zeros(len(ts_q), dtype=int), np.zeros(len(ts_q), dtype=bool)
    idx = np.searchsorted(ts_ref, ts_q, side="left")
    i0 = np.clip(idx - 1, 0, len(ts_ref) - 1)
    i1 = np.clip(idx, 0, len(ts_ref) - 1)
    choose1 = np.abs(ts_ref[i1] - ts_q) < np.abs(ts_q - ts_ref[i0])
    best = np.where(choose1, i1, i0)
    ok = np.abs(ts_ref[best] - ts_q) <= max_dt
    return best, ok


def lookup_zoh(ts_ref: np.ndarray, vals_ref: np.ndarray, ts_q: np.ndarray, default: float = 0.0) -> np.ndarray:
    if len(ts_ref) == 0:
        return np.full(len(ts_q), default, dtype=float)
    idx = np.searchsorted(ts_ref, ts_q, side="right") - 1
    out = np.where(idx >= 0, vals_ref[np.clip(idx, 0, len(ts_ref) - 1)], default)
    return out


def q_to_tilt_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    c = np.clip(1.0 - 2.0 * (q1 * q1 + q2 * q2), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def q_to_euler_deg(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    roll = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def _moving_avg(x: np.ndarray, win: int) -> np.ndarray:
    if len(x) == 0:
        return np.array([], dtype=float)
    win = max(1, min(int(win), len(x)))
    if win <= 1 or len(x) < 2:
        return np.asarray(x, dtype=float).copy()
    fin = np.isfinite(x)
    if np.all(fin):
        k = np.ones(win, dtype=float) / float(win)
        return np.convolve(x, k, mode="same")
    if not np.any(fin):
        return np.full_like(x, np.nan, dtype=float)
    k = np.ones(win, dtype=float)
    num = np.convolve(np.where(fin, x, 0.0), k, mode="same")
    den = np.convolve(fin.astype(float), k, mode="same")
    return np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)


def _slice_mask(t: np.ndarray, t0: Optional[float], t1: Optional[float]) -> np.ndarray:
    m = np.ones(len(t), dtype=bool)
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t <= t1
    return m


def _min_moment_balance_spin(mass_kg: float, inertia: Tuple[float, float, float] = DEFAULT_INERTIA,
                             tilt_deg: float = 30.0, arm_r: float = DEFAULT_ARM_R) -> Optional[float]:
    ixx, iyy, izz = inertia
    i_perp = 0.5 * (ixx + iyy)
    di = izz - i_perp
    if di <= 1e-6 or tilt_deg <= 1.0 or tilt_deg >= 85.0:
        return None
    tan_t = math.tan(math.radians(tilt_deg))
    val = (arm_r * mass_kg * 9.80665) / (2.0 * di * tan_t)
    return math.sqrt(val) if val > 0.0 else None


def _first_sustained_true(
    t: np.ndarray,
    cond: np.ndarray,
    start_idx: int,
    min_dur_s: float = 0.020,
    allow_tail: bool = True,
) -> Optional[float]:
    """Return timestamp of first sample >= start_idx where cond stays True for >= min_dur_s (or to array end if allow_tail)."""
    if len(t) == 0 or start_idx >= len(t):
        return None
    sub_t = t[start_idx:]
    sub_c = cond[start_idx:]
    i = 0
    n = len(sub_t)
    while i < n:
        if not sub_c[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and sub_c[j + 1]:
            j += 1
        if (sub_t[j] - sub_t[i]) >= min_dur_s or (allow_tail and j == n - 1):
            return float(sub_t[i])
        i = j + 1
    return None


def compute_res_single(
    u: Any,
    t0: Optional[float] = None,
    t1: Optional[float] = None,
    t_fail_hint: Optional[float] = None,
    thr_mdl_fac: Optional[float] = None,
    m_kg: Optional[float] = None,
    arm_l: float = DEFAULT_ARM_L,
    inertia: Tuple[float, float, float] = DEFAULT_INERTIA,
    smooth_s: float = 0.040,
) -> Dict[str, Any]:
    """Compute 3-channel (tau_x, tau_y, F_z) + gyroscopic-coupled smoothed residual res_single[N, 4]."""
    am = get_ds(u, "actuator_motors")
    av = get_ds(u, "vehicle_angular_velocity")
    sc = get_ds(u, "sensor_combined")
    aa = get_ds(u, "actuator_armed")
    ld = get_ds(u, "vehicle_land_detected")
    dist = get_ds(u, "distance_sensor")
    gt_lp = get_ds(u, "vehicle_local_position_groundtruth")

    if am is None or av is None or sc is None or len(am.data["timestamp"]) < 5:
        return {"valid": False, "t": np.array([]), "res_single": np.zeros((0, 4))}

    t = am.data["timestamp"].astype(float) * 1e-6
    u_raw = np.column_stack([am.data[f"control[{i}]"].astype(float) for i in range(4)])
    u_m = np.where(np.isfinite(u_raw), np.clip(u_raw, 0.0, 1.0), 0.0)

    params = getattr(u, "initial_parameters", {}) or {}
    if thr_mdl_fac is None:
        thr_mdl_fac = float(params.get("THR_MDL_FAC", 0.75 if gt_lp is not None else 0.0))
    if m_kg is None:
        m_kg = DEFAULT_MASS_SITL if gt_lp is not None else DEFAULT_MASS_REAL

    t_cmd = (1.0 - thr_mdl_fac) * u_m + thr_mdl_fac * (u_m * u_m)

    t_av = av.data["timestamp"].astype(float) * 1e-6
    wx = _finite_interp(t, t_av, av.data["xyz[0]"].astype(float), default=0.0)
    wy = _finite_interp(t, t_av, av.data["xyz[1]"].astype(float), default=0.0)
    wz = _finite_interp(t, t_av, av.data["xyz[2]"].astype(float), default=0.0)
    if "xyz_derivative[0]" in av.data and len(t_av) > 1:
        dwx = _finite_interp(t, t_av, av.data["xyz_derivative[0]"].astype(float), default=0.0)
        dwy = _finite_interp(t, t_av, av.data["xyz_derivative[1]"].astype(float), default=0.0)
    else:
        dwx = _safe_gradient(wx, t)
        dwy = _safe_gradient(wy, t)

    t_sc = sc.data["timestamp"].astype(float) * 1e-6
    az = _finite_interp(t, t_sc, sc.data["accelerometer_m_s2[2]"].astype(float), default=-9.80665)

    if aa is not None and len(aa.data["timestamp"]) > 0:
        t_aa = aa.data["timestamp"].astype(float) * 1e-6
        armed = lookup_zoh(t_aa, aa.data["armed"].astype(float), t, 0.0) > 0.5
        if "kill" in aa.data:
            not_killed = lookup_zoh(t_aa, aa.data["kill"].astype(float), t, 0.0) < 0.5
        else:
            not_killed = np.ones_like(armed)
    else:
        t_aa = np.array([])
        armed = np.ones(len(t), dtype=bool)
        not_killed = np.ones(len(t), dtype=bool)

    if ld is not None and len(ld.data["timestamp"]) > 0:
        t_ld = ld.data["timestamp"].astype(float) * 1e-6
        air = lookup_zoh(t_ld, ld.data["landed"].astype(float), t, 1.0) < 0.5
    else:
        air = np.ones(len(t), dtype=bool)

    if gt_lp is not None and len(gt_lp.data["timestamp"]) > 0:
        t_gt = gt_lp.data["timestamp"].astype(float) * 1e-6
        z_raw = -gt_lp.data["z"].astype(float)
        if aa is not None and len(t_aa) > 0:
            pre_arm_mask = lookup_zoh(t_aa, aa.data["armed"].astype(float), t_gt, 0.0) < 0.5
        else:
            pre_arm_mask = np.zeros(len(t_gt), dtype=bool)
        z_rest = _nanmedian_or_none(z_raw, pre_arm_mask)
        if z_rest is None:
            z_rest = _nanmin_or_none(z_raw) or 0.0
        h_agl = _finite_interp(t, t_gt, z_raw - z_rest, default=1.0)
    elif dist is not None and len(dist.data["timestamp"]) > 0:
        t_d = dist.data["timestamp"].astype(float) * 1e-6
        h_agl = _finite_interp(t, t_d, dist.data["current_distance"].astype(float), default=1.0)
    else:
        h_agl = np.ones(len(t), dtype=float)

    win_mask = _slice_mask(t, t0, t1)
    in_flight = armed & not_killed & air & (np.mean(u_m, axis=1) > 0.18) & np.isfinite(h_agl) & (h_agl > 0.28)
    clean_mask = in_flight & win_mask
    if t_fail_hint is not None:
        clean_mask &= t < (t_fail_hint - 0.05)

    t_hov_sum = _nanmedian_or_none(np.sum(t_cmd, axis=1), clean_mask)
    if t_hov_sum is None:
        t_hov_sum = 1.8
    t_hov_sum = max(t_hov_sum, 0.35)

    diffs = np.diff(t)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    dt = float(np.median(diffs)) if len(diffs) > 0 else 0.004
    dt = max(dt, 1e-3)
    win = max(1, int(round(smooth_s / dt)))

    t_sm = np.column_stack([_moving_avg(t_cmd[:, i], win) for i in range(4)])
    wx_s = _moving_avg(wx, win)
    wy_s = _moving_avg(wy, win)
    wz_s = _moving_avg(wz, win)
    dwx_s = _moving_avg(dwx, win)
    dwy_s = _moving_avg(dwy, win)
    az_s = _moving_avg(az, win)

    g = 9.80665
    t_scale = (m_kg * g) / t_hov_sum
    t_i = t_sm * t_scale  # Newtons per motor

    tau_x_cmd = arm_l * (-t_i[:, 0] + t_i[:, 1] + t_i[:, 2] - t_i[:, 3])
    tau_y_cmd = arm_l * (t_i[:, 0] - t_i[:, 1] + t_i[:, 2] - t_i[:, 3])
    fz_cmd = t_i[:, 0] + t_i[:, 1] + t_i[:, 2] + t_i[:, 3]

    ixx, iyy, izz = inertia
    tau_x_meas = ixx * dwx_s + (izz - iyy) * wy_s * wz_s
    tau_y_meas = iyy * dwy_s + (ixx - izz) * wx_s * wz_s
    fz_meas = -m_kg * az_s

    bx = _nanmedian_or_none(tau_x_cmd - tau_x_meas, clean_mask) or 0.0
    by = _nanmedian_or_none(tau_y_cmd - tau_y_meas, clean_mask) or 0.0

    f_hov = (m_kg * g) / 4.0
    dw = np.column_stack(
        [
            (tau_x_cmd - tau_x_meas - bx) / (arm_l * f_hov),
            (tau_y_cmd - tau_y_meas - by) / (arm_l * f_hov),
            (fz_cmd - fz_meas) / f_hov,
        ]
    )
    res_single = (dw @ M3_MIX) / 3.0

    # Sustained single-motor trigger (0 FP on all 7 real logs, <=110 ms on M1 crashes; u_m > 0.45 fixes 20% masking)
    trig = np.zeros((len(t), 4), dtype=bool)
    for i in range(4):
        others = np.delete(res_single, i, axis=1)
        opp_err = np.abs(res_single[:, OPP_MOTOR[i]] + res_single[:, i] / 3.0)
        adj_diff = np.abs(res_single[:, ADJ_MOTORS[i][0]] - res_single[:, ADJ_MOTORS[i][1]])
        trig[:, i] = (
            in_flight
            & np.isfinite(res_single[:, i])
            & np.isfinite(dw[:, 2])
            & (res_single[:, i] > 0.48)
            & ((res_single[:, i] - np.max(others, axis=1)) > 0.30)
            & (opp_err < 0.25)
            & (adj_diff < 0.25)
            & (dw[:, 2] > 0.25)
            & (u_m[:, i] > 0.45)
        )
    n_req = max(2, int(round(0.030 / dt)))
    trig_sust = np.zeros_like(trig)
    for i in range(4):
        csum = np.cumsum(trig[:, i].astype(int))
        ok = np.zeros(len(t), dtype=bool)
        if len(t) >= n_req:
            ok[n_req - 1 :] = (csum[n_req - 1 :] - np.concatenate(([0], csum[: -n_req]))) == n_req
        trig_sust[:, i] = ok

    return {
        "valid": True,
        "t": t,
        "dt": dt,
        "u_m": u_m,
        "u_raw": u_raw,
        "t_cmd": t_cmd,
        "t_i": t_i,
        "dw": dw,
        "res_single": res_single,
        "trig_sust": trig_sust,
        "in_flight": in_flight,
        "clean_mask": clean_mask,
        "win_mask": win_mask,
        "thr_mdl_fac": thr_mdl_fac,
        "t_hov_sum": t_hov_sum,
    }


def _get_sim_gz_fail_tel(u: Any) -> int:
    params = getattr(u, "initial_parameters", {}) or {}
    val = int(round(float(params.get("SIM_GZ_FAIL_TEL", 0))))
    for _, name, pval in getattr(u, "changed_parameters", []) or []:
        if name == "SIM_GZ_FAIL_TEL":
            val = int(round(float(pval)))
    return val


def _get_sim_gz_fail_lvl(u: Any) -> Optional[float]:
    params = getattr(u, "initial_parameters", {}) or {}
    val: Optional[float] = None
    if "SIM_GZ_FAIL_LVL" in params and _is_finite_num(params["SIM_GZ_FAIL_LVL"]):
        val = float(params["SIM_GZ_FAIL_LVL"])
    for _, name, pval in getattr(u, "changed_parameters", []) or []:
        if name == "SIM_GZ_FAIL_LVL" and _is_finite_num(pval):
            val = float(pval)
    return val


def _find_t_phys_fail_sitl(u: Any, fail_motor: int, t_param: Optional[float]) -> Optional[float]:
    """Detect physical torque-drop onset in SITL via 20ms-smoothed motor-axis angular-accel projection."""
    if t_param is None or fail_motor < 1 or fail_motor > 4:
        return None
    av = get_ds(u, "vehicle_angular_velocity")
    if av is None or len(av.data["timestamp"]) < 10:
        return None
    t_av = av.data["timestamp"].astype(float) * 1e-6
    if "xyz_derivative[0]" in av.data and "xyz_derivative[1]" in av.data:
        dwx = av.data["xyz_derivative[0]"].astype(float)
        dwy = av.data["xyz_derivative[1]"].astype(float)
    elif "xyz[0]" in av.data and "xyz[1]" in av.data:
        dwx = _safe_gradient(av.data["xyz[0]"].astype(float), t_av)
        dwy = _safe_gradient(av.data["xyz[1]"].astype(float), t_av)
    else:
        return None

    diffs = np.diff(t_av)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    dt = max(float(np.median(diffs)) if len(diffs) > 0 else 0.004, 1e-3)
    win = max(1, int(round(0.020 / dt)))
    dwx_sm = _moving_avg(dwx, win)
    dwy_sm = _moving_avg(dwy, win)

    k = fail_motor - 1
    proj = 0.5 * (-M3_MIX[0, k] * dwx_sm - M3_MIX[1, k] * dwy_sm)
    pre_mask = (t_av >= t_param - 0.50) & (t_av < t_param - 0.02) & np.isfinite(proj)
    pre_p95 = float(np.percentile(proj[pre_mask], 95)) if np.any(pre_mask) else 0.0
    thresh = max(0.35, 2.5 * pre_p95)

    search_mask = (t_av >= t_param) & (t_av <= t_param + 0.30) & np.isfinite(proj)
    if not np.any(search_mask):
        return None
    idxs = np.flatnonzero(search_mask)
    idx0, idx1 = int(idxs[0]), int(idxs[-1])
    cond = np.isfinite(proj[: idx1 + 1]) & (proj[: idx1 + 1] > thresh)
    return _first_sustained_true(t_av[: idx1 + 1], cond, idx0, min_dur_s=0.012, allow_tail=False)


def _find_t_fail_sitl(
    u: Any, fail_motor: int, t_fail_hint: Optional[float]
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Determine (t_fail_s, t_param_fail_s, t_rpm_drop_s, gz_param_lag_ms).

    CRITICAL: When SIM_GZ_FAIL_TEL == 0 (default sensorless mode), GZMixingInterfaceESC echoes
    commanded output into esc_status.esc_rpm until PX4 cuts the motor at t_detect_s.
    Only check esc_rpm drop when SIM_GZ_FAIL_TEL != 0!
    """
    t_param = None
    for ts_us, name, val in getattr(u, "changed_parameters", []) or []:
        if name == "SIM_GZ_FAIL_MOT" and int(round(float(val))) == fail_motor:
            t_param = float(ts_us) * 1e-6
            break
    if t_param is None:
        t_param = t_fail_hint

    sim_gz_fail_tel = _get_sim_gz_fail_tel(u)
    t_rpm_drop = None
    if sim_gz_fail_tel != 0:
        esc = get_ds(u, "esc_status")
        if esc is not None and fail_motor >= 1 and len(esc.data["timestamp"]) > 5:
            field = f"esc[{fail_motor - 1}].esc_rpm"
            if field in esc.data:
                t_esc = esc.data["timestamp"].astype(float) * 1e-6
                rpm = esc.data[field].astype(float)
                search_start = (t_param - 0.1) if t_param is not None else t_esc[0] + 1.0
                pre_mask = (t_esc >= search_start - 1.0) & (t_esc < search_start)
                pre_rpm = _nanmedian_or_none(rpm, pre_mask) or 0.0
                if pre_rpm > 50.0:
                    post_mask = (t_esc >= search_start) & np.isfinite(rpm) & (rpm < 0.90 * pre_rpm)
                    if np.any(post_mask):
                        t_rpm_drop = float(t_esc[np.flatnonzero(post_mask)[0]])

    gz_lag_ms = None
    t_fail = t_param
    if t_param is not None and t_rpm_drop is not None:
        gz_lag_ms = (t_rpm_drop - t_param) * 1000.0
        if (t_rpm_drop - t_param) > 0.05:
            t_fail = t_rpm_drop
    elif t_fail is None:
        t_fail = t_rpm_drop

    return t_fail, t_param, t_rpm_drop, gz_lag_ms


def _count_rising_edges(mask: np.ndarray) -> int:
    if len(mask) == 0:
        return 0
    m = mask.astype(int)
    return int(m[0] + np.sum((m[1:] == 1) & (m[:-1] == 0)))


def extract_ulog_metrics(
    ulg_path: str,
    case_id: str = "offline",
    tier: str = "offline",
    feature: str = "F4",
    mode: str = "offline_ulog",
    fail_motor_1based: int = 0,
    t_fail_hint: Optional[float] = None,
    t0: Optional[float] = None,
    t1: Optional[float] = None,
    expect_fault: bool = True,
    is_baseline: bool = False,
    max_detect_ms: float = 120.0,
    max_phys_detect_ms: Optional[float] = None,
    max_disarm_ms: float = 30.0,
    max_final_tilt_deg: float = 20.0,
    max_spin_tilt_deg: float = 30.0,
    max_touchdown_vz_mps: float = 1.2,
    max_xy_drift_m: Optional[float] = 3.0,
    max_cut_alt_m: float = 0.30,
    max_cut_vz_mps: float = 1.1,
    baseline_metrics: Optional[Dict[str, Any]] = None,
    ulog_obj: Optional[Any] = None,
) -> Dict[str, Any]:
    """Extract all quantitative metrics and evaluate acceptance gates from a ULog."""
    u = ulog_obj if ulog_obj is not None else ULog(ulg_path)

    aa = get_ds(u, "actuator_armed")
    am = get_ds(u, "actuator_motors")
    ao = get_ds(u, "actuator_outputs")
    av = get_ds(u, "vehicle_angular_velocity")
    sc = get_ds(u, "sensor_combined")
    att = get_ds(u, "vehicle_attitude")
    att_gt = get_ds(u, "vehicle_attitude_groundtruth")
    lp = get_ds(u, "vehicle_local_position")
    lp_gt = get_ds(u, "vehicle_local_position_groundtruth")
    dist = get_ds(u, "distance_sensor")
    fd = get_ds(u, "failure_detector_status")
    vs = get_ds(u, "vehicle_status")
    ca = get_ds(u, "control_allocator_status")
    hte = get_ds(u, "hover_thrust_estimate")
    esc = get_ds(u, "esc_status")

    is_sitl = lp_gt is not None or att_gt is not None
    params = getattr(u, "initial_parameters", {}) or {}
    changed_names = {n for _, n, _ in getattr(u, "changed_parameters", []) or []}
    has_ft_3mot = ("FT_3MOT_EN" in params) or ("FT_3MOT_EN" in changed_names)
    has_sim_gz_fail = any(p in params or p in changed_names for p in ("SIM_GZ_FAIL_MOT", "SIM_GZ_FAIL_LVL", "SIM_GZ_FAIL_TAU"))
    sim_gz_fail_tel = _get_sim_gz_fail_tel(u) if is_sitl else None
    sim_gz_fail_lvl = _get_sim_gz_fail_lvl(u) if is_sitl else None

    firmware_mode = "offline"
    if is_sitl:
        firmware_mode = "post_m3" if has_ft_3mot else "pre_m3"

    # Determine t_fail_s BEFORE compute_res_single so clean_mask excludes post-fault lag!
    t_param_fail_s = None
    t_rpm_drop_s = None
    gz_param_lag_ms = None
    t_phys_fail_s = None
    gz_phys_lag_ms = None
    if fail_motor_1based > 0:
        if is_sitl:
            t_fail_s, t_param_fail_s, t_rpm_drop_s, gz_param_lag_ms = _find_t_fail_sitl(
                u, fail_motor_1based, t_fail_hint
            )
            t_phys_fail_s = _find_t_phys_fail_sitl(u, fail_motor_1based, t_param_fail_s)
            if t_phys_fail_s is not None and t_param_fail_s is not None:
                gz_phys_lag_ms = (t_phys_fail_s - t_param_fail_s) * 1000.0
        else:
            t_fail_s = t_fail_hint
    else:
        t_fail_s = None

    # Compute res_single across log/window; only clip clean_mask at t_fail_s when a fault is expected
    res_info = compute_res_single(u, t0=t0, t1=t1, t_fail_hint=(t_fail_s if expect_fault else None))

    # Determine actuator_armed timeline & armed flight duration
    t_aa = aa.data["timestamp"].astype(float) * 1e-6 if aa is not None and len(aa.data["timestamp"]) > 0 else np.array([])
    actuator_armed_hz = 0.0
    armed_flight_s = 0.0
    if len(t_aa) > 1:
        aa_diffs = np.diff(t_aa)
        aa_diffs = aa_diffs[np.isfinite(aa_diffs) & (aa_diffs > 0.0)]
        if len(aa_diffs) > 0:
            med_dt_aa = float(np.median(aa_diffs))
            actuator_armed_hz = 1.0 / med_dt_aa if med_dt_aa > 0.0 else 0.0
        m_aa_win = _slice_mask(t_aa, t0, t1)
        aa_armed_arr = aa.data["armed"].astype(int) > 0
        dt_vec = np.empty_like(t_aa)
        dt_vec[:-1] = np.maximum(0.0, np.diff(t_aa))
        dt_vec[-1] = float(np.median(aa_diffs)) if len(aa_diffs) > 0 else 0.0
        armed_flight_s = float(np.sum(dt_vec[m_aa_win & aa_armed_arr]))

    def is_armed_at(tq: np.ndarray) -> np.ndarray:
        if len(t_aa) == 0:
            return np.ones(len(tq), dtype=bool)
        return lookup_zoh(t_aa, aa.data["armed"].astype(float), tq, 0.0) > 0.5

    # Determine firmware detection (t_detect_s, detected_motor, false_positives)
    t_detect_s = None
    detected_motor = None
    false_positives = 0
    uorb_detector_present = False

    if fd is not None and len(fd.data["timestamp"]) > 0 and "fd_motor" in fd.data:
        uorb_detector_present = True
        t_fd = fd.data["timestamp"].astype(float) * 1e-6
        m_win = _slice_mask(t_fd, t0, t1)
        fd_motor = fd.data["fd_motor"].astype(int) > 0
        mask_arr = fd.data["motor_failure_mask"].astype(int) if "motor_failure_mask" in fd.data else np.zeros(len(t_fd), dtype=int)
        armed_fd = is_armed_at(t_fd)
        if t_fail_s is not None and expect_fault:
            fp_mask = m_win & armed_fd & (t_fd < t_fail_s - 0.05) & fd_motor
            false_positives = _count_rising_edges(fp_mask)
            post_hits = np.flatnonzero(m_win & (t_fd >= t_fail_s) & fd_motor)
            if len(post_hits) > 0:
                idx = int(post_hits[0])
                t_detect_s = float(t_fd[idx])
                mval = int(mask_arr[idx])
                if mval > 0 and (mval & (mval - 1)) == 0:
                    detected_motor = int(round(math.log2(mval))) + 1
                elif mval > 0:
                    detected_motor = mval
        else:
            fp_mask = m_win & armed_fd & fd_motor
            false_positives = _count_rising_edges(fp_mask)
            if expect_fault is False:
                any_hits = np.flatnonzero(m_win & armed_fd & fd_motor)
                if len(any_hits) > 0:
                    t_detect_s = float(t_fd[int(any_hits[0])])
                    mval = int(mask_arr[int(any_hits[0])])
                    if mval > 0 and (mval & (mval - 1)) == 0:
                        detected_motor = int(round(math.log2(mval))) + 1
                    elif mval > 0:
                        detected_motor = mval
    elif vs is not None and len(vs.data["timestamp"]) > 0 and "failure_detector_status" in vs.data:
        t_vs = vs.data["timestamp"].astype(float) * 1e-6
        m_win = _slice_mask(t_vs, t0, t1)
        vs_fd = (vs.data["failure_detector_status"].astype(int) & 128) != 0
        armed_vs = is_armed_at(t_vs)
        if t_fail_s is not None and expect_fault:
            false_positives = _count_rising_edges(m_win & armed_vs & (t_vs < t_fail_s - 0.05) & vs_fd)
            post_hits = np.flatnonzero(m_win & (t_vs >= t_fail_s) & vs_fd)
            if len(post_hits) > 0:
                t_detect_s = float(t_vs[int(post_hits[0])])
        else:
            false_positives = _count_rising_edges(m_win & armed_vs & vs_fd)
            if expect_fault is False:
                any_hits = np.flatnonzero(m_win & armed_vs & vs_fd)
                if len(any_hits) > 0:
                    t_detect_s = float(t_vs[int(any_hits[0])])

    # Check actuator_motors NaN cutoff & control_allocator_status if fd_motor didn't catch motor index or timestamp
    if am is not None and len(am.data["timestamp"]) > 0 and t_fail_s is not None:
        t_am_det = am.data["timestamp"].astype(float) * 1e-6
        m_am_post = _slice_mask(t_am_det, t0, t1) & (t_am_det >= t_fail_s) & is_armed_at(t_am_det)
        if np.any(m_am_post):
            u_raw_det = np.column_stack([am.data[f"control[{i}]"].astype(float) for i in range(4)])
            nan_mask = np.isnan(u_raw_det) & m_am_post[:, None]
            nan_rows_mask = np.any(nan_mask, axis=1) if expect_fault else (np.sum(nan_mask, axis=1) == 1)
            if np.any(nan_rows_mask):
                rows = np.flatnonzero(nan_rows_mask)
                t_nan = float(t_am_det[rows[0]])
                cols = np.flatnonzero(nan_mask[rows[0]])
                if expect_fault or len(cols) == 1:
                    if t_detect_s is None or t_nan < t_detect_s:
                        t_detect_s = t_nan
                    if detected_motor is None and len(cols) == 1:
                        detected_motor = int(cols[0]) + 1

    if ca is not None and len(ca.data["timestamp"]) > 0 and "handled_motor_failure_mask" in ca.data and t_fail_s is not None:
        t_ca = ca.data["timestamp"].astype(float) * 1e-6
        hm = ca.data["handled_motor_failure_mask"].astype(int)
        hits = np.flatnonzero(_slice_mask(t_ca, t0, t1) & (t_ca >= t_fail_s) & (hm > 0))
        if len(hits) > 0:
            mval = int(hm[int(hits[0])])
            if detected_motor is None and mval > 0 and (mval & (mval - 1)) == 0:
                detected_motor = int(round(math.log2(mval))) + 1

    detection_latency_ms = ((t_detect_s - t_fail_s) * 1000.0) if (t_detect_s is not None and t_fail_s is not None) else None
    phys_detection_latency_ms = (
        ((t_detect_s - t_phys_fail_s) * 1000.0) if (t_detect_s is not None and t_phys_fail_s is not None) else None
    )

    # Reference res_single detector metrics
    res_t_detect_s = None
    res_detect_latency_ms = None
    res_detected_motor = None
    res_false_positives = 0
    res_max_healthy = None
    res_peak_failed = None
    if res_info["valid"]:
        t_r = res_info["t"]
        trig = res_info["trig_sust"]
        clean_m = res_info["clean_mask"]
        win_m = res_info["win_mask"]
        res_arr = res_info["res_single"]
        if np.any(clean_m):
            res_max_healthy = _nanmax_or_none(res_arr, clean_m)
        if t_fail_s is not None:
            for k in range(4):
                res_false_positives += _count_rising_edges(clean_m & trig[:, k])
            post_m = win_m & (t_r >= t_fail_s)
            any_hits = np.flatnonzero(post_m & np.any(trig, axis=1))
            if len(any_hits) > 0:
                idx = int(any_hits[0])
                res_t_detect_s = float(t_r[idx])
                res_detect_latency_ms = (res_t_detect_s - t_fail_s) * 1000.0
                row_vals = res_arr[idx]
                if np.any(np.isfinite(row_vals)):
                    res_detected_motor = int(np.nanargmax(row_vals)) + 1
            if fail_motor_1based >= 1 and np.any(post_m):
                res_peak_failed = _nanmax_or_none(res_arr[:, fail_motor_1based - 1], post_m)
        else:
            for k in range(4):
                res_false_positives += _count_rising_edges(clean_m & trig[:, k])
            if not expect_fault:
                any_hits = np.flatnonzero(clean_m & np.any(trig, axis=1))
                if len(any_hits) > 0:
                    idx = int(any_hits[0])
                    res_t_detect_s = float(t_r[idx])
                    row_vals = res_arr[idx]
                    if np.any(np.isfinite(row_vals)):
                        res_detected_motor = int(np.nanargmax(row_vals)) + 1

    # Altitude / ground-truth AGL & XY
    t_agl = np.array([])
    z_agl = np.array([])
    vz_agl = np.array([])
    x_enu = np.array([])
    y_enu = np.array([])
    used_lp_gt = False
    if lp_gt is not None and len(lp_gt.data["timestamp"]) > 5:
        used_lp_gt = True
        t_agl = lp_gt.data["timestamp"].astype(float) * 1e-6
        z_up = -lp_gt.data["z"].astype(float)
        pre_arm = ~is_armed_at(t_agl)
        z_rest = _nanmedian_or_none(z_up, pre_arm)
        if z_rest is None:
            z_rest = _nanmin_or_none(z_up) or 0.0
        z_agl = z_up - z_rest
        vz_agl = lp_gt.data["vz"].astype(float)
        x_enu = lp_gt.data["y"].astype(float)  # NED East -> ENU X
        y_enu = lp_gt.data["x"].astype(float)  # NED North -> ENU Y
    elif dist is not None and len(dist.data["timestamp"]) > 5:
        t_agl = dist.data["timestamp"].astype(float) * 1e-6
        d_raw = dist.data["current_distance"].astype(float)
        pre_arm = ~is_armed_at(t_agl)
        d_rest = _nanmedian_or_none(d_raw, pre_arm)
        if d_rest is None:
            d_rest = _nanmin_or_none(d_raw) or 0.0
        z_agl = np.where(np.isfinite(d_raw), np.maximum(0.0, d_raw - d_rest), np.nan)
        z_agl_smooth = _moving_avg(z_agl, 5)
        vz_agl = -_safe_gradient(z_agl_smooth, t_agl)
        if lp is not None and len(lp.data["timestamp"]) > 0:
            t_lp = lp.data["timestamp"].astype(float) * 1e-6
            x_enu = _finite_interp(t_agl, t_lp, lp.data["y"].astype(float), default=np.nan)
            y_enu = _finite_interp(t_agl, t_lp, lp.data["x"].astype(float), default=np.nan)

    max_z_agl_m = _nanmax_or_none(z_agl, _slice_mask(t_agl, t0, t1)) if len(t_agl) > 0 else None

    # Attitude & body-Z tilt
    att_src = att_gt if (att_gt is not None and len(att_gt.data["timestamp"]) > 5) else att
    t_att = np.array([])
    tilt_deg = np.array([])
    if att_src is not None and len(att_src.data["timestamp"]) > 5:
        t_att = att_src.data["timestamp"].astype(float) * 1e-6
        tilt_deg = q_to_tilt_deg(att_src.data["q[1]"].astype(float), att_src.data["q[2]"].astype(float))

    # Accelerometer magnitude (g)
    t_acc = np.array([])
    acc_g = np.array([])
    az_body = np.array([])
    if sc is not None and len(sc.data["timestamp"]) > 5:
        t_acc = sc.data["timestamp"].astype(float) * 1e-6
        ax = sc.data["accelerometer_m_s2[0]"].astype(float)
        ay = sc.data["accelerometer_m_s2[1]"].astype(float)
        az_body = sc.data["accelerometer_m_s2[2]"].astype(float)
        acc_g = np.sqrt(ax * ax + ay * ay + az_body * az_body) / 9.80665

    # Touchdown, cutoff, proactive cut, spin, braking, XY drift, EKF resets
    t_touchdown_s = None
    t_disarm_s = None
    disarm_latency_ms = None
    t_motors_cutoff_s = None
    motors_cutoff_latency_ms = None
    t_cut_s = None
    cut_to_touchdown_ms = None
    z_agl_at_disarm_m = None
    cut_alt_m = None
    cut_dist_bottom_m = None
    cut_vz_mps = None
    ground_active_cmd_max = None
    ground_active_ao_max = None
    ground_spin_rad_s = None
    ground_prop_strike_spin = None
    ao_gnd_active = False
    esc_respin_after_td = False
    final_tilt_deg = None
    max_tilt_deg = None
    stabilized_spinning_tilt_deg = None
    stabilized_spinning_tilt_p95_deg = None
    peak_yaw_rate_rad_s = None
    steady_yaw_rate_rad_s = None
    mass_kg = DEFAULT_MASS_SITL if is_sitl else DEFAULT_MASS_REAL
    min_moment_balance_spin_rad_s = _min_moment_balance_spin(mass_kg, DEFAULT_INERTIA, tilt_deg=30.0)
    min_moment_balance_spin_at_tilt_rad_s = None
    max_braking_decel_mps2 = None
    flip_detected = None
    touchdown_vz_mps = None
    touchdown_impact_g = None
    post_touchdown_flip_g = None
    xy_drift_m = None
    final_xy_drift_m = None
    ekf_resets_during_3mot = 0

    if t_fail_s is not None and len(t_agl) > 0:
        t_z04 = None
        first_air_t = None
        m_post = _slice_mask(t_agl, t0, t1) & (t_agl > t_fail_s)
        m_air = m_post & np.isfinite(z_agl) & (z_agl > 0.30)
        if np.any(m_air):
            first_air_t = float(t_agl[np.flatnonzero(m_air)[0]])
            td_hits = np.flatnonzero(m_post & (t_agl >= first_air_t) & np.isfinite(z_agl) & (z_agl <= 0.04))
            if len(td_hits) > 0:
                t_z04 = float(t_agl[int(td_hits[0])])

        t_imp4 = None
        if len(t_acc) > 0:
            t_imp_start = max(t_fail_s + 0.15, first_air_t if first_air_t is not None else t_fail_s)
            m_imp4 = (
                _slice_mask(t_acc, t0, t1)
                & (t_acc > t_imp_start)
                & (t_acc <= t_fail_s + 10.0)
                & np.isfinite(acc_g)
                & (acc_g > 4.0)
            )
            if len(t_agl) > 0:
                z_at_acc = _finite_interp(t_acc, t_agl, z_agl)
                if np.any(np.isfinite(z_at_acc)):
                    m_imp4 &= np.isfinite(z_at_acc) & (z_at_acc <= 0.70)
            if np.any(m_imp4):
                t_imp4 = float(t_acc[int(np.flatnonzero(m_imp4)[0])])

        if t_z04 is not None and (t_imp4 is None or t_imp4 >= t_z04 - 0.15):
            t_touchdown_s = t_z04
        elif t_imp4 is not None:
            t_touchdown_s = t_imp4
        elif len(t_acc) > 0:
            m_acc_post = _slice_mask(t_acc, t0, t1) & (t_acc > t_fail_s + 0.15) & (t_acc <= t_fail_s + 10.0) & np.isfinite(acc_g)
            if np.any(m_acc_post):
                idx_a = np.flatnonzero(m_acc_post)
                peak_i = idx_a[int(np.nanargmax(acc_g[idx_a]))]
                if acc_g[peak_i] > 2.5:
                    t_touchdown_s = float(t_acc[peak_i])

        # Source A: actuator_armed (armed == 0 or kill == 1)
        t_search = t_detect_s if t_detect_s is not None else t_fail_s
        t_kill_s = None
        if len(t_aa) > 0:
            disarm_hits = np.flatnonzero((t_aa > t_fail_s) & (aa.data["armed"].astype(int) == 0))
            if len(disarm_hits) > 0:
                t_disarm_s = float(t_aa[int(disarm_hits[0])])
                val_z = _finite_interp(np.array([t_disarm_s]), t_agl, z_agl)[0]
                z_agl_at_disarm_m = float(val_z) if _is_finite_num(val_z) else None
            if "kill" in aa.data:
                kill_hits = np.flatnonzero((t_aa >= t_search) & (aa.data["kill"].astype(int) == 1))
                if len(kill_hits) > 0:
                    t_kill_s = float(t_aa[int(kill_hits[0])])

        # Source B: actuator_outputs (DShot/PWM zeroing or disarmed baseline)
        t_ao_cut = None
        t_ao = np.array([])
        ao_mat = np.zeros((0, 4))
        ao_thresh = 10.0
        ao_dis = None
        ao_max_global = None
        if ao is not None and len(ao.data["timestamp"]) > 0 and all(f"output[{i}]" in ao.data for i in range(4)):
            t_ao = ao.data["timestamp"].astype(float) * 1e-6
            ao_mat = np.column_stack([ao.data[f"output[{i}]"].astype(float) for i in range(4)])
            ao_max_global = _nanmax_or_none(ao_mat)
            ao_max_row = np.nanmax(np.where(np.isfinite(ao_mat), ao_mat, -np.inf), axis=1)
            disarmed_ao = ~is_armed_at(t_ao)
            pre_fault_dis = (disarmed_ao & (t_ao < t_fail_s)) if t_fail_s is not None else disarmed_ao
            ao_dis = _nanmedian_or_none(ao_max_row, pre_fault_dis)
            if ao_dis is None:
                ao_dis = _nanmedian_or_none(ao_max_row, disarmed_ao)
            if ao_max_global is not None and ao_max_global <= 2.0:
                ao_thresh = max(0.05, (ao_dis or 0.0) + 0.02)
            elif ao_dis is not None and ao_dis >= 800.0:
                ao_thresh = ao_dis + 50.0
            else:
                ao_thresh = max(10.0, (ao_dis or 0.0) + 10.0)
            all_ao_off = np.all((~np.isfinite(ao_mat)) | (ao_mat <= ao_thresh), axis=1)
            start_ao = int(np.searchsorted(t_ao, t_search, side="left"))
            t_ao_cut = _first_sustained_true(t_ao, all_ao_off, start_ao, min_dur_s=0.020)

        # Source C: actuator_motors sustained all-off (searching from t_detect/t_fail, NOT t_touchdown - 0.05)
        t_am_cut = None
        t_am = np.array([])
        u_raw_am = np.zeros((0, 4))
        if am is not None and len(am.data["timestamp"]) > 0:
            t_am = am.data["timestamp"].astype(float) * 1e-6
            u_raw_am = np.column_stack([am.data[f"control[{i}]"].astype(float) for i in range(4)])
            all_off = np.all((~np.isfinite(u_raw_am)) | (u_raw_am <= 0.01), axis=1)
            start_am = int(np.searchsorted(t_am, t_search, side="left"))
            t_am_cut = _first_sustained_true(t_am, all_off, start_am, min_dur_s=0.020)

        cutoff_cands = [x for x in (t_ao_cut, t_am_cut, t_kill_s) if x is not None]
        if cutoff_cands:
            t_motors_cutoff_s = min(cutoff_cands)

        cut_cands = [x for x in (t_disarm_s, t_kill_s, t_ao_cut, t_am_cut) if x is not None]
        if cut_cands:
            t_cut_s = min(cut_cands)

        if t_cut_s is not None and len(t_agl) > 0:
            val_ch = _finite_interp(np.array([t_cut_s]), t_agl, z_agl)[0]
            cut_alt_m = float(val_ch) if _is_finite_num(val_ch) else None
            m_cvz = (t_agl >= t_cut_s - 0.04) & (t_agl <= t_cut_s)
            cut_vz_mps = _nanmedian_or_none(vz_agl, m_cvz)
            if cut_vz_mps is None:
                val_cvz = _finite_interp(np.array([t_cut_s]), t_agl, vz_agl)[0]
                cut_vz_mps = float(val_cvz) if _is_finite_num(val_cvz) else None

        if t_cut_s is not None and dist is not None and len(dist.data["timestamp"]) > 0:
            t_d = dist.data["timestamp"].astype(float) * 1e-6
            d_raw = dist.data["current_distance"].astype(float)
            val_cdb = _finite_interp(np.array([t_cut_s]), t_d, d_raw)[0]
            cut_dist_bottom_m = float(val_cdb) if _is_finite_num(val_cdb) else None

        if t_touchdown_s is not None:
            if t_disarm_s is not None:
                disarm_latency_ms = (t_disarm_s - t_touchdown_s) * 1000.0
            if t_motors_cutoff_s is not None:
                motors_cutoff_latency_ms = (t_motors_cutoff_s - t_touchdown_s) * 1000.0
            if t_cut_s is not None:
                cut_to_touchdown_ms = (t_cut_s - t_touchdown_s) * 1000.0

            m_vz = (t_agl >= t_touchdown_s - 0.05) & (t_agl <= t_touchdown_s)
            touchdown_vz_mps = _nanmedian_or_none(vz_agl, m_vz)

            if len(t_acc) > 0:
                m_imp = (t_acc >= t_touchdown_s - 0.10) & (t_acc <= t_touchdown_s + 0.30)
                touchdown_impact_g = _nanmax_or_none(acc_g, m_imp)
                m_flip_g = (t_acc >= t_touchdown_s + 0.25) & (t_acc <= t_touchdown_s + 2.0)
                post_touchdown_flip_g = _nanmax_or_none(acc_g, m_flip_g)

            if len(t_am) > 0:
                m_gnd_am = (t_am >= t_touchdown_s + 0.030) & (t_am <= t_touchdown_s + 1.5)
                if np.any(m_gnd_am):
                    u_clean = np.where(np.isfinite(u_raw_am), u_raw_am, 0.0)
                    ground_active_cmd_max = _nanmax_or_none(u_clean, m_gnd_am)

            if len(t_ao) > 0:
                m_gnd_ao = (t_ao >= t_touchdown_s + 0.030) & (t_ao <= t_touchdown_s + 1.5)
                if np.any(m_gnd_ao):
                    ground_active_ao_max = _nanmax_or_none(ao_mat, m_gnd_ao)
                    ao_thresh_gnd = 0.05 if (ao_max_global is not None and ao_max_global <= 2.0 and (ao_dis or 0.0) <= 0.03) else ao_thresh
                    ao_gnd_active = bool(ground_active_ao_max is not None and ground_active_ao_max > ao_thresh_gnd)

            if esc is not None and len(esc.data["timestamp"]) > 0 and "esc[0].esc_rpm" in esc.data and sim_gz_fail_tel != 0:
                t_e = esc.data["timestamp"].astype(float) * 1e-6
                rpms = np.column_stack([esc.data[f"esc[{i}].esc_rpm"].astype(float) for i in range(4)])
                m_ge = (t_e >= t_touchdown_s + 0.25) & (t_e <= t_touchdown_s + 1.5) & (~is_armed_at(t_e))
                max_g_rpm = _nanmax_or_none(rpms, m_ge)
                if max_g_rpm is not None and max_g_rpm > 200.0:
                    esc_respin_after_td = True

            if av is not None and len(av.data["timestamp"]) > 0:
                t_av = av.data["timestamp"].astype(float) * 1e-6
                wz_av = av.data["xyz[2]"].astype(float)
                t_end_av = float(t_av[-1]) if t1 is None else min(float(t_av[-1]), t1)
                m_gnd_wz = (t_av >= t_touchdown_s + 0.25) & (t_av <= min(t_end_av, t_touchdown_s + 1.5))
                ground_spin_rad_s = _nanmax_or_none(np.abs(wz_av), m_gnd_wz)

                t_spin_end = min(t_cut_s, t_touchdown_s) if t_cut_s is not None else t_touchdown_s
                m_pk_wz = (t_av >= t_fail_s) & (t_av <= t_spin_end)
                peak_yaw_rate_rad_s = _nanmax_or_none(np.abs(wz_av), m_pk_wz)

                w_a = t_fail_s + 0.5
                w_b = t_spin_end - 0.1
                if (w_b - w_a) >= 0.3:
                    m_wz = (t_av >= w_a) & (t_av <= w_b)
                    steady_yaw_rate_rad_s = _nanmedian_or_none(np.abs(wz_av), m_wz)
                elif (t_spin_end - 0.05) - (t_fail_s + 0.3) >= 0.15:
                    # Short low-altitude descent fallback
                    m_wz = (t_av >= t_fail_s + 0.3) & (t_av <= t_spin_end - 0.05)
                    steady_yaw_rate_rad_s = _nanmedian_or_none(np.abs(wz_av), m_wz)

            # Max vertical braking deceleration
            t_brk_start = t_detect_s if t_detect_s is not None else t_fail_s
            t_brk_end = (min(t_cut_s, t_touchdown_s) if t_cut_s is not None else t_touchdown_s) - 0.05
            if used_lp_gt and len(t_agl) > 5 and t_brk_end > t_brk_start + 0.05:
                diffs_a = np.diff(t_agl)
                diffs_a = diffs_a[np.isfinite(diffs_a) & (diffs_a > 0)]
                dt_a = float(np.median(diffs_a)) if len(diffs_a) > 0 else 0.004
                win_50ms = max(1, int(round(0.050 / max(dt_a, 1e-3))))
                vz_sm = _moving_avg(vz_agl, win_50ms)
                decel_arr = -_safe_gradient(vz_sm, t_agl)
                m_brake = (t_agl >= t_brk_start) & (t_agl <= t_brk_end) & np.isfinite(z_agl) & (z_agl > 0.06)
                max_braking_decel_mps2 = _nanmax_or_none(decel_arr, m_brake)
            if max_braking_decel_mps2 is None and len(t_acc) > 5 and len(t_att) > 5 and t_brk_end > t_brk_start + 0.05:
                # Fallback: rotated world-Z (-a_world_z - g) from sensor_combined + attitude
                ax_s = sc.data["accelerometer_m_s2[0]"].astype(float)
                ay_s = sc.data["accelerometer_m_s2[1]"].astype(float)
                az_s = sc.data["accelerometer_m_s2[2]"].astype(float)
                q0_i = _finite_interp(t_acc, t_att, att_src.data["q[0]"].astype(float), default=1.0)
                q1_i = _finite_interp(t_acc, t_att, att_src.data["q[1]"].astype(float), default=0.0)
                q2_i = _finite_interp(t_acc, t_att, att_src.data["q[2]"].astype(float), default=0.0)
                q3_i = _finite_interp(t_acc, t_att, att_src.data["q[3]"].astype(float), default=0.0)
                r20 = 2.0 * (q1_i * q3_i - q0_i * q2_i)
                r21 = 2.0 * (q2_i * q3_i + q0_i * q1_i)
                r22 = 1.0 - 2.0 * (q1_i * q1_i + q2_i * q2_i)
                az_world_ned = r20 * ax_s + r21 * ay_s + r22 * az_s
                decel_world = -az_world_ned - 9.80665
                m_bw = (t_acc >= t_brk_start) & (t_acc <= t_brk_end)
                max_braking_decel_mps2 = _nanmax_or_none(decel_world, m_bw)

            if len(x_enu) > 0:
                x0 = float(_finite_interp(np.array([t_fail_s]), t_agl, x_enu)[0])
                y0 = float(_finite_interp(np.array([t_fail_s]), t_agl, y_enu)[0])
                if _is_finite_num(x0) and _is_finite_num(y0):
                    t_end_agl = float(t_agl[-1]) if t1 is None else min(float(t_agl[-1]), t1)
                    radial_xy = np.hypot(x_enu - x0, y_enu - y0)
                    m_xy = (t_agl >= t_fail_s) & (t_agl <= min(t_end_agl, t_touchdown_s + 1.0))
                    xy_drift_m = _nanmax_or_none(radial_xy, m_xy)
                    m_fin_xy = (t_agl >= t_touchdown_s + 0.5) & (t_agl <= min(t_end_agl, t_touchdown_s + 1.5))
                    final_xy_drift_m = _nanmedian_or_none(radial_xy, m_fin_xy)
                    if final_xy_drift_m is None:
                        val_fxy = _finite_interp(np.array([min(t_end_agl, t_touchdown_s + 0.5)]), t_agl, radial_xy)[0]
                        final_xy_drift_m = float(val_fxy) if _is_finite_num(val_fxy) else None

        if len(t_att) > 0:
            t_end = float(t_att[-1]) if t1 is None else min(float(t_att[-1]), t1)
            m_post_att = (t_att >= t_fail_s) & (t_att <= t_end)
            max_tilt_deg = _nanmax_or_none(tilt_deg, m_post_att)
            if t_touchdown_s is not None:
                m_fin = (t_att >= t_touchdown_s + 1.0) & (t_att <= min(t_end, t_touchdown_s + 2.0))
                if not np.any(m_fin & np.isfinite(tilt_deg)):
                    m_fin = (t_att >= t_touchdown_s + 0.3) & (t_att <= t_end)
                final_tilt_deg = _nanmedian_or_none(tilt_deg, m_fin)
                if max_tilt_deg is not None and final_tilt_deg is not None:
                    flip_detected = bool(max_tilt_deg >= 75.0 or final_tilt_deg >= 45.0)
                elif max_tilt_deg is not None:
                    flip_detected = bool(max_tilt_deg >= 75.0)

                t_spin_end = min(t_cut_s, t_touchdown_s) if t_cut_s is not None else t_touchdown_s
                w_a = t_fail_s + 0.5
                w_b = t_spin_end - 0.1
                if (w_b - w_a) >= 0.3:
                    m_spin = (t_att >= w_a) & (t_att <= w_b)
                    stabilized_spinning_tilt_deg = _nanmax_or_none(tilt_deg, m_spin)
                    stabilized_spinning_tilt_p95_deg = _nanpercentile_or_none(tilt_deg, 95, m_spin)
                elif (t_spin_end - 0.05) - (t_fail_s + 0.3) >= 0.15:
                    m_spin = (t_att >= t_fail_s + 0.3) & (t_att <= t_spin_end - 0.05)
                    stabilized_spinning_tilt_deg = _nanmax_or_none(tilt_deg, m_spin)
                    stabilized_spinning_tilt_p95_deg = _nanpercentile_or_none(tilt_deg, 95, m_spin)

                if stabilized_spinning_tilt_p95_deg is not None and 5.0 < stabilized_spinning_tilt_p95_deg < 80.0:
                    min_moment_balance_spin_at_tilt_rad_s = _min_moment_balance_spin(
                        mass_kg, DEFAULT_INERTIA, tilt_deg=stabilized_spinning_tilt_p95_deg
                    )

        if t_touchdown_s is not None:
            powered_on_ground = bool(
                ao_gnd_active
                or (ground_active_cmd_max is not None and ground_active_cmd_max > 0.01)
                or esc_respin_after_td
            )
            unpowered_ground_flip = bool(
                (flip_detected is True)
                or (final_tilt_deg is not None and final_tilt_deg >= 20.0)
            )
            ground_prop_strike_spin = bool(
                powered_on_ground
                or (
                    post_touchdown_flip_g is not None
                    and post_touchdown_flip_g > 3.0
                    and unpowered_ground_flip
                )
            )

        if lp is not None and len(lp.data["timestamp"]) > 1:
            t_lp = lp.data["timestamp"].astype(float) * 1e-6
            t_end_rst = t_touchdown_s if t_touchdown_s is not None else float(t_lp[-1])
            m_rst = (t_lp >= t_fail_s) & (t_lp <= t_end_rst)
            if np.sum(m_rst) >= 2:
                for col in ("xy_reset_counter", "vxy_reset_counter", "heading_reset_counter"):
                    if col in lp.data:
                        vals = lp.data[col].astype(int)[m_rst]
                        ekf_resets_during_3mot += int(np.sum(np.diff(vals) > 0))

    # Hover thrust estimate summary (diagnostic)
    hte_median = None
    if hte is not None and len(hte.data["timestamp"]) > 0:
        t_h = hte.data["timestamp"].astype(float) * 1e-6
        mh = _slice_mask(t_h, t0, t1)
        if "valid" in hte.data:
            mh &= hte.data["valid"].astype(int) > 0
        if t_fail_s is not None:
            mh &= t_h < t_fail_s
        hte_median = _nanmedian_or_none(hte.data["hover_thrust"].astype(float), mh)

    metrics: Dict[str, Any] = {
        "case_id": case_id,
        "tier": tier,
        "feature": feature,
        "mode": mode,
        "is_baseline": bool(is_baseline),
        "ulog_path": ulg_path,
        "window": [t0, t1],
        "firmware_mode": firmware_mode,
        "uorb_detector_present": uorb_detector_present,
        "sim_gz_fail_tel": sim_gz_fail_tel,
        "sim_gz_fail_lvl": sim_gz_fail_lvl,
        "actuator_armed_hz": actuator_armed_hz,
        "armed_flight_s": armed_flight_s,
        "max_z_agl_m": max_z_agl_m,
        "injection_method": (
            "real_failure" if (not is_sitl and expect_fault) else
            ("sim_gz_fail_mot" if (is_sitl and fail_motor_1based > 0 and has_sim_gz_fail) else
             ("mavlink_inject_failure_pre_m3" if (is_sitl and fail_motor_1based > 0) else "none"))
        ),
        "expected_motor": fail_motor_1based if fail_motor_1based > 0 else None,
        "detected_motor": detected_motor,
        "t_fail_s": t_fail_s,
        "t_param_fail_s": t_param_fail_s,
        "t_phys_fail_s": t_phys_fail_s,
        "t_rpm_drop_s": t_rpm_drop_s,
        "gz_param_lag_ms": gz_param_lag_ms,
        "gz_phys_lag_ms": gz_phys_lag_ms,
        "t_detect_s": t_detect_s,
        "detection_latency_ms": detection_latency_ms,
        "phys_detection_latency_ms": phys_detection_latency_ms,
        "res_detected_motor": res_detected_motor,
        "res_t_detect_s": res_t_detect_s,
        "res_detect_latency_ms": res_detect_latency_ms,
        "res_max_healthy": res_max_healthy,
        "res_peak_failed": res_peak_failed,
        "t_touchdown_s": t_touchdown_s,
        "t_disarm_s": t_disarm_s,
        "disarm_latency_ms": disarm_latency_ms,
        "t_motors_cutoff_s": t_motors_cutoff_s,
        "motors_cutoff_latency_ms": motors_cutoff_latency_ms,
        "t_cut_s": t_cut_s,
        "cut_to_touchdown_ms": cut_to_touchdown_ms,
        "cut_alt_m": cut_alt_m,
        "cut_dist_bottom_m": cut_dist_bottom_m,
        "cut_vz_mps": cut_vz_mps,
        "ground_active_cmd_max": ground_active_cmd_max,
        "ground_active_ao_max": ground_active_ao_max,
        "ground_spin_rad_s": ground_spin_rad_s,
        "ground_prop_strike_spin": ground_prop_strike_spin,
        "z_agl_at_disarm_m": z_agl_at_disarm_m,
        "final_tilt_deg": final_tilt_deg,
        "max_tilt_deg": max_tilt_deg,
        "stabilized_spinning_tilt_deg": stabilized_spinning_tilt_deg,
        "stabilized_spinning_tilt_p95_deg": stabilized_spinning_tilt_p95_deg,
        "peak_yaw_rate_rad_s": peak_yaw_rate_rad_s,
        "steady_yaw_rate_rad_s": steady_yaw_rate_rad_s,
        "min_moment_balance_spin_rad_s": min_moment_balance_spin_rad_s,
        "min_moment_balance_spin_at_tilt_rad_s": min_moment_balance_spin_at_tilt_rad_s,
        "max_braking_decel_mps2": max_braking_decel_mps2,
        "flip_detected": flip_detected,
        "touchdown_vz_mps": touchdown_vz_mps,
        "touchdown_impact_g": touchdown_impact_g,
        "post_touchdown_flip_g": post_touchdown_flip_g,
        "xy_drift_m": xy_drift_m,
        "final_xy_drift_m": final_xy_drift_m,
        "ekf_resets_during_3mot": ekf_resets_during_3mot,
        "false_positives": false_positives,
        "res_false_positives": res_false_positives,
        "hte_median": hte_median,
    }

    # Ensure zero NaN/Inf values leak into metrics dict (sanitize non-finite floats to None)
    for k, v in list(metrics.items()):
        if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
            metrics[k] = None

    passed, reasons = evaluate_gates(
        metrics,
        expect_fault=expect_fault,
        is_baseline=is_baseline,
        max_detect_ms=max_detect_ms,
        max_phys_detect_ms=max_phys_detect_ms,
        max_disarm_ms=max_disarm_ms,
        max_final_tilt_deg=max_final_tilt_deg,
        max_spin_tilt_deg=max_spin_tilt_deg,
        max_touchdown_vz_mps=max_touchdown_vz_mps,
        max_xy_drift_m=max_xy_drift_m,
        max_cut_alt_m=max_cut_alt_m,
        max_cut_vz_mps=max_cut_vz_mps,
        baseline_metrics=baseline_metrics,
    )
    metrics["passed"] = passed
    metrics["status"] = "PASS" if passed else "FAIL"
    metrics["failure_reasons"] = reasons
    return metrics


def evaluate_gates(
    m: Dict[str, Any],
    expect_fault: bool = True,
    is_baseline: bool = False,
    max_detect_ms: float = 120.0,
    max_phys_detect_ms: Optional[float] = None,
    max_disarm_ms: float = 30.0,
    max_final_tilt_deg: float = 20.0,
    max_spin_tilt_deg: float = 30.0,
    max_touchdown_vz_mps: float = 1.2,
    max_xy_drift_m: Optional[float] = 3.0,
    max_cut_alt_m: float = 0.30,
    max_cut_vz_mps: float = 1.1,
    baseline_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    fp = m.get("false_positives", 0)
    if not _is_finite_num(fp) or fp > 0:
        reasons.append(f"false_positives={fp} > 0")
    rfp = m.get("res_false_positives", 0)
    if not _is_finite_num(rfp) or rfp > 0:
        reasons.append(f"res_false_positives={rfp} > 0")

    if not expect_fault:
        if m.get("detected_motor") is not None or m.get("t_detect_s") is not None:
            reasons.append(
                f"unexpected uorb motor detection: motor={m.get('detected_motor')} t={m.get('t_detect_s')}"
            )
        if m.get("res_detected_motor") is not None or m.get("res_t_detect_s") is not None:
            reasons.append(
                f"unexpected residual motor detection: motor={m.get('res_detected_motor')} t={m.get('res_t_detect_s')}"
            )
        if m.get("mode") == "sitl":
            arm_s = m.get("armed_flight_s")
            if not _is_finite_num(arm_s) or float(arm_s) <= 1.0:
                reasons.append(f"unarmed/aborted SITL log: armed_flight_s={arm_s} <= 1.0")
            mz = m.get("max_z_agl_m")
            if not _is_finite_num(mz) or float(mz) < 0.50:
                reasons.append(f"insufficient flight altitude in SITL log: max_z_agl_m={mz} < 0.50")
        return len(reasons) == 0, reasons

    # Offline real logs without uORB failure_detector_status use res_single detector
    if m.get("mode") == "offline_ulog" and not m.get("uorb_detector_present", False):
        exp_m = m.get("expected_motor")
        r_det = m.get("res_detected_motor")
        r_lat = m.get("res_detect_latency_ms")
        if r_det != exp_m:
            reasons.append(f"res_detected_motor={r_det} != expected={exp_m}")
        if not _is_finite_num(r_lat) or float(r_lat) < 0.0 or float(r_lat) > max_detect_ms:
            reasons.append(f"res_detect_latency_ms={r_lat} not in [0, {max_detect_ms}]")
        return len(reasons) == 0, reasons

    if is_baseline:
        # Unpatched baseline is expected to have valid touchdown metrics (used for relative comparison)
        if not _is_finite_num(m.get("t_touchdown_s")):
            reasons.append("baseline missing t_touchdown_s")
        return len(reasons) == 0, reasons

    # Full post-M3 SITL FTC gates
    exp_m = m.get("expected_motor")
    if m.get("detected_motor") != exp_m:
        reasons.append(f"detected_motor={m.get('detected_motor')} != expected={exp_m}")
    d_lat = m.get("detection_latency_ms")
    if not _is_finite_num(d_lat) or float(d_lat) < 0.0 or float(d_lat) > max_detect_ms:
        reasons.append(f"detection_latency_ms={d_lat} not in [0, {max_detect_ms}]")
    if max_phys_detect_ms is not None:
        p_lat = m.get("phys_detection_latency_ms")
        if not _is_finite_num(p_lat) or float(p_lat) < 0.0 or float(p_lat) > max_phys_detect_ms:
            reasons.append(f"phys_detection_latency_ms={p_lat} not in [0, {max_phys_detect_ms}]")
    if m.get("flip_detected") is not False:
        reasons.append(f"flip_detected={m.get('flip_detected')} (max_tilt={m.get('max_tilt_deg')})")
    fin_t = m.get("final_tilt_deg")
    if not _is_finite_num(fin_t) or float(fin_t) >= max_final_tilt_deg:
        reasons.append(f"final_tilt_deg={fin_t} >= {max_final_tilt_deg}")
    sp_t = m.get("stabilized_spinning_tilt_deg")
    if sp_t is not None:
        if not _is_finite_num(sp_t) or float(sp_t) >= max_spin_tilt_deg:
            reasons.append(f"stabilized_spinning_tilt_deg={sp_t} >= {max_spin_tilt_deg}")

    # Strict horizontal radial XY drift gate (< 3.0 m on hover/yaw/partial FTC cases)
    if max_xy_drift_m is not None:
        xyd = m.get("xy_drift_m")
        if not _is_finite_num(xyd) or float(xyd) >= max_xy_drift_m:
            reasons.append(f"xy_drift_m={xyd} >= {max_xy_drift_m}")
        fxyd = m.get("final_xy_drift_m")
        if fxyd is not None and (not _is_finite_num(fxyd) or float(fxyd) >= max_xy_drift_m):
            reasons.append(f"final_xy_drift_m={fxyd} >= {max_xy_drift_m}")

    # Joint proactive near-ground cut vs < 30 ms touchdown disarm gate
    dis_ms = m.get("disarm_latency_ms")
    cut_ms = m.get("motors_cutoff_latency_ms")
    cut_lat_ms = m.get("cut_to_touchdown_ms")
    if cut_lat_ms is None:
        # Backward compatibility for synthetic summary dicts calling evaluate_gates() directly
        cands = [float(x) for x in (cut_ms, dis_ms) if _is_finite_num(x)]
        cut_lat_ms = min(cands) if cands else None

    if not _is_finite_num(cut_lat_ms) or float(cut_lat_ms) >= max_disarm_ms:
        reasons.append(
            f"cut_to_touchdown_ms={cut_lat_ms}, disarm_latency_ms={dis_ms}, motors_cutoff_ms={cut_ms} >= {max_disarm_ms}"
        )

    aa_hz = m.get("actuator_armed_hz", 0.0)
    has_aa = (_is_finite_num(aa_hz) and float(aa_hz) > 0.0) or (dis_ms is not None)
    require_disarm = has_aa or (m.get("mode") == "sitl" and _is_finite_num(m.get("t_touchdown_s")))
    if require_disarm:
        if not _is_finite_num(dis_ms) or float(dis_ms) >= max_disarm_ms:
            aa_str = f"{float(aa_hz):.2f}" if _is_finite_num(aa_hz) else str(aa_hz)
            reasons.append(f"disarm_latency_ms={dis_ms} >= {max_disarm_ms} (actuator_armed_hz={aa_str})")

    is_proactive_early = (_is_finite_num(cut_lat_ms) and float(cut_lat_ms) < 0.0) or (
        _is_finite_num(dis_ms) and float(dis_ms) < 0.0
    )
    if is_proactive_early:
        cut_h = m.get("cut_alt_m")
        if not _is_finite_num(cut_h) or float(cut_h) < 0.0 or float(cut_h) > max_cut_alt_m:
            reasons.append(f"proactive cut_alt_m={cut_h} not in [0, {max_cut_alt_m}]")
        cut_vz = m.get("cut_vz_mps")
        if not _is_finite_num(cut_vz) or float(cut_vz) < -0.5 or float(cut_vz) > max_cut_vz_mps:
            reasons.append(f"proactive cut_vz_mps={cut_vz} not in [-0.5, {max_cut_vz_mps}]")

    z_dis = m.get("z_agl_at_disarm_m")
    if z_dis is not None:
        if not _is_finite_num(z_dis) or float(z_dis) > max_cut_alt_m:
            reasons.append(f"mid-air disarm z_agl_at_disarm_m={z_dis} > {max_cut_alt_m}")

    gnd_cmd = m.get("ground_active_cmd_max")
    if gnd_cmd is not None and (not _is_finite_num(gnd_cmd) or float(gnd_cmd) > 0.01):
        reasons.append(f"ground_active_cmd_max={gnd_cmd} > 0.01 (motors active after touchdown)")
    if m.get("ground_prop_strike_spin") is True:
        reasons.append("ground_prop_strike_spin=True (post-touchdown spin/re-tip detected)")

    vz = m.get("touchdown_vz_mps")
    if baseline_metrics is not None:
        b_vz = baseline_metrics.get("touchdown_vz_mps")
        b_g = baseline_metrics.get("touchdown_impact_g")
        imp_g = m.get("touchdown_impact_g")
        if not _is_finite_num(b_vz) or not _is_finite_num(b_g):
            reasons.append(f"baseline_metrics missing/non-finite touchdown_vz_mps={b_vz} or touchdown_impact_g={b_g}")
        else:
            if not _is_finite_num(vz) or float(vz) >= float(b_vz):
                reasons.append(f"touchdown_vz_mps={vz} not lower than baseline={b_vz}")
            if not _is_finite_num(imp_g) or float(imp_g) >= float(b_g):
                reasons.append(f"touchdown_impact_g={imp_g} not lower than baseline={b_g}")
    else:
        if not _is_finite_num(vz) or float(vz) >= max_touchdown_vz_mps:
            reasons.append(f"touchdown_vz_mps={vz} >= {max_touchdown_vz_mps}")

    return len(reasons) == 0, reasons
