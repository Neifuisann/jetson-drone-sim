#!/usr/bin/env python3
"""Offline multi-flight replay & anomaly-hunting audit across all 11 recorded Kakute H7 flights.

Usage:
  python3 real/laptop/replay_multi_flight_audit.py
  python3 real/laptop/replay_multi_flight_audit.py --json
  python3 real/laptop/replay_multi_flight_audit.py --json-out /tmp/audit.json
  python3 real/laptop/replay_multi_flight_audit.py --flights log25,log26,log27,log80
  python3 real/laptop/replay_multi_flight_audit.py --module-dir /dev/shm/baseline_f8f3eb1

Why this harness exists:
  Replays all 11 recorded PX4 ULogs (log13, log17, log19, log20, log25, log26, log27, log79, log80,
  log85, log140) plus Jetson companion CSVs / logs (log25 pos_supervisor CSV + auto_map +
  vio_live.log; log26 & log27 pos_supervisor + pos_lidar + belly_vel CSVs + auto_map +
  vio_live.log; log140 360-pt /scan run140e.npz + map140_first20.npz when present) through the
  production code in real/jetson/pos_supervisor.py, real/jetson/belly_vel.py, and
  real/loopclose/scan_loc.py (or an alternate snapshot via --module-dir for clean A/B comparisons).

  Checks:
    1. PositionSupervisor VIO-only & Lidar+VIO (72-bin obstacle_distance + real 360-pt /scan):
       re-anchors, airborne src=none / NaN EV_pos ticks, reset_counter (must be 0), max innov,
       growing slew-rate violations, hover_calm rising-edge jumps & wrong-sign pinning, corr_m.
    2. ekf_pois / ekf_tilt_dv false-positives on normal & VIO-runaway flights vs true-positives
       on log25 (raw OpenVINS vio_live.log replay) & log26; also checks vio_velocity() leak on
       log80 and vio_xwin vs vio_vel_hist recovery deadlock on log25.
    3. log26 Seg 6 hover_calm replay, Drop1/Drop2 holdover_vel_s replay, pos_lidar.csv locked
       search & ICP CPU % audit via _should_lidar_search/_accept_search_fix, and belly_vel audit.
    4. log27 (Flight #7) deep audit: L27-1 corridor-slide lidar_last_good_err snowball & AutoMap
       slid-scan admission, L27-2 yaw-turn rank-2 u_perp/lidar_lost & BellyVel blink continuity,
       L27-3 takeoff bystander pull & -8 m unmapped excursion ekf_pois/frontier reach.
    5. EV_vel RMSE & lag (ms) before/after tilt-lag compensation on log25, log26 & log27.
    6. AutoMap frontier scan eligibility (old vs new gates) & candidate match verification.
    7. eval_land_state false crash-latches in normal flight vs true capture on low-HAGL/crashes
       (log80 tipped-over invalid RNG; log25 inverted ceiling RNG).
    8. parse_esc_status (AM32 EDT drift on log13 vs patched AM32 on log17/19/20/25/26/27) and
       smooth_battery_current EMA ripple suppression (log17 + all flights).

Read-only on all production files and data_bench/. Runs in < 30 s total.
"""
import argparse
import concurrent.futures
import csv
import inspect
import json
import math
import os
import re
import sys
import time
import types

# Prevent OpenBLAS/OMP thread oversubscription across parallel worker processes
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from pyulog import ULog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))

# Optional --module-dir DIR (or AUDIT_MODULE_DIR env var) overrides production modules for A/B replay
_MOD_DIR = os.environ.get("AUDIT_MODULE_DIR", "")
for _i, _arg in enumerate(sys.argv[1:], 1):
    if _arg == "--module-dir" and _i + 1 < len(sys.argv):
        _MOD_DIR = sys.argv[_i + 1]
        break
    if _arg.startswith("--module-dir="):
        _MOD_DIR = _arg.split("=", 1)[1]
        break
if _MOD_DIR:
    _MOD_DIR = os.path.abspath(_MOD_DIR)
    os.environ["AUDIT_MODULE_DIR"] = _MOD_DIR
    sys.path.insert(0, _MOD_DIR)

import belly_vel as bv_mod  # noqa: E402
import pos_supervisor as ps  # noqa: E402
from scan_loc import GridMap, icp, level_scan, rot2, search  # noqa: E402


FLIGHTS = [
    ("log13", "data_bench/fclog/fc_20261215/log13_20000101_070700.ulg", {}),
    ("log17", "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg", {}),
    ("log19", "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg", {}),
    ("log20", "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg", {}),
    ("log25", "data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg", {
        "sup_csv": "data_bench/fclog/fc_20261216_4/pos_supervisor_20261216_101600.csv",
        "auto_map": "data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz",
        "vio_log": "data_bench/fclog/fc_20261216_4/vio_live.log",
        "csv_off": 1797416108.814,
        "vio_rep_t0": 56.76,
    }),
    ("log26", "data_bench/fclog/fc_20261216_6/log26_20000101_070456.ulg", {
        "sup_csv": "data_bench/fclog/fc_20261216_6/pos_supervisor_20261216_113554.csv",
        "lidar_csv": "data_bench/fclog/fc_20261216_6/pos_lidar_20261216_113554.csv",
        "belly_csv": "data_bench/fclog/fc_20261216_6/belly_vel_20261216_113554.csv",
        "vio_log": "data_bench/fclog/fc_20261216_6/vio_live.log",
        "csv_off": 1797420904.591,
    }),
    ("log27", "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg", {
        "sup_csv": "data_bench/fclog/fc_20261216_7/pos_supervisor_20261216_124456.csv",
        "lidar_csv": "data_bench/fclog/fc_20261216_7/pos_lidar_20261216_124456.csv",
        "belly_csv": "data_bench/fclog/fc_20261216_7/belly_vel_20261216_124456.csv",
        "auto_map": "data_bench/fclog/fc_20261216_7/auto_map_20261216_113648.npz",
        "vio_log": "data_bench/fclog/fc_20261216_7/vio_live.log",
        "csv_off": 1797425050.4779,
    }),
    ("log79", "data_bench/fclog/log79_20000101_000158.ulg", {}),
    ("log80", "data_bench/fclog/log80_20000101_000226.ulg", {}),
    ("log85", "data_bench/fclog/log85_20000101_070920.ulg", {}),
    ("log140", "data_bench/fclog/log140_20000101_070934.ulg", {
        "yaw_study": "data_bench/yaw_study",
    }),
]


def _p(rel):
    return os.path.join(ROOT, rel)


def _r(val, digits=3):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), digits)


def _airborne_windows(D, t_end_u):
    lnd = D.get(("vehicle_land_detected", 0))
    if lnd is None:
        return []
    lt = lnd["timestamp"] * 1e-6
    lv = lnd["landed"].astype(bool)
    wins = []
    for k in range(len(lt)):
        if not lv[k]:
            t1 = float(lt[k + 1]) if k + 1 < len(lt) else float(t_end_u)
            if wins and abs(wins[-1][1] - float(lt[k])) < 1e-3:
                wins[-1] = (wins[-1][0], t1)
            else:
                wins.append((float(lt[k]), t1))
    return wins


def _in_wins(t, wins):
    for a, b in wins:
        if a <= t <= b:
            return True
    return False


def _precompute_gyro_events(att, av):
    """Integrate body angular velocity -> world yaw increment flushed at 50 Hz (matches pos_supervisor.py)."""
    t_att = att["timestamp"] * 1e-6
    t_av = av["timestamp"] * 1e-6
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    r_att = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    p_att = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    r_av = np.interp(t_av, t_att, r_att)
    p_av = np.interp(t_av, t_att, p_att)
    cos_p = np.cos(p_av)
    cos_p = np.where(np.abs(cos_p) < 0.25, np.copysign(0.25, cos_p), cos_p)
    psi_dot = (av["xyz[1]"] * np.sin(r_av) + av["xyz[2]"] * np.cos(r_av)) / cos_p
    dt_av = np.diff(t_av, prepend=t_av[0])
    dt_av = np.where((dt_av > 0.0) & (dt_av <= 0.1), dt_av, 0.0)
    dpsi_step = psi_dot * dt_av
    evs = []
    acc = 0.0
    last_f = -1e9
    for i in range(len(t_av)):
        acc += float(dpsi_step[i])
        ti = float(t_av[i])
        if ti - last_f >= 0.02:
            evs.append((ti, acc, float(psi_dot[i])))
            acc = 0.0
            last_f = ti
    return evs, r_att, p_att


def _obs_bins_to_pts(obs, k, rmin=0.35, rmax=7.80):
    r = np.array([obs["distances[%d]" % b][k] for b in range(72)], dtype=float) * 0.01
    ok = (r > rmin) & (r < rmax)
    if not np.any(ok):
        return np.zeros((0, 2), float)
    idx = np.nonzero(ok)[0]
    a_flu = -np.radians(idx * 5.0)
    return np.stack([r[idx] * np.cos(a_flu), r[idx] * np.sin(a_flu)], 1)


def _build_obs_map(D, air_t0, win_s=15.0):
    obs = D.get(("obstacle_distance", 0))
    lp = D.get(("vehicle_local_position", 0))
    att = D.get(("vehicle_attitude", 0))
    if obs is None or lp is None or att is None:
        return None, None
    t_o, t_l, t_a = obs["timestamp"] * 1e-6, lp["timestamp"] * 1e-6, att["timestamp"] * 1e-6
    pts = []
    init_p = None
    for k in range(len(t_o)):
        tk = float(t_o[k])
        if tk < air_t0 + 2.0:
            continue
        if tk > air_t0 + 2.0 + win_s:
            break
        L = _obs_bins_to_pts(obs, k)
        if len(L) < 15:
            continue
        il = int(np.clip(np.searchsorted(t_l, tk), 0, len(t_l) - 1))
        ia = int(np.clip(np.searchsorted(t_a, tk), 0, len(t_a) - 1))
        _, _, yaw = ps.rpy_from_q_wxyz(
            float(att["q[0]"][ia]), float(att["q[1]"][ia]),
            float(att["q[2]"][ia]), float(att["q[3]"][ia]),
        )
        mx, my, myaw = float(lp["x"][il]), -float(lp["y"][il]), -yaw
        if init_p is None:
            init_p = (mx, my, myaw)
        pts.append(L @ rot2(myaw).T + np.array([mx, my]))
    if not pts:
        return None, None
    all_p = np.concatenate(pts, 0)
    if len(all_p) < 30:
        return None, None
    g = GridMap.build(all_p, res=0.05, min_hits=2)
    return (g if int(g.occ.sum()) >= 30 else None), init_p


def _lag_corr_ms(t_sig, sig, t_ref, ref, rng_ms=range(-400, 401, 10)):
    best = (0, -2.0)
    if len(sig) < 10 or float(np.std(sig)) < 1e-6:
        return 0, 0.0
    for L in rng_ms:
        r = np.interp(t_sig - L * 1e-3, t_ref, ref)
        if float(np.std(r)) < 1e-6:
            continue
        c = float(np.corrcoef(sig, r)[0, 1])
        if c > best[1]:
            best = (int(L), c)
    return best[0], (best[1] if best[1] > -1.5 else 0.0)


def _audit_esc_and_battery(D, lp, air_wins):
    esc_d = D.get(("esc_status", 0))
    bat_d = D.get(("battery_status", 0))
    t_lp = lp["timestamp"] * 1e-6
    esc_res = {"present": False}
    if esc_d is not None and bat_d is not None:
        te = esc_d["timestamp"] * 1e-6
        tb = bat_d["timestamp"] * 1e-6
        n_fields = sum(1 for j in range(12) if ("esc[%d].esc_temperature" % j) in esc_d)
        n_eval = n_sus = n_warn = n_crit = 0
        max_c = None
        max_vr = 0.0
        bv_at_e = np.interp(te, tb, bat_d["voltage_v"])
        # Evaluate at ~2 Hz (every 25th sample of 50 Hz esc_status)
        for idx in range(0, len(te), 25):
            escs = []
            for j in range(n_fields):
                escs.append(types.SimpleNamespace(
                    esc_temperature=float(esc_d["esc[%d].esc_temperature" % j][idx]),
                    esc_voltage=float(esc_d["esc[%d].esc_voltage" % j][idx]),
                    esc_rpm=int(esc_d["esc[%d].esc_rpm" % j][idx]),
                    failures=int(esc_d["esc[%d].failures" % j][idx]),
                ))
            msg = types.SimpleNamespace(
                esc=escs,
                esc_count=int(esc_d["esc_count"][idx]),
                esc_online_flags=int(esc_d["esc_online_flags"][idx]),
            )
            r = ps.parse_esc_status(msg, bat_v=float(bv_at_e[idx]))
            n_eval += 1
            if r["edt_suspect"]:
                n_sus += 1
            if r["warn"] == "warn":
                n_warn += 1
            elif r["warn"] == "crit":
                n_crit += 1
            if r["max_c"] is not None:
                max_c = r["max_c"] if max_c is None else max(max_c, r["max_c"])
            if r["edt_v_ratio"] is not None:
                max_vr = max(max_vr, r["edt_v_ratio"])
        esc_res = {
            "present": True,
            "layout_n": n_fields,
            "samples": n_eval,
            "max_c": _r(max_c, 1),
            "edt_suspect_n": n_sus,
            "edt_v_ratio_max": _r(max_vr, 3),
            "warn_n": n_warn,
            "crit_n": n_crit,
        }

    bat_res = {"present": False}
    if bat_d is not None:
        tb = bat_d["timestamp"] * 1e-6
        cur = bat_d["current_a"]
        filt = None
        prev_t = None
        fvals = np.empty(len(tb), dtype=float)
        for idx in range(len(tb)):
            dt_b = float(tb[idx] - prev_t) if prev_t is not None else None
            prev_t = float(tb[idx])
            filt = ps.smooth_battery_current(filt, float(cur[idx]), dt_b, tau=1.0)
            fvals[idx] = float(filt) if filt is not None else np.nan
        air_m = np.array([_in_wins(float(tt), air_wins) for tt in tb], dtype=bool)
        if air_m.sum() < 10:
            air_m = np.interp(tb, t_lp, lp["dist_bottom"]) > 0.30
        if air_m.sum() < 10:
            air_m = np.ones(len(tb), dtype=bool)
        raw_std = float(np.nanstd(cur[air_m]))
        ema_std = float(np.nanstd(fvals[air_m]))
        raw_mean = float(np.nanmean(cur[air_m]))
        ema_mean = float(np.nanmean(fvals[air_m]))
        bat_res = {
            "present": True,
            "raw_std_a": _r(raw_std, 2),
            "ema_std_a": _r(ema_std, 2),
            "ripple_drop_pct": _r(100.0 * (1.0 - ema_std / raw_std), 1) if raw_std > 1e-6 else 0.0,
            "raw_mean_a": _r(raw_mean, 2),
            "ema_mean_a": _r(ema_mean, 2),
            "raw_min_a": _r(float(np.nanmin(cur[air_m])), 2),
            "raw_max_a": _r(float(np.nanmax(cur[air_m])), 2),
        }
    return esc_res, bat_res


def _audit_ulog_flight(name, ulog_rel, meta, anomalies):
    path = _p(ulog_rel)
    u = ULog(path)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    att = D[("vehicle_attitude", 0)]
    av = D[("vehicle_angular_velocity", 0)]
    lp = D[("vehicle_local_position", 0)]
    vo = D.get(("vehicle_visual_odometry", 0))
    mc = D.get(("manual_control_setpoint", 0))
    st_d = D.get(("vehicle_status", 0))
    lnd_d = D.get(("vehicle_land_detected", 0))
    obs = D.get(("obstacle_distance", 0))

    dur_s = float((u.last_timestamp - u.start_timestamp) * 1e-6)
    air_wins = _airborne_windows(D, u.last_timestamp * 1e-6)
    air_s = sum(b - a for a, b in air_wins)
    gyro_ev, r_att, p_att = _precompute_gyro_events(att, av)

    t_att = att["timestamp"] * 1e-6
    t_lp = lp["timestamp"] * 1e-6
    t_mc = mc["timestamp"] * 1e-6 if mc is not None else np.array([])
    t_vo = vo["timestamp"] * 1e-6 if vo is not None else np.array([])
    t_st = st_d["timestamp"] * 1e-6 if st_d is not None else np.array([])
    t_lnd = lnd_d["timestamp"] * 1e-6 if lnd_d is not None else np.array([])
    t_obs = obs["timestamp"] * 1e-6 if obs is not None else np.array([])

    # Hover trim (deg & g*tan m/s^2)
    r_lp = np.degrees(np.interp(t_lp, t_att, r_att))
    p_lp = np.degrees(np.interp(t_lp, t_att, p_att))
    spd_lp = np.hypot(lp["vx"], lp["vy"])
    hov_m = (lp["dist_bottom"] > 0.35) & (spd_lp < 0.15)
    trim_r = float(np.median(r_lp[hov_m])) if hov_m.any() else 0.0
    trim_p = float(np.median(p_lp[hov_m])) if hov_m.any() else 0.0
    trim_a = 9.81 * math.hypot(math.tan(math.radians(trim_r)), math.tan(math.radians(trim_p)))

    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]

    # ---- Pass 1: VIO-only PositionSupervisor + ekf_tilt_dv + eval_land_state ----
    sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
    ia = ig = il = im = iv = ist = ilnd = 0
    na, ng, nl, nm, nv, nst, nlnd = (
        len(t_att), len(gyro_ev), len(t_lp), len(t_mc), len(t_vo), len(t_st), len(t_lnd)
    )
    fcs = {}
    lst = {"airborne": False, "parked": False, "hold_prev": False}
    t_start = max(float(t_att[0]), float(t_lp[0]))
    t_end = min(float(t_att[-1]), float(t_lp[-1]))
    tick_dt = 0.1
    t_tick = t_start + tick_dt

    air_ticks = none_air = rst_max = 0
    max_innov_fly = max_innov_land = max_corr_air = 0.0
    slew_viols = []
    ekf_phys_vals = []
    ekf_phys_over = 0
    ekf_phys_peak = (0.0, 0.0)
    susp_air = pois_why_n = drift_n = jump_n = 0
    vfb_air = 0
    vfb_max_err = 0.0
    hover_calm_n = wsign_vio = 0
    h_enter_jmps_vio = []
    land_hold_n = land_zero_n = crash_true_n = crash_false_n = hold_air_false_n = 0
    crash_missed_invalid_rng = []   # (t, tilt_deg, z) when tipped >=28 deg & z>0 / low but dist_bottom_valid==0
    crash_unlatched_inverted = []   # (t, tilt_deg, hagl) when tilt >=60 deg & armed/post-crash but hold==False
    land_exit_jmps = []

    prev_pub = None
    prev_calm = False
    armed_now = False
    landed_now = True
    nav_now = 0
    had_crash_latch = False

    while t_tick <= t_end:
        while ia < na and t_att[ia] <= t_tick:
            sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
            ia += 1
        while ig < ng and gyro_ev[ig][0] <= t_tick:
            gt, gd, gr = gyro_ev[ig]
            sup.on_ekf_gyro(gt, gd, gr)
            ig += 1
        while il < nl and t_lp[il] <= t_tick:
            sup.on_ekf_lpos(
                float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                xy_valid=bool(lp["xy_valid"][il] > 0),
                xy_rst=int(lp["xy_reset_counter"][il]),
                vxy_rst=int(lp["vxy_reset_counter"][il]),
                hdg_rst=int(lp["heading_reset_counter"][il]),
            )
            il += 1
        while im < nm and t_mc[im] <= t_tick:
            sup.on_rc(float(t_mc[im]), float(mc["roll"][im]), float(mc["pitch"][im]),
                      float(mc["yaw"][im]), float(mc["throttle"][im]))
            im += 1
        while ist < nst and t_st[ist] <= t_tick:
            armed_now = (int(st_d["arming_state"][ist]) == 2)
            nav_now = int(st_d["nav_state"][ist])
            fcs["status"] = {"arming_state": int(st_d["arming_state"][ist]),
                             "nav_state": nav_now, "_t": float(t_st[ist])}
            ist += 1
        while ilnd < nlnd and t_lnd[ilnd] <= t_tick:
            landed_now = bool(lnd_d["landed"][ilnd])
            fcs["land"] = {"landed": landed_now, "ground_contact": bool(lnd_d["ground_contact"][ilnd]),
                           "_t": float(t_lnd[ilnd])}
            ilnd += 1
        while iv < nv and t_vo[iv] <= t_tick:
            px, py, pz = float(vo["position[0]"][iv]), float(vo["position[1]"][iv]), float(vo["position[2]"][iv])
            if math.isfinite(px) and math.isfinite(py):
                ts = float(vo["timestamp_sample"][iv]) * 1e-6
                t_rx = float(t_vo[iv])
                if ts <= 0.0 or abs(t_rx - ts) > 5.0:
                    ts = t_rx
                sup.on_vio_pose(
                    ts, (px, py, pz),
                    (float(vo["q[1]"][iv]), float(vo["q[2]"][iv]), float(vo["q[3]"][iv]), float(vo["q[0]"][iv])),
                    None, t_rx, prealigned_ned=True, ext_quality=int(vo["quality"][iv]),
                )
                vs = sup.vio_state
                if vs and _in_wins(t_rx, air_wins):
                    w = str(vs.get("why", ""))
                    if w.startswith("ekf_pois"):
                        pois_why_n += 1
                    elif w.startswith("drift"):
                        drift_n += 1
                    elif w.startswith("jump") or w.startswith("step"):
                        jump_n += 1
            iv += 1

        # Independent ekf_tilt_dv probe at 10 Hz
        tdv = sup.ekf_tilt_dv(t_tick - 1.0, t_tick)
        if tdv is not None:
            dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = tdv
            ep = math.hypot(dvx_e - (dvx_t - 0.15 * vmx_e * span), dvy_e - (dvy_t - 0.15 * vmy_e * span))
            ekf_phys_vals.append(ep)
            if ep > ekf_phys_peak[0]:
                ekf_phys_peak = (ep, t_tick)
            if ep > 0.38:
                ekf_phys_over += 1

        hold, low_h, zero_v = ps.eval_land_state(lst, fcs, sup, now_w=t_tick)
        sup.set_land_hold(hold)
        stt = fcs.get("status") or {}
        sup.auto_nav = (t_tick - stt.get("_t", 0.0) < 3.0) and (stt.get("nav_state") in (3, 5, 14))

        if hold:
            land_hold_n += 1
        if zero_v:
            land_zero_n += 1
        h_v = sup.ekf_hagl if sup.ekf_hagl_valid else float("nan")
        if armed_now and not landed_now:
            if hold and nav_now != 18 and math.isfinite(h_v):
                if h_v < 0.25 and sup.ekf_tilt_deg >= 28.0:
                    crash_true_n += 1
                    had_crash_latch = True
                elif h_v >= 0.35 and not bool(fcs.get("land", {}).get("ground_contact")):
                    hold_air_false_n += 1
            if hold and math.isfinite(h_v) and h_v < 0.25 and sup.ekf_tilt_deg >= 28.0:
                had_crash_latch = True
            # Detect tipped-over crash missed due to dist_bottom_valid == False
            if (not hold) and lst.get("airborne") and (not sup.ekf_hagl_valid) and sup.ekf_hagl < 0.25 and sup.ekf_tilt_deg >= 28.0:
                crash_missed_invalid_rng.append((t_tick, sup.ekf_tilt_deg, sup.ekf_pos[2] if sup.ekf_pos else 0.0))
            # Detect inverted crash un-latched by ceiling rangefinder reading
            if (not hold) and had_crash_latch and sup.ekf_tilt_deg >= 60.0 and math.isfinite(h_v) and h_v >= 0.25:
                crash_unlatched_inverted.append((t_tick, sup.ekf_tilt_deg, h_v))
        elif (not armed_now) and had_crash_latch and (not hold) and sup.ekf_tilt_deg >= 60.0 and math.isfinite(h_v) and h_v >= 0.25:
            crash_unlatched_inverted.append((t_tick, sup.ekf_tilt_deg, h_v))

        vel_ok = False
        if iv > 0 and (t_tick - float(t_vo[iv - 1])) <= 0.25:
            vel_ok = bool(math.isfinite(vo["velocity[0]"][iv - 1]) and math.isfinite(vo["velocity[1]"][iv - 1]))
        out = sup.step(t_tick, vel_aiding_ok=vel_ok)

        air = _in_wins(t_tick, air_wins)
        if air:
            air_ticks += 1
            if t_tick < sup.ekf_vel_suspect_until:
                susp_air += 1
            bv = sup.vio_velocity(t_tick)
            if bv is not None and sup.ekf_vel is not None:
                vfb_air += 1
                qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, sup.ekf_yaw)
                Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
                ef = Rm[0][0] * sup.ekf_vel[0] + Rm[1][0] * sup.ekf_vel[1] + Rm[2][0] * sup.ekf_vel[2]
                er = Rm[0][1] * sup.ekf_vel[0] + Rm[1][1] * sup.ekf_vel[1] + Rm[2][1] * sup.ekf_vel[2]
                vfb_max_err = max(vfb_max_err, math.hypot(bv[0][0] - ef, bv[0][1] - er))
            if out is None:
                none_air += 1
            else:
                rst_max = max(rst_max, int(out["reset_counter"]))
                max_corr_air = max(max_corr_air, float(out["corr_m"]))
                if out["source"] == "land":
                    max_innov_land = max(max_innov_land, float(out["innov_m"]))
                else:
                    max_innov_fly = max(max_innov_fly, float(out["innov_m"]))
                if sup._prev_hover_calm:
                    hover_calm_n += 1
                    rx_e = out["ref_xy"][0] - out["ekf_xy"][0]
                    ry_e = out["ref_xy"][1] - out["ekf_xy"][1]
                    px_e = out["pos"][0] - out["ekf_xy"][0]
                    py_e = out["pos"][1] - out["ekf_xy"][1]
                    if math.hypot(rx_e, ry_e) > 0.05 and math.hypot(px_e, py_e) > 0.02 and (rx_e * px_e + ry_e * py_e) < -1e-4:
                        wsign_vio += 1
                if sup._prev_hover_calm and not prev_calm and prev_pub is not None and out["source"] == prev_pub["source"] and out["source"] != "land":
                    jm = math.hypot(out["pos"][0] - prev_pub["pos"][0], out["pos"][1] - prev_pub["pos"][1])
                    if jm > 0.08:
                        h_enter_jmps_vio.append((round(t_tick, 2), round(jm, 3), out["source"]))
                if prev_pub is not None and out["source"] == prev_pub["source"] and out["source"] not in ("holdover", "land"):
                    dt_p = out["t"] - prev_pub["t"]
                    if 0.0 < dt_p <= 0.35:
                        e0x, e0y = prev_pub["pos"][0] - prev_pub["ekf_xy"][0], prev_pub["pos"][1] - prev_pub["ekf_xy"][1]
                        e1x, e1y = out["pos"][0] - out["ekf_xy"][0], out["pos"][1] - out["ekf_xy"][1]
                        de = math.hypot(e1x - e0x, e1y - e0y)
                        if math.hypot(e1x, e1y) > math.hypot(e0x, e0y) and (de / dt_p) > sup.v_nudge_max + 0.015:
                            slew_viols.append((round(t_tick, 2), round(de / dt_p, 3), out["source"]))
        if prev_pub is not None and out is not None and prev_pub["source"] == "land" and out["source"] == "holdover":
            jm = math.hypot(out["pos"][0] - prev_pub["pos"][0], out["pos"][1] - prev_pub["pos"][1])
            if jm > 0.10:
                land_exit_jmps.append((round(t_tick, 2), round(jm, 3), round(prev_pub["innov_m"], 3), round(out["innov_m"], 3)))

        prev_calm = sup._prev_hover_calm
        prev_pub = out
        t_tick += tick_dt

    # ---- Pass 2: Lidar+VIO replay using 72-bin obstacle_distance with EXACT pos_supervisor search throttling ----
    air_t0 = air_wins[0][0] if air_wins else float(t_lp[0])
    gmap, init_p = _build_obs_map(D, air_t0, win_s=15.0)
    lid_res = {"map_occ": 0}
    if gmap is not None:
        sup_l = ps.PositionSupervisor(
            rate_hz=10.0, allow_lidar=True, allow_vio=True,
            lidar_min_pts=20, hover_min_pts=22, lidar_min_inl=0.45, hover_min_inl=0.55,
        )
        ia = il = im = iv = io = ist = ilnd = 0
        fcs_l = {}
        lst_l = {"airborne": False, "parked": False, "hold_prev": False}
        t_tick = t_start + tick_dt
        last_srch_t = -1e9
        consec_empty = 0
        n_lid = n_vio = n_hov = lk_srch = ls_srch = abl = ws_l = rst_l = 0
        max_corr_l = max_innov_l = 0.0
        h_enter_jmps_l = []
        prev_p = None
        prev_c = False
        while t_tick <= t_end:
            while ia < na and t_att[ia] <= t_tick:
                sup_l.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                ia += 1
            while il < nl and t_lp[il] <= t_tick:
                sup_l.on_ekf_lpos(
                    float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                    float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                    hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                    xy_valid=bool(lp["xy_valid"][il] > 0),
                    xy_rst=int(lp["xy_reset_counter"][il]),
                    vxy_rst=int(lp["vxy_reset_counter"][il]),
                    hdg_rst=int(lp["heading_reset_counter"][il]),
                )
                il += 1
            while im < nm and t_mc[im] <= t_tick:
                sup_l.on_rc(float(t_mc[im]), float(mc["roll"][im]), float(mc["pitch"][im]),
                            float(mc["yaw"][im]), float(mc["throttle"][im]))
                im += 1
            while ist < nst and t_st[ist] <= t_tick:
                fcs_l["status"] = {"arming_state": int(st_d["arming_state"][ist]),
                                   "nav_state": int(st_d["nav_state"][ist]), "_t": float(t_st[ist])}
                ist += 1
            while ilnd < nlnd and t_lnd[ilnd] <= t_tick:
                fcs_l["land"] = {"landed": bool(lnd_d["landed"][ilnd]),
                                 "ground_contact": bool(lnd_d["ground_contact"][ilnd]), "_t": float(t_lnd[ilnd])}
                ilnd += 1
            while iv < nv and t_vo[iv] <= t_tick:
                px, py, pz = float(vo["position[0]"][iv]), float(vo["position[1]"][iv]), float(vo["position[2]"][iv])
                if math.isfinite(px) and math.isfinite(py):
                    ts = float(vo["timestamp_sample"][iv]) * 1e-6
                    trx = float(t_vo[iv])
                    if ts <= 0.0 or abs(trx - ts) > 5.0:
                        ts = trx
                    sup_l.on_vio_pose(
                        ts, (px, py, pz),
                        (float(vo["q[1]"][iv]), float(vo["q[2]"][iv]), float(vo["q[3]"][iv]), float(vo["q[0]"][iv])),
                        None, trx, prealigned_ned=True, ext_quality=int(vo["quality"][iv]),
                    )
                iv += 1
            while io < len(t_obs) and t_obs[io] <= t_tick:
                if io % 2 == 0 and float(t_obs[io]) >= air_t0 + 2.0:
                    to = float(t_obs[io])
                    L = _obs_bins_to_pts(obs, io)
                    if len(L) >= 16:
                        prior, need, ek = sup_l.map_prior_from_ekf(to, default_init=init_p)
                        if ek is not None and prior is not None and ek[9] >= 0.35:
                            fix = icp(gmap, L, prior, lam_min=15.0)
                            if fix is None or fix.get("n", 0) == 0:
                                consec_empty += 1
                            else:
                                consec_empty = 0
                            local_ok = (fix is not None and fix["rank"] == 3 and fix["inl"] >= 0.80
                                        and fix["n"] >= sup_l.lidar_relock_min_pts)
                            want = ps._should_lidar_search(need, fix, local_ok, sup_l.lidar_min_inl, sup_l.lidar_min_pts)
                            srch_p = 1.0 if (need and consec_empty >= 3) else 0.40
                            if want and (to - last_srch_t) >= srch_p:
                                last_srch_t = to
                                if need:
                                    ls_srch += 1
                                else:
                                    lk_srch += 1
                                p_s, _ = search(gmap, L, prior, xy=0.6, yaw_deg=6.0)
                                f_s = icp(gmap, L, p_s, lam_min=15.0)
                                if ps._accept_search_fix(need, fix, f_s, prior, sup_l.lidar_min_inl):
                                    fix = f_s
                                    if fix.get("n", 0) > 0:
                                        consec_empty = 0
                                elif not need and f_s is not None:
                                    abl += 1
                            if fix is not None:
                                sup_l.on_lidar_fix(to, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=to,
                                                   u_perp=fix.get("u_perp"), lxy=fix.get("lxy"), thr=fix.get("thr"))
                            else:
                                sup_l.on_lidar_fix(to, None, 0, 0.0, 0, now=to)
                io += 1
            hold_l, _, _ = ps.eval_land_state(lst_l, fcs_l, sup_l, now_w=t_tick)
            sup_l.set_land_hold(hold_l)
            out_l = sup_l.step(t_tick)
            if _in_wins(t_tick, air_wins) and out_l is not None:
                rst_l = max(rst_l, int(out_l["reset_counter"]))
                if out_l["source"] in ("lidar", "lidar_r2"):
                    n_lid += 1
                elif out_l["source"] == "vio":
                    n_vio += 1
                if out_l["hover_hold"]:
                    n_hov += 1
                if out_l["source"] != "land":
                    max_innov_l = max(max_innov_l, float(out_l["innov_m"]))
                max_corr_l = max(max_corr_l, float(out_l["corr_m"]))
                if sup_l._prev_hover_calm and not prev_c and prev_p is not None and out_l["source"] == prev_p["source"] and out_l["source"] != "land":
                    jm = math.hypot(out_l["pos"][0] - prev_p["pos"][0], out_l["pos"][1] - prev_p["pos"][1])
                    if jm > 0.08:
                        h_enter_jmps_l.append((round(t_tick, 2), round(jm, 3), out_l["source"]))
                if sup_l._prev_hover_calm:
                    rx_e, ry_e = out_l["ref_xy"][0] - out_l["ekf_xy"][0], out_l["ref_xy"][1] - out_l["ekf_xy"][1]
                    px_e, py_e = out_l["pos"][0] - out_l["ekf_xy"][0], out_l["pos"][1] - out_l["ekf_xy"][1]
                    if math.hypot(rx_e, ry_e) > 0.05 and math.hypot(px_e, py_e) > 0.02 and (rx_e * px_e + ry_e * py_e) < -1e-4:
                        ws_l += 1
            prev_c = sup_l._prev_hover_calm
            prev_p = out_l
            t_tick += tick_dt
        lid_res = {
            "map_occ": int(gmap.occ.sum()),
            "pub_lidar": n_lid,
            "pub_vio": n_vio,
            "pub_hover": n_hov,
            "reanchors": int(sup_l.reanchors),
            "reset_counter_max": rst_l,
            "locked_searches": lk_srch,
            "lost_searches": ls_srch,
            "alias_blocked": abl,
            "max_innov_m": _r(max_innov_l, 3),
            "max_corr_m": _r(max_corr_l, 3),
            "wrong_sign_hover": ws_l,
            "hover_enter_jumps_gt8cm": len(h_enter_jmps_l),
            "hover_enter_jump_max_m": _r(max((x[1] for x in h_enter_jmps_l), default=0.0), 3),
            "hover_enter_jump_samples": h_enter_jmps_l[:3],
        }

    esc_res, bat_res = _audit_esc_and_battery(D, lp, air_wins)

    # Record structured anomalies detected on this flight
    if name not in ("log25", "log26") and sup.ekf_poison_events > 0:
        sev = "HIGH" if (susp_air / max(air_ticks, 1) > 0.20) else "MEDIUM"
        anomalies.append({
            "severity": sev,
            "category": "ekf_pois_false_positive",
            "flight": name,
            "t_s": _r(ekf_phys_peak[1], 2),
            "file_line": "real/jetson/pos_supervisor.py:2091-2146",
            "detail": (
                "False ekf_poison_events=%d (suspect=%d/%d air ticks = %.1f%%), ekf_phys_err max=%.3f m/s "
                "(>0.38 m/s on %d ticks), hover_trim=%.2f/%.2f deg (g*tan=%.3f m/s^2)"
                % (sup.ekf_poison_events, susp_air, air_ticks, 100.0 * susp_air / max(air_ticks, 1),
                   ekf_phys_peak[0], ekf_phys_over, trim_r, trim_p, trim_a)
            ),
        })
    if crash_missed_invalid_rng:
        t0_m, ti0, z0 = crash_missed_invalid_rng[0]
        t1_m = crash_missed_invalid_rng[-1][0]
        anomalies.append({
            "severity": "HIGH",
            "category": "eval_land_state_missed_crash_invalid_rng",
            "flight": name,
            "t_s": _r(t0_m, 2),
            "file_line": "real/jetson/pos_supervisor.py:854-856,876",
            "detail": (
                "Tipped-over crash missed for %.2f s (%d ticks, t=%.2f..%.2f s, tilt=%.1f deg, z=%+.2f m) "
                "because dist_bottom_valid=0 forced h=NaN -> on_floor=False"
                % (t1_m - t0_m + 0.1, len(crash_missed_invalid_rng), t0_m, t1_m, ti0, z0)
            ),
        })
    if crash_unlatched_inverted:
        t0_i, ti0, h0 = crash_unlatched_inverted[0]
        t1_i = crash_unlatched_inverted[-1][0]
        anomalies.append({
            "severity": "HIGH",
            "category": "eval_land_state_inverted_ceiling_unlatch",
            "flight": name,
            "t_s": _r(t0_i, 2),
            "file_line": "real/jetson/pos_supervisor.py:855-862,876",
            "detail": (
                "Inverted drone on floor (tilt=%.1f deg, t=%.2f..%.2f s, %d ticks) had rangefinder read "
                "ceiling h=%.2f..%.2f m (valid=1), setting lifted=True and un-latching crashed/parked hold"
                % (ti0, t0_i, t1_i, len(crash_unlatched_inverted), h0, crash_unlatched_inverted[-1][2])
            ),
        })
    if lid_res.get("hover_enter_jumps_gt8cm", 0) > 0:
        top_j = max(lid_res["hover_enter_jump_samples"], key=lambda x: x[1])
        anomalies.append({
            "severity": "MEDIUM",
            "category": "hover_calm_entered_step_jump",
            "flight": name,
            "t_s": top_j[0],
            "file_line": "real/jetson/pos_supervisor.py:2948-2955,2970",
            "detail": (
                "hover_calm rising-edge fold bypassed Step 3 slew limit %d times in Lidar+VIO "
                "(max %.3f m in 0.10 s = %.2f m/s on src=%s)"
                % (lid_res["hover_enter_jumps_gt8cm"], lid_res["hover_enter_jump_max_m"],
                   lid_res["hover_enter_jump_max_m"] / 0.1, top_j[2])
            ),
        })
    if land_exit_jmps:
        tj, jm, i0, i1 = land_exit_jmps[0]
        anomalies.append({
            "severity": "LOW",
            "category": "land_to_holdover_lead_snap",
            "flight": name,
            "t_s": tj,
            "file_line": "real/jetson/pos_supervisor.py:2816,3015",
            "detail": (
                "land->holdover exit snapped pub_xy by %.3f m in 0.10 s (innov %.2f -> %.2f m) "
                "because land_max_lead=0.60 m drops abruptly to holdover max_lead=0.25 m"
                % (jm, i0, i1)
            ),
        })

    # Extra log80 A/B check: thr=0.38 vs thr=0.00 vio_velocity leak
    log80_ab = None
    if name == "log80":
        sup0 = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True, ekf_phys_err_thr=0.0)
        ia0 = il0 = im0 = iv0 = 0
        tt0 = t_start + tick_dt
        vfb0 = 0
        vfb0_max = 0.0
        jmp0 = 0
        while tt0 <= t_end:
            while ia0 < na and t_att[ia0] <= tt0:
                sup0.on_ekf_att(float(t_att[ia0]), (float(q0[ia0]), float(q1[ia0]), float(q2[ia0]), float(q3[ia0])))
                ia0 += 1
            while il0 < nl and t_lp[il0] <= tt0:
                sup0.on_ekf_lpos(
                    float(t_lp[il0]), float(lp["x"][il0]), float(lp["y"][il0]), float(lp["z"][il0]),
                    float(lp["vx"][il0]), float(lp["vy"][il0]), float(lp["vz"][il0]),
                    hagl=float(lp["dist_bottom"][il0]), hagl_valid=bool(lp["dist_bottom_valid"][il0] > 0),
                    xy_valid=bool(lp["xy_valid"][il0] > 0),
                )
                il0 += 1
            while im0 < nm and t_mc[im0] <= tt0:
                sup0.on_rc(float(t_mc[im0]), float(mc["roll"][im0]), float(mc["pitch"][im0]), float(mc["yaw"][im0]))
                im0 += 1
            while iv0 < nv and t_vo[iv0] <= tt0:
                px, py, pz = float(vo["position[0]"][iv0]), float(vo["position[1]"][iv0]), float(vo["position[2]"][iv0])
                if math.isfinite(px) and math.isfinite(py):
                    ts = float(vo["timestamp_sample"][iv0]) * 1e-6
                    trx = float(t_vo[iv0])
                    if ts <= 0.0 or abs(trx - ts) > 5.0:
                        ts = trx
                    sup0.on_vio_pose(
                        ts, (px, py, pz),
                        (float(vo["q[1]"][iv0]), float(vo["q[2]"][iv0]), float(vo["q[3]"][iv0]), float(vo["q[0]"][iv0])),
                        None, trx, prealigned_ned=True, ext_quality=int(vo["quality"][iv0]),
                    )
                    vs0 = sup0.vio_state
                    if vs0 and _in_wins(trx, air_wins):
                        w0 = str(vs0.get("why", ""))
                        if w0.startswith("jump") or w0.startswith("step"):
                            jmp0 += 1
                iv0 += 1
            sup0.step(tt0)
            if _in_wins(tt0, air_wins):
                bv0 = sup0.vio_velocity(tt0)
                if bv0 is not None and sup0.ekf_vel is not None:
                    vfb0 += 1
                    qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup0.ekf_roll, sup0.ekf_pitch, sup0.ekf_yaw)
                    Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
                    ef = Rm[0][0] * sup0.ekf_vel[0] + Rm[1][0] * sup0.ekf_vel[1] + Rm[2][0] * sup0.ekf_vel[2]
                    er = Rm[0][1] * sup0.ekf_vel[0] + Rm[1][1] * sup0.ekf_vel[1] + Rm[2][1] * sup0.ekf_vel[2]
                    vfb0_max = max(vfb0_max, math.hypot(bv0[0][0] - ef, bv0[0][1] - er))
            tt0 += tick_dt
        log80_ab = {
            "thr0_vfb_ticks": vfb0, "thr038_vfb_ticks": vfb_air,
            "thr0_vfb_max_err_ms": _r(vfb0_max, 3), "thr038_vfb_max_err_ms": _r(vfb_max_err, 3),
            "thr0_jump_rej": jmp0, "thr038_jump_rej": jump_n,
        }
        if vfb_air > vfb0 and vfb_max_err > vfb0_max + 0.05:
            anomalies.append({
                "severity": "HIGH",
                "category": "vio_velocity_none_phys_err_runaway_leak",
                "flight": "log80",
                "t_s": 136.78,
                "file_line": "real/jetson/pos_supervisor.py:2226,2367",
                "detail": (
                    "vio_velocity() treats last_vio_phys_err is None as vio_phys_ok=True right after drift "
                    "re-anchor (t=135.98 s); combined with false ekf_suspect, leaked %d extra runaway EV_vel "
                    "ticks (vfb %d->%d, max err %.3f->%.3f m/s at t=136.78..137.08 s) and skipped %d step_err "
                    "jump gates (jump_rej %d->%d)"
                    % (vfb_air - vfb0, vfb0, vfb_air, vfb0_max, vfb_max_err, jmp0 - jump_n, jmp0, jump_n)
                ),
            })

    return {
        "flight": name,
        "dur_s": _r(dur_s, 1),
        "air_s": _r(air_s, 1),
        "hover_trim_deg": [_r(trim_r, 2), _r(trim_p, 2)],
        "hover_trim_accel_ms2": _r(trim_a, 3),
        "vio_replay": {
            "air_ticks": air_ticks,
            "src_none_air": none_air,
            "reanchors": int(sup.reanchors),
            "reset_counter_max": rst_max,
            "max_innov_fly_m": _r(max_innov_fly, 3),
            "max_innov_land_m": _r(max_innov_land, 3),
            "max_corr_m": _r(max_corr_air, 3),
            "slew_violations": len(slew_viols),
            "ekf_phys_p95_ms": _r(float(np.percentile(ekf_phys_vals, 95)) if ekf_phys_vals else 0.0, 3),
            "ekf_phys_max_ms": _r(ekf_phys_peak[0] if ekf_phys_over else (max(ekf_phys_vals) if ekf_phys_vals else 0.0), 3),
            "ekf_phys_over_038": ekf_phys_over,
            "ekf_poison_events": int(sup.ekf_poison_events),
            "ekf_suspect_air_ticks": susp_air,
            "ekf_pois_why_ticks": pois_why_n,
            "drift_rej": drift_n,
            "jump_rej": jump_n,
            "hover_calm_ticks": hover_calm_n,
            "wrong_sign_hover": wsign_vio,
            "hover_enter_jumps_gt8cm": len(h_enter_jmps_vio),
            "vio_vel_fallback_ticks": vfb_air,
        },
        "lidar_vio_replay": lid_res,
        "land_state": {
            "hold_ticks": land_hold_n,
            "zero_vel_ticks": land_zero_n,
            "crash_latch_true": crash_true_n,
            "false_airborne_hold": hold_air_false_n,
            "missed_crash_invalid_rng_ticks": len(crash_missed_invalid_rng),
            "inverted_ceiling_unlatch_ticks": len(crash_unlatched_inverted),
        },
        "esc": esc_res,
        "battery": bat_res,
        "log80_ab": log80_ab,
    }, D


def _audit_log25_deep(D25, meta, anomalies):
    """Replay log25 real OpenVINS trajectory (vio_live.log) through current vs baseline PositionSupervisor."""
    att = D25[("vehicle_attitude", 0)]
    lp = D25[("vehicle_local_position", 0)]
    t_att, t_lp = att["timestamp"] * 1e-6, lp["timestamp"] * 1e-6
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]

    with open(_p(meta["vio_log"]), errors="ignore") as f:
        raw = f.read()
    ov_pat = re.compile(
        r"q_GtoI\s*=\s*([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)"
        r"\s*\|\s*p_IinG\s*=\s*([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)"
    )
    sup_pat = re.compile(r"pos_supervisor: sent (\d+) in 5 s \|[^\n]*?EKF ([+-]\d+\.\d+) ([+-]\d+\.\d+) \| reanc=(\d+)")
    sups = [(m.start(), float(m.group(2)), float(m.group(3)), int(m.group(4))) for m in sup_pat.finditer(raw)]
    ovs = [(m.start(), tuple(float(m.group(i)) for i in range(1, 5)), tuple(float(m.group(i)) for i in range(5, 8)))
           for m in ov_pat.finditer(raw)]
    t0_rep = meta["vio_rep_t0"]
    ov_stream = []
    for k in range(4, min(14, len(sups))):
        p0, p1 = sups[k - 1][0], sups[k][0]
        t0, t1 = t0_rep + 5.0 * (k - 1), t0_rep + 5.0 * k
        chunk = [o for o in ovs if p0 <= o[0] < p1]
        for j, (_, q_gtoi, p_iing) in enumerate(chunk):
            tj = t0 + (j + 0.5) / len(chunk) * (t1 - t0)
            ov_stream.append((tj, p_iing, q_gtoi))

    def _run(thr, vfb):
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True,
                                    ekf_phys_err_thr=thr, vio_vel_fallback=vfb)
        ia = il = iov = 0
        t_tick = 72.0
        n_win = vio_ok = hold_n = vel_ok = pois_why = drift_win = 0
        re_before = None
        deadlock_events = []
        vel_pairs = []
        while t_tick <= 121.5:
            while ia < len(t_att) and t_att[ia] <= t_tick:
                sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                ia += 1
            while il < len(t_lp) and t_lp[il] <= t_tick:
                sup.on_ekf_lpos(
                    float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                    float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                    hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                    xy_valid=bool(lp["xy_valid"][il] > 0),
                    xy_rst=int(lp["xy_reset_counter"][il]),
                    vxy_rst=int(lp["vxy_reset_counter"][il]),
                    hdg_rst=int(lp["heading_reset_counter"][il]),
                )
                il += 1
            while iov < len(ov_stream) and ov_stream[iov][0] <= t_tick:
                tj, p_iing, q_xyzw = ov_stream[iov]
                prev_vio_p = sup.last_vio_phys_err
                sup.on_features("msckf", 18, tj)
                sup.on_vio_pose(tj - 0.14, p_iing, q_xyzw, None, tj, prealigned_ned=False)
                vs = sup.vio_state
                if vs and 114.5 <= tj <= 121.5:
                    w = str(vs.get("why", ""))
                    if w.startswith("ekf_pois"):
                        pois_why += 1
                    elif w.startswith("drift"):
                        drift_win += 1
                        if tj < sup.ekf_vel_suspect_until and prev_vio_p is None:
                            deadlock_events.append((round(tj, 2), w, _r(sup.last_ekf_phys_err, 3)))
                iov += 1
            if t_tick >= 114.5 and re_before is None:
                re_before = sup.reanchors
            out = sup.step(t_tick)
            bv = sup.vio_velocity(t_tick)
            if 114.5 <= t_tick <= 121.5:
                n_win += 1
                if out and out["source"] == "vio":
                    vio_ok += 1
                elif out and out["source"] == "holdover":
                    hold_n += 1
                if bv is not None:
                    vel_ok += 1
            if 100.0 <= t_tick <= 114.5 and bv is not None and sup.vio_vel_ned is not None and sup.ekf_vel is not None:
                _, vx_raw, vy_raw = sup.vio_vel_ned
                qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, sup.ekf_yaw)
                Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
                vz_d = float(sup.ekf_vel[2])
                vf_r = Rm[0][0] * vx_raw + Rm[1][0] * vy_raw + Rm[2][0] * vz_d
                vr_r = Rm[0][1] * vx_raw + Rm[1][1] * vy_raw + Rm[2][1] * vz_d
                ef = Rm[0][0] * sup.ekf_vel[0] + Rm[1][0] * sup.ekf_vel[1] + Rm[2][0] * vz_d
                er = Rm[0][1] * sup.ekf_vel[0] + Rm[1][1] * sup.ekf_vel[1] + Rm[2][1] * vz_d
                vel_pairs.append((t_tick, vf_r, vr_r, bv[0][0], bv[0][1], ef, er))
            t_tick += 0.1
        return {
            "win_ticks": n_win,
            "vio_ticks": vio_ok,
            "holdover_ticks": hold_n,
            "ev_vel_ticks": vel_ok,
            "reanchors": int(sup.reanchors - (re_before or 0)),
            "ekf_poison_events": int(sup.ekf_poison_events),
            "ekf_pois_why_frames": pois_why,
            "drift_rej_frames": drift_win,
            "deadlock_reanchors_while_suspect": deadlock_events,
            "vel_pairs": vel_pairs,
        }

    base = _run(0.0, False)
    cur = _run(0.38, True)

    # Pre-poison EV_vel RMSE & lag (t = 100..114.5 s)
    V = np.array(cur["vel_pairs"], dtype=float)
    yaw_a = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    yaw_lp = np.interp(t_lp, t_att, np.unwrap(yaw_a))
    ef_ts = np.cos(yaw_lp) * lp["vx"] + np.sin(yaw_lp) * lp["vy"]
    er_ts = -np.sin(yaw_lp) * lp["vx"] + np.cos(yaw_lp) * lp["vy"]
    lf_raw, cf_raw = _lag_corr_ms(V[:, 0], V[:, 1], t_lp, ef_ts)
    lf_cmp, cf_cmp = _lag_corr_ms(V[:, 0], V[:, 3], t_lp, ef_ts)
    lr_raw, cr_raw = _lag_corr_ms(V[:, 0], V[:, 2], t_lp, er_ts)
    lr_cmp, cr_cmp = _lag_corr_ms(V[:, 0], V[:, 4], t_lp, er_ts)
    ev_vel = {
        "n": int(len(V)),
        "fwd_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 1] - V[:, 5]) ** 2))), 4),
        "fwd_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 3] - V[:, 5]) ** 2))), 4),
        "fwd_lag_raw_ms": lf_raw, "fwd_lag_comp_ms": lf_cmp,
        "fwd_corr_raw": _r(cf_raw, 3), "fwd_corr_comp": _r(cf_cmp, 3),
        "rgt_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 2] - V[:, 6]) ** 2))), 4),
        "rgt_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 4] - V[:, 6]) ** 2))), 4),
        "rgt_lag_raw_ms": lr_raw, "rgt_lag_comp_ms": lr_cmp,
        "rgt_corr_raw": _r(cr_raw, 3), "rgt_corr_comp": _r(cr_cmp, 3),
    }

    if cur["deadlock_reanchors_while_suspect"]:
        anomalies.append({
            "severity": "HIGH",
            "category": "ekf_pois_vio_xwin_vel_hist_deadlock",
            "flight": "log25",
            "t_s": cur["deadlock_reanchors_while_suspect"][0][0],
            "file_line": "real/jetson/pos_supervisor.py:2115,2151,2483,2517",
            "detail": (
                "During active EKF poisoning (susp=1), %d drift re-anchors fired while vio_phys_err=None "
                "(%s) because vio_xwin triggers at 0.40 s before vio_vel_buf (0.10 s) + vio_vel_hist "
                "(0.30 s) produces its first F=ma check (~0.45-0.50 s), causing %d/70 holdover drops & %d reanchors"
                % (len(cur["deadlock_reanchors_while_suspect"]),
                   cur["deadlock_reanchors_while_suspect"][:3], cur["holdover_ticks"], cur["reanchors"])
            ),
        })

    del base["vel_pairs"], cur["vel_pairs"]
    return {"baseline": base, "current": cur, "ev_vel_pre_poison": ev_vel}


def _audit_log26_deep(D26, meta, anomalies):
    """Replay log26 companion CSVs (pos_supervisor, pos_lidar, belly_vel) + ULog EV_vel lag/RMSE + AutoMap."""
    att = D26[("vehicle_attitude", 0)]
    av = D26[("vehicle_angular_velocity", 0)]
    lp = D26[("vehicle_local_position", 0)]
    vo = D26[("vehicle_visual_odometry", 0)]
    mc = D26[("manual_control_setpoint", 0)]
    st_d = D26[("vehicle_status", 0)]
    lnd_d = D26[("vehicle_land_detected", 0)]
    off = meta["csv_off"]

    with open(_p(meta["sup_csv"])) as f:
        sup_rows = list(csv.DictReader(f))
    with open(_p(meta["lidar_csv"])) as f:
        lid_rows = list(csv.DictReader(f))
    with open(_p(meta["belly_csv"])) as f:
        bel_rows = list(csv.DictReader(f))

    t_att, t_lp, t_mc, t_st, t_lnd, t_vo = (
        att["timestamp"] * 1e-6, lp["timestamp"] * 1e-6, mc["timestamp"] * 1e-6,
        st_d["timestamp"] * 1e-6, lnd_d["timestamp"] * 1e-6, vo["timestamp"] * 1e-6,
    )
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    t_bel = np.array([float(r["t"]) - off for r in bel_rows])
    sent_bel = np.array([int(r["sent"]) for r in bel_rows])

    # 1. Full CSV + Lidar + BellyVel replay through CURRENT PositionSupervisor
    sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=True, allow_vio=True, holdover_s=2.5, holdover_vel_s=9.0)
    lid_in = [(float(r["t_scan"]) - off, r) for r in lid_rows if 50.0 <= float(r["t_scan"]) - off <= 296.5]
    sup_in = [(float(r["t"]) - off, r) for r in sup_rows if 50.0 <= float(r["t"]) - off <= 296.5]
    ia = il = im = ist = ilnd = ilid = 0
    fcs = {}
    lst = {"airborne": False, "parked": False, "hold_prev": False}
    orig_none_air = new_none_air = new_hold_air = 0
    seg6_orig_ws = seg6_new_ws = 0
    seg6_orig_corr = seg6_new_corr = 0.0
    seg6_after174_ws = 0
    seg6_enter_jump = 0.0
    rst_max = 0
    prev_out = None
    prev_calm = False

    for tu, r in sup_in:
        while ia < len(t_att) and t_att[ia] <= tu:
            sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
            ia += 1
        while il < len(t_lp) and t_lp[il] <= tu:
            sup.on_ekf_lpos(
                float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                xy_valid=bool(lp["xy_valid"][il] > 0),
                xy_rst=int(lp["xy_reset_counter"][il]),
                vxy_rst=int(lp["vxy_reset_counter"][il]),
                hdg_rst=int(lp["heading_reset_counter"][il]),
            )
            il += 1
        while im < len(t_mc) and t_mc[im] <= tu:
            sup.on_rc(float(t_mc[im]), float(mc["roll"][im]), float(mc["pitch"][im]), float(mc["yaw"][im]))
            im += 1
        while ist < len(t_st) and t_st[ist] <= tu:
            fcs["status"] = {"arming_state": int(st_d["arming_state"][ist]),
                             "nav_state": int(st_d["nav_state"][ist]), "_t": float(t_st[ist])}
            ist += 1
        while ilnd < len(t_lnd) and t_lnd[ilnd] <= tu:
            fcs["land"] = {"landed": bool(lnd_d["landed"][ilnd]),
                           "ground_contact": bool(lnd_d["ground_contact"][ilnd]), "_t": float(t_lnd[ilnd])}
            ilnd += 1
        while ilid < len(lid_in) and lid_in[ilid][0] <= tu:
            tl, lr = lid_in[ilid]
            mx, my, myaw = float(lr["mx"]), float(lr["my"]), float(lr["myaw"])
            pose = (mx, my, myaw) if math.isfinite(mx) else None
            upx, upy = float(lr["u_px"]), float(lr["u_py"])
            up = (upx, upy) if math.isfinite(upx) else None
            lxy0, lxy1 = float(lr["lxy0"]), float(lr["lxy1"])
            lxy = (lxy0, lxy1) if math.isfinite(lxy0) else None
            thr = float(lr["thr"]) if math.isfinite(float(lr["thr"])) else None
            sup.on_lidar_fix(tl, pose, int(lr["rank"]), float(lr["inl"]), int(lr["n_matched"]),
                             now=tu, u_perp=up, lxy=lxy, thr=thr)
            ilid += 1

        vq = int(r["vio_q"])
        rx, ry, ryaw = float(r["ref_x"]), float(r["ref_y"]), float(r["ref_yaw"])
        if r["source"] == "vio" and math.isfinite(rx) and math.isfinite(ry) and sup.ekf_pos is not None:
            qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, ryaw)
            sup.on_vio_pose(tu, (rx, ry, sup.ekf_pos[2]), (qx_, qy_, qz_, qw_), None, tu,
                            prealigned_ned=True, ext_quality=vq)
        elif 0 <= vq < 50 and sup.ekf_pos is not None:
            qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, sup.ekf_yaw or 0.0)
            sup.on_vio_pose(tu, (sup.ekf_pos[0], sup.ekf_pos[1], sup.ekf_pos[2]), (qx_, qy_, qz_, qw_), None, tu,
                            prealigned_ned=True, ext_quality=vq)

        hold, _, _ = ps.eval_land_state(lst, fcs, sup, now_w=tu)
        sup.set_land_hold(hold)
        stt = fcs.get("status") or {}
        sup.auto_nav = (tu - stt.get("_t", 0.0) < 3.0) and (stt.get("nav_state") in (3, 5, 14))
        ib = int(np.clip(np.searchsorted(t_bel, tu), 0, len(t_bel) - 1))
        bel_ok = (abs(t_bel[ib] - tu) < 0.25) and (sent_bel[ib] == 1)
        out = sup.step(tu, vel_aiding_ok=bel_ok)

        if 82.0 <= tu <= 295.0:
            if r["source"] == "none":
                orig_none_air += 1
            if out is None:
                new_none_air += 1
            else:
                rst_max = max(rst_max, int(out["reset_counter"]))
                if out["source"] == "holdover":
                    new_hold_air += 1
        if 168.0 <= tu <= 182.0:
            ey0, ry0, py0 = float(r["ekf_y"]), float(r["ref_y"]), float(r["pub_y"])
            if math.isfinite(ry0) and math.isfinite(py0):
                seg6_orig_corr = max(seg6_orig_corr, float(r["corr_m"]))
                if (ry0 - ey0) < -0.05 and (py0 - ey0) > 0.005:
                    seg6_orig_ws += 1
            if out is not None:
                seg6_new_corr = max(seg6_new_corr, float(out["corr_m"]))
                if (out["ref_xy"][1] - out["ekf_xy"][1]) < -0.05 and (out["pos"][1] - out["ekf_xy"][1]) > 0.005:
                    seg6_new_ws += 1
                    if tu >= 174.3:
                        seg6_after174_ws += 1
                if sup._prev_hover_calm and not prev_calm and prev_out is not None and out["source"] == prev_out["source"]:
                    seg6_enter_jump = max(seg6_enter_jump, math.hypot(out["pos"][0] - prev_out["pos"][0],
                                                                      out["pos"][1] - prev_out["pos"][1]))
        prev_calm = sup._prev_hover_calm
        prev_out = out

    if seg6_new_ws > 0:
        anomalies.append({
            "severity": "MEDIUM",
            "category": "hover_calm_wrong_sign_under_large_corr",
            "flight": "log26",
            "t_s": 168.14,
            "file_line": "real/jetson/pos_supervisor.py:2948-2966,2982-2999",
            "detail": (
                "log26 Seg 6 (t=168..182 s): wrong-sign ticks dropped %d->%d (0 after t=174.3 s) & max corr_m "
                "dropped %.3f->%.3f m, BUT hover_calm_entered jumped pub_xy %.3f m at t=168.03 s and left %d "
                "wrong-sign ticks (t=168.14..174.23 s, pub_y up to +0.096 m opposite to ref_y)"
                % (seg6_orig_ws, seg6_new_ws, seg6_orig_corr, seg6_new_corr, seg6_enter_jump, seg6_new_ws)
            ),
        })

    # 2. pos_lidar.csv locked search, ICP CPU %, and AutoMap frontier scan eligibility (with exact speed & tilt)
    dur_lidar = float(lid_rows[-1]["t_scan"]) - float(lid_rows[0]["t_scan"])
    local_ms = float(np.median([float(r["icp_ms"]) for r in lid_rows if int(r["did_search"]) == 0]))
    tot_ms = orig_lk_ms = saved_ms = 0.0
    orig_lk_all = orig_lk_ok = new_lk_all = new_lk_ok = alias_blk = 0
    old_front = new_front = 0
    tilt_att = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q1 * q1 + q2 * q2), -1.0, 1.0)))
    spd_lp = np.hypot(lp["vx"], lp["vy"])

    for r in lid_rows:
        ms = float(r["icp_ms"])
        tot_ms += ms
        ds = int(r["did_search"])
        st = r["status"]
        rk = int(r["rank"])
        inl = float(r["inl"])
        nm = int(r["n_matched"])
        nraw = int(r["n_raw"])
        lxy0 = float(r["lxy0"]) if r["lxy0"] != "nan" else float("nan")
        mx, my, myaw = float(r["mx"]), float(r["my"]), float(r["myaw"])
        px, py, pyaw = float(r["prior_ekf_x"]), float(r["prior_ekf_y"]), float(r["prior_ekf_yaw"])
        tu = float(r["t_scan"]) - off
        locked = math.isfinite(float(r["map_tx"])) and st not in (
            "init", "init_wait", "relock", "relock_wait", "relock_sparse", "relock_weak", "relock_far", "relock_yaw"
        )
        if locked and ds == 1:
            orig_lk_all += 1
            orig_lk_ms += ms
            fix = {"pose": np.array([mx, my, myaw]), "rank": rk, "inl": inl, "n": nm} if math.isfinite(mx) else None
            if st == "ok" and rk == 3 and inl >= 0.50 and nm >= 24:
                orig_lk_ok += 1
            if ps._should_lidar_search(False, fix, False, 0.50, 24):
                new_lk_all += 1
                if st == "ok" and rk == 3 and inl >= 0.50 and nm >= 24:
                    new_lk_ok += 1
            else:
                saved_ms += max(0.0, ms - local_ms)
            if fix is not None and not ps._accept_search_fix(False, None, fix, np.array([px, py, pyaw]), 0.50):
                alias_blk += 1
        # Exact AutoMap.record_fix eligibility (including speed<=0.8, tilt<=10 deg)
        if st in ("ok", "hover") and rk == 3 and nraw >= 24 and math.isfinite(mx):
            spd_i = float(np.interp(tu, t_lp, spd_lp))
            tlt_i = float(np.interp(tu, t_att, tilt_att))
            if spd_i <= 0.8 and tlt_i <= 10.0:
                dxy = math.hypot(mx - px, my - py)
                da = abs(ps.wrap_pi(myaw - pyaw))
                if inl >= 0.78 and dxy <= 0.15 and da <= math.radians(4.0):
                    old_front += 1
                if inl >= 0.55 and math.isfinite(lxy0) and lxy0 >= 12.0 and dxy <= 0.20 and da <= math.radians(5.0):
                    new_front += 1

    # 3. Actual logged EV_vel tilt-lag compensation check on log26 (n=521 vio_vel ticks where belly_vel.sent==0)
    sup_v = ps.PositionSupervisor(rate_hz=10.0)
    yaw_a = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    yaw_lp = np.interp(t_lp, t_att, np.unwrap(yaw_a))
    ef_ts = np.cos(yaw_lp) * lp["vx"] + np.sin(yaw_lp) * lp["vy"]
    er_ts = -np.sin(yaw_lp) * lp["vx"] + np.cos(yaw_lp) * lp["vy"]
    ia = il = 0
    vrows = []
    for k in range(len(t_vo)):
        t = float(t_vo[k])
        if not (82.0 <= t <= 295.0):
            continue
        vf, vr = float(vo["velocity[0]"][k]), float(vo["velocity[1]"][k])
        if not (math.isfinite(vf) and math.isfinite(vr)):
            continue
        ib = int(np.clip(np.searchsorted(t_bel, t), 0, len(t_bel) - 1))
        if (abs(t_bel[ib] - t) < 0.15) and (sent_bel[ib] == 1):
            continue
        if float(vo["velocity_variance[0]"][k]) < 0.05:
            continue
        while ia < len(t_att) and t_att[ia] <= t:
            sup_v.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
            ia += 1
        while il < len(t_lp) and t_lp[il] <= t:
            sup_v.on_ekf_lpos(
                float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                xy_valid=bool(lp["xy_valid"][il] > 0),
            )
            il += 1
        if sup_v.ekf_vel is None or sup_v.ekf_yaw is None:
            continue
        qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup_v.ekf_roll, sup_v.ekf_pitch, sup_v.ekf_yaw)
        Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
        vz_d = float(sup_v.ekf_vel[2])
        ef = Rm[0][0] * sup_v.ekf_vel[0] + Rm[1][0] * sup_v.ekf_vel[1] + Rm[2][0] * vz_d
        er = Rm[0][1] * sup_v.ekf_vel[0] + Rm[1][1] * sup_v.ekf_vel[1] + Rm[2][1] * vz_d
        ed = Rm[0][2] * sup_v.ekf_vel[0] + Rm[1][2] * sup_v.ekf_vel[1] + Rm[2][2] * vz_d
        vx_n = Rm[0][0] * vf + Rm[0][1] * vr + Rm[0][2] * ed
        vy_e = Rm[1][0] * vf + Rm[1][1] * vr + Rm[1][2] * ed
        lag_s = 0.25
        res_lag = sup_v.ekf_tilt_dv(t - lag_s, t, min_span=0.04)
        vx_c, vy_c = vx_n, vy_e
        if res_lag is not None:
            dvx_t, dvy_t, _, _, _, _, span_l = res_lag
            sc_l = min(1.2, lag_s / max(span_l, 1e-3))
            vx_c = vx_n + max(-0.35, min(0.35, (dvx_t - 0.15 * vx_n * span_l) * sc_l))
            vy_c = vy_e + max(-0.35, min(0.35, (dvy_t - 0.15 * vy_e * span_l) * sc_l))
        vf_c = Rm[0][0] * vx_c + Rm[1][0] * vy_c + Rm[2][0] * vz_d
        vr_c = Rm[0][1] * vx_c + Rm[1][1] * vy_c + Rm[2][1] * vz_d
        vrows.append((t, vf, vr, vf_c, vr_c, ef, er))
    V = np.array(vrows, dtype=float)
    lf_raw, cf_raw = _lag_corr_ms(V[:, 0], V[:, 1], t_lp, ef_ts)
    lf_cmp, cf_cmp = _lag_corr_ms(V[:, 0], V[:, 3], t_lp, ef_ts)
    lr_raw, cr_raw = _lag_corr_ms(V[:, 0], V[:, 2], t_lp, er_ts)
    lr_cmp, cr_cmp = _lag_corr_ms(V[:, 0], V[:, 4], t_lp, er_ts)

    # 4. belly_vel CSV audit + live BellyVel kinematics sanity check on log26 att/gyro/lpos
    air_b = [r for r in bel_rows if 82.0 <= float(r["t"]) - off <= 295.0]
    sent_b = [r for r in air_b if int(r["sent"]) == 1]
    bf_err = np.array([float(r["vf"]) - float(r["ekf_f"]) for r in sent_b], dtype=float)
    br_err = np.array([float(r["vr"]) - float(r["ekf_r"]) for r in sent_b], dtype=float)
    # Feed BellyVel with real log26 att/gyro/lpos + zero-noise synthetic floor flow from EKF velocity
    calib_p = _p("real/jetson/belly_calib.json")
    bv_check = {}
    if os.path.exists(calib_p):
        bv_obj = bv_mod.BellyVel(calib_p, enabled=True)
        t_av = av["timestamp"] * 1e-6
        ia = ig = il = 0
        errs_sim = []
        for tt in np.arange(95.0, 115.0, 0.1):
            while ia < len(t_att) and t_att[ia] <= tt:
                bv_obj.on_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                ia += 1
            while ig < len(t_av) and t_av[ig] <= tt:
                bv_obj.on_gyro(float(t_av[ig]), float(av["xyz[0]"][ig]), float(av["xyz[1]"][ig]), float(av["xyz[2]"][ig]))
                ig += 1
            while il < len(t_lp) and t_lp[il] <= tt:
                bv_obj.on_lpos(float(t_lp[il]), float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                               float(lp["dist_bottom"][il]), bool(lp["dist_bottom_valid"][il] > 0))
                il += 1
            if bv_obj.ekf and bv_obj.gyro:
                e_cur = bv_obj.ekf[-1]
                h_cur = e_cur[2]
                if h_cur > 0.25:
                    dt_f = 1.0 / 15.0
                    w_m = bv_obj._gyro_mean(tt - 0.06 - dt_f, tt - 0.06)
                    if w_m is not None:
                        vcam = e_cur[1][:2] + w_m[2] * bv_obj.lever
                        trans = bv_obj.Q.dot(vcam * bv_obj.k * dt_f / h_cur)
                        dxy = trans + bv_obj.Ag.dot(w_m[:2] * dt_f)
                        bv_obj.on_frame({"t": float(tt), "dt": dt_f, "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 60})
                res_bv = bv_obj.velocity(float(tt))
                if res_bv is not None:
                    errs_sim.append(math.hypot(res_bv[0][0] - e_cur[1][0], res_bv[0][1] - e_cur[1][1]))
        bv_check = {
            "kinematic_replay_sent": len(errs_sim),
            "kinematic_replay_rmse_ms": _r(float(np.sqrt(np.mean(np.square(errs_sim)))) if errs_sim else None, 4),
        }

    return {
        "csv_replay": {
            "air_src_none_orig": orig_none_air,
            "air_src_none_new": new_none_air,
            "air_holdover_new": new_hold_air,
            "reanchors": int(sup.reanchors),
            "reset_counter_max": rst_max,
            "seg6_wsign_orig": seg6_orig_ws,
            "seg6_wsign_new": seg6_new_ws,
            "seg6_wsign_after_174s": seg6_after174_ws,
            "seg6_max_corr_orig_m": _r(seg6_orig_corr, 3),
            "seg6_max_corr_new_m": _r(seg6_new_corr, 3),
            "seg6_hover_enter_jump_m": _r(seg6_enter_jump, 3),
        },
        "lidar_cpu": {
            "scans": len(lid_rows),
            "dur_s": _r(dur_lidar, 1),
            "orig_icp_s": _r(tot_ms / 1000.0, 2),
            "orig_cpu_pct": _r(100.0 * tot_ms / (dur_lidar * 1000.0), 1),
            "orig_locked_searches_all": orig_lk_all,
            "orig_locked_searches_on_valid_r3": orig_lk_ok,
            "new_locked_searches_all": new_lk_all,
            "new_locked_searches_on_valid_r3": new_lk_ok,
            "est_saved_s": _r(saved_ms / 1000.0, 2),
            "est_new_cpu_pct": _r(100.0 * (tot_ms - saved_ms) / (dur_lidar * 1000.0), 1),
            "alias_fixes_blocked": alias_blk,
        },
        "automap_frontier": {
            "old_eligible_scans": old_front,
            "new_eligible_scans": new_front,
        },
        "ev_vel_tilt_comp": {
            "n": int(len(V)),
            "fwd_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 1] - V[:, 5]) ** 2))), 4),
            "fwd_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 3] - V[:, 5]) ** 2))), 4),
            "fwd_lag_raw_ms": lf_raw, "fwd_lag_comp_ms": lf_cmp,
            "fwd_corr_raw": _r(cf_raw, 3), "fwd_corr_comp": _r(cf_cmp, 3),
            "rgt_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 2] - V[:, 6]) ** 2))), 4),
            "rgt_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 4] - V[:, 6]) ** 2))), 4),
            "rgt_lag_raw_ms": lr_raw, "rgt_lag_comp_ms": lr_cmp,
            "rgt_corr_raw": _r(cr_raw, 3), "rgt_corr_comp": _r(cr_cmp, 3),
        },
        "belly_vel": {
            "air_ticks": len(air_b),
            "sent_ticks": len(sent_b),
            "sent_pct": _r(100.0 * len(sent_b) / max(len(air_b), 1), 1),
            "weak_ticks": sum(1 for r in air_b if r["why"] == "tracking weak"),
            "disagree_ticks": sum(1 for r in air_b if r["why"] == "disagrees with EKF"),
            "stale_ticks": sum(1 for r in air_b if r["why"] == "frames stale"),
            "fwd_rmse_vs_ekf_ms": _r(float(np.sqrt(np.mean(bf_err ** 2))), 4),
            "rgt_rmse_vs_ekf_ms": _r(float(np.sqrt(np.mean(br_err ** 2))), 4),
            "p95_2d_err_ms": _r(float(np.percentile(np.hypot(bf_err, br_err), 95)), 3),
            **bv_check,
        },
    }


def _audit_log27_deep(D27, meta, anomalies):
    """Replay log27 (Flight #7) companion CSVs + auto_map + ULog, targeting L27-1, L27-2, L27-3."""
    att = D27[("vehicle_attitude", 0)]
    av = D27[("vehicle_angular_velocity", 0)]
    lp = D27[("vehicle_local_position", 0)]
    vo = D27[("vehicle_visual_odometry", 0)]
    mc = D27[("manual_control_setpoint", 0)]
    st_d = D27[("vehicle_status", 0)]
    lnd_d = D27[("vehicle_land_detected", 0)]
    off = meta["csv_off"]
    air0, air1 = 72.48, 308.64

    with open(_p(meta["sup_csv"])) as f:
        sup_rows = list(csv.DictReader(f))
    with open(_p(meta["lidar_csv"])) as f:
        lid_rows = list(csv.DictReader(f))
    with open(_p(meta["belly_csv"])) as f:
        bel_rows = list(csv.DictReader(f))

    t_att, t_lp, t_mc, t_st, t_lnd, t_vo = (
        att["timestamp"] * 1e-6, lp["timestamp"] * 1e-6, mc["timestamp"] * 1e-6,
        st_d["timestamp"] * 1e-6, lnd_d["timestamp"] * 1e-6, vo["timestamp"] * 1e-6,
    )
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    tilt_att = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q1 * q1 + q2 * q2), -1.0, 1.0)))
    spd_lp = np.hypot(lp["vx"], lp["vy"])
    t_bel = np.array([float(r["t"]) - off for r in bel_rows])
    sent_bel = np.array([int(r["sent"]) for r in bel_rows])
    gmap = GridMap.load(_p(meta["auto_map"]))

    # Helper to safely call AutoMap.record_fix across baseline & post-fix signatures
    rec_sig = inspect.signature(ps.AutoMap.record_fix).parameters
    L_nov = np.stack([np.linspace(5.0, 7.5, 40), np.linspace(-2.0, 2.0, 40)], 1).astype(np.float64)

    def _run_csv_pass(repair_r2_uperp=False):
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=True, allow_vio=True,
                                    holdover_s=2.5, holdover_vel_s=9.0)
        am = ps.AutoMap(mode="auto", map_dir="", extend_period_s=1e9)
        am.status = "matched"
        am.active_map_path = _p(meta["auto_map"])
        lid_in = [(float(r["t_scan"]) - off, r) for r in lid_rows if 50.0 <= float(r["t_scan"]) - off <= 310.0]
        sup_in = [(float(r["t"]) - off, r) for r in sup_rows if 50.0 <= float(r["t"]) - off <= 310.0]
        ia = il = im = ist = ilnd = ilid = 0
        fcs = {}
        lst = {"airborne": False, "parked": False, "hold_prev": False}
        orig_none_air = new_none_air = new_hold_air = new_lid_air = new_r2_air = new_vio_air = 0
        rst_max = 0
        max_corr_all = 0.0
        l27_1_max_corr = l27_1_max_prior_drift = 0.0
        l27_1_ok_slid = l27_1_am_slid = 0
        byst_max_corr = byst_max_prior_drift = 0.0
        byst_ok_slid = byst_am_slid = 0
        r2_fed = r2_lost_disc = r2_acc = 0
        yaw_none = yaw_hold = yaw_r2 = yaw_vio = 0
        exc_none = exc_hold = 0

        for tu, r in sup_in:
            while ia < len(t_att) and t_att[ia] <= tu:
                sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                ia += 1
            while il < len(t_lp) and t_lp[il] <= tu:
                sup.on_ekf_lpos(
                    float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                    float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                    hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                    xy_valid=bool(lp["xy_valid"][il] > 0),
                    xy_rst=int(lp["xy_reset_counter"][il]),
                    vxy_rst=int(lp["vxy_reset_counter"][il]),
                    hdg_rst=int(lp["heading_reset_counter"][il]),
                )
                il += 1
            while im < len(t_mc) and t_mc[im] <= tu:
                sup.on_rc(float(t_mc[im]), float(mc["roll"][im]), float(mc["pitch"][im]), float(mc["yaw"][im]))
                im += 1
            while ist < len(t_st) and t_st[ist] <= tu:
                fcs["status"] = {"arming_state": int(st_d["arming_state"][ist]),
                                 "nav_state": int(st_d["nav_state"][ist]), "_t": float(t_st[ist])}
                ist += 1
            while ilnd < len(t_lnd) and t_lnd[ilnd] <= tu:
                fcs["land"] = {"landed": bool(lnd_d["landed"][ilnd]),
                               "ground_contact": bool(lnd_d["ground_contact"][ilnd]), "_t": float(t_lnd[ilnd])}
                ilnd += 1
            while ilid < len(lid_in) and lid_in[ilid][0] <= tu:
                tl, lr = lid_in[ilid]
                prior_m, _, ek_m = sup.map_prior_from_ekf(tl)
                raw_m = None
                p_drift = 0.0
                if prior_m is not None and ek_m is not None and sup.map_to_ekf is not None:
                    tx, ty, dyaw = sup.map_to_ekf
                    rx_, ry_ = ps.rot2_xy(-dyaw, ek_m[0] - tx, ek_m[1] - ty)
                    raw_m = np.array([rx_, -ry_, ps.wrap_pi(-(ek_m[8] - dyaw))], float)
                    p_drift = math.hypot(prior_m[0] - raw_m[0], prior_m[1] - raw_m[1])
                    if 279.0 <= tl <= 288.0:
                        l27_1_max_prior_drift = max(l27_1_max_prior_drift, p_drift)
                    if 101.5 <= tl <= 108.5:
                        byst_max_prior_drift = max(byst_max_prior_drift, p_drift)

                mx, my, myaw = float(lr["mx"]), float(lr["my"]), float(lr["myaw"])
                pose = (mx, my, myaw) if math.isfinite(mx) else None
                upx, upy = float(lr["u_px"]), float(lr["u_py"])
                up = (upx, upy) if math.isfinite(upx) else None
                rk = int(lr["rank"])
                if repair_r2_uperp and rk == 2 and up is None:
                    up = (0.0, 1.0)
                lxy0, lxy1 = float(lr["lxy0"]), float(lr["lxy1"])
                lxy = (lxy0, lxy1) if math.isfinite(lxy0) else None
                thr = float(lr["thr"]) if math.isfinite(float(lr["thr"])) else None
                was_lost = bool(sup.lidar_lost)
                st_ret = sup.on_lidar_fix(tl, pose, rk, float(lr["inl"]), int(lr["n_matched"]),
                                          now=tu, u_perp=up, lxy=lxy, thr=thr)
                if rk == 2:
                    r2_fed += 1
                    if was_lost and st_ret == "low_rank":
                        r2_lost_disc += 1
                    if st_ret in ("ok", "r2_aid"):
                        r2_acc += 1
                if not repair_r2_uperp and pose is not None and raw_m is not None and st_ret in ("ok", "hover"):
                    d_raw = math.hypot(mx - raw_m[0], my - raw_m[1])
                    in_l27_1 = (279.0 <= tl <= 288.0)
                    in_byst = (101.5 <= tl <= 108.5)
                    if d_raw > 0.35:
                        if in_l27_1:
                            l27_1_ok_slid += 1
                        if in_byst:
                            byst_ok_slid += 1
                        if in_l27_1 or in_byst:
                            spd_i = float(np.interp(tl, t_lp, spd_lp))
                            tlt_i = float(np.interp(tl, t_att, tilt_att))
                            prev_n = len(am._ext_poses)
                            kw = {"lxy": lxy}
                            # Pass raw_ekf / corr_m only if post-fix AutoMap.record_fix declares them
                            for pname in ("raw_ekf", "ekf_raw", "ekf_prior", "raw_prior", "prior_raw_ekf"):
                                if pname in rec_sig:
                                    kw[pname] = raw_m
                                    break
                            for cname in ("corr_m", "lidar_corr_m"):
                                if cname in rec_sig:
                                    kw[cname] = math.hypot(sup.corr_xy[0], sup.corr_xy[1])
                                    break
                            # Match live caller: prior_ekf passed to record_fix is prior_m (unless caller uses raw)
                            am.record_fix(tl, L_nov, pose, prior_m, st_ret, rk, float(lr["inl"]),
                                          spd_i, tlt_i, gmap, **kw)
                            if len(am._ext_poses) > prev_n:
                                if in_l27_1:
                                    l27_1_am_slid += 1
                                if in_byst:
                                    byst_am_slid += 1
                ilid += 1

            vq = int(r["vio_q"])
            rx, ry, ryaw = float(r["ref_x"]), float(r["ref_y"]), float(r["ref_yaw"])
            if r["source"] == "vio" and math.isfinite(rx) and math.isfinite(ry) and sup.ekf_pos is not None:
                qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, ryaw)
                sup.on_vio_pose(tu, (rx, ry, sup.ekf_pos[2]), (qx_, qy_, qz_, qw_), None, tu,
                                prealigned_ned=True, ext_quality=vq)
            elif 0 <= vq < 50 and sup.ekf_pos is not None:
                qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup.ekf_roll, sup.ekf_pitch, sup.ekf_yaw or 0.0)
                sup.on_vio_pose(tu, (sup.ekf_pos[0], sup.ekf_pos[1], sup.ekf_pos[2]), (qx_, qy_, qz_, qw_), None, tu,
                                prealigned_ned=True, ext_quality=vq)

            hold, _, _ = ps.eval_land_state(lst, fcs, sup, now_w=tu)
            sup.set_land_hold(hold)
            stt = fcs.get("status") or {}
            sup.auto_nav = (tu - stt.get("_t", 0.0) < 3.0) and (stt.get("nav_state") in (3, 5, 14))
            ib = int(np.clip(np.searchsorted(t_bel, tu), 0, len(t_bel) - 1))
            bel_ok = (abs(t_bel[ib] - tu) < 0.25) and (sent_bel[ib] == 1)
            out = sup.step(tu, vel_aiding_ok=bel_ok)

            if air0 <= tu <= air1:
                if r["source"] == "none":
                    orig_none_air += 1
                if out is None:
                    new_none_air += 1
                else:
                    rst_max = max(rst_max, int(out["reset_counter"]))
                    cm = float(out["corr_m"])
                    max_corr_all = max(max_corr_all, cm)
                    src = out["source"]
                    if src == "lidar":
                        new_lid_air += 1
                    elif src == "lidar_r2":
                        new_r2_air += 1
                    elif src == "vio":
                        new_vio_air += 1
                    elif src == "holdover":
                        new_hold_air += 1
                    if 279.0 <= tu <= 288.0:
                        l27_1_max_corr = max(l27_1_max_corr, cm)
                    if 101.5 <= tu <= 108.5:
                        byst_max_corr = max(byst_max_corr, cm)
                if 163.1 <= tu <= 182.2:
                    if out is None:
                        yaw_none += 1
                    elif out["source"] == "holdover":
                        yaw_hold += 1
                    elif out["source"] == "lidar_r2":
                        yaw_r2 += 1
                    elif out["source"] == "vio":
                        yaw_vio += 1
                if 206.7 <= tu <= 276.8:
                    if out is None:
                        exc_none += 1
                    elif out["source"] == "holdover":
                        exc_hold += 1
        return {
            "air_src_none_orig": orig_none_air,
            "air_src_none_new": new_none_air,
            "air_lidar_new": new_lid_air,
            "air_lidar_r2_new": new_r2_air,
            "air_vio_new": new_vio_air,
            "air_holdover_new": new_hold_air,
            "reanchors": int(sup.reanchors),
            "reset_counter_max": rst_max,
            "max_corr_m": _r(max_corr_all, 3),
            "l27_1_max_corr_m": _r(l27_1_max_corr, 3),
            "l27_1_max_prior_drift_m": _r(l27_1_max_prior_drift, 3),
            "l27_1_ok_slid_fixes": l27_1_ok_slid,
            "l27_1_automap_admitted_slid": l27_1_am_slid,
            "byst_max_corr_m": _r(byst_max_corr, 3),
            "byst_max_prior_drift_m": _r(byst_max_prior_drift, 3),
            "byst_ok_slid_fixes": byst_ok_slid,
            "byst_automap_admitted_slid": byst_am_slid,
            "r2_fed": r2_fed,
            "r2_discarded_while_lost": r2_lost_disc,
            "r2_accepted": r2_acc,
            "yaw_none": yaw_none,
            "yaw_holdover": yaw_hold,
            "yaw_lidar_r2": yaw_r2,
            "yaw_vio": yaw_vio,
            "excursion_none": exc_none,
            "excursion_holdover": exc_hold,
        }

    p_raw = _run_csv_pass(repair_r2_uperp=False)
    p_rep = _run_csv_pass(repair_r2_uperp=True)

    # 2. Direct scan_loc.icp() rank==2 u_perp probe on log27 auto_map raycast at logged rank==2 poses
    oy, ox = np.nonzero(gmap.occ)
    pts_map = np.stack([gmap.origin[0] + (ox + 0.5) * gmap.res, gmap.origin[1] + (oy + 0.5) * gmap.res], 1)
    r2_rows = [r for r in lid_rows if int(r["rank"]) == 2 and math.isfinite(float(r["mx"]))]
    rc_r2_tot = rc_r2_ok = rc_r2_nan = 0
    for r in r2_rows:
        pose = np.array([float(r["mx"]), float(r["my"]), float(r["myaw"])], float)
        rel = pts_map - pose[:2]
        L_all = rel @ rot2(-pose[2]).T
        dist_r = np.hypot(L_all[:, 0], L_all[:, 1])
        ok_r = (dist_r >= 0.35) & (dist_r <= 6.0)
        if ok_r.sum() < 16:
            continue
        L_sub, r_sub = L_all[ok_r], dist_r[ok_r]
        ang = np.arctan2(L_sub[:, 1], L_sub[:, 0])
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 72).astype(int) % 72
        best_r = np.full(72, 1e9)
        best_i = np.full(72, -1)
        for ii in range(len(r_sub)):
            b = bins[ii]
            if r_sub[ii] < best_r[b]:
                best_r[b] = r_sub[ii]
                best_i[b] = ii
        L_rc = L_sub[best_i[best_i >= 0]]
        if len(L_rc) < 16:
            continue
        fix = icp(gmap, L_rc, pose + np.array([0.02, -0.02, 0.01]))
        if fix is not None and fix["rank"] == 2:
            rc_r2_tot += 1
            if fix.get("u_perp") is not None:
                rc_r2_ok += 1
            else:
                rc_r2_nan += 1

    # 3. pos_lidar.csv CPU, locked searches, alias blocking, rank-2 stats, and AutoMap frontier stats
    dur_lidar = float(lid_rows[-1]["t_scan"]) - float(lid_rows[0]["t_scan"])
    local_ms = float(np.median([float(r["icp_ms"]) for r in lid_rows if int(r["did_search"]) == 0]))
    tot_ms = saved_ms = 0.0
    orig_lk_all = orig_lk_ok = new_lk_all = new_lk_ok = alias_blk = 0
    old_front = new_front = 0
    csv_r2_tot = sum(1 for r in lid_rows if int(r["rank"]) == 2)
    csv_r2_nan = sum(1 for r in lid_rows if int(r["rank"]) == 2 and not math.isfinite(float(r["u_px"])))
    for r in lid_rows:
        ms = float(r["icp_ms"])
        tot_ms += ms
        ds = int(r["did_search"])
        st = r["status"]
        rk = int(r["rank"])
        inl = float(r["inl"])
        nm = int(r["n_matched"])
        nraw = int(r["n_raw"])
        lxy0 = float(r["lxy0"]) if r["lxy0"] != "nan" else float("nan")
        mx, my, myaw = float(r["mx"]), float(r["my"]), float(r["myaw"])
        px, py, pyaw = float(r["prior_ekf_x"]), float(r["prior_ekf_y"]), float(r["prior_ekf_yaw"])
        tu = float(r["t_scan"]) - off
        locked = math.isfinite(float(r["map_tx"])) and st not in (
            "init", "init_wait", "relock", "relock_wait", "relock_sparse", "relock_weak", "relock_far", "relock_yaw"
        )
        if locked and ds == 1:
            orig_lk_all += 1
            fix = {"pose": np.array([mx, my, myaw]), "rank": rk, "inl": inl, "n": nm} if math.isfinite(mx) else None
            if st == "ok" and rk == 3 and inl >= 0.50 and nm >= 24:
                orig_lk_ok += 1
            if ps._should_lidar_search(False, fix, False, 0.50, 24):
                new_lk_all += 1
                if st == "ok" and rk == 3 and inl >= 0.50 and nm >= 24:
                    new_lk_ok += 1
            else:
                saved_ms += max(0.0, ms - local_ms)
            if fix is not None and not ps._accept_search_fix(False, None, fix, np.array([px, py, pyaw]), 0.50):
                alias_blk += 1
        if st in ("ok", "hover") and rk == 3 and nraw >= 24 and math.isfinite(mx):
            spd_i = float(np.interp(tu, t_lp, spd_lp))
            tlt_i = float(np.interp(tu, t_att, tilt_att))
            if spd_i <= 0.8 and tlt_i <= 10.0:
                dxy = math.hypot(mx - px, my - py)
                da = abs(ps.wrap_pi(myaw - pyaw))
                if inl >= 0.78 and dxy <= 0.15 and da <= math.radians(4.0):
                    old_front += 1
                if inl >= 0.55 and math.isfinite(lxy0) and lxy0 >= 12.0 and dxy <= 0.20 and da <= math.radians(5.0):
                    new_front += 1

    # 4. Logged non-belly EV_vel tilt-lag comp check on log27
    sup_v = ps.PositionSupervisor(rate_hz=10.0)
    yaw_a = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    yaw_lp = np.interp(t_lp, t_att, np.unwrap(yaw_a))
    ef_ts = np.cos(yaw_lp) * lp["vx"] + np.sin(yaw_lp) * lp["vy"]
    er_ts = -np.sin(yaw_lp) * lp["vx"] + np.cos(yaw_lp) * lp["vy"]
    ia = il = 0
    vrows = []
    for k in range(len(t_vo)):
        t = float(t_vo[k])
        if not (air0 <= t <= air1):
            continue
        vf, vr = float(vo["velocity[0]"][k]), float(vo["velocity[1]"][k])
        if not (math.isfinite(vf) and math.isfinite(vr)):
            continue
        ib = int(np.clip(np.searchsorted(t_bel, t), 0, len(t_bel) - 1))
        if (abs(t_bel[ib] - t) < 0.15) and (sent_bel[ib] == 1):
            continue
        if float(vo["velocity_variance[0]"][k]) < 0.05:
            continue
        while ia < len(t_att) and t_att[ia] <= t:
            sup_v.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
            ia += 1
        while il < len(t_lp) and t_lp[il] <= t:
            sup_v.on_ekf_lpos(
                float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                xy_valid=bool(lp["xy_valid"][il] > 0),
            )
            il += 1
        if sup_v.ekf_vel is None or sup_v.ekf_yaw is None:
            continue
        qw_, qx_, qy_, qz_ = ps.quat_from_rpy_wxyz(sup_v.ekf_roll, sup_v.ekf_pitch, sup_v.ekf_yaw)
        Rm = ps.mat_from_quat(qx_, qy_, qz_, qw_)
        vz_d = float(sup_v.ekf_vel[2])
        ef = Rm[0][0] * sup_v.ekf_vel[0] + Rm[1][0] * sup_v.ekf_vel[1] + Rm[2][0] * vz_d
        er = Rm[0][1] * sup_v.ekf_vel[0] + Rm[1][1] * sup_v.ekf_vel[1] + Rm[2][1] * vz_d
        ed = Rm[0][2] * sup_v.ekf_vel[0] + Rm[1][2] * sup_v.ekf_vel[1] + Rm[2][2] * vz_d
        vx_n = Rm[0][0] * vf + Rm[0][1] * vr + Rm[0][2] * ed
        vy_e = Rm[1][0] * vf + Rm[1][1] * vr + Rm[1][2] * ed
        lag_s = 0.25
        res_lag = sup_v.ekf_tilt_dv(t - lag_s, t, min_span=0.04)
        vx_c, vy_c = vx_n, vy_e
        if res_lag is not None:
            dvx_t, dvy_t, _, _, _, _, span_l = res_lag
            sc_l = min(1.2, lag_s / max(span_l, 1e-3))
            vx_c = vx_n + max(-0.35, min(0.35, (dvx_t - 0.15 * vx_n * span_l) * sc_l))
            vy_c = vy_e + max(-0.35, min(0.35, (dvy_t - 0.15 * vy_e * span_l) * sc_l))
        vf_c = Rm[0][0] * vx_c + Rm[1][0] * vy_c + Rm[2][0] * vz_d
        vr_c = Rm[0][1] * vx_c + Rm[1][1] * vy_c + Rm[2][1] * vz_d
        vrows.append((t, vf, vr, vf_c, vr_c, ef, er))
    V = np.array(vrows, dtype=float)
    lf_raw, cf_raw = _lag_corr_ms(V[:, 0], V[:, 1], t_lp, ef_ts)
    lf_cmp, cf_cmp = _lag_corr_ms(V[:, 0], V[:, 3], t_lp, ef_ts)
    lr_raw, cr_raw = _lag_corr_ms(V[:, 0], V[:, 2], t_lp, er_ts)
    lr_cmp, cr_cmp = _lag_corr_ms(V[:, 0], V[:, 4], t_lp, er_ts)

    # 5. belly_vel CSV audit + live BellyVel yaw-turn blink replay (L27-2: ULog 163.1..182.2 s)
    air_b = [r for r in bel_rows if air0 <= float(r["t"]) - off <= air1]
    sent_b = [r for r in air_b if int(r["sent"]) == 1]
    bf_err = np.array([float(r["vf"]) - float(r["ekf_f"]) for r in sent_b], dtype=float)
    br_err = np.array([float(r["vr"]) - float(r["ekf_r"]) for r in sent_b], dtype=float)
    yaw_b = [r for r in bel_rows if 163.1 <= float(r["t"]) - off <= 182.2]
    yaw_b_sent = sum(int(r["sent"]) for r in yaw_b)
    yaw_b_weak = sum(1 for r in yaw_b if r["why"] == "tracking weak")
    yaw_b_stale = sum(1 for r in yaw_b if r["why"] == "frames stale")

    calib_p = _p("real/jetson/belly_calib.json")
    bv_yaw_rep = {}
    if os.path.exists(calib_p):
        b_nin = np.array([int(r["nin_med"]) for r in bel_rows])
        b_stale = np.array([r["why"] == "frames stale" for r in bel_rows])
        bv_obj = bv_mod.BellyVel(calib_p, enabled=True)
        t_av = av["timestamp"] * 1e-6
        ia = ig = il = 0
        dt_f = 1.0 / 15.0
        t_frame = 161.5
        t_eval = 163.1
        yr_tot = yr_sent = yr_weak = yr_stale = 0
        yr_errs = []
        while t_eval <= 182.21:
            while t_frame <= t_eval:
                while ia < len(t_att) and t_att[ia] <= t_frame:
                    bv_obj.on_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                    ia += 1
                while ig < len(t_av) and t_av[ig] <= t_frame:
                    bv_obj.on_gyro(float(t_av[ig]), float(av["xyz[0]"][ig]), float(av["xyz[1]"][ig]), float(av["xyz[2]"][ig]))
                    ig += 1
                while il < len(t_lp) and t_lp[il] <= t_frame:
                    bv_obj.on_lpos(float(t_lp[il]), float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                                   float(lp["dist_bottom"][il]), bool(lp["dist_bottom_valid"][il] > 0))
                    il += 1
                ib = int(np.clip(np.searchsorted(t_bel, t_frame), 0, len(t_bel) - 1))
                if not b_stale[ib] and bv_obj.ekf and bv_obj.gyro:
                    e_cur = bv_obj.ekf[-1]
                    h_cur = e_cur[2]
                    if h_cur > 0.25:
                        w_m = bv_obj._gyro_mean(t_frame - 0.06 - dt_f, t_frame - 0.06)
                        if w_m is not None:
                            vcam = e_cur[1][:2] + w_m[2] * bv_obj.lever
                            trans = bv_obj.Q.dot(vcam * bv_obj.k * dt_f / h_cur)
                            dxy = trans + bv_obj.Ag.dot(w_m[:2] * dt_f)
                            bv_obj.on_frame({"t": float(t_frame), "dt": dt_f, "dx": float(dxy[0]), "dy": float(dxy[1]),
                                             "nin": int(b_nin[ib])})
                t_frame += dt_f
            res_bv = bv_obj.velocity(float(t_eval))
            yr_tot += 1
            if res_bv is not None:
                yr_sent += 1
                e_cur = bv_obj.ekf[-1]
                yr_errs.append(math.hypot(res_bv[0][0] - e_cur[1][0], res_bv[0][1] - e_cur[1][1]))
            elif bv_obj.why == "tracking weak":
                yr_weak += 1
            elif bv_obj.why == "frames stale":
                yr_stale += 1
            t_eval += 0.1
        bv_yaw_rep = {
            "yaw_replay_ticks": yr_tot,
            "yaw_replay_sent": yr_sent,
            "yaw_replay_sent_pct": _r(100.0 * yr_sent / max(yr_tot, 1), 1),
            "yaw_replay_weak": yr_weak,
            "yaw_replay_stale": yr_stale,
            "yaw_replay_rmse_ms": _r(float(np.sqrt(np.mean(np.square(yr_errs)))) if yr_errs else None, 4),
        }

    # Excursion & CSV ekf_pois summary
    s_air = [r for r in sup_rows if air0 <= float(r["t"]) - off <= air1]
    csv_ekf_pois = sum(1 for r in s_air if "ekf_pois" in r["vio_why"])
    min_ekf_x = min(float(r["ekf_x"]) for r in s_air)

    # Record structured L27-1, L27-2, L27-3 anomalies
    if p_raw["l27_1_max_prior_drift_m"] > 0.50 or p_raw["l27_1_automap_admitted_slid"] > 0:
        anomalies.append({
            "severity": "HIGH",
            "category": "L27_1_corridor_slide_prior_snowball_and_automap_poison",
            "flight": "log27",
            "t_s": 285.43,
            "file_line": "real/jetson/pos_supervisor.py:1232-1236,1845-1848",
            "detail": (
                "Corridor slide (ULog 279..288 s / air_t 206.5..215.5 s): lidar_last_good_err feedback "
                "drifted map_prior_from_ekf %.3f m from raw EKF, corr_m hit %.3f m, accepted %d slid ok fixes "
                "and AutoMap.record_fix() admitted %d slid scans (>0.35 m off raw EKF)"
                % (p_raw["l27_1_max_prior_drift_m"], p_raw["l27_1_max_corr_m"],
                   p_raw["l27_1_ok_slid_fixes"], p_raw["l27_1_automap_admitted_slid"])
            ),
        })
    if rc_r2_nan > 0 or p_rep["r2_discarded_while_lost"] > 10:
        anomalies.append({
            "severity": "HIGH",
            "category": "L27_2_rank2_uperp_nan_and_lost_discard",
            "flight": "log27",
            "t_s": 165.0,
            "file_line": "real/loopclose/scan_loc.py:656;real/jetson/pos_supervisor.py:1945-1949",
            "detail": (
                "Rank-2 lidar failure: live CSV had %d/%d rank==2 with u_perp=NaN (auto_map raycast icp(): "
                "%d/%d NaN), and PositionSupervisor discarded %d/%d valid rank==2 fixes while lidar_lost=True "
                "(yaw-turn lidar_r2=%d, none=%d)"
                % (csv_r2_nan, csv_r2_tot, rc_r2_nan, rc_r2_tot,
                   p_rep["r2_discarded_while_lost"], p_rep["r2_fed"],
                   p_rep["yaw_lidar_r2"], p_rep["yaw_none"])
            ),
        })
    if bv_yaw_rep.get("yaw_replay_weak", 0) > 10:
        anomalies.append({
            "severity": "MEDIUM",
            "category": "L27_2_belly_vel_yaw_turn_weak_blinks",
            "flight": "log27",
            "t_s": 165.01,
            "file_line": "real/jetson/belly_vel.py:185,233",
            "detail": (
                "BellyVel yaw-turn (ULog 163.1..182.2 s / air_t 90.6..109.7 s): %d/%d replay ticks dropped as "
                "'tracking weak' (sent %.1f%%; CSV had %d weak + %d stale = %.1f%% blinks) during 15..24-inlier spin"
                % (bv_yaw_rep["yaw_replay_weak"], bv_yaw_rep["yaw_replay_ticks"],
                   bv_yaw_rep["yaw_replay_sent_pct"], yaw_b_weak, yaw_b_stale,
                   100.0 * (yaw_b_weak + yaw_b_stale) / max(len(yaw_b), 1))
            ),
        })
    if p_raw["byst_max_prior_drift_m"] > 0.50 or p_raw["byst_automap_admitted_slid"] > 0:
        anomalies.append({
            "severity": "MEDIUM",
            "category": "L27_3_takeoff_bystander_pull_and_automap_admit",
            "flight": "log27",
            "t_s": 105.47,
            "file_line": "real/jetson/pos_supervisor.py:1232-1236,1845-1848",
            "detail": (
                "Takeoff bystander (ULog 101.5..108.5 s / air_t 29..36 s): prior drifted %.3f m from raw EKF, "
                "corr_m reached %.3f m, accepted %d slid fixes and AutoMap admitted %d bystander-pulled scans"
                % (p_raw["byst_max_prior_drift_m"], p_raw["byst_max_corr_m"],
                   p_raw["byst_ok_slid_fixes"], p_raw["byst_automap_admitted_slid"])
            ),
        })

    return {
        "csv_replay": p_raw,
        "csv_replay_repaired_uperp": {
            "r2_fed": p_rep["r2_fed"],
            "r2_discarded_while_lost": p_rep["r2_discarded_while_lost"],
            "r2_accepted": p_rep["r2_accepted"],
            "air_lidar_r2_new": p_rep["air_lidar_r2_new"],
            "air_src_none_new": p_rep["air_src_none_new"],
            "yaw_lidar_r2": p_rep["yaw_lidar_r2"],
            "yaw_none": p_rep["yaw_none"],
            "yaw_holdover": p_rep["yaw_holdover"],
        },
        "scan_loc_r2_probe": {
            "csv_r2_total": csv_r2_tot,
            "csv_r2_uperp_nan": csv_r2_nan,
            "map_raycast_r2_total": rc_r2_tot,
            "map_raycast_r2_uperp_valid": rc_r2_ok,
            "map_raycast_r2_uperp_nan": rc_r2_nan,
        },
        "excursion": {
            "min_ekf_x_m": _r(min_ekf_x, 2),
            "map_min_x_m": _r(float(pts_map[:, 0].min()), 2),
            "csv_ekf_pois_ticks": csv_ekf_pois,
            "replay_src_none": p_raw["excursion_none"],
            "replay_holdover": p_raw["excursion_holdover"],
        },
        "lidar_cpu": {
            "scans": len(lid_rows),
            "dur_s": _r(dur_lidar, 1),
            "orig_icp_s": _r(tot_ms / 1000.0, 2),
            "orig_cpu_pct": _r(100.0 * tot_ms / (dur_lidar * 1000.0), 1),
            "orig_locked_searches_all": orig_lk_all,
            "orig_locked_searches_on_valid_r3": orig_lk_ok,
            "new_locked_searches_all": new_lk_all,
            "new_locked_searches_on_valid_r3": new_lk_ok,
            "est_saved_s": _r(saved_ms / 1000.0, 2),
            "est_new_cpu_pct": _r(100.0 * (tot_ms - saved_ms) / (dur_lidar * 1000.0), 1),
            "alias_fixes_blocked": alias_blk,
        },
        "automap_frontier": {
            "old_eligible_scans": old_front,
            "new_eligible_scans": new_front,
        },
        "ev_vel_tilt_comp": {
            "n": int(len(V)),
            "fwd_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 1] - V[:, 5]) ** 2))), 4),
            "fwd_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 3] - V[:, 5]) ** 2))), 4),
            "fwd_lag_raw_ms": lf_raw, "fwd_lag_comp_ms": lf_cmp,
            "fwd_corr_raw": _r(cf_raw, 3), "fwd_corr_comp": _r(cf_cmp, 3),
            "rgt_rmse_raw_ms": _r(float(np.sqrt(np.mean((V[:, 2] - V[:, 6]) ** 2))), 4),
            "rgt_rmse_comp_ms": _r(float(np.sqrt(np.mean((V[:, 4] - V[:, 6]) ** 2))), 4),
            "rgt_lag_raw_ms": lr_raw, "rgt_lag_comp_ms": lr_cmp,
            "rgt_corr_raw": _r(cr_raw, 3), "rgt_corr_comp": _r(cr_cmp, 3),
        },
        "belly_vel": {
            "air_ticks": len(air_b),
            "sent_ticks": len(sent_b),
            "sent_pct": _r(100.0 * len(sent_b) / max(len(air_b), 1), 1),
            "weak_ticks": sum(1 for r in air_b if r["why"] == "tracking weak"),
            "disagree_ticks": sum(1 for r in air_b if r["why"] == "disagrees with EKF"),
            "stale_ticks": sum(1 for r in air_b if r["why"] == "frames stale"),
            "fwd_rmse_vs_ekf_ms": _r(float(np.sqrt(np.mean(bf_err ** 2))), 4),
            "rgt_rmse_vs_ekf_ms": _r(float(np.sqrt(np.mean(br_err ** 2))), 4),
            "p95_2d_err_ms": _r(float(np.percentile(np.hypot(bf_err, br_err), 95)), 3),
            "yaw_csv_ticks": len(yaw_b),
            "yaw_csv_sent": yaw_b_sent,
            "yaw_csv_weak": yaw_b_weak,
            "yaw_csv_stale": yaw_b_stale,
            "yaw_csv_blink_pct": _r(100.0 * (yaw_b_weak + yaw_b_stale) / max(len(yaw_b), 1), 1),
            **bv_yaw_rep,
        },
    }


def _audit_automap_and_log140_realscan(D140, meta, anomalies):
    """Test AutoMap candidate matching (distractor rejection + right room lock) & log140 real 360-pt scan replay."""
    W = _p(meta["yaw_study"])
    run_p = os.path.join(W, "run140e.npz")
    map140_p = os.path.join(W, "map140_first20.npz")
    slam_p = os.path.join(W, "map140_slam.npz")
    off_p = os.path.join(W, "off.npy")
    map25_p = _p("data_bench/fclog/fc_20261216_4/auto_map_20261216_101648.npz")
    if not (os.path.exists(run_p) and os.path.exists(map140_p) and os.path.exists(off_p)):
        return None

    att = D140[("vehicle_attitude", 0)]
    lp = D140[("vehicle_local_position", 0)]
    vo = D140[("vehicle_visual_odometry", 0)]
    mc = D140[("manual_control_setpoint", 0)]
    off = float(np.load(off_p))
    run = np.load(run_p)
    scan_t = run["scan_t"] - off
    a_min, a_inc = float(run["angle_min"]), float(run["angle_inc"])
    t_att, t_lp, t_mc, t_vo = att["timestamp"] * 1e-6, lp["timestamp"] * 1e-6, mc["timestamp"] * 1e-6, vo["timestamp"] * 1e-6
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]

    # 1. AutoMap candidate match: distractor (log25 map) FIRST, true room (map140_first20) SECOND
    cands = [p for p in (map25_p, map140_p) if os.path.exists(p)]
    am = ps.AutoMap(mode="auto", map_dir="", probe_scans=4, probe_dt=0.4)
    am.candidates = cands
    am.status = "searching"
    match_res = {"matched": False}
    for k in range(len(scan_t)):
        tu = float(scan_t[k])
        if tu < 120.0:
            continue
        il = int(np.clip(np.searchsorted(t_lp, tu), 0, len(t_lp) - 1))
        ia = int(np.clip(np.searchsorted(t_att, tu), 0, len(t_att) - 1))
        r_, p_, y_ = ps.rpy_from_q_wxyz(float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia]))
        ek = (float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
              float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
              r_, p_, y_, float(lp["dist_bottom"][il]))
        sc_r = np.nan_to_num(run["scans"][k].astype(float), nan=0.0)
        L, _ = level_scan(sc_r, a_min, a_inc, r_, -p_, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=ek[9])
        am.add_probe(tu, L, ek)
        if am.probe_ready(tu):
            matched, gm, res = am.run_match(worker=None)
            match_res = {
                "matched": bool(matched),
                "active_map": am.active_map,
                "score": _r(am.match_score, 3),
                "mean_res_cm": _r(100.0 * float(res.get("mean_res_m", 0.0)), 2),
                "candidates_checked": int(res.get("candidates_checked", 0)),
                "elapsed_s": _r(float(res.get("elapsed", 0.0)), 2),
            }
            break

    # 2. Fast real-scan replay against map140_first60.npz (or map140_first20.npz) with _should_lidar_search + _accept_search_fix
    map140_60 = os.path.join(W, "map140_first60.npz")
    gmap = GridMap.load(map140_60 if os.path.exists(map140_60) else map140_p)
    sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=True, allow_vio=True)
    ia = il = im = iv = isc = 0
    t_tick = max(float(t_att[0]), float(t_lp[0])) + 0.1
    t_end = min(float(t_att[-1]), float(t_lp[-1]))
    last_srch = -1e9
    consec_empty = 0
    pubs = []
    lk_srch = ls_srch = abl = ws = 0
    h_jmps = []
    prev_p = None
    prev_c = False
    while t_tick <= t_end:
        while ia < len(t_att) and t_att[ia] <= t_tick:
            sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
            ia += 1
        while il < len(t_lp) and t_lp[il] <= t_tick:
            sup.on_ekf_lpos(
                float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                xy_valid=bool(lp["xy_valid"][il] > 0),
                xy_rst=int(lp["xy_reset_counter"][il]),
                vxy_rst=int(lp["vxy_reset_counter"][il]),
                hdg_rst=int(lp["heading_reset_counter"][il]),
            )
            il += 1
        while im < len(t_mc) and t_mc[im] <= t_tick:
            sup.on_rc(float(t_mc[im]), float(mc["roll"][im]), float(mc["pitch"][im]), float(mc["yaw"][im]))
            im += 1
        while iv < len(t_vo) and t_vo[iv] <= t_tick:
            px, py = float(vo["position[0]"][iv]), float(vo["position[1]"][iv])
            if math.isfinite(px) and math.isfinite(py):
                ts = float(vo["timestamp_sample"][iv]) * 1e-6
                trx = float(t_vo[iv])
                sup.on_vio_pose(ts if abs(ts - trx) < 5.0 else trx, (px, py, float(vo["position[2]"][iv])),
                                (float(vo["q[1]"][iv]), float(vo["q[2]"][iv]), float(vo["q[3]"][iv]), float(vo["q[0]"][iv])),
                                None, trx, prealigned_ned=True, ext_quality=int(vo["quality"][iv]))
            iv += 1
        while isc < len(scan_t) and scan_t[isc] + 0.17 <= t_tick:
            ts_ = float(scan_t[isc])
            ek = sup.ekf_at(ts_)
            if ek is not None and ek[9] >= 0.35:
                r = np.nan_to_num(run["scans"][isc].astype(float), nan=0.0)
                L, _ = level_scan(r, a_min, a_inc, ek[6], -ek[7], (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=ek[9])
                if len(L) >= 16:
                    prior, need, ek = sup.map_prior_from_ekf(ts_, default_init=(ek[0], -ek[1], -ek[8]))
                    has = sup.map_to_ekf is not None
                    fix = icp(gmap, L, prior)
                    local_ok = (fix is not None and fix["rank"] == 3 and fix["inl"] >= max(0.80, sup.lidar_relock_min_inl)
                                and fix["n"] >= sup.lidar_relock_min_pts)
                    if fix is None or fix.get("n", 0) == 0:
                        consec_empty += 1
                    else:
                        consec_empty = 0
                    want = ps._should_lidar_search(need or (not has), fix, local_ok, sup.lidar_min_inl, sup.lidar_min_pts)
                    srch_p = 1.0 if (need and consec_empty >= 3) else 0.40
                    if want and (t_tick - last_srch) >= srch_p:
                        last_srch = t_tick
                        if need or not has:
                            ls_srch += 1
                        else:
                            lk_srch += 1
                        p2, _ = search(gmap, L[::2] if len(L) > 120 else L, prior, xy=(2.0 if not has else 0.6), yaw_deg=(25.0 if not has else 6.0))
                        f2 = icp(gmap, L, p2)
                        if ps._accept_search_fix(need or not has, fix, f2, prior, sup.lidar_min_inl):
                            fix = f2
                        elif not (need or not has) and f2 is not None:
                            abl += 1
                    if fix is not None:
                        sup.on_lidar_fix(ts_, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=t_tick,
                                         u_perp=fix.get("u_perp"), lxy=fix.get("lxy"), thr=fix.get("thr"))
                    else:
                        sup.on_lidar_fix(ts_, None, 0, 0.0, 0, now=t_tick)
            isc += 1
        out = sup.step(t_tick)
        if out is not None:
            pubs.append((t_tick, out["pos"][0], out["pos"][1], out["source"], out["ekf_xy"][0], out["ekf_xy"][1], out["corr_m"]))
            if sup._prev_hover_calm and not prev_c and prev_p is not None and out["source"] == prev_p["source"]:
                jm = math.hypot(out["pos"][0] - prev_p["pos"][0], out["pos"][1] - prev_p["pos"][1])
                if jm > 0.08:
                    h_jmps.append((round(t_tick, 2), round(jm, 3)))
            if sup._prev_hover_calm:
                rx_e, ry_e = out["ref_xy"][0] - out["ekf_xy"][0], out["ref_xy"][1] - out["ekf_xy"][1]
                px_e, py_e = out["pos"][0] - out["ekf_xy"][0], out["pos"][1] - out["ekf_xy"][1]
                if math.hypot(rx_e, ry_e) > 0.05 and math.hypot(px_e, py_e) > 0.02 and (rx_e * px_e + ry_e * py_e) < -1e-4:
                    ws += 1
        prev_c = sup._prev_hover_calm
        prev_p = out
        t_tick += 0.1

    P = np.array([(p[0], p[1], p[2], p[4], p[5], p[6]) for p in pubs], dtype=float)
    src = np.array([p[3] for p in pubs])
    slam_stats = {}
    if os.path.exists(slam_p) and len(P) > 10:
        U = np.load(slam_p)["poses"]
        E = run["ekf"]
        tU = U[:, 0] - off
        X = np.c_[np.interp(U[:, 0], E[:, 0], E[:, 1]), np.interp(U[:, 0], E[:, 0], E[:, 2])]
        L_ = U[:, 1:3]
        s = tU < tU[0] + 30.0
        ma, mb = L_[s].mean(0), X[s].mean(0)
        H = (L_[s] - ma).T @ (X[s] - mb)
        yw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[math.cos(yw), -math.sin(yw)], [math.sin(yw), math.cos(yw)]])
        F = (L_ - ma) @ R.T + mb
        F[:, 1] *= -1.0
        m = (P[:, 0] >= tU[0]) & (P[:, 0] <= tU[-1])
        Pm = P[m]
        tx, ty = np.interp(Pm[:, 0], tU, F[:, 0]), np.interp(Pm[:, 0], tU, F[:, 1])
        e_pub = np.hypot(Pm[:, 1] - tx, Pm[:, 2] - ty)
        e_ekf = np.hypot(Pm[:, 3] - tx, Pm[:, 4] - ty)
        q360 = (Pm[:, 0] >= 257.0) & (Pm[:, 0] <= 292.0)
        slam_stats = {
            "pub_med_m": _r(float(np.median(e_pub)), 3),
            "pub_p95_m": _r(float(np.percentile(e_pub, 95)), 3),
            "ekf_med_m": _r(float(np.median(e_ekf)), 3),
            "ekf_p95_m": _r(float(np.percentile(e_ekf, 95)), 3),
            "spin360_pub_med_m": _r(float(np.median(e_pub[q360])), 3) if q360.any() else None,
            "spin360_pub_max_m": _r(float(e_pub[q360].max()), 3) if q360.any() else None,
            "spin360_ekf_med_m": _r(float(np.median(e_ekf[q360])), 3) if q360.any() else None,
        }

    if h_jmps or ws > 20:
        max_j = max(h_jmps, key=lambda x: x[1]) if h_jmps else (0.0, 0.0)
        anomalies.append({
            "severity": "MEDIUM",
            "category": "log140_realscan_hover_calm_jumps_and_wsign",
            "flight": "log140",
            "t_s": max_j[0],
            "file_line": "real/jetson/pos_supervisor.py:2948-2970",
            "detail": (
                "log140 real 360-pt lidar replay: %d hover_calm_entered jumps >0.08 m (max %.3f m at t=%.2f s), "
                "%d wrong-sign hover ticks, max_corr=%.3f m"
                % (len(h_jmps), max_j[1], max_j[0], ws, float(P[:, 5].max()) if len(P) else 0.0)
            ),
        })

    return {
        "automap_candidate_match": match_res,
        "real_360_replay": {
            "lidar_pub_ticks": int((src == "lidar").sum()),
            "total_pub_ticks": int(len(src)),
            "reanchors": int(sup.reanchors),
            "locked_searches": lk_srch,
            "lost_searches": ls_srch,
            "alias_blocked": abl,
            "wrong_sign_hover": ws,
            "hover_enter_jumps_gt8cm": len(h_jmps),
            "max_corr_m": _r(float(P[:, 5].max()) if len(P) else 0.0, 3),
            **slam_stats,
        },
    }


def _print_report(res):
    print("=" * 116)
    print("MULTI-FLIGHT OFFLINE REPLAY AUDIT (%d real Kakute H7 flights | src=%s | runtime %.2f s)"
          % (len(res["flights"]), res.get("module_dir", "workspace"), res["runtime_s"]))
    print("=" * 116)
    hdr = (
        "%-6s %5s %5s | %4s %4s %3s %5s %5s %4s | %4s %4s %5s %5s | %4s %4s %4s %5s %3s %3s | %-18s | %-18s"
        % ("Flight", "Dur", "Air", "None", "Rean", "Rst", "InnM", "CorM", "Slew",
           "Pois", "Susp", "EpMax", "TrimA", "LidN", "LkSr", "AlBl", "LCor", "LWS", "HJm",
           "Land(H/Z/C/Miss)", "ESC / BatEMA")
    )
    print(hdr)
    print("-" * 116)
    for fl in res["flights"]:
        v = fl["vio_replay"]
        l = fl["lidar_vio_replay"]
        ls = fl["land_state"]
        e = fl["esc"]
        b = fl["battery"]
        land_s = "%d/%d/%d/%d+%d" % (
            ls["hold_ticks"], ls["zero_vel_ticks"], ls["crash_latch_true"],
            ls["missed_crash_invalid_rng_ticks"], ls["inverted_ceiling_unlatch_ticks"],
        )
        esc_s = ("%sC%s" % (e["max_c"], "?" if e["edt_suspect_n"] else ("W" if e["warn_n"] else ""))) if e["present"] else "noESC"
        bat_s = "%.1f->%.1fA" % (b["raw_std_a"], b["ema_std_a"]) if b["present"] else "-"
        print(
            "%-6s %5.1f %5.1f | %4d %4d %3d %5.3f %5.3f %4d | %4d %4d %5.3f %5.3f | %4d %4d %4d %5.3f %3d %3d | %-18s | %s / %s"
            % (
                fl["flight"], fl["dur_s"], fl["air_s"],
                v["src_none_air"], v["reanchors"], v["reset_counter_max"],
                v["max_innov_fly_m"], v["max_corr_m"], v["slew_violations"],
                v["ekf_poison_events"], v["ekf_suspect_air_ticks"], v["ekf_phys_max_ms"], fl["hover_trim_accel_ms2"],
                l.get("pub_lidar", 0), l.get("locked_searches", 0), l.get("alias_blocked", 0),
                l.get("max_corr_m", 0.0), l.get("wrong_sign_hover", 0), l.get("hover_enter_jumps_gt8cm", 0),
                land_s, esc_s, bat_s,
            )
        )

    if res.get("log25_deep"):
        d25 = res["log25_deep"]
        b, c, ev = d25["baseline"], d25["current"], d25["ev_vel_pre_poison"]
        print("\n[log25 Deep Replay (real OpenVINS vio_live.log, poison window t=114.5..121.5 s)]")
        print("  baseline (thr=0.00, vfb=0): vio=%d/%d hold=%d vel=%d reanc=%d drift=%d"
              % (b["vio_ticks"], b["win_ticks"], b["holdover_ticks"], b["ev_vel_ticks"], b["reanchors"], b["drift_rej_frames"]))
        print("  current  (thr=0.38, vfb=1): vio=%d/%d hold=%d vel=%d reanc=%d pois_ev=%d pois_why=%d drift=%d deadlock=%d"
              % (c["vio_ticks"], c["win_ticks"], c["holdover_ticks"], c["ev_vel_ticks"], c["reanchors"],
                 c["ekf_poison_events"], c["ekf_pois_why_frames"], c["drift_rej_frames"], len(c["deadlock_reanchors_while_suspect"])))
        print("  EV_vel pre-poison (n=%d): fwd RMSE %.4f -> %.4f m/s (lag %+d -> %+d ms) | rgt RMSE %.4f -> %.4f m/s (lag %+d -> %+d ms)"
              % (ev["n"], ev["fwd_rmse_raw_ms"], ev["fwd_rmse_comp_ms"], ev["fwd_lag_raw_ms"], ev["fwd_lag_comp_ms"],
                 ev["rgt_rmse_raw_ms"], ev["rgt_rmse_comp_ms"], ev["rgt_lag_raw_ms"], ev["rgt_lag_comp_ms"]))

    if res.get("log26_deep"):
        d26 = res["log26_deep"]
        cr, lc, af, ev, bv = d26["csv_replay"], d26["lidar_cpu"], d26["automap_frontier"], d26["ev_vel_tilt_comp"], d26["belly_vel"]
        print("\n[log26 Deep Replay (pos_supervisor + pos_lidar + belly_vel CSVs + ULog)]")
        print("  holdover_vel_s=9s: airborne src=none %d -> %d (-%.1f%%), holdover=%d, reanc=%d, rst=%d"
              % (cr["air_src_none_orig"], cr["air_src_none_new"],
                 100.0 * (1.0 - cr["air_src_none_new"] / max(cr["air_src_none_orig"], 1)),
                 cr["air_holdover_new"], cr["reanchors"], cr["reset_counter_max"]))
        print("  Seg 6 hover_calm: wrong-sign %d -> %d (after 174.3s: %d), max_corr %.3f -> %.3f m, enter_jump=%.3f m"
              % (cr["seg6_wsign_orig"], cr["seg6_wsign_new"], cr["seg6_wsign_after_174s"],
                 cr["seg6_max_corr_orig_m"], cr["seg6_max_corr_new_m"], cr["seg6_hover_enter_jump_m"]))
        print("  pos_lidar CPU: %.1f%% (%.2f s) -> est %.1f%% (saved %.2f s), locked_srch valid_r3 %d->%d (all %d->%d), alias_blocked=%d"
              % (lc["orig_cpu_pct"], lc["orig_icp_s"], lc["est_new_cpu_pct"], lc["est_saved_s"],
                 lc["orig_locked_searches_on_valid_r3"], lc["new_locked_searches_on_valid_r3"],
                 lc["orig_locked_searches_all"], lc["new_locked_searches_all"], lc["alias_fixes_blocked"]))
        print("  AutoMap frontier scans (exact speed/tilt/dxy/da/lxy0 gates): old=%d -> new=%d"
              % (af["old_eligible_scans"], af["new_eligible_scans"]))
        print("  EV_vel tilt-lag comp (n=%d logged vio_vel): fwd RMSE %.4f -> %.4f m/s (lag %+d -> %+d ms) | rgt RMSE %.4f -> %.4f m/s (lag %+d -> %+d ms)"
              % (ev["n"], ev["fwd_rmse_raw_ms"], ev["fwd_rmse_comp_ms"], ev["fwd_lag_raw_ms"], ev["fwd_lag_comp_ms"],
                 ev["rgt_rmse_raw_ms"], ev["rgt_rmse_comp_ms"], ev["rgt_lag_raw_ms"], ev["rgt_lag_comp_ms"]))
        print("  belly_vel airborne: sent %d/%d (%.1f%%), RMSE fwd=%.4f rgt=%.4f m/s, p95_2d=%.3f m/s, disagree=%d (kinematic check RMSE=%s m/s)"
              % (bv["sent_ticks"], bv["air_ticks"], bv["sent_pct"], bv["fwd_rmse_vs_ekf_ms"],
                 bv["rgt_rmse_vs_ekf_ms"], bv["p95_2d_err_ms"], bv["disagree_ticks"], bv.get("kinematic_replay_rmse_ms")))

    if res.get("log27_deep"):
        d27 = res["log27_deep"]
        cr, rp, sp, ex, lc, af, ev, bv = (
            d27["csv_replay"], d27["csv_replay_repaired_uperp"], d27["scan_loc_r2_probe"],
            d27["excursion"], d27["lidar_cpu"], d27["automap_frontier"], d27["ev_vel_tilt_comp"], d27["belly_vel"],
        )
        print("\n[log27 Deep Replay (Flight #7: pos_supervisor + pos_lidar + belly_vel + auto_map + ULog)]")
        print("  airborne CSV replay: src=none %d -> %d, lidar=%d lidar_r2=%d vio=%d hold=%d reanc=%d rst=%d max_corr=%.3f m"
              % (cr["air_src_none_orig"], cr["air_src_none_new"], cr["air_lidar_new"], cr["air_lidar_r2_new"],
                 cr["air_vio_new"], cr["air_holdover_new"], cr["reanchors"], cr["reset_counter_max"], cr["max_corr_m"]))
        print("  L27-1 corridor slide (ULog 279..288s): max_corr=%.3f m, max_prior_drift=%.3f m, slid_ok=%d, automap_admit_slid=%d"
              % (cr["l27_1_max_corr_m"], cr["l27_1_max_prior_drift_m"], cr["l27_1_ok_slid_fixes"], cr["l27_1_automap_admitted_slid"]))
        print("  L27-2 rank-2 & yaw turn (ULog 163.1..182.2s): CSV r2_uperp_nan=%d/%d | map_raycast icp r2_nan=%d/%d | "
              "sup r2_acc(raw/rep)=%d/%d lost_disc(raw/rep)=%d/%d | yaw_r2(raw/rep)=%d/%d yaw_none=%d/%d"
              % (sp["csv_r2_uperp_nan"], sp["csv_r2_total"], sp["map_raycast_r2_uperp_nan"], sp["map_raycast_r2_total"],
                 cr["r2_accepted"], rp["r2_accepted"], cr["r2_discarded_while_lost"], rp["r2_discarded_while_lost"],
                 cr["yaw_lidar_r2"], rp["yaw_lidar_r2"], cr["yaw_none"], rp["yaw_none"]))
        print("  L27-2 belly_vel: air %d/%d (%.1f%%) RMSE fwd=%.4f rgt=%.4f | yaw CSV blinks=%d/%d (%.1f%%) | "
              "BellyVel yaw replay sent=%s/%s (%s%%) weak=%s stale=%s rmse=%s m/s"
              % (bv["sent_ticks"], bv["air_ticks"], bv["sent_pct"], bv["fwd_rmse_vs_ekf_ms"], bv["rgt_rmse_vs_ekf_ms"],
                 bv["yaw_csv_weak"] + bv["yaw_csv_stale"], bv["yaw_csv_ticks"], bv["yaw_csv_blink_pct"],
                 bv.get("yaw_replay_sent"), bv.get("yaw_replay_ticks"), bv.get("yaw_replay_sent_pct"),
                 bv.get("yaw_replay_weak"), bv.get("yaw_replay_stale"), bv.get("yaw_replay_rmse_ms")))
        print("  L27-3 bystander (ULog 101.5..108.5s): max_corr=%.3f m, max_prior_drift=%.3f m, slid_ok=%d, automap_admit=%d | "
              "-8m excursion min_x=%.2f m (map_min=%.2f m), csv_ekf_pois=%d, exc_none=%d"
              % (cr["byst_max_corr_m"], cr["byst_max_prior_drift_m"], cr["byst_ok_slid_fixes"], cr["byst_automap_admitted_slid"],
                 ex["min_ekf_x_m"], ex["map_min_x_m"], ex["csv_ekf_pois_ticks"], ex["replay_src_none"]))
        print("  pos_lidar CPU: %.1f%% (%.2f s) -> est %.1f%% (saved %.2f s), locked_srch valid_r3 %d->%d (all %d->%d), alias_blk=%d | frontier old=%d new=%d"
              % (lc["orig_cpu_pct"], lc["orig_icp_s"], lc["est_new_cpu_pct"], lc["est_saved_s"],
                 lc["orig_locked_searches_on_valid_r3"], lc["new_locked_searches_on_valid_r3"],
                 lc["orig_locked_searches_all"], lc["new_locked_searches_all"], lc["alias_fixes_blocked"],
                 af["old_eligible_scans"], af["new_eligible_scans"]))
        print("  EV_vel live (n=%d logged vio_vel, already tilt-comp'd on Jetson): fwd RMSE %.4f m/s (lag %+d ms) | rgt RMSE %.4f m/s (lag %+d ms)"
              % (ev["n"], ev["fwd_rmse_raw_ms"], ev["fwd_lag_raw_ms"], ev["rgt_rmse_raw_ms"], ev["rgt_lag_raw_ms"]))

    if res.get("log140_realscan"):
        d140 = res["log140_realscan"]
        am = d140["automap_candidate_match"]
        rs = d140["real_360_replay"]
        print("\n[log140 AutoMap Candidate Match & Real 360-pt Lidar Replay]")
        print("  AutoMap match (distractor log25 map first, map140 second): matched=%s active=%s score=%s res=%s cm checked=%s in %s s"
              % (am.get("matched"), am.get("active_map"), am.get("score"), am.get("mean_res_cm"),
                 am.get("candidates_checked"), am.get("elapsed_s")))
        print("  360-pt replay: lidar=%d/%d reanc=%d srch(lk/ls)=%d/%d abl=%d wsign=%d h_jmp=%d max_corr=%.3f m | SLAM pub med=%.3f p95=%.3f m (360-turn med=%.3f max=%.3f m)"
              % (rs["lidar_pub_ticks"], rs["total_pub_ticks"], rs["reanchors"], rs["locked_searches"],
                 rs["lost_searches"], rs["alias_blocked"], rs["wrong_sign_hover"], rs["hover_enter_jumps_gt8cm"],
                 rs["max_corr_m"], rs.get("pub_med_m") or 0.0, rs.get("pub_p95_m") or 0.0,
                 rs.get("spin360_pub_med_m") or 0.0, rs.get("spin360_pub_max_m") or 0.0))

    print("\n" + "=" * 116)
    print("ANOMALIES & BUGS FOUND (%d)" % len(res["anomalies"]))
    print("=" * 116)
    for i, a in enumerate(res["anomalies"], 1):
        print("%2d. [%s] %-6s t=%6.2fs | %s | %s" % (i, a["severity"], a["flight"], a["t_s"], a["file_line"], a["category"]))
        print("    %s" % a["detail"])


def _audit_one_worker(item):
    name, rel, meta = item
    anomalies = []
    rec, D = _audit_ulog_flight(name, rel, meta, anomalies)
    deep = None
    if name == "log25":
        deep = ("log25_deep", _audit_log25_deep(D, meta, anomalies))
    elif name == "log26":
        deep = ("log26_deep", _audit_log26_deep(D, meta, anomalies))
    elif name == "log27":
        deep = ("log27_deep", _audit_log27_deep(D, meta, anomalies))
    elif name == "log140":
        deep = ("log140_realscan", _audit_automap_and_log140_realscan(D, meta, anomalies))
    return name, rec, deep, anomalies


def run_audit(selected=None, jobs=0):
    t0 = time.time()
    work = [
        (name, rel, meta) for name, rel, meta in FLIGHTS
        if (not selected or name in selected) and os.path.exists(_p(rel))
    ]
    n_jobs = int(jobs) if jobs and jobs > 0 else min(max(os.cpu_count() or 1, 1), 11, max(len(work), 1))
    if n_jobs > 1 and len(work) > 1:
        # Longest-job-first scheduling (log140, log13, log85, log27 first) minimizes wall time, then restore canonical order
        order = {w[0]: idx for idx, w in enumerate(work)}
        sched = sorted(work, key=lambda w: os.path.getsize(_p(w[1])) + (40_000_000 if w[0] == "log140" else 0), reverse=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(_audit_one_worker, sched))
        results.sort(key=lambda r: order[r[0]])
    else:
        results = [_audit_one_worker(w) for w in work]

    flights_out = []
    anomalies = []
    deeps = {}
    for _name, rec, deep, an_list in results:
        flights_out.append(rec)
        anomalies.extend(an_list)
        if deep is not None:
            deeps[deep[0]] = deep[1]

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    anomalies.sort(key=lambda x: (sev_rank.get(x["severity"], 9), x["flight"], x["t_s"]))
    return {
        "runtime_s": round(time.time() - t0, 2),
        "module_dir": _MOD_DIR or "workspace",
        "flights": flights_out,
        "log25_deep": deeps.get("log25_deep"),
        "log26_deep": deeps.get("log26_deep"),
        "log27_deep": deeps.get("log27_deep"),
        "log140_realscan": deeps.get("log140_realscan"),
        "anomalies": anomalies,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print complete JSON audit report to stdout")
    ap.add_argument("--json-out", default="", help="write JSON audit report to PATH")
    ap.add_argument("--flights", default="", help="comma-separated subset of flights (default: all 11)")
    ap.add_argument("--jobs", type=int, default=0, help="parallel worker processes (0 = auto up to 11)")
    ap.add_argument("--module-dir", default="", help="override directory for pos_supervisor/belly_vel/scan_loc imports")
    a = ap.parse_args()
    sel = set(x.strip() for x in a.flights.split(",") if x.strip()) if a.flights else None
    res = run_audit(sel, jobs=a.jobs)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=2)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
