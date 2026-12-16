#!/usr/bin/env python3
"""Post-flight health report combining a PX4 ULog (.ulg) and an optional console.jsonl.

Usage:
  python3 real/laptop/flight_report.py <log.ulg> [--console <console.jsonl>] [--json]

Designed for Kakute H7 + PX4 v1.18 + Jetson VIO/lidar/belly-vel flights. Checks the failure modes
seen in the 2026-12-14..15 flights:
  - EV/VIO stream gaps (>200 ms, >400 ms), NaN outages, and EKF2 resets
  - SelfMap build stalls, lidar<->VIO re-anchor churn, and belly-vel weak-tracking while moving
  - Obstacle_distance rate, gaps >300 ms, and closest point
  - Motor saturation, asymmetric cutout / impact signatures, torque trim, IMU clipping
  - Battery sag curve, per-cell minimum, and BAT1_A_PER_V scale sanity
  - ESC telemetry with AM32 Issue #376 EDT voltage-vs-FC-voltage ADC drift discrimination
  - FC CPU load (med/p95/max) and redundant IMU_GYRO_DNF_EN=3 + IMU_GYRO_FFT_EN=1 detection
  - Console poll stalls, link RTT, and Jetson clock skew
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from pyulog import ULog


NAV_NAMES = {
    0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "MISSION", 4: "LOITER",
    5: "RTL", 14: "OFFBOARD", 15: "STAB", 17: "TAKEOFF", 18: "LAND",
    19: "DESCEND", 20: "TERMINATION",
}


def _topic(topics, name, i=0):
    return topics.get((name, i))


def _ts(d):
    return d["timestamp"] / 1e6


def _air_windows(u, land):
    air = []
    if land is None:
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


def _mask(tt, air, margin=0.0):
    if not air:
        return np.ones(len(tt), bool)
    m = np.zeros(len(tt), bool)
    for a, b in air:
        if b - a > 2.0 * margin:
            m |= (tt > a + margin) & (tt < b - margin)
        else:
            m |= (tt >= a) & (tt <= b)
    return m


def _quat_roll_pitch_deg(q0, q1, q2, q3):
    r = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
    p = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    return np.degrees(r), np.degrees(p)


def analyze_ulog(path):
    u = ULog(path)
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

    air = _air_windows(u, land)
    air_s = round(sum(b - a for a, b in air), 2)
    dur_s = round((u.last_timestamp - u.start_timestamp) / 1e6, 2)
    dropouts = {"count": len(u.dropouts), "total_ms": int(sum(d.duration for d in u.dropouts))}

    nav_states = []
    if st is not None:
        m_st = _mask(_ts(st), air, 0.0)
        for s in sorted(set(st["nav_state"][m_st].tolist())):
            nav_states.append(NAV_NAMES.get(int(s), str(int(s))))

    out = {
        "file": os.path.basename(path),
        "path": os.path.abspath(path),
        "duration_s": dur_s,
        "airborne_s": air_s,
        "airborne_windows_s": [[round(a, 2), round(b, 2)] for a, b in air],
        "nav_states": nav_states,
        "dropouts": dropouts,
        "params": {k: params[k] for k in (
            "COM_OF_LOSS_T", "COM_OBL_RC_ACT", "MAN_OVERRIDE_SPD", "CP_DIST",
            "MPC_XY_VEL_MAX", "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN",
            "EKF2_HGT_REF", "EKF2_RNG_CTRL", "EKF2_BARO_CTRL",
            "IMU_GYRO_DNF_EN", "IMU_GYRO_FFT_EN", "DSHOT_BIDIR_EDT",
            "BAT1_N_CELLS", "BAT1_A_PER_V", "BAT1_CAPACITY",
        ) if k in params},
    }

    # --- EKF2 resets & height hold ---
    ekf = {"resets": {}, "reset_events": []}
    if lp is not None:
        tl = _ts(lp)
        ml = _mask(tl, air, 0.0)
        idx = np.where(ml)[0]
        if len(idx) > 1:
            for cnt_k, lbl, mag_fn in (
                ("xy_reset_counter", "xy", lambda k: round(float(np.hypot(lp["delta_xy[0]"][k], lp["delta_xy[1]"][k])), 3)),
                ("vxy_reset_counter", "vxy", lambda k: round(float(np.hypot(lp["delta_vxy[0]"][k], lp["delta_vxy[1]"][k])), 3)),
                ("z_reset_counter", "z", lambda k: round(float(lp["delta_z"][k]), 3)),
                ("vz_reset_counter", "vz", lambda k: round(float(lp["delta_vz"][k]), 3)),
                ("heading_reset_counter", "hdg", lambda k: round(float(np.degrees(lp["delta_heading"][k])), 2)),
            ):
                if cnt_k not in lp:
                    continue
                steps = np.where(np.diff(lp[cnt_k][idx]) != 0)[0]
                ekf["resets"][lbl] = int(len(steps))
                for s_i in steps:
                    kk = int(idx[s_i + 1])
                    ekf["reset_events"].append({
                        "type": lbl, "t_s": round(float(tl[kk]), 2), "delta": mag_fn(kk),
                    })
        if ds is not None and len(ds["timestamp"]) > 2 and ml.any():
            dr = np.interp(tl[ml], _ts(ds), ds["current_distance"])
            err = np.abs(lp["dist_bottom"][ml] - dr)
            ekf["hagl_vs_rng_med_m"] = round(float(np.median(err)), 4)
            ekf["hagl_vs_rng_p95_m"] = round(float(np.percentile(err, 95)), 4)
        if ad is not None and ds is not None and len(ds["timestamp"]) > 2:
            ta = _ts(ad)
            ma = _mask(ta, air, 2.0)
            if ma.sum() >= 10:
                rr = np.interp(ta[ma], _ts(ds), ds["current_distance"])
                diff = ad["baro_alt_meter"][ma] - rr
                n_e = min(50, int(ma.sum()))
                ekf["baro_drift_m"] = round(float(diff[-n_e:].mean() - diff[:n_e].mean()), 3)
    out["ekf"] = ekf

    # --- EV / VIO ---
    ev_info = {}
    if ev is not None:
        tev = _ts(ev)
        mev = _mask(tev, air, 0.0)
        if mev.sum() > 2:
            tsub = tev[mev]
            dt = np.diff(tsub)
            gaps_400 = [
                {"t_s": round(float(tsub[i]), 2), "gap_ms": round(float(1e3 * dt[i]), 1)}
                for i in np.where(dt > 0.40)[0]
            ]
            pos_nan = np.isnan(ev["position[0]"][mev]) | np.isnan(ev["position[1]"][mev])
            vel_nan = np.isnan(ev["velocity[0]"][mev]) | np.isnan(ev["velocity[1]"][mev])
            ev_info = {
                "hz": round(float(1.0 / max(np.median(dt), 1e-6)), 2),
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
            if a is None:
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
            trf = tr[np.isfinite(tr)]
            aids[key] = {
                "fused_pct": round(float(100.0 * a["fused"][ma].mean()), 2),
                "rejected_pct": round(float(100.0 * a["innovation_rejected"][ma].mean()), 2),
                "innov_p95": round(float(np.percentile(inn[fin], 95)), 4) if fin.any() else None,
                "test_ratio_max": round(float(trf.max()), 2) if len(trf) else None,
            }
        if aids:
            ev_info["aid_src"] = aids
    out["ev"] = ev_info

    # --- Obstacles ---
    obs_info = {}
    if obs is not None:
        tobs = _ts(obs)
        mobs = _mask(tobs, air, 0.0)
        if mobs.sum() > 2:
            to = tobs[mobs]
            dto = np.diff(to)
            dcols = [obs["distances[%d]" % j][mobs] for j in range(72) if ("distances[%d]" % j) in obs]
            min_cm = None
            if dcols:
                mat = np.vstack(dcols)
                valid = (mat >= obs["min_distance"][mobs][None, :]) & (mat < obs["max_distance"][mobs][None, :]) & (mat < 65535)
                if valid.any():
                    min_cm = int(mat[valid].min())
            obs_info = {
                "hz": round(float(1.0 / max(np.median(dto), 1e-6)), 2),
                "gaps_gt_300ms": int(np.sum(dto > 0.30)),
                "max_gap_ms": round(float(1e3 * dto.max()), 1),
                "min_cm": min_cm,
            }
    out["obstacles"] = obs_info

    # --- Motors, IMU clipping, crash/impact signatures ---
    ctrl = {}
    if mot is not None:
        tm = _ts(mot)
        mm = _mask(tm, air, 2.0)
        mm_full = _mask(tm, air, 0.0)
        if mm.any():
            ctrl["motors_mean"] = [round(float(np.nanmean(mot["control[%d]" % i][mm])), 3) for i in range(4)]
            ctrl["motors_p99"] = [round(float(np.nanpercentile(mot["control[%d]" % i][mm], 99)), 3) for i in range(4)]
        if mm_full.any():
            ctrl["motors_max"] = [round(float(np.nanmax(mot["control[%d]" % i][mm_full])), 3) for i in range(4)]
            m_mat = np.vstack([mot["control[%d]" % i][mm_full] for i in range(4)])
            sat_hi = np.nanmax(m_mat, axis=0) >= 0.98
            sat_lo = np.nanmin(m_mat, axis=0) <= 0.02
            ctrl["asymmetric_sat_samples"] = int(np.sum(sat_hi & sat_lo))
    if tq is not None:
        mt = _mask(_ts(tq), air, 2.0)
        if mt.any():
            ctrl["torque_mean_xyz"] = [round(float(tq["xyz[%d]" % i][mt].mean()), 4) for i in range(3)]
    if cas is not None:
        mc = _mask(_ts(cas), air, 0.0)
        if mc.any():
            ctrl["torque_unachieved_pct"] = round(float(100.0 * (1.0 - cas["torque_setpoint_achieved"][mc].mean())), 2)
    if att is not None:
        ta = _ts(att)
        ma = _mask(ta, air, 0.0)
        if ma.any():
            r_deg, p_deg = _quat_roll_pitch_deg(*[att["q[%d]" % i][ma] for i in range(4)])
            ctrl["max_tilt_deg"] = round(float(max(np.max(np.abs(r_deg)), np.max(np.abs(p_deg)))), 1)
    clips = {}
    for i in (0, 1):
        s = _topic(T, "vehicle_imu_status", i)
        if s is not None:
            clips["imu%d" % i] = [int(s["accel_clipping[%d]" % a][-1]) for a in range(3)]
    ctrl["imu_accel_clipping"] = clips
    out["control"] = ctrl

    # --- Battery ---
    bat_info = {}
    if bat is not None:
        tb = _ts(bat)
        mb = _mask(tb, air, 2.0)
        mb_full = _mask(tb, air, 0.0)
        n_cells = int(params.get("BAT1_N_CELLS", 4) or 4)
        a_per_v = float(params.get("BAT1_A_PER_V", 0.0) or 0.0)
        bat_info["n_cells"] = n_cells
        bat_info["bat1_a_per_v"] = round(a_per_v, 3)
        if air:
            pre = tb < air[0][0] - 1.0
            if pre.any():
                bat_info["pre_arm_v"] = round(float(np.nanmedian(bat["voltage_v"][pre])), 2)
        if mb_full.any():
            v_f = bat["voltage_v"][mb_full]
            c_f = bat["current_a"][mb_full]
            bat_info["start_v"] = round(float(v_f[0]), 2)
            bat_info["end_v"] = round(float(v_f[-1]), 2)
            bat_info["min_v"] = round(float(np.nanmin(v_f)), 2)
            bat_info["min_v_per_cell"] = round(float(np.nanmin(v_f)) / max(n_cells, 1), 3)
        if mb.any():
            v_m = bat["voltage_v"][mb]
            t_m = tb[mb]
            c_m = bat["current_a"][mb]
            bat_info["hover_i_med_a"] = round(float(np.nanmedian(c_m)), 2)
            bat_info["hover_i_max_a"] = round(float(np.nanmax(c_m)), 2)
            if "discharged_mah" in bat:
                bat_info["discharged_mah"] = round(float(bat["discharged_mah"][mb][-1] - bat["discharged_mah"][mb][0]), 1)
            if len(t_m) > 10 and (t_m[-1] - t_m[0]) > 30.0:
                slope = np.polyfit(t_m - t_m[0], v_m, 1)[0] * 60.0
                bat_info["v_slope_v_per_min"] = round(float(slope), 3)
    out["battery"] = bat_info

    # --- ESC telemetry & AM32 EDT drift discrimination ---
    esc_info = {}
    if esc is not None:
        te = _ts(esc)
        me = _mask(te, air, 0.0)
        if me.any():
            bat_at_e = np.interp(te[me], _ts(bat), bat["voltage_v"]) if bat is not None else None
            per_esc = []
            max_ratio = 1.0
            min_ratio = 1.0
            max_abs_diff = 0.0
            max_t = -999.0
            corrs = []
            for idx in range(4):
                tk = "esc[%d].esc_temperature" % idx
                vk = "esc[%d].esc_voltage" % idx
                rk = "esc[%d].esc_rpm" % idx
                if tk not in esc:
                    continue
                tv = esc[tk][me]
                vv = esc[vk][me] if vk in esc else None
                rv = esc[rk][me] if rk in esc else None
                tmax_i = float(np.nanmax(tv))
                tmed_i = float(np.nanmedian(tv))
                max_t = max(max_t, tmax_i)
                rec = {"idx": idx, "temp_med_c": round(tmed_i, 1), "temp_max_c": round(tmax_i, 1)}
                if rv is not None:
                    rec["rpm_med"] = int(np.nanmedian(rv))
                    rec["rpm_max"] = int(np.nanmax(rv))
                if vv is not None and bat_at_e is not None:
                    ok = (bat_at_e > 5.0) & (vv > 1.0)
                    if ok.any():
                        rat = vv[ok] / bat_at_e[ok]
                        diff = np.abs(vv[ok] - bat_at_e[ok])
                        p95_r = float(np.nanpercentile(rat, 95))
                        p05_r = float(np.nanpercentile(rat, 5))
                        p95_d = float(np.nanpercentile(diff, 95))
                        max_ratio = max(max_ratio, p95_r)
                        min_ratio = min(min_ratio, p05_r)
                        max_abs_diff = max(max_abs_diff, p95_d)
                        rec["esc_v_med"] = round(float(np.nanmedian(vv[ok])), 2)
                        rec["v_ratio_p95"] = round(p95_r, 3)
                        if ok.sum() > 20 and np.std(rat) > 1e-4 and np.std(tv[ok]) > 0.5:
                            c = float(np.corrcoef(rat, tv[ok])[0, 1])
                            if math.isfinite(c):
                                rec["corr_vratio_temp"] = round(c, 3)
                                corrs.append(c)
                per_esc.append(rec)
            edt_suspect = (max_ratio > 1.10) or (min_ratio < 0.90) or (max_abs_diff > 1.5)
            verdict = "OK"
            if edt_suspect:
                verdict = "AM32_EDT_DRIFT_SUSPECT"
            elif max_t >= 100.0:
                verdict = "OVERHEAT_CRIT"
            elif max_t >= 90.0:
                verdict = "OVERHEAT_WARN"
            esc_info = {
                "verdict": verdict,
                "edt_suspect": edt_suspect,
                "max_temp_c": round(max_t, 1) if max_t > -900 else None,
                "v_ratio_range": [round(min_ratio, 3), round(max_ratio, 3)],
                "v_abs_diff_p95_v": round(max_abs_diff, 2),
                "corr_vratio_temp_med": round(float(np.median(corrs)), 3) if corrs else None,
                "escs": per_esc,
            }
    out["esc"] = esc_info

    # --- CPU & logged messages ---
    cpu_info = {}
    if cpu is not None:
        mcpu = _mask(_ts(cpu), air, 0.0)
        if mcpu.any():
            ld = 100.0 * cpu["load"][mcpu]
            cpu_info = {
                "load_med_pct": round(float(np.median(ld)), 1),
                "load_p95_pct": round(float(np.percentile(ld, 95)), 1),
                "load_max_pct": round(float(ld.max()), 1),
                "ram_med_pct": round(float(100.0 * np.median(cpu["ram_usage"][mcpu])), 1),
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
        if lm.log_level <= 52 and len(warn_samples) < 12:  # <= WARNING ('4' = ASCII 52)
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
                records.append(json.loads(line))
            except Exception:
                pass
    flights = [r for r in records if r.get("kind") == "flight"]
    if not flights:
        return {"file": os.path.basename(path), "flight_samples": 0}

    ts = [float(r["t"]) for r in flights if isinstance(r.get("t"), (int, float))]
    poll_dt = np.diff(ts) if len(ts) > 1 else np.array([])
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
        if isinstance(lk.get("rtt_ms"), (int, float)):
            rtts.append(float(lk["rtt_ms"]))
        if isinstance(r.get("jetson_clock_skew_s"), (int, float)):
            skews.append(float(r["jetson_clock_skew_s"]))

        d = r.get("data") or {}
        vp = d.get("vio_px4") or {}
        if isinstance(d.get("jetson_clock_s"), (int, float)) and isinstance(r.get("t"), (int, float)):
            skews.append(float(d["jetson_clock_s"]) - float(r["t"]))
        elif isinstance(vp.get("t"), (int, float)) and isinstance(r.get("t"), (int, float)):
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
        reanchor_max = max(reanchor_max, int(vp.get("reanchors") or 0))
        sm = vp.get("self_map") or {}
        map_builds_max = max(map_builds_max, int(sm.get("builds") or 0))

        bel = vp.get("belly") or {}
        bwhy = str(bel.get("why") or "")
        ev_v = vp.get("ekf_vel")
        if isinstance(ev_v, (list, tuple)) and len(ev_v) >= 2 and all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in ev_v[:2]
        ):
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
        "duration_s": round(ts[-1] - ts[0], 1) if len(ts) > 1 else 0.0,
        "poll_gaps_gt_1_5s": int(np.sum(poll_dt > 1.5)) if len(poll_dt) else 0,
        "poll_max_gap_s": round(float(poll_dt.max()), 2) if len(poll_dt) else 0.0,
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
    if ev:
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
    if obs:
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
    if ctrl.get("torque_mean_xyz") and abs(ctrl["torque_mean_xyz"][2]) > 0.025:
        add("WARN", "control", "large yaw torque trim %.4f (check motor alignment/ESC balance)" % ctrl["torque_mean_xyz"][2])

    bat = rep.get("battery") or {}
    if bat.get("min_v_per_cell") is not None:
        vpc = bat["min_v_per_cell"]
        if vpc < 3.55:
            add("WARN", "battery", "battery dipped to %.2f V (%.2f V/cell)" % (bat["min_v"], vpc))
        if rep.get("airborne_s", 0) > 10 and (bat.get("hover_i_med_a") or 99) < 12.0 and (bat.get("min_v") or 0) > 10.0:
            add("WARN", "battery", "hover current %.1f A implausibly low for 4S quad (BAT1_A_PER_V=%.1f; recalibrate with clamp meter)" % (
                bat["hover_i_med_a"], bat.get("bat1_a_per_v", 0.0)))

    esc = rep.get("esc") or {}
    if esc:
        v = esc.get("verdict")
        if v == "AM32_EDT_DRIFT_SUSPECT":
            add("INFO", "esc", "ESC temp %.1f C max is AM32 EDT ADC drift suspect (esc_V/bat_V %.2f..%.2fx, corr=%s)" % (
                esc["max_temp_c"], esc["v_ratio_range"][0], esc["v_ratio_range"][1], esc.get("corr_vratio_temp_med")))
        elif v in ("OVERHEAT_WARN", "OVERHEAT_CRIT"):
            add("FAIL" if v == "OVERHEAT_CRIT" else "WARN", "esc",
                "ESC overheat %.1f C with valid ESC voltage (esc_V/bat_V %.2f..%.2fx)" % (
                    esc["max_temp_c"], esc["v_ratio_range"][0], esc["v_ratio_range"][1]))
        else:
            add("PASS", "esc", "ESC max %.1f C, esc_V/bat_V %.2f..%.2fx" % (
                esc["max_temp_c"], esc["v_ratio_range"][0], esc["v_ratio_range"][1]))

    cpu = rep.get("cpu") or {}
    p = rep.get("params") or {}
    if cpu.get("load_p95_pct", 0) >= 75.0:
        extra = " (IMU_GYRO_DNF_EN=%s + IMU_GYRO_FFT_EN=%s redundant)" % (
            p.get("IMU_GYRO_DNF_EN"), p.get("IMU_GYRO_FFT_EN")) if (
            p.get("IMU_GYRO_DNF_EN") == 3 and p.get("IMU_GYRO_FFT_EN") == 1) else ""
        add("WARN", "cpu", "FC CPU load med %.1f%% p95 %.1f%% max %.1f%%%s" % (
            cpu["load_med_pct"], cpu["load_p95_pct"], cpu["load_max_pct"], extra))
    elif cpu:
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
        lines.append("EV/VIO: %.1f Hz | gaps >200ms=%d >400ms=%d max=%.0f ms (@%.1fs) | NaN pos=%.1f%% vel=%.1f%%" % (
            ev["hz"], ev["gaps_gt_200ms"], ev["gaps_gt_400ms"], ev["max_gap_ms"], ev["max_gap_t_s"],
            ev["pos_nan_pct"], ev["vel_nan_pct"]))
        for k, a in (ev.get("aid_src") or {}).items():
            lines.append("  %s: fused %.1f%% rej %.1f%% p95_innov %s max_tr %s" % (
                k, a["fused_pct"], a["rejected_pct"], a["innov_p95"], a["test_ratio_max"]))
    obs = rep.get("obstacles") or {}
    if obs:
        lines.append("Obstacles: %.1f Hz | gaps >300ms=%d max=%.0f ms | min %s cm" % (
            obs["hz"], obs["gaps_gt_300ms"], obs["max_gap_ms"], obs["min_cm"]))
    ctrl = rep.get("control") or {}
    if ctrl:
        lines.append("Control: motors mean %s max %s | yaw_trim %s | max_tilt %s deg | clip %s" % (
            ctrl.get("motors_mean"), ctrl.get("motors_max"),
            (ctrl.get("torque_mean_xyz") or [None, None, None])[2],
            ctrl.get("max_tilt_deg"), ctrl.get("imu_accel_clipping")))
    bat = rep.get("battery") or {}
    if bat.get("min_v") is not None:
        lines.append("Battery: pre %s V | air %s->%s V (min %s V = %s V/c) | I_med %s A | %s mAh | slope %s V/min" % (
            bat.get("pre_arm_v", "-"), bat.get("start_v"), bat.get("end_v"),
            bat.get("min_v"), bat.get("min_v_per_cell"),
            bat.get("hover_i_med_a", "-"), bat.get("discharged_mah", "-"), bat.get("v_slope_v_per_min", "-")))
    esc = rep.get("esc") or {}
    if esc:
        lines.append("ESC: verdict=%s | max %.1f C | esc_V/bat_V %.2f..%.2fx | corr=%s" % (
            esc["verdict"], esc["max_temp_c"], esc["v_ratio_range"][0], esc["v_ratio_range"][1],
            esc.get("corr_vratio_temp_med")))
    cpu = rep.get("cpu") or {}
    if cpu:
        lines.append("CPU: med %.1f%% p95 %.1f%% max %.1f%% | RAM %.1f%%" % (
            cpu["load_med_pct"], cpu["load_p95_pct"], cpu["load_max_pct"], cpu["ram_med_pct"]))
    con = rep.get("console")
    if con:
        lines.append("Console: %d samples (%d armed) | sources %s | switches %d | reanchors %d | builds %d | belly_weak_moving %s%%" % (
            con["flight_samples"], con["armed_samples"], con.get("armed_sources"),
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
