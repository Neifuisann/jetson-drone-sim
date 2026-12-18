#!/usr/bin/env python3
"""Score real or SITL ULogs using identical log67 moving/turn/obstacle metrics.

airQ50% counts logged EV messages with quality >= 50, including holdover or
velocity-only messages. Check gaps with log67_supervisor_score.py as well.
tableXY_m is centre-to-footprint horizontal distance, independent of altitude.

Usage:
  python3 scripts/log67_sim_score.py data_bench/fclog/log67_flight.ulg [logs/log67_sim_*.ulg ...]
"""
import math
import os
import sys

import numpy as np
from pyulog import ULog


def get_ds(u, name):
    for d in u.data_list:
        if d.name == name:
            return d
    return None


def q_to_euler(w, x, y, z):
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def lookup_nearest(ts_ref, vals_ref, ts_q, max_dt=0.5):
    idx = np.searchsorted(ts_ref, ts_q, side="left")
    i0 = np.clip(idx - 1, 0, len(ts_ref) - 1)
    i1 = np.clip(idx, 0, len(ts_ref) - 1)
    choose1 = np.abs(ts_ref[i1] - ts_q) < np.abs(ts_q - ts_ref[i0])
    best = np.where(choose1, i1, i0)
    dt = np.abs(ts_ref[best] - ts_q)
    return best, dt <= max_dt


def dilate_mask(t, mask, post_s):
    if not np.any(mask) or post_s <= 0:
        return mask.copy()
    out = mask.copy()
    idx = np.flatnonzero(mask)
    j = 0
    for i in range(len(t)):
        while j < len(idx) and t[idx[j]] < t[i] - post_s:
            j += 1
        if j < len(idx) and t[idx[j]] <= t[i]:
            out[i] = True
    return out


def ang_diff_deg(ux, uy, vx, vy):
    dot = ux * vx + uy * vy
    crs = ux * vy - uy * vx
    return np.degrees(np.arctan2(crs, dot))


def score_log(path):
    u = ULog(path)
    st = get_ds(u, "vehicle_status")
    lpos = get_ds(u, "vehicle_local_position")
    att = get_ds(u, "vehicle_attitude")
    mc = get_ds(u, "manual_control_setpoint")
    asp = get_ds(u, "vehicle_attitude_setpoint")
    angv = get_ds(u, "vehicle_angular_velocity")
    cc = get_ds(u, "collision_constraints")
    obs = get_ds(u, "obstacle_distance_fused")
    vo = get_ds(u, "vehicle_visual_odometry")
    gt = get_ds(u, "vehicle_local_position_groundtruth")

    t_lpos = lpos.data["timestamp"] * 1e-6
    t_st = st.data["timestamp"] * 1e-6
    armed_lpos = (st.data["arming_state"][lookup_nearest(t_st, st.data["arming_state"], t_lpos, 2.0)[0]] == 2)
    hgt = np.where(lpos.data["dist_bottom_valid"] > 0, lpos.data["dist_bottom"], -lpos.data["z"])
    air_lpos = armed_lpos & (hgt > 0.35)
    t_air = t_lpos[air_lpos]
    if t_air.size < 10:
        return {"name": os.path.basename(path), "err": "no airborne data"}
    t0, t1 = float(t_air[0]), float(t_air[-1])
    # SITL starts logging before the test harness sets the profile.
    takeoff_params = dict(u.initial_parameters)
    for stamp, key, value in u.changed_parameters:
        if stamp * 1e-6 <= t0:
            takeoff_params[key] = value
    if att is not None and len(att.data["timestamp"]) > 0:
        t_att = att.data["timestamp"] * 1e-6
        ax, ay = att.data["q[1]"], att.data["q[2]"]
        att_tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (ax * ax + ay * ay), -1.0, 1.0)))
        bad_att = t_att[(att_tilt > 40.0) & (t_att > t0 + 5.0)]
        if bad_att.size > 0:
            t1 = min(t1, float(bad_att[0]) - 0.5)
    air_lpos &= (t_lpos <= t1)

    # Helper to test airborne on arbitrary timestamp array
    def in_air(tq):
        i, ok = lookup_nearest(t_lpos, hgt, tq, 0.25)
        return ok & air_lpos[i] & (tq >= t0) & (tq <= t1)

    t_mc = mc.data["timestamp"] * 1e-6
    stick_xy = np.hypot(mc.data["pitch"], mc.data["roll"])
    stick_yaw = np.abs(mc.data["yaw"])

    # Angular velocity yaw rate on its own grid
    t_av = angv.data["timestamp"] * 1e-6
    yaw_dps = np.abs(np.degrees(angv.data["xyz[2]"]))

    def mask_mov(tq):
        im, okm = lookup_nearest(t_mc, stick_xy, tq, 0.3)
        return in_air(tq) & okm & (stick_xy[im] > 0.35) & (stick_yaw[im] < 0.25)

    # Turning mask built on vehicle_angular_velocity (or manual_control) then dilated +1.5 s
    im_av, okm_av = lookup_nearest(t_mc, stick_yaw, t_av, 0.3)
    trn_raw_av = in_air(t_av) & ((okm_av & (stick_yaw[im_av] > 0.25)) | (yaw_dps > 25.0))
    trn_dil_av = dilate_mask(t_av, trn_raw_av, 1.5)

    def mask_trn(tq):
        ia, oka = lookup_nearest(t_av, yaw_dps, tq, 0.2)
        return in_air(tq) & oka & trn_dil_av[ia]

    def mask_trn_inplace(tq):
        im, okm = lookup_nearest(t_mc, stick_xy, tq, 0.3)
        return mask_trn(tq) & okm & (stick_xy[im] < 0.15)

    # 1. Moving CP stutter metrics
    cp_mod = def_med = def15 = rev90 = jmp20 = float("nan")
    if cc is not None and len(cc.data["timestamp"]) > 0:
        t_cc = cc.data["timestamp"] * 1e-6
        m_cc = mask_mov(t_cc)
        ox = cc.data["original_setpoint[0]"][m_cc]
        oy = cc.data["original_setpoint[1]"][m_cc]
        ax = cc.data["adapted_setpoint[0]"][m_cc]
        ay = cc.data["adapted_setpoint[1]"][m_cc]
        tc = t_cc[m_cc]
        omag = np.hypot(ox, oy)
        keep = omag > 0.2
        if np.sum(keep) >= 5:
            ox, oy, ax, ay, tc = ox[keep], oy[keep], ax[keep], ay[keep], tc[keep]
            amag = np.hypot(ax, ay)
            cp_mod = 100.0 * float(np.mean(np.hypot(ax - ox, ay - oy) > 0.05))
            nz = amag > 1e-3
            ang = np.zeros_like(amag)
            ang[nz] = np.abs(ang_diff_deg(ox[nz], oy[nz], ax[nz], ay[nz]))
            def_med = float(np.median(ang))
            def15 = 100.0 * float(np.mean(ang > 15.0))
            rev90 = 100.0 * float(np.mean(ang > 90.0))
            if len(tc) > 2:
                sub = [0]
                for idx_c in range(1, len(tc)):
                    if tc[idx_c] - tc[sub[-1]] >= 0.09:
                        sub.append(idx_c)
                if len(sub) >= 3:
                    sub = np.asarray(sub, dtype=int)
                    ts = tc[sub]
                    oxs, oys = ox[sub], oy[sub]
                    axs, ays, ams = ax[sub], ay[sub], amag[sub]
                    dts = np.diff(ts)
                    steady = (dts > 0.05) & (dts < 0.25) & (np.hypot(np.diff(oxs), np.diff(oys)) < 0.3) & (ams[:-1] > 0.05) & (ams[1:] > 0.05)
                    if np.any(steady):
                        da = np.abs(ang_diff_deg(axs[:-1][steady], ays[:-1][steady], axs[1:][steady], ays[1:][steady]))
                        jmp20 = 100.0 * float(np.mean(da > 20.0))

    # 2. Attitude setpoint tilt & |d(tilt)/dt| in mov and trn
    t_asp = asp.data["timestamp"] * 1e-6
    r_asp, p_asp, _ = q_to_euler(asp.data["q_d[0]"], asp.data["q_d[1]"], asp.data["q_d[2]"], asp.data["q_d[3]"])
    r_deg, p_deg = np.degrees(r_asp), np.degrees(p_asp)
    tilt_deg = np.hypot(r_deg, p_deg)
    dt_asp = np.diff(t_asp)
    valid_dt = (dt_asp > 0.005) & (dt_asp < 0.2)
    dtilt = np.zeros(len(t_asp) - 1)
    dtilt[valid_dt] = np.hypot(np.diff(r_deg)[valid_dt], np.diff(p_deg)[valid_dt]) / dt_asp[valid_dt]
    t_mid = t_asp[1:]

    m_asp_mov = mask_mov(t_mid) & valid_dt
    mov_dtilt_p50 = float(np.percentile(dtilt[m_asp_mov], 50)) if np.any(m_asp_mov) else float("nan")
    mov_dtilt_p90 = float(np.percentile(dtilt[m_asp_mov], 90)) if np.any(m_asp_mov) else float("nan")

    m_asp_trn_in = mask_trn_inplace(t_asp)
    trn_tilt_pk = float(np.max(tilt_deg[m_asp_trn_in])) if np.any(m_asp_trn_in) else float("nan")
    m_dt_trn = mask_trn_inplace(t_mid) & valid_dt
    trn_dtilt_p90 = float(np.percentile(dtilt[m_dt_trn], 90)) if np.any(m_dt_trn) else float("nan")
    trn_dtilt_max = float(np.max(dtilt[m_dt_trn])) if np.any(m_dt_trn) else float("nan")
    trn_yaw_max = float(np.max(yaw_dps[trn_raw_av])) if np.any(trn_raw_av) else float("nan")

    # 3. EKF resets & VIO quality in turns
    m_lp_trn = mask_trn(t_lpos)
    xy_d = np.diff(lpos.data["xy_reset_counter"].astype(int))
    vxy_d = np.diff(lpos.data["vxy_reset_counter"].astype(int))
    air_mid = in_air(t_lpos[1:])
    trn_mid = mask_trn(t_lpos[1:])
    tot_xy_rst = int(np.sum((xy_d > 0) & air_mid))
    tot_vxy_rst = int(np.sum((vxy_d > 0) & air_mid))
    trn_xy_rst = int(np.sum((xy_d > 0) & trn_mid))
    trn_vxy_rst = int(np.sum((vxy_d > 0) & trn_mid))

    air_q50 = sample_age_ms = float("nan")
    trn_q50 = float("nan")
    trn_reent = 0
    vo_sess = 0
    if vo is not None and len(vo.data["timestamp"]) > 0:
        t_vo = vo.data["timestamp"] * 1e-6
        q_vo = vo.data["quality"].astype(int)
        vo_sess = int(np.max(vo.data["reset_counter"].astype(int)))
        m_air = in_air(t_vo)
        airborne_quality = q_vo[m_air]
        if airborne_quality.size:
            if "timestamp_sample" in vo.data:
                # A clock error can clamp every timestamp_sample to receipt
                # time. This is suspicious with the seeded 110 ms delay.
                sample = vo.data["timestamp_sample"][m_air].astype(float)
                sample_age_ms = float(np.median((vo.data["timestamp"][m_air] - sample) / 1000))
            air_q50 = 100.0 * float(np.mean(airborne_quality >= 50))
        m_vo_trn = mask_trn(t_vo)
        if np.any(m_vo_trn):
            qv = q_vo[m_vo_trn]
            trn_q50 = 100.0 * float(np.mean(qv >= 50))
            trn_reent = int(np.sum((qv[:-1] < 50) & (qv[1:] >= 50)))

    # 4. Obstacle speckles in 10..40 deg (bins 2..8) & min fused clearance
    speckle_pct = 0.0
    min_fused_cm = float("nan")
    if obs is not None and len(obs.data["timestamp"]) > 0:
        t_ob = obs.data["timestamp"] * 1e-6
        m_ob = in_air(t_ob)
        if np.any(m_ob):
            dmat = np.column_stack([obs.data["distances[%d]" % b][m_ob] for b in range(72)])
            right_cone = dmat[:, 2:9]
            speckle_pct = 100.0 * float(np.mean(np.any((right_cone > 0) & (right_cone < 35), axis=1)))
            known = dmat[(dmat > 0) & (dmat < 800)]
            if known.size > 0:
                min_fused_cm = float(np.min(known))

    # 5. SITL ground truth: min 3D clearance to ALL indoor_room obstacles & heading-aligned EKF xy RMSE/max
    closest = "-"
    min_obs_m = float("nan")
    peak_speed = table_xy = float("nan")
    ekf_xy_rmse = ekf_xy_max = float("nan")
    if gt is not None and len(gt.data["timestamp"]) > 10:
        t_gt = gt.data["timestamp"] * 1e-6
        gt_y = gt.data["y"]  # world_x (East)
        gt_x = gt.data["x"]  # world_y (North)
        gt_z = gt.data["z"]  # down; airborne base_link ~ -gt_z + 0.24
        m_gt = in_air(t_gt)
        if np.any(m_gt):
            wx, wy, wz = gt_y[m_gt], gt_x[m_gt], -gt_z[m_gt] + 0.24
            peak_speed = float(np.max(np.hypot(gt.data["vx"][m_gt], gt.data["vy"][m_gt])))
            # Horizontal distance from vehicle centre to the low table footprint.
            # Keep this independent of altitude: a small height error near the top
            # can otherwise cause the closest sample to disappear from the score.
            table_xy = float(np.min(np.hypot(np.maximum(abs(wx - 1.5) - 0.75, 0),
                                            np.maximum(abs(wy - 5.0) - 0.75, 0))))

            def box_d(cx, cy, hx, hy, yaw, h):
                dx, dy = wx - cx, wy - cy
                c, s = math.cos(yaw), math.sin(yaw)
                lx, ly = dx * c + dy * s, -dx * s + dy * c
                d = np.hypot(np.maximum(np.abs(lx) - hx, 0.0), np.maximum(np.abs(ly) - hy, 0.0))
                return np.where(wz < h + 0.15, d, 99.0)
            cands = [
                np.where(wz < 3.15, 9.90 - wx, 99.0),
                np.where(wz < 3.15, wx + 9.90, 99.0),
                np.where(wz < 3.15, 6.90 - wy, 99.0),
                np.where(wz < 3.15, wy + 6.90, 99.0),
                np.where(wz < 3.15, np.hypot(wx - 4.0, wy - 2.0) - 0.25, 99.0),
                np.where(wz < 3.15, np.hypot(wx - 4.0, wy + 2.5) - 0.25, 99.0),
                np.where(wz < 3.15, np.hypot(wx + 5.0, wy - 3.0) - 0.25, 99.0),
                box_d(7.0, 0.0, 0.5, 0.5, 0.4, 1.5),
                box_d(1.5, 5.0, 0.75, 0.75, 0.0, 0.8),
                box_d(-3.0, -4.0, 1.0, 0.3, 0.0, 2.0),
            ]
            names = ("east", "west", "north", "south", "pillar1", "pillar2", "pillar3", "crate", "table", "partition")
            minima = np.min(np.vstack(cands), axis=1)
            if min(minima) < 99.0:
                closest = names[int(np.argmin(minima))]
                min_obs_m = float(np.min(minima))
        # Align EKF heading to ground truth (EKF2_MAG_TYPE 5 initializes +X along spawn yaw)
        igt, ok_gt = lookup_nearest(t_gt, gt_x, t_lpos, 0.05)
        m_cmp = air_lpos & ok_gt
        if np.sum(m_cmp) > 30:
            ex = lpos.data["x"][m_cmp]
            ey = lpos.data["y"][m_cmp]
            gx = gt_x[igt[m_cmp]]
            gy = gt_y[igt[m_cmp]]
            n_al = min(30, len(ex))
            hd_diff = gt.data["heading"][igt[m_cmp][:n_al]] - lpos.data["heading"][m_cmp][:n_al]
            dh = float(np.median(np.arctan2(np.sin(hd_diff), np.cos(hd_diff))))
            ch, sh = math.cos(dh), math.sin(dh)
            ex0, ey0 = float(np.median(ex[:n_al])), float(np.median(ey[:n_al]))
            gx0, gy0 = float(np.median(gx[:n_al])), float(np.median(gy[:n_al]))
            dx, dy = ex - ex0, ey - ey0
            erx = ch * dx - sh * dy
            ery = sh * dx + ch * dy
            err = np.hypot(erx - (gx - gx0), ery - (gy - gy0))
            ekf_xy_rmse = float(np.sqrt(np.mean(err ** 2)))
            ekf_xy_max = float(np.max(err))

    return {
        "name": os.path.basename(path),
        "dur_s": t1 - t0,
        "cp_mod": cp_mod,
        "def_med": def_med,
        "def15": def15,
        "rev90": rev90,
        "jmp20": jmp20,
        "mov_dt_p50": mov_dtilt_p50,
        "mov_dt_p90": mov_dtilt_p90,
        "trn_q50": trn_q50,
        "trn_reent": trn_reent,
        "vo_sess": vo_sess,
        "trn_xy_rst": trn_xy_rst,
        "trn_vxy_rst": trn_vxy_rst,
        "tot_vxy_rst": tot_vxy_rst,
        "trn_tilt_pk": trn_tilt_pk,
        "trn_dt_p90": trn_dtilt_p90,
        "trn_dt_max": trn_dtilt_max,
        "trn_yaw_max": trn_yaw_max,
        "speckle_pct": speckle_pct,
        "min_fused_cm": min_fused_cm,
        "min_obs_m": min_obs_m,
        "air_q50": air_q50,
        "sample_age_ms": sample_age_ms,
        "peak_speed": peak_speed,
        "table_xy": table_xy,
        "cp_dist": takeoff_params.get("CP_DIST"),
        "cp_delay": takeoff_params.get("CP_DELAY"),
        "closest": closest,
        "manual_cap": takeoff_params.get("MPC_VEL_MANUAL"),
        "ekf_xy_rmse": ekf_xy_rmse,
        "ekf_xy_max": ekf_xy_max,
    }


def fmt(v, f="%.1f"):
    return "-" if (v is None or (isinstance(v, float) and math.isnan(v))) else (f % v)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    rows = [score_log(p) for p in sys.argv[1:]]
    hdr = (
        f"{'log':46s} {'dur':>4s} | {'cp%':>5s} {'defM':>5s} {'d>15%':>5s} {'r>90%':>5s} {'j>20%':>5s} "
        f"{'mdt50':>5s} {'mdt90':>5s} | {'q50%':>5s} {'re':>3s} {'ses':>3s} {'xyR':>3s} {'vxy':>3s} {'tvx':>3s} "
        f"{'tpk':>5s} {'td90':>5s} {'tdMx':>5s} {'ymax':>4s} | {'spk%':>5s} {'fus':>4s} {'obs':>5s} {'rmse':>5s} {'emax':>5s} | cap_m/s peak_m/s CP_m tableXY_m airQ50% EVage_ms delay_s closest"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if "err" in r:
            print(f"{r['name']:24s} ERR: {r['err']}")
            continue
        print(
            f"{r['name']:46s} {fmt(r['dur_s'],'%4.0f')} | "
            f"{fmt(r['cp_mod'],'%5.1f')} {fmt(r['def_med'],'%5.1f')} {fmt(r['def15'],'%5.1f')} "
            f"{fmt(r['rev90'],'%5.1f')} {fmt(r['jmp20'],'%5.1f')} {fmt(r['mov_dt_p50'],'%5.1f')} {fmt(r['mov_dt_p90'],'%5.1f')} | "
            f"{fmt(r['trn_q50'],'%5.1f')} {r['trn_reent']:3d} {r['vo_sess']:3d} {r['trn_xy_rst']:3d} {r['trn_vxy_rst']:3d} {r['tot_vxy_rst']:3d} "
            f"{fmt(r['trn_tilt_pk'],'%5.1f')} {fmt(r['trn_dt_p90'],'%5.1f')} {fmt(r['trn_dt_max'],'%5.1f')} {fmt(r['trn_yaw_max'],'%4.0f')} | "
            f"{fmt(r['speckle_pct'],'%5.1f')} {fmt(r['min_fused_cm'],'%4.0f')} {fmt(r['min_obs_m'],'%5.2f')} {fmt(r['ekf_xy_rmse'],'%5.2f')} {fmt(r['ekf_xy_max'],'%5.2f')} | "
            f"{fmt(r['manual_cap'],'%7.2f')} {fmt(r['peak_speed'],'%8.2f')} {fmt(r['cp_dist'],'%4.2f')} {fmt(r['table_xy'],'%9.2f')} {fmt(r['air_q50'],'%7.1f')} {fmt(r['sample_age_ms'],'%8.1f')} "
            f"{fmt(r['cp_delay'],'%7.2f')} {r['closest']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
