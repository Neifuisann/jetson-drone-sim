#!/usr/bin/env python3
"""Score a PX4 SITL ULog for the slow absolute position supervisor benchmark.

Reports all 5 required metrics (plus obstacle_distance liveness):
  1. Hover position error (p50 / p95, m): start-aligned EKF vs ground truth, and physical hover
     drift |p_true(t) - p_true(t_hover0)|.
  2. Largest EKF position step (m): max single-sample |d(ekf_xy)| and excess |d(ekf_xy) - v*dt|.
  3. Largest motor-command step in 20 ms: max across 4 motors of |c(t+20ms) - c(t)| while airborne.
  4. EKF reset count: xy / vxy / heading reset counter increments while airborne.
  5. Drift over flight (m): final and max true drift from initial hover spot (for 3-min hover).

Usage:
  python3 scripts/supervisor_score.py logs/run1.ulg [logs/run2.ulg ...]
  python3 scripts/supervisor_score.py logs/run1.ulg --max-ekf-p95 0.15 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from pyulog import ULog


def get_ds(u, name):
    for d in u.data_list:
        if d.name == name:
            return d.data
    return None


def score_ulog(path):
    u = ULog(path)
    st = get_ds(u, "vehicle_status")
    lp = get_ds(u, "vehicle_local_position")
    gt = get_ds(u, "vehicle_local_position_groundtruth")
    am = get_ds(u, "actuator_motors")
    obs = get_ds(u, "obstacle_distance")
    vo = get_ds(u, "vehicle_visual_odometry")
    aid_p = get_ds(u, "estimator_aid_src_ev_pos")

    t_lp = lp["timestamp"] * 1e-6
    t_st = st["timestamp"] * 1e-6
    ist = np.clip(np.searchsorted(t_st, t_lp, side="right") - 1, 0, len(t_st) - 1)
    armed = (st["arming_state"][ist] == 2)
    hgt = np.where(lp["dist_bottom_valid"] > 0, lp["dist_bottom"], -lp["z"])
    # Airborne = armed and above 0.8 m (excludes climb/landing transients for hover metrics)
    air = armed & (hgt > 0.5)
    hover = armed & (hgt > 1.0)
    if air.sum() < 20:
        return {"name": os.path.basename(path), "err": "no airborne data"}
    t0, t1 = float(t_lp[air][0]), float(t_lp[air][-1])
    if hover.sum() >= 20:
        th0, th1 = float(t_lp[hover][0]) + 3.0, float(t_lp[hover][-1]) - 2.0
    else:
        th0, th1 = t0, t1

    # 1. Hover position error (EKF vs truth, start-aligned) + true physical hover hold error
    ekf_p50 = ekf_p95 = ekf_max = ekf_fin = ekf_fit_p95 = yaw_max_deg = float("nan")
    d0_bias_deg = abs_yaw_err_max_deg = ekf_init_rot_p95 = float("nan")
    hov_p50 = hov_p95 = hov_max = hov_fin = float("nan")
    if gt is not None and len(gt["timestamp"]) > 20:
        t_gt = gt["timestamp"] * 1e-6
        m_h = (t_lp >= th0) & (t_lp <= th1)
        if m_h.sum() >= 10:
            th = t_lp[m_h]
            ex = lp["x"][m_h]
            ey = lp["y"][m_h]
            gx = np.interp(th, t_gt, gt["x"])
            gy = np.interp(th, t_gt, gt["y"])
            # Start-aligned EKF error vs ground truth (first sample of hover as common origin)
            err_ekf = np.hypot((ex - ex[0]) - (gx - gx[0]), (ey - ey[0]) - (gy - gy[0]))
            ekf_p50 = float(np.percentile(err_ekf, 50))
            ekf_p95 = float(np.percentile(err_ekf, 95))
            ekf_max = float(err_ekf.max())
            ekf_fin = float(err_ekf[-1])
            # 2D rigid-fit EKF error (removes constant initial heading offset)
            A = np.column_stack([ex, ey])
            B = np.column_stack([gx, gy])
            ma, mb = A.mean(0), B.mean(0)
            Hc = (A - ma).T @ (B - mb)
            yaw_fit = math.atan2(Hc[0, 1] - Hc[1, 0], Hc[0, 0] + Hc[1, 1])
            R_fit = np.array([[math.cos(yaw_fit), -math.sin(yaw_fit)], [math.sin(yaw_fit), math.cos(yaw_fit)]])
            err_fit = np.linalg.norm((A @ R_fit.T + (mb - R_fit @ ma)) - B, axis=1)
            ekf_fit_p95 = float(np.percentile(err_fit, 95))
            if "heading" in lp and "heading" in gt:
                gh = np.interp(th, t_gt, np.unwrap(gt["heading"]))
                eh = lp["heading"][m_h]
                d0 = math.atan2(math.sin(eh[0] - gh[0]), math.cos(eh[0] - gh[0]))
                d0_bias_deg = float(math.degrees(d0))
                abs_dyaw = np.abs((eh - gh + math.pi) % (2.0 * math.pi) - math.pi)
                abs_yaw_err_max_deg = float(math.degrees(abs_dyaw.max()))
                dyaw = np.abs((eh - gh - d0 + math.pi) % (2.0 * math.pi) - math.pi)
                yaw_max_deg = float(math.degrees(dyaw.max()))
                c_d0, s_d0 = math.cos(-d0), math.sin(-d0)
                dx_s, dy_s = ex - ex[0], ey - ey[0]
                err_init_rot = np.hypot((c_d0 * dx_s - s_d0 * dy_s) - (gx - gx[0]),
                                        (s_d0 * dx_s + c_d0 * dy_s) - (gy - gy[0]))
                ekf_init_rot_p95 = float(np.percentile(err_init_rot, 95))
            # True physical hover error relative to initial hover spot
            err_hov = np.hypot(gx - gx[0], gy - gy[0])
            hov_p50 = float(np.percentile(err_hov, 50))
            hov_p95 = float(np.percentile(err_hov, 95))
            hov_max = float(err_hov.max())
            hov_fin = float(err_hov[-1])

    # 2. Largest EKF position step while airborne (raw single-sample and excess over v*dt)
    m_a = (t_lp >= t0) & (t_lp <= t1)
    ta = t_lp[m_a]
    ax, ay = lp["x"][m_a], lp["y"][m_a]
    vx, vy = lp["vx"][m_a], lp["vy"][m_a]
    dta = np.diff(ta)
    dxy = np.hypot(np.diff(ax), np.diff(ay))
    dex = np.hypot(np.diff(ax) - 0.5 * (vx[:-1] + vx[1:]) * dta,
                   np.diff(ay) - 0.5 * (vy[:-1] + vy[1:]) * dta)
    ekf_step_raw_air = float(dxy.max()) if len(dxy) else 0.0
    ekf_step_exc_air = float(dex.max()) if len(dex) else 0.0

    # 3. Largest motor-command step in 20 ms while airborne (during cruise/hover, excluding climb/land)
    mot_step20 = float("nan")
    mot_hz = float("nan")
    if am is not None and len(am["timestamp"]) > 10:
        t_am = am["timestamp"] * 1e-6
        ma = (t_am >= th0) & (t_am <= th1)
        if ma.sum() > 10:
            tm = t_am[ma]
            dt_med = float(np.median(np.diff(tm)))
            mot_hz = 1.0 / dt_med if dt_med > 0 else 0.0
            C = np.column_stack([am["control[%d]" % i][ma] for i in range(4)])
            # Exact 20 ms sliding window if logged at >= 40 Hz, else 1-sample step
            if dt_med <= 0.025:
                j = np.searchsorted(tm, tm + 0.020, side="left")
                j = np.clip(j, 0, len(tm) - 1)
                ok = (tm[j] - tm >= 0.015) & (tm[j] - tm <= 0.028)
                if np.any(ok):
                    mot_step20 = float(np.nanmax(np.abs(C[j[ok]] - C[ok])))
            else:
                mot_step20 = float(np.nanmax(np.abs(np.diff(C, axis=0))))

    # 4. EKF reset counts & steps (post-climb hover/cruise window th0..th1 AND full airborne t0..t1)
    mh = (t_lp >= th0) & (t_lp <= th1)
    xy_rst_hov = int(np.sum(np.diff(lp["xy_reset_counter"][mh].astype(int)) > 0))
    vxy_rst_hov = int(np.sum(np.diff(lp["vxy_reset_counter"][mh].astype(int)) > 0))
    hdg_rst_hov = int(np.sum(np.diff(lp["heading_reset_counter"][mh].astype(int)) > 0))
    xy_rst_air = int(np.sum(np.diff(lp["xy_reset_counter"][m_a].astype(int)) > 0))
    vxy_rst_air = int(np.sum(np.diff(lp["vxy_reset_counter"][m_a].astype(int)) > 0))
    hdg_rst_air = int(np.sum(np.diff(lp["heading_reset_counter"][m_a].astype(int)) > 0))

    ax_h, ay_h = lp["x"][mh], lp["y"][mh]
    vx_h, vy_h = lp["vx"][mh], lp["vy"][mh]
    dth = np.diff(t_lp[mh])
    dxy_h = np.hypot(np.diff(ax_h), np.diff(ay_h))
    dex_h = np.hypot(np.diff(ax_h) - 0.5 * (vx_h[:-1] + vx_h[1:]) * dth,
                     np.diff(ay_h) - 0.5 * (vy_h[:-1] + vy_h[1:]) * dth)
    ekf_step_raw_hov = float(dxy_h.max()) if len(dxy_h) else ekf_step_raw_air
    ekf_step_exc_hov = float(dex_h.max()) if len(dex_h) else ekf_step_exc_air

    xy_rst_idx = np.where(np.diff(lp["xy_reset_counter"][mh].astype(int)) > 0)[0] + 1
    rst_max_d_hov = 0.0
    if len(xy_rst_idx) > 0 and "delta_xy[0]" in lp:
        dx_r = lp["delta_xy[0]"][mh][xy_rst_idx]
        dy_r = lp["delta_xy[1]"][mh][xy_rst_idx]
        rst_max_d_hov = float(np.max(np.hypot(dx_r, dy_r)))

    first_ev_t = th0
    if aid_p is not None and len(aid_p["timestamp"]) > 0:
        taid = aid_p["timestamp"] * 1e-6
        f_pos = np.nonzero(aid_p["fused"] > 0)[0]
        if len(f_pos) > 0:
            first_ev_t = float(taid[f_pos[0]])

    xy_rst_air_idx = np.where(np.diff(lp["xy_reset_counter"][m_a].astype(int)) > 0)[0] + 1
    rst_max_d_air = 0.0
    xy_rst_air_inflight = 0
    if len(xy_rst_air_idx) > 0:
        if "delta_xy[0]" in lp:
            dx_ra = lp["delta_xy[0]"][m_a][xy_rst_air_idx]
            dy_ra = lp["delta_xy[1]"][m_a][xy_rst_air_idx]
            d_ra = np.hypot(dx_ra, dy_ra)
            rst_max_d_air = float(np.max(d_ra))
        else:
            d_ra = np.zeros(len(xy_rst_air_idx), float)
        for k_i, idx_r in enumerate(xy_rst_air_idx):
            if float(t_lp[m_a][idx_r]) > first_ev_t or float(d_ra[k_i]) > 0.02:
                xy_rst_air_inflight += 1

    # 5. EV & Obstacle stats
    vo_n = int(np.sum((vo["timestamp"] * 1e-6 >= th0) & (vo["timestamp"] * 1e-6 <= th1))) if vo is not None else 0
    ev_fused_pct = float("nan")
    esf = get_ds(u, "estimator_status_flags")
    if aid_p is not None and len(aid_p["timestamp"]) > 0:
        taid = aid_p["timestamp"] * 1e-6
        maid = (taid >= th0) & (taid <= th1)
        if np.any(maid):
            ev_fused_pct = 100.0 * float(np.mean(aid_p["fused"][maid] > 0))
    elif esf is not None and "cs_ev_pos" in esf and len(esf["timestamp"]) > 0:
        tesf = esf["timestamp"] * 1e-6
        mesf = (tesf >= th0) & (tesf <= th1)
        if np.any(mesf):
            ev_fused_pct = 100.0 * float(np.mean(esf["cs_ev_pos"][mesf] > 0))
    obs_hz = obs_max_gap = float("nan")
    if obs is not None and len(obs["timestamp"]) > 2:
        to = obs["timestamp"] * 1e-6
        mo = (to >= t0) & (to <= t1)
        if mo.sum() > 2:
            tom = to[mo]
            obs_hz = float(len(tom) / max(tom[-1] - tom[0], 1e-3))
            obs_max_gap = float(np.diff(tom).max())

    return {
        "name": os.path.basename(path),
        "air_s": t1 - t0,
        "hov_s": max(0.0, th1 - th0),
        "ekf_p50": ekf_p50, "ekf_p95": ekf_p95, "ekf_max": ekf_max, "ekf_fin": ekf_fin,
        "ekf_fit_p95": ekf_fit_p95, "ekf_init_rot_p95": ekf_init_rot_p95,
        "yaw_max_deg": yaw_max_deg, "d0_bias_deg": d0_bias_deg, "abs_yaw_err_max_deg": abs_yaw_err_max_deg,
        "hov_p50": hov_p50, "hov_p95": hov_p95, "hov_max": hov_max, "hov_fin": hov_fin,
        "ekf_step_raw": ekf_step_raw_air, "ekf_step_exc": ekf_step_exc_air,
        "ekf_step_raw_hov": ekf_step_raw_hov, "ekf_step_exc_hov": ekf_step_exc_hov,
        "ekf_step_raw_air": ekf_step_raw_air, "ekf_step_exc_air": ekf_step_exc_air,
        "mot_step20": mot_step20, "mot_hz": mot_hz,
        "xy_rst": xy_rst_hov, "vxy_rst": vxy_rst_air, "hdg_rst": hdg_rst_air,
        "rst_max_d": rst_max_d_hov,
        "xy_rst_air": xy_rst_air, "xy_rst_inflight": xy_rst_air_inflight, "rst_max_d_air": rst_max_d_air,
        "vxy_rst_hov": vxy_rst_hov, "hdg_rst_hov": hdg_rst_hov,
        "vo_n": vo_n, "ev_fused_pct": ev_fused_pct,
        "obs_hz": obs_hz, "obs_max_gap": obs_max_gap,
    }


def check_thresholds(r, a):
    fails = []
    if "err" in r:
        return [r["err"]]
    checks = [
        ("ekf_p95", a.max_ekf_p95, "<="),
        ("ekf_step_exc", a.max_ekf_step, "<="),
        ("mot_step20", a.max_mot_step, "<="),
        ("vxy_rst", a.max_vxy_rst, "<="),
        ("hdg_rst", a.max_hdg_rst, "<="),
        ("xy_rst", a.max_xy_rst, "<="),
    ]
    for key, lim, _op in checks:
        if lim is not None:
            val = r.get(key, float("nan"))
            if not math.isfinite(val) or val > lim:
                fails.append("%s=%.4g > %.4g" % (key, val, lim))
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--max-ekf-p95", type=float, default=None)
    ap.add_argument("--max-ekf-step", type=float, default=None)
    ap.add_argument("--max-mot-step", type=float, default=None)
    ap.add_argument("--max-vxy-rst", type=int, default=None)
    ap.add_argument("--max-hdg-rst", type=int, default=None)
    ap.add_argument("--max-xy-rst", type=int, default=None)
    ap.add_argument("--waypoints", action="store_true", help="waypoint flight: label hover_hold as excursion")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    rc = 0
    results = []
    for path in a.ulogs:
        r = score_ulog(path)
        fails = check_thresholds(r, a)
        r["pass"] = (len(fails) == 0)
        r["fails"] = fails
        results.append(r)
        if fails:
            rc = 1
        if "err" in r:
            print("SCORE %s: ERR %s" % (r["name"], r["err"]))
            continue
        lbl = "excursion" if a.waypoints else "hover_hold"
        print(
            "SCORE %s (air %.0fs): ekf_err p50=%.3f p95=%.3f max=%.3f fin=%.3f m (fit_p95=%.3f init_rot=%.3f) | "
            "yaw_rel=%.2f(d0=%+.2f,abs=%.2f)deg | "
            "%s p50=%.3f p95=%.3f max=%.3f fin=%.3f m | "
            "ekf_step=%.3f (hov %.3f, exc %.3f) m | mot20ms=%.3f (%.0fHz) | rst xy=%d/%d(max %.3fm) vxy=%d hdg=%d | "
            "ev=%d (fused %.0f%%) | obs=%.1fHz (gap %.2fs)"
            % (
                r["name"], r["air_s"],
                r["ekf_p50"], r["ekf_p95"], r["ekf_max"], r["ekf_fin"], r["ekf_fit_p95"], r["ekf_init_rot_p95"],
                r["yaw_max_deg"], r["d0_bias_deg"], r["abs_yaw_err_max_deg"],
                lbl, r["hov_p50"], r["hov_p95"], r["hov_max"], r["hov_fin"],
                r["ekf_step_raw"], r["ekf_step_exc_hov"], r["ekf_step_exc"], r["mot_step20"], r["mot_hz"],
                r["xy_rst"], r["xy_rst_air"], r["rst_max_d_air"], r["vxy_rst"], r["hdg_rst"],
                r["vo_n"], r["ev_fused_pct"], r["obs_hz"], r["obs_max_gap"],
            )
        )
        if any(x is not None for x in (a.max_ekf_p95, a.max_ekf_step, a.max_mot_step, a.max_vxy_rst, a.max_hdg_rst, a.max_xy_rst)):
            print("SCORE_GATE %s: %s%s" % (r["name"], "PASS" if not fails else "FAIL",
                                           (" (" + ", ".join(fails) + ")") if fails else ""))
    if a.json:
        print(json.dumps(results[0] if len(results) == 1 else results))
    return rc


if __name__ == "__main__":
    sys.exit(main())
