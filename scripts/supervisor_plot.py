#!/usr/bin/env python3
"""Render diagnostic plots for PX4 SITL & real ULog supervisor runs.

Produces up to two 130-DPI PNGs in --out-dir:
  1. <tag>_ekf_traj.png   XY trajectory (East vs North), XY/Z/Yaw errors vs time,
                          0.15 m p95 threshold, fault-window shading, source-state
                          & EV fusion timeline.
  2. <tag>_lidar_icp.png  3 key ticks x 3 rows: GridMap dist/occ + aligned scan,
                          (dx, dy) score() surface, and (dx, dyaw) score() surface.

Usage:
  python3 scripts/supervisor_plot.py --ulog logs/vio_px4_s1.ulg --out-dir diag_plots/cycle_1
"""
import argparse
import csv
import glob
import json
import math
import os
import shlex
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))

from pyulog import ULog  # noqa: E402
from scan_loc import GridMap, rot2, score  # noqa: E402
from supervisor_score import get_ds, score_ulog  # noqa: E402


def _wrap_pi_arr(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _newest_match(pattern):
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=lambda p: os.path.getmtime(p))
    return files[-1]


def _load_csv_dict(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r") as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in (r.fieldnames or [])}
        if not cols:
            return None
        for row in r:
            for k, v in row.items():
                if k is None:
                    continue
                cols[k].append(v)
    if not cols or len(next(iter(cols.values()))) == 0:
        return None
    out = {}
    for k, vals in cols.items():
        if k in ("source", "vio_why", "status"):
            out[k] = np.array(vals, dtype=object)
        else:
            arr = []
            for v in vals:
                try:
                    arr.append(float(v))
                except (TypeError, ValueError):
                    arr.append(float("nan"))
            out[k] = np.array(arr, dtype=float)
    return out


def _load_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    out = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def _parse_win_list(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part or "-" not in part:
            continue
        head = part.split(":", 1)[0]
        a, b = head.split("-", 1)
        try:
            out.append((float(a), float(b)))
        except ValueError:
            pass
    return out


def _parse_t_list(spec, label_fmt="%s"):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        try:
            t_v = float(toks[0])
            val = toks[1] if len(toks) > 1 else ""
            if val and "%" in label_fmt:
                try:
                    lbl = label_fmt % (float(val) if any(c in label_fmt for c in "feEgGd") else val)
                except (TypeError, ValueError):
                    lbl = "%s" % val
            else:
                lbl = ("%s" % val) if val else label_fmt
            out.append((t_v, lbl))
        except ValueError:
            pass
    return out


def _extract_events(profile, fault_args, flight_args):
    ev = {
        "lidar_drop": [], "vio_drop": [], "points_drop": [], "corridor": [],
        "wind": [], "pushes": [], "yaw_turns": [],
        "vio_jumps": [], "vio_yaw_jumps": [], "vio_restart": [],
        "has_waypoints": False,
    }
    if fault_args:
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--vio-drop", default="")
        ap.add_argument("--points-drop", default="")
        ap.add_argument("--lidar-drop", default="")
        ap.add_argument("--corridor", default="")
        ap.add_argument("--corridor-narrow", default="")
        ap.add_argument("--vio-jumps", default="")
        ap.add_argument("--vio-yaw-jumps", default="")
        ap.add_argument("--vio-yaw-ramps", default="")
        ap.add_argument("--drop-points", action="store_true")
        ns, _ = ap.parse_known_args(shlex.split(fault_args))
        ev["lidar_drop"] = _parse_win_list(ns.lidar_drop)
        ev["vio_drop"] = _parse_win_list(ns.vio_drop)
        ev["points_drop"] = _parse_win_list(ns.points_drop)
        ev["corridor"] = _parse_win_list(ns.corridor) + _parse_win_list(ns.corridor_narrow)
        for p in (ns.vio_jumps or "").split(","):
            if p.strip():
                toks = p.strip().split(":")
                try:
                    ev["vio_jumps"].append((float(toks[0]), "J %.1fm" % float(toks[1])))
                except Exception:
                    pass
        for p in (ns.vio_yaw_jumps or "").split(","):
            if p.strip():
                toks = p.strip().split(":")
                try:
                    ev["vio_yaw_jumps"].append((float(toks[0]), "YJ %s°" % toks[1]))
                except Exception:
                    pass
    if flight_args:
        ap2 = argparse.ArgumentParser(add_help=False)
        ap2.add_argument("--wind", default="")
        ap2.add_argument("--gusts", default="")
        ap2.add_argument("--pushes", default=None)
        ap2.add_argument("--yaw-turns", default=None)
        ap2.add_argument("--waypoints", default="")
        ns2, _ = ap2.parse_known_args(shlex.split(flight_args))
        ev["has_waypoints"] = bool(ns2.waypoints.strip())
        ev["wind"] = _parse_win_list(ns2.wind) + _parse_win_list(ns2.gusts)
        pushes_spec = ns2.pushes if ns2.pushes is not None else ("32.0:0.8:2.5:90,41.0:0.8:2.5:0" if profile == "faults" else "")
        yaw_spec = ns2.yaw_turns if ns2.yaw_turns is not None else ("50-62:360" if profile == "faults" else "")
        for p in (pushes_spec or "").split(","):
            if p.strip():
                toks = p.strip().split(":")
                try:
                    t_s, dur_s = float(toks[0]), float(toks[1])
                    ev["pushes"].append((t_s, t_s + dur_s))
                except Exception:
                    pass
        ev["yaw_turns"] = _parse_win_list(yaw_spec)
    elif profile == "faults":
        ev["pushes"] = [(32.0, 32.8), (41.0, 41.8)]
        ev["yaw_turns"] = [(50.0, 62.0)]
    return ev


def _sync_sup_offset(u, sup):
    """Return off_s so (sup['stamp'] + off_s) aligns with ULog seconds."""
    vo = get_ds(u, "vehicle_visual_odometry")
    if vo is not None and len(vo["timestamp"]) > 5 and "stamp" in sup:
        vo_tss = vo["timestamp_sample"].astype(float) * 1e-6
        sc = sup["stamp"]
        ok = np.isfinite(sc)
        if "source" in sup:
            ok = ok & (sup["source"] != "none")
        if np.any(ok):
            sc_ok = sc[ok]
            order = np.argsort(sc_ok, kind="mergesort")
            sc_ok = sc_ok[order]
            c0 = float(np.median(vo_tss) - np.median(sc_ok))
            has_px = ("pub_x" in sup and "pub_y" in sup and "position[0]" in vo and "position[1]" in vo)
            px_ok = sup["pub_x"][ok][order] if has_px else None
            py_ok = sup["pub_y"][ok][order] if has_px else None
            vo_x = vo["position[0]"].astype(float) if has_px else None
            vo_y = vo["position[1]"].astype(float) if has_px else None
            q_idx = np.linspace(0, len(vo_tss) - 1, 512, dtype=int) if len(vo_tss) > 512 else np.arange(len(vo_tss), dtype=int)
            vo_q = vo_tss[q_idx]
            n_bins = 7200
            counts = np.zeros(n_bins, dtype=np.int64)
            t_counts = np.zeros(n_bins, dtype=np.int64)
            lo_idx = np.searchsorted(sc_ok, vo_q - c0 - 180.0, side="left")
            hi_idx = np.searchsorted(sc_ok, vo_q - c0 + 180.0, side="right")
            for k_q, (v, l_i, h_i) in enumerate(zip(vo_q, lo_idx, hi_idx)):
                if h_i > l_i:
                    d = v - sc_ok[l_i:h_i] - c0
                    b = np.floor((d + 180.0) / 0.05).astype(np.int64)
                    m_b = (b >= 0) & (b < n_bins)
                    if np.any(m_b):
                        b_m = b[m_b]
                        t_counts += np.bincount(b_m, minlength=n_bins)
                        if has_px:
                            iq = int(q_idx[k_q])
                            vx_q, vy_q = vo_x[iq], vo_y[iq]
                            if np.isfinite(vx_q) and np.isfinite(vy_q):
                                xy_m = (
                                    (np.abs(px_ok[l_i:h_i][m_b] - vx_q) < 0.08)
                                    & (np.abs(py_ok[l_i:h_i][m_b] - vy_q) < 0.08)
                                )
                                w = np.where(xy_m, 65, 1)
                                counts += np.bincount(b_m, weights=w, minlength=n_bins).astype(np.int64)
                            else:
                                counts += np.bincount(b_m, minlength=n_bins)
                        else:
                            counts += np.bincount(b_m, minlength=n_bins)
            if np.any(t_counts > 0):
                counts2 = counts[:-1] + counts[1:]
                center_dist = np.abs(np.arange(n_bins - 1, dtype=np.float64) - 3599.0)
                ranked = np.lexsort((center_dist, -counts2))
                cands = []
                for b in ranked:
                    if counts2[b] <= 0:
                        break
                    w0, w1 = float(t_counts[b]), float(t_counts[b + 1])
                    b_cen = ((b + 0.5) * w0 + (b + 1.5) * w1) / (w0 + w1) if (w0 + w1) > 0.0 else (b + 1.0)
                    cand_off = c0 + (-180.0 + b_cen * 0.05)
                    if all(abs(cand_off - prev) >= 0.06 for prev in cands):
                        cands.append(cand_off)
                        if len(cands) >= 40:
                            break
                best_score = None
                best_off = None
                for cand_off in cands:
                    tgt = vo_tss - cand_off
                    idx = np.searchsorted(sc_ok, tgt)
                    i_lo = np.clip(idx - 1, 0, len(sc_ok) - 1)
                    i_hi = np.clip(idx, 0, len(sc_ok) - 1)
                    d_lo = np.abs(sc_ok[i_lo] - tgt)
                    d_hi = np.abs(sc_ok[i_hi] - tgt)
                    best_i = np.where(d_lo <= d_hi, i_lo, i_hi)
                    best_dt = np.minimum(d_lo, d_hi)
                    m = best_dt <= 0.03
                    n_m = int(np.sum(m))
                    if n_m < 3:
                        continue
                    off_ref = float(np.median(vo_tss[m] - sc_ok[best_i[m]]))
                    if has_px:
                        err_xy = np.hypot(px_ok[best_i[m]] - vo_x[m], py_ok[best_i[m]] - vo_y[m])
                        fin = np.isfinite(err_xy)
                        med_err = round(float(np.median(err_xy[fin])), 5) if np.any(fin) else 1e9
                    else:
                        med_err = round(float(np.median(best_dt[m])), 5)
                    score_val = (med_err, -n_m)
                    if best_score is None or score_val < best_score:
                        best_score = score_val
                        best_off = off_ref
                if best_off is not None:
                    return best_off
                return c0
    lp = get_ds(u, "vehicle_local_position")
    if lp is not None and "ekf_x" in sup:
        t_lp = lp["timestamp"].astype(float) * 1e-6
        t_sup = sup["t"]
        return float(t_lp[0] - t_sup[0])
    return 0.0


def plot_ekf_traj(args, u, sc, sup, ekf_csv, vio_csv, ev, out_path):
    lp = get_ds(u, "vehicle_local_position")
    st = get_ds(u, "vehicle_status")
    gt = get_ds(u, "vehicle_local_position_groundtruth")
    aid_p = get_ds(u, "estimator_aid_src_ev_pos")
    esf = get_ds(u, "estimator_status_flags")

    t_lp = lp["timestamp"].astype(float) * 1e-6
    t_st = st["timestamp"].astype(float) * 1e-6
    ist = np.clip(np.searchsorted(t_st, t_lp, side="right") - 1, 0, len(t_st) - 1)
    armed = (st["arming_state"][ist] == 2)
    hgt = np.where(lp["dist_bottom_valid"] > 0, lp["dist_bottom"], -lp["z"])
    air = armed & (hgt > 0.5)
    hover = armed & (hgt > 1.0)
    t_air = float(t_lp[air][0]) if np.any(air) else float(t_lp[0])
    t_end = float(t_lp[air][-1]) if np.any(air) else float(t_lp[-1])
    if hover.sum() >= 20:
        th0 = float(t_lp[hover][0]) + 3.0
        th1 = float(t_lp[hover][-1]) - 2.0
        t_air0 = float(t_lp[hover][0])
    else:
        th0, th1 = t_air, t_end
        t_air0 = t_air

    # Shift flight-profile windows (timed from t_air0) into t_air-relative time
    dt_air0 = t_air0 - t_air
    has_gt = (gt is not None and len(gt["timestamp"]) > 20)

    # Time slice for plotting: [t_air - 3, t_end + 3]
    m_p = (t_lp >= t_air - 3.0) & (t_lp <= t_end + 3.0)
    tp = t_lp[m_p]
    tr = tp - t_air
    ex, ey, ez = lp["x"][m_p].astype(float), lp["y"][m_p].astype(float), lp["z"][m_p].astype(float)
    eh = lp["heading"][m_p].astype(float) if "heading" in lp else np.zeros_like(ex)
    db = np.where(lp["dist_bottom_valid"][m_p] > 0, lp["dist_bottom"][m_p].astype(float), np.nan)

    # Start-align origin at th0
    i_th0 = int(np.clip(np.searchsorted(tp, th0), 0, len(tp) - 1))
    ex0, ey0 = ex[i_th0], ey[i_th0]
    ex_a, ey_a = ex - ex0, ey - ey0

    if has_gt:
        t_gt = gt["timestamp"].astype(float) * 1e-6
        gx = np.interp(tp, t_gt, gt["x"].astype(float))
        gy = np.interp(tp, t_gt, gt["y"].astype(float))
        gz = np.interp(tp, t_gt, gt["z"].astype(float))
        gh = np.interp(tp, t_gt, np.unwrap(gt["heading"].astype(float))) if "heading" in gt else np.zeros_like(gx)
        gx0, gy0 = gx[i_th0], gy[i_th0]
        gx_a, gy_a = gx - gx0, gy - gy0
        err_ekf = np.hypot(ex_a - gx_a, ey_a - gy_a)
        err_z_raw = (-ez) - (-gz)
        err_z = ((-ez) - (-ez[i_th0])) - ((-gz) - (-gz[i_th0]))
        err_db = db - (-gz)
        d0_yaw = math.atan2(math.sin(eh[i_th0] - gh[i_th0]), math.cos(eh[i_th0] - gh[i_th0]))
        err_yaw_deg = np.degrees(_wrap_pi_arr(eh - gh - d0_yaw))
    else:
        gx_a = gy_a = err_ekf = err_z = err_z_raw = err_db = err_yaw_deg = None

    # VIO ENU -> NED reconciliation
    vio_n = vio_e = vio_tr = vio_err = None
    if vio_csv is not None and "vio_x" in vio_csv and "vio_y" in vio_csv:
        t_v = vio_csv["t"]
        # vio_eval_px4 uses ROS sim time; align with ULog using ekf_eval.csv if available else t_lp offset
        v_off = 0.0
        if ekf_csv is not None and "t" in ekf_csv and "ekf_n" in ekf_csv and len(ekf_csv["t"]) > 10:
            # Match EKF N peak/start against ULog lp
            v_off = float(t_lp[0] - ekf_csv["t"][0])
            # Better: find time shift matching ULog lp["x"] vs ekf_csv["ekf_n"]
            if len(ekf_csv["t"]) > 20:
                t_e0 = float(ekf_csv["t"][0])
                # ULog start vs ROS clock start when flying starts
                fly_e = ekf_csv["truth_z"] > (np.median(ekf_csv["truth_z"][:10]) + 0.5)
                if np.any(fly_e):
                    t_e_air = float(ekf_csv["t"][fly_e][0])
                    v_off = t_air - t_e_air
        else:
            v_off = t_air - t_v[0]
        tv_u = t_v + v_off
        mv = (tv_u >= t_air - 3.0) & (tv_u <= t_end + 3.0)
        if np.any(mv):
            # Gazebo ENU -> PX4 NED: N = vio_y, E = vio_x
            vn_raw = vio_csv["vio_y"][mv]
            ve_raw = vio_csv["vio_x"][mv]
            tv_u_m = tv_u[mv]
            j0 = int(np.clip(np.searchsorted(tv_u_m, th0), 0, len(tv_u_m) - 1))
            # Align VIO at th0 to ground truth (or EKF)
            ref_n0 = gx_a[i_th0] if has_gt else ex_a[i_th0]
            ref_e0 = gy_a[i_th0] if has_gt else ey_a[i_th0]
            vio_n = vn_raw - vn_raw[j0] + ref_n0
            vio_e = ve_raw - ve_raw[j0] + ref_e0
            vio_tr = tv_u_m - t_air
            if "err" in vio_csv:
                vio_err = vio_csv["err"][mv]

    # Supervisor CSV sync
    sup_tr = sup_src = sup_hov = sup_innov = sup_ref_n = sup_ref_e = sup_rk = sup_pyaw_err = sup_reanc = None
    if sup is not None and "t" in sup:
        off_s = _sync_sup_offset(u, sup)
        ts_u = sup["t"] + off_s
        ms = (ts_u >= t_air - 3.0) & (ts_u <= t_end + 3.0)
        if np.any(ms):
            sup_tr = ts_u[ms] - t_air
            sup_src = sup["source"][ms]
            sup_hov = sup["hover"][ms]
            sup_innov = sup["innov_m"][ms]
            sup_rk = sup["lidar_rank"][ms]
            sup_reanc = sup["reanchors"][ms]
            # Align ref_x/y relative to EKF origin at th0
            sup_ref_n = sup["ref_x"][ms] - ex0
            sup_ref_e = sup["ref_y"][ms] - ey0
            if "pub_yaw" in sup and "ekf_yaw" in sup:
                sup_pyaw_err = np.degrees(_wrap_pi_arr(sup["pub_yaw"][ms] - sup["ekf_yaw"][ms]))

    fig = plt.figure(figsize=(15.0, 10.0), dpi=args.dpi)
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.15, 1.35], hspace=0.30, wspace=0.22,
                           left=0.06, right=0.98, top=0.88, bottom=0.06)

    # --- Left panel: XY Trajectory (East on X, North on Y) ---
    ax_xy = fig.add_subplot(gs[:, 0])
    bx_e = [ey_a]
    bx_n = [ex_a]
    if has_gt:
        ax_xy.plot(gy_a, gx_a, color="black", lw=1.6, label="Truth", zorder=3)
        bx_e.append(gy_a)
        bx_n.append(gx_a)
    ax_xy.plot(ey_a, ex_a, color="tab:blue", lw=1.5, label="EKF", zorder=4)
    if sup_ref_n is not None:
        m_r3 = (sup_src == "lidar") & np.isfinite(sup_ref_n) & np.isfinite(sup_ref_e)
        m_r2 = (sup_src == "lidar_r2") & np.isfinite(sup_ref_n) & np.isfinite(sup_ref_e)
        if np.any(m_r3):
            ax_xy.scatter(sup_ref_e[m_r3], sup_ref_n[m_r3], s=10, color="tab:green", marker="o", alpha=0.45, label="Lidar r3 ref", zorder=2)
            bx_e.append(sup_ref_e[m_r3])
            bx_n.append(sup_ref_n[m_r3])
        if np.any(m_r2):
            ax_xy.scatter(sup_ref_e[m_r2], sup_ref_n[m_r2], s=18, color="tab:cyan", marker="^", alpha=0.70, label="Lidar r2 ref", zorder=3)
            bx_e.append(sup_ref_e[m_r2])
            bx_n.append(sup_ref_n[m_r2])

    ax_xy.scatter([ey_a[i_th0]], [ex_a[i_th0]], s=80, color="lime", edgecolors="k", marker="*", zorder=6, label="Hover start")
    ax_xy.scatter([ey_a[-1]], [ex_a[-1]], s=45, color="navy", marker="s", zorder=6, label="End")

    # EKF xy_reset markers
    rst_xy_mask = np.diff(lp["xy_reset_counter"][m_p].astype(int), prepend=lp["xy_reset_counter"][m_p][0]) > 0
    if np.any(rst_xy_mask):
        ax_xy.scatter(ey_a[rst_xy_mask], ex_a[rst_xy_mask], s=55, color="red", marker="x", lw=1.5, zorder=7, label="EKF xy_rst")

    if args.profile in ("faults", "hover3m", ""):
        circ = mpatches.Circle((0.0, 0.0), args.p95_thresh, fill=False, ec="red", ls="--", lw=1.1, alpha=0.7, label="%.2f m target" % args.p95_thresh)
        ax_xy.add_patch(circ)
        bx_e.append(np.array([-args.p95_thresh, args.p95_thresh]))
        bx_n.append(np.array([-args.p95_thresh, args.p95_thresh]))

    all_e = np.concatenate([np.asarray(v, float) for v in bx_e])
    all_n = np.concatenate([np.asarray(v, float) for v in bx_n])
    all_e = all_e[np.isfinite(all_e)]
    all_n = all_n[np.isfinite(all_n)]
    e_min, e_max = (float(all_e.min()), float(all_e.max())) if len(all_e) else (-0.5, 0.5)
    n_min, n_max = (float(all_n.min()), float(all_n.max())) if len(all_n) else (-0.5, 0.5)
    span_e = max(e_max - e_min, 0.5)
    span_n = max(n_max - n_min, 0.5)
    pad = max(0.35, 0.15 * max(span_e, span_n))
    e_lo, e_hi = e_min - pad, e_max + pad
    n_lo, n_hi = n_min - pad - 0.25 * max(span_n, 1.0), n_max + pad

    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlim(e_lo, e_hi)
    ax_xy.set_ylim(n_lo, n_hi)
    ax_xy.set_autoscale_on(False)

    if vio_n is not None:
        ax_xy.plot(vio_e, vio_n, color="tab:orange", lw=1.0, ls="--", alpha=0.8, label="VIO (ENU->NED)", zorder=2)
        out_m = (vio_e < e_lo) | (vio_e > e_hi) | (vio_n < n_lo) | (vio_n > n_hi)
        if np.any(out_m):
            if vio_err is not None and np.any(np.isfinite(vio_err)):
                vio_max = float(np.nanmax(vio_err))
            else:
                vio_max = float(np.nanmax(np.hypot(vio_e, vio_n)))
            ax_xy.text(0.02, 0.98, "VIO clipped (max=%.1f m)" % vio_max, transform=ax_xy.transAxes,
                       fontsize=7.5, color="darkorange", va="top", ha="left",
                       bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="tab:orange", alpha=0.88))

    ax_xy.grid(True, alpha=0.3)
    ax_xy.set_xlabel("East (m, start-aligned)")
    ax_xy.set_ylabel("North (m, start-aligned)")
    ax_xy.set_title("XY Trajectory (PX4 NED)")
    ax_xy.legend(loc="upper right", fontsize=8, framealpha=0.88)

    # KPI summary box
    if "err" not in sc:
        p95 = sc["ekf_p95"]
        p95_tag = "N/A" if not math.isfinite(p95) else ("PASS" if p95 < args.p95_thresh else "FAIL")
        if ev.get("has_waypoints") or args.profile == "square":
            row3_line = "Waypoints run | Yaw max=%.1f deg" % sc.get("yaw_max_deg", float("nan"))
        else:
            row3_line = "Hover hold p95=%.3f m | Yaw max=%.1f deg" % (sc["hov_p95"], sc.get("yaw_max_deg", float("nan")))
        kpi_lines = [
            "EKF p50=%.3f  p95=%.3f m [%s < %.2f]" % (sc["ekf_p50"], p95, p95_tag, args.p95_thresh),
            "EKF max=%.3f  fin=%.3f  fit_p95=%.3f m" % (sc["ekf_max"], sc["ekf_fin"], sc.get("ekf_fit_p95", float("nan"))),
            row3_line,
            "Step=%.3f (exc %.3f) m | mot20ms=%.3f" % (sc["ekf_step_raw"], sc["ekf_step_exc"], sc["mot_step20"]),
            "Rst xy=%d/%d vxy=%d hdg=%d | EV=%.0f%%" % (
                sc["xy_rst"], sc.get("xy_rst_air", sc["xy_rst"]), sc["vxy_rst"], sc["hdg_rst"], sc["ev_fused_pct"]),
        ]
    else:
        kpi_lines = ["ULog score err: %s" % sc["err"]]
    ax_xy.text(0.02, 0.02, "\n".join(kpi_lines), transform=ax_xy.transAxes, fontsize=8.0,
               family="monospace", va="bottom", ha="left",
               bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.92))

    # --- Right R1..R4 stacked time series ---
    ax_r1 = fig.add_subplot(gs[0, 1])
    ax_r2 = fig.add_subplot(gs[1, 1], sharex=ax_r1)
    ax_r3 = fig.add_subplot(gs[2, 1], sharex=ax_r1)
    ax_r4 = fig.add_subplot(gs[3, 1], sharex=ax_r1)

    # Fault-window shading helper
    def shade_axes(axes_list):
        shade_specs = [
            (ev["lidar_drop"], "#ffcccc", 0.25, "lidar_drop"),
            (ev["vio_drop"], "#e0d0ff", 0.25, "vio_drop"),
            (ev["points_drop"], "#ebd6ff", 0.22, "pts_drop"),
            (ev["corridor"], "#cceeff", 0.28, "corridor"),
            ([(a + dt_air0, b + dt_air0) for a, b in ev["wind"]], "#ffe5b4", 0.30, "wind/gust"),
            ([(a + dt_air0, b + dt_air0) for a, b in ev["pushes"]], "#ffd28a", 0.40, "push"),
            ([(a + dt_air0, b + dt_air0) for a, b in ev["yaw_turns"]], "#e8f4f8", 0.35, "yaw_turn"),
        ]
        seen = set()
        ev_lines = []
        for tj, txt in ev["vio_jumps"] + ev["vio_yaw_jumps"]:
            ev_lines.append((tj, txt, "crimson", "--"))
        for tr_v in ev["vio_restart"]:
            ev_lines.append((tr_v + dt_air0, "VR", "purple", "-."))
        ev_lines.sort(key=lambda item: item[0])
        for ax in axes_list:
            for wins, col, al, lbl in shade_specs:
                for a_w, b_w in wins:
                    use_lbl = lbl if (ax is ax_r1 and lbl not in seen) else None
                    if use_lbl:
                        seen.add(lbl)
                    ax.axvspan(a_w, b_w, color=col, alpha=al, lw=0, label=use_lbl, zorder=0)
            prev_t = -1e9
            tier = 0
            for t_ev, txt, col, ls in ev_lines:
                ax.axvline(t_ev, color=col, ls=ls, lw=0.9, alpha=0.78, zorder=2)
                if ax is ax_r1:
                    if t_ev - prev_t < 6.0:
                        tier = 1 - tier
                    else:
                        tier = 0
                    y_txt = 0.97 if tier == 0 else 0.78
                    prev_t = t_ev
                    ax.text(t_ev, y_txt, txt, transform=ax.get_xaxis_transform(), fontsize=7,
                            color=col, rotation=90 if txt != "VR" else 0, va="top", ha="right")

    shade_axes([ax_r1, ax_r2, ax_r3, ax_r4])

    # R1: XY Error
    if err_ekf is not None:
        ax_r1.plot(tr, err_ekf, color="tab:blue", lw=1.3, label="EKF XY err")
    if vio_err is not None and vio_tr is not None:
        ax_r1.plot(vio_tr, vio_err, color="tab:orange", lw=1.0, ls="--", alpha=0.8, label="VIO err")
    if sup_innov is not None and sup_tr is not None:
        ok_in = np.isfinite(sup_innov)
        ax_r1.plot(sup_tr[ok_in], sup_innov[ok_in], color="teal", lw=0.9, ls=":", label="sup innov_m")
    ax_r1.axhline(args.p95_thresh, color="red", ls="--", lw=1.1, label="%.2f m target" % args.p95_thresh)
    y_ref = max([
        args.p95_thresh * 1.5,
        float(np.nanmax(err_ekf)) if err_ekf is not None and np.any(np.isfinite(err_ekf)) else 0.0,
        float(np.nanmax(sup_innov)) if sup_innov is not None and np.any(np.isfinite(sup_innov)) else 0.0,
        0.35,
    ])
    vio_err_max = float(np.nanmax(vio_err)) if vio_err is not None and np.any(np.isfinite(vio_err)) else 0.0
    if vio_err is not None and np.any(np.isfinite(vio_err)) and vio_err_max <= max(2.0, 2.5 * y_ref):
        y_ref = max(y_ref, vio_err_max)
    y_top = 1.25 * y_ref
    ax_r1.set_ylim(0.0, y_top)
    vio_clipped_r1 = (vio_err is not None and np.any(np.isfinite(vio_err)) and vio_err_max > y_top)
    if "ekf_p95" in sc and math.isfinite(sc["ekf_p95"]):
        ax_r1.axhline(sc["ekf_p95"], color="tab:blue", ls=":", lw=1.0)
        badge = "p95=%.3fm" % sc["ekf_p95"]
        if vio_clipped_r1:
            badge += " | VIO err clipped (max=%.1f m)" % vio_err_max
        ax_r1.text(0.99, 0.94, badge, transform=ax_r1.transAxes,
                   ha="right", va="top", fontsize=7.5, color="tab:blue",
                   bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))
    elif vio_clipped_r1:
        ax_r1.text(0.99, 0.94, "VIO err clipped (max=%.1f m)" % vio_err_max, transform=ax_r1.transAxes,
                   ha="right", va="top", fontsize=7.5, color="darkorange",
                   bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))
    ax_r1.set_ylabel("XY err (m)")
    ax_r1.grid(True, alpha=0.3)
    ax_r1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=5, fontsize=7.0, framealpha=0.88)

    # R2: Z / Altitude
    if err_z is not None:
        ax_r2.plot(tr, err_z, color="tab:blue", lw=1.2, label="EKF Z err (aligned)")
        if err_z_raw is not None:
            ax_r2.plot(tr, err_z_raw, color="0.55", lw=0.8, ls="--", alpha=0.75,
                       label="EKF Z err (raw, med %+.2fm)" % float(np.median(err_z_raw)))
        if np.any(np.isfinite(err_db)):
            ax_r2.plot(tr, err_db, color="tab:cyan", lw=0.9, alpha=0.8, label="dist_bottom err")
        ax_r2.axhline(0.0, color="0.4", ls="--", lw=0.8)
        ax_r2.set_ylabel("Z err (m)")
    else:
        ax_r2.plot(tr, -ez, color="tab:blue", lw=1.2, label="EKF alt (-z)")
        if np.any(np.isfinite(db)):
            ax_r2.plot(tr, db, color="tab:cyan", lw=0.9, label="dist_bottom")
        ax_r2.set_ylabel("Alt (m)")
    ax_r2.grid(True, alpha=0.3)
    ax_r2.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # R3: Yaw Error
    if err_yaw_deg is not None:
        ax_r3.plot(tr, err_yaw_deg, color="tab:blue", lw=1.2, label="EKF yaw err")
        ax_r3.axhline(0.0, color="0.4", ls="--", lw=0.8)
        ax_r3.set_ylabel("Yaw err (deg)")
    else:
        ax_r3.plot(tr, np.degrees(eh), color="tab:blue", lw=1.2, label="EKF heading")
        ax_r3.set_ylabel("Yaw (deg)")
    if sup_pyaw_err is not None and sup_tr is not None:
        ok_y = np.isfinite(sup_pyaw_err)
        ax_r3.plot(sup_tr[ok_y], sup_pyaw_err[ok_y], color="purple", lw=0.9, alpha=0.75, label="pub-ekf yaw")
    hdg_rst_mask = np.diff(lp["heading_reset_counter"][m_p].astype(int), prepend=lp["heading_reset_counter"][m_p][0]) > 0
    for xt in tr[hdg_rst_mask]:
        ax_r3.axvline(xt, color="red", lw=1.0, alpha=0.8)
    ax_r3.grid(True, alpha=0.3)
    ax_r3.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # R4: Source-State & EV Fusion Timeline
    src_colors = {
        "lidar_hover": ("#1b7837", "lidar (hover)"),
        "lidar": ("#4dac26", "lidar"),
        "lidar_r2": ("#00bcd4", "lidar_r2"),
        "vio": ("#ff9800", "vio"),
        "holdover": ("#ffd54f", "holdover"),
        "none": ("#ef5350", "none"),
    }
    if sup_tr is not None and len(sup_tr) > 1:
        dt_med = float(np.median(np.diff(sup_tr))) if len(sup_tr) > 1 else 0.125
        for k in range(len(sup_tr)):
            s_name = str(sup_src[k])
            if s_name == "lidar" and sup_hov[k] > 0.5:
                s_name = "lidar_hover"
            col = src_colors.get(s_name, ("0.7", s_name))[0]
            t_b = sup_tr[k + 1] if k + 1 < len(sup_tr) else sup_tr[k] + dt_med
            ax_r4.axvspan(sup_tr[k], min(t_b, sup_tr[k] + 0.5), ymin=0.25, ymax=0.70, color=col, alpha=0.85, lw=0)
        if sup_reanc is not None:
            ra = np.diff(sup_reanc, prepend=sup_reanc[0]) > 0
            if np.any(ra):
                ax_r4.scatter(sup_tr[ra], np.full(ra.sum(), 0.96), marker="v", s=24, color="black", zorder=5, label="reanchor")
    elif esf is not None and "cs_ev_pos" in esf:
        te = esf["timestamp"].astype(float) * 1e-6 - t_air
        me = (te >= -3.0) & (te <= tr[-1] + 3.0)
        for k in np.nonzero(me)[0]:
            col = "#4dac26" if esf["cs_ev_pos"][k] > 0 else ("#ff9800" if esf["cs_opt_flow"][k] > 0 else "#ef5350")
            t_b = te[k + 1] if k + 1 < len(te) else te[k] + 0.2
            ax_r4.axvspan(te[k], t_b, ymin=0.25, ymax=0.70, color=col, alpha=0.8, lw=0)

    # Bottom binary strip: estimator_aid_src_ev_pos.fused
    if aid_p is not None and len(aid_p["timestamp"]) > 0:
        ta = aid_p["timestamp"].astype(float) * 1e-6 - t_air
        ma = (ta >= -3.0) & (ta <= tr[-1] + 3.0)
        idx_a = np.nonzero(ma)[0]
        for k in idx_a:
            col = "#2e7d32" if aid_p["fused"][k] > 0 else "#c62828"
            t_b = ta[k + 1] if k + 1 < len(ta) else ta[k] + 0.15
            ax_r4.axvspan(ta[k], min(t_b, ta[k] + 0.4), ymin=0.03, ymax=0.20, color=col, alpha=0.9, lw=0)

    patches = [mpatches.Patch(color=c, label=lbl) for _, (c, lbl) in src_colors.items()]
    patches.append(Line2D([], [], marker="v", color="black", linestyle="None", markersize=5, label="reanchor"))
    ax_r4.legend(handles=patches, loc="upper right", fontsize=6.8, ncol=7, framealpha=0.88)
    ax_r4.set_ylim(0.0, 1.32)
    ax_r4.set_yticks([0.15, 0.63])
    ax_r4.set_yticklabels(["EV fused", "Source"], fontsize=8)
    ax_r4.set_xlabel("Time since airborne (s)")
    ax_r4.set_xlim(max(-3.0, tr[0]), tr[-1] + 1.0)
    ax_r4.grid(True, axis="x", alpha=0.3)

    for ax in (ax_r1, ax_r2, ax_r3):
        plt.setp(ax.get_xticklabels(), visible=False)

    fig.suptitle("PX4 EKF2 + Supervisor Diagnostics — %s (%s)" % (args.tag, os.path.basename(args.ulog)),
                 y=0.98, fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)
    print("supervisor_plot: saved %s" % out_path, flush=True)


def _select_snapshots(snaps, k=3):
    if not snaps:
        return []
    if len(snaps) <= k:
        return snaps
    picked = []
    used_idx = set()

    def pick(idx):
        if idx is not None and idx not in used_idx:
            used_idx.add(idx)
            picked.append(snaps[idx])

    # 1. init or earliest rank-3
    i_init = next((i for i, s in enumerate(snaps) if s.get("status") == "init"), None)
    if i_init is None:
        i_init = next((i for i, s in enumerate(snaps) if s.get("rank") == 3), 0)
    pick(i_init)

    # 2. relock or largest prior->icp correction
    i_rel = next((i for i, s in enumerate(snaps) if i not in used_idx and s.get("status") == "relock"), None)
    if i_rel is None:
        best_d, best_i = -1.0, None
        for i, s in enumerate(snaps):
            if i in used_idx:
                continue
            p_icp = s.get("prior_icp", s.get("pose_map"))
            p_map = s.get("pose_map")
            if p_icp and p_map:
                d = math.hypot(p_map[0] - p_icp[0], p_map[1] - p_icp[1])
                if d > best_d:
                    best_d, best_i = d, i
        i_rel = best_i
    pick(i_rel)

    # 3. rank==2 corridor / low_rank / outlier / mid-late rank-3
    i_3 = next((i for i, s in enumerate(snaps) if i not in used_idx and s.get("rank") == 2), None)
    if i_3 is None:
        i_3 = next((i for i, s in enumerate(snaps) if i not in used_idx and s.get("status") in ("low_rank", "outlier", "relock_far")), None)
    if i_3 is None:
        i_3 = len(snaps) - 1 if (len(snaps) - 1) not in used_idx else next((i for i in range(len(snaps)) if i not in used_idx), None)
    pick(i_3)

    while len(picked) < k:
        nxt = next((i for i in range(len(snaps)) if i not in used_idx), None)
        if nxt is None:
            break
        pick(nxt)
    picked.sort(key=lambda s: s.get("t_scan", 0.0))
    return picked[:k]


def plot_lidar_icp(args, gmap, snaps, out_path):
    sel = _select_snapshots(snaps, k=args.ticks)
    if not sel:
        print("supervisor_plot: no scan snapshots for Plot 2", flush=True)
        return
    K = len(sel)
    fig = plt.figure(figsize=(5.0 * K, 10.5), dpi=args.dpi)
    gs = gridspec.GridSpec(3, K, hspace=0.34, wspace=0.25, left=0.06, right=0.97, top=0.91, bottom=0.06)

    dxs = np.linspace(-0.6, 0.6, 25)
    dys = np.linspace(-0.6, 0.6, 25)
    dyaws_deg = np.linspace(-6.0, 6.0, 25)
    t0 = snaps[0].get("t_scan", 0.0)

    for col, s in enumerate(sel):
        pose = np.array(s["pose_map"], float)
        prior_icp = np.array(s.get("prior_icp", pose), float)
        prior_ekf = np.array(s.get("prior_ekf", pose), float)
        L = np.array(s.get("L", []), float)
        t_rel = s.get("t_scan", 0.0) - t0

        # Row 0: GridMap dist/occ + aligned scan
        ax0 = fig.add_subplot(gs[0, col])
        x_lo, x_hi = pose[0] - 7.5, pose[0] + 7.5
        y_lo, y_hi = pose[1] - 7.5, pose[1] + 7.5
        ix0 = max(0, int(math.floor((x_lo - gmap.origin[0]) / gmap.res)))
        ix1 = min(gmap.nx, int(math.ceil((x_hi - gmap.origin[0]) / gmap.res)))
        iy0 = max(0, int(math.floor((y_lo - gmap.origin[1]) / gmap.res)))
        iy1 = min(gmap.ny, int(math.ceil((y_hi - gmap.origin[1]) / gmap.res)))
        if ix1 > ix0 and iy1 > iy0:
            ext = [
                gmap.origin[0] + ix0 * gmap.res, gmap.origin[0] + ix1 * gmap.res,
                gmap.origin[1] + iy0 * gmap.res, gmap.origin[1] + iy1 * gmap.res,
            ]
            ax0.imshow(np.clip(gmap.dist[iy0:iy1, ix0:ix1], 0.0, 1.5), origin="lower", extent=ext,
                       cmap="viridis_r", alpha=0.55, vmin=0.0, vmax=1.5)
            occ_y, occ_x = np.nonzero(gmap.occ[iy0:iy1, ix0:ix1])
            if len(occ_x):
                ox_w = gmap.origin[0] + (ix0 + occ_x + 0.5) * gmap.res
                oy_w = gmap.origin[1] + (iy0 + occ_y + 0.5) * gmap.res
                ax0.scatter(ox_w, oy_w, s=2, c="black", alpha=0.65, linewidths=0)

        if len(L):
            W_icp = L @ rot2(pose[2]).T + pose[:2]
            ok, d, _, _, _ = gmap.lookup(W_icp)
            inl_m = ok & (d < 0.10)
            if math.hypot(prior_icp[0] - pose[0], prior_icp[1] - pose[1]) > 0.03 or abs(prior_icp[2] - pose[2]) > math.radians(0.5):
                W_pr = L @ rot2(prior_icp[2]).T + prior_icp[:2]
                ax0.scatter(W_pr[:, 0], W_pr[:, 1], s=4, c="0.6", alpha=0.35, label="prior scan")
            if np.any(inl_m):
                ax0.scatter(W_icp[inl_m, 0], W_icp[inl_m, 1], s=7, c="lime", edgecolors="none", label="inlier (<0.1m)")
            if np.any(~inl_m):
                ax0.scatter(W_icp[~inl_m, 0], W_icp[~inl_m, 1], s=8, c="red", edgecolors="none", label="outlier")

        # Pose arrows
        ax0.arrow(prior_icp[0], prior_icp[1], 0.6 * math.cos(prior_icp[2]), 0.6 * math.sin(prior_icp[2]),
                  head_width=0.18, color="0.45", length_includes_head=True, zorder=5)
        ax0.arrow(pose[0], pose[1], 0.6 * math.cos(pose[2]), 0.6 * math.sin(pose[2]),
                  head_width=0.18, color="cyan", length_includes_head=True, zorder=6)
        u_perp = s.get("u_perp")
        if s.get("rank") == 2 and u_perp is not None:
            ax0.arrow(pose[0], pose[1], 1.2 * float(u_perp[0]), 1.2 * float(u_perp[1]),
                      head_width=0.2, color="magenta", length_includes_head=True, zorder=7)

        dxy_m = math.hypot(pose[0] - prior_ekf[0], pose[1] - prior_ekf[1])
        dyaw_d = math.degrees(math.atan2(math.sin(pose[2] - prior_ekf[2]), math.cos(pose[2] - prior_ekf[2])))
        lxy = s.get("lxy", [0.0, 0.0])
        ax0.set_xlim(x_lo, x_hi)
        ax0.set_ylim(y_lo, y_hi)
        ax0.set_aspect("equal")
        ax0.set_title("t=%.1fs | %s | r=%s | inl=%.0f%% (%d/%d)\nlxy=[%.1f,%.1f] thr=%.1f | dxy=%.2fm dyaw=%+.1f°" % (
            t_rel, s.get("status", "?"), s.get("rank", "?"), 100.0 * s.get("inl", 0.0),
            s.get("n", 0), s.get("n_raw", 0), lxy[0], lxy[1], s.get("thr", 0.0), dxy_m, dyaw_d), fontsize=8.5)
        ax0.set_xlabel("Map X (m)", fontsize=8)
        if col == 0:
            ax0.set_ylabel("Map Y (m)", fontsize=8)
            ax0.legend(loc="upper right", fontsize=7, framealpha=0.85)

        # Row 1: (dx, dy) score surface
        ax1 = fig.add_subplot(gs[1, col])
        if len(L):
            Zxy = np.zeros((len(dys), len(dxs)), float)
            for iy, dy in enumerate(dys):
                for ix, dx in enumerate(dxs):
                    Zxy[iy, ix] = score(gmap, L, [pose[0] + dx, pose[1] + dy, pose[2]], sigma=0.15)
            im1 = ax1.contourf(dxs, dys, Zxy, levels=16, cmap="inferno")
            ax1.contour(dxs, dys, Zxy, levels=8, colors="white", linewidths=0.4, alpha=0.5)
            plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
            ax1.scatter([0.0], [0.0], marker="*", s=90, c="cyan", edgecolors="k", zorder=6)
            ax1.scatter([prior_icp[0] - pose[0]], [prior_icp[1] - pose[1]], marker="+", s=70, c="lime", lw=1.5, zorder=6)
            ax1.text(0.03, 0.95, "peak=%.2f" % float(Zxy.max()), transform=ax1.transAxes, va="top",
                     fontsize=8, color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5))
        ax1.set_xlim(-0.6, 0.6)
        ax1.set_ylim(-0.6, 0.6)
        ax1.set_xlabel("dx (m)", fontsize=8)
        if col == 0:
            ax1.set_ylabel("dy (m)", fontsize=8)

        # Row 2: (dx, dyaw) score surface
        ax2 = fig.add_subplot(gs[2, col])
        if len(L):
            Zxa = np.zeros((len(dyaws_deg), len(dxs)), float)
            for ia, da_deg in enumerate(dyaws_deg):
                da = math.radians(da_deg)
                for ix, dx in enumerate(dxs):
                    Zxa[ia, ix] = score(gmap, L, [pose[0] + dx, pose[1], pose[2] + da], sigma=0.15)
            im2 = ax2.contourf(dxs, dyaws_deg, Zxa, levels=16, cmap="inferno")
            ax2.contour(dxs, dyaws_deg, Zxa, levels=8, colors="white", linewidths=0.4, alpha=0.5)
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
            ax2.scatter([0.0], [0.0], marker="*", s=90, c="cyan", edgecolors="k", zorder=6)
            da_pr = math.degrees(math.atan2(math.sin(prior_icp[2] - pose[2]), math.cos(prior_icp[2] - pose[2])))
            ax2.scatter([prior_icp[0] - pose[0]], [da_pr], marker="+", s=70, c="lime", lw=1.5, zorder=6)
            ax2.text(0.03, 0.95, "inl=%.0f%% dyaw=%+.1f°" % (100.0 * s.get("inl", 0.0), dyaw_d),
                     transform=ax2.transAxes, va="top", fontsize=8, color="white",
                     bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5))
        ax2.set_xlim(-0.6, 0.6)
        ax2.set_ylim(-6.0, 6.0)
        ax2.set_xlabel("dx (m)", fontsize=8)
        if col == 0:
            ax2.set_ylabel("dyaw (deg)", fontsize=8)

    fig.suptitle("2D Lidar ICP Scan-to-Map Diagnostics — %s" % args.tag, fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)
    print("supervisor_plot: saved %s" % out_path, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ulog", required=True)
    ap.add_argument("--out-dir", default="diag_plots/cycle_latest")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sup-dir", default="")
    ap.add_argument("--sup-csv", default="")
    ap.add_argument("--lidar-csv", default="")
    ap.add_argument("--scan-log", default="")
    ap.add_argument("--ekf-csv", default="")
    ap.add_argument("--vio-csv", default="")
    ap.add_argument("--lidar-map", default="")
    ap.add_argument("--profile", default="")
    ap.add_argument("--fault-args", default="")
    ap.add_argument("--flight-args", default="")
    ap.add_argument("--vio-off", default="")
    ap.add_argument("--vio-restart", default="")
    ap.add_argument("--p95-thresh", type=float, default=0.15)
    ap.add_argument("--ticks", type=int, default=3)
    ap.add_argument("--dpi", type=int, default=130)
    a = ap.parse_args()

    if not a.tag:
        base = os.path.splitext(os.path.basename(a.ulog))[0]
        a.tag = base[8:] if base.startswith("vio_px4_") else base

    os.makedirs(a.out_dir, exist_ok=True)
    ulog_dir = os.path.dirname(os.path.abspath(a.ulog))
    sup_dir = a.sup_dir or (os.path.join(ulog_dir, "pos_sup_csv") if os.path.isdir(os.path.join(ulog_dir, "pos_sup_csv")) else "")

    sup_csv = a.sup_csv or (_newest_match(os.path.join(sup_dir, "pos_supervisor_*.csv")) if sup_dir else None)
    scan_log = a.scan_log or (_newest_match(os.path.join(sup_dir, "pos_scans_*.jsonl")) if sup_dir else None)
    ekf_csv_p = a.ekf_csv or next((p for p in (
        os.path.join(ulog_dir, "ekf_eval_%s.csv" % a.tag),
        os.path.join(ulog_dir, "ekf_eval.csv"),
    ) if os.path.exists(p)), "")
    vio_csv_p = a.vio_csv or next((p for p in (
        os.path.join(ulog_dir, "vio_eval_px4_%s.csv" % a.tag),
        os.path.join(ulog_dir, "vio_eval_px4.csv"),
    ) if os.path.exists(p)), "")

    u = ULog(a.ulog)
    sc = score_ulog(a.ulog)
    sup = _load_csv_dict(sup_csv)
    ekf_csv = _load_csv_dict(ekf_csv_p)
    vio_csv = _load_csv_dict(vio_csv_p)

    ev = _extract_events(a.profile, a.fault_args, a.flight_args)
    if a.vio_off:
        ev["vio_drop"] = ev["vio_drop"] + _parse_win_list(a.vio_off)
    if a.vio_restart:
        try:
            ev["vio_restart"].append(float(a.vio_restart))
        except ValueError:
            pass

    plot_ekf_traj(a, u, sc, sup, ekf_csv, vio_csv, ev, os.path.join(a.out_dir, "%s_ekf_traj.png" % a.tag))

    if a.lidar_map and os.path.exists(a.lidar_map) and scan_log:
        snaps = _load_jsonl(scan_log)
        if snaps:
            gmap = GridMap.load(a.lidar_map)
            plot_lidar_icp(a, gmap, snaps, os.path.join(a.out_dir, "%s_lidar_icp.png" % a.tag))
        else:
            print("supervisor_plot: scan log empty (%s), skipping Plot 2" % scan_log, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
