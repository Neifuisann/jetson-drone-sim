#!/usr/bin/env python3
"""Score a PX4 SITL or real-flight ULog (plus optional supervisor CSV/JSON logs) for the
slow absolute position supervisor benchmark and 6-mode realism suite.

Reports all 5 core ULog metrics (plus obstacle_distance liveness):
  1. Hover position error (p50 / p95, m): start-aligned EKF vs ground truth, and physical hover
     drift |p_true(t) - p_true(t_hover0)|.
  2. Largest EKF position step (m): max single-sample |d(ekf_xy)| and excess |d(ekf_xy) - v*dt|.
  3. Largest motor-command step in 20 ms: max across 4 motors of |c(t+20ms) - c(t)| while airborne.
  4. EKF reset count: xy / vxy / heading reset counter increments while airborne.
  5. Drift over flight (m): final and max true drift from initial hover spot (for 3-min hover).

Plus 6-mode realism metrics (from ULog + auto-discovered or --sup-dir supervisor CSVs/JSON):
  - Mode 1: ekf_p95 (--max-ekf-p95), vio_reanchors (--max-vio-reanchors)
  - Mode 2: hover_active_ticks / hover_active_pct (--min-hover-pct, --require-hover-active),
            corr_m_growth (--max-corr-growth), wrong_sign_pin_ticks (--max-wrong-sign-pins)
  - Mode 3: locked_searches (--max-locked-searches), icp_cpu_frac (--max-icp-cpu-frac)
  - Mode 4: auto_map_updates (--min-automap-updates), max_lidar_outage_s (--max-lidar-outage-s),
            auto_map_matched (--require-automap-match)
  - Mode 5: xy_rst / xy_rst_air / xy_rst_inflight (--max-xy-rst, --max-xy-rst-air, --max-xy-rst-inflight),
            nan_ev_pos_rej (--max-nan-ev-pos-rej)
  - Mode 6: ev_vel_rmse / ev_vel_rmse_fwd / ev_vel_rmse_right (--max-ev-vel-rmse),
            ev_vel_lag_ms (--max-ev-vel-lag-ms)
  - Flight #7 (Modes 7 & 8): max_corr_m (--max-corr-m), yaw_spin_drift_m (--max-yaw-spin-drift),
            rank2_u_perp_valid_pct (--min-rank2-u-perp-pct, --min-rank2-scans),
            alt_mode_override_ok / alt_mode_s / alt_mode_rsts (--require-alt-mode-override,
            --min-alt-mode-s, --max-alt-mode-rst)

Usage:
  python3 scripts/supervisor_score.py logs/run1.ulg [logs/run2.ulg ...]
  python3 scripts/supervisor_score.py logs/run1.ulg --sup-dir logs/run1_sup --max-ekf-p95 0.15 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0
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


def get_ds(u, name):
    for d in u.data_list:
        if d.name == name:
            return d.data
    return None


def _newest_match(pattern):
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=lambda p: (os.path.getmtime(p), p))
    return files[-1]


def resolve_sup_dir(ulog_path, sup_dir=None):
    """Resolve supervisor log directory: explicit path, sibling <stem>_sup/, or same dir if CSVs present."""
    if sup_dir is not None:
        if sup_dir == "":
            return None
        return sup_dir if os.path.isdir(sup_dir) else None
    if not ulog_path:
        return None
    stem = os.path.splitext(ulog_path)[0]
    cand = stem + "_sup"
    if os.path.isdir(cand):
        return cand
    parent = os.path.dirname(os.path.abspath(ulog_path))
    if (glob.glob(os.path.join(parent, "pos_supervisor_*.csv"))
            or glob.glob(os.path.join(parent, "pos_lidar_*.csv"))):
        return parent
    return None


def _read_csv_rows(path):
    if not path or not os.path.isfile(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row:
                rows.append(row)
    return rows


def _to_float(val, default=float("nan")):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val, default=0):
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _align_csv_time_offset(tc, ex, ey, t_lp, lp_x, lp_y, t0, t1):
    """Return offset `off` such that `t_ulog ≈ tc - off`, or None if alignment cannot be determined.

    When CSV timestamps are already on the ULog clock (e.g. SITL /clock), returns 0.0.
    When CSV timestamps are Unix epoch (~1.79e9) while ULog is FC boot time, aligns via EKF (x, y)
    trajectory matching over the airborne window [t0, t1].
    """
    if len(tc) < 2 or t_lp is None or t0 is None or t1 is None or t1 <= t0:
        return None
    fin_t = np.isfinite(tc)
    if np.sum(fin_t) < 2:
        return None
    tc_f = tc[fin_t]
    # Same clock domain (SITL or synthetic fixture)
    if abs(float(tc_f[0]) - float(t_lp[0])) < 1e4 and float(tc_f[0]) <= float(t1) + 5.0 and float(tc_f[-1]) >= float(t0) - 5.0:
        return 0.0
    # Different epoch (real flight Unix epoch vs FC boot seconds): match EKF XY over airborne window
    fin_xy = fin_t & np.isfinite(ex) & np.isfinite(ey)
    if np.sum(fin_xy) < 5:
        return None
    tc_xy = tc[fin_xy]
    ex_xy = ex[fin_xy]
    ey_xy = ey[fin_xy]
    dur_a = float(t1 - t0)
    span_c = float(tc_xy[-1] - tc_xy[0])
    if span_c < 1.0:
        return None
    step_g = max(0.25, min(0.5, dur_a / 20.0))
    t_grid = np.arange(float(t0), float(t1), step_g)
    if len(t_grid) < 3:
        return None
    ux = np.interp(t_grid, t_lp, lp_x)
    uy = np.interp(t_grid, t_lp, lp_y)
    # Require at least small motion to disambiguate offset; if completely stationary, span-center fallback fails safely
    if float(np.ptp(ux)) < 0.05 and float(np.ptp(uy)) < 0.05:
        return None
    lo_start = float(tc_xy[0]) - 5.0
    hi_start = max(lo_start + 1.0, float(tc_xy[-1]) - dur_a + 6.0)
    best_off = None
    best_err = 1e9
    for c_start in np.arange(lo_start, hi_start, 1.0):
        off = float(c_start - t0)
        cx = np.interp(t_grid + off, tc_xy, ex_xy)
        cy = np.interp(t_grid + off, tc_xy, ey_xy)
        err = float(np.nanmedian(np.hypot(cx - ux, cy - uy)))
        if err < best_err:
            best_err = err
            best_off = off
    if best_off is None:
        return None
    for off in np.arange(best_off - 1.5, best_off + 1.51, 0.1):
        cx = np.interp(t_grid + off, tc_xy, ex_xy)
        cy = np.interp(t_grid + off, tc_xy, ey_xy)
        err = float(np.nanmedian(np.hypot(cx - ux, cy - uy)))
        if err < best_err:
            best_err = err
            best_off = float(off)
    return best_off if best_err < 0.5 else None


def _load_automap_info(sup_dir, ulog_path=None):
    """Extract AutoMap status/updates/matched from status JSON (.vio_px4.json) or fallback ev/vio log."""
    out = {
        "auto_map_status": None,
        "auto_map_matched": None,
        "auto_map_updates": None,
        "auto_map_match_score": None,
        "auto_map_active_map": None,
    }
    if sup_dir and os.path.isdir(sup_dir):
        json_cands = []
        p_main = os.path.join(sup_dir, ".vio_px4.json")
        if os.path.isfile(p_main):
            json_cands.append(p_main)
        for p in sorted(glob.glob(os.path.join(sup_dir, "*.json")),
                        key=lambda x: os.path.getmtime(x), reverse=True):
            if p not in json_cands:
                json_cands.append(p)
        for jp in json_cands:
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            am = data.get("auto_map") if isinstance(data, dict) else None
            if isinstance(am, dict):
                status = am.get("status")
                mode = am.get("mode")
                score = am.get("match_score")
                updates = am.get("updates")
                out["auto_map_status"] = str(status) if status is not None else None
                out["auto_map_active_map"] = am.get("active_map")
                out["auto_map_match_score"] = float(score) if score is not None and math.isfinite(float(score)) else None
                out["auto_map_updates"] = int(updates) if updates is not None else 0
                out["auto_map_matched"] = bool(
                    status == "matched" or (mode == "auto" and out["auto_map_match_score"] is not None)
                )
                return out

    # Fallback: parse vio_live.log inside sup_dir or sibling <ulog_stem>_ev.log
    log_cands = []
    if sup_dir and os.path.isdir(sup_dir):
        for name in ("vio_live.log", "pos_supervisor.log"):
            p = os.path.join(sup_dir, name)
            if os.path.isfile(p):
                log_cands.append(p)
    if ulog_path:
        ev_log = os.path.splitext(ulog_path)[0] + "_ev.log"
        if os.path.isfile(ev_log):
            log_cands.append(ev_log)
    for lp in log_cands:
        try:
            with open(lp, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if "auto-map" not in text.lower() and "auto_map" not in text.lower():
            continue
        matched = False
        match_score = None
        active_map = None
        status = "building"
        updates = 0
        m_match = re.findall(r"auto-map matched:\s*matched\s+(\S+)\s*\(inl\s+([0-9.]+)", text)
        if m_match:
            matched = True
            active_map = m_match[-1][0]
            match_score = _to_float(m_match[-1][1], None)
            status = "matched"
        elif re.search(r"self map ready:.*saved\s+(\S+)", text):
            m_b = re.findall(r"self map ready:.*saved\s+(\S+)", text)
            active_map = os.path.basename(m_b[-1]) if m_b else None
            status = "ready"
        elif "auto-map searching:" in text:
            status = "searching"
        m_ext = re.findall(r"auto-map extend:\s*updated\s+(\S+)\s+#(\d+)", text)
        if m_ext:
            updates = max(int(n) for _, n in m_ext)
            if not active_map:
                active_map = os.path.basename(m_ext[-1][0])
        out["auto_map_status"] = status
        out["auto_map_matched"] = matched
        out["auto_map_updates"] = updates
        out["auto_map_match_score"] = match_score
        out["auto_map_active_map"] = active_map
        return out
    return out


def score_sup_dir(sup_dir, ulog_path=None, t_lp=None, lp_x=None, lp_y=None, t0=None, t1=None):
    """Score supervisor CSVs (pos_supervisor_*.csv, pos_lidar_*.csv, belly_vel_*.csv) and status JSON."""
    res = {
        "sup_dir": sup_dir,
        "vio_reanchors": None,
        "reanchors_air": None,
        "ekf_pois_ticks": None,
        "hover_active_ticks": None,
        "hover_active_pct": float("nan"),
        "corr_m_growth": float("nan"),
        "max_corr_m": float("nan"),
        "p95_corr_m": float("nan"),
        "wrong_sign_pin_ticks": None,
        "locked_searches": None,
        "icp_cpu_frac": float("nan"),
        "rank2_scans": None,
        "rank2_u_perp_valid": None,
        "rank2_u_perp_valid_pct": float("nan"),
        "max_lidar_outage_s": float("nan"),
        "sup_none_air": None,
        "belly_valid_pct": float("nan"),
        "auto_map_status": None,
        "auto_map_matched": None,
        "auto_map_updates": None,
        "auto_map_match_score": None,
        "auto_map_active_map": None,
        "_sup_air_aligned": None,
    }
    if not sup_dir or not os.path.isdir(sup_dir):
        res.update(_load_automap_info(None, ulog_path=ulog_path))
        return res

    res.update(_load_automap_info(sup_dir, ulog_path=ulog_path))

    csv_off = None
    sup_path = _newest_match(os.path.join(sup_dir, "pos_supervisor_*.csv"))
    sup_rows = _read_csv_rows(sup_path) if sup_path else []
    if sup_rows:
        tc = np.array([_to_float(r.get("t")) for r in sup_rows], dtype=float)
        ex = np.array([_to_float(r.get("ekf_x")) for r in sup_rows], dtype=float)
        ey = np.array([_to_float(r.get("ekf_y")) for r in sup_rows], dtype=float)
        csv_off = _align_csv_time_offset(tc, ex, ey, t_lp, lp_x, lp_y, t0, t1)
        if csv_off is not None and t0 is not None and t1 is not None:
            t_in_u = tc - csv_off
            mask = (t_in_u >= float(t0)) & (t_in_u <= float(t1))
            idx = np.nonzero(mask)[0]
            air_rows = [sup_rows[i] for i in idx] if len(idx) > 0 else sup_rows
        else:
            air_rows = sup_rows

        n_air = len(air_rows)
        if n_air > 0:
            t_a = np.array([_to_float(r.get("t")) for r in air_rows], dtype=float)
            src_a = [str(r.get("source", "")).strip() for r in air_rows]
            hov_a = np.array([_to_int(r.get("hover", 0)) for r in air_rows], dtype=int)
            reanc_a = np.array([_to_int(r.get("reanchors", 0)) for r in air_rows], dtype=int)
            corr_a = np.array([_to_float(r.get("corr_m")) for r in air_rows], dtype=float)
            rx_a = np.array([_to_float(r.get("ref_x")) for r in air_rows], dtype=float)
            ry_a = np.array([_to_float(r.get("ref_y")) for r in air_rows], dtype=float)
            ex_a = np.array([_to_float(r.get("ekf_x")) for r in air_rows], dtype=float)
            ey_a = np.array([_to_float(r.get("ekf_y")) for r in air_rows], dtype=float)
            px_a = np.array([_to_float(r.get("pub_x")) for r in air_rows], dtype=float)
            py_a = np.array([_to_float(r.get("pub_y")) for r in air_rows], dtype=float)
            why_a = [str(r.get("vio_why", "")).strip() for r in air_rows]

            # Mode 1: vio_reanchors (excludes benign source handoffs vio<->lidar, *->land, and first post-takeoff VIO acquisition)
            res["reanchors_air"] = int(max(0, reanc_a[-1] - reanc_a[0]))
            res["ekf_pois_ticks"] = int(sum(1 for w in why_a if w.startswith("ekf_pois")))
            vio_reanc = 0
            had_vio = (src_a[0] == "vio")
            for i in range(1, n_air):
                d_r = int(reanc_a[i] - reanc_a[i - 1])
                if d_r > 0:
                    prev_s, cur_s = src_a[i - 1], src_a[i]
                    if ((prev_s == "vio" and cur_s in ("vio", "holdover", "none"))
                            or (prev_s in ("holdover", "none") and cur_s == "vio" and had_vio)):
                        vio_reanc += d_r
                if src_a[i] == "vio":
                    had_vio = True
            res["vio_reanchors"] = int(vio_reanc)

            # Mode 2 & Flight #7: max_corr_m / p95_corr_m + hover_active_ticks/pct + corr_m_growth
            fin_corr = corr_a[np.isfinite(corr_a)]
            if len(fin_corr) > 0:
                res["max_corr_m"] = float(np.max(fin_corr))
                res["p95_corr_m"] = float(np.percentile(fin_corr, 95))
            if csv_off is not None:
                res["_sup_air_aligned"] = (t_a - csv_off, src_a, ex_a, ey_a, rx_a, ry_a)
            elif t0 is not None and t1 is not None and len(t_a) > 0:
                res["_sup_air_aligned"] = (t_a, src_a, ex_a, ey_a, rx_a, ry_a)

            hov_ticks = int(np.sum(hov_a == 1))
            res["hover_active_ticks"] = hov_ticks
            res["hover_active_pct"] = 100.0 * float(hov_ticks) / float(n_air)

            # Contiguous hover segments (split on hover==0, time gap > 0.5 s, or reanchor step)
            max_growth = float("nan")
            seg_start = None
            for i in range(n_air + 1):
                in_hov = (i < n_air and hov_a[i] == 1)
                split = False
                if in_hov and seg_start is not None and i > seg_start:
                    dt_i = t_a[i] - t_a[i - 1]
                    if (not math.isfinite(dt_i)) or dt_i > 0.5 or reanc_a[i] != reanc_a[i - 1]:
                        split = True
                if (not in_hov or split) and seg_start is not None:
                    c_seg = corr_a[seg_start:i]
                    c_seg = c_seg[np.isfinite(c_seg)]
                    if len(c_seg) >= 2:
                        run_min = np.minimum.accumulate(c_seg)
                        g_seg = float(np.max(c_seg - run_min))
                        if not math.isfinite(max_growth) or g_seg > max_growth:
                            max_growth = g_seg
                    seg_start = i if (in_hov and split) else None
                elif in_hov and seg_start is None:
                    seg_start = i
            res["corr_m_growth"] = max_growth

            # Wrong-sign pinning: while hovering, published innovation (pub - ekf) opposes ref error (ref - ekf)
            ws_ticks = 0
            for i in range(n_air):
                if hov_a[i] != 1:
                    continue
                if not (math.isfinite(rx_a[i]) and math.isfinite(ry_a[i])
                        and math.isfinite(ex_a[i]) and math.isfinite(ey_a[i])
                        and math.isfinite(px_a[i]) and math.isfinite(py_a[i])):
                    continue
                drx, dry = rx_a[i] - ex_a[i], ry_a[i] - ey_a[i]
                dpx, dpy = px_a[i] - ex_a[i], py_a[i] - ey_a[i]
                nr, np_ = math.hypot(drx, dry), math.hypot(dpx, dpy)
                if nr > 0.03 and np_ > 0.02 and (drx * dpx + dry * dpy) < -0.25 * nr * np_:
                    ws_ticks += 1
            res["wrong_sign_pin_ticks"] = int(ws_ticks)

            # Mode 5: airborne src=none ticks after first non-none source (or all if never non-none)
            first_non_none = next((i for i, s in enumerate(src_a) if s not in ("none", "")), None)
            if first_non_none is None:
                res["sup_none_air"] = int(sum(1 for s in src_a if s == "none"))
            else:
                res["sup_none_air"] = int(sum(1 for s in src_a[first_non_none:] if s == "none"))

    # Mode 3 & Mode 4: pos_lidar_*.csv
    lidar_path = _newest_match(os.path.join(sup_dir, "pos_lidar_*.csv"))
    lidar_rows = _read_csv_rows(lidar_path) if lidar_path else []
    if lidar_rows:
        tl = np.array([_to_float(r.get("t_scan")) for r in lidar_rows], dtype=float)
        if csv_off is None and t_lp is not None and t0 is not None and t1 is not None:
            if abs(float(tl[0]) - float(t_lp[0])) < 1e4 and float(tl[0]) <= float(t1) + 5.0 and float(tl[-1]) >= float(t0) - 5.0:
                csv_off = 0.0
        if csv_off is not None and t0 is not None and t1 is not None:
            tl_u = tl - csv_off
            lmask = (tl_u >= float(t0)) & (tl_u <= float(t1))
            lidx = np.nonzero(lmask)[0]
            air_lrows = [lidar_rows[i] for i in lidx] if len(lidx) > 0 else lidar_rows
        else:
            air_lrows = lidar_rows

        if air_lrows:
            ts_l = np.array([_to_float(r.get("t_scan")) for r in air_lrows], dtype=float)
            icp_ms = np.array([_to_float(r.get("icp_ms"), 0.0) for r in air_lrows], dtype=float)
            did_s = np.array([_to_int(r.get("did_search", 0)) for r in air_lrows], dtype=int)
            ranks = np.array([_to_int(r.get("rank", 0)) for r in air_lrows], dtype=int)
            st_l = [str(r.get("status", "")).strip() for r in air_lrows]

            # Mode 3: locked grid searches (did_search in 1,2 while status is ok/hover; did_search=3 is relock_hint ICP)
            locked_s = sum(1 for i in range(len(air_lrows))
                           if did_s[i] in (1, 2) and st_l[i] in ("ok", "hover"))
            res["locked_searches"] = int(locked_s)

            # Flight #7 (L27-2): rank == 2 corridor u_perp validity rate
            r2_idx = [i for i in range(len(air_lrows)) if ranks[i] == 2]
            res["rank2_scans"] = int(len(r2_idx))
            r2_valid = 0
            for i in r2_idx:
                upx = _to_float(air_lrows[i].get("u_px"))
                upy = _to_float(air_lrows[i].get("u_py"))
                if math.isfinite(upx) and math.isfinite(upy) and math.hypot(upx, upy) > 0.5:
                    r2_valid += 1
            res["rank2_u_perp_valid"] = int(r2_valid)
            if len(r2_idx) > 0:
                res["rank2_u_perp_valid_pct"] = 100.0 * float(r2_valid) / float(len(r2_idx))

            fin_tl = ts_l[np.isfinite(ts_l)]
            if len(fin_tl) >= 2:
                span_s = float(fin_tl[-1] - fin_tl[0])
                if span_s > 1e-3:
                    res["icp_cpu_frac"] = float(np.nansum(icp_ms) / (1000.0 * span_s))

            # Mode 4: max lidar outage duration (s) after first valid rank>=2 lock (including tail drop)
            good_mask = np.array([
                (st_l[i] in ("init", "ok", "hover", "relock") and ranks[i] >= 2 and math.isfinite(ts_l[i]))
                for i in range(len(air_lrows))
            ], dtype=bool)
            good_ts = ts_l[good_mask]
            if len(good_ts) >= 2:
                max_gap = float(np.max(np.diff(good_ts)))
                tail_gap = float(fin_tl[-1] - good_ts[-1]) if len(fin_tl) else 0.0
                res["max_lidar_outage_s"] = max(max_gap, tail_gap)
            elif len(good_ts) == 1:
                res["max_lidar_outage_s"] = float(fin_tl[-1] - good_ts[0]) if len(fin_tl) else 0.0
            elif len(fin_tl) >= 2:
                res["max_lidar_outage_s"] = float(fin_tl[-1] - fin_tl[0])
    elif sup_rows and res["sup_none_air"] is not None:
        # Fallback max_lidar_outage_s from pos_supervisor CSV if pos_lidar CSV absent
        air_src = [str(r.get("source", "")).strip() for r in air_rows]
        air_t = np.array([_to_float(r.get("t")) for r in air_rows], dtype=float)
        non_land = [i for i, s in enumerate(air_src) if s != "land" and math.isfinite(air_t[i])]
        lid_t = np.array([air_t[i] for i in non_land if air_src[i] in ("lidar", "lidar_r2")], dtype=float)
        if len(lid_t) >= 2 and non_land:
            res["max_lidar_outage_s"] = max(float(np.max(np.diff(lid_t))), float(air_t[non_land[-1]] - lid_t[-1]))
        elif len(lid_t) == 1 and non_land:
            res["max_lidar_outage_s"] = float(air_t[non_land[-1]] - lid_t[0])

    # Optional belly_vel_*.csv summary
    belly_path = _newest_match(os.path.join(sup_dir, "belly_vel_*.csv"))
    belly_rows = _read_csv_rows(belly_path) if belly_path else []
    if belly_rows:
        tb = np.array([_to_float(r.get("t")) for r in belly_rows], dtype=float)
        if csv_off is not None and t0 is not None and t1 is not None:
            tb_u = tb - csv_off
            bmask = (tb_u >= float(t0)) & (tb_u <= float(t1))
            bidx = np.nonzero(bmask)[0]
            air_brows = [belly_rows[i] for i in bidx] if len(bidx) > 0 else belly_rows
        else:
            air_brows = belly_rows
        if air_brows:
            sent_n = sum(1 for r in air_brows if _to_int(r.get("sent", 0)) > 0)
            res["belly_valid_pct"] = 100.0 * float(sent_n) / float(len(air_brows))

    return res


def _hemisphere_align_quat(q0, q1, q2, q3):
    """Ensure quaternion sign continuity before linear interpolation."""
    q = np.column_stack([q0, q1, q2, q3]).astype(float, copy=True)
    for i in range(1, len(q)):
        if float(np.dot(q[i], q[i - 1])) < 0.0:
            q[i] = -q[i]
    return q[:, 0], q[:, 1], q[:, 2], q[:, 3]


def _prepare_att_interp(att_ds):
    """Precompute hemisphere-aligned quaternion arrays once for fast repeated interpolation."""
    if att_ds is None or len(att_ds["timestamp"]) < 2:
        return None
    ta = att_ds["timestamp"] * 1e-6
    q0a, q1a, q2a, q3a = _hemisphere_align_quat(
        att_ds["q[0]"], att_ds["q[1]"], att_ds["q[2]"], att_ds["q[3]"]
    )
    return (ta, q0a, q1a, q2a, q3a)


def _ned_vel_to_body_frd(t_query, t_ref, vx, vy, vz, hdg_unwrap, att_pre=None):
    """Interpolate reference NED velocity at t_query and rotate into body FRD (fwd, right)."""
    vx_i = np.interp(t_query, t_ref, vx)
    vy_i = np.interp(t_query, t_ref, vy)
    if att_pre is not None:
        ta, q0a, q1a, q2a, q3a = att_pre
        q0 = np.interp(t_query, ta, q0a)
        q1 = np.interp(t_query, ta, q1a)
        q2 = np.interp(t_query, ta, q2a)
        q3 = np.interp(t_query, ta, q3a)
        qn = np.maximum(np.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-9)
        q0, q1, q2, q3 = q0 / qn, q1 / qn, q2 / qn, q3 / qn
        vz_i = np.interp(t_query, t_ref, vz) if vz is not None else np.zeros_like(vx_i)
        # R_bn = R_nb^T: row 0 = body forward, row 1 = body right
        rf = (1.0 - 2.0 * (q2 * q2 + q3 * q3)) * vx_i + 2.0 * (q1 * q2 + q0 * q3) * vy_i + 2.0 * (q1 * q3 - q0 * q2) * vz_i
        rr = 2.0 * (q1 * q2 - q0 * q3) * vx_i + (1.0 - 2.0 * (q1 * q1 + q3 * q3)) * vy_i + 2.0 * (q2 * q3 + q0 * q1) * vz_i
        return rf, rr
    hdg = np.interp(t_query, t_ref, hdg_unwrap)
    c, s = np.cos(hdg), np.sin(hdg)
    return c * vx_i + s * vy_i, -s * vx_i + c * vy_i


def compute_ev_vel_metrics(vo, gt, lp, t0, t1, att_gt=None, att_ekf=None):
    """Compute Mode 6 EV velocity RMSE (fwd, right, 2D m/s) and cross-correlation lag (ms)."""
    out = {
        "ev_vel_n": 0,
        "ev_vel_ref": None,
        "ev_vel_rmse_fwd": float("nan"),
        "ev_vel_rmse_right": float("nan"),
        "ev_vel_rmse": float("nan"),
        "ev_vel_lag_ms": float("nan"),
        "ev_vel_xcorr_r": float("nan"),
        "ev_vel_rmse_aligned": float("nan"),
    }
    if vo is None or len(vo["timestamp"]) < 5:
        return out
    t_vo = vo["timestamp"] * 1e-6
    vx_v = vo["velocity[0]"]
    vy_v = vo["velocity[1]"]
    m_v = (t_vo >= t0) & (t_vo <= t1) & np.isfinite(vx_v) & np.isfinite(vy_v)
    n_v = int(np.sum(m_v))
    out["ev_vel_n"] = n_v
    if n_v < 5:
        return out

    if gt is not None and len(gt["timestamp"]) > 10 and "vx" in gt and "vy" in gt:
        ref = gt
        att_ref = att_gt
        out["ev_vel_ref"] = "groundtruth"
    elif lp is not None and len(lp["timestamp"]) > 10 and "vx" in lp and "vy" in lp:
        ref = lp
        att_ref = att_ekf
        out["ev_vel_ref"] = "ekf"
    else:
        return out

    t_r = ref["timestamp"] * 1e-6
    rvx = ref["vx"]
    rvy = ref["vy"]
    rvz = ref["vz"] if "vz" in ref else None
    rhdg = np.unwrap(ref["heading"]) if "heading" in ref else np.zeros_like(t_r)

    tv = t_vo[m_v]
    ev_f = vx_v[m_v].astype(float)
    ev_r = vy_v[m_v].astype(float)
    # If velocity_frame == 1 (NED), rotate EV velocity into body FRD for uniform comparison
    if "velocity_frame" in vo:
        vf_arr = vo["velocity_frame"][m_v]
        ned_m = (vf_arr == 1)
        if np.any(ned_m):
            ev_vz = vo["velocity[2]"][m_v][ned_m] if "velocity[2]" in vo else np.zeros(int(np.sum(ned_m)))
            ev_vz = np.where(np.isfinite(ev_vz), ev_vz, 0.0)
            h_ned = np.interp(tv[ned_m], t_r, rhdg)
            cn, sn = np.cos(h_ned), np.sin(h_ned)
            ef_n = cn * ev_f[ned_m] + sn * ev_r[ned_m]
            er_n = -sn * ev_f[ned_m] + cn * ev_r[ned_m]
            ev_f[ned_m] = ef_n
            ev_r[ned_m] = er_n

    att_pre = _prepare_att_interp(att_ref)
    rf, rr = _ned_vel_to_body_frd(tv, t_r, rvx, rvy, rvz, rhdg, att_pre=att_pre)
    df = ev_f - rf
    dr = ev_r - rr
    out["ev_vel_rmse_fwd"] = float(np.sqrt(np.mean(df * df)))
    out["ev_vel_rmse_right"] = float(np.sqrt(np.mean(dr * dr)))
    out["ev_vel_rmse"] = float(np.sqrt(np.mean(df * df + dr * dr)))

    # Cross-correlation lag (positive = EV lags reference: ev(t) ~ ref(t - lag))
    interior = (tv - 0.5 >= t_r[0]) & (tv + 0.5 <= t_r[-1])
    use = interior if int(np.sum(interior)) >= 15 else np.ones(len(tv), dtype=bool)
    tv_u = tv[use]
    ef_u = ev_f[use]
    er_u = ev_r[use]
    rf_0, rr_0 = rf[use], rr[use]
    ref_std = float(np.sqrt(np.mean((rf_0 - np.mean(rf_0)) ** 2 + (rr_0 - np.mean(rr_0)) ** 2)))
    ev_std = float(np.sqrt(np.mean((ef_u - np.mean(ef_u)) ** 2 + (er_u - np.mean(er_u)) ** 2)))
    if len(tv_u) >= 10 and ref_std >= 0.02 and ev_std >= 0.01:
        lags_ms = np.arange(-500.0, 501.0, 5.0)
        corrs = np.empty(len(lags_ms), dtype=float)
        rmses = np.empty(len(lags_ms), dtype=float)
        ef0 = ef_u - float(np.mean(ef_u))
        er0 = er_u - float(np.mean(er_u))
        ev_e = float(np.sum(ef0 * ef0 + er0 * er0))
        for k, lag_ms in enumerate(lags_ms):
            rfs, rrs = _ned_vel_to_body_frd(tv_u - lag_ms * 1e-3, t_r, rvx, rvy, rvz, rhdg, att_pre=att_pre)
            rf0 = rfs - float(np.mean(rfs))
            rr0 = rrs - float(np.mean(rrs))
            ref_e = float(np.sum(rf0 * rf0 + rr0 * rr0))
            den = math.sqrt(max(ev_e * ref_e, 1e-24))
            corrs[k] = float(np.sum(ef0 * rf0 + er0 * rr0)) / den
            rmses[k] = float(np.sqrt(np.mean((ef_u - rfs) ** 2 + (er_u - rrs) ** 2)))
        bi = int(np.argmax(corrs))
        lag_est = float(lags_ms[bi])
        if 0 < bi < len(lags_ms) - 1:
            y0, y1, y2 = float(corrs[bi - 1]), float(corrs[bi]), float(corrs[bi + 1])
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                lag_est = float(lags_ms[bi] + delta * 5.0)
        out["ev_vel_lag_ms"] = lag_est
        out["ev_vel_xcorr_r"] = float(corrs[bi])
        out["ev_vel_rmse_aligned"] = float(rmses[bi])

    return out


def compute_yaw_spin_metrics(t_lp, lp, gt, t0, t1, sup_air_aligned=None):
    """Detect airborne yaw-spin episodes (>= 120 deg cumulative rotation) and measure XY drift (m).

    Uses groundtruth start-aligned drift during the spin when `gt` is present (SITL), falling back
    to max |lidar_ref - ekf| during the spin + 6 s relock window from pos_supervisor CSV on real
    flights without groundtruth (catches log27's 0.76 m drift during the +353 deg corridor spin).
    """
    out = {
        "yaw_spin_count": 0,
        "yaw_spin_max_deg": 0.0,
        "yaw_spin_drift_m": float("nan"),
        "yaw_spin_drift_ref": None,
    }
    if lp is None or "heading" not in lp or len(t_lp) < 10:
        return out
    m_a = (t_lp >= t0) & (t_lp <= t1)
    if int(np.sum(m_a)) < 10:
        return out
    ta = t_lp[m_a]
    hdg = np.unwrap(lp["heading"][m_a].astype(float))
    ex_a = lp["x"][m_a].astype(float)
    ey_a = lp["y"][m_a].astype(float)
    dt_med = float(np.median(np.diff(ta)))
    if not math.isfinite(dt_med) or dt_med <= 0.0:
        return out
    n = len(ta)
    half_k = max(1, int(round(0.25 / dt_med)))
    idx = np.arange(n)
    i0 = np.maximum(0, idx - half_k)
    i1 = np.minimum(n - 1, idx + half_k)
    yr = np.abs(hdg[i1] - hdg[i0]) / np.maximum(ta[i1] - ta[i0], 1e-3)
    spinning = yr > math.radians(8.0)

    eps = []
    in_ep = False
    s0 = 0
    last_on = -1
    for i in range(n):
        if spinning[i]:
            if not in_ep:
                in_ep = True
                s0 = i
            last_on = i
        elif in_ep and (ta[i] - ta[last_on] > 2.5):
            in_ep = False
            eps.append((s0, last_on))
    if in_ep:
        eps.append((s0, last_on))

    has_gt = (gt is not None and len(gt["timestamp"]) > 10 and "x" in gt and "y" in gt)
    t_gt = gt["timestamp"] * 1e-6 if has_gt else None

    ep_drifts = []
    max_deg = 0.0
    valid_cnt = 0
    ref_used = None
    for a, b in eps:
        if b <= a:
            continue
        tot_deg = float(math.degrees(np.sum(np.abs(np.diff(hdg[a:b + 1])))))
        if tot_deg < 120.0:
            continue
        valid_cnt += 1
        max_deg = max(max_deg, tot_deg)
        ts_ep = ta[a:b + 1]
        if has_gt:
            gx = np.interp(ts_ep, t_gt, gt["x"])
            gy = np.interp(ts_ep, t_gt, gt["y"])
            ex_s = ex_a[a:b + 1]
            ey_s = ey_a[a:b + 1]
            d_ep = float(np.max(np.hypot((ex_s - ex_s[0]) - (gx - gx[0]),
                                         (ey_s - ey_s[0]) - (gy - gy[0]))))
            ep_drifts.append(d_ep)
            ref_used = "groundtruth"
        elif sup_air_aligned is not None:
            st_t, st_src, st_ex, st_ey, st_rx, st_ry = sup_air_aligned
            ts0, ts1 = float(ts_ep[0]), float(ts_ep[-1])
            mw = (st_t >= ts0) & (st_t <= ts1 + 6.0)
            lid_errs = []
            for j in np.nonzero(mw)[0]:
                if st_src[j] in ("lidar", "lidar_r2") and math.isfinite(st_rx[j]) and math.isfinite(st_ry[j]):
                    lid_errs.append(math.hypot(float(st_rx[j]) - float(st_ex[j]),
                                               float(st_ry[j]) - float(st_ey[j])))
            if lid_errs:
                ep_drifts.append(float(max(lid_errs)))
                ref_used = "lidar_ref"

    out["yaw_spin_count"] = int(valid_cnt)
    out["yaw_spin_max_deg"] = float(max_deg)
    out["yaw_spin_drift_ref"] = ref_used
    if ep_drifts:
        out["yaw_spin_drift_m"] = float(max(ep_drifts))
    return out


def compute_alt_mode_metrics(t_lp, lp, t_st, st, t0, t1):
    """Measure airborne ALTCTL (nav_state == 1, SA-down Altitude override) duration, return & resets."""
    out = {
        "alt_mode_samples": 0,
        "alt_mode_s": 0.0,
        "alt_mode_returned": False,
        "alt_mode_rsts": 0,
        "alt_mode_override_ok": False,
    }
    if st is None or "nav_state" not in st or len(t_st) < 2 or len(t_lp) < 5:
        return out
    m_a = (t_lp >= t0) & (t_lp <= t1)
    if int(np.sum(m_a)) < 5:
        return out
    ta = t_lp[m_a]
    ist_a = np.clip(np.searchsorted(t_st, ta, side="right") - 1, 0, len(t_st) - 1)
    nav_a = st["nav_state"][ist_a].astype(int)
    is_alt = (nav_a == 1)
    n_alt = int(np.sum(is_alt))
    out["alt_mode_samples"] = n_alt
    if n_alt == 0:
        return out

    dt_med = float(np.median(np.diff(ta))) if len(ta) > 1 else 0.05
    # Group contiguous ALTCTL segments (merge <= 0.5 s blips)
    segs = []
    in_seg = False
    s0 = 0
    last_on = -1
    for i in range(len(ta)):
        if is_alt[i]:
            if not in_seg:
                in_seg = True
                s0 = i
            last_on = i
        elif in_seg and (ta[i] - ta[last_on] > 0.5):
            in_seg = False
            segs.append((s0, last_on))
    if in_seg:
        segs.append((s0, last_on))

    dur_s = 0.0
    win_mask = np.zeros(len(t_lp), dtype=bool)
    for a, b in segs:
        dur_s += max(float(ta[b] - ta[a]), dt_med)
        win_mask |= (t_lp >= float(ta[a]) - 1.0) & (t_lp <= float(ta[b]) + 2.0)

    last_b = segs[-1][1]
    after = nav_a[last_b + 1:]
    returned = bool(np.any(np.isin(after, (2, 14))))  # returned to POSCTL (2) or OFFBOARD (14)

    rst_cnt = 0
    if int(np.sum(win_mask)) >= 2:
        # Count EKF reset increments across the union of ALTCTL transition windows
        for key in ("xy_reset_counter", "vxy_reset_counter", "heading_reset_counter"):
            if key in lp:
                arr = lp[key][win_mask].astype(int)
                rst_cnt += int(np.sum(np.diff(arr) > 0))

    out["alt_mode_s"] = float(dur_s)
    out["alt_mode_returned"] = returned
    out["alt_mode_rsts"] = int(rst_cnt)
    out["alt_mode_override_ok"] = bool(dur_s >= 1.0 and returned and rst_cnt == 0)
    return out


def score_ulog(path, sup_dir=None):
    u = ULog(path)
    st = get_ds(u, "vehicle_status")
    lp = get_ds(u, "vehicle_local_position")
    gt = get_ds(u, "vehicle_local_position_groundtruth")
    att_gt = get_ds(u, "vehicle_attitude_groundtruth")
    att_ekf = get_ds(u, "vehicle_attitude")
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

    # 5. EV & Obstacle stats (+ Mode 5 NaN EV_pos rejection tracking)
    vo_n = int(np.sum((vo["timestamp"] * 1e-6 >= th0) & (vo["timestamp"] * 1e-6 <= th1))) if vo is not None else 0
    vo_pos_nan_air = 0
    t_vo_nan = np.array([], dtype=float)
    if vo is not None and len(vo["timestamp"]) > 0:
        t_vo = vo["timestamp"] * 1e-6
        m_vo_air = (t_vo >= t0) & (t_vo <= t1)
        if np.any(m_vo_air):
            p_nan = ~(np.isfinite(vo["position[0]"][m_vo_air]) & np.isfinite(vo["position[1]"][m_vo_air]))
            vo_pos_nan_air = int(np.sum(p_nan))
            t_vo_nan = t_vo[m_vo_air][p_nan]

    ev_fused_pct = float("nan")
    ev_pos_rej_air = 0
    aid_nan_rej_air = 0
    esf = get_ds(u, "estimator_status_flags")
    if aid_p is not None and len(aid_p["timestamp"]) > 0:
        taid = aid_p["timestamp"] * 1e-6
        maid = (taid >= th0) & (taid <= th1)
        if np.any(maid):
            ev_fused_pct = 100.0 * float(np.mean(aid_p["fused"][maid] > 0))
        maid_air = (taid >= t0) & (taid <= t1)
        if np.any(maid_air):
            o0 = aid_p["observation[0]"][maid_air]
            o1 = aid_p["observation[1]"][maid_air]
            rej_a = (aid_p["innovation_rejected"][maid_air] > 0)
            fus_a = (aid_p["fused"][maid_air] > 0)
            nan_obs = ~(np.isfinite(o0) & np.isfinite(o1))
            zero_rej = rej_a & (~fus_a) & (o0 == 0.0) & (o1 == 0.0)
            near_vo_nan = np.zeros(int(np.sum(maid_air)), dtype=bool)
            if len(t_vo_nan) > 0 and np.any(rej_a):
                t_ap_a = taid[maid_air]
                j_v = np.searchsorted(t_vo_nan, t_ap_a, side="right") - 1
                ok_j = (j_v >= 0) & (j_v < len(t_vo_nan))
                dt_v = np.full(len(t_ap_a), 1e9, dtype=float)
                dt_v[ok_j] = t_ap_a[ok_j] - t_vo_nan[j_v[ok_j]]
                near_vo_nan = rej_a & (dt_v >= -0.05) & (dt_v <= 0.50)
            ev_pos_rej_air = int(np.sum(rej_a | nan_obs))
            aid_nan_rej_air = int(np.sum(nan_obs | zero_rej | near_vo_nan))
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

    # 6. EV velocity RMSE & cross-correlation lag (Mode 6)
    ev_vel_m = compute_ev_vel_metrics(vo, gt, lp, t0, t1, att_gt=att_gt, att_ekf=att_ekf)

    # 7. Supervisor CSV / JSON metrics (Modes 1..5, Flight #7)
    resolved_sup = resolve_sup_dir(path, sup_dir=sup_dir)
    sup_m = score_sup_dir(
        resolved_sup, ulog_path=path,
        t_lp=t_lp, lp_x=lp["x"], lp_y=lp["y"], t0=t0, t1=t1,
    )
    sup_air_aligned = sup_m.pop("_sup_air_aligned", None)

    # 8. Flight #7 yaw-spin drift & ALTCTL mode-override metrics
    yaw_spin_m = compute_yaw_spin_metrics(t_lp, lp, gt, t0, t1, sup_air_aligned=sup_air_aligned)
    alt_mode_m = compute_alt_mode_metrics(t_lp, lp, t_st, st, t0, t1)

    sup_none_air = sup_m.get("sup_none_air")
    nan_ev_pos_rej = int(max(vo_pos_nan_air, aid_nan_rej_air, sup_none_air if sup_none_air is not None else 0))

    res = {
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
        "vo_pos_nan_air": vo_pos_nan_air, "ev_pos_rej_air": ev_pos_rej_air,
        "aid_nan_rej_air": aid_nan_rej_air, "nan_ev_pos_rej": nan_ev_pos_rej,
        "obs_hz": obs_hz, "obs_max_gap": obs_max_gap,
    }
    res.update(ev_vel_m)
    res.update(sup_m)
    res.update(yaw_spin_m)
    res.update(alt_mode_m)
    return res


def check_thresholds(r, a):
    fails = []
    if "err" in r:
        return [r["err"]]
    # Existing & new upper-bound checks (val <= lim)
    max_checks = [
        ("ekf_p95", getattr(a, "max_ekf_p95", None)),
        ("ekf_step_exc", getattr(a, "max_ekf_step", None)),
        ("mot_step20", getattr(a, "max_mot_step", None)),
        ("vxy_rst", getattr(a, "max_vxy_rst", None)),
        ("hdg_rst", getattr(a, "max_hdg_rst", None)),
        ("xy_rst", getattr(a, "max_xy_rst", None)),
        ("xy_rst_air", getattr(a, "max_xy_rst_air", None)),
        ("xy_rst_inflight", getattr(a, "max_xy_rst_inflight", None)),
        ("vio_reanchors", getattr(a, "max_vio_reanchors", None)),
        ("corr_m_growth", getattr(a, "max_corr_growth", None)),
        ("max_corr_m", getattr(a, "max_corr_m", None)),
        ("wrong_sign_pin_ticks", getattr(a, "max_wrong_sign_pins", None)),
        ("locked_searches", getattr(a, "max_locked_searches", None)),
        ("icp_cpu_frac", getattr(a, "max_icp_cpu_frac", None)),
        ("max_lidar_outage_s", getattr(a, "max_lidar_outage_s", None)),
        ("nan_ev_pos_rej", getattr(a, "max_nan_ev_pos_rej", None)),
        ("ev_vel_rmse", getattr(a, "max_ev_vel_rmse", None)),
        ("ev_vel_rmse_fwd", getattr(a, "max_ev_vel_rmse_fwd", None)),
        ("ev_vel_rmse_right", getattr(a, "max_ev_vel_rmse_right", None)),
        ("yaw_spin_drift_m", getattr(a, "max_yaw_spin_drift", None)),
        ("alt_mode_rsts", getattr(a, "max_alt_mode_rst", None)),
    ]
    for key, lim in max_checks:
        if lim is not None:
            val = r.get(key)
            if val is None or not math.isfinite(float(val)) or float(val) > lim:
                fails.append("%s=%s > %.4g" % (key, "None" if val is None else ("%.4g" % float(val)), lim))

    # Absolute-value upper bound (|ev_vel_lag_ms| <= lim)
    max_lag = getattr(a, "max_ev_vel_lag_ms", None)
    if max_lag is not None:
        val = r.get("ev_vel_lag_ms")
        if val is None or not math.isfinite(float(val)) or abs(float(val)) > max_lag:
            fails.append("|ev_vel_lag_ms|=%s > %.4g" % ("None" if val is None else ("%.4g" % abs(float(val))), max_lag))

    # Lower-bound checks (val >= lim)
    min_checks = [
        ("hover_active_pct", getattr(a, "min_hover_pct", None)),
        ("auto_map_updates", getattr(a, "min_automap_updates", None)),
        ("rank2_u_perp_valid_pct", getattr(a, "min_rank2_u_perp_pct", None)),
        ("rank2_scans", getattr(a, "min_rank2_scans", None)),
        ("alt_mode_s", getattr(a, "min_alt_mode_s", None)),
    ]
    for key, lim in min_checks:
        if lim is not None:
            val = r.get(key)
            if val is None or not math.isfinite(float(val)) or float(val) < lim:
                fails.append("%s=%s < %.4g" % (key, "None" if val is None else ("%.4g" % float(val)), lim))

    # Boolean requirement flags
    if getattr(a, "require_hover_active", False):
        ht = r.get("hover_active_ticks")
        if ht is None or ht <= 0:
            fails.append("hover_active_ticks=%s <= 0" % ht)
    if getattr(a, "require_automap_match", False):
        if r.get("auto_map_matched") is not True:
            fails.append("auto_map_matched=%s != True" % r.get("auto_map_matched"))
    if getattr(a, "require_alt_mode_override", False):
        if r.get("alt_mode_override_ok") is not True:
            fails.append(
                "alt_mode_override_ok=%s (s=%.2f, ret=%s, rst=%s)"
                % (r.get("alt_mode_override_ok"), float(r.get("alt_mode_s", 0.0)),
                   r.get("alt_mode_returned"), r.get("alt_mode_rsts"))
            )

    return fails


def _has_any_gate(a):
    gate_attrs = (
        "max_ekf_p95", "max_ekf_step", "max_mot_step", "max_vxy_rst", "max_hdg_rst", "max_xy_rst",
        "max_xy_rst_air", "max_xy_rst_inflight", "max_vio_reanchors", "min_hover_pct",
        "max_corr_growth", "max_corr_m", "max_wrong_sign_pins", "max_locked_searches", "max_icp_cpu_frac",
        "min_automap_updates", "max_lidar_outage_s", "max_nan_ev_pos_rej",
        "max_ev_vel_rmse", "max_ev_vel_rmse_fwd", "max_ev_vel_rmse_right", "max_ev_vel_lag_ms",
        "max_yaw_spin_drift", "min_rank2_u_perp_pct", "min_rank2_scans", "min_alt_mode_s", "max_alt_mode_rst",
    )
    if any(getattr(a, k, None) is not None for k in gate_attrs):
        return True
    return bool(
        getattr(a, "require_hover_active", False)
        or getattr(a, "require_automap_match", False)
        or getattr(a, "require_alt_mode_override", False)
    )


def _has_realism_gate(a):
    attrs = (
        "max_xy_rst_air", "max_xy_rst_inflight", "max_vio_reanchors", "min_hover_pct",
        "max_corr_growth", "max_corr_m", "max_wrong_sign_pins", "max_locked_searches", "max_icp_cpu_frac",
        "min_automap_updates", "max_lidar_outage_s", "max_nan_ev_pos_rej",
        "max_ev_vel_rmse", "max_ev_vel_rmse_fwd", "max_ev_vel_rmse_right", "max_ev_vel_lag_ms",
        "max_yaw_spin_drift", "min_rank2_u_perp_pct", "min_rank2_scans", "min_alt_mode_s", "max_alt_mode_rst",
    )
    if any(getattr(a, k, None) is not None for k in attrs):
        return True
    return bool(
        getattr(a, "require_hover_active", False)
        or getattr(a, "require_automap_match", False)
        or getattr(a, "require_alt_mode_override", False)
    )


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--sup-dir", default=None,
                    help="supervisor CSV/JSON log dir (default: auto-discover <stem>_sup/ or same dir; '' disables)")
    # Existing core gates
    ap.add_argument("--max-ekf-p95", type=float, default=None)
    ap.add_argument("--max-ekf-step", type=float, default=None)
    ap.add_argument("--max-mot-step", type=float, default=None)
    ap.add_argument("--max-vxy-rst", type=int, default=None)
    ap.add_argument("--max-hdg-rst", type=int, default=None)
    ap.add_argument("--max-xy-rst", type=int, default=None)
    # 6-mode & Flight #7 realism gates
    ap.add_argument("--max-xy-rst-air", type=int, default=None)
    ap.add_argument("--max-xy-rst-inflight", type=int, default=None)
    ap.add_argument("--max-vio-reanchors", type=int, default=None)
    ap.add_argument("--min-hover-pct", type=float, default=None)
    ap.add_argument("--require-hover-active", action="store_true")
    ap.add_argument("--max-corr-growth", type=float, default=None)
    ap.add_argument("--max-corr-m", type=float, default=None)
    ap.add_argument("--max-wrong-sign-pins", type=int, default=None)
    ap.add_argument("--max-locked-searches", type=int, default=None)
    ap.add_argument("--max-icp-cpu-frac", type=float, default=None)
    ap.add_argument("--min-rank2-u-perp-pct", type=float, default=None)
    ap.add_argument("--min-rank2-scans", type=int, default=None)
    ap.add_argument("--max-yaw-spin-drift", type=float, default=None)
    ap.add_argument("--require-alt-mode-override", action="store_true")
    ap.add_argument("--min-alt-mode-s", type=float, default=None)
    ap.add_argument("--max-alt-mode-rst", type=int, default=None)
    ap.add_argument("--min-automap-updates", type=int, default=None)
    ap.add_argument("--max-lidar-outage-s", type=float, default=None)
    ap.add_argument("--require-automap-match", action="store_true")
    ap.add_argument("--max-nan-ev-pos-rej", type=int, default=None)
    ap.add_argument("--max-ev-vel-rmse", type=float, default=None)
    ap.add_argument("--max-ev-vel-rmse-fwd", type=float, default=None)
    ap.add_argument("--max-ev-vel-rmse-right", type=float, default=None)
    ap.add_argument("--max-ev-vel-lag-ms", type=float, default=None)
    ap.add_argument("--waypoints", action="store_true", help="waypoint flight: label hover_hold as excursion")
    ap.add_argument("--json", action="store_true")
    return ap


def main():
    a = build_arg_parser().parse_args()

    rc = 0
    results = []
    any_gate = _has_any_gate(a)
    show_realism = _has_realism_gate(a) or (a.sup_dir is not None)
    for path in a.ulogs:
        r = score_ulog(path, sup_dir=a.sup_dir)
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
        if show_realism or r.get("sup_dir") is not None or r.get("ev_vel_n", 0) > 0:
            fmt_i = lambda v: "n/a" if v is None else str(int(v))
            fmt_f = lambda v, p="%.3f": "n/a" if (v is None or not math.isfinite(float(v))) else (p % float(v))
            print(
                "SCORE_REALISM %s: vio_reanc=%s | hover=%s(%s%%) corr_max=%sm corr_grow=%sm ws_pin=%s | "
                "locked_srch=%s icp_cpu=%s r2_uperp=%s%%(n=%s) | automap(match=%s upd=%s) lidar_out=%ss | "
                "nan_ev_rej=%d(vo=%d,aid=%d,none=%s) | ev_vel(%s,n=%d) rmse=%s(f=%s,r=%s)m/s lag=%sms | "
                "spin_drift=%sm(n=%d,%sdeg) | alt_ovr=%s(%.1fs,rst=%d)"
                % (
                    r["name"], fmt_i(r.get("vio_reanchors")),
                    fmt_i(r.get("hover_active_ticks")), fmt_f(r.get("hover_active_pct"), "%.1f"),
                    fmt_f(r.get("max_corr_m"), "%.3f"), fmt_f(r.get("corr_m_growth"), "%.3f"),
                    fmt_i(r.get("wrong_sign_pin_ticks")),
                    fmt_i(r.get("locked_searches")), fmt_f(r.get("icp_cpu_frac"), "%.3f"),
                    fmt_f(r.get("rank2_u_perp_valid_pct"), "%.1f"), fmt_i(r.get("rank2_scans")),
                    str(r.get("auto_map_matched")), fmt_i(r.get("auto_map_updates")),
                    fmt_f(r.get("max_lidar_outage_s"), "%.2f"),
                    int(r.get("nan_ev_pos_rej", 0)), int(r.get("vo_pos_nan_air", 0)),
                    int(r.get("aid_nan_rej_air", 0)), fmt_i(r.get("sup_none_air")),
                    str(r.get("ev_vel_ref") or "none"), int(r.get("ev_vel_n", 0)),
                    fmt_f(r.get("ev_vel_rmse"), "%.3f"), fmt_f(r.get("ev_vel_rmse_fwd"), "%.3f"),
                    fmt_f(r.get("ev_vel_rmse_right"), "%.3f"), fmt_f(r.get("ev_vel_lag_ms"), "%.0f"),
                    fmt_f(r.get("yaw_spin_drift_m"), "%.3f"), int(r.get("yaw_spin_count", 0)),
                    fmt_f(r.get("yaw_spin_max_deg"), "%.0f"),
                    str(r.get("alt_mode_override_ok")), float(r.get("alt_mode_s", 0.0)),
                    int(r.get("alt_mode_rsts", 0)),
                )
            )
        if any_gate:
            print("SCORE_GATE %s: %s%s" % (r["name"], "PASS" if not fails else "FAIL",
                                           (" (" + ", ".join(fails) + ")") if fails else ""))
    if a.json:
        print(json.dumps(results[0] if len(results) == 1 else results))
    return rc


if __name__ == "__main__":
    sys.exit(main())
