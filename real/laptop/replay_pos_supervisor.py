#!/usr/bin/env python3
"""Offline replay of real PX4 ULogs (e.g. log79/log80) through real/jetson/pos_supervisor.py.

Feeds real vehicle_attitude, vehicle_local_position, manual_control_setpoint, vehicle_visual_odometry
(VIO), and optionally 360-deg obstacle_distance scans (as 2D lidar scan-to-map against a GridMap
built from the initial still scans) into PositionSupervisor, and compares what it would have published
versus the EV messages logged on the FC. The RAW VIO label refers to vehicle_visual_odometry,
which may already contain supervised output, including velocity-only rows.

Usage:
  python3 real/laptop/replay_pos_supervisor.py data_bench/fclog/log79_*.ulg data_bench/fclog/log80_*.ulg
  python3 real/laptop/replay_pos_supervisor.py --csv-dir logs/replay7980 data_bench/fclog/log79_*.ulg data_bench/fclog/log80_*.ulg

Why the defaults:
  --mode both     runs both VIO-only (exact defaults) and Lidar+VIO (using the logged 72-bin 5-deg
                  obstacle_distance scans, --obs-min-pts 25 since 5-deg binning has ~40 hits vs ~330
                  raw beams on /scan).
  --map-window 15 builds the room GridMap from the first 15 s of the first ULog (still on ground /
                  early hover) so both log79 and log80 are localised against the same room map.
"""
import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))

from pos_supervisor import PositionSupervisor, rpy_from_q_wxyz, wrap_pi  # noqa: E402
from scan_loc import GridMap, icp, rot2, search  # noqa: E402


def _read_ulog(path):
    # Only file replay requires pyulog; score helpers work on NumPy arrays.
    from pyulog import ULog
    return ULog(path)


def get_ds(u, name):
    for d in u.data_list:
        if d.name == name:
            return d.data
    return None


def obs_bins_to_pts(row_cm, rmin=0.20, rmax=7.80):
    """72 x 5 deg BODY_FRD obstacle_distance cm -> (N, 2) FLU horizontal points (x fwd, y left)."""
    r = np.asarray(row_cm, float) * 0.01
    ok = (r > rmin) & (r < rmax)
    if not np.any(ok):
        return np.zeros((0, 2), float)
    idx = np.nonzero(ok)[0]
    a_flu = -np.radians(idx * 5.0)
    return np.stack([r[idx] * np.cos(a_flu), r[idx] * np.sin(a_flu)], 1)


def build_map_from_ulog(path, map_window_s=15.0):
    """Build a GridMap in FLU/NWU from the first map_window_s seconds of obstacle_distance scans."""
    u = _read_ulog(path)
    obs = get_ds(u, "obstacle_distance")
    lp = get_ds(u, "vehicle_local_position")
    att = get_ds(u, "vehicle_attitude")
    if obs is None or lp is None or att is None:
        return None
    t_obs = obs["timestamp"] * 1e-6
    t_lp = lp["timestamp"] * 1e-6
    t_att = att["timestamp"] * 1e-6
    t0 = t_obs[0]
    pts = []
    for k in range(len(t_obs)):
        if t_obs[k] - t0 > map_window_s:
            break
        row = [obs["distances[%d]" % b][k] for b in range(72)]
        L = obs_bins_to_pts(row)
        if len(L) < 15:
            continue
        ia = int(np.clip(np.searchsorted(t_att, t_obs[k]), 0, len(t_att) - 1))
        il = int(np.clip(np.searchsorted(t_lp, t_obs[k]), 0, len(t_lp) - 1))
        _, _, yaw_ned = rpy_from_q_wxyz(att["q[0]"][ia], att["q[1]"][ia], att["q[2]"][ia], att["q[3]"][ia])
        # NED (x, y, yaw) -> FLU/NWU map (x, -y, -yaw)
        mx, my, myaw = float(lp["x"][il]), -float(lp["y"][il]), -yaw_ned
        W = L @ rot2(myaw).T + np.array([mx, my])
        pts.append(W)
    if not pts:
        return None
    return GridMap.build(np.concatenate(pts, 0), res=0.05, min_hits=2)


def raw_vio_stats(vo, lp):
    """Score logged EV only. A missing XY row breaks continuity; never diff a compacted track."""
    stats = dict(raw_n=0, raw_xy=0, raw_q50=0, raw_pairs=0, raw_innov_n=0,
                 raw_max_step=math.nan, raw_max_spd=math.nan, raw_max_innov_q50=math.nan)
    if vo is None or not len(vo["timestamp"]):
        return stats

    # Keep microseconds for the continuity cutoff and avoid unsigned subtraction.
    t = np.asarray(vo["timestamp"], dtype=float)
    xy = np.column_stack([vo["position[0]"], vo["position[1]"]])
    valid = np.isfinite(xy).all(axis=1)
    q50 = valid & (vo["quality"] >= 50)
    stats.update(raw_n=len(t), raw_xy=int(valid.sum()), raw_q50=int(q50.sum()))

    # Match the published-step window below. Quality gates innovation, not motion.
    dt = np.diff(t)
    pairs = valid[:-1] & valid[1:] & (dt > 0) & (dt <= 350000)
    if pairs.any():
        delta = xy[1:][pairs] - xy[:-1][pairs]
        step = np.hypot(delta[:, 0], delta[:, 1])
        speed = step / np.maximum(dt[pairs] * 1e-6, 1e-3)
        stats.update(raw_pairs=len(step), raw_max_step=float(step.max()), raw_max_spd=float(speed.max()))

    # Keep the original next-local-position match; reject a missing reference, don't fill it.
    if q50.any() and lp is not None and len(lp["timestamp"]):
        il = np.searchsorted(lp["timestamp"], t[q50]).clip(0, len(lp["timestamp"]) - 1)
        diff = xy[q50] - np.column_stack([lp["x"][il], lp["y"][il]])
        innov = np.hypot(diff[:, 0], diff[:, 1])
        innov = innov[np.isfinite(innov)]
        if len(innov):
            stats.update(raw_innov_n=len(innov), raw_max_innov_q50=float(innov.max()))
    return stats


def format_raw_vio(r):
    def metric(value, fmt):
        return fmt % value if math.isfinite(value) else "n/a"

    return ("RAW VIO: n=%d, finite_xy=%d (q>=50: %d), pairs(0<dt<=350ms)=%d, "
            "max_step=%s, max_spd=%s, max_innov(q>=50,n=%d)=%s" % (
                r["raw_n"], r["raw_xy"], r["raw_q50"], r["raw_pairs"],
                metric(r["raw_max_step"], "%.3fm"), metric(r["raw_max_spd"], "%.2fm/s"),
                r["raw_innov_n"], metric(r["raw_max_innov_q50"], "%.3fm")))


def replay_ulog(path, gmap=None, mode="vio", rate_hz=8.0, v_nudge=0.05, csv_path=None):
    u = _read_ulog(path)
    att = get_ds(u, "vehicle_attitude")
    lp = get_ds(u, "vehicle_local_position")
    vo = get_ds(u, "vehicle_visual_odometry")
    mc = get_ds(u, "manual_control_setpoint")
    obs = get_ds(u, "obstacle_distance") if (mode == "lidar_vio" and gmap is not None) else None

    # Build unified chronological event stream
    events = []
    for i in range(len(att["timestamp"])):
        events.append((att["timestamp"][i] * 1e-6, 0, i))
    for i in range(len(lp["timestamp"])):
        events.append((lp["timestamp"][i] * 1e-6, 1, i))
    if mc is not None:
        for i in range(len(mc["timestamp"])):
            events.append((mc["timestamp"][i] * 1e-6, 2, i))
    if vo is not None:
        for i in range(len(vo["timestamp"])):
            events.append((vo["timestamp"][i] * 1e-6, 3, i))
    if obs is not None:
        for i in range(len(obs["timestamp"])):
            events.append((obs["timestamp"][i] * 1e-6, 4, i))
    events.sort(key=lambda e: (e[0], e[1]))

    t_start = events[0][0]
    t_end = events[-1][0]
    tick_dt = 1.0 / rate_hz
    next_tick = t_start + tick_dt

    log_f = open(csv_path, "w") if csv_path else None
    if log_f is not None:
        log_f.write(PositionSupervisor.LOG_HEADER)

    sup = PositionSupervisor(
        rate_hz=rate_hz,
        v_nudge=v_nudge,
        allow_lidar=(obs is not None),
        allow_vio=True,
        lidar_min_pts=25 if obs is not None else 35,
        hover_min_pts=28 if obs is not None else 50,
        lidar_min_inl=0.45 if obs is not None else 0.50,
        hover_min_inl=0.55 if obs is not None else 0.60,
        log=log_f,
    )

    pub_rows = []
    # Map initial pose = first EKF pose in FLU/NWU
    _, _, yaw0 = rpy_from_q_wxyz(att["q[0]"][0], att["q[1]"][0], att["q[2]"][0], att["q[3]"][0])
    map_init = (float(lp["x"][0]), -float(lp["y"][0]), -yaw0)

    for t, kind, idx in events:
        while next_tick <= t:
            out = sup.step(next_tick)
            if out is not None:
                pub_rows.append(out)
            next_tick += tick_dt

        if kind == 0:
            sup.on_ekf_att(t, (float(att["q[0]"][idx]), float(att["q[1]"][idx]),
                               float(att["q[2]"][idx]), float(att["q[3]"][idx])))
        elif kind == 1:
            sup.on_ekf_lpos(
                t, float(lp["x"][idx]), float(lp["y"][idx]), float(lp["z"][idx]),
                float(lp["vx"][idx]), float(lp["vy"][idx]), float(lp["vz"][idx]),
                hagl=float(lp["dist_bottom"][idx]),
                hagl_valid=bool(lp["dist_bottom_valid"][idx] > 0),
                xy_valid=bool(lp["xy_valid"][idx] > 0),
                xy_rst=int(lp["xy_reset_counter"][idx]),
                vxy_rst=int(lp["vxy_reset_counter"][idx]),
                hdg_rst=int(lp["heading_reset_counter"][idx]),
            )
        elif kind == 2:
            sup.on_rc(t, float(mc["roll"][idx]), float(mc["pitch"][idx]),
                      float(mc["yaw"][idx]), float(mc["throttle"][idx]))
        elif kind == 3:
            ts = float(vo["timestamp_sample"][idx]) * 1e-6
            if ts <= 0.0 or abs(t - ts) > 5.0:
                ts = t
            px, py, pz = float(vo["position[0]"][idx]), float(vo["position[1]"][idx]), float(vo["position[2]"][idx])
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            qw, qx, qy, qz = (float(vo["q[0]"][idx]), float(vo["q[1]"][idx]),
                              float(vo["q[2]"][idx]), float(vo["q[3]"][idx]))
            q_val = int(vo["quality"][idx])
            sup.on_vio_pose(ts, (px, py, pz), (qx, qy, qz, qw), None, t,
                            prealigned_ned=True, ext_quality=q_val)
        elif kind == 4:
            row = [obs["distances[%d]" % b][idx] for b in range(72)]
            L = obs_bins_to_pts(row)
            if len(L) < 20:
                sup.on_lidar_fix(t, None, 0, 0.0, len(L), now=t)
                continue
            prior, need_search, ek = sup.map_prior_from_ekf(t, default_init=map_init)
            if ek is None or prior is None:
                continue
            if need_search:
                prior, _ = search(gmap, L, prior, xy=0.6, yaw_deg=6.0)
            fix = icp(gmap, L, prior, lam_min=15.0)
            if fix is not None:
                sup.on_lidar_fix(t, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=t)
            else:
                sup.on_lidar_fix(t, None, 0, 0.0, 0, now=t)

    if log_f is not None:
        log_f.close()

    # Published stats: compute step relative to (EKF + prev_offset), i.e., innovation delta / dt
    n_pub = len(pub_rows)
    n_lidar = sum(1 for r in pub_rows if r["source"] == "lidar")
    n_vio = sum(1 for r in pub_rows if r["source"] == "vio")
    n_hover = sum(1 for r in pub_rows if r["hover_hold"])
    max_innov = max((r["innov_m"] for r in pub_rows), default=0.0)
    max_raw_step = 0.0
    max_rel_step = 0.0
    max_rel_rate = 0.0
    max_rst = max((r["reset_counter"] for r in pub_rows), default=0)

    for k in range(1, n_pub):
        r0, r1 = pub_rows[k - 1], pub_rows[k]
        dt = r1["t"] - r0["t"]
        if dt <= 0.0 or dt > 0.35:
            continue
        p_step = math.hypot(r1["pos"][0] - r0["pos"][0], r1["pos"][1] - r0["pos"][1])
        max_raw_step = max(max_raw_step, p_step)
        # Exact supervisor innovation delta (pub - ekf at supervisor's exact sample EKF pose)
        e0x, e0y = r0["pos"][0] - r0["ekf_xy"][0], r0["pos"][1] - r0["ekf_xy"][1]
        e1x, e1y = r1["pos"][0] - r1["ekf_xy"][0], r1["pos"][1] - r1["ekf_xy"][1]
        d_rel = math.hypot(e1x - e0x, e1y - e0y)
        # Check only outward growth (not EKF moving toward steady pub)
        if math.hypot(e1x, e1y) > math.hypot(e0x, e0y):
            max_rel_step = max(max_rel_step, d_rel)
            max_rel_rate = max(max_rel_rate, d_rel / dt)

    # Also verify exact internal innovation rate from supervisor's own logged ekf_x/y
    return {
        "file": os.path.basename(path),
        "mode": mode,
        "dur_s": t_end - t_start,
        **raw_vio_stats(vo, lp),
        "pub_n": n_pub,
        "pub_lidar": n_lidar,
        "pub_vio": n_vio,
        "pub_hover": n_hover,
        "pub_max_innov": max_innov,
        "pub_max_step": max_raw_step,
        "pub_max_rel_step": max_rel_step,
        "pub_max_rel_rate": max_rel_rate,
        "pub_max_rst": max_rst,
        "reanchors": sup.reanchors,
        "lidar_stats": dict(sup.lidar_stats),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--mode", choices=("vio", "lidar_vio", "both"), default="both")
    ap.add_argument("--map-window", type=float, default=15.0)
    ap.add_argument("--rate", type=float, default=8.0)
    ap.add_argument("--v-nudge", type=float, default=0.05)
    ap.add_argument("--csv-dir", default="")
    a = ap.parse_args()

    if a.csv_dir:
        os.makedirs(a.csv_dir, exist_ok=True)

    gmap = None
    if a.mode in ("lidar_vio", "both"):
        gmap = build_map_from_ulog(a.ulogs[0], a.map_window)
        if gmap is not None:
            print("Built room map from %s (first %.0f s): %dx%d cells, %d occ" % (
                os.path.basename(a.ulogs[0]), a.map_window, gmap.nx, gmap.ny, int(gmap.occ.sum())))

    modes = ("vio", "lidar_vio") if a.mode == "both" else (a.mode,)
    step_lim = a.v_nudge / a.rate
    print("Rate limit: %.3f m/s at %.1f Hz -> %.4f m/tick" % (a.v_nudge, a.rate, step_lim))
    print("")
    for path in a.ulogs:
        for m in modes:
            csv_p = None
            if a.csv_dir:
                csv_p = os.path.join(a.csv_dir, "%s_%s.csv" % (os.path.splitext(os.path.basename(path))[0], m))
            r = replay_ulog(path, gmap=gmap if m == "lidar_vio" else None, mode=m,
                            rate_hz=a.rate, v_nudge=a.v_nudge, csv_path=csv_p)
            print("[%s | %s] dur=%.1fs | %s" % (r["file"], r["mode"], r["dur_s"], format_raw_vio(r)))
            print("  SUPERVISOR: pub=%d (lidar=%d, vio=%d, hover=%d), reanchors=%d, reset_cnt=%d | "
                  "max_innov=%.3fm, max_rel_step=%.4fm (%.3fm/s), max_abs_step=%.3fm" % (
                      r["pub_n"], r["pub_lidar"], r["pub_vio"], r["pub_hover"], r["reanchors"], r["pub_max_rst"],
                      r["pub_max_innov"], r["pub_max_rel_step"], r["pub_max_rel_rate"], r["pub_max_step"]))
            if m == "lidar_vio":
                print("  LIDAR: %s" % r["lidar_stats"])
            # Also check exact CSV internal innovation delta per tick if written
            if csv_p and os.path.exists(csv_p):
                rows = np.genfromtxt(csv_p, delimiter=",", names=True, dtype=None, encoding="utf-8")
                if rows.ndim == 1 and len(rows) > 1:
                    t = rows["t"]
                    dt = np.diff(t)
                    cont = (dt > 0) & (dt <= 0.35)
                    ex = rows["pub_x"] - rows["ekf_x"]
                    ey = rows["pub_y"] - rows["ekf_y"]
                    en = np.hypot(ex, ey)
                    de = np.hypot(np.diff(ex), np.diff(ey))
                    grow = cont & (en[1:] > en[:-1])
                    if np.any(grow):
                        print("  CSV CHECK (exact EKF): max growing |d(innov)| = %.4f m (max rate %.4f m/s vs limit %.4f m/s)" % (
                            float(de[grow].max()), float((de[grow] / dt[grow]).max()), a.v_nudge))
                    else:
                        print("  CSV CHECK (exact EKF): 0 growing innovation steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
