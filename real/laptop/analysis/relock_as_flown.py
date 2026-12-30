#!/usr/bin/env python3
"""Which map relocks of a flight would move the map instead of the drone (pos_supervisor.py --lidar-relock-keep-m)?

Usage:
  scripts/ros.sh python3 real/laptop/analysis/relock_as_flown.py <bag dir>...

Feeds what was flown into the real PositionSupervisor.on_lidar_fix, in the order it came: EKF position and heading, the speed the EKF was sent,
and every map match of the flight's pos_lidar_*.csv. Same answer every time; replay_bag_supervisor.py searches the map again and
locks at another moment in each run (flight #19.2: after 14, 26 or 83 s), so it cannot show one certain relock.
Not shown: what the drone would have done afterwards, because the matches after a moved map are those of the flight.
Bags before 2026-12-19 are no use here: their clock is not that of the CSV files.
"""
import csv
import glob
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/laptop", "real/jetson", "real/loopclose")]
import lidar_truth as lt  # noqa: E402
import pos_supervisor as ps  # noqa: E402


def flown(bag):
    """[(t, kind, data)] in time order: ekf (n, e, h, vn, ve, yaw), vel (forward, right), fix (CSV row)."""
    from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition, VehicleOdometry
    from rclpy.serialization import deserialize_message as ds
    out = []
    for _ts, topic, d in lt.rows(bag, ("/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_attitude", "/fmu/in/vehicle_visual_odometry")):
        if topic.endswith("attitude"):
            m = ds(d, VehicleAttitude)
            out.append((m.timestamp_sample * 1e-6, "att", [float(q) for q in m.q]))
        elif topic.endswith("position_v1"):
            m = ds(d, VehicleLocalPosition)
            out.append((m.timestamp_sample * 1e-6, "ekf", (m.x, m.y, m.z, m.vx, m.vy, m.vz, m.dist_bottom, m.dist_bottom_valid, m.xy_reset_counter)))
        else:
            m = ds(d, VehicleOdometry)
            if np.all(np.isfinite(m.velocity[:2])):
                out.append((m.timestamp_sample * 1e-6, "vel", (float(m.velocity[0]), float(m.velocity[1]))))
    t0, t1, seen = min(o[0] for o in out), max(o[0] for o in out), set()
    for f in glob.glob(os.path.join(ROOT, "data_bench", "**", "pos_lidar_*.csv"), recursive=True):
        if os.path.basename(f) in seen:
            continue
        seen.add(os.path.basename(f))
        for r in csv.DictReader(open(f)):
            try:
                if t0 < float(r["t_scan"]) < t1:
                    out.append((float(r["t_scan"]) + 0.12, "fix", r))       # a match is known about 0.1 s after its scan
            except (TypeError, ValueError):
                pass
    return sorted(out, key=lambda o: o[0]), t0


def replay(bag, keep_m=0.5):
    """[(s since the bag began, jump m, moved the map?, m the EKF had left dead reckoning in 15 s or None)] for every relock over 0.5 m."""
    rows, t0 = flown(bag)
    s = ps.PositionSupervisor(allow_lidar=True, allow_vio=False, lidar_relock_keep_m=keep_m)
    out, flown_t = [], None
    for t, kind, d in rows:
        if kind == "att":
            s.on_ekf_att(t, d)
        elif kind == "ekf":
            s.on_ekf_lpos(t, *d[:8], True, d[8])
        elif kind == "vel":
            s.filter_belly_vel(t, ([d[0], d[1], 0.0], [0.01, 0.01, 100.0]))
        elif d["mx"] != "nan" and d["map_tx"] != "nan" and d["status"] in ("init", "ok", "relock_wait", "relock"):
            tscan, flown_m = t - 0.12, tuple(float(d[k]) for k in ("map_tx", "map_ty", "map_dyaw"))
            if flown_t != flown_m or s.map_to_ekf is None:
                s.drop_map_lock()
                s.map_to_ekf, flown_t = flown_m, flown_m
            before, last, drag = s.map_moves, s.lidar_last_good_err, s._reck_drag(tscan, 15.0)
            s.lidar_lost = d["status"] in ("relock_wait", "relock")
            st = s.on_lidar_fix(tscan, np.array([float(d["mx"]), float(d["my"]), float(d["myaw"])]), int(d["rank"]), float(d["inl"]),
                                int(d["n_matched"]), now=t, lxy=(float(d["lxy0"]), float(d["lxy1"])), thr=float(d["thr"]))
            if st == "relock" and last is not None:
                g, moved = s.lidar_last_good_err, s.map_moves > before
                ek, lx = s.ekf_at(tscan), ps.rot2_xy(flown_m[2], float(d["mx"]), -float(d["my"]))
                e = (flown_m[0] + lx[0] - ek[0], flown_m[1] + lx[1] - ek[1])
                jump = math.hypot(e[0] - last[1], e[1] - last[2])
                if jump > 0.5:
                    out.append((round(tscan - t0, 1), round(jump, 2), moved, None if drag is None else round(math.hypot(*drag), 2),
                                None if drag is None else round(math.hypot(drag[0] + e[0], drag[1] + e[1]), 2)))
                if moved:
                    s.map_to_ekf = flown_m          # the matches that follow are those of the flight
                    s.lidar_last_good_err = (g[0], e[0], e[1], g[3])
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    for b in sys.argv[1:]:
        print(os.path.basename(os.path.normpath(b)))
        for t, j, moved, d0, d1 in replay(b):
            print("  %6.1f s  relock %.2f m from the last fix: %s   EKF against dead reckoning over 15 s: %s" % (
                t, j, "MOVE THE MAP" if moved else "move the drone", "unknown (speed had a gap)" if d0 is None else "%.2f m, with the relock %.2f m" % (d0, d1)))
