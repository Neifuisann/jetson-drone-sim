#!/usr/bin/env python3
"""Build real/laptop/fixtures/flight12_home_anchor.npz for the home-anchor regression test.

Why: the flight #12 bags (data_bench/flight_sessions/20261220_161906/jetson/rec_20261220_0919*/0921*/0922*) are
git-ignored and need ROS to read. The test needs only the levelled, yaw-deskewed lidar scans (the exact input
pos_supervisor gives home_anchor.py) plus the EKF pose, for the take-off hover and the final approach of each RTH.

Usage (ROS Jazzy sourced, px4_msgs from ros2_ws):
  source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
  python3 real/laptop/make_home_anchor_fixture.py [session_dir] [out.npz]

Kept: scans in the first 16 s of each bag (capture) and the last 35 s (approach + landing). Level/deskew as in
pos_supervisor's lidar worker: mount (0, 0, 0.23), rmin 0.35, rmax 11.5, PX4 FRD roll / -pitch.
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))

from scan_loc import deskew_scan_yaw, level_scan  # noqa: E402

FLIGHTS = ("rec_20261220_091929", "rec_20261220_092105", "rec_20261220_092257")


def rpy_wxyz(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch


def read_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = [w for w in ("/scan", "/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_attitude",
                        "/fmu/out/vehicle_status_v4") if w in types]
    cls = {k: get_message(types[k]) for k in want}
    r.set_filter(rosbag2_py.StorageFilter(topics=want))
    scans, lp, att, st = [], [], [], []
    while r.has_next():
        tp, data, rx = r.read_next()
        m = deserialize_message(data, cls[tp])
        tr = rx * 1e-9
        if tp == "/scan":
            scans.append((tr, m.angle_min, m.angle_increment, m.scan_time, np.array(m.ranges, np.float64)))
        elif tp.startswith("/fmu/out/vehicle_local"):
            lp.append((tr, m.x, m.y, m.vx, m.vy, m.heading, m.dist_bottom))
        elif tp == "/fmu/out/vehicle_attitude":
            att.append((tr,) + tuple(float(v) for v in m.q))
        else:
            st.append((tr, m.arming_state))
    return scans, np.array(lp), np.array(att), np.array(st, float)


def main():
    sess = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data_bench/flight_sessions/20261220_161906/jetson")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "real/laptop/fixtures/flight12_home_anchor.npz")
    res = {}
    for k, name in enumerate(FLIGHTS):
        scans, lp, att, st = read_bag(os.path.join(sess, name))
        t0, t1 = scans[0][0], scans[-1][0]
        hd = np.unwrap(lp[:, 5])
        rows, pts = [], []
        for (t, a0, da, stime, rng) in scans:
            if not (t - t0 <= 16.0 or t1 - t <= 35.0):
                continue
            i = min(np.searchsorted(lp[:, 0], t), len(lp) - 1)
            ia = min(np.searchsorted(att[:, 0], t), len(att) - 1)
            ks = max(0, np.searchsorted(st[:, 0], t) - 1)
            roll, pitch = rpy_wxyz(*att[ia, 1:5])
            n, e = np.interp(t, lp[:, 0], lp[:, 1]), np.interp(t, lp[:, 0], lp[:, 2])
            yaw = np.interp(t, lp[:, 0], hd)
            hagl = float(lp[i, 6])
            L, ba = level_scan(rng, a0, da, roll, -pitch, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=hagl)
            if 0.03 < stime < 0.5 and len(L):
                wz = (np.interp(t + 0.08, lp[:, 0], hd) - np.interp(t - 0.08, lp[:, 0], hd)) / 0.16
                L = deskew_scan_yaw(L, ba, wz, stime, 0.0, 0.5)
            rows.append((t - t0, n, e, yaw, hagl, math.hypot(lp[i, 3], lp[i, 4]), float(st[ks, 1] == 2), len(L)))
            pts.append(np.asarray(L, np.float32).reshape(-1, 2))
        res["f%d_rows" % (k + 1)] = np.array(rows, np.float64)
        res["f%d_pts" % (k + 1)] = np.vstack(pts).astype(np.float32)
        print(name, len(rows), "scans", sum(len(p) for p in pts), "points")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **res)
    print(out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
