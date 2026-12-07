#!/usr/bin/env python3
"""Live 2D lidar localisation against a saved hall map -> the VIO pose with its drift taken out, for
vio_px4.py (--pose-topic /lidar_loc/poseimu). docs/lidar-loc.md.

  python3 lidar_loc.py --map hall_map.npz [--vio-topic /ov_msckf/poseimu] [--height0 0.25] [--sim]

The map comes from real/loopclose/scan_loc.py map (built on the laptop from an earlier walk or flight;
the Jetson only reads its lookup tables: numpy, Python 3.6). Per scan: the VIO pose at the scan's stamp
(from a 3 s buffer) is the prior, the beams are levelled with its roll/pitch (floor hits dropped), a
point-to-line ICP against the map gives a fix (only in the directions the scan constrains), and a filter
tracks the slowly drifting map <- VIO transform (x, y, yaw). Every VIO pose is re-published through that
transform, so the output is as smooth as OpenVINS between fixes. Height is untouched (the 2D lidar says
nothing about it). Until the first fix the raw VIO pose is passed through; the first fix searches
+-0.6 m / +-6 deg around the prior (VIO frames of runs started from the same taped mark coincide; start
somewhere else and give --init x y yaw in the map). 5 rejected fixes in a row = lost: search again.
The output stamp, covariance and quality inputs are OpenVINS's own.
Threads: scan matching runs in a worker thread on the newest scan only (older ones waiting are
dropped). On the Nano (2026-12-02, drone-ros:vio) ICP takes 22 ms median / 56 ms max and the search
868 ms, against 2.3 / 72 ms on the laptop; in the ROS callback the search would have held up every
re-published VIO pose for ~0.9 s at the first fix and after each loss. A lock covers the VIO buffer and
the map <- VIO transform only while copying them.
"""
import argparse
import collections
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loopclose"))
from scan_loc import Fuser, GridMap, icp, level_scan, search  # noqa: E402


def rpy_from_q(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def qz_mul(yaw, x, y, z, w):
    """Rotate a body->world quaternion (xyzw) about world z by yaw: q' = qz(yaw) * q."""
    s, c = math.sin(yaw / 2), math.cos(yaw / 2)
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--vio-topic", default="/ov_msckf/poseimu")
    ap.add_argument("--out", default="/lidar_loc/poseimu")
    ap.add_argument("--mount", type=float, nargs=3, default=[0.0, 0.0, 0.23], help="lidar in the VIO body frame, m")
    ap.add_argument("--height0", type=float, default=0.0, help="VIO body origin above the floor at the start, m")
    ap.add_argument("--init", type=float, nargs=3, default=None, help="map x y yaw(deg) of the start")
    ap.add_argument("--search-xy", type=float, default=0.6)
    ap.add_argument("--search-yaw", type=float, default=6.0)
    ap.add_argument("--min-inl", type=float, default=0.5)
    ap.add_argument("--min-height", type=float, default=0.4, help="no fixes below this (on the ground)")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--log")
    a = ap.parse_args()

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import LaserScan

    m = GridMap.load(a.map)
    print("lidar_loc: map %s, %d x %d cells, %d occupied" % (a.map, m.nx, m.ny, int(m.occ.sum())), flush=True)
    rclpy.init()
    node = rclpy.create_node("lidar_loc", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    pub = node.create_publisher(PoseWithCovarianceStamped, a.out, 20)
    buf = collections.deque(maxlen=200)  # (t, x, y, z, roll, pitch, yaw)
    fz = Fuser()
    st = {"z0": None, "search": True, "fix": 0, "ok": 0, "rej": 0, "lost": 0, "ms": [], "last": None}
    lock = threading.Lock()
    newest = {"scan": None}
    wake = threading.Event()
    log = open(a.log, "w", buffering=1) if a.log else None
    if log:
        log.write("t,status,fix_x,fix_y,fix_yaw,inl,rank,tx,ty,tyaw\n")

    def vio_at(t):
        with lock:
            bl = list(buf)
        if len(bl) < 2 or t < bl[0][0] - 0.05:
            return None
        if t >= bl[-1][0]:
            return np.array(bl[-1][1:]) if t - bl[-1][0] < 0.15 else None
        T = np.array([b[0] for b in bl])
        i = int(np.searchsorted(T, t))
        b0, b1 = np.array(bl[i - 1]), np.array(bl[i])
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        out = b0[1:] + f * (b1[1:] - b0[1:])
        for k in (3, 4, 5):  # angles
            d = math.atan2(math.sin(b1[k + 1] - b0[k + 1]), math.cos(b1[k + 1] - b0[k + 1]))
            out[k] = b0[k + 1] + f * d
        return out

    def on_vio(msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        r, pt, y = rpy_from_q(o.x, o.y, o.z, o.w)
        with lock:
            if st["z0"] is None:
                st["z0"] = p.z
            buf.append((t, p.x, p.y, p.z, r, pt, y))
            x = None if fz.x is None else np.array(fz.x, float)
        out = PoseWithCovarianceStamped()
        out.header = msg.header
        out.pose.covariance = msg.pose.covariance
        if x is None:
            out.pose.pose = msg.pose.pose
        else:
            c, s = math.cos(x[2]), math.sin(x[2])
            out.pose.pose.position.x = c * p.x - s * p.y + x[0]
            out.pose.pose.position.y = s * p.x + c * p.y + x[1]
            out.pose.pose.position.z = p.z
            qx, qy, qz, qw = qz_mul(x[2], o.x, o.y, o.z, o.w)
            out.pose.pose.orientation.x, out.pose.pose.orientation.y = qx, qy
            out.pose.pose.orientation.z, out.pose.pose.orientation.w = qz, qw
        pub.publish(out)

    def on_scan(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with lock:
            newest["scan"] = (t, np.array(msg.ranges, float), msg.angle_min, msg.angle_increment)
        wake.set()

    def worker():
        while rclpy.ok():
            if not wake.wait(0.5):
                continue
            wake.clear()
            with lock:
                sc, newest["scan"] = newest["scan"], None
            if sc is not None:
                process(*sc)

    def process(t, ranges, angle_min, angle_inc):
        v = vio_at(t)
        if v is None or st["z0"] is None:
            return
        h = v[2] - st["z0"] + a.height0
        if h < a.min_height:
            return
        c0 = time.time()
        L, _ = level_scan(ranges, angle_min, angle_inc, v[3], v[4], a.mount,
                          rmin=(0.15 if a.sim else 0.35), height=h)
        if len(L) < 20:
            return
        vp = np.array([v[0], v[1], v[5]])
        with lock:
            prior = fz.apply(vp) if fz.x is not None else None
            need_search = st["search"]
        if prior is None:
            prior = np.array([a.init[0], a.init[1], math.radians(a.init[2])]) if a.init is not None else vp
        if need_search:
            prior, _ = search(m, L, prior, xy=a.search_xy, yaw_deg=a.search_yaw)
        fix = icp(m, L, prior)
        status = "none"
        with lock:
            if fix is not None and fix["inl"] >= a.min_inl:
                st["fix"] += 1
                if fz.x is None:
                    fz.init(fix["pose"], vp, t)
                    st["search"] = False
                    status = "init"
                else:
                    status = fz.update(t, fix, vp)
                    if status == "reset":
                        fz.x = None
                        st["search"] = True
                        st["lost"] += 1
                st["ok" if status in ("ok", "init") else "rej"] += 1
            st["ms"].append((time.time() - c0) * 1e3)
            tx = np.array(fz.x, float) if fz.x is not None else (np.nan,) * 3
        if log:
            fp = fix["pose"] if fix is not None else (np.nan,) * 3
            log.write("%.3f,%s,%.3f,%.3f,%.4f,%.2f,%d,%.3f,%.3f,%.4f\n" % (
                t, status, fp[0], fp[1], fp[2], fix["inl"] if fix is not None else 0,
                fix["rank"] if fix is not None else -1, tx[0], tx[1], tx[2]))

    node.create_subscription(PoseWithCovarianceStamped, a.vio_topic, on_vio, 50)
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)

    def report():
        with lock:
            ms = sorted(st["ms"])
            x = None if fz.x is None else np.array(fz.x, float)
        tr = "none" if x is None else "%+.2f %+.2f m %+.1f deg" % (x[0], x[1], math.degrees(x[2]))
        print("lidar_loc: fixes %d (used %d, rejected %d, lost %d) in 5 s, %s ms median | map <- VIO %s" % (
            st["fix"], st["ok"], st["rej"], st["lost"], "%.0f" % ms[len(ms) // 2] if ms else "-", tr), flush=True)
        with lock:
            st.update(fix=0, ok=0, rej=0, ms=[])

    from rclpy.clock import Clock, ClockType
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    threading.Thread(target=worker, daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
