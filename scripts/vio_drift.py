#!/usr/bin/env python3
"""SITL only: make the simulator's OpenVINS drift like the real one before anything uses it.

  source scripts/env.sh && python3 scripts/vio_drift.py --scale 0.03 --yaw 2.0 --rw 0.06 [--seed 1]

In the sim OpenVINS drifts ~0.1-0.2 % of the path (perfect cameras); on the bench it drifts 1-3 %
(0.83-3.04 m end-to-start on the 70-102 m hall loops). To test what a drift-removing source (the lidar
map, docs/lidar-loc.md) is worth in closed loop, this re-publishes /ov_msckf/poseimu on
/vio_drift/poseimu with the drift scan_loc.py --drift-* uses offline: each horizontal increment scaled by
(1 + --scale), rotated by a yaw that grows at --yaw deg/min (the orientation gets the same yaw), plus a
position random walk of --rw m/sqrt(s). Height and covariance pass through.
"""
import argparse
import math
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.parameter import Parameter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.03)
    ap.add_argument("--yaw", type=float, default=2.0, help="deg/min")
    ap.add_argument("--rw", type=float, default=0.06, help="m/sqrt(s)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("vio_drift", parameter_overrides=[Parameter("use_sim_time", value=True)])
    pub = node.create_publisher(PoseWithCovarianceStamped, "/vio_drift/poseimu", 20)
    rng = np.random.default_rng(a.seed)
    st = {"t0": None, "prev": None, "out": None}

    def on_pose(m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if st["t0"] is None or (st["prev"] is not None and (t <= st["prev"][0] or t - st["prev"][0] > 1.0)):
            st["t0"], st["prev"], st["out"] = t, (t, p.x, p.y), (p.x, p.y)  # (re)start: no drift yet
        th = math.radians(a.yaw) / 60.0 * (t - st["t0"])
        dt = t - st["prev"][0]
        dx, dy = (p.x - st["prev"][1]) * (1 + a.scale), (p.y - st["prev"][2]) * (1 + a.scale)
        c, s = math.cos(th), math.sin(th)
        nx, ny = rng.normal(0, a.rw * math.sqrt(max(dt, 0.0)), 2) if dt > 0 else (0.0, 0.0)
        ox, oy = st["out"][0] + c * dx - s * dy + nx, st["out"][1] + s * dx + c * dy + ny
        st["prev"], st["out"] = (t, p.x, p.y), (ox, oy)
        out = PoseWithCovarianceStamped()
        out.header = m.header
        out.pose.covariance = m.pose.covariance
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = ox, oy, p.z
        hs, hc = math.sin(th / 2), math.cos(th / 2)  # q' = qz(th) * q
        out.pose.pose.orientation.x = hc * o.x - hs * o.y
        out.pose.pose.orientation.y = hc * o.y + hs * o.x
        out.pose.pose.orientation.z = hc * o.z + hs * o.w
        out.pose.pose.orientation.w = hc * o.w - hs * o.z
        pub.publish(out)

    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 50)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
