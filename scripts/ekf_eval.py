#!/usr/bin/env python3
"""Score PX4's own position estimate (what the drone flies on) against the simulator's ground truth.

  source scripts/env.sh && python3 scripts/ekf_eval.py [--csv logs/ekf_eval.csv]    (Ctrl-C / SIGINT to stop)

vio_eval.py scores OpenVINS alone; this scores the EKF2 output (/fmu/out/vehicle_local_position, NED,
origin where EKF2 started) after everything it fuses (flow, rangefinder, external vision). Truth is the
model pose (/sim/ground_truth/odom, world ENU). The EKF's north is the world's +y in the PX4 gz worlds, so
NED (n, e) = world (y, x) minus the start; a constant heading offset (EKF yaw vs world) is removed by a
2D fit of yaw + offset over the whole flight ("fit"), and also reported without it ("raw", start-aligned).

Prints: samples, EKF error RMSE / max / final (fit and raw), the true distance flown, and where the drone
really ended vs where it started (the return error of a closed route).
"""
import argparse
import math
import signal
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import VehicleLocalPosition


class Eval(Node):
    def __init__(self):
        super().__init__("ekf_eval", parameter_overrides=[Parameter("use_sim_time", value=True)])
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.truth = None
        self.rows = []  # t, truth n, e, ekf n, e, z_truth, ekf dist_bottom
        self.create_subscription(Odometry, "/sim/ground_truth/odom", self.on_truth, 50)
        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            self.create_subscription(VehicleLocalPosition, name, self.on_lpos, qos)

    def on_truth(self, m):
        p = m.pose.pose.position
        self.truth = (p.y, p.x, p.z)

    def on_lpos(self, m):
        if self.truth is None or not m.xy_valid:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        self.rows.append((t, self.truth[0], self.truth[1], m.x, m.y, self.truth[2], m.dist_bottom))


def fit2d(A, B):
    """yaw + offset minimising |R A + t - B| (A, B: N x 2)."""
    ma, mb = A.mean(0), B.mean(0)
    H = (A - ma).T @ (B - mb)
    yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return R, mb - R @ ma, yaw


def summary(rows, csv=None):
    a = np.array(rows)
    if len(a) < 20:
        return "EKF eval: too few samples (%d)" % len(a)
    # only while flying (truth z above the start by > 0.3 m)
    z0 = a[:20, 5].mean()
    fly = a[:, 5] > z0 + 0.3
    if fly.sum() < 20:
        return "EKF eval: never flew"
    T, E = a[:, 1:3] - a[0, 1:3], a[:, 3:5] - a[0, 3:5]
    raw = np.linalg.norm(E - T, axis=1)[fly]
    R, t, yaw = fit2d(E[fly], T[fly])
    fit = np.linalg.norm((E[fly] @ R.T + t) - T[fly], axis=1)
    path = np.linalg.norm(np.diff(a[fly][:, 1:3], axis=0), axis=1).sum()
    i0, i1 = np.argmax(fly), len(fly) - 1 - np.argmax(fly[::-1])
    ret = np.linalg.norm(a[i1, 1:3] - a[i0, 1:3])
    if csv:
        np.savetxt(csv, a, delimiter=",", fmt="%.4f", header="t,truth_n,truth_e,ekf_n,ekf_e,truth_z,ekf_dist_bottom",
                   comments="")
    return ("EKF eval: %d samples, %.1f m flown | error fit RMSE %.3f max %.3f final %.3f m (EKF yaw off %.1f deg) | "
            "raw RMSE %.3f max %.3f final %.3f m | true take-off -> landing point %.3f m" % (
                fly.sum(), path, math.sqrt((fit ** 2).mean()), fit.max(), fit[-1], math.degrees(yaw),
                math.sqrt((raw ** 2).mean()), raw.max(), raw[-1], ret))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    a = ap.parse_args()
    rclpy.init()
    node = Eval()
    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(v=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    while rclpy.ok() and not stop["v"]:
        rclpy.spin_once(node, timeout_sec=0.2)
    print(summary(node.rows, a.csv), flush=True)
    node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
