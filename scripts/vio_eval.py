#!/usr/bin/env python3
"""Score OpenVINS against the simulator's ground truth.

Run alongside scripts/sim.sh x500_full, scripts/bridge.sh and scripts/vio.sh, then fly
(e.g. scripts/offboard_pattern_test.py). Records until --duration runs out or Ctrl-C, then:

  - aligns the VIO track to the true camera-IMU track with yaw + translation only
    (VIO knows gravity, so roll/pitch/scale are observable and must not be fitted away)
  - prints position error (RMSE, max, final), path length, drift as % of path length,
    and how many VIO updates arrived per second
  - writes both tracks to logs/vio_eval.csv

Ground truth is the model pose from /sim/ground_truth/odom plus the camera-IMU offset on the frame.
"""
import argparse
import csv
import math
import os
import signal
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

# Where the VIO's IMU sits relative to the model origin. Default: camera_link (the bracket IMU),
# from sim/models/x500_full/model.sdf. The flight controller's IMU is at the origin (--imu-at 0 0 0).
BRACKET_IMU = (0.14, 0.0, 0.10)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def quat_rot(q, v):
    """Rotate v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


class Recorder(Node):
    def __init__(self, imu_in_body):
        super().__init__("vio_eval")
        self.imu_in_body = np.array(imu_in_body)
        self.truth = []  # (t, x, y, z)
        self.vio = []
        self.create_subscription(Odometry, "/sim/ground_truth/odom", self.on_truth, 50)
        self.create_subscription(Odometry, "/ov_msckf/odomimu", self.on_vio, qos_profile_sensor_data)

    def on_truth(self, msg):
        p = msg.pose.pose.position
        r = msg.pose.pose.orientation
        pos = np.array([p.x, p.y, p.z]) + quat_rot((r.x, r.y, r.z, r.w), self.imu_in_body)
        self.truth.append((stamp_s(msg.header.stamp), *pos))

    def on_vio(self, msg):
        p = msg.pose.pose.position
        self.vio.append((stamp_s(msg.header.stamp), p.x, p.y, p.z))


def align_yaw_translation(est, ref):
    """Best yaw + translation taking est onto ref (both Nx3)."""
    me, mr = est.mean(0), ref.mean(0)
    e, r = est - me, ref - mr
    s = np.sum(e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0])
    c = np.sum(e[:, 0] * r[:, 0] + e[:, 1] * r[:, 1])
    yaw = math.atan2(s, c)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    t = mr - R @ me
    return (R @ est.T).T + t, yaw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=0, help="seconds of wall time to record (0 = until Ctrl-C)")
    ap.add_argument("--imu-at", type=float, nargs=3, default=BRACKET_IMU, metavar=("X", "Y", "Z"),
                    help="VIO IMU position in the model frame (default: camera bracket)")
    ap.add_argument("--csv", default=os.path.join(os.environ.get("DRONE_ROOT", "."), "logs", "vio_eval.csv"))
    args = ap.parse_args()

    # Handle SIGINT ourselves: with rclpy's handler, a Ctrl-C between two spin_once calls shuts
    # the context down and the next spin raises RCLError instead of returning.
    # Install the handlers explicitly: a script started with `&` from bash inherits SIGINT as
    # ignored, and Python only adds its own handler when SIGINT is not ignored.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    node = Recorder(args.imu_at)
    start = node.get_clock().now()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if args.duration and (node.get_clock().now() - start).nanoseconds * 1e-9 > args.duration:
                break
    except KeyboardInterrupt:
        pass  # Ctrl-C / SIGINT: stop recording and score what we have

    truth = np.array(node.truth)
    vio = np.array(node.vio)
    node.destroy_node()
    rclpy.try_shutdown()

    if len(truth) < 10:
        print("FAIL: no ground truth on /sim/ground_truth/odom (is scripts/bridge.sh running?)")
        return 1
    if len(vio) < 10:
        print("FAIL: OpenVINS published %d poses (did it initialise? it needs a take-off jerk)" % len(vio))
        return 1

    # ground truth at each VIO time (linear interpolation; ground truth runs at 100 Hz)
    truth = truth[np.argsort(truth[:, 0])]
    keep = (vio[:, 0] >= truth[0, 0]) & (vio[:, 0] <= truth[-1, 0])
    vio = vio[keep]
    ref = np.column_stack([np.interp(vio[:, 0], truth[:, 0], truth[:, i]) for i in (1, 2, 3)])
    est, yaw = align_yaw_translation(vio[:, 1:], ref)

    err = np.linalg.norm(est - ref, axis=1)
    path = np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1))
    span = vio[-1, 0] - vio[0, 0]
    rate = (len(vio) - 1) / span if span > 0 else 0

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "true_x", "true_y", "true_z", "vio_x", "vio_y", "vio_z", "err"])
        for t, r, e, d in zip(vio[:, 0], ref, est, err):
            w.writerow([f"{t:.3f}", *(f"{v:.4f}" for v in r), *(f"{v:.4f}" for v in e), f"{d:.4f}"])

    print(f"VIO poses     {len(vio)} over {span:.1f} s sim time ({rate:.1f} Hz)")
    print(f"path length   {path:.2f} m")
    print(f"position err  RMSE {math.sqrt(np.mean(err ** 2)):.3f} m   max {err.max():.3f} m   final {err[-1]:.3f} m")
    print(f"drift         {100 * err[-1] / path:.2f} % of path" if path > 0.5 else "drift         (path too short to rate)")
    print(f"yaw offset    {math.degrees(yaw):.1f} deg (VIO frame vs world; expected, VIO picks its own heading)")
    print(f"tracks saved  {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
