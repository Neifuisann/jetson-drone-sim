#!/usr/bin/env python3
"""Measure the D430's mount pitch/roll relative to the FC from the floor: fit a plane to the floor in
the depth image (RANSAC), compare its normal with gravity from the FC's attitude. Runs in drone-ros:vio
next to vio_bench.sh (Python 3.6, rclpy, numpy):

  docker exec drone-ros-vio python3 /scripts/cam_tilt_check.py [--frames 15] [--fx 385 --cx 320 --cy 240]

Needs the floor in the lower part of the image (rows below --row0, default 0.55 of the height), nothing
else close there, and the drone still. Prints the camera's pitch down and roll against the floor, the
FC's own pitch/roll (vehicle_attitude), and so the camera-to-FC mount angles for rs_ir_pub.py's
--imu-rot (2026-12-02: the payload design says 12 deg down). Intrinsics default to the D430 factory
640x480 values (fx ~385); depth must be aligned to the left IR (it is: the D430 depth is in the left
IR frame).
"""
import argparse
import math
import time

import numpy as np
import rclpy
from px4_msgs.msg import VehicleAttitude
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image


def plane_ransac(P, iters=300, tol=0.015, rng=np.random.RandomState(1)):
    best, best_n = None, 0
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n.dot(s[0])
        inl = np.abs(P.dot(n) + d) < tol
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    Q = P[best]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    n = vt[2]
    return n, c, best_n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--fx", type=float, default=385.0)
    ap.add_argument("--cx", type=float, default=320.0)
    ap.add_argument("--cy", type=float, default=240.0)
    ap.add_argument("--row0", type=float, default=0.55)
    ap.add_argument("--rmax", type=float, default=3.0, help="m, ignore depth beyond")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("cam_tilt_check")
    depths, atts = [], []

    def on_depth(m):
        if len(depths) < a.frames:
            depths.append(np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).copy())

    def on_att(m):
        atts.append(np.array(m.q, float))

    node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, qos_profile_sensor_data)
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
    node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos)
    t0 = time.time()
    while (len(depths) < a.frames or len(atts) < 20) and time.time() - t0 < 20:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not depths:
        raise SystemExit("no depth frames on /camera/depth/image_rect_raw")
    D = np.median(np.stack(depths).astype(float), 0) * 1e-3  # m, median over frames
    h, w = D.shape
    fx = a.fx * w / 640.0
    cx, cy = a.cx * w / 640.0, a.cy * h / 480.0
    v, u = np.mgrid[int(h * a.row0):h, 0:w]
    z = D[int(h * a.row0):, :]
    ok = (z > 0.15) & (z < a.rmax)
    z, u, v = z[ok], u[ok], v[ok]
    P = np.stack([(u - cx) * z / fx, (v - cy) * z / fx, z], 1)  # camera optical: x right, y down, z fwd
    if len(P) < 500:
        raise SystemExit("only %d floor points" % len(P))
    n, c, ninl = plane_ransac(P[::max(1, len(P) // 20000)])
    if n[1] > 0:   # normal pointing up = -y in the optical frame
        n = -n
    # floor normal (up) in camera coords; level camera facing forward: n = (0, -1, 0)
    pitch_down = math.degrees(math.atan2(n[2], -n[1]))   # optical axis below horizontal
    roll = math.degrees(math.atan2(-n[0], -n[1]))         # right side down positive
    height = abs(n.dot(c))
    print("floor: %d of %d points within 1.5 cm, camera %.3f m above it" % (ninl, len(P[::max(1, len(P) // 20000)]), height))
    print("camera vs floor: pitch down %.1f deg, roll %+.1f deg" % (pitch_down, roll))
    if atts:
        q = np.median(np.stack(atts), 0)
        w_, x, y, zq = q
        fc_roll = math.degrees(math.atan2(2 * (w_ * x + y * zq), 1 - 2 * (x * x + y * y)))
        fc_pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w_ * y - zq * x)))))
        print("FC attitude (%d samples): pitch %+.1f deg (nose up +), roll %+.1f deg" % (len(atts), fc_pitch, fc_roll))
        print("=> camera mount vs FC: pitch down %.1f deg, roll %+.1f deg" % (pitch_down + fc_pitch, roll - fc_roll))
    else:
        print("no /fmu/out/vehicle_attitude: FC attitude unknown (camera vs floor only)")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
