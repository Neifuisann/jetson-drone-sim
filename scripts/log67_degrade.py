#!/usr/bin/env python3
"""Inject real log67_flight.ulg (2026-12-02) sensor faults into PX4 SITL ROS 2 topics.

Why each parameter matches log67_flight.ulg:
  Depth (/camera/depth/image_clean -> /camera/depth/image_rect_raw):
    - Real D430 passive stereo (projector off) emitted 168 single-frame 20-34 cm noise patches in
      +10..+40 deg right azimuth (~1 Hz at obstacle_px4's 7.5 Hz rate, 0 on the left).
    - Inject p=0.18 (at 15 Hz -> ~1.35 Hz seen at 7.5 Hz) of an 8x8 px patch (~16 decimated
      pixels at step=2) at U(0.21, 0.34) m in azimuth +10..+40 deg, plus p=0.06 of a 6x6 px
      patch (~9 decimated pixels) at U(0.40, 0.65) m to test depth_min_pts=12 / persist=2.
    - Note: small probability (~0.02) of back-to-back <0.35 m patches also tests --depth-rmin 0.35.
  VIO pose (/ov_msckf/poseimu -> /log67/poseimu):
    - Add ~110 ms Nano processing lag (0.095..0.135 s in /clock while keeping header.stamp).
    - Add 4 mm normal XY jitter; during/0.8 s after turns (|yaw_rate| > 18 deg/s), add 8 mm XY
      jitter plus ~2.5 cm correlated relock steps matching log67's 0.4-1.5 m/s deriv3 spikes.
  VIO features (/ov_msckf/points_{msckf,slam} -> /log67/points_{msckf,slam}):
    - Below 18 deg/s yaw rate: 100% pass-through (q ~ 80-100).
    - Above 18 deg/s yaw rate: seeded 2-state Markov flicker (LOW 2..6 features, q<50 for ~75% of
      turn time; HIGH 9..13 features for ~0.2 s flicker bursts) matching log67's 70-78% q<50 and
      repeated quality re-entries during turns.

Usage:
  source scripts/env.sh
  python3 scripts/log67_degrade.py [--seed 1] [--lag-ms 110]
"""
import argparse
import collections
import math
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2


def yaw_from_q(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def slice_cloud(m, k):
    out = PointCloud2()
    out.header = m.header
    out.height = 1
    n_raw = int(m.width) * int(m.height)
    k = max(0, min(int(k), n_raw))
    out.width = k
    out.fields = m.fields
    out.is_bigendian = m.is_bigendian
    out.point_step = m.point_step
    out.row_step = k * m.point_step
    out.is_dense = m.is_dense
    if k > 0 and m.point_step > 0:
        out.data = bytes(m.data[:k * m.point_step])
    else:
        out.data = b""
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pace-ev", action="store_true",
                    help="pass poses at roughly 15 Hz after noise injection, keep full-rate tracking and features")
    ap.add_argument("--lag-ms", type=float, default=110.0)
    ap.add_argument("--speckle-p", type=float, default=0.18, help="per-frame prob of right-cone 21-34 cm patch")
    ap.add_argument("--mid-speckle-p", type=float, default=0.06, help="per-frame prob of right-cone 40-65 cm small patch")
    ap.add_argument("--yaw-thresh", type=float, default=18.0, help="deg/s turn threshold for feature drops")
    ap.add_argument("--outage", default="", help="A-B s after first pose: 0 features + 1.2 m drift + recovery jump")
    a = ap.parse_args()
    out_a = out_b = None
    if a.outage:
        parts = a.outage.split("-", 1)
        out_a, out_b = float(parts[0]), float(parts[1])

    rclpy.init()
    node = rclpy.create_node("log67_degrade", parameter_overrides=[Parameter("use_sim_time", value=True)])

    pub_depth = node.create_publisher(Image, "/camera/depth/image_rect_raw", 5)
    pub_pose = node.create_publisher(PoseWithCovarianceStamped, "/log67/poseimu", 20)
    pub_msckf = node.create_publisher(PointCloud2, "/log67/points_msckf", 10)
    pub_slam = node.create_publisher(PointCloud2, "/log67/points_slam", 10)

    rng_d = np.random.default_rng(a.seed * 1009 + 1)
    rng_v = np.random.default_rng(a.seed * 1009 + 2)
    rng_f = np.random.default_rng(a.seed * 1009 + 3)

    st = {
        "prev_yaw": None,
        "prev_t": None,
        "t0_pose": None,
        "yaw_rate": 0.0,
        "turn_until": -1e9,
        "relock_step": [0.0, 0.0],
        "step_left": 0,
        "last_forwarded": None,
        "pose_q": collections.deque(),
        "feat_state": "LOW",
        "feat_t": -1e9,
        "k_target": 100,
        "n_depth": 0,
        "n_speckle": 0,
        "n_pose": 0,
        "n_reent_sim": 0,
    }

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_depth(m):
        st["n_depth"] += 1
        if m.encoding != "32FC1" or m.width == 0 or m.height == 0:
            pub_depth.publish(m)
            return
        w, h = int(m.width), int(m.height)
        fx = (w / 2.0) / math.tan(math.radians(43.5))
        cx, cy = w / 2.0, h / 2.0
        inject_near = rng_d.random() < a.speckle_p
        inject_mid = (not inject_near) and (rng_d.random() < a.mid_speckle_p)
        if not (inject_near or inject_mid):
            pub_depth.publish(m)
            return
        st["n_speckle"] += 1
        arr = np.frombuffer(m.data, dtype="<f4").reshape(h, w).copy()
        az_deg = float(rng_d.uniform(12.0, 38.0))
        u_c = int(round(cx + fx * math.tan(math.radians(az_deg))))
        v_c = int(round(cy + rng_d.uniform(-0.12 * h, 0.12 * h)))
        half = 4 if inject_near else 3
        val = float(rng_d.uniform(0.21, 0.34) if inject_near else rng_d.uniform(0.40, 0.65))
        u0, u1 = max(0, u_c - half), min(w, u_c + half)
        v0, v1 = max(0, v_c - half), min(h, v_c + half)
        arr[v0:v1, u0:u1] = val
        out = Image()
        out.header = m.header
        out.height = h
        out.width = w
        out.encoding = m.encoding
        out.is_bigendian = m.is_bigendian
        out.step = m.step
        out.data = arr.tobytes()
        pub_depth.publish(out)

    def in_outage(now):
        if out_a is None or st["t0_pose"] is None:
            return False, 0.0
        rel = now - st["t0_pose"]
        if out_a <= rel <= out_b + 0.35:
            return True, rel
        return False, rel

    def on_pose(m):
        st["n_pose"] += 1
        now = now_s()
        if st["t0_pose"] is None:
            st["t0_pose"] = now
        t_msg = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        o = m.pose.pose.orientation
        yaw = yaw_from_q(o.x, o.y, o.z, o.w)
        if st["prev_yaw"] is not None and t_msg > st["prev_t"]:
            dt = t_msg - st["prev_t"]
            if dt < 0.5:
                inst = abs(math.degrees(wrap_pi(yaw - st["prev_yaw"])) / max(dt, 1e-3))
                st["yaw_rate"] = 0.5 * st["yaw_rate"] + 0.5 * inst
                if st["yaw_rate"] >= a.yaw_thresh:
                    st["turn_until"] = max(st["turn_until"], now + 0.8)
        st["prev_yaw"], st["prev_t"] = yaw, t_msg

        turning = now < st["turn_until"]
        sig = 0.008 if turning else 0.0035
        nx, ny = float(rng_v.normal(0.0, sig)), float(rng_v.normal(0.0, sig))
        if turning and st["step_left"] == 0 and rng_v.random() < 0.16:
            ang = rng_v.uniform(0.0, 2.0 * math.pi)
            mag = rng_v.uniform(0.020, 0.036)
            st["relock_step"] = [mag * math.cos(ang), mag * math.sin(ang)]
            st["step_left"] = int(rng_v.integers(2, 5))
        if st["step_left"] > 0:
            nx += st["relock_step"][0]
            ny += st["relock_step"][1]
            st["step_left"] -= 1

        out_on, rel = in_outage(now)
        if out_on:
            if rel <= out_b:
                # 0.12 m/s blackout drift (1.2 m at end of 10 s blackout)
                nx += 0.10 * (rel - out_a)
                ny += 0.067 * (rel - out_a)
            else:
                # Jump back toward origin with a 0.35 m transient blind-spot relock error
                frac = max(0.0, 1.0 - (rel - out_b) / 0.35)
                nx += 0.35 * frac
                ny -= 0.20 * frac

        out = PoseWithCovarianceStamped()
        out.header = m.header
        out.pose.covariance = list(m.pose.covariance)
        out.pose.pose.orientation = m.pose.pose.orientation
        out.pose.pose.position.x = m.pose.pose.position.x + nx
        out.pose.pose.position.y = m.pose.pose.position.y + ny
        out.pose.pose.position.z = m.pose.pose.position.z

        lag_s = max(0.02, float(rng_v.normal(a.lag_ms * 1e-3, 0.012)))
        # The 3-point bridge derivative amplifies uncorrelated position noise
        # at high rates. Compare the same noisy poses at approximately 15 Hz.
        # Use sensor time, keep the first pose after a clock reset or gap.
        last = st["last_forwarded"]
        if a.pace_ev and last is not None and 0 < t_msg - last < 0.055:
            return
        st["last_forwarded"] = t_msg
        st["pose_q"].append((now + lag_s, out))

    def step_features(now):
        if now - st["feat_t"] < 0.055:
            return
        st["feat_t"] = now
        out_on, _ = in_outage(now)
        if out_on:
            st["feat_state"] = "LOW"
            st["k_target"] = 0
            return
        if st["yaw_rate"] < a.yaw_thresh:
            st["feat_state"] = "HIGH"
            st["k_target"] = 999
            return
        # Fast turns: repeated LOW (2..6 -> q<50) with brief HIGH (9..13 -> q=50..83) flickers
        p_lh = 0.18 if st["yaw_rate"] < 65.0 else 0.15
        p_hl = 0.42
        prev = st["feat_state"]
        if prev == "LOW":
            if rng_f.random() < p_lh:
                st["feat_state"] = "HIGH"
                st["n_reent_sim"] += 1
        else:
            if rng_f.random() < p_hl:
                st["feat_state"] = "LOW"
        if st["feat_state"] == "LOW":
            st["k_target"] = int(rng_f.integers(2, 7))
        else:
            st["k_target"] = int(rng_f.integers(9, 14))

    def on_msckf(m):
        now = now_s()
        step_features(now)
        out_on, _ = in_outage(now)
        if not out_on and st["yaw_rate"] < a.yaw_thresh:
            pub_msckf.publish(m)
            return
        pub_msckf.publish(slice_cloud(m, st["k_target"]))

    def on_slam(m):
        now = now_s()
        step_features(now)
        out_on, _ = in_outage(now)
        if out_on:
            pub_slam.publish(slice_cloud(m, 0))
            return
        if st["yaw_rate"] < a.yaw_thresh:
            pub_slam.publish(m)
            return
        # Long-track SLAM features drop first during fast turns; keep 0 in LOW, 0-2 in HIGH
        k_slam = 0 if st["feat_state"] == "LOW" else int(rng_f.integers(0, 3))
        pub_slam.publish(slice_cloud(m, k_slam))

    def flush_poses():
        now = now_s()
        while st["pose_q"] and st["pose_q"][0][0] <= now:
            _, msg = st["pose_q"].popleft()
            pub_pose.publish(msg)

    node.create_subscription(Image, "/camera/depth/image_clean", on_depth, qos_profile_sensor_data)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 20)
    node.create_subscription(PointCloud2, "/ov_msckf/points_msckf", on_msckf, 10)
    node.create_subscription(PointCloud2, "/ov_msckf/points_slam", on_slam, 10)
    node.create_timer(0.005, flush_poses)

    def report():
        print("log67_degrade: depth %d (speckles %d), poses %d, yaw_rate %.0f deg/s, turn_flickers %d" % (
            st["n_depth"], st["n_speckle"], st["n_pose"], st["yaw_rate"], st["n_reent_sim"]), flush=True)

    from rclpy.clock import Clock, ClockType
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
