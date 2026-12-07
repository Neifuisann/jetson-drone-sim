#!/usr/bin/env python3
"""SITL fault injector for testing pos_supervisor.py vs old vio_px4.py vs EV-off.

Subscribes to /ov_msckf/poseimu, /ov_msckf/points_{msckf,slam}, /scan, and /sim/ground_truth/odom,
and republishes them on /fault/poseimu, /fault/points_{msckf,slam}, and /fault/scan with
deterministic, seeded faults timed from take-off (truth z > z0 + 0.5 m).

Usage:
  source scripts/env.sh
  python3 scripts/ev_fault_inject.py --seed 1 --drift "0.03 2.0 0.06" \
      --vio-jumps "22:0.8:0,58:1.2:90,71:1.5:180" \
      --vio-drop "85-92" --lidar-drop "10-18,88-94" --corridor "65-77"

Why each default is what it is:
  timed from take-off  flight-profile phases (push, 360 yaw, corridor, restart) also start at
                       take-off, so faults land on the exact intended flight phase regardless of
                       how long Gazebo / OpenVINS took to initialise.
  --vio-jumps T:D[:A]  permanent horizontal step of D m at azimuth A deg injected at T s after
                       take-off (models loop-closure or re-init jumps of 0.5-1.5 m).
  --vio-yaw-jumps T:DEG  permanent yaw step of DEG deg around world Z at T s after take-off.
  --vio-yaw-ramps A-B:R  yaw drift ramp at R deg/s over [A, B] s after take-off.
  --drop-points        also drop /fault/points_{msckf,slam} whenever --vio-drop is active.
  --points-drop A-B    drop /fault/points_{msckf,slam} during [A, B] s after take-off.
  --corridor A-B       replaces /scan beams with two parallel walls (body-fixed +-2 m, or
                       --corridor-mode world-room for world-fixed y=+-6.9 m matching map1_slam).
  --corridor-narrow A-B[:W[:YAW]]
                       world-fixed parallel walls at +-W m (default 2.0) rotated by YAW deg.
  --drift "S Y RW"     same real-like VIO drift model as scripts/vio_drift.py (3 % scale,
                       2 deg/min yaw, 0.06 m/sqrt(s) random walk).
"""
import argparse
import math
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2


def parse_windows(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split("-", 1)
        out.append((float(a), float(b)))
    return out


def parse_jumps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        t_j = float(toks[0])
        mag = float(toks[1])
        ang = math.radians(float(toks[2])) if len(toks) > 2 else 0.0
        out.append((t_j, mag * math.cos(ang), mag * math.sin(ang), mag))
    return sorted(out, key=lambda x: x[0])


def parse_yaw_jumps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        out.append((float(toks[0]), math.radians(float(toks[1])), float(toks[1])))
    return sorted(out, key=lambda x: x[0])


def parse_yaw_ramps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, rate = part.split(":", 1)
        a, b = win.split("-", 1)
        out.append((float(a), float(b), math.radians(float(rate))))
    return out


def parse_narrow_corridors(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        a, b = toks[0].split("-", 1)
        w = float(toks[1]) if len(toks) > 1 and toks[1] else 2.0
        yaw = math.radians(float(toks[2])) if len(toks) > 2 and toks[2] else 0.0
        out.append((float(a), float(b), w, yaw))
    return out


def in_any(t, windows):
    for a, b in windows:
        if a <= t <= b:
            return True
    return False


def _make_scan(m, r):
    out = LaserScan()
    out.header = m.header
    out.angle_min = m.angle_min
    out.angle_max = m.angle_max
    out.angle_increment = m.angle_increment
    out.time_increment = m.time_increment
    out.scan_time = m.scan_time
    out.range_min = m.range_min
    out.range_max = m.range_max
    out.ranges = [float(v) for v in r]
    out.intensities = []
    return out


def corridor_scan(m, half_width=2.0, world_pose=None, wall_yaw=0.0, mount=(0.0, 0.0, 0.23)):
    """Replace scan ranges with two parallel walls at +-half_width (body-fixed or 3D world-fixed)."""
    n = len(m.ranges)
    ang = m.angle_min + m.angle_increment * np.arange(n)
    if world_pose is None:
        s = np.abs(np.sin(ang))
        r = np.where(s > 0.25, half_width / np.maximum(s, 1e-6), np.inf)
        r = np.where((r >= m.range_min) & (r <= min(m.range_max, 7.5)), r, np.inf)
        return _make_scan(m, r)
    if len(world_pose) == 3:
        px, py, yaw = world_pose
        y_perp = -math.sin(wall_yaw) * px + math.cos(wall_yaw) * py
        d_perp = np.sin(yaw + ang - wall_yaw)
    else:
        px, py, qx, qy, qz, qw = world_pose
        R_wb = np.array([
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ])
        m_off = R_wb @ np.asarray(mount, float)
        sx, sy = px + float(m_off[0]), py + float(m_off[1])
        rays_b = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
        rays_w = rays_b @ R_wb.T
        cw, sw = math.cos(wall_yaw), math.sin(wall_yaw)
        y_perp = -sw * sx + cw * sy
        d_perp = -sw * rays_w[:, 0] + cw * rays_w[:, 1]
    r = np.full(n, np.inf, float)
    pos = d_perp > 1e-4
    neg = d_perp < -1e-4
    if y_perp < half_width:
        r[pos] = (half_width - y_perp) / d_perp[pos]
    if y_perp > -half_width:
        r[neg] = (-half_width - y_perp) / d_perp[neg]
    rmax = min(float(m.range_max), 12.0) if m.range_max > 0.0 else 12.0
    r = np.where((r >= m.range_min) & (r <= rmax), r, np.inf)
    return _make_scan(m, r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--drift", default="", help='"scale yaw_deg_min rw_m_sqrts", e.g. "0.03 2.0 0.06"')
    ap.add_argument("--vio-jumps", default="", help='comma list "T:dist[:ang_deg]" after take-off')
    ap.add_argument("--vio-yaw-jumps", default="", help='comma list "T:deg" after take-off')
    ap.add_argument("--vio-yaw-ramps", default="", help='comma list "A-B:deg_s" after take-off')
    ap.add_argument("--vio-drop", default="", help='comma list "A-B" s after take-off: drop VIO poses')
    ap.add_argument("--drop-points", action="store_true", help="also drop points_{msckf,slam} during --vio-drop")
    ap.add_argument("--points-drop", default="", help='comma list "A-B" s after take-off: drop pointclouds')
    ap.add_argument("--lidar-drop", default="", help='comma list "A-B" s after take-off: drop /scan')
    ap.add_argument("--corridor", default="", help='comma list "A-B" s after take-off: parallel-wall scan')
    ap.add_argument("--corridor-mode", choices=("body", "world-room"), default="body")
    ap.add_argument("--corridor-width", type=float, default=None, help="half-width m (default 2.0 body, 6.9 world-room)")
    ap.add_argument("--corridor-yaw", type=float, default=0.0, help="deg, world-room corridor wall yaw")
    ap.add_argument("--corridor-narrow", default="", help='comma list "A-B[:W[:YAW]]" world-fixed narrow walls')
    a = ap.parse_args()

    drift_s = drift_y = drift_rw = 0.0
    if a.drift:
        toks = a.drift.split()
        drift_s, drift_y, drift_rw = float(toks[0]), float(toks[1]), float(toks[2])
    jumps = parse_jumps(a.vio_jumps)
    yaw_jumps = parse_yaw_jumps(a.vio_yaw_jumps)
    yaw_ramps = parse_yaw_ramps(a.vio_yaw_ramps)
    vio_drops = parse_windows(a.vio_drop)
    points_drops = parse_windows(a.points_drop)
    lidar_drops = parse_windows(a.lidar_drop)
    corridors = parse_windows(a.corridor)
    narrow_corridors = parse_narrow_corridors(a.corridor_narrow)
    corr_width = a.corridor_width if a.corridor_width is not None else (6.9 if a.corridor_mode == "world-room" else 2.0)
    corr_yaw = math.radians(a.corridor_yaw)

    rclpy.init()
    node = rclpy.create_node("ev_fault_inject", parameter_overrides=[Parameter("use_sim_time", value=True)])
    pub_pose = node.create_publisher(PoseWithCovarianceStamped, "/fault/poseimu", 20)
    pub_msckf = node.create_publisher(PointCloud2, "/fault/points_msckf", 10)
    pub_slam = node.create_publisher(PointCloud2, "/fault/points_slam", 10)
    pub_scan = node.create_publisher(LaserScan, "/fault/scan", qos_profile_sensor_data)

    rng = np.random.default_rng(a.seed * 7919 + 13)
    st = {
        "z0": None,
        "t_air": None,
        "t0_drift": None,
        "prev_vio": None,
        "out_xy": None,
        "jump_idx": 0,
        "jump_off": [0.0, 0.0],
        "yjump_idx": 0,
        "yjump_off": 0.0,
        "truth_pose": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        "logged": set(),
    }

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def rel_t():
        if st["t_air"] is None:
            return -1.0
        return now_s() - st["t_air"]

    def on_truth(m):
        p = m.pose.pose.position
        o = m.pose.pose.orientation
        z = float(p.z)
        st["truth_pose"] = (float(p.x), float(p.y), float(o.x), float(o.y), float(o.z), float(o.w))
        if st["z0"] is None:
            st["z0"] = z
        elif st["t_air"] is None and z > st["z0"] + 0.5:
            st["t_air"] = now_s()
            print("ev_fault_inject: airborne at t=%.2f s" % st["t_air"], flush=True)

    def points_blocked(rt):
        if rt < 0.0:
            return False
        return in_any(rt, points_drops) or (a.drop_points and in_any(rt, vio_drops))

    def on_msckf(m):
        rt = rel_t()
        if points_blocked(rt):
            if "pdrop" not in st["logged"]:
                st["logged"].add("pdrop")
                print("ev_fault_inject: points drop active at rel=%.1f s" % rt, flush=True)
            return
        pub_msckf.publish(m)

    def on_slam(m):
        rt = rel_t()
        if points_blocked(rt):
            return
        pub_slam.publish(m)

    def on_pose(m):
        rt = rel_t()
        if rt >= 0.0 and in_any(rt, vio_drops):
            if "vdrop" not in st["logged"]:
                st["logged"].add("vdrop")
                print("ev_fault_inject: VIO drop active at rel=%.1f s" % rt, flush=True)
            return
        while st["jump_idx"] < len(jumps) and rt >= jumps[st["jump_idx"]][0]:
            tj, jx, jy, mag = jumps[st["jump_idx"]]
            st["jump_off"][0] += jx
            st["jump_off"][1] += jy
            st["jump_idx"] += 1
            print("ev_fault_inject: VIO jump %.2f m at rel=%.1f s" % (mag, rt), flush=True)
        while st["yjump_idx"] < len(yaw_jumps) and rt >= yaw_jumps[st["yjump_idx"]][0]:
            _tj, dyaw, deg = yaw_jumps[st["yjump_idx"]]
            st["yjump_off"] += dyaw
            st["yjump_idx"] += 1
            print("ev_fault_inject: VIO yaw jump %+.1f deg at rel=%.1f s" % (deg, rt), flush=True)

        p, o = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        ox, oy = float(p.x), float(p.y)
        qx, qy, qz, qw = float(o.x), float(o.y), float(o.z), float(o.w)

        th_ramp = 0.0
        if rt >= 0.0 and yaw_ramps:
            for a_w, b_w, rate in yaw_ramps:
                if rt >= a_w:
                    th_ramp += rate * max(0.0, min(rt, b_w) - a_w)
                    if "yramp_%.1f" % a_w not in st["logged"]:
                        st["logged"].add("yramp_%.1f" % a_w)
                        print("ev_fault_inject: VIO yaw ramp %.2f deg/s at rel=%.1f s" % (math.degrees(rate), rt), flush=True)

        has_xy_drift = (drift_s != 0.0 or drift_y != 0.0 or drift_rw != 0.0)
        has_yaw_fault = (st["yjump_off"] != 0.0 or th_ramp != 0.0)
        if has_xy_drift or has_yaw_fault or st["out_xy"] is not None:
            if st["t0_drift"] is None or (st["prev_vio"] is not None and (t <= st["prev_vio"][0] or t - st["prev_vio"][0] > 1.0)):
                st["t0_drift"] = t
                st["prev_vio"] = (t, ox, oy)
                st["out_xy"] = (ox, oy)
            th = (math.radians(drift_y) / 60.0 * (t - st["t0_drift"]) if drift_y != 0.0 else 0.0) + th_ramp + st["yjump_off"]
            dt = t - st["prev_vio"][0]
            dx = (ox - st["prev_vio"][1]) * (1.0 + drift_s)
            dy = (oy - st["prev_vio"][2]) * (1.0 + drift_s)
            c, s = math.cos(th), math.sin(th)
            nx, ny = rng.normal(0.0, drift_rw * math.sqrt(max(dt, 0.0)), 2) if (dt > 0.0 and drift_rw != 0.0) else (0.0, 0.0)
            ox = st["out_xy"][0] + c * dx - s * dy + nx
            oy = st["out_xy"][1] + s * dx + c * dy + ny
            st["prev_vio"] = (t, float(p.x), float(p.y))
            st["out_xy"] = (ox, oy)
            hs, hc = math.sin(th * 0.5), math.cos(th * 0.5)
            qx, qy, qz, qw = (hc * qx - hs * qy, hc * qy + hs * qx, hc * qz + hs * qw, hc * qw - hs * qz)

        out = PoseWithCovarianceStamped()
        out.header = m.header
        out.pose.covariance = m.pose.covariance
        out.pose.pose.position.x = ox + st["jump_off"][0]
        out.pose.pose.position.y = oy + st["jump_off"][1]
        out.pose.pose.position.z = float(p.z)
        out.pose.pose.orientation.x = qx
        out.pose.pose.orientation.y = qy
        out.pose.pose.orientation.z = qz
        out.pose.pose.orientation.w = qw
        pub_pose.publish(out)

    def on_scan(m):
        rt = rel_t()
        if rt >= 0.0 and in_any(rt, lidar_drops):
            return
        if rt >= 0.0:
            for a_w, b_w, w_m, w_yaw in narrow_corridors:
                if a_w <= rt <= b_w:
                    key = "ncorr_%.1f" % a_w
                    if key not in st["logged"]:
                        st["logged"].add(key)
                        print("ev_fault_inject: narrow world corridor (w=%.1fm, yaw=%.0fdeg) at rel=%.1f s" % (
                            w_m, math.degrees(w_yaw), rt), flush=True)
                    pub_scan.publish(corridor_scan(m, half_width=w_m, world_pose=st["truth_pose"], wall_yaw=w_yaw))
                    return
            if in_any(rt, corridors):
                if "corr" not in st["logged"]:
                    st["logged"].add("corr")
                    print("ev_fault_inject: %s corridor (w=%.1fm) at rel=%.1f s" % (
                        a.corridor_mode, corr_width, rt), flush=True)
                wp = st["truth_pose"] if a.corridor_mode == "world-room" else None
                pub_scan.publish(corridor_scan(m, half_width=corr_width, world_pose=wp, wall_yaw=corr_yaw))
                return
        pub_scan.publish(m)

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_truth, 20)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 50)
    node.create_subscription(PointCloud2, "/ov_msckf/points_msckf", on_msckf, 10)
    node.create_subscription(PointCloud2, "/ov_msckf/points_slam", on_slam, 10)
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
