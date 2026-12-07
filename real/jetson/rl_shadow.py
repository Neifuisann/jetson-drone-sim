#!/usr/bin/env python3
"""RL navigation policy in SHADOW MODE: runs beside live VIO and logs what it would command.

It sends NOTHING anywhere: no MAVLink socket is opened (not even a heartbeat), no ROS topic is
published. Roll and pitch come from OpenVINS's own orientation, not the FC. Sending begins only
after the shadow logs have been reviewed, and only tethered (docs/rl-policy.md).

  on the Jetson, while ./vio_bench.sh runs (container drone-ros-vio, depth on):
  docker exec drone-ros-vio python3 /scripts/rl_shadow.py --policy /scripts/rl_policy.npz --goal 3,0
  ./rl_shadow.py --bench --policy rl_policy.npz        forward-pass timing only (host Python 3.6)

Inputs: /ov_msckf/poseimu (15 Hz; velocity = 3-point derivative of the poses, as vio_mavlink.py),
/camera/depth/image_rect_raw (rs_ir_pub.py, 16UC1 mm, 640x480, factory fx 385), /scan (lidar,
optional: --lidar). One policy step per depth frame.
Goals: --goal x,y[,kind] (repeatable) in metres in the frame of the drone when the script starts
(x forward, y left); the last one is the final goal (stop on it). kind: plane:nx:ny:hw for a gate
(pass direction in that frame, half width m), or "point". Default: one final goal 3 m ahead.
--vmax: the speed cap the policy is given (default 1.0 m/s, the indoor FC limit).
Log: --log dir (default /data/rl_shadow): one CSV per run, every policy step with the pose, the
observation's goal and nearest depth, the action and the velocity it would command (heading frame
and VIO frame), and the time of the policy step and of the whole step.
Python 3.6, numpy (no torch).
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_policy_np as rp  # noqa: E402


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse_goals(specs):
    """'3,0' / '2,0,plane:1:0:1.0' / '1,1,point' in the start frame -> list of goal tuples."""
    out = []
    for k, s in enumerate(specs):
        f = s.split(",")
        x, y = float(f[0]), float(f[1])
        last = k == len(specs) - 1
        kind = f[2] if len(f) > 2 else ("final" if last else "point")
        if last:
            out.append((x, y, rp.FINAL, 0.0, 0.0, 0.0))
        elif kind.startswith("plane"):
            _, nx, ny, hw = kind.split(":")
            n = math.hypot(float(nx), float(ny))
            out.append((x, y, rp.PLANE, float(nx) / n, float(ny) / n, float(hw)))
        else:
            out.append((x, y, rp.POINT, 0.0, 0.0, 0.0))
    return out


def bench(a):
    pol = rp.Policy(a.policy)
    rng = np.random.RandomState(0)
    obs = rng.uniform(-1, 1, (a.n, rp.OBS_DIM)).astype(np.float32)
    for i in range(50):
        pol(obs[i])
    t = []
    for i in range(a.n):
        t0 = time.perf_counter()
        pol(obs[i])
        t.append((time.perf_counter() - t0) * 1e3)
    db = rp.DepthBins(385.0, 385.0, 320.0, 240.0, 640, 480, step=4)
    z = (rng.uniform(0.5, 8.0, (480, 640)) * (rng.uniform(0, 1, (480, 640)) > 0.2)).astype(np.float32)
    td = []
    for i in range(100):
        t0 = time.perf_counter()
        db.bins(z, 0.05, -0.1, 1.0)
        td.append((time.perf_counter() - t0) * 1e3)
    print("policy %s (%s): forward pass median %.3f ms, p99 %.3f ms over %d; depth binning (640x480, step 4) "
          "median %.2f ms, p99 %.2f ms; numpy %s, python %s" % (
              a.policy, pol.meta, np.median(t), np.percentile(t, 99), a.n, np.median(td), np.percentile(td, 99),
              np.__version__, sys.version.split()[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--goal", action="append", default=[])
    ap.add_argument("--vmax", type=float, default=1.0)
    ap.add_argument("--lidar", action="store_true", help="use /scan (ydlidar_s2.py) for the lidar sectors")
    ap.add_argument("--px4", action="store_true",
                    help="Kakute H7 PX4 shadow mode: read EKF pose/vel/att/HAGL from /fmu/out/* (still sends NOTHING)")
    ap.add_argument("--cam-pitch", type=float, default=None,
                    help="deg, D430 nose-down tilt on frame (default 8.6 with --px4, 0.0 on bench)")
    ap.add_argument("--rmin", type=float, default=None,
                    help="m, min depth/lidar range (default 0.35 with --px4 to clear arms/props, 0.20 on bench)")
    ap.add_argument("--fx", type=float, default=385.0, help="depth intrinsics (factory, 640x480)")
    ap.add_argument("--hagl", type=float, default=1.0, help="m above the floor, for the depth band (no FC link)")
    ap.add_argument("--log", default="/data/rl_shadow")
    ap.add_argument("--bench", action="store_true", help="time the forward pass and depth binning, then exit")
    ap.add_argument("-n", type=int, default=2000)
    a = ap.parse_args()
    if a.bench:
        return bench(a)
    cam_pitch_deg = (8.6 if a.px4 else 0.0) if a.cam_pitch is None else float(a.cam_pitch)
    rmin = (0.35 if a.px4 else 0.2) if a.rmin is None else float(a.rmin)
    lidar_rmin = 0.35 if a.px4 else 0.1
    goals_rel = parse_goals(a.goal or ["3,0"])
    pol = rp.Policy(a.policy)
    db = rp.DepthBins(a.fx, a.fx, 320.0, 240.0, 640, 480, step=4, rmin=rmin,
                      cam_pitch=-math.radians(cam_pitch_deg))

    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import Image, LaserScan
    from depth_obstacle import parse_image

    os.makedirs(a.log, exist_ok=True)
    path = os.path.join(a.log, "shadow_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
    log = open(path, "w")
    log.write("t,stamp,x,y,z,vx,vy,yaw_deg,roll_deg,pitch_deg,goal_i,goal_x,goal_y,goal_dist,depth_min,lidar_min,"
              "act_x,act_y,cmd_fwd,cmd_left,cmd_x,cmd_y,policy_ms,step_ms,pose_age_ms\n")
    print("rl_shadow: %s (%s), vmax %.1f m/s, cam_pitch %.1f deg, rmin %.2f m, %d goals, log %s. SHADOW: nothing is sent." % (
        a.policy, pol.meta, a.vmax, cam_pitch_deg, rmin, len(goals_rel), path), flush=True)
    st = {"poses": [], "px4_state": None, "px4_att": None, "hagl": a.hagl,
          "goals": None, "act": np.zeros(2), "scan": None, "n": 0, "ms": 0.0, "t_print": time.time()}

    def on_pose(m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        st["poses"].append((t, np.array([p.x, p.y, p.z]), quat_to_R(o.x, o.y, o.z, o.w), time.time()))
        st["poses"] = st["poses"][-3:]

    def on_scan(m):
        st["scan"] = (time.time(), m.angle_min + m.angle_increment * np.arange(len(m.ranges)), np.array(m.ranges))

    def on_depth(raw):
        t0 = time.perf_counter()
        if a.px4:
            ps = st["px4_state"]
            if ps is None:
                return
            t3, p3, v, roll, pitch, yaw, rx = ps
        else:
            P = st["poses"]
            if len(P) < 3:
                return
            (t1, p1, _, _), (t2, p2, _, _), (t3, p3, R, rx) = P
            if t3 - t1 <= 0:
                return
            # 3-point derivative at the newest pose (2nd order, as vio_mavlink.py)
            h1, h2 = t2 - t1, t3 - t2
            v = (p1 * h2 / (h1 * (h1 + h2)) - p2 * (h1 + h2) / (h1 * h2) + p3 * (h1 + 2 * h2) / (h2 * (h1 + h2)))
            yaw = math.atan2(R[1, 0], R[0, 0])
            pitch = math.asin(max(-1.0, min(1.0, R[2, 0])))   # nose up positive (FLU body)
            roll = math.atan2(R[2, 1], R[2, 2])               # right side down positive
        if st["goals"] is None:
            # goals were given in the frame of the drone now: put them in the navigation frame
            R0 = rp.rot2(yaw)
            g = []
            for (x, y, k, nx, ny, hw) in goals_rel:
                q = p3[:2] + R0.dot([x, y])
                n = R0.dot([nx, ny])
                g.append((q[0], q[1], k, n[0], n[1], hw))
            st["goals"] = rp.Goals(g)
            print("rl_shadow: goals in the navigation frame: %s" % ", ".join("(%.2f, %.2f)" % (q[0], q[1]) for q in g),
                  flush=True)
        G = st["goals"]
        G.update(p3[:2], v[:2])
        g1, g2 = G.current()
        if G.done or g1 is None:
            g1 = G.g[-1]
        stamp, h, w, enc, data = parse_image(raw)
        if enc != "16UC1":
            return
        z = data.view(np.uint16).reshape(h, w).astype(np.float32) * 0.001
        dbins = db.bins(z, roll, pitch, st["hagl"])
        lb = None
        if a.lidar:
            lb = np.full(rp.N_LIDAR, np.inf)
            if st["scan"] is not None and time.time() - st["scan"][0] < 0.5:
                lb = rp.lidar_bins(st["scan"][1], st["scan"][2], rmin=lidar_rmin)
        o = rp.build_obs(p3[:2], v[:2], yaw, roll, pitch, g1, g2, a.vmax, st["act"], dbins, lb)
        tp = time.perf_counter()
        act = pol(o)
        pms = (time.perf_counter() - tp) * 1e3
        st["act"] = act
        vh = rp.action_to_vel(act, a.vmax)
        vw = rp.rot2(yaw).dot(vh)
        sms = (time.perf_counter() - t0) * 1e3
        now = time.time()
        gd = math.hypot(g1[0] - p3[0], g1[1] - p3[1])
        log.write("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,"
                  "%.3f,%.3f,%.3f,%.2f,%.0f\n" % (
                      now, stamp, p3[0], p3[1], p3[2], v[0], v[1], math.degrees(yaw), math.degrees(roll),
                      math.degrees(pitch), G.i, g1[0], g1[1], gd, float(np.min(dbins)),
                      float(np.min(lb)) if lb is not None else float("nan"), act[0], act[1], vh[0], vh[1], vw[0],
                      vw[1], pms, sms, (now - rx) * 1e3))
        st["n"] += 1
        st["ms"] += sms
        if now - st["t_print"] > 5.0:
            n = max(st["n"], 1)
            print("rl_shadow: %.1f Hz, step %.1f ms (policy %.2f) | goal %d/%d %.2f m%s | would command fwd %+.2f "
                  "left %+.2f m/s | nearest depth %.2f m" % (
                      st["n"] / (now - st["t_print"]), st["ms"] / n, pms, G.i, len(G.g), gd,
                      " (reached)" if G.done else "", vh[0], vh[1], float(np.min(dbins))), flush=True)
            st["n"], st["ms"], st["t_print"] = 0, 0.0, now

    rclpy.init()
    node = rclpy.create_node("rl_shadow")
    if a.px4:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
        from px4_cdr import AttitudeParser, LocalPositionParser
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        att_p = AttitudeParser(VehicleAttitude)
        lpos_p = LocalPositionParser(VehicleLocalPosition)

        def on_px4_att(raw):
            _, _, qw, qx, qy, qz = att_p.unpack(raw)
            # FRD/NED quaternion -> NWU/FLU roll (right side down +), pitch (nose up +), yaw (CCW +)
            roll_n = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            pitch_n = -math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
            yaw_n = -math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            st["px4_att"] = (roll_n, pitch_n, yaw_n)

        def on_px4_lpos(raw):
            (ts, _, xy_valid, _, v_xy_valid, _, x, y, z, _, vx, vy, vz, _, _,
             db_valid, dist_bottom) = lpos_p.unpack(raw)
            if db_valid and math.isfinite(dist_bottom):
                st["hagl"] = float(dist_bottom)
            if not (xy_valid and v_xy_valid) or st["px4_att"] is None:
                return
            roll_n, pitch_n, yaw_n = st["px4_att"]
            # NED -> NWU (x forward/north, y left/west, z up)
            st["px4_state"] = (ts * 1e-6, np.array([float(x), -float(y), -float(z)]),
                               np.array([float(vx), -float(vy), -float(vz)]),
                               roll_n, pitch_n, yaw_n, time.time())

        node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_px4_att, qos, raw=True)
        for nm in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            node.create_subscription(VehicleLocalPosition, nm, on_px4_lpos, qos, raw=True)
    else:
        node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 20)
    node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, 2, raw=True)
    if a.lidar:
        from rclpy.qos import qos_profile_sensor_data
        node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        node.destroy_node()
        print("rl_shadow: log %s" % path, flush=True)


if __name__ == "__main__":
    sys.exit(main())
