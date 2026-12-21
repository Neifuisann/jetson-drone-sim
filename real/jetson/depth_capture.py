#!/usr/bin/env python3
"""Record what the obstacle depth path sees, for offline tuning of depth_obstacle / obstacle_px4.

  docker exec drone-ros-vio bash -lc "source /opt/ros/humble/setup.bash; \
      python3 /scripts/depth_capture.py --seconds 40 --hz 3 --out /data/depth_cap_<name>.npz"

Runs next to the live VIO container (the D430 is single-open, so it subscribes to rs_ir_pub.py's topics
instead of opening the camera). Saves at --hz (default 3, every depth frame would be ~6 MB/s):
  depth     uint16 mm, 640 x 480, /camera/depth/image_rect_raw (the dotted frames in --alternate mode)
  ir, ir2   uint8, newest /camera/infra1 and infra2 image_rect_raw (clean, tone-mapped frames published for VIO);
            left vs right tells a lens smudge (one camera only) from tone mapping (both)
  exp       newest /camera/infra1/exposure (x = exposure us, y = gain)
  scan      newest /scan ranges (YDLIDAR S2, REP 103 angles from angle_min / angle_increment)
  att, hagl roll / pitch / yaw (deg) and rangefinder dist_bottom from /dev/shm/drone_vio/.vio_px4.json
  bins      merged 72-bin obstacle output from /dev/shm/drone_vio/.obstacles.json (what PX4 got)
Why: the 2026-12-19 16:22 flight (sess257) was blocked at x = -5.8 m facing a bright doorway by depth-only
82-285 cm bins while the lidar saw 10 m; the flight bag has no depth images. Python 3.6, numpy only.
"""
import argparse
import json
import time

import numpy as np


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=40.0, help="s, fixed length (never open-ended next to VIO)")
    ap.add_argument("--hz", type=float, default=3.0, help="depth frames saved per second")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan
    from geometry_msgs.msg import Vector3Stamped

    rclpy.init()
    node = rclpy.create_node("depth_capture")
    st = {"ir": None, "ir2": None, "exp": (np.nan, np.nan), "scan": None, "scan_meta": (np.nan, np.nan), "t_last": 0.0}
    rec = {k: [] for k in ("t", "depth", "ir", "ir2", "exp", "scan", "att", "hagl", "bins")}

    def on_ir(m):
        st["ir"] = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()

    def on_ir2(m):
        st["ir2"] = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()

    def on_exp(m):
        st["exp"] = (m.vector.x, m.vector.y)

    def on_scan(m):
        st["scan"] = np.asarray(m.ranges, np.float32)
        st["scan_meta"] = (m.angle_min, m.angle_increment)

    def on_depth(m):
        now = time.time()
        if now - st["t_last"] < 1.0 / max(a.hz, 0.1):
            return
        st["t_last"] = now
        d = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.step // 2)[:, :m.width].copy()
        v = _read_json("/dev/shm/drone_vio/.vio_px4.json") or {}
        o = _read_json("/dev/shm/drone_vio/.obstacles.json") or {}
        att = v.get("att_deg") or [np.nan] * 3
        try:
            hagl = float(((v.get("fc") or {}).get("rng") or {}).get("dist_bottom", np.nan))
        except (TypeError, ValueError):
            hagl = np.nan
        rec["t"].append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        rec["depth"].append(d)
        rec["ir"].append(st["ir"] if st["ir"] is not None else np.zeros((m.height, m.width), np.uint8))
        rec["ir2"].append(st["ir2"] if st["ir2"] is not None else np.zeros((m.height, m.width), np.uint8))
        rec["exp"].append(st["exp"])
        sc = st["scan"] if st["scan"] is not None else np.zeros(0, np.float32)
        rec["scan"].append(np.pad(sc, (0, max(0, 720 - sc.size)), constant_values=np.nan)[:720])
        rec["att"].append([float(x) for x in att[:3]])
        rec["hagl"].append(hagl)
        rec["bins"].append(o.get("bins") or [65535] * 72)

    node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/infra1/image_rect_raw", on_ir, qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/infra2/image_rect_raw", on_ir2, qos_profile_sensor_data)
    node.create_subscription(Vector3Stamped, "/camera/infra1/exposure", on_exp, 5)
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    t_end = time.time() + a.seconds
    last_print = 0.0
    while time.time() < t_end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - last_print > 5.0:
            last_print = time.time()
            print("depth_capture: %d frames, %.0f s left" % (len(rec["t"]), t_end - time.time()), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    if not rec["t"]:
        print("depth_capture: no depth frames (is rs_ir_pub.py publishing depth?)")
        return 1
    np.savez_compressed(a.out, t=np.array(rec["t"]), depth=np.stack(rec["depth"]), ir=np.stack(rec["ir"]), ir2=np.stack(rec["ir2"]),
                        exp=np.array(rec["exp"], np.float32), scan=np.stack(rec["scan"]),
                        scan_meta=np.array(st["scan_meta"], np.float64), att=np.array(rec["att"], np.float32),
                        hagl=np.array(rec["hagl"], np.float32), bins=np.array(rec["bins"], np.int32))
    print("depth_capture: saved %d frames to %s" % (len(rec["t"]), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
