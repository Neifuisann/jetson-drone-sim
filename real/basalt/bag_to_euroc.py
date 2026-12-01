#!/usr/bin/env python3
"""Convert a bench recording (ROS 2 sqlite3 bag) to an EuRoC folder for Basalt.

  source /opt/ros/jazzy/setup.bash
  python3 real/basalt/bag_to_euroc.py data_bench/rec_<t> <out dir> [--td 0.0148] [--kalibr <yaml>]

Writes <out>/mav0/{cam0,cam1}/data/<ns>.png + data.csv and <out>/mav0/imu0/data.csv.
- Images are undistorted with the Kalibr radtan coefficients onto the same K, so Basalt gets a plain
  pinhole camera (simplest for Basalt; its pinhole-radtan8 model would also do; the distortion is small, k1 ~0.05).
- Image stamps are moved into IMU time here (t_imu = t_cam + td, Kalibr's timeshift_cam_imu sign),
  so Basalt's own cam_time_offset_ns stays 0. td: 14.8 ms for recordings with mid-exposure stamps
  (since 2026-11-21 evening), 14.8 ms - E/2 for older ones (10.8 ms at 8000 us).
- Header stamps are used for both images and IMU, like OpenVINS. A left image without a right image
  of the same stamp is dropped (Basalt's EuRoC reader pairs by file name).
Reads the db3 directly (sqlite3 + rclpy deserialisation): rosbag2_py is not installed on the laptop.
"""
import argparse, os, sqlite3

import cv2
import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("rec"); p.add_argument("out")
p.add_argument("--td", type=float, default=0.0148)
p.add_argument("--kalibr", default=os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml"))
a = p.parse_args()

k = yaml.safe_load(open(a.kalibr).read().replace("%YAML:1.0", ""))
maps = []
for i in (0, 1):
    c = k["cam%d" % i]
    fx, fy, cx, cy = c["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    maps.append(cv2.initUndistortRectifyMap(K, np.array(c["distortion_coeffs"]), None, K, (640, 480), cv2.CV_32FC1))

db = [os.path.join(a.rec, f) for f in sorted(os.listdir(a.rec)) if f.endswith(".db3")]
topics = {"/camera/infra1/image_rect_raw": 0, "/camera/infra2/image_rect_raw": 1, "/fmu_imu": "imu"}
m = os.path.join(a.out, "mav0")
for d in ("cam0/data", "cam1/data", "imu0"):
    os.makedirs(os.path.join(m, d), exist_ok=True)

stamps = {0: set(), 1: set()}
imu = []
td_ns = int(round(a.td * 1e9))
for f in db:
    con = sqlite3.connect(f)
    tmap = {}
    for tid, name, typ in con.execute("SELECT id, name, type FROM topics"):
        if name in topics:
            tmap[tid] = (topics[name], get_message(typ))
    q = "SELECT topic_id, data FROM messages WHERE topic_id IN (%s) ORDER BY timestamp" % ",".join(str(t) for t in tmap)
    for tid, data in con.execute(q):
        key, cls = tmap[tid]
        msg = deserialize_message(data, cls)
        ns = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        if key == "imu":
            w, acc = msg.angular_velocity, msg.linear_acceleration
            imu.append((ns, w.x, w.y, w.z, acc.x, acc.y, acc.z))
            continue
        assert msg.encoding == "mono8", msg.encoding
        img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        img = cv2.remap(img, maps[key][0], maps[key][1], cv2.INTER_LINEAR)
        ns += td_ns
        cv2.imwrite(os.path.join(m, "cam%d/data/%d.png" % (key, ns)), img)
        stamps[key].add(ns)

both = sorted(stamps[0] & stamps[1])
for i in (0, 1):
    for ns in stamps[i] - set(both):
        os.remove(os.path.join(m, "cam%d/data/%d.png" % (i, ns)))
    with open(os.path.join(m, "cam%d/data.csv" % i), "w") as fh:
        fh.write("#timestamp [ns],filename\n")
        fh.writelines("%d,%d.png\n" % (ns, ns) for ns in both)
imu.sort()
with open(os.path.join(m, "imu0/data.csv"), "w") as fh:
    fh.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
             "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
    fh.writelines("%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n" % r for r in imu)
print("%s: %d stereo frames (%d/%d unpaired dropped), %d IMU, td %.4f s"
      % (a.out, len(both), len(stamps[0]) - len(both), len(stamps[1]) - len(both), len(imu), a.td))
