#!/usr/bin/env python3
"""Export a bench recording (ROS 2 bag) to an EuRoC-style folder for ORB-SLAM3 (Jazzy sourced).

  python3 real/orbslam3/export_euroc.py data_bench/rec_<t> <out dir> [--shift 0.0148] [--hz 0] [--jpeg 0]

Writes cam0/data/<ns>.png, cam1/data/<ns>.png, times.txt (ns, one per frame) and imu0/data.csv
(ns, gyro xyz, accel xyz). ORB-SLAM3 does not estimate the camera-IMU time offset, so the image stamps
are moved onto the IMU clock here: t_cam + shift, shift = t_imu - t_cam (Kalibr's timeshift_cam_imu):
14.8 ms for recordings with mid-exposure stamps (since 2026-11-21), 14.8 ms - E/2 for older ones
(10.8 ms at 8000 us, rec_20261120_112708). --clahe 10 (default; 0 = off) equalises like OpenVINS's
histogram_method CLAHE (clip 10, 8x8 tiles): without it ORB found 14 corners in the dim hall
(rec_20261121_120344 at 64 s, mean grey 28) and ORB-SLAM3 split the 70 m loop into 4-5 maps. --hz N keeps about N stereo pairs per second, and
--jpeg Q round-trips each image through JPEG quality Q, to mimic keyframes sent over wfb-ng.
"""
import argparse, os
import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import Image, Imu

p = argparse.ArgumentParser()
p.add_argument("rec"); p.add_argument("out")
p.add_argument("--shift", type=float, default=0.0148)
p.add_argument("--hz", type=float, default=0); p.add_argument("--jpeg", type=int, default=0)
p.add_argument("--clahe", type=float, default=10.0)
a = p.parse_args()
for d in ("cam0/data", "cam1/data", "imu0"):
    os.makedirs(os.path.join(a.out, d), exist_ok=True)
r = SequentialReader()
r.open(StorageOptions(uri=a.rec, storage_id="sqlite3"), ConverterOptions("", ""))
topics = {"/camera/infra1/image_rect_raw": 0, "/camera/infra2/image_rect_raw": 1}
pend = {0: {}, 1: {}}
times, imu = [], []
last_kept = None
shift_ns = int(round(a.shift * 1e9))
clahe = cv2.createCLAHE(clipLimit=a.clahe, tileGridSize=(8, 8)) if a.clahe else None


def stamp(m):
    return m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec


while r.has_next():
    topic, data, _ = r.read_next()
    if topic == "/fmu_imu":
        m = deserialize_message(data, Imu)
        imu.append((stamp(m), m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
                    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
    elif topic in topics:
        m = deserialize_message(data, Image)
        c, t = topics[topic], stamp(m)
        pend[c][t] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width)
        if t in pend[1 - c]:
            ims = (pend[0].pop(t), pend[1].pop(t))
            for cc in (0, 1):
                for old in [x for x in pend[cc] if x < t]:
                    pend[cc].pop(old)
            if a.hz and last_kept is not None and t - last_kept < 1e9 / a.hz - 1e6:
                continue
            last_kept = t
            ts = t + shift_ns
            for cc, im in enumerate(ims):
                if a.jpeg:
                    im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])[1], 0)
                if a.clahe:
                    im = clahe.apply(im)
                cv2.imwrite(os.path.join(a.out, "cam%d/data/%d.png" % (cc, ts)), im)
            times.append(ts)
open(os.path.join(a.out, "times.txt"), "w").write("\n".join(map(str, times)) + "\n")
with open(os.path.join(a.out, "imu0/data.csv"), "w") as f:
    f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
    for row in sorted(imu):
        f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n" % row)
print("%s: %d stereo pairs, %d IMU, shift %.1f ms, hz %g, jpeg %d, clahe %g" % (a.out, len(times), len(imu), a.shift * 1e3, a.hz, a.jpeg, a.clahe))
