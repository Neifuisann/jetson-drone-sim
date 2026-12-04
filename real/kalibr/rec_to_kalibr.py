#!/usr/bin/env python3
"""Turn a bench recording (ROS 2 bag from vio_bench.sh --record) into a folder that Kalibr's
kalibr_bagcreater makes a ROS 1 bag from (Kalibr is ROS 1 only).

  source /opt/ros/jazzy/setup.bash
  python3 real/kalibr/rec_to_kalibr.py data_bench/rec_<time> real/kalibr/work/<name>
  real/kalibr/kalibr.sh kalibr_bagcreater --folder <name> --output-bag <name>.bag

Writes <out>/cam0/<stamp_ns>.png (left IR), <out>/cam1/<stamp_ns>.png (right IR) and
<out>/imu0.csv (timestamp ns, gyro x y z rad/s, accel x y z m/s2), unchanged: same stamps and the
same FLU IMU axes OpenVINS gets on /fmu_imu, so Kalibr's T_cam_imu and timeshift_cam_imu drop
straight into the OpenVINS config. --skip N keeps every Nth frame pair (Kalibr gains little
beyond ~15 Hz of target views and its run time grows with the frame count).
--stretch rescales each image's grey levels (1st..99.5th percentile -> 0..255; no pixel moves): Kalibr's
tag detector found no tag at all on 2026-11-20 (school, 3000 us) where the target spanned only
25..44 grey, and 8 of 10 frames after the stretch.
--clahe C local contrast (OpenCV CLAHE, clip C, 8x8 tiles; no pixel moves): the drone's first target run
(2026-12-02, rec_20261202_115024, lit hall at night, 12 ms / gain 248, grey ~48, target on a chair 0.5-2 m
away) gave 0 detections raw and 4 of 24 frames stretched, but 11 of 24 with up to 85 of 96 corners at
--clahe 4. Only the camera and /fmu_imu topics are read, so a vio_bench.sh --px4 bag needs no px4_msgs.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

TOPICS = {"/camera/infra1/image_rect_raw": "cam0", "/camera/infra2/image_rect_raw": "cam1"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec", help="recording folder (holds the ROS 2 bag's metadata.yaml)")
    ap.add_argument("out")
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--start", type=float, default=0, help="drop the first N seconds")
    ap.add_argument("--end", type=float, default=0, help="drop the last N seconds")
    ap.add_argument("--stretch", action="store_true", help="per-image contrast stretch (dim target)")
    ap.add_argument("--clahe", type=float, default=0, help="CLAHE clip limit (dark, low-contrast target; 4 worked)")
    a = ap.parse_args()

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.rec, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    want = ["/fmu_imu"] + list(TOPICS)
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types() if t.name in want}
    r.set_filter(rosbag2_py.StorageFilter(topics=want))
    imu, frames = [], {"cam0": [], "cam1": []}
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic != "/fmu_imu" and topic not in TOPICS:
            continue
        m = deserialize_message(data, types[topic])
        ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
        if topic == "/fmu_imu":
            g, acc = m.angular_velocity, m.linear_acceleration
            imu.append((ns, g.x, g.y, g.z, acc.x, acc.y, acc.z))
        else:
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width]
            frames[TOPICS[topic]].append((ns, img))
    if not imu or not frames["cam0"]:
        sys.exit("no /fmu_imu or no images in %s" % a.rec)

    imu.sort()
    t0, t1 = imu[0][0] + int(a.start * 1e9), imu[-1][0] - int(a.end * 1e9)
    # only stereo pairs (same stamp on both), inside the IMU span with a margin for the spline
    st1 = {ns for ns, _ in frames["cam1"]}
    pairs = sorted(ns for ns, _ in frames["cam0"] if ns in st1 and t0 + 2e8 < ns < t1 - 2e8)[::a.skip]
    keep = set(pairs)
    for cam in ("cam0", "cam1"):
        os.makedirs(os.path.join(a.out, cam), exist_ok=True)
        for ns, img in frames[cam]:
            if ns in keep:
                if a.stretch:
                    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
                    img = np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
                if a.clahe > 0:
                    img = cv2.createCLAHE(a.clahe, (8, 8)).apply(np.ascontiguousarray(img))
                cv2.imwrite(os.path.join(a.out, cam, "%d.png" % ns), img)
    with open(os.path.join(a.out, "imu0.csv"), "w") as f:
        f.write("timestamp,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z\n")
        for s in imu:
            if t0 <= s[0] <= t1:
                f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n" % s)
    dts = np.diff([s[0] for s in imu]) * 1e-6
    print("IMU %d samples, %.1f Hz, dt median %.2f ms max %.1f ms; %d stereo pairs (%.1f Hz) over %.1f s -> %s" % (
        len(imu), 1e3 / np.median(dts), np.median(dts), dts.max(), len(pairs),
        len(pairs) / max((pairs[-1] - pairs[0]) * 1e-9, 1e-9), (pairs[-1] - pairs[0]) * 1e-9, a.out))


if __name__ == "__main__":
    main()
