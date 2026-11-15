#!/usr/bin/env python3
"""Check that every simulated sensor of the x500_full drone reaches ROS 2 with sane data.

Listens for a few seconds, prints rate and a content summary per topic, saves one frame from
each camera to logs/ as PNG, and exits non-zero if anything is missing or empty.

    source scripts/env.sh && python3 scripts/check_sensors.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan

LOGS = Path(__file__).resolve().parents[1] / "logs"
LISTEN_S = 6.0
EXPECT_HZ = {
    "/scan": 10,
    "/camera/depth/image_rect_raw": 15,
    "/camera/infra1/image_rect_raw": 15,
    "/camera/infra2/image_rect_raw": 15,
    "/camera/depth/camera_info": 15,
}


class Check(Node):
    def __init__(self):
        super().__init__("check_sensors")
        self.count = {t: 0 for t in EXPECT_HZ}
        self.last = {}
        types = {"/scan": LaserScan, "/camera/depth/camera_info": CameraInfo}
        for topic in EXPECT_HZ:
            self.create_subscription(
                types.get(topic, Image), topic, lambda m, t=topic: self.on_msg(t, m), qos_profile_sensor_data
            )

    def on_msg(self, topic, msg):
        self.count[topic] += 1
        self.last[topic] = msg


def image_array(msg):
    dtype = {"32FC1": np.float32, "mono8": np.uint8, "8UC1": np.uint8}.get(msg.encoding)
    if dtype is None:
        return None
    return np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.width)


def main():
    rclpy.init()
    node = Check()
    # Sim time may run slower than wall time on a busy machine, so measure against wall time
    # only to decide when to stop; rates below are reported in wall-clock Hz.
    t0 = time.monotonic()
    while time.monotonic() - t0 < LISTEN_S:
        rclpy.spin_once(node, timeout_sec=0.1)
    elapsed = time.monotonic() - t0

    ok = True
    for topic, want in EXPECT_HZ.items():
        hz = node.count[topic] / elapsed
        msg = node.last.get(topic)
        detail, good = "no messages", False
        if isinstance(msg, LaserScan):
            r = np.array(msg.ranges)
            hits = r[np.isfinite(r)]
            good = len(hits) > 0
            detail = (
                f"{len(r)} points over {np.degrees(msg.angle_max - msg.angle_min):.0f} deg, "
                f"{len(hits)} hits, nearest {hits.min():.2f} m, farthest {hits.max():.2f} m"
                if good
                else f"{len(r)} points, no hits"
            )
        elif isinstance(msg, CameraInfo):
            good = msg.k[0] > 0
            detail = f"{msg.width}x{msg.height}, fx={msg.k[0]:.1f} px, frame '{msg.header.frame_id}'"
        elif isinstance(msg, Image):
            img = image_array(msg)
            if img is None:
                detail = f"unexpected encoding {msg.encoding}"
            elif msg.encoding == "32FC1":
                valid = img[np.isfinite(img)]
                good = len(valid) > 0
                detail = f"{msg.width}x{msg.height} depth, {100 * len(valid) / img.size:.0f}% valid"
                if good:
                    detail += f", {valid.min():.2f}-{valid.max():.2f} m"
                    scaled = np.where(np.isfinite(img), 255 * (1 - np.clip(img / 10.0, 0, 1)), 0).astype(np.uint8)
                    PILImage.fromarray(scaled).save(LOGS / "frame_depth.png")
            else:
                good = img.std() > 2  # a flat image means no texture reached the camera
                name = topic.split("/")[2]
                detail = f"{msg.width}x{msg.height} {msg.encoding}, brightness {img.mean():.0f} +/- {img.std():.0f}"
                PILImage.fromarray(img).save(LOGS / f"frame_{name}.png")
        rate_ok = hz > 0.5 * want
        ok &= good and rate_ok
        print(f"{'ok  ' if good and rate_ok else 'FAIL'} {topic:34s} {hz:5.1f} Hz (want ~{want})  {detail}")

    node.destroy_node()
    rclpy.shutdown()
    print("ALL SENSORS OK" if ok else "SENSOR CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
