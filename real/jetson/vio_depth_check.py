#!/usr/bin/env python3
"""Read-only, fixed-duration ROS 2 bench check. Run inside the existing VIO container.

python3 /scripts/vio_depth_check.py --stationary --seconds 60 --roi 30 36 50 48 --target-m 2
Use a stationary measured target filling that rectangle of the 80x60 depth preview.
The IR proxy is exposure telemetry published after both image writes. Preview
coverage measures the obstacle consumer's sampled pixels, not dense depth or FC
receipt. Use the same target, pose and lighting for each emitter mode.
"""
import argparse
import base64
import json
import math
import time
from pathlib import Path

import numpy as np


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if values else None


class Stream:
    def __init__(self):
        self.times = []
        self.ages = []
        self.last = None
        self.repeats = 0

    def add(self, elapsed, stamp, now):
        if not math.isfinite(stamp) or stamp <= 0 or (self.last is not None and stamp <= self.last):
            self.repeats += 1
            return False
        self.last = stamp
        self.times.append(elapsed)
        self.ages.append((now - stamp) * 1000)
        return True

    def report(self, duration):
        gaps = np.diff([0.0] + self.times + [duration])
        return dict(samples=len(self.times), hz=round(len(self.times) / duration, 3),
                    max_silence_ms=round(float(max(gaps)) * 1000, 2),
                    age_p95_ms=percentile(self.ages, 95), invalid_or_repeated=self.repeats)


def coverage(frame, roi, target, tolerance):
    w, h = frame["depth_w"], frame["depth_h"]
    x0, y0, x1, y1 = roi
    if (w, h) != (80, 60) or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("expected a rectangle inside the 80x60 preview")
    raw = base64.b64decode(frame["depth_img"], validate=True)
    region = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)[y0:y1, x0:x1]
    # Each byte is floor(mm/25), with 255 also representing clipped values.
    z = (region.astype(float) + 0.5) * 0.025
    hit = (region > 0) & (region < 255) & (np.abs(z - target) <= tolerance)
    return float(100 * hit.mean()), float(100 * (region == 0).mean())


def measure(node, args):
    from geometry_msgs.msg import PoseWithCovarianceStamped, Vector3Stamped
    from sensor_msgs.msg import LaserScan
    from rclpy.qos import qos_profile_sensor_data
    import rclpy

    streams = {key: Stream() for key in ("ir_pair_proxy", "pose", "lidar", "preview")}
    hits, holes = [], []
    last_preview = None
    errors = 0

    def callback(key):
        def receive(msg):
            stamp = msg.header.stamp
            streams[key].add(time.monotonic() - start, stamp.sec + stamp.nanosec * 1e-9, time.time())
        return receive

    for name, topic, kind in (
        ("ir_pair_proxy", "/camera/infra1/exposure", Vector3Stamped),
        ("pose", "/ov_msckf/poseimu", PoseWithCovarianceStamped),
        ("lidar", "/scan", LaserScan),
    ):
        node.create_subscription(kind, topic, callback(name), qos_profile_sensor_data)

    def observe():
        nonlocal last_preview, errors
        try:
            frame = json.loads(args.state.read_text())
            stamp = float(frame["depth_stamp"])
            if not frame["depth"] or stamp < start_wall or stamp == last_preview:
                return
            last_preview = stamp
            hit, hole = coverage(frame, args.roi, args.target_m, args.tolerance_m)
            if streams["preview"].add(time.monotonic() - start, stamp, time.time()):
                hits.append(hit)
                holes.append(hole)
        except (OSError, KeyError, TypeError, ValueError):
            errors += 1

    node.create_timer(0.05, observe)
    start_wall = time.time()
    start = time.monotonic()
    while rclpy.ok():
        left = args.seconds - (time.monotonic() - start)
        if left <= 0:
            break
        rclpy.spin_once(node, timeout_sec=min(0.1, left))
    duration = time.monotonic() - start
    return dict(seconds=round(duration, 3), roi=args.roi, target_m=args.target_m,
                tolerance_m=args.tolerance_m, state_errors=errors,
                streams={k: v.report(duration) for k, v in streams.items()},
                target_pct_p05=percentile(hits, 5), target_pct_median=percentile(hits, 50),
                zero_depth_pct_p95=percentile(holes, 95), frames_without_target=hits.count(0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--stationary", action="store_true",
                        help="allow a fixed-target test without pose samples while OpenVINS is still")
    parser.add_argument("--roi", nargs=4, type=int, required=True)
    parser.add_argument("--target-m", type=float, required=True)
    parser.add_argument("--tolerance-m", type=float, default=0.15)
    parser.add_argument("--state", type=Path, default=Path("/dev/shm/drone_vio/.obstacles.json"))
    args = parser.parse_args()
    x0, y0, x1, y1 = args.roi
    if not (0 <= x0 < x1 <= 80 and 0 <= y0 < y1 <= 60):
        parser.error("ROI must be x0 y0 x1 y1 within 80x60, upper bounds exclusive")
    if not (0 < args.seconds <= 3600 and 0 < args.tolerance_m < args.target_m
            and args.target_m + args.tolerance_m < 6.375):
        parser.error("duration must be 0–3600 s and target band inside 0–6.375 m")
    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node("vio_depth_check", enable_rosout=False)
    try:
        report = measure(node, args)
        report["stationary"] = args.stationary
        print(json.dumps(report, indent=2, allow_nan=False))
        required = (stream for name, stream in report["streams"].items() if not args.stationary or name != "pose")
        if report["seconds"] < args.seconds or any(stream["samples"] < 2 for stream in required):
            return 2
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
