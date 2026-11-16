#!/usr/bin/env python3
"""Make the simulated D430 IR images look like a real sensor in dim light.

Reads /camera/infra1|2/image_rect_raw, writes /camera/infra1|2/image_dim. The sim images are
noise-free, so a dark scene there is just low contrast that histogram equalisation stretches
cleanly; a real sensor's dark image is mostly noise. Model, per pixel (8-bit DN, the sim image
taken as the "normal light" exposure):

  signal  s = img * light                       less light reaches the sensor
  noise   N(0, sqrt(read^2 + shot * s))         read noise + photon shot noise
  gain    g = min(1 / light, max_gain)          auto-exposure brings brightness back, capped
  out     = clip((s + noise) * g, 0, 255)

  --light     fraction of the sim's lighting (1 = as lit, 0.1 = dim room, 0.02 = near dark)
  --read      read noise in DN at unity gain (default 1.0)
  --shot      shot-noise factor, DN per DN of signal (default 0.04: ~2.6 DN at mid-grey)
  --max-gain  highest gain auto-exposure can add (default 16, the D4xx analog gain range);
              below light = 1/max_gain the image stays dark as well as noisy

scripts/vio_test.sh --light remaps OpenVINS's camera topics onto the output.
"""
import argparse

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class IrDegrade(Node):
    def __init__(self, a):
        super().__init__("ir_degrade")
        self.a = a
        self.gain = min(1.0 / a.light, a.max_gain)
        self.rng = np.random.default_rng(2)
        for cam in ("infra1", "infra2"):
            pub = self.create_publisher(Image, f"/camera/{cam}/image_dim", 10)
            self.create_subscription(
                Image, f"/camera/{cam}/image_rect_raw", lambda m, p=pub: self.on_image(m, p), qos_profile_sensor_data
            )
        mid = 128 * a.light
        snr = mid / np.sqrt(a.read**2 + a.shot * mid)
        self.get_logger().info(
            f"light x{a.light}, gain x{self.gain:.1f}, mid-grey SNR {snr:.1f}, output mean ~{min(mid * self.gain, 255):.0f} DN"
        )

    def on_image(self, m, pub):
        if m.encoding not in ("mono8", "8UC1"):
            self.get_logger().error(f"expected mono8, got {m.encoding}", once=True)
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width].astype(np.float32)
        s = img * self.a.light
        noise = self.rng.standard_normal(s.shape).astype(np.float32) * np.sqrt(self.a.read**2 + self.a.shot * s)
        out = np.clip(np.rint((s + noise) * self.gain), 0, 255).astype(np.uint8)
        o = Image()
        o.header, o.height, o.width, o.encoding, o.is_bigendian = m.header, m.height, m.width, m.encoding, m.is_bigendian
        o.step = m.width
        o.data = out.tobytes()
        pub.publish(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", type=float, default=1.0)
    ap.add_argument("--read", type=float, default=1.0)
    ap.add_argument("--shot", type=float, default=0.04)
    ap.add_argument("--max-gain", type=float, default=16.0)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = IrDegrade(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
