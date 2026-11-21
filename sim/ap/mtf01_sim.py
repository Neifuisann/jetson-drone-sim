#!/usr/bin/env python3
"""MTF-01P stand-in for the ArduPilot scenario sim: flow from real images, not from the truth.

ArduPilot's own SITL flow (FLOW_TYPE 10) is computed from the true velocity, so a dark or
featureless floor cannot hurt it. This node measures flow the way the sensor does, on pictures
of the simulated floor, and sends what the real MTF-01P sends in "mav-apm" mode, on the FC's
SERIAL1 (SITL tcp:5762 + 10*instance):

  OPTICAL_FLOW     100 Hz  flow_rate_x/y (rad/s, NOT gyro-compensated: ArduPilot subtracts its
                           own gyro), quality 0-255, ground_distance
  DISTANCE_SENSOR  100 Hz  ToF range, cm, orientation 25 (down)

Inputs (ros_gz_bridge, sim/ap/bridge.yaml): /flow/image (48x48 mono, 42 deg, 100 Hz, image up =
drone forward), /flow/range (single beam, 0.02-8 m), /clock.

Image model, per frame (same idea as scripts/ir_degrade.py, numbers below):
  signal = render * light; + fixed-pattern noise (per pixel, frozen) + read + shot noise;
  auto-gain = min(1/light, --max-gain). The fixed pattern is what makes a dark real sensor
  report "no motion" with a fair quality: identical noise in every frame correlates at zero shift.
Flow: global-translation Lucas-Kanade between consecutive frames (sim/ap/flow_lk.py, 2 pyramid
  levels, started from the last shift) -> shift in pixels -> rad/s = shift / f / dt with
  f = 24 px / tan(21 deg) = 62.5 px. Unbiased to ~1 px per frame (1.5 m/s at 1.5 m), 0.02 px
  noise on the concrete floor. Phase correlation was tried first: on 48 px frames it read
  +0.1 px at rest and 30-50 % high at 0.2-0.4 px per frame.
  Then --rate-noise (0.12 rad/s, white, per sample) is added: the real MTF-01P measured at rest
  on the FC gave 0.17 / 0.086 rad/s std per 100 Hz sample (x / y, 2026-11-19); the rendered
  floor alone gives ~0.03. Content moving right -> +flow_rate_x, moving down (towards the tail)
  -> +flow_rate_y: ArduPilot's convention (AP_OpticalFlow_SITL: x = -v_y/h + p, y = v_x/h + q).
--scale sx sy multiplies the flow (run_test.py passes 1.04 0.97: FLOW_FXSCALER/FYSCALER are not
  calibrated on the drone yet, and a few % is typical for these sensors).
Quality (0-255), like a PMW3901's SQUAL: texture = smallest eigenvalue of the gradient structure
  tensor per pixel over what the noise alone would give; 255 at >= 10x, 0 at <= 1x (log scale),
  times a fit term (RMS residual after alignment vs the noise: a highlight or a moving
  reflection leaves a large residual). 0 when over half the frame is saturated.

  python3 sim/ap/mtf01_sim.py --port 5762 [--light 1.0] [--rate-div 1]
    --rate-div N   send every Nth frame's flow summed (N=1: 100 Hz like the real unit)
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("MAVLINK20", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flow_lk import lk_translation  # noqa: E402
import rclpy  # noqa: E402
from pymavlink import mavutil  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image, LaserScan  # noqa: E402

FOV = 0.733  # rad across 48 px
W = 48
F_PX = (W / 2) / math.tan(FOV / 2)


class Mtf01(Node):
    def __init__(self, a):
        super().__init__("mtf01_sim")
        self.a = a
        self.rng = np.random.default_rng(a.seed)
        self.fpn = self.rng.normal(0, a.fpn, (W, W)).astype(np.float32)
        self.gain = min(1.0 / a.light, a.max_gain)
        self.prev = None
        self.prev_t = None
        self.last_d = (0.0, 0.0)
        self.range_m = 0.0
        self.range_t = 0.0
        self.acc = [0.0, 0.0, 0.0, 0.0, 0]  # sum dx, dy rad, dt, quality, n (for --rate-div)
        self.n_sent = 0
        self.q_hist = []
        self.sum_f = [0.0, 0.0]
        self.t_print = time.time()
        self.mav = mavutil.mavlink_connection("tcp:127.0.0.1:%d" % a.port, source_system=200,
                                              source_component=158, autoreconnect=True)
        self.create_subscription(Image, "/flow/image", self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/flow/range", self.on_range, qos_profile_sensor_data)

    def on_range(self, m):
        r = m.ranges[0] if m.ranges else float("inf")
        self.range_m = r if math.isfinite(r) else 0.0
        self.range_t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def sensor(self, img):
        a = self.a
        s = img.astype(np.float32) * a.light
        sd = np.sqrt(a.read ** 2 + a.shot * s)
        out = (s + self.fpn + self.rng.normal(0, 1, s.shape).astype(np.float32) * sd) * self.gain
        noise_sd = float(np.sqrt(a.read ** 2 + a.shot * s.mean())) * self.gain  # frame-to-frame part
        return np.clip(out, 0, 255), noise_sd

    def on_image(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        raw = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width)
        img, sd_n = self.sensor(raw)
        if self.prev is None or t <= self.prev_t:
            self.prev, self.prev_t = img, t
            return
        dt = t - self.prev_t
        dx, dy, lam, res = lk_translation(self.prev, img, d0=self.last_d)
        self.prev, self.prev_t = img, t
        lam_noise = sd_n * sd_n * 12.0 / 64.0 + 1e-6  # Sobel/8 gradient variance of the noise
        q_tex = np.clip(math.log10(max(lam / lam_noise, 1e-6)), 0, 1)
        q_fit = np.clip(2.0 * math.sqrt(2.0) * sd_n / max(res, 1e-6), 0, 1)
        q = q_tex * q_fit
        if (img >= 254).mean() > 0.5 or (img <= 1).mean() > 0.5 or not (abs(dx) < 6 and abs(dy) < 6):
            q, dx, dy = 0.0, 0.0, 0.0
        self.last_d = (dx, dy) if q > 0 else (0.0, 0.0)
        quality = int(round(255 * q))
        rx = dx / F_PX * self.a.scale[0] + self.rng.normal(0, self.a.rate_noise) * dt
        ry = dy / F_PX * self.a.scale[1] + self.rng.normal(0, self.a.rate_noise) * dt
        acc = self.acc
        acc[0] += rx
        acc[1] += ry
        acc[2] += dt
        acc[3] += quality
        acc[4] += 1
        if acc[4] < self.a.rate_div:
            return
        dts = acc[2]
        fx, fy, qq = acc[0] / dts, acc[1] / dts, int(acc[3] / acc[4])
        self.acc = [0.0, 0.0, 0.0, 0.0, 0]
        rng = self.range_m if abs(self.range_t - t) < 0.1 else 0.0
        if qq == 0:
            fx = fy = 0.0
        # flow_x/y: pixels*10 like PX4FLOW, flow_rate_x/y: rad/s (ArduPilot uses these when non-zero)
        self.mav.mav.optical_flow_send(int(t * 1e6), 0, int(fx * dts * F_PX * 10),
                                       int(fy * dts * F_PX * 10), 0.0, 0.0, qq, rng, fx, fy)
        self.sum_f[0] += fx
        self.sum_f[1] += fy
        if rng > 0:
            self.mav.mav.distance_sensor_send(int(t * 1e3) & 0xFFFFFFFF, 2, 800, int(rng * 100), 0, 1, 25, 0)
        self.n_sent += 1
        self.q_hist.append(qq)
        now = time.time()
        if now - self.t_print > 10:
            qs = np.array(self.q_hist)
            self.get_logger().info("sent %d, quality mean %.0f, zero %.0f %%, range %.2f m, mean flow %+.3f %+.3f rad/s" % (
                self.n_sent, qs.mean(), 100 * (qs == 0).mean(), rng, self.sum_f[0] / len(qs), self.sum_f[1] / len(qs)))
            self.q_hist = []
            self.sum_f = [0.0, 0.0]
            self.t_print = now
        # drain anything the FC sends us so the TCP buffer never fills
        while self.mav.recv_msg() is not None:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5762)
    ap.add_argument("--light", type=float, default=1.0)
    ap.add_argument("--read", type=float, default=1.5, help="read noise, DN at unity gain")
    ap.add_argument("--shot", type=float, default=0.04)
    ap.add_argument("--fpn", type=float, default=0.6, help="fixed-pattern noise, DN at unity gain")
    ap.add_argument("--max-gain", type=float, default=24.0)
    ap.add_argument("--rate-div", type=int, default=1)
    ap.add_argument("--rate-noise", type=float, default=0.12, help="white noise per sample, rad/s")
    ap.add_argument("--scale", type=float, nargs=2, default=[1.0, 1.0],
                    help="scale error x y: lens / focus, what FLOW_FXSCALER would calibrate out")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rclpy.init()
    n = Mtf01(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
