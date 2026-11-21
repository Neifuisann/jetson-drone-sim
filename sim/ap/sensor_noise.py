#!/usr/bin/env python3
"""Make the ArduPilot scenario sim's IR pair and FC IMU look like the real drone's, for OpenVINS.

IR pair: /camera/infra{1,2}/image_rect_raw -> /camera/infra{1,2}/image_sim
  Light / noise model of scripts/ir_degrade.py (signal x light, read + shot noise, auto-gain
  capped at --max-gain x16, the D4xx analog range), plus
  - fixed-pattern noise (--fpn DN at unity gain, frozen per pixel and camera), and
  - rotational motion blur over the fixed exposure (--exposure, 8 ms = the bench default): the
    mean gyro over the exposure moves the image by f * w * E pixels (yaw -> horizontal,
    pitch -> vertical). Gazebo cannot blur; at 1 rad/s and 8 ms this is 1.7 px.
FC IMU: /fmu_imu_raw (Gazebo, 1 kHz, white noise + bias, the airframe's own vibration) -> /fmu_imu
  The FC's path: 2nd-order low-pass at --acc-lpf 20 Hz / --gyr-lpf 40 Hz (ArduPilot's
  INS_ACCEL_FILTER / INS_GYRO_FILTER defaults) at 1 kHz, then every 5th sample = 200 Hz, what
  HIGHRES_IMU carries. --no-lpf decimates without filtering (what a raw-sample stream would be).
  --vib-acc / --vib-gyr: extra prop vibration left after the filters, as white noise through a
  20 Hz low-pass scaled to that std. On the real drone measure it at hover throttle.
  --imu-div N: publish every Nth of the 200 Hz samples (2 = 100 Hz).
  --imu-delay s: stamp the IMU later than the truth (USB / MAVLink lag the time offset absorbs).

  python3 sim/ap/sensor_noise.py [--light 1] [--vib-acc 0.3 --vib-gyr 0.02] [--imu-div 1]
"""
import argparse
import collections
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

F_PX = 207.55  # sim D430 focal length, px (sim/openvins_fc)


class Lowpass2:
    """2nd-order Butterworth low-pass, per axis, for shaping vibration noise."""

    def __init__(self, fc, fs):
        w = math.tan(math.pi * fc / fs)
        k = 1 + math.sqrt(2) * w + w * w
        self.b = np.array([w * w, 2 * w * w, w * w]) / k
        self.a = np.array([2 * (w * w - 1), 1 - math.sqrt(2) * w + w * w]) / k
        self.x = np.zeros((2, 3))
        self.y = np.zeros((2, 3))
        # gain from white input std to output std (for scaling)
        h = np.zeros(4000)
        xi, yi = np.zeros(3), np.zeros(3)
        for n in range(4000):
            x0 = 1.0 if n == 0 else 0.0
            y0 = self.b[0] * x0 + self.b[1] * xi[1] + self.b[2] * xi[2] - self.a[0] * yi[1] - self.a[1] * yi[2]
            xi = np.array([x0, x0, xi[1]])
            yi = np.array([y0, y0, yi[1]])
            h[n] = y0
        self.gain = math.sqrt((h ** 2).sum())

    def step(self, x0):
        y0 = self.b[0] * x0 + self.b[1] * self.x[0] + self.b[2] * self.x[1] - self.a[0] * self.y[0] - self.a[1] * self.y[1]
        self.x = np.array([x0, self.x[0]])
        self.y = np.array([y0, self.y[0]])
        return y0


class SensorNoise(Node):
    def __init__(self, a):
        super().__init__("sensor_noise")
        self.a = a
        self.rng = np.random.default_rng(a.seed)
        self.gain = min(1.0 / a.light, a.max_gain)
        self.gyro = collections.deque(maxlen=400)  # (t, wx, wy, wz) FLU body
        self.fpn = {}
        for cam in ("infra1", "infra2"):
            pub = self.create_publisher(Image, "/camera/%s/image_sim" % cam, 10)
            self.fpn[cam] = self.rng.normal(0, a.fpn, (240, 424)).astype(np.float32)
            self.create_subscription(Image, "/camera/%s/image_rect_raw" % cam,
                                     lambda m, c=cam, p=pub: self.on_image(m, c, p), qos_profile_sensor_data)
        self.imu_pub = self.create_publisher(Imu, "/fmu_imu", 200)
        self.create_subscription(Imu, "/fmu_imu_raw", self.on_imu, qos_profile_sensor_data)
        self.lp_a = Lowpass2(20.0, 1000.0)
        self.lp_g = Lowpass2(20.0, 1000.0)
        self.fc_a = Lowpass2(a.acc_lpf, 1000.0)
        self.fc_g = Lowpass2(a.gyr_lpf, 1000.0)
        self.n_imu = 0

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        w = m.angular_velocity
        self.gyro.append((t, w.x, w.y, w.z))
        a = self.a
        if a.vib_acc > 0:
            v = self.lp_a.step(self.rng.normal(0, 1, 3)) * a.vib_acc / self.lp_a.gain
            m.linear_acceleration.x += v[0]
            m.linear_acceleration.y += v[1]
            m.linear_acceleration.z += v[2]
        if a.vib_gyr > 0:
            v = self.lp_g.step(self.rng.normal(0, 1, 3)) * a.vib_gyr / self.lp_g.gain
            m.angular_velocity.x += v[0]
            m.angular_velocity.y += v[1]
            m.angular_velocity.z += v[2]
        if not a.no_lpf:
            la, lg = m.linear_acceleration, m.angular_velocity
            fa = self.fc_a.step(np.array([la.x, la.y, la.z]))
            fg = self.fc_g.step(np.array([lg.x, lg.y, lg.z]))
            la.x, la.y, la.z = float(fa[0]), float(fa[1]), float(fa[2])
            lg.x, lg.y, lg.z = float(fg[0]), float(fg[1]), float(fg[2])
        self.n_imu += 1
        if self.n_imu % (5 * a.imu_div):
            return
        if a.imu_delay:
            ts = t + a.imu_delay
            m.header.stamp.sec = int(ts)
            m.header.stamp.nanosec = int((ts - int(ts)) * 1e9)
        m.header.frame_id = "fmu_imu"
        self.imu_pub.publish(m)

    def on_image(self, m, cam, pub):
        a = self.a
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width).astype(np.float32)
        if a.exposure > 0:
            ws = [g for g in self.gyro if t - a.exposure <= g[0] <= t]
            if ws:
                wz = np.mean([g[3] for g in ws])   # yaw (FLU z up): scene moves right for +yaw
                wy = np.mean([g[2] for g in ws])   # pitch (FLU y left): nose down = +wy -> scene moves up
                bx, by = F_PX * wz * a.exposure, -F_PX * wy * a.exposure
                L = math.hypot(bx, by)
                if L > 0.7:
                    n = int(math.ceil(L)) | 1
                    k = np.zeros((n, n), np.float32)
                    c = n // 2
                    cv2.line(k, (int(round(c - bx / 2)), int(round(c - by / 2))),
                             (int(round(c + bx / 2)), int(round(c + by / 2))), 1.0, 1)
                    k /= max(k.sum(), 1e-6)
                    img = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
        if a.light < 1.0 or a.read > 0:
            s = img * a.light
            sd = np.sqrt(a.read ** 2 + a.shot * s)
            img = (s + self.fpn[cam] + self.rng.normal(0, 1, s.shape).astype(np.float32) * sd) * self.gain
        out = Image()
        out.header = m.header
        out.height, out.width, out.encoding, out.step = m.height, m.width, "mono8", m.width
        out.data = np.clip(img, 0, 255).astype(np.uint8).tobytes()
        pub.publish(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", type=float, default=1.0)
    ap.add_argument("--read", type=float, default=1.0)
    ap.add_argument("--shot", type=float, default=0.04)
    ap.add_argument("--fpn", type=float, default=0.5)
    ap.add_argument("--max-gain", type=float, default=16.0)
    ap.add_argument("--exposure", type=float, default=0.008)
    ap.add_argument("--vib-acc", type=float, default=0.0)
    ap.add_argument("--vib-gyr", type=float, default=0.0)
    ap.add_argument("--imu-div", type=int, default=1)
    ap.add_argument("--acc-lpf", type=float, default=20.0)
    ap.add_argument("--gyr-lpf", type=float, default=40.0)
    ap.add_argument("--no-lpf", action="store_true")
    ap.add_argument("--imu-delay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rclpy.init()
    n = SensorNoise(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
