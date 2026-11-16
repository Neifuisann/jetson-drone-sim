#!/usr/bin/env python3
"""Make the simulated camera IMU worse, to find where VIO breaks.

Reads /camera/imu, writes /camera/imu_degraded with:
  --vib-acc A   prop vibration, accel amplitude per axis (m/s^2) left after the bracket damping
                and the IMU's own low-pass filter
  --vib-gyr G   same for the gyro (rad/s)
  --vib-freq F  blade-pass tone in Hz (default 117, the real drone's hover band is 100-250 Hz).
                A 2nd harmonic at half amplitude is added; at 250 Hz sampling 2F = 234 Hz
                aliases to 16 Hz, a slow wobble the filter cannot tell from real motion.
  --noise K     multiply the white noise: adds extra Gaussian noise so the total is K x the
                sim's BMI088-like noise (K >= 1)
  --delay D     stamp each IMU sample D seconds late (USB / I2C read latency vs the camera)

Vibration is applied only while PX4 reports armed (props spinning), as on the real drone: it
starts at arming, which is also the "jerk" OpenVINS's static initialiser waits for. With
vibration from the first sample the initialiser never fires ("platform moving too much").

The tone frequency wanders slowly (+-3 %) like motor RPM does. Feed OpenVINS the output with
scripts/vio.sh <config> -r /camera/imu:=/camera/imu_degraded (scripts/vio_test.sh does this).
"""
import argparse
import math

import numpy as np
import rclpy
from px4_msgs.msg import VehicleStatus
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu

# Per-axis white-noise stddev of the sim IMU (sim/models/x500_full/model.sdf, camera_imu)
SIM_GYR_STD, SIM_ACC_STD = 0.0039, 0.027


class Degrade(Node):
    def __init__(self, a):
        super().__init__("imu_degrade")
        self.a = a
        self.rng = np.random.default_rng(1)
        self.phase = self.rng.uniform(0, 2 * math.pi, (2, 3))  # [acc|gyr] x axis
        self.f_mult = 1.0
        self.last_t = None
        extra = math.sqrt(max(a.noise ** 2 - 1.0, 0.0))
        self.extra_gyr, self.extra_acc = extra * SIM_GYR_STD, extra * SIM_ACC_STD
        # reliable: matches both reliable and best-effort subscribers
        self.pub = self.create_publisher(Imu, "/camera/imu_degraded", 500)
        self.create_subscription(Imu, "/camera/imu", self.on_imu, qos_profile_sensor_data)
        self.armed = False
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        # PX4 appends _v<N> to a topic when its message version is > 0; listen on both spellings.
        for name in ("/fmu/out/vehicle_status", "/fmu/out/vehicle_status_v1"):
            self.create_subscription(VehicleStatus, name, self.on_status, px4_qos)
        self.get_logger().info(
            f"vib acc {a.vib_acc} m/s2, gyr {a.vib_gyr} rad/s at {a.vib_freq} Hz (+2nd harmonic), "
            f"noise x{a.noise}, delay {a.delay * 1000:.0f} ms"
        )

    def on_status(self, s):
        armed = s.arming_state == VehicleStatus.ARMING_STATE_ARMED
        if armed != self.armed:
            self.get_logger().info("armed: vibration on" if armed else "disarmed: vibration off")
        self.armed = armed

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        dt = 0.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        # slow RPM wander: mean-reverting random walk on the frequency multiplier
        self.f_mult += -0.5 * (self.f_mult - 1.0) * dt + 0.02 * math.sqrt(dt) * self.rng.standard_normal()
        self.f_mult = min(max(self.f_mult, 0.97), 1.03)
        w = 2 * math.pi * self.a.vib_freq * self.f_mult
        self.phase += w * dt

        def tone(row):
            return np.sin(self.phase[row]) + 0.5 * np.sin(2 * self.phase[row] + 1.0)

        on = 1.0 if self.armed else 0.0
        acc = on * self.a.vib_acc * tone(0) + self.extra_acc * self.rng.standard_normal(3)
        gyr = on * self.a.vib_gyr * tone(1) + self.extra_gyr * self.rng.standard_normal(3)
        m.linear_acceleration.x += acc[0]
        m.linear_acceleration.y += acc[1]
        m.linear_acceleration.z += acc[2]
        m.angular_velocity.x += gyr[0]
        m.angular_velocity.y += gyr[1]
        m.angular_velocity.z += gyr[2]

        ts = t + self.a.delay
        m.header.stamp.sec = int(math.floor(ts))
        m.header.stamp.nanosec = int(round((ts - math.floor(ts)) * 1e9)) % 1_000_000_000
        self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vib-acc", type=float, default=0.0)
    ap.add_argument("--vib-gyr", type=float, default=0.0)
    ap.add_argument("--vib-freq", type=float, default=117.0)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--delay", type=float, default=0.0)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Degrade(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
