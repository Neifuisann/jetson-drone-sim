#!/usr/bin/env python3
"""Republish the flight controller's IMU as sensor_msgs/Imu on /fmu_imu, for VIO.

Output frame base_link, axes converted from PX4's body FRD to ROS FLU (x forward, y left, z up),
so at rest linear_acceleration.z = +9.8.

Two sources (--source):

  filtered (default)  /fmu/out/vehicle_angular_velocity + /fmu/out/vehicle_acceleration: the gyro
                      after PX4's notch and low-pass filters (IMU_GYRO_NF*, IMU_GYRO_CUTOFF) and
                      the accel after its low-pass (IMU_ACCEL_CUTOFF), both run on the IMU's full
                      rate (800 Hz+) before anything is thrown away. Needs those two topics in
                      PX4's DDS list (sim/patches/px4-dds-filtered-imu.patch). One message per
                      gyro sample, with the accel interpolated to the gyro's sample time.
  combined            /fmu/out/sensor_combined: the raw samples averaged over each IMU_INTEG_RATE
                      interval (5 ms). That average is a poor anti-alias filter, so prop vibration
                      at 100-250 Hz folds down to 0-100 Hz: on the real drone (Nov 2026 logs)
                      2-4 m/s2 of accel vibration that OpenVINS takes for motion. Kept for
                      comparison; VIO diverges on it at the real vibration level.

The low-pass filters delay both signals by ~6-8 ms (2nd-order Butterworth at 40 / 30 Hz);
OpenVINS estimates the camera-IMU time offset (calib_cam_timeoffset) and absorbs it.

Timestamps: timestamp_sample, in microseconds. With UXRCE_DDS_SYNCT=1 (PX4 default) the DDS client
has already moved it onto the agent's clock, i.e. the Jetson's ROS time, the same clock the
RealSense frames use. In SITL, PX4 runs on simulation time instead, so --offset-from-clock
measures the PX4-to-/clock offset once and removes it.
"""
import argparse
from collections import deque

import rclpy
from px4_msgs.msg import SensorCombined, VehicleAcceleration, VehicleAngularVelocity
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu


class Px4Imu(Node):
    def __init__(self, source, offset_from_clock):
        super().__init__("px4_imu_to_ros")
        self.offset_us = None if offset_from_clock else 0
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        self.pub = self.create_publisher(Imu, "/fmu_imu", 500)
        if source == "combined":
            self.create_subscription(SensorCombined, "/fmu/out/sensor_combined", self.on_combined, qos)
        else:
            self.gyro = deque()  # (t_us, xyz) waiting for an accel sample at or after t_us
            self.acc_prev = None  # (t_us, xyz)
            self.create_subscription(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", self.on_gyro, qos)
            self.create_subscription(VehicleAcceleration, "/fmu/out/vehicle_acceleration", self.on_accel, qos)
            self.n_gyro = self.n_acc = self.n_out = 0
            # wall clock: with use_sim_time a sim-time timer fires at once when /clock first jumps
            self.flow_timer = self.create_timer(10.0, self.check_flow, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"source: {source}")

    def to_ros_us(self, t_us):
        if self.offset_us is None:
            now_us = self.get_clock().now().nanoseconds // 1000
            if now_us == 0:
                return None  # /clock not received yet
            self.offset_us = t_us - now_us
            self.get_logger().info(f"PX4 time - ROS time = {self.offset_us / 1e6:.4f} s (removed from stamps)")
        return t_us - self.offset_us

    def publish(self, t_us, g, a):
        t_us = self.to_ros_us(t_us)
        if t_us is None:
            return
        m = Imu()
        m.header.frame_id = "base_link"
        m.header.stamp.sec = int(t_us // 1_000_000)
        m.header.stamp.nanosec = int(t_us % 1_000_000) * 1000
        # FRD -> FLU
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = float(g[0]), -float(g[1]), -float(g[2])
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = float(a[0]), -float(a[1]), -float(a[2])
        m.orientation_covariance[0] = -1.0  # no orientation in this message
        self.pub.publish(m)

    def on_combined(self, s):
        self.publish(s.timestamp, s.gyro_rad, s.accelerometer_m_s2)

    def on_gyro(self, s):
        self.n_gyro += 1
        self.gyro.append((s.timestamp_sample, tuple(s.xyz)))
        while len(self.gyro) > 100:  # accel stopped arriving
            self.gyro.popleft()

    def on_accel(self, s):
        self.n_acc += 1
        t1, a1 = s.timestamp_sample, tuple(s.xyz)
        prev = self.acc_prev
        self.acc_prev = (t1, a1)
        if prev is None or t1 <= prev[0]:
            return
        t0, a0 = prev
        # Emit every gyro sample up to this accel sample, accel linearly interpolated.
        while self.gyro and self.gyro[0][0] <= t1:
            tg, g = self.gyro.popleft()
            if tg < t0:
                continue  # older than the accel we have (startup / dropped packet)
            w = (tg - t0) / (t1 - t0)
            self.publish(tg, g, [a0[k] + w * (a1[k] - a0[k]) for k in range(3)])
            self.n_out += 1

    def check_flow(self):
        # Once, 10 s (wall clock) after start.
        self.flow_timer.cancel()
        if self.n_gyro == 0 or self.n_acc == 0:
            self.get_logger().warn(
                f"received {self.n_gyro} vehicle_angular_velocity / {self.n_acc} vehicle_acceleration "
                "messages in 10 s: are both in PX4's DDS topic list (sim/patches/px4-dds-filtered-imu.patch)?"
            )
        else:
            self.get_logger().info(f"publishing /fmu_imu, {self.n_out / 10:.0f} Hz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("filtered", "combined"), default="filtered")
    ap.add_argument("--offset-from-clock", action="store_true", help="SITL: align PX4 time to /clock once")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Px4Imu(args.source, args.offset_from_clock)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise  # a real error, not Ctrl-C landing mid-spin
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
