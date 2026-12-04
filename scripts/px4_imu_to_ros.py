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
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "real", "jetson")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rclpy
from px4_msgs.msg import SensorCombined, VehicleAcceleration, VehicleAngularVelocity
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

try:
    from px4_cdr import AccelerationParser, AngularVelocityParser, ImuPacker, SensorCombinedParser
except Exception:
    AccelerationParser = AngularVelocityParser = ImuPacker = SensorCombinedParser = None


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
        # Fast raw-CDR path: avoids ~350-500 Hz Python message deserialization + serialization on the Nano
        # (cut px4_imu_to_ros.py from ~68 % of a Nano core). Self-verifies offsets once at startup.
        self._imu_packer = None
        self._raw_pub_ok = True
        self._msg = Imu()
        self._msg.header.frame_id = "base_link"
        self._msg.orientation_covariance[0] = -1.0
        if ImuPacker is not None:
            try:
                self._imu_packer = ImuPacker("base_link")
            except Exception as e:
                self.get_logger().warn("ImuPacker disabled (%s), using object publish" % e)

        if source == "combined":
            self._sc_parser = None
            if SensorCombinedParser is not None:
                try:
                    self._sc_parser = SensorCombinedParser(SensorCombined)
                except Exception as e:
                    self.get_logger().warn("SensorCombined raw CDR disabled (%s)" % e)
            if self._sc_parser is not None:
                self.create_subscription(SensorCombined, "/fmu/out/sensor_combined", self.on_combined_raw, qos, raw=True)
            else:
                self.create_subscription(SensorCombined, "/fmu/out/sensor_combined", self.on_combined, qos)
        else:
            self.gyro = deque()  # (t_us, gx, gy, gz) waiting for an accel sample at or after t_us
            self.acc_prev = None  # (t_us, ax, ay, az)
            self._vav_parser = self._vac_parser = None
            if AngularVelocityParser is not None and AccelerationParser is not None:
                try:
                    self._vav_parser = AngularVelocityParser(VehicleAngularVelocity)
                    self._vac_parser = AccelerationParser(VehicleAcceleration)
                except Exception as e:
                    self.get_logger().warn("IMU raw CDR disabled (%s)" % e)
                    self._vav_parser = self._vac_parser = None
            if self._vav_parser is not None:
                self.create_subscription(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity",
                                         self.on_gyro_raw, qos, raw=True)
                self.create_subscription(VehicleAcceleration, "/fmu/out/vehicle_acceleration",
                                         self.on_accel_raw, qos, raw=True)
            else:
                self.create_subscription(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", self.on_gyro, qos)
                self.create_subscription(VehicleAcceleration, "/fmu/out/vehicle_acceleration", self.on_accel, qos)
            self.n_gyro = self.n_acc = self.n_out = 0
            # wall clock: with use_sim_time a sim-time timer fires at once when /clock first jumps
            self.flow_timer = self.create_timer(10.0, self.check_flow, clock=Clock(clock_type=ClockType.STEADY_TIME))
        mode = "raw-CDR" if (self._imu_packer is not None and (
            getattr(self, "_vav_parser", None) is not None or getattr(self, "_sc_parser", None) is not None
        )) else "rclpy"
        self.get_logger().info("source: %s (%s)" % (source, mode))

    def to_ros_us(self, t_us):
        if self.offset_us is None:
            now_us = self.get_clock().now().nanoseconds // 1000
            if now_us == 0:
                return None  # /clock not received yet
            self.offset_us = t_us - now_us
            self.get_logger().info("PX4 time - ROS time = %.4f s (removed from stamps)" % (self.offset_us / 1e6))
        return t_us - self.offset_us

    def publish_xyz(self, t_us, gx, gy, gz, ax, ay, az):
        t_us = self.to_ros_us(t_us)
        if t_us is None:
            return
        sec = int(t_us // 1000000)
        nsec = int(t_us % 1000000) * 1000
        # FRD -> FLU
        if self._imu_packer is not None and self._raw_pub_ok:
            try:
                self.pub.publish(self._imu_packer.pack(sec, nsec, gx, -gy, -gz, ax, -ay, -az))
                return
            except TypeError:
                self._raw_pub_ok = False
                self.get_logger().warn("rclpy pub.publish(bytes) unsupported here; reusing Imu() object")
        m = self._msg
        m.header.stamp.sec = sec
        m.header.stamp.nanosec = nsec
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = float(gx), -float(gy), -float(gz)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = float(ax), -float(ay), -float(az)
        self.pub.publish(m)

    def publish(self, t_us, g, a):
        self.publish_xyz(t_us, float(g[0]), float(g[1]), float(g[2]), float(a[0]), float(a[1]), float(a[2]))

    def on_combined(self, s):
        self.publish(s.timestamp, s.gyro_rad, s.accelerometer_m_s2)

    def on_combined_raw(self, raw):
        ts, gx, gy, gz, ax, ay, az = self._sc_parser.unpack(raw)
        self.publish_xyz(ts, gx, gy, gz, ax, ay, az)

    def _push_gyro(self, t_us, gx, gy, gz):
        self.n_gyro += 1
        self.gyro.append((t_us, gx, gy, gz))
        while len(self.gyro) > 100:  # accel stopped arriving
            self.gyro.popleft()

    def _push_accel(self, t1, a1x, a1y, a1z):
        self.n_acc += 1
        prev = self.acc_prev
        self.acc_prev = (t1, a1x, a1y, a1z)
        if prev is None or t1 <= prev[0]:
            return
        t0, a0x, a0y, a0z = prev
        inv_dt = 1.0 / (t1 - t0)
        dax, day, daz = a1x - a0x, a1y - a0y, a1z - a0z
        # Emit every gyro sample up to this accel sample, accel linearly interpolated.
        while self.gyro and self.gyro[0][0] <= t1:
            tg, gx, gy, gz = self.gyro.popleft()
            if tg < t0:
                continue  # older than the accel we have (startup / dropped packet)
            w = (tg - t0) * inv_dt
            self.publish_xyz(tg, gx, gy, gz, a0x + w * dax, a0y + w * day, a0z + w * daz)
            self.n_out += 1

    def on_gyro(self, s):
        g = s.xyz
        self._push_gyro(s.timestamp_sample, float(g[0]), float(g[1]), float(g[2]))

    def on_gyro_raw(self, raw):
        _ts, t_s, gx, gy, gz = self._vav_parser.unpack(raw)
        self._push_gyro(t_s, gx, gy, gz)

    def on_accel(self, s):
        a = s.xyz
        self._push_accel(s.timestamp_sample, float(a[0]), float(a[1]), float(a[2]))

    def on_accel_raw(self, raw):
        _ts, t_s, ax, ay, az = self._vac_parser.unpack(raw)
        self._push_accel(t_s, ax, ay, az)

    def check_flow(self):
        # Once, 10 s (wall clock) after start.
        self.flow_timer.cancel()
        if self.n_gyro == 0 or self.n_acc == 0:
            self.get_logger().warn(
                "received %d vehicle_angular_velocity / %d vehicle_acceleration "
                "messages in 10 s: are both in PX4's DDS topic list (sim/patches/px4-dds-filtered-imu.patch)?"
                % (self.n_gyro, self.n_acc)
            )
        else:
            self.get_logger().info("publishing /fmu_imu, %.0f Hz" % (self.n_out / 10.0))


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
