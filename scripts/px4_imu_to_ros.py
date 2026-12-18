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
import math
import os
import struct
import sys
import time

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

_MAX_GYRO_QUEUE = 100
_MAX_ACCEL_DT_US = 100000    # 100 ms max accel interpolation span
_BACKWARD_JUMP_US = 500000   # > 0.5 s backward step = FC reboot / clock reset
_MAX_VALID_US = (1 << 63) - 1
_MAX_STAMP_SEC = 2147483647  # builtin_interfaces/Time int32 sec max
_WARN_INTERVAL_S = 2.0
_SC_REL_INVALID = getattr(SensorCombined, "RELATIVE_TIMESTAMP_INVALID", 2147483647)


def _finite3(x, y, z):
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)


def _valid_raw_us(t_us):
    return isinstance(t_us, int) and not isinstance(t_us, bool) and 0 < t_us <= _MAX_VALID_US


class Px4Imu(Node):
    def __init__(self, source, offset_from_clock):
        super().__init__("px4_imu_to_ros")
        self._offset_from_clock = bool(offset_from_clock)
        self.offset_us = None if self._offset_from_clock else 0
        self._last_gyro_t_us = None
        self._last_raw_t_us = None
        self._last_pub_us = None
        self._last_warn_mono = None
        self.n_gyro = self.n_acc = self.n_out = 0
        self.n_drop_nan = self.n_drop_stamp = self.n_drop_nonmono = 0
        self.n_drop_gap = self.n_drop_cdr = self.n_resets = 0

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
            self.gyro = deque(maxlen=_MAX_GYRO_QUEUE)  # (t_us, gx, gy, gz) waiting for an accel sample at or after t_us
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
            # wall clock: with use_sim_time a sim-time timer fires at once when /clock first jumps
            self.flow_timer = self.create_timer(10.0, self.check_flow, clock=Clock(clock_type=ClockType.STEADY_TIME))
        mode = "raw-CDR" if (self._imu_packer is not None and (
            getattr(self, "_vav_parser", None) is not None or getattr(self, "_sc_parser", None) is not None
        )) else "rclpy"
        self.get_logger().info("source: %s (%s)" % (source, mode))

    def _warn_throttled(self, msg):
        now = time.monotonic()
        if self._last_warn_mono is None or (now - self._last_warn_mono) >= _WARN_INTERVAL_S:
            self._last_warn_mono = now
            self.get_logger().warn(msg)

    def _reset_stream_state(self, tag, back_us):
        if hasattr(self, "gyro"):
            self.gyro.clear()
        self._last_gyro_t_us = None
        if hasattr(self, "acc_prev"):
            self.acc_prev = None
        self._last_raw_t_us = None
        if self._offset_from_clock:
            self.offset_us = None
        else:
            self._last_pub_us = None
        self.n_resets += 1
        self._warn_throttled(
            "%s backward timestamp jump %.3f s (reset #%d): clearing IMU buffers"
            % (tag, back_us / 1e6, self.n_resets)
        )

    def to_ros_us(self, t_us):
        if not _valid_raw_us(t_us):
            return None
        if self.offset_us is None:
            now_us = int(self.get_clock().now().nanoseconds // 1000)
            if now_us <= 0:
                return None  # /clock not received yet
            self.offset_us = t_us - now_us
            self.get_logger().info("PX4 time - ROS time = %.4f s (removed from stamps)" % (self.offset_us / 1e6))
        ros_us = t_us - self.offset_us
        if ros_us < 0 or (ros_us // 1000000) > _MAX_STAMP_SEC:
            return None
        return ros_us

    def publish_xyz(self, t_us, gx, gy, gz, ax, ay, az):
        if not _valid_raw_us(t_us):
            self.n_drop_stamp += 1
            self._warn_throttled("dropping sample with invalid timestamp=%r (total=%d)" % (t_us, self.n_drop_stamp))
            return False
        if not (_finite3(gx, gy, gz) and _finite3(ax, ay, az)):
            self.n_drop_nan += 1
            self._warn_throttled("dropping non-finite IMU sample (total=%d)" % self.n_drop_nan)
            return False
        if self._last_raw_t_us is not None and t_us <= self._last_raw_t_us:
            back_us = self._last_raw_t_us - t_us
            if back_us > _BACKWARD_JUMP_US:
                self.n_resets += 1
                if self._offset_from_clock:
                    self.offset_us = None
                else:
                    self._last_pub_us = None
                self._warn_throttled(
                    "stream backward timestamp jump %.3f s (reset #%d)" % (back_us / 1e6, self.n_resets)
                )
            else:
                self.n_drop_nonmono += 1
                return False

        ros_us = self.to_ros_us(t_us)
        if ros_us is None:
            if self.offset_us is not None:
                self.n_drop_stamp += 1
                self._warn_throttled("dropping IMU sample with out-of-range ROS stamp (total=%d)" % self.n_drop_stamp)
            return False

        if self._last_pub_us is not None and ros_us <= self._last_pub_us:
            pub_back_us = self._last_pub_us - ros_us
            if pub_back_us > _BACKWARD_JUMP_US:
                self.n_resets += 1
                self._warn_throttled(
                    "ROS clock backward jump %.3f s (reset #%d)" % (pub_back_us / 1e6, self.n_resets)
                )
            else:
                self.n_drop_nonmono += 1
                return False

        self._last_raw_t_us = t_us
        self._last_pub_us = ros_us
        sec = int(ros_us // 1000000)
        nsec = int(ros_us % 1000000) * 1000
        # FRD -> FLU
        if self._imu_packer is not None and self._raw_pub_ok:
            try:
                self.pub.publish(self._imu_packer.pack(sec, nsec, gx, -gy, -gz, ax, -ay, -az))
                return True
            except TypeError:
                self._raw_pub_ok = False
                self.get_logger().warn("rclpy pub.publish(bytes) unsupported here; reusing Imu() object")
        m = self._msg
        m.header.stamp.sec = sec
        m.header.stamp.nanosec = nsec
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = float(gx), -float(gy), -float(gz)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = float(ax), -float(ay), -float(az)
        self.pub.publish(m)
        return True

    def publish(self, t_us, g, a):
        return self.publish_xyz(t_us, float(g[0]), float(g[1]), float(g[2]), float(a[0]), float(a[1]), float(a[2]))

    def on_combined(self, s):
        if getattr(s, "accelerometer_timestamp_relative", 0) == _SC_REL_INVALID:
            self.n_drop_nan += 1
            self._warn_throttled("dropping sensor_combined with RELATIVE_TIMESTAMP_INVALID (total=%d)" % self.n_drop_nan)
            return
        if self.publish(int(s.timestamp), s.gyro_rad, s.accelerometer_m_s2):
            self.n_out += 1

    def on_combined_raw(self, raw):
        try:
            ts, gx, gy, gz, ax, ay, az = self._sc_parser.unpack(raw)
        except (ValueError, struct.error) as e:
            self.n_drop_cdr += 1
            self._warn_throttled("dropping malformed sensor_combined CDR (%s; total=%d)" % (e, self.n_drop_cdr))
            return
        if self.publish_xyz(int(ts), gx, gy, gz, ax, ay, az):
            self.n_out += 1

    def _push_gyro(self, t_us, gx, gy, gz):
        self.n_gyro += 1
        t_us = int(t_us)
        if not _valid_raw_us(t_us):
            self.n_drop_stamp += 1
            self._warn_throttled("dropping gyro with invalid timestamp_sample=%r (total=%d)" % (t_us, self.n_drop_stamp))
            return
        if not _finite3(gx, gy, gz):
            self.n_drop_nan += 1
            self._warn_throttled("dropping non-finite gyro sample (total=%d)" % self.n_drop_nan)
            return
        if self._last_gyro_t_us is not None and t_us <= self._last_gyro_t_us:
            back_us = self._last_gyro_t_us - t_us
            if back_us > _BACKWARD_JUMP_US:
                self._reset_stream_state("gyro", back_us)
            else:
                self.n_drop_nonmono += 1
                return
        self._last_gyro_t_us = t_us
        self.gyro.append((t_us, gx, gy, gz))

    def _push_accel(self, t1, a1x, a1y, a1z):
        self.n_acc += 1
        t1 = int(t1)
        if not _valid_raw_us(t1):
            self.n_drop_stamp += 1
            self._warn_throttled("dropping accel with invalid timestamp_sample=%r (total=%d)" % (t1, self.n_drop_stamp))
            return
        if not _finite3(a1x, a1y, a1z):
            self.n_drop_nan += 1
            self._warn_throttled("dropping non-finite accel sample (total=%d)" % self.n_drop_nan)
            return
        prev = self.acc_prev
        if prev is None:
            self.acc_prev = (t1, a1x, a1y, a1z)
            return
        t0, a0x, a0y, a0z = prev
        if t1 <= t0:
            back_us = t0 - t1
            if back_us > _BACKWARD_JUMP_US:
                self._reset_stream_state("accel", back_us)
                self.acc_prev = (t1, a1x, a1y, a1z)
            else:
                self.n_drop_nonmono += 1
            return
        dt_us = t1 - t0
        if dt_us > _MAX_ACCEL_DT_US:
            self.n_drop_gap += 1
            self._warn_throttled(
                "accel gap %.3f s (> %.3f s), skipping interpolation (total=%d)"
                % (dt_us / 1e6, _MAX_ACCEL_DT_US / 1e6, self.n_drop_gap)
            )
            while self.gyro and self.gyro[0][0] < t1:
                self.gyro.popleft()
            self.acc_prev = (t1, a1x, a1y, a1z)
            return
        self.acc_prev = (t1, a1x, a1y, a1z)
        inv_dt = 1.0 / dt_us
        # Emit every gyro sample up to this accel sample, accel linearly interpolated.
        while self.gyro and self.gyro[0][0] <= t1:
            tg, gx, gy, gz = self.gyro.popleft()
            if tg < t0:
                continue  # older than the accel we have (startup / dropped packet)
            w = (tg - t0) * inv_dt
            omw = 1.0 - w
            if self.publish_xyz(tg, gx, gy, gz, omw * a0x + w * a1x, omw * a0y + w * a1y, omw * a0z + w * a1z):
                self.n_out += 1

    def on_gyro(self, s):
        g = s.xyz
        self._push_gyro(s.timestamp_sample, float(g[0]), float(g[1]), float(g[2]))

    def on_gyro_raw(self, raw):
        try:
            _ts, t_s, gx, gy, gz = self._vav_parser.unpack(raw)
        except (ValueError, struct.error) as e:
            self.n_drop_cdr += 1
            self._warn_throttled("dropping malformed gyro CDR (%s; total=%d)" % (e, self.n_drop_cdr))
            return
        self._push_gyro(t_s, gx, gy, gz)

    def on_accel(self, s):
        a = s.xyz
        self._push_accel(s.timestamp_sample, float(a[0]), float(a[1]), float(a[2]))

    def on_accel_raw(self, raw):
        try:
            _ts, t_s, ax, ay, az = self._vac_parser.unpack(raw)
        except (ValueError, struct.error) as e:
            self.n_drop_cdr += 1
            self._warn_throttled("dropping malformed accel CDR (%s; total=%d)" % (e, self.n_drop_cdr))
            return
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
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
