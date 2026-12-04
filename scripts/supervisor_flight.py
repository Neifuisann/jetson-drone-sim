#!/usr/bin/env python3
"""Offboard flight profiles for testing pos_supervisor.py vs vio_px4.py vs EV-off in PX4 SITL.

Profiles (--profile):
  faults   (~110 s airborne) hover -> settle -> two Gazebo EntityWrench sideways pushes (32 s East,
           41 s North, 2.5 m/s^2 for 0.8 s) -> 360-deg yaw rotation (50-62 s at 30 deg/s) -> hover
           through corridor/jumps/restart (62-108 s) -> land.
  hover3m  (180 s airborne) steady 3.0-minute hover at 1.5 m -> land, for hover error p50/p95 and
           3-minute drift measurement.

Usage:
  source scripts/env.sh
  python3 scripts/supervisor_flight.py --profile faults --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile hover3m --alt 1.5 --sim-time
"""
import argparse
import math
import os
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kakute_push_test import Pusher, model_mass  # noqa: E402

RATE_HZ = 20.0


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SupervisorFlight(Node):
    def __init__(self, profile, alt, timeout_s, sim_time=True, world="indoor", model="x500_full"):
        super().__init__("supervisor_flight", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.profile = profile
        self.alt = alt
        self.timeout_s = timeout_s
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            self.create_subscription(VehicleLocalPosition, name, self.on_pos, qos)
        for name in ("/fmu/out/vehicle_status", "/fmu/out/vehicle_status_v1"):
            self.create_subscription(VehicleStatus, name, self.on_status, qos)

        self.pusher = None
        self.mass = model_mass(model) or 2.8
        if profile == "faults":
            try:
                p = Pusher(world, "%s_0" % model)
                if p.connected(timeout=8.0):
                    self.pusher = p
                    self.get_logger().info("Gazebo pusher connected (%s_0, mass %.2f kg)" % (model, self.mass))
                else:
                    self.get_logger().warn("Gazebo pusher did not connect; pushes skipped")
            except Exception as exc:
                self.get_logger().warn("Gazebo pusher unavailable: %s" % exc)

        self.pos = None
        self.status = None
        self.ticks = 0
        self.phase = "wait_px4"
        self.t_air0 = None
        self.home = [0.0, 0.0]
        self.z0 = 0.0
        self.yaw0 = 0.0
        self.sp_yaw = 0.0
        self.push_state = 0  # 0=none, 1=push1, 2=push2
        self.result = None
        self.create_timer(1.0 / RATE_HZ, self.tick)

    def on_pos(self, m):
        self.pos = m

    def on_status(self, m):
        self.status = m

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def command(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.command = cmd
        m.param1, m.param2 = float(p1), float(p2)
        m.target_system = m.source_system = 1
        m.target_component = m.source_component = 1
        m.from_external = True
        m.timestamp = self.now_us()
        self.pub_cmd.publish(m)

    def publish_sp(self):
        mode = OffboardControlMode()
        mode.position = True
        mode.timestamp = self.now_us()
        self.pub_mode.publish(mode)
        sp = TrajectorySetpoint()
        sp.position = [self.home[0], self.home[1], self.z0 - self.alt]
        sp.velocity = [0.0, 0.0, 0.0]
        sp.yaw = self.sp_yaw
        sp.timestamp = self.now_us()
        self.pub_sp.publish(sp)

    def tick(self):
        self.ticks += 1
        if self.ticks / RATE_HZ > self.timeout_s:
            if self.pusher:
                self.pusher.clear()
            self.result = (False, "timed out in phase %s" % self.phase)
            return
        if self.pos is None or self.status is None:
            return
        if self.phase == "wait_px4":
            self.home = [float(self.pos.x), float(self.pos.y)]
            self.z0 = float(self.pos.z)
            self.yaw0 = float(self.pos.heading)
            self.sp_yaw = self.yaw0
            self.phase = "arming"
            self.get_logger().info("home=(%.2f, %.2f) z0=%.2f yaw0=%.1f deg" % (
                self.home[0], self.home[1], self.z0, math.degrees(self.yaw0)))

        if self.phase != "landing":
            self.publish_sp()

        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        alt_now = self.z0 - float(self.pos.z)

        if self.phase == "arming":
            if armed and offboard:
                self.phase = "climbing"
                self.get_logger().info("phase -> climbing")
            elif self.ticks % int(2 * RATE_HZ) == 0:
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        elif self.phase == "climbing":
            if not armed:
                self.result = (False, "disarmed during climb")
                return
            if abs(alt_now - self.alt) < 0.25:
                self.t_air0 = self.now_s()
                self.phase = "flying"
                self.get_logger().info("phase -> flying (%s) at t=%.2f s" % (self.profile, self.t_air0))
        elif self.phase == "flying":
            if not armed:
                if self.pusher:
                    self.pusher.clear()
                self.result = (False, "disarmed in air")
                return
            if not offboard:
                if self.pusher:
                    self.pusher.clear()
                self.result = (False, "left offboard in air (nav_state=%d)" % self.status.nav_state)
                return

            elapsed = self.now_s() - self.t_air0
            if self.profile == "hover3m":
                if elapsed >= 180.0:
                    self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.phase = "landing"
                    self.get_logger().info("phase -> landing after %.1f s hover" % elapsed)
            else:
                # faults profile (~110 s airborne)
                # Push 1: 32.0..32.8 s East (+x ENU) at 2.5 m/s^2
                # Push 2: 41.0..41.8 s North (+y ENU) at 2.5 m/s^2
                if self.pusher is not None:
                    if 32.0 <= elapsed < 32.8:
                        if self.push_state != 1:
                            self.pusher.set(2.5 * self.mass, 0.0, 0.0)
                            self.push_state = 1
                            self.get_logger().info("push 1 (East) at %.1f s" % elapsed)
                    elif 41.0 <= elapsed < 41.8:
                        if self.push_state != 2:
                            self.pusher.set(0.0, 2.5 * self.mass, 0.0)
                            self.push_state = 2
                            self.get_logger().info("push 2 (North) at %.1f s" % elapsed)
                    else:
                        if self.push_state != 0:
                            self.pusher.clear()
                            self.push_state = 0
                            self.get_logger().info("push cleared at %.1f s" % elapsed)

                # 360 deg yaw turn from 50.0 to 62.0 s (30 deg/s)
                if 50.0 <= elapsed <= 62.0:
                    frac = (elapsed - 50.0) / 12.0
                    self.sp_yaw = wrap(self.yaw0 + frac * 2.0 * math.pi)
                elif elapsed > 62.0:
                    self.sp_yaw = self.yaw0

                if elapsed >= 110.0:
                    if self.pusher:
                        self.pusher.clear()
                    self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.phase = "landing"
                    self.get_logger().info("phase -> landing after %.1f s" % elapsed)
        elif self.phase == "landing":
            if not armed:
                self.result = (True, "completed profile %s and landed cleanly" % self.profile)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=("faults", "hover3m"), default="faults")
    ap.add_argument("--alt", type=float, default=1.5)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--sim-time", action="store_true")
    a = ap.parse_args()

    rclpy.init()
    node = SupervisorFlight(a.profile, a.alt, a.timeout, a.sim_time)
    while rclpy.ok() and node.result is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
