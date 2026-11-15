#!/usr/bin/env python3
"""Offboard smoke test: arm, climb to a hover, hold, land.

Talks to PX4 over ROS 2 (uXRCE-DDS), the same path the Jetson will use on the real drone.
Exit code 0 = took off, held altitude, landed and disarmed. Non-zero = failed (reason printed).

Usage (simulation and DDS agent already running):
    source scripts/env.sh && python3 scripts/offboard_hover_test.py [--alt 3.0]
"""
import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)

RATE_HZ = 10.0


class HoverTest(Node):
    def __init__(self, alt: float, hold_s: float, timeout_s: float):
        super().__init__("offboard_hover_test")
        self.alt, self.hold_s, self.timeout_s = alt, hold_s, timeout_s
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        # PX4 appends _v<N> to a topic when its message version is > 0; listen on both spellings.
        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            self.create_subscription(VehicleLocalPosition, name, self.on_pos, qos)
        for name in ("/fmu/out/vehicle_status", "/fmu/out/vehicle_status_v1"):
            self.create_subscription(VehicleStatus, name, self.on_status, qos)

        self.pos = None
        self.status = None
        # Local position on the ground. The hover point is straight above it: PX4's local frame is
        # not guaranteed to have its origin (or z = 0) where the drone is standing.
        self.start = None
        self.ticks = 0
        self.phase = "wait_px4"
        self.hold_ticks = 0
        self.max_alt = 0.0
        self.max_xy_err = 0.0
        self.result = None  # (ok: bool, message: str)
        self.create_timer(1.0 / RATE_HZ, self.tick)

    def on_pos(self, msg):
        self.pos = msg

    def on_status(self, msg):
        self.status = msg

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

    def set_phase(self, phase):
        self.get_logger().info(f"phase: {self.phase} -> {phase}")
        self.phase = phase

    def tick(self):
        self.ticks += 1
        t = self.ticks / RATE_HZ
        if t > self.timeout_s:
            self.result = (False, f"timed out after {self.timeout_s:.0f}s in phase '{self.phase}'")
            return

        # Offboard mode needs a continuous setpoint stream (>2 Hz) or PX4 drops out of it.
        if self.phase != "landing" and self.start is not None:
            mode = OffboardControlMode()
            mode.position = True
            mode.timestamp = self.now_us()
            self.pub_mode.publish(mode)
            sp = TrajectorySetpoint()
            sp.position = [self.start[0], self.start[1], self.start[2] - self.alt]  # NED frame: up is negative z
            sp.yaw = 0.0
            sp.timestamp = self.now_us()
            self.pub_sp.publish(sp)

        if self.pos is None or self.status is None:
            if self.ticks % 50 == 0:
                self.get_logger().info("waiting for PX4 topics (is the DDS agent running?)")
            return
        if self.start is None:
            self.start = (self.pos.x, self.pos.y, self.pos.z)
            return

        alt_now = self.start[2] - self.pos.z  # height above the take-off point
        self.max_alt = max(self.max_alt, alt_now)
        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

        if self.phase == "wait_px4":
            self.set_phase("arming")
        elif self.phase == "arming":
            if armed and offboard:
                self.set_phase("climbing")
            elif self.ticks % 20 == 0:  # retry every 2 s until preflight checks pass
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        elif self.phase == "climbing":
            if not armed:
                self.result = (False, "disarmed during climb")
            elif abs(alt_now - self.alt) < 0.3:
                self.set_phase("holding")
        elif self.phase == "holding":
            self.hold_ticks += 1
            self.max_xy_err = max(self.max_xy_err, ((self.pos.x - self.start[0]) ** 2 + (self.pos.y - self.start[1]) ** 2) ** 0.5)
            if abs(alt_now - self.alt) > 0.5:
                self.result = (False, f"altitude drifted to {alt_now:.2f} m while holding {self.alt:.2f} m")
            elif self.hold_ticks >= self.hold_s * RATE_HZ:
                self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.set_phase("landing")
        elif self.phase == "landing":
            if not armed:
                self.result = (
                    True,
                    f"hovered at {self.alt:.1f} m for {self.hold_s:.0f}s "
                    f"(peak {self.max_alt:.2f} m, max horizontal drift {self.max_xy_err:.2f} m), landed and disarmed",
                )
            elif self.ticks % 50 == 0:
                self.get_logger().info(f"landing, altitude {alt_now:.2f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", type=float, default=3.0, help="hover height in metres")
    ap.add_argument("--hold", type=float, default=8.0, help="seconds to hold the hover")
    ap.add_argument("--timeout", type=float, default=120.0, help="overall time limit in seconds")
    args = ap.parse_args()

    rclpy.init()
    node = HoverTest(args.alt, args.hold, args.timeout)
    while rclpy.ok() and node.result is None:
        rclpy.spin_once(node, timeout_sec=0.2)
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
