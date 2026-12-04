#!/usr/bin/env python3
"""Offboard pattern flight: arm, climb, fly a square around the take-off point, return, land.

Same ROS 2 (uXRCE-DDS) path as offboard_hover_test.py, but the drone moves sideways, so it
exercises position hold while translating (optical flow in the indoor room) and is something
to watch in the Gazebo window. At each corner it stops, turns to face the next leg, then flies it.

Exit code 0 = flew the whole square, landed and disarmed. Non-zero = failed (reason printed).

Usage (simulation and DDS agent already running):
    source scripts/env.sh && python3 scripts/offboard_pattern_test.py [--alt 1.5] [--side 3.0]

The square is centred on the take-off point, so the drone never gets further than
side * 0.71 m from where it started. In the indoor room the nearest obstacle is about 4 m
from the spawn point: keep --side at 4 or less there.

--route "x,y;x,y;..." flies these points instead of the square (metres from the take-off point,
Gazebo world axes: x east, y north; the EKF's north is the world's +y in the PX4 gz worlds), then
returns to the start. --route room is a 68 m loop around the indoor room's walls, pillars, crate,
partition and table (>= 0.75 m from each, never over the table), for lidar/VIO loop tests.
"""
import argparse
import math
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

RATE_HZ = 20.0
ARRIVE_M = 0.25  # how close to a corner counts as reached
YAW_OK_RAD = math.radians(10)
TURN_MAX_S = 6.0  # stop waiting for a turn after this long and fly the leg anyway
SETTLE_S = 1.0  # pause at each corner before turning


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# indoor room loop (sim/models/indoor_room), world x east / y north from the spawn point
ROUTES = {
    "room": [(2.5, -5.3), (8.7, -5.3), (8.7, 5.5), (5.5, 5.5), (5.5, 3.2), (-3.0, 3.2), (-3.0, 5.5),
             (-8.3, 5.5), (-8.3, -5.3), (-1.0, -5.3)],
}


def parse_route(text):
    if text in ROUTES:
        return ROUTES[text]
    return [tuple(float(v) for v in pt.split(",")) for pt in text.split(";") if pt.strip()]


class PatternTest(Node):
    def __init__(self, alt, side, speed, timeout_s, sim_time=False, route=None):
        # sim_time: run the 20 Hz loop on /clock, so setpoints move at the right speed in worlds
        # slower than real time (indoor_1k runs at about 0.25x)
        super().__init__("offboard_pattern_test", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.alt, self.side, self.speed, self.timeout_s = alt, side, speed, timeout_s
        self.route = route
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
        self.ticks = 0
        self.phase = "wait_px4"
        self.phase_ticks = 0
        self.result = None  # (ok: bool, message: str)

        # Filled in when PX4 is first heard from (the pattern is relative to the take-off point).
        self.waypoints = []  # [(x, y)] in the local NED frame
        self.leg = 0  # index of the waypoint being flown to
        self.leg_from = (0.0, 0.0)
        self.sp_xy = [0.0, 0.0]  # commanded position, moved along the leg at self.speed
        self.sp_vel = [0.0, 0.0]
        self.sp_yaw = 0.0
        self.home = (0.0, 0.0)
        self.z0 = 0.0  # local z on the ground; the commanded height is measured from here

        self.max_cross_track = 0.0
        self.max_alt_err = 0.0
        self.home_err = 0.0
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
        self.phase_ticks = 0

    def plan(self):
        """Square centred on the current position, ending back at the centre."""
        x0, y0 = self.pos.x, self.pos.y
        h = self.side / 2.0
        self.home = (x0, y0)
        self.z0 = self.pos.z
        corners = [(h, -h), (h, h), (-h, h), (-h, -h), (h, -h)]
        if self.route:
            corners = [(wy, wx) for wx, wy in self.route]  # world east/north -> NED north/east
        self.waypoints = [(x0 + dx, y0 + dy) for dx, dy in corners] + [(x0, y0)]
        self.sp_xy = [x0, y0]
        self.sp_yaw = self.pos.heading  # keep the current heading during the climb
        self.leg_from = (x0, y0)

    def cross_track(self):
        """Distance from the vehicle to the leg it is flying (a line segment)."""
        ax, ay = self.leg_from
        bx, by = self.waypoints[self.leg]
        px, py = self.pos.x, self.pos.y
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    def publish_setpoint(self):
        mode = OffboardControlMode()
        mode.position = True
        mode.timestamp = self.now_us()
        self.pub_mode.publish(mode)
        sp = TrajectorySetpoint()
        sp.position = [self.sp_xy[0], self.sp_xy[1], self.z0 - self.alt]  # NED frame: up is negative z
        # Velocity along the leg as feed-forward, so the drone keeps up with the moving setpoint.
        sp.velocity = [self.sp_vel[0], self.sp_vel[1], 0.0]
        sp.yaw = self.sp_yaw
        sp.timestamp = self.now_us()
        self.pub_sp.publish(sp)

    def tick(self):
        self.ticks += 1
        self.phase_ticks += 1
        t = self.ticks / RATE_HZ
        if t > self.timeout_s:
            self.result = (False, f"timed out after {self.timeout_s:.0f}s in phase '{self.phase}'")
            return

        if self.pos is None or self.status is None:
            if self.ticks % int(5 * RATE_HZ) == 0:
                self.get_logger().info("waiting for PX4 topics (is the DDS agent running?)")
            return

        if self.phase == "wait_px4":
            self.plan()
            self.set_phase("arming")

        # Offboard mode needs a continuous setpoint stream (>2 Hz) or PX4 drops out of it.
        if self.phase != "landing":
            self.publish_setpoint()

        alt_now = self.z0 - self.pos.z  # height above the take-off point
        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        flying = self.phase in ("settle", "turn", "move", "home_hold")
        if flying:
            self.max_alt_err = max(self.max_alt_err, abs(alt_now - self.alt))
            if not armed:
                self.result = (False, f"disarmed in the air during '{self.phase}' (leg {self.leg + 1})")
                return
            if not offboard:
                self.result = (False, f"PX4 left offboard mode during '{self.phase}' (leg {self.leg + 1})")
                return

        if self.phase == "arming":
            if armed and offboard:
                self.set_phase("climbing")
            elif self.ticks % int(2 * RATE_HZ) == 0:  # retry every 2 s until preflight checks pass
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        elif self.phase == "climbing":
            if not armed:
                self.result = (False, "disarmed during climb")
            elif abs(alt_now - self.alt) < 0.2:
                self.set_phase("settle")
        elif self.phase == "settle":
            if self.phase_ticks >= SETTLE_S * RATE_HZ:
                wx, wy = self.waypoints[self.leg]
                self.sp_yaw = math.atan2(wy - self.sp_xy[1], wx - self.sp_xy[0])
                self.set_phase("turn")
        elif self.phase == "turn":
            yaw_err = abs(wrap(self.sp_yaw - self.pos.heading))
            if yaw_err < YAW_OK_RAD or self.phase_ticks >= TURN_MAX_S * RATE_HZ:
                self.leg_from = (self.sp_xy[0], self.sp_xy[1])
                self.get_logger().info(f"leg {self.leg + 1}/{len(self.waypoints)}")
                self.set_phase("move")
        elif self.phase == "move":
            wx, wy = self.waypoints[self.leg]
            dx, dy = wx - self.sp_xy[0], wy - self.sp_xy[1]
            dist = math.hypot(dx, dy)
            step = self.speed / RATE_HZ
            if dist > step:
                self.sp_xy[0] += dx / dist * step
                self.sp_xy[1] += dy / dist * step
                self.sp_vel = [dx / dist * self.speed, dy / dist * self.speed]
            else:
                self.sp_xy = [wx, wy]
                self.sp_vel = [0.0, 0.0]
            self.max_cross_track = max(self.max_cross_track, self.cross_track())
            if dist <= step and math.hypot(wx - self.pos.x, wy - self.pos.y) < ARRIVE_M:
                self.leg += 1
                if self.leg < len(self.waypoints):
                    self.set_phase("settle")
                else:
                    self.set_phase("home_hold")
        elif self.phase == "home_hold":
            if self.phase_ticks >= 2.0 * RATE_HZ:
                self.home_err = math.hypot(self.pos.x - self.home[0], self.pos.y - self.home[1])
                self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.set_phase("landing")
        elif self.phase == "landing":
            if not armed:
                self.result = (
                    True,
                    (f"flew the {len(self.route)}-point route" if self.route else f"flew a {self.side:.1f} m square") +
                    f" at {self.alt:.1f} m and {self.speed:.1f} m/s "
                    f"(max {self.max_cross_track:.2f} m off the path, max height error {self.max_alt_err:.2f} m, "
                    f"{self.home_err:.2f} m from the start before landing), landed and disarmed",
                )
            elif self.phase_ticks % int(5 * RATE_HZ) == 0:
                self.get_logger().info(f"landing, altitude {alt_now:.2f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", type=float, default=1.5, help="flight height in metres")
    ap.add_argument("--side", type=float, default=3.0, help="side of the square in metres")
    ap.add_argument("--speed", type=float, default=0.7, help="speed along each leg in m/s")
    ap.add_argument("--timeout", type=float, default=180.0, help="overall time limit in seconds")
    ap.add_argument("--sim-time", action="store_true", help="time the loop on /clock (needed for indoor_1k)")
    ap.add_argument("--route", help='"x,y;x,y;..." (world east, north from take-off) or a name: ' + ", ".join(ROUTES))
    args = ap.parse_args()

    rclpy.init()
    node = PatternTest(args.alt, args.side, args.speed, args.timeout, args.sim_time,
                       parse_route(args.route) if args.route else None)
    while rclpy.ok() and node.result is None:
        rclpy.spin_once(node, timeout_sec=0.2)
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
