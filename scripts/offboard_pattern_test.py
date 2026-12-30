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
A route ending in ";stay" is one way: it lands at the last point. The straight way back may lead through walls
(world indoor_long).
--nav hands the route to the planner of the drone (real/jetson/mission_nav.py) with the simulated lidar, as offboard_node.py
does on the Jetson: it steers round what the lidar sees. Without it the points are flown blind, straight through walls.
--exec URL leaves the flying to real/jetson/offboard_node.py: this script only plays the pilot. It takes off, changes to Position mode with
centred sticks, sends the route as a mission over HTTP as the console does, and waits for the landing (--rth: the mission ends with rth).
With --exec, environment: ROUTE_MAP=<name> = the points are x,y in that saved lidar map; ROUTE_THEN="x,y;..." = after the landing arm again and fly these.
--rth (with --nav) then flies back to take-off with rth.py along the breadcrumbs, as an RTH on the drone does.
"""
import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from px4_msgs.msg import (
    ManualControlSetpoint,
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
        for name in sorted({"/fmu/out/vehicle_status", "/fmu/out/vehicle_status_v1",  # v1.17; v1.18 is _v4
                            "/fmu/out/vehicle_status_v%d" % getattr(VehicleStatus, "MESSAGE_VERSION", 1)}):
            self.create_subscription(VehicleStatus, name, self.on_status, qos)

        self.pos = None
        self.status = None
        self.ticks = 0
        self.phase = "wait_px4"
        self.phase_ticks = 0
        self.result = None  # (ok: bool, message: str)

        # Filled in when PX4 is first heard from (the pattern is relative to the take-off point).
        self.waypoints = []  # [(x, y)] in the local NED frame
        self.one_way = self.use_nav = self.use_rth = self.going_home = False
        self.nav = self.vel = self.exec_url = self.pub_rc = self.exec_last = None
        self.exec_stuck, self.exec_near, self.exec_first = 0, 1e9, False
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

    def start_nav(self):
        """The points go to MissionNav, which answers with a velocity 20 times a second."""
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path[:0] = [os.path.join(here, "..", "real", d) for d in ("jetson", "loopclose")]
        import mission_nav
        import obstacle_px4
        import offboard_exec
        from sensor_msgs.msg import LaserScan
        self.lidar_bins, self.scan, self.nav_i, self.vel, self.nav_seen = obstacle_px4.lidar_bins, None, 0, None, (-1, 0)
        m = {"name": "route", "frame": "local_ned", "geofence": {"radius_m": 50.0, "max_agl_m": 4.0},
             "defaults": {"speed_ms": self.speed, "accept_radius_m": 0.5, "timeout_s": 600},
             "tasks": [{"type": "goto", "n": n, "e": e, "agl": self.alt} for n, e in self.waypoints]}
        self.nav = mission_nav.MissionNav(m)
        self.trail, self.rth_factory = offboard_exec.BreadcrumbTrail(), offboard_exec.default_rth_factory
        self.trail.reset({"n": self.home0[0], "e": self.home0[1], "valid": True})

        def on_scan(msg):
            # Gazebo draws the scan as four 90 deg pictures; the beams on the seams report things that are not there in 7-19 %
            # of scans, always at the same angle to the drone (sealed off a corridor, 2026-12-23). The S2 has no seams.
            if len(msg.ranges) == 360:
                for i in (45, 135, 225, 315):
                    msg.ranges[i] = msg.ranges[i - 1]
            self.scan, self.nav_i = msg, self.nav_i + 1
        self.create_subscription(LaserScan, "/scan", on_scan, QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))

    def nav_tick(self, alt_now):
        p, s = self.pos, self.scan
        if s is None:
            return
        if self.nav_i != self.nav_seen[0]:
            self.nav_seen = (self.nav_i, self.ticks)
        fresh = self.ticks - self.nav_seen[1] < 0.5 * RATE_HZ
        bins = self.lidar_bins(s.ranges, s.angle_min, s.angle_increment, 0.0, 0.0, max(0.3, alt_now), kth=3)
        if not self.going_home:
            self.trail.maybe_record(p.x, p.y, bins)
        home = {"n": self.home0[0], "e": self.home0[1], "d": self.z0, "yaw": 0.0, "valid": True}
        q = self.nav.step_exec({
            "t": self.ticks / RATE_HZ, "dt": 1.0 / RATE_HZ, "pos_ned": (p.x, p.y, p.z), "vel_ned": (p.vx, p.vy, p.vz),
            "yaw": p.heading, "h": alt_now, "h_valid": True, "bins": bins, "bins_fresh": fresh, "vio_required": False,
            "home": home, "perception_fed": False,
            "breadcrumbs": self.trail.as_list(), "fresh": True, "overhead_clear": False})
        for e in q.get("events") or []:
            self.get_logger().info("nav at n %.1f e %.1f: %s" % (p.x, p.y, e))
        self.vel = (q["vn"], q["ve"], q["vd"], q["yaw_rate"]) if q["mode"] == "vel_ned" else (0.0, 0.0, 0.0, 0.0)
        if self.use_rth and q.get("done") and not self.going_home:
            self.get_logger().info("nav: at the last point, %d breadcrumbs, going home with rth.py" % len(self.trail.points))
            self.nav = self.rth_factory(home, self.trail.as_list(), self.alt)
            self.going_home, self.home, self.vel = True, self.home0, (0.0, 0.0, 0.0, 0.0)
        elif q.get("done") or (self.going_home and q["mode"] == "land"):
            self.vel, self.sp_xy, self.sp_vel, self.sp_yaw = None, [p.x, p.y], [0.0, 0.0], p.heading
            self.set_phase("home_hold")
        elif q.get("request_rth") or q.get("request_hold") or q.get("request_land") or (self.going_home and q["mode"] == "hold"):
            self.result = (False, "planner gave up: %s" % q.get("reason"))

    def http(self, path, body=None):
        req = urllib.request.Request(self.exec_url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3.0) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())
        except OSError as e:
            return 0, {"msg": str(e)}

    def pilot_sticks(self):
        if self.pub_rc is None:
            v = int(getattr(ManualControlSetpoint, "MESSAGE_VERSION", 0) or 0)
            self.pub_rc = self.create_publisher(ManualControlSetpoint, "/fmu/in/manual_control_input" + ("_v%d" % v if v else ""), 1)
        m = ManualControlSetpoint()
        m.timestamp = m.timestamp_sample = self.now_us()
        m.valid, m.data_source = True, ManualControlSetpoint.SOURCE_MAVLINK_0
        self.pub_rc.publish(m)

    def exec_tick(self):
        """The pilot's part once in the air: Position mode, start the mission, then hands off and watch."""
        ns, once = self.status.nav_state, self.phase_ticks % int(RATE_HZ) == 0
        if self.phase == "exec_posctl":
            if ns == VehicleStatus.NAVIGATION_STATE_POSCTL and self.phase_ticks > 4 * RATE_HZ:
                self.set_phase("exec_start")
            elif once and ns != VehicleStatus.NAVIGATION_STATE_POSCTL:
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 3)
        elif self.phase == "exec_ground":
            if self.phase_ticks > 5 * RATE_HZ:
                self.plan()
                self.set_phase("arming")
        elif self.phase == "exec_start" and once:
            tasks = [{"type": "goto", "n": n - self.home0[0], "e": e - self.home0[1], "agl": self.alt} for n, e in self.waypoints]
            m = {"name": "route", "frame": "home_ned", "geofence": {"radius_m": 100.0},
                 "defaults": {"speed_ms": self.speed, "accept_radius_m": 0.5, "timeout_s": 600},
                 "tasks": tasks + [{"type": "rth", "height_m": self.alt} if self.use_rth else {"type": "land"}]}
            if os.environ.get("ROUTE_MAP"):         # the --route points are x,y in this saved lidar map, not metres from take-off
                m.update(frame="map", map=os.environ["ROUTE_MAP"])
                m["tasks"][:len(tasks)] = [{"type": "goto", "x": x, "y": y, "agl": self.alt} for x, y in self.route]
                self.waypoints = [(x, -y) for x, y in self.route]            # about where they are for the EKF, to tell reached or not
            code, r = self.http("/mission/start", {"mission": m})
            self.get_logger().info("mission/start -> %s %s" % (code, r.get("msg")))
            if code == 200:
                self.set_phase("exec_fly")
            elif self.phase_ticks > 30 * RATE_HZ:
                self.result = (False, "mission not accepted: %s" % r.get("msg"))
        elif self.phase == "exec_fly":
            # a round trip starts at its last waypoint: that counts only once the first one was reached (a flight that got lost at 60 m passed, 2026-12-24)
            self.exec_first = self.exec_first or math.hypot(self.pos.x - self.waypoints[0][0], self.pos.y - self.waypoints[0][1]) < 2.0
            if self.exec_first:
                self.exec_near = min(self.exec_near, math.hypot(self.pos.x - self.waypoints[-1][0], self.pos.y - self.waypoints[-1][1]))
            if self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                # accept radius 0.5 m + the 1.5 m a waypoint inside a wall may move; an early return is a failure
                then = os.environ.pop("ROUTE_THEN", "") if self.exec_near < 2.0 else ""
                if then:                           # a second flight from where it landed: "x,y;..." like --route
                    self.get_logger().info("landed %.2f m from the last waypoint, next flight in 5 s: %s" % (self.exec_near, then))
                    self.route, self.exec_first, self.exec_near = parse_route(then), False, 1e9
                    self.set_phase("exec_ground")
                    return
                self.result = (self.exec_near < 2.0, "mission flown by offboard_node.py, came to %.2f m from the last waypoint, landed and disarmed %.2f m from take-off (EKF)" % (
                    self.exec_near, math.hypot(self.pos.x - self.home0[0], self.pos.y - self.home0[1])))
            elif once:
                r = self.http("/status")[1]
                s = "%s, nav_state %d, %s" % (r.get("state"), ns, r.get("last_reason") or r.get("reason"))
                if s != self.exec_last:
                    self.get_logger().info("at n %.1f e %.1f: %s" % (self.pos.x, self.pos.y, s))
                    self.exec_last = s
                if r.get("state") in ("HOLDING", "FAULT", "CANCELLED"):
                    self.exec_stuck += 1
                    if self.exec_stuck > 30:
                        self.result = (False, "offboard_node.py stopped for 30 s: %s" % s)
                else:
                    self.exec_stuck = 0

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
        self.home = self.home0 = (x0, y0)
        self.z0 = self.pos.z
        corners = [(h, -h), (h, h), (-h, h), (-h, -h), (h, -h)]
        if self.route:
            corners = [(wy, wx) for wx, wy in self.route]  # world east/north -> NED north/east
        self.waypoints = [(x0 + dx, y0 + dy) for dx, dy in corners] + ([] if self.one_way else [(x0, y0)])
        if self.one_way:
            self.home = self.waypoints[-1]  # where home_hold measures the arrival
        self.sp_xy = [x0, y0]
        self.sp_yaw = self.pos.heading  # keep the current heading during the climb
        self.leg_from = (x0, y0)
        if self.use_nav:
            self.start_nav()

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
        mode.position = self.vel is None
        mode.velocity = self.vel is not None
        mode.timestamp = self.now_us()
        self.pub_mode.publish(mode)
        sp = TrajectorySetpoint()
        sp.position = [self.sp_xy[0], self.sp_xy[1], self.z0 - self.alt]  # NED frame: up is negative z
        # Velocity along the leg as feed-forward, so the drone keeps up with the moving setpoint.
        sp.velocity = [self.sp_vel[0], self.sp_vel[1], 0.0]
        sp.yaw = self.sp_yaw
        if self.vel is not None:   # --nav: velocity only, like offboard_exec.py
            sp.position, sp.velocity = [math.nan] * 3, [float(v) for v in self.vel[:3]]
            sp.yaw, sp.yawspeed = math.nan, float(self.vel[3])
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

        if self.exec_url:
            self.pilot_sticks()
            if self.phase.startswith("exec"):
                if self.phase == "exec_posctl":   # keep Offboard alive until Position mode is in
                    self.publish_setpoint()
                return self.exec_tick()

        # Offboard mode needs a continuous setpoint stream (>2 Hz) or PX4 drops out of it.
        if self.phase != "landing":
            self.publish_setpoint()

        alt_now = self.z0 - self.pos.z  # height above the take-off point
        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        flying = self.phase in ("nav", "settle", "turn", "move", "home_hold")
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
                self.set_phase("exec_posctl" if self.exec_url else "nav" if self.nav else "settle")
        elif self.phase == "nav":
            self.nav_tick(alt_now)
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
    ap.add_argument("--nav", action="store_true", help="fly the points with the planner of the drone and the lidar")
    ap.add_argument("--rth", action="store_true", help="with --nav: then fly home with rth.py")
    ap.add_argument("--exec", help="URL of offboard_node.py, which flies the route; this script is the pilot")
    args = ap.parse_args()

    rclpy.init()
    one_way = bool(args.route) and args.route.endswith(";stay")
    if one_way:
        args.route = args.route[:-len(";stay")]
    node = PatternTest(args.alt, args.side, args.speed, args.timeout, args.sim_time,
                       parse_route(args.route) if args.route else None)
    node.one_way, node.use_nav, node.use_rth = one_way, args.nav, args.rth
    node.exec_url = getattr(args, "exec")
    while rclpy.ok() and node.result is None:
        rclpy.spin_once(node, timeout_sec=0.2)
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
