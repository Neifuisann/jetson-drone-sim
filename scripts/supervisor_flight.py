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
  python3 scripts/supervisor_flight.py --profile faults --duration 125 --wind "15-45:1.5:45" --gusts "68-100:0.9-2.2:1.5"
"""
import argparse
import math
import os
import sys

import numpy as np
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


def _smooth_cos(u):
    return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))


def parse_wind(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, acc, deg = part.split(":")
        a, b = win.split("-", 1)
        out.append((float(a), float(b), float(acc), float(deg)))
    return out


def parse_gusts(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        a, b = toks[0].split("-", 1)
        lo, hi = toks[1].split("-", 1)
        step_s = float(toks[2]) if len(toks) > 2 and toks[2] else 1.5
        deg = float(toks[3]) if len(toks) > 3 and toks[3] else None
        out.append((float(a), float(b), float(lo), float(hi), max(0.2, step_s), deg))
    return out


def parse_pushes(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        t_s, dur_s, acc, deg = part.split(":")
        out.append((float(t_s), float(t_s) + float(dur_s), float(acc), float(deg)))
    return out


def parse_yaw_turns(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, deg = part.split(":", 1)
        a, b = win.split("-", 1)
        out.append((float(a), float(b), math.radians(float(deg))))
    return out


def parse_waypoints(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        t_s, xy = part.split(":", 1)
        dn, de = xy.split(",", 1)
        out.append((float(t_s), float(dn), float(de)))
    return sorted(out, key=lambda x: x[0])


class SupervisorFlight(Node):
    def __init__(self, profile, alt, timeout_s, sim_time=True, world="indoor", model="x500_full",
                 duration=None, wind="", gusts="", pushes=None, yaw_turns=None, waypoints="", wp_speed=0.6,
                 wind_ramp_s=0.8, gust_ramp_s=0.6):
        super().__init__("supervisor_flight", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.profile = profile
        self.alt = alt
        self.timeout_s = timeout_s
        if duration is not None:
            self.duration_s = float(duration)
        else:
            self.duration_s = 180.0 if profile == "hover3m" else 110.0
        self.wind_specs = parse_wind(wind)
        self.gust_specs = parse_gusts(gusts)
        if pushes is None:
            pushes = "32.0:0.8:2.5:90,41.0:0.8:2.5:0" if profile == "faults" else ""
        self.push_specs = parse_pushes(pushes)
        if yaw_turns is None:
            yaw_turns = "50-62:360" if profile == "faults" else ""
        self.yaw_turn_specs = parse_yaw_turns(yaw_turns)
        self.waypoints = parse_waypoints(waypoints)
        self.wp_speed = float(wp_speed)
        self.wind_ramp_s = max(0.0, float(wind_ramp_s))
        self.gust_ramp_s = max(0.0, float(gust_ramp_s))
        self.gust_rng = np.random.default_rng(42)
        self._gust_cache = {}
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
        need_pusher = (profile == "faults" or bool(self.wind_specs) or bool(self.gust_specs) or bool(self.push_specs))
        if need_pusher:
            try:
                p = Pusher(world, "%s_0" % model)
                if p.connected(timeout=8.0):
                    self.pusher = p
                    self.get_logger().info("Gazebo pusher connected (%s_0 in %s, mass %.2f kg)" % (model, world, self.mass))
                else:
                    self.get_logger().warn("Gazebo pusher did not connect; pushes/wind skipped")
            except Exception as exc:
                self.get_logger().warn("Gazebo pusher unavailable: %s" % exc)

        self.pos = None
        self.status = None
        self.ticks = 0
        self.phase = "wait_px4"
        self.t_air0 = None
        self.home = [0.0, 0.0]
        self.sp_xy = [0.0, 0.0]
        self.z0 = 0.0
        self.yaw0 = 0.0
        self.sp_yaw = 0.0
        self.active_wrench = (0.0, 0.0)
        self.last_logged_force = ""
        self.result = None
        self.create_timer(1.0 / RATE_HZ, self.tick)

    def clear_pusher(self):
        if self.pusher is not None:
            try:
                self.pusher.clear()
            except Exception:
                pass
        self.active_wrench = (0.0, 0.0)

    def set_wrench(self, fx_enu, fy_enu, label=""):
        if self.pusher is None:
            return
        if abs(fx_enu) < 1e-4 and abs(fy_enu) < 1e-4:
            if abs(self.active_wrench[0]) >= 1e-4 or abs(self.active_wrench[1]) >= 1e-4:
                self.pusher.clear()
                self.active_wrench = (0.0, 0.0)
                self.get_logger().info("wrench cleared (%s)" % label)
            return
        # ApplyLinkWrench /wrench/persistent appends wrenches rather than replacing,
        # and /wrench/clear runs after /wrench/persistent in the same step; send deltas.
        dfx = fx_enu - self.active_wrench[0]
        dfy = fy_enu - self.active_wrench[1]
        if abs(dfx) > 1e-3 or abs(dfy) > 1e-3:
            self.pusher.set(dfx, dfy, 0.0)
            self.active_wrench = (self.active_wrench[0] + dfx, self.active_wrench[1] + dfy)
            if label and label != self.last_logged_force:
                self.last_logged_force = label
                self.get_logger().info("wrench %s: (%.2f, %.2f) N" % (label, fx_enu, fy_enu))

    def _gust_vec(self, idx, step_idx, lo, hi, deg):
        key = (idx, step_idx)
        if key not in self._gust_cache:
            # Deterministic cyclic + jittered gust magnitude across [lo, hi]
            g_acc = lo + (hi - lo) * float(self.gust_rng.random())
            g_deg = deg if deg is not None else float((step_idx * 55 + 30) % 360)
            self._gust_cache[key] = (g_acc, g_deg)
        g_acc, g_deg = self._gust_cache[key]
        rad = math.radians(g_deg)
        return g_acc * self.mass * math.sin(rad), g_acc * self.mass * math.cos(rad), g_acc, g_deg

    def desired_wrench(self, elapsed):
        """Return (fx_enu, fy_enu, label) from pushes, sustained wind, and gusts."""
        fx, fy = 0.0, 0.0
        labels = []
        for idx, (a, b, acc, deg) in enumerate(self.push_specs):
            if a <= elapsed < b:
                rad = math.radians(deg)
                fx += acc * self.mass * math.sin(rad)
                fy += acc * self.mass * math.cos(rad)
                labels.append("push%d@%.0fdeg" % (idx + 1, deg))
        for idx, (a, b, acc, deg) in enumerate(self.wind_specs):
            if a <= elapsed < b:
                r = min(self.wind_ramp_s, 0.4 * max(b - a, 1e-6))
                if r > 1e-6:
                    if elapsed < a + r:
                        w_scale = _smooth_cos((elapsed - a) / r)
                    elif elapsed > b - r:
                        w_scale = _smooth_cos((b - elapsed) / r)
                    else:
                        w_scale = 1.0
                else:
                    w_scale = 1.0
                rad = math.radians(deg)
                fx += acc * self.mass * w_scale * math.sin(rad)
                fy += acc * self.mass * w_scale * math.cos(rad)
                labels.append("wind%d(%.2fm/s2@%.0fdeg)" % (idx + 1, acc, deg))
        for idx, (a, b, lo, hi, step_s, deg) in enumerate(self.gust_specs):
            if a <= elapsed < b:
                rg = min(self.gust_ramp_s, 0.4 * step_s, 0.4 * max(b - a, 1e-6))
                step_idx = int((elapsed - a) / step_s)
                dt_step = elapsed - (a + step_idx * step_s)
                fx1, fy1, g_acc, g_deg = self._gust_vec(idx, step_idx, lo, hi, deg)
                if rg > 1e-6 and dt_step < rg:
                    u = _smooth_cos(dt_step / rg)
                    if step_idx == 0:
                        fx0, fy0 = 0.0, 0.0
                    else:
                        fx0, fy0, _, _ = self._gust_vec(idx, step_idx - 1, lo, hi, deg)
                    gx = fx0 + u * (fx1 - fx0)
                    gy = fy0 + u * (fy1 - fy0)
                else:
                    gx, gy = fx1, fy1
                if rg > 1e-6 and elapsed > b - rg:
                    tail = _smooth_cos((b - elapsed) / rg)
                    gx *= tail
                    gy *= tail
                fx += gx
                fy += gy
                labels.append("gust%d.%d(%.2fm/s2@%.0fdeg)" % (idx + 1, step_idx, g_acc, g_deg))
        return fx, fy, "+".join(labels) if labels else "none"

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
        sp.position = [self.sp_xy[0], self.sp_xy[1], self.z0 - self.alt]
        sp.velocity = [0.0, 0.0, 0.0]
        sp.yaw = self.sp_yaw
        sp.timestamp = self.now_us()
        self.pub_sp.publish(sp)

    def tick(self):
        self.ticks += 1
        if self.ticks / RATE_HZ > self.timeout_s:
            self.clear_pusher()
            self.result = (False, "timed out in phase %s" % self.phase)
            return
        if self.pos is None or self.status is None:
            return
        if self.phase == "wait_px4":
            self.home = [float(self.pos.x), float(self.pos.y)]
            self.sp_xy = list(self.home)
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
                self.get_logger().info("phase -> flying (%s, dur=%.1fs) at t=%.2f s" % (
                    self.profile, self.duration_s, self.t_air0))
        elif self.phase == "flying":
            if not armed:
                self.clear_pusher()
                self.result = (False, "disarmed in air")
                return
            if not offboard:
                self.clear_pusher()
                self.result = (False, "left offboard in air (nav_state=%d)" % self.status.nav_state)
                return

            elapsed = self.now_s() - self.t_air0

            # Waypoints (smoothly move sp_xy at wp_speed toward latest active target)
            if self.waypoints:
                target = list(self.home)
                for wt, dn, de in self.waypoints:
                    if elapsed >= wt:
                        target = [self.home[0] + dn, self.home[1] + de]
                dx = target[0] - self.sp_xy[0]
                dy = target[1] - self.sp_xy[1]
                dist = math.hypot(dx, dy)
                step = self.wp_speed / RATE_HZ
                if dist <= step:
                    self.sp_xy = target
                elif dist > 1e-6:
                    self.sp_xy = [self.sp_xy[0] + dx / dist * step, self.sp_xy[1] + dy / dist * step]

            # Pusher (pushes + wind + gusts)
            if self.pusher is not None:
                fx, fy, lbl = self.desired_wrench(elapsed)
                self.set_wrench(fx, fy, lbl)

            # Yaw turns
            if self.yaw_turn_specs:
                dyaw = 0.0
                for a_w, b_w, ang in self.yaw_turn_specs:
                    if elapsed >= a_w:
                        frac = min(1.0, max(0.0, (elapsed - a_w) / max(b_w - a_w, 1e-3)))
                        dyaw += ang * frac
                self.sp_yaw = wrap(self.yaw0 + dyaw)

            if elapsed >= self.duration_s:
                self.clear_pusher()
                self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.phase = "landing"
                self.get_logger().info("phase -> landing after %.1f s" % elapsed)
        elif self.phase == "landing":
            if not armed:
                self.clear_pusher()
                self.result = (True, "completed profile %s and landed cleanly" % self.profile)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=("faults", "hover3m"), default="faults")
    ap.add_argument("--world", default="indoor")
    ap.add_argument("--model", default="x500_full")
    ap.add_argument("--alt", type=float, default=1.5)
    ap.add_argument("--duration", type=float, default=None, help="airborne duration s (default 110 faults, 180 hover3m)")
    ap.add_argument("--wind", default="", help='sustained wind "A-B:ACC:DEG[,...]" (compass deg: 0=N, 90=E)')
    ap.add_argument("--gusts", default="", help='gusty wind "A-B:MIN-MAX[:STEP_S[:DEG]][,...]"')
    ap.add_argument("--pushes", default=None, help='impulses "T:DUR:ACC:DEG[,...]" ("" disables defaults)')
    ap.add_argument("--yaw-turns", default=None, help='yaw turns "A-B:DEG[,...]" ("" disables defaults)')
    ap.add_argument("--waypoints", default="", help='NED offsets "T:dN,dE;..." from home')
    ap.add_argument("--wp-speed", type=float, default=0.6, help="m/s waypoint slew speed")
    ap.add_argument("--wind-ramp", type=float, default=0.8, help="s, raised-cosine wind onset/release ramp")
    ap.add_argument("--gust-ramp", type=float, default=0.6, help="s, raised-cosine gust transition/release ramp")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--sim-time", action="store_true")
    a = ap.parse_args()

    rclpy.init()
    node = SupervisorFlight(
        a.profile, a.alt, a.timeout, a.sim_time,
        world=a.world, model=a.model, duration=a.duration,
        wind=a.wind, gusts=a.gusts, pushes=a.pushes,
        yaw_turns=a.yaw_turns, waypoints=a.waypoints, wp_speed=a.wp_speed,
        wind_ramp_s=a.wind_ramp, gust_ramp_s=a.gust_ramp,
    )
    try:
        while rclpy.ok() and node.result is None:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.clear_pusher()
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
