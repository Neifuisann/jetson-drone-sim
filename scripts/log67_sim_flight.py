#!/usr/bin/env python3
"""Position-mode SITL stick flight reproducing log67_flight.ulg (2026-12-02) characteristics.

Flown via MAVLink MANUAL_CONTROL sticks (COM_RC_IN_MODE 1) in Position mode (POSCTL) at ~1.15 m
height inside indoor.sdf facing wall_east (~1.8 m ahead from spawn pose 8.1, 3.5, 0.15, 0, 0, -0.15):
  1. Settle 15 s (EKF2 + OpenVINS + obstacle_px4 + vio_px4), arm in POSCTL, climb to 1.15 m.
  2. HOVER (10 s): neutral sticks at ~1.8 m facing wall_east.
  3. MOVE1 (16 s): right (+800, 4 s), neutral (2 s), left (-800, 4 s), neutral (2 s),
     diagonal forward-right (+700/+700, 2 s), neutral (2 s) -- exposes CP stutter from speckles.
  4. WALL_PUSH (10 s): forward (+850, 5 s) straight into wall_east to verify real obstacle
     braking without collision, then back (-800, 2.5 s) + neutral (2.5 s).
  5. MOVE2 (10 s): back (-800, 2.5 s), right (+850, 3 s), left (-850, 3 s), neutral (1.5 s).
  6. TURN1 / TURN2 / TURN3: three sustained in-place yaw turns (-750 5 s, -850 4 s, +950 4 s) with
     3 s neutral hovers between turns -- triggers OpenVINS feature flicker and EKF2 resets.
  7. NAV_LAND and wait for disarm.

Usage:
  python3 scripts/log67_sim_flight.py [--scenario log67|table_low|table_approach|pillar_slalom|vio_outage] [udpin:0.0.0.0:14540]
Exit code 0 = completed profile and landed cleanly.
"""
import argparse
import math
import sys
import time

from pymavlink import mavutil

POSCTL = (mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 3, 0)


class Log67Flight:
    def __init__(self, url):
        self.m = mavutil.mavlink_connection(url, source_system=255)
        self.m.wait_heartbeat(timeout=60)
        self.sticks = (0, 0, 500, 0)  # x(fwd), y(right), z(thr 0..1000), r(yaw)
        self.rng = None
        self.z = None
        self.roll = 0.0
        self.pitch = 0.0
        self.armed = False
        self.t_last_stick = 0.0
        self.t_last_heartbeat = 0.0
        self.boot_s = None

    def pump(self, seconds=0.0):
        while self.boot_s is None:
            msg = self.m.recv_match(blocking=True, timeout=1)
            if msg is not None and hasattr(msg, "time_boot_ms"):
                self.boot_s = msg.time_boot_ms / 1000.0
        end = self.boot_s + seconds
        while True:
            now = time.time()
            if now - self.t_last_heartbeat >= 1.0:
                self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS,
                                          mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                                          0, 0, mavutil.mavlink.MAV_STATE_ACTIVE)
                self.t_last_heartbeat = now
            if now - self.t_last_stick > 0.04:
                x, y, z, r = self.sticks
                self.m.mav.manual_control_send(self.m.target_system, x, y, z, r, 0)
                self.t_last_stick = now
            msg = self.m.recv_match(blocking=True, timeout=0.02)
            if msg is not None:
                if hasattr(msg, "time_boot_ms"):
                    self.boot_s = max(self.boot_s, msg.time_boot_ms / 1000.0)
                t = msg.get_type()
                if t == "DISTANCE_SENSOR":
                    self.rng = msg.current_distance / 100.0
                elif t == "LOCAL_POSITION_NED":
                    self.z = msg.z
                elif t == "ATTITUDE":
                    self.roll, self.pitch = msg.roll, msg.pitch
                elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                    self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.boot_s >= end:
                return

    def cmd(self, command, *params):
        p = list(params) + [0] * (7 - len(params))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, command, 0, *p)

    def log(self, text):
        bs = self.boot_s if self.boot_s is not None else 0.0
        r_s = ("%.2f" % self.rng) if self.rng is not None else "None"
        z_s = ("%.2f" % self.z) if self.z is not None else "None"
        print("[t=%.1fs] %s (rng=%s z=%s)" % (bs, text, r_s, z_s), flush=True)

    def segment(self, name, sticks, seconds):
        self.sticks = sticks
        t0 = self.boot_s if self.boot_s is not None else 0.0
        self.log("PHASE %s start sticks=%s dur=%.1fs" % (name, sticks, seconds))
        end = t0 + seconds
        while self.boot_s < end:
            self.pump(min(0.25, end - self.boot_s))
            if abs(self.roll) > 1.05 or abs(self.pitch) > 1.05:
                self.log("ABORT %s excessive attitude (roll=%.1f pitch=%.1f deg)" % (
                    name, math.degrees(self.roll), math.degrees(self.pitch)))
                return False
            if not self.armed:
                self.log("ABORT %s unexpected disarm" % name)
                return False
        return True

    def climb_to(self, height, throttle, timeout=30.0):
        self.sticks = (0, 0, throttle, 0)
        self.pump(0.1)
        end = self.boot_s + timeout
        while self.boot_s < end:
            self.pump(0.1)
            alt_rng = self.rng if self.rng is not None else -1.0
            alt_z = -self.z if self.z is not None else -1.0
            if max(alt_rng, alt_z) >= height:
                self.sticks = (0, 0, 500, 0)
                return True
        self.sticks = (0, 0, 500, 0)
        return False


def scenario_spec(name):
    if name == "log67":
        return 1.15, [
            ("HOVER", (0, 0, 500, 0), 10.0),
            ("MOVE1_R", (0, 800, 500, 0), 4.0),
            ("MOVE1_HOLD1", (0, 0, 500, 0), 2.0),
            ("MOVE1_L", (0, -800, 500, 0), 4.0),
            ("MOVE1_HOLD2", (0, 0, 500, 0), 2.0),
            ("MOVE1_DIAG", (700, 700, 500, 0), 2.0),
            ("MOVE1_HOLD3", (0, 0, 500, 0), 2.0),
            ("WALL_PUSH", (850, 0, 500, 0), 5.0),
            ("WALL_BACK", (-800, 0, 500, 0), 2.5),
            ("WALL_HOLD", (0, 0, 500, 0), 2.5),
            ("MOVE2_B", (-800, 0, 500, 0), 1.0),
            ("MOVE2_F", (650, 0, 500, 0), 1.5),
            ("MOVE2_R", (0, 850, 500, 0), 3.0),
            ("MOVE2_L", (0, -850, 500, 0), 3.0),
            ("MOVE2_HOLD", (0, 0, 500, 0), 1.5),
            ("TURN1", (0, 0, 500, -750), 5.0),
            ("TURN1_HOLD", (0, 0, 500, 0), 3.0),
            ("TURN2", (0, 0, 500, -850), 4.0),
            ("TURN2_HOLD", (0, 0, 500, 0), 3.0),
            ("TURN3", (0, 0, 500, 950), 4.0),
            ("TURN3_HOLD", (0, 0, 500, 0), 3.0),
        ]
    if name == "table_approach":
        return 0.88, [
            ("HOVER", (0, 0, 500, 0), 5.0),
            ("TABLE_APPROACH", (1000, 0, 500, 0), 14.0),
            ("TABLE_HOLD", (0, 0, 500, 0), 4.0),
        ]
    if name == "table_low":
        return 0.88, [
            ("HOVER", (0, 0, 500, 0), 5.0),
            ("TABLE_PUSH", (850, 0, 500, 0), 6.0),
            ("TABLE_BACK", (-700, 0, 500, 0), 3.0),
            ("TABLE_DIAG", (700, 600, 500, 0), 4.0),
            ("TABLE_HOLD", (0, 0, 500, 0), 3.0),
        ]
    if name == "pillar_slalom":
        return 1.15, [
            ("HOVER", (0, 0, 500, 0), 5.0),
            ("FAST_RUSH", (1000, 0, 500, 0), 6.5),
            ("SIDESTEP_L", (0, -900, 500, 0), 3.5),
            ("PASS_FWD", (800, 0, 500, 0), 3.5),
            ("MOVE_YAW1", (650, 0, 500, -700), 4.0),
            ("HOLD1", (0, 0, 500, 0), 2.0),
            ("MOVE_YAW2", (-650, 600, 500, 800), 4.0),
            ("HOLD2", (0, 0, 500, 0), 3.0),
        ]
    if name == "vio_outage":
        return 1.15, [
            ("HOVER", (0, 0, 500, 0), 5.5),
            ("REV_R", (0, 900, 500, 0), 3.0),
            ("REV_L", (0, -900, 500, 0), 3.0),
            ("REV_F", (850, 0, 500, 0), 3.0),
            ("REV_B", (-850, 0, 500, 0), 3.0),
            ("OUT_MOVE", (0, 750, 500, 0), 3.5),
            ("OUT_TURN", (0, 0, 500, -800), 4.5),
            ("OUT_HOLD", (0, 0, 500, 0), 4.5),
            ("REC_MOVE", (0, -750, 500, 0), 3.0),
            ("REC_TURN", (0, 0, 500, 800), 3.0),
            ("REC_HOLD", (0, 0, 500, 0), 3.0),
        ]
    raise ValueError("unknown scenario: %s" % name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-hover", action="store_true", help="allow 20 s self-map collection before movement")
    ap.add_argument("--scenario", choices=("log67", "table_low", "table_approach", "pillar_slalom", "vio_outage"), default="log67")
    ap.add_argument("url", nargs="?", default="udpin:0.0.0.0:14540")
    a = ap.parse_args()
    alt, seq = scenario_spec(a.scenario)

    f = Log67Flight(a.url)
    f.log("connected (%s); waiting 15 s for EKF2 + OpenVINS + bridges to settle" % a.scenario)
    f.pump(15)

    for _ in range(25):
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.sticks = (0, 0, 0, 0)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        f.pump(1.2)
        if f.armed:
            break
    if not f.armed:
        print("FAIL: would not arm in POSCTL", flush=True)
        return 1
    f.log("armed")
    f.pump(0.5)

    if not f.climb_to(alt, 760, timeout=30.0):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(15)
        print("FAIL: did not reach %.2f m in 30 s (rng=%s z=%s)" % (alt, f.rng, f.z), flush=True)
        return 1

    ok = True
    if a.map_hover:
        seq = [("MAP_HOVER", (0, 0, 500, 0), 25.0)] + seq
    for name, sticks, dur in seq:
        if not f.segment(name, sticks, dur):
            ok = False
            break

    f.sticks = (0, 0, 500, 0)
    f.log("landing")
    f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
    end = f.boot_s + 60.0
    while f.armed and f.boot_s < end:
        f.pump(0.5)
    f.pump(2.0)
    if f.armed:
        print("FAIL: still armed 60 s after landing command", flush=True)
        return 1
    if not ok:
        print("FAIL: flight aborted before completing profile", flush=True)
        return 1
    f.log("landed and disarmed cleanly")
    print("PASS: flew log67 profile and landed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
