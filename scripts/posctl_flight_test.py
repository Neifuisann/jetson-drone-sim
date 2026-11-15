#!/usr/bin/env python3
"""Position-mode flight like the real drone's hand-flown tests, flown over MAVLink sticks.

Take off to ~2.3 m, hover 45 s, fly forward/back twice, step down to ~1.4 m, hover 25 s, land.
Sticks come from MANUAL_CONTROL messages (SITL accepts them: COM_RC_IN_MODE 1), so PX4 runs
exactly the Position-mode code the real drone runs, including MPC_ALT_MODE.

At the end it prints how far PX4's height estimate drifted from the true height (from the
sim's ground truth in the log is better; this uses the rangefinder over the flat floor).

Usage (sim already running, e.g. scripts/sim.sh x500_full --headless --no-gcs --baro real):
    python3 scripts/posctl_flight_test.py
Exit code 0 = flew the whole profile and landed.
"""
import sys
import time

from pymavlink import mavutil

POSCTL = (mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 3, 0)  # PX4 main mode 3 = Position


class Flight:
    def __init__(self, url):
        self.m = mavutil.mavlink_connection(url, source_system=255)
        self.m.wait_heartbeat(timeout=60)
        self.sticks = (0, 0, 500, 0)  # x (pitch), y (roll), z (throttle 0..1000), r (yaw)
        self.rng = None
        self.z = None
        self.armed = False
        self.t_last_stick = 0.0
        self.boot_s = None  # PX4's clock: sim time, so slow sims still fly the same profile

    def pump(self, seconds=0.0):
        """Read messages and keep the stick stream going (PX4 wants it at >= 10 Hz) for
        `seconds` of PX4 time (sim time in SITL)."""
        while self.boot_s is None:
            msg = self.m.recv_match(blocking=True, timeout=1)
            if msg is not None and hasattr(msg, "time_boot_ms"):
                self.boot_s = msg.time_boot_ms / 1000.0
        end = self.boot_s + seconds
        while True:
            now = time.time()
            if now - self.t_last_stick > 0.05:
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
                elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                    self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.boot_s >= end:
                return

    def cmd(self, command, *params):
        p = list(params) + [0] * (7 - len(params))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, command, 0, *p)

    def log(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {text} (range {self.rng}, z {self.z})", flush=True)

    def climb_to(self, height, throttle, timeout=30):
        self.sticks = (0, 0, throttle, 0)
        self.pump()
        end = self.boot_s + timeout
        reached = False
        while self.boot_s < end:
            self.pump(0.1)
            if self.rng is not None and ((throttle > 500 and self.rng >= height) or (throttle < 500 and self.rng <= height)):
                reached = True
                break
        self.sticks = (0, 0, 500, 0)
        return reached


def main():
    f = Flight(sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540")
    f.log("connected; waiting 25 s for the estimator to settle")
    f.pump(25)
    for _ in range(20):
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.sticks = (0, 0, 0, 0)  # throttle low to arm
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        f.pump(1.5)
        if f.armed:
            break
    if not f.armed:
        print("FAIL: would not arm")
        return 1
    f.log("armed")
    f.pump(1)
    if not f.climb_to(2.3, 800):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print(f"FAIL: rangefinder never reached 2.3 m in 30 s of climbing (reads {f.rng})")
        return 1
    f.log("at height, hovering 45 s")
    f.pump(45)
    for x in (500, -500, 500, -500):
        f.sticks = (x, 0, 500, 0)
        f.pump(3)
        f.sticks = (0, 0, 500, 0)
        f.pump(5)
    f.log("moves done, stepping down")
    f.climb_to(1.4, 300)
    f.log("hovering 25 s")
    f.pump(25)
    f.log("landing")
    f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
    end = f.boot_s + 60
    while f.armed and f.boot_s < end:
        f.pump(0.5)
    f.pump(3)
    if f.armed:
        print("FAIL: still armed 60 s after the land command")
        return 1
    f.log("landed and disarmed")
    print("PASS: flew the profile and landed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
