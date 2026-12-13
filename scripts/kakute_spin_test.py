#!/usr/bin/env python3
"""Spin-in-place test in Position mode, flown over MAVLink sticks (like the real drone's hand-flown yaw turns).

Take off to ~1.0 m, hover 25 s (the velocity integral settles on the hover trim), then with full yaw stick and
the other sticks centred: +360 deg, hover 15 s, -360 deg, hover 15 s, +720 deg, hover 15 s, land. The yaw rate is
MPC_MAN_Y_MAX (set it per case). Each turn stops when the attitude heading has changed by its angle.

Why this shape: the real complaint (2026-12-11) is that a yaw turn in place wanders. log140 showed a hover trim
of ~1 deg fixed to the airframe; in SITL the same thing comes from SENS_BOARD_X/Y_OFF (the FC's attitude is off by
that much, so it must hold that tilt to hover). The 15 s hovers after each turn show the wander after the stop
(the integral re-learning the trim). Score with scripts/kakute_spin_score.py on the .ulg (ground truth).

Usage (sim running, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT=kakute_spin_test.py):
    python3 scripts/kakute_spin_test.py [udpin:0.0.0.0:14540]
Exit code 0 = flew the whole profile and landed.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pymavlink import mavutil  # noqa: E402

from posctl_flight_test import POSCTL, Flight  # noqa: E402


class SpinFlight(Flight):
    def __init__(self, url):
        super().__init__(url)
        self.yaw = None
        self.yaw_unwrapped = 0.0

    def pump(self, seconds=0.0):
        # same as Flight.pump, plus the heading from ATTITUDE
        import time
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
                elif t == "ATTITUDE":
                    if self.yaw is not None:
                        d = (msg.yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
                        self.yaw_unwrapped += d
                    self.yaw = msg.yaw
                elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                    self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.boot_s >= end:
                return

    def spin(self, deg, timeout=120):
        start = self.yaw_unwrapped
        self.log("spin %+d deg starts at t %.1f" % (deg, self.boot_s))
        self.sticks = (0, 0, 500, 1000 if deg > 0 else -1000)
        end = self.boot_s + timeout
        while self.boot_s < end and abs(math.degrees(self.yaw_unwrapped - start)) < abs(deg):
            self.pump(0.02)
        self.sticks = (0, 0, 500, 0)
        self.log("spin done at t %.1f (%.0f deg)" % (self.boot_s, math.degrees(self.yaw_unwrapped - start)))


def main():
    f = SpinFlight(sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540")
    f.m.mav.request_data_stream_send(f.m.target_system, f.m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 50, 1)
    f.log("connected; waiting 25 s for the estimator to settle")
    f.pump(25)
    for _ in range(20):
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.sticks = (0, 0, 0, 0)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        f.pump(1.5)
        if f.armed:
            break
    if not f.armed:
        print("FAIL: would not arm")
        return 1
    f.log("armed")
    f.pump(1)
    if not f.climb_to(1.0, 750):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print("FAIL: rangefinder never reached 1.0 m (reads %s)" % f.rng)
        return 1
    if f.yaw is None:
        print("FAIL: no ATTITUDE messages")
        return 1
    f.log("at height, hovering 25 s")
    f.pump(25)
    for deg in (360, -360, 720):
        f.spin(deg)
        f.pump(15)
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
