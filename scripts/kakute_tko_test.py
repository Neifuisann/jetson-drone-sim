#!/usr/bin/env python3
"""Takeoff-mode climb test, like the SB-up switch on the real drone, flown twice per run.

Why (2026-12-12): Takeoff mode on the real drone (log128/131/134) felt "jump, then hesitate": the climb
setpoint pops to ~0.4 m/s at liftoff, then the approach to MIS_TAKEOFF_ALT crawls at 0.1-0.2 m/s for ~3 s.
The pilot's stick take-off (log145) climbed steadily. This flight repeats the switch take-off in the sim so
the climb-shaping params (MPC_JERK_AUTO, MPC_TKO_SPEED, MPC_TKO_RAMP_T, MPC_ACC_UP_MAX) can be A/B'd.

Profile, twice: arm in Position with the throttle centred (the drone stays on the floor), wait 1.5 s,
switch to Takeoff, wait for the switch to Hold (or 15 s), hover 6 s in Hold, Land, wait for the disarm,
wait 3 s. Sticks stay centred the whole time so they never take over (COM_RC_OVERRIDE).

Score with scripts/kakute_tko_score.py on the .ulg.

Usage (sim running, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT=kakute_tko_test.py):
    python3 scripts/kakute_tko_test.py [udpin:0.0.0.0:14540]
Exit code 0 = both take-offs reached Hold and landed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pymavlink import mavutil  # noqa: E402

from posctl_flight_test import POSCTL, Flight  # noqa: E402

TAKEOFF = (mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4, 2)  # PX4 AUTO / TAKEOFF
SUB_LOITER = 3


class ModeFlight(Flight):
    def __init__(self, url):
        super().__init__(url)
        self.main = self.sub = None

    def pump(self, seconds=0.0):
        # Flight.pump reads HEARTBEAT for armed only; peek at the mode from the same stream
        orig = self.m.recv_match

        def recv(*a, **k):
            msg = orig(*a, **k)
            if (msg is not None and msg.get_type() == "HEARTBEAT"
                    and msg.get_srcSystem() == self.m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS):
                self.main = (msg.custom_mode >> 16) & 0xFF
                self.sub = (msg.custom_mode >> 24) & 0xFF
            return msg
        self.m.recv_match = recv
        try:
            Flight.pump(self, seconds)
        finally:
            self.m.recv_match = orig


def one_takeoff(f, k):
    f.sticks = (0, 0, 500, 0)
    for _ in range(20):
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        f.pump(1.5)
        if f.armed:
            break
    if not f.armed:
        print("FAIL: would not arm (take-off %d)" % k)
        return False
    f.pump(1.5)
    f.log("take-off %d: switching to Takeoff" % k)
    f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *TAKEOFF)
    end = f.boot_s + 15
    while f.boot_s < end and not (f.main == 4 and f.sub == SUB_LOITER):
        f.pump(0.1)
    if not (f.main == 4 and f.sub == SUB_LOITER):
        print("FAIL: take-off %d never reached Hold (mode %s/%s)" % (k, f.main, f.sub))
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        return False
    f.log("take-off %d: in Hold" % k)
    f.pump(6)
    f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
    end = f.boot_s + 40
    while f.armed and f.boot_s < end:
        f.pump(0.5)
    if f.armed:
        print("FAIL: still armed 40 s after Land (take-off %d)" % k)
        return False
    f.log("take-off %d: landed" % k)
    f.pump(3)
    return True


def main():
    f = ModeFlight(sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540")
    f.log("connected; waiting 25 s for the estimator to settle")
    f.pump(25)
    for k in (1, 2):
        if not one_takeoff(f, k):
            return 1
    print("PASS: two take-offs reached Hold and landed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
