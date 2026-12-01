#!/usr/bin/env python3
"""Roll, pitch and yaw doublets in Altitude mode, flown over MAVLink sticks, to check a rate tune.

Why: on 2026-11-26 the Kakute drone moved to the T810-plate frame (motors at r ~280 mm instead
of 212 mm, docs/frame-t810-quad.md) and its rate gains were scaled by hand (x1.2 roll/pitch,
x1.5 yaw; real/params/kakuteh7_px4_t810_frame.params). Position-mode stick moves
(kakute_hagl_test.py) go through jerk-limited setpoints and barely load the rate loop. In
Altitude mode the stick sets the tilt directly (MC_MAN_TILT_TAU 0), so a stick step is an
attitude step and the rate loop has to follow it. Score with real/laptop/px4_rate_track.py.

Profile: take off in Position mode to ~1.0 m, 15 s hover, then for each doublet: Altitude mode,
stick +A for 0.4 s, -A for 0.4 s, centre for 1.5 s, back to Position mode for 3 s so the drone
stops drifting. Roll and pitch at 0.4 / 0.7 / 1.0 stick (6 / 10.5 / 15 deg with
MPC_MAN_TILT_MAX 15), both signs; yaw at 0.6 / 1.0 stick, both signs. 15 s hover, then Land.

Usage (sim running with --no-gcs, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT):
    python3 scripts/rate_step_test.py [udpin:0.0.0.0:14540]
Exit code 0 = flew the whole profile and landed.
"""
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from posctl_flight_test import POSCTL, Flight  # noqa: E402

ALTCTL = (mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 2, 0)  # PX4 main mode 2 = Altitude

# (axis, stick amplitude): axis 0 = pitch (x), 1 = roll (y), 3 = yaw (r); sticks -1000..1000
DOUBLETS = []
for amp in (400, 700, 1000):
    for axis in (1, 0):
        DOUBLETS += [(axis, amp), (axis, -amp)]
for amp in (600, 1000):
    DOUBLETS += [(3, amp), (3, -amp)]


def sticks(axis, value):
    s = [0, 0, 500, 0]
    s[axis] = value
    return tuple(s)


def main():
    f = Flight(sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540")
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
        print("FAIL: rangefinder never reached 1.0 m in 30 s of climbing (reads %s)" % f.rng)
        return 1
    f.log("at height, hovering 15 s")
    f.pump(15)
    f.log("doublets (%d)" % len(DOUBLETS))
    for axis, amp in DOUBLETS:
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *ALTCTL)
        f.pump(0.5)
        f.sticks = sticks(axis, amp)
        f.pump(0.4)
        f.sticks = sticks(axis, -amp)
        f.pump(0.4)
        f.sticks = (0, 0, 500, 0)
        f.pump(1.5)
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.pump(3)
        if not f.armed:
            print("FAIL: disarmed during the doublets")
            return 1
    f.log("doublets done, hovering 15 s")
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
