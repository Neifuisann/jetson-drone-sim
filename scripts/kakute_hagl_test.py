#!/usr/bin/env python3
"""Position-mode flight like the Kakute H7 drone's Flight 6 (sess113), flown over MAVLink sticks.

Why: in sess113 (2026-11-25) PX4's height above ground (dist_bottom) ran 0.5 m above the
rangefinder while the pilot moved around with the throttle centred, and the altitude lock pushed
the drone down (docs/kakute-h7-improvements.md, item 1). This flies the same kind of flight in
the sim so firmware changes can be compared on it:

  take off to ~1.0 m (the real drone flew 0.9-1.2 m under its 1.50 m ceiling), throttle centred
  (inside MAN_DEADZONE 0.14, so the altitude lock holds) for the rest of the flight:
  20 s hover, ~95 s of pitch/roll moves (0.5-1.0 stick, 0.7-1.2 s, like a pilot nudging around a
  room; sess113/114 had tilt p95 5.6-8.9 deg, max 10-12 deg), 20 s hover, then Land mode.

Score the log with real/laptop/px4_hagl_check.py (dist_bottom against the rangefinder and the
sim's ground truth) and real/laptop/px4_alt_lock_check.py.

Usage (sim running with --no-gcs, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT):
    python3 scripts/kakute_hagl_test.py [udpin:0.0.0.0:14540]
Exit code 0 = flew the whole profile and landed.
"""
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from posctl_flight_test import POSCTL, Flight  # noqa: E402

# (pitch stick, roll stick, seconds); sticks in -1000..1000, throttle stays at 500 (centre)
MOVES = []
for amp, dur in ((500, 1.2), (800, 0.9), (1000, 0.7)):
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
        MOVES.append((x * amp, y * amp, dur))
        MOVES.append((0, 0, 1.5))
        MOVES.append((-x * amp, -y * amp, dur))  # come back so the drone stays in the room
        MOVES.append((0, 0, 2.0))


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
    f.log("at height, hovering 20 s")
    f.pump(20)
    f.log("moves (%d steps)" % len(MOVES))
    for x, y, dur in MOVES:
        f.sticks = (x, y, 500, 0)
        f.pump(dur)
    f.sticks = (0, 0, 500, 0)
    f.log("moves done, hovering 20 s")
    f.pump(20)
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
