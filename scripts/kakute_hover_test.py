#!/usr/bin/env python3
"""Hands-off Position-mode hover after pilot-like stick flicks, to judge the position hold.

Why: sess140 (2026-11-28) showed that the pilot flies in full-stick flicks (roll/pitch at
+-1.0 for ~0.5-1.5 s, 10-40 % of the airborne time) and rarely lets go for long; the hands-off
"wander" of 0.02-0.10 m rms was mostly the stop after each flick (the lock engages at
0.06-0.13 m/s and the drone then runs 0.14-0.36 m past it), with a steady hold of
~0.05-0.07 m rms after it. scripts/kakute_hagl_test.py holds only 2 x 20 s, with half-stick
moves, so it cannot separate the two. This flies:

  take off to 1.2 m (the real hovers were 0.95-1.45 m), 30 s hands-off,
  10 flicks, each followed by 15 s hands-off: full pitch / roll for 1.0 s in four directions
  (opposite pairs back to back so the drone stays in the room), two half-stick 0.8 s ones, two
  diagonal 0.7 s ones and two yaw flicks (full yaw 1.0 s, ~+-60 deg at MPC_MAN_Y_MAX),
  then 40 s hands-off and Land.

Throttle stays centred (inside MAN_DEADZONE) the whole time. Score with
real/laptop/px4_hover_hold.py (per release: speed at lock, distance past the lock point,
settle time, steady hold; truth too in the sim) and real/laptop/px4_flow_leak_score.py.

Usage (sim running with --no-gcs, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT):
    python3 scripts/kakute_hover_test.py [udpin:0.0.0.0:14540]
Exit code 0 = flew the whole profile and landed.
"""
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from posctl_flight_test import POSCTL, Flight  # noqa: E402

HOLD = 15.0
# (pitch stick, roll stick, yaw stick, seconds); sticks in -1000..1000
FLICKS = [
    (1000, 0, 0, 1.0), (-1000, 0, 0, 1.0),
    (0, 1000, 0, 1.0), (0, -1000, 0, 1.0),
    (500, 0, 0, 0.8), (0, -500, 0, 0.8),
    (700, 700, 0, 0.7), (-700, -700, 0, 0.7),
    (0, 0, 1000, 1.0), (0, 0, -1000, 1.0),
]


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
    if not f.climb_to(1.2, 750):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print("FAIL: rangefinder never reached 1.2 m in 30 s of climbing (reads %s)" % f.rng)
        return 1
    f.log("at height, hands-off 30 s")
    f.pump(30)
    for x, y, r, dur in FLICKS:
        f.log("flick pitch %d roll %d yaw %d for %.1f s, then %.0f s hands-off" % (x, y, r, dur, HOLD))
        f.sticks = (x, y, 500, r)
        f.pump(dur)
        f.sticks = (0, 0, 500, 0)
        f.pump(HOLD)
    f.log("hands-off 40 s")
    f.pump(40)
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
