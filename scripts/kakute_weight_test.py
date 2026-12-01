#!/usr/bin/env python3
"""Hands-off Position-mode hover with a weight put on and taken off, like sess142 log100.

Why: on 2026-11-29 the user put a heavy object on the hovering drone (sticks centred). Thrust went
0.330 -> 0.378 (+14.5 %, so ~+14 % mass); the drone sank 0.31 m and was back on its height 5.2 s
later, while the hover thrust estimator took ~25 s to learn the new weight. The sag is set by the
height loop (MPC_Z_P, MPC_Z_VEL_P_ACC / I_ACC), so this flight repeats the drop in the sim to A/B
those gains before a flight.

The weight is a downward force on the model (Gazebo's ApplyLinkWrench, as in kakute_push_test.py),
fraction x g x model mass. A force does not add inertia the way a real object does; at +14-30 %
mass that changes the sag by about the same fraction, the same for every case.

Profile: settle 25 s, arm in POSCTL, climb to 1.2 m (real drop at 1.03-1.20 m), hover 15 s, then
for each weight: on for 30 s (long enough for the hover thrust estimator), off, 20 s hands-off.
Weights: +14.5 % (sess142), +30 % (a heavier payload). Then Land. Sticks stay centred.

Score with real/laptop/px4_weight_response.py (finds the drops from the thrust setpoint, so it
scores real logs the same way).

Usage (sim running with --no-gcs, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT):
    python3 scripts/kakute_weight_test.py [udpin:0.0.0.0:14540]
Environment: SIM_PUSH_MASS (kg) overrides the mass read from the model's SDF files.
Exit code 0 = flew the whole profile and landed.
"""
import os
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from kakute_push_test import Pusher, model_mass  # noqa: E402
from posctl_flight_test import POSCTL, Flight  # noqa: E402

G = 9.81
WEIGHTS = [0.145, 0.30]  # fraction of the model's weight
ON_S = 30.0
OFF_S = 20.0


def arm_and_climb(f):
    for attempt in range(2):
        for _ in range(20):
            f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
            f.sticks = (0, 0, 500, 0)
            f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            f.pump(1.5)
            if f.armed:
                break
        if not f.armed:
            return False
        f.pump(1)
        if f.climb_to(1.2, 750, timeout=45):
            return True
        # The sim's lift-off is flaky (see kakute_push_test.py): disarm, wait, try once more.
        f.log("no lift-off in 45 s; disarming and trying again")
        f.sticks = (0, 0, 0, 0)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196)
        f.pump(5)
    return False


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540"
    inst = int(os.environ.get("SIM_BATCH_INSTANCE", "0"))
    if inst > 0:
        os.environ["GZ_PARTITION"] = "sim_batch_%d" % inst
    world = os.environ.get("SIM_BATCH_WORLD", "indoor_1k")
    model = os.environ.get("SIM_BATCH_MODEL", "gz_t810_quad")
    model = model[3:] if model.startswith("gz_") else model
    mass = float(os.environ.get("SIM_PUSH_MASS", "0") or 0) or model_mass(model)
    if mass <= 0.5:
        print("FAIL: could not read the mass of model %s (set SIM_PUSH_MASS)" % model)
        return 1
    push = Pusher(world, "%s_%d" % (model, inst))
    if not push.connected():
        print("FAIL: no Gazebo subscriber on /world/%s/wrench/persistent; wrench topics seen: %s"
              % (world, push.topics()))
        return 1

    f = Flight(url)
    f.log("connected; model %s in world %s, mass %.3f kg; waiting 25 s" % (model, world, mass))
    f.pump(25)
    if not arm_and_climb(f):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print("FAIL: would not arm or reach 1.2 m (rangefinder %s)" % f.rng)
        return 1
    f.log("at height, hovering 15 s")
    f.pump(15)
    for w in WEIGHTS:
        f.log("weight +%.1f %% on" % (100 * w))
        push.clear()
        f.pump(0.02)
        push.set(0.0, 0.0, -w * G * mass)
        f.pump(ON_S)
        f.log("weight off")
        push.clear()
        f.pump(OFF_S)
    push.clear()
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
