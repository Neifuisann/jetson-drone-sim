#!/usr/bin/env python3
"""Hands-off Position-mode hover with sideways pulls, like the hand-pull test of sess140 log101.

Why: on 2026-11-28 the user pulled the hovering drone by hand twice (sticks centred). It came back
in 2.3-2.7 s but then ran 0.30-0.42 m past its lock point and settled slowly, which looks like the
horizontal velocity integrator (MPC_XY_VEL_I_ACC) winding up while the hand holds the drone. This
flight repeats those pulls in the sim so the position-hold gains can be A/B tested before a flight.

The pulls are forces on the model (Gazebo's ApplyLinkWrench, loaded by PX4's server.config), sized
as the specific force the real accelerometer measured (log101, body-horizontal accel rotated by
yaw, 100 ms means) times the sim model's mass:
  A "snatch" (147.2 s): 3.4 m/s2 for 0.5 s, then 1.4 m/s2 for 1.0 s (real peak 4.0, impulse 2.9 m/s)
  B "drag"   (159.4 s): 1.25 m/s2 for 2.3 s                     (real 0.8-1.6, impulse 2.8 m/s)
Each is flown towards N, S, E, W (opposite pairs back to back, so the drone stays near the
middle of the room), with 12 s hands-off after each to see the return and the overshoot.

Profile: settle 25 s, arm in POSCTL, climb to 1.2 m (real pulls were at 1.35-1.45 m under the
1.5 m ceiling), hover 15 s, 8 pulls, hover 5 s, Land. Sticks stay centred the whole time.

Score with real/laptop/px4_push_response.py (finds the pulls from the accelerometer, so it scores
real logs the same way).

Usage (sim running with --no-gcs, or through scripts/sim_batch.sh with SIM_BATCH_FLIGHT, which
passes SIM_BATCH_INSTANCE / SIM_BATCH_WORLD / SIM_BATCH_MODEL):
    python3 scripts/kakute_push_test.py [udpin:0.0.0.0:14540]
Environment: SIM_PUSH_MASS (kg) overrides the mass read from the model's SDF files.
Exit code 0 = flew the whole profile and landed.
"""
import math
import os
import re
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from posctl_flight_test import POSCTL, Flight  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.path.join(ROOT, "PX4-Autopilot", "Tools", "simulation", "gz", "models")

PULL_A = [(3.4, 0.5), (1.4, 1.0)]  # (m/s2, s)
PULL_B = [(1.25, 2.3)]
PULLS = [("A", PULL_A, d) for d in (0, 180, 90, 270)] + [("B", PULL_B, d) for d in (0, 180, 90, 270)]
HOLD_AFTER = 12.0


def model_mass(name, seen=None):
    """Sum of <mass> in a model's SDF and the models it includes (model://...)."""
    seen = seen or set()
    if name in seen:
        return 0.0
    seen.add(name)
    path = os.path.join(MODELS, name, "model.sdf")
    if not os.path.exists(path):
        return 0.0
    text = open(path).read()
    total = sum(float(m) for m in re.findall(r"<mass>\s*([0-9.eE+-]+)\s*</mass>", text))
    for inc in re.findall(r"<uri>\s*model://([^<\s]+)\s*</uri>", text):
        total += model_mass(inc, seen)
    return total


class Pusher:
    def __init__(self, world, entity):
        os.environ.setdefault("GZ_IP", "127.0.0.1")
        from gz.transport13 import Node
        from gz.msgs10.entity_pb2 import Entity
        from gz.msgs10.entity_wrench_pb2 import EntityWrench
        self.Entity, self.EntityWrench = Entity, EntityWrench
        self.entity = entity
        self.node = Node()
        self.pub = self.node.advertise("/world/%s/wrench/persistent" % world, EntityWrench)
        self.clr = self.node.advertise("/world/%s/wrench/clear" % world, Entity)
        self.world = world

    def connected(self, timeout=10.0):
        """gz-transport drops messages published before the subscriber (Gazebo) is discovered."""
        import time
        end = time.time() + timeout
        while time.time() < end:
            if self.pub.has_connections() and self.clr.has_connections():
                return True
            time.sleep(0.2)
        return False

    def topics(self):
        return [t for t in self.node.topic_list() if "wrench" in t]

    def set(self, fx_enu, fy_enu, fz_enu=0.0):
        m = self.EntityWrench()
        m.entity.name = self.entity
        m.entity.type = self.Entity.MODEL
        m.wrench.force.x = fx_enu
        m.wrench.force.y = fy_enu
        m.wrench.force.z = fz_enu
        self.pub.publish(m)

    def clear(self):
        e = self.Entity()
        e.name = self.entity
        e.type = self.Entity.MODEL
        self.clr.publish(e)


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
    entity = "%s_%d" % (model, inst)
    push = Pusher(world, entity)
    if not push.connected():
        print("FAIL: no Gazebo subscriber on /world/%s/wrench/persistent (GZ_PARTITION %s); wrench topics seen: %s"
              % (world, os.environ.get("GZ_PARTITION"), push.topics()))
        return 1

    f = Flight(url)
    f.log("connected; entity %s in world %s, mass %.3f kg; waiting 25 s" % (entity, world, mass))
    f.pump(25)
    for _ in range(20):
        f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
        f.sticks = (0, 0, 500, 0)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        f.pump(1.5)
        if f.armed:
            break
    if not f.armed:
        print("FAIL: would not arm")
        return 1
    f.log("armed")
    f.pump(1)
    ok = f.climb_to(1.2, 750, timeout=45)
    if not ok:
        # The sim's lift-off is flaky (2 of 23 runs on 2026-11-28 sat on the floor while one motor's
        # command wound up to 1.0): disarm, wait, and try once more.
        f.log("no lift-off in 45 s; disarming and trying again")
        f.sticks = (0, 0, 0, 0)
        f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196)
        f.pump(5)
        for _ in range(10):
            f.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE, *POSCTL)
            f.sticks = (0, 0, 500, 0)
            f.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            f.pump(1.5)
            if f.armed:
                break
        f.pump(1)
        ok = f.armed and f.climb_to(1.2, 750, timeout=45)
    if not ok:
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print("FAIL: rangefinder never reached 1.2 m in two 45 s climbs (reads %s)" % f.rng)
        return 1
    f.log("at height, hovering 15 s")
    f.pump(15)
    for name, steps, d in PULLS:
        f.log("pull %s towards %d deg" % (name, d))
        for acc, dur in steps:
            # direction is a compass bearing (0 = north = PX4 +x = Gazebo +y)
            # Gazebo may handle a clear after a set that arrives in the same step, which wipes the
            # new force: let the clear land first (20 ms of sim time), then set.
            push.clear()
            f.pump(0.02)
            push.set(acc * mass * math.sin(math.radians(d)), acc * mass * math.cos(math.radians(d)))
            f.pump(dur - 0.02)
        push.clear()
        f.pump(HOLD_AFTER)
    push.clear()
    f.pump(5)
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
