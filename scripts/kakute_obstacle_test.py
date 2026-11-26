#!/usr/bin/env python3
"""Position-mode flight across the indoor room's low table, for the Kakute H7 sim (airframe 4052).

Why: a lower EKF2_TERR_NOISE (or EKF2_OF_TERR 0) makes the EKF slower to accept that the ground
under the drone changed height. Over a flat floor that is what fixes the altitude hold
(docs/journal/2026-11_kakute-h7-px4.md); over furniture it could make the height estimate jump.
This flies the worst indoor case: a 0.8 m step (table_low, 1.5 x 1.5 m, top 0.8 m, at world
x 1.5, y 5.0 in sim/models/indoor_room).

Without a compass (EKF2_MAG_TYPE 5) PX4 takes the drone's initial forward as north, so its local
frame is world x = north, world -y = east: the table is at (1.5 N, -5.0 E) in PX4's frame.
Profile: take off to ~1.4 m (see CRUISE), hover 10 s, then twice: fly north across the table from (-1.0, -5.0)
to (4.0, -5.0) and back, at the stick speed limit (MPC_XY_VEL_MAX 1.0 m/s), throttle centred so
the altitude lock (MPC_ALT_MODE 1) holds dist_bottom the whole time; back to the start, hover
10 s, Land. Sticks steer on PX4's own position estimate (it drifts a little; the table is big).

Score with real/laptop/px4_hagl_check.py (the rangefinder columns; the ground-truth columns
assume a flat floor and do not apply here); the table crossings are found from the ground truth
(table at NED north 5.0, east 1.5 in vehicle_local_position_groundtruth).

    python3 scripts/kakute_obstacle_test.py [udpin:0.0.0.0:14540]
"""
import math
import sys

from pymavlink import mavutil

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from posctl_flight_test import POSCTL, Flight  # noqa: E402

# Cruise at 1.4 m (under the 1.50 m ceiling): at 1.0 m the frame's underside cleared the table
# top by only ~0.1-0.2 m, and the rangefinder (12 cm behind the centre) sees the edge after the
# front of the frame reaches it, so every run on 2026-11-26 flew into the table's side.
CRUISE = 1.4
WAYPOINTS = [(-1.0, -5.0), (4.0, -5.0), (-1.0, -5.0), (4.0, -5.0), (-1.0, -5.0), (0.0, 0.0)]


class NavFlight(Flight):
    def __init__(self, url):
        super().__init__(url)
        self.x = self.y = self.yaw = None
        self.min_rng = 9.0

    def pump(self, seconds=0.0):
        # same as Flight.pump, but also keep x, y (LOCAL_POSITION_NED) and yaw (ATTITUDE)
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
                    if self.armed and self.z is not None and self.z < -0.5:
                        self.min_rng = min(self.min_rng, self.rng)
                elif t == "LOCAL_POSITION_NED":
                    self.x, self.y, self.z = msg.x, msg.y, msg.z
                elif t == "ATTITUDE":
                    self.yaw = msg.yaw
                elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                    self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.boot_s >= end:
                return

    def go_to(self, n, e, timeout=40.0):
        end = self.boot_s + timeout
        while self.boot_s < end:
            self.pump(0.1)
            if self.x is None or self.yaw is None:
                continue
            dn, de = n - self.x, e - self.y
            if math.hypot(dn, de) < 0.3:
                break
            fwd = math.cos(self.yaw) * dn + math.sin(self.yaw) * de
            right = -math.sin(self.yaw) * dn + math.cos(self.yaw) * de
            k = 600.0 / max(math.hypot(fwd, right), 0.6)  # full speed far away, slow down near
            self.sticks = (int(max(-1000, min(1000, k * fwd))), int(max(-1000, min(1000, k * right))), 500, 0)
        self.sticks = (0, 0, 500, 0)
        self.pump(3)


def main():
    f = NavFlight(sys.argv[1] if len(sys.argv) > 1 else "udpin:0.0.0.0:14540")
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
    f.pump(1)
    if not f.climb_to(CRUISE, 750):
        f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
        f.pump(20)
        print("FAIL: rangefinder never reached %.1f m in 30 s of climbing (reads %s)" % (CRUISE, f.rng))
        return 1
    f.log("at height, hovering 10 s")
    f.pump(10)
    for n, e in WAYPOINTS:
        f.log("to %.1f N %.1f E" % (n, e))
        f.go_to(n, e)
    f.log("hovering 10 s")
    f.pump(10)
    f.cmd(mavutil.mavlink.MAV_CMD_NAV_LAND)
    end = f.boot_s + 60
    while f.armed and f.boot_s < end:
        f.pump(0.5)
    f.pump(3)
    if f.armed:
        print("FAIL: still armed 60 s after the land command")
        return 1
    print("min rangefinder in the air %.2f m" % f.min_rng)
    print("PASS: flew the profile and landed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
