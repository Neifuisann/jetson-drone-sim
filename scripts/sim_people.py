#!/usr/bin/env python3
"""Relay the simulated lidar /scan_raw -> /scan, repair Gazebo's false beams and add walking people.

Usage (vio_px4_test.sh --people starts it; SCAN_TOPIC_RAW=1 makes bridge.sh publish /scan_raw):
    python3 scripts/sim_people.py [--person "x,y;x,y;...|speed|start_dist[|once]" ...] [--log people.csv]

Seams: Gazebo draws the 360 deg scan as four pictures. The beams on the seams (45, 135, 225, 315) report lone obstacles that are
not there in 7-19 % of scans, always at the same angle to the drone (2026-12-23). They get their neighbour's range.

People: upright cylinders of 0.25 m radius on a path (world x east, y north), walking to and fro at `speed` m/s without
looking at the drone. A person starts when the drone is within `start_dist` m (0 = at once); with `once` they walk the path once and are
gone. --polite: they stand still instead of coming nearer than 1.3 m, so any touch is the drone's doing. They exist only in the lidar scan: the
depth camera does not see them and the drone cannot bump into them. The log holds the true distance drone centre - person centre:
under 0.65 m is a collision (0.40 m swept radius of the T810 + 0.25 m).
"""
import argparse
import math

import numpy as np

R_PERSON = 0.25


def parse_person(s):
    path, speed, start, once = (s.split("|") + [""])[:4]
    return {"once": once == "once", "p": np.array([[float(v) for v in q.split(",")] for q in path.split(";")]), "v": float(speed), "start": float(start), "t0": None}


def person_at(p, t):
    """Position after t seconds of walking to and fro along the path."""
    seg = np.hypot(*np.diff(p["p"], axis=0).T)
    way = float(seg.sum())
    if way <= 0.0 or p["t0"] is None:
        return p["p"][0]
    s = p["v"] * max(0.0, t - p["t0"])
    if p.get("once") and s > way:
        return None
    s %= 2.0 * way
    s = s if s <= way else 2.0 * way - s
    for a, b, d in zip(p["p"], p["p"][1:], seg):
        if s <= d:
            return a + (b - a) * (s / d if d > 0 else 0.0)
        s -= d
    return p["p"][-1]


def fix_seams(r):
    r = np.array(r, dtype=np.float32)
    if len(r) == 360:
        for i in (45, 135, 225, 315):
            r[i] = r[i - 1]
    return r


def add_people(r, a0, da, xy, yaw, people_xy):
    """Ranges with cylinders at people_xy in front of the walls. a0, da: first beam and step, counter-clockwise from the nose."""
    u = yaw + a0 + da * np.arange(len(r))
    ux, uy = np.cos(u), np.sin(u)
    for q in people_xy:
        dx, dy = q[0] - xy[0], q[1] - xy[1]
        along, off = dx * ux + dy * uy, np.abs(dx * uy - dy * ux)
        hit = (along > 0) & (off < R_PERSON)
        d = along - np.sqrt(np.maximum(0.0, R_PERSON ** 2 - off ** 2))
        r = np.where(hit & (d > 0.15) & (~np.isfinite(r) | (d < r)), d, r)
    return r.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", action="append", default=[])
    ap.add_argument("--polite", action="store_true")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    people = [parse_person(s) for s in a.person]
    rclpy.init()
    node = rclpy.create_node("sim_people")
    pub = node.create_publisher(LaserScan, "/scan", 10)
    st = {"xy": None, "yaw": 0.0, "last": {}, "last_t": 0.0}
    log = open(a.log, "w", buffering=1) if a.log else None

    def on_odom(m):
        q = m.pose.pose.orientation
        st["xy"] = (m.pose.pose.position.x, m.pose.pose.position.y)
        st["yaw"] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def on_scan(m):
        r = fix_seams(m.ranges)
        if people and st["xy"] is not None:
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            for p in people:
                if p["t0"] is None and (p["start"] <= 0 or math.hypot(*(p["p"][0] - st["xy"])) < p["start"]):
                    p["t0"] = t
                    print("sim_people: person at %.1f %.1f starts walking, t=%.1f" % (p["p"][0][0], p["p"][0][1], t), flush=True)
            at = [person_at(p, t) for p in people]
            if a.polite:
                for i, p in enumerate(people):
                    q0, q1 = st["last"].get(i), at[i]
                    if q0 is not None and q1 is not None and p["t0"] is not None:
                        d0, d1 = (math.hypot(*(q - st["xy"])) for q in (q0, q1))
                        if d1 < 1.3 and d1 < d0:
                            p["t0"] += t - st["last_t"]
                            at[i] = q0
                    st["last"][i] = at[i]
                st["last_t"] = t
            r = add_people(r, m.angle_min, m.angle_increment, st["xy"], st["yaw"], [q for q in at if q is not None])
            at = [(-99.0, -99.0) if q is None else q for q in at]
            if log:
                log.write("%.2f,%.3f,%.3f," % (t, st["xy"][0], st["xy"][1]) + ",".join("%.3f,%.3f" % tuple(q) for q in at) + "\n")
        m.ranges = r.tolist()
        pub.publish(m)

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_odom, 20)
    node.create_subscription(LaserScan, "/scan_raw", on_scan, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
