#!/usr/bin/env python3
"""Real PX4 v1.18 + Gazebo Harmonic SITL closed-loop mission verification runner.

Exercises the EXACT same real/jetson/offboard_exec.py + real/jetson/mission_nav.py +
real/jetson/rth.py + real/jetson/pad.py stack against a real staged PX4 v1.18 SITL binary
(e.g. /dev/shm/px4_v118_build) and Gazebo Harmonic 8.x physics + sensors (360-deg lidar,
forward D430 depth camera, downward rangefinder, 640x360 belly camera, high-contrast concrete
floor for optical flow, A3 nested landing pad, and ground-truth odometry).

Supports two live transports:
  --transport mavlink (default): direct pymavlink + gz.transport13 (zero ROS env conflict)
  --transport dds:               live MicroXRCEAgent + real/jetson/offboard_node.py over
                                 PX4 v1.18 uXRCE-DDS (/fmu/in/*, /fmu/out/*_v4/_v1) + HTTP :14680

Usage:
  OPENBLAS_NUM_THREADS=1 python3 scripts/mission_sitl_test.py --out /tmp/mission-sitl-1 --reps 2
  python3 scripts/mission_score.py /tmp/mission-sitl-1 --max-land-err 0.35

SAFETY: SITL loopback only (127.0.0.1). Never touches physical hardware or FC parameters on USB.
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from pymavlink import mavutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real/jetson"))
sys.path.insert(0, str(ROOT / "real/loopclose"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import mission_nav as mn  # noqa: E402
import offboard_exec as oe  # noqa: E402
from depth_obstacle import Obstacles  # noqa: E402
from obstacle_px4 import ObstacleFilter, lidar_bins, merge, persist_depth, rebin_depth  # noqa: E402
from pad import Detector, rotation  # noqa: E402
from scan_loc import GridMap, icp  # noqa: E402
from sim.ap.course import box_link  # noqa: E402

M = mavutil.mavlink
RADIUS = 0.40

SITL_CASES = [
    "sitl_patrol_rth",
    "sitl_obstacle_detour",
    "sitl_crate_far",           # goal 12 m away behind a 1 m crate: "unreachable" until 2026-12-24
    "sitl_inspect_deliver",
    "sitl_marker_near",         # deliver over sheet B (SHEET_B_OFF)
    "sitl_marker_1m",
    "sitl_marker_none",
    "sitl_sudden_obstacle",
    "sitl_home_drift",
    "sitl_home_drift_ahead",
    "sitl_home_drift_nosheet",
    "sitl_home_picture",        # 1.84 m off, no sheet, the lidar picture of the take-off says so over home: flight #19.2
    "sitl_pilot_override",
    "sitl_low_bat_rth",
    "sitl_lidar_wire",          # patrol + RTH with 40-93 % of the lidar packets lost, as flown on 2026-12-24
    "sitl_hall_forward",        # sim/missions/hall_forward_6m.json, armed with the nose at 175 deg (START_YAW_DEG)
]
# Delivery over sheet B: metres (north, east) from the waypoint to where the sheet really lies = the position error at B. None: no sheet there
SHEET_B_OFF = {"sitl_marker_near": (0.3, -0.4), "sitl_marker_1m": (-0.8, 0.7), "sitl_marker_none": None}
# Coming home with a wrong position: what the drone believes drifts by this (north, east) m from 5 to 25 s after the start. No lidar map,
# pad guidance on, sheet A at home. Second value: the sheet is there
HOME_DRIFT = {"sitl_home_drift": ((0.9, -0.8), True), "sitl_home_drift_ahead": ((-0.95, -0.74), True),       # out of the belly picture
              "sitl_home_drift_nosheet": ((0.9, -0.8), False), "sitl_home_picture": ((1.3, -1.3), False)}
# On the way back, once faster than 0.8 m/s, something stands this far ahead for 6 s (only in the obstacle sectors, 0.3 s late like the real lidar)
SUDDEN_M = {"sitl_sudden_obstacle": 1.8}
START_YAW_DEG = {"sitl_hall_forward": 175.0}    # nose at take-off, deg from north; other cases 0

# Active Kakute H7 PX4 v1.18 parameters from Dec 15 log13 (#12)
PX4_SITL_PARAMS = {
    "NAV_DLL_ACT": "0",
    "COM_RC_IN_MODE": "1",
    "EKF2_OF_CTRL": "1",
    "COM_OF_LOSS_T": "1.0",
    "COM_OBL_RC_ACT": "0",
    "MAN_OVERRIDE_SPD": "1.0",
    "COM_DISARM_LAND": "0.5",
    "MPC_XY_VEL_MAX": "1.0",
    "MPC_ACC_HOR": "1.5",
    "MPC_JERK_MAX": "3.5",
    "MPC_LAND_SPEED": "0.30",
    "MPC_TKO_SPEED": "0.70",
}


def find_px4_build(override=None):
    candidates = [
        override,
        os.environ.get("PX4_V118_BUILD"),
        "/dev/shm/px4_v118_build",
        os.path.expanduser("~/src/px4_v118_test/build/px4_sitl_default"),
        os.path.expanduser("~/src/px4_v118_test/build/px4_sitl_test"),
    ]
    for c in candidates:
        if c and (Path(c) / "bin/px4").is_file():
            return Path(c)
    raise RuntimeError("No PX4 v1.18 SITL build found (checked /dev/shm/px4_v118_build and ~/src/px4_v118_test)")


def make_concrete_texture(path, size=1024):
    """High-contrast multi-scale concrete texture so Gazebo 64x64 optical flow tracks cleanly (#16)."""
    rng = np.random.default_rng(7)

    def _noise(cell):
        small = rng.random((size // cell + 2, size // cell + 2))
        im = Image.fromarray((small * 255).astype(np.uint8)).resize(
            (size + 2 * cell, size + 2 * cell), Image.BICUBIC)
        return np.asarray(im, dtype=np.float32)[cell:cell + size, cell:cell + size] / 255.0

    img = 0.45 * _noise(64) + 0.35 * _noise(16) + 0.20 * _noise(4)
    img = (img - img.min()) / max(1e-6, img.max() - img.min())
    out = 55.0 + 155.0 * img
    out[::48, :] *= 0.55
    out[:, ::48] *= 0.55
    arr = out.clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).convert("RGB").save(str(path))


def sitl_boxes(case):
    room = [
        [-3.0, 0.0, 0.05, 5.5, 3.0],
        [8.5, 0.0, 0.05, 5.5, 3.0],
        [2.75, -5.5, 5.8, 0.05, 3.0],
        [2.75, 5.5, 5.8, 0.05, 3.0],
    ]
    if case == "sitl_crate_far":        # 18 x 14 m
        room = [[-3.0, 0.0, 0.05, 7.0, 3.0], [15.0, 0.0, 0.05, 7.0, 3.0], [6.0, -7.0, 9.05, 0.05, 3.0], [6.0, 7.0, 9.05, 0.05, 3.0]]
    if case == "sitl_hall_forward":     # the long way of the room lies in front of the nose
        for w in room:
            w[0] = -w[0]
    extra = {
        "sitl_obstacle_detour": [
            [2.6, 0.15, 0.25, 0.85, 2.2],
        ],
        "sitl_crate_far": [
            [4.5, 0.0, 0.5, 0.5, 2.2],
        ],
    }.get(case, [])
    return np.array(room + extra, dtype=float)


def sitl_mission(case):
    if case == "sitl_hall_forward":
        return mn.load_mission(str(ROOT / "sim/missions/hall_forward_6m.json"))
    if case == "sitl_patrol_rth":
        return {
            "id": "sitl_patrol_rth",
            "name": "SITL Patrol + Hover + RTH",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "accel_ms2": 0.70, "yaw_rate_deg_s": 15.0,
                         "accept_radius_m": 0.30, "timeout_s": 60.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 2.6, "e": 0.0, "agl": 1.05},
                {"type": "hover", "duration_s": 1.5, "agl": 1.05},
                {"type": "goto", "n": 2.6, "e": 2.0, "agl": 1.05},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
    if case == "sitl_obstacle_detour":
        return {
            "id": "sitl_obstacle_detour",
            "name": "SITL Obstacle Detour + RTH",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.50, "accel_ms2": 0.70, "yaw_rate_deg_s": 15.0,
                         "accept_radius_m": 0.35, "timeout_s": 90.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 4.8, "e": 0.0, "agl": 1.05},
                {"type": "hover", "duration_s": 1.0, "agl": 1.05},
                {"type": "goto", "n": 1.2, "e": -2.2, "agl": 1.05},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
    if case == "sitl_crate_far":
        m = dict(sitl_mission("sitl_patrol_rth"), id=case, name="SITL far goal behind a crate + RTH")
        m["geofence"] = dict(m["geofence"], radius_m=16.0)
        return dict(m, tasks=[{"type": "goto", "n": 12.0, "e": 0.0, "agl": 1.05}, m["tasks"][-1]])
    if case in SUDDEN_M:
        m = dict(sitl_mission("sitl_patrol_rth"), id=case)
        return dict(m, tasks=[{"type": "goto", "n": 6.3, "e": 0.0, "agl": 1.05}, m["tasks"][-1]])
    if case in HOME_DRIFT:
        return dict(sitl_mission("sitl_patrol_rth"), id=case)
    if case == "sitl_lidar_wire":
        return dict(sitl_mission("sitl_patrol_rth"), id=case)
    if case in SHEET_B_OFF:
        m = sitl_mission("sitl_inspect_deliver")
        del m["tasks"][1]
        m["tasks"][1]["marker"] = "B"
        return dict(m, id=case, name="SITL deliver over sheet B")
    if case == "sitl_inspect_deliver":
        return {
            "id": "sitl_inspect_deliver",
            "name": "SITL Inspect Yaw Scan + Deliver + RTH",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "accel_ms2": 0.70, "yaw_rate_deg_s": 15.0,
                         "accept_radius_m": 0.30, "timeout_s": 70.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 2.4, "e": -1.2, "agl": 1.10},
                {"type": "yaw_scan", "dwell_at_deg": [0, 90, 180, -90], "dwell_s": 0.5,
                 "yaw_rate_deg_s": 16.0, "agl": 1.10},
                {"type": "deliver_hover", "agl": 0.90, "settle_s": 0.6, "duration_s": 1.2,
                 "action_name": "release_payload"},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
    if case in ("sitl_pilot_override", "sitl_low_bat_rth"):
        return {
            "id": case,
            "name": "SITL Fault Scenario (%s)" % case,
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "accel_ms2": 0.70, "yaw_rate_deg_s": 15.0,
                         "accept_radius_m": 0.30, "timeout_s": 60.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 3.5, "e": 0.0, "agl": 1.05},
                {"type": "goto", "n": 3.5, "e": 2.5, "agl": 1.05},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
    raise ValueError("Unknown SITL case: %s" % case)


def write_sitl_world(world_dir, case):
    world_dir = Path(world_dir)
    world_dir.mkdir(parents=True, exist_ok=True)
    floor_tex = world_dir / "concrete_floor.png"
    wall_tex = world_dir / "wall_tex.png"
    if not floor_tex.exists():
        make_concrete_texture(floor_tex, size=1024)
    if not wall_tex.exists():
        rng = np.random.default_rng(13)
        warr = rng.normal(160, 18, (256, 256)).clip(80, 230).astype(np.uint8)
        Image.fromarray(warr).convert("RGB").save(str(wall_tex))

    tree = ET.parse(ROOT / "sim/worlds/indoor.sdf")
    w = tree.find("world")
    wname = "mission_" + case
    w.set("name", wname)
    inc = w.find("include")
    if inc is not None:
        w.remove(inc)
    room = ET.SubElement(w, "model", name="room")
    ET.SubElement(room, "static").text = "true"
    if case == "sitl_crate_far":
        floor = box_link("floor", 0.0, 6.0, -0.05, 14.5, 18.5, 0.1, floor_tex)
    else:
        floor = box_link("floor", 0.0, -2.75 if case == "sitl_hall_forward" else 2.75, -0.05, 11.5, 12.0, 0.1, floor_tex)
    room.append(ET.fromstring(floor))
    for i, (n, e, a, b, h) in enumerate(sitl_boxes(case)):
        room.append(ET.fromstring(box_link("obs%d" % i, e, n, h / 2.0, b * 2.0, a * 2.0, h, wall_tex)))
    if HOME_DRIFT.get(case, (0, True))[1]:
        room.append(ET.fromstring(box_link(
            "pad", 0.0, 0.0, 0.0005, 0.420, 0.297, 0.001, ROOT / "sim/rth/pad_A3.png", False, -np.pi / 2.0)))
    if SHEET_B_OFF.get(case):
        wp = sitl_mission(case)["tasks"][0]
        room.append(ET.fromstring(box_link(
            "pad_b", wp["e"] + SHEET_B_OFF[case][1], wp["n"] + SHEET_B_OFF[case][0], 0.0005, 0.420, 0.297, 0.001,
            ROOT / "sim/rth/pad_A3_B.png", False, -np.pi / 2.0)))
    sdf_path = world_dir / (wname + ".sdf")
    tree.write(sdf_path)
    return wname, sdf_path


def clearance_m(xy, obstacles):
    return float(np.linalg.norm(
        np.maximum(np.abs(np.asarray(xy) - obstacles[:, :2]) - obstacles[:, 2:4], 0.0),
        axis=1,
    ).min() - RADIUS)


def scan_cloud(ranges, a):
    valid = (ranges > 0.15) & (ranges < 7.99)
    return np.column_stack([np.cos(a[valid]), np.sin(a[valid])]) * ranges[valid, None]


class HomeMap(object):
    def __init__(self, points):
        self.grid = GridMap.build(points, min_hits=1)

    def offset(self, points, estimate, yaw):
        if np.linalg.norm(estimate) > 2.65:
            return None
        f = icp(self.grid, points, [float(estimate[0]), float(estimate[1]), float(yaw)], gate=0.85)
        if f and f["rank"] == 3 and f["inl"] > 0.55 and abs(oe.wrap_pi(f["pose"][2] - yaw)) < 0.12:
            if np.linalg.norm(f["pose"][:2] - estimate) <= 0.8:
                return (-float(f["pose"][0]), -float(f["pose"][1]))
        return None


class GzSensors(object):
    """Subscribes to Gazebo Harmonic ground truth, lidar, depth, rangefinder, and belly camera."""

    def __init__(self, instance, wname, case):
        from gz.msgs10.image_pb2 import Image as GzImage
        from gz.msgs10.laserscan_pb2 import LaserScan as GzScan
        from gz.msgs10.odometry_pb2 import Odometry as GzOdom
        from gz.transport13 import Node as GzNode

        self.node = GzNode()
        self.frames = {}
        self.obj = sitl_boxes(case)
        self.nearest = 99.0
        self.wps = [(tk["n"], tk["e"]) for tk in sitl_mission(case)["tasks"] if "n" in tk and "e" in tk]
        self.wp_near = [99.0] * len(self.wps)       # how near the drone came to each waypoint (home_ned)
        self.contacts = 0
        self.origin = None
        self.touch = None
        self.air = False
        self.gt_xy = np.zeros(2)
        self.gt_z = 0.0
        link = "/world/%s/model/rth_quad_%d/link/" % (wname, instance)
        self.node.subscribe(GzOdom, "/sim/ground_truth/odom", self._on_truth)
        for typ, topic, key in (
            (GzImage, "/rth/belly", "grey"),
            (GzImage, "/camera/depth/image", "depth"),
            (GzScan, link + "link/sensor/lidar_2d_v2/scan", "scan"),
            (GzScan, link + "lidar_sensor_link/sensor/lidar/scan", "range"),
        ):
            self.node.subscribe(typ, topic, lambda m, k=key: self._save(k, m))

    def _save(self, key, msg):
        st = msg.header.stamp
        self.frames[key] = (st.sec + st.nsec * 1e-9, msg)

    def _on_truth(self, msg):
        p = msg.pose.position
        # Gazebo world: x=East, y=North -> NED (n, e) = (p.y, p.x)
        xy = np.array([p.y, p.x], dtype=float)
        self.gt_xy = xy
        self.gt_z = float(p.z)
        clr = clearance_m(xy, self.obj)
        self.nearest = min(self.nearest, clr)
        self.wp_near = [min(d, math.hypot(xy[0] - w[0], xy[1] - w[1])) for d, w in zip(self.wp_near, self.wps)]
        if clr <= 0.0:
            self.contacts += 1
        if self.origin is None:
            self.origin = (xy.copy(), float(p.z))
        if p.z > self.origin[1] + 0.55:
            self.air = True
        if self.air and p.z <= self.origin[1] + 0.025 and self.touch is None:
            self.touch = float(np.linalg.norm(xy - self.origin[0]))
        self._save("truth", msg)

    def ready(self):
        return all(k in self.frames for k in ("truth", "depth", "scan", "range", "grey"))

    def read(self):
        return dict(self.frames)


class Perception:
    """The chain of obstacle_px4.py with its defaults: lidar + depth -> persist -> merge -> ObstacleFilter (without the doorway guard).

    Until 2026-12-24 this file had its own rule: "no depth return" was set to 6.0 m, exactly the range limit, so rounding made it 5.99 m or
    unknown at random, and unknown then beat a clear lidar. The drone stopped at every flicker. The drone's own code takes a clear lidar
    for clear: no sector was unknown in 12 flights, about 1100 s in the air (obstacle_distance in the FC logs of 2026-12-22 and -23)."""

    def __init__(self):
        self.filt = ObstacleFilter(max_cm=800, alpha=0.45, hold_s=0.6, release_cms=250.0)
        self.prev = self.prev_yaw = None
        self.bad = 0.0                                  # share of lidar packets that arrive damaged
        self.rng, self.bad_scan = np.random.default_rng(5), (None, None)

    def _damage(self, r, stamp):
        """nan for the arcs of lost packets: 14 per turn (ydlidar_s2.py, 85 packets/s at 6 Hz), new ones for every scan."""
        if self.bad_scan[0] != stamp:
            self.bad_scan = (stamp, self.rng.random(14) < self.bad)
        return np.where(self.bad_scan[1][np.arange(len(r)) * 14 // len(r)], np.nan, r)

    def __call__(self, data, h, roll, pitch, yaw=None, t=None):
        scan = data["scan"][1]
        r = np.asarray(scan.ranges, dtype=float)
        a, da = float(scan.angle_min), float(scan.angle_step)
        points = scan_cloud(r, -a - da * np.arange(len(r)))
        if self.bad > 0.0:
            r = self._damage(r, data["scan"][0])
        lid = lidar_bins(r, a, da, roll, pitch, h, kth=3, floor_margin=0.25, pair_m=0.15)
        depth = data["depth"][1]
        d = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
        du = np.where(np.isfinite(d) & (d > 0.0), np.minimum(d * 1000.0, 65535.0), 0.0).astype(np.uint16)
        fx = depth.width / (2.0 * math.tan(math.radians(43.5)))
        ob = Obstacles(fx, fx, depth.width / 2.0, depth.height / 2.0, depth.width, depth.height, step=2, cam_dz=0.22)
        raw = rebin_depth(ob.distances(du, roll, pitch, h), ob.off, ob.inc, ob.n, 600)
        if t is None:
            return points, merge(lid, raw)
        dy = 0.0 if self.prev_yaw is None else math.degrees(oe.wrap_pi(yaw - self.prev_yaw))
        dep = persist_depth(raw, self.prev, dy)
        self.prev, self.prev_yaw = raw, yaw
        return points, np.asarray(self.filt.update(merge(lid, dep), yaw, t, lidar_u16=lid), dtype=np.uint16)


def perception_from_gz(data, h, roll, pitch):
    """One picture and scan without memory (rl_px4_sitl_bench.py)."""
    return Perception()(data, h, roll, pitch)


# PX4 MAVLink custom main/sub mode -> VehicleStatus.nav_state mapping
def mav_mode_to_nav_state(custom_mode):
    main_m = (int(custom_mode) >> 16) & 0xFF
    sub_m = (int(custom_mode) >> 24) & 0xFF
    if main_m == 1:
        return oe.NAV_MANUAL
    if main_m == 2:
        return oe.NAV_ALTCTL
    if main_m == 3:
        return oe.NAV_POSCTL
    if main_m == 6:
        return oe.NAV_OFFBOARD
    if main_m == 7:
        return oe.NAV_STAB
    if main_m == 4:
        if sub_m == 2:
            return oe.NAV_AUTO_TAKEOFF
        if sub_m == 3:
            return oe.NAV_AUTO_LOITER
        if sub_m == 5:
            return oe.NAV_AUTO_RTL
        if sub_m == 6:
            return oe.NAV_AUTO_LAND
    return oe.NAV_POSCTL


class MavlinkSitlTransport(oe.OffboardTransport):
    """Bridges OffboardExecutive outputs directly to a live PX4 v1.18 SITL MAVLink endpoint."""

    def __init__(self, mav):
        self.m = mav
        self.boot_s = 0.0

    def publish_offboard_control_mode(self, t_s, position, velocity, acceleration=False,
                                      attitude=False, body_rate=False):
        # MAVLink SET_POSITION_TARGET_LOCAL_NED carries the mask directly per setpoint
        self._last_mode = (bool(position), bool(velocity))

    def publish_trajectory_setpoint(self, t_s, pos_ned=None, vel_ned=None, acc_ned=None,
                                    yaw=None, yawspeed=None):
        mode_pos, mode_vel = getattr(self, "_last_mode", (False, True))
        mask = 0
        # Ignore unused fields per MAVLink POSITION_TARGET_TYPEMASK
        px = py = pz = 0.0
        vx = vy = vz = 0.0
        if mode_pos and pos_ned is not None:
            px, py, pz = [float(v) for v in pos_ned]
        else:
            mask |= (1 | 2 | 4)
        if mode_vel and vel_ned is not None:
            vx, vy, vz = [float(v) for v in vel_ned]
        else:
            mask |= (8 | 16 | 32)
        mask |= (64 | 128 | 256)  # ignore accel
        if yaw is not None and math.isfinite(yaw):
            y_val = float(yaw)
        else:
            y_val = 0.0
            mask |= 1024
        if yawspeed is not None and math.isfinite(yawspeed):
            yr_val = float(yawspeed)
        else:
            yr_val = 0.0
            mask |= 2048
        self.m.mav.set_position_target_local_ned_send(
            int(self.boot_s * 1000.0),
            self.m.target_system,
            1,
            M.MAV_FRAME_LOCAL_NED,
            mask,
            px, py, pz,
            vx, vy, vz,
            0.0, 0.0, 0.0,
            y_val, yr_val,
        )

    def publish_vehicle_command(self, t_s, command, param1=0.0, param2=0.0, param3=0.0,
                                param4=0.0, param5=0.0, param6=0.0, param7=0.0):
        if int(command) == oe.CMD_COMPONENT_ARM_DISARM:
            raise RuntimeError("SAFETY VIOLATION: MavlinkSitlTransport refuses ARM/DISARM")
        self.m.mav.command_long_send(
            self.m.target_system,
            self.m.target_component,
            int(command),
            0,
            float(param1), float(param2), float(param3), float(param4),
            float(param5), float(param6), float(param7),
        )


def strip_ros_env(env):
    out = dict(env)
    for k in ("PATH", "LD_LIBRARY_PATH"):
        if k in out:
            parts = [p for p in out[k].split(":") if p and not p.startswith("/opt/ros/") and "/ros2_ws/" not in p]
            out[k] = ":".join(parts)
    for k in ("ROS_DISTRO", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH",
              "PYTHONPATH", "GZ_CONFIG_PATH"):
        out.pop(k, None)
    return out


_FALLBACK_NOGST_SERVER_CONFIG = """<server_config>
  <plugins>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-air-speed-system" name="gz::sim::systems::AirSpeed"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin entity_name="*" entity_type="world" filename="libOpticalFlowSystem.so" name="custom::OpticalFlowSystem"/>
  </plugins>
</server_config>
"""


def write_nogst_server_config(gz_env_path, dst_path):
    """Write a Gazebo server.config with libGstCameraSystem stripped so headless SITL NEVER streams RTP to UDP 5600/5601."""
    src_cfg = None
    try:
        for line in Path(gz_env_path).read_text().splitlines():
            s = line.strip()
            if s.startswith("export PX4_GZ_SERVER_CONFIG="):
                cand = Path(s.split("=", 1)[1].strip().strip("\"'"))
                if cand.is_file():
                    src_cfg = cand
                    break
    except OSError:
        pass
    if src_cfg is None and Path("/dev/shm/px4_v118_server_nogst.config").is_file():
        src_cfg = Path("/dev/shm/px4_v118_server_nogst.config")
    xml_text = src_cfg.read_text() if src_cfg is not None else _FALLBACK_NOGST_SERVER_CONFIG
    root = ET.fromstring(xml_text)
    plugins = root.find("plugins")
    if plugins is not None:
        for p in list(plugins):
            fn = (p.get("filename") or "").lower()
            nm = (p.get("name") or "").lower()
            if "gstcamera" in fn or "gstcamera" in nm:
                plugins.remove(p)
    ET.ElementTree(root).write(str(dst_path))
    return Path(dst_path)


class SitlSession(object):
    """Launches and cleanly tears down one isolated PX4 v1.18 + Gazebo Harmonic instance."""

    def __init__(self, px4_build, instance, world_dir, wname, log_path, extra_params=None, ros_domain=None, yaw_deg=0.0):
        self.yaw_deg = float(yaw_deg)
        self.px4_build = Path(px4_build)
        self.instance = int(instance)
        self.world_dir = Path(world_dir)
        self.wname = wname
        self.log_path = Path(log_path)
        self.extra_params = dict(extra_params or {})
        self.ros_domain = ros_domain
        self.gz_part = "mission_sitl_%d" % self.instance
        self.work = None
        self.proc = None
        self.log_f = None

    def start(self):
        self.work = Path(tempfile.mkdtemp(prefix="px4_mission_%d_" % self.instance, dir="/tmp"))
        rootfs = self.work / "rootfs"
        wd = rootfs / str(self.instance)
        wd.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.px4_build / "bin", self.work / "bin", symlinks=True)
        shutil.copytree(self.px4_build / "etc", self.work / "etc", symlinks=True)
        airframe_dst = self.work / "etc/init.d-posix/airframes/4050_gz_x500_full"
        if airframe_dst.is_symlink():       # the v1.17 build links it to the repo file
            airframe_dst.unlink()
        shutil.copy2(ROOT / "sim/airframes/4050_gz_x500_full", airframe_dst)
        shutil.copy2(self.px4_build / "rootfs/gz_env.sh", rootfs / "gz_env.sh")
        nogst_cfg = write_nogst_server_config(rootfs / "gz_env.sh", rootfs / "server_nogst.config")

        with open(rootfs / "gz_env.sh", "a") as f:
            f.write("\nexport PX4_GZ_MODELS=\"%s\"\n" % (ROOT / "sim/models"))
            f.write("export PX4_GZ_WORLDS=\"%s\"\n" % self.world_dir)
            f.write("export GZ_SIM_RESOURCE_PATH=\"%s:%s:$GZ_SIM_RESOURCE_PATH\"\n" % (
                ROOT / "sim/models", self.world_dir))
            f.write("export PX4_GZ_SERVER_CONFIG=\"%s\"\n" % nogst_cfg)
            f.write("export GZ_SIM_SERVER_CONFIG_PATH=\"%s\"\n" % nogst_cfg)
            f.write("export PX4_GZ_MODEL_POSE=\"0,0,0.28,0,0,%.9f\"\n" % math.radians(90.0 - self.yaw_deg))   # Gazebo ENU
            f.write("export PX4_PARAM_EKF2_OF_CTRL=1\n")
            f.write("export PX4_PARAM_COM_RC_IN_MODE=1\n")
            for ek, ev in self.extra_params.items():
                f.write("export PX4_PARAM_%s=%s\n" % (ek, ev))

        env = strip_ros_env(os.environ)
        env.update({
            "GZ_PARTITION": self.gz_part,
            "GZ_IP": "127.0.0.1",
            "GZ_SIM_SERVER_CONFIG_PATH": str(nogst_cfg),
            "HEADLESS": "1",
            "PX4_SYS_AUTOSTART": "4050",
            "PX4_SIM_MODEL": "gz_rth_quad",
            "PX4_GZ_WORLD": self.wname,
            "PX4_UXRCE_DDS_PORT": str(8888 + self.instance),
            "PX4_UXRCE_DDS_NS": "",
        })
        if self.ros_domain is not None:
            env["ROS_DOMAIN_ID"] = str(int(self.ros_domain))
        cmd = (
            ". '%s/gz_env.sh' && exec '%s/bin/px4' -i %d -d -s etc/init.d-posix/rcS -w '%s' '%s/etc'"
            % (rootfs, self.work, self.instance, wd, self.work)
        )
        self.log_f = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            ["bash", "-c", cmd],
            env=env, stdin=subprocess.DEVNULL, stdout=self.log_f, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait for px4-param ready
        pbin = str(self.work / "bin/px4-param")
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            r = subprocess.run([pbin, "--instance", str(self.instance), "show", "-q", "SYS_AUTOSTART"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            if r.returncode == 0:
                break
            time.sleep(1.0)
        else:
            raise RuntimeError("PX4 v1.18 SITL did not boot in 90 s (see %s)" % self.log_path)

        time.sleep(6.0)
        for k, v in PX4_SITL_PARAMS.items():
            subprocess.run([pbin, "--instance", str(self.instance), "set", k, v],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)

    def copy_ulog(self, dst):
        if not self.work:
            return
        wd = self.work / "rootfs" / str(self.instance) / "log"
        ulgs = sorted(wd.rglob("*.ulg"), key=lambda p: p.stat().st_mtime) if wd.exists() else []
        if ulgs:
            shutil.copy2(ulgs[-1], dst)

    def stop(self):
        try:
            if self.work and (self.work / "bin/px4-shutdown").exists():
                subprocess.run([str(self.work / "bin/px4-shutdown"), "--instance", str(self.instance)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
            self.proc = None
        # Kill any stray gz sim in our unique partition only
        for pdir in Path("/proc").glob("[0-9]*"):
            try:
                cmd = (pdir / "cmdline").read_bytes()
                if b"gz" not in cmd or b"sim" not in cmd:
                    continue
                env_b = (pdir / "environ").read_bytes()
                if ("GZ_PARTITION=" + self.gz_part).encode("utf-8") in env_b:
                    os.kill(int(pdir.name), signal.SIGKILL)
            except OSError:
                continue
        if self.log_f is not None:
            try:
                self.log_f.close()
            except OSError:
                pass
            self.log_f = None
        if self.work is not None:
            shutil.rmtree(self.work, ignore_errors=True)
            self.work = None


def run_sitl_case(px4_build, case, rep, out_dir, instance=5):
    """Run one real PX4 v1.18 + Gazebo Harmonic SITL mission case end-to-end."""
    cv2.setNumThreads(1)
    wdir = Path(tempfile.mkdtemp(prefix="mission_world_", dir="/tmp"))
    wname, _ = write_sitl_world(wdir, case)
    sess = SitlSession(px4_build, instance, wdir, wname, out_dir / ("%s_%d.px4.log" % (case, rep)),
                       yaw_deg=START_YAW_DEG.get(case, 0.0))
    try:
        sess.start()
        os.environ["GZ_PARTITION"] = sess.gz_part
        os.environ["GZ_IP"] = "127.0.0.1"
        sensors = GzSensors(instance, wname, case)
        mav = mavutil.mavlink_connection("udpin:127.0.0.1:%d" % (14540 + instance), source_system=255)
        mav.wait_heartbeat(timeout=45)

        state = {
            "armed": False,
            "nav_state": oe.NAV_POSCTL,
            "att": None,
            "local": None,
            "boot_s": 0.0,
            "sticks": (0, 0, 500, 0),  # MAVLink x, y, z(0..1000), r
            "last_ack": None,
            "landed_state": 1,  # MAV_LANDED_STATE_ON_GROUND
        }

        def tick_mav(step_s=0.05):
            end = state["boot_s"] + step_s
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                msg = mav.recv_match(blocking=True, timeout=0.04)
                if msg is None or msg.get_srcSystem() != mav.target_system:
                    continue
                k = msg.get_type()
                if k == "HEARTBEAT":
                    state["armed"] = bool(msg.base_mode & 128)
                    state["nav_state"] = mav_mode_to_nav_state(msg.custom_mode)
                elif k == "ATTITUDE":
                    state["att"] = msg
                elif k == "EXTENDED_SYS_STATE":
                    state["landed_state"] = int(msg.landed_state)
                elif k == "COMMAND_ACK":
                    state["last_ack"] = (int(msg.command), int(msg.result))
                elif k == "LOCAL_POSITION_NED":
                    state["local"] = msg
                    state["boot_s"] = msg.time_boot_ms * 0.001
                    if state["boot_s"] >= end:
                        mav.mav.manual_control_send(mav.target_system, *state["sticks"], 0)
                        return
            raise RuntimeError("No recent PX4 SITL LOCAL_POSITION_NED")

        def send_cmd(cmd, p1=0.0, p2=0.0, p3=0.0):
            mav.mav.command_long_send(mav.target_system, mav.target_component, cmd, 0, p1, p2, p3, 0, 0, 0, 0)

        # 1. Wait for EKF + Gazebo sensors to come up
        tick_mav()
        t_wait = state["boot_s"] + 12.0
        while state["boot_s"] < t_wait or not sensors.ready():
            tick_mav()

        # 2. Pilot-side arming & takeoff (NOTE: OffboardExecutive NEVER arms!)
        state["sticks"] = (0, 0, 0, 0)
        for _ in range(15):
            send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)  # POSCTL
            send_cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0, 0)
            for _ in range(15):
                tick_mav()
            if state["armed"]:
                break
        if not state["armed"]:
            raise RuntimeError("SITL FC failed to arm")

        # Initialize OffboardExecutive right at arming so HomeRecord captures arming pose!
        tr = MavlinkSitlTransport(mav)
        ex_cfg = oe.ExecConfig(
            dry_run=False,
            require_vio=False,      # Gazebo SITL flow + rangefinder (no OpenVINS process here)
            require_battery=True,
            require_rc=True,
            require_cmd_ack=True,
            geofence_radius_m=12.0,
            pad_guidance_enabled=case in HOME_DRIFT and case != "sitl_home_picture",
        )
        ex = oe.OffboardExecutive(config=ex_cfg, transport=tr)
        # Feed disarmed -> armed transition at takeoff spot
        lp0 = state["local"]
        att0 = state["att"]
        ex.update_local_position(state["boot_s"] - 0.1, lp0.x, lp0.y, lp0.z, 0, 0, 0, att0.yaw,
                                 dist_bottom=0.20, dist_bottom_valid=True)
        ex.update_status(state["boot_s"] - 0.1, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        ex.update_status(state["boot_s"], oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)

        # Pilot takes off with Auto.Takeoff (SB up) then switches to POSCTL (SB mid)
        state["sticks"] = (0, 0, 500, 0)
        send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)  # AUTO_TAKEOFF
        t_tko = state["boot_s"] + 20.0
        while state["boot_s"] < t_tko:
            tick_mav()
            h_now = float(sensors.read()["range"][1].ranges[0])
            if math.isfinite(h_now) and h_now > 0.90:
                break
        else:
            raise RuntimeError("SITL Auto.Takeoff failed to reach 0.90 m")

        # Switch to Position mode (SB mid) and settle 2 s
        send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)
        t_settle = state["boot_s"] + 2.0
        while state["boot_s"] < t_settle:
            tick_mav()

        # Build mission controller + pad detector + takeoff lidar home map
        mission = sitl_mission(case)
        hook_calls = []

        def payload_hook(task, obs):
            hook_calls.append({"t": round(float(obs["t"]), 2), "action": task["action_name"], "gt": sensors.gt_xy.tolist()})
            return "ok"

        nav_ctrl = mn.MissionNav(mission, payload_hook=payload_hook)
        det = Detector("A3", pinhole=True)
        det_b = Detector("A3", pinhole=True)
        det_b.want = "B"
        next_b = -1.0
        gates = {}
        sudden = {"p": None, "t": None, "near": 99.0, "vmax": 0.0, "v": 0.0, "hist": []}
        picture_t = None
        home_map = None
        mapped = None
        fix = None
        bins = np.full(72, 800, dtype=np.uint16)
        see = Perception()
        wps, wp_est = [], []        # waypoints from home (north, east), and how near the drone came by its own position
        next_scan = -1.0
        next_img = -1.0
        started = False
        mission_active_t = None
        fwd_m = 0.0
        rth_active_t = None
        entry_t0 = None
        entry_s = None
        pilot_flick_t = None
        pilot_cancel_lat_s = None
        cpu_ms = []

        t_end = state["boot_s"] + 160.0
        while state["boot_s"] < t_end:
            tick_mav(0.05)
            t = state["boot_s"]
            tr.boot_s = t
            data = sensors.read()
            h = float(data["range"][1].ranges[0])
            a = state["att"]
            lp = state["local"]
            if not math.isfinite(h):
                h = max(0.15, -(lp.z - ex.home["d"]) + ex.home["h_ground"])
            R = rotation(a.roll, a.pitch, a.yaw)

            # Update perception at ~10 Hz (scan + depth + HomeMap) and 5 Hz (pad)
            if case == "sitl_lidar_wire" and ex.active_mode == "rth":
                see.bad = 0.93 if t % 12.0 < 4.0 else 0.45
            if data["scan"][0] >= next_scan:
                pts, bins = see(data, h, a.roll, a.pitch, a.yaw, t)
                next_scan = data["scan"][0] + 0.08
                rel_xy = np.array([lp.x - ex.home["n"], lp.y - ex.home["e"]], dtype=float)
                if home_map is None and h >= 0.85:
                    home_map = HomeMap(pts.dot(R[:2, :2].T) + rel_xy)
                if home_map is not None:
                    mapped = home_map.offset(pts, rel_xy, a.yaw)

            if ex.state == oe.STATE_ACTIVE_RTH:
                r_act = ex._last_rth_action or {}
                stamp_g, img_g = data["grey"]
                if r_act.get("phase") in ("acquire", "descend") and stamp_g >= next_img and not r_act.get("fallback"):
                    g = np.frombuffer(img_g.data, np.uint8).reshape(img_g.height, img_g.width, -1)
                    g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
                    fix = det.update(g, h, R, stamp_g)
                    next_img = stamp_g + 0.19
                    if case in HOME_DRIFT:              # as offboard_node.py does it, with the time of the picture
                        ex.update_pad_fix(t, fix)
                        gates[ex._pad_gate_reason.split(":")[0]] = gates.get(ex._pad_gate_reason.split(":")[0], 0) + 1

            if ex.wants_marker():
                stamp_g, img_g = data["grey"]
                if stamp_g >= next_b:
                    g = np.frombuffer(img_g.data, np.uint8).reshape(img_g.height, img_g.width, -1)
                    g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
                    fb = det_b.update(g, h, R, stamp_g)
                    ex.update_marker_fix(t, fb)
                    if os.environ.get("MARKER_DUMP"):
                        cv2.imwrite("%s/%07.2f.png" % (os.environ["MARKER_DUMP"], t), g)
                        print("%.2f h %.2f rp %.1f %.1f yaw %.0f true %s fix %s gate %s" % (
                            t, h, math.degrees(a.roll), math.degrees(a.pitch), math.degrees(a.yaw), np.round(sensors.gt_xy, 2),
                            fb and (fb["ids"], round(fb["n"], 2), round(fb["e"], 2), fb["frames"]),
                            ex._pad_gate.evaluate(ex._marker_fix, t, t, a.roll, a.pitch, h, sheet="B")[1]))
                    next_b = stamp_g + 0.19

            # Scenario fault injections
            v_cell = 4.02
            if case == "sitl_low_bat_rth" and mission_active_t is not None and (t - mission_active_t) >= 6.0:
                v_cell = 3.55  # voltage sag triggers 3 s debounced auto-RTH

            rc_roll = 0.0
            sticks_moving = False
            if case == "sitl_pilot_override" and mission_active_t is not None and (t - mission_active_t) >= 4.0:
                if pilot_flick_t is None:
                    pilot_flick_t = t
                # Fast stick flick on MAVLink MANUAL_CONTROL (triggers real PX4 v1.18 MAN_OVERRIDE_SPD!)
                if (t - pilot_flick_t) < 0.6:
                    state["sticks"] = (0, 800, 500, 0)
                    rc_roll = 0.80
                    sticks_moving = True
                else:
                    state["sticks"] = (0, 0, 500, 0)
                    rc_roll = 0.0

            # Feed telemetry to OffboardExecutive
            ex.update_status(t, oe.ARMING_STATE_ARMED if state["armed"] else oe.ARMING_STATE_DISARMED,
                             state["nav_state"], False, True)
            ex.update_land_detected(t, landed=(state["landed_state"] == 1), ground_contact=(h < 0.25))
            off = (0.0, 0.0)
            if case in HOME_DRIFT and mission_active_t is not None:
                g = max(0.0, min(1.0, (t - mission_active_t - 5.0) / 20.0))
                off = (HOME_DRIFT[case][0][0] * g, HOME_DRIFT[case][0][1] * g)
                mapped = None
            ex.update_local_position(
                t, lp.x + off[0], lp.y + off[1], lp.z, lp.vx, lp.vy, lp.vz, a.yaw,
                xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                dist_bottom=h, dist_bottom_valid=math.isfinite(h),
            )
            if mission_active_t is not None:
                p_est = (lp.x + off[0] - ex.home["n"], lp.y + off[1] - ex.home["e"])
                wp_est = [min(d, math.hypot(p_est[0] - w[0], p_est[1] - w[1])) for d, w in zip(wp_est, wps)]
            ex.update_attitude(t, a.roll, a.pitch)      # on the drone: att_deg of .vio_px4.json
            ex.update_rc(t, roll=rc_roll, pitch=0.0, yaw=0.0, throttle=0.0, valid=True, sticks_moving=sticks_moving)
            ex.update_battery(t, voltage_v=v_cell * 4.0, remaining=0.75, cell_count=4, connected=True, warning=0)
            if case in SUDDEN_M and ex.state == oe.STATE_ACTIVE_RTH:
                sp = math.hypot(lp.vx, lp.vy)
                sudden["vmax"] = max(sudden["vmax"], sp)
                if sudden["p"] is None and sp > 0.8:
                    sudden.update(p=sensors.gt_xy + SUDDEN_M[case] * np.array([lp.vx, lp.vy]) / sp, t=t, v=sp)
                bins = np.array(bins)
                if sudden["p"] is not None and t - sudden["t"] < 6.0:
                    d = sudden["p"] - sensors.gt_xy
                    sudden["near"] = min(sudden["near"], float(np.hypot(*d)))
                    sudden["hist"].append((t, float(np.hypot(*d)), math.atan2(d[1], d[0]) - a.yaw))
                    old = [x for x in sudden["hist"] if x[0] <= t - 0.3]
                    if old:
                        k0 = int(round(math.degrees(old[-1][2]) / 5.0))
                        for k in (k0 - 1, k0, k0 + 1):
                            bins[k % 72] = min(int(bins[k % 72]), int(old[-1][1] * 100))
            ex.update_obstacles(t, bins)
            if case == "sitl_home_picture" and mission_active_t is not None:        # home_anchor.py: looks within 1.5 m, 3 fixes for a lock
                near = math.hypot(lp.x + off[0] - ex.home["n"], lp.y + off[1] - ex.home["e"]) < 1.5 and off[0] == HOME_DRIFT[case][0][0]
                picture_t = (picture_t or t) if near or picture_t else None
                seen = picture_t is not None and t - picture_t > 1.5
                ex.update_home_anchor(t, dict(ok=seen, ready=True, inside=near, err_n=off[0] if seen else None, err_e=off[1] if seen else None,
                                              lock_age_s=0.1, snap_age_s=0.1))
            if case in HOME_DRIFT:
                ex._overhead_clear = True
            else:
                ex.update_rth_perception(mapped=mapped, pad_fix=fix, overhead_clear=True)
            if state["last_ack"] is not None:
                ex.update_command_ack(t, state["last_ack"][0], state["last_ack"][1])
                state["last_ack"] = None

            if not started:
                ok, msg = ex.start_mission(t, nav_ctrl)
                if not ok:
                    raise RuntimeError("OffboardExecutive rejected mission start: %s" % msg)
                started = True
                hy0 = ex.home["yaw"] if mission.get("frame") == "home_heading" else 0.0
                wps = [(k["n"] * math.cos(hy0) - k["e"] * math.sin(hy0), k["n"] * math.sin(hy0) + k["e"] * math.cos(hy0))
                       for k in mission["tasks"] if "n" in k and "e" in k]
                wp_est = [99.0] * len(wps)
                trace = []      # MISSION_TRACE=1: every step of the mission, for replaying the planner
                entry_t0 = t

            hy = ex.home["yaw"]
            fwd_m = max(fwd_m, (lp.x - ex.home["n"]) * math.cos(hy) + (lp.y - ex.home["e"]) * math.sin(hy))
            tic = time.perf_counter()
            ex.step(t)
            cpu_ms.append((time.perf_counter() - tic) * 1000.0)
            if os.environ.get("MISSION_TRACE") and ex.state == oe.STATE_ACTIVE_MISSION:
                nv, ac = ex.mission_ctrl, getattr(ex, "_last_mission_action", None) or {}
                trace.append(dict(t=t, x=lp.x, y=lp.y, vx=lp.vx, vy=lp.vy, yaw=a.yaw, h=h, bins=np.array(bins).tolist(), phase=getattr(nv, "phase", ""),
                                  plan=getattr(nv, "_plan_note", ""), det=len(getattr(nv, "_detour_path", [])),
                                  margin=nv.grid.margin_m if nv.grid is not None else 0.0, act={k: v for k, v in ac.items() if isinstance(v, (int, float, str, bool))}))

            if ex.state == oe.STATE_ACTIVE_MISSION and mission_active_t is None:
                mission_active_t = t
                entry_s = t - entry_t0
            if ex.state == oe.STATE_ACTIVE_RTH and rth_active_t is None:
                rth_active_t = t

            if case == "sitl_pilot_override" and pilot_flick_t is not None:
                if ex.state == oe.STATE_CANCELLED and pilot_cancel_lat_s is None:
                    pilot_cancel_lat_s = t - pilot_flick_t
                if (t - pilot_flick_t) >= 2.0:
                    # Pilot safely lands in Position/Land mode after override verified
                    send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                    break

            if ex.state == oe.STATE_IDLE and rth_active_t is not None:
                break
            if ex.state in (oe.STATE_FAULT, oe.STATE_HOLDING, oe.STATE_PREFLIGHT_FAIL):
                # Safely land the SITL drone before ending
                send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                break

        # Wait for landing & disarm if still armed
        t_dis = state["boot_s"] + 30.0
        while state["armed"] and state["boot_s"] < t_dis:
            tick_mav(0.1)

        sess.copy_ulog(out_dir / ("%s_%d.ulg" % (case, rep)))
        if started and trace:
            (out_dir / ("%s_%d.trace.json" % (case, rep))).write_text(json.dumps(trace))
        landed = (not state["armed"]) and (sensors.touch is not None)
        land_err = float(sensors.touch) if landed else None

        if case == "sitl_pilot_override":
            passed = (ex.state == oe.STATE_CANCELLED and pilot_cancel_lat_s is not None
                      and pilot_cancel_lat_s <= 0.30 and sensors.contacts == 0
                      and sensors.nearest >= 0.45 and landed)
            # Pilot landed in-place after takeover (not an autonomous RTH home landing)
            land_err = None
            note = "cancel_lat=%.3f s entry=%.2f s" % (
                pilot_cancel_lat_s if pilot_cancel_lat_s is not None else -1.0,
                entry_s if entry_s is not None else -1.0)
        elif case == "sitl_low_bat_rth":
            passed = (landed and ex.state == oe.STATE_IDLE and rth_active_t is not None
                      and sensors.contacts == 0 and sensors.nearest >= 0.45
                      and (land_err is not None and land_err <= 0.35))
            note = "auto_rth_t=%.1f s land_err=%.3f m" % (rth_active_t or -1.0, land_err or -1.0)
        elif case == "sitl_hall_forward":
            yaw0 = math.degrees(ex.home["yaw"])
            passed = (landed and ex.state == oe.STATE_IDLE and sensors.contacts == 0 and sensors.nearest >= 0.45
                      and abs(oe.wrap_pi(math.radians(yaw0 - START_YAW_DEG[case]))) < math.radians(15.0)
                      and 5.5 <= fwd_m <= 6.6 and land_err is not None and land_err <= 0.35)
            note = "nose=%.0f deg forward=%.2f m land_err=%.3f m entry=%.2f s" % (yaw0, fwd_m, land_err or -1.0, entry_s or -1.0)
        elif case in SUDDEN_M:
            passed = (landed and ex.state == oe.STATE_IDLE and sensors.contacts == 0 and sudden["near"] >= 0.70 and land_err <= 0.35)
            note = "at %.2f m/s something appeared %.1f m ahead: closest %.2f m (centre), top speed %.2f m/s" % (
                sudden["v"], SUDDEN_M[case], sudden["near"], sudden["vmax"])
        elif case in HOME_DRIFT:
            d = math.hypot(*HOME_DRIFT[case][0])
            # without a sheet the drone lands where it believes home is, and SITL's GPS position is itself 0.1-0.7 m from the truth
            # (EKF against ground truth at touchdown): 7 runs on 2026-12-24 landed 0.17-0.41 m further off than the shift alone
            want = land_err is not None and land_err <= (0.30 if HOME_DRIFT[case][1] else 0.70 if case == "sitl_home_picture" else d + 0.60)
            passed = landed and ex.state == oe.STATE_IDLE and sensors.contacts == 0 and sensors.nearest >= 0.45 and want
            note = "position %.2f m wrong at home, tier %s" % (d, ex._last_rth_landing_tier)
            print("\n".join(str(e) for e in list(ex.events)[-14:]), gates)
        elif case in SHEET_B_OFF:
            back = landed and ex.state == oe.STATE_IDLE and sensors.contacts == 0 and sensors.nearest >= 0.45 and land_err <= 0.35
            if SHEET_B_OFF[case] is None:
                passed = back and not hook_calls
                note = "delivered %d times without a sheet, land_err=%.3f m" % (len(hook_calls), land_err or -1.0)
            else:
                wp = mission["tasks"][0]
                miss = math.hypot(hook_calls[0]["gt"][0] - wp["n"] - SHEET_B_OFF[case][0],
                                  hook_calls[0]["gt"][1] - wp["e"] - SHEET_B_OFF[case][1]) if hook_calls else 99.0
                passed = back and len(hook_calls) == 1 and miss <= 0.20
                note = "sheet %.2f m from the waypoint, delivered %.3f m from its centre, land_err=%.3f m" % (
                    math.hypot(*SHEET_B_OFF[case]), miss, land_err or -1.0)
            print("\n".join(e if isinstance(e, str) else str(e) for e in ex.events if "arker" in str(e)))
        elif case == "sitl_inspect_deliver":
            passed = (landed and ex.state == oe.STATE_IDLE and len(hook_calls) == 1
                      and sensors.contacts == 0 and sensors.nearest >= 0.45
                      and (land_err is not None and land_err <= 0.35))
            note = "hooks=%d land_err=%.3f m entry=%.2f s" % (len(hook_calls), land_err or -1.0, entry_s or -1.0)
        else:
            passed = (landed and ex.state == oe.STATE_IDLE and sensors.contacts == 0
                      and sensors.nearest >= 0.45 and (land_err is not None and land_err <= 0.35))
            note = "land_err=%.3f m entry=%.2f s bc=%d" % (
                land_err or -1.0, entry_s or -1.0, len(ex.breadcrumbs.points))

        # A mission that gives up and lands well at home is no pass (until 2026-12-24 it was): the drone must have been at each waypoint,
        # by its own position (what the planner can be blamed for). wp_true_m = by the simulator, with the drift of the position added.
        if case not in ("sitl_pilot_override", "sitl_low_bat_rth"):
            if wp_est and max(wp_est) > 0.50:
                passed = False
                note += " NOT REACHED: %.1f m short of a waypoint" % max(wp_est)
                print("\n".join(str(e) for e in list(ex.events)[-14:]))
        return {
            "engine": "px4-v118-gazebo",
            "case": case,
            "rep": int(rep),
            "wp_nearest_m": [round(float(x), 3) for x in wp_est],
            "wp_true_m": [round(float(x), 3) for x in sensors.wp_near],
            "passed": bool(passed),
            "landed": bool(landed),
            "land_err_m": round(land_err, 4) if land_err is not None else None,
            "clearance_m": round(float(sensors.nearest), 4),
            "contacts": int(sensors.contacts),
            "final_state": ex.state,
            "last_reason": ex.last_reason,
            "entry_s": round(entry_s, 3) if entry_s is not None else None,
            "breadcrumbs_n": len(ex.breadcrumbs.points),
            "hook_calls": hook_calls,
            "cpu_mean_ms": round(float(np.mean(cpu_ms)), 3) if cpu_ms else None,
            "cpu_p95_ms": round(float(np.percentile(cpu_ms, 95)), 3) if cpu_ms else None,
            "note": note,
        }
    finally:
        sess.stop()
        shutil.rmtree(wdir, ignore_errors=True)


def run_dds_smoke(px4_build, rep, out_dir, instance=6):
    """Live end-to-end ROS 2 uXRCE-DDS verification of real/jetson/offboard_node.py + HTTP :1468x.

    Boots PX4 v1.18 + Gazebo Harmonic + MicroXRCEAgent + offboard_node.py --enable-live (using
    /dev/shm/px4_msgs_v118/install/setup.bash), arms and takes off in Position/Takeoff mode,
    uploads & starts a 2-waypoint + hover + land mission over HTTP POST /mission/upload & /mission/start,
    and verifies .offboard.json state progression + ground-truth clearance and touchdown!
    """
    agent_bin = Path("/home/neifui/Desktop/jetson/install/agent/bin/MicroXRCEAgent")
    v118_setup = Path("/dev/shm/px4_msgs_v118/install/setup.bash")
    if not agent_bin.exists() or not v118_setup.exists():
        raise RuntimeError("DDS smoke requires %s and %s" % (agent_bin, v118_setup))

    wdir = Path(tempfile.mkdtemp(prefix="mission_dds_world_", dir="/tmp"))
    wname, _ = write_sitl_world(wdir, "sitl_patrol_rth")
    dds_port = 8888 + int(instance)
    ros_domain = 20 + int(instance)
    http_port = 14680 + int(instance)
    sess = SitlSession(
        px4_build, instance, wdir, wname, out_dir / ("dds_smoke_%d.px4.log" % rep),
        extra_params={"UXRCE_DDS_DOM_ID": str(ros_domain), "UXRCE_DDS_PTCFG": "1"},
        ros_domain=ros_domain,
    )
    state_json = out_dir / ("dds_smoke_%d.offboard.json" % rep)
    obs_json = out_dir / ("dds_smoke_%d.obstacles.json" % rep)
    agent_proc = None
    node_proc = None
    agent_log = None
    node_log = None
    try:
        sess.start()
        os.environ["GZ_PARTITION"] = sess.gz_part
        os.environ["GZ_IP"] = "127.0.0.1"
        sensors = GzSensors(instance, wname, "sitl_patrol_rth")

        # Start MicroXRCEAgent on our isolated UDP port & ROS_DOMAIN_ID
        ros_env = dict(os.environ)
        ros_env["ROS_DOMAIN_ID"] = str(ros_domain)
        ros_env["ROS_LOCALHOST_ONLY"] = "1"
        agent_lib = str(agent_bin.parent.parent / "lib")
        ros_env["LD_LIBRARY_PATH"] = agent_lib + (":" + ros_env["LD_LIBRARY_PATH"] if ros_env.get("LD_LIBRARY_PATH") else "")
        agent_log = open(out_dir / ("dds_smoke_%d.agent.log" % rep), "w")
        agent_proc = subprocess.Popen(
            [str(agent_bin), "udp4", "-p", str(dds_port)],
            env=ros_env, stdin=subprocess.DEVNULL, stdout=agent_log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        time.sleep(1.5)

        # Write fresh clear obstacle JSON (simulating obstacle_px4.py -> /dev/shm)
        oe.write_status_atomic(str(obs_json), {"t": time.time(), "bins": [800] * 72, "lidar": True, "depth": True})

        # Start real/jetson/offboard_node.py --enable-live (with v1.18 px4_msgs overlay!)
        node_log = open(out_dir / ("dds_smoke_%d.node.log" % rep), "w")
        node_cmd = (
            "source /opt/ros/jazzy/setup.bash && source '%s' && "
            "exec python3 -u '%s/real/jetson/offboard_node.py' --enable-live --poll-hz 0 "
            "--http-port %d --state-file '%s' --obs-state '%s' --vio-state '' "
            "--no-vio-req --no-bat-req"
            % (v118_setup, ROOT, http_port, state_json, obs_json)
        )
        node_proc = subprocess.Popen(
            ["bash", "-c", node_cmd],
            env=ros_env, stdin=subprocess.DEVNULL, stdout=node_log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Connect MAVLink ONLY for pilot-side arm + takeoff + stick centering (just like a real RC pilot)
        mav = mavutil.mavlink_connection("udpin:127.0.0.1:%d" % (14540 + instance), source_system=255)
        mav.wait_heartbeat(timeout=45)
        st_m = {"armed": False, "boot_s": 0.0, "sticks": (0, 0, 0, 0)}

        def tick_pilot(step_s=0.05):
            end = st_m["boot_s"] + step_s
            dl = time.monotonic() + 10.0
            while time.monotonic() < dl:
                msg = mav.recv_match(blocking=True, timeout=0.04)
                if msg is None or msg.get_srcSystem() != mav.target_system:
                    continue
                k = msg.get_type()
                if k == "HEARTBEAT":
                    st_m["armed"] = bool(msg.base_mode & 128)
                elif k == "LOCAL_POSITION_NED":
                    st_m["boot_s"] = msg.time_boot_ms * 0.001
                    if st_m["boot_s"] >= end:
                        mav.mav.manual_control_send(mav.target_system, *st_m["sticks"], 0)
                        return
            raise RuntimeError("DDS smoke: no LOCAL_POSITION_NED")

        def pilot_cmd(cmd, p1=0.0, p2=0.0, p3=0.0):
            mav.mav.command_long_send(mav.target_system, mav.target_component, cmd, 0, p1, p2, p3, 0, 0, 0, 0)

        def http_post(path, payload):
            req = urllib.request.Request(
                "http://127.0.0.1:%d%s" % (http_port, path),
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        tick_pilot()
        t_w = st_m["boot_s"] + 12.0
        while st_m["boot_s"] < t_w or not sensors.ready():
            tick_pilot()

        # Pilot arms & takes off to > 0.90 m, switches to POSCTL (SB middle)
        st_m["sticks"] = (0, 0, 0, 0)
        for _ in range(15):
            pilot_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)
            pilot_cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0, 0)
            for _ in range(15):
                tick_pilot()
            if st_m["armed"]:
                break
        assert st_m["armed"], "DDS smoke failed to arm"
        st_m["sticks"] = (0, 0, 500, 0)
        pilot_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)
        t_tko = st_m["boot_s"] + 20.0
        while st_m["boot_s"] < t_tko:
            tick_pilot()
            if float(sensors.read()["range"][1].ranges[0]) > 0.90:
                break
        pilot_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)
        # Wait up to 8 s for offboard_node.py to receive fresh DDS telemetry and report ready.ok == True
        t_rdy = st_m["boot_s"] + 8.0
        last_ready = None
        while st_m["boot_s"] < t_rdy:
            oe.write_status_atomic(str(obs_json), {"t": time.time(), "bins": [800] * 72, "lidar": True, "depth": True})
            tick_pilot(0.05)
            if state_json.exists():
                try:
                    last_ready = json.loads(state_json.read_text()).get("ready")
                    if last_ready and last_ready.get("ok"):
                        break
                except ValueError:
                    pass
        if not (last_ready and last_ready.get("ok")):
            raise RuntimeError("DDS smoke: offboard_node never became ready: %s" % last_ready)

        # Upload & start a real 2-waypoint + hover + land mission over HTTP :1468x -> uXRCE-DDS!
        dds_mission = {
            "id": "dds_live_smoke",
            "name": "DDS Live Smoke Mission",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "accel_ms2": 0.70, "yaw_rate_deg_s": 16.0,
                         "accept_radius_m": 0.30, "timeout_s": 45.0, "abort_policy": "land"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 2.0, "e": 0.0, "agl": 1.05},
                {"type": "hover", "duration_s": 1.0, "agl": 1.05},
                {"type": "goto", "n": 0.0, "e": 0.0, "agl": 1.05},
                {"type": "land", "settle_s": 0.5},
            ],
        }
        c_up, b_up = http_post("/mission/upload", {"mission": dds_mission})
        assert c_up == 200 and b_up["ok"], "upload failed: %s" % b_up
        c_st, b_st = http_post("/mission/start", {})
        assert c_st == 200 and b_st["ok"], "start failed: %s" % b_st

        seen_states = []
        max_n = 0.0
        t_lim = st_m["boot_s"] + 90.0
        while st_m["boot_s"] < t_lim:
            oe.write_status_atomic(str(obs_json), {"t": time.time(), "bins": [800] * 72, "lidar": True, "depth": True})
            tick_pilot(0.05)
            max_n = max(max_n, float(sensors.gt_xy[0]))
            if state_json.exists():
                try:
                    sj = json.loads(state_json.read_text())
                    s_now = sj.get("state")
                    if s_now and (not seen_states or seen_states[-1] != s_now):
                        seen_states.append(s_now)
                except ValueError:
                    pass
            if not st_m["armed"] and "LANDING" in seen_states:
                break

        sess.copy_ulog(out_dir / ("dds_smoke_%d.ulg" % rep))
        landed = (not st_m["armed"]) and (sensors.touch is not None)
        land_err = float(sensors.touch) if landed else None
        passed = (
            landed and max_n >= 1.6 and "ENTERING" in seen_states
            and "ACTIVE_MISSION" in seen_states and "LANDING" in seen_states
            and sensors.contacts == 0 and sensors.nearest >= 0.45
        )
        return {
            "engine": "px4-v118-dds-gazebo",
            "case": "sitl_dds_offboard_node",
            "rep": int(rep),
            "passed": bool(passed),
            "landed": bool(landed),
            "land_err_m": round(land_err, 4) if land_err is not None else None,
            "clearance_m": round(float(sensors.nearest), 4),
            "contacts": int(sensors.contacts),
            "states": seen_states,
            "max_n_m": round(max_n, 3),
            "note": "states=%s max_n=%.2fm land_err=%s" % (
                "->".join(seen_states), max_n, ("%.3fm" % land_err) if land_err is not None else "None"),
        }
    finally:
        for p in (node_proc, agent_proc):
            if p is not None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=3.0)
                except Exception:  # noqa: BLE001
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:  # noqa: BLE001
                        pass
        for lf in (node_log, agent_log):
            if lf is not None:
                try:
                    lf.close()
                except OSError:
                    pass
        sess.stop()
        shutil.rmtree(wdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="Output directory for JSON + ULog results")
    ap.add_argument("--case", choices=SITL_CASES, help="Run only one SITL scenario")
    ap.add_argument("--dds-smoke", action="store_true",
                    help="Also run live ROS 2 uXRCE-DDS offboard_node.py + HTTP :1468x smoke test")
    ap.add_argument("--dds-only", action="store_true", help="Run ONLY the live uXRCE-DDS offboard_node.py smoke test")
    ap.add_argument("--reps", type=int, default=2, help="Repeats per scenario (default 2)")
    ap.add_argument("--instance", type=int, default=5, help="PX4 SITL instance number (default 5 to avoid slot 0-2)")
    ap.add_argument("--px4-build", default=None, help="Path to PX4 v1.18 build dir (default /dev/shm/px4_v118_build)")
    args = ap.parse_args()

    px4_build = find_px4_build(args.px4_build)
    args.out.mkdir(parents=True, exist_ok=True)
    all_ok = True

    if not args.dds_only:
        cases = [args.case] if args.case else SITL_CASES
        for c in cases:
            for r in range(args.reps):
                print("[mission_sitl] running %s rep=%d (px4=%s, inst=%d)..." % (c, r, px4_build, args.instance), flush=True)
                row = run_sitl_case(px4_build, c, r, args.out, instance=args.instance)
                (args.out / ("%s_%d.json" % (c, r))).write_text(json.dumps(row, indent=2))
                tag = "PASS" if row["passed"] else "FAIL"
                if not row["passed"]:
                    all_ok = False
                print("%-22s rep=%d %-4s clr=%.3fm contacts=%d land_err=%s %s" % (
                    c, r, tag, row["clearance_m"], row["contacts"],
                    ("%.4fm" % row["land_err_m"]) if row["land_err_m"] is not None else "None",
                    row["note"]), flush=True)

    if args.dds_smoke or args.dds_only:
        for r in range(args.reps):
            print("[mission_sitl] running sitl_dds_offboard_node rep=%d (inst=%d)..." % (r, args.instance + 1), flush=True)
            row = run_dds_smoke(px4_build, r, args.out, instance=args.instance + 1)
            (args.out / ("sitl_dds_offboard_node_%d.json" % r)).write_text(json.dumps(row, indent=2))
            tag = "PASS" if row["passed"] else "FAIL"
            if not row["passed"]:
                all_ok = False
            print("%-22s rep=%d %-4s clr=%.3fm contacts=%d %s" % (
                "sitl_dds_offboard_node", r, tag, row["clearance_m"], row["contacts"], row["note"]), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
