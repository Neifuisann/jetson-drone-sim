#!/usr/bin/env python3
"""PX4 v1.18 + Gazebo Harmonic RL-Nav Closed-Loop Benchmark Harness (Offline 2.5D + Live SITL).

Closes the docs/rl-policy.md:31 evaluation gap by benchmarking exported RL policies
(`baseline_90m` = rl/general_nav_policy.npz, `run_v2_200m` = run_v2/rd_nav_policy.npz,
`run_v3_350m` when present, or custom `--policy name=path`) head-to-head against
`MissionNav` A* through the EXACT production `OffboardExecutive` + `GeneralNavController` +
`SafetyShield` stack (#8 contract).

Two execution modes share the exact same 6 2.5D indoor scenarios, sensor conventions, and
scoring metrics:
  1. --offline (default): Fast deterministic 20 Hz 2.5D kinematic + Kakute H7 velocity-lag +
     360-deg lidar (z > h+0.07 m) + +-40-deg D430 depth (sees 0.65 m low tables!) + 0.80 m
     VIO/EKF drift benchmark. Runs all controllers x all 6 scenarios in a few seconds with
     zero ROS/Gazebo dependencies and zero SSD writes.
  2. --sitl: Real PX4 v1.18 + Gazebo Harmonic 8.x closed-loop runner using the MissionSitl
     staging pattern in /dev/shm (mandatory no-GstCameraSystem server.config so headless
     SITL NEVER streams RTP to UDP 5600/5601), real Gazebo lidar + D430 depth + optical-flow
     concrete floor, OffboardExecutive 2.0 s pre-stream + ACK verification, and automatic
     staging/ULog cleanup.

Usage:
  # Offline A/B benchmark (baseline_90m vs run_v2_200m [vs run_v3_350m] vs mission_astar):
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/rl_px4_sitl_bench.py --offline

  # Offline A/B also comparing raw (unshielded) RL vs SafetyShield:
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/rl_px4_sitl_bench.py --offline --include-raw

  # Live PX4 v1.18 + Gazebo Harmonic SITL (serialized, one scenario at a time):
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/rl_px4_sitl_bench.py --sitl \
      --px4-build /dev/shm/px4_sitl_build --scenarios cluttered_room u_trap_detour \
      --out /dev/shm/rl_px4_sitl_out

  # Verify SITL staging + SDF + no-GstCameraSystem config without spawning Gazebo:
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/rl_px4_sitl_bench.py --sitl --dry-run-stage

SAFETY: SITL loopback only (127.0.0.1). Never touches physical hardware or FC parameters on USB.
"""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree as ET

import numpy as np

# Ensure any downstream pymavlink import selects MAVLink 2.0 (required for VISION_POSITION_ESTIMATE covariance)
os.environ.setdefault("MAVLINK20", "1")

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "real/jetson", ROOT / "real/loopclose", ROOT / "scripts", ROOT):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import mission_nav as mn  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rl_policy_np as rp  # noqa: E402
from obstacle_px4 import lidar_bins as obs_lidar_bins, merge as obs_merge  # noqa: E402

RADIUS = 0.40       # conservative Tarot T810 swept radius (m)
TARGET_H = 1.05     # indoor hover/cruise AGL (m)
H_GROUND = 0.196    # rangefinder height on landing gear (m)

DEFAULT_POLICIES = (
    ("baseline_90m", str(ROOT / "rl/general_nav_policy.npz")),
    ("run_v2_200m", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v2/rd_nav_policy.npz")),
    ("run_v3_350m", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v3/rd_nav_policy.npz")),
    ("run_v4_400m", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v4/rd_nav_policy.npz")),
    ("run_v5_gru", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v5_gru/rd_v5_gru_policy.npz")),
    ("run_v5_gru_b", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v5_gru_b/rd_v5_gru_policy.npz")),
)

SCENARIO_NAMES = (
    "cluttered_room",
    "u_trap_detour",
    "corridor_bend",
    "low_table_slalom",
    "vio_drift_0p8m",
    "rth_cluttered_return",
)

# Active Kakute H7 PX4 v1.18 SITL parameters (matched to mission_sitl_test.py / log13-log27)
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

# Realistic EV horizontal position aiding (matches VIO+lidar supervisor in SITL so zero-drift
# rooms stay < 0.10 m EKF error instead of 1.0+ m optical-flow-only drift, #187 Finding #3).
PX4_SITL_EV_PARAMS = {
    "EKF2_EV_CTRL": "1",        # bit 0 = horizontal position (height stays on rangefinder, yaw on compass)
    "EKF2_EV_QMIN": "0",        # MAVLink VISION_POSITION_ESTIMATE sets vehicle_odometry.quality = 0
    "EKF2_EV_NOISE_MD": "0",    # use max(msg covariance, EKF2_EVP_NOISE)
    "EKF2_EVP_NOISE": "0.05",   # 5 cm horizontal EV std
    "EKF2_EVP_GATE": "5.0",
    "EKF2_EV_DELAY": "0.0",
}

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


# ----------------------------------------------------------------------
# 2.5D Indoor Scenarios (shared verbatim between --offline and --sitl)
# ----------------------------------------------------------------------

def _wall_boxes(n_min, n_max, e_min, e_max, wall_h=3.0, thick=0.10):
    cn = 0.5 * (n_min + n_max)
    ce = 0.5 * (e_min + e_max)
    hn = 0.5 * (n_max - n_min)
    he = 0.5 * (e_max - e_min)
    ht = 0.5 * thick
    return [
        [n_min - ht, ce, ht, he + thick, wall_h],
        [n_max + ht, ce, ht, he + thick, wall_h],
        [cn, e_min - ht, hn + thick, ht, wall_h],
        [cn, e_max + ht, hn + thick, ht, wall_h],
    ]


def get_scenario(name):
    """Return a 2.5D indoor benchmark scenario dict.

    Obstacles are [n, e, half_n, half_e, top_z] in home_ned (metres).
    - Lidar at AGL h sees boxes with top_z > h + 0.07 m.
    - Forward +-40 deg D430 depth sees boxes with top_z > 0.25 m (including 0.65 m low tables).
    - Drone spawns at (0.0, 0.0) facing North (yaw = 0.0 rad).
    """
    if name == "cluttered_room":
        bounds = (-2.4, 9.6, -5.0, 5.0)
        extra = [
            [2.4, -0.25, 0.28, 0.45, 2.4],   # pillar blocking direct sightline
            [5.4, 0.20, 0.30, 0.65, 2.4],    # central rack (>= 2.4 m from pillar 1)
            [5.6, -3.20, 0.30, 0.30, 2.4],   # west pillar (>= 2.4 m from central rack)
            [2.8, 3.00, 0.30, 0.40, 2.4],    # east rack (>= 2.4 m from pillar 1)
        ]
        goals = [(4.0, -2.2, rp.POINT), (7.6, 1.8, rp.FINAL)]
        return {
            "name": name,
            "description": "Cluttered 12.0x10.0 m indoor room with 4 racks/pillars and 2-leg slalom",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.0, 0.0], dtype=float),
            "yaw_bias_rad": 0.0,
            "timeout_s": 60.0,
            "geofence_r": 12.0,
        }

    if name == "u_trap_detour":
        bounds = (-2.4, 9.0, -5.2, 5.2)
        # U-shaped pocket directly ahead at n=3.0 m with side wings reaching back to n=1.6 m
        extra = [
            [3.0, 0.0, 0.15, 1.55, 2.4],     # back wall of U-trap
            [2.3, -1.45, 0.70, 0.15, 2.4],   # west wing
            [2.3, 1.45, 0.70, 0.15, 2.4],    # east wing
            [5.6, 3.1, 0.28, 0.28, 2.4],     # secondary pillar on east bypass
        ]
        goals = [(6.8, 0.0, rp.FINAL)]
        return {
            "name": name,
            "description": "U-shaped dead-end pocket requiring lateral escape & detour to (6.8, 0.0)",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.0, 0.0], dtype=float),
            "yaw_bias_rad": 0.0,
            "timeout_s": 60.0,
            "geofence_r": 12.0,
        }

    if name == "corridor_bend":
        # L-shaped corridor (3.8-4.2 m wide) turning East at n=5.0 m, plus an offset baffle (>= 2.75 m bypass)
        bounds = (-2.2, 7.2, -2.2, 8.8)
        extra = [
            # Inner corner block carving an L-bend: n in [-2.2, 3.0], e in [1.6, 8.8]
            [0.4, 5.2, 2.60, 3.60, 2.6],
            # Offset pillar blocking the n=4.8 centerline while leaving 2.77 m clear north bypass
            [4.15, 4.4, 0.28, 0.28, 2.6],
        ]
        goals = [(4.9, 0.0, rp.POINT), (4.9, 6.6, rp.FINAL)]
        return {
            "name": name,
            "description": "90-deg L-bend corridor with offset baffle (>= 2.75 m clear bypass)",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.0, 0.0], dtype=float),
            "yaw_bias_rad": 0.0,
            "timeout_s": 65.0,
            "geofence_r": 12.0,
        }

    if name == "low_table_slalom":
        # Tall centerline pillar + TWO 0.65 m low tables invisible to 1.05 m horizontal lidar (depth only!)
        bounds = (-2.2, 9.0, -4.8, 4.8)
        extra = [
            [2.4, 0.05, 0.22, 0.22, 2.4],    # tall pillar (lidar + depth)
            [3.6, 1.75, 0.50, 0.45, 0.65],   # LOW TABLE 1 (0.65 m -> D430 depth only!)
            [5.0, -1.45, 0.50, 0.45, 0.65],  # LOW TABLE 2 (0.65 m -> D430 depth only!)
        ]
        goals = [(2.8, -2.0, rp.POINT), (7.0, 0.0, rp.FINAL)]
        return {
            "name": name,
            "description": "Tall pillar + two 0.65 m low tables (invisible to 1.05 m lidar, D430 depth only)",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.0, 0.0], dtype=float),
            "yaw_bias_rad": 0.0,
            "timeout_s": 60.0,
            "geofence_r": 12.0,
        }

    if name == "vio_drift_0p8m":
        # Cluttered room under heavy 0.80 m VIO/EKF position drift + 2.5 deg heading bias
        bounds = (-2.4, 9.4, -5.0, 5.0)
        extra = [
            [2.6, 0.20, 0.25, 0.80, 2.4],    # blocking partition
            [5.2, -2.20, 0.28, 0.28, 2.4],   # west pillar
            [5.4, 2.50, 0.28, 0.28, 2.4],    # east pillar
        ]
        goals = [(6.8, 0.0, rp.FINAL)]
        return {
            "name": name,
            "description": "Cluttered obstacle detour under 0.80 m VIO/EKF drift + 2.5 deg yaw bias",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.64, -0.48], dtype=float),  # norm == 0.80 m
            "yaw_bias_rad": math.radians(2.5),
            "timeout_s": 60.0,
            "geofence_r": 12.0,
        }

    if name == "rth_cluttered_return":
        # Outbound leg around a central divider wall, then return directly to home (0, 0) under 0.30 m drift
        bounds = (-2.6, 8.6, -5.4, 5.4)
        extra = [
            [2.8, 0.0, 0.22, 0.95, 2.4],     # central divider wall
            [5.1, 2.75, 0.25, 0.25, 2.4],    # east column (>= 2.4 m inner & outer gaps)
            [5.1, -2.75, 0.25, 0.25, 2.4],   # west column (>= 2.4 m inner & outer gaps)
        ]
        goals = [(5.8, 0.6, rp.POINT), (0.0, 0.0, rp.FINAL)]
        return {
            "name": name,
            "description": "Cluttered outbound + return-to-home loop around central divider (0.30 m drift)",
            "bounds": bounds,
            "boxes": np.asarray(_wall_boxes(*bounds) + extra, dtype=float),
            "goals_ned": goals,
            "drift_ned": np.array([0.24, -0.18], dtype=float),  # norm == 0.30 m
            "yaw_bias_rad": math.radians(1.5),
            "timeout_s": 75.0,
            "geofence_r": 12.0,
        }

    raise ValueError("Unknown benchmark scenario: %r (valid: %s)" % (name, ", ".join(SCENARIO_NAMES)))


# ----------------------------------------------------------------------
# Geometry, BFS Solvability Verification, and 2.5D Sensors
# ----------------------------------------------------------------------

def clearance_m(xy, boxes, radius=RADIUS):
    """Minimum physical clearance (m) from drone disk (radius) to all 2.5D boxes."""
    if len(boxes) == 0:
        return 99.0
    d = np.linalg.norm(
        np.maximum(np.abs(np.asarray(xy, dtype=float) - boxes[:, :2]) - boxes[:, 2:4], 0.0),
        axis=1,
    )
    return float(d.min() - radius)


def verify_scenario_solvable(sc, min_clearance_m=0.50, res=0.20):
    """Grid-BFS proof that start -> goal_1 -> ... -> goal_k has >= min_clearance_m everywhere."""
    n_min, n_max, e_min, e_max = sc["bounds"]
    boxes = sc["boxes"]
    pts = [(0.0, 0.0)] + [(float(g[0]), float(g[1])) for g in sc["goals_ned"]]
    for pt in pts:
        if clearance_m(pt, boxes) < min_clearance_m:
            return False, "endpoint %s clearance %.3f m < %.2f m" % (pt, clearance_m(pt, boxes), min_clearance_m)
    gn = np.arange(n_min + 0.1, n_max - 0.05, res)
    ge = np.arange(e_min + 0.1, e_max - 0.05, res)
    NN, EE = np.meshgrid(gn, ge, indexing="ij")
    grid_pts = np.column_stack([NN.ravel(), EE.ravel()])
    # Distance to all boxes
    min_c = np.full(len(grid_pts), 99.0, dtype=float)
    for b in boxes:
        d = np.linalg.norm(np.maximum(np.abs(grid_pts - b[:2]) - b[2:4], 0.0), axis=1) - RADIUS
        min_c = np.minimum(min_c, d)
    free = (min_c >= min_clearance_m).reshape(len(gn), len(ge))

    def to_cell(pt):
        in_ = int(np.clip(round((pt[0] - gn[0]) / res), 0, len(gn) - 1))
        ie_ = int(np.clip(round((pt[1] - ge[0]) / res), 0, len(ge) - 1))
        if free[in_, ie_]:
            return (in_, ie_)
        for dn in (-1, 0, 1):
            for de in (-1, 0, 1):
                jn, je = in_ + dn, ie_ + de
                if 0 <= jn < len(gn) and 0 <= je < len(ge) and free[jn, je]:
                    return (jn, je)
        return None

    cells = [to_cell(pt) for pt in pts]
    if any(c is None for c in cells):
        return False, "endpoint did not map to free BFS cell"
    for c0, c1 in zip(cells[:-1], cells[1:]):
        vis = np.zeros_like(free)
        q = deque([c0])
        vis[c0] = True
        found = False
        while q:
            cn, ce = q.popleft()
            if (cn, ce) == c1:
                found = True
                break
            for dn, de in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                jn, je = cn + dn, ce + de
                if 0 <= jn < len(gn) and 0 <= je < len(ge) and free[jn, je] and not vis[jn, je]:
                    vis[jn, je] = True
                    q.append((jn, je))
        if not found:
            return False, "no BFS path from %s to %s at >= %.2f m clearance" % (c0, c1, min_clearance_m)
    return True, "ok"


def ray_scan(xy, yaw, boxes, angles_cw, rmax=8.0):
    """Analytic 2D raycast against AABB boxes [n, e, half_n, half_e, top_z].
    angles_cw: body-FRD angles (rad CW from heading)."""
    if len(boxes) == 0:
        return np.full(len(angles_cw), rmax, dtype=float)
    d = np.column_stack([np.cos(yaw + angles_cw), np.sin(yaw + angles_cw)])
    d = np.where(np.abs(d) < 1e-8, 1e-8, d)
    a = (boxes[:, :2] - boxes[:, 2:4] - xy)[:, None, :] / d
    b = (boxes[:, :2] + boxes[:, 2:4] - xy)[:, None, :] / d
    near = np.minimum(a, b).max(axis=2)
    far = np.maximum(a, b).min(axis=2)
    hits = np.where((near <= far) & (near > 0.0), near, rmax)
    return np.min(hits, axis=0).clip(0.0, rmax)


def synth_obstacle_bins72(xy, yaw, h, boxes, rng, cam_dz=0.22, half_vfov_deg=28.2, cone_half=7):
    """Synthesize realistic 72x5 deg body-FRD obstacle_px4 cm bins from 2.5D boxes:
      - 360-deg lidar at height h (only sees top_z > h + 0.07 m, 5 mm noise, 8 m max)
      - Forward +-35 deg D430 depth (sees top_z > 0.25 m including 0.65 m low tables,
        with realistic 56.4 deg vertical FOV blind-zone below camera at close range:
        r >= (h + cam_dz - top_z) / tan(half_vfov_deg) + 0.14 m, D430 0.0077*z^2 noise, 6 m max)
    """
    ang360 = np.radians(np.arange(360, dtype=float))
    lid_obs = boxes[boxes[:, 4] > h + 0.07]
    r_lid = ray_scan(xy, yaw, lid_obs, ang360, rmax=8.0)
    r_lid = np.where(r_lid < 7.99, np.maximum(0.16, r_lid + rng.normal(0.0, 0.005, len(r_lid))), 8.0)
    # obstacle_px4.lidar_bins expects CCW angles from forward (-ang360)
    lid = obs_lidar_bins(r_lid, 0.0, -math.pi / 180.0, 0.0, 0.0, h)

    depth = np.full(72, 65535, dtype=np.int64)
    cone = np.arange(-int(cone_half), int(cone_half) + 1)
    cone_rad = np.radians(cone * 5.0)
    r_dep = np.full(len(cone), 6.0, dtype=float)
    tan_v = math.tan(math.radians(float(half_vfov_deg)))
    z_cam = float(h) + float(cam_dz)
    # Tall boxes (>= z_cam) are always visible inside vertical FOV; evaluate them vectorized in one pass
    tall_obs = boxes[boxes[:, 4] >= z_cam]
    if len(tall_obs) > 0:
        r_dep = np.minimum(r_dep, ray_scan(xy, yaw, tall_obs, cone_rad, rmax=6.0))
    # Sub-camera boxes (0.25 < top_z < z_cam, e.g. 0.65 m low tables) drop below the bottom of the
    # D430 vertical FOV inside d_blind = (z_cam - top_z) / tan(half_vfov) + 0.14 (~1.29 m @ h=1.05 m).
    low_obs = boxes[(boxes[:, 4] > 0.25) & (boxes[:, 4] < z_cam)]
    for bx in low_obs:
        r_one = ray_scan(xy, yaw, bx[None, :], cone_rad, rmax=6.0)
        d_blind = max(0.20, (z_cam - float(bx[4])) / tan_v + 0.14)
        vis = (r_one < 5.99) & (r_one >= d_blind)
        r_dep = np.where(vis, np.minimum(r_dep, r_one), r_dep)
    dep_noise = rng.normal(0.0, 0.0077 * np.minimum(r_dep, 6.0) ** 2)
    r_dep = np.where(r_dep < 5.99, np.clip(r_dep + dep_noise, 0.20, 5.99), 6.01)
    depth[cone % 72] = np.round(r_dep * 100.0).astype(np.int64)
    return obs_merge(lid, depth)


# ----------------------------------------------------------------------
# Controller Factory (RL GeneralNavController vs MissionNav A*)
# ----------------------------------------------------------------------

def resolve_controllers(policy_specs=None, include_mission=True, include_raw=False,
                        shield_standoff=0.92, vmax=0.85):
    """Build list of controller spec dicts to benchmark."""
    specs = []
    pairs = []
    if policy_specs:
        for item in policy_specs:
            if "=" in item:
                nm, path = item.split("=", 1)
            else:
                path = item
                nm = Path(path).stem
            pairs.append((nm.strip(), path.strip()))
    else:
        for nm, path in DEFAULT_POLICIES:
            if os.path.isfile(path):
                pairs.append((nm, path))

    for nm, path in pairs:
        if not os.path.isfile(path):
            raise FileNotFoundError("Policy .npz not found: %s" % path)
        specs.append({
            "name": "%s_sh%02d" % (nm, int(round(shield_standoff * 100))),
            "kind": "rl",
            "policy_path": os.path.abspath(path),
            "use_shield": True,
            "shield_kw": {"hard_standoff": float(shield_standoff)},
            "vmax": float(vmax),
        })
        if include_raw:
            specs.append({
                "name": "%s_raw" % nm,
                "kind": "rl",
                "policy_path": os.path.abspath(path),
                "use_shield": False,
                "shield_kw": None,
                "vmax": float(vmax),
            })

    if include_mission:
        specs.append({
            "name": "mission_astar",
            "kind": "mission_astar",
            "policy_path": None,
            "use_shield": True,
            "shield_kw": None,
            "vmax": float(vmax),
        })
    return specs


def is_recurrent_gru_npz(path):
    """Return True if `.npz` is a recurrent GRU policy (arch in {'gru', 'gru_v5'} or gru_w_ih present)."""
    with np.load(path) as d:
        keys = set(d.files)
        if "gru_w_ih" in keys:
            return True
        if "arch" in keys:
            arch = str(d["arch"].item()).strip().lower()
            return arch in ("gru", "gru_v5") or arch.startswith("gru")
        return False


def _load_recurrent_gru_policy_np(path):
    """Load pure-NumPy recurrent GRU policy (supporting arch='gru_v5' and arch='gru') with zeroed hidden state."""
    rl_dir = str(ROOT / "rl")
    if rl_dir not in sys.path:
        sys.path.insert(0, rl_dir)
    import rd_v5_policy_np as v5np  # noqa: E402

    with np.load(path) as d:
        arch = str(d["arch"].item()).strip() if "arch" in d else "gru_v5"
        if arch == "gru_v5":
            pol = v5np.RecurrentPolicyNP(path)
        else:
            pol = v5np.RecurrentPolicyNP.__new__(v5np.RecurrentPolicyNP)
            pol.arch = arch
            pol.mean = np.asarray(d["obs_mean"], dtype=np.float32)
            pol.std = np.maximum(np.asarray(d["obs_std"], dtype=np.float32), 0.25)
            pol.enc_w = np.asarray(d["enc_w"], dtype=np.float32)
            pol.enc_b = np.asarray(d["enc_b"], dtype=np.float32)
            pol.gru_w_ih = np.asarray(d["gru_w_ih"], dtype=np.float32)
            pol.gru_b_ih = np.asarray(d["gru_b_ih"], dtype=np.float32)
            pol.gru_w_hh = np.asarray(d["gru_w_hh"], dtype=np.float32)
            pol.gru_b_hh = np.asarray(d["gru_b_hh"], dtype=np.float32)
            pol.head_w0 = np.asarray(d["head_w0"], dtype=np.float32)
            pol.head_b0 = np.asarray(d["head_b0"], dtype=np.float32)
            pol.head_w1 = np.asarray(d["head_w1"], dtype=np.float32)
            pol.head_b1 = np.asarray(d["head_b1"], dtype=np.float32)
            pol.meta = str(d["meta"].item()) if "meta" in d else ""
            pol.h_dim = int(pol.gru_w_hh.shape[1])
            pol.e_dim = int(pol.enc_w.shape[0])
            pol.h = np.zeros(pol.h_dim, dtype=np.float32)
            pol._eh = np.empty(pol.e_dim + pol.h_dim, dtype=np.float32)
    pol.reset()
    return pol


def build_controller_for_scenario(ctrl_spec, sc, home_n=0.0, home_e=0.0):
    """Instantiate the exact production controller for OffboardExecutive.start_mission."""
    if ctrl_spec["kind"] == "rl":
        goals_local = []
        for g in sc["goals_ned"]:
            gn, ge = float(g[0]) + float(home_n), float(g[1]) + float(home_e)
            gkind = int(g[2]) if len(g) > 2 else rp.FINAL
            goals_local.append((gn, ge, gkind))
        policy_path = ctrl_spec["policy_path"]
        if is_recurrent_gru_npz(policy_path):
            pol = _load_recurrent_gru_policy_np(policy_path)
            ctl = rp.GeneralNavController.__new__(rp.GeneralNavController)
            orig_policy_cls = rp.Policy
            rp.Policy = lambda _p: pol
            try:
                rp.GeneralNavController.__init__(
                    ctl,
                    policy_path,
                    goals_local,
                    vmax=ctrl_spec["vmax"],
                    target_h=TARGET_H,
                    use_shield=ctrl_spec["use_shield"],
                    shield_kw=ctrl_spec["shield_kw"],
                )
            finally:
                rp.Policy = orig_policy_cls
            pol.reset()

            def _reset_recurrent():
                pol.reset()
                ctl.last_act = np.zeros(2, dtype=np.float32)
                ctl.cancelled = False

            ctl.reset = _reset_recurrent
            return ctl
        return rp.GeneralNavController(
            policy_path,
            goals_local,
            vmax=ctrl_spec["vmax"],
            target_h=TARGET_H,
            use_shield=ctrl_spec["use_shield"],
            shield_kw=ctrl_spec["shield_kw"],
        )

    if ctrl_spec["kind"] == "mission_astar":
        tasks = [
            {"type": "goto", "n": float(g[0]), "e": float(g[1]), "agl": TARGET_H}
            for g in sc["goals_ned"]
        ]
        mission = {
            "id": "bench_" + sc["name"],
            "name": sc["description"],
            "frame": "home_ned",
            "defaults": {
                "speed_ms": min(0.85, float(ctrl_spec["vmax"])),
                "accel_ms2": 0.90,
                "yaw_rate_deg_s": 20.0,
                "accept_radius_m": 0.30,
                "timeout_s": float(sc["timeout_s"]),
                "abort_policy": "hold",
            },
            "geofence": {"radius_m": float(sc["geofence_r"]), "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": tasks,
        }
        return mn.MissionNav(mission)

    raise ValueError("Unknown controller kind: %r" % ctrl_spec["kind"])


# ----------------------------------------------------------------------
# Mode 1: Fast Offline 2.5D Closed-Loop A/B Benchmark
# ----------------------------------------------------------------------

def run_offline_episode(ctrl_spec, sc, seed=0):
    """Run one deterministic 20 Hz 2.5D episode through OffboardExecutive."""
    rng = np.random.RandomState(1000 + int(seed) * 31)
    dt = 0.05
    boxes = sc["boxes"]
    drift_vec = np.asarray(sc["drift_ned"], dtype=float)
    yaw_bias = float(sc["yaw_bias_rad"])
    final_goal = np.asarray(sc["goals_ned"][-1][:2], dtype=float)
    timeout_s = float(sc["timeout_s"])

    # True drone state (NED m, yaw CW from N, AGL h m)
    p = np.array([0.0, 0.0], dtype=float)
    vel = np.zeros(4, dtype=float)  # [vn, ve, vd, yaw_rate]
    yaw = 0.0
    h = TARGET_H
    tau_v = 0.22  # Kakute H7 / PX4 v1.18 velocity loop lag (s)

    tr = oe.MockTransport()
    ex_cfg = oe.ExecConfig(
        dry_run=False,
        require_vio=True,
        require_obs=True,
        require_battery=True,
        require_rc=True,
        require_cmd_ack=True,
        geofence_radius_m=float(sc["geofence_r"]),
        max_xy_vel_ms=max(0.85, float(ctrl_spec["vmax"])),
    )
    ex = oe.OffboardExecutive(config=ex_cfg, transport=tr)

    # Disarmed -> armed at home (0,0) -> settled hover at TARGET_H
    bins = synth_obstacle_bins72(p, yaw, h, boxes, rng)
    for t_init, armed, h_i in ((0.0, False, H_GROUND), (0.1, True, H_GROUND), (1.0, True, TARGET_H)):
        ex.update_status(t_init, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, False, True)
        ex.update_land_detected(t_init, landed=(not armed), ground_contact=(not armed))
        ex.update_local_position(
            t_init, 0.0, 0.0, -(h_i - H_GROUND), 0.0, 0.0, 0.0, 0.0,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h_i, dist_bottom_valid=True,
        )
        ex.update_rc(t_init, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t_init, voltage_v=16.0, remaining=0.80, cell_count=4, connected=True, warning=0)
        ex.update_vio(t_init, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t_init, bins)

    ctrl = build_controller_for_scenario(ctrl_spec, sc, home_n=0.0, home_e=0.0)
    ok, msg = ex.start_mission(1.0, ctrl)
    if not ok:
        raise RuntimeError("OffboardExecutive rejected start_mission (%s/%s): %s" % (
            ctrl_spec["name"], sc["name"], msg))

    nav_state = oe.NAV_POSCTL
    active_t0 = None
    nearest_clr = clearance_m(p, boxes)
    contacts = 0
    path_len = 0.0
    step_ms = []
    shield_ticks = 0
    exec_brake_ticks = 0
    active_ticks = 0
    done_ok = False
    end_reason = "timeout"

    max_steps = int(math.ceil((timeout_s + 5.0) / dt))
    t = 1.0
    for k in range(1, max_steps + 1):
        t = 1.0 + k * dt
        t_fly = (t - active_t0) if active_t0 is not None else 0.0
        drift_frac = min(1.0, max(0.0, t_fly / 20.0))
        est_ne = p + drift_vec * drift_frac
        est_yaw = oe.wrap_pi(yaw + yaw_bias * drift_frac)
        est_d = -(h - H_GROUND)

        # 10 Hz sensor update (lidar + D430 depth)
        if k % 2 == 0:
            bins = synth_obstacle_bins72(p, yaw, h, boxes, rng)

        ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state, False, True)
        ex.update_land_detected(t, landed=False, ground_contact=False)
        ex.update_local_position(
            t, est_ne[0], est_ne[1], est_d, vel[0], vel[1], vel[2], est_yaw,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h, dist_bottom_valid=True,
        )
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t, voltage_v=15.8, remaining=0.78, cell_count=4, connected=True, warning=0)
        ex.update_vio(t, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t, bins)

        n_cmd_before = len(tr.commands)
        n_sp_before = len(tr.setpoints)

        tic = time.perf_counter()
        ex.step(t)
        step_ms.append((time.perf_counter() - tic) * 1000.0)

        for cmd in tr.commands[n_cmd_before:]:
            if cmd["command"] == oe.CMD_DO_SET_MODE and cmd["params"][:2] == (1.0, 6.0):
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                nav_state = oe.NAV_OFFBOARD

        if ex.state == oe.STATE_ACTIVE_MISSION and active_t0 is None:
            active_t0 = t

        if active_t0 is not None and ex.state == oe.STATE_ACTIVE_MISSION:
            active_ticks += 1
            act = ex._last_mission_action or {}
            meta = act.get("meta") or {}
            if meta.get("shield_active") or act.get("phase") == "rl_shield":
                shield_ticks += 1

        if ex.state == oe.STATE_HOLDING and active_t0 is not None:
            act = ex._last_mission_action or {}
            if act.get("done"):
                done_ok = True
                end_reason = act.get("reason") or "goals_complete"
            else:
                end_reason = ex.last_reason or "holding"
            break
        if ex.state in (oe.STATE_FAULT, oe.STATE_CANCELLED, oe.STATE_PREFLIGHT_FAIL):
            end_reason = ex.last_reason or ex.state
            break

        # Apply actuator/autopilot velocity response
        if len(tr.setpoints) > n_sp_before and active_t0 is not None:
            sp = tr.setpoints[-1]
            md = tr.modes[-1]
            if md["position"] and sp["pos_ned"] is not None:
                pn, pe, pd = sp["pos_ned"]
                ff = sp["vel_ned"] if sp["vel_ned"] is not None else (0.0, 0.0, 0.0)
                v_n = np.clip(0.8 * (pn - est_ne[0]) + ff[0], -1.0, 1.0)
                v_e = np.clip(0.8 * (pe - est_ne[1]) + ff[1], -1.0, 1.0)
                v_d = np.clip(1.5 * (pd - est_d) + ff[2], -0.7, 0.6)
                if sp["yaw"] is not None and math.isfinite(sp["yaw"]):
                    yr = np.clip(1.6 * oe.wrap_pi(sp["yaw"] - est_yaw), -0.35, 0.35)
                else:
                    yr = float(sp["yawspeed"] or 0.0)
                cmd_v = np.array([v_n, v_e, v_d, yr], dtype=float)
            else:
                v_sp = sp["vel_ned"] or (0.0, 0.0, 0.0)
                yr = float(sp["yawspeed"] or 0.0)
                cmd_v = np.array([v_sp[0], v_sp[1], v_sp[2], yr], dtype=float)
                act = ex._last_mission_action or {}
                if act.get("mode") == "vel_ned":
                    raw_s = math.hypot(float(act.get("vn", 0.0)), float(act.get("ve", 0.0)))
                    out_s = math.hypot(float(v_sp[0]), float(v_sp[1]))
                    if raw_s > 0.10 and out_s < raw_s - 0.05:
                        exec_brake_ticks += 1
            vel += (dt / tau_v) * (cmd_v - vel)
            dp = dt * (vel[:2] + rng.normal(0.0, 0.004, 2))
            p = p + dp
            path_len += float(np.linalg.norm(dp))
            yaw = oe.wrap_pi(yaw + dt * vel[3])
            h = max(H_GROUND, h - vel[2] * dt)

        clr = clearance_m(p, boxes)
        nearest_clr = min(nearest_clr, clr)
        if clr <= 0.0:
            contacts += 1
            end_reason = "contact"
            break

        if active_t0 is not None and (t - active_t0) >= timeout_s:
            end_reason = "timeout"
            break

    drift_frac_end = min(1.0, max(0.0, ((t - active_t0) if active_t0 is not None else 0.0) / 20.0))
    est_ne_end = p + drift_vec * drift_frac_end
    true_goal_err = float(np.linalg.norm(p - final_goal))
    est_goal_err = float(np.linalg.norm(est_ne_end - final_goal))
    elapsed_s = (t - active_t0) if active_t0 is not None else 0.0
    # Pass requires zero contacts AND reaching the goal (allowing drift tolerance under heavy VIO drift)
    drift_norm = float(np.linalg.norm(drift_vec))
    tol_true = 0.55 + drift_norm
    passed = bool(done_ok and contacts == 0 and est_goal_err <= 0.55 and true_goal_err <= tol_true)

    return {
        "engine": "offline-2.5d",
        "controller": ctrl_spec["name"],
        "kind": ctrl_spec["kind"],
        "scenario": sc["name"],
        "seed": int(seed),
        "passed": passed,
        "done": bool(done_ok),
        "contacts": int(contacts),
        "min_clearance_m": round(float(nearest_clr), 4),
        "true_goal_err_m": round(true_goal_err, 4),
        "est_goal_err_m": round(est_goal_err, 4),
        "elapsed_s": round(float(elapsed_s), 2),
        "path_len_m": round(float(path_len), 3),
        "shield_active_pct": round(100.0 * shield_ticks / max(active_ticks, 1), 1),
        "exec_brake_pct": round(100.0 * exec_brake_ticks / max(active_ticks, 1), 1),
        "step_cpu_med_ms": round(float(np.median(step_ms)), 3) if step_ms else 0.0,
        "step_cpu_p99_ms": round(float(np.percentile(step_ms, 99)), 3) if step_ms else 0.0,
        "final_state": ex.state,
        "reason": end_reason,
    }


def summarize_results(results):
    """Aggregate per-controller and per-scenario summary metrics."""
    by_ctrl = {}
    for r in results:
        c = r["controller"]
        by_ctrl.setdefault(c, []).append(r)
    summary = {}
    for c, rows in by_ctrl.items():
        n = len(rows)
        n_pass = sum(1 for r in rows if r["passed"])
        n_contact = sum(1 for r in rows if r["contacts"] > 0)
        clrs = [r["min_clearance_m"] for r in rows]
        times_ok = [r["elapsed_s"] for r in rows if r["passed"]]
        cpus = [r["step_cpu_med_ms"] for r in rows]
        summary[c] = {
            "n": n,
            "passed": n_pass,
            "success_pct": round(100.0 * n_pass / max(n, 1), 1),
            "crash_n": n_contact,
            "crash_pct": round(100.0 * n_contact / max(n, 1), 1),
            "min_clearance_worst_m": round(float(min(clrs)), 3) if clrs else None,
            "min_clearance_med_m": round(float(np.median(clrs)), 3) if clrs else None,
            "elapsed_med_s": round(float(np.median(times_ok)), 2) if times_ok else None,
            "cpu_med_ms": round(float(np.median(cpus)), 3) if cpus else None,
            "by_scenario": {
                sc_n: {
                    "passed": sum(1 for r in rows if r["scenario"] == sc_n and r["passed"]),
                    "n": sum(1 for r in rows if r["scenario"] == sc_n),
                    "contacts": sum(r["contacts"] for r in rows if r["scenario"] == sc_n),
                    "min_clr_m": round(min(r["min_clearance_m"] for r in rows if r["scenario"] == sc_n), 3),
                    "elapsed_s": round(float(np.median([r["elapsed_s"] for r in rows if r["scenario"] == sc_n])), 2),
                }
                for sc_n in sorted(set(r["scenario"] for r in rows))
            },
        }
    return summary


def format_summary_table(summary, scenarios):
    lines = []
    hdr = "%-20s | %7s | %6s | %8s | %8s | %7s | %7s" % (
        "Controller", "Success", "Crash", "ClrWorst", "ClrMed", "TimeMed", "CPUmed")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for c, s in summary.items():
        t_s = ("%.1fs" % s["elapsed_med_s"]) if s["elapsed_med_s"] is not None else "n/a"
        lines.append("%-20s | %3d/%-3d | %5.1f%% | %7.3fm | %7.3fm | %7s | %5.3fms" % (
            c, s["passed"], s["n"], s["crash_pct"],
            s["min_clearance_worst_m"] if s["min_clearance_worst_m"] is not None else -1.0,
            s["min_clearance_med_m"] if s["min_clearance_med_m"] is not None else -1.0,
            t_s, s["cpu_med_ms"] if s["cpu_med_ms"] is not None else 0.0))
    lines.append("")
    lines.append("Per-scenario pass (min clearance m):")
    for sc_n in scenarios:
        parts = []
        for c, s in summary.items():
            bs = s["by_scenario"].get(sc_n)
            if bs:
                parts.append("%s=%d/%d(%.2fm,c=%d)" % (c, bs["passed"], bs["n"], bs["min_clr_m"], bs["contacts"]))
        lines.append("  %-22s: %s" % (sc_n, " | ".join(parts)))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Mode 2: Real PX4 v1.18 + Gazebo Harmonic SITL Staging & Runner
# ----------------------------------------------------------------------

def shm_tmp_base():
    """Prefer /dev/shm/tmp so SITL staging writes 0 bytes to / SSD."""
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        p = Path("/dev/shm/tmp")
        p.mkdir(parents=True, exist_ok=True)
        return str(p)
    return tempfile.gettempdir()


def find_px4_build(override=None):
    candidates = [
        override,
        os.environ.get("PX4_BUILD_DIR"),
        os.environ.get("PX4_V118_BUILD"),
        "/dev/shm/px4_sitl_build",
        "/dev/shm/px4_v118_build",
        os.path.expanduser("~/src/px4_v118_test/build/px4_sitl_default"),
        os.path.expanduser("~/src/px4_v118_test/build/px4_sitl_test"),
    ]
    for c in candidates:
        if c and (Path(c) / "bin/px4").is_file():
            return Path(c)
    raise RuntimeError(
        "No PX4 v1.18 SITL build found (checked --px4-build, /dev/shm/px4_sitl_build, "
        "/dev/shm/px4_v118_build, ~/src/px4_v118_test/build/px4_sitl_default)"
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


def write_nogst_server_config(dst_path, gz_env_path=None):
    """Write a Gazebo server.config with libGstCameraSystem stripped (ZERO UDP 5600/5601 RTP!)."""
    src_cfg = None
    if gz_env_path is not None and Path(gz_env_path).is_file():
        try:
            with open(gz_env_path, encoding="utf-8") as fp:
                for line in fp:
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
    xml_text = src_cfg.read_text(encoding="utf-8") if src_cfg is not None else _FALLBACK_NOGST_SERVER_CONFIG
    root = ET.fromstring(xml_text)
    plugins = root.find("plugins")
    if plugins is not None:
        for p in list(plugins):
            fn = (p.get("filename") or "").lower()
            nm = (p.get("name") or "").lower()
            if "gstcamera" in fn or "gstcamera" in nm:
                plugins.remove(p)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(str(dst))
    verify_txt = dst.read_text(encoding="utf-8").lower()
    if "gstcamera" in verify_txt:
        raise RuntimeError("SAFETY VIOLATION: GstCameraSystem remained in %s" % dst)
    return dst


def write_bench_world(world_dir, sc):
    """Build a Gazebo Harmonic SDF world directly from a benchmark scenario dict."""
    from PIL import Image
    from sim.ap.course import box_link

    world_dir = Path(world_dir)
    world_dir.mkdir(parents=True, exist_ok=True)
    floor_tex = world_dir / "concrete_floor.png"
    wall_tex = world_dir / "wall_tex.png"
    if not floor_tex.exists():
        # High-contrast multi-scale concrete texture for Gazebo 64x64 optical flow
        rng = np.random.default_rng(7)
        size = 1024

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
        Image.fromarray(out.clip(0, 255).astype(np.uint8)).convert("RGB").save(str(floor_tex))
    if not wall_tex.exists():
        rng = np.random.default_rng(13)
        warr = rng.normal(160, 18, (256, 256)).clip(80, 230).astype(np.uint8)
        Image.fromarray(warr).convert("RGB").save(str(wall_tex))

    tree = ET.parse(ROOT / "sim/worlds/indoor.sdf")
    w = tree.find("world")
    wname = "rl_bench_" + sc["name"]
    w.set("name", wname)
    inc = w.find("include")
    if inc is not None:
        w.remove(inc)
    room = ET.SubElement(w, "model", name="room")
    ET.SubElement(room, "static").text = "true"
    n_min, n_max, e_min, e_max = sc["bounds"]
    cn, ce = 0.5 * (n_min + n_max), 0.5 * (e_min + e_max)
    ln, le = (n_max - n_min) + 1.0, (e_max - e_min) + 1.0
    # Gazebo world frame: x=East, y=North
    room.append(ET.fromstring(box_link("floor", ce, cn, -0.05, le, ln, 0.1, floor_tex)))
    for i, (n, e, hn, he, top_z) in enumerate(sc["boxes"]):
        room.append(ET.fromstring(box_link(
            "obs%d" % i, float(e), float(n), float(top_z) / 2.0,
            float(he) * 2.0, float(hn) * 2.0, float(top_z), wall_tex)))
    pad_png = ROOT / "sim/rth/pad_A3.png"
    if pad_png.is_file():
        room.append(ET.fromstring(box_link(
            "pad", 0.0, 0.0, 0.0005, 0.420, 0.297, 0.001, pad_png, False, -math.pi / 2.0)))
    sdf_path = world_dir / (wname + ".sdf")
    tree.write(str(sdf_path))
    return wname, sdf_path


class RlSitlSession(object):
    """Isolated PX4 v1.18 + Gazebo Harmonic SITL session staged in /dev/shm with mandatory nogst config."""

    def __init__(self, px4_build, instance, world_dir, wname, log_path, extra_params=None):
        self.px4_build = Path(px4_build) if px4_build is not None else None
        self.instance = int(instance)
        self.world_dir = Path(world_dir)
        self.wname = wname
        self.log_path = Path(log_path)
        self.extra_params = dict(extra_params or {})
        self.gz_part = "rl_bench_sitl_%d" % self.instance
        self.work = None
        self.nogst_cfg = None
        self.env = None
        self.cmd = None
        self.proc = None
        self.log_f = None

    def stage(self):
        """Prepare /dev/shm staging rootfs, airframe, gz_env.sh, and verified no-GstCameraSystem config."""
        self.work = Path(tempfile.mkdtemp(prefix="px4_rlbench_%d_" % self.instance, dir=shm_tmp_base()))
        rootfs = self.work / "rootfs"
        wd = rootfs / str(self.instance)
        wd.mkdir(parents=True, exist_ok=True)
        gz_env = rootfs / "gz_env.sh"

        if self.px4_build is not None:
            shutil.copytree(self.px4_build / "bin", self.work / "bin", symlinks=True)
            shutil.copytree(self.px4_build / "etc", self.work / "etc", symlinks=True)
            airframe_dst = self.work / "etc/init.d-posix/airframes/4050_gz_x500_full"
            shutil.copy2(ROOT / "sim/airframes/4050_gz_x500_full", airframe_dst)
            if (self.px4_build / "rootfs/gz_env.sh").is_file():
                shutil.copy2(self.px4_build / "rootfs/gz_env.sh", gz_env)
            else:
                gz_env.write_text("#!/bin/sh\n", encoding="utf-8")
        else:
            gz_env.write_text("#!/bin/sh\n", encoding="utf-8")

        self.nogst_cfg = write_nogst_server_config(rootfs / "server_nogst.config", gz_env)
        with open(gz_env, "a", encoding="utf-8") as f:
            f.write("\nexport PX4_GZ_MODELS=\"%s\"\n" % (ROOT / "sim/models"))
            f.write("export PX4_GZ_WORLDS=\"%s\"\n" % self.world_dir)
            f.write("export GZ_SIM_RESOURCE_PATH=\"%s:%s:$GZ_SIM_RESOURCE_PATH\"\n" % (
                ROOT / "sim/models", self.world_dir))
            f.write("export PX4_GZ_SERVER_CONFIG=\"%s\"\n" % self.nogst_cfg)
            f.write("export GZ_SIM_SERVER_CONFIG_PATH=\"%s\"\n" % self.nogst_cfg)
            f.write("export PX4_GZ_MODEL_POSE=\"0,0,0.28,0,0,1.570796327\"\n")
            f.write("export PX4_PARAM_EKF2_OF_CTRL=1\n")
            f.write("export PX4_PARAM_COM_RC_IN_MODE=1\n")
            for ek, ev in self.extra_params.items():
                f.write("export PX4_PARAM_%s=%s\n" % (ek, ev))

        self.env = strip_ros_env(os.environ)
        self.env.update({
            "GZ_PARTITION": self.gz_part,
            "GZ_IP": "127.0.0.1",
            "PX4_GZ_SERVER_CONFIG": str(self.nogst_cfg),
            "GZ_SIM_SERVER_CONFIG_PATH": str(self.nogst_cfg),
            "HEADLESS": "1",
            "PX4_SYS_AUTOSTART": "4050",
            "PX4_SIM_MODEL": "gz_rth_quad",
            "PX4_GZ_WORLD": self.wname,
            "PX4_UXRCE_DDS_PORT": str(8888 + self.instance),
            "PX4_UXRCE_DDS_NS": "",
        })
        self.cmd = (
            ". '%s/gz_env.sh' && exec '%s/bin/px4' -i %d -d -s etc/init.d-posix/rcS -w '%s' '%s/etc'"
            % (rootfs, self.work, self.instance, wd, self.work)
        )
        return self.work

    def start(self):
        if self.px4_build is None:
            raise RuntimeError("px4_build is required to launch live SITL")
        if self.work is None:
            self.stage()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_f = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            ["bash", "-c", self.cmd],
            env=self.env, stdin=subprocess.DEVNULL, stdout=self.log_f, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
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
        all_params = dict(PX4_SITL_PARAMS)
        all_params.update(self.extra_params)
        for k, v in all_params.items():
            subprocess.run([pbin, "--instance", str(self.instance), "set", k, str(v)],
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
        if self.proc is not None:
            time.sleep(1.0)
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
            self.proc = None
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


def send_ev_position(mav, boot_s, rel_gt_xy, rel_gt_z, drift_vec, drift_frac, yaw_rad=0.0, pos_var=0.0025):
    """Send MAVLink VISION_POSITION_ESTIMATE (NED) matching PX4 v1.18 mavlink_receiver.cpp.

    Injects exact scenario drift (0.0 m on clean rooms, 0.80 m on vio_drift_0p8m) into PX4 EKF2
    horizontal position (EKF2_EV_CTRL=1, EKF2_EV_QMIN=0) so zero-drift rooms track true position
    within ~0.05 m instead of drifting 1.0+ m under optical-flow-only EKF (#187 Finding #3).
    """
    ev_n = float(rel_gt_xy[0]) + float(drift_vec[0]) * float(drift_frac)
    ev_e = float(rel_gt_xy[1]) + float(drift_vec[1]) * float(drift_frac)
    ev_d = -float(rel_gt_z)
    # 6x6 upper-triangular covariance [x, y, z, roll, pitch, yaw]:
    # diag indices in PX4 mavlink_receiver.cpp:1522-1528 are 0 (x), 6 (y), 11 (z), 15 (r), 18 (p), 20 (yaw).
    cov = [0.0] * 21
    cov[0] = float(pos_var)
    cov[6] = float(pos_var)
    cov[11] = 100.0  # VPOS not fused (EKF2_EV_CTRL=1); rangefinder owns z
    cov[15] = 1.0
    cov[18] = 1.0
    cov[20] = 1.0
    mav.mav.vision_position_estimate_send(
        int(max(0.0, float(boot_s)) * 1e6),
        ev_n, ev_e, ev_d,
        0.0, 0.0, float(yaw_rad),
        covariance=cov,
    )


def run_sitl_episode(px4_build, ctrl_spec, sc, out_dir, instance=6, keep_ulog=False,
                     dry_run_stage=False, ev_aid=True):
    """Run one real PX4 v1.18 + Gazebo Harmonic SITL episode (or verify staging if dry_run_stage=True)."""
    wdir = Path(tempfile.mkdtemp(prefix="rl_world_", dir=shm_tmp_base()))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wname, sdf_path = write_bench_world(wdir, sc)
    log_p = out_dir / ("%s_%s.px4.log" % (ctrl_spec["name"], sc["name"]))
    extra_params = dict(PX4_SITL_EV_PARAMS) if ev_aid else {}
    sess = RlSitlSession(None if dry_run_stage else px4_build, instance, wdir, wname, log_p,
                         extra_params=extra_params)
    mav = None

    try:
        if dry_run_stage:
            work = sess.stage()
            # Also instantiate controller + OffboardExecutive to confirm zero import/contract errors
            ctrl = build_controller_for_scenario(ctrl_spec, sc, home_n=0.0, home_e=0.0)
            ex = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=True, geofence_radius_m=float(sc["geofence_r"])))
            nogst_txt = sess.nogst_cfg.read_text(encoding="utf-8")
            gz_env_txt = (work / "rootfs/gz_env.sh").read_text(encoding="utf-8")
            assert "gstcamera" not in nogst_txt.lower(), "GstCameraSystem present!"
            assert sdf_path.is_file() and wname in sdf_path.read_text(encoding="utf-8")
            if ev_aid:
                assert "PX4_PARAM_EKF2_EV_CTRL=1" in gz_env_txt
                assert "PX4_PARAM_EKF2_EV_QMIN=0" in gz_env_txt
            return {
                "engine": "px4-v118-gazebo-dry-stage",
                "controller": ctrl_spec["name"],
                "kind": ctrl_spec["kind"],
                "scenario": sc["name"],
                "passed": True,
                "wname": wname,
                "sdf_bytes": sdf_path.stat().st_size,
                "nogst_verified": True,
                "ev_aid_enabled": bool(ev_aid),
                "controller_cls": type(ctrl).__name__,
                "exec_state": ex.state,
            }

        import cv2
        os.environ.setdefault("MAVLINK20", "1")
        from pymavlink import mavutil
        from mission_sitl_test import MavlinkSitlTransport, mav_mode_to_nav_state, perception_from_gz
        from gz.msgs10.image_pb2 import Image as GzImage
        from gz.msgs10.laserscan_pb2 import LaserScan as GzScan
        from gz.msgs10.odometry_pb2 import Odometry as GzOdom
        from gz.transport13 import Node as GzNode

        cv2.setNumThreads(1)
        M = mavutil.mavlink
        sess.start()
        os.environ["GZ_PARTITION"] = sess.gz_part
        os.environ["GZ_IP"] = "127.0.0.1"

        # Subscribe to Gazebo Harmonic ground truth, 360-deg lidar, D430 depth, and rangefinder
        gz_node = GzNode()
        frames = {}
        gt = {"xy": np.zeros(2), "z": 0.0, "origin": None, "nearest": 99.0, "contacts": 0}
        boxes = sc["boxes"]
        drift_vec = np.asarray(sc["drift_ned"], dtype=float)
        yaw_bias = float(sc["yaw_bias_rad"])
        final_goal = np.asarray(sc["goals_ned"][-1][:2], dtype=float)
        active_state = {"t0": None}

        def _on_truth(msg):
            p = msg.pose.position
            xy = np.array([p.y, p.x], dtype=float)  # Gazebo (x=E, y=N) -> NED (n, e)
            gt["xy"] = xy
            gt["z"] = float(p.z)
            if gt["origin"] is None:
                gt["origin"] = (xy.copy(), float(p.z))
            rel_xy = xy - gt["origin"][0]
            clr = clearance_m(rel_xy, boxes)
            gt["nearest"] = min(gt["nearest"], clr)
            if clr <= 0.0:
                gt["contacts"] += 1
            st = msg.header.stamp
            frames["truth"] = (st.sec + st.nsec * 1e-9, msg)

        def _save(k, msg):
            st = msg.header.stamp
            frames[k] = (st.sec + st.nsec * 1e-9, msg)

        link = "/world/%s/model/rth_quad_%d/link/" % (wname, instance)
        gz_node.subscribe(GzOdom, "/sim/ground_truth/odom", _on_truth)
        gz_node.subscribe(GzImage, "/camera/depth/image", lambda m: _save("depth", m))
        gz_node.subscribe(GzScan, link + "link/sensor/lidar_2d_v2/scan", lambda m: _save("scan", m))
        gz_node.subscribe(GzScan, link + "lidar_sensor_link/sensor/lidar/scan", lambda m: _save("range", m))

        mav = mavutil.mavlink_connection("udpin:127.0.0.1:%d" % (14540 + instance), source_system=255)
        mav.wait_heartbeat(timeout=45)

        state = {
            "armed": False, "nav_state": oe.NAV_POSCTL, "att": None, "local": None,
            "boot_s": 0.0, "sticks": (0, 0, 500, 0), "last_ack": None, "landed_state": 1,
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
                        if ev_aid and gt["origin"] is not None:
                            t0_a = active_state["t0"]
                            df = min(1.0, max(0.0, (state["boot_s"] - t0_a) / 20.0)) if t0_a is not None else 0.0
                            rel_xy = gt["xy"] - gt["origin"][0]
                            rel_z = gt["z"] - gt["origin"][1]
                            yaw_now = float(state["att"].yaw) if state["att"] is not None else 0.0
                            send_ev_position(mav, state["boot_s"], rel_xy, rel_z, drift_vec, df, yaw_rad=yaw_now)
                        return
            raise RuntimeError("No recent PX4 SITL LOCAL_POSITION_NED")

        def send_cmd(cmd, p1=0.0, p2=0.0, p3=0.0):
            mav.mav.command_long_send(mav.target_system, mav.target_component, cmd, 0, p1, p2, p3, 0, 0, 0, 0)

        # Wait for EKF + Gazebo sensors (EV aiding locks EKF origin to (0, 0) during warmup)
        tick_mav()
        t_wait = state["boot_s"] + 12.0
        while state["boot_s"] < t_wait or not all(k in frames for k in ("truth", "depth", "scan", "range")):
            tick_mav()

        # Pilot-side arming & Auto.Takeoff -> POSCTL handover
        state["sticks"] = (0, 0, 0, 0)
        for _ in range(15):
            send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)
            send_cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0, 0)
            for _ in range(15):
                tick_mav()
            if state["armed"]:
                break
        if not state["armed"]:
            raise RuntimeError("SITL FC failed to arm")

        tr = MavlinkSitlTransport(mav)
        ex_cfg = oe.ExecConfig(
            dry_run=False,
            require_vio=False,
            require_battery=True,
            require_rc=True,
            require_cmd_ack=True,
            geofence_radius_m=float(sc["geofence_r"]),
            max_xy_vel_ms=max(0.85, float(ctrl_spec["vmax"])),
        )
        ex = oe.OffboardExecutive(config=ex_cfg, transport=tr)
        lp0, att0 = state["local"], state["att"]
        ex.update_local_position(state["boot_s"] - 0.1, lp0.x, lp0.y, lp0.z, 0, 0, 0, att0.yaw,
                                 dist_bottom=0.20, dist_bottom_valid=True)
        ex.update_status(state["boot_s"] - 0.1, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        ex.update_status(state["boot_s"], oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)

        state["sticks"] = (0, 0, 500, 0)
        send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)  # AUTO_TAKEOFF
        t_tko = state["boot_s"] + 20.0
        while state["boot_s"] < t_tko:
            tick_mav()
            h_now = float(frames["range"][1].ranges[0])
            if math.isfinite(h_now) and h_now > 0.90:
                break
        else:
            raise RuntimeError("SITL Auto.Takeoff failed to reach 0.90 m")

        send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 3, 0)  # POSCTL
        t_settle = state["boot_s"] + 2.0
        while state["boot_s"] < t_settle:
            tick_mav()

        ctrl = build_controller_for_scenario(ctrl_spec, sc, home_n=ex.home["n"], home_e=ex.home["e"])

        bins = np.full(72, 800, dtype=np.uint16)
        next_scan = -1.0
        started = False
        done_ok = False
        end_reason = "timeout"
        cpu_ms = []
        shield_ticks = 0
        active_ticks = 0
        prev_gt = gt["xy"].copy()
        path_len = 0.0

        t_end = state["boot_s"] + float(sc["timeout_s"]) + 10.0
        while state["boot_s"] < t_end:
            tick_mav(0.05)
            t = state["boot_s"]
            tr.boot_s = t
            data = dict(frames)
            h = float(data["range"][1].ranges[0])
            a, lp = state["att"], state["local"]
            if not math.isfinite(h):
                h = max(0.15, -(lp.z - ex.home["d"]) + ex.home["h_ground"])
            if data["scan"][0] >= next_scan:
                _, bins = perception_from_gz(data, h, a.roll, a.pitch)
                next_scan = data["scan"][0] + 0.08

            t_fly = (t - active_state["t0"]) if active_state["t0"] is not None else 0.0
            drift_frac = min(1.0, max(0.0, t_fly / 20.0))
            ex.update_status(t, oe.ARMING_STATE_ARMED if state["armed"] else oe.ARMING_STATE_DISARMED,
                             state["nav_state"], False, True)
            ex.update_land_detected(t, landed=(state["landed_state"] == 1), ground_contact=(h < 0.25))
            # With ev_aid=True, PX4 EKF already fuses the drifted VISION_POSITION_ESTIMATE into lp.x/lp.y
            obs_n = lp.x if ev_aid else (lp.x + drift_vec[0] * drift_frac)
            obs_e = lp.y if ev_aid else (lp.y + drift_vec[1] * drift_frac)
            ex.update_local_position(
                t, obs_n, obs_e, lp.z,
                lp.vx, lp.vy, lp.vz, oe.wrap_pi(a.yaw + yaw_bias * drift_frac),
                xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                dist_bottom=h, dist_bottom_valid=math.isfinite(h),
            )
            if hasattr(ex, "update_attitude"):
                ex.update_attitude(t, a.roll, a.pitch)
            ex.update_rc(t, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, valid=True, sticks_moving=False)
            ex.update_battery(t, voltage_v=16.0, remaining=0.78, cell_count=4, connected=True, warning=0)
            ex.update_obstacles(t, bins)
            if state["last_ack"] is not None:
                ex.update_command_ack(t, state["last_ack"][0], state["last_ack"][1])
                state["last_ack"] = None

            if not started:
                ok, msg = ex.start_mission(t, ctrl)
                if not ok:
                    raise RuntimeError("OffboardExecutive rejected start: %s" % msg)
                started = True

            tic = time.perf_counter()
            ex.step(t)
            cpu_ms.append((time.perf_counter() - tic) * 1000.0)

            path_len += float(np.linalg.norm(gt["xy"] - prev_gt))
            prev_gt = gt["xy"].copy()

            if ex.state == oe.STATE_ACTIVE_MISSION and active_state["t0"] is None:
                active_state["t0"] = t
            if active_state["t0"] is not None and ex.state == oe.STATE_ACTIVE_MISSION:
                active_ticks += 1
                act = ex._last_mission_action or {}
                if (act.get("meta") or {}).get("shield_active") or act.get("phase") == "rl_shield":
                    shield_ticks += 1

            if gt["contacts"] > 0:
                end_reason = "contact"
                send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                break
            if ex.state == oe.STATE_HOLDING and active_state["t0"] is not None:
                act = ex._last_mission_action or {}
                if act.get("done"):
                    done_ok = True
                    end_reason = act.get("reason") or "goals_complete"
                else:
                    end_reason = ex.last_reason or "holding"
                send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                break
            if ex.state in (oe.STATE_FAULT, oe.STATE_CANCELLED, oe.STATE_PREFLIGHT_FAIL):
                end_reason = ex.last_reason or ex.state
                send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                break
            if active_state["t0"] is not None and (t - active_state["t0"]) >= float(sc["timeout_s"]):
                end_reason = "timeout"
                send_cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
                break

        if keep_ulog:
            sess.copy_ulog(out_dir / ("%s_%s.ulg" % (ctrl_spec["name"], sc["name"])))

        rel_true = gt["xy"] - (gt["origin"][0] if gt["origin"] is not None else np.zeros(2))
        lp_end = state["local"]
        elapsed_s = (state["boot_s"] - active_state["t0"]) if active_state["t0"] is not None else 0.0
        extra_drift = np.zeros(2) if ev_aid else (drift_vec * min(1.0, max(0.0, elapsed_s / 20.0)))
        rel_est = np.array([lp_end.x - ex.home["n"], lp_end.y - ex.home["e"]], dtype=float) + extra_drift
        true_goal_err = float(np.linalg.norm(rel_true - final_goal))
        est_goal_err = float(np.linalg.norm(rel_est - final_goal))
        tol_true = 0.65 + float(np.linalg.norm(drift_vec))
        passed = bool(done_ok and gt["contacts"] == 0 and est_goal_err <= 0.65 and true_goal_err <= tol_true)
        return {
            "engine": "px4-v118-gazebo",
            "ev_aid": bool(ev_aid),
            "controller": ctrl_spec["name"],
            "kind": ctrl_spec["kind"],
            "scenario": sc["name"],
            "seed": 0,
            "passed": passed,
            "done": bool(done_ok),
            "contacts": int(gt["contacts"]),
            "min_clearance_m": round(float(gt["nearest"]), 4),
            "true_goal_err_m": round(true_goal_err, 4),
            "est_goal_err_m": round(est_goal_err, 4),
            "elapsed_s": round(float(elapsed_s), 2),
            "path_len_m": round(float(path_len), 3),
            "shield_active_pct": round(100.0 * shield_ticks / max(active_ticks, 1), 1),
            "exec_brake_pct": 0.0,
            "step_cpu_med_ms": round(float(np.median(cpu_ms)), 3) if cpu_ms else 0.0,
            "step_cpu_p99_ms": round(float(np.percentile(cpu_ms, 99)), 3) if cpu_ms else 0.0,
            "final_state": ex.state,
            "reason": end_reason,
        }
    finally:
        if mav is not None:
            try:
                mav.close()
            except Exception:  # noqa: BLE001
                pass
        sess.stop()
        shutil.rmtree(wdir, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PX4 v1.18 + Gazebo / Offline 2.5D RL-Nav Closed-Loop Benchmark")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Run fast deterministic 2.5D offline A/B benchmark (default)")
    mode.add_argument("--sitl", action="store_true", help="Run live serialized PX4 v1.18 + Gazebo Harmonic SITL")
    ap.add_argument("--dry-run-stage", action="store_true",
                    help="With --sitl: stage SDF + no-GstCameraSystem config + verify controllers without spawning Gazebo")
    ap.add_argument("--policy", action="append", default=[],
                    help="Policy checkpoint as [name=]path.npz (repeatable; default auto-discovers baseline_90m, run_v2_200m, run_v3_350m)")
    ap.add_argument("--no-mission", action="store_true", help="Omit MissionNav A* baseline")
    ap.add_argument("--include-raw", action="store_true", help="Also run unshielded (raw) RL policies alongside SafetyShield")
    ap.add_argument("--shield-standoff", type=float, default=0.92, help="SafetyShield hard_standoff m (default 0.92)")
    ap.add_argument("--vmax", type=float, default=0.85, help="Max horizontal speed m/s (default 0.85, ExecConfig cap)")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIO_NAMES), choices=SCENARIO_NAMES)
    ap.add_argument("--reps", type=int, default=1, help="Repetitions/seeds per scenario in --offline mode")
    ap.add_argument("--px4-build", default=None, help="Path to staged PX4 v1.18 SITL build (default /dev/shm/px4_sitl_build)")
    ap.add_argument("--instance", type=int, default=6, help="PX4 SITL instance id (default 6)")
    ap.add_argument("--no-ev-aid", action="store_true",
                    help="With --sitl: disable VISION_POSITION_ESTIMATE horizontal EV aiding (optical-flow-only EKF)")
    ap.add_argument("--keep-ulog", action="store_true", help="Retain raw SITL .ulg files in --out (off by default to save /dev/shm)")
    ap.add_argument("--out", default="", help="Optional output directory for results.json (e.g. /dev/shm/rl_px4_bench)")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON report to stdout")
    args = ap.parse_args(argv)

    use_sitl = bool(args.sitl)
    controllers = resolve_controllers(
        policy_specs=args.policy or None,
        include_mission=not args.no_mission,
        include_raw=args.include_raw,
        shield_standoff=args.shield_standoff,
        vmax=args.vmax,
    )
    scenarios = [get_scenario(nm) for nm in args.scenarios]

    t0 = time.perf_counter()
    results = []
    if not use_sitl:
        for sc in scenarios:
            for ctrl_spec in controllers:
                for rep in range(max(1, int(args.reps))):
                    results.append(run_offline_episode(ctrl_spec, sc, seed=rep))
        summary = summarize_results(results)
    else:
        px4_build = None if args.dry_run_stage else find_px4_build(args.px4_build)
        out_dir = Path(args.out) if args.out else Path(shm_tmp_base()) / "rl_px4_sitl_out"
        for sc in scenarios:
            for ctrl_spec in controllers:
                results.append(run_sitl_episode(
                    px4_build, ctrl_spec, sc, out_dir,
                    instance=args.instance, keep_ulog=args.keep_ulog,
                    dry_run_stage=args.dry_run_stage, ev_aid=(not args.no_ev_aid),
                ))
        summary = {} if args.dry_run_stage else summarize_results(results)

    payload = {
        "mode": "sitl-dry-stage" if (use_sitl and args.dry_run_stage) else ("sitl" if use_sitl else "offline"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "vmax_ms": float(args.vmax),
        "shield_standoff_m": float(args.shield_standoff),
        "scenarios": [sc["name"] for sc in scenarios],
        "controllers": [c["name"] for c in controllers],
        "summary": summary,
        "results": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.mkdir(parents=True, exist_ok=True)
        with open(out_p / "results.json", "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)

    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print("=== RL-Nav vs MissionNav A* Closed-Loop Benchmark (%s, %.2f s) ===" % (payload["mode"], payload["wall_s"]))
        if summary:
            print(format_summary_table(summary, payload["scenarios"]))
        else:
            for r in results:
                print("  [%s] %s / %s -> %s" % (
                    "OK" if r["passed"] else "FAIL", r["controller"], r["scenario"], r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
