#!/usr/bin/env python3
"""Autonomous Waypoint & Task Navigation Engine for PX4 v1.18 + Jetson Offboard Executive.

Pure-Python + NumPy core (Python 3.6-safe; zero ROS 2 / MAVLink runtime imports) implementing:
  - General-purpose JSON/YAML mission schema and strict validator:
      goto, hover/dwell, yaw_scan/inspect, deliver_hover/payload_hook, rth, land
  - Smooth jerk/accel-limited trajectory generator matched to Kakute H7 PX4 v1.18 limits
    (log13: MPC_XY_VEL_MAX=1.0 m/s, MPC_ACC_HOR=1.5 m/s^2, MPC_JERK_MAX=3.5 m/s^3,
     MPC_MAN_Y_MAX=20 deg/s, MPC_Z_VEL_MAX_UP=0.7 m/s)
  - Obstacle-aware local navigation from 72x5 deg obstacle_px4 bins (360-deg lidar + D430 depth):
      rolling local 2D occupancy grid (0.15 m res) + exact L2 EDT inflation + flat-1D A* replanning +
      EGO-Planner ESDF-free {p, v} cubic B-spline smoother (Zhou et al. RA-L 2021) + curvature-aware
      speed profiler + FASTER depth_seen visibility-gated yaw-while-moving (Tordesillas T-RO 2021) +
      unified exact 2D Braking-Aware CBF-QP (Ames ECC 2019; Singletary IROS 2021/RA-L 2022) &
      non-cooperative ORCA (w=1.0, van den Berg STAR 2011) + 10 Hz lidar moving-bystander tracker +
      deadlock detection -> configurable abort_policy (rth | hold | land)
  - Seamless handoff to RTH (via OffboardExecutive) carrying recorded safe outbound breadcrumbs

Why each default is what it is:
  swept_radius_m=0.40 m    Conservative T810 swept radius (rth_test.py).
  clearance_margin_m=0.55  Plans >= 0.95 m center-to-obstacle (>= 0.55 m wall clearance, above the
                           0.45 m safety target); soft halo to 1.45 m biases A* through door centers.
  roll_half_m=12.0 m       Missions more than 20 m out: the grid moves with the drone (it stood still at take-off until
                           2026-12-23, so nothing was remembered beyond 20 m)
  wp_slack_pct=0.03        A waypoint inside a wall moves to the nearest free spot in sight, at most 3 % of the way flown
  wp_slack_max_m=1.5       and never more than this: position drift, not the wall, is wrong (docs/journal/2026-12-22_*.md, 6)
  astar_weight=1.35        A* looks towards the goal first, so a way may be up to 35 % longer than the shortest. With 1.0 and 2500
                           cells a goal behind a 1 m crate was "unreachable" in 33 of 44 made-up scenes (2026-12-24)
  plan_cells_per_tick=1500 The search goes on in the next tick, about 0.09 s of the Nano per tick, with no cap on the whole. "No way" is
                           said only when the free cells round the drone and round the goal are not connected
  squeeze_saves_m=3.0      A way round more than 3 m longer than straight: also look for one with 0.80 / 0.70 m to the walls
  detour_max_extra_m=15.0  Longer ways round are not taken: wait patience_s, then abort
  grid_res_m=0.15 m        20 m x 20 m grid = 135 x 135 cells -> < 0.6 ms total step on x86_64
                           (< 9% of 1 Jetson Nano A57 core @ 20 Hz).
  use_ego_bspline=True     ESDF-free {p, v} cubic B-spline + curvature profiler (a_lat_max=0.95 m/s^2)
                           removes the 0.55 m/s flat detour cap and sharp corner stop-go.
  use_fast_yaw=True        FASTER depth_seen known-free yaw-while-moving + 2.4 m spline lookahead
                           keeps the 0.95 m safety corridor inside D430 +-35 deg FOV (20 deg full-speed
                           bound) while eliminating blind 12 deg hover-to-yaw stalls (-32% flight time).
  use_cbf_guard=True       Exact 2D half-plane braking-aware CBF-QP (LP1/LP2/LP3, ~0.05 ms) preserves
                           100% tangential sliding velocity and unifies static + dynamic constraints.
  use_dynamic_orca=True    Non-cooperative ORCA (w=1.0, 2.8 s horizon, 0.50 m dyn margin) + 10 Hz
                           lidar moving-cluster tracker avoids 1.2 m/s walking humans without polluting
                           the static occupancy grid (narrow-corridor wall yield to 0.72 m).
  default_speed_ms=0.65    Leaves headroom inside MPC_XY_VEL_MAX=1.0 m/s and keeps belly-cam/VIO
                           feature tracking healthy (log13 p95 manual speed 0.55-0.72 m/s).
  yaw_rate_deg_s=18.0      Inside MPC_MAN_Y_MAX=20 deg/s; avoids VIO dropouts above ~20 deg/s.
  default_accel_ms2=0.80   Smooth tilt (< 6 deg, well inside MPC_TILTMAX_AIR=15 deg) with low ESC
                           thermal load (log13 ESCs reached 111 C under hard maneuvering).
"""
import heapq
import json
import math
import os
import threading
import time

import numpy as np

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

from nav_primitives import (
    ActivePerceptionYaw,
    CbfQpSafetyFilter,
    EgoBsplineOptimizer,
    LidarBystanderTracker,
    OrcaDynamicFilter,
    SmoothVelocityFilter,
    _QP_EPS,
    _linear_program_1,
    _linear_program_2,
    _linear_program_3,
    _sanitize_qp_lines,
    make_halfplane,
    solve_2d_halfplane_qp,
)
from offboard_exec import (
    NAN,
    OBS_INC_DEG,
    OBS_NB,
    OBS_UNKNOWN,
    make_action,
    wrap_pi,
)

# deliver_hover "marker": "B" (sheet sim/rth/pad_A3_B.pdf): steer to the sheet and deliver only over it. The belly picture is wide to
# the sides (1.48 m per metre of height) and short ahead and behind (0.61 m), so one turn on the spot looks at a whole disc of about
# 1.3 m around the waypoint without flying anywhere the drone has not been. Not seen after the turn: nothing is delivered.
MARKERS = ("B",)
MARKER_LOOK_S = 1.0            # look before turning
MARKER_TURN_RADS = math.radians(15.0)   # slow: VIO loses its features above 15-30 deg/s
MARKER_TURN_RAD = math.radians(200.0)
MARKER_LOST_S = 3.0            # not seen for this long: look again from where it was
MARKER_FRAMES = 8              # fixes in a row (5 Hz) before it counts as delivered over it
MARKER_FRESH_S = 0.6
MARKER_TOL_M = 0.12
MARKER_MAX_OFF_M = 2.5         # further from the waypoint than this is not our sheet

VALID_TASK_TYPES = ("goto", "hover", "dwell", "yaw_scan", "inspect", "deliver_hover", "payload_hook", "rth", "land")
VALID_YAW_POLICIES = ("face_target", "fixed", "hold")
VALID_ABORT_POLICIES = ("rth", "hold", "land")
# home_heading: n = forward and e = right of the nose at arming, and yaw_deg / dwell_at_deg count from that nose. The EKF's north is
# the nose when the Jetson and FC started, and 4 of 14 armings (2026-12-20..23) had the nose 150-180 deg away from it.
# map: x and y are metres in the saved lidar map named by "map", so a point is the same place in the hall on every flight. The EKF's heading
# is off by -8 to +8 deg from flight to flight (13 flights since 2026-12-21): 4 m beside a point 30 m out in the other frames.
VALID_FRAMES = ("home_ned", "local_ned", "home_heading", "map")
MAP_STEP_MAX_M = 3.0        # the map may move the waypoint by this much in flight; more means one of the two places was wrong

DEFAULT_MISSION_PARAMS = {
    "speed_ms": 0.65,
    "accel_ms2": 0.80,
    "jerk_ms3": 2.50,
    "z_speed_ms": 0.35,
    "yaw_rate_deg_s": 18.0,
    "accept_radius_m": 0.25,
    "accept_alt_m": 0.15,
    "accept_yaw_deg": 10.0,
    "yaw_policy": "face_target",
    "timeout_s": 60.0,
    "abort_policy": "rth",
}


def _finite(*vals):
    for v in vals:
        if v is None or not math.isfinite(float(v)):
            return False
    return True


def _norm_task_type(t):
    t = str(t or "").strip().lower()
    if t == "dwell":
        return "hover"
    if t == "inspect":
        return "yaw_scan"
    if t == "payload_hook":
        return "deliver_hover"
    return t


def validate_mission(data):
    """Validate and normalize a mission dict. Returns (ok: bool, errors: list[str], normalized: dict|None)."""
    errors = []
    if not isinstance(data, dict):
        return False, ["mission must be a JSON object/dict"], None

    frame = str(data.get("frame", "home_ned")).strip().lower()
    if frame not in VALID_FRAMES:
        errors.append("invalid frame '%s' (expected %s)" % (frame, "/".join(VALID_FRAMES)))

    if frame == "map" and not str(data.get("map") or "").strip():
        errors.append("frame 'map' needs \"map\": the name of the lidar map the points are in")

    raw_def = data.get("defaults") or {}
    if not isinstance(raw_def, dict):
        errors.append("defaults must be a dict")
        raw_def = {}

    defs = dict(DEFAULT_MISSION_PARAMS)
    for k, v in raw_def.items():
        if k in defs:
            defs[k] = v

    num_bounds = (
        ("speed_ms", 0.10, 1.00),
        ("accel_ms2", 0.15, 2.00),
        ("jerk_ms3", 0.30, 5.00),
        ("z_speed_ms", 0.10, 0.70),
        ("yaw_rate_deg_s", 3.0, 25.0),
        ("accept_radius_m", 0.08, 2.00),
        ("accept_alt_m", 0.05, 0.80),
        ("accept_yaw_deg", 2.0, 45.0),
        ("timeout_s", 3.0, 600.0),
    )

    for num_k, lo, hi in num_bounds:
        try:
            val = float(defs[num_k])
            if not math.isfinite(val) or val < lo or val > hi:
                errors.append("defaults.%s=%.3f out of [%.2f, %.2f]" % (num_k, val, lo, hi))
            defs[num_k] = val
        except (TypeError, ValueError):
            errors.append("defaults.%s must be numeric" % num_k)

    if defs["yaw_policy"] not in VALID_YAW_POLICIES:
        errors.append("defaults.yaw_policy invalid: %r" % defs["yaw_policy"])
    if defs["abort_policy"] not in VALID_ABORT_POLICIES:
        errors.append("defaults.abort_policy invalid: %r" % defs["abort_policy"])

    gf_raw = data.get("geofence")
    if gf_raw is None:
        gf_raw = {}
    elif not isinstance(gf_raw, dict):
        errors.append("geofence must be a dict")
        gf_raw = {}
    gf = {"radius_m": 15.0, "min_agl_m": 0.25, "max_agl_m": 3.0}
    for gk, gdef in (("radius_m", 15.0), ("min_agl_m", 0.25), ("max_agl_m", 3.0)):
        try:
            gval = float(gf_raw.get(gk, gdef))
            if not math.isfinite(gval):
                errors.append("geofence.%s non-finite" % gk)
            else:
                gf[gk] = gval
        except (TypeError, ValueError):
            errors.append("geofence.%s must be numeric" % gk)
    if not (1.0 <= gf["radius_m"] <= 200.0):
        errors.append("geofence.radius_m=%.2f out of [1.0, 200.0]" % gf["radius_m"])
    if not (0.20 <= gf["min_agl_m"] < gf["max_agl_m"] <= 8.0):
        errors.append("geofence AGL bounds [%.2f, %.2f] invalid" % (gf["min_agl_m"], gf["max_agl_m"]))

    tasks_raw = data.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) == 0:
        errors.append("tasks must be a non-empty list")
        tasks_raw = []

    def _check_opt_agl(nt_d, t_idx):
        if "agl" in nt_d and nt_d["agl"] is not None:
            try:
                agl_v = float(nt_d["agl"])
                if not math.isfinite(agl_v) or not (gf["min_agl_m"] <= agl_v <= gf["max_agl_m"]):
                    errors.append("task[%d] agl=%s outside geofence [%.2f, %.2f]" % (
                        t_idx, agl_v, gf["min_agl_m"], gf["max_agl_m"]))
                nt_d["agl"] = agl_v
            except (TypeError, ValueError):
                errors.append("task[%d] agl must be numeric" % t_idx)

    norm_tasks = []
    for idx, raw_t in enumerate(tasks_raw):
        if not isinstance(raw_t, dict):
            errors.append("task[%d] must be a dict" % idx)
            continue
        raw_type = str(raw_t.get("type", "")).strip().lower()
        if raw_type not in VALID_TASK_TYPES:
            errors.append("task[%d] unknown type '%s'" % (idx, raw_type))
            continue
        ttype = _norm_task_type(raw_type)
        nt = dict(defs)
        nt.update(raw_t)
        nt["type"] = ttype
        nt["orig_type"] = raw_type

        # Validate per-task numeric parameter overrides identically to mission defaults
        for num_k, lo, hi in num_bounds:
            try:
                val = float(nt[num_k])
                if not math.isfinite(val) or val < lo or val > hi:
                    errors.append("task[%d].%s=%.3f out of [%.2f, %.2f]" % (idx, num_k, val, lo, hi))
                nt[num_k] = val
            except (TypeError, ValueError):
                errors.append("task[%d].%s must be numeric" % (idx, num_k))

        if nt["yaw_policy"] not in VALID_YAW_POLICIES:
            errors.append("task[%d] invalid yaw_policy '%s'" % (idx, nt["yaw_policy"]))
        if nt["abort_policy"] not in VALID_ABORT_POLICIES:
            errors.append("task[%d] invalid abort_policy '%s'" % (idx, nt["abort_policy"]))

        if ttype == "goto":
            if frame == "map" and "x" in nt and "y" in nt and "n" not in nt and "e" not in nt:
                try:
                    nt["n"], nt["e"] = float(nt["x"]), -float(nt["y"])      # map x forward, y left -> x forward, right
                except (TypeError, ValueError):
                    nt["n"] = nt["e"] = None
            elif frame == "map" and not (raw_t.get("_map_ne") is True and "n" in nt and "e" in nt):
                errors.append("task[%d] goto in the map frame takes 'x' and 'y' (map metres), not 'n' and 'e'" % idx)
            nt["_map_ne"] = frame == "map"
            if "n" not in nt or "e" not in nt:
                errors.append("task[%d] goto requires 'n' and 'e' coordinates" % idx)
            else:
                try:
                    nv, ev = float(nt["n"]), float(nt["e"])
                    agl = float(nt.get("agl", 1.05))
                    if not _finite(nv, ev, agl):
                        errors.append("task[%d] goto non-finite coords" % idx)
                    if not (gf["min_agl_m"] <= agl <= gf["max_agl_m"]):
                        errors.append("task[%d] agl=%.2f outside geofence [%.2f, %.2f]" % (
                            idx, agl, gf["min_agl_m"], gf["max_agl_m"]))
                    nt["n"], nt["e"], nt["agl"] = nv, ev, agl
                except (TypeError, ValueError):
                    errors.append("task[%d] goto coords must be numeric" % idx)
            if nt["yaw_policy"] == "fixed":
                if "yaw_deg" not in nt or nt["yaw_deg"] is None:
                    errors.append("task[%d] yaw_policy='fixed' requires 'yaw_deg'" % idx)
                else:
                    try:
                        yd = float(nt["yaw_deg"])
                        if not math.isfinite(yd):
                            errors.append("task[%d] yaw_deg non-finite" % idx)
                        nt["yaw_deg"] = yd
                    except (TypeError, ValueError):
                        errors.append("task[%d] yaw_deg must be numeric" % idx)
        elif ttype == "hover":
            try:
                dur = float(nt.get("duration_s", 2.0))
                if not math.isfinite(dur) or dur < 0.0:
                    errors.append("task[%d] hover duration_s invalid" % idx)
                nt["duration_s"] = dur
            except (TypeError, ValueError):
                errors.append("task[%d] hover duration_s must be numeric" % idx)
            if "yaw_deg" in nt and nt["yaw_deg"] is not None:
                try:
                    yd = float(nt["yaw_deg"])
                    if not math.isfinite(yd):
                        errors.append("task[%d] hover yaw_deg non-finite" % idx)
                    nt["yaw_deg"] = yd
                except (TypeError, ValueError):
                    errors.append("task[%d] hover yaw_deg must be numeric" % idx)
            _check_opt_agl(nt, idx)
        elif ttype == "yaw_scan":
            try:
                sw = float(nt.get("sweep_deg", 360.0))
                dw = float(nt.get("dwell_s", 0.8))
                if not math.isfinite(sw) or not math.isfinite(dw) or dw < 0.0:
                    errors.append("task[%d] yaw_scan sweep_deg/dwell_s invalid" % idx)
                nt["sweep_deg"], nt["dwell_s"] = sw, dw
            except (TypeError, ValueError):
                errors.append("task[%d] yaw_scan sweep_deg/dwell_s must be numeric" % idx)
            if "dwell_at_deg" in nt and nt["dwell_at_deg"] is not None:
                if not isinstance(nt["dwell_at_deg"], (list, tuple)):
                    errors.append("task[%d] dwell_at_deg must be a list" % idx)
                else:
                    try:
                        dlist = [float(a) for a in nt["dwell_at_deg"]]
                        if not all(math.isfinite(a) for a in dlist):
                            errors.append("task[%d] dwell_at_deg non-finite" % idx)
                        nt["dwell_at_deg"] = dlist
                    except (TypeError, ValueError):
                        errors.append("task[%d] dwell_at_deg must be numeric" % idx)
            else:
                nt["dwell_at_deg"] = None
            _check_opt_agl(nt, idx)
        elif ttype == "deliver_hover":
            try:
                dur = float(nt.get("duration_s", 3.0))
                stl = float(nt.get("settle_s", 1.0))
                if not math.isfinite(dur) or dur < 0.0 or not math.isfinite(stl) or stl < 0.0:
                    errors.append("task[%d] deliver_hover duration_s/settle_s invalid" % idx)
                nt["duration_s"], nt["settle_s"] = dur, stl
            except (TypeError, ValueError):
                errors.append("task[%d] deliver_hover duration_s/settle_s must be numeric" % idx)
            nt["action_name"] = str(nt.get("action_name", "deliver_hook"))
            if nt.get("marker") is not None and nt["marker"] not in MARKERS:
                errors.append("task[%d] marker must be one of %s" % (idx, "/".join(MARKERS)))
            hp = nt.get("hook_params")
            if hp is not None and not isinstance(hp, dict):
                errors.append("task[%d] hook_params must be a dict" % idx)
                nt["hook_params"] = {}
            else:
                nt["hook_params"] = dict(hp or {})
            _check_opt_agl(nt, idx)
        elif ttype == "rth":
            try:
                hm = float(nt.get("height_m", 1.05))
                if not math.isfinite(hm) or not (gf["min_agl_m"] <= hm <= gf["max_agl_m"]):
                    errors.append("task[%d] rth height_m=%s outside geofence [%.2f, %.2f]" % (
                        idx, hm, gf["min_agl_m"], gf["max_agl_m"]))
                nt["height_m"] = hm
            except (TypeError, ValueError):
                errors.append("task[%d] rth height_m must be numeric" % idx)
            nt["use_breadcrumbs"] = bool(nt.get("use_breadcrumbs", True))
        elif ttype == "land":
            try:
                stl = float(nt.get("settle_s", 0.8))
                if not math.isfinite(stl) or stl < 0.0:
                    errors.append("task[%d] land settle_s invalid" % idx)
                nt["settle_s"] = stl
            except (TypeError, ValueError):
                errors.append("task[%d] land settle_s must be numeric" % idx)

        norm_tasks.append(nt)

    if errors:
        return False, errors, None

    normalized = {
        "id": str(data.get("id", "mission_0")),
        "name": str(data.get("name", "Unnamed Mission")),
        "frame": frame,
        "map": str(data.get("map") or "").strip() or None,
        "defaults": defs,
        "geofence": gf,
        "tasks": norm_tasks,
    }
    return True, [], normalized


def load_mission(path_or_dict):
    """Load and validate a mission from a dict or JSON/YAML file path."""
    if isinstance(path_or_dict, dict):
        raw = path_or_dict
    else:
        path = str(path_or_dict)
        with open(path, "r") as f:
            txt = f.read()
        if path.lower().endswith((".yaml", ".yml")):
            try:
                import yaml
                raw = yaml.safe_load(txt)
            except ImportError:
                raw = json.loads(txt)
        else:
            raw = json.loads(txt)
    ok, errors, norm = validate_mission(raw)
    if not ok:
        raise ValueError("Invalid mission: " + "; ".join(errors))
    return norm


class PlannerConfig(object):
    """Tunable local obstacle-avoidance and trajectory parameters (ready for GPU/MC sweeps)."""

    DEFAULTS = {
        "grid_res_m": 0.15,
        "grid_half_m": 10.0,
        "swept_radius_m": 0.40,
        "clearance_margin_m": 0.55,     # hard inflation = 0.95 m center-to-obstacle (>= 0.45 m under drift+lag)
        # No way with that margin: plan again with these, for squeeze_m of flight. A wall seen at a shallow angle 3-5 m ahead is
        # marked up to 0.5 m inside a 3 m corridor (5 deg bins + depth) and "sealed" it (SITL 2026-12-23). The live guard
        # (reactive_hard_m) is not relaxed.
        "squeeze_margins_m": (0.40, 0.30),
        "squeeze_m": 2.0,
        # The full margin closes a 2.0 m door, but walls not seen yet look open: the drone flew 40-100 m along them for an opening before
        # it squeezed (model, 2026-12-24). A way with a smaller margin is taken when it is this much shorter.
        "squeeze_saves_m": 3.0,
        # Not again for this long after the drone stood still in front of such a gap (two crates 1.7 m apart, 2026-12-24).
        "shortcut_pause_s": 30.0,
        # A way round this much longer than the straight line is not taken: it leads through ground nobody has seen, and the battery check
        # before the start counted the straight way. Wait patience_s instead (somebody in a corridor walks on), then abort.
        # The same number limits how far the drone goes away again from the nearest it has been to the waypoint: each new plan starts from
        # where it is, so without that a waypoint inside a wall led it 27 m past, bit by bit (SITL, 2026-12-24).
        "detour_max_extra_m": 15.0,
        "soft_halo_m": 1.45,            # soft clearance preference halo in A*
        "soft_cost_weight": 3.5,        # extra cost near obstacles so paths favor corridor centers
        "unknown_cell_cost": 1.35,      # mild penalty for traversing unseen cells
        # The rest of the way counts this much in the A* order. 1.0 with unseen floor at 1.35 looked at nearly every open cell of a hall
        "astar_weight": 1.35,
        "plan_cells_per_tick": 1500,    # a longer search goes on in the next tick: 1500 cells x 60 us = 0.09 s on the Nano (estimate)
        "occ_hit_inc": 1.0,
        "occ_miss_dec": 0.25,
        "occ_thresh": 1.6,              # far hits require >= 2 scans; close hits (< 2.5 m) latch immediately
        "occ_max": 5.0,
        "max_grid_hit_m": 5.5,          # ignore far >5.5 m 5-deg smeared hits in local grid
        "replan_period_s": 0.50,
        "lookahead_m": 0.95,
        "direct_clear_m": 1.25,         # min polar clearance along direct beam to skip detour
        # The straight line must be clear for this long before a detour ends: beside a door or crate it changed every 0.1 s (2026-12-24)
        "direct_hold_s": 0.5,
        "reactive_hard_m": 0.95,        # 0.40 m swept + 0.55 m reactive hard stop (leaves >= 0.45 m under lag)
        "reactive_soft_m": 1.35,        # onset of smooth reactive braking/tangential deflection
        "repulse_gain": 0.45,
        "max_repulse_ms": 0.22,
        "obs_delay_s": 0.25,
        "brake_accel_ms2": 1.25,
        "yaw_before_move_deg": 12.0,    # face travel direction before moving so forward D430 depth sees low tables!
        "unknown_inspect_s": 3.0,
        "deadlock_window_s": 10.0,
        "deadlock_min_progress_m": 0.25,
        "blocked_timeout_s": 3.5,       # obstacle too close during hover, delivery or landing
        "patience_s": 30.0,             # no way to the waypoint or no progress for this long: abort. 3.5 s until 2026-12-23,
                                        # which flew the box home when somebody stood in the corridor
        "max_carrot_lead_m": 0.60,
        "setpoint_mode": "vel_ned",     # "vel_ned" or "pos_vel_ned"
        "alt_kp": 0.9,
        "yaw_kp": 1.6,
        "pos_hold_kp": 1.0,
        # Wave-4 SOTA local planning, CBF-QP & ORCA dynamic avoidance (all independently toggleable)
        "use_ego_bspline": True,        # ESDF-free {p, v} cubic B-spline + curvature speed profiler
        "use_cbf_guard": True,          # exact 2D braking-aware CBF-QP (pair with use_ego_bspline!)
        "use_fast_yaw": True,           # FASTER depth_seen yaw-while-moving + spline yaw lookahead
        "use_dynamic_orca": True,       # non-cooperative ORCA (w=1.0) + 10 Hz lidar bystander tracker
        "a_lat_max_ms2": 0.95,          # curvature-limited lateral accel bound on B-spline bends
        "yaw_lookahead_m": 2.40,        # B-spline arc lookahead for pre-rotating D430 into turns
        "cbf_gamma": 1.15,              # linear class-K CBF gain (1/s)
        "cbf_gamma_rec": 0.85,          # encroachment outward recovery gain (1/s)
        "orca_dyn_margin_m": 0.50,      # extra safety standoff beyond R_drone + R_bystander
        "orca_time_horizon_s": 2.8,     # truncated VO lookahead horizon (s)
        "orca_responsibility": 1.0,     # 1.0 = non-cooperative walking human (drone takes 100% duty)
        "orca_wall_yield_m": 0.72,      # temporary static wall standoff when passing human in narrow hall
        "tracker_min_speed_ms": 0.45,   # minimum tracked cluster speed to classify as moving bystander
        "near_clear_frames": 12,        # consecutive clear depth frames required to carve < 1.65 m phantom cells
        # Long legs (2026-12-23): position drifts 1-3 % of the way, so a waypoint may lie inside a wall
        "wp_slack_pct": 0.03,           # a waypoint in a wall may move by this share of the way flown ...
        "wp_near_wall_m": 0.60,         # at any distance it may move this far off a wall: the way keeps 0.95 m (0.70 m squeezed) and
                                        # walls are marked up to 0.5 m too near, so a waypoint 1.2 m from a wall was "unreachable",
                                        # and the mission was given up after 30 s (SITL 2026-12-23)
        "wp_slack_max_m": 1.5,          # ... but never further than this
        "roll_half_m": 12.0,            # half size of the grid that moves with the drone (missions over 20 m out)
        "async_plan": False,            # opt-in latest-request-wins background A* + EGO B-spline worker
        "plan_accept_m": 0.80,          # max drone drift from async plan start to accept worker result
        "info_bias_enabled": True,      # L3 bounded Fisher-info yaw bias inside D430 +-35 deg safe cone
    }

    def __init__(self, **kwargs):
        for k, v in self.DEFAULTS.items():
            setattr(self, k, v)
        for k, v in kwargs.items():
            if k not in self.DEFAULTS:
                raise ValueError("Unknown PlannerConfig parameter: %s" % k)
            setattr(self, k, v)

    def to_dict(self):
        return dict((k, getattr(self, k)) for k in self.DEFAULTS)

    @classmethod
    def from_dict(cls, d):
        return cls(**dict((k, v) for k, v in (d or {}).items() if k in cls.DEFAULTS))


def _line_clear(bf, n, o0, o1, res, p0, p1):
    x0 = float(p0[0])
    y0 = float(p0[1])
    dx = float(p1[0]) - x0
    dy = float(p1[1]) - y0
    steps = max(2, int(math.ceil(math.hypot(dx, dy) / (res * 0.6))))
    inv_res = 1.0 / res
    inv_s = 1.0 / float(steps)
    fx = (x0 - o0) * inv_res
    fy = (y0 - o1) * inv_res
    dfx = dx * inv_res * inv_s
    dfy = dy * inv_res * inv_s
    _floor = math.floor
    for s in range(1, steps + 1):
        ci = int(_floor(fx + dfx * s + 0.5))
        cj = int(_floor(fy + dfy * s + 0.5))
        if 0 <= ci < n and 0 <= cj < n:
            if bf[ci * n + cj]:
                return False
    return True


def _way_len(start_ne, path):
    pts = [start_ne] + list(path)
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _way_to_goal(start_ne, path, goal_ne):
    """Length of the way and on to the goal. A goal beyond the grid ends the way at the edge of the grid, 10 m off: compared with the
    straight line to the goal itself, a way 20 m round looked short, and the door beside the drone was never tried (2026-12-24)."""
    return _way_len(start_ne, path) + math.hypot(goal_ne[0] - path[-1][0], goal_ne[1] - path[-1][1])


class LocalOccupancyGrid(object):
    """Lightweight 2D NED local occupancy grid updated from 72x5 deg obstacle_px4 polar bins.

    Built for Jetson Nano speed: 0.15 m cells over 20 m x 20 m (134 x 134), vectorized NumPy hit
    updates and precomputed morphological inflation kernel; 8-connected A* with line-of-sight string-pulling
    (AStarSearch), carried over several ticks.
    """

    def __init__(self, cfg, origin_ne=(0.0, 0.0)):
        self.cfg = cfg
        self.res = float(cfg.grid_res_m)
        self.half = float(cfg.grid_half_m)
        self.n_cells = int(round(2.0 * self.half / self.res)) + 1
        self.origin = np.array([float(origin_ne[0]), float(origin_ne[1])], dtype=np.float64)
        self.occ = np.zeros((self.n_cells, self.n_cells), dtype=np.float32)
        self.seen = np.zeros((self.n_cells, self.n_cells), dtype=np.bool_)
        self.blocked = np.zeros((self.n_cells, self.n_cells), dtype=np.bool_)
        self.soft_pen = np.zeros((self.n_cells, self.n_cells), dtype=np.float32)
        self._occ_flat = self.occ.ravel()
        self._seen_flat = self.seen.ravel()
        self._near_clear_hits = np.zeros(self.n_cells * self.n_cells, dtype=np.uint8)
        self._blocked_flat = bytearray(self.n_cells * self.n_cells)
        self._edt_src = np.empty((self.n_cells, self.n_cells), dtype=np.uint8)
        self._edt_dst = np.empty((self.n_cells, self.n_cells), dtype=np.float32)
        self._dirty = False
        self._dirty_carve = False
        self._inflated_once = False
        self._pending_hits = []

        self._margins = {}
        self.set_margin(cfg.clearance_margin_m)
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._bin_angles_f32 = self._bin_angles.astype(np.float32)
        self._in_depth_cone = (np.arange(OBS_NB) <= 7) | (np.arange(OBS_NB) >= (OBS_NB - 7))
        # Sub-cell ray sampling (0.85 * res <= 1.0 * res) so stationary clear rays never
        # leapfrog over an occupied grid cell while carving transient far-range phantom hits.
        self._ray_step = self.res * 0.85
        self._ray_dists = np.arange(self._ray_step, 6.0 + 1e-6, self._ray_step, dtype=np.float32)

    def set_margin(self, margin_m):
        """Distance kept from marked cells beyond the swept radius: disk offsets and EDT parameters for the hard inflation and
        the soft clearance halo."""
        if margin_m not in self._margins:
            hard = float(self.cfg.swept_radius_m + margin_m)
            soft = float(self.cfg.soft_halo_m)
            hc, sc = int(math.ceil(hard / self.res)), int(math.ceil(soft / self.res))
            hd, sd = self._make_disk(hc, hard), self._make_soft_disk(sc, hard, soft)
            self._margins[margin_m] = {
                "_hard_r_m": hard, "_soft_r_m": soft, "_soft_span": max(0.05, soft - hard),
                "_hard_r_cells": hc, "_soft_r_cells": sc, "_hard_disk": hd, "_soft_disk": sd,
                "_hd_di": np.array([d[0] for d in hd], dtype=np.int32), "_hd_dj": np.array([d[1] for d in hd], dtype=np.int32),
                "_sd_di": np.array([d[0] for d in sd], dtype=np.int32), "_sd_dj": np.array([d[1] for d in sd], dtype=np.int32),
                "_sd_w": np.array([d[2] for d in sd], dtype=np.float32)}
        self.__dict__.update(self._margins[margin_m])
        self.margin_m = margin_m
        self._pending_hits = []
        self._dirty = self._dirty_carve = True

    def recenter(self, pos_ne, extra=None):
        """Move the grid by whole cells once the drone comes within 6 m of its edge; cells far behind are forgotten.
        Until 2026-12-23 the grid stood still at home: more than 20 m out nothing was remembered and every segment looked
        clear. extra: another array of the grid's shape to move along. Returns it (moved), or None when nothing moved."""
        d = np.asarray(pos_ne, dtype=np.float64) - self.origin
        if max(abs(float(d[0])), abs(float(d[1]))) < self.half - 6.0:
            return None
        n = self.n_cells
        a = [int(max(-n, min(n, round(float(v) / self.res)))) for v in d]
        src = tuple(slice(max(0, k), n + min(0, k)) for k in a)
        dst = tuple(slice(max(0, -k), n + min(0, -k)) for k in a)

        def moved(m):
            out = np.zeros_like(m)
            out[dst] = m[src]
            return out
        self.rebuild_inflation()   # uses up _pending_hits, which are cell numbers of the old place
        self.occ[:] = moved(self.occ)      # in place: _occ_flat and _seen_flat are views
        self.seen[:] = moved(self.seen)
        self._near_clear_hits = moved(self._near_clear_hits.reshape(n, n)).ravel()
        self.origin = self.origin + np.array(a, dtype=np.float64) * self.res
        self._pending_hits = []
        self._dirty = self._dirty_carve = True
        self._inflated_once = False
        return moved(extra) if extra is not None and extra.shape == (n, n) else self.occ

    def free_near(self, goal_ne, from_ne, slack_m, drift_m=None):
        """goal_ne itself when it is free (or off the grid); else the nearest free point within slack_m that can be seen
        from from_ne; else, when drift_m (how wrong the position can be) is given and no mark is that near to goal_ne, so that
        goal_ne is on its side of the obstacle for sure, the nearest one on that side; else None. The last one is for a waypoint close behind a crate: nothing beside it can be seen from in front of the crate, so until
        2026-12-30 the drone hovered 3 m before it for 30 s and went home, with room on both sides."""
        self.rebuild_inflation()
        gi, gj = self.world_to_cell(goal_ne[0], goal_ne[1])
        if not self.in_bounds(gi, gj) or not self.blocked[gi, gj]:
            return np.array(goal_ne, dtype=np.float64)
        k = int(slack_m / self.res)
        i0, i1, j0, j1 = max(0, gi - k), min(self.n_cells, gi + k + 1), max(0, gj - k), min(self.n_cells, gj + k + 1)
        ii, jj = np.nonzero(~self.blocked[i0:i1, j0:j1])
        if not len(ii):
            return None
        w = np.column_stack(self.cell_to_world(ii + i0, jj + j0))
        d = np.hypot(w[:, 0] - goal_ne[0], w[:, 1] - goal_ne[1])
        for q in np.argsort(d)[:200]:
            if d[q] > slack_m:
                break
            if self.segment_clear(from_ne, w[q]):
                return w[q]
        if drift_m is None:
            return None
        k = int(math.ceil(max(float(drift_m), self.res) / self.res))
        if np.any(self.occ[max(0, gi - k):gi + k + 1, max(0, gj - k):gj + k + 1] >= self.cfg.occ_thresh):
            return None
        for q in np.argsort(d)[:200]:
            if d[q] > slack_m:
                break
            if self._no_mark_between(goal_ne, w[q]):
                return w[q]
        return None

    def _no_mark_between(self, p0, p1):
        """No cell with a mark of its own on the line p0 -> p1 (the margin round the marks does not count)."""
        k = max(1, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (0.4 * self.res))))
        for i in range(k + 1):
            c = self.world_to_cell(p0[0] + (p1[0] - p0[0]) * i / float(k), p0[1] + (p1[1] - p0[1]) * i / float(k))
            if not self.in_bounds(*c) or self.occ[c] >= self.cfg.occ_thresh:
                return False
        return True

    def _make_disk(self, r_cells, r_m):
        offs = []
        r2 = r_m * r_m
        for di in range(-r_cells, r_cells + 1):
            for dj in range(-r_cells, r_cells + 1):
                if (di * self.res) ** 2 + (dj * self.res) ** 2 <= r2 + 1e-6:
                    offs.append((di, dj))
        return offs

    def _make_soft_disk(self, r_cells, hard_m, soft_m):
        offs = []
        span = max(0.05, soft_m - hard_m)
        for di in range(-r_cells, r_cells + 1):
            for dj in range(-r_cells, r_cells + 1):
                d = math.hypot(di * self.res, dj * self.res)
                if hard_m < d <= soft_m:
                    w = (soft_m - d) / span
                    offs.append((di, dj, float(w)))
        return offs

    def world_to_cell(self, n, e):
        ci = int(round((float(n) - self.origin[0] + self.half) / self.res))
        cj = int(round((float(e) - self.origin[1] + self.half) / self.res))
        return ci, cj

    def cell_to_world(self, ci, cj):
        n = self.origin[0] - self.half + ci * self.res
        e = self.origin[1] - self.half + cj * self.res
        return n, e

    def in_bounds(self, ci, cj):
        return 0 <= ci < self.n_cells and 0 <= cj < self.n_cells

    def update_from_bins(self, pos_ne, yaw, bins, max_hit_m=None):
        """Integrate one 72-bin obstacle_px4 scan (cm, BODY_FRD) into the local NED grid (vectorized NumPy)."""
        # Only consecutive scans can certify clearance of a near obstacle.
        previous_clear = self._near_clear_hits
        self._near_clear_hits = np.zeros_like(previous_clear)
        if bins is None or len(bins) != OBS_NB:
            return
        if max_hit_m is None:
            max_hit_m = float(self.cfg.max_grid_hit_m)
        b = np.asarray(bins, dtype=np.float32)
        valid = np.isfinite(b) & (b >= np.float32(0.0)) & (b < np.float32(OBS_UNKNOWN - 0.5))
        if not np.any(valid):
            return
        r_m = b[valid] * np.float32(0.01)
        angles = np.float32(yaw) + self._bin_angles_f32[valid]
        ca = np.cos(angles)
        sa = np.sin(angles)
        inv_res = np.float32(1.0 / self.res)
        n_c = self.n_cells
        pn_c = np.float32((float(pos_ne[0]) - (self.origin[0] - self.half)) / self.res)
        pe_c = np.float32((float(pos_ne[1]) - (self.origin[1] - self.half)) / self.res)
        occ_thresh = np.float32(self.cfg.occ_thresh)
        occ_flat = self._occ_flat
        seen_flat = self._seen_flat

        # Vectorized free-space observation & carving along known rays (step = 1.2 * res up to 6.0 m).
        # CRITICAL: side/rear bins (> 35 deg off nose) come from 2D lidar only and shoot OVER low
        # obstacles (e.g. 0.65 m tables) that forward D430 depth saw. Only carve/decay existing
        # occupancy inside the forward +-35 deg 3D depth cone; outside it only mark `seen`.
        in_depth_cone = self._in_depth_cone[valid]
        ray_len = np.minimum(r_m, np.float32(6.0)) - np.float32(self.res)
        max_len = float(np.max(ray_len))
        dirty = False
        carved = False
        if max_len > self.res:
            k_max = int((max_len - self._ray_step) / self._ray_step) + 1
            if k_max > self._ray_dists.size:
                k_max = self._ray_dists.size
            if k_max > 0:
                dists = self._ray_dists[:k_max]
                mask = dists[None, :] <= ray_len[:, None]
                if np.any(mask):
                    rr, cc = np.nonzero(mask)
                    dd_s = dists[cc] * inv_res
                    ci = np.rint(pn_c + ca[rr] * dd_s).astype(np.int32)
                    cj = np.rint(pe_c + sa[rr] * dd_s).astype(np.int32)
                    inb = (ci >= 0) & (ci < n_c) & (cj >= 0) & (cj < n_c)
                    if np.any(inb):
                        ci_b = ci[inb]
                        cj_b = cj[inb]
                        idx_b = ci_b * n_c + cj_b
                        seen_flat[idx_b] = True
                        # Inside forward +-35 deg D430 depth cone:
                        # - Beyond 1.65 m (outside low-table vFOV blind zone): carve immediately.
                        # - Inside 1.65 m: track consecutive unobstructed far depth readings
                        #   (r_m >= d + 0.45 m and r_m >= 2.0 m); carve phantom cells only after
                        #   near_clear_frames consecutive confirmations so real close low tables
                        #   seen briefly overhead during pitch/turns remain protected.
                        in_dc = in_depth_cone[rr[inb]]
                        dc_dists = dists[cc[inb]]
                        far_carve = in_dc & (dc_dists >= np.float32(1.65))
                        if np.any(far_carve):
                            cidx = idx_b[far_carve]
                            cur_occ = occ_flat[cidx]
                            nz = cur_occ > np.float32(0.0)
                            if np.any(nz):
                                cidx_nz = cidx[nz]
                                was_occ = cur_occ[nz] >= occ_thresh
                                new_occ = np.maximum(np.float32(0.0), cur_occ[nz] - np.float32(self.cfg.occ_miss_dec))
                                occ_flat[cidx_nz] = new_occ
                                self._near_clear_hits[cidx_nz] = np.uint8(0)
                                if np.any(was_occ & (new_occ < occ_thresh)):
                                    dirty = True
                                    carved = True
                        ray_r = r_m[rr[inb]]
                        near_carve = (
                            in_dc
                            & (dc_dists < np.float32(1.65))
                            & (ray_r >= np.float32(2.0))
                            & (ray_r >= dc_dists + np.float32(0.45))
                        )
                        if np.any(near_carve):
                            nidx = idx_b[near_carve]
                            n_occ = occ_flat[nidx]
                            nz_n = n_occ >= occ_thresh
                            if np.any(nz_n):
                                nidx_u = np.unique(nidx[nz_n])
                                cnt = np.minimum(
                                    np.uint16(255),
                                    previous_clear[nidx_u].astype(np.uint16) + np.uint16(1),
                                ).astype(np.uint8)
                                self._near_clear_hits[nidx_u] = cnt
                                ready = cnt >= np.uint8(max(3, int(self.cfg.near_clear_frames)))
                                if np.any(ready):
                                    ridx = nidx_u[ready]
                                    was_occ_n = occ_flat[ridx] >= occ_thresh
                                    new_occ_n = np.maximum(
                                        np.float32(0.0),
                                        occ_flat[ridx] - np.float32(max(self.cfg.occ_miss_dec * 2.0, 0.50)),
                                    )
                                    occ_flat[ridx] = new_occ_n
                                    cleared_n = was_occ_n & (new_occ_n < occ_thresh)
                                    if np.any(cleared_n):
                                        self._near_clear_hits[ridx[cleared_n]] = np.uint8(0)
                                        dirty = True
                                        carved = True

        # Vectorized obstacle hit marking (close hits < 2.5 m latch immediately to protect against low tables)
        hits = (r_m < np.float32(max_hit_m)) & (r_m > np.float32(0.15))
        if np.any(hits):
            hr = r_m[hits]
            hr_s = hr * inv_res
            hi = np.rint(pn_c + ca[hits] * hr_s).astype(np.int32)
            hj = np.rint(pe_c + sa[hits] * hr_s).astype(np.int32)
            inb = (hi >= 0) & (hi < n_c) & (hj >= 0) & (hj < n_c)
            if np.any(inb):
                hi_b = hi[inb]
                hj_b = hj[inb]
                hr_b = hr[inb]
                hidx = hi_b * n_c + hj_b
                seen_flat[hidx] = True
                cur_h = occ_flat[hidx]
                was_free = cur_h < occ_thresh
                inc_close = np.float32(max(self.cfg.occ_hit_inc, self.cfg.occ_thresh))
                inc = np.where(hr_b < np.float32(2.5), inc_close, np.float32(self.cfg.occ_hit_inc))
                new_h = np.minimum(np.float32(self.cfg.occ_max), cur_h + inc)
                occ_flat[hidx] = new_h
                self._near_clear_hits[hidx] = np.uint8(0)
                crossed = was_free & (new_h >= occ_thresh)
                if np.any(crossed):
                    dirty = True
                    if not carved and not self._dirty_carve and self._inflated_once:
                        ci_new = hi_b[crossed]
                        cj_new = hj_b[crossed]
                        if len(self._pending_hits) + ci_new.size <= 8:
                            for k_i in range(ci_new.size):
                                self._pending_hits.append((int(ci_new[k_i]), int(cj_new[k_i])))
                        else:
                            self._dirty_carve = True
                            self._pending_hits = []

        if carved:
            self._dirty_carve = True
            self._pending_hits = []
        if dirty:
            self._dirty = True

    def rebuild_inflation(self):
        """Recompute inflated hard obstacle mask and soft clearance halo (O(1) incremental or exact EDT)."""
        if not self._dirty:
            return
        self._dirty = False
        n = self.n_cells
        wt = np.float32(self.cfg.soft_cost_weight)

        # Fast path A: pure monotonic addition of <= 8 newly occupied cells (bit-exact union, ~0.015 ms)
        if not self._dirty_carve and self._inflated_once and 0 < len(self._pending_hits) <= 8:
            hits = self._pending_hits
            self._pending_hits = []
            hd_di, hd_dj = self._hd_di, self._hd_dj
            sd_di, sd_dj = self._sd_di, self._sd_dj
            sd_val = self._sd_w * wt
            blk = self.blocked
            spen = self.soft_pen
            for oi, oj in hits:
                ii = oi + hd_di
                jj = oj + hd_dj
                m = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
                blk[ii[m], jj[m]] = True
                spen[ii[m], jj[m]] = np.float32(0.0)
                si = oi + sd_di
                sj = oj + sd_dj
                sm = (si >= 0) & (si < n) & (sj >= 0) & (sj < n)
                sim, sjm = si[sm], sj[sm]
                unblk = ~blk[sim, sjm]
                if np.any(unblk):
                    ui, uj = sim[unblk], sjm[unblk]
                    spen[ui, uj] = np.maximum(spen[ui, uj], sd_val[sm][unblk])
            self._blocked_flat = bytearray(blk.ravel())
            return

        self._dirty_carve = False
        self._pending_hits = []
        occ_mask = self.occ >= np.float32(self.cfg.occ_thresh)
        if not np.any(occ_mask):
            self.blocked.fill(False)
            self.soft_pen.fill(np.float32(0.0))
            self._blocked_flat = bytearray(n * n)
            self._inflated_once = True
            return

        # Fast path B: exact L2 Euclidean Distance Transform via OpenCV (~0.17 ms vs ~4.4 ms disk loop)
        if _cv2 is not None:
            np.logical_not(occ_mask, out=self._edt_src)
            _cv2.distanceTransform(self._edt_src, _cv2.DIST_L2, _cv2.DIST_MASK_PRECISE, dst=self._edt_dst)
            hard_c = np.float32(self._hard_r_m / self.res + 1e-5)
            soft_c = np.float32(self._soft_r_m / self.res + 1e-5)
            scale = np.float32((self.res / self._soft_span) * float(self.cfg.soft_cost_weight))
            np.less_equal(self._edt_dst, hard_c, out=self.blocked)
            self.soft_pen.fill(np.float32(0.0))
            halo = (~self.blocked) & (self._edt_dst <= soft_c)
            if np.any(halo):
                self.soft_pen[halo] = (np.float32(self._soft_r_m / self.res) - self._edt_dst[halo]) * scale
            self._blocked_flat = bytearray(self.blocked.ravel())
            self._inflated_once = True
            return

        # Fallback C (no OpenCV): pure-NumPy disk inflation
        occ_idx = np.argwhere(occ_mask)
        self.blocked.fill(False)
        self.soft_pen.fill(np.float32(0.0))
        oi = occ_idx[:, 0]
        oj = occ_idx[:, 1]
        for di, dj in self._hard_disk:
            ii = oi + di
            jj = oj + dj
            m = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
            self.blocked[ii[m], jj[m]] = True
        wt_f = float(self.cfg.soft_cost_weight)
        for di, dj, w in self._soft_disk:
            ii = oi + di
            jj = oj + dj
            m = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
            val = w * wt_f
            cur = self.soft_pen[ii[m], jj[m]]
            self.soft_pen[ii[m], jj[m]] = np.maximum(cur, val)
        self._blocked_flat = bytearray(self.blocked.ravel())
        self._inflated_once = True

    def segment_clear(self, p0, p1):
        """Return True if straight segment p0 -> p1 in NED does not touch any inflated blocked cell."""
        self.rebuild_inflation()
        return _line_clear(self._blocked_flat, self.n_cells, float(self.origin[0]) - self.half, float(self.origin[1]) - self.half,
                           self.res, p0, p1)

    def leg_clear(self, p0, p1, leave_m=1.25):
        """segment_clear(), or p0 lies inside the margin and the segment leaves it within leave_m, over cells without a mark of their
        own, and does not come back. A drone pushed into the margin could otherwise never keep a way: every leg starts blocked."""
        if self.segment_clear(p0, p1):
            return True
        c = self.world_to_cell(p0[0], p0[1])
        if not self.in_bounds(*c) or not self.blocked[c]:
            return False
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        for k in range(1, int(min(length, float(leave_m)) / (0.6 * self.res)) + 1):
            f = k * 0.6 * self.res / max(length, 1e-9)
            p = (p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1]))
            c = self.world_to_cell(p[0], p[1])
            if not self.in_bounds(*c) or self.occ[c] >= self.cfg.occ_thresh:
                return False
            if not self.blocked[c]:
                return self.segment_clear(p, p1)
        return False

    def plan_astar(self, start_ne, goal_ne, max_expansions=None, goal_tol_m=0.25):
        """8-connected A* on inflated grid with soft clearance halo + line-of-sight string-pulling, in one go.

        Returns list of NED (n, e) waypoints starting after start_ne and ending at goal_ne, or None. self.plan_status tells
        why there is none: "no way" (cut off by marked cells) or "running" (max_expansions used up; None = no limit).
        """
        search = AStarSearch(self, start_ne, goal_ne, goal_tol_m)
        self.plan_status = search.advance(self.n_cells * self.n_cells if max_expansions is None else max_expansions)
        return search.path


class AStarSearch(object):
    """One route search on a LocalOccupancyGrid that can be spread over several ticks: advance(cells) until status is no longer "running".

    status "found": path holds the waypoints. "no way": the goal is cut off by marked cells, or the start is boxed in. Running out
    of cells is never "no way": until 2026-12-24 one search ended after 2500 cells, the open floor of a hall used them up, and a
    1 m crate on the way to a goal 10-16 m away ended the mission after 30 s ("waypoint unreachable").
    Whether there is a way at all is known before the first cell: free cells are joined into areas (4 neighbours, as a diagonal step
    needs both cells beside it free). The search keeps the walls of the moment it began; the caller checks the way it flies.
    """

    def __init__(self, grid, start_ne, goal_ne, goal_tol_m=0.25, margin_m=None):
        """margin_m: plan with this margin, the grid keeps its own."""
        keep = grid.margin_m
        if margin_m is not None and margin_m != keep:
            grid.set_margin(margin_m)
        try:
            grid.rebuild_inflation()
            self._begin(grid, start_ne, goal_ne, goal_tol_m)
        finally:
            if grid.margin_m != keep:
                grid.set_margin(keep)

    def _begin(self, grid, start_ne, goal_ne, goal_tol_m):
        self.grid = grid
        self.longer_m = None        # length of the way with the full margin, when this looks for a narrower and shorter one
        self.start_ne = np.array([float(start_ne[0]), float(start_ne[1])])
        self.goal_ne = np.array([float(goal_ne[0]), float(goal_ne[1])])
        self.margin_m = grid.margin_m
        self.cells = 0              # cells expanded so far
        self.path = None
        self.dead_end = False       # the way stops in front of a wall: with this margin nothing seen so far leads on
        self.status = "no way"
        n = self.n = grid.n_cells
        self.o0 = float(grid.origin[0]) - grid.half
        self.o1 = float(grid.origin[1]) - grid.half
        bf = self._bf = grid._blocked_flat      # rebuild_inflation() makes a new one each time, so this one stays as it is
        si, sj = grid.world_to_cell(start_ne[0], start_ne[1])
        gi, gj = grid.world_to_cell(goal_ne[0], goal_ne[1])
        off_grid = not grid.in_bounds(gi, gj)   # goal beyond the grid: go as near to it as can be reached
        si = max(0, min(n - 1, si))
        sj = max(0, min(n - 1, sj))
        gi = max(0, min(n - 1, gi))
        gj = max(0, min(n - 1, gj))
        # The way begins where the drone is, not in the middle of its cell: from there the first leg could graze a marked cell that it
        # missed from the middle. The caller then dropped the way and searched again, the same way, for ever (hovering, 2026-12-24).
        self._from = self.start_ne
        if bf[si * n + sj]:
            self._from = None
            esc = self._escape(si, sj, gi, gj)
            if esc is None:
                return
            si, sj = esc
        area = self._area(si, sj)               # cells that can be reached, None: not known (no OpenCV)

        goal_out = grid.cell_to_world(gi, gj) if off_grid else (float(goal_ne[0]), float(goal_ne[1]))
        if off_grid:
            if area is not None and not area[gi, gj]:
                ii, jj = np.nonzero(area)
                hv = np.hypot(ii - gi, jj - gj)
                k = int(np.argmin(hv))
                if hv[k] >= math.hypot(si - gi, sj - gj) - 1.0 / grid.res:
                    return                      # not even a step of 1 m forward
                gi, gj = int(ii[k]), int(jj[k])
                goal_out = grid.cell_to_world(gi, gj)
                self.dead_end = hv[k] * grid.res > 1.0
        elif bf[gi * n + gj]:
            # If the nominal goal cell sits slightly inside the inflated margin (e.g. EKF drift),
            # snap to the nearest unblocked cell within the task's acceptance radius so we still
            # arrive safely with full clearance.
            r_tol = max(1, int(math.ceil(float(goal_tol_m) / grid.res)))
            best_g = None
            best_d = float(goal_tol_m) + 1e-6
            for ni in range(max(0, gi - r_tol), min(n, gi + r_tol + 1)):
                for nj in range(max(0, gj - r_tol), min(n, gj + r_tol + 1)):
                    if not bf[ni * n + nj] and (area is None or area[ni, nj]):
                        wn, we = grid.cell_to_world(ni, nj)
                        d = math.hypot(wn - goal_ne[0], we - goal_ne[1])
                        if d <= best_d:
                            best_d = d
                            best_g = (ni, nj, wn, we)
            if best_g is None:
                return
            gi, gj = best_g[0], best_g[1]
            goal_out = (best_g[2], best_g[3])
        elif area is not None and not area[gi, gj]:
            return

        self._off_grid, self._goal_out = off_grid, goal_out
        self._s, self._g = (si, sj), (gi, gj)
        self._start_idx, self._goal_idx = si * n + sj, gi * n + gj
        if self._start_idx == self._goal_idx:
            self.path, self.status = [goal_out], "found"
            return
        # Per-cell traversal multiplier (1.0 + soft_pen + unknown_pen)
        unk_add = np.float32(float(grid.cfg.unknown_cell_cost) - 1.0)
        mult_arr = np.float32(1.0) + grid.soft_pen
        if unk_add != 0.0:
            mult_arr = np.where(grid.seen, mult_arr, mult_arr + unk_add)
        self._mult = mult_arr.ravel().tolist()
        self._w = float(grid.cfg.astar_weight)
        nn = n * n
        self._g_score = [1e18] * nn
        self._came = [-1] * nn
        self._closed = bytearray(nn)
        self._g_score[self._start_idx] = 0.0
        self._heap = [(0.0, 0.0, self._start_idx)]
        self.status = "running"

    def _area(self, si, sj):
        if _cv2 is None:
            return None
        lab = _cv2.connectedComponents(np.logical_not(self.grid.blocked).astype(np.uint8), connectivity=4)[1]
        return lab == lab[si, sj]

    def _escape(self, si, sj, gi, gj):
        """If drone drifted or a close transient hit inflated over start_ne, escape to the nearest
        free cell outside the hard inflation disk (up to _hard_r_cells + 1) WITHOUT crossing any
        raw occupied obstacle cell (never jumps across a real wall!)."""
        n, bf = self.n, self._bf
        occ_flat = self.grid._occ_flat
        occ_thr = np.float32(self.grid.cfg.occ_thresh)
        best_c = None
        best_d = 1e9
        for r in range(1, max(5, self.grid._hard_r_cells + 2)):
            for di in range(-r, r + 1):
                ni = si + di
                if not (0 <= ni < n):
                    continue
                row = ni * n
                for dj in range(-r, r + 1):
                    if abs(di) != r and abs(dj) != r:
                        continue
                    nj = sj + dj
                    if 0 <= nj < n and not bf[row + nj]:
                        # Verify straight ray from (si, sj) to (ni, nj) crosses zero raw occupied cells
                        # AND never squeezes diagonally between orthogonal occupied corner neighbors
                        # (prevents escaping through a sealed 1-cell 45-deg wall, box, or diamond).
                        steps_e = max(abs(di), abs(dj))
                        raw_ok = True
                        pi_e, pj_e = si, sj
                        for st_k in range(1, steps_e + 1):
                            ei = int(round(si + di * (st_k / float(steps_e))))
                            ej = int(round(sj + dj * (st_k / float(steps_e))))
                            if occ_flat[ei * n + ej] >= occ_thr:
                                raw_ok = False
                                break
                            if ei != pi_e and ej != pj_e:
                                if (occ_flat[pi_e * n + ej] >= occ_thr
                                        or occ_flat[ei * n + pj_e] >= occ_thr):
                                    raw_ok = False
                                    break
                            pi_e, pj_e = ei, ej
                        if not raw_ok:
                            continue
                        d = math.hypot(ni - gi, nj - gj)
                        if d < best_d:
                            best_d = d
                            best_c = (ni, nj)
            if best_c is not None:
                break
        return best_c

    def advance(self, max_cells):
        """Expand up to max_cells more cells. Returns the status."""
        if self.status != "running":
            return self.status
        n, bf, w = self.n, self._bf, self._w
        gi, gj = self._g
        goal_idx = self._goal_idx
        cell_mult, g_score, came_from, closed, heap = self._mult, self._g_score, self._came, self._closed, self._heap
        _heappop = heapq.heappop
        _heappush = heapq.heappush
        _diag_k = 1.41421356 - 2.0
        neighbors = (
            (-n, -1, 0, 1.0), (n, 1, 0, 1.0), (-1, 0, -1, 1.0), (1, 0, 1, 1.0),
            (-n - 1, -1, -1, 1.41421356), (-n + 1, -1, 1, 1.41421356),
            (n - 1, 1, -1, 1.41421356), (n + 1, 1, 1, 1.41421356),
        )
        expansions = 0
        while heap:
            if expansions >= max_cells:
                self.cells += expansions
                return self.status
            _, cur_g, cur = _heappop(heap)
            if closed[cur]:
                continue
            closed[cur] = 1
            if cur == goal_idx:
                self.cells += expansions
                return self._finish(goal_idx, self._goal_out)
            expansions += 1
            ci = cur // n
            cj = cur - ci * n
            for d_idx, di, dj, step_c in neighbors:
                ni = ci + di
                nj = cj + dj
                if ni < 0 or ni >= n or nj < 0 or nj >= n:
                    continue
                nxt = cur + d_idx
                if closed[nxt] or bf[nxt]:
                    continue
                # Prevent corner-cutting diagonally between two blocked cells
                if di != 0 and dj != 0 and (bf[cur + di * n] or bf[cur + dj]):
                    continue
                ng = cur_g + step_c * cell_mult[nxt]
                if ng < g_score[nxt]:
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    ddi = ni - gi
                    if ddi < 0:
                        ddi = -ddi
                    ddj = nj - gj
                    if ddj < 0:
                        ddj = -ddj
                    hv = (ddi + ddj) + _diag_k * (ddi if ddi < ddj else ddj)
                    _heappush(heap, (ng + w * hv, ng, nxt))
        self.cells += expansions
        # Everything within reach was looked at (only without OpenCV: _area() knows it before)
        if self._off_grid:
            ii, jj = np.divmod(np.flatnonzero(np.frombuffer(closed, dtype=np.uint8)), n)
            hv = np.hypot(ii - gi, jj - gj)
            k = int(np.argmin(hv))
            if hv[k] < math.hypot(self._s[0] - gi, self._s[1] - gj) - 1.0 / self.grid.res:
                best = int(ii[k]) * n + int(jj[k])
                return self._finish(best, (self.o0 + int(ii[k]) * self.grid.res, self.o1 + int(jj[k]) * self.grid.res))
        self.status = "no way"
        return self.status

    def _finish(self, goal_idx, goal_out):
        """Way in world coordinates, with greedy line-of-sight shortcuts (string-pulling) for smooth, non-zigzag detours."""
        n, res = self.n, self.grid.res
        self.status = "found"
        raw_pts = []
        cur = goal_idx
        while cur != self._start_idx:
            ci = cur // n
            raw_pts.append((self.o0 + ci * res, self.o1 + (cur - ci * n) * res))
            cur = self._came[cur]
        raw_pts.append((self.o0 + self._s[0] * res, self.o1 + self._s[1] * res) if self._from is None
                       else (float(self._from[0]), float(self._from[1])))
        raw_pts.reverse()
        raw_pts[-1] = goal_out
        self._mult = self._g_score = self._came = self._heap = None
        # From inside the margin the way out of it comes first. Left out, the next leg ran through marked cells: the way was dropped and
        # found again every other tick and the drone stood in the gap until the mission was given up (2026-12-24).
        first = 0 if self._from is None else 1
        if len(raw_pts) <= 2:
            self.path = raw_pts[first:] if len(raw_pts) == 2 else raw_pts
            return self.status
        smoothed = [raw_pts[0]]
        idx = 0
        n_pts = len(raw_pts)
        while idx < n_pts - 1:
            far = n_pts - 1
            while far > idx + 1:
                if _line_clear(self._bf, n, self.o0, self.o1, res, raw_pts[idx], raw_pts[far]):
                    break
                far -= 1
            smoothed.append(raw_pts[far])
            idx = far
        self.path = smoothed[first:]
        return self.status


# Core velocity filter, 2D QP, CBF-QP, EGO B-spline, ORCA, LidarBystanderTracker,
# and ActivePerceptionYaw are imported from nav_primitives.py (single source of truth).


def _snapshot_grid(grid):
    """Consistent copy of LocalOccupancyGrid for non-blocking background A* + B-spline planning."""
    g = LocalOccupancyGrid.__new__(LocalOccupancyGrid)
    g.cfg = PlannerConfig.from_dict(grid.cfg.to_dict())
    g.res = grid.res
    g.half = grid.half
    g.n_cells = grid.n_cells
    g.origin = grid.origin.copy()
    g.occ = grid.occ.copy()
    g.seen = grid.seen.copy()
    g.blocked = grid.blocked.copy()
    g.soft_pen = grid.soft_pen.copy()
    g._occ_flat = g.occ.ravel()
    g._seen_flat = g.seen.ravel()
    g._near_clear_hits = grid._near_clear_hits.copy()
    g._blocked_flat = bytearray(grid._blocked_flat)
    g._edt_src = np.empty((g.n_cells, g.n_cells), dtype=np.uint8)
    g._edt_dst = np.empty((g.n_cells, g.n_cells), dtype=np.float32)
    g._dirty = bool(grid._dirty)
    g._dirty_carve = bool(grid._dirty_carve)
    g._inflated_once = bool(grid._inflated_once)
    g._pending_hits = list(grid._pending_hits)
    g._margins, g.margin_m = grid._margins, grid.margin_m
    g._hard_r_m = grid._hard_r_m
    g._soft_r_m = grid._soft_r_m
    g._soft_span = grid._soft_span
    g._hard_r_cells = grid._hard_r_cells
    g._soft_r_cells = grid._soft_r_cells
    g._hard_disk = grid._hard_disk
    g._soft_disk = grid._soft_disk
    g._hd_di = grid._hd_di
    g._hd_dj = grid._hd_dj
    g._sd_di = grid._sd_di
    g._sd_dj = grid._sd_dj
    g._sd_w = grid._sd_w
    return g


class _MissionPlanWorker(object):
    """Daemon thread running plan_astar() + EgoBsplineOptimizer.optimize() off the 20 Hz loop.

    Latest request wins per owner so step_exec() stays < 2 ms p95 even under dense clutter replans.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._req = None
        self._res = {}
        self.busy_owner = None
        self.last_ms = None
        self._thr = threading.Thread(target=self._run, name="mission_plan", daemon=True)
        self._thr.start()

    def submit(self, owner, seq, epoch, grid, start_ne, goal_ne, goal_tol_m, bspline_opt=None):
        with self._cv:
            self._req = (
                owner, int(seq), int(epoch), _snapshot_grid(grid),
                np.array(start_ne, dtype=np.float64),
                np.array(goal_ne, dtype=np.float64),
                float(goal_tol_m),
                bspline_opt,
            )
            self._cv.notify()

    def busy(self, owner):
        with self._cv:
            return self.busy_owner == owner or (self._req is not None and self._req[0] == owner)

    def take(self, owner):
        with self._cv:
            return self._res.pop(owner, None)

    def cancel_owner(self, owner):
        with self._cv:
            if self._req is not None and self._req[0] == owner:
                self._req = None
            self._res.pop(owner, None)

    def _run(self):
        while True:
            with self._cv:
                while self._req is None:
                    self._cv.wait()
                req, self._req = self._req, None
                self.busy_owner = req[0]
            owner, seq, epoch, grid_snap, start_ne, goal_ne, goal_tol_m, bspline_opt = req
            t0 = time.time()
            spline = None
            err = None
            try:
                plan = grid_snap.plan_astar(start_ne, goal_ne, goal_tol_m=goal_tol_m)
                if plan and bspline_opt is not None:
                    spline = bspline_opt.optimize(start_ne, plan, grid_snap)
            except Exception as exc:  # noqa: BLE001 - never kill worker thread
                plan = None
                spline = None
                err = str(exc)
            with self._cv:
                self.last_ms = (time.time() - t0) * 1e3
                self._res[owner] = (seq, epoch, start_ne, goal_ne, plan, spline, err)
                self.busy_owner = None


_MP_WORKER = None
_MP_WORKER_LOCK = threading.Lock()
_MP_OWNER_SEQ = [0]


def _mission_plan_worker():
    global _MP_WORKER
    with _MP_WORKER_LOCK:
        if _MP_WORKER is None:
            _MP_WORKER = _MissionPlanWorker()
        return _MP_WORKER


class MissionNav(object):
    """Autonomous Waypoint & Task Navigation state machine implementing step_exec(obs)."""

    def __init__(self, mission, planner_cfg=None, payload_hook=None, residual_guidance=None):
        self.mission = load_mission(mission)
        self.cfg = (planner_cfg if isinstance(planner_cfg, PlannerConfig)
                    else PlannerConfig.from_dict(planner_cfg))
        self.payload_hook = payload_hook
        self.residual_guidance = residual_guidance

        self.tasks = self.mission["tasks"]
        self.task_idx = 0
        self.phase = "idle"
        self.reason = ""
        self.done = False
        self.cancelled = False

        # Per-task runtime state
        self._prev_t = None
        self._task_start_t = None
        self._hold_target = None       # (n, e, agl, yaw)
        self._scan_headings = []
        self._scan_idx = 0
        self._scan_dwell_since = None
        self._scan_start_yaw = None
        self._scan_accum_rad = 0.0
        self._scan_prev_yaw = None
        self._deliver_hook_fired = False
        self._deliver_settle_since = None
        self._deliver_hold_since = None
        self._map_tf = None            # frame "map": where the lidar map lies in the EKF's frame (set_map)
        self._mk = None                # state of the marker search (_marker_step)

        # Obstacle grid & detour state
        self.grid = None
        self._detour_path = []
        self._detour_active = False
        self._spline_cache = None
        self._orca_pause_s = 0.0
        self._last_replan_t = -1e9
        self._goal_near_m = None            # (waypoint, nearest the drone has been to it while looking for a way)
        self._blocked_since = None
        self._blocked_turn_dir = 0  # +1 CW / -1 CCW hysteresis latch for blocked-goal yaw inspection
        self._unknown_since = None
        self._intrusion_since = None
        self._progress_hist = []  # [(t, dist_to_goal, path_dist, pos_n, pos_e)]
        self._yaw_align_t0 = None
        self._yaw_align_tgt = None
        self._yaw_align_best_err = None
        self._yaw_align_prog_t = None

        # Smooth trajectory state
        self._vel_filt = SmoothVelocityFilter()
        self._carrot_ne = None
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._cos_frd = np.cos(self._bin_angles)
        self._sin_frd = np.sin(self._bin_angles)

        # Wave-4 SOTA local planning (EGO B-spline), braking-aware CBF-QP, FASTER depth_seen & ORCA
        self._bspline_opt = EgoBsplineOptimizer() if self.cfg.use_ego_bspline else None
        self._spline_cache = None
        self._cbf = CbfQpSafetyFilter(
            hard_standoff=float(self.cfg.reactive_hard_m),
            gamma=float(self.cfg.cbf_gamma),
            brake_accel=float(self.cfg.brake_accel_ms2),
            obs_delay_s=float(self.cfg.obs_delay_s),
            gamma_rec=float(self.cfg.cbf_gamma_rec),
            wall_yield_m=float(self.cfg.orca_wall_yield_m),
        ) if self.cfg.use_cbf_guard else None
        self._orca = OrcaDynamicFilter(
            drone_radius=float(self.cfg.swept_radius_m),
            dyn_margin=float(self.cfg.orca_dyn_margin_m),
            time_horizon=float(self.cfg.orca_time_horizon_s),
            responsibility=float(self.cfg.orca_responsibility),
        ) if self.cfg.use_dynamic_orca else None
        self._byst_tracker = LidarBystanderTracker(
            min_speed_ms=float(self.cfg.tracker_min_speed_ms),
        ) if self.cfg.use_dynamic_orca else None
        self._grid_rolls = False
        self._flown_m = 0.0          # since the mission started; how far the position may have drifted
        self._last_pos_ne = None
        self._goal_shift = None      # (task number, moved waypoint)
        self._search = None          # AStarSearch carried on from tick to tick
        self._narrow_t = -1e9        # last time a narrower, shorter way was looked for
        self._no_shortcut_until = -1e9
        self._direct_ok_t = None     # since when the straight line has been clear
        self._search_t0 = None       # hovering since then because the search is not finished
        self._retry_s = 0.30         # between searches while there is no way
        self._no_way_why = ""
        self._plan_note = ""         # "way found" | "searching" | "no way", for the status
        self._stuck = None           # [since, position, last seen] of a deadlock
        self._squeeze_end_m = None   # _flown_m at which the full planning margin comes back
        self._depth_seen = None
        self._depth_cone_idx = np.arange(-7, 8, dtype=np.int32) % OBS_NB  # +-35 deg D430 FOV
        self._depth_cone_ang = np.radians(np.arange(-7, 8, dtype=np.float64) * float(OBS_INC_DEG))
        self._depth_dists = np.arange(1.35, 4.45, float(self.cfg.grid_res_m) * 1.25)
        self._last_depth_seen_t = -1e9
        self._dyn_obs_now = []
        self._dyn_bin_mask = None
        self._orca_pause_s = 0.0
        self._active_yaw = ActivePerceptionYaw()
        with _MP_WORKER_LOCK:
            _MP_OWNER_SEQ[0] += 1
            self._plan_owner = _MP_OWNER_SEQ[0]
        self._plan_seq = 0
        self._plan_epoch = 0
        self.last_yaw_scale = 1.0
        self.last_yaw_mode = "normal"
        self.last_yaw_bias_deg = 0.0
        self.last_tex_fresh = False
        self._last_ap = {"pos_blind": False, "src_l": None, "yaw_scale": 1.0,
                         "speed_scale": 1.0, "vio_marginal": False,
                         "tex_fresh": False, "yaw_bias_rad": 0.0, "ir_tex": None}

    def set_map(self, tf):
        """tf = (n, e, yaw) of the map's origin and x axis in EKF NED, or None. The last one known stays in use."""
        if tf is not None and _finite(*tf):
            self._map_tf = tuple(float(v) for v in tf)

    def needs_map(self):
        """Name of the map the waypoints are in, or None."""
        return self.mission.get("map") if self.mission["frame"] == "map" else None

    def _follow_map(self, tf, home, events):
        """Take a new map place. Returns a reason to stop when it moves the waypoint too far."""
        old = self._map_tf
        if self.needs_map() is None or tf is None or not _finite(*tf) or old == tuple(tf):
            return None
        task = next((k for k in self.tasks[self.task_idx:] if k["type"] == "goto"), None)
        a = self._task_goal_ned(task, home) if task is not None and old is not None else None
        self.set_map(tf)
        if a is None:
            return None
        b = self._task_goal_ned(task, home)
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d > MAP_STEP_MAX_M:
            return "the lidar map moved the waypoint by %.1f m" % d
        if d > 0.3:
            events.append("the lidar map moved the waypoint by %.1f m" % d)
        return None

    def _task_yaw(self, deg, home):
        """Mission heading (deg) -> EKF heading (rad)."""
        f = self.mission["frame"]
        off = float(home["yaw"]) if f == "home_heading" else self._map_tf[2] if f == "map" else 0.0
        return wrap_pi(math.radians(float(deg)) + off)

    def _task_goal_ned(self, task, home):
        """Resolve task (n, e) into local EKF NED metres."""
        if self.mission["frame"] == "map":
            tn, te, dyaw = self._map_tf
            c, s = math.cos(dyaw), math.sin(dyaw)
            f, r = float(task["n"]), float(task["e"])
            return tn + c * f - s * r, te + s * f + c * r
        if self.mission["frame"] == "home_heading":
            c, s = math.cos(float(home["yaw"])), math.sin(float(home["yaw"]))
            f, r = float(task["n"]), float(task["e"])
            return float(home["n"]) + c * f - s * r, float(home["e"]) + s * f + c * r
        if self.mission["frame"] == "home_ned":
            return float(home["n"]) + float(task["n"]), float(home["e"]) + float(task["e"])
        return float(task["n"]), float(task["e"])

    def route_need(self, home, pos_ne):
        """(metres still to fly along the waypoints, metres from their end back home, s of hovering). 0 m back if it lands there."""
        x, y, way, hover_s, back = float(pos_ne[0]), float(pos_ne[1]), 0.0, 0.0, True
        for task in self.tasks[self.task_idx:]:
            k = task["type"]
            if k == "goto":
                n, e = self._task_goal_ned(task, home)
                way, x, y = way + math.hypot(n - x, e - y), n, e
            elif k == "yaw_scan":
                hover_s += abs(float(task["sweep_deg"])) / 14.0         # deg/s, as the drone turns
            elif k in ("rth", "land"):
                back = k == "rth"
                break
            else:
                hover_s += float(task.get("duration_s") or 0.0)
                if task.get("marker"):
                    hover_s += MARKER_TURN_RAD / MARKER_TURN_RADS
        # Home along the waypoints flown out: straight back may be a wall
        out = way if self.task_idx == 0 else 0.0
        return way, (max(math.hypot(float(home["n"]) - x, float(home["e"]) - y), out) if back else 0.0), hover_s

    def _waypoints_ned_preview(self, home):
        pts = []
        if not isinstance(home, dict) or (self.needs_map() is not None and self._map_tf is None):
            return pts
        for t in self.tasks:
            if t["type"] == "goto":
                gn, ge = self._task_goal_ned(t, home)
                if _finite(gn, ge):
                    pts.append([round(float(gn), 3), round(float(ge), 3)])
        return pts

    def _marker_wanted(self):
        if self.done or self.task_idx >= len(self.tasks) or self.tasks[self.task_idx]["type"] != "deliver_hover":
            return None
        return self.tasks[self.task_idx].get("marker")

    def _marker_step(self, t, pos_ne, vel_ne, yaw, fix, why, blind, events):
        """(where to hover, yaw to hold or None, yaw rate, ready to deliver, reason to give up)"""
        m = self._mk
        if m is None:
            m = self._mk = {"wp": pos_ne.copy(), "tgt": None, "yaw": yaw, "t0": t, "seen": -1e9, "fix_t": None,
                            "turned": 0.0, "prev_yaw": yaw, "frames": 0, "off": None, "why": None}
        if why not in (None, "ok", "not_locked", "stale"):
            m["why"] = why
        if fix is not None and fix["t"] != m["fix_t"]:
            m["fix_t"] = fix["t"]
            # The picture is up to 0.45 s old: where the drone was then
            p = pos_ne - vel_ne * max(0.0, min(0.5, t - fix["t"])) + np.array([fix["n"], fix["e"]])
            if float(np.linalg.norm(p - m["wp"])) > MARKER_MAX_OFF_M:
                events.append("marker %.1f m from the waypoint ignored" % float(np.linalg.norm(p - m["wp"])))
            else:
                if m["tgt"] is None or t - m["seen"] > MARKER_LOST_S:
                    events.append("marker seen %.2f m from the waypoint" % float(np.linalg.norm(p - m["wp"])))
                    m["tgt"], m["yaw"] = p, yaw
                elif float(np.linalg.norm(p - m["tgt"])) > 0.4:         # the position estimate moved
                    m["tgt"] = p
                else:
                    m["tgt"] = m["tgt"] + 0.35 * (p - m["tgt"])
                m["seen"], m["frames"] = t, int(fix.get("frames") or 0)
                m["off"] = round(float(np.linalg.norm(m["tgt"] - m["wp"])), 2)
        if m["tgt"] is not None and t - m["seen"] <= MARKER_LOST_S:
            m["t0"], m["turned"], m["prev_yaw"] = t, 0.0, yaw
            return m["tgt"], m["yaw"], 0.0, t - m["seen"] <= MARKER_FRESH_S and m["frames"] >= MARKER_FRAMES, None
        aim = m["wp"] if m["tgt"] is None else m["tgt"]
        if blind or t - m["t0"] < MARKER_LOOK_S:
            m["prev_yaw"] = yaw
            return aim, m["yaw"], 0.0, False, None
        m["turned"] += wrap_pi(yaw - m["prev_yaw"])
        m["prev_yaw"] = m["yaw"] = yaw
        if m["turned"] >= MARKER_TURN_RAD:
            return aim, yaw, 0.0, False, "marker %s %s: nothing delivered" % (
                self._marker_wanted(), "seen but refused (%s)" % m["why"] if m["why"] else "not seen")
        return aim, None, MARKER_TURN_RADS, False, None

    def _abort_action(self, task, reason, events, obs):
        pol = task.get("abort_policy", "rth")
        self.reason = reason
        events.append("abort (%s): %s" % (pol, reason))
        if pol == "rth":
            self.phase = "abort_rth"
            return self._pack_action(
                mode="hold", phase=self.phase, reason=reason,
                request_rth=True, events=events, obs=obs)
        if pol == "land":
            self.phase = "abort_land"
            return self._pack_action(
                mode="land", phase=self.phase, reason=reason,
                request_land=True, events=events, obs=obs)
        self.phase = "hold"
        return self._pack_action(
            mode="hold", phase="hold", reason=reason,
            request_hold=True, events=events, obs=obs)

    def _pack_action(
        self,
        mode="vel_ned",
        vn=0.0,
        ve=0.0,
        vd=0.0,
        yaw_rate=0.0,
        pn=None,
        pe=None,
        pd=None,
        yaw=None,
        phase=None,
        reason="",
        request_land=False,
        request_hold=False,
        request_rth=False,
        done=False,
        events=None,
        obs=None,
        wp_dist_m=None,
        extra_meta=None,
    ):
        total = max(1, len(self.tasks))
        pct = int(round(100.0 * min(self.task_idx, total) / float(total)))
        cur_type = self.tasks[self.task_idx]["type"] if self.task_idx < len(self.tasks) else "done"
        home = obs["home"] if obs is not None else {"n": 0.0, "e": 0.0}
        meta = {
            "mission_id": self.mission["id"],
            "mission_name": self.mission["name"],
            "task_idx": min(self.task_idx, len(self.tasks)),
            "task_count": len(self.tasks),
            "task_type": cur_type,
            "wp_dist_m": round(float(wp_dist_m), 3) if (wp_dist_m is not None and _finite(wp_dist_m)) else None,
            "detour_active": bool(self._detour_active),
            "plan": self._plan_note,
            "dynamic_obs_n": len(self._dyn_obs_now),
            "yaw_mode": str(self.last_yaw_mode),
            "yaw_scale": round(float(self.last_yaw_scale), 3),
            "yaw_bias_deg": round(float(self.last_yaw_bias_deg), 2),
            "tex_fresh": bool(self.last_tex_fresh),
            "progress_pct": pct,
            "marker": self._marker_wanted(),
            "marker_off_m": self._mk.get("off") if self._mk else None,
            "waypoints_ned": self._waypoints_ned_preview(home),
        }
        if extra_meta:
            meta.update(extra_meta)
        return make_action(
            mode=mode,
            vn=vn, ve=ve, vd=vd, yaw_rate=yaw_rate,
            pn=pn, pe=pe, pd=pd, yaw=yaw,
            phase=phase or self.phase,
            reason=reason or self.reason,
            fallback=False,
            request_land=request_land,
            request_hold=request_hold,
            request_rth=request_rth,
            done=done,
            events=events or [],
            meta=meta,
        )

    def _advance_task(self, t, events):
        self.task_idx += 1
        self._plan_epoch += 1
        if self.cfg.async_plan and _MP_WORKER is not None:
            _MP_WORKER.cancel_owner(self._plan_owner)
        self._task_start_t = None
        self._hold_target = None
        self._detour_path = []
        self._detour_active = False
        self._search = self._search_t0 = None
        self._plan_note = ""
        self._spline_cache = None
        self._orca_pause_s = 0.0
        self._blocked_since = None
        self._goal_near_m = None
        self._blocked_turn_dir = 0
        self._unknown_since = None
        self._intrusion_since = None
        self._progress_hist = []
        self._stuck = None
        self._yaw_align_t0 = None
        self._yaw_align_tgt = None
        self._yaw_align_best_err = None
        self._yaw_align_prog_t = None
        self._scan_headings = []
        self._scan_idx = 0
        self._scan_dwell_since = None
        self._scan_start_yaw = None
        self._scan_accum_rad = 0.0
        self._scan_prev_yaw = None
        self._deliver_hook_fired = False
        self._deliver_settle_since = None
        self._deliver_hold_since = None
        self._mk = None
        if self.task_idx >= len(self.tasks):
            self.done = True
            self.phase = "complete"
            events.append("all %d mission tasks completed" % len(self.tasks))
        else:
            events.append("advancing to task %d/%d (%s)" % (
                self.task_idx + 1, len(self.tasks), self.tasks[self.task_idx]["type"]))

    def _polar_corridor_clear(self, yaw, bins, dir_ne, dist_to_goal):
        """Return True if live polar bins show clear straight corridor toward dir_ne."""
        if bins is None or len(bins) != OBS_NB:
            return False
        b = np.asarray(bins, dtype=np.float64)
        cy = math.cos(float(yaw))
        sy = math.sin(float(yaw))
        ux = cy * self._cos_frd - sy * self._sin_frd
        uy = sy * self._cos_frd + cy * self._sin_frd
        along = ux * float(dir_ne[0]) + uy * float(dir_ne[1])
        half_corridor = self.cfg.swept_radius_m + self.cfg.clearance_margin_m
        clear_m = np.where(b >= OBS_UNKNOWN - 0.5, 0.0, b * 0.01)
        check_dist = min(float(dist_to_goal) + 0.3, 4.5)
        for k in np.flatnonzero(along > 0.25):
            r = float(clear_m[k])
            a_k = float(along[k])
            if r <= 0.0:
                if a_k > 0.92:
                    return False
                continue
            if r < check_dist:
                perp = r * math.sqrt(max(0.0, 1.0 - a_k * a_k))
                if perp < half_corridor:
                    return False
        return True

    def _apply_reactive_guard(self, pos_ne, yaw, bins, v_xy, speed_cap):
        """Live polar braking + gentle tangential repulsion around close obstacles."""
        if bins is None or len(bins) != OBS_NB:
            return np.zeros(2), False, True
        b = np.asarray(bins, dtype=np.float64)
        angles = yaw + self._bin_angles
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        clear_m = np.where(b >= OBS_UNKNOWN - 0.5, np.inf, b * 0.01)

        v_out = np.asarray(v_xy, dtype=np.float64).copy()
        emerg = False
        unk_block = False

        # 1. Gentle repulsive push if any known obstacle encroaches inside reactive_soft_m
        #    (while stationary in yaw_align, only repel inside reactive_hard_m, and never push into UNKNOWN).
        req_moving = float(np.linalg.norm(v_out)) > 1e-4
        nearest_k = int(np.argmin(clear_m))
        nearest_m = float(clear_m[nearest_k])
        repel_thr = self.cfg.reactive_soft_m if req_moving else self.cfg.reactive_hard_m
        if nearest_m < repel_thr:
            # Push away only if opposite side is KNOWN and has room
            away = -dirs[nearest_k]
            opp_k = (nearest_k + OBS_NB // 2) % OBS_NB
            if b[opp_k] < OBS_UNKNOWN - 0.5 and clear_m[opp_k] > self.cfg.reactive_hard_m + 0.15:
                pen = (self.cfg.reactive_soft_m - nearest_m) / max(0.05, self.cfg.reactive_soft_m - self.cfg.reactive_hard_m)
                mag = min(self.cfg.max_repulse_ms, self.cfg.repulse_gain * max(0.0, pen))
                v_out += away * mag
            if nearest_m < self.cfg.reactive_hard_m:
                emerg = True

        # 2. Unknown sector directly ahead -> pause & let yaw inspect (only when commanded to move)
        sp = float(np.linalg.norm(v_out))
        if sp > 1e-4:
            v_hat = v_out / sp
            along = dirs.dot(v_hat)
            if np.any((b >= OBS_UNKNOWN - 0.5) & (along > 0.92)):
                v_out[:] = 0.0
                if req_moving:
                    unk_block = True
                return v_out, True, unk_block

            # 3. Kinematic braking limit against any obstacle in front hemisphere
            idx_near = np.flatnonzero((along > 0.05) & (clear_m < self.cfg.reactive_soft_m + 0.50))
            if len(idx_near) > 0:
                a_b = max(0.2, float(self.cfg.brake_accel_ms2))
                tau = max(0.0, float(self.cfg.obs_delay_s))
                a_tau = a_b * tau
                v_max = min(sp, speed_cap)
                for k in idx_near:
                    room = (clear_m[k] - self.cfg.reactive_hard_m) / float(along[k])
                    if room <= 0.0:
                        v_max = 0.0
                        emerg = True
                        break
                    vb = math.sqrt(a_tau * a_tau + 2.0 * a_b * room) - a_tau
                    if vb < v_max:
                        v_max = max(0.0, vb)
                        if vb < 0.25:
                            emerg = True
                if v_max < sp:
                    v_out = v_hat * v_max

        sp2 = float(np.linalg.norm(v_out))
        if sp2 > speed_cap and sp2 > 1e-6:
            v_out *= (speed_cap / sp2)
        return v_out, emerg, unk_block

    def _spot_clear_for_land(self, pos_ne, bins, bins_fresh):
        """Verify 360-deg 2D lidar + depth-protected occupancy grid clearance before AUTO_LAND."""
        if not bins_fresh or bins is None or len(bins) != OBS_NB:
            return False
        b = np.asarray(bins, dtype=np.float64)
        if not np.all(np.isfinite(b)) or np.any(b >= OBS_UNKNOWN - 0.5):
            return False
        if float(np.min(b)) * 0.01 < float(self.cfg.reactive_hard_m):
            return False
        if self.grid is not None:
            self.grid.rebuild_inflation()
            ci, cj = self.grid.world_to_cell(pos_ne[0], pos_ne[1])
            if self.grid.in_bounds(ci, cj) and bool(self.grid.blocked[ci, cj]):
                return False
        return True

    def _guard_stationary_task(self, t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.35):
        """Apply live reactive obstacle guard and intrusion abort to hover/yaw_scan/deliver_hover."""
        vxy_safe, emerg, _ = self._apply_reactive_guard(pos_ne, yaw, bins, vxy_des, speed_cap)
        nearest_m = float("inf")
        if bins is not None and len(bins) == OBS_NB:
            b = np.asarray(bins, dtype=np.float64)
            known = np.isfinite(b) & (b < OBS_UNKNOWN - 0.5)
            if np.any(known):
                nearest_m = float(np.min(b[known])) * 0.01
        if emerg or nearest_m < float(self.cfg.reactive_hard_m):
            if self._intrusion_since is None or t < self._intrusion_since:
                self._intrusion_since = t
            dur = t - self._intrusion_since
            if (nearest_m < 0.65 and dur >= 0.5) or dur >= float(self.cfg.blocked_timeout_s):
                return None, self._abort_action(
                    task, "obstacle intrusion (%.2f m) during %s" % (nearest_m, task["type"]),
                    events, obs)
        else:
            self._intrusion_since = None
        return vxy_safe, None

    def _alt_vel(self, h_now, agl_target, z_speed):
        """Return NED vd (positive DOWN, negative UP) to track target AGL smoothly."""
        err_up = float(agl_target) - float(h_now)  # positive means climb -> negative vd
        vd = -self.cfg.alt_kp * err_up
        return max(-float(z_speed), min(float(z_speed), vd))

    def _yaw_rate_cmd(self, yaw_now, yaw_target, yaw_rate_max_rads):
        err = wrap_pi(float(yaw_target) - float(yaw_now))
        yr = self.cfg.yaw_kp * err
        return max(-yaw_rate_max_rads, min(yaw_rate_max_rads, yr)), err

    def _yaw_rate_cmd_hysteresis(self, yaw_now, yaw_target, yaw_rate_max_rads,
                                 ir_tex=None, now_t=None):
        """Hysteretic S1 yaw-rate command with L1 richness-guided large-turn direction."""
        if not _finite(yaw_now, yaw_target, yaw_rate_max_rads) or float(yaw_rate_max_rads) <= 0.0:
            return 0.0, 0.0
        err = wrap_pi(float(yaw_target) - float(yaw_now))
        mr = float(yaw_rate_max_rads)
        if abs(err) >= 2.35 or (abs(err) >= 2.00 and self._blocked_turn_dir == 0 and ir_tex is not None):
            if self._blocked_turn_dir == 0:
                self._blocked_turn_dir = self._active_yaw.choose_turn_dir(
                    yaw_now, err, ir_tex=ir_tex, now_t=now_t)
            return float(self._blocked_turn_dir * mr), err
        if abs(err) < 2.00:
            self._blocked_turn_dir = 0
        if self._blocked_turn_dir != 0:
            return float(self._blocked_turn_dir * mr), err
        yr = self.cfg.yaw_kp * err
        return max(-mr, min(mr, yr)), err

    def _rebase_timers(self, t):
        """Rebase future-stamped mission timers after a backward clock jump (e.g. NTP/FC reboot)."""
        if self._prev_t is not None and t < self._prev_t - 0.5:
            self._progress_hist = []
            self._yaw_align_t0 = None
            self._yaw_align_tgt = None
            self._yaw_align_best_err = None
            self._yaw_align_prog_t = None
            self._plan_epoch += 1
            if self.cfg.async_plan and _MP_WORKER is not None:
                _MP_WORKER.cancel_owner(self._plan_owner)
            if self._last_replan_t > t + 0.05:
                self._last_replan_t = -1e9
            if self._last_depth_seen_t > t + 0.05:
                self._last_depth_seen_t = -1e9
            self._orca_pause_s = 0.0
            if self._byst_tracker is not None:
                self._byst_tracker.reset()
        if self._prev_t is not None and t - self._prev_t > 1.0:
            # not called for a while (mission held or paused): waiting starts anew, and the hold is not the task's time
            # (a 65 s drop-out in a leg of 70 s ended the mission the moment it resumed, 2026-12-24)
            if self._task_start_t is not None:
                self._task_start_t += t - self._prev_t
            self._blocked_since = self._unknown_since = self._intrusion_since = self._stuck = None
            self._search = self._search_t0 = None
            self._scan_dwell_since = self._deliver_settle_since = None
            self._vel_filt.reset()              # it stood still
            self._progress_hist = []
        for attr in ("_task_start_t", "_blocked_since", "_search_t0", "_unknown_since", "_intrusion_since",
                     "_scan_dwell_since", "_deliver_settle_since", "_deliver_hold_since",
                     "_yaw_align_t0", "_yaw_align_prog_t"):
            tv = getattr(self, attr, None)
            if tv is not None and tv > t + 0.05:
                setattr(self, attr, t)
        if self._last_replan_t > t + 0.05:
            self._last_replan_t = -1e9
        if self._last_depth_seen_t > t + 0.05:
            self._last_depth_seen_t = -1e9
        self._prev_t = t

    def forget_obstacles(self, _step_ne=None):
        """After a step of the position estimate the marks lie beside the walls: start with an empty map, as after take-off."""
        if self.grid is not None:
            self.grid.occ[:] = 0.0
            self.grid.seen[:] = False
            self.grid._near_clear_hits[:] = 0
            self.grid.set_margin(self.cfg.clearance_margin_m)
        self._depth_seen = None
        self._search = self._squeeze_end_m = self._spline_cache = None
        self._detour_path, self._detour_active = [], False

    def _update_depth_seen(self, t, pos_ne, yaw, bins):
        """Mark cells swept by forward +-35 deg D430 depth cone (outside 1.35 m low-table blind zone)."""
        if self.grid is None or bins is None or len(bins) != OBS_NB:
            return
        if self._depth_seen is not None and abs(float(t) - self._last_depth_seen_t) < 0.14:
            return
        self._last_depth_seen_t = float(t)
        n = self.grid.n_cells
        if self._depth_seen is None or self._depth_seen.shape != (n, n):
            self._depth_seen = np.zeros((n, n), dtype=np.bool_)
            self._depth_dists = np.arange(1.65, 4.45, self.grid.res * 1.25)

        b = np.asarray(bins, dtype=np.float64)[self._depth_cone_idx]
        valid = np.isfinite(b) & (b > 15.0) & (b < OBS_UNKNOWN - 0.5)
        if not np.any(valid):
            return
        r_m = np.minimum(b[valid] * 0.01, 4.5) - self.grid.res
        ang = float(yaw) + self._depth_cone_ang[valid]
        ca = np.cos(ang)
        sa = np.sin(ang)
        inv_res = 1.0 / self.grid.res
        pn_c = (float(pos_ne[0]) - (float(self.grid.origin[0]) - self.grid.half)) * inv_res
        pe_c = (float(pos_ne[1]) - (float(self.grid.origin[1]) - self.grid.half)) * inv_res

        ci0, cj0 = self.grid.world_to_cell(pos_ne[0], pos_ne[1])
        r0 = int(round(0.75 * inv_res))
        self._depth_seen[max(0, ci0 - r0):min(n, ci0 + r0 + 1), max(0, cj0 - r0):min(n, cj0 + r0 + 1)] = True

        dists = self._depth_dists
        mask = dists[None, :] <= r_m[:, None]
        if not np.any(mask):
            return
        rr, cc = np.nonzero(mask)
        dd = dists[cc] * inv_res
        ci = np.rint(pn_c + ca[rr] * dd).astype(np.int32)
        cj = np.rint(pe_c + sa[rr] * dd).astype(np.int32)
        inb = (ci >= 0) & (ci < n) & (cj >= 0) & (cj < n)
        if np.any(inb):
            self._depth_seen[ci[inb], cj[inb]] = True

    def _corridor_depth_seen(self, pos_ne, dir_ne, look_m=1.80):
        """Return True if corridor ahead [0.6..look_m] along dir_ne was already swept by 3D depth."""
        if self._depth_seen is None or self.grid is None:
            return False
        n = self.grid.n_cells
        inv_res = 1.0 / self.grid.res
        o0 = float(self.grid.origin[0]) - self.grid.half
        o1 = float(self.grid.origin[1]) - self.grid.half
        perp_n, perp_e = -float(dir_ne[1]), float(dir_ne[0])
        for d in (0.60, 1.00, 1.40, min(1.85, look_m)):
            for lat in (-0.30, 0.0, 0.30):
                wn = float(pos_ne[0]) + float(dir_ne[0]) * d + perp_n * lat
                we = float(pos_ne[1]) + float(dir_ne[1]) * d + perp_e * lat
                ci = int(math.floor((wn - o0) * inv_res + 0.5))
                cj = int(math.floor((we - o1) * inv_res + 0.5))
                if not (0 <= ci < n and 0 <= cj < n) or not bool(self._depth_seen[ci, cj]):
                    return False
        return True

    def step_exec(self, obs):
        """Main 20 Hz controller step matching OffboardExecutive contract."""
        try:
            t = float(obs["t"])
        except (TypeError, ValueError, KeyError):
            t = float("nan")
        try:
            dt = float(obs.get("dt", 0.05))
        except (TypeError, ValueError):
            dt = 0.05
        if not _finite(dt) or dt <= 0.0:
            dt = 0.05
        events = []

        if obs.get("pilot_override"):
            self.cancelled = True
            self.phase = "cancel"
            self.reason = "pilot_override"
            return self._pack_action(mode="cancel", phase="cancel", reason="pilot_override",
                                     events=["mission cancelled by pilot override"], obs=obs)

        if self.cancelled:
            return self._pack_action(mode="cancel", phase="cancel", reason=self.reason, obs=obs)

        if self.done or self.task_idx >= len(self.tasks):
            self.done = True
            self.phase = "complete"
            return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                     done=True, obs=obs)

        if not _finite(t):
            self.phase = "hold"
            self.reason = "invalid timestamp"
            return self._pack_action(mode="hold", phase="hold", reason=self.reason,
                                     request_hold=True, events=["invalid timestamp -> hold"], obs=obs)

        self._rebase_timers(t)

        if not obs.get("fresh", True):
            self.phase = "hold"
            self.reason = "stale telemetry"
            return self._pack_action(mode="hold", phase="hold", reason="stale telemetry",
                                     request_hold=True, events=["stale telemetry -> hold"], obs=obs)

        pos = obs["pos_ned"]
        vel = obs.get("vel_ned", (0.0, 0.0, 0.0))
        yaw = float(obs["yaw"])
        h = float(obs["h"])
        home = obs["home"]
        bins = obs["bins"]

        if not (_finite(pos[0], pos[1], pos[2], yaw, h)
                and isinstance(home, dict) and home.get("valid")
                and _finite(home.get("n"), home.get("e"))):
            self.phase = "hold"
            self.reason = "invalid pose or home"
            return self._pack_action(mode="hold", phase="hold", reason=self.reason,
                                     request_hold=True, obs=obs)

        pos_ne = np.array([float(pos[0]), float(pos[1])], dtype=np.float64)

        if self.needs_map() is not None:
            why = self._follow_map(obs.get("map_tf"), home, events)
            if self._map_tf is None:
                why = "no place in the lidar map"
            if why is not None:
                return self._abort_action(self.tasks[self.task_idx], why, events, obs)

        # Initialize local occupancy grid centered on home, sized to cover all mission waypoints + margin
        if self.grid is None:
            max_ext = float(self.cfg.grid_half_m)
            for tk in self.tasks:
                if tk["type"] == "goto":
                    gn, ge = self._task_goal_ned(tk, home)
                    max_ext = max(max_ext, abs(gn - home["n"]) + 3.0, abs(ge - home["e"]) + 3.0)
            grid_cfg = PlannerConfig.from_dict(self.cfg.to_dict())
            self._grid_rolls = max_ext > 20.0
            grid_cfg.grid_half_m = float(self.cfg.roll_half_m) if self._grid_rolls else max_ext
            self.grid = LocalOccupancyGrid(grid_cfg, origin_ne=(home["n"], home["e"]))
            self._vel_filt.reset(vel)
            self._carrot_ne = pos_ne.copy()
        if self._last_pos_ne is not None:
            self._flown_m += min(0.5, float(np.linalg.norm(pos_ne - self._last_pos_ne)))
        self._last_pos_ne = pos_ne.copy()
        if self._grid_rolls:
            ds = self.grid.recenter(pos_ne, self._depth_seen)
            if ds is not None and self._depth_seen is not None:
                self._depth_seen = ds
        # Run 10 Hz lidar moving-bystander tracker BEFORE static occupancy grid update so confirmed
        # moving humans are avoided via ORCA and never leave permanent ghost walls in self.grid!
        self._dyn_obs_now = []
        self._dyn_bin_mask = None
        bins_for_grid = bins
        if self.cfg.use_dynamic_orca and bins is not None and len(bins) == OBS_NB:
            ext_dyn = obs.get("dynamic_obs")
            if ext_dyn is not None:
                self._dyn_obs_now = list(ext_dyn)
                if self._dyn_obs_now:
                    mask = np.zeros(OBS_NB, dtype=np.bool_)
                    ang = yaw + self._bin_angles
                    b_f = np.asarray(bins, dtype=np.float64)
                    b_valid = np.isfinite(b_f) & (b_f >= 0.0) & (b_f < OBS_UNKNOWN - 0.5)
                    b_m = np.where(b_valid, b_f * 0.01, -999.0)
                    for ob in self._dyn_obs_now:
                        if not isinstance(ob, dict):
                            continue
                        ob_pn = ob.get("pn")
                        ob_pe = ob.get("pe")
                        ob_r = ob.get("r", 0.30)
                        if not _finite(ob_pn, ob_pe, ob_r):
                            continue
                        dn = float(ob_pn) - pos_ne[0]
                        de = float(ob_pe) - pos_ne[1]
                        d_c = math.hypot(dn, de)
                        br = max(0.05, float(ob_r))
                        if d_c > 0.1:
                            b_ang = math.atan2(de, dn)
                            half_a = math.asin(min(1.0, (br + 0.15) / max(d_c, br + 0.16))) + math.radians(6.0)
                            da = np.abs((ang - b_ang + math.pi) % (2.0 * math.pi) - math.pi)
                            mask |= b_valid & (da <= half_a) & (np.abs(b_m - (d_c - br)) <= 0.65)
                    self._dyn_bin_mask = mask
            elif self._byst_tracker is not None and obs.get("bins_fresh", True):
                self._dyn_obs_now, self._dyn_bin_mask = self._byst_tracker.update(t, pos_ne, yaw, bins)

            if self._dyn_bin_mask is not None and np.any(self._dyn_bin_mask):
                b_f2 = np.asarray(bins, dtype=np.float64)
                b_static = np.where(
                    np.isfinite(b_f2) & (b_f2 >= 0.0) & (b_f2 < OBS_UNKNOWN - 0.5),
                    b_f2, float(OBS_UNKNOWN),
                )
                b_static[self._dyn_bin_mask] = 600.0
                bins_for_grid = b_static
                # Clear pre-confirmation 1-2 scan ghost cells along confirmed moving human's trail
                if self._dyn_obs_now:
                    n_c = self.grid.n_cells
                    rad_c = max(2, int(math.ceil(0.55 / self.grid.res)))
                    occ_thr_f = np.float32(self.grid.cfg.occ_thresh)
                    near_hits_2d = self.grid._near_clear_hits.reshape(n_c, n_c)
                    carved_dyn = False
                    carve_pts = []
                    if self._byst_tracker is not None:
                        carve_pts.extend(self._byst_tracker.trail_points(self._dyn_obs_now))
                    if not carve_pts:
                        for ob in self._dyn_obs_now:
                            if not isinstance(ob, dict):
                                continue
                            if not _finite(ob.get("pn"), ob.get("pe"), ob.get("vn", 0.0), ob.get("ve", 0.0)):
                                continue
                            ob_pn = float(ob["pn"])
                            ob_pe = float(ob["pe"])
                            ob_vn = float(ob.get("vn", 0.0))
                            ob_ve = float(ob.get("ve", 0.0))
                            for back_s in (0.0, 0.25, 0.50):
                                carve_pts.append((ob_pn - back_s * ob_vn, ob_pe - back_s * ob_ve, 0.30))
                    for cp_n, cp_e, _cp_r in carve_pts:
                        ci_d, cj_d = self.grid.world_to_cell(cp_n, cp_e)
                        i0, i1 = max(0, ci_d - rad_c), min(n_c, ci_d + rad_c + 1)
                        j0, j1 = max(0, cj_d - rad_c), min(n_c, cj_d + rad_c + 1)
                        if i0 < i1 and j0 < j1:
                            sub_o = self.grid.occ[i0:i1, j0:j1]
                            if np.any(sub_o >= occ_thr_f):
                                sub_o.fill(np.float32(0.0))
                                near_hits_2d[i0:i1, j0:j1].fill(np.uint8(0))
                                carved_dyn = True
                    if carved_dyn:
                        self.grid._dirty = True
                        self.grid._dirty_carve = True

        if obs.get("bins_fresh", True):
            self.grid.update_from_bins(pos_ne, yaw, bins_for_grid)

        # Evaluate L1-L4 ActivePerceptionYaw policy (backward-compatible when vio_source/ir_tex absent).
        if obs.get("vio_required", True):
            pos_src = obs.get("vio_source")
            if pos_src is None:
                pos_src = obs.get("pos_source")
        else:
            pos_src = None
        vio_q = obs.get("vio_q")
        if vio_q is None:
            vio_q = obs.get("vio_quality")
        n_feat = obs.get("vio_n_feat")
        if n_feat is None:
            n_feat = obs.get("n_feat")
        ir_tex = obs.get("ir_tex")
        ap = self._active_yaw.evaluate(
            pos_source=pos_src,
            vio_quality=vio_q,
            n_feat=n_feat,
            ir_tex=ir_tex,
            now_t=t,
            yaw=yaw,
            yaw_rate_hint=float(self._blocked_turn_dir),
            perception_aware=True,
            freeze_on_loss=True,
        )
        self._last_ap = ap
        self.last_yaw_scale = float(ap["yaw_scale"])
        self.last_tex_fresh = bool(ap["tex_fresh"])
        self.last_yaw_bias_deg = 0.0
        if ap["pos_blind"]:
            self.last_yaw_mode = "frozen_blind"
        elif self.last_yaw_scale < 0.99:
            self.last_yaw_mode = "scaled"
        else:
            self.last_yaw_mode = "normal"

        task = self.tasks[self.task_idx]
        if self._task_start_t is None:
            self._task_start_t = t
            self._hold_target = (pos_ne[0], pos_ne[1], h, yaw)
            self._carrot_ne = pos_ne.copy()
            events.append("started task %d/%d: %s" % (self.task_idx + 1, len(self.tasks), task["type"]))

        elapsed = t - self._task_start_t
        if elapsed > float(task["timeout_s"]):
            return self._abort_action(
                task, "task %d (%s) timed out after %.1f s" % (self.task_idx + 1, task["type"], elapsed),
                events, obs)

        ttype = task["type"]

        # ---------------- RTH TASK ----------------
        if ttype == "rth":
            self.phase = "rth_handoff"
            self.reason = "mission rth task"
            events.append("mission handing off to RTH (height=%.2f m, breadcrumbs=%s)" % (
                task["height_m"], task["use_breadcrumbs"]))
            return self._pack_action(
                mode="hold", phase=self.phase, reason=self.reason,
                request_rth=True, events=events, obs=obs,
                extra_meta={
                    "rth_height_m": float(task["height_m"]),
                    "rth_use_breadcrumbs": bool(task["use_breadcrumbs"]),
                })

        # ---------------- LAND TASK ----------------
        if ttype == "land":
            if not self._spot_clear_for_land(pos_ne, bins, obs.get("bins_fresh", True)):
                # Never abort_policy="land" onto an obstructed/unknown landing spot!
                safe_task = dict(task)
                if safe_task.get("abort_policy") == "land":
                    safe_task["abort_policy"] = "hold"
                return self._abort_action(safe_task, "landing spot obstructed or unknown", events, obs)
            self.phase = "land_settle"
            # Avoid lingering/hovering below ~0.55 m where optical flow degrades:
            # once horizontal speed is already settled (<= 0.15 m/s) or <= 0.25 s elapsed, commit AUTO_LAND.
            eff_settle = float(task["settle_s"])
            if h < 0.55:
                v_hor = math.hypot(float(vel[0]), float(vel[1])) if _finite(vel[0], vel[1]) else 1.0
                eff_settle = min(eff_settle, 0.05 if v_hor <= 0.15 else 0.25)
            if elapsed < eff_settle:
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, 0.0], 0.0, dt,
                                                task["accel_ms2"], task["jerk_ms3"])
                return self._pack_action(mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2],
                                         yaw_rate=yr, phase=self.phase, events=events, obs=obs)
            self.phase = "land"
            events.append("mission landing spot verified clear -> requesting Auto.Land")
            return self._pack_action(mode="land", phase="land", reason="mission_land",
                                     request_land=True, events=events, obs=obs)

        # ---------------- HOVER / DWELL TASK ----------------
        if ttype == "hover":
            self.phase = "hover"
            hn, he, h_agl, hyaw = self._hold_target
            tgt_agl = float(task["agl"]) if task.get("agl") is not None else h_agl
            tgt_yaw = self._task_yaw(task["yaw_deg"], home) if task.get("yaw_deg") is not None else hyaw
            yr_max = math.radians(float(task["yaw_rate_deg_s"])) * float(ap["yaw_scale"])
            vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
            if ap["pos_blind"]:
                yr_des = 0.0
                self._vel_filt.yaw_rate = 0.0
            else:
                yr_des, _ = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.35, 0.35)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.35)
            if abort_act is not None:
                return abort_act
            v_cmd, yr = self._vel_filt.step([vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
            if ap["pos_blind"]:
                yr = 0.0
            if elapsed >= float(task["duration_s"]):
                self._advance_task(t, events)
                if self.done:
                    return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                             done=True, events=events, obs=obs)
            return self._pack_action(
                mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                phase=self.phase, events=events, obs=obs)

        # ---------------- YAW_SCAN / INSPECT TASK ----------------
        if ttype == "yaw_scan":
            self.phase = "yaw_scan"
            hn, he, h_agl, hyaw = self._hold_target
            tgt_agl = float(task["agl"]) if task.get("agl") is not None else h_agl
            yr_max = math.radians(float(task["yaw_rate_deg_s"])) * float(ap["yaw_scale"])
            vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.30, 0.30)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.30)
            if abort_act is not None:
                return abort_act

            if ap["pos_blind"]:
                # L4: freeze yaw strictly on holdover / none / land during yaw_scan!
                yr_des = 0.0
                self._vel_filt.yaw_rate = 0.0
                if self._scan_dwell_since is not None:
                    self._scan_dwell_since += max(0.0, dt)
            else:
                dwell_list = task.get("dwell_at_deg")
                if dwell_list:
                    if not self._scan_headings:
                        self._scan_headings = [self._task_yaw(a, home) for a in dwell_list]
                        self._scan_idx = 0
                    tgt_yaw = self._scan_headings[self._scan_idx]
                    yr_des, yerr = self._yaw_rate_cmd_hysteresis(
                        yaw, tgt_yaw, yr_max, ir_tex=ir_tex, now_t=t)
                    if abs(yerr) <= math.radians(float(task["accept_yaw_deg"])):
                        if self._scan_dwell_since is None:
                            self._scan_dwell_since = t
                            events.append("inspect heading %.0f deg" % math.degrees(tgt_yaw))
                        elif (t - self._scan_dwell_since) >= float(task["dwell_s"]):
                            self._scan_dwell_since = None
                            self._scan_idx += 1
                            if self._scan_idx >= len(self._scan_headings):
                                self._advance_task(t, events)
                                if self.done:
                                    return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                                             done=True, events=events, obs=obs)
                else:
                    if self._scan_start_yaw is None:
                        self._scan_start_yaw = yaw
                        self._scan_prev_yaw = yaw
                        self._scan_accum_rad = 0.0
                    dy = wrap_pi(yaw - self._scan_prev_yaw)
                    self._scan_accum_rad += dy
                    self._scan_prev_yaw = yaw
                    sweep_rad = math.radians(float(task["sweep_deg"]))
                    sgn = 1.0 if sweep_rad >= 0.0 else -1.0
                    prog = sgn * self._scan_accum_rad
                    rem = abs(sweep_rad) - prog
                    if rem <= math.radians(float(task["accept_yaw_deg"])):
                        yr_des = 0.0
                        self._advance_task(t, events)
                        if self.done:
                            return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                                     done=True, events=events, obs=obs)
                    else:
                        if ap["tex_fresh"]:
                            ap_dir = self._active_yaw.evaluate(
                                pos_source=pos_src, vio_quality=vio_q, n_feat=n_feat,
                                ir_tex=ir_tex, now_t=t, yaw=None, yaw_rate_hint=sgn,
                                perception_aware=True, freeze_on_loss=True,
                            )
                            yr_max = math.radians(float(task["yaw_rate_deg_s"])) * float(ap_dir["yaw_scale"])
                            self.last_yaw_scale = float(ap_dir["yaw_scale"])
                        yr_des = sgn * min(yr_max, max(0.08 * float(ap["yaw_scale"]), rem * self.cfg.yaw_kp))

            v_cmd, yr = self._vel_filt.step([vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
            if ap["pos_blind"]:
                yr = 0.0
            return self._pack_action(
                mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                phase=self.phase, events=events, obs=obs)

        # ---------------- DELIVER_HOVER / PAYLOAD_HOOK TASK ----------------
        if ttype == "deliver_hover":
            self.phase = "deliver_hover"
            hn, he, h_agl, hyaw = self._hold_target
            tgt_agl = float(task["agl"]) if task.get("agl") is not None else h_agl
            yr_max = math.radians(float(task["yaw_rate_deg_s"]))
            vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
            if ap["pos_blind"]:
                yr_des = 0.0
                self._vel_filt.yaw_rate = 0.0
            else:
                yr_des, _ = self._yaw_rate_cmd(yaw, hyaw, yr_max * float(ap["yaw_scale"]))
            xy_tol, mk_ready = 0.18, True
            if task.get("marker") and not self._deliver_hook_fired:
                vel = obs.get("vel_ned") or (0.0, 0.0, 0.0)
                aim, myaw, myr, mk_ready, no = self._marker_step(
                    t, pos_ne, np.array([float(vel[0]), float(vel[1])]), yaw, obs.get("marker"), obs.get("marker_why"),
                    bool(ap["pos_blind"]), events)
                if no:
                    return self._abort_action(task, no, events, obs)
                hn, he, xy_tol = float(aim[0]), float(aim[1]), MARKER_TOL_M
                self._hold_target = (hn, he, h_agl, yaw if myaw is None else myaw)
                if self._mk["tgt"] is None:
                    # Search from the height flown here, lower only over the sheet: lower sees less, higher has not been flown
                    tgt_agl = max(tgt_agl, h_agl)
                    vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                if not ap["pos_blind"]:
                    yr_des = myr if myaw is None else self._yaw_rate_cmd(yaw, myaw, yr_max * float(ap["yaw_scale"]))[0]
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.30, 0.30)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.30)
            if abort_act is not None:
                return abort_act
            alt_ok = abs(h - tgt_agl) <= float(task["accept_alt_m"])
            xy_ok = float(np.linalg.norm(np.array([hn, he]) - pos_ne)) <= xy_tol
            if alt_ok and xy_ok and mk_ready:
                if self._deliver_settle_since is None:
                    self._deliver_settle_since = t
                elif (t - self._deliver_settle_since) >= float(task["settle_s"]):
                    if not self._deliver_hook_fired:
                        self._deliver_hook_fired = True
                        self._deliver_hold_since = t
                        act_name = task["action_name"]
                        if self._mk is not None:
                            events.append("over marker %s, %.2f m from where the waypoint was" % (
                                task["marker"], self._mk["off"]))
                        if self.payload_hook is not None:
                            try:
                                res = self.payload_hook(task, obs)
                                events.append("payload_hook '%s' -> %s" % (act_name, res))
                            except Exception as e:  # noqa: BLE001
                                events.append("payload_hook '%s' error: %s" % (act_name, e))
                        else:
                            events.append("payload_hook '%s' (no-op shadow)" % act_name)
                    elif (t - self._deliver_hold_since) >= float(task["duration_s"]):
                        self._advance_task(t, events)
                        if self.done:
                            return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                                     done=True, events=events, obs=obs)
            else:
                if not self._deliver_hook_fired:
                    self._deliver_settle_since = None

            v_cmd, yr = self._vel_filt.step([vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
            if ap["pos_blind"]:
                yr = 0.0
            return self._pack_action(
                mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                phase=self.phase, events=events, obs=obs)

        # ---------------- GOTO TASK (OBSTACLE-AWARE) ----------------
        if ttype == "goto":
            return self._step_goto(t, dt, task, pos_ne, pos[2], yaw, h, home, bins, events, obs,
                                   bins_static=bins_for_grid)

        return self._abort_action(task, "unhandled task type %s" % ttype, events, obs)

    def _look_around(self, t):
        """Yaw offset from the goal while blocked. Only the depth camera's +-35 deg may erase marked cells, so somebody who
        stood beside the way and left stays in the grid until the camera looks there: 3 s ahead, then 6 s each to 50 deg
        right and left at 20 deg/s."""
        dt = t - (self._blocked_since if self._blocked_since is not None else t) - 3.0
        return 0.0 if dt < 0.0 else math.radians(50.0) * (1.0 if int(dt / 6.0) % 2 == 0 else -1.0)

    def _smaller_margins(self, margin_m):
        return [m for m in self.cfg.squeeze_margins_m if m < margin_m - 1e-6]

    def _squeeze(self, events):
        """No way found: go on to the next smaller margin. False when there is none left."""
        left = self._smaller_margins(self.grid.margin_m)
        if not left:
            return False
        self.grid.set_margin(left[0])
        self._squeeze_end_m = self._flown_m + float(self.cfg.squeeze_m)
        self._last_replan_t = -1e9
        events.append("no way with %.2f m to the walls, trying %.2f m" % (
            self.cfg.swept_radius_m + self.cfg.clearance_margin_m, self.cfg.swept_radius_m + left[0]))
        return True

    def _waypoint_out_of_wall(self, goal_ne, pos_ne, events):
        """Drift puts a waypoint up to 1-3 % of the way off, so in a corridor it can land in a wall. Then the walls are
        right and the number is wrong: aim for the nearest free spot in sight, within what the drift can explain. None in sight
        and the drift is smaller than the gap to the obstacle: the waypoint is close behind it, aim for the nearest free spot on that side."""
        if self._goal_shift is not None:
            if self._goal_shift[0] == self.task_idx:
                p = self._goal_shift[1]
                c = self.grid.world_to_cell(goal_ne[0], goal_ne[1])
                if self.grid.in_bounds(*c) and not self.grid.blocked[c]:    # it was a false or moving obstacle
                    self._goal_shift = None
                    events.append("waypoint %d is free again" % (self.task_idx + 1))
                    return goal_ne
                c = self.grid.world_to_cell(p[0], p[1])
                if not self.grid.in_bounds(*c) or not self.grid.blocked[c]:
                    return p.copy()
            self._goal_shift = None
        slack = min(float(self.cfg.wp_slack_max_m), max(float(self.cfg.wp_near_wall_m), float(self.cfg.wp_slack_pct) * self._flown_m))
        if slack < 2.0 * self.grid.res or float(np.linalg.norm(goal_ne - pos_ne)) > float(self.cfg.max_grid_hit_m) + 1.5:
            return goal_ne
        q = self.grid.free_near(goal_ne, pos_ne, slack, float(self.cfg.wp_slack_pct) * self._flown_m)
        if q is None or float(np.linalg.norm(q - goal_ne)) < 1e-6:
            return goal_ne
        self._goal_shift = (self.task_idx, q)
        events.append("waypoint %d is in or too near a wall, moved %.2f m (%.0f m flown)" % (
            self.task_idx + 1, float(np.linalg.norm(q - goal_ne)), self._flown_m))
        return q.copy()

    def _plan_tick(self, t, pos_ne, goal_ne, tol, events):
        """One bounded piece of route planning: at most plan_cells_per_tick cells and one margin. The search goes on in the next tick
        (the drone flies the old way as long as its next piece is clear, or hovers). Until 2026-12-24 a blocked goal ran three
        searches in one tick, about 0.45 s on the Nano against PX4's 1.0 s limit without a setpoint."""
        s = self._search
        if s is not None and s.longer_m is not None and not self._detour_path:
            s = None                        # the way it was compared with is gone
        if (s is None or (s.longer_m is None and s.margin_m != self.grid.margin_m)
                or float(np.linalg.norm(s.start_ne - pos_ne)) > float(self.cfg.plan_accept_m)
                or float(np.linalg.norm(s.goal_ne - goal_ne)) > 0.30):
            self._last_replan_t = t
            s = AStarSearch(self.grid, pos_ne, goal_ne, tol)
        status = s.advance(int(self.cfg.plan_cells_per_tick))
        self._search = s if status == "running" else None
        if s.longer_m is not None:
            if status != "running":
                self._narrow_done(s, pos_ne, goal_ne, tol, events)
            return
        direct = float(np.linalg.norm(goal_ne - pos_ne))
        way = _way_to_goal(pos_ne, s.path, goal_ne) if status == "found" else 0.0
        self._no_way_why = "cut off by obstacles"
        near = self._goal_near_m
        if near is None or float(np.linalg.norm(near[0] - goal_ne)) > 0.30 or direct < near[1]:
            near = self._goal_near_m = (np.array(goal_ne, dtype=np.float64), direct)
        lost = direct > near[1] + float(self.cfg.detour_max_extra_m)
        if lost:
            status, self._no_way_why = "no way", "been %.0f m from it, now %.0f m" % (near[1], direct)
        elif way > direct + float(self.cfg.detour_max_extra_m):
            status, self._no_way_why = "no way", "the only way seen is %.0f m longer" % (way - direct)
        if status == "found":
            if not self._detour_active:
                events.append("obstacle blocking leg -> A* detour (%d nodes)" % len(s.path))
            self._take_way(s, pos_ne)
            if s.dead_end:
                way = float("inf")              # any way that leads on is better, also during shortcut_pause_s
            if (way > direct + float(self.cfg.squeeze_saves_m) and t - self._narrow_t >= 2.0
                    and (s.dead_end or t >= self._no_shortcut_until)
                    and self._smaller_margins(self.grid.margin_m)):
                self._narrow_t = t
                self._search = AStarSearch(self.grid, pos_ne, goal_ne, tol, self._smaller_margins(self.grid.margin_m)[0])
                self._search.longer_m = way
            return
        if status == "no way" and (lost or not self._squeeze(events)):
            self._plan_note = "no way"
            self._retry_s = 0.30 if s.cells <= int(self.cfg.plan_cells_per_tick) else 1.0
            self._detour_path = []
            self._spline_cache = None
            if self._blocked_since is None:
                self._blocked_since = t
                events.append("no way to the waypoint, %s -> waiting" % self._no_way_why)
            return
        self._plan_note = "searching"
        if self._detour_path and not self.grid.leg_clear(pos_ne, self._detour_path[0]):
            self._detour_path = []
            self._spline_cache = None

    def _take_way(self, s, pos_ne):
        self._detour_path = s.path
        self._detour_active = True
        self._blocked_since = None
        self._blocked_turn_dir = 0
        self._plan_note = "way found"
        if self._bspline_opt is not None:
            self._spline_cache = self._bspline_opt.optimize(pos_ne, s.path, self.grid)

    def _narrow_done(self, s, pos_ne, goal_ne, tol, events):
        """The search with a smaller margin has ended: fly that way if it saves enough."""
        way = _way_to_goal(pos_ne, s.path, goal_ne) if s.status == "found" and not s.dead_end else float("inf")
        if way == float("inf") or way > float(np.linalg.norm(goal_ne - pos_ne)) + float(self.cfg.detour_max_extra_m) or way > s.longer_m - float(self.cfg.squeeze_saves_m):
            left = self._smaller_margins(s.margin_m)
            if left:
                self._search = AStarSearch(self.grid, pos_ne, goal_ne, tol, left[0])
                self._search.longer_m = s.longer_m
            return
        self.grid.set_margin(s.margin_m)
        self._squeeze_end_m = self._flown_m + float(self.cfg.squeeze_m)
        room = self.cfg.swept_radius_m + s.margin_m
        events.append("dead end with the full margin, a way with %.2f m to the walls leads on" % room if s.longer_m == float("inf")
                      else "a way with %.2f m to the walls is %.0f m shorter" % (room, s.longer_m - way))
        self._take_way(s, pos_ne)

    def _step_goto(self, t, dt, task, pos_ne, pos_d, yaw, h, home, bins, events, obs, bins_static=None):
        if bins_static is None:
            bins_static = bins
        if self.cfg.use_fast_yaw and obs.get("bins_fresh", True):
            self._update_depth_seen(t, pos_ne, yaw, bins)

        if self._squeeze_end_m is not None and self._flown_m >= self._squeeze_end_m:
            narrow = self.grid.margin_m
            self.grid.set_margin(self.cfg.clearance_margin_m)
            pts = [tuple(pos_ne)] + list(self._detour_path)
            if self._detour_path and not all(self.grid.segment_clear(a, b) for a, b in zip(pts, pts[1:])):
                self.grid.set_margin(narrow)            # the tight place is still ahead
                self._squeeze_end_m = self._flown_m + float(self.cfg.squeeze_m)
            else:
                self._squeeze_end_m = None
        goal_ne = self._waypoint_out_of_wall(np.array(self._task_goal_ned(task, home), dtype=np.float64), pos_ne, events)
        tgt_agl = float(task["agl"])
        delta_goal = goal_ne - pos_ne
        dist_goal = float(np.linalg.norm(delta_goal))
        alt_err = abs(h - tgt_agl)

        # Check arrival
        yaw_ok = True
        if task["yaw_policy"] == "fixed":
            tgt_yaw_final = self._task_yaw(task["yaw_deg"], home)
            yaw_ok = abs(wrap_pi(tgt_yaw_final - yaw)) <= math.radians(float(task["accept_yaw_deg"]))
        if dist_goal <= float(task["accept_radius_m"]) and alt_err <= float(task["accept_alt_m"]) and yaw_ok:
            prev_v_xy = self._vel_filt.v[:2].copy()
            prev_dir = delta_goal / max(dist_goal, 1e-6)
            if float(np.linalg.norm(prev_v_xy)) > 0.12:
                prev_dir = prev_v_xy / float(np.linalg.norm(prev_v_xy))
            events.append("reached waypoint %d/%d (err=%.2f m)" % (self.task_idx + 1, len(self.tasks), dist_goal))
            self._advance_task(t, events)
            if self.done:
                return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                         done=True, events=events, obs=obs, wp_dist_m=0.0)
            # Smooth goto -> goto velocity blend on collinear / gentle (<= 60 deg) clear legs
            # instead of braking to zero velocity on every intermediate waypoint!
            nxt_task = self.tasks[self.task_idx]
            blend_v = [0.0, 0.0, 0.0]
            blend_yr = 0.0
            ap_tr = self._last_ap
            if nxt_task["type"] == "goto":
                nxt_goal = np.array(self._task_goal_ned(nxt_task, home), dtype=np.float64)
                nxt_dvec = nxt_goal - pos_ne
                nxt_dist = float(np.linalg.norm(nxt_dvec))
                if nxt_dist > 0.30:
                    nxt_dir = nxt_dvec / nxt_dist
                    turn_dot = float(np.dot(prev_dir, nxt_dir))
                    if (turn_dot >= 0.50
                            and self._polar_corridor_clear(yaw, bins_static, nxt_dir, nxt_dist)
                            and self.grid.segment_clear(pos_ne, nxt_goal)):
                        b_spd = min(float(task["speed_ms"]), float(nxt_task["speed_ms"]))
                        b_spd *= (0.55 + 0.45 * turn_dot) * float(ap_tr.get("speed_scale", 1.0))
                        v_raw_tr = nxt_dir * b_spd
                        if self._cbf is not None:
                            v_tr_safe, _, _, _ = self._cbf.filter_vel_ned(v_raw_tr, yaw, bins, b_spd)
                        else:
                            v_tr_safe, _, _ = self._apply_reactive_guard(pos_ne, yaw, bins, v_raw_tr, b_spd)
                        vd_tr = self._alt_vel(h, float(nxt_task["agl"]), nxt_task["z_speed_ms"])
                        blend_v = [float(v_tr_safe[0]), float(v_tr_safe[1]), float(vd_tr)]
                        if not ap_tr.get("pos_blind", False) and nxt_task["yaw_policy"] == "face_target":
                            yr_max_tr = math.radians(float(nxt_task["yaw_rate_deg_s"])) * float(ap_tr.get("yaw_scale", 1.0))
                            blend_yr, _ = self._yaw_rate_cmd(yaw, math.atan2(float(nxt_dir[1]), float(nxt_dir[0])), yr_max_tr)
            v_cmd, yr = self._vel_filt.step(blend_v, blend_yr, dt, task["accel_ms2"], task["jerk_ms3"])
            if ap_tr.get("pos_blind", False):
                self._vel_filt.yaw_rate = 0.0
                yr = 0.0
            return self._pack_action(mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                                     phase="transition", events=events, obs=obs, wp_dist_m=0.0)

        # Decide direct flight vs local A* (+ EGO B-spline) detour using static-masked corridor.
        # Do not cancel an active detour to cut across a shortcut that has never been swept by
        # forward 3D D430 depth (a 0.65 m low table invisible to 2D lidar can sit in the occluded
        # shadow behind a partially mapped corner).
        goal_dir = delta_goal / max(dist_goal, 1e-6)
        direct_polar_ok = self._polar_corridor_clear(yaw, bins_static, goal_dir, dist_goal)
        direct_grid_ok = self.grid.segment_clear(pos_ne, goal_ne)
        direct_depth_ok = True
        if self._detour_active and self.cfg.use_fast_yaw and dist_goal > 0.65:
            goal_yaw_err = abs(wrap_pi(math.atan2(float(goal_dir[1]), float(goal_dir[0])) - yaw))
            if goal_yaw_err > math.radians(18.0) and not self._corridor_depth_seen(
                pos_ne, goal_dir, look_m=min(dist_goal, 2.20)
            ):
                direct_depth_ok = False

        direct_ok = direct_polar_ok and direct_grid_ok and direct_depth_ok
        if not direct_ok:
            self._direct_ok_t = None
        elif self._direct_ok_t is None or t < self._direct_ok_t:
            self._direct_ok_t = t
        if direct_ok and self._detour_path and t - self._direct_ok_t < float(self.cfg.direct_hold_s):
            direct_ok = not self.grid.leg_clear(pos_ne, self._detour_path[0])       # stay on the detour a moment longer if it is clear
        if direct_ok:
            if self._detour_active:
                events.append("direct corridor clear -> resuming straight leg")
            self._detour_active = False
            self._detour_path = []
            self._spline_cache = None
            self._search = self._search_t0 = None
            self._plan_note = ""
            self._blocked_since = None
            self._blocked_turn_dir = 0
        else:
            # Prune reached detour nodes
            prune_r = 0.50 if self.cfg.use_ego_bspline else 0.45
            while len(self._detour_path) > 1:
                p0 = np.array(self._detour_path[0], dtype=np.float64)
                d0 = float(np.linalg.norm(p0 - pos_ne))
                if d0 < 0.15 or (d0 < prune_r and self.grid.leg_clear(pos_ne, self._detour_path[1])):
                    self._detour_path.pop(0)
                else:
                    break
            replan_dt = self._retry_s if self._blocked_since is not None else float(self.cfg.replan_period_s)
            need_replan = ((not self._detour_path and self._blocked_since is None)
                           or ((t - self._last_replan_t) >= replan_dt))
            if not need_replan and self._detour_path:
                # Replan immediately if next detour segment became blocked by newly seen obstacle
                if not self.grid.leg_clear(pos_ne, self._detour_path[0]):
                    need_replan = True

            ap = self._last_ap
            ir_tex = obs.get("ir_tex")
            if self.cfg.async_plan:
                worker = _mission_plan_worker()
                got = worker.take(self._plan_owner)
                if got is not None:
                    _seq, p_epoch, p_start, p_goal, p_plan, p_spline, _p_err = got
                    if (p_epoch == self._plan_epoch
                            and float(np.linalg.norm(p_start - pos_ne)) <= float(self.cfg.plan_accept_m)
                            and float(np.linalg.norm(p_goal - goal_ne)) <= 0.30):
                        if p_plan:
                            if not self._detour_active:
                                events.append("obstacle blocking leg -> A* detour (%d nodes)" % len(p_plan))
                            self._detour_path = p_plan
                            self._detour_active = True
                            self._blocked_since = None
                            self._blocked_turn_dir = 0
                            self._spline_cache = p_spline
                        else:
                            self._detour_path = []
                            self._spline_cache = None
                            if self._squeeze(events):
                                need_replan = True
                            elif self._blocked_since is None:
                                self._blocked_since = t
                                events.append("no clear A* path to waypoint -> checking deadlock")
                if need_replan and not worker.busy(self._plan_owner):
                    self._last_replan_t = t
                    self._plan_seq += 1
                    worker.submit(
                        self._plan_owner, self._plan_seq, self._plan_epoch,
                        self.grid, pos_ne, goal_ne,
                        float(task["accept_radius_m"]) * 0.90,
                        self._bspline_opt,
                    )
                if not self._detour_path and worker.busy(self._plan_owner):
                    # Waiting for non-blocking background A* + EGO B-spline: hover smoothly.
                    vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                    if ap["pos_blind"]:
                        yr_wait = 0.0
                        self._vel_filt.yaw_rate = 0.0
                    else:
                        yr_wait_max = math.radians(float(task["yaw_rate_deg_s"])) * float(ap["yaw_scale"])
                        yr_wait, _ = self._yaw_rate_cmd_hysteresis(
                            yaw, math.atan2(float(goal_dir[1]), float(goal_dir[0])), yr_wait_max,
                            ir_tex=ir_tex, now_t=t,
                        )
                    v_cmd, yr = self._vel_filt.step(
                        [0.0, 0.0, vd_des], yr_wait, dt,
                        task["accel_ms2"], task["jerk_ms3"],
                        emergency_brake=False, brake_accel=self.cfg.brake_accel_ms2,
                    )
                    if ap["pos_blind"]:
                        yr = 0.0
                    self.phase = "planning"
                    return self._pack_action(
                        mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                        phase="planning", reason="async planning", events=events,
                        obs=obs, wp_dist_m=dist_goal)
            elif need_replan or self._search is not None:
                self._plan_tick(t, pos_ne, goal_ne, float(task["accept_radius_m"]) * 0.90, events)

            if not self._detour_path:
                if self._blocked_since is not None and (t - self._blocked_since) >= float(self.cfg.patience_s):
                    return self._abort_action(
                        task, "waypoint unreachable, %s (blocked > %.1f s)" % (self._no_way_why, self.cfg.patience_s),
                        events, obs)
                searching = self._blocked_since is None         # not finished, or the next margin is next: no verdict yet
                if not searching:
                    self._search_t0 = None
                elif self._search_t0 is None:
                    self._search_t0 = t
                elif t - self._search_t0 >= float(self.cfg.patience_s):
                    return self._abort_action(
                        task, "no way found in %.1f s, search not finished (%d cells)" % (
                            self.cfg.patience_s, self._search.cells if self._search is not None else 0), events, obs)
                # Hold XY while actively yawing the forward D430 depth cone toward the blocked goal
                # (with +-180 deg branch-cut hysteresis & L1 richness turn direction); freeze if blind!
                vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                if ap["pos_blind"]:
                    yr_blk_des = 0.0
                    self._vel_filt.yaw_rate = 0.0
                else:
                    yr_blk_max = math.radians(float(task["yaw_rate_deg_s"])) * float(ap["yaw_scale"])
                    yaw_goal = math.atan2(float(goal_dir[1]), float(goal_dir[0]))
                    look = self._look_around(t)
                    if look and abs(wrap_pi(yaw_goal - yaw)) < math.radians(75.0):
                        yr_blk_des, _ = self._yaw_rate_cmd(yaw, wrap_pi(yaw_goal + look), min(yr_blk_max, math.radians(20.0)))
                    else:
                        yr_blk_des, _ = self._yaw_rate_cmd_hysteresis(
                            yaw, yaw_goal, yr_blk_max, ir_tex=ir_tex, now_t=t,
                        )
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, vd_des], yr_blk_des, dt,
                                                task["accel_ms2"], task["jerk_ms3"],
                                                emergency_brake=not searching, brake_accel=self.cfg.brake_accel_ms2)
                if ap["pos_blind"]:
                    yr = 0.0
                self.phase = "planning" if searching else "blocked"
                return self._pack_action(
                    mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                    phase=self.phase, reason="looking for a way" if searching else "no way, waiting for a clear path", events=events,
                    obs=obs, wp_dist_m=dist_goal)
            self._search_t0 = None

        # ---- Pure-pursuit + EGO B-spline curvature-aware speed profiler ----
        ap = self._last_ap
        speed_cap = float(task["speed_ms"]) * float(ap.get("speed_scale", 1.0))
        yaw_la_dir = None
        next_stops = (
            self.task_idx + 1 >= len(self.tasks)
            or self.tasks[self.task_idx + 1]["type"] in ("hover", "yaw_scan", "deliver_hover", "land")
        )
        brake_a = float(task["accel_ms2"]) * (0.65 if next_stops else 1.0)

        if self._detour_active and self._bspline_opt is not None and self._spline_cache is not None:
            pts = self._spline_cache["pts"]
            arc = self._spline_cache["arc"]
            kap = self._spline_cache["kappa"]
            dx_p = pts[:, 0] - pos_ne[0]
            dy_p = pts[:, 1] - pos_ne[1]
            k_near = int(np.argmin(dx_p * dx_p + dy_p * dy_p))
            s_now = float(arc[k_near])
            s_total = float(arc[-1])
            s_rem = max(0.0, s_total - s_now)

            # Smooth pure-pursuit lookahead target along cubic B-spline
            k_la = min(int(np.searchsorted(arc, min(s_total, s_now + 0.85))), len(pts) - 1)
            sub_target = pts[k_la]

            # 2.4 m spline lookahead for yaw pre-rotation (sweeps D430 across low-table corners > 1.5 m away!)
            k_yaw = min(int(np.searchsorted(arc, min(s_total, s_now + float(self.cfg.yaw_lookahead_m)))), len(pts) - 1)
            dy_vec = pts[k_yaw] - pos_ne
            dy_nrm = float(np.hypot(dy_vec[0], dy_vec[1]))
            if dy_nrm > 0.20:
                yaw_la_dir = dy_vec / dy_nrm

            # Curvature-aware speed limit over upcoming 1.3 m arc (replaces blanket 0.55 m/s detour cap!)
            k_end = min(max(int(np.searchsorted(arc, min(s_total, s_now + 1.30))), k_near + 1), len(kap))
            k_max = float(np.max(kap[k_near:k_end]))
            v_curv = math.sqrt(max(0.20, float(self.cfg.a_lat_max_ms2)) / (k_max + 1e-3))
            v_stop = math.sqrt(2.0 * brake_a * max(0.0, s_rem))
            sp_des = min(speed_cap, v_curv, v_stop)
            d_sub = sub_target - pos_ne
            dist_sub = float(np.hypot(d_sub[0], d_sub[1]))
            u_sub = (d_sub / dist_sub) if dist_sub > 1e-5 else goal_dir
            path_dist = s_rem
        else:
            if self._detour_active:
                sub_target = np.array(self._detour_path[0], dtype=np.float64)
                if not self.cfg.use_ego_bspline:
                    speed_cap = min(speed_cap, 0.55)
            else:
                sub_target = goal_ne
            d_sub = sub_target - pos_ne
            dist_sub = float(np.hypot(d_sub[0], d_sub[1]))
            u_sub = (d_sub / dist_sub) if dist_sub > 1e-5 else goal_dir
            dist_for_stop = dist_goal if (not self._detour_active or len(self._detour_path) <= 1) else max(dist_sub, 0.75)
            v_stop = math.sqrt(2.0 * brake_a * max(0.0, dist_for_stop))
            sp_des = min(speed_cap, v_stop)
            if self._detour_active and self._detour_path:
                p_prev_n, p_prev_e = float(pos_ne[0]), float(pos_ne[1])
                path_dist = 0.0
                for wp in self._detour_path:
                    wn, we = float(wp[0]), float(wp[1])
                    path_dist += math.hypot(wn - p_prev_n, we - p_prev_e)
                    p_prev_n, p_prev_e = wn, we
            else:
                path_dist = dist_goal

        vxy_des = u_sub * sp_des

        # Optional learned residual guidance hook (bounded & filtered by safety shields below)
        if self.residual_guidance is not None:
            try:
                dv = self.residual_guidance(obs, vxy_des, delta_goal)
                if dv is not None and len(dv) == 2 and _finite(dv[0], dv[1]):
                    vxy_des = vxy_des + np.asarray(dv, dtype=np.float64)
            except Exception:  # noqa: BLE001
                pass

        # ---- Yaw policy + FASTER depth_seen + ActivePerceptionYaw (L1-L4) ----
        ir_tex = obs.get("ir_tex")
        base_yr_max = math.radians(float(task["yaw_rate_deg_s"]))
        u_yaw = math.atan2(u_sub[1], u_sub[0])
        travel_yaw_err = abs(wrap_pi(u_yaw - yaw))
        if self._detour_active or task["yaw_policy"] == "face_target":
            if dist_goal > 0.25:
                if yaw_la_dir is not None and travel_yaw_err <= math.radians(28.0):
                    tgt_yaw = math.atan2(yaw_la_dir[1], yaw_la_dir[0])
                else:
                    tgt_yaw = u_yaw
                # L3: bounded Fisher-info yaw bias (+-20 deg) clamped strictly inside +-35 deg
                # of travel bearing u_yaw so D430 depth cone still covers swept corridor.
                if (ap.get("tex_fresh", False)
                        and self.cfg.info_bias_enabled
                        and not ap["pos_blind"]
                        and not ap.get("vio_marginal", False)
                        and dist_goal > 0.80):
                    biased, bias_rad = self._active_yaw.apply_info_bias(tgt_yaw, ap.get("ir_tex"))
                    tgt_yaw = self._active_yaw.clamp_to_safe_cone(u_yaw, biased)
                    self.last_yaw_bias_deg = math.degrees(wrap_pi(tgt_yaw - u_yaw))
            else:
                tgt_yaw = yaw
        elif task["yaw_policy"] == "fixed":
            tgt_yaw = self._task_yaw(task["yaw_deg"], home)
        else:  # "hold"
            tgt_yaw = self._hold_target[3]

        if ap["pos_blind"]:
            # L4: freeze yaw strictly on holdover / none / land!
            yr_des = 0.0
            yaw_err = wrap_pi(tgt_yaw - yaw)
            yr_max = 0.0
            self._vel_filt.yaw_rate = 0.0
        else:
            raw_err = wrap_pi(tgt_yaw - yaw)
            if ap.get("tex_fresh", False):
                turn_hint = 1.0 if raw_err >= 0.0 else -1.0
                ap_dir = self._active_yaw.evaluate(
                    pos_source=obs.get("vio_source") if obs.get("vio_source") is not None else obs.get("pos_source"),
                    vio_quality=obs.get("vio_q") if obs.get("vio_q") is not None else obs.get("vio_quality"),
                    n_feat=obs.get("vio_n_feat") if obs.get("vio_n_feat") is not None else obs.get("n_feat"),
                    ir_tex=ir_tex, now_t=t, yaw=None, yaw_rate_hint=turn_hint,
                    perception_aware=True, freeze_on_loss=True,
                )
                yr_max = base_yr_max * float(ap_dir["yaw_scale"])
                self.last_yaw_scale = float(ap_dir["yaw_scale"])
            else:
                yr_max = base_yr_max * float(ap["yaw_scale"])
            if abs(raw_err) >= math.radians(115.0) and ir_tex is not None:
                tdir = self._active_yaw.choose_turn_dir(yaw, raw_err, ir_tex=ir_tex, now_t=t)
                yr_des = float(tdir * yr_max)
                yaw_err = raw_err
            else:
                yr_des, yaw_err = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)
        if (self._detour_active or task["yaw_policy"] == "face_target") and dist_goal > 0.35:
            if self.cfg.use_fast_yaw:
                # D430 +-35 deg horizontal FOV minus +-15 deg swept-corridor shoulder @ 1.5 m = 20 deg:
                # full speed inside 20 deg, FASTER known-free continuous yaw-while-moving when corridor
                # is already depth_seen, smooth taper 20..32 deg, and stop-to-rotate only into unseen space!
                if travel_yaw_err <= math.radians(20.0):
                    self.phase = "detour" if self._detour_active else "goto"
                elif self._corridor_depth_seen(pos_ne, u_sub, look_m=1.80):
                    scale = max(0.70, math.cos(0.5 * travel_yaw_err))
                    vxy_des = vxy_des * scale
                    self.phase = "detour" if self._detour_active else "goto"
                elif travel_yaw_err <= math.radians(32.0):
                    frac = (math.radians(32.0) - travel_yaw_err) / math.radians(12.0)
                    vxy_des = vxy_des * (0.30 + 0.55 * frac)
                    self.phase = "detour" if self._detour_active else "goto"
                else:
                    vxy_des = np.zeros(2, dtype=np.float64)
                    self.phase = "yaw_align"
            else:
                if abs(yaw_err) > math.radians(float(self.cfg.yaw_before_move_deg)):
                    vxy_des = np.zeros(2, dtype=np.float64)
                    self.phase = "yaw_align"
                else:
                    self.phase = "detour" if self._detour_active else "goto"
        else:
            self.phase = "detour" if self._detour_active else "goto"

        # ---- Unified Braking-Aware CBF-QP (+ ORCA dynamic half-planes) OR legacy reactive guard ----
        if self._cbf is not None:
            orca_lines = ()
            if self._orca is not None and self._dyn_obs_now:
                v_curr = obs.get("vel_ned", (0.0, 0.0, 0.0))
                orca_lines = self._orca.build_lines(
                    pos_ne, (v_curr[0], v_curr[1]), self._dyn_obs_now, v_nom_ne=vxy_des
                )
            eff_vmax = max(speed_cap, 1.00) if orca_lines else speed_cap
            vxy_safe, emerg_brake, unk_block, _ = self._cbf.filter_vel_ned(
                vxy_des, yaw, bins, eff_vmax,
                extra_lines=orca_lines,
                mask_bins=self._dyn_bin_mask,
            )
            if orca_lines and math.hypot(float(vxy_safe[0] - vxy_des[0]), float(vxy_safe[1] - vxy_des[1])) > 0.05:
                self.phase = "orca_avoid"
        else:
            vxy_safe, emerg_brake, unk_block = self._apply_reactive_guard(pos_ne, yaw, bins, vxy_des, speed_cap)

        if unk_block:
            if self._unknown_since is None:
                self._unknown_since = t
            elif (t - self._unknown_since) >= float(self.cfg.unknown_inspect_s):
                return self._abort_action(
                    task, "unknown obstacle sector persisted > %.1f s" % self.cfg.unknown_inspect_s,
                    events, obs)
        else:
            self._unknown_since = None

        # Deadlock check (INT-BUG-07: pauses clock during bounded monotonic turns or <= 8 s ORCA yield)
        steady_detour_turn = False
        if self.phase == "yaw_align" and not emerg_brake and self._detour_active:
            max_turn_s = math.pi / max(yr_max, 0.15) + 1.5
            err_abs = abs(yaw_err)
            if (self._yaw_align_t0 is None
                    or self._yaw_align_tgt is None
                    or abs(wrap_pi(tgt_yaw - self._yaw_align_tgt)) > math.radians(25.0)):
                if self._yaw_align_t0 is None:
                    self._yaw_align_t0 = t
                self._yaw_align_tgt = tgt_yaw
                self._yaw_align_best_err = err_abs
                self._yaw_align_prog_t = None
            else:
                if err_abs < self._yaw_align_best_err - 0.025:
                    self._yaw_align_best_err = err_abs
                    self._yaw_align_prog_t = t
                if ((t - self._yaw_align_t0) <= max_turn_s
                        and self._yaw_align_prog_t is not None
                        and (t - self._yaw_align_prog_t) <= 0.45):
                    steady_detour_turn = True
        else:
            self._yaw_align_t0 = None
            self._yaw_align_tgt = None
            self._yaw_align_best_err = None
            self._yaw_align_prog_t = None

        orca_yielding = bool(self._dyn_obs_now and self._orca_pause_s < 8.0)
        if orca_yielding:
            self._orca_pause_s += max(0.0, dt)
        elif not self._dyn_obs_now:
            self._orca_pause_s = 0.0

        win = float(self.cfg.deadlock_window_s)
        if self.phase == "yaw_align" and not self._detour_active and not emerg_brake:
            self._progress_hist = [(t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1]))]
        elif steady_detour_turn or orca_yielding:
            if self._progress_hist:
                self._progress_hist = [
                    (e[0] + dt, e[1], e[2], e[3], e[4]) for e in self._progress_hist
                ]
            else:
                self._progress_hist = [(t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1]))]
        else:
            self._progress_hist.append((t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1])))
            while len(self._progress_hist) > 2 and (t - self._progress_hist[0][0]) > win:
                self._progress_hist.pop(0)
            if (len(self._progress_hist) >= 4
                    and (t - self._progress_hist[0][0]) >= win * 0.95):
                h0 = self._progress_hist[0]
                euc_prog = h0[1] - dist_goal
                net_disp = math.hypot(float(pos_ne[0]) - h0[3], float(pos_ne[1]) - h0[4])
                min_prog = float(self.cfg.deadlock_min_progress_m)
                peak_path = max(e[2] for e in self._progress_hist)
                path_prog = peak_path - path_dist
                detour_progress = (
                    self._detour_active
                    and path_prog >= min_prog
                    and net_disp >= max(0.35, min_prog)
                )
                if euc_prog < min_prog and not detour_progress and (
                    self._detour_active or emerg_brake or self.phase == "orca_avoid"
                    or float(np.linalg.norm(vxy_safe)) < 0.08
                ):
                    if (self._stuck is None or np.linalg.norm(pos_ne - self._stuck[1]) > 1.5
                            or not 0.0 <= t - self._stuck[2] < 3.0):
                        self._stuck = [h0[0], pos_ne.copy(), t]
                        events.append("no progress for %.0f s, waiting" % (t - h0[0]))
                        if self.grid.margin_m < self.cfg.clearance_margin_m - 1e-6:
                            # The guard does not let the drone into this gap: look for a roomy way, and leave shortcuts alone for a while.
                            # With no roomy way the smaller margins come back by themselves (_squeeze).
                            self.grid.set_margin(self.cfg.clearance_margin_m)
                            self._squeeze_end_m = self._search = self._spline_cache = None
                            self._detour_path = []
                            self._last_replan_t = -1e9
                            self._no_shortcut_until = t + float(self.cfg.shortcut_pause_s)
                    self._stuck[2] = t
                    if t - self._stuck[0] >= float(self.cfg.patience_s):
                        return self._abort_action(
                            task, "navigation deadlock (progress %.2f m in %.1f s)" % (
                                euc_prog, t - h0[0]),
                            events, obs)

        vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
        eff_accel = max(float(task["accel_ms2"]), 1.45) if self.phase == "orca_avoid" else float(task["accel_ms2"])
        eff_jerk = max(float(task["jerk_ms3"]), 4.5) if self.phase == "orca_avoid" else float(task["jerk_ms3"])
        v_cmd, yr = self._vel_filt.step(
            [vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
            eff_accel, eff_jerk,
            emergency_brake=emerg_brake, brake_accel=self.cfg.brake_accel_ms2,
        )
        if ap["pos_blind"]:
            self._vel_filt.yaw_rate = 0.0
            yr = 0.0

        # Output mode: pos_vel_ned on clean unobstructed legs if configured and home vertical ref is finite, else vel_ned
        hd_raw = home.get("d")
        hg_raw = home.get("h_ground")
        pd_sp = (float(hd_raw) - (tgt_agl - float(hg_raw))) if _finite(hd_raw, hg_raw, tgt_agl) else float("nan")
        use_pos_vel = (
            self.cfg.setpoint_mode == "pos_vel_ned"
            and _finite(pd_sp, tgt_yaw)
            and not self._detour_active
            and not emerg_brake
            and self.phase != "orca_avoid"
        )
        if use_pos_vel:
            self._carrot_ne = self._carrot_ne + v_cmd[:2] * dt
            lead = self._carrot_ne - pos_ne
            ln = float(np.linalg.norm(lead))
            if ln > self.cfg.max_carrot_lead_m:
                self._carrot_ne = pos_ne + lead * (self.cfg.max_carrot_lead_m / ln)
            if _finite(self._carrot_ne[0], self._carrot_ne[1]):
                return self._pack_action(
                    mode="pos_vel_ned",
                    vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                    pn=float(self._carrot_ne[0]), pe=float(self._carrot_ne[1]), pd=pd_sp,
                    yaw=tgt_yaw, phase=self.phase, events=events, obs=obs, wp_dist_m=dist_goal)

        self._carrot_ne = pos_ne.copy()
        return self._pack_action(
            mode="vel_ned",
            vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
            phase=self.phase, events=events, obs=obs, wp_dist_m=dist_goal)
