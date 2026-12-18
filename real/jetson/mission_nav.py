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
  grid_res_m=0.15 m        20 m x 20 m rolling grid = 135 x 135 cells -> < 0.6 ms total step on x86_64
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

import numpy as np

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

from offboard_exec import (
    NAN,
    OBS_INC_DEG,
    OBS_NB,
    OBS_UNKNOWN,
    make_action,
    wrap_pi,
)

VALID_TASK_TYPES = ("goto", "hover", "dwell", "yaw_scan", "inspect", "deliver_hover", "payload_hook", "rth", "land")
VALID_YAW_POLICIES = ("face_target", "fixed", "hold")
VALID_ABORT_POLICIES = ("rth", "hold", "land")
VALID_FRAMES = ("home_ned", "local_ned")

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
    if not (1.0 <= gf["radius_m"] <= 50.0):
        errors.append("geofence.radius_m=%.2f out of [1.0, 50.0]" % gf["radius_m"])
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
        "soft_halo_m": 1.45,            # soft clearance preference halo in A*
        "soft_cost_weight": 3.5,        # extra cost near obstacles so paths favor corridor centers
        "unknown_cell_cost": 1.35,      # mild penalty for traversing unseen cells
        "occ_hit_inc": 1.0,
        "occ_miss_dec": 0.25,
        "occ_thresh": 1.6,              # far hits require >= 2 scans; close hits (< 2.5 m) latch immediately
        "occ_max": 5.0,
        "max_grid_hit_m": 5.5,          # ignore far >5.5 m 5-deg smeared hits in local grid
        "replan_period_s": 0.50,
        "lookahead_m": 0.95,
        "direct_clear_m": 1.25,         # min polar clearance along direct beam to skip detour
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
        "blocked_timeout_s": 3.5,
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


class LocalOccupancyGrid(object):
    """Lightweight 2D NED local occupancy grid updated from 72x5 deg obstacle_px4 polar bins.

    Built for Jetson Nano speed: 0.15 m cells over 20 m x 20 m (134 x 134), vectorized NumPy hit
    updates and precomputed morphological inflation kernel; fast 8-connected A* with line-of-sight
    string-pulling runs in ~1-3 ms on demand.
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
        self._blocked_flat = bytearray(self.n_cells * self.n_cells)
        self._edt_src = np.empty((self.n_cells, self.n_cells), dtype=np.uint8)
        self._edt_dst = np.empty((self.n_cells, self.n_cells), dtype=np.float32)
        self._dirty = False
        self._dirty_carve = False
        self._inflated_once = False
        self._pending_hits = []

        # Precompute disk offsets and EDT parameters for hard inflation and soft clearance halo
        self._hard_r_m = float(cfg.swept_radius_m + cfg.clearance_margin_m)
        self._soft_r_m = float(cfg.soft_halo_m)
        self._soft_span = max(0.05, self._soft_r_m - self._hard_r_m)
        self._hard_r_cells = int(math.ceil(self._hard_r_m / self.res))
        self._soft_r_cells = int(math.ceil(self._soft_r_m / self.res))
        self._hard_disk = self._make_disk(self._hard_r_cells, self._hard_r_m)
        self._soft_disk = self._make_soft_disk(self._soft_r_cells, self._hard_r_m, self._soft_r_m)
        self._hd_di = np.array([d[0] for d in self._hard_disk], dtype=np.int32)
        self._hd_dj = np.array([d[1] for d in self._hard_disk], dtype=np.int32)
        self._sd_di = np.array([d[0] for d in self._soft_disk], dtype=np.int32)
        self._sd_dj = np.array([d[1] for d in self._soft_disk], dtype=np.int32)
        self._sd_w = np.array([d[2] for d in self._soft_disk], dtype=np.float32)
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._bin_angles_f32 = self._bin_angles.astype(np.float32)
        self._in_depth_cone = (np.arange(OBS_NB) <= 7) | (np.arange(OBS_NB) >= (OBS_NB - 7))
        # Sub-cell ray sampling (0.85 * res <= 1.0 * res) so stationary clear rays never
        # leapfrog over an occupied grid cell while carving transient far-range phantom hits.
        self._ray_step = self.res * 0.85
        self._ray_dists = np.arange(self._ray_step, 6.0 + 1e-6, self._ray_step, dtype=np.float32)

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
                        # Only carve occupancy inside the forward +-35 deg D430 depth cone AND
                        # outside the 1.65 m low-table vertical-FOV blind zone (1.30 m level,
                        # 1.59 m at +5 deg braking pitch) so rounding a 0.65 m table never erases it.
                        carve_m = in_depth_cone[rr[inb]] & (dists[cc[inb]] >= np.float32(1.65))
                        if np.any(carve_m):
                            cidx = idx_b[carve_m]
                            cur_occ = occ_flat[cidx]
                            nz = cur_occ > np.float32(0.0)
                            if np.any(nz):
                                cidx_nz = cidx[nz]
                                was_occ = cur_occ[nz] >= occ_thresh
                                new_occ = np.maximum(np.float32(0.0), cur_occ[nz] - np.float32(self.cfg.occ_miss_dec))
                                occ_flat[cidx_nz] = new_occ
                                if np.any(was_occ & (new_occ < occ_thresh)):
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
        x0 = float(p0[0])
        y0 = float(p0[1])
        dx = float(p1[0]) - x0
        dy = float(p1[1]) - y0
        dist = math.hypot(dx, dy)
        steps = max(2, int(math.ceil(dist / (self.res * 0.6))))
        inv_res = 1.0 / self.res
        o0 = float(self.origin[0]) - self.half
        o1 = float(self.origin[1]) - self.half
        n = self.n_cells
        bf = self._blocked_flat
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

    def plan_astar(self, start_ne, goal_ne, max_expansions=2500, goal_tol_m=0.25):
        """8-connected A* on inflated grid with soft clearance halo + line-of-sight string-pulling.

        Returns list of NED (n, e) waypoints starting after start_ne and ending at goal_ne,
        or None if unreachable.
        """
        self.rebuild_inflation()
        si, sj = self.world_to_cell(start_ne[0], start_ne[1])
        gi, gj = self.world_to_cell(goal_ne[0], goal_ne[1])
        n = self.n_cells
        si = max(0, min(n - 1, si))
        sj = max(0, min(n - 1, sj))
        gi = max(0, min(n - 1, gi))
        gj = max(0, min(n - 1, gj))
        bf = self._blocked_flat

        goal_out = (float(goal_ne[0]), float(goal_ne[1]))
        if bf[gi * n + gj]:
            # If the nominal goal cell sits slightly inside the inflated margin (e.g. EKF drift),
            # snap to the nearest unblocked cell within the task's acceptance radius so we still
            # arrive safely with full clearance.
            r_tol = max(1, int(math.ceil(float(goal_tol_m) / self.res)))
            best_g = None
            best_d = float(goal_tol_m) + 1e-6
            for di in range(-r_tol, r_tol + 1):
                ni = gi + di
                if not (0 <= ni < n):
                    continue
                row = ni * n
                for dj in range(-r_tol, r_tol + 1):
                    nj = gj + dj
                    if 0 <= nj < n and not bf[row + nj]:
                        wn, we = self.cell_to_world(ni, nj)
                        d = math.hypot(wn - goal_ne[0], we - goal_ne[1])
                        if d <= best_d:
                            best_d = d
                            best_g = (ni, nj, wn, we)
            if best_g is None:
                return None
            gi, gj = best_g[0], best_g[1]
            goal_out = (best_g[2], best_g[3])

        # If drone drifted or a close transient hit inflated over start_ne, escape to the nearest
        # free cell outside the hard inflation disk (up to _hard_r_cells + 1) WITHOUT crossing any
        # raw occupied obstacle cell (never jumps across a real wall!).
        if bf[si * n + sj]:
            occ_flat = self._occ_flat
            occ_thr = np.float32(self.cfg.occ_thresh)
            max_r = max(5, self._hard_r_cells + 2)
            best_c = None
            best_d = 1e9
            for r in range(1, max_r):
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
            if best_c is None:
                return None
            si, sj = best_c

        start_idx = si * n + sj
        goal_idx = gi * n + gj
        if start_idx == goal_idx:
            return [goal_out]

        # Precompute flat 1D per-cell traversal multiplier (1.0 + soft_pen + unknown_pen) once
        unk_add = np.float32(float(self.cfg.unknown_cell_cost) - 1.0)
        mult_arr = np.float32(1.0) + self.soft_pen
        if unk_add != 0.0:
            mult_arr = np.where(self.seen, mult_arr, mult_arr + unk_add)
        cell_mult = mult_arr.ravel().tolist()

        nn = n * n
        g_score = [1e18] * nn
        came_from = [-1] * nn
        closed = bytearray(nn)
        g_score[start_idx] = 0.0
        di0 = abs(si - gi)
        dj0 = abs(sj - gj)
        h0 = (di0 + dj0) + (1.41421356 - 2.0) * (di0 if di0 < dj0 else dj0)
        heap = [(h0, 0.0, start_idx)]
        _heappop = heapq.heappop
        _heappush = heapq.heappush
        _diag_k = 1.41421356 - 2.0
        neighbors = (
            (-n, -1, 0, 1.0), (n, 1, 0, 1.0), (-1, 0, -1, 1.0), (1, 0, 1, 1.0),
            (-n - 1, -1, -1, 1.41421356), (-n + 1, -1, 1, 1.41421356),
            (n - 1, 1, -1, 1.41421356), (n + 1, 1, 1, 1.41421356),
        )
        expansions = 0
        found = False
        while heap and expansions < max_expansions:
            _, cur_g, cur = _heappop(heap)
            if closed[cur]:
                continue
            closed[cur] = 1
            if cur == goal_idx:
                found = True
                break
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
                    _heappush(heap, (ng + hv, ng, nxt))

        if not found:
            return None

        # Reconstruct path in world coords
        o0 = float(self.origin[0]) - self.half
        o1 = float(self.origin[1]) - self.half
        res = self.res
        raw_pts = []
        cur = goal_idx
        while cur != start_idx:
            ci = cur // n
            cj = cur - ci * n
            raw_pts.append((o0 + ci * res, o1 + cj * res))
            cur = came_from[cur]
        raw_pts.append((o0 + si * res, o1 + sj * res))
        raw_pts.reverse()
        raw_pts[-1] = goal_out

        # String-pulling (greedy line-of-sight shortcutting) for smooth, non-zigzag detours
        if len(raw_pts) <= 2:
            return raw_pts[1:] if len(raw_pts) == 2 else raw_pts
        smoothed = [raw_pts[0]]
        idx = 0
        n_pts = len(raw_pts)
        while idx < n_pts - 1:
            far = n_pts - 1
            while far > idx + 1:
                if self.segment_clear(raw_pts[idx], raw_pts[far]):
                    break
                far -= 1
            smoothed.append(raw_pts[far])
            idx = far
        return smoothed[1:]


class SmoothVelocityFilter(object):
    """Accel- and jerk-limited 3D velocity + yaw-rate smoother matched to PX4 MPC limits."""

    def __init__(self):
        self.v = np.zeros(3, dtype=np.float64)
        self.a = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0
        self._init = False

    def reset(self, vel_ned=None):
        if vel_ned is not None and _finite(*vel_ned):
            self.v = np.array([float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])], dtype=np.float64)
        else:
            self.v = np.zeros(3, dtype=np.float64)
        self.a = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0
        self._init = True

    def step(self, v_des, yaw_rate_des, dt, accel_xy, jerk_xy, accel_z=1.0, max_yaw_acc=1.5,
             emergency_brake=False, brake_accel=1.25):
        if not self._init:
            self.reset()
        dt = max(0.01, min(float(dt), 0.2)) if _finite(dt) else 0.05
        vd = np.asarray(v_des, dtype=np.float64)
        if vd.shape != (3,) or not np.isfinite(vd).all():
            vd = np.zeros(3, dtype=np.float64)
            emergency_brake = True
        if not _finite(yaw_rate_des):
            yaw_rate_des = 0.0
        accel_xy = float(accel_xy) if (_finite(accel_xy) and float(accel_xy) > 0.05) else 0.80
        jerk_xy = float(jerk_xy) if (_finite(jerk_xy) and float(jerk_xy) > 0.05) else 2.50
        brake_accel = float(brake_accel) if (_finite(brake_accel) and float(brake_accel) > 0.05) else 1.25
        if emergency_brake:
            # Safety always beats comfort jerk limiting: allow crisp braking deceleration
            dv = vd[:2] - self.v[:2]
            dv_n = float(np.linalg.norm(dv))
            max_dv = brake_accel * dt
            if dv_n > max_dv:
                self.v[:2] += dv * (max_dv / dv_n)
            else:
                self.v[:2] = vd[:2]
            self.a[:2] = 0.0
        else:
            # Desired acceleration to reach vd[:2] over a short smooth horizon
            a_req = (vd[:2] - self.v[:2]) / max(dt, 0.15)
            an = float(np.linalg.norm(a_req))
            if an > accel_xy:
                a_req = a_req * (accel_xy / an)
            da = a_req - self.a[:2]
            dan = float(np.linalg.norm(da))
            max_da = jerk_xy * dt
            if dan > max_da:
                self.a[:2] += da * (max_da / dan)
            else:
                self.a[:2] = a_req
            # Cap actual step so we never overshoot target velocity
            dv_step = self.a[:2] * dt
            err = vd[:2] - self.v[:2]
            if float(np.dot(dv_step, err)) > 0.0 and float(np.linalg.norm(dv_step)) > float(np.linalg.norm(err)):
                self.v[:2] = vd[:2]
                self.a[:2] = 0.0
            else:
                self.v[:2] += dv_step

        # Vertical velocity (accel-limited)
        dz_v = vd[2] - self.v[2]
        max_dz = accel_z * dt
        self.v[2] += max(-max_dz, min(max_dz, dz_v))

        # Yaw rate (accel-limited)
        dyr = float(yaw_rate_des) - self.yaw_rate
        max_dyr = max_yaw_acc * dt
        self.yaw_rate += max(-max_dyr, min(max_dyr, dyr))
        return self.v.copy(), float(self.yaw_rate)


# ======================================================================
# Wave-4 SOTA Planning & Safety: Exact 2D Half-Plane QP, CBF-QP,
# EGO ESDF-Free Cubic B-Spline, and Non-Cooperative ORCA + Lidar Tracker
# ======================================================================

_QP_EPS = 1e-9


def make_halfplane(nx, ny, c):
    """Convert normalized half-plane constraint n . v >= c into RVO2 line (px, py, dx, dy).

    Feasible region lies to the LEFT of directed line p + t * d:
      det(d, v - p) = dx * (vy - py) - dy * (vx - px) = nx * vx + ny * vy - c >= 0
    with d = (ny, -nx), p = (c * nx, c * ny).
    """
    nrm = math.hypot(nx, ny)
    if nrm < _QP_EPS or not math.isfinite(nrm) or not math.isfinite(c):
        return None
    inv = 1.0 / nrm
    ux = nx * inv
    uy = ny * inv
    c_n = c * inv
    px = c_n * ux
    py = c_n * uy
    if not (math.isfinite(c_n) and math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py, uy, -ux)


def _linear_program_1(lines, line_no, radius, opt_x, opt_y, direction_opt):
    px, py, dx, dy = lines[line_no]
    dot_p = px * dx + py * dy
    disc = dot_p * dot_p + radius * radius - (px * px + py * py)
    if not math.isfinite(disc) or disc < 0.0:
        return False, 0.0, 0.0
    sqrt_disc = math.sqrt(disc)
    t_left = -dot_p - sqrt_disc
    t_right = -dot_p + sqrt_disc

    for i in range(line_no):
        ipx, ipy, idx, idy = lines[i]
        denom = dx * idy - dy * idx
        num = idx * (py - ipy) - idy * (px - ipx)
        if not (math.isfinite(denom) and math.isfinite(num)):
            return False, 0.0, 0.0
        if abs(denom) <= _QP_EPS:
            if num < -_QP_EPS:
                return False, 0.0, 0.0
            continue
        t = num / denom
        if not math.isfinite(t):
            return False, 0.0, 0.0
        if denom > 0.0:
            if t < t_right:
                t_right = t
        else:
            if t > t_left:
                t_left = t
        if t_left > t_right + 1e-8:
            return False, 0.0, 0.0

    if t_left > t_right:
        t_mid = 0.5 * (t_left + t_right)
        t_left = t_mid
        t_right = t_mid

    if direction_opt:
        t_opt = t_right if (opt_x * dx + opt_y * dy) > 0.0 else t_left
    else:
        t_opt = dx * (opt_x - px) + dy * (opt_y - py)
        if t_opt < t_left:
            t_opt = t_left
        elif t_opt > t_right:
            t_opt = t_right

    out_x = px + t_opt * dx
    out_y = py + t_opt * dy
    if not (math.isfinite(out_x) and math.isfinite(out_y)):
        return False, 0.0, 0.0
    return True, out_x, out_y


def _linear_program_2(lines, radius, opt_x, opt_y, direction_opt):
    if direction_opt:
        rx = opt_x * radius
        ry = opt_y * radius
    else:
        n2 = opt_x * opt_x + opt_y * opt_y
        if n2 > radius * radius and n2 > _QP_EPS:
            sc = radius / math.sqrt(n2)
            rx = opt_x * sc
            ry = opt_y * sc
        else:
            rx = opt_x
            ry = opt_y

    for i in range(len(lines)):
        px, py, dx, dy = lines[i]
        det_v = dx * (ry - py) - dy * (rx - px)
        if (not math.isfinite(det_v)) or det_v < -1e-8:
            ok, nx, ny = _linear_program_1(lines, i, radius, opt_x, opt_y, direction_opt)
            if not ok:
                return i, rx, ry
            rx, ry = nx, ny
    return len(lines), rx, ry


def _linear_program_3(lines, num_obst_lines, begin_line, radius, rx, ry):
    distance = 0.0
    n_lines = len(lines)
    c_cap = radius + 1e4
    for i in range(begin_line, n_lines):
        ipx, ipy, idx, idy = lines[i]
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if math.isfinite(viol) and viol > distance + 1e-8:
            proj_lines = list(lines[:num_obst_lines])
            for j in range(num_obst_lines, i):
                jpx, jpy, jdx, jdy = lines[j]
                det_ij = idx * jdy - idy * jdx
                if abs(det_ij) <= _QP_EPS:
                    if idx * jdx + idy * jdy > 0.0:
                        continue
                    ptx = 0.5 * (ipx + jpx)
                    pty = 0.5 * (ipy + jpy)
                else:
                    t_int = (jdx * (ipy - jpy) - jdy * (ipx - jpx)) / det_ij
                    if not math.isfinite(t_int):
                        continue
                    ptx = ipx + t_int * idx
                    pty = ipy + t_int * idy
                if not (math.isfinite(ptx) and math.isfinite(pty)):
                    continue
                pdx = jdx - idx
                pdy = jdy - idy
                pn = math.hypot(pdx, pdy)
                if pn > _QP_EPS and math.isfinite(pn):
                    udx = pdx / pn
                    udy = pdy / pn
                    # Canonicalize projected line to closest-to-origin point so near-parallel
                    # intersections cannot blow up px^2 + py^2 in _linear_program_1.
                    pc = udx * pty - udy * ptx
                    if math.isfinite(pc):
                        if pc < -c_cap:
                            pc = -c_cap
                        elif pc > c_cap:
                            pc = c_cap
                        proj_lines.append((-pc * udy, pc * udx, udx, udy))

            fail_k, cand_x, cand_y = _linear_program_2(proj_lines, radius, -idy, idx, True)
            if fail_k == len(proj_lines) and math.isfinite(cand_x) and math.isfinite(cand_y):
                rx, ry = cand_x, cand_y
            new_viol = idx * (ipy - ry) - idy * (ipx - rx)
            if math.isfinite(new_viol):
                distance = max(0.0, new_viol)
    return rx, ry


def _sanitize_qp_lines(lines, vmax, num_fixed_lines=0):
    """Validate and canonicalize half-plane lines (px, py, dx, dy) into unit-direction
    origin-closest form (-c * dy, c * dx, dx, dy) without squaring overflow.

    Returns (clean_lines, clean_num_fixed, ok_bool). Any non-finite or zero-direction line
    fails closed (ok_bool=False) so callers never silently drop a corrupted safety constraint.
    """
    clean = []
    n_fix_in = max(0, int(num_fixed_lines))
    n_fix_out = 0
    c_min_keep = -(vmax + 1.0)
    c_max_clamp = vmax + 1e4
    _isfin = math.isfinite
    _hypot = math.hypot

    for idx, ln in enumerate(lines):
        if ln is None or len(ln) < 4:
            return [], 0, False
        try:
            px = float(ln[0])
            py = float(ln[1])
            dx = float(ln[2])
            dy = float(ln[3])
        except (TypeError, ValueError):
            return [], 0, False
        if not (_isfin(px) and _isfin(py) and _isfin(dx) and _isfin(dy)):
            return [], 0, False
        d_len = _hypot(dx, dy)
        if not _isfin(d_len) or d_len <= _QP_EPS:
            return [], 0, False
        inv_d = 1.0 / d_len
        udx = dx * inv_d
        udy = dy * inv_d
        p_scale = max(abs(px), abs(py))
        if p_scale > 1e150:
            inv_s = 1.0 / p_scale
            c_scaled = udx * (py * inv_s) - udy * (px * inv_s)
            if not _isfin(c_scaled):
                return [], 0, False
            if c_scaled < -1e-12:
                continue
            if c_scaled > 1e-12:
                c = c_max_clamp
            else:
                c = c_scaled * p_scale
                if not _isfin(c):
                    c = c_max_clamp if c_scaled >= 0.0 else c_min_keep - 1.0
        else:
            c = udx * py - udy * px
            if not _isfin(c):
                return [], 0, False
        if c < c_min_keep:
            continue
        if c > c_max_clamp:
            c = c_max_clamp
        clean.append((-c * udy, c * udx, udx, udy))
        if idx < n_fix_in:
            n_fix_out += 1
    return clean, n_fix_out, True


def solve_2d_halfplane_qp(v_nom_x, v_nom_y, lines, vmax, num_fixed_lines=0):
    """Exact 2D minimum-intervention QP over ||v|| <= vmax and half-plane lines (van den Berg STAR 2011).

    Returns (vx, vy, feasible_bool). Always returns finite velocity inside ||v|| <= vmax.
    """
    try:
        vnx = float(v_nom_x)
        vny = float(v_nom_y)
        vm = float(vmax)
    except (TypeError, ValueError):
        return 0.0, 0.0, True
    if not (math.isfinite(vnx) and math.isfinite(vny) and math.isfinite(vm)) or vm <= 0.0:
        return 0.0, 0.0, True
    if vm > 1e6:
        vm = 1e6

    if not lines:
        nrm = math.hypot(vnx, vny)
        if nrm > vm:
            s = vm / nrm
            return vnx * s, vny * s, True
        return vnx, vny, True

    clean, clean_fixed, ok = _sanitize_qp_lines(lines, vm, num_fixed_lines=num_fixed_lines)
    if not ok:
        return 0.0, 0.0, False
    if not clean:
        nrm = math.hypot(vnx, vny)
        if nrm > vm:
            s = vm / nrm
            return vnx * s, vny * s, True
        return vnx, vny, True

    fail_line, rx, ry = _linear_program_2(clean, vm, vnx, vny, False)
    if fail_line == len(clean):
        if not (math.isfinite(rx) and math.isfinite(ry)):
            return 0.0, 0.0, False
        nrm = math.hypot(rx, ry)
        if nrm > vm + 1e-9:
            s = vm / nrm
            rx *= s
            ry *= s
        return rx, ry, True

    if fail_line < clean_fixed:
        n_fix_eff = 0
        rx, ry = _linear_program_3(clean, 0, 0, vm, 0.0, 0.0)
    else:
        n_fix_eff = max(0, min(clean_fixed, fail_line))
        rx, ry = _linear_program_3(clean, n_fix_eff, fail_line, vm, rx, ry)

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False

    # Project v_nom (direction_opt=False) onto the exact minimax-violation feasible set
    # obtained by relaxing non-fixed lines by d_star = max violation at (rx, ry).
    # Prevents LP3's linear direction_opt=True from flinging a hovering drone at full vmax
    # down open directions of a narrow infeasible corridor (< 2 * hard_standoff).
    d_star = 0.0
    for i in range(n_fix_eff, len(clean)):
        ipx, ipy, idx, idy = clean[i]
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if math.isfinite(viol) and viol > d_star:
            d_star = viol
    for eps_relax in (1e-6, 1e-4):
        d_shift = d_star + eps_relax
        relaxed = list(clean[:n_fix_eff])
        for i in range(n_fix_eff, len(clean)):
            ipx, ipy, idx, idy = clean[i]
            relaxed.append((ipx + d_shift * idy, ipy - d_shift * idx, idx, idy))
        fail_r, rx2, ry2 = _linear_program_2(relaxed, vm, vnx, vny, False)
        if fail_r == len(relaxed) and math.isfinite(rx2) and math.isfinite(ry2):
            rx, ry = rx2, ry2
            break

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False
    nrm = math.hypot(rx, ry)
    if nrm > vm + 1e-9:
        s = vm / nrm
        rx *= s
        ry *= s
    return rx, ry, False


class CbfQpSafetyFilter(object):
    """Minimum-intervention braking-aware 2D CBF-QP filter (Ames ECC 2019; Singletary IROS 2021/RA-L 2022).

    Enforces stopping-distance barriers h_k = r_k - r_s accounting for PX4 velocity-loop lag tau
    and braking deceleration a_b while preserving 100% safe tangential sliding velocity, and
    unifies static obstacles, unknown-sector guards, and ORCA dynamic half-planes in one 2D QP.
    """

    def __init__(self, hard_standoff=0.95, gamma=1.15, brake_accel=1.25, obs_delay_s=0.25,
                 gamma_rec=0.85, wall_yield_m=0.72, active_margin_m=0.85, sector_reduce_deg=10.0):
        self.hard_standoff = float(hard_standoff)
        self.gamma = float(gamma)
        self.brake_accel = max(0.2, float(brake_accel))
        self.obs_delay_s = max(0.0, float(obs_delay_s))
        self.gamma_rec = float(gamma_rec)
        self.wall_yield_m = float(wall_yield_m)
        self.active_margin_m = float(active_margin_m)
        self.sector_reduce_deg = float(sector_reduce_deg)
        ang = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._cos_frd = np.cos(ang)
        self._sin_frd = np.sin(ang)

    def _v_in_max(self, r_m, standoff):
        h = r_m - standoff
        if h > 0.0:
            a_b = self.brake_accel
            a_tau = a_b * self.obs_delay_s
            v_brk = math.sqrt(a_tau * a_tau + 2.0 * a_b * h) - a_tau
            v_lin = self.gamma * h
            return v_brk if v_brk < v_lin else v_lin
        return -self.gamma_rec * (-h)

    def _build_lines_from_rays(self, ux_arr, uy_arr, r_arr, vmax, standoff):
        stop_d = (vmax * vmax) / (2.0 * self.brake_accel) + vmax * self.obs_delay_s
        r_cut = standoff + max(stop_d + 0.25, self.active_margin_m)
        idx = np.flatnonzero((r_arr >= 0.0) & (r_arr < r_cut))
        if idx.size == 0:
            return []

        order = idx[np.argsort(r_arr[idx])]
        if self.sector_reduce_deg > 0.0 and idx.size > 16:
            cos_dedup = math.cos(math.radians(self.sector_reduce_deg))
            kept = []
            for k in order:
                ux = float(ux_arr[k])
                uy = float(uy_arr[k])
                rk = float(r_arr[k])
                dup = False
                for kux, kuy, kr in kept:
                    if ux * kux + uy * kuy >= cos_dedup and rk >= kr - 0.02:
                        dup = True
                        break
                if dup:
                    continue
                kept.append((ux, uy, rk))
        else:
            kept = [(float(ux_arr[k]), float(uy_arr[k]), float(r_arr[k])) for k in order]

        n_kept = len(kept)
        eff_st = [standoff] * n_kept
        enc = [i for i in range(n_kept) if kept[i][2] < standoff]
        if len(enc) >= 2:
            # In corridors narrower than 2 * standoff, two encroached nearly-opposing rays
            # (e.g. +-85 deg at 0.70 m) otherwise form a steep acute recovery wedge that flings
            # a hovering drone down the hallway at full vmax. Cap opposing-pair standoff at
            # midpoint 0.5 * (r_i + r_j) so asymmetric walls still center smoothly without fling.
            for ia_pos in range(len(enc)):
                ia = enc[ia_pos]
                ux_a, uy_a, r_a = kept[ia]
                for ib_pos in range(ia_pos + 1, len(enc)):
                    ib = enc[ib_pos]
                    ux_b, uy_b, r_b = kept[ib]
                    if ux_a * ux_b + uy_a * uy_b < -0.5:
                        mid_r = 0.5 * (r_a + r_b)
                        if mid_r < eff_st[ia]:
                            eff_st[ia] = mid_r
                        if mid_r < eff_st[ib]:
                            eff_st[ib] = mid_r

        lines = []
        for i in range(n_kept):
            ux, uy, rk = kept[i]
            ln = make_halfplane(-ux, -uy, -self._v_in_max(rk, eff_st[i]))
            if ln is not None:
                lines.append(ln)
        return lines

    def filter_vel_ned(self, v_nom_ned, yaw, bins72, vmax, extra_lines=(), mask_bins=None):
        """Filter NED velocity against 72x5 deg bins + optional ORCA half-planes.

        Returns (v_out_ned (2,) float64, emerg_bool, unk_block_bool, active_bool).
        """
        try:
            yaw_f = float(yaw)
        except (TypeError, ValueError):
            yaw_f = float("nan")
        if not math.isfinite(yaw_f):
            return np.zeros(2, dtype=np.float64), True, True, True

        try:
            vmax_raw = float(vmax)
        except (TypeError, ValueError):
            vmax_raw = 0.0
        vmax_f = max(0.0, vmax_raw) if math.isfinite(vmax_raw) else 0.0
        try:
            vn_raw = float(v_nom_ned[0])
            ve_raw = float(v_nom_ned[1])
        except (TypeError, ValueError, IndexError):
            vn_raw, ve_raw = 0.0, 0.0
        vn_nom = vn_raw if math.isfinite(vn_raw) else 0.0
        ve_nom = ve_raw if math.isfinite(ve_raw) else 0.0

        if bins72 is None or len(bins72) != OBS_NB:
            return np.zeros(2, dtype=np.float64), False, True, True

        b_in = np.asarray(bins72)
        if b_in.dtype.kind == "u":
            has_unk = int(b_in.max()) >= OBS_UNKNOWN
            b = b_in.astype(np.float64)
            is_unk = (b >= OBS_UNKNOWN - 0.5) if has_unk else None
        elif b_in.dtype.kind == "i":
            has_unk = (int(b_in.max()) >= OBS_UNKNOWN) or (int(b_in.min()) < 0)
            b = b_in.astype(np.float64)
            is_unk = ((b < 0.0) | (b >= OBS_UNKNOWN - 0.5)) if has_unk else None
        else:
            b = b_in.astype(np.float64, copy=False)
            fin_b = np.isfinite(b)
            is_unk_arr = (~fin_b) | (b < 0.0) | (b >= OBS_UNKNOWN - 0.5)
            has_unk = bool(np.any(is_unk_arr))
            is_unk = is_unk_arr if has_unk else None

        r_m = np.where(is_unk, np.inf, b * 0.01) if has_unk else (b * 0.01)

        # When ORCA dynamic lines are active in narrow halls, yield static wall standoff cleanly
        # (still >= 0.32 m physical wall margin) and balance static vs dynamic in LP3 (n_fix=0).
        eff_rs = min(self.hard_standoff, self.wall_yield_m) if extra_lines else self.hard_standoff

        if mask_bins is not None:
            m_arr = np.asarray(mask_bins, dtype=np.bool_)
            r_m = np.where(m_arr & (r_m >= eff_rs), np.inf, r_m)

        sp_nom = math.hypot(vn_nom, ve_nom)
        near_r = float(np.min(r_m)) if (not has_unk or np.any(np.isfinite(r_m))) else 99.0
        if sp_nom <= 1e-4 and (not extra_lines) and near_r >= eff_rs and (not has_unk):
            return np.zeros(2, dtype=np.float64), False, False, False

        cy = math.cos(yaw_f)
        sy = math.sin(yaw_f)
        ux = cy * self._cos_frd - sy * self._sin_frd
        uy = sy * self._cos_frd + cy * self._sin_frd

        unk_block = False
        if sp_nom > 1e-4 and has_unk:
            uh_n = vn_nom / sp_nom
            uh_e = ve_nom / sp_nom
            along = ux * uh_n + uy * uh_e
            if np.any(is_unk & (along > 0.92)):
                return np.zeros(2, dtype=np.float64), True, True, True

        static_lines = self._build_lines_from_rays(ux, uy, r_m, vmax_f, standoff=eff_rs)
        if has_unk:
            for k in np.flatnonzero(is_unk):
                ln_u = make_halfplane(-float(ux[k]), -float(uy[k]), 0.0)
                if ln_u is not None:
                    static_lines.append(ln_u)

        all_lines = list(static_lines)
        if extra_lines:
            all_lines.extend(extra_lines)

        n_fix = 0 if extra_lines else len(static_lines)
        vn, ve, feasible = solve_2d_halfplane_qp(
            vn_nom, ve_nom, all_lines, vmax_f, num_fixed_lines=n_fix
        )
        emerg = bool((near_r < (eff_rs - 0.10)) or (not feasible))
        active = bool(math.hypot(vn - vn_nom, ve - ve_nom) > 1e-3)
        return np.array([vn, ve], dtype=np.float64), emerg, unk_block, active


class EgoBsplineOptimizer(object):
    """Vectorized EGO-Planner ESDF-free {p, v} cubic B-spline smoother (Zhou et al. RA-L 2021)."""

    def __init__(self, ctrl_spacing_m=0.45, safe_clearance_m=1.18, w_smooth=1.0, w_coll=14.0,
                 w_guide=0.18, max_iters=8, step_size=0.06, sample_ds_m=0.10):
        self.ctrl_spacing_m = float(ctrl_spacing_m)
        self.safe_clearance_m = float(safe_clearance_m)
        self.w_smooth = float(w_smooth)
        self.w_coll = float(w_coll)
        self.w_guide = float(w_guide)
        self.max_iters = int(max_iters)
        self.step_size = float(step_size)
        self.sample_ds_m = float(sample_ds_m)

    def _resample_polyline(self, pts):
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        arr = arr[:, :2]
        fin = np.all(np.isfinite(arr), axis=1)
        if not np.all(fin):
            arr = arr[fin]
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate([[True], np.isfinite(seg_l) & (seg_l > 1e-4)])
        arr = arr[keep]
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(seg_l)])
        total = float(cum[-1])
        if (not math.isfinite(total)) or total < 1e-3:
            return arr[[0, -1]].copy()
        n_ctrl = max(4, min(22, int(math.ceil(total / self.ctrl_spacing_m)) + 1))
        s_grid = np.linspace(0.0, total, n_ctrl)
        return np.column_stack([np.interp(s_grid, cum, arr[:, 0]), np.interp(s_grid, cum, arr[:, 1])])

    def _extract_bbox_occ(self, grid, guide):
        if grid is None or len(guide) == 0 or not bool(np.all(np.isfinite(guide))):
            return None
        res = grid.res
        pad = self.safe_clearance_m + 0.60
        i0, j0 = grid.world_to_cell(float(np.min(guide[:, 0])) - pad, float(np.min(guide[:, 1])) - pad)
        i1, j1 = grid.world_to_cell(float(np.max(guide[:, 0])) + pad, float(np.max(guide[:, 1])) + pad)
        n = grid.n_cells
        i0, i1 = max(0, min(n, i0)), max(0, min(n, i1 + 1))
        j0, j1 = max(0, min(n, j0)), max(0, min(n, j1 + 1))
        if i0 >= i1 or j0 >= j1:
            return None
        sub = grid.occ[i0:i1, j0:j1] >= np.float32(grid.cfg.occ_thresh)
        if not np.any(sub):
            return None
        oi, oj = np.nonzero(sub)
        o0 = float(grid.origin[0]) - grid.half
        o1 = float(grid.origin[1]) - grid.half
        return np.column_stack([
            o0 + (i0 + oi).astype(np.float64) * res,
            o1 + (j0 + oj).astype(np.float64) * res,
        ])

    def _eval_clamped_cubic_bspline(self, ctrl):
        m = len(ctrl)
        if m < 2:
            return ctrl.copy(), np.zeros(len(ctrl)), np.zeros(len(ctrl))
        if m == 2:
            d = ctrl[1] - ctrl[0]
            L = float(np.hypot(d[0], d[1]))
            if not math.isfinite(L) or L <= 1e-6:
                n_s = 2
                L = 0.0
            else:
                n_s = max(2, min(200, int(math.ceil(L / self.sample_ds_m)) + 1))
            t = np.linspace(0.0, 1.0, n_s)
            return ctrl[0][None, :] + t[:, None] * d[None, :], t * L, np.zeros(n_s, dtype=np.float64)

        cp = np.vstack([ctrl[0], ctrl[0], ctrl, ctrl[-1], ctrl[-1]])
        n_segs = len(cp) - 3
        samples_per_seg = max(3, int(math.ceil(self.ctrl_spacing_m / self.sample_ds_m)))
        u = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
        om = 1.0 - u
        B = np.column_stack([
            (om ** 3) / 6.0,
            (3.0 * u ** 3 - 6.0 * u ** 2 + 4.0) / 6.0,
            (-3.0 * u ** 3 + 3.0 * u ** 2 + 3.0 * u + 1.0) / 6.0,
            (u ** 3) / 6.0,
        ])
        dB = np.column_stack([
            -0.5 * (om ** 2),
            1.5 * u ** 2 - 2.0 * u,
            -1.5 * u ** 2 + u + 0.5,
            0.5 * u ** 2,
        ])
        ddB = np.column_stack([om, 3.0 * u - 2.0, -3.0 * u + 1.0, u])

        idx4 = np.arange(n_segs)[:, None] + np.arange(4)[None, :]
        P_all = cp[idx4]
        pos = np.einsum("su,nud->nsd", B, P_all).reshape(-1, 2)
        vel = np.einsum("su,nud->nsd", dB, P_all).reshape(-1, 2)
        acc = np.einsum("su,nud->nsd", ddB, P_all).reshape(-1, 2)
        cross = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0])
        v2 = vel[:, 0] ** 2 + vel[:, 1] ** 2
        kap_body = cross / np.power(np.maximum(v2, 1e-6), 1.5)

        pts = np.vstack([pos, ctrl[-1:]])
        kap = np.concatenate([kap_body, np.array([0.0], dtype=np.float64)])
        diffs = np.diff(pts, axis=0)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        return pts, arc, kap

    def _curve_is_clear(self, grid, pts):
        n = grid.n_cells
        bf = grid._blocked_flat
        inv_res = 1.0 / grid.res
        o0 = float(grid.origin[0]) - grid.half
        o1 = float(grid.origin[1]) - grid.half
        _floor = math.floor
        for k in range(1, len(pts) - 1):
            pn_k = float(pts[k, 0])
            pe_k = float(pts[k, 1])
            if not (_finite(pn_k, pe_k)):
                return False
            ci = int(_floor((pn_k - o0) * inv_res + 0.5))
            cj = int(_floor((pe_k - o1) * inv_res + 0.5))
            if 0 <= ci < n and 0 <= cj < n and bf[ci * n + cj]:
                return False
        return True

    def optimize(self, start_ne, astar_waypoints, grid):
        """Smooth A* guiding polyline into a collision-free cubic B-spline with analytic curvature."""
        poly = []
        if start_ne is not None and len(start_ne) >= 2 and _finite(start_ne[0], start_ne[1]):
            poly.append((float(start_ne[0]), float(start_ne[1])))
        if astar_waypoints is not None:
            for w in astar_waypoints:
                if w is not None and len(w) >= 2 and _finite(w[0], w[1]):
                    poly.append((float(w[0]), float(w[1])))
        if not poly:
            empty = np.zeros((0, 2), dtype=np.float64)
            z1 = np.zeros(0, dtype=np.float64)
            return {"pts": empty, "arc": z1, "kappa": z1, "ctrl": empty, "fallback": True}
        guide = self._resample_polyline(poly)
        m = len(guide)
        if m <= 2:
            pts, arc, kap = self._eval_clamped_cubic_bspline(guide)
            return {"pts": pts, "arc": arc, "kappa": kap, "ctrl": guide, "fallback": False}

        obs_pts = self._extract_bbox_occ(grid, guide)
        Q = guide.copy()
        V = np.zeros_like(Q)
        sf = self.safe_clearance_m
        sf2 = sf * sf
        mu = 0.55
        ws2 = 2.0 * self.w_smooth

        for _ in range(self.max_iters):
            Q_look = Q + mu * V
            Q_look[0] = guide[0]
            Q_look[-1] = guide[-1]
            grad = np.zeros_like(Q)

            d2 = Q_look[2:] - 2.0 * Q_look[1:-1] + Q_look[:-2]
            grad[1:-1] += (-2.0 * ws2) * d2
            if m > 3:
                grad[1:-2] += ws2 * d2[1:]
                grad[2:-1] += ws2 * d2[:-1]

            grad[1:-1] += (2.0 * self.w_guide) * (Q_look[1:-1] - guide[1:-1])

            if obs_pts is not None and len(obs_pts) > 0:
                Qi = Q_look[1:-1]
                Gi = guide[1:-1]
                dn = Qi[:, 0:1] - obs_pts[None, :, 0]
                de = Qi[:, 1:2] - obs_pts[None, :, 1]
                d2_mat = dn * dn + de * de
                k_min = np.argmin(d2_mat, axis=1)
                d_min = np.sqrt(d2_mat[np.arange(m - 2), k_min])
                active = d_min < sf
                if np.any(active):
                    ai = np.flatnonzero(active)
                    p_ij = obs_pts[k_min[ai]]
                    q_a = Qi[ai]
                    g_a = Gi[ai]
                    d_a = d_min[ai]
                    diff_q = q_a - p_ij
                    diff_g = g_a - p_ij
                    g_nrm = np.hypot(diff_g[:, 0], diff_g[:, 1])
                    v_ij = np.where(
                        (d_a[:, None] > 1e-4),
                        diff_q / np.maximum(d_a[:, None], 1e-6),
                        diff_g / np.maximum(g_nrm[:, None], 1e-6),
                    )
                    dot_g = v_ij[:, 0] * diff_g[:, 0] + v_ij[:, 1] * diff_g[:, 1]
                    use_g = (g_nrm > 1e-4) & ((d_a < 0.25) | (dot_g < 0.0))
                    if np.any(use_g):
                        v_ij[use_g] = diff_g[use_g] / g_nrm[use_g, None]
                    d_ij = diff_q[:, 0] * v_ij[:, 0] + diff_q[:, 1] * v_ij[:, 1]
                    c_ij = sf - d_ij
                    pos_c = c_ij > 0.0
                    if np.any(pos_c):
                        ci_p = c_ij[pos_c]
                        dc = np.where(ci_p <= sf, 3.0 * ci_p * ci_p, 6.0 * sf * ci_p - 3.0 * sf2)
                        grad[1 + ai[pos_c]] -= (self.w_coll * dc)[:, None] * v_ij[pos_c]

            gn = np.hypot(grad[:, 0], grad[:, 1])
            cap = np.where(gn > 4.0, 4.0 / np.maximum(gn, 1e-9), 1.0)
            step = -self.step_size * (grad * cap[:, None])
            V = mu * V + step
            V[0] = 0.0
            V[-1] = 0.0
            Q = Q + V
            Q[0] = guide[0]
            Q[-1] = guide[-1]

        pts, arc, kap = self._eval_clamped_cubic_bspline(Q)
        if grid is not None and not self._curve_is_clear(grid, pts):
            for alpha in (0.5, 0.25, 0.0):
                Qb = alpha * Q + (1.0 - alpha) * guide
                pts_b, arc_b, kap_b = self._eval_clamped_cubic_bspline(Qb)
                if alpha == 0.0 or self._curve_is_clear(grid, pts_b):
                    return {"pts": pts_b, "arc": arc_b, "kappa": kap_b, "ctrl": Qb, "fallback": True}
        return {"pts": pts, "arc": arc, "kappa": kap, "ctrl": Q, "fallback": False}


class OrcaDynamicFilter(object):
    """Non-cooperative 2D ORCA velocity-obstacle half-plane generator (van den Berg STAR 2011)."""

    def __init__(self, drone_radius=0.40, dyn_margin=0.50, time_horizon=2.8,
                 responsibility=1.0, resolve_dt=0.30, max_range_m=6.5):
        self.drone_radius = float(drone_radius)
        self.dyn_margin = float(dyn_margin)
        self.time_horizon = max(0.5, float(time_horizon))
        self.responsibility = float(responsibility)
        self.resolve_dt = max(0.10, float(resolve_dt))
        self.max_range_m = float(max_range_m)
        self._side_mem = {}

    def reset(self):
        self._side_mem.clear()

    def build_lines(self, pos_ne, vel_ne, dynamic_obs, v_nom_ne=None):
        lines = []
        pa_n = float(pos_ne[0])
        pa_e = float(pos_ne[1])
        va_n = float(vel_ne[0]) if _finite(vel_ne[0]) else 0.0
        va_e = float(vel_ne[1]) if _finite(vel_ne[1]) else 0.0
        inv_tau = 1.0 / self.time_horizon
        inv_res = 1.0 / self.resolve_dt
        active_ids = set()

        for idx, ob in enumerate(dynamic_obs):
            if isinstance(ob, dict):
                bn, be = float(ob["pn"]), float(ob["pe"])
                bvn, bve = float(ob["vn"]), float(ob["ve"])
                br = float(ob.get("r", 0.30))
                tid = ob.get("id", idx)
            else:
                bn, be, bvn, bve, br = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]), float(ob[4])
                tid = ob[5] if len(ob) > 5 else idx
            if not _finite(bn, be, bvn, bve, br):
                continue

            rel_n = bn - pa_n
            rel_e = be - pa_e
            dist_sq = rel_n * rel_n + rel_e * rel_e
            if dist_sq > self.max_range_m * self.max_range_m:
                continue
            active_ids.add(tid)

            comb_r = self.drone_radius + br + self.dyn_margin
            comb_r_sq = comb_r * comb_r
            vrel_n = va_n - bvn
            vrel_e = va_e - bve

            if dist_sq > comb_r_sq:
                wn = vrel_n - inv_tau * rel_n
                we = vrel_e - inv_tau * rel_e
                w_len_sq = wn * wn + we * we
                dot_prod = wn * rel_n + we * rel_e

                if dot_prod < 0.0 and (dot_prod * dot_prod > comb_r_sq * w_len_sq):
                    w_len = math.sqrt(max(w_len_sq, _QP_EPS))
                    uwn, uwe = wn / w_len, we / w_len
                    dx, dy = uwe, -uwn
                    mag = comb_r * inv_tau - w_len
                    un, ue = mag * uwn, mag * uwe
                else:
                    leg = math.sqrt(max(0.0, dist_sq - comb_r_sq))
                    det_pw = rel_n * we - rel_e * wn
                    prev_side = self._side_mem.get(tid, 0)
                    if abs(det_pw) < 0.12 * math.sqrt(dist_sq):
                        if prev_side != 0:
                            choose_left = (prev_side > 0)
                        elif v_nom_ne is not None and _finite(v_nom_ne[0], v_nom_ne[1]):
                            det_nom = rel_n * (float(v_nom_ne[1]) - bve) - rel_e * (float(v_nom_ne[0]) - bvn)
                            choose_left = (det_nom >= 0.0)
                        else:
                            choose_left = True
                    else:
                        choose_left = (det_pw > 0.0)
                    self._side_mem[tid] = 1 if choose_left else -1

                    inv_d2 = 1.0 / dist_sq
                    if choose_left:
                        dx = (rel_n * leg - rel_e * comb_r) * inv_d2
                        dy = (rel_n * comb_r + rel_e * leg) * inv_d2
                    else:
                        dx = -(rel_n * leg + rel_e * comb_r) * inv_d2
                        dy = -(-rel_n * comb_r + rel_e * leg) * inv_d2
                    proj = vrel_n * dx + vrel_e * dy
                    un = proj * dx - vrel_n
                    ue = proj * dy - vrel_e
            else:
                wn = vrel_n - inv_res * rel_n
                we = vrel_e - inv_res * rel_e
                w_len = math.hypot(wn, we)
                if w_len > 1e-6:
                    uwn, uwe = wn / w_len, we / w_len
                else:
                    d_now = math.hypot(rel_n, rel_e)
                    uwn, uwe = (-rel_n / d_now, -rel_e / d_now) if d_now > 1e-6 else (-1.0, 0.0)
                dx, dy = uwe, -uwn
                mag = comb_r * inv_res - w_len
                un, ue = mag * uwn, mag * uwe

            lines.append((va_n + self.responsibility * un, va_e + self.responsibility * ue, dx, dy))

        for old_id in list(self._side_mem.keys()):
            if old_id not in active_ids:
                self._side_mem.pop(old_id, None)
        return lines


class LidarBystanderTracker(object):
    """Lightweight 10 Hz 2D lidar moving-bystander detector & alpha-beta tracker (< 0.05 ms)."""

    def __init__(self, max_range_m=6.5, cluster_gap_m=0.52, max_width_m=1.15,
                 assoc_gate_m=0.75, alpha=0.65, beta=0.48, min_speed_ms=0.45,
                 min_hits=3, min_disp_m=0.22, max_miss_s=0.45):
        self.max_range_m = float(max_range_m)
        self.cluster_gap_m = float(cluster_gap_m)
        self.max_width_m = float(max_width_m)
        self.assoc_gate_m = float(assoc_gate_m)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.min_speed_ms = float(min_speed_ms)
        self.min_hits = int(min_hits)
        self.min_disp_m = float(min_disp_m)
        self.max_miss_s = float(max_miss_s)
        ang = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._cos_b = np.cos(ang).tolist()
        self._sin_b = np.sin(ang).tolist()
        self._tracks = {}
        self._next_id = 1
        self._last_t = None
        self._last_yaw = None
        self._last_mask = None

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
        self._last_t = None
        self._last_yaw = None
        self._last_mask = None

    def _cluster_scan(self, pos_ne, yaw, bins72):
        if bins72 is None or len(bins72) != OBS_NB:
            return []
        b_list = np.asarray(bins72, dtype=np.float64).tolist()
        cy = math.cos(float(yaw))
        sy = math.sin(float(yaw))
        p0_n = float(pos_ne[0])
        p0_e = float(pos_ne[1])
        max_cm = self.max_range_m * 100.0
        gap = self.cluster_gap_m
        _hypot = math.hypot
        _isfin = math.isfinite
        cos_b = self._cos_b
        sin_b = self._sin_b

        pn = [0.0] * OBS_NB
        pe = [0.0] * OBS_NB
        valid = [False] * OBS_NB
        any_v = False
        for k in range(OBS_NB):
            bv = b_list[k]
            if _isfin(bv) and 15.0 < bv < max_cm and bv < OBS_UNKNOWN - 0.5:
                rm = bv * 0.01
                ck = cos_b[k]
                sk = sin_b[k]
                pn[k] = p0_n + rm * (cy * ck - sy * sk)
                pe[k] = p0_e + rm * (sy * ck + cy * sk)
                valid[k] = True
                any_v = True
        if not any_v:
            return []

        clusters = []
        cur = []
        for k in range(OBS_NB):
            if not valid[k]:
                if cur:
                    clusters.append(cur)
                    cur = []
                continue
            if not cur:
                cur = [k]
            else:
                pk = cur[-1]
                if _hypot(pn[k] - pn[pk], pe[k] - pe[pk]) <= gap:
                    cur.append(k)
                else:
                    clusters.append(cur)
                    cur = [k]
        if cur:
            clusters.append(cur)

        if len(clusters) >= 2 and clusters[0][0] == 0 and clusters[-1][-1] == OBS_NB - 1:
            if _hypot(pn[0] - pn[OBS_NB - 1], pe[0] - pe[OBS_NB - 1]) <= gap:
                clusters[0] = clusters[-1] + clusters[0]
                clusters.pop()

        out = []
        for cl in clusters:
            n_cl = len(cl)
            if n_cl < 2:
                continue
            k0, k1 = cl[0], cl[-1]
            # Reject clusters truncated abruptly at the forward D430 FOV edges (bins 63-65 / 7-9,
            # covering both +-35 deg offline cones and +-43.5 deg live 87 deg D430 FOV): a sub-lidar
            # 0.65 m low table clipped by the D430 edge exhibits apparent centroid crawl as the drone
            # yaws past it, whereas 1.7 m humans are continuous across 360-deg lidar bins.
            if k0 in (63, 64, 65) or k1 in (7, 8, 9):
                continue
            width = _hypot(pn[k1] - pn[k0], pe[k1] - pe[k0])
            if width > self.max_width_m:
                continue
            sn = 0.0
            se = 0.0
            for bk in cl:
                sn += pn[bk]
                se += pe[bk]
            cn_arc = sn / n_cl
            ce_arc = se / n_cl
            dn_c = cn_arc - p0_n
            de_c = ce_arc - p0_e
            d_c = _hypot(dn_c, de_c)
            r_est = max(0.24, min(0.42, 0.5 * width + 0.08))
            if d_c > 0.15:
                cn = cn_arc + (dn_c / d_c) * (0.55 * r_est)
                ce = ce_arc + (de_c / d_c) * (0.55 * r_est)
            else:
                cn, ce = cn_arc, ce_arc
            out.append({"pn": cn, "pe": ce, "r": r_est, "bins": cl})
        return out

    def update(self, t, pos_ne, yaw, bins72):
        """Update tracker on a new scan; returns (confirmed_dyn_obs_list, dynamic_bin_mask_72)."""
        t_f = float(t)
        yaw_f = float(yaw)
        if not (_finite(t_f, yaw_f) and _finite(pos_ne[0], pos_ne[1])):
            return [], np.zeros(OBS_NB, dtype=np.bool_)

        # Rebase safely on backward clock jump or instantaneous yaw teleport (> 0.22 rad)
        if self._last_t is not None and t_f < self._last_t - 0.5:
            self.reset()
        if self._last_t is not None and abs(t_f - self._last_t) < 0.06:
            if not self._tracks:
                return [], None
            dyn = self.current_obstacles(t_f)
            return dyn, (self._last_mask if dyn else None)
        if self._last_yaw is not None and abs(wrap_pi(yaw_f - self._last_yaw)) > 0.22:
            self._tracks.clear()
            self._last_t = t_f
            self._last_yaw = yaw_f
            self._last_mask = None
            return [], None

        dt = (t_f - self._last_t) if (self._last_t is not None and 0.04 < (t_f - self._last_t) < 1.0) else 0.10
        self._last_t = t_f
        self._last_yaw = yaw_f

        meas = self._cluster_scan(pos_ne, yaw_f, bins72)
        if not meas and not self._tracks:
            self._last_mask = None
            return [], None

        preds = {}
        for tid, tr in self._tracks.items():
            preds[tid] = (tr["pn"] + tr["vn"] * dt, tr["pe"] + tr["ve"] * dt)

        used_meas = set()
        track_ids = sorted(self._tracks.keys(), key=lambda i: (-self._tracks[i]["hits"], i))
        for tid in track_ids:
            pr_n, pr_e = preds[tid]
            best_j = -1
            best_d = self.assoc_gate_m
            for j, m in enumerate(meas):
                if j in used_meas:
                    continue
                d = math.hypot(m["pn"] - pr_n, m["pe"] - pr_e)
                if d < best_d:
                    best_d = d
                    best_j = j
            tr = self._tracks[tid]
            if best_j >= 0:
                used_meas.add(best_j)
                m = meas[best_j]
                rn = m["pn"] - pr_n
                re = m["pe"] - pr_e
                if tr["hits"] == 1:
                    tr["vn"] = (m["pn"] - tr["pn"]) / dt
                    tr["ve"] = (m["pe"] - tr["pe"]) / dt
                    tr["pn"] = m["pn"]
                    tr["pe"] = m["pe"]
                else:
                    tr["pn"] = pr_n + self.alpha * rn
                    tr["pe"] = pr_e + self.alpha * re
                    tr["vn"] = tr["vn"] + (self.beta / dt) * rn
                    tr["ve"] = tr["ve"] + (self.beta / dt) * re
                v_sp = math.hypot(tr["vn"], tr["ve"])
                if v_sp > 3.0:
                    sc = 3.0 / v_sp
                    tr["vn"] *= sc
                    tr["ve"] *= sc
                tr["r"] = 0.7 * tr["r"] + 0.3 * m["r"]
                tr["hits"] += 1
                tr["last_seen"] = t_f
                tr["bins"] = m["bins"]
            else:
                tr["pn"], tr["pe"] = pr_n, pr_e
                tr["bins"] = ()

        for j, m in enumerate(meas):
            if j in used_meas:
                continue
            self._tracks[self._next_id] = {
                "id": self._next_id,
                "pn": m["pn"],
                "pe": m["pe"],
                "pn0": m["pn"],
                "pe0": m["pe"],
                "t0": t_f,
                "vn": 0.0,
                "ve": 0.0,
                "r": m["r"],
                "hits": 1,
                "last_seen": t_f,
                "bins": m["bins"],
            }
            self._next_id += 1

        for tid in list(self._tracks.keys()):
            if (t_f - self._tracks[tid]["last_seen"]) > self.max_miss_s:
                self._tracks.pop(tid, None)

        dyn = self.current_obstacles(t_f)
        if not dyn:
            self._last_mask = None
            return [], None
        mask = np.zeros(OBS_NB, dtype=np.bool_)
        for ob in dyn:
            tr = self._tracks.get(ob["id"])
            if tr:
                for bk in tr["bins"]:
                    mask[bk] = True
                    mask[(bk - 1) % OBS_NB] = True
                    mask[(bk + 1) % OBS_NB] = True
        self._last_mask = mask
        return dyn, mask

    def current_obstacles(self, t_now):
        out = []
        min_spd = self.min_speed_ms
        min_disp = self.min_disp_m
        min_avg_spd = 0.60 * min_spd
        min_h = self.min_hits
        for tid, tr in self._tracks.items():
            if tr["hits"] >= min_h:
                dn = tr["pn"] - tr["pn0"]
                de = tr["pe"] - tr["pe0"]
                disp = math.hypot(dn, de)
                v_sp = math.hypot(tr["vn"], tr["ve"])
                age = max(0.20, float(tr["last_seen"]) - float(tr.get("t0", tr["last_seen"])))
                # Velocity must align with net track displacement (rejects noisy static-table
                # edge jitter whose instantaneous velocity reverses sign between frames).
                aligned = (disp > 1e-6 and v_sp > 1e-6
                           and ((tr["vn"] * dn + tr["ve"] * de) / (v_sp * disp)) >= 0.65)
                if (v_sp >= min_spd
                        and disp >= min_disp
                        and (disp / age) >= min_avg_spd
                        and aligned):
                    dt_c = max(0.0, float(t_now) - tr["last_seen"])
                    out.append({
                        "id": tid,
                        "pn": tr["pn"] + tr["vn"] * dt_c,
                        "pe": tr["pe"] + tr["ve"] * dt_c,
                        "vn": tr["vn"],
                        "ve": tr["ve"],
                        "r": tr["r"],
                    })
        return out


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

        # Obstacle grid & detour state
        self.grid = None
        self._detour_path = []
        self._detour_active = False
        self._spline_cache = None
        self._orca_pause_s = 0.0
        self._last_replan_t = -1e9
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
        self._depth_seen = None
        self._depth_cone_idx = np.arange(-7, 8, dtype=np.int32) % OBS_NB  # +-35 deg D430 FOV
        self._depth_cone_ang = np.radians(np.arange(-7, 8, dtype=np.float64) * float(OBS_INC_DEG))
        self._depth_dists = np.arange(1.35, 4.45, float(self.cfg.grid_res_m) * 1.25)
        self._last_depth_seen_t = -1e9
        self._dyn_obs_now = []
        self._dyn_bin_mask = None
        self._orca_pause_s = 0.0

    def _task_goal_ned(self, task, home):
        """Resolve task (n, e) into local EKF NED metres."""
        if self.mission["frame"] == "home_ned":
            return float(home["n"]) + float(task["n"]), float(home["e"]) + float(task["e"])
        return float(task["n"]), float(task["e"])

    def _waypoints_ned_preview(self, home):
        pts = []
        if not isinstance(home, dict):
            return pts
        for t in self.tasks:
            if t["type"] == "goto":
                gn, ge = self._task_goal_ned(t, home)
                if _finite(gn, ge):
                    pts.append([round(float(gn), 3), round(float(ge), 3)])
        return pts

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
            "dynamic_obs_n": len(self._dyn_obs_now),
            "progress_pct": pct,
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
        self._task_start_t = None
        self._hold_target = None
        self._detour_path = []
        self._detour_active = False
        self._spline_cache = None
        self._orca_pause_s = 0.0
        self._blocked_since = None
        self._blocked_turn_dir = 0
        self._unknown_since = None
        self._intrusion_since = None
        self._progress_hist = []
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

    def _yaw_rate_cmd_hysteresis(self, yaw_now, yaw_target, yaw_rate_max_rads):
        """Hysteretic S1 yaw-rate command preventing +-180 deg branch-cut limit cycles while blocked."""
        if not _finite(yaw_now, yaw_target, yaw_rate_max_rads) or float(yaw_rate_max_rads) <= 0.0:
            return 0.0, 0.0
        err = wrap_pi(float(yaw_target) - float(yaw_now))
        mr = float(yaw_rate_max_rads)
        if abs(err) >= 2.35:
            if self._blocked_turn_dir == 0:
                self._blocked_turn_dir = 1 if err >= 0.0 else -1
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
            if self._last_replan_t > t + 0.05:
                self._last_replan_t = -1e9
            if self._last_depth_seen_t > t + 0.05:
                self._last_depth_seen_t = -1e9
            self._orca_pause_s = 0.0
            if self._byst_tracker is not None:
                self._byst_tracker.reset()
        for attr in ("_task_start_t", "_blocked_since", "_unknown_since", "_intrusion_since",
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

        # Initialize local occupancy grid centered on home, sized to cover all mission waypoints + margin
        if self.grid is None:
            max_ext = float(self.cfg.grid_half_m)
            for tk in self.tasks:
                if tk["type"] == "goto":
                    gn, ge = self._task_goal_ned(tk, home)
                    max_ext = max(max_ext, abs(gn - home["n"]) + 3.0, abs(ge - home["e"]) + 3.0)
            grid_cfg = PlannerConfig.from_dict(self.cfg.to_dict())
            grid_cfg.grid_half_m = min(20.0, max_ext)
            self.grid = LocalOccupancyGrid(grid_cfg, origin_ne=(home["n"], home["e"]))
            self._vel_filt.reset(vel)
            self._carrot_ne = pos_ne.copy()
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
                    carved_dyn = False
                    for ob in self._dyn_obs_now:
                        if not isinstance(ob, dict):
                            continue
                        if not _finite(ob.get("pn"), ob.get("pe"), ob.get("vn", 0.0), ob.get("ve", 0.0)):
                            continue
                        ob_pn = float(ob["pn"])
                        ob_pe = float(ob["pe"])
                        ob_vn = float(ob.get("vn", 0.0))
                        ob_ve = float(ob.get("ve", 0.0))
                        for back_s in (0.0, 0.25):
                            ci_d, cj_d = self.grid.world_to_cell(
                                ob_pn - back_s * ob_vn,
                                ob_pe - back_s * ob_ve,
                            )
                            i0, i1 = max(0, ci_d - rad_c), min(n_c, ci_d + rad_c + 1)
                            j0, j1 = max(0, cj_d - rad_c), min(n_c, cj_d + rad_c + 1)
                            if i0 < i1 and j0 < j1:
                                sub_o = self.grid.occ[i0:i1, j0:j1]
                                if np.any(sub_o >= occ_thr_f):
                                    sub_o.fill(np.float32(0.0))
                                    carved_dyn = True
                    if carved_dyn:
                        self.grid._dirty = True
                        self.grid._dirty_carve = True

        if obs.get("bins_fresh", True):
            self.grid.update_from_bins(pos_ne, yaw, bins_for_grid)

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
            tgt_yaw = math.radians(float(task["yaw_deg"])) if task.get("yaw_deg") is not None else hyaw
            yr_max = math.radians(float(task["yaw_rate_deg_s"]))
            vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
            yr_des, _ = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.35, 0.35)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.35)
            if abort_act is not None:
                return abort_act
            v_cmd, yr = self._vel_filt.step([vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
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
            yr_max = math.radians(float(task["yaw_rate_deg_s"]))
            vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.30, 0.30)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.30)
            if abort_act is not None:
                return abort_act

            dwell_list = task.get("dwell_at_deg")
            if dwell_list:
                if not self._scan_headings:
                    self._scan_headings = [wrap_pi(math.radians(a)) for a in dwell_list]
                    self._scan_idx = 0
                tgt_yaw = self._scan_headings[self._scan_idx]
                yr_des, yerr = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)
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
                    yr_des = sgn * min(yr_max, max(0.08, rem * self.cfg.yaw_kp))

            v_cmd, yr = self._vel_filt.step([vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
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
            yr_des, _ = self._yaw_rate_cmd(yaw, hyaw, yr_max)
            vxy_des = np.clip((np.array([hn, he]) - pos_ne) * self.cfg.pos_hold_kp, -0.30, 0.30)
            vxy_safe, abort_act = self._guard_stationary_task(
                t, task, pos_ne, yaw, bins, vxy_des, events, obs, speed_cap=0.30)
            if abort_act is not None:
                return abort_act
            alt_ok = abs(h - tgt_agl) <= float(task["accept_alt_m"])
            xy_ok = float(np.linalg.norm(np.array([hn, he]) - pos_ne)) <= 0.18
            if alt_ok and xy_ok:
                if self._deliver_settle_since is None:
                    self._deliver_settle_since = t
                elif (t - self._deliver_settle_since) >= float(task["settle_s"]):
                    if not self._deliver_hook_fired:
                        self._deliver_hook_fired = True
                        self._deliver_hold_since = t
                        act_name = task["action_name"]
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
            return self._pack_action(
                mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                phase=self.phase, events=events, obs=obs)

        # ---------------- GOTO TASK (OBSTACLE-AWARE) ----------------
        if ttype == "goto":
            return self._step_goto(t, dt, task, pos_ne, pos[2], yaw, h, home, bins, events, obs,
                                   bins_static=bins_for_grid)

        return self._abort_action(task, "unhandled task type %s" % ttype, events, obs)

    def _step_goto(self, t, dt, task, pos_ne, pos_d, yaw, h, home, bins, events, obs, bins_static=None):
        if bins_static is None:
            bins_static = bins
        if self.cfg.use_fast_yaw and obs.get("bins_fresh", True):
            self._update_depth_seen(t, pos_ne, yaw, bins)

        goal_ne = np.array(self._task_goal_ned(task, home), dtype=np.float64)
        tgt_agl = float(task["agl"])
        delta_goal = goal_ne - pos_ne
        dist_goal = float(np.linalg.norm(delta_goal))
        alt_err = abs(h - tgt_agl)

        # Check arrival
        yaw_ok = True
        if task["yaw_policy"] == "fixed":
            tgt_yaw_final = wrap_pi(math.radians(float(task["yaw_deg"])))
            yaw_ok = abs(wrap_pi(tgt_yaw_final - yaw)) <= math.radians(float(task["accept_yaw_deg"]))
        if dist_goal <= float(task["accept_radius_m"]) and alt_err <= float(task["accept_alt_m"]) and yaw_ok:
            events.append("reached waypoint %d/%d (err=%.2f m)" % (self.task_idx + 1, len(self.tasks), dist_goal))
            self._advance_task(t, events)
            if self.done:
                return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                         done=True, events=events, obs=obs, wp_dist_m=0.0)
            v_cmd, yr = self._vel_filt.step([0.0, 0.0, 0.0], 0.0, dt, task["accel_ms2"], task["jerk_ms3"])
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

        if direct_polar_ok and direct_grid_ok and direct_depth_ok:
            if self._detour_active:
                events.append("direct corridor clear -> resuming straight leg")
            self._detour_active = False
            self._detour_path = []
            self._spline_cache = None
            self._blocked_since = None
            self._blocked_turn_dir = 0
        else:
            # Prune reached detour nodes
            prune_r = 0.50 if self.cfg.use_ego_bspline else 0.45
            while len(self._detour_path) > 1:
                p0 = np.array(self._detour_path[0], dtype=np.float64)
                if float(np.linalg.norm(p0 - pos_ne)) < prune_r:
                    self._detour_path.pop(0)
                else:
                    break
            replan_dt = 0.30 if self._blocked_since is not None else float(self.cfg.replan_period_s)
            need_replan = ((not self._detour_path and self._blocked_since is None)
                           or ((t - self._last_replan_t) >= replan_dt))
            if not need_replan and self._detour_path:
                # Replan immediately if next detour segment became blocked by newly seen obstacle
                if not self.grid.segment_clear(pos_ne, self._detour_path[0]):
                    need_replan = True

            if need_replan:
                self._last_replan_t = t
                plan = self.grid.plan_astar(pos_ne, goal_ne, goal_tol_m=float(task["accept_radius_m"]) * 0.90)
                if plan:
                    if not self._detour_active:
                        events.append("obstacle blocking leg -> A* detour (%d nodes)" % len(plan))
                    self._detour_path = plan
                    self._detour_active = True
                    self._blocked_since = None
                    self._blocked_turn_dir = 0
                    if self._bspline_opt is not None:
                        self._spline_cache = self._bspline_opt.optimize(pos_ne, plan, self.grid)
                else:
                    self._detour_path = []
                    self._spline_cache = None
                    if self._blocked_since is None:
                        self._blocked_since = t
                        events.append("no clear A* path to waypoint -> checking deadlock")

            if not self._detour_path:
                if self._blocked_since is not None and (t - self._blocked_since) >= float(self.cfg.blocked_timeout_s):
                    return self._abort_action(
                        task, "waypoint unreachable (blocked > %.1f s)" % self.cfg.blocked_timeout_s,
                        events, obs)
                # Hold XY while actively yawing the forward D430 depth cone toward the blocked goal
                # (with +-180 deg branch-cut hysteresis) so transient phantom hits get carved cleanly.
                vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                yr_blk_max = math.radians(float(task["yaw_rate_deg_s"]))
                yr_blk_des, _ = self._yaw_rate_cmd_hysteresis(
                    yaw, math.atan2(float(goal_dir[1]), float(goal_dir[0])), yr_blk_max
                )
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, vd_des], yr_blk_des, dt,
                                                task["accel_ms2"], task["jerk_ms3"],
                                                emergency_brake=True, brake_accel=self.cfg.brake_accel_ms2)
                self.phase = "blocked"
                return self._pack_action(
                    mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                    phase="blocked", reason="waiting for clear path", events=events,
                    obs=obs, wp_dist_m=dist_goal)

        # ---- Pure-pursuit + EGO B-spline curvature-aware speed profiler ----
        speed_cap = float(task["speed_ms"])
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

        # ---- Yaw policy + FASTER depth_seen visibility-gated yaw-while-moving ----
        yr_max = math.radians(float(task["yaw_rate_deg_s"]))
        u_yaw = math.atan2(u_sub[1], u_sub[0])
        travel_yaw_err = abs(wrap_pi(u_yaw - yaw))
        if self._detour_active or task["yaw_policy"] == "face_target":
            if dist_goal > 0.25:
                if yaw_la_dir is not None and travel_yaw_err <= math.radians(28.0):
                    tgt_yaw = math.atan2(yaw_la_dir[1], yaw_la_dir[0])
                else:
                    tgt_yaw = u_yaw
            else:
                tgt_yaw = yaw
        elif task["yaw_policy"] == "fixed":
            tgt_yaw = wrap_pi(math.radians(float(task["yaw_deg"])))
        else:  # "hold"
            tgt_yaw = self._hold_target[3]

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
