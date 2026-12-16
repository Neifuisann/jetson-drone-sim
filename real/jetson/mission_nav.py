#!/usr/bin/env python3
"""Autonomous Waypoint & Task Navigation Engine for PX4 v1.18 + Jetson Offboard Executive.

Pure-Python + NumPy core (Python 3.6-safe; zero ROS 2 / MAVLink runtime imports) implementing:
  - General-purpose JSON/YAML mission schema and strict validator:
      goto, hover/dwell, yaw_scan/inspect, deliver_hover/payload_hook, rth, land
  - Smooth jerk/accel-limited trajectory generator matched to Kakute H7 PX4 v1.18 limits
    (log13: MPC_XY_VEL_MAX=1.0 m/s, MPC_ACC_HOR=1.5 m/s^2, MPC_JERK_MAX=3.5 m/s^3,
     MPC_MAN_Y_MAX=20 deg/s, MPC_Z_VEL_MAX_UP=0.7 m/s)
  - Obstacle-aware local navigation from 72x5 deg obstacle_px4 bins (360-deg lidar + D430 depth):
      rolling local 2D occupancy grid (0.15 m res) + inflated clearance A* replanning +
      string-pulling smoothing + live polar repulsion & unknown-sector inspection +
      deadlock detection -> configurable abort_policy (rth | hold | land)
  - Seamless handoff to RTH (via OffboardExecutive) carrying recorded safe outbound breadcrumbs

Why each default is what it is:
  swept_radius_m=0.40 m    Conservative T810 swept radius (rth_test.py).
  clearance_margin_m=0.50  Plans >= 0.90 m center-to-obstacle (>= 0.50 m wall clearance, above the
                           0.45 m safety target); soft halo to 1.35 m biases A* through door centers.
  grid_res_m=0.15 m        18 m x 18 m rolling grid = 121 x 121 cells -> < 2.5 ms A* on Nano CPU.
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

    for num_k, lo, hi in (
        ("speed_ms", 0.10, 1.00),
        ("accel_ms2", 0.15, 2.00),
        ("jerk_ms3", 0.30, 5.00),
        ("z_speed_ms", 0.10, 0.70),
        ("yaw_rate_deg_s", 3.0, 25.0),
        ("accept_radius_m", 0.08, 2.00),
        ("accept_alt_m", 0.05, 0.80),
        ("accept_yaw_deg", 2.0, 45.0),
        ("timeout_s", 3.0, 600.0),
    ):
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

    gf_raw = data.get("geofence") or {}
    gf = {
        "radius_m": float(gf_raw.get("radius_m", 15.0)),
        "min_agl_m": float(gf_raw.get("min_agl_m", 0.25)),
        "max_agl_m": float(gf_raw.get("max_agl_m", 3.0)),
    }
    if not (1.0 <= gf["radius_m"] <= 50.0):
        errors.append("geofence.radius_m=%.2f out of [1.0, 50.0]" % gf["radius_m"])
    if not (0.20 <= gf["min_agl_m"] < gf["max_agl_m"] <= 8.0):
        errors.append("geofence AGL bounds [%.2f, %.2f] invalid" % (gf["min_agl_m"], gf["max_agl_m"]))

    tasks_raw = data.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) == 0:
        errors.append("tasks must be a non-empty list")
        tasks_raw = []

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
            if nt["yaw_policy"] == "fixed" and "yaw_deg" not in nt:
                errors.append("task[%d] yaw_policy='fixed' requires 'yaw_deg'" % idx)
        elif ttype == "hover":
            try:
                dur = float(nt.get("duration_s", 2.0))
                if not math.isfinite(dur) or dur < 0.0:
                    errors.append("task[%d] hover duration_s invalid" % idx)
                nt["duration_s"] = dur
            except (TypeError, ValueError):
                errors.append("task[%d] hover duration_s must be numeric" % idx)
            if "agl" in nt and nt["agl"] is not None:
                nt["agl"] = float(nt["agl"])
        elif ttype == "yaw_scan":
            nt["sweep_deg"] = float(nt.get("sweep_deg", 360.0))
            nt["dwell_s"] = float(nt.get("dwell_s", 0.8))
            if "dwell_at_deg" in nt and nt["dwell_at_deg"] is not None:
                nt["dwell_at_deg"] = [float(a) for a in nt["dwell_at_deg"]]
            else:
                nt["dwell_at_deg"] = None
            if "agl" in nt and nt["agl"] is not None:
                nt["agl"] = float(nt["agl"])
        elif ttype == "deliver_hover":
            nt["duration_s"] = float(nt.get("duration_s", 3.0))
            nt["settle_s"] = float(nt.get("settle_s", 1.0))
            nt["action_name"] = str(nt.get("action_name", "deliver_hook"))
            nt["hook_params"] = dict(nt.get("hook_params") or {})
            if "agl" in nt and nt["agl"] is not None:
                nt["agl"] = float(nt["agl"])
        elif ttype == "rth":
            nt["height_m"] = float(nt.get("height_m", 1.05))
            nt["use_breadcrumbs"] = bool(nt.get("use_breadcrumbs", True))
        elif ttype == "land":
            nt["settle_s"] = float(nt.get("settle_s", 0.8))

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
        self._dirty = False

        # Precompute disk offsets for hard inflation and soft clearance halo
        self._hard_r_cells = int(math.ceil((cfg.swept_radius_m + cfg.clearance_margin_m) / self.res))
        self._soft_r_cells = int(math.ceil(cfg.soft_halo_m / self.res))
        self._hard_disk = self._make_disk(self._hard_r_cells, cfg.swept_radius_m + cfg.clearance_margin_m)
        self._soft_disk = self._make_soft_disk(
            self._soft_r_cells, cfg.swept_radius_m + cfg.clearance_margin_m, cfg.soft_halo_m)
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)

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
        b = np.asarray(bins, dtype=np.float64)
        valid = b < (OBS_UNKNOWN - 0.5)
        if not np.any(valid):
            return
        r_m = b[valid] * 0.01
        angles = float(yaw) + self._bin_angles[valid]
        ca = np.cos(angles)
        sa = np.sin(angles)
        pn, pe = float(pos_ne[0]), float(pos_ne[1])
        inv_res = 1.0 / self.res
        n_c = self.n_cells
        o0 = self.origin[0] - self.half
        o1 = self.origin[1] - self.half

        # Vectorized free-space observation & carving along known rays (step = 1.2 * res up to 6.0 m).
        # CRITICAL: side/rear bins (> 35 deg off nose) come from 2D lidar only and shoot OVER low
        # obstacles (e.g. 0.65 m tables) that forward D430 depth saw. Only carve/decay existing
        # occupancy inside the forward +-35 deg 3D depth cone; outside it only mark `seen`.
        valid_idx = np.flatnonzero(valid)
        in_depth_cone = (valid_idx <= 7) | (valid_idx >= (OBS_NB - 7))
        ray_len = np.minimum(r_m, 6.0) - self.res
        max_len = float(np.max(ray_len)) if len(ray_len) > 0 else 0.0
        dirty = False
        if max_len > self.res:
            step = self.res * 1.2
            dists = np.arange(step, max_len + 1e-6, step, dtype=np.float64)
            mask = dists[None, :] <= ray_len[:, None]
            if np.any(mask):
                rr, cc = np.nonzero(mask)
                dd = dists[cc]
                ci = np.rint((pn + ca[rr] * dd - o0) * inv_res).astype(np.int32)
                cj = np.rint((pe + sa[rr] * dd - o1) * inv_res).astype(np.int32)
                inb = (ci >= 0) & (ci < n_c) & (cj >= 0) & (cj < n_c)
                if np.any(inb):
                    ci, cj = ci[inb], cj[inb]
                    self.seen[ci, cj] = True
                    carve_m = in_depth_cone[rr[inb]]
                    if np.any(carve_m):
                        cci, ccj = ci[carve_m], cj[carve_m]
                        was_occ = self.occ[cci, ccj] >= self.cfg.occ_thresh
                        self.occ[cci, ccj] = np.maximum(0.0, self.occ[cci, ccj] - self.cfg.occ_miss_dec)
                        if np.any(was_occ & (self.occ[cci, ccj] < self.cfg.occ_thresh)):
                            dirty = True

        # Vectorized obstacle hit marking (close hits < 2.5 m latch immediately to protect against low tables)
        hits = (r_m < max_hit_m) & (r_m > 0.15)
        if np.any(hits):
            hr = r_m[hits]
            hi = np.rint((pn + ca[hits] * hr - o0) * inv_res).astype(np.int32)
            hj = np.rint((pe + sa[hits] * hr - o1) * inv_res).astype(np.int32)
            inb = (hi >= 0) & (hi < n_c) & (hj >= 0) & (hj < n_c)
            if np.any(inb):
                hi, hj, hr = hi[inb], hj[inb], hr[inb]
                self.seen[hi, hj] = True
                was_free = self.occ[hi, hj] < self.cfg.occ_thresh
                inc = np.where(hr < 2.5, max(self.cfg.occ_hit_inc, self.cfg.occ_thresh), self.cfg.occ_hit_inc)
                self.occ[hi, hj] = np.minimum(self.cfg.occ_max, self.occ[hi, hj] + inc)
                if np.any(was_free & (self.occ[hi, hj] >= self.cfg.occ_thresh)):
                    dirty = True

        if dirty:
            self._dirty = True

    def rebuild_inflation(self):
        """Recompute inflated hard obstacle mask and soft clearance halo."""
        if not self._dirty:
            return
        self._dirty = False
        occ_idx = np.argwhere(self.occ >= self.cfg.occ_thresh)
        self.blocked.fill(False)
        self.soft_pen.fill(0.0)
        if len(occ_idx) == 0:
            return
        n = self.n_cells
        oi = occ_idx[:, 0]
        oj = occ_idx[:, 1]
        for di, dj in self._hard_disk:
            ii = oi + di
            jj = oj + dj
            m = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
            self.blocked[ii[m], jj[m]] = True
        wt = float(self.cfg.soft_cost_weight)
        for di, dj, w in self._soft_disk:
            ii = oi + di
            jj = oj + dj
            m = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
            val = w * wt
            cur = self.soft_pen[ii[m], jj[m]]
            self.soft_pen[ii[m], jj[m]] = np.maximum(cur, val)

    def segment_clear(self, p0, p1):
        """Return True if straight segment p0 -> p1 in NED does not touch any inflated blocked cell."""
        self.rebuild_inflation()
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / (self.res * 0.6))))
        for s in range(1, steps + 1):
            frac = float(s) / float(steps)
            n = p0[0] + (p1[0] - p0[0]) * frac
            e = p0[1] + (p1[1] - p0[1]) * frac
            ci, cj = self.world_to_cell(n, e)
            if not self.in_bounds(ci, cj):
                continue
            if self.blocked[ci, cj]:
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

        goal_out = (float(goal_ne[0]), float(goal_ne[1]))
        if self.blocked[gi, gj]:
            # If the nominal goal cell sits slightly inside the inflated margin (e.g. EKF drift),
            # snap to the nearest unblocked cell within the task's acceptance radius so we still
            # arrive safely with full clearance.
            r_tol = max(1, int(math.ceil(float(goal_tol_m) / self.res)))
            best_g = None
            best_d = float(goal_tol_m) + 1e-6
            for di in range(-r_tol, r_tol + 1):
                for dj in range(-r_tol, r_tol + 1):
                    ni, nj = gi + di, gj + dj
                    if 0 <= ni < n and 0 <= nj < n and not self.blocked[ni, nj]:
                        wn, we = self.cell_to_world(ni, nj)
                        d = math.hypot(wn - goal_ne[0], we - goal_ne[1])
                        if d <= best_d:
                            best_d = d
                            best_g = (ni, nj, wn, we)
            if best_g is None:
                return None
            gi, gj = best_g[0], best_g[1]
            goal_out = (best_g[2], best_g[3])

        # If drone drifted slightly inside inflated margin, escape from nearest free neighbor
        start_cell = (si, sj)
        if self.blocked[si, sj]:
            best_c = None
            best_d = 1e9
            for r in range(1, 5):
                for di in range(-r, r + 1):
                    for dj in range(-r, r + 1):
                        ni, nj = si + di, sj + dj
                        if 0 <= ni < n and 0 <= nj < n and not self.blocked[ni, nj]:
                            d = math.hypot(ni - gi, nj - gj)
                            if d < best_d:
                                best_d = d
                                best_c = (ni, nj)
                if best_c is not None:
                    break
            if best_c is None:
                return None
            start_cell = best_c

        if start_cell == (gi, gj):
            return [(float(goal_ne[0]), float(goal_ne[1]))]

        blocked = self.blocked
        soft = self.soft_pen
        seen = self.seen
        unk_cost = float(self.cfg.unknown_cell_cost)
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
        )

        def heur(ci, cj):
            di = abs(ci - gi)
            dj = abs(cj - gj)
            return (di + dj) + (1.41421356 - 2.0) * min(di, dj)

        g_score = {start_cell: 0.0}
        came_from = {}
        heap = [(heur(start_cell[0], start_cell[1]), 0.0, start_cell)]
        closed = set()
        expansions = 0

        found = False
        while heap and expansions < max_expansions:
            _, cur_g, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            closed.add(cur)
            if cur == (gi, gj):
                found = True
                break
            expansions += 1
            ci, cj = cur
            for di, dj, step_c in neighbors:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < n and 0 <= nj < n):
                    continue
                if blocked[ni, nj]:
                    continue
                # Prevent corner-cutting diagonally between two blocked cells
                if di != 0 and dj != 0 and (blocked[ci + di, cj] or blocked[ci, cj + dj]):
                    continue
                nxt = (ni, nj)
                if nxt in closed:
                    continue
                cell_pen = float(soft[ni, nj]) + (0.0 if seen[ni, nj] else (unk_cost - 1.0))
                ng = cur_g + step_c * (1.0 + cell_pen)
                if ng < g_score.get(nxt, 1e18):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    heapq.heappush(heap, (ng + heur(ni, nj), ng, nxt))

        if not found:
            return None

        # Reconstruct path in world coords
        cells = []
        cur = (gi, gj)
        while cur != start_cell:
            cells.append(cur)
            cur = came_from[cur]
        cells.append(start_cell)
        cells.reverse()
        raw_pts = [self.cell_to_world(ci, cj) for ci, cj in cells]
        raw_pts[-1] = goal_out

        # String-pulling (greedy line-of-sight shortcutting) for smooth, non-zigzag detours
        if len(raw_pts) <= 2:
            return raw_pts[1:] if len(raw_pts) == 2 else raw_pts
        smoothed = [raw_pts[0]]
        idx = 0
        while idx < len(raw_pts) - 1:
            far = len(raw_pts) - 1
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
        dt = max(0.01, min(float(dt), 0.2))
        vd = np.asarray(v_des, dtype=np.float64)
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
        self._last_replan_t = -1e9
        self._blocked_since = None
        self._unknown_since = None
        self._progress_hist = []  # [(t, dist_to_goal)]

        # Smooth trajectory state
        self._vel_filt = SmoothVelocityFilter()
        self._carrot_ne = None
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)

    def _task_goal_ned(self, task, home):
        """Resolve task (n, e) into local EKF NED metres."""
        if self.mission["frame"] == "home_ned":
            return float(home["n"]) + float(task["n"]), float(home["e"]) + float(task["e"])
        return float(task["n"]), float(task["e"])

    def _waypoints_ned_preview(self, home):
        pts = []
        for t in self.tasks:
            if t["type"] == "goto":
                pts.append([round(v, 3) for v in self._task_goal_ned(t, home)])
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
    ):
        total = max(1, len(self.tasks))
        pct = int(round(100.0 * min(self.task_idx, total) / float(total)))
        cur_type = self.tasks[self.task_idx]["type"] if self.task_idx < len(self.tasks) else "done"
        home = obs["home"] if obs is not None else {"n": 0.0, "e": 0.0}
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
            meta={
                "mission_id": self.mission["id"],
                "mission_name": self.mission["name"],
                "task_idx": min(self.task_idx, len(self.tasks)),
                "task_count": len(self.tasks),
                "task_type": cur_type,
                "wp_dist_m": round(float(wp_dist_m), 3) if wp_dist_m is not None else None,
                "detour_active": bool(self._detour_active),
                "progress_pct": pct,
                "waypoints_ned": self._waypoints_ned_preview(home),
            },
        )

    def _advance_task(self, t, events):
        self.task_idx += 1
        self._task_start_t = None
        self._hold_target = None
        self._detour_path = []
        self._detour_active = False
        self._blocked_since = None
        self._unknown_since = None
        self._progress_hist = []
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
        angles = yaw + self._bin_angles
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        along = dirs.dot(dir_ne)
        # Check cone around heading direction (wider when closer)
        half_corridor = self.cfg.swept_radius_m + self.cfg.clearance_margin_m
        clear_m = np.where(b >= OBS_UNKNOWN - 0.5, 0.0, b * 0.01)
        check_dist = min(float(dist_to_goal) + 0.3, 4.5)
        for k in np.flatnonzero(along > 0.25):
            r = clear_m[k]
            if r <= 0.0:
                # Unknown directly ahead blocks straight flight until inspected
                if along[k] > 0.92:
                    return False
                continue
            if r < check_dist:
                perp = r * math.sqrt(max(0.0, 1.0 - float(along[k]) ** 2))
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
        nearest_k = int(np.argmin(clear_m))
        nearest_m = float(clear_m[nearest_k])
        if nearest_m < self.cfg.reactive_soft_m:
            # Push away only if opposite side has room
            away = -dirs[nearest_k]
            opp_k = (nearest_k + OBS_NB // 2) % OBS_NB
            if clear_m[opp_k] > self.cfg.reactive_hard_m + 0.15:
                pen = (self.cfg.reactive_soft_m - nearest_m) / max(0.05, self.cfg.reactive_soft_m - self.cfg.reactive_hard_m)
                mag = min(self.cfg.max_repulse_ms, self.cfg.repulse_gain * max(0.0, pen))
                v_out += away * mag
            if nearest_m < self.cfg.reactive_hard_m:
                emerg = True

        # 2. Unknown sector directly ahead -> pause & let yaw inspect
        sp = float(np.linalg.norm(v_out))
        if sp > 1e-4:
            v_hat = v_out / sp
            along = dirs.dot(v_hat)
            if np.any((b >= OBS_UNKNOWN - 0.5) & (along > 0.92)):
                v_out[:] = 0.0
                unk_block = True
                return v_out, True, True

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

    def _alt_vel(self, h_now, agl_target, z_speed):
        """Return NED vd (positive DOWN, negative UP) to track target AGL smoothly."""
        err_up = float(agl_target) - float(h_now)  # positive means climb -> negative vd
        vd = -self.cfg.alt_kp * err_up
        return max(-float(z_speed), min(float(z_speed), vd))

    def _yaw_rate_cmd(self, yaw_now, yaw_target, yaw_rate_max_rads):
        err = wrap_pi(float(yaw_target) - float(yaw_now))
        yr = self.cfg.yaw_kp * err
        return max(-yaw_rate_max_rads, min(yaw_rate_max_rads, yr)), err

    def step_exec(self, obs):
        """Main 20 Hz controller step matching OffboardExecutive contract."""
        t = float(obs["t"])
        dt = float(obs.get("dt", 0.05))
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

        if not (_finite(pos[0], pos[1], pos[2], yaw, h) and home.get("valid")):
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
        if obs.get("bins_fresh", True):
            self.grid.update_from_bins(pos_ne, yaw, bins)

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
                request_rth=True, events=events, obs=obs)

        # ---------------- LAND TASK ----------------
        if ttype == "land":
            self.phase = "land_settle"
            if elapsed < float(task["settle_s"]):
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, 0.0], 0.0, dt,
                                                task["accel_ms2"], task["jerk_ms3"])
                return self._pack_action(mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2],
                                         yaw_rate=yr, phase=self.phase, events=events, obs=obs)
            self.phase = "land"
            events.append("mission requesting Auto.Land")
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
            v_cmd, yr = self._vel_filt.step([vxy_des[0], vxy_des[1], vd_des], yr_des, dt,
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
                rem = abs(sweep_rad) - abs(self._scan_accum_rad)
                if rem <= math.radians(float(task["accept_yaw_deg"])):
                    yr_des = 0.0
                    self._advance_task(t, events)
                    if self.done:
                        return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                                 done=True, events=events, obs=obs)
                else:
                    yr_des = sgn * min(yr_max, max(0.08, rem * self.cfg.yaw_kp))

            v_cmd, yr = self._vel_filt.step([vxy_des[0], vxy_des[1], vd_des], yr_des, dt,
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

            v_cmd, yr = self._vel_filt.step([vxy_des[0], vxy_des[1], vd_des], yr_des, dt,
                                            task["accel_ms2"], task["jerk_ms3"])
            return self._pack_action(
                mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                phase=self.phase, events=events, obs=obs)

        # ---------------- GOTO TASK (OBSTACLE-AWARE) ----------------
        if ttype == "goto":
            return self._step_goto(t, dt, task, pos_ne, pos[2], yaw, h, home, bins, events, obs)

        return self._abort_action(task, "unhandled task type %s" % ttype, events, obs)

    def _step_goto(self, t, dt, task, pos_ne, pos_d, yaw, h, home, bins, events, obs):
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

        # Track progress for deadlock detection
        self._progress_hist.append((t, dist_goal))
        win = float(self.cfg.deadlock_window_s)
        while len(self._progress_hist) > 2 and (t - self._progress_hist[0][0]) > win:
            self._progress_hist.pop(0)

        # Decide direct flight vs local A* detour
        goal_dir = delta_goal / max(dist_goal, 1e-6)
        direct_polar_ok = self._polar_corridor_clear(yaw, bins, goal_dir, dist_goal)
        direct_grid_ok = self.grid.segment_clear(pos_ne, goal_ne)

        if direct_polar_ok and direct_grid_ok:
            if self._detour_active:
                events.append("direct corridor clear -> resuming straight leg")
            self._detour_active = False
            self._detour_path = []
            self._blocked_since = None
            sub_target = goal_ne
        else:
            # Prune reached detour nodes
            while len(self._detour_path) > 1:
                p0 = np.array(self._detour_path[0], dtype=np.float64)
                if float(np.linalg.norm(p0 - pos_ne)) < 0.45:
                    self._detour_path.pop(0)
                else:
                    break
            replan_dt = 1.0 if self._blocked_since is not None else float(self.cfg.replan_period_s)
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
                else:
                    self._detour_path = []
                    if self._blocked_since is None:
                        self._blocked_since = t
                        events.append("no clear A* path to waypoint -> checking deadlock")

            if not self._detour_path:
                if self._blocked_since is not None and (t - self._blocked_since) >= float(self.cfg.blocked_timeout_s):
                    return self._abort_action(
                        task, "waypoint unreachable (blocked > %.1f s)" % self.cfg.blocked_timeout_s,
                        events, obs)
                # Hold while blocked waiting for clearance or timeout
                vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, vd_des], 0.0, dt,
                                                task["accel_ms2"], task["jerk_ms3"],
                                                emergency_brake=True, brake_accel=self.cfg.brake_accel_ms2)
                self.phase = "blocked"
                return self._pack_action(
                    mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                    phase="blocked", reason="waiting for clear path", events=events,
                    obs=obs, wp_dist_m=dist_goal)

            sub_target = np.array(self._detour_path[0], dtype=np.float64)

        # Pick smooth lookahead point along segment to sub_target
        d_sub = sub_target - pos_ne
        dist_sub = float(np.linalg.norm(d_sub))
        if dist_sub > 1e-5:
            u_sub = d_sub / dist_sub
        else:
            u_sub = goal_dir

        # Desired braking-limited speed (brake smoothly into final goal, keep gentle corner speed at detour nodes)
        speed_cap = float(task["speed_ms"])
        if self._detour_active:
            speed_cap = min(speed_cap, 0.55)
        dist_for_stop = dist_goal if (not self._detour_active or len(self._detour_path) <= 1) else max(dist_sub, 0.75)
        v_stop = math.sqrt(2.0 * float(task["accel_ms2"]) * max(0.0, dist_for_stop))
        sp_des = min(speed_cap, v_stop)
        vxy_des = u_sub * sp_des

        # Optional learned residual guidance hook (bounded & filtered by safety shields below)
        if self.residual_guidance is not None:
            try:
                dv = self.residual_guidance(obs, vxy_des, delta_goal)
                if dv is not None and len(dv) == 2 and _finite(dv[0], dv[1]):
                    vxy_des = vxy_des + np.asarray(dv, dtype=np.float64)
            except Exception:  # noqa: BLE001
                pass

        # Yaw policy (face active travel vector when detouring so D430 depth sees ahead!)
        yr_max = math.radians(float(task["yaw_rate_deg_s"]))
        if self._detour_active or task["yaw_policy"] == "face_target":
            if dist_sub > 0.20:
                tgt_yaw = math.atan2(u_sub[1], u_sub[0])
            else:
                tgt_yaw = yaw
        elif task["yaw_policy"] == "fixed":
            tgt_yaw = wrap_pi(math.radians(float(task["yaw_deg"])))
        else:  # "hold"
            tgt_yaw = self._hold_target[3]

        yr_des, yaw_err = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)
        # Rotate toward path before accelerating so forward +-40 deg D430 depth cone inspects first
        if (self._detour_active or task["yaw_policy"] == "face_target") and dist_goal > 0.35:
            if abs(yaw_err) > math.radians(float(self.cfg.yaw_before_move_deg)):
                vxy_des = np.zeros(2, dtype=np.float64)
                self.phase = "yaw_align"
            else:
                self.phase = "detour" if self._detour_active else "goto"
        else:
            self.phase = "detour" if self._detour_active else "goto"

        # Apply live polar safety guard (kinematic braking + tangential clearance + unknown sector stop)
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

        # Deadlock check (pause/reset progress window while rotating in place during yaw_align!)
        if self.phase == "yaw_align":
            self._progress_hist = [(t, dist_goal)]
        elif (len(self._progress_hist) >= 4
                and (t - self._progress_hist[0][0]) >= float(self.cfg.deadlock_window_s) * 0.95):
            best_earlier = self._progress_hist[0][1]
            if (best_earlier - dist_goal) < float(self.cfg.deadlock_min_progress_m) and (
                self._detour_active or emerg_brake or float(np.linalg.norm(vxy_safe)) < 0.08
            ):
                return self._abort_action(
                    task, "navigation deadlock (progress %.2f m in %.1f s)" % (
                        best_earlier - dist_goal, t - self._progress_hist[0][0]),
                    events, obs)

        vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
        v_cmd, yr = self._vel_filt.step(
            [vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
            task["accel_ms2"], task["jerk_ms3"],
            emergency_brake=emerg_brake, brake_accel=self.cfg.brake_accel_ms2,
        )

        # Output mode: pos_vel_ned on clean unobstructed legs if configured, else vel_ned
        use_pos_vel = (self.cfg.setpoint_mode == "pos_vel_ned" and not self._detour_active and not emerg_brake)
        if use_pos_vel:
            self._carrot_ne = self._carrot_ne + v_cmd[:2] * dt
            # Clamp carrot lead so it never winds up behind obstacles or wind
            lead = self._carrot_ne - pos_ne
            ln = float(np.linalg.norm(lead))
            if ln > self.cfg.max_carrot_lead_m:
                self._carrot_ne = pos_ne + lead * (self.cfg.max_carrot_lead_m / ln)
            pd_sp = float(home["d"]) - (tgt_agl - float(home["h_ground"]))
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
