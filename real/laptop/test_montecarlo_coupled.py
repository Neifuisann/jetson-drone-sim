#!/usr/bin/env python3
"""220-trial Wave-4 coupled closed-loop 2D/3D kinematic + EKF-surrogate Monte-Carlo stress fuzzer.

Couples ALL hardened production autonomy classes (Wave 2 + Wave 4 Phase B) together in one loop:
  - PositionSupervisor (2D Vector CUSUM + 3-Mode Bayesian IMM FDI) + AutoMap (Dual-Tier
    Polar-Envelope BnB match & raw-EKF online extend) + eval_land_state (real/jetson/pos_supervisor.py)
  - GridMap / Dual-Mode GM+Cauchy ICP + Zhang ICRA 2016 remap / BnBPyramid wide search /
    level_scan                                                          (real/loopclose/scan_loc.py)
  - BellyVel                                                            (real/jetson/belly_vel.py)
  - ObstacleFilter + lidar_bins + merge                                 (real/jetson/obstacle_px4.py)
  - DualImuHealthMonitor + ImuStatusSample                              (real/jetson/imu_health.py)
  - OffboardExecutive                                                   (real/jetson/offboard_exec.py)
  - MissionNav (EgoBsplineOptimizer + CbfQpSafetyFilter + OrcaDynamicFilter +
    LidarBystanderTracker)                                              (real/jetson/mission_nav.py)
  - Return (+-180 deg yaw branch-cut & detour-exit hysteresis)          (real/jetson/rth.py)
  - SafetyShield (exact 2D braking-aware CBF-QP) + DepthObstacleMemory  (real/jetson/rl_policy_np.py)

Run:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -W error::ResourceWarning \
      -m unittest -v real/laptop/test_montecarlo_coupled.py

Why these defaults:
  220 deterministic seeds (0..219) execute in < 15 s total by sharing 4 prebuilt realistic
  GridMap environments (hall_pilasters, parallel_corridor, rth_obstacle_room, frontier_wing)
  plus 2 read-only saved .npz candidate maps across a 2-worker fork pool (read-only copy-on-write
  maps, deterministic per-seed RNG `default_rng(10000 + seed)`), using 72-beam vectorized 2D
  ray-segment + physical moving-bystander cylinder intersections at 8 Hz supervisor rate
  (dt = 0.125 s), while executing real GM/Cauchy ICP, BnBPyramid search, AutoMap run_match /
  record_fix / run_extend, Vector CUSUM + 3-Mode IMM FDI, BellyVel geometry, ObstacleFilter,
  DualImuHealthMonitor, OffboardExecutive, MissionNav (EGO B-spline + CBF-QP + ORCA + bystander
  tracker), Return (+-180 deg branch-cut hysteresis), and RL CBF-QP SafetyShield + DepthObstacleMemory.
"""
import json
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import unittest
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _d in (JETSON_DIR, LOOPCLOSE_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import belly_vel as bv_mod  # noqa: E402
import imu_health as ih  # noqa: E402
import mission_nav as mn  # noqa: E402
import obstacle_px4 as op  # noqa: E402
import offboard_exec as oe  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import rl_policy_np as rlp  # noqa: E402
import rth as rth_mod  # noqa: E402
import scan_loc as sl  # noqa: E402

BELLY_CALIB_PATH = os.path.join(JETSON_DIR, "belly_calib.json")
NAN = float("nan")
INF = float("inf")

# Precomputed 72-bin FRD -> 32-bin forward depth mapping (matches GeneralNavController)
_K_IDX_72_TO_D32 = np.round(((-np.degrees(rlp.DEPTH_AZ)) % 360.0) / 5.0).astype(np.int32) % 72

# Fault flags tracked across all 220 seeds for coverage verification (16 Wave-2 + 5 Wave-4)
ALL_FAULTS = (
    "white_floor_alias",
    "wind_cg_trim",
    "corridor_r2_r3",
    "yaw_spin_353_blinks",
    "bystander_slide",
    "clock_jump_back",
    "clock_jump_fwd",
    "nan_inf_packets",
    "total_sensor_outage",
    "rapid_rearm",
    "ekf_xy_reset",
    "inverted_crash_170",
    "notag_rth_obs_lowbat",
    "pilot_override",
    "pilot_override_landing",
    "automap_extend",
    # Wave-4 Phase C fault classes
    "vio_runaway_imm_m2",
    "wide_relock_bnb",
    "automap_match_bnb",
    "mission_nav_ego_orca",
    "rth_180_branch_cut",
)

# Fork-inherited read-only worker context (avoids pickling GridMaps across workers)
_FORK_CTX = {}


# ---------------------------------------------------------------------------
# Fast vectorized geometry, raycasting, and synthetic sensor helpers
# ---------------------------------------------------------------------------

def _rect_segs(x0, x1, y0, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def _build_grid_from_segs(segs, poses=None, res=0.05, min_hits=2):
    chunks = []
    for (x1, y1, x2, y2) in segs:
        length = math.hypot(x2 - x1, y2 - y1)
        n = max(3, int(math.ceil(length / (res * 0.5))) + 1)
        chunks.append(np.column_stack([np.linspace(x1, x2, n), np.linspace(y1, y2, n)]))
    pts = np.repeat(np.vstack(chunks), max(min_hits, 2) + 1, axis=0)
    g = sl.GridMap.build(pts, res=res, min_hits=min_hits)
    g.extra = {"rmax": np.array(11.5)}
    if poses is not None:
        g.extra["poses"] = np.asarray(poses, dtype=np.float64)
    sl._thick_wall_tables(g)
    return g


def _make_ray_cache(n_rays=72):
    ang = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    return ang, np.cos(ang), np.sin(ang), 2.0 * math.pi / n_rays


_RAY_ANG, _RAY_CA, _RAY_SA, _RAY_DA = _make_ray_cache(72)


def _raycast_vec(segs_arr, pose, rmax=11.5, rng=None, noise_std=0.008):
    """Vectorized 2D ray-segment intersection: segs_arr (S, 4) -> (ranges, angle_min, angle_inc)."""
    px, py, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = math.cos(yaw), math.sin(yaw)
    dx = c * _RAY_CA - s * _RAY_SA
    dy = s * _RAY_CA + c * _RAY_SA

    x1 = segs_arr[:, 0:1]
    y1 = segs_arr[:, 1:2]
    sx = segs_arr[:, 2:3] - x1
    sy = segs_arr[:, 3:4] - y1
    rx = x1 - px
    ry = y1 - py

    den = dx[None, :] * sy - dy[None, :] * sx
    valid_d = np.abs(den) > 1e-9
    safe_den = np.where(valid_d, den, 1.0)
    t = (rx * sy - ry * sx) / safe_den
    u = (rx * dy[None, :] - ry * dx[None, :]) / safe_den
    hit = valid_d & (t > 0.20) & (t < rmax) & (u >= 0.0) & (u <= 1.0)
    t_hit = np.where(hit, t, np.inf)
    best = np.min(t_hit, axis=0)
    if rng is not None and noise_std > 0.0:
        fin = np.isfinite(best)
        if fin.any():
            best[fin] += rng.normal(0.0, noise_std, int(fin.sum()))
    return best, 0.0, _RAY_DA


def _inject_bystander(ranges, az_rad, dist_m, half_width_rad=0.22):
    """Inject a walking bystander obstacle arc into raw lidar ranges."""
    out = ranges.copy()
    d_ang = np.abs(np.arctan2(np.sin(_RAY_ANG - az_rad), np.cos(_RAY_ANG - az_rad)))
    mask = d_ang <= half_width_rad
    out[mask] = np.minimum(out[mask], float(dist_m))
    return out


def _inject_bystander_cyl(ranges, xt_ned, yt_ned, yaw_ned, bn_ned, be_ned, r_b=0.28):
    """Exact vectorized ray-circle intersection of a physical walking bystander cylinder in NED."""
    dn = float(bn_ned) - float(xt_ned)
    de = float(be_ned) - float(yt_ned)
    cy, sy = math.cos(float(yaw_ned)), math.sin(float(yaw_ned))
    # Body-FLU coordinates matching _RAY_ANG (CCW from forward)
    bx = cy * dn + sy * de
    by = -(-sy * dn + cy * de)
    proj = bx * _RAY_CA + by * _RAY_SA
    perp2 = bx * bx + by * by - proj * proj
    r2 = float(r_b) * float(r_b)
    hit = (proj > 0.0) & (perp2 < r2)
    if not np.any(hit):
        return ranges
    out = ranges.copy()
    t_cyl = proj[hit] - np.sqrt(np.maximum(0.0, r2 - perp2[hit]))
    valid = t_cyl > 0.20
    if np.any(valid):
        idx = np.flatnonzero(hit)[valid]
        out[idx] = np.minimum(out[idx], t_cyl[valid])
    return out


def _bins72_to_depth32_m(bins72_cm):
    """Derive 32-bin forward +-40 deg depth metre proxy from 72x5 deg obstacle_px4 cm bins."""
    b_arr = np.asarray(bins72_cm, dtype=np.float32).ravel()
    if b_arr.size != 72:
        return np.full(rlp.N_DEPTH, np.inf, dtype=np.float32)
    b_m = np.where(np.isfinite(b_arr) & (b_arr > 10.0) & (b_arr < 65000.0), b_arr * 0.01, np.inf)
    db = np.minimum(b_m[_K_IDX_72_TO_D32], rlp.DEPTH_MAX)
    return np.where(db >= rlp.DEPTH_MAX, np.inf, db).astype(np.float32)


def _synth_belly_packet(calib, t_capture, dt, v_body_frd, gyro_frd, hagl, nin, rng, noise_px=0.25):
    """Exact inverse of BellyVel.on_frame() camera model -> belly_flow.py UDP packet dict."""
    v = np.asarray(v_body_frd[:2], dtype=np.float64)
    w = np.asarray(gyro_frd, dtype=np.float64)
    h = max(0.15, float(hagl))
    vcam = v + w[2] * calib["lever"]
    trans = calib["Q"].dot(vcam * calib["k"] * dt / h)
    dxy = trans + calib["Ag"].dot(w[:2] * dt)
    if rng is not None and noise_px > 0.0:
        dxy = dxy + rng.normal(0.0, noise_px / 244.46, size=2)
    return {
        "t": float(t_capture),
        "dt": float(dt),
        "dx": float(dxy[0]),
        "dy": float(dxy[1]),
        "nin": int(nin),
    }


def _build_world_library():
    """Prebuild 4 realistic 2D indoor worlds once for all 220 Monte-Carlo trials."""
    worlds = {}

    # 0. Hall with periodic pilasters (rank=3 transitions + alias traps)
    segs_hp = _rect_segs(-4.0, 12.0, -3.0, 3.0)
    for px in (1.5, 4.0, 6.5, 9.0):
        segs_hp.append((px, -3.0, px, -2.1))
        segs_hp.append((px, 3.0, px, 2.1))
    segs_hp.append((-1.5, 1.4, -1.5, 3.0))
    worlds["hall_pilasters"] = {
        "segs": np.asarray(segs_hp, dtype=np.float64),
        "gmap": _build_grid_from_segs(segs_hp, poses=np.array([[0.0, 0.0, 0.0, 0.0]])),
        "x_lim": (-2.2, 9.5),
        "y_lim": (-1.4, 1.4),
    }

    # 1. Long parallel-wall corridor (rank=2 middle, rank=3 ends)
    segs_pc = _rect_segs(-3.5, 18.0, -1.7, 1.7)
    segs_pc.append((-1.2, -1.7, -1.2, -0.9))
    segs_pc.append((15.5, 0.9, 15.5, 1.7))
    worlds["parallel_corridor"] = {
        "segs": np.asarray(segs_pc, dtype=np.float64),
        "gmap": _build_grid_from_segs(segs_pc, poses=np.array([[0.0, 0.0, 0.0, 0.0]])),
        "x_lim": (-1.5, 13.5),
        "y_lim": (-0.6, 0.6),
    }

    # 2. Indoor room with central obstacle pillar/table for no-AprilTag RTH & EGO B-spline detour
    segs_rth = _rect_segs(-4.5, 9.5, -4.5, 4.5)
    segs_rth += _rect_segs(2.3, 3.3, -0.5, 0.5)
    segs_rth.append((-2.0, -4.5, -2.0, -3.2))
    worlds["rth_obstacle_room"] = {
        "segs": np.asarray(segs_rth, dtype=np.float64),
        "gmap": _build_grid_from_segs(segs_rth, poses=np.array([[0.0, 0.0, 0.0, 0.0]])),
        "x_lim": (-2.5, 7.5),
        "y_lim": (-2.5, 2.5),
    }

    # 3. Base room + unmapped East frontier wing for AutoMap online extension
    segs_base = _rect_segs(-3.0, 3.0, -2.5, 2.5) + [(0.5, 0.5, 0.5, 2.5)]
    segs_ext = [
        (-3.0, -2.5, 3.0, -2.5), (3.0, -2.5, 3.0, -1.5), (3.0, -1.5, 7.5, -1.5),
        (7.5, -1.5, 7.5, 1.5), (7.5, 1.5, 3.0, 1.5), (3.0, 1.5, 3.0, 2.5),
        (3.0, 2.5, -3.0, 2.5), (-3.0, 2.5, -3.0, -2.5), (0.5, 0.5, 0.5, 2.5),
        (4.5, -1.5, 4.5, -1.1), (4.5, 1.5, 4.5, 1.1),
    ]
    worlds["frontier_wing"] = {
        "segs": np.asarray(segs_ext, dtype=np.float64),
        "gmap": _build_grid_from_segs(segs_base, poses=np.array([[0.0, 0.0, 0.0, 0.0]])),
        "x_lim": (-1.5, 5.5),
        "y_lim": (-0.8, 0.8),
    }

    return worlds


def _load_belly_calib():
    with open(BELLY_CALIB_PATH) as fp:
        c = json.load(fp)
    return {
        "k": float(c["k"]),
        "Ag": np.asarray(c["Ag"], dtype=np.float64),
        "Q": np.asarray(c["Q"], dtype=np.float64),
        "lever": np.asarray(c["lever_wz"], dtype=np.float64),
    }


class _SimpleMissionCtrl(object):
    """Minimal pure-Python outbound mission controller for OffboardExecutive coupling."""

    def __init__(self, target_n=4.0, target_e=0.8, target_h=1.15, speed=0.55):
        self.target_n = float(target_n)
        self.target_e = float(target_e)
        self.target_h = float(target_h)
        self.speed = float(speed)
        self.cancelled = False

    def step_exec(self, obs):
        if obs.get("pilot_override"):
            self.cancelled = True
            return oe.make_action(mode="cancel", phase="cancel", reason="pilot_override")
        pos = obs["pos_ned"]
        h = obs["h"]
        dn = self.target_n - pos[0]
        de = self.target_e - pos[1]
        dist = math.hypot(dn, de)
        if dist < 0.25:
            return oe.make_action(mode="vel_ned", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                                  phase="hover", reason="at_target")
        sc = min(self.speed, max(0.15, 0.7 * dist)) / max(dist, 1e-6)
        vd = max(-0.20, min(0.20, h - self.target_h)) if math.isfinite(h) else 0.0
        return oe.make_action(mode="vel_ned", vn=dn * sc, ve=de * sc, vd=vd, yaw_rate=0.0,
                              phase="cruise", reason="outbound")


def _make_wave4_mission_nav(world_name, x_hi, seed):
    """Build a realistic Wave-4 MissionNav (EGO B-spline + CBF-QP + ORCA + BystanderTracker)."""
    if world_name == "rth_obstacle_room":
        tasks = [
            {"type": "goto", "n": 5.4, "e": 0.15, "agl": 1.12, "speed_ms": 0.75},
            {"type": "hover", "duration_s": 0.8},
            {"type": "rth", "height_m": 1.10, "use_breadcrumbs": True},
        ]
    elif world_name == "parallel_corridor":
        tasks = [
            {"type": "goto", "n": min(x_hi - 1.5, 6.0), "e": 0.0, "agl": 1.10, "speed_ms": 0.70},
            {"type": "rth", "height_m": 1.10, "use_breadcrumbs": True},
        ]
    else:
        tasks = [
            {"type": "goto", "n": min(x_hi - 1.2, 4.5), "e": 0.25, "agl": 1.10, "speed_ms": 0.68},
            {"type": "hover", "duration_s": 0.6},
        ]
    sp_mode = "pos_vel_ned" if (seed % 4 == 0) else "vel_ned"
    cfg = mn.PlannerConfig(
        setpoint_mode=sp_mode,
        use_ego_bspline=True,
        use_cbf_guard=True,
        use_fast_yaw=True,
        use_dynamic_orca=True,
    )
    return mn.MissionNav(
        {"id": "mc_w4_%d" % seed, "name": "MC Wave4", "frame": "home_ned", "tasks": tasks},
        planner_cfg=cfg,
    )


# ---------------------------------------------------------------------------
# Strict invariant verification helpers (called EVERY tick of EVERY trial)
# ---------------------------------------------------------------------------

def _assert_all_finite_tree(obj, label, ctx):
    """Fast recursive NaN/Inf check matching json.dumps(..., allow_nan=False) on every tick."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError("[%s] INV-1 non-finite float in %s: %r" % (ctx, label, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, float):
                if not math.isfinite(v):
                    raise AssertionError("[%s] INV-1 non-finite %s[%r]=%r" % (ctx, label, k, v))
            elif isinstance(v, (dict, list, tuple)):
                _assert_all_finite_tree(v, "%s.%s" % (label, k), ctx)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if isinstance(v, float):
                if not math.isfinite(v):
                    raise AssertionError("[%s] INV-1 non-finite %s[%d]=%r" % (ctx, label, i, v))
            elif isinstance(v, (dict, list, tuple)):
                _assert_all_finite_tree(v, "%s[%d]" % (label, i), ctx)


def _assert_strict_json(obj, label, ctx):
    try:
        json.dumps(obj, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise AssertionError("[%s] INV-1 %s JSON non-finite/unserializable: %s" % (ctx, label, exc))


def _assert_imm_valid(sup, ctx):
    """Wave-4 INV-1/INV-3: Vector CUSUM + 3-Mode IMM posteriors must stay normalized & finite."""
    mu = sup.imm_mu
    if len(mu) != 3 or not all(math.isfinite(float(m)) for m in mu):
        raise AssertionError("[%s] INV-1 non-finite IMM imm_mu=%r" % (ctx, mu))
    if any(float(m) < -1e-6 or float(m) > 1.0 + 1e-6 for m in mu):
        raise AssertionError("[%s] INV-1 out-of-range IMM imm_mu=%r" % (ctx, mu))
    if abs(sum(float(m) for m in mu) - 1.0) > 1e-4:
        raise AssertionError("[%s] INV-1 unnormalized IMM sum(imm_mu)=%.6f (%r)" % (ctx, sum(mu), mu))
    if not (math.isfinite(float(sup._vc_gx)) and math.isfinite(float(sup._vc_gy))):
        raise AssertionError("[%s] INV-1 non-finite Vector CUSUM state=(%r, %r)" % (ctx, sup._vc_gx, sup._vc_gy))


def _assert_icp_fix_valid(fx, ctx):
    if fx is None:
        return
    if not all(math.isfinite(float(v)) for v in fx["pose"]):
        raise AssertionError("[%s] INV-1 non-finite ICP pose=%r" % (ctx, fx["pose"]))
    if not (math.isfinite(float(fx["inl"])) and 0.0 <= float(fx["inl"]) <= 1.0001):
        raise AssertionError("[%s] INV-1 invalid ICP inl=%r" % (ctx, fx["inl"]))
    cov = fx.get("cov")
    if cov is not None and not np.all(np.isfinite(cov)):
        raise AssertionError("[%s] INV-1 non-finite ICP cov" % ctx)
    for k in ("lam", "u_perp", "lxy"):
        val = fx.get(k)
        if val is not None and not np.all(np.isfinite(val)):
            raise AssertionError("[%s] INV-1 non-finite ICP %s=%r" % (ctx, k, val))


def _assert_ev_pose_valid(out, sup, prev_out, prev_t, jumped_clock, xy_reset_this_tick, ctx):
    if out is None:
        return
    if out.get("reset_counter") != 0:
        raise AssertionError("[%s] INV-2 reset_counter=%r != 0" % (ctx, out.get("reset_counter")))

    for key in ("t", "stamp", "pos_std", "yaw_std", "corr_m", "innov_m", "ref_yaw", "pub_yaw"):
        val = out.get(key)
        if val is None or not math.isfinite(float(val)):
            raise AssertionError("[%s] INV-1 non-finite EV pose field %s=%r" % (ctx, key, val))
    for key in ("pos", "pos_var", "q", "ori_var", "ref_xy", "ekf_xy"):
        arr = out.get(key)
        if arr is None or not all(math.isfinite(float(v)) for v in arr):
            raise AssertionError("[%s] INV-1 non-finite EV pose array %s=%r" % (ctx, key, arr))
    if any(float(v) <= 0.0 for v in out["pos_var"]) or any(float(v) <= 0.0 for v in out["ori_var"]):
        raise AssertionError("[%s] INV-1 non-positive variance pos_var=%r ori_var=%r" % (
            ctx, out["pos_var"], out["ori_var"]))
    qn = math.sqrt(sum(float(v) * float(v) for v in out["q"]))
    if not (0.98 <= qn <= 1.02):
        raise AssertionError("[%s] INV-1 non-unit EV quaternion norm=%.4f q=%r" % (ctx, qn, out["q"]))

    src = out["source"]
    if src in ("lidar", "lidar_r2", "vio") and out["corr_m"] > 0.02:
        rx = out["ref_xy"][0] - out["ekf_xy"][0]
        ry = out["ref_xy"][1] - out["ekf_xy"][1]
        if rx * rx + ry * ry > 1e-4:
            px = out["pos"][0] - out["ekf_xy"][0]
            py = out["pos"][1] - out["ekf_xy"][1]
            dot_pr = px * rx + py * ry
            if dot_pr < -1e-5:
                raise AssertionError(
                    "[%s] INV-3 wrong-sign pinning src=%s hover=%s corr_m=%.3f dot_pr=%.5f"
                    % (ctx, src, out["hover_hold"], out["corr_m"], dot_pr)
                )

    max_lead_ok = sup.land_max_lead if src in ("land", "holdover") else sup.max_lead
    if out["innov_m"] > max_lead_ok + 1e-4:
        raise AssertionError(
            "[%s] INV-3 innov_m=%.4f > max_lead=%.4f (src=%s)" % (ctx, out["innov_m"], max_lead_ok, src)
        )
    if out["corr_m"] > 12.0:
        raise AssertionError("[%s] INV-3 unbounded corr_m=%.3f (src=%s)" % (ctx, out["corr_m"], src))

    if (prev_out is not None and not jumped_clock and not xy_reset_this_tick
            and prev_t is not None):
        dt = float(out["t"]) - float(prev_t)
        if 0.005 <= dt <= 0.35:
            e_now = (out["pos"][0] - out["ekf_xy"][0], out["pos"][1] - out["ekf_xy"][1])
            e_prev = (prev_out["pos"][0] - prev_out["ekf_xy"][0], prev_out["pos"][1] - prev_out["ekf_xy"][1])
            en = math.hypot(e_now[0], e_now[1])
            ep = math.hypot(e_prev[0], e_prev[1])
            de = math.hypot(e_now[0] - e_prev[0], e_now[1] - e_prev[1])
            if src == prev_out["source"] and src in ("lidar", "lidar_r2", "vio") and en > ep + 1e-4:
                v_lim = sup.v_nudge_max if src != "vio" else min(sup.v_nudge_max, 0.25)
                if de > v_lim * dt + 0.015:
                    raise AssertionError(
                        "[%s] INV-3 slew violation src=%s de=%.4f > %.4f (dt=%.3f, v_lim=%.2f)"
                        % (ctx, src, de, v_lim * dt, dt, v_lim)
                    )
            if prev_out["source"] == "land" and src == "holdover":
                if abs(ep - en) > 0.068:
                    raise AssertionError(
                        "[%s] INV-3 land->holdover snap |ep-en|=%.4f > 0.068 m" % (ctx, abs(ep - en))
                    )


def _assert_ev_vel_valid(bv, label, ctx):
    if bv is None:
        return
    vel, var = bv
    if len(vel) != 3 or len(var) != 3:
        raise AssertionError("[%s] INV-1 bad %s shape vel=%r var=%r" % (ctx, label, vel, var))
    if not (all(math.isfinite(float(v)) for v in vel) and all(math.isfinite(float(v)) for v in var)):
        raise AssertionError("[%s] INV-1 non-finite %s vel=%r var=%r" % (ctx, label, vel, var))
    if any(float(v) <= 0.0 for v in var):
        raise AssertionError("[%s] INV-1 non-positive %s var=%r" % (ctx, label, var))


def _assert_obs_bins_valid(bins, ctx):
    if bins is None or len(bins) != op.NB:
        raise AssertionError("[%s] INV-1 bad obstacle bins len=%r" % (ctx, None if bins is None else len(bins)))
    arr = np.asarray(bins)
    if not np.all(np.isfinite(arr)):
        raise AssertionError("[%s] INV-1 non-finite obstacle bins" % ctx)
    if int(np.min(arr)) < 0 or int(np.max(arr)) > op.UNKNOWN:
        raise AssertionError("[%s] INV-1 obstacle bin out of uint16 range [%d, %d]" % (
            ctx, int(np.min(arr)), int(np.max(arr))))


def _assert_transport_valid(tr, prev_sp_n, prev_cmd_n, ctx):
    for sp in tr.setpoints[prev_sp_n:]:
        if not math.isfinite(sp["t"]):
            raise AssertionError("[%s] INV-1 non-finite setpoint t=%r" % (ctx, sp["t"]))
        for k in ("pos_ned", "vel_ned", "acc_ned"):
            v = sp[k]
            if v is not None and not all(math.isfinite(float(x)) for x in v):
                raise AssertionError("[%s] INV-1 non-finite setpoint %s=%r" % (ctx, k, v))
        for k in ("yaw", "yawspeed"):
            v = sp[k]
            if v is not None and not math.isfinite(float(v)):
                raise AssertionError("[%s] INV-1 non-finite setpoint %s=%r" % (ctx, k, v))
    for cmd in tr.commands[prev_cmd_n:]:
        if int(cmd["command"]) == oe.CMD_COMPONENT_ARM_DISARM:
            raise AssertionError("[%s] INV-4 forbidden ARM/DISARM command emitted!" % ctx)
        if not math.isfinite(cmd["t"]) or not all(math.isfinite(float(x)) for x in cmd["params"]):
            raise AssertionError("[%s] INV-1 non-finite vehicle_command=%r" % (ctx, cmd))


def _assert_rl_shield_valid(sv, near_r, room, vmax, depth_mem, ctx):
    if sv is None or len(sv) != 2 or not all(math.isfinite(float(x)) for x in sv):
        raise AssertionError("[%s] INV-1 non-finite RL SafetyShield vel=%r" % (ctx, sv))
    if not (math.isfinite(float(near_r)) and math.isfinite(float(room)) and float(room) >= -1e-6):
        raise AssertionError("[%s] INV-1 invalid RL SafetyShield near_r=%r room=%r" % (ctx, near_r, room))
    spd = math.hypot(float(sv[0]), float(sv[1]))
    if spd > float(vmax) + 1e-4:
        raise AssertionError("[%s] INV-3 RL SafetyShield speed %.4f > vmax %.4f" % (ctx, spd, vmax))
    if depth_mem.count < 0 or depth_mem.count > depth_mem.max_cells:
        raise AssertionError("[%s] INV-3 DepthObstacleMemory unbounded count=%d > %d" % (
            ctx, depth_mem.count, depth_mem.max_cells))
    if depth_mem.count > 0:
        c = depth_mem.count
        if not (np.all(np.isfinite(depth_mem._n[:c])) and np.all(np.isfinite(depth_mem._e[:c]))
                and np.all(np.isfinite(depth_mem._t[:c]))):
            raise AssertionError("[%s] INV-1 non-finite DepthObstacleMemory cell coordinates/timestamps" % ctx)


def _assert_mission_nav_state_valid(mnav, ctx):
    if mnav is None or not isinstance(mnav, mn.MissionNav):
        return
    if not (np.all(np.isfinite(mnav._vel_filt.v)) and math.isfinite(float(mnav._vel_filt.yaw_rate))):
        raise AssertionError("[%s] INV-1 non-finite MissionNav SmoothVelocityFilter state" % ctx)
    if len(mnav._progress_hist) > 250:
        raise AssertionError("[%s] INV-3 unbounded MissionNav._progress_hist len=%d" % (ctx, len(mnav._progress_hist)))
    if mnav._byst_tracker is not None:
        trks = mnav._byst_tracker._tracks
        if len(trks) > 40:
            raise AssertionError("[%s] INV-3 unbounded LidarBystanderTracker._tracks len=%d" % (ctx, len(trks)))
        for tid, tr in trks.items():
            if not all(math.isfinite(float(tr[k])) for k in ("pn", "pe", "vn", "ve", "r", "last_seen")):
                raise AssertionError("[%s] INV-1 non-finite LidarBystanderTracker track %s=%r" % (ctx, tid, tr))


# ---------------------------------------------------------------------------
# Coupled Closed-Loop Monte-Carlo Trial Runner
# ---------------------------------------------------------------------------

def _pick_trial_profile(seed, rng):
    """Stratified + randomized fault selection guaranteeing >= 20 trials per fault across 220 seeds."""
    faults = set()
    faults.add("wind_cg_trim")

    if seed % 4 == 0 or rng.random() < 0.35:
        faults.add("white_floor_alias")
    if seed % 4 == 1 or rng.random() < 0.40:
        faults.add("corridor_r2_r3")
    if seed % 4 == 2 or rng.random() < 0.38:
        faults.add("yaw_spin_353_blinks")
    if seed % 5 == 0 or rng.random() < 0.35:
        faults.add("bystander_slide")
    if seed % 6 == 0 or rng.random() < 0.25:
        faults.add("clock_jump_back")
    if seed % 6 == 1 or rng.random() < 0.22:
        faults.add("clock_jump_fwd")
    if seed % 5 == 1 or rng.random() < 0.35:
        faults.add("nan_inf_packets")
    if seed % 5 == 2 or rng.random() < 0.30:
        faults.add("total_sensor_outage")
    if seed % 6 == 2 or rng.random() < 0.25:
        faults.add("rapid_rearm")
    if seed % 5 == 3 or rng.random() < 0.32:
        faults.add("ekf_xy_reset")
    if seed % 7 == 0 or rng.random() < 0.18:
        faults.add("inverted_crash_170")
    if seed % 3 == 0 or rng.random() < 0.45:
        faults.add("notag_rth_obs_lowbat")
    if seed % 5 == 4 or rng.random() < 0.32:
        faults.add("pilot_override")
    if seed % 6 == 3 or rng.random() < 0.22:
        faults.add("pilot_override_landing")
        faults.add("notag_rth_obs_lowbat")
    if seed % 10 == 0:
        faults.add("automap_extend")

    # Wave-4 Phase C fault classes (stratified >= 20 trials each)
    if seed % 7 == 1 or rng.random() < 0.16:
        faults.add("vio_runaway_imm_m2")
    if seed % 8 == 2 or rng.random() < 0.15:
        faults.add("wide_relock_bnb")
    if seed % 11 == 0:
        faults.add("automap_match_bnb")
    if seed % 3 == 1 or rng.random() < 0.28:
        faults.add("mission_nav_ego_orca")
    if seed % 9 == 4 or rng.random() < 0.14:
        faults.add("rth_180_branch_cut")
        faults.add("notag_rth_obs_lowbat")

    if "automap_extend" in faults:
        world_name = "frontier_wing"
    elif "automap_match_bnb" in faults:
        # Cycle across 2 saved maps + 1 different room to test BOTH same-room locks & 0% false locks
        world_name = ("hall_pilasters", "rth_obstacle_room", "parallel_corridor")[(seed // 11) % 3]
    elif "mission_nav_ego_orca" in faults and rng.random() < 0.55:
        world_name = "rth_obstacle_room"
    elif "corridor_r2_r3" in faults and rng.random() < 0.65:
        world_name = "parallel_corridor"
    elif "notag_rth_obs_lowbat" in faults and rng.random() < 0.55:
        world_name = "rth_obstacle_room"
    else:
        world_name = ("hall_pilasters", "parallel_corridor", "rth_obstacle_room", "frontier_wing")[int(rng.integers(0, 4))]

    return world_name, faults


def run_coupled_trial(seed, world_lib, belly_calib, temp_root, cand_dir):
    """Run one complete seeded closed-loop coupled trial across ALL Wave-2 + Wave-4 subsystems."""
    rng = np.random.default_rng(10000 + int(seed))
    world_name, faults = _pick_trial_profile(seed, rng)
    world = world_lib[world_name]
    segs_arr = world["segs"]
    gmap = world["gmap"]
    x_lo, x_hi = world["x_lim"]
    y_lo, y_hi = world["y_lim"]

    # Instantiate ALL REAL hardened Wave-2 + Wave-4 production classes
    sup = ps.PositionSupervisor(
        rate_hz=8.0,
        lidar_stale_s=1.2,
        lidar_drop_grace_s=0.35,
        holdover_s=2.5,
        holdover_vel_s=9.0,
        ekf_phys_err_thr=0.38,
        drag_cd=0.15,
        vio_vel_fallback=True,
    )
    belly = bv_mod.BellyVel(BELLY_CALIB_PATH, flag_path=None, enabled=True, log_path=None)
    obs_filt = op.ObstacleFilter(max_cm=800, alpha=0.50, hold_s=0.35, release_cms=300.0)
    imu_mon = ih.DualImuHealthMonitor()
    tr = oe.MockTransport()
    exec_cfg = oe.ExecConfig(
        dry_run=False,
        prestream_s=0.5,
        mode_ack_timeout_s=1.0,
        land_mode_timeout_s=1.2,
        bat_debounce_s=0.8,
        vio_drop_timeout_s=3.0,
        min_entry_agl_m=0.40,
        geofence_radius_m=15.0,
    )
    ex = oe.OffboardExecutive(config=exec_cfg, transport=tr)
    rl_shield = rlp.SafetyShield(mode="cbf_qp")
    depth_mem = rlp.DepthObstacleMemory(ttl_s=10.0, max_cells=128)

    am_dir = None
    if "automap_extend" in faults:
        am_dir = os.path.join(temp_root, "am_%d" % seed)
        os.makedirs(am_dir, exist_ok=True)
        am_path = os.path.join(am_dir, "base.npz")
    else:
        am_path = "/dev/null/unused_auto_map.npz"
    auto_map = ps.AutoMap(
        mode="auto",
        map_dir=am_dir or "",
        extend_period_s=1.5,
        extend_min_scans=4,
        extend_min_novel_pts=20,
        extend_min_hits=3,
        max_occ=8000,
    )
    auto_map.status = "matched"
    auto_map.active_map_path = am_path
    auto_map.active_map = "base.npz"
    auto_map.map_to_ekf_hint = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # Optional Dual-Tier Polar-Envelope + BnBPyramid AutoMap matcher (read-only candidate .npz dir)
    am_matcher = None
    am_match_done = False
    if "automap_match_bnb" in faults and cand_dir:
        am_matcher = ps.AutoMap(
            mode="auto",
            map_dir=cand_dir,
            probe_scans=3,
            probe_dt=0.25,
            min_agree=2,
        )

    dt = 0.125
    n_ticks = int(rng.integers(88, 102))
    t0 = float(rng.uniform(600.0, 900.0))

    wind_tilt_rad = math.radians(float(rng.uniform(0.0, 10.0)))
    wind_dir = float(rng.uniform(-math.pi, math.pi))
    cg_roll_rad = math.radians(float(rng.uniform(-3.5, 3.5)))
    cg_pitch_rad = math.radians(float(rng.uniform(-3.5, 3.5)))

    alias_t0 = float(rng.uniform(2.0, 4.5))
    alias_dur = float(rng.uniform(1.8, 3.5))
    vio_run_t0 = float(rng.uniform(2.5, 4.8))
    vio_run_dur = float(rng.uniform(1.8, 3.0))
    vio_run_vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.75))
    vio_run_vy = float(rng.uniform(-0.35, 0.35))
    spin_t0 = float(rng.uniform(2.5, 5.0))
    spin_deg = float(rng.uniform(260.0, 390.0))
    spin_rate = math.radians(float(rng.uniform(42.0, 62.0))) * (1.0 if rng.random() < 0.7 else -1.0)
    spin_dur = abs(math.radians(spin_deg) / spin_rate)
    bystander_t0 = float(rng.uniform(1.8, 5.2))
    bystander_dur = float(rng.uniform(2.4, 4.2))
    byst_n0 = float(rng.uniform(1.8, 3.2))
    byst_e0 = float(rng.choice([-1.4, 1.4]))
    byst_vn = float(rng.uniform(-0.35, 0.15))
    byst_ve = (-1.0 if byst_e0 > 0.0 else 1.0) * float(rng.uniform(0.75, 1.15))
    outage_t0 = float(rng.uniform(3.0, 5.5))
    outage_dur = float(rng.uniform(1.0, 10.0))
    clock_back_tick = int(rng.integers(25, n_ticks - 25))
    clock_back_delta = -float(rng.uniform(1.5, 500.0))
    clock_fwd_tick = int(rng.integers(30, n_ticks - 20))
    clock_fwd_delta = float(rng.uniform(2.0, 50.0))
    nan_ticks = set(int(x) for x in rng.integers(10, n_ticks - 8, size=4)) if "nan_inf_packets" in faults else set()
    xy_rst_tick = int(rng.integers(25, n_ticks - 25))
    bnb_relock_tick = int(rng.integers(20, n_ticks - 20))
    rearm_tick0 = int(rng.integers(8, 22))
    crash_tick = int(rng.integers(n_ticks - 24, n_ticks - 10))
    ov_tick = int(rng.integers(32, n_ticks - 18))
    ov_kind = int(rng.integers(0, 5))

    xt, yt, zt = 0.0, 0.0, -1.15
    vxt, vyt, vzt = 0.0, 0.0, 0.0
    yawt = float(rng.uniform(-0.25, 0.25))
    xe, ye, ze = xt, yt, zt
    vxe, vye, vze = 0.0, 0.0, 0.0
    yawe = yawt
    xv_err, yv_err = 0.0, 0.0
    xy_rst_cnt = vxy_rst_cnt = hdg_rst_cnt = z_rst_cnt = 0

    armed = True
    landed = False
    nav_state = oe.NAV_POSCTL
    bat_v = 15.8
    icm_clips_cum = 0
    land_st = {"airborne": False, "parked": False, "hold_prev": False, "crashed": False}

    offboard_started = False
    rth_requested = False
    rth_180_seeded = False
    pilot_ov_done = False
    landing_ov_done = False
    low_h_notag_ticks = 0
    rth_low_droop_injected = False
    automap_extended = False
    active_mnav = None

    entering_wall_s = 0.0
    landing_pre_ack_wall_s = 0.0
    last_live_belly_el = -1e9
    prev_rth_turn_dir = 0
    prev_rth_phase = ""

    clock_off = 0.0
    prev_out = None
    prev_out_t = None
    last_search_t = -1e9
    stats = {
        "ev_pubs": 0,
        "belly_outs": 0,
        "vio_vel_outs": 0,
        "imu_steps": 0,
        "obs_steps": 0,
        "exec_steps": 0,
        "slid_rejected": 0,
        "automap_ext_ok": 0,
        "pilot_ov_verified": 0,
        "crash_latched": False,
        "rth_active_ticks": 0,
        # Wave-4 telemetry
        "gm_icp_calls": 0,
        "bnb_searches": 0,
        "automap_match_ok": 0,
        "automap_match_rej": 0,
        "imm_m1_ticks": 0,
        "imm_m2_events": 0,
        "mission_nav_steps": 0,
        "bspline_detours": 0,
        "orca_dyn_tracks": 0,
        "rl_shield_steps": 0,
        "rth_180_hyst_ticks": 0,
    }

    imu_mon.set_flight_state(False, True, t0 - 0.5)
    for pre_i in range(3):
        tp = t0 - 0.4 + 0.1 * pre_i
        imu_mon.update_imu(0, ih.ImuStatusSample(
            timestamp_s=tp, accel_raw_rate_hz=7915.0, accel_vibration_metric=0.12,
            mean_accel=(0.0, 0.0, -9.81), mean_gyro=(-0.002, 0.009, -0.004),
            var_accel=(0.1, 0.1, 0.1), var_gyro=(1e-4, 1e-4, 1e-4), temperature_gyro=38.0,
        ))
        imu_mon.update_imu(1, ih.ImuStatusSample(
            timestamp_s=tp - 0.01, accel_raw_rate_hz=401.0, accel_vibration_metric=0.04,
            mean_accel=(0.0, 0.0, -9.81), mean_gyro=(0.0, 0.0, 0.0),
            var_accel=(0.05, 0.05, 0.05), var_gyro=(1e-4, 1e-4, 1e-4), temperature_gyro=36.0,
        ))
    imu_mon.set_flight_state(True, False, t0)

    ex.update_status(t0 - 0.1, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
    ex.update_land_detected(t0 - 0.1, landed=True, ground_contact=True)
    ex.update_local_position(t0 - 0.1, 0.0, 0.0, -0.20, 0.0, 0.0, 0.0, yawt,
                             dist_bottom=0.20, dist_bottom_valid=True)
    ex.update_status(t0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
    ex.update_land_detected(t0, landed=False, ground_contact=False)

    try:
        for k in range(n_ticks):
            el = k * dt
            jumped_clock = False
            if "clock_jump_back" in faults and k == clock_back_tick:
                clock_off += clock_back_delta
                jumped_clock = True
            if "clock_jump_fwd" in faults and k == clock_fwd_tick:
                clock_off += clock_fwd_delta
                jumped_clock = True
            t = t0 + el + clock_off
            ctx = "seed=%d k=%d el=%.2fs t=%.1f world=%s" % (seed, k, el, t, world_name)

            # ---- 1. Rapid arm/disarm/re-arm cycle ----
            rearm_active = ("rapid_rearm" in faults and rearm_tick0 <= k < rearm_tick0 + 10)
            if rearm_active:
                phase_r = (k - rearm_tick0) % 4
                armed = phase_r in (2, 3)
                landed = phase_r in (0, 1, 2)
                zt = -0.18 if landed else -0.60
                nav_state = oe.NAV_POSCTL
            elif not ("inverted_crash_170" in faults and k >= crash_tick):
                armed = True
                if ex.state == oe.STATE_LANDING and nav_state == oe.NAV_AUTO_LAND:
                    zt = min(-0.15, zt + 0.16 * dt)
                    landed = (-zt <= 0.20)
                else:
                    landed = False

            # ---- 2. Inverted crash (170 deg tilt + ceiling rangefinder) ----
            crashed_now = ("inverted_crash_170" in faults and k >= crash_tick)
            if crashed_now:
                roll_t = math.radians(float(rng.uniform(162.0, 176.0)))
                pitch_t = math.radians(float(rng.uniform(-8.0, 8.0)))
                wz_t = 0.0
                vxt = vyt = vzt = 0.0
                zt = -0.10
                hagl_meas = float(rng.uniform(1.8, 3.2))
                hagl_valid = True
            else:
                if ex.state in (oe.STATE_ACTIVE_MISSION, oe.STATE_ACTIVE_RTH) and tr.setpoints:
                    last_sp = tr.setpoints[-1]
                    vn_cmd, ve_cmd, vd_cmd = last_sp["vel_ned"] or (0.0, 0.0, 0.0)
                    yr_cmd = last_sp["yawspeed"] if last_sp["yawspeed"] is not None else 0.0
                    ax_cmd = max(-2.0, min(2.0, 3.0 * (vn_cmd - vxt)))
                    ay_cmd = max(-2.0, min(2.0, 3.0 * (ve_cmd - vyt)))
                    vzt = max(-0.5, min(0.5, vd_cmd))
                    zt = max(-2.8, min(-0.15, zt + vzt * dt))
                    rth_inst = getattr(ex.rth_ctrl, "rth", ex.rth_ctrl)
                    if ("notag_rth_obs_lowbat" in faults and not rth_low_droop_injected
                            and rth_inst is not None
                            and getattr(rth_inst, "phase", "") in ("acquire", "descend")
                            and not getattr(rth_inst, "last_pad_locked", False)):
                        zt = -0.42
                        rth_low_droop_injected = True
                else:
                    if el < 1.5:
                        tx_d, ty_d = 0.0, 0.0
                    elif "automap_extend" in faults:
                        tx_d = min(x_hi - 0.5, 0.65 * (el - 1.5))
                        ty_d = 0.0
                    elif "corridor_r2_r3" in faults:
                        tx_d = min(x_hi - 0.5, max(x_lo + 0.5, 0.85 * (el - 1.5)))
                        ty_d = 0.0
                    else:
                        tx_d = max(x_lo + 0.8, min(x_hi - 0.8, 3.2 * math.sin(0.35 * (el - 1.5))))
                        ty_d = max(y_lo + 0.8, min(y_hi - 0.8, 0.8 * math.cos(0.40 * (el - 1.5))))
                    if "yaw_spin_353_blinks" in faults and spin_t0 <= el < spin_t0 + spin_dur:
                        yr_cmd = spin_rate
                        tx_d, ty_d = xt, yt
                    else:
                        yr_cmd = 0.0
                    ax_cmd = max(-1.8, min(1.8, 1.4 * (tx_d - xt) - 2.2 * vxt))
                    ay_cmd = max(-1.8, min(1.8, 1.4 * (ty_d - yt) - 2.2 * vyt))
                    vzt = 0.0

                cy, sy = math.cos(yawt), math.sin(yawt)
                ax_w = 9.81 * math.tan(wind_tilt_rad) * math.cos(wind_dir)
                ay_w = 9.81 * math.tan(wind_tilt_rad) * math.sin(wind_dir)
                pitch_t = max(-0.45, min(0.45, math.atan2(-(cy * (ax_cmd + ax_w) + sy * (ay_cmd + ay_w)), 9.81) + cg_pitch_rad))
                roll_t = max(-0.45, min(0.45, math.atan2(-sy * (ax_cmd + ax_w) + cy * (ay_cmd + ay_w), 9.81) + cg_roll_rad))
                vxt = max(-1.8, min(1.8, vxt + (ax_cmd - 0.15 * vxt) * dt))
                vyt = max(-1.8, min(1.8, vyt + (ay_cmd - 0.15 * vyt) * dt))
                xt = max(x_lo, min(x_hi, xt + vxt * dt))
                yt = max(y_lo, min(y_hi, yt + vyt * dt))
                yawt = ps.wrap_pi(yawt + yr_cmd * dt)
                wz_t = yr_cmd
                hagl_meas = max(0.14, -zt)
                hagl_valid = True

            # ---- 3. EKF Surrogate Kinematics + MTF-01 Aliasing + XY Reset ----
            alias_on = ("white_floor_alias" in faults and alias_t0 <= el < alias_t0 + alias_dur and not crashed_now)
            vio_run_on = ("vio_runaway_imm_m2" in faults and vio_run_t0 <= el < vio_run_t0 + vio_run_dur
                          and not crashed_now and not alias_on)
            xy_reset_this_tick = ("ekf_xy_reset" in faults and k == xy_rst_tick)
            if xy_reset_this_tick:
                xy_rst_cnt = (xy_rst_cnt + 1) & 0xFF
                vxy_rst_cnt = (vxy_rst_cnt + int(rng.integers(0, 2))) & 0xFF
                hdg_rst_cnt = (hdg_rst_cnt + int(rng.integers(0, 2))) & 0xFF
                z_rst_cnt = (z_rst_cnt + int(rng.integers(0, 2))) & 0xFF
                xe += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.65))
                ye += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.25))
                yawe = ps.wrap_pi(yawe + float(rng.uniform(-0.18, 0.18)))
            elif alias_on:
                vxe += (2.4 * (0.95 - vxe)) * dt
                vye += (1.6 * (vyt - vye)) * dt
            else:
                vxe += 3.0 * (vxt + 0.015 * math.sin(0.2 * el) - vxe) * dt
                vye += 3.0 * (vyt + 0.015 * math.cos(0.2 * el) - vye) * dt
            vze = vzt
            xe += vxe * dt
            ye += vye * dt
            ze = zt
            yawe = ps.wrap_pi(yawe + (wz_t + math.radians(0.04)) * dt)
            q_wxyz = ps.quat_from_rpy_wxyz(roll_t, pitch_t, yawe)
            R_nb = np.array(ps.mat_from_quat(q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]))
            v_body_true = R_nb.T.dot(np.array([vxt, vyt, vzt]))

            # ---- 4. NaN / Inf Sensor Packet Bursts ----
            if k in nan_ticks:
                sup.on_ekf_att(t, (NAN, 0.0, 0.0, 1.0))
                sup.on_ekf_att(t, (0.0, 0.0, 0.0, 0.0))
                sup.on_ekf_gyro(t, NAN, INF)
                sup.on_ekf_lpos(t, NAN, INF, -1.0, NAN, NAN, NAN, hagl=NAN, hagl_valid=True, xy_valid=True)
                sup.on_rc(t, NAN, INF, 0.0)
                sup.on_vio_pose(t, (NAN, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), [NAN] * 36, t, prealigned_ned=True)
                sup.on_lidar_fix(t, (NAN, INF, 0.0), 3, NAN, 50, now=t, u_perp=(NAN, 0.0))
                belly.on_att(t, (NAN, 0.0, 0.0, 0.0))
                belly.on_gyro(t, NAN, INF, -INF)
                belly.on_lpos(t, NAN, 0.0, 0.0, NAN, True)
                belly.on_frame({"t": t, "dt": INF, "dx": NAN, "dy": INF, "nin": None})
                belly.on_frame({"t": NAN, "dt": 0.067, "dx": 0.0, "dy": 0.0, "nin": 50})
                bad_bins = obs_filt.update(np.array([NAN, INF, -5.0] + [op.UNKNOWN] * 69), NAN, t)
                _assert_obs_bins_valid(bad_bins, ctx + " nan_burst")
                imu_mon.update_imu(0, ih.ImuStatusSample(
                    timestamp_s=t, accel_raw_rate_hz=7915.0, accel_vibration_metric=NAN,
                    mean_accel=(NAN, INF, -9.81), mean_gyro=(NAN, 0.0, INF),
                    var_accel=(INF, -1.0, NAN), var_gyro=(NAN, 0.0, 0.0), temperature_gyro=NAN,
                ))
                imu_mon.update_highrate_accel(t, NAN, INF, -INF)
                ex.update_battery(t, NAN, NAN, cell_count=4, current_a=INF)
                ex.update_esc(t, [NAN, INF, 45.0, -999.0])
                ex.update_vio(t, NAN, lag_ms=INF, source="vio")
                ex.update_rth_perception(mapped=(NAN, INF), pad_fix=None, t=t)
                ex.update_obstacles(t, [NAN, INF, -10.0] + [op.UNKNOWN] * 69)
                # Adversarial non-finite timestamp & feature count probes (MC-BUG-1, MC-BUG-3)
                sup.on_features("slam", NAN, t)
                out_nan = sup.step(NAN)
                _assert_ev_pose_valid(out_nan, sup, None, None, True, False, ctx + " sup.step(NAN)")
                _assert_imm_valid(sup, ctx + " sup.step(NAN)")
                ex.update_local_position(NAN, xe, ye, ze, vxe, vye, vze, yawe)
                if not math.isfinite(ex._lpos["t"]):
                    raise AssertionError("[%s] INV-1 OffboardExecutive._lpos['t'] poisoned to %r" % (ctx, ex._lpos["t"]))
                st_nan = ex.step(NAN)
                _assert_strict_json(st_nan, "OffboardExecutive.step(NAN)", ctx)
                # Wave-4 NaN/Inf probes on GM ICP + RL SafetyShield
                sl.icp(gmap, np.array([[NAN, INF]] * 20), (NAN, 0.0, 0.0), kernel="gm", zhang_remap=True)
                sv_n, nr_n, rm_n, _ = rl_shield.filter_vel(
                    [NAN, INF], np.full(rlp.N_DEPTH, NAN), np.full(rlp.N_LIDAR, -INF), vmax=1.0
                )
                _assert_rl_shield_valid(sv_n, nr_n, rm_n, 1.0, depth_mem, ctx + " rl_shield_nan")

            # ---- 5. Nominal EKF / Gyro / RC Feed to Supervisor & BellyVel ----
            sup.on_ekf_att(t, q_wxyz)
            sup.on_ekf_gyro(t, wz_t * dt, wz_t)
            sup.on_ekf_lpos(
                t, xe, ye, ze, vxe, vye, vze,
                hagl=hagl_meas, hagl_valid=hagl_valid, xy_valid=True,
                xy_rst=xy_rst_cnt, vxy_rst=vxy_rst_cnt, hdg_rst=hdg_rst_cnt,
            )
            hover_calm_rc = (math.hypot(vxt, vyt) < 0.12 and ex.state not in (oe.STATE_ACTIVE_MISSION, oe.STATE_ACTIVE_RTH))
            sup.on_rc(t, 0.0 if hover_calm_rc else 0.25, 0.0, 0.0, 0.0)

            belly.on_att(t, q_wxyz)
            belly.on_gyro(t, 0.0, 0.0, wz_t)
            belly.on_lpos(t, vxe, vye, vze, hagl_meas, hagl_valid)

            # ---- 6. Sensor Outage / Belly Camera Frames / VIO (+ IMM M2 Runaway) / Lidar ----
            total_out = ("total_sensor_outage" in faults and outage_t0 <= el < outage_t0 + outage_dur)
            in_yaw_spin = ("yaw_spin_353_blinks" in faults and spin_t0 <= el < spin_t0 + spin_dur)

            if not total_out and not crashed_now:
                if alias_on:
                    belly.on_frame({"t": t, "dt": 0.10, "dx": NAN, "dy": NAN, "nin": 0})
                elif in_yaw_spin and rng.random() < 0.26:
                    if rng.random() < 0.80:
                        pkt = _synth_belly_packet(
                            belly_calib, t, 0.10, v_body_true, (0.0, 0.0, wz_t),
                            hagl_meas, int(rng.integers(18, 25)), rng,
                        )
                        belly.on_frame(pkt)
                else:
                    pkt = _synth_belly_packet(
                        belly_calib, t, 0.10, v_body_true, (0.0, 0.0, wz_t),
                        hagl_meas, int(rng.integers(45, 110)), rng,
                    )
                    belly.on_frame(pkt)

            if k % 2 == 0:
                if not total_out:
                    sup.on_features("slam", 24, t)
                    if vio_run_on:
                        xv_err += vio_run_vx * (2.0 * dt)
                        yv_err += vio_run_vy * (2.0 * dt)
                    else:
                        xv_err += float(rng.normal(0.0, 0.002))
                        yv_err += float(rng.normal(0.0, 0.002))
                    qv_wxyz = ps.quat_from_rpy_wxyz(roll_t, pitch_t, yawt)
                    qv_xyzw = (qv_wxyz[1], qv_wxyz[2], qv_wxyz[3], qv_wxyz[0])
                    sup.on_vio_pose(t, (xt + xv_err, yt + yv_err, zt), qv_xyzw, [0.01] * 36, t, prealigned_ned=True)
                else:
                    sup.on_features("slam", 1, t)

            _assert_imm_valid(sup, ctx)
            if sup.imm_mu[1] >= 0.65:
                stats["imm_m1_ticks"] += 1

            bystander_on = (("bystander_slide" in faults or "mission_nav_ego_orca" in faults)
                            and bystander_t0 <= el < bystander_t0 + bystander_dur)
            byst_pos = None
            if bystander_on:
                b_el = el - bystander_t0
                byst_pos = (byst_n0 + byst_vn * b_el, byst_e0 + byst_ve * b_el)

            obs_bins_out = None
            mapped_home_vec = None
            mnav_active = (ex.state == oe.STATE_ACTIVE_MISSION and active_mnav is not None)
            do_lidar_tick = (k % 2 == 0) or mnav_active
            if do_lidar_tick:
                if not total_out:
                    ranges, a0, da = _raycast_vec(segs_arr, (xt, -yt, -yawt), rmax=11.5, rng=rng, noise_std=0.008)
                    if bystander_on and byst_pos is not None:
                        ranges = _inject_bystander_cyl(ranges, xt, yt, yawt, byst_pos[0], byst_pos[1], r_b=0.30)
                        if "bystander_slide" in faults and not mnav_active:
                            b_az = math.radians(-40.0 + 25.0 * (el - bystander_t0))
                            ranges = _inject_bystander(ranges, b_az, 1.55, half_width_rad=0.22)
                    if k in nan_ticks:
                        ranges = ranges.copy()
                        ranges[::11] = NAN
                        ranges[1::17] = INF
                    lid_bins = op.lidar_bins(
                        ranges, a0, da, roll_t, -pitch_t, hagl_meas,
                        yaw_off=0.0, mount_z=0.17, rmin=0.20, rmax=8.0, floor_margin=0.15, kth=1 if mnav_active else 2,
                    )
                    merged = op.merge(lid_bins, None, max_cm=800)
                    obs_bins_out = obs_filt.update(merged, yawe, t)
                else:
                    obs_bins_out = obs_filt.update(np.full(op.NB, op.UNKNOWN, dtype=np.uint16), yawe, t)
                _assert_obs_bins_valid(obs_bins_out, ctx)
                stats["obs_steps"] += 1

                # Coupled Wave-4 RL CBF-QP SafetyShield + DepthObstacleMemory on live ObstacleFilter bins
                if not crashed_now:
                    fused72 = depth_mem.update_bins72(t, xe, ye, yawe, hagl_meas, obs_bins_out)
                    if not np.all(np.isfinite(fused72)):
                        raise AssertionError("[%s] INV-1 non-finite DepthObstacleMemory.update_bins72 output" % ctx)
                    lb32 = rlp.obstacle_bins72_to_lidar32(fused72)
                    db32 = _bins72_to_depth32_m(fused72)
                    if tr.setpoints and tr.setpoints[-1]["vel_ned"] is not None:
                        vn_s, ve_s, _ = tr.setpoints[-1]["vel_ned"]
                        cy_e, sy_e = math.cos(yawe), math.sin(yawe)
                        vel_h_nom = [cy_e * vn_s + sy_e * ve_s, -(-sy_e * vn_s + cy_e * ve_s)]
                    else:
                        vel_h_nom = [0.65, 0.12 * math.sin(el)]
                    sh_extra = ()
                    if bystander_on and byst_pos is not None:
                        dn_b, de_b = byst_pos[0] - xe, byst_pos[1] - ye
                        db_m = math.hypot(dn_b, de_b)
                        if 0.35 < db_m < 3.5:
                            cy_e, sy_e = math.cos(yawe), math.sin(yawe)
                            ux_b = (cy_e * dn_b + sy_e * de_b) / db_m
                            uy_b = -(-sy_e * dn_b + cy_e * de_b) / db_m
                            ln_b = rlp.make_halfplane(-ux_b, -uy_b, -max(0.0, 0.8 * (db_m - 0.90)))
                            if ln_b is not None:
                                sh_extra = (ln_b,)
                    sv_sh, nr_sh, rm_sh, _ = rl_shield.filter_vel(
                        vel_h_nom, db32, lb32, vmax=1.0, extra_lines=sh_extra
                    )
                    _assert_rl_shield_valid(sv_sh, nr_sh, rm_sh, 1.0, depth_mem, ctx)
                    stats["rl_shield_steps"] += 1

                if not total_out and not crashed_now and hagl_meas >= 0.35 and k % 4 == 0:
                    prior, need_s, ek = sup.map_prior_from_ekf(t, default_init=(0.0, 0.0, 0.0))
                    raw_ekf_map = sup.raw_ekf_map_pose(ek)
                    if prior is not None and ek is not None:
                        L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0.0, 0.0, 0.2), height=None)
                        if len(L) >= 16:
                            # Wave-4 Dual-Tier Polar-Envelope + BnBPyramid AutoMap matching (subset of seeds)
                            if am_matcher is not None and not am_match_done:
                                am_matcher.add_probe(t, L, ek)
                                if am_matcher.probe_ready(t):
                                    am_match_done = True
                                    m_ok, _g_m, res_m = am_matcher.run_match(worker=None)
                                    am_sd = am_matcher.status_dict()
                                    _assert_all_finite_tree(am_sd, "AutoMap.match.status", ctx)
                                    _assert_strict_json(am_sd, "AutoMap.match.status", ctx)
                                    if m_ok:
                                        stats["automap_match_ok"] += 1
                                        if (world_name == "hall_pilasters"
                                                and am_matcher.active_map != "hall_pilasters.npz"):
                                            raise AssertionError(
                                                "[%s] INV-3b AutoMap wrong-room false lock: world=%s matched=%s"
                                                % (ctx, world_name, am_matcher.active_map)
                                            )
                                        if (world_name == "rth_obstacle_room"
                                                and am_matcher.active_map != "rth_obstacle_room.npz"):
                                            raise AssertionError(
                                                "[%s] INV-3b AutoMap wrong-room false lock: world=%s matched=%s"
                                                % (ctx, world_name, am_matcher.active_map)
                                            )
                                        if world_name == "parallel_corridor":
                                            raise AssertionError(
                                                "[%s] INV-3b AutoMap false-locked unmapped parallel_corridor onto %s (score=%r)"
                                                % (ctx, am_matcher.active_map, am_matcher.match_score)
                                            )
                                    else:
                                        stats["automap_match_rej"] += 1

                            # Wave-4 Dual-Mode GM ICP (locked) vs Cauchy ICP (relock) + Zhang ICRA 2016 remap
                            icp_kernel = "cauchy" if need_s else "gm"
                            fx = sl.icp(gmap, L, prior, kernel=icp_kernel, zhang_remap=True)
                            _assert_icp_fix_valid(fx, ctx + " icp_" + icp_kernel)
                            if icp_kernel == "gm":
                                stats["gm_icp_calls"] += 1

                            # Wave-4 Cartographer BnBPyramid wide relock search
                            force_bnb = ("wide_relock_bnb" in faults and k >= bnb_relock_tick
                                         and stats["bnb_searches"] == 0)
                            if force_bnb:
                                pert_prior = (
                                    float(prior[0]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.3)),
                                    float(prior[1]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.7)),
                                    ps.wrap_pi(float(prior[2]) + math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(16.0, 26.0)))),
                                )
                                sp_b, sc_b = sl.search(gmap, L, pert_prior, xy=1.5, yaw_deg=28.0)
                                if not (np.all(np.isfinite(sp_b)) and math.isfinite(float(sc_b))):
                                    raise AssertionError("[%s] INV-1 non-finite BnB wide search output sp=%r sc=%r" % (
                                        ctx, sp_b, sc_b))
                                fx_b = sl.icp(gmap, L, sp_b, kernel="cauchy", zhang_remap=True)
                                _assert_icp_fix_valid(fx_b, ctx + " bnb_icp")
                                stats["bnb_searches"] += 1
                            elif (ps._should_lidar_search(need_s, fx, False, sup.lidar_min_inl, sup.lidar_min_pts)
                                    and (t - last_search_t >= 1.2 or t < last_search_t)):
                                last_search_t = t
                                sp, sc_s = sl.search(gmap, L, prior, xy=0.6, yaw_deg=6.0)
                                if not (np.all(np.isfinite(sp)) and math.isfinite(float(sc_s))):
                                    raise AssertionError("[%s] INV-1 non-finite search output sp=%r sc=%r" % (ctx, sp, sc_s))
                                fx_s = sl.icp(gmap, L, sp, kernel="cauchy", zhang_remap=True)
                                _assert_icp_fix_valid(fx_s, ctx + " search_icp")
                                if ps._accept_search_fix(need_s, fx, fx_s, prior, sup.lidar_min_inl):
                                    fx = fx_s
                            if fx is not None:
                                l_stat = sup.on_lidar_fix(
                                    t, fx["pose"], fx["rank"], fx["inl"], fx["n"],
                                    now=t, u_perp=fx.get("u_perp"), lxy=fx.get("lxy"), thr=fx.get("thr"),
                                )
                                if bystander_on and raw_ekf_map is not None:
                                    slid_pose = np.array([
                                        float(raw_ekf_map[0]) + 0.52,
                                        float(raw_ekf_map[1]) - 0.35,
                                        ps.wrap_pi(float(raw_ekf_map[2]) + math.radians(9.0)),
                                    ])
                                    n_before = len(auto_map._ext_pts)
                                    admitted = auto_map.record_fix(
                                        t, L, slid_pose, slid_pose, "ok", 3, 0.90,
                                        0.15, 2.0, gmap, lxy=(40.0, 80.0), raw_ekf=raw_ekf_map,
                                    )
                                    if admitted or len(auto_map._ext_pts) != n_before:
                                        raise AssertionError("[%s] INV-3b AutoMap admitted slid/bystander scan!" % ctx)
                                    stats["slid_rejected"] += 1

                                n_before = len(auto_map._ext_pts)
                                spd_now = math.hypot(ek[3], ek[4])
                                tilt_now = math.degrees(math.hypot(ek[6], ek[7]))
                                due = auto_map.record_fix(
                                    t, L, fx["pose"], prior, l_stat, fx["rank"], fx["inl"],
                                    spd_now, tilt_now, gmap, lxy=fx.get("lxy"), raw_ekf=raw_ekf_map,
                                )
                                if len(auto_map._ext_pts) > n_before:
                                    if fx["rank"] != 3 or l_stat not in ("ok", "hover"):
                                        raise AssertionError(
                                            "[%s] INV-3b AutoMap admitted non-rank3/bad status=%s rank=%d"
                                            % (ctx, l_stat, fx["rank"])
                                        )
                                    if raw_ekf_map is not None:
                                        d_raw = math.hypot(
                                            float(fx["pose"][0]) - float(raw_ekf_map[0]),
                                            float(fx["pose"][1]) - float(raw_ekf_map[1]),
                                        )
                                        da_raw = abs(ps.wrap_pi(float(fx["pose"][2]) - float(raw_ekf_map[2])))
                                        if d_raw > 0.301 or da_raw > math.radians(6.05):
                                            raise AssertionError(
                                                "[%s] INV-3b AutoMap admitted raw_ekf outlier d=%.3f da=%.1f"
                                                % (ctx, d_raw, math.degrees(da_raw))
                                            )
                                if due and "automap_extend" in faults and not automap_extended:
                                    orig_occ = int(gmap.occ.sum())
                                    ok_e, g_new, _msg_e = auto_map.run_extend(t, gmap, worker=None)
                                    if ok_e and g_new is not None:
                                        new_occ = int(g_new.occ.sum())
                                        if new_occ <= orig_occ:
                                            raise AssertionError("[%s] INV-3b AutoMap extended without growing occ" % ctx)
                                        if new_occ > auto_map.max_occ:
                                            raise AssertionError("[%s] INV-3b AutoMap exceeded max_occ: %d > %d" % (
                                                ctx, new_occ, auto_map.max_occ))
                                        if not np.isfinite(g_new.dist).all():
                                            raise AssertionError("[%s] INV-1 non-finite dist in extended GridMap" % ctx)
                                        gmap = g_new
                                        automap_extended = True
                                        stats["automap_ext_ok"] += 1
                                if fx["rank"] == 3 and sup.map_to_ekf is not None and ex.home["valid"]:
                                    lx_n, ly_n, _ = sup._map_pose_to_ned(fx["pose"])
                                    mapped_home_vec = (ex.home["n"] - lx_n, ex.home["e"] - ly_n)

            # ---- 7. Coupled eval_land_state + BellyVel + PositionSupervisor.step + vio_velocity ----
            fcs = {
                "status": {"arming_state": 2 if armed else 1, "nav_state": nav_state, "_t": t},
                "land": {"landed": landed, "ground_contact": landed, "_t": t},
            }
            hold, low_h, zero_v = ps.eval_land_state(land_st, fcs, sup, now_w=t)
            if crashed_now and armed and land_st.get("airborne"):
                if not (land_st.get("crashed") and hold and zero_v):
                    raise AssertionError(
                        "[%s] INV-3 inverted 170-deg crash failed to latch hold/zero_v with ceiling rng=%.2f m"
                        % (ctx, hagl_meas)
                    )
                stats["crash_latched"] = True
            sup.set_land_hold(hold)
            sup.auto_nav = nav_state in (3, 5, 14)
            belly.ground = bool(hold and low_h)

            bv_raw = belly.velocity(t)
            _assert_ev_vel_valid(bv_raw, "BellyVel.velocity", ctx)
            if bv_raw is not None and belly.why in ("ok", "ok ground", "ok yaw", "ok soft"):
                last_live_belly_el = el
            bv = sup.filter_belly_vel(t, bv_raw)
            _assert_ev_vel_valid(bv, "filter_belly_vel", ctx)
            # Coupled double-hold & white-floor bleed guard (MC-BUG-2)
            if bv is not None and (el - last_live_belly_el) > 0.42:
                raise AssertionError(
                    "[%s] INV-3 coupled BellyVel+filter_belly_vel double-hold chain dt=%.2fs > 0.42s (why=%s)"
                    % (ctx, el - last_live_belly_el, belly.why)
                )
            if bv is not None and alias_on and belly.why == "tracking weak":
                raise AssertionError(
                    "[%s] INV-3 filter_belly_vel leaked stale velocity on white floor (why=%s)" % (ctx, belly.why)
                )
            if bv is not None:
                stats["belly_outs"] += 1

            out = sup.step(t, vel_aiding_ok=(bv is not None))
            _assert_ev_pose_valid(out, sup, prev_out, prev_out_t, jumped_clock, xy_reset_this_tick, ctx)
            _assert_imm_valid(sup, ctx)

            if zero_v and out is not None:
                bv = ([0.0, 0.0, 0.0], [ps.ZERO_VEL_STD ** 2, ps.ZERO_VEL_STD ** 2, 100.0])
                _assert_ev_vel_valid(bv, "zero_vel", ctx)
            elif bv is None and out is not None and not hold:
                bv = sup.vio_velocity(t)
                _assert_ev_vel_valid(bv, "vio_velocity", ctx)
                if bv is not None:
                    stats["vio_vel_outs"] += 1

            if out is not None:
                stats["ev_pubs"] += 1
                prev_out = out
                prev_out_t = t
                xe += min(0.30, 0.025 / max(out["pos_var"][0], 0.02)) * (out["pos"][0] - xe)
                ye += min(0.30, 0.025 / max(out["pos_var"][1], 0.02)) * (out["pos"][1] - ye)
                yawe = ps.wrap_pi(yawe + 0.15 * ps.wrap_pi(out["pub_yaw"] - yawe))
                if bv is not None and not zero_v:
                    v_ned_ev = R_nb.dot(np.asarray(bv[0], dtype=np.float64))
                    vxe += 0.35 * (float(v_ned_ev[0]) - vxe)
                    vye += 0.35 * (float(v_ned_ev[1]) - vye)

            # ---- 8. Coupled DualImuHealthMonitor ----
            imu_mon.set_flight_state(armed, landed, t)
            if crashed_now and k == crash_tick:
                icm_clips_cum += 24
                s0 = ih.ImuStatusSample(
                    timestamp_s=t, accel_raw_rate_hz=7915.0, accel_vibration_metric=9.4,
                    mean_accel=(12.0, -18.0, 9.5), mean_gyro=(0.8, -0.5, 0.3),
                    var_accel=(1400.0, 1200.0, 900.0), var_gyro=(0.2, 0.2, 0.1),
                    accel_clipping=(icm_clips_cum, 0, 0), temperature_gyro=46.0,
                )
                s1 = ih.ImuStatusSample(
                    timestamp_s=t - 0.01, accel_raw_rate_hz=401.0, accel_vibration_metric=1.2,
                    mean_accel=(0.5, -0.8, 9.5), mean_gyro=(0.8, -0.5, 0.3),
                    var_accel=(2.0, 2.0, 2.0), var_gyro=(0.05, 0.05, 0.05), temperature_gyro=42.0,
                )
                imu_mon.update_highrate_accel(t, 28.0, -42.0, 35.0)
            else:
                s0 = ih.ImuStatusSample(
                    timestamp_s=t, accel_raw_rate_hz=7915.0,
                    accel_vibration_metric=1.35 + float(rng.normal(0.0, 0.08)),
                    mean_accel=(0.0, 0.0, -9.81),
                    mean_gyro=(-0.002 + float(rng.normal(0, 0.01)),
                               0.009 + float(rng.normal(0, 0.01)),
                               wz_t - 0.004 + float(rng.normal(0, 0.01))),
                    var_accel=(32.0, 35.0, 60.0), var_gyro=(0.002, 0.002, 0.001),
                    accel_clipping=(icm_clips_cum, 0, 0), temperature_gyro=44.5,
                )
                s1 = ih.ImuStatusSample(
                    timestamp_s=t - 0.015, accel_raw_rate_hz=401.0,
                    accel_vibration_metric=0.35 + float(rng.normal(0.0, 0.02)),
                    mean_accel=(0.0, 0.0, -9.81),
                    mean_gyro=(float(rng.normal(0, 0.01)),
                               float(rng.normal(0, 0.01)),
                               wz_t + float(rng.normal(0, 0.01))),
                    var_accel=(0.3, 0.3, 0.4), var_gyro=(0.001, 0.001, 0.001), temperature_gyro=41.0,
                )
            imu_mon.update_imu(0, s0)
            imu_mon.update_imu(1, s1)
            imu_st = imu_mon.step(t)
            _assert_all_finite_tree(imu_st, "DualImuHealthMonitor", ctx)
            if k % 10 == 0 or k in nan_ticks or crashed_now or k == n_ticks - 1:
                _assert_strict_json(imu_st, "DualImuHealthMonitor", ctx)
            stats["imu_steps"] += 1
            if crashed_now and k == crash_tick:
                if not (imu_st["impact_detected"] and imu_st["recommend_action"] == "abort_mission"):
                    raise AssertionError("[%s] DualImuHealthMonitor missed crash impact: %r" % (ctx, imu_st))

            # ---- 9. Coupled OffboardExecutive + MissionNav (EGO/CBF/ORCA) + Return (+-180 deg) ----
            for cmd in tr.commands:
                if not cmd.get("_sim_handled"):
                    cmd["_sim_handled"] = True
                    if cmd["command"] == oe.CMD_DO_SET_MODE:
                        p1, p2, p3 = cmd["params"][:3]
                        if (p1, p2, p3) == oe.PX4_MODE_OFFBOARD:
                            nav_state = oe.NAV_OFFBOARD
                            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                        elif (p1, p2, p3) == oe.PX4_MODE_LAND:
                            if ("pilot_override_landing" in faults and not landing_ov_done and (seed % 2 == 0)):
                                pass
                            else:
                                nav_state = oe.NAV_AUTO_LAND
                            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                        elif (p1, p2, p3) == oe.PX4_MODE_POSCTL:
                            nav_state = oe.NAV_POSCTL
                            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)

            if "notag_rth_obs_lowbat" in faults and el >= 4.5:
                bat_v = 14.20 if (el < 9.5 or (seed % 3 != 0)) else 13.70
            else:
                bat_v = 15.60

            ex.update_status(t, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, nav_state)
            ex.update_land_detected(t, landed=landed, ground_contact=landed)
            ex.update_local_position(
                t, xe, ye, ze, vxe, vye, vze, yawe,
                xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                dist_bottom=hagl_meas, dist_bottom_valid=hagl_valid,
                xy_reset_counter=xy_rst_cnt, vxy_reset_counter=vxy_rst_cnt,
                z_reset_counter=z_rst_cnt, heading_reset_counter=hdg_rst_cnt,
            )
            ex.update_battery(t, bat_v, remaining=0.55 if bat_v > 14.5 else 0.14, cell_count=4)
            ex.update_esc(t, [48.0, 50.0, 49.5, 51.0], edt_suspect=False)
            sup_src = out["source"] if out is not None else "none"
            sup_q = int(sup.vio_state["q"]) if sup.vio_state is not None else 0
            ekf_susp = bool(t < sup.ekf_vel_suspect_until)
            ex.update_vio(t, sup_q, lag_ms=25.0, source=sup_src, ekf_vel_suspect=ekf_susp)
            if obs_bins_out is not None:
                ex.update_obstacles(t, obs_bins_out)
            ex.update_rth_perception(mapped=mapped_home_vec, pad_fix=None, overhead_clear=False, t=t)

            rc_roll = rc_pitch = rc_yaw = rc_thr = 0.0
            rc_moving = False
            expect_pilot_override = False

            if (("mission_nav_ego_orca" in faults or "notag_rth_obs_lowbat" in faults or "pilot_override" in faults)
                    and not offboard_started and el >= 1.0 and armed and not landed):
                ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
                if "mission_nav_ego_orca" in faults:
                    mnav_ctrl = _make_wave4_mission_nav(world_name, x_hi, seed)
                    ok_s, _ = ex.start_mission(t, mnav_ctrl)
                    if ok_s:
                        offboard_started = True
                        active_mnav = mnav_ctrl
                elif "notag_rth_obs_lowbat" in faults and (seed % 2 == 0):
                    ok_s, _ = ex.start_mission(t, _SimpleMissionCtrl(target_n=min(x_hi - 1.0, 4.5), target_e=0.5))
                    if ok_s:
                        offboard_started = True
                else:
                    ok_s, _ = ex.start_rth(t, height_m=1.10, use_breadcrumbs=True, reason="mc_notag_rth")
                    if ok_s:
                        offboard_started = True
                        rth_requested = True

            if ("notag_rth_obs_lowbat" in faults and offboard_started and not rth_requested
                    and ex.state == oe.STATE_ACTIVE_MISSION and el >= 5.5):
                # On rth_180_branch_cut trials, orient drone ~180 deg opposite home right before RTH!
                if "rth_180_branch_cut" in faults and not rth_180_seeded and ex.home["valid"]:
                    dn_h = ex.home["n"] - xe
                    de_h = ex.home["e"] - ye
                    if math.hypot(dn_h, de_h) > 0.6:
                        opp_yaw = ps.wrap_pi(math.atan2(de_h, dn_h) + math.pi + float(rng.uniform(-0.08, 0.08)))
                        yawt = yawe = opp_yaw
                        ex.update_local_position(
                            t, xe, ye, ze, vxe, vye, vze, yawe,
                            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                            dist_bottom=hagl_meas, dist_bottom_valid=hagl_valid,
                            xy_reset_counter=xy_rst_cnt, vxy_reset_counter=vxy_rst_cnt,
                            z_reset_counter=z_rst_cnt, heading_reset_counter=hdg_rst_cnt,
                        )
                        rth_180_seeded = True
                ex.start_rth(t, height_m=1.05, use_breadcrumbs=True, reason="mc_mission_to_rth")
                rth_requested = True

            if ("pilot_override_landing" in faults and not landing_ov_done
                    and ex.state == oe.STATE_LANDING and armed and not landed):
                expect_pilot_override = True
                landing_ov_done = True
                if ov_kind == 0:
                    rc_roll = 0.45
                elif ov_kind == 1:
                    rc_pitch = 0.25
                elif ov_kind == 2:
                    rc_moving = True
                elif ov_kind == 3:
                    nav_state = oe.NAV_ALTCTL
                    ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state)
                else:
                    nav_state = oe.NAV_POSCTL
                    ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state)
            elif ("pilot_override" in faults and not pilot_ov_done and k >= ov_tick
                    and ex.state in (oe.STATE_ENTERING, oe.STATE_ACTIVE_MISSION, oe.STATE_ACTIVE_RTH, oe.STATE_HOLDING)
                    and armed and not landed):
                expect_pilot_override = True
                pilot_ov_done = True
                if ov_kind == 0:
                    rc_roll = -0.38
                elif ov_kind == 1:
                    rc_yaw = 0.24
                elif ov_kind == 2:
                    rc_moving = True
                elif ov_kind == 3:
                    nav_state = oe.NAV_ALTCTL
                    ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state)
                else:
                    nav_state = oe.NAV_MANUAL
                    ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state)

            ex.update_rc(t, rc_roll, rc_pitch, rc_yaw, rc_thr, valid=True, sticks_moving=rc_moving)

            sp_before = len(tr.setpoints)
            cmd_before = len(tr.commands)
            ex_st = ex.step(t)
            stats["exec_steps"] += 1

            _assert_transport_valid(tr, sp_before, cmd_before, ctx)
            _assert_all_finite_tree(ex_st, "OffboardExecutive.status", ctx)
            if k % 10 == 0 or k in nan_ticks or expect_pilot_override or k == n_ticks - 1:
                _assert_strict_json(ex_st, "OffboardExecutive.status", ctx)

            if ex.state == oe.STATE_ACTIVE_MISSION and active_mnav is not None:
                stats["mission_nav_steps"] += 1
                _assert_mission_nav_state_valid(active_mnav, ctx)
                if active_mnav._spline_cache is not None:
                    stats["bspline_detours"] += 1
                if active_mnav._dyn_obs_now:
                    stats["orca_dyn_tracks"] += 1

            if ex.state == oe.STATE_ENTERING:
                entering_wall_s += dt
                if entering_wall_s > exec_cfg.prestream_s + exec_cfg.mode_ack_timeout_s + 1.0:
                    raise AssertionError(
                        "[%s] INV-4 OffboardExecutive deadlocked in STATE_ENTERING for %.2fs after clock jump"
                        % (ctx, entering_wall_s)
                    )
            else:
                entering_wall_s = 0.0

            if ex.state == oe.STATE_LANDING and not ex._land_accepted:
                landing_pre_ack_wall_s += dt
                if landing_pre_ack_wall_s > exec_cfg.land_mode_timeout_s + 1.0:
                    raise AssertionError(
                        "[%s] INV-4 OffboardExecutive deadlocked in STATE_LANDING for %.2fs after clock jump"
                        % (ctx, landing_pre_ack_wall_s)
                    )
            else:
                landing_pre_ack_wall_s = 0.0

            if expect_pilot_override:
                if ex.state != oe.STATE_CANCELLED or not ex._pilot_override_flag:
                    raise AssertionError(
                        "[%s] INV-4a PILOT OVERRIDE DROPPED! state=%s flag=%s ov_kind=%d nav=%d"
                        % (ctx, ex.state, ex._pilot_override_flag, ov_kind, nav_state)
                    )
                # 2026-12-19: a takeover while the FC is still in Offboard sends exactly one DO_SET_MODE
                # Position (no setpoint); out of Offboard (pilot's own mode change, AUTO_LAND) nothing at all.
                new_cmds = tr.commands[cmd_before:]
                allowed_cmds = 1 if ex._status["nav_state"] == oe.NAV_OFFBOARD else 0
                cmds_ok = (len(new_cmds) == allowed_cmds and all(
                    c["command"] == oe.CMD_DO_SET_MODE and tuple(c["params"][:3]) == oe.PX4_MODE_POSCTL
                    for c in new_cmds))
                if len(tr.setpoints) != sp_before or not cmds_ok:
                    raise AssertionError(
                        "[%s] INV-4a Offboard emitted setpoint/cmd ON pilot-override tick! (+%d sp, +%d cmd)"
                        % (ctx, len(tr.setpoints) - sp_before, len(tr.commands) - cmd_before)
                    )
                stats["pilot_ov_verified"] += 1

            if ex.state == oe.STATE_ACTIVE_RTH and ex.rth_ctrl is not None:
                stats["rth_active_ticks"] += 1
                rth_obj = getattr(ex.rth_ctrl, "rth", ex.rth_ctrl)
                # Wave-4 +-180 deg branch-cut yaw latch check: once latched inside a continuous phase,
                # _turn_dir must NEVER flip directly +1 <-> -1 without clearing through 0!
                td_now = int(getattr(rth_obj, "_turn_dir", 0))
                if td_now != 0:
                    stats["rth_180_hyst_ticks"] += 1
                    if (prev_rth_turn_dir != 0 and td_now == -prev_rth_turn_dir
                            and rth_obj.phase == prev_rth_phase and not xy_reset_this_tick):
                        raise AssertionError(
                            "[%s] INV-4c Return +-180 deg yaw branch-cut flipped _turn_dir %d -> %d in phase=%s"
                            % (ctx, prev_rth_turn_dir, td_now, rth_obj.phase)
                        )
                prev_rth_turn_dir = td_now
                prev_rth_phase = str(rth_obj.phase)

                if (rth_obj.phase in ("acquire", "descend")
                        and not rth_obj.last_pad_locked
                        and math.isfinite(hagl_meas) and hagl_meas < 0.50):
                    low_h_notag_ticks += 1
                    if low_h_notag_ticks > 2:
                        raise AssertionError(
                            "[%s] INV-4b low-altitude (<0.50 m) no-tag hover trap in Return! phase=%s tier=%s h=%.2f m ticks=%d"
                            % (ctx, rth_obj.phase, rth_obj._landing_tier, hagl_meas, low_h_notag_ticks)
                        )
                else:
                    low_h_notag_ticks = 0
            else:
                prev_rth_turn_dir = 0
                prev_rth_phase = ""

        stats["imm_m2_events"] = int(sup.imm_m2_events)
    finally:
        belly.close()
        if am_dir and os.path.isdir(am_dir):
            shutil.rmtree(am_dir, ignore_errors=True)
    return faults, stats


def _fork_worker_run_seed(seed):
    return seed, run_coupled_trial(
        seed,
        _FORK_CTX["world_lib"],
        _FORK_CTX["belly_calib"],
        _FORK_CTX["temp_root"],
        _FORK_CTX["cand_dir"],
    )


# ---------------------------------------------------------------------------
# UnitTest Suite: 220-Trial Campaign + Focused Coupled Invariant Reproducers
# ---------------------------------------------------------------------------

class TestCoupledMonteCarloStress(unittest.TestCase):
    """220-trial Wave-4 coupled closed-loop Monte-Carlo stress campaign (< 15 s total)."""

    @classmethod
    def setUpClass(cls):
        cls.world_lib = _build_world_library()
        cls.belly_calib = _load_belly_calib()
        shm_base = "/dev/shm/tmp" if os.path.isdir("/dev/shm/tmp") else ("/dev/shm" if os.path.isdir("/dev/shm") else None)
        cls.temp_root = tempfile.mkdtemp(prefix="mc_coupled_", dir=shm_base)
        # Pre-save 2 read-only candidate maps once for Dual-Tier Polar-Envelope AutoMap.run_match()
        cls.cand_dir = os.path.join(cls.temp_root, "cand_maps")
        os.makedirs(cls.cand_dir, exist_ok=True)
        cls.world_lib["hall_pilasters"]["gmap"].save(os.path.join(cls.cand_dir, "hall_pilasters.npz"))
        cls.world_lib["rth_obstacle_room"]["gmap"].save(os.path.join(cls.cand_dir, "rth_obstacle_room.npz"))

    @classmethod
    def tearDownClass(cls):
        if cls.temp_root and os.path.isdir(cls.temp_root):
            shutil.rmtree(cls.temp_root, ignore_errors=True)

    def test_220_seeded_coupled_montecarlo_trials(self):
        """Run 220 deterministic coupled closed-loop trials enforcing all Wave-2 + Wave-4 invariants."""
        t_wall0 = time.perf_counter()
        n_trials = 220
        fault_counts = {f: 0 for f in ALL_FAULTS}
        totals = {
            "ev_pubs": 0,
            "belly_outs": 0,
            "vio_vel_outs": 0,
            "imu_steps": 0,
            "obs_steps": 0,
            "exec_steps": 0,
            "slid_rejected": 0,
            "automap_ext_ok": 0,
            "pilot_ov_verified": 0,
            "crash_latched": 0,
            "rth_active_ticks": 0,
            # Wave-4 telemetry
            "gm_icp_calls": 0,
            "bnb_searches": 0,
            "automap_match_ok": 0,
            "automap_match_rej": 0,
            "imm_m1_ticks": 0,
            "imm_m2_events": 0,
            "mission_nav_steps": 0,
            "bspline_detours": 0,
            "orca_dyn_tracks": 0,
            "rl_shield_steps": 0,
            "rth_180_hyst_ticks": 0,
        }

        n_workers = min(2, max(1, os.cpu_count() or 1))
        if n_workers > 1 and "fork" in multiprocessing.get_all_start_methods():
            _FORK_CTX["world_lib"] = self.world_lib
            _FORK_CTX["belly_calib"] = self.belly_calib
            _FORK_CTX["temp_root"] = self.temp_root
            _FORK_CTX["cand_dir"] = self.cand_dir
            try:
                ctx = multiprocessing.get_context("fork")
                with ctx.Pool(processes=n_workers) as pool:
                    results = pool.map(_fork_worker_run_seed, range(n_trials), chunksize=11)
            finally:
                _FORK_CTX.clear()
        else:
            results = [
                (seed, run_coupled_trial(seed, self.world_lib, self.belly_calib, self.temp_root, self.cand_dir))
                for seed in range(n_trials)
            ]

        for _seed, (faults, st) in results:
            for f in faults:
                if f in fault_counts:
                    fault_counts[f] += 1
            for k in totals:
                if k == "crash_latched":
                    totals[k] += int(bool(st[k]))
                else:
                    totals[k] += int(st[k])

        elapsed_s = time.perf_counter() - t_wall0

        for f_name, cnt in fault_counts.items():
            self.assertGreaterEqual(cnt, 20, "Under-covered fault class %s: only %d/%d trials" % (f_name, cnt, n_trials))

        # Wave-2 subsystem activation assertions
        self.assertGreater(totals["ev_pubs"], 11000)
        self.assertGreater(totals["belly_outs"], 5500)
        self.assertGreater(totals["vio_vel_outs"], 50)
        self.assertGreater(totals["imu_steps"], 16500)
        self.assertGreater(totals["obs_steps"], 9000)
        self.assertGreater(totals["exec_steps"], 16500)
        self.assertGreater(totals["slid_rejected"], 80)
        self.assertGreater(totals["automap_ext_ok"], 8)
        self.assertGreater(totals["pilot_ov_verified"], 30)
        self.assertGreater(totals["crash_latched"], 20)
        self.assertGreater(totals["rth_active_ticks"], 250)

        # Wave-4 subsystem activation assertions
        self.assertGreater(totals["gm_icp_calls"], 1500)
        self.assertGreater(totals["bnb_searches"], 20)
        self.assertGreater(totals["automap_match_ok"], 2)  # 3 scans in rooms that fit turned round too: mostly refused since 2026-12-22
        self.assertGreater(totals["automap_match_rej"], 4)
        self.assertGreater(totals["imm_m1_ticks"], 50)
        self.assertGreater(totals["imm_m2_events"], 10)
        self.assertGreater(totals["mission_nav_steps"], 1000)
        self.assertGreater(totals["bspline_detours"], 50)
        self.assertGreater(totals["orca_dyn_tracks"], 20)
        self.assertGreater(totals["rl_shield_steps"], 9000)
        self.assertGreater(totals["rth_180_hyst_ticks"], 15)

        self.assertLess(elapsed_s, 15.0, "220-trial campaign took %.2f s (>= 15.0 s limit)" % elapsed_s)

        print(
            "\nMC_COUPLED_SUMMARY trials=%d wall_s=%.2f workers=%d ev_pubs=%d belly=%d vio_vel=%d "
            "obs=%d imu=%d exec=%d slid_rej=%d am_ext=%d am_match=%d/%d gm_icp=%d bnb=%d "
            "imm_m1=%d imm_m2=%d mnav=%d bspl=%d orca=%d rl_sh=%d rth_180=%d pilot_ov=%d crash_latch=%d rth_ticks=%d"
            % (
                n_trials, elapsed_s, n_workers, totals["ev_pubs"], totals["belly_outs"], totals["vio_vel_outs"],
                totals["obs_steps"], totals["imu_steps"], totals["exec_steps"],
                totals["slid_rejected"], totals["automap_ext_ok"],
                totals["automap_match_ok"], totals["automap_match_rej"],
                totals["gm_icp_calls"], totals["bnb_searches"],
                totals["imm_m1_ticks"], totals["imm_m2_events"],
                totals["mission_nav_steps"], totals["bspline_detours"], totals["orca_dyn_tracks"],
                totals["rl_shield_steps"], totals["rth_180_hyst_ticks"],
                totals["pilot_ov_verified"], totals["crash_latched"], totals["rth_active_ticks"],
            ),
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Wave-2 Focused Coupled Regression Tests (MC-BUG-1 .. MC-BUG-6)
    # -----------------------------------------------------------------------

    def test_coupled_supervisor_nan_timestamp_and_features(self):
        """MC-BUG-1: PositionSupervisor.step(NAN/-INF) while land_hold=True, on_features(NAN), and cov[0]=NAN."""
        sup = ps.PositionSupervisor()
        sup.on_ekf_att(10.0, (1.0, 0.0, 0.0, 0.0))
        sup.on_ekf_lpos(10.0, 1.0, 2.0, -0.2, 0.0, 0.0, 0.0, hagl=0.2, hagl_valid=True)
        sup.set_land_hold(True)
        self.assertIsNone(sup.step(NAN), "MC-BUG-1a step(NAN) emitted EV pose with t=NaN/stamp=NaN!")
        self.assertIsNone(sup.step(-INF), "MC-BUG-1a step(-INF) emitted EV pose with t=-inf!")
        sup.on_features("slam", NAN, 10.0)
        sup.on_features("slam", 20, NAN)
        # cov[0]=NaN must not poison vio_sig_hist with NaN
        sup.on_ekf_lpos(10.5, 1.0, 2.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.set_land_hold(False)
        cov_bad = [0.01] * 36
        cov_bad[0] = NAN
        sup.on_vio_pose(10.5, (1.0, 2.0, -1.2), (0.0, 0.0, 0.0, 1.0), cov_bad, 10.5, prealigned_ned=True)
        self.assertTrue(all(math.isfinite(s) for _, s in sup.vio_sig_hist),
                        "MC-BUG-1c NaN cov[0] poisoned vio_sig_hist: %r" % (sup.vio_sig_hist,))

    def test_coupled_belly_vel_double_hold_and_white_floor_bleed(self):
        """MC-BUG-2: Coupled BellyVel + PositionSupervisor.filter_belly_vel must never double-chain holdover
        (> 0.35 s) or leak stale velocity onto a blank white floor during a yaw turn."""
        belly = bv_mod.BellyVel(BELLY_CALIB_PATH, enabled=True)
        sup = ps.PositionSupervisor()
        wz = 0.55
        try:
            for k in range(15):
                t = 10.0 + 0.05 * k
                yaw = wz * (t - 10.0)
                q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
                belly.on_att(t, q)
                belly.on_gyro(t, 0.0, 0.0, wz)
                belly.on_lpos(t, 0.0, 0.0, 0.0, 1.2, True)
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, wz * 0.05, wz)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True)
                pkt = _synth_belly_packet(self.belly_calib, t, 0.067, (0.0, 0.0), (0.0, 0.0, wz), 1.2, 80, None, 0.0)
                belly.on_frame(pkt)
                sup.filter_belly_vel(t, belly.velocity(t))

            # Part A: Total frame outage during yaw spin -> coupled output MUST stop within <= 0.40 s
            last_non_none_dt = 0.0
            for k in range(1, 10):
                t = 10.70 + 0.10 * k
                yaw = wz * (t - 10.0)
                q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
                belly.on_att(t, q)
                belly.on_gyro(t, 0.0, 0.0, wz)
                belly.on_lpos(t, 0.0, 0.0, 0.0, 1.2, True)
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, wz * 0.10, wz)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True)
                bv_f = sup.filter_belly_vel(t, belly.velocity(t))
                if bv_f is not None:
                    last_non_none_dt = t - 10.70
            self.assertLessEqual(last_non_none_dt, 0.40,
                                 "MC-BUG-2a double-hold chained to %.2f s > 0.40 s!" % last_non_none_dt)

            # Part B: Re-establish live lock, then hit blank white floor (nin=0, dx=NaN) while spinning
            for k in range(8):
                t = 12.0 + 0.05 * k
                yaw = wz * (t - 10.0)
                q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
                belly.on_att(t, q)
                belly.on_gyro(t, 0.0, 0.0, wz)
                belly.on_lpos(t, 0.0, 0.0, 0.0, 1.2, True)
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, wz * 0.05, wz)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True)
                pkt = _synth_belly_packet(self.belly_calib, t, 0.067, (0.0, 0.0), (0.0, 0.0, wz), 1.2, 80, None, 0.0)
                belly.on_frame(pkt)
                sup.filter_belly_vel(t, belly.velocity(t))

            wf_leaked = 0
            for k in range(1, 6):
                t = 12.35 + 0.10 * k
                yaw = wz * (t - 10.0)
                q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
                belly.on_att(t, q)
                belly.on_gyro(t, 0.0, 0.0, wz)
                belly.on_lpos(t, 0.5, 0.0, 0.0, 1.2, True)
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, wz * 0.10, wz)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.5, 0.0, 0.0, 1.2, True)
                belly.on_frame({"t": t, "dt": 0.067, "dx": NAN, "dy": NAN, "nin": 0})
                bv_raw = belly.velocity(t)
                bv_f = sup.filter_belly_vel(t, bv_raw)
                if belly.why == "tracking weak" and bv_f is not None:
                    wf_leaked += 1
            self.assertEqual(wf_leaked, 0, "MC-BUG-2b filter_belly_vel leaked %d ticks onto white floor!" % wf_leaked)
        finally:
            belly.close()

    def test_coupled_offboard_clock_jump_and_nan_timestamp_guards(self):
        """MC-BUG-3 & MC-BUG-4: OffboardExecutive rejects NaN timestamps and never deadlocks on -500 s jump."""
        bins = np.full(op.NB, 400, dtype=np.uint16)

        ex = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False, prestream_s=0.5), transport=oe.MockTransport())
        ex.update_status(100.0, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.update_local_position(100.0, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
        ex.update_local_position(NAN, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
        self.assertTrue(math.isfinite(ex._lpos["t"]), "MC-BUG-3 update_local_position(NAN) poisoned _lpos['t']!")
        st_nan = ex.step(NAN)
        _assert_strict_json(st_nan, "OffboardExecutive.step(NAN)", "MC-BUG-3")

        tr_e = oe.MockTransport()
        ex_e = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False, prestream_s=0.6), transport=tr_e)
        ex_e.update_status(600.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
        ex_e.update_land_detected(600.0, True, True)
        ex_e.update_local_position(600.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, dist_bottom=0.2, dist_bottom_valid=True)
        ex_e.update_status(601.0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
        ex_e.update_land_detected(601.0, False, False)
        ex_e.update_local_position(601.0, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
        ex_e.update_rc(601.0, 0.0, 0.0, 0.0, 0.0, valid=True)
        ex_e.update_battery(601.0, 15.6, 0.7, cell_count=4)
        ex_e.update_vio(601.0, 95, lag_ms=20.0, source="lidar")
        ex_e.update_obstacles(601.0, bins)
        ok, _ = ex_e.start_rth(601.0, height_m=1.05)
        self.assertTrue(ok)
        ex_e.step(601.2)
        for k in range(30):
            t = 101.3 + 0.1 * k
            ex_e.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
            ex_e.update_local_position(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
            ex_e.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True)
            ex_e.update_battery(t, 15.6, 0.7, cell_count=4)
            ex_e.update_vio(t, 95, lag_ms=20.0, source="lidar")
            ex_e.update_obstacles(t, bins)
            ex_e.step(t)
        self.assertGreater(len(tr_e.commands), 0,
                           "MC-BUG-4a OffboardExecutive deadlocked in STATE_ENTERING after -500 s clock jump!")

        tr_l = oe.MockTransport()
        ex_l = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False, land_mode_timeout_s=1.0), transport=tr_l)
        ex_l.update_status(600.0, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex_l.update_land_detected(600.0, False, False)
        ex_l.update_local_position(600.0, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
        ex_l.update_rc(600.0, 0.0, 0.0, 0.0, 0.0, valid=True)
        ex_l._initiate_landing(600.0, "test_land")
        for k in range(25):
            t = 100.0 + 0.1 * k
            ex_l.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex_l.update_local_position(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.1, dist_bottom_valid=True)
            ex_l.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True)
            ex_l.step(t)
        self.assertEqual(ex_l.state, oe.STATE_FAULT,
                         "MC-BUG-4b OffboardExecutive deadlocked in STATE_LANDING after -500 s clock jump!")

    def test_coupled_pilot_override_during_state_landing_all_triggers(self):
        """Every pilot override trigger cancels STATE_LANDING immediately both before and after AUTO_LAND."""
        triggers = ("stick_roll", "fast_rate", "sticks_moving", "mode_altctl", "mode_posctl")
        for after_accept in (False, True):
            for trig in triggers:
                tr = oe.MockTransport()
                ex = oe.OffboardExecutive(
                    config=oe.ExecConfig(dry_run=False, prestream_s=0.2, land_mode_timeout_s=1.5),
                    transport=tr,
                )
                bins_clear = np.full(op.NB, 400, dtype=np.uint16)
                t = 100.0
                ex.update_status(t, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
                ex.update_land_detected(t, True, True)
                ex.update_local_position(t, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0,
                                         dist_bottom=0.2, dist_bottom_valid=True)
                t = 100.5
                ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
                ex.update_land_detected(t, False, False)
                ex.update_local_position(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0,
                                         dist_bottom=1.1, dist_bottom_valid=True)
                ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True)
                ex.update_battery(t, 15.6, 0.7, cell_count=4)
                ex.update_vio(t, 95, lag_ms=20.0, source="lidar")
                ex.update_obstacles(t, bins_clear)
                ok, _ = ex.start_rth(t, height_m=1.05)
                self.assertTrue(ok)

                for step_i in range(6):
                    t += 0.1
                    ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD if step_i >= 3 else oe.NAV_POSCTL)
                    ex.update_local_position(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0,
                                             dist_bottom=1.1, dist_bottom_valid=True)
                    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True)
                    ex.update_battery(t, 15.6, 0.7, cell_count=4)
                    ex.update_vio(t, 95, lag_ms=20.0, source="lidar")
                    ex.update_obstacles(t, bins_clear)
                    if step_i == 3:
                        ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                    ex.step(t)
                self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)

                ex._initiate_landing(t, "test_land")
                self.assertEqual(ex.state, oe.STATE_LANDING)
                if after_accept:
                    t += 0.1
                    ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_AUTO_LAND)
                    ex.update_local_position(t, 0.0, 0.0, -0.9, 0.0, 0.0, 0.1, 0.0,
                                             dist_bottom=0.9, dist_bottom_valid=True)
                    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True)
                    ex.step(t)
                    self.assertTrue(ex._land_accepted)

                t += 0.1
                nav_now = oe.NAV_AUTO_LAND if after_accept else oe.NAV_OFFBOARD
                roll = pitch = 0.0
                moving = False
                if trig == "stick_roll":
                    roll = 0.35
                elif trig == "fast_rate":
                    pitch = 0.155
                elif trig == "sticks_moving":
                    moving = True
                elif trig == "mode_altctl":
                    nav_now = oe.NAV_ALTCTL
                elif trig == "mode_posctl":
                    nav_now = oe.NAV_POSCTL

                ex.update_status(t, oe.ARMING_STATE_ARMED, nav_now)
                ex.update_local_position(t, 0.0, 0.0, -0.8, 0.0, 0.0, 0.1, 0.0,
                                         dist_bottom=0.8, dist_bottom_valid=True)
                ex.update_rc(t, roll, pitch, 0.0, 0.0, valid=True, sticks_moving=moving)

                sp_n = len(tr.setpoints)
                cmd_n = len(tr.commands)
                st = ex.step(t)
                self.assertEqual(ex.state, oe.STATE_CANCELLED,
                                 "Override dropped in STATE_LANDING (after_accept=%s, trig=%s)" % (after_accept, trig))
                self.assertTrue(ex._pilot_override_flag)
                self.assertEqual(len(tr.setpoints), sp_n)
                # Still in Offboard (landing not yet accepted, stick trigger): one DO_SET_MODE Position
                # hands the FC to the pilot (2026-12-19); after AUTO_LAND or a pilot mode change: nothing.
                new_cmds = tr.commands[cmd_n:]
                if nav_now == oe.NAV_OFFBOARD:
                    self.assertEqual([(c["command"], tuple(c["params"][:3])) for c in new_cmds],
                                     [(oe.CMD_DO_SET_MODE, oe.PX4_MODE_POSCTL)])
                else:
                    self.assertEqual(len(new_cmds), 0)
                _assert_strict_json(st, "landing_override_status", "%s/%s" % (after_accept, trig))

    def test_coupled_notag_return_zero_low_alt_hover_trap_and_clock_jump(self):
        """No-AprilTag Return never traps hovering < 0.50 m AND never deadlocks acquire on -500 s clock jump."""
        bins_clear = np.full(op.NB, 350, dtype=np.uint16)

        r_a = rth_mod.Return(0.0, height=1.05)
        r_a.phase = "acquire"
        r_a.arrival = 10.0
        v_a = r_a.step(10.1, np.array([0.05, 0.02]), 0.0, 0.44, bins_clear, mapped=None, fix=None)
        self.assertTrue(np.all(np.isfinite(v_a)))
        self.assertEqual(r_a.phase, "hold")

        r_b = rth_mod.Return(0.0, height=1.05)
        r_b.phase = "acquire"
        r_b.arrival = 10.0
        r_b._spot_clear_since = 13.8
        r_b._spot_clear_n = 3
        v_b = r_b.step(14.1, np.array([0.08, 0.05]), 0.0, 0.46, bins_clear,
                       mapped=np.array([0.08, 0.05]), fix=None)
        self.assertTrue(np.all(np.isfinite(v_b)))
        self.assertEqual(r_b.phase, "land")

        r_c = rth_mod.Return(0.0, height=1.05)
        r_c.phase = "acquire"
        r_c.arrival = 10.0
        r_c._spot_clear_since = 13.8
        r_c._spot_clear_n = 3
        v_c = r_c.step(14.1, np.array([0.45, 0.10]), 0.0, 0.45, bins_clear,
                       mapped=np.array([0.45, 0.10]), fix=None)
        self.assertTrue(np.all(np.isfinite(v_c)))
        self.assertEqual(r_c.phase, "hold")

        r_d = rth_mod.Return(0.0, height=1.05)
        r_d.phase = "acquire"
        r_d.arrival = 10.0
        r_d._spot_clear_since = 13.8
        r_d._spot_clear_n = 3
        v_d = r_d.step(14.1, np.array([0.05, 0.05]), 0.0, 0.45, bins_clear, mapped=None, fix=None)
        self.assertTrue(np.all(np.isfinite(v_d)))
        self.assertEqual(r_d.phase, "hold")

        r_e = rth_mod.Return(0.0, height=1.05)
        r_e.phase = "acquire"
        r_e.arrival = 600.0
        for k in range(55):
            v_e = r_e.step(100.0 + 0.1 * k, np.array([0.05, 0.02]), 0.0, 1.05, bins_clear, mapped=None, fix=None)
            self.assertTrue(np.all(np.isfinite(v_e)))
        self.assertEqual(r_e.phase, "land",
                         "MC-BUG-5 Return trapped in phase=%s after -500 s clock jump (5.5 s elapsed > 4 s acquire)" % r_e.phase)

    def test_coupled_obstacle_filter_bypass_and_negative_lidar_ranges(self):
        """MC-BUG-6: ObstacleFilter bypass mode and lidar_bins must map NaN/Inf/negative ranges to UNKNOWN."""
        of = op.ObstacleFilter(max_cm=800, alpha=1.0, hold_s=0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res = of.update(np.array([NAN, INF, -5.0] + [400.0] * 69), 0.0, 10.0)
        self.assertEqual(len(caught), 0, "MC-BUG-6a RuntimeWarning in ObstacleFilter bypass: %r" % caught)
        self.assertEqual(int(res[0]), op.UNKNOWN, "MC-BUG-6a NaN became %d cm (fake wall!)" % int(res[0]))
        self.assertEqual(int(res[1]), op.UNKNOWN, "MC-BUG-6a Inf became %d cm (fake wall!)" % int(res[1]))
        self.assertEqual(int(res[2]), op.UNKNOWN, "MC-BUG-6a negative became %d cm" % int(res[2]))

        lb = op.lidar_bins(np.array([-1.0, -INF, 0.0, NAN, INF, 2.0]), 0.0, math.radians(5.0), 0.0, 0.0, 1.0)
        self.assertEqual(int(lb[0]), op.UNKNOWN, "MC-BUG-6b r=-1.0 marked %d instead of UNKNOWN" % int(lb[0]))
        self.assertEqual(int(lb[71]), op.UNKNOWN, "MC-BUG-6b r=-inf marked %d instead of UNKNOWN" % int(lb[71]))

    # -----------------------------------------------------------------------
    # Wave-4 Focused Coupled Stress & Adversarial Edge-Case Tests
    # -----------------------------------------------------------------------

    def test_wave4_coupled_cusum_imm_gm_icp_automap_pipeline(self):
        """Wave-4: Vector CUSUM + 3-Mode IMM (M0 wind / M1 OF alias / M2 VIO runaway + -500 s jump),
        GM ICP + Zhang remap under bystander, BnBPyramid search, and AutoMap Dual-Tier Polar-Envelope."""
        # 1. IMM M0 (gusty wind) -> 0 false EKF poison alarms; M1 (OF alias) -> imm_mu[1] > 0.80 & suspect
        sup1 = ps.PositionSupervisor(rate_hz=8.0, ekf_phys_err_thr=0.38, drag_cd=0.15)
        for k in range(28):
            t = 600.0 + 0.125 * k
            gust_pitch = -math.radians(7.0 if k >= 12 else 0.0)
            q = ps.quat_from_rpy_wxyz(0.0, gust_pitch, 0.0)
            sup1.on_ekf_att(t, q)
            sup1.on_ekf_gyro(t, 0.0, 0.0)
            sup1.on_ekf_lpos(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True, xy_valid=True)
            if k % 2 == 0:
                sup1.on_features("slam", 24, t)
                sup1.on_vio_pose(t, (0.0, 0.0, -1.1), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t, prealigned_ned=True)
            sup1.step(t, vel_aiding_ok=False)
            _assert_imm_valid(sup1, "w4_m0_wind")
        self.assertEqual(sup1.ekf_poison_events, 0, "Vector CUSUM false-triggered on shared 7 deg wind gust!")

        # Inject M1 OF white-floor aliasing -> must trigger M1 + ekf_vel_suspect, then clear cleanly on -500 s jump
        for k in range(28, 60):
            t = 600.0 + 0.125 * k
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
            sup1.on_ekf_att(t, q)
            sup1.on_ekf_gyro(t, 0.0, 0.0)
            xe = 0.95 * (k - 28) * 0.125
            sup1.on_ekf_lpos(t, xe, 0.0, -1.1, 0.95, 0.0, 0.0, hagl=1.1, hagl_valid=True, xy_valid=True)
            if k % 2 == 0:
                sup1.on_features("slam", 24, t)
                sup1.on_vio_pose(t, (0.0, 0.0, -1.1), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t, prealigned_ned=True)
            sup1.step(t, vel_aiding_ok=False)
            _assert_imm_valid(sup1, "w4_m1_alias")
        self.assertGreaterEqual(sup1.ekf_poison_events, 1, "Vector CUSUM missed M1 EKF velocity aliasing!")
        self.assertGreater(sup1.imm_mu[1], 0.80, "3-Mode IMM failed to isolate M1: %r" % (sup1.imm_mu,))
        self.assertTrue(t < sup1.ekf_vel_suspect_until)

        # -500 s backward clock jump -> must reset suspect latch & IMM back to M0
        for k in range(16):
            t = 100.0 + 0.125 * k
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
            sup1.on_ekf_att(t, q)
            sup1.on_ekf_gyro(t, 0.0, 0.0)
            sup1.on_ekf_lpos(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True, xy_valid=True)
            if k % 2 == 0:
                sup1.on_features("slam", 24, t)
                sup1.on_vio_pose(t, (0.0, 0.0, -1.1), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t, prealigned_ned=True)
            sup1.step(t, vel_aiding_ok=False)
            _assert_imm_valid(sup1, "w4_m1_after_jump")
        self.assertFalse(t < sup1.ekf_vel_suspect_until, "ekf_vel_suspect_until stuck after -500 s clock jump!")

        # 2. IMM M2 (VIO runaway while EKF tracks true hover) -> imm_m2_events >= 1 and 0 false EKF poison!
        sup2 = ps.PositionSupervisor(rate_hz=8.0, ekf_phys_err_thr=0.38, drag_cd=0.15)
        for k in range(44):
            t = 200.0 + 0.125 * k
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
            sup2.on_ekf_att(t, q)
            sup2.on_ekf_gyro(t, 0.0, 0.0)
            sup2.on_ekf_lpos(t, 0.0, 0.0, -1.1, 0.0, 0.0, 0.0, hagl=1.1, hagl_valid=True, xy_valid=True)
            if k % 2 == 0:
                sup2.on_features("slam", 24, t)
                xv = 1.25 * max(0.0, (k - 16) * 0.125)
                sup2.on_vio_pose(t, (xv, 0.0, -1.1), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t, prealigned_ned=True)
            sup2.step(t, vel_aiding_ok=False)
            _assert_imm_valid(sup2, "w4_m2_vio")
        self.assertGreaterEqual(sup2.imm_m2_events, 1, "3-Mode IMM failed to isolate M2 VIO runaway!")
        self.assertEqual(sup2.ekf_poison_events, 0, "M2 VIO runaway falsely triggered EKF poison!")

        # 3. GM ICP + Zhang remap under bystander & wide BnBPyramid search
        w_hp = self.world_lib["hall_pilasters"]
        rngs, a0, da = _raycast_vec(w_hp["segs"], (2.5, 0.2, 0.3), rmax=11.5)
        rngs_b = _inject_bystander_cyl(rngs, 2.5, -0.2, -0.3, 4.1, -0.2, r_b=0.30)
        L_b, _ = sl.level_scan(rngs_b, a0, da, 0.0, 0.0, (0.0, 0.0, 0.2), height=None)
        fx_gm = sl.icp(w_hp["gmap"], L_b, (2.42, 0.15, 0.26), kernel="gm", zhang_remap=True)
        self.assertIsNotNone(fx_gm)
        _assert_icp_fix_valid(fx_gm, "w4_gm_icp")
        self.assertLess(math.hypot(fx_gm["pose"][0] - 2.5, fx_gm["pose"][1] - 0.2), 0.15)
        sp_w, sc_w = sl.search(w_hp["gmap"], L_b, (1.2, -0.5, 0.0), xy=1.6, yaw_deg=24.0)
        self.assertTrue(np.all(np.isfinite(sp_w)) and math.isfinite(sc_w))
        self.assertLess(math.hypot(sp_w[0] - 2.5, sp_w[1] - 0.2), 0.35)

        # 4. Dual-Tier Polar-Envelope AutoMap.run_match() with NaN/Inf scan points -> 0 RuntimeWarnings (MC-W4-BUG-4)
        L_nan = np.vstack([L_b, np.array([[NAN, 0.0], [INF, -INF]])]).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res_ok = ps._worker_match_candidates(
                [os.path.join(self.cand_dir, "hall_pilasters.npz")],
                [L_nan, L_nan, L_nan],
                np.zeros((3, 3)),
                min_agree=2,
            )
        self.assertEqual(len(caught), 0, "MC-W4-BUG-4 RuntimeWarning in _sota_scan_metrics on NaN/Inf scan: %r" % caught)
        self.assertTrue(res_ok.get("matched"), "AutoMap failed to match same room with 2 NaN points appended")

    def test_wave4_coupled_mission_ego_cbf_orca_guards(self):
        """Wave-4: MissionNav (EGO B-spline + CBF-QP + ORCA + LidarBystanderTracker) adversarial
        NaN/Inf/yaw=NaN/home.d=NaN invariants (MC-W4-BUG-1a/1b/1c)."""
        # MC-W4-BUG-1a: solve_2d_halfplane_qp / CbfQpSafetyFilter with INF or huge finite extra_lines must NEVER emit NaN
        cbf = mn.CbfQpSafetyFilter()
        bins_open = np.full(op.NB, 400, dtype=np.uint16)
        v_inf, _, _, _ = cbf.filter_vel_ned([0.5, 0.0], 0.0, bins_open, 1.0, extra_lines=[(0.0, INF, 1.0, 0.0)])
        self.assertTrue(np.all(np.isfinite(v_inf)),
                        "MC-W4-BUG-1a CbfQpSafetyFilter emitted non-finite velocity %r on INF extra_line!" % (v_inf,))
        vx_b, vy_b, _ = mn.solve_2d_halfplane_qp(0.5, 0.0, [(1e160, 0.0, 0.0, 1.0)], 1.0)
        self.assertTrue(math.isfinite(vx_b) and math.isfinite(vy_b),
                        "MC-W4-BUG-1a solve_2d_halfplane_qp overflowed to (%r, %r)!" % (vx_b, vy_b))

        # MC-W4-BUG-1b & RT3-01a/02a: yaw=NaN, 0 cm contact, and 1.40 m narrow-corridor hover no-fling!
        bins_wall = np.full(op.NB, 50, dtype=np.uint16)
        v_ny, em_ny, unk_ny, _ = cbf.filter_vel_ned([0.8, 0.0], NAN, bins_wall, 1.0)
        self.assertTrue(np.all(np.isfinite(v_ny)))
        self.assertLessEqual(float(np.hypot(v_ny[0], v_ny[1])), 1e-6,
                             "MC-W4-BUG-1b CbfQpSafetyFilter flew at %r into 0.50 m wall when yaw=NaN!" % (v_ny,))
        self.assertTrue(em_ny or unk_ny)
        v_zero, em_z, _, act_z = cbf.filter_vel_ned([1.0, 0.0], 0.0, np.zeros(op.NB, dtype=np.uint16), 1.5)
        self.assertLessEqual(float(np.hypot(v_zero[0], v_zero[1])), 1e-6)
        self.assertTrue(em_z and act_z)
        bins_140 = np.full(op.NB, 500, dtype=np.uint16)
        for k_side in (17, 18, 19, 53, 54, 55):
            bins_140[k_side] = 70
        v_nc, _, _, _ = cbf.filter_vel_ned([0.0, 0.0], 0.0, bins_140, 2.0)
        self.assertLessEqual(float(np.hypot(v_nc[0], v_nc[1])), 0.05,
                             "RT3-01a CbfQpSafetyFilter flung hovering drone in 1.40 m corridor: %r" % (v_nc,))

        # MC-W4-BUG-1c: MissionNav.step_exec NaN t must not poison _task_start_t; home.d=NaN must not emit pd=NaN;
        # float bins with NaN + active dyn_bin_mask must not emit RuntimeWarning or fake 0 cm walls!
        m_spec = {"id": "adv1", "frame": "home_ned", "tasks": [{"type": "goto", "n": 4.0, "e": 0.0, "agl": 1.05}]}
        nav_t = mn.MissionNav(m_spec)
        obs_base = {
            "t": 10.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "home": {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True},
            "bins": bins_open, "bins_fresh": True, "fresh": True, "pilot_override": False,
        }
        act_nt = nav_t.step_exec(dict(obs_base, t=NAN))
        _assert_all_finite_tree(act_nt, "MissionNav.step_exec(t=NAN)", "MC-W4-BUG-1c")
        self.assertTrue(nav_t._task_start_t is None or math.isfinite(float(nav_t._task_start_t)),
                        "MC-W4-BUG-1c MissionNav._task_start_t poisoned to %r by obs['t']=NaN!" % (nav_t._task_start_t,))

        nav_pv = mn.MissionNav(m_spec, planner_cfg={"setpoint_mode": "pos_vel_ned"})
        obs_pv = dict(obs_base, bins=np.full(op.NB, 600, dtype=np.uint16),
                      home={"n": 0.0, "e": 0.0, "d": NAN, "h_ground": 0.0, "valid": True})
        nav_pv.step_exec(obs_pv)
        act_pv = nav_pv.step_exec(dict(obs_pv, t=10.1))
        _assert_all_finite_tree(act_pv, "MissionNav(pos_vel_ned, home.d=NAN)", "MC-W4-BUG-1c")

        nav_b = mn.MissionNav(m_spec)
        b_mix = np.full(op.NB, 400.0, dtype=np.float64)
        b_mix[0] = 170.0
        b_mix[10] = NAN
        b_mix[11] = INF
        b_mix[12] = -50.0
        with warnings.catch_warnings(record=True) as caught_b:
            warnings.simplefilter("always", RuntimeWarning)
            act_b = nav_b.step_exec(dict(
                obs_base, bins=b_mix,
                dynamic_obs=[{"id": 1, "pn": 2.0, "pe": 0.0, "vn": -0.8, "ve": 0.0, "r": 0.3}],
            ))
        self.assertEqual(len(caught_b), 0, "MC-W4-BUG-1c RuntimeWarning in MissionNav uint16 cast: %r" % caught_b)
        _assert_all_finite_tree(act_b, "MissionNav(nan_bins+dyn_obs)", "MC-W4-BUG-1c")

    def test_wave4_coupled_rl_cbf_qp_shield_and_depth_memory(self):
        """Wave-4: rl_policy_np.SafetyShield(mode='cbf_qp') + DepthObstacleMemory adversarial NaN/Inf/pinch
        invariants (MC-W4-BUG-2a/2b)."""
        # MC-W4-BUG-2a: SafetyShield & solve_2d_halfplane_qp on INF / huge finite extra_lines & corner pinch
        sh = rlp.SafetyShield(mode="cbf_qp")
        db_ok = np.full(rlp.N_DEPTH, 4.0, dtype=np.float32)
        lb_ok = np.full(rlp.N_LIDAR, 4.0, dtype=np.float32)
        sv_inf, nr_inf, rm_inf, _ = sh.filter_vel([0.5, 0.0], db_ok, lb_ok, vmax=1.0, extra_lines=[(0.0, INF, 1.0, 0.0)])
        self.assertTrue(np.all(np.isfinite(sv_inf)) and math.isfinite(nr_inf) and math.isfinite(rm_inf),
                        "MC-W4-BUG-2a SafetyShield emitted non-finite %r on INF extra_line!" % (sv_inf,))
        vx_b, vy_b, _ = rlp.solve_2d_halfplane_qp(0.5, 0.0, [(1e160, 0.0, 0.0, 1.0)], 1.0)
        self.assertTrue(math.isfinite(vx_b) and math.isfinite(vy_b),
                        "MC-W4-BUG-2a rl_policy_np.solve_2d_halfplane_qp overflowed to (%r, %r)!" % (vx_b, vy_b))
        sv_p, _, _, act_p = sh.filter_vel([1.0, 0.5], np.full(rlp.N_DEPTH, 0.35), np.full(rlp.N_LIDAR, 0.35), vmax=1.0)
        self.assertTrue(np.all(np.isfinite(sv_p)) and float(np.hypot(sv_p[0], sv_p[1])) <= 1.0 + 1e-4 and act_p)
        # RT3-01b/02b: 0.0 m contact stop & 1.40 m narrow-corridor hover no-fling
        sv_z, _, _, act_z = sh.filter_vel([1.0, 0.0], db_ok, np.zeros(rlp.N_LIDAR, dtype=np.float32), vmax=2.0)
        self.assertLessEqual(float(np.hypot(sv_z[0], sv_z[1])), 1e-5)
        self.assertTrue(act_z)
        lr_140 = np.full(rlp.N_LIDAR, 5.0, dtype=np.float32)
        for k_s in (7, 8, 23, 24):
            lr_140[k_s] = 0.70
        sv_nc, _, _, _ = sh.filter_vel([0.0, 0.0], db_ok, lr_140, vmax=2.0)
        self.assertLessEqual(float(np.hypot(sv_nc[0], sv_nc[1])), 0.05,
                             "RT3-01b SafetyShield flung hovering drone in 1.40 m corridor: %r" % (sv_nc,))

        # MC-W4-BUG-2b: DepthObstacleMemory non-finite pose/yaw must NOT crash with ValueError
        dm = rlp.DepthObstacleMemory(ttl_s=10.0, max_cells=128)
        b_out = dm.update_bins72(10.0, NAN, 0.0, 0.0, 1.0, np.full(op.NB, 150.0))
        self.assertTrue(np.all(np.isfinite(b_out)))
        b_out2 = dm.update_bins72(10.1, 0.0, 0.0, NAN, 1.0, np.full(op.NB, 150.0))
        self.assertTrue(np.all(np.isfinite(b_out2)))
        m_cm, m_d32 = dm.update_depth32(10.2, NAN, 0.0, 0.0, 1.0, np.full(rlp.N_DEPTH, 1.5))
        self.assertTrue(np.all(np.isfinite(m_cm)) and m_d32.size == rlp.N_DEPTH)
        self.assertLessEqual(dm.count, dm.max_cells)

    def test_wave4_coupled_rth_180deg_branch_cut_with_obs_filter(self):
        """Wave-4: Return +-180 deg yaw branch-cut hysteresis across transit, align, AND near_home_creep
        (MC-W4-BUG-3), plus detour-exit clearance hysteresis with live ObstacleFilter."""
        of = op.ObstacleFilter(max_cm=800, alpha=0.55, hold_s=0.30, release_cms=250.0)
        raw_clear = np.full(op.NB, 400, dtype=np.uint16)

        # 1. Transit (5.0 m away, facing 180 deg opposite home with +-1.5 deg yaw jitter across +-pi)
        r_tr = rth_mod.Return(0.0, height=1.05)
        r_tr.phase = "return"
        yr_tr = []
        for k in range(20):
            t = 100.0 + 0.05 * k
            yaw = 0.025 if (k % 2 == 0) else -0.025
            bins = of.update(raw_clear, yaw, t)
            v = r_tr.step(t, np.array([-5.0, 0.0]), yaw, 1.05, bins)
            self.assertTrue(np.all(np.isfinite(v)))
            yr_tr.append(float(v[3]))
        self.assertTrue(all(x > 0.1 for x in yr_tr) or all(x < -0.1 for x in yr_tr),
                        "Transit +-180 deg branch-cut flip-flopped yaw_rate: %r" % yr_tr[:8])

        # 2. near_home_creep (<= 0.75 m from home, arriving facing 180 deg opposite landing heading! MC-W4-BUG-3)
        r_nh = rth_mod.Return(math.pi, height=1.05)
        r_nh.phase = "return"
        yr_nh = []
        for k in range(16):
            t = 200.0 + 0.05 * k
            yaw = 0.02 if (k % 2 == 0) else -0.02
            v = r_nh.step(t, np.array([0.55, 0.0]), yaw, 1.05, raw_clear)
            self.assertTrue(np.all(np.isfinite(v)))
            yr_nh.append(float(v[3]))
        # Since 6a95e1c the yaw is held here without a locked pad (flight #13: 150-230 deg spins over home)
        self.assertEqual(yr_nh, [0.0] * 16, "near_home_creep turned without a locked pad: %r" % yr_nh[:8])

        # 3. align phase over home facing 180 deg opposite landing heading
        r_al = rth_mod.Return(math.pi, height=1.05)
        r_al.phase = "align"
        yr_al = []
        for k in range(16):
            t = 300.0 + 0.05 * k
            yaw = 0.02 if (k % 2 == 0) else -0.02
            v = r_al.step(t, np.array([0.05, 0.0]), yaw, 1.05, raw_clear)
            self.assertTrue(np.all(np.isfinite(v)))
            yr_al.append(float(v[3]))
        self.assertTrue(all(x > 0.1 for x in yr_al) or all(x < -0.1 for x in yr_al),
                        "align phase +-180 deg branch-cut flip-flopped yaw_rate: %r" % yr_al[:8])

        # 4. Detour-exit clearance hysteresis: while in 'detour' > 0.80 m from home, a marginal 2.85 m
        #    bin (< 2.8 + 0.20 = 3.00 m hysteresis) must NOT cause 20 Hz chatter back into 'return'
        r_dt = rth_mod.Return(0.0, height=1.05)
        r_dt.phase = "detour"
        bins_edge = np.full(op.NB, 450, dtype=np.uint16)
        bins_edge[0] = 285  # s_dir ~ 2.85 - standoff < 2.80 + 0.20 -> must stay in 'detour'
        phases_dt = []
        for k in range(10):
            bins_edge[0] = 285 if (k % 2 == 0) else 292
            v = r_dt.step(400.0 + 0.05 * k, np.array([4.0, 0.0]), 0.0, 1.05, bins_edge)
            self.assertTrue(np.all(np.isfinite(v)))
            phases_dt.append(r_dt.phase)
        self.assertTrue(all(p == "detour" for p in phases_dt),
                        "Detour-exit hysteresis chattered on 5-deg marginal edge: %r" % phases_dt)


if __name__ == "__main__":
    unittest.main()
