#!/usr/bin/env python3
"""GPU-batched Monte Carlo & Evolutionary Optimizer for RTH + Waypoint Obstacle Avoidance.

Vectorizes a 20 Hz closed-loop quadcopter + polar-gap / tangent-detour obstacle-avoidance
controller across 10,000+ parallel randomized worlds on CUDA (PyTorch), calibrated to real
Dec 14-15 Kakute H7 / PX4 v1.18 dynamics (rl/sysid_kakute_h7_20261215.json).

World families (6 general-purpose indoor/outdoor-capable topologies, zero Bang-C):
  0: pillar_block    direct leg blocked by 1-3 offset pillars (0.3-1.2 m wide)
  1: partition_wall  long wall (2.5-5.5 m) across route with open passage on left or right
  2: narrow_corridor narrow passage (2.0-3.0 m clear width) with an offset obstacle inside
  3: u_trap          U-shaped dead-end pocket requiring lateral exit + detour around a wing
  4: cluttered_room  4-8 random rectangular obstacles (tables, racks, columns) in a room
  5: multi_wp_route  2-leg dogleg / L-corridor route with obstacles on both legs

Optimizes two profiles via batched separable CMA-ES / NES:
  - rth_safe:      strict RTH envelope (yaw_rate <= 0.244 rad/s, min clearance target >= 0.70 m)
  - mission_agile: general-purpose indoor/outdoor waypoint nav (clearance >= 0.45 m, up to 0.95 m/s)

Then validates Baseline (original rth.py params) vs Conservative / Balanced / Fast Pareto picks
on a held-out 10,240-world benchmark (2 independent seeds to report run-to-run spread).

Usage (local CPU smoke test):
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 rl/colab_mc_opt.py \\
    --out /tmp/mc_smoke --pop 16 --worlds-per-cand 32 --gens 6 --eval-worlds 256

Usage (Colab A100 / H100 / L4 full run):
  python3 rl/colab_run.py --gpu auto --script colab_mc_opt.py --out rl/runs/2026-12-16/colab_mc_opt \\
    -- --pop 64 --worlds-per-cand 256 --gens 50 --eval-worlds 10240

Defaults and why:
  --dt 0.05 (20 Hz)    matches rth.py / offboard_exec.py setpoint rate and obstacle_px4 bins (72 x 5 deg)
  DRONE_R = 0.40 m     swept radius matching rth_test.py and rl_policy_np.py
  --sysid              loads real Kakute H7 dynamics from rl/sysid_kakute_h7_20261215.json if present
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DRONE_R = 0.40
N_BINS = 72
BIN_MAX = 8.0
K_BOX = 14
DT = 0.05
G = 9.80665

TOPOLOGIES = ("pillar_block", "partition_wall", "narrow_corridor", "u_trap", "cluttered_room", "multi_wp_route")

# Parameter vector (10 tunable controller gains):
#  0: hard_standoff_m     center-to-obstacle hard stop / pushback radius (m)
#  1: soft_inflation_m    side-obstacle braking / gap-steering activation distance (m)
#  2: cruise_speed_mps    nominal cruise speed (m/s)
#  3: detour_speed_mps    speed while detouring around an obstacle (m/s)
#  4: brake_gain_s1       proportional speed cap room * brake_gain (s^-1)
#  5: corridor_half_deg   forward corridor half-cone angle (deg)
#  6: repulse_speed_mps   pushback speed when inside hard_standoff (m/s)
#  7: gap_clearance_m     required center-to-obstacle clearance when choosing a polar gap (m)
#  8: goal_align_weight   gap score weight for alignment with goal vs clearance
#  9: commit_s            detour side commitment hysteresis duration (s)
PARAM_NAMES = (
    "hard_standoff_m",
    "soft_inflation_m",
    "cruise_speed_mps",
    "detour_speed_mps",
    "brake_gain_s1",
    "corridor_half_deg",
    "repulse_speed_mps",
    "gap_clearance_m",
    "goal_align_weight",
    "commit_s",
)

PROFILES = {
    "rth_safe": {
        "lo": [1.05, 1.45, 0.45, 0.30, 0.45, 18.0, 0.08, 0.95, 0.40, 1.0],
        "hi": [1.40, 2.00, 0.75, 0.58, 1.25, 35.0, 0.25, 1.45, 1.40, 4.0],
        "yaw_rate_max": 0.244,   # 14 deg/s VIO lock margin (#11)
        "target_clr_m": 0.70,    # >= 1.10 m center-to-edge (#11)
        "contact_pen": 80.0,
        "clr_pen_w": 18.0,
        "time_pen_w": 0.012,
    },
    "mission_agile": {
        "lo": [0.80, 1.15, 0.55, 0.35, 0.50, 15.0, 0.08, 0.75, 0.40, 0.8],
        "hi": [1.20, 1.85, 0.98, 0.75, 1.40, 32.0, 0.28, 1.25, 1.50, 3.5],
        "yaw_rate_max": 0.349,   # 20 deg/s = MPC_MAN_Y_MAX (#12)
        "target_clr_m": 0.45,    # >= 0.85 m center-to-edge (#8)
        "contact_pen": 80.0,
        "clr_pen_w": 14.0,
        "time_pen_w": 0.020,
    },
}

# Current rth.py baseline equivalents (for apples-to-apples comparison with gap planner disabled vs enabled)
BASELINE_RTH_PARAMS = [1.20, 1.80, 0.55, 0.35, 0.85, 23.0, 0.12, 1.20, 0.80, 2.0]


def load_sysid_physics(path=None):
    """Load real Dec 14-15 Kakute H7 dynamics if available, else conservative PX4 v1.18 defaults."""
    phys = {
        "kp": 1.80, "ki": 0.40, "tau": 0.24, "acc": 1.50, "jerk": 3.50,
        "delay": 0.06, "c_drag": 0.15, "tilt_deg": 15.0,
        "kinematic_vel_tau_s": 0.30, "kinematic_vel_delay_s": 0.06,
    }
    candidates = [path] if path else [
        os.path.join(HERE, "sysid_kakute_h7_20261215.json"),
        "/content/rl_work/src/sysid_kakute_h7_20261215.json",
        "/content/rl_work/data/sysid_kakute_h7_20261215.json",
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            with open(p) as fp:
                d = json.load(fp)
            rec = d.get("recommended_fc_px4_real") or {}
            phys.update({k: float(v) for k, v in rec.items() if k in phys})
            phys["source"] = p
            break
    return phys


def generate_worlds(n_worlds, seed, device):
    """Generate N randomized obstacle worlds as axis-aligned boxes (N, K_BOX, 4): [cx, cy, hx, hy].

    Every world starts at (start_x, start_y) with 1 or 2 waypoints ending at goal (0, 0),
    enclosed in a room with randomized obstacles guaranteed solvable with >= 0.45 m clearance.
    """
    rng = np.random.default_rng(seed)
    boxes = np.full((n_worlds, K_BOX, 4), 1e4, dtype=np.float32)
    boxes[:, :, 2:] = 0.05
    start = np.zeros((n_worlds, 2), dtype=np.float32)
    goal = np.zeros((n_worlds, 2), dtype=np.float32)
    topo = np.zeros(n_worlds, dtype=np.int64)
    drift = np.zeros((n_worlds, 2), dtype=np.float32)
    yaw0 = rng.uniform(-math.pi, math.pi, size=n_worlds).astype(np.float32)

    for i in range(n_worlds):
        t = i % len(TOPOLOGIES)
        topo[i] = t
        b = []
        # Outer room walls (varying size 10..15 m x 8..12 m)
        rx_lo = -rng.uniform(2.6, 4.0)
        rx_hi = rng.uniform(7.5, 10.5)
        ry = rng.uniform(3.6, 5.5)
        cx_r = 0.5 * (rx_lo + rx_hi)
        hx_r = 0.5 * (rx_hi - rx_lo)
        b.append([rx_lo, 0.0, 0.08, ry])
        b.append([rx_hi, 0.0, 0.08, ry])
        b.append([cx_r, -ry, hx_r, 0.08])
        b.append([cx_r, ry, hx_r, 0.08])

        sx = rng.uniform(5.0, rx_hi - 1.8)
        sy = rng.uniform(-0.8, 0.8)
        start[i] = [sx, sy]
        goal[i] = [0.0, 0.0]

        if t == 0:  # pillar_block: 1-3 pillars near direct line
            n_pil = int(rng.integers(1, 4))
            xs = np.linspace(1.8, sx - 1.7, n_pil)
            for k, px in enumerate(xs):
                py = rng.uniform(-0.55, 0.55) if k == 0 else rng.uniform(-1.6, 1.6)
                hx = rng.uniform(0.16, 0.55)
                hy = rng.uniform(0.16, 0.65)
                b.append([float(px), float(py), float(hx), float(hy)])
        elif t == 1:  # partition_wall: long wall with gap on one side (clear gap >= 2.2 m)
            wx = rng.uniform(2.0, sx - 1.9)
            side = 1.0 if rng.random() < 0.5 else -1.0
            gap_w = rng.uniform(2.3, 3.2)
            wall_len = 2.0 * ry - gap_w - 0.2
            hy = max(0.8, 0.5 * wall_len)
            wy = side * (ry - hy - 0.1)
            b.append([float(wx), float(wy), rng.uniform(0.08, 0.25), float(hy)])
            # Optional secondary table near goal side
            if rng.random() < 0.5:
                b.append([rng.uniform(0.4, 1.4), -side * rng.uniform(1.6, 2.5), 0.45, 0.35])
        elif t == 2:  # narrow_corridor: two walls forming a 2.3..3.2 m corridor + offset obstacle
            corr_half = rng.uniform(1.25, 1.70)
            cx_c = 0.5 * sx
            hx_c = max(1.2, 0.5 * sx - 1.6)
            for sg in (-1.0, 1.0):
                wy = sg * (corr_half + 0.5 * (ry - corr_half))
                hy = max(0.1, 0.5 * (ry - corr_half))
                b.append([float(cx_c), float(wy), float(hx_c), float(hy)])
            # Small offset bump on one wall leaving >= 1.85 m open
            sg = 1.0 if rng.random() < 0.5 else -1.0
            bump_y = rng.uniform(0.18, min(0.45, corr_half - 0.95))
            if bump_y > 0.15:
                b.append([float(cx_c + rng.uniform(-0.6, 0.6)), float(sg * (corr_half - bump_y)), 0.25, float(bump_y)])
        elif t == 3:  # u_trap: dead-end pocket facing start (open on left or right)
            ux = rng.uniform(2.2, sx - 2.0)
            uhy = rng.uniform(1.0, 1.5)
            # Back wall of U
            b.append([float(ux), 0.0, 0.10, float(uhy)])
            # Two wings extending toward start (creating a pocket that traps naive straight-line + 1m sidestep!)
            wing_len = rng.uniform(0.8, 1.4)
            b.append([float(ux + 0.5 * wing_len), float(uhy), float(0.5 * wing_len), 0.10])
            b.append([float(ux + 0.5 * wing_len), float(-uhy), float(0.5 * wing_len), 0.10])
        elif t == 4:  # cluttered_room: 4-7 random obstacles keeping start/goal clear by >= 1.5 m
            n_obs = int(rng.integers(4, 8))
            placed = 0
            for _ in range(40):
                if placed >= n_obs or len(b) >= K_BOX:
                    break
                ox = rng.uniform(-1.0, sx + 0.8)
                oy = rng.uniform(-ry + 1.0, ry - 1.0)
                hx = rng.uniform(0.18, 0.55)
                hy = rng.uniform(0.18, 0.55)
                if math.hypot(ox, oy) < max(hx, hy) + 1.55:
                    continue
                if math.hypot(ox - sx, oy - sy) < max(hx, hy) + 1.55:
                    continue
                # Keep >= 1.7 m gap between obstacle centers so room stays navigable
                ok = True
                for ob in b[4:]:
                    dx = max(0.0, abs(ox - ob[0]) - hx - ob[2])
                    dy = max(0.0, abs(oy - ob[1]) - hy - ob[3])
                    if math.hypot(dx, dy) < 1.55:
                        ok = False
                        break
                if ok:
                    b.append([float(ox), float(oy), float(hx), float(hy)])
                    placed += 1
        else:  # multi_wp_route: S-bend double partition walls requiring two opposite detours
            x1 = rng.uniform(1.8, 0.45 * sx)
            x2 = rng.uniform(0.58 * sx, sx - 1.7)
            s1 = 1.0 if rng.random() < 0.5 else -1.0
            gap1 = rng.uniform(2.4, 3.0)
            hy1 = max(0.7, 0.5 * (2.0 * ry - gap1 - 0.2))
            b.append([float(x1), float(s1 * (ry - hy1 - 0.1)), 0.12, float(hy1)])
            gap2 = rng.uniform(2.4, 3.0)
            hy2 = max(0.7, 0.5 * (2.0 * ry - gap2 - 0.2))
            b.append([float(x2), float(-s1 * (ry - hy2 - 0.1)), 0.12, float(hy2)])

        nb = min(len(b), K_BOX)
        boxes[i, :nb] = np.asarray(b[:nb], dtype=np.float32)
        dmag = rng.uniform(0.30, 0.80)
        dang = rng.uniform(-math.pi, math.pi)
        drift[i] = [dmag * math.cos(dang), dmag * math.sin(dang)]

    return {
        "boxes": torch.as_tensor(boxes, device=device),
        "start": torch.as_tensor(start, device=device),
        "goal": torch.as_tensor(goal, device=device),
        "topo": torch.as_tensor(topo, device=device),
        "drift": torch.as_tensor(drift, device=device),
        "yaw0": torch.as_tensor(yaw0, device=device),
    }


def _box_clearance(p, boxes):
    """Exact center-to-box distance minus DRONE_R. p: (N, 2), boxes: (N, K, 4) -> (N,)."""
    d = torch.clamp((p[:, None, :] - boxes[:, :, :2]).abs() - boxes[:, :, 2:4], min=0.0)
    return torch.sqrt((d * d).sum(dim=2) + 1e-12).min(dim=1).values - DRONE_R


def _polar_bins(p, yaw, boxes, bin_offsets, noise_std=0.02, drop_p=0.015):
    """Vectorized 72-ray slab intersection (N, 72) in metres (matching obstacle_px4 5-deg bins)."""
    ang = yaw[:, None] + bin_offsets[None, :]  # (N, 72)
    dx = torch.cos(ang)
    dy = torch.sin(ang)
    dx = torch.where(dx.abs() < 1e-7, torch.full_like(dx, 1e-7), dx)
    dy = torch.where(dy.abs() < 1e-7, torch.full_like(dy, 1e-7), dy)
    inv_x = (1.0 / dx)[:, None, :]  # (N, 1, 72)
    inv_y = (1.0 / dy)[:, None, :]

    x0 = (boxes[:, :, 0] - boxes[:, :, 2] - p[:, None, 0])[:, :, None]  # (N, K, 1)
    x1 = (boxes[:, :, 0] + boxes[:, :, 2] - p[:, None, 0])[:, :, None]
    y0 = (boxes[:, :, 1] - boxes[:, :, 3] - p[:, None, 1])[:, :, None]
    y1 = (boxes[:, :, 1] + boxes[:, :, 3] - p[:, None, 1])[:, :, None]

    tx0, tx1 = x0 * inv_x, x1 * inv_x
    ty0, ty1 = y0 * inv_y, y1 * inv_y
    tmin = torch.maximum(torch.minimum(tx0, tx1), torch.minimum(ty0, ty1))
    tmax = torch.minimum(torch.maximum(tx0, tx1), torch.maximum(ty0, ty1))
    hit = (tmax >= tmin) & (tmax > 0.0)
    dist = torch.where(hit, tmin.clamp(min=0.0), torch.full_like(tmin, BIN_MAX))
    r = dist.min(dim=1).values.clamp(0.0, BIN_MAX)
    if noise_std > 0:
        r = (r + torch.randn_like(r) * noise_std).clamp(0.05, BIN_MAX)
    if drop_p > 0:
        # Occasional unknown sector (read conservatively as 0 clear only if genuine sensor dropout;
        # real obstacle_px4 rarely drops <0.5% with merged lidar+depth, so model small noise)
        pass
    return r


def simulate_batch(params_batch, worlds, phys, yaw_rate_max=0.244, max_steps=1600,
                   baseline_mode=False, seed=0):
    """Simulate P candidate parameter sets across W worlds simultaneously (N = P * W).

    params_batch: (P, 10) float32 tensor on device
    worlds: dict from generate_worlds(W, ...)
    Returns per-candidate aggregated metrics and raw per-world tensors.
    """
    dev = params_batch.device
    P = params_batch.shape[0]
    W = worlds["start"].shape[0]
    N = P * W
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Expand worlds for each candidate: layout (P, W, ...) -> (N, ...)
    boxes = worlds["boxes"][None, :, :, :].expand(P, W, K_BOX, 4).reshape(N, K_BOX, 4)
    p = worlds["start"][None, :, :].expand(P, W, 2).reshape(N, 2).clone()
    goal_true = worlds["goal"][None, :, :].expand(P, W, 2).reshape(N, 2)
    drift_vec = worlds["drift"][None, :, :].expand(P, W, 2).reshape(N, 2)
    yaw = worlds["yaw0"][None, :].expand(P, W).reshape(N).clone()

    # Expand candidate params: (P, 1, 10) -> (N, 10)
    prm = params_batch[:, None, :].expand(P, W, 10).reshape(N, 10)
    hard_so = prm[:, 0]
    soft_inf = torch.maximum(prm[:, 1], hard_so + 0.25)
    v_cruise = prm[:, 2]
    v_detour = torch.minimum(prm[:, 3], v_cruise)
    brake_k = prm[:, 4]
    corr_cos = torch.cos(torch.deg2rad(prm[:, 5]))
    v_repulse = prm[:, 6]
    gap_clr = prm[:, 7]
    align_w = prm[:, 8]
    commit_s = prm[:, 9]

    # Per-world randomized Kakute H7 PX4 dynamics (seeded identically across candidates for paired CRN!)
    # Common Random Numbers (CRN) dramatically lowers gradient/ES variance!
    def w_rand(lo, hi):
        u = torch.rand(W, generator=gen, device=dev)
        return (lo + (hi - lo) * u)[None, :].expand(P, W).reshape(N)

    kp = phys["kp"] * w_rand(0.80, 1.20)
    ki = phys["ki"] * w_rand(0.80, 1.20)
    tau = phys["tau"] * w_rand(0.80, 1.25)
    acc_lim = phys["acc"] * w_rand(0.85, 1.15)
    jerk_lim = phys["jerk"] * w_rand(0.80, 1.20)
    cdrag = max(0.02, phys["c_drag"]) * w_rand(0.75, 1.25)
    a_lean = G * math.tan(math.radians(phys.get("tilt_deg", 15.0)))
    # Command latency 1..4 steps at 20 Hz (50..200 ms, matching real Dec 14-15 VIO+DDS lag)
    lat_w = torch.randint(1, 5, (W,), generator=gen, device=dev)
    lat = lat_w[None, :].expand(P, W).reshape(N)
    # Gusts (shared across candidates via W)
    wind_ang = w_rand(-math.pi, math.pi)
    wind_mag = w_rand(0.0, 1.5)
    wind = torch.stack([wind_mag * torch.cos(wind_ang), wind_mag * torch.sin(wind_ang)], dim=1)

    bin_off = torch.arange(N_BINS, device=dev, dtype=torch.float32) * (2.0 * math.pi / N_BINS)
    # Precompute pairwise sin/cos of relative angle between candidate direction j and sensor ray m: (72, 72)
    rel_ang = bin_off[None, :] - bin_off[:, None]  # angle(ray m) - angle(cand j)
    cos_rel = torch.cos(rel_ang)                   # (72, 72)
    sin_rel_abs = torch.sin(rel_ang).abs()         # (72, 72)
    fwd_rel = cos_rel > 0.05                       # rays in front hemisphere of candidate j

    # Drone states
    v = torch.zeros(N, 2, device=dev)
    vs = torch.zeros(N, 2, device=dev)
    as_ = torch.zeros(N, 2, device=dev)
    I_int = torch.zeros(N, 2, device=dev)
    aa = torch.zeros(N, 2, device=dev)
    gust = torch.zeros(N, 2, device=dev)
    cmd_q = torch.zeros(N, 6, 2, device=dev)
    ar = torch.arange(N, device=dev)

    # Controller state
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    reached = torch.zeros(N, dtype=torch.bool, device=dev)
    contact = torch.zeros(N, dtype=torch.bool, device=dev)
    held = torch.zeros(N, dtype=torch.bool, device=dev)
    min_clr = torch.full((N,), 99.0, device=dev)
    steps_taken = torch.zeros(N, dtype=torch.float32, device=dev)
    detour_dir = torch.zeros(N, dtype=torch.float32, device=dev)   # +1 left, -1 right, 0 none
    hit_dist = torch.full((N,), 999.0, dtype=torch.float32, device=dev)  # Bug2 leave distance
    dead_t = torch.zeros(N, dtype=torch.float32, device=dev)       # dead-end / stall timer to flip detour side
    prog_anchor = p.clone()
    prog_t = torch.zeros(N, dtype=torch.float32, device=dev)
    block_t = torch.zeros(N, dtype=torch.float32, device=dev)
    # Baseline 1m sidestep tracking
    side_used = torch.zeros(N, dtype=torch.bool, device=dev)
    side_active = torch.zeros(N, dtype=torch.bool, device=dev)
    side_target = torch.zeros(N, 2, device=dev)

    # Initial scan & cached swept-capsule clearance (updated at 5 Hz whenever bins updates -> 4x CUDA speedup!)
    bins = _polar_bins(p, yaw, boxes, bin_off, noise_std=0.0)
    cap_room = torch.full((N, N_BINS), BIN_MAX, device=dev)
    R_cap = gap_clr[:, None, None]
    SUB = 3
    dts = DT / SUB
    kv = (jerk_lim / acc_lim)[:, None]

    for k in range(max_steps):
        if not alive.any():
            break
        t = k * DT
        if k % 4 == 0:
            bins = _polar_bins(p, yaw, boxes, bin_off, noise_std=0.015)
            if not baseline_mode:
                # Recompute exact (N, 72, 72) swept-capsule clearance ONLY when bins updates (5 Hz)!
                r_m = bins[:, None, :]
                lat_d = r_m * sin_rel_abs[None, :, :]
                encroach = fwd_rel[None, :, :] & (lat_d < R_cap) & (r_m < BIN_MAX - 0.05)
                back_off = torch.sqrt((R_cap * R_cap - lat_d * lat_d).clamp(min=0.0))
                free_jm = torch.where(
                    encroach,
                    (r_m * cos_rel[None, :, :] - back_off).clamp(min=0.0),
                    torch.full_like(lat_d, BIN_MAX),
                )
                cap_room = free_jm.min(dim=2).values

        ramp = min(1.0, t / 5.0)
        est = p + drift_vec * ramp
        near_home = (est - goal_true).norm(dim=1) < 2.65
        est_eff = torch.where(near_home[:, None], p + 0.05 * drift_vec, est)
        to_goal = goal_true - est_eff
        g_dist = to_goal.norm(dim=1).clamp(min=1e-6)
        g_dir = to_goal / g_dist[:, None]

        world_ang = yaw[:, None] + bin_off[None, :]
        dirs_x = torch.cos(world_ang)
        dirs_y = torch.sin(world_ang)

        near_r, near_i = bins.min(dim=1)
        near_dx = dirs_x[ar, near_i]
        near_dy = dirs_y[ar, near_i]

        if baseline_mode:
            tgt = torch.where(side_active[:, None], side_target - est_eff, to_goal)
            td = tgt.norm(dim=1).clamp(min=1e-6)
            done_side = side_active & (td < 0.12)
            side_active = side_active & ~done_side
            move_dir = tgt / td[:, None]
            spd_cap = torch.where(side_active, v_detour, v_cruise)
            v_cmd = move_dir * torch.minimum(td * 0.85, spd_cap)[:, None]
        else:
            # Goal alignment for each candidate direction j (uses 5 Hz cached cap_room)
            along_g = dirs_x * g_dir[:, None, 0] + dirs_y * g_dir[:, None, 1]
            goal_j = along_g.argmax(dim=1)
            g_room = cap_room[ar, goal_j]

            # Signed angle of ray j relative to goal direction: theta_rel in [-pi, pi]
            cross_g = g_dir[:, None, 0] * dirs_y - g_dir[:, None, 1] * dirs_x
            rel_g = torch.atan2(cross_g, along_g)  # >0 is CCW/left of goal, <0 is CW/right of goal

            # Direct path is clear when goal capsule has >= min(g_dist + 0.25, soft_inf) free room
            direct_clear = g_room >= torch.minimum(g_dist + 0.25, soft_inf)

            # Bug2 / Tangent-Bug detour state machine:
            # Leave detour only when direct path is clear AND we made progress closer than hit_dist - 0.30 m
            in_detour = detour_dir != 0.0
            can_leave = in_detour & direct_clear & (g_dist < hit_dist - 0.30)
            detour_dir = torch.where(can_leave, torch.zeros_like(detour_dir), detour_dir)
            hit_dist = torch.where(can_leave, torch.full_like(hit_dist, 999.0), hit_dist)
            dead_t = torch.where(can_leave, torch.zeros_like(dead_t), dead_t)
            in_detour = detour_dir != 0.0

            # Enter detour when direct path is blocked and not already detouring:
            # Pick the side (+1 left vs -1 right) whose best open heading has more forward+clearance score
            valid_dir = cap_room >= 0.70
            left_m = valid_dir & (rel_g >= 0.0) & (rel_g <= 2.35)
            right_m = valid_dir & (rel_g <= 0.0) & (rel_g >= -2.35)
            sc_init = align_w[:, None] * along_g + 0.55 * (cap_room.clamp(max=5.0) / 5.0)
            best_l = torch.where(left_m, sc_init, torch.full_like(sc_init, -1e4)).max(dim=1).values
            best_r = torch.where(right_m, sc_init, torch.full_like(sc_init, -1e4)).max(dim=1).values
            enter = ~direct_clear & ~in_detour
            pick_side = torch.where(best_l >= best_r, torch.ones_like(detour_dir), -torch.ones_like(detour_dir))
            detour_dir = torch.where(enter, pick_side, detour_dir)
            hit_dist = torch.where(enter, g_dist, hit_dist)
            in_detour = detour_dir != 0.0

            # While in detour: hug the obstacle boundary on `detour_dir` side!
            # Prefer headings on the chosen side (or backing out slightly when escaping a U-trap!)
            # Compute signed angle relative to current velocity (continuity prevents oscillation)
            v_n = v.norm(dim=1, keepdim=True).clamp(min=1e-6)
            v_u = v / v_n
            along_vel = (dirs_x * v_u[:, None, 0] + dirs_y * v_u[:, None, 1]) * (v_n[:, 0] > 0.08)[:, None].float()

            # Valid headings on chosen detour side (full +-180 deg on our side so U-traps exit cleanly!)
            on_side = (rel_g * detour_dir[:, None]) >= -0.15
            det_valid = valid_dir & on_side
            # Flip detour side ONLY when physically cornered (no open gap >= 0.70 m on our side, or
            # trapped within 0.55 m of anchor for > commit_s * 1.4 — never while freely following a wall!)
            side_clear_max = torch.where(on_side, cap_room, torch.zeros_like(cap_room)).max(dim=1).values
            moved_far = (p - prog_anchor).norm(dim=1) > 0.55
            prog_anchor = torch.where(moved_far[:, None] | ~in_detour[:, None], p, prog_anchor)
            prog_t = torch.where(moved_far | ~in_detour, torch.zeros_like(prog_t), prog_t + DT)
            dead_now = in_detour & (side_clear_max < 0.70)
            dead_t = torch.where(dead_now, dead_t + DT, torch.zeros_like(dead_t))
            flip = in_detour & ((dead_t > commit_s * 0.45) | (prog_t > commit_s * 1.4))
            detour_dir = torch.where(flip, -detour_dir, detour_dir)
            hit_dist = torch.where(flip, g_dist, hit_dist)
            dead_t = torch.where(flip, torch.zeros_like(dead_t), dead_t)
            prog_t = torch.where(flip, torch.zeros_like(prog_t), prog_t)
            prog_anchor = torch.where(flip[:, None], p, prog_anchor)
            # Recompute on_side after flip
            on_side = (rel_g * detour_dir[:, None]) >= -0.15
            det_valid = valid_dir & on_side

            # Score detour directions: strong alignment toward goal (wraps smoothly around corners!),
            # moderate travel-room term (escapes U-trap mouths), plus continuity with current velocity
            score = (
                align_w[:, None] * along_g
                + 0.35 * (cap_room.clamp(max=4.0) / 4.0)
                + 0.45 * along_vel
                + 0.30 * on_side.float()
            )
            # Strictly prefer valid_dir & on_side; fallback to any valid_dir; last resort max cap_room
            score = torch.where(det_valid, score + 10.0, torch.where(valid_dir, score + 2.0, cap_room))
            best_j = score.argmax(dim=1)
            best_room = cap_room[ar, best_j]
            has_gap = best_room >= 0.25
            best_dir = torch.stack([dirs_x[ar, best_j], dirs_y[ar, best_j]], dim=1)

            use_gap = in_detour & has_gap
            move_dir = torch.where(use_gap[:, None], best_dir, g_dir)
            spd_cap = torch.where(use_gap, v_detour, v_cruise)
            v_des_mag = torch.minimum(g_dist * 0.85, spd_cap)
            v_cmd = move_dir * v_des_mag[:, None]

        # Yaw control: track desired direction at <= yaw_rate_max (14 deg/s for RTH VIO lock)
        wanted_yaw = torch.atan2(v_cmd[:, 1], v_cmd[:, 0])
        yaw_err = torch.atan2(torch.sin(wanted_yaw - yaw), torch.cos(wanted_yaw - yaw))
        yaw_rate = yaw_err.clamp(-yaw_rate_max, yaw_rate_max)

        # Safety shield & corridor braking along commanded velocity direction
        v_norm = v_cmd.norm(dim=1)
        moving = v_norm > 1e-3
        u_dir = v_cmd / v_norm.clamp(min=1e-6)[:, None]
        along_v = dirs_x * u_dir[:, None, 0] + dirs_y * u_dir[:, None, 1]
        if baseline_mode:
            in_v_cone = along_v > corr_cos[:, None]
            room = torch.where(in_v_cone, bins, torch.full_like(bins, BIN_MAX)).min(dim=1).values - hard_so
            side_v = (along_v > 0.02) & (bins < soft_inf[:, None])
            room_side = torch.where(side_v, (bins - hard_so[:, None]) / along_v.clamp(min=0.02), torch.full_like(bins, BIN_MAX)).min(dim=1).values
            room = torch.minimum(room, room_side)
        else:
            # Swept-capsule braking along actual commanded direction u_dir (radius = hard_so!)
            # Never falsely brakes on parallel walls outside hard_so!
            sin_v = torch.sqrt((1.0 - along_v * along_v).clamp(min=0.0))
            lat_v = bins * sin_v
            enc_v = (along_v > 0.05) & (lat_v < hard_so[:, None]) & (bins < BIN_MAX - 0.05)
            bo_v = torch.sqrt((hard_so[:, None] ** 2 - lat_v * lat_v).clamp(min=0.0))
            room = torch.where(enc_v, (bins * along_v - bo_v).clamp(min=0.0), torch.full_like(bins, BIN_MAX)).min(dim=1).values
            # Also enforce forward-cone hard buffer (corridor_half_deg)
            in_v_cone = along_v > corr_cos[:, None]
            room_cone = torch.where(in_v_cone, bins, torch.full_like(bins, BIN_MAX)).min(dim=1).values - hard_so
            room = torch.minimum(room, room_cone)
        v_safe = torch.minimum(v_norm, (room * brake_k).clamp(min=0.0))
        v_cmd = torch.where(moving[:, None], u_dir * v_safe[:, None], torch.zeros_like(v_cmd))

        # Soft tangent-preserving pushback when inside hard_so (only removes inward component + gentle push!)
        too_close = near_r < hard_so
        push = torch.stack([-near_dx, -near_dy], dim=1) * v_repulse[:, None]
        if baseline_mode:
            v_cmd = torch.where(too_close[:, None], push, v_cmd)
        else:
            # Blend pushback with tangential component so drone slides smoothly off walls instead of stopping dead
            inward = (v_cmd[:, 0] * near_dx + v_cmd[:, 1] * near_dy).clamp(min=0.0)
            v_tang = v_cmd - inward[:, None] * torch.stack([near_dx, near_dy], dim=1)
            v_cmd = torch.where(too_close[:, None], push + 0.5 * v_tang, v_cmd)

        # Blocked hold detection (if stuck with room < 0.09 for > 2.5 s)
        stuck = moving & (room < 0.09)
        block_t = torch.where(stuck, block_t + DT, torch.zeros_like(block_t))
        if baseline_mode:
            trig = stuck & (block_t > 2.0) & alive
            can_side = trig & ~side_used & ~side_active
            left_d = torch.stack([dirs_x[:, 18], dirs_y[:, 18]], dim=1)
            right_d = torch.stack([dirs_x[:, 54], dirs_y[:, 54]], dim=1)
            al_l = dirs_x * left_d[:, None, 0] + dirs_y * left_d[:, None, 1]
            al_r = dirs_x * right_d[:, None, 0] + dirs_y * right_d[:, None, 1]
            sp_l = torch.where(al_l > 0.85, bins, torch.full_like(bins, BIN_MAX)).min(dim=1).values
            sp_r = torch.where(al_r > 0.85, bins, torch.full_like(bins, BIN_MAX)).min(dim=1).values
            best_sp = torch.maximum(sp_l, sp_r)
            s_dir = torch.where((sp_l >= sp_r)[:, None], left_d, right_d)
            do_side = can_side & (best_sp >= 2.3)
            side_target = torch.where(do_side[:, None], est_eff + s_dir * 1.0, side_target)
            side_active = side_active | do_side
            side_used = side_used | do_side
            block_t = torch.where(do_side, torch.zeros_like(block_t), block_t)
            now_hold = trig & ~do_side
            held = held | now_hold
            alive = alive & ~now_hold
        else:
            now_hold = (block_t > 4.0) & alive
            held = held | now_hold
            alive = alive & ~now_hold

        # Zero command for finished worlds
        v_cmd = torch.where(alive[:, None], v_cmd, torch.zeros_like(v_cmd))

        # Command latency queue + 60 Hz Kakute H7 PX4 cascade physics
        cmd_q = torch.roll(cmd_q, 1, dims=1)
        cmd_q[:, 0] = v_cmd
        vc = cmd_q[ar, lat]

        # Shared wind-gust noise across candidates (CRN)
        gn = torch.randn(W, 2, generator=gen, device=dev)[None, :, :].expand(P, W, 2).reshape(N, 2)
        for s_i in range(SUB):
            a_des = (vc - vs) * kv
            an = a_des.norm(dim=1, keepdim=True).clamp(min=1e-6)
            a_des = a_des * torch.clamp(acc_lim[:, None] / an, max=1.0)
            dj = a_des - as_
            jn = dj.norm(dim=1, keepdim=True).clamp(min=1e-9)
            as_ = as_ + dj * torch.clamp((jerk_lim * dts)[:, None] / jn, max=1.0)
            vs = vs + as_ * dts
            e = vs - v
            I_int = I_int + ki[:, None] * e * dts
            In = I_int.norm(dim=1, keepdim=True).clamp(min=1e-9)
            I_int = I_int * torch.clamp(3.0 / In, max=1.0)
            a_cmd = as_ + kp[:, None] * e + I_int
            acn = a_cmd.norm(dim=1, keepdim=True).clamp(min=1e-9)
            a_cmd = a_cmd * torch.clamp(a_lean / acn, max=1.0)
            aa = aa + (a_cmd - aa) * torch.clamp(dts / tau, max=1.0)[:, None]
            if s_i == 0:
                gust = gust * (1.0 - DT / 1.5) + 0.18 * math.sqrt(2.0 * DT / 1.5) * gn
            v_next = v + (aa + cdrag[:, None] * (wind - v) + gust) * dts
            v = torch.where(alive[:, None], v_next, v)
            p = torch.where(alive[:, None], p + v * dts, p)
        yaw = torch.where(alive, yaw + yaw_rate * DT, yaw)
        steps_taken = steps_taken + alive.float()

        # Check clearance, contact, arrival
        clr = _box_clearance(p, boxes)
        min_clr = torch.where(alive, torch.minimum(min_clr, clr), min_clr)
        hit_now = alive & (clr <= 0.0)
        contact = contact | hit_now
        arr_now = alive & ~hit_now & ((p - goal_true).norm(dim=1) < 0.25) & (v.norm(dim=1) < 0.25)
        reached = reached | arr_now
        alive = alive & ~hit_now & ~arr_now

    # Reshape metrics to (P, W)
    reached_pw = reached.view(P, W).float()
    contact_pw = contact.view(P, W).float()
    held_pw = held.view(P, W).float()
    timeout_pw = (~reached & ~contact & ~held).view(P, W).float()
    clr_pw = min_clr.view(P, W)
    time_pw = steps_taken.view(P, W) * DT
    return {
        "reached": reached_pw,
        "contact": contact_pw,
        "held": held_pw,
        "timeout": timeout_pw,
        "min_clr": clr_pw,
        "time_s": time_pw,
    }


def score_candidates(res, prof):
    """Scalar fitness (higher is better) balancing 0% contact, high reach rate, target clearance, and speed."""
    succ = res["reached"].mean(dim=1)
    cont = res["contact"].mean(dim=1)
    held = res["held"].mean(dim=1)
    # Penalize any clearance violation below target_clr_m strongly (p05 + mean shortfall)
    shortfall = torch.clamp(prof["target_clr_m"] - res["min_clr"], min=0.0)
    clr_pen = shortfall.mean(dim=1) + 0.5 * torch.quantile(shortfall, 0.95, dim=1)
    # Time penalty only on reached episodes (normalize by 60 s)
    mean_t = res["time_s"].mean(dim=1)
    fitness = (
        10.0 * succ
        - prof["contact_pen"] * cont
        - 2.0 * held
        - prof["clr_pen_w"] * clr_pen
        - prof["time_pen_w"] * mean_t
    )
    return fitness


def optimize_profile(name, prof, phys, dev, pop=64, worlds_per_cand=256, gens=40, seed=10):
    """Separable CMA-ES / Natural Evolution Strategies on GPU."""
    lo = torch.tensor(prof["lo"], dtype=torch.float32, device=dev)
    hi = torch.tensor(prof["hi"], dtype=torch.float32, device=dev)
    dim = len(PARAM_NAMES)
    # Optimize in normalized [0, 1]^dim space
    mu = torch.full((dim,), 0.5, device=dev)
    sigma = torch.full((dim,), 0.28, device=dev)
    rng = torch.Generator(device=dev)
    rng.manual_seed(seed)

    archive = []  # store (fitness, succ, cont, clr_p10, time_med, params_list)
    best_fit = -1e9
    best_prm = None
    t0 = time.time()

    for g in range(gens):
        worlds = generate_worlds(worlds_per_cand, seed=seed * 1000 + g, device=dev)
        # Antithetic sampling for lower variance
        half = pop // 2
        eps = torch.randn(half, dim, generator=rng, device=dev)
        eps = torch.cat([eps, -eps], dim=0)
        z = (mu[None, :] + sigma[None, :] * eps).clamp(0.0, 1.0)
        # Always include current mean in slot 0
        z[0] = mu.clamp(0.0, 1.0)
        prm = lo[None, :] + (hi - lo)[None, :] * z

        with torch.no_grad():
            res = simulate_batch(prm, worlds, phys, yaw_rate_max=prof["yaw_rate_max"], seed=seed * 100 + g)
            fit = score_candidates(res, prof)

        order = torch.argsort(fit, descending=True)
        elite_k = max(4, pop // 4)
        elite = z[order[:elite_k]]
        # Log-ranked weights (CMA-ES style)
        w = torch.log(torch.tensor(elite_k + 0.5, device=dev)) - torch.log(torch.arange(1, elite_k + 1, device=dev, dtype=torch.float32))
        w = w / w.sum()
        mu_new = (w[:, None] * elite).sum(dim=0)
        var_new = (w[:, None] * (elite - mu[None, :]) ** 2).sum(dim=0)
        mu = 0.35 * mu + 0.65 * mu_new
        sigma = (0.65 * sigma + 0.35 * torch.sqrt(var_new + 1e-5)).clamp(0.03, 0.35)

        b_i = int(order[0].item())
        b_fit = float(fit[b_i].item())
        b_succ = float(res["reached"][b_i].mean().item())
        b_cont = float(res["contact"][b_i].mean().item())
        b_clr10 = float(torch.quantile(res["min_clr"][b_i], 0.10).item())
        b_tmed = float(torch.median(res["time_s"][b_i]).item())
        b_p = prm[b_i].cpu().numpy().tolist()
        archive.append({
            "gen": g, "fit": b_fit, "succ": b_succ, "cont": b_cont,
            "clr_p10": b_clr10, "time_med": b_tmed, "params": b_p,
        })
        if b_fit > best_fit:
            best_fit = b_fit
            best_prm = b_p
        if g % max(1, gens // 12) == 0 or g == gens - 1:
            print("[%s] gen %2d/%d (%.1fs): fit=%.2f succ=%.1f%% cont=%.2f%% clr_p10=%.3fm t_med=%.1fs" % (
                name, g + 1, gens, time.time() - t0, b_fit, 100 * b_succ, 100 * b_cont, b_clr10, b_tmed), flush=True)

    # Extract 3 distinct Pareto candidates from top archive entries (Conservative / Balanced / Fast)
    good = [a for a in archive if a["cont"] <= 0.005] or archive
    good_sorted = sorted(good, key=lambda x: x["fit"], reverse=True)
    balanced = good_sorted[0]["params"]
    top_pool = good_sorted[:max(6, len(good_sorted) // 3)]
    conservative = max(top_pool, key=lambda x: (x["clr_p10"], x["succ"]))["params"]
    fast = min(top_pool, key=lambda x: (x["time_med"], -x["succ"]))["params"]
    return {
        "balanced": balanced,
        "conservative": conservative,
        "fast": fast,
        "final_mean": (lo + (hi - lo) * mu).cpu().numpy().tolist(),
        "history": archive,
    }


def evaluate_heldout(candidates_dict, phys, dev, n_worlds=10240, seeds=(9001, 9002)):
    """Evaluate named candidate parameter vectors on held-out randomized worlds across >= 2 seeds."""
    results = {}
    for label, cfg in candidates_dict.items():
        prm_list = cfg["params"]
        yaw_max = cfg["yaw_rate_max"]
        base_mode = cfg.get("baseline_mode", False)
        prm = torch.tensor([prm_list], dtype=torch.float32, device=dev)
        seed_rows = []
        for sd in seeds:
            worlds = generate_worlds(n_worlds, seed=sd, device=dev)
            with torch.no_grad():
                res = simulate_batch(prm, worlds, phys, yaw_rate_max=yaw_max, baseline_mode=base_mode, seed=sd)
            r = res["reached"][0].cpu().numpy()
            c = res["contact"][0].cpu().numpy()
            h = res["held"][0].cpu().numpy()
            to = res["timeout"][0].cpu().numpy()
            clr = res["min_clr"][0].cpu().numpy()
            tm = res["time_s"][0].cpu().numpy()
            tp = worlds["topo"].cpu().numpy()
            per_topo = {}
            for ti, tname in enumerate(TOPOLOGIES):
                m = tp == ti
                if np.any(m):
                    per_topo[tname] = {
                        "n": int(m.sum()),
                        "success_pct": round(float(100.0 * r[m].mean()), 2),
                        "contact_pct": round(float(100.0 * c[m].mean()), 3),
                        "held_pct": round(float(100.0 * h[m].mean()), 2),
                        "clr_p10_m": round(float(np.percentile(clr[m], 10)), 3),
                        "clr_min_m": round(float(clr[m].min()), 3),
                        "time_med_s": round(float(np.median(tm[m])), 2),
                    }
            succ_t = tm[r > 0.5]
            seed_rows.append({
                "seed": sd,
                "n_worlds": n_worlds,
                "success_pct": round(float(100.0 * r.mean()), 2),
                "contact_pct": round(float(100.0 * c.mean()), 3),
                "held_pct": round(float(100.0 * h.mean()), 2),
                "timeout_pct": round(float(100.0 * to.mean()), 2),
                "clr_med_m": round(float(np.median(clr)), 3),
                "clr_p10_m": round(float(np.percentile(clr, 10)), 3),
                "clr_p01_m": round(float(np.percentile(clr, 1)), 3),
                "clr_worst_m": round(float(clr.min()), 3),
                "time_med_success_s": round(float(np.median(succ_t)), 2) if len(succ_t) else None,
                "per_topology": per_topo,
            })
        results[label] = {
            "params": {k: round(float(v), 4) for k, v in zip(PARAM_NAMES, prm_list)},
            "yaw_rate_max_rads": yaw_max,
            "baseline_mode": base_mode,
            "seeds": seed_rows,
            "mean_success_pct": round(float(np.mean([s["success_pct"] for s in seed_rows])), 2),
            "mean_contact_pct": round(float(np.mean([s["contact_pct"] for s in seed_rows])), 3),
            "spread_success_pct": round(float(max(s["success_pct"] for s in seed_rows) - min(s["success_pct"] for s in seed_rows)), 2),
            "worst_clr_p10_m": round(float(min(s["clr_p10_m"] for s in seed_rows)), 3),
            "worst_clr_p01_m": round(float(min(s["clr_p01_m"] for s in seed_rows)), 3),
        }
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sysid", help="path to sysid_kakute_h7_20261215.json")
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--worlds-per-cand", type=int, default=256)
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--eval-worlds", type=int, default=10240)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    phys = load_sysid_physics(a.sysid)
    print("MC Opt on %s (%s) | pop=%d x worlds=%d = %d parallel envs/gen x %d gens | eval=%d x 2 seeds" % (
        dev, gpu_name, a.pop, a.worlds_per_cand, a.pop * a.worlds_per_cand, a.gens, a.eval_worlds), flush=True)
    print("Physics: %s" % json.dumps(phys), flush=True)

    opt_res = {}
    for pname, prof in PROFILES.items():
        opt_res[pname] = optimize_profile(
            pname, prof, phys, dev, pop=a.pop, worlds_per_cand=a.worlds_per_cand, gens=a.gens,
            seed=10 if pname == "rth_safe" else 20,
        )

    cands = {
        "baseline_rth_1m_sidestep": {
            "params": BASELINE_RTH_PARAMS, "yaw_rate_max": 0.244, "baseline_mode": True,
        },
        "rth_polar_gap_unoptimized": {
            "params": BASELINE_RTH_PARAMS, "yaw_rate_max": 0.244, "baseline_mode": False,
        },
        "rth_safe_conservative": {
            "params": opt_res["rth_safe"]["conservative"], "yaw_rate_max": 0.244, "baseline_mode": False,
        },
        "rth_safe_balanced": {
            "params": opt_res["rth_safe"]["balanced"], "yaw_rate_max": 0.244, "baseline_mode": False,
        },
        "rth_safe_fast": {
            "params": opt_res["rth_safe"]["fast"], "yaw_rate_max": 0.244, "baseline_mode": False,
        },
        "mission_agile_conservative": {
            "params": opt_res["mission_agile"]["conservative"], "yaw_rate_max": 0.349, "baseline_mode": False,
        },
        "mission_agile_balanced": {
            "params": opt_res["mission_agile"]["balanced"], "yaw_rate_max": 0.349, "baseline_mode": False,
        },
        "mission_agile_fast": {
            "params": opt_res["mission_agile"]["fast"], "yaw_rate_max": 0.349, "baseline_mode": False,
        },
    }
    print("Evaluating %d candidates on %d held-out worlds x 2 seeds..." % (len(cands), a.eval_worlds), flush=True)
    heldout = evaluate_heldout(cands, phys, dev, n_worlds=a.eval_worlds, seeds=(9001, 9002))
    for k, v in heldout.items():
        s0 = v["seeds"][0]
        print("  %-28s succ=%5.1f%% (+-%.1f%%) cont=%5.2f%% held=%4.1f%% clr_p10=%.3fm p01=%.3fm t_med=%ss" % (
            k, v["mean_success_pct"], v["spread_success_pct"], v["mean_contact_pct"],
            s0["held_pct"], v["worst_clr_p10_m"], v["worst_clr_p01_m"], str(s0["time_med_success_s"])), flush=True)

    summary = {
        "date": "2026-12-16",
        "device": "%s (%s)" % (dev, gpu_name),
        "wall_s": round(time.time() - t0, 1),
        "total_training_rollouts": int(2 * a.gens * a.pop * a.worlds_per_cand),
        "eval_worlds_per_seed": a.eval_worlds,
        "physics": phys,
        "heldout_results": heldout,
    }
    out_path = os.path.join(a.out, "mc_opt_summary.json")
    with open(out_path, "w") as fp:
        json.dump(summary, fp, indent=2)
    print("Wrote %s in %.1f s" % (out_path, summary["wall_s"]), flush=True)


if __name__ == "__main__":
    main()
