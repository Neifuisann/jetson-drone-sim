#!/usr/bin/env python3
"""Upgraded vectorized PyTorch navigation environment + 6-family indoor layouts + exact SafetyShield
mirror for 2026-12-17 Colab GPU autonomous indoor drone R&D.

Key R&D upgrades over rl/rlnav/env.py & rl/rlnav/general_layouts.py (while keeping 100% OBS_DIM=81
drop-in compatibility with real/jetson/rl_policy_np.py and rl_shadow.py):
  1. 6th general indoor family `narrow_pillar_corridor` (2.0-2.8 m hallway with staggered thin pillars
     and 1.65-2.10 m pinch doorways, 100% BFS-solvable with >= 0.82 m center-to-wall clearance).
  2. GPU-batched obstacle-aware geodesic shortest-path potential (`build_geodesic_fields_gpu`) with
     corridor-centerline preference — eliminates Euclidean local minima on S-bend corridors, U-traps,
     and multi-room doorways without changing the deployed 81-dim observation.
  3. Safety-first & SafetyShield-compatible clearance shaping (outer gentle margin from 0.65 m,
     steep barrier below 0.35 m, closing-speed relative to moving obstacles, crash penalty -15.0).
  4. Real-world indoor realism & adversarial domain randomization calibrated to Dec 14-16 flights
     (`log0/13/25/26/27`, `sysid_kakute_h7_20261215.json`, `RL-01` pitch sign):
     - Dynamic moving bystanders (1-2 walking people, 0.4-1.25 m/s, 0.50-0.70 m box)
     - Mid-flight transient lidar dropouts (0.5-2.0 s, both flagged and silent-clear modes)
     - D430 8.6-11.5 deg pitch-down vertical FOV range truncation + contiguous glare/shiny-floor
       depth blackout patches + 0.35 m T810 arm/prop rmin blind zone
     - Correlated OU VIO/EKF velocity noise + transient relock position jumps + +-3 deg yaw error
  5. Exact vectorized PyTorch mirror of `real/jetson/rl_policy_np.SafetyShield` (swept-capsule
     corridor braking + tangent-preserving standoff pushback).

Pure-NumPy layout generation & SafetyShield helpers work locally without PyTorch installed.
"""
import json
import math
import os
import sys

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # Allow local pure-NumPy unit tests without torch
    torch = None
    F = None

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from rlnav import general_layouts as GL  # noqa: E402
from rlnav.layouts import FAR, FINAL, G_MAX, K_MAX, PLANE, POINT, Layout, rect, seg_dist  # noqa: E402

OBS_DIM, ACT_DIM = 81, 2
VMAX_REF, GOAL_D_REF = 3.0, 10.0
DEPTH_MAX, DEPTH_HALF, N_DEPTH, DEPTH_RAYS = 6.0, 40.0, 32, 4
LIDAR_MAX, N_LIDAR, LIDAR_RAYS = 8.0, 32, 10
DRONE_R = 0.40
K_DYN_MAX = 2
K_STATIC_MAX = K_MAX - 4 * K_DYN_MAX  # 120 static segments + 8 dynamic bystander segments = 128
K_NEAR = 44
PAST = 1.0
DT = 1.0 / 15.0
SUB = 4
DTS = DT / SUB
G = 9.81

# Dec 14-15 Kakute H7 / PX4 v1.18 real-flight GPU SysID (rl/sysid_kakute_h7_20261215.json)
FC_PX4_REAL = dict(
    kp=2.2339, ki=0.1738, tau=0.1263, acc=1.9077,
    jerk=8.00, delay=0.0395, tilt_deg=15.0, c_drag=0.2345,
)

RD_FAMILY_NAMES = GL.FAMILY_NAMES + ("narrow_pillar_corridor",)


def load_kakute_fc(sysid_path=None):
    """Load Dec 14-15 SysID-calibrated Kakute H7 / PX4 v1.18 dynamics."""
    fc = dict(FC_PX4_REAL)
    cands = [sysid_path] if sysid_path else [
        os.path.join(HERE, "sysid_kakute_h7_20261215.json"),
        "/content/rl_work/src/sysid_kakute_h7_20261215.json",
        "/content/rl_work/data/sysid_kakute_h7_20261215.json",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            with open(p) as fp:
                d = json.load(fp)
            rec = d.get("recommended_fc_px4_real") or {}
            for k in ("kp", "ki", "tau", "acc", "jerk", "delay", "tilt_deg", "c_drag"):
                if k in rec:
                    fc[k] = float(rec[k])
            fc["sysid_source"] = p
            break
    fc["jerk"] = min(fc.get("jerk", 8.0), 8.5)
    return fc


# ---------------------------------------------------------------------------
# 6-Family General Indoor Layouts (100% BFS-solvable, 0% Bang-C)
# ---------------------------------------------------------------------------

def _narrow_pillar_corridor(rng, level):
    """Narrow indoor corridor (2.1-2.9 m wide) with staggered thin pillars and a pinch doorway."""
    L = Layout("narrow_pillar_corridor", level)
    length = rng.uniform(11.0, 16.5 + 1.0 * level)
    half_w = rng.uniform(1.15, 1.50) - 0.04 * level  # 2.1 - 3.0 m clear hallway width
    half_w = max(1.02, half_w)
    GL._add_room_walls(L, 0.0, length, -half_w, half_w)

    # Start and end near corridor ends; optional mid-way dogleg bay or pinch doorway
    p0 = (float(rng.uniform(1.1, 1.8)), float(rng.uniform(-0.25, 0.25)))
    p_end = (float(length - rng.uniform(1.1, 1.8)), float(rng.uniform(-0.25, 0.25)))
    pts = [p0]

    # Add a pinch doorway at ~50-65% along corridor (1.70-2.15 m clear width)
    if level >= 1 and rng.random() < 0.70:
        dx_door = length * rng.uniform(0.45, 0.65)
        door_w = max(1.68, min(2.0 * half_w - 0.30, rng.uniform(1.75, 2.20) - 0.05 * level))
        margin = max(0.0, half_w - door_w / 2.0)
        door_y = rng.uniform(-margin, margin) if margin > 0.05 else 0.0
        bot_h = (door_y - door_w / 2.0) - (-half_w)
        if bot_h > 0.14:
            L.add(rect(dx_door, -half_w + bot_h / 2.0, 0.16, bot_h), 1)
        top_h = half_w - (door_y + door_w / 2.0)
        if top_h > 0.14:
            L.add(rect(dx_door, half_w - top_h / 2.0, 0.16, top_h), 1)
        if rng.random() < 0.55:
            pts.append((float(dx_door), float(door_y)))
    else:
        dx_door = -10.0

    pts.append(p_end)

    # Staggered thin pillars (0.18-0.42 m) along alternating sides of the corridor
    n_pil = int(rng.integers(2 + level // 2, 4 + level))
    xs = np.linspace(2.6, length - 2.6, n_pil)
    side = 1.0 if rng.random() < 0.5 else -1.0
    for k, px in enumerate(xs):
        if len(L.segs) + 4 > K_STATIC_MAX:
            break
        px_j = float(px + rng.uniform(-0.45, 0.45))
        if abs(px_j - dx_door) < 1.35:
            continue
        pw = rng.uniform(0.18, 0.42)
        ph = rng.uniform(0.18, 0.48)
        # Offset pillar toward alternating corridor side so >= 1.65 m clear lane remains on the other side
        max_off = max(0.15, half_w - ph / 2.0 - 0.12)
        min_off = max(0.0, 1.68 - half_w + ph / 2.0)
        if min_off > max_off:
            py = side * max_off
        else:
            py = side * rng.uniform(min_off, max_off)
        if any(math.hypot(px_j - p[0], py - p[1]) < 0.5 * math.hypot(pw, ph) + 1.15 for p in pts):
            continue
        L.add(rect(px_j, py, pw, ph, rng.uniform(0.0, math.pi * 0.5)), 2 + k)
        side = -side

    if rng.random() < 0.5:
        pts = list(reversed(pts))
    L.start = pts[0]
    for k, q in enumerate(pts[1:]):
        kind = FINAL if k == len(pts) - 2 else POINT
        L.goals.append((q[0], q[1], kind, 0.0, 0.0, 0.0, 0.0))
    L.length = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])) + 1.5)
    return L


def _corridor_bend_enhanced(rng, level):
    """Same S-bend geometry as general_layouts._corridor_bend, with accurate geodesic path length
    when intermediate doorway waypoints are skipped."""
    L = GL._corridor_bend(rng, level)
    # When intermediate doorway waypoints are skipped (ngoal == 2), true S-bend path is ~1.65x straight
    if len(L.goals) <= 2:
        L.length = float(L.length * 1.65 + 2.5)
    return L


def _rth_return_enhanced(rng, level):
    """RTH indoor scenario: 65% direct cluttered return, 35% 2-leg out-and-back loop around a divider."""
    if rng.random() >= 0.35:
        return GL._rth_return(rng, level)
    L = Layout("rth_return", level)
    x_lo = -rng.uniform(2.4, 3.6)
    x_hi = rng.uniform(8.2, 12.5)
    ry = rng.uniform(4.2, 5.6)
    GL._add_room_walls(L, x_lo, x_hi, -ry, ry)

    home = (0.0, 0.0)
    wp_out = (float(rng.uniform(5.2, x_hi - 1.8)), float(rng.uniform(-ry + 1.8, ry - 1.8)))
    # Central divider / pillar blocking direct sightline between home and outbound waypoint
    mid_x = 0.5 * wp_out[0] + rng.uniform(-0.6, 0.6)
    mid_y = 0.5 * wp_out[1] + rng.uniform(-0.5, 0.5)
    L.add(rect(mid_x, mid_y, rng.uniform(0.30, 0.70), rng.uniform(0.90, 2.10), rng.uniform(-0.3, 0.3)), 1)
    # Flanking columns / furniture clutter
    for _ in range(2 + 2 * level):
        if len(L.segs) + 4 > K_STATIC_MAX:
            break
        ox = rng.uniform(x_lo + 1.3, x_hi - 1.3)
        oy = rng.uniform(-ry + 1.2, ry - 1.2)
        sx, sy = rng.uniform(0.30, 0.90), rng.uniform(0.30, 0.90)
        rad = 0.5 * math.hypot(sx, sy)
        if math.hypot(ox - home[0], oy - home[1]) < rad + 1.45:
            continue
        if math.hypot(ox - wp_out[0], oy - wp_out[1]) < rad + 1.45:
            continue
        L.add(rect(ox, oy, sx, sy, rng.uniform(0.0, math.pi)))

    L.start = home
    L.goals.append((wp_out[0], wp_out[1], POINT, 0.0, 0.0, 0.0, 0.0))
    L.goals.append((home[0], home[1], FINAL, 0.0, 0.0, 0.0, 0.0))
    L.length = float(2.0 * math.hypot(wp_out[0], wp_out[1]) + 3.0)
    return L


RD_MAKERS = (
    GL._room_clutter,
    GL._multi_room,
    GL._u_trap_detour,
    _corridor_bend_enhanced,
    _rth_return_enhanced,
    _narrow_pillar_corridor,
)


def make_rd_layout(rng, level, family_idx=None):
    """Sample a 100%-BFS-verified solvable 6-family indoor layout (<= K_STATIC_MAX segments)."""
    for _ in range(45):
        fi = int(rng.integers(len(RD_MAKERS))) if family_idx is None else (family_idx % len(RD_MAKERS))
        L = RD_MAKERS[fi](rng, level)
        if L is None or len(L.segs) > K_STATIC_MAX or len(L.goals) > G_MAX:
            continue
        ang = rng.uniform(-math.pi, math.pi)
        c, s = math.cos(ang), math.sin(ang)

        def rot_pt(x, y):
            return (c * x - s * y, s * x + c * y)

        L.segs = [(*rot_pt(a, b), *rot_pt(x, y)) for a, b, x, y in L.segs]
        L.start = rot_pt(*L.start)
        new_g = []
        for g in L.goals:
            gx, gy = rot_pt(g[0], g[1])
            nx, ny = rot_pt(g[3], g[4])
            new_g.append((gx, gy, g[2], nx, ny, g[5], g[6]))
        L.goals = new_g
        L.heading = None

        pts = [L.start] + [(g[0], g[1]) for g in L.goals]
        if GL._bfs_solvable(L.segs, pts, min_center_dist=0.82, res=0.35):
            return L, fi
    # Fallback simple clear room (extremely rare)
    L = Layout("rth_return", 0)
    GL._add_room_walls(L, -3.0, 9.0, -4.5, 4.5)
    L.start = (6.0, 0.0)
    L.goals.append((0.0, 0.0, FINAL, 0.0, 0.0, 0.0, 0.0))
    L.length = 6.0
    return L, 4


def rd_pool(n, seed, levels=(0, 1, 2, 3, 4), family_weights=None):
    """Build n 6-family general indoor layouts -> NavEnv/RDEnv pool dict.

    If family_weights is provided (len 6), samples families proportionally (e.g. upweighting
    corridor_bend & narrow_pillar_corridor during training); otherwise uniform round-robin.
    """
    rng = np.random.default_rng(seed)
    segs = np.zeros((n, K_MAX, 4), np.float32)
    goals = np.zeros((n, G_MAX, 7), np.float32)
    nseg = np.zeros(n, np.int32)
    ngoal = np.zeros(n, np.int32)
    start = np.zeros((n, 2), np.float32)
    heading = np.zeros(n, np.float32)
    fixed = np.zeros(n, bool)
    level = np.zeros(n, np.int32)
    contest = np.zeros(n, bool)
    family = np.zeros(n, np.int32)
    length = np.zeros(n, np.float32)

    probs = None
    if family_weights is not None:
        w = np.asarray(family_weights, dtype=np.float64)
        probs = w / w.sum()

    for i in range(n):
        lv = levels[i % len(levels)]
        if probs is None:
            fi = (i // len(levels)) % len(RD_MAKERS)
        else:
            fi = int(rng.choice(len(RD_MAKERS), p=probs))
        L, actual_fi = make_rd_layout(rng, lv, family_idx=fi)
        segs[i], nseg[i], goals[i], ngoal[i] = L.arrays()
        start[i] = L.start
        fixed[i] = False
        heading[i] = 0.0
        level[i] = lv
        contest[i] = False
        family[i] = actual_fi
        length[i] = L.length
    return dict(
        segs=segs, nseg=nseg, goals=goals, ngoal=ngoal, start=start, heading=heading,
        fixed=fixed, level=level, contest=contest, family=family, length=length,
    )


# ---------------------------------------------------------------------------
# GPU-Batched Geodesic Shortest-Path Potential Fields
# ---------------------------------------------------------------------------

def build_geodesic_fields_gpu(pool, device="cuda", grid_size=44, n_iters=110, batch_size=128):
    """Compute obstacle-aware shortest-path distance fields on GPU for every (layout, goal).

    Returns dict with:
      geo_dist: (n_pool, G_USE, GS, GS) float16 tensor on `device`
      geo_bbox: (n_pool, 4) float32 tensor [x0, y0, inv_dx, inv_dy]
      geo_gmax: int (max goals in pool)
      geo_gs:   int (grid_size)
    """
    if torch is None:
        raise RuntimeError("PyTorch required for build_geodesic_fields_gpu")
    dev = torch.device(device)
    n_pool = len(pool["nseg"])
    g_use = int(max(1, np.max(pool["ngoal"])))
    gs = int(grid_size)

    # Compute per-layout bounding boxes on CPU (fast vectorized numpy)
    bbox = np.zeros((n_pool, 4), dtype=np.float32)
    for i in range(n_pool):
        ns = int(pool["nseg"][i])
        ng = int(pool["ngoal"][i])
        xs = [float(pool["start"][i, 0])]
        ys = [float(pool["start"][i, 1])]
        if ns > 0:
            S = pool["segs"][i, :ns]
            xs.extend([float(S[:, 0].min()), float(S[:, 2].min()), float(S[:, 0].max()), float(S[:, 2].max())])
            ys.extend([float(S[:, 1].min()), float(S[:, 3].min()), float(S[:, 1].max()), float(S[:, 3].max())])
        if ng > 0:
            Gpts = pool["goals"][i, :ng, :2]
            xs.extend([float(Gpts[:, 0].min()), float(Gpts[:, 0].max())])
            ys.extend([float(Gpts[:, 1].min()), float(Gpts[:, 1].max())])
        x0, x1 = min(xs) - 0.8, max(xs) + 0.8
        y0, y1 = min(ys) - 0.8, max(ys) + 0.8
        inv_dx = (gs - 1.0) / max(x1 - x0, 1e-3)
        inv_dy = (gs - 1.0) / max(y1 - y0, 1e-3)
        bbox[i] = [x0, y0, inv_dx, inv_dy]

    geo_dist = torch.empty((n_pool, g_use, gs, gs), dtype=torch.float16, device=dev)
    bbox_t = torch.as_tensor(bbox, dtype=torch.float32, device=dev)
    lin = torch.linspace(0.0, gs - 1.0, gs, device=dev)
    gy_idx, gx_idx = torch.meshgrid(lin, lin, indexing="ij")  # (gs, gs): row=y, col=x

    # 8-neighbor offsets (dy, dx, unit_diag_flag)
    for b0 in range(0, n_pool, batch_size):
        b1 = min(n_pool, b0 + batch_size)
        B = b1 - b0
        bb = bbox_t[b0:b1]  # (B, 4)
        dx_c = (1.0 / bb[:, 2]).view(B, 1, 1)  # (B, 1, 1)
        dy_c = (1.0 / bb[:, 3]).view(B, 1, 1)
        dd_c = torch.sqrt(dx_c * dx_c + dy_c * dy_c)

        # World coordinates of every grid cell: (B, gs*gs, 2)
        wx = bb[:, 0:1, None] + gx_idx[None, :, :] * dx_c
        wy = bb[:, 1:2, None] + gy_idx[None, :, :] * dy_c
        pts = torch.stack([wx, wy], dim=-1).view(B, gs * gs, 2)  # (B, P, 2)

        # Max valid static segments in this batch
        k_max_b = int(np.max(pool["nseg"][b0:b1]))
        k_max_b = max(1, min(k_max_b, K_STATIC_MAX))
        segs_b = torch.as_tensor(pool["segs"][b0:b1, :k_max_b], dtype=torch.float32, device=dev)  # (B, K, 4)

        # Point-to-segment distance: (B, P, K) -> min over K -> (B, gs, gs)
        a = segs_b[:, None, :, :2]
        ab = segs_b[:, None, :, 2:] - a
        ab2 = (ab * ab).sum(dim=-1).clamp(min=1e-12)
        ap = pts[:, :, None, :] - a
        t = ((ap * ab).sum(dim=-1) / ab2).clamp(0.0, 1.0)
        q = a + t[:, :, :, None] * ab
        clr = (pts[:, :, None, :] - q).norm(dim=-1).min(dim=-1).values.view(B, gs, gs)

        # Free space: center-to-wall >= 0.72 m (0.32 m physical clr; keeps tight doorways connected)
        free = clr >= 0.72
        # Centerline preference multiplier: 1.0 at >= 1.05 m from walls, up to 2.2 near 0.72 m
        prox = ((1.05 - clr) / 0.35).clamp(0.0, 1.0)
        cost_mult = 1.0 + 1.2 * (prox * prox)  # (B, gs, gs)

        # Initialize distance field for all (B, g_use, gs, gs)
        goals_b = torch.as_tensor(pool["goals"][b0:b1, :g_use, :2], dtype=torch.float32, device=dev)  # (B, G, 2)
        # Expand to (B*G, gs, gs)
        BG = B * g_use
        wx_bg = wx[:, None, :, :].expand(B, g_use, gs, gs).reshape(BG, gs, gs)
        wy_bg = wy[:, None, :, :].expand(B, g_use, gs, gs).reshape(BG, gs, gs)
        gx_g = goals_b[:, :, 0].reshape(BG, 1, 1)
        gy_g = goals_b[:, :, 1].reshape(BG, 1, 1)
        euc_bg = torch.hypot(wx_bg - gx_g, wy_bg - gy_g)

        free_bg = free[:, None, :, :].expand(B, g_use, gs, gs).reshape(BG, gs, gs)
        cm_bg = cost_mult[:, None, :, :].expand(B, g_use, gs, gs).reshape(BG, gs, gs)
        dx_bg = dx_c[:, None, :, :].expand(B, g_use, 1, 1).reshape(BG, 1, 1)
        dy_bg = dy_c[:, None, :, :].expand(B, g_use, 1, 1).reshape(BG, 1, 1)
        dd_bg = dd_c[:, None, :, :].expand(B, g_use, 1, 1).reshape(BG, 1, 1)

        # Seed goal cells (within 1.1 cell diagonals of goal) with exact Euclidean distance
        seed_r = 1.15 * dd_bg
        INF = 1e4
        dist = torch.where(euc_bg <= seed_r, euc_bg, torch.full_like(euc_bg, INF))
        # Ensure at least the nearest grid cell to each goal is seeded
        ix_g = ((gx_g.squeeze(-1).squeeze(-1) - bb[:, 0:1].expand(B, g_use).reshape(BG))
                * bb[:, 2:3].expand(B, g_use).reshape(BG)).round().long().clamp(0, gs - 1)
        iy_g = ((gy_g.squeeze(-1).squeeze(-1) - bb[:, 1:2].expand(B, g_use).reshape(BG))
                * bb[:, 3:4].expand(B, g_use).reshape(BG)).round().long().clamp(0, gs - 1)
        ar = torch.arange(BG, device=dev)
        dist[ar, iy_g, ix_g] = euc_bg[ar, iy_g, ix_g]
        free_work = free_bg.clone()
        free_work[ar, iy_g, ix_g] = True

        # Pass 1: 8-connected Bellman-Ford propagation strictly inside free space
        sx = dx_bg * cm_bg
        sy = dy_bg * cm_bg
        sd = dd_bg * cm_bg
        for _ in range(n_iters):
            pad = F.pad(dist[:, None, :, :], (1, 1, 1, 1), mode="constant", value=INF).squeeze(1)
            # 4 orthogonal neighbors
            n_up = pad[:, :-2, 1:-1] + sy
            n_dn = pad[:, 2:, 1:-1] + sy
            n_lt = pad[:, 1:-1, :-2] + sx
            n_rt = pad[:, 1:-1, 2:] + sx
            # 4 diagonal neighbors
            n_ul = pad[:, :-2, :-2] + sd
            n_ur = pad[:, :-2, 2:] + sd
            n_dl = pad[:, 2:, :-2] + sd
            n_dr = pad[:, 2:, 2:] + sd
            m1 = torch.minimum(torch.minimum(n_up, n_dn), torch.minimum(n_lt, n_rt))
            m2 = torch.minimum(torch.minimum(n_ul, n_ur), torch.minimum(n_dl, n_dr))
            cand = torch.minimum(dist, torch.minimum(m1, m2))
            dist = torch.where(free_work, cand, dist)

        # Pass 2: smooth outward extension into wall-margin cells so gradients point back into free space
        sx_w = dx_bg * 3.0
        sy_w = dy_bg * 3.0
        sd_w = dd_bg * 3.0
        for _ in range(12):
            pad = F.pad(dist[:, None, :, :], (1, 1, 1, 1), mode="constant", value=INF).squeeze(1)
            m1 = torch.minimum(
                torch.minimum(pad[:, :-2, 1:-1] + sy_w, pad[:, 2:, 1:-1] + sy_w),
                torch.minimum(pad[:, 1:-1, :-2] + sx_w, pad[:, 1:-1, 2:] + sx_w),
            )
            m2 = torch.minimum(
                torch.minimum(pad[:, :-2, :-2] + sd_w, pad[:, :-2, 2:] + sd_w),
                torch.minimum(pad[:, 2:, :-2] + sd_w, pad[:, 2:, 2:] + sd_w),
            )
            dist = torch.minimum(dist, torch.minimum(m1, m2))

        # Clamp any remaining unreachable exterior cells cleanly
        dist = torch.where(dist < 500.0, dist, euc_bg + 15.0)
        geo_dist[b0:b1] = dist.view(B, g_use, gs, gs).to(torch.float16)

    return {"geo_dist": geo_dist, "geo_bbox": bbox_t, "geo_gmax": g_use, "geo_gs": gs}


# ---------------------------------------------------------------------------
# Exact PyTorch Mirror of real/jetson/rl_policy_np.SafetyShield
# ---------------------------------------------------------------------------

def make_exact_shielded_policy(base_fn, hard_standoff=0.92, soft_inflation=1.62,
                               brake_gain=0.80, repulse_speed=0.21, corridor_half_deg=23.0):
    """Exact vectorized PyTorch mirror of real/jetson/rl_policy_np.SafetyShield.

    Uses only the 81-dim policy observation (obs[16:48] depth, obs[48:80] lidar, obs[13] vmax,
    obs[80] lidar_on) — zero privileged info!
    """
    if torch is None:
        raise RuntimeError("PyTorch required for make_exact_shielded_policy")

    corr_cos = math.cos(math.radians(corridor_half_deg))
    cache = {}

    def shielded(obs):
        dev = obs.device
        if dev not in cache:
            depth_az = torch.deg2rad(
                DEPTH_HALF - (torch.arange(N_DEPTH, device=dev, dtype=torch.float32) + 0.5) * (2.0 * DEPTH_HALF / N_DEPTH)
            )
            lidar_az = torch.deg2rad(
                -180.0 + (torch.arange(N_LIDAR, device=dev, dtype=torch.float32) + 0.5) * (360.0 / N_LIDAR)
            )
            az = torch.cat([depth_az, lidar_az], dim=0)
            cache[dev] = (torch.cos(az)[None, :], torch.sin(az)[None, :])
        dx, dy = cache[dev]

        act = base_fn(obs).clamp(-1.0, 1.0)
        vmax = (obs[:, 13] * VMAX_REF).clamp(min=1e-6)
        vh = act * vmax[:, None]
        nrm = vh.norm(dim=1, keepdim=True)
        vh = vh * torch.clamp(vmax[:, None] / nrm.clamp(min=1e-6), max=1.0)

        dr = obs[:, 16:48] * DEPTH_MAX
        dr = torch.where(obs[:, 16:48] >= 0.999, torch.full_like(dr, 10.0), dr.clamp(max=10.0))
        lr = obs[:, 48:80] * LIDAR_MAX
        lr = torch.where((obs[:, 48:80] >= 0.999) | (obs[:, 80:81] < 0.5),
                         torch.full_like(lr, 10.0), lr.clamp(max=10.0))
        ranges = torch.cat([dr, lr], dim=1)  # (N, 64)
        near_r, near_i = ranges.min(dim=1)

        spd = vh.norm(dim=1)
        moving = spd > 1e-3
        ux = vh[:, 0] / spd.clamp(min=1e-6)
        uy = vh[:, 1] / spd.clamp(min=1e-6)
        along = dx * ux[:, None] + dy * uy[:, None]
        sin_v = torch.sqrt((1.0 - along * along).clamp(min=0.0))
        lat = ranges * sin_v

        enc = (along > 0.05) & (lat < hard_standoff) & (ranges < 9.5)
        bo = torch.sqrt((hard_standoff * hard_standoff - lat * lat).clamp(min=0.0))
        room_enc = torch.where(enc, (ranges * along - bo).clamp(min=0.0), torch.full_like(ranges, 10.0)).min(dim=1).values
        in_cone = along > corr_cos
        room_cone = torch.where(in_cone, ranges - hard_standoff, torch.full_like(ranges, 10.0)).min(dim=1).values
        room = torch.minimum(room_enc, room_cone)
        safe_spd = torch.minimum(spd, (room * brake_gain).clamp(min=0.0))
        vh_braked = torch.stack([ux * safe_spd, uy * safe_spd], dim=1)
        vh = torch.where(moving[:, None], vh_braked, vh)

        # Tangent-preserving hard standoff pushback
        ndx = dx[0, near_i]
        ndy = dy[0, near_i]
        inward = (vh[:, 0] * ndx + vh[:, 1] * ndy).clamp(min=0.0)
        vt_x = vh[:, 0] - inward * ndx
        vt_y = vh[:, 1] - inward * ndy
        vh_push = torch.stack([-ndx * repulse_speed + 0.5 * vt_x,
                               -ndy * repulse_speed + 0.5 * vt_y], dim=1)
        vh = torch.where((near_r < hard_standoff)[:, None], vh_push, vh)

        # Final norm cap <= vmax
        n2 = vh.norm(dim=1, keepdim=True)
        vh = vh * torch.clamp(vmax[:, None] / n2.clamp(min=1e-6), max=1.0)
        return (vh / vmax[:, None]).clamp(-1.0, 1.0)

    return shielded


# ---------------------------------------------------------------------------
# Upgraded Vectorized Training & Stress-Evaluation Environment (RDEnv)
# ---------------------------------------------------------------------------

class RDCfg(object):
    def __init__(self, **kw):
        self.n = 256
        self.device = "cpu"
        # Speed envelope centered on Kakute H7 indoor (0.55 - 2.0 m/s, 50% at 1.0 m/s)
        self.vmax_lo, self.vmax_hi, self.vmax_one_p = 0.55, 2.0, 0.50
        self.lat_lo, self.lat_hi = 3, 11               # 60 Hz sub-steps: 50-183 ms + FC delay
        self.drift_lo, self.drift_hi = 0.01, 0.06
        self.est_bias_hi, self.est_bias_p = 0.85, 0.45
        self.yaw_err_deg = 2.5                         # +-2.5 deg heading obs error
        self.vel_bias_sig = 0.06                       # OU correlated velocity bias (m/s)
        self.vel_noise_sig = 0.05                      # IID velocity noise (m/s)
        self.relock_jump_p = 0.0025                    # per-step probability of a 0.15-0.45 m EKF jump
        self.relock_jump_hi = 0.40
        self.wind_hi, self.wind_p = 4.0, 0.65
        self.gust_hi = 0.35
        self.mass_lo, self.mass_hi = 2.5, 4.0
        self.lidar_p = 0.88                            # 12% full depth-only fallback episodes
        self.lidar_drop_p = 0.008                      # per-step onset prob of 0.5-2.0 s lidar blackout
        self.lidar_drop_min_s, self.lidar_drop_max_s = 0.5, 2.0
        self.rand_fc = 0.25
        self.rand_tilt = True
        self.hole_hi, self.speck_hi = 0.08, 0.012
        self.glare_patch_p = 0.06                      # per-step contiguous 4-12 bin glare/shiny blackout
        self.cam_pitch_lo_deg, self.cam_pitch_hi_deg = -11.5, -8.0  # D430 nose-down mount
        self.v_fov_half_deg = 27.0                     # conservative D430 vertical half-FOV
        self.depth_rmin = 0.35                         # T810 arms/props mask (--px4)
        self.dyn_p = 0.40                              # fraction of episodes with 1-2 moving bystanders
        self.dyn_v_lo, self.dyn_v_hi = 0.40, 1.20
        self.difficulty = 1.0
        self.max_level = 4
        self.use_geodesic = True                       # training-only geodesic shaping
        self.shield_train_p = 0.0                      # fraction of training envs wrapped with live SafetyShield(0.92 m)
        self.shield_hard_so = 0.92
        self.fc = dict(FC_PX4_REAL)
        # Reward weights (safety-first + shield-compatible)
        self.w_prog = 1.20
        self.w_goal = 3.5
        self.w_succ = 12.0
        self.w_crash = 15.0
        self.w_lost = 6.0
        self.clr_outer = 0.65
        self.w_clr_outer = 0.25
        self.clr_inner = 0.35
        self.w_clr_inner = 1.20
        self.w_close = 0.45
        self.w_da = 0.006
        self.w_step = 0.010
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError("Unknown RDCfg key: %s" % k)
            setattr(self, k, v)


def _u(n, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(n, device=dev)


class RDEnv(object):
    """High-throughput vectorized PyTorch indoor drone environment with geodesic potential shaping,
    moving bystanders, sensor blackouts, D430 pitch-down FOV, and real Kakute H7 v1.18 dynamics."""

    def __init__(self, pool, cfg, seed=0, geo_fields=None):
        if torch is None:
            raise RuntimeError("PyTorch required for RDEnv")
        self.c = cfg
        self.dev = torch.device(cfg.device)
        self.N = cfg.n
        torch.manual_seed(seed)
        d = self.dev
        self.P = {k: torch.as_tensor(v, device=d) for k, v in pool.items()}
        self.n_pool = len(pool["nseg"])
        self.geo = geo_fields

        j = torch.arange(DEPTH_RAYS * N_DEPTH, device=d, dtype=torch.float32)
        self.depth_off = torch.deg2rad(DEPTH_HALF - (j + 0.5) * (2.0 * DEPTH_HALF / (DEPTH_RAYS * N_DEPTH)))
        j = torch.arange(LIDAR_RAYS * N_LIDAR, device=d, dtype=torch.float32)
        self.lidar_off = torch.deg2rad(-180.0 + (j + 0.5) * (360.0 / (LIDAR_RAYS * N_LIDAR)))

        N = self.N
        z2 = lambda: torch.zeros(N, 2, device=d)
        z1 = lambda: torch.zeros(N, device=d)
        self.p, self.v, self.vs, self.as_, self.I, self.aa = z2(), z2(), z2(), z2(), z2(), z2()
        self.pe, self.gust, self.wind, self.vel_bias = z2(), z2(), z2(), z2()
        self.yaw, self.yaw_obs_err, self.drift_rate, self.drift_dir = z1(), z1(), z1(), z1()
        self.kp, self.ki, self.tau, self.acc, self.jerk = z1(), z1(), z1(), z1(), z1()
        self.a_lean = torch.full((N,), G * math.tan(math.radians(15.0)), device=d)
        self.mass, self.cd, self.c_drag_lin, self.gust_sig, self.vmax = z1(), z1(), z1(), z1(), z1()
        self.hole_p, self.speck_p, self.lidar_acc, self.cam_pitch = z1(), z1(), z1(), z1()
        self.lat = torch.zeros(N, dtype=torch.long, device=d)
        self.lidar_on = torch.zeros(N, dtype=torch.bool, device=d)
        self.shield_on = torch.zeros(N, dtype=torch.bool, device=d)
        self._last_obs_cache = None
        self.lidar_drop_steps = torch.zeros(N, dtype=torch.long, device=d)
        self.lidar_drop_silent = torch.zeros(N, dtype=torch.bool, device=d)
        self.qlen = cfg.lat_hi + 6
        self.cmdq = torch.zeros(N, self.qlen, 2, device=d)
        self.last_act = z2()
        self.lidar_bins = torch.full((N, N_LIDAR), float("inf"), device=d)
        self.lay = torch.zeros(N, dtype=torch.long, device=d)
        self.K_static = int(max(1, min(K_STATIC_MAX, int(np.max(pool["nseg"])))))
        self.K_tot = self.K_static + 4 * K_DYN_MAX
        self.segs = torch.full((N, self.K_tot, 4), FAR, device=d)
        self.segs[:, :, 2] = FAR + 0.01
        self.goals = torch.zeros(N, G_MAX, 7, device=d)
        self.ngoal = torch.zeros(N, dtype=torch.long, device=d)
        self.gi = torch.zeros(N, dtype=torch.long, device=d)
        self.t = torch.zeros(N, dtype=torch.long, device=d)
        self.tlim = torch.zeros(N, dtype=torch.long, device=d)
        self.phi = z1()
        self.minclr = z1()
        self.dist_flown = z1()
        self.fixed_layout = None

        # Dynamic bystander state: up to K_DYN_MAX (2) moving boxes per env
        self.dyn_on = torch.zeros(N, K_DYN_MAX, dtype=torch.bool, device=d)
        self.dyn_a = torch.zeros(N, K_DYN_MAX, 2, device=d)
        self.dyn_b = torch.zeros(N, K_DYN_MAX, 2, device=d)
        self.dyn_u = torch.zeros(N, K_DYN_MAX, device=d)      # phase in [0, 1]
        self.dyn_dir = torch.ones(N, K_DYN_MAX, device=d)     # +1 or -1
        self.dyn_spd = torch.zeros(N, K_DYN_MAX, device=d)    # speed in m/s
        self.dyn_len = torch.ones(N, K_DYN_MAX, device=d)     # path length in m
        self.dyn_rad = torch.full((N, K_DYN_MAX), 0.28, device=d)
        self.dyn_v = torch.zeros(N, K_DYN_MAX, 2, device=d)

        self.reset_all()

    def _pick_layouts(self, n):
        lv = self.P["level"]
        ok = (lv <= self.c.max_level).nonzero().squeeze(1)
        return ok[torch.randint(len(ok), (n,), device=self.dev)]

    def _write_dyn_segs(self, idx=None):
        """Write current dynamic bystander box segments into self.segs[:, K_STATIC_MAX:K_MAX]."""
        if idx is None:
            on = self.dyn_on
            u = self.dyn_u[:, :, None]
            c = self.dyn_a * (1.0 - u) + self.dyn_b * u
            r = self.dyn_rad
            segs_out = self.segs
        else:
            on = self.dyn_on[idx]
            u = self.dyn_u[idx, :, None]
            c = self.dyn_a[idx] * (1.0 - u) + self.dyn_b[idx] * u
            r = self.dyn_rad[idx]
            segs_out = None

        cx, cy = c[:, :, 0], c[:, :, 1]  # (m, 2)
        # Hide inactive bystanders at FAR
        cx = torch.where(on, cx, torch.full_like(cx, FAR))
        cy = torch.where(on, cy, torch.full_like(cy, FAR))
        x0, x1 = cx - r, cx + r
        y0, y1 = cy - r, cy + r
        # 4 edges per box -> (m, K_DYN_MAX, 4, 4) -> (m, 4*K_DYN_MAX, 4)
        e0 = torch.stack([x0, y0, x1, y0], dim=-1)
        e1 = torch.stack([x1, y0, x1, y1], dim=-1)
        e2 = torch.stack([x1, y1, x0, y1], dim=-1)
        e3 = torch.stack([x0, y1, x0, y0], dim=-1)
        boxes = torch.stack([e0, e1, e2, e3], dim=2).reshape(-1, 4 * K_DYN_MAX, 4)
        if idx is None:
            segs_out[:, self.K_static:self.K_tot] = boxes
        else:
            self.segs[idx, self.K_static:self.K_tot] = boxes

    def _init_bystanders(self, idx):
        n = len(idx)
        c, d = self.c, self.dev
        D = c.difficulty
        if c.dyn_p <= 0.0 or D <= 0.0:
            self.dyn_on[idx] = False
            self.dyn_v[idx] = 0.0
            if c.dyn_p > 0.0:
                self._write_dyn_segs(idx)
            return
        # Spawn bystanders perpendicular to the start -> first/final goal segment
        st = self.p[idx]
        gf = self.goals[idx, self.ngoal[idx] - 1, :2]
        g0 = self.goals[idx, 0, :2]
        has_dyn = (torch.rand(n, device=d) < c.dyn_p * D)
        for m in range(K_DYN_MAX):
            active = has_dyn & ((m == 0) | (torch.rand(n, device=d) < 0.45 * D))
            tgt = g0 if m == 0 else gf
            vec = tgt - st
            dist = vec.norm(dim=1).clamp(min=1.0)
            ux = vec[:, 0] / dist
            uy = vec[:, 1] / dist
            nx, ny = -uy, ux
            frac = _u(n, 0.30, 0.72, d)
            mid = st + vec * frac[:, None] + torch.stack([nx, ny], dim=1) * _u(n, -1.2, 1.2, d)[:, None]
            span = _u(n, 1.4, 2.8, d)
            # Random patrol orientation (mostly crossing the leg)
            ang = torch.atan2(ny, nx) + _u(n, -0.7, 0.7, d)
            dir_v = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
            pa = mid - dir_v * (0.5 * span[:, None])
            pb = mid + dir_v * (0.5 * span[:, None])
            # Safety gate: never spawn on top of start or final goal
            ok_st = (mid - st).norm(dim=1) > 2.4
            ok_gf = (mid - gf).norm(dim=1) > 2.0
            active = active & ok_st & ok_gf & (dist > 4.2)
            self.dyn_on[idx, m] = active
            self.dyn_a[idx, m] = pa
            self.dyn_b[idx, m] = pb
            self.dyn_u[idx, m] = _u(n, 0.0, 1.0, d)
            self.dyn_dir[idx, m] = torch.where(torch.rand(n, device=d) < 0.5,
                                               torch.ones(n, device=d), -torch.ones(n, device=d))
            spd = _u(n, c.dyn_v_lo, c.dyn_v_hi, d) * D
            self.dyn_spd[idx, m] = spd
            self.dyn_len[idx, m] = span.clamp(min=0.5)
            self.dyn_rad[idx, m] = _u(n, 0.24, 0.34, d)
            self.dyn_v[idx, m] = torch.where(
                active[:, None],
                (pb - pa) / span.clamp(min=0.5)[:, None] * (spd * self.dyn_dir[idx, m])[:, None],
                torch.zeros(n, 2, device=d),
            )
        self._write_dyn_segs(idx)

    def _step_bystanders(self):
        if not self.dyn_on.any():
            return
        du = (self.dyn_spd / self.dyn_len) * DT * self.dyn_dir
        u_new = self.dyn_u + du
        hi = u_new > 1.0
        lo = u_new < 0.0
        u_new = torch.where(hi, 2.0 - u_new, u_new)
        u_new = torch.where(lo, -u_new, u_new).clamp(0.0, 1.0)
        self.dyn_dir = torch.where(hi | lo, -self.dyn_dir, self.dyn_dir)
        self.dyn_u = u_new
        vec = (self.dyn_b - self.dyn_a) / self.dyn_len[:, :, None]
        self.dyn_v = torch.where(
            self.dyn_on[:, :, None],
            vec * (self.dyn_spd * self.dyn_dir)[:, :, None],
            torch.zeros_like(self.dyn_v),
        )
        self._write_dyn_segs()

    def reset_idx(self, idx, lay=None):
        n = len(idx)
        if n == 0:
            return
        c, d = self.c, self.dev
        if lay is None:
            lay = self._pick_layouts(n)
        self.lay[idx] = lay
        self.segs[idx, :self.K_static] = self.P["segs"][lay, :self.K_static]
        self.segs[idx, self.K_static:self.K_tot] = FAR
        self.segs[idx, self.K_static:self.K_tot, 2] = FAR + 0.01
        self.goals[idx] = self.P["goals"][lay]
        self.ngoal[idx] = self.P["ngoal"][lay].long()
        st = self.P["start"][lay]
        self.p[idx] = st
        self.pe[idx] = st
        for x in (self.v, self.vs, self.as_, self.I, self.aa, self.gust, self.last_act, self.vel_bias):
            x[idx] = 0.0
        self.cmdq[idx] = 0.0
        fixed = self.P["fixed"][lay]
        yaw = torch.where(fixed, self.P["heading"][lay] + torch.deg2rad(_u(n, -5.0, 5.0, d)),
                          _u(n, -math.pi, math.pi, d))
        self.yaw[idx] = yaw
        D = c.difficulty
        self.yaw_obs_err[idx] = torch.deg2rad(_u(n, -c.yaw_err_deg, c.yaw_err_deg, d)) * D
        self.drift_rate[idx] = _u(n, c.drift_lo, c.drift_hi, d) * D
        self.drift_dir[idx] = _u(n, -math.pi, math.pi, d)

        if c.est_bias_hi > 0.0 and D > 0.0:
            use_b = torch.rand(n, device=d) < c.est_bias_p
            bmag = _u(n, 0.25 * c.est_bias_hi, c.est_bias_hi, d) * D * use_b.float()
            bang = _u(n, -math.pi, math.pi, d)
            bias = torch.stack([bmag * torch.cos(bang), bmag * torch.sin(bang)], dim=1)
            gf = self.goals[idx, self.ngoal[idx] - 1, :2]
            clr_f = self._seg_dist(gf - bias, self.segs[idx, :self.K_static]).min(1).values - DRONE_R
            bias = torch.where((clr_f >= 0.35)[:, None], bias, torch.zeros_like(bias))
            self.pe[idx] = st + bias

        r = c.rand_fc
        f = c.fc
        self.kp[idx] = f["kp"] * _u(n, 1.0 - r, 1.0 + r, d)
        self.ki[idx] = f["ki"] * _u(n, 1.0 - r, 1.0 + r, d)
        self.tau[idx] = f["tau"] * _u(n, 1.0 - r, 1.0 + r, d)
        self.acc[idx] = f["acc"] * _u(n, 1.0 - r, 1.0 + r, d)
        self.jerk[idx] = f["jerk"] * _u(n, 1.0 - r, 1.0 + r, d)
        tdeg = f.get("tilt_deg", 15.0)
        if c.rand_tilt and r > 0:
            tdeg_t = tdeg * _u(n, 0.9, 1.1, d)
            self.a_lean[idx] = G * torch.tan(torch.deg2rad(tdeg_t.clamp(12.0, 35.0)))
        else:
            self.a_lean[idx] = G * math.tan(math.radians(tdeg))
        f_delay = f.get("delay", 0.04)

        self.mass[idx] = _u(n, c.mass_lo, c.mass_hi, d)
        self.cd[idx] = _u(n, 0.02, 0.05, d)
        self.c_drag_lin[idx] = float(f.get("c_drag", 0.0)) * _u(n, max(0.0, 1.0 - r), 1.0 + r, d)
        wmag = _u(n, 0.0, c.wind_hi, d) * (torch.rand(n, device=d) < c.wind_p).float() * D
        wdir = _u(n, -math.pi, math.pi, d)
        self.wind[idx] = torch.stack([wmag * torch.cos(wdir), wmag * torch.sin(wdir)], dim=1)
        self.gust_sig[idx] = _u(n, 0.0, c.gust_hi, d) * D

        vm = _u(n, c.vmax_lo, c.vmax_hi, d)
        vm = torch.where(torch.rand(n, device=d) < c.vmax_one_p, torch.full_like(vm, 1.0), vm)
        self.vmax[idx] = vm
        lat = torch.randint(c.lat_lo, c.lat_hi + 1, (n,), device=d)
        self.lat[idx] = torch.clamp(torch.round(c.lat_lo + (lat - c.lat_lo) * D).long() + int(round(f_delay / DTS)),
                                    0, self.qlen - 1)
        self.lidar_on[idx] = torch.rand(n, device=d) < c.lidar_p
        self.shield_on[idx] = (torch.rand(n, device=d) < c.shield_train_p) & self.lidar_on[idx]
        self.lidar_acc[idx] = torch.rand(n, device=d)
        self.lidar_drop_steps[idx] = 0
        self.lidar_drop_silent[idx] = False
        self.hole_p[idx] = _u(n, 0.0, c.hole_hi, d) * D
        self.speck_p[idx] = _u(n, 0.0, c.speck_hi, d) * D
        self.cam_pitch[idx] = torch.deg2rad(_u(n, c.cam_pitch_lo_deg, c.cam_pitch_hi_deg, d))

        self.gi[idx] = 0
        self.t[idx] = 0
        L = self.P["length"][lay]
        self.tlim[idx] = ((28.0 + 2.8 * L / vm) / DT).long()
        self.minclr[idx] = 1e3
        self.dist_flown[idx] = 0.0
        self.lidar_bins[idx] = float("inf")
        self._init_bystanders(idx)
        self.phi[idx] = self._phi(idx)
        self._lidar(idx, force=True)

    def reset_all(self):
        idx = torch.arange(self.N, device=self.dev)
        lay = torch.as_tensor(self.fixed_layout, device=self.dev) if self.fixed_layout is not None else None
        self.reset_idx(idx, lay)
        return self.obs()

    # ------------------------------------------------------------------ geometry & potential
    def _cur_goal(self, idx=None):
        gi = self.gi if idx is None else self.gi[idx]
        gl = self.goals if idx is None else self.goals[idx]
        ng = self.ngoal if idx is None else self.ngoal[idx]
        gi = torch.minimum(gi, ng - 1)
        return gl[torch.arange(len(gi), device=self.dev), gi]

    def _phi_geodesic(self, idx=None):
        """Bilinearly interpolate GPU geodesic shortest-path distance at true position self.p."""
        lay = self.lay if idx is None else self.lay[idx]
        gi = self.gi if idx is None else self.gi[idx]
        ng = self.ngoal if idx is None else self.ngoal[idx]
        p = self.p if idx is None else self.p[idx]
        gi = torch.minimum(gi, ng - 1).clamp(max=self.geo["geo_gmax"] - 1)
        bb = self.geo["geo_bbox"][lay]  # (m, 4): x0, y0, inv_dx, inv_dy
        gs = self.geo["geo_gs"]
        fx = ((p[:, 0] - bb[:, 0]) * bb[:, 2]).clamp(0.0, gs - 1.001)
        fy = ((p[:, 1] - bb[:, 1]) * bb[:, 3]).clamp(0.0, gs - 1.001)
        ix0 = fx.long()
        iy0 = fy.long()
        ix1 = (ix0 + 1).clamp(max=gs - 1)
        iy1 = (iy0 + 1).clamp(max=gs - 1)
        wx = fx - ix0.float()
        wy = fy - iy0.float()
        gd = self.geo["geo_dist"]
        v00 = gd[lay, gi, iy0, ix0].float()
        v10 = gd[lay, gi, iy0, ix1].float()
        v01 = gd[lay, gi, iy1, ix0].float()
        v11 = gd[lay, gi, iy1, ix1].float()
        return (v00 * (1.0 - wx) * (1.0 - wy)
                + v10 * wx * (1.0 - wy)
                + v01 * (1.0 - wx) * wy
                + v11 * wx * wy)

    def _phi(self, idx=None):
        g = self._cur_goal(idx)
        pe = self.pe if idx is None else self.pe[idx]
        gp, kind, n, hw, ap = g[:, :2], g[:, 2], g[:, 3:5], g[:, 5], g[:, 6]
        gp_p = gp + n * PAST
        ap_p = ap + PAST
        rel = pe - gp_p
        along = (rel * n).sum(1)
        side = (-rel[:, 0] * n[:, 1] + rel[:, 1] * n[:, 0]).abs()
        c_in = gp_p + n * torch.minimum(torch.maximum(along, -ap_p), torch.zeros_like(along))[:, None]
        c_out = gp_p - n * ap_p[:, None]
        w = torch.clamp(side - hw, 0.0, 1.0)[:, None]
        cpt = c_in * (1.0 - w) + c_out * w
        phi_plane = (pe - cpt).norm(dim=1) + (cpt - gp_p).norm(dim=1)
        phi_euc = (pe - gp).norm(dim=1)
        phi_base = torch.where(kind == 1, phi_plane, phi_euc)
        if self.geo is not None and self.c.use_geodesic:
            phi_geo = torch.minimum(self._phi_geodesic(idx), phi_euc + 25.0)
            # Blend smoothly: pure geodesic far from goal (>= 2.7 m), pure estimate-frame Euclidean close (<= 1.2 m)
            alpha = ((phi_euc - 1.2) / 1.5).clamp(0.0, 1.0)
            is_pt = (kind != 1).float()
            a_eff = alpha * is_pt
            return a_eff * phi_geo + (1.0 - a_eff) * phi_base
        return phi_base

    @staticmethod
    def _seg_dist(p, S):
        a, b = S[:, :, :2], S[:, :, 2:]
        ab = b - a
        ap = p[:, None, :] - a
        t = ((ap * ab).sum(2) / (ab * ab).sum(2).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = a + t[:, :, None] * ab
        return (p[:, None, :] - q).norm(dim=2)

    def _raycast(self, p, ang, segs):
        dx, dy = torch.cos(ang)[:, :, None], torch.sin(ang)[:, :, None]
        ax, ay = segs[:, None, :, 0], segs[:, None, :, 1]
        ex, ey = segs[:, None, :, 2] - ax, segs[:, None, :, 3] - ay
        wx, wy = ax - p[:, None, None, 0], ay - p[:, None, None, 1]
        den = dx * ey - dy * ex
        den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
        t = (wx * ey - wy * ex) / den
        s = (wx * dy - wy * dx) / den
        ok = (t > 0.0) & (s >= 0.0) & (s <= 1.0)
        t = torch.where(ok, t, torch.full_like(t, float("inf")))
        return t.min(2).values

    def _near(self, p, S, k=K_NEAR):
        d = self._seg_dist(p, S)
        i = d.topk(min(k, S.shape[1]), dim=1, largest=False).indices
        return torch.gather(S, 1, i[:, :, None].expand(-1, -1, 4))

    def _clearance_and_closing(self):
        a, b = self.segs[:, :, :2], self.segs[:, :, 2:]
        ab = b - a
        ap = self.p[:, None, :] - a
        t = ((ap * ab).sum(2) / (ab * ab).sum(2).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = a + t[:, :, None] * ab
        diff = q - self.p[:, None, :]
        dist = diff.norm(dim=2)
        dmin, imin = dist.min(1)
        ar = torch.arange(self.N, device=self.dev)
        qmin = diff[ar, imin]
        # Relative velocity accounts for moving bystanders when imin >= self.K_static
        v_obs = torch.zeros_like(self.v)
        if self.dyn_on.any():
            is_dyn = imin >= self.K_static
            dyn_idx = torch.div((imin - self.K_static).clamp(min=0), 4, rounding_mode="floor").clamp(0, K_DYN_MAX - 1)
            v_dyn = self.dyn_v[ar, dyn_idx]
            v_obs = torch.where(is_dyn[:, None], v_dyn, v_obs)
        v_rel = self.v - v_obs
        v_close = ((qmin / dmin[:, None].clamp(min=1e-6)) * v_rel).sum(1).clamp(min=0.0)
        k_use = min(K_NEAR, self.segs.shape[1])
        top_i = dist.topk(k_use, dim=1, largest=False).indices
        near_segs = torch.gather(self.segs, 1, top_i[:, :, None].expand(-1, -1, 4))
        return dmin - DRONE_R, v_close, near_segs

    # ------------------------------------------------------------------ sensors
    def _depth(self, near_segs=None, idx=None):
        if idx is None:
            n = self.N
            p, yaw, aa = self.p, self.yaw, self.aa
            cam_pitch, hole_p, speck_p = self.cam_pitch, self.hole_p, self.speck_p
            segs_use = near_segs if near_segs is not None else self._near(p, self.segs)
        else:
            n = len(idx)
            p, yaw, aa = self.p[idx], self.yaw[idx], self.aa[idx]
            cam_pitch, hole_p, speck_p = self.cam_pitch[idx], self.hole_p[idx], self.speck_p[idx]
            segs_use = self._near(p, self.segs[idx])
        ang = yaw[:, None] + self.depth_off[None, :]
        r = self._raycast(p, ang, segs_use).view(n, N_DEPTH, DEPTH_RAYS).min(2).values
        r = r + torch.randn_like(r).clamp(-3.0, 3.0) * 0.0077 * torch.where(torch.isfinite(r), r * r, torch.zeros_like(r))
        # Realistic D430 pitch-down vertical FOV truncation under forward acceleration nose-down pitch
        cv, sv = torch.cos(yaw), torch.sin(yaw)
        ab_x = cv * aa[:, 0] + sv * aa[:, 1]
        pitch = -torch.atan(ab_x / G)
        top_ray = math.radians(self.c.v_fov_half_deg) + cam_pitch + pitch  # rad above horizontal
        # If top ray points below horizontal, horizontal band (-0.40 m) cuts off at r_fov_max
        r_fov_max = torch.where(
            top_ray < -0.02,
            0.40 / torch.tan((-top_ray).clamp(min=0.02)),
            torch.full_like(top_ray, DEPTH_MAX + 1.0),
        ).clamp(min=1.2, max=DEPTH_MAX + 1.0)
        r = torch.where((r < self.c.depth_rmin) | (r > r_fov_max[:, None]), torch.full_like(r, float("inf")), r)

        # IID holes & specks
        hole = torch.rand_like(r) < hole_p[:, None]
        speck = torch.rand_like(r) < speck_p[:, None]
        # Contiguous shiny-floor / glare blackout patch (4-12 adjacent bins)
        D = self.c.difficulty
        if self.c.glare_patch_p > 0.0 and D > 0.0:
            has_glare = torch.rand(n, device=self.dev) < (self.c.glare_patch_p * D)
            if has_glare.any():
                b0 = torch.randint(0, N_DEPTH - 4, (n,), device=self.dev)
                bw = torch.randint(4, 13, (n,), device=self.dev)
                idx_b = torch.arange(N_DEPTH, device=self.dev)[None, :]
                gmask = has_glare[:, None] & (idx_b >= b0[:, None]) & (idx_b < (b0 + bw)[:, None])
                hole = hole | gmask
        r = torch.where(speck, 0.4 + 5.6 * torch.rand_like(r), r)
        r = torch.where(hole | (r > DEPTH_MAX), torch.full_like(r, float("inf")), r)
        return r

    def _lidar(self, idx=None, force=False, near_segs=None):
        if idx is None:
            # Update transient mid-flight lidar dropout timers
            D = self.c.difficulty
            if self.c.lidar_drop_p > 0.0 and D > 0.0:
                self.lidar_drop_steps = (self.lidar_drop_steps - 1).clamp(min=0)
                start_drop = (self.lidar_drop_steps == 0) & self.lidar_on & (
                    torch.rand(self.N, device=self.dev) < (self.c.lidar_drop_p * D)
                )
                if start_drop.any():
                    lo_s = max(1, int(round(self.c.lidar_drop_min_s / DT)))
                    hi_s = max(lo_s + 1, int(round(self.c.lidar_drop_max_s / DT)))
                    dur = torch.randint(lo_s, hi_s + 1, (self.N,), device=self.dev)
                    self.lidar_drop_steps = torch.where(start_drop, dur, self.lidar_drop_steps)
                    # 50% clean flag=0 dropout, 50% silent all-inf scan (matching rl_shadow 0.5 s stale)
                    self.lidar_drop_silent = torch.where(
                        start_drop, torch.rand(self.N, device=self.dev) < 0.5, self.lidar_drop_silent
                    )
            self.lidar_acc += 6.0 / 15.0
            due = (self.lidar_acc >= 1.0).nonzero().squeeze(1)
            self.lidar_acc[due] -= 1.0
        else:
            due = idx
        if len(due) == 0:
            return
        ang = self.yaw[due, None] + self.lidar_off[None, :]
        segs_d = near_segs[due] if near_segs is not None else self._near(self.p[due], self.segs[due])
        r = self._raycast(self.p[due], ang, segs_d).view(len(due), N_LIDAR, LIDAR_RAYS).min(2).values
        r = r + 0.02 * torch.randn_like(r)
        r = torch.where((r < self.c.depth_rmin * 0.7) | (r > LIDAR_MAX), torch.full_like(r, float("inf")), r)
        self.lidar_bins[due] = r

    # ------------------------------------------------------------------ obs (100% OBS_DIM=81 contract)
    def obs(self, depth=None):
        N, d = self.N, self.dev
        if depth is None:
            depth = self._depth()
        o = torch.zeros(N, OBS_DIM, device=d)
        yaw_o = self.yaw + self.yaw_obs_err
        c, s = torch.cos(yaw_o), torch.sin(yaw_o)

        def to_h(x):
            return torch.stack([c * x[:, 0] + s * x[:, 1], -s * x[:, 0] + c * x[:, 1]], dim=1)

        cv, sv = torch.cos(self.yaw), torch.sin(self.yaw)
        v_meas = self.v + self.vel_bias
        vb = torch.stack([cv * v_meas[:, 0] + sv * v_meas[:, 1], -sv * v_meas[:, 0] + cv * v_meas[:, 1]], dim=1)
        vb = vb + self.c.vel_noise_sig * torch.randn_like(vb)
        o[:, 0:2] = (vb / VMAX_REF).clamp(-2.0, 2.0)

        ab = torch.stack([cv * self.aa[:, 0] + sv * self.aa[:, 1], -sv * self.aa[:, 0] + cv * self.aa[:, 1]], dim=1)
        # Matches rl_policy_np.py (RL-01): roll positive right-side-down, pitch positive nose-up
        roll = -torch.atan(ab[:, 1] / G) + 0.01 * torch.randn(N, device=d)
        pitch = -torch.atan(ab[:, 0] / G) + 0.01 * torch.randn(N, device=d)
        o[:, 2], o[:, 3] = roll / 0.5, pitch / 0.5

        ar = torch.arange(N, device=d)
        g1 = self._cur_goal()
        rel = to_h(g1[:, :2] - self.pe)
        dist = rel.norm(dim=1).clamp(min=1e-6)
        o[:, 4:6] = rel / dist[:, None]
        o[:, 6] = dist.clamp(max=GOAL_D_REF) / GOAL_D_REF
        plane = (g1[:, 2] == 1).float()[:, None]
        o[:, 7:9] = to_h(g1[:, 3:5]) * plane
        o[:, 9] = g1[:, 2]

        has2 = (self.gi + 1 < self.ngoal)
        g2 = self.goals[ar, torch.minimum(self.gi + 1, self.ngoal - 1)]
        rel2 = to_h(g2[:, :2] - self.pe)
        d2 = rel2.norm(dim=1).clamp(min=1e-6)
        h2 = has2.float()
        o[:, 10:12] = rel2 / d2[:, None] * h2[:, None]
        o[:, 12] = d2.clamp(max=GOAL_D_REF) / GOAL_D_REF * h2
        o[:, 13] = self.vmax / VMAX_REF
        o[:, 14:16] = self.last_act
        o[:, 16:48] = (depth / DEPTH_MAX).clamp(max=1.0)

        lb = (self.lidar_bins / LIDAR_MAX).clamp(max=1.0)
        dropped = self.lidar_drop_steps > 0
        valid_scans = self.lidar_on & ~dropped
        flag_on = self.lidar_on & (~dropped | self.lidar_drop_silent)
        on_s = valid_scans.float()[:, None]
        o[:, 48:80] = lb * on_s + (1.0 - on_s)
        o[:, 80] = flag_on.float()
        if self.c.shield_train_p > 0.0:
            self._last_obs_cache = o
        return o

    # ------------------------------------------------------------------ step
    def step(self, act):
        N, d, c = self.N, self.dev, self.c
        act = act.clamp(-1.0, 1.0)
        if c.shield_train_p > 0.0 and self._last_obs_cache is not None:
            if not hasattr(self, "_train_shield_fn"):
                self._train_shield_fn = make_exact_shielded_policy(
                    lambda o: self._pending_raw_act,
                    hard_standoff=c.shield_hard_so,
                    soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21, corridor_half_deg=23.0,
                )
            self._pending_raw_act = act
            act_sh = self._train_shield_fn(self._last_obs_cache)
            act_exec = torch.where(self.shield_on[:, None], act_sh, act)
        else:
            act_exec = act
        da = act_exec - self.last_act
        cmd = act_exec * self.vmax[:, None]
        nrm = cmd.norm(dim=1, keepdim=True)
        cmd = cmd * torch.clamp(self.vmax[:, None] / nrm.clamp(min=1e-6), max=1.0)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        cmd_w = torch.stack([cy * cmd[:, 0] - sy * cmd[:, 1], sy * cmd[:, 0] + cy * cmd[:, 1]], dim=1)
        ar = torch.arange(N, device=d)
        p0 = self.p.clone()

        for _ in range(SUB):
            self.cmdq = torch.roll(self.cmdq, 1, dims=1)
            self.cmdq[:, 0] = cmd_w
            vc = self.cmdq[ar, self.lat]
            kv = (self.jerk / self.acc)[:, None]
            a_des = (vc - self.vs) * kv
            an = a_des.norm(dim=1, keepdim=True)
            a_des = a_des * torch.clamp(self.acc[:, None] / an.clamp(min=1e-6), max=1.0)
            dj = a_des - self.as_
            jn = dj.norm(dim=1, keepdim=True)
            jmax = (self.jerk * DTS)[:, None]
            self.as_ = self.as_ + dj * torch.clamp(jmax / jn.clamp(min=1e-9), max=1.0)
            self.vs = self.vs + self.as_ * DTS
            e = self.vs - self.v
            self.I = self.I + self.ki[:, None] * e * DTS
            In = self.I.norm(dim=1, keepdim=True)
            self.I = self.I * torch.clamp(3.0 / In.clamp(min=1e-9), max=1.0)
            a_cmd = self.as_ + self.kp[:, None] * e + self.I
            acn = a_cmd.norm(dim=1, keepdim=True)
            a_cmd = a_cmd * torch.clamp(self.a_lean[:, None] / acn.clamp(min=1e-9), max=1.0)
            self.aa = self.aa + (a_cmd - self.aa) * (DTS / self.tau)[:, None]
            air = self.wind - self.v
            drag = (self.cd / self.mass)[:, None] * air.norm(dim=1, keepdim=True) * air + self.c_drag_lin[:, None] * air
            self.gust = (self.gust - self.gust * (DTS / 1.5)
                         + self.gust_sig[:, None] * math.sqrt(2.0 * DTS / 1.5) * torch.randn(N, 2, device=d))
            self.v = self.v + (self.aa + drag + self.gust) * DTS
            self.p = self.p + self.v * DTS

        # Advance moving bystanders
        self._step_bystanders()

        # Estimate drift + correlated OU velocity bias + occasional EKF relock jump
        D = c.difficulty
        step_len = (self.p - p0).norm(dim=1)
        self.dist_flown += step_len
        self.drift_dir += 0.15 * torch.sqrt(step_len) * torch.randn(N, device=d)
        dd = torch.stack([torch.cos(self.drift_dir), torch.sin(self.drift_dir)], dim=1)
        self.pe = self.pe + (self.p - p0) + (self.drift_rate * step_len)[:, None] * dd

        if c.vel_bias_sig > 0.0 and D > 0.0:
            tau_vb = 1.2
            self.vel_bias = (self.vel_bias * (1.0 - DT / tau_vb)
                             + (c.vel_bias_sig * D) * math.sqrt(2.0 * DT / tau_vb) * torch.randn(N, 2, device=d))
        if c.relock_jump_p > 0.0 and D > 0.0:
            jmp = torch.rand(N, device=d) < (c.relock_jump_p * D)
            if jmp.any():
                jmag = _u(N, 0.12, c.relock_jump_hi, d) * jmp.float()
                jang = _u(N, -math.pi, math.pi, d)
                self.pe = self.pe + torch.stack([jmag * torch.cos(jang), jmag * torch.sin(jang)], dim=1)

        self.t += 1
        self.last_act = act_exec
        clr, v_close, near_segs = self._clearance_and_closing()
        self.minclr = torch.minimum(self.minclr, clr)
        crash = clr < 0.0

        passed = torch.zeros(N, device=d)
        success = torch.zeros(N, dtype=torch.bool, device=d)
        for _ in range(2):
            g = self._cur_goal()
            rel = self.pe - g[:, :2]
            kind, n, hw = g[:, 2], g[:, 3:5], g[:, 5]
            along = (rel * n).sum(1)
            side = (-rel[:, 0] * n[:, 1] + rel[:, 1] * n[:, 0]).abs()
            ok_plane = (kind == 1) & (along > 0.0) & (side < hw + 1.0) & ~crash
            ok_point = (kind == 0) & (rel.norm(dim=1) < 1.0) & ~crash
            fin = (kind == -1) & (rel.norm(dim=1) < 0.3) & (self.v.norm(dim=1) < 0.3) & ~crash
            success |= fin
            adv = (ok_plane | ok_point) & (self.gi < self.ngoal - 1)
            passed += adv.float()
            self.gi = self.gi + adv.long()
            if adv.any():
                ai = adv.nonzero().squeeze(1)
                self.phi[ai] = self._phi(ai)

        phi = self._phi()
        prog = (self.phi - phi).clamp(-1.5, 1.5)
        self.phi = phi
        lost = (self.pe - self._cur_goal()[:, :2]).norm(dim=1) > 40.0
        timeout = self.t >= self.tlim
        self._lidar(near_segs=near_segs)
        depth = self._depth(near_segs=near_segs)

        # Safety-first + SafetyShield-compatible clearance & closing-speed shaping
        a_eff = torch.minimum(self.acc, self.a_lean)
        t_lag = (self.lat.float() * DTS) + self.tau + 0.5 * a_eff / self.jerk
        d_hor = torch.clamp(1.15 * (v_close * t_lag + 0.5 * v_close * v_close / a_eff), min=0.65, max=3.40)
        m_close = ((d_hor - clr) / d_hor).clamp(0.0, 1.0)
        close_pen = c.w_close * (v_close - 0.15).clamp(min=0.0) * (m_close * m_close)
        clr_pen = (c.w_clr_outer * ((c.clr_outer - clr) / c.clr_outer).clamp(0.0, 1.0) ** 2
                   + c.w_clr_inner * ((c.clr_inner - clr) / c.clr_inner).clamp(0.0, 1.0) ** 2)
        rew = (c.w_prog * prog + c.w_goal * passed + c.w_succ * success.float()
               - c.w_crash * crash.float() - c.w_lost * lost.float()
               - clr_pen - close_pen - c.w_da * (da * da).sum(1) - c.w_step)

        done = success | crash | lost
        trunc = timeout & ~done
        info = {
            "success": success, "crash": crash, "lost": lost, "timeout": trunc,
            "minclr": self.minclr.clone(), "t": self.t.clone(), "lay": self.lay.clone(),
            "gi": self.gi.clone(), "true_err": (self.p - self._cur_goal()[:, :2]).norm(dim=1),
            "vmax": self.vmax.clone(), "lidar": self.lidar_on.clone(), "dist": self.dist_flown.clone(),
            "est_err": (self.pe - self.p).norm(dim=1),
        }
        end = done | trunc
        obs = self.obs(depth)
        if end.any():
            info["final_obs"] = obs.clone()
            ei = end.nonzero().squeeze(1)
            if self.fixed_layout is None:
                self.reset_idx(ei)
                depth[ei] = self._depth(idx=ei)
                obs[ei] = self.obs(depth)[ei]
        if c.shield_train_p > 0.0:
            self._last_obs_cache = obs
        return obs, rew, done, trunc, info


def eval_rd_env(policy_fn, pool, vmax=1.0, lidar=True, device="cpu", seed=5, cfg_kw=None):
    """Deterministic evaluation on RDEnv (supports dynamic bystanders, dropouts, 6 families)."""
    if torch is None:
        raise RuntimeError("PyTorch required for eval_rd_env")
    n = len(pool["nseg"])
    kw = dict(cfg_kw or {})
    kw["use_geodesic"] = False
    c = RDCfg(n=n, device=device, **kw)
    env = RDEnv.__new__(RDEnv)
    env.fixed_layout = np.arange(n)
    RDEnv.__init__(env, pool, c, seed=seed, geo_fields=None)
    env.fixed_layout = np.arange(n)
    env.reset_all()
    env.vmax[:] = vmax
    env.lidar_on[:] = lidar
    L = env.P["length"].float()
    env.tlim[:] = ((28.0 + 2.8 * L / vmax) / DT).long()
    obs = env.obs()
    alive = torch.ones(n, dtype=torch.bool, device=env.dev)
    res = [None] * n
    steps = 0
    while alive.any() and steps < 20000:
        with torch.no_grad():
            a = policy_fn(obs)
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        obs, rew, done, trunc, info = env.step(a)
        steps += 1
        end = (done | trunc) & alive
        if end.any():
            for i in end.nonzero().squeeze(1).tolist():
                res[i] = {
                    "lay": i,
                    "family": int(pool["family"][i]) if "family" in pool else -1,
                    "success": bool(info["success"][i]),
                    "crash": bool(info["crash"][i]),
                    "lost": bool(info["lost"][i]),
                    "timeout": bool(info["timeout"][i]),
                    "minclr": float(info["minclr"][i]),
                    "time_s": float(info["t"][i]) * DT,
                    "goals": int(info["gi"][i]),
                    "n_goals": int(env.ngoal[i]),
                    "true_err": float(info["true_err"][i]),
                    "est_err": float(info["est_err"][i]),
                    "level": int(pool["level"][i]),
                    "length": float(pool["length"][i]),
                }
            alive &= ~end
    ok = [r for r in res if r is not None]
    S = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
    succ = [r for r in ok if r["success"]]
    summ = {
        "n": len(ok), "vmax": vmax, "lidar": lidar,
        "success": round(S("success"), 4),
        "crash": round(S("crash"), 4),
        "lost": round(S("lost"), 4),
        "timeout": round(S("timeout"), 4),
        "minclr_med_success": round(float(np.median([r["minclr"] for r in succ])), 4) if succ else float("nan"),
        "minclr_p10_success": round(float(np.percentile([r["minclr"] for r in succ], 10)), 4) if succ else float("nan"),
        "minclr_p05_all": round(float(np.percentile([r["minclr"] for r in ok], 5)), 4) if ok else float("nan"),
        "time_med_success_s": round(float(np.median([r["time_s"] for r in succ])), 2) if succ else float("nan"),
    }
    if "family" in pool:
        fam_names = RD_FAMILY_NAMES if int(np.max(pool["family"])) >= len(GL.FAMILY_NAMES) else GL.FAMILY_NAMES
        by_fam = {}
        for fi, fname in enumerate(fam_names):
            sub = [r for r in ok if r["family"] == fi]
            if sub:
                by_fam[fname] = {
                    "n": len(sub),
                    "success": round(float(np.mean([r["success"] for r in sub])), 4),
                    "crash": round(float(np.mean([r["crash"] for r in sub])), 4),
                    "timeout": round(float(np.mean([r["timeout"] for r in sub])), 4),
                }
        summ["by_family"] = by_fam
    return summ, ok
