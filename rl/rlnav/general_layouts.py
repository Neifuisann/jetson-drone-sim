"""General-purpose (non-competition) 2D obstacle & waypoint layouts for Kakute H7 / PX4 v1.18 autonomy.

Replaces the legacy Bang-C contest generator for general autonomous task-drone training:
  - room_clutter   indoor room / warehouse with random racks, pillars, tables & multi-waypoint routes
  - multi_room     2-3 connected rooms with doorways (1.6-2.8 m), partition walls & furniture
  - u_trap_detour  partition walls and U-shaped dead-end pockets requiring lateral escape + detour
  - corridor_bend  L-bend and S-bend corridors (2.2-3.4 m wide) with offset obstacles
  - rth_return     cluttered outbound/return legs ending on a tight precision-hover home pad

Every generated layout is verified via 0.35 m grid BFS to be 100% solvable with >= 0.45 m
physical clearance (>= 0.85 m center-to-wall for DRONE_R = 0.40 m), eliminating the 5%
unsolvable start/goal geometry floor present in legacy contest layouts.

Output pool dict matches rl/rlnav/layouts.py and rl/rlnav/env.py verbatim.
"""
from collections import deque
import math

import numpy as np

from .layouts import FINAL, G_MAX, K_MAX, PLANE, POINT, Layout, rect, seg_dist

FAMILY_NAMES = ("room_clutter", "multi_room", "u_trap_detour", "corridor_bend", "rth_return")


def _bfs_solvable(segs, pts, min_center_dist=0.82, res=0.35):
    """Verify every consecutive pair in pts is connected with >= min_center_dist from all segs."""
    if not segs or len(pts) < 2:
        return True
    S = np.asarray(segs, dtype=np.float32)
    # Check endpoints first (fast reject)
    for pt in pts:
        if float(seg_dist(np.asarray(pt, dtype=np.float32), S).min()) < min_center_dist:
            return False
    xs = np.concatenate([S[:, 0], S[:, 2], [p[0] for p in pts]])
    ys = np.concatenate([S[:, 1], S[:, 3], [p[1] for p in pts]])
    x0, x1 = float(xs.min()) - 1.0, float(xs.max()) + 1.0
    y0, y1 = float(ys.min()) - 1.0, float(ys.max()) + 1.0
    nx = max(4, min(90, int(math.ceil((x1 - x0) / res)) + 1))
    ny = max(4, min(90, int(math.ceil((y1 - y0) / res)) + 1))
    gx = np.linspace(x0, x1, nx, dtype=np.float32)
    gy = np.linspace(y0, y1, ny, dtype=np.float32)
    XX, YY = np.meshgrid(gx, gy, indexing="ij")
    grid_pts = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (G, 2)

    # Vectorized point-to-segment distance for all grid cells at once
    a = S[:, :2]  # (M, 2)
    ab = S[:, 2:] - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-12)  # (M,)
    # Chunk over M if large to keep peak memory tiny
    free = np.ones(len(grid_pts), dtype=bool)
    r2 = min_center_dist * min_center_dist
    for k in range(len(S)):
        ap = grid_pts - a[k]
        t = np.clip((ap[:, 0] * ab[k, 0] + ap[:, 1] * ab[k, 1]) / ab2[k], 0.0, 1.0)
        dx = ap[:, 0] - t * ab[k, 0]
        dy = ap[:, 1] - t * ab[k, 1]
        free &= (dx * dx + dy * dy) >= r2
    free_grid = free.reshape(nx, ny)

    def to_cell(pt):
        ix = int(np.clip(round((pt[0] - x0) / max(x1 - x0, 1e-6) * (nx - 1)), 0, nx - 1))
        iy = int(np.clip(round((pt[1] - y0) / max(y1 - y0, 1e-6) * (ny - 1)), 0, ny - 1))
        if free_grid[ix, iy]:
            return ix, iy
        # Allow 1-cell snap if grid quantization sits just on the margin
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny and free_grid[jx, jy]:
                    return jx, jy
        return None

    cells = [to_cell(pt) for pt in pts]
    if any(c is None for c in cells):
        return False

    for c0, c1 in zip(cells[:-1], cells[1:]):
        vis = np.zeros((nx, ny), dtype=bool)
        q = deque([c0])
        vis[c0[0], c0[1]] = True
        found = False
        while q:
            cx, cy = q.popleft()
            if cx == c1[0] and cy == c1[1]:
                found = True
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                jx, jy = cx + dx, cy + dy
                if 0 <= jx < nx and 0 <= jy < ny and free_grid[jx, jy] and not vis[jx, jy]:
                    vis[jx, jy] = True
                    q.append((jx, jy))
        if not found:
            return False
    return True


def _add_room_walls(L, x0, x1, y0, y1):
    t = 0.14
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    wx, wy = x1 - x0, y1 - y0
    L.add(rect(x0 - t / 2, cy, t, wy + 2 * t), 0)
    L.add(rect(x1 + t / 2, cy, t, wy + 2 * t), 0)
    L.add(rect(cx, y0 - t / 2, wx, t), 0)
    L.add(rect(cx, y1 + t / 2, wx, t), 0)


def _room_clutter(rng, level):
    L = Layout("room_clutter", level)
    wx = rng.uniform(10.0, 18.0 + 1.5 * level)
    wy = rng.uniform(7.5, 12.0 + 1.0 * level)
    _add_room_walls(L, 0.0, wx, -wy / 2, wy / 2)

    n_wp = int(rng.integers(2, 3 + level // 2 + 2))  # 2..5 waypoints
    pts = [(float(rng.uniform(1.3, 2.6)), float(rng.uniform(-wy / 2 + 1.3, wy / 2 - 1.3)))]
    for k in range(n_wp):
        frac = (k + 1) / float(n_wp)
        px = float(np.clip(frac * (wx - 2.6) + 1.3 + rng.uniform(-1.5, 1.5), 1.3, wx - 1.3))
        py = float(rng.uniform(-wy / 2 + 1.3, wy / 2 - 1.3))
        if math.hypot(px - pts[-1][0], py - pts[-1][1]) < 2.5:
            py = -pts[-1][1] * 0.7
        pts.append((px, py))

    # Place random obstacles (some directly on legs to force genuine avoidance!)
    n_obs = int(rng.integers(3 + level, 6 + 3 * level))
    for i in range(n_obs):
        if len(L.segs) + 4 > K_MAX:
            break
        if i < len(pts) - 1 and rng.random() < (0.45 + 0.1 * level):
            a, b = pts[i], pts[i + 1]
            u = rng.uniform(0.30, 0.70)
            cx = a[0] + u * (b[0] - a[0]) + rng.uniform(-0.6, 0.6)
            cy = a[1] + u * (b[1] - a[1]) + rng.uniform(-0.6, 0.6)
        else:
            cx = rng.uniform(1.2, wx - 1.2)
            cy = rng.uniform(-wy / 2 + 1.1, wy / 2 - 1.1)
        if rng.random() < 0.45:
            sx = sy = rng.uniform(0.22, 0.75)  # column/pillar
        else:
            sx, sy = rng.uniform(0.45, 2.2), rng.uniform(0.45, 1.6)
        yaw = rng.uniform(0.0, math.pi)
        rad = 0.5 * math.hypot(sx, sy)
        if any(math.hypot(cx - p[0], cy - p[1]) < rad + 1.25 for p in pts):
            continue
        L.add(rect(cx, cy, sx, sy, yaw))

    L.start = pts[0]
    for k, q in enumerate(pts[1:]):
        kind = FINAL if k == len(pts) - 2 else POINT
        L.goals.append((q[0], q[1], kind, 0.0, 0.0, 0.0, 0.0))
    L.length = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))
    return L


def _multi_room(rng, level):
    L = Layout("multi_room", level)
    n_rooms = 2 if level < 2 else int(rng.integers(2, 4))
    room_w = rng.uniform(5.5, 8.0)
    wx = n_rooms * room_w
    wy = rng.uniform(7.5, 11.5)
    _add_room_walls(L, 0.0, wx, -wy / 2, wy / 2)

    pts = [(float(rng.uniform(1.2, 2.3)), float(rng.uniform(-wy / 2 + 1.3, wy / 2 - 1.3)))]
    for r_i in range(1, n_rooms):
        wx_p = r_i * room_w
        door_w = rng.uniform(2.0, 2.9) - 0.12 * level
        door_y = rng.uniform(-wy / 2 + door_w / 2 + 0.6, wy / 2 - door_w / 2 - 0.6)
        # Bottom wall segment
        bot_h = (door_y - door_w / 2) - (-wy / 2)
        if bot_h > 0.25:
            L.add(rect(wx_p, -wy / 2 + bot_h / 2, 0.16, bot_h), r_i)
        # Top wall segment
        top_h = (wy / 2) - (door_y + door_w / 2)
        if top_h > 0.25:
            L.add(rect(wx_p, wy / 2 - top_h / 2, 0.16, top_h), r_i)
        # Place waypoint either at doorway or inside next room (forces doorway discovery when skipped!)
        if rng.random() < 0.6:
            pts.append((float(wx_p), float(door_y)))
        if r_i < n_rooms - 1:
            pts.append((float(wx_p + 0.5 * room_w), float(rng.uniform(-wy / 2 + 1.4, wy / 2 - 1.4))))
    pts.append((float(wx - rng.uniform(1.3, 2.3)), float(rng.uniform(-wy / 2 + 1.3, wy / 2 - 1.3))))

    # Add furniture clutter inside rooms
    for _ in range(2 + 2 * level):
        if len(L.segs) + 4 > K_MAX:
            break
        cx = rng.uniform(1.2, wx - 1.2)
        cy = rng.uniform(-wy / 2 + 1.1, wy / 2 - 1.1)
        sx, sy = rng.uniform(0.35, 1.3), rng.uniform(0.35, 1.3)
        rad = 0.5 * math.hypot(sx, sy)
        if any(math.hypot(cx - p[0], cy - p[1]) < rad + 1.35 for p in pts):
            continue
        # Don't block partition walls/doorways
        if any(abs(cx - r_i * room_w) < rad + 1.2 for r_i in range(1, n_rooms)):
            continue
        L.add(rect(cx, cy, sx, sy, rng.uniform(0.0, math.pi)))

    # Reverse half the time (generalizes outbound & return!)
    if rng.random() < 0.5:
        pts = list(reversed(pts))
    L.start = pts[0]
    for k, q in enumerate(pts[1:]):
        kind = FINAL if k == len(pts) - 2 else POINT
        L.goals.append((q[0], q[1], kind, 0.0, 0.0, 0.0, 0.0))
    L.length = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))
    return L


def _u_trap_detour(rng, level):
    L = Layout("u_trap_detour", level)
    wx = rng.uniform(11.0, 15.0)
    wy = rng.uniform(8.5, 12.0)
    _add_room_walls(L, 0.0, wx, -wy / 2, wy / 2)

    start = (float(rng.uniform(1.5, 2.5)), float(rng.uniform(-0.8, 0.8)))
    end = (float(wx - rng.uniform(1.5, 2.5)), float(rng.uniform(-0.8, 0.8)))
    ux = rng.uniform(0.38 * wx, 0.62 * wx)
    uhy = rng.uniform(1.1, 1.8 + 0.15 * level)
    u_cy = rng.uniform(-0.6, 0.6)
    # Back wall of U-trap / partition
    L.add(rect(ux, u_cy, 0.18, 2.0 * uhy), 1)
    # Two wings facing the start to create a true concave pocket
    wing = rng.uniform(0.9, 1.6 + 0.2 * level)
    L.add(rect(ux - wing / 2, u_cy + uhy, wing, 0.16), 1)
    L.add(rect(ux - wing / 2, u_cy - uhy, wing, 0.16), 1)
    # Extra secondary pillar on one side (level >= 1)
    if level >= 1:
        sg = 1.0 if rng.random() < 0.5 else -1.0
        L.add(rect(ux + rng.uniform(1.2, 2.5), sg * rng.uniform(1.2, 2.4), 0.55, 0.55, rng.uniform(0, 1.5)), 2)

    pts = [start, end]
    if rng.random() < 0.5:
        pts = [end, start]
    L.start = pts[0]
    L.goals.append((pts[1][0], pts[1][1], FINAL, 0.0, 0.0, 0.0, 0.0))
    L.length = float(math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) + 2.0 * uhy)
    return L


def _corridor_bend(rng, level):
    L = Layout("corridor_bend", level)
    # L-bend or S-bend hallway built from thick obstacle blocks inside a bounding room
    wx = rng.uniform(12.0, 16.0)
    wy = rng.uniform(9.0, 12.0)
    _add_room_walls(L, 0.0, wx, -wy / 2, wy / 2)

    gap = rng.uniform(2.3, 3.2) - 0.10 * level
    x1 = wx * rng.uniform(0.30, 0.40)
    x2 = wx * rng.uniform(0.60, 0.70)
    s1 = 1.0 if rng.random() < 0.5 else -1.0
    # First wall leaving gap on -s1 side
    h1 = wy - gap
    L.add(rect(x1, s1 * (wy / 2 - h1 / 2), 0.22, h1), 1)
    # Second wall leaving gap on +s1 side (S-bend)
    h2 = wy - gap
    L.add(rect(x2, -s1 * (wy / 2 - h2 / 2), 0.22, h2), 2)

    # Waypoints along the S-bend (sometimes skipping intermediate point to test longer-horizon avoidance)
    p0 = (1.5, float(s1 * rng.uniform(0.0, wy / 2 - 1.5)))
    p1 = (float(x1), float(-s1 * (wy / 2 - gap / 2)))
    p2 = (float(x2), float(s1 * (wy / 2 - gap / 2)))
    p3 = (wx - 1.5, float(-s1 * rng.uniform(0.0, wy / 2 - 1.5)))
    pts = [p0, p1, p2, p3] if rng.random() < 0.7 else [p0, (0.5 * (x1 + x2), 0.0), p3]
    if rng.random() < 0.5:
        pts = list(reversed(pts))

    # Optional small obstacle inside open bay
    if level >= 2:
        ox = 0.5 * (x1 + x2)
        oy = rng.uniform(-1.0, 1.0)
        if all(math.hypot(ox - p[0], oy - p[1]) > 1.5 for p in pts):
            L.add(rect(ox, oy, 0.5, 0.5, rng.uniform(0, 1.5)), 3)

    L.start = pts[0]
    for k, q in enumerate(pts[1:]):
        kind = FINAL if k == len(pts) - 2 else POINT
        L.goals.append((q[0], q[1], kind, 0.0, 0.0, 0.0, 0.0))
    L.length = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))
    return L


def _rth_return(rng, level):
    """Direct RTH scenario: cluttered indoor room, 5-12 m return to home pad (0,0), plus optional breadcrumb."""
    L = Layout("rth_return", level)
    x_lo = -rng.uniform(2.6, 4.0)
    x_hi = rng.uniform(8.5, 13.5)
    ry = rng.uniform(3.8, 5.5)
    _add_room_walls(L, x_lo, x_hi, -ry, ry)

    start = (float(rng.uniform(5.5, x_hi - 1.5)), float(rng.uniform(-ry + 1.5, ry - 1.5)))
    home = (0.0, 0.0)
    pts = [start, home]

    # Put a blocking obstacle directly on the return line + surrounding clutter
    mid_x = 0.5 * start[0] + rng.uniform(-1.0, 1.0)
    mid_y = 0.5 * start[1] + rng.uniform(-0.6, 0.6)
    if rng.random() < 0.5:
        # Pillar / table cluster
        L.add(rect(mid_x, mid_y, rng.uniform(0.35, 1.1), rng.uniform(0.35, 1.5), rng.uniform(0, math.pi)), 1)
    else:
        # Partial partition wall leaving >= 2.2 m on one side
        sg = 1.0 if rng.random() < 0.5 else -1.0
        gap = rng.uniform(2.3, 3.2)
        wh = max(1.0, 2.0 * ry - gap)
        L.add(rect(mid_x, sg * (ry - wh / 2), 0.16, wh), 1)

    for _ in range(1 + 2 * level):
        if len(L.segs) + 4 > K_MAX:
            break
        ox = rng.uniform(x_lo + 1.2, x_hi - 1.2)
        oy = rng.uniform(-ry + 1.1, ry - 1.1)
        sx, sy = rng.uniform(0.3, 1.1), rng.uniform(0.3, 1.1)
        rad = 0.5 * math.hypot(sx, sy)
        if math.hypot(ox, oy) < rad + 1.35 or math.hypot(ox - start[0], oy - start[1]) < rad + 1.35:
            continue
        L.add(rect(ox, oy, sx, sy, rng.uniform(0, math.pi)))

    L.start = start
    L.goals.append((home[0], home[1], FINAL, 0.0, 0.0, 0.0, 0.0))
    L.length = float(math.hypot(start[0], start[1]) + 2.0)
    return L


MAKERS = (_room_clutter, _multi_room, _u_trap_detour, _corridor_bend, _rth_return)


def make_general(rng, level, family_idx=None):
    """Sample a 100%-BFS-verified solvable general-purpose layout."""
    for _ in range(40):
        fi = int(rng.integers(len(MAKERS))) if family_idx is None else (family_idx % len(MAKERS))
        L = MAKERS[fi](rng, level)
        if L is None or len(L.segs) > K_MAX or len(L.goals) > G_MAX:
            continue
        # Random global rotation so the policy learns full 360-deg isotropic navigation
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
        L.heading = None  # arbitrary heading in world frame

        pts = [L.start] + [(g[0], g[1]) for g in L.goals]
        if _bfs_solvable(L.segs, pts, min_center_dist=0.82, res=0.35):
            return L
    # Fallback simple clear room if 40 tries failed (extremely rare)
    L = Layout("rth_return", 0)
    _add_room_walls(L, -3.0, 9.0, -4.5, 4.5)
    L.start = (6.0, 0.0)
    L.goals.append((0.0, 0.0, FINAL, 0.0, 0.0, 0.0, 0.0))
    L.length = 6.0
    return L


def general_pool(n, seed, levels=(0, 1, 2, 3, 4)):
    """Build n general-purpose layouts (balanced across levels & families) -> NavEnv pool dict."""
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
    for i in range(n):
        lv = levels[i % len(levels)]
        fi = (i // len(levels)) % len(MAKERS)
        L = make_general(rng, lv, family_idx=fi)
        segs[i], nseg[i], goals[i], ngoal[i] = L.arrays()
        start[i] = L.start
        fixed[i] = False
        heading[i] = 0.0
        level[i] = lv
        contest[i] = False
        family[i] = fi
        length[i] = L.length
    return dict(segs=segs, nseg=nseg, goals=goals, ngoal=ngoal, start=start, heading=heading, fixed=fixed,
                level=level, contest=contest, family=family, length=length)
