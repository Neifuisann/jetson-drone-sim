"""Random 2D layouts for training the navigation policy: obstacles as line segments, goals as gates.

The drone flies at a fixed height (the FC holds it), so the world is the horizontal slice at that
height: a gate is two posts (its bars are above and below the drone), a building or a box is a
rectangle, a tunnel two walls. Every obstacle is given as rectangle outlines (4 segments each),
which is all the ray caster and the clearance need.

Goal rows: (x, y, kind, nx, ny, half_width, approach). kind and the pass rule as in
real/jetson/rl_policy_np.py (PLANE 1, POINT 0, FINAL -1). approach (m) is used by the reward only:
before a plane goal the potential is the distance via a point that far in front of it, so the
reward pulls to the right side of a gap first (the policy never sees it).

Two families, both with a difficulty level 0-4 (more elements, more clutter, tighter gaps):
  route    a random polyline (3-7 legs of 4-12 m, turns up to 75 deg) with a gate, a gap between
           two blocks, a tunnel or a plain waypoint at each node, plus unknown clutter (boxes and
           poles, some of it on the straight line between goals). Heading random.
  contest  like the UAV 2026 course (docs/competition-p2p.md), every size and position random:
           a slalom row of 3-4 buildings crossed sideways through their gaps, two gates not in
           line, a 3 m tunnel, a pad; the whole course, a part of it, or flown backwards
           (the return leg). Heading fixed along the course's +x, as the real drone flies it.
"""
import math

import numpy as np

PLANE, POINT, FINAL = 1, 0, -1
K_MAX = 128   # segments per layout
G_MAX = 16    # goals per layout
FAR = 1.0e4


def rect(cx, cy, sx, sy, yaw=0.0):
    """4 segments (x1, y1, x2, y2) of a rectangle of size sx (along yaw) x sy."""
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = sx / 2.0, sy / 2.0
    pts = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    w = [(cx + c * x - s * y, cy + s * x + c * y) for x, y in pts]
    return [(w[i][0], w[i][1], w[(i + 1) % 4][0], w[(i + 1) % 4][1]) for i in range(4)]


def seg_dist(p, segs):
    """Distance from point p (2,) to each segment (M, 4)."""
    if len(segs) == 0:
        return np.array([np.inf])
    S = np.asarray(segs, float)
    a, b = S[:, :2], S[:, 2:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    q = a + t[:, None] * ab
    return np.hypot(*(p - q).T)


def seg_seg_dist(s1, segs):
    """Approximate distance from segment s1 to segments (sampled along s1 every 0.25 m)."""
    a, b = np.array(s1[:2]), np.array(s1[2:])
    n = max(2, int(np.hypot(*(b - a)) / 0.25) + 1)
    return min(float(seg_dist(a + (b - a) * k / (n - 1), segs).min()) for k in range(n))


class Layout(object):
    def __init__(self, family, level):
        self.family, self.level = family, level
        self.segs = []      # obstacle outline segments
        self.struct = []    # (segments, owner element index) of structure, for the checks
        self.goals = []
        self.start = (0.0, 0.0)
        self.heading = None  # None = random heading; else the drone holds this heading (rad)
        self.length = 0.0

    def add(self, segs, owner=-1):
        self.segs += segs
        self.struct.append((segs, owner))

    def arrays(self):
        segs = np.full((K_MAX, 4), FAR, np.float32)
        segs[:, 2] += 0.01
        n = min(len(self.segs), K_MAX)
        if n:
            segs[:n] = np.asarray(self.segs[:n], np.float32)
        goals = np.zeros((G_MAX, 7), np.float32)
        g = min(len(self.goals), G_MAX)
        goals[:g] = np.asarray(self.goals[:g], np.float32)
        return segs, n, goals, g


def _clutter(rng, L, legs, n, on_route_p, avoid_pts):
    """Boxes and poles near the route; some on the straight line between goals."""
    allsegs = [s for ss, _ in L.struct for s in ss]
    placed = 0
    tries = 0
    while placed < n and tries < 200:
        tries += 1
        a, b = legs[rng.integers(len(legs))]
        a, b = np.array(a), np.array(b)
        d = b - a
        ln = np.hypot(*d)
        if ln < 3.0:
            continue
        t = d / ln
        nrm = np.array([-t[1], t[0]])
        u = rng.uniform(1.5, ln - 1.5)
        off = rng.uniform(-0.8, 0.8) if rng.random() < on_route_p else rng.choice([-1, 1]) * rng.uniform(1.5, 6.0)
        c = a + t * u + nrm * off
        if rng.random() < 0.4:
            sx = sy = rng.uniform(0.1, 0.4)  # pole
        else:
            sx, sy = rng.uniform(0.3, 2.2), rng.uniform(0.3, 2.2)
        yaw = rng.uniform(0, math.pi)
        r = 0.5 * math.hypot(sx, sy)
        if min(math.hypot(*(c - np.array(q))) for q in avoid_pts) < r + 2.0:
            continue
        if allsegs and float(seg_dist(c, allsegs).min()) < r + 1.4:
            continue
        ss = rect(c[0], c[1], sx, sy, yaw)
        L.add(ss)
        allsegs += ss
        placed += 1


def route_layout(rng, level):
    L = Layout("route", level)
    n_el = int(rng.integers(2 + level // 2, 4 + level))  # 2-3 at level 0 .. 4-7 at level 4
    tight = 0.25 * level  # 0..1: gaps and gates narrower
    p = np.zeros(2)
    h = rng.uniform(-math.pi, math.pi)
    pts = [p.copy()]
    legs = []
    hist = 0.0
    for i in range(n_el + 1):
        last = i == n_el
        turn = rng.uniform(-1.3, 1.3) * (0.3 + 0.7 * rng.random())
        if abs(hist + turn) > 2.1:
            turn = -turn
        hist += turn
        h += turn
        ln = rng.uniform(4.0, 12.0)
        q = p + ln * np.array([math.cos(h), math.sin(h)])
        legs.append((tuple(p), tuple(q)))
        n = np.array([math.cos(h), math.sin(h)])
        t = np.array([-n[1], n[0]])
        if last:
            L.goals.append((q[0], q[1], FINAL, 0, 0, 0, 0))
            p = q
            pts.append(q.copy())
            break
        kind = rng.choice(["gate", "gap", "tunnel", "point"], p=[0.3, 0.3, 0.15, 0.25])
        if kind == "gate":
            hw = rng.uniform(1.0, 1.25) - 0.1 * tight * rng.random()
            s = rng.uniform(0.08, 0.2)
            for sg in (1, -1):
                c = q + sg * (hw + s / 2) * t
                L.add(rect(c[0], c[1], s, s, h), i)
            L.goals.append((q[0], q[1], PLANE, n[0], n[1], hw, 1.0))
        elif kind == "gap":
            g = rng.uniform(2.9, 3.3) - 0.6 * tight * rng.random()
            D = rng.uniform(1.0, 3.5)
            for sg in (1, -1):
                W = rng.uniform(1.5, 5.0)
                c = q + sg * (g / 2 + W / 2) * t
                L.add(rect(c[0], c[1], D, W, h), i)
            L.goals.append((q[0], q[1], PLANE, n[0], n[1], g / 2, D / 2 + 1.0))
        elif kind == "tunnel":
            hw = rng.uniform(1.35, 1.7)
            Lt = rng.uniform(3.0, 5.0)
            mid = q + n * Lt / 2
            for sg in (1, -1):
                c = mid + sg * (hw + 0.05) * t
                L.add(rect(c[0], c[1], Lt, 0.1, h), i)
            L.goals.append((q[0], q[1], PLANE, n[0], n[1], hw, 1.0))
            q = q + n * Lt
            L.goals.append((q[0], q[1], PLANE, n[0], n[1], hw, 0.5))
            legs.append((tuple(q - n * Lt), tuple(q)))
            hist = hist * 0.5  # keep the next turn mild after a tunnel
        else:
            L.goals.append((q[0], q[1], POINT, 0, 0, 0, 0))
        pts.append(q.copy())
        p = q
    # the straight legs between goals must not pass through another element's structure
    # (their middle parts; the element's own posts are beside its goal)
    for (a, b) in legs:
        a, b = np.array(a), np.array(b)
        ln = np.hypot(*(b - a))
        if ln < 3.2:
            continue
        u = (b - a) / ln
        mid = (a + 1.5 * u, b - 1.5 * u)
        segs = L.segs
        if segs and seg_seg_dist((mid[0][0], mid[0][1], mid[1][0], mid[1][1]), segs) < 0.9:
            return None
    n_cl = int(rng.integers(0, 2 + 2 * level))
    _clutter(rng, L, legs, n_cl, 0.15 + 0.1 * level, pts)
    L.length = float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in legs))
    L.heading = None
    return L


def contest_layout(rng, level):
    """The contest course with every size and position drawn at random (course +x)."""
    L = Layout("contest", level)
    yb = rng.uniform(3.0, 6.0)               # building row's offset from the start line
    x = rng.uniform(8.0, 20.0)                # first building's centre
    nb = int(rng.integers(3, 5))
    S = rng.uniform(2.5, 3.5)
    gap = rng.uniform(2.5, 3.0) - 0.025 * level * rng.uniform(0, 1)   # contest: 2.6 m
    goals = []
    legs_pts = [(0.0, 0.0)]
    xs = []
    for k in range(nb):
        L.add(rect(x, yb, S, S, 0.0), 0)
        xs.append(x)
        if k < nb - 1:
            x += S + gap
    for k in range(nb - 1):
        gx = (xs[k] + xs[k + 1]) / 2.0
        ny = 1.0 if k % 2 == 0 else -1.0
        goals.append((gx, yb, PLANE, 0.0, ny, gap / 2, S / 2 + 1.0))
        legs_pts.append((gx, yb))
    # gates: two, not in line
    x = xs[-1] + S / 2 + rng.uniform(5.0, 9.0)
    y1 = yb + rng.uniform(-1.0, 1.0)
    g2dx, g2dy = rng.uniform(3.8, 6.0), rng.choice([-1, 1]) * rng.uniform(0.8, 2.0)
    hw = rng.uniform(0.95, 1.1)   # contest: 1.0 m (2 m opening between the posts' inner faces)
    for (gx, gy) in ((x, y1), (x + g2dx, y1 + g2dy)):
        s = rng.uniform(0.08, 0.15)
        for sg in (1, -1):
            L.add(rect(gx, gy + sg * (hw + s / 2), s, s, 0.0), 1)
        goals.append((gx, gy, PLANE, 1.0, 0.0, hw, 1.0))
        legs_pts.append((gx, gy))
    # tunnel
    tx = x + g2dx + rng.uniform(6.0, 10.0)
    ty = y1 + g2dy + rng.uniform(-1.2, 1.2)
    thw = rng.uniform(1.4, 1.6)
    Lt = rng.uniform(3.0, 3.5)
    for sg in (1, -1):
        L.add(rect(tx, ty + sg * (thw + 0.05), Lt, 0.1, 0.0), 2)
    goals.append((tx - Lt / 2, ty, PLANE, 1.0, 0.0, thw, 1.0))
    goals.append((tx + Lt / 2, ty, PLANE, 1.0, 0.0, thw, 0.5))
    legs_pts += [(tx - Lt / 2, ty), (tx + Lt / 2, ty)]
    pad = (tx + Lt / 2 + rng.uniform(8.0, 22.0), ty + rng.uniform(-6.0, 6.0))
    goals.append((pad[0], pad[1], FINAL, 0, 0, 0, 0))
    legs_pts.append(pad)
    start = (0.0, rng.uniform(-1.0, 3.0))
    # a part of the course or the whole (shorter episodes early on)
    n_g = len(goals)
    part = rng.random()
    if level < 2 and part < 0.5:
        # slalom only, or gates + tunnel only, each ending on a final point
        if rng.random() < 0.5:
            sel = goals[:nb - 1]
            e = (sel[-1][0] + S / 2 + 3.0, yb + sel[-1][4] * (S / 2 + 2.5))
        else:
            sel = goals[nb - 1:n_g - 1]
            start = (sel[0][0] - rng.uniform(5, 9), sel[0][1] + rng.uniform(-2, 2))
            e = (sel[-1][0] + 4.0, sel[-1][1])
        goals = sel + [(e[0], e[1], FINAL, 0, 0, 0, 0)]
    backwards = rng.random() < 0.5
    if backwards:
        # the return leg: from just past the last goal back to the start, heading still +x
        fin = goals[-1]
        rev = [(g[0], g[1], g[2], -g[3], -g[4], g[5], g[6]) for g in reversed(goals[:-1])]
        goals = rev + [(start[0], start[1], FINAL, 0, 0, 0, 0)]
        start = (fin[0], fin[1])
    L.goals = goals
    L.start = start
    pts = [start] + [g[:2] for g in goals]
    legs = list(zip(pts[:-1], pts[1:]))
    _clutter(rng, L, legs, int(rng.integers(0, 1 + level)), 0.2, pts)
    if rng.random() < 0.5:  # mirror left / right
        L.segs = [(a, -b, c, -d) for a, b, c, d in L.segs]
        L.goals = [(g[0], -g[1], g[2], g[3], -g[4], g[5], g[6]) for g in L.goals]
        L.start = (L.start[0], -L.start[1])
    L.heading = 0.0
    L.length = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in legs))
    return L


def make(rng, level, contest_p=0.35):
    contest = rng.random() < contest_p
    while True:
        L = contest_layout(rng, level) if contest else route_layout(rng, level)
        if L is not None and len(L.segs) <= K_MAX and len(L.goals) <= G_MAX:
            return L


def pool(n, seed, levels=(0, 1, 2, 3, 4), contest_p=0.35):
    """n layouts, an equal share per level -> dict of arrays (the env's input)."""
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
    length = np.zeros(n, np.float32)
    for i in range(n):
        lv = levels[i % len(levels)]
        L = make(rng, lv, contest_p)
        segs[i], nseg[i], goals[i], ngoal[i] = L.arrays()
        start[i] = L.start
        fixed[i] = L.heading is not None
        heading[i] = L.heading or 0.0
        level[i] = lv
        contest[i] = L.family == "contest"
        length[i] = L.length
    return dict(segs=segs, nseg=nseg, goals=goals, ngoal=ngoal, start=start, heading=heading, fixed=fixed,
                level=level, contest=contest, length=length)
