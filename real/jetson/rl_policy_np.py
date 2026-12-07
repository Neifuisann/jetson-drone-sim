#!/usr/bin/env python3
"""RL navigation policy: observation layout, sensor reduction and the MLP forward pass, in numpy.

One file for every place the trained policy runs, so they cannot disagree:
  - rl/rlnav/env.py (training, torch) builds the same observation; rl/tests check the two match;
  - sim/ap/p2p_test.py --policy (closed loop with ArduPilot SITL + Gazebo + real OpenVINS);
  - real/jetson/rl_shadow.py (on the Jetson beside live VIO; logs only, sends nothing).
Python 3.6 and numpy only (the Jetson has no torch). docs/rl-policy.md has the why.

Frames: "heading frame" = x forward along the drone's heading, y left, level (yaw only), as FLU.
The policy commands a horizontal velocity in that frame; the FC holds height and heading.

Observation (OBS_DIM = 81), every entry roughly in [-1, 1]:
   0- 1  velocity estimate (VIO / EKF) in the heading frame / VMAX_REF
   2- 3  roll, pitch (rad) / 0.5 (pitch positive nose up, roll positive right side down)
   4- 6  next goal: unit vector in the heading frame (2), min(distance, 10 m) / 10
   7- 8  next goal's pass direction in the heading frame (unit; zero for point and final goals)
   9     next goal's kind: 1 plane (gate, gap, tunnel end), 0 point, -1 final (stop on it)
  10-12  the goal after it: unit vector (2), min(distance, 10) / 10; all 0 if none
  13     speed cap vmax / VMAX_REF
  14-15  last action (the velocity command / vmax, heading frame)
  16-47  D430 depth: 32 bins of 2.5 deg from +40 deg (left) to -40 deg (right), horizontal range
         / DEPTH_MAX, 1 = nothing within 6 m or no data (the band +-0.4 m around the drone's height)
  48-79  lidar: 32 sectors of 11.25 deg, sector 0 centred at -174.4 deg (behind, right), counter-
         clockwise, nearest range / LIDAR_MAX (1 = nothing); all 1 when there is no lidar
  80     lidar present (1 / 0)
Action: 2 numbers, clipped to [-1, 1], times vmax = velocity command (heading frame, m/s); the
norm is clipped to vmax.
"""
import math

import numpy as np

OBS_DIM = 81
ACT_DIM = 2
VMAX_REF = 3.0
GOAL_D_REF = 10.0
DEPTH_MAX = 6.0       # m, the D430's useful range at 50 mm baseline (depth_obstacle.py --max)
DEPTH_HALF = 40.0     # deg each side: inside both the factory 640x480 depth (79.5 deg) and the sim's 87 deg
N_DEPTH = 32
LIDAR_MAX = 8.0       # m, YDLIDAR S2 Pro's range in the sim
N_LIDAR = 32
DRONE_R = 0.40        # m, half the 800 mm size limit; clearance = distance - DRONE_R
# goal kinds
PLANE, POINT, FINAL = 1, 0, -1

DEPTH_AZ = np.radians(DEPTH_HALF - (np.arange(N_DEPTH) + 0.5) * (2 * DEPTH_HALF / N_DEPTH))   # left to right
LIDAR_AZ = np.radians(-180.0 + (np.arange(N_LIDAR) + 0.5) * (360.0 / N_LIDAR))                # CCW from behind


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Goals(object):
    """The goal sequence and the rule that advances it (the same rule as training).

    goals: list of (x, y, kind, nx, ny, half_width) in the navigation frame. A plane goal (gate,
    gap, tunnel end) is passed when the position crosses its plane (along n) within half_width
    + PASS_TOL of its centre; a point goal when within POINT_R; a final goal is reached when
    within FINAL_R at under FINAL_V m/s."""
    PASS_TOL = 1.0
    POINT_R = 1.0
    FINAL_R = 0.3
    FINAL_V = 0.3

    def __init__(self, goals):
        self.g = [tuple(float(v) for v in g) for g in goals]
        self.i = 0
        self.done = False

    def update(self, p, v):
        while not self.done and self.i < len(self.g):
            x, y, kind, nx, ny, hw = self.g[self.i]
            dx, dy = p[0] - x, p[1] - y
            if kind == PLANE:
                along = dx * nx + dy * ny
                side = -dx * ny + dy * nx
                ok = along > 0 and abs(side) < hw + self.PASS_TOL
            elif kind == POINT:
                ok = math.hypot(dx, dy) < self.POINT_R
            else:
                ok = math.hypot(dx, dy) < self.FINAL_R and math.hypot(v[0], v[1]) < self.FINAL_V
                if ok:
                    self.done = True
                return
            if not ok:
                return
            self.i += 1

    def current(self):
        if self.i >= len(self.g):
            return None, None
        nxt = self.g[self.i + 1] if self.i + 1 < len(self.g) else None
        return self.g[self.i], nxt


def build_obs(p, v, yaw, roll, pitch, goal, goal2, vmax, last_act, depth_bins, lidar_bins):
    """Observation vector (OBS_DIM,) from navigation-frame quantities.
    p, v: position and velocity (2) in the navigation frame; yaw: heading in that frame (rad);
    goal, goal2: goal tuples (see Goals) or None; depth_bins (N_DEPTH,) and lidar_bins (N_LIDAR,)
    in metres (np.inf = nothing), lidar_bins None = no lidar."""
    o = np.zeros(OBS_DIM, np.float32)
    Rt = rot2(-yaw)  # navigation -> heading frame
    vb = Rt.dot(np.asarray(v, float))
    o[0:2] = np.clip(vb / VMAX_REF, -2, 2)
    o[2], o[3] = roll / 0.5, pitch / 0.5
    if goal is not None:
        d = Rt.dot(np.array([goal[0] - p[0], goal[1] - p[1]]))
        dist = float(np.hypot(d[0], d[1]))
        o[4:6] = d / max(dist, 1e-6)
        o[6] = min(dist, GOAL_D_REF) / GOAL_D_REF
        if goal[2] == PLANE:
            o[7:9] = Rt.dot(np.array([goal[3], goal[4]]))
        o[9] = goal[2]
    if goal2 is not None:
        d = Rt.dot(np.array([goal2[0] - p[0], goal2[1] - p[1]]))
        dist = float(np.hypot(d[0], d[1]))
        o[10:12] = d / max(dist, 1e-6)
        o[12] = min(dist, GOAL_D_REF) / GOAL_D_REF
    o[13] = vmax / VMAX_REF
    o[14:16] = last_act
    o[16:48] = np.minimum(np.asarray(depth_bins, float) / DEPTH_MAX, 1.0)
    if lidar_bins is None:
        o[48:80] = 1.0
        o[80] = 0.0
    else:
        o[48:80] = np.minimum(np.asarray(lidar_bins, float) / LIDAR_MAX, 1.0)
        o[80] = 1.0
    return o


def action_to_vel(act, vmax):
    """Action (2,) -> velocity command in the heading frame (m/s), norm <= vmax."""
    a = np.clip(np.asarray(act, float), -1.0, 1.0) * vmax
    n = float(np.hypot(a[0], a[1]))
    if n > vmax:
        a *= vmax / n
    return a


class DepthBins(object):
    """Depth image -> N_DEPTH horizontal ranges (m), levelled with the FC's roll / pitch.

    As depth_obstacle.py, but the policy's bins: points within +-band m of the drone's height
    and over 0.15 m above the floor, horizontal range, per bin the kth nearest (robust to
    speckles); a bin with fewer than min_pts points or nothing within DEPTH_MAX reads inf."""

    def __init__(self, fx, fy, cx, cy, w, h, step=4, band=0.4, kth=3, min_pts=4, rmin=0.2,
                 cam_pitch=0.0):
        u = np.arange(0, w, step, dtype=np.float32)
        v = np.arange(0, h, step, dtype=np.float32)
        self.xn = ((u - cx) / fx)[None, :]
        self.yn = ((v - cy) / fy)[:, None]
        self.step, self.band, self.kth, self.min_pts, self.rmin = step, band, kth, min_pts, rmin
        self.cam_pitch = cam_pitch
        self.inc = 2 * DEPTH_HALF / N_DEPTH

    def bins(self, z, roll=0.0, pitch=0.0, hagl=2.0):
        """z: depth image in metres (0 or nan = no data). Returns (N_DEPTH,) metres, inf = clear."""
        z = np.asarray(z, np.float32)[::self.step, ::self.step]
        valid = np.isfinite(z) & (z > 0)
        z = np.where(valid, z, 0.0)
        fwd, left, up = z, -self.xn * z, -self.yn * z
        if self.cam_pitch:
            # camera -> body first (camera tilt is fixed to the airframe, before roll/pitch levelling)
            cq, sq = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
            fwd, up = cq * fwd - sq * up, sq * fwd + cq * up
        # body -> level: undo roll (about x), then pitch (about y)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        # roll positive = right side down: a point on the left goes up in the level frame
        l1 = cr * left - sr * up
        u1 = sr * left + cr * up
        # pitch positive = nose up: a point ahead goes up
        f_l = cp * fwd - sp * u1
        u_l = sp * fwd + cp * u1
        rng = np.hypot(f_l, l1)
        az = np.degrees(np.arctan2(l1, f_l))
        ok = valid & (np.abs(u_l) < self.band) & (u_l > -(hagl - 0.15)) & (rng > self.rmin) & (f_l > 0)
        b = np.floor((DEPTH_HALF - az) / self.inc).astype(np.int32)
        ok &= (b >= 0) & (b < N_DEPTH)
        b, r = b[ok], rng[ok]
        out = np.full(N_DEPTH, np.inf)
        near = r < DEPTH_MAX
        b, r = b[near], r[near]
        if b.size:
            order = np.lexsort((r, b))
            bs, rs = b[order], r[order]
            cnt = np.bincount(bs, minlength=N_DEPTH)
            start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
            good = cnt >= self.min_pts
            idx = start[good] + np.minimum(self.kth - 1, cnt[good] - 1)
            out[good] = rs[idx]
        return out


def lidar_bins(angles, ranges, rmin=0.1, rmax=LIDAR_MAX):
    """2D scan (angles rad CCW from forward, ranges m) -> N_LIDAR nearest ranges, inf = clear."""
    a = np.asarray(angles, float)
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    a, r = a[ok], r[ok]
    out = np.full(N_LIDAR, np.inf)
    if r.size:
        k = np.floor(((a + math.pi) % (2 * math.pi)) / (2 * math.pi / N_LIDAR)).astype(np.int32) % N_LIDAR
        np.minimum.at(out, k, r)
    return out


class Policy(object):
    """The exported actor: obs normalisation + tanh MLP + linear head (the Gaussian's mean)."""

    def __init__(self, path):
        d = np.load(path)
        self.mean = d["obs_mean"].astype(np.float32)
        self.std = d["obs_std"].astype(np.float32)
        self.clip = float(d["obs_clip"]) if "obs_clip" in d else 5.0
        n = int(d["n_layers"])
        self.W = [d["W%d" % i].astype(np.float32) for i in range(n)]
        self.b = [d["b%d" % i].astype(np.float32) for i in range(n)]
        self.meta = str(d["meta"]) if "meta" in d else ""
        assert self.W[0].shape[1] == OBS_DIM, "policy expects %d inputs" % self.W[0].shape[1]

    def __call__(self, obs):
        x = np.clip((np.asarray(obs, np.float32) - self.mean) / self.std, -self.clip, self.clip)
        for i in range(len(self.W)):
            x = self.W[i].dot(x) + self.b[i]
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)
