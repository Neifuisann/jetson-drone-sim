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


def obstacle_bins72_to_lidar32(bins72_cm, rmax=LIDAR_MAX):
    """Convert obstacle_px4 72x5 deg body-FRD cm bins (0 deg = fwd, +CW right) -> N_LIDAR (32) FLU CCW bins (m)."""
    b = np.asarray(bins72_cm, dtype=np.float32)
    valid = np.isfinite(b) & (b > 10.0) & (b < 65000.0)
    r = np.where(valid, b * 0.01, np.inf)
    # obstacle_px4 angle k*5 deg is CW from forward -> CCW angle in FLU is -(k*5) deg
    ang_ccw = -np.radians(np.arange(len(b), dtype=np.float32) * (360.0 / max(len(b), 1)))
    return lidar_bins(ang_ccw, r, rmin=0.1, rmax=rmax)


class SafetyShield(object):
    """Swept-capsule corridor braking + tangent-preserving standoff shield (Python 3.6 + NumPy).

    Operates in the heading frame (x forward, y left, FLU). Prevents contact even when the RL
    policy or goal estimate drifts into an obstacle, without falsely braking on parallel walls.
    Defaults match GPU-calibrated Kakute H7 / PX4 v1.18 Monte Carlo parameters.
    """

    def __init__(self, hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80,
                 repulse_speed=0.21, corridor_half_deg=23.0):
        self.hard_standoff = float(hard_standoff)
        self.soft_inflation = float(soft_inflation)
        self.brake_gain = float(brake_gain)
        self.repulse_speed = float(repulse_speed)
        self.corr_cos = math.cos(math.radians(corridor_half_deg))
        self._az = np.concatenate([DEPTH_AZ, LIDAR_AZ]).astype(np.float32)
        self._dx = np.cos(self._az)
        self._dy = np.sin(self._az)

    def filter_vel(self, vel_h, depth_bins=None, lidar_bins_m=None, vmax=1.0):
        """Filter heading-frame velocity (2,) m/s against depth (32,) and lidar (32,) ranges (m).
        Returns (safe_vel_h (2,), min_range_m, room_m, active_bool)."""
        vh = np.asarray(vel_h, dtype=np.float32).copy()
        dr = np.full(N_DEPTH, 10.0, dtype=np.float32) if depth_bins is None else np.where(
            np.isfinite(depth_bins), np.minimum(depth_bins, 10.0), 10.0).astype(np.float32)
        lr = np.full(N_LIDAR, 10.0, dtype=np.float32) if lidar_bins_m is None else np.where(
            np.isfinite(lidar_bins_m), np.minimum(lidar_bins_m, 10.0), 10.0).astype(np.float32)
        ranges = np.concatenate([dr, lr])
        near_i = int(np.argmin(ranges))
        near_r = float(ranges[near_i])

        spd = float(np.hypot(vh[0], vh[1]))
        room = 10.0
        active = False
        if spd > 1e-3:
            ux, uy = vh[0] / spd, vh[1] / spd
            along = self._dx * ux + self._dy * uy
            sin_v = np.sqrt(np.maximum(0.0, 1.0 - along * along))
            lat = ranges * sin_v
            enc = (along > 0.05) & (lat < self.hard_standoff) & (ranges < 9.5)
            if np.any(enc):
                bo = np.sqrt(np.maximum(0.0, self.hard_standoff * self.hard_standoff - lat[enc] * lat[enc]))
                room = min(room, float(np.min(np.maximum(0.0, ranges[enc] * along[enc] - bo))))
            in_cone = along > self.corr_cos
            if np.any(in_cone):
                room = min(room, float(np.min(ranges[in_cone])) - self.hard_standoff)
            safe_spd = min(spd, max(0.0, room * self.brake_gain))
            if safe_spd < spd - 1e-3:
                active = True
                vh[0], vh[1] = ux * safe_spd, uy * safe_spd

        if near_r < self.hard_standoff:
            active = True
            ndx, ndy = float(self._dx[near_i]), float(self._dy[near_i])
            inward = max(0.0, float(vh[0] * ndx + vh[1] * ndy))
            vt_x = float(vh[0]) - inward * ndx
            vt_y = float(vh[1]) - inward * ndy
            vh[0] = -ndx * self.repulse_speed + 0.5 * vt_x
            vh[1] = -ndy * self.repulse_speed + 0.5 * vt_y

        n = float(np.hypot(vh[0], vh[1]))
        if n > vmax:
            vh *= float(vmax) / n
        return vh, near_r, room, active


class GeneralNavController(object):
    """Executive-compatible wrapper (`step_exec(obs)`) around Policy + SafetyShield (Python 3.6).

    Matches the shared offboard_exec.py contract (#7/#8):
      - Input obs dict in NED metres (pos_ned, vel_ned, yaw CW from N, h, bins (72 cm), ...)
      - Converts NED -> internal NWU/FLU heading frame, runs pure-NumPy Policy (< 0.2 ms),
        optionally applies SafetyShield, and converts velocity command back to NED.
      - Never opens sockets or publishes anything; caller owns transport & PX4 Offboard gating.
    """

    def __init__(self, policy_path, goals_ned, vmax=1.0, target_h=1.05, use_shield=True,
                 shield_kw=None, yaw_rate_max=0.244):
        self.policy = Policy(policy_path)
        self.vmax = float(vmax)
        self.target_h = float(target_h)
        self.yaw_rate_max = float(yaw_rate_max)
        self.shield = SafetyShield(**(shield_kw or {})) if use_shield else None
        # Convert NED goals [(n, e, kind[, nx_n, ny_e, hw]), ...] -> NWU (x=N, y=-E)
        nwu_goals = []
        for k, g in enumerate(goals_ned):
            last = (k == len(goals_ned) - 1)
            n_g, e_g = float(g[0]), float(g[1])
            kind = int(g[2]) if len(g) > 2 else (FINAL if last else POINT)
            nx = float(g[3]) if len(g) > 3 else 0.0
            ny = -float(g[4]) if len(g) > 4 else 0.0
            hw = float(g[5]) if len(g) > 5 else 0.0
            nwu_goals.append((n_g, -e_g, kind, nx, ny, hw))
        self.goals = Goals(nwu_goals)
        self.last_act = np.zeros(2, dtype=np.float32)
        self.cancelled = False

    def step_exec(self, obs):
        if obs.get("pilot_override", False):
            self.cancelled = True
        if self.cancelled:
            return dict(mode="cancel", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="cancel", reason="pilot_override", fallback=False,
                        request_land=False, request_hold=False, done=False, events=[], meta={})
        pos = obs.get("pos_ned")
        vel = obs.get("vel_ned")
        yaw_ned = obs.get("yaw")
        h = obs.get("h")
        if pos is None or vel is None or yaw_ned is None or h is None or not obs.get("fresh", True):
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="hold", reason="stale_or_invalid_inputs", fallback=False,
                        request_land=False, request_hold=True, done=False, events=[], meta={})

        # NED -> NWU (x=N, y=-E, yaw_nwu=-yaw_ned)
        p_nwu = np.array([float(pos[0]), -float(pos[1])], dtype=np.float64)
        v_nwu = np.array([float(vel[0]), -float(vel[1])], dtype=np.float64)
        yaw_nwu = -float(yaw_ned)
        roll = float(obs.get("roll", 0.0))
        pitch = -float(obs.get("pitch", 0.0))  # FRD nose-up + vs FLU pitch convention

        self.goals.update(p_nwu, v_nwu)
        g1, g2 = self.goals.current()
        if self.goals.done or g1 is None:
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="done", reason="goals_complete", fallback=False,
                        request_land=False, request_hold=True, done=True, events=[], meta={})

        lb = obs.get("lidar_bins")
        if lb is None and obs.get("bins") is not None:
            lb = obstacle_bins72_to_lidar32(obs["bins"])
        db = obs.get("depth_bins")
        if db is None:
            # Derive forward +-40 deg depth proxy from 72-bin obstacle array if raw depth not passed
            if obs.get("bins") is not None:
                b72 = np.asarray(obs["bins"], dtype=np.float32)
                b_m = np.where(np.isfinite(b72) & (b72 > 10.0) & (b72 < 65000.0), b72 * 0.01, np.inf)
                # Map DEPTH_AZ (+40.. -40 deg CCW) -> CW index k = round((-deg % 360) / 5) % 72
                k_idx = np.round(((-np.degrees(DEPTH_AZ)) % 360.0) / 5.0).astype(np.int32) % 72
                db = np.minimum(b_m[k_idx], DEPTH_MAX)
                db = np.where(db >= DEPTH_MAX, np.inf, db)
            else:
                db = np.full(N_DEPTH, np.inf, dtype=np.float32)

        o = build_obs(p_nwu, v_nwu, yaw_nwu, roll, pitch, g1, g2, self.vmax, self.last_act, db, lb)
        act = self.policy(o)
        vh = action_to_vel(act, self.vmax)
        shield_active = False
        near_r, room = 10.0, 10.0
        if self.shield is not None:
            vh, near_r, room, shield_active = self.shield.filter_vel(vh, db, lb, vmax=self.vmax)
        self.last_act = np.clip(vh / max(self.vmax, 1e-6), -1.0, 1.0).astype(np.float32)

        # Heading FLU -> NWU -> NED
        v_nwu_cmd = rot2(yaw_nwu).dot(vh)
        vn = float(v_nwu_cmd[0])
        ve = float(-v_nwu_cmd[1])
        vd = float(np.clip((float(h) - self.target_h) * 0.8, -0.35, 0.35))
        return dict(
            mode="vel_ned", vn=vn, ve=ve, vd=vd, yaw_rate=0.0,
            pn=None, pe=None, pd=None, yaw=None,
            phase="rl_shield" if shield_active else "rl_nav",
            reason="", fallback=False, request_land=False, request_hold=False,
            done=False, events=[],
            meta={"goal_i": self.goals.i, "near_r_m": round(near_r, 3),
                  "room_m": round(room, 3), "shield_active": shield_active},
        )
