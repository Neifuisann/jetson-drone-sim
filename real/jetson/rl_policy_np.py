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


def _finite_or(val, default=0.0):
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clean_range_bins(bins, n_expected, rmax):
    if bins is None:
        return np.ones(n_expected, dtype=np.float32)
    arr = np.asarray(bins, dtype=np.float64).ravel()
    if arr.size != n_expected:
        out = np.ones(n_expected, dtype=np.float32)
        m = min(arr.size, n_expected)
        if m > 0:
            sub = arr[:m]
            ok = np.isfinite(sub) & (sub >= 0.0)
            out[:m] = np.where(ok, np.clip(sub / rmax, 0.0, 1.0), 1.0).astype(np.float32)
        return out
    ok = np.isfinite(arr) & (arr >= 0.0)
    return np.where(ok, np.clip(arr / rmax, 0.0, 1.0), 1.0).astype(np.float32)


def build_obs(p, v, yaw, roll, pitch, goal, goal2, vmax, last_act, depth_bins, lidar_bins):
    """Observation vector (OBS_DIM,) from navigation-frame quantities.
    p, v: position and velocity (2) in the navigation frame; yaw: heading in that frame (rad);
    goal, goal2: goal tuples (see Goals) or None; depth_bins (N_DEPTH,) and lidar_bins (N_LIDAR,)
    in metres (np.inf = nothing), lidar_bins None = no lidar."""
    o = np.zeros(OBS_DIM, np.float32)
    yaw_f = _finite_or(yaw, 0.0)
    Rt = rot2(-yaw_f)  # navigation -> heading frame
    pa = np.asarray(p, float)
    va = np.asarray(v, float)
    p_ok = pa.size >= 2 and np.all(np.isfinite(pa[:2]))
    v_clean = np.array([_finite_or(va[0], 0.0), _finite_or(va[1], 0.0)], dtype=np.float64) if va.size >= 2 else np.zeros(2)
    vb = Rt.dot(v_clean)
    o[0:2] = np.clip(vb / VMAX_REF, -2.0, 2.0)
    o[2], o[3] = _finite_or(roll, 0.0) / 0.5, _finite_or(pitch, 0.0) / 0.5
    if goal is not None and p_ok and len(goal) >= 3:
        gx, gy = _finite_or(goal[0], float("nan")), _finite_or(goal[1], float("nan"))
        if math.isfinite(gx) and math.isfinite(gy):
            d = Rt.dot(np.array([gx - float(pa[0]), gy - float(pa[1])]))
            dist = float(np.hypot(d[0], d[1]))
            if math.isfinite(dist):
                o[4:6] = d / max(dist, 1e-6)
                o[6] = min(dist, GOAL_D_REF) / GOAL_D_REF
        gkind = _finite_or(goal[2], 0.0)
        if gkind == PLANE and len(goal) >= 5:
            nx, ny = _finite_or(goal[3], float("nan")), _finite_or(goal[4], float("nan"))
            if math.isfinite(nx) and math.isfinite(ny):
                o[7:9] = Rt.dot(np.array([nx, ny]))
        o[9] = gkind
    if goal2 is not None and p_ok and len(goal2) >= 2:
        g2x, g2y = _finite_or(goal2[0], float("nan")), _finite_or(goal2[1], float("nan"))
        if math.isfinite(g2x) and math.isfinite(g2y):
            d = Rt.dot(np.array([g2x - float(pa[0]), g2y - float(pa[1])]))
            dist = float(np.hypot(d[0], d[1]))
            if math.isfinite(dist):
                o[10:12] = d / max(dist, 1e-6)
                o[12] = min(dist, GOAL_D_REF) / GOAL_D_REF
    vmax_f = max(0.0, _finite_or(vmax, 0.0))
    o[13] = vmax_f / VMAX_REF
    la = np.asarray(last_act, float).ravel() if last_act is not None else np.zeros(2)
    if la.size >= 2:
        o[14] = np.clip(_finite_or(la[0], 0.0), -1.0, 1.0)
        o[15] = np.clip(_finite_or(la[1], 0.0), -1.0, 1.0)
    o[16:48] = _clean_range_bins(depth_bins, N_DEPTH, DEPTH_MAX)
    if lidar_bins is None:
        o[48:80] = 1.0
        o[80] = 0.0
    else:
        o[48:80] = _clean_range_bins(lidar_bins, N_LIDAR, LIDAR_MAX)
        o[80] = 1.0
    return o


def action_to_vel(act, vmax):
    """Action (2,) -> velocity command in the heading frame (m/s), norm <= vmax."""
    vm = _finite_or(vmax, 0.0)
    if vm <= 0.0:
        return np.zeros(ACT_DIM, dtype=np.float64)
    raw = np.asarray(act, dtype=np.float64).ravel()
    if raw.size < ACT_DIM:
        return np.zeros(ACT_DIM, dtype=np.float64)
    clean = np.where(np.isfinite(raw[:ACT_DIM]), raw[:ACT_DIM], 0.0)
    a = np.clip(clean, -1.0, 1.0) * vm
    n = float(np.hypot(a[0], a[1]))
    if n > vm:
        a *= vm / n
    return a


class DepthBins(object):
    """Depth image -> N_DEPTH horizontal ranges (m), levelled with the FC's roll / pitch.

    As depth_obstacle.py, but the policy's bins: points within +-band m of the drone's height
    and over 0.15 m above the floor, horizontal range, per bin the kth nearest (robust to
    speckles); a bin with fewer than min_pts points or nothing within DEPTH_MAX reads inf."""

    def __init__(self, fx, fy, cx, cy, w, h, step=4, band=0.4, kth=3, min_pts=4, rmin=0.2,
                 cam_pitch=0.0):
        if fx <= 0 or fy <= 0 or step <= 0 or w <= 0 or h <= 0:
            raise ValueError("invalid DepthBins geometry: fx=%s fy=%s w=%s h=%s step=%s" % (fx, fy, w, h, step))
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.w, self.h = int(w), int(h)
        u = np.arange(0, self.w, step, dtype=np.float32)
        v = np.arange(0, self.h, step, dtype=np.float32)
        self.xn = ((u - self.cx) / self.fx)[None, :]
        self.yn = ((v - self.cy) / self.fy)[:, None]
        self.step, self.band, self.kth, self.min_pts, self.rmin = int(step), float(band), int(kth), int(min_pts), float(rmin)
        self.cam_pitch = float(cam_pitch)
        self.inc = 2 * DEPTH_HALF / N_DEPTH

    def bins(self, z, roll=0.0, pitch=0.0, hagl=2.0):
        """z: depth image in metres (0 or nan = no data). Returns (N_DEPTH,) metres, inf = clear."""
        out = np.full(N_DEPTH, np.inf)
        z_arr = np.asarray(z, np.float32)
        if z_arr.ndim != 2 or z_arr.size == 0:
            return out
        z_sub = z_arr[::self.step, ::self.step]
        if z_sub.size == 0:
            return out
        hs, ws = z_sub.shape
        if ws == self.xn.shape[1] and hs == self.yn.shape[0]:
            xn, yn = self.xn, self.yn
        else:
            sx = float(z_arr.shape[1]) / float(self.w)
            sy = float(z_arr.shape[0]) / float(self.h)
            u = np.arange(0, z_arr.shape[1], self.step, dtype=np.float32)
            v = np.arange(0, z_arr.shape[0], self.step, dtype=np.float32)
            xn = ((u - self.cx * sx) / (self.fx * sx))[None, :]
            yn = ((v - self.cy * sy) / (self.fy * sy))[:, None]
        roll_f = _finite_or(roll, 0.0)
        pitch_f = _finite_or(pitch, 0.0)
        hagl_f = _finite_or(hagl, 2.0)
        valid = np.isfinite(z_sub) & (z_sub > 0.0) & (z_sub < 1e6)
        z_sub = np.where(valid, z_sub, np.float32(0.0))
        fwd, left, up = z_sub, -xn * z_sub, -yn * z_sub
        if self.cam_pitch:
            # camera -> body first (camera tilt is fixed to the airframe, before roll/pitch levelling)
            cq, sq = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
            fwd, up = cq * fwd - sq * up, sq * fwd + cq * up
        # body -> level: undo roll (about x), then pitch (about y)
        cr, sr, cp, sp = math.cos(roll_f), math.sin(roll_f), math.cos(pitch_f), math.sin(pitch_f)
        # roll positive = right side down: a point on the left goes up in the level frame
        l1 = cr * left - sr * up
        u1 = sr * left + cr * up
        # pitch positive = nose up: a point ahead goes up
        f_l = cp * fwd - sp * u1
        u_l = sp * fwd + cp * u1
        rng = np.hypot(f_l, l1)
        az = np.degrees(np.arctan2(l1, f_l))
        ok = (valid & np.isfinite(rng) & np.isfinite(az)
              & (np.abs(u_l) < self.band) & (u_l > -(hagl_f - 0.15))
              & (rng > self.rmin) & (f_l > 0.0))
        if not np.any(ok):
            return out
        b = np.floor((DEPTH_HALF - az[ok]) / self.inc).astype(np.int32)
        r = rng[ok]
        in_fov = (b >= 0) & (b < N_DEPTH) & (r < DEPTH_MAX)
        b, r = b[in_fov], r[in_fov]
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
    a = np.asarray(angles, float).ravel()
    r = np.asarray(ranges, float).ravel()
    n = min(a.size, r.size)
    out = np.full(N_LIDAR, np.inf)
    if n == 0:
        return out
    a, r = a[:n], r[:n]
    ok = np.isfinite(a) & np.isfinite(r) & (r > rmin) & (r < rmax)
    a, r = a[ok], r[ok]
    if r.size:
        k = np.floor(((a + math.pi) % (2 * math.pi)) / (2 * math.pi / N_LIDAR)).astype(np.int32) % N_LIDAR
        np.minimum.at(out, k, r)
    return out


def _sigmoid_f32(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-20.0), np.float32(20.0))))


class Policy(object):
    """Exported actor: obs normalisation + tanh MLP, GRU-128 (`gru_v5`/`gru_v6`), OR `circ_gru_v7` in pure NumPy.

    Auto-detects architecture from the `.npz` `arch` key (defaults to `'mlp'` when absent for 100%
    backward compatibility with legacy policies). Strictly Python 3.6.9 + NumPy only.
    """

    def __init__(self, path):
        with np.load(path) as d:
            if "arch" in d:
                arch_raw = d["arch"]
                self.arch = str(arch_raw.item()) if getattr(arch_raw, "ndim", 0) == 0 else str(arch_raw)
            else:
                self.arch = "mlp"
            self.mean = np.asarray(d["obs_mean"], dtype=np.float32)
            raw_std = np.asarray(d["obs_std"], dtype=np.float32)
            self.clip = float(d["obs_clip"]) if "obs_clip" in d else 5.0
            if "meta" in d:
                meta_raw = d["meta"]
                self.meta = str(meta_raw.item()) if getattr(meta_raw, "ndim", 0) == 0 else str(meta_raw)
            else:
                self.meta = ""

            if self.mean.shape != (OBS_DIM,) or raw_std.shape != (OBS_DIM,):
                raise ValueError("policy obs_mean/obs_std must have shape (%d,)" % OBS_DIM)
            if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(raw_std))):
                raise ValueError("policy obs_mean/obs_std contain non-finite values")
            if not math.isfinite(self.clip) or self.clip <= 0.0:
                raise ValueError("policy obs_clip must be finite and > 0 (got %s)" % self.clip)

            if self.arch == "circ_gru_v7":
                self.is_recurrent = True
                self.std = np.maximum(raw_std, np.float32(0.25)).astype(np.float32)
                if "out_act" in d:
                    oa_raw = d["out_act"]
                    self.out_act = str(oa_raw.item()) if getattr(oa_raw, "ndim", 0) == 0 else str(oa_raw)
                else:
                    self.out_act = "tanh"
                self.lid_conv_w = np.ascontiguousarray(d["lid_conv_w"], dtype=np.float32)
                self.lid_conv_b = np.ascontiguousarray(d["lid_conv_b"], dtype=np.float32)
                self.lid_fc_w = np.ascontiguousarray(d["lid_fc_w"], dtype=np.float32)
                self.lid_fc_b = np.ascontiguousarray(d["lid_fc_b"], dtype=np.float32)
                self.dep_conv_w = np.ascontiguousarray(d["dep_conv_w"], dtype=np.float32)
                self.dep_conv_b = np.ascontiguousarray(d["dep_conv_b"], dtype=np.float32)
                self.dep_fc_w = np.ascontiguousarray(d["dep_fc_w"], dtype=np.float32)
                self.dep_fc_b = np.ascontiguousarray(d["dep_fc_b"], dtype=np.float32)
                self.st_fc_w = np.ascontiguousarray(d["st_fc_w"], dtype=np.float32)
                self.st_fc_b = np.ascontiguousarray(d["st_fc_b"], dtype=np.float32)
                self.gru_ih_w = np.ascontiguousarray(d["gru_ih_w"], dtype=np.float32)
                self.gru_ih_b = np.ascontiguousarray(d["gru_ih_b"], dtype=np.float32)
                self.gru_hh_w = np.ascontiguousarray(d["gru_hh_w"], dtype=np.float32)
                self.gru_hh_b = np.ascontiguousarray(d["gru_hh_b"], dtype=np.float32)
                self.head_fc1_w = np.ascontiguousarray(d["head_fc1_w"], dtype=np.float32)
                self.head_fc1_b = np.ascontiguousarray(d["head_fc1_b"], dtype=np.float32)
                self.head_fc2_w = np.ascontiguousarray(d["head_fc2_w"], dtype=np.float32)
                self.head_fc2_b = np.ascontiguousarray(d["head_fc2_b"], dtype=np.float32)
                expected = (
                    ("lid_conv_w", self.lid_conv_w, (16, 3, 5)),
                    ("lid_conv_b", self.lid_conv_b, (16,)),
                    ("lid_fc_w", self.lid_fc_w, (48, 256)),
                    ("lid_fc_b", self.lid_fc_b, (48,)),
                    ("dep_conv_w", self.dep_conv_w, (12, 2, 5)),
                    ("dep_conv_b", self.dep_conv_b, (12,)),
                    ("dep_fc_w", self.dep_fc_w, (32, 192)),
                    ("dep_fc_b", self.dep_fc_b, (32,)),
                    ("st_fc_w", self.st_fc_w, (48, 21)),
                    ("st_fc_b", self.st_fc_b, (48,)),
                    ("gru_ih_w", self.gru_ih_w, (384, 128)),
                    ("gru_ih_b", self.gru_ih_b, (384,)),
                    ("gru_hh_w", self.gru_hh_w, (384, 128)),
                    ("gru_hh_b", self.gru_hh_b, (384,)),
                    ("head_fc1_w", self.head_fc1_w, (96, 256)),
                    ("head_fc1_b", self.head_fc1_b, (96,)),
                    ("head_fc2_w", self.head_fc2_w, (2, 96)),
                    ("head_fc2_b", self.head_fc2_b, (2,)),
                )
                for nm, arr, shp in expected:
                    if arr.shape != shp:
                        raise ValueError("circ_gru_v7 %s shape %s != expected %s" % (nm, arr.shape, shp))
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("policy tensor %s contains non-finite values" % nm)
                # Precomputed im2col gather matrices & BLAS GEMM flattened kernels (zero Python loops)
                self._lid_w_flat = np.ascontiguousarray(self.lid_conv_w.reshape(16, 15))
                self._lid_b_col = self.lid_conv_b.reshape(16, 1)
                self._dep_w_flat = np.ascontiguousarray(self.dep_conv_w.reshape(12, 10))
                self._dep_b_col = self.dep_conv_b.reshape(12, 1)
                offs = np.arange(5, dtype=np.int32)[:, None]
                outs = (2 * np.arange(16, dtype=np.int32) - 2)[None, :]
                self._lid_idx = np.ascontiguousarray(((outs + offs) % N_LIDAR).reshape(80))
                self._dep_idx = np.ascontiguousarray(np.clip(outs + offs, 0, N_DEPTH - 1).reshape(80))
                self._lid_col = np.empty((15, 16), dtype=np.float32)
                self._dep_col = np.empty((10, 16), dtype=np.float32)
                self._state_21 = np.empty(21, dtype=np.float32)
                self._e_128 = np.empty(128, dtype=np.float32)
                self._eh_256 = np.empty(256, dtype=np.float32)
                self._z32 = np.zeros(N_LIDAR, dtype=np.float32)
                self._s4_default = np.zeros(4, dtype=np.float32)
                self.e_dim = 128
                self.h_dim = 128
                self.h = np.zeros(self.h_dim, dtype=np.float32)
                self.W = []
                self.b = []
            elif self.arch in ("gru", "gru_v5", "gru_v6"):
                self.is_recurrent = True
                self.std = np.maximum(raw_std, np.float32(0.25)).astype(np.float32)
                self.enc_w = np.asarray(d["enc_w"], dtype=np.float32)
                self.enc_b = np.asarray(d["enc_b"], dtype=np.float32)
                self.gru_w_ih = np.asarray(d["gru_w_ih"], dtype=np.float32)
                self.gru_b_ih = np.asarray(d["gru_b_ih"], dtype=np.float32)
                self.gru_w_hh = np.asarray(d["gru_w_hh"], dtype=np.float32)
                self.gru_b_hh = np.asarray(d["gru_b_hh"], dtype=np.float32)
                self.head_w0 = np.asarray(d["head_w0"], dtype=np.float32)
                self.head_b0 = np.asarray(d["head_b0"], dtype=np.float32)
                self.head_w1 = np.asarray(d["head_w1"], dtype=np.float32)
                self.head_b1 = np.asarray(d["head_b1"], dtype=np.float32)
                for nm, arr in (
                    ("enc_w", self.enc_w), ("enc_b", self.enc_b),
                    ("gru_w_ih", self.gru_w_ih), ("gru_b_ih", self.gru_b_ih),
                    ("gru_w_hh", self.gru_w_hh), ("gru_b_hh", self.gru_b_hh),
                    ("head_w0", self.head_w0), ("head_b0", self.head_b0),
                    ("head_w1", self.head_w1), ("head_b1", self.head_b1),
                ):
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("policy tensor %s contains non-finite values" % nm)
                if self.enc_w.ndim != 2 or self.enc_w.shape[1] != OBS_DIM:
                    raise ValueError("GRU policy expects %d inputs" % OBS_DIM)
                self.e_dim = int(self.enc_w.shape[0])
                if self.gru_w_hh.ndim != 2:
                    raise ValueError("GRU gru_w_hh must be 2D")
                self.h_dim = int(self.gru_w_hh.shape[1])
                if self.enc_b.shape != (self.e_dim,):
                    raise ValueError("GRU enc_b shape mismatch")
                if self.gru_w_ih.shape != (3 * self.h_dim, self.e_dim) or self.gru_b_ih.shape != (3 * self.h_dim,):
                    raise ValueError("GRU ih weight/bias shape mismatch")
                if self.gru_w_hh.shape != (3 * self.h_dim, self.h_dim) or self.gru_b_hh.shape != (3 * self.h_dim,):
                    raise ValueError("GRU hh weight/bias shape mismatch")
                if self.head_w0.ndim != 2 or self.head_w0.shape[1] != self.e_dim + self.h_dim:
                    raise ValueError("GRU head_w0 shape mismatch")
                if self.head_b0.shape != (self.head_w0.shape[0],):
                    raise ValueError("GRU head_b0 shape mismatch")
                if self.head_w1.shape != (ACT_DIM, self.head_w0.shape[0]) or self.head_b1.shape != (ACT_DIM,):
                    raise ValueError("GRU head_w1/head_b1 shape mismatch")
                self.h = np.zeros(self.h_dim, dtype=np.float32)
                self._eh = np.empty(self.e_dim + self.h_dim, dtype=np.float32)
                self.W = []
                self.b = []
            elif self.arch == "mlp":
                self.is_recurrent = False
                n = int(d["n_layers"])
                if n < 1:
                    raise ValueError("policy must have at least 1 layer (got %d)" % n)
                self.W = [d["W%d" % i].astype(np.float32) for i in range(n)]
                self.b = [d["b%d" % i].astype(np.float32) for i in range(n)]
                if self.W[0].ndim != 2 or self.W[0].shape[1] != OBS_DIM:
                    raise ValueError("policy expects %d inputs" % (self.W[0].shape[1] if self.W[0].ndim == 2 else -1))
                for i in range(len(self.W)):
                    if not (np.all(np.isfinite(self.W[i])) and np.all(np.isfinite(self.b[i]))):
                        raise ValueError("policy layer %d weights/biases contain non-finite values" % i)
                    if self.W[i].ndim != 2 or self.b[i].shape != (self.W[i].shape[0],):
                        raise ValueError("policy layer %d shape mismatch" % i)
                    if i > 0 and self.W[i].shape[1] != self.W[i - 1].shape[0]:
                        raise ValueError("policy layer %d input dim mismatch" % i)
                if self.W[-1].shape[0] != ACT_DIM:
                    raise ValueError("policy output dim must be %d (got %d)" % (ACT_DIM, self.W[-1].shape[0]))
                # Guard constant-feature std == 0 (or negative) against 0/0 = NaN
                self.std = np.where(raw_std > 1e-6, raw_std, np.float32(1.0)).astype(np.float32)
                self.h = None
            else:
                raise ValueError("unsupported policy arch %r in %s" % (self.arch, path))

    def reset(self):
        """Reset recurrent hidden state (no-op for feedforward MLP policies)."""
        if self.is_recurrent and self.h is not None:
            self.h.fill(0.0)

    def _call_circ_gru_v7(self, o, temporal=None):
        if not np.all(np.isfinite(o)):
            return np.zeros(ACT_DIM, dtype=np.float32)
        if temporal is not None:
            try:
                rm_raw, vo_raw, dm_raw, sc_raw = temporal
                r_mem = np.asarray(rm_raw, dtype=np.float32).ravel()
                v_obs = np.asarray(vo_raw, dtype=np.float32).ravel()
                d_mem = np.asarray(dm_raw, dtype=np.float32).ravel()
                sc4 = np.asarray(sc_raw, dtype=np.float32).ravel()
            except (TypeError, ValueError):
                return np.zeros(ACT_DIM, dtype=np.float32)
            if (r_mem.size != N_LIDAR or v_obs.size != N_LIDAR or d_mem.size != N_DEPTH or sc4.size != 4):
                return np.zeros(ACT_DIM, dtype=np.float32)
            if not (np.all(np.isfinite(r_mem)) and np.all(np.isfinite(v_obs))
                    and np.all(np.isfinite(d_mem)) and np.all(np.isfinite(sc4))):
                return np.zeros(ACT_DIM, dtype=np.float32)
        else:
            r_mem = np.clip(o[48:80], np.float32(0.0), np.float32(1.0))
            v_obs = self._z32
            d_mem = np.clip(o[16:48], np.float32(0.0), np.float32(1.0))
            self._s4_default[0] = np.float32(0.0)
            self._s4_default[1] = np.float32(r_mem.min())
            self._s4_default[2] = np.float32(0.0)
            self._s4_default[3] = np.float32(0.0)
            sc4 = self._s4_default

        x = np.clip((o - self.mean) / self.std, -self.clip, self.clip)
        lid_idx = self._lid_idx
        lid_col = self._lid_col
        lid_col[:5] = x[48:80][lid_idx].reshape(5, 16)
        lid_col[5:10] = r_mem[lid_idx].reshape(5, 16)
        lid_col[10:15] = v_obs[lid_idx].reshape(5, 16)
        l_conv = np.tanh(self._lid_w_flat.dot(lid_col) + self._lid_b_col).ravel()

        dep_idx = self._dep_idx
        dep_col = self._dep_col
        dep_col[:5] = x[16:48][dep_idx].reshape(5, 16)
        dep_col[5:10] = d_mem[dep_idx].reshape(5, 16)
        d_conv = np.tanh(self._dep_w_flat.dot(dep_col) + self._dep_b_col).ravel()

        s21 = self._state_21
        s21[:16] = x[:16]
        s21[16] = x[80]
        s21[17:21] = sc4

        e = self._e_128
        e[:48] = np.tanh(self.lid_fc_w.dot(l_conv) + self.lid_fc_b)
        e[48:80] = np.tanh(self.dep_fc_w.dot(d_conv) + self.dep_fc_b)
        e[80:128] = np.tanh(self.st_fc_w.dot(s21) + self.st_fc_b)

        gi = self.gru_ih_w.dot(e) + self.gru_ih_b
        gh = self.gru_hh_w.dot(self.h) + self.gru_hh_b
        H = 128
        r = _sigmoid_f32(gi[:H] + gh[:H])
        z = _sigmoid_f32(gi[H:2 * H] + gh[H:2 * H])
        n_g = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h_new = ((np.float32(1.0) - z) * n_g + z * self.h).astype(np.float32)
        if not np.all(np.isfinite(h_new)):
            self.h.fill(0.0)
            return np.zeros(ACT_DIM, dtype=np.float32)
        self.h = h_new
        eh = self._eh_256
        eh[:128] = e
        eh[128:] = self.h
        h1 = np.tanh(self.head_fc1_w.dot(eh) + self.head_fc1_b)
        raw_out = self.head_fc2_w.dot(h1) + self.head_fc2_b
        if not np.all(np.isfinite(raw_out)):
            return np.zeros(ACT_DIM, dtype=np.float32)
        if self.out_act == "clip":
            return np.clip(raw_out, np.float32(-1.0), np.float32(1.0))
        return np.tanh(raw_out).astype(np.float32)

    def __call__(self, obs, temporal=None):
        o = np.asarray(obs, np.float32).ravel()
        if o.size != OBS_DIM:
            return np.zeros(ACT_DIM, dtype=np.float32)
        if self.arch == "circ_gru_v7":
            return self._call_circ_gru_v7(o, temporal=temporal)
        if self.is_recurrent:
            if not np.all(np.isfinite(o)):
                # Never poison recurrent hidden state h on non-finite observations
                return np.zeros(ACT_DIM, dtype=np.float32)
            x = np.clip((o - self.mean) / self.std, -self.clip, self.clip)
            e = np.tanh(self.enc_w.dot(x) + self.enc_b)
            gi = self.gru_w_ih.dot(e) + self.gru_b_ih
            gh = self.gru_w_hh.dot(self.h) + self.gru_b_hh
            H = self.h_dim
            r = _sigmoid_f32(gi[:H] + gh[:H])
            z = _sigmoid_f32(gi[H:2 * H] + gh[H:2 * H])
            n_g = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h_new = ((np.float32(1.0) - z) * n_g + z * self.h).astype(np.float32)
            if not np.all(np.isfinite(h_new)):
                self.h.fill(0.0)
                return np.zeros(ACT_DIM, dtype=np.float32)
            self.h = h_new
            self._eh[:self.e_dim] = e
            self._eh[self.e_dim:] = self.h
            h0 = np.tanh(self.head_w0.dot(self._eh) + self.head_b0)
            act = self.head_w1.dot(h0) + self.head_b1
            if not np.all(np.isfinite(act)):
                return np.zeros(ACT_DIM, dtype=np.float32)
            return np.clip(act, np.float32(-1.0), np.float32(1.0))

        o_clean = np.where(np.isnan(o), self.mean, o)
        with np.errstate(invalid="ignore", over="ignore"):
            x = np.clip((o_clean - self.mean) / self.std, -self.clip, self.clip)
        x = np.where(np.isfinite(x), x, np.float32(0.0))
        for i in range(len(self.W)):
            x = self.W[i].dot(x) + self.b[i]
            if i < len(self.W) - 1:
                x = np.tanh(x)
        if not np.all(np.isfinite(x)):
            return np.zeros(ACT_DIM, dtype=np.float32)
        return np.clip(x, -1.0, 1.0)


def obstacle_bins72_to_lidar32(bins72_cm, rmax=LIDAR_MAX):
    """Convert obstacle_px4 72x5 deg body-FRD cm bins (0 deg = fwd, +CW right) -> N_LIDAR (32) FLU CCW bins (m)."""
    b = np.asarray(bins72_cm, dtype=np.float32).ravel()
    valid = np.isfinite(b) & (b > 10.0) & (b < 65000.0)
    r = np.where(valid, b * 0.01, np.inf)
    # obstacle_px4 angle k*5 deg is CW from forward -> CCW angle in FLU is -(k*5) deg
    ang_ccw = -np.radians(np.arange(len(b), dtype=np.float32) * (360.0 / max(len(b), 1)))
    return lidar_bins(ang_ccw, r, rmin=0.1, rmax=rmax)


def _shield_bins(bins, n_expected, valid=None):
    out = np.full(n_expected, 10.0, dtype=np.float32)
    if bins is None:
        return out
    arr = np.asarray(bins, dtype=np.float64).ravel()
    m = min(arr.size, n_expected)
    if m > 0:
        sub = arr[:m]
        ok = np.isfinite(sub) & (sub >= 0.0)
        if valid is not None:
            valid[:m] = ok & (sub <= 10.0)
        out[:m] = np.where(ok, np.minimum(sub, np.float32(10.0)), np.float32(10.0)).astype(np.float32)
    return out


_QP_EPS = 1e-9
_QP_MAX_COORD = 1e7


def make_halfplane(nx, ny, c):
    """Convert half-plane constraint n . v >= c into directed line (px, py, dx, dy).

    Feasible half-plane is to the LEFT of directed line p + t * d:
      det(d, v - p) = dx * (vy - py) - dy * (vx - px) = nx * vx + ny * vy - c >= 0
    with d = (ny, -nx) / ||n|| and p = (c / ||n||^2) * (nx, ny).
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
        denom = dx * idy - dy * idx  # det(d_line, d_i)
        num = idx * (py - ipy) - idy * (px - ipx)  # det(d_i, p_line - p_i)
        if not (math.isfinite(denom) and math.isfinite(num)):
            return False, 0.0, 0.0
        if abs(denom) <= _QP_EPS:
            if num < -_QP_EPS:
                return False, 0.0, 0.0
            continue
        t = num / denom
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
        if dx * (ry - py) - dy * (rx - px) < -1e-8:
            ok, nx, ny = _linear_program_1(lines, i, radius, opt_x, opt_y, direction_opt)
            if not ok:
                return i, rx, ry
            rx, ry = nx, ny
    return len(lines), rx, ry


def _linear_program_3(lines, num_obst_lines, begin_line, radius, rx, ry):
    distance = 0.0
    n_lines = len(lines)
    for i in range(begin_line, n_lines):
        ipx, ipy, idx, idy = lines[i]
        # Violation of line i: -det(d_i, r - p_i) = det(d_i, p_i - r)
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if viol > distance + 1e-8:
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
                    ptx = ipx + t_int * idx
                    pty = ipy + t_int * idy
                pdx = jdx - idx
                pdy = jdy - idy
                pn = math.hypot(pdx, pdy)
                if pn > _QP_EPS:
                    proj_lines.append((ptx, pty, pdx / pn, pdy / pn))

            # Maximize along inward-safe normal of line i: (-idy, idx)
            fail_k, cand_x, cand_y = _linear_program_2(proj_lines, radius, -idy, idx, True)
            if fail_k == len(proj_lines):
                rx, ry = cand_x, cand_y
            distance = max(0.0, idx * (ipy - ry) - idy * (ipx - rx))
    return rx, ry


def solve_2d_halfplane_qp(v_nom_x, v_nom_y, lines, vmax, num_fixed_lines=0):
    """Exact 2D minimum-intervention QP over ||v|| <= vmax and half-plane lines (px, py, dx, dy).

    Based on RVO2 linearProgram1/2/3 (van den Berg et al., STAR 2011).
    Returns (vx, vy, feasible_bool). When constraints are mutually infeasible (pinched corridor),
    solves the exact minimax-violation projection, relaxing fixed lines if even those pinch.
    Sanitizes non-finite, unnormalized, or overflow-prone (> 1e7) input lines so it ALWAYS returns
    a finite velocity with ||v|| <= vmax.
    """
    if not (math.isfinite(v_nom_x) and math.isfinite(v_nom_y) and math.isfinite(vmax)) or vmax <= 0.0:
        return 0.0, 0.0, True
    vmax_f = min(float(vmax), 1e6)
    vx_f = float(v_nom_x)
    vy_f = float(v_nom_y)
    n_fix_in = max(0, int(num_fixed_lines))

    # Sanitize lines: drop None/non-finite/degenerate directions, unit-normalize d, and re-center
    # huge-coordinate lines (e.g. |px| >= 1e155) to prevent px*px + py*py overflow -> disc = NaN.
    clean_lines = []
    n_fix_clean = 0
    if lines:
        for idx_l, ln in enumerate(lines):
            if ln is None or len(ln) != 4:
                continue
            try:
                px, py, dx, dy = float(ln[0]), float(ln[1]), float(ln[2]), float(ln[3])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(dx) and math.isfinite(dy)):
                continue
            dn = math.hypot(dx, dy)
            if not math.isfinite(dn) or dn < _QP_EPS:
                continue
            if abs(dn - 1.0) > 1e-6:
                inv_d = 1.0 / dn
                dx *= inv_d
                dy *= inv_d
            if abs(px) > _QP_MAX_COORD or abs(py) > _QP_MAX_COORD:
                # Half-plane is (-dy)*vx + dx*vy >= c with c = dx*py - dy*px
                c_val = dx * py - dy * px
                if not math.isfinite(c_val):
                    continue
                if c_val <= -vmax_f - 1.0:
                    # Entire ||v|| <= vmax_f disk is strictly feasible -> redundant constraint
                    continue
                c_cl = min(c_val, vmax_f + 1e3)
                px = -c_cl * dy
                py = c_cl * dx
            clean_lines.append((px, py, dx, dy))
            if idx_l < n_fix_in:
                n_fix_clean += 1

    if not clean_lines:
        nrm = math.hypot(vx_f, vy_f)
        if not math.isfinite(nrm):
            return 0.0, 0.0, True
        if nrm > vmax_f:
            s = vmax_f / nrm
            return vx_f * s, vy_f * s, True
        return vx_f, vy_f, True

    fail_line, rx, ry = _linear_program_2(clean_lines, vmax_f, vx_f, vy_f, False)
    if fail_line == len(clean_lines):
        if not (math.isfinite(rx) and math.isfinite(ry)):
            return 0.0, 0.0, False
        nrm = math.hypot(rx, ry)
        if not math.isfinite(nrm):
            return 0.0, 0.0, False
        if nrm > vmax_f + 1e-9:
            s = vmax_f / nrm
            rx *= s
            ry *= s
        return rx, ry, True

    n_fix = max(0, min(n_fix_clean, fail_line))
    if fail_line < n_fix_clean:
        # Even static constraints are mutually pinched -> relax all to minimax escape
        n_fix_eff = 0
        rx, ry = _linear_program_3(clean_lines, 0, 0, vmax_f, 0.0, 0.0)
    else:
        n_fix_eff = n_fix
        rx, ry = _linear_program_3(clean_lines, n_fix_eff, fail_line, vmax_f, rx, ry)

    # RT3-01b: LP3 uses direction_opt=True which can fling an infeasible corridor velocity to ||v|| = vmax.
    # Re-project v_nom (direction_opt=False) onto the exact LP3 minimum-violation relaxed half-plane set
    # so we always pick the minimum-intervention velocity closest to v_nom among minimum-violation points.
    if math.isfinite(rx) and math.isfinite(ry):
        d_min = 0.0
        for i in range(n_fix_eff, len(clean_lines)):
            ipx, ipy, idx, idy = clean_lines[i]
            viol = idx * (ipy - ry) - idy * (ipx - rx)
            if math.isfinite(viol) and viol > d_min:
                d_min = viol
        slack = d_min + 1e-6
        rel_lines = list(clean_lines[:n_fix_eff])
        for i in range(n_fix_eff, len(clean_lines)):
            ipx, ipy, idx, idy = clean_lines[i]
            # Outward normal is (idy, -idx); shifting p by slack*(idy, -idx) relaxes viol <= slack
            rel_lines.append((ipx + slack * idy, ipy - slack * idx, idx, idy))
        fail_rel, rx_rel, ry_rel = _linear_program_2(rel_lines, vmax_f, vx_f, vy_f, False)
        if fail_rel == len(rel_lines) and math.isfinite(rx_rel) and math.isfinite(ry_rel):
            rx, ry = rx_rel, ry_rel

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False
    nrm = math.hypot(rx, ry)
    if not math.isfinite(nrm):
        return 0.0, 0.0, False
    if nrm > vmax_f + 1e-9:
        s = vmax_f / nrm
        rx *= s
        ry *= s
    return rx, ry, False


class SafetyShield(object):
    """Exact closed-form 2D minimum-intervention braking-aware CBF-QP safety filter (Python 3.6 + NumPy).

    Operates in the heading frame (x forward, y left, FLU). Enforces stopping-distance Control
    Barrier Functions (Ames et al. ECC 2019; Singletary et al. IROS 2021 / IEEE RA-L 2022):
        h_k = r_k - hard_standoff
        u_k . v <= min(gamma * h_k, sqrt((a_b * tau)^2 + 2 * a_b * h_k) - a_b * tau)   (h_k > 0)
        u_k . v <= -gamma_rec * (-h_k) - rec_bias                                      (h_k <= 0)
    Removes only the unsafe inward normal component while preserving 100% of safe tangential
    velocity and solving multi-wall corners simultaneously (~0.05-0.08 ms laptop).

    SafetyShield v2.3 (default version="v2"; pass version="v1" or shield_v2=False for legacy v6 parity):
      - [A2] Isolated-gap sparse-lidar (1.4 s) & blackout (1.8 s) egocentric velocity-advected persistence.
      - [B]  2-scan persistent dynamic bystander C3BF (shifts standoff +0.22*v_dyn, RHS -1.15*v_dyn).
      - [C2] 2-frame + 2-bin speckle-rejected egocentric sub-lidar depth memory (3.0 s TTL, +-32 deg >=1.60 m clear for 3 frames).
      - [D]  Doorway-mouth opposing-wall pinch cap (extends to r < rs + 0.25 m, cap max(0.58, min_hw)).
      - Battery-sag braking scaling (1.25 -> 0.90 m/s^2 over 3.70 -> 3.35 V/cell).
    Legacy swept-capsule mode remains selectable via mode='legacy' for A/B benchmarking.
    """

    def __init__(self, hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80,
                 repulse_speed=0.21, corridor_half_deg=23.0,
                 gamma=1.15, brake_accel=1.25, obs_delay_s=0.22,
                 gamma_rec=0.85, rec_bias=0.0, active_margin_m=0.85,
                 sector_reduce_deg=10.0, mode="cbf_qp", version="v2", shield_v2=None):
        if mode not in ("cbf_qp", "legacy"):
            raise ValueError("SafetyShield mode must be 'cbf_qp' or 'legacy' (got %r)" % (mode,))
        if shield_v2 is False:
            version = "v1"
        elif shield_v2 is True and version == "v1":
            version = "v2"
        ver = str(version).strip().lower()
        if ver not in ("v1", "v2", "v2.3"):
            raise ValueError("SafetyShield version must be 'v1', 'v2', or 'v2.3' (got %r)" % (version,))
        self.version = "v1" if ver == "v1" else "v2"
        self.hard_standoff = max(0.0, _finite_or(hard_standoff, 0.92))
        self.soft_inflation = float(soft_inflation)
        self.brake_gain = float(brake_gain)
        self.repulse_speed = float(repulse_speed)
        self.corr_cos = math.cos(math.radians(corridor_half_deg))
        self.gamma = max(1e-3, _finite_or(gamma, 1.15))
        self.brake_accel = max(0.2, _finite_or(brake_accel, 1.25))
        self.obs_delay_s = max(0.0, _finite_or(obs_delay_s, 0.22))
        self.gamma_rec = max(0.0, _finite_or(gamma_rec, 0.85))
        self.rec_bias = _finite_or(rec_bias, 0.0)
        self.active_margin_m = max(0.0, _finite_or(active_margin_m, 0.85))
        self.sector_reduce_deg = max(0.0, _finite_or(sector_reduce_deg, 10.0))
        self.mode = mode

        self._az = np.concatenate([DEPTH_AZ, LIDAR_AZ]).astype(np.float32)
        self._dx = np.cos(self._az)
        self._dy = np.sin(self._az)
        az64 = np.concatenate([DEPTH_AZ, LIDAR_AZ]).astype(np.float64)
        self._dx64 = np.cos(az64)
        self._dy64 = np.sin(az64)
        self._lid_az64 = LIDAR_AZ.astype(np.float64)
        self._lid_cos64 = np.cos(self._lid_az64)
        self._lid_sin64 = np.sin(self._lid_az64)
        self._dep_az64 = DEPTH_AZ.astype(np.float64)
        self._dep_cos64 = np.cos(self._dep_az64)
        self._dep_sin64 = np.sin(self._dep_az64)
        self._dep_abs_deg = np.abs(np.degrees(self._dep_az64))
        self._dep_to_lid = np.floor(
            ((self._dep_az64 + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi / N_LIDAR)
        ).astype(np.int32) % N_LIDAR
        self._lid_step_rad = 2.0 * math.pi / float(N_LIDAR)
        self._dep_step_deg = 2.0 * DEPTH_HALF / float(N_DEPTH)
        self._v_dyn_zeros = np.zeros(N_DEPTH + N_LIDAR, dtype=np.float64)
        self.reset()

    def reset(self):
        """Reset all SafetyShield v2.3 temporal persistence, dynamic bystander, and depth buffers."""
        self._r_mem = np.full(N_LIDAR, 10.0, dtype=np.float32)
        self._r_mem_t = np.full(N_LIDAR, -1e9, dtype=np.float64)
        self._r_mem_active = np.full(N_LIDAR, 10.0, dtype=np.float32)
        self._prev_scan = None
        self._prev_scan_t = None
        self._prev_scan_yaw = None
        self._prev_v_inst = np.zeros(N_LIDAR, dtype=np.float32)
        self._v_obs_in = np.zeros(N_LIDAR, dtype=np.float32)
        self._depth_prev = None
        self._clear_frames = np.zeros(N_DEPTH, dtype=np.uint8)
        self._d_clean_mem = np.full(N_DEPTH, 10.0, dtype=np.float32)
        self._d_clean_mem_t = np.full(N_DEPTH, -1e9, dtype=np.float64)
        self._d_clean_mem_active = np.full(N_DEPTH, 10.0, dtype=np.float32)
        self._sparse_ema = 0.0
        self._sparse_flag = 0.0
        self._last_t = None
        self._last_yaw = None
        self._obs_seq_t = None
        self._v_cmd_prev = np.zeros(2, dtype=np.float64)
        self._v_lag_norm = 0.0
        self._last_eff_dr = None
        self._last_eff_lr = None

    def _scaled_brake_accel(self, battery_v_cell):
        if battery_v_cell is None:
            return self.brake_accel
        try:
            vb = float(battery_v_cell)
        except (TypeError, ValueError):
            return self.brake_accel
        if not math.isfinite(vb):
            return self.brake_accel
        frac = (vb - 3.35) / (3.70 - 3.35)
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        # 1.25 -> 0.90 m/s^2 over 3.70 -> 3.35 V/cell (scales proportionally for custom brake_accel)
        return max(0.2, self.brake_accel * ((0.90 + 0.35 * frac) / 1.25))

    def _v_in_max(self, r_m, standoff=None, brake_accel=None):
        """Maximum safe inward speed (m/s) toward an obstacle at range r_m."""
        rs = self.hard_standoff if standoff is None else standoff
        h = r_m - rs
        if h > 0.0:
            a_b = self.brake_accel if brake_accel is None else brake_accel
            a_tau = a_b * self.obs_delay_s
            v_brk = math.sqrt(a_tau * a_tau + 2.0 * a_b * h) - a_tau
            v_lin = self.gamma * h
            return v_brk if v_brk < v_lin else v_lin
        return -self.gamma_rec * (-h) - self.rec_bias

    def _advect_lidar(self, ranges, times_arr, vx, vy, dt, dyaw, t_now, max_age):
        out_r = np.full(N_LIDAR, 10.0, dtype=np.float32)
        out_t = np.full(N_LIDAR, -1e9, dtype=np.float64)
        valid = np.flatnonzero((ranges < 9.5) & ((t_now - times_arr) <= max_age))
        if valid.size == 0:
            return out_r, out_t
        px = ranges[valid].astype(np.float64) * self._lid_cos64[valid] - vx * dt
        py = ranges[valid].astype(np.float64) * self._lid_sin64[valid] - vy * dt
        if abs(dyaw) > 1e-6:
            cd = math.cos(dyaw)
            sd = math.sin(dyaw)
            px_r = cd * px + sd * py
            py_r = -sd * px + cd * py
            px, py = px_r, py_r
        r_new = np.maximum(0.05, np.hypot(px, py))
        az_new = np.arctan2(py, px)
        k_new = np.floor(((az_new + math.pi) % (2.0 * math.pi)) / self._lid_step_rad).astype(np.int32) % N_LIDAR
        for i in range(valid.size):
            kn = int(k_new[i])
            rn = float(r_new[i])
            if rn < 9.5 and rn < float(out_r[kn]):
                out_r[kn] = np.float32(rn)
                out_t[kn] = times_arr[int(valid[i])]
        return out_r, out_t

    def _advect_depth(self, ranges, times_arr, vx, vy, dt, dyaw, t_now, max_age):
        out_r = np.full(N_DEPTH, 10.0, dtype=np.float32)
        out_t = np.full(N_DEPTH, -1e9, dtype=np.float64)
        valid = np.flatnonzero((ranges < 9.5) & ((t_now - times_arr) <= max_age))
        if valid.size == 0:
            return out_r, out_t
        px = ranges[valid].astype(np.float64) * self._dep_cos64[valid] - vx * dt
        py = ranges[valid].astype(np.float64) * self._dep_sin64[valid] - vy * dt
        if abs(dyaw) > 1e-6:
            cd = math.cos(dyaw)
            sd = math.sin(dyaw)
            px_r = cd * px + sd * py
            py_r = -sd * px + cd * py
            px, py = px_r, py_r
        r_new = np.maximum(0.20, np.hypot(px, py))
        deg_new = np.degrees(np.arctan2(py, px))
        for i in range(valid.size):
            if px[i] <= 0.0 or abs(deg_new[i]) > DEPTH_HALF:
                continue
            kn = int(math.floor((DEPTH_HALF - float(deg_new[i])) / self._dep_step_deg))
            if 0 <= kn < N_DEPTH:
                rn = float(r_new[i])
                if rn < 9.5 and rn < float(out_r[kn]):
                    out_r[kn] = np.float32(rn)
                    out_t[kn] = times_arr[int(valid[i])]
        return out_r, out_t

    def observe(self, depth_bins=None, lidar_bins_m=None, v_meas=None, dt=None, t_s=None,
                yaw=None, xy_valid=True):
        """Update SafetyShield v2.3 egocentric temporal state and return (dr_eff_32, lr_eff_32)."""
        valid_depth = np.zeros(N_DEPTH, dtype=bool)
        dr = _shield_bins(depth_bins, N_DEPTH, valid_depth)
        lr = _shield_bins(lidar_bins_m, N_LIDAR)
        if self.version == "v1":
            self._last_eff_dr = dr
            self._last_eff_lr = lr
            return dr, lr
        if not xy_valid:
            self.reset()
            self._last_eff_dr = dr
            self._last_eff_lr = lr
            return dr, lr

        vx_m = vy_m = 0.0
        has_v = False
        if v_meas is not None:
            try:
                v0, v1 = float(v_meas[0]), float(v_meas[1])
            except (TypeError, ValueError, IndexError):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            if not (math.isfinite(v0) and math.isfinite(v1)):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            vx_m, vy_m = v0, v1
            has_v = True

        yaw_f = None
        if yaw is not None:
            try:
                yf = float(yaw)
            except (TypeError, ValueError):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            if not math.isfinite(yf):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            yaw_f = yf

        dt_in = None
        if dt is not None:
            try:
                df = float(dt)
            except (TypeError, ValueError):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            if not math.isfinite(df) or df < 0.0:
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            dt_in = min(df, 0.5)

        if t_s is not None:
            try:
                tf = float(t_s)
            except (TypeError, ValueError):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            if not math.isfinite(tf):
                self.reset()
                self._last_eff_dr = dr
                self._last_eff_lr = lr
                return dr, lr
            if self._last_t is not None and (tf < self._last_t - 0.5 or (tf - self._last_t) > 2.0):
                self.reset()
            elif self._last_t is not None and tf < self._last_t:
                self.reset()
            dt_step = (tf - self._last_t) if self._last_t is not None else (0.05 if dt_in is None else dt_in)
            dt_step = max(0.0, min(dt_step, 0.5))
            t_now = tf
            self._obs_seq_t = tf
        else:
            dt_step = 0.05 if dt_in is None else dt_in
            t_now = 0.0 if self._last_t is None else (self._last_t + dt_step)
            self._obs_seq_t = t_now

        dyaw = 0.0
        if yaw_f is not None and self._last_yaw is not None:
            dyaw = math.atan2(math.sin(yaw_f - self._last_yaw), math.cos(yaw_f - self._last_yaw))
        self._last_t = t_now
        self._last_yaw = yaw_f

        if has_v:
            lag = math.hypot(self._v_cmd_prev[0] - vx_m, self._v_cmd_prev[1] - vy_m)
            self._v_lag_norm = min(1.0, lag / 1.5)
        else:
            self._v_lag_norm = 0.0

        # [A2] Isolated-gap sparse-lidar & blackout egocentric velocity-advected persistence
        lr_eff = lr
        if lidar_bins_m is not None:
            all_inf = bool(np.all(lr >= 9.5))
            n_iso = 0
            if not all_inf:
                lr_l = lr.tolist()
                for k in range(N_LIDAR):
                    if lr_l[k] >= 9.5 and lr_l[(k - 1) & 31] < 6.5 and lr_l[(k + 1) & 31] < 6.5:
                        n_iso += 1
            self._sparse_ema = 0.60 * self._sparse_ema + 0.40 * float(n_iso)
            is_sparse = (self._sparse_ema >= 1.15)
            self._sparse_flag = 1.0 if (is_sparse or all_inf) else 0.0

            if dt_step > 0.0 or abs(dyaw) > 1e-6:
                self._r_mem, self._r_mem_t = self._advect_lidar(
                    self._r_mem, self._r_mem_t, vx_m, vy_m, dt_step, dyaw, t_now, 1.8
                )
            else:
                exp = (t_now - self._r_mem_t) > 1.8
                if np.any(exp):
                    self._r_mem[exp] = np.float32(10.0)
                    self._r_mem_t[exp] = -1e9

            # Refresh memory with live valid lidar rays (does NOT affect clean-room lr_eff)
            live_ok = lr < 9.5
            if np.any(live_ok):
                self._r_mem[live_ok] = lr[live_ok]
                self._r_mem_t[live_ok] = t_now

            if (all_inf or is_sparse) and (t_s is not None or dt is not None):
                ttl_use = 1.8 if all_inf else 1.4
                act_m = (self._r_mem < 9.5) & ((t_now - self._r_mem_t) <= ttl_use)
                self._r_mem_active = np.where(act_m, self._r_mem, np.float32(10.0)).astype(np.float32)
                if all_inf:
                    lr_eff = self._r_mem_active.copy()
                else:
                    lr_eff = np.where(lr >= 9.5, self._r_mem_active, lr).astype(np.float32)
            else:
                self._r_mem_active.fill(np.float32(10.0))
                lr_eff = lr

            # [B] 2-scan persistent dynamic bystander C3BF (evaluated at ~6-10 Hz scan cadence)
            if self._prev_scan is None:
                if not all_inf:
                    self._prev_scan = lr.copy()
                    self._prev_scan_t = t_now
                    self._prev_scan_yaw = yaw_f
                    self._prev_v_inst.fill(0.0)
                    self._v_obs_in.fill(0.0)
            elif not all_inf:
                dt_scan = t_now - self._prev_scan_t
                if dt_scan > 0.60:
                    self._prev_scan = lr.copy()
                    self._prev_scan_t = t_now
                    self._prev_scan_yaw = yaw_f
                    self._prev_v_inst.fill(0.0)
                    self._v_obs_in.fill(0.0)
                elif dt_scan >= 0.095:
                    dyaw_s = 0.0
                    if yaw_f is not None and self._prev_scan_yaw is not None:
                        dyaw_s = math.atan2(
                            math.sin(yaw_f - self._prev_scan_yaw),
                            math.cos(yaw_f - self._prev_scan_yaw),
                        )
                    r_pred, _ = self._advect_lidar(
                        self._prev_scan, np.full(N_LIDAR, self._prev_scan_t, dtype=np.float64),
                        vx_m, vy_m, dt_scan, dyaw_s, t_now, 1.0,
                    )
                    rp_l = r_pred.tolist()
                    lr_l = lr.tolist()
                    v_inst = np.zeros(N_LIDAR, dtype=np.float32)
                    v_dyn = np.zeros(N_LIDAR, dtype=np.float32)
                    prev_vi = self._prev_v_inst.tolist()
                    for k in range(N_LIDAR):
                        rk = lr_l[k]
                        if rk < 6.5:
                            rp_nb = min(rp_l[(k - 1) & 31], rp_l[k], rp_l[(k + 1) & 31])
                            dr_in = rp_nb - rk
                            if 0.08 < dr_in < 0.40:
                                vi = dr_in / dt_scan
                                v_inst[k] = np.float32(vi)
                                prev_nb = max(prev_vi[(k - 1) & 31], prev_vi[k], prev_vi[(k + 1) & 31])
                                if vi > 0.35 and prev_nb > 0.30:
                                    v_dyn[k] = np.float32(min(vi, 2.0))
                    self._prev_v_inst = v_inst
                    self._v_obs_in = v_dyn
                    self._prev_scan = lr.copy()
                    self._prev_scan_t = t_now
                    self._prev_scan_yaw = yaw_f
        else:
            self._sparse_flag = 0.0
            self._r_mem_active.fill(np.float32(10.0))
            self._v_obs_in.fill(0.0)

        # [C2] 2-frame + 2-bin speckle-rejected egocentric sub-lidar depth memory (TTL 3.0 s)
        dr_eff = dr
        if lidar_bins_m is not None or np.any(self._d_clean_mem < 9.5):
            if dt_step > 0.0 or abs(dyaw) > 1e-6:
                self._d_clean_mem, self._d_clean_mem_t = self._advect_depth(
                    self._d_clean_mem, self._d_clean_mem_t, vx_m, vy_m, dt_step, dyaw, t_now, 3.0
                )
            else:
                exp_d = (t_now - self._d_clean_mem_t) > 3.0
                if np.any(exp_d):
                    self._d_clean_mem[exp_d] = np.float32(10.0)
                    self._d_clean_mem_t[exp_d] = -1e9

            # Clear ONLY inside forward +-32 deg & live range >= 1.60 m beyond remembered hit
            clr_m = ((self._dep_abs_deg <= 32.0)
                     & (dr >= 1.60)
                     & (self._d_clean_mem < 9.5)
                     & (dr > (self._d_clean_mem + 0.35)))
            # Missing samples cannot certify free space. Require three fresh frames.
            clr_m &= valid_depth
            self._clear_frames[~clr_m] = 0
            if dt_step > 0:
                self._clear_frames[clr_m] += 1
            clr_m = self._clear_frames >= 3
            self._clear_frames[clr_m] = 0
            if np.any(clr_m):
                self._d_clean_mem[clr_m] = np.float32(10.0)
                self._d_clean_mem_t[clr_m] = -1e9

            dr_l = dr.tolist()
            lr_eff_l = lr_eff.tolist()
            d_prev_l = self._depth_prev.tolist() if self._depth_prev is not None else None
            dep_to_lid = self._dep_to_lid.tolist()
            for j in range(N_DEPTH):
                dj = dr_l[j]
                if not self._clear_frames[j] and lidar_bins_m is not None and 0.75 <= dj < 3.6 and dj < lr_eff_l[dep_to_lid[j]] - 0.55:
                    adj_ok = ((j > 0 and abs(dj - dr_l[j - 1]) < 0.35)
                              or (j < N_DEPTH - 1 and abs(dj - dr_l[j + 1]) < 0.35))
                    if adj_ok and d_prev_l is not None:
                        p_lo = d_prev_l[j - 1] if j > 0 else d_prev_l[j]
                        p_hi = d_prev_l[j + 1] if j < N_DEPTH - 1 else d_prev_l[j]
                        d_prev_min3 = min(p_lo, d_prev_l[j], p_hi)
                        if abs(dj - d_prev_min3) < 0.28:
                            if dj < float(self._d_clean_mem[j]) or (t_now - float(self._d_clean_mem_t[j])) > 0.2:
                                self._d_clean_mem[j] = np.float32(dj)
                                self._d_clean_mem_t[j] = t_now
            self._depth_prev = dr.copy()
            self._d_clean_mem_active = self._d_clean_mem.copy()
            dr_eff = np.minimum(dr, self._d_clean_mem_active).astype(np.float32)
        else:
            self._d_clean_mem_active.fill(np.float32(10.0))

        self._last_eff_dr = dr_eff
        self._last_eff_lr = lr_eff
        return dr_eff, lr_eff

    def get_v7_temporal_obs(self):
        """Return normalized temporal inputs for circ_gru_v7:
        (r_mem_32, v_obs_in_32, d_clean_mem_32, scalars_4), where
        scalars_4 = [sparse_flag, min_r_mem/8.0, max_v_obs/1.5, v_lag_norm]."""
        r_mem_n = np.clip(self._r_mem / np.float32(LIDAR_MAX), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        v_obs_n = np.clip(self._v_obs_in / np.float32(1.5), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        d_mem_n = np.clip(self._d_clean_mem_active / np.float32(DEPTH_MAX), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        min_r_mem = float(np.clip(float(np.min(self._r_mem)), 0.0, 8.0))
        max_v_obs = float(np.clip(float(np.max(self._v_obs_in)), 0.0, 1.5))
        scalars_4 = np.array([self._sparse_flag, min_r_mem / 8.0, max_v_obs / 1.5, self._v_lag_norm], dtype=np.float32)
        return r_mem_n, v_obs_n, d_mem_n, scalars_4

    def _build_lines_from_rays(self, ranges, vmax, v_dyn_rays=None, brake_accel=None):
        """Convert active obstacle rays into angularly deduplicated half-plane constraints."""
        a_b = self.brake_accel if brake_accel is None else brake_accel
        stop_d = (vmax * vmax) / (2.0 * a_b) + vmax * self.obs_delay_s
        r_cut_base = self.hard_standoff + max(stop_d + 0.25, self.active_margin_m)
        if v_dyn_rays is not None and self.version != "v1":
            r_cut_arr = r_cut_base + np.where(v_dyn_rays > 0.0, 1.02 * v_dyn_rays, 0.0)
            idx = np.flatnonzero((ranges >= 0.0) & (ranges < r_cut_arr))
        else:
            idx = np.flatnonzero((ranges >= 0.0) & (ranges < r_cut_base))
        if idx.size == 0:
            return []

        order = idx[np.argsort(ranges[idx])]
        kept = []
        use_dyn = (v_dyn_rays is not None and self.version != "v1")
        if self.sector_reduce_deg > 0.0 and idx.size > 16:
            cos_dedup = math.cos(math.radians(self.sector_reduce_deg))
            for k in order:
                ux = float(self._dx64[k])
                uy = float(self._dy64[k])
                rk = float(ranges[k])
                vd_k = float(v_dyn_rays[k]) if use_dyn else 0.0
                dup = False
                for kux, kuy, kr, kvd in kept:
                    if ux * kux + uy * kuy >= cos_dedup and rk >= kr - 0.02 and vd_k <= kvd:
                        dup = True
                        break
                if dup:
                    continue
                kept.append((ux, uy, rk, vd_k))
        else:
            for k in order:
                vd_k = float(v_dyn_rays[k]) if use_dyn else 0.0
                kept.append((float(self._dx64[k]), float(self._dy64[k]), float(ranges[k]), vd_k))

        rs_base = self.hard_standoff
        lines = []
        if self.version == "v1":
            # Exact legacy v6 parity (matched to rl/rd_v6_cbf_env.py:cbf_qp_torch)
            has_enc = any(rk < rs_base for _, _, rk, _ in kept)
            if has_enc and len(kept) >= 2:
                for i, (ux, uy, rk, _) in enumerate(kept):
                    rs_i = rs_base
                    if rk < rs_base:
                        for j, (ux2, uy2, r2, _) in enumerate(kept):
                            if j != i and (ux * ux2 + uy * uy2) < -0.5:
                                half_w = 0.5 * (rk + r2)
                                if half_w < rs_i:
                                    rs_i = half_w
                    v_in = self._v_in_max(rk, standoff=rs_i, brake_accel=a_b)
                    ln = make_halfplane(-ux, -uy, -v_in)
                    if ln is not None:
                        lines.append(ln)
                return lines
            for ux, uy, rk, _ in kept:
                v_in = self._v_in_max(rk, standoff=rs_base, brake_accel=a_b)
                ln = make_halfplane(-ux, -uy, -v_in)
                if ln is not None:
                    lines.append(ln)
            return lines

        # SafetyShield v2.3: [D] doorway-mouth opposing-wall pinch cap + [B] dynamic bystander C3BF
        has_enc = any(rk < rs_base + 0.25 for _, _, rk, _ in kept)
        for i, (ux, uy, rk, vd_i) in enumerate(kept):
            rs_i = rs_base
            if has_enc and len(kept) >= 2 and rk < rs_base + 0.25 and vd_i < 0.20:
                min_hw = rs_base + 0.25
                found_opp = False
                for j, (ux2, uy2, r2, vd_j) in enumerate(kept):
                    if vd_j < 0.20 and j != i and (ux * ux2 + uy * uy2) < -0.50:
                        half_w = 0.5 * (rk + r2)
                        if half_w < min_hw:
                            min_hw = half_w
                            found_opp = True
                if found_opp:
                    rs_i = max(0.58, min(rs_base, min_hw))
            if vd_i > 0.0:
                rs_i = rs_i + 0.22 * vd_i
            v_in = self._v_in_max(rk, standoff=rs_i, brake_accel=a_b)
            if vd_i > 0.0:
                v_in = max(v_in - 1.15 * vd_i, -0.95 * vmax)
            ln = make_halfplane(-ux, -uy, -v_in)
            if ln is not None:
                lines.append(ln)
        return lines

    def _filter_vel_legacy(self, vh, ranges, vmax_f):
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
        if not math.isfinite(n):
            vh = np.zeros(2, dtype=np.float32)
        elif n > vmax_f:
            if vmax_f <= 0.0:
                vh[:] = 0.0
            else:
                vh *= np.float32(vmax_f / n)
        return vh, near_r, room, active

    def filter_vel(self, vel_h, depth_bins=None, lidar_bins_m=None, vmax=1.0, extra_lines=(),
                   v_meas=None, dt=None, t_s=None, yaw=None, battery_v_cell=None, xy_valid=True):
        """Filter heading-frame velocity (2,) m/s against depth (32,) and lidar (32,) ranges (m).
        Returns (safe_vel_h (2,) float32, min_range_m, room_m, active_bool)."""
        vmax_f = max(0.0, _finite_or(vmax, 0.0))
        vh_raw = np.asarray(vel_h, dtype=np.float64).ravel()
        if vh_raw.size >= 2 and math.isfinite(vh_raw[0]) and math.isfinite(vh_raw[1]):
            vx_nom, vy_nom = float(vh_raw[0]), float(vh_raw[1])
        else:
            vx_nom, vy_nom = 0.0, 0.0
            if self.version != "v1":
                self.reset()

        if self.version == "v1":
            dr = _shield_bins(depth_bins, N_DEPTH)
            lr = _shield_bins(lidar_bins_m, N_LIDAR)
            v_dyn_rays = None
            a_b = self.brake_accel
        else:
            already_obs = (
                t_s is not None
                and _finite_or(t_s, float("nan")) == self._obs_seq_t
                and self._last_eff_dr is not None
                and self._last_eff_lr is not None
                and xy_valid
            )
            if already_obs:
                dr, lr = self._last_eff_dr, self._last_eff_lr
            else:
                dr, lr = self.observe(
                    depth_bins=depth_bins, lidar_bins_m=lidar_bins_m,
                    v_meas=v_meas, dt=dt, t_s=t_s, yaw=yaw, xy_valid=xy_valid,
                )
            if np.any(self._v_obs_in > 0.0):
                v_dyn_rays = self._v_dyn_zeros.copy()
                v_dyn_rays[N_DEPTH:] = self._v_obs_in.astype(np.float64)
            else:
                v_dyn_rays = None
            a_b = self._scaled_brake_accel(battery_v_cell)

        ranges32 = np.concatenate([dr, lr])
        if self.mode == "legacy":
            out_v, near_r, room, active = self._filter_vel_legacy(
                np.array([vx_nom, vy_nom], dtype=np.float32), ranges32, vmax_f
            )
            self._v_cmd_prev[0] = float(out_v[0])
            self._v_cmd_prev[1] = float(out_v[1])
            return out_v, near_r, room, active

        ranges = ranges32.astype(np.float64)
        near_r = float(np.min(ranges)) if ranges.size > 0 else 10.0
        static_lines = self._build_lines_from_rays(ranges, vmax_f, v_dyn_rays=v_dyn_rays, brake_accel=a_b)
        if extra_lines:
            all_lines = list(static_lines)
            for ln in extra_lines:
                if ln is not None:
                    all_lines.append(ln)
        else:
            all_lines = static_lines

        vx, vy, _ = solve_2d_halfplane_qp(
            vx_nom, vy_nom, all_lines, vmax_f, num_fixed_lines=len(static_lines)
        )
        self._v_cmd_prev[0] = vx
        self._v_cmd_prev[1] = vy
        # Compare against vmax-clamped nominal so pure speed clamping in open space does not flag shield active
        n_nom = math.hypot(vx_nom, vy_nom)
        if n_nom > vmax_f and n_nom > _QP_EPS:
            sc = vmax_f / n_nom
            vx_cl, vy_cl = vx_nom * sc, vy_nom * sc
        else:
            vx_cl, vy_cl = vx_nom, vy_nom
        active = bool(len(all_lines) > 0 and math.hypot(vx - vx_cl, vy - vy_cl) > 1e-3)
        room = max(0.0, near_r - self.hard_standoff)
        return np.array([vx, vy], dtype=np.float32), near_r, room, active


_TWO_PI = 2.0 * math.pi


class DepthObstacleMemory(object):
    """Bounded local world-NED depth-obstacle memory for sub-lidar obstacles (Python 3.6 + NumPy).

    Fixes RL-MEM-01: sub-lidar obstacles (e.g. 0.65 m tables at 1.05 m flight height) disappear
    from live sensors BOTH when they rotate outside the forward +-35..40 deg D430 horizontal FOV
    (overhead 2D lidar reports 800 cm clear) AND at close range (< ~1.3-1.6 m) when they drop
    below the bottom of the D430 56 deg vertical FOV.

    - Bounded O(1) preallocated arrays (default <= 128 cells @ 0.20 m resolution, <= 0.05 ms/tick).
    - Stamps forward depth hits (< max_range_m = 3.5 m) into world-NED cells with TTL (default 10 s).
    - Never erased by side/rear 2D overhead lidar (|rel| > 32 deg), and never erased inside the
      D430 vertical-FOV low-table blind zone (dist < max(2.2 m, floor-vis range at current AGL)).
    - Rebase-safe against backward wall/NTP clock jumps.
    """

    def __init__(self, ttl_s=10.0, max_cells=128, res_m=0.20, max_range_m=3.5,
                 clear_min_m=2.2, clear_margin_m=0.40, close_pad_m=0.0):
        self.ttl_s = max(0.5, float(ttl_s))
        self.close_ttl_s = max(45.0, self.ttl_s * 4.5)
        self.close_pin_m = 2.20
        self.max_cells = max(8, int(max_cells))
        self.res_m = max(0.05, float(res_m))
        self.inv_res = 1.0 / self.res_m
        self.max_range_m = max(0.5, float(max_range_m))
        self.max_range_cm = self.max_range_m * 100.0
        self.clear_min_m = max(0.5, float(clear_min_m))
        self.clear_margin_m = max(0.1, float(clear_margin_m))
        self.close_pad_m = max(0.0, float(close_pad_m))
        self.clear_half_rad = math.radians(32.0)

        self._n = np.empty(self.max_cells, dtype=np.float64)
        self._e = np.empty(self.max_cells, dtype=np.float64)
        self._t = np.empty(self.max_cells, dtype=np.float64)
        self._keys = [None] * self.max_cells
        self._idx = {}
        self.count = 0
        self._last_t = None
        self._prev_fwd_b = None

        # Forward +-35 deg body-FRD 5-deg bin indices (matches real D430 usable depth FOV)
        cone_deg = np.arange(-35, 40, 5, dtype=np.int32)
        self._fwd_k = (cone_deg // 5) % 72
        fwd_ang = np.radians(cone_deg.astype(np.float64))
        self._fwd_cos = np.cos(fwd_ang)
        self._fwd_sin = np.sin(fwd_ang)
        self._fwd_cs = list(zip(self._fwd_cos.tolist(), self._fwd_sin.tolist()))
        self._depth_cos = np.cos((-DEPTH_AZ).astype(np.float64))
        self._depth_sin = np.sin((-DEPTH_AZ).astype(np.float64))
        self._k_idx_72 = np.round(((-np.degrees(DEPTH_AZ)) % 360.0) / 5.0).astype(np.int32) % 72
        self._mem_bins_buf = np.empty(72, dtype=np.float64)
        self._rad_to_bin = 72.0 / _TWO_PI
        self._clear_cos = math.cos(self.clear_half_rad)

    def _step_time(self, t_s):
        if t_s is not None:
            try:
                tf = float(t_s)
            except (TypeError, ValueError):
                tf = float("nan")
            if math.isfinite(tf):
                if self._last_t is not None and (tf < self._last_t - 0.5 or (tf - self._last_t) > 0.35):
                    # Backward clock jump or stale gap (> 0.35 s): reset 2-frame speckle history
                    if tf < self._last_t - 0.5 and self.count > 0:
                        self._t[:self.count] += (tf - self._last_t)
                    self._prev_fwd_b = None
                self._last_t = tf
                return tf
        tf = 0.05 if self._last_t is None else (self._last_t + 0.05)
        self._last_t = tf
        return tf

    def _remove_slot(self, s):
        last = self.count - 1
        old_key = self._keys[s]
        if old_key is not None:
            self._idx.pop(old_key, None)
        if s != last:
            moved_key = self._keys[last]
            self._n[s] = self._n[last]
            self._e[s] = self._e[last]
            self._t[s] = self._t[last]
            self._keys[s] = moved_key
            self._idx[moved_key] = s
        self._keys[last] = None
        self.count = last

    def _expire(self, t_now, pn=None, pe=None):
        c = self.count
        if c == 0:
            return
        cutoff = t_now - self.ttl_s
        if self._t[:c].min() < cutoff:
            exp_m = self._t[:c] < cutoff
            if (pn is not None and pe is not None
                    and math.isfinite(pn) and math.isfinite(pe)):
                # Never expire a remembered sub-lidar obstacle while the drone is still inside
                # its close blind zone (< close_pin_m = 1.65 m), where D430 cannot refresh it!
                # Once the drone moves >= close_pin_m away (or after close_ttl_s), normal TTL applies.
                d2 = (self._n[:c] - pn) ** 2 + (self._e[:c] - pe) ** 2
                close_r2 = self.close_pin_m * self.close_pin_m
                hard_cut = t_now - self.close_ttl_s
                exp_m = exp_m & ((d2 >= close_r2) | (self._t[:c] < hard_cut))
            if exp_m.any():
                exp = np.flatnonzero(exp_m)
                for i in range(exp.size - 1, -1, -1):
                    self._remove_slot(int(exp[i]))

    def _clear_min_dist(self, h_f):
        # At AGL h_f, D430 (cam_dz=0.22 m, 23 deg worst-case nose-up half-vfov) only sees down to
        # z <= 0.55 m beyond d >= (h_f + 0.22 - 0.55) / tan(23 deg) + 0.14 (~1.85 m at h=1.05 m).
        h_eff = max(0.5, _finite_or(h_f, 1.05))
        return max(self.clear_min_m, (h_eff + 0.22 - 0.55) / 0.4245 + 0.14)

    def _stamp_hits(self, t_now, pn, pe, wn_arr, we_arr):
        if not (math.isfinite(t_now) and math.isfinite(pn) and math.isfinite(pe)):
            return
        inv_r = self.inv_res
        idx_map = self._idx
        n_buf = self._n
        e_buf = self._e
        t_buf = self._t
        keys = self._keys
        max_c = self.max_cells
        for wn, we in zip(wn_arr.tolist(), we_arr.tolist()):
            if not (math.isfinite(wn) and math.isfinite(we)):
                continue
            kn_f = wn * inv_r
            ke_f = we * inv_r
            if abs(kn_f) > 1e12 or abs(ke_f) > 1e12:
                continue
            key = (int(round(kn_f)), int(round(ke_f)))
            s = idx_map.get(key)
            if s is not None:
                n_buf[s] = wn
                e_buf[s] = we
                t_buf[s] = t_now
            else:
                if self.count >= max_c:
                    c = self.count
                    d2 = (n_buf[:c] - pn) ** 2 + (e_buf[:c] - pe) ** 2
                    self._remove_slot(int(np.argmax(d2)))
                s = self.count
                n_buf[s] = wn
                e_buf[s] = we
                t_buf[s] = t_now
                keys[s] = key
                idx_map[key] = s
                self.count = s + 1

    def _project_from_body(self, fwd, right, dist):
        """Fill and return _mem_bins_buf (72 float64 cm, 65535=none) from body-FRD (fwd, right, dist)."""
        out = self._mem_bins_buf
        out.fill(65535.0)
        if dist.size == 0:
            return out
        d_min_val = float(dist.min())
        d_max_val = float(dist.max())
        if d_min_val > 0.15 and d_max_val < 6.0:
            dk, fk, rk = dist, fwd, right
        else:
            keep = (dist > 0.15) & (dist < 6.0)
            if not keep.any():
                return out
            dk = dist[keep]
            fk = fwd[keep]
            rk = right[keep]
            d_min_val = float(dk.min())
        k = (np.arctan2(rk, fk) * self._rad_to_bin + 72.5).astype(np.int32) % 72
        cm = (dk - self.close_pad_m) * 100.0 if self.close_pad_m > 0.0 else (dk * 100.0)
        np.minimum.at(out, k, cm)
        # Only pad +/-1 adjacent 5-deg bin inside hard standoff (< 0.95 m) where a 0.20 m cell spans > 10 deg
        if d_min_val < 0.95:
            near = dk < 0.95
            kn = k[near]
            cmn = cm[near]
            np.minimum.at(out, (kn - 1) % 72, cmn)
            np.minimum.at(out, (kn + 1) % 72, cmn)
        return out

    def project_bins72_cm(self, pn, pe, yaw_ned):
        """Project active remembered world-NED obstacles into 72x5 deg body-FRD cm bins (65535 = none)."""
        c = self.count
        if c == 0:
            self._mem_bins_buf.fill(65535.0)
            return self._mem_bins_buf
        try:
            pn_f, pe_f, yaw_f = float(pn), float(pe), float(yaw_ned)
        except (TypeError, ValueError):
            self._mem_bins_buf.fill(65535.0)
            return self._mem_bins_buf
        if not (math.isfinite(pn_f) and math.isfinite(pe_f) and math.isfinite(yaw_f)):
            self._mem_bins_buf.fill(65535.0)
            return self._mem_bins_buf
        dn = self._n[:c] - pn_f
        de = self._e[:c] - pe_f
        cy = math.cos(yaw_f)
        sy = math.sin(yaw_f)
        return self._project_from_body(dn * cy + de * sy, -dn * sy + de * cy, np.hypot(dn, de))

    def update_bins72(self, t_s, pn, pe, yaw_ned, h_f, bins72):
        """Update memory from 72x5 deg FRD cm bins and return fused 72-bin cm array."""
        t_now = self._step_time(t_s)
        b = np.asarray(bins72, dtype=np.float64).ravel()
        try:
            pn_f, pe_f, yaw_f = float(pn), float(pe), float(yaw_ned)
        except (TypeError, ValueError):
            pn_f = pe_f = yaw_f = float("nan")
        if not (math.isfinite(pn_f) and math.isfinite(pe_f) and math.isfinite(yaw_f)):
            self._expire(t_now)
            return np.where(np.isfinite(b) & (b > 10.0) & (b < 65000.0), b, 65535.0)
        self._expire(t_now, pn_f, pe_f)
        if b.size != 72:
            return np.where(np.isfinite(b) & (b > 10.0) & (b < 65000.0), b, 65535.0)

        cy = math.cos(yaw_f)
        sy = math.sin(yaw_f)

        # Stamp forward +-35 deg hits (< max_range_cm), rejecting ObstacleFilter release-ramp tails
        # (bins increasing > +11 cm/tick) AND single-tick 1-2 bin depth speckles so transient spikes
        # cannot enter 45 s close-pinned cells: require either 2-frame temporal confirmation (matching
        # previous frame within 28 cm in +-1 bin) OR >= 3 contiguous matching bins within 35 cm.
        fwd_vals = b[self._fwd_k].tolist()
        n_fwd = len(fwd_vals)
        prev_fwd = self._prev_fwd_b
        self._prev_fwd_b = fwd_vals
        max_cm = self.max_range_cm
        inv_r = self.inv_res
        idx_map = self._idx
        n_buf = self._n
        e_buf = self._e
        t_buf = self._t
        keys = self._keys
        max_c = self.max_cells
        for idx_i, (bv, (fc, fs)) in enumerate(zip(fwd_vals, self._fwd_cs)):
            if 20.0 < bv < max_cm:
                if prev_fwd is not None and math.isfinite(prev_fwd[idx_i]) and (bv - prev_fwd[idx_i]) > 11.0:
                    continue
                confirmed = False
                if prev_fwd is not None:
                    p_lo = prev_fwd[idx_i - 1] if idx_i > 0 else float("nan")
                    p_md = prev_fwd[idx_i]
                    p_hi = prev_fwd[idx_i + 1] if idx_i < n_fwd - 1 else float("nan")
                    for pv in (p_lo, p_md, p_hi):
                        if math.isfinite(pv) and 20.0 < pv < max_cm and abs(bv - pv) <= 28.0:
                            confirmed = True
                            break
                if not confirmed and 0 < idx_i < n_fwd - 1:
                    lv = fwd_vals[idx_i - 1]
                    rv = fwd_vals[idx_i + 1]
                    if (math.isfinite(lv) and math.isfinite(rv)
                            and 20.0 < lv < max_cm and 20.0 < rv < max_cm
                            and abs(bv - lv) <= 35.0 and abs(bv - rv) <= 35.0):
                        confirmed = True
                if not confirmed:
                    continue
                hr = bv * 0.01
                wn = pn_f + hr * (cy * fc - sy * fs)
                we = pe_f + hr * (sy * fc + cy * fs)
                if not (math.isfinite(wn) and math.isfinite(we)):
                    continue
                kn_f = wn * inv_r
                ke_f = we * inv_r
                if abs(kn_f) > 1e12 or abs(ke_f) > 1e12:
                    continue
                key = (int(round(kn_f)), int(round(ke_f)))
                s = idx_map.get(key)
                if s is not None:
                    n_buf[s] = wn
                    e_buf[s] = we
                    t_buf[s] = t_now
                else:
                    if self.count >= max_c:
                        c0 = self.count
                        d2 = (n_buf[:c0] - pn_f) ** 2 + (e_buf[:c0] - pe_f) ** 2
                        self._remove_slot(int(np.argmax(d2)))
                    s = self.count
                    n_buf[s] = wn
                    e_buf[s] = we
                    t_buf[s] = t_now
                    keys[s] = key
                    idx_map[key] = s
                    self.count = s + 1

        c = self.count
        if c == 0:
            return np.where(np.isfinite(b) & (b > 10.0) & (b < 65000.0), b, 65535.0)

        # Single vectorized body-FRD pass over active cells (<= 128) for BOTH clearing and projection
        dn = n_buf[:c] - pn_f
        de = e_buf[:c] - pe_f
        dist = np.hypot(dn, de)
        fwd = dn * cy + de * sy
        right = -dn * sy + de * cy

        # Safe forward depth-ray clearing: ONLY outside vertical-FOV blind zone (dist >= d_min)
        # AND inside forward +-32 deg depth cone (fwd >= cos(32 deg) * dist)
        d_min = self._clear_min_dist(h_f)
        if float(dist.max()) >= d_min:
            cand_m = (dist >= d_min) & (dist <= 4.5) & (fwd >= (dist * self._clear_cos))
            if cand_m.any():
                cand = np.flatnonzero(cand_m)
                k_c = (np.arctan2(right[cand], fwd[cand]) * self._rad_to_bin + 72.5).astype(np.int32) % 72
                b_live = b[k_c]
                clear_ok = np.isfinite(b_live) & (b_live > 20.0) & (b_live < 65000.0) & (b_live * 0.01 > (dist[cand] + self.clear_margin_m))
                if clear_ok.any():
                    to_del = cand[clear_ok]
                    for i in range(to_del.size - 1, -1, -1):
                        self._remove_slot(int(to_del[i]))
                    c = self.count
                    if c == 0:
                        return np.where(np.isfinite(b) & (b > 10.0) & (b < 65000.0), b, 65535.0)
                    dn = n_buf[:c] - pn_f
                    de = e_buf[:c] - pe_f
                    dist = np.hypot(dn, de)
                    fwd = dn * cy + de * sy
                    right = -dn * sy + de * cy

        mem_cm = self._project_from_body(fwd, right, dist)
        live_ok = np.isfinite(b) & (b > 10.0) & (b < 65000.0)
        return np.minimum(np.where(live_ok, b, 65535.0), mem_cm)

    def update_depth32(self, t_s, pn, pe, yaw_ned, h_f, depth_bins):
        """Update memory from explicit N_DEPTH (32) FLU metre bins; returns (mem_bins72_cm, mem_depth32_m)."""
        t_now = self._step_time(t_s)
        try:
            pn_f, pe_f, yaw_f = float(pn), float(pe), float(yaw_ned)
        except (TypeError, ValueError):
            pn_f = pe_f = yaw_f = float("nan")
        if not (math.isfinite(pn_f) and math.isfinite(pe_f) and math.isfinite(yaw_f)):
            self._expire(t_now)
            self._mem_bins_buf.fill(65535.0)
            return self._mem_bins_buf, np.full(N_DEPTH, np.inf, dtype=np.float32)
        self._expire(t_now, pn_f, pe_f)
        d = np.asarray(depth_bins, dtype=np.float64).ravel()
        cy = math.cos(yaw_f)
        sy = math.sin(yaw_f)
        if d.size == N_DEPTH:
            hits = np.isfinite(d) & (d > 0.20) & (d < self.max_range_m)
            if hits.any():
                hr = d[hits]
                dc = self._depth_cos[hits]
                ds = self._depth_sin[hits]
                self._stamp_hits(t_now, pn_f, pe_f, pn_f + hr * (cy * dc - sy * ds), pe_f + hr * (sy * dc + cy * ds))
            c = self.count
            if c > 0:
                dn = self._n[:c] - pn_f
                de = self._e[:c] - pe_f
                dist = np.hypot(dn, de)
                fwd = dn * cy + de * sy
                right = -dn * sy + de * cy
                d_min = self._clear_min_dist(h_f)
                if dist.max() >= d_min:
                    cand_m = (dist >= d_min) & (dist <= 4.5) & (fwd >= (dist * self._clear_cos))
                    if cand_m.any():
                        cand = np.flatnonzero(cand_m)
                        az_deg = -np.degrees(np.arctan2(right[cand], fwd[cand]))
                        inc = 2.0 * DEPTH_HALF / float(N_DEPTH)
                        bi = np.clip(np.floor((DEPTH_HALF - az_deg) / inc).astype(np.int32), 0, N_DEPTH - 1)
                        r_live = d[bi]
                        r_eff = np.where(np.isposinf(r_live), float(DEPTH_MAX), r_live)
                        clear_ok = np.isfinite(r_eff) & (r_eff > (dist[cand] + self.clear_margin_m))
                        if clear_ok.any():
                            to_del = cand[clear_ok]
                            for i in range(to_del.size - 1, -1, -1):
                                self._remove_slot(int(to_del[i]))
        mem_cm = self.project_bins72_cm(pn_f, pe_f, yaw_f)
        mem_m72 = np.where(mem_cm < 65000.0, mem_cm * 0.01, np.inf)
        mem_d32 = np.where(mem_m72[self._k_idx_72] < DEPTH_MAX, mem_m72[self._k_idx_72], np.inf).astype(np.float32)
        return mem_cm, mem_d32


class GeneralNavController(object):
    """Executive-compatible wrapper (`step_exec(obs)`) around Policy + SafetyShield (Python 3.6).

    Matches the shared offboard_exec.py contract (#7/#8):
      - Input obs dict in NED metres (pos_ned, vel_ned, yaw CW from N, h, bins (72 cm), ...)
      - Maintains a bounded local world-NED depth-obstacle memory (RL-MEM-01: <= 128 cells, 10 s TTL)
        so sub-lidar obstacles (0.65 m tables) persist across horizontal/vertical D430 FOV blind zones.
      - Converts NED -> internal NWU/FLU heading frame, runs pure-NumPy Policy (< 0.2 ms),
        optionally applies SafetyShield, and converts velocity command back to NED.
      - Never opens sockets or publishes anything; caller owns transport & PX4 Offboard gating.
    """

    def __init__(self, policy_path, goals_ned, vmax=1.0, target_h=1.05, use_shield=True,
                 shield_kw=None, yaw_rate_max=0.244, use_depth_mem=True, depth_mem_kw=None,
                 yaw_align=False):
        self.policy = Policy(policy_path)
        self.vmax = float(vmax)
        if not math.isfinite(self.vmax) or self.vmax < 0.0:
            raise ValueError("vmax must be finite and >= 0 (got %s)" % vmax)
        self.target_h = float(target_h)
        self.yaw_rate_max = min(abs(float(yaw_rate_max)), 0.35)
        self.yaw_align = bool(yaw_align)
        self.shield = SafetyShield(**(shield_kw or {})) if use_shield else None
        self.depth_mem = DepthObstacleMemory(**(depth_mem_kw or {})) if use_depth_mem else None
        # Precomputed CW index mapping for 72x5 deg obstacle_px4 bins -> DEPTH_AZ
        self._k_idx_72 = np.round(((-np.degrees(DEPTH_AZ)) % 360.0) / 5.0).astype(np.int32) % 72
        # Convert NED goals [(n, e, kind[, nx_n, ny_e, hw]), ...] -> NWU (x=N, y=-E)
        nwu_goals = []
        for k, g in enumerate(goals_ned):
            last = (k == len(goals_ned) - 1)
            n_g, e_g = float(g[0]), float(g[1])
            kind = int(g[2]) if len(g) > 2 else (FINAL if last else POINT)
            nx = float(g[3]) if len(g) > 3 else 0.0
            ny = -float(g[4]) if len(g) > 4 else 0.0
            if kind == PLANE:
                nrm = math.hypot(nx, ny)
                if nrm > 1e-9:
                    nx, ny = nx / nrm, ny / nrm
            hw = float(g[5]) if len(g) > 5 else 0.0
            nwu_goals.append((n_g, -e_g, kind, nx, ny, hw))
        self.goals = Goals(nwu_goals)
        self._init_goals_nwu = list(nwu_goals)
        self.last_act = np.zeros(2, dtype=np.float32)
        self._last_t = None
        self.cancelled = False

    def reset(self, goals_ned=None):
        """Reset recurrent policy state, SafetyShield temporal buffers, action history, depth memory, and goals."""
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        if self.shield is not None and hasattr(self.shield, "reset"):
            self.shield.reset()
        self.last_act.fill(0.0)
        self._last_t = None
        self.cancelled = False
        if self.depth_mem is not None:
            self.depth_mem.count = 0
            self.depth_mem._idx.clear()
            self.depth_mem._last_t = None
            self.depth_mem._prev_fwd_b = None
        if goals_ned is not None:
            nwu_goals = []
            for k, g in enumerate(goals_ned):
                last = (k == len(goals_ned) - 1)
                n_g, e_g = float(g[0]), float(g[1])
                kind = int(g[2]) if len(g) > 2 else (FINAL if last else POINT)
                nx = float(g[3]) if len(g) > 3 else 0.0
                ny = -float(g[4]) if len(g) > 4 else 0.0
                if kind == PLANE:
                    nrm = math.hypot(nx, ny)
                    if nrm > 1e-9:
                        nx, ny = nx / nrm, ny / nrm
                hw = float(g[5]) if len(g) > 5 else 0.0
                nwu_goals.append((n_g, -e_g, kind, nx, ny, hw))
            self._init_goals_nwu = list(nwu_goals)
            self.goals = Goals(nwu_goals)
        else:
            self.goals = Goals(self._init_goals_nwu)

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
        if (pos is None or vel is None or yaw_ned is None or h is None or not obs.get("fresh", True)
                or len(pos) < 2 or len(vel) < 2):
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="hold", reason="stale_or_invalid_inputs", fallback=False,
                        request_land=False, request_hold=True, done=False, events=[], meta={})
        try:
            pn, pe = float(pos[0]), float(pos[1])
            vn_in, ve_in = float(vel[0]), float(vel[1])
            yaw_f = float(yaw_ned)
            h_f = float(h)
        except (TypeError, ValueError):
            pn = float("nan")
            pe = vn_in = ve_in = yaw_f = h_f = pn
        if not (math.isfinite(pn) and math.isfinite(pe) and math.isfinite(vn_in)
                and math.isfinite(ve_in) and math.isfinite(yaw_f) and math.isfinite(h_f)):
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="hold", reason="stale_or_invalid_inputs", fallback=False,
                        request_land=False, request_hold=True, done=False, events=[], meta={})

        # NED -> NWU (x=N, y=-E, yaw_nwu=-yaw_ned).
        # build_obs uses roll positive right-side-down and pitch positive nose-up (same sign as PX4 FRD Euler!).
        p_nwu = np.array([pn, -pe], dtype=np.float64)
        v_nwu = np.array([vn_in, -ve_in], dtype=np.float64)
        yaw_nwu = -yaw_f
        roll = _finite_or(obs.get("roll", 0.0), 0.0)
        pitch = _finite_or(obs.get("pitch", 0.0), 0.0)

        self.goals.update(p_nwu, v_nwu)
        g1, g2 = self.goals.current()
        if self.goals.done or g1 is None:
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="done", reason="goals_complete", fallback=False,
                        request_land=False, request_hold=True, done=True, events=[], meta={})

        t_obs = obs.get("t")
        t_f_opt = None
        if t_obs is not None:
            try:
                t_f = float(t_obs)
            except (TypeError, ValueError):
                t_f = float("nan")
            if math.isfinite(t_f):
                if self._last_t is not None and (t_f < self._last_t - 0.5 or (t_f - self._last_t) > 2.0):
                    if hasattr(self.policy, "reset"):
                        self.policy.reset()
                    if self.shield is not None and hasattr(self.shield, "reset"):
                        self.shield.reset()
                    self.last_act.fill(0.0)
                self._last_t = t_f
                t_f_opt = t_f
        xy_valid = bool(obs.get("xy_valid", True))
        if not xy_valid:
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            self.last_act.fill(0.0)
        raw_bins = obs.get("bins")
        lb = obs.get("lidar_bins")
        db = obs.get("depth_bins")

        # RL-MEM-01: fuse bounded local world-NED depth-obstacle memory into live bins
        # BEFORE computing both the 32-sector RL observations and SafetyShield ranges.
        fused_bins = raw_bins
        if self.depth_mem is not None:
            if db is not None:
                mem_cm, mem_d32 = self.depth_mem.update_depth32(t_obs, pn, pe, yaw_f, h_f, db)
                d_arr = np.asarray(db, dtype=np.float32).ravel()
                if d_arr.size == N_DEPTH:
                    d_clean = np.where(np.isfinite(d_arr) & (d_arr > 0.0), d_arr, np.float32(np.inf))
                    db = np.minimum(d_clean, mem_d32)
                if lb is not None:
                    l_arr = np.asarray(lb, dtype=np.float32).ravel()
                    if l_arr.size == N_LIDAR:
                        l_clean = np.where(np.isfinite(l_arr) & (l_arr > 0.0), l_arr, np.float32(np.inf))
                        lb = np.minimum(l_clean, obstacle_bins72_to_lidar32(mem_cm))
                elif raw_bins is not None:
                    b_arr = np.asarray(raw_bins, dtype=np.float32).ravel()
                    if b_arr.size == 72:
                        known = np.isfinite(b_arr) & (b_arr > 10.0) & (b_arr < 65000.0)
                        fused_bins = np.minimum(np.where(known, b_arr, np.float32(65535.0)), mem_cm)
            elif raw_bins is not None:
                fused_bins = self.depth_mem.update_bins72(t_obs, pn, pe, yaw_f, h_f, raw_bins)

        if lb is None and fused_bins is not None:
            lb = obstacle_bins72_to_lidar32(fused_bins)
        if db is None:
            # Derive forward +-40 deg depth proxy from 72-bin obstacle array if raw depth not passed
            if fused_bins is not None:
                b_arr = np.asarray(fused_bins, dtype=np.float32).ravel()
                nb = b_arr.size
                if nb > 0:
                    b_m = np.where(np.isfinite(b_arr) & (b_arr > 10.0) & (b_arr < 65000.0), b_arr * 0.01, np.inf)
                    if nb == 72:
                        k_idx = self._k_idx_72
                    else:
                        step_deg = 360.0 / float(nb)
                        k_idx = np.round(((-np.degrees(DEPTH_AZ)) % 360.0) / step_deg).astype(np.int32) % nb
                    db = np.minimum(b_m[k_idx], DEPTH_MAX)
                    db = np.where(db >= DEPTH_MAX, np.inf, db)
                else:
                    db = np.full(N_DEPTH, np.inf, dtype=np.float32)
            else:
                db = np.full(N_DEPTH, np.inf, dtype=np.float32)

        vh_meas = rot2(-yaw_nwu).dot(v_nwu)
        dt_obs = obs.get("dt")
        temporal = None
        t_shield = t_f_opt
        if self.shield is not None and getattr(self.policy, "arch", "") == "circ_gru_v7":
            self.shield.observe(
                depth_bins=db, lidar_bins_m=lb, v_meas=vh_meas,
                dt=dt_obs, t_s=t_f_opt, yaw=yaw_nwu, xy_valid=xy_valid,
            )
            t_shield = self.shield._last_t
            temporal = self.shield.get_v7_temporal_obs()

        o = build_obs(p_nwu, v_nwu, yaw_nwu, roll, pitch, g1, g2, self.vmax, self.last_act, db, lb)
        if getattr(self.policy, "arch", "") == "circ_gru_v7":
            act = self.policy(o, temporal=temporal)
        else:
            act = self.policy(o)
        vh = action_to_vel(act, self.vmax)
        shield_active = False
        near_r, room = 10.0, 10.0
        if self.shield is not None:
            vh, near_r, room, shield_active = self.shield.filter_vel(
                vh, db, lb, vmax=self.vmax,
                v_meas=vh_meas, dt=dt_obs, t_s=t_shield, yaw=yaw_nwu,
                battery_v_cell=obs.get("battery_v_cell"), xy_valid=xy_valid,
            )
        if not np.all(np.isfinite(vh)):
            self.last_act = np.zeros(2, dtype=np.float32)
            return dict(mode="hold", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                        pn=None, pe=None, pd=None, yaw=None,
                        phase="hold", reason="non_finite_policy_output", fallback=False,
                        request_land=False, request_hold=True, done=False, events=[], meta={})
        self.last_act = np.clip(vh / max(self.vmax, 1e-6), -1.0, 1.0).astype(np.float32)

        # Heading FLU -> NWU -> NED
        v_nwu_cmd = rot2(yaw_nwu).dot(vh)
        vn = float(v_nwu_cmd[0])
        ve = float(-v_nwu_cmd[1])
        vd = float(np.clip((h_f - self.target_h) * 0.8, -0.35, 0.35))
        yr_ned = 0.0
        if self.yaw_align:
            v_spd = math.hypot(float(vh[0]), float(vh[1]))
            if v_spd > 0.15:
                err_flu = math.atan2(float(vh[1]), float(vh[0]))
                yr_lim = min(abs(self.yaw_rate_max), 0.35)
                yr_flu = max(-yr_lim, min(yr_lim, 1.0 * err_flu))
                yr_ned = -yr_flu
        return dict(
            mode="vel_ned", vn=vn, ve=ve, vd=vd, yaw_rate=yr_ned,
            pn=None, pe=None, pd=None, yaw=None,
            phase="rl_shield" if shield_active else "rl_nav",
            reason="", fallback=False, request_land=False, request_hold=False,
            done=False, events=[],
            meta={"goal_i": self.goals.i, "near_r_m": round(near_r, 3),
                  "room_m": round(room, 3), "shield_active": shield_active,
                  "mem_cells": self.depth_mem.count if self.depth_mem is not None else 0,
                  "arch": getattr(self.policy, "arch", "mlp")},
        )
