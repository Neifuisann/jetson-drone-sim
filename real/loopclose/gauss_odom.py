"""Lidar odometry on a map of Gaussian wall patches, for long legs without a saved map (2026-12-22).

Why a new one: scan_loc.LocalSubmapOdom adds to its map only when a scan matches, so once the drone has left its first few
metres nothing matches, nothing is added, and it never comes back (flight rec_20261219_114213: 1519 of 2138 scans lost).
It also rebuilds a distance grid for each few keyframes.

Here every cell (default 0.4 m) holds the mean and spread of the points that fell in it. Adding a scan is a sum, so there is
no rebuild. A scan is matched to the patches together with the motion guess and its uncertainty, in one least-squares step:
a corridor that says nothing about "along" leaves that direction to the speed estimate instead of failing the match.
State: x y yaw vx vy (FLU world of the anchor). Yaw steps come from the caller (gyro / EKF), speed optionally from the
belly camera or VIO through velocity(). numpy only, Python 3.6.
"""
import math

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class GaussOdom(object):
    def __init__(self, res=0.4, half=100.0, acc=1.5, yaw_rw=0.003, kf_dist=0.15, kf_yaw_deg=6.0, kf_s=1.0, win=12,
                 min_n=4, wall=0.04, info=0.5, pts=300, cap=200.0, iters=8, gate=4.0, keep_s=None, settle_s=2.0, cal=0.0, flat=0.0, cal_max=0.08):
        self.res, self.n = float(res), int(2 * half / res)
        self.acc, self.yaw_rw = acc, yaw_rw
        self.kf_dist, self.kf_yaw, self.kf_s, self.win = kf_dist, math.radians(kf_yaw_deg), kf_s, int(win)
        self.pts = int(pts)      # join scans until this many points: 3-4 of the S2's sparse ones (43 points), 1 dense one
        self.min_n, self.wall2, self.info, self.cap, self.iters, self.gate2 = min_n, wall * wall, info, cap, iters, gate * gate
        self.keep_s = keep_s   # s: match only patches seen this recently (None = all, so flying back removes drift)
        # s a patch must have been seen over before it is matched. Someone walking at 0.7 m/s is in a 0.4 m cell for 1.3 s, a
        # wall for many. Without this, people walking along with the drone dragged the answer with them.
        self.settle_s = float(settle_s)
        self.cal_max = float(cal_max)
        self.flat = float(flat)   # a patch this many times longer than thick (variance) is a flat wall; 0 = off
        self.cal = float(cal)     # first guess of how far off the belly camera's scale (1) and mounting angle (rad) may be; 0 = trust it.
        # Off by default (2026-12-23): cal=0.05 with flat=6 took the error over 140 m of made-up hall from 2 m to 0.3 m, but the
        # 12 real flights did not get better, and with 6 people walking along it went from 2 m to 11 m (they look like scale)
        self.x = None

    def reset(self, t, pose, vel=(0.0, 0.0)):
        n = self.n
        self.N = np.zeros(n * n, np.float32)             # weight
        self.S = np.zeros((n * n, 2), np.float32)        # sum of points, relative to the cell centre
        self.Q = np.zeros((n * n, 3), np.float32)        # sum of xx xy yy, same origin
        self.T = np.full(n * n, -1e9)                   # last time a point was added
        self.F = np.full(n * n, np.inf)                 # first time (flight clocks are ~1.8e9 s, so no finite start value)
        self.t0 = float(t)
        self.org = np.array([pose[0], pose[1]], float) - 0.5 * n * self.res
        self.x = np.array([pose[0], pose[1], pose[2], vel[0], vel[1], 0.0, 0.0], float)   # last two: speed sensor's scale - 1 and turn
        self.P = np.diag([1e-4, 1e-4, 1e-4, 0.25, 0.25, self.cal ** 2, self.cal ** 2])
        self.t, self.kf, self.buf, self.dist = float(t), None, [], 0.0

    def _scroll(self):
        """Keep the drone inside the grid: near its edge, move the grid by whole cells. With a fixed grid the matching
        stopped for good 86 m from take-off. Walls more than half the grid behind are forgotten."""
        n, h = self.n, 0.5 * self.n * self.res
        d = self.x[:2] - (self.org + h)
        if max(abs(d[0]), abs(d[1])) < h - 30.0:   # 30 m: twice what the lidar sees
            return
        sh = np.round(d / self.res).astype(int)
        a, b = max(-n, min(n, int(sh[0]))), max(-n, min(n, int(sh[1])))
        src = (slice(max(0, b), n + min(0, b)), slice(max(0, a), n + min(0, a)))
        dst = (slice(max(0, -b), n + min(0, -b)), slice(max(0, -a), n + min(0, -a)))
        for k, empty in (("N", 0.0), ("S", 0.0), ("Q", 0.0), ("T", -1e9), ("F", np.inf)):
            old = getattr(self, k)
            v = old.reshape((n, n) + old.shape[1:])
            new = np.full_like(v, empty)
            new[dst] = v[src]
            setattr(self, k, new.reshape(old.shape))
        self.org = self.org + np.array([a, b]) * self.res

    def _cells(self, W):
        ij = np.floor((W - self.org) / self.res).astype(np.int64)
        ok = np.all((ij >= 1) & (ij < self.n - 1), axis=1)
        return ij, ok

    def add(self, L, pose):
        """Put body points L (N, 2) into the map at pose."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        W = np.column_stack([c * L[:, 0] - s * L[:, 1] + pose[0], s * L[:, 0] + c * L[:, 1] + pose[1]])
        ij, ok = self._cells(W)
        ij, W = ij[ok], W[ok]
        if not len(W):
            return
        k = ij[:, 1] * self.n + ij[:, 0]
        d = W - (self.org + (ij + 0.5) * self.res)
        w = 1.0 / (1.0 + (np.hypot(L[ok, 0], L[ok, 1]) / 6.0) ** 2)   # range noise grows: 0.05 m at 5 m, 0.10 at 10 m
        np.add.at(self.N, k, w)
        np.add.at(self.S, k, w[:, None] * d)
        np.add.at(self.Q, k, w[:, None] * np.column_stack([d[:, 0] ** 2, d[:, 0] * d[:, 1], d[:, 1] ** 2]))
        u = np.unique(k)
        self.T[u] = self.t
        self.F[u] = np.minimum(self.F[u], self.t)
        f = np.minimum(1.0, self.cap / np.maximum(self.N[u], 1e-6)).astype(np.float32)  # old points fade once a cell is full
        self.N[u] *= f
        self.S[u] *= f[:, None]
        self.Q[u] *= f[:, None]

    def predict(self, t, dyaw):
        dt = min(max(t - self.t, 0.0), 1.0)
        self.t = float(t)
        F = np.eye(7)
        F[0, 3] = F[1, 4] = dt
        q = self.acc ** 2
        G = np.zeros((7, 7))
        G[5, 5] = G[6, 6] = (0.02 * self.cal) ** 2 * dt
        for a in (0, 1):
            G[a, a], G[a, a + 3], G[a + 3, a], G[a + 3, a + 3] = q * dt ** 4 / 4, q * dt ** 3 / 2, q * dt ** 3 / 2, q * dt ** 2
        G[2, 2] = (self.yaw_rw ** 2) * dt + (0.01 * dyaw) ** 2
        self.x = F.dot(self.x)
        self.x[2] = _wrap(self.x[2] + dyaw)
        self.P = F.dot(self.P).dot(F.T) + G

    def velocity(self, vx, vy, std=0.10, gate=3.5, cal=False):
        """World-frame speed from the belly camera or VIO. False when it disagrees too much to use.
        cal: its scale and mounting angle may be off (belly camera). They are learnt where the walls show the movement,
        and then hold through a bare corridor."""
        a, b = (1.0 + self.x[5], self.x[6]) if cal else (1.0, 0.0)
        wx, wy = self.x[3], self.x[4]
        H = np.zeros((2, 7))
        H[0, 3], H[0, 4], H[1, 3], H[1, 4] = a, -b, b, a
        if cal:
            H[0, 5], H[0, 6], H[1, 5], H[1, 6] = wx, -wy, wy, wx
        r = np.array([vx - a * wx + b * wy, vy - b * wx - a * wy])
        S = H.dot(self.P).dot(H.T) + np.eye(2) * std * std
        if r.dot(np.linalg.solve(S, r)) > gate * gate * 2:
            return False
        K = self.P.dot(H.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(r)
        self.P = (np.eye(7) - K.dot(H)).dot(self.P)
        return True

    def _match(self, L):
        """Gauss-Newton on the pose with the prediction as prior. Returns (information 3x3, share matched, points matched)."""
        x0, Pi = self.x[:3].copy(), np.linalg.inv(self.P[:3, :3])
        x = x0.copy()
        rr = np.hypot(L[:, 0], L[:, 1])
        s2 = (0.02 + 0.007 * rr) ** 2
        off = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        H, m, seen = np.zeros((3, 3)), 0, 0
        for it in range(self.iters):
            c, s = math.cos(x[2]), math.sin(x[2])
            R = np.column_stack([c * L[:, 0] - s * L[:, 1], s * L[:, 0] + c * L[:, 1]])
            W = R + x[:2]
            ij, ok = self._cells(W)
            ii = np.nonzero(ok)[0]
            if len(ii) < 8:
                return None, 0.0, 0
            nb = ij[ii, None, :] + off[None]
            k = nb[..., 1] * self.n + nb[..., 0]
            N = self.N[k]
            good = N >= self.min_n * 0.5
            if self.t - self.t0 > 2.0 * self.settle_s:   # at the start nothing is old enough yet
                good &= self.T[k] - self.F[k] >= self.settle_s
            if self.keep_s is not None:
                good &= self.T[k] > self.t - self.keep_s
            Ns = np.maximum(N, 1e-6)
            dm = self.S[k] / Ns[..., None]
            mu = self.org + (nb + 0.5) * self.res + dm
            C = self.Q[k] / Ns[..., None]
            a = C[..., 0] - dm[..., 0] ** 2 + self.wall2 + s2[ii, None]
            b = C[..., 1] - dm[..., 0] * dm[..., 1]
            d = C[..., 2] - dm[..., 1] ** 2 + self.wall2 + s2[ii, None]
            if self.flat > 0.0:
                # A flat wall says nothing about "along". Its patch has a middle all the same, and points pulled to it act
                # like a brake: 2-4 % of the way in a bare corridor. So stretch flat patches along the wall.
                h, q = 0.5 * (a - d), 0.5 * (a + d)
                rt = np.sqrt(h * h + b * b)
                g2 = np.where((q + rt - self.wall2 - s2[ii, None]) > self.flat * np.maximum(q - rt - self.wall2 - s2[ii, None], 4e-4), 1.0, 0.0)
                rs = np.maximum(rt, 1e-9)
                c2, s2t = h / rs, b / rs                      # cos, sin of twice the wall's direction
                a, d, b = a + g2 * 0.5 * (1 + c2), d + g2 * 0.5 * (1 - c2), b + g2 * 0.5 * s2t   # + 1 m^2 along
            det = np.maximum(a * d - b * b, 1e-9)
            e = W[ii, None, :] - mu
            M = (d * e[..., 0] ** 2 - 2 * b * e[..., 0] * e[..., 1] + a * e[..., 1] ** 2) / det
            M = np.where(good, M, 1e9)
            j = np.argmin(M, axis=1)
            r = np.arange(len(ii))
            Mj = M[r, j]
            near = good.any(axis=1)
            u = Mj < self.gate2 * (4.0 if it < 2 else 1.0)
            m, seen = int(u.sum()), int(near.sum())
            if m < 8:
                return None, 0.0, m
            r = r[u]
            j = j[u]
            w = (4.0 / (4.0 + Mj[u])) ** 2                                  # Geman-McClure: people and chairs count little
            i11, i12, i22 = d[r, j] / det[r, j], -b[r, j] / det[r, j], a[r, j] / det[r, j]
            ex, ey = e[r, j, 0], e[r, j, 1]
            jx, jy = -R[ii[u], 1], R[ii[u], 0]
            t1, t2 = i11 * jx + i12 * jy, i12 * jx + i22 * jy
            H = np.array([[np.sum(w * i11), np.sum(w * i12), np.sum(w * t1)],
                          [0.0, np.sum(w * i22), np.sum(w * t2)], [0.0, 0.0, np.sum(w * (jx * t1 + jy * t2))]])
            H = (H + np.triu(H, 1).T) * self._w
            g = self._w * np.array([np.sum(w * (i11 * ex + i12 * ey)), np.sum(w * (i12 * ex + i22 * ey)),
                                      np.sum(w * (t1 * ex + t2 * ey))])
            dx0 = x - x0
            dx0[2] = _wrap(dx0[2])
            st = -np.linalg.solve(H + Pi, g + Pi.dot(dx0))
            x = x + st
            if abs(st[0]) + abs(st[1]) < 5e-4 and abs(st[2]) < 1e-4 and it >= 2:
                break
        self._xm = x
        return H, m / float(max(seen, 1)), m

    def step(self, t, L, dyaw, vel=None, vel_std=0.10, cal=True):
        """One levelled scan L (N, 2, FLU body). dyaw: yaw change since the last call. vel: world (vx, vy) or None.
        Returns dict pose, vel, cov (3x3), inl, n."""
        p0 = self.x[:2].copy()
        self._scroll()
        self.predict(t, dyaw)
        if vel is not None:
            self.velocity(vel[0], vel[1], vel_std, cal=cal)
        # last scans joined, each kept in the body frame of now by the motion estimated since
        self.buf = [b for b in self.buf if t - b[0] < 2.0][-(self.win - 1):] if self.win > 1 else []
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        parts = [L]
        have, joined = len(L), 1
        for _, Lb, pb in reversed(self.buf):
            if have >= self.pts:
                break
            have, joined = have + len(Lb), joined + 1
            cb, sb = math.cos(pb[2]), math.sin(pb[2])
            wx, wy = cb * Lb[:, 0] - sb * Lb[:, 1] + pb[0] - self.x[0], sb * Lb[:, 0] + cb * Lb[:, 1] + pb[1] - self.x[1]
            parts.append(np.column_stack([c * wx + s * wy, -s * wx + c * wy]))
        U = np.concatenate(parts)
        inl, m = 0.0, 0
        if self.kf is not None and len(U) >= 8:
            # each scan is used in `joined` matches, so each time it only counts for its share
            self._w = self.info / joined * min(1.0, float(self.pts) / len(U))
            H, inl, m = self._match(U)
            if H is not None and inl >= 0.3:
                # the match already holds the prior on the pose; carry it to the speed through the covariance
                Pp = self.P[:3, :3]
                K = self.P[:, :3].dot(np.linalg.inv(Pp))
                d = self._xm - self.x[:3]
                d[2] = _wrap(d[2])
                Pn = np.linalg.inv(np.linalg.inv(Pp) + H)
                self.x = self.x + K.dot(d)
                self.P = self.P - K.dot(Pp - Pn).dot(K.T)
                self.P = 0.5 * (self.P + self.P.T)
        if self.cal_max > 0.0:   # more than this is not the camera: it is people pulling at the match
            self.x[5:] = np.clip(self.x[5:], -self.cal_max, self.cal_max)
        self.x[2] = _wrap(self.x[2])
        pose = self.x[:3].copy()
        self.dist += math.hypot(pose[0] - p0[0], pose[1] - p0[1])
        self.buf.append((t, L, pose))
        k = self.kf
        if (k is None or math.hypot(pose[0] - k[1], pose[1] - k[2]) > self.kf_dist or abs(_wrap(pose[2] - k[3])) > self.kf_yaw
                or t - k[0] > self.kf_s or self.dist < 0.3):
            self.add(L, pose)
            self.kf = (t, pose[0], pose[1], pose[2])
        return {"t": t, "pose": pose, "vel": self.x[3:5].copy(), "cov": self.P[:3, :3].copy(), "inl": inl, "n": m}


def _comp(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], _wrap(a[2] + b[2]))


def _inv(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], _wrap(-a[2]))


class LidarDrift(object):
    """GaussOdom for the live drone: runs all the time, tied to the EKF frame by one offset, and says when not to trust it.

    Everything in the EKF's world, FLU (x north, y west, yaw left). The patch map stays when the tie to the EKF moves
    (map fix, EKF reset), so nothing has to be rebuilt.
    ok() needs a speed source in the last 1.5 s: with lidar and gyro alone the odometry ran away by hundreds of metres in the
    replays of 2026-12-22, in plain halls as well as corridors."""

    SPEED_MAX_AGE = 1.5
    RETIE_M, RETIE_YAW = 3.0, math.radians(10.0)
    YAW_KEEP_S = 120.0
    # How long it may carry the position alone. Distance is what costs: about 3 % of it at the 90th percentile, so up to
    # 9 m at the end of 300 m. When the limit is reached nothing better takes over, the drone just stops where it is, so less
    # is no safer: 45 s (pos_supervisor.py's, for LocalSubmapOdom, lost within metres) ended a trip 65 m from home, 0.7 m off
    # at the time, and 150 m ended one 58 m from home, 1.1 m off (SITL 2026-12-23). 300 m = a 110 m delivery and back, with
    # room for detours. Missions do not start on odometry alone (offboard_exec.py mission_start_on_odom).
    ALONE_MAX_S, ALONE_MAX_M = 600.0, 300.0

    def __init__(self, **kw):
        self.g = GaussOdom(**kw)
        self.off = None
        self.epoch = None
        self.t = self.t_speed = self.yaw_src = None
        self.n_ok = 0
        self.inl, self.n = 0.0, 0
        self.lost_t, self.lost_dist = None, 0.0
        self.last = None
        self.why = "start"

    def anchor(self, pose):
        """Tie the odometry to a trusted pose of now (map fix)."""
        if self.last is not None:
            self.off = _comp(pose, _inv(self.last))
            self.mark_good()

    def mark_good(self):
        """Position is known from another source now: age and distance without one start again from zero."""
        self.lost_t, self.lost_dist = self.t, self.g.dist if self.g.x is not None else 0.0

    def step(self, t, L, ekf, yaw, speeds, epoch=0):
        """One levelled, deskewed scan. ekf: (x, y, yaw) at t; yaw: gyro heading (any zero, FLU); speeds: list of
        (vx, vy, std[, may be off in scale and angle: yes]) in the EKF's world. Returns the pose in the EKF's world, or None while it cannot be trusted."""
        L = np.asarray(L, dtype=np.float64)
        if len(L) < 8 or not all(math.isfinite(float(v)) for v in (t, ekf[0], ekf[1], ekf[2], yaw)):
            return None
        if self.t is not None and t <= self.t:
            return None
        if self.t is None or t - self.t > 2.0:
            tie = (float(ekf[0]), float(ekf[1]), float(ekf[2]))
            if self.t is not None and t - self.t < self.YAW_KEEP_S:
                # Lidar gone for a while. Where we are now only the EKF knows, but our heading is better than its own: that one
                # follows VIO's drift, and starting from it turned the rest of the route (SITL 2026-12-23: 3.9 deg, 3 m off
                # after 110 m). So carry ours across with the gyro.
                h = _wrap(self.off[2] + self.last[2] + _wrap(yaw - self.yaw_src))
                if abs(_wrap(h - tie[2])) <= self.RETIE_YAW:
                    tie = (tie[0], tie[1], h)
            self.g.reset(t, (0.0, 0.0, 0.0))
            self.off, self.epoch, self.n_ok, self.last = tie, epoch, 0, (0.0, 0.0, 0.0)
            self.t, self.yaw_src, self.t_speed = float(t), yaw, None
            self.mark_good()
        g = self.g
        c, s = math.cos(self.off[2]), math.sin(self.off[2])
        speeds = [tuple(q) if len(q) > 3 else tuple(q) + (True,) for q in speeds]
        for vx, vy, _std, _cal in speeds:
            if not (math.isfinite(vx) and math.isfinite(vy)):
                return None
        v = [(c * vx + s * vy, -s * vx + c * vy, std, cal) for vx, vy, std, cal in speeds]
        for q in v[1:]:
            g.velocity(q[0], q[1], q[2], cal=q[3])
        r = g.step(t, L, _wrap(yaw - self.yaw_src), v[0][:2] if v else None, v[0][2] if v else 0.2, v[0][3] if v else True)
        self.t, self.yaw_src = float(t), yaw
        if v:
            self.t_speed = self.t
        p = r["pose"]
        self.last = (float(p[0]), float(p[1]), float(p[2]))
        if epoch != self.epoch:            # the EKF jumped
            self.epoch = epoch
            q = _comp(self.off, self.last)
            # A small jump is the EKF correcting itself: the walls did not move, so keep the tie (else each reset would
            # bake the EKF's drift in). A big one is a new frame: move the tie, keep the walls.
            if math.hypot(ekf[0] - q[0], ekf[1] - q[1]) > self.RETIE_M or abs(_wrap(ekf[2] - q[2])) > self.RETIE_YAW:
                self.off = _comp(ekf, _inv(self.last))
        self.inl, self.n = r["inl"], r["n"]
        good = r["inl"] >= 0.5 and r["n"] >= 30
        self.n_ok = min(self.n_ok + 1, 50) if good else max(self.n_ok - 5, 0)
        self.why = ("nospeed" if self.t_speed is None or self.t - self.t_speed > self.SPEED_MAX_AGE
                    else "nomatch" if self.n_ok < 10 else "ok")
        if self.why != "ok":
            return None
        return _comp(self.off, self.last)

    def age(self):
        return 0.0 if self.lost_t is None else self.t - self.lost_t

    def dist(self):
        return self.g.dist - self.lost_dist

    def bridge_fix(self, pose):
        """Fix for pos_supervisor.on_lidar_odom, with the uncertainty grown since another source last knew the position.
        Growth: 1.2 % of the way at the median, about 3 % at the 90th percentile (12 flights, 40 m legs, 2026-12-22)."""
        return {"pose": pose, "rank": 3, "inl": self.inl, "n": self.n, "u_perp": None, "age_s": self.age(), "dist_m": self.dist(),
                "max_s": self.ALONE_MAX_S, "max_dist": self.ALONE_MAX_M,
                "sigma_xy": min(1.05, 0.35 + 0.015 * self.dist() + 0.005 * self.age())}
