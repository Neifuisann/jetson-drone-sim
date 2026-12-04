#!/usr/bin/env python3
"""2D lidar as a second loop closer: build a grid map of the hall from one run, then localise later runs
against it (scan-to-map ICP with the VIO pose as the prior) and fuse the fixes into VIO. docs/lidar-loc.md.

  source /opt/ros/jazzy/setup.bash
  python3 real/loopclose/scan_loc.py extract <bag dir> <run.npz> [--vio-est est.txt]
  python3 real/loopclose/scan_loc.py map <run.npz> <map.npz> [--poses slam|vio|truth] [--emulate-real]
  python3 real/loopclose/scan_loc.py loc <run.npz> <map.npz> [--emulate-real] [--drift-scale 0.02
                                         --drift-yaw 1.0] [--every 1] [--outage A-B] [--csv out.csv]

Why this shape:
  map = occupancy grid, 5 cm cells, a cell counts once >= --min-hits (2) scans hit it. For matching it is
               turned into a distance field + the nearest occupied cell + that cell's local line direction
               (PCA of the occupied cells within 0.2 m). The Jetson only does table lookups (numpy, Python
               3.6, no scipy); building the tables needs scipy and runs on the laptop.
  match        point-to-line ICP (Gauss-Newton on x, y, yaw), Cauchy weights at 0.1 m, gate 0.5 -> 0.2 m.
               A long straight corridor does not constrain motion along it: the 3x3 information matrix
               is split into eigen-directions and only those with eigenvalue >= --lam-min are corrected;
               the fix's covariance is near-infinite along the others (VIO carries that axis).
               --search (0.6 m, 6 deg) runs a correlative grid search first, for the first fix and after
               a rejection (image relocalisation's p99 error is 0.7-0.9 m: a good enough start).
  points       each beam is levelled with the pose's roll/pitch; beams that come within --floor-clear
               (0.25 m) of the floor are dropped: at 1.5 m height and 15 deg pitch the beam meets the floor
               5.8 m out and would look like a wall.
  fusion       like fuse.py for the image fixes: the filter estimates only the slowly drifting map <- VIO
               transform (x, y, yaw, random walk --q-p 0.05 m/sqrt(s), --q-yaw 0.2 deg/sqrt(s)); fused pose
               = transform x VIO pose, smooth between fixes. Chi-square gate 99.9 % (3 dof, 16.3); 5
               rejections in a row re-start from the next fix found by the search.
  --emulate-real  the sim lidar is 10 Hz, 360 points, instantaneous. The S2 Pro on the Jetson is ~6 Hz,
               ~330 points, one turn takes 167 ms and the message is stamped at its start (docs/lidar.md):
               scans are thinned to 6 Hz, 8 % of the points dropped, and each point is moved to where the
               lidar would have seen it at its own time in the turn (true pose, clockwise turn), so the
               localiser has to de-skew it with the VIO pose (--no-deskew to see what that is worth).
  --drift-scale/--drift-yaw/--drift-rw  the sim's OpenVINS drifts ~0.2 % of the path; the real one 1-3 %
               (bench loops, 0.83-3.04 m on 70-102 m). Extra drift is put on the VIO increments: scale error,
               a steady yaw drift in deg/min and a position random walk (m/sqrt(s); a scale error alone
               cancels on a closed loop).
Scoring (sim only): the map frame is tied to the truth frame by a 2D fit of the map-building poses to
that run's truth; errors are against the localised run's truth at each scan.
"""
import argparse
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------- geometry


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def quat_to_rpy(q):
    """q: (N, 4) x y z w (Hamilton, body -> world) -> roll, pitch, yaw arrays."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def interp_pose(t, T, X):
    """X columns: x, y, z, roll, pitch, yaw at times T -> at t (yaw unwrapped)."""
    out = np.empty((len(t), X.shape[1]))
    for k in range(X.shape[1]):
        col = np.unwrap(X[:, k]) if k >= 3 else X[:, k]
        out[:, k] = np.interp(t, T, col)
    out[:, 3:] = wrap(out[:, 3:])
    return out


def level_scan(ranges, a0, da, roll, pitch, mount, rmin=0.15, rmax=7.5, height=None, floor_clear=0.25):
    """Beam ranges -> points (N, 2) in the yaw-only body frame (x fwd, y left), levelled by roll/pitch.
    height: sensor-carrier (pose origin) height above the floor; beams that reach within floor_clear of the
    floor are dropped. mount: lidar position in the body frame (x, y, z)."""
    a = a0 + da * np.arange(len(ranges))
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    a, r = a[ok], r[ok]
    P = np.stack([r * np.cos(a) + mount[0], r * np.sin(a) + mount[1], np.full_like(r, mount[2])], 1)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rrp = np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])  # Ry(pitch) Rx(roll)
    L = P @ Rrp.T
    keep = np.ones(len(L), bool)
    if height is not None:
        keep &= (L[:, 2] + height) > floor_clear
    return L[keep, :2], a[keep]


# ---------------------------------------------------------------- map


class GridMap:
    def __init__(self, origin, res, occ, dist, near, normal, linear, cellpt=None):
        self.origin, self.res = np.asarray(origin, float), float(res)
        self.occ, self.dist, self.near = occ, dist, near
        self.cellpt = cellpt  # mean of the hits in each occupied cell (sub-cell accuracy), (ny, nx, 2)
        self.normal, self.linear = normal, linear
        self.ny, self.nx = occ.shape

    @staticmethod
    def build(points, res=0.05, min_hits=2, pad=2.0, normal_r=0.2):
        from scipy import ndimage
        lo = points.min(0) - pad
        hi = points.max(0) + pad
        nx, ny = int(math.ceil((hi[0] - lo[0]) / res)), int(math.ceil((hi[1] - lo[1]) / res))
        ix = ((points[:, 0] - lo[0]) / res).astype(int)
        iy = ((points[:, 1] - lo[1]) / res).astype(int)
        cnt = np.zeros((ny, nx), np.int32)
        np.add.at(cnt, (iy, ix), 1)
        occ = cnt >= min_hits
        cellpt = np.zeros((ny, nx, 2), np.float64)
        np.add.at(cellpt[..., 0], (iy, ix), points[:, 0])
        np.add.at(cellpt[..., 1], (iy, ix), points[:, 1])
        cellpt /= np.maximum(cnt, 1)[..., None]
        cellpt = cellpt.astype(np.float32)
        dist, (niy, nix) = ndimage.distance_transform_edt(~occ, return_indices=True)
        dist = (dist * res).astype(np.float32)
        near = np.stack([niy, nix], 0).astype(np.int32)
        # local line direction of each occupied cell: PCA over occupied cells within normal_r, from box-filtered
        # moments (vectorised: the Python loop took ~1 s per map)
        k = 2 * int(round(normal_r / res)) + 1
        o = occ.astype(np.float64)
        yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
        box = lambda f: ndimage.uniform_filter(f, size=k, mode="constant") * k * k  # noqa: E731
        n0, sx, sy = box(o), box(o * xx), box(o * yy)
        sxx, syy, sxy = box(o * xx * xx), box(o * yy * yy), box(o * xx * yy)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = sx / n0, sy / n0
            cxx, cyy, cxy = sxx / n0 - mx * mx, syy / n0 - my * my, sxy / n0 - mx * my
        tr, det = cxx + cyy, cxx * cyy - cxy * cxy
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc  # l1 >= l2
        # eigenvector of the larger eigenvalue = line direction; normal is perpendicular to it
        dx_, dy_ = cxy, l1 - cxx
        bad = np.hypot(dx_, dy_) < 1e-9
        dx_ = np.where(bad, l1 - cyy, dx_)
        dy_ = np.where(bad, cxy, dy_)
        nn = np.nan_to_num(np.hypot(dx_, dy_)) + 1e-12
        dx_, dy_ = np.nan_to_num(dx_), np.nan_to_num(dy_)
        normal = np.zeros((ny, nx, 2), np.float32)
        normal[..., 0], normal[..., 1] = -dy_ / nn, dx_ / nn
        linear = occ & (n0 >= 3) & (l2 < 0.15 * l1)
        normal[~occ] = 0
        return GridMap(lo, res, occ, dist, near, normal, linear, cellpt)

    def save(self, path, **extra):
        np.savez_compressed(path, origin=self.origin, res=self.res, occ=self.occ, dist=self.dist, near=self.near,
                            normal=self.normal, linear=self.linear, cellpt=self.cellpt, **extra)

    @staticmethod
    def load(path):
        z = np.load(path)
        m = GridMap(z["origin"], float(z["res"]), z["occ"], z["dist"], z["near"], z["normal"], z["linear"], z["cellpt"])
        m.extra = {k: z[k] for k in z.files
                   if k not in ("origin", "res", "occ", "dist", "near", "normal", "linear", "cellpt")}
        return m

    def lookup(self, P):
        """P (N, 2) world -> valid mask, distance, nearest occupied cell centre (N, 2), its normal, linear."""
        ix = np.floor((P[:, 0] - self.origin[0]) / self.res).astype(int)
        iy = np.floor((P[:, 1] - self.origin[1]) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ixc, iyc = np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)
        d = np.where(ok, self.dist[iyc, ixc], np.inf)
        ny_, nx_ = self.near[0][iyc, ixc], self.near[1][iyc, ixc]
        if self.cellpt is not None:
            q = self.cellpt[ny_, nx_].astype(float)
        else:
            q = np.stack([self.origin[0] + (nx_ + 0.5) * self.res, self.origin[1] + (ny_ + 0.5) * self.res], 1)
        return ok, d, q, self.normal[ny_, nx_], self.linear[ny_, nx_]


# ---------------------------------------------------------------- matching


def score(m, L, pose, sigma=0.1):
    R = rot2(pose[2])
    W = L @ R.T + pose[:2]
    ok, d, _, _, _ = m.lookup(W)
    return float(np.exp(-0.5 * (d[ok] / sigma) ** 2).sum()) / max(len(L), 1)


def search(m, L, prior, xy=0.6, yaw_deg=6.0, step=0.1, yaw_step_deg=1.5):
    best, bs = None, -1.0
    for dyaw in np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_deg)):
        R = rot2(prior[2] + dyaw)
        W0 = L @ R.T
        for dx in np.arange(-xy, xy + 1e-9, step):
            for dy in np.arange(-xy, xy + 1e-9, step):
                W = W0 + [prior[0] + dx, prior[1] + dy]
                ok, d, _, _, _ = m.lookup(W)
                s = float(np.exp(-0.5 * (d[ok] / 0.15) ** 2).sum())
                if s > bs:
                    bs, best = s, np.array([prior[0] + dx, prior[1] + dy, prior[2] + dyaw])
    return best, bs / max(len(L), 1)


def icp(m, L, prior, iters=15, gate=0.5, c=0.1, lam_min=40.0, sigma_r=0.03):
    """Point-to-line ICP of levelled points L (N, 2) against the map from pose prior (x, y, yaw).
    Returns dict(pose, cov 3x3, n, inl, rank, H) or None."""
    pose = np.array(prior, float)
    H = None
    for it in range(iters):
        R = rot2(pose[2])
        W = L @ R.T + pose[:2]
        ok, d, q, n, lin = m.lookup(W)
        use = ok & (d < gate)
        if use.sum() < 20:
            return None
        Wu, qu, nu, lu = W[use], q[use], n[use].astype(float), lin[use]
        # point-to-line on line-like cells, point-to-point elsewhere (two rows, x and y)
        dW = Wu - qu
        rel = Wu - pose[:2]
        drot = np.stack([-rel[:, 1], rel[:, 0]], 1)  # d(world point)/d(yaw)
        rows_J, rows_r = [], []
        nl = nu[lu]
        rows_J.append(np.concatenate([nl, np.einsum("ij,ij->i", nl, drot[lu])[:, None]], 1))
        rows_r.append(np.einsum("ij,ij->i", nl, dW[lu]))
        pp = ~lu
        for k in range(2):
            e = np.zeros((pp.sum(), 2))
            e[:, k] = 1
            rows_J.append(np.concatenate([e, drot[pp][:, k:k + 1]], 1))
            rows_r.append(dW[pp][:, k])
        J = np.concatenate(rows_J, 0)
        r = np.concatenate(rows_r, 0)
        w = 1.0 / (1.0 + (r / c) ** 2)
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        lam, V = np.linalg.eigh(H)
        step = np.zeros(3)
        rank = 0
        for k in range(3):
            if lam[k] >= lam_min:
                step -= V[:, k] * (V[:, k] @ g) / lam[k]
                rank += 1
        pose += step
        pose[2] = wrap(pose[2])
        gate = max(0.2, gate * 0.7)
        if np.hypot(step[0], step[1]) < 1e-3 and abs(step[2]) < 1e-4:
            break
    R = rot2(pose[2])
    W = L @ R.T + pose[:2]
    ok, d, _, _, _ = m.lookup(W)
    inl = float((ok & (d < 0.1)).mean())
    lam, V = np.linalg.eigh(H)
    var = np.where(lam >= lam_min, sigma_r ** 2 * len(L) / np.maximum(lam, 1e-9) * 4.0, 1e4)
    cov = (V * var) @ V.T
    return {"pose": pose, "cov": cov, "n": int(use.sum()), "inl": inl, "rank": rank, "lam": lam}


# ---------------------------------------------------------------- fusion


class Fuser:
    """map <- VIO 2D transform (tx, ty, yaw) as a random walk; fixes = full map poses with covariance."""

    def __init__(self, q_p=0.05, q_yaw_deg=0.2, gate=16.27, reset_after=5):
        self.q_p, self.q_yaw = q_p, math.radians(q_yaw_deg)
        self.gate, self.reset_after = gate, reset_after
        self.x = None
        self.P = None
        self.t = None
        self.rej = 0

    def init(self, fix_pose, vio_pose, t, cov=None):
        yaw = wrap(fix_pose[2] - vio_pose[2])
        t_xy = fix_pose[:2] - rot2(yaw) @ vio_pose[:2]
        self.x = np.array([t_xy[0], t_xy[1], yaw])
        self.P = np.diag([0.1 ** 2, 0.1 ** 2, math.radians(2) ** 2])
        self.t = t
        self.rej = 0

    def predict(self, t):
        dt = max(t - self.t, 0.0)
        self.P = self.P + np.diag([self.q_p ** 2 * dt, self.q_p ** 2 * dt, self.q_yaw ** 2 * dt])
        self.t = t

    def apply(self, vio_pose):
        R = rot2(self.x[2])
        p = R @ vio_pose[:2] + self.x[:2]
        return np.array([p[0], p[1], wrap(vio_pose[2] + self.x[2])])

    def update(self, t, fix, vio_pose):
        """fix: icp() result. Returns 'ok', 'rejected' or 'reset'."""
        self.predict(t)
        pred = self.apply(vio_pose)
        z = fix["pose"]
        innov = np.array([z[0] - pred[0], z[1] - pred[1], wrap(z[2] - pred[2])])
        R = rot2(self.x[2])
        dR = np.array([[-R[1, 0], -R[1, 1]], [R[0, 0], R[0, 1]]])  # d(R p)/d yaw = rot90(R p)
        Hm = np.zeros((3, 3))
        Hm[:2, :2] = np.eye(2)
        Hm[:2, 2] = dR @ vio_pose[:2]
        Hm[2, 2] = 1.0
        S = Hm @ self.P @ Hm.T + fix["cov"]
        Si = np.linalg.inv(S)
        d2 = float(innov @ Si @ innov)
        if d2 > self.gate:
            self.rej += 1
            return "reset" if self.rej >= self.reset_after else "rejected"
        K = self.P @ Hm.T @ Si
        self.x = self.x + K @ innov
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(3) - K @ Hm) @ self.P
        self.rej = 0
        return "ok"


# ---------------------------------------------------------------- data


def extract(bag, out, vio_est=None, scan_topic="/scan", truth_topic="/sim/ground_truth/odom",
            vio_topic="/ov_msckf/poseimu"):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    want = [x for x in (scan_topic, truth_topic, vio_topic) if x in types]
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    cls = {k: get_message(types[k]) for k in want}
    scans, truth, vio = [], [], []
    meta = None
    while reader.has_next():
        topic, data, _ = reader.read_next()
        m = deserialize_message(data, cls[topic])
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if topic == scan_topic:
            scans.append((t, np.array(m.ranges, np.float32)))
            meta = (m.angle_min, m.angle_increment)
        elif topic == truth_topic:
            p, o = m.pose.pose.position, m.pose.pose.orientation
            truth.append((t, p.x, p.y, p.z, o.x, o.y, o.z, o.w))
        else:
            p, o = m.pose.pose.position, m.pose.pose.orientation
            vio.append((t, p.x, p.y, p.z, o.x, o.y, o.z, o.w))
    if vio_est:
        e = np.loadtxt(vio_est)
        vio = [(r[0], r[5], r[6], r[7], r[1], r[2], r[3], r[4]) for r in e]  # t q(xyzw) p -> t p q
    n = max(len(s[1]) for s in scans)
    S = np.full((len(scans), n), np.nan, np.float32)
    for i, s in enumerate(scans):
        S[i, :len(s[1])] = s[1]
    np.savez_compressed(out, scan_t=np.array([s[0] for s in scans]), scans=S, angle_min=meta[0],
                        angle_inc=meta[1], truth=np.array(truth), vio=np.array(vio))
    print("%s: %d scans, %d truth, %d VIO poses, %.0f s" % (out, len(scans), len(truth), len(vio),
                                                            scans[-1][0] - scans[0][0]))


def poses_of(arr):
    """(N, 8) t x y z qx qy qz qw -> T, (N, 6) x y z roll pitch yaw."""
    r, p, y = quat_to_rpy(arr[:, 4:8])
    return arr[:, 0], np.stack([arr[:, 1], arr[:, 2], arr[:, 3], r, p, y], 1)


def add_drift(T, X, scale=0.0, yaw_deg_min=0.0, rw=0.0, seed=0):
    """Drift on the VIO increments: (1 + scale) x rotated by a yaw growing at yaw_deg_min deg/min, plus a
    position random walk of rw m/sqrt(s) (seeded: a different seed per run)."""
    if scale == 0 and yaw_deg_min == 0 and rw == 0:
        return X
    Y = X.copy()
    dyaw = np.radians(yaw_deg_min) / 60.0 * (T - T[0])
    d = np.diff(X[:, :2], axis=0) * (1 + scale)
    c, s = np.cos(dyaw[1:]), np.sin(dyaw[1:])
    d = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)
    if rw > 0:
        dt = np.diff(T)[:, None]
        d = d + np.random.default_rng(seed).normal(0, 1, d.shape) * rw * np.sqrt(np.maximum(dt, 0))
    Y[1:, :2] = X[0, :2] + np.cumsum(d, 0)
    Y[:, 5] = wrap(X[:, 5] + dyaw)
    return Y


def emulate_real(run, rng, hz=6.0, drop=0.08, turn=1.0 / 6.0, mount=(0, 0, 0.23)):
    """Thin to ~6 Hz, drop points, and move each point to where a clockwise 167 ms turn stamped at its start
    would have seen it (true pose at the point's own time). Returns new scan_t, scans."""
    t = run["scan_t"]
    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] >= 1.0 / hz - 1e-3:
            keep.append(i)
    Tt, Xt = poses_of(run["truth"])
    a = run["angle_min"] + run["angle_inc"] * np.arange(run["scans"].shape[1])
    frac = ((np.pi - a) / (2 * np.pi)) % 1.0  # clockwise from +pi
    out_t, out_s = [], []
    for i in keep:
        r = run["scans"][i].astype(float)
        r[rng.random(len(r)) < drop] = np.nan
        ts = t[i] - turn  # the turn that produced these beams started one turn earlier
        tp = ts + frac * turn
        P0 = interp_pose(np.array([t[i]]), Tt, Xt)[0]
        Pi = interp_pose(tp, Tt, Xt)
        # world point seen from P0 (2D, levelled approx), re-expressed from the pose at the point's time
        pb = np.stack([r * np.cos(a) + mount[0], r * np.sin(a) + mount[1]], 1)
        pw = pb @ rot2(P0[5]).T + P0[:2]
        rel = pw - Pi[:, :2]
        c, s = np.cos(-Pi[:, 5]), np.sin(-Pi[:, 5])
        pl = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], 1) - mount[:2]
        r2 = np.hypot(pl[:, 0], pl[:, 1])
        a2 = np.arctan2(pl[:, 1], pl[:, 0])
        # back into the beam grid (nearest echo per bin)
        bins = np.full(len(a), np.nan)
        k = np.round((a2 - run["angle_min"]) / run["angle_inc"]).astype(int) % len(a)
        good = np.isfinite(r2)
        for kk, rr in zip(k[good], r2[good]):
            if not (bins[kk] <= rr):
                bins[kk] = rr
        out_t.append(ts)
        out_s.append(bins)
    return np.array(out_t), np.array(out_s, np.float32), frac


def scan_points(run, i, pose6, mount, height, deskew=None):
    """Levelled points of scan i at pose6 (x y z r p yaw of the pose origin); deskew = (frac, turn, pose fn)."""
    r = run["scans"][i]
    L, a = level_scan(r, float(run["angle_min"]), float(run["angle_inc"]), pose6[3], pose6[4], mount,
                      height=height)
    if deskew is not None and len(L):
        frac_all, turn, pose_at = deskew
        k = np.round((a - float(run["angle_min"])) / float(run["angle_inc"])).astype(int) % len(frac_all)
        tp = run["scan_t"][i] + frac_all[k] * turn
        Pi = pose_at(tp)
        # point measured at Pi -> world (VIO frame) -> expressed at the scan pose
        c, s = np.cos(Pi[:, 5] - pose6[5]), np.sin(Pi[:, 5] - pose6[5])
        rot = np.stack([c * L[:, 0] - s * L[:, 1], s * L[:, 0] + c * L[:, 1]], 1)
        dw = Pi[:, :2] - pose6[:2]
        c0, s0 = math.cos(-pose6[5]), math.sin(-pose6[5])
        L = rot + np.stack([c0 * dw[:, 0] - s0 * dw[:, 1], s0 * dw[:, 0] + c0 * dw[:, 1]], 1)
    return L


def load_run(path, a, rng):
    z = np.load(path)
    run = {k: z[k] for k in z.files}
    run["frac"] = None
    if a.emulate_real:
        run["scan_t"], run["scans"], run["frac"] = emulate_real(run, rng, mount=a.mount)
    return run


# ---------------------------------------------------------------- commands


def cmd_map(a):
    rng = np.random.default_rng(1)
    run = load_run(a.run, a, rng)
    Tt, Xt = poses_of(run["truth"])
    Tv, Xv = poses_of(run["vio"])
    Xv = add_drift(Tv, Xv, a.drift_scale, a.drift_yaw, a.drift_rw, seed=11)
    t = run["scan_t"]
    sel = (t > max(Tv[0], Tt[0]) + 0.5) & (t < min(Tv[-1], Tt[-1]))
    idx = np.nonzero(sel)[0]
    PV = interp_pose(t[idx], Tv, Xv)
    PT = interp_pose(t[idx], Tt, Xt)
    z0 = PT[0, 2]
    pose_fn = (lambda tq: interp_pose(tq, Tv, Xv))
    used = []
    if a.poses == "truth":
        poses = PT.copy()
        poses[:, :2] -= PT[0, :2]
        P_map = poses
    else:
        P_map = PV.copy()
    pts = []
    m = None
    fz = Fuser(q_p=a.q_p, q_yaw_deg=a.q_yaw)
    for j, i in enumerate(idx):
        p6 = P_map[j].copy()
        h = (PV[j, 2] - PV[0, 2]) + (z0 if a.height0 is None else a.height0) if a.poses != "truth" else PT[j, 2]
        flying = h > 0.4
        if not flying:
            continue
        L = scan_points(run, i, p6 if a.poses == "truth" else PV[j], a.mount, h,
                        deskew=(run["frac"], 1.0 / 6, pose_fn) if (run["frac"] is not None and a.poses != "truth"
                                                                  and not a.no_deskew) else None)
        if a.poses == "slam":
            vp = PV[j][[0, 1, 5]]
            if m is not None and j % a.every == 0:
                prior = fz.apply(vp) if fz.x is not None else vp
                f = icp(m, L, prior, lam_min=a.lam_min)
                if f is not None and f["inl"] > 0.5:
                    if fz.x is None:
                        fz.init(f["pose"], vp, t[i])
                    else:
                        fz.update(t[i], f, vp)
            pose3 = fz.apply(vp) if fz.x is not None else vp
        else:
            pose3 = p6[[0, 1, 5]]
        W = L @ rot2(pose3[2]).T + pose3[:2]
        pts.append(W)
        used.append((t[i], pose3[0], pose3[1], pose3[2]))
        if a.poses == "slam" and (m is None or len(pts) % 20 == 0):
            m = GridMap.build(np.concatenate(pts, 0), min_hits=1)
    m = GridMap.build(np.concatenate(pts, 0), min_hits=a.min_hits)
    U = np.array(used)
    # tie map frame -> truth frame (scoring only)
    PTu = interp_pose(U[:, 0], Tt, Xt)
    A, B = U[:, 1:3], PTu[:, :2]
    ma, mb = A.mean(0), B.mean(0)
    Hc = (A - ma).T @ (B - mb)
    yaw = math.atan2(Hc[0, 1] - Hc[1, 0], Hc[0, 0] + Hc[1, 1])
    tt = mb - rot2(yaw) @ ma
    res = np.linalg.norm(A @ rot2(yaw).T + tt - B, axis=1)
    m.save(a.out, map_to_truth=np.array([tt[0], tt[1], yaw]), poses=U)
    print("map %s: %d scans (%s poses), %d x %d cells of %.2f m, %d occupied; map poses vs truth after a 2D fit: "
          "median %.3f / max %.3f m" % (a.out, len(U), a.poses, m.nx, m.ny, m.res, int(m.occ.sum()),
                                        np.median(res), res.max()))


def cmd_loc(a):
    rng = np.random.default_rng(2)
    run = load_run(a.run, a, rng)
    m = GridMap.load(a.map)
    mt = m.extra["map_to_truth"]
    Tt, Xt = poses_of(run["truth"])
    Tv, Xv = poses_of(run["vio"])
    Xv = add_drift(Tv, Xv, a.drift_scale, a.drift_yaw, a.drift_rw, seed=22)
    pose_fn = (lambda tq: interp_pose(tq, Tv, Xv))
    t = run["scan_t"]
    idx = np.nonzero((t > max(Tv[0], Tt[0]) + 0.5) & (t < min(Tv[-1], Tt[-1])))[0]
    PV = interp_pose(t[idx], Tv, Xv)
    PT = interp_pose(t[idx], Tt, Xt)
    out_lo, out_hi = (float(x) for x in a.outage.split("-")) if a.outage else (1e18, -1e18)
    fz = Fuser(q_p=a.q_p, q_yaw_deg=a.q_yaw)
    T0 = None  # VIO-only: transform frozen at the first fix
    rows = []
    stats = {"fix": 0, "ok": 0, "rej": 0, "reset": 0, "rank": [], "ms": [], "search_ms": []}
    need_search = True
    import time
    t_first = None
    for j, i in enumerate(idx):
        h = PT[j, 2] if a.height_truth else (PV[j, 2] - PV[0, 2]) + PT[0, 2]
        if PT[j, 2] < 0.4:
            continue
        if t_first is None:
            t_first = t[i]
        vp = PV[j][[0, 1, 5]]
        fix = None
        rel_t = t[i] - t_first
        in_outage = out_lo <= rel_t <= out_hi
        if j % a.every == 0 and not in_outage:
            L = scan_points(run, i, PV[j], a.mount, h,
                            deskew=(run["frac"], 1.0 / 6, pose_fn) if (run["frac"] is not None and not a.no_deskew)
                            else None)
            c0 = time.time()
            prior = fz.apply(vp) if fz.x is not None else (a.init_pose if a.init_pose is not None else vp)
            if need_search:
                sp, _ = search(m, L, prior, xy=a.search_xy, yaw_deg=a.search_yaw)
                prior = sp
                stats["search_ms"].append((time.time() - c0) * 1e3)
            c1 = time.time()
            fix = icp(m, L, prior, lam_min=a.lam_min)
            stats["ms"].append((time.time() - c1) * 1e3)
            if fix is not None and fix["inl"] >= a.min_inl:
                stats["fix"] += 1
                stats["rank"].append(fix["rank"])
                if fz.x is None:
                    fz.init(fix["pose"], vp, t[i])
                    T0 = fz.x.copy()
                    need_search = False
                    r = "init"
                else:
                    r = fz.update(t[i], fix, vp)
                    if r == "reset":
                        fz.x = None
                        need_search = True
                        stats["reset"] += 1
                stats["ok" if r in ("ok", "init") else "rej"] += 1
            else:
                fix = None
        if fz.x is None:
            continue
        fused = fz.apply(vp)
        vio_only = rot2(T0[2]) @ vp[:2] + T0[:2]
        # map -> truth frame
        Rm = rot2(mt[2])
        f_t = Rm @ fused[:2] + mt[:2]
        v_t = Rm @ vio_only + mt[:2]
        fx_t = Rm @ fix["pose"][:2] + mt[:2] if fix is not None else (np.nan, np.nan)
        rows.append((t[i], rel_t, PT[j, 0], PT[j, 1], f_t[0], f_t[1], v_t[0], v_t[1], fx_t[0], fx_t[1],
                     int(in_outage), fix["rank"] if fix is not None else -1))
    R = np.array(rows)
    if len(R) == 0:
        print("loc: no fix found")
        return
    ef = np.hypot(R[:, 4] - R[:, 2], R[:, 5] - R[:, 3])
    ev = np.hypot(R[:, 6] - R[:, 2], R[:, 7] - R[:, 3])
    ex = np.hypot(R[:, 8] - R[:, 2], R[:, 9] - R[:, 3])
    ex = ex[np.isfinite(ex)]
    path = np.hypot(np.diff(PT[:, 0]), np.diff(PT[:, 1])).sum()
    ranks = np.array(stats["rank"])
    msg = ("loc %s on %s%s: %.0f m flown, %d fixes (%d used, %d rejected, %d resets), rank 3 in %.0f %%, ICP %.0f ms median"
           " | fused median %.3f p90 %.3f max %.3f final %.3f m | VIO only median %.3f max %.3f final %.3f m"
           " | raw fix median %.3f p90 %.3f m" % (
               os.path.basename(a.run), os.path.basename(a.map), " (emulated S2 Pro)" if a.emulate_real else "",
               path, stats["fix"], stats["ok"], stats["rej"], stats["reset"],
               100.0 * (ranks == 3).mean() if len(ranks) else 0, np.median(stats["ms"]) if stats["ms"] else 0,
               np.median(ef), np.percentile(ef, 90), ef.max(), ef[-1], np.median(ev), ev.max(), ev[-1],
               np.median(ex) if len(ex) else np.nan, np.percentile(ex, 90) if len(ex) else np.nan))
    if a.outage:
        o = R[:, 10] == 1
        if o.any():
            msg += " | in outage max %.3f m" % ef[o].max()
    print(msg)
    ms, sms = np.array(stats["ms"]), np.array(stats["search_ms"])
    print("timing: ICP median %.1f p90 %.1f max %.1f ms (%d) | search median %.0f max %.0f ms (%d)" % (
        np.median(ms), np.percentile(ms, 90), ms.max(), len(ms),
        np.median(sms) if len(sms) else np.nan, sms.max() if len(sms) else np.nan, len(sms)))
    if a.csv:
        np.savetxt(a.csv, R, delimiter=",", fmt="%.4f",
                   header="t,rel_t,truth_x,truth_y,fused_x,fused_y,vio_x,vio_y,fix_x,fix_y,outage,rank", comments="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("extract")
    e.add_argument("bag")
    e.add_argument("out")
    e.add_argument("--vio-est")
    for name in ("map", "loc"):
        p = sub.add_parser(name)
        p.add_argument("run")
        p.add_argument("out" if name == "map" else "map")
        p.add_argument("--emulate-real", action="store_true")
        p.add_argument("--no-deskew", action="store_true")
        p.add_argument("--mount", type=float, nargs=3, default=[0.0, 0.0, 0.23], help="lidar in the VIO body frame")
        p.add_argument("--drift-scale", type=float, default=0.0)
        p.add_argument("--drift-yaw", type=float, default=0.0, help="deg/min")
        p.add_argument("--drift-rw", type=float, default=0.0, help="m/sqrt(s) position random walk")
        p.add_argument("--q-p", type=float, default=0.05)
        p.add_argument("--q-yaw", type=float, default=0.2)
        p.add_argument("--lam-min", type=float, default=40.0)
        p.add_argument("--every", type=int, default=1, help="use every Nth scan")
    p = sub.choices["map"]
    p.add_argument("--poses", choices=("slam", "vio", "truth"), default="slam")
    p.add_argument("--min-hits", type=int, default=2)
    p.add_argument("--height0", type=float, default=None)
    p = sub.choices["loc"]
    p.add_argument("--search-xy", type=float, default=0.6)
    p.add_argument("--search-yaw", type=float, default=6.0)
    p.add_argument("--min-inl", type=float, default=0.5)
    p.add_argument("--init-pose", type=float, nargs=3, default=None)
    p.add_argument("--height-truth", action="store_true")
    p.add_argument("--outage", help="A-B s after the first fix: no fixes (VIO alone)")
    p.add_argument("--csv")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.bag, a.out, a.vio_est)
    elif a.cmd == "map":
        cmd_map(a)
    elif a.cmd == "loc":
        cmd_loc(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    sys.exit(main())
