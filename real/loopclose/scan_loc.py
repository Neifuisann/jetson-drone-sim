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


def level_scan(ranges, a0, da, roll, pitch, mount, rmin=0.15, rmax=11.5, height=None, floor_clear=0.25):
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


class _NumpyNdimage(object):
    """The two scipy.ndimage calls GridMap.build needs, in numpy, for a computer without scipy (the Jetson).
    distance_transform_edt: exact Euclidean distance + nearest occupied cell, but only out to cap_cells
    (default 20 cells = 1.0 m at 5 cm); further cells get distance 1e3 cells and their own index. ICP gates at
    0.5 m and the search scores with sigma 0.15 m, so nothing reads past ~0.6 m. Found by propagating the
    nearest-occupied index one cell per pass (8 neighbours), keeping the closer source: ~20 vectorised passes.
    uniform_filter (mode constant): box sum from an integral image."""

    def __init__(self, cap_cells=20):
        self.cap = int(cap_cells)

    def distance_transform_edt(self, free, return_indices=True):
        ny, nx = free.shape
        occ = ~free
        yy, xx = np.mgrid[0:ny, 0:nx]
        src_y = np.where(occ, yy, -1).astype(np.int32)
        src_x = np.where(occ, xx, -1).astype(np.int32)
        d2 = np.where(occ, 0.0, np.inf)
        for _ in range(self.cap):
            changed = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    # candidate source = the neighbour's source
                    sy = np.full((ny, nx), -1, np.int32)
                    sx = np.full((ny, nx), -1, np.int32)
                    ys0, ys1 = max(0, -dy), ny - max(0, dy)
                    xs0, xs1 = max(0, -dx), nx - max(0, dx)
                    sy[ys0:ys1, xs0:xs1] = src_y[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
                    sx[ys0:ys1, xs0:xs1] = src_x[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
                    ok = sy >= 0
                    cand = np.where(ok, (yy - sy) ** 2 + (xx - sx) ** 2, np.inf)
                    better = cand < d2
                    if better.any():
                        changed = True
                        d2 = np.where(better, cand, d2)
                        src_y = np.where(better, sy, src_y)
                        src_x = np.where(better, sx, src_x)
            if not changed:
                break
        far = ~np.isfinite(d2)
        d = np.sqrt(np.where(far, 1e6, d2))
        src_y = np.where(far, yy, src_y)
        src_x = np.where(far, xx, src_x)
        return d, (src_y, src_x)

    @staticmethod
    def uniform_filter(f, size, mode="constant"):
        """Mean over a size x size box, zeros outside (scipy's mode='constant', size odd)."""
        r = size // 2
        ny, nx = f.shape
        S = np.zeros((ny + 1, nx + 1), np.float64)
        S[1:, 1:] = np.cumsum(np.cumsum(f, 0), 1)
        y0 = np.clip(np.arange(ny) - r, 0, ny)
        y1 = np.clip(np.arange(ny) + r + 1, 0, ny)
        x0 = np.clip(np.arange(nx) - r, 0, nx)
        x1 = np.clip(np.arange(nx) + r + 1, 0, nx)
        tot = S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]
        return tot / float(size * size)


class _Cv2Ndimage(object):
    """scipy.ndimage stand-in on OpenCV, for the Jetson container (Python 3.6, cv2 4.5.0, no scipy).
    2026-12-12: _NumpyNdimage took 4.9-5.7 s per map build on the Nano with VIO running (log140 scans, 555 x 479
    cells), and --self-map rebuilds every 15 s; this takes ~0.1 s. distanceTransformWithLabels has no precise mode
    with labels, so the nearest occupied cell comes from the 5x5 mask and the distance is then recomputed exactly
    to that cell. uniform_filter is cv2.boxFilter."""

    def __init__(self):
        import cv2
        self.cv2 = cv2

    def distance_transform_edt(self, free, return_indices=True):
        cv2 = self.cv2
        ny, nx = free.shape
        _, lab = cv2.distanceTransformWithLabels(free.astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        occ = ~free
        if not occ.any():
            yy, xx = np.mgrid[0:ny, 0:nx]
            return np.full((ny, nx), 1e3), (yy, xx)
        # DIST_LABEL_PIXEL numbers every zero (occupied) pixel 1.. in row-major order
        oy, ox = np.nonzero(occ)
        ly = np.zeros(lab.max() + 1, np.int64)
        lx = np.zeros(lab.max() + 1, np.int64)
        ly[lab[oy, ox]] = oy
        lx[lab[oy, ox]] = ox
        src_y, src_x = ly[lab], lx[lab]
        yy, xx = np.mgrid[0:ny, 0:nx]
        d = np.sqrt((yy - src_y) ** 2 + (xx - src_x) ** 2)
        return d, (src_y, src_x)

    def uniform_filter(self, f, size, mode="constant"):
        """Mean over a size x size box, zeros outside (= scipy mode='constant'; matches it to 1e-15)."""
        return self.cv2.boxFilter(np.asarray(f, np.float64), -1, (size, size), normalize=True,
                                  borderType=self.cv2.BORDER_CONSTANT)


class GridMap:
    def __init__(self, origin, res, occ, dist, near, normal, linear, cellpt=None):
        self.origin, self.res = np.asarray(origin, float), float(res)
        self.occ, self.dist, self.near = occ, dist, near
        self.cellpt = cellpt  # mean of the hits in each occupied cell (sub-cell accuracy), (ny, nx, 2)
        self.normal, self.linear = normal, linear
        self.ny, self.nx = occ.shape

    @staticmethod
    def ndimage_backend():
        """Load the map backend. Call at startup to move lazy imports out of the first build."""
        try:
            from scipy import ndimage
            return ndimage
        except ImportError:  # the Jetson container has no scipy: OpenCV (4.5 there), else numpy (--self-map)
            try:
                return _Cv2Ndimage()
            except ImportError:
                return _NumpyNdimage()

    @staticmethod
    def build(points, res=0.05, min_hits=2, pad=2.0, normal_r=0.2):
        ndimage = GridMap.ndimage_backend()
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
        denom = np.maximum(n0, 1.0)
        mx, my = sx / denom, sy / denom
        cxx = np.maximum(sxx / denom - mx * mx, 0.0)
        cyy = np.maximum(syy / denom - my * my, 0.0)
        cxy = sxy / denom - mx * my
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
        _thick_wall_tables(m)
        return m

    def lookup(self, P):
        """P (N, 2) world -> valid mask, distance, nearest occupied cell centre (N, 2), its normal, linear."""
        if self.nx == 0 or self.ny == 0 or len(P) == 0:
            n = len(P)
            return (np.zeros(n, dtype=bool), np.full(n, np.inf), np.zeros((n, 2), float),
                    np.zeros((n, 2), self.normal.dtype), np.zeros(n, dtype=bool))
        fin = np.isfinite(P[:, 0]) & np.isfinite(P[:, 1])
        Px = np.where(fin, P[:, 0], self.origin[0])
        Py = np.where(fin, P[:, 1], self.origin[1])
        ix = np.floor((Px - self.origin[0]) / self.res).astype(int)
        iy = np.floor((Py - self.origin[1]) / self.res).astype(int)
        ok = fin & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ixc, iyc = np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)
        d = np.where(ok, self.dist[iyc, ixc], np.inf)
        ny_, nx_ = self.near[0][iyc, ixc], self.near[1][iyc, ixc]
        if self.cellpt is not None:
            q = self.cellpt[ny_, nx_].astype(float)
        else:
            q = np.stack([self.origin[0] + (nx_ + 0.5) * self.res, self.origin[1] + (ny_ + 0.5) * self.res], 1)
        return ok, d, q, self.normal[ny_, nx_], self.linear[ny_, nx_]


def map_rmax(m, fallback_short=7.5, fallback_long=11.5):
    """Return lidar rmax matching GridMap m (saved extra['rmax'], else inferred from nearest-pose occ radius)."""
    if m is None:
        return float(fallback_long)
    extra = getattr(m, "extra", None) or {}
    if "rmax" in extra:
        val = float(np.asarray(extra["rmax"]).ravel()[0])
        if math.isfinite(val) and val > 1.0:
            return val
    oy, ox = np.nonzero(m.occ)
    if len(oy) == 0:
        return float(fallback_long)
    wx = m.origin[0] + (ox + 0.5) * m.res
    wy = m.origin[1] + (oy + 0.5) * m.res
    poses = extra.get("poses")
    if poses is not None and len(poses) > 0:
        step = max(1, len(poses) // 60)
        px = poses[::step, 1]
        py = poses[::step, 2]
        # Nearest pose distance for each occupied cell (works for both hover maps and long corridors)
        d2 = (wx[:, None] - px[None, :]) ** 2 + (wy[:, None] - py[None, :]) ** 2
        r_occ = float(np.sqrt(d2.min(axis=1)).max())
    else:
        r_occ = float(np.hypot(wx - float(wx.mean()), wy - float(wy.mean())).max())
    return float(fallback_short) if r_occ < 8.2 else float(fallback_long)


def _box_sum_2d(A, r):
    """Exact (2r+1)x(2r+1) zero-padded box sum via pure-numpy 2D integral image."""
    h, w = A.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.float64)
    P = np.pad(A.astype(np.float32), ((r + 1, r), (r + 1, r)), mode="constant")
    S = P.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    return (
        S[2 * r + 1:2 * r + 1 + h, 2 * r + 1:2 * r + 1 + w]
        - S[:h, 2 * r + 1:2 * r + 1 + w]
        - S[2 * r + 1:2 * r + 1 + h, :w]
        + S[:h, :w]
    )


def _thick_wall_tables(m):
    """Precompute connected interior ridge-centered cell points q_tab and straight thick-wall mask wall_lin."""
    cached = getattr(m, "_thick_tables", None)
    if cached is not None:
        return cached
    ny, nx = m.ny, m.nx
    if m.cellpt is not None:
        q_tab = m.cellpt.astype(np.float64).copy()
    else:
        yy, xx = np.mgrid[0:ny, 0:nx]
        q_tab = np.stack([m.origin[0] + (xx + 0.5) * m.res, m.origin[1] + (yy + 0.5) * m.res], 2)
    nx_m = m.normal[..., 0].astype(np.float64)
    ny_m = m.normal[..., 1].astype(np.float64)
    has_no = m.occ & (np.hypot(nx_m, ny_m) > 0.5)
    c2 = np.where(has_no, nx_m * nx_m - ny_m * ny_m, 0.0)
    s2 = np.where(has_no, 2.0 * nx_m * ny_m, 0.0)
    nc4 = _box_sum_2d(has_no, 4)
    coh4 = np.hypot(_box_sum_2d(c2, 4), _box_sum_2d(s2, 4)) / np.maximum(nc4, 1.0)
    nc2 = _box_sum_2d(has_no, 2)
    coh2 = np.hypot(_box_sum_2d(c2, 2), _box_sum_2d(s2, 2)) / np.maximum(nc2, 1.0)
    wall_lin = m.linear | (m.occ & (nc4 >= 12) & (coh4 >= 0.85))
    oy, ox = np.nonzero(m.occ)
    if len(oy) > 0:
        nx0, ny0 = nx_m[oy, ox], ny_m[oy, ox]
        has_n = has_no[oy, ox]
        sx = q_tab[oy, ox, 0].copy()
        sy = q_tab[oy, ox, 1].copy()
        cnt = np.ones(len(oy), np.int32)
        sts = {}
        for sgn in (-1, 1):
            act = has_n.copy()
            st = np.zeros(len(oy), np.int32)
            for step in (1, 2, 3):
                ix_s = np.rint(ox + sgn * step * nx0).astype(np.int32)
                iy_s = np.rint(oy + sgn * step * ny0).astype(np.int32)
                inb = act & (ix_s >= 0) & (ix_s < nx) & (iy_s >= 0) & (iy_s < ny)
                ix_c = np.clip(ix_s, 0, nx - 1)
                iy_c = np.clip(iy_s, 0, ny - 1)
                dot = np.abs(nx0 * nx_m[iy_c, ix_c] + ny0 * ny_m[iy_c, ix_c])
                ok_s = inb & m.occ[iy_c, ix_c] & (dot > 0.7)
                sx[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 0]
                sy[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 1]
                cnt[ok_s] += 1
                st[ok_s] += 1
                act = ok_s
            sts[sgn] = st
        int_o = (sts[1] >= 1) & (sts[-1] >= 1) & has_n & (coh2[oy, ox] >= 0.75)
        if np.any(int_o):
            mx = sx[int_o] / cnt[int_o]
            my = sy[int_o] / cnt[int_o]
            proj = (mx - q_tab[oy[int_o], ox[int_o], 0]) * nx0[int_o] + (my - q_tab[oy[int_o], ox[int_o], 1]) * ny0[int_o]
            q_tab[oy[int_o], ox[int_o], 0] += proj * nx0[int_o]
            q_tab[oy[int_o], ox[int_o], 1] += proj * ny0[int_o]
    m._thick_tables = (q_tab, wall_lin)
    return m._thick_tables


# ---------------------------------------------------------------- matching


def score(m, L, pose, sigma=0.1):
    R = rot2(pose[2])
    W = L @ R.T + pose[:2]
    ok, d, _, _, _ = m.lookup(W)
    return float(np.exp(-0.5 * (d[ok] / sigma) ** 2).sum()) / max(len(L), 1)


def _dist_exp_lut(m, sigma):
    cache = getattr(m, "_exp_lut", None)
    if cache is None:
        cache = {}
        m._exp_lut = cache
    key = round(float(sigma), 4)
    if key not in cache:
        cache[key] = np.exp((-0.5 / (key * key)) * (m.dist * m.dist)).astype(np.float32)
    return cache[key]


def _search_vol(m, L, center, xs, ys, yaws, sigma=0.15):
    """Vectorized correlative search volume over (yaws, xs*ys) around center (x, y, yaw)."""
    lut = _dist_exp_lut(m, sigma)
    inv_res = np.float32(1.0 / m.res)
    ox, oy = np.float32(m.origin[0]), np.float32(m.origin[1])
    nx, ny = int(m.nx), int(m.ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    dx = (center[0] + gx.ravel()).astype(np.float32)
    dy = (center[1] + gy.ravel()).astype(np.float32)
    L32 = L.astype(np.float32)
    M = len(dx)
    nyaw = len(yaws)
    vol = np.empty((nyaw, M), dtype=np.float32)
    angs = np.empty(nyaw, dtype=np.float64)
    for ia, dyaw in enumerate(yaws):
        ang = wrap(center[2] + float(dyaw))
        angs[ia] = ang
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        W0 = L32 @ R.T  # (N, 2)
        px = dx[:, None] + W0[None, :, 0]
        py = dy[:, None] + W0[None, :, 1]
        ix = np.floor((px - ox) * inv_res).astype(np.int32)
        iy = np.floor((py - oy) * inv_res).astype(np.int32)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ixc = np.clip(ix, 0, nx - 1)
        iyc = np.clip(iy, 0, ny - 1)
        vol[ia] = np.where(ok, lut[iyc, ixc], np.float32(0.0)).sum(axis=1)
    return vol, dx, dy, angs


def _search_grid(m, L, center, xs, ys, yaws, sigma=0.15):
    """Vectorized correlative grid search over (xs, ys, yaws) around center (x, y, yaw)."""
    vol, dx, dy, angs = _search_vol(m, L, center, xs, ys, yaws, sigma=sigma)
    cands = []
    for ia, ang in enumerate(angs):
        k = int(np.argmax(vol[ia]))
        cands.append((float(vol[ia, k]), float(dx[k]), float(dy[k]), float(ang)))
    cands.sort(key=lambda c: c[0], reverse=True)
    return cands


def search(m, L, prior, xy=0.6, yaw_deg=6.0, step=0.1, yaw_step_deg=1.5):
    if len(L) == 0:
        return np.array(prior, float), 0.0
    if xy > 0.7 or yaw_deg > 7.0:
        step_c = max(0.25, step * 2.5)
        yaw_step_c = max(3.0, yaw_step_deg * 2.0)
        xs_c = np.arange(-xy, xy + 1e-9, step_c)
        ys_c = np.arange(-xy, xy + 1e-9, step_c)
        yaws_c = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_c))
        vol, dx, dy, angs = _search_vol(m, L, prior, xs_c, ys_c, yaws_c, sigma=0.25)
        M = len(dx)
        flat = vol.ravel()
        topk = 20
        cand_n = min(len(flat), max(topk * 25, 250))
        top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        nms_xy = 0.8 * step_c
        nms_y = math.radians(0.8 * yaw_step_c)
        picked = []
        for flat_i in top_idx:
            ia = int(flat_i // M)
            im = int(flat_i % M)
            cx, cy, ca = float(dx[im]), float(dy[im]), float(angs[ia])
            keep = True
            for px_, py_, pa_ in picked:
                if abs(cx - px_) < nms_xy and abs(cy - py_) < nms_xy and abs(wrap(ca - pa_)) < nms_y:
                    keep = False
                    break
            if keep:
                picked.append((cx, cy, ca))
                if len(picked) >= topk:
                    break
        fxy = min(step_c, 0.2)
        fyaw = min(yaw_step_c, yaw_step_deg)
        xs_f = np.arange(-fxy, fxy + 1e-9, step)
        ys_f = np.arange(-fxy, fxy + 1e-9, step)
        yaws_f = np.radians(np.arange(-fyaw, fyaw + 1e-9, yaw_step_deg))
        best, bs = None, -1.0
        for cx, cy, ca in picked:
            vf, dxf, dyf, angsf = _search_vol(m, L, (cx, cy, ca), xs_f, ys_f, yaws_f, sigma=0.15)
            ia, im = np.unravel_index(int(np.argmax(vf)), vf.shape)
            sc = float(vf[ia, im])
            if sc > bs:
                bs = sc
                best = np.array([float(dxf[im]), float(dyf[im]), float(angsf[ia])])
        return best, bs / max(len(L), 1)
    xs = np.arange(-xy, xy + 1e-9, step)
    ys = np.arange(-xy, xy + 1e-9, step)
    yaws = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_deg))
    vol, dx, dy, angs = _search_vol(m, L, prior, xs, ys, yaws, sigma=0.15)
    ia, im = np.unravel_index(int(np.argmax(vol)), vol.shape)
    best = np.array([float(dx[im]), float(dy[im]), float(angs[ia])])
    return best, float(vol[ia, im]) / max(len(L), 1)


def icp(m, L, prior, iters=15, gate=0.5, c=0.1, lam_min=None, sigma_r=0.03, l_char=1.4, min_pts=16):
    """Point-to-line ICP of levelled points L (N, 2) against the map from pose prior (x, y, yaw).
    Parameter step is scaled to pure metres u = [dx, dy, l_char * dyaw] so eigenvalues of Hs are
    dimensionless effective beam counts (fixing the mixed-unit [m, m, rad] bug where lam_min=40
    rejected 98.8% of 42-beam real hall scans and returned None on 2-wall corridors).
    Returns dict(pose, cov 3x3, n, inl, rank, lam, u_perp) or None."""
    if m.nx == 0 or m.ny == 0 or len(L) == 0:
        return None
    L = np.asarray(L, float)
    L = L[np.isfinite(L).all(axis=1)]
    pose = np.array(prior, float)
    if len(L) < min_pts or not np.all(np.isfinite(pose)):
        return None
    q_tab, wall_lin = _thick_wall_tables(m)
    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    dist_m = m.dist
    near0, near1 = m.near[0], m.near[1]
    normal_m = m.normal
    linear_m = m.linear
    Hs = None
    inv_l = 1.0 / float(l_char)
    scale_vec = np.array([1.0, 1.0, inv_l])
    thr = 5.0
    rank = 0
    for _ in range(iters):
        R = rot2(pose[2])
        W = L @ R.T + pose[:2]
        ix = np.floor((W[:, 0] - ox) * inv_res).astype(np.int32)
        iy = np.floor((W[:, 1] - oy) * inv_res).astype(np.int32)
        ok = (ix >= 0) & (ix < nx_m) & (iy >= 0) & (iy < ny_m)
        ixc = np.clip(ix, 0, nx_m - 1)
        iyc = np.clip(iy, 0, ny_m - 1)
        d = np.where(ok, dist_m[iyc, ixc], np.inf)
        use = ok & (d < gate)
        n_use = int(use.sum())
        if n_use < min_pts:
            return None
        iyu, ixu = iyc[use], ixc[use]
        ny_, nx_ = near0[iyu, ixu], near1[iyu, ixu]
        Wu = W[use]
        qu = q_tab[ny_, nx_]
        nu = normal_m[ny_, nx_].astype(np.float64)
        lu = linear_m[ny_, nx_].copy()
        # On thick SLAM walls where m.linear is sparse, detect straight walls via wall_lin and
        # genuinely parallel-wall corridors from matched wall normals so cell discretization cannot fake rank=3.
        n_norm = np.hypot(nu[:, 0], nu[:, 1])
        n_ok = n_norm > 0.5
        lu |= (n_ok & wall_lin[ny_, nx_])
        if int(n_ok.sum()) >= min_pts:
            nn = nu[n_ok] / n_norm[n_ok, None]
            ev_n = np.linalg.eigvalsh(nn.T @ nn)
            if ev_n[1] > 1e-6 and (ev_n[0] / ev_n[1]) < 0.04:
                lu |= n_ok
        # point-to-line on line-like cells, point-to-point elsewhere (accumulated directly into 3x3 Hs, gs)
        dW = Wu - qu
        rel = Wu - pose[:2]
        # Anneal Cauchy width with gate so 4-8 deg initial yaw errors do not starve iter-0 weights
        c_it = max(float(c), 0.4 * gate)
        inv_c2 = 1.0 / (c_it * c_it)
        Hs = np.zeros((3, 3), dtype=np.float64)
        gs = np.zeros(3, dtype=np.float64)
        w_pts = 0.0
        n_lu = int(lu.sum())
        if n_lu:
            nl = nu[lu]
            dWl = dW[lu]
            rell = rel[lu]
            jl2 = (-rell[:, 1] * nl[:, 0] + rell[:, 0] * nl[:, 1]) * inv_l
            rl = nl[:, 0] * dWl[:, 0] + nl[:, 1] * dWl[:, 1]
            wl = 1.0 / (1.0 + rl * rl * inv_c2)
            Jl = np.empty((n_lu, 3), dtype=np.float64)
            Jl[:, 0] = nl[:, 0]
            Jl[:, 1] = nl[:, 1]
            Jl[:, 2] = jl2
            wJl = Jl * wl[:, None]
            Hs += wJl.T @ Jl
            gs += wJl.T @ rl
            w_pts += float(wl.sum())
        pp = ~lu
        n_pp = n_use - n_lu
        if n_pp:
            dWp = dW[pp]
            relp = rel[pp]
            r0 = dWp[:, 0]
            r1 = dWp[:, 1]
            w0 = 1.0 / (1.0 + r0 * r0 * inv_c2)
            w1 = 1.0 / (1.0 + r1 * r1 * inv_c2)
            j0z = -relp[:, 1] * inv_l
            j1z = relp[:, 0] * inv_l
            w0j = w0 * j0z
            w1j = w1 * j1z
            Hs[0, 0] += float(w0.sum())
            Hs[1, 1] += float(w1.sum())
            h02 = float(w0j.sum())
            h12 = float(w1j.sum())
            Hs[0, 2] += h02
            Hs[2, 0] += h02
            Hs[1, 2] += h12
            Hs[2, 1] += h12
            Hs[2, 2] += float(np.dot(w0j, j0z) + np.dot(w1j, j1z))
            gs[0] += float(np.dot(w0, r0))
            gs[1] += float(np.dot(w1, r1))
            gs[2] += float(np.dot(w0j, r0) + np.dot(w1j, r1))
            w_pts += 0.5 * (float(w0.sum()) + float(w1.sum()))
        if lam_min is None:
            thr = max(5.0, 0.10 * w_pts)
        elif n_lu > n_pp:
            thr = min(float(lam_min), max(5.0, 0.08 * w_pts))
        elif len(L) < 120:
            thr = min(float(lam_min), max(5.0, 0.12 * w_pts))
        else:
            thr = float(lam_min)
        lam, V = np.linalg.eigh(Hs)
        step_s = np.zeros(3)
        rank = 0
        for k in range(3):
            if lam[k] >= thr:
                step_s -= V[:, k] * (V[:, k] @ gs) / lam[k]
                rank += 1
        step = np.array([step_s[0], step_s[1], step_s[2] * inv_l])
        pose += step
        pose[2] = wrap(pose[2])
        gate = max(0.2, gate * 0.7)
        if np.hypot(step[0], step[1]) < 1e-3 and abs(step[2]) < 1e-4:
            break
    R = rot2(pose[2])
    W = L @ R.T + pose[:2]
    ix = np.floor((W[:, 0] - ox) * inv_res).astype(np.int32)
    iy = np.floor((W[:, 1] - oy) * inv_res).astype(np.int32)
    ok = (ix >= 0) & (ix < nx_m) & (iy >= 0) & (iy < ny_m)
    ixc = np.clip(ix, 0, nx_m - 1)
    iyc = np.clip(iy, 0, ny_m - 1)
    inl = float((ok & (dist_m[iyc, ixc] < 0.1)).mean())
    lam, V = np.linalg.eigh(Hs)
    rank = int((lam >= thr).sum())
    var_s = np.where(lam >= thr, sigma_r ** 2 * 2.5, 1e4)
    cov_s = (V * var_s) @ V.T
    cov = (cov_s * scale_vec[:, None]) * scale_vec[None, :]
    # Principal constrained 2D horizontal axis (unit normal across walls for rank-2 corridors;
    # reject yaw-unconstrained rank-2 where V[2, 0] dominates the null direction).
    lxy, Vxy = np.linalg.eigh(Hs[:2, :2])
    u_perp = Vxy[:, 1].copy() if (rank == 2 and lxy[1] >= thr and lxy[0] < thr and abs(V[2, 0]) < 0.5) else None
    return {"pose": pose, "cov": cov, "n": n_use, "inl": inl, "rank": rank, "lam": lam,
            "u_perp": u_perp, "lxy": lxy, "thr": thr}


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
    lpos_topics = [x for x in ("/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_local_position") if x in types]
    att_topics = [x for x in ("/fmu/out/vehicle_attitude",) if x in types]
    want = [x for x in (scan_topic, truth_topic, vio_topic) if x in types] + lpos_topics[:1] + att_topics[:1]
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    cls = {}
    for k in list(want):
        try:
            cls[k] = get_message(types[k])
        except Exception:
            want.remove(k)
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    scans, truth, vio, ekf = [], [], [], []
    last_att = None  # (qx, qy, qz, qw) in FLU
    meta = None
    while reader.has_next():
        topic, data, rx_ns = reader.read_next()
        if topic not in cls:
            continue
        m = deserialize_message(data, cls[topic])
        if hasattr(m, "header"):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        else:
            ts = float(getattr(m, "timestamp", 0))
            t = ts * 1e-6 if ts > 1e15 else rx_ns * 1e-9
        if topic == scan_topic:
            scans.append((t, np.array(m.ranges, np.float32)))
            meta = (m.angle_min, m.angle_increment)
        elif topic == truth_topic:
            p, o = m.pose.pose.position, m.pose.pose.orientation
            truth.append((t, p.x, p.y, p.z, o.x, o.y, o.z, o.w))
        elif topic == vio_topic:
            p, o = m.pose.pose.position, m.pose.pose.orientation
            vio.append((t, p.x, p.y, p.z, o.x, o.y, o.z, o.w))
        elif topic in att_topics:
            qw, qx, qy, qz = [float(v) for v in m.q]
            last_att = (qx, -qy, -qz, qw)
        elif topic in lpos_topics and last_att is not None:
            if getattr(m, "xy_valid", True):
                hagl = float(m.dist_bottom) if getattr(m, "dist_bottom_valid", False) else max(0.0, -float(m.z))
                ekf.append((t, float(m.x), -float(m.y), hagl) + last_att)
    if vio_est:
        e = np.loadtxt(vio_est)
        vio = [(r[0], r[5], r[6], r[7], r[1], r[2], r[3], r[4]) for r in e]  # t q(xyzw) p -> t p q
    n = max(len(s[1]) for s in scans)
    S = np.full((len(scans), n), np.nan, np.float32)
    for i, s in enumerate(scans):
        S[i, :len(s[1])] = s[1]
    np.savez_compressed(out, scan_t=np.array([s[0] for s in scans]), scans=S, angle_min=meta[0],
                        angle_inc=meta[1], truth=np.array(truth), vio=np.array(vio), ekf=np.array(ekf))
    print("%s: %d scans, %d truth, %d EKF, %d VIO poses, %.0f s" % (
        out, len(scans), len(truth), len(ekf), len(vio), scans[-1][0] - scans[0][0]))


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
        good = np.isfinite(r)
        ts = t[i] - turn  # the turn that produced these beams started one turn earlier
        bins = np.full(len(a), np.nan)
        if np.any(good):
            tp = ts + frac[good] * turn
            P0 = interp_pose(np.array([t[i]]), Tt, Xt)[0]
            Pi = interp_pose(tp, Tt, Xt)
            # world point seen from P0 (2D, levelled approx), re-expressed from the pose at the point's time
            rg, ag = r[good], a[good]
            pb = np.stack([rg * np.cos(ag) + mount[0], rg * np.sin(ag) + mount[1]], 1)
            pw = pb @ rot2(P0[5]).T + P0[:2]
            rel = pw - Pi[:, :2]
            c, s = np.cos(-Pi[:, 5]), np.sin(-Pi[:, 5])
            pl = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], 1) - mount[:2]
            r2 = np.hypot(pl[:, 0], pl[:, 1])
            a2 = np.arctan2(pl[:, 1], pl[:, 0])
            # back into the beam grid (nearest echo per bin)
            k = np.round((a2 - run["angle_min"]) / run["angle_inc"]).astype(int) % len(a)
            for kk, rr in zip(k, r2):
                if not (bins[kk] <= rr):
                    bins[kk] = rr
        out_t.append(ts)
        out_s.append(bins)
    return np.array(out_t), np.array(out_s, np.float32), frac


def scan_points(run, i, pose6, mount, height, deskew=None, rmax=11.5):
    """Levelled points of scan i at pose6 (x y z r p yaw of the pose origin); deskew = (frac, turn, pose fn)."""
    r = run["scans"][i]
    L, a = level_scan(r, float(run["angle_min"]), float(run["angle_inc"]), pose6[3], pose6[4], mount,
                      rmax=rmax, height=height)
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


def _close_pose_graph(U, L_list, step_kf=15):
    """2D pose-graph loop closure over scan poses U (M, 4: t, x, y, yaw) and levelled scans L_list."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    kf_idx = list(range(0, len(U), step_kf))
    if kf_idx[-1] != len(U) - 1:
        kf_idx.append(len(U) - 1)
    nk = len(kf_idx)
    if nk < 6:
        return U, 0
    X0 = U[kf_idx, 1:4].copy()
    loops = []
    for a_k in range(0, nk - 4, 2):
        ia = kf_idx[a_k]
        # Build local submap around keyframe a_k (+-10 scans)
        sub_pts = []
        for s in range(max(0, ia - 10), min(len(U), ia + 11)):
            sub_pts.append(L_list[s] @ rot2(U[s, 3]).T + U[s, 1:3])
        sub_m = GridMap.build(np.concatenate(sub_pts, 0), min_hits=1)
        for b_k in range(a_k + 4, nk):
            ib = kf_idx[b_k]
            if U[ib, 0] - U[ia, 0] < 12.0:
                continue
            if np.hypot(X0[b_k, 0] - X0[a_k, 0], X0[b_k, 1] - X0[a_k, 1]) > 2.5:
                continue
            Lb = L_list[ib]
            if len(Lb) < 20:
                continue
            f = icp(sub_m, Lb, X0[b_k], min_pts=16)
            if f is not None and f["rank"] == 3 and f["inl"] >= 0.70:
                dp_w = f["pose"][:2] - X0[a_k, :2]
                dp_a = rot2(-X0[a_k, 2]) @ dp_w
                dy = float(wrap(f["pose"][2] - X0[a_k, 2]))
                loops.append((a_k, b_k, dp_a[0], dp_a[1], dy))
    if not loops:
        return U, 0
    odo = []
    for k in range(nk - 1):
        dp_w = X0[k + 1, :2] - X0[k, :2]
        dp_a = rot2(-X0[k, 2]) @ dp_w
        dy = float(wrap(X0[k + 1, 2] - X0[k, 2]))
        dlen = max(float(np.hypot(dp_a[0], dp_a[1])), 0.02)
        odo.append((k, k + 1, dp_a[0], dp_a[1], dy, 0.03 * dlen + 0.01, math.radians(0.2) + 0.02 * abs(dy)))
    edges = odo + [(a_k, b_k, dx, dy_, dth, 0.06, math.radians(1.5)) for (a_k, b_k, dx, dy_, dth) in loops]
    ea = np.array([e[0] for e in edges], int)
    eb = np.array([e[1] for e in edges], int)
    mdx = np.array([e[2] for e in edges])
    mdy = np.array([e[3] for e in edges])
    mdth = np.array([e[4] for e in edges])
    sp = np.array([e[5] for e in edges])
    sth = np.array([e[6] for e in edges])

    def resid(x):
        X = x.reshape(nk, 3)
        d = X[eb, :2] - X[ea, :2]
        c, s = np.cos(X[ea, 2]), np.sin(X[ea, 2])
        rx = (c * d[:, 0] + s * d[:, 1] - mdx) / sp
        ry = (-s * d[:, 0] + c * d[:, 1] - mdy) / sp
        rth = wrap(X[eb, 2] - X[ea, 2] - mdth) / sth
        return np.r_[(X[0] - X0[0]) * 1e3, np.c_[rx, ry, rth].ravel()]

    S = lil_matrix((3 + 3 * len(edges), 3 * nk), dtype=int)
    S[0:3, 0:3] = 1
    for k, (ia, ib) in enumerate(zip(ea, eb)):
        S[3 + 3 * k:6 + 3 * k, 3 * ia:3 * ia + 3] = 1
        S[3 + 3 * k:6 + 3 * k, 3 * ib:3 * ib + 3] = 1
    sol = least_squares(resid, X0.ravel(), jac_sparsity=S, loss="soft_l1", f_scale=3.0, max_nfev=80)
    X_opt = sol.x.reshape(nk, 3)
    # Piece-wise linear interpolation of SE(2) correction across all scans
    U_out = U.copy()
    tk = U[kf_idx, 0]
    dx_k = X_opt[:, 0] - X0[:, 0]
    dy_k = X_opt[:, 1] - X0[:, 1]
    dth_k = np.unwrap(X_opt[:, 2] - X0[:, 2])
    U_out[:, 1] += np.interp(U[:, 0], tk, dx_k)
    U_out[:, 2] += np.interp(U[:, 0], tk, dy_k)
    U_out[:, 3] = wrap(U[:, 3] + np.interp(U[:, 0], tk, dth_k))
    return U_out, len(loops)


def _resolve_ref_and_odom(run, poses_mode="vio"):
    has_truth = len(run.get("truth", [])) > 0
    has_ekf = len(run.get("ekf", [])) > 0
    has_vio = len(run.get("vio", [])) > 0
    if poses_mode == "ekf" or (not has_vio and has_ekf):
        odom_arr = run["ekf"]
    elif has_vio:
        odom_arr = run["vio"]
    elif has_truth:
        odom_arr = run["truth"]
    else:
        raise SystemExit("run has neither VIO, EKF nor truth poses")
    ref_arr = run["truth"] if has_truth else (run["ekf"] if has_ekf else odom_arr)
    return ref_arr, odom_arr, has_truth


def cmd_map(a):
    rng = np.random.default_rng(1)
    run = load_run(a.run, a, rng)
    ref_arr, odom_arr, has_truth = _resolve_ref_and_odom(run, a.poses)
    Tt, Xt = poses_of(ref_arr)
    Tv, Xv = poses_of(odom_arr)
    Xv = add_drift(Tv, Xv, a.drift_scale, a.drift_yaw, a.drift_rw, seed=11)
    t = run["scan_t"]
    sel = (t > max(Tv[0], Tt[0]) + 0.5) & (t < min(Tv[-1], Tt[-1]))
    idx = np.nonzero(sel)[0]
    PV = interp_pose(t[idx], Tv, Xv)
    PT = interp_pose(t[idx], Tt, Xt)
    z0 = PT[0, 2]
    pose_fn = (lambda tq: interp_pose(tq, Tv, Xv))
    used, L_used = [], []
    if a.poses == "truth":
        poses = PT.copy()
        poses[:, :2] -= PT[0, :2]
        P_map = poses
    else:
        P_map = PV.copy()
    pts = []
    m = None
    fz = Fuser(q_p=a.q_p, q_yaw_deg=a.q_yaw)
    rmin = 0.15 if has_truth else 0.35
    for j, i in enumerate(idx):
        p6 = P_map[j].copy()
        if a.poses == "ekf" or not has_truth:
            h = PT[j, 2] if len(run.get("ekf", [])) > 0 else (PV[j, 2] - PV[0, 2]) + (0.0 if a.height0 is None else a.height0)
        else:
            h = (PV[j, 2] - PV[0, 2]) + (z0 if a.height0 is None else a.height0) if a.poses != "truth" else PT[j, 2]
        flying = h > 0.4
        if not flying:
            continue
        L, ang = level_scan(run["scans"][i], float(run["angle_min"]), float(run["angle_inc"]),
                            (p6 if a.poses == "truth" else PV[j])[3], (p6 if a.poses == "truth" else PV[j])[4],
                            a.mount, rmin=rmin, rmax=a.rmax, height=h)
        if run["frac"] is not None and a.poses != "truth" and not a.no_deskew and len(L):
            k = np.round((ang - float(run["angle_min"])) / float(run["angle_inc"])).astype(int) % len(run["frac"])
            tp = run["scan_t"][i] + run["frac"][k] * (1.0 / 6)
            Pi = pose_fn(tp)
            c, s = np.cos(Pi[:, 5] - PV[j, 5]), np.sin(Pi[:, 5] - PV[j, 5])
            rot = np.stack([c * L[:, 0] - s * L[:, 1], s * L[:, 0] + c * L[:, 1]], 1)
            dw = Pi[:, :2] - PV[j, :2]
            c0, s0 = math.cos(-PV[j, 5]), math.sin(-PV[j, 5])
            L = rot + np.stack([c0 * dw[:, 0] - s0 * dw[:, 1], s0 * dw[:, 0] + c0 * dw[:, 1]], 1)
        if len(L) < 12:
            continue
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
        L_used.append(L)
        used.append((t[i], pose3[0], pose3[1], pose3[2]))
        if a.poses == "slam" and (m is None or len(pts) % 20 == 0):
            m = GridMap.build(np.concatenate(pts, 0), min_hits=1)
    U = np.array(used)
    n_loops = 0
    if a.close_loop and len(U) >= 30:
        U, n_loops = _close_pose_graph(U, L_used)
        if n_loops > 0:
            pts = [L_used[k] @ rot2(U[k, 3]).T + U[k, 1:3] for k in range(len(U))]
    m = GridMap.build(np.concatenate(pts, 0), min_hits=a.min_hits)
    # tie map frame -> truth/EKF frame (scoring only)
    PTu = interp_pose(U[:, 0], Tt, Xt)
    A, B = U[:, 1:3], PTu[:, :2]
    ma, mb = A.mean(0), B.mean(0)
    Hc = (A - ma).T @ (B - mb)
    yaw = math.atan2(Hc[0, 1] - Hc[1, 0], Hc[0, 0] + Hc[1, 1])
    tt = mb - rot2(yaw) @ ma
    res = np.linalg.norm(A @ rot2(yaw).T + tt - B, axis=1)
    m.save(a.out, map_to_truth=np.array([tt[0], tt[1], yaw]), poses=U, rmax=np.array(a.rmax, float))
    print("map %s: %d scans (%s poses, %d loop edges, rmax %.1f m), %d x %d cells of %.2f m, %d occupied; poses vs %s after 2D fit: "
          "median %.3f / max %.3f m" % (a.out, len(U), a.poses, n_loops, a.rmax, m.nx, m.ny, m.res, int(m.occ.sum()),
                                        "truth" if has_truth else "EKF", np.median(res), res.max()))


def cmd_loc(a):
    rng = np.random.default_rng(2)
    run = load_run(a.run, a, rng)
    m = GridMap.load(a.map)
    rmax = a.rmax if a.rmax is not None else map_rmax(m)
    mt = m.extra.get("map_to_truth", np.zeros(3))
    ref_arr, odom_arr, has_truth = _resolve_ref_and_odom(run, "ekf" if a.use_ekf else "vio")
    Tt, Xt = poses_of(ref_arr)
    Tv, Xv = poses_of(odom_arr)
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
                            else None, rmax=rmax)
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
    p.add_argument("--poses", choices=("slam", "vio", "ekf", "truth"), default="slam")
    p.add_argument("--min-hits", type=int, default=2)
    p.add_argument("--height0", type=float, default=None)
    p.add_argument("--rmax", type=float, default=11.5, help="m, max lidar range included in map (S2 Pro up to 12 m)")
    p.add_argument("--close-loop", action="store_true", help="refine map poses with 2D pose-graph loop closure")
    p = sub.choices["loc"]
    p.add_argument("--use-ekf", action="store_true", help="use PX4 EKF odometry instead of VIO")
    p.add_argument("--rmax", type=float, default=None, help="m, max lidar range (default: match map's rmax)")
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
