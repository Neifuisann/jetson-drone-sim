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
  match        point-to-line ICP (Gauss-Newton on x, y, yaw), dual-mode Cauchy (0.1 m, wide capture basin)
               or annealed Geman-McClure (kernel="gm", k=0.085 m for bystander immunity on locked tracking),
               gate 0.5 -> 0.2 m, with Zhang (ICRA 2016) prior-anchored solution remapping on degenerate axes.
               A long straight corridor does not constrain motion along it: the 3x3 information matrix
               is split into eigen-directions and only those with eigenvalue >= --lam-min are corrected;
               the fix's covariance is near-infinite along the others (VIO carries that axis).
               --search (0.6 m, 6 deg) runs a correlative grid search first (exact Cartographer-style
               vectorized BnBPyramid branch-and-bound for wide searches >= 1.2 m or >= 15 deg).
               Also provides BnBPyramidU8 (uint8 4-10x RAM-cut pyramid) and opt-in SubmapAutoMap
               (Cartographer two-active-submap overlap, spatial-novelty spawn guard >= 4.5 m or
               inl < 0.65, hit/miss bystander carving, lc.solve_pose_graph_4dof PCM+GNC-TLS,
               atomic .npz save/reload, and 360-deg global relocalization).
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
from collections import deque
import math
import os
import sys
import time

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
        occ = ~free
        if not occ.any():
            yy, xx = np.mgrid[0:ny, 0:nx]
            return np.full((ny, nx), 1e3, dtype=np.float32), (yy.astype(np.int32), xx.astype(np.int32))
        _, lab = cv2.distanceTransformWithLabels(free.astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        # DIST_LABEL_PIXEL numbers every zero (occupied) pixel 1.. in row-major order
        oy, ox = np.nonzero(occ)
        lmax = int(lab.max())
        ly = np.zeros(lmax + 1, np.int32)
        lx = np.zeros(lmax + 1, np.int32)
        ly[lab[oy, ox]] = oy
        lx[lab[oy, ox]] = ox
        src_y, src_x = ly[lab], lx[lab]
        dy = np.arange(ny, dtype=np.float64)[:, None] - src_y
        dx = np.arange(nx, dtype=np.float64)[None, :] - src_x
        d = np.sqrt(dy * dy + dx * dx)
        return d, (src_y, src_x)

    def uniform_filter(self, f, size, mode="constant"):
        """Mean over a size x size box, zeros outside (= scipy mode='constant'; matches it to 1e-15)."""
        return self.cv2.boxFilter(np.asarray(f, np.float64), -1, (size, size), normalize=True,
                                  borderType=self.cv2.BORDER_CONSTANT)


def _get_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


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
        if _get_cv2() is not None:
            return _Cv2Ndimage()
        try:
            from scipy import ndimage
            return ndimage
        except ImportError:  # the Jetson container has no scipy: OpenCV (4.5 there), else numpy (--self-map)
            return _NumpyNdimage()

    @staticmethod
    def build(points, res=0.05, min_hits=2, pad=2.0, normal_r=0.2):
        res = float(res)
        if not math.isfinite(res) or res <= 0.0:
            raise ValueError("GridMap.build requires res > 0")
        points = np.asarray(points, float)
        if points.ndim == 2 and points.shape[1] >= 2:
            points = points[np.isfinite(points[:, 0]) & np.isfinite(points[:, 1]), :2]
        else:
            points = np.zeros((0, 2), dtype=float)
        if len(points) == 0:
            z0 = np.zeros((0, 0), bool)
            return GridMap(np.zeros(2), res, z0, np.zeros((0, 0), np.float32),
                           np.zeros((2, 0, 0), np.int32), np.zeros((0, 0, 2), np.float32),
                           z0, np.zeros((0, 0, 2), np.float32))
        pad = max(float(pad), res)
        lo = points.min(0) - pad
        hi = points.max(0) + pad
        nx, ny = int(math.ceil((hi[0] - lo[0]) / res)), int(math.ceil((hi[1] - lo[1]) / res))
        ix = np.clip(((points[:, 0] - lo[0]) / res).astype(np.intp), 0, nx - 1)
        iy = np.clip(((points[:, 1] - lo[1]) / res).astype(np.intp), 0, ny - 1)
        flat = iy * nx + ix
        ncell = ny * nx
        cnt = np.bincount(flat, minlength=ncell).astype(np.int32).reshape(ny, nx)
        occ = cnt >= min_hits
        sx_p = np.bincount(flat, weights=points[:, 0], minlength=ncell).reshape(ny, nx)
        sy_p = np.bincount(flat, weights=points[:, 1], minlength=ncell).reshape(ny, nx)
        inv_cnt = 1.0 / np.maximum(cnt, 1)
        cellpt = np.empty((ny, nx, 2), dtype=np.float32)
        cellpt[..., 0] = (sx_p * inv_cnt).astype(np.float32)
        cellpt[..., 1] = (sy_p * inv_cnt).astype(np.float32)
        if not occ.any():
            niy, nix = np.mgrid[0:ny, 0:nx]
            dist = np.full((ny, nx), 1e3 * res, dtype=np.float32)
            near = np.stack([niy, nix], 0).astype(np.int32)
            normal = np.zeros((ny, nx, 2), np.float32)
            linear = np.zeros((ny, nx), dtype=bool)
            return GridMap(lo, res, occ, dist, near, normal, linear, cellpt)

        # Prefer OpenCV EDT + float32 boxFilter (present on both laptop and Jetson Nano, ~4.5x faster
        # than scipy.ndimage + full-grid float64 PCA, identical ICP results to 0.0000 mm).
        cv2 = _get_cv2()
        oy, ox = np.nonzero(occ)
        k = max(1, 2 * int(round(normal_r / res)) + 1)
        if cv2 is not None:
            _, lab = cv2.distanceTransformWithLabels((~occ).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
            lmax = int(lab.max())
            ly = np.zeros(lmax + 1, np.int32)
            lx = np.zeros(lmax + 1, np.int32)
            ly[lab[oy, ox]] = oy
            lx[lab[oy, ox]] = ox
            niy = ly[lab]
            nix = lx[lab]
            dy_e = np.arange(ny, dtype=np.float32)[:, None] - niy.astype(np.float32)
            dx_e = np.arange(nx, dtype=np.float32)[None, :] - nix.astype(np.float32)
            dist = (np.sqrt(dy_e * dy_e + dx_e * dx_e) * np.float32(res)).astype(np.float32)
            near = np.stack([niy, nix], 0)
            # Centered float32 box-filtered moments, then exact float64 PCA only on occupied cells
            o = occ.astype(np.float32)
            xc = (np.arange(nx, dtype=np.float32) - np.float32(0.5 * nx))[None, :]
            yc = (np.arange(ny, dtype=np.float32) - np.float32(0.5 * ny))[:, None]
            ox_, oy_ = o * xc, o * yc

            def _box(arr):
                return cv2.boxFilter(arr, cv2.CV_32F, (k, k), normalize=False,
                                     borderType=cv2.BORDER_CONSTANT)

            n0_o = _box(o)[oy, ox].astype(np.float64)
            sx_o = _box(ox_)[oy, ox].astype(np.float64)
            sy_o = _box(oy_)[oy, ox].astype(np.float64)
            sxx_o = _box(ox_ * xc)[oy, ox].astype(np.float64)
            syy_o = _box(oy_ * yc)[oy, ox].astype(np.float64)
            sxy_o = _box(ox_ * yc)[oy, ox].astype(np.float64)
        else:
            try:
                from scipy import ndimage
            except ImportError:
                ndimage = _NumpyNdimage()
            dist_c, (niy, nix) = ndimage.distance_transform_edt(~occ, return_indices=True)
            dist = (dist_c * res).astype(np.float32)
            near = np.stack([niy, nix], 0).astype(np.int32)
            o = occ.astype(np.float64)
            xc = (np.arange(nx, dtype=np.float64) - 0.5 * nx)[None, :]
            yc = (np.arange(ny, dtype=np.float64) - 0.5 * ny)[:, None]
            ox_, oy_ = o * xc, o * yc
            kk = float(k * k)

            def _box(arr):
                return ndimage.uniform_filter(arr, size=k, mode="constant") * kk

            n0_o = _box(o)[oy, ox]
            sx_o = _box(ox_)[oy, ox]
            sy_o = _box(oy_)[oy, ox]
            sxx_o = _box(ox_ * xc)[oy, ox]
            syy_o = _box(oy_ * yc)[oy, ox]
            sxy_o = _box(ox_ * yc)[oy, ox]

        denom = np.maximum(n0_o, 1.0)
        mx, my = sx_o / denom, sy_o / denom
        cxx = np.maximum(sxx_o / denom - mx * mx, 0.0)
        cyy = np.maximum(syy_o / denom - my * my, 0.0)
        cxy = sxy_o / denom - mx * my
        tr, det = cxx + cyy, cxx * cyy - cxy * cxy
        disc = np.sqrt(np.maximum(tr * tr * 0.25 - det, 0.0))
        l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc  # l1 >= l2
        # eigenvector of the larger eigenvalue = line direction; normal is perpendicular to it
        dx_, dy_ = cxy, l1 - cxx
        bad = np.hypot(dx_, dy_) < 1e-9
        dx_ = np.where(bad, l1 - cyy, dx_)
        dy_ = np.where(bad, cxy, dy_)
        nn = np.nan_to_num(np.hypot(dx_, dy_)) + 1e-12
        dx_, dy_ = np.nan_to_num(dx_), np.nan_to_num(dy_)
        normal = np.zeros((ny, nx, 2), np.float32)
        normal[oy, ox, 0] = (-dy_ / nn).astype(np.float32)
        normal[oy, ox, 1] = (dx_ / nn).astype(np.float32)
        linear = np.zeros((ny, nx), dtype=bool)
        linear[oy, ox] = (n0_o >= 3.0) & (l2 < 0.15 * l1)
        return GridMap(lo, res, occ, dist, near, normal, linear, cellpt)

    def save(self, path, **extra):
        np.savez_compressed(path, origin=self.origin, res=self.res, occ=self.occ, dist=self.dist, near=self.near,
                            normal=self.normal, linear=self.linear, cellpt=self.cellpt, **extra)

    @staticmethod
    def load(path, precompute_tables=True):
        with np.load(path) as z:
            cellpt = z["cellpt"] if "cellpt" in z.files else None
            m = GridMap(z["origin"], float(z["res"]), z["occ"], z["dist"], z["near"], z["normal"], z["linear"], cellpt)
            m.extra = {k: z[k] for k in z.files
                       if k not in ("origin", "res", "occ", "dist", "near", "normal", "linear", "cellpt")}
        if precompute_tables:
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
    ny, nx = int(m.ny), int(m.nx)
    if ny == 0 or nx == 0:
        m._thick_tables = (np.zeros((ny, nx, 2), dtype=np.float64), np.zeros((ny, nx), dtype=bool))
        return m._thick_tables
    if m.cellpt is not None:
        q_tab = m.cellpt.astype(np.float64).copy()
    else:
        yy, xx = np.mgrid[0:ny, 0:nx]
        q_tab = np.stack([m.origin[0] + (xx + 0.5) * m.res, m.origin[1] + (yy + 0.5) * m.res], 2)
    oy, ox = np.nonzero(m.occ)
    if len(oy) == 0:
        m._thick_tables = (q_tab, m.linear.copy())
        return m._thick_tables
    nx_m = m.normal[..., 0].astype(np.float32)
    ny_m = m.normal[..., 1].astype(np.float32)
    has_no = m.occ & (np.hypot(nx_m, ny_m) > 0.5)
    h_f = has_no.astype(np.float32)
    c2 = np.where(has_no, nx_m * nx_m - ny_m * ny_m, np.float32(0.0))
    s2 = np.where(has_no, np.float32(2.0) * nx_m * ny_m, np.float32(0.0))
    cv2 = _get_cv2()
    if cv2 is not None:
        nc4 = cv2.boxFilter(h_f, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        c2_4 = cv2.boxFilter(c2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        s2_4 = cv2.boxFilter(s2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        nc2 = cv2.boxFilter(h_f, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        c2_2 = cv2.boxFilter(c2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        s2_2 = cv2.boxFilter(s2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
    else:
        nc4 = _box_sum_2d(has_no, 4)
        c2_4 = _box_sum_2d(c2, 4)
        s2_4 = _box_sum_2d(s2, 4)
        nc2 = _box_sum_2d(has_no, 2)
        c2_2 = _box_sum_2d(c2, 2)
        s2_2 = _box_sum_2d(s2, 2)
    nc4_o = nc4[oy, ox]
    coh4_o = np.hypot(c2_4[oy, ox], s2_4[oy, ox]) / np.maximum(nc4_o, 1.0)
    nc2_o = nc2[oy, ox]
    coh2_o = np.hypot(c2_2[oy, ox], s2_2[oy, ox]) / np.maximum(nc2_o, 1.0)
    wall_lin = m.linear.copy()
    wall_lin[oy, ox] |= (nc4_o >= 12) & (coh4_o >= 0.85)
    nx0 = nx_m[oy, ox].astype(np.float64)
    ny0 = ny_m[oy, ox].astype(np.float64)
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
    int_o = (sts[1] >= 1) & (sts[-1] >= 1) & has_n & (coh2_o >= 0.75)
    if np.any(int_o):
        mx = sx[int_o] / cnt[int_o]
        my = sy[int_o] / cnt[int_o]
        proj = (mx - q_tab[oy[int_o], ox[int_o], 0]) * nx0[int_o] + (my - q_tab[oy[int_o], ox[int_o], 1]) * ny0[int_o]
        q_tab[oy[int_o], ox[int_o], 0] += proj * nx0[int_o]
        q_tab[oy[int_o], ox[int_o], 1] += proj * ny0[int_o]
    m._thick_tables = (q_tab, wall_lin)
    if hasattr(m, "_icp_cache"):
        delattr(m, "_icp_cache")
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
    sig = float(sigma)
    if not math.isfinite(sig) or abs(sig) < 1e-4:
        sig = 1e-4
    key = round(abs(sig), 4)
    if key not in cache:
        cache[key] = np.exp((-0.5 / (key * key)) * (m.dist * m.dist)).astype(np.float32)
    return cache[key]


def _search_lut_padded(m, sigma, min_pad):
    """Return cached zero-padded flat LUT (lut_flat, P, S, ny, nx) with border P >= min_pad."""
    cache = getattr(m, "_exp_lut_pad", None)
    if cache is None:
        cache = {}
        m._exp_lut_pad = cache
    sig = float(sigma)
    if not math.isfinite(sig) or abs(sig) < 1e-4:
        sig = 1e-4
    key = round(abs(sig), 4)
    entry = cache.get(key)
    if entry is not None and entry[1] >= min_pad:
        return entry
    lut = _dist_exp_lut(m, key)
    ny, nx = lut.shape
    P = int(max(64, min_pad))
    S = nx + 2 * P
    buf = np.zeros((ny + 2 * P, S), dtype=np.float32)
    buf[P:P + ny, P:P + nx] = lut
    entry = (buf.ravel(), P, S, ny, nx)
    cache[key] = entry
    return entry


def _search_vol(m, L, center, xs, ys, yaws, sigma=0.15):
    """Vectorized correlative search volume over (yaws, xs*ys) around center (x, y, yaw).
    Uses batched 1D zero-padded LUT indexing when xs/ys align with integer map cells (~4-5x faster,
    0.0000 mm difference), with an exact float fallback for fractional steps or extreme search radii."""
    nx, ny = int(m.nx), int(m.ny)
    L_arr = np.asarray(L, dtype=np.float32)
    if L_arr.ndim == 2 and L_arr.shape[1] >= 2:
        fin_l = np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
        L32 = L_arr[fin_l, :2] if not fin_l.all() else L_arr[:, :2]
    else:
        L32 = np.zeros((0, 2), dtype=np.float32)
    if (nx <= 0 or ny <= 0 or m.res <= 0.0 or len(L32) == 0 or len(xs) == 0 or len(ys) == 0 or len(yaws) == 0
            or not all(math.isfinite(float(c)) for c in center[:3])):
        return (np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float64))
    xs_f = np.asarray(xs, dtype=np.float64)
    ys_f = np.asarray(ys, dtype=np.float64)
    yaws_f = np.asarray(yaws, dtype=np.float64)
    inv_res = 1.0 / float(m.res)
    cx, cy, cyaw = float(center[0]), float(center[1]), float(center[2])
    ox, oy = float(m.origin[0]), float(m.origin[1])
    dx = (cx + np.repeat(xs_f, len(ys_f))).astype(np.float32)
    dy = (cy + np.tile(ys_f, len(xs_f))).astype(np.float32)
    angs = (cyaw + yaws_f + math.pi) % (2.0 * math.pi) - math.pi

    # Fast integer-cell 1D padded LUT path (exact whenever xs, ys are multiples of m.res)
    rx_f = xs_f * inv_res
    ry_f = ys_f * inv_res
    rx = np.rint(rx_f).astype(np.int32)
    ry = np.rint(ry_f).astype(np.int32)
    max_rx = int(np.max(np.abs(rx)))
    max_ry = int(np.max(np.abs(ry)))
    need_pad = max(64, 2 * max(max_rx, max_ry) + 4)
    if (need_pad <= 512
            and float(np.max(np.abs(rx_f - rx))) < 1e-3
            and float(np.max(np.abs(ry_f - ry))) < 1e-3):
        lut_flat, P, S, _, _ = _search_lut_padded(m, sigma, need_pad)
        grid_off = (ry[None, :] * S + rx[:, None]).ravel().astype(np.int32)
        cs = np.cos(angs).astype(np.float32)
        sn = np.sin(angs).astype(np.float32)
        Lx, Ly = L32[:, 0], L32[:, 1]
        inv_res32 = np.float32(inv_res)
        Wx = cs[:, None] * Lx[None, :] - sn[:, None] * Ly[None, :] + np.float32(cx - ox)
        Wy = sn[:, None] * Lx[None, :] + cs[:, None] * Ly[None, :] + np.float32(cy - oy)
        fx0 = np.floor(Wx * inv_res32)
        fy0 = np.floor(Wy * inv_res32)
        inb = (np.isfinite(fx0) & np.isfinite(fy0)
               & (fx0 >= -max_rx) & (fx0 <= nx + max_rx - 1)
               & (fy0 >= -max_ry) & (fy0 <= ny + max_ry - 1))
        ix0 = np.where(inb, fx0, 0).astype(np.int32)
        iy0 = np.where(inb, fy0, 0).astype(np.int32)
        # Out-of-bounds beams point at (row=max_ry, col=max_rx) inside the zero border (< P)
        base = np.where(inb, (iy0 + P) * S + (ix0 + P), max_ry * S + max_rx).astype(np.int32)
        A, N = base.shape
        M = len(grid_off)
        if A * M * N <= 260000:
            vol = lut_flat[base[:, None, :] + grid_off[None, :, None]].sum(axis=2)
        else:
            vol = np.empty((A, M), dtype=np.float32)
            for ia in range(A):
                vol[ia] = lut_flat[grid_off[:, None] + base[ia][None, :]].sum(axis=1)
        return vol, dx, dy, angs

    # Exact float fallback for non-integer cell steps or huge search radii
    lut = _dist_exp_lut(m, sigma)
    inv_res32 = np.float32(inv_res)
    ox32, oy32 = np.float32(ox), np.float32(oy)
    M = len(dx)
    nyaw = len(angs)
    vol = np.empty((nyaw, M), dtype=np.float32)
    for ia in range(nyaw):
        ang = float(angs[ia])
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        W0 = L32 @ R.T  # (N, 2)
        px = dx[:, None] + W0[None, :, 0]
        py = dy[:, None] + W0[None, :, 1]
        fx = np.floor((px - ox32) * inv_res32)
        fy = np.floor((py - oy32) * inv_res32)
        ok = np.isfinite(fx) & np.isfinite(fy) & (fx >= 0) & (fx < nx) & (fy >= 0) & (fy < ny)
        ixc = np.where(ok, fx, 0).astype(np.int32)
        iyc = np.where(ok, fy, 0).astype(np.int32)
        vol[ia] = np.where(ok, lut[iyc, ixc], np.float32(0.0)).sum(axis=1)
    return vol, dx, dy, angs


def _search_grid(m, L, center, xs, ys, yaws, sigma=0.15):
    """Vectorized correlative grid search over (xs, ys, yaws) around center (x, y, yaw)."""
    vol, dx, dy, angs = _search_vol(m, L, center, xs, ys, yaws, sigma=sigma)
    if vol.size == 0:
        return []
    cands = []
    for ia, ang in enumerate(angs):
        k = int(np.argmax(vol[ia]))
        cands.append((float(vol[ia, k]), float(dx[k]), float(dy[k]), float(ang)))
    cands.sort(key=lambda c: c[0], reverse=True)
    return cands


class BnBPyramid(object):
    """Cartographer-style PrecomputationGrid2D max-pooled pyramid via O(H*N) dyadic max-doubling (Python 3.6.9)."""

    def __init__(self, m, sigma=0.20, max_depth=5):
        t0 = time.time()
        self.origin = np.asarray(m.origin, dtype=np.float64)
        res_f = float(m.res)
        self.res = res_f if (math.isfinite(res_f) and res_f > 0.0) else 0.0
        self.inv_res = (1.0 / self.res) if self.res > 0.0 else 0.0
        self.nx = int(m.nx)
        self.ny = int(m.ny)
        sig_f = float(sigma)
        self.sigma = max(sig_f, 1e-6) if (math.isfinite(sig_f) and sig_f > 0.0) else 0.20
        self.max_depth = max(0, min(8, int(max_depth)))
        self.pad = 1 << self.max_depth
        self.ny_p = self.ny + 2 * self.pad
        self.nx_p = self.nx + 2 * self.pad
        self.oob_idx = self.ny_p * self.nx_p
        self.score_scale = 1.0

        if self.nx <= 0 or self.ny <= 0 or self.res <= 0.0 or not np.all(np.isfinite(self.origin)):
            self.levels_flat = [np.zeros(1, dtype=np.float32) for _ in range(self.max_depth + 1)]
            self.oob_idx = 0
            self.build_ms = (time.time() - t0) * 1e3
            self.ram_kb = sum(a.nbytes for a in self.levels_flat) / 1024.0
            return

        d32 = m.dist.astype(np.float32)
        inv_s = np.float32(1.0 / self.sigma)
        base = np.where(np.isfinite(d32), np.exp(np.float32(-0.5) * (d32 * inv_s) ** 2),
                        np.float32(0.0)).astype(np.float32)
        g_pad = np.zeros((self.ny_p, self.nx_p), dtype=np.float32)
        g_pad[self.pad:self.pad + self.ny, self.pad:self.pad + self.nx] = base

        self.levels_flat = []
        cur = g_pad
        for h in range(self.max_depth + 1):
            flat = np.empty(self.oob_idx + 1, dtype=np.float32)
            flat[:-1] = cur.ravel()
            flat[-1] = 0.0
            self.levels_flat.append(flat)
            if h < self.max_depth:
                step = 1 << h
                tmp = cur.copy()
                tmp[:, :-step] = np.maximum(cur[:, :-step], cur[:, step:])
                nxt = tmp.copy()
                nxt[:-step, :] = np.maximum(tmp[:-step, :], tmp[step:, :])
                cur = nxt
        self.build_ms = (time.time() - t0) * 1e3
        self.ram_kb = sum(a.nbytes for a in self.levels_flat) / 1024.0


def bnb_pyramid(m, sigma=0.20, max_depth=5):
    """Lazily build and cache a BnBPyramid on GridMap `m` keyed by (sigma, max_depth)."""
    sig_f = float(sigma)
    sig_clean = max(sig_f, 1e-6) if (math.isfinite(sig_f) and sig_f > 0.0) else 0.20
    md_clean = max(0, min(8, int(max_depth)))
    key = (round(sig_clean, 4), md_clean)
    cache = getattr(m, "_bnb_pyrs", None)
    if cache is None:
        cache = {}
        m._bnb_pyrs = cache
    pyr = cache.get(key)
    if pyr is None:
        pyr = BnBPyramid(m, sigma=sig_clean, max_depth=md_clean)
        cache[key] = pyr
    return pyr


def _bnb_precompute_scans(pyr, L, angs):
    Lx = np.ascontiguousarray(L[:, 0], dtype=np.float64)
    Ly = np.ascontiguousarray(L[:, 1], dtype=np.float64)
    ca = np.cos(angs)[:, None]
    sa = np.sin(angs)[:, None]
    rx = ca * Lx[None, :] - sa * Ly[None, :]
    ry = sa * Lx[None, :] + ca * Ly[None, :]
    fx = np.floor(rx * pyr.inv_res)
    fy = np.floor(ry * pyr.inv_res)
    lim = float(max(pyr.nx_p, pyr.ny_p) + 1000000)
    ok_x = np.isfinite(fx) & (fx >= -lim) & (fx <= lim)
    ok_y = np.isfinite(fy) & (fy >= -lim) & (fy <= lim)
    ix = np.where(ok_x, fx, -lim).astype(np.int32)
    iy = np.where(ok_y, fy, -lim).astype(np.int32)
    return ix, iy


def _bnb_score_nodes(pyr, h, ix_pts, iy_pts, ia_arr, bx_arr, by_arr):
    px = ix_pts[ia_arr] + bx_arr[:, None]
    py = iy_pts[ia_arr] + by_arr[:, None]
    ok = (px >= 0) & (px < pyr.nx_p) & (py >= 0) & (py < pyr.ny_p)
    flat_idx = np.where(ok, py * pyr.nx_p + px, pyr.oob_idx)
    vals = pyr.levels_flat[h][flat_idx]
    if vals.dtype == np.uint8:
        return vals.sum(axis=1, dtype=np.int64)
    return vals.sum(axis=1)


def bnb_search_batched(pyr, L, prior, xy=2.4, yaw_deg=180.0, ang_step_deg=None,
                       h_leaf=1, h_root=None, min_score_frac=0.35, k_probe=16,
                       return_topk=0, topk_margin=0.88, nms_xy=0.45, nms_yaw_deg=15.0):
    """Exact Vectorized Frontier Branch-and-Bound 2D Correlative Scan Matcher (Python 3.6.9).
    Supports both float32 BnBPyramid (scale 1.0) and uint8 BnBPyramidU8 (scale 255.0).
    When return_topk == 0 (default): 100% mathematically exact global optimum vs exhaustive search.
    When return_topk > 0: retains a topk_margin band around the incumbent lower bound to also
    return up to `return_topk` NMS-separated diverse peaks in `topk_poses` for symmetric rooms."""
    t0 = time.time()
    try:
        xy_f = float(xy)
        yaw_f = float(yaw_deg)
        min_sf = float(min_score_frac)
        tkm_f = float(topk_margin)
        nxy_f = float(nms_xy)
        nyw_f = float(nms_yaw_deg)
    except (TypeError, ValueError):
        return None
    if (pyr is None or pyr.nx <= 0 or pyr.ny <= 0 or not math.isfinite(pyr.res) or pyr.res <= 0.0
            or not np.all(np.isfinite(pyr.origin))
            or not (math.isfinite(xy_f) and xy_f >= 0.0 and math.isfinite(yaw_f) and yaw_f >= 0.0)
            or not (math.isfinite(min_sf) and math.isfinite(tkm_f) and math.isfinite(nxy_f) and math.isfinite(nyw_f))
            or not np.all(np.isfinite(prior))):
        return None
    levels_flat = getattr(pyr, "levels_flat", None)
    if not levels_flat or len(levels_flat) <= pyr.max_depth:
        return None
    pyr_scale = float(getattr(pyr, "score_scale",
                              255.0 if levels_flat[0].dtype == np.uint8 else 1.0))
    if not math.isfinite(pyr_scale) or pyr_scale <= 0.0:
        return None
    L_arr = np.asarray(L, dtype=np.float64)
    if L_arr.ndim != 2 or L_arr.shape[1] < 2:
        return None
    fin = (np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
           & (np.abs(L_arr[:, 0]) < 1e100) & (np.abs(L_arr[:, 1]) < 1e100))
    if not fin.all():
        L_arr = L_arr[fin]
    n_pts = len(L_arr)
    if n_pts == 0:
        return None

    h_leaf = max(0, min(int(h_leaf), pyr.max_depth))
    leaf_res = float(1 << h_leaf) * pyr.res
    if ang_step_deg is None:
        d_max = min(8.0, max(1.5, float(np.hypot(L_arr[:, 0], L_arr[:, 1]).max())))
        cos_v = max(-1.0, min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)))
        ang_step_rad = max(math.radians(1.0), min(math.radians(6.0), math.acos(cos_v)))
    else:
        try:
            ang_d = float(ang_step_deg)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(ang_d) or ang_d <= 0.0:
            return None
        ang_step_rad = max(math.radians(ang_d), math.radians(0.25))

    y_rad = math.radians(yaw_f)
    if yaw_f >= 179.9:
        n_ang = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    elif yaw_f <= 1e-6:
        angs = np.array([float(prior[2])], dtype=np.float64)
    else:
        n_half = max(1, int(math.ceil(y_rad / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-n_half * ang_step_rad, n_half * ang_step_rad, 2 * n_half + 1)

    ix_pts, iy_pts = _bnb_precompute_scans(pyr, L_arr, angs)
    cx0_f = math.floor((float(prior[0]) - pyr.origin[0]) * pyr.inv_res) + pyr.pad
    cy0_f = math.floor((float(prior[1]) - pyr.origin[1]) * pyr.inv_res) + pyr.pad
    rad_f = math.ceil(xy_f * pyr.inv_res)
    if (not math.isfinite(cx0_f) or not math.isfinite(cy0_f) or not math.isfinite(rad_f)
            or abs(cx0_f) > 1e8 or abs(cy0_f) > 1e8 or rad_f > 1e6):
        return None
    cx0 = int(cx0_f)
    cy0 = int(cy0_f)
    rad_cells = int(rad_f)
    H = pyr.max_depth if h_root is None else max(h_leaf, min(int(h_root), pyr.max_depth))
    if rad_cells < (1 << h_leaf):
        H = h_leaf
    step_H = 1 << H
    xs_root = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_root, ys_root, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_xy = len(bx_1)
    n_a = len(angs)

    ia_f = np.repeat(np.arange(n_a, dtype=np.int32), n_xy)
    bx_f = np.tile(bx_1, n_a)
    by_f = np.tile(by_1, n_a)

    leaf_step = 1 << h_leaf
    total_leaf_grid = int(n_a * (len(xs_root) * (step_H // leaf_step)) * (len(ys_root) * (step_H // leaf_step)))
    nodes_eval = 0
    floor_score = max(0.0, min_sf) * pyr_scale * float(n_pts)
    best_score = floor_score
    prune_eps = 1e-5 * pyr_scale
    best_node = None
    leaf_scores = None
    leaf_ia = leaf_bx = leaf_by = None
    want_topk = int(return_topk)

    for h in range(H, h_leaf - 1, -1):
        if len(ia_f) == 0:
            break
        scores = _bnb_score_nodes(pyr, h, ix_pts, iy_pts, ia_f, bx_f, by_f)
        nodes_eval += len(ia_f)
        if h == h_leaf:
            im = int(np.argmax(scores))
            sc_m = float(scores[im])
            if sc_m >= best_score:
                best_score = sc_m
                best_node = (int(ia_f[im]), int(bx_f[im]), int(by_f[im]))
            if want_topk > 0:
                leaf_scores = scores
                leaf_ia, leaf_bx, leaf_by = ia_f, bx_f, by_f
            break

        kp = min(int(k_probe), len(scores))
        if kp > 0:
            top_k = np.argpartition(scores, -kp)[-kp:] if kp < len(scores) else np.arange(len(scores))
            mid_off = max(0, (1 << (h - 1)) - (1 << h_leaf))
            sc_lb = _bnb_score_nodes(pyr, h_leaf, ix_pts, iy_pts,
                                     ia_f[top_k], bx_f[top_k] + mid_off, by_f[top_k] + mid_off)
            nodes_eval += len(top_k)
            j_lb = int(np.argmax(sc_lb))
            if float(sc_lb[j_lb]) > best_score:
                best_score = float(sc_lb[j_lb])
                tk = int(top_k[j_lb])
                best_node = (int(ia_f[tk]), int(bx_f[tk] + mid_off), int(by_f[tk] + mid_off))

        if want_topk > 1:
            prune_thr = max(floor_score, best_score * tkm_f) - prune_eps
        else:
            prune_thr = best_score - prune_eps
        keep = scores >= prune_thr
        if not np.any(keep):
            ia_f = ia_f[:0]
            break
        ia_k, bx_k, by_k = ia_f[keep], bx_f[keep], by_f[keep]
        if want_topk > 1 and len(ia_k) > 4096:
            sc_k = scores[keep]
            cap_i = np.argpartition(sc_k, -4096)[-4096:]
            ia_k, bx_k, by_k = ia_k[cap_i], bx_k[cap_i], by_k[cap_i]
        half = 1 << (h - 1)
        ia_f = np.concatenate([ia_k, ia_k, ia_k, ia_k])
        bx_f = np.concatenate([bx_k, bx_k + half, bx_k, bx_k + half])
        by_f = np.concatenate([by_k, by_k, by_k + half, by_k + half])

    elapsed_ms = (time.time() - t0) * 1e3
    if best_node is None:
        out = {
            "pose": np.array(prior, dtype=np.float64), "score": 0.0, "matched": False,
            "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
            "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
            "n_angles": n_a,
        }
        if want_topk > 0:
            out["topk_poses"] = []
        return out

    half_leaf = 0.5 * float(1 << h_leaf)
    ia_b, bx_b, by_b = best_node
    wx = pyr.origin[0] + (float(bx_b - pyr.pad) + half_leaf) * pyr.res
    wy = pyr.origin[1] + (float(by_b - pyr.pad) + half_leaf) * pyr.res
    best_pose = np.array([wx, wy, float(wrap(angs[ia_b]))], dtype=np.float64)
    out = {
        "pose": best_pose,
        "score": float(best_score) / (pyr_scale * float(n_pts)), "matched": True,
        "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf_grid,
        "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf_grid), 1.0)),
        "n_angles": n_a,
    }
    if want_topk > 0:
        picked = [(float(best_pose[0]), float(best_pose[1]), float(best_pose[2]))]
        if leaf_scores is not None and len(leaf_scores) > 0 and want_topk > 1:
            nms_yaw_rad = math.radians(nyw_f)
            cand_mask = leaf_scores >= max(floor_score, best_score * tkm_f)
            c_idx = np.nonzero(cand_mask)[0]
            if len(c_idx) > 0:
                if len(c_idx) > 256:
                    sub_i = np.argpartition(leaf_scores[c_idx], -256)[-256:]
                    c_idx = c_idx[sub_i]
                order = c_idx[np.argsort(leaf_scores[c_idx])[::-1]]
                for idx_i in order:
                    cx_ = pyr.origin[0] + (float(int(leaf_bx[idx_i]) - pyr.pad) + half_leaf) * pyr.res
                    cy_ = pyr.origin[1] + (float(int(leaf_by[idx_i]) - pyr.pad) + half_leaf) * pyr.res
                    ca_ = float(wrap(angs[int(leaf_ia[idx_i])]))
                    if all(abs(cx_ - px_) >= nxy_f or abs(cy_ - py_) >= nxy_f
                           or abs(float(wrap(ca_ - pa_))) >= nms_yaw_rad for px_, py_, pa_ in picked):
                        picked.append((cx_, cy_, ca_))
                        if len(picked) >= want_topk:
                            break
        out["topk_poses"] = picked
    return out


def search(m, L, prior, xy=0.6, yaw_deg=6.0, step=0.1, yaw_step_deg=1.5, topk=12):
    try:
        xy = float(xy)
        yaw_deg = float(yaw_deg)
        step = float(step)
        yaw_step_deg = float(yaw_step_deg)
        res_f = float(m.res)
    except (TypeError, ValueError):
        return np.array(prior, float), 0.0
    if (m.nx <= 0 or m.ny <= 0 or not math.isfinite(res_f) or res_f <= 0.0 or len(L) == 0
            or not (math.isfinite(xy) and xy >= 0.0)
            or not (math.isfinite(yaw_deg) and yaw_deg >= 0.0)
            or not (math.isfinite(step) and step > 0.0)
            or not (math.isfinite(yaw_step_deg) and yaw_step_deg > 0.0)
            or not np.all(np.isfinite(prior))):
        return np.array(prior, float), 0.0
    n_orig = max(len(L), 1)
    L_arr = np.asarray(L, dtype=np.float32)
    if L_arr.ndim == 2 and L_arr.shape[1] >= 2:
        fin_l = np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
        L32 = L_arr[fin_l, :2] if not fin_l.all() else L_arr[:, :2]
    else:
        return np.array(prior, float), 0.0
    if len(L32) == 0:
        return np.array(prior, float), 0.0
    if (xy >= 1.2 or (yaw_deg >= 15.0 and xy >= 0.4)) and (m.nx * m.ny <= 400000):
        # Cartographer-style exact vectorized Branch-and-Bound for wide relocalization (1.9-2.6x faster)
        h_leaf = 0 if step <= m.res * 1.5 else (1 if step <= m.res * 3.0 else 2)
        max_d = 5 if xy > 3.0 else 4
        if h_leaf > max_d:
            max_d = h_leaf
        pyr = bnb_pyramid(m, sigma=0.20, max_depth=max_d)
        L_bnb = L32[::max(1, len(L32) // 120)] if len(L32) > 160 else L32
        ang_s = max(float(yaw_step_deg), 2.5 if yaw_deg <= 35.0 else 4.0)
        rb = bnb_search_batched(pyr, L_bnb, prior, xy=xy, yaw_deg=yaw_deg, ang_step_deg=ang_s,
                                h_leaf=h_leaf, h_root=max_d, min_score_frac=0.15)
        if rb is None or not rb["matched"]:
            rb = bnb_search_batched(pyr, L_bnb, prior, xy=xy, yaw_deg=yaw_deg, ang_step_deg=ang_s,
                                    h_leaf=h_leaf, h_root=max_d, min_score_frac=0.0)
        if rb is not None and rb["matched"]:
            p_b = rb["pose"]
            leaf_r = float(1 << h_leaf) * float(m.res)
            fxy = min(leaf_r, max(float(step), 0.10))
            fyaw = min(ang_s, max(float(yaw_step_deg), 2.0))
            xs_f = np.arange(-fxy, fxy + 1e-9, step)
            ys_f = np.arange(-fxy, fxy + 1e-9, step)
            yaws_f = np.radians(np.arange(-fyaw, fyaw + 1e-9, yaw_step_deg))
            vf, dxf, dyf, angsf = _search_vol(m, L32, p_b, xs_f, ys_f, yaws_f, sigma=0.15)
            if vf.size > 0:
                ia, im = np.unravel_index(int(np.argmax(vf)), vf.shape)
                best = np.array([float(dxf[im]), float(dyf[im]), float(angsf[ia])])
                return best, float(vf[ia, im]) / n_orig
            return p_b, float(rb["score"]) * (float(len(L32)) / float(n_orig))
    if xy > 0.7 or yaw_deg > 7.0:
        step_c = max(0.25, step * 2.5)
        yaw_step_c = max(3.0, yaw_step_deg * 2.0)
        xs_c = np.arange(-xy, xy + 1e-9, step_c)
        ys_c = np.arange(-xy, xy + 1e-9, step_c)
        yaws_c = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_c))
        vol, dx, dy, angs = _search_vol(m, L32, prior, xs_c, ys_c, yaws_c, sigma=0.25)
        if vol.size == 0:
            return np.array(prior, float), 0.0
        M = len(dx)
        flat = vol.ravel()
        topk = int(max(1, topk))
        cand_n = min(len(flat), max(topk * 25, 250))
        top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        nms_xy = 0.8 * step_c
        nms_y = math.radians(0.8 * yaw_step_c)
        picked = []
        best_c = float(flat[top_idx[0]]) if len(top_idx) else 0.0
        for flat_i in top_idx:
            if len(picked) >= 4 and float(flat[flat_i]) < 0.72 * best_c:
                break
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
        if not picked:
            return np.array(prior, float), 0.0
        fxy = min(step_c, 0.2)
        fyaw = min(yaw_step_c, yaw_step_deg)
        xs_f = np.arange(-fxy, fxy + 1e-9, step)
        ys_f = np.arange(-fxy, fxy + 1e-9, step)
        yaws_f = np.radians(np.arange(-fyaw, fyaw + 1e-9, yaw_step_deg))
        inv_res = 1.0 / float(m.res)
        rx_ff = xs_f * inv_res
        ry_ff = ys_f * inv_res
        rx_f = np.rint(rx_ff).astype(np.int32)
        ry_f = np.rint(ry_ff).astype(np.int32)
        max_rx = int(np.max(np.abs(rx_f)))
        max_ry = int(np.max(np.abs(ry_f)))
        need_pad = max(64, 2 * max(max_rx, max_ry) + 4)
        if (need_pad <= 512
                and float(np.max(np.abs(rx_ff - rx_f))) < 1e-3
                and float(np.max(np.abs(ry_ff - ry_f))) < 1e-3):
            lut_flat, P, S, ny_l, nx_l = _search_lut_padded(m, 0.15, need_pad)
            grid_off_f = (ry_f[None, :] * S + rx_f[:, None]).ravel().astype(np.int32)
            dx_f_rel = np.repeat(xs_f, len(ys_f))
            dy_f_rel = np.tile(ys_f, len(xs_f))
            Af, Mf = len(yaws_f), len(grid_off_f)
            cxs = np.array([p[0] for p in picked], dtype=np.float32)
            cys = np.array([p[1] for p in picked], dtype=np.float32)
            cas = (np.array([p[2] for p in picked], dtype=np.float64)[:, None] + yaws_f[None, :] + math.pi) % (2.0 * math.pi) - math.pi
            cs = np.cos(cas).astype(np.float32).ravel()
            sn = np.sin(cas).astype(np.float32).ravel()
            cxs_r = np.repeat(cxs, Af) - np.float32(m.origin[0])
            cys_r = np.repeat(cys, Af) - np.float32(m.origin[1])
            inv_res32 = np.float32(inv_res)
            Wx = cs[:, None] * L32[None, :, 0] - sn[:, None] * L32[None, :, 1] + cxs_r[:, None]
            Wy = sn[:, None] * L32[None, :, 0] + cs[:, None] * L32[None, :, 1] + cys_r[:, None]
            fx0 = np.floor(Wx * inv_res32)
            fy0 = np.floor(Wy * inv_res32)
            inb = (np.isfinite(fx0) & np.isfinite(fy0)
                   & (fx0 >= -max_rx) & (fx0 <= nx_l + max_rx - 1)
                   & (fy0 >= -max_ry) & (fy0 <= ny_l + max_ry - 1))
            ix0 = np.where(inb, fx0, 0).astype(np.int32)
            iy0 = np.where(inb, fy0, 0).astype(np.int32)
            base = np.where(inb, (iy0 + P) * S + (ix0 + P), max_ry * S + max_rx).astype(np.int32)
            KA, Np = base.shape
            if KA * Mf * Np <= 400000:
                vf = lut_flat[base[:, None, :] + grid_off_f[None, :, None]].sum(axis=2)
            else:
                vf = np.empty((KA, Mf), dtype=np.float32)
                for i_ka in range(KA):
                    vf[i_ka] = lut_flat[grid_off_f[:, None] + base[i_ka][None, :]].sum(axis=1)
            best_flat = int(np.argmax(vf))
            ika, im = best_flat // Mf, best_flat % Mf
            ik, ia = ika // Af, ika % Af
            best = np.array([picked[ik][0] + float(dx_f_rel[im]),
                             picked[ik][1] + float(dy_f_rel[im]), float(cas[ik, ia])])
            return best, float(vf[ika, im]) / n_orig
        best, bs = None, -1.0
        for cx, cy, ca in picked:
            vf, dxf, dyf, angsf = _search_vol(m, L32, (cx, cy, ca), xs_f, ys_f, yaws_f, sigma=0.15)
            if vf.size == 0:
                continue
            ia, im = np.unravel_index(int(np.argmax(vf)), vf.shape)
            sc = float(vf[ia, im])
            if sc > bs:
                bs = sc
                best = np.array([float(dxf[im]), float(dyf[im]), float(angsf[ia])])
        if best is None:
            return np.array(prior, float), 0.0
        return best, bs / n_orig
    xs = np.arange(-xy, xy + 1e-9, step)
    ys = np.arange(-xy, xy + 1e-9, step)
    yaws = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step_deg))
    vol, dx, dy, angs = _search_vol(m, L32, prior, xs, ys, yaws, sigma=0.15)
    if vol.size == 0:
        return np.array(prior, float), 0.0
    ia, im = np.unravel_index(int(np.argmax(vol)), vol.shape)
    best = np.array([float(dx[im]), float(dy[im]), float(angs[ia])])
    return best, float(vol[ia, im]) / n_orig


def _eigh3_sym(h00, h01, h02, h11, h12, h22):
    """Exact cyclic Jacobi eigensolver for a 3x3 symmetric matrix (avoids numpy LAPACK dispatch overhead).
    Returns 3 tuples (eigenvalue, vx, vy, vz) sorted ascending by eigenvalue."""
    a00, a01, a02 = float(h00), float(h01), float(h02)
    a11, a12, a22 = float(h11), float(h12), float(h22)
    v00 = v11 = v22 = 1.0
    v01 = v02 = v10 = v12 = v20 = v21 = 0.0
    tol = 1e-13 * max(1.0, abs(a00) + abs(a11) + abs(a22))
    for _ in range(8):
        if abs(a01) <= tol and abs(a02) <= tol and abs(a12) <= tol:
            break
        if abs(a01) > tol:
            tau = (a11 - a00) / (2.0 * a01)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a00, a11, a01, a02, a12 = (a00 - t * a01, a11 + t * a01, 0.0,
                                       c * a02 - s * a12, s * a02 + c * a12)
            v00, v01 = c * v00 - s * v01, s * v00 + c * v01
            v10, v11 = c * v10 - s * v11, s * v10 + c * v11
            v20, v21 = c * v20 - s * v21, s * v20 + c * v21
        if abs(a02) > tol:
            tau = (a22 - a00) / (2.0 * a02)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a00, a22, a02, a01, a12 = (a00 - t * a02, a22 + t * a02, 0.0,
                                       c * a01 - s * a12, s * a01 + c * a12)
            v00, v02 = c * v00 - s * v02, s * v00 + c * v02
            v10, v12 = c * v10 - s * v12, s * v10 + c * v12
            v20, v22 = c * v20 - s * v22, s * v20 + c * v22
        if abs(a12) > tol:
            tau = (a22 - a11) / (2.0 * a12)
            t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            a11, a22, a12, a01, a02 = (a11 - t * a12, a22 + t * a12, 0.0,
                                       c * a01 - s * a02, s * a01 + c * a02)
            v01, v02 = c * v01 - s * v02, s * v01 + c * v02
            v11, v12 = c * v11 - s * v12, s * v11 + c * v12
            v21, v22 = c * v21 - s * v22, s * v21 + c * v22
    cols = [(a00, v00, v10, v20), (a11, v01, v11, v21), (a22, v02, v12, v22)]
    if cols[0][0] > cols[1][0]:
        cols[0], cols[1] = cols[1], cols[0]
    if cols[1][0] > cols[2][0]:
        cols[1], cols[2] = cols[2], cols[1]
    if cols[0][0] > cols[1][0]:
        cols[0], cols[1] = cols[1], cols[0]
    return cols


def _icp_cache(m):
    """Lazily flatten GridMap lookup tables into L2-cache-friendly 1D occupied-cell arrays."""
    cached = getattr(m, "_icp_cache", None)
    if cached is not None:
        return cached
    q_tab, wall_lin = _thick_wall_tables(m)
    ny, nx = int(m.ny), int(m.nx)
    dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
    near_flat = (m.near[0].astype(np.int32) * nx + m.near[1].astype(np.int32)).ravel()
    occ_flat_idx = np.nonzero(m.occ.ravel())[0].astype(np.int32)
    if len(occ_flat_idx) == 0:
        occ_flat_idx = np.unique(near_flat)
    remap = np.full(ny * nx, -1, dtype=np.int32)
    remap[occ_flat_idx] = np.arange(len(occ_flat_idx), dtype=np.int32)
    oid_flat = remap[near_flat]
    if np.any(oid_flat < 0):
        u_idx = np.unique(near_flat)
        remap = np.full(ny * nx, -1, dtype=np.int32)
        remap[u_idx] = np.arange(len(u_idx), dtype=np.int32)
        oid_flat = remap[near_flat]
        occ_flat_idx = u_idx
    oy = occ_flat_idx // nx
    ox = occ_flat_idx % nx
    qx = np.ascontiguousarray(q_tab[oy, ox, 0], dtype=np.float64)
    qy = np.ascontiguousarray(q_tab[oy, ox, 1], dtype=np.float64)
    nx_a = np.ascontiguousarray(m.normal[oy, ox, 0], dtype=np.float64)
    ny_a = np.ascontiguousarray(m.normal[oy, ox, 1], dtype=np.float64)
    n_norm = np.hypot(nx_a, ny_a)
    n_ok = n_norm > 0.5
    nnx = np.where(n_ok, nx_a / np.where(n_ok, n_norm, 1.0), 0.0)
    nny = np.where(n_ok, ny_a / np.where(n_ok, n_norm, 1.0), 0.0)
    lu_base = np.ascontiguousarray(m.linear[oy, ox] | (n_ok & wall_lin[oy, ox]), dtype=bool)
    cached = (dist_flat, oid_flat, qx, qy, nx_a, ny_a, n_ok, nnx, nny, lu_base)
    m._icp_cache = cached
    return cached


def icp(m, L, prior, iters=15, gate=0.5, c=0.1, lam_min=None, sigma_r=0.03, l_char=1.4, min_pts=16,
        kernel="cauchy", zhang_remap=True):
    """Point-to-line ICP of levelled points L (N, 2) against the map from pose prior (x, y, yaw).
    Supports dual-mode robust M-estimator kernels:
      - kernel="cauchy" (default): wide capture basin for relock / AutoMap acquisition
      - kernel="gm": annealed Geman-McClure (k=0.085 m default) for strong bystander immunity on locked tracking
    When zhang_remap=True (default), applies Zhang/Kaess/Singh (ICRA 2016) prior-anchored eigenvector
    solution remapping so degenerate corridor axes never accumulate nullspace drift across iterations.
    Parameter step is scaled to pure metres u = [dx, dy, l_char * dyaw] so eigenvalues of Hs are
    dimensionless effective beam counts (fixing the mixed-unit [m, m, rad] bug where lam_min=40
    rejected 98.8% of 42-beam real hall scans and returned None on 2-wall corridors).
    Returns dict(pose, cov 3x3, n, inl, rank, lam, u_perp) or None."""
    try:
        res_f = float(m.res)
        gate_f = float(gate)
        c_f = float(c)
        sr_f = float(sigma_r)
        lc_f = float(l_char)
        lm_f = None if lam_min is None else float(lam_min)
    except (TypeError, ValueError):
        return None
    if (m.nx <= 0 or m.ny <= 0 or not (math.isfinite(res_f) and res_f > 0.0)
            or len(L) == 0 or int(iters) < 1
            or not (math.isfinite(gate_f) and gate_f > 0.0)
            or not (math.isfinite(c_f) and c_f > 0.0)
            or not (math.isfinite(sr_f) and sr_f >= 0.0)
            or not (math.isfinite(lc_f) and lc_f > 0.0)
            or (lm_f is not None and not (math.isfinite(lm_f) and lm_f >= 0.0))):
        return None
    gate = gate_f
    c = c_f
    sigma_r = sr_f
    l_char = lc_f
    L = np.asarray(L, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] < 2:
        return None
    fin = (np.isfinite(L[:, 0]) & np.isfinite(L[:, 1])
           & (np.abs(L[:, 0]) < 1e100) & (np.abs(L[:, 1]) < 1e100))
    if not fin.all():
        L = L[fin]
    n_L = len(L)
    if n_L < min_pts:
        return None
    try:
        px, py, pyaw = float(prior[0]), float(prior[1]), float(prior[2])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return None
    p0x, p0y, p0yaw = px, py, pyaw
    use_gm = (str(kernel).lower() == "gm")
    k_target = (0.085 if abs(float(c) - 0.1) < 1e-9 else float(c)) if use_gm else float(c)
    Lx = np.ascontiguousarray(L[:, 0])
    Ly = np.ascontiguousarray(L[:, 1])
    dist_flat, oid_flat, qx_t, qy_t, nx_t, ny_t, nok_t, nnx_t, nny_t, lu_t = _icp_cache(m)
    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    inv_l = 1.0 / float(l_char)
    thr = 5.0
    cols = None
    h00 = h01 = h02 = h11 = h12 = h22 = 0.0
    n_use = 0
    twopi = 2.0 * math.pi
    for it in range(int(iters)):
        cs, sn = math.cos(pyaw), math.sin(pyaw)
        relx = cs * Lx - sn * Ly
        rely = sn * Lx + cs * Ly
        Wx = relx + px
        Wy = rely + py
        fx = np.floor((Wx - ox) * inv_res)
        fy = np.floor((Wy - oy) * inv_res)
        ok = (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
        if not ok.all():
            ix_ok = fx[ok].astype(np.int32)
            iy_ok = fy[ok].astype(np.int32)
            fi_ok = iy_ok * nx_m + ix_ok
            use_sub = dist_flat[fi_ok] < gate
            n_use = int(use_sub.sum())
            if n_use < min_pts:
                return None
            idx_ok = np.nonzero(ok)[0][use_sub]
            oid = oid_flat[fi_ok[use_sub]]
            Wux, Wuy = Wx[idx_ok], Wy[idx_ok]
            relux, reluy = relx[idx_ok], rely[idx_ok]
        else:
            fi_ok = fy.astype(np.int32) * nx_m + fx.astype(np.int32)
            use_sub = dist_flat[fi_ok] < gate
            n_use = int(use_sub.sum())
            if n_use < min_pts:
                return None
            oid = oid_flat[fi_ok[use_sub]]
            Wux, Wuy = Wx[use_sub], Wy[use_sub]
            relux, reluy = relx[use_sub], rely[use_sub]

        # On thick SLAM walls where m.linear is sparse, detect straight walls via wall_lin (folded into lu_t)
        # and genuinely parallel-wall corridors from matched wall normals so cell discretization cannot fake rank=3.
        n_ok = nok_t[oid]
        lu = lu_t[oid]
        if int(n_ok.sum()) >= min_pts:
            nnx_u = nnx_t[oid]
            nny_u = nny_t[oid]
            a2 = float(np.dot(nnx_u, nnx_u))
            b2 = float(np.dot(nnx_u, nny_u))
            c2 = float(np.dot(nny_u, nny_u))
            tr2 = a2 + c2
            disc2 = math.sqrt(max(0.0, (a2 - c2) * (a2 - c2) + 4.0 * b2 * b2))
            e0, e1 = 0.5 * (tr2 - disc2), 0.5 * (tr2 + disc2)
            if e1 > 1e-6 and (e0 / e1) < 0.04:
                lu = lu | n_ok

        # point-to-line on line-like cells, point-to-point elsewhere (accumulated directly into scalar Hs, gs)
        dWx = Wux - qx_t[oid]
        dWy = Wuy - qy_t[oid]
        # Anneal robust kernel width with gate so initial yaw/XY errors do not starve iter-0 weights
        if use_gm:
            if it < 2:
                c_it = max(k_target, 0.50 * gate, 0.16)
            elif it == 2:
                c_it = max(k_target, 0.35 * gate, 0.11)
            else:
                c_it = max(k_target, 1e-4)
        else:
            c_it = max(k_target, 0.4 * gate, 1e-4)
        inv_c2 = 1.0 / (c_it * c_it)
        h00 = h01 = h02 = h11 = h12 = h22 = 0.0
        g0 = g1 = g2 = 0.0
        w_pts = 0.0
        n_lu = int(lu.sum())
        if n_lu:
            if n_lu == n_use:
                nlx, nly = nx_t[oid], ny_t[oid]
                dWlx, dWly = dWx, dWy
                rellx, relly = relux, reluy
            else:
                oid_l = oid[lu]
                nlx, nly = nx_t[oid_l], ny_t[oid_l]
                dWlx, dWly = dWx[lu], dWy[lu]
                rellx, relly = relux[lu], reluy[lu]
            jl2 = (-relly * nlx + rellx * nly) * inv_l
            rl = nlx * dWlx + nly * dWly
            denom = 1.0 + rl * rl * inv_c2
            wl = (1.0 / (denom * denom)) if use_gm else (1.0 / denom)
            wnx = wl * nlx
            wny = wl * nly
            wj2 = wl * jl2
            h00 += float(np.dot(wnx, nlx))
            h01 += float(np.dot(wnx, nly))
            h02 += float(np.dot(wnx, jl2))
            h11 += float(np.dot(wny, nly))
            h12 += float(np.dot(wny, jl2))
            h22 += float(np.dot(wj2, jl2))
            g0 += float(np.dot(wnx, rl))
            g1 += float(np.dot(wny, rl))
            g2 += float(np.dot(wj2, rl))
            w_pts += float(wl.sum())
        n_pp = n_use - n_lu
        if n_pp:
            if n_lu == 0:
                r0, r1 = dWx, dWy
                relpx, relpy = relux, reluy
            else:
                pp = ~lu
                r0, r1 = dWx[pp], dWy[pp]
                relpx, relpy = relux[pp], reluy[pp]
            d0 = 1.0 + r0 * r0 * inv_c2
            d1 = 1.0 + r1 * r1 * inv_c2
            if use_gm:
                w0 = 1.0 / (d0 * d0)
                w1 = 1.0 / (d1 * d1)
            else:
                w0 = 1.0 / d0
                w1 = 1.0 / d1
            j0z = -relpy * inv_l
            j1z = relpx * inv_l
            w0j = w0 * j0z
            w1j = w1 * j1z
            sw0 = float(w0.sum())
            sw1 = float(w1.sum())
            h00 += sw0
            h11 += sw1
            h02 += float(w0j.sum())
            h12 += float(w1j.sum())
            h22 += float(np.dot(w0j, j0z) + np.dot(w1j, j1z))
            g0 += float(np.dot(w0, r0))
            g1 += float(np.dot(w1, r1))
            g2 += float(np.dot(w0j, r0) + np.dot(w1j, r1))
            w_pts += 0.5 * (sw0 + sw1)
        if lam_min is None:
            thr = max(5.0, 0.10 * w_pts)
        elif n_lu > n_pp:
            thr = min(float(lam_min), max(5.0, 0.08 * w_pts))
        elif n_L < 120:
            thr = min(float(lam_min), max(5.0, 0.12 * w_pts))
        else:
            thr = float(lam_min)
        cols = _eigh3_sym(h00, h01, h02, h11, h12, h22)
        if zhang_remap:
            # Zhang, Kaess & Singh (ICRA 2016) prior-anchored solution remapping:
            # identical to standard GN at rank=3; snaps degenerate corridor nullspace strictly to x_prior.
            u0 = px - p0x
            u1 = py - p0y
            u2 = ((pyaw - p0yaw + math.pi) % twopi - math.pi) * float(l_char)
            ur0 = ur1 = ur2 = 0.0
            for lm, vx, vy, vz in cols:
                if lm >= thr:
                    fac = (vx * g0 + vy * g1 + vz * g2) / lm
                    proj = (vx * u0 + vy * u1 + vz * u2) - fac
                    ur0 += proj * vx
                    ur1 += proj * vy
                    ur2 += proj * vz
            s0 = ur0 - u0
            s1 = ur1 - u1
            s2 = ur2 - u2
        else:
            s0 = s1 = s2 = 0.0
            for lm, vx, vy, vz in cols:
                if lm >= thr:
                    fac = (vx * g0 + vy * g1 + vz * g2) / lm
                    s0 -= vx * fac
                    s1 -= vy * fac
                    s2 -= vz * fac
        st2 = s2 * inv_l
        px += s0
        py += s1
        pyaw = (pyaw + st2 + math.pi) % twopi - math.pi
        gate = 0.2 if gate * 0.7 < 0.2 else gate * 0.7
        if math.hypot(s0, s1) < 1e-3 and abs(st2) < 1e-4:
            break
    cs, sn = math.cos(pyaw), math.sin(pyaw)
    fx = np.floor((cs * Lx - sn * Ly + px - ox) * inv_res)
    fy = np.floor((sn * Lx + cs * Ly + py - oy) * inv_res)
    ok = (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
    fi = fy[ok].astype(np.int32) * nx_m + fx[ok].astype(np.int32)
    inl = float((dist_flat[fi] < 0.1).sum()) / float(n_L)
    lam = np.array([cols[0][0], cols[1][0], cols[2][0]], dtype=np.float64)
    V = np.array([
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
        [cols[0][3], cols[1][3], cols[2][3]],
    ], dtype=np.float64)
    rank = int((lam >= thr).sum())
    scale_vec = np.array([1.0, 1.0, inv_l])
    var_s = np.where(lam >= thr, sigma_r ** 2 * 2.5, 1e4)
    cov_s = (V * var_s) @ V.T
    cov = (cov_s * scale_vec[:, None]) * scale_vec[None, :]
    # Principal constrained 2D horizontal axis (unit normal across walls for rank-2 corridors;
    # reject yaw-unconstrained rank-2 where V[2, 0] dominates the null direction).
    # By Cauchy interlacing, XY-yaw coupling often yields lam[0] < thr <= lxy[0] (86/186 rank-2
    # corridor scans in log27). Taking the unit 2D vector orthogonal to the 3x3 null eigenvector's
    # horizontal component V[:2, 0] recovers u_perp cleanly whenever its 2D curvature >= thr.
    tr2 = h00 + h11
    disc2 = math.sqrt(max(0.0, (h00 - h11) * (h00 - h11) + 4.0 * h01 * h01))
    lxy0, lxy1 = 0.5 * (tr2 - disc2), 0.5 * (tr2 + disc2)
    lxy = np.array([lxy0, lxy1], dtype=np.float64)
    u_perp = None
    # Require horizontal-dominated nullspace (|V[2,0]| < 0.5) AND low orbital curvature
    # |V[2,0]*inv_l| / |V[:2,0]| < 0.30 rad/m (null-orbit radius > 3.3 m): real corridors
    # have |V[2,0]| <= 0.42 and curvature <= 0.22 rad/m, whereas off-center circular rooms /
    # curved arcs (RT-04) have |V[2,0]| >= 0.64 and curvature = 1/r_off >= 0.40 rad/m.
    if rank == 2 and lxy1 >= thr and abs(V[2, 0]) < 0.5:
        v0x, v0y = float(V[0, 0]), float(V[1, 0])
        vn = math.hypot(v0x, v0y)
        if vn > 1e-6:
            if (abs(float(V[2, 0])) * inv_l / vn) < 0.30:
                ux, uy = -v0y / vn, v0x / vn
                if (ux * (h00 * ux + h01 * uy) + uy * (h01 * ux + h11 * uy)) >= thr:
                    u_perp = np.array([ux, uy], dtype=np.float64)
        elif lxy0 < thr:
            dx_, dy_ = h01, lxy1 - h00
            if math.hypot(dx_, dy_) < 1e-12:
                dx_, dy_ = lxy1 - h11, h01
            dn = math.hypot(dx_, dy_) + 1e-15
            u_perp = np.array([dx_ / dn, dy_ / dn], dtype=np.float64)
    return {"pose": np.array([px, py, pyaw]), "cov": cov, "n": n_use, "inl": inl, "rank": rank,
            "lam": lam, "u_perp": u_perp, "lxy": lxy, "thr": thr}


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
        dt = float(t) - float(self.t)
        if not math.isfinite(dt) or dt <= 0.0:
            return
        self.P = self.P + np.diag([self.q_p ** 2 * dt, self.q_p ** 2 * dt, self.q_yaw ** 2 * dt])
        self.t = float(t)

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
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            self.rej += 1
            return "reset" if self.rej >= self.reset_after else "rejected"
        d2 = float(innov @ Si @ innov)
        if not math.isfinite(d2) or d2 > self.gate:
            self.rej += 1
            return "reset" if self.rej >= self.reset_after else "rejected"
        K = self.P @ Hm.T @ Si
        self.x = self.x + K @ innov
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(3) - K @ Hm) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.rej = 0
        return "ok"


# ---------------------------------------------------------------- submap automap (Wave-5)


def _wrap_scalar(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _se2_compose(a, b):
    ca, sa = math.cos(float(a[2])), math.sin(float(a[2]))
    return np.array([
        float(a[0]) + ca * float(b[0]) - sa * float(b[1]),
        float(a[1]) + sa * float(b[0]) + ca * float(b[1]),
        _wrap_scalar(float(a[2]) + float(b[2])),
    ], dtype=np.float64)


def _se2_inv(a):
    ca, sa = math.cos(float(a[2])), math.sin(float(a[2]))
    return np.array([
        -(ca * float(a[0]) + sa * float(a[1])),
        sa * float(a[0]) - ca * float(a[1]),
        _wrap_scalar(-float(a[2])),
    ], dtype=np.float64)


def _se2_rel(a, b):
    return _se2_compose(_se2_inv(a), b)


def _clean_scan_2d(L, dtype=np.float64):
    """Filter scan array to finite (N, 2) rows with |x|, |y| < 1e100 (zero RuntimeWarnings)."""
    if L is None:
        return np.zeros((0, 2), dtype=dtype)
    arr = np.asarray(L, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
        return np.zeros((0, 2), dtype=dtype)
    fin = (np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
           & (np.abs(arr[:, 0]) < 1e100) & (np.abs(arr[:, 1]) < 1e100))
    if not fin.all():
        arr = arr[fin]
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=dtype)
    return np.ascontiguousarray(arr[:, :2], dtype=dtype)


def _pts_world_2d(L, pose):
    L_a = _clean_scan_2d(L, dtype=np.float64)
    if len(L_a) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return np.zeros((0, 2), dtype=np.float64)
    c, s = math.cos(pyaw), math.sin(pyaw)
    out = np.empty((len(L_a), 2), dtype=np.float64)
    out[:, 0] = c * L_a[:, 0] - s * L_a[:, 1] + px
    out[:, 1] = s * L_a[:, 0] + c * L_a[:, 1] + py
    return out


def _grid_occ_pts(m, dtype=np.float32):
    """Return occupied cell centres (N, 2) in world metres from GridMap `m`."""
    if m is None or m.nx <= 0 or m.ny <= 0 or not math.isfinite(float(m.res)) or float(m.res) <= 0.0:
        return np.zeros((0, 2), dtype=dtype)
    cached = getattr(m, "_occ_pts_f64", None)
    if cached is None:
        oy, ox = np.nonzero(m.occ)
        if len(ox) == 0:
            cached = np.zeros((0, 2), dtype=np.float64)
        else:
            cached = np.column_stack([
                float(m.origin[0]) + (ox.astype(np.float64) + 0.5) * float(m.res),
                float(m.origin[1]) + (oy.astype(np.float64) + 0.5) * float(m.res),
            ])
        m._occ_pts_f64 = cached
    return cached.astype(dtype, copy=True)


def _scan_polar_metrics(m, L, pose, n_bins=72):
    """Self-contained 72-bin 3-neighbor polar-visibility & GM chamfer consistency metrics (Py3.6.9)."""
    empty = {
        "n_L": 0, "n_inl10": 0, "n_inl15": 0, "inl10": 0.0, "inl15": 0.0,
        "chamfer_gm": 0.0, "med_res": 1e9, "az_sectors": 0, "oob_frac": 1.0,
        "polar_nb": 0, "polar_agree": 0.0, "polar_pierce": 1.0,
        "polar_short": 0.0, "polar_conflict": 1.0, "polar_miss_env": 1.0,
    }
    if m is None or m.nx <= 0 or m.ny <= 0 or not math.isfinite(float(m.res)) or float(m.res) <= 0.0 or int(n_bins) < 1:
        return empty
    try:
        px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    except (TypeError, ValueError, IndexError):
        return empty
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return empty
    L_arr = _clean_scan_2d(L, dtype=np.float64)
    n_L = len(L_arr)
    if n_L == 0:
        return empty
    c, s = math.cos(pyaw), math.sin(pyaw)
    rx = c * L_arr[:, 0] - s * L_arr[:, 1]
    ry = s * L_arr[:, 0] + c * L_arr[:, 1]
    Wx = rx + px
    Wy = ry + py

    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    dist_flat = getattr(m, "_sota_dist_flat", None)
    if dist_flat is None:
        dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
        m._sota_dist_flat = dist_flat

    fx = np.floor((Wx - ox) * inv_res)
    fy = np.floor((Wy - oy) * inv_res)
    ok = np.isfinite(fx) & np.isfinite(fy) & (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
    d = np.full(n_L, 1e9, dtype=np.float64)
    if np.any(ok):
        fi = fy[ok].astype(np.int32) * nx_m + fx[ok].astype(np.int32)
        d[ok] = dist_flat[fi].astype(np.float64)

    m10 = ok & np.isfinite(d) & (d < 0.105)
    m15 = ok & np.isfinite(d) & (d < 0.155)
    n_inl10 = int(m10.sum())
    n_inl15 = int(m15.sum())
    inl10 = float(n_inl10) / float(n_L)
    inl15 = float(n_inl15) / float(n_L)
    oob_frac = float((~ok).sum()) / float(n_L)

    in_band = ok & np.isfinite(d) & (d < 0.50)
    d_safe = np.where(in_band, d, 0.0)
    gm_vals = np.where(in_band, 1.0 / ((1.0 + (d_safe / 0.10) ** 2) ** 2), 0.0)
    chamfer_gm = float(gm_vals.mean())
    med_res = float(np.median(d[in_band])) if int(in_band.sum()) >= 8 else 1e9

    if n_inl15 > 0:
        ang = np.arctan2(L_arr[m15, 1], L_arr[m15, 0])
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 12.0).astype(np.int32) % 12
        az_sectors = int((np.bincount(bins, minlength=12) >= 2).sum())
    else:
        az_sectors = 0

    pts_w = _grid_occ_pts(m, dtype=np.float64)
    nb_i = int(n_bins)
    r_map = np.full(nb_i, np.inf, dtype=np.float64)
    if len(pts_w) > 0:
        dmx = pts_w[:, 0] - px
        dmy = pts_w[:, 1] - py
        bmx = c * dmx + s * dmy
        bmy = -s * dmx + c * dmy
        rm = np.hypot(bmx, bmy)
        okm = (rm >= 0.35) & (rm <= 11.5)
        if np.any(okm):
            am = np.arctan2(bmy[okm], bmx[okm])
            bm = np.floor((am + math.pi) / (2.0 * math.pi) * float(nb_i)).astype(np.int32) % nb_i
            np.minimum.at(r_map, bm, rm[okm])

    rs = np.hypot(L_arr[:, 0], L_arr[:, 1])
    oks = np.isfinite(rs) & (rs >= 0.35) & (rs <= 11.5)
    r_sc = np.full(nb_i, np.inf, dtype=np.float64)
    if np.any(oks):
        as_ = np.arctan2(L_arr[oks, 1], L_arr[oks, 0])
        bs = np.floor((as_ + math.pi) / (2.0 * math.pi) * float(nb_i)).astype(np.int32) % nb_i
        np.minimum.at(r_sc, bs, rs[oks])

    both = np.isfinite(r_map) & np.isfinite(r_sc)
    nb = int(both.sum())
    if nb >= 8:
        r_map_b = r_map[both]
        r_sc_b = r_sc[both]
        dr = r_sc_b - r_map_b
        r_map_min3 = np.minimum(r_map, np.minimum(np.roll(r_map, 1), np.roll(r_map, -1)))
        r_map_max3 = np.maximum(r_map, np.maximum(np.roll(r_map, 1), np.roll(r_map, -1)))
        polar_agree = float((np.abs(dr) <= 0.20).mean())
        polar_pierce = float((r_sc_b > (r_map_max3[both] + 0.55)).mean())
        polar_short = float((r_sc_b < (r_map_min3[both] - 0.55)).mean())
        polar_conflict = polar_pierce + polar_short
        ok_env = (r_sc_b >= (r_map_min3[both] - 0.22)) & (r_sc_b <= (r_map_max3[both] + 0.22))
        polar_miss_env = 1.0 - float(ok_env.mean())
    else:
        polar_agree = 0.0
        polar_pierce = 1.0
        polar_short = 0.0
        polar_conflict = 1.0
        polar_miss_env = 1.0

    return {
        "n_L": n_L, "n_inl10": n_inl10, "n_inl15": n_inl15,
        "inl10": inl10, "inl15": inl15, "chamfer_gm": chamfer_gm,
        "med_res": med_res, "az_sectors": az_sectors, "oob_frac": oob_frac,
        "polar_nb": nb, "polar_agree": polar_agree, "polar_pierce": polar_pierce,
        "polar_short": polar_short, "polar_conflict": polar_conflict,
        "polar_miss_env": polar_miss_env,
    }


class BnBPyramidU8(object):
    """Cartographer-style compact uint8 PrecomputationGrid2D max-pooled pyramid (4-10x RAM cut, Py3.6.9).

    Quantizes exp(-0.5*(dist/sigma)^2) to uint8 [0..255] and builds h = 0..max_depth via O(H*N)
    dyadic max-doubling with 4-side zero padding (exact upper bound per quantized bin)."""

    def __init__(self, m, sigma=0.22, max_depth=4):
        t0 = time.time()
        self.origin = np.asarray(m.origin, dtype=np.float64)
        res_f = float(m.res)
        self.res = res_f if (math.isfinite(res_f) and res_f > 0.0) else 0.0
        self.inv_res = (1.0 / self.res) if self.res > 0.0 else 0.0
        self.nx = int(m.nx)
        self.ny = int(m.ny)
        sig_f = float(sigma)
        self.sigma = max(sig_f, 1e-6) if (math.isfinite(sig_f) and sig_f > 0.0) else 0.22
        self.max_depth = max(0, min(6, int(max_depth)))
        self.pad = 1 << self.max_depth
        self.ny_p = self.ny + 2 * self.pad
        self.nx_p = self.nx + 2 * self.pad
        self.oob_idx = self.ny_p * self.nx_p
        self.score_scale = 255.0

        if self.nx <= 0 or self.ny <= 0 or self.res <= 0.0 or not np.all(np.isfinite(self.origin)):
            self.levels_flat = [np.zeros(1, dtype=np.uint8) for _ in range(self.max_depth + 1)]
            self.oob_idx = 0
            self.build_ms = (time.time() - t0) * 1e3
            self.ram_kb = sum(a.nbytes for a in self.levels_flat) / 1024.0
            return

        d32 = m.dist.astype(np.float32)
        inv_s = np.float32(1.0 / self.sigma)
        base_f = np.where(np.isfinite(d32), np.exp(np.float32(-0.5) * (d32 * inv_s) ** 2), np.float32(0.0))
        base_u8 = np.clip(np.rint(base_f * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        g_pad = np.zeros((self.ny_p, self.nx_p), dtype=np.uint8)
        g_pad[self.pad:self.pad + self.ny, self.pad:self.pad + self.nx] = base_u8

        self.levels_flat = []
        cur = g_pad
        for h in range(self.max_depth + 1):
            flat = np.empty(self.oob_idx + 1, dtype=np.uint8)
            flat[:-1] = cur.ravel()
            flat[-1] = 0
            self.levels_flat.append(flat)
            if h < self.max_depth:
                step = 1 << h
                tmp = cur.copy()
                tmp[:, :-step] = np.maximum(cur[:, :-step], cur[:, step:])
                nxt = tmp.copy()
                nxt[:-step, :] = np.maximum(tmp[:-step, :], tmp[step:, :])
                cur = nxt
        self.build_ms = (time.time() - t0) * 1e3
        self.ram_kb = sum(a.nbytes for a in self.levels_flat) / 1024.0


def bnb_pyramid_u8(m, sigma=0.22, max_depth=4):
    """Lazily build and cache a BnBPyramidU8 on GridMap `m` keyed by (sigma, max_depth)."""
    sig_f = float(sigma)
    sig_clean = max(sig_f, 1e-6) if (math.isfinite(sig_f) and sig_f > 0.0) else 0.22
    md_clean = max(0, min(6, int(max_depth)))
    key = (round(sig_clean, 4), md_clean)
    cache = getattr(m, "_bnb_pyrs_u8", None)
    if cache is None:
        cache = {}
        m._bnb_pyrs_u8 = cache
    pyr = cache.get(key)
    if pyr is None:
        pyr = BnBPyramidU8(m, sigma=sig_clean, max_depth=md_clean)
        cache[key] = pyr
    return pyr


def bnb_u8_search(pyr, L, prior, xy=3.2, yaw_deg=45.0, ang_step_deg=3.0,
                  h_leaf=1, min_score_frac=0.45, k_probe=16, return_topk=0,
                  topk_margin=0.88, nms_xy=0.45, nms_yaw_deg=15.0):
    """Exact Vectorized Frontier B&B over compact uint8 BnBPyramidU8 (Python 3.6.9 + NumPy)."""
    t0 = time.time()
    try:
        pr = np.asarray(prior, dtype=np.float64).reshape(3)
        xy_f = float(xy)
        yaw_f = float(yaw_deg)
        min_sf = float(min_score_frac)
        tkm_f = float(topk_margin)
        nxy_f = float(nms_xy)
        nyw_f = float(nms_yaw_deg)
    except (TypeError, ValueError):
        return {"matched": False, "pose": np.zeros(3, dtype=np.float64), "score": 0.0, "ms": 0.0, "topk_poses": []}
    if (pyr is None or pyr.nx <= 0 or pyr.ny <= 0 or not math.isfinite(pyr.res) or pyr.res <= 0.0
            or not np.all(np.isfinite(pyr.origin)) or not np.all(np.isfinite(pr))
            or not (math.isfinite(xy_f) and xy_f >= 0.0 and math.isfinite(yaw_f) and yaw_f >= 0.0)
            or not (math.isfinite(min_sf) and math.isfinite(tkm_f) and math.isfinite(nxy_f) and math.isfinite(nyw_f))):
        p_out = pr.copy() if np.all(np.isfinite(pr)) else np.zeros(3, dtype=np.float64)
        return {"matched": False, "pose": p_out, "score": 0.0, "ms": 0.0, "topk_poses": []}

    L_arr = _clean_scan_2d(L, dtype=np.float64)
    n_pts = len(L_arr)
    if n_pts == 0:
        return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": 0.0, "topk_poses": []}

    h_l = max(0, min(int(h_leaf), pyr.max_depth))
    if ang_step_deg is None:
        leaf_res = float(1 << h_l) * pyr.res
        d_max = min(8.0, max(1.5, float(np.hypot(L_arr[:, 0], L_arr[:, 1]).max())))
        cos_v = max(-1.0, min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)))
        ang_step_rad = max(math.radians(1.0), min(math.radians(6.0), math.acos(cos_v)))
    else:
        try:
            ang_d = float(ang_step_deg)
        except (TypeError, ValueError):
            return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": 0.0, "topk_poses": []}
        if not math.isfinite(ang_d) or ang_d <= 0.0:
            return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": 0.0, "topk_poses": []}
        ang_step_rad = max(math.radians(ang_d), math.radians(0.25))

    if yaw_f >= 179.9:
        n_ang = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(pr[2]) + np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    elif yaw_f <= 1e-6:
        angs = np.array([float(pr[2])], dtype=np.float64)
    else:
        n_half = max(1, int(math.ceil(math.radians(yaw_f) / ang_step_rad)))
        angs = float(pr[2]) + np.linspace(-n_half * ang_step_rad, n_half * ang_step_rad, 2 * n_half + 1)

    ix_pts, iy_pts = _bnb_precompute_scans(pyr, L_arr, angs)
    cx0_f = math.floor((float(pr[0]) - pyr.origin[0]) * pyr.inv_res) + pyr.pad
    cy0_f = math.floor((float(pr[1]) - pyr.origin[1]) * pyr.inv_res) + pyr.pad
    rad_f = math.ceil(xy_f * pyr.inv_res)
    if (not math.isfinite(cx0_f) or not math.isfinite(cy0_f) or not math.isfinite(rad_f)
            or abs(cx0_f) > 1e8 or abs(cy0_f) > 1e8 or rad_f > 1e6):
        return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": (time.time() - t0) * 1e3, "topk_poses": []}
    cx0 = int(cx0_f)
    cy0 = int(cy0_f)
    rad_cells = int(rad_f)
    H = pyr.max_depth
    if rad_cells < (1 << h_l):
        H = h_l
    step_H = 1 << H
    xs_root = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_root = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_root, ys_root, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_xy, n_a = len(bx_1), len(angs)

    ia_f = np.repeat(np.arange(n_a, dtype=np.int32), n_xy)
    bx_f = np.tile(bx_1, n_a)
    by_f = np.tile(by_1, n_a)

    nx_p, ny_p, oob_idx = pyr.nx_p, pyr.ny_p, pyr.oob_idx
    levels_flat = getattr(pyr, "levels_flat", None)
    if not levels_flat or len(levels_flat) <= pyr.max_depth:
        return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": (time.time() - t0) * 1e3, "topk_poses": []}
    is_u8 = (levels_flat[0].dtype == np.uint8)
    pyr_scale = float(getattr(pyr, "score_scale", 255.0 if is_u8 else 1.0))
    if not math.isfinite(pyr_scale) or pyr_scale <= 0.0:
        return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": (time.time() - t0) * 1e3, "topk_poses": []}

    def _score(h_lv, ia_a, bx_a, by_a):
        px = ix_pts[ia_a] + bx_a[:, None]
        py = iy_pts[ia_a] + by_a[:, None]
        ok = (px >= 0) & (px < nx_p) & (py >= 0) & (py < ny_p)
        fi = np.where(ok, py * nx_p + px, oob_idx)
        vals = levels_flat[h_lv][fi]
        if is_u8:
            return vals.sum(axis=1, dtype=np.int64)
        return vals.sum(axis=1)

    floor_score = max(0.0, min_sf) * pyr_scale * float(n_pts)
    best_score = floor_score
    prune_eps = 1e-5 * pyr_scale
    best_node = None
    leaf_ia = leaf_bx = leaf_by = leaf_sc = None
    want_topk = int(return_topk)

    for h in range(H, h_l - 1, -1):
        if len(ia_f) == 0:
            break
        scores = _score(h, ia_f, bx_f, by_f)
        if h == h_l:
            im = int(np.argmax(scores))
            sc_m = float(scores[im])
            if sc_m >= best_score:
                best_score = sc_m
                best_node = (int(ia_f[im]), int(bx_f[im]), int(by_f[im]))
            if want_topk > 0:
                leaf_ia, leaf_bx, leaf_by, leaf_sc = ia_f, bx_f, by_f, scores
            break

        kp = min(int(k_probe), len(scores))
        if kp > 0:
            top_k = np.argpartition(scores, -kp)[-kp:] if kp < len(scores) else np.arange(len(scores))
            mid_off = max(0, (1 << (h - 1)) - (1 << h_l))
            sc_lb = _score(h_l, ia_f[top_k], bx_f[top_k] + mid_off, by_f[top_k] + mid_off)
            j_lb = int(np.argmax(sc_lb))
            if float(sc_lb[j_lb]) > best_score:
                best_score = float(sc_lb[j_lb])
                tk = int(top_k[j_lb])
                best_node = (int(ia_f[tk]), int(bx_f[tk] + mid_off), int(by_f[tk] + mid_off))

        prune_thr = (max(floor_score, best_score * tkm_f) if want_topk > 1 else best_score) - prune_eps
        keep = scores >= prune_thr
        if not np.any(keep):
            ia_f = ia_f[:0]
            break
        ia_k, bx_k, by_k = ia_f[keep], bx_f[keep], by_f[keep]
        if want_topk > 1 and len(ia_k) > 4096:
            sc_k = scores[keep]
            cap_i = np.argpartition(sc_k, -4096)[-4096:]
            ia_k, bx_k, by_k = ia_k[cap_i], bx_k[cap_i], by_k[cap_i]
        half = 1 << (h - 1)
        ia_f = np.concatenate([ia_k, ia_k, ia_k, ia_k])
        bx_f = np.concatenate([bx_k, bx_k + half, bx_k, bx_k + half])
        by_f = np.concatenate([by_k, by_k, by_k + half, by_k + half])

    ms = (time.time() - t0) * 1e3
    if best_node is None:
        return {"matched": False, "pose": pr.copy(), "score": 0.0, "ms": ms, "topk_poses": []}

    half_leaf = 0.5 * float(1 << h_l)

    def _to_pose(ia_i, bx_i, by_i):
        return np.array([
            pyr.origin[0] + (float(bx_i - pyr.pad) + half_leaf) * pyr.res,
            pyr.origin[1] + (float(by_i - pyr.pad) + half_leaf) * pyr.res,
            _wrap_scalar(angs[ia_i]),
        ], dtype=np.float64)

    p_best = _to_pose(*best_node)
    topk_poses = [p_best]
    if want_topk > 1 and leaf_sc is not None and len(leaf_sc) > 0:
        min_k = max(floor_score, best_score * tkm_f)
        good = np.nonzero(leaf_sc >= min_k)[0]
        if len(good) > 0:
            ord_g = good[np.argsort(leaf_sc[good])[::-1]]
            ny_rad = math.radians(nyw_f)
            topk_poses = [p_best]
            for gi in ord_g[:min(len(ord_g), 120)]:
                cand = _to_pose(int(leaf_ia[gi]), int(leaf_bx[gi]), int(leaf_by[gi]))
                if all(abs(cand[0] - q[0]) >= nxy_f or abs(cand[1] - q[1]) >= nxy_f
                       or abs(_wrap_scalar(cand[2] - q[2])) >= ny_rad for q in topk_poses):
                    topk_poses.append(cand)
                    if len(topk_poses) >= want_topk:
                        break
    return {
        "matched": True, "pose": p_best, "score": float(best_score) / (pyr_scale * float(n_pts)),
        "ms": ms, "topk_poses": topk_poses,
    }


class Submap2D(object):
    """Local rigid occupancy submap with Cartographer hit/miss bystander carving & compact uint8 pyramid."""

    def __init__(self, sid, T_world, res=0.05, min_hits=2, max_scan_refs=600):
        self.sid = int(sid)
        tw = np.asarray(T_world, dtype=np.float64).reshape(3)
        self.T_world = tw.copy() if np.all(np.isfinite(tw)) else np.zeros(3, dtype=np.float64)
        res_f = float(res)
        self.res = res_f if (math.isfinite(res_f) and res_f > 0.0) else 0.05
        self.min_hits = max(1, int(min_hits))
        if max_scan_refs is None:
            self.max_scan_refs = None
        else:
            try:
                msr_f = float(max_scan_refs)
                self.max_scan_refs = (
                    min(max(1, int(msr_f)), 1000000) if (math.isfinite(msr_f) and msr_f > 0.0) else 600
                )
            except (TypeError, ValueError):
                self.max_scan_refs = 600
        self.frozen = False
        self.n_scans = 0
        self.dist_m = 0.0
        self.yaw_acc = 0.0
        self._last_local = None
        self.keyframes = []       # list of (scan_idx, T_local (3,), L_f32 (N, 2))
        self.raw_scans = []       # list of (T_local (3,), L_f32 (N, 2)) while active; freed on freeze
        # Bounded ring of (scan_idx, T_local (3,)) owned by this submap (None = unbounded for offline replay)
        self.scan_refs = deque(maxlen=self.max_scan_refs) if self.max_scan_refs is not None else []
        self.grid = None          # active GridMap; released on freeze (rebuilt lazily on loop hit)
        self.pyr = None           # compact uint8 BnBPyramidU8 (~0.2-0.4 MB)
        self.occ_pts_local = np.zeros((0, 2), dtype=np.float32)

    def add_scan(self, scan_idx, L_body, T_local, is_primary=True, kf_dist=0.55, kf_yaw_deg=18.0,
                 max_raw_scans=None):
        T_loc = np.asarray(T_local, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(T_loc)):
            return
        T_loc = T_loc.copy()
        L_f32 = _clean_scan_2d(L_body, dtype=np.float32)
        if self._last_local is not None:
            self.dist_m += math.hypot(T_loc[0] - self._last_local[0], T_loc[1] - self._last_local[1])
            self.yaw_acc += abs(_wrap_scalar(T_loc[2] - self._last_local[2]))
        self._last_local = T_loc
        self.n_scans += 1
        if is_primary:
            self.scan_refs.append((int(scan_idx), T_loc))
        if len(L_f32) > 0 and (max_raw_scans is None or len(self.raw_scans) < int(max_raw_scans)):
            self.raw_scans.append((T_loc, L_f32))

        need_kf = (len(self.keyframes) == 0)
        if not need_kf:
            last_kf_p = self.keyframes[-1][1]
            if (math.hypot(T_loc[0] - last_kf_p[0], T_loc[1] - last_kf_p[1]) >= float(kf_dist)
                    or abs(_wrap_scalar(T_loc[2] - last_kf_p[2])) >= math.radians(float(kf_yaw_deg))):
                need_kf = True
        if need_kf and len(L_f32) >= 24 and len(self.keyframes) < 64:
            self.keyframes.append((int(scan_idx), T_loc, L_f32.copy()))

    def rebuild_grid(self, min_hits=None):
        if not self.raw_scans:
            return 0.0
        t0 = time.time()
        chunks = [_pts_world_2d(L, T) for (T, L) in self.raw_scans]
        chunks = [c for c in chunks if len(c) > 0]
        if not chunks:
            return (time.time() - t0) * 1e3
        pts = np.concatenate(chunks, axis=0)
        mh = self.min_hits if min_hits is None else max(1, int(min_hits))
        if self.n_scans < 3:
            mh = 1
        self.grid = GridMap.build(pts, res=self.res, min_hits=mh)
        return (time.time() - t0) * 1e3

    def _carve_static_occ(self, g, min_occ_prob=0.45):
        """Cartographer hit/miss log-odds free-space filter: erases transient walking bystanders."""
        if g is None or int(g.occ.sum()) == 0 or len(self.raw_scans) < 6:
            return _grid_occ_pts(g, dtype=np.float32)
        ox, oy = float(g.origin[0]), float(g.origin[1])
        inv_res = 1.0 / float(g.res)
        nx, ny = int(g.nx), int(g.ny)
        hits = np.zeros((ny, nx), dtype=np.int32)
        misses = np.zeros((ny, nx), dtype=np.int32)

        step_s = max(1, len(self.raw_scans) // 24)
        s_grid = np.arange(0.40, 9.5, 0.14, dtype=np.float64)
        for T_loc, L_f32 in self.raw_scans[::step_s]:
            L = _clean_scan_2d(L_f32, dtype=np.float64)
            if len(L) == 0:
                continue
            px, py, pyaw = float(T_loc[0]), float(T_loc[1]), float(T_loc[2])
            c, s = math.cos(pyaw), math.sin(pyaw)
            rx = c * L[:, 0] - s * L[:, 1]
            ry = s * L[:, 0] + c * L[:, 1]
            fx_h = np.floor((rx + px - ox) * inv_res)
            fy_h = np.floor((ry + py - oy) * inv_res)
            ok_h = np.isfinite(fx_h) & np.isfinite(fy_h) & (fx_h >= 0.0) & (fx_h < nx) & (fy_h >= 0.0) & (fy_h < ny)
            if np.any(ok_h):
                np.add.at(hits, (fy_h[ok_h].astype(np.int32), fx_h[ok_h].astype(np.int32)), 1)
            r = np.hypot(rx, ry)
            long_m = (r >= 0.75) & (r <= 12.0)
            if np.any(long_m):
                rl = r[long_m]
                ux = rx[long_m] / rl
                uy = ry[long_m] / rl
                valid = s_grid[None, :] <= (rl[:, None] - 0.30)
                sx = px + ux[:, None] * s_grid[None, :]
                sy = py + uy[:, None] * s_grid[None, :]
                fx_m = np.floor((sx - ox) * inv_res)
                fy_m = np.floor((sy - oy) * inv_res)
                inb = valid & np.isfinite(fx_m) & np.isfinite(fy_m) & (fx_m >= 0.0) & (fx_m < nx) & (fy_m >= 0.0) & (fy_m < ny)
                if np.any(inb):
                    np.add.at(misses, (fy_m[inb].astype(np.int32), fx_m[inb].astype(np.int32)), 1)

        occ_y, occ_x = np.nonzero(g.occ)
        h_v = hits[occ_y, occ_x].astype(np.float64)
        m_v = misses[occ_y, occ_x].astype(np.float64)
        prob = h_v / np.maximum(h_v + 0.35 * m_v, 1e-6)
        keep = (m_v <= 2.0) | (prob >= float(min_occ_prob))
        pts_all = _grid_occ_pts(g, dtype=np.float32)
        if int(keep.sum()) < 24:
            return pts_all
        return pts_all[keep]

    def freeze(self, pyr_sigma=0.22, pyr_depth=4, use_carving=True):
        """Freeze submap: apply hit/miss bystander carving, build uint8 pyramid, release heavy arrays."""
        t0 = time.time()
        self.rebuild_grid(min_hits=self.min_hits)
        self.frozen = True
        if self.grid is not None and int(self.grid.occ.sum()) > 0:
            if use_carving:
                self.occ_pts_local = self._carve_static_occ(self.grid)
                if len(self.occ_pts_local) >= 24:
                    pts_rep = np.repeat(self.occ_pts_local.astype(np.float64), max(1, self.min_hits), axis=0)
                    self.grid = GridMap.build(pts_rep, res=self.res, min_hits=self.min_hits)
            else:
                self.occ_pts_local = _grid_occ_pts(self.grid, dtype=np.float32)
            self.pyr = BnBPyramidU8(self.grid, sigma=pyr_sigma, max_depth=pyr_depth)
        if len(self.keyframes) > 3:
            n_kf = len(self.keyframes)
            self.keyframes = [self.keyframes[0], self.keyframes[n_kf // 2], self.keyframes[-1]]
        self.raw_scans = []
        self.grid = None
        return (time.time() - t0) * 1e3

    def get_eval_grid(self):
        """Lazily build temporary local GridMap from compact occ_pts_local only when B&B matches."""
        if self.grid is not None:
            return self.grid
        if len(self.occ_pts_local) < 8:
            return None
        pts_rep = np.repeat(self.occ_pts_local.astype(np.float64), max(1, self.min_hits), axis=0)
        return GridMap.build(pts_rep, res=self.res, min_hits=self.min_hits)

    def ram_bytes(self):
        b = self.occ_pts_local.nbytes
        for _, _, L in self.keyframes:
            b += L.nbytes
        for _, L in self.raw_scans:
            b += L.nbytes
        if self.grid is not None:
            for attr in ("occ", "dist", "near", "normal", "linear", "cellpt"):
                arr = getattr(self.grid, attr, None)
                if arr is not None:
                    b += arr.nbytes
        if self.pyr is not None:
            b += int(self.pyr.ram_kb * 1024.0)
        return b


class SubmapAutoMap(object):
    """Opt-in Cartographer / SLAM-Toolbox-style 2D Submap-Chained Pose-Graph AutoMap (Python 3.6.9).

    Combines:
      - Cartographer two-active-submap overlap + hit/miss log-odds bystander carving
      - Spatial-novelty submap spawn guard (>= novelty_dist_m [4.5 m] from existing submaps OR
        recent ICP inlier fraction < novelty_inl_thr [0.65]) preventing single-room over-spawning
      - Compact uint8 BnBPyramidU8 loop-closure search + 72-bin polar-envelope anti-alias gate
      - lc.solve_pose_graph_4dof (Canonicalized PCM + GNC-TLS) backend optimization
      - Atomic .npz pose-graph serialization/reload + 360-deg multi-session global relocalization."""

    def __init__(self, res=0.05, min_hits=2, submap_dist_m=7.5, submap_max_scans=50,
                 submap_min_scans=16, refresh_every=8, lc_search_r=7.0, bnb_xy=3.4,
                 bnb_yaw_deg=45.0, max_cand_submaps=4, solver_method="pcm_gnc_tls",
                 use_polar_gate=True, use_carving=True, icp_kernel="gm",
                 novelty_dist_m=4.5, novelty_inl_thr=0.65, max_history=600):
        res_f = float(res)
        self.res = res_f if (math.isfinite(res_f) and res_f > 0.0) else 0.05
        self.min_hits = max(1, int(min_hits))
        sd_f = float(submap_dist_m)
        self.submap_dist_m = sd_f if (math.isfinite(sd_f) and sd_f > 0.2) else 7.5
        self.submap_max_scans = max(8, int(submap_max_scans))
        self.submap_min_scans = max(4, min(int(submap_min_scans), self.submap_max_scans))
        self.refresh_every = max(1, int(refresh_every))
        lcr_f = float(lc_search_r)
        self.lc_search_r = lcr_f if (math.isfinite(lcr_f) and lcr_f > 0.0) else 7.0
        bxy_f = float(bnb_xy)
        self.bnb_xy = bxy_f if (math.isfinite(bxy_f) and bxy_f >= 0.0) else 3.4
        byw_f = float(bnb_yaw_deg)
        self.bnb_yaw_deg = byw_f if (math.isfinite(byw_f) and byw_f >= 0.0) else 45.0
        self.max_cand_submaps = max(1, int(max_cand_submaps))
        self.solver_method = str(solver_method)
        self.use_polar_gate = bool(use_polar_gate)
        self.use_carving = bool(use_carving)
        self.icp_kernel = str(icp_kernel)
        nd_f = float(novelty_dist_m)
        self.novelty_dist_m = max(0.0, nd_f) if math.isfinite(nd_f) else 4.5
        ni_f = float(novelty_inl_thr)
        self.novelty_inl_thr = max(0.0, min(1.0, ni_f)) if math.isfinite(ni_f) else 0.65
        # Bound per-scan history & telemetry rings by default (600 scans = 100 s @ 6 Hz) so live
        # Jetson flights stay O(1) RAM forever; pass max_history=None for unbounded offline replay.
        if max_history is None:
            self.max_history = None
        else:
            try:
                mh_f = float(max_history)
                self.max_history = (
                    min(max(1, int(mh_f)), 1000000) if (math.isfinite(mh_f) and mh_f > 0.0) else 600
                )
            except (TypeError, ValueError):
                self.max_history = 600

        def _hist():
            return deque(maxlen=self.max_history) if self.max_history is not None else []

        self.submaps = []
        self.active_ids = []
        self.odo_edges = []
        self.loop_edges = []
        self.accepted_loops = []
        self.scan_owner = _hist()
        self._last_odom = None
        self._cur_world = np.zeros(3, dtype=np.float64)
        self._recent_inls = []

        self.t_icp_ms = _hist()
        self.t_grid_ms = _hist()
        self.t_freeze_ms = _hist()
        self.t_lc_search_ms = _hist()
        self.t_spa_ms = _hist()
        self.n_lc_checks = 0
        self.n_spa_runs = 0

    def step(self, scan_idx, L_body, odom_pose):
        try:
            odom = np.asarray(odom_pose, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return self._cur_world.copy()
        if not np.all(np.isfinite(odom)):
            return self._cur_world.copy()
        L_arr = _clean_scan_2d(L_body, dtype=np.float32)

        if self._last_odom is None or not self.active_ids:
            self._last_odom = odom.copy()
            self._cur_world = odom.copy()
            new_sid = len(self.submaps)
            s0 = Submap2D(new_sid, self._cur_world, res=self.res, min_hits=self.min_hits,
                          max_scan_refs=self.max_history)
            s0.add_scan(scan_idx, L_arr, np.zeros(3, dtype=np.float64), is_primary=True,
                        max_raw_scans=max(self.submap_max_scans, 60))
            self.t_grid_ms.append(s0.rebuild_grid(min_hits=1))
            self.submaps.append(s0)
            self.active_ids = [new_sid]
            self.scan_owner.append((new_sid, np.zeros(3, dtype=np.float64)))
            self._recent_inls = []
            return self._cur_world.copy()

        delta_odom = _se2_rel(self._last_odom, odom)
        self._last_odom = odom.copy()
        prior_world = _se2_compose(self._cur_world, delta_odom)

        front = self.submaps[self.active_ids[0]]
        prior_local = _se2_rel(front.T_world, prior_world)

        T_local_front = prior_local
        scan_inl = None
        if front.grid is not None and front.n_scans >= 3 and len(L_arr) >= 20:
            t0 = time.time()
            fx = icp(front.grid, L_arr, prior_local, kernel=self.icp_kernel, zhang_remap=True)
            self.t_icp_ms.append((time.time() - t0) * 1e3)
            if fx is not None and fx["n"] >= 18:
                scan_inl = float(fx["inl"])
                if fx["inl"] >= 0.45:
                    d_step = math.hypot(fx["pose"][0] - prior_local[0], fx["pose"][1] - prior_local[1])
                    da_step = abs(_wrap_scalar(fx["pose"][2] - prior_local[2]))
                    if fx["rank"] == 3 and d_step <= 0.35 and da_step <= math.radians(8.0):
                        T_local_front = fx["pose"].copy()
                    elif fx["rank"] == 2 and d_step <= 0.25 and da_step <= math.radians(5.0):
                        T_local_front = fx["pose"].copy()
            else:
                scan_inl = 0.0
        if scan_inl is not None and math.isfinite(scan_inl):
            self._recent_inls.append(scan_inl)
            if len(self._recent_inls) > 5:
                self._recent_inls.pop(0)

        self._cur_world = _se2_compose(front.T_world, T_local_front)
        raw_cap = max(self.submap_max_scans, 60)
        # Allow a long-lived single-room submap to keep absorbing novel wall views (scan_inl < 0.85)
        # up to 2.5x submap_max_scans while skipping redundant identical-spot scans to keep RAM/CPU O(1).
        front_cap = max(int(2.5 * self.submap_max_scans), 140) if (scan_inl is None or scan_inl < 0.85) else raw_cap
        n_raw_before = len(front.raw_scans)
        front.add_scan(scan_idx, L_arr, T_local_front, is_primary=True, max_raw_scans=front_cap)

        if len(self.active_ids) >= 2:
            back = self.submaps[self.active_ids[1]]
            T_local_back = _se2_rel(back.T_world, self._cur_world)
            back.add_scan(scan_idx, L_arr, T_local_back, is_primary=False, max_raw_scans=raw_cap)
            if back.n_scans % self.refresh_every == 0 and len(back.raw_scans) > 0:
                self.t_grid_ms.append(back.rebuild_grid())

        if len(front.raw_scans) > n_raw_before and (len(front.raw_scans) % self.refresh_every == 0 or len(front.raw_scans) == front_cap):
            self.t_grid_ms.append(front.rebuild_grid())
        elif front.grid is None and len(front.raw_scans) > 0:
            self.t_grid_ms.append(front.rebuild_grid())

        self.scan_owner.append((front.sid, T_local_front.copy()))

        if len(self.active_ids) == 1:
            half_ready = (front.dist_m >= 0.5 * self.submap_dist_m or front.n_scans >= self.submap_max_scans // 2)
            if half_ready and front.n_scans >= max(8, self.submap_min_scans // 2):
                d_front = math.hypot(self._cur_world[0] - front.T_world[0], self._cur_world[1] - front.T_world[1])
                d_nearest = min(
                    math.hypot(self._cur_world[0] - sm.T_world[0], self._cur_world[1] - sm.T_world[1])
                    for sm in self.submaps
                )
                recent_inl = float(np.median(self._recent_inls)) if self._recent_inls else 1.0
                # Allow spawning on genuine spatial novelty (>= novelty_dist_m from all existing submaps
                # OR scan match drop < novelty_inl_thr) OR when returning >= novelty_dist_m from `front`
                # into an older frozen submap (sid <= front.sid - 2) so multi-room loops still close!
                revisiting_old = (
                    d_front >= self.novelty_dist_m
                    and any(
                        sm.frozen and (front.sid - sm.sid) >= 2
                        and math.hypot(self._cur_world[0] - sm.T_world[0], self._cur_world[1] - sm.T_world[1]) < self.novelty_dist_m
                        for sm in self.submaps
                    )
                )
                is_novel = (
                    self.novelty_dist_m <= 0.0
                    or d_nearest >= self.novelty_dist_m
                    or (d_nearest >= 0.45 * self.novelty_dist_m and recent_inl < self.novelty_inl_thr)
                    or revisiting_old
                )
                if is_novel:
                    new_id = len(self.submaps)
                    s_new = Submap2D(new_id, self._cur_world.copy(), res=self.res, min_hits=self.min_hits,
                                     max_scan_refs=self.max_history)
                    s_new.add_scan(scan_idx, L_arr, np.zeros(3, dtype=np.float64), is_primary=False,
                                   max_raw_scans=raw_cap)
                    self.submaps.append(s_new)
                    self.active_ids.append(new_id)
                    rel_o = _se2_rel(front.T_world, s_new.T_world)
                    self.odo_edges.append((front.sid, new_id, rel_o, max(front.dist_m, 0.25), front.yaw_acc))

        mature = (front.dist_m >= self.submap_dist_m or front.n_scans >= self.submap_max_scans)
        if mature and front.n_scans >= self.submap_min_scans and len(self.active_ids) >= 2:
            self.t_freeze_ms.append(front.freeze(use_carving=self.use_carving))
            nxt = self.submaps[self.active_ids[1]]
            if nxt.grid is None:
                self.t_grid_ms.append(nxt.rebuild_grid())
            self.active_ids = [self.active_ids[1]]
            self._recent_inls = []
            new_loops = self._detect_loops_for_submap(front.sid)
            if new_loops > 0:
                self.optimize_graph()
                last_sid, last_loc = self.scan_owner[-1]
                self._cur_world = _se2_compose(self.submaps[last_sid].T_world, last_loc)

        return self._cur_world.copy()

    def finish(self, run_final_lc=True):
        for sid in list(self.active_ids):
            sm = self.submaps[sid]
            if not sm.frozen and sm.n_scans >= 4:
                self.t_freeze_ms.append(sm.freeze(use_carving=self.use_carving))
                if run_final_lc:
                    self._detect_loops_for_submap(sid)
        self.active_ids = []
        if len(self.loop_edges) > 0:
            self.optimize_graph()

    def _detect_loops_for_submap(self, sid_k):
        """Bounded K-nearest frozen submap loop search via compact uint8 B&B + lazy ICP + polar gate."""
        if sid_k < 0 or sid_k >= len(self.submaps):
            return 0
        sk = self.submaps[sid_k]
        if not sk.keyframes:
            return 0
        probe_kfs = sk.keyframes[:3]

        cands = []
        for sj in self.submaps:
            if not sj.frozen or sj.pyr is None:
                continue
            if sid_k - sj.sid < 2:
                continue
            d_open = math.hypot(sk.T_world[0] - sj.T_world[0], sk.T_world[1] - sj.T_world[1])
            if d_open <= self.lc_search_r:
                cands.append((d_open, sj))
        if not cands:
            return 0
        cands.sort(key=lambda x: x[0])
        selected = [sj for _, sj in cands[:self.max_cand_submaps]]

        t0 = time.time()
        added = 0
        for sj in selected:
            sj_grid = None
            pair_edges = 0
            for _sidx, T_kf_local, L_kf in probe_kfs:
                self.n_lc_checks += 1
                step_c = max(1, len(L_kf) // 100)
                L_c = L_kf[::step_c]
                T_kf_world = _se2_compose(sk.T_world, T_kf_local)
                prior_in_j = _se2_rel(sj.T_world, T_kf_world)

                rb = bnb_u8_search(
                    sj.pyr, L_c, prior_in_j,
                    xy=self.bnb_xy, yaw_deg=self.bnb_yaw_deg,
                    ang_step_deg=3.0 if self.bnb_yaw_deg <= 60.0 else 6.0,
                    h_leaf=1, min_score_frac=0.45,
                )
                if not rb["matched"]:
                    continue
                if sj_grid is None:
                    sj_grid = sj.get_eval_grid()
                    if sj_grid is None:
                        break
                fx1 = icp(sj_grid, L_kf, rb["pose"], kernel="cauchy", zhang_remap=True)
                if fx1 is None or fx1["rank"] != 3 or fx1["n"] < 24:
                    continue
                fx2 = icp(sj_grid, L_kf, fx1["pose"], kernel="gm", zhang_remap=True)
                fx = fx2 if (fx2 is not None and fx2["rank"] == 3 and fx2["n"] >= 24) else fx1

                lxy = fx.get("lxy")
                lxy0 = float(lxy[0]) if (lxy is not None and math.isfinite(float(lxy[0]))) else 0.0
                if lxy0 < 14.0:
                    continue
                mt = _scan_polar_metrics(sj_grid, L_kf, fx["pose"])
                if mt["inl10"] < 0.56 or mt["med_res"] > 0.060 or mt["az_sectors"] < 5:
                    continue
                if self.use_polar_gate:
                    if mt["polar_nb"] < 14 or mt["polar_pierce"] > 0.16 or mt["polar_miss_env"] > 0.26:
                        continue

                T_j_to_k = _se2_compose(fx["pose"], _se2_inv(T_kf_local))
                self.loop_edges.append((sj.sid, sid_k, T_j_to_k, {
                    "inl10": float(mt["inl10"]), "med_res": float(mt["med_res"]),
                    "miss_env": float(mt["polar_miss_env"]),
                }))
                added += 1
                pair_edges += 1
                if pair_edges >= 2:
                    break

        self.t_lc_search_ms.append((time.time() - t0) * 1e3)
        return added

    def optimize_graph(self, extra_loops=None, method=None):
        n = len(self.submaps)
        if n <= 1:
            return np.zeros(0, dtype=bool)
        all_loops = list(self.loop_edges)
        if extra_loops:
            all_loops.extend(extra_loops)
        if not all_loops:
            return np.zeros(0, dtype=bool)

        try:
            import lc as _lc_mod
        except ImportError:
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            import lc as _lc_mod

        t0 = time.time()
        X0 = np.zeros((n, 4), dtype=np.float64)
        X0[0, 0], X0[0, 1], X0[0, 3] = (
            self.submaps[0].T_world[0], self.submaps[0].T_world[1], self.submaps[0].T_world[2],
        )
        odo_dp = np.zeros((n - 1, 3), dtype=np.float64)
        odo_dy = np.zeros(n - 1, dtype=np.float64)
        odo_st = np.zeros(n - 1, dtype=np.float64)
        odo_sy = np.zeros(n - 1, dtype=np.float64)

        edge_map = {a: (rel, dm, ya) for (a, _b, rel, dm, ya) in self.odo_edges}
        for i in range(n - 1):
            if i in edge_map:
                rel, dm, ya = edge_map[i]
            else:
                rel = _se2_rel(self.submaps[i].T_world, self.submaps[i + 1].T_world)
                dm = max(math.hypot(rel[0], rel[1]), 0.25)
                ya = abs(rel[2])
            odo_dp[i, 0], odo_dp[i, 1], odo_dp[i, 2] = rel[0], rel[1], 0.0
            odo_dy[i] = rel[2]
            odo_st[i] = max(0.05, 0.035 * dm)
            odo_sy[i] = max(math.radians(0.8), math.radians(0.35) * dm + 0.03 * ya)
            nxt = _se2_compose([X0[i, 0], X0[i, 1], X0[i, 3]], rel)
            X0[i + 1, 0], X0[i + 1, 1], X0[i + 1, 3] = nxt[0], nxt[1], nxt[2]

        loops_4d = []
        for (sj_id, sk_id, rel, _meta) in all_loops:
            sj_i, sk_i = int(sj_id), int(sk_id)
            if not (0 <= sj_i < n and 0 <= sk_i < n and sj_i != sk_i):
                continue
            rx_, ry_, ryaw_ = float(rel[0]), float(rel[1]), float(rel[2])
            if not (math.isfinite(rx_) and math.isfinite(ry_) and math.isfinite(ryaw_)):
                continue
            loops_4d.append((
                sj_i, sk_i,
                np.array([rx_, ry_, 0.0], dtype=np.float64),
                ryaw_, 0.06, math.radians(1.5),
            ))
        if not loops_4d:
            return np.zeros(0, dtype=bool)

        m_use = self.solver_method if method is None else str(method)
        X_opt, keep = _lc_mod.solve_pose_graph_4dof(
            X0, odo_dp, odo_dy, odo_st, odo_sy, loops_4d,
            gate=4.5, method=m_use, pcm_thr_m=0.85, pcm_thr_yaw_deg=12.0,
        )
        if np.all(np.isfinite(X_opt)):
            for i in range(n):
                self.submaps[i].T_world = np.array(
                    [X_opt[i, 0], X_opt[i, 1], _wrap_scalar(X_opt[i, 3])], dtype=np.float64,
                )
        self.accepted_loops = keep
        self.t_spa_ms.append((time.time() - t0) * 1e3)
        self.n_spa_runs += 1
        return keep

    def trajectory_world(self):
        out = np.empty((len(self.scan_owner), 3), dtype=np.float64)
        for i, (sid, T_loc) in enumerate(self.scan_owner):
            out[i] = _se2_compose(self.submaps[sid].T_world, T_loc)
        return out

    def stitch_global_grid(self, min_hits=2):
        t0 = time.time()
        pts_all = []
        for sm in self.submaps:
            if len(sm.occ_pts_local) > 0:
                pts_all.append(_pts_world_2d(sm.occ_pts_local, sm.T_world))
            elif sm.grid is not None and int(sm.grid.occ.sum()) > 0:
                pts_all.append(_pts_world_2d(_grid_occ_pts(sm.grid, dtype=np.float32), sm.T_world))
        pts_all = [p for p in pts_all if len(p) > 0]
        if not pts_all:
            return None, 0.0
        pts = np.concatenate(pts_all, axis=0)
        mh = max(1, int(min_hits))
        pts_rep = np.repeat(pts, mh, axis=0)
        g = GridMap.build(pts_rep, res=self.res, min_hits=mh)
        return g, (time.time() - t0) * 1e3

    def total_ram_mb(self):
        return float(sum(sm.ram_bytes() for sm in self.submaps)) / (1024.0 * 1024.0)

    def save_graph(self, path):
        """Atomically persist the submap pose-graph + compact local occupied points to .npz."""
        t0 = time.time()
        sub_poses = (np.array([sm.T_world for sm in self.submaps], dtype=np.float64)
                     if self.submaps else np.zeros((0, 3), dtype=np.float64))
        occ_chunks = []
        occ_offsets = [0]
        for sm in self.submaps:
            if len(sm.occ_pts_local) > 0:
                p = sm.occ_pts_local.astype(np.float32)
            elif sm.grid is not None and int(sm.grid.occ.sum()) > 0:
                p = _grid_occ_pts(sm.grid, dtype=np.float32)
            else:
                p = np.zeros((0, 2), dtype=np.float32)
            occ_chunks.append(p)
            occ_offsets.append(occ_offsets[-1] + len(p))
        occ_cat = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, 2), dtype=np.float32)
        odo_arr = (np.array([[a, b, r[0], r[1], r[2], dm, ya] for (a, b, r, dm, ya) in self.odo_edges], dtype=np.float64)
                   if self.odo_edges else np.zeros((0, 7), dtype=np.float64))
        acc_loops = []
        for idx_l, (sj, sk, rel, _m) in enumerate(self.loop_edges):
            if idx_l < len(self.accepted_loops) and not bool(self.accepted_loops[idx_l]):
                continue
            acc_loops.append([sj, sk, rel[0], rel[1], rel[2]])
        loop_arr = np.array(acc_loops, dtype=np.float64) if acc_loops else np.zeros((0, 5), dtype=np.float64)
        tmp_path = path + ".tmp.npz"
        try:
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(
                    fh, res=np.array(self.res), min_hits=np.array(self.min_hits),
                    sub_poses=sub_poses, occ_cat=occ_cat, occ_offsets=np.array(occ_offsets, dtype=np.int32),
                    odo_edges=odo_arr, loop_edges=loop_arr,
                )
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        return (time.time() - t0) * 1e3, os.path.getsize(path) / 1024.0

    @classmethod
    def load_graph(cls, path, pyr_sigma=0.22, pyr_depth=4, max_history=600):
        """Reload a saved SubmapAutoMap .npz graph and rebuild lean uint8 pyramids only."""
        t0 = time.time()
        with np.load(path) as z:
            res = float(z["res"])
            min_hits = int(z["min_hits"])
            sub_poses = z["sub_poses"].astype(np.float64)
            occ_cat = z["occ_cat"].astype(np.float32)
            occ_offsets = z["occ_offsets"].astype(np.int32)
            odo_arr = z["odo_edges"].astype(np.float64)
            loop_arr = z["loop_edges"].astype(np.float64)
        obj = cls(res=res, min_hits=min_hits, max_history=max_history)
        n_sub = len(sub_poses)
        for i in range(n_sub):
            sm = Submap2D(i, sub_poses[i], res=res, min_hits=min_hits, max_scan_refs=obj.max_history)
            i0 = int(occ_offsets[i]) if i < len(occ_offsets) else 0
            i1 = int(occ_offsets[i + 1]) if (i + 1) < len(occ_offsets) else i0
            pts_i = _clean_scan_2d(occ_cat[i0:i1], dtype=np.float32)
            sm.occ_pts_local = pts_i.copy()
            sm.frozen = True
            if len(pts_i) >= 8:
                pts_rep = np.repeat(pts_i.astype(np.float64), max(1, min_hits), axis=0)
                g_tmp = GridMap.build(pts_rep, res=res, min_hits=min_hits)
                sm.pyr = BnBPyramidU8(g_tmp, sigma=pyr_sigma, max_depth=pyr_depth)
            obj.submaps.append(sm)
        for row in odo_arr:
            if len(row) >= 7 and np.all(np.isfinite(row[:7])):
                obj.odo_edges.append((
                    int(row[0]), int(row[1]),
                    np.array(row[2:5], dtype=np.float64), float(row[5]), float(row[6]),
                ))
        for row in loop_arr:
            if len(row) >= 5 and np.all(np.isfinite(row[:5])):
                obj.loop_edges.append((int(row[0]), int(row[1]), np.array(row[2:5], dtype=np.float64), {}))
        obj.accepted_loops = np.ones(len(obj.loop_edges), dtype=bool)
        return obj, (time.time() - t0) * 1e3

    def relocalize_global(self, probe_scans, probe_ekfs):
        """Multi-session 360-deg global relocalization against all frozen uint8 submaps."""
        t0 = time.time()
        if not self.submaps or not probe_scans or not probe_ekfs or len(probe_ekfs) < len(probe_scans):
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}
        L0 = _clean_scan_2d(probe_scans[0], dtype=np.float64)
        if len(L0) < 24:
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}
        try:
            ekf_arr = np.asarray(probe_ekfs, dtype=np.float64)
        except (TypeError, ValueError):
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}
        if ekf_arr.ndim != 2 or ekf_arr.shape[1] < 3 or not np.all(np.isfinite(ekf_arr[:len(probe_scans), :3])):
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}

        step0 = max(1, len(L0) // 100)
        L0_c = L0[::step0]
        best = None
        for sm in self.submaps:
            if sm.pyr is None:
                continue
            rb = bnb_u8_search(
                sm.pyr, L0_c, np.zeros(3, dtype=np.float64),
                xy=4.0, yaw_deg=180.0, ang_step_deg=6.0, h_leaf=2,
                min_score_frac=0.48, return_topk=3,
            )
            if not rb["matched"]:
                continue
            sm_grid = sm.get_eval_grid()
            if sm_grid is None:
                continue
            for sd in rb["topk_poses"]:
                fx = icp(sm_grid, L0, sd, kernel="cauchy", zhang_remap=True)
                if fx is None or fx["rank"] != 3 or fx["n"] < 24:
                    continue
                mt = _scan_polar_metrics(sm_grid, L0, fx["pose"])
                if mt["inl10"] < 0.55 or mt["med_res"] > 0.060 or mt["polar_miss_env"] > 0.26:
                    continue
                p0_loc = fx["pose"]
                n_ag = 1
                inls = [mt["inl10"]]
                for k in range(1, len(probe_scans)):
                    Lk = _clean_scan_2d(probe_scans[k], dtype=np.float64)
                    if len(Lk) < 24:
                        continue
                    d_e = _se2_rel(ekf_arr[0, :3], ekf_arr[k, :3])
                    pr_k = _se2_compose(p0_loc, d_e)
                    fxk = icp(sm_grid, Lk, pr_k, kernel="gm", zhang_remap=True)
                    if fxk is not None and fxk["rank"] == 3 and fxk["inl"] >= 0.55:
                        if math.hypot(fxk["pose"][0] - pr_k[0], fxk["pose"][1] - pr_k[1]) <= 0.25:
                            n_ag += 1
                            inls.append(float(fxk["inl"]))
                if n_ag >= min(3, len(probe_scans)):
                    sc = float(np.mean(inls)) - 2.0 * mt["med_res"]
                    if best is None or sc > best[0]:
                        p_world = _se2_compose(sm.T_world, p0_loc)
                        best = (sc, {
                            "matched": True, "submap_id": sm.sid,
                            "pose_world": p_world, "score": float(np.mean(inls)),
                            "n_agree": n_ag, "elapsed_ms": (time.time() - t0) * 1e3,
                        })
        if best is None:
            return {"matched": False, "elapsed_ms": (time.time() - t0) * 1e3}
        out = dict(best[1])
        out["elapsed_ms"] = (time.time() - t0) * 1e3
        return out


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
