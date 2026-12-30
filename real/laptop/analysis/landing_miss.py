#!/usr/bin/env python3
"""How far from the take-off spot did it really land? From the raw lidar turns of a flight bag, not from the EKF, which is often the thing that is wrong.

  scripts/ros.sh python3 real/laptop/analysis/landing_miss.py data_bench/flight_sessions/<session>/jetson/rec_* ...

The turns of the first hover (as home_anchor.py takes its picture) are laid over those of the last 4 s above 1.0 m, moved by up to 4 m and turned by
up to 12 deg. The best place is where the most points fall within 0.12 m. The way from that hover to the floor is the integrated EKF speed.

Read the two shares: 0.66 against 0.47 for the next best place more than 0.6 m away is a clear answer; two similar numbers mean the hall looks the
same from both places, and the line says "ambiguous". Made for flight #19.2 (2026-12-24): EKF 0.1 m, lidar 1.6 m, pilot "about a meter".
Against the pilot: flights #15, #16 and #12 agree (0.2-0.4 m where the pilot said under 0.4 m or under 1 m, 1.1 m where the pilot said 1.1 m); #17.2 does
not (lidar 3.2 m, pilot 1.2-1.5 m).
"""
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", p) for p in ("laptop", "jetson", "loopclose")]

from home_anchor import HomeScanAnchor, _rot  # noqa: E402
from make_home_anchor_fixture import read_bag, rpy_wxyz  # noqa: E402
from scan_loc import deskew_scan_yaw, level_scan  # noqa: E402

NEAR = 0.12         # m


def load(bag):
    """Rows (t, n, e, yaw, height, speed) and the levelled points of every turn; the local position as (t, n, e, vn, ve, ...)."""
    scans, lp, att, _ = read_bag(bag)
    if len(scans) < 60 or len(lp) < 60 or not len(att):
        return None
    hd = np.unwrap(lp[:, 5])
    rows, pts = [], []
    for t, a0, da, stime, rng in scans:
        i, ia = min(np.searchsorted(lp[:, 0], t), len(lp) - 1), min(np.searchsorted(att[:, 0], t), len(att) - 1)
        roll, pitch = rpy_wxyz(*att[ia, 1:5])
        L, ba = level_scan(rng, a0, da, roll, -pitch, (0.0, 0.0, 0.23), rmin=0.35, rmax=11.5, height=float(lp[i, 6]))
        if 0.03 < stime < 0.5 and len(L):
            L = deskew_scan_yaw(L, ba, (np.interp(t + 0.08, lp[:, 0], hd) - np.interp(t - 0.08, lp[:, 0], hd)) / 0.16, stime, 0.0, 0.5)
        rows.append((t, np.interp(t, lp[:, 0], lp[:, 1]), np.interp(t, lp[:, 0], lp[:, 2]), np.interp(t, lp[:, 0], hd), float(lp[i, 6]),
                     math.hypot(lp[i, 3], lp[i, 4])))
        pts.append(np.asarray(L, float).reshape(-1, 2))
    return np.array(rows), pts, lp


def match(first, last, centre):
    """[(share of points that fit, north error, east error, turn in deg)], the best place first, then others at least 0.6 m away."""
    tree, P = cKDTree(first), last[::max(1, len(last) // 700)] - centre
    D = np.arange(-4.0, 4.01, 0.1)
    G = np.array([(n, w) for n in D for w in D])
    best = np.zeros(len(G))
    turn = np.zeros(len(G))
    for deg in np.arange(-12.0, 12.1, 1.5):
        X = P.dot(_rot(math.radians(deg)).T) + centre
        d = tree.query((X[None] + G[:, None]).reshape(-1, 2), distance_upper_bound=NEAR)[0].reshape(len(G), -1)
        s = (d < NEAR).mean(axis=1)
        better = s > best
        best[better], turn[better] = s[better], deg
    out = []
    for k in np.argsort(-best):
        if all(math.hypot(G[k, 0] + q[1], G[k, 1] - q[2]) > 0.6 for q in out):
            out.append((float(best[k]), -float(G[k, 0]), float(G[k, 1]), float(turn[k])))
        if len(out) == 2:
            break
    return out


def miss(bag):
    got = load(bag)
    if got is None:
        return "no lidar or position in it"
    rows, pts, lp = got
    a = HomeScanAnchor(cap_max_dist_m=0.6, cap_max_speed=0.5, cap_min_scans=8)        # wider than on the drone: only a measurement
    for r, L in zip(rows, pts):
        a.on_scan(r[0], L, r[1:3], r[3], r[4] if math.isfinite(r[4]) else 0.0, r[5], True)
        if a.grid is not None:
            break
    if a.grid is None:
        a.force_finish()
    if a.grid is None:
        return "no still hover after the take-off: no picture to compare with"
    up = [i for i in range(len(rows)) if rows[i, 4] > 1.0 and rows[i, 5] < 0.35][-24:]
    if not up or rows[up[0], 0] - rows[0, 0] < 15.0:
        return "no hover before the landing"
    end = rows[up[-1]]
    here = np.array([end[1], -end[2]])
    last = np.vstack([pts[i].dot(_rot(-rows[i, 3]).T) + np.array([rows[i, 1], -rows[i, 2]]) for i in up])
    m = match(a.pts, last, here)
    down = lp[lp[:, 0] >= end[0]]
    low = np.flatnonzero(down[:, 6] < 0.35)
    if len(low):
        down = down[:low[0] + 1]
    v = np.where(np.isfinite(down[:, 3:5]), down[:, 3:5], 0.0)
    way = (v[1:] * np.diff(down[:, 0])[:, None]).sum(axis=0) if len(down) > 1 else np.zeros(2)
    ekf = np.array([end[1] - a.centre[0], end[2] - a.centre[1]]) + way
    real = ekf - np.array(m[0][1:3])
    clear = m[0][0] >= 0.4 and (len(m) < 2 or m[0][0] >= 1.25 * m[1][0])
    return "landed %.1f m from the take-off spot by the lidar (N %+.1f E %+.1f), %.1f m by the EKF | %.2f of the points fit, next best place %.2f%s" % (
        math.hypot(*real), real[0], real[1], math.hypot(*ekf), m[0][0], m[1][0] if len(m) > 1 else 0.0, "" if clear else " | AMBIGUOUS, do not trust")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for b in sys.argv[1:]:
        try:
            print("%s  %s" % (os.path.basename(b.rstrip("/")), miss(b)), flush=True)
        except (RuntimeError, OSError) as e:
            print("%s  cannot read it: %s" % (os.path.basename(b.rstrip("/")), str(e)[:80]), flush=True)
