#!/usr/bin/env python3
"""Map of a long way (A to B, 100 m) from one recording that goes there and back, joined to the hall map.

Usage:
  scripts/ros.sh python3 real/laptop/route_map.py <bag folder> --hall <hall map.npz> --out <new map.npz>
Carry or fly the drone from the usual take-off spot to B and back to the start, at walking speed or slower, lidar level and free.
Why there and back: hall_map_build.py needs a map to start from, and beyond the hall there is none. So:
  1. lidar odometry on its own wall patches (gauss_odom.py), motion between scans from the EKF. On the way back it sees the walls
     of the way out again
  2. hall_map_build.adjust: all half seconds of the recording moved together until the walls of both directions are one wall
  3. the start is found in the hall map (learn_spot.py) and the rest is hung on there; hall walls stay as they are
It prints how well the two directions agree: that is the check that the map is good, there is no tape measure in it.
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "loopclose"), os.path.join(HERE, "..", "jetson")]
import hall_map_build as hb  # noqa: E402
from gauss_odom import GaussOdom  # noqa: E402
from lidar_truth import compose, inv, keyframes, window  # noqa: E402

wrap = hb.wrap


def track(run, **kw):
    """Lidar odometry over the whole recording: pose (N, 3) at every scan, in the frame of the EKF at the start."""
    t, E, g, P = run["t"], run["ekf"], GaussOdom(**kw), []
    g.reset(t[0], E[0, :3])
    for i in range(len(t)):
        vel, dy = None, 0.0
        if i:
            dt = max(t[i] - t[i - 1], 1e-3)
            d = compose(inv(E[i - 1, :3]), E[i, :3])
            dy = float(wrap(E[i, 2] - E[i - 1, 2]))
            c, s = math.cos(g.x[2]), math.sin(g.x[2])
            v = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) / dt
            vel = v if np.hypot(*v) < 3.0 else None      # an EKF jump is not a speed
        P.append(g.step(t[i], run["L"][i], dy, vel=vel, vel_std=0.15)["pose"])
    return np.array(P)


def solve(run, step_s=0.5, min_h=0.4, iters=60):
    """-> keyframe dict as hall_map_build.gather() makes, poses adjusted. z["ref"]: the odometry it started from."""
    P = track(run)
    kf = keyframes(run, step_s, min_h)
    W = [window(run, i, 0.35) for i in kf]
    z = dict(pose=P[kf].copy(), ekf=run["ekf"][kf, :3], t=run["t"][kf], sess=np.zeros(len(kf), int), names=np.array(["route"]),
             bags=np.array([""]), pts=np.concatenate(W), kid=np.concatenate([np.full(len(w), k) for k, w in enumerate(W)]),
             ref=P[kf].copy(), ref_good=np.ones(len(kf), bool))
    return hb.adjust(z, iters=iters)


def both_ways(z):
    """Median distance between walls seen on the way out and the same walls on the way back, m; and the share of wall points it is known for."""
    from scipy.spatial import cKDTree
    far = int(np.argmax(np.hypot(*(z["pose"][:, :2] - z["pose"][0, :2]).T)))
    W, near = hb.world(z["pose"], z["pts"], z["kid"]), np.hypot(*z["pts"].T) < 6.0
    A, B = W[near & (z["kid"] < far)], W[near & (z["kid"] > far)]
    if not len(A) or not len(B):
        return float("nan"), 0.0
    d = cKDTree(A).query(B, distance_upper_bound=1.5)[0]
    k = np.isfinite(d)
    return float(np.median(d[k])) if k.any() else float("nan"), float(k.mean())


def join(z, run, hall):
    """Hang the solved track on the hall map: (GridMap of both, take-off pose in the map). SystemExit when the start is not found for sure."""
    import learn_spot as ls
    views, e0 = ls.views_of(run["t"], run["L"], run["ekf"], run["ekf"][:, 3])
    places = ls.find(hall, views, e0) if views else []
    spots = ls.ps._home_spots(hall)
    if spots is not None:       # the walk starts at a known take-off spot: only places there count, and rivals elsewhere do not
        places = [k for k in places if np.min(np.hypot(spots[:, 0] - k[1][0], spots[:, 1] - k[1][1])) <= ls.ps.HOME_SPOT_M]
    sure = ls.verdict(places)[0] if spots is None else bool(places) and places[0][0] >= 0.15 and ls.verdict(places)[1] >= 0.10
    if len(views) < ls.MIN_VIEWS or not sure:
        raise SystemExit("the start is not found in the hall map for sure: %s" % ls.judge(places, len(views), [])[1])
    # take-off pose by the hall map, and by the solved track at the same moment
    q, k = places[0][1], int(np.argmin(np.hypot(*(z["ekf"][:, :2] - np.array(e0[:2])).T)))
    own = compose(z["pose"][k], compose(inv(z["ekf"][k]), np.array(e0)))
    # that place holds for the scans near take-off: fit the track's first keyframes to the hall walls once more, all together
    T = compose(np.array(q), inv(own))
    near = np.nonzero(np.hypot(*(z["pose"][:, :2] - own[:2]).T) < ls.REACH_M)[0]
    pts = np.concatenate([hb.world(z["pose"], z["pts"][z["kid"] == i], np.full((z["kid"] == i).sum(), i)) for i in near[::2]])
    f = hb.sl.icp(hall, hb.sl.voxel_downsample_2d(pts, 0.10), T)
    if f and f["rank"] == 3 and math.hypot(*(f["pose"][:2] - T[:2])) < 1.0 and abs(wrap(f["pose"][2] - T[2])) < 0.1:
        T = np.asarray(f["pose"], float)
    z["pose"] = np.array([compose(T, p) for p in z["pose"]])
    g, poses, _n = hb.build(z)
    H = hb.sl._grid_occ_pts(hall, dtype=np.float64)
    from scipy.spatial import cKDTree
    R = hb.sl._grid_occ_pts(g, dtype=np.float64)
    R = R[cKDTree(H).query(R)[0] > 0.6]          # hall walls stay as they are
    out = hb.sl.GridMap.build(np.vstack([H, R]), res=0.05, min_hits=1)
    old = np.asarray((hall.extra or {}).get("poses", np.zeros((0, 4))), float).reshape(-1, 4)
    if len(poses) + len(old) > 2000:
        old = old[np.linspace(0, len(old) - 1, max(1, 2000 - len(poses)), dtype=int)] if len(old) else old
    return out, np.vstack([old, poses])[-2000:], compose(T, own)


def main():
    from lidar_truth import load
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--hall", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-h", type=float, default=0.4, help="use only scans above this height, m")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("%s exists" % a.out)
    run, hall = load(a.bag), hb.sl.GridMap.load(a.hall)
    z = solve(run, min_h=a.min_h)
    d, share = both_ways(z)
    print("way out against way back: walls %.2f m apart (median), %.0f %% of them seen twice" % (d, 100 * share))
    g, poses, start = join(z, run, hall)
    far = int(np.argmax(np.hypot(*(z["pose"][:, :2] - start[:2]).T)))
    kw = {k: v for k, v in (hall.extra or {}).items() if k in ("start", "rmax")}
    g.save(a.out, poses=poses, n_sessions=np.array(3), **kw)
    print("take-off at x %.2f y %.2f; farthest point x %.2f y %.2f (%.0f m away): use it as B in a mission with frame \"map\"" % (
        start[0], start[1], z["pose"][far, 0], z["pose"][far, 1], math.hypot(*(z["pose"][far, :2] - start[:2]))))
    print("wrote %s: %d wall cells (hall %d)" % (a.out, int(g.occ.sum()), int(hall.occ.sum())))


if __name__ == "__main__":
    main()
