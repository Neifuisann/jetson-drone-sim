#!/usr/bin/env python3
"""What RTH would aim at: home corrected by the home picture (home_anchor.py), by the picture chain (trail_anchor.py), or by both.

  scripts/ros.sh python3 real/laptop/analysis/trail_anchor_replay.py <truth_dir> [rec_...] [--set kf_m=1.5 ...] [--mirror]

truth_dir holds one <rec>.npz per flight (t, pose x y yaw FLU, good, rank) = the lidar track against the hall map (lidar_truth.py).
The real classes get the flown scans and the flown EKF poses. Error = |EKF drift since the first 6 s - published err|, once back within
2 m of the start after being over 4 m away. "nothing" = the EKF alone. --mirror: every picture is mirrored, nothing should be accepted.
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for d in ("real/jetson", "real/laptop", "real/loopclose"):
    sys.path.insert(0, os.path.join(ROOT, d))
import home_anchor  # noqa: E402
import lidar_truth as lt  # noqa: E402
import trail_anchor  # noqa: E402


# Reference tracks that are wrong near home. 092257 (flight #12.3): it says 0.41 m from take-off, the scans say 1.27 m (56 % of the points
# fit, 13 % at the reference) and the pilot saw 1.1 m.
WRONG_REF = ("rec_20261223_133433", "rec_20261220_092257")


def replay(rec, truth, opts, mirror=False):
    z = np.load(truth, allow_pickle=True)
    g = z["good"].astype(bool) & (z["rank"] >= 3)
    tt, P = z["t"][g], z["pose"][g]
    if len(tt) < 20:
        return None
    bag = glob.glob(os.path.join(ROOT, "data_bench/flight_sessions/*/jetson", rec)) + glob.glob(os.path.join(ROOT, "data_bench/flight_sessions/*", rec))
    run = lt.load(bag[0])
    T, E, LL = run["t"], np.asarray(run["ekf"], float), run["L"]
    ha, ta = home_anchor.HomeScanAnchor(), trail_anchor.TrailAnchor(**opts)
    if mirror:
        b = ta._build
        ta._build = lambda pts, **k: b(pts * np.array([1.0, -1.0]), **k)
    out, ms = [], []
    for i in range(len(T)):
        j = max(0, i - 2)
        sp = math.hypot(E[i, 0] - E[j, 0], E[i, 1] - E[j, 1]) / max(T[i] - T[j], 1e-3) if i else 0.0
        if not len(LL[i]):
            continue
        ne, yaw = (E[i, 0], -E[i, 1]), -E[i, 2]
        ha.on_scan(T[i], LL[i], ne, yaw, E[i, 3], sp, True)
        w = time.perf_counter()
        did = ta.on_scan(T[i], LL[i], ne, yaw, E[i, 3], True)
        if did in ("fix", "refused", "none"):
            ms.append((time.perf_counter() - w) * 1e3)
        h, r = ha.status(T[i]), ta.status(T[i])
        eh = (h["err_n"], -h["err_e"]) if h["ok"] else (np.nan, np.nan)
        er = (r["err_n"], -r["err_e"]) if r["ok"] else (np.nan, np.nan)
        out.append((T[i], E[i, 0], E[i, 1], E[i, 2]) + eh + er)
    A = np.array(out)
    m = (tt >= A[0, 0]) & (tt <= A[-1, 0])
    tt, P = tt[m], P[m]
    k = (tt - tt[0] < 6) | (np.arange(len(tt)) < 4)
    yaw = np.interp(tt, A[:, 0], np.unwrap(A[:, 3]))
    X = np.c_[np.interp(tt, A[:, 0], A[:, 1]), np.interp(tt, A[:, 0], A[:, 2])]
    a = np.angle(np.exp(1j * (P[k, 2] - yaw[k])).mean())
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    W = X.dot(R.T)
    drift = W + (P[k, :2] - W[k]).mean(0) - P[:, :2]
    ix = np.clip(np.searchsorted(A[:, 0], tt), 0, len(A) - 1)
    eh, er = A[ix, 4:6].dot(R.T), A[ix, 6:8].dot(R.T)
    D = np.hypot(*(P[:, :2] - P[k, :2].mean(0)).T)
    far = np.flatnonzero(D > 4)
    near = (np.arange(len(tt)) > (far[-1] if len(far) else 10 ** 9)) & (D < 2)
    back = np.arange(len(tt)) > (int(np.argmax(D)) if len(far) else 10 ** 9)
    both = np.where(np.isfinite(eh), eh, er)
    res = {}
    for n, e in (("nothing", np.zeros_like(drift)), ("home picture", eh), ("chain", er), ("both", both)):
        x = np.hypot(*(drift - np.nan_to_num(e)).T)
        res[n] = (np.median(x[near]) if near.any() else np.nan, x[near][-1] if near.any() else np.nan, np.percentile(x[back], 90) if back.any() else np.nan)
    return res, len(ta.kf), ta.n_fix, (np.median(ms), max(ms)) if ms else (0, 0), D.max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth_dir")
    ap.add_argument("recs", nargs="*")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()
    opts = dict((k, float(v)) for k, v in (s.split("=") for s in a.set))
    R = []
    for f in sorted(glob.glob(os.path.join(a.truth_dir, "*.npz"))):
        rec = os.path.basename(f)[:-4]
        if (a.recs and rec not in a.recs) or rec in WRONG_REF:
            continue
        r = replay(rec, f, opts, a.mirror)
        if r is None:
            continue
        res, nk, nf, ms, far = r
        print("%s %4.1f m away, %3d pictures %3d fixes %.0f/%.0f ms | median, last (m): %s" % (
            rec[4:], far, nk, nf, ms[0], ms[1], " | ".join("%s %.2f %.2f" % (n, v[0], v[1]) for n, v in res.items())), flush=True)
        R.append([v for n in ("nothing", "home picture", "chain", "both") for v in res[n]])
    R = np.array(R)
    R = R[np.isfinite(R[:, 0])]
    for i, n in enumerate(("nothing", "home picture", "chain", "both")):
        x = R[:, 3 * i:3 * i + 3]
        print("%-13s %d flights | home median %.2f mean %.2f worst %.2f | last value median %.2f worst %.2f, over 0.5 m %d | way back p90 %.2f" % (
            n, len(x), np.median(x[:, 0]), x[:, 0].mean(), x[:, 0].max(), np.median(x[:, 1]), x[:, 1].max(), (x[:, 1] > .5).sum(), np.median(x[:, 2])))


if __name__ == "__main__":
    main()
