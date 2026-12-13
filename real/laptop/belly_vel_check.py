#!/usr/bin/env python3
"""Check the live belly-camera velocity against the FC's EKF after a hand-move test (props off), before flying it.

  python3 real/laptop/belly_vel_check.py [--host jetson] [--since 60]

Pulls the newest belly_vel_<t>.csv and belly_vel_<t>_frames.csv that pos_supervisor.py writes on the Jetson
(~/drone_ws/data/vio_px4/), keeps the last --since seconds, and prints per axis (body forward / right):
  slope      belly = slope x EKF over moving samples (|EKF| > 0.1 m/s). Must be clearly positive on both axes:
             a negative slope is a sign error and must never be flown. 0.8-1.2 is the expected range (log142
             offline: 0.90 / 0.91).
  corr       correlation of the two.
  delay      extra delay of the raw per-frame belly velocity against the EKF, beyond the 0.06 s the supervisor
             already assumes (--belly-lat); positive = belly later still. Within +-0.05 s is fine; otherwise set
             --belly-lat to 0.06 + this.
The test: lift the drone to ~1 m over the floor, move it ~1 m forward and back, ~1 m right and back, then turn it
90 deg each way, slowly (1-2 s per move). The belly velocity is computed and logged even while turned off.
"""
import argparse
import os
import subprocess

import numpy as np


def load(path):
    with open(path) as f:
        hdr = f.readline().strip().split(",")
    rows = []
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if len(p) != len(hdr):
                continue
            rows.append(p)
    return hdr, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="jetson")
    ap.add_argument("--since", type=float, default=60.0)
    ap.add_argument("--dir", default="data_bench/belly_vel_check")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    newest = subprocess.check_output(["ssh", a.host, "ls -t ~/drone_ws/data/vio_px4/belly_vel_*_frames.csv | head -1"]
                                     ).decode().strip()
    main_csv = newest.replace("_frames.csv", ".csv")
    for p in (newest, main_csv):
        subprocess.check_call(["scp", "-q", "%s:%s" % (a.host, p), a.dir + "/"])
    fr_h, fr = load(os.path.join(a.dir, os.path.basename(newest)))
    mh, mr = load(os.path.join(a.dir, os.path.basename(main_csv)))
    F = np.array([[float(x) for x in r[:7]] for r in fr])
    M = np.array([[float(r[mh.index(k)]) for k in ("t", "vf", "vr", "ekf_f", "ekf_r", "h")] for r in mr])
    t_end = M[-1, 0]
    M = M[M[:, 0] > t_end - a.since]
    F = F[F[:, 0] > t_end - a.since]
    ok = np.isfinite(M).all(1)
    print("%s: %d outputs over the last %.0f s, %d usable; height median %.2f m" % (
        os.path.basename(main_csv), len(M), a.since, ok.sum(), np.nanmedian(M[:, 5])))
    for i, name in ((0, "forward"), (1, "right")):
        b, e = M[ok, 1 + i], M[ok, 3 + i]
        mv = np.abs(e) > 0.1
        if mv.sum() < 10:
            print("  %-8s not enough motion (%d samples > 0.1 m/s)" % (name, mv.sum()))
            continue
        slope = np.sum(b[mv] * e[mv]) / np.sum(e[mv] ** 2)
        corr = np.corrcoef(b, e)[0, 1]
        # delay: raw frames vs EKF (interpolated), shifts -0.2..+0.3 s
        te = M[ok, 0]
        best = None
        for d in np.arange(-0.2, 0.3, 0.01):
            ee = np.interp(F[:, 0] + d, te, e)
            fin = np.isfinite(F[:, 1 + i])
            c = np.corrcoef(F[fin, 1 + i], ee[fin])[0, 1]
            if best is None or c > best[1]:
                best = (d, c)
        verdict = "OK" if slope > 0.6 and corr > 0.7 else ("SIGN ERROR - do not fly" if slope < 0 else "CHECK")
        print("  %-8s slope %+.2f, corr %.2f, %d moving samples, extra delay %+.2f s (frames vs EKF corr %.2f) -> %s"
              % (name, slope, corr, mv.sum(), -best[0], best[1], verdict))


if __name__ == "__main__":
    main()
