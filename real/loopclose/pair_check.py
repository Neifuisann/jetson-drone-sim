#!/usr/bin/env python3
"""Short-span consistency of relocalisation fixes against the query's own OpenVINS motion.

  python3 real/loopclose/pair_check.py --ref <query recording's OpenVINS est.txt> <run dir> [...]

Reads <run>/frames.txt (t, state 2 = fixed, camera position in the map frame, ...). OpenVINS is fitted to
the fixes once (SE3, all fixes) to rotate its motion into the map frame. For every pair of fixes 0.5-3 s
apart, err = |(fix_b - fix_a) - R (ov_b - ov_a)|. Over 3 s OpenVINS drifts a few cm at most, so err is the
error of the fixes themselves: a wrong fix shows up as a large err in every pair it is in. Same measure as
the ORB-SLAM3 test B (2026-11-23: unclosed map 7.1 % of pairs > 0.5 m, max 1.85 m; closed map p99 0.22 m,
max 0.41 m). Camera vs IMU position differs by a fixed lever arm (~0.1 m), which rotates with the bench;
over 3 s of walking that adds < 2 cm.
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ref", required=True); p.add_argument("runs", nargs="+")
a = p.parse_args()
e = np.loadtxt(a.ref, comments="#", usecols=range(8), ndmin=2)
for run in a.runs:
    f = np.array([r for r in (l.split() for l in open(run + "/frames.txt")) if len(r) == 9], float)
    f = f[f[:, 1] == 2]
    t, P = f[:, 0], f[:, 2:5]
    Q = np.stack([np.interp(t, e[:, 0], e[:, 5 + i]) for i in range(3)], 1)
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    Rm = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    err = []
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt > 3.0:
                break
            if dt >= 0.5:
                err.append(np.linalg.norm((P[j] - P[i]) - Rm @ (Q[j] - Q[i])))
    err = np.array(err)
    name = run.rstrip("/").split("/")[-1]
    if not len(err):
        print("%-24s no pairs" % name); continue
    print("%-24s %4d pairs  err median %.3f  p90 %.3f  p99 %.3f  max %.2f m  > 0.5 m %.1f %%"
          % (name, len(err), np.median(err), np.percentile(err, 90), np.percentile(err, 99), err.max(), 100 * (err > 0.5).mean()))
