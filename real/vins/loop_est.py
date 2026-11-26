#!/usr/bin/env python3
"""Dense loop-corrected trajectory for scoring VINS-Fusion with loop_fusion.

  python3 real/vins/loop_est.py <out dir> [...]

loop_fusion's vio_loop.csv holds keyframes only (final pose-graph result), and no keyframes are made
while the bench stands still on the mark at the end, so its last pose is not the end pose. Here each
odometry pose (est_vio.txt) gets the correction T_loop * T_vio^-1 of the nearest earlier keyframe,
and the result replaces est.txt (kept as est_kf.txt). Prints the largest correction applied, which
shows whether any loop closed (0 = none).
"""
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

for d in sys.argv[1:]:
    v = np.loadtxt(d + "/est_vio.txt", ndmin=2)
    kf_src = d + "/est_kf.txt"
    try:
        k = np.loadtxt(kf_src, ndmin=2)
    except OSError:
        k = np.loadtxt(d + "/est.txt", ndmin=2); np.savetxt(kf_src, k, fmt="%.9f")
    # odometry pose at each keyframe time (keyframe stamps are image stamps, same as odometry)
    iv = np.clip(np.searchsorted(v[:, 0], k[:, 0]), 0, len(v) - 1)
    Rl, Rv = R.from_quat(k[:, 1:5]), R.from_quat(v[iv, 1:5])
    Rc = Rl * Rv.inv()
    tc = k[:, 5:8] - Rc.apply(v[iv, 5:8])
    j = np.clip(np.searchsorted(k[:, 0], v[:, 0], side="right") - 1, 0, len(k) - 1)
    Rj = R.from_quat(Rc.as_quat()[j])
    p = Rj.apply(v[:, 5:8]) + tc[j]
    q = (Rj * R.from_quat(v[:, 1:5])).as_quat()
    np.savetxt(d + "/est.txt", np.column_stack([v[:, 0], q, p]), fmt="%.9f",
               header="loop-corrected odometry (real/vins/loop_est.py)")
    ang = np.degrees(Rc.magnitude()); tr = np.linalg.norm(tc - tc[0], axis=1)
    print("%s: %d kf, correction max %.2f m / %.1f deg, at end %.2f m / %.1f deg"
          % (d, len(k), tr.max(), ang.max(), tr[-1], ang[-1]))
