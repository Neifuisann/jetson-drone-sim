#!/usr/bin/env python3
"""Score OpenVINS runs on a closed loop (record_loop.sh: the bench starts and ends on the same mark).

  python3 real/laptop/ov_loop_score.py <run dir with est.txt> [...]

est.txt is OpenVINS' save_total_state output (-p save_total_state:=true -p filepath_est:=...; columns
t, q_GtoI (JPL, xyzw), p_IinG, v, bg, ba, ...). The first pose is where OpenVINS initialised, on the mark;
the last is back on the mark, so the end-to-start offset is the drift. Prints the drift (3D, horizontal,
vertical), the heading error (end minus start yaw, wrapped), the largest distance from the start, the
path length (poses thinned to ~3 Hz so step bounce does not count) and the drift as % of that path.
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def score(run):
    e = np.loadtxt(run + "/est.txt", comments="#", ndmin=2)
    if len(e) < 10:
        return "%-14s no estimate (never initialised?)" % run.rstrip("/").split("/")[-1]
    t, P = e[:, 0] - e[0, 0], e[:, 5:8] - e[0, 5:8]
    yaw = Rotation.from_quat(e[:, 1:5]).as_euler("zyx", degrees=True)[:, 0]   # JPL q_GtoI xyzw == Hamilton R_ItoG
    dyaw = (yaw[-1] - yaw[0] + 180) % 360 - 180
    path = np.linalg.norm(np.diff(P[::5], axis=0), axis=1).sum()
    end = np.linalg.norm(P[-1])
    return ("%-14s %4.0f s  drift %.2f m (xy %.2f, z %+.2f)  yaw %+5.1f deg  max %.2f m  path %.1f m  = %.1f %%"
            % (run.rstrip("/").split("/")[-1], t[-1], end, np.linalg.norm(P[-1, :2]), P[-1, 2], dyaw,
               np.linalg.norm(P, axis=1).max(), path, 100 * end / max(path, 1e-6)))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(score(r))
