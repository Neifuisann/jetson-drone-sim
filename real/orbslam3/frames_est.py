#!/usr/bin/env python3
"""ORB-SLAM3 run -> est.txt for real/laptop/ov_loop_score.py, plus run statistics.

  python3 real/orbslam3/frames_est.py <out dir> [...]
  python3 real/laptop/ov_loop_score.py <out dir> [...]          # live poses
  python3 real/laptop/ov_loop_score.py <out dir>/final [...]    # final trajectory, if traj.txt exists

est.txt is from frames.txt (the live pose of every frame, as the drone would have it); final/est.txt is
from traj.txt when Shutdown got that far (it segfaulted in 1 of 8 test A runs, after a loop closure). Poses with state 2 (OK) or 5 are kept, converted from
left-camera to IMU body (Twb = Twc * T_cam_imu) so the yaw is about gravity. Prints: time of the first
map, of the first IMU init (end VIBA 1), tracking losses (entries into state 3), maps created, merges and
loops, and the share of frames tracked after the first map.
"""
import os, sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
k = yaml.safe_load(open(os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml")).read().replace("%YAML:1.0", ""))
Tcb = np.array(k["cam0"]["T_cam_imu"])


def stats(d):
    t = None; first_map = viba = None; maps = merges = loops = losses = 0; prev = None
    for line in open(d + "/log.txt", errors="replace"):
        if line.startswith("@F "):
            _, ts, st = line.split(); t = float(ts)
            if st == "3" and prev != "3": losses += 1
            prev = st
        elif "New Map created" in line:
            maps += 1; first_map = first_map if first_map is not None else t
        elif "end VIBA 1" in line and viba is None: viba = t
        elif "*Merge detected" in line: merges += 1
        elif "*Loop detected" in line: loops += 1
    return first_map, viba, losses, maps, merges, loops


def conv(d):
    # the last line can be cut short when ORB-SLAM3 crashes at Shutdown
    f = np.array([r for r in (l.split() for l in open(d + "/frames.txt")) if len(r) == 9], float)
    ok = np.isin(f[:, 1], (2, 5))
    first = np.argmax(ok)
    g = f[ok]
    out = []
    for row in g:
        Twc = np.eye(4); Twc[:3, :3] = R.from_quat(row[5:9]).as_matrix(); Twc[:3, 3] = row[2:5]
        Twb = Twc @ Tcb
        q = R.from_matrix(Twb[:3, :3]).as_quat()
        out.append([row[0], *q, *Twb[:3, 3]])
    np.savetxt(d + "/est.txt", np.array(out), fmt="%.9f", header="ORB-SLAM3 live poses, IMU body (frames_est.py)")
    return ok[first:].mean()


def final(d):
    # traj.txt (SaveTrajectoryEuRoC after Shutdown, only when Shutdown did not crash): every frame
    # re-expressed through its reference keyframe after the last loop closure / full BA, IMU body, first
    # keyframe at the origin. Not available live (it includes the corrections made later), but free of
    # the 4-10 m jump the live pose takes during IMU initialisation (VIBA 1-2, ~10-20 s into the walk).
    if not os.path.exists(d + "/traj.txt"):
        return
    t = np.loadtxt(d + "/traj.txt")
    os.makedirs(d + "/final", exist_ok=True)
    np.savetxt(d + "/final/est.txt", np.c_[t[:, 0] * 1e-9, t[:, 4:8], t[:, 1:4]], fmt="%.9f",
               header="ORB-SLAM3 traj.txt after Shutdown, IMU body (frames_est.py)")


for d in sys.argv[1:]:
    final(d)
    tracked = conv(d)
    fm, vb, lo, ma, me, lp = stats(d)
    print("%-22s first map %s s, IMU init %s s, losses %d, maps %d, merges %d, loops %d, tracked %.0f %% after first map"
          % (os.path.basename(d.rstrip("/")), fm, vb, lo, ma, me, lp, 100 * tracked))
