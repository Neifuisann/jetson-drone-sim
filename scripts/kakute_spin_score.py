#!/usr/bin/env python3
"""Score spin-in-place flights (scripts/kakute_spin_test.py) from SITL ulogs with ground truth.

  python3 -W ignore scripts/kakute_spin_score.py logs/kakute_sim/spin/*.ulg

Per turn (found from the true yaw rate: |rate| > 5 deg/s for > 1 s): true horizontal wander from the point where
the turn started, max during the turn, max in the 12 s after it, and where it is 12 s after the stop; plus the
FC's own idea of the wander (vehicle_local_position), so estimate and control can be told apart.
Why ground truth: the FC's estimate can be wrong in exactly the way it holds still (log140: FC 0.19 m, lidar 0.40 m).
"""
import sys

import numpy as np
from pyulog import ULog


def segs_of(t, w, thr=np.radians(5), min_s=1.0):
    on = np.abs(w) > thr
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if t[j - 1] - t[i] > min_s:
                out.append((t[i], t[j - 1]))
            i = j
        else:
            i += 1
    merged = []
    for s in out:
        if merged and s[0] - merged[-1][1] < 1.0:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(s)
    return merged


def score(path):
    u = ULog(path)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    ts = lambda d: d['timestamp'] / 1e6  # noqa: E731
    gt = D[('vehicle_local_position_groundtruth', 0)]
    lp = D[('vehicle_local_position', 0)]
    ag = D.get(('vehicle_angular_velocity_groundtruth', 0)) or D[('vehicle_angular_velocity', 0)]
    tg, tl, ta = ts(gt), ts(lp), ts(ag)
    wz = np.convolve(ag['xyz[2]'], np.ones(25) / 25, 'same')
    P = u.initial_parameters
    rows = []
    for a, b in segs_of(ta, wz):
        sv = (ta >= a) & (ta <= b)
        ang = np.degrees(np.trapz(ag['xyz[2]'][sv], ta[sv]))
        if abs(ang) < 90:
            continue
        p0 = np.array([np.interp(a, tg, gt['x']), np.interp(a, tg, gt['y'])])
        e0 = np.array([np.interp(a, tl, lp['x']), np.interp(a, tl, lp['y'])])
        def wander(T, X, Y, ref, t0, t1):
            m = (T >= t0) & (T <= t1)
            return np.hypot(X[m] - ref[0], Y[m] - ref[1])
        dur = wander(tg, gt['x'], gt['y'], p0, a, b)
        aft = wander(tg, gt['x'], gt['y'], p0, b, b + 12)
        fc = wander(tl, lp['x'], lp['y'], e0, a, b + 12)
        rows.append((a, b, ang, np.degrees(np.abs(wz[sv]).max()), dur.max(), aft.max(), aft[-1], fc.max()))
    return P, rows


def main():
    print("%-22s %-5s %-6s | %-34s | true wander m: during / after-max / end | FC's own" % ("run", "Y_MAX", "I_HDG", "turn"))
    summary = {}
    for f in sys.argv[1:]:
        try:
            P, rows = score(f)
        except Exception as e:  # noqa: BLE001
            print("%s: %s" % (f, e))
            continue
        name = f.split('/')[-1].replace('.ulg', '')
        for a, b, ang, rate, d, am, ae, fc in rows:
            print("%-22s %5.0f %6.2f | %6.1f-%6.1f s %+5.0f deg %3.0f deg/s | %.2f / %.2f / %.2f | %.2f" % (
                name, P.get('MPC_MAN_Y_MAX', 0), P.get('MPC_XY_I_HDG', float('nan')), a, b, ang, rate, d, am, ae, fc))
        if rows:
            summary[name] = (np.mean([r[4] for r in rows]), np.mean([r[5] for r in rows]), np.mean([r[6] for r in rows]))
    print("\nmean over the turns: during / after-max / end (m)")
    for k, v in summary.items():
        print("  %-22s %.2f / %.2f / %.2f" % (k, *v))


if __name__ == "__main__":
    sys.exit(main())
