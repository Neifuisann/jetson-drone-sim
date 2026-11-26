#!/usr/bin/env python3
"""Score scripts/kakute_obstacle_test.py sim logs: what crossing the 0.8 m table did.

  python3 -W ignore scripts/kakute_obstacle_score.py <log.ulg> [more.ulg ...]

Per log (airborne, minus 2 s at each end; 50 Hz grid):
- cross: times the drone entered the table's footprint (ground truth, table at NED north 5.0,
  east 1.5, 1.5 x 1.5 m; 0.6 m half-width used so the whole sensor footprint is over the top).
- clr min / med: true clearance of the rangefinder datum above the table top while over it (m).
  The altitude lock (MPC_ALT_MODE 1) should climb so this stays near the 1.0 m it held before.
- db-rng p95 / max: |dist_bottom - rangefinder * cos(tilt)| over the whole flight (m): how fast
  the EKF accepts the 0.8 m step (and the step back down).
- z err: p2-p98 spread of the EKF height error against ground truth (m).
- h max: highest true height above the floor (m); the 1.50 m ceiling is on dist_bottom.
"""
import sys

import numpy as np
from pyulog import ULog

TABLE_N, TABLE_E, HALF, TOP = 5.0, 1.5, 0.6, 0.8


def main():
    print("%-14s %5s %9s %11s %11s %7s %6s" % ("run", "cross", "clr min/med", "db-rng p95", "db-rng max", "z err", "h max"))
    for f in sys.argv[1:]:
        u = ULog(f, ["vehicle_local_position", "vehicle_local_position_groundtruth", "distance_sensor",
                     "vehicle_land_detected", "vehicle_attitude"])
        D = {(x.name, x.multi_id): x.data for x in u.data_list}
        lp = D[("vehicle_local_position", 0)]
        gt = D[("vehicle_local_position_groundtruth", 0)]
        ds = D[("distance_sensor", 0)]
        ld = D[("vehicle_land_detected", 0)]
        at = D[("vehicle_attitude", 0)]
        t = lambda d: d["timestamp"] / 1e6
        tg = np.arange(t(lp)[0], t(lp)[-1], 0.02)
        I = lambda d, k: np.interp(tg, t(d), d[k])
        air = ~(I(ld, "landed") > 0.5)
        k = np.where(air)[0]
        pre = np.where(~air)[0]
        pre = pre[pre < k[0]][-100:]
        air[k[:100]] = False
        air[k[-100:]] = False
        q = [I(at, "q[%d]" % i) for i in range(4)]
        rng = I(ds, "current_distance") * np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)
        db = I(lp, "dist_bottom")
        n, e = I(gt, "x"), I(gt, "y")
        h_gt = -I(gt, "z")
        h = h_gt + np.median(rng[pre] - h_gt[pre])  # height of the rangefinder datum above the floor
        over = (np.abs(n - TABLE_N) < HALF) & (np.abs(e - TABLE_E) < HALF) & air
        cross = int(np.sum(np.diff(over.astype(int)) == 1))
        clr = (h - TOP)[over]
        err = np.abs(db - rng)[air]
        zerr = -I(lp, "z") - h_gt
        zerr -= np.median(zerr[pre])
        print("%-14s %5d %5.2f/%.2f %11.3f %11.3f %7.2f %6.2f" % (
            f.split("/")[-1][:-4], cross, clr.min() if cross else np.nan, np.median(clr) if cross else np.nan,
            np.percentile(err, 95), err.max(), np.percentile(zerr[air], 98) - np.percentile(zerr[air], 2), h[air].max()))


if __name__ == "__main__":
    main()
