#!/usr/bin/env python3
"""Did the simulated drone hit something? Reads the flight's ULog; exit code 1 and a line "HIT ..." if it did.

  scripts/ros.sh python3 scripts/sim_hit_check.py logs/vio_px4_<tag>.ulg [...]

Why: a flight could brush a crate, be spun round, fly on and still be scored PASS (2 of 8 such flights on 2026-12-30).
A quad turns slowly by itself: its yaw rate follows the set point within some deg/s. When a leg or a propeller touches
something it does not: 112-2085 deg/s in 8 flights that hit a crate, 21-37 deg/s in 5 that did not. So: in the air (0.5 m up),
yaw rate more than 60 deg/s away from the yaw rate PX4 asked for = a hit. A hit without a turn is not seen.
"""
import sys

import numpy as np

LIMIT = 60.0        # deg/s
MIN_UP = 0.5        # m above the start


def find_hits(t, rate, want, up):
    """t s, rate and want deg/s, up m (same length) -> [(time, worst deg/s)], hits under 2 s apart are one."""
    out = []
    for i in np.nonzero((np.abs(rate - want) > LIMIT) & (up > MIN_UP))[0]:
        e = float(abs(rate[i] - want[i]))
        if out and t[i] - out[-1][2] < 2.0:
            out[-1][1], out[-1][2] = max(out[-1][1], e), t[i]
        else:
            out.append([t[i], e, t[i]])
    return [(a, b) for a, b, _c in out]


def main():
    from pyulog import ULog
    bad = 0
    for path in sys.argv[1:]:
        u = ULog(path, ["vehicle_angular_velocity", "vehicle_rates_setpoint", "vehicle_local_position"])
        d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
        if len(d) < 3:
            print("%s: no hit check, topics missing" % path)
            continue
        w, s, p = (d[k] for k in ("vehicle_angular_velocity", "vehicle_rates_setpoint", "vehicle_local_position"))
        t = w["timestamp"].astype(float)
        want = np.degrees(np.nan_to_num(np.interp(t, s["timestamp"].astype(float), s["yaw"])))
        at = lambda k: np.interp(t, p["timestamp"].astype(float), p[k])                                 # noqa: E731
        hits = find_hits(t * 1e-6, np.degrees(w["xyz[2]"]), want, -at("z"))
        x, y = at("x"), at("y")
        for a, e in hits:
            i = int(np.searchsorted(t * 1e-6, a))
            print("%s: HIT at (%.1f, %.1f) m, turned %.0f deg/s faster than asked" % (path, x[i], y[i], e))
        if not hits:
            print("%s: no hit" % path)
        bad += bool(hits)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
