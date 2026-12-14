#!/usr/bin/env python3
"""Score Takeoff-mode climbs in a PX4 log (sim or real): how smooth the climb from the floor to hover is.

Why (2026-12-12): Takeoff mode on the real drone felt "jump, then hesitate" (log128/131/134): the climb
rate peaks right after liftoff, then the approach to the take-off height crawls. These numbers put that
feeling into figures so climb-shaping params can be compared (scripts/kakute_tko_test.py in the sim).

Per Takeoff (each entry into nav_state 17 while on the floor), height = rangefinder minus its floor reading:
  lift    s from the switch to 5 cm off the floor
  t90     s from liftoff to 90 % of the hover height (hover = median height 2-5 s after Takeoff ends)
  peak    peak climb rate, m/s
  dip     peak minus the slowest climb rate between the peak and 70 % of the height, m/s
          (the "hesitate": 0 for a climb that only speeds up, then slows near the top)
  tail    s from 70 % to 95 % of the height (the crawl into hover)
  over    m above the hover height
  tilt    max tilt from the switch to 3 s after Takeoff ends, deg
  xy      max horizontal wander over the same window, m
  tsp     max tilt setpoint from liftoff to 3 s after Takeoff ends, deg (2026-12-14: the take-off tilt is
          commanded, so this shows it without the airframe's own wobble; the 3 s catch the hand-over to Hold)
  asp     max horizontal acceleration setpoint of the trajectory over the same window as tsp, m/s^2
  gnd     median tilt in the 1 s before the switch, deg (the SIH can leave the airframe resting tilted after
          a landing, which a real drone on its legs does not; a take-off from > 1.5 deg starts disturbed)

Usage:
    python3 scripts/kakute_tko_score.py LOG.ulg [LOG.ulg ...]
"""
import math
import sys

import numpy as np
from pyulog import ULog


def series(D, name, key):
    d = D[name]
    return d["timestamp"] / 1e6, d[key].astype(float)


def score(path):
    u = ULog(path, ["vehicle_status", "vehicle_local_position", "vehicle_attitude", "distance_sensor",
                    "vehicle_attitude_setpoint", "trajectory_setpoint"])
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    ts, nav = series(D, "vehicle_status", "nav_state")
    tl = D["vehicle_local_position"]["timestamp"] / 1e6
    vz = -D["vehicle_local_position"]["vz"].astype(float)
    x = D["vehicle_local_position"]["x"].astype(float)
    y = D["vehicle_local_position"]["y"].astype(float)
    tr, rng = series(D, "distance_sensor", "current_distance")
    ta = D["vehicle_attitude"]["timestamp"] / 1e6
    q = [D["vehicle_attitude"]["q[%d]" % i].astype(float) for i in range(4)]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
    tq = qd = tt = axy = None
    if "vehicle_attitude_setpoint" in D:
        tq = D["vehicle_attitude_setpoint"]["timestamp"] / 1e6
        qd = [D["vehicle_attitude_setpoint"]["q_d[%d]" % i].astype(float) for i in range(4)]
        qd = np.degrees(np.arccos(np.clip(1 - 2 * (qd[1] ** 2 + qd[2] ** 2), -1, 1)))
    if "trajectory_setpoint" in D:
        tt = D["trajectory_setpoint"]["timestamp"] / 1e6
        axy = np.hypot(D["trajectory_setpoint"]["acceleration[0]"].astype(float),
                       D["trajectory_setpoint"]["acceleration[1]"].astype(float))
    out = []
    starts = [i for i in range(1, len(nav)) if nav[i] == 17 and nav[i - 1] != 17]
    for i in starts:
        t0 = ts[i]
        j = i
        while j < len(nav) and nav[j] == 17:
            j += 1
        t1 = ts[j] if j < len(nav) else ts[-1]
        r0 = np.median(rng[(tr > t0 - 1.0) & (tr <= t0)]) if np.any((tr > t0 - 1.0) & (tr <= t0)) else rng[np.searchsorted(tr, t0)]
        if t1 - t0 < 1.0:
            continue
        m = (tr >= t0) & (tr <= t1 + 5)
        th, h = tr[m], rng[m] - r0
        hm = (th >= t1 + 2) & (th <= t1 + 5)
        if not hm.any() or h.max() < 0.3:
            continue
        hov = float(np.median(h[hm]))
        lift = th[np.argmax(h > 0.05)]
        t90 = th[np.argmax(h >= 0.9 * hov)]
        t70 = th[np.argmax(h >= 0.7 * hov)]
        t95 = th[np.argmax(h >= 0.95 * hov)]
        mv = (tl >= t0) & (tl <= t90)
        tv, v = tl[mv], vz[mv]
        k = int(np.argmax(v))
        mid = (tv >= tv[k]) & (tv <= t70)
        dip = float(v[k] - v[mid].min()) if mid.any() else 0.0
        mw = (tl >= t0) & (tl <= t1 + 3)
        xy = float(np.hypot(x[mw] - x[mw][0], y[mw] - y[mw][0]).max())
        mt = (ta >= lift) & (ta <= t1 + 3)
        tsp = asp = float("nan")
        if qd is not None and np.any((tq >= lift) & (tq <= t1 + 3)):
            tsp = float(qd[(tq >= lift) & (tq <= t1 + 3)].max())
        if axy is not None:
            ma = (tt >= lift) & (tt <= t1 + 3) & np.isfinite(axy)
            asp = float(axy[ma].max()) if ma.any() else float("nan")
        mg = (ta > t0 - 1.0) & (ta <= t0)
        gnd = float(np.median(tilt[mg])) if mg.any() else float("nan")
        out.append(dict(gnd=gnd, t0=t0 - u.start_timestamp / 1e6, lift=lift - t0, t90=t90 - lift, peak=float(v[k]), dip=dip, tail=t95 - t70,
                        over=float(h[th > t70].max() - hov), tilt=float(tilt[mt].max()), xy=xy, hov=hov, tsp=tsp, asp=asp))
    return out


def main():
    print("%-34s %6s %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s" % ("log @ switch", "", "lift", "t90", "peak", "dip", "tail", "over", "tilt",
                                                                 "xy", "hov", "tsp", "asp", "gnd"))
    for p in sys.argv[1:]:
        for s in score(p):
            print("%-34s %6.1f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.1f %5.2f %5.2f %5.1f %5.2f %5.1f" % (
                p.rsplit("/", 1)[-1][:34], s["t0"], s["lift"], s["t90"], s["peak"], s["dip"], s["tail"],
                s["over"], s["tilt"], s["xy"], s["hov"], s["tsp"], s["asp"], s["gnd"]))


if __name__ == "__main__":
    main()
