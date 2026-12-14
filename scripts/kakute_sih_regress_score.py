#!/usr/bin/env python3
"""Per flight-mode summary of a `kakute_tko_sih.py --profile regress` log, to compare firmware or params side by side.

Why (2026-12-14): a take-off change must not change Hold, Position, Land, RTL or the vision-loss failsafe. The
regress profile flies each of them once; this prints one line per stretch of a nav_state while armed, so a
baseline log and a changed log can be read next to each other and any mode that behaves differently stands out.

Columns, per stretch of one nav_state while armed:
  mode    nav_state name
  t       s from log start, dur s
  tilt    max tilt, deg            tsp  max tilt setpoint, deg      asp  max horizontal accel setpoint, m/s^2
  dxy     max horizontal distance from the stretch's first position, m
  z0/z1   height (rangefinder) at the start and end, m
  vz      max climb / sink rate, m/s
Then the failsafe and landing events from vehicle_status and vehicle_land_detected.

Usage:
    python3 scripts/kakute_sih_regress_score.py LOG.ulg [LOG.ulg ...]
"""
import sys

import numpy as np
from pyulog import ULog

NAV = {0: "Manual", 1: "Altctl", 2: "Posctl", 3: "Mission", 4: "Hold", 5: "RTL", 14: "Offboard", 15: "Stab",
       17: "Takeoff", 18: "Land", 12: "Descend", 13: "Termin", 10: "Acro"}


def tiltdeg(D, name, pre):
    q = [D[name][pre + "[%d]" % i].astype(float) for i in range(4)]
    return D[name]["timestamp"] / 1e6, np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))


def window_max(t, v, a, b):
    m = (t >= a) & (t <= b) & np.isfinite(v)
    return float(v[m].max()) if m.any() else float("nan")


def score(path):
    u = ULog(path, ["vehicle_status", "vehicle_local_position", "vehicle_attitude", "vehicle_attitude_setpoint",
                    "trajectory_setpoint", "distance_sensor", "vehicle_land_detected"])
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    t0 = u.start_timestamp / 1e6
    ts = D["vehicle_status"]["timestamp"] / 1e6
    nav = D["vehicle_status"]["nav_state"]
    arm = D["vehicle_status"]["arming_state"] == 2
    ta, tilt = tiltdeg(D, "vehicle_attitude", "q")
    tq, tsp = tiltdeg(D, "vehicle_attitude_setpoint", "q_d")
    tt = D["trajectory_setpoint"]["timestamp"] / 1e6
    asp = np.hypot(D["trajectory_setpoint"]["acceleration[0]"].astype(float),
                   D["trajectory_setpoint"]["acceleration[1]"].astype(float))
    L = D["vehicle_local_position"]
    tl = L["timestamp"] / 1e6
    x, y, vz = L["x"].astype(float), L["y"].astype(float), -L["vz"].astype(float)
    tr = D["distance_sensor"]["timestamp"] / 1e6
    rng = D["distance_sensor"]["current_distance"].astype(float)
    print("== %s" % path.rsplit("/", 1)[-1])
    print("  %-8s %6s %5s %5s %5s %5s %5s %5s %5s %5s %5s" % ("mode", "t", "dur", "tilt", "tsp", "asp", "dxy", "z0",
                                                           "z1", "vz+", "vz-"))
    i = 0
    while i < len(nav):
        j = i
        while j + 1 < len(nav) and nav[j + 1] == nav[i] and arm[j + 1] == arm[i]:
            j += 1
        a, b = ts[i], (ts[j + 1] if j + 1 < len(ts) else ts[-1])
        if arm[i] and b - a > 0.2:
            m = (tl >= a) & (tl <= b)
            dxy = float(np.hypot(x[m] - x[m][0], y[m] - y[m][0]).max()) if m.any() else float("nan")
            z0 = rng[min(np.searchsorted(tr, a), len(tr) - 1)]
            z1 = rng[min(np.searchsorted(tr, b), len(tr) - 1)]
            print("  %-8s %6.1f %5.1f %5.1f %5.1f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f" % (
                NAV.get(int(nav[i]), str(nav[i])), a - t0, b - a, window_max(ta, tilt, a, b), window_max(tq, tsp, a, b),
                window_max(tt, asp, a, b), dxy, z0, z1, vz[m].max() if m.any() else np.nan,
                -vz[m].min() if m.any() else np.nan))
        i = j + 1
    st = D["vehicle_status"]
    ev = []
    for k in range(1, len(nav)):
        if arm[k] != arm[k - 1]:
            ev.append("%.1f %s" % (ts[k] - t0, "armed" if arm[k] else "disarmed"))
        if "failsafe" in st and st["failsafe"][k] != st["failsafe"][k - 1]:
            ev.append("%.1f failsafe %d" % (ts[k] - t0, st["failsafe"][k]))
    print("  events: " + ", ".join(ev))


def main():
    for p in sys.argv[1:]:
        score(p)


if __name__ == "__main__":
    main()
