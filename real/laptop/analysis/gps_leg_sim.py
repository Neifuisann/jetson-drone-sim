#!/usr/bin/env python3
"""The open part of a way A -> B, made up: how far from B does the drone end with the EKF alone and with gps_place.py?

Usage: scripts/ros.sh python3 real/laptop/analysis/gps_leg_sim.py [runs] [metres]
GPS: slow error 1.5 m (each axis, 200 s), 0.4 m noise, speed noise 0.1 m/s, 5 Hz. EKF: heading drifts 1 deg (median) in 80 s, 2 % scale.
B's coordinates come from another day, with another slow error of 1.5 m. Not in it: trees, multipath, wind.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "jetson"))
from gps_place import EARTH_M, GpsPlace  # noqa: E402

LAT, LON = 10.0, 106.0      # a made-up place, on purpose


def geo(n, e):
    k = math.radians(1.0) * EARTH_M
    return LAT + n / k, LON + e / (k * math.cos(math.radians(LAT)))


def fly(seed, metres=150.0, speed=1.0, jump=None, turn_deg=1.0, bias=1.5, survey=1.5, tau=200.0):
    """The drone flies to where gps_place.py says B is. -> dict of errors at the end, m. jump: (from s, to s, metres north) GPS error."""
    r = np.random.default_rng(seed)
    dt, a0, b0 = 0.1, r.uniform(-math.pi, math.pi), r.uniform(-math.pi, math.pi)
    B = np.array([metres * math.cos(b0), metres * math.sin(b0)])
    B_geo = geo(*(B + r.normal(0, survey, 2)))
    rate = math.radians(turn_deg) / 0.674 / math.sqrt(80.0)
    g, p, q, th, err = GpsPlace(), np.zeros(2), np.array([3.0, -2.0]), a0, r.normal(0, bias, 2)
    scale, k, log, blind = 1 + r.normal(0, 0.02), math.exp(-dt / tau), [], np.zeros(2)
    for i in range(int(metres / speed / dt * 1.6)):
        t = i * dt
        # without GPS: north known exactly at the start, then the EKF's own movement
        see = g.point(*B_geo)
        if see is None:
            v_ekf = np.array([math.cos(b0 + a0), math.sin(b0 + a0)]) * speed      # B's direction roughly known from the map of A
        else:
            d = np.array(see[:2]) - q
            v_ekf = d / max(np.hypot(*d), 1e-6) * min(speed, 0.5 * np.hypot(*d))
        if see is not None and np.hypot(*(np.array(see[:2]) - q)) < 0.3:
            break
        c, s = math.cos(th), math.sin(th)
        v = np.array([c * v_ekf[0] + s * v_ekf[1], -s * v_ekf[0] + c * v_ekf[1]]) / scale
        p, q = p + v * dt, q + v_ekf * dt
        c, s = math.cos(a0), math.sin(a0)
        blind = np.array([c * (q[0] - 3) + s * (q[1] + 2), -s * (q[0] - 3) + c * (q[1] + 2)])
        th += r.normal(0, rate * math.sqrt(dt))
        err = k * err + r.normal(0, bias * math.sqrt(1 - k * k), 2)
        g.on_ekf(t, q[0], q[1])
        if i % 2 == 0 and i:
            off = np.array([jump[2], 0.0]) if jump and jump[0] <= t < jump[1] else 0.0
            z = geo(*(p + err + off + r.normal(0, 0.4, 2)))
            w = v + r.normal(0, 0.1, 2)
            st = g.on_gps(t, z[0], z[1], 1.5, 0.3, 14, 3, w[0], w[1])
            log.append((t, st, g.sure(t), None if g.x is None else math.degrees(abs((g.x[2] - th + math.pi) % (2 * math.pi) - math.pi)),
                        see[2] if see else None))
    return {"gps": float(np.hypot(*(p - B))), "ekf": float(np.hypot(*(blind - p))), "log": log, "std": see[2] if see else None, "t": t}


if __name__ == "__main__":
    n, m = int(sys.argv[1]) if len(sys.argv) > 1 else 60, float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    for sp in (1.0, 2.0):
        R = [fly(k, m, sp) for k in range(n)]
        G, E = np.array([k["gps"] for k in R]), np.array([k["ekf"] for k in R])
        S = [next((q[0] for q in k["log"] if q[2]), float("nan")) for k in R]
        H = [k["log"][-1][3] for k in R]
        print("%.0f m at %.0f m/s, %d runs: from B with GPS median %.1f p90 %.1f max %.1f m; EKF alone, north known at the start: %.1f / %.1f / %.1f m; "
              "sure after %.0f s (median); north off %.1f deg p90; sure at the end %d of %d" % (
                  m, sp, n, np.median(G), np.percentile(G, 90), G.max(), np.median(E), np.percentile(E, 90), E.max(), np.nanmedian(S),
                  np.percentile(H, 90), sum(k["log"][-1][2] for k in R), n))
