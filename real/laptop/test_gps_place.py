"""gps_place.py: a GPS point in the EKF's frame (made-up flights, 2026-12-25)."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "analysis"), os.path.join(HERE, "..", "jetson")]
import gps_leg_sim as sim  # noqa: E402
from gps_place import GpsPlace  # noqa: E402


def straight(turn, seconds=60, speed=1.0, gps=lambda i, z: z, **kw):
    """Exact data: true track north-east, EKF frame turned by `turn` rad and moved."""
    g, out = GpsPlace(), []
    for i in range(int(seconds * 10)):
        t, p, v = i * 0.1, np.array([0.6, 0.8]) * speed * i * 0.1, np.array([0.6, 0.8]) * speed
        c, s = math.cos(turn), math.sin(turn)
        g.on_ekf(t, 5 + c * p[0] - s * p[1], -7 + s * p[0] + c * p[1])
        if i and i % 2 == 0:
            a = dict(eph=1.0, sacc=0.2, sats=14, fix=3)
            a.update(kw)
            z = gps(i, p)
            out.append(g.on_gps(t, *sim.geo(*z), vn=v[0], ve=v[1], **a))
    return g, out, t


def test_exact_data_gives_the_exact_place():
    for turn in (0.0, 2.0, -3.0):
        g, out, t = straight(turn)
        n, e, std = g.point(*sim.geo(100.0, -40.0))
        c, s = math.cos(turn), math.sin(turn)
        assert math.hypot(n - (5 + c * 100 + s * 40), e - (-7 + s * 100 - c * 40)) < 0.5
        T = g.tf()
        o = g.metres(*sim.geo(0.0, 0.0))
        c, s = math.cos(T[2]), math.sin(T[2])
        assert math.hypot(T[0] + c * o[0] - s * o[1] - 5, T[1] + s * o[0] + c * o[1] + 7) < 0.3
        assert g.sure(t) and not g.sure(t + 3.0)


def test_no_place_while_hovering_or_with_a_poor_fix():
    assert straight(1.0, speed=0.0)[0].point(*sim.geo(1, 1)) is None
    for kw in (dict(fix=2), dict(sats=5), dict(eph=6.0), dict(eph=float("nan")), dict(sacc=2.0)):
        g, out, t = straight(1.0, **kw)
        assert set(out) == {"bad"} and not g.sure(t)


def test_a_gps_jump_beside_a_building_is_refused_and_then_not_sure():
    g, out, t = straight(1.0, gps=lambda i, z: z + (np.array([15.0, 0.0]) if i > 300 else 0.0))
    assert out[160:] and set(out[160:]) == {"refused"}
    assert not g.sure(t) and "do not agree" in g.why


def test_the_far_point_stays_within_metres_over_300_m():
    R = [sim.fly(k, 300.0, 2.0) for k in range(12)]
    assert np.median([r["gps"] for r in R]) < 5.0 and max(r["gps"] for r in R) < 10.0
    exact = [sim.fly(k, 150.0, 1.0, survey=0.0) for k in range(12)]
    assert 0.7 < math.sqrt(np.mean([(r["gps"] / r["std"]) ** 2 for r in exact])) < 2.2      # 1.41 = the stated error is honest
