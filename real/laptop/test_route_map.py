"""route_map.py: a walk there and back becomes a map that hangs on the hall map (made-up walk with known truth, 2026-12-25)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "analysis")]
sim = pytest.importorskip("route_walk_sim")
rm = pytest.importorskip("route_map")


def test_a_walk_of_40_m_and_back():
    run, X = sim.make(1, way=((0, 0), (40, 0), (0, 0)), speed=1.0, yaw_drift=3.0)
    z = rm.solve(run, iters=20)
    far = int(np.argmax(np.hypot(*(z["pose"][:, :2] - z["pose"][0, :2]).T)))
    raw = dict(z, pose=run["ekf"][[int(np.argmin(abs(run["t"] - t))) for t in z["t"]], :3])
    assert rm.both_ways(z)[0] < 0.05 < rm.both_ways(raw)[0]          # the check tells a good map from a drifted one
    g, poses, start = rm.join(z, run, sim.hall_map(rm.hb))
    assert math.hypot(start[0] - X[0, 0], start[1] - X[0, 1]) < 0.3
    i = int(np.argmin(abs(run["t"] - z["t"][far])))
    assert math.hypot(*(z["pose"][far, :2] - X[i, :2])) < 1.2
    assert g.occ.sum() > sim.hall_map(rm.hb).occ.sum() + 300 and len(poses) <= 2000


def test_a_start_that_is_nowhere_in_the_hall_is_refused():
    run, _X = sim.make(1, way=((30, 0), (45, 0), (30, 0)), speed=1.0)
    with pytest.raises(SystemExit):
        rm.join(rm.solve(run, iters=3), run, sim.hall_map(rm.hb))
