#!/usr/bin/env python3
"""scripts/mission_sitl_test.py must show the planner what obstacle_px4.py would show it on the drone.

Until 2026-12-24 a picture without depth in range became "unknown" at random, although the lidar saw free space, and the drone stopped at
every flicker: a goal 12 m away behind a crate was never reached. In 12 real flights no sector was ever unknown.

Run: scripts/test.sh real/laptop/test_sitl_perception.py
"""
import math
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("scripts", "real/jetson", "real/loopclose")]
ms = pytest.importorskip("mission_sitl_test")


def gz(lidar_m, depth_m):
    """A lidar with 720 beams and a 424 x 240 depth picture; `depth_m` can be a picture."""
    scan = types.SimpleNamespace(ranges=np.full(720, lidar_m), angle_min=-math.pi, angle_step=2 * math.pi / 720)
    img = np.broadcast_to(np.asarray(depth_m, np.float32), (240, 424)).copy()
    return {"scan": (0.0, scan), "depth": (0.0, types.SimpleNamespace(data=img.tobytes(), height=240, width=424))}


@pytest.mark.parametrize("depth", [np.inf, 5.99, 6.0, 6.01])
def test_free_space_is_never_unknown(depth):
    see = ms.Perception()
    for k in range(20):
        _, b = see(gz(np.inf, depth), 1.05, 0.0, 0.0, 0.0, 0.1 * k)
        assert b.max() <= 801, (depth, b)


def test_an_obstacle_ahead_is_seen_by_lidar_or_depth():
    for lidar, depth in ((2.0, np.inf), (np.inf, 2.0)):
        see = ms.Perception()
        for k in range(6):
            _, b = see(gz(lidar, depth), 1.05, 0.0, 0.0, 0.0, 0.1 * k)
        assert abs(int(b[0]) - 200) < 15, (lidar, depth, b[0])


def test_a_dead_lidar_leaves_the_rear_unknown():
    see = ms.Perception()
    for k in range(20):
        _, b = see(gz(np.nan, np.inf), 1.05, 0.0, 0.0, 0.0, 0.1 * k)
    assert b[36] == 65535
