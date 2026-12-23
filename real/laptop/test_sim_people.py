"""scripts/sim_people.py: people drawn into the simulated lidar scan, and Gazebo's false beams repaired."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import sim_people as sp  # noqa: E402

A0, DA = -math.pi, math.radians(1.0)


def test_person_shows_at_the_right_bearing_and_range_whatever_the_heading():
    for yaw in (0.0, 1.0, -2.5):
        q = sp.add_people(np.full(360, 8.0), A0, DA, (10.0, 5.0), yaw, [(13.0, 9.0)])   # 5 m away
        i = int(np.argmin(q))
        assert abs(q[i] - (5.0 - sp.R_PERSON)) < 0.02
        bearing = A0 + i * DA + yaw - math.atan2(4.0, 3.0)
        assert abs(math.atan2(math.sin(bearing), math.cos(bearing))) < math.radians(1.0)
        assert 3 <= int(np.sum(q < 7.9)) <= 7                     # 0.5 m wide at 5 m = 5.7 deg


def test_person_behind_a_wall_is_hidden():
    q = sp.add_people(np.full(360, 2.0), A0, DA, (0.0, 0.0), 0.0, [(3.0, 0.0)])
    assert np.all(q == 2.0)


def test_person_walks_to_and_fro_and_waits_for_the_drone():
    p = sp.parse_person("0,0;10,0;10,5|1.0|6")
    assert tuple(sp.person_at(p, 99.0)) == (0.0, 0.0)             # not started
    p["t0"] = 100.0
    for t, want in ((105, (5, 0)), (112, (10, 2)), (115, (10, 5)), (118, (10, 2)), (130, (0, 0))):
        assert np.allclose(sp.person_at(p, float(t)), want)


def test_person_who_walks_once_is_gone_at_the_end():
    p = sp.parse_person("0,0;10,0|1.0|0|once")
    p["t0"] = 0.0
    assert tuple(sp.person_at(p, 9.0)) == (9.0, 0.0) and sp.person_at(p, 11.0) is None


def test_seam_beams_take_their_neighbour():
    r = np.full(360, 5.0)
    r[[45, 135, 225, 315]] = 1.0
    assert np.all(sp.fix_seams(r) == 5.0)
