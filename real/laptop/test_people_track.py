#!/usr/bin/env python3
"""people_track.py: who counts as a walking person, and how the places reach mission_nav.py and rth.py.

  python3 -m pytest -q real/laptop/test_people_track.py
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))

import obstacle_px4  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402
from people_track import PeopleTracker  # noqa: E402

ANG = np.radians(np.arange(0.0, 360.0, 1.0))


def turn(pos, people=(), wall=6.0, empty=False):
    """Ranges of one lidar turn in a square room (walls at +-wall m), people as discs of 0.22 m. empty: the walls send nothing back."""
    r = np.full(360, np.inf)
    for i, a in enumerate(ANG):
        c, s = math.cos(a), math.sin(a)
        if not empty:
            r[i] = min((wall * np.sign(c) - pos[0]) / c if abs(c) > 1e-9 else np.inf, (wall * np.sign(s) - pos[1]) / s if abs(s) > 1e-9 else np.inf)
        for p in people:
            dn, de = p[0] - pos[0], p[1] - pos[1]
            along, off = dn * c + de * s, abs(-dn * s + de * c)
            if along > 0 and off < 0.22:
                r[i] = min(r[i], along - math.sqrt(0.22 ** 2 - off ** 2))
    return r


def test_a_walker_is_found_with_place_and_speed():
    for empty in (False, True):
        tr = PeopleTracker()
        for k in range(30):
            t = 0.165 * k
            who = [(3.0, -2.5 + 0.9 * t)] if t > 1.0 else []
            got = tr.update(t, (0.0, 0.0), 0.0, ANG, turn((0.0, 0.0), who, empty=empty))
        assert len(got) == 1, (empty, got)
        assert math.hypot(got[0]["pn"] - 3.0, got[0]["pe"] - who[0][1]) < 0.25
        assert abs(got[0]["ve"] - 0.9) < 0.25 and abs(got[0]["vn"]) < 0.25


def test_flying_past_a_post_makes_no_person():
    tr = PeopleTracker()
    for k in range(60):
        pos = (-3.0 + 0.9 * 0.165 * k, 0.0)
        assert tr.update(0.165 * k, pos, 0.0, ANG, turn(pos, [(0.0, 1.5), (2.0, -1.2)])) == []


def test_a_wall_that_answers_only_now_and_then_is_no_person():
    """5 of 6 beams of a real turn come back empty: a dark thing that is there all the time looks as if it came and went."""
    rng = np.random.RandomState(0)
    tr, n = PeopleTracker(), 0
    for k in range(240):
        r = turn((0.0, 0.0), [(2.5, 0.0), (0.0, 3.0), (-3.0, 1.0)], empty=True)
        n += len(tr.update(0.165 * k, (0.0, 0.0), 0.0, ANG, np.where(rng.rand(360) < 0.6, np.inf, r)))
    assert n <= 12, "%d false places in 240 turns" % n


def test_what_was_not_measured_was_not_looked_through():
    tr = PeopleTracker()
    for k in range(20):
        r = np.full(360, np.nan)
        if k >= 8:
            r = turn((0.0, 0.0), [(3.0, 0.4)])
        assert tr.update(0.165 * k, (0.0, 0.0), 0.0, ANG, r) == []


def test_level_scan_marks_arms_and_floor_as_not_measured():
    a0, da = -math.pi, math.radians(1.0)
    a, r = obstacle_px4.level_scan(np.full(360, 3.0), a0, da, 0.0, 0.0, 1.0)
    assert np.isfinite(r).all() and abs(a[90] - math.pi / 2) < 1e-6         # 90 deg to the right of the nose
    _, r = obstacle_px4.level_scan([0.3, np.inf, 0.0, np.nan, 2.0], a0, da, 0.0, 0.0, 1.0)
    assert np.isnan(r[[0, 3]]).all() and np.isinf(r[1]) and r[2] == 0.0 and r[4] == 2.0
    # nose 20 deg down (pitch as lidar_bins takes it): the beam ahead meets the floor
    _, r = obstacle_px4.level_scan(np.full(360, 4.0), a0, da, 0.0, math.radians(20.0), 1.0)
    assert np.isnan(r[180]) and r[0] == 4.0


def _exec(pos=(5.0, -2.0)):
    ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=True), transport=oe.MockTransport())
    ex._lpos.update(t=10.0, x=pos[0], y=pos[1], z=-1.2, xy_rst=1)
    return ex


def test_the_executive_puts_people_beside_the_drone_and_forgets_them():
    ex = _exec()
    p = dict(id=3, dn=2.0, de=1.0, vn=-0.8, ve=0.0, r=0.3)
    ex.update_people(10.0, [p], 0.1)
    got = ex._people_now(10.1)
    assert abs(got[0]["pn"] - (7.0 - 0.8 * 0.2)) < 1e-6 and got[0]["pe"] == -1.0
    assert ex._people_now(10.8) is None                 # old
    ex.update_people(10.0, [], 0.0)
    assert ex._people_now(10.1) == []                   # nobody walks: not the same as not known
    ex.update_people(10.0, [p, dict(p, vn=float("nan")), "x"], None)
    assert len(ex._people_now(10.1)) == 1
    ex._lpos["xy_rst"] = 2
    assert ex._people_now(10.1) is None                 # the position jumped
    ex.update_people(10.0, None)
    assert ex._people_now(10.0) is None


def test_rth_sees_them_in_its_own_frame():
    """step() counts metres from home with the home shift; the people come in the EKF frame."""
    nav, seen = rth.Return(0.0, height=1.5), []
    nav.step = lambda *a, **k: seen.append(k["dynamic_obs"]) or [0.0, 0.0, 0.0, 0.0]
    obs = dict(t=1.0, pos_ned=(6.0, 2.0, -1.5), yaw=0.0, h=1.5, bins=np.full(72, 700), vio_required=False,
               home=dict(valid=True, n=1.0, e=1.0), dynamic_obs=[dict(id=1, pn=5.0, pe=2.0, vn=0.0, ve=0.5, r=0.3)])
    nav.step_exec(obs)
    assert abs(seen[0][0]["pn"] - 4.0) < 1e-6 and abs(seen[0][0]["pe"] - 1.0) < 1e-6
    nav.step_exec(dict(obs, dynamic_obs=None))
    assert seen[1] is None
