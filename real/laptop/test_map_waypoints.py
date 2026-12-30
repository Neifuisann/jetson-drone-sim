"""Missions whose points are places in the saved lidar map (2026-12-25).

The EKF's heading differs by -8 to +8 deg from flight to flight, so "30 m north" is up to 4 m beside the same place in the hall. The
flights here have the heading errors measured on real ones, and the delivery point must be the same place in the map every time.
"""
import math
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop")]
import offboard_exec as oe  # noqa: E402
import offboard_node  # noqa: E402
import pos_supervisor as ps  # noqa: E402
from mission_nav import MissionNav, validate_mission  # noqa: E402
from test_review_mission import Flight as Base  # noqa: E402

HALL = "hall_merged_20261220"
B = (9.0, -2.0)                                       # map metres, x and y
HEADINGS = (177.3, -178.7, 172.4, -173.7, -172.5, 179.8, 174.0)     # EKF minus map, flights #15.1 to #19.2


def mission(**kw):
    return dict({"id": "m", "name": "m", "frame": "map", "map": HALL, "geofence": {"radius_m": 14.0},
                 "tasks": [{"type": "goto", "x": B[0], "y": B[1], "agl": 1.1}, {"type": "deliver_hover", "duration_s": 2.0, "agl": 1.1},
                           {"type": "rth"}]}, **kw)


def tf_for(ekf_minus_map_deg, start=(0.1, -0.45)):
    """Map origin and x axis in EKF NED, when the EKF starts at 0, 0 on the usual take-off spot. ekf_minus_map in FLU, as in the bags."""
    d = -math.radians(ekf_minus_map_deg)
    c, s = math.cos(d), math.sin(d)
    f, r = start[0], -start[1]
    return [-(c * f - s * r), -(s * f + c * r), d]


class Flight(Base):
    def __init__(self, place, **kw):
        self.place = place
        super().__init__(0.0, yaw=0.0, **kw)

    def feed(self):
        super().feed()
        offboard_node.ingest_vio_json(self.ex, {"source": "lidar", "q": 100, "lag_ms": 10.0, "corr_m": 0.0, "map_place": self.place}, self.t)


def in_map(p, tf):
    c, s = math.cos(tf[2]), math.sin(tf[2])
    n, e = p[0] - tf[0], p[1] - tf[1]
    return np.array([c * n + s * e, -(-s * n + c * e)])


def place(tf, **kw):
    return dict({"map": HALL + ".npz", "tf": tf, "sure": True}, **kw)


@pytest.mark.parametrize("deg", HEADINGS)
def test_the_same_place_in_the_hall_on_every_flight(deg):
    tf = tf_for(deg)
    f = Flight(place(tf))
    ok, why = f.ex.start_mission(f.t, MissionNav(mission()))
    assert ok, why
    assert f.run(60.0, lambda: f.ex.mission_ctrl is not None and f.ex.mission_ctrl.task_idx == 1)
    f.run(1.0)
    assert np.hypot(*(in_map(f.p, tf) - B)) < 0.35


def test_directions_and_yaw():
    m = MissionNav(mission(tasks=[{"type": "goto", "x": 2.0, "y": 1.0, "agl": 1.1, "yaw_policy": "fixed", "yaw_deg": 90.0}]))
    m.set_map((5.0, 7.0, 0.0))                        # map x = EKF north, map y (left) = EKF west
    assert m._task_goal_ned(m.tasks[0], None) == pytest.approx((7.0, 6.0))
    assert m._task_yaw(90.0, None) == pytest.approx(math.pi / 2)
    m.set_map((5.0, 7.0, math.pi / 2))                # map x = EKF east
    assert m._task_goal_ned(m.tasks[0], None) == pytest.approx((6.0, 9.0))


@pytest.mark.parametrize("p,why", [
    (None, "not found its place"), (dict(sure=False), "not confirmed"), (dict(map="auto_map_1.npz"), "the mission is for map")])
def test_no_start_without_a_confirmed_place_in_that_map(p, why):
    f = Flight(None if p is None else place(tf_for(177.0), **p))
    ok, said = f.ex.start_mission(f.t, MissionNav(mission()))
    assert not ok and why in said


def test_map_lost_on_the_way_flies_on_with_the_last_place():
    tf = tf_for(174.0)
    f = Flight(place(tf))
    assert f.ex.start_mission(f.t, MissionNav(mission()))[0]
    f.run(4.0)
    f.place = None
    assert f.run(60.0, lambda: f.ex.mission_ctrl is not None and f.ex.mission_ctrl.task_idx == 1)
    assert np.hypot(*(in_map(f.p, tf) - B)) < 0.35


def test_small_step_of_the_map_is_followed_a_big_one_goes_home():
    for step, state in ((1.0, oe.STATE_ACTIVE_MISSION), (4.0, oe.STATE_ACTIVE_RTH)):
        tf = tf_for(174.0)
        f = Flight(place(tf))
        assert f.ex.start_mission(f.t, MissionNav(mission()))[0]
        f.run(4.0)
        f.place = place([tf[0] + step, tf[1], tf[2]])
        f.run(0.5)
        assert f.ex.state == state and f.said("the lidar map moved the waypoint by %.1f m" % step)


def test_schema():
    assert validate_mission(mission())[0]
    assert not validate_mission(mission(map=None))[0]
    assert not validate_mission(mission(tasks=[{"type": "goto", "n": 1.0, "e": 0.0, "agl": 1.1}]))[0]
    norm = validate_mission(mission())[2]
    assert validate_mission(norm)[0] and validate_mission(norm)[2]["tasks"][0]["e"] == 2.0      # read twice, turned once


def test_supervisor_reports_the_place():
    am = types.SimpleNamespace(status="matched", active_map=HALL + ".npz", lock_pending=True, by_spot=False)
    tf = tf_for(174.0)
    ek = (0.0, 0.0, -1.1, 0, 0, 0, 0, 0, 0.0, 1.1)
    o = ps.map_place(am, tf, ek)
    assert o["xy"] == pytest.approx([0.1, -0.45], abs=0.01) and o["sure"] is False
    am.by_spot = True
    assert ps.map_place(am, tf, None)["sure"] is True
    am.status = "searching"
    assert ps.map_place(am, tf, ek) is None
