"""pos_supervisor.PositionSupervisor.on_belly_drift: the belly camera's speed takes part of VIO's drift out (--belly-drift, 2026-12-30)."""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
import pos_supervisor as ps  # noqa: E402


def fly(vio=(0.5, 0.0), belly=(0.45, 0.0), seconds=20.0, source="vio", on=True, usable=True, hold=False, belly_until=1e9):
    s = ps.PositionSupervisor()
    s.belly_drift, s.active_source, s.vio_off, s.land_hold = on, source, [0.0, 0.0, 0.0], hold
    seen = set()
    for i in range(int(seconds * 15)):
        t = 100.0 + i / 15.0
        s.vio_state = {"stamp": t, "x": 0.0, "y": 0.0, "yaw": 0.0, "q": 100, "usable": usable}
        s.vio_vel_ned = (t, vio[0], vio[1])
        if t - 100.0 < belly_until:
            s._last_belly_ned = (t, belly[0], belly[1])
        before = list(s.vio_off)
        seen.add(s.on_belly_drift(t))
        step = ((s.vio_off[0] - before[0]) ** 2 + (s.vio_off[1] - before[1]) ** 2) ** 0.5
        assert step <= s.drift_v / 15.0 + 1e-9
    return s, seen


def test_takes_its_share_of_the_difference():
    s, _ = fly()
    # 20 s x 0.05 m/s = 1.00 m too far by VIO; 0.6 of it comes off, less the first second of smoothing
    assert s.vio_off[0] == pytest.approx(-0.6 * 0.05 * 19.0, abs=0.03) and s.vio_off[1] == 0.0


def test_same_speed_moves_nothing():
    assert fly(belly=(0.5, 0.0))[0].vio_off[:2] == [0.0, 0.0]


@pytest.mark.parametrize("kw", [{"on": False}, {"source": "lidar"}, {"source": "none"}, {"source": "holdover"}, {"usable": False}, {"hold": True}])
def test_only_in_the_air_with_vio_as_source(kw):
    s, seen = fly(**kw)
    assert s.vio_off[:2] == [0.0, 0.0] and seen == {"idle"}


def test_a_belly_speed_that_does_not_fit_is_not_used():
    s, seen = fly(belly=(0.0, 0.0))
    assert s.vio_off[:2] == [0.0, 0.0] and "disagree" in seen
    assert fly(belly=(float("nan"), 0.0))[0].vio_off[:2] == [0.0, 0.0]


def test_an_old_belly_speed_is_not_used():
    s, _ = fly(belly_until=5.0)
    assert abs(s.vio_off[0]) < 0.6 * 0.05 * 5.3


def test_big_difference_is_capped():
    s, _ = fly(vio=(1.0, 0.0), belly=(0.6, 0.0))
    assert s.vio_off[0] == pytest.approx(-s.drift_v * 20.0, abs=0.15)


def test_the_belly_path_calls_it():
    s = ps.PositionSupervisor()
    calls = []
    s.on_belly_drift = calls.append
    s.ekf_yaw = 0.0
    assert s.filter_belly_vel(10.0, ([0.3, 0.0, 0.0], [0.01, 0.01, 0.01])) is not None
    assert calls == [10.0]
