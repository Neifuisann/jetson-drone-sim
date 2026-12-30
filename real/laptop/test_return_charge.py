"""Turn home while the pack still covers the way back; refuse a route it cannot fly (2026-12-24).

Before: a mission turned at the FC's 15 % warning wherever it was. Real flights use 10.3 % a minute, so 15 m out left about 4 % at home and
from 85 m out the FC's own landing at 7 % came first. Numbers: 34 real flights, docs/battery-endurance.md "Way home".
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop")]
import flight_console as fc  # noqa: E402
import offboard_exec as oe  # noqa: E402
from mission_nav import MissionNav  # noqa: E402
from test_rth_hardening import _seed_flying_exec  # noqa: E402

AMP, CAP = 20.4, 3300.0


def mission(points, end="rth"):
    r = max(math.hypot(*p) for p in points) + 5
    tasks = [{"type": "goto", "n": float(n), "e": float(e), "agl": 1.2} for n, e in points] + ([{"type": end}] if end else [])
    return MissionNav({"id": "m", "frame": "home_ned", "geofence": {"radius_m": min(r, 200.0)}, "tasks": tasks})


def at(x, rem, amp=AMP):
    """Executive in a mission, x metres out along north, with the breadcrumbs of the way."""
    cfg = oe.ExecConfig(dry_run=False, geofence_radius_m=200.0)
    ex, tr = _seed_flying_exec(cfg=cfg, pos_ned=(0.0, 0.0, -1.2))
    ex.breadcrumbs.reset(home=ex.home)
    ex.breadcrumbs.points += [(float(k), 0.0) for k in np.arange(0.45, x, 0.45)]
    ex._lpos["x"] = float(x)
    ex.update_battery(10.0, 15.2, rem, 4, amp, True)
    return ex, tr


def run_battery(ex, rem, t0=10.0, seconds=4.0):
    ex.state, ex.active_mode = oe.STATE_ACTIVE_MISSION, "mission"
    ex._status["nav_state"] = oe.NAV_OFFBOARD
    for t in np.arange(t0, t0 + seconds, 0.2):
        ex.update_battery(float(t), 15.2, rem, 4, AMP, True)
        ex._check_battery_health(float(t))
    return ex.state


@pytest.mark.parametrize("x,turn_at", [(5, 0.18), (15, 0.22), (50, 0.35), (85, 0.485)])
def test_turns_home_earlier_the_further_out(x, turn_at):
    ex, _ = at(x, 0.9)
    assert run_battery(ex, turn_at + 0.03) == oe.STATE_ACTIVE_MISSION
    ex, _ = at(x, 0.9)
    assert run_battery(ex, turn_at - 0.02) == oe.STATE_ACTIVE_RTH
    assert ex.last_reason == "return_charge_auto_rth"


@pytest.mark.parametrize("speed,extra", [(0.55, 15.0), (0.50, 35.0), (0.45, 45.0)])
def test_out_until_it_turns_then_back_leaves_enough(speed, extra):
    """Out at 0.45 m/s until the rule turns it, back as real returns went: above the FC's own landing at 7 %."""
    ex, _ = at(0.0, 0.95)
    rem, x, t = 0.95 - 0.02, 0.0, 10.0
    while ex.return_margin() > 0.0:
        t, x, rem = t + 0.2, x + 0.09, rem - 0.2 * AMP / 3.6 / CAP
        ex._lpos["x"] = x
        ex.breadcrumbs.maybe_record(x, 0.0, np.full(oe.OBS_NB, 801), home=ex.home)
        ex.update_battery(t, 15.2, rem, 4, AMP, True)
    assert 95.0 < x < 107.0
    assert rem - (x / speed + extra) * AMP / 3.6 / CAP > 0.07


def test_winding_way_and_a_box_count():
    ex, _ = at(10.0, 0.5)
    m0 = ex.return_margin()
    ex.breadcrumbs.points[5:5] = [(2.0, 5.0), (2.0, 5.0)]
    assert ex.return_margin() < m0
    ex, _ = at(10.0, 0.5)
    for t in np.arange(10.2, 130.0, 0.2):
        ex.update_battery(float(t), 15.0, 0.5, 4, 26.0, True)       # heavier: more current
    assert ex.return_margin() < m0 - 0.02


def test_short_dip_and_unknown_charge_do_not_turn():
    ex, _ = at(15.0, 0.9)
    assert run_battery(ex, 0.18, seconds=1.0) == oe.STATE_ACTIVE_MISSION
    ex, _ = at(15.0, 0.9)
    assert run_battery(ex, float("nan")) == oe.STATE_ACTIVE_MISSION
    assert ex.return_margin() is None


def test_mission_that_lands_nearer_than_home_goes_on():
    for end, want in (("land", oe.STATE_ACTIVE_MISSION), ("rth", oe.STATE_ACTIVE_RTH)):
        ex, _ = at(80.0, 0.9)
        ex.mission_ctrl = mission([(90.0, 0.0)], end)
        assert run_battery(ex, 0.40) == want


def test_route_refused_before_the_start():
    def start(points, rem, end="rth", **cfg):
        ex, _ = _seed_flying_exec(cfg=oe.ExecConfig(dry_run=False, geofence_radius_m=200.0, **cfg), pos_ned=(0.0, 0.0, -1.2))
        ex.update_battery(10.0, 16.4, rem, 4, AMP, True)
        return ex.start_mission(10.0, mission(points, end))
    assert start([(60.0, 0.0)], 0.95)[0]
    ok, why = start([(130.0, 0.0)], 0.95)
    assert not ok and why.startswith("battery") and "130 m out" in why
    assert start([(130.0, 0.0)], 0.95, end="land")[0]           # one way
    assert not start([(15.0, 0.0)], 0.25)[0]                    # nearly empty pack
    assert start([(130.0, 0.0)], 0.95, return_charge_check=False)[0]


def test_route_length_from_the_task_under_way():
    nav = mission([(10.0, 0.0), (10.0, 20.0)])
    home = {"n": 0.0, "e": 0.0, "yaw": 0.0}
    assert nav.route_need(home, (0.0, 0.0)) == (30.0, 30.0, 0.0)
    nav.task_idx = 1
    way, back, _ = nav.route_need(home, (10.0, 5.0))
    assert way == 15.0 and back == pytest.approx(math.hypot(10, 20))


def test_console_says_it_when_flown_by_hand():
    def said(margin, mode="none", armed=2):
        m, out = fc.RthVoiceMonitor(), []
        for k in range(20):
            t = 100.0 + 0.5 * k
            ob = {"age": 0.0, "state": "IDLE", "active_mode": mode, "safety": {"return_margin": margin}}
            v = {"age": 0.0, "fc": {"status": {"arming_state": armed, "age": 0.0}}}
            out += [x[0] for x in m.update(ob, v, t)]
        return out.count("return_charge")
    assert said(-0.01) == 1
    assert said(0.05) == said(None) == said(-0.01, mode="mission") == said(-0.01, armed=1) == 0
