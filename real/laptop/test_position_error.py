"""How far off the position may be (offboard_exec.PositionError) and the turn over home that looks for sheet A (rth.py pad_search_*).

    scripts/ros.sh python3 -m pytest real/laptop/test_position_error.py
Numbers behind the rule: docs/journal/2026-12-22_map-lock-and-vio.md section 26.
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "real/jetson"))
sys.path.insert(0, os.path.join(ROOT, "real/laptop"))
import flight_console as fc  # noqa: E402
import offboard_exec as oe  # noqa: E402


def fly(p, x0, x1, fix=False, owed=0.0, n=200):
    for x in np.linspace(x0, x1, n):
        p.update(float(x), 0.0, fix, owed)


def test_grows_with_the_way_and_falls_with_a_map_fix():
    p = oe.PositionError()
    fly(p, 0, 0, fix=True)
    assert p.m() < 0.45
    fly(p, 0, 9)
    assert abs(p.m() - math.hypot(.25 + .4 * 3, .3)) < 0.03
    p.update(9.0, 0.0, True)
    assert p.m() < 0.45


def test_hover_noise_and_jumps_are_not_way():
    p, r = oe.PositionError(), np.random.RandomState(0)
    for _ in range(2000):
        p.update(*r.normal(0, .04, 2), False)
    assert p.way < 1.0
    w = p.way
    p.update(5.0, 0.0, False)           # EKF reset
    assert p.way == w
    p.update(float("nan"), 0.0, False)
    assert p.way == w


def test_flight_17_2_a_fix_the_ekf_has_not_taken_does_not_count():
    p = oe.PositionError()
    fly(p, 0, 0, fix=True)
    fly(p, 0, 43)
    assert p.m() > 2.5
    p.update(43.0, 0.0, True, 1.66)     # map fix at 1.1 m height, then landing
    assert p.m() > 1.6
    p.update(43.0, 0.0, False)
    assert p.m() > 2.5


def test_home_taken_before_the_first_fix_stays_doubtful_until_it_is_seen():
    p = oe.PositionError()
    fly(p, 0, 16)
    p.update(16.0, 0.0, True)
    assert p.m() > 1.7 and p.m(home_seen=True) < 0.45


def test_executive_feeds_it_and_resets_at_arming():
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())

    def run(t0, x0, x1, src):
        for k in range(100):
            t = t0 + .05 * k
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL, False, True)
            ex.update_local_position(t, x0 + (x1 - x0) * k / 99., 0, -1, 0, 0, 0, 0, dist_bottom=1.0, dist_bottom_valid=True)
            ex.update_vio(t, quality=90, source=src)
            ex.step(t)
        return t
    run(1.0, 0, 0, "lidar")
    t = run(6.0, 0, 8, "vio")
    assert 1.2 < ex.pos_err_m(t) < 1.6
    assert abs(ex._build_obs(t, .05)["pos_err_m"] - ex.pos_err_m(t)) < 1e-9
    ex.update_map_owed(t, 1.5)
    t = run(t + .05, 8, 8, "lidar")     # map_owed goes stale after a while: taken in
    assert ex.pos_err_m(t) < 0.45
    ex.update_status(t + .1, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, False, True)
    run(t + .2, 8, 14, "vio")
    ex.update_status(t + 9, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, False, True)
    ex.update_status(t + 9.1, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL, False, True)
    assert ex._pos_err.way == 0.0


def over_home(err, fix_at_deg=None, pad=True, secs=60.0, blind_deg=()):
    """RTH hovering over home. Returns (deg turned before it went on, tier, events)."""
    import rth
    r = rth.Return(0.0, params={"pad_skip_align_without_lock": True, "acquire_timeout_s": 2.5})
    r.phase, r.arrival, r._pad_available, r._pos_err_m = "acquire", 0.0, pad, err
    ev, yaw, turned = [], 0.0, 0.0
    r._emit = lambda m, *a, **k: ev.append(m)
    bins = np.full(72, 800, np.uint16)
    for k in range(int(secs / .05)):
        fix = {"n": 1.2, "e": 0.0, "locked": True} if fix_at_deg is not None and math.degrees(turned) >= fix_at_deg else None
        b = bins.copy()
        if blind_deg and blind_deg[0] < math.degrees(turned) < blind_deg[1]:
            b[0] = 65535
        v = r.step(.05 * k, (0.0, 0.0), yaw, 1.05, b, fix=fix)
        assert float(v[2]) == 0.0 or r._landing_tier is not None
        if r._landing_tier is not None or r.phase not in ("acquire",) or r.reason:
            break
        turned += float(v[3]) * .05
        yaw = (yaw + float(v[3]) * .05 + math.pi) % (2 * math.pi) - math.pi
    return math.degrees(turned), r._landing_tier, ev


def test_turns_over_home_only_when_the_position_is_doubtful():
    turned, tier, ev = over_home(1.5)
    assert 355 < turned < 365 and tier == "ekf_clear" and any("turning once" in e for e in ev), (turned, tier, ev)
    assert over_home(0.4)[0] == 0.0
    assert over_home(1.5, pad=False)[0] == 0.0


def test_stops_turning_when_the_sheet_is_seen():
    turned, tier, _ = over_home(1.5, fix_at_deg=70)
    assert 69 < turned < 72 and tier == "pad"


def test_an_unknown_sector_on_the_way_round_does_not_end_the_return():
    turned, tier, ev = over_home(1.5, blind_deg=(90, 130))
    assert 355 < turned < 365 and tier == "ekf_clear", (turned, tier, ev)
    turned, tier, _ = over_home(1.5, fix_at_deg=100, blind_deg=(90, 130))
    assert 99 < turned < 132 and tier == "pad"                      # that direction was seen clear less than 5 s before
    turned, tier, _ = over_home(1.5, blind_deg=(90, 9999))          # blind ahead for good: the turn itself shows every direction (until 2026-12-24 it held)
    assert 355 < turned < 725 and tier == "ekf_clear"


def test_console_warns_over_home_only():
    def said(err, phase="acquire", mode="rth"):
        m, out = fc.RthVoiceMonitor(), []
        ob = {"age": 0.0, "state": "ACTIVE_RTH", "active_mode": mode, "safety": {"pos_err_m": err}, "rth": {"phase": phase}}
        for k in range(20):
            out += [x[1] for x in m.update(ob, {"age": 0.0, "fc": {"status": {"arming_state": 2, "age": 0.0}}}, 100.0 + .5 * k)]
        return [x for x in out if "metres off" in x]
    assert "2 metres" in said(2.1)[0]
    assert not said(0.6) and not said(2.1, phase="return") and not said(None)
