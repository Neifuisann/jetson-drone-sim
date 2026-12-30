#!/usr/bin/env python3
"""Third review of the changes of 2026-12-24: six faults, each driven through the real classes on made-up inputs.

1. RTH went on after an EKF reset with the home correction measured before it and landed 0.6 m beside home
2. a low battery started RTH in the tick of an EKF reset, before the position had settled
3. in front of a wide wall 10 m or more from home RTH swung to and fro for 30 s and gave up
4. the stack died in flight and vio_autostart.py waited 60 s, because the state file of the dead stack still said "armed"
5. offboard_node.py started again in flight thought its position was exact
6. a hold in front of the delivery counted as settling: the payload hook fired in the first tick after it

Run: scripts/test.sh real/laptop/test_review_round3.py
"""
import math
import os
import sys
from unittest import mock

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop", "scripts", "sim/tools", "real/loopclose")]
import mission_nav as mn  # noqa: E402
import mission_test as mt  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402
import vio_autostart as va  # noqa: E402
from test_review_planner import Flight, box, flying, room  # noqa: E402
from test_review_restart import again, flown  # noqa: E402


# ---------------------------------------------------------------- offboard_exec.py + rth.py: EKF reset
class Seen(Flight):
    """The lidar picture of home gives the error of the EKF within 1.5 m of home, as long as `pic`."""
    pic = True

    def feed(self):
        super().feed()
        e, near = self.ekf_off - self.src_off, self.pic and math.hypot(*self.p) < 1.5
        self.ex.update_home_anchor(self.t, dict(ok=near, ready=True, inside=near, err_n=float(e[0]), err_e=float(e[1]),
                                                lock_age_s=0.1, snap_age_s=0.1))


@pytest.mark.parametrize("when,pic", [("descent", True), ("acquire", False), ("return", False)])
def test_home_correction_follows_the_reset(when, pic):
    f = Seen(3.0)
    f.ekf_off = np.array([0.0, 0.6])
    f.feed()
    assert f.ex.start_rth(f.t, height_m=1.2)[0]
    f.run(60, {"descent": lambda: f.rth._t3_desc, "acquire": lambda: f.rth.phase == "acquire",
               "return": lambda: f.rth.phase == "return" and math.hypot(*f.p) < 1.0}[when])
    assert abs(f.rth._home_shift[1] - 0.6) < 0.05
    f.back_onto_source()
    f.pic = pic
    f.run(60, lambda: f.ex.state == oe.STATE_LANDING)
    assert f.ex.state == oe.STATE_LANDING and math.hypot(*f.p) < 0.25, (f.p, f.ex.last_reason)


@pytest.mark.parametrize("task", ["rth", "mission"])
def test_low_battery_waits_until_the_reset_has_settled(task):
    f = flying(task, creep=3.0)
    f.volts, f.left = 14.2, 0.10
    if task == "mission":
        f.run(1.0)                      # low, but not yet for bat_debounce_s
    else:
        f.run(6.0)
    f.back_onto_source()
    f.run(4.0)
    assert f.ex.state == oe.STATE_HOLDING, f.ex.events[-4:]
    f.run(5.0, lambda: f.ex.state == oe.STATE_ACTIVE_RTH)
    assert f.ex.state == oe.STATE_ACTIVE_RTH


def test_low_battery_flies_home_from_an_rth_held_by_late_inputs():
    f = flying("rth")
    f.obs_on = False
    f.run(12.0)
    f.volts, f.left = 14.2, 0.10
    f.run(6.0)
    assert f.ex.state == oe.STATE_HOLDING                       # still blind: stay
    f.obs_on = True
    assert f.run(8.0, lambda: f.ex.state == oe.STATE_ACTIVE_RTH)
    assert f.run(60, lambda: f.ex.state == oe.STATE_LANDING) and math.hypot(*f.p) < 0.3


# ---------------------------------------------------------------- rth.py: wide wall
@pytest.mark.parametrize("half,start,wall", [(6, 20, 12), (7, 14, 10), (8, 20, 16)])
def test_rth_goes_round_a_wide_wall_far_from_home(half, start, wall):
    obs = np.array(room(-6, start + 8, 16) + [box(wall, -half, wall + .3, half)])
    c = rth.Return(0.0, height=1.05)
    p, yaw, h, clear = np.array([float(start), 0.0]), math.pi, 1.05, 9.0
    for k in range(20 * 110):
        r = mt.ray_scan(p, yaw, obs, np.radians(np.arange(72) * 5.0))
        v = c.step(.05 * k, -p, yaw, h, (r * 100).astype(np.int64), fresh=True)
        clear = min(clear, mt.clearance_m(p, obs))
        if c.phase in ("land", "hold", "cancel"):
            break
        p, h, yaw = p + v[:2] * .05, max(.15, h - v[2] * .05), rth.wrap(yaw + v[3] * .05)
    assert c.phase == "land" and math.hypot(*p) < 0.3 and clear > 0.8, (c.phase, c.reason, p, clear)


# ---------------------------------------------------------------- vio_autostart.py
def test_autostart_tries_again_soon_when_the_dead_stack_still_says_armed(tmp_path):
    clock, tries = {"t": 1000.0}, []

    def nap(s):
        clock["t"] += s
        if clock["t"] > 1100.0:
            raise SystemExit

    def apply(_body):
        tries.append(clock["t"])
        ok = clock["t"] >= 1024.0       # died at 1020, its state file is fresh for 4 s more
        return {"ok": ok, "msg": "" if ok else "FC is ARMED: a restart takes position, lidar and RTH away for about 30 s. Disarm first"}
    with mock.patch.object(va, "container_running", side_effect=lambda: clock["t"] < 1016.0 or (bool(tries) and tries[-1] >= 1024.0)), \
            mock.patch.object(va.time, "sleep", nap), mock.patch.object(va.time, "monotonic", lambda: clock["t"]), \
            mock.patch.object(va, "d430_present", return_value=True), mock.patch.object(va, "ctl_up", return_value=True), \
            mock.patch.object(va, "recent_apply", return_value=False), mock.patch.object(va, "depth_supervisor_settled", return_value=True), \
            mock.patch.object(va, "settings", return_value=({}, "x")), mock.patch.object(va, "NO_AUTOSTART", str(tmp_path / "no")), \
            mock.patch.object(va, "USER_STOP", str(tmp_path / "stop")), mock.patch.object(va, "apply", apply), \
            mock.patch.object(sys, "argv", ["vio_autostart.py"]):
        with pytest.raises(SystemExit):
            va.main()
    assert tries[0] < 1024.0 <= tries[-1] <= 1030.0, tries


# ---------------------------------------------------------------- offboard_exec.py: started again in flight
def test_restart_in_flight_keeps_the_possible_position_error():
    f = flown()
    f.ex._pos_err.way, f.ex._pos_err.steps, f.ex._pos_err.home, f.ex._pos_err.fixed, f.ex._map_flown = 60.0, 0.5, 0.8, True, True
    g = again(f)
    assert g.home() is not None and g.ex._map_flown and g.ex._pos_err.fixed
    assert g.ex._pos_err.m() >= f.ex._pos_err.m() - 0.01 > 3.0


# ---------------------------------------------------------------- mission_nav.py
def test_a_hold_is_no_settling_time():
    fired = []
    nav = mn.MissionNav({"name": "d", "frame": "home_ned", "geofence": {"radius_m": 60}, "defaults": {"timeout_s": 300},
                         "tasks": [{"type": "deliver_hover", "n": 0.0, "e": 0.0, "agl": 1.2, "settle_s": 3.0, "duration_s": 2.0, "action_name": "x"}]},
                        payload_hook=lambda *_: fired.append(t) or "ok")
    for t in [.05 * k for k in range(20)] + [30.0 + .05 * k for k in range(100)]:
        nav.step_exec({"t": t, "dt": .05, "pos_ned": (0., 0., -1.2), "vel_ned": (0., 0., 0.), "yaw": 0., "h": 1.2, "h_valid": True,
                       "home": {"n": 0., "e": 0., "d": 0., "yaw": 0., "valid": True}, "bins": np.full(72, 800, np.uint16),
                       "bins_fresh": True, "vio_required": False})
    assert len(fired) == 1 and fired[0] >= 32.9, fired
