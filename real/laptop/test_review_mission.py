#!/usr/bin/env python3
"""Seven faults found by reading the mission, RTH and landing code (2026-12-24), each driven in a closed loop on made-up inputs.

1. RTH landed 1.7 m off when the map fell silent once while a correction was owed (the pattern of flight #17 run 2)
2. the turn that looks for sheet A and the "home moved" rule sent the drone to and fro for minutes
3. sheet A further away than 1.9 m made RTH hold for good
4. RTH gave up in the tick it resumed after a position drop-out over 36 s
5. SC up was refused under a mission ceiling below 1.5 m, and that ceiling stayed for the next flight
6. "Start mission" while holding stopped the setpoints with the FC still in Offboard
7. a mission leg timed out in the tick it resumed after a drop-out

Run: scripts/test.sh real/laptop/test_review_mission.py
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", "jetson")]
import mission_nav as mn  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node  # noqa: E402
import rth  # noqa: E402

PX4_MODES = {(1, 6): oe.NAV_OFFBOARD, (1, 4): oe.NAV_AUTO_LAND, (1, 3): oe.NAV_POSCTL}


class Flight:
    """The real executive, RTH and mission code; a drone that follows the velocity setpoint with a 0.25 s lag; home at 0, 0."""

    def __init__(self, x, yaw=math.pi, h=1.2, **cfg):
        self.tr = oe.MockTransport()
        self.ex = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False, **cfg), transport=self.tr)
        self.t, self.p, self.v, self.vz, self.yaw, self.h = 1.0, np.array([float(x), 0.0]), np.zeros(2), 0.0, yaw, h
        self.nav, self.src, self.sc, self.armed, self.sent = oe.NAV_POSCTL, "lidar", 0.0, True, 0
        self.owed = 0.0
        self.sheet = None                   # (N, E) of sheet A, seen by the belly camera
        self.seen, self.fix, self.fix_t = 0, None, -1.0
        self.bins = lambda: np.full(72, 800, np.uint16)
        self.ex.home = oe.make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, h_ground=0.196, t_set=1.0, valid=True, source="arming")
        self.ex._armed_prev = self.ex._airborne = True
        self.feed()

    @property
    def rth(self):
        return getattr(self.ex.rth_ctrl, "rth", self.ex.rth_ctrl)

    def said(self, text):
        return [e for e in self.ex.events if text in str(e)]

    def look(self):
        """Belly picture 5 times a second: 1.40 m per metre of height to the sides, 0.50 ahead and behind."""
        if self.t - self.fix_t < 0.2:
            return
        self.fix_t = self.t
        n, e = self.sheet - self.p
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        inside = abs(c * e - s * n) < 1.40 * self.h and abs(c * n + s * e) < 0.50 * self.h
        self.seen = self.seen + 1 if inside else 0
        self.fix = dict(ids=[45], sheet="A", n=n, e=e, contrast=60, frames=self.seen, locked=self.seen >= 3) if inside else None

    def feed(self):
        ex, t = self.ex, self.t
        ex.update_status(t, 2 if self.armed else 1, self.nav, failsafe=False)
        ex.update_land_detected(t, not self.armed)
        ex.update_local_position(t, self.p[0], self.p[1], -self.h, self.v[0], self.v[1], self.vz, self.yaw,
                                 dist_bottom=self.h, dist_bottom_valid=True)
        ex.update_battery(t, 16.0, 0.8, cell_count=4, current_a=20.0)
        ex.update_attitude(t, 0.0, 0.0)
        ex.update_obstacles(t, self.bins(), depth=True)
        ex.update_rc(t, 0, 0, 0, 0, aux=(self.sc, 0, 0, 0, 0, 0))
        offboard_node.ingest_vio_json(ex, {"source": self.src, "q": 0 if self.src == "none" else 100, "lag_ms": 10.0,
                                           "corr_m": self.owed}, t)
        if self.sheet is not None:
            self.look()
            if self.fix is not None:
                ex.update_pad_fix(t, self.fix)

    def tick(self):
        self.t += 0.05
        self.feed()
        n_sp, n_cmd = len(self.tr.setpoints), len(self.tr.commands)
        self.ex.step(self.t)
        for c in self.tr.commands[n_cmd:]:
            self.nav = PX4_MODES.get(tuple(int(x) for x in c["params"][:2]), self.nav)
            self.ex.update_command_ack(self.t, c["command"], oe.CMD_RESULT_ACCEPTED)
        self.sent = len(self.tr.setpoints) - n_sp
        want, self.vz, turn = np.zeros(2), 0.0, 0.0
        if self.sent and self.nav == oe.NAV_OFFBOARD and not self.tr.modes[-1]["position"]:
            sp = self.tr.setpoints[-1]
            want, self.vz, turn = np.array(sp["vel_ned"][:2]), sp["vel_ned"][2], sp["yawspeed"] or 0.0
        self.v += 0.2 * (want - self.v)
        self.yaw = oe.wrap_pi(self.yaw + turn * 0.05)
        self.p, self.h = self.p + self.v * 0.05, self.h - self.vz * 0.05

    def run(self, sec, until=lambda: False):
        end = self.t + sec
        while self.t < end:
            self.tick()
            if until():
                return True
        return False


def mission(ceiling=2.5, timeout=70.0):
    return {"id": "m", "name": "m", "frame": "home_ned", "geofence": {"radius_m": 12.0, "min_agl_m": 0.3, "max_agl_m": ceiling},
            "defaults": {"timeout_s": timeout}, "tasks": [{"type": "goto", "n": 9.0, "e": 0.0, "agl": 1.1}, {"type": "rth", "height_m": 1.05}]}


# --- 1: a correction still owed ---------------------------------------------------------------------------------------------------

def waited(silent_at=None, silent_s=0.0, source="vio", paid_at=1e9, back=True):
    """Seconds over home between the first wait for the owed correction and the start of the way down."""
    f = Flight(1.0)
    f.owed = 1.7
    assert f.ex.start_rth(f.t, height_m=1.2)[0]
    assert f.run(30.0, lambda: f.rth._owed_t is not None)
    t0 = f.t

    def down():
        dt = f.t - t0
        f.src = source if silent_at is not None and dt >= silent_at and (dt < silent_at + silent_s or not back) else "lidar"
        f.owed = 1.7 if dt < paid_at else 0.05
        return f.rth._t3_desc or f.rth.phase in ("land", "hold") or f.ex.state != oe.STATE_ACTIVE_RTH
    assert f.run(40.0, down)
    assert f.rth.phase != "hold"
    return f.t - t0


def test_a_map_that_falls_silent_does_not_end_the_wait():
    cap = rth.RTH_DEFAULTS["map_owed_wait_s"]
    assert waited() == pytest.approx(cap, abs=0.3)
    assert waited(3.0, 0.2) == pytest.approx(cap, abs=0.3)                 # was 3.05 s
    assert waited(3.0, back=False) == pytest.approx(cap, abs=0.3)


def test_descent_begins_two_seconds_after_the_map_says_it_is_taken():
    assert waited(paid_at=4.0) == pytest.approx(6.0, abs=0.4)
    assert waited(4.5, 0.5, paid_at=4.0) == pytest.approx(7.0, abs=0.5)     # silent in between: two seconds anew


def test_without_an_owed_correction_nothing_waits_and_none_is_left_for_the_next_flight():
    for src in ("lidar", "vio"):
        f = Flight(1.0)
        f.src, f.owed = src, 0.1
        f.ex.start_rth(f.t, height_m=1.2)
        assert f.run(30.0, lambda: f.rth._t3_desc) and f.rth._owed_t is None
    f = Flight(1.0)
    f.owed = 1.7
    f.run(1.0)
    f.src = "vio"
    f.run(1.0)
    assert f.ex._build_obs(f.t, 0.05)["map_owed_m"] == pytest.approx(1.7)
    f.armed = False
    f.run(0.5)
    f.armed = True
    f.run(0.5)
    assert f.ex._build_obs(f.t, 0.05)["map_owed_m"] == 0.0


def test_a_long_wait_does_not_use_up_the_time_for_centring():
    """0.33 m off at the end of the wait: centre and land, not 'fallback centering timeout'."""
    f = Flight(0.6)
    f.owed = 1.7
    f.ex.start_rth(f.t, height_m=1.2)
    assert f.run(30.0, lambda: f.rth._owed_t is not None)
    f.run(14.8)
    f.p, f.v = np.array([0.33, 0.0]), np.zeros(2)       # the correction moves the position
    assert f.run(12.0, lambda: f.ex.state != oe.STATE_ACTIVE_RTH)
    assert f.ex.state == oe.STATE_LANDING, f.ex.last_reason


# --- 2 and 3: sheet A --------------------------------------------------------------------------------------------------------------

def to_sheet(sheet, h=1.2, x=1.0, blind_sector=False, sec=150.0):
    f = Flight(x, yaw=0.0 if blind_sector else math.pi, h=h, pad_guidance_enabled=True)
    f.sheet, f.src, f.ex._pos_err.way = np.array(sheet), "vio", 12.0

    def bins():
        b = np.full(72, 800, np.uint16)
        y = math.degrees(f.yaw) % 360.0
        if f.ex.rth_ctrl is not None and f.rth._srch_yaw is not None and not (y < 10 or y > 350):
            b[40] = 65535       # while it turns, one sector behind is unknown at most headings
        return b
    if blind_sector:
        f.bins = bins
    assert f.ex.start_rth(f.t, height_m=h)[0]
    t0 = f.t
    ended = f.run(sec, lambda: f.ex.state != oe.STATE_ACTIVE_RTH and f.ex.state != oe.STATE_ENTERING)
    return f, float(np.linalg.norm(f.sheet - f.p)), f.t - t0, ended


def test_search_goes_to_the_sheet_it_sees_and_ends():
    f, off, took, ended = to_sheet((1.2, 0.0), blind_sector=True)
    assert ended, "still circling after %.0f s: %s" % (took, f.said("flying back")[-2:])
    assert f.ex.state == oe.STATE_LANDING and off < 0.15, (f.ex.state, f.ex.last_reason, off)


def test_search_has_one_time_limit():
    """The sheet is lost each time the drone has moved 0.36 m towards it: 720 deg of turning alone take 67 s with the ways back."""
    f = Flight(1.0, yaw=0.0, pad_guidance_enabled=True)
    f.src, f.ex._pos_err.way, f.sheet = "vio", 12.0, np.array([0.55, 0.0])
    look = f.look

    def searching():
        return f.ex.rth_ctrl is not None and f.rth._srch_yaw is not None

    def lose():
        look()
        if not searching() or float(np.linalg.norm(f.p)) > 0.36:
            f.fix, f.seen = None, 0
    f.look = lose
    f.bins = lambda: np.where((np.arange(72) == 40) & (searching() and f.rth.phase == "acquire"), 65535, 800).astype(np.uint16)
    f.ex.start_rth(f.t, height_m=1.2)
    assert f.run(40.0, searching)
    t0 = f.t
    assert f.run(120.0, lambda: f.ex.state != oe.STATE_ACTIVE_RTH)
    assert f.t - t0 < 62.0


@pytest.mark.parametrize("east", [1.0, 1.8, 2.0, 2.05])
def test_sheet_two_metres_away_is_landed_on(east):
    f, off, _, _ = to_sheet((0.0, east), h=1.5, x=4.0)
    assert f.ex.state == oe.STATE_LANDING and off < 0.15, (f.ex.state, f.ex.last_reason, off)


@pytest.mark.parametrize("fix", [{"n": 2.6, "e": 0.0}, {"n": None, "e": 0.0}, {"e": 0.0}, {"n": float("nan"), "e": 0.0}])
def test_unusable_fix_is_no_fix(fix):
    c = rth.Return(0.0, height=1.2, params={"pad_available": True, "pad_skip_align_without_lock": True})
    f = dict(fix, locked=True, ids=[45])
    for i in range(400):
        c.step(i * 0.05, (0.0, 0.0), 0.0, 1.2, np.full(72, 400), fix=f)
        if c.phase in ("land", "hold"):
            break
    assert c.phase == "land", c.reason


def test_gate_and_rth_use_one_limit():
    assert oe.ExecConfig().pad_home_id_max_disagreement_m == rth.RTH_DEFAULTS["pad_max_offset_m"] == 2.5
    f = Flight(1.0, pad_guidance_enabled=True, pad_home_id_max_disagreement_m=2.2)
    f.ex.start_rth(f.t, height_m=1.2)
    assert f.rth.cfg["pad_max_offset_m"] == 2.2


# --- 4 and 7: a position drop-out in the air --------------------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [10.0, 45.0, 90.0])
def test_rth_goes_on_after_a_drop_out(gap):
    f = Flight(12.0)
    f.ex.start_rth(f.t, height_m=1.2)
    f.run(8.0)
    f.src = "none"
    f.run(gap)
    assert f.ex.state == oe.STATE_HOLDING
    f.src = "lidar"
    assert f.run(5.0, lambda: f.ex.state == oe.STATE_ACTIVE_RTH)
    f.tick()
    assert float(np.linalg.norm(f.v)) < 0.1             # from a standstill, not with the speed of before
    assert f.run(60.0, lambda: f.ex.state == oe.STATE_LANDING), (f.ex.state, f.ex.last_reason)
    assert float(np.linalg.norm(f.p)) < 0.3


def test_rth_that_makes_no_headway_still_gives_up():
    """The timers go on running while RTH does: a wall all round ends in a hold as before."""
    c = rth.Return(0.0, height=1.2, params={"pad_available": False})
    t = 0.0
    while t < 120.0 and c.phase != "hold":
        c.step(t, (-6.0, 0.0), 0.0, 1.2, np.full(72, 125))
        t += 0.05
    assert c.phase == "hold" and t < 60.0


def test_mission_leg_does_not_time_out_on_a_hold():
    f = Flight(0.0, yaw=0.0, h=1.1)
    assert f.ex.start_mission(f.t, mn.MissionNav(mission()))[0]
    f.run(8.0)
    f.src = "none"
    f.run(65.0)
    f.src = "lidar"
    assert f.run(8.0, lambda: f.ex.state == oe.STATE_ACTIVE_MISSION)
    f.run(5.0)
    assert f.ex.state == oe.STATE_ACTIVE_MISSION and not f.said("timed out")


def test_mission_leg_still_times_out_while_it_flies():
    f = Flight(0.0, yaw=0.0, h=1.1)
    f.ex.start_mission(f.t, mn.MissionNav(mission(timeout=5.0)))
    f.run(12.0)
    assert f.said("timed out")


# --- 5 and 6: SC, limits, start while running -------------------------------------------------------------------------------------

def in_mission(ceiling):
    f = Flight(0.0, yaw=0.0, h=1.1)
    f.bridge = offboard_node.CommandBridge(f.ex, lambda: f.t)
    code, obj = f.bridge.handle("POST", "/mission/start", {"mission": mission(ceiling)})
    assert code == 200, obj
    f.run(6.0)
    assert f.ex.state == oe.STATE_ACTIVE_MISSION and f.ex.cfg.max_agl_m == ceiling
    return f


def limits(f):
    return f.ex.cfg.geofence_radius_m, f.ex.cfg.min_agl_m, f.ex.cfg.max_agl_m


def test_sc_brings_the_drone_home_under_a_low_mission_ceiling():
    f = in_mission(1.4)
    f.sc = 1.0
    f.run(0.5)
    assert f.ex.state == oe.STATE_ACTIVE_RTH, f.said("SC up")
    assert f.rth.height == pytest.approx(1.4)           # the ceiling may be a real one
    assert limits(f) == (15.0, 0.25, 3.0)
    f.run(60.0, lambda: f.ex.state == oe.STATE_LANDING)
    assert f.ex.state == oe.STATE_LANDING


def test_automatic_rth_is_not_refused_by_the_ceiling_and_can_still_land():
    f = in_mission(1.4)
    f.ex._last_rth_height = 1.5
    assert f.ex.start_rth(f.t, height_m=f.ex._last_rth_height, reason="low_battery_auto_rth")[0]
    assert f.rth.height == pytest.approx(1.4) and f.ex.cfg.geofence_radius_m == 12.0        # still the mission's fence
    f = Flight(3.0, h=0.5)
    f.ex.state, f.nav = oe.STATE_ACTIVE_MISSION, oe.NAV_OFFBOARD
    f.ex.base_limits = (15.0, 0.25, 3.0)
    f.ex.cfg.max_agl_m = 0.5                                # nothing lands from 0.5 m
    f.feed()
    assert f.ex.start_rth(f.t, height_m=1.5)[0]
    assert f.run(60.0, lambda: f.ex.state == oe.STATE_LANDING), (f.ex.state, f.ex.last_reason, f.h)


@pytest.mark.parametrize("end", ["cancel", "disarm"])
def test_mission_limits_end_with_the_mission(end):
    f = in_mission(1.4)
    if end == "cancel":
        f.bridge.handle("POST", "/mission/cancel", {})
    else:
        f.armed = False
    f.run(0.2)
    assert limits(f) == (15.0, 0.25, 3.0)
    f.armed = True
    f.nav = oe.NAV_POSCTL
    f.run(1.0)
    f.sc = 1.0
    f.run(0.5)
    if end == "cancel":
        assert f.ex.state == oe.STATE_ENTERING, f.said("SC up")
        assert f.rth.height == pytest.approx(1.5)


def test_a_senseless_height_is_still_refused():
    f = Flight(3.0)
    for h in (float("nan"), 50.0, 0.1, "x"):
        assert not f.ex.start_rth(f.t, height_m=h)[0] and f.ex.state == oe.STATE_IDLE


def test_start_while_a_task_runs_changes_nothing():
    f = in_mission(2.5)
    f.ex.pause_mission(f.t)
    f.tick()
    before = (f.ex.state, f.ex.last_reason, f.ex.mission_ctrl, limits(f))
    code, _ = f.bridge.handle("POST", "/mission/start", {"mission": mission(1.4)})
    assert code == 409
    assert (f.ex.state, f.ex.last_reason, f.ex.mission_ctrl, limits(f)) == before
    f.tick()
    assert f.sent == 1 and f.nav == oe.NAV_OFFBOARD         # setpoints go on
    assert f.ex.resume_mission(f.t)[0]

    f = Flight(6.0)
    f.ex.start_rth(f.t, height_m=1.2)
    f.run(5.0)
    ctrl = f.ex.rth_ctrl
    for state in (oe.STATE_ACTIVE_RTH, oe.STATE_LANDING):
        f.ex.state = state
        ok_m, _ = f.ex.start_mission(f.t, mn.MissionNav(mission()))
        ok_r, _ = f.ex.start_rth(f.t, height_m=1.2)
        assert not ok_m and not ok_r and f.ex.state == state and f.ex.rth_ctrl is ctrl


def test_rth_can_still_replace_a_mission_or_a_held_rth():
    f = in_mission(2.5)
    assert f.ex.start_rth(f.t, height_m=1.2)[0] and f.ex.state == oe.STATE_ACTIVE_RTH
    f.run(1.0)
    f.ex._enter_hold(f.t, "route blocked")
    assert f.ex.start_rth(f.t, height_m=1.2)[0] and f.ex.state == oe.STATE_ACTIVE_RTH


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
