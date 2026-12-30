#!/usr/bin/env python3
"""Eight faults of the route planner and the task logic (2026-12-24), each driven in a closed loop on made-up inputs.

1+6. a goal behind a 1 m crate was "unreachable" (A* stopped at 2500 cells), and three searches ran in one 20 Hz tick
2. one late obstacle or position message ended a mission or RTH for good
3. a heading reset of 0.0 deg ended the task as "EKF reset step 0.00 m"
4. after an EKF position reset back onto its source the drone hovered until the battery was empty
5. "Set home here" during a mission moved home, B and the landing place
7. RTH saw 4 m to each side: an 8 m wide wall was "route blocked"
8. a return beside the way out doubled the way home for the battery check; past 500 breadcrumbs those next to home were dropped

Run: scripts/test.sh real/laptop/test_review_planner.py
"""
import math
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop", "scripts", "sim/tools", "real/loopclose")]
import mission_nav as mn  # noqa: E402
import mission_test as mt  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node  # noqa: E402
import rth  # noqa: E402
from obstacle_px4 import lidar_bins  # noqa: E402
from test_review_mission import Flight as Base, mission  # noqa: E402

ANG = np.radians(np.arange(360))


def box(n0, e0, n1, e1):
    return [(n0 + n1) / 2, (e0 + e1) / 2, abs(n1 - n0) / 2 + .05, abs(e1 - e0) / 2 + .05, 3.0]


def room(n0, n1, half):
    return [box(n0, -half, n0, half), box(n1, -half, n1, half), box(n0, -half, n1, -half), box(n0, half, n1, half)]


# --- 1 + 6: ways round ------------------------------------------------------------------------------------------------------------

def fly(obs, goal_n, sec=130.0, seed=1):
    obs, rng = np.array(obs), np.random.RandomState(seed)
    nav = mn.MissionNav({"name": "d", "frame": "home_ned", "geofence": {"radius_m": 60},
                         "defaults": {"timeout_s": 300, "accept_radius_m": .35, "speed_ms": .5},
                         "tasks": [{"type": "goto", "n": goal_n, "e": 0.0, "agl": 1.2}]})
    p, v, yaw, turn, clear = np.zeros(2), np.zeros(2), 0.0, 0.0, 9.0
    for k in range(int(sec / .05)):
        if k % 2 == 0:
            r = mt.ray_scan(p, yaw, obs, ANG)
            bins = lidar_bins(np.where(r < 8, r + rng.normal(0, .02, 360), 8.), 0., -math.pi / 180, 0., 0., 1.2)
        q = nav.step_exec({"t": .05 * k, "dt": .05, "pos_ned": (p[0], p[1], -1.2), "vel_ned": (v[0], v[1], 0.), "yaw": yaw, "h": 1.2,
                           "h_valid": True, "home": {"n": 0., "e": 0., "d": 0., "yaw": 0., "valid": True}, "bins": bins,
                           "bins_fresh": True, "vio_required": False})
        if q["done"] or q["request_rth"] or q.get("request_hold"):
            break
        v += .25 * (np.array([q["vn"], q["ve"]]) - v)
        turn += .25 * (q["yaw_rate"] - turn)
        p, yaw = p + .05 * v, mn.wrap_pi(yaw + .05 * turn)
        clear = min(clear, mt.clearance_m(p, obs))
    return types.SimpleNamespace(done=bool(q["done"]), why=str(q.get("reason")), t=.05 * k, clear=clear, p=p)


SCENES = {
    "crate 1 m wide, 4 m ahead": (room(-3, 16, 8) + [box(4, -.5, 5, .5)], 12.0),
    "wall 16 m wide in a 30 m room": (room(-15, 20, 15) + [box(4, -8, 4, 8)], 9.0),
    "door 2.0 m wide, 3 m aside": (room(-3, 16, 7) + [box(7, -7, 7, 2), box(7, 4, 7, 7)], 12.0),
}


@pytest.mark.parametrize("name", sorted(SCENES))
def test_finds_the_way_round(name, monkeypatch):
    ticks = []
    if hasattr(mn, "AStarSearch"):
        adv = mn.AStarSearch.advance

        def advance(self, cells):
            before = self.cells
            out = adv(self, cells)
            ticks.append(self.cells - before)
            return out
        monkeypatch.setattr(mn.AStarSearch, "advance", advance)
    r = fly(*SCENES[name])
    assert r.done, r
    assert r.clear > 0.40, r                # beyond the 0.40 m radius of the drone
    assert ticks and max(ticks) <= 1500     # 0.09 s of the Nano


def random_hall(seed):
    """34 m long, one or two walls with a door of 2.0-2.6 m (0.1 m less by box()), up to four crates."""
    r = np.random.RandomState(1000 + seed)
    half, n = r.uniform(4, 9), 5.0
    w = room(-3, 34, half)
    for _ in range(r.randint(1, 3)):
        c, g = r.uniform(-half + 1.6, half - 1.6), r.uniform(1.0, 1.3)
        w += [box(n, -half, n, c - g), box(n, c + g, n, half)]
        n += r.uniform(8, 12)
    for _ in range(r.randint(0, 5)):
        a, e = r.uniform(8, 28), r.uniform(-half + 1, half - 1)
        w.append(box(a, e - .4, a + .8, e + .4))
    return w


# Halls with a gap of 2.0 m or more where the drone hovered 20 s and gave up, out of 640 (2026-12-24):
# 16, 49, 52: searched from the middle of its grid cell, checked the way from where it was, dropped it for grazing one cell, searched again.
# 346, 367: a way round to the edge of the grid counted as shorter than the way to the goal, so the door was never tried.
# 353: a "shorter" way between two crates 1.7 m apart, where the guard does not let it in, with open floor beside them.
# 639: with the full margin the way ended in front of a wall; the drone flew in and out of that dead end until the time was up.
@pytest.mark.parametrize("k", [16, 49, 52, 346, 353, 367, 639])
def test_does_not_give_up_in_front_of_an_open_way(k):
    r = fly(random_hall(k), 30.0, sec=260.0, seed=k)
    assert r.done and r.clear > 0.30, r         # 0.70 m from its middle


def test_a_way_that_ends_at_the_edge_of_the_grid_counts_to_the_goal():
    assert mn._way_to_goal((0., 0.), [(0., 8.), (10., 8.)], (30., 0.)) == pytest.approx(18 + math.hypot(20, 8))
    assert mn._way_to_goal((0., 0.), [(5., 0.)], (5., 0.)) == pytest.approx(5.0)


def test_the_way_starts_where_the_drone_is():
    """From many places beside walls: the first leg of a new way is always one that the drone may fly."""
    rng, n = np.random.RandomState(4), 0
    grid = grid_with([(5, -7, 5, -1), (5, 1.2, 5, 7), (-3, -7, -3, 7), (-3, -7, 9, -7), (-3, 7, 9, 7), (1, 2, 2, 2.6)])
    for _ in range(300):
        p = (rng.uniform(-2.5, 4.6), rng.uniform(-6.5, 6.5))
        if grid.occ[grid.world_to_cell(*p)] >= grid.cfg.occ_thresh:
            continue
        way = grid.plan_astar(p, (8.0, 0.0))
        if way:
            inside = grid.blocked[grid.world_to_cell(*p)]
            n += not inside
            assert inside or grid.leg_clear(p, way[0]), (p, way)
    assert n > 100


def test_a_drone_inside_the_margin_may_leave_it_but_not_through_a_wall():
    grid = grid_with([(4, -5, 4, 5)])
    grid.rebuild_inflation()
    p = (3.3, 0.0)                                              # 0.7 m from the wall, margin 0.95 m
    assert grid.blocked[grid.world_to_cell(*p)] and not grid.segment_clear(p, (1.0, 0.0))
    assert grid.leg_clear(p, (1.0, 0.0))
    assert not grid.leg_clear(p, (8.0, 0.0))                    # through the wall
    assert not grid.leg_clear(p, (3.3, 3.0))                    # along it, inside the margin all the way
    assert not grid.leg_clear((1.0, 0.0), (3.3, 0.0))           # into the margin


def test_the_way_out_of_the_margin_is_the_first_leg():
    """Left out until 2026-12-24: the drone found and dropped the same way every other tick and stood still (hall 353)."""
    grid = grid_with([(4, -5, 4, 5), (2.2, -5, 2.2, 0.6)])      # a slot 1.8 m wide, open to the right
    grid.rebuild_inflation()
    p = np.array([3.1, 0.3])
    path = grid.plan_astar(p, (-3.0, 0.0))
    assert path and grid.blocked[grid.world_to_cell(*p)]
    legs = list(zip([tuple(p)] + [tuple(q) for q in path], path))
    assert not grid.blocked[grid.world_to_cell(*path[0])] and np.hypot(*(np.array(path[0]) - p)) < 1.25
    assert grid.leg_clear(*legs[0]) and all(grid.segment_clear(x, y) for x, y in legs[1:]), path


def test_a_goal_without_a_way_ends_after_the_patience_time_and_says_why():
    r = fly(room(-3, 16, 8) + [box(8, -2, 8, 2), box(12, -2, 12, 2), box(8, -2, 12, -2), box(8, 2, 12, 2)], 10.0)
    assert not r.done and "cut off by obstacles" in r.why, r
    assert 30.0 < r.t < 120.0


@pytest.mark.parametrize("first_n,now_n,goes_on", [(14.0, 27.0, True), (14.0, 34.0, False), (34.0, 34.0, True)])
def test_a_way_round_does_not_lead_the_drone_ever_further_away(first_n, now_n, goes_on):
    """SITL 2026-12-24: heading 5.5 deg off, the waypoint 30 m out lay behind the corridor wall. Each new plan starts from where the drone
    is, so the limit for ways round (15 m) never bit: it flew 27 m past the waypoint, round a corner and on, until the time was up."""
    nav = mn.MissionNav({"name": "d", "frame": "home_ned", "geofence": {"radius_m": 60},
                         "tasks": [{"type": "goto", "n": 14.0, "e": 0.0, "agl": 1.2}]})
    nav.grid = mn.LocalOccupancyGrid(nav.cfg, (14.0, 0.0)) if hasattr(mn, "LocalOccupancyGrid") else nav.grid
    goal, events = np.array([14.0, 0.0]), []
    for t, n in ((0.0, first_n), (5.0, now_n)):
        nav.grid.recenter(np.array([n, 4.0]))
        for _ in range(400):
            nav._plan_tick(t, np.array([n, 4.0]), goal, 0.3, events)
            if nav._search is None:
                break
    assert bool(nav._detour_path) == goes_on, events
    if not goes_on:
        assert nav._blocked_since == 5.0 and "been 4 m from it, now 20 m" in events[-1]


def grid_with(walls):
    g = mn.MissionNav({"name": "r", "frame": "home_ned", "tasks": [{"type": "goto", "n": 8.0, "e": 0.0, "agl": 1.2}]})
    cfg = g.cfg
    grid = mn.LocalOccupancyGrid(cfg)
    for n0, e0, n1, e1 in walls:
        for s in np.linspace(0, 1, 200):
            grid.occ[grid.world_to_cell(n0 + s * (n1 - n0), e0 + s * (e1 - e0))] = 5.0
    grid._dirty = grid._dirty_carve = True
    return grid


def test_a_search_cut_short_is_not_the_same_as_no_way():
    grid = grid_with([(4, -5, 4, 5)])
    assert not grid.plan_astar((0., 0.), (8., 0.), max_expansions=200)
    assert grid.plan_status == "running"
    assert len(grid.plan_astar((0., 0.), (8., 0.))) > 0
    assert grid.plan_status == "found"
    grid = grid_with([(6, -2, 6, 2), (10, -2, 10, 2), (6, -2, 10, -2), (6, 2, 10, 2)])
    assert not grid.plan_astar((0., 0.), (8., 0.))
    assert grid.plan_status == "no way"


# --- 2 to 5: the executive --------------------------------------------------------------------------------------------------------

class Flight(Base):
    """With EKF resets, message gaps, and pos_supervisor's own position 5 times a second."""

    def __init__(self, *a, **k):
        self.rst = dict(xy=0, vxy=0, z=0, hdg=0)
        self.ekf_off, self.src_off = np.zeros(2), np.zeros(2)
        self.obs_on = self.lpos_on = self.valid = True
        self.volts, self.left, self.turned, self.stick, self.json_t = 16.0, 0.8, 0.0, 0.0, -1.0
        super().__init__(*a, **k)

    def feed(self):
        ex, ingest = self.ex, offboard_node.ingest_vio_json
        lpos, obst, bat, rc = ex.update_local_position, ex.update_obstacles, ex.update_battery, ex.update_rc

        def new_lpos(t, x, y, z, vx, vy, vz, yaw, **k):
            if self.lpos_on:
                lpos(t, x + self.ekf_off[0], y + self.ekf_off[1], z, vx, vy, vz, oe.wrap_pi(yaw + self.turned), xy_valid=self.valid,
                     xy_reset_counter=self.rst["xy"], vxy_reset_counter=self.rst["vxy"], z_reset_counter=self.rst["z"],
                     heading_reset_counter=self.rst["hdg"], **k)

        def new_json(ex_, d, t):
            if t - self.json_t > 0.19:
                self.json_t = t
                ingest(ex_, dict(d, vio_pos=list(self.p + self.src_off) + [-self.h], ekf_pos=list(self.p + self.ekf_off) + [-self.h],
                                 ekf_age=0.02), t)
        ex.update_local_position = new_lpos
        ex.update_obstacles = lambda *a, **k: obst(*a, **k) if self.obs_on else None
        ex.update_battery = lambda t, v, r, **k: bat(t, self.volts, self.left, **k)
        ex.update_rc = lambda t, roll, *a, **k: rc(t, self.stick, *a, **k)
        offboard_node.ingest_vio_json = new_json
        try:
            super().feed()
        finally:
            offboard_node.ingest_vio_json = ingest
            del ex.update_local_position, ex.update_obstacles, ex.update_battery, ex.update_rc

    def back_onto_source(self, reset="xy"):
        """The EKF had crept away from its source and is put back onto it."""
        self.ekf_off = np.zeros(2)
        self.rst[reset] += 1


def flying(task, creep=0.0):
    f = Flight(0.0, yaw=0.0) if task == "mission" else Flight(9.0)
    f.ekf_off = np.array([0.0, float(creep)])
    f.feed()
    if task == "mission":
        assert f.ex.start_mission(f.t, mn.MissionNav(mission()))[0]
    else:
        assert f.ex.start_rth(f.t, height_m=1.2)[0]
    f.run(8.0)
    assert f.ex.state == "ACTIVE_" + task.upper()
    return f


TASKS = pytest.mark.parametrize("task", ["mission", "rth"])


def lands_at_home(f):
    if f.ex.active_mode == "mission":                   # the mission ends with its own RTH
        reached = [0.0]
        assert f.run(60.0, lambda: reached.append(f.p[0]) or f.ex.state != oe.STATE_ACTIVE_MISSION)
        assert max(reached) > 8.5
    return f.run(60.0, lambda: f.ex.state == oe.STATE_LANDING) and math.hypot(*f.p) < 0.3


@TASKS
@pytest.mark.parametrize("what,gap", [("obs_on", 1.2), ("lpos_on", 0.6)])
def test_late_messages_only_stop_the_drone_for_a_moment(task, what, gap):
    f = flying(task)
    setattr(f, what, False)
    f.run(gap)
    setattr(f, what, True)
    f.run(0.5)
    assert f.ex.state == "ACTIVE_" + task.upper() and f.tr.setpoints[-1]["vel_ned"][:2] == (0.0, 0.0)
    f.run(1.0)
    assert lands_at_home(f)


@TASKS
def test_messages_that_stay_away_end_the_task(task):
    f = flying(task)
    f.obs_on = False
    f.run(8.0)
    assert f.ex.state == "ACTIVE_" + task.upper() and math.hypot(*f.v) < 0.02
    f.run(4.0)
    assert f.ex.state == oe.STATE_HOLDING and "obstacles" in f.ex.last_reason
    f.obs_on = True
    f.run(5.0)
    assert f.ex.state == oe.STATE_HOLDING


def test_the_pilot_has_the_drone_while_it_waits():
    f = flying("mission")
    f.obs_on = False
    f.run(3.0)
    f.stick = 0.6
    f.run(0.2)
    assert f.ex.state == oe.STATE_CANCELLED
    f = flying("mission")
    f.obs_on = False
    f.run(3.0)
    assert f.ex.cancel(f.t) is not False and f.ex.state == oe.STATE_CANCELLED
    f = flying("mission")
    f.obs_on = False
    f.run(3.0)
    f.sc = 1.0
    f.run(1.0)
    assert f.ex.state == oe.STATE_ACTIVE_RTH
    f.obs_on = True
    assert lands_at_home(f)


@TASKS
def test_an_invalid_position_still_ends_the_task_at_once(task):
    f = flying(task)
    f.valid = False
    f.run(0.1)
    assert f.ex.state == oe.STATE_FAULT
    f = flying(task)
    f.lpos_on = False
    f.run(1.15)
    assert f.ex.state == oe.STATE_FAULT


@TASKS
def test_a_heading_reset_of_nothing_is_no_reset(task):
    f = flying(task)
    f.rst["hdg"] += 1
    f.rst["xy"] += 1                # both counters tick at the first heading fusion after lift-off
    f.run(0.5)
    assert f.ex.state == "ACTIVE_" + task.upper()
    f.rst["hdg"] += 1
    f.turned = math.radians(8.0)
    f.run(0.5)
    assert f.ex.state == oe.STATE_HOLDING
    assert "EKF heading reset 8" in f.ex.last_reason and "step" not in f.ex.last_reason


def test_a_message_gap_at_speed_is_no_position_step():
    f = flying("mission")
    assert math.hypot(*f.v) > 0.5
    f.lpos_on = False
    f.run(0.45)
    f.lpos_on = True
    f.rst["xy"] += 1                # a reset of 0.00 m in the gap
    f.run(0.5)
    assert not f.said("EKF reset")


@TASKS
def test_goes_on_when_the_reset_put_the_ekf_back_on_its_source(task):
    f = flying(task, creep=0.6)
    home = dict(f.ex.home)
    f.back_onto_source()
    f.run(1.0)
    assert f.ex.state == oe.STATE_HOLDING and "0.60 m" in f.ex.last_reason
    f.run(1.0)
    assert f.ex.state == oe.STATE_HOLDING               # healthy for 3 s first
    assert f.run(4.0, lambda: f.ex.state == "ACTIVE_" + task.upper())
    assert dict(f.ex.home) == home
    assert lands_at_home(f)


def test_the_possible_error_of_the_position_grows_by_the_step():
    f = flying("mission", creep=0.6)
    f.src = "vio"
    f.run(0.5)
    was = f.ex._pos_err.m()
    f.back_onto_source()
    f.run(0.3)
    assert f.ex._pos_err.m() - was > 0.5
    f.ex._pos_err.update(*f.p, map_fix=True, owed=0.0)
    assert f.ex._pos_err.steps == 0.0


def step_of_the_source(f):
    f.src_off = f.ekf_off = np.array([0.6, 0.0])
    f.rst["xy"] += 1


def source_lost(f):
    f.src = "none"
    f.run(1.0)
    f.src = "lidar"
    f.back_onto_source()


def lost_while_waiting(f):
    f.back_onto_source()
    f.run(2.0)
    f.src = "none"
    f.run(0.5)
    f.src = "lidar"


def also_a_velocity_step(f):
    f.back_onto_source()
    f.v = f.v + np.array([0.0, 0.9])
    f.rst["vxy"] += 1


def two_steps(f):
    f.back_onto_source()
    f.run(0.5)
    f.ekf_off = np.array([0.0, 0.5])
    f.rst["xy"] += 1


def not_back(f):
    f.ekf_off = np.array([0.5, 0.6])
    f.rst["xy"] += 1


@TASKS
@pytest.mark.parametrize("creep,reset", [(1.2, Flight.back_onto_source), (0.6, step_of_the_source), (0.6, source_lost),
                                         (0.6, lost_while_waiting), (0.6, also_a_velocity_step), (0.6, two_steps), (0.6, not_back)])
def test_every_other_reset_still_holds(task, creep, reset):
    f = flying(task, creep=creep)
    reset(f)
    f.run(25.0)
    assert f.ex.state == oe.STATE_HOLDING and f.said("EKF reset")


def test_a_pause_during_the_wait_stays_a_pause():
    f = flying("mission", creep=0.6)
    f.back_onto_source()
    f.run(1.0)
    assert not f.ex.resume_mission(f.t)[0]
    assert f.ex.pause_mission(f.t)[0]
    f.run(10.0)
    assert f.ex.state == oe.STATE_HOLDING
    assert f.ex.resume_mission(f.t)[0]
    f.run(1.0)
    assert f.ex.state == oe.STATE_ACTIVE_MISSION


def test_low_battery_flies_home_from_a_held_rth():
    f = flying("rth", creep=1.2)
    f.back_onto_source()
    f.run(8.0)
    assert f.ex.state == oe.STATE_HOLDING
    f.volts, f.left = 14.2, 0.10
    assert f.run(15.0, lambda: f.ex.state == oe.STATE_ACTIVE_RTH)
    assert lands_at_home(f)


def test_low_battery_stays_put_without_a_position():
    f = flying("rth", creep=1.2)
    f.back_onto_source()
    f.run(2.0)
    f.src, f.volts, f.left = "none", 14.2, 0.10
    f.run(8.0)
    assert f.ex.state == oe.STATE_HOLDING


@TASKS
def test_home_cannot_be_moved_while_a_task_runs(task):
    f = flying(task)
    home = dict(f.ex.home)
    ok, why = f.ex.set_home(f.t)
    assert not ok and "cancel it first" in why and dict(f.ex.home) == home
    f.ex._enter_hold(f.t, "test")
    assert not f.ex.set_home(f.t)[0]
    f.ex.cancel(f.t)
    assert f.ex.set_home(f.t)[0]


def test_the_console_shows_the_refusal_and_keeps_its_home(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    fc = pytest.importorskip("flight_console")
    moved, said, sent = [], [], []
    win = types.SimpleNamespace(
        fl={"vio_px4": {"age": 0.1, "ekf_pos": [3.4, 0.0, -1.2], "att_deg": [0, 0, 0]}, "offboard": {"age": 0.1, "state": "ACTIVE_MISSION"}},
        msg=said.append, _set_home=lambda p, why: moved.append(p))
    win.done_sig = types.SimpleNamespace(emit=lambda a: a[3](a[1], a[2]))
    monkeypatch.setattr(fc.threading, "Thread", lambda target, daemon=None: types.SimpleNamespace(start=target))

    def reply(r):
        win._post_jetson = lambda path, payload, timeout=0: sent.append(path) or r
        fc.Main.do_set_home(win)
    reply({"ok": False, "msg": "cancel it first"})
    assert sent == ["/home/set"] and not moved and "cancel it first" in said[-1]
    reply({"ok": True, "msg": "home set"})
    assert len(moved) == 1


# --- 7: RTH round a wide wall -----------------------------------------------------------------------------------------------------

def fly_home(half_wall):
    """RTH from 9 m in a 16 m wide hall, a wall of 2 x half_wall in the way."""
    obs = np.array(room(-4, 20, 8) + [box(5, -half_wall, 5.3, half_wall)])
    c = rth.Return(0.0, height=1.05)
    p, yaw, h, clear = np.array([9.0, 0.0]), math.pi, 1.05, 9.0
    for k in range(2400):
        r = mt.ray_scan(p, yaw, obs, np.radians(np.arange(72) * 5.0))
        v = c.step(.05 * k, -p, yaw, h, (r * 100).astype(np.int64), fresh=True)
        clear = min(clear, mt.clearance_m(p, obs))
        if c.phase in ("land", "hold", "cancel"):
            break
        p, h, yaw = p + v[:2] * .05, max(.15, h - v[2] * .05), rth.wrap(yaw + v[3] * .05)
    return types.SimpleNamespace(phase=c.phase, why=c.reason, off=math.hypot(*p), clear=clear, t=.05 * k)


def test_rth_goes_round_an_8_m_wall():
    r = fly_home(4)
    assert r.phase == "land" and r.off < 0.3 and r.clear > 0.45, r


def test_rth_still_gives_up_when_the_hall_is_shut():
    r = fly_home(8)
    assert r.phase == "hold" and "route blocked" in r.why and r.t < 110.0, r


def test_the_wide_look_is_only_taken_when_the_normal_one_finds_nothing(monkeypatch):
    pads = []
    field = rth._ObstacleMap._build_field
    monkeypatch.setattr(rth._ObstacleMap, "_build_field", lambda self, s, g, r, pad=4.0, max_cells=76: pads.append(pad) or field(
        self, s, g, r, pad, max_cells))
    m = rth.Return(0.0, height=1.05)._map
    cfg = dict(rth.RTH_DEFAULTS)
    cur, goal = np.array([9.0, 0.0]), np.zeros(2)
    assert rth.plan_with_fallbacks(m, cur, goal, goal, False, cfg)[1] == "ok" and set(pads) == {4.0}
    for e in np.arange(-4.0, 4.01, 0.2):
        m.cells[(int(round(5.0 / m.res)), int(round(e / m.res)))] = [0.0, 0.0, 0, 5, 5.0, float(e)]
    assert rth.plan_with_fallbacks(m, cur, goal, goal, False, cfg)[1] == "ok" and pads[-1] == 9.0


# --- 8: the way home for the battery ----------------------------------------------------------------------------------------------

def test_a_return_beside_the_way_out_does_not_double_the_way_home():
    f = Flight(0.0, yaw=0.0)
    tr = f.ex.breadcrumbs
    tr.reset(f.ex.home)
    open_bins = np.full(72, 300)
    for n in np.arange(0.0, 40.0, 0.1):
        tr.maybe_record(n, 0.0, open_bins)
    for n in np.arange(40.0, 10.0, -0.1):
        tr.maybe_record(n, 0.6, open_bins)
    f.p = np.array([10.0, 0.6])
    f.feed()
    assert 10.0 < f.ex.way_home_m() < 11.5              # was 70 m
    f.bins = lambda: np.full(72, 60, np.uint16)         # walls 0.6 m away all round: no shortcut in sight
    f.feed()
    assert f.ex.way_home_m() > 60.0


def test_a_long_trail_keeps_its_points_near_home():
    tr = oe.BreadcrumbTrail()
    tr.reset({"n": 0.0, "e": 0.0, "valid": True})
    for n in np.arange(0.0, 400.0, 0.1):
        tr.maybe_record(n, 0.0, np.full(72, 300))
    p = np.array(tr.points)
    assert len(p) <= 500 and tuple(p[0]) == (0.0, 0.0)
    assert np.diff(p[:, 0]).max() < 1.1                 # was 175 m from home to the next one
    assert p[-1, 0] > 398.0
    tr.reset({"n": 0.0, "e": 0.0, "valid": True})
    tr.maybe_record(0.5, 0.0, np.full(72, 300))
    assert len(tr.points) == 2                          # 0.45 m apart again



def test_the_way_home_is_not_worked_out_every_tick(monkeypatch):
    f = flying("mission")
    n, way = [0], f.ex.way_home_m
    monkeypatch.setattr(f.ex, "way_home_m", lambda: n.__setitem__(0, n[0] + 1) or way())
    f.run(4.0)
    assert 6 <= n[0] <= 10                              # was 80 to 160


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
