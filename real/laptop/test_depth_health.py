"""A silent D430 must not look like free space, a fence must not steer into a wall, our own tag beats a wrong position (2026-12-24).

Before: obstacle_px4.py merged lidar and depth, lidar infinity = clear, so in every recorded flight 0 % of the sectors ahead were
ever unknown and nothing on the drone could tell a dead depth camera. docs/ideas.md 1, 2 and 6.
"""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop")]
import offboard_exec as oe  # noqa: E402
import offboard_node as on  # noqa: E402
from test_rth_hardening import _enter_active_rth, _seed_flying_exec  # noqa: E402

CLEAR = np.full(oe.OBS_NB, 801, dtype=np.uint16)


def flying(pos=(4.0, 0.0, -1.2), yaw=0.0):
    ex, tr = _seed_flying_exec(pos_ned=pos, yaw=yaw)
    ex.seen_ground.reset()
    return ex, tr


def shield(ex, t, vn, ve):
    out = ex._apply_safety_shield(t, vn, ve, 0.0, 0.0)
    return np.array(out[:2]), out[4]


def lose_depth(ex, t0, seconds):
    for t in np.arange(t0, t0 + seconds, 0.1):
        ex.update_obstacles(float(t), CLEAR, depth=False)
    return float(t)


def test_silent_depth_stops_over_ground_never_seen():
    ex, _ = flying()
    ex.update_obstacles(10.0, CLEAR, depth=True)
    assert np.allclose(shield(ex, 10.0, 0.6, 0.0)[0], (0.6, 0.0))
    t = lose_depth(ex, 10.1, 1.0)
    v, notes = shield(ex, t, 0.6, 0.0)
    assert np.allclose(v, 0.0) and "depth_blind_stop" in notes


def test_silent_depth_goes_back_slowly_over_seen_ground():
    ex, _ = flying()
    for x in np.arange(0.0, 4.01, 0.1):                 # the way out, flown
        ex.seen_ground.update(2.0 + x / 0.6, (x, 0.0), 0.0, 1.2, np.full(oe.OBS_NB, oe.OBS_UNKNOWN))
    t = lose_depth(ex, 10.1, 1.0)
    v, notes = shield(ex, t, -0.6, 0.0)
    assert np.allclose(v, (-ex.cfg.depth_blind_speed_ms, 0.0)) and "depth_blind_slow" in notes
    assert np.allclose(shield(ex, t, 0.0, 0.6)[0], 0.0)     # sideways nobody has looked
    ex.update_obstacles(t + 0.1, CLEAR, depth=True)
    assert np.allclose(shield(ex, t + 0.1, -0.6, 0.0)[0], (-0.6, 0.0))


def test_short_gap_and_unknown_state_change_nothing():
    ex, _ = flying()
    ex.update_obstacles(10.1, CLEAR, depth=False)
    assert np.allclose(shield(ex, 10.2, 0.6, 0.0)[0], (0.6, 0.0))
    ex.update_obstacles(10.3, CLEAR)                        # bins topic, old state file, started without depth
    assert np.allclose(shield(ex, 11.2, 0.6, 0.0)[0], (0.6, 0.0))


def test_lidar_alone_does_not_mark_ground_as_seen():
    for depth, far in ((True, True), (False, False)):
        ex, _ = flying(pos=(0.0, 0.0, -1.2))
        ex.seen_ground.reset()
        ex.update_obstacles(10.2, CLEAR, depth=depth)
        ex.update_local_position(10.25, x=0.0, y=0.0, z=-1.2, vx=0.0, vy=0.0, vz=0.0, heading=0.0,
                                 dist_bottom=1.2, dist_bottom_valid=True)
        assert ((10, 0) in ex.seen_ground.cells) is far     # 2 m ahead
        assert (0, 0) in ex.seen_ground.cells               # under the drone


def test_mission_refused_and_turned_home():
    ex, tr = flying()
    ex.update_obstacles(10.0, CLEAR, depth=False)
    ok, why = ex.start_mission(10.0, object())
    assert not ok and "depth camera" in why
    ex, tr = flying()
    t = _enter_active_rth(ex, tr)
    t = lose_depth(ex, t, 1.0)
    ex.state, ex.active_mode, ex._mission_start_t = oe.STATE_ACTIVE_MISSION, "mission", t
    ex._check_depth_health(t)
    assert ex.state == oe.STATE_ACTIVE_MISSION              # 1 s: slow or stopped, still the mission
    t = lose_depth(ex, t, 2.8)
    ex._check_depth_health(t)
    assert ex.state == oe.STATE_ACTIVE_RTH and ex.last_reason == "depth_camera_lost"


@pytest.mark.parametrize("state,want", [({"depth": False, "depth_on": True}, True), ({"depth": True, "depth_on": True}, False),
                                        ({"depth": False, "depth_on": False}, False), ({"depth": False}, False)])
def test_state_file_reaches_the_executive(tmp_path, state, want):
    ex, _ = flying()
    p = tmp_path / "obs.json"
    p.write_text(json.dumps(dict(state, t=1000.0, bins=[801] * oe.OBS_NB)))
    assert on.ingest_shm_files(ex, None, str(p), 10.1, {}, now_wall=1000.0)[1]
    assert (ex._depth_lost_t is not None) is want


def test_fence_does_not_steer_into_a_wall():
    ex, _ = flying(pos=(0.0, 0.0, -1.2))
    r = ex._fence_radius() - ex.cfg.geofence_soft_margin_m + 0.05
    ex._lpos["x"], ex._lpos["y"] = r, 0.0
    b = CLEAR.copy()
    b[16:21] = 95                                           # wall 0.95 m to the right (east)
    ex.update_obstacles(10.0, b, depth=True)
    v, notes = shield(ex, 10.0, 0.80, 0.25)                 # mostly outward: the fence leaves only "east"
    assert "geofence_xy_clamp" in notes and abs(v[0]) < 1e-6
    room = 0.95 - ex.cfg.hard_stop_obs_m
    lim = room / (ex.cfg.stop_time_s + ex.cfg.obs_lag_s)
    assert v[1] <= lim + 1e-6
    b[16:21] = oe.OBS_UNKNOWN
    ex.update_obstacles(10.1, b, depth=True)
    v, notes = shield(ex, 10.1, 0.80, 0.25)
    assert np.allclose(v, 0.0) and "obs_unknown_ahead_stop" in notes


def test_own_tag_is_believed_when_home_is_wrong():
    gate = oe.PadGuidanceGate(oe.ExecConfig(pad_guidance_enabled=True))

    def ask(off, **kw):
        f = dict({"locked": True, "n": 0.3, "e": 0.0, "frames": 10, "contrast": 60, "ids": [16, 45]}, **kw)
        return gate.evaluate(f, 10.0, 10.1, 0.0, 0.0, 1.0, (0.3 - off, 0.0))[1]
    assert ask(1.5) == "ok"                                 # flight #17 run 2
    assert ask(1.5, frames=5).startswith("home_disagreement")
    assert ask(1.5, ids=[7]).startswith("home_disagreement")   # somebody else's tag
    assert ask(1.5, ids=[]).startswith("home_disagreement")
    assert ask(2.6).startswith("home_disagreement")


def test_blind_return_gets_all_the_way_home():
    """SITL 2026-12-24: stopped 0.57 m short, because it looked 0.8 m ahead and past home nobody had seen the ground."""
    ex, _ = flying()
    for x in np.arange(0.0, 4.01, 0.1):
        ex.seen_ground.update(2.0 + x / 0.6, (x, 0.0), 0.0, 1.2, np.full(oe.OBS_NB, oe.OBS_UNKNOWN))
    t = lose_depth(ex, 10.1, 1.0)
    x = 4.0
    for _ in range(600):
        ex._lpos["x"] = x
        x += shield(ex, t, float(np.clip(-x, -0.6, 0.6)), 0.0)[0][0] * 0.05
    assert abs(x) < 0.05
    ex._lpos["x"] = 0.6                                     # but not on past home, or away from it
    assert np.allclose(shield(ex, t, 0.0, 0.6)[0], 0.0)
    ex._lpos["x"] = -0.6
    assert np.allclose(shield(ex, t, -0.6, 0.0)[0], 0.0)


@pytest.mark.parametrize("side,moves", [(0.0, True), (0.2, True), (-0.2, True), (0.6, False), (-0.6, False)])
def test_blind_return_beside_the_way_out(side, moves):
    """SITL 2026-12-24: 0.1-0.2 m beside the flown strip it hovered 36 s, 1.5 m from home. 0.6 m beside it nobody has looked."""
    ex, _ = flying()
    for x in np.arange(0.0, 4.01, 0.1):
        ex.seen_ground.update(2.0 + x / 0.6, (x, 0.0), 0.0, 1.2, np.full(oe.OBS_NB, oe.OBS_UNKNOWN))
    t = lose_depth(ex, 10.1, 1.0)
    for x in np.arange(1.2, 3.6, 0.07):
        ex._lpos["x"], ex._lpos["y"] = float(x), side
        assert bool(abs(shield(ex, t, -0.6, 0.0)[0][0]) > 0.25) == moves


def test_repeated_depth_picture_counts_as_none():
    """2026-12-24: a camera that hangs can send its last frame again and again, with a new time stamp each time."""
    import obstacle_px4 as ob
    rng, st = np.random.RandomState(0), {}
    base = rng.randint(300, 6000, (480, 640)).astype(np.uint16)
    live = [base + rng.randint(0, 3, base.shape).astype(np.uint16) for _ in range(5)]
    assert not any(ob.same_picture(st, d) for d in live)
    assert ob.same_picture(st, live[-1]) and ob.same_picture(st, live[-1].copy())
    assert not ob.same_picture(st, live[0])                             # alive again at once
    assert not ob.same_picture(st, live[0][:240, :320])                 # other size
    st, empty = {}, np.zeros((480, 640), np.uint16)
    assert not ob.same_picture(st, empty) and not ob.same_picture(st, empty)
    real = os.path.join(ROOT, "data_bench/depth_cap/depth_cap_desk.npz")
    if os.path.exists(real):                                            # still desk, real camera
        st = {}
        assert not any(ob.same_picture(st, d) for d in np.load(real)["depth"][:12])


def test_silent_depth_looks_as_far_as_the_corrected_home():
    """RTH flies to home + home_shift. Looking for the uncorrected home stopped it short of the real one."""
    class Rth(object):
        _home_shift = np.array([1.5, 0.0])
    ex, _ = flying(pos=(2.1, 0.0, -1.2))
    for x in np.arange(1.8, 2.11, 0.1):                  # only the strip up to the corrected home (1.5, 0) is known
        ex.seen_ground.update(2.0 + x, (x, 0.0), 0.0, 1.2, np.full(oe.OBS_NB, oe.OBS_UNKNOWN))
    west = np.array([-1.0, 0.0])
    assert not ex._seen_ahead(10.0, west)
    ex.rth_ctrl = Rth()
    assert ex._seen_ahead(10.0, west)
    ex._lpos["x"] = 0.1                                  # over the uncorrected home, 1.4 m from the real one
    assert not ex._seen_ahead(10.0, west)
