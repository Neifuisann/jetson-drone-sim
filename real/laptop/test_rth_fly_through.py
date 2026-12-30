"""RTH flies while it turns (2026-12-23): closed loop, drone with 0.35 s speed lag, 14 deg/s yaw, lidar all round, low things only
in the forward depth camera and only beyond 1.35 m.

Before: in the 4 RTHs of 2026-12-23 18:49-18:55 it stood still for 52 s until the nose pointed along the way, 49 s of it with
ground ahead that the camera had already seen. docs/rth-precision-land.md "Flying while turning".
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "scripts", "sim/tools")]
import mission_test as mt  # noqa: E402
import rth  # noqa: E402

DT = 0.05
ANG = np.radians(np.arange(72) * 5.0)
CONE = (ANG <= math.radians(41)) | (ANG >= math.radians(319))
ROOM = [[3.0, 6.0, 9.0, 0.2, 3.0], [3.0, -6.0, 9.0, 0.2, 3.0], [12.0, 0.0, 0.2, 6.0, 3.0], [-6.0, 0.0, 0.2, 6.0, 3.0]]
# name: way out, turn of the nose before RTH (deg), tall obstacles, low table (only the depth camera sees it)
SCENES = {
    "straight": ([(0, 0), (5, 0)], 0, [], None),
    "long": ([(0, 0), (7.5, 0)], 180, [], None),
    "corner": ([(0, 0), (4, 0), (4, 4)], 0, [], None),
    "looks_away": ([(0, 0), (4.0, 2.4)], -110, [], None),
    "pillar": ([(0, 0), (0, 3.4), (6.0, 3.4), (6.0, 0.0)], 0, [[3.0, 0.0, 0.25, 0.25, 3.0]], None),
    "table": ([(0, 0), (5, 0), (5, 4.2)], 90, [], [2.6, 2.1, 0.35, 0.35, 0.8]),
}


def bins(pos, yaw, tall, table, noise, rng):
    r = mt.ray_scan(pos, yaw, np.array(tall), ANG)
    if table is not None:
        q = mt.ray_scan(pos, yaw, np.array(tall + [table[:4] + [3.0]]), ANG)
        r = np.where(CONE & (q > 1.35), q, r)
    r = r + rng.normal(0, noise, 72)
    return np.where(r > 7.9, 801, np.clip(r, 0.1, 8.0) * 100).astype(np.int64)


def fly(name, module=rth, seed=0, params=None, seconds=100, far_echo=False):
    """-> dict: phase, end distance (m), time (s), stopped (s below 0.10 m/s more than 0.5 m from home), way (m), turn (deg), wall (m)."""
    route, away, tall, table = SCENES[name]
    tall = ROOM + [list(x) for x in tall]
    solid = np.array(tall + ([table] if table else []))
    rng = np.random.RandomState(seed)
    seen = module.SeenGround() if hasattr(module, "SeenGround") else None
    t, h, crumbs, pos, yaw = 0.0, 1.2, [(0.0, 0.0)], np.zeros(2), 0.0
    for a, b in zip(route, route[1:]):              # the way out, nose first, as the pilot flies
        d = np.subtract(b, a)
        L, want = float(np.linalg.norm(d)), math.atan2(d[1], d[0])
        while abs(rth.wrap(want - yaw)) > 0.01:
            yaw = rth.wrap(yaw + max(-0.035, min(0.035, rth.wrap(want - yaw))))
            t += DT
            if seen is not None:
                seen.update(t, pos, yaw, h, bins(pos, yaw, tall, table, 0.02, rng))
        for s in np.arange(0.0, L, 0.03):
            pos, t = np.asarray(a) + d * s / L, t + DT
            if seen is not None:
                seen.update(t, pos, yaw, h, bins(pos, yaw, tall, table, 0.02, rng))
            if np.linalg.norm(pos - crumbs[-1]) >= 0.45:
                crumbs.append((float(pos[0]), float(pos[1])))
    yaw = rth.wrap(yaw + math.radians(away))
    c = module.Return(0.0, height=h, breadcrumbs=crumbs, params=dict({"pad_available": False}, **(params or {})))
    vel, t0 = np.zeros(2), t
    out = dict(stopped=0.0, way=0.0, turn=0.0, wall=9.0)
    if table:
        out["table"] = 9.0
    home = {"valid": True, "n": 0.0, "e": 0.0, "yaw": 0.0}
    while t < t0 + seconds:
        t += DT
        b = bins(pos, yaw, tall, table, 0.02, rng)
        d = np.array([0.5, 0.5]) - pos          # a tilted lidar sees the floor beside home, from far away only
        if far_echo and np.linalg.norm(d) > 5.0:
            b[int(round(math.degrees(rth.wrap(math.atan2(d[1], d[0]) - yaw)) / 5.0)) % 72] = int(100 * np.linalg.norm(d))
        if seen is not None:
            seen.update(t, pos, yaw, h, b)
        o = c.step_exec({"t": t, "pos_ned": (pos[0], pos[1], -h), "yaw": yaw, "h": h, "bins": b, "home": home, "vio_source": "lidar",
                         "vio_q": 100, "vio_n_feat": 18, "perception_fed": False, "seen_ground": seen})
        if c.phase in ("land", "hold", "cancel"):
            break
        vel = vel + (np.array([o["vn"], o["ve"]]) - vel) * DT / 0.35
        pos, h = pos + vel * DT, max(0.15, h - o["vd"] * DT)
        yaw = rth.wrap(yaw + o["yaw_rate"] * DT)
        sp = float(np.linalg.norm(vel))
        out["way"] += sp * DT
        out["turn"] += abs(math.degrees(o["yaw_rate"])) * DT
        if sp < 0.10 and np.linalg.norm(pos) > 0.5:
            out["stopped"] += DT
        out["wall"] = min(out["wall"], mt.clearance_m(pos, solid) + mt.RADIUS)
        if table:
            out["table"] = min(out["table"], mt.clearance_m(pos, np.array([table])) + mt.RADIUS)
    return dict(out, phase=c.phase, reason=c.reason, blocked=sum("home blocked" in str(e) for e in c.events), end=float(np.linalg.norm(pos)), time=t - t0)


@pytest.mark.parametrize("name", ["straight", "corner", "looks_away", "pillar"])
def test_flies_home_without_standing_still_to_turn(name):
    r = fly(name)
    assert r["phase"] == "land" and r["end"] < 0.35 and r["wall"] > 0.90, r
    # pillar: 3.1 s of waiting in front of ground that nobody has looked at yet; that stop is wanted (12-17 s before)
    assert r["stopped"] < (4.0 if name == "pillar" else 1.0), r


def test_unseen_low_table_is_not_hit():
    for seed in range(3):
        r = fly("table", seed=seed)
        assert r["phase"] in ("land", "hold") and r["table"] > 0.60, r


def test_floor_echo_beside_home_seen_from_far_does_not_block_home():
    r = fly("long", far_echo=True)
    assert r["phase"] == "land" and r["end"] < 0.35 and r["blocked"] == 0, r


def test_long_way_back_waits_until_it_stays_the_only_way():
    """SITL 2026-12-23: noise closed a 2.24 m gap for single scans, and RTH went back and forth in front of it for 60 s."""
    c, cur, tgt = rth.Return(0.0), np.zeros(2), np.array([3.0, 0.0])
    ahead, back = [np.array([1.0, 0.0])], [np.array([-0.2, 0.0]), np.array([-4.0, 4.0]), np.array([3.0, 4.0])]
    c._note_plan(cur, ahead, tgt)
    assert c._turns_back(10.0, cur, back, tgt) and c._turns_back(11.4, cur, back, tgt)
    assert not c._turns_back(11.6, cur, back, tgt)                          # nothing else for 1.5 s: go
    assert not c._turns_back(11.7, cur, [np.array([-0.5, 0.3])], tgt)       # a short step back is fine
    c._note_plan(cur, ahead, tgt)
    assert c._turns_back(12.0, cur, back, tgt)                              # the way ahead was open again: wait anew


def test_near_waypoint_a_little_beside_the_nose_does_not_freeze(monkeypatch):
    """2026-12-23, 4 of 200 simulated RTHs: waypoint 0.26 m away, nose 19.5 deg off it. It neither turned nor flew for 36 s, then held."""
    wp = np.array([5.73, 0.0])
    monkeypatch.setattr(rth, "plan_with_fallbacks", lambda *a, **k: ([wp.copy()], "ok"))
    for off in (10.0, 15.0, 19.5, 19.9):
        yaw = math.radians(180.0 - off)
        c = rth.Return(0.0, height=1.2, params={"pad_available": False, "async_plan": False})
        c.phase = "detour"
        pos, moved, turned = np.array([6.0, 0.0]), 0.0, 0.0
        tall = [[3.7, 0.0, 0.2, 0.2, 3.0]]         # blocks the straight way, so the plan above is flown
        for i in range(40):
            b = bins(pos, yaw, tall, None, 0.0, np.random.RandomState(0))
            o = c.step_exec({"t": i * DT, "pos_ned": (pos[0], pos[1], -1.2), "yaw": yaw, "h": 1.2, "bins": b, "vio_source": "lidar",
                             "home": {"valid": True, "n": 0.0, "e": 0.0, "yaw": 0.0}, "vio_q": 100, "vio_n_feat": 18,
                             "perception_fed": False, "seen_ground": rth.SeenGround()})
            pos, yaw = pos + np.array([o["vn"], o["ve"]]) * DT, rth.wrap(yaw + o["yaw_rate"] * DT)
            moved, turned = 6.0 - float(pos[0]), turned + abs(o["yaw_rate"]) * DT
        assert moved > 0.05, (off, moved, math.degrees(turned), c.phase)


HALL = [[7.0, 0.0, 0.1, 10.1, 3.0], [-7.0, 0.0, 0.1, 10.1, 3.0], [0.0, 10.0, 7.0, 0.1, 3.0], [0.0, -10.0, 7.0, 0.1, 3.0],
        [0.0, 7.0, 0.66, 0.66, 3.0]]     # a 1.32 m block 2.24 m from the far wall


def test_gap_of_2_24_m_is_flown_through_not_crept_through(monkeypatch):
    """PX4 SITL 2026-12-23: 13 s at 0-0.17 m/s while leaving the gap. Way out 0.95 m from the wall: RTH gave up, 8 of 8."""
    monkeypatch.setattr(sys.modules[__name__], "ROOM", HALL)
    for y in (8.60, 8.88, 8.95):
        monkeypatch.setitem(SCENES, "gap", ([(0, 0), (-5.3, 2.5), (-5.3, y), (4.9, y)], 0, [], None))
        r = fly("gap", params={"async_plan": False})
        assert r["phase"] == "land" and r["end"] < 0.35 and r["stopped"] < 1.5 and r["time"] < 37.0, (y, r)
        assert r["wall"] > min(9.9 - y, 1.04) - 0.06, (y, r)


def test_person_standing_in_the_gap_is_flown_round(monkeypatch):
    """The nearest breadcrumb is blocked for good: aim further along it, so the planner looks for the way round. 0 of 20 before."""
    person = [0.0, 8.40, 0.2, 0.2, 3.0]
    monkeypatch.setattr(sys.modules[__name__], "ROOM", HALL + [person])
    monkeypatch.setitem(SCENES, "blocked", ([(0, 0), (-5.3, 2.5), (-5.3, 8.6), (4.9, 8.6)], 0, [], None))
    r = fly("blocked", params={"async_plan": False})
    assert r["phase"] == "land" and r["end"] < 0.35 and r["wall"] > 0.90, r


def test_switch_gives_the_old_behaviour_back():
    r = fly("straight", params={"fly_while_turning": False})
    assert r["phase"] == "land" and r["stopped"] > 8.0, r


def test_ground_counts_only_if_seen_clear_from_this_height_and_not_long_ago():
    s, b = rth.SeenGround(), np.full(72, 800)
    b[0] = 250
    s.update(10.0, (0.0, 0.0), 0.0, 1.2, b)
    ahead, back, side = (math.cos(0.4), math.sin(0.4)), (-1.0, 0.0), (0.0, 1.0)
    from_there = (1.3 * ahead[0], 1.3 * ahead[1])
    assert s.clear_ahead(11.0, from_there, ahead, 1.2, 1.2)
    assert not s.clear_ahead(11.0, (1.3, 0.0), (1.0, 0.0), 1.2, 1.2)        # something at 2.5 m
    assert not s.clear_ahead(11.0, (0.0, 0.0), ahead, 1.2, 1.2)            # under the nose: the camera looks over it
    assert not s.clear_ahead(11.0, (0.0, 0.0), back, 1.2, 1.2) and not s.clear_ahead(11.0, (0.0, 0.0), side, 1.2, 1.2)
    assert not s.clear_ahead(11.0, from_there, ahead, 1.2, 0.8)             # lower than it was seen from
    assert not s.clear_ahead(400.0, from_there, ahead, 1.2, 1.2)            # long ago
    s.update(5.0, (9.0, 9.0), 0.0, 1.2, np.full(72, 65535))                 # clock went back: forget
    assert not s.clear_ahead(11.0, from_there, ahead, 1.2, 1.2)


if __name__ == "__main__":      # python3 real/laptop/test_rth_fly_through.py [old_rth.py]: table of old and new
    import importlib.util
    from multiprocessing import Pool
    mods = [("new", None)] + [("old", p) for p in sys.argv[1:2]]

    def one(j):
        n, (tag, p), seed = j
        m = rth
        if p:
            sp = importlib.util.spec_from_file_location("rth_old", p)
            m = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(m)
        return n, tag, seed, fly(n, m, seed)
    with Pool(6) as pool:
        for n, tag, seed, r in pool.imap(one, [(n, m, s) for n in SCENES for m in mods for s in range(3)]):
            print("%-11s %s %d " % (n, tag, seed) + " ".join("%s %s" % (k, "%.2f" % v if isinstance(v, float) else v) for k, v in r.items()))
