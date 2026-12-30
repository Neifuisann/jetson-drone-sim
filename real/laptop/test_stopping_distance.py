"""Does the drone stop in time? offboard_exec._obstacle_limit against the measured response of the real drone and the real age of the scans.

    scripts/ros.sh python3 -m pytest real/laptop/test_stopping_distance.py
    python3 real/laptop/test_stopping_distance.py        # table

Drone: speed response fitted on 973 s of 24 automatic flights (0.10 s delay, gain 1.67 1/s, tilt bandwidth 6.3 rad/s, 2.44 m/s2 at most).
Lidar: 6.06 turns/s, handed on at the end of the turn; obstacle_px4.py passes it on up to 0.1 s later; the node reads it at 20 Hz.
Numbers: docs/journal/2026-12-22_map-lock-and-vio.md section 27.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "real/jetson"))
import offboard_exec as oe  # noqa: E402
import obstacle_px4 as ob  # noqa: E402

DELAY, GAIN, BW, AMAX = 0.10, 1.67, 6.3, 2.44


def approach(v0, seen_at, seed=0, limit=None, walk=0.0):
    """Flying at v0 m/s; an obstacle is there from the moment it is seen_at m away. walk: it comes on at this speed for 1 s.
    Returns the closest distance between the drone's centre and it."""
    rng = np.random.RandomState(seed)
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())
    ex._lpos["heading"] = 0.0
    x, v, a, wall, near = 0.0, v0, 0.0, None, 1e9
    turn, sweep, lag = 1 / 6.06, rng.uniform(0, 1 / 6.06), rng.uniform(0.0, 0.10)
    queue, bins, bins_t, cmds = [], np.full(72, 800, np.uint16), 0.0, [v0] * 5
    ex.update_obstacles(0.0, bins)
    for k in range(500):
        t = .02 * k
        if t >= 1.0:
            wall = x + seen_at if wall is None else wall - (walk * .02 if t < 2.0 else 0.0)
            near = min(near, wall - x)
        if t >= sweep:              # one turn done: the ray ahead was taken somewhere during it
            queue.append((t + rng.uniform(0, turn) + lag, 8.0 if wall is None else wall - x))
            sweep += turn
        while queue and queue[0][0] <= t:
            d = queue.pop(0)[1]
            bins = np.full(72, 800, np.uint16)
            bins[[71, 0, 1]] = int(min(8.0, max(0.0, d)) * 100)
            ex.update_obstacles(t, bins)
        ex._lpos["vx"], ex._lpos["vy"] = v + rng.normal(0, .03), 0.0
        if k % 3 == 0:              # 17 Hz here, 20 Hz on the drone
            u = np.array([v0, 0.0])
            cmds.append(float((limit(ex, t, u) if limit else ex._obstacle_limit(t, u, []))[0]))
        want = max(-AMAX, min(AMAX, GAIN * (cmds[-3] - v)))         # -3: about 0.10 s ago
        a += .02 * BW * (want - a)
        v += .02 * a
        x += .02 * v
    return near


def old_limit(ex, t, u):
    """The rule until 2026-12-24."""
    room = float(ex._obs["bins"][0]) * .01 - .85
    if room > .75:
        return u
    return np.array([min(u[0], max(0.0, np.sqrt(.09 + 2.4 * max(0.0, room)) - .3)), 0.0])


def test_wall_and_sudden_obstacle_stay_out_of_the_propellers():
    for v0 in (0.3, 0.5, 0.85):
        for seen_at in (4.0, 1.8):
            assert min(approach(v0, seen_at, s) for s in range(12)) > 0.70      # 0.30 m of air to the propellers


def test_the_old_rule_was_too_short():
    new, old = [min(approach(0.85, 1.8, s, f) for s in range(12)) for f in (None, old_limit)]
    assert old < 0.40 and new > 0.70, (old, new)


def test_an_older_picture_makes_it_slower():
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())
    ex._lpos["heading"] = 0.0
    ex.update_obstacles(10.0, np.full(72, 140, np.uint16))
    v = [float(ex._obstacle_limit(t, np.array([.85, 0.0]), [])[0]) for t in (10.0, 10.3, 10.8)]
    assert v[0] > v[1] > v[2] > 0 and abs(v[0] - .55 / (.68 + .35)) < 1e-6
    assert float(ex._obstacle_limit(11.5, np.array([.85, 0.0]), [])[0]) == 0.0


def test_a_gap_of_two_metres_is_still_passable():
    """Walls 1.05 m on both sides (narrowest gap flown: 2.1 m)."""
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())
    ex._lpos["heading"] = 0.0
    s = np.abs(np.sin(np.radians(np.arange(72) * 5.0)))
    ex.update_obstacles(10.0, np.minimum(800, 105.0 / np.maximum(s, .01)))
    assert 0.60 < float(ex._obstacle_limit(10.05, np.array([.85, 0.0]), [])[0]) <= .85


def test_repeated_bins_keep_their_age(tmp_path):
    import collections
    import json
    import time
    st = {k: collections.deque() for k in ("h_state", "h_lidar", "h_depth_in", "h_depth")}
    st.update(t0=0.0, prev_b64=None)
    f = str(tmp_path / "o.json")
    ob.write_state(f, st, [800] * 72, True, True, age_s=0.7)
    assert 0.6 < time.time() - json.load(open(f))["t"] < 1.0
    ob.write_state(f, st, [800] * 72, True, True)
    assert time.time() - json.load(open(f))["t"] < 0.3


if __name__ == "__main__":
    print("closest distance of the drone's centre in m (propellers reach 0.40 m), worst of 30: rule now / rule before")
    for walk in (0.0, 1.0):
        for seen in (4.0, 1.8, 1.4):
            print("%s, first seen %.1f m away:" % ("somebody walks on at 1 m/s for 1 s" if walk else "stands still", seen), "  ".join(
                "%.2f m/s %.2f / %.2f" % (v, min(approach(v, seen, s, None, walk) for s in range(30)),
                                          min(approach(v, seen, s, old_limit, walk) for s in range(30))) for v in (.3, .5, .85)))
