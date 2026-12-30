#!/usr/bin/env python3
"""A map fix found after a long gap must be kept, and RTH must not land before the EKF has taken it.

Flight #17 run 2 (2026-12-23, bag rec_20261223_133433): 95 s without a map fix, then 3 relocks over home (78-82 % inliers), each 1.7 m
from the EKF and each lost on the next scan. RTH waited 3 s, landed, and the pilot saw it 1.2-1.5 m beside the take-off spot.
On the 40 scans after the first relock, ICP from the shortened start found the place 0 times, from the full correction 40 times.

Run: scripts/test.sh real/laptop/test_relock_follow.py
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/loopclose")]
import offboard_exec as oe  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import rth  # noqa: E402


def relocked(err, inl=0.80):
    """Supervisor right after a relock that put the drone `err` metres north of the EKF."""
    s = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
    s.map_to_ekf, s.lidar_lost = (0.0, 0.0, 0.0), True
    for i in range(3):
        t = 50.0 + 0.15 * i
        s.on_ekf_att(t, ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0))
        s.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
        st = s.on_lidar_fix(t, np.array([err, 0.0, 0.0]), 3, inl, 44, now=t, lxy=(60.0, 60.0), thr=5.0)
        if st == "relock":
            return s, t
    raise AssertionError(st)


def test_weak_relock_offers_the_full_correction_as_a_second_start():
    s, t = relocked(1.7)
    assert s.map_prior_from_ekf(t)[0][0] == pytest.approx(0.45, abs=0.01)      # shortened: 1.25 m from the walls it just matched
    assert s.map_prior_full(t)[0] == pytest.approx(1.7, abs=0.01)
    assert s.map_prior_full(t + 3.0) is None                                   # an old fix is no start any more


def test_no_second_start_when_nothing_was_shortened():
    s, t = relocked(0.40)
    assert s.map_prior_full(t) is None


def land(owed_until):
    """RTH over home (EKF says 0 m) with a 1.7 m map correction owed until that time -> time the descent began."""
    c = rth.Return(0.0, height=1.2, params={"pad_available": False})
    pos, h = np.array([0.6, 0.0]), 1.2
    for i in range(1200):
        t = i * 0.05
        o = c.step_exec({"t": t, "pos_ned": (pos[0], pos[1], -h), "yaw": 0.0, "h": h, "bins": np.full(72, 400), "vio_source": "lidar",
                         "home": {"valid": True, "n": 0.0, "e": 0.0, "yaw": 0.0}, "vio_q": 100, "vio_n_feat": 18, "perception_fed": False,
                         "map_owed_m": 1.7 if t < owed_until else 0.05})
        pos, h = pos + np.array([o["vn"], o["ve"]]) * 0.05, h - o["vd"] * 0.05
        if h < 1.1 or c.phase in ("land", "hold", "cancel"):
            return t, c.phase
    return None, c.phase


def test_rth_does_not_descend_while_a_map_correction_is_owed():
    free, _ = land(0.0)
    t, phase = land(free + 8.0)
    assert t is not None and phase != "hold" and free + 8.0 <= t < free + 11.0
    t, phase = land(1e9)                                                       # never paid: land anyway, it must not hover for ever
    assert t is not None and phase != "hold" and t < free + rth.RTH_DEFAULTS["map_owed_wait_s"] + 3.0


def test_owed_correction_counts_only_while_fresh_and_finite():
    e = oe.OffboardExecutive()
    e.update_map_owed(10.0, 1.7)
    assert e._map_owed_m(10.5) == pytest.approx(1.7) and e._map_owed_m(13.0) == 0.0
    for bad in (None, float("nan"), "x"):
        e.update_map_owed(11.0, bad)
        assert e._map_owed_m(11.0) == 0.0
