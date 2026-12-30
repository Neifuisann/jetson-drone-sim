#!/usr/bin/env python3
"""A map lock that jumps to the next bay must not take the drone with it.

Flight #19.2 (2026-12-24, bag rec_20261224_124140): 0.5 s after a good fix the lock went 1.0 m east, and the position followed. Belly camera and
lidar odometry both say the drone had been right until then. It came home 1.6 m beside the take-off spot.

Run: scripts/test.sh real/laptop/test_relock_other_bay.py
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/loopclose")]
import pos_supervisor as ps  # noqa: E402


def flown(keep_m, jump, gap_s=0.5, speed=0.5, dragged=0.0, belly=True):
    """20 s with good fixes, then the lock is lost for gap_s and found again `jump` m further north. `dragged`: m the EKF was pulled north
    of what the belly camera measured in the last 10 s before that."""
    s = ps.PositionSupervisor(allow_lidar=True, allow_vio=False, lidar_relock_keep_m=keep_m)
    s.map_to_ekf = (0.0, 0.0, 0.0)
    n, t = 0.0, 50.0

    def tick(dt, v, off=None):
        nonlocal n, t
        t, n = t + dt, n + dt * v
        s.on_ekf_att(t, ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0))
        s.on_ekf_lpos(t, n, 0.0, -1.0, v, 0.0, 0.0, 1.0, True, True)
        if belly:
            s.filter_belly_vel(t, ([speed, 0.0, 0.0], [0.01, 0.01, 100.0]))
        if off is not None:
            return s.on_lidar_fix(t, np.array([n + off, 0.0, 0.0]), 3, 0.80, 60, now=t, lxy=(60.0, 60.0), thr=5.0)
    tick(0.1, speed)
    s.lidar_last_good_err, s.lidar_lost = (t, 0.0, 0.0, 0.0), False
    for i in range(200):
        st = tick(0.1, speed + (dragged / 10.0 if i >= 100 else 0.0), 0.0)
        assert st == "ok"
    for _ in range(int(gap_s / 0.1)):
        tick(0.1, speed)
    s.lidar_lost = True
    for _ in range(3):
        st = tick(0.1, speed, jump)
        if st == "relock":
            return s, n
    raise AssertionError(st)


def off(s, n):
    return s.lidar_fix["x"] - n


def test_a_jump_the_drone_cannot_have_made_moves_the_map():
    s, n = flown(0.5, 1.0)
    assert off(s, n) == pytest.approx(0.0, abs=0.01) and s.map_moves == 1
    assert s.map_to_ekf[0] == pytest.approx(-1.0, abs=0.01)


def test_switched_off_it_takes_the_drone_along():
    s, n = flown(0.0, 1.0)
    assert off(s, n) == pytest.approx(1.0, abs=0.01) and s.map_moves == 0


def test_an_ekf_that_was_dragged_away_is_still_repaired():
    """Flight #18.1: the EKF had left the belly camera's track, the jump brought it back."""
    s, n = flown(0.5, -1.0, dragged=1.2)
    assert off(s, n) == pytest.approx(-1.0, abs=0.01) and s.map_moves == 0


def test_without_belly_speed_nobody_can_tell_so_the_map_wins():
    s, n = flown(0.5, 1.0, belly=False)
    assert off(s, n) == pytest.approx(1.0, abs=0.01) and s.map_moves == 0


def test_drift_after_a_long_way_without_a_fix_is_still_corrected():
    """Flight #17.2: 95 s without a fix, 1.7 m off over home. That is drift, the drone must move."""
    s, n = flown(0.5, 1.7, gap_s=95.0, speed=0.3)
    assert off(s, n) == pytest.approx(1.7, abs=0.01) and s.map_moves == 0


def test_a_small_step_is_an_ordinary_correction():
    s, n = flown(0.5, 0.4)
    assert off(s, n) == pytest.approx(0.4, abs=0.01) and s.map_moves == 0


def test_belly_speed_before_the_first_heading_is_no_error():
    s = ps.PositionSupervisor(allow_lidar=True, allow_vio=False, lidar_relock_keep_m=0.5)
    s.filter_belly_vel(50.0, ([0.0, 0.0, 0.0], [0.01, 0.01, 100.0]))
    s.on_ekf_lpos(50.1, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
    s.filter_belly_vel(50.2, ([0.0, 0.0, 0.0], [0.01, 0.01, 100.0]))
    assert not s._reck
