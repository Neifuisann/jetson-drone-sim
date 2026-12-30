#!/usr/bin/env python3
"""Flight #19.2 (2026-12-24): RTH came home 1.84 m beside the take-off spot. The lidar picture of the take-off said so 8 s before the touchdown,
and home_anchor.py threw the answer away because it was over 1.6 m. Now it counts up to 2.6 m, and RTH flies there before it lands.

  python3 -m pytest -q real/laptop/test_home_far_off.py
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", "jetson"), os.path.join(ROOT, "real", "loopclose")]

import home_anchor  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402

FIX = os.path.join(ROOT, "real", "laptop", "fixtures", "flight19_home_anchor.npz")


def replay(shift=(0.0, 0.0), **kw):
    """The flight's own scans; shift = metres added to the drone's position on the way back."""
    z = np.load(FIX)
    a, locks, i0, far = home_anchor.HomeScanAnchor(**kw), [], 0, False
    for r in z["rows"]:
        L = z["pts"][i0:i0 + int(r[7])].astype(float)
        i0 += int(r[7])
        back = r[0] > 30.0
        st = a.on_scan(r[0], L, (r[1] + shift[0] * back, r[2] + shift[1] * back), r[3], r[4], r[5], True)
        if back and st == "lock" and r[4] > 0.7:
            locks.append((float(z["t_end"]) - r[0],) + a.err)
    return a, locks


def test_the_picture_of_flight_19_2_now_counts():
    _, locks = replay()
    assert locks and locks[0][0] > 6.0, "seconds left before the touchdown: %r" % (locks[:1],)
    assert math.hypot(locks[0][1] + 1.31, locks[0][2] + 1.29) < 0.25, locks[0]
    assert replay(max_err_m=1.6, search_xy_m=1.5)[1] == []              # what flew


def test_further_off_than_the_limit_is_still_refused():
    for shift in ((-1.6, -1.0), (-2.5, -2.5)):
        for _, n, e in replay(shift)[1]:
            assert math.hypot(n, e) <= 2.6


def test_the_executive_hands_it_on_up_to_the_same_limit():
    ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=True), transport=oe.MockTransport())
    assert ex.cfg.max_home_err_m == home_anchor.DEFAULTS["max_err_m"] < rth.Return(0.0, height=1.5).cfg["home_shift_max_m"]
    d = dict(ok=True, ready=True, inside=True, err_n=-1.31, err_e=-1.29, lock_age_s=0.1, snap_age_s=0.1)
    ex.update_home_anchor(10.0, d)
    assert ex._home_anchor_obs(10.1) == ((-1.31, -1.29), False)
    ex.update_home_anchor(10.0, dict(d, err_n=-2.5))
    assert ex._home_anchor_obs(10.1) == (None, True)


def test_rth_over_the_wrong_spot_flies_to_the_right_one():
    nav = rth.Return(0.0, height=1.5)
    pos, h, yaw, t = np.array([1.5, 0.0]), 1.5, 0.0, 0.0
    shift = None
    while t < 60.0 and nav.phase not in ("land", "hold", "cancel"):
        t += 0.05
        if nav.phase == "acquire" and shift is None:
            shift = (-1.31, -1.29)
        v = nav.step_exec(dict(t=t, pos_ned=(pos[0], pos[1], -h), yaw=yaw, h=h, bins=np.full(72, 700, np.uint16), fresh=True, vio_required=False,
                               home=dict(valid=True, n=0.0, e=0.0), home_shift=shift, home_pending=False))
        pos += np.array([v["vn"], v["ve"]]) * 0.05
        h, yaw = h - v["vd"] * 0.05, rth.wrap(yaw + v["yaw_rate"] * 0.05)
    assert nav.phase == "land", (nav.phase, nav.reason)
    assert math.hypot(pos[0] + 1.31, pos[1] + 1.29) < 0.30, pos
