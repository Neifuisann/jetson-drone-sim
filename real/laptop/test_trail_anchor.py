"""trail_anchor.py: lidar pictures on the way out give the EKF drift on the way back; when offboard_exec.py uses them."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for d in ("real/jetson", "real/loopclose"):
    sys.path.insert(0, os.path.join(ROOT, d))
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402
from trail_anchor import TrailAnchor, compose, inverse  # noqa: E402

WALLS = [(-4, -3, 14, -3), (14, -3, 14, 4), (14, 4, 6, 4), (6, 4, 6, 2.5), (6, 2.5, 2, 2.5), (2, 2.5, 2, 4), (2, 4, -4, 4), (-4, 4, -4, -3),
         (4, -3, 4, -1.8), (4, -1.8, 5, -1.8), (5, -1.8, 5, -3), (9, 1.0, 10, 1.0), (10, 1.0, 10, 1.6), (9, 1.6, 9, 1.0)]


def scan(p, rng, walls=WALLS, n=360):
    a = np.linspace(-math.pi, math.pi, n, endpoint=False) + p[2]
    c, s = np.cos(a), np.sin(a)
    r = np.full(n, 12.0)
    for x0, y0, x1, y1 in walls:
        dx, dy = x1 - x0, y1 - y0
        den = c * dy - s * dx
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x0 - p[0]) * dy - (y0 - p[1]) * dx) / den
            u = ((x0 - p[0]) * s - (y0 - p[1]) * c) / den
        k = np.isfinite(t) & (t > 0.3) & (u >= 0) & (u <= 1)
        r[k] = np.minimum(r[k], t[k])
    k = r < 11.5
    r = r[k] + rng.normal(0, 0.02, k.sum())
    b = a[k] - p[2]
    return np.c_[r * np.cos(b), r * np.sin(b)][::3]


def fly(ta, drift=(0.9, -0.7), yaw_drift=0.06, back_walls=WALLS, dt=0.17):
    """10 m out along x and back; the EKF drifts evenly. Returns (published err, true err, ok) at the end."""
    rng = np.random.RandomState(1)
    N = 300
    for i in range(N):
        f = i / float(N - 1)
        x = 10.0 * (1 - abs(2 * f - 1))
        true = np.array([x, 0.2 * math.sin(x), 0.1 * math.sin(0.7 * x)])
        ekf = np.array([true[0] + drift[0] * f, true[1] + drift[1] * f, true[2] + yaw_drift * f])
        t = i * dt
        ta.on_scan(t, scan(true, rng, WALLS if f < 0.5 else back_walls), (ekf[0], -ekf[1]), -ekf[2], 1.2, True)
    return ta.status(t), (ekf[0] - true[0], -(ekf[1] - true[1]))


def test_finds_the_drift_on_the_way_back():
    st, want = fly(TrailAnchor())
    assert st["ok"] and st["n_fix"] >= 8 and st["n_kf"] >= 8
    assert math.hypot(st["err_n"] - want[0], st["err_e"] - want[1]) < 0.15 and math.hypot(*want) > 1.1


def test_another_place_is_refused():
    st, _ = fly(TrailAnchor(), back_walls=[(x0, -y0, x1, -y1) for x0, y0, x1, y1 in WALLS])      # the mirror image
    assert st["n_fix"] <= 3 and math.hypot(st["err_n"], st["err_e"]) < 0.5


def test_silent_after_the_last_match_and_reset_on_disarm():
    ta = TrailAnchor()
    st, _ = fly(ta)
    assert not ta.status(st["t_fix"] + 9.0)["ok"]
    assert ta.on_scan(99.0, np.ones((30, 2)), (0, 0), 0.0, 1.2, False) == "disarmed" and not ta.kf and ta.err is None


@pytest.mark.parametrize("bad", [np.zeros((0, 2)), np.full((40, 2), np.nan), None, np.ones(5)])
def test_bad_scans_do_nothing(bad):
    ta = TrailAnchor()
    for i in range(60):
        ta.on_scan(i * 0.2, bad, (0.1 * i, 0.0), 0.0, 1.2, True)
        ta.on_scan(i * 0.2, bad, (float("nan"), 0.0), 0.0, 1.2, True)
    assert not ta.status(12.0)["ok"]


def test_memory_is_bounded():
    ta = TrailAnchor(max_kf=20)
    rng = np.random.RandomState(0)
    for i in range(400):
        ta.on_scan(i * 0.2, rng.uniform(-5, 5, (60, 2)), (0.3 * i, 0.0), 0.0, 1.2, True)
    assert len(ta.kf) == 20 and len(ta.win) < 40 and len(ta._grids) <= 3


def test_compose_inverse():
    p = np.array([1.0, -2.0, 0.7])
    assert np.allclose(compose(p, inverse(p)), 0) and np.allclose(compose(inverse(p), p), 0)


def _exec():
    return oe.OffboardExecutive()


def _tr(n, e, ok=True):
    return {"ok": ok, "err_n": n, "err_e": e, "snap_age_s": 0.1}


def _ha(ok, inside=True):
    return {"ok": ok, "ready": True, "inside": inside, "err_n": 0.4, "err_e": 0.1, "lock_age_s": 0.2, "snap_age_s": 0.1}


def test_exec_uses_the_way_out_pictures_only_without_a_map():
    ex = _exec()
    ex.update_trail_anchor(10.0, _tr(1.9, -0.8), True)
    assert ex._home_shift_obs(10.0) == (None, False)
    # the map drops out: still not, the EKF was moved by it (rec_20261223_094834: home 2.4 m wrong)
    ex.update_trail_anchor(10.2, _tr(1.9, -0.8), False)
    assert ex._home_shift_obs(10.2) == (None, False)
    ex = _exec()
    ex.update_trail_anchor(10.2, _tr(1.9, -0.8), False)
    assert ex._home_shift_obs(10.2) == ((1.9, -0.8), False)
    # the home picture is better, and while it is still searching RTH waits for it
    ex.update_home_anchor(10.2, _ha(False))
    assert ex._home_shift_obs(10.2) == ((1.9, -0.8), True)
    ex.update_home_anchor(10.2, _ha(True))
    assert ex._home_shift_obs(10.2) == ((0.4, 0.1), False)
    # it pauses for a moment over home: keep its value (None = RTH keeps the last one), do not fall back to the worse one
    ex.update_home_anchor(10.2, _ha(False))
    assert ex._home_shift_obs(10.2) == (None, True)
    ex.update_home_anchor(10.2, _ha(False, inside=False))      # gone away from home again
    assert ex._home_shift_obs(10.2)[0] == (1.9, -0.8)
    # it says nothing about home having been seen: the error estimate stays
    ex.update_home_anchor(10.2, None)
    assert ex._home_anchor_obs(10.2) == (None, False)


def test_exec_takes_the_shift_back_when_a_map_took_over():
    ex = _exec()
    ex.update_trail_anchor(10.0, _tr(1.5, 0.0), False)
    assert ex._home_shift_obs(10.0)[0] == (1.5, 0.0)
    ex.update_trail_anchor(11.0, _tr(0.2, 0.0), True)          # the EKF jumped to the map, the pictures follow
    assert ex._home_shift_obs(11.0)[0] == (0.2, 0.0)
    ex.update_trail_anchor(12.0, _tr(0.2, 0.0, ok=False), True)
    assert ex._home_shift_obs(12.0)[0] == (0.0, 0.0)
    assert ex._home_shift_obs(12.1)[0] is None


@pytest.mark.parametrize("tr", [None, _tr(2.9, 1.5), _tr(float("nan"), 0.0), _tr(None, 0.0), dict(_tr(1, 0), snap_age_s=3.0), _tr(1, 0, ok=False)])
def test_exec_refuses_bad_data(tr):
    ex = _exec()
    ex.update_trail_anchor(10.0, tr, False)
    assert ex._home_shift_obs(10.0)[0] is None
    ex.update_trail_anchor(10.0, _tr(1, 0), False)
    assert ex._home_shift_obs(12.0)[0] is None                 # stale


def test_rth_takes_a_large_shift_and_freezes_it_for_the_descent():
    r = rth.Return(heading=0.0)
    r._update_home_shift(1.0, (2.4, -1.0), True)
    assert np.allclose(r._home_shift, (2.4, -1.0)) and r._home_pending
    r._update_home_shift(2.0, (3.4, -1.0), False)
    assert np.allclose(r._home_shift, (2.4, -1.0))             # over 3 m: refused
    r._t3_desc = True
    r._update_home_shift(3.0, (0.0, 0.0), False)
    assert np.allclose(r._home_shift, (2.4, -1.0))


def test_a_new_arming_forgets_the_map_of_the_last_flight():
    ex = _exec()
    ex.update_trail_anchor(10.0, _tr(1, 0), True)
    ex.update_status(11.0, 1, 4)
    ex.update_status(12.0, oe.ARMING_STATE_ARMED, 4)
    ex.update_trail_anchor(12.1, _tr(1, 0), False)
    assert ex._home_shift_obs(12.1)[0] == (1.0, 0.0)


@pytest.mark.parametrize("src,own,used", [("lidar", False, False), ("lidar_r2", False, False), ("lidar", True, True), ("lidar_odom", False, True), ("vio", False, True)])
def test_only_a_saved_map_switches_the_pictures_off(src, own, used):
    """Lidar odometry steps in when VIO drops out, mostly in places without a map: it must not count as one (2026-12-24)."""
    import offboard_node as on
    ex = _exec()
    on.ingest_vio_json(ex, {"source": src, "map_self": own, "trail_anchor": None}, 10.0)
    on.ingest_vio_json(ex, {"source": "vio", "map_self": own, "trail_anchor": _tr(1.0, 0.0)}, 10.2)
    assert (ex._home_shift_obs(10.2)[0] is not None) is used
