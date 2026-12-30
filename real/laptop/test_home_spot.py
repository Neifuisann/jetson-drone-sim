"""A map lock must put this flight's take-off at a spot named in the map file: the hall repeats itself every ~14 m (2026-12-25)."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", "jetson"), os.path.join(ROOT, "real", "loopclose")]
import pos_supervisor as ps  # noqa: E402
from scan_loc import GridMap  # noqa: E402

BAY = 14.0


def walls():
    """Two bays with the same walls, 14 m apart."""
    P = []
    for x0 in (0.0, BAY):
        for a, b in (((-3, -2), (3, -2)), ((-3, -2), (-3, 2.5)), ((-3, 2.5), (1, 2.5)), ((3, -2), (3, 1)), ((1, 2.5), (1, 4))):
            n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.02)
            s = np.linspace(0, 1, n)[:, None]
            P.append(np.array(a) * (1 - s) + np.array(b) * s + [x0, 0.0])
    return np.concatenate(P)


def make_map(path, start=None):
    kw = {} if start is None else {"start": np.asarray(start, dtype=float)}
    GridMap.build(walls(), res=0.05, min_hits=1).save(str(path), poses=np.array([[k, x, 0.0, 0.0] for k, x in enumerate((0.0, 1.0, BAY, BAY + 1.0))]), rmax=np.array(11.5), n_sessions=np.array(3), **kw)
    return str(path)


def scan(x, y, yaw):
    """What the lidar sees at (x, y, yaw) in the first bay, body frame."""
    W = walls()
    W = W[W[:, 0] < 5.0] - [x, y]
    a = np.round(np.degrees(np.arctan2(W[:, 1], W[:, 0])) / 2.0).astype(int)
    r = np.hypot(W[:, 0], W[:, 1])
    near = [np.nonzero(a == k)[0][np.argmin(r[a == k])] for k in np.unique(a)]
    c, s = math.cos(yaw), math.sin(yaw)
    return (W[near] @ np.array([[c, -s], [s, c]])).astype(np.float32)


def match(path, start_ek, held=None):
    e = [(0.02 * k, 0.0, 0.0) for k in range(10)]
    return ps._worker_match_candidates([path], [scan(*q) for q in e], e, home_ek=start_ek, held=held)


def test_two_equal_bays_give_no_lock_without_a_spot(tmp_path):
    assert not match(make_map(tmp_path / "m.npz"), (0.0, 0.0, 0.0))["matched"]


@pytest.mark.parametrize("spot,x", [((0.3, -0.4), 0.0), ((BAY + 0.3, 0.2), BAY)])
def test_the_spot_decides_between_equal_bays(tmp_path, spot, x):
    r = match(make_map(tmp_path / "m.npz", [spot]), (0.0, 0.0, 0.0))
    assert r["matched"] and abs(r["pose0"][0] - x) < 0.2 and abs(r["pose0"][1]) < 0.2 and abs(ps.wrap_pi(r["pose0"][2])) < 0.1


def test_a_flight_from_elsewhere_gets_no_lock(tmp_path):
    assert not match(make_map(tmp_path / "m.npz", [(7.0, 0.0)]), (0.0, 0.0, 0.0))["matched"]


def test_console_learns_that_the_spot_is_unknown(tmp_path):
    for spot, away in (((7.0, 0.0), True), ((0.0, 0.0), False)):
        d = tmp_path / str(spot[0])
        d.mkdir()
        make_map(d / "m.npz", [spot])
        am = ps.AutoMap(mode="auto", map_dir=str(d))
        for k in range(am.probe_scans):
            x = 0.02 * k
            am.add_probe(100.0 + 0.6 * k, scan(x, 0.0, 0.0), (x, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1), (1, 1))
        assert am.run_match()[0] is not away
        assert am.status_dict()["away"] is away and am.by_spot is not away


@pytest.mark.parametrize("began,named,taken", [((0.2, 0.3), True, True), ((6.0, 0.0), True, False), ((6.0, 0.0), False, True)])
def test_a_map_of_one_flight_counts_only_near_its_own_take_off(tmp_path, began, named, taken):
    """rec_20261224_123946: an old map from one flight, no spots in it, put the drone 14.7 m off while the hall map was refused."""
    W = walls()
    one = str(tmp_path / "auto_map_old.npz")
    GridMap.build(W[W[:, 0] < 5.0], res=0.05, min_hits=1).save(one, poses=np.array([[0.0, began[0], began[1], 0.0], [1.0, 1.0, 0.0, 0.0]]), rmax=np.array(11.5))
    hall = make_map(tmp_path / "hall.npz", [(7.0, 0.0)] if named else None)
    e = [(0.02 * k, 0.0, 0.0) for k in range(10)]
    r = ps._worker_match_candidates([one, hall], [scan(*q) for q in e], e, home_ek=(0.0, 0.0, 0.0))
    assert r["matched"] is taken
    assert not taken or r["path"] == one


def test_a_check_leaves_a_lock_in_the_wrong_bay(tmp_path):
    r = match(make_map(tmp_path / "m.npz", [(0.0, 0.0)]), (0.0, 0.0, 0.0), held=(BAY, 0.0, 0.0))
    assert r["matched"] and abs(r["pose0"][0]) < 0.2


def test_unknown_take_off_keeps_the_old_rule(tmp_path):
    assert not match(make_map(tmp_path / "m.npz", [(0.0, 0.0)]), None)["matched"]


def test_room_for_heading_error_grows_with_the_way():
    spots, st = np.array([[0.0, 0.0]]), (0.0, 0.0, 0.0)
    off = math.radians(8)
    turned = (20 * math.cos(off), 20 * math.sin(off), off)      # 20 m out, heading 8 deg off: take-off still at the spot
    assert ps._from_home(turned, (20.0, 0.0, 0.0), spots, st)
    assert ps._from_home((23.5, 0.0, 0.0), (20.0, 0.0, 0.0), spots, st)
    assert not ps._from_home((20.0 + BAY, 0.0, 0.0), (20.0, 0.0, 0.0), spots, st)
    assert not ps._from_home((1.7, 0.0, 0.0), (0.0, 0.0, 0.0), spots, st)


@pytest.mark.parametrize("frame,jump,kept", [((1, 1), 0.0, True), (None, 0.0, False), ((1, 1), 90.0, False), ((2, 1), 0.0, False),
                                             ((1, 2), 4.0, False)])      # the EKF jumped 4 m while no scans came
def test_take_off_is_kept_over_a_gap_in_the_scans(tmp_path, frame, jump, kept):
    make_map(tmp_path / "m.npz")
    am = ps.AutoMap(mode="auto", map_dir=str(tmp_path))
    ek = lambda x: (x, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1)  # noqa: E731
    L = scan(0.0, 0.0, 0.0)
    assert am.add_probe(100.0, L, ek(0.0), None if frame is None else (1, 1)) and am._home_ek == (0.0, 0.0, 0.0)
    assert am.add_probe(125.0, L, ek(3.0 + jump), frame)
    assert (am._home_ek == (0.0, 0.0, 0.0)) is kept and len(am._views) == 0


def test_tool_writes_and_removes_the_spots(tmp_path):
    m = make_map(tmp_path / "m.npz")
    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "real/laptop/map_start.py"), m, *a], capture_output=True, text=True)  # noqa: E731
    out = str(tmp_path / "n.npz")
    assert run("--spot", "0.1", "-0.45", "--spot", "14", "0", "--out", out).returncode == 0
    assert ps._home_spots(GridMap.load(out)).tolist() == [[0.1, -0.45], [14.0, 0.0]]
    assert ps._home_spots(GridMap.load(m)) is None
    assert run("--spot", "0", "0", "--out", out).returncode != 0                       # never overwrites
    assert run("--spot", "90", "0", "--out", str(tmp_path / "o.npz")).returncode != 0  # outside the map


def second_flight(tmp_path, x2, frame2=(2, 1), real_x2=None):
    """Lock on a flight from the spot, land at EKF x2, take off there again; what does the next check say about the lock?"""
    make_map(tmp_path / "m.npz", [(0.0, 0.0)])
    am = ps.AutoMap(mode="auto", map_dir=str(tmp_path))
    ek = lambda x: (x, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1)  # noqa: E731
    for k in range(am.probe_scans):
        am.add_probe(100.0 + 0.6 * k, scan(0.02 * k, 0.0, 0.0), ek(0.02 * k), (1, 1))
    assert am.run_match()[0] and am.by_spot
    am.lock_pending = False
    T = ps._se2_mul(am.map_to_ekf_hint[0], ps._se2_inv(am.map_to_ekf_hint[1]))
    out = []
    for n in range(2):
        for k in range(am.probe_scans):
            j = n * am.probe_scans + k
            am.add_probe(200.0 + 0.6 * j, scan(0.02 * (j % 24), 0.0, 0.0), ek(x2 + 0.02 * (j % 24)), frame2)
        out.append(am.run_check(lambda e: ps._se2_mul(T, e))[0])
    return out


def test_take_off_from_b_does_not_move_the_lock_to_the_look_alike_place(tmp_path):
    assert "moved" not in second_flight(tmp_path, BAY)


def test_take_off_from_b_after_an_ekf_jump_switches_the_rule_off(tmp_path):
    am = ps.AutoMap(mode="auto", map_dir=str(tmp_path))
    am.status = "searching"
    ek = lambda x: (x, 0.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1)  # noqa: E731
    for k in range(20):                                  # out to 14 m
        am.add_probe(100.0 + k, scan(0, 0, 0), ek(0.74 * k), (1, 1))
    assert am._home_ek == (0.0, 0.0, 0.0)
    am.add_probe(200.0, scan(0, 0, 0), ek(14.1), (2, 1))  # same EKF frame: the first take-off holds
    assert am._home_ek == (0.0, 0.0, 0.0)
    am.add_probe(300.0, scan(0, 0, 0), ek(0.2), (3, 2))   # the EKF went back to 0 at B: not home
    assert am._home_ek is None


def test_take_off_from_home_again_still_confirms_the_lock(tmp_path):
    assert second_flight(tmp_path, 0.3)[-1] == "same"
