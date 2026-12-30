#!/usr/bin/env python3
"""Regression tests for the review of 2026-12-24: which position goes to the flight controller, and in which frame.

  - the FC started again on the ground: the old map lock pulled its new EKF, and the drone with it, by up to 4 m
  - an extension of the old map finished after another map took over and replaced it, while the lock was in the new one
  - scans of two flights in one self-built map: the room was in it twice
  - a map built in this flight was reported as a saved one ("map_self" in .vio_px4.json)
  - scans buffered for the old map were written into the next one
  - an EKF reset in flight stayed in the trail anchor's error with ok: true
Parts of main() run from its source. REVIEW_JETSON_DIR=<dir> runs the tests on another copy of real/jetson (they fail on the one before).
"""
import ast
import collections
import contextlib
import io
import math
import os
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JETSON = os.environ.get("REVIEW_JETSON_DIR") or os.path.join(HERE, "..", "jetson")
for d in (os.path.join(HERE, "..", "jetson"), os.path.join(HERE, "..", "loopclose"), JETSON):
    sys.path.insert(0, d)
import pos_supervisor as ps  # noqa: E402
import scan_loc  # noqa: E402
import trail_anchor as ta  # noqa: E402

with open(ps.__file__, encoding="utf-8") as _f:
    SRC = _f.read()
MAIN = [n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]

ROOM = [(-4, -3, 4, -3), (4, -3, 4, 3), (4, 3, -4, 3), (-4, 3, -4, -3), (1.5, 1, 2.5, 1)]
CORRIDOR = ([(-3, -3, 25, -3), (-3, 3, 25, 3), (-3, -3, -3, 3), (25, -3, 25, 3)]
            + [(x, 3, x, 1.9) for x in (1, 4.2, 9, 12.7, 17, 21)] + [(x, -3, x, -2) for x in (2.5, 6, 10.4, 15, 19.3)])


def ranges_of(segs, pose, n=180, rng=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.full(n, np.inf)
    dx, dy = np.cos(a + pose[2]), np.sin(a + pose[2])
    for x1, y1, x2, y2 in segs:
        sx, sy = x2 - x1, y2 - y1
        den = dx * sy - dy * sx
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - pose[0]) * sy - (y1 - pose[1]) * sx) / den
            u = ((x1 - pose[0]) * dy - (y1 - pose[1]) * dx) / den
        r = np.where((t > 0.2) & (u >= 0) & (u <= 1) & (t < r), t, r)
    return a, r + (rng.normal(0, 0.02, n) if rng is not None else 0.0)


def scan(segs, pose, n=180, rng=None):
    a, r = ranges_of(segs, pose, n, rng)
    k = r < 9.0
    return np.column_stack((r[k] * np.cos(a[k]), r[k] * np.sin(a[k])))


def ekf(x, y, yaw=0.0, h=1.2):
    """ekf_at() tuple (NED) of a FLU pose."""
    return (x, -y, -h, 0.0, 0.0, 0.0, 0.0, 0.0, -yaw, h)


def closures(env, *names):
    """Functions defined inside main(), run with env as their surroundings."""
    e = dict(vars(ps))
    e.update(env)
    for n in MAIN.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            exec(textwrap.dedent(ast.get_source_segment(SRC, n, padded=True)), e)
    return e


def grid(size, x0=0.0):
    s = np.linspace(0, size, int(size * 40))
    P = np.concatenate([np.column_stack((x0 + s, 0 * s)), np.column_stack((0 * s + x0, s))])
    return scan_loc.GridMap.build(np.repeat(P, 3, 0), res=0.05, min_hits=2)


class NewEkf(unittest.TestCase):
    """The FC starts again while the Jetson runs on."""

    def lock(self, armed_after=False, rst=(5, 3, 1)):
        s = ps.PositionSupervisor()
        s.armed = True
        self.t = 1000.0
        for i in range(60):
            self.feed(s, 6.0, 2.0, rst)
            if i % 3 == 0:
                s.on_lidar_fix(self.t, (6.0, -2.0, 0.0), 3, 0.92, 80, lxy=(40.0, 40.0), thr=5.0)
            s.step(self.t)
        self.assertIsNotNone(s.map_to_ekf)
        s.armed = armed_after
        return s

    def feed(self, s, x, y, rst, valid=True, dt=0.05):
        self.t += dt
        s.on_ekf_att(self.t, (1, 0, 0, 0))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            s.on_ekf_lpos(self.t, x, y, -1.2, 0, 0, 0, hagl=1.2, hagl_valid=True, xy_valid=valid, xy_rst=rst[0], vxy_rst=rst[1], hdg_rst=rst[2])
        return out.getvalue()

    def test_lower_counters_drop_the_lock(self):
        s = self.lock()
        out = self.feed(s, 0.4, 0.1, (1, 1, 0), dt=15.0)
        self.assertIsNone(s.map_to_ekf)
        self.assertEqual(s.new_ekf, 2)
        self.assertEqual(out.count("the FC started again"), 1)
        self.assertEqual(self.feed(s, 0.4, 0.1, (2, 1, 0)), "")      # one line, once

    def test_seen_while_the_position_is_still_invalid(self):
        s = self.lock()
        self.feed(s, 6.0, 2.0, (0, 0, 0), valid=False, dt=15.0)
        self.assertIsNone(s.map_to_ekf)
        self.feed(s, 0.0, 0.0, (5, 3, 1))
        self.assertIsNone(s.map_to_ekf)

    def test_jump_without_a_count_drops_the_lock(self):
        s = self.lock(rst=(1, 1, 0))
        self.feed(s, 0.0, 0.0, (1, 1, 0), dt=15.0)
        self.assertIsNone(s.map_to_ekf)

    def test_ordinary_resets_do_not(self):
        s = self.lock(rst=(255, 3, 1))
        for x, rst in ((6.3, (0, 3, 1)), (9.5, (1, 3, 1)), (9.5, (1, 4, 2)), (9.6, (1, 4, 2))):   # 255 -> 0, 3 m with a count
            self.assertEqual(self.feed(s, x, 2.0, rst), "")
        self.assertIsNotNone(s.map_to_ekf)
        self.assertEqual(getattr(s, "new_ekf", 0), 0)

    def test_no_number_is_no_jump(self):
        s = self.lock()
        for x in (float("inf"), float("nan"), float("inf")):
            self.assertEqual(self.feed(s, x, 2.0, (5, 3, 1)), "")
        self.assertIsNotNone(s.map_to_ekf)
        self.assertIn("started again", self.feed(s, 0.0, 0.0, (5, 3, 1)))      # against the last real position

    def test_armed(self):
        s = self.lock(armed_after=True)
        self.assertIn("map lock kept", self.feed(s, 9.0, 2.0, (5, 3, 1)))
        self.assertIsNotNone(s.map_to_ekf)
        self.assertEqual(self.feed(s, 9.0, 2.0, (4, 3, 1)) + self.feed(s, 9.0, 2.0, (5, 3, 1)), "", "one late sample")
        self.assertIsNotNone(s.map_to_ekf)
        self.assertEqual(self.feed(s, 0.0, 0.0, (1, 1, 0)) + self.feed(s, 0.0, 0.0, (1, 1, 0)), "")
        self.assertIn("ARMED", self.feed(s, 0.0, 0.0, (1, 1, 0)))
        self.assertIsNone(s.map_to_ekf)
        self.assertEqual(s.new_ekf, 1)

    def test_maps_are_searched_again(self):
        with tempfile.TemporaryDirectory() as td:
            g = grid(6.0)
            g.save(os.path.join(td, "hall.npz"), poses=np.zeros((1, 4)), rmax=np.array(12.0))
            am = ps.AutoMap(mode="auto", map_dir=td)
            am._adopt({"path": os.path.join(td, "hall.npz"), "pose0": (1.0, 2.0, 0.0), "ekf0": (0.0, 0.0, 0.0), "match_score": 0.8}, g)
            am._search_attempts, am._first_search_t, am._start_ek, am._views = 8, 5.0, (0, 0, 0), [(np.zeros((30, 2)), (0, 0, 0))]
            sup, sm = self.lock(armed_after=True), ps.SelfMap()
            sm.state = "ready"
            mapst = {"gmap": g, "rmax": 9.0, "self_map_active": False, "own_map": None}
            e = closures(dict(auto_map=am, sup=sup, lock=threading.Lock(), mapst=mapst, self_map=sm, r_max_scan=11.5), "map_search_again")
            for dt in (15.0, 0.05, 0.05):
                self.feed(sup, 0.0, 0.0, (1, 1, 0), dt=dt)
            e["map_search_again"]()
            self.assertIs(mapst["gmap"], g)              # still armed: later
            sup.armed = False
            am.searching_bg = True
            e["map_search_again"]()
            self.assertIs(mapst["gmap"], g)              # a map job runs: later
            am.searching_bg = False
            with contextlib.redirect_stdout(io.StringIO()):
                e["map_search_again"]()
            self.assertIsNone(mapst["gmap"])
            self.assertEqual((am.status, am._search_attempts, am._first_search_t, am._start_ek, am._views, am.map_to_ekf_hint, am.active_map_path),
                             ("searching", 0, None, None, [], None, ""))
            self.assertEqual((sm.state, mapst["self_map_active"], sup.new_ekf), ("collecting", True, 0))
            for i in range(am.probe_scans):              # the next take-off searches again
                am.add_probe(2000.0 + i, scan(ROOM, (0, 0, 0)), ekf(0, 0))
            self.assertTrue(am.probe_ready(2100.0))


class MapChange(unittest.TestCase):
    def extend(self, change):
        old, bigger, hall = grid(4.0), grid(5.0), grid(9.0, 100.0)
        mapst = {"gmap": old}

        class Auto(object):
            updating_bg = True

            def run_extend(self, t, g, worker=None):
                if change:
                    mapst["gmap"] = hall       # check_auto_map() was faster
                return True, bigger, "ok"
        e = closures(dict(auto_map=Auto(), lock=threading.Lock(), mapst=mapst, self_map_worker=None, _prewarm_map_search=lambda g: None),
                     "extend_auto_map")
        with contextlib.redirect_stdout(io.StringIO()):
            e["extend_auto_map"](1.0, old)
        return mapst["gmap"], bigger, hall

    def test_late_extension_does_not_replace_another_map(self):
        got, _, hall = self.extend(True)
        self.assertIs(got, hall)

    def test_extension_of_the_map_in_use_is_installed(self):
        got, bigger, _ = self.extend(False)
        self.assertIs(got, bigger)

    def test_nothing_is_recorded_for_the_map_during_a_search(self):
        cond = [n.test for n in ast.walk(MAIN) if isinstance(n, ast.If)
                and "auto_map.active_map_path and not auto_map.updating_bg" in (ast.get_source_segment(SRC, n.test) or "")]
        self.assertEqual(len(cond), 1)
        code = compile(ast.Expression(cond[0]), "main", "eval")
        am = types.SimpleNamespace(mode="auto", active_map_path="hall.npz", updating_bg=False, searching_bg=False)
        self.assertTrue(eval(code, {"auto_map": am}))
        am.searching_bg = True
        self.assertFalse(eval(code, {"auto_map": am}))

    def test_buffered_scans_do_not_go_into_the_next_map(self):
        am = ps.AutoMap(mode="none")
        am._ext_pts, am._ext_poses = [np.ones((9, 2))] * 7, [(1.0, 0, 0, 0)] * 7
        am._ext_err_hist.extend([0.1] * 9)
        am._adopt({"path": "new.npz", "pose0": (3.0, 5.0, 1.0), "ekf0": (0.0, 0.0, 0.0), "match_score": 0.8}, grid(4.0))
        self.assertEqual((len(am._ext_pts), len(am._ext_poses), len(am._ext_err_hist)), (0, 0, 0))


class Worker(unittest.TestCase):
    """lidar_worker() of main() without a map in use, one scan every 0.12 s."""

    def run_scans(self, steps, am=None):
        """steps: (dt, armed, arming number, EKF position FLU, xy reset counter), the drone itself stands still. Returns (SelfMap, AutoMap)."""
        sup, sm = ps.PositionSupervisor(), ps.SelfMap(seconds=1000.0, max_seconds=2000.0)
        am = am or ps.AutoMap(mode="none")
        fcs, newest, wake = {}, {"data": None}, threading.Event()
        todo, now = collections.deque(steps), [1000.0]
        ang, r = ranges_of(ROOM, (0, 0, 0))

        def feed():
            if not todo:
                return False
            dt, armed, ep, (x, y), rst = todo.popleft()
            t0, t1 = now[0], now[0] + dt
            for k in range(1, 4):
                t = t0 + dt * k / 3.0
                sup.on_ekf_att(t, (1, 0, 0, 0))
                sup.on_ekf_lpos(t, x, -y, -1.2, 0, 0, 0, hagl=1.2, hagl_valid=True, xy_valid=True, xy_rst=rst, vxy_rst=rst, hdg_rst=0)
            sup.armed = armed
            fcs["status"] = {"arming_state": 2 if armed else 1, "_arm_epoch": ep, "_m": time.monotonic()}
            newest["data"], now[0] = (t1 - 0.01, r.astype(np.float32), float(ang[0]), float(ang[1] - ang[0]), 0.0), t1
            wake.set()
            return True
        a = types.SimpleNamespace(lidar_yaw=0.0, sim=True, state_file="", no_home_anchor=True, trail_anchor=False, lidar_window=1, odom_bridge_max_s=0.0,
                                  lidar_drift=False, depth_vlidar=False, lidar_min_height=0.3, lidar_mount=(0.0, 0.0, 0.0))
        env = dict(a=a, sup=sup, self_map=sm, auto_map=am, fcs=fcs, newest_scan=newest, scan_wake=wake, lock=threading.Lock(),
                   mapst={"gmap": None, "rmax": 11.5, "self_map_active": True}, rclpy=types.SimpleNamespace(ok=feed), ha_snap=[None], ta_snap=[None],
                   level_scan=lambda rr, a0, da, roll, pitch, mount, **k: (scan(ROOM, (0, 0, 0)), None), ScanWindowBuffer=scan_loc.ScanWindowBuffer,
                   LocalSubmapOdom=scan_loc.LocalSubmapOdom, now_s=lambda: now[0], timing=None, map_init=(0.0, 0.0, 0.0), r_max_scan=11.5)
        with contextlib.redirect_stdout(io.StringIO()):
            closures(env, "lidar_worker", "map_search_again")["lidar_worker"]()
        return sm, am

    def n_after(self, *second):
        first = [(0.12, True, 1, (0.0, 0.0), 3)] * 40
        return len(self.run_scans(first + list(second))[0].poses)

    def test_one_flight_is_collected(self):
        self.assertGreaterEqual(self.n_after(*[(0.12, True, 1, (0.0, 0.0), 3)] * 10), 48)

    def test_new_arming_starts_the_collection_again(self):
        self.assertLessEqual(self.n_after(*[(0.12, True, 2, (0.0, 0.0), 3)] * 10), 10)

    def test_ekf_reset_starts_the_collection_again(self):
        self.assertLessEqual(self.n_after(*[(0.12, True, 1, (0.9, 0.3), 4)] * 10), 10)

    def test_small_reset_does_not(self):
        self.assertGreaterEqual(self.n_after(*[(0.12, True, 1, (0.04, 0.0), 4)] * 10), 48)

    def test_gap_starts_the_collection_again(self):
        self.assertLessEqual(self.n_after((25.0, True, 1, (0.0, 0.0), 3), *[(0.12, True, 1, (0.0, 0.0), 3)] * 9), 10)

    def test_nothing_is_collected_disarmed(self):
        self.assertEqual(len(self.run_scans([(0.12, False, 0, (0.0, 0.0), 3)] * 20)[0].poses), 0)

    def spot(self, *second):
        with tempfile.TemporaryDirectory() as td:
            grid(6.0).save(os.path.join(td, "hall.npz"), poses=np.zeros((1, 4)), rmax=np.array(12.0))
            am = ps.AutoMap(mode="auto", map_dir=td)
        am.probe_scans = 40                       # no search in this test, and no view yet
        self.run_scans([(0.6, True, 1, (0.0, 0.0), 3)] * 5 + list(second), am)
        return am

    def test_take_off_spot_holds_for_one_ekf_frame(self):
        self.assertIsNotNone(self.spot((0.6, True, 1, (0.5, 0.0), 3))._start_ek)
        self.assertIsNotNone(self.spot((0.6, True, 1, (0.3, 0.0), 4))._start_ek, "a small reset, common after take-off")
        self.assertEqual(self.spot((0.6, True, 2, (7.0, 0.0), 3))._start_ek[0], 7.0, "a new flight has its own spot")
        for what, step in (("reset", (0.6, True, 1, (4.0, 0.0), 4)), ("landing", (30.0, True, 1, (0.0, 0.0), 3))):
            am = self.spot(step, (0.6, True, step[2], step[3], step[4]))
            self.assertIsNone(am._start_ek, what)


class OwnMap(unittest.TestCase):
    def map_self(self, mapst, fcs):
        """The lines of write_state() that make o["map_self"]."""
        ln = [i for i, l in enumerate(SRC.splitlines()) if 'o["map_self"] = ' in l][0] + 1
        node = [n for n in ast.walk(MAIN) if isinstance(n, ast.If) and n.lineno < ln <= n.body[-1].end_lineno
                and any(b.lineno <= ln <= b.end_lineno and isinstance(b, ast.Assign) for b in n.body)][0]
        env = {"o": {}, "mapst": mapst, "fcs": fcs, "self_map": types.SimpleNamespace(status=lambda: {})}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "main", "exec"), env)
        return env["o"]["map_self"]

    def test_map_built_in_this_flight(self):
        with tempfile.TemporaryDirectory() as td:
            am, sm = ps.AutoMap(mode="auto", map_dir=td), ps.SelfMap(seconds=1.0, min_scans=10)
            for i in range(30):
                sm.add(10.0 + 0.12 * i, scan(ROOM, (0, 0, 0)), ekf(0, 0))
            fcs = {"status": {"_arm_epoch": 1}}
            mapst = {"gmap": None, "rmax": 11.5, "self_map_active": True}
            self.assertFalse(self.map_self(dict(mapst, self_map_active=False), fcs))
            e = closures(dict(auto_map=am, self_map=sm, lock=threading.Lock(), mapst=mapst, self_map_worker=None, fcs=fcs,
                              a=types.SimpleNamespace(log=td, lidar_rmax=None), _prewarm_map_search=lambda g: None,
                              timing=types.SimpleNamespace(mark=lambda *k: None)), "build_self_map", "match_auto_map")
            with contextlib.redirect_stdout(io.StringIO()):
                e["build_self_map"]()
            self.assertIsNotNone(mapst["gmap"])
            self.assertTrue(self.map_self(mapst, fcs))
            self.assertFalse(self.map_self(mapst, {"status": {"_arm_epoch": 2}}))        # next flight: a saved map
            am.run_match = lambda worker=None: (True, grid(5.0), {})
            with contextlib.redirect_stdout(io.StringIO()):
                e["match_auto_map"]()
            self.assertFalse(self.map_self(mapst, fcs))


class TrailReset(unittest.TestCase):
    """25 m out and back along a corridor at 0.7 m/s with an EKF reset on the way."""

    def fly(self, jump, at, gap=0):
        rng = np.random.RandomState(1)
        tr, t, dt = ta.TrailAnchor(), 1000.0, 1 / 6.0
        kw = {"frame": 0} if "frame" in ta.TrailAnchor.on_scan.__code__.co_varnames else {}
        path = [0.7 * i * dt for i in range(100)]
        path += path[::-1]
        off, bad, ok, n = np.zeros(2), 0, 0, 0
        for i, x in enumerate(path):
            t += dt
            k = int(at * len(path))
            if i == k:
                off = np.array(jump, float)
                if kw:
                    kw["frame"] = 1
            if k <= i < k + gap:
                continue
            tr.on_scan(t, scan(CORRIDOR, (x, 0, 0), 110, rng), (x + off[0], -off[1]), 0.0, 1.2, True, **kw)
            s = tr.status(t)
            if i > k and i > 0.6 * len(path):
                n += 1
                ok += s["ok"]
                bad += s["ok"] and math.hypot(s["err_n"] - off[0], s["err_e"] + off[1]) > 0.35
        return tr, bad, ok, n

    def test_reset_is_carried_over(self):
        for jump, at in (((0.8, 0.3), 0.3), ((1.3, 0.3), 0.3), ((1.3, 0.3), 0.65), ((2.5, 0.0), 0.3)):
            _, bad, ok, n = self.fly(jump, at)
            self.assertEqual(bad, 0, "reset %s at %s: %d of %d ok scans wrong" % (jump, at, bad, ok))
            self.assertGreater(ok, 0.6 * n)

    def test_after_a_gap_it_waits_for_three_matches(self):
        tr, bad, ok, n = self.fly((1.3, 0.3), 0.65, gap=5)        # 1 s without a scan
        self.assertEqual(bad, 0)
        self.assertGreater(ok, 0)
        tr._new_frame(tr._prev[0] + 2.0, np.zeros(3))
        self.assertEqual((tr._hold, tr.n_fix, tr.status(tr.t_fix)["ok"]), (True, 0, False))


if __name__ == "__main__":
    unittest.main()
