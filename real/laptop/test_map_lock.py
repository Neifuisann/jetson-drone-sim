#!/usr/bin/env python3
"""Regression tests for the saved-map lock and the offline hall map (2026-12-22).

Found by replaying 12 flight bags of 2026-12-19..21 into pos_supervisor.py (replay_bag_supervisor.py):
  - Auto-Map locked the hall 178 deg / 2.6 m wrong on flight #12's third flight, with 86 % inliers
  - with a wrong pose the node wrote the scans into the saved map, after which the wrong pose fitted perfectly
  - the merged hall map has walls 0.5-1 m thick: a scan fits anywhere in that band
  - 0.10 m inlier tolerance at 11 m range, where the S2's noise is 0.13 m (1 sigma)
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("jetson", "loopclose", "laptop"):
    sys.path.insert(0, os.path.join(HERE, "..", d))
import hall_map_build as hb  # noqa: E402
import pos_supervisor as ps  # noqa: E402
from scan_loc import GridMap, bnb_pyramid  # noqa: E402

HALL = [(-8, -5, 8, -5), (8, -5, 8, 5), (8, 5, -8, 5), (-8, 5, -8, -5)]
STUBS = [(3, 5, 3, 2.5), (-5, -5, -5, -3.5), (5.5, -5, 5.5, -2)]


def rays(segs, pose, n=240, sigma=0.0, rng=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.full(n, np.inf)
    dx, dy = np.cos(a + pose[2]), np.sin(a + pose[2])
    for x1, y1, x2, y2 in segs:
        sx, sy = x2 - x1, y2 - y1
        den = dx * sy - dy * sx
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - pose[0]) * sy - (y1 - pose[1]) * sx) / den
            u = ((x1 - pose[0]) * dy - (y1 - pose[1]) * dx) / den
        r = np.where((t > 0.25) & (u >= 0) & (u <= 1) & (t < r), t, r)
    k = np.isfinite(r) & (r < 12.0)
    r = r[k] + (rng.normal(0, 1, k.sum()) * (sigma * np.maximum(r[k], 4.0)) if sigma else 0.0)
    return np.column_stack((r * np.cos(a[k]), r * np.sin(a[k])))


def wall_map(segs, path, sessions=None):
    P = np.concatenate([np.column_stack((np.linspace(x1, x2, 300), np.linspace(y1, y2, 300))) for x1, y1, x2, y2 in segs])
    g = GridMap.build(np.repeat(P, 2, 0), res=0.05, min_hits=2)
    poses = np.array([[i, x, y, 0.0] for i, (x, y) in enumerate((x, y) for x in (-6, -2, 2, 6) for y in (-2, 2))], float)
    ex = {} if sessions is None else {"n_sessions": np.array(sessions)}
    g.save(path, poses=poses, rmax=np.array(12.0), **ex)
    return g


def ekf(x, y, yaw, h=1.1):
    """ekf_at() tuple (NED) of a FLU pose."""
    return (x, -y, -h, 0.0, 0.0, 0.0, 0.0, 0.0, -yaw, h)


class TestSavedMapLock(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.td.name, "hall.npz")
        self.rng = np.random.default_rng(3)

    def tearDown(self):
        self.td.cleanup()

    def auto(self, segs, sessions=None):
        wall_map(segs, self.path, sessions)
        return ps.AutoMap(mode="auto", map_dir=self.td.name)

    def fly(self, am, segs, T, t0=10.0, n=12, start=(0.0, 0.0)):
        """n probe scans of a drone whose EKF frame sits at T in the map, drifting 5 cm per scan."""
        for i in range(n):
            e = (start[0] + 0.05 * i, start[1], 0.0)
            L = rays(segs, ps._se2_mul(T, e), sigma=0.008, rng=self.rng).astype(np.float32)
            am.add_probe(t0 + 0.5 * i, L, ekf(*e))
        return t0 + 0.5 * n

    def held(self, T):
        return lambda e: ps._se2_mul(T, e)

    def test_hall_that_looks_the_same_turned_round_is_not_locked(self):
        am = self.auto(HALL)
        self.fly(am, HALL, (2.0, 1.0, 0.4))
        self.assertFalse(am.run_match()[0], am.info)

    def test_right_place_with_landmarks(self):
        T = (2.0, 1.0, 0.4)
        am = self.auto(HALL + STUBS)
        self.fly(am, HALL + STUBS, T)
        self.assertTrue(am.run_match()[0], am.info)
        x, y, yaw = am.prior_from_hint(ekf(0.0, 0.0, 0.0))
        self.assertLess(math.hypot(x - T[0], y - T[1]), 0.15)
        self.assertLess(abs(yaw - T[2]), 0.05)

    def test_wrong_lock_is_found_and_right_one_confirmed(self):
        segs, T = HALL + STUBS, (2.0, 1.0, 0.4)
        am = self.auto(segs)
        self.fly(am, segs, T)
        self.assertTrue(am.run_match()[0])
        self.assertTrue(am.lock_pending)
        t = self.fly(am, segs, T, t0=30.0)
        self.assertTrue(am.check_due(t))
        wrong = (-T[0], -T[1], ps.wrap_pi(T[2] + math.pi))
        res, r = am.run_check(self.held(wrong))
        self.assertEqual(res, "moved", r)
        self.assertLess(math.hypot(r["pose_now"][0] - ps._se2_mul(T, (0.55, 0, 0))[0],
                                   r["pose_now"][1] - ps._se2_mul(T, (0.55, 0, 0))[1]), 0.15)
        # the same place again: kept, but confirmed only once the drone has moved confirm_move_m
        self.fly(am, segs, T, t0=50.0)
        self.assertEqual(am.run_check(self.held(T))[0], "same")
        self.assertTrue(am.lock_pending)
        self.fly(am, segs, T, t0=70.0, start=(2.0, 0.0))
        self.assertEqual(am.run_check(self.held(T))[0], "same")
        self.assertFalse(am.lock_pending)
        self.assertEqual(am.status_dict()["lock"], "sure")

    def test_small_map_in_use_gives_way_to_the_hall_map_later_in_the_flight(self):
        """Flight #14 (2026-12-23): the hall map did not match at take-off, a 1370-cell map locked 180 deg wrong, and the
        hall map was never tried again although it matched later."""
        segs, T = HALL + STUBS, (2.0, 1.0, 0.4)
        am = self.auto(segs)
        self.fly(am, segs, T)
        ok, g, r = am.run_match()
        self.assertTrue(ok)
        small = os.path.join(self.td.name, "small.npz")
        am._adopt(dict(r, path=small, fuller_paths=[self.path]), g)
        am.checks = 0
        self.assertFalse(am.upgrade_turn(), "first the map in use")
        am.checks = 1
        self.assertTrue(am.upgrade_turn())
        self.fly(am, HALL, T, t0=30.0)  # nothing that tells the two ends apart: stays on the small map
        self.assertFalse(am.run_upgrade()[0])
        self.assertEqual(am.active_map, "small.npz")
        am.checks = 1
        self.fly(am, segs, T, t0=50.0)
        ok, g2, _r = am.run_upgrade()
        self.assertTrue(ok)
        self.assertIsNotNone(g2)
        self.assertEqual(am.active_map, "hall.npz")
        self.assertTrue(am.lock_pending)
        self.assertFalse(am.upgrade_turn(), "nothing fuller is left")
        x, y, _yaw = am.prior_from_hint(ekf(0.0, 0.0, 0.0))
        self.assertLess(math.hypot(x - T[0], y - T[1]), 0.15)

    def test_look_alike_beyond_the_map_loses_to_the_scan_from_take_off(self):
        """Flight #14 run 2 (2026-12-23): 15 m out, past the mapped part, the scans fitted a look-alike 5-14 m back."""
        bay = lambda x: [(x, 3, x, 1.6), (x, 1.6, x + 1.5, 1.6), (x + 1.5, 1.6, x + 1.5, 3), (x + 0.4, -3, x + 0.4, -2)]  # noqa: E731
        walls = [(-6, -3, 22, -3), (-6, 3, 22, 3), (-6, -3, -6, 3), (22, -3, 22, 3)]
        start = [(-3, -3, -3, -0.5), (-4.5, 1, -3.5, 1.8)]
        world = walls + start + bay(5) + bay(15)
        path = os.path.join(self.td.name, "corridor.npz")
        wall_map([(-6, -3, 9, -3), (-6, 3, 9, 3), (-6, -3, -6, 3)] + start + bay(5), path, sessions=3)
        m = GridMap.load(path, precompute_tables=False)
        pyr, anc = bnb_pyramid(m, sigma=0.22, max_depth=4), ps._map_anchors(m)

        def scan(p):
            L = rays(world, p)
            return L[np.hypot(L[:, 0], L[:, 1]) < 5.0]
        home, far = (-2.0, 0.0, 0.0), (15.0, -0.5, 0.0)  # map frame = EKF frame here
        views = [(scan(home), home), (scan((2.0, 0.0, 0.0)), (2.0, 0.0, 0.0))]
        alone = ps._best_place(m, pyr, anc, scan(far), 24)
        self.assertLess(alone["pose"][0], 8.0, "the trap works: this scan alone fits the first bay, 10 m back")
        self.assertGreaterEqual(alone["margin"], ps.MATCH_MIN_MARGIN)
        turned = lambda d: ps._se2_mul((home[0], home[1], math.radians(d)), ps._se2_inv(home))  # noqa: E731
        for held in (None, (0.0, 0.0, 0.0), turned(27), turned(-27)):  # first lock right, or turned at take-off
            r = ps._best_place(m, pyr, anc, scan(far), 24, views=views, ek0=far, held=held)
            right = math.hypot(r["pose"][0] - far[0], r["pose"][1] - far[1]) < 0.5
            self.assertTrue(right or r["margin"] < ps.MATCH_MIN_MARGIN, (held, r["pose"], r["margin"]))
        near = (3.5, 0.3, 0.1)  # inside the map the views must not get in the way
        r = ps._best_place(m, pyr, anc, scan(near), 24, views=views, ek0=near, held=(0.0, 0.0, 0.0))
        self.assertLess(math.hypot(r["pose"][0] - near[0], r["pose"][1] - near[1]), ps.MATCH_AGREE_M)
        self.assertGreaterEqual(r["margin"], ps.MATCH_MIN_MARGIN)

    def one_flight_map(self, segs, home, sessions=1):
        """Saved map whose flight took off at home (map x, y, yaw). The usual rule is switched off: only the take-off rule can lock."""
        g = wall_map(segs, self.path, sessions)
        g.save(self.path, poses=np.array([[0.0] + list(home), [1.0, 2.0, 0.0, 0.0]]), rmax=np.array(12.0), n_sessions=np.array(sessions))
        self.addCleanup(setattr, ps, "MATCH_MIN_SCORE", ps.MATCH_MIN_SCORE)
        ps.MATCH_MIN_SCORE = 9.0
        return ps.AutoMap(mode="auto", map_dir=self.td.name)

    def test_same_take_off_spot_locks_a_one_flight_map_at_any_heading(self):
        segs = HALL + STUBS
        for turn in (0.0, 1.6, -2.8):
            T = (2.4, 0.7, ps.wrap_pi(0.4 + turn))  # 0.5 m beside the taught spot
            am = self.one_flight_map(segs, (2.0, 1.0, 0.4))
            self.fly(am, segs, T, n=12)
            self.assertTrue(am.run_match()[0], (turn, am.info))
            x, y, yaw = am.prior_from_hint(ekf(0.0, 0.0, 0.0))
            self.assertLess(math.hypot(x - T[0], y - T[1]), 0.15)
            self.assertLess(abs(ps.wrap_pi(yaw - T[2])), 0.05)

    def test_take_off_rule_stays_out_elsewhere(self):
        segs, home = HALL + STUBS, (2.0, 1.0, 0.4)
        for T in ((-4.0, 2.0, 0.4), (-5.0, -2.0, 0.4), (5.5, -2.0, 0.4)):  # not (-3, -1): its mirror image is the taught spot
            am = self.one_flight_map(segs, home)
            self.fly(am, segs, T)
            self.assertFalse(am.run_match()[0], "taken off at %s, taught at %s" % (T, home))
        am = self.one_flight_map(segs, home, sessions=5)
        self.fly(am, segs, home)
        self.assertFalse(am.run_match()[0], "a map from several flights has no single take-off spot")
        am = self.one_flight_map(segs, home)
        am.add_probe(1.0, rays(segs, ps._se2_mul(home, (-4.0, 0.0, 0.0))).astype(np.float32), ekf(-4.0, 0.0, 0.0))
        self.fly(am, segs, home, t0=12.0)
        self.assertFalse(am.run_match()[0], "4 m from its own take-off by now")

    def test_take_off_spot_is_forgotten_when_the_position_jumps(self):
        am = self.one_flight_map(HALL + STUBS, (2.0, 1.0, 0.4))
        t = self.fly(am, HALL + STUBS, (2.0, 1.0, 0.4), n=6)
        self.assertEqual(am._start_ek[:2], (0.0, 0.0))
        am.add_probe(t, rays(HALL + STUBS, (2.0, 1.0, 0.4)), ekf(6.0, 0.0, 0.0))
        self.assertIsNone(am._start_ek)
        self.fly(am, HALL + STUBS, (2.0, 1.0, 0.4), t0=t + 0.5, start=(6.0, 0.0))
        self.assertIsNone(am._start_ek)

    def test_views_are_kept_from_different_spots_and_dropped_after_a_landing(self):
        am = ps.AutoMap(mode="auto", map_dir=self.td.name)
        am.status, am.candidates = "searching", ["x"]
        t = 0.0
        for i in range(120):
            t += 0.5
            am.add_probe(t, rays(HALL + STUBS, (i * 0.1 - 6, 0.0, 0.0)), ekf(i * 0.1 - 6, 0.0, 0.0))
        self.assertEqual(len(am._views), ps.MATCH_VIEWS)
        self.assertLess(am._views[0][1][0], -5.0, "the take-off view stays")
        xs = [v[1][0] for v in am._views]
        self.assertGreaterEqual(min(abs(a - b) for a in xs for b in xs if a != b), ps.MATCH_VIEW_GAP_M - 1e-6)
        am._probes = []  # a search has just used them
        am.add_probe(t + 30.0, rays(HALL + STUBS, (0, 0, 0)), ekf(0, 0, 0))
        self.assertEqual(am._views, [])

    def test_confirmed_lock_moves_only_when_two_checks_agree(self):
        segs, T = HALL + STUBS, (2.0, 1.0, 0.4)
        am = self.auto(segs)
        self.fly(am, segs, T)
        am.run_match()
        am.lock_pending = False
        off = (T[0] + 1.6, T[1], T[2])
        self.fly(am, segs, T, t0=30.0)
        self.assertEqual(am.run_check(self.held(off))[0], "none")
        self.fly(am, segs, T, t0=50.0)
        self.assertEqual(am.run_check(self.held(off))[0], "moved")

    def _novel(self, am, g):
        am.extend_period_s, am.extend_min_scans, am.extend_min_novel_pts = 0.5, 5, 20
        L = rays(HALL + STUBS + [(-2, 1, 0, 1)], (0, 0, 0))
        return any([am.record_fix(100 + 0.3 * i, L, (0, 0, 0), (0, 0, 0), "ok", 3, 0.9, 0.1, 1.0, g) for i in range(20)])

    def test_map_is_not_written_before_confirmation_nor_when_built_offline(self):
        for sessions, frozen in ((None, False), (1, False), (12, True)):
            am = self.auto(HALL + STUBS, sessions)
            self.fly(am, HALL + STUBS, (0.0, 0.0, 0.0))
            ok, g, _ = am.run_match()
            self.assertTrue(ok, am.info)
            self.assertEqual(am.frozen, frozen, sessions)
            self.assertFalse(self._novel(am, g))
            am.lock_pending = False
            self.assertEqual(self._novel(am, g), not frozen, sessions)


class TestRangeNoise(unittest.TestCase):
    def test_inliers_follow_the_lidar_noise(self):
        g = GridMap.build(np.repeat(np.column_stack((np.full(400, 11.0), np.linspace(-5, 5, 400))), 2, 0), res=0.05, min_hits=2)
        y = np.linspace(-2, 2, 60)
        far = np.column_stack((np.full(60, 11.0 - 0.18), y))    # 1.4 sigma at 11 m
        self.assertGreater(ps._range_aware_inliers(g, far, {"pose": (0, 0, 0), "inl": 0.0})["inl"], 0.95)
        near = np.column_stack((np.full(60, 3.0 - 0.18), y * 0.5))  # the same 0.18 m seen from 3 m is a miss
        self.assertEqual(ps._range_aware_inliers(g, near, {"pose": (8.0, 0, 0), "inl": 0.0})["inl"], 0.0)
        self.assertIsNone(ps._range_aware_inliers(g, near, None))
        self.assertEqual(ps._range_aware_inliers(g, near + 1e3, {"pose": (0, 0, 0), "inl": 0.2})["inl"], 0.2)


class TestHallMapBuild(unittest.TestCase):
    """Three made-up flights with a drifting EKF in the same hall, each started from a track 0.2-0.3 m off."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        segs = HALL + STUBS
        P, E, X, T, S, pts, kid, true = [], [], [], [], [], [], [], []
        for f in range(3):
            off = np.array([0.25 * math.cos(2 * f), 0.25 * math.sin(2 * f), 0.03 * (f - 1)])
            e = np.zeros(3)
            for i in range(60):
                p = np.array([4 * math.sin(0.1 * i + f), 2 * math.cos(0.07 * i + f), 0.02 * i])
                if i:
                    d = ps._se2_mul(ps._se2_inv(tuple(q)), tuple(p))
                    e = np.array(ps._se2_mul(tuple(e), (d[0] * 1.02 + 0.004, d[1] + 0.003, d[2] + 0.0005)))
                q = p
                L = rays(segs, p, n=120, sigma=0.012, rng=rng)
                if f == 0:  # the pilot stands still in flight 0 only
                    b = ps._se2_mul(ps._se2_inv(tuple(p)), (-6.5, 2.0, 0.0))
                    L = np.concatenate([L, np.array(b[:2]) + rng.normal(0, 0.1, (6, 2))])
                k = len(P)
                P.append(p + off), E.append(e), X.append(p + off), T.append(100 * f + 0.5 * i), S.append(f), true.append(p)
                pts.append(L), kid.append(np.full(len(L), k))
        P, E, X, T, S, cls.true = (np.array(v, float) for v in (P, E, X, T, S, true))
        z = dict(pose=P, ekf=E, t=T, sess=S.astype(int), names=np.array(["a", "b", "c"]), bags=np.array(["", "", ""]),
                 pts=np.concatenate(pts), kid=np.concatenate(kid), ref=X, ref_good=np.ones(len(P), bool))
        cls.before = hb.sharpness(z).mean()
        cls.z = hb.adjust(z, iters=30, gate0=0.6)

    def test_flights_agree_after_the_adjustment(self):
        self.assertGreater(hb.sharpness(self.z).mean(), self.before + 0.1)
        # the frame is free: compare the flights with each other through the best rigid fit
        a, b = self.z["pose"][:, :2], self.true[:, :2]
        ca, cb = a.mean(0), b.mean(0)
        U, _, V = np.linalg.svd((a - ca).T @ (b - cb))
        R = (U @ np.diag([1, np.linalg.det(U @ V)]) @ V).T
        err = np.hypot(*((a - ca) @ R.T + cb - b).T)
        self.assertLess(np.median(err), 0.06)
        self.assertLess(err.max(), 0.20)

    def test_person_in_one_flight_is_not_in_the_map(self):
        g, poses, n = hb.build(self.z, min_kf=4, solid=0.55)
        self.assertEqual((n, len(poses)), (3, 180))
        c = np.array(ps._se2_mul(tuple(self.z["pose"][0]), ps._se2_mul(ps._se2_inv(tuple(self.true[0])), (-6.5, 2.0, 0)))[:2])
        P = ps._extract_grid_occ_points(g)
        self.assertGreater(np.hypot(*(P - c).T).min(), 0.5)
        self.assertGreater(len(P), 400)
        self.assertLess(hb.thickness(g)[0], 0.25)


class TestNoSilentExit(unittest.TestCase):
    def test_os_exit_cannot_end_the_run(self):
        if "pytest" not in sys.modules:
            self.skipTest("guard lives in conftest.py")
        with self.assertRaises(AssertionError):
            os._exit(0)


if __name__ == "__main__":
    unittest.main()
