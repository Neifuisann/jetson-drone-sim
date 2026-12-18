"""Run from the repo with python3 -m unittest real.laptop.test_xy_fusion."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from xy_fusion import ShadowXY
from pos_supervisor import PositionSupervisor

IDENTITY = ((1, 0), (0, 1))


def fix(t, x, y=0., normal=None):
    return dict(t=t, x=x, y=y, inl=.9, rank=3 if normal is None else 2, u_ned=normal)


class ShadowTest(unittest.TestCase):
    def setUp(self):
        self.s = ShadowXY()
        for i in range(51):
            t = i / 50.
            self.s.position(t+.01, t, t, 0., 0)

    def test_delayed_observations(self):
        self.s.vio(.9, .72, (10., 0.), IDENTITY, 1, 100)
        self.s.vio(1., .82, (10.1, 0.), IDENTITY, 1, 100)
        self.s.lidar(1., fix(.65, .65))
        self.assertAlmostEqual(self.s.estimate(1.)[0], 1.)
        self.assertAlmostEqual(self.s.at(.71)[0], .71)

    def test_vio_after_newer_fix(self):
        self.s.lidar(.9, fix(.75, .75))
        for t in (.5, .7, .9):
            self.s.vio(1., t, (1.2*t, 0.), IDENTITY, 1, 100)
        self.assertAlmostEqual(self.s.dx, .03)
        self.assertEqual(len(self.s.row(1.).split(",")), len(self.s.HEADER.split(",")))

    def test_rewind_increment(self):
        self.s.vio(.9, .6, (0., 0.), IDENTITY, 1, 100)
        self.s.vio(1., .8, (.24, 0.), IDENTITY, 1, 100)
        self.s.lidar(1., fix(.7, .72))
        self.assertAlmostEqual(self.s.dx, .04)

    def test_corridor_and_duplicates(self):
        self.s.lidar(1., fix(.8, 20., .2, (0., 1.)))
        self.assertEqual(self.s.dx, 0.)
        self.assertGreater(self.s.dy, 0.)
        self.assertLessEqual(self.s.dy, .075)
        self.s.lidar(1., fix(.8, 5.))
        self.s.lidar(1., fix(.9, float("nan")))
        self.s.lidar(1., fix(.95, 1., 2., (0., 0.)))
        self.assertEqual(self.s.fixes, 1)

    def test_restart_and_clock_domain(self):
        self.s.vio(.9, .7, (0., 0.), IDENTITY, 1, 100)
        self.s.vio(1., .8, (5., 0.), IDENTITY, 2, 100)
        self.s.vio(1., .9, (5.1, 0.), IDENTITY, 2, 100)
        self.assertEqual(self.s.vio_steps, 1)
        self.assertAlmostEqual(self.s.dx, 0.)
        self.s.position(1.02, 999., 3., 0., 1)
        self.s.position(1.02, .99, 3., 0., 1)
        self.assertEqual(self.s.skipped, 2)
        self.s.position(1.03, 1.02, 3., 0., 1)
        self.assertIsNone(self.s.estimate(1.03))
        self.assertIsNone(self.s.at(.9))

    def test_expire_and_relock(self):
        self.s.lidar(1., fix(.1, .1))
        self.assertEqual(self.s.fixes, 1)
        for i in range(51, 151):
            t = i / 50.
            self.s.position(t, t, t, 0., 0)
        self.assertIsNone(self.s.estimate(3.))
        self.s.lidar(3., fix(1., 3.))
        self.assertIsNone(self.s.estimate(3.))
        self.s.lidar(3., fix(2.8, 4.7))
        self.assertLessEqual(self.s.dx, .075)
        self.assertGreater(self.s.dx, 0.)

    def test_upstream_two_scan_gate(self):
        sup = PositionSupervisor()
        sup.on_ekf_att(0., (1., 0., 0., 0.))
        sup.map_to_ekf = (0., 0., 0.)
        sup.lidar_lost = True
        for t, status in ((.6, "relock_wait"), (.8, "relock")):
            sup.on_ekf_lpos(t, t, 0., -1., 1., 0., 0.)
            self.assertEqual(sup.on_lidar_fix(t, (t+1.9, 0., 0.), 3, .9, 60, now=1.), status)
            if status == "relock_wait":
                self.assertIsNone(sup.lidar_fix)
        self.s.lidar(1., sup.lidar_fix)
        self.assertEqual(self.s.fixes, 1)
        self.assertAlmostEqual(self.s.dx, .075)
