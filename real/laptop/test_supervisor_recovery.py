"""Offline PositionSupervisor regressions: python3 -m unittest real.laptop.test_supervisor_recovery

Use measured residuals and scan order, not full flights. Synthetic EKF motion
(0.25 m/s north) separates motion from changes in published XY minus EKF XY.
No ROS, bags, FC or scan matcher; tests begin at the supervisor's input callbacks.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import PositionSupervisor


def frame(s, t, residual=(0., 0.), quality=100):
    """Feed fresh EKF and prealigned VIO, returning the EKF north coordinate."""
    x = .25 * t
    s.on_ekf_att(t, (1., 0., 0., 0.))
    s.on_ekf_lpos(t, x, 0., -1., .25, 0., 0.)
    s.on_vio_pose(t, (x + residual[0], residual[1], -1.), (0., 0., 0., 1.),
                  None, t, prealigned_ned=True, ext_quality=quality)
    return x


def innovation(out):
    return np.subtract(out["pos"][:2], out["ekf_xy"])


class RecoveryTest(unittest.TestCase):
    def mapped(self, **options):
        s = PositionSupervisor(**options)
        for t, status in ((0., "init_wait"), (.2, "init")):
            x = frame(s, t)
            self.assertEqual(s.on_lidar_fix(t, (x, 0., 0.), 3, .9, 40), status)
            out = s.step(t)
        self.assertEqual(out["source"], "lidar")
        return s

    def test_live_handoff(self):
        # 2026-12-12 pos_supervisor_{113022,125944}.csv (145,146):
        # VIO row t, dt to lidar, pub-EKF before, ref-EKF after, observed
        # norm of innovation change (m). Upper bounds, NOT desired jumps.
        cases = [
            (1797075176.655, .118, (-.0875, .0099), (.1338, .0066), .08691),
            (1797075179.780, .077, (-.0135, -.1431), (-.0017, .0462), .14250),
            (1797075384.153, .104, (-.0927, -.0147), (1.4006, 1.2286), .07943),
            (1797080523.552, .122, (-.1072, .0623), (.1116, -.0352), .12100),
            (1797080567.868, .100, (.1190, .0011), (-.3600, .0004), .11900),
            ("same side", .1, (.08, .05), (.16, .10), 0.),
            ("orthogonal", .1, (.10, 0.), (0., .12), 0.),
        ]
        for label, dt, old, target, limit in cases:
            with self.subTest(case=label):
                s = self.mapped()
                # Let lidar expire, then ramp VIO to its recorded residual
                # slowly enough to stay inside the ordinary slew limit.
                for i in range(3, 33):
                    t = i / 10.
                    x = frame(s, t, np.multiply(old, max(0, i - 12) / 20.))
                    if i == 32:
                        pose = (x + target[0], -target[1], 0.)  # FLU map
                        self.assertEqual(s.on_lidar_fix(t, pose, 3, .9, 40), "relock_wait")
                    before = s.step(t)
                self.assertEqual(before["source"], "vio")
                np.testing.assert_allclose(innovation(before), old, atol=1e-8)
                t += dt
                x = frame(s, t, old)
                pose = (x + target[0], -target[1], 0.)
                self.assertEqual(s.on_lidar_fix(t, pose, 3, .9, 40), "relock")
                after = s.step(t)
                self.assertEqual(after["source"], "lidar")
                self.assertGreater(after["stamp"], before["stamp"])
                self.assertEqual(after["reset_counter"], 0)
                delta = np.linalg.norm(innovation(after) - innovation(before))
                # Two rounded 0.1 mm CSV differences; controls must be seamless.
                self.assertLessEqual(delta, limit + (.0002 if limit else 1e-8))
                # Suppressing all correction must not pass the continuity check.
                frame(s, t + .1, old)
                follow = s.step(t + .1)
                self.assertEqual(follow["source"], "lidar")
                self.assertLess(np.linalg.norm(innovation(follow) - target),
                                np.linalg.norm(innovation(after) - target))
                self.assertLessEqual(np.linalg.norm(innovation(follow) - innovation(after)),
                                     .1 * s.v_nudge_max + 1e-8)

    def test_relock_with_rejected_scans(self):
        # Flight 147 pos_lidar_20261212_125944.csv, t_scan 1797080660.535
        # through 1797080661.526. Map residuals = pose - prior_ekf in FLU.
        # Contrast the five actual intervening rejections with shorter runs.
        for count, result in ((0, "relock"), (4, "relock"), (5, "relock_wait")):
            with self.subTest(rejected=count):
                s = self.mapped()
                x = frame(s, 3.)
                pose = (x + 1.1140, .7090, -.0412)
                self.assertEqual(s.on_lidar_fix(3., pose, 3, .743, 30), "relock_wait")
                for dt in (.164, .330, .491, .663, .821)[:count]:
                    t = 3. + dt
                    x = frame(s, t)
                    if dt == .491:  # only 23 matched points
                        status = s.on_lidar_fix(t, (x + .9660, .7322, -.0634), 3, .6, 23)
                    else:
                        status = s.on_lidar_fix(t, None, 0, 0., 0)
                    self.assertEqual(status, "bad_fix")
                x = frame(s, 3.991)
                pose = (x + .9757, .6995, -.0234)
                self.assertEqual(s.on_lidar_fix(3.991, pose, 3, .684, 29), result)
                self.assertEqual(s.step(3.991)["source"], "lidar" if result == "relock" else "vio")

    def test_inconsistent_relock(self):
        # Keep VIO fresh even when the next candidate arrives too late.
        for ticks, dx, yaw in ((15, 0., 0.), (2, .16, 0.), (2, 0., math.radians(3.))):
            with self.subTest(ticks=ticks, dx=dx, yaw=yaw):
                s = self.mapped()
                for i in range(3, 31 + ticks):
                    t = i / 10.
                    x = frame(s, t)
                    if i in (30, 30 + ticks):
                        pose = (x, 0., 0.) if i == 30 else (x + dx, 0., yaw)
                        self.assertEqual(s.on_lidar_fix(t, pose, 3, .9, 40), "relock_wait")
                    out = s.step(t)
                    if i >= 30:
                        self.assertEqual(out["source"], "vio")

    def test_lidar_expiry(self):
        for stale, source in ((.5, "vio"), (.9, "lidar")):
            with self.subTest(lidar_stale_s=stale):
                s = self.mapped(lidar_stale_s=stale)
                for i in range(3, 13):
                    t = i / 10.
                    frame(s, t)
                    out = s.step(t)
                    if i == 10:  # 0.8 s after last fix
                        self.assertEqual(out["source"], source)
                self.assertEqual(out["source"], "vio")
                np.testing.assert_allclose(innovation(out), 0., atol=1e-8)

    def test_vio_quality_recovery(self):
        # Drift by 0.6 m while quality is low. Require 0.5 s of good
        # samples before recovery, with no drift carried into the first fix.
        s = PositionSupervisor()
        for i in range(24):
            t = i / 10.
            low = 7 <= i < 15
            offset = min(.60, max(0, i - 6) * .075)
            frame(s, t, (offset, 0.), 10 if low else 100)
            out = s.step(t)
            if i >= 6:
                self.assertEqual(out["source"], "holdover" if 7 <= i < 20 else "vio")
                np.testing.assert_allclose(innovation(out), 0., atol=1e-8)
