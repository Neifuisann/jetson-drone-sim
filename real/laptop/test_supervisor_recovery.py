"""Offline PositionSupervisor regressions: python3 -m unittest real.laptop.test_supervisor_recovery

Use measured residuals and scan order, not full flights. Synthetic EKF motion
(0.25 m/s north) separates motion from changes in published XY minus EKF XY.
No ROS, bags, FC or scan matcher; tests begin at the supervisor's input callbacks.
"""
import math
import unittest

import numpy as np

from real.laptop.handoff_study import (
    CONTROLS, MODES, RECORDED, STRESS, PositionSupervisor, frame, innovation, replay,
)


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
        for case in RECORDED + CONTROLS:
            with self.subTest(case=case.label):
                dt, old, target, limit = case.dt, case.old, case.target, case.observed
                # Match the 2026-12-12 flight 147 expiry window (0.9 s, no drop grace) before the i=12..32 VIO ramp.
                s = self.mapped(lidar_stale_s=0.9, lidar_drop_grace_s=0.0)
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

    def test_vio_takeover_keeps_lidar_heading(self):
        # Flight #15 (sess 20261223_164353): after a lidar relock the EKF heading was still 16 deg off. VIO was aligned to the EKF
        # heading at takeover, then judged against the lidar heading, rejected ("ydrift"), and taken again: a 2.6 s loop.
        def run(off_deg, vio_turns=False):
            s = PositionSupervisor()
            sources, rejected, steps, prev = [], 0, [], None
            for i in range(1200):
                t = i * .02
                s.on_ekf_att(t, (1., 0., 0., 0.))
                s.on_ekf_gyro(t, 0., 0.)
                s.on_ekf_lpos(t, 0., 0., -1.2, 0., 0., 0.)
                if i % 5 == 0 and t < 6.:
                    s.on_lidar_fix(t, (0., 0., -math.radians(off_deg) if t >= 3. else 0.), 3, .9, 40)
                if i % 2 == 0:
                    a = math.radians(20. * (t - 10.)) if vio_turns and t > 10. else 0.
                    s.on_vio_pose(t, (0., 0., -1.2), (0., 0., math.sin(a / 2), math.cos(a / 2)), None, t,
                                  prealigned_ned=True, ext_quality=100)
                    rejected += s.vio_state["why"].startswith(("ydrift ", "yramp "))
                if i % 5 == 0:
                    out = s.step(t)
                    if t > 6.:
                        sources.append(out["source"])
                        if prev is not None:
                            steps.append(abs(math.remainder(out["pub_yaw"] - prev, 2 * math.pi)))
                        prev = out["pub_yaw"]
            return sources, rejected, max(steps)

        for off in (-16., 0., 10., 16.):
            with self.subTest(off=off):
                sources, rejected, step = run(off)
                self.assertEqual(rejected, 0)
                self.assertNotIn("holdover", sources)
                self.assertEqual(sources[-1], "vio")
                self.assertLess(math.degrees(step), .5)  # the offset is slewed out, never stepped
        # VIO that really turns away from the gyro must still be thrown out.
        self.assertGreater(run(10., vio_turns=True)[1], 0)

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
                s = self.mapped(lidar_stale_s=stale, lidar_drop_grace_s=0.0)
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


class HandoffStudyTest(unittest.TestCase):
    def test_reconstruct_observed_projection_and_bound_alternatives(self):
        for case in RECORDED + CONTROLS:
            with self.subTest(case=case.label):
                base, carry, bounded = (replay(case, m) for m in MODES)
                self.assertLessEqual(base["first_m"], case.observed + .0002)
                self.assertAlmostEqual(carry["first_m"], 0.)
                self.assertLessEqual(bounded["first_m"], PositionSupervisor().v_nudge_max * case.dt + 1e-8)
                self.assertLessEqual(bounded["first_m"], base["first_m"] + 1e-8)
                for row in (base, carry, bounded):
                    self.assertIsNotNone(row["t_cap_s"])
                    self.assertAlmostEqual(row["gap_m"], np.linalg.norm(np.subtract(case.old, case.target)))
                    self.assertGreaterEqual(row["peak_m"], row["first_m"])

    def test_cap_does_not_hide_raw_error(self):
        for mode in MODES:
            r = replay(RECORDED[2], mode)
            self.assertIsNone(r["t_raw_s"])
            self.assertIsNotNone(r["t_cap_s"])
            self.assertGreater(r["end_raw_m"], 1.6)
            self.assertGreater(r["raw_m_s"], 6.4)

    def test_dropouts_and_false_fixes(self):
        for mode in MODES:
            rows = {c.label: replay(c, mode) for c in STRESS}
            self.assertGreater(rows["dropout"]["off_lidar_s"], 0.)
            self.assertGreater(rows["dropout"]["t_raw_s"], rows["opposite"]["t_raw_s"])
            self.assertIsNone(rows["no return"]["t_raw_s"])
            self.assertIsNone(rows["no return"]["t_cap_s"])
            self.assertAlmostEqual(rows["zero"]["first_m"], 0.)
            self.assertLess(rows["false pair"]["oracle_m_s"], rows["false lock"]["oracle_m_s"])
            self.assertAlmostEqual(rows["false lock"]["end_raw_m"], 0.)
            self.assertAlmostEqual(rows["false lock"]["oracle_peak_m"], .30)
