#!/usr/bin/env python3
"""Tests of vio_offline.py (offline OpenVINS runs scored against the lidar track) that need no recording."""
import math
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vio_offline as vo  # noqa: E402


class TestVioOffline(unittest.TestCase):
    def test_flight_config(self):
        with tempfile.TemporaryDirectory() as td:
            s = open(vo.make_config(td, ["max_slam=40"])).read()
            for line in ("gravity_mag: 9.81", 'histogram_method: "NONE"', "zupt_only_at_beginning: true", "max_slam: 40",
                         "fi_max_cond_number: 1000000", "fi_max_baseline: 1000"):
                self.assertIn("\n" + line, s)
            self.assertTrue(os.path.exists(os.path.join(td, "kalibr_imucam_chain.yaml")))
            with self.assertRaises(SystemExit):
                vo.make_config(td, ["no_such_key=1"])

    def test_timeshift(self):
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "kalibr_imucam_chain.yaml")
            vo.make_config(td)
            self.assertEqual(open(f).read().count("timeshift_cam_imu: 0.0098"), 2)
            vo.make_config(td, timeshift=0.02)
            self.assertEqual(open(f).read().count("timeshift_cam_imu: 0.02000"), 2)

    def test_cdr_image(self):
        im = np.arange(12, dtype=np.uint8).reshape(3, 4)
        fid = b"cam\0"
        b = b"\0\1\0\0" + struct.pack("<iII", 7, 500000000, len(fid)) + fid + struct.pack("<III", 3, 4, 6) + b"mono8\0" + b"\0"
        b += b"\0" * (-(len(b) - 4) % 4) + struct.pack("<II", 4, 12) + im.tobytes()
        t, got = vo.image_of(b)
        self.assertEqual(t, 7.5)
        np.testing.assert_array_equal(got, im)

    def test_darken_keeps_the_measured_noise(self):
        rng = np.random.default_rng(1)
        s = 60.0 + np.sqrt(1.0 + 0.2 * 60.0) * rng.standard_normal((400, 400), np.float32)
        d = vo.darken(s, 0.4, rng).astype(float)
        self.assertAlmostEqual(d.mean(), 17 + 24.0, delta=0.1)
        self.assertAlmostEqual(d.std(), math.sqrt(1.0 + 0.2 * 24.0), delta=0.15)

    def test_untone_gives_back_the_brightness(self):
        s = np.linspace(0, 80, 5000).reshape(50, 100)
        tone = np.rint(np.log1p(8 * s / 30.0) / math.log1p(128.0) * 255)
        out = vo.untone(tone.astype(np.uint8), 17 + float(np.median(s)))
        self.assertLess(np.abs(out - s).max(), 1.5)

    def test_score_sees_a_scale_error_and_ignores_the_frame(self):
        t = np.arange(0, 40, 0.5)
        P = np.column_stack((3 * np.sin(0.2 * t), 2 * np.cos(0.2 * t), 0.1 * t))
        with tempfile.TemporaryDirectory() as td:
            tr, csv = os.path.join(td, "t.npz"), os.path.join(td, "v.csv")
            np.savez(tr, t=t, pose=P, good=np.ones(len(t), bool))
            tv = np.arange(0, 40, 1 / 15.0)
            for k in (1.0, 1.1):
                a = 0.7  # VIO starts in a frame of its own
                x, y, yw = 3 * k * np.sin(0.2 * tv), 2 * k * np.cos(0.2 * tv), 0.1 * tv + a
                xr, yr = math.cos(a) * x - math.sin(a) * y + 5, math.sin(a) * x + math.cos(a) * y - 2
                z = 0 * tv
                head = "t,x,y,z,qx,qy,qz,qw"
                np.savetxt(csv, np.column_stack((tv, xr, yr, z, z, z, np.sin(yw / 2), np.cos(yw / 2))), delimiter=",",
                           header=head, comments="")
                r = vo.score(tr, csv)
                if k == 1.0:
                    self.assertLess(r[5.0][0][1], 0.02)
                    self.assertLess(r[5.0][1], 0.01)
                else:
                    self.assertAlmostEqual(r[5.0][0][0], 0.1 * np.median(np.hypot(*(P[10:, :2] - P[:-10, :2]).T)), delta=0.02)


if __name__ == "__main__":
    unittest.main()
