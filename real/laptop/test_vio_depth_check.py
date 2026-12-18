"""Bench monitor tests without a camera or running ROS graph."""
import base64
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from vio_depth_check import Stream, coverage


class BenchMetrics(unittest.TestCase):
    def test_separates_holes_wrong_distance_and_clipping(self):
        pixels = bytes([80, 0, 255, 40] + [80] * 4796)
        frame = dict(depth_w=80, depth_h=60, depth_img=base64.b64encode(pixels))
        self.assertEqual(coverage(frame, [0, 0, 4, 1], 2, .15), (25, 25))
        self.assertEqual(coverage(frame, [1, 1, 80, 60], 2, .15), (100, 0))
        with self.assertRaises(ValueError):
            coverage(frame, [0, 0, 81, 60], 2, .15)

    def test_stale_samples_do_not_hide_silence(self):
        stream = Stream()
        self.assertEqual(stream.report(5)["max_silence_ms"], 5000)
        self.assertIsNone(stream.report(5)["age_p95_ms"])
        self.assertTrue(stream.add(1, 10, 10.1))
        self.assertTrue(stream.add(2, 11, 11.1))
        for stamp in (11, 10, 0, float("nan")):
            self.assertFalse(stream.add(4, stamp, 13))
        self.assertEqual(stream.report(5), dict(samples=2, hz=.4, max_silence_ms=3000,
                                                age_p95_ms=100, invalid_or_repeated=4))
