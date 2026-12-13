"""Run with python3 -m unittest scripts.test_log67_supervisor_score."""
import unittest

import numpy as np

from scripts.log67_supervisor_score import summarize, worst_gap


class CoverageTest(unittest.TestCase):
    def test_excludes_preflight_and_captures_silence_at_both_ends(self):
        rows = [dict(t=t, source=source, vio_q=quality) for t, source, quality in
                [(0, "none", -1), (1, "lidar", 0), (2, "holdover", 1),
                 (3, "vio", 50), (4, "none", 0), (5, "vio", 100)]]
        counts, good, n, gap = summarize(rows, np.array([0, 3.5, 4, 5]), 1, 5)
        self.assertEqual(counts, {"lidar": 1, "holdover": 1, "vio": 1, "none": 1})
        self.assertEqual((good, n, gap), (25, 2, 2.5))
        self.assertEqual(summarize(rows, np.array([1, 1.25]), 1, 5)[3], 3.75)

    def test_excludes_ground_interval(self):
        stamps = np.array([2, 3, 102, 105])
        self.assertEqual(worst_gap(stamps, [1, 100], [4, 106]), (3, 102, 105))
        self.assertEqual(worst_gap(stamps, [6], [10]), (4, 6, 10))

    def test_no_xy_messages_and_missing_ticks(self):
        rows = [dict(t=1, source="none", vio_q=-1)]
        self.assertEqual(summarize(rows, np.array([]), 1, 10)[1:], (0, 0, 9))
        with self.assertRaises(ValueError):
            summarize(rows, np.array([]), 3, 10)
