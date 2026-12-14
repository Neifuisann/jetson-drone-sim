"""Run with python3 -m unittest scripts.test_log67_supervisor_score."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.log67_supervisor_score import receipt_report, summarize, worst_gap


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

    @patch("scripts.log67_supervisor_score.ULog")
    def test_boot_window_scores_disarmed_silence_and_velocity_only(self, ulog):
        ulog.return_value.start_timestamp = 1_000_000
        ulog.return_value.last_timestamp = 11_000_000
        data = {
            "vehicle_visual_odometry": {
                "timestamp": np.array([1, 3, 5, 7, 11]) * 1_000_000,
                "position[0]": np.array([0, 0, np.nan, np.nan, 0]),
                "position[1]": np.zeros(5),
                "velocity[0]": np.zeros(5),
                "velocity[1]": np.array([0, 0, 0, np.nan, 0]),
            },
            "obstacle_distance": {"timestamp": np.array([1, 4, 6, 11]) * 1_000_000},
        }
        ulog.return_value.get_dataset.side_effect = lambda name: SimpleNamespace(data=data[name])
        out = StringIO()
        with redirect_stdout(out):
            receipt_report(Path("bench.ulg"), [2, 10])
        ulog.assert_called_once_with("bench.ulg")
        self.assertIn("max window XY gap 7.000s (3.000 to 10.000s boot)", out.getvalue())
        self.assertIn("2 EV messages without XY during gap, 1 with finite XY velocity", out.getvalue())
        self.assertIn("max obstacle message gap 4.000s", out.getvalue())
        with self.assertRaisesRegex(ValueError, "inside the ULog"):
            receipt_report(Path("bench.ulg"), [2, 12])
