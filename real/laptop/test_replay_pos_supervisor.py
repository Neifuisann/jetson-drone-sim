"""Offline regressions: python3 -m unittest real.laptop.test_replay_pos_supervisor"""
import math
import unittest

import numpy as np

from real.laptop.replay_pos_supervisor import format_raw_vio, raw_vio_stats


def score(x, y=None, quality=None, times=None, reference=None):
    n = len(x)
    vo = {
        "timestamp": np.arange(n) * 100000 if times is None else np.array(times, dtype=np.uint64),
        "position[0]": np.array(x, float),
        "position[1]": np.zeros(n) if y is None else np.array(y, float),
        "quality": np.full(n, 100) if quality is None else np.array(quality),
    }
    lp = {"timestamp": np.arange(n) * 100000, "x": np.zeros(n), "y": np.zeros(n)}
    if reference is not None:
        lp["x"] = np.array(reference, float)
    return raw_vio_stats(vo, lp)


class ReplayScores(unittest.TestCase):
    def test_velocity_only_rows_break_pairs(self):
        r = score([0, 3, np.nan, 90, 96], [0, 4, np.nan, 0, 0], quality=[50, 100, 100, 49, 49])
        self.assertEqual((r["raw_n"], r["raw_xy"], r["raw_q50"], r["raw_pairs"]), (5, 4, 2, 2))
        self.assertEqual(r["raw_max_step"], 6.)
        self.assertAlmostEqual(r["raw_max_spd"], 60.)
        self.assertEqual(r["raw_max_innov_q50"], 5.)
        self.assertIn("finite_xy=4 (q>=50: 2)", format_raw_vio(r))

    def test_partial_positions_and_missing_reference(self):
        r = score([0, 1, 2, np.inf, 4], [0, np.nan, 0, 0, 0], reference=[0, 0, 0, 0, np.nan])
        self.assertEqual((r["raw_xy"], r["raw_innov_n"], r["raw_pairs"]), (3, 2, 0))
        self.assertEqual(r["raw_max_innov_q50"], 2.)
        self.assertTrue(math.isnan(r["raw_max_step"]))
        self.assertTrue(math.isnan(r["raw_max_spd"]))

    def test_timestamp_gaps_duplicates_and_reversals(self):
        r = score([0, 1, 100, 200, 300], times=[0, 350000, 700001, 700001, 699999])
        self.assertEqual(r["raw_pairs"], 1)
        self.assertEqual(r["raw_max_step"], 1.)
        self.assertAlmostEqual(r["raw_max_spd"], 1. / .35)

    def test_zero_motion_not_missing_but_no_eligible_innovation(self):
        for r in (score([1, 1], quality=[49, 0]), score([1, 1], reference=[np.nan, np.inf])):
            self.assertEqual(r["raw_max_step"], 0.)
            self.assertEqual(r["raw_max_spd"], 0.)
            self.assertTrue(math.isnan(r["raw_max_innov_q50"]))
            self.assertIn("max_step=0.000m", format_raw_vio(r))
            self.assertIn("max_innov(q>=50,n=0)=n/a", format_raw_vio(r))

    def test_absent_empty_or_velocity_only(self):
        for r in (raw_vio_stats(None, None), score([]), score([np.nan, np.nan])):
            self.assertEqual((r["raw_xy"], r["raw_q50"], r["raw_pairs"]), (0, 0, 0))
            self.assertEqual(format_raw_vio(r).count("n/a"), 3)

    def test_single_finite_sample_has_innovation_only(self):
        r = score([3], [4])
        self.assertEqual(r["raw_max_innov_q50"], 5.)
        self.assertEqual(format_raw_vio(r).count("n/a"), 2)
