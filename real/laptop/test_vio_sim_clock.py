"""Run with python3 -m unittest real.laptop.test_vio_sim_clock, no ROS needed."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from vio_px4 import sim_offset_us  # noqa: E402


class SimClockTest(unittest.TestCase):
    def test_stalled_clock_and_delayed_dds(self):
        offsets = []
        self.assertIsNone(sim_offset_us(offsets, 100, 0))
        self.assertEqual(offsets, [])
        for i in range(100):
            # One stale /clock tick and some delayed attitude samples.
            delay = 252000 if i == 3 else (-30000 if i % 5 == 0 else 4000)
            offset = sim_offset_us(offsets, (i + 1) * 1000000 + delay, i + 1)
            self.assertEqual(offset, None if i < 19 else 4000)
        self.assertEqual(sim_offset_us(offsets, 200000000, 101), 4000)
        self.assertEqual(len(offsets), 100)
