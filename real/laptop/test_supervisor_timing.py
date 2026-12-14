"""Run offline: python3 -m unittest real.laptop.test_supervisor_timing"""
import csv
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import SupervisorTiming


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.log = io.StringIO()
        self.trace = SupervisorTiming(clock=lambda: self.now)
        self.trace.writer = self.log

    def at(self, seconds, event, ros=None):
        self.now = seconds
        self.trace.mark(event, ros)

    def tick(self, start, event="published", work=.005, ros=1.0):
        self.at(start, "tick")
        self.at(start + work, event, ros)

    def rows(self):
        return list(csv.DictReader(io.StringIO(self.trace.HEADER + self.log.getvalue())))

    def test_cadence_ignores_ros_time_jump(self):
        self.tick(0., ros=100.)
        self.tick(.1, ros=50.)
        first, second = self.rows()
        self.assertEqual(first["pub_dt_ms"], "")
        self.assertEqual(float(second["tick_dt_ms"]), 100.)
        self.assertEqual(float(second["pub_dt_ms"]), 100.)
        self.assertEqual(float(second["pub_build_overlap_ms"]), 0.)

    def test_pause_across_entire_build_does_not_count_save(self):
        self.tick(1.)
        self.at(1.035, "map_request", ros=22.)
        self.at(1.05, "map_start")
        self.at(2.65, "map_built")
        self.at(2.80, "map_saved")
        self.tick(2.8155)
        rows = self.rows()
        self.assertEqual(float(rows[1]["ros_s"]), 22.)
        self.assertEqual(float(rows[-1]["pub_dt_ms"]), 1815.5)
        self.assertEqual(float(rows[-1]["pub_build_overlap_ms"]), 1600.)

    def test_slow_build_without_missed_ticks(self):
        self.tick(0.)
        self.at(.05, "map_start")
        for i in range(1, 24):
            self.tick(i / 10.)
        self.at(2.35, "map_built")
        self.tick(2.4)
        intervals = [r for r in self.rows() if r["pub_dt_ms"]]
        self.assertEqual(len(intervals), 24)
        self.assertEqual(max(float(r["pub_dt_ms"]) for r in intervals), 100.)
        self.assertEqual(sum(float(r["pub_build_overlap_ms"]) for r in intervals), 2300.)

    def test_pause_after_failed_build(self):
        self.at(0., "map_start")
        self.at(1., "map_failed")
        self.tick(1.1)
        self.tick(2.8)
        last = self.rows()[-1]
        self.assertEqual(float(last["pub_dt_ms"]), 1700.)
        self.assertEqual(float(last["pub_build_overlap_ms"]), 0.)

    def test_skips_are_ticks_but_not_publications(self):
        self.tick(0.)
        self.tick(.1, "wait_sync")
        self.tick(.2, "wait_clock")
        self.tick(.3, "no_output")
        self.tick(.4, "velocity_only", work=.025)
        rows = self.rows()
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["pub_dt_ms"] == "" for r in rows[:4]))
        self.assertEqual(float(rows[-1]["tick_dt_ms"]), 100.)
        self.assertEqual(float(rows[-1]["pub_dt_ms"]), 420.)

    def test_blocked_velocity_is_still_a_local_publish(self):
        self.tick(0.)
        self.tick(.1, "empty_ev")
        self.tick(.2)
        rows = self.rows()
        self.assertEqual([r["event"] for r in rows], ["published", "empty_ev", "published"])
        self.assertEqual([float(r["pub_dt_ms"]) for r in rows[1:]], [100., 100.])

    def test_disabled_and_broken_log_are_nonfatal(self):
        clock = Mock(side_effect=RuntimeError)
        trace = SupervisorTiming(clock)
        with patch("pos_supervisor.AsyncLogWriter", side_effect=OSError):
            trace.open("not-created")
        trace.mark("tick")
        clock.assert_not_called()
        trace.writer = Mock()
        trace.mark("tick")
        clock.assert_called_once_with()
        writer = self.trace.writer = Mock()
        writer.write.side_effect = writer.close.side_effect = OSError
        self.tick(0.)
        self.trace.close()
        writer.write.assert_called_once()
        writer.close.assert_called_once()
