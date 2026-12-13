"""Run offline: python3 -m unittest real.laptop.test_review_map_timing"""
import csv
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import SupervisorTiming
from real.laptop.review_map_timing import review


def rows(middle=(), final_tick=1.40):
    """Four scenarios with identical first and last publication times, real trace formatting."""
    events = [(1., "tick"), (1.005, "published"), (1.03, "map_request"), (1.05, "map_start"),
              (1.35, "map_built"), (1.36, "map_saved"), (1.37, "map_indexed"), (1.38, "map_installed"),
              (final_tick, "tick"), (1.405, "published"), (2.20, "tick"), (2.205, "published")]
    for i, event in enumerate(middle):
        start = 1.1 + .1 * i
        events.extend([(start, "tick"), (start + .005, event)])
    trace = SupervisorTiming(clock=lambda: now)
    trace.writer = io.StringIO()
    for now, event in sorted(events):
        trace.mark(event)
    return list(csv.DictReader(io.StringIO(trace.HEADER + trace.writer.getvalue())))


class ReviewTest(unittest.TestCase):
    def test_same_pub_gap_different_causes(self):
        late = review(rows())["maxima"]["build"]
        skipped = review(rows(["no_output", "wait_clock", "wait_sync"]))["maxima"]["build"]
        slow = review(rows(final_tick=1.10))["maxima"]["build"]
        for case in (late, skipped, slow):
            self.assertEqual(case["pub_ms"], 400.)
            self.assertEqual(case["pub_overlap_ms"], 300.)
        self.assertEqual(late["tick_ms"], 400.)
        self.assertEqual(late["skips"], 0)
        self.assertEqual(skipped["tick_ms"], 100.)
        self.assertEqual(skipped["skips"], 3)
        self.assertEqual(slow["work_ms"], 305.)

    def test_velocity_only_and_empty_are_not_position(self):
        trace = rows(["velocity_only", "empty_ev", "velocity_only"])
        result = review(reversed(trace))  # sort the two producers by monotonic time
        self.assertFalse(result["warnings"])
        build = result["maxima"]["build"]
        self.assertEqual(build["pub_ms"], 100.)
        self.assertEqual(build["pos_ms"], 400.)
        self.assertEqual(result["maxima"]["outside"]["pub_ms"], 800.)
        self.assertEqual(result["maxima"]["save"]["pub_overlap_ms"], 10.)

    def test_missing_or_failed_landmarks(self):
        trace = rows()
        incomplete = review([r for r in trace if r["event"] != "map_start"])
        self.assertTrue(incomplete["warnings"])
        self.assertEqual(list(incomplete["maxima"]), ["all"])
        failed = [r for r in trace if r["event"] not in ("map_saved", "map_indexed", "map_installed")]
        next(r for r in failed if r["event"] == "map_built")["event"] = "map_failed"
        self.assertTrue(review(failed)["warnings"])
        self.assertNotIn("save", review(failed)["maxima"])

    def test_callbacks_from_different_runs(self):
        trace = rows()
        trace[-1]["tick_mono_s"] = "1.404"
        with self.assertRaisesRegex(ValueError, "overlapping callbacks"):
            review(trace)

    def test_lost_or_partial_rows(self):
        trace = rows(["no_output", "wait_clock", "wait_sync"])
        with self.assertRaisesRegex(ValueError, "tick_dt_ms"):
            review([r for r in trace if r["event"] != "wait_clock"])
        with self.assertRaisesRegex(ValueError, "invalid"):
            review(trace + [{"mono_s": "nan"}])
        self.assertTrue(review(rows()[:-2])["warnings"])
        trace[-1]["pub_build_overlap_ms"] = "123.0"
        with self.assertRaisesRegex(ValueError, "pub_build_overlap_ms"):
            review(trace)
