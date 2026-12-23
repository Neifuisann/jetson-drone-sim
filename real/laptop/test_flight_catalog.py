"""flight_catalog.py and after_flight.py: a log, a bag or a Jetson file must land on the flight it belongs to, or on none."""
import calendar
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import after_flight as af  # noqa: E402

T = calendar.timegm(time.strptime("20261209_103700", "%Y%m%d_%H%M%S"))


def ls(*rows):
    return "\n".join("%.1f %d %s" % r for r in rows)


class TestPickJetsonFiles(unittest.TestCase):
    W = [(T + 60, T + 150)]

    def test_bag_of_the_flight_is_taken_whole(self):
        got = af.pick(ls((T + 160, 100, "rec_20261209_103750/rec_20261209_103750_0.db3"), (T + 50, 5, "rec_20261209_103750/meta.json")), self.W)
        self.assertEqual(got, {"rec_20261209_103750": 105})

    def test_file_open_since_boot_belongs_to_the_flight(self):
        k = "vio_px4/pos_supervisor_20261209_103626.csv"
        self.assertEqual(af.pick(ls((T + 900, 7, k)), self.W), {k: 7})

    def test_before_and_after_are_left_out(self):
        got = af.pick(ls((T - 100, 1, "rec_20261209_103000/a.db3"), (T + 900, 1, "rec_20261209_104800/a.db3")), self.W)
        self.assertEqual(got, {})

    def test_bad_lines_and_names_without_time_are_skipped(self):
        self.assertEqual(af.pick("garbage\n\n%.1f 3 rec_x/a.db3" % (T + 70), self.W), {})

    def test_start_arguments_alone_are_no_flight(self):
        self.assertEqual(af.pick(ls((T, 3, ".vio_args.json")), self.W), {})


if __name__ == "__main__":
    unittest.main()
