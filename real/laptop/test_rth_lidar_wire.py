#!/usr/bin/env python3
"""RTH, the hold and the warnings when the lidar's data comes and goes (two flights of 2026-12-24).

A loose lidar wire damaged up to 94 % of the packets in the air. The first flight hovered over home for 110 s ("descent clearance
unknown"), the second stopped 4.9 m from home for good ("forward sector unknown") although both could see again seconds later.
Run: scripts/test.sh -k lidar_wire
"""
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "jetson")]
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402

UNK = rth.UNKNOWN_CM


def ring(cm=800):
    return np.full(72, cm, dtype=np.uint16)


def half(first):
    """Only every second group of six sectors is measured, as with every second packet lost."""
    b = ring()
    for i in range(72):
        if (i // 6) % 2 == (0 if first else 1):
            b[i] = UNK
    return b


def over_home(h=1.5):
    nav = rth.Return(0.0, height=h)
    nav.phase, nav.arrival, nav.prev_h = "acquire", 0.0, h
    return nav


class Spot(unittest.TestCase):
    def run_spot(self, bins_at, t_end, h=1.5, home=(0.05, 0.0), nav=None):
        nav = nav or over_home(h)
        low, t = h, 0.0
        while t < t_end:
            t += 0.05
            v = nav.step(t, home=list(home), yaw=0.0, h=h, bins=bins_at(t))
            h -= v[2] * 0.05
            low = min(low, h)
            if nav.phase in ("land", "hold"):
                break
        return nav, t, low

    def test_lands_when_every_sector_was_seen_a_moment_ago(self):
        """Never all 72 sectors at once, but all of them within one second."""
        nav, t, _ = self.run_spot(lambda t: half(int(t / 0.5) % 2 == 0), 30.0)
        self.assertEqual(nav.phase, "land", nav.reason)
        self.assertLess(t, 15.0)

    def test_blind_lidar_never_lands_and_goes_on_when_it_sees(self):
        nav, _, low = self.run_spot(lambda t: ring(UNK), 60.0)
        self.assertEqual(nav.phase, "acquire", nav.reason)
        self.assertGreater(low, 1.4)
        self.assertTrue(any("does not see all around" in e for e in nav.events), list(nav.events))
        nav, t, _ = self.run_spot(lambda t: ring(UNK) if t < 40.0 else ring(), 70.0)
        self.assertEqual(nav.phase, "land", nav.reason)
        self.assertGreater(t, 40.0)

    def test_one_side_never_seen_no_landing(self):
        b = ring()
        b[30:42] = UNK
        nav, _, low = self.run_spot(lambda t: b, 60.0)
        self.assertEqual(nav.phase, "acquire", nav.reason)
        self.assertGreater(low, 1.4)

    def test_a_blind_side_of_the_drone_is_turned_away(self):
        """Six sectors of the drone itself never see anything: it turns until every direction was seen, then lands."""
        nav, yaw, t = over_home(), 0.0, 0.0
        b = ring()
        b[30:36] = UNK
        while t < 60.0 and nav.phase == "acquire":
            t += 0.05
            v = nav.step(t, home=[0.05, 0.0], yaw=rth.wrap(yaw), h=1.5, bins=b)
            yaw += v[3] * 0.05
        self.assertEqual(nav.phase, "land", nav.reason)
        self.assertGreater(math.degrees(yaw), 25.0)
        self.assertLess(t, 20.0)

    def test_person_beside_home_walks_away(self):
        def bins(t):
            b = ring()
            if t < 8.0:
                b[10:13] = 80
            return b
        nav, t, _ = self.run_spot(bins, 40.0)
        self.assertEqual(nav.phase, "land", nav.reason)
        self.assertGreater(t, 8.0)

    def test_blocked_spot_holds_after_the_wait(self):
        b = ring()
        b[10:13] = 80
        nav, t, low = self.run_spot(lambda t: b, 40.0)
        self.assertEqual(nav.phase, "hold")
        self.assertIn("landing spot blocked", nav.reason)
        self.assertTrue(14.0 < t < 17.0, t)
        self.assertGreater(low, 1.4)

    def test_old_sight_does_not_count_after_moving(self):
        nav = over_home()
        for k in range(4):
            nav._spot_clear(k * 0.05, np.zeros(2), 0.0, ring().astype(np.int64), ring() * 0.01, ring())
        b = ring(UNK).astype(np.int64)
        self.assertTrue(nav._spot_clear(1.0, np.array([0.2, 0.0]), 0.0, b, b * 0.0, b)[0])
        self.assertFalse(nav._spot_clear(1.0, np.array([0.6, 0.0]), 0.0, b, b * 0.0, b)[0])
        self.assertFalse(nav._spot_clear(6.0, np.zeros(2), 0.0, b, b * 0.0, b)[0])

    def test_sight_turns_with_the_drone(self):
        """A sector seen close at yaw 0 is still that compass direction after a turn of 90 deg."""
        nav = over_home()
        b = ring().astype(np.int64)
        b[0] = 80                                    # north
        nav._spot_clear(0.0, np.zeros(2), 0.0, b, b * 0.01, b)
        b2 = ring().astype(np.int64)
        b2[54] = UNK                                 # north again, seen from yaw 90
        c2 = np.where(b2 == UNK, 0.0, b2 * 0.01)
        self.assertFalse(nav._spot_clear(0.5, np.zeros(2), math.pi / 2, b2, c2, b2)[0])
        b2[54], b2[0] = 800, UNK
        self.assertTrue(nav._spot_clear(1.0, np.zeros(2), math.pi / 2, b2, np.where(b2 == UNK, 0.0, b2 * 0.01), b2)[0])


class Way(unittest.TestCase):
    def test_way_home_goes_on_when_it_sees_again(self):
        nav = rth.Return(0.0, height=1.5)
        x, t, stood = -5.0, 0.0, 0.0
        while t < 90.0 and nav.phase not in ("hold", "land"):
            t += 0.05
            blind = 3.0 < t < 45.0                   # longer than the stagnation time (36 s)
            v = nav.step(t, home=[-x, 0.0], yaw=0.0, h=1.5, bins=ring(UNK) if blind else ring())
            if blind and t > 3.1:
                self.assertLess(math.hypot(v[0], v[1]), 1e-6, "flew blind at %.1f s" % t)
                stood += 0.05
            x += v[0] * 0.05
        self.assertGreater(stood, 40.0)
        self.assertEqual(nav.phase, "land", nav.reason)
        self.assertLess(abs(x), 0.4)
        self.assertTrue(any("forward sector unknown: waiting" in e for e in nav.events), list(nav.events))


class HoldHeight(unittest.TestCase):
    def hold(self, drift, jump=0.0):
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, require_battery=False), transport=oe.MockTransport())
        z, out, rst = -1.6, [], 0
        for k in range(2400):
            t = 10.0 + k * 0.05
            if jump and k == 1200:
                z, rst = z + jump, 1
            ex.update_local_position(t, 0.0, 0.0, z, 0.0, 0.0, 0.0, 0.0, dist_bottom=-z, dist_bottom_valid=True, z_reset_counter=rst)
            if k == 0:
                ex._enter_hold(t, "test")
            vd = ex._hold_vd(t)
            out.append(vd)
            z += (vd + drift) * 0.05
        return z, out

    def test_height_is_kept_against_a_drift(self):
        for drift in (0.01, 0.1, -0.1):              # 0.85 m in 110 s and about 0.1 m/s were flown
            z, _ = self.hold(drift)
            self.assertLess(abs(z + 1.6), 0.20, drift)

    def test_height_estimate_jump_is_no_climb(self):
        z, out = self.hold(0.0, jump=0.8)
        self.assertLess(max(abs(v) for v in out), 0.02)


class Warnings(unittest.TestCase):
    def test_console_says_the_wire(self):
        import flight_console as fc
        a = fc.FlightAnnouncer() if hasattr(fc, "FlightAnnouncer") else None
        if a is None:
            a = next(c for c in vars(fc).values() if isinstance(c, type) and hasattr(c, "_obstacle_callout"))()
        v = {"age": 0.1, "t": 0.0, "fc": {"status": {"arming_state": 2}}}
        o = {"age": 0.1, "lidar_on": True, "lidar": True, "lidar_bad_pct": 40.0}
        import unittest.mock as um
        with um.patch.object(fc, "status_age", return_value=0.1), um.patch.object(fc, "_age", return_value=0.1):
            a._obstacle_callout(v, o, 100.0)
            said = a._obstacle_callout(v, o, 102.0)
            self.assertEqual(said[0][0], "lidar_wire")
            o["lidar_bad_pct"] = 6.0                 # the worst of the good flights
            self.assertEqual(a._obstacle_callout(v, o, 104.0), [])

    def test_check_line_has_a_plain_text(self):
        src = open(os.path.join(HERE, "preflight.py")).read()
        self.assertEqual(src.count('"^Lidar wire"'), 2)


if __name__ == "__main__":
    unittest.main()
