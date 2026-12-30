"""Offline console regression fixtures. Never construct the app or open a link."""
import importlib.util
import types
import unittest
from unittest.mock import MagicMock, patch

from real.laptop.position_status import position_announcement, position_status


def sample(**kw):
    state = dict(age=.1, rate_hz=10, lag_ms=0, q=100, source="vio", vio_age_ms=116,
                 vio_pos=[0, 0, 0], ekf_pos=[0, 0, 0])
    state.update(kw)
    return state


class PositionTest(unittest.TestCase):
    def test_holdover_is_not_a_fix(self):
        for quality in (55, 100):
            v = sample(source="holdover", q=quality, vio_q=42, ekf_age=0)
            p = position_status(v)
            self.assertEqual(p.state, "holdover")
            self.assertIn("last fix age unknown", p.detail)

    def test_active_sources_and_ages(self):
        for src in ("vio", "lidar", "lidar_r2"):
            p = position_status(sample(source=src))
            self.assertEqual(p.state, "tracking")
            self.assertIn("unknown" if src == "lidar" else "116 ms at update", p.detail)
        for age in (None, -1, float("inf"), float("nan")):
            self.assertIn("unknown", position_status(sample(vio_age_ms=age)).detail)

    def test_no_fresh_sample(self):
        for v in (None, {}, sample(age=None), sample(age=2), sample(age=-1),
                  sample(age=float("nan")), sample(age=3, source="holdover")):
            self.assertEqual(position_status(v).state, "stale")
        for v in (sample(q=None), sample(q=49), sample(rate_hz=0), sample(waiting_fc=True)):
            self.assertEqual(position_status(v).state, "lost")

    def test_source_and_legacy(self):
        for src in ("future", "legacy", "", None):
            self.assertEqual(position_status(sample(source=src)).state, "unknown")
        self.assertEqual(position_status(sample(source="none")).state, "lost")
        self.assertEqual(position_status(sample(source="land")).state, "land")
        legacy = sample()
        del legacy["source"], legacy["vio_age_ms"]
        self.assertEqual(position_status(legacy).state, "tracking")
        self.assertEqual(position_status(dict(legacy, reanchors=0)).state, "unknown")

    def test_zupt_is_standby_only(self):
        v = sample(source="none", why="no vio", session=0, q=0, rate_hz=0,
                   fc={"land": {"age": .1, "landed": True}})
        cam = {"ov_alive": True, "pub_hz": 15}
        self.assertEqual(position_status(v, cam).state, "standby")
        self.assertEqual(position_status(v).state, "lost")
        self.assertEqual(position_status(dict(v, session=1), cam).state, "lost")

    def test_speech_transitions(self):
        sequence = (None, "tracking", "holdover", "holdover", "tracking", "stale", "tracking")
        speech = [position_announcement(a, b) for a, b in zip(sequence, sequence[1:])]
        self.assertEqual(speech, [None, "Position holdover.", None, "Position aid restored.", None, None])


@unittest.skipUnless(importlib.util.find_spec("PyQt5"), "requires the optional console Qt dependency")
class ConsoleTest(unittest.TestCase):
    def test_refresh_on_transition_without_waiting_for_next_label_tick(self):
        # Stub video, speech, time and UI widgets, not the real console callbacks.
        with patch.dict("sys.modules", {"cv2": types.ModuleType("cv2")}):
            from real.laptop import flight_console as ui
        w = MagicMock()
        w.lbl = {name: MagicMock() for name in ("fc", "fc_state", "bat", "ekf", "obs")}
        w.st, w.position = {"vio_running": True}, None
        w._t_table = w._t_labels = w.last_log_t = 0
        w._radio = None     # no wfb radio
        w.table.rowCount.return_value = 2
        w.checks = [dict(level="ok", name=n, detail="") for n in ("VIO -> FC", "EKF vs VIO position")]
        w._fresh = lambda: ui.Main._fresh(w)
        w._refresh_live_table = lambda fl: ui.Main._refresh_live_table(w, fl)
        w._update_fc_hud = lambda v, running: ui.Main._update_fc_hud(w, v, running)

        def emit(v):
            ui.Main.on_flight(w, {"running": True, "vio_px4": v})

        with patch.object(ui, "say") as say, patch.object(ui.time, "monotonic", return_value=10):
            emit(sample())
            emit(sample(source="holdover", q=55))
            self.assertIn("last fix age unknown", w.lbl["fc"].setText.call_args[0][0])
            self.assertIn(("HOLDOVER: EKF ONLY", "warn"), ui.Main._warnings(w))
            self.assertEqual([r["level"] for r in w.checks], ["fail", "warn"])
            self.assertIn("No independent comparison", w.checks[1]["detail"])
            emit(sample(source="holdover", q=55))
            say.assert_called_once_with("Position holdover.")
            emit(sample(source="lidar"))
            say.assert_called_with("Position aid restored.")
            self.assertEqual([r["level"] for r in w.checks], ["ok", "ok"])
            for v in (sample(source="unknown"), sample(age=2), None):
                emit(v)
                self.assertEqual(w.checks[0]["level"], "fail")
            emit(sample())
            ui.Main.on_flight(w, None)
            self.assertEqual(w.position.state, "stale")
            self.assertEqual(w.checks[0]["level"], "fail")


if __name__ == "__main__":
    unittest.main()
