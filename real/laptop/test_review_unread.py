#!/usr/bin/env python3
"""Fault hunt of 2026-12-24 through files nobody had reviewed (rs_ir_pub.py, xy_fusion.py, pad.py, after_flight.py ...).

rs_ir_pub.main() runs here with a made-up D430 (frames, clocks and metadata scripted) and a stub ROS.
Run: scripts/test.sh real/laptop/test_review_unread.py
"""
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(REPO, "real", "jetson"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import after_flight as af  # noqa: E402
import preflight as pf  # noqa: E402
import rs_ir_pub as rip  # noqa: E402
from test_adversarial_drivers import _FakeRosEnv  # noqa: E402

CLEAN, DOTTED = 90, 200     # grey level that tells the two kinds of picture apart
_sleep = time.sleep


class _MD(object):
    actual_exposure, gain_level, frame_emitter_mode, frame_laser_power = 10, 11, 12, 13


class _Frame(object):
    def __init__(self, fn, t_s, img, em, domain):
        self.fn, self.t_s, self.img, self.em, self.domain = fn, t_s, img, em, domain

    def get_frame_number(self):
        return self.fn

    def get_frame_timestamp_domain(self):
        return self.domain

    def get_timestamp(self):
        return self.t_s * 1e3

    def get_data(self):
        return self.img

    def supports_frame_metadata(self, k):
        return k in (_MD.actual_exposure, _MD.gain_level, _MD.frame_emitter_mode)

    def get_frame_metadata(self, k):
        return {_MD.actual_exposure: 8000.0, _MD.gain_level: 160.0}.get(k, self.em)


class _Set(object):
    def __init__(self, f1, f2, fd):
        self.f = (f1, f2, fd)

    def get_infrared_frame(self, i):
        return self.f[i - 1]

    def get_depth_frame(self):
        return self.f[2]


def _depth(fill):
    """64 x 64 depth picture with `fill` percent of the pixels the label check looks at (every 8th)."""
    d = np.zeros((64, 64), np.uint16)
    n = int(round(64 * fill / 100.0))
    yy, xx = np.divmod(np.arange(n), 8)
    d[yy * 8, xx * 8] = 1500
    return d


def run_camera(script, t_end, extra=(), clock_extra=lambda: 0.0):
    """rs_ir_pub.main() on a scripted camera. script(i, t, opens) -> dict(em, fill, fn1, fn2, stamp, domain), None = no frame.

    Returns (published left IR as (wall time, stamp, grey level), resets asked for at each reopening)."""
    wall0, clk = 1.8e9, {"t": 0.0}
    out, opens = [], []

    class Pipe(object):
        def wait_for_frames(self, ms):
            _sleep(0.0015)       # the publishing thread takes the last pair
            if clk["t"] >= t_end:
                _sleep(0.02)
                ros.ok = False
                raise RuntimeError("end")
            clk["t"] += 1.0 / 30.0
            i = int(round(clk["t"] * 30.0))
            d = script(i, clk["t"], len(opens))
            t_exp_end = wall0 + clk["t"] - 0.025           # delivered 25 ms after the end of the exposure
            em = d.get("em", i % 2)
            img = np.full((64, 64), DOTTED if em else CLEAN, np.uint8)
            dom = d.get("domain", "global_time")
            ts = d.get("stamp", t_exp_end)
            fn1, fn2 = d.get("fn1", i), d.get("fn2", i)
            return _Set(_Frame(fn1, ts, img, em, dom), _Frame(fn2, ts, img, em, dom),
                        _Frame(i, ts, _depth(d["fill"][em]), em, dom))

        def stop(self):
            pass

    def fake_open(cam, reset):
        opens.append(bool(reset))
        cam.pipe = Pipe()
        cam.intr = types.SimpleNamespace(width=64, height=64, fx=385.0, fy=385.0, ppx=32.0, ppy=32.0)
        cam.baseline = 0.05
        return True

    fake_rs = types.SimpleNamespace(frame_metadata_value=_MD, option=mock.MagicMock(),
                                    timestamp_domain=types.SimpleNamespace(global_time="global_time"),
                                    context=lambda: types.SimpleNamespace(devices=[object()]))
    with _FakeRosEnv() as ros, \
            mock.patch.object(rip, "rs", fake_rs), mock.patch.object(rip, "MD", _MD), \
            mock.patch.object(rip.time, "time", side_effect=lambda: wall0 + clk["t"]), \
            mock.patch.object(rip.time, "monotonic", side_effect=lambda: 100.0 + clk["t"] + clock_extra()), \
            mock.patch.object(rip.Camera, "open", fake_open), \
            mock.patch.object(rip.Camera, "ensure_settings", return_value=False), \
            mock.patch.object(sys, "argv", ["rs_ir_pub.py", "--width", "64", "--height", "64", "--no-reset", "--exposure", "8000",
                                            "--no-tone-map", "--no-texture-shm"] + list(extra)):
        create = sys.modules["rclpy"].create_node

        def node(name, **kw):
            n = create(name, **kw)
            cp = n.create_publisher

            def pub(mt, topic, q):
                p = cp(mt, topic, q)
                if topic == "/camera/infra1/image_rect_raw":
                    def snap(m):       # the message is reused for every picture
                        out.append((wall0 + clk["t"], m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, int(m.data[0])))
                    p.publish = snap
                return p
            n.create_publisher = pub
            return n
        with mock.patch.object(sys.modules["rclpy"], "create_node", side_effect=node):
            rip.main()
    return out, opens[1:]


class CameraPublisher(unittest.TestCase):
    def test_low_fill_of_a_near_view_does_not_hand_dotted_pictures_to_vio(self):
        """29 times in 9 of 28 logs (2026-12-05 to 12-23): the dotted picture filled less for a while (24 vs 15 %),
        the labels were turned round and OpenVINS got the pictures with the projector dots."""
        near = lambda i, t, o: {"fill": (25.0, 8.0) if 10.0 < t < 20.0 else (35.0, 72.0)}   # noqa: E731
        ir, _ = run_camera(near, 30.0)
        self.assertGreater(len(ir), 400)
        self.assertEqual(sum(1 for x in ir if x[2] == DOTTED), 0)

    def test_labels_wrong_from_the_start_are_still_turned_round(self):
        """The case the check was made for (probe 1, 2026-12-03): the metadata says the opposite from the first frame on."""
        with mock.patch.object(_Frame, "get_frame_metadata", lambda f, k: {10: 8000.0, 11: 160.0}.get(k, 1 - f.em)):
            ir, _ = run_camera(lambda i, t, o: {"fill": (35.0, 72.0)}, 12.0)
        late = [x[2] for x in ir if x[0] > 1.8e9 + 4.0]
        self.assertGreater(len(late), 90)
        self.assertEqual(set(late), {CLEAN})

    def test_ir_stream_dead_while_depth_goes_on(self):
        """librealsense repeats the last picture of a stream that stopped: frames went on coming, so the camera was never reopened."""
        def script(i, t, opens):
            d = {"fill": (35.0, 72.0)}
            if t > 5.0 and opens < 2:
                d["fn1"] = d["fn2"] = 150
            return d
        ir, reopened = run_camera(script, 15.0)
        self.assertEqual(reopened, [False])
        self.assertGreater(len([x for x in ir if x[0] > 1.8e9 + 9.0]), 60)

    def test_one_ir_stream_frozen_asks_for_a_hardware_reset_the_second_time_and_backs_off(self):
        ir, reopened = run_camera(lambda i, t, o: dict(fill=(35.0, 72.0), **({"fn2": 150} if t > 5.0 else {})), 40.0)
        self.assertEqual(reopened, [False, True, True])     # after 3, 6 and 12 s: depth is gone too during each

    def test_a_freeze_of_the_whole_jetson_does_not_reopen_the_camera(self):
        """SD card stalls froze every program for seconds (log85): the pictures go on right after it."""
        late = {"n": 0}
        real = _Set.__init__

        def init(st, f1, f2, fd):
            real(st, f1, f2, fd)
            if f1.fn == 301 and not late["n"]:
                late["n"] = 1
                off["s"] = 8.0

        off = {"s": 0.0}
        with mock.patch.object(_Set, "__init__", init):
            run = run_camera(lambda i, t, o: {"fill": (35.0, 72.0)}, 20.0, clock_extra=lambda: off["s"])
        self.assertEqual(late["n"], 1)
        self.assertEqual(run[1], [])

    def test_camera_clock_never_becomes_a_stamp(self):
        """librealsense reconnected by itself: until the clocks are matched frames carry seconds since the camera's boot."""
        def script(i, t, opens):
            d = {"fill": (35.0, 72.0)}
            if 5.0 < t < 7.0:
                d.update(domain="hardware_clock", stamp=t - 4.9)
            return d
        ir, _ = run_camera(script, 10.0)
        lag = [w - s for w, s, _ in ir]
        self.assertLess(max(lag), 0.10)
        self.assertGreater(min(lag), 0.0)

    def test_first_frame_without_global_time_does_not_spoil_the_whole_run(self):
        """The time domain was asked once. First frame not matched yet = every stamp of the flight was the time of arrival."""
        ir, _ = run_camera(lambda i, t, o: dict(fill=(35.0, 72.0), **({"domain": "hardware_clock", "stamp": t} if t < 0.3 else {})), 6.0)
        lag = [w - s for w, s, _ in ir if w > 1.8e9 + 1.0]
        self.assertAlmostEqual(float(np.median(lag)), 0.029, delta=0.003)    # 25 ms delivery + half of 8 ms exposure

    def test_failed_exposure_write_is_sent_again(self):
        a = types.SimpleNamespace(ae_exp_min=50, ae_exp_knee=14000, ae_exp_max=14000, ae_gain_base=16, ae_gain_max=248,
                                  ae_target=80, ae_sat_max=0.08, alternate=True, alt_ae_gap=1.5, gradient_ae=False)
        clk, cam, tries = [100.0], {"exposure": 14000.0, "gain": 64.0}, []

        class Sensor(object):
            def set_option(self, o, v):
                if o == "gain":
                    tries.append(v)
                    if len(tries) == 1:
                        raise RuntimeError("usb glitch")
                if o in cam:
                    cam[o] = v
        opt = types.SimpleNamespace(exposure="exposure", gain="gain", emitter_on_off="oo", emitter_enabled="ee")
        with mock.patch.object(rip, "rs", types.SimpleNamespace(option=opt)), \
                mock.patch.object(rip.time, "monotonic", side_effect=lambda: clk[0]):
            ae = rip.AutoExposure(a, Sensor, rip.threading.Lock())
            try:
                for _ in range(150):          # 10 s of clean pictures of a dark hall
                    clk[0] += 1.0 / 15.0
                    grey = min(255.0, 17.0 + 10.0 * cam["gain"] / 64.0)
                    ae.update(grey, 0.0, cam["exposure"], cam["gain"])
                    _sleep(0.002)
            finally:
                ae.stop()
        self.assertGreater(cam["gain"], 200.0, "the camera stayed at gain 64: %d tries" % len(tries))


def _fc_state(**kw):
    ok = {"status": {"arming_state": 1, "nav_state": 2, "pre_flight_checks_pass": True, "age": 0.1},
          "failsafe": {"set": [], "age": 0.4}, "rng": {"dist_bottom": 0.24, "dist_bottom_valid": True, "age": 0.1},
          "ekf": {"cs_tilt_align": True, "cs_yaw_align": True, "cs_ev_pos": True, "cs_rng_hgt": True, "age": 0.4},
          "battery": {"connected": True, "voltage_v": 16.4, "cell_count": 4, "age": 0.5}, "rc": {"valid": True, "age": 0.1}}
    for k, v in kw.items():
        ok[k] = None if v is None else dict(ok[k], **v)
    return ok


class PreflightTellsTheTruth(unittest.TestCase):
    def levels(self, **kw):
        fl = {"running": True, "vio_px4": {"age": 0.2, "att_deg": [0, 0, 0], "fc": _fc_state(**kw)}}
        with mock.patch.object(pf, "http_get", lambda *a, **k: (fl, "cable")), \
                mock.patch.object(pf, "usb_snapshot_checks", lambda: []), \
                mock.patch.object(pf, "motor_test_check", lambda: pf.check("fc", "motor", "ok", "")):
            return {c["name"]: c["level"] for c in pf.fc_dds_checks()}

    NAMES = {"failsafe": "FC failsafe flags", "battery": "Battery", "rng": "Rangefinder (PB04)", "ekf": "EKF2 solution"}

    def test_all_good_is_green(self):
        lv = self.levels()
        self.assertEqual({lv[n] for n in self.NAMES.values()}, {"ok"})

    def test_a_topic_that_stopped_is_red_not_its_last_value(self):
        for key, name in self.NAMES.items():
            self.assertEqual(self.levels(**{key: {"age": 60.0}}).get(name), "fail", key)

    def test_a_topic_that_never_came_is_red_not_left_out(self):
        for key, name in self.NAMES.items():
            self.assertEqual(self.levels(**{key: None}).get(name), "fail", key)

    def test_empty_4s_pack_read_with_a_wrong_cell_count(self):
        for cells in (3, 0):
            self.assertEqual(self.levels(battery={"voltage_v": 14.0, "cell_count": cells})["Battery"], "fail", cells)

    def test_usb_link_without_messages_is_not_disarmed_and_green(self):
        fc = types.SimpleNamespace(mavutil=types.SimpleNamespace(mavlink=mock.MagicMock()), last={}, port="usb",
                                   request_rates=lambda: None, pump=lambda s: None, armed=lambda: False, params=lambda n: {k: None for k in n})
        with mock.patch.object(pf, "save_usb_snapshot"), mock.patch.object(pf, "motor_test_check", lambda: pf.check("fc", "motor", "ok", "")):
            lv = {c["name"]: c["level"] for c in pf.fc_checks(fc)}
        for n in ("FC disarmed", "PX4 pre-arm checks", "Battery", "EKF2 solution"):
            self.assertEqual(lv.get(n), "fail", n)


class AfterFlight(unittest.TestCase):
    def test_a_crashed_report_is_not_done(self):
        flights = [{"ulog": "x.ulg", "log": "a/log1", "air": 60.0}]
        for err, code, want in (("Traceback (most recent call last):\nKeyError", 1, False), ("", 0, True)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(af, "SESS", d), mock.patch.object(
                    af.subprocess, "run", return_value=types.SimpleNamespace(stdout="", stderr=err, returncode=code)):
                os.makedirs(os.path.join(d, "s"))
                self.assertEqual(af.step_report(types.SimpleNamespace(dry_run=False), "s", flights)[0], want)


if __name__ == "__main__":
    unittest.main()
