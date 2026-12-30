#!/usr/bin/env python3
"""Belly velocity faults found on 2026-12-24: the time step of a late or early frame, and a camera that repeats its picture.

  scripts/ros.sh python3 -m pytest -q real/laptop/test_review_belly.py

Every flown belly frame shows 2 camera periods (15 of 30 fps) of floor motion, but 9-29 % of them arrive one period early or
late. belly_vel.py divided by the arrival time, so those read 1.9x or 0.65x. And belly_flow.py read a repeated picture as
"standing still, > 100 inliers". BELLY_DIR=<folder> runs the tests against other copies of the two files."""
import collections
import json
import math
import os
import sys
from unittest import mock

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON = os.path.join(ROOT, "real", "jetson")
sys.path.insert(0, os.environ.get("BELLY_DIR", JETSON))
import belly_flow  # noqa: E402
import belly_vel  # noqa: E402

CALIB = os.path.join(JETSON, "belly_calib.json")
P = 1.0 / 30.0      # camera period, s
H = 1.3             # m


class Rig(object):
    """BellyVel over a level drone at a steady speed: frames with a true interval and an arrival interval, both in periods."""

    def __init__(self, v=(0.8, 0.0), rate=(0.0, 0.0), **kw):
        self.b = belly_vel.BellyVel(CALIB, **kw)
        self.v, self.rate = np.array(v, float), np.array(rate, float)
        self.t = self.ta = 1000.0
        self.fc(self.t)

    def fc(self, t):
        while self.t <= t:
            self.b.on_att(self.t, (1.0, 0.0, 0.0, 0.0))
            self.b.on_gyro(self.t, self.rate[0], self.rate[1], 0.0)
            self.b.on_lpos(self.t, self.v[0], self.v[1], 0.0, H, True)
            self.t += 0.01

    def frame(self, true, arrival, nin=90):
        self.ta += arrival * P
        self.fc(self.ta)
        d = self.b.Q.dot(self.v) * self.b.k * true * P / H + self.b.Ag.dot(self.rate * true * P)
        self.b.on_frame({"t": self.ta, "dt": arrival * P, "dx": float(d[0]), "dy": float(d[1]), "nin": nin})
        return self.b.frames[-1]

    def settle(self, n=20, true=2, arrival=2):
        for _ in range(n):
            self.frame(true, arrival)


def speed(f):
    return math.hypot(f[1], f[2])


@pytest.mark.parametrize("late", [0.7, 1.0, 1.4])
def test_late_then_early_frame_reads_the_true_speed(late):
    r = Rig()
    r.settle()
    a, b = r.frame(2, 2 + late), r.frame(2, 2 - late)
    assert speed(a) == pytest.approx(0.8, rel=0.02)
    assert speed(b) == pytest.approx(0.8, rel=0.02)
    out = r.b.velocity(r.t)
    assert out is not None and out[0][0] == pytest.approx(0.8, abs=0.02)


def test_early_frame_does_not_double_the_tilt_correction():
    """A tilt rate moves the picture too: its share must be taken out for the time the picture really spans."""
    r = Rig(v=(0.0, 0.0), rate=(0.5, 0.0))
    r.settle()
    assert speed(r.frame(2, 3)) < 0.02
    assert speed(r.frame(2, 1)) < 0.02


@pytest.mark.parametrize("true, arrival", [(4, 4), (4, 4.6), (4, 3.4), (6, 6), (6, 5.4), (2, 4.2)])
def test_a_picture_left_out_or_a_very_late_one(true, arrival):
    """3-6 periods can be either; the last clear frame tells which. 5.3, 4.3, 3.4 in a row, all really 4, were flown on 12-19."""
    r = Rig()
    r.settle()
    assert speed(r.frame(true, arrival)) == pytest.approx(0.8, rel=0.02)


def test_unclear_frames_only_are_never_read_double():
    """Nothing clear for 0.4 s: the arrival time, so a picture left out never counts as one step."""
    r = Rig()
    r.settle()
    for _ in range(4):
        r.frame(4, 4, nin=0)
    assert speed(r.frame(4, 3.2)) == pytest.approx(0.8 * 4 / 3.2, rel=0.02)


def test_mean_of_a_jittery_flight_is_not_high():
    """Shares of early and late frames as flown on #17. The mean of motion / arrival time is high (mean of 1/x), not the lens."""
    rng = np.random.RandomState(3)
    r, got = Rig(), []
    r.settle()
    for _ in range(400):
        got.append(speed(r.frame(2, rng.choice([1, 2, 3], p=[0.11, 0.73, 0.16]))))
    assert np.mean(got) == pytest.approx(0.8, rel=0.01)
    assert np.max(np.abs(np.array(got) - 0.8)) < 0.02


@pytest.mark.parametrize("periods", [1, 3, 4])
def test_other_camera_rates_keep_the_arrival_time(periods):
    """A camera that slows down in the dark or an overloaded Jetson: 2 periods is then wrong, as before the arrival counts."""
    r = Rig()
    r.settle(40, true=periods, arrival=periods)
    assert speed(r.b.frames[-1]) == pytest.approx(0.8, rel=0.02)


def test_the_change_of_rate_is_noticed():
    r = Rig()
    r.settle(40)
    r.settle(40, true=3, arrival=3)
    assert speed(r.b.frames[-1]) == pytest.approx(0.8, rel=0.02)


# ---- repeated picture ------------------------------------------------------------------------------------------------------

def floor_picture(shift_px, noise=None):
    rng = np.random.RandomState(0)
    tex = cv2.GaussianBlur((rng.rand(500, 900) * 255).astype(np.uint8), (0, 0), 3)
    tex = cv2.normalize(tex, None, 40, 170, cv2.NORM_MINMAX)
    g = tex[60:420, 60 + shift_px:700 + shift_px].copy()
    if noise is not None:
        g = np.clip(g + noise.normal(0, 1.0, g.shape), 0, 255).astype(np.uint8)
    return g


def run_main(pictures, tmp_path, step=2 * P):
    """belly_flow.main() on a list of pictures, one every `step` s -> the packets it sent."""
    clock, sent, todo = [500.0], [], collections.deque(pictures)

    class Cap(object):
        def isOpened(self):
            return True

        def read(self):
            clock[0] += step
            return True, todo.popleft().copy()

        def release(self):
            pass

    class Sock(object):
        def sendto(self, b, _dst):
            sent.append(json.loads(b.decode()))

        def close(self):
            pass

    fake = mock.Mock(wraps=belly_flow.time)
    fake.monotonic.side_effect = lambda: clock[0]
    fake.time.side_effect = lambda: 1e9 + clock[0]
    stats = str(tmp_path / "stats.json")
    argv = ["belly_flow.py", "--frames", str(len(pictures)), "--log-dir", str(tmp_path / "log"), "--stats", stats]
    with mock.patch.object(belly_flow.cv2, "VideoCapture", lambda *_a: Cap()), \
            mock.patch.object(belly_flow.socket, "socket", lambda *_a: Sock()), \
            mock.patch.object(belly_flow.os, "nice", lambda _n: 0), \
            mock.patch.object(belly_flow, "time", fake), mock.patch.object(sys, "argv", argv):
        belly_flow.main()
    return sent


def test_repeated_picture_is_sent_as_lost(tmp_path):
    pics = [floor_picture(3 * i) for i in range(6)]
    sent = run_main(pics + [pics[-1]] * 6, tmp_path)
    assert all(math.isfinite(p["dx"]) and p["nin"] >= 25 for p in sent[1:6])
    for p in sent[6:]:
        assert not math.isfinite(p["dx"]) and p["nin"] == 0


def test_frozen_camera_never_gives_a_zero_velocity(tmp_path):
    """Slow drift below the EKF gate (0.25 m/s): the old code sent 0.0 m/s for as long as the picture stood still."""
    pics = [floor_picture(3 * i) for i in range(6)]
    sent = run_main(pics + [pics[-1]] * 20, tmp_path)
    r = Rig(v=(0.25, 0.0))
    r.settle()
    for p in sent[6:]:
        r.ta += 2 * P
        r.fc(r.ta)
        r.b.on_frame(dict(p, t=r.ta))
        out = r.b.velocity(r.t)
        assert out is None or out[0][0] > 0.2, r.b.why
    assert out is None


def test_one_repeat_the_next_step_counts_the_whole_time(tmp_path):
    pics = [floor_picture(3 * i) for i in range(12)]
    sent = run_main(pics[:6] + [pics[5]] + pics[7:], tmp_path)     # picture 6 was replaced by a second copy of 5
    one, two = sent[4], sent[7]
    assert two["dt"] == pytest.approx(2 * one["dt"], rel=0.01)
    # 15 %: a flat shift of a fisheye picture is not exactly a floor motion
    assert math.hypot(two["dx"], two["dy"]) == pytest.approx(2 * math.hypot(one["dx"], one["dy"]), rel=0.15)
    assert sent[8]["dt"] == pytest.approx(one["dt"], rel=0.01)


def test_drone_standing_still_keeps_its_zero(tmp_path):
    """Sensor noise of 1 grey level: a real still floor is a valid 0.0 m/s."""
    rng = np.random.RandomState(5)
    sent = run_main([floor_picture(0, rng) for _ in range(12)], tmp_path)
    for p in sent[1:]:
        assert p["nin"] >= 25 and math.hypot(p["dx"], p["dy"]) < 0.005


def test_replay_gives_back_the_picture_motion(tmp_path):
    """replay_bag_supervisor.belly_packets(): the motion between the pictures, whatever time step the flown code had divided it by."""
    import json
    sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))
    import replay_bag_supervisor as rb
    cal = tmp_path / "c.json"
    cal.write_text(json.dumps({"k": 2.0, "Ag": [[0, 0], [0, 0]], "Q": [[1, 0], [0, 1]], "lever_wz": [0, 0]}))
    motion, ts, v = 0.05, [100.0], []
    gaps = [2, 2, 1, 3, 2, 2]
    for g in gaps:
        ts.append(ts[-1] + g / 30.0)
    old = tmp_path / "old_frames.csv"
    old.write_text("t_capture,vf,vr,gx,gy,gz,h,nin\n%s" % "".join(
        "%.4f,%.6f,0,0,0,0,1.0,100\n" % (t, motion / 2.0 / (g / 30.0)) for t, g in zip(ts, [2] + gaps)))
    new = tmp_path / "new_frames.csv"
    new.write_text("t_capture,vf,vr,gx,gy,gz,h,nin,dt,dt_raw\n%s" % "".join(
        "%.4f,%.6f,0,0,0,0,1.0,100,%.4f,%.4f\n" % (t, motion / 2.0 * 15, 1 / 15.0, g / 30.0) for t, g in zip(ts, [2] + gaps)))
    for f in (old, new):
        P = [p for _, p in rb.belly_packets(str(f), str(cal), 0, 1e9)]
        assert all(abs(p["dx"] - motion) < 2e-4 for p in P)
        assert [round(p["dt"] * 30) for p in P] == [2] + gaps
