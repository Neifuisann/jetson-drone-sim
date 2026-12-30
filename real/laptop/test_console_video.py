"""Video and state polls of the flight console: always the newest, never a queue, and a new frame repaints only its own view.

    scripts/ros.sh python3 -m pytest -q real/laptop/test_console_video.py"""
import os
import sys

os.environ.update(QT_QPA_PLATFORM="offscreen", FLIGHT_NO_AUTO_AP="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5 import QtGui  # noqa: E402

import flight_console as fc  # noqa: E402
from test_console_checks import app, settle, win  # noqa: E402,F401 - fixtures


@pytest.fixture(autouse=True)
def _mute(monkeypatch):
    monkeypatch.setenv("FLIGHT_CONSOLE_MUTE", "1")     # undone after each test: the voice tests of other files need it off


def frame(v, w=1280, h=720):
    return np.full((h, w, 3), v, np.uint8)


def test_newest_frame_wins_and_one_signal_is_pending(app):  # noqa: F811
    src, n = fc.FrameSource(5600), []
    src.ready.connect(lambda: n.append(QtGui.QColor(src.img.pixel(5, 5)).red()))
    for v in (10, 20, 30):
        src.put_frame(frame(v))
    assert QtGui.QColor(src.img.pixel(5, 5)).red() == 30
    settle(app)
    assert set(n) <= {10, 30} and len(n) == 1  # a direct connection sees the first one at once, a queued one the last


def test_frame_is_scaled_before_the_gui_thread(app):  # noqa: F811
    src = fc.FrameSource(5600)
    src.want = (640, 360)
    a = frame(0)
    a[:, :, 2] = 200  # BGR: red
    src.put_frame(a)
    c = QtGui.QColor(src.img.pixel(300, 100))
    assert (src.img.width(), src.img.height()) == (640, 360) and (c.red(), c.green(), c.blue()) == (200, 0, 0)


def test_a_belly_frame_repaints_only_the_belly_view(app, win, monkeypatch):  # noqa: F811
    settle(app)
    got = []
    orig = win.paint_view
    monkeypatch.setattr(win, "paint_view", lambda name, *a: (got.append(name), orig(name, *a)))
    monkeypatch.setattr(win, "paint_compass", lambda *a: got.append("ball"))
    monkeypatch.setattr(win, "paint_topbar", lambda *a: got.append("top"))
    win.belly.put_frame(frame(90))
    settle(app)
    assert got == ["belly"]
    r = win.stage.rects()["belly"].center()
    assert QtGui.QColor(win.stage.grab().toImage().pixel(int(r.x()), int(r.y()) + 60)).red() == 90


def test_clicks_still_work_after_a_partial_repaint(app, win):  # noqa: F811
    win.stage.repaint()
    n = len(win.stage.hits)
    win.stage.update_view("belly")
    settle(app)
    assert len(win.stage.hits) == n and n >= 4


def test_newest_drops_the_ones_in_between(app):  # noqa: F811
    got = []
    r = fc.Newest(got.append)
    for k in range(5):
        r.put(k)
    settle(app)
    assert got == [4] and r.dropped == 4
    r.put(9)
    settle(app)
    assert got == [4, 9]


def test_map_track_cache_follows_the_list():
    m = fc.MapModel()
    pts = [(float(k), 0.0) for k in range(5)]
    assert m._poly("ekf", pts).size() == 5
    pts.append((9.0, 1.0))
    p = m._poly("ekf", pts)
    assert p.size() == 6 and (p.at(5).x(), p.at(5).y()) == (1.0, -9.0)
    del pts[:3]
    assert m._poly("ekf", pts).size() == 3
    assert m._poly("ekf", []).size() == 0
