"""The checks panel of the flight console and the texts of preflight.py: problems first, nothing cut, nothing jumps.

    scripts/ros.sh python3 -m pytest -q real/laptop/test_console_checks.py

Offscreen, no Jetson, no FC. Why: until 2026-12-24 the results were a table whose text column was 33 px wide, and errors were cut
to their last 80-400 characters (docs/flight-console.md "Screen")."""
import os
import sys

os.environ.update(QT_QPA_PLATFORM="offscreen", FLIGHT_NO_AUTO_AP="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytest  # noqa: E402
from PyQt5 import QtWidgets  # noqa: E402

import flight_console as fc  # noqa: E402
import preflight as pf  # noqa: E402


@pytest.fixture(autouse=True)
def _mute(monkeypatch):
    monkeypatch.setenv("FLIGHT_CONSOLE_MUTE", "1")     # undone after each test: the voice tests of other files need it off


LONG = "ssh failed:\n" + "\n".join("line %d of the error with some words" % k for k in range(30)) + "\nLAST <b>&"
NOSPACE = "/very/long/path" * 20


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "SESS_DIR", str(tmp_path))
    monkeypatch.setattr(fc, "say", lambda *a, **k: None)
    for k in (fc.FrameSource, fc.Poller, fc.IrPoller, fc.FlightPoller):
        monkeypatch.setattr(k, "start", lambda self: None)
    w = fc.Main()
    w.timer.stop()
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    yield w
    w.close()
    w.deleteLater()


def results():
    ok = [pf.check("jetson", "Fine %d" % k, pf.OK, "good %d" % k) for k in range(20)]
    return ok[:10] + [pf.check("jetson", "Warned", pf.WARN, NOSPACE)] + ok[10:] + [
        pf.check("fc", "Note", pf.INFO, "for information"),
        pf.check("jetson", "Broken", pf.FAIL, LONG, fix="sync"),
        pf.check("fc", "Battery", pf.WARN, "15.0 V = 3.75 V/cell (4S), 2.1 A, 60 %")]


def cards(w):
    return [x for x in w.view._shown() if isinstance(x, fc.CheckCard)]


def settle(app):
    for _ in range(5):
        app.processEvents()


def test_problems_first_ok_folded(app, win):
    win.show_checks(True, results())
    settle(app)
    assert [c.c["name"] for c in cards(win)] == ["Broken", "Warned", "Battery"]
    assert "20 checks OK, 1 for information" in win.view.ok_btn.text() and win.view.ok_text.isHidden()
    win.view.ok_btn.click()
    settle(app)
    t = win.view.ok_text.toPlainText()
    assert "good 0" in t and "good 19" in t and "for information" in t


def test_full_text_reachable_and_not_cut(app, win):
    win.show_checks(True, results())
    settle(app)
    broken, warned, _ = cards(win)
    assert "LAST" not in broken.text.toPlainText() and "32 lines" in broken.more.text()
    for c in (broken, warned):
        c.more.click()
    settle(app)
    assert "line 0 of" in broken.text.toPlainText() and "LAST <b>&" in broken.text.toPlainText()
    assert NOSPACE in warned.text.toPlainText()
    for c in (broken, warned):  # all of it fits: nothing hidden below or to the right
        assert c.text.document().size().height() <= c.text.height() + 1
        assert c.text.document().size().width() <= c.text.viewport().width() + 1
        assert c.text.width() > 250
        assert c.geometry().right() <= win.view.scroll.viewport().width()


def test_fix_button_beside_the_problem(app, win, monkeypatch):
    got = []
    win.view.on_fix = got.append
    win.show_checks(True, results())
    settle(app)
    broken, warned, _ = cards(win)
    assert broken.fix.isVisible() and not warned.fix.isVisible()
    broken.fix.click()
    assert got == ["sync"]
    win.busy = True
    win.update_buttons()
    assert not broken.fix.isEnabled()


def test_copy_all_and_file_hold_everything(app, win):
    win.show_checks(True, results())
    win.view._copy()
    clip = app.clipboard().text()
    files = [f for f in os.listdir(win.slog.dir) if f.startswith("checks_")]
    assert len(files) == 1 and files[0] in win.view.file.text()
    saved = open(os.path.join(win.slog.dir, files[0]), encoding="utf-8").read()
    for text in (clip, saved):
        assert NOSPACE in text and "good 19" in text
        for ln in LONG.splitlines():
            assert ln in text
        assert text.index("Broken") < text.index("Warned") < text.index("good 0")


def test_live_update_keeps_place_open_text_and_selection(app, win):
    res = results()
    for k in range(6):
        res.append(pf.check("fc", "More %d" % k, pf.WARN, "text %d" % k))
    win.show_checks(True, res)
    settle(app)
    before = cards(win)
    before[0].more.click()
    settle(app)
    bar = win.view.scroll.verticalScrollBar()
    look = before[4]
    bar.setValue(look.y() - 10)
    look.text.selectAll()
    sel = look.text.textCursor().selectedText()
    i = res.index(before[1].c)      # above the visible part: gets much shorter, and good
    res[i]["level"], res[i]["detail"] = pf.OK, "short"
    win.view.changed(i)
    j = res.index(look.c)           # the selected one
    res[j]["detail"] = "another value"
    win.view.changed(j)
    k = next(n for n, c in enumerate(res) if c["name"] == "Fine 3")
    res[k]["level"], res[k]["detail"] = pf.FAIL, "went bad"
    win.view.changed(k)
    win.view.flush()
    settle(app)
    now = cards(win)
    assert now[:len(before)] == before and now[-1].c["name"] == "Fine 3"
    assert abs((look.y() - bar.value()) - 10) <= 1
    assert look.text.textCursor().selectedText() == sel
    assert before[1].badge.text() == "NOW OK" and before[0].open


def test_same_values_do_not_touch_the_text(app, win):
    win.show_checks(True, results())
    settle(app)
    c = cards(win)[0]
    n = []
    c.text.document().contentsChanged.connect(lambda: n.append(1))
    win.view.changed(win.checks.index(c.c))
    win.view.flush()
    assert not n


def test_a_crashed_run_is_not_ready(app, win):
    win.show_checks(True, [pf.check("link", "x", pf.OK, "")])
    assert "NOT READY" not in win.verdict.text()
    win.show_checks(False, "ValueError: boom\nTraceback ...\n" + LONG)
    settle(app)
    assert win.verdict.text().startswith("NOT READY")
    card = cards(win)[0]
    card.more.click()
    assert "boom" in card.text.toPlainText() and "LAST" in card.text.toPlainText()


def test_failed_fix_is_shown_in_full(app, win):
    win.show_checks(True, results())
    win.view.show_action("Sync", LONG)
    settle(app)
    top = cards(win)[0]
    assert "This Fix did not work: Sync" in top.text.toPlainText() and "LAST <b>&" in top.text.toPlainText()
    win.view.show_action(None)
    assert cards(win)[0].c["name"] == "Broken"


@pytest.mark.parametrize("w,h", [(1366, 768), (1920, 1080), (1920, 1165)])
def test_window_fits_the_screen(app, win, w, h):
    win.resize(w, h)
    settle(app)
    assert (win.width(), win.height()) == (w, h)
    assert win.log.mapTo(win, win.log.rect().bottomRight()).y() < h
    assert win.view.scroll.viewport().width() > 400


def test_full_page_goes_back_when_armed(app, win, monkeypatch):
    win.view.big.setChecked(True)
    settle(app)
    assert win.ctl_scroll.isHidden() and win.tabs.width() > 550
    monkeypatch.setattr(win, "_fresh", lambda: ({}, {}, {"arming_state": 2}, {}))
    try:
        win.tick()
    except Exception:  # noqa: BLE001 - the rest of tick() may want more than this stub: the switch comes first
        pass
    assert not win.view.big.isChecked() and not win.ctl_scroll.isHidden()


def test_messages_are_all_kept_on_disk(win):
    for k in range(1100):
        win.msg("message %d" % k)
    t = open(os.path.join(win.slog.dir, "messages.log"), encoding="utf-8").read()
    assert "message 0\n" in t and "message 1099\n" in t


# ---- preflight.py texts
def test_every_problem_gets_a_short_headline_and_a_to_do():
    for c in results() + [pf.check("fc", "Never heard of", lvl, d) for lvl in (pf.FAIL, pf.WARN) for d in ("", LONG, NOSPACE)]:
        if c["level"] in (pf.FAIL, pf.WARN):
            head, todo = pf.explain(c)
            assert head and todo and "\n" not in head and len(head) <= pf.HEADLINE_MAX + len(c["name"]) + 5, (c, head)


def test_slow_depth_is_not_called_slow_obstacles():
    head, _ = pf.explain(pf.check("jetson", "Obstacles -> FC", pf.WARN, "8.0 Hz (lidar 6.0 Hz, depth 1.5 Hz), nearest 149 cm"))
    assert "depth" in head and "1.5" in head


def test_a_crash_in_one_group_keeps_the_others(monkeypatch):
    def boom(*a, **k):
        raise ValueError("deep reason")
    monkeypatch.setattr(pf, "laptop_checks", lambda *a, **k: [pf.check("link", "L", pf.OK, "")])
    monkeypatch.setattr(pf, "jetson_checks", boom)
    res = pf.run_all(fc_on=False)
    assert any(c["name"] == "L" for c in res)
    bad = [c for c in res if c["level"] == pf.FAIL]
    assert bad and "deep reason" in bad[0]["detail"] and "in boom" in bad[0]["detail"]


def test_a_broken_read_of_the_fc_is_never_ready(monkeypatch):
    monkeypatch.setattr(pf, "laptop_checks", lambda: [])
    monkeypatch.setattr(pf, "jetson_checks", lambda: [])

    def broken(fc, log):
        raise OSError("device reports readiness to read but returned no data")
    monkeypatch.setattr(pf, "fc_checks", broken)
    r = pf.run_all(fc=object())
    assert [(c["name"], c["level"]) for c in r] == [("FC link", pf.FAIL)] and "returned no data" in r[0]["detail"]


def test_the_radio_verdict_looks_at_several_seconds():
    q = {"age": 0.5, "active": 10, "silent": 0, "level": "good", "text": "radio good: -53 dBm, 1 lost in 10 s", "advice": ""}
    assert pf.radio_video_check(q)["level"] == pf.OK                       # one lost packet is normal
    c = pf.radio_video_check(dict(q, level="bad", text="radio bad: -84 dBm", advice="Come closer"))
    assert c["level"] == pf.WARN and "Come closer" in c["detail"] and pf.explain(c)[0].startswith("The radio link is poor")
    assert "no packets for 140 s" in pf.radio_video_check(dict(q, age=140.0))["detail"]
