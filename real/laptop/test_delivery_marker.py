"""Sheet B at the delivery place (pad.py BITS_B, mission_nav deliver_hover "marker": "B").

    scripts/ros.sh python3 -m pytest real/laptop/test_delivery_marker.py
    python3 real/laptop/test_delivery_marker.py      # table: how far off may the position be before B is not found

The real detector looks at rendered belly pictures (belly_calib.json lens) and the real MissionNav steers a simple drone. The sheet lies
at the true place; the drone's own position is wrong by a chosen vector. No ROS.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
for _p in ("scripts", "real/jetson"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import belly_flow  # noqa: E402
import mission_nav as mn  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node as on  # noqa: E402
import pad  # noqa: E402
from rth_pad import rays, render  # noqa: E402

RAY = rays(640)
ART = {k: cv2.imread(os.path.join(ROOT, "sim/rth/pad_A3%s.png" % s), 0) for k, s in (("A", ""), ("B", "_B"))}


def mission(**kw):
    t = {"type": "deliver_hover", "agl": 0.85, "settle_s": 0.8, "duration_s": 1.0, "action_name": "release", "marker": "B"}
    t.update(kw)
    return {"id": "m", "name": "m", "frame": "home_ned", "tasks": [t, {"type": "rth"}],
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.3, "max_agl_m": 2.5}}


def fly(err, sheet="B", yaw=0.4, h=1.05, seed=0, hide=None, secs=60.0, late=True, **kw):
    """err: true sheet place minus the place the drone thinks it is over at the start. Returns a dict.

    late: as on the drone, pos_supervisor.py writes attitude and height every 0.2 s (belly_flow.py reads the last file), the picture is
    0.05-0.10 s old when it is looked at, and the executive reads the result up to 0.1 s later."""
    rng = np.random.RandomState(seed)
    nav = mn.MissionNav(mission(**kw), payload_hook=lambda task, obs: "ok")
    det = pad.Detector("A3")
    det.want = "B"
    p, v, dt, fix, yr, spot = np.zeros(2), np.zeros(2), 0.05, None, 0.0, np.asarray(err, float)
    vz, ev, given, hist, doc, late_fix = 0.0, [], None, [], None, []
    phase = rng.randint(4)
    for k in range(int(secs / dt)):
        t = k * dt
        roll, pitch = .03 * math.sin(1.3 * t + seed), .03 * math.sin(1.7 * t)
        hist.append((roll, pitch, yaw, h, p.copy()))
        if not late or k % 4 == phase:
            doc = (hist[-1][:4], t)
        if k % 4 == 0 and sheet and doc is not None:
            ro, pi, ya, hh, pp = hist[-1 - (min(k, rng.randint(1, 3)) if late else 0)]
            g = np.clip(render(ART[sheet], RAY, hh, pad.rotation(ro, pi, ya), spot - pp).astype(float) * 0.7
                        + rng.normal(0, 5, (360, 640)), 0, 255).astype(np.uint8)
            (ro, pi, ya, hh), _ = doc
            new = det.update(g, hh, pad.rotation(ro, pi, ya), t) if not (hide and hide[0] <= t < hide[1]) else None
            late_fix.append((k + (rng.randint(0, 3) if late else 0), dict(new, t=t) if new and new["locked"] else None))
        while late_fix and late_fix[0][0] <= k:
            fix = late_fix.pop(0)[1]
        a = nav.step_exec({"t": t, "dt": dt, "pos_ned": (p[0], p[1], -h), "vel_ned": (v[0], v[1], 0.0), "yaw": yaw, "h": h,
                           "home": {"valid": True, "n": -5.0, "e": 0.0, "d": 0.0, "yaw": 0.0}, "bins": np.full(72, 800, np.uint16),
                           "bins_fresh": True, "fresh": True, "marker": fix, "vio_quality": 95, "vio_source": "lidar"})
        ev += a.get("events") or []
        if given is None and any("payload_hook" in e for e in ev):
            given = float(np.linalg.norm(spot - p))
        if a.get("request_rth"):
            return {"given": given, "t": t, "ev": ev, "reason": a.get("reason"), "far": float(np.linalg.norm(p))}
        c = np.array([a["vn"], a["ve"]], float) if a["mode"] == "vel_ned" else np.zeros(2)
        v += dt / 0.25 * (c - v)
        yr += dt / 0.2 * ((a["yaw_rate"] if a["mode"] == "vel_ned" else 0.0) - yr)
        vz += dt / 0.2 * ((a["vd"] if a["mode"] == "vel_ned" else 0.0) - vz)
        p, yaw, h = p + v * dt, mn.wrap_pi(yaw + yr * dt), h - vz * dt
    return {"given": given, "t": secs, "ev": ev, "reason": "time", "far": float(np.linalg.norm(p))}


def test_codes_of_the_two_sheets_cannot_be_mixed_up():
    rot = lambda s: [np.rot90(np.array(list(s)).reshape(4, 4), k) for k in range(4)]  # noqa: E731
    codes = {**pad.BITS, **pad.BITS_B}
    for a in codes:
        for b in codes:
            if a != b:
                assert min(int((rot(codes[a])[0] != r).sum()) for r in rot(codes[b])) >= 5, (a, b)


@pytest.mark.parametrize("name", ["A", "B"])
def test_detector_names_the_sheet(name):
    d = pad.Detector("A3")
    fix = d.update(render(ART[name], RAY, 1.0, pad.rotation(0, 0, .3), [.1, -.2]), 1.0, pad.rotation(0, 0, .3), 1.0)
    assert fix["sheet"] == name and set(fix["ids"]) <= set(pad.SHEETS[name]) and abs(fix["n"] - .1) < .02 and abs(fix["e"] + .2) < .02
    d.want = "B" if name == "A" else "A"
    assert d.update(render(ART[name], RAY, 1.0, pad.rotation(0, 0, .3), [.1, -.2]), 1.0, pad.rotation(0, 0, .3), 1.2) is None


@pytest.mark.parametrize("err", [(0.0, 0.0), (0.9, 0.5), (-1.1, 0.3), (0.2, -1.0)])
def test_delivers_over_the_sheet_although_the_position_is_wrong(err):
    r = fly(err)
    assert r["given"] is not None and r["given"] < 0.15, r


def test_no_sheet_nothing_delivered_and_the_drone_stayed():
    r = fly((0, 0), sheet=None)
    assert r["given"] is None and "not seen" in r["reason"] and r["far"] < 0.1 and r["t"] < 25.0, r


def test_a_refused_sheet_is_named_in_the_reason():
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())
    ex.state, ex._last_mission_action = oe.STATE_ACTIVE_MISSION, {"meta": {"marker": "B"}}
    b = {"n": 0.0, "e": 0.0, "locked": True, "frames": 20, "contrast": 90, "ids": [104], "sheet": "B"}
    ex.update_local_position(5.0, 0, 0, -1, 0, 0, 0, 0, dist_bottom=1.0, dist_bottom_valid=True)
    ex.update_marker_fix(5.0, b)
    o = ex._build_obs(5.0, 0.05)
    assert o["marker"] is None and o["marker_why"] == "attitude_stale"        # no attitude fed: never assume level
    ex.update_attitude(5.0, 0.0, 0.0)
    assert ex._build_obs(5.0, 0.05)["marker"]["ids"] == [104]
    nav = mn.MissionNav(mission())
    for k in range(400):
        nav._marker_step(k * .05, np.zeros(2), np.zeros(2), mn.wrap_pi(k * .05 * .26), None, "attitude_stale", False, [])
        r = nav._marker_step(k * .05, np.zeros(2), np.zeros(2), mn.wrap_pi(k * .05 * .26), None, None, False, [])[4]
        if r:
            break
    assert r and "attitude_stale" in r


def test_the_home_sheet_at_b_is_refused():
    assert fly((0.3, 0.0), sheet="A")["given"] is None


def test_sheet_lost_before_the_delivery_is_waited_for():
    r = fly((0.5, 0.3), hide=(2.0, 9.0))
    assert r["given"] is not None and r["given"] < 0.15 and r["t"] > 9.0, r


def test_without_marker_nothing_changes():
    r = fly((0.9, 0.5), marker=None)
    assert abs(r["given"] - math.hypot(.9, .5)) < 0.1 and not any("marker" in e for e in r["ev"])


def test_marker_name_is_checked():
    nav = lambda: mn.MissionNav(mission(marker="C"))  # noqa: E731
    with pytest.raises(Exception):
        nav()


def test_rth_never_gets_sheet_b():
    ex = oe.OffboardExecutive(config=oe.ExecConfig(pad_guidance_enabled=True), transport=oe.MockTransport())
    b = {"n": 0.0, "e": 0.0, "locked": True, "frames": 20, "contrast": 90, "ids": [104], "sheet": "B"}
    ex.update_pad_fix(1.0, b)
    assert ex._pad_fix is None
    ex.update_rth_perception(pad_fix=b)
    assert ex._pad_fix is None
    assert ex._pad_gate.evaluate(b, 1.0, 1.0, 0.0, 0.0, 1.0)[1] == "other_sheet"
    assert ex._pad_gate.evaluate(dict(b, sheet="A"), 1.0, 1.0, 0.0, 0.0, 1.0)[1] == "ok"
    assert ex.wants_marker() is None


def test_belly_camera_looks_while_a_delivery_asks_for_it():
    doc = {"t": 100.0, "state": "ACTIVE_MISSION", "armed": True, "mission": {"phase": "deliver_hover", "marker": "B"}}
    assert belly_flow._is_rth_landing_active(doc, now_wall=100.1)
    doc["mission"]["marker"] = None
    assert not belly_flow._is_rth_landing_active(doc, now_wall=100.1)


def test_far_sheet_and_single_glimpses_do_not_count():
    z, fix = np.zeros(2), {"n": 0.0, "e": 0.0, "frames": 3, "ids": [104]}
    nav, ev = mn.MissionNav(mission()), []
    nav._marker_step(0.0, z, z, 0.0, dict(fix, t=0.0, n=3.0), "ok", False, ev)
    assert nav._mk["tgt"] is None and "ignored" in ev[0]
    assert not nav._marker_step(0.2, z, z, 0.0, dict(fix, t=0.2), "ok", False, ev)[3]
    assert nav._marker_step(0.4, z, z, 0.0, dict(fix, t=0.4, frames=8), "ok", False, ev)[3]
    assert not nav._marker_step(1.2, z, z, 0.0, None, None, False, ev)[3]          # last picture 0.8 s old


@pytest.mark.parametrize("sheet,seen", [("B", True), ("A", False)])
def test_picture_to_executive_through_the_files(tmp_path, sheet, seen):
    """belly_flow.py (PadShmRunner) -> .pad_fix.json -> offboard_node.ingest_shm_files -> obs["marker"]"""
    f = {k: str(tmp_path / k) for k in ("off", "vio", "pad")}
    run = belly_flow.PadShmRunner(pad_shm_path=f["pad"], offboard_path=f["off"], vio_path=f["vio"])
    ex = oe.OffboardExecutive(config=oe.ExecConfig(), transport=oe.MockTransport())
    ex.state, ex._last_mission_action = oe.STATE_ACTIVE_MISSION, {"phase": "deliver_hover", "meta": {"marker": "B"}}
    assert ex.status(0.0)["mission"]["marker"] == "B"
    g, last, t0 = render(ART[sheet], RAY, 1.0, pad.rotation(0, 0, 0), [.2, .1]), {}, time.time()
    for k in range(5):
        t, w = 10.0 + .21 * k, t0 + .21 * k      # just over the 5 Hz limit
        with open(f["off"], "w") as fo:
            json.dump({"t": w, "state": "ACTIVE_MISSION", "armed": True, "mission": ex.status(t)["mission"]}, fo)
        with open(f["vio"], "w") as fo:
            json.dump({"t": w, "ekf_age": .01, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 1.0, "dist_bottom_valid": True, "age": .01}}}, fo)
        run.step(g, now_mono=t, now_wall=w)
        ex.update_attitude(t, 0.0, 0.0)
        ex.update_local_position(t, 0, 0, -1, 0, 0, 0, 0, dist_bottom=1.0, dist_bottom_valid=True)
        on.ingest_shm_files(ex, f["vio"], str(tmp_path / "none"), t, last, now_wall=w, pad_path=f["pad"])
    m = ex._build_obs(t, 0.05)["marker"]
    assert run.det_calls == 5 and (m is not None) == seen and ex._pad_fix is None
    if seen:
        assert abs(m["n"] - .2) < .03 and abs(m["e"] - .1) < .03 and m["frames"] == 5


if __name__ == "__main__":
    for late, r_m in [(q, m) for q in (False, True) for m in (0.5, 1.0, 1.3, 1.5)]:
        rs = [fly((r_m * math.cos(a), r_m * math.sin(a)), seed=i, late=late) for i, a in enumerate(np.arange(12) * math.radians(30) + .1)]
        g = [r["given"] for r in rs if r["given"] is not None]
        print("late" if late else "in time", "position wrong by %.1f m: delivered %2d of 12, over the sheet within %s cm, longest %.0f s" % (
            r_m, len(g), "%.0f" % (100 * max(g)) if g else "-", max(r["t"] for r in rs)))
