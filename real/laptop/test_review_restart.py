"""Programs that die, start late or are stopped in flight (fault hunt of 2026-12-24, second round).

Old code for comparison: REVIEW_JETSON_DIR=<folder> pytest real/laptop/test_review_restart.py
"""
import os
import re
import struct
import subprocess
import sys
from unittest import mock

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JET = os.environ.get("REVIEW_JETSON_DIR", os.path.join(ROOT, "real/jetson"))
sys.path[:0] = [JET, os.path.join(ROOT, "real/jetson"), os.path.join(ROOT, "real/loopclose")]
import offboard_exec as oe  # noqa: E402
import offboard_node as on  # noqa: E402

ARMED, DISARMED = 2, 1


class Fc:
    """The FC as offboard_exec.py sees it."""

    def __init__(self, saved=None, join=True):
        self.ex, self.t = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False)), 100.0
        if join:
            self.ex.join_flight(saved)

    def tell(self, n, e, h=1.2, arm=ARMED, landed=False, armed_time=7, rst=0, dt=0.1):
        self.t += dt
        self.ex.update_status(self.t, arm, 2, armed_time=armed_time)
        self.ex.update_land_detected(self.t, landed)
        self.ex.update_local_position(self.t, n, e, -h, 0.0, 0.0, 0.0, 0.3, True, True, True, True, dist_bottom=h, dist_bottom_valid=True,
                                      xy_reset_counter=rst)
        self.ex.update_obstacles(self.t, [800] * 72)
        return self

    def home(self):
        h = self.ex.home
        return (round(h["n"], 2), round(h["e"], 2)) if h["valid"] else None


def flown():
    """Armed at (0.5, 0), flown 6 m north."""
    f = Fc()
    f.tell(0.5, 0.0, 0.2, arm=DISARMED, landed=True)
    f.tell(0.5, 0.0, 0.2, landed=True)
    for i in range(61):
        f.tell(0.5 + i * 0.1, 0.0)
    assert f.home() == (0.5, 0.0)
    return f


def again(f, **kw):
    g = Fc(saved=f.ex.export_flight(f.t))
    g.t = f.t + 4.0
    for _ in range(5):
        g.tell(6.7, 0.0, **kw)
    return g


def test_start_in_flight_does_not_make_this_spot_home():
    f = Fc()
    for _ in range(20):
        f.tell(9.0, 2.0)
    assert f.home() is None
    f.ex.start_rth(f.t)
    assert f.ex.state not in ("ENTERING", "ACTIVE_RTH")
    f.tell(9.0, 2.0, 0.2, landed=True)                       # put down at B: still not home
    assert f.home() is None
    f.tell(9.0, 2.0, 0.2, arm=DISARMED, landed=True)
    f.tell(9.0, 2.0, 0.2, landed=True)                       # the next flight is a normal one
    assert f.home() == (9.0, 2.0)


def test_restart_in_flight_takes_home_and_the_way_back():
    f = flown()
    g = again(f)
    assert g.home() == (0.5, 0.0)
    assert len(g.ex.breadcrumbs.points) == len(f.ex.breadcrumbs.points) > 10
    assert g.ex.state == "IDLE" and g.ex.export_flight(g.t) is not None


@pytest.mark.parametrize("kw", [dict(armed_time=8), dict(rst=1)])
def test_saved_home_of_another_flight_or_frame_is_refused(kw):
    assert again(flown(), **kw).home() is None


def test_saved_home_is_refused_after_a_jump_or_when_broken():
    f = flown()
    s = f.ex.export_flight(f.t)
    for bad in (dict(s, pos=[30.0, 0.0]), dict(s, t=f.t - 1000), dict(s, home={}), dict(s, crumbs=None), {}, [1]):
        g = Fc(saved=bad)
        g.t = f.t + 4.0
        g.tell(6.7, 0.0).tell(6.7, 0.0)
        assert g.home() is None, bad


def test_start_while_armed_on_the_ground_is_home():
    f = Fc(saved=dict(flown().ex.export_flight(100.0), armed_time=3))
    for _ in range(3):
        f.tell(2.0, 1.0, 0.2, landed=True)
    assert f.home() == (2.0, 1.0)


def test_manual_home_ends_the_wait():
    f = Fc().tell(9.0, 2.0)
    assert f.ex.set_home(f.t)[0] and f.home() == (9.0, 2.0)
    assert f.ex.export_flight(f.t) is not None


def test_node_saves_and_reads_the_flight():
    src = open(on.__file__).read()
    assert "executive.join_flight(_read_json_safe(flight_file)" in src and "write_status_atomic(flight_file, fl)" in src
    raw = bytearray(88)
    raw[:4] = b"\x00\x01\x00\x00"
    struct.pack_into("<QQ", raw, 4, 11, 22)
    raw[28] = ARMED
    p = on.parse_vehicle_status_v4_cdr(bytes(raw))
    assert (p["timestamp"], p["armed_time"], p["arming_state"]) == (11, 22, ARMED)


def test_saved_flight_is_plain_json(tmp_path):
    f, p = flown(), str(tmp_path / "x" / "f.json")
    assert oe.write_status_atomic(p, f.ex.export_flight(f.t))
    g = Fc(saved=on._read_json_safe(p))
    g.t = f.t + 2.0
    assert g.tell(6.5, 0.0).home() == (0.5, 0.0)


# ---------------------------------------------------------------- vio_bench.sh
BENCH = open(os.path.join(JET, "vio_bench.sh")).read()


def agent_loop(tmp_path, agent, secs):
    """The agent part of vio_bench.sh with a stand-in agent (it lives in tmp_path/starts, one line per start)."""
    m = re.search(r"\n\t: > /data/xrce_agent\.log\n(\t\(set \+e;.*?\n\tdone[^\n]*\) &\n)", BENCH, re.S)
    exe = tmp_path / "MicroXRCEAgent"
    exe.write_text("#!/bin/bash\necho start >> %s/starts\n%s\n" % (tmp_path, agent))
    exe.chmod(0o755)
    sh = ("RT=; PX4_DEV=x; : > /data/xrce_agent.log\n" + m.group(1)).replace("/data/", str(tmp_path) + "/")
    p = subprocess.Popen(["bash", "-c", "set -e\n%s\nsleep %f; trap '' TERM; kill -TERM 0" % (sh, secs)], start_new_session=True,
                         env=dict(os.environ, PATH="%s:%s" % (tmp_path, os.environ["PATH"])), stdout=subprocess.DEVNULL)
    p.wait(timeout=secs + 10)
    return len((tmp_path / "starts").read_text().split())


def test_agent_starts_again_after_it_had_a_session(tmp_path):
    n = agent_loop(tmp_path, "echo session established; exec sleep 5.5", 9.0)
    assert n == 2


def test_running_agent_is_left_alone(tmp_path):
    assert agent_loop(tmp_path, "echo session established; exec sleep 60", 6.0) == 1


def test_the_flight_programs_are_started_again():
    for node in ("pos_supervisor.py", "offboard_node.py", "obstacle_px4.py", "ydlidar_s2.py", "px4_imu_to_ros.py"):
        assert re.search(r"^\s*keep python3 /scripts/%s" % re.escape(node), BENCH, re.M), node
    assert re.search(r"^\s*keep /usr/local/bin/px4_imu_to_ros ", BENCH, re.M)
    assert BENCH.index("\nkeep() {") < BENCH.index("\n\t\tkeep ")


# ---------------------------------------------------------------- bench_ctl.py, vio_autostart.py
def stack(armed, age=0.1):
    return {"age": age, "fc": {"status": {"age": 0.1, "arming_state": 2 if armed else 1}}}


def test_armed_drone_refuses_apply_and_stop(tmp_path):
    import bench_ctl as bc
    rec = mock.Mock(active=lambda: False)
    calls = []
    with mock.patch.object(bc, "sh", side_effect=lambda c, **k: calls.append(c) or (0, "")), \
            mock.patch.object(bc, "USER_STOP", str(tmp_path / "stop")), mock.patch.object(bc, "APPLY_MARK", str(tmp_path / "mark")), \
            mock.patch.object(bc, "DATA", str(tmp_path)), mock.patch.object(bc, "container_running", return_value=False), \
            mock.patch.object(bc.subprocess, "Popen") as popen:
        for st, ok in ((stack(True), False), (stack(True, age=30.0), True), (stack(False), True), (None, True)):
            with mock.patch.object(bc, "state_file", return_value=st):
                del calls[:]
                popen.reset_mock()
                assert bc.Vio().stop(rec)[0] is ok and bool(calls) is ok
                assert os.path.exists(str(tmp_path / "stop")) is ok
                assert bc.Vio().apply({"mode": "flight"}, rec)[0] is ok and popen.called is ok
                if os.path.exists(str(tmp_path / "stop")):
                    os.remove(str(tmp_path / "stop"))


def autostart(answers, tmp_path):
    """main() with these answers from Docker, 2 s apart; how often it applied, and at which tick."""
    import vio_autostart as va
    applied, it = [], iter(answers)
    clock = {"t": 1000.0}

    def nap(_s):
        clock["t"] += 60.0
        ticks.append(1)
        if len(ticks) >= len(answers):
            raise SystemExit
    ticks = []
    with mock.patch.object(va, "container_running", side_effect=lambda: next(it)), mock.patch.object(va.time, "sleep", nap), \
            mock.patch.object(va.time, "monotonic", lambda: clock["t"]), mock.patch.object(va, "d430_present", return_value=True), \
            mock.patch.object(va, "ctl_up", return_value=True), mock.patch.object(va, "recent_apply", return_value=False), \
            mock.patch.object(va, "depth_supervisor_settled", return_value=True), mock.patch.object(va, "settings", return_value=({}, "x")), \
            mock.patch.object(va, "NO_AUTOSTART", str(tmp_path / "no")), mock.patch.object(va, "USER_STOP", str(tmp_path / "stop")), \
            mock.patch.object(va, "apply", side_effect=lambda b: applied.append(len(ticks)) or {"ok": True}), \
            mock.patch.object(sys, "argv", ["vio_autostart.py"]):
        with pytest.raises(SystemExit):
            va.main()
    return applied


def test_autostart_does_not_restart_on_a_silent_docker(tmp_path):
    assert autostart([False, True, True, None, None, None, None, True, False, True, False, False, True], tmp_path) == [0]
    assert autostart([False, True, False, False, False, True], tmp_path) == [0, 4]      # really gone: started again
    assert autostart([None, None, False, True], tmp_path) == [2]


def test_docker_without_an_answer_is_unknown():
    import vio_autostart as va
    err = subprocess.CalledProcessError
    with mock.patch.dict(sys.modules, {"bench_ctl": mock.Mock(_docker_status=lambda: None)}):
        for out, want in ((dict(return_value=b"true\n"), True), (dict(return_value=b"false\n"), False),
                          (dict(side_effect=subprocess.TimeoutExpired("docker", 10)), None),
                          (dict(side_effect=err(1, "docker", b"Error: No such object: drone-ros-vio")), False),
                          (dict(side_effect=err(1, "docker", b"Cannot connect to the Docker daemon")), None)):
            with mock.patch.object(va.subprocess, "check_output", **out):
                assert va.container_running() is want


def test_rth_may_start_after_our_own_setpoints_stopped():
    """The FC wants Offboard, flies in Position and shows a failsafe: that is our restart, nothing else."""
    for wanted, nav, ok in ((oe.NAV_OFFBOARD, oe.NAV_POSCTL, True), (oe.NAV_POSCTL, oe.NAV_POSCTL, False), (oe.NAV_OFFBOARD, 18, False)):
        f = flown()
        f.ex.update_status(f.t, ARMED, nav, failsafe=True, nav_wanted=wanted)
        f.ex.start_rth(f.t)
        f.ex.step(f.t)
        assert ("FC failsafe" not in str(f.ex.last_reason)) is ok, (wanted, nav, f.ex.last_reason)


# ---------------------------------------------------------------- pos_supervisor.py
def supervisor_home(heights, joined, saved=False):
    """update_home_anchor() of the lidar thread, one scan per height; -> (scans the home picture got, is the take-off spot known)."""
    import ast
    import math
    import time
    import types
    src = open(os.path.join(JET, "pos_supervisor.py")).read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "update_home_anchor")
    body = "\n".join("    " + ln for ln in ast.get_source_segment(src, fn).splitlines())
    got, am = [], types.SimpleNamespace(start_known=True)
    env = dict(math=math, time=time, ha_err_n=[0], ha_snap=[None], ta_snap=[None], trail_anchor=None, auto_map=am, scan_frame=lambda t: None,
               a=types.SimpleNamespace(state_file="/nowhere/x.json"), os=os,
               home_anchor=types.SimpleNamespace(reset=lambda: None, status=dict, on_scan=lambda *a: got.append(a[4]), grid=saved or None,
                                                 load=lambda *a: saved),
               fcs={"status": {"arming_state": ARMED, "_arm_epoch": 1, "_joined": joined, "_m": time.monotonic()}})
    exec("def outer():\n    ha_epoch = ground_epoch = air_epoch = ha_file_epoch = ha_look_epoch = None\n    ha_file = '/nowhere/p.npz'\n%s\n    return update_home_anchor\nf = outer()" % body, env)
    for h in heights:
        env["f"](0.0, [1], (0, 0, 0, 0, 0, 0, 0, 0, 0, h))
    return got, am.start_known


def test_supervisor_started_in_the_air_takes_no_home_picture():
    assert supervisor_home([1.2, 1.2, 0.2, 1.2], True) == ([], False)            # also not after a landing at B
    assert supervisor_home([0.2, 1.2, 1.2], True) == ([0.2, 1.2, 1.2], True)     # armed already, but on the ground
    assert supervisor_home([1.2, 1.2], False) == ([1.2, 1.2], True)              # it saw the arming
    assert supervisor_home([0.3, 1.2], True, saved=True) == ([0.3, 1.2], False)  # over a box: the saved picture says it has flown


def test_status_knows_a_joined_flight():
    src = open(os.path.join(JET, "pos_supervisor.py")).read()
    line = re.search(r'd\["_joined"\] = (.*)', src).group(1)
    st, out = {}, []
    for arm, tm in ((2, 5), (2, 5), (1, 5), (2, 9), (2, 9)):
        d = {"arming_state": arm, "armed_time": tm}
        new_arm = arm == 2 and (st.get("arming_state") != 2 or st.get("armed_time") != tm)
        d["_joined"] = eval(line, {"d": d, "prev": st, "new_arm": new_arm})
        out.append(d["_joined"])
        st = d
    assert out == [True, True, False, False, False]


def test_home_picture_survives_a_restart(tmp_path):
    import numpy as np
    from home_anchor import HomeScanAnchor
    p = str(tmp_path / "h.npz")
    ang = np.radians(np.arange(0, 360, 1.5))
    r = np.minimum(3.0 / np.maximum(np.abs(np.cos(ang)), 1e-6), 2.0 / np.maximum(np.abs(np.sin(ang)), 1e-6))      # a 6 x 4 m room
    r[20:32] = 1.6                                          # and something in it, so that it looks the same from one side only
    room = np.column_stack((r * np.cos(ang), r * np.sin(ang)))
    a = HomeScanAnchor()
    assert not a.save(p, 77)                                # nothing to save yet
    for i in range(40):
        a.on_scan(i * 0.17, room, (1.0, 2.0), 0.0, 1.2, 0.0, True)
    a.force_finish()
    assert a.save(p, 77) and not a.save(p, 0)
    b = HomeScanAnchor()
    assert not b.load(p, 78) and not b.load(p, 0) and not b.load(p + "x", 77) and b.grid is None
    assert b.load(p, 77) and b.centre == a.centre
    for i in range(30):                                     # over the same spot, the EKF 0.4 m wrong
        b.on_scan(100 + i * 0.17, room, (1.4, 2.0), 0.0, 1.2, 0.0, True)
    s = b.status()
    assert s["ok"] and abs(s["err_n"] - 0.4) < 0.08 and abs(s["err_e"]) < 0.08


def test_dead_camera_does_not_end_the_stack_in_flight(tmp_path):
    import json
    st = tmp_path / ".vio_px4.json"
    fn = re.search(r"\nfc_armed\(\) \{\n.*?\n\}\n", BENCH, re.S).group(0).replace("/dev/shm/drone_vio", str(tmp_path))
    part = re.search(r"\n(\tif ! kill -0 \"\$RS_PID\".*?\n\tfi\n)", BENCH, re.S).group(1)

    def go():
        t = tmp_path / "out"
        with open(str(t), "w") as f:
            p = subprocess.Popen(["bash", "-c", "set -e\ntrue & RS_PID=$!; wait $RS_PID\n%s\n%s\necho ON" % (fn, part)], stdout=f)
        return p, t
    p, _ = go()                                                       # no state file: ends as before
    assert p.wait(timeout=5) == 1
    st.write_text(json.dumps({"fc": {"status": {"arming_state": 2, "nav_state": 2}}}))
    p, out = go()
    with pytest.raises(subprocess.TimeoutExpired):
        p.wait(timeout=2.5)
    st.write_text(json.dumps({"fc": {"status": {"arming_state": 2, "nav_state": 2, "age": 30.0}}}))     # the FC link is dead too
    assert p.wait(timeout=5) == 1 and "going on without the camera" in out.read_text()
