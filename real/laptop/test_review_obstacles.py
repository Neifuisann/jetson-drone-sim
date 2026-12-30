"""The drone must not fly or start on obstacle data that is old, empty or never measured (review of 2026-12-24).

Before: with the lidar dead the filter counted every bin up to 8 m and the drone reached the wall; an almost empty depth picture read as a
working camera; the pre-flight kept showing the last line of a dead process; a synced script was not in use and nothing said so; an angle
the lidar never measured read as clear; a crashed node stayed dead until the next Start VIO.
"""
import ast
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop")]
import bench_ctl as bc  # noqa: E402
import flight_console as fc  # noqa: E402
import obstacle_px4 as op  # noqa: E402
import preflight as pf  # noqa: E402
from test_adversarial_drivers import _FakeRosEnv, _pack_ydlidar_packet  # noqa: E402
from test_adversarial_sensors import _build_cdr1_image, _run_obstacle_px4_harness  # noqa: E402

UNK, NB = op.UNKNOWN, op.NB


# ---- 1: a bin nobody measures any more
def feed(f, val, t0, seconds, dt=0.1, **kw):
    out = []
    for t in np.arange(t0, t0 + seconds - 1e-6, dt):
        out.append((float(t), int(f.update(np.full(NB, val, np.uint16), 0.0, float(t), **kw)[0])))
    return out


def test_unknown_bin_is_held_then_unknown_and_never_reads_further():
    f = op.ObstacleFilter()
    feed(f, 120, 0.0, 1.0)
    got = feed(f, UNK, 1.0, 5.0)
    assert [v for t, v in got if t < 1.45] == [120] * 5
    assert all(v == UNK for t, v in got if t > 1.55), got


def test_silent_lidar_makes_its_bins_unknown_at_once():
    f = op.ObstacleFilter()
    feed(f, 120, 0.0, 1.0)
    assert feed(f, UNK, 1.0, 0.1, lidar_lost=True)[0][1] == UNK
    f = op.ObstacleFilter()                     # what the depth camera still knows stays
    obs = np.full(NB, UNK, np.uint16)
    obs[0] = 150
    out = f.update(obs, 0.0, 1.0, lidar_lost=True)
    assert out[0] == 150 and (out[1:] == UNK).all()


def test_one_lost_lidar_packet_does_not_stop_the_drone():
    f = op.ObstacleFilter()
    feed(f, 801, 0.0, 1.0)                                       # last value at 0.9 s
    got = feed(f, UNK, 1.0, 1.0, dt=0.05)
    assert all(v == 801 for t, v in got if t < 1.2)              # one lidar turn: 0.17 s
    assert all(v == UNK for t, v in got if t > 1.3)


def pictures(tmp_path, picture, seconds=3.0, lidar_until=99.0):
    """obstacle_px4.main() with a clear lidar at 6 Hz and depth at 10 Hz; -> [(t, state file, bins sent)]."""
    path, log = str(tmp_path / "obs.json"), []

    def drive(h):
        class Scan(object):
            angle_min, angle_increment, ranges = -math.pi, math.radians(1.0), [3.0] * 360
        rng, n0, last = np.random.default_rng(1), h.clock_ns[0], -9.0
        for i in range(int(seconds * 10)):
            t = i * 0.1
            h.clock_ns[0] = n0 + int(t * 1e9)
            if t < lidar_until and t - last >= 0.16:
                last = t
                h.subs["/scan"](Scan())
            h.clock_ns[0] += int(0.06e9)
            du = picture(rng, t).astype(np.uint16)
            h.subs["/camera/depth/image_rect_raw"](_build_cdr1_image(480, 640, "16UC1", du.tobytes()))
            time.sleep(0.1)                                      # the state file is written on the wall clock
            for _p, cb in h.timers:
                cb()
            with open(path) as fh:
                log.append((t, json.load(fh), list(h.published[-1].distances)))
    _run_obstacle_px4_harness(["--state-file", path], drive)
    return log


def noisy_wall(rng, _t):
    return 4000 + rng.integers(0, 40, (480, 640))


def test_node_with_a_dead_lidar_sends_unknown_behind(tmp_path):
    log = pictures(tmp_path, noisy_wall, lidar_until=1.0)
    t, o, bins = log[8]
    assert o["lidar"] and o["lidar_on"] and bins[36] == 300
    for t, o, bins in log:
        if t > 1.7:
            assert not o["lidar"] and bins[36] == UNK, (t, bins[36])
    assert log[-1][2][0] < UNK                                   # ahead the depth camera goes on


# ---- 2: an almost empty picture is no picture
@pytest.mark.parametrize("share", [0.0, 0.002, 0.012])
def test_almost_empty_depth_picture_is_no_picture(tmp_path, share):
    def picture(rng, t):
        d = noisy_wall(rng, t)
        return d if t < 1.0 else np.where(rng.random(d.shape) < share, d, 0)
    log = pictures(tmp_path, picture, seconds=2.2)
    assert log[8][1]["depth"] is True
    assert log[-1][1]["depth"] is False and log[-1][1]["depth_on"] is True
    assert log[-1][1]["depth_few"] > 5


def test_the_emptiest_flown_pictures_still_count(tmp_path):
    # 4 % was the lowest fill in the logs of flights #12 and #15-#17
    log = pictures(tmp_path, lambda rng, t: np.where(rng.random((480, 640)) < 0.04, noisy_wall(rng, t), 0), seconds=1.5)
    assert all(o["depth"] for t, o, _b in log if t > 0.3)


# ---- 3: old lines and missing sensors in the pre-flight
LOG = ("published 15.0 Hz (depth 15.0), stalls 0, reopens 0\n"
       "[INFO] [1.0] [ydlidar_s2]: 6.1 Hz, 330 pts/rev, 100 packets, 0 bad, motor 100 %\n"
       "[init]: successful initialization in 0.1 seconds\n[TIME]: 0.01 seconds total\n")


@pytest.fixture
def vio_log(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "DATA", str(tmp_path))
    monkeypatch.setitem(bc._LOG, "ino", None)
    p = tmp_path / "vio_live.log"
    p.write_text(LOG)
    clock = [time.time()]
    monkeypatch.setattr(bc.time, "time", lambda: clock[0])
    return p, clock


def test_dead_camera_lidar_and_openvins_do_not_read_as_good(vio_log):
    p, clock = vio_log
    ch = bc.cam_health()
    assert (ch["pub_hz"], ch["lidar_pts"], ch["initialised"]) == (15.0, 330, True)
    clock[0] += 9.0                                              # between two lines of a healthy lidar
    assert bc.cam_health()["pub_hz"] == 15.0 and bc.cam_health()["lidar_pts"] == 330
    clock[0] += 51.0
    with open(str(p), "a") as f:
        f.write("some other line\n")
    ch = bc.cam_health()
    assert (ch["pub_hz"], ch["lidar_pts"], ch["initialised"]) == (0.0, 0, False)
    with open(str(p), "a") as f:
        f.write(LOG)                                             # and back
    ch = bc.cam_health()
    assert (ch["pub_hz"], ch["lidar_pts"], ch["initialised"]) == (15.0, 330, True)


OBS = {"age": 0.1, "rate_hz": 9.0, "lidar_hz": 6.0, "depth_hz": 7.0, "lidar": True, "depth": True, "depth_on": True, "bins": [300] * 72}


@pytest.mark.parametrize("change, level", [({}, "ok"), ({"depth": False}, "fail"), ({"lidar": False}, "fail"),
                                           ({"depth": False, "depth_on": False}, "ok")])
def test_missing_depth_or_lidar_fails_the_preflight(monkeypatch, change, level):
    for name, val in {
            "_static_info": lambda units: {"usb": "8086:0ad", "img": "x", "d430_speed": 5000, "units": {u: True for u in units},
                                           "belly": False, "running": True},
            "system": lambda: {"disk_free_gb": 10.0, "temp_c": 45.0, "load": 1.0}, "wifi_addr": lambda: "10.43.0.1",
            "agent_state": lambda: {"session": True, "errors": 0},
            "cam_health": lambda: {"pub_hz": 15.0, "stalls": 0, "usb": "3.2", "usb2_fallback": False, "initialised": True, "ov_alive": True},
            "state_file": lambda name: dict(OBS, **change) if name == ".obstacles.json" else None,
            "read_json": lambda path: {"mode": "flight", "lidar": True, "supervisor": True, "t": 1.0}}.items():
        monkeypatch.setattr(bc, name, val)
    assert [c["level"] for c in bc.checks() if c["name"] == "Obstacles -> FC"] == [level]
    # the console's live table says the same
    rows = {}
    src = open(fc.__file__).read()
    code = src[src.index('        o = fl.get("obstacles")', src.index("def _refresh_live_table")):]
    code = "if 1:\n" + code[:code.index("        elif fl.get(\"running\")")]
    exec(code, dict(vars(fc)), {"fl": {"obstacles": dict(OBS, **change), "vio_args": {"lidar": True}}, "updates": rows})
    assert rows["Obstacles -> FC"][0] == level


# ---- 4: scripts synced after their process started
def jetson(monkeypatch, synced, procs, now=100000):
    def ssh(cmd, timeout=15):
        assert "date +%s" in cmd and "%Z %n" in cmd
        files = ["F %d %s" % (synced.get(f, now - 90000), f) for f in cmd.split("%Z %n'")[1].split("2>")[0].split()]
        return 0, "\n".join([str(now)] + files + ["%7d %s" % (now - t, a) for t, a in procs]) + "\n"
    monkeypatch.setattr(pf, "ssh", ssh)


VIO = "docker run -t --init --rm --name drone-ros-vio --env-file data/.ros_env_1 --entrypoint /bin/bash"
BELLY = "python3 /home/x/drone_ws/scripts/belly_flow.py --port 5010 --size 640x360"
LOOP = "flock -n /run/lock/belly_flow.lock sh -c while true; do python3 '/home/x/drone_ws/scripts/belly_flow.py' --port"
CTL = "/usr/bin/python3 -u /home/x/drone_ws/scripts/bench_ctl.py"


def test_a_process_older_than_its_script_is_named(monkeypatch):
    procs = [(50000, VIO), (50000, BELLY), (40000, LOOP), (50000, CTL)]
    jetson(monkeypatch, {}, procs)
    assert pf.old_processes() == []
    jetson(monkeypatch, {"scripts/obstacle_px4.py": 60000}, procs)
    (txt, fix), = pf.old_processes()
    assert "VIO" in txt and "obstacle_px4.py" in txt and "Start VIO again" in txt and fix == "start_vio"
    jetson(monkeypatch, {"scripts/pad.py": 60000}, procs)
    (txt, fix), = pf.old_processes()
    assert "belly tracker" in txt and "pad.py" in txt and "restart belly-cam" in txt and fix == "sync"
    jetson(monkeypatch, {"scripts/bench_ctl.py": 60000}, procs)
    assert [f for _t, f in pf.old_processes()] == ["sync"]
    # the loop around the tracker is older than the tracker it restarted: that is fine
    jetson(monkeypatch, {"scripts/pad.py": 60000}, [(61000, BELLY), (40000, LOOP)])
    assert pf.old_processes() == []
    monkeypatch.setattr(pf, "ssh", lambda cmd, timeout=15: (255, "no route"))
    assert pf.old_processes() is None


def test_old_process_command_runs_in_a_real_shell(tmp_path, monkeypatch):
    os.makedirs(str(tmp_path / "drone_ws" / "scripts"))
    (tmp_path / "drone_ws" / "scripts" / "pad.py").write_text("")
    seen = []

    def ssh(cmd, timeout=15):
        p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           env=dict(os.environ, HOME=str(tmp_path)))
        seen.append(p.stdout)
        return p.returncode, p.stdout
    monkeypatch.setattr(pf, "ssh", ssh)
    assert pf.old_processes() is not None
    assert re.search(r"^F \d+ scripts/pad\.py$", seen[0], re.M) and re.search(r"^ *\d+ \S", seen[0], re.M)


def test_every_module_the_synced_scripts_import_is_compared():
    synced = {loc for loc, _r in pf.SYNCED}
    assert len(synced) == len(pf.SYNCED)
    here = {f[:-3]: "real/jetson/" + f for f in os.listdir(os.path.join(ROOT, "real/jetson")) if f.endswith(".py")}
    here["gpu"] = "real/jetson/gpu/accel.py"
    missing = set()
    for loc in synced:
        if loc.endswith(".py"):
            for n in ast.walk(ast.parse(open(os.path.join(ROOT, loc)).read())):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                missing |= {here[m.split(".")[0]] for m in names if m.split(".")[0] in here} - synced
    assert not missing


# ---- 5: angles the lidar did not measure
def turn(ydl_node, sample, lost=()):
    """One turn in packets of 40 samples; sample(deg) -> mm (0 = no echo); -> the published scan."""
    step = 0.73
    a = np.arange(0.0, 359.9, step)
    pk = [_pack_ydlidar_packet(1, 0.0, 0.0, [(100, sample(0.0))])]
    for i in range(0, len(a), 40):
        if i // 40 not in lost:
            pk.append(_pack_ydlidar_packet(0, a[i], a[i:i + 40][-1], [(100, sample(x)) for x in a[i:i + 40]]))
    ydl_node.fmt = 3
    for t, data in ((10.0, b"".join(pk)), (10.165, pk[0])):
        ydl_node.buf += bytearray(data)
        ydl_node._parse(t)
    return ydl_node.pub.msgs[-1]


def lidar_node(ydl):
    from unittest import mock
    with mock.patch.object(ydl, "open_serial", return_value=99), mock.patch.object(ydl.threading, "Thread"):
        n = ydl.YdlidarS2()
    n.pwm = None
    return n


def scan_bins(m):
    return op.lidar_bins(m.ranges, m.angle_min, m.angle_increment, 0.0, 0.0, 1.2, mount_z=0.17, rmin=0.5, floor_margin=0.25, kth=3)


def test_unmeasured_angles_are_not_clear():
    with _FakeRosEnv():
        import ydlidar_s2 as ydl
        m = turn(lidar_node(ydl), lambda d: 0)                                   # nothing in reach anywhere
        assert np.isposinf(m.ranges).all() and (scan_bins(m) == 801).all()
        m = turn(lidar_node(ydl), lambda d: 0, lost=(4,))                        # one packet lost: 29 deg
        b = scan_bins(m)
        assert 24 <= np.isnan(m.ranges).sum() <= 32 and 4 <= (b == UNK).sum() <= 6 and (b[b != UNK] == 801).all()
        m = turn(lidar_node(ydl), lambda d: 60 if 100 < d < 180 else 0)          # tape on the lens at 6 cm
        assert (scan_bins(m) == UNK).sum() >= 14
        # walls and open space side by side leave no hole
        m = turn(lidar_node(ydl), lambda d: 1500 if int(d / 30) % 2 else 0)
        assert (scan_bins(m) != UNK).all()


def test_scan_message_takes_nan():
    msgs = pytest.importorskip("sensor_msgs.msg")
    m = msgs.LaserScan()
    m.ranges = [float("nan"), float("inf"), 1.0]
    assert math.isnan(m.ranges[0])


def test_lidar_thread_survives_a_bad_packet():
    with _FakeRosEnv():
        import ydlidar_s2 as ydl
        n = lidar_node(ydl)
        calls = []

        def parse(now):
            calls.append(now)
            if len(calls) == 1:
                raise ValueError("bad packet")
            n.running = False
        n._parse = parse
        r, w = os.pipe()
        n.fd, n.running = r, True
        os.write(w, b"x")
        n._close_fd = lambda: None
        real_read = os.read
        ydl.os.read, saved = (lambda fd, k: (real_read(fd, k), os.write(w, b"y"))[0]), real_read
        try:
            n._reader()
        finally:
            ydl.os.read = saved
        assert len(calls) == 2


# ---- 7: a crashed node comes back, and the stack still stops cleanly
def bench_function():
    src = open(os.path.join(ROOT, "real/jetson/vio_bench.sh")).read()
    fn = re.search(r"\nkeep\(\) \{\n.*?\n\}\n", src, re.S)
    assert fn, "no restart loop in vio_bench.sh"
    trap = re.search(r"(# --- cleanup.*?\ntrap [^\n]+TERM[^\n]*)", src, re.S)
    for node in ("ydlidar_s2.py", "obstacle_px4.py"):
        assert re.search(r"^\s*keep python3 /scripts/%s" % re.escape(node), src, re.M), node
    return fn.group(0), trap.group(1)


def test_crashed_node_is_started_again_and_a_stop_leaves_nothing(tmp_path):
    fn, trap = bench_function()
    node, log = tmp_path / "node.py", tmp_path / "log"
    node.write_text("import os, signal, sys, time\n"
                    "open(%r, 'a').write('start %%d\\n' %% os.getpid())\n"
                    "signal.signal(signal.SIGTERM, lambda *a: (open(%r, 'a').write('parked\\n'), sys.exit(0)))\n"
                    "time.sleep(0.2 if open(%r).read().count('start') < 3 else 60)\nsys.exit(1)\n" % ((str(log),) * 3))
    p = subprocess.Popen(["bash", "-c", "set -e\n%s\nkeep %s %s --opt\n%s\nsleep 60 &\nwait $!\n" % (fn, sys.executable, node, trap)],
                         start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 15 and (not log.exists() or log.read_text().count("start") < 3):
            time.sleep(0.05)
        took = time.time() - t0
        assert log.read_text().count("start") == 3 and 2.0 < took < 10.0
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)                            # docker stop: only the first process gets it
        assert "NODE EXITED" in p.communicate(timeout=5)[0]
        time.sleep(1.5)
        txt = log.read_text()
        assert txt.count("start") == 3 and txt.count("parked") == 1
        with pytest.raises(OSError):
            os.killpg(p.pid, 0)                                  # nobody left in the group
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass


# ---- 1 and 7: the console says it
def said(obstacles, armed=2, seconds=5.0):
    m, out = fc.RthVoiceMonitor(), []
    v = {"age": 0.1, "fc": {"status": {"arming_state": armed, "age": 0.1}, "land": {"landed": False}}}
    for t in np.arange(100.0, 100.0 + seconds, 0.1):
        out += [(round(float(t) - 100.0, 1),) + c[:2] for c in m.update(None, v, float(t), obstacles(t - 100.0))]
    return [c for c in out if c[1] in ("lidar_silent", "obs_none")]


def test_voice_when_lidar_or_all_obstacle_data_is_gone():
    good = {"age": 0.1, "lidar": True, "lidar_on": True, "depth": True}
    assert not said(lambda t: good)
    c = said(lambda t: dict(good, lidar=t < 1.0))
    assert c[0][1] == "lidar_silent" and "Lidar" in c[0][2] and 2.0 < c[0][0] < 3.0
    assert not said(lambda t: dict(good, lidar=not 1.0 < t < 1.9))                # one late turn
    assert not said(lambda t: dict(good, lidar=False, lidar_on=False))            # flown without a lidar
    assert not said(lambda t: None, armed=1)
    for gone in (None, dict(good, age=5.0)):
        c = said(lambda t: gone)
        assert c[0][1] == "obs_none" and "No obstacle data" in c[0][2]


def post_scan(dist, width, bearing_deg, wall=3.0, n=360, noise=0.0, seed=0):
    """n beams from -180 deg, counter-clockwise: a round post of this width in front of a round wall."""
    a = -math.pi + np.arange(n) * 2 * math.pi / n
    off = np.angle(np.exp(1j * (a - math.radians(bearing_deg))))
    r = np.full(n, wall)
    r[np.abs(off) <= math.asin(min(1.0, width / 2 / dist))] = dist
    return r + np.random.default_rng(seed).normal(0, noise, n) if noise else r


def flown_bins(r, pair=0.15, n=360):
    return op.lidar_bins(r, -math.pi, 2 * math.pi / n, 0.0, 0.0, 1.2, mount_z=0.17, rmin=0.5, floor_margin=0.25, kth=3, pair_m=pair)


def test_thin_post_beside_the_drone_is_seen():
    for bearing in np.arange(-180.0, 180.0, 3.7):
        b = flown_bins(post_scan(1.0, 0.06, bearing, noise=0.01))
        k = int(round((-bearing % 360) / 5)) % 72
        assert min(b[(k - 1) % 72], b[k], b[(k + 1) % 72]) < 110, bearing
        assert (b < 250).sum() <= 2                            # the post only, the wall stays where it is
    # both sides of the seam at 180 deg
    r = np.full(360, 3.0)
    r[0] = r[-1] = 1.0
    assert flown_bins(r)[36] == 100


def test_one_lone_beam_is_still_no_object():
    r = np.full(360, 3.0)
    r[100] = 1.0
    assert (flown_bins(r) >= 299).all()
    r = np.full(360, np.inf)
    r[[100, 101]] = 1.0, 1.4                                   # neighbours, but not the same thing
    assert (np.sort(flown_bins(r))[2:] == 801).all()


def test_pair_rule_only_makes_bins_nearer():
    rng = np.random.default_rng(3)
    for _ in range(200):
        r = rng.uniform(0.2, 10.0, 360)
        r[rng.random(360) < 0.2] = np.inf
        r[rng.random(360) < 0.1] = np.nan
        old, new = flown_bins(r, 0.0), flown_bins(r)
        assert (new <= old).all() and ((new == UNK) == (old == UNK)).all() and ((new == 801) == (old == 801)).all()


def test_node_uses_the_pair_rule():
    src = open(op.__file__).read()
    assert '"--lidar-pair", type=float, default=0.15' in src and "pair_m=a.lidar_pair" in src
