#!/usr/bin/env python3
"""wfb-ng link: statistics parser, shared settings, the two supervisors with a fake card, FEC of the real binaries.

    scripts/ros.sh python3 -m pytest -q real/laptop/test_wfb_link.py        # about 40 s, no radio, no root
"""
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import wfb_fec_sim as sim  # noqa: E402
import wfb_stats as ws  # noqa: E402

DRONE = os.path.join(REPO, "real", "jetson", "wfb_drone.sh")
GS = os.path.join(HERE, "wfb_gs.sh")

# /run/wfb-gs/video_rx.log of 2026-12-23, as wfb_rx wrote it: start, a normal second, a hit one, the radio pulled out
REAL_RX = """71459541\tPKT\t0:0:0:0:0:0:0:0:0:0:0:0:0
71459938\tSESSION\t0:1:4:6
71460489\tRX_ANT\t5825:3:20\t1\t104:-42:-41:-40:23:34:39
71460489\tRX_ANT\t5825:3:20\t0\t104:-41:-40:-39:23:34:39
71460489\tPKT\t105:140012:0:1:104:104:0:0:0:69:92000:102:0
2 packets lost
93938686\tRX_ANT\t5825:3:20\t1\t453:-40:-36:-33:23:34:39
93938686\tRX_ANT\t5825:3:20\t0\t453:-39:-37:-35:23:34:39
93938686\tPKT\t454:606231:0:1:453:453:2:0:0:303:388971:456:2
Error: socket error!
"""


def rx_log(t_end_ms, seconds=12, packets=440, lost=(), rssi=-53, snr=33, raw=4, mcs=3, fec="8:12", und=0, out=300):
    """Synthetic log in the real format; lost: indices of the seconds (0 = oldest) that lost 3 packets after FEC."""
    lines = ["%d\tSESSION\t0:1:%s" % (t_end_ms - seconds * 1000 - 500, fec)]
    for i in range(seconds):
        t = t_end_ms - (seconds - 1 - i) * 1000
        if packets:
            for a in (1, 0):
                lines.append("%d\tRX_ANT\t5825:%d:20\t%d\t%d:%d:%d:%d:%d:%d:%d" % (
                    t, mcs, a, packets, rssi - 3, rssi - a, rssi + 2, snr - 9, snr, snr + 5))
        n = 3 if i in lost else 0
        lines.append("%d\tPKT\t%d:%d:%d:1:%d:%d:%d:%d:0:%d:%d:%d:%d" % (
            t, packets, packets * 1300, und, packets, packets, raw, n, out if packets else 0,
            (out if packets else 0) * 1290, packets, raw))
        if n:
            lines.append("%d packets lost" % n)
    return "\n".join(lines) + "\n"


class TestStats(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def put(self, name, text):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(text)

    def q(self, now=1000.3):
        return ws.link_quality(self.dir, now=now)

    def test_real_lines(self):
        p = ws.parse(REAL_RX.splitlines())
        self.assertEqual(p["fec"], "4/6")
        self.assertEqual([s["packets"] for s in p["seconds"]], [0, 105, 454])
        last = p["seconds"][-1]
        self.assertEqual((last["recovered"], last["lost"], last["out"], last["frags"], last["frags_lost"]), (2, 0, 303, 456, 2))
        self.assertEqual(sorted((a["id"], a["rssi"], a["snr"], a["mcs"]) for a in last["ants"]), [(0, -37, 34, 3), (1, -36, 34, 3)])

    def test_good_link(self):
        self.put("video_rx.log", rx_log(1000000))
        q = self.q()
        self.assertEqual((q["level"], q["advice"], q["why"]), ("good", "", []))
        self.assertEqual((q["rssi"], q["snr"], q["packets"], q["lost"], q["fec"], q["mcs"]), (-53, 33, 440, 0, "8/12", 3))
        self.assertAlmostEqual(q["age"], 0.3, places=2)
        json.dumps(q)   # the console may pass it on

    def test_one_hit_second_is_still_good_more_is_not(self):
        for lost, want in (((8,), "good"), ((5, 8), "weak"), ((4, 6, 8, 10), "bad")):
            self.put("video_rx.log", rx_log(1000000, lost=lost))
            self.assertEqual(self.q()["level"], want, lost)
        self.assertIn("another network", self.q()["advice"])

    def test_far_away(self):
        self.put("video_rx.log", rx_log(1000000, rssi=-75))
        self.assertEqual(self.q()["level"], "weak")
        self.put("video_rx.log", rx_log(1000000, rssi=-84, snr=9))
        self.assertEqual(self.q()["level"], "bad")
        self.assertIn("closer", self.q()["advice"])

    def test_off_and_silent(self):
        self.assertEqual(self.q()["level"], "off")                 # no files at all
        self.put("video_rx.log", rx_log(1000000))
        self.assertEqual(self.q(now=1010.0)["level"], "off")       # the receiver stopped 10 s ago
        self.put("supervisor.log", "20:40:40 no RTL8812 card: waiting\n")
        self.assertIn("not on USB", self.q(now=1010.0)["text"])
        self.put("video_rx.log", rx_log(1000000, packets=0))
        self.assertIn("wfb mode", self.q()["advice"])              # receiver runs, nothing arrives
        # it was good until 4 s ago
        self.put("video_rx.log", rx_log(996000) + "".join(
            "%d\tPKT\t%s\n" % (t, ":".join("0" * 13)) for t in range(997000, 1001000, 1000)))
        q = self.q()
        self.assertEqual((q["level"], q["silent"]), ("bad", 4))

    def test_wrong_keys(self):
        self.put("video_rx.log", rx_log(1000000, und=440, out=0))
        self.assertIn("keys", self.q()["advice"])

    def test_card_refuses_every_packet(self):
        """2026-12-23 18:43:49-18:46:09: 140 s of '0:2:0:0:0:5:0' while iw called the card healthy."""
        self.put("video_rx.log", rx_log(1000000, packets=0))
        self.put("tun_tx.log", "Listen on 5801 for wlx0\n" + "".join(
            "%d\tTX_ANT\tff\t0:5:2:4:9\n%d\tPKT\t0:2:0:0:0:5:0\n5 packets dropped\n" % (t, t) for t in range(995000, 1001000, 1000)))
        q = self.q()
        self.assertEqual(q["level"], "bad")
        self.assertIn("refuses", q["text"])

    def test_one_end_changed_is_visible(self):
        self.put("video_rx.log", rx_log(1000000, mcs=1, fec="4:6"))
        q = self.q()
        self.assertEqual(q["level"], "good")   # it works: the receiver learns both from the radio
        self.assertIn("MCS 1", q["text"])
        self.assertIn("FEC 4/6", q["text"])

    def test_fec_found_when_the_session_line_left_the_tail(self):
        self.put("video_rx.log", rx_log(1000000, seconds=900))
        self.assertEqual(self.q()["fec"], "8/12")

    def test_garbage_does_not_raise(self):
        self.put("video_rx.log", "x\ty\tz\n12\tPKT\t1:2\n99\tRX_ANT\t5825\n\xff\n1000000\tPKT\t1:b:3\n" + rx_log(1000000)[:-37])
        self.put("tun_tx.log", "12\tPKT\t1\n")
        self.assertIn(self.q()["level"], ("good", "weak", "bad", "off"))

    def test_report(self):
        self.put("video_rx.log", rx_log(1000000, seconds=120, lost=(3, 50)))
        r = ws.report(self.dir)
        self.assertIn("2.0 min", r)
        self.assertIn("lost after FEC 3.0/min", r)


class TestSharedSettings(unittest.TestCase):
    def setUp(self):
        with open(DRONE) as f:
            self.drone = f.read()
        with open(GS) as f:
            self.gs = f.read()

    def default(self, txt, var):
        m = re.search(r"=\$\{%s:-([^}]+)\}" % var, txt)
        self.assertIsNotNone(m, var)
        return m.group(1)

    def test_same_defaults_on_both_ends(self):
        for var in ("WFB_CHANNEL", "WFB_MCS", "WFB_GI", "WFB_LINK_ID"):
            self.assertEqual(self.default(self.drone, var), self.default(self.gs, var), var)
        line = re.compile(r"^\s*RADIO=\((.*)\)", re.M)
        self.assertEqual(line.search(self.drone).group(1), line.search(self.gs).group(1))
        self.assertEqual(ws.expected(), {"mcs": 3, "fec": "8/12"})

    def test_install_template_pins_nothing(self):
        with open(os.path.join(REPO, "real", "jetson", "install_wfb.sh")) as f:
            txt = f.read()
        body = txt.split("cat > /etc/default/wfb-link <<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
        for ln in body.splitlines():
            self.assertTrue(ln.startswith("#"), ln)
        for var, val in re.findall(r"^#(WFB_\w+)=(\S+)", body, re.M):
            self.assertEqual(self.default(self.drone, var), val, var)


FAKE_TX = """#!/bin/bash
echo "Listen on 5801 for fake"
echo $$ >> "$FAKE/$(basename "$0").pids"
t=1000
while true; do
  t=$((t + 1000))
  if [ -e "$FAKE/refuse" ]; then printf '%s\\tPKT\\t0:2:0:0:0:5:0\\n' $t; else printf '%s\\tPKT\\t0:9:900:18:2000:0:0\\n' $t; fi
  /usr/bin/sleep 0.1
done
"""


class FakeCard(unittest.TestCase):
    """Runs the real scripts with a card made of files and a clock ten times faster (sleep 2 = 0.2 s)."""

    def setUp(self):
        self.dir = d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        self.bin = os.path.join(d, "bin")
        os.makedirs(self.bin)
        for tool in ("awk", "basename", "bash", "cat", "chmod", "cut", "date", "dirname", "getent", "grep", "head", "mkdir",
                     "nice", "ps", "readlink", "rm", "sed", "seq", "stat", "tail", "tr", "python3"):
            os.symlink(shutil.which(tool), os.path.join(self.bin, tool))
        self.net = os.path.join(d, "net")
        self.plug()
        self.log = os.path.join(d, "log")
        os.makedirs(self.log)
        with open(os.path.join(d, "key"), "w") as f:
            f.write("k")
        self.exe("id", '#!/bin/bash\n[ "$1" = -u ] && { echo 0; exit; }\necho tester\n')
        self.exe("sleep", '#!/bin/bash\nexec /usr/bin/sleep "$(/usr/bin/awk -v s="$1" \'BEGIN { print s / 10 }\')"\n')
        self.exe("nmcli", '#!/bin/bash\necho "nmcli $*" >> "$FAKE/calls"\n[ "$1" = -g ] && echo "10 (unmanaged)"\nexit 0\n')
        for c in ("modprobe", "systemctl"):
            self.exe(c, '#!/bin/bash\necho "%s $*" >> "$FAKE/calls"\n' % c)
        self.exe("ip", '#!/bin/bash\necho "ip $*" >> "$FAKE/calls"\n')
        self.exe("iw", """#!/bin/bash
echo "iw $*" >> "$FAKE/calls"
N=$FAKE/net/wlx0
case "$*" in
*info) echo "type $(cat "$FAKE/mode")"; echo "channel 165 (5825 MHz)" ;;
*"set monitor"*) echo monitor > "$FAKE/mode"; echo 803 > "$N/type"; rm -f "$FAKE/refuse"; echo 1 > "$N/carrier" ;;
*"type managed"*) echo managed > "$FAKE/mode"; echo 1 > "$N/type" ;;
*"set channel"*) n=$(cat "$FAKE/busy" 2>/dev/null || echo 0); [ "$n" -gt 0 ] && { echo $((n - 1)) > "$FAKE/busy"; echo busy >&2; exit 240; } ;;
esac
exit 0
""")
        with open(os.path.join(d, "mode"), "w") as f:
            f.write("managed\n")
        for b in ("wfb_tx", "wfb_rx", "wfb_tun"):
            self.exe(b, FAKE_TX)
        self.env = {"PATH": self.bin, "HOME": d, "USER": "tester", "SUDO_USER": os.environ.get("USER", "root"), "FAKE": d,
                    "WFB_SYSNET": self.net, "WFB_PROCNET": os.path.join(d, "proc"), "WFB_LOG": self.log,
                    "WFB_GS_LOG": self.log, "WFB_KEY": os.path.join(d, "key"), "WFB_BIN": self.bin, "WFB_NICE": "0"}

    def plug(self):
        n = os.path.join(self.net, "wlx0")
        os.makedirs(os.path.join(n, "device"))
        os.makedirs(os.path.join(n, "statistics"))
        drv = os.path.join(self.dir, "drivers", "rtl88x2eu")
        os.makedirs(drv, exist_ok=True)
        os.symlink(drv, os.path.join(n, "device", "driver"))
        for name, val in (("type", "1"), ("carrier", "1"), ("statistics/tx_dropped", "0")):
            with open(os.path.join(n, name), "w") as f:
                f.write(val + "\n")

    def exe(self, name, text):
        p = os.path.join(self.bin, name)
        with open(p, "w") as f:
            f.write(text)
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)

    def put(self, name, text):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(text + "\n")

    def read(self, name):
        try:
            with open(os.path.join(self.dir, name)) as f:
                return f.read()
        except OSError:
            return ""

    def run_script(self, args):
        self.out = open(os.path.join(self.dir, "out"), "w")
        p = subprocess.Popen(["bash"] + args, env=self.env, stdin=subprocess.DEVNULL, stdout=self.out,
                             stderr=subprocess.STDOUT, start_new_session=True)

        def end():
            try:
                os.killpg(p.pid, 9)
            except OSError:
                pass
            p.wait()
            self.out.close()
        self.addCleanup(end)
        return p

    def until(self, cond, timeout=12.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.05)
        self.fail("timeout; output:\n%s\ncalls:\n%s" % (self.read("out"), self.read("calls")[-1500:]))

    def pids(self, name):
        return self.read(name + ".pids").split()


class TestDroneScript(FakeCard):
    def test_starts_with_the_documented_settings_and_retries_a_busy_card(self):
        self.put("busy", "3")
        self.run_script([DRONE])
        self.until(lambda: len(self.pids("wfb_tx")) == 2 and self.pids("wfb_tun"))
        self.assertIn("video FEC 8/12 timeout 1 ms", self.read("out"))
        self.assertEqual(self.read("calls").count("set channel 165 HT20"), 4)

    def test_one_dead_process_is_replaced_alone(self):
        p = self.run_script([DRONE])
        self.until(lambda: self.pids("wfb_tun") and len(self.pids("wfb_tx")) == 2)
        time.sleep(0.5)
        os.kill(int(self.pids("wfb_tun")[0]), 9)
        self.until(lambda: len(self.pids("wfb_tun")) == 2)
        time.sleep(0.5)
        self.assertIsNone(p.poll())
        self.assertEqual(len(self.pids("wfb_tx")), 2, "the video must not restart with the tunnel")
        self.assertIn("a wfb process exited", self.read("out"))

    def test_refusing_card_ends_the_script_and_the_third_start_reloads_the_driver(self):
        for k in range(3):
            if k == 2:
                self.assertIn("2", self.read("log/resets"))
            p = self.run_script([DRONE])
            want = 2 * (k + 1)
            self.until(lambda: len(self.pids("wfb_tx")) == want)
            if k == 2:
                self.assertIn("reloading its driver", self.read("out"))
                self.assertIn("modprobe -r 8812eu", self.read("calls"))
                break
            self.put("refuse", "1")
            self.assertEqual(p.wait(12), 1)
            self.assertIn("refuses every packet", self.read("out"))

    def test_heat_guard(self):
        os.makedirs(os.path.join(self.dir, "proc", "wlx0"))
        therm = "rf_path: 0, thermal_value: 40, offset: 20, temperature: %d\nrf_path: 1, thermal_value: 0, offset: 20, temperature: 120"
        self.put("proc/wlx0/thermal_state", therm % 90)
        self.run_script([DRONE])
        self.until(lambda: "txpower 1000 -> 700" in self.read("out") and "txpower 700 -> 500" in self.read("out"), 15)
        self.put("proc/wlx0/thermal_state", therm % 70)
        self.until(lambda: "txpower 900 -> 1000" in self.read("out"), 15)
        self.assertIn("driver_drops 0", self.read("log/radio.log"))

    def test_bad_settings_are_refused(self):
        for var, val in (("WFB_VIDEO_K", "13"), ("WFB_VIDEO_T", "1ms"), ("WFB_NICE", "high"), ("WFB_TEMP_HOT", "x")):
            p = subprocess.run(["bash", DRONE], env=dict(self.env, **{var: val}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
            self.assertNotEqual(p.returncode, 0, var)


class TestGroundScript(FakeCard):
    def test_only_the_fake_programs_can_start(self):
        """Without this the tests run the real wfb_tun -t wfb-gs beside the live service (2026-12-24)."""
        os.remove(os.path.join(self.bin, "wfb_tun"))
        p = self.run_script([GS, "run"])
        self.assertNotEqual(p.wait(10), 0)
        self.assertIn("missing wfb_tun", self.read("out"))

    def test_refusing_card_is_set_up_again_without_a_replug(self):
        p = self.run_script([GS, "run"])
        self.until(lambda: len(self.pids("wfb_rx")) == 2 and self.pids("wfb_tx"))
        time.sleep(0.6)
        self.assertEqual(len(self.pids("wfb_rx")), 2, self.read("out"))
        self.put("refuse", "1")
        self.until(lambda: "setting it up again" in self.read("out"))
        self.until(lambda: len(self.pids("wfb_rx")) == 4)
        self.assertEqual(self.read("out").count("setting monitor mode"), 2)
        self.assertIsNone(p.poll())
        self.assertEqual(len(self.pids("wfb_tun")), 1, "the tunnel interface must stay: open connections live on it")

    def test_replug(self):
        self.run_script([GS, "run"])
        self.until(lambda: len(self.pids("wfb_rx")) == 2)
        shutil.rmtree(os.path.join(self.net, "wlx0"))
        self.until(lambda: "no RTL8812 card" in self.read("out"))
        self.put("mode", "managed")
        self.plug()
        self.until(lambda: len(self.pids("wfb_rx")) == 4)

    def test_second_supervisor_waits_for_the_first(self):
        a = self.run_script([GS, "run", "--channel", "149"])
        self.until(lambda: self.read("log/supervisor.pid").strip() == str(a.pid))
        first = self.out
        self.run_script([GS, "run"])
        self.until(lambda: "already running" in self.read("out"))
        self.assertEqual(self.read("log/supervisor.pid").strip(), str(a.pid))
        os.killpg(a.pid, 15)
        a.wait(5)
        first.close()
        self.until(lambda: "supervisor up: channel 165" in self.read("out"))


@unittest.skipIf(None in [sim.find_bin(b) for b in ("wfb_tx", "wfb_rx", "wfb_keygen")], "wfb-ng is not built here")
class TestRealFec(unittest.TestCase):
    """wfb_tx -D (packets to UDP instead of a card) and wfb_rx -a, the binaries the link uses."""

    def last_packet_lost(self, tx_t):
        """A frame of 3 packets, the last one lost on air. Returns how long the receiver needs for it, in s, or None."""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sim.find_bin("wfb_keygen")], cwd=tmp, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p_in, p_agg = sim._port(), sim._port()
            air, sink, src = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(3))
            for s in (air, sink):
                s.bind(("127.0.0.1", 0))
                s.settimeout(0.5)
            procs = [subprocess.Popen([sim.find_bin("wfb_rx"), "-K", "gs.key", "-a", str(p_agg), "-u",
                                       str(sink.getsockname()[1]), "-i", "7669"], cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
                     subprocess.Popen([sim.find_bin("wfb_tx"), "-K", "drone.key", "-u", str(p_in), "-D", str(air.getsockname()[1]),
                                       "-k", "8", "-n", "12", "-T", str(tx_t), "-i", "7669", "wlan0"], cwd=tmp,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
            try:
                time.sleep(0.4)
                for i in range(3):
                    src.sendto(b"%d" % i + bytes(1000), ("127.0.0.1", p_in))
                t0, big, got = time.time(), 0, {}
                air.settimeout(0.02)
                sink.settimeout(0.001)
                while time.time() - t0 < 0.4:
                    try:
                        d = air.recv(4096)
                        if len(d) > 1000:
                            big += 1
                        if not (len(d) > 1000 and big == 3):   # the third data packet never arrives
                            air.sendto(d, ("127.0.0.1", p_agg))
                    except socket.timeout:
                        pass
                    try:
                        got[sink.recv(4096)[:1]] = time.time() - t0
                    except socket.timeout:
                        pass
                self.assertIn(b"1", got)
                return got.get(b"2")
            finally:
                for p in procs:
                    p.kill()
                    p.wait()
                for s in (air, sink, src):
                    s.close()

    def test_timeout_repairs_the_last_packet_of_a_frame(self):
        self.assertIsNone(self.last_packet_lost(0), "without -T it waits for the next frame")
        dt = self.last_packet_lost(1)
        self.assertIsNotNone(dt)
        self.assertLess(dt, 0.1)


class TestSim(unittest.TestCase):
    def test_airtime(self):
        self.assertAlmostEqual(sim.airtime(1400, 3) * 1e6, 550, delta=15)
        self.assertGreater(sim.airtime(1400, 1), 1.6 * sim.airtime(1400, 3))

    def test_no_loss_no_freeze(self):
        old = dict(sim.CHANNELS["good"])
        sim.CHANNELS["good"].update(pv=0, pt=0, per_min=1e-6)
        try:
            r = sim.simulate(minutes=0.5)
        finally:
            sim.CHANNELS["good"].update(old)
        self.assertEqual((r["lost_min"], r["freezes_min"], r["frozen_pct"]), (0, 0, 0))

    def test_new_settings_beat_the_old_ones(self):
        a = sim.simulate(4, 6, tx_t=0, channel="bad", minutes=6)
        b = sim.simulate(8, 12, tx_t=1, channel="bad", minutes=6)
        self.assertLess(b["freezes_min"], a["freezes_min"])
        self.assertLess(b["p95"], a["p95"] + 1)
        self.assertLess(b["air"], a["air"] + 4)


if __name__ == "__main__":
    unittest.main()
