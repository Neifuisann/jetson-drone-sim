#!/usr/bin/env python3
"""Live video path: belly_cam.sh (slices, fallback to the plain encoder), bench_ctl.py (relay process, client choice,
IR encoder arguments) and the header tools of video_bench.py. No camera, no Jetson: gst-launch-1.0 is a stub.

    python3 -m pytest -q real/laptop/test_video_link.py
"""
import importlib.util
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
JETSON = os.path.join(HERE, "..", "jetson")
CAM = os.path.join(JETSON, "belly_cam.sh")

STUB = r"""#!/bin/bash
# records the call; behaves like an encoder that knows slices (STUB=ok), refuses them (refuse), hangs (hang),
# or accepts the test pictures but dies on the camera (die)
echo "$*" >> "$STUB_LOG"
case "$*" in
  *videotestsrc*)
    [ "$STUB" = refuse ] && { echo "no property slice-header-spacing" >&2; exit 1; }
    [ "$STUB" = hang ] && exec sleep 60
    for a in "$@"; do case "$a" in location=*) echo data > "${a#location=}" ;; esac; done
    exit 0 ;;
esac
[ "$STUB" = die ] && exit 1
exec sleep 60
"""


def load_bench_ctl():
    spec = importlib.util.spec_from_file_location("bench_ctl_video_test", os.path.join(JETSON, "bench_ctl.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class TestBellyCam(unittest.TestCase):
    def cam(self, stub, calls, timeout=8.0, **env):
        """Run belly_cam.sh until the stub was called `calls` times; -> the calls"""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("gst-launch-1.0", STUB), ("flock", "#!/bin/bash\nexit 0\n")):
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
                os.chmod(os.path.join(d, name), 0o755)
            log = os.path.join(d, "calls")
            with open(os.path.join(d, "mode"), "w") as f:
                f.write(env.pop("mode", "ap") + "\n")
            e = dict(os.environ, PATH=d + ":" + os.environ["PATH"], STUB=stub, STUB_LOG=log, BELLY_DEV="/dev/null",
                     BELLY_REC="0", BELLY_FLOW="1", V4L2CTL="/nonexistent", HOME=d, DRONE_MODE_FILE=os.path.join(d, "mode"),
                     WFB_TUN_PATH=os.path.join(d, "no-tun"), BELLY_ENC_OK_FILE=os.path.join(d, "enc_ok"), **env)
            # a copy next to no belly_flow.py, so no tracker is started
            with open(CAM) as f, open(os.path.join(d, "belly_cam.sh"), "w") as g:
                g.write(f.read())
            p = subprocess.Popen(["bash", os.path.join(d, "belly_cam.sh")], env=e, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                t_end, out = time.monotonic() + timeout, []
                while time.monotonic() < t_end and len(out) < calls:
                    time.sleep(0.05)
                    if os.path.exists(log):
                        with open(log) as f:
                            out = f.read().splitlines()
                return out
            finally:
                os.killpg(p.pid, 9)
                p.wait()

    def test_slices_after_a_good_probe(self):
        c = self.cam("ok", 2, BELLY_SLICE_ROWS="6")
        self.assertIn("videotestsrc", c[0])
        for x in c[:2]:
            self.assertIn("bit-packetization=false slice-header-spacing=480 ", x)
        self.assertIn("v4l2src", c[1])
        self.assertIn("iframeinterval=8 idrinterval=8", c[1])
        self.assertIn("bitrate=1200000", c[1])
        self.assertIn("tcpserversink host=127.0.0.1 port=5612", c[1])   # the floor tracker's branch

    def plain(self, line):
        self.assertIn("v4l2src", line)
        self.assertNotIn("slice", line)
        self.assertIn("maxperf-enable=1 ! h264parse", line)
        self.assertIn("tcpserversink host=127.0.0.1 port=5612", line)

    def test_refused_goes_back_to_the_plain_encoder(self):
        self.plain(self.cam("refuse", 2, BELLY_SLICE_ROWS="6")[1])

    def test_hanging_probe_is_cut(self):
        t0 = time.monotonic()
        self.plain(self.cam("hang", 2, timeout=20, BELLY_SLICE_ROWS="6")[1])
        self.assertLess(time.monotonic() - t0, 14)

    def test_two_short_runs_drop_the_slices(self):
        c = self.cam("die", 4, timeout=12, BELLY_SLICE_ROWS="6")
        self.assertIn("slice-header-spacing", c[2])
        self.plain(c[3])

    def test_four_ends_in_all_drop_the_slices_too(self):
        """An encoder that dies every half minute never has a short run, and each end costs the floor tracker 2 s."""
        c = self.cam("die", 6, timeout=20, BELLY_SHORT_S="0", BELLY_SLICE_ROWS="6")
        self.assertIn("slice-header-spacing", c[4])       # c[0] is the probe
        self.plain(c[5])

    def test_no_slices_by_default(self):
        """With slices the Nano's encoder loses 1.3 MB/s: 1.9 GB after 26 min on 2026-12-24, and VIO restarted."""
        self.plain(self.cam("ok", 1)[0])

    def test_extra_properties_and_radio_rate(self):
        c = self.cam("ok", 2, mode="wfb", BELLY_ENC_EXTRA="poc-type=2", BELLY_SLICE_ROWS="6")
        self.assertIn("slice-header-spacing=480 poc-type=2 ! h264parse", c[1])
        self.assertIn("bitrate=2000000", c[1])


class TestClient(unittest.TestCase):
    def setUp(self):
        self.bc = load_bench_ctl()

    def test_second_poller_does_not_take_the_video(self):
        bc = self.bc
        bc.note_client("192.168.55.100")
        for ip in ("10.43.0.7", "192.168.55.100", "10.43.0.7"):
            bc.note_client(ip)
            self.assertEqual(bc.active_client()[0], "192.168.55.100")

    def test_new_path_after_the_old_one_went_silent(self):
        bc = self.bc
        bc.CLIENT_HOLD = 0.1
        bc.note_client("192.168.55.100")
        time.sleep(0.15)
        bc.note_client("10.43.0.7")
        self.assertEqual(bc.active_client()[0], "10.43.0.7")
        time.sleep(0.15)
        bc.note_client("127.0.0.1")     # a local probe never does
        self.assertEqual(bc.active_client()[0], "10.43.0.7")

    def test_remote_replaces_local_at_once(self):
        self.bc.note_client("127.0.0.1")
        self.bc.note_client("10.43.0.7")
        self.assertEqual(self.bc.active_client()[0], "10.43.0.7")

    def test_ir_encoder_args(self):
        bc = self.bc
        self.assertEqual(bc.IR_SLICE_MB, 0)     # slices lose memory on the Nano
        real = bc.os.path.exists
        bc.os.path.exists = lambda p: True if p == "/etc/nv_tegra_release" else real(p)
        try:
            a = bc._ir_gst_args("10.5.0.1", 5601, 600, 320)
            b = bc._ir_gst_args("10.5.0.1", 5601, 600, 0)
        finally:
            bc.os.path.exists = real
        self.assertIn("slice-header-spacing=320", a)
        self.assertIn("iframeinterval=8", a)
        self.assertNotIn("", a)
        self.assertEqual([x for x in a if "slice" not in x and "packetization" not in x], b)


class TestRelay(unittest.TestCase):
    def run_relay(self, own_process):
        bc = load_bench_ctl()
        with tempfile.TemporaryDirectory() as d:
            bc.BELLY_IN_PORT, bc.BELLY_OUT_PORT, bc.WFB_TUN = free_port(), free_port(), os.path.join(d, "wfb-tun")
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            rx.bind(("127.0.0.1", bc.BELLY_OUT_PORT))
            rx.settimeout(0.5)
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            child, fd = bc._start_relay(own_process=own_process)

            def through(tag, tries=1):
                for _ in range(tries):
                    tx.sendto(tag, ("127.0.0.1", bc.BELLY_IN_PORT))
                    try:
                        while rx.recv(2000) != tag:
                            pass
                        return True
                    except socket.timeout:
                        pass
                return False

            try:
                self.assertFalse(through(b"nobody listens"))
                os.write(fd, b"127.0.0.1\n")
                self.assertTrue(through(b"first", tries=20))
                want = [b"%04d" % i + b"x" * 1300 for i in range(60)]   # two I-frames at once, in order, none lost
                for w in want:
                    tx.sendto(w, ("127.0.0.1", bc.BELLY_IN_PORT))
                self.assertEqual([rx.recv(2000) for _ in want], want)
                os.write(fd, b"-\n")
                time.sleep(0.3)
                self.assertFalse(through(b"client gone"))
                os.write(fd, b"127.0.0.1\n")
                open(bc.WFB_TUN, "w").close()        # radio comes up: port 5602 belongs to wfb_tx
                time.sleep(0.4)
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.bind(("127.0.0.1", bc.BELLY_IN_PORT))
                s.close()
                os.unlink(bc.WFB_TUN)
                self.assertTrue(through(b"again", tries=20))
            finally:
                if own_process:
                    child.stdin.close()              # what a killed bench_ctl.py leaves behind: end of file
                    self.assertEqual(child.wait(timeout=3), 0)
                else:
                    os.close(fd)
                    child.join(timeout=3)
                    self.assertFalse(child.is_alive())
                rx.close()
                tx.close()

    def test_own_process(self):
        self.run_relay(True)

    def test_thread_fallback(self):
        self.run_relay(False)

    def test_restarted_when_it_dies(self):
        bc = load_bench_ctl()
        bc.BELLY_IN_PORT, bc.BELLY_OUT_PORT, bc.WFB_TUN = free_port(), free_port(), "/nonexistent/wfb-tun"
        started = []
        real = bc._start_relay

        def start(own_process=True):
            started.append(real(own_process))
            return started[-1]
        bc._start_relay = start
        bc.note_client("127.0.0.1")
        threading.Thread(target=bc.belly_relay, daemon=True).start()
        t_end = time.monotonic() + 8
        while not started and time.monotonic() < t_end:
            time.sleep(0.05)
        started[0][0].kill()
        while len(started) < 2 and time.monotonic() < t_end:
            time.sleep(0.05)
        self.assertEqual(len(started), 2)
        started[1][0].stdin.close()
        started[1][0].wait(timeout=3)


class TestBenchHeaders(unittest.TestCase):
    def test_nal_round_trip(self):
        sys.path.insert(0, HERE)
        import video_bench as vb
        bits = "0" * 40 + vb._ue(0) + vb._ue(17) + "1" + "0" * 30
        nal = vb._nal(0x67, bits)
        self.assertNotIn(b"\0\0\0", nal)
        r = vb._Bits(nal)
        self.assertEqual(r.s[:len(bits)], bits)
        r.p = 40
        self.assertEqual((r.ue(), r.ue(), r.u(1)), (0, 17, 1))

    def test_loss_model(self):
        import video_bench as vb
        pk = [[bytes(1400)] * 10 for _ in range(400)]
        for burst in (1.0, 4.0):
            out, _link, _hurt = vb.schedule(pk, 0, 10.0, 3.0, burst, 0.0, 0.0, 1)
            self.assertAlmostEqual(1 - len(out) / 4000.0, 0.03, delta=0.015)


if __name__ == "__main__":
    unittest.main()
