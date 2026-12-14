"""Linux, no ROS or camera: python3 -m unittest real.laptop.test_vio_watchdog"""
import io
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
import vio_watchdog

# Real processes and signals, but the owner can only signal its own dummy child.
DUMMY = r"""
import os, signal, sys, time
mode = sys.argv[1]
def interrupt(*args):
    os.write(1, b"INT\n")
    if mode == "stubborn":
        return
    if mode == "slow":
        sys.stdin.readline()
    sys.exit(0)
signal.signal(signal.SIGINT, interrupt)
os.write(1, b"ready\n")
if mode == "crash":
    sys.exit(7)
time.sleep(10)  # bounded even if the test fails
sys.exit(99)
"""


class WatchdogTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name + "/reset"

    def start(self, mode="fast"):
        owner = subprocess.Popen(
            [sys.executable, vio_watchdog.__file__, sys.executable, "-c", DUMMY, mode],
            env=dict(os.environ, VIO_RESET_FIFO=self.path),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.addCleanup(owner.__exit__, None, None, None)
        self.expect(owner, b"ready")
        return owner

    def expect(self, owner, line):
        self.assertTrue(select.select([owner.stdout], [], [], 5)[0], line)
        self.assertEqual(owner.stdout.readline().strip(), line)

    def finished(self, owner, status):
        self.assertEqual(owner.wait(timeout=6), 0)  # return to the shell loop
        self.assertIn(b"OpenVINS exit status %d\n" % status, owner.stdout.read())
        self.assertFalse(os.path.exists(self.path))

    def reset(self, owner):
        self.assertTrue(vio_watchdog.request_reset(self.path))
        self.expect(owner, b"INT")

    def test_rapid_replacement_outlives_old_deadline(self):
        first = self.start()
        start = time.monotonic()
        self.reset(first)
        self.finished(first, 0)
        replacement = self.start()
        self.assertLess(time.monotonic() - start, 3.0)
        time.sleep(3.1)  # the old name-based SIGKILL would have fired
        self.reset(replacement)
        self.finished(replacement, 0)

    def test_slow_exit_discards_duplicate_request(self):
        first = self.start("slow")
        self.reset(first)
        self.assertTrue(vio_watchdog.request_reset(self.path))
        first.stdin.write(b"exit\n")
        self.finished(first, 0)
        replacement = self.start()
        self.reset(replacement)
        self.finished(replacement, 0)

    def test_stubborn_original_is_reaped_before_replacement(self):
        first = self.start("stubborn")
        start = time.monotonic()
        self.reset(first)
        self.finished(first, -signal.SIGKILL)
        self.assertGreaterEqual(time.monotonic() - start, 3.0)
        replacement = self.start()
        self.reset(replacement)
        self.finished(replacement, 0)

    def test_crash_and_missing_owner_do_not_queue_a_reset(self):
        self.finished(self.start("crash"), 7)
        with redirect_stdout(io.StringIO()) as output:
            self.assertFalse(vio_watchdog.request_reset(self.path))
        self.assertIn("not delivered", output.getvalue())
        replacement = self.start()
        self.reset(replacement)
        self.finished(replacement, 0)

    def test_viewer_without_owner_does_not_claim_restart(self):
        # The viewer runs even with --record, when no OpenVINS owner exists.
        modules = ("cv2", "numpy", "rclpy", "rclpy.serialization", "geometry_msgs.msg",
                   "sensor_msgs.msg", "depth_obstacle")
        with mock.patch.dict(sys.modules, {k: mock.Mock() for k in modules}):
            import vio_view
        state = vio_view.State()
        with mock.patch.dict(os.environ, {"VIO_RESET_FIFO": ""}), redirect_stdout(io.StringIO()) as output:
            with state.lock:
                vio_view.reset_openvins(state, "fixture")
        self.assertEqual(state.resets, 0)
        self.assertEqual(state.t_reset, 0.)
        self.assertIn("not delivered", output.getvalue())
