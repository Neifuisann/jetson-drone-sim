#!/usr/bin/env python3
"""One OpenVINS generation, launched by vio_bench.sh inside the ROS container.

Only this process waits for or signals its child, so the PID cannot be reused
between a wait timeout and SIGKILL. No name search, pidfds or delayed workers.
"""
import os
import select
import signal
import subprocess
import sys


def request_reset(path):
    """Non-blocking: called with the viewer state locked. Never queue a retry."""
    if not path:
        print("VIO reset not delivered: no OpenVINS owner configured", flush=True)
        return False
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, b"R")
        finally:
            os.close(fd)
    except OSError as exc:
        print("VIO reset not delivered: %s" % exc, flush=True)
        return False
    return True


def run_once(command, path, grace=3.0):
    """Return the child's status only after it has been reaped."""
    os.mkfifo(path, 0o600)
    try:
        # Linux O_RDWR keeps the FIFO open between requests (no EOF busy loop).
        with open(path, "r+b", buffering=0) as pipe, subprocess.Popen(command) as child:
            while child.poll() is None:
                # Wake immediately on reset, or every 100 ms to notice a crash.
                if not select.select([pipe], [], [], 0.1)[0] or pipe.read(1) != b"R":
                    continue
                child.send_signal(signal.SIGINT)
                try:
                    return child.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    print("OpenVINS pid %d still running after %.1f s: SIGKILL"
                          % (child.pid, grace), flush=True)
                    child.kill()
                    return child.wait()
            return child.returncode
    finally:
        # A new FIFO for each generation: any duplicate requests die here.
        os.unlink(path)


if __name__ == "__main__":
    # An OpenVINS exit (including a crash) returns to the existing shell restart
    # loop. A failure of the owner itself must not launch another child.
    status = run_once(sys.argv[1:], os.environ["VIO_RESET_FIFO"])
    print("OpenVINS exit status %d" % status, flush=True)
