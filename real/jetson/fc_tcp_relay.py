#!/usr/bin/env python3
"""Relay a flight controller's USB serial port to TCP, so laptop tools (pymavlink, QGC) reach an FC that
is plugged into the Jetson. Run on the Jetson (Python 3.6, standard library only):

  python3 fc_tcp_relay.py [--dev /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00] [--port 5760]
  laptop: python3 real/laptop/px4_flow_rot_check.py params OUT.params --port tcp:192.168.55.1:5760

Why: the Jetson has no pymavlink (CLAUDE.md: Jetson Python 3.6, no pymavlink) and no pyserial, and the
Kakute's USB-C sits in the Jetson on the drone. One TCP client at a time; the port is opened raw
(termios, no echo) only while a client is connected, so the relay holds nothing open between uses.
USB CDC ignores the baud rate. Note: a MAVLink session over the Kakute's USB sets PX4's usb_connected
until the next FC reboot, and "Preflight Fail: Flying with USB is not safe" then blocks arming unless
CBRK_USB_CHK is 197848 (set on the Kakute, so this only matters for another FC).
"""
import argparse
import os
import select
import socket
import termios
import tty


def open_raw(dev):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    a = termios.tcgetattr(fd)
    a[2] |= termios.CLOCAL | termios.CREAD
    termios.tcsetattr(fd, termios.TCSANOW, a)
    return fd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default="/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00")
    ap.add_argument("--port", type=int, default=5760)
    ap.add_argument("--once", action="store_true", help="exit after the first client disconnects")
    a = ap.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(1)
    print("fc_tcp_relay: %s <-> tcp port %d" % (a.dev, a.port), flush=True)
    while True:
        cli, addr = srv.accept()
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("fc_tcp_relay: client %s:%d" % addr, flush=True)
        try:
            fd = open_raw(a.dev)
        except OSError as e:
            print("fc_tcp_relay: cannot open %s: %s" % (a.dev, e), flush=True)
            cli.close()
            continue
        n_up = n_down = 0
        try:
            while True:
                r, _, _ = select.select([cli, fd], [], [], 1.0)
                if cli in r:
                    d = cli.recv(4096)
                    if not d:
                        break
                    os.write(fd, d)
                    n_up += len(d)
                if fd in r:
                    try:
                        d = os.read(fd, 4096)
                    except BlockingIOError:
                        d = b""
                    if d:
                        cli.sendall(d)
                        n_down += len(d)
        except OSError as e:
            print("fc_tcp_relay: %s" % e, flush=True)
        finally:
            os.close(fd)
            cli.close()
        print("fc_tcp_relay: client gone (%d B to FC, %d B from FC)" % (n_up, n_down), flush=True)
        if a.once:
            return


if __name__ == "__main__":
    main()
