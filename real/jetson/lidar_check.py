#!/usr/bin/env python3
"""YDLIDAR S2 Pro health check on the Jetson host, no ROS (Python 3.6 + numpy): reads the raw stream from
/dev/ttyTHS1 for a fixed time and reports what ydlidar_s2.py would get.

  python3 lidar_check.py [--port /dev/ttyTHS1] [--secs 10] [--csv out.csv]

Same packet format, checksum and angle correction as ydlidar_s2.py (docs/lidar.md). Reports: bytes/s,
packets, bad packets (checksum/header) as % of all, revolutions/s, points per revolution, zero-distance
(no echo) share, the share of 1-degree bins with an echo per revolution, and the median range in four
90-degree sectors (lidar's 0 mark = front, clockwise as the lidar counts). Bad packets: 0-5 % was clean
with the twisted GND + TX pair (2026-11-16); 87-100 % without it.
--csv: every point (rev, angle_deg, range_m, intensity).
Must not run while ydlidar_s2.py (vio_bench.sh --lidar) holds the port.
"""
import argparse
import math
import os
import select
import termios
import time

import numpy as np


def open_serial(path, baud=115200):
    fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    speed = getattr(termios, "B%d" % baud)
    attr = termios.tcgetattr(fd)
    attr[0] = 0
    attr[1] = 0
    attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # the port boots 7-bit: always set CS8
    attr[3] = 0
    attr[4] = attr[5] = speed
    attr[6][termios.VMIN] = 0
    attr[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attr)
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd


def checksum_ok(b, lsn, per):
    h = np.frombuffer(bytes(b[0:8]), dtype="<u2")
    cs = int(np.bitwise_xor.reduce(h))
    s = np.frombuffer(bytes(b[10:10 + per * lsn]), dtype=np.uint8).reshape(lsn, per)
    if per == 2:
        words = s[:, 0].astype(np.uint16) | (s[:, 1].astype(np.uint16) << 8)
    else:
        words = s[:, 0].astype(np.uint16) ^ (s[:, 1].astype(np.uint16) | (s[:, 2].astype(np.uint16) << 8))
    cs ^= int(np.bitwise_xor.reduce(words))
    return cs == (b[8] | b[9] << 8)


def points(b, per):
    lsn = b[3]
    a0 = ((b[4] | b[5] << 8) >> 1) / 64.0
    a1 = ((b[6] | b[7] << 8) >> 1) / 64.0
    span = a1 - a0
    if span < 0:
        span += 360.0
    s = np.frombuffer(bytes(b[10:10 + per * lsn]), dtype=np.uint8).reshape(lsn, per)
    off = per - 2
    d = ((s[:, off].astype(np.uint16) | (s[:, off + 1].astype(np.uint16) << 8)) >> 2).astype(np.float64)
    inten = s[:, 0].astype(np.float64) if per == 3 else np.zeros(lsn)
    a = a0 + span * np.arange(lsn) / (lsn - 1) if lsn > 1 else np.full(1, a0)
    ok = d > 0
    a = a.copy()
    a[ok] += np.degrees(np.arctan(21.8 * (155.3 - d[ok]) / (155.3 * d[ok])))
    return a % 360.0, d * 0.001, inten


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--csv")
    a = ap.parse_args()
    fd = open_serial(a.port)
    buf = bytearray()
    nbytes = n_pkt = n_bad = 0
    fmt_seen = [0, 0]
    fmt = 0
    rev = -1
    rev_t = []
    revs = []   # per revolution: list of (angle, range, intensity) arrays
    cur = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.secs:
        r, _, _ = select.select([fd], [], [], 0.05)
        if not r:
            continue
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            continue
        nbytes += len(data)
        buf += data
        now = time.monotonic()
        while True:
            i = buf.find(b"\xaa\x55")
            if i < 0:
                del buf[:max(len(buf) - 1, 0)]
                break
            if i:
                del buf[:i]
            if len(buf) < 10:
                break
            lsn = buf[3]
            if lsn == 0 or lsn > 80 or not (buf[4] & 1) or not (buf[6] & 1):
                n_bad += 1
                del buf[:2]
                continue
            n2, n3 = 10 + 2 * lsn, 10 + 3 * lsn
            per = 0
            if fmt != 3:
                if len(buf) < n2:
                    break
                if checksum_ok(buf, lsn, 2):
                    per = 2
                elif fmt == 2:
                    n_bad += 1
                    del buf[:2]
                    continue
            if not per:
                if len(buf) < n3:
                    break
                if checksum_ok(buf, lsn, 3):
                    per = 3
                else:
                    n_bad += 1
                    del buf[:2]
                    continue
            pkt = bytes(buf[:10 + per * lsn])
            del buf[:10 + per * lsn]
            if not fmt:
                fmt_seen[per == 3] += 1
                if fmt_seen[per == 3] >= 20:
                    fmt = per
            n_pkt += 1
            if pkt[2] & 1:   # first packet of a revolution
                if cur:
                    revs.append(cur)
                cur = []
                rev += 1
                rev_t.append(now)
            if rev >= 0:
                cur.append(points(pkt, per))
    os.close(fd)
    dur = time.monotonic() - t0
    print("port %s, %.1f s: %d B (%.0f B/s), %d packets, %d bad (%.2f %%), %s-byte samples" % (
        a.port, dur, nbytes, nbytes / dur, n_pkt, n_bad, 100.0 * n_bad / max(n_pkt + n_bad, 1), fmt or "?"))
    if nbytes == 0:
        print("NO DATA: lidar power (5 V), TX -> pin 10, GND; motor turning?")
        return
    if len(rev_t) < 3:
        print("fewer than 3 revolutions seen")
        return
    dts = np.diff(rev_t)
    print("revolutions: %d, %.2f Hz (period median %.0f ms, min %.0f, max %.0f)" % (
        len(revs), 1.0 / np.median(dts), 1e3 * np.median(dts), 1e3 * dts.min(), 1e3 * dts.max()))
    full = revs[1:]   # the first may be partial
    npts, zero, cover = [], [], []
    allA, allR, allI = [], [], []
    rows = []
    for k, rv in enumerate(full):
        A = np.concatenate([p[0] for p in rv])
        R = np.concatenate([p[1] for p in rv])
        I = np.concatenate([p[2] for p in rv])
        npts.append(len(R))
        good = R >= 0.10
        zero.append(1.0 - good.mean())
        bins = np.unique(np.floor(A[good]).astype(int) % 360)
        cover.append(len(bins) / 360.0)
        allA.append(A[good])
        allR.append(R[good])
        allI.append(I[good])
        if a.csv:
            rows += [(k, x, y, z) for x, y, z in zip(A, R, I)]
    npts = np.array(npts)
    print("points per revolution: median %d (min %d, max %d); no echo / < 0.10 m: %.1f %%; 1-deg bins with an echo: %.0f %%" % (
        np.median(npts), npts.min(), npts.max(), 100 * np.mean(zero), 100 * np.mean(cover)))
    A, R, I = np.concatenate(allA), np.concatenate(allR), np.concatenate(allI)
    for name, lo in (("front (315-45)", 315), ("right (45-135)", 45), ("back (135-225)", 135), ("left (225-315)", 225)):
        m = ((A - lo) % 360) < 90
        if m.any():
            print("  %-15s median %.2f m, min %.2f, max %.2f, %d pts" % (name, np.median(R[m]), R[m].min(), R[m].max(), m.sum()))
        else:
            print("  %-15s no echo" % name)
    if I.any():
        print("intensity: median %.0f (min %.0f, max %.0f)" % (np.median(I), I.min(), I.max()))
    # repeatability: the same 1-deg bin, revolution to revolution (static scene)
    if len(full) >= 5:
        per_bin = {}
        for A_, R_ in zip(allA, allR):
            b_ = np.floor(A_).astype(int) % 360
            for bb in np.unique(b_):
                per_bin.setdefault(bb, []).append(np.median(R_[b_ == bb]))
        sd = [np.std(v) for v in per_bin.values() if len(v) >= max(3, len(full) // 2) and np.median(v) < 6.0]
        if sd:
            print("range noise, same bin across revolutions (static scene): median std %.1f mm, p90 %.1f mm (%d bins)" % (
                1e3 * np.median(sd), 1e3 * np.percentile(sd, 90), len(sd)))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("rev,angle_deg,range_m,intensity\n")
            for r_ in rows:
                f.write("%d,%.2f,%.3f,%.0f\n" % r_)
        print("points -> %s" % a.csv)


if __name__ == "__main__":
    main()
