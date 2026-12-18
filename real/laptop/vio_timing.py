#!/usr/bin/env python3
"""Read-only timing audit of completed Kakute flight recordings. No ROS playback.

  source /opt/ros/jazzy/setup.bash
  python3 real/laptop/vio_timing.py data_bench/flight_20261212_{1831,2000}

Compare recorded bag times with ROS header times or PX4 timestamp_sample, NOT
the current system clock. Negative age is possible. This includes timestamp
conversion and recorder scheduling and cannot establish a one-way link delay.
The optional CSV check compares already accepted fixes (selection bias) against
FC yaw. It is a check against applying a blanket offset, not a calibration.
"""
import argparse
import csv
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np


def records(db, name, px4):
    query = ("SELECT timestamp, substr(data,1,52) FROM messages WHERE topic_id="
             "(SELECT id FROM topics WHERE name=?) ORDER BY timestamp")
    for rx, raw in db.execute(query, (name,)):
        if raw[:4] != b"\0\1\0\0":
            raise ValueError("expected little-endian CDR")
        if px4:
            stamp = struct.unpack_from("<Q", raw, 12)[0] * 1e-6
        else:
            sec, ns = struct.unpack_from("<iI", raw, 4)
            stamp = sec + ns * 1e-9
        yield rx * 1e-9, stamp, raw


def yaw_check(att, scans, path):
    with path.open() as f:
        accepted = [r for r in csv.DictReader(f) if r["status"] in ("ok", "init", "relock") and r["rank"] == "3"]
    turns = {round(t, 3): struct.unpack_from("<f", raw, 40)[0] for _, t, raw in scans
             if raw[16:22] == b"laser\0"}
    fixes = [(float(r["t_scan"]), float(r["map_dyaw"]) - float(r["myaw"]), turns[float(r["t_scan"])])
             for r in accepted if float(r["t_scan"]) in turns]
    if not fixes:
        return
    t, h, period = np.array(fixes).T
    ts = np.array([s for _, s, _ in att])
    w, x, y, z = np.array([struct.unpack_from("<4f", raw, 20) for _, _, raw in att]).T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(z*z+y*y)))
    if (np.diff(ts) <= 0).any():
        raise ValueError("nonmonotonic attitude samples")
    initial = np.interp(t, ts, yaw)
    final = np.interp(t + period, ts, yaw)
    idx = np.searchsorted(ts, t)
    end = np.searchsorted(ts, t + period)
    gaps = np.r_[0, np.cumsum(np.diff(ts) > .06)]
    use = ((period > .12) & (period < .21) & (idx > 0) & (end < len(ts))
           & (gaps[end.clip(max=len(ts)-1)] == gaps[(idx-1).clip(min=0)])
           & (np.abs(final-initial) > np.deg2rad(8)*period))
    if use.any():
        print("  %d accepted rank-3 scans above 8 deg/s, |yaw difference| median/p95 deg" % use.sum())
        for label, q in (("header", t), ("midpoint", t + period/2)):
            err = np.abs(np.rad2deg(np.angle(np.exp(1j*(np.interp(q, ts, yaw) - h)))))
            print("    %s %.2f / %.2f" % (label, *np.percentile(err[use], [50, 95])))


def report(root):
    files = list(root.glob("rec_*/*.db3"))
    if len(files) != 1:
        raise ValueError("expected one complete rec_*/*.db3 under %s" % root)
    print(files[0].stem, "rate Hz, bag time minus sample time median/p95 ms")
    topics = ("/camera/infra1/exposure", "/ov_msckf/poseimu", "/scan", "/fmu/out/vehicle_local_position_v1",
              "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_attitude")
    with closing(sqlite3.connect(files[0].resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        streams = {}
        for name in topics:
            stream = list(records(db, name, name.startswith("/fmu/")))
            if len(stream) < 2:
                continue
            rx, stamp = np.array([(r, t) for r, t, _ in stream]).T
            print("  %-35s %5.2f  %7.2f / %7.2f" % (name, (len(rx)-1)/np.ptp(rx),
                                                     *np.percentile((rx-stamp)*1000, [50, 95])))
            streams[name] = stream
        if topics[-1] in streams and "/scan" in streams:
            for path in sorted((root / "vio_px4").glob("pos_lidar*.csv")):
                yaw_check(streams[topics[-1]], streams["/scan"], path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    for session in parser.parse_args().sessions:
        report(session)
