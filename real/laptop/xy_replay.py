#!/usr/bin/env python3
"""Compare the 10 Hz supervisor output and the shadow XY estimate in the recorded room2 simulation.

  source /opt/ros/jazzy/setup.bash
  cd data_bench/sim_lidar
  python3 ../../real/loopclose/scan_loc.py loc room2.npz map1_slam.npz --emulate-real \
      --drift-scale 0.03 --drift-yaw 2 --drift-rw 0.06 --csv /tmp/room.csv
  python3 ../../real/laptop/xy_replay.py /tmp/room.csv

Open loop, translation only. Read FC motion at 50 Hz from the original bag. Feed both
paths the same 5 Hz VIO positions and scan matches in arrival order. Use fixed delays
near the Nano medians, 180 ms VIO and 300 ms lidar. Hold yaw at zero as the loc CSV
has no heading. These tests remove updates AFTER matching. They test continuity and
reacquisition of accepted fixes, not ICP search success or closed-loop behaviour.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import rosbag2_py as bag

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import PositionSupervisor
from xy_fusion import ShadowXY, limited


def fc_stream():
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri="room_vio2", storage_id="mcap"), bag.ConverterOptions("", ""))
    reader.set_filter(bag.StorageFilter(topics=["/fmu/out/vehicle_local_position_v1"]))
    while reader.has_next():
        _, data, rx = reader.read_next()
        # Recorded PX4 v1.17 CDR, NED north/east -> Gazebo east/north
        if data[:4] != b"\0\1\0\0":
            raise ValueError("expected CDR_LE")
        ts, valid, north, east = struct.unpack_from("<QB3xff", data, 12)
        if valid:
            yield rx * 1e-9, 0, (ts * 1e-6, east, north)


def compare(rows, fc, outage):
    shadow = ShadowXY()
    sup = PositionSupervisor()
    # Both input streams in the CSV already use the same map frame.
    sup.map_to_ekf = (0., 0., 0.)
    events = list(fc)
    for r in rows:
        t, elapsed = r[:2]
        if not (outage in ("vio", "both") and 40 <= elapsed < 60):
            # Deliberate 5 m origin change at VIO restart.
            shift = 5. if outage in ("vio", "both") and elapsed >= 60 else 0.
            events.append((t + .18, 1, (t, r[6] + shift, r[7])))
        if not (outage in ("lidar", "both") and 40 <= elapsed < 60) and r[11] == 3:
            events.append((t + .30, 2, (t, r[8], r[9])))
    ticks = np.arange(rows[0, 0] + 1., rows[-1, 0], .1)
    events.extend((t, 3, None) for t in ticks)
    out = []
    # Apply identical simple output limits to both raw targets, independent of source.
    offsets = [None, None]
    for now, k, item in sorted(events):
        if k == 0:
            t, x, y = item
            shadow.position(now, t, x, y, 0)
            sup.on_ekf_att(now, (1., 0., 0., 0.))
            sup.on_ekf_lpos(now, x, y, -1., 0., 0., 0.)
        elif k == 1:
            t, x, y = item
            sup.on_vio_pose(t, (x, y, -1.), (0., 0., 0., 1.), None, now, prealigned_ned=True, ext_quality=100)
            shadow.on_vio(now, t, sup)
        elif k == 2:
            t, x, y = item
            if sup.on_lidar_fix(t, (x, -y, 0.), 3, .9, 60, now) in ("ok", "relock", "init"):
                shadow.lidar(now, sup.lidar_fix)
        else:
            baseline = sup.step(now)
            pos = baseline["pos"][:2] if baseline else [np.nan]*2
            est = shadow.estimate(now) or [np.nan]*2
            target = baseline["ref_xy"] if baseline else [np.nan]*2
            ek = np.array(sup.ekf_pos[:2])
            bounded = []
            for index, xy in enumerate((target, est)):
                if not np.isfinite(xy).all():
                    offsets[index] = None
                    bounded.extend([np.nan]*2)
                    continue
                prev = offsets[index]
                if prev is None:
                    prev = np.zeros(2)
                delta = xy - ek - prev
                speed = min(sup.v_nudge_max, sup.v_nudge + sup.v_nudge_gain * np.linalg.norm(delta))
                offsets[index] = limited(*(prev + np.array(limited(*delta, speed * .1))), sup.max_lead)
                bounded.extend(ek + offsets[index])
            out.append([now, *ek, *pos, *est, *target, *bounded])
    a = np.asarray(out)
    truth = np.load("room2.npz")["truth"]
    if np.ptp(truth[truth[:, 0] < truth[0, 0] + 2, 1:4], axis=0).max() > .01:
        raise ValueError("expected a still start")
    ref = np.column_stack([np.interp(a[:, 0], truth[:, 0], truth[:, i]) for i in (1, 2)])
    valid = np.isfinite(a).all(axis=1)
    print("%s outage | %d ticks, missing supervisor/shadow %d/%d, VIO increments %d, fixes %d, relocks %d" %
          (outage, len(a), np.isnan(a[:, 3]).sum(), np.isnan(a[:, 5]).sum(), shadow.vio_steps,
           shadow.fixes, sup.lidar_stats["relocks"]))
    for i, label in ((1, "EKF"), (3, "supervisor"), (7, "selected"), (5, "shadow"),
                     (9, "selected*"), (11, "shadow*")):
        err = np.linalg.norm(a[valid, i:i+2] - ref[valid], axis=1)
        print("  %-10s median/p95/max %.3f / %.3f / %.3f m" % (label, *np.percentile(err, [50, 95, 100])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    args = parser.parse_args()
    data = np.loadtxt(args.csv, delimiter=",", skiprows=1)
    samples = list(fc_stream())
    print("* same 0.25 m lead, 0.08-0.36 m/s slew on each raw target. Common valid ticks only.")
    for case in ("none", "vio", "lidar", "both"):
        compare(data, samples, case)
