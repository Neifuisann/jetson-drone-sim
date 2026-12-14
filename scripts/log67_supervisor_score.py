"""Compare supervisor choices to received XY samples for one --supervisor SITL run.

python3 scripts/log67_supervisor_score.py logs/log67_sim_TAG.ulg
python3 scripts/log67_supervisor_score.py --boot-window START_S END_S bench.ulg
Use a unique tag. Flight phase times in the paired flight log are rounded to 0.1 s.
A quality percentage alone excludes missing messages and includes holdover.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np
from pyulog import ULog


def summarize(rows, received, start, end):
    """Use every supervisor tick and include leading and trailing FC silence."""
    selected = [row for row in rows if start <= float(row["t"]) < end]
    if not selected or end <= start:
        raise ValueError("no supervisor ticks in requested phase")
    stamps = received[(received >= start) & (received < end)]
    counts = Counter(row["source"] for row in selected)
    good = sum(float(row["vio_q"]) >= 50 for row in selected)
    return (counts, 100 * good / len(selected), len(stamps),
            float(np.diff(np.r_[start, stamps, end]).max()))


def worst_gap(stamps, starts, ends):
    """Longest gap inside a single flight, with no ground time between flights."""
    intervals = []
    for left, right in zip(starts, ends):
        times = np.r_[left, np.sort(stamps[(stamps > left) & (stamps < right)]), right]
        i = np.argmax(np.diff(times))
        intervals.append((times[i + 1] - times[i], times[i], times[i + 1]))
    if not intervals:
        raise ValueError("no airborne interval")
    return max(intervals)


def receipt_metrics(vo, obs, starts, ends):
    """Use FC timestamps and count finite horizontal velocity during the longest XY gap."""
    ev = vo["timestamp"] * 1e-6
    xy = np.isfinite(vo["position[0]"]) & np.isfinite(vo["position[1]"])
    vxy = np.isfinite(vo["velocity[0]"]) & np.isfinite(vo["velocity[1]"])
    gap, left, right = worst_gap(ev[xy], starts, ends)
    no_xy = (ev > left) & (ev < right) & ~xy
    other = np.count_nonzero(no_xy)
    velocity_only = np.count_nonzero(no_xy & vxy)
    return (gap, left, right, other, velocity_only, worst_gap(obs, starts, ends)[0])


def receipt_report(path, window=None):
    """Score an explicit bench window, or all airborne intervals of a physical or simulated ULog."""
    if window is None:
        u = ULog(str(path), message_name_filter_list=[
            "vehicle_visual_odometry", "obstacle_distance", "vehicle_land_detected"])
        land = u.get_dataset("vehicle_land_detected").data
        t = land["timestamp"] * 1e-6
        edges = np.diff(np.r_[0, land["landed"] == 0, 0])
        starts, ends = t[edges[:-1] == 1], t[edges[1:] == -1]
        label = "airborne"
    else:
        # pyulog derives last_timestamp from the loaded topics. Keep other topics so
        # a silence on both scored streams at the end still falls within the log.
        u = ULog(str(path))
        start, end = window
        if not (u.start_timestamp * 1e-6 <= start < end <= u.last_timestamp * 1e-6):
            raise ValueError("boot window must lie inside the ULog timestamps")
        starts, ends = [start], [end]
        label = "window"
    vo = u.get_dataset("vehicle_visual_odometry").data
    obs = u.get_dataset("obstacle_distance").data["timestamp"] * 1e-6
    gap, left, right, other, velocity_only, obstacle_gap = receipt_metrics(vo, obs, starts, ends)
    print(f"{path.name} max {label} XY gap {gap:.3f}s ({left:.3f} to {right:.3f}s boot), "
          f"{other} EV messages without XY during gap, "
          f"{velocity_only} with finite XY velocity, max obstacle message gap {obstacle_gap:.3f}s")


def report(path):
    base = path.with_suffix("")
    flight = Path(str(base) + "_flight.log").read_text()
    if "landed and disarmed cleanly" not in flight:
        raise ValueError("incomplete simulated flight")
    times = re.findall(r"\[t=([\d.]+)s\] (?:PHASE (\w+) start|landing)", flight)
    hover = 1 if times and times[0][1] == "MAP_HOVER" else 0
    if len(times) < hover + 3 or times[hover][1] != "HOVER" or times[-1][1]:
        raise ValueError("expected hover, route and landing")
    begin, move, end = (float(times[i][0]) for i in (0, hover + 1, -1))
    folder = Path(str(base) + "_csv")
    supervisor, = folder.glob("pos_supervisor_*.csv")
    with supervisor.open(newline="") as f:
        rows = list(csv.DictReader(f))
    u = ULog(str(path), message_name_filter_list=["vehicle_visual_odometry"])
    d = u.get_dataset("vehicle_visual_odometry").data
    xy = np.isfinite(d["position[0]"]) & np.isfinite(d["position[1]"])
    received = d["timestamp"][xy] * 1e-6
    print(path.name)
    for name, left, right in [("startup hover", begin, move), ("route", move, end)]:
        counts, good, n, gap = summarize(rows, received, left, right)
        print(f"{name} {right-left:.1f}s, source ticks {dict(counts)}, VIO q>=50 {good:.1f}%, "
              f"FC logged XY {n}, max XY gap {gap:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--airborne", action="store_true", help="ULog only, include takeoff and landing")
    mode.add_argument("--boot-window", type=float, nargs=2, metavar=("START_S", "END_S"),
                      help="ULog only, score a window in seconds on the FC boot clock")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    for log in args.logs:
        if args.airborne or args.boot_window is not None:
            receipt_report(log, args.boot_window)
        else:
            report(log)
