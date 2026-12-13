"""Compare supervisor choices to received XY samples for one --supervisor SITL run.

python3 scripts/log67_supervisor_score.py logs/log67_sim_TAG.ulg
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
        times = np.r_[left, stamps[(stamps > left) & (stamps < right)], right]
        i = np.argmax(np.diff(times))
        intervals.append((times[i + 1] - times[i], times[i], times[i + 1]))
    if not intervals:
        raise ValueError("no airborne interval")
    return max(intervals)


def airborne_report(path):
    """Physical or simulated ULog. Include takeoff and landing, exclude ground time."""
    u = ULog(str(path), message_name_filter_list=[
        "vehicle_land_detected", "vehicle_visual_odometry", "obstacle_distance"])
    land = u.get_dataset("vehicle_land_detected").data
    t = land["timestamp"] * 1e-6
    edges = np.diff(np.r_[0, land["landed"] == 0, 0])
    starts, ends = t[edges[:-1] == 1], t[edges[1:] == -1]
    vo = u.get_dataset("vehicle_visual_odometry").data
    ev = vo["timestamp"] * 1e-6
    xy = np.isfinite(vo["position[0]"]) & np.isfinite(vo["position[1]"])
    obs = u.get_dataset("obstacle_distance").data["timestamp"] * 1e-6
    gap, left, right = worst_gap(ev[xy], starts, ends)
    other = np.count_nonzero((ev > left) & (ev < right))
    print(f"{path.name} max airborne XY gap {gap:.3f}s ({left:.3f} to {right:.3f}s boot), "
          f"{other} EV messages without XY during gap, "
          f"max obstacle message gap {worst_gap(obs, starts, ends)[0]:.3f}s")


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
    parser.add_argument("--airborne", action="store_true", help="ULog only, include takeoff and landing")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    for log in args.logs:
        if args.airborne:
            airborne_report(log)
        else:
            report(log)
