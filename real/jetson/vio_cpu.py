#!/usr/bin/env python3
"""Read-only flight stack CPU sample on the Nano host. No camera or ROS access.

  python3 ~/drone_ws/scripts/vio_cpu.py --seconds 60

One core is 100%. Use a full minute after initialisation to include map rebuilds.
Lists processes present at both ends of the interval. Total also includes transient
processes and kernel work. No command arguments other than script names are printed.
"""
import argparse
import math
import os
import time
from pathlib import Path


def sample():
    ticks = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    busy = sum(ticks) - ticks[3] - ticks[4]
    procs = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            prefix, stat = (p / "stat").read_text(errors="replace").rsplit(")", 1)
            fields = stat.split()
            name = prefix.split("(", 1)[1]
            if "python" in name:
                args = (p / "cmdline").read_bytes().decode(errors="replace").split("\0")
                name = next((os.path.basename(a) for a in args[1:] if a.endswith(".py")), name)
            procs[(p.name, fields[19])] = (name, int(fields[11]) + int(fields[12]))
        except (OSError, IndexError, ValueError):
            continue
    return time.monotonic(), busy, procs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60.)
    a = parser.parse_args()
    if not math.isfinite(a.seconds) or a.seconds <= 0:
        parser.error("need a positive duration")
    t0, b0, start = sample()
    time.sleep(a.seconds)
    t1, b1, end = sample()
    scale = 100. / ((t1-t0) * os.sysconf("SC_CLK_TCK"))
    print("%.1f s, total busy %.1f%% of %d%%" % (t1-t0, (b1-b0)*scale, 100*os.sysconf("SC_NPROCESSORS_ONLN")))
    rows = [((end[k][1]-start[k][1])*scale, k[0], end[k][0]) for k in start.keys() & end.keys()]
    for cpu, pid, name in sorted(rows, reverse=True)[:20]:
        if cpu >= .5:
            print("%6.1f%%  %6s  %s" % (cpu, pid, name))


if __name__ == "__main__":
    main()
