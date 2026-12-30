#!/usr/bin/env python3
"""Write the spots flights take off from into a saved lidar map, or show them.

Usage (after source scripts/env.sh):
  python3 real/laptop/map_start.py <map.npz>                                   # show
  python3 real/laptop/map_start.py <map.npz> --spot 0.1 -0.45 --out <new.npz>  # one --spot X Y per place, in map metres; --none removes them

Why: the hall looks the same again about 14 m further on. With "start" in the map, pos_supervisor.py takes a place only if this flight
would have taken off within 1.5 m (+ 0.12 m per metre flown) of one of these spots. A flight from any other spot then gets no map
position, so name every spot where a flight begins with the FC just switched on. A landing at B in between needs no spot.
Two spots about 7 or 14 m apart, where the hall looks the same again, cancel the rule out: the tool warns. Journal 2026-12-22, section 44.
The input file is never changed. Keep the file name when it goes to the drone: pre-flight looks for it.
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map")
    ap.add_argument("--spot", nargs=2, type=float, action="append", metavar=("X", "Y"))
    ap.add_argument("--none", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    with np.load(a.map, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    print("%s: %d wall cells, take-off spots: %s" % (a.map, int(d["occ"].sum()), d["start"].tolist() if "start" in d else "none"))
    if not a.spot and not a.none:
        return 0
    if not a.out or os.path.exists(a.out):
        raise SystemExit("give --out with a file that does not exist yet")
    d.pop("start", None)
    if a.spot:
        d["start"] = np.array(a.spot, dtype=np.float64)
        iy, ix = np.nonzero(d["occ"])
        lo = d["origin"] + float(d["res"]) * np.array([ix.min(), iy.min()])
        hi = d["origin"] + float(d["res"]) * np.array([ix.max(), iy.max()])
        if np.any(d["start"] < lo) or np.any(d["start"] > hi):
            raise SystemExit("spot outside the map (x %.1f..%.1f, y %.1f..%.1f)" % (lo[0], hi[0], lo[1], hi[1]))
    np.savez_compressed(a.out, **d)
    print("wrote %s: %s" % (a.out, a.spot or "no spots"))
    for i, p in enumerate(a.spot or []):
        for q in a.spot[:i]:
            r = float(np.hypot(p[0] - q[0], p[1] - q[1]))
            if 5.5 <= r <= 8.5 or 12.0 <= r <= 16.0:
                print("WARNING: spots %s and %s are %.1f m apart, where the hall looks the same again: the drone may take one for the other" % (q, p, r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
