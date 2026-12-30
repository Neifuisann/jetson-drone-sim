#!/usr/bin/env python3
"""Where in the hall map did a flight take off? Finds it from the whole flight, so the map can learn a new take-off spot.

Usage:
  scripts/ros.sh python3 real/laptop/learn_spot.py <bag folder> ... --map <map.npz>             # say where each flight took off
  ... --add                                                                                     # and write new, sure spots into the map
Why: pos_supervisor.py uses a map with take-off spots only for flights from one of them (HOME_SPOT_M), because the hall looks the same
every ~14 m. In flight the drone has a few scans of one place. Afterwards there is the whole flight: every place that fits any part of
it is scored on all joined scans within REACH_M of the take-off, and the lead over the second best place says how sure it is.
Learned is a spot only with score >= SURE_SCORE and lead >= SURE_LEAD, and only when no known spot is within KNOWN_M. Else it says so,
and the spot can be given by hand (map_start.py --spot).
"""
import argparse
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", d) for d in ("jetson", "loopclose")] + [HERE]
import pos_supervisor as ps  # noqa: E402
import scan_loc as sl  # noqa: E402

REACH_M, GAP_M, WINDOW_S = 12.0, 1.0, 0.8
# 26 flight recordings of 2026-12-09..24 (map without the flight itself): 8 sure, all 8 within 1.5 m of the spot in use. In the mirrored map,
# where every answer is wrong, 0 of 26 sure (best lead there 0.10 at fit 0.21). 2026-12-25, journal section 46
SURE_SCORE, SURE_LEAD, MIN_VIEWS = 0.35, 0.15, 5
REPEATS_M = ((5.5, 8.5), (12.0, 16.0))      # the hall looks the same about 7 and 14 m further on: a spot there is never learned alone
KNOWN_M = 1.0


def views_of(t, L, ekf, hagl):
    """[(joined scan, EKF pose)] every GAP_M of way, within REACH_M of the take-off; and the EKF pose of the take-off."""
    k = [i for i in range(len(t)) if hagl[i] >= 0.7 and len(L[i])]
    if not k:
        return [], None
    e0 = tuple(float(v) for v in ekf[k[0]][:3])
    out = []
    for i in k:
        e = tuple(float(v) for v in ekf[i][:3])
        if math.hypot(e[0] - e0[0], e[1] - e0[1]) > REACH_M or any(math.hypot(e[0] - q[1][0], e[1] - q[1][1]) < GAP_M for q in out):
            continue
        j = [i] + [n for n in k if n != i and abs(t[n] - t[i]) <= WINDOW_S]
        U = ps._probe_union([L[n] for n in j], [ekf[n][:3] for n in j])
        if len(U) >= 24:
            out.append((U, e))
    return out, e0


def find(m, views, e0):
    """[(score on all views, take-off pose in the map)], best first, one entry per place."""
    pyr, anchors, T = sl.bnb_pyramid(m, sigma=0.22, max_depth=4), ps._map_anchors(m), []
    for U, e in views:
        for a in anchors:
            r = sl.bnb_search_batched(pyr, U[::max(1, len(U) // 120)], a, xy=2.4, yaw_deg=180.0, ang_step_deg=6.0, h_leaf=2, h_root=4,
                                      min_score_frac=0.30, return_topk=4, topk_margin=0.85, nms_xy=0.45, nms_yaw_deg=15.0)
            for seed in (r.get("topk_poses", (tuple(r["pose"]),)) if r is not None and r["matched"] else ()):
                f = sl.icp(m, U, seed)
                if f is None or f["rank"] != 3 or f["n"] < 24:
                    continue
                q = ps._se2_mul(ps._se2_mul(tuple(float(v) for v in f["pose"]), ps._se2_inv(e)), e0)
                if not any(math.hypot(q[0] - p[0], q[1] - p[1]) < 0.3 and abs(ps.wrap_pi(q[2] - p[2])) < 0.06 for p in T):
                    T.append(q)
    S = []
    for q in T:
        M = ps._se2_mul(q, ps._se2_inv(e0))
        S.append((float(np.mean([ps._view_score(m, V, ps._se2_mul(M, e)) for V, e in views])), q))
    S.sort(key=lambda k: -k[0])
    out = []
    for s, q in S:
        if all(math.hypot(q[0] - p[0], q[1] - p[1]) > 2.0 or abs(ps.wrap_pi(q[2] - p[2])) > 0.35 for _s, p in out):
            out.append((s, q))
    return out


def verdict(places):
    """-> (sure, lead)"""
    if not places:
        return False, 0.0
    lead = places[0][0] - max([0.0] + [s for s, _q in places[1:]])
    return bool(places[0][0] >= SURE_SCORE and lead >= SURE_LEAD), lead


def judge(places, n_views, spots):
    """-> (word, text). "new": learn it. "known": nothing to do. "ask": not sure enough, or 7 or 14 m from a known spot."""
    if not places:
        return "ask", "fits nowhere in this map"
    s, q = places[0]
    sure, lead = verdict(places)
    at = "x %.2f y %.2f (fit %.2f, lead %.2f, %d views)" % (q[0], q[1], s, lead, n_views)
    if not sure or n_views < MIN_VIEWS:
        return "ask", "not sure: best place " + at
    d = [math.hypot(q[0] - p[0], q[1] - p[1]) for p in spots]
    if d and min(d) <= KNOWN_M:
        return "known", "from the known spot: " + at
    if any(a <= r <= b for r in d for a, b in REPEATS_M):
        return "ask", "looks like %s, but that is where the hall repeats itself, seen from a known spot" % at
    return "new", at


def add_spot(path, q):
    """Write the spot into the map file; the file as it was stays next to it."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    old = np.atleast_2d(d["start"])[:, :2] if "start" in d else np.zeros((0, 2))
    d["start"] = np.vstack([old, [[round(q[0], 2), round(q[1], 2)]]])
    shutil.copy2(path, "%s.before_%s" % (path, time.strftime("%Y%m%d_%H%M%S")))
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **d)
    os.replace(path + ".tmp", path)


def main():
    import lidar_truth
    import preflight
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--map", default=preflight.HALL_MAP_FILE)
    ap.add_argument("--add", action="store_true")
    a = ap.parse_args()
    for bag in a.bags:
        name = os.path.basename(bag.rstrip("/"))
        m = sl.GridMap.load(a.map)
        spots = ps._home_spots(m)
        spots = [] if spots is None else spots.tolist()
        try:
            r = lidar_truth.load(bag)
        except Exception as e:  # noqa: BLE001 - a bag without scans, or cut short
            print("%s: cannot be read (%s)" % (name, e))
            continue
        views, e0 = views_of(r["t"], r["L"], r["ekf"], r["ekf"][:, 3] if len(r["t"]) else [])
        if not views:
            print("%s: no flight above 0.7 m in it" % name)
            continue
        places = find(m, views, e0)
        word, text = judge(places, len(views), spots)
        print("%s: %s" % (name, text))
        if word == "new" and a.add:
            add_spot(a.map, places[0][1])
            print("  NEW TAKE-OFF SPOT learned. Put the map on the drone: real/laptop/install_drone.sh")
        elif word == "new":
            print("  a new spot; --add writes it into the map")
        elif word == "ask" and places:
            print("  nothing learned. If it took off from a new spot there, by hand: map_start.py --spot (docs/lidar-loc.md)")


if __name__ == "__main__":
    main()
