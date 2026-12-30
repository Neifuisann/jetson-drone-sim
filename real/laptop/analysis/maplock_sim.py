#!/usr/bin/env python3
"""How long does Auto-Map hold the right place, no place, or a wrong place? The real AutoMap class on every solved flight.

Usage:
  (run with scripts/ros.sh in front, or after: source scripts/env.sh)
  python3 real/laptop/analysis/maplock_sim.py --set 'merged=data_bench/.../hall_merged_20261220.npz'            # one map set
  python3 real/laptop/analysis/maplock_sim.py --set 'a=big.npz,small1.npz' --set 'b=other.npz,small1.npz'       # compare map sets
  python3 real/laptop/analysis/maplock_sim.py --set 'own={loo},small1.npz' --loo data_bench/map_ba_20261223/loo --loo data_bench/map_ba_20261222/loo_maps
  ... --sup <dir with another pos_supervisor.py>     # compare two versions of the code: run once per version, same sets
  ... --turn-deg 27                                  # the first lock gets a wrong heading: does it recover?

Why: a lock test on single scans says little. What counts is a whole flight: the first lock, the re-checks, the upgrades. This runs
AutoMap (no node, no ROS clock) on the keyframes that hall_map_build.py solve wrote: scans 0.5 s apart, the flight's EKF pose, and
the solved pose as the reference. About 1-2 s per pass on one core, so 15 flights x 3 start times take a minute with 2 jobs.

  - `{loo}` in a set = the map solved without the flight under test, from the --loo folders (<bag name>.npz). A flight must not be
    scored on a map it helped to build: such numbers come out too good
  - "right" = within 2.0 m and 0.4 rad of the reference. This finds wrong places (5-14 m off), not small errors
  - --starts: keyframes skipped at the beginning. The first lock depends on where the first probe falls, so use 3 or more
  - too kind: its keyframes are several scans joined (54-183 points), the node gets single scans (17-54 % under 24 points in most
    flights, and those are not used for the search). With the node's own scans 1 of 50 locks was wrong where this shows 0. Those
    scans, and the script that reads them: data_bench/map_raw_scans_20261224 (raw.py, dump.sh; journal 2026-12-22 section 28)
  - results do not depend on timing. The node on real time is replay_batch.py
"""
import argparse
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
N, PTS, ST, ps, SETS, TURN = {}, None, None, None, {}, 0.0


def setup(solve, sup, sets, turn):
    global N, PTS, ST, ps, SETS, TURN
    sys.path[:0] = [sup, os.path.join(ROOT, "real", "loopclose"), os.path.join(ROOT, "real", "laptop"), os.path.join(ROOT, "real", "jetson")]
    import pos_supervisor
    ps, SETS, TURN = pos_supervisor, sets, turn
    z = np.load(solve, allow_pickle=True)
    N = {q: z[q] for q in z.files}
    N["names"] = [str(x) for x in N["names"]]
    o = np.argsort(N["kid"], kind="stable")
    PTS = N["pts"][o]
    ST = np.searchsorted(N["kid"][o], np.arange(len(N["pose"]) + 1))


def held_from(r):
    return ps._se2_mul(tuple(r["pose0"]), ps._se2_inv(tuple(r["ekf0"])))


def one(a):
    """One pass over one flight -> (set, flight index, [1 right / 0 none / -1 wrong per keyframe], [events])"""
    name, i, off = a
    d, held, tl, ev = tempfile.mkdtemp(prefix="maplock_"), None, [], []
    try:
        for p in SETS[name][i]:
            shutil.copy(p, d)
        am = ps.AutoMap(mode="auto", map_dir=d)
        ks = np.nonzero(N["sess"] == i)[0]
        t0 = float(N["t"][ks[0]])
        for k in ks[off:]:
            t, e, w, new = float(N["t"][k]), tuple(float(v) for v in N["ekf"][k]), N["pose"][k], None
            am.add_probe(t, PTS[ST[k]:ST[k + 1]].astype(np.float32), (e[0], -e[1], -1.1, 0, 0, 0, 0, 0, -e[2], 1.1))
            if am.status == "matched" and hasattr(am, "note_status"):
                am.note_status("ok" if tl and tl[-1] == 1 else "lost")
            if am.status == "searching" and (am.probe_ready(t) or (hasattr(am, "pending_due") and am.pending_due(t))):
                m, _g, r = am.run_match() if am.probe_ready(t) else am.adopt_pending()
                if m:
                    held, new = held_from(r), "lock"
                    if TURN:
                        q = ps._se2_mul(held, e)
                        held = ps._se2_mul((q[0], q[1], ps.wrap_pi(q[2] + TURN)), ps._se2_inv(e))
            elif hasattr(am, "check_due") and am.check_due(t):
                if hasattr(am, "upgrade_turn") and am.upgrade_turn():
                    m, _g, r = am.run_upgrade()
                    if m:
                        held, new = held_from(r), "upgrade"
                else:
                    v, r = am.run_check(lambda q: ps._se2_mul(held, q))
                    if v in ("same", "moved"):
                        held = held_from(r)
                    if v == "moved":
                        am._start_lock(r)
                        new = "moved"
            if held is None:
                tl.append(0)
            else:
                q = ps._se2_mul(held, e)
                tl.append(1 if math.hypot(q[0] - w[0], q[1] - w[1]) < 2.0 and abs(ps.wrap_pi(q[2] - w[2])) < 0.4 else -1)
            if new:
                ev.append((round(t - t0), new, str(am.active_map).replace(".npz", ""), tl[-1]))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return name, i, tl, ev


def expand(sets, names, loo):
    """{'a': 'x.npz,{loo}'} -> {'a': [maps for flight 0, maps for flight 1, ...]}; None where a flight has no leave-one-out map."""
    out = {}
    for s in sets:
        name, ms = s.split("=", 1)
        per = []
        for b in names:
            L = []
            for m in ms.split(","):
                if m == "{loo}":
                    q = [os.path.join(d, b + ".npz") for d in loo if os.path.exists(os.path.join(d, b + ".npz"))]
                    m = q[0] if q else None
                elif not os.path.exists(m):
                    raise SystemExit("no such map: %s" % m)
                L.append(m)
            per.append(None if None in L else L)
        out[name] = per
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=MAP[,MAP...]")
    ap.add_argument("--loo", action="append", default=[], metavar="DIR")
    ap.add_argument("--solve", default=os.path.join(ROOT, "data_bench", "map_ba_20261223", "r_ba.npz"), help="output of hall_map_build.py solve / refine")
    ap.add_argument("--sup", default=os.path.join(ROOT, "real", "jetson"), help="folder of the pos_supervisor.py to test")
    ap.add_argument("--flights", nargs="*", default=[], help="only bags whose name contains one of these")
    ap.add_argument("--starts", default="0,3,6")
    ap.add_argument("--turn-deg", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("-v", action="store_true", help="one line per flight, with the wrong adoptions")
    a = ap.parse_args()
    names = [str(x) for x in np.load(a.solve, allow_pickle=True)["names"]]
    sets = expand(a.set, names, a.loo)
    use = [i for i, b in enumerate(names) if not a.flights or any(f in b for f in a.flights)]
    J = [(s, i, f) for s in sets for i in use if sets[s][i] for f in map(int, a.starts.split(","))]
    for s in sets:
        miss = [names[i] for i in use if not sets[s][i]]
        if miss:
            print("%s: no leave-one-out map for %s, left out" % (s, ", ".join(miss)))
    with mp.Pool(a.jobs, setup, (a.solve, os.path.abspath(a.sup), sets, math.radians(a.turn_deg))) as P:
        R = P.map(one, J, chunksize=1)
    print("code %s, %d passes, keyframes 0.5 s apart" % (os.path.relpath(a.sup, ROOT), len(J)))
    print("%-20s %7s %7s %7s  %s" % ("set", "right", "none", "wrong", "wrong adoptions / all, passes that end wrong"))
    for s in sets:
        tot = np.zeros(3, int)
        for i in use:
            q = [r for r in R if r[0] == s and r[1] == i]
            c = np.array([sum(r[2].count(v) for r in q) for v in (1, 0, -1)])
            tot += c
            if a.v and q:
                first = [r[3][0][0] if r[3] else None for r in q]
                print("  %-18s %7d %7d %7d  first lock s %s  %s" % (names[i][4:], *c, first, [e for r in q for e in r[3] if e[3] == -1][:4] or ""))
        E = [e for r in R if r[0] == s for e in r[3]]
        print("%-20s %7d %7d %7d  %d / %d, %d" % (s, *tot, sum(e[3] == -1 for e in E), len(E), sum(bool(r[2]) and r[2][-1] == -1 for r in R if r[0] == s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
