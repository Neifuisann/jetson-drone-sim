#!/usr/bin/env python3
"""Replay flights through one or more versions of pos_supervisor.py, several times each, and print one table.

Usage:
  (run with scripts/ros.sh in front, or after: source scripts/env.sh)
  python3 real/laptop/analysis/replay_batch.py snapshot <dir>          # freeze the code of now (real/jetson + real/loopclose) for a later compare
  python3 real/laptop/analysis/replay_batch.py run --out <dir> --bags <bag> [<bag> ...] --truth <folder with <bag name>.npz> \\
      --maps a.npz b.npz ... --sup now=real/jetson/pos_supervisor.py --sup old=<dir>/pos_supervisor.py --repeat 3 --jobs 3
  python3 real/laptop/analysis/replay_batch.py table <out dir> [--truth <other folder>]        # score finished runs again
Bags and their truth files: python3 real/laptop/flight_catalog.py --show <flight>.

Why: replay_bag_supervisor.py plays one bag once. The node runs on real time, so the same code gives different results from run to run
(flight #14 run 2: the lock went 5-6 m wrong in 4 of 6 replays). One run of each version proves nothing: compare 3 or more, and do not
trust a difference smaller than the spread inside one version.

  - --jobs: about 0.3 core each at real speed. More than 3 or 4, or another heavy job beside it, delays the scans and changes the result
  - every run has its own ROS domain (--domain and up), its own copy of the maps, and a log <run>.log. A run over 10 min is stopped
  - the columns are those of replay_bag_supervisor.py; nav_p50 / nav_p95 / home_err in m are the ones to compare
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOL = os.path.join(ROOT, "real", "laptop", "replay_bag_supervisor.py")
COLS = ("lock_s", "ok", "fix_p50", "wrong_fix", "nav_p50", "nav_p95", "home_err", "none")


def snapshot(d):
    if os.path.exists(d):
        raise SystemExit("%s exists already" % d)
    shutil.copytree(os.path.join(ROOT, "real", "jetson"), d, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "gpu"))
    for f in glob.glob(os.path.join(ROOT, "real", "loopclose", "*.py")):
        shutil.copy(f, d)
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(d, "SNAPSHOT"), "w") as f:
        f.write("working tree on top of %s\n" % head)
    print("%s: --sup <name>=%s/pos_supervisor.py" % (d, d))


def score(d):
    """The last {...} line that replay_bag_supervisor.py --score prints."""
    o = subprocess.run([sys.executable, TOOL, "--score", d], capture_output=True, text=True, cwd=ROOT).stdout
    q = [ln for ln in o.splitlines() if ln.startswith("{")]
    return json.loads(q[-1]) if q else None


def num(v):
    return "-" if v is None else "%.2f" % v if isinstance(v, float) else str(v)


def table(out, truth=None):
    G = {}
    for d in sorted(glob.glob(os.path.join(out, "*", "run.json"))):
        d = os.path.dirname(d)
        q = re.match(r"(.+)__(.+)__(\d+)$", os.path.basename(d))
        if not q:
            continue
        if truth:
            j = json.load(open(d + "/run.json"))
            j["truth"] = os.path.abspath(os.path.join(truth, q.group(2) + ".npz"))
            json.dump(j, open(d + "/run.json", "w"))
        G.setdefault((q.group(2), q.group(1)), []).append((q.group(3), score(d)))
    if not G:
        print("no finished runs in %s" % out)
        return 1
    print("%-22s %-10s %3s  %-24s " % ("bag", "version", "run", "map") + " ".join("%9s" % c for c in COLS))
    for (bag, sup), L in sorted(G.items()):
        for n, r in L:
            if r is None:
                print("%-22s %-10s %3s  no score, see its .log" % (bag, sup, n))
                continue
            print("%-22s %-10s %3s  %-24s " % (bag, sup, n, os.path.basename(str(r.get("map")))[:24]) + " ".join("%9s" % num(r.get(c)) for c in COLS))
        v = [r["nav_p95"] for _n, r in L if r and isinstance(r.get("nav_p95"), (int, float))]
        if len(v) > 1:
            print("%-22s %-10s      nav_p95 median %.2f m, spread %.2f-%.2f m over %d runs" % ("", "", statistics.median(v), min(v), max(v), len(v)))
    return 0


def run(a):
    sup = dict(s.split("=", 1) for s in a.sup or ["now=" + os.path.join(ROOT, "real", "jetson", "pos_supervisor.py")])
    jobs = []
    os.makedirs(a.out, exist_ok=True)
    for n in range(a.repeat):  # versions side by side, so that a busy laptop hits them alike
        for b in a.bags:
            bag = os.path.basename(b.rstrip("/"))
            t = os.path.join(a.truth, bag + ".npz")
            if not os.path.exists(t):
                raise SystemExit("no truth %s (make it with real/laptop/lidar_truth.py)" % t)
            for s, p in sup.items():
                jobs.append((os.path.join(a.out, "%s__%s__%d" % (s, bag, n + 1)), b, t, p))
    for p in list(sup.values()) + a.maps:
        if not os.path.exists(p):
            raise SystemExit("no such file: %s" % p)

    def go(k):
        o, b, t, p = jobs[k]
        shutil.rmtree(o, ignore_errors=True)
        with open(o + ".log", "w") as f:
            c = subprocess.run(["timeout", "600", sys.executable, TOOL, b, "--truth", t, "--out", o, "--domain", str(a.domain + k % a.jobs), "--sup", p,
                                "--maps"] + a.maps, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        print("%s: %s" % (os.path.basename(o), "done" if c == 0 else "exit %d, see %s.log" % (c, o)), flush=True)

    print("%d replays, %d at a time" % (len(jobs), a.jobs), flush=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        # one worker per domain: job k and k + jobs must not overlap, so hand the jobs out in fixed lanes
        list(ex.map(lambda lane: [go(k) for k in range(lane, len(jobs), a.jobs)], range(a.jobs)))
    return table(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("snapshot")
    q.add_argument("dir")
    q = sp.add_parser("table")
    q.add_argument("out")
    q.add_argument("--truth")
    q = sp.add_parser("run")
    q.add_argument("--bags", nargs="+", required=True)
    q.add_argument("--truth", required=True)
    q.add_argument("--maps", nargs="+", required=True)
    q.add_argument("--sup", action="append", metavar="NAME=PATH")
    q.add_argument("--out", required=True)
    q.add_argument("--repeat", type=int, default=3)
    q.add_argument("--jobs", type=int, default=3)
    q.add_argument("--domain", type=int, default=61)
    a = ap.parse_args()
    if a.cmd == "snapshot":
        return snapshot(a.dir)
    return table(a.out, a.truth) if a.cmd == "table" else run(a)


if __name__ == "__main__":
    sys.exit(main())
