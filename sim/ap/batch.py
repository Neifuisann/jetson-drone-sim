#!/usr/bin/env python3
"""Run many sim/ap/run_test.py cases, a few at a time, and tabulate the results.

  python3 sim/ap/batch.py <cases_file> [--parallel 2] [--out logs/ap_scen]
  python3 sim/ap/batch.py --table [--out logs/ap_scen]        just print the table again
  python3 sim/ap/batch.py sim/ap/cases_p2p.txt --p2p --parallel 2   competition course cases
                                                            (sim/ap/p2p_test.py, out logs/p2p)

cases_file: one case per line, "<tag> <run_test.py args...>", '#' comments. Each case gets its own
instance slot (SITL ports 5760+10*i, Gazebo partition, ROS domain), so up to --parallel run at once.
One case = one Gazebo with three cameras (~1.5 cores and part of the iGPU) + SITL + OpenVINS
(~0.3 core): 2 at a time keeps the sim near real time on the laptop's 12 threads.
Results: <out>/<tag>/summary.json per case, <out>/results.md (table, regenerated each time).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
COLS = [("vio_err_max", "VIO err max m"), ("hold1_max", "hold max m"), ("hold1_rms", "hold rms m"), ("wp_err_mean", "wp err m"),
        ("wp_overshoot_max", "overshoot m"), ("loop_err", "loop err m"), ("ekf_err_max", "EKF-truth max m"),
        ("vio_fused_pct", "VIO fused %"), ("flow_q_mean", "flow q"), ("vio_sessions", "VIO sessions"),
        ("flow_vel_rmse", "flow vel rmse m/s")]
COLS_P2P = [("elements_passed", "elements passed"), ("gate_dy_max", "gate |dy| max m"), ("min_clearance", "min clearance m"),
            ("min_clearance_at", "at"), ("land_err", "landing err m"), ("est_err_max", "est err max m"),
            ("est_err_mean", "est err mean m"), ("n_aruco", "ArUco fixes"), ("n_lidar", "lidar fixes"),
            ("flight_s", "flight s")]


def table(out, cols=None):
    COLS = cols or globals()["COLS"]
    rows = []
    for tag in sorted(os.listdir(out)):
        f = os.path.join(out, tag, "summary.json")
        if os.path.isfile(f):
            rows.append(json.load(open(f)))
    lines = ["| case | " + " | ".join(c[1] for c in COLS) + " | fail |",
             "|---|" + "---|" * (len(COLS) + 1)]
    for r in rows:
        lines.append("| %s | %s | %s |" % (r["tag"], " | ".join(str(r.get(c[0], "")) for c in COLS),
                                            r.get("fail") or ""))
    txt = "\n".join(lines)
    open(os.path.join(out, "results.md"), "w").write(txt + "\n")
    return txt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="?")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "ap_scen"))
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--p2p", action="store_true", help="cases are sim/ap/p2p_test.py runs (default out logs/p2p)")
    ap.add_argument("--slot-base", type=int, default=0, help="first instance number (to run two batches at once)")
    a = ap.parse_args()
    cols = COLS_P2P if a.p2p else COLS
    if a.p2p and a.out == os.path.join(ROOT, "logs", "ap_scen"):
        a.out = os.path.join(ROOT, "logs", "p2p")
    script = "p2p_test.py" if a.p2p else "run_test.py"
    os.makedirs(a.out, exist_ok=True)
    if a.table or not a.cases:
        print(table(a.out, cols))
        return
    cases = []
    for line in open(a.cases):
        line = line.split("#")[0].strip()
        if line:
            parts = line.split()
            cases.append((parts[0], parts[1:]))
    running = {}  # slot -> (tag, Popen)
    free = list(range(a.slot_base, a.slot_base + a.parallel))
    t0 = time.time()
    while cases or running:
        while cases and free:
            slot = free.pop(0)
            tag, args = cases.pop(0)
            log = open(os.path.join(a.out, tag + ".out"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(HERE, script), "--tag", tag,
                                  "--instance", str(slot), "--out", a.out] + args,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            running[slot] = (tag, p)
            print("[%5.0f s] start %s (slot %d)" % (time.time() - t0, tag, slot), flush=True)
        time.sleep(2)
        for slot, (tag, p) in list(running.items()):
            if p.poll() is not None:
                del running[slot]
                free.append(slot)
                res = ""
                for line in open(os.path.join(a.out, tag + ".out")):
                    if line.startswith("RESULT"):
                        res = line.strip()
                print("[%5.0f s] done %s rc=%d %s" % (time.time() - t0, tag, p.returncode, res[:300]), flush=True)
    print(table(a.out, cols))


if __name__ == "__main__":
    main()
