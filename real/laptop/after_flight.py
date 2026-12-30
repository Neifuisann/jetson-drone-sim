#!/usr/bin/env python3
"""Everything to do after a flight, in one command: fetch the FC logs, copy the Jetson's files of the flight, update the flight
list, write a health report per flight.

Usage (drone landed and disarmed):
  scripts/ros.sh python3 real/laptop/after_flight.py                 # the newest console session with a flight
  ... --session 20261223_143440                                      # another one
  ... --skip fc            (or jetson)                               # the FC's USB cable is not in; run it again later, it only adds
  ... --dry-run                                                      # say what would be copied, change nothing
  ... --any-link                                                     # copy the bags over Wi-Fi or radio too (slow, 10-100 MB each)
FC logs need the FC's USB-C on this laptop and QGroundControl closed. The Jetson's files need its USB cable.

What it does, in this order; a step that fails is named at the end and does not stop the others:
  1. fc_logs.py: every new log on the FC's card -> data_bench/fclog/fc_<date>/, matched to its flight
  2. from the Jetson into data_bench/flight_sessions/<session>/jetson/: the bags (rec_*), vio_px4/*.csv, offboard/*.jsonl, saved maps,
     vio_live.log. A file belongs to the flight if it was being written during an armed time of that session, by the Jetson's own
     clock, which the console logs next to the laptop's. rsync only adds, nothing is removed on either side
  3. flight_catalog.py: docs/flights.md and data_bench/flights.json
  4. flight_report.py per flight -> data_bench/flight_sessions/<session>/report_<log>.txt, its FAIL and WARN lines on screen
  5. learn_spot.py: a flight from a new take-off spot adds that spot to the hall map on this laptop, when it is sure
Nothing is copied while the Jetson records or the FC is armed: copying a bag then stalls the Nano.
Left to do by hand: one line per flight in docs/flights_notes.json (what happened), which this prints ready to fill in.
"""
import argparse
import calendar
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flight_catalog as cat  # noqa: E402

SESS = os.path.join(cat.DATA, "flight_sessions")
STAMP = re.compile(r"(20\d{6}_\d{6})")
# what the flight stack writes under ~/drone_ws/data; depth 3 = data/rec_x/rec_x_0.db3
FIND = ("cd drone_ws/data && find . -maxdepth 3 -type f \\( -path './rec_*/*' -o -path './vio_px4/*' -o -path './offboard/*' "
        "-o -name 'auto_map_*.npz' -o -name 'vio_live.log' -o -name '.vio_args.json' \\) -printf '%T@ %s %P\\n'")


def stamp(name):
    q = STAMP.search(name)
    return calendar.timegm(time.strptime(q.group(1), "%Y%m%d_%H%M%S")) if q else None


def pick(listing, windows, slack=20.0):
    """listing: 'mtime size path' lines of the Jetson, windows: [(arming, end)] on the Jetson's clock.
    -> {top-level name to copy: bytes}. A bag folder is taken whole."""
    F, W = {}, [(a - slack, b + slack) for a, b in windows]
    for ln in listing.splitlines():
        try:
            m, n, p = ln.split(" ", 2)
            m, n = float(m), int(n)
        except ValueError:
            continue
        k = p.split("/")[0] if p.startswith("rec_") else p
        a = F.setdefault(k, [stamp(k), m, 0])
        a[1], a[2] = max(a[1], m), a[2] + n
    out = {}
    for k, (t0, t1, n) in F.items():
        if k in ("vio_live.log", ".vio_args.json"):  # rewritten at every start of the stack: right only if nothing ran since
            if k == ".vio_args.json" or any(t1 >= a for a, _b in W):
                out[k] = n
        elif t0 is not None and any(t0 <= b and t1 >= a for a, b in W):
            out[k] = n
    return out if any(k != ".vio_args.json" for k in out) else {}


def jetson_busy(ip):
    """Why the Jetson must not be loaded now, or None."""
    for ep in ("status", "flight"):
        try:
            d = json.load(urllib.request.urlopen("http://%s:8093/%s" % (ip, ep), timeout=3))
        except (OSError, ValueError):
            continue  # bench_ctl is not running: nothing records, nothing flies through it
        if (d.get("rec") or {}).get("active"):
            return "the Jetson is recording"
        s = (((d.get("vio_px4") or {}).get("fc") or {}).get("status") or {})
        if s.get("arming_state") == 2 and s.get("age", 99) < 5:
            return "the FC is armed"
    return None


def step_fc(a):
    import fc_logs
    import preflight as pf
    if pf.Fc.find_port() is None:
        return False, "FC not on this laptop's USB"
    if a.dry_run:
        return True, "would fetch the new logs"
    fc = pf.Fc()
    try:
        ok, m, _p = fc_logs.fetch_new(fc)
    finally:
        fc.close()
    return ok, m


def step_jetson(a, ses, flights):
    import jetson_link as jl
    W = [(x["jetson"], x["jetson"] + x["len"]) for x in flights if x.get("jetson")]
    if not W:
        return False, "the console did not log the Jetson's clock in this session"
    ssh = jl.ssh_args(prefer=("cable", "wifi_ap", "wifi", "radio") if a.any_link else ("cable",))
    if ssh is None:
        return False, "Jetson not reachable over %s" % ("any link" if a.any_link else "the USB cable (or use --any-link)")
    busy = jetson_busy(jl.CABLE if ssh == ["jetson"] else ssh[-1].split("@")[-1])
    if busy:
        return False, busy + ": try again later"
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes"] + ssh + [FIND], capture_output=True, text=True)
    if r.returncode not in (0, 1) or not r.stdout:
        return False, "listing failed: %s" % r.stderr.strip()[-200:]
    P = pick(r.stdout, W)
    if not P:
        return False, "no file on the Jetson was written during these flights"
    off = max(abs(x["jetson"] - x["wall"]) for x in flights if x.get("jetson") and x.get("wall"))
    if off > 3600:
        print("  the Jetson's clock was %.1f days off: files of other boots with the same clock may come along" % (off / 86400))
    for k in sorted(P):
        print("  %-50s %8.1f MB" % (k, P[k] / 1e6))
    m = "%d files and bags, %.0f MB" % (len(P), sum(P.values()) / 1e6)
    if a.dry_run:
        return True, "would copy " + m
    d = os.path.join(SESS, ses, "jetson")
    os.makedirs(d, exist_ok=True)
    c = subprocess.run(["rsync", "-a", "--files-from=-", "-r", "-e", "ssh -o ConnectTimeout=5 " + " ".join(ssh[:-1]), ssh[-1] + ":drone_ws/data/", d + "/"],
                       input="\n".join(sorted(P)) + "\n", text=True)
    return c.returncode == 0, m if c.returncode == 0 else "rsync failed with %d (run it again, it goes on where it stopped)" % c.returncode


def step_report(a, ses, flights):
    n, broken = 0, []
    for x in flights:
        if not x.get("ulog"):
            continue
        out = os.path.join(SESS, ses, "report_%s.txt" % x["log"].replace("/", "_"))
        cmd = [sys.executable, os.path.join(HERE, "flight_report.py"), os.path.join(cat.REPO, os.path.expanduser(x["ulog"])),
               "--console", os.path.join(SESS, ses, "console.jsonl")]
        if a.dry_run:
            print("  would write %s" % cat.rel(out))
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        with open(out, "w") as f:
            f.write(r.stdout + r.stderr)
        n += 1
        print("  %s %s, %.0f s in the air -> %s" % (x.get("flight", ""), x["log"], x["air"], cat.rel(out)))
        for ln in (r.stdout + r.stderr).splitlines():
            if re.search(r"\bFAIL\b|\bWARN\b|Traceback", ln):
                print("     " + ln.strip()[:170])
        if r.returncode and "Traceback" in r.stderr:  # cut short: no FAIL line in it means nothing
            broken.append(x["log"])
    if broken:
        return False, "flight_report.py crashed on %s: that report is not complete" % ", ".join(broken)
    return bool(n) or a.dry_run, "%d reports" % n if n else "no FC log for this session yet"


def step_spots(a, flights):
    """A take-off from a new spot is learned into the laptop's hall map (learn_spot.py); without it the drone gets no map there."""
    import preflight
    bags = [os.path.join(cat.REPO, os.path.expanduser(b)) for x in flights for b in x["bags"]]
    if not bags:
        return True, "no bags of these flights here yet"
    if not os.path.exists(preflight.HALL_MAP_FILE):
        return False, "no hall map at %s" % cat.rel(preflight.HALL_MAP_FILE)
    if a.dry_run:
        return True, "would look for the take-off spot of %d bags" % len(bags)
    r = subprocess.run([sys.executable, os.path.join(HERE, "learn_spot.py")] + bags + ["--add"], capture_output=True, text=True)
    print("  " + r.stdout.strip().replace("\n", "\n  "))
    return r.returncode == 0, "%d bags looked at" % len(bags) if r.returncode == 0 else r.stderr.strip().splitlines()[-1][:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="folder name under data_bench/flight_sessions")
    ap.add_argument("--skip", nargs="*", default=[], choices=["fc", "jetson", "report", "spots"])
    ap.add_argument("--any-link", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    quiet = lambda s: None  # noqa: E731
    R = cat.build(quiet)["flights"]
    ses = a.session or max((x["session"] for x in R if x["session"]), default=None)
    if not [x for x in R if x["session"] == ses]:
        print("no armed time in console session %s" % ses)
        return 1
    print("session %s" % ses)
    bad = []

    def step(name, fn):
        if name in a.skip:
            return
        print("%s:" % name, flush=True)
        try:
            ok, m = fn()
        except Exception as e:  # noqa: BLE001  one step must not stop the rest
            ok, m = False, "%s: %s" % (type(e).__name__, e)
        print("  %s%s" % ("" if ok else "NOT DONE: ", m), flush=True)
        if not ok:
            bad.append("%s (%s)" % (name, m))

    step("fc", lambda: step_fc(a))
    step("jetson", lambda: step_jetson(a, ses, [x for x in R if x["session"] == ses]))
    if a.dry_run:
        mine = [x for x in R if x["session"] == ses]
    else:
        mine = [x for x in cat.write_all(print)["flights"] if x["session"] == ses]
    step("report", lambda: step_report(a, ses, mine))
    step("spots", lambda: step_spots(a, mine))
    print("flights:")
    for x in mine:
        print("  %s  %s  armed %.0f s  log %s  bags %s" % (cat.hms(x["wall"]), x.get("flight", "no number"), x["len"], x["log"] or "none",
                                                     ", ".join(os.path.basename(b) for b in x["bags"]) or "none"))
    todo = {x["log"] or cat.hms(x["wall"]): {"flight": "#", "what": ""} for x in mine if "what" not in x}
    if todo:
        print("write what happened into docs/flights_notes.json, then run flight_catalog.py again:")
        print(json.dumps(todo, indent=1))
    if bad:
        print("NOT DONE: " + "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
