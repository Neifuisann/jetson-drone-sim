#!/usr/bin/env python3
"""One list of every flight: real time, FC log, console session, Jetson bag, map, reference track, what happened.

Usage:
  scripts/ros.sh python3 real/laptop/flight_catalog.py            # rescan data_bench -> data_bench/flights.json + docs/flights.md
  python3 real/laptop/flight_catalog.py --show 14            # one flight (number, 14.2, FC log name, bag name, session or 2026-12-23), all paths
  scripts/ros.sh python3 real/laptop/flight_catalog.py --loose  # bags, FC logs and sessions that belong to no flight

Why: one flight leaves an FC ULog, a console session and a Jetson bag, and their clocks were up to 14 days apart: old FC logs say
2000-01-01, and the Jetson has no clock battery, so bags are named rec_20261209_* on many different days.

How:
  - a flight is one armed time of 5 s or more, seen by the console (laptop clock, the reference) or by an FC log
  - FC log -> console: fc_logs.match_boot (all armed times of one boot must fit one clock offset). Only console times before the file
    was copied and at most 4 days older are looked at
  - bag -> console: the console logs the Jetson's clock next to the laptop's. A bag belongs to the armed time it overlaps, in its own
    session folder if it lies in one, else in a session from before the copy
  - what cannot be matched stays in the list as "unknown", it is not guessed
What happened, and the flight number, come from docs/flights_notes.json (edit that one by hand; key = laptop time of arming, or the FC
log's name where no console saw the flight). Scans are cached in data_bench/.flight_cache.json, so a rescan reads only new files.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

DATA = os.path.join(REPO, "data_bench")
LOG_BAY = os.path.expanduser("~/Documents/log_bay")  # older copies of the Kakute's logs, with their sessNNN names
CACHE = os.path.join(DATA, ".flight_cache.json")
OUT = os.path.join(DATA, "flights.json")
NOTES = os.path.join(REPO, "docs", "flights_notes.json")
MD = os.path.join(REPO, "docs", "flights.md")
MIN_ARMED_S = 5.0
VER = 5  # raise it when a scan function changes: the cache is then dropped


def rel(p):
    return p.replace(os.path.expanduser("~"), "~", 1) if p.startswith(LOG_BAY) else os.path.relpath(p, REPO)


def copied(p):
    """When the file came onto this laptop (creation time). rsync -a keeps the old modification time, which is the Jetson's clock."""
    try:
        b = int(subprocess.run(["stat", "-c", "%W", p], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        b = 0
    return b or os.path.getmtime(p)


def hms(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def scan_console(path):
    """[{wall, jetson, len, air, map, session}] of one console.jsonl."""
    out, cur, last_air = [], None, None
    name = os.path.basename(os.path.dirname(path))
    for ln in open(path, errors="replace"):
        if '"arming_state"' not in ln:
            continue
        try:
            j = json.loads(ln)
        except ValueError:
            continue
        d = j.get("data") if isinstance(j.get("data"), dict) else {}
        v = d.get("vio_px4") if isinstance(d.get("vio_px4"), dict) else {}
        fc = v.get("fc") if isinstance(v.get("fc"), dict) else (d if j.get("kind") == "fc_dds" else {})
        s = fc.get("status")
        if not isinstance(s, dict) or not isinstance(s.get("age"), (int, float)) or s["age"] > 3.0:
            continue
        if isinstance(v.get("age"), (int, float)) and v["age"] > 3.0:
            continue  # the Jetson's state file is old: it repeats the last flight
        t, armed = j["t"], s.get("arming_state") == 2
        if armed and cur is None:
            cur = {"wall": t, "jetson": None, "end": t, "air": 0.0, "map": None, "session": name}
            last_air = None
        if cur is None:
            continue
        if armed:
            if cur["jetson"] is None:
                jc = d.get("jetson_clock_s") or v.get("t")
                cur["jetson"] = None if jc is None else round(jc - (t - cur["wall"]), 1)
            land = fc.get("land")
            air = isinstance(land, dict) and land.get("landed") is False
            if air and last_air is not None:
                cur["air"] += min(3.0, t - last_air)
            last_air = t if air else None
            am = v.get("auto_map") if isinstance(v.get("auto_map"), dict) else {}
            m = (am.get("active_map") or "").replace(".npz", "") + {"ready": " (built in flight)"}.get(am.get("status"), "")
            if am.get("active_map") and am.get("status") in ("matched", "ready") and m not in (cur["map"] or "").split(" > "):
                cur["map"] = m if cur["map"] is None or cur["map"] == "auto" else cur["map"] + " > " + m
            elif cur["map"] is None and isinstance(d.get("vio_args"), dict) and d["vio_args"].get("lidar_map") not in (None, "", "none"):
                cur["map"] = d["vio_args"]["lidar_map"]
            cur["end"] = t
        else:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    for c in out:
        c["len"], c["air"] = round(c.pop("end") - c["wall"] + 0.5, 1), round(c["air"], 1)
    return out


def scan_ulog(path):
    """{t0, t1: s since boot, arms: [[start, length, s in the air]]}"""
    from pyulog import ULog
    u = ULog(path, ["vehicle_status", "vehicle_land_detected"])
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    r = {"t0": u.start_timestamp / 1e6, "t1": u.last_timestamp / 1e6, "arms": []}
    s, ld = D.get("vehicle_status"), D.get("vehicle_land_detected")
    if s is None:
        return r
    t, a, st = s["timestamp"] / 1e6, s["arming_state"], None
    for i in range(len(t)):
        if a[i] == 2 and st is None:
            st = float(t[i])
        if st is not None and (a[i] != 2 or i == len(t) - 1):
            e, air = float(t[i]), 0.0
            if ld is not None:
                q, z = ld["timestamp"] / 1e6, ld["landed"]
                for k in range(len(q)):
                    if not z[k]:
                        air += max(0.0, min(e, q[k + 1] if k + 1 < len(q) else e) - max(st, q[k]))
            r["arms"].append([round(st, 1), round(e - st, 1), round(float(air), 1)])
            st = None
    return r


def scan_bag(path):
    """{t, len} on the Jetson's clock from a bag folder's metadata.yaml."""
    m = open(os.path.join(path, "metadata.yaml")).read()
    n = re.findall(r"nanoseconds(?:_since_epoch)?:\s*(\d+)", m)
    return {"len": round(int(n[0]) / 1e9, 1), "t": round(int(n[1]) / 1e9, 1)} if len(n) >= 2 else {}


class Cache:
    def __init__(self):
        try:
            self.d = json.load(open(CACHE))
        except (IOError, OSError, ValueError):
            self.d = {}
        if self.d.get("ver") != VER:
            self.d = {"ver": VER}
        self.new = 0

    def get(self, path, probe, fn):
        st = os.stat(probe)
        k, sig = rel(path), [st.st_size, int(st.st_mtime)]
        e = self.d.get(k)
        if e is None or e["sig"] != sig:
            try:
                v = fn(path)
            except Exception as x:  # noqa: BLE001  one damaged file must not stop the list
                v = {"error": str(x)[:120]}
            e = self.d[k] = {"sig": sig, "v": v}
            self.new += 1
        return e["v"]

    def save(self):
        with open(CACHE + ".tmp", "w") as f:
            json.dump(self.d, f)
        os.replace(CACHE + ".tmp", CACHE)


def boots(logs):
    """Group [(path, scan)] into boots: by the sessNNN in the name, else logs of one folder with rising numbers and rising times."""
    out, cur, last = {}, None, None
    def key(p):
        n = re.search(r"log(\d+)", os.path.basename(p))
        return os.path.dirname(p), int(n.group(1)) if n else 0
    for p, s in sorted(logs, key=lambda x: key(x[0])):
        q = re.search(r"sess(\d+)", os.path.basename(p))
        if q:
            out.setdefault(os.path.dirname(p) + "/sess" + q.group(1), []).append((p, s))
            continue
        if last is None or last[0] != os.path.dirname(p) or key(p)[1] != last[1] + 1 or s["t0"] < last[2] - 1:
            cur = p
        out.setdefault(cur, []).append((p, s))
        last = (os.path.dirname(p), key(p)[1], s["t1"])
    return list(out.values())


def build(say=print):
    import fc_logs
    c = Cache()
    seen = []
    for f in sorted(glob.glob(os.path.join(DATA, "flight_sessions", "**", "console.jsonl"), recursive=True)):
        r = c.get(f, f, scan_console)
        seen += [dict(x) for x in r] if isinstance(r, list) else []
    seen = [x for x in seen if x["len"] >= MIN_ARMED_S]
    seen.sort(key=lambda x: x["wall"])
    U, dup, alias = [], {}, {}
    for f in sorted(glob.glob(os.path.join(DATA, "**", "*.ulg"), recursive=True)) + sorted(glob.glob(LOG_BAY + "/kakute_*/*.ulg")):
        if "/sim_" in f:
            continue
        r = c.get(f, f, scan_ulog)
        if "error" in r:
            say("cannot read %s: %s" % (rel(f), r["error"]))
            continue
        k = (os.path.getsize(f), json.dumps(r))
        if k in dup:  # the same log copied twice; one of the names may have the FC's sessNNN
            if "sess" in f and "sess" not in dup[k]:
                alias[dup[k]] = f
            continue
        dup[k] = f
        U.append((f, r))
    F, used = [dict(x, ulog=None, log=None, bags=[], alt=[]) for x in seen], set()
    for b in sorted(boots(U), key=lambda b: min(copied(p) for p, _s in b)):
        arms = [(p, a[0], a[1], a[2]) for p, s in b for a in s["arms"]]
        mt = min(copied(p) for p, _s in b)
        near = [i for i, x in enumerate(F) if x["wall"] and x["ulog"] is None and mt - 4 * 86400 < x["wall"] < mt + 120]
        hit = fc_logs.match_boot([(a[1], a[2]) for a in arms], [F[i] for i in near])
        back = {id(F[i]): i for i in near}
        n_ok = 0
        for k, (p, t, n, air) in enumerate(arms):
            if n < MIN_ARMED_S:
                continue
            i = back.get(id(hit[k])) if k in hit else None
            if i is not None and F[i]["ulog"] is None:
                same = [x for x in near if abs(F[x]["len"] - n) <= 2.5 and x != i] if len(hit) == 1 else []
                F[i].update(ulog=rel(p), log=log_name(alias.get(p, p)), ulog_t=t, len=n, air=air, alt=[hms(F[x]["wall"]) for x in same])
                n_ok += 1
            else:
                F.append({"wall": None, "before": mt, "jetson": None, "len": n, "air": air, "map": None, "session": None, "ulog": rel(p), "log": log_name(alias.get(p, p)),
                          "ulog_t": t, "bags": [], "alt": []})
        used.update(p for p, _s in b if any(a[1] >= MIN_ARMED_S for a in _s["arms"]))
    B = []
    for m in sorted(glob.glob(os.path.join(DATA, "**", "metadata.yaml"), recursive=True)):
        d = os.path.dirname(m)
        if not os.path.basename(d).startswith("rec_"):
            continue
        r = dict(c.get(d, m, scan_bag), path=rel(d))
        B.append(r)
        if "t" not in r:
            continue
        q = re.search(r"flight_sessions/([^/]+)/", r["path"] + "/")
        mt = copied(m)
        best = []
        for i, x in enumerate(F):
            if x["wall"] is None or x["jetson"] is None or (q and x["session"] != q.group(1)):
                continue
            if not q and not mt - 3 * 86400 < x["wall"] < mt:
                continue
            ov = min(r["t"] + r["len"], x["jetson"] + x["len"]) - max(r["t"], x["jetson"])
            if ov > 3:
                best.append((ov, i))
        r["n_match"] = len(best)
        if q or len({F[i]["session"] for _o, i in best}) == 1:
            for ov, i in best:
                F[i]["bags"].append(r["path"])
            r["flight"] = bool(best)
        elif best:
            for ov, i in best:
                F[i]["alt"].append("maybe " + r["path"])
            r["flight"] = True
    truth = {}
    for p in sorted(glob.glob(os.path.join(DATA, "map_ba_*", "truth", "*.npz"))):
        truth[os.path.basename(p)[:-4]] = rel(p)
    for x in F:
        x["truth"] = [truth[os.path.basename(b)] for b in x["bags"] if os.path.basename(b) in truth]
    c.save()
    F.sort(key=lambda x: x["wall"] or x["before"])
    notes = json.load(open(NOTES)) if os.path.exists(NOTES) else {}
    left = set(notes)
    for x in F:
        for k in ([hms(x["wall"])[:16], hms(x["wall"])] if x["wall"] else []) + [x["log"]]:
            if k in notes:
                x.update({q: notes[k][q] for q in ("flight", "what", "doc") if q in notes[k]})
                left.discard(k)
    loose = {"bags": [b["path"] for b in B if not b.get("flight")], "logs": [rel(p) for p, _s in U if p not in used]}
    ses = {x["session"] for x in F}
    loose["sessions"] = sorted(os.path.basename(d) for d in glob.glob(os.path.join(DATA, "flight_sessions", "2*")) if os.path.basename(d) not in ses)
    say("%d flights (%d with FC log, %d with bag, %d without a real time), %d files read new" % (
        len(F), sum(bool(x["ulog"]) for x in F), sum(bool(x["bags"]) for x in F), sum(x["wall"] is None for x in F), c.new))
    if left:
        say("notes that fit no flight: %s" % ", ".join(sorted(left)))
    return {"flights": F, "loose": loose}


def log_name(p):
    """data_bench/fclog/fc_20261223/sess265_log101.ulg -> sess265/log101"""
    if not p:
        return None
    n = os.path.basename(p)[:-4]
    q = re.search(r"(sess\d+)_(log\d+)", n)
    if q:
        return "%s/%s" % q.groups()
    q = re.match(r"(log\d+)", n)
    return q.group(1) if q else n


def write_md(r):
    L = ["# Flights", "",
         "Every armed time of 5 s or more that a file on the laptop knows about, newest first. Written by `python3 real/laptop/flight_catalog.py`:",
         "do not edit it here. Flight numbers and the last column come from [flights_notes.json](flights_notes.json).", "",
         "- **When** = laptop clock at arming. \"before\" = no console saw it, only the day the FC log was copied is known.",
         "- **Armed / air** in seconds (air: the FC's land detector; 0 = never left the ground).",
         "- **Bag** names use the Jetson's clock, which was wrong until 2026-12-23. `?` = the time fits more than one session.",
         "- Full paths, the reference track, and files that belong to no flight: `flight_catalog.py --show <number, log, bag or date>` and `--loose`.", "",
         "| When | Flight | Armed / air | FC log | Console session | Jetson bag | Lidar map | Ref | What happened |", "|---|---|---|---|---|---|---|---|---|"]
    for x in reversed(r["flights"]):
        when = hms(x["wall"])[:16] if x["wall"] else "before " + hms(x["before"])[:10]
        bags = [os.path.basename(b) for b in x["bags"]] + [os.path.basename(a) + " ?" for a in x["alt"] if a.startswith("maybe")]
        what = x.get("what", "unknown")
        if x.get("doc"):
            what += " [doc](%s)" % x["doc"]
        L.append("| %s | %s | %.0f / %.0f | %s | %s | %s | %s | %s | %s |" % (
            when, x.get("flight", ""), x["len"], x["air"], (x["log"] or "none") + (" ?" if any(a[0] == "2" for a in x["alt"]) else ""),
            x["session"] or "none", ", ".join(bags) or "none", (x["map"] or "unknown").replace(".npz", ""), "yes" if x["truth"] else "", what))
    with open(MD, "w") as f:
        f.write("\n".join(L) + "\n")


def show(r, key):
    n = 0
    for x in r["flights"]:
        hay = " ".join([str(x.get("ulog")), str(x["log"]), str(x["session"]), " ".join(x["bags"]), hms(x["wall"]) if x["wall"] else ""])
        no = str(x.get("flight", "")).lstrip("#")
        if key.lstrip("#") in (no, no.split(".")[0]) or (len(key) > 3 and key in hay):
            n += 1
            print("%s  flight %s  armed %.0f s, air %.0f s" % (hms(x["wall"]) if x["wall"] else "time unknown", x.get("flight", "-"), x["len"], x["air"]))
            print("  FC log   %s%s" % (x["ulog"], " (armed at %.1f s of the log's clock)" % x["ulog_t"] if x["ulog"] else ""))
            print("  console  %s" % ("data_bench/flight_sessions/%s/console.jsonl" % x["session"] if x["session"] else None))
            if x["jetson"]:
                print("  Jetson clock at arming %s (%+.1f days)" % (time.strftime("%Y%m%d_%H%M%S", time.gmtime(x["jetson"])), (x["jetson"] - x["wall"]) / 86400))
            for k in ("bags", "truth", "alt"):
                for p in x[k]:
                    print("  %-8s %s" % (k, p))
            print("  map      %s\n  what     %s  %s" % (x["map"] or "unknown", x.get("what", "unknown"), x.get("doc", "")))
    if not n:
        print("nothing found for %r" % key)
    return 0 if n else 1


def write_all(say=print):
    r = build(say)
    with open(OUT + ".tmp", "w") as f:
        json.dump(r, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    write_md(r)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", metavar="KEY")
    ap.add_argument("--loose", action="store_true")
    a = ap.parse_args()
    if a.show and os.path.exists(OUT):
        return show(json.load(open(OUT)), a.show)
    r = write_all()
    if a.show:
        return show(r, a.show)
    if a.loose:
        for k, v in r["loose"].items():
            print("%s (%d):\n  %s" % (k, len(v), "\n  ".join(v)))
    print("wrote %s and %s" % (rel(OUT), rel(MD)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
