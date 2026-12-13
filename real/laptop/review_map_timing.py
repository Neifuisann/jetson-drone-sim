#!/usr/bin/env python3
"""Review ONE pos_timing_*.csv from pos_supervisor.py --log with --self-map enabled.

  python3 real/laptop/review_map_timing.py path/to/pos_timing_YYYYMMDD_HHMMSS.csv [--json]

Offline, stdlib only. A long tick interval means callbacks started far apart. Long work
means time from callback start to the local publish return or skip. Repeated skipped
callbacks can create a publication gap even at regular timer cadence. A published position
may be propagated/held; it is not proof of a fresh independent fix or reception by PX4.
"""
import argparse
import collections
import csv
import json
import math


PUBLISH = ("published", "velocity_only", "empty_ev")
SKIP = ("wait_sync", "wait_clock", "no_output")
SCOPE = "Local callback starts and publish() returns only; not FC receipt or evidence of causation."


def number(row, key):
    try:
        v = float(row[key])
        if math.isfinite(v):
            return v
    except (ValueError, TypeError, KeyError):
        pass
    raise ValueError("missing or invalid %s in pos_timing CSV" % key)


def check(row, key, expected):
    # Independent monotonic seconds are rounded to 1 us, intervals to 0.001 ms.
    if expected is None:
        valid = row.get(key) == ""
    else:
        valid = abs(number(row, key) - expected) < 0.005
    if not valid:
        raise ValueError("inconsistent %s at mono_s=%s; check for lost or mixed rows" % (key, row["mono_s"]))


def review(rows):
    ordered = sorted((number(r, "mono_s"), i, r) for i, r in enumerate(rows))
    if any(not r.get("event") or None in r or None in r.values() for _, _, r in ordered):
        raise ValueError("malformed timing row")
    marks = [(t, r["event"]) for t, _, r in ordered if r["event"].startswith("map_")]
    callbacks = [(t, r) for t, _, r in ordered if not r["event"].startswith("map_")]
    if not callbacks:
        raise ValueError("no completed supervisor ticks")

    warnings = []
    phases = {}
    names = [e for _, e in marks]
    if names == ["map_request", "map_start", "map_failed"]:
        warnings.append("First map build failed.")
    elif (names[:3] != ["map_request", "map_start", "map_built"] or len(names) != 6
          or names[3] not in ("map_saved", "map_save_failed") or names[4:] != ["map_indexed", "map_installed"]):
        warnings.append("Missing or inconsistent first-map landmarks; reporting whole trace only.")
        marks = []
    elif names[3] == "map_save_failed":
        warnings.append("Map save failed.")
    for name, (a, _), (b, _) in zip(("dispatch", "build", "save", "index", "install"), marks, marks[1:]):
        phases[name] = (a, b)

    groups = {"all": {"skips": 0}}
    for key, (a, b) in phases.items():
        groups[key] = {"span_ms": round((b - a) * 1000, 3), "skips": 0}
    if phases:
        groups["outside"] = {"skips": 0}

    def interval(key, a, b):
        if a is None:
            return None
        if b < a:
            raise ValueError("backwards interval in " + key)
        ms = (b - a) * 1000
        overlap = {p: (min(b, y) - max(a, x)) * 1000 for p, (x, y) in phases.items()
                   if min(b, y) > max(a, x)}
        touched = list(overlap) or (["outside"] if phases else [])
        for p in ["all"] + touched:
            group = groups[p]
            if ms > group.get(key, -1):
                group[key] = round(ms, 3)
                if key == "pub_ms" and p in phases:
                    group["pub_overlap_ms"] = round(overlap[p], 3)
        return ms

    prev_tick = prev_end = prev_pub = prev_pos = first_pub = None
    counts = collections.Counter()
    for end, row in callbacks:
        event = row["event"]
        if event not in PUBLISH + SKIP:
            raise ValueError("unknown callback event: %r" % event)
        counts[event] += 1
        tick = number(row, "tick_mono_s")
        if prev_end is not None and tick < prev_end:
            raise ValueError("overlapping callbacks; check for mixed traces")
        check(row, "tick_dt_ms", interval("tick_ms", prev_tick, tick))
        interval("work_ms", tick, end)
        prev_tick, prev_end = tick, end
        if event in SKIP:
            groups["all"]["skips"] += 1
            if phases:
                p = next((p for p, (x, y) in phases.items() if x <= end < y), "outside")
                groups[p]["skips"] += 1
            check(row, "pub_dt_ms", None)
            check(row, "pub_build_overlap_ms", None)
            continue
        check(row, "pub_dt_ms", interval("pub_ms", prev_pub, end))
        if prev_pub is None:
            check(row, "pub_build_overlap_ms", None)
        elif phases:
            a, b = phases["build"]
            check(row, "pub_build_overlap_ms", max(0.0, min(b, end) - max(a, prev_pub)) * 1000)
        if first_pub is None:
            first_pub = end
        prev_pub = end
        if event == "published":
            interval("pos_ms", prev_pos, end)
            prev_pos = end
    if phases and (first_pub is None or first_pub >= marks[0][0] or prev_pub <= marks[-1][0]):
        warnings.append("No local publications bracketing the entire map worker; gap evidence is incomplete.")
    return {"scope": SCOPE, "events": dict(counts), "landmarks": names, "maxima": groups, "warnings": warnings}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        with open(args.csv, newline="") as f:
            rows = csv.DictReader(f)
            required = {"event", "mono_s", "tick_mono_s", "tick_dt_ms", "pub_dt_ms", "pub_build_overlap_ms"}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError("expected a pos_timing_*.csv")
            result = review(rows)
    except (OSError, csv.Error, ValueError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return
    print(SCOPE)
    print("Callback outcomes:", " ".join("%s=%d" % item for item in sorted(result["events"].items())))
    print("Tick = start to start; work = start to publish return or skip; pub = any local publish.")
    print("Maxima in ms; skips counted at callback end. Crossing intervals count in each phase touched.")
    print("pub_overlap = time in that phase of its longest publish interval; pos excludes velocity-only/empty.")
    columns = ("span_ms", "tick_ms", "work_ms", "pub_ms", "pub_overlap_ms", "pos_ms", "skips")
    print("%-10s" % "phase" + "".join("%16s" % s for s in columns))
    for name, group in result["maxima"].items():
        print("%-10s" % name + "".join("%16s" % group.get(s, "-") for s in columns))
    for message in result["warnings"]:
        print("WARNING:", message)


if __name__ == "__main__":
    main()
