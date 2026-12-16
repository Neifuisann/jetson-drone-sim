#!/usr/bin/env python3
"""Score offline (scripts/mission_test.py) or Gazebo SITL (scripts/mission_sitl_test.py) mission batches.

Usage:
  python3 scripts/mission_score.py /tmp/mission-offline-1 [--min-clearance 0.45] [--max-land-err 0.15]
Exits 0 iff all unit tests (if present) and all scenario runs pass with zero contacts and clearance >= gate.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="Batch result directory containing *.json files")
    ap.add_argument("--min-clearance", type=float, default=0.45, help="Minimum horizontal clearance gate, m")
    ap.add_argument("--max-land-err", type=float, default=0.15, help="Max landing error gate for landed cases, m")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    args = ap.parse_args()

    unit_path = args.out / "unit_tests.json"
    unit_ok = True
    if unit_path.exists():
        u = json.loads(unit_path.read_text())
        unit_ok = bool(u.get("passed"))
        if not args.json:
            print("Unit tests: %s (%d checks)" % ("PASS" if unit_ok else "FAIL", u.get("count", 0)))

    rows = []
    for p in sorted(args.out.glob("*.json")):
        if p.name == "unit_tests.json":
            continue
        obj = json.loads(p.read_text())
        if isinstance(obj, dict) and "case" in obj and "passed" in obj:
            rows.append(obj)

    if not rows:
        print("FAIL: no scenario JSON files in %s" % args.out, file=sys.stderr)
        return 1

    by_case = collections.defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)

    summary = []
    all_pass = unit_ok
    if not args.json:
        print("| Case | Engine | Pass | Lands | Med/Max Land Err (m) | Min Clr (m) | Contacts | CPU mean/p95 (ms) | Notes |")
        print("|---|---|---:|---:|---|---:|---:|---|---|")

    for case, group in by_case.items():
        n = len(group)
        n_pass = sum(1 for r in group if r.get("passed"))
        n_land = sum(1 for r in group if r.get("landed"))
        contacts = sum(int(r.get("contacts", 0)) for r in group)
        min_clr = min(float(r.get("clearance_m", 0.0)) for r in group)
        errs = [float(r["land_err_m"]) for r in group if r.get("land_err_m") is not None]
        cpus = [float(r["cpu_mean_ms"]) for r in group if r.get("cpu_mean_ms") is not None]
        cpup = [float(r["cpu_p95_ms"]) for r in group if r.get("cpu_p95_ms") is not None]
        engine = group[0].get("engine", "?")
        err_ok = (not errs) or (max(errs) <= args.max_land_err)
        case_ok = (n_pass == n and contacts == 0 and min_clr >= args.min_clearance and err_ok)
        if not case_ok:
            all_pass = False

        err_str = ("%.4f / %.4f" % (float(np.median(errs)), max(errs))) if errs else "—"
        cpu_str = ("%.2f / %.2f" % (float(np.mean(cpus)), max(cpup) if cpup else 0.0)) if cpus else "—"
        note = group[0].get("note", "")
        summary.append({
            "case": case,
            "engine": engine,
            "n": n,
            "passed": n_pass,
            "landed": n_land,
            "min_clearance_m": round(min_clr, 4),
            "contacts": contacts,
            "med_land_err_m": round(float(np.median(errs)), 4) if errs else None,
            "max_land_err_m": round(max(errs), 4) if errs else None,
            "cpu_mean_ms": round(float(np.mean(cpus)), 3) if cpus else None,
            "cpu_p95_ms": round(max(cpup), 3) if cpup else None,
            "ok": case_ok,
        })
        if not args.json:
            print("| %s | %s | %d/%d | %d/%d | %s | %.3f | %d | %s | %s |" % (
                case, engine, n_pass, n, n_land, n, err_str, min_clr, contacts, cpu_str, note))

    if args.json:
        print(json.dumps({"passed": all_pass, "unit_ok": unit_ok, "cases": summary}, indent=2))
    else:
        print("\nOVERALL: %s (%d scenarios, %d total runs)" % (
            "PASS" if all_pass else "FAIL", len(by_case), len(rows)))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
