#!/usr/bin/env python3
"""An animated top-down replay of one p2p_test.py run, as a single HTML page.

  python3 sim/ap/replay_html.py logs/p2p/<tag> [out.html]      default out: <run dir>/replay.html

Reads <run dir>/track.csv (20 Hz, Gazebo truth + the mission's estimate and target) and
summary.json, and draws the course from sim/ap/course.py (buildings, gates, tunnel, pads) with the
nominal fast path. The page plays the flight (1-30x), with a chase view around the drone and a
speed strip to seek in. 5 Hz is kept (positions are interpolated between samples): ~60 KB for a
283 s run, small enough to inline. Standard library + numpy only.
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import course  # noqa: E402


def label(phase):
    """Track phase -> what a viewer calls it, and a group for the colour."""
    for pre, name, grp in (("course", "Delivery %s: out", "out"), ("return", "Delivery %s: back", "back"),
                           ("pick", "Pick-up %s", "hover"), ("drop", "Put-down %s", "hover")):
        if phase.startswith(pre) and phase[len(pre):].isdigit():
            return name % phase[len(pre):], grp
    return {"climb": ("Take-off", "other"), "start": ("Take-off", "other"), "to_box": ("To the box", "other"),
            "box": ("Over the box", "hover"), "pad_low": ("Over the pad", "hover"),
            "to_start": ("To the start", "other"), "land_start": ("Landing", "other"),
            "land_pad": ("Landing", "other"), "course": ("Course", "out"),
            "return": ("Back", "back")}.get(phase, (phase, "other"))


def nominal_path():
    try:
        import numpy as np
        sys.argv = sys.argv[:1]
        import importlib.util
        spec = importlib.util.spec_from_file_location("p2p", os.path.join(HERE, "p2p_test.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        P, _ = m.fillet(course.fast_wps(), ds=0.25)
        return [[round(float(x), 2), round(float(y), 2)] for x, y in P]
    except Exception:  # the page still works without it
        return [[x, y] for x, y in course.path("t4")]


def main():
    run = os.path.abspath(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(run, "replay.html")
    rows = list(csv.DictReader(open(os.path.join(run, "track.csv"))))
    summ = json.load(open(os.path.join(run, "summary.json")))
    phases, keep, t_last = [], [], -1e9
    for r in rows:
        t = float(r["t"])
        if t - t_last < 0.2 - 1e-6:
            continue
        t_last = t
        name, grp = label(r["phase"])
        if not phases or phases[-1][0] != name:
            phases.append([name, grp, t])
        keep.append(r)
    t0 = float(keep[0]["t"])
    f = lambda r, k: round(float(r[k]), 2)
    data = {
        "t": [round(float(r["t"]) - t0, 2) for r in keep],
        "x": [f(r, "x") for r in keep], "y": [f(r, "y") for r in keep], "z": [f(r, "z") for r in keep],
        "ex": [f(r, "est_x") for r in keep], "ey": [f(r, "est_y") for r in keep],
        "tx": [f(r, "tgt_x") for r in keep], "ty": [f(r, "tgt_y") for r in keep],
        "c": [f(r, "clearance") for r in keep],
        "names": sorted(set(r["nearest"] for r in keep)),
        "phases": [[n, g, round(t - t0, 2)] for n, g, t in phases],
    }
    data["n"] = [data["names"].index(r["nearest"]) for r in keep]
    geo = {
        "obst": [[n, cx, cy, sx, sy] for n, cx, cy, cz, sx, sy, sz in course.obstacles()],
        "pads": [[k, x, y] for k, (x, y) in course.PADS.items()],
        "box": list(course.BOX_XY), "gates": [list(g) for g in course.GATES], "tunnel": list(course.TUNNEL),
        "path": nominal_path(), "r": course.DRONE_R,
    }
    info = {k: summ.get(k) for k in ("tag", "seed", "flight_s", "elements_passed", "min_clearance",
                                     "min_clearance_at", "land_err", "gate_dy_max", "wind", "fans", "speed",
                                     "speed_open", "flow_scale")}
    html = open(os.path.join(HERE, "replay_template.html")).read()
    html = (html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
                .replace("/*GEO*/null", json.dumps(geo, separators=(",", ":")))
                .replace("/*INFO*/null", json.dumps(info, separators=(",", ":"))))
    open(out, "w").write(html)
    print("%s: %d samples, %.0f KB" % (out, len(keep), len(html) / 1024.0))


if __name__ == "__main__":
    main()
