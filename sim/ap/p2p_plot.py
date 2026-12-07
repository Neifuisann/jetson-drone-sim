#!/usr/bin/env python3
"""Diagnostic plots for Gazebo closed-loop runs (sim/ap/p2p_test.py).

Usage:
  python3 sim/ap/p2p_plot.py <run_dir> [--out path.png] [--dpi 150] [--no-zoom]
  python3 sim/ap/p2p_plot.py <run_dir1> <run_dir2> ... [--out compare.png] [--dpi 150] [--no-zoom]

Reads track.csv, policy.csv (optional), fixes.csv (optional), and summary.json (optional).
Single run renders top-down full course + zoomed obstacle corridor (x 23..72 m) with DRONE_R
circles and est->truth vectors, plus 4 stacked time-series panels. Multi-run overlays runs
aligned to course start (t_course = 0).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "real" / "jetson"))

import course  # noqa: E402
import rl_policy_np as rlp  # noqa: E402


PHASE_COLORS = {
    "start": "#e8eef5",
    "to_box": "#f3f0ea",
    "box": "#fdf3d7",
    "course": "#e8f6ea",
    "pad_low": "#fdf3d7",
    "return": "#eef2fa",
    "land_pad": "#f7e8e8",
    "land_start": "#f7e8e8",
}

RUN_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


def policy_goals():
    P = rlp.PLANE
    (g1x, g1y), (g2x, g2y) = course.GATES
    tx, ty = course.TUNNEL
    g = []
    for i, (x, y) in enumerate(course.GAPS):
        g.append((x, y, P, 0.0, 1.0 if i % 2 == 0 else -1.0, 1.3))
    g += [(g1x, g1y, P, 1.0, 0.0, 1.0), (g2x, g2y, P, 1.0, 0.0, 1.0),
          (tx - 1.5, ty, P, 1.0, 0.0, 1.5), (tx + 1.5, ty, P, 1.0, 0.0, 1.5)]
    pad = course.PADS[10]
    g.append((pad[0], pad[1], rlp.FINAL, 0.0, 0.0, 0.0))
    return g


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _read_csv(path):
    if not path.exists():
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def load_run(run_dir):
    d = Path(run_dir)
    if not d.is_dir():
        raise FileNotFoundError("run directory not found: %s" % d)

    summary = {}
    sp = d / "summary.json"
    if sp.exists():
        with open(sp, "r") as f:
            summary = json.load(f)

    trows = _read_csv(d / "track.csv")
    if not trows:
        raise ValueError("empty or missing track.csv in %s" % d)

    track = {
        "t": np.array([_f(r.get("t")) for r in trows], dtype=float),
        "phase": [r.get("phase", "") for r in trows],
        "x": np.array([_f(r.get("x")) for r in trows], dtype=float),
        "y": np.array([_f(r.get("y")) for r in trows], dtype=float),
        "z": np.array([_f(r.get("z")) for r in trows], dtype=float),
        "est_x": np.array([_f(r.get("est_x")) for r in trows], dtype=float),
        "est_y": np.array([_f(r.get("est_y")) for r in trows], dtype=float),
        "vio_q": np.array([_f(r.get("vio_q")) for r in trows], dtype=float),
        "clearance": np.array([_f(r.get("clearance")) for r in trows], dtype=float),
        "nearest": [r.get("nearest", "") for r in trows],
        "depth_min": np.array([_f(r.get("depth_min")) for r in trows], dtype=float),
    }
    track["est_err"] = np.hypot(track["est_x"] - track["x"], track["est_y"] - track["y"])

    prows = _read_csv(d / "policy.csv")
    policy = None
    if prows:
        policy = {
            "t": np.array([_f(r.get("t")) for r in prows], dtype=float),
            "phase": [r.get("phase", "") for r in prows],
            "goal_i": np.array([_f(r.get("goal_i")) for r in prows], dtype=float),
            "vx": np.array([_f(r.get("vx")) for r in prows], dtype=float),
            "vy": np.array([_f(r.get("vy")) for r in prows], dtype=float),
            "cmd_x": np.array([_f(r.get("cmd_x")) for r in prows], dtype=float),
            "cmd_y": np.array([_f(r.get("cmd_y")) for r in prows], dtype=float),
            "depth_min": np.array([_f(r.get("depth_min")) for r in prows], dtype=float),
            "lidar_min": np.array([_f(r.get("lidar_min")) for r in prows], dtype=float),
            "ms": np.array([_f(r.get("ms")) for r in prows], dtype=float),
        }

    frows = _read_csv(d / "fixes.csv")
    fixes = {"t": np.array([], float), "kind": [], "x": np.array([], float), "y": np.array([], float),
             "used": np.array([], int)}
    if frows:
        fixes = {
            "t": np.array([_f(r.get("t")) for r in frows], dtype=float),
            "kind": [r.get("kind", "") for r in frows],
            "x": np.array([_f(r.get("x")) for r in frows], dtype=float),
            "y": np.array([_f(r.get("y")) for r in frows], dtype=float),
            "used": np.array([1 if _f(r.get("used")) == 1.0 else 0 for r in frows], dtype=int),
        }

    # Fill minimal summary fallbacks if summary.json was missing or had null/NaN fields
    if not summary.get("tag"):
        summary["tag"] = d.name
    if not np.isfinite(_f(summary.get("min_clearance"))) and np.isfinite(track["clearance"]).any():
        idx = int(np.nanargmin(track["clearance"]))
        summary["min_clearance"] = round(float(track["clearance"][idx]), 3)
        summary["min_clearance_at"] = track["nearest"][idx]
    need_emean = not np.isfinite(_f(summary.get("est_err_mean")))
    need_emax = not np.isfinite(_f(summary.get("est_err_max")))
    if need_emean or need_emax:
        fe = track["est_err"][np.isfinite(track["est_err"])]
        if fe.size:
            if need_emean:
                summary["est_err_mean"] = round(float(fe.mean()), 3)
            if need_emax:
                summary["est_err_max"] = round(float(fe.max()), 3)
    if not np.isfinite(_f(summary.get("flight_s"))) and len(track["t"]) >= 2:
        summary["flight_s"] = round(float(track["t"][-1] - track["t"][0]), 1)

    return {"dir": d, "summary": summary, "track": track, "policy": policy, "fixes": fixes}


def draw_course(ax, show_mid_markers=False, show_goals=True, zoomed=False):
    # Pads (5 x 3 m)
    for pid, (px, py) in course.PADS.items():
        fc = "#dce8dc" if pid in (0, 10) else "#ececec"
        ec = "#2d6a4f" if pid in (0, 10) else "#999999"
        ax.add_patch(Rectangle((px - 2.5, py - 1.5), 5.0, 3.0, facecolor=fc, edgecolor=ec, lw=1.0, zorder=1))
        if pid in (0, 10) or not zoomed:
            ax.text(px, py + (1.9 if pid != 12 else -2.1), "P%d" % pid, fontsize=7 if pid not in (0, 10) else 8,
                    ha="center", va="center", color="#333333", fontweight="bold" if pid in (0, 10) else "normal",
                    clip_on=True)

    # Box
    bx, by = course.BOX_XY
    ax.plot(bx, by, "s", color="#b07d2b", ms=5, zorder=3, label=None)
    if not zoomed:
        ax.text(bx + 0.8, by + 0.5, "BOX", fontsize=7, color="#7a5315", clip_on=True)

    # Obstacles
    for name, cx, cy, cz, sx, sy, sz in course.obstacles():
        x0, y0 = cx - sx / 2.0, cy - sy / 2.0
        if name.startswith("building"):
            ax.add_patch(Rectangle((x0, y0), sx, sy, facecolor="#b0b7bf", edgecolor="#4a5568", lw=1.0, zorder=2))
            if zoomed:
                ax.text(cx, cy, name.replace("building_", "B"), fontsize=8, ha="center", va="center", color="#1a202c")
        elif name.startswith("gate"):
            if "post" in name:
                ax.add_patch(Rectangle((x0, y0), sx, sy, facecolor="#8b1e1e", edgecolor="#5c0f0f", lw=0.8, zorder=4))
            elif "top" in name:
                ax.add_patch(Rectangle((x0, y0), sx, sy, facecolor="none", edgecolor="#a63a3a", lw=0.8, ls="--", zorder=3))
        elif name.startswith("tunnel_wall"):
            ax.add_patch(Rectangle((x0, y0), sx, sy, facecolor="#475569", edgecolor="#1e293b", lw=0.9, zorder=3))
        elif name == "tunnel_roof":
            ax.add_patch(Rectangle((x0, y0), sx, sy, facecolor="#cbd5e1", edgecolor="#475569", lw=0.9, ls="--",
                                   alpha=0.25, zorder=2))

    if show_mid_markers:
        for mid, (mx, my, _, _, _) in course.MID_MARKERS.items():
            ax.plot(mx, my, "d", color="#d97706", ms=4, zorder=3)

    if show_goals:
        for idx, (gx, gy, kind, nx, ny, hw) in enumerate(policy_goals()):
            if kind == rlp.PLANE:
                tx, ty = -ny, nx
                ax.plot([gx - tx * hw, gx + tx * hw], [gy - ty * hw, gy + ty * hw],
                        color="#16a34a", lw=1.6, alpha=0.65, zorder=2)
                ax.arrow(gx, gy, nx * 0.7, ny * 0.7, head_width=0.28, head_length=0.28,
                         fc="#16a34a", ec="#16a34a", alpha=0.55, zorder=2)
                if zoomed:
                    ax.text(gx + nx * 0.9, gy + ny * 0.9 + (0.35 if ny == 0 else 0.0),
                            "G%d" % idx, fontsize=7, color="#15803d", ha="center", va="center")
            elif kind == rlp.FINAL:
                ax.plot(gx, gy, "*", color="#15803d", ms=9, zorder=3)


def _subsample(x, y, max_pts=250):
    if len(x) <= max_pts:
        return x, y
    step = max(1, len(x) // max_pts)
    return x[::step], y[::step]


def _plot_fixes(ax, fixes, zoomed=False):
    used = fixes["used"] == 1
    if not np.any(used):
        return
    kinds = np.array(fixes["kind"])
    styles = [
        ("aruco", "^", "#f59e0b", 26 if zoomed else 18, 0.9, "aruco"),
        ("lidar", ".", "#06b6d4", 12 if zoomed else 8, 0.55, "lidar"),
        ("depth", ".", "#d946ef", 12 if zoomed else 8, 0.55, "depth"),
    ]
    for kname, marker, color, sz, alpha, label in styles:
        m = used & (kinds == kname) & np.isfinite(fixes["x"]) & np.isfinite(fixes["y"])
        if not np.any(m):
            continue
        fx, fy = fixes["x"][m], fixes["y"][m]
        if kname in ("lidar", "depth"):
            fx, fy = _subsample(fx, fy, 300 if zoomed else 200)
        ax.scatter(fx, fy, marker=marker, c=color, s=sz, alpha=alpha, linewidths=0, zorder=4, label=label)


def _plot_clearance_track(ax, x, y, clr, norm, cmap, lw=2.0):
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) < 2:
        if np.sum(ok) == 1:
            ax.plot(x[ok], y[ok], "o", color="blue", ms=4)
        return None
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    seg_ok = np.isfinite(segs[:, 0, 0]) & np.isfinite(segs[:, 1, 0]) & np.isfinite(segs[:, 0, 1]) & np.isfinite(segs[:, 1, 1])
    if not np.any(seg_ok):
        return None
    segs = segs[seg_ok]
    cvals = 0.5 * (clr[:-1] + clr[1:])
    cvals = np.where(np.isfinite(cvals), cvals, 1.0)[seg_ok]
    lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=lw, zorder=5)
    lc.set_array(cvals)
    ax.add_collection(lc)
    neg = cvals < 0.0
    if np.any(neg):
        lc_neg = LineCollection(segs[neg], colors="#b91c1c", linewidths=lw + 1.3, zorder=6)
        ax.add_collection(lc_neg)
    return lc


def _phase_spans(t_rel, phases):
    if len(t_rel) == 0:
        return []
    spans = []
    cur = phases[0]
    i0 = 0
    for i in range(1, len(phases)):
        if phases[i] != cur:
            spans.append((t_rel[i0], t_rel[i - 1], cur))
            cur = phases[i]
            i0 = i
    spans.append((t_rel[i0], t_rel[-1], cur))
    return spans


def _run_status(summary):
    fail = summary.get("fail")
    if fail:
        return "FAIL: %s" % fail, "FAIL", "#b91c1c"
    min_clr = _f(summary.get("min_clearance"))
    contact = bool(np.isfinite(min_clr) and min_clr < 0.0)
    ep = summary.get("elements_passed")
    incomplete = False
    if isinstance(ep, str) and "/" in ep:
        try:
            p, tot = ep.split("/", 1)
            incomplete = int(tot) > 0 and int(p) < int(tot)
        except ValueError:
            pass
    if contact and incomplete:
        return "CONTACT / INCOMPLETE", "CONTACT", "#b91c1c"
    if contact:
        return "CONTACT", "CONTACT", "#b91c1c"
    if incomplete:
        return "INCOMPLETE", "INCOMPLETE", "#b45309"
    return "PASS", "OK", "#14532d"


def _header_text(summary):
    pol = summary.get("policy")
    pol_name = Path(pol).name if pol else "path_follower"
    vio = summary.get("vio_fused_pct")
    parts = [
        "tag=%s" % (summary.get("tag") or "?"),
        "policy=%s" % pol_name,
        "elem=%s" % (summary.get("elements_passed") or "?"),
        "min_clr=%.2f m (%s)" % (_f(summary.get("min_clearance")), summary.get("min_clearance_at") or "?"),
        "est_err=%.2f/%.2f m" % (_f(summary.get("est_err_mean")), _f(summary.get("est_err_max"))),
        "land=%.2f m" % _f(summary.get("land_err")),
        "flight=%.1f s" % _f(summary.get("flight_s")),
        "vio=%s%%" % (vio if vio is not None else "?"),
    ]
    status_long, _, status_col = _run_status(summary)
    parts.append(status_long)
    return "  |  ".join(parts), status_col


def _track_speed(tr):
    t, x, y = tr["t"], tr["x"], tr["y"]
    if len(t) < 2:
        return np.zeros_like(t)
    dt = np.diff(t)
    dt = np.where(dt > 1e-4, dt, 1e-4)
    spd = np.hypot(np.diff(x), np.diff(y)) / dt
    spd = np.concatenate([[spd[0]], spd])
    # light 5-sample smoothing for noisy finite diffs
    if len(spd) >= 5:
        spd = np.convolve(np.pad(spd, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
    return spd


def plot_single(run, out_path, dpi=150, no_zoom=False):
    tr, pol, fixes, summ = run["track"], run["policy"], run["fixes"], run["summary"]
    t0 = tr["t"][0]
    t_tr = tr["t"] - t0
    norm = Normalize(vmin=-0.2, vmax=1.0)
    cmap = plt.get_cmap("RdYlGn")

    fig = plt.figure(figsize=(16, 12.5 if not no_zoom else 10.5))
    if no_zoom:
        gs = fig.add_gridspec(5, 1, height_ratios=[2.0, 1.0, 1.0, 1.0, 1.0], hspace=0.34)
        ax_a = fig.add_subplot(gs[0])
        ax_b = None
        c_axes = [fig.add_subplot(gs[i + 1], sharex=None if i == 0 else None) for i in range(4)]
    else:
        gs = fig.add_gridspec(6, 1, height_ratios=[1.55, 1.75, 0.95, 0.95, 0.95, 0.95], hspace=0.38)
        ax_a = fig.add_subplot(gs[0])
        ax_b = fig.add_subplot(gs[1])
        c_axes = [fig.add_subplot(gs[i + 2]) for i in range(4)]
    for i in range(1, 4):
        c_axes[i].sharex(c_axes[0])

    # Header banner
    htxt, hcol = _header_text(summ)
    if len(htxt) > 155 and "  |  " in htxt:
        toks = htxt.split("  |  ")
        best_i = min(range(1, len(toks)),
                     key=lambda i: abs(len("  |  ".join(toks[:i])) - len("  |  ".join(toks[i:]))))
        htxt = "  |  ".join(toks[:best_i]) + "\n" + "  |  ".join(toks[best_i:])
    n_banner_lines = htxt.count("\n") + 1
    max_banner_len = max(len(line) for line in htxt.splitlines())
    banner_fs = (11.0 if n_banner_lines == 1 else 10.5) if max_banner_len <= 155 else max(
        8.0, 10.5 * 155.0 / max_banner_len)
    fig.suptitle(htxt, fontsize=banner_fs, fontweight="bold", color=hcol, y=0.994)

    # Panels A & B
    panels = [(ax_a, False, (-4, 98), (-4, 21), "Panel A: Full Course")]
    if ax_b is not None:
        panels.append((ax_b, True, (23, 72), (4, 15), "Panel B: Obstacle Corridor Zoom (x: 23..72 m, y: 4..15 m)"))

    clr_finite = np.isfinite(tr["clearance"])
    idx_min = int(np.nanargmin(tr["clearance"])) if clr_finite.any() else None
    neg_idx = np.where(clr_finite & (tr["clearance"] < 0.0))[0]
    first_neg = int(neg_idx[0]) if len(neg_idx) else None
    lc_a = None

    for ax, zoomed, xlim, ylim, title in panels:
        draw_course(ax, show_mid_markers=bool(summ.get("mid_markers")), show_goals=True, zoomed=zoomed)
        # Estimate path
        ax.plot(tr["est_x"], tr["est_y"], ":", color="#444444", lw=1.0, zorder=3, label="est_w")
        # Truth colored by clearance
        lc = _plot_clearance_track(ax, tr["x"], tr["y"], tr["clearance"], norm, cmap, lw=2.3 if zoomed else 1.8)
        _plot_fixes(ax, fixes, zoomed=zoomed)

        if idx_min is not None:
            mx, my = tr["x"][idx_min], tr["y"][idx_min]
            ax.plot(mx, my, "*", color="#facc15", markeredgecolor="#111111", ms=11, zorder=8, label="min_clr")
            if zoomed:
                ax.add_patch(Circle((mx, my), rlp.DRONE_R, fill=False, edgecolor="#111111", ls="--", lw=1.2, zorder=8))
        if first_neg is not None:
            cx_, cy_ = tr["x"][first_neg], tr["y"][first_neg]
            ax.plot(cx_, cy_, "X", color="#dc2626", markeredgecolor="#ffffff", ms=10, zorder=9, label="CONTACT")
            if zoomed:
                ax.add_patch(Circle((cx_, cy_), rlp.DRONE_R, fill=False, edgecolor="#dc2626", ls="--", lw=1.3, zorder=9))

        if zoomed:
            # est_w -> truth vectors every ~2.0 s during course
            course_idx = [i for i, ph in enumerate(tr["phase"]) if ph == "course"]
            last_t = -1e9
            for i in course_idx:
                if tr["t"][i] - last_t >= 2.0 and np.isfinite(tr["est_x"][i]) and np.isfinite(tr["x"][i]):
                    last_t = tr["t"][i]
                    dx = tr["x"][i] - tr["est_x"][i]
                    dy = tr["y"][i] - tr["est_y"][i]
                    if np.hypot(dx, dy) > 0.03:
                        ax.annotate("", xy=(tr["x"][i], tr["y"][i]), xytext=(tr["est_x"][i], tr["est_y"][i]),
                                    arrowprops=dict(arrowstyle="->", color="#6b7280", lw=0.9, alpha=0.8), zorder=7)
        else:
            # Landing spot marker
            fin_ok = np.where(np.isfinite(tr["x"]) & np.isfinite(tr["y"]))[0]
            if len(fin_ok):
                li = fin_ok[-1]
                ax.plot(tr["x"][li], tr["y"][li], "o", color="#1d4ed8", ms=5, zorder=8, label="end")

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_ylabel("y (m)", fontsize=9)
        ax.grid(alpha=0.2)
        if not zoomed and lc is not None:
            lc_a = lc
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.5, ncol=7, framealpha=0.9)
        elif zoomed:
            ax.set_xlabel("x (m)", fontsize=9)

    # Panel C: 4 stacked time-series
    spans = _phase_spans(t_tr, tr["phase"])
    goal_changes_t = []
    if pol is not None and len(pol["goal_i"]) > 1:
        gi = pol["goal_i"]
        chg = np.where(gi[1:] != gi[:-1])[0] + 1
        goal_changes_t = (pol["t"][chg] - t0).tolist()
    contact_t = t_tr[first_neg] if first_neg is not None else None

    for ax in c_axes:
        for s0, s1, ph in spans:
            col = PHASE_COLORS.get(ph, "#f3f4f6")
            ax.axvspan(s0, s1, color=col, alpha=0.65, zorder=0)
        for gt in goal_changes_t:
            ax.axvline(gt, color="#9ca3af", ls=":", lw=0.7, zorder=1)
        if contact_t is not None:
            ax.axvline(contact_t, color="#dc2626", ls="--", lw=1.2, zorder=4)
        ax.grid(alpha=0.25)

    # Phase labels right above C1 top spine
    for s0, s1, ph in spans:
        if s1 - s0 >= 3.5:
            c_axes[0].text(0.5 * (s0 + s1), 1.02, ph, transform=c_axes[0].get_xaxis_transform(),
                           ha="center", va="bottom", fontsize=7, color="#374151")

    # C1: Clearance & sensors
    ax1 = c_axes[0]
    ax1.plot(t_tr, tr["clearance"], color="#1d4ed8", lw=1.4, label="clearance")
    if pol is not None:
        pt = pol["t"] - t0
        dm = np.where(np.isfinite(pol["depth_min"]) & (pol["depth_min"] <= 6.0), pol["depth_min"], np.nan)
        lm = np.where(np.isfinite(pol["lidar_min"]) & (pol["lidar_min"] <= 8.0), pol["lidar_min"], np.nan)
        if np.isfinite(dm).any():
            ax1.plot(pt, dm, color="#f97316", lw=1.0, alpha=0.85, label="depth_min")
        if np.isfinite(lm).any():
            ax1.plot(pt, lm, color="#16a34a", lw=1.0, alpha=0.85, label="lidar_min")
    else:
        dm = np.where(np.isfinite(tr["depth_min"]) & (tr["depth_min"] <= 6.0), tr["depth_min"], np.nan)
        if np.isfinite(dm).any():
            ax1.plot(t_tr, dm, color="#f97316", lw=1.0, alpha=0.8, label="depth_min")
    ax1.axhline(0.0, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax1.axhline(rlp.DRONE_R, color="#6b7280", ls="--", lw=0.9, alpha=0.7)
    ax1.set_ylabel("clr / rng (m)", fontsize=8.5)
    ax1.set_ylim(-0.3, min(8.5, max(3.5, float(np.nanpercentile(tr["clearance"], 95)) + 0.5) if clr_finite.any() else 6.0))
    ax1.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.85)

    # C2: Estimate error & anchor fixes
    ax2 = c_axes[1]
    ax2.plot(t_tr, tr["est_err"], color="#7c3aed", lw=1.3, label="est_err")
    em = _f(summ.get("est_err_mean"))
    if np.isfinite(em):
        ax2.axhline(em, color="#7c3aed", ls="--", lw=0.9, alpha=0.7, label="mean %.2f m" % em)
    used = fixes["used"] == 1
    if np.any(used):
        ft = fixes["t"] - t0
        kinds = np.array(fixes["kind"])
        for kname, col in (("aruco", "#f59e0b"), ("lidar", "#06b6d4"), ("depth", "#d946ef")):
            m = used & (kinds == kname) & np.isfinite(ft)
            if np.any(m):
                ax2.plot(ft[m], np.full(np.sum(m), 0.96), "|", color=col, ms=6,
                         transform=ax2.get_xaxis_transform(), label=kname)
    ax2.set_ylabel("est_err (m)", fontsize=8.5)
    ax2.set_ylim(bottom=0.0)
    ax2.legend(loc="upper right", fontsize=7.5, ncol=5, framealpha=0.85)

    # C3: Speed vs Policy Command
    ax3 = c_axes[2]
    if pol is not None:
        pt = pol["t"] - t0
        spd = np.hypot(pol["vx"], pol["vy"])
        cmd = np.hypot(pol["cmd_x"], pol["cmd_y"])
        ax3.plot(pt, spd, color="#111827", lw=1.3, label="|v|")
        ax3.plot(pt, cmd, color="#0d9488", ls="--", lw=1.2, label="|cmd|")
    else:
        spd = _track_speed(tr)
        ax3.plot(t_tr, spd, color="#111827", lw=1.3, label="|v| (track fd)")
    ax3.set_ylabel("speed (m/s)", fontsize=8.5)
    ax3.set_ylim(bottom=0.0)
    ax3.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.85)

    # C4: Goal index & VIO quality
    ax4 = c_axes[3]
    if pol is not None:
        pt = pol["t"] - t0
        ax4.step(pt, pol["goal_i"], where="post", color="#15803d", lw=1.4, label="goal_i")
        ax4.set_ylabel("goal_i", fontsize=8.5, color="#15803d")
        pms = _f(summ.get("policy_ms_med"))
        if np.isfinite(pms):
            ax4.text(0.01, 0.85, "policy_ms_med=%.2f ms" % pms,
                     transform=ax4.transAxes, fontsize=8, color="#14532d")
    else:
        ax4.set_ylabel("goal_i (n/a)", fontsize=8.5)
    ax4r = ax4.twinx()
    vq = np.where(tr["vio_q"] >= 0, tr["vio_q"], np.nan)
    ax4r.fill_between(t_tr, 0, vq, color="#60a5fa", alpha=0.22)
    ax4r.plot(t_tr, vq, color="#2563eb", lw=0.9, alpha=0.8, label="vio_q")
    ax4r.set_ylim(0, 105)
    ax4r.set_ylabel("vio_q", fontsize=8.5, color="#2563eb")
    ax4.set_xlabel("t - t0 (s)", fontsize=9)
    ax4.set_xlim(0.0, max(1.0, float(t_tr[-1])))
    for ax in c_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    top_adj = (0.928 if no_zoom else 0.935) if n_banner_lines > 1 else 0.955
    fig.subplots_adjust(top=top_adj, bottom=0.045, left=0.055, right=0.935)
    if lc_a is not None:
        pos_a = ax_a.get_position()
        cax = fig.add_axes([0.945, pos_a.y0, 0.012, pos_a.height])
        cb = fig.colorbar(lc_a, cax=cax)
        cb.set_label("clearance (m)", fontsize=8)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _course_t0(run):
    tr = run["track"]
    for t, ph in zip(tr["t"], tr["phase"]):
        if ph == "course":
            return float(t)
    return float(tr["t"][0])


def plot_multi(runs, out_path, dpi=150, no_zoom=False):
    fig = plt.figure(figsize=(16, 11.0 if not no_zoom else 9.5))
    if no_zoom:
        gs = fig.add_gridspec(4, 1, height_ratios=[2.1, 1.0, 1.0, 1.0], hspace=0.32)
        ax_a = fig.add_subplot(gs[0])
        ax_b = None
        c_axes = [fig.add_subplot(gs[i + 1]) for i in range(3)]
    else:
        gs = fig.add_gridspec(5, 1, height_ratios=[1.5, 1.7, 1.0, 1.0, 1.0], hspace=0.34)
        ax_a = fig.add_subplot(gs[0])
        ax_b = fig.add_subplot(gs[1])
        c_axes = [fig.add_subplot(gs[i + 2]) for i in range(3)]
    for i in range(1, 3):
        c_axes[i].sharex(c_axes[0])

    fig.suptitle("Gazebo Closed-Loop Comparison (%d runs)" % len(runs), fontsize=12, fontweight="bold", y=0.99)

    show_mid = any(bool(r["summary"].get("mid_markers")) for r in runs)
    panels = [(ax_a, False, (-4, 98), (-4, 21), "Panel A: Full Course Overlay")]
    if ax_b is not None:
        panels.append((ax_b, True, (23, 72), (4, 15), "Panel B: Obstacle Corridor Zoom Overlay"))

    for ax, zoomed, xlim, ylim, title in panels:
        draw_course(ax, show_mid_markers=show_mid, show_goals=True, zoomed=zoomed)
        for idx, run in enumerate(runs):
            col = RUN_COLORS[idx % len(RUN_COLORS)]
            tr, summ = run["track"], run["summary"]
            _, status_short, _ = _run_status(summ)
            lbl = "%s | %s | clr %.2f | err %.2f | %.0fs | %s" % (
                summ.get("tag") or "?", summ.get("elements_passed") or "?",
                _f(summ.get("min_clearance")), _f(summ.get("est_err_mean")),
                _f(summ.get("flight_s")), status_short)
            ax.plot(tr["x"], tr["y"], color=col, lw=1.8 if zoomed else 1.5, alpha=0.9, zorder=5,
                    label=lbl if not zoomed else None)
            clr_fin = np.isfinite(tr["clearance"])
            if clr_fin.any():
                im = int(np.nanargmin(tr["clearance"]))
                ax.plot(tr["x"][im], tr["y"][im], "*", color=col, markeredgecolor="#111111", ms=9, zorder=7)
                neg = np.where(clr_fin & (tr["clearance"] < 0.0))[0]
                if len(neg):
                    i0 = int(neg[0])
                    ax.plot(tr["x"][i0], tr["y"][i0], "X", color=col, markeredgecolor="#111111", ms=9, zorder=8)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_ylabel("y (m)", fontsize=9)
        ax.grid(alpha=0.2)
        if zoomed:
            ax.set_xlabel("x (m)", fontsize=9)

    handles, labels = ax_a.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962),
                   ncol=2, fontsize=7.5, framealpha=0.9)

    ax1, ax2, ax3 = c_axes
    ax3r = ax3.twinx()
    t_min, t_max = 0.0, 1.0
    for idx, run in enumerate(runs):
        col = RUN_COLORS[idx % len(RUN_COLORS)]
        tr, pol, summ = run["track"], run["policy"], run["summary"]
        t0 = _course_t0(run)
        t_tr = tr["t"] - t0
        t_min = min(t_min, float(t_tr[0]))
        t_max = max(t_max, float(t_tr[-1]))
        tag = summ.get("tag") or ("run%d" % idx)
        ax1.plot(t_tr, tr["clearance"], color=col, lw=1.3, alpha=0.9, label=tag)
        ax2.plot(t_tr, tr["est_err"], color=col, lw=1.3, alpha=0.9, label=tag)
        if pol is not None:
            pt = pol["t"] - t0
            ax3.step(pt, pol["goal_i"], where="post", color=col, lw=1.3, alpha=0.9, label="%s goal" % tag)
            ax3r.plot(pt, np.hypot(pol["vx"], pol["vy"]), color=col, ls="--", lw=1.0, alpha=0.7)
        else:
            ax3r.plot(t_tr, _track_speed(tr), color=col, ls="--", lw=1.0, alpha=0.7)

    ax1.axhline(0.0, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax1.axhline(rlp.DRONE_R, color="#6b7280", ls="--", lw=0.9, alpha=0.7)
    ax1.set_ylabel("clearance (m)", fontsize=9)
    ax1.set_ylim(-0.3, 4.0)
    ax1.legend(loc="upper right", fontsize=7.5, ncol=len(runs), framealpha=0.85)

    ax2.set_ylabel("est_err (m)", fontsize=9)
    ax2.set_ylim(bottom=0.0)

    ax3.set_ylabel("goal_i (solid)", fontsize=9)
    ax3r.set_ylabel("speed (m/s, dashed)", fontsize=9)
    ax3r.set_ylim(bottom=0.0)
    ax3.set_xlabel("t - t_course (s)", fontsize=9)
    ax3.set_xlim(max(-30.0, t_min), t_max)
    for ax in c_axes:
        ax.axvline(0.0, color="#16a34a", ls="-", lw=0.9, alpha=0.5)
        ax.grid(alpha=0.25)
    for ax in c_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    fig.subplots_adjust(top=0.885 if len(labels) > 2 else 0.91, bottom=0.05, left=0.055, right=0.945)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", help="one or more p2p_test output directories")
    ap.add_argument("--out", help="output PNG path (default: <run_dir>/diag.png or <parent>/compare_diag.png)")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-zoom", action="store_true", help="omit Panel B zoomed corridor")
    a = ap.parse_args()

    runs = [load_run(d) for d in a.run_dirs]
    if len(runs) == 1:
        out = a.out or str(runs[0]["dir"] / "diag.png")
        plot_single(runs[0], out, dpi=a.dpi, no_zoom=a.no_zoom)
    else:
        out = a.out or str(runs[0]["dir"].parent / "compare_diag.png")
        plot_multi(runs, out, dpi=a.dpi, no_zoom=a.no_zoom)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
