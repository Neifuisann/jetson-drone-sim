#!/usr/bin/env python3
"""Moving people from raw lidar turns: where they are and where they walk.

A person is a narrow thing (up to 0.9 m) standing where an earlier turn (0.3-1.3 s ago) looked straight through. Corners and crates that come
into view from behind something were never looked through, so they do not count. Neither does a place where something has been standing:
in a real hall 5 of 6 beams come back empty, and a wall that answers only now and then looks as if it had just walked in. The speed is a line through the places of the last 0.8 s.

obstacle_px4.py runs it on every /scan and writes the people into .obstacles.json; offboard_exec.py hands them to mission_nav.py and rth.py
instead of their own tracker on the 72 sectors of 5 deg. Measured 2026-12-24 (docs/journal/2026-12-22_map-lock-and-vio.md, section 41):
flights #15-#17, 800 s of real scans: 82 tracks, 17 of them on standing things (sector tracker 465 and 161); 320 simulated halls with
walking people: 58 near-contacts (sector tracker 163).
Python 3.6, numpy only.
"""
import math

import numpy as np

NA = 360
CELL, NG = 0.2, 256      # memory of standing things: 51 m square that repeats


class PeopleTracker(object):
    def __init__(self, r_max=7.0, width_max=0.90, free_m=0.35, min_speed=0.35, min_hits=3, coast_s=0.50, fit_s=0.80,
                 stand_s=1.5, keep_s=40.0, min_walk=0.18):
        self.stand_s, self.keep_s, self.min_walk = float(stand_s), float(keep_s), float(min_walk)
        self.r_max, self.width_max, self.free_m = float(r_max), float(width_max), float(free_m)
        self.min_speed, self.min_hits, self.coast_s, self.fit_s = float(min_speed), int(min_hits), float(coast_s), float(fit_s)
        self.reset()

    def reset(self):
        self.old = []           # (t, n, e, range in 1 deg steps of north, inf = no return)
        self.tracks = []
        self._id = 0
        self.first, self.last = np.full((NG, NG), -1e9), np.full((NG, NG), -1e9)     # time of the first and last return per cell
        self.count = np.zeros((NG, NG), int)

    def update(self, t, pos_ne, yaw, ang, rng):
        """One lidar turn: ang (rad, clockwise from the nose), rng (m; 0 or inf = no return, NaN = not measured), pose of the drone during it."""
        if self.old and not 0.0 < t - self.old[-1][0] < 1.0:
            self.reset()
        a = np.asarray(ang, dtype=float) + float(yaw)
        r = np.asarray(rng, dtype=float)
        blind = np.isnan(r)
        hid = np.round(np.degrees(a[blind])).astype(int) % NA
        k = np.isfinite(r) & (r > 0.25)
        a, r = a[k], r[k]
        pn, pe = float(pos_ne[0]), float(pos_ne[1])
        grid = np.full(NA, np.inf)      # no return: far away. A dark thing that comes and goes stands still, see _track
        grid[hid] = 0.0                 # not measured (lost packet, own arm, floor): nobody looked through there
        b = np.round(np.degrees(a)).astype(int) % NA
        order = np.argsort(-r)
        grid[b[order]] = r[order]                       # the nearest return of a degree stays
        found = [c for c in self._things(a, r, pn, pe) if self._was_free(t, c, not self._stands(t, c))] if len(r) > 3 else []
        self._remember(float(t), pn + r * np.cos(a), pe + r * np.sin(a))
        self.old.append((float(t), pn, pe, grid))
        self.old = [o for o in self.old if t - o[0] < 1.35]
        self._track(float(t), found)
        return self.people(t)

    def _things(self, a, r, pn, pe):
        o = np.argsort(a % (2 * math.pi))
        a, r = a[o], r[o]
        n, e = pn + r * np.cos(a), pe + r * np.sin(a)
        gap = np.hypot(np.diff(n, append=n[0]), np.diff(e, append=e[0]))
        cut = np.flatnonzero(gap > np.maximum(0.18, 0.05 * r))
        if len(cut) < 2:                # one thing alone in the open
            k = (cut[0] + 1) if len(cut) else 0
            a, r, n, e = np.roll(a, -k), np.roll(r, -k), np.roll(n, -k), np.roll(e, -k)
            cut = np.array([len(r) - 1])
        out = []
        for i, c in enumerate(cut):
            j = np.arange(cut[i - 1] + 1 - (len(r) if i == 0 else 0), c + 1)
            if len(j) < 2 or len(j) > 200:
                continue
            m = r[j].min()
            w = math.hypot(n[j[0]] - n[j[-1]], e[j[0]] - e[j[-1]])
            if m > self.r_max or w > self.width_max or w < 0.08:
                continue
            cn, ce = 0.5 * (n[j[0]] + n[j[-1]]), 0.5 * (e[j[0]] + e[j[-1]])
            mid = r[j] < m + 0.15
            cn, ce = 0.5 * (cn + n[j][mid].mean()), 0.5 * (ce + e[j][mid].mean())
            d = max(0.2, math.hypot(cn - pn, ce - pe))
            half = min(0.25, 0.5 * w)                   # the lidar sees the near side only
            out.append((cn + (cn - pn) / d * half * 0.7, ce + (ce - pe) / d * half * 0.7, max(0.22, min(0.45, 0.5 * w + 0.05)), n[j], e[j]))
        return out

    def _remember(self, t, n, e):
        i = np.unique(np.floor(n / CELL).astype(int) % NG * NG + np.floor(e / CELL).astype(int) % NG)
        f, la, c = self.first.ravel(), self.last.ravel(), self.count.ravel()        # views
        new = i[t - la[i] > self.keep_s]
        f[new], c[new] = t, 0
        la[i] = t
        c[i] += 1

    def _stands(self, t, c):
        """Most of it is where something has answered for stand_s or longer. Somebody walking through a cell is gone after 0.2-0.4 s."""
        i, j = np.floor(c[3] / CELL).astype(int), np.floor(c[4] / CELL).astype(int)
        old = np.zeros(len(i), bool)
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            k = ((i + di) % NG, (j + dj) % NG)
            old |= (self.last[k] - self.first[k] >= self.stand_s) & (self.count[k] >= 3) & (t - self.last[k] <= self.keep_s)
        return np.mean(old) >= 0.5

    def _was_free(self, t, c, empty_ok):
        """An earlier turn looked through this place. empty_ok: a beam without a return counts too; if not, it must have measured something behind."""
        for ot, on, oe_, g in self.old:
            if not 0.28 < t - ot < 1.35:
                continue
            dn, de = c[3] - on, c[4] - oe_
            d, b = np.hypot(dn, de), np.round(np.degrees(np.arctan2(de, dn))).astype(int)
            seen = np.minimum(np.minimum(g[(b - 1) % NA], g[b % NA]), g[(b + 1) % NA])
            if np.mean((seen > d + self.free_m) & (empty_ok | np.isfinite(seen))) >= 0.6:
                return True
        return False

    def _track(self, t, found):
        left = list(range(len(found)))
        for tr in sorted(self.tracks, key=lambda q: -len(q["h"])):
            dt = t - tr["h"][-1][0]
            pn, pe = tr["h"][-1][1] + tr["v"][0] * dt, tr["h"][-1][2] + tr["v"][1] * dt
            gate = 0.35 + (0.6 if tr["ok"] else 1.9) * dt
            best = min(left, key=lambda i: math.hypot(found[i][0] - pn, found[i][1] - pe)) if left else None
            if best is None or math.hypot(found[best][0] - pn, found[best][1] - pe) > gate:
                continue
            left.remove(best)
            f = found[best]
            tr["h"].append((t, f[0], f[1]))
            tr["h"] = [h for h in tr["h"] if t - h[0] <= self.fit_s]
            tr["r"] += 0.3 * (f[2] - tr["r"])
            tr["n"] += 1
            h = np.array(tr["h"])
            span = h[-1, 0] - h[0, 0]
            if len(h) >= 2 and span > 0.05:
                x = h[:, 0] - h[:, 0].mean()
                v = np.array([np.dot(x, h[:, 1]), np.dot(x, h[:, 2])]) / np.dot(x, x)
                s = float(np.hypot(*v))
                tr["v"] = tuple(v * min(1.0, 2.5 / max(s, 1e-6)))
                off = h[:, 1:] - h[:, 1:].mean(axis=0) - np.outer(x, v)
                tr["fit"] = float(np.sqrt((off ** 2).sum(axis=1).mean()))
                if tr["n"] >= self.min_hits and s >= self.min_speed and s * span >= self.min_walk and tr["fit"] < 0.15:
                    tr["ok"] = True
        self.tracks = [q for q in self.tracks if t - q["h"][-1][0] <= (self.coast_s if q["ok"] else 0.40)]
        for i in left:
            f = found[i]
            if all(math.hypot(f[0] - q["h"][-1][1], f[1] - q["h"][-1][2]) > 0.3 for q in self.tracks):
                self._id += 1
                self.tracks.append(dict(id=self._id, h=[(t, f[0], f[1])], v=(0.0, 0.0), r=f[2], n=1, ok=False, fit=0.0))

    def people(self, now):
        """Confirmed people, moved on to the time now."""
        out = []
        for q in self.tracks:
            if q["ok"]:
                h = np.array(q["h"])
                a = now - h[:, 0].mean()                # end of the fitted line, not the last single place
                out.append(dict(id=q["id"], pn=float(h[:, 1].mean() + q["v"][0] * a), pe=float(h[:, 2].mean() + q["v"][1] * a),
                                vn=float(q["v"][0]), ve=float(q["v"][1]), r=float(q["r"])))
        return out
