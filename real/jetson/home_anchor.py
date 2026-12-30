#!/usr/bin/env python3
"""Lidar home snapshot: measures the EKF position error over the take-off spot, for RTH landing.

Why (flight #12, 2026-12-20, FC sess261/log102, bag rec_20261220_092257): RTH 3 handed off to Auto.Land 0.19 m
from EKF home, but it landed about 1.1 m from the real take-off spot. On the return leg VIO had 3 features and the lidar saw only a corridor
(rank 2), so the along-corridor error was never observed; back near home the map ICP tracked a false minimum that
agreed with the drifted EKF (inliers 0.72-0.79) and rejected the true pose (inliers 0.91) as an "outlier". Flights 1
and 2 of that session landed 0.2-0.5 m off the same way. Scan-to-scan ICP of the return scans against the scans
taken while hovering right after take-off measured that error to 0.1 m, independent of the map and of the EKF.

What it does:
  1. capture: while armed, airborne (hagl >= cap_min_hagl), within cap_window_s of the first airborne scan, slow
     and within cap_max_dist_m of where it lifted off, the levelled scans are stored in the EKF frame of that
     moment (the snapshot frame = the frame RTH's home is recorded in). Ready after cap_min_scans scans; the grid
     is built once (scan_loc.GridMap.build) and frozen.
  2. match: within match_radius_m of the snapshot centre (by the EKF corrected with the current lock), each scan (rate-limited to match_hz) is
     ICP-matched to the snapshot grid from the EKF pose shifted by the current error estimate; a coarse search
     (+-search_xy_m, +-search_yaw_deg) runs until the first lock and every search_period_s after.
  3. lock: err = EKF - matched pose (NED metres). Locked when >= lock_n accepted fixes within lock_window_s agree
     within lock_agree_m; the published error is the median of the last lock_n fixes, capped at max_err_m.

Frames: points in "FLU-of-NED" (X = north, Y = -east, yaw_flu = -yaw_ned), the same convention pos_supervisor
uses for the map. Inputs are the yaw-only body FLU points from scan_loc.level_scan (+ deskew).

Consumers: pos_supervisor publishes status in the home_anchor field of .vio_px4.json; offboard_node feeds the error
to the executive, which shifts RTH's home by it (home_true_in_ekf = home_ekf + err).

Python 3.6, numpy + scan_loc only (no scipy on the Jetson).
"""
import math
import os

import numpy as np

NAN = float("nan")

DEFAULTS = {
    "cap_min_hagl": 0.60,      # m: lidar plane clear of legs/floor clutter (bags start at ~1.1 m after auto take-off)
    "cap_window_s": 15.0,      # s after first airborne scan: auto take-off + hover is ~5-10 s
    "cap_max_dist_m": 0.40,    # m from lift-off point: MPC_TKO_XY_LOCK keeps it within ~0.1 m
    "cap_max_speed": 0.35,     # m/s
    "cap_min_scans": 12,       # ~2 s at 6 Hz
    "cap_max_scans": 30,       # ~5 s: more adds no new view from one spot
    "match_radius_m": 1.5,     # m (EKF - lock): RTH 3's EKF was 1.1-1.2 m off at home; farther out the fit is biased
    "match_max_speed": 0.35,   # m/s: reject fast-approach smeared scans (sess262 locked at 0.52-0.55 m/s)
    "match_hz": 4.0,           # Hz: ICP ~6-12 ms on the Nano -> < 5 % of a core while near home
    "search_xy_m": 2.5,        # m: as max_err_m. A wider search costs 0.1 ms more
    "search_yaw_deg": 12.0,    # deg: EKF yaw was 5-8 deg off on return in all 3 flights
    "search_period_s": 2.0,
    "win_s": 0.8,              # s of scans merged by EKF odometry: one S2 scan has only 20-40 wall hits here
    "min_rank": 3,             # both axes constrained (a rank-2 fix only knows the across-corridor error)
    "min_n_d10": 30,           # merged points within 0.10 m of the snapshot
    "min_inl_vis": 0.60,       # of the points that overlap the snapshot (within 0.5 m), share within 0.10 m;
                               # inl over ALL points is low by design: return scans see walls the snapshot did not
    "max_med_res": 0.075,      # m
    "same_m": 0.15,            # m: fixes from the EKF prior and from the search agree -> no ambiguity
    "better_ratio": 1.20,      # a correction needs 20 % more points within 0.10 m than the EKF hypothesis
    "better_pts": 10,          # ... and at least 10 more
    "lock_n": 3,
    "lock_window_s": 3.0,
    "lock_agree_m": 0.25,
    # m. Was 1.6 until 2026-12-24: flight #19.2 came home 1.84 m off, the picture said so (about 100 points fit, none at the EKF's place),
    # 20 of 22 fixes were thrown away and it landed there. 38 bags, drone put 1.4-2.0 / 2.0-2.6 m beside home: right lock in 21 / 28 %
    # with 1.6 m, 68 / 58 % with 2.6 m; wrong locks 9.1 / 3.4 % -> 5.2 / 2.2 %. Not 3.0 yet: flight #17.2 matched 2.9 m off, the
    # pilot estimated 1.2-1.5 m, and which of the two is right is open (landing_miss.py; measure the next one with a tape).
    "max_err_m": 2.60,
    "stale_s": 8.0,            # status ok only while a fix is this recent
}


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]], float)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class HomeScanAnchor(object):
    def __init__(self, icp_fn=None, search_fn=None, build_fn=None, **kw):
        if icp_fn is None or search_fn is None or build_fn is None:
            from scan_loc import GridMap, icp, search
            icp_fn = icp_fn or icp
            search_fn = search_fn or search
            build_fn = build_fn or GridMap.build
        self._icp, self._search, self._build = icp_fn, search_fn, build_fn
        try:
            # First build in a process pays the lazy imports (787 ms on the Nano): pay it at start-up, not in the
            # lidar thread right after take-off.
            g = self._build(np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]] * 2), res=0.05, min_hits=1)
            self._icp(g, np.array([[0.0, 0.0], [0.5, 0.0]] * 10), np.zeros(3))
        except Exception:  # noqa: BLE001 - warm-up only
            pass
        self.cfg = dict(DEFAULTS)
        for k, v in kw.items():
            if k not in self.cfg:
                raise KeyError("unknown HomeScanAnchor option %r" % k)
            self.cfg[k] = float(v)
        self.reset()

    def reset(self):
        self.grid = None
        self.pts = None             # its points, for save()
        self.centre = None          # (N, E) of the snapshot in the EKF frame
        self.t_air0 = None
        self.lift_ne = None
        self._pts = []
        self.n_cap = 0
        self.fixes = []             # (t, err_n, err_e, inl, n)
        self._yaw_fixes = []        # (t, err_yaw)
        self.err = None             # (err_n, err_e) published
        self.err_yaw = 0.0          # rad, _wrap(-yaw - matched_yaw)
        self.t_err = None
        self.locked = False
        self._last_match_t = -1e9
        self._last_search_t = -1e9
        self._win = []              # (t, world FLU points) of recent scans, by the current EKF
        self.inside = False         # within match_radius_m of the snapshot (by the EKF) on the last scan
        self.stats = {"match": 0, "acc": 0, "rej": 0, "search": 0}
        self.last = {}

    # ---- capture ----
    def on_scan(self, t, L, ekf_ne, ekf_yaw, hagl, speed, armed):
        """Feed one levelled scan. Returns 'disarmed', 'ground', 'capture', 'ready', 'far', 'skip' or a match status."""
        if not armed:
            if self.grid is not None or self.t_air0 is not None:
                self.reset()
            return "disarmed"
        try:
            n, e, yaw, hagl, speed, t = (float(ekf_ne[0]), float(ekf_ne[1]), float(ekf_yaw), float(hagl),
                                         float(speed), float(t))
        except (TypeError, ValueError, IndexError):
            return "skip"
        if not all(math.isfinite(v) for v in (n, e, yaw, hagl, t)):
            return "skip"
        L = np.asarray(L, float)
        if L.ndim != 2 or L.shape[0] == 0:
            return "skip"
        if self.grid is None:
            return self._capture(t, L, n, e, yaw, hagl, speed)
        return self._match(t, L, n, e, yaw, hagl, speed=speed)

    def _capture(self, t, L, n, e, yaw, hagl, speed):
        c = self.cfg
        if hagl < c["cap_min_hagl"]:
            return "ground" if self.t_air0 is None else "capture"
        if self.t_air0 is None:
            self.t_air0 = t
            self.lift_ne = (n, e)
        if t - self.t_air0 > c["cap_window_s"] or self.n_cap >= c["cap_max_scans"]:
            return self._finish_capture()
        if (math.hypot(n - self.lift_ne[0], e - self.lift_ne[1]) > c["cap_max_dist_m"]
                or not (math.isfinite(speed) and speed <= c["cap_max_speed"])):
            return "capture"
        W = L[:, :2].dot(_rot(-yaw).T) + np.array([n, -e])
        self._pts.append(W)
        self.n_cap += 1
        if self.n_cap >= c["cap_max_scans"]:
            return self._finish_capture()
        return "capture"

    def _finish_capture(self):
        if self.grid is not None:
            return "ready"
        if self.n_cap < self.cfg["cap_min_scans"]:
            return "capture_short"
        P = np.vstack(self._pts)
        self.grid = self._build(P, res=0.05, min_hits=2)
        self._pts, self.pts = [], P
        self.centre = self.lift_ne
        return "ready"

    def force_finish(self):
        """Close the capture early (e.g. the drone left the lift-off spot before cap_window_s)."""
        if self.grid is None and self.t_air0 is not None:
            return self._finish_capture()
        return "ready" if self.grid is not None else "none"

    def save(self, path, armed_time):
        """Keep the picture of this flight in a file (RAM), for a program that has to start again in the air."""
        if self.pts is None or not armed_time:
            return False
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, pts=self.pts.astype(np.float32), centre=np.array(self.centre, float), armed_time=np.array(int(armed_time)))
        os.replace(tmp, path)
        return True

    def load(self, path, armed_time):
        """The picture of the running flight back from the file; False when it is of another flight. An EKF reset meanwhile does no harm:
        the matching measures how far the EKF is from the picture anyway, up to max_err_m."""
        try:
            with np.load(path, allow_pickle=False) as z:
                P, c, at = np.asarray(z["pts"], float), z["centre"], int(z["armed_time"])
        except Exception:  # noqa: BLE001 - no file, or half of one
            return False
        if not armed_time or at != int(armed_time) or P.ndim != 2 or len(P) < 30 or not (np.isfinite(P).all() and np.isfinite(c).all()):
            return False
        self.reset()
        self.grid, self.pts = self._build(P, res=0.05, min_hits=2), P
        self.centre = self.lift_ne = (float(c[0]), float(c[1]))
        return True

    # ---- match ----
    def _merge(self, t, L, n, e, yaw):
        """Current scan plus the last win_s of scans, moved into the current body frame by EKF odometry."""
        Rw = _rot(-yaw)
        W = L[:, :2].dot(Rw.T) + np.array([n, -e])
        self._win = [w for w in self._win if 0.0 <= t - w[0] <= self.cfg["win_s"]]
        self._win.append((t, W))
        P = np.vstack([w[1] for w in self._win]) - np.array([n, -e])
        return P.dot(Rw)

    def _match(self, t, L, n, e, yaw, hagl, speed=0.0):
        c = self.cfg
        en0, ee0 = self.err if self.err is not None else (0.0, 0.0)
        # radius by the corrected position: after RTH flies to the corrected home the EKF reads up to max_err_m out
        if math.hypot(n - en0 - self.centre[0], e - ee0 - self.centre[1]) > c["match_radius_m"]:
            # Only fixes from the current approach count: farther out a one-viewpoint snapshot biases ICP
            # (flight #12 RTH 1 outbound: 0 -> 0.45 m over 1.4 m), and an old lock says nothing about now.
            self._win = []
            self.fixes = []
            self._yaw_fixes = []
            self.err = None
            self.err_yaw = 0.0
            self.t_err = None
            self.locked = False
            self.inside = False
            return "far"
        self.inside = True
        if not (math.isfinite(speed) and speed <= c["match_max_speed"]):
            self.last = {"t": t, "st": "fast"}
            return "fast"
        Lm = self._merge(t, L, n, e, yaw)
        if t - self._last_match_t < 1.0 / c["match_hz"]:
            return "skip"
        self._last_match_t = t
        self.stats["match"] += 1
        en, ee = self.err if self.err is not None else (0.0, 0.0)
        prior = np.array([n - en, -(e - ee), _wrap(-yaw - self.err_yaw)], float)
        fix_near = self._icp(self.grid, Lm, prior)
        fix = fix_near
        if (not self.locked or t - self._last_search_t >= c["search_period_s"]):
            self._last_search_t = t
            self.stats["search"] += 1
            p_s, _ = self._search(self.grid, Lm, prior, xy=c["search_xy_m"], yaw_deg=c["search_yaw_deg"])
            fix_s = self._icp(self.grid, Lm, p_s)
            if fix_s is not None and (fix is None or (fix_s["rank"], fix_s["inl"]) > (fix["rank"], fix["inl"])):
                fix = fix_s
        if fix is None:
            self.stats["rej"] += 1
            self.last = {"t": t, "st": "none"}
            return "nofix"
        # "EKF is right" hypothesis on the same merged scan: a correction must explain the scan clearly better
        # (flight #12 RTH 1: the hall near home has two ICP minima ~0.5 m apart along north)
        prior0 = np.array([n, -e, -yaw], float)
        fix0 = fix_near if (self.err is None and self.err_yaw == 0.0) else self._icp(self.grid, Lm, prior0)
        nd0 = int(fix0.get("n_d10", 0)) if fix0 is not None else 0
        p0 = fix0["pose"] if fix0 is not None else prior0
        mx, my, myaw = [float(v) for v in fix["pose"]]
        err_n, err_e = n - mx, e - (-my)
        ey = _wrap(-yaw - myaw)
        self.last = {"t": t, "inl": float(fix["inl"]), "n": int(fix["n"]), "rank": int(fix["rank"]),
                     "inl_vis": float(fix.get("inl_vis", NAN)), "n_d10": int(fix.get("n_d10", 0)),
                     "med_res": float(fix.get("med_res", NAN)), "err_n": err_n, "err_e": err_e, "n_d10_ekf": nd0}
        same0 = math.hypot(float(p0[0]) - mx, float(p0[1]) - my) <= c["same_m"]
        better = (int(fix.get("n_d10", 0)) >= nd0 * c["better_ratio"] and int(fix.get("n_d10", 0)) >= nd0 + c["better_pts"])
        if not same0 and not better and math.hypot(err_n, err_e) > c["same_m"]:
            self.stats["rej"] += 1
            self.last["st"] = "ambig"
            return "ambig"
        iv, nd, mr = self.last["inl_vis"], self.last["n_d10"], self.last["med_res"]
        if (fix["rank"] < c["min_rank"] or nd < c["min_n_d10"]
                or not (math.isfinite(iv) and iv >= c["min_inl_vis"])
                or not (math.isfinite(mr) and mr <= c["max_med_res"])
                or math.hypot(err_n, err_e) > c["max_err_m"]):
            self.stats["rej"] += 1
            self.last["st"] = "rej"
            return "rej"
        self.stats["acc"] += 1
        self.fixes.append((t, err_n, err_e, float(fix["inl"]), int(fix["n"])))
        self.fixes = [f for f in self.fixes if t - f[0] <= c["lock_window_s"]][-int(c["lock_n"]) * 3:]
        self._yaw_fixes.append((t, ey))
        self._yaw_fixes = [f for f in self._yaw_fixes if t - f[0] <= c["lock_window_s"]][-int(c["lock_n"]) * 3:]
        k = int(c["lock_n"])
        if len(self.fixes) >= k:
            last = np.array([[f[1], f[2]] for f in self.fixes[-k:]])
            med = np.median(last, axis=0)
            if float(np.max(np.hypot(last[:, 0] - med[0], last[:, 1] - med[1]))) <= c["lock_agree_m"]:
                self.err = (float(med[0]), float(med[1]))
                ys = np.array([f[1] for f in self._yaw_fixes[-k:]], float)
                self.err_yaw = _wrap(float(ys[-1]) + float(np.median([_wrap(float(y - ys[-1])) for y in ys])))
                self.t_err = t
                self.locked = True
                self.last["st"] = "lock"
                return "lock"
        self.last["st"] = "acc"
        return "acc"

    def status(self, t_now=None):
        ok = bool(self.locked and self.err is not None
                  and (t_now is None or (self.t_err is not None and t_now - self.t_err <= self.cfg["stale_s"])))
        d = {
            "ok": ok,
            "ready": self.grid is not None,
            "inside": bool(self.inside),
            "n_cap": int(self.n_cap),
            "err_n": round(self.err[0], 3) if self.err is not None else None,
            "err_e": round(self.err[1], 3) if self.err is not None else None,
            "t_err": self.t_err,
            "centre": [round(self.centre[0], 3), round(self.centre[1], 3)] if self.centre is not None else None,
            "stats": dict(self.stats),
        }
        if self.last:
            d["last"] = dict((k, (round(v, 3) if isinstance(v, float) else v)) for k, v in self.last.items())
        return d
