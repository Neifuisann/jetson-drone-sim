#!/usr/bin/env python3
"""Lidar pictures along the way out, matched on the way back: how far has the EKF drifted since the drone was here before?

Why: home_anchor.py takes one lidar picture over the take-off spot and helps only within 1.5 m of it. On the way back the EKF is often
further off than that, or comes in where the one picture does not match (flight #17.1). Pictures every metre keep the error small all the
way, so the last one hands over to the home picture. No saved map is needed: this is for places never seen before.
Evidence (2026-12-24, 17 flights, docs/journal/2026-12-22_map-lock-and-vio.md section 30): dead reckoning 0.92 -> 0.41 m at home, the home
picture alone 0.61 m. Pictures of a wrong place (mirrored) are refused.

How: a picture = the scans of +-2.5 s joined by the EKF's own movement, one per metre or 35 deg. About once a second the last 1.2 s of scans
are matched (ICP from the expected place and 6 starts around it) to the nearest picture older than 12 s. Half of the difference is taken
over each time, so one bad match moves little. More rules (votes, unique matches only) made it worse: they throw good matches away.

Same frames and same meaning of err as home_anchor.py: err = EKF - where the drone is in the frame of the way out (NED m).
Python 3.6, numpy + scan_loc only. Called from the lidar thread of pos_supervisor.py.
"""
import math

import numpy as np

from home_anchor import _rot, _wrap

DEFAULTS = {
    "min_hagl": 0.60,        # m
    "half_s": 2.5,           # s of scans before and after a picture
    "kf_m": 1.0,             # a new picture this far from all others, or turned by kf_rad
    "kf_rad": 0.6,
    "max_kf": 250,           # about 1 kB each and a 5 m wide grid only while in use
    "age_s": 12.0,           # a picture must be older than this: the EKF has hardly drifted since then
    "near_m": 1.8,           # look for pictures this near
    "live_s": 1.2,           # s of scans matched
    "match_s": 1.0,          # s between matches
    "min_pts": 20,
    "min_inl": 0.60,
    "max_step_m": 1.0,       # a match further than this from the expected place is refused
    "max_step_rad": 0.2,
    "gain": 0.5,
    "fresh_s": 8.0,          # ok only this long after a match
    "min_fixes": 3,
    "max_err_m": 3.0,        # as RTH home_shift_max_m; with 1.6 m flight #17.1 (1.75 m off) got no help
    "grids": 3,              # built grids kept
    "carry_s": 0.6,          # s without a scan around an EKF reset up to which the correction is carried over
}
STARTS = ((0, 0, 0), (.6, 0, 0), (-.6, 0, 0), (0, .6, 0), (0, -.6, 0), (0, 0, .14), (0, 0, -.14))


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], _wrap(a[2] + b[2])])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def thin(P, res=0.05):
    """One point per res x res cell (the first one)."""
    k = np.floor(P / res).astype(np.int64)
    _, i = np.unique(k[:, 0] * 1000003 + k[:, 1], return_index=True)
    return P[np.sort(i)]


class TrailAnchor(object):
    def __init__(self, icp_fn=None, build_fn=None, **kw):
        if icp_fn is None or build_fn is None:
            from scan_loc import GridMap, icp
            icp_fn, build_fn = icp_fn or icp, build_fn or GridMap.build
        self._icp, self._build = icp_fn, build_fn
        self.cfg = dict(DEFAULTS)
        for k, v in kw.items():
            if k not in self.cfg:
                raise KeyError("unknown TrailAnchor option %r" % k)
            self.cfg[k] = v
        self.reset()

    def reset(self):
        self.corr = np.zeros(3)      # EKF pose -> pose in the frame of the way out (FLU)
        self.win = []                # (t, EKF pose FLU, body points)
        self.kf = []                 # dict(t, o: EKF pose, p: pose in the frame of the way out, pts or None until complete)
        self._grids = []             # (index, grid), newest last
        self._t_match = -1e9
        self.t_fix = None
        self.n_fix = 0
        self.err = None
        self.last = {}
        self._prev = None            # (t, pose in the frame of the way out, EKF frame number) of the last scan
        self._hold = False           # not sure where we are: no new pictures, not ok, until min_fixes matches with the old ones

    def _new_frame(self, t, o):
        """The EKF was reset: the drone is where it was, only its numbers changed. Without this a reset of 1.3 m stayed in err (2026-12-24)."""
        e, dt = self._prev[1], t - self._prev[0]
        if len(self.win) > 1 and self.win[-1][0] > self.win[-2][0] and 0.0 < dt <= self.cfg["carry_s"]:
            (t0, a, _), (t1, b, _) = self.win[-2:]      # it flew on between the two scans
            e = compose(e, compose(inverse(a), b) * min(3.0, dt / (t1 - t0)))
        self.corr = compose(e, inverse(o))
        self.win, self._grids = [], []
        self.kf = [k for k in self.kf if k["pts"] is not None]
        if not 0.0 < dt <= self.cfg["carry_s"]:
            self._hold, self.n_fix = True, 0

    def _join(self, o, t0, t1):
        """Scans from t0 to t1 in the body frame of EKF pose o."""
        out = []
        io = inverse(o)
        for t, q, L in self.win:
            if t0 <= t <= t1:
                r = compose(io, q)
                out.append(L.dot(_rot(r[2]).T) + r[:2])
        return thin(np.vstack(out)) if out else np.zeros((0, 2))

    def _grid(self, i):
        for j, g in self._grids:
            if j == i:
                return g
        g = self._build(self.kf[i]["pts"], res=0.05, min_hits=1)
        self._grids = self._grids[-(int(self.cfg["grids"]) - 1):] + [(i, g)]
        return g

    def on_scan(self, t, L, ekf_ne, ekf_yaw, hagl, armed, frame=None):
        """One levelled body-frame scan with the EKF pose at its time. frame: a number that changes with every EKF reset. Returns what it did."""
        c = self.cfg
        if not armed:
            if self.kf or self.win:
                self.reset()
            return "disarmed"
        try:
            t, hagl = float(t), float(hagl)
            o = np.array([float(ekf_ne[0]), -float(ekf_ne[1]), _wrap(-float(ekf_yaw))])
        except (TypeError, ValueError, IndexError):
            return "skip"
        L = np.asarray(L, float)
        if not (math.isfinite(t) and math.isfinite(hagl) and np.isfinite(o).all()) or L.ndim != 2 or not len(L):
            return "skip"
        if hagl < c["min_hagl"]:
            return "ground"
        if self._prev is not None and frame != self._prev[2]:
            self._new_frame(t, o)
        L = L[:, :2]
        L = L[np.isfinite(L).all(axis=1)]
        self.win = [w for w in self.win if 0.0 < t - w[0] <= 2 * c["half_s"] + 0.5]
        self.win.append((t, o, L))
        for k in self.kf[-6:]:
            if k["pts"] is None and t >= k["t"] + c["half_s"]:
                k["pts"] = self._join(k["o"], k["t"] - c["half_s"], k["t"] + c["half_s"])
        did = "track"
        e = compose(self.corr, o)
        if t - self._t_match >= c["match_s"]:
            old = [i for i, k in enumerate(self.kf) if t - k["t"] > c["age_s"] and k["pts"] is not None
                   and len(k["pts"]) >= c["min_pts"] and math.hypot(k["p"][0] - e[0], k["p"][1] - e[1]) < c["near_m"]]
            if old:
                self._t_match = t
                near = min(old, key=lambda i: math.hypot(self.kf[i]["p"][0] - e[0], self.kf[i]["p"][1] - e[1])
                           + 0.4 * abs(_wrap(self.kf[i]["p"][2] - e[2])))
                did = self._match(t, o, e, near)
                e = compose(self.corr, o)
        if not self._hold and len(self.kf) < c["max_kf"] and not any(
                math.hypot(k["p"][0] - e[0], k["p"][1] - e[1]) < c["kf_m"] and abs(_wrap(k["p"][2] - e[2])) < c["kf_rad"]
                for k in self.kf):
            self.kf.append({"t": t, "o": o, "p": e, "pts": None})
        self.err = (float(o[0] - e[0]), float(-(o[1] - e[1])))
        self._prev = (t, e, frame)
        return did

    def _match(self, t, o, e, i):
        c = self.cfg
        L = self._join(o, t - c["live_s"], t)
        if len(L) < c["min_pts"]:
            return "few"
        g, k = self._grid(i), self.kf[i]
        pr = compose(inverse(k["p"]), e)
        best = None
        for s in STARTS:
            f = self._icp(g, L, pr + np.array(s, float))
            if f is not None and f["rank"] == 3 and (best is None or f["inl"] > best["inl"]):
                best = f
        if best is None:
            self.last = {"st": "none"}
            return "none"
        q = compose(k["p"], best["pose"])
        d = np.array([q[0] - e[0], q[1] - e[1], _wrap(q[2] - e[2])])
        self.last = {"inl": float(best["inl"]), "step_m": float(math.hypot(d[0], d[1])), "kf": int(i)}
        if not (best["inl"] > c["min_inl"] and self.last["step_m"] < c["max_step_m"] and abs(d[2]) < c["max_step_rad"]):
            self.last["st"] = "refused"
            return "refused"
        self.corr = compose(e + c["gain"] * d, inverse(o))
        self.n_fix += 1
        self._hold = self._hold and self.n_fix < self.cfg["min_fixes"]
        self.t_fix = t
        self.last["st"] = "fix"
        return "fix"

    def status(self, t_now=None):
        age = None if self.t_fix is None or t_now is None else t_now - self.t_fix
        ok = (self.err is not None and self.n_fix >= self.cfg["min_fixes"] and age is not None and age <= self.cfg["fresh_s"]
              and math.hypot(*self.err) <= self.cfg["max_err_m"])
        d = {"ok": bool(ok), "err_n": None, "err_e": None, "t_fix": self.t_fix, "n_kf": len(self.kf), "n_fix": int(self.n_fix)}
        if self.err is not None:
            d["err_n"], d["err_e"] = round(self.err[0], 3), round(self.err[1], 3)
        if self.last:
            d["last"] = dict((k, round(v, 3) if isinstance(v, float) else v) for k, v in self.last.items())
        return d
