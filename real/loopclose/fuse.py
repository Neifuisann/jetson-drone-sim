#!/usr/bin/env python3
"""Fuse relocalisation fixes (lc.py query) into the OpenVINS trajectory, causally, as the drone would live.

  python3 real/loopclose/fuse.py --est <query recording's OpenVINS est.txt> <run dir> [--out <dir>]
         [--latency 0.7 --holdout --outage 20]

Why this shape: the fixes are 1 Hz, 0.7 s late and noisy (fix pairs p99 0.7-0.9 m, 4-8 % > 0.5 m), while
OpenVINS is smooth but drifts 1-3 % of the path (+3 cm/s up on rec_20261121_124946). So the filter does not
estimate the pose, only the slowly drifting map <- VIO transform: 4-DoF (x, y, z, yaw; both frames are
gravity-aligned), a random walk. The fused pose = that transform x the VIO pose, so the output is as smooth
as OpenVINS between fixes and steps only at a fix.

  state     t (3), yaw of map <- VIO. Starts from the median of the first --init (3) fixes.
  process   random walk, --q-p 0.3 m/sqrt(s), --q-yaw 0.3 deg/sqrt(s). Far looser than OpenVINS's own drift
            (~2 % at 1.2 m/s ~ 2.4 cm/s) because the map is a different session's closed OpenVINS, so map <- VIO
            also bends along the route. Tuned 2026-11-30 on the 70-74 m loops, held-out fixes: q-p 0.03 med
            0.54-0.55 m (the filter averaged ~100 s and lagged), 0.1 0.27-0.32 m, 0.3 0.19-0.23 m, 1.0
            0.17-0.18 m with bigger steps (p90 0.39-0.49 vs 0.30-0.31 m). q-yaw 0.1-1.0 within the noise.
  fix       camera position in the map and yaw offset (fix camera yaw - VIO camera yaw). Noise from the PnP
            inliers: sigma_p = --sigma-p (0.3 m) * sqrt(100 / inliers), clipped 0.08-0.6 m; yaw 2 deg the same
            way (fewer inliers = the wrong fixes, 2026-11-30 journal). A fix is applied --latency (0.7 s: one
            live query) after its image time.
  gate      Mahalanobis distance^2 > --gate (18.5 = chi2 4 dof 99.9 %) is rejected; --reset (5) rejections in a
            row re-start the filter from the last 3 fixes (the filter itself went wrong).

Scores (all causal, computed on the fused camera pose):
  --holdout   every other fix is left out of the filter and used as the reference (only the moving ones with
              >= --ref-inl (80) inliers; the still spans on the mark are easy and would swamp the score; >= 120
              would leave few mid-lap fixes): median / p90 error. "VIO only" = the same with the transform frozen
              at the start = what OpenVINS alone would give in the map.
  --outage S  after the first 30 s, fixes are dropped in every other S-second window; error against the dropped
              moving >= --ref-inl fixes by time since the last fix used (how fast the fused pose drifts when the
              relocaliser goes blind).
  z           p5-p95 of the fused IMU height while moving: the hall floor is flat and the bench is carried at a
              steady height, so a wide band is drift. Caveat: the map's own z is only as flat as its closure
              left it (4-DoF, OpenVINS's climb spread along the loop), so this compares fused vs VIO only.
  step        size of the fused-position step at each applied fix (what a flight controller would see).
output    the fused pose does not take the filter's transform as is: it moves toward it at most --rate (1.5 m/s),
            --z-rate (0.3 m/s), and --yaw-rate (3 deg/s), so the flight controller never sees a step from a
            noisy fix. A correction bigger than --jump (1.0 m, e.g. back from 107 s off the map) is applied
            at once and listed as a jump: live, the sender bumps VISION_POSITION_ESTIMATE's reset_counter
            (vio_mavlink.py already counts sessions with it) so the FC resets its position instead of flying
            the step. --rate 0 --z-rate 0 --jump 0 = the raw filter. 2026-12-01 on 4 runs: largest change
            in one 15 Hz sample 0.55-3.11 m raw -> 0.02 m; held-out error median 0.19 / 0.23 m raw ->
            0.31 / 0.32 m (the ramp lags), 0.5 m/s 0.28-0.30 m, 0.15 m/s 0.37-0.40 m. Without --jump a 3 m
            return takes 10 s and the held-out p90 is 1.9-2.2 m.
--twin DIR  a second fix source (the Jetson's onboard relocaliser, docs/reloc-twin.md): noise x --twin-scale 1.5,
            --twin-latency 0.4 s; --twin-policy stale uses its fixes only once the newest primary fix is
            --twin-after 3 s old (always = every fix). --wfb-down '40-120' drops the primary's fixes in those
            seconds (from the first fix) and scores against them; --twin-only drops all primary fixes.
--out writes <dir>/est.txt (t, q xyzw Hamilton R_ItoG, p: OpenVINS est.txt columns 0-7) for ov_loop_score.py.
"""
import argparse, bisect, json, os, sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lc import KALIBR, _resolve_kalibr, kalibr, load_est, pose_at, yaw_of, rz   # noqa: E402

CHI2_4_999 = 18.47


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_fixes(run):
    f = np.array([r for r in (l.split() for l in open(run + "/frames.txt") if l.strip() and not l.lstrip().startswith("#")) if len(r) == 9], float)
    inl = {}
    for l in open(run + "/matches.txt"):
        if l.strip() and not l.lstrip().startswith("#"):
            p = l.split()
            if len(p) < 4:
                continue
            inl[round(float(p[0]), 4)] = int(p[-3])
    f = f[f[:, 1] == 2]
    n = np.array([inl.get(round(t, 4), 30) for t in f[:, 0]])
    return f[:, 0], f[:, 2:5], R.from_quat(f[:, 5:9]).as_matrix(), n


class Fuser:
    def __init__(self, a):
        self.a, self.x, self.P, self.t, self.rej = a, None, None, None, 0
        self.hist = []   # (t, x) after every change, for the causal output
        self.hist_t = []

    def meas(self, pv, Rv, pm, Rm, n, scale=1.0):
        a = self.a
        s = np.sqrt(100.0 / max(n, 1)) * scale
        sp = np.clip(a.sigma_p * s, 0.08, 0.6)
        sy = np.radians(np.clip(a.sigma_yaw * s, 0.5, 6.0))
        z = np.r_[pm, wrap(yaw_of(Rm) - yaw_of(Rv))]
        return z, np.diag([sp ** 2] * 3 + [sy ** 2])

    def init(self, t, batch):
        dys = np.array([wrap(yaw_of(Rm) - yaw_of(Rv)) for pv, Rv, pm, Rm, n in batch])
        dy = dys[0] + np.median(wrap(dys - dys[0]))
        tr = np.median([pm - rz(dy) @ pv for pv, Rv, pm, Rm, n in batch], axis=0)
        self.x = np.r_[tr, dy]
        self.P = np.diag([0.3 ** 2] * 3 + [np.radians(3) ** 2])
        self.t, self.rej = t, 0
        self.hist.append((t, self.x.copy()))
        self.hist_t.append(t)

    def predict(self, t):
        dt = max(t - self.t, 0.0)
        gap_cap = getattr(self.a, "gap_cap", 8.0)
        dt_q = min(dt, gap_cap + 2.0) if gap_cap > 0 else dt
        gap = min(max(dt - 2.0, 0.0), gap_cap) if gap_cap > 0 else max(dt - 2.0, 0.0)
        qp2 = self.a.q_p ** 2 * dt_q + (self.a.q_gap * gap) ** 2
        qy2 = np.radians(self.a.q_yaw) ** 2 * dt_q + (np.radians(1.0) * gap) ** 2
        self.P = self.P + np.diag([qp2, qp2, qp2, qy2])
        self.t = t

    def update(self, t, pv, Rv, pm, Rm, n, scale=1.0):
        self.predict(t)
        z, Rn = self.meas(pv, Rv, pm, Rm, n, scale)
        c, s = np.cos(self.x[3]), np.sin(self.x[3])
        h = np.r_[rz(self.x[3]) @ pv + self.x[:3], self.x[3]]
        H = np.zeros((4, 4))
        H[:3, :3] = np.eye(3)
        H[:3, 3] = np.array([[-s, -c, 0], [c, -s, 0], [0, 0, 0]]) @ pv
        H[3, 3] = 1
        y = z - h
        y[3] = wrap(y[3])
        S = H @ self.P @ H.T + Rn
        d2 = y @ np.linalg.solve(S, y)
        if d2 > self.a.gate:
            self.rej += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[3] = wrap(self.x[3])
        self.P = (np.eye(4) - K @ H) @ self.P
        self.rej = 0
        self.hist.append((t, self.x.copy()))
        self.hist_t.append(t)
        return True

    def x_at(self, t):
        """Transform in force at time t (causal: last change at or before t)."""
        i = bisect.bisect_right(self.hist_t, t) - 1
        return self.hist[max(i, 0)][1]


def apply(x, Rv, pv):
    Rz = rz(x[3])
    return Rz @ Rv, Rz @ pv + x[:3]


def windows(spec):
    """'40-100,130-160' -> [(40, 100), (130, 160)] (seconds from the first fix)."""
    return [tuple(float(v) for v in w.split("-")) for w in spec.split(",") if w] if spec else []


def run_one(a, run, est, cal):
    tf, pf, Rf, nf = load_fixes(run)
    src = np.zeros(len(tf), int)            # 0 = primary (laptop over wfb), 1 = twin (Jetson onboard)
    if a.twin:
        t2, p2, R2, n2 = load_fixes(a.twin)
        tf, pf, Rf, nf = np.r_[tf, t2], np.r_[pf, p2], np.r_[Rf, R2], np.r_[nf, n2]
        src = np.r_[src, np.ones(len(t2), int)]
    lat = np.where(src == 0, a.latency, a.twin_latency)
    vio_c = lambda t: (lambda T: (T[:3, :3], T[:3, 3]))(pose_at(est, t + a.td) @ cal["T_i_c0"])
    te, Re, pe = est
    # moving span (from the VIO itself): > 0.10 m from the start / end pose, as reloc_score.py
    d0, d1 = np.linalg.norm(pe - pe[0], axis=1), np.linalg.norm(pe - pe[-1], axis=1)
    t_mv0, t_mv1 = te[np.argmax(d0 > 0.10)], te[len(te) - 1 - np.argmax(d1[::-1] > 0.10)]

    prim = src == 0
    t00 = tf[prim].min() if prim.any() else tf.min()
    use = np.ones(len(tf), bool)
    if a.holdout:
        idx = np.where(prim)[0]
        use[idx[1::2]] = False
    if a.outage:
        rel = tf - (t00 + 30.0)
        use &= ~(prim & (rel > 0) & ((rel // a.outage) % 2 == 0))
    for w0, w1 in windows(a.wfb_down):   # wfb link down: no primary fixes arrive
        use &= ~(prim & (tf - t00 >= w0) & (tf - t00 < w1))
    if a.twin_only:
        use &= ~prim
    ref = prim & ~use & (nf >= a.ref_inl) & (tf >= t_mv0) & (tf <= t_mv1)   # moving only: the still ends are easy

    fu = Fuser(a)
    pend, applied, steps, resets = [], 0, [], 0
    n_twin, last_prim = 0, -np.inf
    order = np.argsort(tf + lat)
    for i in order:
        if not use[i]:
            continue
        t_arr = tf[i] + lat[i]
        if src[i] == 1 and a.twin_policy == "stale" and fu.x is not None and t_arr - last_prim < a.twin_after:
            continue                      # primary is fresh: the twin's fix is not needed
        Rv, pv = vio_c(tf[i])
        item = (pv, Rv, pf[i], Rf[i], nf[i])
        scale = a.twin_scale if src[i] == 1 else 1.0
        if fu.x is None:
            pend.append(item)
            if len(pend) >= a.init:
                fu.init(t_arr, pend[-a.init:])
                pend.clear()
            continue
        x_before = fu.x.copy()
        if fu.update(t_arr, *item, scale=scale):
            pend.clear()
            applied += 1
            n_twin += src[i] == 1
            if src[i] == 0:
                last_prim = t_arr
            Rva, pva = vio_c(t_arr - a.td)   # IMU-ish: camera pose now, before vs after
            steps.append(np.linalg.norm(apply(fu.x, Rva, pva)[1] - apply(x_before, Rva, pva)[1]))
        else:
            pend.append(item)
            if fu.rej >= a.reset:
                fu.init(t_arr, pend[-3:])
                pend.clear()
                resets += 1
    if fu.x is None:
        return "%s: fewer than %d fixes, no fusion" % (run, a.init), None

    x0 = fu.hist[0][1]
    out = {}

    # output transform along the OpenVINS stamps (causal): follows the filter, rate-limited, jumps flagged
    xo, jumps, corr = np.zeros((len(te), 4)), [], np.zeros(len(te))
    xc = fu.x_at(te[0] - a.td).copy()
    for k in range(len(te)):
        tgt = fu.x_at(te[k] - a.td)   # est stamps are IMU time; fixes are camera time
        pw = pe[k]
        p_cur = apply(xc, np.eye(3), pw)[1]
        p_tgt = apply(tgt, np.eye(3), pw)[1]
        d = p_tgt - p_cur
        dy = wrap(tgt[3] - xc[3])
        dt = max(te[k] - te[k - 1], 0.0) if k else 0.0
        if a.jump > 0 and np.linalg.norm(d[:2]) > a.jump:
            dz = np.clip(d[2], -a.z_rate * dt, a.z_rate * dt) if a.z_rate > 0 else d[2]
            p_new = np.r_[p_tgt[:2], p_cur[2] + dz]
            y_new = tgt[3]
            xc = np.r_[p_new - rz(y_new) @ pw, y_new]
            jumps.append((te[k], np.linalg.norm(d[:2])))   # step + reset counter for the FC
        elif a.rate > 0:
            f_xy = min(1.0, a.rate * dt / max(np.linalg.norm(d[:2]), 1e-9))
            f_yaw = min(1.0, np.radians(a.yaw_rate) * dt / max(abs(dy), 1e-9)) if a.yaw_rate > 0 else 1.0
            dz = np.clip(d[2], -a.z_rate * dt, a.z_rate * dt) if a.z_rate > 0 else d[2]
            p_new = np.r_[p_cur[:2] + f_xy * d[:2], p_cur[2] + dz]
            y_new = wrap(xc[3] + f_yaw * dy)
            xc = np.r_[p_new - rz(y_new) @ pw, y_new]
        elif a.z_rate > 0:
            dz = np.clip(d[2], -a.z_rate * dt, a.z_rate * dt)
            p_new = np.r_[p_tgt[:2], p_cur[2] + dz]
            y_new = tgt[3]
            xc = np.r_[p_new - rz(y_new) @ pw, y_new]
        else:
            xc = tgt.copy()
        if k:
            corr[k] = np.linalg.norm(apply(xc, np.eye(3), pw)[1] - apply(xo[k - 1], np.eye(3), pw)[1])
        xo[k] = xc
    if jumps:
        for tj, dj in jumps:
            corr[np.searchsorted(te, tj)] = 0.0   # a flagged jump is a reset, not a correction the FC flies
    x_out = lambda t: xo[max(np.searchsorted(te, t + a.td, side="right") - 1, 0)]

    if ref.any():
        e_f, e_v, age = [], [], []
        t_used = (tf + lat)[use]
        for i in np.where(ref)[0]:
            Rv, pv = vio_c(tf[i])
            e_f.append(np.linalg.norm(apply(x_out(tf[i]), Rv, pv)[1] - pf[i]))
            e_v.append(np.linalg.norm(apply(x0, Rv, pv)[1] - pf[i]))
            prev = t_used[t_used <= tf[i]]   # (all sources)
            age.append(tf[i] - prev.max() if len(prev) else np.inf)
        e_f, e_v, age = map(np.array, (e_f, e_v, age))
        out["ref"] = (e_f, e_v, age)

    # fused IMU trajectory, z band while moving
    rows, z_f, z_v = [], [], []
    for k in range(len(te)):
        Rw, pw = Re[k].as_matrix(), pe[k]
        Rm, pm = apply(xo[k], Rw, pw)
        rows.append(np.r_[te[k], R.from_matrix(Rm).as_quat(), pm])
        if t_mv0 <= te[k] <= t_mv1:
            z_f.append(pm[2]); z_v.append(apply(x0, Rw, pw)[1][2])
    out["rows"] = np.array(rows)
    out["jumps"] = jumps
    zb = lambda z: np.percentile(z, 95) - np.percentile(z, 5)
    dte = np.diff(te, prepend=te[0])
    speed = corr / np.maximum(dte, 1e-3)
    name = os.path.basename(run.rstrip("/"))
    s = "%-24s fixes %d used %d applied %d (twin %d) resets %d" % (name, len(tf), use.sum(), applied, n_twin, resets)
    s += "  z band fused %.2f m (VIO only %.2f)" % (zb(z_f), zb(z_v))
    if steps:
        s += "  filter step med %.2f p90 %.2f max %.2f m" % (np.median(steps), np.percentile(steps, 90), np.max(steps))
    s += "\n%-24s output: largest correction in one sample %.2f m (%.0f Hz est), correction speed p99 %.2f max %.2f m/s, %d jumps%s" % (
        "", corr.max(), 1 / np.median(dte[1:]), np.percentile(speed[1:], 99), speed[1:].max(), len(jumps),
        "".join(" %.1f m @ %.0f s" % (dj, tj - te[0]) for tj, dj in jumps))
    if "ref" in out:
        e_f, e_v, age = out["ref"]
        s += "\n%-24s vs %d held-out moving fixes (>= %d inl): fused med %.2f p90 %.2f max %.2f m | VIO only med %.2f p90 %.2f max %.2f m" % (
            "", len(e_f), a.ref_inl, np.median(e_f), np.percentile(e_f, 90), e_f.max(), np.median(e_v), np.percentile(e_v, 90), e_v.max())
        if a.outage:
            for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40)):
                m = (age >= lo) & (age < hi)
                if m.any():
                    s += "\n%-24s   %2d-%2d s since last fix: n %3d fused med %.2f p90 %.2f m | VIO only med %.2f" % (
                        "", lo, hi, m.sum(), np.median(e_f[m]), np.percentile(e_f[m], 90), np.median(e_v[m]))
    return s, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+"); p.add_argument("--est", required=True); p.add_argument("--out")
    p.add_argument("--map", help="optional map dir: auto-read kalibr and td from map.json")
    p.add_argument("--kalibr", default=None, help="Kalibr imucam yaml (default: map.json or %s)" % KALIBR)
    p.add_argument("--td", type=float, default=None); p.add_argument("--latency", type=float, default=0.7)
    p.add_argument("--sigma-p", type=float, default=0.3); p.add_argument("--sigma-yaw", type=float, default=2.0)
    p.add_argument("--q-p", type=float, default=0.3); p.add_argument("--q-yaw", type=float, default=0.3)
    p.add_argument("--q-gap", type=float, default=0.4, help="extra m/s process noise after > 2 s fix gap")
    p.add_argument("--gap-cap", type=float, default=8.0, help="cap gap s used in predict/q-gap variance (0 = uncapped)")
    p.add_argument("--gate", type=float, default=CHI2_4_999); p.add_argument("--reset", type=int, default=5)
    p.add_argument("--init", type=int, default=3); p.add_argument("--ref-inl", type=int, default=80)
    p.add_argument("--holdout", action="store_true"); p.add_argument("--outage", type=float, default=0)
    p.add_argument("--rate", type=float, default=1.5); p.add_argument("--z-rate", type=float, default=0.3)
    p.add_argument("--yaw-rate", type=float, default=3.0)
    p.add_argument("--jump", type=float, default=1.0)
    p.add_argument("--twin", help="run dir of the onboard (Jetson) relocaliser: a second fix source")
    p.add_argument("--twin-scale", type=float, default=1.5, help="twin fix noise x this (fewer, noisier fixes)")
    p.add_argument("--twin-latency", type=float, default=0.4)
    p.add_argument("--twin-policy", choices=("always", "stale"), default="always")
    p.add_argument("--twin-after", type=float, default=3.0, help="stale policy: use twin fixes once the primary is this old")
    p.add_argument("--twin-only", action="store_true")
    p.add_argument("--wfb-down", default="", help="'40-100,130-160': s from the first fix with no primary fixes")
    a = p.parse_args()
    if a.map:
        mj = json.load(open(os.path.join(a.map, "map.json")))
        if a.td is None:
            a.td = mj.get("td", 0.0148)
    if a.td is None:
        a.td = 0.0148
    a.kalibr = _resolve_kalibr(a.kalibr, a.map)
    cal, est = kalibr(a.kalibr), load_est(a.est)
    for run in a.runs:
        s, out = run_one(a, run, est, cal)
        print(s, flush=True)
        if a.out and out is not None:
            os.makedirs(a.out, exist_ok=True)
            np.savetxt(os.path.join(a.out, "est.txt"), out["rows"], fmt="%.6f",
                       header="t qx qy qz qw (Hamilton R_ItoG) px py pz: fused " + run)


if __name__ == "__main__":
    main()
