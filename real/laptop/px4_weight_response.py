#!/usr/bin/env python3
"""How the height hold rides out a weight put on (or taken off) the hovering drone, from logs.

  python3 -W ignore real/laptop/px4_weight_response.py <log.ulg> [more.ulg ...]

Why: in sess142 log100 (2026-11-29) a ~+14 % mass object put on the drone made it sink 0.31 m and
come back in 5.2 s; the hover thrust estimator needed ~25 s. This scores real logs and
scripts/kakute_weight_test.py sim logs the same way, so height-loop gains can be judged in the sim.

Steps are found from the thrust setpoint (vehicle_thrust_setpoint, 0.2 s means): mean over
[t+1, t+3] s against [t-3, t-0.5] s changes by more than 6 %, sticks centred (all four within 0.1)
from 3 s before to 10 s after, airborne, and still >= 2/3 of the change 5-10 s after (a weight
stays; a push or a tilt does not). Step time = first thrust sample past 30 % of the change.
Height = rangefinder (distance_sensor), reference = its mean over the 3 s before the step.

Per step: thrust before / after (+ %), peak thrust in the first 3 s; sag = largest height error in
the first 6 s (m, sign: - = sank); t sag = when; back = seconds to within 0.05 m of the
reference after the sag; over = largest error of the other sign from then to +15 s; z rms =
height rms about the reference from +8 s to +15 s; hte = seconds until hover_thrust_estimate is
within 0.005 of the settled thrust (mean over +15..+25 s; >40 = not within 40 s). Per log: steady-hover height noise
(rangefinder, 1 s high-pass std) and thrust setpoint std, over centred stretches without steps,
to catch a jittery height loop.
"""
import sys

import numpy as np
from pyulog import ULog

I = np.interp


def means(t, x, dt=0.2):
    g = np.arange(t[0], t[-1], dt)
    k = np.clip(np.searchsorted(t, g), 0, len(x) - 1)
    c = np.concatenate([[0], np.cumsum(x)])
    k2 = np.clip(np.searchsorted(t, g + dt), 0, len(x))
    n = np.maximum(k2 - k, 1)
    return g + dt / 2, (c[k2] - c[k]) / n


def score(f):
    u = ULog(f)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    t = lambda d: d["timestamp"] / 1e6
    ts = D[("vehicle_thrust_setpoint", 0)]
    tt, thr = t(ts), -ts["xyz[2]"]
    ds = D[("distance_sensor", 0)]
    tr, rng = t(ds), ds["current_distance"]
    mc = D[("manual_control_setpoint", 0)]
    tm = t(mc)
    sticks = np.max(np.abs([mc["roll"], mc["pitch"], mc["yaw"], mc["throttle"]]), axis=0)
    ld = D[("vehicle_land_detected", 0)]
    ht = D.get(("hover_thrust_estimate", 0))
    gm, tm_ = means(tt, thr)
    air = I(gm, t(ld), (~ld["landed"].astype(bool)).astype(float)) > 0.5
    # centred = no stick sample >= 0.1 anywhere in the 0.2 s bin (interpolating misses short moves)
    bad = np.concatenate([[0], np.cumsum(sticks >= 0.1)])
    cen = (bad[np.searchsorted(tm, gm + 0.1)] - bad[np.searchsorted(tm, gm - 0.1)]) == 0
    before = np.array([tm_[(gm >= x - 3) & (gm < x - 0.5)].mean() if ((gm >= x - 3) & (gm < x - 0.5)).any() else np.nan for x in gm])
    after = np.array([tm_[(gm >= x + 1) & (gm < x + 3)].mean() if ((gm >= x + 1) & (gm < x + 3)).any() else np.nan for x in gm])
    later = np.array([tm_[(gm >= x + 5) & (gm < x + 10)].mean() if ((gm >= x + 5) & (gm < x + 10)).any() else np.nan for x in gm])
    rel = after / before - 1
    rel_l = later / before - 1
    # a weight stays: the change must still be >= 2/3 of it 5-10 s later (a push or a tilt is gone)
    ok = air & np.isfinite(rel) & np.isfinite(rel_l) & (rel_l * np.sign(rel) > 0.67 * np.abs(rel))
    for k in range(len(gm)):
        w = (gm >= gm[k] - 3) & (gm <= gm[k] + 10)
        ok[k] = ok[k] and cen[w].all() and air[w].all()
    cand = np.where(ok & (np.abs(rel) > 0.06))[0]
    steps = []
    for k in cand:  # one step per cluster: the strongest |rel| within 5 s
        if steps and gm[k] - gm[steps[-1]] < 5:
            if abs(rel[k]) > abs(rel[steps[-1]]):
                steps[-1] = k
            continue
        steps.append(k)
    ev = []
    for k in steps:
        x = gm[k]
        b, a = before[k], after[k]
        m = (tt >= x - 0.5) & (tt <= x + 1)
        cross = np.where(m & ((thr - b) * np.sign(a - b) > 0.3 * abs(a - b)))[0]
        t0 = tt[cross[0]] if len(cross) else x
        mr = (tr >= t0 - 3) & (tr < t0 - 0.3)
        ref = rng[mr].mean()
        e = lambda lo, hi: ((tr >= t0 + lo) & (tr <= t0 + hi))
        w = e(0, 6)
        err = rng[w] - ref
        j = np.argmax(np.abs(err))
        sag, tsag = err[j], tr[w][j] - t0
        w2 = e(tsag, 15)
        e2 = rng[w2] - ref
        inside = np.where(np.abs(e2) < 0.05)[0]
        back = tr[w2][inside[0]] - t0 if len(inside) else np.nan
        if len(inside):
            e3 = e2[inside[0]:]
            other = e3[np.sign(e3) != np.sign(sag)]
            over = np.abs(other).max() if len(other) else 0.0
        else:
            over = np.nan
        zr = rng[e(8, 15)] - ref
        mp = (tt >= t0) & (tt <= t0 + 3)
        peak = thr[mp][np.argmax(np.abs(thr[mp] - b))]
        hte = np.nan
        if ht is not None:
            th = t(ht)
            mh = (th >= t0) & (th <= t0 + 40)
            mt = (tt >= t0 + 15) & (tt <= t0 + 25)
            tgt = thr[mt].mean() if mt.any() else a  # settled thrust, after the recovery transient
            hit = np.where(mh & (np.abs(ht["hover_thrust"] - tgt) < 0.005))[0]
            hte = th[hit[0]] - t0 if len(hit) else -1
        ev.append(dict(t=t0 - u.start_timestamp / 1e6, b=b, a=a, peak=peak, sag=sag, tsag=tsag, back=back,
                       over=over, zrms=np.sqrt(np.mean(zr ** 2)) if len(zr) else np.nan, hte=hte, h=ref))
    # steady-hover noise: centred, airborne, at least 8 s from any step
    gr, rm = means(tr, rng, 0.05)
    hp = rng - I(tr, gr, np.convolve(rm, np.ones(20) / 20, "same"))
    quiet_r = (I(tr, gm, (air & cen).astype(float)) > 0.99) & (tr > tr[0] + 10)
    quiet_t = (I(tt, gm, (air & cen).astype(float)) > 0.99)
    for e_ in ev:
        x0 = e_["t"] + u.start_timestamp / 1e6
        quiet_r &= ~((tr > x0 - 4) & (tr < x0 + 8))
        quiet_t &= ~((tt > x0 - 4) & (tt < x0 + 8))
    tq = thr[quiet_t] - I(tt[quiet_t], gm, tm_)
    return dict(log=f.rsplit("/", 1)[-1][:-4], ev=ev, rng_std=hp[quiet_r].std() if quiet_r.any() else np.nan,
                thr_std=tq.std() if len(tq) else np.nan, quiet=quiet_t.sum() * np.median(np.diff(tt)))


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".ulg")]
    allev = []
    for f in files:
        r = score(f)
        print("== %s: %d steps; steady hover %.0f s: rng noise %.4f m, thrust jitter %.4f" % (
            r["log"], len(r["ev"]), r["quiet"], r["rng_std"], r["thr_std"]))
        if r["ev"]:
            print("   t[s]    h  thr before->after (%%)  peak |   sag  t_sag  back  over  z rms |  hte")
        for e in r["ev"]:
            print("  %6.1f %4.2f  %.3f -> %.3f (%+5.1f)  %.3f | %+.3f  %4.2f  %4.1f  %.3f  %.3f | %4s" % (
                e["t"], e["h"], e["b"], e["a"], 100 * (e["a"] / e["b"] - 1), e["peak"], e["sag"], e["tsag"],
                e["back"], e["over"], e["zrms"], (">40" if e["hte"] < 0 else "%.0f" % e["hte"])))
            allev.append(e)
    if len(files) > 1 and allev:
        on = [e for e in allev if e["a"] > e["b"]]
        off = [e for e in allev if e["a"] < e["b"]]
        for name, s in (("weight on", on), ("weight off", off)):
            if s:
                print("median %s (%d): |sag| %.3f back %.1f over %.3f z rms %.3f" % (
                    name, len(s), np.median([abs(e["sag"]) for e in s]), np.nanmedian([e["back"] for e in s]),
                    np.nanmedian([e["over"] for e in s]), np.nanmedian([e["zrms"] for e in s])))


if __name__ == "__main__":
    main()
