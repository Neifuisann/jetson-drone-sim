#!/usr/bin/env python3
"""How tightly PX4 holds position once the sticks are let go (POSCTL), per stick release.

  python3 -W ignore real/laptop/px4_hover_hold.py <log.ulg> [more.ulg ...] [--events]

Why: in sess140 (2026-11-28) the hands-off "wander" of 0.02-0.10 m rms turned out to be mostly
the stop after each stick move, not the steady hold (journal 2026-11-29 "hover hold"). With
MPC_POS_MODE 4 PX4 brakes along its own velocity setpoint and locks the position the moment
that setpoint reaches zero (StickAccelerationXY::lockPosition), at wherever the EKF then says
the drone is. A soft velocity loop leaves the drone behind that braking curve, still moving
when the lock engages, so it runs past the lock point and crawls back under MPC_XY_P. This
scores both parts the same way on real and sim logs:

A release = roll, pitch and yaw sticks all back inside 0.05 after any of them was outside, in
POSCTL, airborne, staying centred >= 3 s. Per release, from the EKF (vehicle_local_position)
against the locked setpoint (vehicle_local_position_setpoint x/y):
- v rel / v lock: EKF horizontal speed at release and when the lock engaged (m/s);
- lock s: seconds from release to lock;
- past: furthest the EKF position got from the lock point after the lock (m);
- settle: seconds from the lock until the EKF stays within 0.05 m of it (for >= 2 s, or to the
  end of the hold); '>' = never;
- hold: rms EKF distance from the lock point from lock + 5 s to the end of the hold (m), only
  if that is >= 3 s: the steady hold the controller achieves on its own estimate.
Sim logs (vehicle_local_position_groundtruth + vehicle_attitude_groundtruth) also get the truth,
rotated into the EKF's frame (no compass: the EKF's heading starts ~90 deg off Gazebo's):
- T past / T hold: as above, true position against where the lock point really was (true
  position at the lock + (lock point - EKF position at the lock));
- drift: the EKF's own position error growth over the hold (m/s): true minus EKF displacement
  from the lock to the end, / hold length. The part no controller gain can fix.
The summary line per log gives medians over releases, the share of airborne POSCTL time with
the sticks centred, and the mean body-frame accel setpoint in the steady holds (trim bias:
+x forward, +y right, m/s2; the velocity integrator holds it).
"""
import sys

import numpy as np
from pyulog import ULog

I = np.interp


def yaw_of(q):
    return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def releases(tm, active, centred, ok):
    """(t_release, t_end) for each centred stretch that follows stick activity, >= 3 s long."""
    out, k, n = [], 1, len(tm)
    while k < n:
        if centred[k] and ok[k] and active[k - 1]:
            j = k
            while j + 1 < n and centred[j + 1] and ok[j + 1]:
                j += 1
            if tm[j] - tm[k] >= 3:
                out.append((tm[k], tm[j]))
            k = j + 1
        else:
            k += 1
    return out


def score(f):
    u = ULog(f)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    t = lambda d: d["timestamp"] / 1e6
    lp = D[("vehicle_local_position", 0)]
    tl = t(lp)
    ld = D[("vehicle_land_detected", 0)]
    mc = D[("manual_control_setpoint", 0)]
    tm = t(mc)
    vs = D[("vehicle_status", 0)]
    landed_m = I(tm, t(ld), ld["landed"].astype(float)) > 0.5
    posctl = np.abs(I(tm, t(vs), vs["nav_state"].astype(float)) - 2) < 0.1
    rpy = np.max(np.abs([mc["roll"], mc["pitch"], mc["yaw"]]), axis=0)
    centred = rpy < 0.05
    air_tm = tm[~landed_m]
    if len(air_tm) < 10:
        return None
    ok = (~landed_m) & posctl & (tm > air_tm[0] + 2) & (tm < air_tm[-1] - 2)
    sp = D[("vehicle_local_position_setpoint", 0)]
    tsp = t(sp)
    va = D[("vehicle_attitude", 0)]
    ye = np.unwrap(yaw_of([va["q[%d]" % k] for k in range(4)]))
    sim = ("vehicle_local_position_groundtruth", 0) in D
    if sim:
        gt = D[("vehicle_local_position_groundtruth", 0)]
        ga = D[("vehicle_attitude_groundtruth", 0)]
        yg = np.unwrap(yaw_of([ga["q[%d]" % k] for k in range(4)]))
        dy = I(tl, t(ga), yg) - I(tl, t(va), ye)  # truth heading - EKF heading
        c, s = np.cos(-dy), np.sin(-dy)
        gx, gy = I(tl, t(gt), gt["x"]), I(tl, t(gt), gt["y"])
        TX, TY = c * gx - s * gy, s * gx + c * gy  # truth in the EKF's frame
    ev = []
    acc_b = []
    for a, b in releases(tm, ~centred, centred, ok):
        m = (tl >= a) & (tl <= b)
        if m.sum() < 20:
            continue
        ms = (tsp >= a) & (tsp <= b) & np.isfinite(sp["x"]) & np.isfinite(sp["y"])
        e = {"t": a, "len": b - a, "v_rel": float(np.hypot(I(a, tl, lp["vx"]), I(a, tl, lp["vy"])))}
        if not ms.any():
            ev.append(e)
            continue
        tlock = tsp[ms][0]
        e["lock_s"] = tlock - a
        e["v_lock"] = float(np.hypot(I(tlock, tl, lp["vx"]), I(tlock, tl, lp["vy"])))
        lx, ly = sp["x"][ms][0], sp["y"][ms][0]
        mm = m & (tl >= tlock)
        tt = tl[mm]
        err = np.hypot(lp["x"][mm] - lx, lp["y"][mm] - ly)
        e["past"] = float(err.max())
        # settle: first time after which err < 0.05 for >= 2 s (or to the end)
        e["settle"] = np.nan
        bad = np.where(err >= 0.05)[0]
        if len(bad) == 0:
            e["settle"] = 0.0
        else:
            last_bad_end = tt[bad[-1]]
            if b - last_bad_end >= 2:
                # earliest start of a good run that lasts >= 2 s
                for k in range(len(tt)):
                    if err[k] < 0.05:
                        nb = bad[bad > k]
                        end_good = tt[nb[0]] if len(nb) else b
                        if end_good - tt[k] >= 2:
                            e["settle"] = tt[k] - tlock
                            break
        hm = mm & (tl >= tlock + 5)
        if (b - tlock - 5) >= 3 and hm.sum() > 10:
            e["hold"] = float(np.sqrt(np.mean((lp["x"][hm] - lx) ** 2 + (lp["y"][hm] - ly) ** 2)))
            mh = (tsp >= tlock + 5) & (tsp <= b)
            yy = I(tsp[mh], t(va), ye)
            ax, ay = sp["acceleration[0]"][mh], sp["acceleration[1]"][mh]
            acc_b.append((np.mean(np.cos(yy) * ax + np.sin(yy) * ay), np.mean(-np.sin(yy) * ax + np.cos(yy) * ay), b - tlock - 5))
        if sim:
            k0 = np.searchsorted(tl, tlock)
            tlx = TX[k0] + (lx - lp["x"][k0])
            tly = TY[k0] + (ly - lp["y"][k0])
            terr = np.hypot(TX[mm] - tlx, TY[mm] - tly)
            e["T_past"] = float(terr.max())
            if "hold" in e:
                e["T_hold"] = float(np.sqrt(np.mean((TX[hm] - tlx) ** 2 + (TY[hm] - tly) ** 2)))
            k1 = np.searchsorted(tl, b) - 1
            dtru = np.array([TX[k1] - TX[k0], TY[k1] - TY[k0]])
            dekf = np.array([lp["x"][k1] - lp["x"][k0], lp["y"][k1] - lp["y"][k0]])
            e["drift"] = float(np.linalg.norm(dtru - dekf) / max(b - tlock, 1e-3))
        ev.append(e)
    air = (~landed_m) & posctl
    frac = 100.0 * np.mean(centred[air]) if air.any() else np.nan
    if acc_b:
        w = np.array([x[2] for x in acc_b])
        ab = (np.sum([x[0] * x[2] for x in acc_b]) / w.sum(), np.sum([x[1] * x[2] for x in acc_b]) / w.sum())
    else:
        ab = (np.nan, np.nan)
    return {"log": f.rsplit("/", 1)[-1][:-4], "ev": ev, "frac": frac, "acc_b": ab, "sim": sim}


def med(ev, k):
    v = [e[k] for e in ev if k in e and np.isfinite(e[k])]
    return np.median(v) if v else np.nan


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show = "--events" in sys.argv
    print("%-24s %3s %5s | %5s %5s %5s %5s %6s %5s | %6s %6s %6s | %10s" % (
        "log", "n", "cent%", "v rel", "lockS", "vlock", "past", "settle", "hold", "T past", "T hold", "drift", "acc fwd/rt"))
    for f in args:
        r = score(f)
        if r is None:
            print("%-24s (not airborne)" % f)
            continue
        ev = r["ev"]
        nset = sum(1 for e in ev if "settle" in e)
        never = sum(1 for e in ev if "settle" in e and not np.isfinite(e["settle"]))
        print("%-24s %3d %5.0f | %5.2f %5.2f %5.2f %5.2f %5.1f%s %5.3f | %6.3f %6.3f %6.3f | %+.2f/%+.2f" % (
            r["log"][-24:], len(ev), r["frac"], med(ev, "v_rel"), med(ev, "lock_s"), med(ev, "v_lock"), med(ev, "past"),
            med(ev, "settle"), ">" if never * 2 > nset and nset else " ", med(ev, "hold"),
            med(ev, "T_past"), med(ev, "T_hold"), med(ev, "drift"), r["acc_b"][0], r["acc_b"][1]))
        if show:
            for e in ev:
                print("    t %7.1f len %5.1f v_rel %.2f lock %.2f s v_lock %.2f past %.3f settle %s hold %s T_past %s T_hold %s drift %s" % (
                    e["t"], e["len"], e["v_rel"], e.get("lock_s", np.nan), e.get("v_lock", np.nan), e.get("past", np.nan),
                    "%.1f" % e["settle"] if np.isfinite(e.get("settle", np.nan)) else ">",
                    "%.3f" % e["hold"] if "hold" in e else "-", "%.3f" % e["T_past"] if "T_past" in e else "-",
                    "%.3f" % e["T_hold"] if "T_hold" in e else "-", "%.3f" % e["drift"] if "drift" in e else "-"))


if __name__ == "__main__":
    main()
