#!/usr/bin/env python3
"""How far PX4's height above ground (dist_bottom) strays from the rangefinder, per PX4 log.

  python3 real/laptop/px4_hagl_check.py <log.ulg> [more.ulg ...]

Why: with MPC_ALT_MODE 1 the altitude lock holds dist_bottom, so any error in it moves the drone.
On 2026-11-25 (sess113) dist_bottom ran 0.5 m above the rangefinder and the lock pushed the drone
from 0.84 to 0.37 m (docs/kakute-h7-improvements.md, item 1).

For each log, over the airborne time minus 2 s at each end, on a 20 Hz grid:
- err = dist_bottom - rangefinder * cos(tilt). The rangefinder is the reference because it is
  what the real drone has; over a flat floor it is the true height to within ~1 cm.
- p50 / p95 / max of |err| in m, and the time with |err| > 0.15 m.
- corr: correlation of |d err/dt| with body rate. Positive means rotation drives the error (the
  flow-timing problem); near 0 means something else.
- In a sim log with vehicle_local_position_groundtruth, also |dist_bottom - true height| (p95 /
  max), with the true height offset to the rangefinder's reading on the ground before take-off;
  over the altitude lock (POSCTL, throttle inside MAN_DEADZONE 0.14, from 3 s after entering it;
  kakute_hagl_test.py keeps the throttle centred) the true height's p2-p98 spread and minimum in
  m, and the rms horizontal velocity error of the estimate in m/s over the airborne time.
"""
import sys

import numpy as np
from pyulog import ULog


def table(u):
    return {(x.name, x.multi_id): x.data for x in u.data_list}


def main():
    print("%-34s %6s %6s %6s %6s %8s %6s %s" % ("log", "air s", "p50", "p95", "max", ">0.15 s", "corr", "vs truth: p95/max, height spread, vxy err"))
    for f in sys.argv[1:]:
        u = ULog(f)
        D = table(u)
        t = lambda d: d["timestamp"] / 1e6
        lp = D[("vehicle_local_position", 0)]
        ds = D[("distance_sensor", 0)]
        ld = D[("vehicle_land_detected", 0)]
        av = D[("vehicle_angular_velocity", 0)]
        att = D[("vehicle_attitude", 0)]
        tg = np.arange(t(lp)[0], t(lp)[-1], 0.05)
        air = ~(np.interp(tg, t(ld), ld["landed"].astype(float)) > 0.5)
        k = np.where(air)[0]
        if len(k) < 100:
            print("%-34s not enough airborne time" % f[-34:])
            continue
        air[k[:40]] = False
        air[k[-40:]] = False
        q = [np.interp(tg, t(att), att["q[%d]" % i]) for i in range(4)]
        cos_tilt = np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)
        rng = np.interp(tg, t(ds), ds["current_distance"]) * cos_tilt
        db = np.interp(tg, t(lp), lp["dist_bottom"])
        err = db - rng
        derr = np.gradient(np.convolve(err, np.ones(4) / 4, "same"), tg)
        rate = np.hypot(np.interp(tg, t(av), av["xyz[0]"]), np.interp(tg, t(av), av["xyz[1]"]))
        a = np.abs(err[air])
        corr = np.corrcoef(np.abs(derr[air]), rate[air])[0, 1]
        truth = ""
        gt = D.get(("vehicle_local_position_groundtruth", 0))
        if gt is not None:
            # ground truth z is 0 where the drone spawned (on the floor); add the rangefinder's
            # reading on the ground before take-off so "true" means the same as dist_bottom
            gz_ = -np.interp(tg, t(gt), gt["z"])
            pre = np.where(~air)[0]
            pre = pre[pre < k[0]][-60:] if np.any(pre < k[0]) else pre[:60]
            h = gz_ + np.median(rng[pre] - gz_[pre])
            e2 = np.abs(db - h)[air]
            # what the drone did: spread of the true height (throttle is centred, so the lock
            # should hold it flat) and horizontal velocity error of the estimate
            vx = np.interp(tg, t(lp), lp["vx"]) - np.interp(tg, t(gt), gt["vx"])
            vy = np.interp(tg, t(lp), lp["vy"]) - np.interp(tg, t(gt), gt["vy"])
            # lock: Position mode, throttle stick inside MAN_DEADZONE (0.14), 3 s after entering it
            mcs = D[("manual_control_setpoint", 0)]
            st = D[("vehicle_status", 0)]
            thr = np.interp(tg, t(mcs), mcs["throttle"])
            nav = np.round(np.interp(tg, t(st), st["nav_state"]))
            lock = air & (np.abs(thr) < 0.14) & (nav == 2)
            run = np.zeros(len(tg))
            for i in range(1, len(tg)):
                run[i] = run[i - 1] + 0.05 if lock[i] else 0.0
            lock &= run > 3.0
            hl = h[lock] if lock.any() else np.array([np.nan])
            truth = "%.3f/%.3f  lock %.0f s h p2-p98 %.2f min %.2f  vxy err %.3f" % (
                np.percentile(e2, 95), e2.max(), lock.sum() * 0.05,
                np.percentile(hl, 98) - np.percentile(hl, 2), hl.min(),
                np.sqrt(np.mean(vx[air] ** 2 + vy[air] ** 2)))
        print("%-34s %6.1f %6.3f %6.3f %6.3f %8.1f %+6.2f %s" % (
            f[-34:], air.sum() * 0.05, np.median(a), np.percentile(a, 95), a.max(),
            np.sum(a > 0.15) * 0.05, corr, truth))


if __name__ == "__main__":
    main()
