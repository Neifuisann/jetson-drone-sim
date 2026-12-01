#!/usr/bin/env python3
"""How the drone rides out a sideways push in Position mode (hand pull or sim wrench), from logs.

  python3 -W ignore real/laptop/px4_push_response.py <log.ulg> [more.ulg ...]

Why: the hand pulls of sess140 log101 (2026-11-28) came back in 2.3-2.7 s and then ran 0.30-0.42 m
past the lock point. This scores real logs and scripts/kakute_push_test.py sim logs the same way,
so a gain change can be judged in the sim first.

Pulls are found from the accelerometer, not from the test script: thrust only acts along body z,
so with the sticks centred the body-horizontal specific force (sensor_combined x/y, 100 ms means,
rotated by yaw) is the outside force per kg (plus a little rotor drag, ~0.2 m/s2 at 0.5 m/s). A
pull = that force above 0.9 m/s2 for at least 0.3 s, gaps under 0.3 s merged, all sticks within
0.05 from 1 s before to the end. Reference = the locked position setpoint at the start (where
PX4 wants to be), or the position before the pull if no setpoint is locked.

Per pull, against the reference: peak force, impulse per kg, max displacement, time from the
pull's end to back within 0.15 m, overshoot (how far it ran past the reference along the pull's
line after the peak), settle time (from the pull's end until it stays within 0.10 m; '>' = never
within the window), max tilt. The window ends at the next pull, 12 s after the end, or at the
first stick input. 'ekf' columns use vehicle_local_position; 'true' columns use the sim's
vehicle_local_position_groundtruth when the log has it (the real drone has no ground truth).
"""
import sys

import numpy as np
from pyulog import ULog

F_MIN, T_MIN, GAP, STICK = 0.9, 0.3, 0.3, 0.05
WIN = 12.0


def load(path):
    u = ULog(path)
    D = {}
    for x in u.data_list:
        D.setdefault((x.name, x.multi_id), x.data)
    return u, D


def pulls(D):
    sc = D[('sensor_combined', 0)]
    tc = sc['timestamp'] / 1e6
    at = D[('vehicle_attitude', 0)]
    ta = at['timestamp'] / 1e6
    q = np.array([np.interp(tc, ta, at['q[%d]' % i]) for i in range(4)])
    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    fx, fy = sc['accelerometer_m_s2[0]'], sc['accelerometer_m_s2[1]']
    fn = np.cos(yaw) * fx - np.sin(yaw) * fy
    fe = np.sin(yaw) * fx + np.cos(yaw) * fy
    # 100 ms bins
    t0, t1 = tc[0], tc[-1]
    edges = np.arange(t0, t1, 0.1)
    idx = np.digitize(tc, edges) - 1
    cnt = np.bincount(idx, minlength=len(edges))
    ok = cnt > 0
    bn = np.bincount(idx, fn, minlength=len(edges))[ok] / cnt[ok]
    be = np.bincount(idx, fe, minlength=len(edges))[ok] / cnt[ok]
    bt = edges[ok] + 0.05
    mag = np.hypot(bn, be)
    land = D[('vehicle_land_detected', 0)]
    air = np.interp(bt, land['timestamp'] / 1e6, (~land['landed'].astype(bool)).astype(float)) > 0.5
    ms = D[('manual_control_setpoint', 0)]
    tm = ms['timestamp'] / 1e6
    st = np.max(np.abs(np.vstack([ms['roll'], ms['pitch'], ms['yaw']])), axis=0)
    rp = np.max(np.abs(np.vstack([ms['roll'], ms['pitch']])), axis=0)  # yaw keeps the xy lock
    segs = []
    on = (mag > F_MIN) & air
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if segs and bt[i] - segs[-1][1] < GAP:
                segs[-1][1] = bt[j - 1] + 0.05
            else:
                segs.append([bt[i] - 0.05, bt[j - 1] + 0.05])
            i = j
        else:
            i += 1
    out = []
    for a, b in segs:
        if b - a < T_MIN:
            continue
        k = (tm >= a - 1.0) & (tm <= b)
        if k.any() and st[k].max() > STICK:
            continue
        s = (bt >= a) & (bt <= b)
        out.append(dict(a=a, b=b, peak=mag[s].max(),
                        imp=np.hypot(bn[s].sum() * 0.1, be[s].sum() * 0.1)))
    return out, (tm, rp, st)


def tilt_deg(D):
    at = D[('vehicle_attitude', 0)]
    q = [at['q[%d]' % i] for i in range(4)]
    return at['timestamp'] / 1e6, np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))


def quiet(D, ev, tm, st_all):
    """Hands-off hover away from pulls: all sticks < 0.05 for 2 s, in the air, not within 1 s
    before or 8 s after a pull. Returns seconds, tilt std (deg, about its mean), EKF horizontal
    speed rms, true speed rms (sim) - the cost of a stiffer loop (it turns flow noise into tilt)."""
    at = D[('vehicle_attitude', 0)]
    ta = at['timestamp'] / 1e6
    q = [at['q[%d]' % i] for i in range(4)]
    roll = np.degrees(np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1)))
    land = D[('vehicle_land_detected', 0)]
    air = np.interp(ta, land['timestamp'] / 1e6, (~land['landed'].astype(bool)).astype(float)) > 0.5
    busy = st_all > STICK
    last_busy = np.maximum.accumulate(np.where(busy, tm, -np.inf))
    since = ta - np.interp(ta, tm, last_busy)
    ok = air & (since > 2.0) & (np.interp(ta, tm, busy.astype(float)) < 0.5)
    for e in ev:
        ok &= ~((ta > e['a'] - 1.0) & (ta < e['b'] + 8.0))
    if ok.sum() < 50:
        return None
    dt = np.median(np.diff(ta))
    lp = D[('vehicle_local_position', 0)]
    tp = lp['timestamp'] / 1e6
    okp = np.interp(tp, ta, ok.astype(float)) > 0.99
    v = np.sqrt(np.mean(lp['vx'][okp] ** 2 + lp['vy'][okp] ** 2))
    vt = float('nan')
    gt = D.get(('vehicle_local_position_groundtruth', 0))
    if gt is not None:
        tg = gt['timestamp'] / 1e6
        okg = np.interp(tg, ta, ok.astype(float)) > 0.99
        vt = np.sqrt(np.mean(gt['vx'][okg] ** 2 + gt['vy'][okg] ** 2))
    return ok.sum() * dt, np.std(roll[ok]), np.std(pitch[ok]), v, vt


def score(tp, X, Y, ref, a, b, wend):
    k = (tp >= a) & (tp <= wend)
    if k.sum() < 5:
        return None
    t = tp[k]
    dx, dy = X[k] - ref[0], Y[k] - ref[1]
    d = np.hypot(dx, dy)
    ip = int(np.argmax(d))
    u = np.array([dx[ip], dy[ip]]) / max(d[ip], 1e-6)
    after = slice(ip, None)
    s = dx[after] * u[0] + dy[after] * u[1]
    over = max(0.0, -s.min())
    back = t[after][d[after] < 0.15]
    t_back = back[0] - b if len(back) else float('nan')
    out = np.where((d > 0.10) & (t > b))[0]
    if len(out) == 0:
        settle = 0.0
        never = False
    else:
        last = out[-1]
        settle = t[last] - b
        never = last == len(t) - 1
    return dict(dmax=d[ip], t_back=t_back, over=over, settle=settle, never=never)


def main():
    rows = []
    quiets = []
    for path in sys.argv[1:]:
        u, D = load(path)
        name = path.rsplit('/', 1)[-1]
        ev, (tm, st, st_all) = pulls(D)
        lp = D[('vehicle_local_position', 0)]
        tp = lp['timestamp'] / 1e6
        gt = D.get(('vehicle_local_position_groundtruth', 0))
        sp = D.get(('vehicle_local_position_setpoint', 0))
        ta, tilt = tilt_deg(D)
        t00 = u.start_timestamp / 1e6
        qh = quiet(D, ev, tm, st_all)
        print("== %s: %d pulls" % (name, len(ev)))
        if qh:
            print("   hands-off hover %.0f s: tilt std roll %.2f pitch %.2f deg, speed rms ekf %.3f true %.3f m/s" % qh)
            quiets.append(qh)
        print("   t[s]   dur  peak  imp |  ekf: dmax  back  over  settle |  true: dmax  back  over  settle | tilt")
        for n, e in enumerate(ev):
            a, b = e['a'], e['b']
            nxt = ev[n + 1]['a'] if n + 1 < len(ev) else np.inf
            moved = tm[(tm > b) & (st > STICK)]
            wend = min(nxt, b + WIN, moved[0] if len(moved) else np.inf)
            i0 = np.searchsorted(tp, a)
            pre = (tp >= a - 0.5) & (tp < a)
            p0 = np.array([lp['x'][pre].mean(), lp['y'][pre].mean()]) if pre.any() else np.array([lp['x'][i0], lp['y'][i0]])
            ref = p0
            if sp is not None:
                j = np.searchsorted(sp['timestamp'] / 1e6, a)
                j = min(j, len(sp['x']) - 1)
                if np.isfinite(sp['x'][j]) and np.isfinite(sp['y'][j]):
                    ref = np.array([sp['x'][j], sp['y'][j]])
            r_ekf = score(tp, lp['x'], lp['y'], ref, a, b, wend)
            r_gt = None
            if gt is not None:
                tg = gt['timestamp'] / 1e6
                preg = (tg >= a - 0.5) & (tg < a)
                if preg.any():
                    g0 = np.array([gt['x'][preg].mean(), gt['y'][preg].mean()])
                    r_gt = score(tg, gt['x'], gt['y'], g0 + (ref - p0), a, b, wend)
            kt = (ta >= a) & (ta <= wend)
            mt = tilt[kt].max() if kt.any() else float('nan')

            def fmt(r):
                if r is None:
                    return "    -     -     -       - "
                return "%5.2f %5.1f %5.2f %s%6.1f" % (r['dmax'], r['t_back'], r['over'], '>' if r['never'] else ' ', r['settle'])
            print("  %6.1f %4.1f %5.2f %4.2f | %s | %s | %4.1f" % (a - t00, b - a, e['peak'], e['imp'], fmt(r_ekf), fmt(r_gt), mt))
            rows.append((name, e, r_ekf, r_gt, mt))
    if len(rows) > 1:
        def med(key, which):
            v = [r[which][key] for r in rows if r[which] is not None and np.isfinite(r[which][key])]
            return np.median(v) if v else float('nan')
        print("median over %d pulls: ekf dmax %.2f back %.1f over %.2f settle %.1f | true dmax %.2f back %.1f over %.2f settle %.1f" % (
            len(rows), med('dmax', 2), med('t_back', 2), med('over', 2), med('settle', 2),
            med('dmax', 3), med('t_back', 3), med('over', 3), med('settle', 3)))
    if len(quiets) > 1:
        Q = np.array(quiets)
        print("hands-off hover over %d logs (%.0f s): tilt std roll %.2f pitch %.2f deg, speed rms ekf %.3f true %.3f m/s" % (
            len(Q), Q[:, 0].sum(), *np.median(Q[:, 1:], axis=0)))


if __name__ == "__main__":
    main()
