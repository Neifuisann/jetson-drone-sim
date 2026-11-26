#!/usr/bin/env python3
"""How fast a PX4 Position-mode drone answers the roll/pitch stick, per log (real or sim).

  python3 -W ignore real/laptop/px4_stick_response.py <log.ulg> [more.ulg ...]

Why: after sess117 (2026-11-26) the pilot found the Kakute drone hard to control. Its attitude
and velocity loops were fast (20 ms, 0.05-0.10 s), but the velocity setpoint lagged the stick by
0.40-0.45 s and the drone coasted 0.1-0.5 m after the stick was released. That lag comes from the
setpoint shaping (MPC_POS_MODE 4: MPC_ACC_HOR, MPC_JERK_MAX), so A/B tests of those params need
these numbers (docs/kakute-h7-improvements.md, item 7).

Per log, over POSCTL in the air, with the velocity turned into the body frame (yaw only):
- sp lag / vel lag: cross-correlation lag, stick -> velocity setpoint and stick -> velocity, in s.
- Per stick move (|stick| > 0.3 for > 0.5 s, then < 0.05): time from the stick to 0.1 and 0.3 m/s
  along the stick, the speed at release, and after release the time to < 0.1 m/s, the distance
  coasted, and the pull-back: the largest speed against the move's direction in the 3 s after it
  stopped (the 0.7 Hz wobble of Flight 1 showed up here).
- Medians over the moves, tilt p95 / max, and the spread (p2-p98) of the range reading while the
  throttle was inside MAN_DEADZONE (height side effect of harder moves).
"""
import sys

import numpy as np
from pyulog import ULog


def analyse(path):
    u = ULog(path)
    D = {(x.name, x.multi_id): x.data for x in u.data_list}
    t = lambda d: d['timestamp'] / 1e6
    lp = D[('vehicle_local_position', 0)]
    g = np.arange(t(lp)[0], t(lp)[-1], 0.02)
    I = lambda d, k: np.interp(g, t(d), d[k].astype(float))
    mcs = D[('manual_control_setpoint', 0)]
    st = D[('vehicle_status', 0)]
    ld = D[('vehicle_land_detected', 0)]
    att = D[('vehicle_attitude', 0)]
    ts = D[('trajectory_setpoint', 0)]
    ds = D.get(('distance_sensor', 0))
    ok = (I(ld, 'landed') < 0.5) & (np.round(I(st, 'nav_state')) == 2)
    sp_, sr = I(mcs, 'pitch'), I(mcs, 'roll')
    thr = I(mcs, 'throttle')
    q = [I(att, 'q[%d]' % k) for k in range(4)]
    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
    c, s = np.cos(yaw), np.sin(yaw)
    body = lambda n, e: (c * n + s * e, -s * n + c * e)
    vf, vr = body(I(lp, 'vx'), I(lp, 'vy'))
    svx, svy = I(ts, 'velocity[0]'), I(ts, 'velocity[1]')
    good = np.isfinite(svx) & np.isfinite(svy)
    sf, sr2 = body(np.nan_to_num(svx), np.nan_to_num(svy))

    def lag(a, b, m):
        a = a[m] - a[m].mean(); b = b[m] - b[m].mean()
        L = range(0, 75)
        return 0.02 * max(L, key=lambda k: np.dot(a[:len(a) - k], b[k:]))

    m = ok & good
    sp_lag = np.mean([lag(sp_, sf, m), lag(sr, sr2, m)])
    v_lag = np.mean([lag(sp_, vf, m), lag(sr, vr, m)])
    mag = np.hypot(sp_, sr)
    moves = []
    i = 0
    n = len(g)
    while i < n:
        if ok[i] and mag[i] > 0.3:
            j = i
            while j + 1 < n and mag[j + 1] > 0.05:
                j += 1
            if (j - i) * 0.02 > 0.5 and j + 150 < n and ok[j:j + 150].all():
                k0 = i
                while k0 > 0 and mag[k0 - 1] > 0.05:
                    k0 -= 1  # stick onset
                d = np.array([sp_[i + 5], sr[i + 5]]); d /= np.linalg.norm(d)
                along = d[0] * vf + d[1] * vr
                speed = np.hypot(vf, vr)

                def first(cond, a, b):
                    w = np.where(cond[a:b])[0]
                    return (w[0] * 0.02) if len(w) else np.nan
                t01 = first(along > 0.1, k0, j + 1)
                t03 = first(along > 0.3, k0, j + 1)
                r = j + 1
                tstop = first(speed < 0.1, r, r + 150)
                e = r + int(tstop / 0.02) if np.isfinite(tstop) else r + 150
                coast = np.sum(np.clip(along[r:e], 0, None)) * 0.02
                pull = max(0.0, -along[e:e + 150].min()) if e + 150 < n else np.nan
                moves.append((t01, t03, along[j], tstop, coast, pull))
            i = j + 1
        else:
            i += 1
    M = np.array(moves) if moves else np.full((1, 6), np.nan)
    med = np.nanmedian(M, axis=0)
    dz = u.initial_parameters.get('MAN_DEADZONE', 0.14)
    lock = ok & (np.abs(thr) < dz)
    rs = np.nan
    if ds is not None and lock.sum() > 100:
        rr = I(ds, 'current_distance')[lock]
        rs = np.percentile(rr, 98) - np.percentile(rr, 2)
    P = u.initial_parameters
    return dict(name=path.split('/')[-1], n=len(moves), sp_lag=sp_lag, v_lag=v_lag, t01=med[0], t03=med[1],
                vrel=med[2], tstop=med[3], coast=med[4], coast_max=np.nanmax(M[:, 4]), pull=med[5],
                pull_max=np.nanmax(M[:, 5]), tilt95=np.percentile(tilt[ok], 95), tiltmax=tilt[ok].max(),
                rspread=rs, jerk=P.get('MPC_JERK_MAX'), acc=P.get('MPC_ACC_HOR'))


def main():
    print("%-34s %4s %5s | %3s %5s %5s %5s %5s %5s %5s %5s %5s | %5s %5s | %9s %5s" % (
        "log", "jerk", "acc", "n", "spLag", "vLag", "t0.1", "t0.3", "v@rel", "stop", "coast", "max",
        "pull", "max", "tilt95/max", "rngLk"))
    for f in sys.argv[1:]:
        r = analyse(f)
        print("%-34s %4s %5s | %3d %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f | %5.2f %5.2f | %4.1f/%4.1f %5.2f" % (
            r['name'][-34:], r['jerk'], r['acc'], r['n'], r['sp_lag'], r['v_lag'], r['t01'], r['t03'], r['vrel'],
            r['tstop'], r['coast'], r['coast_max'], r['pull'], r['pull_max'], r['tilt95'], r['tiltmax'], r['rspread']))
    print("lags/times in s, speeds m/s, coast m, tilt deg, rngLk = range p2-p98 spread with throttle in band (m)")


if __name__ == "__main__":
    main()
