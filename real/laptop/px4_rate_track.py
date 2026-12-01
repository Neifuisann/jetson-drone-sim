#!/usr/bin/env python3
"""How well a PX4 multirotor's rate and attitude loops follow their setpoints, per log (real or sim).

  python3 -W ignore real/laptop/px4_rate_track.py <log.ulg> [more.ulg ...]

Why: the Kakute drone's rate gains were rescaled for the T810-plate frame on 2026-11-26 (motors
at r ~280 mm instead of 212 mm; real/params/kakuteh7_px4_t810_frame.params). A rate tune that
matches the frame gives the same numbers below as the old tune gave on the old frame; one that is
too soft shows more lag and a lower gain, one that is too hard shows overshoot and ringing.
Works on any log with vehicle_rates_setpoint, vehicle_angular_velocity, vehicle_attitude(_setpoint)
and actuator_motors; best from scripts/rate_step_test.py (Altitude-mode doublets).

Per axis (roll, pitch, yaw), in the air:
- lag:   cross-correlation lag of the measured rate behind the rate setpoint, ms.
- gain:  least-squares gain of the measured rate on the lagged setpoint (1.0 = follows it fully).
- err:   rms rate error / rms rate setpoint (0 = perfect).
Per Altitude-mode doublet (roll/pitch stick > 0.3; stick sets the tilt):
- rise:  time from the stick edge to 90 % of the commanded tilt, ms (median over doublets).
- over:  tilt overshoot past the command in the 0.4 s step, % of the step (median).
- ring:  rms tilt error in the 1.5 s after the stick is centred, deg (median; ringing / slow settle).
Yaw doublets use the yaw rate in place of the tilt.
Hover (Position mode, sticks centred): motor command noise (std of each motor minus its 0.2 s
running mean, mean over motors) and gyro rms; D-term and vibration noise show up here.
"""
import sys

import numpy as np
from pyulog import ULog

DT = 0.002  # s, analysis grid


def euler(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def run_mean(x, n):
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def analyse(path):
    u = ULog(path)
    D = {(x.name, x.multi_id): x.data for x in u.data_list}
    t = lambda d: d["timestamp"] / 1e6
    av = D[("vehicle_angular_velocity", 0)]
    rs = D[("vehicle_rates_setpoint", 0)]
    g = np.arange(max(t(av)[0], t(rs)[0]), min(t(av)[-1], t(rs)[-1]), DT)
    I = lambda d, k: np.interp(g, t(d), d[k].astype(float))
    Ist = lambda d, k: d[k][np.clip(np.searchsorted(t(d), g, side="right") - 1, 0, len(d[k]) - 1)]
    ld = D[("vehicle_land_detected", 0)]
    st = D[("vehicle_status", 0)]
    air = Ist(ld, "landed") < 0.5
    nav = Ist(st, "nav_state")
    mcs = D[("manual_control_setpoint", 0)]
    # sample-and-hold: interpolating would pass through 0 between the +A and -A halves
    sticks = {0: Ist(mcs, "roll"), 1: Ist(mcs, "pitch"), 2: Ist(mcs, "yaw")}
    meas = [I(av, "xyz[%d]" % i) for i in range(3)]
    sp = [I(rs, k) for k in ("roll", "pitch", "yaw")]
    att = D[("vehicle_attitude", 0)]
    ats = D[("vehicle_attitude_setpoint", 0)]
    ang = euler([I(att, "q[%d]" % i) for i in range(4)])
    angsp = euler([I(ats, "q_d[%d]" % i) for i in range(4)])
    res = {}
    for ax, name in enumerate(("roll", "pitch", "yaw")):
        m = air
        s, y = sp[ax][m], meas[ax][m]
        best, lag = -1, 0
        for k in range(0, int(0.40 / DT)):  # yaw lags ~150-250 ms (MC_YAW_TQ_CUTOFF 2 Hz)
            c = np.corrcoef(s[: len(s) - k], y[k:])[0, 1]
            if c > best:
                best, lag = c, k
        sl, yl = s[: len(s) - lag], y[lag:]
        gain = float(np.dot(sl, yl) / np.dot(sl, sl))
        err = float(np.sqrt(np.mean((y - s) ** 2)) / np.sqrt(np.mean(s ** 2)))
        res[name] = dict(lag=lag * DT * 1000, gain=gain, err=err)
        # doublets: Altitude mode (nav_state 1), stick on this axis > 0.3
        st_ax = sticks[ax]
        on = air & (nav == 1) & (np.abs(st_ax) > 0.3)
        edges = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        rises, overs, rings = [], [], []
        for e in edges:
            if ax < 2:
                y_ = ang[ax]
                cmd = angsp[ax]
            else:
                y_ = meas[2]
                cmd = sp[2]
            n_step = int(0.38 / DT)
            if e + int(2.4 / DT) >= len(g):
                continue
            base = y_[e - int(0.05 / DT): e].mean()
            target = np.median(cmd[e + int(0.1 / DT): e + n_step]) - base
            if abs(target) < 1e-3:
                continue
            resp = (y_[e: e + n_step] - base) / target
            hit = np.flatnonzero(resp >= 0.9)
            rises.append(hit[0] * DT * 1000 if len(hit) else np.nan)
            overs.append(max(0.0, resp.max() - 1.0) * 100)
            # after the stick is centred: end of the second (opposite) phase
            c0 = e + int(0.8 / DT)
            c0 += int(0.1 / DT)  # let the command settle
            seg = y_[c0: c0 + int(1.4 / DT)] - cmd[c0: c0 + int(1.4 / DT)]
            rings.append(np.degrees(np.sqrt(np.mean(seg ** 2))))
        res[name].update(n=len(rises), rise=np.nanmedian(rises) if rises else np.nan,
                         over=np.median(overs) if overs else np.nan,
                         ring=np.median(rings) if rings else np.nan,
                         rise_all=rises, over_all=overs)
    # hover noise: Position mode (nav_state 2), sticks centred, in the air
    am = D[("actuator_motors", 0)]
    quiet = air & (nav == 2) & (np.abs(sticks[0]) < 0.05) & (np.abs(sticks[1]) < 0.05) & (np.abs(sticks[2]) < 0.05)
    noise = []
    for i in range(4):
        c = I(am, "control[%d]" % i)
        hp = c - run_mean(c, int(0.2 / DT))
        noise.append(np.std(hp[quiet]))
    gyro = [np.sqrt(np.mean(meas[i][quiet] ** 2)) for i in range(3)]
    res["hover"] = dict(motor_noise=float(np.mean(noise)), gyro=gyro, secs=quiet.sum() * DT)
    return res


def main():
    print("%-28s %-5s %6s %5s %5s | %3s %6s %6s %6s" % ("log", "axis", "lag ms", "gain", "err", "n", "rise", "over%", "ring"))
    for p in sys.argv[1:]:
        r = analyse(p)
        name = p.rsplit("/", 1)[-1]
        for ax in ("roll", "pitch", "yaw"):
            a = r[ax]
            ring_unit = "deg" if ax != "yaw" else "deg/s"
            print("%-28s %-5s %6.0f %5.2f %5.2f | %3d %6.0f %6.1f %6.2f %s" % (
                name, ax, a["lag"], a["gain"], a["err"], a["n"], a["rise"], a["over"],
                a["ring"] if ax != "yaw" else a["ring"], ring_unit))
        h = r["hover"]
        print("%-28s hover: motor noise %.4f, gyro rms %.3f / %.3f / %.3f rad/s over %.0f s" % (
            name, h["motor_noise"], *h["gyro"], h["secs"]))


if __name__ == "__main__":
    main()
