#!/usr/bin/env python3
"""Identify a PX4 multirotor's plant from a flight log: torque -> angular acceleration, thrust -> accel.

  python3 -W ignore real/laptop/px4_sysid.py <log.ulg>[@t0,t1] [more.ulg ...] [--json out.json]

Why: to build a sim model that flies like the real drone (2026-12-01: the ~3 kg sess144 flight),
compare the same numbers from a real log and a sim log and change the sim model until they agree.
The sim's rate-loop lag and yaw response differed from the real drone on 2026-11-26 (roll lag
~35 vs 46 ms, yaw ~220 vs 86-92 ms), so mass alone is not enough.

Model per body axis (roll, pitch, yaw), fitted by least squares over the airborne time:
    angular acceleration (vehicle_angular_velocity.xyz_derivative, rad/s2)
        = K * lag(torque setpoint, tau) delayed by d  + b
  K    rad/s2 per unit of normalised torque setpoint (effectiveness / inertia; includes how much
       thrust a motor command change makes at this hover point, so it changes with weight)
  tau  first-order lag, s (motor + prop spin-up)
  d    pure delay, s (ESC protocol, filters not common to both sides; grid 0-60 ms)
  b    constant (CG offset, motor mismatch; the rate integrators hold it)
  r2   fraction of the angular-acceleration variance the model explains
  *_iv rows: the same model with K from an instrumental variable (d/dt of the rate setpoint, which
       the pilot and the attitude loop drive). Real logs carry vibration noise on the torque
       setpoint (100 Hz logging aliases it), which biases the plain least-squares K low; IV does
       not have that bias. Trust the _iv K on real logs; on sim logs both should agree.
Vertical: specific force along body -z (vehicle_acceleration) = KT * lag(thrust setpoint) + bT.
KT is the local slope (m/s2 per unit thrust); KT * hover + bT = g. PX4's linear thrust model
(THR_MDL_FAC 0) assumes bT = 0.

Both sides are low-passed at FC_HZ (8 Hz, zero phase) before fitting, so tau/d are only resolved
to a few ms and r2 is for the 0-8 Hz band where the rate loop works.
Both sides go through the same PX4 filters (IMU_GYRO_CUTOFF, IMU_DGYRO_CUTOFF 20 Hz on the
derivative), so their lag is in both fits and cancels in the comparison; absolute tau/d values are
"apparent", not the motor's true constants. Use @t0,t1 to cut a window (e.g. before a crash).
"""
import json
import sys

import numpy as np
from pyulog import ULog

DT = 0.001
FC_HZ = 8.0  # zero-phase low-pass on both sides before the fit
TAUS = np.arange(0.005, 0.1501, 0.0025)
DELAYS = np.arange(0.0, 0.0601, 0.0025)


def lag(u, tau):
    a = DT / (tau + DT)
    y = np.empty_like(u)
    acc = u[0]
    for i in range(len(u)):  # small loop on ~1e5 samples: vectorised via lfilter if scipy exists
        acc += a * (u[i] - acc)
        y[i] = acc
    return y


try:
    from scipy.signal import lfilter

    def lag(u, tau):  # noqa: F811
        a = DT / (tau + DT)
        return lfilter([a], [1, -(1 - a)], u, zi=[u[0] * (1 - a)])[0]
except ImportError:
    pass


def fit_axis(tu, u, ty, y, mask_y, inst=None):
    """u sampled at tu (setpoint, sample-and-hold), y at ty. Returns dict of best fit.

    Both sides are low-passed with the same zero-phase filter (FC_HZ) on a common 1 kHz grid: the
    real torque setpoint carries vibration through the D term, and noise on the input side of a
    least-squares fit biases K low. Zero phase keeps the timing; the same filter on both keeps K."""
    from scipy.signal import butter, filtfilt
    g = np.arange(max(tu[0], ty[0]), min(tu[-1], ty[-1]), DT)
    ug = u[np.clip(np.searchsorted(tu, g, side="right") - 1, 0, len(u) - 1)]
    yg = np.interp(g, ty, y)
    mg = np.interp(g, ty, mask_y.astype(float)) > 0.99
    bf, af = butter(2, FC_HZ / (0.5 / DT))
    yf = filtfilt(bf, af, yg)
    # drop 0.3 s at every window edge (filter start-up) and 0.2 s at the log start
    edge = np.convolve(~mg, np.ones(int(0.6 / DT)), "same") > 0
    ok = mg & ~edge & (g > g[0] + 0.2)
    ok[::1] &= (np.arange(len(g)) % 5 == 0)  # 200 Hz is plenty after an FC_HZ filter
    yv = yf[ok]
    zv = None
    if inst is not None:  # instrument: d/dt of the rate setpoint, same filter
        tz, z = inst
        zg = np.gradient(filtfilt(bf, af, np.interp(g, tz, z)), DT)
        zv = zg[ok] - zg[ok].mean()
    best = None
    for tau in TAUS:
        x = lag(ug, tau)
        for d in DELAYS:
            k = int(round(d / DT))
            xd = np.concatenate([np.full(k, x[0]), x[: len(x) - k]]) if k else x
            xs = filtfilt(bf, af, xd)[ok]
            A = np.vstack([xs, np.ones_like(xs)]).T
            if zv is None:
                coef, res, *_ = np.linalg.lstsq(A, yv, rcond=None)
            else:  # IV: K = <z, y> / <z, x>; input noise uncorrelated with z drops out
                xc = xs - xs.mean()
                Kiv = float(zv @ (yv - yv.mean()) / (zv @ xc))
                coef = (Kiv, float(yv.mean() - Kiv * xs.mean()))
            r = yv - A @ np.asarray(coef)
            sse = float(r @ r)
            if best is None or sse < best[0]:
                best = (sse, tau, d, coef)
    sse, tau, d, (K, b) = best
    r2 = 1 - sse / float(((yv - yv.mean()) ** 2).sum())
    return dict(K=float(K), tau=float(tau), d=float(d), b=float(b), r2=float(r2), n=int(len(yv)))


def analyse(arg):
    path, _, cut = arg.partition("@")
    u = ULog(path, ["vehicle_angular_velocity", "vehicle_torque_setpoint", "vehicle_thrust_setpoint",
                    "vehicle_acceleration", "vehicle_land_detected", "vehicle_rates_setpoint"])
    D = {x.name: x.data for x in u.data_list}
    ld = D["vehicle_land_detected"]
    tl = ld["timestamp"] / 1e6
    land = ld["landed"].astype(bool)

    def airborne(t):
        k = np.clip(np.searchsorted(tl, t, side="right") - 1, 0, len(tl) - 1)
        m = ~land[k]
        # skip 2 s after take-off and 1 s before touch-down
        for i in range(1, len(tl)):
            if land[i - 1] and not land[i]:
                m &= ~((t >= tl[i]) & (t < tl[i] + 2.0))
            if not land[i - 1] and land[i]:
                m &= ~((t > tl[i] - 1.0) & (t <= tl[i]))
        if cut:
            a, b = (float(v) for v in cut.split(","))
            m &= (t >= a) & (t <= b)
        return m

    av = D["vehicle_angular_velocity"]
    ta = av["timestamp_sample"] / 1e6
    ts = D["vehicle_torque_setpoint"]
    tt = ts["timestamp"] / 1e6
    m = airborne(ta)
    out = {}
    rs = D["vehicle_rates_setpoint"]
    trs = rs["timestamp"] / 1e6
    for i, name in enumerate(("roll", "pitch", "yaw")):
        out[name] = fit_axis(tt, ts["xyz[%d]" % i], ta, av["xyz_derivative[%d]" % i], m)
        out[name + "_iv"] = fit_axis(tt, ts["xyz[%d]" % i], ta, av["xyz_derivative[%d]" % i], m,
                                     inst=(trs, rs[name]))
    th = D["vehicle_thrust_setpoint"]
    ac = D["vehicle_acceleration"]
    tac = ac["timestamp_sample"] / 1e6
    out["thrust"] = fit_axis(th["timestamp"] / 1e6, -th["xyz[2]"], tac, -ac["xyz[2]"], airborne(tac))
    w = airborne(th["timestamp"] / 1e6)
    out["thrust"]["hover_mean"] = float(np.mean(-th["xyz[2]"][w]))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    js = None
    if "--json" in sys.argv:
        js = sys.argv[sys.argv.index("--json") + 1]
        args.remove(js)
    allr = {}
    print("%-36s %-8s %9s %6s %5s %7s %5s" % ("log", "axis", "K", "tau ms", "d ms", "b", "r2"))
    for a in args:
        r = analyse(a)
        allr[a] = r
        name = a.rsplit("/", 1)[-1][:36]
        for ax in ("roll", "roll_iv", "pitch", "pitch_iv", "yaw", "yaw_iv", "thrust"):
            f = r[ax]
            print("%-36s %-8s %9.2f %6.1f %5.1f %7.3f %5.2f" % (name, ax, f["K"], f["tau"] * 1000, f["d"] * 1000, f["b"], f["r2"]))
        print("%-36s thrust mean %.3f -> KT*hover+b = %.2f m/s2" % (name, r["thrust"]["hover_mean"],
              r["thrust"]["K"] * r["thrust"]["hover_mean"] + r["thrust"]["b"]))
    if js:
        json.dump(allr, open(js, "w"), indent=1)


if __name__ == "__main__":
    main()
