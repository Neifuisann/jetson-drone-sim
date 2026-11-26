#!/usr/bin/env python3
"""Fit the training sim's FC model (rl/rlnav/env.py) to a SITL velocity-step flight.

  python3 sim/ap/p2p_test.py --task t4 --sysid --anchors aruco --speed 2 --param WP_ACC=2.5 --tag sysid_s1 --out logs/rl
  python3 rl/fit_fc.py logs/rl/sysid_s1/sysid.csv [--out rl/fc_fit.json] [--plot fit.png]

The flight sends GUIDED velocity-only targets at 15 Hz (steps of 1, 2, 3 m/s along x, y and the
diagonal, then 25 s of random policy-like commands); sysid.csv has the command and the true
velocity. The model (shaped command -> PI velocity loop -> attitude lag, plus a pure delay) is
simulated with the logged commands and its 6 constants fitted by least squares on the true
velocity (Nelder-Mead from ArduPilot's defaults: PSC_NE_VEL_P 2, I 1, WP_ACC 2.5,
PSC_JERK_NE 5). WP_ACC is the flight's; the fit says whether the model's other values hold.
"""
import argparse
import json
import math
import os

import numpy as np

A_LEAN = 9.81 * math.tan(math.radians(30))
NAMES = ["kp", "ki", "tau", "acc", "jerk", "delay"]


def simulate(prm, t, cmd, v0, dts=1.0 / 60):
    kp, ki, tau, acc, jerk, delay = prm
    T = np.arange(t[0], t[-1], dts)
    # command as the FC sees it: the last one sent, delay s late
    k = np.searchsorted(t, T - delay, side="right") - 1
    vc_all = cmd[np.clip(k, 0, len(t) - 1)]
    vs = v0.copy()
    v = v0.copy()
    as_ = np.zeros(2)
    I = np.zeros(2)
    aa = np.zeros(2)
    out = np.zeros((len(T), 2))
    kv = jerk / acc
    for i in range(len(T)):
        vc = vc_all[i]
        a_des = (vc - vs) * kv
        n = np.hypot(*a_des)
        if n > acc:
            a_des *= acc / n
        dj = a_des - as_
        n = np.hypot(*dj)
        if n > jerk * dts:
            dj *= jerk * dts / n
        as_ = as_ + dj
        vs = vs + as_ * dts
        e = vs - v
        I = I + ki * e * dts
        n = np.hypot(*I)
        if n > 3.0:
            I *= 3.0 / n
        a_cmd = as_ + kp * e + I
        n = np.hypot(*a_cmd)
        if n > A_LEAN:
            a_cmd *= A_LEAN / n
        aa = aa + (a_cmd - aa) * dts / tau
        v = v + aa * dts
        out[i] = v
    return T, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fc_fit.json"))
    ap.add_argument("--plot")
    a = ap.parse_args()
    D = np.genfromtxt(a.csv, delimiter=",", names=True)
    t = D["t"]
    cmd = np.stack([D["cmd_x"], D["cmd_y"]], 1)
    vt = np.stack([D["vx"], D["vy"]], 1)
    v0 = vt[0]

    def cost(x):
        prm = np.array(x)
        if np.any(prm[:5] <= 0.01) or prm[5] < 0 or prm[5] > 0.3:
            return 1e9
        T, vm = simulate(prm, t, cmd, v0)
        vi = np.stack([np.interp(t, T, vm[:, 0]), np.interp(t, T, vm[:, 1])], 1)
        return float(np.mean((vi - vt) ** 2))

    from scipy.optimize import minimize
    x0 = np.array([2.0, 1.0, 0.15, 2.5, 5.0, 0.05])
    c0 = cost(x0)
    best = None
    for start in (x0, np.array([1.5, 0.5, 0.25, 2.5, 8.0, 0.1]), np.array([3.0, 1.5, 0.1, 3.0, 4.0, 0.02])):
        r = minimize(cost, start, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-3, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    prm = best.x
    rms0, rms = math.sqrt(c0), math.sqrt(best.fun)
    # how much a simple first-order lag would miss (for the doc)
    res = {k: round(float(v), 4) for k, v in zip(NAMES, prm)}
    res.update({"rms_fit": round(rms, 4), "rms_defaults": round(rms0, 4), "source": a.csv,
                "n_samples": int(len(t)), "duration_s": round(float(t[-1] - t[0]), 1)})
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        T, vm = simulate(prm, t, cmd, v0)
        T0, vd = simulate(x0, t, cmd, v0)
        fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        for i, lab in enumerate("xy"):
            ax[i].plot(t - t[0], cmd[:, i], "k:", lw=1, label="command")
            ax[i].plot(t - t[0], vt[:, i], "b", lw=1.2, label="SITL true")
            ax[i].plot(T - t[0], vm[:, i], "r--", lw=1, label="model, fitted (rms %.3f m/s)" % rms)
            ax[i].plot(T0 - t[0], vd[:, i], "g--", lw=0.8, alpha=0.6, label="model, AP defaults (rms %.3f)" % rms0)
            ax[i].set_ylabel("v%s m/s" % lab)
            ax[i].grid(alpha=0.3)
        ax[0].legend(fontsize=8, ncol=4)
        ax[1].set_xlabel("s")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        print("plot", a.plot)


if __name__ == "__main__":
    main()
