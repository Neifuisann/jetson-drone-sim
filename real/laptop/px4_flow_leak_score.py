#!/usr/bin/env python3
"""How much body rotation is left in PX4's compensated optical flow, and what it costs, per log.

  python3 -W ignore real/laptop/px4_flow_leak_score.py <log.ulg> [more.ulg ...]

Why: the MTF-01P's image lags its own gyro by ~30 ms, so PX4's rotation compensation leaves
~35 % of every body rate in the flow (sess140 log101, 2026-11-28), which the EKF reads as speed.
The patch flow_fc_gyro_delay.patch (SENS_FLOW_GDLY) compensates with the FC gyro moved back by
the image lag instead. This scores a change the same way on every log:

Over the airborne time minus 2 s at each end, from vehicle_optical_flow (what the EKF gets):
- comp = (pixel_flow - delta_angle) / dt, the compensated flow in rad/s (sensor sign convention,
  body frame after SENS_FLOW_ROT).
- leak x / y: least-squares slope of comp on the FC gyro (vehicle_angular_velocity): rad/s of body
  rate left in the flow per rad/s (0 = removed, +1 = not compensated, -1 = removed twice). Real
  log: gyro at the flow's timestamp_sample, as real/laptop/px4_flow_timing.py. Sim log: comp minus
  the true translational flow, against the gyro at the image's time, so motion does not bias it.
- shift x / y (sim): a gyro that is s ms out of time with the image leaves ~s * d(rate)/dt in the
  flow, a term the slope above barely sees (20 ms at 2 Hz is 31 % of the rate, but 90 deg out of
  phase). Fitted with the slope, against the filtered gyro, so it reads less than the true gap:
  stock sim (SIM_OF_GYRO 0) -6 to -8 ms, SENS_FLOW_GDLY 30 -3 to -5 ms, 40 about 0 (2026-11-29).
- Sim logs (vehicle_local_position_groundtruth + vehicle_attitude_groundtruth) also get:
  true translational flow = body velocity at the flow sensor (EKF2_OF_POS_*) / rangefinder
  reading, at timestamp_sample - tau; tau (the image's lag) is fitted per log over 0-80 ms as
  the lag where the raw flow best matches true translation + FC gyro at the same instant;
  err rms = rms of comp minus that (rad/s; rotation leak + flow noise); vxy err = rms of the
  EKF's horizontal velocity minus the truth rotated into the EKF's heading (m/s; before
  2026-11-29 the truth was not rotated, so it read 0.21-0.23 for a true ~0.06); hold = true horizontal speed rms (m/s) and
  position spread (m, rms about the mean) while all sticks are centred, from 1.5 s after the
  sticks centre, segments of 4 s or more.
- innov: rms of the EKF's flow innovation (estimator_aid_src_optical_flow, rad/s) and the share
  of samples it rejected.
"""
import sys

import numpy as np
from pyulog import ULog


def table(u):
    return {(x.name, x.multi_id): x.data for x in u.data_list}


def param(u, name, default=0.0):
    v = u.initial_parameters.get(name, default)
    for _, n, val in u.changed_parameters:
        if n == name:
            v = val
    return v


def quat_rot(q):  # rows of R (body -> NED) for arrays of q = w, x, y, z
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slope(y, x):
    return np.cov(y, x)[0, 1] / np.var(x)


def score(f):
    u = ULog(f)
    D = table(u)
    t = lambda d: d["timestamp"] / 1e6
    I = np.interp
    of = D[("vehicle_optical_flow", 0)]
    ts = of["timestamp_sample"] / 1e6
    dt = of["integration_timespan_us"] / 1e6
    ld = D[("vehicle_land_detected", 0)]
    landed = I(ts, t(ld), ld["landed"].astype(float)) > 0.5
    air_t = ts[~landed]
    if len(air_t) < 100:
        return None
    ok = (~landed) & (ts > air_t[0] + 2) & (ts < air_t[-1] - 2) & (dt > 0)
    av = D[("vehicle_angular_velocity", 0)]
    tav = av["timestamp_sample"] / 1e6
    comp = np.array([(of["pixel_flow[%d]" % a] - of["delta_angle[%d]" % a]) / np.where(dt > 0, dt, 1) for a in (0, 1)])
    out = {"log": f.rsplit("/", 1)[-1][:-4], "gdly": param(u, "SENS_FLOW_GDLY", -1), "ofd": param(u, "EKF2_OF_DELAY"),
           "gsrc": param(u, "EKF2_OF_GYR_SRC")}
    sim = ("vehicle_local_position_groundtruth", 0) in D and ("vehicle_attitude_groundtruth", 0) in D
    trans = np.zeros_like(comp)
    if sim:
        gt = D[("vehicle_local_position_groundtruth", 0)]
        ga = D[("vehicle_attitude_groundtruth", 0)]
        ds = D[("distance_sensor", 0)]
        r_s = np.array([param(u, "EKF2_OF_POS_X"), param(u, "EKF2_OF_POS_Y"), param(u, "EKF2_OF_POS_Z")])

        def trans_at(tq):
            q = np.array([I(tq, t(ga), ga["q[%d]" % k]) for k in range(4)])
            q /= np.linalg.norm(q, axis=0)
            R = quat_rot(q)
            vn = np.array([I(tq, t(gt), gt[k]) for k in ("vx", "vy", "vz")])
            vb = np.einsum("jin,jn->in", R, vn)  # R^T v
            w = np.array([I(tq, tav, av["xyz[%d]" % k]) for k in range(3)])
            vs = vb + np.cross(w.T, r_s).T
            rng = I(tq, t(ds), ds["current_distance"])
            return np.array([-vs[1] / rng, vs[0] / rng])

        # image lag tau: where the raw flow best matches true rotation + translation at the same
        # instant (fitting translation alone would let tau soak up the rotation leak)
        raw = np.array([of["pixel_flow[%d]" % a] / np.where(dt > 0, dt, 1) for a in (0, 1)])
        best = None
        for tau in range(0, 81, 2):
            tq = ts - tau / 1e3
            tr = trans_at(tq)
            w = np.array([I(tq, tav, av["xyz[%d]" % a]) for a in (0, 1)])
            e = np.sqrt(np.mean((raw[:, ok] - w[:, ok] - tr[:, ok]) ** 2))
            if best is None or e < best[0]:
                best = (e, tau, tr, w)
        _, out["tau"], trans, w_img = best
        out["err"] = np.sqrt(np.mean((comp[:, ok] - trans[:, ok]) ** 2))
        lp = D[("vehicle_local_position", 0)]
        m = (t(lp) > air_t[0] + 2) & (t(lp) < air_t[-1] - 2)
        # truth into the EKF's frame: without a compass the EKF's heading starts ~90 deg off Gazebo's,
        # and comparing unrotated velocities read 0.21-0.23 m/s for a true error of ~0.06 (2026-11-29)
        va = D[("vehicle_attitude", 0)]
        yaw = lambda q: np.unwrap(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        tm_ = t(lp)[m]
        dy = I(tm_, t(ga), yaw([ga["q[%d]" % k] for k in range(4)])) - I(tm_, t(va), yaw([va["q[%d]" % k] for k in range(4)]))
        gvx, gvy = I(tm_, t(gt), gt["vx"]), I(tm_, t(gt), gt["vy"])
        tvx, tvy = np.cos(dy) * gvx + np.sin(dy) * gvy, -np.sin(dy) * gvx + np.cos(dy) * gvy
        ev = np.hypot(lp["vx"][m] - tvx, lp["vy"][m] - tvy)
        out["vxy"] = np.sqrt(np.mean(ev ** 2))
        # hands-off hold
        mc = D[("manual_control_setpoint", 0)]
        sticks = np.max(np.abs([mc["roll"], mc["pitch"], mc["yaw"], mc["throttle"]]), axis=0)
        still = sticks < 0.05
        tg = t(gt)
        segs, start = [], None
        for k in range(len(still)):
            if still[k] and start is None:
                start = t(mc)[k]
            if (not still[k] or k == len(still) - 1) and start is not None:
                end = t(mc)[k]
                a, b = max(start + 1.5, air_t[0] + 2), min(end, air_t[-1] - 2)
                if b - a >= 4:
                    segs.append((a, b))
                start = None
        sp, spread, tot = [], [], 0.0
        for a, b in segs:
            mm = (tg >= a) & (tg <= b)
            sp.append(np.hypot(gt["vx"][mm], gt["vy"][mm]))
            spread.append(np.sqrt(np.var(gt["x"][mm]) + np.var(gt["y"][mm])) * (b - a))
            tot += b - a
        out["hold_v"] = np.sqrt(np.mean(np.concatenate(sp) ** 2)) if sp else np.nan
        out["hold_p"] = sum(spread) / tot if tot else np.nan
        out["hold_s"] = tot
    # body rate the leak is measured against: at the image's time in a sim log, else at timestamp_sample
    g0 = w_img if sim else np.array([I(ts, tav, av["xyz[%d]" % a]) for a in (0, 1)])
    resid = comp - trans
    out["leak"] = [slope(resid[a, ok], g0[a, ok]) for a in (0, 1)]
    if sim:
        # a compensation gyro that is s seconds out of time leaves about s * d(rate)/dt in the flow:
        # fit resid = k * rate + s * rate' (rate' by central difference over 10 ms), s in ms
        tq = ts - out["tau"] / 1e3
        out["shift"] = []
        for a in (0, 1):
            wd = (I(tq + 0.005, tav, av["xyz[%d]" % a]) - I(tq - 0.005, tav, av["xyz[%d]" % a])) / 0.01
            A = np.vstack([g0[a, ok], wd[ok], np.ones(ok.sum())]).T
            coef = np.linalg.lstsq(A, resid[a, ok], rcond=None)[0]
            out["shift"].append(1e3 * coef[1])
    ao = D.get(("estimator_aid_src_optical_flow", 0))
    if ao is not None:
        ma = (t(ao) > air_t[0] + 2) & (t(ao) < air_t[-1] - 2) & (ao["fused"] > 0) | ((t(ao) > air_t[0] + 2) & (t(ao) < air_t[-1] - 2) & (ao["innovation_rejected"] > 0))
        inn = np.hypot(ao["innovation[0]"][ma], ao["innovation[1]"][ma])
        out["innov"] = np.sqrt(np.mean(inn ** 2))
        out["rej"] = 100.0 * np.mean(ao["innovation_rejected"][ma] > 0)
    return out


def main():
    print("%-16s %5s %4s %4s | %11s %11s %5s %5s | %6s %5s | %6s %6s %6s %5s" % (
        "log", "GDLY", "OFD", "GSRC", "leak x / y", "shift ms", "err", "tau", "innov", "rej%", "vxy", "hold v", "hold p", "s"))
    for f in sys.argv[1:]:
        r = score(f)
        if r is None:
            print("%-16s (not airborne)" % f)
            continue
        sh = r.get("shift", [np.nan, np.nan])
        print("%-16s %5.0f %4.0f %4d | %5.2f/%5.2f %5.1f/%5.1f %5.3f %3s ms | %6.3f %5.1f | %6.3f %6.3f %6.3f %5.0f" % (
            r["log"], r["gdly"], r["ofd"], r["gsrc"], r["leak"][0], r["leak"][1], sh[0], sh[1], r.get("err", np.nan),
            r.get("tau", "-"), r.get("innov", np.nan), r.get("rej", np.nan), r.get("vxy", np.nan),
            r.get("hold_v", np.nan), r.get("hold_p", np.nan), r.get("hold_s", 0)))


if __name__ == "__main__":
    main()
