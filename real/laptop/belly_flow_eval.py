#!/usr/bin/env python3
"""Belly-camera optical flow, offline step 1: lens scale from the gyro, then the camera's velocity against the PB04,
the FC's EKF and VIO on the same flight.

  python3 real/laptop/belly_flow_eval.py data_bench/belly/flight_20261212 data_bench/fclog/log142_20000101_071012.ulg \
      --vio /tmp/.../vio142.npy --jetson-off 1796812556.20

Inputs: belly_track.py track (track_*.npz, per-frame floor motion in 150 deg-equidistant units) and the per-segment
FC start times that belly_track.py score printed (--seg-starts, defaults = log142).

1. Lens scale without the FC's velocity: the gyro turns the camera, and a turn of dtheta moves the image centre by
   dtheta in the true model. Image motion is regressed on gyro rate x dt and on the FC velocity / height together in a
   0.3-6 Hz band (the velocity regressor soaks up the translation the tilt causes, so the gyro gain is clean). The gyro
   gain is f_true / f_150deg; the velocity gain divided by it says how the FC's velocity scale compares.
2. Velocity: v_body = Q^T (d - A_gyro w dt) / k x h / dt, k = gyro gain, Q = the camera->body rotation from the fit
   (rotation only; its scale is not used). Compared at 10 Hz after a 2 Hz low-pass with: PX4's PB04 velocity
   (vehicle_optical_flow_vel.vel_body), the EKF velocity in the body frame, and OpenVINS (Jetson bag poseimu,
   differentiated, in its own body frame) where the bag covers the flight. Scale = least-squares slope vs the reference;
   drift = |integrated difference| over 30 s windows (what a position hold would see).
Written 2026-12-12 for log142.
"""
import argparse
import glob
import math
import os

import numpy as np
from scipy.signal import butter, filtfilt

SEG_142 = "13.80,73.78,133.75,193.77,253.77,313.75,373.72,433.70,493.72,553.65"


def body_from_ned(yaw, vn, ve):
    return np.cos(yaw) * vn + np.sin(yaw) * ve, -np.sin(yaw) * vn + np.cos(yaw) * ve


def qyaw(q):
    x, y, z, w = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def lp(x, fs, fc=2.0):
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x)


def stats(name, v, ref, t, mask):
    m = mask & np.isfinite(v).all(1) & np.isfinite(ref).all(1)
    if m.sum() < 50:
        print("  %-26s no overlap" % name)
        return
    # slope v = s ref, refitted without the worst 10 % (VIO resets / jumps would otherwise set it)
    sl = []
    for i in (0, 1):
        x_, y_ = ref[m, i], v[m, i]
        s_ = np.sum(x_ * y_) / np.sum(x_ * x_)
        for _ in range(3):
            r_ = np.abs(y_ - s_ * x_)
            k_ = r_ <= np.percentile(r_, 90)
            s_ = np.sum(x_[k_] * y_[k_]) / np.sum(x_[k_] ** 2)
        sl.append(s_)
    e = np.hypot(*(v[m] - ref[m]).T)
    # 30 s integrated drift on contiguous stretches
    dr = []
    tt = t[m]
    dv = (v[m] - ref[m])
    i = 0
    while i < len(tt):
        j = i
        while j + 1 < len(tt) and tt[j + 1] - tt[j] < 0.2 and tt[j + 1] - tt[i] < 30:
            j += 1
        if tt[j] - tt[i] > 25:
            p = np.cumsum(dv[i:j + 1], 0) * 0.1
            dr.append(np.hypot(*p[-1]))
        i = j + 1
    print("  %-26s scale fwd %.2f right %.2f | error median %.3f p95 %.3f m/s | 30 s drift median %s m (%d windows)"
          % (name, sl[0], sl[1], np.median(e), np.percentile(e, 95),
             ("%.2f" % np.median(dr)) if dr else "-", len(dr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("ulog")
    ap.add_argument("--seg-starts", default=SEG_142)
    ap.add_argument("--vio", default=None, help="npy: header stamp, bag stamp, x, y, z, qx, qy, qz, qw (Jetson clock)")
    ap.add_argument("--jetson-off", type=float, default=1796812556.20)
    a = ap.parse_args()
    from pyulog import ULog
    u = ULog(a.ulog)
    T0 = u.start_timestamp

    def g(n):
        return [d.data for d in u.data_list if d.name == n and d.multi_id == 0][0]
    av = g("vehicle_angular_velocity")
    ta = (av["timestamp_sample"] - T0) / 1e6
    lpos = g("vehicle_local_position")
    tl = (lpos["timestamp"] - T0) / 1e6
    hd = np.unwrap(lpos["heading"])
    ds = g("distance_sensor")
    td = (ds["timestamp"] - T0) / 1e6
    ld = g("vehicle_land_detected")
    tland = (ld["timestamp"] - T0) / 1e6
    air = tland[~ld["landed"].astype(bool)]
    fv = g("vehicle_optical_flow_vel")
    tfv = (fv["timestamp_sample"] - T0) / 1e6

    starts = [float(x) for x in a.seg_starts.split(",")]
    T, Dd, Wd, V, Hh = [], [], [], [], []
    for n, off in enumerate(starts):
        p = os.path.join(a.dir, "track_belly_*_%04d.npz" % n)
        fs = glob.glob(p)
        if not fs:
            continue
        z = np.load(fs[0])
        t = z["t"] + off
        dt = np.gradient(t)
        lag = 0.01
        w = np.stack([np.interp(t + lag, ta, av["xyz[%d]" % i]) * dt for i in (0, 1)], 1)
        wz = np.interp(t + lag, ta, av["xyz[2]"])
        yaw = np.interp(t, tl, hd)
        vf, vr = body_from_ned(yaw, np.interp(t, tl, lpos["vx"]), np.interp(t, tl, lpos["vy"]))
        h = np.interp(t, td, ds["current_distance"])
        T.append(t); Dd.append(np.stack([z["dx"], z["dy"]], 1)); Wd.append(np.concatenate([w, wz[:, None]], 1))
        V.append(np.stack([vf * dt / h, vr * dt / h], 1)); Hh.append(np.stack([h, dt], 1))
    T, Dd, Wd, V, Hh = map(np.concatenate, (T, Dd, Wd, V, Hh))
    ok = np.isfinite(Dd).all(1) & (T > air[0] + 5) & (T < air[-1] - 3)

    # 1. lens scale from the gyro (segment-wise band-pass would be cleaner; gaps are zero-filled and masked)
    b, a_ = butter(2, [0.3 / 15, 6 / 15], "band")
    F = lambda s: filtfilt(b, a_, s)  # noqa: E731
    D0 = np.where(np.isfinite(Dd), Dd, 0)
    m = ok & (np.abs(Wd[:, 2]) < math.radians(5))
    X = np.stack([F(Wd[:, 0]), F(Wd[:, 1]), F(V[:, 0]), F(V[:, 1])], 1)[m]
    Y = np.stack([F(D0[:, 0]), F(D0[:, 1])], 1)[m]
    A = np.linalg.lstsq(X, Y, rcond=None)[0]
    r2 = 1 - np.sum((Y - X @ A) ** 2) / np.sum((Y - Y.mean(0)) ** 2)
    Ag, Bv = A[:2].T, A[2:].T  # image step = Ag w dt + Bv v dt / h
    k = float(np.sqrt(abs(np.linalg.det(Ag))))
    U, S, Vt = np.linalg.svd(Bv)
    Q = U @ Vt
    kv = float(np.sqrt(abs(np.linalg.det(Bv))))
    print("lens: gyro gain %.3f (true focal length / the 150 deg guess) -> horizontal FOV ~%.0f deg equidistant; R2 %.3f"
          % (k, 150 / k, r2))
    print("      FC velocity gain %.3f -> the FC's velocity reads %.2f x what the camera sees once the lens is fixed"
          % (kv, k / kv))
    np.savez(os.path.join(a.dir, "belly_lens_gyro.npz"), k=k, Ag=Ag, Q=Q, kv=kv, r2=r2)

    # 2. belly velocity in the body frame
    trans = Dd - (Ag @ Wd[:, :2].T).T
    vb = (Q.T @ trans.T).T / k * (Hh[:, 0] / Hh[:, 1])[:, None]
    grid = np.arange(air[0] + 5, air[-1] - 3, 0.1)

    def onto(t, v, fs):
        good = np.isfinite(v).all(1)
        out = np.full((len(grid), 2), np.nan)
        if good.sum() < 20:
            return out
        for i in (0, 1):
            x = np.interp(t, t[good], v[good, i])
            x = lp(x, fs)
            out[:, i] = np.interp(grid, t, x, left=np.nan, right=np.nan)
        # blank grid points far from good samples
        idx = np.searchsorted(t[good], grid).clip(1, good.sum() - 1)
        near = np.minimum(np.abs(t[good][idx] - grid), np.abs(t[good][idx - 1] - grid))
        out[near > 0.2] = np.nan
        return out
    o = np.argsort(T)
    belly = onto(T[o], np.where(ok[o, None], vb[o], np.nan), 30.0)
    yawg = np.interp(tl, tl, hd)
    ef, er = body_from_ned(yawg, lpos["vx"], lpos["vy"])
    ekf = onto(tl, np.stack([ef, er], 1), 1 / np.median(np.diff(tl)))
    pb = onto(tfv, np.stack([fv["vel_body[0]"], fv["vel_body[1]"]], 1), 1 / np.median(np.diff(tfv)))
    vio = None
    if a.vio:
        z = np.load(a.vio)
        tv = z[:, 0] - a.jetson_off
        o_ = np.argsort(tv)
        z, tv = z[o_], tv[o_]
        keep = np.concatenate([[True], np.diff(tv) > 1e-3])
        z, tv = z[keep], tv[keep]
        # positions onto the 10 Hz grid, 2 Hz low-pass, then differentiate (stamps jitter: raw differences are noise)
        inside = (grid >= tv[0]) & (grid <= tv[-1])
        gaps = np.interp(grid, tv[1:], np.diff(tv)) > 0.5
        px = lp(np.interp(grid, tv, z[:, 2]), 10.0)
        py = lp(np.interp(grid, tv, z[:, 3]), 10.0)
        vx, vy = np.gradient(px, grid), np.gradient(py, grid)
        # OpenVINS's world frame is its own (gravity-aligned, yaw from start-up, may be mirrored vs NED): fit the 2D
        # rotation/reflection that maps it onto the EKF's NED velocity (Procrustes, one for the run), then use the FC
        # heading for the body frame. Only the frame is fitted, not the scale.
        ekf_n = np.interp(grid, tl, lpos["vx"]); ekf_e = np.interp(grid, tl, lpos["vy"])
        ok_ = inside & ~gaps & np.isfinite(vx)
        Mv = np.stack([vx[ok_], vy[ok_]], 1).T @ np.stack([ekf_n[ok_], ekf_e[ok_]], 1)
        Uu, _, Vv = np.linalg.svd(Mv)
        Rw = (Uu @ Vv).T
        vn_, ve_ = Rw @ np.stack([vx, vy])
        print("OpenVINS world -> NED: %s (det %+.0f)" % (np.round(Rw, 2).tolist(), np.linalg.det(Rw)))
        f_, r_ = body_from_ned(np.interp(grid, tl, hd), vn_, ve_)
        vio = np.stack([f_, r_], 1)
        vio[~inside | gaps] = np.nan
    turning = np.abs(np.interp(grid, ta, av["xyz[2]"])) > math.radians(8)
    # camera nadir lever: in a yaw turn the image centre's floor point circles the rotation centre, which reads as
    # velocity wz x L. Fit v_belly - v_ekf = wz * c per axis over the whole flight and remove it.
    wzg = np.interp(grid, ta, av["xyz[2]"])
    mm = np.isfinite(belly).all(1) & np.isfinite(ekf).all(1)
    lever = [float(np.sum(wzg[mm] * (belly[mm, i] - ekf[mm, i])) / np.sum(wzg[mm] ** 2)) for i in (0, 1)]
    print("lever: v_belly - v_ekf = wz x (%.3f, %.3f) m (fwd, right) -> removed" % tuple(lever))
    belly = belly - wzg[:, None] * np.array(lever)[None, :]
    import json
    calib = {"w": 640, "h": 360, "f150": 320.0 / math.radians(75), "k": k, "Ag": Ag.tolist(), "Q": Q.tolist(),
             "lever_wz": lever, "lag_s": 0.01, "note": "belly_flow_eval.py on %s" % os.path.basename(a.ulog)}
    with open(os.path.join(a.dir, "belly_calib.json"), "w") as fo:
        json.dump(calib, fo, indent=1)
    allm = np.ones(len(grid), bool)
    print("\nvs the FC EKF velocity (whole flight, 2 Hz low-pass, body frame):")
    stats("belly camera", belly, ekf, grid, allm)
    stats("PB04 (PX4 flow velocity)", pb, ekf, grid, allm)
    stats("belly camera, in turns", belly, ekf, grid, turning)
    stats("PB04, in turns", pb, ekf, grid, turning)
    if vio is not None:
        print("\nvs OpenVINS (bag: last %.0f s of the flight):" % (np.isfinite(vio).all(1).sum() * 0.1))
        stats("belly camera", belly, vio, grid, allm)
        stats("PB04", pb, vio, grid, allm)
        stats("FC EKF", ekf, vio, grid, allm)
        stats("belly camera, in turns", belly, vio, grid, turning)
        stats("PB04, in turns", pb, vio, grid, turning)
    print("\nbelly vs PB04 directly:")
    stats("belly camera vs PB04", belly, pb, grid, allm)
    np.savez(os.path.join(a.dir, "belly_flow_eval.npz"), t=grid, belly=belly, ekf=ekf, pb04=pb,
             vio=vio if vio is not None else np.full_like(belly, np.nan))


if __name__ == "__main__":
    main()
