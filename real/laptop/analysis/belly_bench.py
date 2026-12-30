#!/usr/bin/env python3
"""Belly camera tracker: CPU time against accuracy, on recorded flight video. Compares versions or settings of belly_flow.py's Tracker.

Usage:
  scripts/ros.sh python3 real/laptop/analysis/belly_bench.py --src old=<snapshot dir> --src new=real/jetson [--src new2=real/jetson:scale=1]
      [--dir data_bench/belly/flight_20261212] [--ulog data_bench/fclog/log142_20000101_071012.ulg] [--segs 0,3,5,8] [--fps 15]

  name=dir:key=value,...  gives Tracker(..., key=value); name=dir:auto=1 is AutoTracker, what belly_flow.py runs by default

Per version: ms per frame (one thread, median / 90th percentile), share of frames with a motion, then the body velocity (belly_flow_eval.py's
way: gyro taken out, height from the rangefinder, 2 Hz low-pass) against
  EKF     what PX4 flew on (VIO, lidar and flow sensor together)
  PB04    the flow sensor alone, a second instrument that has nothing to do with this camera
  first   the first --src, sample by sample.
The lens (Ag, Q, k) is fitted once, on the first version, and used for all: that is what happens on the drone, where belly_calib.json stays.
`slope` = speed read by this version over the first one's (least squares, 10 Hz): it has to stay within about 1 % of 1.

The video is 30 fps, the Jetson sees 15: every second frame is used. Frames are cached as grey 640x360 in --cache (200 MB a segment).
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))


def frames(video, out, every):
    """Grey 640x360 frames of one segment as an .npy, and their times."""
    import cv2
    if os.path.exists(out):
        return
    cap = cv2.VideoCapture(video)
    G, T, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            G.append(cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA))
            T.append(cap.get(cv2.CAP_PROP_POS_MSEC) * 1e-3)
        i += 1
    np.save(out + ".t.npy", np.array(T))
    np.save(out, np.array(G, np.uint8))


def track(src, kw, npys):
    """Runs in its own process: one Tracker over the segments."""
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, src)
    sp = importlib.util.spec_from_file_location("belly_flow_x", os.path.join(src, "belly_flow.py"))
    bf = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(bf)
    out = []
    for p in npys:
        G, T = np.load(p, mmap_mode="r"), np.load(p + ".t.npy")
        k = dict(kw)
        for q in [q for q in k if q.isupper()]:        # class constants of AutoTracker
            setattr(bf.AutoTracker, q, k.pop(q))
        tr = (bf.AutoTracker if k.pop("auto", 0) else bf.Tracker)(640, 360, **k)
        R, ms = [], []
        for g, t in zip(G, T):
            g = np.array(g)
            c0 = time.thread_time()
            R.append(tr.step(g, float(t)))
            ms.append((time.thread_time() - c0) * 1e3)
        out.append((T, np.array(R, float), np.array(ms)))
    return out


class Flight:
    def __init__(self, ulog):
        from pyulog import ULog
        from belly_flow_eval import body_from_ned
        u = ULog(ulog)
        T0 = u.start_timestamp

        def g(n):
            return [d.data for d in u.data_list if d.name == n and d.multi_id == 0][0]
        av, lp, ds, ld, fv = (g(n) for n in ("vehicle_angular_velocity", "vehicle_local_position", "distance_sensor", "vehicle_land_detected",
                                             "vehicle_optical_flow_vel"))
        self.ta, self.w = (av["timestamp_sample"] - T0) / 1e6, np.stack([av["xyz[%d]" % i] for i in range(3)], 1)
        self.tl, hd = (lp["timestamp"] - T0) / 1e6, np.unwrap(lp["heading"])
        self.ekf = np.stack(body_from_ned(hd, lp["vx"], lp["vy"]), 1)
        self.td, self.h = (ds["timestamp"] - T0) / 1e6, ds["current_distance"]
        air = ((ld["timestamp"] - T0) / 1e6)[~ld["landed"].astype(bool)]
        self.air = (air[0] + 5, air[-1] - 3)
        self.tf, self.pb = (fv["timestamp_sample"] - T0) / 1e6, np.stack([fv["vel_body[0]"], fv["vel_body[1]"]], 1)


def velocity(fl, segs, starts, lens=None):
    """Body velocity of one version on a 0.1 s grid: (grid, v, lens), with the given lens or its own. belly_flow_eval.py, for 15 fps."""
    from scipy.signal import butter, filtfilt
    T, D, W, V, H, S = [], [], [], [], [], []
    for n, (t, r, _ms) in enumerate(segs):
        t = t + starts[n]
        dt = np.diff(t, prepend=2 * t[0] - t[1])
        # a step is the motion since the last frame: gyro and speed integrated over that time, not sampled
        def over(tx, x):
            c = np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(tx))])
            return (np.interp(t + 0.01, tx, c) - np.interp(np.concatenate([[t[0] - dt[0]], t[:-1]]) + 0.01, tx, c)) / dt
        T.append(t), D.append(r[:, :2]), S.append(np.full(len(t), n))
        W.append(np.stack([over(fl.ta, fl.w[:, i]) for i in range(3)], 1))
        h = np.interp(t, fl.td, fl.h)
        V.append(np.stack([over(fl.tl, fl.ekf[:, i]) * dt / h for i in (0, 1)], 1)), H.append(np.stack([h, dt], 1))
    T, D, W, V, H, S = map(np.concatenate, (T, D, W, V, H, S))
    ok = np.isfinite(D).all(1) & (T > fl.air[0]) & (T < fl.air[1])
    fs = 1.0 / np.median(H[:, 1])
    b, a = butter(2, [0.3 / (fs / 2), min(6 / (fs / 2), 0.95)], "band")
    D0 = np.where(np.isfinite(D), D, 0)
    wdt = W[:, :2] * H[:, 1:]

    def F(x):
        return np.concatenate([filtfilt(b, a, x[S == n]) for n in np.unique(S)])
    m = ok & (np.abs(W[:, 2]) < math.radians(5))
    X = np.stack([F(wdt[:, 0]), F(wdt[:, 1]), F(V[:, 0]), F(V[:, 1])], 1)[m]
    A = np.linalg.lstsq(X, np.stack([F(D0[:, 0]), F(D0[:, 1])], 1)[m], rcond=None)[0]
    Ag, Bv = A[:2].T, A[2:].T
    U, _s, Vt = np.linalg.svd(Bv)
    own = (Ag, U @ Vt, float(np.sqrt(abs(np.linalg.det(Ag)))))
    Ag, Q, k = lens or own
    vb = ((D - wdt @ Ag.T) @ Q) / k * (H[:, 0] / H[:, 1])[:, None]
    grid, out = [], []
    lb, la = butter(2, 2.0 / (fs / 2))
    for n in np.unique(S):
        s = S == n
        good = s & ok
        if good.sum() < 50:
            continue
        gr = np.arange(T[good][0], T[good][-1], 0.1)
        v = np.stack([np.interp(gr, T[s], filtfilt(lb, la, np.interp(T[s], T[good], vb[good, i]))) for i in (0, 1)], 1)
        j = np.searchsorted(T[good], gr).clip(1, good.sum() - 1)
        v[np.minimum(np.abs(T[good][j] - gr), np.abs(T[good][j - 1] - gr)) > 0.2] = np.nan
        grid.append(gr), out.append(v)
    return np.concatenate(grid), np.concatenate(out), own


def smooth(t, v, grid):
    from scipy.signal import butter, filtfilt
    b, a = butter(2, 2.0 / (0.5 / np.median(np.diff(t))))
    return np.stack([np.interp(grid, t, filtfilt(b, a, np.nan_to_num(v[:, i]))) for i in (0, 1)], 1)


def line(v, ref):
    m = np.isfinite(v).all(1) & np.isfinite(ref).all(1)
    e = np.hypot(*(v[m] - ref[m]).T)
    return "%.3f/%.3f" % (np.median(e), np.percentile(e, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", action="append", default=[])
    ap.add_argument("--dir", default=os.path.join(ROOT, "data_bench/belly/flight_20261212"))
    ap.add_argument("--ulog", default=os.path.join(ROOT, "data_bench/fclog/log142_20000101_071012.ulg"))
    ap.add_argument("--seg-starts", default="13.80,73.78,133.75,193.77,253.77,313.75,373.72,433.70,493.72,553.65", help="FC time of each segment (belly_track.py score)")
    ap.add_argument("--segs", default="0,3,5,8")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--backend", default="numpy", help="DRONE_GPU_BACKEND: numpy (no libdrone_gpu_cpu.so) or cpp")
    ap.add_argument("--cache", default="/tmp/belly_bench")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    segs = [int(x) for x in a.segs.split(",")]
    os.makedirs(a.cache, exist_ok=True)
    tag = os.path.basename(os.path.normpath(a.dir))
    npys = ["%s/%s_%02d_%d.npy" % (a.cache, tag, n, a.fps) for n in segs]
    if a.child:
        src, kw, out = json.loads(a.child)
        r = track(src, kw, npys)
        np.savez(out, **{"%s%d" % (k, i): x[j] for i, x in enumerate(r) for j, k in enumerate("trm")})
        return
    for n, p in zip(segs, npys):
        frames(glob.glob(os.path.join(a.dir, "belly_*_%04d.mkv" % n))[0], p, 30 // a.fps)
    fl = Flight(a.ulog)
    starts = [float(a.seg_starts.split(",")[n]) for n in segs]
    print("%-14s %12s %7s %5s %6s | %14s %14s %14s   (m/s, p50/p95)" % ("version", "ms p50/p90", "track%", "nin", "slope", "EKF", "PB04", "first"))
    first = None
    for s in a.src:
        name, src = s.split("=", 1)
        src, _c, kws = src.partition(":")
        kw = {k: json.loads(v) for k, v in (x.split("=") for x in kws.split(",") if x)}
        out = os.path.join(a.cache, "r_%d.npz" % os.getpid())
        subprocess.check_call([sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--child", json.dumps([os.path.abspath(src), kw, out])],
                              env=dict(os.environ, DRONE_GPU_BACKEND=a.backend))
        z = np.load(out)
        os.remove(out)
        r = [tuple(z["%s%d" % (k, i)] for k in "trm") for i in range(len(segs))]
        g, v, own = velocity(fl, r, starts, first and first[2])
        ms = np.concatenate([x[2] for x in r])
        air = np.concatenate([(x[0] + starts[i] > fl.air[0]) & (x[0] + starts[i] < fl.air[1]) for i, x in enumerate(r)])
        R = np.concatenate([x[1] for x in r])[air]
        if first is None:
            first = (g, v, own)
        f = np.stack([np.interp(g, first[0], first[1][:, i]) for i in (0, 1)], 1)
        q = np.isfinite(v).all(1) & np.isfinite(f).all(1)
        k = float((v[q] * f[q]).sum() / (f[q] ** 2).sum())
        print("%-14s %5.2f /%5.2f %6.1f%% %5.0f %6.4f | %14s %14s %14s" % (
            name, np.median(ms), np.percentile(ms, 90), 100 * np.isfinite(R[:, 0]).mean(), np.median(R[:, 3]), k,
            line(v, smooth(fl.tl, fl.ekf, g)), line(v, smooth(fl.tf, fl.pb, g)), line(v, f)), flush=True)


if __name__ == "__main__":
    main()
