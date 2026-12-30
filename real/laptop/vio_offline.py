#!/usr/bin/env python3
"""Run OpenVINS over a recording without ROS timing, and score it against the lidar track.

  source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
  python3 real/laptop/vio_offline.py run <bag> <out.csv> [--set num_pts=300 --set grid_x=8] [--tone-map] [--bin vio_offline]
  python3 real/laptop/vio_offline.py score <truth.npz> <out.csv> [<out.csv> ...]

Why not replay_laptop.sh: that one plays the bag in real time through a threaded node, so a 10 min flight takes 10 min
and two runs differ. Here every frame is used, in order, with one thread: same answer each time, several runs at once,
and the runner (sim/patches/openvins-offline-runner.patch, node vio_offline) writes per frame where features are lost.
It does NOT show what the Nano drops when it is too slow: check ms_time against the 66 ms frame period.
run    settings are the ones vio_bench.sh --px4 flies: estimator_config.yaml with the Kakute IMU file, gravity 9.81,
       histogram NONE, ZUPT only at the start, drone camera calibration. --set changes one value, --tone-map puts
       rs_ir_pub.py's ToneMapper on raw recordings (recordings since 2026-12-04 hold images that already have it).
score  truth from lidar_truth.py (x, y, yaw at 0.5 s). Error of the motion over 1 / 5 / 10 s windows, in the frame of the
       window's start, so it needs no common frame. Medians and 90th percentiles; `fail` = share of truth time without
       VIO, or with it > 1 m wrong over 5 s.
"""
import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for d in ("real/laptop", "real/loopclose", "real/jetson"):
    sys.path.insert(0, os.path.join(ROOT, d))
import lidar_truth as lt  # noqa: E402

CFG = os.path.join(ROOT, "real", "openvins_bench")
L, R, EXP = "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw", "/camera/infra1/exposure"


def make_config(out, sets=(), calib="imucam_kalibr_drone_20261202.yaml", timeshift=None):
    s = open(os.path.join(CFG, "estimator_config.yaml")).read()
    base = ["relative_config_imu=\"imu_kakute_20261204.yaml\"", "gravity_mag=9.81", "histogram_method=\"NONE\"",
            "zupt_only_at_beginning=true"]
    for kv in base + list(sets):
        k, v = kv.split("=", 1)
        s, n = re.subn(r"(?m)^%s:.*$" % re.escape(k), lambda _m: "%s: %s" % (k, v), s)
        if n != 1:
            raise SystemExit("%s: %d lines in estimator_config.yaml" % (k, n))
    open(os.path.join(out, "estimator_config.yaml"), "w").write(s)
    shutil.copy(os.path.join(CFG, "imu_kakute_20261204.yaml"), out)
    c = open(os.path.join(CFG, calib)).read()
    if timeshift is not None:
        c = re.sub(r"(timeshift_cam_imu:).*", lambda m: "%s %.5f" % (m.group(1), timeshift), c)
    open(os.path.join(out, "kalibr_imucam_chain.yaml"), "w").write(c)
    return os.path.join(out, "estimator_config.yaml")


class Cdr:
    """Just enough little-endian CDR for Imu, Image and Vector3Stamped."""

    def __init__(self, b):
        self.b, self.o = b, 4

    def get(self, fmt, size, n=1):
        self.o = 4 + (self.o - 4 + size - 1) // size * size
        v = struct.unpack_from("<%d%s" % (n, fmt), self.b, self.o)
        self.o += n * size
        return v

    def text(self):
        n = self.get("I", 4)[0]
        self.o += n
        return self.b[self.o - n:self.o - 1]

    def stamp(self):
        s, ns = self.get("i", 4)[0], self.get("I", 4)[0]
        self.text()
        return s + ns * 1e-9


def imu_of(b):
    c = Cdr(b)
    t = c.stamp()
    v = c.get("d", 8, 4 + 9 + 3 + 9 + 3)  # orientation, cov, gyro, cov, accel
    return (t,) + v[13:16] + v[25:28]


def image_of(b):
    c = Cdr(b)
    t = c.stamp()
    h, w = c.get("I", 4, 2)
    c.text()
    c.get("B", 1)
    step, n = c.get("I", 4, 2)
    return t, np.frombuffer(b, np.uint8, n, c.o).reshape(h, step)[:, :w]


def untone(im, grey):
    """Undo the log curve rs_ir_pub.py put on recordings from 2026-12-04 (c 8, headroom 16), scaled so that the median
    matches the raw brightness in the exposure topic. Returns the light signal in grey levels above black (float)."""
    s = np.expm1(im.astype(np.float32) / 255.0 * math.log1p(8.0 * 16.0))
    return s * (max(grey - 17.0, 1.0) / max(float(np.median(s)), 1e-3))


def darken(sig, k, rng):
    """The same scene with k times the light. Noise of the D430 at gain 248, measured on frame pairs of
    rec_20261202_111348 / _121922: variance 1 + 0.2 x signal; what the dimmed picture lacks of it is added."""
    var = (1.0 + 0.2 * k * sig) - k * k * (1.0 + 0.2 * sig)
    out = 17.0 + k * sig + np.sqrt(np.maximum(var, 0.0)) * rng.standard_normal(sig.shape, np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def feed(bag, pipe, tone=None, t0=None, t1=None, prep=None, dark=None, toned=False, seed=0):
    """Bag -> runner records. prep(left, right, exposure_us, gain, grey) -> (left, right) replaces the tone mapping."""
    rng = np.random.default_rng(seed)
    left, right, ex = {}, {}, {}
    start = None
    for ts, topic, d in lt.rows(bag, ("/fmu_imu", L, R, EXP)):
        start = ts if start is None else start
        s = (ts - start) * 1e-9
        if t0 is not None and s < t0:
            continue
        if t1 is not None and s > t1:
            break
        if topic == "/fmu_imu":
            pipe.write(b"I" + struct.pack("<7d", *imu_of(d)))
            continue
        if topic == EXP:
            c = Cdr(d)
            t = c.stamp()
            ex[int(round(t * 1e4))] = c.get("d", 8, 3)
            continue
        t, im = image_of(d)
        k = int(round(t * 1e4))
        (left if topic == L else right)[k] = im
        ready = [q for q in left if q in right and (q in ex or (tone is None and prep is None and dark is None) or k - q > 1000)]
        for q in sorted(ready):
            a, b = left[q], right[q]
            e = ex.get(q, (0.0, 0.0, 0.0))
            if dark is not None:
                a, b = (darken(untone(x, e[2]) if toned else np.maximum(x.astype(np.float32) - 17.0, 0.0), dark, rng)
                        for x in (a, b))
            if tone is not None and prep is None:
                h = a.shape[0]
                p50 = float(np.median(a[h // 4:]))  # the ceiling lamps are left out, as in rs_ir_pub.py
                out = tone.process_pair(a, b, tone.lut(p50, e[0], e[1], e[0] > 0))
                a, b = out[0], out[1]
            if prep is not None:
                a, b = prep(a, b, *e)
            pipe.write(b"C" + struct.pack("<dii", q * 1e-4, a.shape[1], a.shape[0]) + np.ascontiguousarray(a).tobytes()
                       + np.ascontiguousarray(b).tobytes())
            for dct in (left, right, ex):
                for old in [z for z in dct if z <= q]:
                    del dct[old]


def run(bag, out, sets=(), tone_map=False, binary="vio_offline", t0=None, t1=None, prep=None, dark=None,
        toned=False, seed=0, timeshift=None, half=False):
    if half:            # what vio_bench.sh flies since 2026-12-30: rs_ir_pub.py halves the pictures, not OpenVINS
        import cv2
        import rs_ir_pub
        prep = lambda a, b, *_e: (cv2.pyrDown(a), cv2.pyrDown(b))      # noqa: E731
        sets = list(sets) + ["downsample_cameras=false"]
    with tempfile.TemporaryDirectory() as td:
        cfg = make_config(td, sets, timeshift=timeshift)
        if half:
            c = os.path.join(td, "kalibr_imucam_chain.yaml")
            s = rs_ir_pub.halve_calib(open(c).read())
            open(c, "w").write(s)
        p = subprocess.Popen([binary, cfg, out], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        tone = None
        if tone_map:
            import rs_ir_pub
            tone = rs_ir_pub.ToneMapper(use_gpu_accel="off", texture_shm_path="")
        try:
            feed(bag, p.stdin, tone, t0, t1, prep, dark, toned, seed)
            p.stdin.close()
        except BrokenPipeError:
            pass
        if p.wait() != 0:
            raise SystemExit("vio_offline ended with code %s" % p.returncode)
    with open(out) as f:
        if sum(1 for _ in zip(range(3), f)) < 3:
            raise SystemExit("%s: no VIO at all. Does the bag hold %s? Most flights are recorded without images" % (bag, L))


def read(path):
    with open(path) as f:
        head = f.readline().strip().split(",")
        a = np.loadtxt(f, delimiter=",", ndmin=2)
    return {k: a[:, i] for i, k in enumerate(head)}


def yaw_of(v):
    """Heading of the body x axis from OpenVINS's JPL q_GtoI (x y z w), which read as Hamilton is q_ItoG."""
    x, y, z, w = v["qx"], v["qy"], v["qz"], v["qw"]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rel(p, i, j):
    d = p[j, :2] - p[i, :2]
    c, s = np.cos(p[i, 2]), np.sin(p[i, 2])
    return np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1])), lt.sl.wrap(p[j, 2] - p[i, 2])


def score(truth, path, horizons=(1.0, 5.0, 10.0)):
    z, v = np.load(truth, allow_pickle=True), read(path)
    t, P, ok = z["t"], z["pose"], z["good"].astype(bool)
    yaw = np.unwrap(yaw_of(v))
    V = np.column_stack([np.interp(t, v["t"], q) for q in (v["x"], v["y"], yaw)])
    near = np.abs(v["t"][np.clip(np.searchsorted(v["t"], t), 0, len(v["t"]) - 1)] - t) < 0.3
    r = {}
    for h in horizons:
        j = np.searchsorted(t, t + h - 0.05)
        i = np.arange(len(t))
        k = (j < len(t)) & ok
        i, j = i[k], j[k]
        k = ok[j] & (np.abs(t[j] - t[i] - h) < 0.3)
        i, j = i[k], j[k]
        have = near[i] & near[j]
        (a, ya), (b, yb) = rel(P, i, j), rel(V, i, j)
        e = np.where(have, np.hypot(*(a - b).T), np.inf)
        r[h] = (np.percentile(e, [50, 90], method="lower"), np.median(np.abs(lt.sl.wrap(ya - yb))[have]) if have.any() else math.nan,
                float(np.mean(e > 1.0)), np.sum(np.hypot(*a.T)))
    air = (v["t"] >= t[0]) & (v["t"] <= t[-1])
    r["v"] = {k: q[air] for k, q in v.items()}
    return r


def show(truth, paths):
    print("%-26s %15s %15s %15s %6s | %5s %5s %6s | %5s %5s %6s" % (
        "run", "1 s p50/p90 m", "5 s", "10 s", "fail", "slam", "msckf", "<5slam", "track", "lost%", "ms p90"))
    for p in paths:
        r = score(truth, p)
        v = r["v"]
        e = ["%.3f / %.3f" % tuple(r[h][0]) for h in (1.0, 5.0, 10.0)]
        n = max(v["klt_in"].sum(), 1)
        print("%-26s %15s %15s %15s %5.1f%% | %5.0f %5.0f %5.1f%% | %5.0f %5.1f %6.1f" % (
            os.path.basename(p)[:-4], e[0], e[1], e[2], 100 * r[5.0][2], np.median(v["slam"]), np.median(v["ms_ok"]),
            100 * np.mean(v["slam"] < 5), np.median(v["klt_in"]) / 2, 100 * (v["klt_lost"].sum() + v["rsc_lost"].sum()) / n,
            np.percentile(v["ms_time"], 90)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("bag")
    q.add_argument("out")
    q.add_argument("--set", action="append", default=[], metavar="key=value")
    q.add_argument("--timeshift", type=float, help="s, camera to IMU time in place of the calibration file's (vio_bench.sh TIMESHIFT)")
    q.add_argument("--tone-map", action="store_true")
    q.add_argument("--from", dest="t0", type=float)
    q.add_argument("--to", dest="t1", type=float)
    q.add_argument("--dark", type=float, help="replay the scene with this share of its light (0.6 = flight #13)")
    q.add_argument("--seed", type=int, default=0, help="noise of --dark; run a few to see the spread")
    q.add_argument("--toned", action="store_true", help="with --dark: the recording already has the log curve (>= 2026-12-04)")
    q.add_argument("--half", action="store_true", help="pictures halved before OpenVINS (/camera/infra1|2/half), not by it")
    q.add_argument("--bin", default="vio_offline")
    q = sub.add_parser("score")
    q.add_argument("truth")
    q.add_argument("csv", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.bag, a.out, a.set, a.tone_map, a.bin, a.t0, a.t1, None, a.dark, a.toned, a.seed, a.timeshift, a.half)
    else:
        show(a.truth, a.csv)


if __name__ == "__main__":
    main()
