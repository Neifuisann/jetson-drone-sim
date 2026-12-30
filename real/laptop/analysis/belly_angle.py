#!/usr/bin/env python3
"""Has the belly camera been turned on its mount since the calibration? Answer from the flight logs, no position reference needed.

  python3 real/laptop/analysis/belly_angle.py                      # every belly_vel_*_frames.csv under data_bench/flight_sessions
  python3 real/laptop/analysis/belly_angle.py <..._frames.csv> ...

Tilting the drone moves the picture; the direction of that motion against the gyro is the camera's angle on the drone. The log holds the
velocity made with a calibration, so the picture motion is worked back from it: every log flown before the 9 deg correction of 2026-12-24
was made with --calib-turn 0 (the default here for clocks before that date), later ones with the file as it is.
Output: angle of the camera against real/jetson/belly_calib.json as it is now. One flight is good to about +-4 deg (it needs 25 s of steady
flight above 0.6 m), so look at the median of several. Median over 5 deg: turn Q and Ag in belly_calib.json by that angle
(both, same sign) - pad.py and landing_vision.py use the same file. Written 2026-12-24 (docs/journal/2026-12-22_map-lock-and-vio.md, 29).
"""
import argparse
import glob
import json
import math
import os
import warnings

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TURNED_DEG, TURNED_ON = 9.0, "20261224"     # belly_calib.json was turned by this much on this day
FS = 16.0


def rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def camera_angle(t, v, w, wz, h, nin, ve, Ag, Q, k):
    """Angle (deg) between the gyro matrix that fits this log and Ag, and the seconds used. v = logged belly velocity made with Ag, Q, k."""
    good = (np.isfinite(v).all(1) & np.isfinite(w).all(1) & (h > 0.6) & (h < 2.6) & (nin >= 20) & (np.abs(wz) < math.radians(8)))
    b, a = butter(2, [0.4 / (FS / 2), 5 / (FS / 2)], "band")
    X, Y, i = [], [], 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and good[j] and good[j + 1] and 0 < t[j + 1] - t[j] < 0.25:
            j += 1
        if t[j] - t[i] > 2.5:
            g, s = np.arange(t[i], t[j], 1 / FS), slice(i, j + 1)
            f = lambda x: filtfilt(b, a, np.interp(g, t[s], x))  # noqa: E731
            X.append(np.c_[f(w[s, 0]), f(w[s, 1]), f(ve[s, 0] / h[s]), f(ve[s, 1] / h[s])])
            Y.append(np.c_[f(v[s, 0] / h[s]), f(v[s, 1] / h[s])])
        i = j + 1
    n = sum(len(x) for x in X)
    if n < 25 * FS:
        return None, n / FS
    G = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0].T[:, :2]     # gyro motion the calibration left in
    U, _, Vt = np.linalg.svd((Ag + Q.dot(G) * k).dot(np.linalg.inv(Ag)))
    R = U.dot(Vt)
    return math.degrees(math.atan2(R[1, 0], R[0, 0])), n / FS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="*")
    ap.add_argument("--calib", default=os.path.join(ROOT, "real/jetson/belly_calib.json"))
    ap.add_argument("--calib-turn", type=float, help="deg the log's calibration was turned from the 2026-12-12 one (default: by the log's date)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    c = json.load(open(a.calib))
    files = a.frames or sorted({os.path.basename(f): f for f in glob.glob(
        os.path.join(ROOT, "data_bench/flight_sessions/**/belly_vel_2*_frames.csv"), recursive=True)}.values(), key=os.path.basename)
    out = []
    for f in files:
        day = os.path.basename(f)[10:18]
        d = a.calib_turn if a.calib_turn is not None else (0.0 if day < TURNED_ON else TURNED_DEG)
        Ag, Q = rot(d - TURNED_DEG).dot(np.array(c["Ag"])), rot(d - TURNED_DEG).dot(np.array(c["Q"]))
        try:
            m = np.genfromtxt(f, delimiter=",", names=True, invalid_raise=False)
            e = np.genfromtxt(f.replace("_frames", ""), delimiter=",", names=True, usecols=range(9), invalid_raise=False)
            ok = np.isfinite(e["ekf_f"] + e["ekf_r"])
            if m.size < 400 or ok.sum() < 200:
                continue
        except (OSError, ValueError, IndexError):
            continue
        t = m["t_capture"]
        ve = np.c_[np.interp(t, e["t"][ok], e["ekf_f"][ok]), np.interp(t, e["t"][ok], e["ekf_r"][ok])]
        if np.hypot(*ve.T).max() < 0.4:      # never flew
            continue
        ang, sec = camera_angle(t, np.c_[m["vf"], m["vr"]], np.c_[m["gx"], m["gy"]], m["gz"], m["h"], m["nin"], ve, Ag, Q, float(c["k"]))
        if ang is None:
            continue
        ang += d - TURNED_DEG
        out.append(ang)
        print("%s  %4.0f s  camera %+5.1f deg from belly_calib.json" % (os.path.basename(f)[10:25], sec, ang))
    if out:
        print("median %+.1f deg over %d logs%s" % (np.median(out), len(out), "  <- over 5 deg: turn the calibration" if abs(np.median(out)) > 5 else ""))


if __name__ == "__main__":
    main()
