#!/usr/bin/env python3
"""Track the floor in recorded belly-camera video (belly_cam.sh's MJPEG segments) and integrate a floor-fixed
camera position: the real drift of the drone, independent of the FC's estimate (VIO / lidar / PB04).

  python3 real/laptop/belly_track.py track data_bench/belly/flight_20261212 [--fov 150] [--jobs 4]
      -> <dir>/track_<seg>.npz per segment (frame time in the segment, floor-frame x, y, yaw, inliers)
  python3 real/laptop/belly_track.py score data_bench/belly/flight_20261212 data_bench/fclog/log142_20000101_071012.ulg \
      [--spins t0:t1,...]

Why it works without a calibration: each frame pair is fitted with a 2D rigid motion of floor points (RANSAC), and the
camera position in the floor frame is the chain of those motions. Camera tilt is ignored on purpose: an attitude
offset shifts the apparent position by height x tilt (~4 cm at 1.2 m and 2 deg) but does not accumulate, because the
frame-to-frame shifts telescope back when the drone levels again. Points are put on the floor with the FC rangefinder
height (scale) and an equidistant fisheye of --fov degrees across the width (the icSpring's nominal 150 deg).
The scale is checked against the FC's velocity in `score` (printed ratio): a ratio far from 1 means the FOV guess or
the FC velocity is off, and the drift numbers scale with it.
Tracking runs against a keyframe (new keyframe after 0.5 s, 15 deg or < 40 points) to limit random-walk growth.
Legs and the antenna wire in the lower corners move with the drone and are masked out.
Time: segment n starts ~60 n s after the pipeline launch (sidecar belly_<stamp>.txt, Jetson clock); `score` refines
each segment's start by cross-correlating the image yaw rate with the FC yaw rate, so the Jetson clock does not matter.
Written 2026-12-12 for log142 (first flight with MPC_XY_I_HDG 1).
"""
import argparse
import glob
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

W, H = 640, 360  # tracking resolution (half of the 1280x720 recording)


def mask_img():
    m = np.full((H, W), 255, np.uint8)
    # legs + antenna wire in the 1280x720 view, halved (frame grabbed 2026-12-12 on the ground)
    cv2.rectangle(m, (95, 185), (225, 360), 0, -1)     # left leg + bent antenna wire
    cv2.rectangle(m, (470, 205), (640, 360), 0, -1)    # right leg
    cv2.rectangle(m, (0, 0), (640, 4), 0, -1)          # top line artefact
    return m


def rays_xy(pts, fov):
    """image points (N,2) at W x H -> floor coords per unit height (N,2), camera frame (x right, y image-down)."""
    f = (W / 2) / math.radians(fov / 2)
    dx, dy = pts[:, 0] - (W / 2 - 0.5), pts[:, 1] - (H / 2 - 0.5)
    th = np.hypot(dx, dy) / f
    az = np.arctan2(dy, dx)
    t = np.tan(np.minimum(th, math.radians(70)))
    ok = th < math.radians(70)
    return np.stack([t * np.cos(az), t * np.sin(az)], 1), ok


def track_segment_rel(args):
    """Frame-to-frame floor motions (unit-height floor units; score() applies the rangefinder height)."""
    path, fov = args
    cap = cv2.VideoCapture(path)
    mask = mask_img()
    T, DX, DY, DYAW, NIN = [], [], [], [], []
    key_img = key_pts = None
    key_t = 0.0
    prev_cur = np.eye(3)  # keyframe -> previous frame motion
    while True:
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, fr = cap.retrieve()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if key_img is None:
            key_img, key_t, prev_cur = g, t, np.eye(3)
            key_pts = cv2.goodFeaturesToTrack(g, 250, 0.01, 8, mask=mask, blockSize=5)
            T.append(t); DX.append(np.nan); DY.append(np.nan); DYAW.append(np.nan); NIN.append(0)
            continue
        cur, nin = None, 0
        if key_pts is not None and len(key_pts) >= 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(key_img, g, key_pts, None, winSize=(21, 21), maxLevel=4)
            st = st.ravel() == 1
            if st.sum() >= 12:
                a, oka = rays_xy(key_pts[st].reshape(-1, 2), fov)
                b, okb = rays_xy(nxt[st].reshape(-1, 2), fov)
                k = oka & okb
                if k.sum() >= 12:
                    M, inl = cv2.estimateAffinePartial2D(b[k].astype(np.float32), a[k].astype(np.float32),
                                                         method=cv2.RANSAC, ransacReprojThreshold=0.01,
                                                         maxIters=500, confidence=0.99)
                    if M is not None:
                        nin = int(inl.sum())
                        s = math.hypot(M[0, 0], M[1, 0])
                        if nin >= 12 and 0.9 < s < 1.1:
                            cur = np.vstack([np.hstack([M[:, :2] / s, M[:, 2:]]), [0, 0, 1]])
        if cur is None:
            T.append(t); DX.append(np.nan); DY.append(np.nan); DYAW.append(np.nan); NIN.append(0)
            key_img, key_t, prev_cur = g, t, np.eye(3)
            key_pts = cv2.goodFeaturesToTrack(g, 250, 0.01, 8, mask=mask, blockSize=5)
            continue
        step = np.linalg.inv(prev_cur) @ cur  # previous frame -> this frame, in the previous frame's floor coords
        T.append(t); DX.append(step[0, 2]); DY.append(step[1, 2]); DYAW.append(math.atan2(step[1, 0], step[0, 0]))
        NIN.append(nin)
        prev_cur = cur
        if (t - key_t > 0.5) or abs(math.atan2(cur[1, 0], cur[0, 0])) > math.radians(15) or nin < 40:
            key_img, key_t, prev_cur = g, t, np.eye(3)
            key_pts = cv2.goodFeaturesToTrack(g, 250, 0.01, 8, mask=mask, blockSize=5)
    out = os.path.join(os.path.dirname(path), "track_" + os.path.basename(path).replace(".mkv", ".npz"))
    np.savez(out, t=np.array(T), dx=np.array(DX), dy=np.array(DY), dyaw=np.array(DYAW), nin=np.array(NIN), fov=fov)
    return out, len(T), float(np.mean(np.isfinite(DX)))


def cmd_track(a):
    segs = sorted(glob.glob(os.path.join(a.dir, "belly_*_[0-9][0-9][0-9][0-9].mkv")))
    with Pool(a.jobs) as p:
        for out, n, good in p.imap_unordered(track_segment_rel, [(s, a.fov) for s in segs]):
            print("%s: %d frames, tracked %.1f %%" % (os.path.basename(out), n, 100 * good), flush=True)


def cmd_score(a):
    from pyulog import ULog
    u = ULog(a.ulog)
    T0 = u.start_timestamp
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    lp = D["vehicle_local_position"]
    tf = (lp["timestamp"] - T0) / 1e6
    yf = np.unwrap(lp["heading"])
    ds = D["distance_sensor"]
    td = (ds["timestamp"] - T0) / 1e6
    side = sorted(glob.glob(os.path.join(a.dir, "belly_*[0-9].txt")))[0]
    wall = float(open(side).read().split()[1])
    segs = sorted(glob.glob(os.path.join(a.dir, "track_belly_*.npz")))
    # coarse: Jetson clock = FC log time + a.jetson_off (pos_supervisor ekf_yaw vs FC heading); first frame ~0.5 s later
    g = np.arange(tf[0], tf[-1], 1 / 30.0)
    rf = np.gradient(np.interp(g, tf, yf), g)
    allT, allD = [], []
    sign = None
    for s in segs:
        n = int(s[-8:-4])
        z = np.load(s)
        t, dyaw = z["t"], z["dyaw"]
        rv = np.where(np.isfinite(dyaw), dyaw, 0) * 30.0
        t0c = wall - a.jetson_off + 60.0 * n + 0.5
        best = None
        for sg in (1, -1):
            for off in np.arange(t0c - 4, t0c + 4, 1 / 60.0):
                fr = np.interp(t + off, g, rf)
                if np.std(fr) < 1e-3:
                    continue
                c = np.corrcoef(sg * rv, fr)[0, 1]
                if best is None or c > best[2]:
                    best = (off, sg, c)
        if best is None:
            continue
        off, sg, c = best
        sign = sg if sign is None else sign
        print("segment %04d: starts at FC %.2f s (coarse %.2f), yaw-rate corr %.3f, sign %+d, tracked %.0f %%"
              % (n, off, t0c, c, sg, 100 * np.mean(np.isfinite(z["dx"]))))
        allT.append(t + off)
        allD.append(np.stack([z["dx"], z["dy"], sg * z["dyaw"], z["nin"]], 1))
    T = np.concatenate(allT)
    Dm = np.concatenate(allD)
    o = np.argsort(T)
    T, Dm = T[o], Dm[o]
    h = np.interp(T, td, ds["current_distance"]) + a.cam_above_rng
    # chain: position of the camera in a floor-fixed frame (x/y of the first frame), metres
    x = y = 0.0
    yaw = 0.0
    P = np.zeros((len(T), 3))
    for i in range(len(T)):
        dx, dy, dyw, nin = Dm[i]
        if np.isfinite(dx):
            c_, s_ = math.cos(yaw), math.sin(yaw)
            x += h[i] * (c_ * dx - s_ * dy)
            y += h[i] * (s_ * dx + c_ * dy)
            yaw += sign * dyw if sign else dyw
        P[i] = (x, y, yaw)
    np.savez(os.path.join(a.dir, "belly_path.npz"), t=T, x=P[:, 0], y=P[:, 1], yaw=P[:, 2], h=h, nin=Dm[:, 3])
    # scale check against the FC horizontal speed while not spinning
    vx = np.gradient(P[:, 0], T)
    vy = np.gradient(P[:, 1], T)
    sp_b = np.hypot(vx, vy)
    sp_f = np.interp(T, tf, np.hypot(lp["vx"], lp["vy"]))
    rate_f = np.abs(np.interp(T, g, rf))
    k = (rate_f < math.radians(3)) & (sp_f > 0.15) & (h > 0.5)
    if k.sum() > 30:
        print("scale check (moving, not turning, %d frames): belly speed / FC speed median %.2f"
              % (k.sum(), np.median(sp_b[k] / sp_f[k])))
    spins = [tuple(map(float, s.split(":"))) for s in a.spins.split(",")] if a.spins else []
    scale = (1.0 / np.median(sp_b[k] / sp_f[k])) if (a.scale_to_fc and k.sum() > 30) else 1.0
    lens = os.path.join(a.dir, "belly_lens_gyro.npz")
    if not a.scale_to_fc and os.path.exists(lens):
        # lens focal length from the gyro (belly_flow_eval.py): the 150 deg model overstates distances by k
        scale = 1.0 / float(np.load(lens)["k"])
        print("lens scale from the gyro: distances x %.3f" % scale)
    # The camera's nadir is not under the FC's rotation centre (camera mounted off-centre and/or tilted): in a turn
    # in place the camera point circles it and looks like drift. Fit that lever (2 values, one for all spins) so the
    # body point stays fixed within each spin; one constant per spin. Real drift in random directions is not absorbed.
    L = np.zeros(2)
    if spins:
        rows, rhs = [], []
        for kk, (s0, s1) in enumerate(spins):
            m = (T >= s0) & (T <= s1)
            for x_, y_, w_ in zip(P[m][::3, 0], P[m][::3, 1], P[m][::3, 2]):
                r = np.zeros(2 + 2 * len(spins)); r[0], r[1], r[2 + 2 * kk] = math.cos(w_), -math.sin(w_), -1
                rows.append(r); rhs.append(-x_)
                r = np.zeros(2 + 2 * len(spins)); r[0], r[1], r[3 + 2 * kk] = math.sin(w_), math.cos(w_), -1
                rows.append(r); rhs.append(-y_)
        if rows:
            L = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0][:2]
        print("camera nadir offset from the rotation centre: %.2f m (scaled)" % (np.hypot(*L) * scale))
    BX = (P[:, 0] + np.cos(P[:, 2]) * L[0] - np.sin(P[:, 2]) * L[1]) * scale
    BY = (P[:, 1] + np.sin(P[:, 2]) * L[0] + np.cos(P[:, 2]) * L[1]) * scale
    for (s0, s1) in spins:
        m = (T >= s0) & (T <= s1)
        if m.sum() < 10:
            print("spin %.0f-%.0f: no video" % (s0, s1))
            continue
        d = np.hypot(BX[m] - BX[m][0], BY[m] - BY[m][0])
        lost = 100 * np.mean(~np.isfinite(Dm[m][:, 0]))
        # FC estimate for the same window
        mf = (tf >= s0) & (tf <= s1)
        df = np.hypot(lp["x"][mf] - lp["x"][mf][0], lp["y"][mf] - lp["y"][mf][0])
        print("spin %5.0f-%5.0f s: turn %+4.0f deg | belly cam: max %.2f m, end %.2f m (lost %.0f %% frames) | FC: max %.2f m, end %.2f m"
              % (s0, s1, math.degrees(P[m][-1, 2] - P[m][0, 2]), d.max(), d[-1], lost, df.max(), df[-1]))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    t = sp.add_parser("track")
    t.add_argument("dir")
    t.add_argument("--fov", type=float, default=150.0)
    t.add_argument("--jobs", type=int, default=4)
    s = sp.add_parser("score")
    s.add_argument("dir")
    s.add_argument("ulog")
    s.add_argument("--jetson-off", type=float, default=1796812556.20,
                   help="Jetson clock - FC log time (log142: pos_supervisor ekf_yaw vs FC heading, corr 0.993)")
    s.add_argument("--cam-above-rng", type=float, default=0.0, help="camera height above the rangefinder, m")
    s.add_argument("--spins", default="", help="t0:t1,... FC log seconds of turns in place")
    s.add_argument("--scale-to-fc", action="store_true",
                   help="rescale belly distances so their median speed matches the FC's (noisy: reads ~1.35x too small on log142);"
                        " default uses belly_lens_gyro.npz from belly_flow_eval.py when present")
    a = ap.parse_args()
    if a.cmd == "track":
        cmd_track(a)
    elif a.cmd == "score":
        cmd_score(a)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
