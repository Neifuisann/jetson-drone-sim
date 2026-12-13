#!/usr/bin/env python3
"""Belly-camera optical flow, simulated: render the downward 150 deg camera over a floor like the hall's
(white, sparse small black specks, a dark painted arc, a light hotspot), fly a real flight's motion through it,
track the floor with KLT and score the velocity against the motion that was rendered.

  python3 real/laptop/belly_flow_sim.py data_bench/fclog/log140_20000101_070934.ulg 250 300 [out_dir]
      [--rs ms] [--att-bias deg] [--att-noise deg] [--att-lag ms] [--h-err frac] [--tag name] [--no-video]

Error options (2026-12-11, all off by default = the perfect-sensor case):
  --rs 25        rolling shutter: rows read out over 25 ms top to bottom (typical UVC 720p sensor); the tracker
                 does not correct it
  --att-bias 0.5 roll/pitch error held for the whole run (FC attitude vs the real camera axis: mount, EKF bias)
  --att-noise 0.2  white roll/pitch error per frame, deg
  --att-lag 20   tracker uses the attitude this many ms old (USB + DDS latency not compensated)
  --h-err 0.05   tracker height = true x (1 + this), a rangefinder scale error

Why: no belly video was ever saved (2026-12-11), and the question is whether this camera, used as a second
optical flow, would hold a spin in place on that floor better than the PB04. Motion, height (dist_bottom) and
attitude come from the ulog, so the 360 deg turn at 18 deg/s and the real hover jitter are in it.
Camera model: equidistant fisheye, 150 deg across 1280 px (the icSpring's mode), rendered at 640x360 and tracked
at 320x180 (what the Nano could afford). 8 ms exposure blur (3 sub-frames), sensor noise sigma 3, JPEG q 70
(the camera sends MJPEG), the two legs fixed in the lower corners (masked out).
Tracker: up to 150 Shi-Tomasi corners, pyramidal KLT, each point undistorted to a ray, levelled with the FC
attitude and put on the floor at the rangefinder height; a 2D rigid fit (RANSAC) gives the floor shift and
rotation between frames -> velocity in m/s and yaw rate, gated by inliers. Score: vs the rendered motion.
"""
import math
import os
import sys

import cv2
import numpy as np
from pyulog import ULog

RNG = np.random.default_rng(7)
RNG_TRK = np.random.default_rng(11)
TEX_RES = 0.002  # m per texture pixel
TEX_M = 12.0     # floor size, m


def make_floor():
    n = int(TEX_M / TEX_RES)
    tex = np.full((n, n), 205, np.float32)
    # slow light variation + a ceiling-light hotspot
    yy, xx = np.mgrid[0:n:16, 0:n:16].astype(np.float32)
    low = 12 * np.sin(xx / 900) * np.cos(yy / 1300)
    tex += cv2.resize(low, (n, n))
    c = n // 2 + 400
    hot = cv2.resize(np.exp(-(((xx - c) ** 2 + (yy - c) ** 2) / (2 * 350.0 ** 2))) * 45, (n, n))
    tex += hot
    # sparse dirt: ~35 specks per m2, radius 1-4 mm, plus a few faint smudges and scratches
    k = int(35 * TEX_M ** 2)
    for x, y, r, g in zip(RNG.integers(0, n, k), RNG.integers(0, n, k), RNG.integers(1, 3, k), RNG.integers(20, 110, k)):
        cv2.circle(tex, (int(x), int(y)), int(r), float(g), -1)
    for _ in range(int(3 * TEX_M ** 2)):
        x, y = RNG.integers(0, n, 2)
        cv2.ellipse(tex, (int(x), int(y)), (int(RNG.integers(10, 40)), int(RNG.integers(5, 20))), float(RNG.uniform(0, 180)), 0, 360,
                    float(RNG.uniform(160, 190)), -1)
    for _ in range(int(2 * TEX_M ** 2)):
        x, y = RNG.integers(0, n, 2)
        a = RNG.uniform(0, math.pi)
        L = RNG.integers(20, 80)
        cv2.line(tex, (int(x), int(y)), (int(x + L * math.cos(a)), int(y + L * math.sin(a))), 150.0, 1)
    # painted dark arc (court line), 5 cm wide
    cv2.ellipse(tex, (n // 2 - 300, n // 2 + 2200), (2600, 2600), 0, 200, 340, 60.0, int(0.05 / TEX_RES))
    tex = cv2.GaussianBlur(tex, (3, 3), 0.8)
    return np.clip(tex, 0, 255).astype(np.uint8)


class Fisheye:
    """Equidistant fisheye, 150 deg across the width, looking down (+z body = down)."""

    def __init__(self, w, h, fov_deg=150.0):
        self.w, self.h = w, h
        self.f = (w / 2) / math.radians(fov_deg / 2)
        self.cx, self.cy = w / 2 - 0.5, h / 2 - 0.5
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self.rays = self.rays_of(u.ravel().astype(np.float64), v.ravel().astype(np.float64)).reshape(h, w, 3)

    def rays_of(self, u, v):
        dx, dy = u - self.cx, v - self.cy
        r = np.hypot(dx, dy) / self.f
        az = np.arctan2(dy, dx)
        s = np.sin(r)
        # camera: x right (= body right), y down in image (= body backward), z out of lens (= body down)
        return np.stack([s * np.cos(az), s * np.sin(az), np.cos(r)], -1)


def R_body_to_ned(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


# camera axes -> body FRD: cam x right = body y, cam y (image down) = body -x (top of image = forward), cam z = body z
C2B = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)


def floor_points(rays_cam, pose):
    """rays (N,3) camera -> floor (N,2) NED x,y for pose (x, y, h, roll, pitch, yaw)."""
    x, y, h, ro, pi, ya = pose
    d = rays_cam @ (R_body_to_ned(ro, pi, ya) @ C2B).T
    t = h / np.maximum(d[..., 2], 1e-3)
    ok = d[..., 2] > 0.17  # rays more than ~80 deg off vertical hit the floor too far away to trust
    return np.stack([x + t * d[..., 0], y + t * d[..., 1]], -1), ok


def render(tex, cam, pose):
    P, ok = floor_points(cam.rays.reshape(-1, 3), pose)
    n = tex.shape[0]
    mx = (P[:, 1] / TEX_RES + n / 2).astype(np.float32)  # texture col = east
    my = (-P[:, 0] / TEX_RES + n / 2).astype(np.float32)  # texture row = -north
    img = cv2.remap(tex, mx.reshape(cam.h, cam.w), my.reshape(cam.h, cam.w), cv2.INTER_LINEAR, borderValue=120)
    img = img.astype(np.float32)
    img[~ok.reshape(cam.h, cam.w)] = 40
    return img


def render_rs(tex, cam, pose_fn, t, rs_s, bands=8):
    """Rolling shutter: each band of rows is rendered at its own read-out time (top row first)."""
    if rs_s <= 0:
        return render(tex, cam, pose_fn(t))
    img = np.empty((cam.h, cam.w), np.float32)
    rays = cam.rays
    n = tex.shape[0]
    for b in range(bands):
        r0, r1 = b * cam.h // bands, (b + 1) * cam.h // bands
        tb = t + ((r0 + r1) / 2.0 / cam.h - 0.5) * rs_s
        P, ok = floor_points(rays[r0:r1].reshape(-1, 3), pose_fn(tb))
        mx = (P[:, 1] / TEX_RES + n / 2).astype(np.float32).reshape(r1 - r0, cam.w)
        my = (-P[:, 0] / TEX_RES + n / 2).astype(np.float32).reshape(r1 - r0, cam.w)
        band = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderValue=120).astype(np.float32)
        band[~ok.reshape(r1 - r0, cam.w)] = 40
        img[r0:r1] = band
    return img


def leg_mask(w, h):
    m = np.full((h, w), 255, np.uint8)
    for cx in (int(0.22 * w), int(0.8 * w)):
        cv2.rectangle(m, (cx - int(0.08 * w), int(0.62 * h)), (cx + int(0.08 * w), h), 0, -1)
    cv2.rectangle(m, (0, int(0.9 * h)), (w, h), 0, -1)
    return m


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ulg")
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("out", nargs="?", default="data_bench/belly_sim")
    ap.add_argument("--rs", type=float, default=0.0, help="rolling shutter read-out, ms")
    ap.add_argument("--att-bias", type=float, default=0.0, help="deg, fixed roll and pitch error")
    ap.add_argument("--att-noise", type=float, default=0.0, help="deg, white roll/pitch error per frame")
    ap.add_argument("--att-lag", type=float, default=0.0, help="ms, tracker attitude age")
    ap.add_argument("--h-err", type=float, default=0.0, help="height scale error")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    ulg, t0, t1, out = a.ulg, a.t0, a.t1, a.out
    os.makedirs(out, exist_ok=True)
    u = ULog(ulg)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    lp, att = D[('vehicle_local_position', 0)], D[('vehicle_attitude', 0)]
    tl, ta = lp['timestamp'] / 1e6, att['timestamp'] / 1e6
    q0, q1, q2, q3 = [att['q[%d]' % i] for i in range(4)]
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    yaw = np.unwrap(np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3)))

    def pose(t):
        return (np.interp(t, tl, lp['x']), np.interp(t, tl, lp['y']), np.interp(t, tl, lp['dist_bottom']) + 0.04,
                np.interp(t, ta, roll), np.interp(t, ta, pitch), np.interp(t, ta, yaw))

    bias = math.radians(a.att_bias)

    def pose_trk(t):
        """what the tracker believes: lagged, biased, noisy attitude and scaled height"""
        x, y, h, ro, pi, ya = pose(t - a.att_lag / 1e3)
        nz = RNG_TRK.normal(0, math.radians(a.att_noise), 2) if a.att_noise > 0 else (0.0, 0.0)
        return (x, y, pose(t)[2] * (1 + a.h_err), ro + bias + nz[0], pi + bias + nz[1], ya)

    print("making the floor texture ...", flush=True)
    tex = make_floor()
    cam = Fisheye(640, 360)
    trk = Fisheye(320, 180)
    mask = leg_mask(320, 180)
    fps, exp_s = 30.0, 0.008
    ts = np.arange(t0, t1, 1 / fps)
    prev, prev_pts, prev_t = None, None, None
    rows = []
    tag = ("_" + a.tag) if a.tag else ""
    vw = None if a.no_video else cv2.VideoWriter(os.path.join(out, "belly_sim%s.mp4" % tag), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360), False)
    for k, t in enumerate(ts):
        img = sum(render_rs(tex, cam, pose, t - exp_s + exp_s * j / 2, a.rs / 1e3) for j in range(3)) / 3
        img += RNG.normal(0, 3, img.shape)
        mk = leg_mask(640, 360)
        img[mk == 0] = 25
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_GRAYSCALE)
        if vw is not None:
            vw.write(img)
        small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        if prev is not None and prev_pts is not None and len(prev_pts) >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, small, prev_pts, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            p0, p1 = prev_pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
            res = None
            if len(p0) >= 8:
                # both frames placed on the floor with the PREVIOUS pose's height/attitude but no translation and
                # the current attitude: the fit then measures only floor motion in the levelled frame
                pp, pc = pose_trk(prev_t), pose_trk(t)
                f0, ok0 = floor_points(trk.rays_of(p0[:, 0].astype(float), p0[:, 1].astype(float)), (0, 0, pp[2], pp[3], pp[4], pp[5]))
                f1, ok1 = floor_points(trk.rays_of(p1[:, 0].astype(float), p1[:, 1].astype(float)), (0, 0, pc[2], pc[3], pc[4], pc[5]))
                ok = ok0 & ok1
                if ok.sum() >= 8:
                    M, inl = cv2.estimateAffinePartial2D(f1[ok].astype(np.float32), f0[ok].astype(np.float32),
                                                         method=cv2.RANSAC, ransacReprojThreshold=0.01)
                    if M is not None and inl is not None and inl.sum() >= 8:
                        dt = t - prev_t
                        # floor point F: f0 = F - p_prev, f1 = F - p_now, so f0 = f1 + (p_now - p_prev)
                        v_est = M[:, 2] / dt
                        v_true = np.array([(pose(t)[0] - pose(prev_t)[0]) / dt, (pose(t)[1] - pose(prev_t)[1]) / dt])
                        res = (t, v_est[0], v_est[1], v_true[0], v_true[1], int(inl.sum()), len(p0),
                               np.degrees(math.atan2(M[1, 0], M[0, 0])) / dt, np.degrees(pc[5] - pp[5]) / dt)  # [7] = leftover turn (should be ~0)
            if res is not None:
                rows.append(res)
        # re-detect when few points survive (keeps 150 spread over the masked image)
        if prev_pts is None or len(rows) == 0 or k % 5 == 0 or (rows and rows[-1][0] != t) or True:
            pts = cv2.goodFeaturesToTrack(small, 150, 0.01, 7, mask=mask, blockSize=5)
        prev, prev_pts, prev_t = small, pts, t
        if k % 150 == 0:
            print("  frame %d/%d, tracked %s" % (k, len(ts), rows[-1][5:7] if rows else "-"), flush=True)
    if vw is not None:
        vw.release()
    R = np.array(rows)
    np.save(os.path.join(out, "belly_flow%s.npy" % tag), R)
    print("errors: rs %.0f ms, att bias %.2f deg, att noise %.2f deg, att lag %.0f ms, height %+.0f %%" % (
        a.rs, a.att_bias, a.att_noise, a.att_lag, 100 * a.h_err))
    ev = np.hypot(R[:, 1] - R[:, 3], R[:, 2] - R[:, 4])
    sp = np.hypot(R[:, 3], R[:, 4])
    spin = np.abs(R[:, 8]) > 5
    print("\nframes with a fit: %d of %d (inliers median %d of %d tracked)" % (len(R), len(ts) - 1, np.median(R[:, 5]), np.median(R[:, 6])))
    print("velocity error per frame: median %.3f p95 %.3f m/s (true speed median %.3f)" % (np.median(ev), np.percentile(ev, 95), np.median(sp)))
    print("  while spinning (>5 deg/s): median %.3f p95 %.3f m/s, n %d" % (np.median(ev[spin]), np.percentile(ev[spin], 95), spin.sum()))
    print("  hover, not spinning:       median %.3f p95 %.3f m/s" % (np.median(ev[~spin]), np.percentile(ev[~spin], 95)))
    # position drift if this were integrated alone
    dt = np.diff(R[:, 0], prepend=R[0, 0] - 1 / fps)
    drift = np.cumsum((R[:, 1:3] - R[:, 3:5]) * dt[:, None], 0)
    print("integrated position error over %.0f s: end %.3f m, max %.3f m" % (R[-1, 0] - R[0, 0], np.hypot(*drift[-1]), np.hypot(drift[:, 0], drift[:, 1]).max()))
    yerr = R[:, 7]
    print("turn left after levelling with the FC heading (heading error seen by the floor): median %.2f deg/s p95 %.2f" % (np.median(np.abs(yerr)), np.percentile(np.abs(yerr), 95)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
