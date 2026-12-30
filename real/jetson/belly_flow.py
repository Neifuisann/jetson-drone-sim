#!/usr/bin/env python3
"""Belly-camera optical flow on the Jetson host: track the floor in the belly camera and send each frame's floor
motion to pos_supervisor.py, which turns it into a body-frame velocity for PX4 EKF2 (docs/vio-px4.md, "Belly camera
velocity").

  python3 belly_flow.py [--port 5612] [--size 640x360] [--udp 127.0.0.1:14670]
                        [--log-dir ~/drone_ws/data/belly_flow] [--stats /run/lock/belly_flow.json]

Started by belly_cam.sh (BELLY_FLOW=1), which feeds it grey 640x360 frames at 15 fps over GDP/TCP on 127.0.0.1:5612: the camera can be opened
by one process only, and the MJPEG is already decoded in hardware there for the video link.
Runs on the host Python 3.6 (OpenCV 4.1.1 with GStreamer), not in Docker; the supervisor runs in Docker with host
networking, so UDP on 127.0.0.1 reaches it.

What it sends, one JSON packet per frame: t (Jetson wall clock when the frame arrived), dt (since the previous
frame), dx, dy, dyaw (rigid floor motion previous -> this frame in "unit height" floor units of a 150 deg equidistant
lens model, NaN when lost), nin (RANSAC inliers). No gyro, height or scale here: pos_supervisor.py has the FC's gyro
and rangefinder and applies belly_calib.json (lens gain from the gyro, camera->body rotation, lever).
Why each default is what it is (all measured offline on log142, 2026-12-12, real/laptop/belly_track.py):
  640x360    the picture that comes in and the size belly_calib.json was fitted at.
  --scale 0  (default since 2026-12-30, not flown) AutoTracker: tracks at 320x180, and at 640x360 while the floor gives few points
             (bare floor at night: half size read 7 % slow there). log142 on the laptop: 1.58 ms a frame (median) instead of 2.41, p90 2.6
             instead of 6.4, speed error against the EKF 0.048 instead of 0.046 m/s. real/laptop/analysis/belly_bench.py measures it.
             --scale 1 = always full size, as flown until then; --scale 2 = always half size.
  keyframe   tracked against a keyframe, renewed after 0.5 s, 8 deg or < 25 inliers (was 15 deg / < 30;
             log30 2026-12-18 showed unrotated patch NCC drops from 90 % at 8 deg to 42-63 % at 12-15 deg
             during 360 deg yaw turns). Local 5x5 Shi-Tomasi eigenvalues + warm-started 15x15 L3 / 9x9 L0
             KLT + 1/4-scale specular mask keep Nano runtime ~17-22 ms/frame (was 72-86 ms -> appsink queue
             backup and +360..+500 ms ev_vel lag). appsink max-buffers=1 prevents stale frame queuing.
  repeats    a picture that is the same as the last one in every pixel is no measurement: it is sent as lost (NaN, 0 inliers), not
             as "standing still", and the next new picture gets the time since the last new one. A camera that repeats its picture
             read 0.0 m/s with > 100 inliers. Real pictures never match: 10,679 pairs of 12 recordings, still on the floor and in
             flight, differ in at least 49 % of the pixels (sensor noise). Costs about 0.01 ms a frame on the laptop.
  mask       legs and the antenna wire in the lower corners move with the drone and are cut out.
  nice 5     OpenVINS and the supervisor come first.
  cv-threads 1 (default since 2026-12-16): avoids OpenCV multi-thread spin-wait oversubscription on the
             4-core Jetson Nano (~4.4x lower total CPU time on real flight video, exact same tracking).
"""
import argparse
import collections
import json
import math
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np

try:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from gpu import accel as _gpu_accel
    from gpu.vpi_backend import VpiPyrLKTracker as _VpiPyrLKTracker
except Exception:
    _gpu_accel = None
    _VpiPyrLKTracker = None

W, H = 640, 360
MIN_CORNER_EIG = 1.5e-4       # absolute Shi-Tomasi eigenvalue floor on normal contrast frames
MIN_CORNER_EIG_CLAHE_BLUR = 2.2e-5  # 3x3-blurred eigenvalue floor under adaptive CLAHE (rejects white noise, keeps low-contrast floors)
MIN_PATCH_NCC = 0.45          # 7x7 zero-mean patch correlation floor (paired with Kalal FB-KLT <= 1.2 px)
MAX_KEY_STEP = 2.0            # max plausible per-frame floor-unit step (2.0 @ 1 m, 15 fps = 30 m/s)
_SPEC_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_SPEC_KERNEL_Q = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_FB_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
_EIG_SCALE = 1.0 / ((4.0 * 255.0) ** 2 * 25.0)  # exact match to cv2.cornerMinEigenVal(blockSize=5, ksize=3)
DEFAULT_OFFBOARD_SHM = "/dev/shm/drone_vio/.offboard.json"
DEFAULT_VIO_SHM = "/dev/shm/drone_vio/.vio_px4.json"
DEFAULT_PAD_SHM = "/dev/shm/drone_vio/.pad_fix.json"


def _local_min_eig(img_u8, pts, blur3=False):
    """Exact 5x5 Sobel Shi-Tomasi min eigenvalue evaluated only at candidate corner coordinates.
    Matches cv2.cornerMinEigenVal(img, 5) to float32 precision at 6.5x lower Nano CPU (2.45 vs 16.0 ms);
    uses fused C++/CUDA kernel in real/jetson/gpu/accel.py (~10x faster than NumPy) when built."""
    if _gpu_accel is not None and _gpu_accel.get_backend() != "numpy" and img_u8.dtype == np.uint8:
        return _gpu_accel.belly_local_min_eig(img_u8, pts, blur3=blur3)
    h, w = img_u8.shape[:2]
    p = pts.reshape(-1, 2)
    xi = np.clip(np.rint(p[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.rint(p[:, 1]).astype(np.int32), 0, h - 1)
    pad = 4 if blur3 else 3
    inb = (xi >= pad) & (xi < w - pad) & (yi >= pad) & (yi < h - pad)
    out = np.zeros(len(xi), dtype=np.float32)
    if not inb.any():
        return out
    offs = np.arange(-pad, pad + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    patches = img_u8[yi[inb, None, None] + dy[None, :, :], xi[inb, None, None] + dx[None, :, :]].astype(np.float32)
    if blur3:
        patches = (patches[:, :-2, :] + 2.0 * patches[:, 1:-1, :] + patches[:, 2:, :]) * 0.25
        patches = (patches[:, :, :-2] + 2.0 * patches[:, :, 1:-1] + patches[:, :, 2:]) * 0.25
    gx = ((patches[:, :-2, 2:] + 2.0 * patches[:, 1:-1, 2:] + patches[:, 2:, 2:]) -
          (patches[:, :-2, :-2] + 2.0 * patches[:, 1:-1, :-2] + patches[:, 2:, :-2]))
    gy = ((patches[:, 2:, :-2] + 2.0 * patches[:, 2:, 1:-1] + patches[:, 2:, 2:]) -
          (patches[:, :-2, :-2] + 2.0 * patches[:, :-2, 1:-1] + patches[:, :-2, 2:]))
    sxx = (gx * gx).sum(axis=(1, 2))
    syy = (gy * gy).sum(axis=(1, 2))
    sxy = (gx * gy).sum(axis=(1, 2))
    tr = sxx + syy
    disc = np.sqrt(np.maximum(0.0, (sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy))
    out[inb] = (0.5 * (tr - disc) * _EIG_SCALE).astype(np.float32)
    return out


def _patch_ncc(g0, g1, p0, p1, half=3):
    """Vectorized (2*half+1)^2 zero-mean normalized cross-correlation for tracked KLT point pairs."""
    if (_gpu_accel is not None and _gpu_accel.get_backend() != "numpy"
            and g0.dtype == np.uint8 and g1.dtype == np.uint8):
        return _gpu_accel.belly_patch_ncc(g0, g1, p0, p1, half=half)
    h, w = g0.shape
    x0 = np.rint(p0[:, 0]).astype(np.int32)
    y0 = np.rint(p0[:, 1]).astype(np.int32)
    x1 = np.rint(p1[:, 0]).astype(np.int32)
    y1 = np.rint(p1[:, 1]).astype(np.int32)
    inb = ((x0 >= half) & (x0 < w - half) & (y0 >= half) & (y0 < h - half) &
           (x1 >= half) & (x1 < w - half) & (y1 >= half) & (y1 < h - half))
    ncc = np.zeros(len(p0), dtype=np.float32)
    if not inb.any():
        return ncc
    offs = np.arange(-half, half + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    dy = dy.ravel()[None, :]
    dx = dx.ravel()[None, :]
    P0 = g0[y0[inb, None] + dy, x0[inb, None] + dx].astype(np.float32)
    P1 = g1[y1[inb, None] + dy, x1[inb, None] + dx].astype(np.float32)
    P0 -= P0.mean(axis=1, keepdims=True)
    P1 -= P1.mean(axis=1, keepdims=True)
    denom = np.sqrt((P0 * P0).sum(axis=1) * (P1 * P1).sum(axis=1))
    valid = denom > 1e-6
    out = np.zeros(P0.shape[0], dtype=np.float32)
    if valid.any():
        out[valid] = (P0[valid] * P1[valid]).sum(axis=1) / denom[valid]
    ncc[inb] = out
    return ncc


class _AsyncLogWriter(object):
    """Non-blocking, OSError-safe CSV writer so SD card writeback or full disk never stalls/crashes belly_flow."""

    def __init__(self, path, header):
        self._f = open(path, "w")
        try:
            if header:
                self._f.write(header)
                self._f.flush()
        except OSError:
            try:
                self._f.close()
            except OSError:
                pass
            raise
        self._q = collections.deque(maxlen=4000)
        self._ev = threading.Event()
        self._closed = False
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def write(self, line):
        if not self._closed:
            self._q.append(line)
            self._ev.set()

    def flush(self):
        self._ev.set()

    def _run(self):
        try:
            while not self._closed or self._q:
                if not self._q and not self._closed:
                    self._ev.wait(0.5)
                    self._ev.clear()
                batch = []
                while self._q and len(batch) < 256:
                    try:
                        batch.append(self._q.popleft())
                    except IndexError:
                        break
                if batch:
                    try:
                        self._f.write("".join(batch))
                        self._f.flush()
                    except (OSError, ValueError):
                        pass
        finally:
            try:
                self._f.close()
            except OSError:
                pass

    def close(self):
        self._closed = True
        self._ev.set()
        self._thr.join(timeout=2.0)


def mask_img(w, h):
    m = np.full((h, w), 255, np.uint8)
    sx, sy = w / 640.0, h / 360.0
    for (x0, y0, x1, y1) in ((95, 185, 225, 360), (470, 205, 640, 360), (0, 0, 640, 4)):
        cv2.rectangle(m, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), 0, -1)
    return m


def rays_xy(pts, w, h):
    """image points -> floor coords per unit height, 150 deg equidistant model (the frame belly_calib.json uses)."""
    f = (w / 2.0) / math.radians(75)
    max_th = math.radians(70)
    dx = pts[:, 0] - (w / 2.0 - 0.5)
    dy = pts[:, 1] - (h / 2.0 - 0.5)
    r = np.hypot(dx, dy)
    th = r / f
    ok = th < max_th
    t = np.tan(np.minimum(th, max_th))
    # Algebraically identical to [t*cos(atan2(dy,dx)), t*sin(atan2(dy,dx))] without 3 extra trig passes
    scale = np.where(r > 1e-12, t / np.where(r > 1e-12, r, 1.0), 0.0)
    return np.stack([dx * scale, dy * scale], 1), ok


def _equidistant_project(rx, ry, f, cx, cy, max_th):
    """Project unit-height floor rays (rx, ry) back into 150 deg equidistant pixel coordinates."""
    r_fl = np.hypot(rx, ry)
    th = np.arctan(r_fl)
    ok = th < max_th
    r_px = f * th
    scale = np.where(r_fl > 1e-12, r_px / np.where(r_fl > 1e-12, r_fl, 1.0), 0.0)
    return np.stack([cx + rx * scale, cy + ry * scale], axis=1).astype(np.float32), ok


def specular_mask(g, base_mask):
    """Fast specular highlight + ceiling-reflection halo mask (~0.04 ms clean / ~0.35 ms glare, Python 3.6).

    Delegates to fused C++/CUDA _gpu_accel.belly_specular_mask() when available (identical output),
    falling back to pure OpenCV/NumPy otherwise. Masks saturated highlight cores (>= 218 DN) and sharp
    bright-over-local-background glare ridges (>= 172 DN and +26 DN above local mean), dilated ~30 px
    full-res so Shi-Tomasi and KLT never lock onto virtual ceiling reflections on polished floors.
    """
    h_img, w_img = g.shape[:2]
    if h_img < 4 or w_img < 4:
        return base_mask, None, 0.0
    if (_gpu_accel is not None and _gpu_accel.get_backend() != "numpy"
            and h_img >= 32 and w_img >= 32
            and g.dtype == np.uint8 and base_mask.dtype == np.uint8
            and base_mask.shape[:2] == (h_img, w_img)):
        return _gpu_accel.belly_specular_mask(g, base_mask)
    _, mx, _, _ = cv2.minMaxLoc(g)
    if mx < 172.0:
        return base_mask, None, 0.0
    if h_img >= 32 and w_img >= 32:
        sw, sh = max(4, w_img // 4), max(4, h_img // 4)
        small = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_s = cv2.boxFilter(small, cv2.CV_16S, (9, 9), normalize=True)
        diff_s = small.astype(np.int16) - bg_s
        glare_s = ((small >= 218) | ((small >= 172) & (diff_s >= 26))).astype(np.uint8) * 255
        if cv2.countNonZero(glare_s) > 0:
            glare_s = cv2.dilate(glare_s, _SPEC_KERNEL_Q)
            glare = cv2.resize(glare_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            spec_frac = float(cv2.countNonZero(glare_s)) / float(sh * sw)
            out_mask = cv2.bitwise_and(base_mask, cv2.bitwise_not(glare))
            return out_mask, glare, spec_frac
        return base_mask, None, 0.0
    small = cv2.resize(g, (w_img // 2, h_img // 2), interpolation=cv2.INTER_AREA)
    bg_s = cv2.boxFilter(small, cv2.CV_16S, (19, 19), normalize=True)
    diff_s = small.astype(np.int16) - bg_s
    glare_s = ((small >= 218) | ((small >= 172) & (diff_s >= 26))).astype(np.uint8) * 255
    if cv2.countNonZero(glare_s) > 0:
        glare_s = cv2.dilate(glare_s, _SPEC_KERNEL)
        glare = cv2.resize(glare_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
        spec_frac = float(cv2.countNonZero(glare)) / float(h_img * w_img)
        out_mask = cv2.bitwise_and(base_mask, cv2.bitwise_not(glare))
        return out_mask, glare, spec_frac
    return base_mask, None, 0.0


class RepeatCheck(object):
    """True when a picture equals the one before it in every pixel. Keeps a reference, not a copy: give it a new array each time."""

    def __init__(self):
        self.prev = None
        self.n = 0

    def __call__(self, g):
        p, self.prev = self.prev, g
        if p is None or p.shape != g.shape or not np.array_equal(p[::8], g[::8]):   # every 8th row settles nearly all
            return False
        if not np.array_equal(p, g):
            return False
        self.n += 1
        return True


class Tracker(object):
    """Specular-immune, gyro-prior equidistant KLT tracker with Kalal (2010) FB check,
    MAD-Kabsch IRLS refit, adaptive low-contrast CLAHE, and Foroosh (2002) phase-corr fallback."""

    def __init__(self, w, h, use_phase_fallback=True, use_vpi=None, scale=1, half_detect=False):
        self.half_detect = bool(half_detect)
        self.scale = max(1, int(scale))         # 2: step() halves the picture first
        # corners at least 10 px apart, KLT pyramid levels, forward-backward limit in px: at half size half the pixels, one level less
        self.dist, self.levels, self.fb_px = (10, 3, 1.2) if self.scale == 1 else (5, 2, 0.8)
        self.w, self.h = int(w) // self.scale, int(h) // self.scale
        self.mask = mask_img(self.w, self.h)
        self.use_phase_fallback = bool(use_phase_fallback)
        want_vpi = (os.environ.get("BELLY_USE_VPI", "0") == "1") if use_vpi is None else bool(use_vpi)
        self._vpi_fwd = (_VpiPyrLKTracker(self.w, self.h, win_size=15, max_level=3, prefer_vpi=True)
                         if (want_vpi and _VpiPyrLKTracker is not None) else None)
        self._vpi_bwd = (_VpiPyrLKTracker(self.w, self.h, win_size=9, max_level=0, num_iters=20, eps=0.03,
                                          prefer_vpi=True)
                         if (want_vpi and _VpiPyrLKTracker is not None) else None)
        self.key_img = self.key_pts = None
        self.key_rays = self.key_ok = None
        self.key_t = 0.0
        self.prev_cur = np.eye(3)
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)  # (cos, sin, tx, ty) for closed-form SE(2) inverse
        self._last_dyaw = 0.0
        self._key_clahe = False
        self._f = (self.w / 2.0) / math.radians(75.0)
        self._cx = self.w / 2.0 - 0.5
        self._cy = self.h / 2.0 - 0.5
        self._max_th = math.radians(70.0)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._pw, self._ph = 160, 90
        self._han = cv2.createHanningWindow((self._pw, self._ph), cv2.CV_32F)
        self._prev_g_crop = None
        self._prev_mask_crop = None
        self.spec_frac = 0.0
        self.last_mode = "init"

    def _rays_f32(self, pts):
        dx = pts[:, 0] - self._cx
        dy = pts[:, 1] - self._cy
        r = np.hypot(dx, dy)
        th = r / self._f
        ok = th < self._max_th
        t = np.tan(np.minimum(th, self._max_th))
        scale = np.where(r > 1e-12, t / np.where(r > 1e-12, r, 1.0), 0.0)
        return np.stack([dx * scale, dy * scale], 1).astype(np.float32), ok

    def _preprocess(self, g, force_clahe=None):
        mask, glare, spec_frac = specular_mask(g, self.mask)
        self.spec_frac = spec_frac
        if glare is not None and spec_frac > 0.002:
            sub_m = mask[::4, ::4] > 0
            if int(sub_m.sum()) > 16:
                fill_v = int(np.median(g[::4, ::4][sub_m]))
            else:
                fill_v = 128
            g_clean = g.copy()
            g_clean[glare > 0] = np.uint8(fill_v)
        else:
            g_clean = g
        sub_m = mask[::4, ::4] > 0
        diff_std = float(np.std(g_clean[::4, ::4][sub_m])) if int(sub_m.sum()) > 32 else 0.0
        clahe_on = (1.2 <= diff_std < 14.0) if force_clahe is None else bool(force_clahe)
        g_enh = self._clahe.apply(g_clean) if clahe_on else g_clean
        return g_enh, g_clean, mask, spec_frac, diff_std, clahe_on

    def _new_key(self, g_raw, g_clean, g_enh, mask, diff_std, clahe_on, t):
        want_clahe = (1.2 <= diff_std < 14.0)
        self._key_clahe = want_clahe
        key_src = g_enh if want_clahe == clahe_on else (self._clahe.apply(g_clean) if want_clahe else g_clean)
        self.key_img, self.key_t = key_src.copy(), t
        self.prev_cur = np.eye(3)
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)
        if diff_std < 1.2:
            self.key_pts = None
            self.key_rays = self.key_ok = None
            return
        if self.half_detect:
            # Corners looked for at half size (3x3 blocks), tracked at full size: finding them was the slowest step of a frame, 4.1 of
            # 7.5 ms on the laptop, for the same velocity (belly_bench.py 2026-12-30: slope 0.997, p95 against EKF 0.126, was 0.122 m/s).
            hs = (self.w // 2, self.h // 2)
            pts = cv2.goodFeaturesToTrack(cv2.resize(self.key_img, hs, interpolation=cv2.INTER_AREA), 160, 0.01, self.dist // 2,
                                          mask=cv2.resize(mask, hs, interpolation=cv2.INTER_NEAREST), blockSize=3)
            pts = None if pts is None else pts * 2.0 + 0.5
        else:
            pts = cv2.goodFeaturesToTrack(self.key_img, 160, 0.01, self.dist, mask=mask, blockSize=5)
        if pts is not None and len(pts) > 0:
            # Enforce exact absolute Shi-Tomasi eigenvalue floor on pre-CLAHE candidate patches only
            # (6.5x faster than full-frame cornerMinEigenVal on Jetson Nano; rejects blank-floor white noise).
            eigs = _local_min_eig(g_raw, pts, blur3=want_clahe)
            eig_thr = MIN_CORNER_EIG_CLAHE_BLUR if want_clahe else MIN_CORNER_EIG
            pts = pts[eigs >= eig_thr]
        if pts is not None and len(pts) >= 12:
            self.key_pts = pts
            self.key_rays, self.key_ok = self._rays_f32(self.key_pts.reshape(-1, 2))
        else:
            self.key_pts = None
            self.key_rays = self.key_ok = None

    def _predict_pts_from_gyro(self, pts_key, rays_key, d_yaw):
        """Equidistant-lens rotational prior from keyframe -> current frame."""
        c0, s0, x0, y0 = self._prev_pose
        rx = rays_key[:, 0] - x0
        ry = rays_key[:, 1] - y0
        bx_p = c0 * rx + s0 * ry
        by_p = -s0 * rx + c0 * ry
        cd, sd = math.cos(d_yaw), math.sin(d_yaw)
        bx = cd * bx_p + sd * by_p
        by = -sd * bx_p + cd * by_p
        p_pred, okp = _equidistant_project(bx, by, self._f, self._cx, self._cy, self._max_th)
        out = pts_key.copy()
        out[okp, 0, :] = p_pred[okp]
        return out

    def _crop_phase_raw(self, g_raw, mask):
        y0, y1, x0, x1 = self.h // 4, 3 * self.h // 4, self.w // 4, 3 * self.w // 4
        return g_raw[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]

    def _highpass_roi(self, g_crop, m_crop):
        if g_crop is None or m_crop is None or m_crop.size == 0:
            return None, 0.0
        valid_frac = float(cv2.countNonZero(m_crop)) / float(m_crop.size)
        if valid_frac < 0.75:
            return None, 0.0
        sub = cv2.resize(g_crop, (self._pw, self._ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        # High-pass filter strips smooth lens vignetting and illumination ramps so phaseCorrelate
        # never locks onto a stationary vignette on featureless white floors (BUG-BF-1).
        hp = sub - cv2.GaussianBlur(sub, (15, 15), 3.0)
        return hp, float(np.std(hp))

    def _phase_fallback(self, g_crop, m_crop, d_yaw, diff_std, spec_frac):
        """Lazy Foroosh (TIP 2002) subpixel phase correlation on gyro-derotated high-pass central ROI."""
        prev_g, prev_m = self._prev_g_crop, self._prev_mask_crop
        self._prev_g_crop, self._prev_mask_crop = g_crop, m_crop
        if prev_g is None or diff_std < 1.8 or spec_frac >= 0.40:
            return None
        prev_r, prev_std = self._highpass_roi(prev_g, prev_m)
        roi, hp_std = self._highpass_roi(g_crop, m_crop)
        if prev_r is None or roi is None or prev_std < 2.5 or hp_std < 2.5:
            return None
        if abs(d_yaw) > 1e-4:
            m_rot = cv2.getRotationMatrix2D((self._pw * 0.5, self._ph * 0.5), math.degrees(d_yaw), 1.0)
            prev_r = cv2.warpAffine(prev_r, m_rot, (self._pw, self._ph), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        (sx, sy), resp = cv2.phaseCorrelate(prev_r, roi, window=self._han)
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(resp)) or resp < 0.22:
            return None
        px = 0.5 * self.w / self._pw            # picture pixels per pixel of the 160 x 90 crop
        step_x = -px * sx / self._f
        step_y = -px * sy / self._f
        if math.hypot(step_x, step_y) > 1.5:
            return None
        return float(step_x), float(step_y), float(d_yaw), int(round(resp * 100.0))

    def step(self, g, t, d_yaw=0.0):
        """returns (dx, dy, dyaw, nin) previous frame -> this frame, NaNs when lost or on the first frame."""
        if not math.isfinite(d_yaw):
            d_yaw = 0.0
        if self.scale > 1:
            g = cv2.resize(g, (self.w, self.h), interpolation=cv2.INTER_AREA)
        force_cl = None if self.key_img is None else self._key_clahe
        g_enh, g_clean, mask, spec_frac, diff_std, clahe_on = self._preprocess(g, force_clahe=force_cl)
        if self.key_img is None:
            self._new_key(g, g_clean, g_enh, mask, diff_std, clahe_on, t)
            if self.use_phase_fallback:
                self._prev_g_crop, self._prev_mask_crop = self._crop_phase_raw(g, mask)
            self.last_mode = "init"
            return float("nan"), float("nan"), float("nan"), 0
        cur_pose, nin = None, 0
        c0_p, s0_p, x0_p, y0_p = self._prev_pose
        pred_dyaw = d_yaw if abs(d_yaw) > 1e-4 else self._last_dyaw
        use_prior = (abs(pred_dyaw) > 1e-4) or (abs(s0_p) > 1e-3) or (abs(x0_p) > 1e-3) or (abs(y0_p) > 1e-3)
        if self.key_pts is not None and len(self.key_pts) >= 12 and diff_std >= 1.2:
            if self._vpi_fwd is not None and self._vpi_fwd.use_vpi:
                p_init = self._predict_pts_from_gyro(self.key_pts, self.key_rays, pred_dyaw) if use_prior else None
                nxt, st, _ = self._vpi_fwd.track(self.key_img, g_enh, self.key_pts, init_pts=p_init)
            elif use_prior:
                p_init = self._predict_pts_from_gyro(self.key_pts, self.key_rays, pred_dyaw)
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                    self.key_img, g_enh, self.key_pts, p_init,
                    winSize=(15, 15), maxLevel=self.levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                )
            else:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.key_img, g_enh, self.key_pts, None,
                                                      winSize=(15, 15), maxLevel=self.levels)
            st = (st.ravel() == 1) if st is not None else np.zeros(len(self.key_pts), dtype=bool)
            if int(st.sum()) >= 12:
                p0_st = self.key_pts[st].reshape(-1, 2)
                p1_st = nxt[st].reshape(-1, 2)
                x1i = np.clip(np.rint(p1_st[:, 0]).astype(np.int32), 0, self.w - 1)
                y1i = np.clip(np.rint(p1_st[:, 1]).astype(np.int32), 0, self.h - 1)
                in_diff = mask[y1i, x1i] > 0
                # Fast Kalal et al. (ICPR 2010) 0-level backward KLT check (1.8 ms on Nano vs 7 ms L1)
                if self._vpi_bwd is not None and self._vpi_bwd.use_vpi:
                    back, st_b, _ = self._vpi_bwd.track(g_enh, self.key_img, nxt[st], init_pts=self.key_pts[st].copy())
                else:
                    back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                        g_enh, self.key_img, nxt[st], self.key_pts[st].copy(),
                        winSize=(9, 9), maxLevel=0, criteria=_FB_CRIT,
                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    )
                fb_ok = (st_b.ravel() == 1) if st_b is not None else np.zeros(len(p0_st), dtype=bool)
                if back is not None:
                    fb_err = np.linalg.norm(back.reshape(-1, 2) - p0_st, axis=1)
                    fb_ok = fb_ok & (fb_err <= self.fb_px)
                else:
                    fb_ok = np.zeros(len(p0_st), dtype=bool)
                ncc_ok = _patch_ncc(self.key_img, g_enh, p0_st, p1_st, half=2) >= MIN_PATCH_NCC
                b, okb = self._rays_f32(p1_st)
                a = self.key_rays[st]
                k = self.key_ok[st] & okb & ncc_ok & fb_ok & in_diff
                if int(k.sum()) >= 12:
                    ak, bk = a[k], b[k]
                    M, inl = cv2.estimateAffinePartial2D(
                        bk, ak, method=cv2.RANSAC, ransacReprojThreshold=0.012,
                        maxIters=500, confidence=0.99,
                    )
                    if M is not None and inl is not None and np.isfinite(M).all():
                        inlm = inl.ravel() > 0
                        nin = int(inlm.sum())
                        if nin >= 12:
                            # MAD-IRLS + closed-form 2D Kabsch/Umeyama similarity refit on clean inliers
                            pred = bk.dot(M[:, :2].T) + M[:, 2]
                            res_v = np.linalg.norm(pred - ak, axis=1)
                            med_r = float(np.median(res_v[inlm]))
                            mad_r = float(np.median(np.abs(res_v[inlm] - med_r))) * 1.4826
                            thr_mad = max(0.008, med_r + 2.5 * mad_r)
                            inlm2 = res_v <= thr_mad
                            if int(inlm2.sum()) >= 12:
                                a2, b2 = ak[inlm2], bk[inlm2]
                                ma, mb = a2.mean(0), b2.mean(0)
                                da2, db2 = a2 - ma, b2 - mb
                                c_num = float((db2[:, 0] * da2[:, 0] + db2[:, 1] * da2[:, 1]).sum())
                                s_num = float((db2[:, 0] * da2[:, 1] - db2[:, 1] * da2[:, 0]).sum())
                                den = float((db2 * db2).sum())
                                if den > 1e-9:
                                    m00, m10 = c_num / den, s_num / den
                                    s = math.hypot(m00, m10)
                                    tx = float(ma[0] - (m00 * mb[0] - m10 * mb[1]))
                                    ty = float(ma[1] - (m10 * mb[0] + m00 * mb[1]))
                                    nin = int(inlm2.sum())
                                else:
                                    m00, m10 = float(M[0, 0]), float(M[1, 0])
                                    tx, ty = float(M[0, 2]), float(M[1, 2])
                                    s = math.hypot(m00, m10)
                            else:
                                m00, m10 = float(M[0, 0]), float(M[1, 0])
                                tx, ty = float(M[0, 2]), float(M[1, 2])
                                s = math.hypot(m00, m10)
                            if (nin >= 12 and 0.9 < s < 1.1 and
                                    math.isfinite(tx) and math.isfinite(ty) and
                                    math.hypot(tx - self._prev_pose[2], ty - self._prev_pose[3]) < MAX_KEY_STEP):
                                cur_pose = (m00 / s, m10 / s, tx, ty)
        if cur_pose is None:
            yaw_blind = (abs(d_yaw) <= 1e-4 and abs(self._last_dyaw) >= math.radians(1.0))
            self._last_dyaw = 0.0
            self._new_key(g, g_clean, g_enh, mask, diff_std, clahe_on, t)
            if self.use_phase_fallback and not yaw_blind:
                gc, mc = self._crop_phase_raw(g, mask)
                ph = self._phase_fallback(gc, mc, d_yaw, diff_std, spec_frac)
                if ph is not None:
                    self.last_mode = "phase"
                    return ph
            self.last_mode = "lost"
            return float("nan"), float("nan"), float("nan"), nin
        if self.use_phase_fallback:
            self._prev_g_crop, self._prev_mask_crop = self._crop_phase_raw(g, mask)
        c0, s0, x0, y0 = self._prev_pose
        c1, s1, x1, y1 = cur_pose
        dx_ = x1 - x0
        dy_ = y1 - y0
        step_x = c0 * dx_ + s0 * dy_
        step_y = -s0 * dx_ + c0 * dy_
        step_yaw = math.atan2(c0 * s1 - s0 * c1, c0 * c1 + s0 * s1)
        self._prev_pose = cur_pose
        self._last_dyaw = max(-0.35, min(0.35, float(step_yaw)))
        self.last_mode = "klt"
        if ((t - self.key_t > 0.5) or (t < self.key_t)
                or (abs(math.atan2(s1, c1)) + abs(step_yaw) > math.radians(8.0)) or nin < 25):
            self._new_key(g, g_clean, g_enh, mask, diff_std, clahe_on, t)
        return float(step_x), float(step_y), float(step_yaw), nin


class AutoTracker(object):
    """Half-size tracking while the floor has enough detail, full size when it has not.

    Half size (320x180) takes about half the CPU and reads the same velocity on a floor with marks (belly_bench.py). On the
    bare hall floor at night it finds too few corners and follows the drone's own shadow or falls back to phase correlation
    (belly_20261212_200535_0001: 7 % slow), so there the 640x360 tracker takes over. The other tracker starts on the frame
    of the change, so no frame is lost by it.
    """

    WEAK_NIN = 16           # inliers at half size: under it the frame counts as weak
    WEAK_SUM = 1.5          # leaky count (x 0.8 a frame) of weak frames that brings the full size in
    STRONG_NIN = 24         # inliers at full size, for all of the last second, before half size is tried again
    HOLD_S = (3.0, 24.0)    # s at full size before that; doubles up to the second while the trials fail within 3 s

    def __init__(self, w, h, use_phase_fallback=True, use_vpi=None):
        self.half = Tracker(w, h, use_phase_fallback, use_vpi, scale=2)
        self.full = Tracker(w, h, use_phase_fallback, use_vpi, scale=1, half_detect=True)
        self.cur, self.weak, self.t_sw, self.t_bad, self.hold = self.half, 0.0, None, None, self.HOLD_S[0]
        self.n_full = 0

    last_mode = property(lambda self: self.cur.last_mode)
    spec_frac = property(lambda self: self.cur.spec_frac)
    scale = property(lambda self: self.cur.scale)

    def _switch(self, to, g, t):
        to.key_img, to._last_dyaw = None, self.cur._last_dyaw
        mode = self.cur.last_mode
        to.step(g, t)                   # first frame of a tracker: only takes the keyframe
        to.last_mode = mode
        self.cur, self.weak, self.t_sw, self.t_bad = to, 0.0, t, t

    def step(self, g, t, d_yaw=0.0):
        if self.t_sw is None or t < self.t_sw:
            self.t_sw = self.t_bad = t
        r = self.cur.step(g, t, d_yaw)
        klt = self.cur.last_mode == "klt"
        if self.cur is self.half:
            if self.cur.last_mode != "init":
                self.weak = 0.8 * self.weak + (0.0 if klt and r[3] >= self.WEAK_NIN else 1.0)
            if self.weak > self.WEAK_SUM:
                self.hold = min(self.HOLD_S[1], 2.0 * self.hold) if t - self.t_sw < 3.0 else self.HOLD_S[0]
                self._switch(self.full, g, t)
        else:
            self.n_full += 1
            if not (klt and r[3] >= self.STRONG_NIN):
                self.t_bad = t
            if t - self.t_sw >= self.hold and t - self.t_bad >= 1.0:
                self._switch(self.half, g, t)
        return r


def _read_json_safe(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _is_rth_landing_active(offboard_doc, now_wall=None, max_age_s=3.0):
    """True only when .offboard.json is fresh and indicates RTH or landing is active.

    Immediately returns False whenever state is in ("IDLE", "CANCELLED", "FAULT", "PREFLIGHT_FAIL"),
    even if a stale rth.phase or active_mode field remains in .offboard.json.
    """
    if not isinstance(offboard_doc, dict):
        return False
    nw = time.time() if now_wall is None else float(now_wall)
    try:
        ts = float(offboard_doc.get("t"))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(ts) or (ts - nw) > 2.0 or (nw - ts) > float(max_age_s):
        return False
    state = str(offboard_doc.get("state", "")).upper()
    # Explicit executive state takes precedence over stale phases after takeover.
    if offboard_doc.get("dry_run") or not offboard_doc.get("armed", True):
        return False
    if state in ("ACTIVE_RTH", "LANDING"):
        return True
    if state != "ACTIVE_MISSION":
        return False
    mis_d = offboard_doc.get("mission")
    if isinstance(mis_d, dict):
        mphase = str(mis_d.get("phase", "")).lower()
        if mphase in ("land", "rth") or mis_d.get("marker"):      # marker: a delivery looks for the sheet at B
            return True
    return False


def _extract_pose_for_pad(vio_doc, now_wall=None, max_age_s=2.0, max_sensor_age_s=0.5):
    """Extract (h_m, roll_rad, pitch_rad, yaw_rad) from fresh .vio_px4.json, or None.

    Fails closed unless BOTH ekf_age <= 0.5 s and fc.rng.age <= 0.5 s (present and finite).
    """
    if not isinstance(vio_doc, dict):
        return None
    nw = time.time() if now_wall is None else float(now_wall)
    try:
        ts = float(vio_doc.get("t"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ts) or (ts - nw) > 2.0 or (nw - ts) > float(max_age_s):
        return None
    try:
        ekf_age = float(vio_doc.get("ekf_age"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ekf_age) or ekf_age < 0.0 or ekf_age > float(max_sensor_age_s):
        return None
    fc = vio_doc.get("fc")
    if not isinstance(fc, dict):
        return None
    rng = fc.get("rng")
    if not isinstance(rng, dict):
        return None
    try:
        rng_age = float(rng.get("age"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rng_age) or rng_age < 0.0 or rng_age > float(max_sensor_age_s):
        return None
    att = vio_doc.get("att_deg")
    if not isinstance(att, (list, tuple)) or len(att) < 3:
        return None
    try:
        r_deg, p_deg, y_deg = float(att[0]), float(att[1]), float(att[2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(r_deg) and math.isfinite(p_deg) and math.isfinite(y_deg)):
        return None
    h_m = None
    if rng.get("dist_bottom_valid"):
        try:
            db = float(rng.get("dist_bottom"))
            if math.isfinite(db) and db > 0.0:
                h_m = db
        except (TypeError, ValueError):
            pass
    if h_m is None:
        ep = vio_doc.get("ekf_pos")
        if isinstance(ep, (list, tuple)) and len(ep) >= 3:
            try:
                z_d = float(ep[2])
                if math.isfinite(z_d) and -z_d > 0.0:
                    h_m = -z_d
            except (TypeError, ValueError):
                pass
    if h_m is None:
        return None
    return h_m, math.radians(r_deg), math.radians(p_deg), math.radians(y_deg)


class PadShmRunner(object):
    """Opt-in (--pad-shm, default OFF) RTH/landing-gated A3 pad detector & atomic .pad_fix.json publisher.

    Runs pad.Detector('A3') at <= max_hz (5 Hz) ONLY when .offboard.json indicates RTH/landing is active
    (zero detector CPU during normal cruise), writing atomic /dev/shm/drone_vio/.pad_fix.json matching
    offboard_node.py:601 / ingest_pad_json() exact schema: {"t": wall_s, "active": bool, "fix": dict|None}.
    """

    _is_rth_landing_active = staticmethod(_is_rth_landing_active)

    def __init__(self, pad_size="A3", pad_shm_path=DEFAULT_PAD_SHM,
                 offboard_path=DEFAULT_OFFBOARD_SHM, vio_path=DEFAULT_VIO_SHM,
                 max_hz=5.0, detector=None):
        self.pad_size = str(pad_size)
        self.pad_shm_path = str(pad_shm_path)
        self.offboard_path = str(offboard_path)
        self.vio_path = str(vio_path)
        self.max_hz = max(0.1, float(max_hz))
        self._min_dt = 1.0 / self.max_hz
        self._last_mono = -1e9
        self._was_active = False
        self._pad_mod = None
        self.detector = detector
        self.det_calls = 0
        self.writes = 0

    def _ensure_detector(self):
        if self._pad_mod is None:
            this_dir = os.path.dirname(os.path.abspath(__file__))
            if this_dir not in sys.path:
                sys.path.insert(0, this_dir)
            import pad as _pad_mod
            self._pad_mod = _pad_mod
        if self.detector is None:
            self.detector = self._pad_mod.Detector(self.pad_size)
        return self.detector

    def _write_atomic(self, payload):
        if not self.pad_shm_path:
            return False
        tmp = "%s.%d.tmp" % (self.pad_shm_path, os.getpid())
        try:
            d = os.path.dirname(os.path.abspath(self.pad_shm_path))
            if d:
                os.makedirs(d, exist_ok=True)
            with open(tmp, "w") as fo:
                json.dump(payload, fo, allow_nan=False)
            os.replace(tmp, self.pad_shm_path)
            self.writes += 1
            return True
        except (OSError, ValueError):
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return False

    def step(self, g, now_mono=None, now_wall=None):
        """Rate-gated (<= 5 Hz) & RTH/landing-gated pad detection step. Returns fix dict or None."""
        nm = time.monotonic() if now_mono is None else float(now_mono)
        if 0.0 <= (nm - self._last_mono) < self._min_dt:
            return None
        self._last_mono = nm
        nw = time.time() if now_wall is None else float(now_wall)
        if not math.isfinite(nw):
            nw = time.time()
        ob = _read_json_safe(self.offboard_path)
        if not _is_rth_landing_active(ob, now_wall=nw):
            if self._was_active:
                self._was_active = False
                if self.detector is not None:
                    self.detector.reset()
                self._write_atomic({"t": round(nw, 4), "active": False, "fix": None})
            return None
        self._was_active = True
        pose = _extract_pose_for_pad(_read_json_safe(self.vio_path), now_wall=nw)
        if pose is None:
            if self.detector is not None:
                self.detector.reset()
            self._write_atomic({"t": round(nw, 4), "active": True, "fix": None})
            return None
        det = self._ensure_detector()
        h_m, roll_r, pitch_r, yaw_r = pose
        R = self._pad_mod.rotation(roll_r, pitch_r, yaw_r)
        mis = ob.get("mission") if str(ob.get("state", "")).upper() == "ACTIVE_MISSION" else None
        det.want = str((mis.get("marker") if isinstance(mis, dict) else None) or "A")
        fix = det.update(g, h_m, R, nm)
        self.det_calls += 1
        self._write_atomic({"t": round(nw, 4), "active": True, "fix": fix})
        return fix


def open_log(d, keep=10):
    try:
        try:
            os.makedirs(d)
        except OSError:
            pass
        old = sorted(f for f in os.listdir(d) if f.startswith("belly_flow_") and f.endswith(".csv"))
        for f in old[:max(0, len(old) - keep + 1)]:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        p = os.path.join(d, time.strftime("belly_flow_%Y%m%d_%H%M%S.csv"))
        return _AsyncLogWriter(p, "t,dt,dx,dy,dyaw,nin,proc_ms\n")
    except OSError as e:
        print("belly_flow: CSV log disabled (%s)" % e, flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5612, help="belly_cam.sh's tcpserversink (GDP)")
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--scale", type=int, default=0, choices=(0, 1, 2),
                    help="track at 1/scale of --size: 1 = as flown until 2026-12-24, 2 = 320x180, 0 = 2 while the floor has enough detail, else 1")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--udp", default="127.0.0.1:14670")
    ap.add_argument("--log-dir", default=os.path.expanduser("~/drone_ws/data/belly_flow"))
    ap.add_argument("--stats", default="/run/lock/belly_flow.json")
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (bench tests)")
    ap.add_argument("--cv-threads", type=int, default=1,
                    help="OpenCV worker threads (default 1: avoids 4-core spin-wait on Jetson Nano; 0 = OpenCV default)")
    ap.add_argument("--pad-shm", action="store_true",
                    help="opt-in (default OFF): run pad.Detector('A3') at <= 5 Hz ONLY during active RTH/landing "
                         "and write atomic /dev/shm/drone_vio/.pad_fix.json")
    ap.add_argument("--pad-shm-path", default=DEFAULT_PAD_SHM,
                    help="atomic tmpfs JSON output path for --pad-shm")
    ap.add_argument("--offboard-state", default=DEFAULT_OFFBOARD_SHM,
                    help=".offboard.json path polled by --pad-shm to gate RTH/landing")
    ap.add_argument("--vio-state", default=DEFAULT_VIO_SHM,
                    help=".vio_px4.json path read by --pad-shm for attitude and HAGL")
    ap.add_argument("--pad-hz", type=float, default=5.0,
                    help="max pad detector rate when --pad-shm is active (default 5 Hz)")
    a = ap.parse_args()
    if a.cv_threads > 0:
        cv2.setNumThreads(a.cv_threads)
    try:
        os.nice(5)
    except OSError:
        pass
    w, h = [int(v) for v in a.size.split("x")]
    host, port = a.udp.rsplit(":", 1)
    dst = (host, int(port))
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pipe = ("tcpclientsrc host=127.0.0.1 port=%d ! gdpdepay ! video/x-raw,format=GRAY8,width=%d,height=%d "
            "! appsink drop=true max-buffers=1 sync=false" % (a.port, w, h))
    while True:
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            break
        cap.release()
        print("belly_flow: no stream on 127.0.0.1:%d yet (belly_cam.sh with BELLY_FLOW=1)" % a.port, flush=True)
        time.sleep(3)
    print("belly_flow: 127.0.0.1:%d -> udp %s:%d" % (a.port, dst[0], dst[1]), flush=True)
    tr = AutoTracker(w, h) if a.scale == 0 else Tracker(w, h, scale=a.scale)
    pad_runner = (PadShmRunner(pad_size="A3", pad_shm_path=a.pad_shm_path,
                               offboard_path=a.offboard_state, vio_path=a.vio_state,
                               max_hz=a.pad_hz) if a.pad_shm else None)
    log = open_log(a.log_dir)
    repeat = RepeatCheck()
    prev_m = None   # arrival of the last new picture
    n = 0
    win = collections.deque(maxlen=300)  # (t_m, tracked, nin, proc_ms)
    last_stats_m = 0.0
    try:
        os.makedirs(os.path.dirname(a.stats))
    except OSError:
        pass
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                print("belly_flow: stream ended", flush=True)
                sys.exit(2)
            t = time.time()
            p0 = time.monotonic()
            g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if g.shape[1] != w or g.shape[0] != h:
                g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
            same = repeat(g)
            if same:
                dx = dy = dyaw = float("nan")
                nin = 0
                if repeat.n == 1 or repeat.n % 150 == 0:
                    print("belly_flow: the camera repeats its picture (%d so far)" % repeat.n, flush=True)
            else:
                dx, dy, dyaw, nin = tr.step(g, p0)
                if pad_runner is not None:
                    pad_runner.step(g, now_mono=p0, now_wall=t)
            proc = (time.monotonic() - p0) * 1e3
            dt = max(0.0, p0 - prev_m) if prev_m is not None else 0.0
            if not same:
                prev_m = p0
            pkt = {"t": t, "dt": dt, "dx": dx, "dy": dy, "dyaw": dyaw, "nin": nin, "seq": n}
            try:
                sk.sendto(json.dumps(pkt).encode(), dst)
            except OSError:
                pass
            if log is not None:
                log.write("%.4f,%.4f,%.6f,%.6f,%.6f,%d,%.1f\n" % (t, dt, dx, dy, dyaw, nin, proc))
            win.append((p0, math.isfinite(dx), nin, proc))
            n += 1
            if p0 - last_stats_m >= 1.0:
                last_stats_m = p0
                if log is not None:
                    log.flush()
                rec = [x for x in win if p0 - x[0] < 5.0]
                pr = sorted(x[3] for x in rec)
                st = {"t": t, "fps": (len(rec) - 1) / max(1e-3, rec[-1][0] - rec[0][0]) if len(rec) > 1 else 0.0,
                      "tracked": sum(1 for x in rec if x[1]) / float(max(1, len(rec))),
                      "nin_med": float(np.median([x[2] for x in rec])) if rec else 0.0,
                      "proc_ms_p50": pr[len(pr) // 2] if pr else 0.0,
                      "proc_ms_p95": pr[int(len(pr) * 0.95)] if pr else 0.0, "frames": n, "repeats": repeat.n}
                try:
                    tmp_st = "%s.%d.tmp" % (a.stats, os.getpid())
                    with open(tmp_st, "w") as fo:
                        json.dump(st, fo)
                    os.replace(tmp_st, a.stats)
                except OSError:
                    pass
            if a.frames and n >= a.frames:
                break
    finally:
        cap.release()
        sk.close()
        if log is not None:
            log.close()


if __name__ == "__main__":
    main()
