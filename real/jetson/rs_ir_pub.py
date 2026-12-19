#!/usr/bin/env python3
"""Publish the RealSense D430's IR pair for OpenVINS (runs in drone-ros:vio via vio_bench.sh).

  /camera/infra1/image_rect_raw   mono8, left IR  (OpenVINS cam0)
  /camera/infra2/image_rect_raw   mono8, right IR (OpenVINS cam1)
  /camera/depth/image_rect_raw    16UC1, mm, in the left IR camera's frame (off with --no-depth)

USB 2 (the drone, 2026-11-19): the camera shares the Jetson's one 480 Mbit/s hub with the Wi-Fi
radio and the FC. 640x480 @ 15 fps IR pair + depth (18.4 MB/s) had no dropped frame in 5 min next
to 19 MB/s of two-way Wi-Fi and all four cores busy; 30 fps of all three (36.9 MB/s) next to Wi-Fi
starved the camera for 17 s. Hence 15 fps native (rs_usb_check.py measures a configuration).
If frames stop for --stall seconds (bus overload, glitch, re-plug) the pipeline is reopened, then
the camera hardware-reset, until frames flow again; every 5 s the log line reports dropped frames
(gaps in the camera's frame counter), split stereo pairs (skipped), stalls and reopens.

The D4xx IR streams come out of the camera already rectified (zero distortion, same focal
length, right camera offset only along x), so the Kalibr camera file is fully determined by the
factory calibration; --write-calib dumps it in OpenVINS's kalibr_imucam_chain.yaml format, with
T_cam_imu taken from --imu-rot (camera-from-IMU rotation, see vio_bench.sh).

Projector off: its dot pattern moves with the camera, so KLT would track dots instead of the
scene. Firmware 5.17 refuses exposure/gain writes while emitter_on_off is on, so that goes off first.

--profile-ir: log queue wait, tone mapping and publish times to explain IR worker overruns.
--no-alternate --fps 30 --half-depth: USB 3 bench trial, skip every other passive depth copy.
--alternate (default when depth is on, USB 3 since 2026-12-03; --no-alternate for passive 15 fps):
the camera runs 30 fps with the projector on every other frame (emitter_on_off). Clean frames ->
the IR pair at 15 Hz (what OpenVINS had before), dotted frames -> depth at 15 Hz. Why: passive
depth fills only where the scene has texture (60 % of the pixels on the desk view, holes on blank
walls, single-frame 20-34 cm speckles that made PX4 brake backwards in log67); with the dots
76-81 % (probe 2026-12-03, 1.5-6 ms; 81.0 % at 14 ms on 2026-12-04; 0 dropped frames at 30 fps).
  - Which frames carry dots: the per-frame emitter metadata, checked against the depth fill of each
    label every frame (dotted frames fill more). With emitter_on_off switched on BEFORE the stream
    started the labels came out inverted (probe 1); it is switched on after the first frames, and if
    the label said "dotted" for the frames that fill less (by > 4 points over ~30 frames each) the
    labels are flipped and that is logged. When the dots do not show (sunlight, saturated) both fill
    alike and the choice does not matter for depth or for KLT. If the metadata label does not
    alternate for 30 frames (1 s; 2026-12-03 a start labelled every frame "dotted", no IR reached
    OpenVINS) the frame counter's parity is used instead and the fill check finds the phase.
  - Alternation goes on 1 s after the first frames: switched on at the first frame, the camera's AE
    stayed at gain 16 whatever its setpoint (2026-12-03).
  - Exposure (--alt-ae own, the default since 2026-12-04): this script's clean-frame-metered
    controller, capped at --alt-exp-max (14000 us) with a clean-write sequence verified on D430 fw
    5.17.0.10 (2026-12-04). Why NOT the camera's AE (--alt-ae camera): live probes on fw 5.17.0.10
    proved that turning emitter_on_off=1 FREEZES the camera's hardware AE permanently at its
    startup exposure/gain (live setpoint/limit changes had zero effect, and live laser_power writes
    silently killed emitter_on_off and put dots on every frame). Why 14 ms instead of 6 ms:
    at 1-2 m/s flight speed translational blur at OpenVINS's 320x240 is 0.4-1.7 px and 50 deg/s yaw
    (MPC_MAN_Y_MAX) is 2.3 px (KLT error < 0.07 px up to 3 px blur on rec_20261121_101232). On the
    real D430 (2026-12-04), raising 6 ms -> 14 ms increased clean IR contrast 2.3x (22 -> 51 DN) AND
    raised dotted depth fill from 76.1 % -> 81.0 % (0 drops).
    Why the old own controller failed on 2026-12-03: (a) a lamp oscillation bug (full-frame sat > 2 %
    fought mean target -> 37 writes/5 s); (b) writing off -> exp -> on (< 60 ms) left emitter_on_off
    stuck at 1 forever on fw 5.17.0.10; (c) no photometric LUT so every step disturbed KLT.
    Now: ROI metering (y 25-87.5 %, x 10-90 %, ignoring ceiling lamps/sky) on CLEAN frames only
    (immune to near-wall laser reflections), wide +/-1.8x deadband (the photometric Log LUT absorbs
    all light variations inside +/-2x at 15 Hz with zero hardware writes), and the clean-write
    sequence off -> emitter_enabled=0 -> exp/gain -> emitter_enabled=1 -> on (~265 ms; 10/10 stress
    writes on fw 5.17.0.10 had 0 dot leaks, 0 stuck alternations, 0 frame drops; frames during the
    write stay clean for VIO, and ToneMapper cancels the exposure/gain step from frame metadata).
  - The depth stream is required (it is what the mode is for); the IR stamps and the time shift are
    unchanged (clean frames, mid-exposure). If the D430 enumerates on USB 2 (480M, e.g. after a
    SuperSpeed drop), _open() falls back automatically to passive 15 fps (18.4 MB/s) instead of
    stalling the shared hub at 30 fps (36.9 MB/s), and restores 30 fps --alternate if USB 3 returns.
  - Opt-in --stereo-sgbm (OFF by default): passive SGBM fallback (Half_3WAY_ZM15_g8_sp245 via
    depth_obstacle.passive_stereo_depth) computed on raw pre-ToneMapper IR when rs.stream.depth
    is unavailable; default live flight remains D430 hardware ASIC rs.stream.depth (~80-81% fill,
    0% SGBM CPU; --stereo-sgbm is ~45-65 ms/fr est Nano CPU, unbenchmarked on Nano hardware).

Photometric tone mapping (--tone-map, default on since 2026-12-04; --no-tone-map for raw linear Y8):
  The D430 outputs linear 8-bit Y8 with black level ~17 DN; OpenVINS's cv::pyrDown(u8->u8) rounds
  away sub-DN dark detail before CLAHE(10), and hardware AE steps break KLT brightness constancy.
  Per clean frame, a 256-entry uint8 log LUT divides (v - 16.5) by the camera's own per-frame
  (actual_exposure x gain_level) metadata against a slow log-EMA scene radiance anchor (measured in
  the middle ROI) and applies the same monotonic LUT to both left and right IR before publishing
  (~2.0 ms/pair laptop without glare, ~4.3 ms/pair with glare soft-clamp). On real bags
  (rec_20261121_124946 dark, 121922 shiny, 101232 outdoor) KLT survival across a 0.5x AE drop rose
  from 35-67 % to 86-97 %. Raw sensor stats are still measured and published to /camera/infra1/exposure
  before the LUT.

Exposure (--exposure 0, passive mode): this script's own controller, not the camera's auto exposure.
  - Brightness B = exposure x gain (signal above BLACK ~17 is linear in it). B is split as:
    exposure up to --ae-exp-knee (12000 us) at --ae-gain-base (16 = OV9282 native 1x unity gain,
    avoiding 5x gain noise in bright light); then gain up to --ae-gain-max (248); then exposure up
    to --ae-exp-max (16000 us). In each band one value moves, so one write per step.
  - Aim: ROI median grey --ae-target (80) on the left image (ignoring top 25 % ceiling lamps / sky,
    which caused 37 writes/5 s limit-cycle oscillation with full-frame sat > 2 % on 2026-12-03).
    Highlight guard triggers only when ROI saturation > --ae-sat-max (8 %, hysteresis down to 4 %).
  - Each exposure or gain write blocks ~65-75 ms on USB 2 (2026-11-21), so a writer thread does
    them; the next step waits until the frames show the last one (or 0.6 s).
--exposure N (us) with --gain G: fixed, as before.

Timestamps: librealsense's global time domain (camera hardware clock mapped onto the host's
wall clock), i.e. the same clock fc_mavlink_imu.py stamps the FC IMU with. That stamp is the END
of the exposure (frame_timestamp - sensor_timestamp = exposure/2 in the metadata, 2026-11-21), so
each frame is stamped exposure/2 earlier, at the middle, from the exposure the camera reports for
that frame. The camera-IMU time shift is then one number for every exposure: 14.8 ms (the
Kalibr fits of 14.8 ms - E/2 on end-of-exposure stamps, docs/calibration.md). Recordings made
before this (no /camera/infra1/exposure topic) still need 14.8 ms - E/2.
/camera/infra1/exposure (geometry_msgs/Vector3Stamped, same stamp as the image): x exposure us,
y gain, z mean grey of the left image.

The boot depth supervisor (~/ps4cam-drone-depth/realsense_start.py) owns the camera; stop it
first: kill $(cat ~/.cache/ps4cam/startup.lock)
"""
import argparse
import array
import math
import os
import sys
import threading
import time

import numpy as np
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None
try:
    import cv2
except ImportError:
    cv2 = None

BLACK = 17.0  # grey level with no light (hall sweep 2026-11-21, docs/journal)
MD = rs.frame_metadata_value if rs is not None else None


def parse_roi(spec, w, h):
    """'x0,y0,x1,y1' fractional ROI -> pixel (x0, y0, x1, y1), or full frame if 'none'/empty."""
    if not spec or spec.lower() == "none":
        return 0, 0, w, h
    vals = [float(v) for v in spec.split(",")]
    if len(vals) != 4:
        raise ValueError("ae-roi expects 4 comma-separated fractions x0,y0,x1,y1 or 'none'")
    x0 = max(0, min(w - 2, int(round(vals[0] * w))))
    y0 = max(0, min(h - 2, int(round(vals[1] * h))))
    x1 = max(x0 + 2, min(w, int(round(vals[2] * w))))
    y1 = max(y0 + 2, min(h, int(round(vals[3] * h))))
    return x0, y0, x1, y1


def roi_stats(img, roi):
    """Subsampled ROI (median p50, saturated fraction >= 250, full-image mean)."""
    x0, y0, x1, y1 = roi
    sub = img[y0:y1:4, x0:x1:4]
    tot = int(sub.size)
    if tot == 0:
        return float("nan"), 0.0, float(img[::4, ::4].mean()) if img.size else float("nan")
    if sub.dtype == np.uint8:
        # Exact uint8 histogram median + sat in one O(N) C pass (2.3x faster than float64 np.median)
        hist = np.bincount(sub.ravel(), minlength=256)
        csum = np.cumsum(hist)
        mid = tot // 2
        if tot & 1:
            p50 = float(np.searchsorted(csum, mid + 1))
        else:
            p50 = 0.5 * (float(np.searchsorted(csum, mid)) + float(np.searchsorted(csum, mid + 1)))
        sat = float(int(hist[250:].sum())) / float(tot)
    else:
        p50 = float(np.median(sub))
        sat = float((sub >= 250).mean())
    if cv2 is not None:
        mean = float(cv2.mean(img[::4, ::4])[0])
    else:
        mean = float(img[::4, ::4].mean())
    return p50, sat, mean


def roi_gradient_score(img, roi):
    """Zhang et al. (ICRA 2017) saturation-masked upper-quantile Sobel gradient energy on ::4 ROI.

    Fast (~0.22 ms laptop, ~1.5 ms Nano) opt-in HDR exposure metric (--gradient-ae): ignores
    blown-out saturated borders (>= 250 DN) and scores top-30% non-saturated structural gradients.
    """
    if cv2 is None or img is None or img.size == 0:
        return float("nan")
    x0, y0, x1, y1 = roi
    sub = img[y0:y1:4, x0:x1:4]
    if sub.shape[0] < 3 or sub.shape[1] < 3:
        return float("nan")
    gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    sat = cv2.dilate((sub >= 250).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gmag[sat] = 0.0
    flat = np.sort(gmag.ravel())
    k0 = int(0.70 * flat.size)
    return float(flat[k0:].mean()) if k0 < flat.size else 0.0


def _ros_stamp(t):
    """Convert float seconds -> ROS 2 (int32 sec, uint32 nanosec in [0, 999999999])."""
    if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0.0:
        return 0, 0
    sec = int(math.floor(t))
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1000000000:
        sec += nsec // 1000000000
        nsec = nsec % 1000000000
    elif nsec < 0:
        nsec = 0
    if sec > 2147483647:
        sec = 2147483647
    return sec, nsec


def _atomic_write_text(path, text):
    """Write text atomically via sibling temp file + os.replace."""
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


class _ImageBuf(object):
    """Pre-allocated sensor_msgs/Image + backing array('B') + NumPy view.

    Reusing one Image per stream eliminates per-frame >128 KB mmap/munmap page faults on Jetson Nano
    and lets ToneMapper write straight into Image.data without a final full-frame copy. Safe with
    rclpy because Publisher.publish() copies out synchronously before returning."""

    def __init__(self, img_cls, width, height, frame_id, encoding, bpp):
        self._img_cls = img_cls
        self.frame_id = frame_id
        self.encoding = encoding
        self.width = self.height = self.bpp = 0
        self.msg = None
        self._arr = None
        self.mv = None
        self.view = None
        self._alloc(width, height, bpp)

    def _alloc(self, width, height, bpp):
        self.width, self.height, self.bpp = int(width), int(height), int(bpp)
        m = self._img_cls()
        m.header.frame_id = self.frame_id
        m.height = self.height
        m.width = self.width
        m.encoding = self.encoding
        m.step = self.width * self.bpp
        m.data = array.array("B", b"\x00" * (self.width * self.height * self.bpp))
        # Always bind views to m.data (not the temporary array passed in): ROS 2 Jazzy's setter copies
        # into a new array('B') when _check_fields=False, while Humble stores it directly.
        buf = m.data
        self.msg = m
        self._arr = buf
        self.mv = memoryview(buf)
        dt = np.uint16 if self.bpp == 2 else np.uint8
        self.view = np.frombuffer(buf, dtype=dt).reshape((self.height, self.width))

    def ensure(self, width, height, bpp=None):
        b = self.bpp if bpp is None else int(bpp)
        if int(width) != self.width or int(height) != self.height or b != self.bpp:
            self._alloc(width, height, b)
        return self.view

    def stamp(self, t):
        sec, nsec = _ros_stamp(t)
        self.msg.header.stamp.sec = sec
        self.msg.header.stamp.nanosec = nsec
        return self.msg

    def fill_from(self, src_buf, t, width=None, height=None):
        if width is not None and height is not None:
            self.ensure(width, height)
        try:
            src_mv = memoryview(src_buf).cast("B")
        except TypeError:
            src_mv = memoryview(np.ascontiguousarray(src_buf)).cast("B")
        if len(src_mv) != len(self.mv):
            src_mv = memoryview(np.ascontiguousarray(src_buf)).cast("B")
        self.mv[:] = src_mv
        return self.stamp(t)


class ToneMapper:
    """Exposure-compensated log tone curve (256-entry uint8 LUT) with gain-scaled dark read-noise
    quadratic toe, optional mild post-LUT CLAHE (default 1.2, replacing OpenVINS's CLAHE(10.0)
    which amplified gain-248 dark shot noise into 4000+ FAST corners/frame in log85), and
    compact specular glare soft-clamp (>= 248 DN, < 5% frame area so sunlit doorways stay crisp)."""

    def __init__(self, black=16.5, c=8.0, headroom=16.0, noise_floor_dn=4.0, alpha=0.04, max_step=0.12,
                 clahe_clip=1.2, glare_thr=248.0, glare_max_frac=0.05):
        self.black = float(black)
        self.c = float(c)
        self.headroom = float(headroom)
        self.noise_floor_dn = float(noise_floor_dn)
        for name, val in (("c", self.c), ("headroom", self.headroom), ("noise_floor_dn", self.noise_floor_dn)):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("ToneMapper %s must be finite and > 0 (got %r)" % (name, val))
        self.alpha = float(alpha)
        self.max_step = float(max_step)
        self.clahe_clip = float(clahe_clip)
        self.glare_thr = float(glare_thr)
        self.glare_max_frac = float(glare_max_frac)
        for name, val in (("black", self.black), ("max_step", self.max_step),
                          ("clahe_clip", self.clahe_clip), ("glare_thr", self.glare_thr)):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("ToneMapper %s must be finite and >= 0 (got %r)" % (name, val))
        if not math.isfinite(self.glare_max_frac) or not (0.0 <= self.glare_max_frac <= 1.0):
            raise ValueError("ToneMapper glare_max_frac must be finite and in [0, 1] (got %r)" % (self.glare_max_frac,))
        if not math.isfinite(self.alpha) or not (0.0 <= self.alpha <= 1.0):
            raise ValueError("ToneMapper alpha must be finite and in [0, 1] (got %r)" % (self.alpha,))
        self._clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8)) if (
            cv2 is not None and self.clahe_clip > 0.0) else None
        self._glare_k = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
                         if cv2 is not None else np.ones((21, 21), np.uint8))
        self._glare_ring_k = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                              if cv2 is not None else np.ones((15, 15), np.uint8))
        self._glare_k_q = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                           if cv2 is not None else np.ones((7, 7), np.uint8))
        self._glare_ring_k_q = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                                if cv2 is not None else np.ones((5, 5), np.uint8))
        self._buf_lut = None
        self._buf_glare = None
        self.log_ref = None
        self._v = np.arange(256, dtype=np.float32)
        self._denom = max(math.log1p(self.c * self.headroom), 1e-6)

    def reset(self):
        self.log_ref = None

    def lut(self, p50_roi, exp_us, gain, have_md=True):
        """Build 256-entry uint8 LUT for this frame from raw ROI median + hardware exposure/gain."""
        exp_val = float(exp_us)
        gain_val = float(gain)
        eg_raw = exp_val * gain_val if (math.isfinite(exp_val) and math.isfinite(gain_val)) else float("nan")
        md_ok = bool(have_md and math.isfinite(eg_raw) and exp_val > 0.0 and gain_val > 0.0 and eg_raw > 0.0)
        eg = max(eg_raw, 1.0) if md_ok else 1.0
        p50_val = float(p50_roi)
        if not math.isfinite(p50_val):
            p50_val = (self.black + self.noise_floor_dn) if self.log_ref is None else None
        if p50_val is not None:
            sig_med = max(p50_val - self.black, self.noise_floor_dn)
            ratio_med = sig_med / eg
            if not math.isfinite(ratio_med) or ratio_med <= 0.0:
                ratio_med = self.noise_floor_dn
            log_med = max(-50.0, min(50.0, math.log(ratio_med)))
            if self.log_ref is None:
                self.log_ref = log_med
            else:
                diff = log_med - self.log_ref
                # Pure AE steps leave (sig_med / eg) constant (diff ~ 0) -> zero brightness jump for KLT.
                # Genuine doorway lighting changes (e.g. 100x indoor->sunlight) move log_med -> adapt
                # smoothly and clamp |diff| <= 2.0 nats (~7.4x) so frame 1 never whites out or blacks out.
                a = self.alpha if abs(diff) < 0.7 else (0.15 if abs(diff) < 1.5 else 0.25)
                cap = self.max_step if abs(diff) < 1.5 else 0.30
                delta = max(-cap, min(cap, a * diff))
                self.log_ref += delta
                if log_med - self.log_ref > 2.0:
                    self.log_ref = log_med - 2.0
                elif self.log_ref - log_med > 2.0:
                    self.log_ref = log_med + 2.0
                self.log_ref = max(-50.0, min(50.0, self.log_ref))
        rad_ref = math.exp(self.log_ref)
        scale = max(rad_ref, self.noise_floor_dn / eg, 1e-12)
        raw = np.maximum(self._v - self.black, 0.0)
        g_norm = max(0.0, min(1.0, (gain_val - 16.0) / 232.0)) if md_ok else 0.5
        knee_dn = 1.0 + 3.2 * g_norm
        raw_toe = np.where(raw < knee_dn, (raw * raw) / max(knee_dn, 1e-6), raw)
        sig = raw_toe / eg
        y = np.log1p(self.c * (sig / scale)) / self._denom
        y = np.where(np.isfinite(y), y, 0.0)
        return np.clip(np.rint(y * 255.0), 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def apply(img_u8, lut, dst=None):
        if cv2 is not None:
            if dst is not None and dst.shape == img_u8.shape and dst.dtype == np.uint8:
                cv2.LUT(img_u8, lut, dst=dst)
                return dst
            return cv2.LUT(img_u8, lut)
        out = lut[img_u8]
        if dst is not None and dst.shape == out.shape and dst.dtype == out.dtype:
            np.copyto(dst, out)
            return dst
        return out

    def process(self, img_u8, lut, dst=None):
        shape = img_u8.shape
        use_dst = (dst is not None and dst.shape == shape and dst.dtype == np.uint8)
        if img_u8.size == 0:
            return dst if use_dst else np.empty(shape, dtype=np.uint8)
        if cv2 is not None:
            out = dst if use_dst else np.empty(shape, dtype=np.uint8)
            if self._clahe is not None:
                if self._buf_lut is None or self._buf_lut.shape != shape:
                    self._buf_lut = np.empty(shape, dtype=np.uint8)
                cv2.LUT(img_u8, lut, dst=self._buf_lut)
                self._clahe.apply(self._buf_lut, dst=out)
            else:
                cv2.LUT(img_u8, lut, dst=out)
            if 0.0 < self.glare_thr <= 255.0:
                if self._buf_glare is None or self._buf_glare.shape != shape:
                    self._buf_glare = np.empty(shape, dtype=np.uint8)
                # uint8 >= glare_thr  <=>  uint8 > ceil(glare_thr) - 1 (exact match, SIMD NEON)
                thr = float(int(math.ceil(self.glare_thr)) - 1)
                cv2.threshold(img_u8, thr, 255, cv2.THRESH_BINARY, dst=self._buf_glare)
                n_glare = cv2.countNonZero(self._buf_glare)
                if 0 < n_glare < int(self.glare_max_frac * img_u8.size):
                    # Ring-median fill + feathered Gaussian alpha over tight glare bbox:
                    # eliminates artificial FAST glare-rim corners while running morphology/blur at
                    # 1/4 scale (ROI >= 16 px) + integer uint16 blend so Nano ARM64 stays well inside
                    # the 66.7 ms 15 fps stereo budget (12-18 ms/img vs 69.8 ms/img full-res float32).
                    h, w = shape[:2]
                    x, y, bw, bh = cv2.boundingRect(self._buf_glare)
                    y0 = max(0, y - 40)
                    y1 = min(h, y + bh + 40)
                    x0 = max(0, x - 40)
                    x1 = min(w, x + bw + 40)
                    gm_roi = self._buf_glare[y0:y1, x0:x1]
                    o_roi = out[y0:y1, x0:x1]
                    rh, rw = gm_roi.shape[:2]
                    if rh >= 16 and rw >= 16:
                        sh = max(4, (rh + 3) // 4)
                        sw = max(4, (rw + 3) // 4)
                        g_sm = cv2.resize(gm_roi, (sw, sh), interpolation=cv2.INTER_AREA)
                        _, g_sm = cv2.threshold(g_sm, 0, 255, cv2.THRESH_BINARY)
                        in_sm = cv2.dilate(g_sm, self._glare_k_q)
                        out_sm = cv2.dilate(in_sm, self._glare_ring_k_q)
                        ring_sm = (out_sm > 0) & (in_sm == 0)
                        o_sm = cv2.resize(o_roi, (sw, sh), interpolation=cv2.INTER_NEAREST)
                        fill_val = int(np.median(o_sm[ring_sm])) if ring_sm.any() else 128
                        a_sm = cv2.GaussianBlur(in_sm, (7, 7), 1.75)
                        a_u8 = cv2.resize(a_sm, (rw, rh), interpolation=cv2.INTER_LINEAR)
                        nz = a_u8 > 0
                        if nz.any():
                            av = a_u8[nz].astype(np.uint16)
                            ov = o_roi[nz].astype(np.uint16)
                            o_roi[nz] = ((ov * (255 - av) + fill_val * av + 127) // 255).astype(np.uint8)
                    else:
                        inner = cv2.dilate(gm_roi, self._glare_k)
                        outer = cv2.dilate(inner, self._glare_ring_k)
                        ring = (outer > 0) & (inner == 0)
                        fill_val = int(np.median(o_roi[ring])) if ring.any() else 128
                        alpha = cv2.GaussianBlur(inner.astype(np.float32) * (1.0 / 255.0), (29, 29), 7.0)
                        o_roi[:] = np.clip(
                            o_roi.astype(np.float32) * (1.0 - alpha) + float(fill_val) * alpha,
                            0.0, 255.0,
                        ).astype(np.uint8)
            return out
        out = self.apply(img_u8, lut, dst=dst)
        if 0.0 < self.glare_thr <= 255.0 and int(img_u8.max()) >= self.glare_thr:
            glare = img_u8 >= self.glare_thr
            n_glare = int(np.count_nonzero(glare))
            if 0 < n_glare < int(self.glare_max_frac * img_u8.size):
                np.copyto(out, np.minimum(out, np.uint8(200)), where=glare)
        return out


class AutoExposure:
    """Exposure/gain controller, see the module docstring. update() runs per frame in the publish
    loop and only decides; the writer thread talks to the camera."""

    def __init__(self, a, sensor_fn, lock):
        self.a = a
        self.sensor_fn = sensor_fn  # -> the current depth sensor (changes when the camera is reopened)
        self.lock = lock            # shared with Camera._configure
        for name in ("ae_exp_min", "ae_exp_knee", "ae_exp_max", "ae_gain_base", "ae_gain_max"):
            val = float(getattr(a, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("AutoExposure %s must be finite and > 0 (got %r)" % (name, val))
        self.b_min = float(a.ae_exp_min) * float(a.ae_gain_base)
        self.b_max = max(self.b_min, float(a.ae_exp_max) * float(a.ae_gain_max))
        # Start mid-indoor (~12 ms x 64) so indoor scenes are immediately trackable and reach any
        # extreme (bright sun or pitch-dark hall) in 1-2 writes.
        self.cmd = (int(round(a.ae_exp_min)), int(round(a.ae_gain_base)))
        self.cmd = self.split(a.ae_exp_knee * max(a.ae_gain_base, 64.0))
        self.t_cmd = None
        self.writes = 0
        self.write_ms = 0.0
        self.t_busy = 0.0
        self.t_done = 0.0
        self._writing = False
        self._stop = False
        self.oor_streak = 0
        self._grad_prev_b = None
        self._grad_prev_score = None
        self._grad_boost = 1.0
        self.ev = threading.Event()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        self.ev.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def is_writing(self, now=None, settle_s=0.18):
        """True while a hardware exposure write is active or settling (monotonic clock, deadlock-free)."""
        if self._writing:
            return True
        if self.t_done <= 0.0:
            return False
        t = time.monotonic() if now is None else float(now)
        return 0.0 <= (t - self.t_done) < settle_s

    def split(self, b):
        """Brightness exposure x gain -> (exposure us, gain), exposure rises first at gain_base."""
        a = self.a
        if not isinstance(b, (int, float)) or not math.isfinite(b):
            return self.cmd
        b = min(max(b, self.b_min), self.b_max)
        if b <= a.ae_exp_knee * a.ae_gain_base:
            return int(round(b / a.ae_gain_base)), int(a.ae_gain_base)
        if b <= a.ae_exp_knee * a.ae_gain_max:
            return int(a.ae_exp_knee), int(round(b / a.ae_exp_knee))
        return int(round(b / a.ae_gain_max)), int(a.ae_gain_max)

    def update(self, p50_roi, sat_roi, exp_act, gain_act, grad_score=None):
        """One frame's ROI median grey, ROI clipped fraction and the exposure/gain it was taken with.

        When a.gradient_ae is True (opt-in --gradient-ae), grad_score (Zhang ICRA 2017 Sobel
        quantile) adapts a bounded target boost [0.70, 2.20] to maximize dark-wall VIO features
        in HDR doorways while preserving the highlight saturation guard.
        """
        if not (math.isfinite(p50_roi) and math.isfinite(sat_roi)
                and math.isfinite(exp_act) and math.isfinite(gain_act)
                and exp_act > 0.0 and gain_act > 0.0):
            return
        a = self.a
        now = time.monotonic()
        e_c, g_c = self.cmd
        shown = abs(exp_act - e_c) <= max(2, 0.01 * e_c) and abs(gain_act - g_c) <= 1
        if not shown and self.t_cmd is not None and 0.0 <= (now - self.t_cmd) < 0.8:
            return  # the last write is not in the frames yet
        alt = getattr(a, "alternate", False)
        sat_lim = 0.12 if alt else a.ae_sat_max
        eff_target = float(a.ae_target)
        if getattr(a, "gradient_ae", False) and grad_score is not None and math.isfinite(grad_score):
            cur_b = exp_act * gain_act
            if self._grad_prev_b is not None and self._grad_prev_score is not None:
                db = cur_b - self._grad_prev_b
                dg = grad_score - self._grad_prev_score
                if abs(db) > 0.05 * max(self._grad_prev_b, 1.0):
                    # Step followed gradient slope: climb toward higher non-saturated gradient energy
                    step_dir = 1.0 if (db * dg >= 0.0) else -1.0
                    up_k = 1.22 if not alt else 1.15
                    self._grad_boost = min(2.25, max(0.70, self._grad_boost * (up_k if step_dir > 0 else 0.90)))
                elif grad_score < 22.0 and sat_roi < sat_lim:
                    # Low structural gradient energy in dark indoor scene -> probe upward past deadband
                    self._grad_boost = min(2.25, self._grad_boost * 1.25)
            elif grad_score < 22.0 and sat_roi < sat_lim:
                self._grad_boost = min(2.25, self._grad_boost * 1.25)
            self._grad_prev_b = cur_b
            self._grad_prev_score = float(grad_score)
            eff_target = min(175.0, max(BLACK + 8.0, BLACK + (a.ae_target - BLACK) * self._grad_boost))
        sig = p50_roi - BLACK
        ratio = 4.0 if sig < 1 else (eff_target - BLACK) / sig
        if not math.isfinite(ratio) or ratio <= 0.0:
            return
        # Hysteresis highlight guard (stops lamp limit-cycle oscillation: 37 writes/5 s on 2026-12-03).
        # Faster indoor<->sunlight transition (log32 2026-12-19: 12000->538 us previously took 4.2 s down
        # and 7+ s back up indoors because sat_roi capped down-step at 0.65-0.75x and ratio 2.5 < 3.0 was non-urgent).
        if sat_roi > sat_lim:
            ratio = min(ratio, 0.45 if sat_roi > 0.25 else 0.65)
            self._grad_boost = max(0.70, self._grad_boost * 0.85)
        elif sat_roi > 0.5 * sat_lim and ratio > 1.0:
            ratio = 1.0
        urgent = (ratio > 2.0 or ratio < 0.50 or sat_roi > 0.15)
        if alt:
            # Photometric Log LUT absorbs +/-2.2x seamlessly at 15 Hz -> hardware writes only when
            # light genuinely moves outside [0.45x .. 2.20x] for 3 consecutive clean frames (0.2 s),
            # preventing mid-yaw-turn AE hunting while keeping immediate urgent response on doorways.
            if 0.45 < ratio < 2.20 and not urgent:
                self.oor_streak = 0
                return
            gap = 0.5 if urgent else a.alt_ae_gap
            if self.t_cmd is not None and 0.0 <= (now - self.t_cmd) < gap:
                return
            if not urgent:
                self.oor_streak += 1
                if self.oor_streak < 3:
                    return
            step = 4.0 if urgent else 2.5
        else:
            if 0.85 < ratio < 1.18:
                self.oor_streak = 0
                return
            step = 2.0 if urgent else 1.25
        ratio = min(max(ratio, 1.0 / step), step)
        new = self.split(exp_act * gain_act * ratio)
        if abs(new[0] - e_c) <= max(2, 0.01 * e_c) and abs(new[1] - g_c) <= 1:
            self.oor_streak = 0
            return  # at a limit
        self.oor_streak = 0
        self.cmd = new
        self.t_cmd = now
        self.ev.set()

    def _writer(self):
        done = (None, None)
        while not self._stop:
            self.ev.wait()
            self.ev.clear()
            if self._stop:
                break
            e, g = self.cmd
            try:
                with self.lock:
                    s = self.sensor_fn()
                    if s is None:
                        continue
                    t0 = time.monotonic()
                    self.t_busy = t0
                    self._writing = True
                    alt = getattr(self.a, "alternate", False)
                    try:
                        try:
                            if alt:
                                # fw 5.17.0.10: writing exp/gain with emitter_on_off=1 fails; off -> exp -> on
                                # (< 60 ms) left emitter_on_off stuck on forever (2026-12-04). Turning
                                # emitter_enabled=0 during the write keeps frames clean for VIO and reliably
                                # resumes 15/15 Hz alternation (10/10 stress writes: 0 leaks, 0 stuck, 0 drops).
                                s.set_option(rs.option.emitter_on_off, 0)
                                s.set_option(rs.option.emitter_enabled, 0)
                            if e != done[0]:
                                s.set_option(rs.option.exposure, float(e))
                            if g != done[1]:
                                s.set_option(rs.option.gain, float(g))
                        finally:
                            if alt:
                                s.set_option(rs.option.emitter_enabled, 1)
                                s.set_option(rs.option.emitter_on_off, 1)
                        self.write_ms = (time.monotonic() - t0) * 1e3
                    finally:
                        self._writing = False
                        self.t_done = time.monotonic()
                done = (e, g)
                self.writes += 1
            except RuntimeError as ex:  # camera gone mid-write: the reopen applies self.cmd
                done = (None, None)
                print("exposure write failed: %s" % ex, flush=True)


def kalibr_yaml(intr, baseline_m, topic_l, topic_r, R_ci, timeshift=0.0):
    """OpenVINS kalibr_imucam_chain.yaml text. R_ci: 3x3 camera(left)-from-IMU rotation, rows."""
    def cam(name, tx, topic, overlap):
        rows = []
        for i in range(3):
            # T_cam_imu = [R_ci | t]; cameras sit at the IMU origin except for the stereo baseline
            t = tx if i == 0 else 0.0
            rows.append("    - [%s, %.5f]" % (", ".join("%.6f" % v for v in R_ci[i]), t))
        rows.append("    - [0.0, 0.0, 0.0, 1.0]")
        return "\n".join([
            "%s:" % name,
            "  T_cam_imu:",
            "\n".join(rows),
            "  cam_overlaps: [%d]" % overlap,
            "  camera_model: pinhole",
            "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]",
            "  distortion_model: radtan",
            "  intrinsics: [%.4f, %.4f, %.4f, %.4f]" % (intr.fx, intr.fy, intr.ppx, intr.ppy),
            "  resolution: [%d, %d]" % (intr.width, intr.height),
            "  rostopic: %s" % topic,
            "  timeshift_cam_imu: %.4f" % timeshift,
        ])
    head = ("%%YAML:1.0\n"
            "# Written by real/jetson/rs_ir_pub.py --write-calib from the D430's factory calibration.\n"
            "# IR streams are rectified: no distortion, right camera %.1f mm along +x of the left.\n"
            "# T_cam_imu rotation from --imu-rot, timeshift_cam_imu from --timeshift (t_imu = t_cam + shift);\n"
            "# translation of the FC IMU vs the camera not measured (0).\n" % (baseline_m * 1000))
    # right camera: p_r = p_l - [b,0,0]  ->  t_r = t_l - b
    return head + cam("cam0", 0.0, topic_l, 1) + "\n" + cam("cam1", -baseline_m, topic_r, 0) + "\n"


ROTATIONS = {
    # camera optical frame (x right, y down, z forward) from FC body FRD, by where the FC's
    # forward arrow points as seen from behind the camera. FC level, camera level.
    "fwd": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],      # FC x = camera forward
    "back": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],   # FC x = camera backward
    "right": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],   # FC x = camera's right
    "left": [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],    # FC x = camera's left
    # Kakute drone (payload design, user-confirmed 2026-12-02): camera faces the nose, pitched 12 deg
    # down about its own x axis. Rows: x_c = body y; y_c = -sin12 x + cos12 z; z_c = cos12 x + sin12 z.
    # (cam_tilt_check.py's floor fit gave 11.7 deg once, but 9-20 deg over the shiny hall floor.)
    "fwd_down12": [[0, 1, 0], [-0.20791, 0, 0.97815], [0.97815, 0, 0.20791]],
}
# Measured, already camera-from-FLU (the /fmu_imu axes): cam_imu_check.py --solve-rotation on two
# hand-held recordings of the Omnibus F4 Pro bench FC (2026-11-18, rec_20261118_070331 / _070935,
# runs 0.4 deg apart, mean taken). 4.3 deg from the nominal "right": the FC and the camera are not
# exactly level/square on the bench.
ROTATIONS_FLU = {
    "bench": [[0.9978, -0.0470, -0.0458], [-0.0476, -0.0368, -0.9982], [0.0452, 0.9982, -0.0390]],
}


# The IMU messages OpenVINS gets are FLU (fc_mavlink_imu.py --ros flips y and z); FRD->FLU is
# diag(1,-1,-1), so R_cam_FLU = R_cam_FRD * diag(1,-1,-1): negate columns 2 and 3.
def frd_to_flu(R):
    return [[r[0], -r[1], -r[2]] for r in R]


class Camera:
    """The D430's IR pair (+ depth) through one pipeline, reopened/reset when it stops delivering."""

    def __init__(self, a):
        self.a = a
        self.want_alternate = bool(a.alternate)
        self.want_fps = int(a.fps)
        self.serial = None
        self.pipe = None
        self.ctx = None
        self.lock = threading.Lock()  # camera option writes: _configure vs the exposure writer
        self.ae = None  # AutoExposure with --exposure 0 (passive or --alt-ae own)
        self.roi = parse_roi(a.ae_roi, a.width, a.height)

    def active_device(self):
        try:
            return self.pipe.get_active_profile().get_device() if self.pipe else None
        except RuntimeError:
            return None

    def depth_sensor(self):
        dev = self.active_device()
        return dev.first_depth_sensor() if dev is not None else None

    def _apply_roi_locked(self, depth):
        """Hardware AE ROI (must be called while streaming; skips ceiling lamps and sky)."""
        if not self.camera_ae() or not self.a.ae_roi or self.a.ae_roi.lower() == "none":
            return
        x0, y0, x1, y1 = self.roi
        try:
            rs_roi = depth.as_roi_sensor()
            r = rs.region_of_interest()
            r.min_x, r.min_y, r.max_x, r.max_y = int(x0), int(y0), int(x1 - 1), int(y1 - 1)
            rs_roi.set_region_of_interest(r)
        except (RuntimeError, AttributeError) as e:
            print("WARNING: could not set hardware AE ROI (%s): %s" % (self.roi, e), flush=True)

    def _find(self, wait_s):
        """A context that sees our camera (by serial once known), waiting up to wait_s for it."""
        end = time.monotonic() + wait_s
        while True:
            ctx = rs.context()
            for d in ctx.devices:
                if self.serial is None or d.get_info(rs.camera_info.serial_number) == self.serial:
                    return ctx, d
            if time.monotonic() >= end:
                return None, None
            time.sleep(0.5)

    def _reset(self, dev):
        dev.hardware_reset()
        time.sleep(3)  # it drops off the bus; _find waits for it to come back

    def _configure(self, dev):
        with self.lock:
            self._configure_locked(dev)

    def _configure_locked(self, dev):
        a = self.a
        depth = dev.first_depth_sensor()
        # alternate: projector enabled, emitter_on_off only once streaming (set_alternate)
        for opt, val in ((rs.option.emitter_on_off, 0), (rs.option.emitter_enabled, 1 if a.alternate else 0)):
            if depth.supports(opt):
                try:
                    depth.set_option(opt, val)
                except RuntimeError as e:
                    print("could not set %s: %s" % (opt, e), flush=True)
        if self.camera_ae():
            # --alternate --alt-ae camera (legacy): on fw 5.17.0.10, emitter_on_off=1 freezes
            # hardware AE at its startup value (measured 2026-12-04). Keep setpoint + limits
            # before enable_auto_exposure for that initial 1 s settle.
            try:
                adv = rs.rs400_advanced_mode(dev)
                if adv.is_enabled():
                    c = adv.get_ae_control()
                    c.meanIntensitySetPoint = int(round(a.alt_ae_setpoint))
                    adv.set_ae_control(c)
                else:
                    print("WARNING: advanced mode off: AE setpoint left at the camera's", flush=True)
            except (RuntimeError, AttributeError) as e:
                print("could not set the AE setpoint: %s" % e, flush=True)
            depth.set_option(rs.option.enable_auto_exposure, 1)
            for opt, val in (("auto_exposure_limit_toggle", 1), ("auto_exposure_limit", a.alt_exp_max),
                             ("auto_gain_limit_toggle", 1), ("auto_gain_limit", a.ae_gain_max)):
                o = getattr(rs.option, opt, None)
                if o is not None and depth.supports(o):
                    depth.set_option(o, float(val))
                else:
                    print("WARNING: camera has no %s: its AE is not capped" % opt, flush=True)
        else:
            # never the camera's own auto exposure: --exposure 0 is AutoExposure's current command
            exp, gain = (a.exposure, a.gain) if a.exposure > 0 else self.ae.cmd
            depth.set_option(rs.option.enable_auto_exposure, 0)
            depth.set_option(rs.option.exposure, float(exp))
            depth.set_option(rs.option.gain, float(gain))
        if depth.supports(rs.option.global_time_enabled):
            depth.set_option(rs.option.global_time_enabled, 1)
        if a.alternate:
            depth.set_option(rs.option.laser_power, float(a.laser_power))
            if self.pipe is not None:  # streaming (a settings fix): ROI + alternation back on now
                self._apply_roi_locked(depth)
                depth.set_option(rs.option.emitter_on_off, 1)

    def camera_ae(self):
        return self.a.alternate and self.a.exposure <= 0 and self.a.alt_ae == "camera"

    def set_alternate(self):
        """emitter_on_off on, after the first frames (before streaming the labels came out inverted)."""
        with self.lock:
            depth = self.depth_sensor()
            if depth is None:
                raise RuntimeError("no active depth sensor for set_alternate")
            self._apply_roi_locked(depth)
            depth.set_option(rs.option.emitter_on_off, 1)

    def open(self, reset):
        """Find, optionally hardware-reset, configure and start; True once the first frames arrived."""
        try:
            return self._open(reset)
        except RuntimeError as e:  # the camera went away mid-open (librealsense raises RuntimeError)
            print("open failed: %s" % e, flush=True)
            self.close()
            return False

    def _open(self, reset):
        self.close()
        ctx, dev = self._find(30)
        if dev is None:
            print("RealSense %s not on the bus" % (self.serial or ""), flush=True)
            return False
        self.serial = dev.get_info(rs.camera_info.serial_number)
        if reset:
            print("hardware reset", flush=True)
            self._reset(dev)
            ctx, dev = self._find(30)
            if dev is None:
                print("RealSense did not come back after the hardware reset", flush=True)
                return False
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        a = self.a
        usb2_fb = False
        with self.lock:
            if usb.startswith("2") and (self.want_alternate or a.half_depth) and self.want_fps > 15:
                # 640x480 @ 30 fps IR pair + depth (36.9 MB/s) saturates the Nano's shared 480M USB 2
                # hub next to belly-cam + Wi-Fi (0.1 Hz, 75+ stalls on 2026-12-09). Drop to passive 15 fps
                # (18.4 MB/s) automatically so VIO stays at 15 Hz; restore 30 fps if USB 3 comes back.
                a.alternate = False
                a.fps = 15
                usb2_fb = True
            else:
                a.alternate = self.want_alternate
                a.fps = self.want_fps
            if a.exposure <= 0 and not self.camera_ae() and self.ae is None:
                self.ae = AutoExposure(a, self.depth_sensor, self.lock)
            self._configure_locked(dev)
        if usb2_fb:
            print("WARNING: D430 on USB %s cannot carry %d fps IR + depth on the shared 480M hub -> "
                  "falling back to passive 15 fps (replug USB 3 cable for full rate)" % (usb, self.want_fps),
                  flush=True)
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.infrared, 1, a.width, a.height, rs.format.y8, a.fps)
        cfg.enable_stream(rs.stream.infrared, 2, a.width, a.height, rs.format.y8, a.fps)
        if a.depth and not getattr(a, "stereo_sgbm", False):
            cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, a.fps)
        self.ctx = ctx  # the context that sees the device after a reset
        self.pipe = rs.pipeline(ctx)
        prof = self.pipe.start(cfg)
        try:
            self.pipe.wait_for_frames(3000)
            if a.alternate:
                # 1 s of frames first: switched on at the first frame, the camera's AE stayed at gain 16
                # whatever its setpoint (2026-12-03)
                t_on = time.monotonic() + 1.0
                while time.monotonic() < t_on:
                    self.pipe.wait_for_frames(3000)
                self.set_alternate()
        except RuntimeError:
            print("started, but no frames within 3 s", flush=True)
            self.close()
            return False
        s1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        s2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.intr = s1.get_intrinsics()
        self.baseline = abs(s2.get_extrinsics_to(s1).translation[0])
        depth_tag = (" + stereo SGBM" if getattr(a, "stereo_sgbm", False)
                     else (" + depth, projector on alternate frames" if a.alternate else " + depth")) if a.depth else ""
        print("RealSense %s fw %s on USB %s: IR pair%s %dx%d @ %d, fx %.1f, baseline %.1f mm, exposure %s us gain %s%s" % (
            dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.firmware_version), usb,
            depth_tag, self.intr.width, self.intr.height, a.fps, self.intr.fx,
            self.baseline * 1000, a.exposure or ("camera AE <= %d" % a.alt_exp_max if self.camera_ae() else "auto"),
            a.gain if a.exposure > 0 else "auto",
            ", tone-map log" if a.tone_map else ", raw linear"), flush=True)
        if a.fps > 15 and usb.startswith("2"):
            print("WARNING: %d fps on USB 2 leaves no room for Wi-Fi on the shared hub (rs_usb_check.py)" % a.fps,
                  flush=True)
        return True

    def ensure_settings(self):
        """Re-apply projector/exposure if the camera lost them; True if they had to be fixed.

        librealsense's pipeline reconnects by itself after the camera drops off the bus (reset,
        loose connector) and the frames just resume, but the camera comes back with its defaults:
        projector on, auto exposure (seen 2026-11-19), i.e. VIO would track the dot pattern."""
        if self.pipe is None:
            return False
        try:
            # Non-blocking: never stall the 30 fps capture loop for 200-334 ms behind an AE write.
            if not self.lock.acquire(blocking=False):
                return False
            try:
                if self.pipe is None:
                    return False
                dev = self.pipe.get_active_profile().get_device()
                depth = dev.first_depth_sensor() if dev is not None else None
                if depth is None:
                    return False
                bad = self._settings_bad(depth)
                if bad:
                    self._configure_locked(dev)
                return bad
            finally:
                self.lock.release()
        except RuntimeError as e:
            print("settings check failed: %s" % e, flush=True)
            return False

    def _settings_bad(self, depth):
        a = self.a
        if a.alternate:
            bad = (depth.get_option(rs.option.emitter_enabled) != 1
                   or depth.get_option(rs.option.emitter_on_off) != 1
                   or depth.get_option(rs.option.enable_auto_exposure) != (1 if self.camera_ae() else 0))
            if self.camera_ae():
                lim_opt = getattr(rs.option, "auto_exposure_limit", None)
                if lim_opt is not None and depth.supports(lim_opt):
                    bad |= abs(depth.get_option(lim_opt) - a.alt_exp_max) > 50
        else:
            bad = (depth.get_option(rs.option.emitter_enabled) != 0
                   or depth.get_option(rs.option.enable_auto_exposure) != 0)
        if a.exposure > 0:  # with AutoExposure the writer owns exposure/gain
            bad |= (abs(depth.get_option(rs.option.exposure) - a.exposure) > 1
                    or abs(depth.get_option(rs.option.gain) - a.gain) > 1)
        return bad

    def recover(self, stop):
        """Reopen until frames flow again: first a plain restart, then hardware resets, backing off."""
        attempt = 0
        while not stop():
            if self.open(reset=attempt > 0):
                return True
            attempt += 1
            time.sleep(min(attempt, 5))
        return False

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
            self.pipe = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15,
                    help="camera rate; 15 (default) is what USB 2 carries with room for Wi-Fi (docs/jetson.md)")
    ap.add_argument("--profile-ir", action="store_true", help="report IR worker stage timings every 5 seconds")
    ap.add_argument("--half-depth", action="store_true",
                    help="30 Hz passive IR trial, copy depth on alternate frames only (15 Hz on USB 3)")
    ap.add_argument("--no-depth", dest="depth", action="store_false",
                    help="IR pair only (default also publishes depth; implies --no-alternate)")
    ap.add_argument("--stereo-sgbm", action="store_true",
                    help="opt-in passive SGBM depth (Half_3WAY_ZM15_g8_sp245) from raw pre-TM IR instead "
                         "of D430 ASIC depth; OFF by default (~45-65 ms/fr est Nano CPU, unbenchmarked on Nano)")
    alt_g = ap.add_mutually_exclusive_group()
    alt_g.add_argument("--alternate", dest="alternate", action="store_true", default=None,
                       help="USB 3 (default when depth is on): 30 fps, projector on every other frame; "
                            "IR pair from the clean frames, depth from the dotted ones, 15 Hz each")
    alt_g.add_argument("--no-alternate", dest="alternate", action="store_false",
                       help="passive 15 fps with projector off (USB 2 / A/B fallback)")
    ap.add_argument("--laser-power", type=float, default=150, help="mW, with --alternate (D430 0-360, default 150)")
    ap.add_argument("--alt-ae", choices=["own", "camera"], default="own",
                    help="exposure with --alternate --exposure 0: clean-frame controller with clean-write "
                         "(default; fw 5.17 freezes camera AE once emitter_on_off=1) or legacy camera AE")
    ap.add_argument("--alt-ae-setpoint", type=float, default=2000,
                    help="camera AE target (only with --alt-ae camera; advanced mode meanIntensitySetPoint)")
    ap.add_argument("--alt-exp-max", type=float, default=14000,
                    help="us, exposure cap with --alternate (14 ms: 2.3 px blur @ 50 deg/s yaw, 81 %% depth fill)")
    ap.add_argument("--alt-ae-gap", type=float, default=1.5,
                    help="s between normal exposure writes with --alternate --alt-ae own (0.5 s urgent)")
    ap.add_argument("--ae-roi", default="0.10,0.25,0.90,0.875",
                    help="x0,y0,x1,y1 fractional ROI for AE + tone-map metering (skips ceiling lamps/sky; 'none' = full)")
    ap.add_argument("--no-tone-map", dest="tone_map", action="store_false",
                    help="publish raw linear Y8 instead of exposure-compensated log LUT")
    ap.add_argument("--tm-c", type=float, default=8.0,
                    help="log LUT contrast steepness with --tone-map")
    ap.add_argument("--tm-headroom", type=float, default=16.0,
                    help="log LUT highlight headroom factor with --tone-map")
    ap.add_argument("--tm-clahe", type=float, default=1.2,
                    help="post-LUT CLAHE clip limit with --tone-map (0 = LUT only; OpenVINS uses histogram_method NONE)")
    ap.add_argument("--tm-glare-thr", type=float, default=248.0,
                    help="raw DN threshold (>= 248) for compact specular glare soft-clamp (0 = off)")
    ap.add_argument("--tm-glare-max-frac", type=float, default=0.05,
                    help="max bright-pixel fraction for glare soft-clamp (0.05: suppresses small lamp glares without blurring sunlit doorways)")
    ap.add_argument("--exposure", type=float, default=0,
                    help="us, fixed; 0 (default) = this script's controller (module docstring)")
    ap.add_argument("--gain", type=float, default=160, help="with a fixed --exposure")
    ap.add_argument("--ae-target", type=float, default=80, help="ROI median grey the controller aims for")
    ap.add_argument("--ae-exp-min", type=float, default=50, help="us")
    ap.add_argument("--ae-exp-knee", type=float, default=12000, help="us; above it gain rises first")
    ap.add_argument("--ae-exp-max", type=float, default=16000, help="us; blur cap")
    ap.add_argument("--ae-gain-base", type=float, default=16, help="OV9282 native 1x unity gain (16)")
    ap.add_argument("--ae-gain-max", type=float, default=248)
    ap.add_argument("--ae-sat-max", type=float, default=0.08, help="ROI clipped fraction (>= 250) allowed")
    ap.add_argument("--gradient-ae", action="store_true",
                    help="opt-in Zhang et al. (ICRA 2017) gradient-weighted HDR exposure metric (default OFF)")
    ap.add_argument("--stall", type=float, default=1.0,
                    help="s without a frameset before the camera is reopened (then reset)")
    ap.add_argument("--no-reset", action="store_true", help="skip the hardware reset at start")
    ap.add_argument("--ready-file", help="write this file once the camera delivers frames (vio_bench.sh starts "
                    "OpenVINS on it instead of a fixed wait)")
    ap.add_argument("--write-calib", help="write OpenVINS kalibr_imucam_chain.yaml here and exit")
    ap.add_argument("--imu-rot", default="fwd", choices=sorted(ROTATIONS) + sorted(ROTATIONS_FLU),
                    help="where the FC's forward arrow points, seen from behind the camera, or 'bench' = "
                         "the measured rotation of the bench (ROTATIONS_FLU)")
    ap.add_argument("--timeshift", type=float, default=0.0,
                    help="s, written as timeshift_cam_imu (t_imu = t_cam + shift) with --write-calib")
    ap.add_argument("--cv-threads", type=int, default=1,
                    help="OpenCV worker threads (default 1: avoids 4-core spin-wait oversubscription on Jetson Nano; "
                         "0 = OpenCV default)")
    a = ap.parse_args()
    if cv2 is not None and a.cv_threads > 0:
        cv2.setNumThreads(a.cv_threads)
    if a.stereo_sgbm:
        if not a.depth:
            sys.exit("--stereo-sgbm requires depth (drop --no-depth)")
        if a.alternate is True:
            sys.exit("--stereo-sgbm is passive (drop --alternate)")
        if cv2 is None:
            sys.exit("--stereo-sgbm requires cv2")
        a.alternate = False
    if a.write_calib:
        a.alternate = False  # only reading factory intrinsics; skip 30 fps + 1 s emitter warmup
    elif a.alternate is None:
        a.alternate = a.depth  # default on whenever depth is enabled; off with --no-depth
    if a.alternate:
        if not a.depth:
            sys.exit("--alternate is for depth: drop --no-depth")
        if a.fps == 15:
            a.fps = 30  # 15 clean + 15 dotted
        a.ae_exp_knee = min(a.ae_exp_knee, a.alt_exp_max)
        a.ae_exp_max = min(a.ae_exp_max, a.alt_exp_max)

    if a.half_depth and (a.alternate or a.fps != 30 or not a.depth or a.stereo_sgbm):
        ap.error("--half-depth requires --no-alternate --fps 30 with ASIC depth")
    passive_stereo_depth = None
    if a.stereo_sgbm:
        import os as _os
        _d = _os.path.dirname(_os.path.abspath(__file__))
        if _d not in sys.path:
            sys.path.insert(0, _d)
        from depth_obstacle import passive_stereo_depth

    if rs is None or not len(rs.context().devices):
        sys.exit("no RealSense found (is the depth supervisor holding it? kill $(cat ~/.cache/ps4cam/startup.lock))")
    # Cap OpenCV worker pool to 2 threads on 4-core Jetson Nano: faster CLAHE (7.1 vs 8.5 ms/img)
    # and leaves 2 cores free for OpenVINS, lidar UART, and supervisor.
    if cv2 is not None and hasattr(cv2, "setNumThreads"):
        cv2.setNumThreads(2)
    cam = Camera(a)
    if a.exposure <= 0 and not cam.camera_ae():
        cam.ae = AutoExposure(a, cam.depth_sensor, cam.lock)
    tone = ToneMapper(c=a.tm_c, headroom=a.tm_headroom, clahe_clip=a.tm_clahe,
                      glare_thr=a.tm_glare_thr, glare_max_frac=a.tm_glare_max_frac) if a.tone_map else None
    # Reset on start: after the depth supervisor (or a killed run) the D430 can open fine and then
    # never deliver a frame ("Frame didn't arrive"); a hardware reset clears it (2026-11-16).
    if not cam.open(reset=not a.no_reset) and not cam.recover(lambda: False):
        sys.exit("RealSense would not start")
    intr = cam.intr
    if a.ready_file and not a.write_calib:
        try:
            _atomic_write_text(a.ready_file, "%.3f\n" % time.time())
        except OSError as e:
            print("could not write --ready-file %s: %s" % (a.ready_file, e), flush=True)

    if a.write_calib:
        R = ROTATIONS_FLU[a.imu_rot] if a.imu_rot in ROTATIONS_FLU else frd_to_flu(ROTATIONS[a.imu_rot])
        _atomic_write_text(a.write_calib, kalibr_yaml(
            intr, cam.baseline, "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw",
            R, a.timeshift))
        print("wrote", a.write_calib, flush=True)
        if cam.ae is not None:
            cam.ae.stop()
        cam.close()
        return 0

    import rclpy
    from geometry_msgs.msg import Vector3Stamped
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("rs_ir_pub")
    pubs = [node.create_publisher(Image, "/camera/infra%d/image_rect_raw" % i, 5) for i in (1, 2)]
    pub_d = node.create_publisher(Image, "/camera/depth/image_rect_raw", 5) if a.depth else None
    pub_e = node.create_publisher(Vector3Stamped, "/camera/infra1/exposure", 5)

    # Pre-allocated ROS Image messages (zero per-frame >128 KB mmap/munmap page faults on Jetson Nano).
    # m_d_alt is owned exclusively by the main capture thread; m_ir1/m_ir2/m_d_w/em_msg by ir_worker.
    m_ir1 = _ImageBuf(Image, intr.width, intr.height, "camera_infra1_optical_frame", "mono8", 1)
    m_ir2 = _ImageBuf(Image, intr.width, intr.height, "camera_infra2_optical_frame", "mono8", 1)
    m_d_alt = _ImageBuf(Image, intr.width, intr.height, "camera_infra1_optical_frame", "16UC1", 2) if pub_d else None
    m_d_w = _ImageBuf(Image, intr.width, intr.height, "camera_infra1_optical_frame", "16UC1", 2) if pub_d else None
    em_msg = Vector3Stamped()
    em_msg.header.frame_id = "camera_infra1_optical_frame"

    # health, reported every 5 s: drops = gaps in the camera's own frame counter (made by the
    # camera, lost on USB/in the driver), split = left/right from different exposures (skipped)
    n_pub = n_depth = drops = split = stalls = reopens = restarts = fixes = 0
    t_check = time.monotonic()
    t_skip = None  # monotonic deadline: frames before this were exposed with lost settings
    last_fn = None
    t_print = time.monotonic()
    t_frame = time.monotonic()
    domain = None
    stall_ms = max(1, int(a.stall * 1000))
    no_md = [False]
    exp_sum = gain_sum = mean_sum = 0.0
    # --alternate: depth fill (EMA, %) per raw metadata label, and whether the labels are flipped
    alt = {"fill": {0: None, 1: None}, "nfill": {0: 0, 1: 0}, "inv": False, "flips": 0, "nd": 0, "nc": 0,
           "same": 0, "last_m": None, "parity": False, "ns": 0}
    last_clean_t = 0.0
    last_depth_fn = None

    # Decouple clean-IR tone-mapping + ROS publishing onto a 1-slot worker thread so 30 fps
    # wait_for_frames() never misses the next 33.3 ms dotted depth frame while ToneMapper runs.
    # 3-slot pre-allocated buffer pool (1 filled by main, 1 queued, 1 processed by worker) avoids
    # per-frame >128 KB mmap/munmap page faults while guaranteeing zero shared-buffer races.
    ir_cond = threading.Condition()
    free_slots = [
        [np.empty((intr.height, intr.width), dtype=np.uint8),
         np.empty((intr.height, intr.width), dtype=np.uint8),
         (np.empty((intr.height, intr.width), dtype=np.uint16)
          if (pub_d is not None and not a.alternate and not a.stereo_sgbm) else None)]
        for _ in range(3)
    ]
    ir_q = {"profile": [], "item": None, "stop": False, "overrun": 0,
            "n_pub": 0, "n_depth_w": 0, "exp_sum": 0.0, "gain_sum": 0.0, "mean_sum": 0.0, "last_t": 0.0}

    def ir_worker():
        last_err_t = 0.0
        while True:
            with ir_cond:
                while ir_q["item"] is None and not ir_q["stop"]:
                    ir_cond.wait(0.2)
                if ir_q["stop"]:
                    return
                item, ir_q["item"] = ir_q["item"], None
                if a.profile_ir:
                    queued, start = ir_q["queued"], time.monotonic()
            slot, has_d, t_c, exp_c, gain_c, mean_c, lut_c, t_d_c = item
            try:
                if not rclpy.ok():
                    return
                img1_c, img2_c, d_arr_c = slot[0], slot[1], (slot[2] if has_d else None)
                if lut_c is not None:
                    v1 = m_ir1.ensure(img1_c.shape[1], img1_c.shape[0])
                    v2 = m_ir2.ensure(img2_c.shape[1], img2_c.shape[0])
                    if tone is not None:
                        tone.process(img1_c, lut_c, dst=v1)
                        tone.process(img2_c, lut_c, dst=v2)
                    else:
                        ToneMapper.apply(img1_c, lut_c, dst=v1)
                        ToneMapper.apply(img2_c, lut_c, dst=v2)
                    if a.profile_ir:
                        mapped = time.monotonic()
                    pubs[0].publish(m_ir1.stamp(t_c))
                    pubs[1].publish(m_ir2.stamp(t_c))
                else:
                    if a.profile_ir:
                        mapped = time.monotonic()
                    pubs[0].publish(m_ir1.fill_from(img1_c, t_c, img1_c.shape[1], img1_c.shape[0]))
                    pubs[1].publish(m_ir2.fill_from(img2_c, t_c, img2_c.shape[1], img2_c.shape[0]))
                sec_e, nsec_e = _ros_stamp(t_c)
                em_msg.header.stamp.sec = sec_e
                em_msg.header.stamp.nanosec = nsec_e
                em_msg.vector.x = float(exp_c) if math.isfinite(exp_c) else 0.0
                em_msg.vector.y = float(gain_c) if math.isfinite(gain_c) else 0.0
                em_msg.vector.z = float(mean_c) if math.isfinite(mean_c) else 0.0
                pub_e.publish(em_msg)
                nd_inc = 0
                if a.stereo_sgbm and pub_d is not None:
                    du, _ = passive_stereo_depth(img1_c, img2_c, fx=intr.fx, baseline=cam.baseline)
                    pub_d.publish(m_d_w.fill_from(du, t_c, du.shape[1], du.shape[0]))
                    nd_inc = 1
                elif d_arr_c is not None and pub_d is not None:
                    pub_d.publish(m_d_w.fill_from(d_arr_c, t_d_c, d_arr_c.shape[1], d_arr_c.shape[0]))
                    nd_inc = 1
                with ir_cond:
                    if a.profile_ir:
                        end = time.monotonic()
                        ir_q["profile"].append((start-queued, mapped-start, end-mapped, end-start))
                    ir_q["n_pub"] += 1
                    ir_q["n_depth_w"] += nd_inc
                    ir_q["exp_sum"] += exp_c
                    ir_q["gain_sum"] += gain_c
                    ir_q["mean_sum"] += mean_c
                    ir_q["last_t"] = t_c
            except Exception as ex:
                if not rclpy.ok():
                    return
                now_e = time.monotonic()
                if now_e - last_err_t >= 5.0:
                    last_err_t = now_e
                    print("ir_worker frame error (continuing): %s" % ex, flush=True)
            finally:
                with ir_cond:
                    if len(free_slots) < 4:
                        free_slots.append(slot)

    ir_thread = threading.Thread(target=ir_worker, daemon=True)
    ir_thread.start()

    def dotted(fr, fd, in_write=False):
        """True if this frameset was taken with the projector on (see --alternate)."""
        m = None
        for k in ("frame_emitter_mode", "frame_laser_power"):
            v = getattr(MD, k, None)
            if v is not None and fr.supports_frame_metadata(v):
                m = 1 if fr.get_frame_metadata(v) > 0 else 0
                break
        if in_write:
            # During clean-write (emitter_enabled=0 -> em1 -> on), do not pollute the fill EMA
            # or parity detector; em==1 still cleanly catches the 3 dotted frames after em1.
            return bool(m) != alt["inv"] if m is not None else False
        # The projector toggles every frame, so the metadata must alternate. If it does not
        # (no frame_emitter_mode, and frame_laser_power is the set power on every frame; seen
        # 2026-12-03: every frame "dotted", no IR to OpenVINS), use the frame counter's parity;
        # the fill check below then finds the phase.
        alt["same"] = alt["same"] + 1 if m is not None and m == alt["last_m"] else 0
        alt["last_m"] = m
        if m is None or alt["same"] >= 30:  # 1 s: longer than an exposure write burst (~4 frames)
            if not alt["parity"]:
                alt["parity"] = True
                print("alternate: emitter metadata %s - labelling by frame-number parity" % (
                    "missing" if m is None else "does not alternate"), flush=True)
            m = fr.get_frame_number() % 2
        if fd:
            sub_d = np.asanyarray(fd.get_data())[::8, ::8]
            fill = float(np.count_nonzero(sub_d)) * (100.0 / float(max(1, sub_d.size)))
            e = alt["fill"][m]
            alt["fill"][m] = fill if e is None else 0.9 * e + 0.1 * fill
            alt["nfill"][m] += 1
            f0, f1_ = alt["fill"][0], alt["fill"][1]
            # Require >= 15 samples per label (1 s), >= 20 % active fill, and > 8 pp separation so
            # blank/low-fill indoor views (e.g. 21 vs 17 % in log86) never flip clean/dotted labels.
            if (f0 is not None and f1_ is not None
                    and alt["nfill"][0] >= 15 and alt["nfill"][1] >= 15
                    and max(f0, f1_) >= 20.0):
                inv = f0 > f1_ + 8.0 if not alt["inv"] else not (f1_ > f0 + 8.0)
                if inv != alt["inv"]:
                    alt["inv"], alt["flips"] = inv, alt["flips"] + 1
                    print("alternate: frames labelled %s fill more (%.0f vs %.0f %%): labels %s" % (
                        "clean" if inv else "dotted", max(f0, f1_), min(f0, f1_), "flipped" if inv else "as reported"),
                        flush=True)
        return bool(m) != alt["inv"]

    def exposure_of(fr):
        """(exposure us, gain, have_md) this frame was taken with: camera metadata, else set values."""
        if (MD is not None
                and fr.supports_frame_metadata(MD.actual_exposure)
                and fr.supports_frame_metadata(MD.gain_level)):
            ev = float(fr.get_frame_metadata(MD.actual_exposure))
            gv = float(fr.get_frame_metadata(MD.gain_level))
            if math.isfinite(ev) and math.isfinite(gv) and ev > 0.0 and gv > 0.0:
                return ev, gv, True
        if not no_md[0]:
            no_md[0] = True
            print("WARNING: no exposure metadata - stamping from the set exposure", flush=True)
        if a.exposure > 0:
            return float(a.exposure), float(a.gain), False
        if cam.ae is not None:
            return float(cam.ae.cmd[0]), float(cam.ae.cmd[1]), False
        return float(a.alt_exp_max if a.alternate else a.ae_exp_knee), float(a.ae_gain_base), False
    try:
        while rclpy.ok():
            try:
                fs = cam.pipe.wait_for_frames(stall_ms)
            except RuntimeError:
                stalls += 1
                print("no frames for %.1f s - reopening the camera" % (time.monotonic() - t_frame), flush=True)
                if not cam.recover(lambda: not rclpy.ok()):
                    break
                if tone is not None:
                    tone.reset()
                reopens += 1
                last_fn = None
                domain = None
                last_clean_t = 0.0
                alt["same"] = 0
                alt["last_m"] = None
                t_frame = time.monotonic()
                continue
            now = time.monotonic()
            if now - t_frame > a.stall:  # a gap librealsense bridged itself (its own reconnect)
                stalls += 1
            t_frame = now
            f1, f2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
            if not f1 or not f2:
                split += 1
                continue
            fn1, fn2 = f1.get_frame_number(), f2.get_frame_number()
            if fn1 != fn2:
                split += 1
                continue
            if last_fn is not None:
                if fn1 == last_fn:
                    continue
                if fn1 > last_fn + 1:
                    drops += fn1 - last_fn - 1
                elif fn1 < last_fn:  # counter restarted: the camera was reset/re-plugged underneath us
                    restarts += 1
                    print("camera restarted underneath (frame %d after %d) - re-applying settings" % (fn1, last_fn),
                          flush=True)
                    t_check = None
            last_fn = fn1
            in_write = (cam.ae is not None and cam.ae.is_writing(now))
            if (t_check is None or now - t_check >= 2.0) and not in_write:
                t_check = now
                if cam.ensure_settings():
                    fixes += 1
                    t_skip = now + 0.3
                    print("camera settings were lost (projector/exposure) - re-applied", flush=True)
            if t_skip is not None and now < t_skip:
                continue
            if domain is None:
                domain = f1.get_frame_timestamp_domain()
                print("timestamp domain:", domain, flush=True)
            exp_us, gain, have_md = exposure_of(f1)
            half = exp_us * 0.5e-6
            gt = domain == rs.timestamp_domain.global_time
            # global time stamps the end of the exposure: stamp its middle (module docstring)
            t_raw = f1.get_timestamp() * 1e-3 - half if gt else time.time()
            t = t_raw if (math.isfinite(t_raw) and t_raw >= 0.0) else time.time()
            if a.alternate:
                fd = fs.get_depth_frame()
                if dotted(f1, fd, in_write=in_write):
                    if fd and rclpy.ok():
                        td_raw = fd.get_timestamp() * 1e-3 - half if gt else t
                        td_ok = td_raw if (math.isfinite(td_raw) and td_raw >= 0.0) else t
                        pub_d.publish(m_d_alt.fill_from(fd.get_data(), td_ok, intr.width, intr.height))
                        n_depth += 1
                    alt["nd"] += 1
                    continue
                if in_write and 0.0 <= (t - last_clean_t) < 0.050:
                    # emitter_enabled=0 gives 30 Hz clean frames during the write: pace to <= 15 Hz
                    alt["ns"] += 1
                    continue
                alt["nc"] += 1
                last_clean_t = t
            with ir_cond:
                slot = free_slots.pop() if free_slots else [
                    np.empty((intr.height, intr.width), dtype=np.uint8),
                    np.empty((intr.height, intr.width), dtype=np.uint8),
                    None,
                ]
            r1 = np.asanyarray(f1.get_data())
            r2 = np.asanyarray(f2.get_data())
            if slot[0].shape != r1.shape:
                slot[0] = np.empty(r1.shape, dtype=r1.dtype)
            if slot[1].shape != r2.shape:
                slot[1] = np.empty(r2.shape, dtype=r2.dtype)
            np.copyto(slot[0], r1)
            np.copyto(slot[1], r2)
            has_d, t_d = False, t
            if (pub_d is not None and not a.alternate and not a.stereo_sgbm
                    and (not a.half_depth or a.fps <= 15 or last_depth_fn is None
                         or fn1 <= last_depth_fn or fn1 - last_depth_fn >= 2)):
                fd = fs.get_depth_frame()
                if fd:  # depth is in the left IR camera's frame (D4xx), 1 mm per unit, same exposure
                    last_depth_fn = fn1
                    rd = np.asanyarray(fd.get_data())
                    if slot[2] is None or slot[2].shape != rd.shape:
                        slot[2] = np.empty(rd.shape, dtype=rd.dtype)
                    np.copyto(slot[2], rd)
                    has_d = True
                    td_raw = fd.get_timestamp() * 1e-3 - half if gt else t
                    t_d = td_raw if (math.isfinite(td_raw) and td_raw >= 0.0) else t
            p50_roi, sat_roi, mean = roi_stats(slot[0], cam.roi)
            if cam.ae is not None and not in_write:
                g_score = roi_gradient_score(slot[0], cam.roi) if getattr(a, "gradient_ae", False) else None
                cam.ae.update(p50_roi, sat_roi, exp_us, gain, grad_score=g_score)
            lut = tone.lut(p50_roi, exp_us, gain, have_md=have_md) if tone is not None else None
            if not rclpy.ok():
                with ir_cond:
                    if len(free_slots) < 4:
                        free_slots.append(slot)
                break
            with ir_cond:
                if ir_q["item"] is not None:
                    old_item = ir_q["item"]
                    old_slot = old_item[0]
                    # If only the depth-bearing frames lose the worker race, keep the
                    # pending depth buffer with its original stamp for one frame period.
                    if a.half_depth and not has_d and old_item[1] and 0 < t - old_item[-1] < 0.05:
                        slot[2], old_slot[2] = old_slot[2], slot[2]
                        has_d, t_d = True, old_item[-1]
                    if len(free_slots) < 4:
                        free_slots.append(old_slot)
                    ir_q["overrun"] += 1
                ir_q["item"] = (slot, has_d, t, exp_us, gain, mean, lut, t_d)
                if a.profile_ir:
                    ir_q["queued"] = time.monotonic()
                ir_cond.notify()
            if now - t_print >= 5.0:
                with ir_cond:
                    n_pub = ir_q["n_pub"]
                    n_depth_tot = n_depth + ir_q["n_depth_w"]
                    exp_sum = ir_q["exp_sum"]
                    gain_sum = ir_q["gain_sum"]
                    mean_sum = ir_q["mean_sum"]
                    profile, ir_q["profile"] = ir_q["profile"], []
                    overrun = ir_q["overrun"]
                    t_last_ir = ir_q["last_t"] or t
                    ir_q["n_pub"] = ir_q["n_depth_w"] = 0
                    ir_q["exp_sum"] = ir_q["gain_sum"] = ir_q["mean_sum"] = 0.0
                ae = (" auto %d writes" % cam.ae.writes) if cam.ae is not None else ""
                if a.alternate:
                    f0, f1_ = alt["fill"][0], alt["fill"][1]
                    ae += ", alternate: %d clean / %d dotted / %d paced, depth fill %s / %s %% (label 0/1)%s" % (
                        alt["nc"], alt["nd"], alt["ns"], "%.0f" % f0 if f0 is not None else "-",
                        "%.0f" % f1_ if f1_ is not None else "-", ", labels flipped" if alt["inv"] else "")
                    alt["nc"] = alt["nd"] = alt["ns"] = 0
                if profile:
                    med, p95 = np.percentile(np.asarray(profile) * 1000, (50, 95), axis=0)
                    print("IR worker wall ms p50/p95: " + ", ".join(
                        "%s %.1f/%.1f" % (label, m, p)
                        for label, m, p in zip(("queue", "tone", "publish", "service"), med, p95)), flush=True)
                npub = max(n_pub, 1)
                dt_print = max(now - t_print, 1e-3)
                print("published %.1f Hz (depth %.1f), exp %.0f us gain %.0f grey %.0f%s, stamp lag %.1f ms, "
                      "dropped %d, overrun %d, split %d, stalls %d, reopens %d, restarts %d, settings fixed %d" % (
                          n_pub / dt_print, n_depth_tot / dt_print, exp_sum / npub, gain_sum / npub,
                          mean_sum / npub, ae, (time.time() - t_last_ir) * 1e3, drops, overrun, split, stalls, reopens,
                          restarts, fixes),
                      flush=True)
                n_depth, t_print = 0, now
    except KeyboardInterrupt:
        pass
    except Exception:  # SIGTERM/SIGINT shut the ROS context down mid-publish
        if rclpy.ok():
            raise
    finally:
        with ir_cond:
            ir_q["stop"] = True
            ir_cond.notify_all()
        ir_thread.join(timeout=1.0)
        if cam.ae is not None:
            cam.ae.stop()
        cam.close()
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
