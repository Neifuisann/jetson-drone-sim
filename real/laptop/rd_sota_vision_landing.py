#!/usr/bin/env python3
"""Wave-4 SOTA Precision Visual Landing & Low-Light/Glare IR Robustness A/B Benchmark.

Read-only on production files (real/jetson/*, sim/*). Compares current production
real/jetson/pad.py, real/jetson/belly_flow.py, and real/jetson/rs_ir_pub.py against
Python 3.6.9-portable SOTA upgrades inspired by:
  - AprilTag 2 & 3 (Wang & Olson IROS 2016; Krogius et al. IROS 2019):
      gradient-normal Huber-IRLS edge line-fit subpixel corner refinement,
      local per-tile surface thresholding, Hamming error correction.
  - ArUco3 (Romero-Ramirez et al. IVC 2018):
      multi-scale half-res fallback for heavy motion blur.
  - Fractal Markers (Romero-Ramirez et al. IEEE Access 2019):
      multi-anchor redundant A3 pad layout for 30-60% occlusion immunity.
  - STag (Benligiray et al. IVC 2019) & Kalaitzakis et al. (JINT 2021):
      pose stability & translation/yaw jitter evaluation.
  - Active Exposure & Specular Masking (Zhang et al. ICRA 2017; Pohl et al. FedCSIS):
      ring-feathered IR glare suppression and dynamic belly-cam specular reflection masking.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_vision_landing.py [--n-per-suite 32] [--json-out /dev/shm/tmp/sota_vision.json]
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "real", "jetson"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import belly_flow as bf  # noqa: E402
import pad as prod_pad  # noqa: E402
import rs_ir_pub  # noqa: E402
import rth_pad  # noqa: E402
from sim.ap.course import aruco_img  # noqa: E402

NANO_SCALE = 7.0  # Calibrated Cortex-A57 factor vs this laptop (#175)

# ===========================================================================
# 1. Exact DICT_4X4_50 Codebook & Hamming Distance Audit
# ===========================================================================

_BIT_WEIGHTS = (1 << np.arange(15, -1, -1, dtype=np.int32))
_DST60 = np.float32([[0, 0], [59, 0], [59, 59], [0, 59]])
_LUT_X = np.arange(256, dtype=np.float32)
_OTSU_FLAG = cv2.THRESH_BINARY + cv2.THRESH_OTSU

# 4-orientation 1D directional motion-deblur high-boost kernels (0, 45, 90, 135 deg)
# Applied ONLY to rejected 60x60 warped candidate tiles (~20 us/tile) to undo 10-20 px directional PSF smear.
_DEBLUR_KERNELS = (
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [-0.45, -0.55, 3.0, -0.55, -0.45], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, -0.45, 0, 0], [0, 0, -0.55, 0, 0], [0, 0, 3.0, 0, 0], [0, 0, -0.55, 0, 0], [0, 0, -0.45, 0, 0]], dtype=np.float32),
    np.array([[-0.45, 0, 0, 0, 0], [0, -0.55, 0, 0, 0], [0, 0, 3.0, 0, 0], [0, 0, 0, -0.55, 0], [0, 0, 0, 0, -0.45]], dtype=np.float32),
    np.array([[0, 0, 0, 0, -0.45], [0, 0, 0, -0.55, 0], [0, 0, 3.0, 0, 0], [0, -0.55, 0, 0, 0], [-0.45, 0, 0, 0, 0]], dtype=np.float32),
)

# Extended 7-marker Fractal A3 pad IDs (reuses existing 45, 16, 23 + 4 corner satellites)
# DICT_4X4_50 bit payloads verified against sim.ap.course.aruco_img at runtime!
FRACTAL_EXTRA_IDS = (7, 11, 19, 31)


def _bits_from_aruco_id(mid):
    m = aruco_img(mid, 6)
    return "".join(str(int(v // 255)) for v in m[1:5, 1:5].flat)


def build_hamming_lut(bits_dict, max_dist=1):
    """Build O(1) lookup tables for exact (d=0) and Hamming<=max_dist rotated 16-bit codes."""
    exact = {}
    codewords = []
    for mid, bstr in bits_dict.items():
        mat = np.array([1 if c == "1" else 0 for c in bstr], dtype=np.int32).reshape(4, 4)
        for rot in range(4):
            inner = np.rot90(mat, -rot)
            c_int = int(np.dot(inner.ravel(), _BIT_WEIGHTS))
            exact[c_int] = (mid, rot)
            codewords.append((mid, rot, c_int))

    # Compute exact minimum pairwise Hamming distance across all distinct codewords
    min_hd = 16
    min_pair = None
    for i in range(len(codewords)):
        for j in range(i + 1, len(codewords)):
            hd = bin(codewords[i][2] ^ codewords[j][2]).count("1")
            if hd < min_hd:
                min_hd = hd
                min_pair = (codewords[i][:2], codewords[j][:2], hd)

    hamming = {}
    collisions = 0
    for mid, rot, c_int in codewords:
        hamming[c_int] = (mid, rot, 0)
    if max_dist >= 1:
        for mid, rot, c_int in codewords:
            for b0 in range(16):
                c1 = c_int ^ (1 << b0)
                if c1 in hamming and hamming[c1][2] == 0:
                    continue
                if c1 in hamming and hamming[c1][:2] != (mid, rot):
                    collisions += 1
                    hamming[c1] = None  # ambiguous
                else:
                    hamming[c1] = (mid, rot, 1)
    if max_dist >= 2:
        for mid, rot, c_int in codewords:
            for b0 in range(16):
                for b1 in range(b0 + 1, 16):
                    c2 = c_int ^ (1 << b0) ^ (1 << b1)
                    if c2 in hamming and hamming[c2] is not None and hamming[c2][2] <= 1:
                        continue
                    if c2 in hamming and (hamming[c2] is None or hamming[c2][:2] != (mid, rot)):
                        collisions += 1
                        hamming[c2] = None
                    else:
                        hamming[c2] = (mid, rot, 2)
    # Strip any ambiguous entries
    hamming = {k: v for k, v in hamming.items() if v is not None}
    return exact, hamming, min_hd, min_pair, collisions


# ===========================================================================
# 2. Synthetic Stress Frame Generators (Real Equidistant Fisheye + A3 Pad)
# ===========================================================================

def build_fractal_a3_image(base_a3):
    """Build a 7-marker Fractal A3 pad (297x420 mm @ 10 px/mm):
    keeps exact existing ID 45 (252 mm), ID 16 (48 mm), ID 23 (48 mm, -168 mm aft)
    and adds 4 corner 44 mm satellite markers (IDs 7, 11, 19, 31) in the portrait margins:
    - Top corners (aft): y = 26..70 mm (center dy = -162 mm), x = +-105 mm from center
    - Bottom corners (fwd): y = 350..394 mm (center dy = +162 mm), x = +-105 mm from center
    Note: ID 45 spans x = [-126, +126] mm, y = [-126, +126] mm -> >= 14 mm white quiet zone!
    Returns (img_u8, marker_specs) where marker_specs[mid] = (side_mm, offset_page_x_mm, offset_page_y_mm).
    Wait: in rth_pad.render(), page_y = -168 mm corresponds to +168 mm along marker 'down' vector
    (which points toward +page_y = pad center!). Let's verify exact offset sign against ID 23!
    """
    img = base_a3.copy()
    h_mm, w_mm = 420, 297
    cx_mm, cy_mm = w_mm / 2.0, h_mm / 2.0
    side_sat = 44  # mm (7.3 mm per bit cell, clean 10+ mm quiet margin inside 297x420 A3)
    # Corner satellites sit outside ID 45 (which ends at y_rel = +-126 mm):
    # y_rel = +-168 mm (same band as ID 23 at (0, -168)), x_rel = +-104 mm (sheet edge at +-148.5 mm -> 22.5 mm margin!)
    sat_layout = [
        (7,  -104.0, -168.0),
        (11, +104.0, -168.0),
        (19, -104.0, +168.0),
        (31, +104.0, +168.0),
    ]
    # Center-from-marker offset in marker's (right, down) axes = (-x_rel, -y_rel) mm!
    # Check ID 23: placed at (x_rel=0, y_rel=-168) -> to go from ID 23 center to pad center, add +168 mm along +page_y ('down')!
    specs = {
        45: (252.0, 0.0, 0.0),
        16: (48.0, 0.0, 0.0),
        23: (48.0, 0.0, +168.0),
    }
    for mid, xr, yr in sat_layout:
        x0 = int(round((cx_mm + xr - side_sat / 2.0) * 10.0))
        y0 = int(round((cy_mm + yr - side_sat / 2.0) * 10.0))
        sz_px = int(round(side_sat * 10.0))
        img[y0:y0 + sz_px, x0:x0 + sz_px] = aruco_img(mid, sz_px)
        specs[mid] = (float(side_sat), -xr, -yr)
    return img, specs


def apply_motion_blur(img, length_px, angle_deg):
    """Exact linear directional PSF motion blur of length `length_px` pixels."""
    k = max(3, int(round(length_px)))
    if k % 2 == 0:
        k += 1
    kern = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    n_s = k * 4
    for s in np.linspace(-length_px * 0.5, length_px * 0.5, n_s):
        x = int(round(c + s * dx))
        y = int(round(c + s * dy))
        if 0 <= x < k and 0 <= y < k:
            kern[y, x] += 1.0
    tot = float(kern.sum())
    if tot > 0.0:
        kern /= tot
    return cv2.filter2D(img, -1, kern, borderType=cv2.BORDER_REPLICATE)


def apply_pad_occlusion(img, frac, rng, h_m, n_off, e_off, yaw, ray):
    """Occlude ~`frac` (0.30..0.60) of the projected A3 pad footprint with a realistic
    landing-leg bar, cable strap, or debris block (mix of dark carbon & mid-grey)."""
    out = img.copy()
    h_img, w_img = out.shape
    # Estimate pad pixel bounding box by locating bright/dark pad region relative to 148 border
    diff = np.abs(out.astype(np.int16) - 148)
    ys, xs = np.where(diff > 18)
    if ys.size < 40:
        cx, cy, bw, bh = w_img // 2, h_img // 2, w_img // 3, h_img // 3
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        bw, bh = max(24, x1 - x0), max(24, y1 - y0)

    mode = int(rng.integers(0, 3))
    val = int(rng.choice([25, 45, 95, 190]))  # carbon leg, shadow, floor grey, bright glare block
    if mode == 0:
        # Side block covering `frac` of pad width from left/right/top/bottom
        side = int(rng.integers(0, 4))
        if side == 0:
            cv2.rectangle(out, (max(0, cx - bw // 2 - 10), max(0, cy - bh // 2 - 10)),
                          (min(w_img, int(cx - bw // 2 + bw * frac)), min(h_img, cy + bh // 2 + 10)), val, -1)
        elif side == 1:
            cv2.rectangle(out, (max(0, int(cx + bw // 2 - bw * frac)), max(0, cy - bh // 2 - 10)),
                          (min(w_img, cx + bw // 2 + 10), min(h_img, cy + bh // 2 + 10)), val, -1)
        elif side == 2:
            cv2.rectangle(out, (max(0, cx - bw // 2 - 10), max(0, cy - bh // 2 - 10)),
                          (min(w_img, cx + bw // 2 + 10), min(h_img, int(cy - bh // 2 + bh * frac))), val, -1)
        else:
            cv2.rectangle(out, (max(0, cx - bw // 2 - 10), max(0, int(cy + bh // 2 - bh * frac))),
                          (min(w_img, cx + bw // 2 + 10), min(h_img, cy + bh // 2 + 10)), val, -1)
    elif mode == 1:
        # Diagonal bar / landing leg crossing the pad with width matching `frac` area
        ang = float(rng.uniform(0.0, math.pi))
        dx, dy = math.cos(ang) * max(bw, bh), math.sin(ang) * max(bw, bh)
        ox = int(rng.uniform(-0.2, 0.2) * bw)
        oy = int(rng.uniform(-0.2, 0.2) * bh)
        thick = max(6, int(round(min(bw, bh) * frac * 0.95)))
        cv2.line(out, (int(cx + ox - dx), int(cy + oy - dy)),
                 (int(cx + ox + dx), int(cy + oy + dy)), val, thick)
    else:
        # Corner/edge notch circle covering `frac` of pad area
        rad = max(8, int(round(math.sqrt(bw * bh * frac / math.pi))))
        ox = int(rng.choice([-1, 1]) * rng.uniform(0.15, 0.45) * bw)
        oy = int(rng.choice([-1, 1]) * rng.uniform(0.15, 0.45) * bh)
        cv2.circle(out, (cx + ox, cy + oy), rad, val, -1)
    return out


def apply_specular_glare(img, rng, kind="spot"):
    """Add harsh indoor ceiling-lamp specular glare (saturating to 255 DN) +/- hard shadow."""
    f = img.astype(np.float32)
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "shadow_glare":
        # Hard shadow across half the pad + glare hotspot on sunlit side
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        cx = w * 0.5 + float(rng.uniform(-40, 40))
        cy = h * 0.5 + float(rng.uniform(-30, 30))
        proj = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        shad = 0.28 + 0.72 / (1.0 + np.exp(np.clip(-proj / 4.0, -40.0, 40.0)))
        f *= shad
        gx = cx + math.cos(ang) * float(rng.uniform(25, 75))
        gy = cy + math.sin(ang) * float(rng.uniform(25, 65))
        sig = float(rng.uniform(22.0, 45.0))
        f += float(rng.uniform(170.0, 250.0)) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sig * sig))
    elif kind == "strip":
        # Overhead fluorescent tube reflection bar crossing the pad
        ang = float(rng.uniform(0.0, math.pi))
        cx = w * 0.5 + float(rng.uniform(-50, 50))
        cy = h * 0.5 + float(rng.uniform(-40, 40))
        d_perp = (xx - cx) * (-math.sin(ang)) + (yy - cy) * math.cos(ang)
        d_par = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        sig_w = float(rng.uniform(10.0, 22.0))
        sig_l = float(rng.uniform(70.0, 140.0))
        f += float(rng.uniform(190.0, 260.0)) * np.exp(-(d_perp ** 2) / (2.0 * sig_w ** 2) - (d_par ** 2) / (2.0 * sig_l ** 2))
    else:
        # 1-2 intense circular specular spotlights saturating to 255 DN
        for _ in range(int(rng.integers(1, 3))):
            gx = w * 0.5 + float(rng.uniform(-75, 75))
            gy = h * 0.5 + float(rng.uniform(-55, 55))
            sig = float(rng.uniform(22.0, 50.0))
            f += float(rng.uniform(180.0, 270.0)) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sig * sig))
    f += rng.normal(0.0, 2.0, size=f.shape).astype(np.float32)
    return np.clip(f, 0.0, 255.0).astype(np.uint8)


def apply_low_light(img, scale_frac, rng):
    """Simulate <15% dim light with realistic CMOS read noise + Poisson shot noise."""
    f = img.astype(np.float32) * float(scale_frac)
    # Dark current offset ~2 DN + Poisson shot + read noise sigma=1.6 DN
    shot = np.sqrt(np.maximum(f, 0.5)) * 0.45 * rng.normal(0.0, 1.0, size=f.shape).astype(np.float32)
    read = rng.normal(2.0, 1.4, size=f.shape).astype(np.float32)
    return np.clip(f + shot + read, 0.0, 255.0).astype(np.uint8)


def make_decoy_frames(n_per_type=40, seed=777):
    """Build hard non-pad decoy frames (concrete bright/dim, black square tiles, glare floor, dark noise)."""
    rng = np.random.default_rng(seed)
    decoys = []
    for i in range(n_per_type):
        # 1. Textured bright concrete
        b = rng.normal(145, 28, (360, 640)).astype(np.float32)
        c1 = np.clip(cv2.GaussianBlur(b, (3, 3), 0.8) +
                     cv2.GaussianBlur(rng.normal(0, 40, (360, 640)).astype(np.float32), (21, 21), 5.0),
                     0, 255).astype(np.uint8)
        decoys.append(("concrete_bright", c1))
        # 2. Textured dim concrete
        b2 = rng.normal(52, 14, (360, 640)).astype(np.float32)
        c2 = np.clip(cv2.GaussianBlur(b2, (3, 3), 0.8) +
                     cv2.GaussianBlur(rng.normal(0, 18, (360, 640)).astype(np.float32), (21, 21), 5.0),
                     0, 255).astype(np.uint8)
        decoys.append(("concrete_dim", c2))
        # 3. Black square tiles / random 4x4 decoy markers (NEVER in {45, 16, 23, 7, 11, 19, 31})
        t_img = np.full((360, 640), 170, dtype=np.uint8)
        for _ in range(4):
            sz = int(rng.integers(36, 120))
            x0 = int(rng.integers(20, 620 - sz))
            y0 = int(rng.integers(20, 340 - sz))
            cv2.rectangle(t_img, (x0, y0), (x0 + sz, y0 + sz), 20, -1)
            # Random inner grid (exclude valid codes by painting symmetric checkerboard/bars)
            cell = max(4, sz // 6)
            for rr in range(1, 5):
                for cc in range(1, 5):
                    if (rr + cc) % 2 == 0:
                        cv2.rectangle(t_img, (x0 + cc * cell, y0 + rr * cell),
                                      (x0 + (cc + 1) * cell, y0 + (rr + 1) * cell), 220, -1)
        t_img = cv2.GaussianBlur(t_img, (3, 3), 0.7)
        decoys.append(("square_decoys", t_img))
        # 4. Ultra-dark sensor noise (p95 ~ 16-28 DN)
        d_img = np.clip(rng.normal(14.0, 4.5, (360, 640)), 0, 255).astype(np.uint8)
        decoys.append(("dark_noise", d_img))
    return decoys


# ===========================================================================
# 3. SOTA Prototype Algorithms (Python 3.6.9 + NumPy + OpenCV)
# ===========================================================================

def _p5_p95(g):
    hist = cv2.calcHist([g[::4, ::4]], [0], None, [256], [0, 256]).ravel()
    cs = np.cumsum(hist)
    n = float(cs[-1])
    if n <= 0.0:
        return 0.0, 255.0
    return float(np.searchsorted(cs, 0.05 * n)), float(np.searchsorted(cs, 0.95 * n))


def _stretch_adaptive(g, ultra_dim=False):
    p5, p95 = _p5_p95(g)
    span = p95 - p5
    if ultra_dim and p95 < 65.0 and span >= 7.0:
        # Ultra-low-light (<15%): cap gain <= 18x and mild 3x3 denoise to tame shot noise
        scale = min(18.0, 210.0 / span)
        lut = np.clip((_LUT_X - p5) * scale + 18.0, 0.0, 255.0).astype(np.uint8)
        stretched = cv2.LUT(g, lut)
        return cv2.GaussianBlur(stretched, (3, 3), 0.7), p95, True
    if p95 < 110.0 and span >= 16.0:
        scale = 220.0 / span
        lut = np.clip((_LUT_X - p5) * scale + 15.0, 0.0, 255.0).astype(np.uint8)
        return cv2.LUT(g, lut), p95, False
    return g, p95, False


def _decode_binary_tile(binary, exact_lut, hamming_lut, allow_hamming=True,
                        max_border_err=1, core_slice=(2, 8)):
    """Decode 60x60 binary (0/1) marker tile with inner-core sampling + Hamming-1 + border guard."""
    c0, c1 = core_slice
    half_px = ((c1 - c0) * (c1 - c0)) // 2
    bits = binary.reshape(6, 10, 6, 10)[:, c0:c1, :, c0:c1].sum(axis=(1, 3)) > half_px
    b_err = (int(bits[0].sum()) + int(bits[5].sum()) +
             int(bits[1:5, 0].sum()) + int(bits[1:5, 5].sum()))
    if b_err > max_border_err:
        return None
    code = int(np.dot(bits[1:5, 1:5].ravel(), _BIT_WEIGHTS))
    if b_err == 0:
        hit = exact_lut.get(code)
        if hit is not None:
            return hit[0], hit[1], 0, 0
        if allow_hamming:
            hhit = hamming_lut.get(code)
            if hhit is not None:
                return hhit[0], hhit[1], hhit[2], 0
    else:
        # Strict FP discipline: when border has 1 glared/occluded cell, require EXACT payload match (d == 0)!
        hit = exact_lut.get(code)
        if hit is not None:
            return hit[0], hit[1], 0, b_err
    return None


def _decode_tile_sota(tile, exact_lut, hamming_lut, min_contrast=16,
                      use_local_surface=True, use_unsharp=True, allow_hamming=True, max_border_err=1):
    """Multi-stage fast-path tile decoder:
    1) Fast Otsu on raw 60x60 tile (same speed as prod_pad on clean frames).
    2) If rejected: unsharp-masked tile Otsu + core [2:8] sampling (rescues 5-20 px motion blur).
    3) If rejected: AprilTag-style local surface threshold (tile > boxFilter(21x21) - 2) +
       glare-clipped Otsu (rescues harsh specular glare & hard half-shadow!).
    """
    mn, mx, _, _ = cv2.minMaxLoc(tile)
    if mx - mn < min_contrast:
        return None
    # Stage 1: fast global Otsu
    binary = cv2.threshold(tile, 0, 1, _OTSU_FLAG)[1]
    res = _decode_binary_tile(binary, exact_lut, hamming_lut, allow_hamming=allow_hamming,
                              max_border_err=max_border_err, core_slice=(1, 9))
    if res is not None:
        return res

    # Stage 2: Unsharp mask + tighter central-core [2:8] sampling (defeats blur bleed)
    if use_unsharp:
        blur5 = cv2.GaussianBlur(tile, (5, 5), 1.2)
        sharp = cv2.addWeighted(tile, 1.9, blur5, -0.9, 0)
        bin_s = cv2.threshold(sharp, 0, 1, _OTSU_FLAG)[1]
        res = _decode_binary_tile(bin_s, exact_lut, hamming_lut, allow_hamming=allow_hamming,
                                  max_border_err=max_border_err, core_slice=(2, 8))
        if res is not None:
            return res
    else:
        sharp = tile

    # Stage 3: AprilTag-style smooth local surface threshold (defeats hard shadow + specular glare!)
    if use_local_surface:
        # 21x21 local mean spans ~2.1 cells -> smooth lighting/glare plane across 60x60 tile
        loc_mean = cv2.boxFilter(sharp, -1, (21, 21), borderType=cv2.BORDER_REPLICATE)
        # White cell if sharp > loc_mean + 2 (conservative against flat grey decoys)
        bin_loc = (sharp.astype(np.int16) > (loc_mean.astype(np.int16) + 2)).astype(np.uint8)
        res = _decode_binary_tile(bin_loc, exact_lut, hamming_lut, allow_hamming=allow_hamming,
                                  max_border_err=max_border_err, core_slice=(2, 8))
        if res is not None:
            return res
        # Glare-clipped Otsu when saturated hotspot (>= 240 DN) skews Otsu threshold too high
        if mx >= 240:
            clipped = np.minimum(sharp, np.uint8(210))
            bin_c = cv2.threshold(clipped, 0, 1, _OTSU_FLAG)[1]
            res = _decode_binary_tile(bin_c, exact_lut, hamming_lut, allow_hamming=allow_hamming,
                                      max_border_err=max_border_err, core_slice=(2, 8))
            if res is not None:
                return res

    # Stage 4: 4-angle 1D directional motion-deblur bank on tile (rescues 10-20 px directional PSF blur)
    if use_unsharp:
        for kern in _DEBLUR_KERNELS:
            deb = cv2.filter2D(tile, cv2.CV_8U, kern, borderType=cv2.BORDER_REPLICATE)
            bin_d = cv2.threshold(deb, 0, 1, _OTSU_FLAG)[1]
            res = _decode_binary_tile(bin_d, exact_lut, hamming_lut, allow_hamming=allow_hamming,
                                      max_border_err=max_border_err, core_slice=(3, 7))
            if res is not None:
                return res
    return None


def refine_quad_corner_subpix(src, pts):
    """Fast local OpenCV cornerSubPix (winSize=2x2) in image space: immune to global fisheye curvature."""
    h, w = src.shape[:2]
    if (pts[:, 0].min() < 3.0 or pts[:, 0].max() > w - 4.0
            or pts[:, 1].min() < 3.0 or pts[:, 1].max() > h - 4.0):
        return pts
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.02)
    ref = pts.reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(src, ref, (2, 2), (-1, -1), crit)
    out = ref.reshape(4, 2)
    # Guard against drift under blur/glare (> 2.0 px shift)
    if np.max(np.hypot(out[:, 0] - pts[:, 0], out[:, 1] - pts[:, 1])) > 2.0:
        return pts
    return out


def refine_quad_fisheye_apriltag_edges(src, pts, cx, cy, inv_f, n_samples=12, search_half=3, max_shift_px=2.5):
    """Fisheye-Aware AprilTag 2/3 (Wang & Olson IROS 2016) Edge Line-Fit + Huber-IRLS Refinement.

    Key insight for 150-deg equidistant fisheye cameras: 3D straight marker edges project to
    CURVED arcs in raw image pixels, so raw-pixel line fitting adds barrel-curvature error.
    Instead, we sample perpendicular dark->light edge gradients along each edge (skipping
    blur-rounded corners), undistort each subpixel edge sample into the rectilinear plane via
    the exact equidistant map (p * tan(t)/t), fit 4 Huber-IRLS straight lines in rectilinear
    space (where edges are EXACT straight lines), intersect them, and project the 4 exact
    subpixel corners back to image coordinates via atan(r)/r!
    """
    h, w = src.shape[:2]
    lines = []
    offs = np.arange(-search_half, search_half + 1, dtype=np.float32)

    def _undist(x_arr, y_arr):
        px = (x_arr - cx) * inv_f
        py = (y_arr - cy) * inv_f
        t = np.hypot(px, py)
        s = np.where(t > 1e-12, np.tan(np.minimum(t, 1.44)) / np.where(t > 1e-12, t, 1.0), 1.0)
        return px * s, py * s

    # Undistort initial 4 corners once for fallback & validation
    u0x, u0y = _undist(pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64))
    for e_i in range(4):
        p0 = pts[e_i]
        p1 = pts[(e_i + 1) & 3]
        ex = float(p1[0] - p0[0])
        ey = float(p1[1] - p0[1])
        elen = math.hypot(ex, ey)
        if elen < 10.0:
            return pts
        nx, ny = ey / elen, -ex / elen  # outward unit normal (dark interior -> bright exterior)
        ts = np.linspace(0.15, 0.85, n_samples, dtype=np.float32)
        bx = float(p0[0]) + ts * ex
        by = float(p0[1]) + ts * ey
        sx = bx[:, None] + offs[None, :] * nx
        sy = by[:, None] + offs[None, :] * ny
        ix = np.floor(sx).astype(np.int32)
        iy = np.floor(sy).astype(np.int32)
        row_ok = ((ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)).all(axis=1)
        if int(row_ok.sum()) < 4:
            return pts
        sx, sy, ix, iy = sx[row_ok], sy[row_ok], ix[row_ok], iy[row_ok]
        bx_ok, by_ok = bx[row_ok], by[row_ok]
        fx = sx - ix
        fy = sy - iy
        v00 = src[iy, ix].astype(np.float32)
        v10 = src[iy, ix + 1].astype(np.float32)
        v01 = src[iy + 1, ix].astype(np.float32)
        v11 = src[iy + 1, ix + 1].astype(np.float32)
        prof = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
        grad = prof[:, 2:] - prof[:, :-2]
        not_glare = prof.max(axis=1) < 252.0
        pos_grad = np.maximum(grad, 0.0)
        w_sum = pos_grad.sum(axis=1)
        valid = not_glare & (w_sum > 12.0)
        if int(valid.sum()) < 4:
            # Fallback to straight rectilinear edge between undistorted initial endpoints
            dxu = float(u0x[(e_i + 1) & 3] - u0x[e_i])
            dyu = float(u0y[(e_i + 1) & 3] - u0y[e_i])
            lu = math.hypot(dxu, dyu)
            if lu < 1e-9:
                return pts
            a_l, b_l = dyu / lu, -dxu / lu
            lines.append((a_l, b_l, a_l * float(u0x[e_i]) + b_l * float(u0y[e_i])))
            continue
        sub_off = (pos_grad[valid] * offs[1:-1][None, :]).sum(axis=1) / w_sum[valid]
        px_e = (bx_ok[valid] + sub_off * nx).astype(np.float64)
        py_e = (by_ok[valid] + sub_off * ny).astype(np.float64)
        # Undistort edge samples into rectilinear plane where 3D edges are EXACT straight lines!
        ux, uy = _undist(px_e, py_e)
        wt_base = w_sum[valid].astype(np.float64)
        wt = wt_base.copy()
        a_l, b_l, c_l = 0.0, 1.0, 0.0
        huber_r = 0.75 * inv_f  # ~0.75 px equivalent in rectilinear units
        for _ in range(3):
            wsum = float(wt.sum())
            if wsum <= 1e-12:
                break
            mx = float((wt * ux).sum() / wsum)
            my = float((wt * uy).sum() / wsum)
            dx_c = ux - mx
            dy_c = uy - my
            sxx = float((wt * dx_c * dx_c).sum())
            syy = float((wt * dy_c * dy_c).sum())
            sxy = float((wt * dx_c * dy_c).sum())
            ang2 = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            a_l, b_l = -math.sin(ang2), math.cos(ang2)
            c_l = a_l * mx + b_l * my
            res = np.abs(a_l * ux + b_l * uy - c_l)
            wt = wt_base * np.where(res <= huber_r, 1.0, huber_r / np.maximum(res, 1e-9))
        lines.append((a_l, b_l, c_l))

    out = np.empty((4, 2), dtype=np.float32)
    for k in range(4):
        a1, b1, c1 = lines[(k - 1) & 3]
        a2, b2, c2 = lines[k]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12:
            return pts
        rx = (c1 * b2 - c2 * b1) / det
        ry = (a1 * c2 - a2 * c1) / det
        # Re-project rectilinear corner (rx, ry) back through equidistant map: r_img = atan(r_rect) / inv_f
        rr = math.hypot(rx, ry)
        if not math.isfinite(rr):
            return pts
        s_back = (math.atan(rr) / rr) if rr > 1e-12 else 1.0
        ix_c = cx + (rx * s_back) / inv_f
        iy_c = cy + (ry * s_back) / inv_f
        if (not (math.isfinite(ix_c) and math.isfinite(iy_c))
                or math.hypot(ix_c - float(pts[k, 0]), iy_c - float(pts[k, 1])) > max_shift_px):
            return pts
        out[k, 0] = ix_c
        out[k, 1] = iy_c
    return out


class SotaPadDetector(object):
    """Configurable SOTA prototype pad detector for clean A/B ablation (Python 3.6.9-safe)."""

    def __init__(self, marker_specs, bits_dict, mode="P3", calib=None):
        self.marker_specs = marker_specs  # {mid: (side_mm, off_right_mm, off_down_mm)}
        self.mode = mode
        self.cal = calib if calib is not None else prod_pad.C
        self.Q = np.array(self.cal["Q"], dtype=np.float64)
        self.lever = np.array([self.cal["lever_wz"][1], -self.cal["lever_wz"][0], 0.0], dtype=np.float64)
        self._eq_k = float(self.cal["f150"] * self.cal["k"]) / 640.0
        self._q00, self._q01 = float(self.Q[0, 0]), float(self.Q[0, 1])
        self._q10, self._q11 = float(self.Q[1, 0]), float(self.Q[1, 1])
        self._lx, self._ly = float(self.lever[0]), float(self.lever[1])
        self.exact_lut, self.hamming_lut, _, _, _ = build_hamming_lut(bits_dict, max_dist=1)
        self.use_hull = mode in ("P2", "P3a", "P3b", "P4")
        self.use_ultra_dim = mode in ("P2", "P3a", "P3b", "P4")
        self.use_half_blur = mode in ("P2", "P3a", "P3b", "P4")
        self.refine_mode = "subpix" if mode == "P3a" else ("fisheye_edge" if mode in ("P3b", "P4") else "none")
        self.use_local_surface = mode in ("P1", "P2", "P3a", "P3b", "P4")
        self.use_unsharp = mode in ("P1", "P2", "P3a", "P3b", "P4")
        self.allow_hamming = mode in ("P1", "P2", "P3a", "P3b", "P4")
        self.min_contrast = 10 if self.use_ultra_dim else 22
        self.agree_m = 0.055
        self.edge_tol = 0.28

    def _extract_candidates(self, src, bw, min_area, scale_pts=1.0):
        contours = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        contourArea = cv2.contourArea
        scored = []
        for c in contours:
            if len(c) < 4:
                continue
            a = contourArea(c)
            if a >= min_area:
                scored.append((a, c))
        if len(scored) > 36:
            scored.sort(key=lambda x: x[0], reverse=True)
            scored = scored[:36]

        approxPolyDP = cv2.approxPolyDP
        arcLength = cv2.arcLength
        isContourConvex = cv2.isContourConvex
        getPerspectiveTransform = cv2.getPerspectiveTransform
        warpPerspective = cv2.warpPerspective
        out = []
        seen_centers = []
        for area, contour in scored:
            peri = arcLength(contour, True)
            poly = approxPolyDP(contour, 0.035 * peri, True)
            quad = None
            if len(poly) == 4 and isContourConvex(poly):
                quad = poly
            elif self.use_hull and area >= min_area * 1.4:
                # Motion-blur rounded corners OR edge-occlusion notch: try convex hull + coarser eps
                hull = cv2.convexHull(contour)
                h_area = contourArea(hull)
                # Guard: reject wildly concave non-square concrete blobs (solidity must be >= 0.62)
                if h_area > 0.0 and (area / h_area) >= 0.62:
                    h_peri = arcLength(hull, True)
                    for eps in (0.035, 0.055):
                        hp = approxPolyDP(hull, eps * h_peri, True)
                        if len(hp) == 4 and isContourConvex(hp):
                            quad = hp
                            break
            if quad is None:
                continue
            pts = quad.reshape(4, 2).astype(np.float32)
            if scale_pts != 1.0:
                pts *= scale_pts
            if contourArea(pts, oriented=True) < 0:
                pts = pts[::-1].copy()
            tile = warpPerspective(src, getPerspectiveTransform(pts, _DST60), (60, 60))
            hit = _decode_tile_sota(
                tile, self.exact_lut, self.hamming_lut, min_contrast=14 if self.use_ultra_dim else 16,
                use_local_surface=self.use_local_surface, use_unsharp=self.use_unsharp,
                allow_hamming=self.allow_hamming, max_border_err=1,
            )
            if hit is None:
                continue
            mid, rot, _hd, _berr = hit
            if self.refine_mode == "subpix":
                pts = refine_quad_corner_subpix(src, pts)
            elif self.refine_mode == "fisheye_edge":
                h_s, w_s = src.shape[:2]
                pts = refine_quad_fisheye_apriltag_edges(
                    src, pts, (w_s - 1) * 0.5, (h_s - 1) * 0.5, 1.0 / (self._eq_k * w_s))
            pts_rot = np.roll(pts, -rot, axis=0) if rot else pts
            # Dedup identical marker detections across passes
            cx_m, cy_m = float(pts_rot[:, 0].mean()), float(pts_rot[:, 1].mean())
            if any(m0 == mid and math.hypot(cx_m - x0, cy_m - y0) < 6.0 for m0, x0, y0 in seen_centers):
                continue
            seen_centers.append((mid, cx_m, cy_m))
            out.append((mid, pts_rot))
        return out

    def detect_markers(self, g):
        h_img, w_img = g.shape[:2]
        scale = (w_img / 640.0) ** 2
        min_area = max(70.0, 140.0 * scale)
        src, p95, is_ultradim = _stretch_adaptive(g, ultra_dim=self.use_ultra_dim)
        c_off = 1 if is_ultradim else 3
        mean_img = cv2.boxFilter(src, -1, (27, 27), borderType=cv2.BORDER_REPLICATE)
        bw = cv2.compare(mean_img, cv2.add(src, c_off), cv2.CMP_GT)
        found = self._extract_candidates(src, bw, min_area, scale_pts=1.0)
        # Multi-scale wide-window half-res blur rescue (ArUco3 Romero-Ramirez IVC 2018):
        # 25x25 at 0.5x = 50x50 effective window, keeping thick 42px blurred ID-45 borders solid.
        # Gate by high-frequency Laplacian energy on small (0.06 ms) so sharp bare concrete skips it!
        if not found and self.use_half_blur and w_img >= 400:
            small = cv2.pyrDown(src)
            lap_energy = float(cv2.mean(cv2.absdiff(small, cv2.GaussianBlur(small, (3, 3), 0)))[0])
            if lap_energy < 6.5:
                m_sm = cv2.boxFilter(small, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
                bw_sm = cv2.compare(m_sm, cv2.add(small, 2), cv2.CMP_GT)
                found = self._extract_candidates(src, bw_sm, max(35.0, min_area * 0.25), scale_pts=2.0)
        return found

    def update_single(self, g, h, R):
        mn, mx, _, _ = cv2.minMaxLoc(g)
        contrast = int(mx) - int(mn)
        if contrast < self.min_contrast:
            return None
        mks = self.detect_markers(g)
        if not mks:
            return None
        height, width = g.shape
        min_edge_sq = max(8.5, 11.0 * width / 640.0) ** 2
        r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
        r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
        r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
        lev0 = r00 * self._lx + r01 * self._ly
        lev1 = r10 * self._lx + r11 * self._ly
        lev2 = r20 * self._lx + r21 * self._ly
        dz = h - lev2
        cx = (width - 1) * 0.5
        cy = (height - 1) * 0.5
        inv_f = 1.0 / (self._eq_k * width)
        q00, q01, q10, q11 = self._q00, self._q01, self._q10, self._q11

        fixes = []
        for mid, pts in mks:
            spec = self.marker_specs.get(mid)
            if spec is None:
                continue
            side_mm, off_r_mm, off_d_mm = spec
            side = side_mm * 0.001
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            x1, y1 = float(pts[1, 0]), float(pts[1, 1])
            x2, y2 = float(pts[2, 0]), float(pts[2, 1])
            x3, y3 = float(pts[3, 0]), float(pts[3, 1])
            if (min((x0 - x3) ** 2 + (y0 - y3) ** 2, (x1 - x0) ** 2 + (y1 - y0) ** 2,
                    (x2 - x1) ** 2 + (y2 - y1) ** 2, (x3 - x2) ** 2 + (y3 - y2) ** 2) < min_edge_sq):
                continue
            xy_n = [0.0, 0.0, 0.0, 0.0]
            xy_e = [0.0, 0.0, 0.0, 0.0]
            ok = True
            for k, (xk, yk) in enumerate(((x0, y0), (x1, y1), (x2, y2), (x3, y3))):
                px = (xk - cx) * inv_f
                py = (yk - cy) * inv_f
                t = math.hypot(px, py)
                if t >= 1.45:
                    ok = False
                    break
                if t > 1e-12:
                    s = math.tan(t) / t
                    px *= s
                    py *= s
                qx = px * q00 + py * q10
                qy = px * q01 + py * q11
                rz = r20 * qx + r21 * qy + r22
                if rz < 0.25:
                    ok = False
                    break
                inv_rz = dz / rz
                xy_n[k] = lev0 + inv_rz * (r00 * qx + r01 * qy + r02)
                xy_e[k] = lev1 + inv_rz * (r10 * qx + r11 * qy + r12)
            if not ok:
                continue
            e0n, e0e = xy_n[1] - xy_n[0], xy_e[1] - xy_e[0]
            e1n, e1e = xy_n[2] - xy_n[1], xy_e[2] - xy_e[1]
            e2n, e2e = xy_n[3] - xy_n[2], xy_e[3] - xy_e[2]
            e3n, e3e = xy_n[0] - xy_n[3], xy_e[0] - xy_e[3]
            inv_side = 1.0 / side
            if (max(abs(math.hypot(e0n, e0e) * inv_side - 1.0),
                    abs(math.hypot(e1n, e1e) * inv_side - 1.0),
                    abs(math.hypot(e2n, e2e) * inv_side - 1.0),
                    abs(math.hypot(e3n, e3e) * inv_side - 1.0)) > self.edge_tol):
                continue
            cn = 0.25 * (xy_n[0] + xy_n[1] + xy_n[2] + xy_n[3])
            ce = 0.25 * (xy_e[0] + xy_e[1] + xy_e[2] + xy_e[3])
            down_n, down_e = e1n - e3n, e1e - e3e
            dn = math.hypot(down_n, down_e)
            if dn < 1e-6:
                continue
            right_n, right_e = e0n - e2n, e0e - e2e
            rn = math.hypot(right_n, right_e)
            if rn < 1e-6:
                continue
            pad_yaw = math.atan2(down_e, down_n)
            if off_d_mm != 0.0:
                cn += (off_d_mm * 0.001) * down_n / dn
                ce += (off_d_mm * 0.001) * down_e / dn
            if off_r_mm != 0.0:
                cn += (off_r_mm * 0.001) * right_n / rn
                ce += (off_r_mm * 0.001) * right_e / rn
            fixes.append((side, mid, np.array([cn, ce], dtype=np.float64), pad_yaw))
        if not fixes:
            return None
        # Consensus selection (same 2-of-N discipline as prod_pad.Detector._select_consensus)
        if len(fixes) == 1:
            chosen, kept = fixes[0], fixes
        else:
            best = max(fixes, key=lambda f: f[0])
            if all(np.linalg.norm(f[2] - best[2]) <= self.agree_m for f in fixes):
                chosen, kept = best, fixes
            elif len(fixes) >= 3:
                tight = self.agree_m * 0.75
                best_cluster, best_n_ids = [], 0
                for i in range(len(fixes)):
                    cl = [f for f in fixes if np.linalg.norm(f[2] - fixes[i][2]) <= tight]
                    n_ids = len(set(f[1] for f in cl))
                    if n_ids > best_n_ids or (n_ids == best_n_ids and len(cl) > len(best_cluster)):
                        best_cluster, best_n_ids = cl, n_ids
                chosen, kept = (max(best_cluster, key=lambda f: f[0]), best_cluster) if best_n_ids >= 2 else (None, [])
            else:
                chosen, kept = None, []
        if chosen is None:
            return None
        _, mid, xy, pad_yaw = chosen
        return {"ids": sorted(set(f[1] for f in kept)), "marker": mid,
                "n": float(xy[0]), "e": float(xy[1]), "yaw": float(pad_yaw)}


# ===========================================================================
# 4. Part 2: D430 IR Specular Glare Masking & Belly-Cam Polished-Floor Flow
# ===========================================================================

def benchmark_ir_and_belly_glare():
    """Quantitative A/B of:
      (A) D430 IR ToneMapper current soft-clamp vs ring-feathered glare inpainting
          (measures spurious FAST/Shi-Tomasi corners spawned on moving glare rim!).
      (B) Belly-cam optical flow on shiny polished floor with moving virtual ceiling-lamp
          reflection: current static leg mask vs dynamic specular glare mask (g >= 235, dilate 9x9).
    """
    rng = np.random.default_rng(123)
    h, w = 240, 424
    # (A) D430 IR dark textured hall (median ~52 DN) + sharp-edged LED ceiling fixture floor reflection (255 DN)
    base = rng.normal(52.0, 5.0, (h, w)).astype(np.float32)
    base = cv2.GaussianBlur(base, (3, 3), 0.7)
    ir_clean = np.clip(base, 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fixture = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(fixture, (185, 118), (238, 162), 235.0, -1)
    fixture = cv2.GaussianBlur(fixture, (5, 5), 1.2)
    ir_raw = np.clip(base + fixture, 0, 255).astype(np.uint8)
    glare_zone = (xx >= 165) & (xx <= 258) & (yy >= 98) & (yy <= 182)

    tm = rs_ir_pub.ToneMapper(clahe_clip=1.2, glare_thr=230.0)
    lut = tm.lut(52.0, 12000.0, 64.0, have_md=True)
    out_clean_ctrl = tm.process(ir_clean, lut)

    # Current ToneMapper.process()
    t_cur = []
    for _ in range(40):
        t0 = time.perf_counter()
        out_cur = tm.process(ir_raw, lut)
        t_cur.append((time.perf_counter() - t0) * 1e3)

    # SOTA Prototype: ring-median fill + feathered Gaussian blend over dilated glare bbox
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    t_new = []
    for _ in range(40):
        t0 = time.perf_counter()
        out_new = tm._clahe.apply(cv2.LUT(ir_raw, lut))
        gmask = (ir_raw >= 230).astype(np.uint8) * 255
        if cv2.countNonZero(gmask) > 0:
            x, y, bw, bh = cv2.boundingRect(gmask)
            y0, y1 = max(0, y - 40), min(h, y + bh + 40)
            x0, x1 = max(0, x - 40), min(w, x + bw + 40)
            gm_roi = gmask[y0:y1, x0:x1]
            inner = cv2.dilate(gm_roi, k_in)
            outer = cv2.dilate(inner, k_out)
            ring = (outer > 0) & (inner == 0)
            o_roi = out_new[y0:y1, x0:x1]
            fill_val = int(np.median(o_roi[ring])) if ring.any() else 128
            alpha = cv2.GaussianBlur(inner.astype(np.float32) * (1.0 / 255.0), (29, 29), 7.0)
            o_roi[:] = np.clip(o_roi.astype(np.float32) * (1.0 - alpha) + fill_val * alpha, 0, 255).astype(np.uint8)
        t_new.append((time.perf_counter() - t0) * 1e3)

    # Count FAST(10) corners (OpenVINS default threshold) inside glare_zone vs glare-free baseline
    fast = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)
    kp_ctrl = [k for k in fast.detect(out_clean_ctrl, None) if glare_zone[int(k.pt[1]), int(k.pt[0])]]
    kp_raw = [k for k in fast.detect(ir_raw, None) if glare_zone[int(k.pt[1]), int(k.pt[0])]]
    kp_cur = [k for k in fast.detect(out_cur, None) if glare_zone[int(k.pt[1]), int(k.pt[0])]]
    kp_new = [k for k in fast.detect(out_new, None) if glare_zone[int(k.pt[1]), int(k.pt[0])]]

    # (B) Belly-cam polished-floor optical flow through EXACT 150-deg equidistant lens!
    # True floor at h=1.0 m moves at +0.75 m/s (+0.05 m/frame @ 15 Hz);
    # Overhead ceiling-lamp virtual reflection lies at virtual depth 5.0 m -> moves only +0.15 m/s!
    rng_b = np.random.default_rng(456)
    fw, fh = 640, 360
    # 2000x2000 floor texture (100 px/m -> 20x20 m floor, zero border reflection inside 70-deg FOV)
    floor_tex = np.clip(cv2.GaussianBlur(rng_b.normal(92.0, 15.0, (2000, 2000)).astype(np.float32), (3, 3), 0.7),
                        0, 255).astype(np.uint8)
    for g_i in range(0, 2000, 60):
        floor_tex[:, g_i:g_i + 2] = np.clip(floor_tex[:, g_i:g_i + 2].astype(np.int16) - 24, 0, 255).astype(np.uint8)
        floor_tex[g_i:g_i + 2, :] = np.clip(floor_tex[g_i:g_i + 2, :].astype(np.int16) - 24, 0, 255).astype(np.uint8)
    # Ceiling lamp texture at virtual depth 5.0 m (sparse sharp bright LED panels on dark ceiling)
    ceil_tex = np.zeros((1600, 1600), dtype=np.float32)
    for cy_l in range(250, 1350, 180):
        for cx_l in range(250, 1350, 180):
            cv2.rectangle(ceil_tex, (cx_l - 38, cy_l - 22), (cx_l + 38, cy_l + 22), 255.0, -1)
    ceil_tex = cv2.GaussianBlur(ceil_tex, (9, 9), 2.0)

    # Exact equidistant pixel->floor-plane ray map (matching belly_flow.rays_xy!)
    yy_b, xx_b = np.mgrid[0:fh, 0:fw].astype(np.float32)
    pts_all = np.stack([xx_b.ravel(), yy_b.ravel()], axis=1)
    rays_fl, _ = bf.rays_xy(pts_all, fw, fh)
    rx_map = rays_fl[:, 0].reshape(fh, fw).astype(np.float32)
    ry_map = rays_fl[:, 1].reshape(fh, fw).astype(np.float32)

    def render_equidistant_floor(pos_x_m, with_lamps=False):
        # Floor at h=1.0 m: world (x, y) = (pos_x + 1.0*rx, 1.0*ry); 100 px/m centered at (1000, 1000)
        u_fl = (1000.0 + (pos_x_m + 1.0 * rx_map) * 100.0).astype(np.float32)
        v_fl = (1000.0 + (1.0 * ry_map) * 100.0).astype(np.float32)
        img_f = cv2.remap(floor_tex, u_fl, v_fl, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        if with_lamps:
            # Virtual reflection image at virtual depth h_virt = 5.0 m (ceiling 2.0 m above 1.0 m drone!)
            # Apparent angular shift is 1/5th of true floor -> 5x slower optical flow!
            u_cl = (800.0 + (pos_x_m + 5.0 * rx_map) * 25.0).astype(np.float32)
            v_cl = (800.0 + (5.0 * ry_map) * 25.0).astype(np.float32)
            lamps = cv2.remap(ceil_tex, u_cl, v_cl, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            img_f += lamps
        return np.clip(img_f + rng_b.normal(0.0, 1.2, (fh, fw)), 0, 255).astype(np.uint8)

    tr_clean = bf.Tracker(fw, fh)
    tr_prod = bf.Tracker(fw, fh)
    tr_masked = bf.Tracker(fw, fh)
    base_mask = bf.mask_img(fw, fh)
    k_gl = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))

    v_true_ms = 0.75  # m/s @ h=1.0 m, 15 Hz -> dx = 0.05 m/frame
    errs_clean, errs_prod, errs_masked, t_mask_ms = [], [], [], []
    for i in range(8):
        t_s = i / 15.0
        px_m = i * (v_true_ms / 15.0)
        f_clean = render_equidistant_floor(px_m, with_lamps=False)
        f_shiny = render_equidistant_floor(px_m, with_lamps=True)
        r_clean = tr_clean.step(f_clean, t_s)
        r_prod = tr_prod.step(f_shiny, t_s)
        t0 = time.perf_counter()
        sat = cv2.threshold(f_shiny, 220, 255, cv2.THRESH_BINARY)[1]
        sat_d = cv2.dilate(sat, k_gl)
        tr_masked.mask = cv2.bitwise_and(base_mask, cv2.bitwise_not(sat_d))
        t_mask_ms.append((time.perf_counter() - t0) * 1e3)
        r_masked = tr_masked.step(f_shiny, t_s)
        if i >= 1:
            if math.isfinite(r_clean[0]):
                errs_clean.append(abs(r_clean[0] * 15.0 - v_true_ms))
            if math.isfinite(r_prod[0]):
                errs_prod.append(abs(r_prod[0] * 15.0 - v_true_ms))
            if math.isfinite(r_masked[0]):
                errs_masked.append(abs(r_masked[0] * 15.0 - v_true_ms))

    # (C) Zhang et al. (ICRA 2017) Gradient-Weighted Exposure Metric vs Median p50 on HDR doorway scene
    # Scene: 70% dark indoor hall (reflectance 0.08, textured walls) + 30% sunlit doorway (reflectance 1.50)
    rng_hdr = np.random.default_rng(789)
    hdr_rad = np.full((h, w), 0.08, dtype=np.float32)
    # Add rich indoor wall texture in the dark 70% region
    wall_tex = cv2.GaussianBlur(rng_hdr.normal(0.0, 0.022, (h, w)).astype(np.float32), (3, 3), 0.8)
    hdr_rad = np.maximum(0.01, hdr_rad + wall_tex)
    hdr_rad[:, int(0.70 * w):] = 1.50  # bright sunlit doorway (smooth sky/glare, low texture!)
    hdr_rad[:, int(0.70 * w):] += cv2.GaussianBlur(rng_hdr.normal(0.0, 0.02, (h, w - int(0.70 * w))).astype(np.float32), (5, 5), 1.0)

    def sim_cam(exp_gain):
        # OV9282-like linear model with BLACK=17 DN, read noise 1.5 DN, clip [0, 255]
        dn = 17.0 + exp_gain * hdr_rad + rng_hdr.normal(0.0, 1.5, (h, w)).astype(np.float32)
        return np.clip(dn, 0, 255).astype(np.uint8)

    def zhang_grad_score(img_u8):
        # Zhang ICRA 2017 soft-percentile gradient metric on 4x4 subsampled ROI (fast on Nano!)
        sub = img_u8[::2, ::2]
        gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        # Ignore saturated pixel boundaries (>= 250 DN)
        sat = cv2.dilate((sub >= 250).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gmag[sat] = 0.0
        # Weighted upper-quantile gradient energy (top 30% non-saturated pixels)
        flat = np.sort(gmag.ravel())
        k0 = int(0.70 * flat.size)
        return float(flat[k0:].mean())

    # Sweep exposure*gain to find optimal by median AE (target p50=80) vs Zhang gradient AE
    eg_grid = np.geomspace(150.0, 2200.0, 16)
    best_med_eg, best_med_err = None, 1e9
    best_z_eg, best_z_score = None, -1.0
    t_z = []
    for eg in eg_grid:
        im = sim_cam(float(eg))
        p50, sat_f, _ = rs_ir_pub.roi_stats(im, (42, 60, 382, 210))
        if abs(p50 - 80.0) < best_med_err:
            best_med_err = abs(p50 - 80.0)
            best_med_eg = float(eg)
        t0 = time.perf_counter()
        sc = zhang_grad_score(im)
        t_z.append((time.perf_counter() - t0) * 1e3)
        if sc > best_z_score:
            best_z_score = sc
            best_z_eg = float(eg)

    # Compare dark-wall FAST feature count at median-AE exposure vs Zhang-gradient-AE exposure!
    im_med = sim_cam(best_med_eg)
    im_z = sim_cam(best_z_eg)
    kp_wall_med = sum(1 for k in fast.detect(im_med, None) if k.pt[0] < 0.68 * w)
    kp_wall_z = sum(1 for k in fast.detect(im_z, None) if k.pt[0] < 0.68 * w)

    return {
        "d430_ir_glare": {
            "fast_corners_glare_free_ctrl": len(kp_ctrl),
            "fast_corners_in_glare_raw": len(kp_raw),
            "fast_corners_in_glare_prod_softclamp": len(kp_cur),
            "fast_corners_in_glare_sota_ring_feather": len(kp_new),
            "prod_ms_med": round(float(np.median(t_cur)), 3),
            "sota_ms_med": round(float(np.median(t_new)), 3),
            "sota_nano_est_ms": round(float(np.median(t_new)) * NANO_SCALE, 2),
        },
        "belly_polished_floor_glare": {
            "true_vel_ms": v_true_ms,
            "clean_floor_vel_err_mean_ms": round(float(np.mean(errs_clean)), 4) if errs_clean else None,
            "prod_vel_err_mean_ms": round(float(np.mean(errs_prod)), 4) if errs_prod else None,
            "prod_vel_err_max_ms": round(float(np.max(errs_prod)), 4) if errs_prod else None,
            "sota_masked_vel_err_mean_ms": round(float(np.mean(errs_masked)), 4) if errs_masked else None,
            "sota_masked_vel_err_max_ms": round(float(np.max(errs_masked)), 4) if errs_masked else None,
            "glare_mask_overhead_ms": round(float(np.median(t_mask_ms)), 3),
            "glare_mask_nano_est_ms": round(float(np.median(t_mask_ms)) * NANO_SCALE, 2),
        },
        "hdr_gradient_ae": {
            "median_ae_eg": round(best_med_eg, 1),
            "zhang_grad_ae_eg": round(best_z_eg, 1),
            "dark_wall_fast_corners_median_ae": kp_wall_med,
            "dark_wall_fast_corners_zhang_ae": kp_wall_z,
            "zhang_metric_ms": round(float(np.median(t_z)), 3),
            "zhang_metric_nano_est_ms": round(float(np.median(t_z)) * NANO_SCALE, 2),
        },
    }


# ===========================================================================
# 5. Main Full A/B Stress Benchmark Runner
# ===========================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-suite", type=int, default=24, help="frames per degradation suite")
    ap.add_argument("--decoy-per-type", type=int, default=30, help="decoy frames per type (x4 types)")
    ap.add_argument("--json-out", default="", help="optional JSON output path")
    a = ap.parse_args()

    cv2.setNumThreads(1)
    a3_path = os.path.join(REPO, "sim", "rth", "pad_A3.png")
    a3_base = cv2.imread(a3_path, 0)
    assert a3_base is not None, "Missing %s" % a3_path
    a3_fractal, fractal_specs = build_fractal_a3_image(a3_base)
    ray640 = rth_pad.rays(640)

    # 1. Exact Hamming distance audit
    prod_bits = dict(prod_pad.BITS)
    frac_bits = dict(prod_bits)
    for mid in FRACTAL_EXTRA_IDS:
        frac_bits[mid] = _bits_from_aruco_id(mid)
    _, _, hd3, pair3, col3_1 = build_hamming_lut(prod_bits, max_dist=1)
    _, _, _, _, col3_2 = build_hamming_lut(prod_bits, max_dist=2)
    _, _, hd7, pair7, col7_1 = build_hamming_lut(frac_bits, max_dist=1)
    print("=== 1. DICT_4X4_50 CODEBOOK HAMMING AUDIT ===")
    print("  Current 3-marker pad {45,16,23}: min_HD=%d (pair=%r), d<=1 collisions=%d, d<=2 collisions=%d" % (
        hd3, pair3, col3_1, col3_2))
    print("  Fractal 7-marker pad {+7,11,19,31}: min_HD=%d (pair=%r), d<=1 collisions=%d" % (
        hd7, pair7, col7_1))

    # 2. Build deterministic stress corpus across all 13 degradation suites
    rng = np.random.default_rng(20261217)
    heights = [0.28, 0.45, 0.65, 0.85, 1.05, 1.25, 1.55, 1.85]
    suites_spec = [
        ("clean",          "clean", 0.0),
        ("blur_5px",       "blur",  5.0),
        ("blur_10px",      "blur", 10.0),
        ("blur_15px",      "blur", 15.0),
        ("blur_20px",      "blur", 20.0),
        ("occ_30pct",      "occ",  0.30),
        ("occ_45pct",      "occ",  0.45),
        ("occ_60pct",      "occ",  0.60),
        ("glare_spot",     "glare", "spot"),
        ("glare_strip",    "glare", "strip"),
        ("glare_shadow",   "glare", "shadow_glare"),
        ("dim_15pct",      "dim",  0.15),
        ("dim_10pct",      "dim",  0.10),
        ("dim_4pct",       "dim",  0.04),
    ]

    # Pre-generate poses once so standard 3-marker A3 and 7-marker Fractal A3 see IDENTICAL geometry & degradations
    corpus_std = {}
    corpus_frac = {}
    for sname, kind, param in suites_spec:
        lst_s, lst_f = [], []
        for idx in range(a.n_per_suite):
            h_m = heights[idx % len(heights)]
            # Keep pad in view: scale offset with height
            lim = min(0.10, 0.14 * h_m)
            n_off = float(rng.uniform(-lim, lim))
            e_off = float(rng.uniform(-lim, lim))
            roll = float(rng.uniform(-0.10, 0.10))
            pitch = float(rng.uniform(-0.10, 0.10))
            yaw = float(rng.uniform(-math.pi, math.pi))
            R = prod_pad.rotation(roll, pitch, yaw)
            base_s = rth_pad.render(a3_base, ray640, h_m, R, [n_off, e_off])
            base_f = rth_pad.render(a3_fractal, ray640, h_m, R, [n_off, e_off])
            seed_i = int(rng.integers(0, 10**9))
            if kind == "clean":
                fs, ff = base_s, base_f
            elif kind == "blur":
                ang = float(rng.uniform(0.0, 180.0))
                r1, r2 = np.random.default_rng(seed_i), np.random.default_rng(seed_i)
                fs = np.clip(apply_motion_blur(base_s, param, ang).astype(np.float32) +
                             r1.normal(0.0, 2.0, base_s.shape), 0, 255).astype(np.uint8)
                ff = np.clip(apply_motion_blur(base_f, param, ang).astype(np.float32) +
                             r2.normal(0.0, 2.0, base_f.shape), 0, 255).astype(np.uint8)
            elif kind == "occ":
                fs = apply_pad_occlusion(base_s, param, np.random.default_rng(seed_i), h_m, n_off, e_off, yaw, ray640)
                ff = apply_pad_occlusion(base_f, param, np.random.default_rng(seed_i), h_m, n_off, e_off, yaw, ray640)
            elif kind == "glare":
                fs = apply_specular_glare(base_s, np.random.default_rng(seed_i), kind=param)
                ff = apply_specular_glare(base_f, np.random.default_rng(seed_i), kind=param)
            elif kind == "dim":
                fs = apply_low_light(base_s, param, np.random.default_rng(seed_i))
                ff = apply_low_light(base_f, param, np.random.default_rng(seed_i))
            lst_s.append((fs, h_m, R, n_off, e_off, 0.0))
            lst_f.append((ff, h_m, R, n_off, e_off, 0.0))
        corpus_std[sname] = lst_s
        corpus_frac[sname] = lst_f

    decoys = make_decoy_frames(n_per_type=a.decoy_per_type, seed=777)

    # 3. Instantiate detectors
    std_specs = {45: (252.0, 0.0, 0.0), 16: (48.0, 0.0, 0.0), 23: (48.0, 0.0, +168.0)}
    det_b0 = prod_pad.Detector("A3", fallback=None, lock_frames=1)
    det_b1 = prod_pad.Detector("A3", fallback=False, lock_frames=1)
    det_b2 = None
    if hasattr(cv2, "aruco") and hasattr(cv2.aruco, "CORNER_REFINE_APRILTAG"):
        det_b2 = prod_pad.Detector("A3", fallback=False, lock_frames=1)
        det_b2.params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    det_p1 = SotaPadDetector(std_specs, prod_bits, mode="P1")
    det_p2 = SotaPadDetector(std_specs, prod_bits, mode="P2")
    det_p3a = SotaPadDetector(std_specs, prod_bits, mode="P3a")
    det_p3b = SotaPadDetector(std_specs, prod_bits, mode="P3b")
    det_p4 = SotaPadDetector(fractal_specs, frac_bits, mode="P4")

    detectors = [
        ("B0_prod_pad",   lambda g, h, R: (det_b0.reset() or det_b0.update(g, h, R, 1.0)), corpus_std),
        ("B1_aruco_wide", lambda g, h, R: (det_b1.reset() or det_b1.update(g, h, R, 1.0)), corpus_std),
    ]
    if det_b2 is not None:
        detectors.append(("B2_aruco_atag", lambda g, h, R: (det_b2.reset() or det_b2.update(g, h, R, 1.0)), corpus_std))
    detectors.extend([
        ("P1_hamm_loc",   lambda g, h, R: det_p1.update_single(g, h, R), corpus_std),
        ("P2_hull_blur",  lambda g, h, R: det_p2.update_single(g, h, R), corpus_std),
        ("P3a_subpix",    lambda g, h, R: det_p3a.update_single(g, h, R), corpus_std),
        ("P3b_fish_edge", lambda g, h, R: det_p3b.update_single(g, h, R), corpus_std),
        ("P4_fractal_7m", lambda g, h, R: det_p4.update_single(g, h, R), corpus_frac),
    ])

    # 4. Run full A/B benchmark
    print("\n=== 2. PAD DETECTOR STRESS A/B (%d frames/suite, %d decoys, 640x360, 1 thread) ===" % (
        a.n_per_suite, len(decoys)))
    results = {
        "codebook": {"min_hd_3": hd3, "min_hd_7": hd7, "d1_col_3": col3_1, "d2_col_3": col3_2, "d1_col_7": col7_1},
        "suites": {},
        "summary": {},
    }

    for dname, fn, corp in detectors:
        s_metrics = {}
        all_hits, all_tot, all_errs, all_yaw_errs, all_ms = 0, 0, [], [], []
        for sname, _, _ in suites_spec:
            hits, errs, yerrs, times = 0, [], [], []
            for frm, h_m, R, n_t, e_t, y_t in corp[sname]:
                t0 = time.perf_counter()
                res = fn(frm, h_m, R)
                times.append((time.perf_counter() - t0) * 1e3)
                if res is not None:
                    ne_err_mm = math.hypot(res["n"] - n_t, res["e"] - e_t) * 1000.0
                    # True pad yaw in world frame: pad page_y points forward (+N) when angle=0!
                    # Check wrap difference vs 0.0 rad (since render() uses angle=0)
                    dy = abs(math.atan2(math.sin(res["yaw"] - y_t), math.cos(res["yaw"] - y_t)))
                    if ne_err_mm <= 60.0:  # valid true positive (within 6 cm; outliers counted as bad)
                        hits += 1
                        errs.append(ne_err_mm)
                        yerrs.append(math.degrees(dy))
            pct = 100.0 * hits / max(1, len(corp[sname]))
            s_metrics[sname] = {
                "det_pct": round(pct, 1),
                "hits": hits,
                "n": len(corp[sname]),
                "err_med_mm": round(float(np.median(errs)), 2) if errs else None,
                "err_p95_mm": round(float(np.percentile(errs, 95)), 2) if errs else None,
                "yaw_p95_deg": round(float(np.percentile(yerrs, 95)), 2) if yerrs else None,
                "cpu_med_ms": round(float(np.median(times)), 3),
                "cpu_p95_ms": round(float(np.percentile(times, 95)), 3),
            }
            all_hits += hits
            all_tot += len(corp[sname])
            all_errs.extend(errs)
            all_yaw_errs.extend(yerrs)
            all_ms.extend(times)

        # Decoy FP sweep & concrete CPU timing
        fp_cnt = 0
        fp_by_type = {}
        dec_ms = {}
        R_id = prod_pad.rotation(0.0, 0.0, 0.0)
        for dtype, dfrm in decoys:
            t0 = time.perf_counter()
            res = fn(dfrm, 1.0, R_id)
            dt = (time.perf_counter() - t0) * 1e3
            dec_ms.setdefault(dtype, []).append(dt)
            if res is not None:
                fp_cnt += 1
                fp_by_type[dtype] = fp_by_type.get(dtype, 0) + 1

        results["suites"][dname] = s_metrics
        results["summary"][dname] = {
            "overall_det_pct": round(100.0 * all_hits / max(1, all_tot), 1),
            "clean_det_pct": s_metrics["clean"]["det_pct"],
            "blur_mean_pct": round(float(np.mean([s_metrics[k]["det_pct"] for k in ("blur_5px", "blur_10px", "blur_15px", "blur_20px")])), 1),
            "occ_mean_pct": round(float(np.mean([s_metrics[k]["det_pct"] for k in ("occ_30pct", "occ_45pct", "occ_60pct")])), 1),
            "glare_mean_pct": round(float(np.mean([s_metrics[k]["det_pct"] for k in ("glare_spot", "glare_strip", "glare_shadow")])), 1),
            "dim_mean_pct": round(float(np.mean([s_metrics[k]["det_pct"] for k in ("dim_15pct", "dim_10pct", "dim_4pct")])), 1),
            "fp_count": fp_cnt,
            "fp_total": len(decoys),
            "fp_pct": round(100.0 * fp_cnt / max(1, len(decoys)), 2),
            "fp_by_type": fp_by_type,
            "clean_err_med_mm": s_metrics["clean"]["err_med_mm"],
            "clean_err_p95_mm": s_metrics["clean"]["err_p95_mm"],
            "clean_yaw_p95_deg": s_metrics["clean"]["yaw_p95_deg"],
            "all_err_med_mm": round(float(np.median(all_errs)), 2) if all_errs else None,
            "all_err_p95_mm": round(float(np.percentile(all_errs, 95)), 2) if all_errs else None,
            "pad_cpu_med_ms": round(float(np.median(all_ms)), 3),
            "pad_cpu_p95_ms": round(float(np.percentile(all_ms, 95)), 3),
            "pad_nano_est_ms": round(float(np.median(all_ms)) * NANO_SCALE, 2),
            "conc_bright_ms": round(float(np.median(dec_ms["concrete_bright"])), 3),
            "conc_dim_ms": round(float(np.median(dec_ms["concrete_dim"])), 3),
            "conc_bright_nano_ms": round(float(np.median(dec_ms["concrete_bright"])) * NANO_SCALE, 2),
        }

    # Pretty-print summary table
    hdr = "%-14s | %5s | %5s | %5s | %5s | %5s | %5s | %5s | %6s/%6s | %5s | %5s" % (
        "Detector", "ALL%", "CLN%", "BLUR%", "OCC%", "GLAR%", "DIM%", "FP", "cln_mm", "p95_mm", "padms", "cncms")
    print(hdr)
    print("-" * len(hdr))
    for dname, _, _ in detectors:
        s = results["summary"][dname]
        print("%-14s | %5.1f | %5.1f | %5.1f | %5.1f | %5.1f | %5.1f | %2d/%-3d| %6s/%6s | %5.2f | %5.2f" % (
            dname, s["overall_det_pct"], s["clean_det_pct"], s["blur_mean_pct"], s["occ_mean_pct"],
            s["glare_mean_pct"], s["dim_mean_pct"], s["fp_count"], s["fp_total"],
            str(s["clean_err_med_mm"]), str(s["clean_err_p95_mm"]),
            s["pad_cpu_med_ms"], s["conc_bright_ms"]))

    print("\n=== 3. PER-SUITE BREAKDOWN (det_pct%) ===")
    s_hdr = "%-14s" % "Suite" + "".join(" | %10s" % d[0][:10] for d in detectors)
    print(s_hdr)
    print("-" * len(s_hdr))
    for sname, _, _ in suites_spec:
        row = "%-14s" % sname + "".join(" | %9.1f%%" % results["suites"][d[0]][sname]["det_pct"] for d in detectors)
        print(row)

    # 5. Part 2: D430 IR & Belly-Cam Specular Glare A/B
    ir_belly = benchmark_ir_and_belly_glare()
    results["ir_and_belly_glare"] = ir_belly
    print("\n=== 4. D430 IR & BELLY-CAM SPECULAR GLARE A/B ===")
    print("  D430 IR glare FAST(10) corners: ctrl=%d raw=%d -> prod_softclamp=%d (%.2f ms) -> sota_ring_feather=%d (%.2f ms, Nano ~%.1f ms)" % (
        ir_belly["d430_ir_glare"]["fast_corners_glare_free_ctrl"],
        ir_belly["d430_ir_glare"]["fast_corners_in_glare_raw"],
        ir_belly["d430_ir_glare"]["fast_corners_in_glare_prod_softclamp"],
        ir_belly["d430_ir_glare"]["prod_ms_med"],
        ir_belly["d430_ir_glare"]["fast_corners_in_glare_sota_ring_feather"],
        ir_belly["d430_ir_glare"]["sota_ms_med"],
        ir_belly["d430_ir_glare"]["sota_nano_est_ms"]))
    print("  Belly shiny-floor vel err (v_true=%.2f m/s): clean=%.4f -> prod mean/max=%.4f/%.4f m/s -> sota_glare_mask mean/max=%.4f/%.4f m/s (+%.3f ms, Nano ~%.1f ms)" % (
        ir_belly["belly_polished_floor_glare"]["true_vel_ms"],
        ir_belly["belly_polished_floor_glare"]["clean_floor_vel_err_mean_ms"] or -1.0,
        ir_belly["belly_polished_floor_glare"]["prod_vel_err_mean_ms"] or -1.0,
        ir_belly["belly_polished_floor_glare"]["prod_vel_err_max_ms"] or -1.0,
        ir_belly["belly_polished_floor_glare"]["sota_masked_vel_err_mean_ms"] or -1.0,
        ir_belly["belly_polished_floor_glare"]["sota_masked_vel_err_max_ms"] or -1.0,
        ir_belly["belly_polished_floor_glare"]["glare_mask_overhead_ms"],
        ir_belly["belly_polished_floor_glare"]["glare_mask_nano_est_ms"]))

    print("  HDR gradient AE (Zhang ICRA 2017): median_ae_eg=%.1f (%d dark-wall corners) vs zhang_ae_eg=%.1f (%d dark-wall corners, %.3f ms, Nano ~%.1f ms)" % (
        ir_belly["hdr_gradient_ae"]["median_ae_eg"],
        ir_belly["hdr_gradient_ae"]["dark_wall_fast_corners_median_ae"],
        ir_belly["hdr_gradient_ae"]["zhang_grad_ae_eg"],
        ir_belly["hdr_gradient_ae"]["dark_wall_fast_corners_zhang_ae"],
        ir_belly["hdr_gradient_ae"]["zhang_metric_ms"],
        ir_belly["hdr_gradient_ae"]["zhang_metric_nano_est_ms"]))

    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2)
        print("\nSaved JSON -> %s" % a.json_out)


if __name__ == "__main__":
    main()
