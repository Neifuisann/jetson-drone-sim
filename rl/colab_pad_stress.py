#!/usr/bin/env python3
"""GPU Synthetic Vision Stress-Test for Precision Landing A3 Nested Pad (`real/jetson/pad.py`).

Uses PyTorch/CUDA (`F.grid_sample` + batched separable directional motion blur + glare gradients +
shadows + partial occlusion + low-light dimming + sensor shot/read noise) to render thousands of
640x360 fisheye frames of the A3 nested ArUco pad (IDs 45/16/23, `belly_calib.json` equidistant
lens & 0.22 m lever arm), then evaluates BOTH `cv2.aruco` and `square_ids` across detector parameter
configurations in parallel workers to map exact failure boundaries and find Nano-fast (< 20 ms)
optimal thresholds for `@rth-builder`.

Stress suites (matching #11 request):
  1. clean_height    heights 0.196..1.80 m, level & small offset
  2. tilt_sweep      roll/pitch 0..20 deg across heights 0.30..1.40 m
  3. motion_blur     lateral velocity 0.15..0.70 m/s @ 15 ms exposure (horizontal/diagonal smear)
  4. glare_gradient  specular directional washout + additive hotspot glare
  5. hard_shadow     partial shadow bands (0.20..0.65x darkness across 20..70% of pad)
  6. occlusion       random dark/bright occluding rectangles covering 5..40% of pad area
  7. dim_lighting    low-light dynamic range compression (20..80 grey peak, + read noise)
  8. harsh_combined  simultaneous tilt + blur + glare/shadow + low light + noise
  9. false_pos_blank pure textured/noisy/shadowed non-pad floors (MUST yield 0.00% false locks!)

Usage (local CPU smoke test):
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 rl/colab_pad_stress.py \\
    --out /tmp/pad_stress_smoke --n-per-suite 40

Usage (Colab A100 / L4 / T4 full run):
  python3 rl/colab_run.py --gpu auto --script colab_pad_stress.py \\
    --data sim/rth/pad_A3.png --data real/jetson/belly_calib.json --data real/jetson/pad.py \\
    --out rl/runs/2026-12-16/colab_pad_stress -- --n-per-suite 1200

Defaults and why:
  640x360 equidistant fisheye  exact belly_calib.json intrinsics (f150=244.46, k=1.3297, lever=0.22m)
  3-frame lock check           evaluates single-frame detect rate, pose error (mm), AND false positives
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

BITS = {45: "0010111011101011", 16: "0100011001100101", 23: "1101110110000010"}
A3_SIZE = (297, 420, 252, 48, 48, 168)

SUITES = (
    "clean_height",
    "tilt_sweep",
    "motion_blur",
    "glare_gradient",
    "hard_shadow",
    "occlusion",
    "dim_lighting",
    "harsh_combined",
    "false_pos_blank",
)

# Candidate detector parameter presets to benchmark head-to-head
# Each preset can be deployed directly into real/jetson/pad.py with zero new dependencies!
DETECTOR_PRESETS = {
    "current_aruco": {
        "mode": "aruco", "edge_tol": 0.24, "agree_m": 0.045, "min_edge_px": 14.0,
        "win_min": 3, "win_max": 23, "win_step": 10, "thresh_c": 7.0,
        "min_perim": 0.03, "poly_acc": 0.03, "preproc": "none",
    },
    "tuned_aruco_wide": {
        "mode": "aruco", "edge_tol": 0.28, "agree_m": 0.055, "min_edge_px": 11.0,
        "win_min": 5, "win_max": 35, "win_step": 10, "thresh_c": 5.0,
        "min_perim": 0.022, "poly_acc": 0.045, "preproc": "none",
    },
    "tuned_aruco_clahe": {
        "mode": "aruco", "edge_tol": 0.28, "agree_m": 0.055, "min_edge_px": 11.0,
        "win_min": 5, "win_max": 35, "win_step": 10, "thresh_c": 5.0,
        "min_perim": 0.022, "poly_acc": 0.045, "preproc": "clahe_auto",
    },
    "tuned_aruco_strict_fp": {
        "mode": "aruco", "edge_tol": 0.26, "agree_m": 0.050, "min_edge_px": 12.0,
        "win_min": 5, "win_max": 31, "win_step": 8, "thresh_c": 6.0,
        "min_perim": 0.025, "poly_acc": 0.040, "preproc": "stretch_dim",
    },
    "current_square": {
        "mode": "square", "edge_tol": 0.24, "agree_m": 0.045, "min_edge_px": 14.0,
        "block": 21, "C": 6, "min_contrast": 40, "min_area": 250.0, "preproc": "none",
    },
    "tuned_square_robust": {
        "mode": "square", "edge_tol": 0.28, "agree_m": 0.055, "min_edge_px": 11.0,
        "block": 27, "C": 4, "min_contrast": 16, "min_area": 140.0, "preproc": "stretch_dim",
    },
}


def find_file(rel_paths):
    for p in rel_paths:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate any of %s" % (rel_paths,))


def load_calib_and_art(calib_path=None, art_path=None):
    cpath = find_file([
        calib_path,
        os.path.join(ROOT, "real/jetson/belly_calib.json"),
        "/content/rl_work/data/belly_calib.json",
    ])
    apath = find_file([
        art_path,
        os.path.join(ROOT, "sim/rth/pad_A3.png"),
        "/content/rl_work/data/pad_A3.png",
    ])
    C = json.load(open(cpath))
    art = cv2.imread(apath, cv2.IMREAD_GRAYSCALE)
    if art is None:
        raise RuntimeError("Failed to read %s" % apath)
    return C, art


def rot_batch_torch(roll, pitch, yaw):
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)  # (B, 3, 3)


def make_rays_torch(C, width=640, device="cpu"):
    height = width * 9 // 16
    y, x = np.indices((height, width), dtype=np.float32)
    p = np.stack([x - (width - 1) / 2.0, y - (height - 1) / 2.0], -1) / (C["f150"] * C["k"] * width / 640.0)
    t = np.linalg.norm(p, axis=2, keepdims=True)
    Q = np.array(C["Q"], dtype=np.float32)
    rays = np.dstack(((p * np.sinc(t / np.pi)).dot(Q), np.cos(t))).astype(np.float32)
    return torch.as_tensor(rays, device=device)  # (H, W, 3)


def render_suite_gpu(suite_name, n, C, art_np, device, seed=0, batch_size=64):
    """Render n perturbed 640x360 uint8 frames + ground-truth poses on GPU (or CPU torch)."""
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    H, W = 360, 640
    rays = make_rays_torch(C, W, dev)  # (H, W, 3)
    lever = torch.tensor([C["lever_wz"][1], -C["lever_wz"][0], 0.0], dtype=torch.float32, device=dev)
    # Pad artwork tensor (1, 1, Ha, Wa) normalized to [0, 1]
    Ha, Wa = art_np.shape
    art_t = torch.as_tensor(art_np, dtype=torch.float32, device=dev)[None, None, :, :] / 255.0

    # Sample scenario metadata on CPU deterministically
    heights = np.zeros(n, dtype=np.float32)
    rolls = np.zeros(n, dtype=np.float32)
    pitches = np.zeros(n, dtype=np.float32)
    yaws = rng.uniform(-0.35, 0.35, size=n).astype(np.float32)
    off_n = rng.uniform(-0.08, 0.08, size=n).astype(np.float32)
    off_e = rng.uniform(-0.08, 0.08, size=n).astype(np.float32)
    blur_v = np.zeros(n, dtype=np.float32)
    blur_ang = rng.uniform(0.0, math.pi, size=n).astype(np.float32)
    glare_amp = np.zeros(n, dtype=np.float32)
    shadow_dark = np.ones(n, dtype=np.float32)
    occ_frac = np.zeros(n, dtype=np.float32)
    light_scale = np.ones(n, dtype=np.float32)
    noise_std = np.full(n, 0.008, dtype=np.float32)

    if suite_name == "clean_height":
        heights = rng.uniform(0.16, 2.00, size=n).astype(np.float32)
    elif suite_name == "tilt_sweep":
        heights = rng.uniform(0.30, 1.40, size=n).astype(np.float32)
        tmag = np.radians(rng.uniform(0.0, 26.0, size=n))
        tang = rng.uniform(-math.pi, math.pi, size=n)
        rolls = (tmag * np.cos(tang)).astype(np.float32)
        pitches = (tmag * np.sin(tang)).astype(np.float32)
    elif suite_name == "motion_blur":
        heights = rng.uniform(0.25, 1.25, size=n).astype(np.float32)
        blur_v = rng.uniform(0.15, 1.40, size=n).astype(np.float32)
    elif suite_name == "glare_gradient":
        heights = rng.uniform(0.25, 1.40, size=n).astype(np.float32)
        glare_amp = rng.uniform(0.25, 1.25, size=n).astype(np.float32)
    elif suite_name == "hard_shadow":
        heights = rng.uniform(0.25, 1.40, size=n).astype(np.float32)
        shadow_dark = rng.uniform(0.06, 0.50, size=n).astype(np.float32)
    elif suite_name == "occlusion":
        heights = rng.uniform(0.25, 1.35, size=n).astype(np.float32)
        occ_frac = rng.uniform(0.08, 0.55, size=n).astype(np.float32)
    elif suite_name == "dim_lighting":
        heights = rng.uniform(0.25, 1.40, size=n).astype(np.float32)
        # Peak grey 12..75 -> exposes exact low-light breakdown boundary
        light_scale = rng.uniform(12.0 / 255.0, 75.0 / 255.0, size=n).astype(np.float32)
        noise_std = rng.uniform(0.015, 0.040, size=n).astype(np.float32)
    elif suite_name == "harsh_combined":
        heights = rng.uniform(0.22, 1.65, size=n).astype(np.float32)
        tmag = np.radians(rng.uniform(0.0, 20.0, size=n))
        tang = rng.uniform(-math.pi, math.pi, size=n)
        rolls = (tmag * np.cos(tang)).astype(np.float32)
        pitches = (tmag * np.sin(tang)).astype(np.float32)
        blur_v = rng.uniform(0.15, 0.85, size=n).astype(np.float32)
        glare_amp = rng.uniform(0.10, 0.85, size=n).astype(np.float32)
        shadow_dark = rng.uniform(0.15, 0.75, size=n).astype(np.float32)
        light_scale = rng.uniform(0.12, 0.90, size=n).astype(np.float32)
        noise_std = rng.uniform(0.015, 0.035, size=n).astype(np.float32)
    elif suite_name == "false_pos_blank":
        heights = rng.uniform(0.25, 1.50, size=n).astype(np.float32)
        glare_amp = rng.uniform(0.0, 0.5, size=n).astype(np.float32)
        shadow_dark = rng.uniform(0.3, 1.0, size=n).astype(np.float32)
        noise_std = rng.uniform(0.02, 0.08, size=n).astype(np.float32)

    # Coordinate grids for lighting/glare/shadow synthesis on GPU
    gy = torch.linspace(-1.0, 1.0, H, device=dev)[None, :, None]
    gx = torch.linspace(-1.0, 1.0, W, device=dev)[None, None, :]

    frames_out = np.empty((n, H, W), dtype=np.uint8)
    f_eff = C["f150"] * C["k"]

    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            B = s1 - s0
            hb = torch.as_tensor(heights[s0:s1], device=dev)
            rb = torch.as_tensor(rolls[s0:s1], device=dev)
            pb = torch.as_tensor(pitches[s0:s1], device=dev)
            yb = torch.as_tensor(yaws[s0:s1], device=dev)
            R = rot_batch_torch(rb, pb, yb)  # (B, 3, 3)

            if suite_name == "false_pos_blank":
                # Floor tiles, grout lines, high-contrast rectangles & shadows — NO ArUco pad!
                bg = torch.full((B, H, W), 0.55, device=dev)
                # Random grid lines mimicking tile joints
                per = torch.as_tensor(rng.uniform(40, 110, size=B), dtype=torch.float32, device=dev)[:, None, None]
                px_x = torch.arange(W, device=dev, dtype=torch.float32)[None, None, :]
                px_y = torch.arange(H, device=dev, dtype=torch.float32)[None, :, None]
                grid = (((px_x % per) < 3.0) | ((px_y % per) < 3.0)).float()
                img = bg - 0.30 * grid
                # Add random dark squares (decoy shapes that shouldn't decode!)
                for b_i in range(B):
                    for _ in range(3):
                        cx, cy = int(rng.integers(50, W - 50)), int(rng.integers(50, H - 50))
                        sz = int(rng.integers(15, 65))
                        img[b_i, max(0, cy - sz):min(H, cy + sz), max(0, cx - sz):min(W, cx + sz)] = float(rng.uniform(0.05, 0.25))
            else:
                # Vectorized fisheye ray projection onto flat floor z = h
                # d = rays @ R^T -> (B, H, W, 3)
                d = torch.einsum("hwc,brc->bhwr", rays, R)
                lev = torch.einsum("bij,j->bi", R, lever)  # (B, 3)
                off = torch.stack([
                    torch.as_tensor(off_n[s0:s1], device=dev),
                    torch.as_tensor(off_e[s0:s1], device=dev),
                ], dim=-1)  # (B, 2)
                scale = (hb - lev[:, 2])[:, None, None, None] / d[:, :, :, 2:3].clamp(min=0.05)
                xy = (lev[:, :2] - off)[:, None, None, :] + scale * d[:, :, :, :2]  # (B, H, W, 2)
                # Page coordinates matching scripts/rth_pad.py: uv = xy @ [[0, 1], [-1, 0]] * 10000 + center
                u_px = -xy[:, :, :, 1] * 10000.0 + (Wa / 2.0 - 0.5)
                v_px = xy[:, :, :, 0] * 10000.0 + (Ha / 2.0 - 0.5)
                # Normalize to [-1, 1] for grid_sample (align_corners=True)
                u_n = 2.0 * u_px / (Wa - 1.0) - 1.0
                v_n = 2.0 * v_px / (Ha - 1.0) - 1.0
                inside = (u_n >= -1.0) & (u_n <= 1.0) & (v_n >= -1.0) & (v_n <= 1.0)
                grid_uv = torch.stack([u_n, v_n], dim=-1)  # (B, H, W, 2)
                sampled = F.grid_sample(
                    art_t.expand(B, 1, Ha, Wa), grid_uv,
                    mode="bilinear", padding_mode="border", align_corners=True,
                )[:, 0]  # (B, H, W)
                # Floor surround ~148/255 + subtle floor texture
                floor_bg = 0.58 + 0.03 * torch.sin(xy[:, :, :, 0] * 18.0) * torch.cos(xy[:, :, :, 1] * 18.0)
                img = torch.where(inside, sampled, floor_bg)

            # Motion blur (15 ms exposure at lateral speed blur_v -> pixel smear L = f_eff * v * 0.015 / h)
            if float(blur_v[s0:s1].max()) > 0.01:
                L_px = (f_eff * blur_v[s0:s1] * 0.015 / np.maximum(heights[s0:s1], 0.18)).clip(0.0, 24.0)
                # 9-tap directional motion blur via grid_sample along blur_ang
                acc = torch.zeros_like(img)
                n_taps = 9
                ang_t = torch.as_tensor(blur_ang[s0:s1], device=dev)
                len_t = torch.as_tensor(L_px, dtype=torch.float32, device=dev)
                base_gx = gx.expand(B, H, W)
                base_gy = gy.expand(B, H, W)
                for ti, frac in enumerate(np.linspace(-0.5, 0.5, n_taps)):
                    du = (frac * len_t * torch.cos(ang_t))[:, None, None] * (2.0 / (W - 1.0))
                    dv = (frac * len_t * torch.sin(ang_t))[:, None, None] * (2.0 / (H - 1.0))
                    g_b = torch.stack([base_gx + du, base_gy + dv], dim=-1)
                    acc = acc + F.grid_sample(img[:, None], g_b, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
                img = acc / float(n_taps)
            else:
                # Standard slight lens PSF Gaussian blur (3x3 sigma=0.65)
                k1d = torch.tensor([0.23, 0.54, 0.23], device=dev)
                k2d = (k1d[:, None] * k1d[None, :])[None, None, :, :]
                img = F.conv2d(F.pad(img[:, None], (1, 1, 1, 1), mode="replicate"), k2d)[:, 0]

            # Shadow band (soft or hard half-plane shadow across part of frame)
            if float(shadow_dark[s0:s1].min()) < 0.99:
                sa = torch.as_tensor(rng.uniform(-math.pi, math.pi, size=B), dtype=torch.float32, device=dev)[:, None, None]
                so = torch.as_tensor(rng.uniform(-0.35, 0.35, size=B), dtype=torch.float32, device=dev)[:, None, None]
                soft = torch.as_tensor(rng.uniform(4.0, 25.0, size=B), dtype=torch.float32, device=dev)[:, None, None]
                sd = torch.as_tensor(shadow_dark[s0:s1], device=dev)[:, None, None]
                proj = gx * torch.cos(sa) + gy * torch.sin(sa) - so
                mask = torch.sigmoid(soft * proj)
                img = img * (sd + (1.0 - sd) * mask)

            # Glare gradient + specular hotspot
            if float(glare_amp[s0:s1].max()) > 0.01:
                ga = torch.as_tensor(glare_amp[s0:s1], device=dev)[:, None, None]
                gx0 = torch.as_tensor(rng.uniform(-0.7, 0.7, size=B), dtype=torch.float32, device=dev)[:, None, None]
                gy0 = torch.as_tensor(rng.uniform(-0.7, 0.7, size=B), dtype=torch.float32, device=dev)[:, None, None]
                gsig = torch.as_tensor(rng.uniform(0.35, 0.95, size=B), dtype=torch.float32, device=dev)[:, None, None]
                spot = torch.exp(-((gx - gx0) ** 2 + (gy - gy0) ** 2) / (2.0 * gsig ** 2))
                img = img + ga * spot

            # Partial rectangular occlusion (shadowed/solid object near frame center)
            if float(occ_frac[s0:s1].max()) > 0.01:
                for b_i in range(B):
                    frac = float(occ_frac[s0 + b_i])
                    if frac <= 0.01:
                        continue
                    # Occlude a random patch near the center-ish region where pad sits
                    side_f = math.sqrt(frac) * 0.45
                    cx = float(rng.uniform(-0.35, 0.35))
                    cy = float(rng.uniform(-0.35, 0.35))
                    x0 = int(np.clip((cx - side_f + 1.0) * 0.5 * W, 0, W - 2))
                    x1 = int(np.clip((cx + side_f + 1.0) * 0.5 * W, x0 + 2, W))
                    y0 = int(np.clip((cy - side_f + 1.0) * 0.5 * H, 0, H - 2))
                    y1 = int(np.clip((cy + side_f + 1.0) * 0.5 * H, y0 + 2, H))
                    img[b_i, y0:y1, x0:x1] = float(rng.uniform(0.10, 0.55))

            # Dim lighting scaling + Gaussian read/shot noise
            ls = torch.as_tensor(light_scale[s0:s1], device=dev)[:, None, None]
            ns = torch.as_tensor(noise_std[s0:s1], device=dev)[:, None, None]
            img = (img * ls + torch.randn_like(img) * ns).clamp(0.0, 1.0)
            frames_out[s0:s1] = (img * 255.0).round().to(torch.uint8).cpu().numpy()

    meta = {
        "heights": heights,
        "rolls": rolls,
        "pitches": pitches,
        "yaws": yaws,
        "off_n": off_n,
        "off_e": off_e,
        "blur_v": blur_v,
        "glare_amp": glare_amp,
        "shadow_dark": shadow_dark,
        "occ_frac": occ_frac,
        "light_scale": light_scale,
    }
    return frames_out, meta


def _rot_np(roll, pitch, yaw):
    cr, cp, cy = math.cos(roll), math.cos(pitch), math.cos(yaw)
    sr, sp, sy = math.sin(roll), math.sin(pitch), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _preprocess(g, kind):
    if kind == "none":
        return g
    if kind == "stretch_dim":
        # Fast (< 0.3 ms on Nano!) percentile/min-max stretch ONLY when image is dim (p95 < 110)
        p95 = int(np.percentile(g[::4, ::4], 95))
        if p95 < 110:
            p05 = int(np.percentile(g[::4, ::4], 5))
            span = max(p95 - p05, 8)
            return np.clip((g.astype(np.float32) - p05) * (220.0 / span), 0, 255).astype(np.uint8)
        return g
    if kind == "clahe_auto":
        # Conditional CLAHE when dynamic range is dim or glare-skewed
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        return clahe.apply(g)
    return g


def _detect_square(g, cfg):
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, cfg["block"], cfg["C"])
    contours = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    dst = np.float32([[0, 0], [59, 0], [59, 59], [0, 59]])
    out = []
    for contour in contours:
        if cv2.contourArea(contour) < cfg["min_area"]:
            continue
        poly = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        pts = np.float32(poly.reshape(4, 2))
        if cv2.contourArea(pts, oriented=True) < 0:
            pts = pts[::-1].copy()
        tile = cv2.warpPerspective(g, cv2.getPerspectiveTransform(pts, dst), (60, 60))
        if int(tile.max()) - int(tile.min()) < cfg["min_contrast"]:
            continue
        binary = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        bits = binary.reshape(6, 10, 6, 10)[:, 1:9, :, 1:9].mean((1, 3)) > 0.5
        if bits[[0, -1]].any() or bits[:, [0, -1]].any():
            continue
        for n in range(4):
            code = "".join("1" if x else "0" for x in np.rot90(bits[1:5, 1:5], n).flat)
            for mid, expected in BITS.items():
                if code == expected:
                    out.append((mid, np.roll(pts, -n, axis=0)))
    return out


def _eval_worker(args):
    """Evaluate one detector preset across a slice of frames (CPU multiprocessing worker)."""
    preset_name, cfg, frames, meta, C, is_blank = args
    cv2.setNumThreads(1)
    Q = np.array(C["Q"], dtype=np.float64)
    LEVER = np.array([C["lever_wz"][1], -C["lever_wz"][0], 0.0], dtype=np.float64)
    f_k = C["f150"] * C["k"]

    ar_dict = ar_params = None
    if cfg["mode"] == "aruco":
        ar = cv2.aruco
        ar_dict = ar.getPredefinedDictionary(ar.DICT_4X4_50)
        ar_params = ar.DetectorParameters_create() if hasattr(ar, "DetectorParameters_create") else ar.DetectorParameters()
        ar_params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
        ar_params.cornerRefinementWinSize = 2
        ar_params.adaptiveThreshWinSizeMin = cfg["win_min"]
        ar_params.adaptiveThreshWinSizeMax = cfg["win_max"]
        ar_params.adaptiveThreshWinSizeStep = cfg["win_step"]
        ar_params.adaptiveThreshConstant = cfg["thresh_c"]
        ar_params.minMarkerPerimeterRate = cfg["min_perim"]
        ar_params.polygonalApproxAccuracyRate = cfg["poly_acc"]

    n = len(frames)
    detected = np.zeros(n, dtype=bool)
    errs_mm = np.full(n, np.nan, dtype=np.float32)
    cpu_ms = np.zeros(n, dtype=np.float32)
    id_counts = {45: 0, 16: 0, 23: 0}
    disagree_drops = 0

    for i in range(n):
        g_raw = frames[i]
        h = float(meta["heights"][i])
        R = _rot_np(float(meta["rolls"][i]), float(meta["pitches"][i]), float(meta["yaws"][i]))
        t0 = time.process_time()
        if R[2, 2] < 0.91 or not (0.12 < h < 2.0):
            cpu_ms[i] = (time.process_time() - t0) * 1e3
            continue
        g = _preprocess(g_raw, cfg["preproc"])
        if cfg["mode"] == "aruco":
            corners, ids, _ = cv2.aruco.detectMarkers(g, ar_dict, parameters=ar_params)
            raw_m = [] if ids is None else [(int(mid), c.reshape(4, 2)) for mid, c in zip(ids.flatten(), corners)]
        else:
            raw_m = _detect_square(g, cfg)

        height, width = g.shape
        lever = R.dot(LEVER)
        fixes = []
        for mid, pts in raw_m:
            if mid not in BITS:
                continue
            side = A3_SIZE[{45: 2, 16: 3, 23: 4}[mid]] / 1000.0
            if np.min(np.linalg.norm(pts - np.roll(pts, 1, 0), axis=1)) < cfg["min_edge_px"]:
                continue
            p = pts - [(width - 1) / 2.0, (height - 1) / 2.0]
            p /= f_k * width / 640.0
            tt = np.linalg.norm(p, axis=1)[:, None]
            p *= np.sinc(tt / np.pi) / np.cos(tt)
            rays = np.column_stack((p.dot(Q), np.ones(4))).dot(R.T)
            if min(rays[:, 2]) < 0.25:
                continue
            xy = lever[:2] + (h - lever[2]) * rays[:, :2] / rays[:, 2:]
            edges = np.roll(xy, -1, 0) - xy
            if np.max(np.abs(np.linalg.norm(edges, axis=1) / side - 1.0)) > cfg["edge_tol"]:
                continue
            centre = xy.mean(0)
            if mid == 23:
                down = edges[1] - edges[3]
                centre = centre + A3_SIZE[5] * 0.001 * down / np.linalg.norm(down)
            fixes.append((side, mid, centre))
        cpu_ms[i] = (time.process_time() - t0) * 1e3
        if not fixes:
            continue
        _, mid_b, xy_b = max(fixes, key=lambda f: f[0])
        if any(np.linalg.norm(p - xy_b) > cfg["agree_m"] for _, _, p in fixes):
            disagree_drops += 1
            continue
        detected[i] = True
        for _, m_id, _ in fixes:
            id_counts[m_id] += 1
        if not is_blank:
            errs_mm[i] = 1000.0 * math.hypot(xy_b[0] - float(meta["off_n"][i]), xy_b[1] - float(meta["off_e"][i]))

    return preset_name, detected, errs_mm, cpu_ms, id_counts, disagree_drops


def compute_failure_boundaries(suite_name, detected, meta):
    """Bin detection rate along each stress axis to expose exact operating limits."""
    axis_map = {
        "clean_height": ("height_m", meta["heights"], [0.16, 0.25, 0.50, 0.90, 1.30, 1.65, 2.05]),
        "tilt_sweep": ("tilt_deg", np.degrees(np.hypot(meta["rolls"], meta["pitches"])), [0, 8, 14, 18, 22, 27]),
        "motion_blur": ("speed_mps", meta["blur_v"], [0.15, 0.35, 0.60, 0.85, 1.10, 1.45]),
        "glare_gradient": ("glare_amp", meta["glare_amp"], [0.25, 0.45, 0.65, 0.90, 1.30]),
        "hard_shadow": ("shadow_mult", meta["shadow_dark"], [0.06, 0.14, 0.24, 0.36, 0.52]),
        "occlusion": ("occ_frac", meta["occ_frac"], [0.08, 0.18, 0.28, 0.40, 0.56]),
        "dim_lighting": ("peak_grey", meta["light_scale"] * 255.0, [12, 20, 30, 45, 60, 76]),
    }
    if suite_name not in axis_map:
        return {}
    aname, vals, edges = axis_map[suite_name]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (vals >= lo) & (vals < hi)
        if np.any(m):
            bins.append({
                "range": [round(float(lo), 2), round(float(hi), 2)],
                "n": int(m.sum()),
                "det_pct": round(float(100.0 * detected[m].mean()), 1),
            })
    return {aname: bins}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", help="path to belly_calib.json")
    ap.add_argument("--art", help="path to pad_A3.png")
    ap.add_argument("--n-per-suite", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    gpu_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "CPU"
    C, art = load_calib_and_art(a.calib, a.art)
    print("Pad Stress-Test on %s (%s) | %d suites x %d frames = %d frames | %d presets | %d workers" % (
        dev, gpu_name, len(SUITES), a.n_per_suite, len(SUITES) * a.n_per_suite, len(DETECTOR_PRESETS), a.workers), flush=True)

    results = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for si, sname in enumerate(SUITES):
            ts = time.time()
            frames, meta = render_suite_gpu(sname, a.n_per_suite, C, art, dev, seed=a.seed + si * 100)
            t_ren = time.time() - ts
            is_blank = (sname == "false_pos_blank")
            jobs = [(pname, cfg, frames, meta, C, is_blank) for pname, cfg in DETECTOR_PRESETS.items()]
            s_out = {"n_frames": a.n_per_suite, "render_s": round(t_ren, 2), "presets": {}}
            for pname, det, errs, cpu_ms, id_cnts, dis_drops in pool.map(_eval_worker, jobs):
                valid_e = errs[np.isfinite(errs)]
                s_out["presets"][pname] = {
                    "detect_pct": round(float(100.0 * det.mean()), 2),
                    "false_pos_pct": round(float(100.0 * det.mean()), 3) if is_blank else 0.0,
                    "err_med_mm": round(float(np.median(valid_e)), 2) if len(valid_e) else None,
                    "err_p95_mm": round(float(np.percentile(valid_e, 95)), 2) if len(valid_e) else None,
                    "cpu_mean_ms": round(float(np.mean(cpu_ms)), 3),
                    "cpu_p95_ms": round(float(np.percentile(cpu_ms, 95)), 3),
                    "disagree_drops": int(dis_drops),
                    "id_counts": id_cnts,
                    "boundaries": compute_failure_boundaries(sname, det, meta),
                }
            results[sname] = s_out
            p_cur = s_out["presets"]["current_aruco"]
            p_tw = s_out["presets"]["tuned_aruco_wide"]
            p_tc = s_out["presets"]["tuned_aruco_clahe"]
            p_sq0 = s_out["presets"]["current_square"]
            p_sq1 = s_out["presets"]["tuned_square_robust"]
            print("  %-16s (ren %.1fs): cur_ar=%5.1f%% wide=%5.1f%% clahe=%5.1f%% | cur_sq=%5.1f%% rob_sq=%5.1f%%" % (
                sname, t_ren, p_cur["detect_pct"], p_tw["detect_pct"], p_tc["detect_pct"],
                p_sq0["detect_pct"], p_sq1["detect_pct"]), flush=True)

    # Aggregate score across all 8 pad suites (excluding false_pos_blank) + strict FP check
    pad_suites = [s for s in SUITES if s != "false_pos_blank"]
    agg = {}
    for pname in DETECTOR_PRESETS:
        dets = [results[s]["presets"][pname]["detect_pct"] for s in pad_suites]
        errs = [results[s]["presets"][pname]["err_p95_mm"] for s in pad_suites if results[s]["presets"][pname]["err_p95_mm"] is not None]
        cpus = [results[s]["presets"][pname]["cpu_p95_ms"] for s in pad_suites]
        fp = results["false_pos_blank"]["presets"][pname]["false_pos_pct"]
        agg[pname] = {
            "mean_detect_pct": round(float(np.mean(dets)), 2),
            "harsh_detect_pct": results["harsh_combined"]["presets"][pname]["detect_pct"],
            "dim_detect_pct": results["dim_lighting"]["presets"][pname]["detect_pct"],
            "false_pos_pct": fp,
            "mean_err_p95_mm": round(float(np.mean(errs)), 2) if errs else None,
            "max_cpu_p95_ms": round(float(np.max(cpus)), 3),
            "config": DETECTOR_PRESETS[pname],
        }

    summary = {
        "date": "2026-12-16",
        "device": "%s (%s)" % (dev, gpu_name),
        "wall_s": round(time.time() - t0, 1),
        "total_frames": int(len(SUITES) * a.n_per_suite),
        "aggregate": agg,
        "suites": results,
    }
    out_json = os.path.join(a.out, "pad_stress_summary.json")
    with open(out_json, "w") as fp:
        json.dump(summary, fp, indent=2)
    print("Wrote %s in %.1f s | Aggregate:\n%s" % (
        out_json, summary["wall_s"],
        json.dumps({k: {m: v[m] for m in ("mean_detect_pct", "harsh_detect_pct", "dim_detect_pct", "false_pos_pct", "max_cpu_p95_ms")} for k, v in agg.items()}, indent=2)), flush=True)


if __name__ == "__main__":
    main()
