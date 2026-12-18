#!/usr/bin/env python3
"""Wave-5 SOTA R&D: RealSense D430 11.5-deg-Pitched Depth Safe Landing Zone (SLZ) Scorer.

Benchmarks 5 geometric SLZ scoring algorithms (strict Python 3.6.9 + NumPy/OpenCV, < 2 ms budget)
for a 1.0 m x 1.0 m Tarot T810 landing footprint viewed by the forward-tilted RealSense D430
(640x480, fx=fy=385 px, B=49.9 mm, mount_pitch=11.5 deg nose-down, cam_dz=0.06 m, cam_dx=0.14 m)
at 1.0-1.8 m AGL under +/-10 deg hover roll/pitch, +/-0.5 deg IMU attitude bias, spatially
correlated 0.25 px passive stereo disparity noise, patchy passive-stereo holes, and edge flying
pixels.

Methods compared:
  M0_px4_grid        PX4/PX4-Avoidance safe_landing_planner style 2D grid mean/std baseline
  M1_plane_ransac    Classic 3-point RANSAC ground plane (cam_tilt_check.py / Johnson 2002 style)
  M2_integral_normal Holzer et al. (IROS 2012) validity-normalized integral-image surface normals
  M3_het_grid_slz    PROPOSED single-frame heteroscedastic 2.5D grid + Huber-IRLS plane +
                     noise-normalized step/cluster/roughness/elevation scorer (< 1 ms)
  M4_multiframe_slz  PROPOSED multi-frame (K=5 / approach-memory) 3.0 m x 3.0 m robot-centric
                     inverse-variance elevation map + O(1) integral-image safe-spot search

Run:
  OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_safe_landing_zone.py
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# D430 optical geometry & noise constants (Tarot T810 + Kakute H7)
# ---------------------------------------------------------------------------
D430_FX = 385.0
D430_FY = 385.0
D430_CX = 320.0
D430_CY = 240.0
D430_W = 640
D430_H = 480
D430_BASELINE_M = 0.0499
D430_MOUNT_PITCH_DEG = 11.5
D430_CAM_DZ_M = 0.06
D430_CAM_DX_M = 0.14

STATUS_SAFE = "SAFE"
STATUS_UNSAFE = "UNSAFE"
STATUS_UNKNOWN = "UNKNOWN"


def fov_ground_bounds(hagl, roll=0.0, pitch=0.0, mount_pitch_deg=D430_MOUNT_PITCH_DEG,
                      cam_dz=D430_CAM_DZ_M, cam_dx=D430_CAM_DX_M,
                      fy=D430_FY, cy=D430_CY, h_px=D430_H):
    """Return (h_cam, x_near_m, x_far_m) of the D430 bottom/center rays hitting z=0 flat floor."""
    mp = math.radians(mount_pitch_deg)
    cr, cp, sp = math.cos(roll), math.cos(pitch), math.sin(pitch)
    h_cam = hagl + sp * cam_dx + cp * cr * cam_dz
    # Bottom pixel (v = h_px - 1) depression angle below horizontal in pitch plane (roll=0 approx)
    half_vfov = math.atan((h_px - 1.0 - cy) / fy)
    dep_bottom = mp + half_vfov - pitch
    dep_center = mp - pitch
    x_cam = cp * cam_dx
    x_near = (x_cam + h_cam / math.tan(dep_bottom)) if dep_bottom > 0.05 else float("inf")
    x_center = (x_cam + h_cam / math.tan(dep_center)) if dep_center > 0.05 else float("inf")
    return h_cam, x_near, x_center


def level_frame_basis(roll, pitch, mount_pitch_deg=D430_MOUNT_PITCH_DEG):
    """Return 3x3 rotation R_lvl_cam mapping optical (x_right, y_down, z_fwd) -> level (X_fwd, Y_right, Z_up)."""
    mp = math.radians(mount_pitch_deg)
    cq, sq = math.cos(mp), math.sin(mp)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Camera optical (x_c, y_c, z_c) -> body FRD (f_b, r_b, d_b):
    #   f_b = cq*z_c - sq*y_c,  r_b = x_c,  d_b = sq*z_c + cq*y_c
    R_bc = np.array([
        [0.0, -sq, cq],
        [1.0, 0.0, 0.0],
        [0.0, cq, sq],
    ], dtype=np.float64)
    # Body FRD -> level FRD (matches real/jetson/depth_obstacle.py:193-216 bit-for-bit):
    #   f_l = cp*f_b + sp*sr*r_b + sp*cr*d_b
    #   r_l = cr*r_b - sr*d_b
    #   d_l = -sp*f_b + cp*sr*r_b + cp*cr*d_b
    # Convert d_l -> Z_up = -d_l:
    R_lb = np.array([
        [cp, sp * sr, sp * cr],
        [0.0, cr, -sr],
        [sp, -cp * sr, -cp * cr],
    ], dtype=np.float64)
    return R_lb.dot(R_bc)


# ---------------------------------------------------------------------------
# Physically calibrated D430 3D ray-caster & realistic passive stereo noise
# ---------------------------------------------------------------------------
class D430SceneSimulator(object):
    """Exact ray-cast D430 depth simulator with AABB occlusion, sloped planes, steps, and D400 noise."""

    def __init__(self, w=D430_W, h=D430_H, fx=D430_FX, fy=D430_FY, cx=D430_CX, cy=D430_CY,
                 baseline_m=D430_BASELINE_M, mount_pitch_deg=D430_MOUNT_PITCH_DEG,
                 cam_dz=D430_CAM_DZ_M, cam_dx=D430_CAM_DX_M):
        self.w = int(w)
        self.h = int(h)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.baseline_m = float(baseline_m)
        self.mount_pitch_deg = float(mount_pitch_deg)
        self.cam_dz = float(cam_dz)
        self.cam_dx = float(cam_dx)
        u = np.arange(self.w, dtype=np.float32)
        v = np.arange(self.h, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        self._xn = (uu - self.cx) / self.fx
        self._yn = (vv - self.cy) / self.fy

    def render_depth(self, hagl, roll, pitch, scene, rng,
                     cam_xy=(0.0, 0.0), sigma_disp_px=0.25,
                     hole_frac=0.10, flying_frac=0.003, max_range_m=7.5):
        """Render 16UC1 mm depth frame for scene dict with exact ray-AABB occlusion + D400 noise.

        scene keys:
          plane_a, plane_b, plane_c: floor plane Z = plane_a*(X-x0) + plane_b*(Y-y0) + plane_c
          plane_origin: (x0, y0)
          boxes: list of (x0, x1, y0, y1, z0, z1) world AABBs (solid occluding obstacles)
          step: optional dict(origin=(x0,y0), normal=(nx,ny), h_step=float) for raised curb or drop-off
          blank_holes: optional float override for passive stereo dropout fraction
        """
        R = level_frame_basis(roll, pitch, self.mount_pitch_deg).astype(np.float32)
        cr, cp, sp = math.cos(roll), math.cos(pitch), math.sin(pitch)
        h_cam = float(hagl + sp * self.cam_dx + cp * cr * self.cam_dz)
        x_cam = float(cam_xy[0] + cp * self.cam_dx)
        y_cam = float(cam_xy[1])

        # World ray directions per unit optical depth z_c: (dx, dy, dz_up)
        dx = R[0, 0] * self._xn + R[0, 1] * self._yn + R[0, 2]
        dy = R[1, 0] * self._xn + R[1, 1] * self._yn + R[1, 2]
        dz = R[2, 0] * self._xn + R[2, 1] * self._yn + R[2, 2]

        zc = np.full((self.h, self.w), max_range_m, dtype=np.float32)

        # 1. Floor / sloped plane: Z = a*(X - ox) + b*(Y - oy) + c
        pa = float(scene.get("plane_a", 0.0))
        pb = float(scene.get("plane_b", 0.0))
        pc = float(scene.get("plane_c", 0.0))
        ox, oy = scene.get("plane_origin", (0.0, 0.0))
        step_cfg = scene.get("step", None)

        if step_cfg is None:
            denom = dz - pa * dx - pb * dy
            num = pc + pa * (x_cam - ox) + pb * (y_cam - oy) - h_cam
            hit = denom < -1e-5
            t_pl = np.where(hit, num / np.where(hit, denom, -1.0), max_range_m)
            good = hit & (t_pl > 0.25) & (t_pl < zc)
            zc = np.where(good, t_pl, zc)
        else:
            # Two half-planes Z=0 (s < 0) and Z=h_step (s >= 0) plus vertical riser at s = 0
            sx0, sy0 = step_cfg["origin"]
            snx, sny = step_cfg["normal"]
            hs = float(step_cfg["h_step"])
            hit_g = dz < -1e-5
            denom_safe = np.where(hit_g, dz, -1.0)
            t0 = np.where(hit_g, (0.0 - h_cam) / denom_safe, max_range_m)
            t1 = np.where(hit_g, (hs - h_cam) / denom_safe, max_range_m)
            x0h = x_cam + t0 * dx
            y0h = y_cam + t0 * dy
            s0 = (x0h - sx0) * snx + (y0h - sy0) * sny
            ok0 = hit_g & (t0 > 0.25) & (t0 < zc) & (s0 < 0.0)
            zc = np.where(ok0, t0, zc)
            x1h = x_cam + t1 * dx
            y1h = y_cam + t1 * dy
            s1 = (x1h - sx0) * snx + (y1h - sy0) * sny
            ok1 = hit_g & (t1 > 0.25) & (t1 < zc) & (s1 >= 0.0)
            zc = np.where(ok1, t1, zc)
            # Vertical riser face at (X-sx0)*snx + (Y-sy0)*sny = 0, Z between min(0, hs) and max(0, hs)
            ds = dx * snx + dy * sny
            r_hit = np.abs(ds) > 1e-5
            tr = np.where(r_hit, -((x_cam - sx0) * snx + (y_cam - sy0) * sny) / np.where(r_hit, ds, 1.0), max_range_m)
            zr = h_cam + tr * dz
            zlo, zhi = min(0.0, hs), max(0.0, hs)
            okr = r_hit & (tr > 0.25) & (tr < zc) & (zr >= zlo) & (zr <= zhi)
            zc = np.where(okr, tr, zc)

        # 2. Solid 3D AABB obstacles (exact slab ray-box intersection -> realistic occlusion shadows!)
        boxes = scene.get("boxes", ())
        if boxes:
            inv_dx = np.where(np.abs(dx) > 1e-7, 1.0 / np.where(np.abs(dx) > 1e-7, dx, 1.0), 1e9)
            inv_dy = np.where(np.abs(dy) > 1e-7, 1.0 / np.where(np.abs(dy) > 1e-7, dy, 1.0), 1e9)
            inv_dz = np.where(np.abs(dz) > 1e-7, 1.0 / np.where(np.abs(dz) > 1e-7, dz, 1.0), 1e9)
            for (bx0, bx1, by0, by1, bz0, bz1) in boxes:
                tx1 = (bx0 - x_cam) * inv_dx
                tx2 = (bx1 - x_cam) * inv_dx
                ty1 = (by0 - y_cam) * inv_dy
                ty2 = (by1 - y_cam) * inv_dy
                tz1 = (bz0 - h_cam) * inv_dz
                tz2 = (bz1 - h_cam) * inv_dz
                tmin = np.maximum(np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2)), np.minimum(tz1, tz2))
                tmax = np.minimum(np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2)), np.maximum(tz1, tz2))
                bhit = (tmax >= np.maximum(tmin, np.float32(0.25))) & (tmin < zc)
                zc = np.where(bhit, np.maximum(tmin, np.float32(0.25)), zc)

        valid = zc < (max_range_m - 0.05)

        # 3. Realistic Intel RealSense D430 passive stereo disparity noise (correlated 5x5 SGM blocks)
        if sigma_disp_px > 0.0:
            raw_n = rng.normal(0.0, 1.0, (self.h, self.w)).astype(np.float32)
            # Mild 5x5 spatial correlation matching 7x7 SGM window; renormalize to exact sigma_disp_px
            corr_n = cv2.GaussianBlur(raw_n, (5, 5), 1.1)
            corr_n *= float(sigma_disp_px / max(float(np.std(corr_n)), 1e-6))
            disp = (self.fx * self.baseline_m) / np.maximum(zc, np.float32(0.25))
            disp_noisy = np.maximum(disp + corr_n, np.float32(0.5))
            zc_noisy = (self.fx * self.baseline_m) / disp_noisy
        else:
            zc_noisy = zc.copy()

        # 4. Flying pixels (edge bleed + sparse stray stereo mismatch spikes)
        if flying_frac > 0.0:
            gx = np.abs(cv2.Sobel(zc, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(zc, cv2.CV_32F, 0, 1, ksize=3))
            edge = (gx + gy) > 0.12
            fly_mask = (rng.random((self.h, self.w)) < flying_frac) | (
                edge & (rng.random((self.h, self.w)) < min(0.25, flying_frac * 35.0))
            )
            if fly_mask.any():
                spikes = rng.uniform(-0.45, 0.55, (self.h, self.w)).astype(np.float32)
                zc_noisy = np.where(fly_mask, np.clip(zc_noisy + spikes, 0.30, max_range_m), zc_noisy)

        # 5. Patchy passive-stereo dropout holes (low-texture / glossy floor regions)
        hf = float(scene.get("blank_holes", hole_frac))
        if hf > 0.0:
            hole_seed = scene.get("hole_seed", None)
            if hole_seed is not None:
                # Persistent glossy/blank floor reflectance map (same world patches stay untextured across frames!)
                rng_h = np.random.default_rng(int(hole_seed))
                low_f = rng_h.normal(0.0, 1.0, (self.h // 8, self.w // 8)).astype(np.float32)
                low_f += rng.normal(0.0, 0.12, (self.h // 8, self.w // 8)).astype(np.float32)
            else:
                low_f = rng.normal(0.0, 1.0, (self.h // 8, self.w // 8)).astype(np.float32)
            low_f = cv2.resize(cv2.GaussianBlur(low_f, (5, 5), 1.2), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            thr_h = float(np.percentile(low_f, 100.0 * min(max(hf, 0.0), 0.999)))
            holes = low_f <= thr_h
            valid = valid & (~holes)

        depth_mm = np.where(valid, np.clip(np.rint(zc_noisy * 1000.0), 1.0, 65535.0), 0.0).astype(np.uint16)
        return depth_mm


# ---------------------------------------------------------------------------
# Shared fast ROI back-projection helper (zero allocations in hot path, Py3.6)
# ---------------------------------------------------------------------------
class _D430Projector(object):
    """Cached separable D430 ray table + O(1) 8-corner landing-prism image ROI selector."""

    def __init__(self, w=D430_W, h=D430_H, fx=D430_FX, fy=D430_FY, cx=D430_CX, cy=D430_CY,
                 baseline_m=D430_BASELINE_M, mount_pitch_deg=D430_MOUNT_PITCH_DEG,
                 cam_dz=D430_CAM_DZ_M, cam_dx=D430_CAM_DX_M, step=2):
        self.w = int(w)
        self.h = int(h)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.baseline_m = float(baseline_m)
        self.mount_pitch_deg = float(mount_pitch_deg)
        self.mp = math.radians(mount_pitch_deg)
        self.cam_dz = float(cam_dz)
        self.cam_dx = float(cam_dx)
        self.step = int(step)
        self._fx_b = float(self.fx * self.baseline_m)
        u = np.arange(0, self.w, self.step, dtype=np.float32)
        v = np.arange(0, self.h, self.step, dtype=np.float32)
        self._u = u
        self._v = v
        self._xn = (u - self.cx) / self.fx
        self._yn = (v - self.cy) / self.fy
        cq, sq = math.cos(self.mp), math.sin(self.mp)
        self._fb_y = (cq - sq * self._yn).astype(np.float32)
        self._db_y = (sq + cq * self._yn).astype(np.float32)
        self._rb_x = self._xn.astype(np.float32)

    def prism_roi(self, x_c, y_c, half_m, hagl, roll, pitch, z_lo=-0.35, z_hi=0.85):
        """Project 8 corners of landing prism into subsampled (v0, v1, u0, u1) indices."""
        R = level_frame_basis(roll, pitch, self.mount_pitch_deg)  # level_from_cam
        cr, cp, sp = math.cos(roll), math.cos(pitch), math.sin(pitch)
        h_cam = hagl + sp * self.cam_dx + cp * cr * self.cam_dz
        x_cam = cp * self.cam_dx
        # Corners in level frame relative to camera
        xs = (x_c - half_m - x_cam, x_c + half_m - x_cam)
        ys = (y_c - half_m, y_c + half_m)
        zs = (z_lo - h_cam, z_hi - h_cam)
        umin, vmin = self.w, self.h
        umax, vmax = -1, -1
        RT = R.T
        for xx in xs:
            for yy in ys:
                for zz in zs:
                    xc = RT[0, 0] * xx + RT[0, 1] * yy + RT[0, 2] * zz
                    yc = RT[1, 0] * xx + RT[1, 1] * yy + RT[1, 2] * zz
                    zc = RT[2, 0] * xx + RT[2, 1] * yy + RT[2, 2] * zz
                    if zc > 0.15:
                        u_p = self.fx * (xc / zc) + self.cx
                        v_p = self.fy * (yc / zc) + self.cy
                        if u_p < umin:
                            umin = u_p
                        if u_p > umax:
                            umax = u_p
                        if v_p < vmin:
                            vmin = v_p
                        if v_p > vmax:
                            vmax = v_p
        if umax < 0 or vmax < 0 or umin >= self.w or vmin >= self.h:
            return 0, 0, 0, 0
        s = self.step
        u0 = max(0, int(math.floor(umin / s)) - 1)
        u1 = min(len(self._u), int(math.ceil(umax / s)) + 2)
        v0 = max(0, int(math.floor(vmin / s)) - 1)
        v1 = min(len(self._v), int(math.ceil(vmax / s)) + 2)
        return v0, v1, u0, u1

    def project_footprint_points(self, depth_u16, hagl, roll, pitch, x_c, y_c, half_m=0.5,
                                 z_min=-0.60, z_max=1.10, r_min=0.30, r_max=6.5, pad_m=0.0,
                                 speckle_filter=False):
        """Fast separable projection of pixels falling inside [x_c +- (half+pad), y_c +- (half+pad)]."""
        v0, v1, u0, u1 = self.prism_roi(x_c, y_c, half_m + pad_m, hagl, roll, pitch)
        if v1 <= v0 or u1 <= u0:
            return None
        s = self.step
        sub = depth_u16[v0 * s:v1 * s:s, u0 * s:u1 * s:s]
        if sub.size == 0:
            return None
        z_c = sub.astype(np.float32) * np.float32(0.001)
        valid = (sub > 0) & (z_c >= np.float32(r_min)) & (z_c <= np.float32(r_max))
        if not valid.any():
            return None
        # Optional vectorized 4-neighbor depth-speckle filter (~0.05 ms): kills isolated flying pixels
        # without smearing real step edges or contaminating hole masks.
        if speckle_filter and z_c.shape[0] >= 3 and z_c.shape[1] >= 3:
            sig_r = np.maximum(np.float32(0.11), z_c * z_c * np.float32(0.25 * 2.8 / self._fx_b))
            agree = np.zeros(z_c.shape, dtype=np.uint8)
            agree[1:, :] += (valid[:-1, :] & (np.abs(z_c[1:, :] - z_c[:-1, :]) <= sig_r[1:, :]))
            agree[:-1, :] += (valid[1:, :] & (np.abs(z_c[:-1, :] - z_c[1:, :]) <= sig_r[:-1, :]))
            agree[:, 1:] += (valid[:, :-1] & (np.abs(z_c[:, 1:] - z_c[:, :-1]) <= sig_r[:, 1:]))
            agree[:, :-1] += (valid[:, 1:] & (np.abs(z_c[:, :-1] - z_c[:, 1:]) <= sig_r[:, :-1]))
            valid = valid & (agree >= 1)
            if not valid.any():
                return None

        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        h_cam = np.float32(hagl + sp * self.cam_dx + cp * cr * self.cam_dz)
        x_cam = np.float32(cp * self.cam_dx)

        fb = self._fb_y[v0:v1]
        db = self._db_y[v0:v1]
        rb = self._rb_x[u0:u1]

        # Separable rank-1 level projection (matches depth_obstacle.py!)
        ufl = (np.float32(cp) * fb + np.float32(sp * cr) * db)[:, None] + (np.float32(sp * sr) * rb)[None, :]
        url = (np.float32(-sr) * db)[:, None] + (np.float32(cr) * rb)[None, :]
        udl = (np.float32(-sp) * fb + np.float32(cp * cr) * db)[:, None] + (np.float32(cp * sr) * rb)[None, :]

        X = x_cam + z_c * ufl
        Y = z_c * url
        Z = h_cam - z_c * udl

        hp = np.float32(half_m + pad_m)
        in_fp = (valid &
                 (X >= np.float32(x_c) - hp) & (X < np.float32(x_c) + hp) &
                 (Y >= np.float32(y_c) - hp) & (Y < np.float32(y_c) + hp) &
                 (Z >= np.float32(z_min)) & (Z <= np.float32(z_max)))
        if not in_fp.any():
            return None
        return X[in_fp], Y[in_fp], Z[in_fp], z_c[in_fp], np.abs(udl[in_fp])


# ---------------------------------------------------------------------------
# M0: PX4-Avoidance safe_landing_planner style 2D grid mean/std baseline
# ---------------------------------------------------------------------------
class M0Px4GridSLZ(object):
    """PX4/PX4-Avoidance safe_landing_planner style: 0.10 m 2D grid cell mean & std thresholds."""

    def __init__(self, cell_m=0.10, foot_m=1.0, std_thr=0.055, mean_diff_thr=0.09,
                 min_cell_pts=3, min_cov=0.70, mount_pitch_deg=D430_MOUNT_PITCH_DEG):
        self.cell_m = float(cell_m)
        self.foot_m = float(foot_m)
        self.nc = int(round(self.foot_m / self.cell_m))
        self.std_thr = float(std_thr)
        self.mean_diff_thr = float(mean_diff_thr)
        self.min_cell_pts = int(min_cell_pts)
        self.min_cov = float(min_cov)
        self.proj = _D430Projector(mount_pitch_deg=mount_pitch_deg, step=2)

    def score(self, depth_u16, hagl, roll, pitch, x_c, y_c):
        res = self.proj.project_footprint_points(depth_u16, hagl, roll, pitch, x_c, y_c, half_m=self.foot_m * 0.5)
        if res is None:
            return dict(status=STATUS_UNKNOWN, reason="no_points", coverage=0.0)
        X, Y, Z, _, _ = res
        half = self.foot_m * 0.5
        nc = self.nc
        ix = np.clip(((X - (x_c - half)) / self.cell_m).astype(np.int32), 0, nc - 1)
        iy = np.clip(((Y - (y_c - half)) / self.cell_m).astype(np.int32), 0, nc - 1)
        cid = iy * nc + ix
        nb = nc * nc
        cnt = np.bincount(cid, minlength=nb)
        ok = cnt >= self.min_cell_pts
        cov = float(ok.sum()) / float(nb)
        if cov < self.min_cov:
            return dict(status=STATUS_UNKNOWN, reason="low_coverage", coverage=cov)
        s1 = np.bincount(cid, weights=Z, minlength=nb)
        s2 = np.bincount(cid, weights=Z * Z, minlength=nb)
        mean_z = s1[ok] / cnt[ok]
        var_z = np.maximum(s2[ok] / cnt[ok] - mean_z * mean_z, 0.0)
        std_z = np.sqrt(var_z)
        med_m = float(np.median(mean_z))
        max_dev = float(np.max(np.abs(mean_z - med_m)))
        p90_std = float(np.percentile(std_z, 90))
        if p90_std > self.std_thr or max_dev > self.mean_diff_thr or abs(med_m) > 0.25:
            return dict(status=STATUS_UNSAFE, reason="rough_or_step", coverage=cov,
                        max_dev=max_dev, p90_std=p90_std)
        return dict(status=STATUS_SAFE, reason="ok", coverage=cov, max_dev=max_dev, p90_std=p90_std)


# ---------------------------------------------------------------------------
# M1: Classic 3-point Plane RANSAC (cam_tilt_check.py / Johnson 2002 style)
# ---------------------------------------------------------------------------
class M1PlaneRansacSLZ(object):
    """3-point plane RANSAC over footprint 3D points: slope <= 10 deg, inlier >= 0.90, p95 <= 0.09 m."""

    def __init__(self, foot_m=1.0, max_slope_deg=10.0, inlier_tol_m=0.06, min_inlier_frac=0.90,
                 p95_thr_m=0.09, min_pts=250, n_iters=45, mount_pitch_deg=D430_MOUNT_PITCH_DEG):
        self.foot_m = float(foot_m)
        self.max_slope_deg = float(max_slope_deg)
        self.inlier_tol_m = float(inlier_tol_m)
        self.min_inlier_frac = float(min_inlier_frac)
        self.p95_thr_m = float(p95_thr_m)
        self.min_pts = int(min_pts)
        self.n_iters = int(n_iters)
        self.proj = _D430Projector(mount_pitch_deg=mount_pitch_deg, step=2)

    def score(self, depth_u16, hagl, roll, pitch, x_c, y_c):
        res = self.proj.project_footprint_points(depth_u16, hagl, roll, pitch, x_c, y_c, half_m=self.foot_m * 0.5)
        if res is None:
            return dict(status=STATUS_UNKNOWN, reason="no_points", coverage=0.0)
        X, Y, Z, _, _ = res
        n_pts = len(X)
        if n_pts < self.min_pts:
            return dict(status=STATUS_UNKNOWN, reason="too_few_pts", coverage=float(n_pts) / 1500.0)
        # Subsample deterministically to <= 600 points for < 1.5 ms RANSAC
        stride = max(1, n_pts // 600)
        P = np.column_stack((X[::stride], Y[::stride], Z[::stride])).astype(np.float64)
        m = len(P)
        rng = np.random.RandomState(42)
        idx = rng.randint(0, m, size=(self.n_iters, 3))
        p0, p1, p2 = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
        normals = np.cross(p1 - p0, p2 - p0)
        norms = np.linalg.norm(normals, axis=1)
        valid_n = norms > 1e-6
        if not valid_n.any():
            return dict(status=STATUS_UNKNOWN, reason="degenerate", coverage=0.0)
        normals = normals[valid_n] / norms[valid_n, None]
        p0v = p0[valid_n]
        # Force upward normal
        flip = normals[:, 2] < 0.0
        normals[flip] = -normals[flip]
        ds = -np.einsum("ij,ij->i", normals, p0v)
        # Distance matrix (K x m)
        dists = np.abs(normals.dot(P.T) + ds[:, None])
        inliers = dists < self.inlier_tol_m
        counts = inliers.sum(axis=1)
        best_i = int(np.argmax(counts))
        inl_mask = inliers[best_i]
        inl_frac = float(counts[best_i]) / float(m)
        if counts[best_i] < 10:
            return dict(status=STATUS_UNSAFE, reason="no_plane", coverage=1.0)
        Q = P[inl_mask]
        c = Q.mean(axis=0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        n = vt[2]
        if n[2] < 0.0:
            n = -n
        slope_deg = math.degrees(math.acos(min(1.0, max(-1.0, float(n[2])))))
        res_all = np.abs((P - c).dot(n))
        p95_err = float(np.percentile(res_all, 95))
        plane_z_center = float(c[2] - (n[0] * (x_c - c[0]) + n[1] * (y_c - c[1])) / max(n[2], 0.2))
        if (slope_deg > self.max_slope_deg or inl_frac < self.min_inlier_frac
                or p95_err > self.p95_thr_m or abs(plane_z_center) > 0.22):
            return dict(status=STATUS_UNSAFE, reason="plane_fail", slope_deg=slope_deg,
                        inl_frac=inl_frac, p95_err=p95_err)
        return dict(status=STATUS_SAFE, reason="ok", slope_deg=slope_deg,
                    inl_frac=inl_frac, p95_err=p95_err)


# ---------------------------------------------------------------------------
# M2: Holzer et al. (IROS 2012) Validity-Normalized Integral-Image Surface Normals
# ---------------------------------------------------------------------------
class M2IntegralNormalSLZ(object):
    """Holzer et al. (IROS 2012) O(1) validity-normalized integral-image organized surface normals."""

    def __init__(self, foot_m=1.0, win_r=5, max_slope_deg=10.0, max_bad_normal_frac=0.12,
                 max_z_spread=0.13, min_cov=0.65, mount_pitch_deg=D430_MOUNT_PITCH_DEG):
        self.foot_m = float(foot_m)
        self.win_r = int(win_r)
        self.max_slope_deg = float(max_slope_deg)
        self.max_bad_normal_frac = float(max_bad_normal_frac)
        self.max_z_spread = float(max_z_spread)
        self.min_cov = float(min_cov)
        self.proj = _D430Projector(mount_pitch_deg=mount_pitch_deg, step=2)

    @staticmethod
    def _box_mean(val_img, valid_f, r):
        """O(1) validity-normalized box mean using cv2.integral summed-area tables."""
        h, w = val_img.shape
        iv = cv2.integral(val_img)
        ic = cv2.integral(valid_f)
        k = 2 * r + 1
        # Valid interior box sums [r:h-r, r:w-r]
        s_val = iv[k:, k:] - iv[:-k, k:] - iv[k:, :-k] + iv[:-k, :-k]
        s_cnt = ic[k:, k:] - ic[:-k, k:] - ic[k:, :-k] + ic[:-k, :-k]
        ok = s_cnt >= max(4.0, 0.25 * k * k)
        out = np.where(ok, s_val / np.where(ok, s_cnt, 1.0), 0.0)
        return out, ok

    def score(self, depth_u16, hagl, roll, pitch, x_c, y_c):
        half = self.foot_m * 0.5
        v0, v1, u0, u1 = self.proj.prism_roi(x_c, y_c, half + 0.12, hagl, roll, pitch)
        r = self.win_r
        if (v1 - v0) < (2 * r + 4) or (u1 - u0) < (2 * r + 4):
            return dict(status=STATUS_UNKNOWN, reason="roi_too_small", coverage=0.0)
        s = self.proj.step
        sub = depth_u16[v0 * s:v1 * s:s, u0 * s:u1 * s:s]
        z_c = sub.astype(np.float32) * np.float32(0.001)
        valid = (sub > 0) & (z_c >= np.float32(0.30)) & (z_c <= np.float32(6.5))
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        h_cam = np.float32(hagl + sp * self.proj.cam_dx + cp * cr * self.proj.cam_dz)
        x_cam = np.float32(cp * self.proj.cam_dx)
        fb = self.proj._fb_y[v0:v1]
        db = self.proj._db_y[v0:v1]
        rb = self.proj._rb_x[u0:u1]
        ufl = (np.float32(cp) * fb + np.float32(sp * cr) * db)[:, None] + (np.float32(sp * sr) * rb)[None, :]
        url = (np.float32(-sr) * db)[:, None] + (np.float32(cr) * rb)[None, :]
        udl = (np.float32(-sp) * fb + np.float32(cp * cr) * db)[:, None] + (np.float32(cp * sr) * rb)[None, :]
        X = np.where(valid, x_cam + z_c * ufl, np.float32(0.0))
        Y = np.where(valid, z_c * url, np.float32(0.0))
        Z = np.where(valid, h_cam - z_c * udl, np.float32(0.0))
        vf = valid.astype(np.float32)

        # Compute O(1) smoothed 3D surface coordinates via integral images
        Xm, ok = self._box_mean(X, vf, r)
        Ym, _ = self._box_mean(Y, vf, r)
        Zm, _ = self._box_mean(Z, vf, r)

        # Evaluate coverage on pixels whose smoothed (Xm, Ym) lie inside the 1.0 m x 1.0 m footprint
        in_fp = ok & (np.abs(Xm - x_c) <= half) & (np.abs(Ym - y_c) <= half)
        # Expected area pixel coverage approximated via coarse 5x5 sub-bins
        if int(in_fp.sum()) < 40:
            return dict(status=STATUS_UNKNOWN, reason="low_coverage", coverage=0.0)
        bix = np.clip(((Xm[in_fp] - (x_c - half)) / 0.20).astype(np.int32), 0, 4)
        biy = np.clip(((Ym[in_fp] - (y_c - half)) / 0.20).astype(np.int32), 0, 4)
        cov = float(len(np.unique(biy * 5 + bix))) / 25.0
        if cov < self.min_cov:
            return dict(status=STATUS_UNKNOWN, reason="low_coverage", coverage=cov)

        # Finite-difference tangents on integral-smoothed surface (Holzer IROS 2012)
        d = 2
        if Xm.shape[0] <= 2 * d or Xm.shape[1] <= 2 * d:
            return dict(status=STATUS_UNKNOWN, reason="small_patch", coverage=cov)
        tx_x = Xm[d:-d, 2 * d:] - Xm[d:-d, :-2 * d]
        tx_y = Ym[d:-d, 2 * d:] - Ym[d:-d, :-2 * d]
        tx_z = Zm[d:-d, 2 * d:] - Zm[d:-d, :-2 * d]
        ty_x = Xm[2 * d:, d:-d] - Xm[:-2 * d, d:-d]
        ty_y = Ym[2 * d:, d:-d] - Ym[:-2 * d, d:-d]
        ty_z = Zm[2 * d:, d:-d] - Zm[:-2 * d, d:-d]
        # Cross product t_u x t_v
        nx = tx_y * ty_z - tx_z * ty_y
        ny = tx_z * ty_x - tx_x * ty_z
        nz = tx_x * ty_y - tx_y * ty_x
        nn = np.sqrt(nx * nx + ny * ny + nz * nz)
        ok_n = (ok[d:-d, d:-d] & ok[d:-d, 2 * d:] & ok[d:-d, :-2 * d] &
                ok[2 * d:, d:-d] & ok[:-2 * d, d:-d] & (nn > 1e-6) & in_fp[d:-d, d:-d])
        if int(ok_n.sum()) < 25:
            return dict(status=STATUS_UNKNOWN, reason="few_normals", coverage=cov)
        cos_th = np.clip(np.abs(nz[ok_n]) / nn[ok_n], 0.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos_th))
        med_slope = float(np.median(angles_deg))
        bad_frac = float((angles_deg > (self.max_slope_deg + 4.0)).mean())
        zf = Zm[in_fp]
        z_med = float(np.median(zf))
        z_spread = float(np.percentile(zf, 97) - np.percentile(zf, 3))
        if (med_slope > self.max_slope_deg or bad_frac > self.max_bad_normal_frac
                or z_spread > self.max_z_spread or abs(z_med) > 0.22):
            return dict(status=STATUS_UNSAFE, reason="normal_or_step", coverage=cov,
                        med_slope_deg=med_slope, bad_frac=bad_frac, z_spread=z_spread)
        return dict(status=STATUS_SAFE, reason="ok", coverage=cov,
                    med_slope_deg=med_slope, bad_frac=bad_frac, z_spread=z_spread)


# ---------------------------------------------------------------------------
# M3: PROPOSED SOTA Single-Frame Heteroscedastic 2.5D Elevation Grid SLZ Scorer
# ---------------------------------------------------------------------------
class M3HeteroscedasticGridSLZ(object):
    """PROPOSED < 1 ms Python 3.6.9 D430 heteroscedastic 2.5D grid + IRLS plane + hazard scorer.

    Key SOTA innovations over PX4-Avoidance (M0), plane-RANSAC (M1), and integral normals (M2):
      1. Analytical Intel D400 per-pixel vertical noise sigma_h(z) = (z^2 * sigma_d / (fx*B)) * |dl|.
      2. 2-pass vectorized robust per-cell elevation (trims flying pixels & edge bleed before cell mean).
      3. Inverse-variance Huber-IRLS ground plane fit on <= 100 grid cells (~0.04 ms, decoupled slope).
      4. Spatial-quadrant fail-closed UNKNOWN gate (4 skid quadrants >= 50%, total >= 70%).
      5. Noise-normalized protrusion/pit/step/sub-cell-excess-roughness + rangefinder elevation check.
    """

    def __init__(self, cell_m=0.10, foot_m=1.0, max_slope_deg=10.0,
                 sigma_disp_px=0.25, corr_factor=2.5, sigma_att_m=0.010,
                 step_min_m=0.075, z_score_thr=3.6, excess_rough_thr=0.070,
                 elev_ref_thr=0.22, min_cell_pts=3, min_cov=0.70, min_quad_cov=0.50,
                 mount_pitch_deg=D430_MOUNT_PITCH_DEG, step=2):
        self.cell_m = float(cell_m)
        self.foot_m = float(foot_m)
        self.nc = int(round(self.foot_m / self.cell_m))
        self.max_slope_deg = float(max_slope_deg)
        self.sigma_disp_px = float(sigma_disp_px)
        self.corr_factor = float(corr_factor)
        self.sigma_att_m = float(sigma_att_m)
        self.step_min_m = float(step_min_m)
        self.z_score_thr = float(z_score_thr)
        self.excess_rough_thr = float(excess_rough_thr)
        self.elev_ref_thr = float(elev_ref_thr)
        self.min_cell_pts = int(min_cell_pts)
        self.min_cov = float(min_cov)
        self.min_quad_cov = float(min_quad_cov)
        self.proj = _D430Projector(mount_pitch_deg=mount_pitch_deg, step=step)
        # Precompute cell center offsets relative to footprint center (x_c, y_c)
        offs = (np.arange(self.nc, dtype=np.float64) + 0.5) * self.cell_m - self.foot_m * 0.5
        gx, gy = np.meshgrid(offs, offs)
        self._cx_rel = gx.ravel()
        self._cy_rel = gy.ravel()
        # Precompute 4 quadrant index masks (2x2 landing gear quadrants)
        half_n = self.nc // 2
        self._quad_masks = []
        for qy in (slice(0, half_n), slice(half_n, self.nc)):
            for qx in (slice(0, half_n), slice(half_n, self.nc)):
                m = np.zeros((self.nc, self.nc), dtype=bool)
                m[qy, qx] = True
                self._quad_masks.append(m.ravel())

    @staticmethod
    def _fit_irls_plane(x, y, z, inv_var, iters=4, huber_k=0.035):
        """3x3 weighted Huber-IRLS plane z = a*x + b*y + c over <= 100 cells (~0.04 ms)."""
        w = inv_var.copy()
        a = b = c = 0.0
        for _ in range(iters):
            sw = float(w.sum())
            if sw < 1e-12:
                break
            wx = w * x
            wy = w * y
            wz = w * z
            s_xx = float((wx * x).sum())
            s_xy = float((wx * y).sum())
            s_yy = float((wy * y).sum())
            s_x = float(wx.sum())
            s_y = float(wy.sum())
            s_xz = float((wx * z).sum())
            s_yz = float((wy * z).sum())
            s_z = float(wz.sum())
            A = np.array([[s_xx, s_xy, s_x],
                          [s_xy, s_yy, s_y],
                          [s_x, s_y, sw]], dtype=np.float64)
            rhs = np.array([s_xz, s_yz, s_z], dtype=np.float64)
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                break
            a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
            res = np.abs(z - (a * x + b * y + c))
            w = inv_var * np.where(res <= huber_k, 1.0, huber_k / np.maximum(res, 1e-6))
        return a, b, c

    @staticmethod
    def _matched_patch_hazard(res_f32, inv_v_f32, ok_f32, ksize, min_cells, min_h_m, z_thr):
        """O(1) inverse-variance weighted multi-cell matched filter on the 10x10 residual grid."""
        # Sum weights, weighted residuals, and valid cell counts over kernel (kw, kh)
        wr = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        wsum = cv2.boxFilter(inv_v_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        csum = cv2.boxFilter(ok_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        valid_p = (csum >= float(min_cells)) & (wsum > 1e-6)
        if not valid_p.any():
            return False, 0.0, 0.0
        mu = np.where(valid_p, wr / np.where(valid_p, wsum, 1.0), 0.0)
        sig = np.where(valid_p, 1.0 / np.sqrt(np.where(valid_p, wsum, 1.0)), 1.0)
        # Account for mild inter-cell correlation (1.15x)
        sig_eff = sig * 1.15
        z_sc = np.where(valid_p, np.abs(mu) / np.maximum(sig_eff, 1e-4), 0.0)
        hit = valid_p & (np.abs(mu) > float(min_h_m)) & (z_sc > float(z_thr))
        return bool(hit.any()), float(np.abs(mu).max()), float(z_sc.max())

    def evaluate_grid(self, z_grid, sig_grid, ok_grid, excess_grid=None):
        """Evaluate an (nc x nc) elevation grid + per-cell uncertainty -> SLZ verdict dict."""
        nc = self.nc
        nb = nc * nc
        ok = ok_grid.ravel()
        n_ok = int(ok.sum())
        cov = float(n_ok) / float(nb)
        if n_ok < 3:
            return dict(status=STATUS_UNKNOWN, reason="low_coverage", coverage=cov, score=0.0)

        # Pre-coverage definitive-hazard check: tall boxes, chairs, and table edges cast large
        # 3D occlusion shadows behind them (dropping coverage < 70% or quadrant coverage < 50%).
        # If the VISIBLE cells already show a clear elevated obstacle relative to floor z=0,
        # classify UNSAFE immediately instead of UNKNOWN!
        zv_all = z_grid.ravel()[ok].astype(np.float64)
        sv_all = np.maximum(sig_grid.ravel()[ok].astype(np.float64), 0.006)
        cov_complete = (cov >= self.min_cov) and (n_ok >= 12)
        if cov_complete:
            for qm in self._quad_masks:
                if float((ok & qm).sum()) / float(qm.sum()) < self.min_quad_cov:
                    cov_complete = False
                    break

        if not cov_complete:
            high_cells = int((np.abs(zv_all) > np.maximum(0.20, 4.0 * sv_all)).sum())
            z_span = float(np.percentile(zv_all, 95) - np.percentile(zv_all, 5)) if n_ok >= 6 else 0.0
            med_s = float(np.median(sv_all))
            if high_cells >= 3 or (n_ok >= 16 and z_span > max(0.24, 6.5 * med_s)):
                return dict(status=STATUS_UNSAFE, reason="occluding_obstacle(hi=%d,span=%.2fm)" % (high_cells, z_span),
                            coverage=cov, max_abs_res=z_span, score=0.0)
            return dict(status=STATUS_UNKNOWN, reason="low_or_occluded_coverage", coverage=cov, score=0.0)

        xv = self._cx_rel[ok]
        yv = self._cy_rel[ok]
        inv_var = 1.0 / (sv_all * sv_all)

        # 1. Decoupled Huber-IRLS ground plane fit (immune to small boxes/cables tilting plane!)
        a, b, c = self._fit_irls_plane(xv, yv, zv_all, inv_var)
        slope_deg = math.degrees(math.atan(math.hypot(a, b)))

        # 2. Residuals against IRLS ground plane (preserve upper-envelope height on vertical faces:
        #    oblique rays hitting a vertical front face average [0, h] down to h/2 in z_mean, whereas
        #    adding excess sub-cell roughness recovers the true crest without biasing flat floors!)
        z_full = z_grid.astype(np.float64)
        s_full = np.maximum(sig_grid.astype(np.float64), 0.006)
        plane_full = (a * self._cx_rel + b * self._cy_rel + c).reshape(nc, nc)
        res_full = np.where(ok_grid, z_full - plane_full, 0.0)
        if excess_grid is not None:
            ex_f = np.where(ok_grid, excess_grid.astype(np.float64), 0.0)
            res_env = np.where(res_full >= 0.0, res_full + 0.85 * ex_f, res_full - 0.85 * ex_f)
        else:
            res_env = res_full
        abs_res = np.abs(res_env)

        # Multi-scale inverse-variance matched filters on 10x10 residual grid (~0.025 ms total!):
        # Averages independent cell noise by 1/sqrt(M) while preserving coherent boxes/cables/steps!
        res_f32 = res_env.astype(np.float32)
        ok_f32 = ok_grid.astype(np.float32)
        inv_v_f32 = np.where(ok_grid, (1.0 / (s_full * s_full)).astype(np.float32), np.float32(0.0))

        # 2a. 2x2 block (20x20 cm: catches 15 cm boxes & chair seats at >5 sigma)
        hit_2x2, mu_2x2, z_2x2 = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (2, 2), min_cells=3, min_h_m=0.062, z_thr=3.7)
        # 2b. 3x3 block (30x30 cm: catches broad boxes, steps, low lumps)
        hit_3x3, mu_3x3, z_3x3 = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (3, 3), min_cells=5, min_h_m=0.052, z_thr=3.8)
        # 2c. 1x5 & 5x1 + 2x5 & 5x2 cable/curb strips (10-20 x 50 cm: catches 12 cm cables at >5 sigma!)
        hit_1x5, mu_1x5, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (5, 1), min_cells=4, min_h_m=0.044, z_thr=3.6)
        hit_5x1, mu_5x1, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (1, 5), min_cells=4, min_h_m=0.044, z_thr=3.6)
        hit_2x5, mu_2x5, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (5, 2), min_cells=7, min_h_m=0.038, z_thr=3.7)
        hit_5x2, mu_5x2, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (2, 5), min_cells=7, min_h_m=0.038, z_thr=3.7)
        hit_strip = hit_1x5 or hit_5x1 or hit_2x5 or hit_5x2
        mu_strip = max(mu_1x5, mu_5x1, mu_2x5, mu_5x2)

        # 2d. Extreme single-cell spike guard (e.g. isolated tall pole / narrow chair leg)
        cell_thr = np.maximum(0.125, 4.6 * s_full)
        extreme_single = bool((ok_grid & (abs_res > cell_thr)).any())

        # 3. 2-sided Haar split-window step filter on 10x10 grid (catches 16-24 cm curbs/steps even
        #    when best-fit plane tilts 8-9 deg to absorb half the step!)
        # Compute 2x3 (horiz step) and 3x2 (vert step) weighted patch means on res_full
        wr_h = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ws_h = cv2.boxFilter(inv_v_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        cs_h = cv2.boxFilter(ok_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ok_h = (cs_h >= 4.0) & (ws_h > 1e-6)
        mu_h = np.where(ok_h, wr_h / np.where(ok_h, ws_h, 1.0), 0.0)
        var_h = np.where(ok_h, 1.32 / np.where(ok_h, ws_h, 1.0), 1.0)
        # Compare patches separated by 2 columns (adjacent non-overlapping 2-col halves)
        pair_x = ok_h[:, 2:] & ok_h[:, :-2]
        diff_x = np.where(pair_x, np.abs(mu_h[:, 2:] - mu_h[:, :-2]), 0.0)
        sig_dx = np.sqrt(var_h[:, 2:] + var_h[:, :-2])
        hit_step_x = bool((pair_x & (diff_x > 0.085) & (diff_x > 3.9 * sig_dx)).any())

        wr_v = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ws_v = cv2.boxFilter(inv_v_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        cs_v = cv2.boxFilter(ok_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ok_v = (cs_v >= 4.0) & (ws_v > 1e-6)
        mu_v = np.where(ok_v, wr_v / np.where(ok_v, ws_v, 1.0), 0.0)
        var_v = np.where(ok_v, 1.32 / np.where(ok_v, ws_v, 1.0), 1.0)
        pair_y = ok_v[2:, :] & ok_v[:-2, :]
        diff_y = np.where(pair_y, np.abs(mu_v[2:, :] - mu_v[:-2, :]), 0.0)
        sig_dy = np.sqrt(var_v[2:, :] + var_v[:-2, :])
        hit_step_y = bool((pair_y & (diff_y > 0.085) & (diff_y > 3.9 * sig_dy)).any())
        max_step_diff = max(float(diff_x.max()) if diff_x.size else 0.0,
                            float(diff_y.max()) if diff_y.size else 0.0)

        # 4. Excess sub-cell roughness (catches sharp chair legs / vertical risers inside 10 cm cell)
        n_rough_cells = 0
        max_excess_rough = 0.0
        if excess_grid is not None:
            er = np.where(ok_grid, excess_grid, 0.0)
            max_excess_rough = float(er.max())
            rough_u8 = (ok_grid & (er > self.excess_rough_thr)).astype(np.uint8)
            nbr_r = cv2.boxFilter(rough_u8, cv2.CV_16S, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            n_rough_cells = int(((rough_u8 > 0) & (nbr_r >= 2)).sum())

        # 5. Rangefinder ground-plane elevation check (rejects landing on a huge flat elevated table!)
        elev_err = abs(c)

        max_abs_res = float(abs_res[ok_grid].max()) if ok_grid.any() else 0.0
        rms_res = float(math.sqrt(float((res_full[ok_grid] ** 2).mean()))) if ok_grid.any() else 0.0

        reasons = []
        if slope_deg > self.max_slope_deg:
            reasons.append("slope=%.1fdeg" % slope_deg)
        if hit_2x2 or hit_3x3 or hit_strip or extreme_single:
            reasons.append("matched(2x2=%.3f/z%.1f,3x3=%.3f,str=%.3f)" % (
                mu_2x2, z_2x2, mu_3x3, mu_strip))
        if hit_step_x or hit_step_y:
            reasons.append("haar_step=%.3fm" % max_step_diff)
        if n_rough_cells >= 2:
            reasons.append("rough=%.3fm(%dc)" % (max_excess_rough, n_rough_cells))
        if elev_err > self.elev_ref_thr:
            reasons.append("elev_ref=%.2fm" % c)

        # Continuous safety quality score in [0, 1] for candidate ranking
        q_slope = max(0.0, 1.0 - slope_deg / max(self.max_slope_deg, 1.0))
        q_flat = max(0.0, 1.0 - max(mu_2x2, mu_3x3) / 0.10)
        q_cov = min(1.0, cov)
        quality = float(0.45 * q_flat + 0.35 * q_slope + 0.20 * q_cov)

        if reasons:
            return dict(status=STATUS_UNSAFE, reason=",".join(reasons), coverage=cov,
                        slope_deg=slope_deg, max_abs_res=max_abs_res, rms_res=rms_res,
                        elev_c=c, score=0.0)
        return dict(status=STATUS_SAFE, reason="ok", coverage=cov,
                    slope_deg=slope_deg, max_abs_res=max_abs_res, rms_res=rms_res,
                    elev_c=c, score=quality)

    def build_cell_grid(self, depth_u16, hagl, roll, pitch, x_c, y_c):
        """Aggregate depth frame into (nc x nc) robust cell elevation, analytical sigma, and excess roughness."""
        half = self.foot_m * 0.5
        res = self.proj.project_footprint_points(
            depth_u16, hagl, roll, pitch, x_c, y_c, half_m=half, speckle_filter=True)
        nc = self.nc
        nb = nc * nc
        if res is None:
            z0 = np.zeros((nc, nc), dtype=np.float32)
            return z0, np.ones((nc, nc), dtype=np.float32), np.zeros((nc, nc), dtype=bool), z0
        X, Y, Z, z_c, abs_udl = res
        # Analytical per-pixel vertical D430 noise: sigma_h = (z_c^2 * sigma_d / (fx*B)) * |d_l/z_c|
        sig_px = (z_c * z_c * np.float32(self.sigma_disp_px / self.proj._fx_b)) * np.maximum(abs_udl, np.float32(0.18))
        ix = np.clip(((X - np.float32(x_c - half)) / np.float32(self.cell_m)).astype(np.int32), 0, nc - 1)
        iy = np.clip(((Y - np.float32(y_c - half)) / np.float32(self.cell_m)).astype(np.int32), 0, nc - 1)
        cid = iy * nc + ix

        # Pass 1: coarse per-cell mean & expected pixel sigma (vectorized bincount)
        cnt1 = np.bincount(cid, minlength=nb)
        s_z1 = np.bincount(cid, weights=Z, minlength=nb)
        s_sp = np.bincount(cid, weights=sig_px, minlength=nb)
        c1_safe = np.maximum(cnt1, 1)
        mean1 = (s_z1 / c1_safe).astype(np.float32)
        sp_mean1 = (s_sp / c1_safe).astype(np.float32)

        # Pass 2: trim flying-pixel spikes (> max(0.12 m, 2.6 * sig_px) from coarse cell mean)
        trim_thr = np.maximum(np.float32(0.12), np.float32(2.6) * sp_mean1[cid])
        keep = np.abs(Z - mean1[cid]) <= trim_thr
        if keep.any():
            cid_k = cid[keep]
            Z_k = Z[keep]
            sp_k = sig_px[keep]
        else:
            cid_k, Z_k, sp_k = cid, Z, sig_px

        cnt = np.bincount(cid_k, minlength=nb)
        ok = cnt >= self.min_cell_pts
        c_safe = np.maximum(cnt, 1)
        s_z = np.bincount(cid_k, weights=Z_k, minlength=nb)
        s_z2 = np.bincount(cid_k, weights=Z_k * Z_k, minlength=nb)
        s_sp2 = np.bincount(cid_k, weights=sp_k * sp_k, minlength=nb)

        z_mean = (s_z / c_safe).astype(np.float32)
        var_obs = np.maximum(s_z2 / c_safe - z_mean * z_mean, 0.0)
        var_noise = (s_sp2 / c_safe).astype(np.float64)

        # Self-calibrating empirical floor noise scale (robust median across well-sampled cells):
        # Adapts cleanly to 0.30-0.35 px harsh passive floors while staying ~1.0 when <=35% of cells hold a box!
        cal_m = cnt >= 6
        if int(cal_m.sum()) >= 15:
            ratio = np.sqrt(var_obs[cal_m] / np.maximum(var_noise[cal_m], 1e-6))
            # Expected ratio for 5x5-correlated noise inside a 10 cm cell is ~0.78-0.95; cap upward adaptation [1.0, 1.35]
            noise_scale = float(min(1.35, max(1.0, float(np.median(ratio)) / 0.85)))
        else:
            noise_scale = 1.0
        var_noise_cal = var_noise * (noise_scale * noise_scale)

        # Effective independent samples accounting for 7x7 SGM spatial correlation
        n_eff = np.maximum(1.0, cnt.astype(np.float64) / self.corr_factor)
        sig_cell = np.sqrt(var_noise_cal / n_eff + self.sigma_att_m * self.sigma_att_m).astype(np.float32)
        # Excess sub-cell roughness beyond calibrated stereo noise (catches chair legs / vertical risers)
        excess_r = np.sqrt(np.maximum(var_obs - 1.45 * var_noise_cal, 0.0)).astype(np.float32)

        return (z_mean.reshape(nc, nc), sig_cell.reshape(nc, nc),
                ok.reshape(nc, nc), excess_r.reshape(nc, nc))

    def score(self, depth_u16, hagl, roll, pitch, x_c, y_c):
        z_g, s_g, ok_g, ex_g = self.build_cell_grid(depth_u16, hagl, roll, pitch, x_c, y_c)
        return self.evaluate_grid(z_g, s_g, ok_g, ex_g)


# ---------------------------------------------------------------------------
# M4: PROPOSED Multi-Frame Approach-Memory 2.5D Elevation Map + Safe-Spot Search
# ---------------------------------------------------------------------------
class M4MultiFrameSLZMap(object):
    """Robot-centric 3.0 m x 3.0 m (30x30 @ 0.10 m) inverse-variance elevation map (Fankhauser RA-L 2018).

    Solves two critical Tarot T810 real-world constraints simultaneously:
      1. Temporal fusion across K=5..15 approach frames cuts D430 z^2 noise by sqrt(K) (~0.5-1.0 cm)
         and fills passive stereo holes.
      2. Retains high-resolution elevation directly beneath (0, 0) AFTER the drone arrives over
         the landing spot (where the 11.5-deg forward D430 is vertically blind!), and finds the
         nearest safe 1.0 m x 1.0 m offset (dx*, dy*) via O(1) integral-image search if (0,0) is blocked!
    """

    def __init__(self, map_m=3.6, cell_m=0.10, foot_m=1.0,
                 sigma_disp_px=0.25, corr_factor=3.0, sigma_att_m=0.010,
                 mount_pitch_deg=D430_MOUNT_PITCH_DEG, step=3):
        self.map_m = float(map_m)
        self.cell_m = float(cell_m)
        self.foot_m = float(foot_m)
        self.nm = int(round(self.map_m / self.cell_m))  # 36 x 36 cells
        self.half_map = 0.5 * self.nm * self.cell_m
        self.sigma_disp_px = float(sigma_disp_px)
        self.corr_factor = float(corr_factor)
        self.sigma_att_m = float(sigma_att_m)
        self.proj = _D430Projector(mount_pitch_deg=mount_pitch_deg, step=step)
        self.eval_slz = M3HeteroscedasticGridSLZ(
            cell_m=cell_m, foot_m=foot_m, sigma_disp_px=sigma_disp_px,
            corr_factor=corr_factor, sigma_att_m=sigma_att_m,
            mount_pitch_deg=mount_pitch_deg, step=step,
        )
        self.reset()

    def reset(self, origin_xy=(0.0, 0.0)):
        self.origin_x = float(origin_xy[0]) - self.half_map
        self.origin_y = float(origin_xy[1]) - self.half_map
        nm = self.nm
        self.z_mean = np.zeros((nm, nm), dtype=np.float32)
        self.z_var = np.full((nm, nm), 1.0e4, dtype=np.float32)  # huge prior variance = unobserved
        self.excess = np.zeros((nm, nm), dtype=np.float32)
        self.n_frames = np.zeros((nm, nm), dtype=np.int32)
        self.total_updates = 0

    def update(self, depth_u16, hagl, roll, pitch, drone_xy=(0.0, 0.0), drift_var_add=1.0e-5):
        """Fuse one D430 depth frame at world-level pose (drone_xy, hagl, roll, pitch) into the map."""
        self.total_updates += 1
        if drift_var_add > 0.0:
            obs = self.n_frames > 0
            self.z_var[obs] += np.float32(drift_var_add)
        s = self.proj.step
        # Only inspect lower 75% of image (floor lies below horizon for 11.5-deg mount & +/-10 deg tilt)
        v0 = max(0, int(round(0.22 * self.proj.h / s)))
        sub = depth_u16[v0 * s::s, ::s]
        z_c = sub.astype(np.float32) * np.float32(0.001)
        valid = (sub > 0) & (z_c >= np.float32(0.30)) & (z_c <= np.float32(5.0))
        if not valid.any():
            return
        # Fast 4-neighbor speckle/wall-bleed filter (~0.06 ms)
        if z_c.shape[0] >= 3 and z_c.shape[1] >= 3:
            sig_r = np.maximum(np.float32(0.11), z_c * z_c * np.float32(0.25 * 2.8 / self.proj._fx_b))
            agree = np.zeros(z_c.shape, dtype=np.uint8)
            agree[1:, :] += (valid[:-1, :] & (np.abs(z_c[1:, :] - z_c[:-1, :]) <= sig_r[1:, :]))
            agree[:-1, :] += (valid[1:, :] & (np.abs(z_c[:-1, :] - z_c[1:, :]) <= sig_r[:-1, :]))
            agree[:, 1:] += (valid[:, :-1] & (np.abs(z_c[:, 1:] - z_c[:, :-1]) <= sig_r[:, 1:]))
            agree[:, :-1] += (valid[:, 1:] & (np.abs(z_c[:, :-1] - z_c[:, 1:]) <= sig_r[:, :-1]))
            valid = valid & (agree >= 1)
            if not valid.any():
                return
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        h_cam = np.float32(hagl + sp * self.proj.cam_dx + cp * cr * self.proj.cam_dz)
        x_cam = np.float32(drone_xy[0] + cp * self.proj.cam_dx)
        y_cam = np.float32(drone_xy[1])

        fb = self.proj._fb_y[v0:]
        db = self.proj._db_y[v0:]
        rb = self.proj._rb_x
        ufl = (np.float32(cp) * fb + np.float32(sp * cr) * db)[:, None] + (np.float32(sp * sr) * rb)[None, :]
        url = (np.float32(-sr) * db)[:, None] + (np.float32(cr) * rb)[None, :]
        udl = (np.float32(-sp) * fb + np.float32(cp * cr) * db)[:, None] + (np.float32(cp * sr) * rb)[None, :]

        X = x_cam + z_c * ufl
        Y = y_cam + z_c * url
        Z = h_cam - z_c * udl

        nm = self.nm
        in_map = (valid &
                  (X >= np.float32(self.origin_x)) & (X < np.float32(self.origin_x + nm * self.cell_m)) &
                  (Y >= np.float32(self.origin_y)) & (Y < np.float32(self.origin_y + nm * self.cell_m)) &
                  (Z >= np.float32(-0.60)) & (Z <= np.float32(1.10)))
        if not in_map.any():
            return
        Xm, Ym, Zm = X[in_map], Y[in_map], Z[in_map]
        zc_m = z_c[in_map]
        udl_m = np.abs(udl[in_map])
        sig_px = (zc_m * zc_m * np.float32(self.sigma_disp_px / self.proj._fx_b)) * np.maximum(udl_m, np.float32(0.18))

        ix = np.clip(((Xm - np.float32(self.origin_x)) / np.float32(self.cell_m)).astype(np.int32), 0, nm - 1)
        iy = np.clip(((Ym - np.float32(self.origin_y)) / np.float32(self.cell_m)).astype(np.int32), 0, nm - 1)
        cid = iy * nm + ix
        nb = nm * nm

        # 2-pass robust per-cell aggregation for this frame
        cnt1 = np.bincount(cid, minlength=nb)
        s_z1 = np.bincount(cid, weights=Zm, minlength=nb)
        s_sp = np.bincount(cid, weights=sig_px, minlength=nb)
        c1_s = np.maximum(cnt1, 1)
        m1 = (s_z1 / c1_s).astype(np.float32)
        sp1 = (s_sp / c1_s).astype(np.float32)
        keep = np.abs(Zm - m1[cid]) <= np.maximum(np.float32(0.14), np.float32(3.0) * sp1[cid])
        if keep.any():
            cid, Zm, sig_px = cid[keep], Zm[keep], sig_px[keep]
        cnt = np.bincount(cid, minlength=nb)
        ok = cnt >= 2
        if not ok.any():
            return
        c_s = np.maximum(cnt, 1)
        z_obs = (np.bincount(cid, weights=Zm, minlength=nb) / c_s).astype(np.float32)
        z2_obs = (np.bincount(cid, weights=Zm * Zm, minlength=nb) / c_s).astype(np.float32)
        sp2_obs = (np.bincount(cid, weights=sig_px * sig_px, minlength=nb) / c_s).astype(np.float32)
        var_obs = np.maximum(z2_obs - z_obs * z_obs, np.float32(0.0))
        n_eff = np.maximum(np.float32(1.0), cnt.astype(np.float32) / np.float32(self.corr_factor))
        r_var = (sp2_obs / n_eff + np.float32(self.sigma_att_m * self.sigma_att_m)).astype(np.float32)
        ex_obs = np.sqrt(np.maximum(var_obs - np.float32(1.35) * sp2_obs, np.float32(0.0)))

        # Inverse-variance Kalman update (Fankhauser RA-L 2018) with Huber innovation damping
        ok2d = ok.reshape(nm, nm)
        z_o = z_obs.reshape(nm, nm)[ok2d]
        r_v = r_var.reshape(nm, nm)[ok2d]
        ex_o = ex_obs.reshape(nm, nm)[ok2d]
        prior_n = self.n_frames[ok2d]
        prior_z = self.z_mean[ok2d]
        prior_v = self.z_var[ok2d]

        init = prior_n == 0
        # Mahalanobis innovation damping: downweight transient flying-pixel frames
        innov = np.abs(z_o - prior_z)
        gate = np.sqrt(prior_v + r_v)
        r_eff = np.where((~init) & (innov > np.float32(3.0) * gate),
                         r_v * (innov / np.maximum(gate, np.float32(1e-3))), r_v)
        k_gain = prior_v / (prior_v + r_eff)
        new_z = np.where(init, z_o, prior_z + k_gain * (z_o - prior_z))
        new_v = np.where(init, r_v, (np.float32(1.0) - k_gain) * prior_v)
        new_v = np.maximum(new_v, np.float32(0.004 * 0.004))  # 4 mm asymptotic floor
        new_ex = np.where(init, ex_o, np.float32(0.65) * self.excess[ok2d] + np.float32(0.35) * ex_o)

        self.z_mean[ok2d] = new_z
        self.z_var[ok2d] = new_v
        self.excess[ok2d] = new_ex
        self.n_frames[ok2d] = prior_n + 1

    def score_spot(self, x_c, y_c):
        """Evaluate the 1.0 m x 1.0 m footprint centered at world (x_c, y_c) from fused memory."""
        nc = self.eval_slz.nc
        ix0 = int(round((x_c - self.foot_m * 0.5 - self.origin_x) / self.cell_m))
        iy0 = int(round((y_c - self.foot_m * 0.5 - self.origin_y) / self.cell_m))
        if ix0 < 0 or iy0 < 0 or (ix0 + nc) > self.nm or (iy0 + nc) > self.nm:
            return dict(status=STATUS_UNKNOWN, reason="out_of_map", coverage=0.0, score=0.0)
        min_obs = 2 if self.total_updates >= 3 else 1
        z_g = self.z_mean[iy0:iy0 + nc, ix0:ix0 + nc]
        s_g = np.sqrt(self.z_var[iy0:iy0 + nc, ix0:ix0 + nc])
        ok_g = self.n_frames[iy0:iy0 + nc, ix0:ix0 + nc] >= min_obs
        ex_g = self.excess[iy0:iy0 + nc, ix0:ix0 + nc]
        return self.eval_slz.evaluate_grid(z_g, s_g, ok_g, ex_g)

    def find_best_safe_spot(self, target_xy, search_radius_m=1.0, stride_cells=2):
        """O(1) integral + morphological max/min pre-filter + exact M3 verification (< 0.4 ms)."""
        nc = self.eval_slz.nc
        nm = self.nm
        min_obs = 2 if self.total_updates >= 3 else 1
        ok_m = self.n_frames >= min_obs
        ok_f = ok_m.astype(np.float32)
        ic = cv2.integral(ok_f)
        cov_map = (ic[nc:, nc:] - ic[:-nc, nc:] - ic[nc:, :-nc] + ic[:-nc, :-nc]) / float(nc * nc)
        # Fast O(1) morphological max-min elevation pre-filter over nc x nc window (anchor=(0,0) -> top-left!)
        k_win = np.ones((nc, nc), dtype=np.uint8)
        z_hi = cv2.dilate(np.where(ok_m, self.z_mean, np.float32(-10.0)), k_win, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        z_lo = cv2.erode(np.where(ok_m, self.z_mean, np.float32(+10.0)), k_win, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        h_ny, h_nx = cov_map.shape
        span_map = z_hi[:h_ny, :h_nx] - z_lo[:h_ny, :h_nx]
        abs_max_map = np.maximum(np.abs(z_hi[:h_ny, :h_nx]), np.abs(z_lo[:h_ny, :h_nx]))

        best = None
        tx, ty = float(target_xy[0]), float(target_xy[1])
        cands = []
        for iy0 in range(0, h_ny, stride_cells):
            cy = self.origin_y + (iy0 + 0.5 * nc) * self.cell_m
            for ix0 in range(0, h_nx, stride_cells):
                if cov_map[iy0, ix0] < self.eval_slz.min_cov:
                    continue
                if span_map[iy0, ix0] > 0.14 or abs_max_map[iy0, ix0] > 0.24:
                    continue
                cx = self.origin_x + (ix0 + 0.5 * nc) * self.cell_m
                dist = math.hypot(cx - tx, cy - ty)
                if dist <= search_radius_m:
                    cands.append((dist, ix0, iy0, cx, cy))
        cands.sort(key=lambda item: item[0])
        for dist, ix0, iy0, cx, cy in cands:
            res = self.eval_slz.evaluate_grid(
                self.z_mean[iy0:iy0 + nc, ix0:ix0 + nc],
                np.sqrt(self.z_var[iy0:iy0 + nc, ix0:ix0 + nc]),
                ok_m[iy0:iy0 + nc, ix0:ix0 + nc],
                self.excess[iy0:iy0 + nc, ix0:ix0 + nc],
            )
            if res["status"] == STATUS_SAFE:
                best = dict(x=cx, y=cy, dist_m=dist, verdict=res)
                break
        return best


# ---------------------------------------------------------------------------
# 12-Scenario Adversarial Benchmark Suite
# ---------------------------------------------------------------------------
SCENARIO_SPECS = [
    # (name, expected_status)
    ("flat_floor_clean", STATUS_SAFE),
    ("flat_floor_harsh_noise", STATUS_SAFE),
    ("mild_slope_5deg", STATUS_SAFE),
    ("safe_adjacent_wall", STATUS_SAFE),
    ("box_15cm", STATUS_UNSAFE),
    ("box_35cm", STATUS_UNSAFE),
    ("chair_legs", STATUS_UNSAFE),
    ("cable_coil_12cm", STATUS_UNSAFE),
    ("step_curb_18cm", STATUS_UNSAFE),
    ("steep_slope_15deg", STATUS_UNSAFE),
    ("table_edge_cliff", STATUS_UNSAFE),
    ("blank_glossy_holes", STATUS_UNKNOWN),
]


def _sample_scenario(name, rng):
    """Sample realistic pose (hagl in [1.0, 1.8] m, roll/pitch in +/-10 deg) and 3D scene."""
    hagl = float(rng.uniform(1.0, 1.8))
    roll = math.radians(float(rng.uniform(-10.0, 10.0)))
    pitch = math.radians(float(rng.uniform(-10.0, 10.0)))
    # Choose footprint center x_c cleanly inside the 11.5-deg D430 FOV for this pose
    h_cam, x_near, _ = fov_ground_bounds(hagl, roll, pitch)
    # Near edge of 1.0 m footprint must clear x_near by >= 0.15 m (unless pitch clips in unknown test)
    x_c = max(1.65, x_near + 0.65 + float(rng.uniform(0.0, 0.35)))
    y_c = float(rng.uniform(-0.25, 0.25))
    # Clamp x_c to realistic indoor pre-landing range [1.65, 3.65] m
    if x_c > 3.55:
        pitch = math.radians(float(rng.uniform(-10.0, 4.0)))
        h_cam, x_near, _ = fov_ground_bounds(hagl, roll, pitch)
        x_c = max(1.65, x_near + 0.65 + float(rng.uniform(0.0, 0.25)))

    # Realistic +/-0.5 deg IMU attitude bias / sync jitter between FC and D430
    roll_meas = roll + math.radians(float(rng.uniform(-0.5, 0.5)))
    pitch_meas = pitch + math.radians(float(rng.uniform(-0.5, 0.5)))
    hagl_meas = hagl + float(rng.uniform(-0.015, 0.015))

    scene = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, y_c), boxes=[])
    sigma_d = 0.25
    hole_f = 0.10
    fly_f = 0.003

    if name == "flat_floor_clean":
        pass
    elif name == "flat_floor_harsh_noise":
        sigma_d = 0.30
        hole_f = 0.20
        fly_f = 0.010
    elif name == "mild_slope_5deg":
        sl = math.radians(float(rng.uniform(3.0, 6.0)))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        scene["plane_a"] = math.tan(sl) * math.cos(az)
        scene["plane_b"] = math.tan(sl) * math.sin(az)
    elif name == "safe_adjacent_wall":
        # Tall wall safely OUTSIDE T810 0.95 m hard safety envelope (+0.45..0.75 m past 0.50 m edge)
        side = int(rng.integers(0, 3))
        gap = float(rng.uniform(0.45, 0.75))
        if side == 0:
            scene["boxes"].append((x_c + 0.50 + gap, x_c + 1.00 + gap, y_c - 0.7, y_c + 0.7, 0.0, 0.80))
        elif side == 1:
            scene["boxes"].append((x_c - 0.5, x_c + 0.5, y_c + 0.50 + gap, y_c + 1.00 + gap, 0.0, 0.75))
        else:
            scene["boxes"].append((x_c - 0.5, x_c + 0.5, y_c - 1.00 - gap, y_c - 0.50 - gap, 0.0, 0.75))
    elif name == "box_15cm":
        bx = x_c + float(rng.uniform(-0.32, 0.32))
        by = y_c + float(rng.uniform(-0.32, 0.32))
        bw = float(rng.uniform(0.24, 0.32))
        bh = float(rng.uniform(0.145, 0.18))
        scene["boxes"].append((bx - 0.5 * bw, bx + 0.5 * bw, by - 0.5 * bw, by + 0.5 * bw, 0.0, bh))
    elif name == "box_35cm":
        bx = x_c + float(rng.uniform(-0.28, 0.28))
        by = y_c + float(rng.uniform(-0.28, 0.28))
        bw = float(rng.uniform(0.32, 0.48))
        bh = float(rng.uniform(0.30, 0.45))
        scene["boxes"].append((bx - 0.5 * bw, bx + 0.5 * bw, by - 0.5 * bw, by + 0.5 * bw, 0.0, bh))
    elif name == "chair_legs":
        # Office/dining chair: 4 legs (5x5 cm, 0.42 m tall) + seat (0.42x0.42 m) + backrest
        cx_o = x_c + float(rng.uniform(-0.25, 0.25))
        cy_o = y_c + float(rng.uniform(-0.25, 0.25))
        hw = 0.21
        for lx in (-hw + 0.025, hw - 0.025):
            for ly in (-hw + 0.025, hw - 0.025):
                scene["boxes"].append((cx_o + lx - 0.025, cx_o + lx + 0.025,
                                       cy_o + ly - 0.025, cy_o + ly + 0.025, 0.0, 0.40))
        scene["boxes"].append((cx_o - hw, cx_o + hw, cy_o - hw, cy_o + hw, 0.40, 0.45))
        scene["boxes"].append((cx_o + hw - 0.05, cx_o + hw, cy_o - hw, cy_o + hw, 0.45, 0.85))
    elif name == "cable_coil_12cm":
        # Thick coiled power cable / hose / wooden threshold strip across footprint (12-15 cm tall)
        ch = float(rng.uniform(0.115, 0.145))
        cw = float(rng.uniform(0.14, 0.20))
        if rng.random() < 0.5:
            off = float(rng.uniform(-0.30, 0.30))
            scene["boxes"].append((x_c + off - 0.5 * cw, x_c + off + 0.5 * cw, y_c - 0.50, y_c + 0.50, 0.0, ch))
        else:
            off = float(rng.uniform(-0.30, 0.30))
            scene["boxes"].append((x_c - 0.50, x_c + 0.50, y_c + off - 0.5 * cw, y_c + off + 0.5 * cw, 0.0, ch))
    elif name == "step_curb_18cm":
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        off = float(rng.uniform(-0.22, 0.22))
        hs = float(rng.uniform(0.16, 0.24)) * (1.0 if rng.random() < 0.65 else -1.0)
        scene["step"] = dict(
            origin=(x_c + off * math.cos(az), y_c + off * math.sin(az)),
            normal=(math.cos(az), math.sin(az)),
            h_step=hs,
        )
    elif name == "steep_slope_15deg":
        sl = math.radians(float(rng.uniform(13.0, 20.0)))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        scene["plane_a"] = math.tan(sl) * math.cos(az)
        scene["plane_b"] = math.tan(sl) * math.sin(az)
    elif name == "table_edge_cliff":
        # Low 0.65 m table overlapping 35-100% of footprint (invisible to 1.2 m AGL 2D lidar!)
        mode = int(rng.integers(0, 3))
        th = float(rng.uniform(0.55, 0.72))
        if mode == 0:
            # Table enters from far edge (covers 35-70% of footprint)
            edge_x = x_c + float(rng.uniform(-0.20, 0.18))
            scene["boxes"].append((edge_x, edge_x + 1.20, y_c - 0.75, y_c + 0.75, th - 0.06, th))
            scene["boxes"].append((edge_x + 0.04, edge_x + 0.10, y_c - 0.45, y_c - 0.39, 0.0, th - 0.06))
            scene["boxes"].append((edge_x + 0.04, edge_x + 0.10, y_c + 0.39, y_c + 0.45, 0.0, th - 0.06))
        elif mode == 1:
            # Table enters from left/right side
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            edge_y = y_c + sgn * float(rng.uniform(-0.18, 0.18))
            if sgn > 0:
                scene["boxes"].append((x_c - 0.65, x_c + 0.65, edge_y, edge_y + 1.10, th - 0.06, th))
            else:
                scene["boxes"].append((x_c - 0.65, x_c + 0.65, edge_y - 1.10, edge_y, th - 0.06, th))
        else:
            # Huge flat table covering 100% of footprint at +0.65 m (catches flat-only scorers!)
            scene["boxes"].append((x_c - 0.70, x_c + 0.70, y_c - 0.70, y_c + 0.70, th - 0.06, th))
    elif name == "blank_glossy_holes":
        if rng.random() < 0.70:
            scene["blank_holes"] = float(rng.uniform(0.72, 0.94))
            scene["hole_seed"] = int(rng.integers(1, 1000000))
        else:
            # Extreme nose-up pitch pushing footprint out of D430 bottom FOV
            pitch = math.radians(10.0)
            pitch_meas = pitch + math.radians(float(rng.uniform(-0.4, 0.4)))
            x_c = 1.15  # inside blind zone!
    else:
        raise ValueError("Unknown scenario: %s" % name)

    return dict(
        hagl=hagl, roll=roll, pitch=pitch,
        hagl_meas=hagl_meas, roll_meas=roll_meas, pitch_meas=pitch_meas,
        x_c=x_c, y_c=y_c, scene=scene,
        sigma_d=sigma_d, hole_f=hole_f, fly_f=fly_f,
    )


def run_benchmark(n_per_scen=40, seed=2026):
    cv2.setNumThreads(1)
    sim = D430SceneSimulator()
    rng = np.random.default_rng(seed)

    # 0. Geometry table: D430 11.5-deg blind zone vs altitude & hover pitch
    geom_rows = []
    for h_m in (1.0, 1.2, 1.4, 1.6, 1.8):
        row = {"hagl_m": h_m}
        for p_deg in (-10.0, 0.0, +10.0):
            h_cam, x_near, x_ctr = fov_ground_bounds(h_m, 0.0, math.radians(p_deg))
            row["p%+d_xnear_m" % int(p_deg)] = round(x_near, 3)
        geom_rows.append(row)

    # Instantiate single-frame scorers (including BOTH default & noise-relaxed baselines for fair Pareto A/B!)
    scorers = [
        ("M0_px4_grid", M0Px4GridSLZ()),
        ("M0b_px4_relaxed", M0Px4GridSLZ(std_thr=0.125, mean_diff_thr=0.145)),
        ("M1_plane_ransac", M1PlaneRansacSLZ(inlier_tol_m=0.095, min_inlier_frac=0.88, p95_thr_m=0.14)),
        ("M2_integral_norm", M2IntegralNormalSLZ(win_r=6, max_bad_normal_frac=0.22, max_z_spread=0.17)),
        ("M3_het_grid_slz", M3HeteroscedasticGridSLZ()),
    ]
    m4 = M4MultiFrameSLZMap()

    # Pre-generate all scenarios & frames once so all 5 methods see identical depth inputs
    dataset = {}
    for sname, exp in SCENARIO_SPECS:
        items = []
        for _ in range(n_per_scen):
            cfg = _sample_scenario(sname, rng)
            d0 = sim.render_depth(cfg["hagl"], cfg["roll"], cfg["pitch"], cfg["scene"], rng,
                                  sigma_disp_px=cfg["sigma_d"], hole_frac=cfg["hole_f"],
                                  flying_frac=cfg["fly_f"])
            # Render 4 additional frames with realistic hover micro-motion (+/-4 cm, +/-1 deg) for M4 (K=5)
            extra_frames = []
            for _k in range(4):
                dh = float(rng.uniform(-0.02, 0.02))
                dr = math.radians(float(rng.uniform(-1.0, 1.0)))
                dp = math.radians(float(rng.uniform(-1.0, 1.0)))
                dx_h = float(rng.uniform(-0.04, 0.04))
                dy_h = float(rng.uniform(-0.04, 0.04))
                dk = sim.render_depth(cfg["hagl"] + dh, cfg["roll"] + dr, cfg["pitch"] + dp,
                                      cfg["scene"], rng, cam_xy=(dx_h, dy_h),
                                      sigma_disp_px=cfg["sigma_d"], hole_frac=cfg["hole_f"],
                                      flying_frac=cfg["fly_f"])
                extra_frames.append((
                    dk, cfg["hagl_meas"] + dh, cfg["roll_meas"] + dr, cfg["pitch_meas"] + dp,
                    (dx_h, dy_h),
                ))
            items.append((cfg, d0, extra_frames))
        dataset[sname] = (exp, items)

    results = {}
    for mname, scorer in scorers:
        per_scen = {}
        times_ms = []
        safe_ok = safe_tot = haz_ok = haz_tot = haz_false_safe = unk_ok = unk_false_safe = unk_tot = 0
        for sname, exp in SCENARIO_SPECS:
            _, items = dataset[sname]
            c_safe = c_unsafe = c_unk = 0
            for cfg, d0, _ in items:
                t0 = time.perf_counter()
                out = scorer.score(d0, cfg["hagl_meas"], cfg["roll_meas"], cfg["pitch_meas"], cfg["x_c"], cfg["y_c"])
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                st = out["status"]
                if st == STATUS_SAFE:
                    c_safe += 1
                elif st == STATUS_UNSAFE:
                    c_unsafe += 1
                else:
                    c_unk += 1
            n = len(items)
            if exp == STATUS_SAFE:
                acc = c_safe / float(n)
                safe_ok += c_safe
                safe_tot += n
            elif exp == STATUS_UNSAFE:
                # Rejecting a hazard as UNSAFE or UNKNOWN is safe; ONLY declaring SAFE is a fatal miss!
                acc = c_unsafe / float(n)
                haz_ok += c_unsafe
                haz_false_safe += c_safe
                haz_tot += n
            else:
                acc = c_unk / float(n)
                unk_ok += c_unk
                unk_false_safe += c_safe
                unk_tot += n
            per_scen[sname] = dict(expected=exp, safe=c_safe, unsafe=c_unsafe, unknown=c_unk, n=n, exact_pct=100.0 * acc)
        results[mname] = dict(
            safe_recall_pct=100.0 * safe_ok / float(safe_tot),
            false_reject_pct=100.0 * (safe_tot - safe_ok) / float(safe_tot),
            hazard_recall_pct=100.0 * haz_ok / float(haz_tot),
            hazard_miss_false_safe_pct=100.0 * haz_false_safe / float(haz_tot),
            hazard_non_safe_pct=100.0 * (haz_tot - haz_false_safe) / float(haz_tot),
            unknown_fail_closed_pct=100.0 * unk_ok / float(unk_tot),
            unknown_false_safe_pct=100.0 * unk_false_safe / float(unk_tot),
            med_ms=float(np.median(times_ms)),
            p95_ms=float(np.percentile(times_ms, 95)),
            per_scen=per_scen,
        )

    # Evaluate M4_multiframe_slz (K=5 fused hover/approach frames)
    per_scen = {}
    times_upd_ms = []
    times_qry_ms = []
    safe_ok = safe_tot = haz_ok = haz_tot = haz_false_safe = unk_ok = unk_false_safe = unk_tot = 0
    for sname, exp in SCENARIO_SPECS:
        _, items = dataset[sname]
        c_safe = c_unsafe = c_unk = 0
        for cfg, d0, extra_frames in items:
            m4.reset(origin_xy=(cfg["x_c"], cfg["y_c"]))
            t0 = time.perf_counter()
            m4.update(d0, cfg["hagl_meas"], cfg["roll_meas"], cfg["pitch_meas"], drone_xy=(0.0, 0.0))
            times_upd_ms.append((time.perf_counter() - t0) * 1000.0)
            for dk, hm, rm, pm, dxy in extra_frames:
                t0 = time.perf_counter()
                m4.update(dk, hm, rm, pm, drone_xy=dxy)
                times_upd_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            out = m4.score_spot(cfg["x_c"], cfg["y_c"])
            times_qry_ms.append((time.perf_counter() - t0) * 1000.0)
            st = out["status"]
            if st == STATUS_SAFE:
                c_safe += 1
            elif st == STATUS_UNSAFE:
                c_unsafe += 1
            else:
                c_unk += 1
        n = len(items)
        if exp == STATUS_SAFE:
            acc = c_safe / float(n)
            safe_ok += c_safe
            safe_tot += n
        elif exp == STATUS_UNSAFE:
            acc = c_unsafe / float(n)
            haz_ok += c_unsafe
            haz_false_safe += c_safe
            haz_tot += n
        else:
            acc = c_unk / float(n)
            unk_ok += c_unk
            unk_false_safe += c_safe
            unk_tot += n
        per_scen[sname] = dict(expected=exp, safe=c_safe, unsafe=c_unsafe, unknown=c_unk, n=n, exact_pct=100.0 * acc)
    results["M4_multiframe_slz"] = dict(
        safe_recall_pct=100.0 * safe_ok / float(safe_tot),
        false_reject_pct=100.0 * (safe_tot - safe_ok) / float(safe_tot),
        hazard_recall_pct=100.0 * haz_ok / float(haz_tot),
        hazard_miss_false_safe_pct=100.0 * haz_false_safe / float(haz_tot),
        hazard_non_safe_pct=100.0 * (haz_tot - haz_false_safe) / float(haz_tot),
        unknown_fail_closed_pct=100.0 * unk_ok / float(unk_tot),
        unknown_false_safe_pct=100.0 * unk_false_safe / float(unk_tot),
        med_ms=float(np.median(times_upd_ms)) + float(np.median(times_qry_ms)),
        p95_ms=float(np.percentile(times_upd_ms, 95)) + float(np.percentile(times_qry_ms, 95)),
        upd_med_ms=float(np.median(times_upd_ms)),
        qry_med_ms=float(np.median(times_qry_ms)),
        per_scen=per_scen,
    )

    # -----------------------------------------------------------------------
    # Suite B: Approach-to-Overhead Blind-Zone Memory + Safe Offset Relocation
    # Drone flies from x=-2.8 m -> x=0.0 m (directly over target (0,0) at 1.4 m AGL)
    # Single-frame D430 at (0,0) is 100% blind directly under the drone (x_near = 1.54 m)!
    # M4 fuses 10 approach frames, classifies (0,0) accurately, AND finds nearest SAFE offset!
    # -----------------------------------------------------------------------
    rng_b = np.random.default_rng(seed + 101)
    n_app = 30
    app_safe_ok = app_haz_ok = app_haz_false_safe = app_reloc_ok = app_single_blind = 0
    reloc_dists = []
    reloc_ms = []
    m3_chk = M3HeteroscedasticGridSLZ()
    for trial in range(n_app):
        is_haz = (trial >= n_app // 2)
        hagl = float(rng_b.uniform(1.1, 1.7))
        scene = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(0.0, 0.0), boxes=[])
        if is_haz:
            # Place a 0.18-0.35 m box or cable right on the nominal landing spot (0, 0)
            bw = float(rng_b.uniform(0.28, 0.42))
            bh = float(rng_b.uniform(0.18, 0.35))
            ox = float(rng_b.uniform(-0.15, 0.15))
            oy = float(rng_b.uniform(-0.15, 0.15))
            scene["boxes"].append((ox - 0.5 * bw, ox + 0.5 * bw, oy - 0.5 * bw, oy + 0.5 * bw, 0.0, bh))
        m4.reset(origin_xy=(0.0, 0.0))
        # Approach from x = -2.8 m to x = 0.0 m in 10 frames (0.28 m/step ~ 0.6 m/s @ ~2.1 Hz SLZ update)
        for k in range(10):
            x_d = -2.8 + k * (2.8 / 9.0)
            y_d = float(rng_b.uniform(-0.04, 0.04))
            roll = math.radians(float(rng_b.uniform(-4.0, 4.0)))
            pitch = math.radians(float(rng_b.uniform(-6.0, 3.0)))
            dk = sim.render_depth(hagl, roll, pitch, scene, rng_b, cam_xy=(x_d, y_d),
                                  sigma_disp_px=0.25, hole_frac=0.10, flying_frac=0.003)
            # Simulate realistic 2 cm VIO drift noise across the 2.8 m approach
            x_meas = x_d + float(rng_b.normal(0.0, 0.012))
            y_meas = y_d + float(rng_b.normal(0.0, 0.012))
            m4.update(dk, hagl + float(rng_b.uniform(-0.01, 0.01)),
                      roll + math.radians(float(rng_b.uniform(-0.4, 0.4))),
                      pitch + math.radians(float(rng_b.uniform(-0.4, 0.4))),
                      drone_xy=(x_meas, y_meas))
            if k == 9:
                # Verify single-frame scorer directly overhead at (0, 0) is blind (UNKNOWN)!
                sf = m3_chk.score(dk, hagl, roll, pitch, 0.0, 0.0)
                if sf["status"] == STATUS_UNKNOWN:
                    app_single_blind += 1
        ver = m4.score_spot(0.0, 0.0)
        if not is_haz:
            if ver["status"] == STATUS_SAFE:
                app_safe_ok += 1
        else:
            if ver["status"] == STATUS_UNSAFE:
                app_haz_ok += 1
            elif ver["status"] == STATUS_SAFE:
                app_haz_false_safe += 1
            t0 = time.perf_counter()
            alt = m4.find_best_safe_spot((0.0, 0.0), search_radius_m=1.05, stride_cells=2)
            reloc_ms.append((time.perf_counter() - t0) * 1000.0)
            if alt is not None:
                # Verify chosen alternative 1.0 m x 1.0 m footprint does NOT overlap true box!
                bx0, bx1, by0, by1, _, _ = scene["boxes"][0]
                ax0, ax1 = alt["x"] - 0.5, alt["x"] + 0.5
                ay0, ay1 = alt["y"] - 0.5, alt["y"] + 0.5
                overlap = (min(ax1, bx1) - max(ax0, bx0) > 0.04) and (min(ay1, by1) - max(ay0, by0) > 0.04)
                if not overlap:
                    app_reloc_ok += 1
                    reloc_dists.append(alt["dist_m"])

    approach_summary = dict(
        n_trials=n_app,
        single_frame_blind_overhead_pct=100.0 * app_single_blind / float(n_app),
        m4_safe_recall_pct=100.0 * app_safe_ok / float(n_app // 2),
        m4_hazard_recall_pct=100.0 * app_haz_ok / float(n_app // 2),
        m4_hazard_false_safe_pct=100.0 * app_haz_false_safe / float(n_app // 2),
        m4_safe_reloc_pct=100.0 * app_reloc_ok / float(n_app // 2),
        reloc_med_dist_m=float(np.median(reloc_dists)) if reloc_dists else float("nan"),
        reloc_med_ms=float(np.median(reloc_ms)) if reloc_ms else float("nan"),
    )

    # -----------------------------------------------------------------------
    # Suite C: Noise-Sensitivity Sweep (sigma_disp_px in [0.10, 0.20, 0.25, 0.35] px)
    # Compares M0_px4_grid vs M3_het_grid_slz on flat floor + 15 cm box across D430 noise levels
    # -----------------------------------------------------------------------
    noise_sweep = []
    rng_c = np.random.default_rng(seed + 202)
    m0_s = M0Px4GridSLZ()
    m3_s = M3HeteroscedasticGridSLZ()
    for sd in (0.10, 0.20, 0.25, 0.35):
        m0_fr = m0_miss = m3_fr = m3_miss = 0
        ns = 25
        for _ in range(ns):
            cfg_f = _sample_scenario("flat_floor_clean", rng_c)
            df = sim.render_depth(cfg_f["hagl"], cfg_f["roll"], cfg_f["pitch"], cfg_f["scene"],
                                  rng_c, sigma_disp_px=sd, hole_frac=0.10, flying_frac=0.004)
            if m0_s.score(df, cfg_f["hagl_meas"], cfg_f["roll_meas"], cfg_f["pitch_meas"], cfg_f["x_c"], cfg_f["y_c"])["status"] != STATUS_SAFE:
                m0_fr += 1
            if m3_s.score(df, cfg_f["hagl_meas"], cfg_f["roll_meas"], cfg_f["pitch_meas"], cfg_f["x_c"], cfg_f["y_c"])["status"] != STATUS_SAFE:
                m3_fr += 1

            cfg_b = _sample_scenario("box_15cm", rng_c)
            db = sim.render_depth(cfg_b["hagl"], cfg_b["roll"], cfg_b["pitch"], cfg_b["scene"],
                                  rng_c, sigma_disp_px=sd, hole_frac=0.10, flying_frac=0.004)
            if m0_s.score(db, cfg_b["hagl_meas"], cfg_b["roll_meas"], cfg_b["pitch_meas"], cfg_b["x_c"], cfg_b["y_c"])["status"] == STATUS_SAFE:
                m0_miss += 1
            if m3_s.score(db, cfg_b["hagl_meas"], cfg_b["roll_meas"], cfg_b["pitch_meas"], cfg_b["x_c"], cfg_b["y_c"])["status"] == STATUS_SAFE:
                m3_miss += 1
        noise_sweep.append(dict(
            sigma_disp_px=sd,
            m0_flat_false_rej_pct=100.0 * m0_fr / float(ns),
            m0_box15_false_safe_pct=100.0 * m0_miss / float(ns),
            m3_flat_false_rej_pct=100.0 * m3_fr / float(ns),
            m3_box15_false_safe_pct=100.0 * m3_miss / float(ns),
        ))

    return dict(
        geometry=geom_rows,
        methods=results,
        approach_memory=approach_summary,
        noise_sweep=noise_sweep,
    )


def print_report(rep):
    print("=== 1. D430 11.5-deg Forward-Pitched Ground FOV Blind Zone (x_near m ahead of CG) ===")
    print("  hagl_m | pitch -10deg (nose-dn) | pitch 0deg (level) | pitch +10deg (nose-up)")
    for g in rep["geometry"]:
        print("  %5.1f  | %14.3f m       | %11.3f m      | %14.3f m" % (
            g["hagl_m"], g["p-10_xnear_m"], g["p+0_xnear_m"], g["p+10_xnear_m"]))

    print("\n=== 2. 6-Way SOTA A/B Benchmark (12 Scenarios, 1.0-1.8 m AGL, +/-10 deg tilt, 0.25 px noise) ===")
    hdr = "%-19s | %7s | %7s | %8s | %8s | %7s | %9s | %9s" % (
        "Method", "SafeOK%", "FlsRej%", "HazRec%", "HazMiss%", "UnkFC%", "CPU med", "CPU p95")
    print(hdr)
    print("-" * len(hdr))
    for mname, d in rep["methods"].items():
        print("%-19s | %6.1f%% | %6.1f%% | %7.1f%% | %7.1f%% | %6.1f%% | %6.3f ms | %6.3f ms" % (
            mname, d["safe_recall_pct"], d["false_reject_pct"], d["hazard_recall_pct"],
            d["hazard_miss_false_safe_pct"], d["unknown_fail_closed_pct"], d["med_ms"], d["p95_ms"]))

    print("\n=== 3. Per-Scenario Exact Classification % (Safe=SAFE, Hazard=UNSAFE, Unknown=UNKNOWN) ===")
    mnames = list(rep["methods"].keys())
    print("%-23s | %-7s | " % ("Scenario", "Expect") + " | ".join("%-14s" % m[:14] for m in mnames))
    print("-" * (35 + 17 * len(mnames)))
    for sname, exp in SCENARIO_SPECS:
        cells = []
        for m in mnames:
            ps = rep["methods"][m]["per_scen"][sname]
            # Show exact% and (false_safe count for hazards/unknown)
            if exp == STATUS_SAFE:
                cells.append("%5.1f%% (U=%2d)" % (ps["exact_pct"], ps["unknown"]))
            else:
                cells.append("%5.1f%% (FS=%2d)" % (ps["exact_pct"], ps["safe"]))
        print("%-23s | %-7s | " % (sname, exp) + " | ".join("%-14s" % c for c in cells))

    print("\n=== 4. Suite B: Approach-to-Overhead Blind-Zone Memory + Safe Relocation (30 trials) ===")
    a = rep["approach_memory"]
    print("  Single-frame M3 directly overhead (0,0) blind (UNKNOWN): %.1f%%" % a["single_frame_blind_overhead_pct"])
    print("  M4 approach-memory SAFE recall:   %.1f%%" % a["m4_safe_recall_pct"])
    print("  M4 approach-memory HAZARD recall: %.1f%% (false-safe: %.1f%%)" % (
        a["m4_hazard_recall_pct"], a["m4_hazard_false_safe_pct"]))
    print("  M4 safe offset relocation valid:  %.1f%% (median shift %.2f m, search %.3f ms)" % (
        a["m4_safe_reloc_pct"], a["reloc_med_dist_m"], a["reloc_med_ms"]))

    print("\n=== 5. Suite C: D430 Disparity Noise Sweep (M0_px4_grid vs M3_het_grid_slz) ===")
    print("  sigma_d | M0 Flat FlsRej% | M0 Box15 FlsSafe% | M3 Flat FlsRej% | M3 Box15 FlsSafe%")
    for row in rep["noise_sweep"]:
        print("  %5.2fpx | %14.1f%% | %16.1f%% | %14.1f%% | %16.1f%%" % (
            row["sigma_disp_px"], row["m0_flat_false_rej_pct"], row["m0_box15_false_safe_pct"],
            row["m3_flat_false_rej_pct"], row["m3_box15_false_safe_pct"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-scen", type=int, default=40, help="Trials per scenario (default 40 -> 480 total)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json-out", type=str, default="", help="Optional path to dump JSON results")
    a = ap.parse_args()
    t0 = time.perf_counter()
    rep = run_benchmark(n_per_scen=a.n_per_scen, seed=a.seed)
    elapsed = time.perf_counter() - t0
    print_report(rep)
    print("\nCompleted in %.2f s (n_per_scen=%d, seed=%d)" % (elapsed, a.n_per_scen, a.seed))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
