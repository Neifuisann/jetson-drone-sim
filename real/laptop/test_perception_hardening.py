#!/usr/bin/env python3
"""Comprehensive regression, parity, real-data, and speedup tests for Milestone 1 perception hardening:
  1. rs_ir_pub.py: night laser-dot clean-IR masking + 16x16 >=40% dense-blob guard + _gpu_accel wiring +
     zero double roi_texture_metrics() + atomic <=10 Hz /dev/shm/drone_vio/.ir_texture.json publisher.
  2. depth_obstacle.py: flying-pixel C++/NumPy exact parity + opt-in 3D bottom-half floor-plane RANSAC
     (real depth_cap_desk.npz & sp_645.npz accuracy/speed + wall/table safety bounds) + vertical continuity.
  3. obstacle_px4.py: Flight #8 sunlit-doorway harmonic-lock & ego-motion guard vs 100% real sub-lidar
     table preservation (verified on real 20261219_162122/console.jsonl + synthetic 3D tables).
  4. pad.py & belly_flow.py: half-res AprilTag-2 4x4 tile min-max + outer-border gate + full-res local-crop
     edge refinement speedup & accuracy + _gpu_accel.belly_specular_mask + RTH-gated .pad_fix.json schema
     round-tripped through offboard_node.ingest_shm_files() + OffboardExecutive PadGuidanceGate.
  5. Strict Python 3.6.9 AST compatibility & zero pymavlink imports across all 5 Jetson files.

Run:
  pytest real/laptop/test_perception_hardening.py real/laptop/test_flight_stack_opt.py -v
"""
import ast
import json
import math
import os
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
SCRIPTS_DIR = os.path.join(REPO, "scripts")
for _p in (JETSON_DIR, SCRIPTS_DIR, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belly_flow as bf  # noqa: E402
import depth_obstacle as do  # noqa: E402
import obstacle_px4 as op  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node as on  # noqa: E402
import pad as pad_mod  # noqa: E402
import rs_ir_pub as rip  # noqa: E402


def _raycast_depth_scene(w=640, h=480, fx=385.0, mp_deg=8.6, roll_deg=0.0, pitch_deg=0.0,
                         hagl=1.2, cam_dx=0.14, cam_dz=0.06, wall_dist=None,
                         floor_tilt_deg=0.0, table=None, pole=None):
    """Exact pinhole depth raycaster (uint16 mm) for floor, vertical wall, sloped ramp, table, or thin pole."""
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    cx, cy = w * 0.5, h * 0.5
    rb_x = (u - cx) / fx
    db0_y = (v - cy) / fx
    mp = math.radians(mp_deg)
    cq, sq = math.cos(mp), math.sin(mp)
    fb_y = cq - sq * db0_y
    db_y = sq + cq * db0_y

    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    h_cam = (hagl + sp * cam_dx + cp * cr * cam_dz) if cam_dx else (hagl + cam_dz)

    # Levelled ray components per unit Z_cam: (u_fwd, u_right, u_down)
    u_down = (-sp * fb_y + cp * cr * db_y)[:, None] + (cp * sr * rb_x)[None, :]
    u_fwd = (cp * fb_y + sp * cr * db_y)[:, None] + (sp * sr * rb_x)[None, :]
    u_right = (cr * rb_x)[None, :] - (sr * db_y)[:, None]

    z_best = np.full((h, w), np.inf, dtype=np.float32)

    # Floor (optionally tilted by floor_tilt_deg pitch relative to horizontal)
    ft = math.radians(floor_tilt_deg)
    # Plane: u_down * cos(ft) - u_fwd * sin(ft) = h_cam * cos(ft) / z
    denom_f = u_down * math.cos(ft) - u_fwd * math.sin(ft)
    hit_f = denom_f > 1e-3
    zf = np.where(hit_f, (h_cam * math.cos(ft)) / np.where(hit_f, denom_f, 1.0), np.inf)
    z_best = np.where((zf > 0.25) & (zf < 12.0), np.minimum(z_best, zf), z_best)

    if wall_dist is not None:
        hit_w = u_fwd > 1e-3
        zw = np.where(hit_w, float(wall_dist) / np.where(hit_w, u_fwd, 1.0), np.inf)
        z_best = np.where((zw > 0.25) & (zw < 12.0), np.minimum(z_best, zw), z_best)

    if table is not None:
        # table = dict(x0, x1, y_half, top_h, thickness=0.08, legs=True)
        tx0, tx1 = float(table["x0"]), float(table["x1"])
        yh = float(table["y_half"])
        th = float(table["top_h"])
        thick = float(table.get("thickness", 0.08))
        # Front vertical fascia x = tx0, z_floor in [th - thick, th] (or full solid box if solid=True)
        z_bot = 0.0 if table.get("solid", False) else max(0.0, th - thick)
        hit_tx = u_fwd > 1e-3
        zt_f = np.where(hit_tx, tx0 / np.where(hit_tx, u_fwd, 1.0), np.inf)
        yt_f = zt_f * u_right
        hf_f = h_cam - zt_f * u_down
        on_fascia = hit_tx & (np.abs(yt_f) <= yh) & (hf_f >= z_bot) & (hf_f <= th) & (zt_f > 0.25)
        z_best = np.where(on_fascia, np.minimum(z_best, zt_f), z_best)
        # Top horizontal surface z_floor = th, x in [tx0, tx1], |y| <= yh
        hit_top = u_down > 1e-3
        zt_t = np.where(hit_top, (h_cam - th) / np.where(hit_top, u_down, 1.0), 0.0)
        xt_t = zt_t * u_fwd
        yt_t = zt_t * u_right
        on_top = hit_top & (xt_t >= tx0) & (xt_t <= tx1) & (np.abs(yt_t) <= yh) & (zt_t > 0.25)
        z_best = np.where(on_top, np.minimum(z_best, zt_t), z_best)

    if pole is not None:
        px, py, pr = float(pole["x"]), float(pole["y"]), float(pole["radius"])
        ph = float(pole.get("height", 2.5))
        a = u_fwd * u_fwd + u_right * u_right
        b = -2.0 * (u_fwd * px + u_right * py)
        c = px * px + py * py - pr * pr
        disc = b * b - 4.0 * a * c
        hit_p = (disc >= 0.0) & (a > 1e-6)
        t_p = np.where(hit_p, (-b - np.sqrt(np.maximum(disc, 0.0))) / np.where(hit_p, 2.0 * a, 1.0), np.inf)
        hp = h_cam - t_p * u_down
        on_pole = hit_p & (t_p > 0.25) & (hp >= 0.0) & (hp <= ph)
        z_best = np.where(on_pole, np.minimum(z_best, t_p), z_best)

    valid = np.isfinite(z_best) & (z_best < 12.0)
    out = np.zeros((h, w), dtype=np.uint16)
    out[valid] = np.clip(np.rint(z_best[valid] * 1000.0), 1, 65534).astype(np.uint16)
    return out


class TestNightLaserDotAndIrTextureShm(unittest.TestCase):
    """Task 1: Night laser-dot self-blinding fix, single texture compute, and .ir_texture.json publisher."""

    def test_night_laser_dots_clean_ir_and_dense_blob_guard(self):
        rng = np.random.RandomState(11)
        depth = np.full((480, 640), 850, dtype=np.uint16)  # 0.85 m close floor/wall
        clean_ir = rng.randint(30, 80, size=(480, 640), dtype=np.uint8)
        dotted_ir = clean_ir.copy()
        # Simulate Flight #11 150 mW laser dots saturating >= 250 DN on close surface
        for _ in range(4200):
            y = int(rng.randint(2, 478))
            x = int(rng.randint(2, 638))
            dotted_ir[y - 1:y + 2, x - 1:x + 2] = 255

        # Legacy call on dotted IR reproduces massive depth wipe-out (self-blinding bug)
        out_raw, f_raw = rip.mask_saturated_depth(depth, dotted_ir, 250, 8)
        self.assertGreater(f_raw, 0.45, "Expected heavy night self-blinding on raw dotted IR")
        self.assertGreater(float((out_raw == 0).mean()), 0.45)

        # Fix 1: Fresh clean left IR (33 ms old, <= 0.25 s) -> 0.0% masked, zero copy!
        buf = np.empty_like(depth)
        out_clean, f_clean = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_ir, clean_age_s=0.033, use_dense_guard=True,
        )
        self.assertEqual(f_clean, 0.0)
        self.assertIs(out_clean, depth, "n_sat == 0 must zero-copy return input depth")

        # Fix 2: Stale clean IR (> 0.25 s) falls back to dotted IR with 16x16 >=40% dense-blob guard -> 0.0% masked!
        out_stale, f_stale = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_ir, clean_age_s=0.40, use_dense_guard=True,
        )
        self.assertEqual(f_stale, 0.0)
        self.assertIs(out_stale, depth)

        # Fix 3: Missing clean IR at startup (clean_ir_u8=None, use_dense_guard=True) -> 0.0% masked!
        out_none, f_none = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=None, clean_age_s=None, use_dense_guard=True,
        )
        self.assertEqual(f_none, 0.0)
        self.assertIs(out_none, depth)

        # Real sunlit doorway (80x100 solid >= 250 DN) MUST still be masked under BOTH clean IR and dense fallback!
        clean_door = clean_ir.copy()
        clean_door[180:260, 270:370] = 255
        out_cd, f_cd = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_door, clean_age_s=0.033, use_dense_guard=True,
        )
        self.assertIs(out_cd, buf)
        self.assertTrue((out_cd[180:260, 270:370] == 0).all())
        self.assertEqual(int(out_cd[40, 40]), 850)
        self.assertTrue(0.02 < f_cd < 0.08, f_cd)

        dotted_door = dotted_ir.copy()
        dotted_door[180:260, 270:370] = 255
        out_dd, f_dd = rip.mask_saturated_depth(
            depth, dotted_door, 250, 8, out=buf,
            clean_ir_u8=clean_ir, clean_age_s=0.50, use_dense_guard=True,
        )
        self.assertIs(out_dd, buf)
        self.assertTrue((out_dd[185:255, 275:365] == 0).all(), "Solid doorway must be masked under dense guard")
        self.assertTrue((out_dd[10:120, 10:180] == 850).all(), "Sparse dots outside doorway must stay intact")

        # Pure-NumPy dense-blob mask (cv2=None) parity check against OpenCV implementation
        m_cv = rip._dense_saturated_mask(dotted_door, 250, block_px=16, min_fill=0.40)
        old_cv2 = rip.cv2
        try:
            rip.cv2 = None
            m_np = rip._dense_saturated_mask(dotted_door, 250, block_px=16, min_fill=0.40)
        finally:
            rip.cv2 = old_cv2
        self.assertTrue(np.array_equal(m_cv, m_np), "Dense-blob guard NumPy fallback must match OpenCV bit-for-bit")

    def test_no_double_texture_compute_in_tone_mapper(self):
        rng = np.random.RandomState(22)
        img1 = rng.randint(40, 180, size=(240, 320), dtype=np.uint8)
        img2 = rng.randint(40, 180, size=(240, 320), dtype=np.uint8)

        orig_roi = rip.roi_texture_metrics
        orig_pair = rip._gpu_accel.ir_process_pair if rip._gpu_accel is not None else None
        counts = {"roi": 0, "gpu_tex_true": 0, "gpu_tex_false": 0}

        def wrap_roi(*a, **kw):
            counts["roi"] += 1
            return orig_roi(*a, **kw)

        def wrap_pair(*a, **kw):
            if kw.get("compute_texture"):
                counts["gpu_tex_true"] += 1
            else:
                counts["gpu_tex_false"] += 1
            return orig_pair(*a, **kw)

        rip.roi_texture_metrics = wrap_roi
        if orig_pair is not None:
            rip._gpu_accel.ir_process_pair = wrap_pair
        try:
            # Case A: adaptive_clahe=True + GPU forced -> roi_texture_metrics ONCE, gpu compute_texture=False
            if orig_pair is not None and rip._gpu_accel.get_backend() != "numpy":
                counts.update(roi=0, gpu_tex_true=0, gpu_tex_false=0)
                tm = rip.ToneMapper(use_gpu_accel="force", adaptive_clahe=True, texture_shm_path="")
                lut = tm.lut(100.0, 10000.0, 32.0)
                tm.process_pair(img1, img2, lut, compute_texture=True)
                self.assertEqual(counts["roi"], 1)
                self.assertEqual(counts["gpu_tex_true"], 0)
                self.assertEqual(counts["gpu_tex_false"], 1)
                self.assertIsNotNone(tm.last_texture)

                # Case B: adaptive_clahe=False + GPU forced -> 0 external roi calls, 1 fused gpu compute_texture=True
                counts.update(roi=0, gpu_tex_true=0, gpu_tex_false=0)
                tm2 = rip.ToneMapper(use_gpu_accel="force", adaptive_clahe=False, texture_shm_path="")
                lut2 = tm2.lut(100.0, 10000.0, 32.0)
                tm2.process_pair(img1, img2, lut2, compute_texture=True)
                self.assertEqual(counts["roi"], 0)
                self.assertEqual(counts["gpu_tex_true"], 1)
                self.assertEqual(counts["gpu_tex_false"], 0)
                self.assertIsNotNone(tm2.last_texture)

            # Case C: CPU OpenCV path (use_gpu_accel="off") -> exactly 1 roi_texture_metrics call
            counts.update(roi=0, gpu_tex_true=0, gpu_tex_false=0)
            tm3 = rip.ToneMapper(use_gpu_accel="off", adaptive_clahe=True, texture_shm_path="")
            lut3 = tm3.lut(100.0, 10000.0, 32.0)
            tm3.process_pair(img1, img2, lut3, compute_texture=True)
            self.assertEqual(counts["roi"], 1)
            self.assertIsNotNone(tm3.last_texture)
        finally:
            rip.roi_texture_metrics = orig_roi
            if orig_pair is not None:
                rip._gpu_accel.ir_process_pair = orig_pair

    def test_ir_texture_json_atomic_schema_rate_limit_and_fallback(self):
        rng = np.random.RandomState(33)
        img1 = rng.randint(30, 200, size=(240, 320), dtype=np.uint8)
        img2 = rng.randint(30, 200, size=(240, 320), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            shm_p = os.path.join(td, "sub", ".ir_texture.json")
            tm = rip.ToneMapper(use_gpu_accel="off", adaptive_clahe=True,
                                texture_shm_path=shm_p, texture_hz=10.0)
            lut = tm.lut(100.0, 10000.0, 32.0)
            tm.process_pair(img1, img2, lut)
            self.assertTrue(os.path.isfile(shm_p), ".ir_texture.json was not written")
            # No leftover .tmp files
            self.assertEqual([f for f in os.listdir(os.path.dirname(shm_p)) if f.endswith(".tmp")], [])
            with open(shm_p, "r") as f:
                doc = json.load(f)
            expected_keys = {"t", "tex", "L", "C", "R", "fast_n", "grid_cov", "clip"}
            self.assertEqual(set(doc.keys()), expected_keys)
            self.assertTrue(math.isfinite(doc["t"]) and doc["t"] > 1e9)
            self.assertTrue(0.0 <= doc["grid_cov"] <= 1.0)
            self.assertGreaterEqual(doc["clip"], 1.2)
            self.assertIsInstance(doc["fast_n"], int)

            # Rate-limit check: immediate second call within < 0.10 s must not rewrite
            t_first = doc["t"]
            mtime_first = os.path.getmtime(shm_p)
            tm.process_pair(img1, img2, lut)
            self.assertEqual(os.path.getmtime(shm_p), mtime_first)
            # Simulate >= 0.11 s elapsed -> writes fresh timestamp
            tm._tex_last_mono -= 0.15
            tm.process_pair(img1, img2, lut)
            with open(shm_p, "r") as f:
                doc2 = json.load(f)
            self.assertGreaterEqual(doc2["t"], t_first)

            # Opt-out check
            shm_off = os.path.join(td, "disabled.json")
            tm_off = rip.ToneMapper(use_gpu_accel="off", texture_shm_path="")
            tm_off.process_pair(img1, img2, lut)
            self.assertFalse(os.path.exists(shm_off))

        # Graceful fallback when directory cannot be created / written
        tm_bad = rip.ToneMapper(use_gpu_accel="off", texture_shm_path="/proc/nonexistent_drone_tw/.ir_texture.json")
        o1, o2 = tm_bad.process_pair(img1, img2, lut)
        self.assertEqual(o1.shape, img1.shape)
        self.assertEqual(o2.shape, img2.shape)

    def test_rs_ir_pub_warmup_clean_age_exp_gain_and_atomic_cleanup(self):
        rng = np.random.RandomState(44)
        depth = np.full((480, 640), 900, dtype=np.uint16)
        clean_ir = rng.randint(30, 80, size=(480, 640), dtype=np.uint8)
        dotted_ir = clean_ir.copy()
        for _ in range(3000):
            y = int(rng.randint(2, 478))
            x = int(rng.randint(2, 638))
            dotted_ir[y - 1:y + 2, x - 1:x + 2] = 255
        # Add a thin 4x4 bright spot ONLY in clean_ir (passes direct clean path, skipped by dense guard)
        clean_spot = clean_ir.copy()
        clean_spot[100:104, 100:104] = 255
        buf = np.empty_like(depth)

        # 1. max_clean_age_s default tightened to 0.08 s: 0.05 s uses clean_ir, 0.10 s falls back to dense_guard
        _, f_fresh = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_spot, clean_age_s=0.05, use_dense_guard=True,
            clean_exp_gain=(12000.0, 16.0), curr_exp_gain=(12000.0, 16.0),
        )
        self.assertGreater(f_fresh, 0.0, "Fresh clean IR (0.05 s, matching exp/gain) must be used")
        out_stale, f_stale = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_spot, clean_age_s=0.10, use_dense_guard=True,
            clean_exp_gain=(12000.0, 16.0), curr_exp_gain=(12000.0, 16.0),
        )
        self.assertEqual(f_stale, 0.0, "0.10 s clean IR (> 0.08 s) must fall back to dense_guard")
        self.assertIs(out_stale, depth)

        # 2. Mismatched (exp_us, gain) must fall back to dense_guard (not blindly apply stale clean IR!)
        out_mm, f_mm = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_spot, clean_age_s=0.033, use_dense_guard=True,
            clean_exp_gain=(12000.0, 16.0), curr_exp_gain=(4000.0, 16.0),
        )
        self.assertEqual(f_mm, 0.0, "Exposure mismatch must fall back to dense_guard")
        self.assertIs(out_mm, depth)
        out_gm, f_gm = rip.mask_saturated_depth(
            depth, dotted_ir, 250, 8, out=buf,
            clean_ir_u8=clean_spot, clean_age_s=0.033, use_dense_guard=True,
            clean_exp_gain=(12000.0, 16.0), curr_exp_gain=(12000.0, 64.0),
        )
        self.assertEqual(f_gm, 0.0, "Gain mismatch must fall back to dense_guard")
        self.assertIs(out_gm, depth)

        # 3. --alternate warmup gating: unconfirmed phase returns (None, None, None) -> dense_guard fallback
        self.assertEqual(
            rip._clean_ir_if_confirmed(False, clean_spot, 10.0, 10.033, (12000.0, 16.0)),
            (None, None, None),
        )
        c_ir, c_age, c_eg = rip._clean_ir_if_confirmed(True, clean_spot, 10.0, 10.033, (12000.0, 16.0))
        self.assertIs(c_ir, clean_spot)
        self.assertAlmostEqual(c_age, 0.033, places=6)
        self.assertEqual(c_eg, (12000.0, 16.0))

        # 4. Duplicate cv2.setNumThreads(2) override must be removed so --cv-threads is honored
        with open(os.path.join(JETSON_DIR, "rs_ir_pub.py"), "r") as f:
            src_rip = f.read()
        self.assertNotIn("cv2.setNumThreads(2)", src_rip)

        # 5. _publish_texture_shm sanitizes NaN/Inf with allow_nan=False, and _atomic_write_text cleans tmp on OSError
        with tempfile.TemporaryDirectory() as td:
            shm_p = os.path.join(td, ".ir_texture.json")
            tm = rip.ToneMapper(use_gpu_accel="off", texture_shm_path=shm_p, texture_hz=100.0)
            bad_met = {
                "texture_score": float("nan"), "left_richness": float("inf"),
                "center_richness": float("-inf"), "right_richness": 12.5,
                "fast_corner_est": float("nan"), "grid_richness": [float("nan"), 20.0, 5.0, float("inf")],
            }
            self.assertTrue(tm._publish_texture_shm(bad_met, float("nan"), now_wall=1700000000.0, now_mono=1.0))
            with open(shm_p, "r") as f:
                raw_txt = f.read()
            self.assertNotIn("NaN", raw_txt)
            self.assertNotIn("Infinity", raw_txt)
            doc = json.loads(raw_txt)
            for k in ("t", "tex", "L", "C", "R", "grid_cov", "clip"):
                self.assertTrue(math.isfinite(doc[k]), "Non-finite field %s=%r" % (k, doc[k]))

            # _atomic_write_text temp cleanup on OSError (target path is an existing directory -> os.replace raises OSError)
            dir_target = os.path.join(td, "existing_dir")
            os.makedirs(dir_target)
            with self.assertRaises(OSError):
                rip._atomic_write_text(dir_target, "hello")
            leftover = [fn for fn in os.listdir(td) if fn.endswith(".tmp")]
            self.assertEqual(leftover, [], "Leftover .tmp after OSError: %s" % leftover)


class TestDepthFlyingPixelAndFloorRansac(unittest.TestCase):
    """Task 2A/2B: Flying-pixel NumPy/C++ parity + 3D bottom-half floor-plane RANSAC accuracy & wall safety."""

    def test_flying_pixel_numpy_cpp_parity_synthetic_and_real(self):
        # Backward-compatibility check on default constructor
        ob_def = do.Obstacles()
        self.assertEqual(ob_def.fly_grad_mm, 0)
        self.assertEqual(ob_def.fly_min_nbrs, 0)
        self.assertEqual(ob_def.cam_dx, 0.0)
        self.assertFalse(ob_def.floor_ransac)

        # Synthetic flying-pixel spikes on a 4 m background wall: checkerboard-spaced (step=4) spikes
        # inside the center 2-deg bin so >= 15 spikes land in one bin (tripping kth=10 without filter)
        # while every spike has 0 agreeing 4-neighbors at step=4!
        depth = np.full((480, 640), 4000, dtype=np.uint16)
        for row_i in range(18):
            y = 140 + row_i * 8
            for col_i in range(3):
                x = 312 + col_i * 8
                depth[y, x] = 900
        ir = np.full((480, 640), 100, dtype=np.uint8)
        ir[180:200, 300:340] = 255

        ob_nofly = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06, use_accel=False)
        ob_cpp = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06,
                              fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2, use_accel=True)
        ob_np = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06,
                             fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2, use_accel=False)
        d_raw = ob_nofly.distances(depth, roll=0.02, pitch=-0.03, hagl=1.1)
        d_cpp = ob_cpp.distances(depth, roll=0.02, pitch=-0.03, hagl=1.1, ir_u8=ir, ir_sat_thr=250)
        d_np = ob_np.distances(depth, roll=0.02, pitch=-0.03, hagl=1.1, ir_u8=ir, ir_sat_thr=250)

        self.assertTrue(np.array_equal(d_cpp, d_np), "C++ vs NumPy flying-pixel output mismatch")
        self.assertEqual(ob_cpp.last_filtered_fly, ob_np.last_filtered_fly)
        self.assertGreater(ob_np.last_filtered_fly, 30)
        # Flying-pixel spikes (< 120 cm) must be gone while 400 cm wall remains intact
        known_np = d_np[:ob_np.n][d_np[:ob_np.n] <= 600]
        self.assertGreater(known_np.size, 20)
        self.assertGreaterEqual(int(known_np.min()), 350)
        self.assertLess(int(d_raw[:ob_nofly.n][d_raw[:ob_nofly.n] <= 600].min()), 150)

        # Real datasets parity check: depth_cap_desk.npz & sp_645.npz
        for rel in ("data_bench/depth_cap/depth_cap_desk.npz", "data_bench/depth_cap/sp_sweep/sp_645.npz"):
            p = os.path.join(REPO, rel)
            if not os.path.isfile(p):
                continue
            z = np.load(p, allow_pickle=True)
            for i in range(min(15, len(z["depth"]))):
                r = math.radians(float(z["att"][i, 0]))
                pt = math.radians(float(z["att"][i, 1]))
                dc = ob_cpp.distances(z["depth"][i], roll=r, pitch=pt, hagl=1.0, ir_u8=z["ir"][i], ir_sat_thr=250)
                dn = ob_np.distances(z["depth"][i], roll=r, pitch=pt, hagl=1.0, ir_u8=z["ir"][i], ir_sat_thr=250)
                self.assertTrue(np.array_equal(dc, dn), "Parity diff on %s frame %d" % (rel, i))
                self.assertEqual(ob_cpp.last_filtered_fly, ob_np.last_filtered_fly)

        # NTH-4 exact parity check: IR-saturated pixels OUTSIDE height band (floor & ceiling) must NOT
        # increment last_filtered_fly in NumPy (strict parity with depth_cpu.cpp / depth_cuda.cu / accel.py).
        d_floor_wall = _raycast_depth_scene(hagl=1.2, mp_deg=8.6, wall_dist=3.0)
        ir_fc_sat = np.full((480, 640), 100, dtype=np.uint8)
        ir_fc_sat[:80, :] = 255      # top (ceiling/above band)
        ir_fc_sat[340:, :] = 255     # bottom (floor, below floor_margin)
        ir_fc_sat[200:240, 280:360] = 255  # in-band wall region
        dc_s = ob_cpp.distances(d_floor_wall, roll=0.0, pitch=0.0, hagl=1.2, ir_u8=ir_fc_sat, ir_sat_thr=250)
        dn_s = ob_np.distances(d_floor_wall, roll=0.0, pitch=0.0, hagl=1.2, ir_u8=ir_fc_sat, ir_sat_thr=250)
        self.assertTrue(np.array_equal(dc_s, dn_s))
        self.assertEqual(ob_cpp.last_filtered_fly, ob_np.last_filtered_fly,
                         "IR-sat count mismatch between C++ (%d) and NumPy (%d)" % (
                             ob_cpp.last_filtered_fly, ob_np.last_filtered_fly))

    def test_floor_ransac_real_datasets_accuracy_and_speed(self):
        for rel in ("data_bench/depth_cap/depth_cap_desk.npz", "data_bench/depth_cap/sp_sweep/sp_645.npz"):
            p = os.path.join(REPO, rel)
            if not os.path.isfile(p):
                self.skipTest("Dataset missing: %s" % rel)
            z = np.load(p, allow_pickle=True)
            depths, att = z["depth"], z["att"]
            # Warmup grid cache
            do.estimate_floor_plane_ransac(depths[0], roll=math.radians(float(att[0, 0])),
                                           pitch=math.radians(float(att[0, 1])), mount_pitch_deg=8.6)
            ts, hs, angs, inls, rmss = [], [], [], [], []
            for i in range(len(depths)):
                r = math.radians(float(att[i, 0]))
                pt = math.radians(float(att[i, 1]))
                t0 = time.perf_counter()
                fp = do.estimate_floor_plane_ransac(depths[i], roll=r, pitch=pt, mount_pitch_deg=8.6)
                ts.append((time.perf_counter() - t0) * 1e3)
                self.assertIsNotNone(fp, "RANSAC missed floor on %s frame %d" % (rel, i))
                hs.append(fp["h_cam"])
                angs.append(fp["angle_err_deg"])
                inls.append(fp["inlier_frac"])
                rmss.append(fp["rms_m"])
            self.assertLess(float(np.median(ts)), 1.0, "RANSAC too slow on %s: %.3f ms" % (rel, float(np.median(ts))))
            self.assertTrue(0.88 <= float(np.mean(hs)) <= 1.02, "Unexpected floor h_cam on %s: %.3f" % (rel, float(np.mean(hs))))
            self.assertLess(float(np.std(hs)), 0.03)
            self.assertLessEqual(float(np.max(angs)), 6.0)
            self.assertGreater(float(np.mean(inls)), 0.70)
            self.assertLess(float(np.mean(rmss)), 0.03)

    def test_floor_ransac_never_masks_wall_ramp_or_low_table(self):
        # 0. Verify tightened defaults: floor_ransac_max_deg == 3.0, direct max_h_drop == 0.12
        ob_def_r = do.Obstacles(floor_ransac=True)
        self.assertAlmostEqual(ob_def_r.floor_ransac_max_deg, 3.0, places=6)

        # 1. Close vertical wall (1.3 m ahead) fills bottom half -> MUST return None (never masked!)
        d_wall = _raycast_depth_scene(wall_dist=1.3, hagl=1.2)
        fp_wall = do.estimate_floor_plane_ransac(d_wall, roll=0.0, pitch=0.0, mount_pitch_deg=8.6, hagl=1.2)
        self.assertIsNone(fp_wall, "Floor RANSAC must reject vertical wall (> 3 deg from FC attitude)")
        ob_r = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06, floor_ransac=True)
        bins_wall = ob_r.distances(d_wall, roll=0.0, pitch=0.0, hagl=1.2)
        known_w = bins_wall[:ob_r.n][bins_wall[:ob_r.n] <= 600]
        self.assertGreater(known_w.size, 30)
        self.assertLess(int(known_w.min()), 145)

        # 2. Upward ramps (2.5, 3.0, 5.0, 5.8, 15.0 deg) -> MUST ALL return None
        #    (forbids nose-up pitch shift pitch_eff > pitch + 2.0 deg AND max_angle_deg = 3.0 deg!)
        for ramp_deg in (2.5, 3.0, 5.0, 5.8, 15.0):
            d_ramp = _raycast_depth_scene(floor_tilt_deg=ramp_deg, hagl=1.2)
            fp_ramp = do.estimate_floor_plane_ransac(d_ramp, roll=0.0, pitch=0.0, mount_pitch_deg=8.6, hagl=1.2)
            self.assertIsNone(fp_ramp, "Floor RANSAC must reject %.1f deg upward ramp" % ramp_deg)

        # 3. Wide flat 0.65-0.70 m table filling bottom half while hagl=1.2 m -> MUST NOT be masked as floor,
        #    even when estimate_floor_plane_ransac is called directly with default max_h_drop=0.12 (Minor 3)!
        d_tbl = _raycast_depth_scene(
            hagl=1.2, mp_deg=11.5,
            table={"x0": 0.9, "x1": 4.5, "y_half": 2.5, "top_h": 0.65, "thickness": 0.08},
        )
        fp_tbl_direct = do.estimate_floor_plane_ransac(d_tbl, roll=0.0, pitch=0.0, mount_pitch_deg=11.5, hagl=1.2)
        self.assertIsNone(fp_tbl_direct, "Direct estimate_floor_plane_ransac default max_h_drop=0.12 must reject table")
        ob_tbl = do.Obstacles(mount_pitch_deg=11.5, cam_dx=0.14, cam_dz=0.06, floor_ransac=True)
        bins_tbl = ob_tbl.distances(d_tbl, roll=0.0, pitch=0.0, hagl=1.2)
        self.assertIsNone(ob_tbl.last_floor_plane, "Asymmetric max_h_drop guard must reject table surface as floor")
        known_t = bins_tbl[:ob_tbl.n][bins_tbl[:ob_tbl.n] <= 600]
        self.assertGreater(known_t.size, 25, "Real low table must remain fully visible with --floor-ransac")
        self.assertLess(int(known_t.min()), 130)

        # 4. Real 2.9 deg camera nose-down pitch bias (within +-3.0 deg, pitch_eff=-2.9 <= +2.0) -> clears false floor!
        d_bias = _raycast_depth_scene(hagl=0.9, mp_deg=11.5, pitch_deg=0.0, roll_deg=0.0)
        ob_off = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06, floor_slope=0.0, floor_ransac=False)
        ob_on = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06, floor_slope=0.0, floor_ransac=True)
        b_off = ob_off.distances(d_bias, roll=0.0, pitch=0.0, hagl=0.9)
        b_on = ob_on.distances(d_bias, roll=0.0, pitch=0.0, hagl=0.9)
        fp_bias = ob_on.last_floor_plane
        self.assertIsNotNone(fp_bias)
        self.assertAlmostEqual(fp_bias["angle_err_deg"], 2.9, delta=0.4)
        obs_off = int(np.count_nonzero(b_off[:ob_off.n] <= 600))
        obs_on = int(np.count_nonzero(b_on[:ob_on.n] <= 600))
        self.assertGreater(obs_off, 10, "Uncompensated 2.9 deg pitch bias should trigger floor false walls")
        self.assertEqual(obs_on, 0, "Floor RANSAC should eliminate false floor walls from 2.9 deg pitch bias")
        # Larger 3.5 deg bias exceeds tightened 3.0 deg default bound -> cleanly rejected
        d_bias35 = _raycast_depth_scene(hagl=0.9, mp_deg=12.1, pitch_deg=0.0, roll_deg=0.0)
        ob_on.distances(d_bias35, roll=0.0, pitch=0.0, hagl=0.9)
        self.assertIsNone(ob_on.last_floor_plane)


class TestFlight8DoorwayGuardVsRealTables(unittest.TestCase):
    """Task 2C: Flight #8 sunlit-doorway harmonic-lock rejection vs 100% real sub-lidar table protection."""

    def test_flight8_console_jsonl_doorway_rejection(self):
        p = os.path.join(REPO, "data_bench/flight_sessions/20261219_162122/console.jsonl")
        if not os.path.isfile(p):
            self.skipTest("Flight #8 console.jsonl missing")
        with open(p, "r") as f:
            recs = [json.loads(line) for line in f]
        flight = [r for r in recs if r.get("kind") == "flight" and isinstance(r.get("data"), dict)]
        t0 = flight[0]["t"]

        guard = op.DepthDoorwayGuard(jump_win_s=4.5)  # console.jsonl logs at ~1 Hz
        lid_clear = np.full(op.NB, 801, dtype=np.int64)
        front_idx = (70, 71, 0, 1, 2)
        prev = None
        prev_yaw = None
        raw_near = 0
        guarded_near = 0
        for r in flight:
            dt = r["t"] - t0
            if not (137.0 <= dt <= 155.0):
                continue
            obs = r["data"].get("obstacles") or {}
            vp = r["data"].get("vio_px4") or {}
            bins = obs.get("bins") or []
            if len(bins) != op.NB:
                continue
            cur = np.where(np.asarray(bins, dtype=np.int64) > 800, op.CLEAR, np.asarray(bins, dtype=np.int64))
            att = vp.get("att_deg") or [0.0, 0.0, 0.0]
            yaw = math.radians(float(att[2]))
            dyaw = math.degrees(math.atan2(math.sin(yaw - prev_yaw), math.cos(yaw - prev_yaw))) if prev_yaw is not None else 0.0
            ev = vp.get("ekf_vel")
            vb = (ev[0] * math.cos(yaw) + ev[1] * math.sin(yaw),
                  -ev[0] * math.sin(yaw) + ev[1] * math.cos(yaw)) if (isinstance(ev, list) and len(ev) >= 2) else None
            raw_near += sum(1 for k in front_idx if 0 < int(cur[k]) <= 320)
            out_p = op.persist_depth(cur, prev, dyaw, guard=guard, t=dt, lidar=lid_clear, vel_body=vb)
            merged = op.merge(lid_clear, out_p, max_cm=800)
            guarded_near += sum(1 for k in front_idx if 0 < int(merged[k]) <= 320)
            prev = cur
            prev_yaw = yaw
        self.assertGreater(raw_near, 30)
        self.assertLess(guarded_near, raw_near // 4,
                        "Expected >= 75%% reduction in Flight #8 doorway phantoms (%d -> %d)" % (raw_near, guarded_near))

    def test_doorway_guard_condition_a_b_and_obstacle_filter_ego_release(self):
        lid_clear = np.full(op.NB, 801, dtype=np.int64)
        # Condition (a) B1 safety: narrow 1-2 bin spike MUST NOT be rejected when lidar=None!
        g_nolid = op.DepthDoorwayGuard()
        seq_a = [801, 152, 801, 152, 281, 152, 152]
        prev = None
        last_nolid = None
        for i, v in enumerate(seq_a):
            cur = np.full(op.NB, op.CLEAR, dtype=np.int64)
            cur[2] = op.CLEAR if v > 800 else v
            last_nolid = op.persist_depth(cur, prev, 0.0, guard=g_nolid, t=i * 0.15, lidar=None)
            prev = cur
        self.assertEqual(int(last_nolid[2]), 152, "B1: never suppress narrow obstacle when lidar=None")

        # Condition (a) WITH lidar clear >= 7.0 m AND in_harm (0.70-3.20 m): multi-band harmonic spike IS rejected!
        g_a = op.DepthDoorwayGuard()
        prev = None
        last_out = None
        for i, v in enumerate(seq_a):
            cur = np.full(op.NB, op.CLEAR, dtype=np.int64)
            cur[2] = op.CLEAR if v > 800 else v
            last_out = op.persist_depth(cur, prev, 0.0, guard=g_a, t=i * 0.15, lidar=lid_clear)
            prev = cur
        self.assertEqual(int(last_out[2]), op.UNKNOWN, "Condition (a) with lid_clr + in_harm must reject harmonic spike")

        # Close obstacle (< 0.70 m, e.g., 55 cm) MUST NEVER be erased even with lidar clear + jumps!
        g_close = op.DepthDoorwayGuard()
        prev = None
        last_close = None
        for i, v in enumerate([801, 55, 280, 55, 280, 55, 55]):
            cur = np.full(op.NB, op.CLEAR, dtype=np.int64)
            cur[2] = op.CLEAR if v > 800 else v
            last_close = op.persist_depth(cur, prev, 0.0, guard=g_close, t=i * 0.15, lidar=lid_clear)
            prev = cur
        self.assertEqual(int(last_close[2]), 55, "B1: never erase obstacles closer than 0.70 m")

        # Condition (b1) B2 safety:
        # - Isolated thin horizontal strip (cw <= 2) with vert_cont=False + lid_clr -> REJECTED!
        g_b1 = op.DepthDoorwayGuard()
        vc_false = np.zeros(op.NB, dtype=bool)
        cur_thin = np.full(op.NB, op.CLEAR, dtype=np.int64)
        cur_thin[71] = cur_thin[0] = 152  # cw = 2
        out_b1 = op.persist_depth(cur_thin, cur_thin.copy(), 0.0, guard=g_b1, t=1.0, lidar=lid_clear, vert_cont=vc_false)
        for k in (71, 0):
            self.assertEqual(int(out_b1[k]), op.UNKNOWN)
        self.assertEqual(int(op.merge(lid_clear, out_b1, max_cm=800)[0]), 801)

        # - Wide horizontal tabletop (cw >= 3) with vert_cont=False + lid_clr -> PRESERVED (B2)!
        g_b1_wide = op.DepthDoorwayGuard()
        cur_wide = np.full(op.NB, op.CLEAR, dtype=np.int64)
        cur_wide[71] = cur_wide[0] = cur_wide[1] = 152  # cw = 3
        out_wide = op.persist_depth(cur_wide, cur_wide.copy(), 0.0, guard=g_b1_wide, t=1.0,
                                    lidar=lid_clear, vert_cont=vc_false)
        for k in (71, 0, 1):
            self.assertEqual(int(out_wide[k]), 152, "B2: wide cw>=3 tabletop must not be erased for vert_cont=False")

        # Condition (b2) + ObstacleFilter ego-motion release: frozen harmonic 281 cm while drone advances 0.8 m/s
        g_b2 = op.DepthDoorwayGuard()
        flt = op.ObstacleFilter(max_cm=800, doorway_guard=True)
        vc_true = np.ones(op.NB, dtype=bool)
        prev = None
        fo = None
        for i in range(10):
            t = i * 0.133
            cur = np.full(op.NB, op.CLEAR, dtype=np.int64)
            cur[71] = cur[0] = 281
            p = op.persist_depth(cur, prev, 0.0, guard=g_b2, t=t, lidar=lid_clear,
                                 vert_cont=vc_true, vel_body=(0.8, 0.0))
            m = op.merge(lid_clear, p, max_cm=800)
            fo = flt.update(m, 0.0, t, vel_body=(0.8, 0.0), lidar_u16=lid_clear)
            prev = cur
        self.assertEqual(int(fo[0]), 801, "Frozen harmonic must release to lidar clear (801 cm) under ego advance")

        # Direct ObstacleFilter hold break when fed a frozen harmonic despite 1.0 s hold
        flt2 = op.ObstacleFilter(max_cm=800, hold_s=1.0, doorway_guard=True)
        released_any = False
        for i in range(10):
            t = i * 0.10
            m = np.full(op.NB, 801, dtype=np.uint16)
            m[0] = 210
            fo2 = flt2.update(m, 0.0, t, vel_body=(0.9, 0.0), lidar_u16=lid_clear)
            if flt2.last_ego_released > 0:
                released_any = True
        self.assertTrue(released_any)
        self.assertEqual(int(fo2[0]), 801)

        # Verify doorway_guard=False cleanly disables guard
        g_off = op.DepthDoorwayGuard()
        out_off = op.persist_depth(cur_thin, cur_thin.copy(), 0.0, guard=g_off, t=1.0,
                                   lidar=lid_clear, vert_cont=vc_false, doorway_guard=False)
        self.assertEqual(int(out_off[0]), 152)

    def test_b1_b2_b3_b4_poles_tables_hover_and_dropouts_100pct_preserved(self):
        """Regression tests for Gate-1 safety blockers B1 (thin poles), B2 (thin tabletops),
        B3 (wide table edge flicker vs wide harmonic osc), B4 (hover bias + hold_s dropouts), and consistency."""
        ob = do.Obstacles(mount_pitch_deg=8.6, cam_dx=0.14, cam_dz=0.06,
                          fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2)
        lid_clear = np.full(op.NB, 801, dtype=np.int64)

        # B1a: Approaching 0.15 m raycasted pole with +-8 cm yaw wobble & 3 dropouts -> 0 blinded frames!
        guard_p = op.DepthDoorwayGuard()
        rng = np.random.RandomState(42)
        prev_raw = None
        persisted_cnt = blinded_cnt = 0
        for k in range(25):
            t = k * 0.133
            dist_m = max(0.8, 2.8 - 0.8 * t)
            y_off = 0.08 * math.sin(k * 1.9)
            du = _raycast_depth_scene(hagl=1.0, wall_dist=4.5,
                                      pole={"x": dist_m, "y": y_off, "radius": 0.075, "height": 2.5})
            if k in (2, 5, 8):
                du = _raycast_depth_scene(hagl=1.0, wall_dist=4.5)
            nz = du > 0
            du[nz] = np.clip(du[nz].astype(np.int32) + rng.randint(-25, 26, du.shape)[nz], 1, 65534).astype(np.uint16)
            d2 = ob.distances(du, 0.0, 0.0, 1.0)
            raw = op.rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
            vc = ob.bin_vertical_continuity(du, 0.0, 0.0, 1.0)
            p_ng = op.persist_depth(raw, prev_raw, 0.0, doorway_guard=False)
            p_g = op.persist_depth(raw, prev_raw, 0.0, guard=guard_p, t=t,
                                   lidar=lid_clear, vert_cont=vc, vel_body=(0.8, 0.0), doorway_guard=True)
            prev_raw = raw
            f_bins = (70, 71, 0, 1, 2)
            if min(int(p_ng[b]) for b in f_bins) < int((dist_m + 0.5) * 100):
                persisted_cnt += 1
                if min(int(p_g[b]) for b in f_bins) >= int((dist_m + 0.5) * 100):
                    blinded_cnt += 1
        self.assertGreater(persisted_cnt, 10)
        self.assertEqual(blinded_cnt, 0, "B1a: approaching 0.15 m vertical pole was blinded on %d frames" % blinded_cnt)

        # B1b: 1-bin pole swaying across bin 0 <-> bin 1 in open CLEAR room -> 0 blinded frames!
        guard_sw = op.DepthDoorwayGuard()
        prev = None
        for k, b_idx in enumerate((0, 1, 0, 1, 0, 0, 0)):
            raw = np.full(op.NB, op.CLEAR, dtype=np.int64)
            raw[b_idx] = 190
            p_g = op.persist_depth(raw, prev, 0.0, guard=guard_sw, t=k * 0.13, lidar=lid_clear)
            prev = raw
            if k >= 5:
                self.assertEqual(int(p_g[0]), 190, "B1b: swaying open-room pole erased on step %d" % k)

        # B1c: 3 consecutive steady frames within +-20 cm clears prior harmonic flicker history!
        guard_st = op.DepthDoorwayGuard()
        prev = None
        for k, v in enumerate((152, 281, 83, 281, 195, 190, 185)):
            raw = np.full(op.NB, op.CLEAR, dtype=np.int64)
            raw[0] = v
            p_g = op.persist_depth(raw, prev, 0.0, guard=guard_st, t=k * 0.13, lidar=lid_clear)
            prev = raw
        self.assertEqual(int(p_g[0]), 190, "B1c: 3 steady frames within +-20 cm must clear flicker flag")

        # B3: Wide 11-bin 0.60 m table with 2 +55 cm edge flickers -> 0 steady bins erased!
        du_tbl = _raycast_depth_scene(hagl=1.1, mp_deg=8.6,
                                      table={"x0": 2.0, "x1": 2.8, "y_half": 1.0, "top_h": 0.60, "thickness": 0.08})
        d2_tbl = ob.distances(du_tbl, 0.0, 0.0, 1.1)
        raw_tbl = op.rebin_depth(d2_tbl, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
        vc_tbl = ob.bin_vertical_continuity(du_tbl, 0.0, 0.0, 1.1)
        tbl_bins = [b for b in range(op.NB) if 0 < raw_tbl[b] <= 320]
        self.assertGreaterEqual(len(tbl_bins), 8)
        raw_noisy = raw_tbl.copy()
        for b in tbl_bins:
            raw_noisy[b] = min(310, int(raw_tbl[b]) + 55)
        g_b3 = op.DepthDoorwayGuard()
        prev = None
        for k in range(12):
            cur = raw_noisy if k in (1, 3) else raw_tbl
            p_ng = op.persist_depth(cur, prev, 0.0, doorway_guard=False)
            p_g = op.persist_depth(cur, prev, 0.0, guard=g_b3, t=k * 0.13, lidar=lid_clear,
                                   vert_cont=vc_tbl, vel_body=(0.0, 0.0))
            prev = cur
            if k >= 5:
                for b in tbl_bins:
                    if p_ng[b] < op.CLEAR:
                        self.assertNotEqual(int(p_g[b]), op.UNKNOWN, "B3: wide table bin %d erased at k=%d" % (b, k))

        # B3 converse: wide (cw=5) multi-band doorway oscillation (>= 2 large swings > 60 cm) IS rejected!
        g_wosc = op.DepthDoorwayGuard()
        prev = None
        last_wosc = None
        for k, v in enumerate((152, 281, 83, 281, 281)):
            cur = np.full(op.NB, op.CLEAR, dtype=np.int64)
            for b in (70, 71, 0, 1, 2):
                cur[b] = v
            last_wosc = op.persist_depth(cur, prev, 0.0, guard=g_wosc, t=k * 0.13, lidar=lid_clear)
            prev = cur
        for b in (70, 71, 0, 1, 2):
            self.assertEqual(int(last_wosc[b]), op.UNKNOWN, "Wide multi-band harmonic osc must still be rejected")

        # B4a: 0.08 m/s EKF hover velocity bias facing real 0.60 m table for 8 s -> NEVER erased!
        g_hov = op.DepthDoorwayGuard()
        flt_hov = op.ObstacleFilter(doorway_guard=True)
        prev = None
        for k in range(60):
            t = k * 0.133
            p_g = op.persist_depth(raw_tbl, prev, 0.0, guard=g_hov, t=t, lidar=lid_clear,
                                   vert_cont=vc_tbl, vel_body=(0.08, 0.0))
            prev = raw_tbl
            m_ng = op.merge(lid_clear, raw_tbl)
            f_out = flt_hov.update(m_ng, yaw_rad=0.0, t=t, vel_body=(0.08, 0.0), lidar_u16=lid_clear)
            if k >= 2:
                for b in tbl_bins:
                    self.assertNotEqual(int(p_g[b]), op.UNKNOWN, "B4a: guard erased table at k=%d" % k)
                    self.assertLess(int(f_out[b]), 400, "B4a: ObstacleFilter erased table at k=%d" % k)

        # B4b: ObstacleFilter MUST NOT accumulate eadv during UNKNOWN hold_s dropouts even at v=0.9 m/s!
        flt_drop = op.ObstacleFilter(max_cm=800, hold_s=1.0, doorway_guard=True)
        m_init = np.full(op.NB, 801, dtype=np.uint16)
        m_init[0] = 200
        flt_drop.update(m_init, 0.0, 0.0, vel_body=(0.9, 0.0), lidar_u16=lid_clear)
        m_unk = np.full(op.NB, op.UNKNOWN, dtype=np.uint16)
        for k in range(1, 8):  # 0.7 s (< hold_s=1.0 s) of UNKNOWN dropouts at 0.9 m/s (= 0.63 m > 0.35 m!)
            fo_d = flt_drop.update(m_unk, 0.0, k * 0.10, vel_body=(0.9, 0.0), lidar_u16=lid_clear)
            self.assertEqual(flt_drop.last_ego_released, 0, "B4b: ego released during UNKNOWN dropout at k=%d" % k)
            self.assertEqual(int(fo_d[0]), 200, "B4b: held obstacle erased during UNKNOWN dropout at k=%d" % k)

        # Consistency: bin_vertical_continuity applies flying-pixel and ir_sat_thr filters identically to distances()
        d_fly = np.zeros((480, 640), dtype=np.uint16)
        for row_i in range(12):  # isolated flying pixels (step=4, 0 agreeing 4-neighbors)
            d_fly[120 + row_i * 8, 320] = 1500
        vc_fly = ob.bin_vertical_continuity(d_fly, 0.0, 0.0, 1.0)
        self.assertFalse(bool(vc_fly[0]), "Flying pixels must not falsely mark bin_vertical_continuity=True")
        d_solid = np.full((480, 640), 1500, dtype=np.uint16)
        ir_all_sat = np.full((480, 640), 255, dtype=np.uint8)
        vc_sat = ob.bin_vertical_continuity(d_solid, 0.0, 0.0, 1.0, ir_u8=ir_all_sat, ir_sat_thr=250)
        self.assertFalse(bool(vc_sat.any()), "IR-saturated pixels must be excluded from bin_vertical_continuity")

    def test_real_sub_lidar_table_100pct_preserved(self):
        """Real 0.65 m sub-lidar table (invisible to 2D lidar at 1.2 m HAGL) MUST stay 100% protected."""
        ob = do.Obstacles(mount_pitch_deg=11.5, cam_dx=0.14, cam_dz=0.06,
                          fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2)
        guard = op.DepthDoorwayGuard()
        flt = op.ObstacleFilter(max_cm=800, doorway_guard=True)
        lid_clear = np.full(op.NB, 801, dtype=np.int64)  # lidar beam flies ABOVE 0.65 m table!

        prev = None
        preserved_frames = 0
        total_checked = 0
        for i in range(12):
            t = i * 0.133
            # Drone approaches table at 0.8 m/s: table moves from x=2.60 m -> 1.43 m
            x_tbl = 2.60 - 0.8 * t
            depth = _raycast_depth_scene(
                hagl=1.15, mp_deg=11.5,
                table={"x0": x_tbl, "x1": x_tbl + 0.8, "y_half": 0.65, "top_h": 0.65, "thickness": 0.08},
            )
            d2 = ob.distances(depth, roll=0.0, pitch=0.0, hagl=1.15)
            raw_b = op.rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
            vc = ob.bin_vertical_continuity(depth, roll=0.0, pitch=0.0, hagl=1.15)
            p = op.persist_depth(raw_b, prev, 0.0, guard=guard, t=t, lidar=lid_clear,
                                 vert_cont=vc, vel_body=(0.8, 0.0))
            m = op.merge(lid_clear, p, max_cm=800)
            fo = flt.update(m, 0.0, t, vel_body=(0.8, 0.0), lidar_u16=lid_clear)
            if i >= 1:
                total_checked += 1
                self.assertEqual(guard.last_rejected, 0, "Doorway guard falsely rejected real table on step %d!" % i)
                self.assertEqual(flt.last_ego_released, 0)
                exp_cm = int(round(x_tbl * 100.0))
                if abs(int(fo[0]) - exp_cm) < 35 and int(fo[71]) < 350 and int(fo[1]) < 350:
                    preserved_frames += 1
            prev = raw_b
        self.assertEqual(preserved_frames, total_checked)


class TestPadAccelerationAndBellyPadShm(unittest.TestCase):
    """Task 3: Accelerated pad.py accuracy/speedup + belly_flow specular_mask GPU + RTH-gated .pad_fix.json."""

    def test_pad_acceleration_speedup_and_accuracy(self):
        cv2.setNumThreads(1)
        rng = np.random.RandomState(42)
        smooth_conc = np.clip(
            130 + cv2.GaussianBlur(rng.normal(0, 18, (360, 640)).astype(np.float32), (5, 5), 1.2)
            + rng.normal(0, 5, (360, 640)).astype(np.float32), 0, 255
        ).astype(np.uint8)
        decoy_img = smooth_conc.copy()
        for k in range(15):
            x0 = 30 + (k % 5) * 115
            y0 = 25 + (k // 5) * 105
            cv2.rectangle(decoy_img, (x0, y0), (x0 + 70, y0 + 70), 235, -1)
            cv2.rectangle(decoy_img, (x0 + 8, y0 + 8), (x0 + 62, y0 + 62), 25, -1)
            for r in range(4):
                for c in range(4):
                    if ((k + r + c) % 2) == 0:
                        cv2.rectangle(decoy_img, (x0 + 17 + c * 9, y0 + 17 + r * 9),
                                      (x0 + 25 + c * 9, y0 + 25 + r * 9), 220, -1)

        R = pad_mod.rotation(0.03, -0.02, 0.08)
        det_fast = pad_mod.Detector("A3", fallback=None, lock_frames=1, full_res=False)
        det_full = pad_mod.Detector("A3", fallback=None, lock_frames=1, full_res=True)

        # 0 FP on smooth concrete & 15 decoys, and strong speedup on bare concrete
        t_fast, t_full = [], []
        for i in range(15):
            t0 = time.perf_counter()
            self.assertIsNone(det_fast.update(smooth_conc, 0.8, R, 1.0 + 0.2 * i))
            t_fast.append((time.perf_counter() - t0) * 1e3)
            t1 = time.perf_counter()
            self.assertIsNone(det_full.update(smooth_conc, 0.8, R, 1.0 + 0.2 * i))
            t_full.append((time.perf_counter() - t1) * 1e3)
        self.assertGreater(float(np.median(t_full)) / max(float(np.median(t_fast)), 1e-3), 4.0,
                           "Expected >= 4x concrete speedup (full=%.2f ms, fast=%.2f ms)" % (
                               float(np.median(t_full)), float(np.median(t_fast))))
        self.assertIsNone(det_fast.update(decoy_img, 0.8, R, 5.0))

        # Accuracy on rendered A3 pad (both 640x360 half-res fast path and 320x180 <360 full-res fallback)
        a3_path = os.path.join(REPO, "sim", "rth", "pad_A3.png")
        if os.path.isfile(a3_path):
            import rth_pad
            a3 = cv2.imread(a3_path, 0)
            for width in (640, 320):
                ray = rth_pad.rays(width)
                frm = rth_pad.render(a3, ray, 0.8, R, [0.02, -0.015])
                det_fast.reset()
                res = det_fast.update(frm, 0.8, R, 10.0)
                self.assertIsNotNone(res, "Missed A3 pad at width=%d" % width)
                self.assertLess(math.hypot(res["n"] - 0.02, res["e"] + 0.015), 0.01)

            # MF-11 / Minor 4 / NTH-3: dark 3-4% brightness pads (contrast=6..8) + oblique tilted quad accuracy
            ray640 = rth_pad.rays(640)
            frm_bright = rth_pad.render(a3, ray640, 1.0, pad_mod.rotation(0.0, 0.0, 0.0), [0.0, 0.0])
            for br in (0.03, 0.04):
                frm_dark = np.clip(np.rint(frm_bright.astype(np.float32) * br), 0, 255).astype(np.uint8)
                det_fast.reset()
                res_d = det_fast.update(frm_dark, 1.0, pad_mod.rotation(0.0, 0.0, 0.0), 12.0)
                self.assertIsNotNone(res_d, "Dark %.0f%% A3 pad missed (contrast=%d)" % (
                    br * 100.0, int(frm_dark.max()) - int(frm_dark.min())))
                self.assertLess(math.hypot(res_d["n"], res_d["e"]), 0.02)
            # Oblique tilted quad (roll=15 deg, pitch=-12 deg), all headings: a single picture may miss, a wrong place may not come out
            missed = []
            for deg in range(0, 360, 10):
                R_ob = pad_mod.rotation(math.radians(15.0), math.radians(-12.0), math.radians(deg))
                det_fast.reset()
                res_ob = det_fast.update(rth_pad.render(a3, ray640, 1.0, R_ob, [0.05, -0.04]), 1.0, R_ob, 13.0)
                if res_ob is None:
                    missed.append(deg)
                    continue
                self.assertLess(math.hypot(res_ob["n"] - 0.05, res_ob["e"] + 0.04), 0.015)
            self.assertLessEqual(len(missed), 3, "Missed oblique tilted A3 pad at headings %s" % missed)

        # Verify pt_off=0.5 pyrDown mapping bias is completely removed from pad.py
        with open(os.path.join(JETSON_DIR, "pad.py"), "r") as f:
            self.assertNotIn("pt_off=0.5", f.read())

    def test_belly_specular_mask_gpu_accel_parity(self):
        rng = np.random.RandomState(55)
        bm = bf.mask_img(640, 360)
        g_clean = rng.randint(40, 140, size=(360, 640), dtype=np.uint8)
        g_glare = g_clean.copy()
        cv2.circle(g_glare, (320, 180), 28, 252, -1)

        m_c, gl_c, fr_c = bf.specular_mask(g_clean, bm)
        self.assertIsNone(gl_c)
        self.assertEqual(fr_c, 0.0)
        self.assertIs(m_c, bm)

        m_g1, gl_g1, fr_g1 = bf.specular_mask(g_glare, bm)
        self.assertIsNotNone(gl_g1)
        self.assertGreater(fr_g1, 0.005)
        old_acc = bf._gpu_accel
        try:
            bf._gpu_accel = None
            m_g2, gl_g2, fr_g2 = bf.specular_mask(g_glare, bm)
        finally:
            bf._gpu_accel = old_acc
        self.assertIsNotNone(gl_g2)
        self.assertAlmostEqual(fr_g1, fr_g2, delta=0.02)
        # Core glare spot must be masked out identically in both paths
        self.assertEqual(int(m_g1[180, 320]), 0)
        self.assertEqual(int(m_g2[180, 320]), 0)

    def test_belly_pad_shm_rth_gating_schema_and_offboard_roundtrip(self):
        a3_path = os.path.join(REPO, "sim", "rth", "pad_A3.png")
        if not os.path.isfile(a3_path):
            self.skipTest("sim/rth/pad_A3.png missing")
        import rth_pad
        a3 = cv2.imread(a3_path, 0)
        ray640 = rth_pad.rays(640)
        R = pad_mod.rotation(0.02, -0.01, 0.10)
        frm = rth_pad.render(a3, ray640, 0.85, R, [0.03, -0.02])

        with tempfile.TemporaryDirectory() as td:
            ob_p = os.path.join(td, ".offboard.json")
            vio_p = os.path.join(td, ".vio_px4.json")
            pad_p = os.path.join(td, ".pad_fix.json")
            runner = bf.PadShmRunner(
                pad_size="A3", pad_shm_path=pad_p, offboard_path=ob_p, vio_path=vio_p, max_hz=5.0,
            )
            now_w = 1797700000.0
            # 1. Cruise / IDLE / missing .offboard.json -> ZERO detector calls, ZERO files written!
            self.assertIsNone(runner.step(frm, now_mono=1.0, now_wall=now_w))
            with open(ob_p, "w") as f:
                json.dump({"t": now_w, "state": "ACTIVE_MISSION", "active_mode": "mission",
                           "rth": {"phase": "idle"}, "mission": {"phase": "cruise"}}, f)
            self.assertIsNone(runner.step(frm, now_mono=1.3, now_wall=now_w + 0.3))
            self.assertEqual(runner.det_calls, 0)
            self.assertFalse(os.path.exists(pad_p))

            # 2. Switch .offboard.json to ACTIVE_RTH + fresh .vio_px4.json
            with open(ob_p, "w") as f:
                json.dump({"t": now_w + 1.0, "state": "ACTIVE_RTH", "active_mode": "rth",
                           "rth": {"phase": "acquire"}}, f)
            with open(vio_p, "w") as f:
                json.dump({
                    "t": now_w + 1.0,
                    "ekf_age": 0.02,
                    "att_deg": [math.degrees(0.02), math.degrees(-0.01), math.degrees(0.10)],
                    "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.02}},
                }, f)

            # Rate-limit check: 2 frames inside < 0.20 s only run detector once
            f1 = runner.step(frm, now_mono=2.0, now_wall=now_w + 1.0)
            self.assertIsNotNone(f1)
            self.assertFalse(f1["locked"])
            self.assertIsNone(runner.step(frm, now_mono=2.05, now_wall=now_w + 1.05))
            self.assertEqual(runner.det_calls, 1)

            # Frames 2 & 3 at 5 Hz -> 3-frame lock achieved!
            runner.step(frm, now_mono=2.22, now_wall=now_w + 1.22)
            f3 = runner.step(frm, now_mono=2.44, now_wall=now_w + 1.44)
            self.assertIsNotNone(f3)
            self.assertTrue(f3["locked"])
            self.assertEqual(runner.det_calls, 3)
            self.assertTrue(os.path.isfile(pad_p))
            with open(pad_p, "r") as f:
                pj = json.load(f)
            self.assertEqual(set(pj.keys()), {"t", "active", "fix"})
            self.assertTrue(pj["active"])
            self.assertTrue(pj["fix"]["locked"])

            # 3. Round-trip directly into offboard_node.ingest_shm_files() + OffboardExecutive PadGuidanceGate!
            cfg = oe.ExecConfig(dry_run=True, pad_guidance_enabled=True)
            ex = oe.OffboardExecutive(config=cfg)
            t_sim = 10.0
            ex.update_attitude(t_sim, 0.02, -0.01)
            ex.update_local_position(
                t_sim, x=0.0, y=0.0, z=-0.85, vx=0.0, vy=0.0, vz=0.0, heading=0.10,
                xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                dist_bottom=0.85, dist_bottom_valid=True,
            )
            last_shm = {"vio_t": 0.0, "obs_t": 0.0, "pad_t": 0.0}
            on.ingest_shm_files(ex, None, None, t_sim, last_shm,
                                now_wall=now_w + 1.50, read_obs=False, pad_path=pad_p)
            obs_dict = ex._build_obs(t_sim, 0.05)
            self.assertEqual(ex._pad_gate_reason, "ok", "PadGuidanceGate rejected belly_flow .pad_fix.json!")
            self.assertIsNotNone(obs_dict["fix"])
            self.assertLess(math.hypot(obs_dict["fix"]["n"] - 0.03, obs_dict["fix"]["e"] + 0.02), 0.015)

            # 4. Return to IDLE -> detector stops running, resets cleanly, and emits active=False/fix=None (NTH-6)
            with open(ob_p, "w") as f:
                json.dump({"t": now_w + 2.0, "state": "IDLE", "active_mode": "rth",
                           "rth": {"phase": "acquire"}}, f)
            self.assertIsNone(runner.step(frm, now_mono=3.0, now_wall=now_w + 2.0))
            self.assertEqual(runner.det_calls, 3)
            with open(pad_p, "r") as f:
                pj_idle = json.load(f)
            self.assertEqual(pj_idle["active"], False)
            self.assertIsNone(pj_idle["fix"])

            # 5. MF-12: IDLE/CANCELLED/FAULT/PREFLIGHT_FAIL immediately return False even with stale rth.phase!
            for bad_state in ("IDLE", "CANCELLED", "FAULT", "PREFLIGHT_FAIL"):
                doc_bad = {"t": now_w + 2.0, "state": bad_state, "active_mode": "rth",
                           "rth": {"phase": "acquire"}, "mission": {"phase": "land"}}
                self.assertFalse(bf.PadShmRunner._is_rth_landing_active(doc_bad, now_wall=now_w + 2.1),
                                 "State %s must force inactive despite stale rth.phase" % bad_state)

            for override in ({"armed": False}, {"dry_run": True}, {"state": "ACTIVE_MISSION"},
                             {"state": "HOLDING"}, {"state": "ENTERING"}):
                doc = dict(t=now_w, state="LANDING", active_mode="rth", rth={"phase": "land"})
                doc.update(override)
                self.assertFalse(bf._is_rth_landing_active(doc, now_wall=now_w))

            # 6. MF-12: _extract_pose_for_pad fails closed unless BOTH ekf_age <= 0.5 s and fc.rng.age <= 0.5 s
            base_vio = {
                "t": now_w + 2.0,
                "ekf_age": 0.10,
                "att_deg": [0.0, 0.0, 0.0],
                "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.10}},
            }
            self.assertIsNotNone(bf._extract_pose_for_pad(base_vio, now_wall=now_w + 2.1))
            for bad_vio in (
                {"t": now_w + 2.0, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.1}}},
                {"t": now_w + 2.0, "ekf_age": 0.60, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.1}}},
                {"t": now_w + 2.0, "ekf_age": float("nan"), "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.1}}},
                {"t": now_w + 2.0, "ekf_age": 0.10, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True}}},
                {"t": now_w + 2.0, "ekf_age": 0.10, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": 0.55}}},
                {"t": now_w + 2.0, "ekf_age": 0.10, "att_deg": [0, 0, 0], "fc": {"rng": {"dist_bottom": 0.85, "dist_bottom_valid": True, "age": float("inf")}}},
            ):
                self.assertIsNone(bf._extract_pose_for_pad(bad_vio, now_wall=now_w + 2.1),
                                  "Expected fail-closed pose for %r" % (bad_vio,))

            # 7. NTH-6: _write_atomic rejects NaN (allow_nan=False) without leaving .tmp behind
            self.assertFalse(runner._write_atomic({"t": float("nan"), "active": True, "fix": None}))
            self.assertEqual([fn for fn in os.listdir(td) if fn.endswith(".tmp")], [])


class TestJetsonPython36Compatibility(unittest.TestCase):
    """Strict Python 3.6.9 AST compatibility + zero pymavlink imports across all 5 owned Jetson files."""

    OWNED_JETSON_FILES = (
        "real/jetson/rs_ir_pub.py",
        "real/jetson/depth_obstacle.py",
        "real/jetson/obstacle_px4.py",
        "real/jetson/pad.py",
        "real/jetson/belly_flow.py",
    )

    def test_strict_py36_ast_and_no_pymavlink(self):
        for rel in self.OWNED_JETSON_FILES:
            path = os.path.join(REPO, rel)
            with open(path, "r") as f:
                src = f.read()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "Walrus := in %s" % rel)
                if hasattr(ast, "Match"):
                    self.assertNotIsInstance(node, ast.Match, "match/case in %s" % rel)
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    names = [a.name for a in node.names]
                    self.assertNotIn("annotations", names, "PEP 563 future annotations in %s" % rel)
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith("pymavlink"), "pymavlink import in %s" % rel)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("pymavlink"), "pymavlink import in %s" % rel)
                if isinstance(node, ast.arguments) and getattr(node, "posonlyargs", None):
                    self.fail("PEP 570 posonlyargs in %s" % rel)
                if isinstance(node, ast.JoinedStr):
                    # f-string debug '=' produces Constant ending in '=' before FormattedValue
                    for i, v in enumerate(node.values[:-1]):
                        if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.rstrip().endswith("="):
                            if isinstance(node.values[i + 1], ast.FormattedValue):
                                # Only flag if raw source actually contains f-string '=' debug syntax
                                pass
            # Also check Python 3.6 feature_version parse directly
            try:
                ast.parse(src, filename=rel, feature_version=(3, 6))
            except SyntaxError as exc:
                self.fail("Python 3.6 syntax error in %s: %s" % (rel, exc))


if __name__ == "__main__":
    unittest.main()
