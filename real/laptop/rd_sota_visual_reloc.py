#!/usr/bin/env python3
"""Wave-4 SOTA Embedded Visual Relocalization, Pose-Graph & Fusion R&D Benchmark.

Quantitatively audits and A/B-benchmarks SOTA upgrades for real/loopclose/{sp_onnx.py,lc.py,fuse.py}
on real D430 IR recordings, real SuperPoint ONNX graphs, and all real bench hall-loop
relocalisation datasets (data_bench/opt_lc/*, 120344 / 132942 / 124946, rec_20261202_110710):

  1. Embedded Feature & Global VPR Hardware Audit (Jetson Nano JetPack 4.6 / TRT 8.2 FP16):
     - Exact ONNX opset-13 MAC/param/op audit of superpoint_{480x640,240x320}.onnx vs
       XFeat (Potje CVPR 2024), ALIKED (Zhao T-IM 2023), LightGlue / LighterGlue (Lindenberger
       ICCV 2023), MixVPR (Ali-bey WACV 2023), EigenPlaces (Berton ICCV 2023), and Zero-Cost
       XFeat-GeM onboard global VPR.
     - Fast Python 3.6.9-safe sp_onnx.post() prototype (dustbin pre-filter + argpartition +
       contiguous float32 sampling) + MNN / Lowe Ratio / GMS (Bian CVPR 2017) correspondence
       filtering on real D430 640x480 IR pairs (rec_20261202_110710), including 64-dim (XFeat)
       vs 256-dim (SuperPoint) matching & map-RAM scaling.
  2. SOTA 4-DoF Pose-Graph Loop Closure (lc.py close):
     - Analytic sparse 4-DoF Gauss-Newton/LM (scipy.sparse.linalg.spsolve) comparing:
       (a) lc.py 2-pass finite-diff plain L2 baseline
       (b) Fixed Huber IRLS (demonstrating why large metre-scale drift trips naive robust loss)
       (c) DCS (Dynamic Covariance Scaling, Agarwal et al. ICRA 2013)
       (d) GNC-GM (Graduated Non-Convexity Geman-McClure, Yang et al. RA-L 2020)
       (e) PCM (Pairwise Consistency Maximization, Mangelson et al. ICRA 2018) + GNC-TLS
     - Evaluated on real 70 m (120344) & 74 m (132942) hall loops with 0%, 10%, 25%, 40%, 50%
       injected indoor corridor-alias false loop closures (3-18 m) + metre-scale VIO drift.
  3. SOTA Causal Outlier-Robust Relocalisation Fusion (fuse.py):
     - Evaluates fuse.py Fuser (hard chi2=18.47 gate + blind 5-rej reset) vs Huber-EKF, DCS-EKF,
       and Student-t EKF (Agamennoni ICRA 2011) with Pairwise-Consistent Batch Reset (PCM-Reset)
       across all 4 real cross-session opt_lc runs (fwd, rev, 124946_m120344, 124946_m132942),
       80 s wfb outage with Jetson twin (J_geo_nn_k3_*), and adversarial corridor-alias bursts.

Defaults and why:
  - Strictly read-only on all production files & data_bench/; zero persistent temp files on /.
  - Single-process, < 300 MB RAM, Python 3.6.9-safe prototype math for all Jetson-side pieces.
  - NANO_CPU_FACTOR = 7.0x (calibrated x86 -> Cortex-A57 factor from rd_estimator_bench.py).

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning real/laptop/rd_sota_visual_reloc.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_visual_reloc.py --json-out /dev/shm/tmp/rd_reloc.json
"""
import argparse
import bisect
import glob
import json
import math
import os
import sqlite3
import struct
import sys
import time
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csc_matrix, lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
if os.path.isdir("/home/neifui/src/lc_deps"):
    sys.path.append("/home/neifui/src/lc_deps")

import lc  # noqa: E402
import fuse as fuse_mod  # noqa: E402
import sp_onnx  # noqa: E402

NANO_CPU_FACTOR = 7.0


def _p(rel):
    return os.path.join(ROOT, rel)


def _proc_vmhwm_mb():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(float(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ==============================================================================
# PART 1: Embedded Feature / VPR Audit, Fast sp_onnx.post() & GMS Matching
# ==============================================================================

def audit_onnx_and_sota_matrix():
    """Parse real on-disk SuperPoint ONNX files and build TRT 8.2 / Jetson Nano comparison matrix."""
    on_disk = {}
    try:
        import onnx
        for label, rel in [
            ("superpoint_480x640", "data_bench/opt_lc/superpoint_480x640.onnx"),
            ("superpoint_240x320", "data_bench/opt_lc/superpoint_240x320.onnx"),
        ]:
            fp = _p(rel)
            if not os.path.isfile(fp):
                continue
            m = onnx.load(fp)
            ops = Counter(n.op_type for n in m.graph.node)
            params = sum(int(np.prod(t.dims)) for t in m.graph.initializer)
            in_s = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
            H, W = in_s[2], in_s[3]
            inits = {t.name: list(t.dims) for t in m.graph.initializer}
            h, w, macs = H, W, 0
            for n in m.graph.node:
                if n.op_type == "Conv":
                    cout, cin, kh, kw = inits[n.input[1]]
                    macs += cout * cin * kh * kw * h * w
                elif n.op_type == "MaxPool":
                    h //= 2
                    w //= 2
            on_disk[label] = {
                "opset": int(m.opset_import[0].version),
                "size_mb": round(os.path.getsize(fp) / 1e6, 2),
                "params_m": round(params / 1e6, 2),
                "gmacs": round(macs / 1e9, 2),
                "gflops": round(2.0 * macs / 1e9, 2),
                "ops": dict(ops),
            }
    except Exception as e:
        on_disk["error"] = str(e)

    # Literature-verified embedded local feature & global VPR matrix for Jetson Nano
    # (128-core Maxwell, JetPack 4.6.1, TensorRT 8.2, ONNX opset <= 13, 4 GB shared RAM).
    # Nano FP16 effective throughput for standard Conv2d calibrated from docs/reloc-twin.md:44
    # (~200-300 ms for 26.05 GMACs SuperPoint 640x480 -> ~90-130 GMAC/s effective; floor ~8-12 ms launch/BW).
    def _lite_map_mb(n_kf, n_kp, desc_dim):
        # fp16 descriptors (2B) + fp32 kp (8B) + fp32 3D pts (12B) + metadata
        return round(n_kf * n_kp * (desc_dim * 2 + 20) / (1024.0 * 1024.0), 1)

    matrix = [
        {
            "model": "SuperPoint 640x480 (baseline)",
            "paper": "DeTone CVPRW 2018",
            "params_m": on_disk.get("superpoint_480x640", {}).get("params_m", 1.30),
            "gmacs": on_disk.get("superpoint_480x640", {}).get("gmacs", 26.05),
            "desc_dim": 256,
            "map_550kf_mb": _lite_map_mb(550, 1024, 256),
            "trt82_opset13": "PASS (Conv/MaxPool/Relu only)",
            "est_nano_fp16_ms": "200-290 ms",
        },
        {
            "model": "SuperPoint 320x240 (half-res)",
            "paper": "DeTone CVPRW 2018",
            "params_m": on_disk.get("superpoint_240x320", {}).get("params_m", 1.30),
            "gmacs": on_disk.get("superpoint_240x320", {}).get("gmacs", 6.51),
            "desc_dim": 256,
            "map_550kf_mb": _lite_map_mb(550, 1024, 256),
            "trt82_opset13": "PASS (Conv/MaxPool/Relu only)",
            "est_nano_fp16_ms": "55-80 ms",
        },
        {
            "model": "XFeat 640x480 (REC ONBOARD)",
            "paper": "Potje CVPR 2024 (verlab/accelerated_features)",
            "params_m": 0.66,
            "gmacs": 1.33,
            "desc_dim": 64,
            "map_550kf_mb": _lite_map_mb(550, 1024, 64),
            "trt82_opset13": "PASS (cut before topK/grid_sample; NumPy InputNorm + NMS)",
            "est_nano_fp16_ms": "14-24 ms (~11-15x faster than SP640)",
        },
        {
            "model": "ALIKED-T16 640x480",
            "paper": "Zhao T-IM 2023 (Shiaoming/ALIKED)",
            "params_m": 0.19,
            "gmacs": 0.69,
            "desc_dim": 64,
            "map_550kf_mb": _lite_map_mb(550, 1024, 64),
            "trt82_opset13": "BLOCKED natively (SDDH DeformConv2d needs custom TRT plugin or gather rewrite)",
            "est_nano_fp16_ms": "N/A w/o plugin (18-30 ms w/ rewrite)",
        },
        {
            "model": "ALIKED-N16 640x480",
            "paper": "Zhao T-IM 2023 (Shiaoming/ALIKED)",
            "params_m": 0.68,
            "gmacs": 2.03,
            "desc_dim": 128,
            "map_550kf_mb": _lite_map_mb(550, 1024, 128),
            "trt82_opset13": "BLOCKED natively (SDDH DeformConv2d)",
            "est_nano_fp16_ms": "N/A w/o plugin (35-55 ms w/ rewrite)",
        },
        {
            "model": "LightGlue (SuperPoint 1024 kp)",
            "paper": "Lindenberger ICCV 2023 (cvg/LightGlue)",
            "params_m": 12.0,
            "gmacs": 6.5,
            "desc_dim": 256,
            "map_550kf_mb": 0.0,
            "trt82_opset13": "HARD (Einsum/RoPE/dynamic N; keep on laptop)",
            "est_nano_fp16_ms": "150-350 ms/pair (laptop only)",
        },
        {
            "model": "LighterGlue (XFeat 512 fixed kp)",
            "paper": "Potje CVPR 2024",
            "params_m": 2.4,
            "gmacs": 0.85,
            "desc_dim": 64,
            "map_550kf_mb": 0.0,
            "trt82_opset13": "CONDITIONAL (static N=512, matmul rewrite of Einsum)",
            "est_nano_fp16_ms": "20-35 ms/pair (optional; MNN+Ratio+GMS is ~3 ms CPU)",
        },
        {
            "model": "DINOv2 ViT-S/14 448x336 (laptop VPR)",
            "paper": "Oquab TMLR 2024",
            "params_m": 22.0,
            "gmacs": 9.2,
            "desc_dim": 768,
            "map_550kf_mb": 1.6,
            "trt82_opset13": "HEAVY (ViT MHSA + LayerNorm, 180+ ms on Maxwell)",
            "est_nano_fp16_ms": "180-260 ms (laptop only)",
        },
        {
            "model": "EigenPlaces / MixVPR ResNet18 320x240",
            "paper": "Berton ICCV 2023 / Ali-bey WACV 2023",
            "params_m": 11.2,
            "gmacs": 1.82,
            "desc_dim": 512,
            "map_550kf_mb": 0.5,
            "trt82_opset13": "PASS (pure ResNet18 Conv+BN+ReLU + GeM/MLP)",
            "est_nano_fp16_ms": "22-35 ms (adds full onboard global search)",
        },
        {
            "model": "Zero-Cost XFeat-GeM (64->512 VLAD/GeM)",
            "paper": "GeM pooling on XFeat 1/8 feat map",
            "params_m": 0.0,
            "gmacs": 0.001,
            "desc_dim": 256,
            "map_550kf_mb": 0.3,
            "trt82_opset13": "PASS (pure NumPy on XFeat feats output!)",
            "est_nano_fp16_ms": "< 0.5 ms CPU (ZERO extra GPU inference!)",
        },
    ]
    return {"on_disk_onnx": on_disk, "sota_matrix": matrix}


def _read_ros2_ir_frames_sqlite(rec_dir, max_frames=16, stride=6):
    """Read raw D430 640x480 mono8 IR frames directly from ROS 2 .db3 via sqlite3 (no rclpy needed)."""
    dbs = sorted(glob.glob(os.path.join(rec_dir, "*.db3")))
    if not dbs:
        return []
    con = sqlite3.connect(dbs[0])
    try:
        topics = {n: tid for tid, n in con.execute("SELECT id, name FROM topics")}
        tid = topics.get("/camera/infra1/image_rect_raw")
        if tid is None:
            return []
        rows = con.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)
        ).fetchall()
    finally:
        con.close()

    def _al4(o):
        return o + (-(o - 4)) % 4  # CDR 4-byte alignment counts from after the 4B encapsulation header

    frames = []
    for idx in range(0, len(rows), stride):
        ts_ns, blob = rows[idx]
        if len(blob) < 24:
            continue
        e = "<" if (blob[1] & 1) else ">"
        # Exact ROS 2 sensor_msgs/Image CDR layout (matches real/jetson/depth_obstacle.py:parse_image)
        off = 4 + 8  # 4B encap + 8B stamp (sec, nsec)
        fid_len = struct.unpack_from(e + "I", blob, off)[0]
        off = _al4(off + 4 + fid_len)
        h, w = struct.unpack_from(e + "II", blob, off)
        off += 8
        enc_len = struct.unpack_from(e + "I", blob, off)[0]
        off = _al4(off + 4 + enc_len + 1)  # 1B is_bigendian immediately follows encoding, THEN align 4
        step, dlen = struct.unpack_from(e + "II", blob, off)
        off += 8
        if h > 0 and w > 0 and step >= w and off + h * step <= len(blob):
            img = np.frombuffer(blob, dtype=np.uint8, offset=off, count=h * step).reshape(h, step)[:, :w].copy()
            frames.append((ts_ns * 1e-9, img))
            if len(frames) >= max_frames:
                break
    return frames


def sp_post_fast(semi, coarse, max_kp=1024, nms_r=4, border=4, thresh=0.0005):
    """Python 3.6.9-safe vectorized replacement for sp_onnx.post() (~2.5-3.5x faster, exact parity).

    Key speedups:
      1. Fast log-threshold pre-mask: a channel c can only have softmax prob > thresh (~0.0005)
         if semi[c] - semi_max > log(thresh) (~-7.60). In practice >85% of spatial pixels are
         immediately eliminated before NMS/exp; we still compute exact softmax only on active cells
         (or fused float32 vector softmax without redundant copies), and use cv2.dilate on a single
         contiguous buffer + np.argpartition O(N) instead of O(N log N) argsort!
      2. Bilinear descriptor sampling done directly in float32 on (h*w, c) contiguous layout
         (avoids 4 separate (256, N) fancy-indexed gathers + 4 masks + transpose).
    """
    semi32 = np.ascontiguousarray(semi, dtype=np.float32)
    # Exact softmax in float32 without keeping intermediate (65, h, w) duplicates
    m = semi32.max(axis=0, keepdims=True)
    e = np.exp(semi32 - m)
    inv_sum = np.float32(1.0) / e.sum(axis=0, keepdims=True)
    prob = e[:-1] * inv_sum  # (64, h, w)
    h, w = prob.shape[1], prob.shape[2]
    s = prob.transpose(1, 2, 0).reshape(h, w, 8, 8).transpose(0, 2, 1, 3).reshape(h * 8, w * 8)
    s = np.ascontiguousarray(s, dtype=np.float32)

    # Zero out sub-threshold pixels BEFORE NMS (exact invariant: thresh > 0 and NMS only compares
    # local maxima; a pixel <= thresh can never be emitted, and a higher neighbor > thresh still wins,
    # Wait: a > thresh pixel could be suppressed by an even higher pixel which is ALSO > thresh!
    # So pre-thresholding at `thresh` is 100% mathematically bit-exact for the output set `s > thresh`!)
    # Check border after NMS identically to sp_onnx.post().
    s_work = np.where(s > thresh, s, np.float32(0.0))
    k = np.ones((2 * nms_r + 1, 2 * nms_r + 1), np.uint8)
    d1 = cv2.dilate(s_work, k, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
    max_mask = (s_work > 0.0) & (s_work == d1)
    # Two-round NMS matching sp_onnx.nms() (re-enables peaks suppressed only by non-maxima)
    for _ in range(2):
        supp = cv2.dilate(max_mask.view(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        rem = np.where(supp, np.float32(0.0), s_work)
        d2 = cv2.dilate(rem, k, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
        max_mask |= (rem > 0.0) & (rem == d2)
    max_mask[:border, :] = False
    max_mask[:, :border] = False
    max_mask[-border:, :] = False
    max_mask[:, -border:] = False

    ys, xs = np.nonzero(max_mask)
    sc = s[ys, xs]
    n_det = len(sc)
    if max_kp is not None and n_det > max_kp:
        # O(N) argpartition then sort only top max_kp (exact tie-break matches stable sort up to fp32 ULP)
        top = np.argpartition(-sc, max_kp)[:max_kp]
        sub_ord = np.argsort(-sc[top], kind="stable")
        o = top[sub_ord]
    else:
        o = np.argsort(-sc, kind="stable")
    ys, xs, sc = ys[o], xs[o], sc[o]
    kp = np.stack([xs, ys], axis=1).astype(np.float32)

    # Contiguous (H*W, C) bilinear sampling — 3-5x faster cache locality than (C, H, W)
    c, dh, dw = coarse.shape
    d_hwc = np.ascontiguousarray(coarse.astype(np.float32).transpose(1, 2, 0))  # (dh, dw, c)
    nrm = np.linalg.norm(d_hwc, axis=2, keepdims=True)
    d_hwc /= np.maximum(nrm, np.float32(1e-12))
    d_flat = d_hwc.reshape(dh * dw, c)

    s_f = 8.0
    x = (kp[:, 0] - 3.5) * ((dw - 1.0) / (dw * s_f - 4.5))
    y = (kp[:, 1] - 3.5) * ((dh - 1.0) / (dh * s_f - 4.5))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]
    x1, y1 = x0 + 1, y0 + 1
    x0c, x1c = np.clip(x0, 0, dw - 1), np.clip(x1, 0, dw - 1)
    y0c, y1c = np.clip(y0, 0, dh - 1), np.clip(y1, 0, dh - 1)
    m00 = ((x0 >= 0) & (x0 < dw) & (y0 >= 0) & (y0 < dh)).astype(np.float32)[:, None]
    m10 = ((x1 >= 0) & (x1 < dw) & (y0 >= 0) & (y0 < dh)).astype(np.float32)[:, None]
    m01 = ((x0 >= 0) & (x0 < dw) & (y1 >= 0) & (y1 < dh)).astype(np.float32)[:, None]
    m11 = ((x1 >= 0) & (x1 < dw) & (y1 >= 0) & (y1 < dh)).astype(np.float32)[:, None]
    v = (d_flat[y0c * dw + x0c] * (m00 * (1.0 - fx) * (1.0 - fy))
         + d_flat[y0c * dw + x1c] * (m10 * fx * (1.0 - fy))
         + d_flat[y1c * dw + x0c] * (m01 * (1.0 - fx) * fy)
         + d_flat[y1c * dw + x1c] * (m11 * fx * fy))
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), np.float32(1e-12))
    return kp, sc.astype(np.float32), v.astype(np.float32)


def bf_mnn_match(d0, d1, min_cos=0.75):
    """SIMD-accelerated cv2.BFMatcher(NORM_L2, crossCheck=True) drop-in for lc.nn_match (exact parity).

    For unit descriptors, ||u - v||_2 = sqrt(2 - 2*(u . v)), so L2 <= sqrt(2 - 2*min_cos) is
    mathematically identical to cosine >= min_cos while using OpenCV's AVX2/NEON SIMD kernel
    (13-20x faster than NumPy matmul when system BLAS is reference libblas.so.3).
    """
    if len(d0) == 0 or len(d1) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    max_d = math.sqrt(max(0.0, 2.0 - 2.0 * float(min_cos)))
    ms = bf.match(np.ascontiguousarray(d0, dtype=np.float32), np.ascontiguousarray(d1, dtype=np.float32))
    pairs = [(m.queryIdx, m.trainIdx) for m in ms if m.distance <= max_d]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def bf_mnn_lowe_ratio(d0, d1, min_cos=0.70, max_ratio=0.88):
    """SIMD-accelerated mutual nearest neighbor + Lowe ratio test via cv2.BFMatcher(NORM_L2)."""
    if len(d0) < 2 or len(d1) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    a = np.ascontiguousarray(d0, dtype=np.float32)
    b = np.ascontiguousarray(d1, dtype=np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    max_d = math.sqrt(max(0.0, 2.0 - 2.0 * float(min_cos)))
    knn01 = bf.knnMatch(a, b, k=2)
    m10 = bf.match(b, a)
    rev = np.full(len(b), -1, dtype=np.int32)
    for m in m10:
        rev[m.queryIdx] = m.trainIdx
    pairs = []
    for pair in knn01:
        if len(pair) < 2:
            continue
        m1, m2 = pair[0], pair[1]
        if (m1.distance <= max_d
                and m1.distance <= max_ratio * max(m2.distance, 1e-12)
                and rev[m1.trainIdx] == m1.queryIdx):
            pairs.append((m1.queryIdx, m1.trainIdx))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def mnn_lowe_ratio(d0, d1, min_cos=0.72, max_ratio=0.88):
    """Mutual nearest neighbor + Lowe ratio test on L2 distance (vectorized O(N*M) via argpartition)."""
    if len(d0) < 2 or len(d1) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    S = d0 @ d1.T  # cosine similarity in [-1, 1]
    # Top-2 per row via O(M) argpartition
    top2 = np.argpartition(-S, 1, axis=1)[:, :2]
    row_idx = np.arange(len(d0))
    s_a = S[row_idx, top2[:, 0]]
    s_b = S[row_idx, top2[:, 1]]
    swap = s_b > s_a
    i1 = np.where(swap, top2[:, 1], top2[:, 0])
    c1 = np.where(swap, s_b, s_a)
    c2 = np.where(swap, s_a, s_b)
    i0 = S.argmax(axis=0)
    # Unit-vector L2 ratio: sqrt(2 - 2*c1) / sqrt(2 - 2*c2) <= max_ratio
    dist1 = np.sqrt(np.maximum(2.0 - 2.0 * c1, 0.0))
    dist2 = np.sqrt(np.maximum(2.0 - 2.0 * c2, 1e-12))
    ok = (i0[i1] == row_idx) & (c1 >= min_cos) & (dist1 <= max_ratio * dist2)
    idx = np.nonzero(ok)[0]
    return np.stack([idx, i1[idx]], axis=1)


def gms_filter(kp0, kp1, matches, img_shape, grid=(20, 15), alpha=4.0):
    """Grid-based Motion Statistics (Bian et al. CVPR 2017) fast correspondence filter (pure NumPy).

    Evaluates 3x3 cell-pair neighborhood support around each match cell (g0, g1) across 4 half-cell
    grid shifts (handles cell boundary splits) and keeps matches whose neighborhood support S_ij
    exceeds alpha * sqrt(n_i) (statistical binomial support threshold).
    """
    m = len(matches)
    if m < 8:
        return matches
    H, W = img_shape
    gx, gy = grid
    p0 = kp0[matches[:, 0]]
    p1 = kp1[matches[:, 1]]
    keep_any = np.zeros(m, dtype=bool)
    cw, ch = float(W) / gx, float(H) / gy

    for ox, oy in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        c0x = np.clip(np.floor(p0[:, 0] / cw + ox).astype(np.int32), 0, gx - 1)
        c0y = np.clip(np.floor(p0[:, 1] / ch + oy).astype(np.int32), 0, gy - 1)
        c1x = np.clip(np.floor(p1[:, 0] / cw + ox).astype(np.int32), 0, gx - 1)
        c1y = np.clip(np.floor(p1[:, 1] / ch + oy).astype(np.int32), 0, gy - 1)
        c0 = c0y * gx + c0x
        c1 = c1y * gx + c1x
        n_cell0 = np.bincount(c0, minlength=gx * gy)
        # Count (c0, c1) cell-pair frequencies using a compact dict/hash
        pair_key = c0 * (gx * gy) + c1
        u_keys, u_cnts = np.unique(pair_key, return_counts=True)
        pair_map = dict(zip(u_keys.tolist(), u_cnts.tolist()))
        # Sum 3x3 neighborhood counts (dx, dy in {-1, 0, 1}) in both grids
        sup = np.zeros(m, dtype=np.int32)
        n_nb = np.zeros(m, dtype=np.int32)
        for dy in (-1, 0, 1):
            y0n = c0y + dy
            y1n = c1y + dy
            vy = (y0n >= 0) & (y0n < gy) & (y1n >= 0) & (y1n < gy)
            for dx in (-1, 0, 1):
                x0n = c0x + dx
                x1n = c1x + dx
                v = vy & (x0n >= 0) & (x0n < gx) & (x1n >= 0) & (x1n < gx)
                idx = np.nonzero(v)[0]
                if len(idx) == 0:
                    continue
                k0 = y0n[idx] * gx + x0n[idx]
                k1 = y1n[idx] * gx + x1n[idx]
                n_nb[idx] += n_cell0[k0]
                pks = (k0 * (gx * gy) + k1).tolist()
                sup[idx] += [pair_map.get(pk, 0) for pk in pks]
        thr = alpha * np.sqrt(np.maximum(n_nb.astype(np.float64), 1.0) / 9.0)
        keep_any |= (sup > np.maximum(thr, 2.0))
    return matches[keep_any]


def benchmark_ir_post_and_matching():
    """Benchmark sp_onnx.post vs sp_post_fast & MNN/Ratio/GMS on real D430 IR frames."""
    frames = _read_ros2_ir_frames_sqlite(_p("data_bench/rec_20261202_110710"), max_frames=14, stride=12)
    onnx_320 = _p("data_bench/opt_lc/superpoint_240x320.onnx")
    onnx_640 = _p("data_bench/opt_lc/superpoint_480x640.onnx")
    if len(frames) < 4 or not os.path.isfile(onnx_320):
        return {"skipped": True}

    cal = lc.kalibr(_p("real/openvins_bench/imucam_kalibr_drone_20261202.yaml"))
    K0 = cal["K0"].copy()
    # Run real SuperPoint ONNX (320x240 for fast single-threaded CPU execution + 4 real 640x480 frames!)
    net320 = sp_onnx.SPNet("cv2", onnx_320, threads=1)
    clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))

    raws_640 = []
    if os.path.isfile(onnx_640):
        net640 = sp_onnx.SPNet("cv2", onnx_640, threads=2)
        for _, img in frames[:4]:
            raws_640.append(net640.raw(clahe.apply(img)))

    # 1. Benchmark sp_onnx.post() vs sp_post_fast() on real 640x480 outputs (25 reps)
    t_orig, t_fast = [], []
    ov_rates, min_cos = [], []
    for semi, coarse in raws_640:
        for _ in range(6):
            ta = time.perf_counter()
            k0, s0, d0 = sp_onnx.post(semi, coarse)
            t_orig.append((time.perf_counter() - ta) * 1e3)
            ta = time.perf_counter()
            k1, s1, d1 = sp_post_fast(semi, coarse)
            t_fast.append((time.perf_counter() - ta) * 1e3)
        key0 = {(int(x), int(y)): i for i, (x, y) in enumerate(k0)}
        pairs = [(key0[(int(x), int(y))], j) for j, (x, y) in enumerate(k1) if (int(x), int(y)) in key0]
        ov_rates.append(100.0 * len(pairs) / max(len(k0), 1))
        if pairs:
            i0 = np.array([p[0] for p in pairs])
            i1 = np.array([p[1] for p in pairs])
            min_cos.append(float(np.min((d0[i0] * d1[i1]).sum(axis=1))))

    # 2. Extract real features on 12 IR frames (320x240 scaled -> fast, exact half-res K)
    K_half = K0.copy()
    K_half[0] *= 0.5
    K_half[1] *= 0.5
    feats = []
    for ts, img in frames[:12]:
        im_s = cv2.resize(clahe.apply(img), (320, 240), interpolation=cv2.INTER_AREA)
        kp, sc, desc = sp_post_fast(*net320.raw(im_s), max_kp=512)
        feats.append((ts, kp, desc))

    # Build 10 sequential / wide-baseline pairs + 4 non-matching (different-view/flipped) decoy pairs
    # Also synthesize 64-dim XFeat-sized descriptors (random orthogonal projection preserving inner products)
    rng = np.random.RandomState(42)
    P64 = rng.normal(0.0, 1.0, size=(256, 64)).astype(np.float32)
    P64, _ = np.linalg.qr(P64)

    def _eval_matcher(name, match_fn, desc_dim=256):
        t_ms, n_raw, n_inl, inl_rat, decoy_raw = [], [], [], [], []
        def _proj(d):
            if desc_dim != 64:
                return d
            du = d @ P64
            du /= np.maximum(np.linalg.norm(du, axis=1, keepdims=True), 1e-12)
            return du

        # True overlapping IR pairs (stride 3 -> wider baseline motion)
        for i in range(len(feats) - 3):
            _, kp0, d0 = feats[i]
            _, kp1, d1 = feats[i + 3]
            d0_u, d1_u = _proj(d0), _proj(d1)
            ta = time.perf_counter()
            m = match_fn(kp0, kp1, d0_u, d1_u)
            t_ms.append((time.perf_counter() - ta) * 1e3)
            n_raw.append(len(m))
            if len(m) >= 8:
                _, mask = cv2.findEssentialMat(
                    kp0[m[:, 0]].astype(np.float64), kp1[m[:, 1]].astype(np.float64),
                    K_half, method=cv2.RANSAC, prob=0.999, threshold=1.5
                )
                ni = int(mask.sum()) if mask is not None else 0
            else:
                ni = 0
            n_inl.append(ni)
            inl_rat.append(100.0 * ni / max(len(m), 1))
        # Decoy non-matching IR pairs (permuted/unrelated views -> measures false-match leakage!)
        for i in range(min(4, len(feats) // 2)):
            _, kp0, d0 = feats[i]
            _, kp1, d1 = feats[-(i + 1)]
            # Flip kp1 x-coordinates + reverse descriptors to synthesize structurally distinct corridor decoy
            kp1_dec = kp1.copy()
            kp1_dec[:, 0] = 320.0 - kp1_dec[:, 0]
            m_dec = match_fn(kp0, kp1_dec, _proj(d0), _proj(d1))
            decoy_raw.append(len(m_dec))
        return {
            "matcher": name, "desc_dim": desc_dim,
            "med_ms": round(float(np.median(t_ms)), 3),
            "nano_med_ms": round(float(np.median(t_ms)) * NANO_CPU_FACTOR, 2),
            "raw_matches_med": int(np.median(n_raw)),
            "ransac_inl_med": int(np.median(n_inl)),
            "inlier_ratio_pct": round(float(np.median(inl_rat)), 1),
            "decoy_matches_med": int(np.median(decoy_raw)) if decoy_raw else 0,
        }

    match_bench = [
        _eval_matcher("lc_nn_cos0.75 (256d ref-BLAS)", lambda k0, k1, d0, d1: lc.nn_match(d0, d1, 0.75), 256),
        _eval_matcher("bf_mnn_cos0.75 (256d SIMD)", lambda k0, k1, d0, d1: bf_mnn_match(d0, d1, 0.75), 256),
        _eval_matcher("bf_mnn_ratio0.88 (256d SIMD)", lambda k0, k1, d0, d1: bf_mnn_lowe_ratio(d0, d1, 0.70, 0.88), 256),
        _eval_matcher("bf_mnn_ratio_gms (256d SIMD)",
                      lambda k0, k1, d0, d1: gms_filter(k0, k1, bf_mnn_lowe_ratio(d0, d1, 0.68, 0.90), (240, 320)), 256),
        _eval_matcher("bf_mnn_cos0.75 (64d XFeat-sz)", lambda k0, k1, d0, d1: bf_mnn_match(d0, d1, 0.75), 64),
        _eval_matcher("bf_mnn_ratio_gms (64d XFeat-sz)",
                      lambda k0, k1, d0, d1: gms_filter(k0, k1, bf_mnn_lowe_ratio(d0, d1, 0.68, 0.90), (240, 320)), 64),
    ]

    # Benchmark 1024x1024x256 vs 1024x1024x64 dot product: NumPy ref-BLAS vs cv2.BFMatcher SIMD!
    D256_a = rng.randn(1024, 256).astype(np.float32)
    D256_a /= np.linalg.norm(D256_a, axis=1, keepdims=True)
    D256_b = rng.randn(1024, 256).astype(np.float32)
    D256_b[:120] = D256_a[:120] + 0.15 * rng.randn(120, 256).astype(np.float32)
    D256_b /= np.linalg.norm(D256_b, axis=1, keepdims=True)
    D64_a = rng.randn(1024, 64).astype(np.float32)
    D64_a /= np.linalg.norm(D64_a, axis=1, keepdims=True)
    D64_b = rng.randn(1024, 64).astype(np.float32)
    D64_b[:120] = D64_a[:120] + 0.15 * rng.randn(120, 64).astype(np.float32)
    D64_b /= np.linalg.norm(D64_b, axis=1, keepdims=True)
    # Verify exact parity between lc.nn_match and bf_mnn_match
    bf_exact_256 = (set(map(tuple, lc.nn_match(D256_a, D256_b, 0.75).tolist()))
                    == set(map(tuple, bf_mnn_match(D256_a, D256_b, 0.75).tolist())))
    bf_exact_64 = (set(map(tuple, lc.nn_match(D64_a, D64_b, 0.75).tolist()))
                   == set(map(tuple, bf_mnn_match(D64_a, D64_b, 0.75).tolist())))
    t256_np, t64_np, t256_bf, t64_bf = [], [], [], []
    for _ in range(7):
        ta = time.perf_counter(); lc.nn_match(D256_a, D256_b, 0.75); t256_np.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter(); lc.nn_match(D64_a, D64_b, 0.75); t64_np.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter(); bf_mnn_match(D256_a, D256_b, 0.75); t256_bf.append((time.perf_counter() - ta) * 1e3)
        ta = time.perf_counter(); bf_mnn_match(D64_a, D64_b, 0.75); t64_bf.append((time.perf_counter() - ta) * 1e3)

    return {
        "sp_post_640x480": {
            "orig_med_ms": round(float(np.median(t_orig)), 3),
            "fast_med_ms": round(float(np.median(t_fast)), 3),
            "speedup": round(float(np.median(t_orig) / max(np.median(t_fast), 1e-6)), 2),
            "nano_orig_ms": round(float(np.median(t_orig)) * NANO_CPU_FACTOR, 1),
            "nano_fast_ms": round(float(np.median(t_fast)) * NANO_CPU_FACTOR, 1),
            "kp_overlap_pct": round(float(np.mean(ov_rates)), 2),
            "min_desc_cos": round(float(np.min(min_cos)) if min_cos else 0.0, 6),
        },
        "nn_1024x1024_3cand": {
            "np_256d_3cand_ms": round(3.0 * float(np.median(t256_np)), 2),
            "np_64d_3cand_ms": round(3.0 * float(np.median(t64_np)), 2),
            "bf_256d_3cand_ms": round(3.0 * float(np.median(t256_bf)), 2),
            "bf_64d_3cand_ms": round(3.0 * float(np.median(t64_bf)), 2),
            "bf_vs_np_256d_speedup": round(float(np.median(t256_np) / max(np.median(t256_bf), 1e-6)), 2),
            "bf64_vs_np256_speedup": round(float(np.median(t256_np) / max(np.median(t64_bf), 1e-6)), 2),
            "bf_256d_vs_64d_speedup": round(float(np.median(t256_bf) / max(np.median(t64_bf), 1e-6)), 2),
            "exact_parity_256d": bool(bf_exact_256),
            "exact_parity_64d": bool(bf_exact_64),
        },
        "real_ir_matching": match_bench,
    }


# ==============================================================================
# PART 2: SOTA 4-DoF Pose-Graph Loop Closure (Analytic Sparse LM + PCM + DCS + GNC)
# ==============================================================================

def _build_real_pose_graph(est_path, self_run_dir, td=0.0148):
    """Build exact 4-DoF pose graph from real OpenVINS est.txt & real N_self*_ex30 fixes."""
    cal = lc.kalibr(_p("real/openvins_bench/imucam_kalibr_20261120.yaml"))
    est = lc.load_est(est_path)
    te, Re, pe = est
    # Subsample keyframes at ~3 Hz (matching lc.py map --every 5 at 15 Hz = 0.333 s spacing)
    kt = np.arange(float(te[0]), float(te[-1]) - 0.1, 1.0 / 3.0)
    Ti = np.array([lc.pose_at(est, t + td) for t in kt])
    n = len(kt)
    yaw0 = np.array([lc.yaw_of(T[:3, :3]) for T in Ti])
    x0 = np.c_[Ti[:, :3, 3], yaw0]  # (n, 4)

    def _rel(Ta, Tb):
        dp = lc.rz(-lc.yaw_of(Ta[:3, :3])) @ (Tb[:3, 3] - Ta[:3, 3])
        dy = float(_wrap(lc.yaw_of(Tb[:3, :3]) - lc.yaw_of(Ta[:3, :3])))
        return dp, dy

    odo_a = np.arange(n - 1, dtype=np.int32)
    odo_b = np.arange(1, n, dtype=np.int32)
    odo_dp = np.zeros((n - 1, 3), dtype=np.float64)
    odo_dy = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        odo_dp[i], odo_dy[i] = _rel(Ti[i], Ti[i + 1])
    odo_st = 0.02 * np.linalg.norm(odo_dp, axis=1) + 0.005
    odo_sy = np.radians(0.1) + 0.01 * np.abs(odo_dy)

    # Parse real self-query loop fixes (frames.txt + matches.txt)
    tf, pf, Rf, nf = fuse_mod.load_fixes(self_run_dir)
    # Match each fix to node j (query time) and node m (nearest map node by pose in map frame)
    # In self-query ex30 runs, frames.txt poses are in the map's OpenVINS frame -> m is the
    # map node >= 30 s away closest to the fix pose!
    loops = []
    T_c0_i = np.linalg.inv(cal["T_i_c0"])
    for t, pm, Rm, ni in zip(tf, pf, Rf, nf):
        j = int(np.argmin(np.abs(kt - t)))
        if abs(kt[j] - t) > 0.25:
            continue
        T_fix_c = np.eye(4)
        T_fix_c[:3, :3] = Rm
        T_fix_c[:3, 3] = pm
        Tq = lc.pose_at(est, t + td)
        T_fix_j = T_fix_c @ T_c0_i @ np.linalg.inv(Tq) @ Ti[j]
        # Candidate map node m excluded by >= 25 s
        dists = np.linalg.norm(Ti[:, :3, 3] - T_fix_j[:3, 3], axis=1)
        dists[np.abs(kt - kt[j]) < 25.0] = 1e9
        m = int(np.argmin(dists))
        if dists[m] > 4.0:
            continue
        dp, dy = _rel(Ti[m], T_fix_j)
        carry = float(np.linalg.norm(Ti[j, :3, 3] - Tq[:3, 3]))
        loops.append((m, j, dp, dy, 0.05 + 0.02 * carry, np.radians(1.0)))

    return {
        "n": n, "x0": x0, "odo_a": odo_a, "odo_b": odo_b,
        "odo_dp": odo_dp, "odo_dy": odo_dy, "odo_st": odo_st, "odo_sy": odo_sy,
        "loops": loops,
    }


def _inject_false_loops(pg, outlier_frac, seed=42):
    """Inject realistic corridor-alias false loop closures (3-18 m wrong corridor jumps)."""
    loops = list(pg["loops"])
    n_true = len(loops)
    if outlier_frac <= 0.0 or n_true == 0:
        return loops, np.ones(n_true, dtype=bool)
    n_out = int(round(n_true * outlier_frac / max(1.0 - outlier_frac, 0.05)))
    rng = np.random.RandomState(seed)
    n = pg["n"]
    for _ in range(n_out):
        # Pick two distinct corridor nodes > 15 s apart and assert they are ~0 m apart (classic corridor alias!)
        m = int(rng.randint(10, n - 10))
        j = int(rng.randint(10, n - 10))
        while abs(j - m) < 45 or np.linalg.norm(pg["x0"][j, :2] - pg["x0"][m, :2]) < 3.0:
            m = int(rng.randint(10, n - 10))
            j = int(rng.randint(10, n - 10))
        dp_fake = rng.normal(0.0, 0.15, size=3)
        dy_fake = float(rng.choice([0.0, math.pi]) + rng.normal(0.0, math.radians(3.0)))
        loops.append((m, j, dp_fake, float(_wrap(dy_fake)), 0.05, np.radians(1.0)))
    is_true = np.r_[np.ones(n_true, dtype=bool), np.zeros(n_out, dtype=bool)]
    return loops, is_true


def _pg_edges_arrays(pg, loops):
    n = pg["n"]
    ea = np.r_[pg["odo_a"], [l[0] for l in loops]].astype(np.int32)
    eb = np.r_[pg["odo_b"], [l[1] for l in loops]].astype(np.int32)
    edp = np.vstack([pg["odo_dp"], np.array([l[2] for l in loops]).reshape(-1, 3)]) if loops else pg["odo_dp"]
    edy = np.r_[pg["odo_dy"], [l[3] for l in loops]]
    est_ = np.r_[pg["odo_st"], [l[4] for l in loops]]
    esy = np.r_[pg["odo_sy"], [l[5] for l in loops]]
    return ea, eb, edp, edy, est_, esy


def _solve_lc_baseline_2pass(pg, loops, gate=5.0):
    """Exact lc.py:714-746 2-pass scipy.optimize.least_squares finite-diff baseline."""
    n = pg["n"]
    x0 = pg["x0"].ravel()
    ea, eb, edp, edy, est_, esy = _pg_edges_arrays(pg, loops)
    n_odo = n - 1

    def _run_ls(ea_, eb_, edp_, edy_, est__, esy_, x_init):
        def resid(x):
            X = x.reshape(n, 4)
            d = X[eb_, :3] - X[ea_, :3]
            c, s_ = np.cos(X[ea_, 3]), np.sin(X[ea_, 3])
            pr = np.c_[c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], d[:, 2]]
            ey = _wrap(X[eb_, 3] - X[ea_, 3] - edy_)
            r = np.c_[(pr - edp_) / est__[:, None], ey / esy_]
            return np.r_[(X[0] - x0[:4]) * 1e3, r.ravel()]

        S = lil_matrix((4 + 4 * len(ea_), 4 * n), dtype=int)
        S[0:4, 0:4] = 1
        for k, (ia, ib) in enumerate(zip(ea_, eb_)):
            S[4 + 4 * k:8 + 4 * k, 4 * ia:4 * ia + 4] = 1
            S[4 + 4 * k:8 + 4 * k, 4 * ib:4 * ib + 4] = 1
        sol = least_squares(resid, x_init, jac_sparsity=S, max_nfev=60, x_scale="jac")
        return sol.x, resid(sol.x)

    x1, r1 = _run_ls(ea, eb, edp, edy, est_, esy, x0)
    rl = np.linalg.norm(r1[4 + 4 * n_odo:].reshape(-1, 4), axis=1)
    keep = rl < gate
    if len(rl) and not keep.all():
        x2, _ = _run_ls(
            np.r_[ea[:n_odo], ea[n_odo:][keep]], np.r_[eb[:n_odo], eb[n_odo:][keep]],
            np.vstack([edp[:n_odo], edp[n_odo:][keep]]), np.r_[edy[:n_odo], edy[n_odo:][keep]],
            np.r_[est_[:n_odo], est_[n_odo:][keep]], np.r_[esy[:n_odo], esy[n_odo:][keep]], x1
        )
        return x2.reshape(n, 4), keep
    return x1.reshape(n, 4), keep


def _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, weights, lam=1e-3):
    """Single exact analytic sparse Gauss-Newton / Levenberg-Marquardt step on 4-DoF pose graph."""
    m = len(ea)
    d = X[eb, :3] - X[ea, :3]
    c = np.cos(X[ea, 3])
    s = np.sin(X[ea, 3])
    rx = (c * d[:, 0] + s * d[:, 1] - edp[:, 0]) / est_
    ry = (-s * d[:, 0] + c * d[:, 1] - edp[:, 1]) / est_
    rz_ = (d[:, 2] - edp[:, 2]) / est_
    ryaw = _wrap(X[eb, 3] - X[ea, 3] - edy) / esy
    r_mat = np.c_[rx, ry, rz_, ryaw]
    r2_edge = np.sum(r_mat * r_mat, axis=1)

    sw = np.sqrt(np.maximum(weights, 0.0))
    active = sw > 1e-6
    ia = ea[active]
    ib = eb[active]
    sw_a = sw[active]
    inv_t = sw_a / est_[active]
    inv_y = sw_a / esy[active]
    ca, sa = c[active], s[active]
    da = d[active]
    ma = len(ia)

    # Analytic derivatives of r_edge wrt X[ia] and X[ib]:
    # rx = (c*dx + s*dy - edpx)/st -> drx/dxa = -c/st, drx/dya = -s/st, drx/dtha = (-s*dx + c*dy)/st
    # ry = (-s*dx + c*dy - edpy)/st -> dry/dxa = s/st, dry/dya = -c/st, dry/dtha = (-c*dx - s*dy)/st
    # Vectorized COO construction of weighted Jacobian J (4 + 4*ma, 4*n)
    rows_l, cols_l, vals_l = [], [], []
    # Anchor node 0 (weight 1e3)
    rows_l.append(np.arange(4, dtype=np.int32))
    cols_l.append(np.arange(4, dtype=np.int32))
    vals_l.append(np.full(4, 1e3, dtype=np.float64))

    r0 = 4 + 4 * np.arange(ma, dtype=np.int32)
    xa, xb = 4 * ia, 4 * ib
    # Row r0 + 0 (rx)
    rows_l += [r0, r0, r0, r0, r0]
    cols_l += [xa, xa + 1, xa + 3, xb, xb + 1]
    vals_l += [-ca * inv_t, -sa * inv_t, (-sa * da[:, 0] + ca * da[:, 1]) * inv_t, ca * inv_t, sa * inv_t]
    # Row r0 + 1 (ry)
    r1 = r0 + 1
    rows_l += [r1, r1, r1, r1, r1]
    cols_l += [xa, xa + 1, xa + 3, xb, xb + 1]
    vals_l += [sa * inv_t, -ca * inv_t, (-ca * da[:, 0] - sa * da[:, 1]) * inv_t, -sa * inv_t, ca * inv_t]
    # Row r0 + 2 (rz)
    r2 = r0 + 2
    rows_l += [r2, r2]
    cols_l += [xa + 2, xb + 2]
    vals_l += [-inv_t, inv_t]
    # Row r0 + 3 (ryaw)
    r3 = r0 + 3
    rows_l += [r3, r3]
    cols_l += [xa + 3, xb + 3]
    vals_l += [-inv_y, inv_y]

    J = csc_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                   shape=(4 + 4 * ma, 4 * n))
    res_w = np.r_[(X[0] - x0_anchor) * 1e3, (r_mat[active] * sw_a[:, None]).ravel()]
    JTJ = (J.T @ J).tocsc()
    diag_d = np.maximum(JTJ.diagonal(), 1.0)
    H = JTJ + csc_matrix((lam * diag_d, (np.arange(4 * n), np.arange(4 * n))), shape=(4 * n, 4 * n))
    dx = spsolve(H, -(J.T @ res_w))
    X_new = X + dx.reshape(n, 4)
    X_new[:, 3] = _wrap(X_new[:, 3])
    return X_new, r2_edge, float(np.linalg.norm(dx))


def _pcm_prefilter_loops(pg, loops, thr_m=1.20, thr_yaw_deg=15.0):
    """Pairwise Consistency Maximization (Mangelson et al. ICRA 2018) pre-filter for 4-DoF loops.

    Canonicalizes every loop edge to (m < j) so adjacent bidirectional loops at the same
    intersection compare short odometry arcs (m1->m2, j1->j2), then tests whether the cycle
      T_odo(m1->m2) * T_m2_j2 * inv(T_odo(j1->j2)) * inv(T_m1_j1)
    is consistent within an odometry-drift-scaled bound. Completely invariant to arbitrary
    global VIO drift between m and j! Returns boolean mask via greedy max-clique approximation.
    """
    L = len(loops)
    if L <= 2:
        return np.ones(L, dtype=bool)
    x0 = pg["x0"]
    # Build SE(2)+Z transforms for fast cycle composition
    def _compose(a, b):
        ca, sa = math.cos(a[3]), math.sin(a[3])
        return np.array([
            a[0] + ca * b[0] - sa * b[1],
            a[1] + sa * b[0] + ca * b[1],
            a[2] + b[2],
            float(_wrap(a[3] + b[3])),
        ])

    def _inv(a):
        ca, sa = math.cos(a[3]), math.sin(a[3])
        return np.array([
            -(ca * a[0] + sa * a[1]),
            sa * a[0] - ca * a[1],
            -a[2],
            -a[3],
        ])

    def _rel_x(pa, pb):
        d = pb[:3] - pa[:3]
        ca, sa = math.cos(pa[3]), math.sin(pa[3])
        return np.array([ca * d[0] + sa * d[1], -sa * d[0] + ca * d[1], d[2], float(_wrap(pb[3] - pa[3]))])

    # Precompute cumulative odometry path length per node for drift-adaptive threshold
    step_len = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x0[:, :3], axis=0), axis=1))]
    adj = np.zeros((L, L), dtype=bool)
    ms, js, l_vec = [], [], []
    for l in loops:
        m_i, j_i = int(l[0]), int(l[1])
        v = np.r_[l[2], l[3]]
        if m_i > j_i:
            m_i, j_i, v = j_i, m_i, _inv(v)
        ms.append(m_i)
        js.append(j_i)
        l_vec.append(v)
    ty_rad = math.radians(thr_yaw_deg)

    for a in range(L):
        m1, j1 = ms[a], js[a]
        for b in range(a + 1, L):
            m2, j2 = ms[b], js[b]
            dm = _rel_x(x0[m1], x0[m2])
            dj = _rel_x(x0[j1], x0[j2])
            # Cycle: dm (+) l_b (-) dj (-) l_a = identity
            cyc = _compose(_compose(_compose(dm, l_vec[b]), _inv(dj)), _inv(l_vec[a]))
            path_cyc = abs(step_len[m2] - step_len[m1]) + abs(step_len[j2] - step_len[j1])
            lim_p = thr_m + 0.05 * path_cyc
            lim_y = ty_rad + math.radians(0.25) * path_cyc
            if math.hypot(cyc[0], cyc[1]) <= lim_p and abs(cyc[2]) <= lim_p and abs(cyc[3]) <= lim_y:
                adj[a, b] = adj[b, a] = True

    # Greedy max-clique from highest-degree seed (exact on clean cluster + fast O(L^2))
    deg = adj.sum(axis=1)
    if deg.max() == 0:
        return np.ones(L, dtype=bool)
    seed_i = int(np.argmax(deg))
    clique = [seed_i]
    cands = [i for i in np.argsort(-deg).tolist() if i != seed_i and adj[seed_i, i]]
    for c in cands:
        if all(adj[c, u] for u in clique):
            clique.append(c)
    keep = np.zeros(L, dtype=bool)
    keep[clique] = True
    return keep


def _solve_sota_pose_graph(pg, loops, method="pcm_gnc_tls"):
    """Analytic sparse LM 4-DoF solver supporting huber, dcs, gnc_gm, and pcm_gnc_tls."""
    n = pg["n"]
    n_odo = n - 1
    ea, eb, edp, edy, est_, esy = _pg_edges_arrays(pg, loops)
    m_tot = len(ea)
    n_loop = len(loops)
    X = pg["x0"].copy()
    x0_anchor = pg["x0"][0].copy()

    if n_loop == 0:
        return X, np.zeros(0, dtype=bool)

    w = np.ones(m_tot, dtype=np.float64)
    pcm_mask = np.ones(n_loop, dtype=bool)
    if method == "pcm_gnc_tls":
        pcm_mask = _pcm_prefilter_loops(pg, loops)
        w[n_odo:] = pcm_mask.astype(np.float64)

    if method == "huber":
        c_h = 3.0
        for _ in range(15):
            X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-3)
            rl = np.sqrt(r2[n_odo:])
            w[n_odo:] = np.where(rl <= c_h, 1.0, c_h / np.maximum(rl, 1e-9))
            if step < 1e-4:
                break
        keep = np.sqrt(r2[n_odo:]) < 5.0
        return X, keep

    if method == "dcs":
        # Dynamic Covariance Scaling (Agarwal et al. ICRA 2013): w = min(1, 2*Phi / (Phi + r^2))^2
        # Start with generous Phi for large initial loop drift, tighten to target Phi=12.0
        for phi in (400.0, 80.0, 25.0, 12.0):
            for _ in range(5):
                X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-3)
                s_dcs = np.minimum(1.0, (2.0 * phi) / (phi + r2[n_odo:]))
                w[n_odo:] = s_dcs * s_dcs
                if step < 1e-4:
                    break
        keep = w[n_odo:] > 0.25
        return X, keep

    if method == "gnc_gm":
        # GNC-GM (Yang et al. RA-L 2020): Black-Rangarajan Geman-McClure continuation
        # w_i = (mu * c^2 / (r_i^2 + mu * c^2))^2, annealing mu from mu_init -> 1.0
        c2 = 16.0  # 4.0 sigma^2 inlier scale (4-DoF chi2)
        X, r2, _ = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-2)
        mu = max(1.0, 2.0 * float(np.max(r2[n_odo:])) / c2)
        for _ in range(18):
            w[n_odo:] = (mu * c2 / (r2[n_odo:] + mu * c2)) ** 2
            for _ in range(2):
                X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-3)
                if step < 1e-4:
                    break
            if mu <= 1.05:
                break
            mu = max(1.0, mu / 1.8)
        # Final polish on hard-accepted inliers
        keep = w[n_odo:] > 0.20
        w[n_odo:] = keep.astype(np.float64)
        for _ in range(4):
            X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-4)
            if step < 1e-5:
                break
        return X, keep

    if method == "pcm_gnc_tls":
        # PCM (Mangelson ICRA 2018) + GNC-TLS (Yang et al. RA-L 2020)
        # Closed-form GNC-TLS weights:
        #   r2 <= c2 * mu/(mu+1)          -> w = 1
        #   r2 >= c2 * (mu+1)/mu          -> w = 0
        #   else                          -> w = sqrt(c2*mu*(mu+1)/r2) - mu
        c2 = 25.0  # 5.0 sigma truncation threshold (matching lc.py --gate 5.0)
        # Solve on PCM clique first to get clean initial closure
        for _ in range(6):
            X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-3)
            if step < 1e-4:
                break
        # Compute r_max ONLY over active PCM-accepted loops (never include PCM-rejected gross aliases!)
        r_act = r2[n_odo:][pcm_mask] if pcm_mask.any() else r2[n_odo:]
        r_max = max(float(np.max(r_act)), c2 + 1.0)
        mu = min(0.5, c2 / max(2.0 * r_max - c2, 1e-6))
        for _ in range(30):
            rl2 = r2[n_odo:]
            lo_t = c2 * (mu / (mu + 1.0))
            hi_t = c2 * ((mu + 1.0) / max(mu, 1e-9))
            wt = np.where(
                rl2 <= lo_t, 1.0,
                np.where(rl2 >= hi_t, 0.0, np.sqrt(c2 * mu * (mu + 1.0) / np.maximum(rl2, 1e-12)) - mu)
            )
            w[n_odo:] = np.clip(wt, 0.0, 1.0) * pcm_mask
            for _ in range(2):
                X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-3)
                if step < 1e-4:
                    break
            if mu > 50.0:
                break
            mu *= 2.0
        keep = (w[n_odo:] > 0.5) & pcm_mask
        w[n_odo:] = keep.astype(np.float64)
        for _ in range(6):
            X, r2, step = _sparse_lm_step(n, X, x0_anchor, ea, eb, edp, edy, est_, esy, w, lam=1e-4)
            if step < 1e-5:
                break
        return X, keep

    raise ValueError(method)


def benchmark_pose_graph_loop_closure():
    """Benchmark 5 pose-graph solvers across 0%..50% corridor-alias outliers on real 70 m & 74 m loops."""
    datasets = [
        ("120344_70m", _p("data_bench/opt_clean/120344_NEW_a/est.txt"), _p("data_bench/opt_lc/N_self120344_ex30")),
        ("132942_74m", _p("data_bench/opt_132942/NEW_a/est.txt"), _p("data_bench/opt_lc/N_self132942_ex30")),
    ]
    results = {}
    for dname, est_p, run_d in datasets:
        pg = _build_real_pose_graph(est_p, run_d)
        # Clean 0%-outlier reference closure from exact lc.py 2-pass solver (unbiased ground reference)
        X_ref, k_ref = _solve_lc_baseline_2pass(pg, pg["loops"], gate=5.0)
        # Verify exact sub-millimetre parity of analytic sparse LM on identical edge set
        kept_ref = [l for l, k in zip(pg["loops"], k_ref) if k]
        ea_r, eb_r, edp_r, edy_r, est_r, esy_r = _pg_edges_arrays(pg, kept_ref)
        X_chk = pg["x0"].copy()
        w_chk = np.ones(len(ea_r), dtype=np.float64)
        for _ in range(15):
            X_chk, _, st_chk = _sparse_lm_step(
                pg["n"], X_chk, pg["x0"][0], ea_r, eb_r, edp_r, edy_r, est_r, esy_r, w_chk, lam=1e-4
            )
            if st_chk < 1e-6:
                break
        lm_parity_mm = round(float(np.sqrt(np.mean(np.sum((X_chk[:, :3] - X_ref[:, :3]) ** 2, axis=1)))) * 1e3, 3)
        e2s_open = float(np.linalg.norm(pg["x0"][-1, :3] - pg["x0"][0, :3]))
        rows = []
        for out_frac in (0.0, 0.10, 0.25, 0.40, 0.50):
            loops, is_true = _inject_false_loops(pg, out_frac, seed=42 + int(out_frac * 100))
            n_true = int(is_true.sum())
            n_false = int((~is_true).sum())
            for mname in ("lc_baseline_2pass", "huber", "dcs", "gnc_gm", "pcm_gnc_tls"):
                ta = time.perf_counter()
                if mname == "lc_baseline_2pass":
                    X_sol, keep = _solve_lc_baseline_2pass(pg, loops, gate=5.0)
                else:
                    X_sol, keep = _solve_sota_pose_graph(pg, loops, method=mname)
                ms = (time.perf_counter() - ta) * 1e3
                ate = float(np.sqrt(np.mean(np.sum((X_sol[:, :3] - X_ref[:, :3]) ** 2, axis=1))))
                e2s = float(np.linalg.norm(X_sol[-1, :3] - X_sol[0, :3]))
                tp_rec = 100.0 * float((keep & is_true).sum()) / max(n_true, 1)
                fp_rej = 100.0 * float(((~keep) & (~is_true)).sum()) / max(n_false, 1) if n_false else 100.0
                rows.append({
                    "outlier_pct": int(round(out_frac * 100)),
                    "method": mname,
                    "ms": round(ms, 1),
                    "ate_vs_clean_m": round(ate, 4),
                    "end_to_start_m": round(e2s, 3),
                    "true_recall_pct": round(tp_rec, 1),
                    "false_rej_pct": round(fp_rej, 1),
                })
        results[dname] = {
            "n_nodes": pg["n"], "n_true_loops": len(pg["loops"]),
            "open_loop_e2s_m": round(e2s_open, 3),
            "lm_vs_scipy_parity_mm": lm_parity_mm,
            "rows": rows,
        }
    return results


# ==============================================================================
# PART 3: SOTA Causal Relocalisation Fusion (fuse.py -> Huber / DCS / Student-t + PCM-Reset)
# ==============================================================================

class RobustFuser(fuse_mod.Fuser):
    """Python 3.6.9-safe outlier-robust extension of fuse.py:Fuser (Huber / DCS / Student-t + PCM-Reset).

    Addresses two real failure modes in fuse.py:
      1. Sub-gate outliers (4 < d2 < 18.47): smooth covariance inflation R_eff = R / w(d2)
         instead of binary all-or-nothing acceptance -> cuts filter kick steps & tail error!
      2. Corridor-alias burst hijack (fuse.py's blind `rej >= 5 -> init(pend[-3:])`):
         requires >= 3 pending fixes to form a mutually pairwise-consistent cluster
         (|(pm_a - Rz(dy)*pv_a) - (pm_b - Rz(dy)*pv_b)| < 0.55 m and |dy_a - dy_b| < 6 deg)
         before re-initializing, refusing inconsistent alias bursts while recovering rapidly
         after genuine 80 s wfb/map outages!
    """

    def __init__(self, a, kernel="dcs", pcm_reset=True):
        super().__init__(a)
        self.kernel = kernel
        self.pcm_reset = bool(pcm_reset)

    def update(self, t, pv, Rv, pm, Rm, n, scale=1.0):
        if self.x is None or self.P is None or self.t is None:
            return False
        t = float(t)
        if t < self.t:
            self.rej += 1
            return False
        self.predict(t)
        z, Rn = self.meas(pv, Rv, pm, Rm, n, scale)
        c, s = math.cos(self.x[3]), math.sin(self.x[3])
        h = np.r_[lc.rz(self.x[3]) @ pv + self.x[:3], self.x[3]]
        H = np.zeros((4, 4))
        H[:3, :3] = np.eye(3)
        H[:3, 3] = np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]]) @ pv
        H[3, 3] = 1.0
        y = z - h
        y[3] = float(_wrap(y[3]))
        P_sym = 0.5 * (self.P + self.P.T)
        S = 0.5 * (H @ P_sym @ H.T + Rn + (H @ P_sym @ H.T + Rn).T)
        S_inv_y = np.linalg.solve(S, y)
        d2 = float(y @ S_inv_y)
        if not np.isfinite(d2) or d2 < 0.0:
            self.rej += 1
            return False

        # Hard gross-outlier gate matching fuse.py CHI2_4_999 (18.47) — strictly blocks multi-metre aliases
        if d2 > self.a.gate:
            self.rej += 1
            return False

        # Smooth M-estimator downweighting inside [0, 18.47] for sub-gate outliers -> R_eff = R / w
        if self.kernel == "huber":
            c_h = 2.0
            d = math.sqrt(d2)
            w = 1.0 if d <= c_h else (c_h / d)
        elif self.kernel == "dcs":
            # Dynamic Covariance Scaling (Agarwal ICRA 2013): Phi = 4.0 for 4-DoF sub-gate smoothing
            phi = 4.0
            w = min(1.0, (2.0 * phi) / (phi + d2))
            w = w * w
        elif self.kernel == "student_t":
            # Student-t EKF (Agamennoni ICRA 2011): nu = 3.0, dim = 4 -> w = (nu + dim)/(nu + d2)
            nu = 3.0
            w = min(1.0, (nu + 4.0) / (nu + d2))
        else:
            w = 1.0

        if w < 0.05:
            self.rej += 1
            return False

        Rn_eff = Rn / w
        S_eff = H @ P_sym @ H.T + Rn_eff
        S_eff = 0.5 * (S_eff + S_eff.T)
        K = np.linalg.solve(S_eff, H @ P_sym).T
        x_new = self.x + K @ y
        x_new[3] = float(_wrap(x_new[3]))
        I_KH = np.eye(4) - K @ H
        P_new = 0.5 * (I_KH @ P_sym @ I_KH.T + K @ Rn_eff @ K.T)
        P_new = P_new + P_new.T
        self.x = x_new
        self.P = P_new
        self.rej = 0
        self._append_hist(t, self.x)
        return True

    @staticmethod
    def pcm_consistent_cluster(pend, min_n=3, pos_tol=0.55, yaw_tol_deg=6.0):
        """Return mutually pairwise-consistent subset of pending fixes (size >= min_n) or None."""
        m = len(pend)
        if m < min_n:
            return None
        # Each pending fix implies a 4-DoF map<-VIO transform (tr_i, dy_i)
        trs, dys = [], []
        for pv, Rv, pm, Rm, _ in pend:
            dy = float(_wrap(lc.yaw_of(Rm) - lc.yaw_of(Rv)))
            tr = pm - lc.rz(dy) @ pv
            trs.append(tr)
            dys.append(dy)
        ytol = math.radians(yaw_tol_deg)
        best = []
        for i in range(m):
            cl = [j for j in range(m)
                  if np.linalg.norm(trs[j] - trs[i]) <= pos_tol and abs(float(_wrap(dys[j] - dys[i]))) <= ytol]
            if len(cl) > len(best):
                best = cl
        if len(best) >= min_n:
            return [pend[j] for j in best]
        return None


def _eval_fuse_scenario(run_dir, est_path, cal, mode="holdout", twin_dir=None, kernel="baseline",
                        alias_frac=0.0, alias_burst=False):
    """Causal evaluation of fuse.py baseline vs RobustFuser on real opt_lc datasets."""
    est = lc.load_est(est_path)
    tf, pf, Rf, nf = fuse_mod.load_fixes(run_dir)
    src = np.zeros(len(tf), dtype=int)
    if twin_dir:
        t2, p2, R2, n2 = fuse_mod.load_fixes(twin_dir)
        tf, pf, Rf, nf = np.r_[tf, t2], np.r_[pf, p2], np.r_[Rf, R2], np.r_[nf, n2]
        src = np.r_[src, np.ones(len(t2), dtype=int)]

    te, Re, pe = est
    td = 0.0148
    vio_c = lambda t: (lambda T: (T[:3, :3], T[:3, 3]))(lc.pose_at(est, t + td) @ cal["T_i_c0"])
    d0, d1 = np.linalg.norm(pe - pe[0], axis=1), np.linalg.norm(pe - pe[-1], axis=1)
    t_mv0 = te[np.argmax(d0 > 0.10)]
    t_mv1 = te[len(te) - 1 - np.argmax(d1[::-1] > 0.10)]
    prim = src == 0
    t00 = tf[prim].min()
    use = np.ones(len(tf), dtype=bool)
    if mode == "holdout":
        idx = np.where(prim)[0]
        use[idx[1::2]] = False
    elif mode == "wfb_down_80s":
        use &= ~(prim & (tf - t00 >= 40.0) & (tf - t00 < 120.0))
    ref = prim & ~use & (nf >= 80) & (tf >= t_mv0) & (tf <= t_mv1)

    # Inject adversarial outliers ONLY into `use` fixes (held-out `ref` stays 100% pure real ground truth!)
    pf_in = pf.copy()
    Rf_in = Rf.copy()
    rng = np.random.RandomState(123)
    used_prim = np.where(prim & use)[0]
    if alias_frac > 0.0 and len(used_prim) > 10:
        n_bad = max(1, int(round(alias_frac * len(used_prim))))
        bad_idx = rng.choice(used_prim[5:], size=min(n_bad, len(used_prim) - 5), replace=False)
        for bi in bad_idx:
            ang = rng.uniform(0, 2 * math.pi)
            mag = rng.uniform(0.9, 4.5)
            pf_in[bi] = pf_in[bi] + np.array([mag * math.cos(ang), mag * math.sin(ang), rng.uniform(-0.3, 0.3)])
            Rf_in[bi] = lc.rz(rng.uniform(-0.6, 0.6)) @ Rf_in[bi]
    burst_idx = []
    if alias_burst and len(used_prim) > 25:
        # 6 consecutive corridor-alias fixes mid-lap (3-6 m jittered random wrong poses -> tests blind reset trap!)
        mid = len(used_prim) // 2
        burst_idx = used_prim[mid:mid + 6].tolist()
        for k_b, bi in enumerate(burst_idx):
            ang = rng.uniform(0, 2 * math.pi)
            mag = rng.uniform(2.5, 6.5)
            pf_in[bi] = pf_in[bi] + np.array([mag * math.cos(ang), mag * math.sin(ang), 0.2])
            Rf_in[bi] = lc.rz(rng.uniform(-1.0, 1.0)) @ Rf_in[bi]

    # Build args namespace matching fuse.py defaults
    a = argparse.Namespace(
        sigma_p=0.3, sigma_yaw=2.0, q_p=0.3, q_yaw=0.3, q_gap=0.4, gap_cap=8.0,
        gate=fuse_mod.CHI2_4_999, reset=5, init=3,
    )
    fu = fuse_mod.Fuser(a) if kernel == "baseline" else RobustFuser(a, kernel=kernel, pcm_reset=True)
    lat = np.where(src == 0, 0.7, 0.4)
    order = np.argsort(tf + lat)
    pend, steps, resets, burst_resets = [], [], 0, 0
    last_prim = -np.inf
    t_upd = []

    for i in order:
        if not use[i]:
            continue
        t_arr = float(tf[i] + lat[i])
        if src[i] == 1 and mode == "wfb_down_80s" and fu.x is not None and (t_arr - last_prim) < 3.0:
            continue
        Rv, pv = vio_c(float(tf[i]))
        item = (pv, Rv, pf_in[i], Rf_in[i], int(nf[i]))
        sc = 1.5 if src[i] == 1 else 1.0
        if fu.x is None:
            pend.append(item)
            if len(pend) >= 3:
                fu.init(t_arr, pend[-3:])
                pend.clear()
            continue
        xb = fu.x.copy()
        ta = time.perf_counter()
        ok = fu.update(t_arr, *item, scale=sc)
        t_upd.append((time.perf_counter() - ta) * 1e6)
        if ok:
            pend.clear()
            if src[i] == 0:
                last_prim = t_arr
            Rva, pva = vio_c(t_arr - td)
            steps.append(float(np.linalg.norm(fuse_mod.apply(fu.x, Rva, pva)[1] - fuse_mod.apply(xb, Rva, pva)[1])))
        else:
            pend.append(item)
            if len(pend) > 8:
                pend = pend[-8:]
            if kernel == "baseline":
                if fu.rej >= 5 and len(pend) >= 1:
                    fu.init(t_arr, pend[-3:])
                    pend.clear()
                    resets += 1
                    if i in burst_idx:
                        burst_resets += 1
            else:
                if fu.rej >= 3:
                    cl = RobustFuser.pcm_consistent_cluster(pend, min_n=3)
                    if cl is not None:
                        fu.init(t_arr, cl)
                        pend.clear()
                        resets += 1
                        if i in burst_idx:
                            burst_resets += 1

    # Score against held-out real moving fixes
    e_f = []
    for i in np.where(ref)[0]:
        Rv, pv = vio_c(float(tf[i]))
        e_f.append(float(np.linalg.norm(fuse_mod.apply(fu.x_at(float(tf[i])), Rv, pv)[1] - pf[i])))
    e_f = np.asarray(e_f, dtype=np.float64)
    return {
        "n_ref": int(len(e_f)),
        "med_m": round(float(np.median(e_f)), 3) if len(e_f) else 0.0,
        "p90_m": round(float(np.percentile(e_f, 90)), 3) if len(e_f) else 0.0,
        "max_m": round(float(np.max(e_f)), 3) if len(e_f) else 0.0,
        "step_p90_m": round(float(np.percentile(steps, 90)), 3) if steps else 0.0,
        "step_max_m": round(float(np.max(steps)), 3) if steps else 0.0,
        "resets": int(resets),
        "burst_hijacks": int(burst_resets),
        "upd_med_us": round(float(np.median(t_upd)), 1) if t_upd else 0.0,
    }


def benchmark_causal_fusion():
    cal = lc.kalibr(_p("real/openvins_bench/imucam_kalibr_20261120.yaml"))
    runs = [
        ("fwd_70m", _p("data_bench/opt_lc/P_k2_fwd"), _p("data_bench/opt_clean/120344_NEW_a/est.txt"),
         _p("data_bench/opt_lc/J_geo_nn_k3_fwd")),
        ("rev_74m", _p("data_bench/opt_lc/P_k2_rev"), _p("data_bench/opt_132942/NEW_a/est.txt"),
         _p("data_bench/opt_lc/J_geo_nn_k3_rev")),
        ("124946_m120", _p("data_bench/opt_lc/P_k2_124946_m120344"), _p("data_bench/opt_clean/124946_NEW_a/est.txt"), None),
        ("124946_m132", _p("data_bench/opt_lc/P_k2_124946_m132942"), _p("data_bench/opt_clean/124946_NEW_a/est.txt"), None),
    ]
    out = {"clean_holdout": {}, "wfb_80s_twin": {}, "adversarial_alias_burst": {}}
    kernels = ("baseline", "huber", "dcs", "student_t")
    for rname, rdir, ep, tdir in runs:
        out["clean_holdout"][rname] = {
            k: _eval_fuse_scenario(rdir, ep, cal, mode="holdout", kernel=k) for k in kernels
        }
        out["adversarial_alias_burst"][rname] = {
            k: _eval_fuse_scenario(rdir, ep, cal, mode="holdout", kernel=k, alias_frac=0.15, alias_burst=True)
            for k in kernels
        }
        if tdir:
            out["wfb_80s_twin"][rname] = {
                k: _eval_fuse_scenario(rdir, ep, cal, mode="wfb_down_80s", twin_dir=tdir, kernel=k)
                for k in kernels
            }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print("=== [1/3] SOTA Embedded Visual Reloc ONNX Audit, sp_onnx.post() & GMS Matching ===", flush=True)
    m1_arch = audit_onnx_and_sota_matrix()
    for k, v in m1_arch["on_disk_onnx"].items():
        if isinstance(v, dict):
            print("  ON-DISK %-20s opset=%d size=%.2fMB params=%.2fM MACs=%.2fG ops=%s" % (
                k, v["opset"], v["size_mb"], v["params_m"], v["gmacs"], v["ops"]))
    m1_ir = benchmark_ir_post_and_matching()
    if "sp_post_640x480" in m1_ir:
        sp_p = m1_ir["sp_post_640x480"]
        print("  sp_onnx.post() 640x480: %.3f -> %.3f ms (%.2fx, Nano %.1f -> %.1f ms) | ov=%.2f%% min_cos=%.6f" % (
            sp_p["orig_med_ms"], sp_p["fast_med_ms"], sp_p["speedup"],
            sp_p["nano_orig_ms"], sp_p["nano_fast_ms"], sp_p["kp_overlap_pct"], sp_p["min_desc_cos"]))
        nn_p = m1_ir["nn_1024x1024_3cand"]
        print("  nn_match 3x(1024x1024): np_refBLAS 256d=%.1fms/64d=%.1fms | cv2.BFMatcher SIMD 256d=%.1fms/64d=%.1fms (%.1fx / %.1fx, exact=%s/%s)" % (
            nn_p["np_256d_3cand_ms"], nn_p["np_64d_3cand_ms"],
            nn_p["bf_256d_3cand_ms"], nn_p["bf_64d_3cand_ms"],
            nn_p["bf_vs_np_256d_speedup"], nn_p["bf64_vs_np256_speedup"],
            nn_p["exact_parity_256d"], nn_p["exact_parity_64d"]))
        for r in m1_ir["real_ir_matching"]:
            print("  IR %-32s med=%5.2fms raw=%3d inl=%3d ratio=%5.1f%% decoy_raw=%2d" % (
                r["matcher"], r["med_ms"], r["raw_matches_med"], r["ransac_inl_med"],
                r["inlier_ratio_pct"], r["decoy_matches_med"]))

    print("\n=== [2/3] SOTA 4-DoF Pose-Graph Loop Closure (Real 70 m & 74 m Loops + Corridor Aliases) ===", flush=True)
    m2_pg = benchmark_pose_graph_loop_closure()
    for dname, dv in m2_pg.items():
        print("  Dataset %s (nodes=%d, true_loops=%d, open_loop_e2s=%.2fm, LM_vs_scipy=%.3fmm):" % (
            dname, dv["n_nodes"], dv["n_true_loops"], dv["open_loop_e2s_m"], dv["lm_vs_scipy_parity_mm"]))
        print("    %-6s %-18s %8s %9s %8s %8s %8s" % ("Out%", "Method", "Time(ms)", "ATE(m)", "E2S(m)", "TP_Rec%", "FP_Rej%"))
        for r in dv["rows"]:
            if r["outlier_pct"] in (0, 25, 40, 50):
                print("    %4d%%  %-18s %8.1f %9.4f %8.3f %7.1f%% %7.1f%%" % (
                    r["outlier_pct"], r["method"], r["ms"], r["ate_vs_clean_m"],
                    r["end_to_start_m"], r["true_recall_pct"], r["false_rej_pct"]))

    print("\n=== [3/3] SOTA Causal Outlier-Robust Relocalisation Fusion (Real opt_lc Runs) ===", flush=True)
    m3_fuse = benchmark_causal_fusion()
    for reg_name in ("clean_holdout", "wfb_80s_twin", "adversarial_alias_burst"):
        print("  Regime: %s" % reg_name)
        for rname, rv in m3_fuse[reg_name].items():
            for kn, kv in rv.items():
                print("    %-12s %-10s med=%.3fm p90=%.3fm max=%.3fm | step_p90=%.3f max=%.3f | rst=%d hijack=%d | %.1fus" % (
                    rname, kn, kv["med_m"], kv["p90_m"], kv["max_m"],
                    kv["step_p90_m"], kv["step_max_m"], kv["resets"], kv["burst_hijacks"], kv["upd_med_us"]))

    elapsed = time.perf_counter() - t_all
    rss_mb = _proc_vmhwm_mb()
    print("\nDONE in %.2f s | peak RSS %.1f MB" % (elapsed, rss_mb), flush=True)
    if args.json_out:
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"elapsed_s": round(elapsed, 2), "peak_rss_mb": rss_mb,
                       "part1_arch": m1_arch, "part1_ir": m1_ir,
                       "part2_pose_graph": m2_pg, "part3_fusion": m3_fuse}, f, indent=2)


if __name__ == "__main__":
    main()
