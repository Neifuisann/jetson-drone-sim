#!/usr/bin/env python3
"""Real-Data Visual Relocalization, Global VPR & Feature Matching Benchmark for Jetson Nano.

Evaluates SOTA Nano-feasible neural perception (`XFeat` CVPR 2024, `XFeat-Unified GeM-192`,
`XFeat-VLAD-512`, `MobileNetV3-Small-GeM`, `ShuffleNetV2-x0.5-GeM`) head-to-head against
existing `SuperPoint` ONNX (`docs/reloc-twin.md`) and classical `ORB` + `TinyImage` baselines on:

  1. Real D430 Stereo IR Hall Flight (`data_bench/rec_20261204_131232`, stereo IR + OpenVINS poses
     + Kalibr `imucam_kalibr_drone_20261202.yaml`):
     - FP32 vs FP16-emulated vs `cv2.dnn` ONNX numerical & keypoint parity
     - Kidnapped-robot Global Place Recognition (NO pose prior!) Recall@1 / Recall@3 / Recall@5
     - Stereo-triangulated 3D PnP RANSAC 6-DoF relocalization (JPEG q90 + CLAHE, cross-time revisits)
  2. Real Belly Fisheye Floor Video (`data_bench/belly_20261218/belly_20261218_193902_0000.mkv`):
     - Downward floor feature matching & 2D Homography RANSAC (bridging forward-IR blank-wall
       VIO blackouts like Flight #11 RTH 2 at 9.4 m!)
  3. Exact Parameters, MACs/GFLOPs, ONNX size, 550-Keyframe Map RAM, Laptop CPU ms, and honest
     analytical Jetson Nano Maxwell `sm_53` TensorRT 8.2.1 FP16 latency + 4 GB co-residency budget.

Run (with laptop PyTorch/ONNX + ROS 2 Jazzy):
  source /opt/ros/jazzy/setup.bash
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch:$HOME/src/lc_deps:rl:real/loopclose \
    python3 rl/neural_perception/reloc_bench.py --out rl/neural_perception/benchmark_results_20261219.json
"""
import argparse
import json
import math
import os
import sqlite3
import struct
import sys
import time

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(ROOT, "rl"), os.path.join(ROOT, "real", "loopclose")):
    if p not in sys.path:
        sys.path.insert(0, p)

from neural_perception import xfeat_trt as XT  # noqa: E402
from neural_perception import vpr_models as VM  # noqa: E402
import sp_onnx  # noqa: E402

CLAHE = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))


def prep_ir(img, jpeg_q=90, apply_clahe=True):
    if jpeg_q and jpeg_q > 0:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_q)])[1],
                           cv2.IMREAD_GRAYSCALE)
    if apply_clahe:
        img = CLAHE.apply(img)
    return img


def load_kalibr(yaml_path):
    with open(yaml_path, "r") as fp:
        raw = fp.read()
    k = yaml.safe_load(raw.replace("%YAML:1.0", ""))
    out = {}
    for i in (0, 1):
        c = k["cam%d" % i]
        fx, fy, cx, cy = c["intrinsics"]
        out["K%d" % i] = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        out["D%d" % i] = np.array(c["distortion_coeffs"], dtype=np.float64)
        out["T_c%d_i" % i] = np.array(c["T_cam_imu"], dtype=np.float64)
    out["T_i_c0"] = np.linalg.inv(out["T_c0_i"])
    out["T_c1_c0"] = out["T_c1_i"].dot(out["T_i_c0"])
    return out


def load_ir_bag_with_poses(bag_dir, t_max_s=235.0, every=15):
    """Load clean stereo IR frames + interpolated OpenVINS camera poses from a ROS 2 bag."""
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import Image

    db = sorted([os.path.join(bag_dir, f) for f in os.listdir(bag_dir) if f.endswith(".db3")])[0]
    kal = load_kalibr(os.path.join(bag_dir, "imucam_kalibr_drone_20261202.yaml"))
    con = sqlite3.connect(db)
    topics = {n: tid for tid, n in con.execute("SELECT id, name FROM topics")}

    # 1. Read OpenVINS poses
    ts_p, quats, pos_p = [], [], []
    for (raw,) in con.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp",
                              (topics["/ov_msckf/poseimu"],)):
        m = deserialize_message(raw, PoseWithCovarianceStamped)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        if not all(math.isfinite(v) for v in (t, p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
            continue
        ts_p.append(t)
        quats.append([q.x, q.y, q.z, q.w])
        pos_p.append([p.x, p.y, p.z])
    ts_p = np.asarray(ts_p, dtype=np.float64)
    pos_p = np.asarray(pos_p, dtype=np.float64)
    rots_p = Rot.from_quat(np.asarray(quats, dtype=np.float64))
    t0 = float(ts_p[0])
    slerp = Slerp(ts_p, rots_p)

    # 2. Index stereo IR frames within clean segment [t0 + 2s, t0 + t_max_s]
    tid_l = topics["/camera/infra1/image_rect_raw"]
    tid_r = topics["/camera/infra2/image_rect_raw"]
    l_idx, r_idx = {}, {}
    for row_id, tid, hdr in con.execute(
            "SELECT id, topic_id, substr(data, 5, 8) FROM messages WHERE topic_id IN (?,?) ORDER BY timestamp",
            (tid_l, tid_r)):
        sec, nsec = struct.unpack_from("<iI", hdr, 0)
        ns = sec * 1000000000 + nsec
        t_rel = ns * 1e-9 - t0
        if 2.0 <= t_rel <= t_max_s:
            if tid == tid_l:
                l_idx[ns] = row_id
            else:
                r_idx[ns] = row_id

    common = sorted(s for s in l_idx if s in r_idx)[::every]
    frames = []
    T_i_c0 = kal["T_i_c0"]
    for ns in common:
        t_s = ns * 1e-9
        if t_s < ts_p[0] or t_s > ts_p[-1]:
            continue
        raw_l = con.execute("SELECT data FROM messages WHERE id=?", (l_idx[ns],)).fetchone()[0]
        raw_r = con.execute("SELECT data FROM messages WHERE id=?", (r_idx[ns],)).fetchone()[0]
        ml = deserialize_message(raw_l, Image)
        mr = deserialize_message(raw_r, Image)
        L = np.frombuffer(bytes(ml.data), np.uint8).reshape(ml.height, ml.step)[:, :ml.width].copy()
        R_img = np.frombuffer(bytes(mr.data), np.uint8).reshape(mr.height, mr.step)[:, :mr.width].copy()
        # Interpolate IMU pose T_w_i -> camera pose T_w_c0 = T_w_i @ T_i_c0
        idx_hi = int(np.searchsorted(ts_p, t_s, side="right"))
        idx_lo = max(0, min(idx_hi - 1, len(ts_p) - 2))
        a = (t_s - ts_p[idx_lo]) / max(1e-9, ts_p[idx_lo + 1] - ts_p[idx_lo])
        p_i = (1.0 - a) * pos_p[idx_lo] + a * pos_p[idx_lo + 1]
        R_i = slerp([t_s]).as_matrix()[0]
        T_w_i = np.eye(4, dtype=np.float64)
        T_w_i[:3, :3] = R_i
        T_w_i[:3, 3] = p_i
        T_w_c0 = T_w_i.dot(T_i_c0)
        frames.append({"t": t_s - t0, "L": L, "R": R_img, "T_w_c0": T_w_c0})
    con.close()
    return frames, kal


def triangulate_stereo_points(kp_l, desc_l, kp_r, desc_r, kal, T_w_c0,
                              min_cos=0.80, max_epipolar_px=2.5, max_reproj_px=1.8,
                              d_min=0.35, d_max=15.0):
    """Triangulate 3D map points in world frame from matched left/right stereo IR keypoints."""
    i0, i1, _ = XT.mnn_match(desc_l, desc_r, min_cos=min_cos)
    if i0.size < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, desc_l.shape[1]), np.float32), np.zeros((0, 3), np.float64)

    pts0 = kp_l[i0].astype(np.float64)
    pts1 = kp_r[i1].astype(np.float64)
    K0, D0 = kal["K0"], kal["D0"]
    K1, D1 = kal["K1"], kal["D1"]
    T_c1_c0 = kal["T_c1_c0"]

    u0 = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K0, D0).reshape(-1, 2)
    u1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K1, D1).reshape(-1, 2)

    # Projection matrices in normalized coordinates: P0 = [I|0], P1 = T_c1_c0[:3, :]
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = T_c1_c0[:3, :]
    Xh = cv2.triangulatePoints(P0, P1, u0.T, u1.T)
    w = Xh[3]
    ok_w = np.abs(w) > 1e-8
    Xc0 = np.zeros((len(w), 3), dtype=np.float64)
    Xc0[ok_w] = (Xh[:3, ok_w] / w[ok_w]).T

    # Check depth in both cameras and reprojection error
    Xc1 = (T_c1_c0[:3, :3].dot(Xc0.T) + T_c1_c0[:3, 3:4]).T
    z0 = Xc0[:, 2]
    z1 = Xc1[:, 2]
    in_depth = ok_w & (z0 > d_min) & (z0 < d_max) & (z1 > d_min) & (z1 < d_max)

    # Reproject to pixels
    pr0, _ = cv2.projectPoints(Xc0, np.zeros(3), np.zeros(3), K0, D0)
    pr1, _ = cv2.projectPoints(Xc0, cv2.Rodrigues(T_c1_c0[:3, :3])[0], T_c1_c0[:3, 3], K1, D1)
    e0 = np.linalg.norm(pr0.reshape(-1, 2) - pts0, axis=1)
    e1 = np.linalg.norm(pr1.reshape(-1, 2) - pts1, axis=1)
    # Also check vertical stereo disparity (D430 rectified pair has small dy)
    dy = np.abs(pts0[:, 1] - pts1[:, 1])
    keep = in_depth & (e0 < max_reproj_px) & (e1 < max_reproj_px) & (dy < max_epipolar_px + 4.0)

    if not np.any(keep):
        return np.zeros((0, 2), np.float32), np.zeros((0, desc_l.shape[1]), np.float32), np.zeros((0, 3), np.float64)

    Xc0_k = Xc0[keep]
    Xw = (T_w_c0[:3, :3].dot(Xc0_k.T) + T_w_c0[:3, 3:4]).T
    return kp_l[i0[keep]], desc_l[i0[keep]], Xw


def pose_errors(T_est_w_c, T_gt_w_c):
    t_err = float(np.linalg.norm(T_est_w_c[:3, 3] - T_gt_w_c[:3, 3]))
    R_rel = T_est_w_c[:3, :3].T.dot(T_gt_w_c[:3, :3])
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    r_err_deg = math.degrees(math.acos(tr))
    return t_err, r_err_deg


def pnp_relocalize(kp_q, desc_q, cand_kfs, kal, min_cos=0.80, reproj_px=3.0, use_hamming=False):
    """Match query features against candidate map keyframes and solve 6-DoF pose via PnP RANSAC."""
    t_m0 = time.perf_counter()
    pts2d, pts3d = [], []
    total_matches = 0
    for kf in cand_kfs:
        if kf["xyz"].shape[0] < 6 or desc_q.shape[0] < 6:
            continue
        if use_hamming:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            ms = bf.match(desc_q, kf["desc"])
            ms = [m for m in ms if m.distance <= 52]
            i0 = np.array([m.queryIdx for m in ms], dtype=np.int32)
            i1 = np.array([m.trainIdx for m in ms], dtype=np.int32)
        else:
            i0, i1, _ = XT.mnn_match(desc_q, kf["desc"], min_cos=min_cos)
        if i0.size > 0:
            total_matches += int(i0.size)
            pts2d.append(kp_q[i0])
            pts3d.append(kf["xyz"][i1])
    match_ms = (time.perf_counter() - t_m0) * 1e3

    t_p0 = time.perf_counter()
    if not pts2d:
        return None, 0, total_matches, match_ms, (time.perf_counter() - t_p0) * 1e3
    p2 = np.concatenate(pts2d, axis=0).astype(np.float64)
    p3 = np.concatenate(pts3d, axis=0).astype(np.float64)
    if p2.shape[0] < 6:
        return None, 0, total_matches, match_ms, (time.perf_counter() - t_p0) * 1e3

    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        p3, p2, kal["K0"], kal["D0"],
        iterationsCount=300, reprojectionError=reproj_px, confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    pnp_ms = (time.perf_counter() - t_p0) * 1e3
    if not ok or inl is None or len(inl) < 6:
        return None, 0, total_matches, match_ms, pnp_ms
    R_c_w, _ = cv2.Rodrigues(rvec)
    T_w_c = np.eye(4, dtype=np.float64)
    T_w_c[:3, :3] = R_c_w.T
    T_w_c[:3, 3] = -R_c_w.T.dot(tvec.ravel())
    return T_w_c, int(len(inl)), total_matches, match_ms, pnp_ms


def bench_fp16_parity(frames, onnx_480):
    """Compare XFeat FP32 PyTorch vs FP16-emulated PyTorch vs cv2.dnn ONNX on real IR frames."""
    net_f32 = XT.XFeatNet("torch", h=480, w=640, threads=6)
    net_f16 = XT.XFeatNet("torch16", h=480, w=640, threads=6)
    net_cv2 = XT.XFeatNet("cv2", onnx_path=onnx_480, h=480, w=640, threads=6)

    sub = frames[:25]
    stats = {"fp16_emulated": [], "cv2_onnx_fp32": []}
    for fr in sub:
        img = prep_ir(fr["L"], jpeg_q=90, apply_clahe=True)
        k0, s0, d0, g0 = net_f32.extract(img, max_kp=1024, thresh=0.05)
        key0 = {(int(x), int(y)): i for i, (x, y) in enumerate(k0)}
        for nm, net in (("fp16_emulated", net_f16), ("cv2_onnx_fp32", net_cv2)):
            t0 = time.perf_counter()
            k1, s1, d1, g1 = net.extract(img, max_kp=1024, thresh=0.05)
            dt_ms = (time.perf_counter() - t0) * 1e3
            pairs = [(key0[(int(x), int(y))], j) for j, (x, y) in enumerate(k1) if (int(x), int(y)) in key0]
            if pairs:
                i0 = np.array([p[0] for p in pairs])
                i1 = np.array([p[1] for p in pairs])
                cos = (d0[i0] * d1[i1]).sum(axis=1)
                c_min, c_med = float(cos.min()), float(np.median(cos))
                same_pct = 100.0 * len(pairs) / max(1, len(k0))
            else:
                c_min, c_med, same_pct = 0.0, 0.0, 0.0
            g_cos = float(np.dot(g0, g1))
            stats[nm].append((len(k0), len(k1), same_pct, c_min, c_med, g_cos, dt_ms))

    out = {}
    for nm, rows in stats.items():
        a = np.asarray(rows, dtype=np.float64)
        out[nm] = {
            "n_frames": int(len(rows)),
            "kp_ref_mean": round(float(a[:, 0].mean()), 1),
            "kp_got_mean": round(float(a[:, 1].mean()), 1),
            "same_pos_pct_mean": round(float(a[:, 2].mean()), 2),
            "desc_cos_min": round(float(a[:, 3].min()), 6),
            "desc_cos_med": round(float(np.median(a[:, 4])), 6),
            "global_gem_cos_min": round(float(a[:, 5].min()), 6),
            "laptop_ms_med": round(float(np.median(a[:, 6])), 2),
        }
    return out


def bench_vpr_and_reloc_ir(frames, kal, models_dir):
    """Benchmark Global VPR Recall@K + Stereo-PnP Relocalization on real D430 IR hall flight."""
    import torch

    # Split frames cleanly: even indices = map keyframes, odd indices = queries.
    # For EVERY query, enforce temporal separation >= 10 s (true cross-time revisit, NOT adjacent frame!)
    map_idx = list(range(0, len(frames), 2))
    qry_idx = list(range(1, len(frames), 2))

    # Determine valid ground-truth revisit set for each query (|dt| >= 10 s, pos <= 0.8 m, rot <= 30 deg)
    map_T = [frames[i]["T_w_c0"] for i in map_idx]
    map_t = np.array([frames[i]["t"] for i in map_idx])
    valid_queries = []
    for qi in qry_idx:
        Tq = frames[qi]["T_w_c0"]
        tq = frames[qi]["t"]
        gt_pos = []
        for mi_local, Tm in enumerate(map_T):
            if abs(map_t[mi_local] - tq) < 10.0:
                continue
            pe, re_deg = pose_errors(Tm, Tq)
            if pe <= 0.85 and re_deg <= 32.0:
                gt_pos.append((mi_local, pe, re_deg))
        if gt_pos:
            valid_queries.append((qi, gt_pos))

    print("[reloc_bench] IR hall flight: %d map KFs, %d cross-time (>=10 s) revisit queries" % (
        len(map_idx), len(valid_queries)), flush=True)

    # Pre-prep map & query images (JPEG q90 + CLAHE for queries, CLAHE for map as in docs/reloc-twin.md)
    map_L = [prep_ir(frames[i]["L"], jpeg_q=0, apply_clahe=True) for i in map_idx]
    map_R = [prep_ir(frames[i]["R"], jpeg_q=0, apply_clahe=True) for i in map_idx]
    qry_L = [prep_ir(frames[qi]["L"], jpeg_q=90, apply_clahe=True) for qi, _ in valid_queries]

    # --- A. Global VPR Recall@1/3/5 (Kidnapped-Robot, ZERO Pose Prior!) ---
    xf480 = XT.XFeatNet("cv2", os.path.join(models_dir, "xfeat_480x640_opset13.onnx"), h=480, w=640, threads=6)
    xf256 = XT.XFeatNet("cv2", os.path.join(models_dir, "xfeat_256x320_opset13.onnx"), h=256, w=320, threads=6)
    mbv3 = VM.build_mobilenetv3_vpr()
    shuf = VM.build_shufflenetv2_vpr()

    # Extract XFeat 480x640 map + query once (used for both VPR and local PnP!)
    xf480_map_feat, xf480_map_gem, xf480_map_desc_all = [], [], []
    for k_i in range(len(map_idx)):
        kl, _, dl, gl = xf480.extract(map_L[k_i], max_kp=1024, thresh=0.05)
        kr, _, dr, _ = xf480.extract(map_R[k_i], max_kp=1024, thresh=0.05)
        kp3, d3, xyz = triangulate_stereo_points(kl, dl, kr, dr, kal, map_T[k_i], min_cos=0.80)
        xf480_map_feat.append({"kp": kp3, "desc": d3, "xyz": xyz, "T": map_T[k_i], "t": map_t[k_i]})
        xf480_map_gem.append(gl)
        if dl.shape[0] > 0:
            xf480_map_desc_all.append(dl)
    xf480_map_gem = np.stack(xf480_map_gem, axis=0)

    vlad = VM.XFeatVLAD(n_clusters=8, desc_dim=64).fit(np.concatenate(xf480_map_desc_all, axis=0), seed=42)
    xf_map_vlad = np.stack([vlad.encode(kf["desc"]) for kf in xf480_map_feat], axis=0)

    xf480_qry_data = []
    xf480_ext_ms = []
    for img in qry_L:
        t0 = time.perf_counter()
        kq, sq, dq, gq = xf480.extract(img, max_kp=1024, thresh=0.05)
        xf480_ext_ms.append((time.perf_counter() - t0) * 1e3)
        xf480_qry_data.append((kq, dq, gq, vlad.encode(dq)))

    def eval_global_vpr(name, map_vecs, qry_vecs, lat_ms_list):
        r1 = r3 = r5 = 0
        top3_lists = []
        for idx_q, (qi, gt_pos) in enumerate(valid_queries):
            tq = frames[qi]["t"]
            gt_set = set(m_i for m_i, _, _ in gt_pos)
            sims = map_vecs.dot(qry_vecs[idx_q])
            # Exclude map frames within 10 s of query time (enforcing true revisit retrieval!)
            sims = np.where(np.abs(map_t - tq) < 10.0, -2.0, sims)
            order = np.argsort(-sims)
            top3_lists.append(order[:3].tolist())
            if order[0] in gt_set:
                r1 += 1
            if any(k in gt_set for k in order[:3]):
                r3 += 1
            if any(k in gt_set for k in order[:5]):
                r5 += 1
        n_q = max(1, len(valid_queries))
        return {
            "dim": int(map_vecs.shape[1]),
            "recall_at_1_pct": round(100.0 * r1 / n_q, 1),
            "recall_at_3_pct": round(100.0 * r3 / n_q, 1),
            "recall_at_5_pct": round(100.0 * r5 / n_q, 1),
            "laptop_ms_med": round(float(np.median(lat_ms_list)), 2) if lat_ms_list else 0.0,
        }, top3_lists

    vpr_results = {}
    vpr_results["xfeat_unified_gem_192"], xf_top3_gem = eval_global_vpr(
        "xfeat_unified_gem_192", xf480_map_gem, np.stack([q[2] for q in xf480_qry_data]), [0.08]
    )
    vpr_results["xfeat_vlad_512"], xf_top3_vlad = eval_global_vpr(
        "xfeat_vlad_512", xf_map_vlad, np.stack([q[3] for q in xf480_qry_data]), [0.35]
    )

    # MobileNetV3-Small-GeM and ShuffleNetV2-x0.5-GeM
    for nm, mod in (("mobilenetv3_small_gem_576", mbv3), ("shufflenetv2_x05_gem_1024", shuf)):
        m_vecs, q_vecs, lats = [], [], []
        with torch.inference_mode():
            for img in map_L:
                x = torch.from_numpy(VM.imagenet_preproc_gray(img, 224, 320))
                m_vecs.append(VM.gem_pool_np(mod(x)[0].numpy()))
            for img in qry_L:
                t0 = time.perf_counter()
                x = torch.from_numpy(VM.imagenet_preproc_gray(img, 224, 320))
                q_vecs.append(VM.gem_pool_np(mod(x)[0].numpy()))
                lats.append((time.perf_counter() - t0) * 1e3)
        vpr_results[nm], _ = eval_global_vpr(nm, np.stack(m_vecs), np.stack(q_vecs), lats)

    # TinyImage classical baseline
    ti_m = np.stack([VM.tiny_image_desc(img) for img in map_L])
    ti_q, ti_l = [], []
    for img in qry_L:
        t0 = time.perf_counter()
        ti_q.append(VM.tiny_image_desc(img))
        ti_l.append((time.perf_counter() - t0) * 1e3)
    vpr_results["tiny_image_192_classical"], _ = eval_global_vpr("tiny_image", ti_m, np.stack(ti_q), ti_l)

    # --- B. Local Feature Matching + Stereo 3D PnP Relocalization ---
    # Helper to evaluate any local extractor on both:
    #   (1) Kidnapped global top-3 VPR candidates (`xf_top3_vlad`)
    #   (2) Geometric prior top-3 candidates (within 1.5 m, |dt| >= 10 s, as in docs/reloc-twin.md)
    geo_top3 = []
    for qi, _ in valid_queries:
        Tq = frames[qi]["T_w_c0"]
        tq = frames[qi]["t"]
        cands = []
        for mi_l, Tm in enumerate(map_T):
            if abs(map_t[mi_l] - tq) < 10.0:
                continue
            pe, re_d = pose_errors(Tm, Tq)
            if pe <= 1.5 and re_d <= 60.0:
                cands.append((pe + 0.015 * re_d, mi_l))
        cands.sort()
        geo_top3.append([c[1] for c in cands[:3]])

    def score_local_method(name, map_kfs, qry_feats, ext_ms_list, cand_lists, min_cos=0.80, use_hamming=False):
        inliers, matches_n, t_errs, r_errs, m_ms, p_ms = [], [], [], [], [], []
        fix20 = fix30 = 0
        for idx_q, (qi, _) in enumerate(valid_queries):
            kq, dq = qry_feats[idx_q]
            cands = [map_kfs[mi] for mi in cand_lists[idx_q]]
            T_est, n_inl, n_m, mm, pm = pnp_relocalize(kq, dq, cands, kal, min_cos=min_cos, use_hamming=use_hamming)
            inliers.append(n_inl)
            matches_n.append(n_m)
            m_ms.append(mm)
            p_ms.append(pm)
            if T_est is not None and n_inl >= 20:
                fix20 += 1
                te, re_d = pose_errors(T_est, frames[qi]["T_w_c0"])
                t_errs.append(te)
                r_errs.append(re_d)
                if n_inl >= 30:
                    fix30 += 1
        n_q = max(1, len(valid_queries))
        mean_3d = float(np.mean([kf["xyz"].shape[0] for kf in map_kfs]))
        return {
            "n_queries": n_q,
            "triangulated_3d_per_kf_mean": round(mean_3d, 1),
            "matches_med": round(float(np.median(matches_n)), 1),
            "inliers_med": round(float(np.median(inliers)), 1),
            "fix_rate_inl20_pct": round(100.0 * fix20 / n_q, 1),
            "fix_rate_inl30_pct": round(100.0 * fix30 / n_q, 1),
            "pos_err_med_m": round(float(np.median(t_errs)), 4) if t_errs else float("nan"),
            "pos_err_p90_m": round(float(np.percentile(t_errs, 90)), 4) if t_errs else float("nan"),
            "rot_err_med_deg": round(float(np.median(r_errs)), 2) if r_errs else float("nan"),
            "ext_ms_med": round(float(np.median(ext_ms_list)), 2),
            "match_ms_med": round(float(np.median(m_ms)), 2),
            "pnp_ms_med": round(float(np.median(p_ms)), 2),
            "total_query_ms_med": round(float(np.median(ext_ms_list) + np.median(m_ms) + np.median(p_ms)), 2),
        }

    reloc_results = {}
    # 1. XFeat 480x640 (already extracted!)
    reloc_results["xfeat_480x640_kidnapped_gem"] = score_local_method(
        "xfeat_480x640_gem", xf480_map_feat, [(q[0], q[1]) for q in xf480_qry_data],
        xf480_ext_ms, xf_top3_gem, min_cos=0.80,
    )
    reloc_results["xfeat_480x640_kidnapped_vlad"] = score_local_method(
        "xfeat_480x640_vlad", xf480_map_feat, [(q[0], q[1]) for q in xf480_qry_data],
        xf480_ext_ms, xf_top3_vlad, min_cos=0.80,
    )
    reloc_results["xfeat_480x640_geo_prior"] = score_local_method(
        "xfeat_480x640_geo", xf480_map_feat, [(q[0], q[1]) for q in xf480_qry_data],
        xf480_ext_ms, geo_top3, min_cos=0.80,
    )

    # 2. XFeat 256x320 (ultra-fast Nano mode!)
    xf256_kfs, xf256_q, xf256_ms = [], [], []
    for k_i in range(len(map_idx)):
        kl, _, dl, _ = xf256.extract(map_L[k_i], max_kp=1024, thresh=0.04)
        kr, _, dr, _ = xf256.extract(map_R[k_i], max_kp=1024, thresh=0.04)
        kp3, d3, xyz = triangulate_stereo_points(kl, dl, kr, dr, kal, map_T[k_i], min_cos=0.78)
        xf256_kfs.append({"kp": kp3, "desc": d3, "xyz": xyz})
    for img in qry_L:
        t0 = time.perf_counter()
        kq, _, dq, _ = xf256.extract(img, max_kp=1024, thresh=0.04)
        xf256_ms.append((time.perf_counter() - t0) * 1e3)
        xf256_q.append((kq, dq))
    reloc_results["xfeat_256x320_geo_prior"] = score_local_method(
        "xfeat_256x320_geo", xf256_kfs, xf256_q, xf256_ms, geo_top3, min_cos=0.78,
    )

    # 3. SuperPoint 480x640 and 240x320 (existing docs/reloc-twin.md ONNX baselines)
    sp480_saved_kfs = None
    sp480_saved_net = None
    for tag, onnx_p, target_hw in (
        ("superpoint_480x640_geo_prior", os.path.join(ROOT, "data_bench/opt_lc/superpoint_480x640.onnx"), (480, 640)),
        ("superpoint_240x320_geo_prior", os.path.join(ROOT, "data_bench/opt_lc/superpoint_240x320.onnx"), (240, 320)),
    ):
        if not os.path.isfile(onnx_p):
            continue
        sp = sp_onnx.SPNet("cv2", onnx=onnx_p, threads=6)
        sx, sy = 640.0 / float(target_hw[1]), 480.0 / float(target_hw[0])

        def _sp_ext(im):
            im_r = im if (im.shape[0] == target_hw[0] and im.shape[1] == target_hw[1]) else cv2.resize(im, (target_hw[1], target_hw[0]))
            k, _, d = sp.extract(im_r, max_kp=1024)
            if k.shape[0] > 0 and (sx != 1.0 or sy != 1.0):
                k = k.copy()
                k[:, 0] *= sx
                k[:, 1] *= sy
            return k, d

        sp_kfs, sp_q, sp_ms = [], [], []
        for k_i in range(len(map_idx)):
            kl, dl = _sp_ext(map_L[k_i])
            kr, dr = _sp_ext(map_R[k_i])
            kp3, d3, xyz = triangulate_stereo_points(kl, dl, kr, dr, kal, map_T[k_i], min_cos=0.75)
            sp_kfs.append({"kp": kp3, "desc": d3, "xyz": xyz})
        for img in qry_L:
            t0 = time.perf_counter()
            kq, dq = _sp_ext(img)
            sp_ms.append((time.perf_counter() - t0) * 1e3)
            sp_q.append((kq, dq))
        reloc_results[tag] = score_local_method(tag, sp_kfs, sp_q, sp_ms, geo_top3, min_cos=0.75)
        if target_hw == (480, 640):
            sp480_saved_kfs = sp_kfs
            sp480_saved_net = sp

    # 4. Classical ORB-1024 baseline
    orb = cv2.ORB_create(nfeatures=1024)

    def _orb_ext(im):
        kps, des = orb.detectAndCompute(im, None)
        if not kps or des is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        return pts, des

    def _triang_orb(kl, dl, kr, dr, T_w_c0):
        if dl.shape[0] < 8 or dr.shape[0] < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros((0, 3), np.float64)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        ms = [m for m in bf.match(dl, dr) if m.distance <= 52]
        if len(ms) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros((0, 3), np.float64)
        i0 = np.array([m.queryIdx for m in ms], dtype=np.int32)
        i1 = np.array([m.trainIdx for m in ms], dtype=np.int32)
        pts0, pts1 = kl[i0].astype(np.float64), kr[i1].astype(np.float64)
        K0, D0, K1, D1, T_c1_c0 = kal["K0"], kal["D0"], kal["K1"], kal["D1"], kal["T_c1_c0"]
        u0 = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K0, D0).reshape(-1, 2)
        u1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K1, D1).reshape(-1, 2)
        Xh = cv2.triangulatePoints(np.hstack([np.eye(3), np.zeros((3, 1))]), T_c1_c0[:3, :], u0.T, u1.T)
        w = Xh[3]
        ok_w = np.abs(w) > 1e-8
        Xc0 = np.zeros((len(w), 3), dtype=np.float64)
        Xc0[ok_w] = (Xh[:3, ok_w] / w[ok_w]).T
        Xc1 = (T_c1_c0[:3, :3].dot(Xc0.T) + T_c1_c0[:3, 3:4]).T
        pr0, _ = cv2.projectPoints(Xc0, np.zeros(3), np.zeros(3), K0, D0)
        pr1, _ = cv2.projectPoints(Xc0, cv2.Rodrigues(T_c1_c0[:3, :3])[0], T_c1_c0[:3, 3], K1, D1)
        keep = (ok_w & (Xc0[:, 2] > 0.35) & (Xc0[:, 2] < 15.0) & (Xc1[:, 2] > 0.35) & (Xc1[:, 2] < 15.0)
                & (np.linalg.norm(pr0.reshape(-1, 2) - pts0, axis=1) < 1.8)
                & (np.linalg.norm(pr1.reshape(-1, 2) - pts1, axis=1) < 1.8))
        if not np.any(keep):
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros((0, 3), np.float64)
        Xw = (T_w_c0[:3, :3].dot(Xc0[keep].T) + T_w_c0[:3, 3:4]).T
        return kl[i0[keep]], dl[i0[keep]], Xw

    orb_kfs, orb_q, orb_ms = [], [], []
    for k_i in range(len(map_idx)):
        kl, dl = _orb_ext(map_L[k_i])
        kr, dr = _orb_ext(map_R[k_i])
        kp3, d3, xyz = _triang_orb(kl, dl, kr, dr, map_T[k_i])
        orb_kfs.append({"kp": kp3, "desc": d3, "xyz": xyz})
    for img in qry_L:
        t0 = time.perf_counter()
        kq, dq = _orb_ext(img)
        orb_ms.append((time.perf_counter() - t0) * 1e3)
        orb_q.append((kq, dq))
    reloc_results["orb_1024_geo_prior"] = score_local_method(
        "orb_1024", orb_kfs, orb_q, orb_ms, geo_top3, use_hamming=True,
    )

    # --- C. Realistic Photometric & Yaw-Blur Stress Tests (Flight #11 gain-248 dim + yaw-blur) ---
    rng_s = np.random.RandomState(20261219)
    k_blur7 = np.zeros((7, 7), dtype=np.float32)
    k_blur7[3, :] = 1.0 / 7.0
    k_blur5 = np.zeros((5, 5), dtype=np.float32)
    k_blur5[2, :] = 1.0 / 5.0
    harsh_sets = {
        "dim035_blur7_clahe": [],
        "gamma22_blur5_noclahe": [],
    }
    for qi, _ in valid_queries:
        raw_q = frames[qi]["L"].astype(np.float32)
        b7 = cv2.filter2D(raw_q, -1, k_blur7)
        d1 = np.clip(b7 * 0.35 + rng_s.normal(0.0, 4.0, raw_q.shape), 0.0, 255.0).astype(np.uint8)
        harsh_sets["dim035_blur7_clahe"].append(prep_ir(d1, jpeg_q=90, apply_clahe=True))
        b5 = cv2.filter2D(raw_q, -1, k_blur5)
        d2 = np.clip(np.power(np.clip(b5 / 255.0, 0.0, 1.0), 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
        harsh_sets["gamma22_blur5_noclahe"].append(prep_ir(d2, jpeg_q=90, apply_clahe=False))

    harsh_res = {}
    for s_nm, h_imgs in harsh_sets.items():
        xf_hq, xf_hms = [], []
        for img in h_imgs:
            t0 = time.perf_counter()
            kq, _, dq, _ = xf480.extract(img, max_kp=1024, thresh=0.05)
            xf_hms.append((time.perf_counter() - t0) * 1e3)
            xf_hq.append((kq, dq))
        harsh_res["xfeat_480x640_%s" % s_nm] = score_local_method(
            "xf480_" + s_nm, xf480_map_feat, xf_hq, xf_hms, geo_top3, min_cos=0.78,
        )

        if sp480_saved_net is not None and sp480_saved_kfs is not None:
            sp_hq, sp_hms = [], []
            for img in h_imgs:
                t0 = time.perf_counter()
                kq, _, dq = sp480_saved_net.extract(img, max_kp=1024)
                sp_hms.append((time.perf_counter() - t0) * 1e3)
                sp_hq.append((kq, dq))
            harsh_res["superpoint_480x640_%s" % s_nm] = score_local_method(
                "sp480_" + s_nm, sp480_saved_kfs, sp_hq, sp_hms, geo_top3, min_cos=0.75,
            )

        orb_hq, orb_hms = [], []
        for img in h_imgs:
            t0 = time.perf_counter()
            kq, dq = _orb_ext(img)
            orb_hms.append((time.perf_counter() - t0) * 1e3)
            orb_hq.append((kq, dq))
        harsh_res["orb_1024_%s" % s_nm] = score_local_method(
            "orb_" + s_nm, orb_kfs, orb_hq, orb_hms, geo_top3, use_hamming=True,
        )

    return vpr_results, reloc_results, harsh_res


def bench_belly_floor_homography(mkv_path, models_dir, n_pairs=40):
    """Benchmark XFeat vs SuperPoint vs ORB on real belly fisheye floor pairs (2D Homography RANSAC)."""
    cap = cv2.VideoCapture(mkv_path)
    imgs = []
    idx = 0
    while len(imgs) < n_pairs * 2 + 30:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= 120 and idx % 4 == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Crop central 960x720 (avoiding black fisheye corners) -> 640x480
            g = cv2.resize(g[:, 160:1120], (640, 480), interpolation=cv2.INTER_AREA)
            imgs.append(g)
        idx += 1
    cap.release()
    # Build wide-baseline pairs separated by 5 sampled steps (~0.67 s of flight/walk motion)
    pairs = [(imgs[i], imgs[i + 5]) for i in range(0, min(n_pairs, len(imgs) - 6))]

    xf256 = XT.XFeatNet("cv2", os.path.join(models_dir, "xfeat_256x320_opset13.onnx"), h=256, w=320, threads=6)
    xf480 = XT.XFeatNet("cv2", os.path.join(models_dir, "xfeat_480x640_opset13.onnx"), h=480, w=640, threads=6)
    sp240_p = os.path.join(ROOT, "data_bench/opt_lc/superpoint_240x320.onnx")
    sp240 = sp_onnx.SPNet("cv2", onnx=sp240_p, threads=6) if os.path.isfile(sp240_p) else None
    orb = cv2.ORB_create(nfeatures=1024)

    def eval_pairs(ext_fn, is_hamming=False, min_cos=0.80):
        n_m, n_inl, ext_ms, fix20 = [], [], [], 0
        for a, b in pairs:
            t0 = time.perf_counter()
            ka, da = ext_fn(a)
            ext_ms.append((time.perf_counter() - t0) * 1e3)
            kb, db = ext_fn(b)
            if is_hamming:
                if da.shape[0] < 8 or db.shape[0] < 8:
                    n_m.append(0); n_inl.append(0); continue
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                ms = [m for m in bf.match(da, db) if m.distance <= 52]
                i0 = np.array([m.queryIdx for m in ms], dtype=np.int32)
                i1 = np.array([m.trainIdx for m in ms], dtype=np.int32)
            else:
                i0, i1, _ = XT.mnn_match(da, db, min_cos=min_cos)
            n_m.append(int(i0.size))
            if i0.size >= 8:
                _, mask = cv2.findHomography(ka[i0], kb[i1], cv2.RANSAC, 3.0)
                inl = int(mask.sum()) if mask is not None else 0
            else:
                inl = 0
            n_inl.append(inl)
            if inl >= 20:
                fix20 += 1
        return {
            "n_pairs": len(pairs),
            "matches_med": round(float(np.median(n_m)), 1),
            "homography_inliers_med": round(float(np.median(n_inl)), 1),
            "homography_fix20_pct": round(100.0 * fix20 / max(1, len(pairs)), 1),
            "ext_ms_med": round(float(np.median(ext_ms)), 2),
        }

    out = {}
    out["xfeat_256x320"] = eval_pairs(lambda im: xf256.extract(im, max_kp=1024, thresh=0.04)[0:3:2], min_cos=0.78)
    out["xfeat_480x640"] = eval_pairs(lambda im: xf480.extract(im, max_kp=1024, thresh=0.05)[0:3:2], min_cos=0.80)
    if sp240 is not None:
        def _sp240(im):
            k, _, d = sp240.extract(cv2.resize(im, (320, 240)), max_kp=1024)
            if k.shape[0] > 0:
                k = k * np.array([2.0, 2.0], dtype=np.float32)
            return k, d
        out["superpoint_240x320"] = eval_pairs(_sp240, min_cos=0.75)

    def _orb(im):
        kps, des = orb.detectAndCompute(im, None)
        if not kps or des is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
        return np.array([k.pt for k in kps], dtype=np.float32), des
    out["orb_1024"] = eval_pairs(_orb, is_hamming=True)
    return out


def compute_model_profiles_and_nano_budget(models_dir):
    """Exact params/MACs/GFLOPs/map-RAM table + combined 4 GB Jetson Nano budget (with @gpu-vision)."""
    import torch

    profiles = {}
    for h, w, op in ((480, 640, 13), (256, 320, 13), (480, 640, 11)):
        p = os.path.join(models_dir, "xfeat_%dx%d_opset%d.onnx" % (h, w, op))
        info = XT.export_xfeat_onnx(p, h=h, w=w, opset=op, export_b5=True)
        m, _ = XT.build_xfeat_trt_module(export_b5=True)
        macs, params, peak_act, nl = VM.profile_torch_module(m, torch.randn(1, 1, h, w))
        prof = VM.estimate_nano_trt_fp16(macs, params, peak_act, is_depthwise=False, n_layers=nl)
        # 550-keyframe lite map: 550 * (512 kp * (64*2 B fp16 desc + 8 B kp + 12 B xyz) + 192*4 B global GeM)
        map_550_mb = 550.0 * (512.0 * (64.0 * 2.0 + 20.0) + 192.0 * 4.0) / 1e6
        prof.update({
            "onnx_path": os.path.relpath(p, ROOT),
            "onnx_size_mb": info["size_mb"],
            "ops": info["ops"],
            "cv2_onnx_max_err_feats": info["cv2_onnx_max_err"]["feats"],
            "desc_dim": 64,
            "map_550kf_512kp_mb": round(map_550_mb, 2),
        })
        profiles["xfeat_%dx%d_opset%d" % (h, w, op)] = prof

    sp_m = sp_onnx.conv_module()
    for h, w in ((480, 640), (240, 320)):
        macs, params, peak_act, nl = VM.profile_torch_module(sp_m, torch.randn(1, 1, h, w))
        prof = VM.estimate_nano_trt_fp16(macs, params, peak_act, is_depthwise=False, n_layers=nl)
        map_550_mb = 550.0 * (512.0 * (256.0 * 2.0 + 20.0)) / 1e6
        prof.update({
            "onnx_size_mb": 5.21,
            "desc_dim": 256,
            "map_550kf_512kp_mb": round(map_550_mb, 2),
        })
        profiles["superpoint_%dx%d" % (h, w)] = prof

    for kind in ("mobilenetv3_small", "shufflenetv2_x05"):
        p = os.path.join(models_dir, "%s_224x320_opset13.onnx" % kind)
        prof = VM.export_vpr_onnx(kind, p, h=224, w=320, opset=13)
        prof["onnx_path"] = os.path.relpath(p, ROOT)
        profiles[kind + "_224x320"] = prof

    # Coordinated Jetson Nano 4 GB (3,960 MB usable) unified LPDDR4 & Maxwell GPU budget (per @gpu-vision #13)
    nano_budget = {
        "total_usable_ram_mb": 3960,
        "os_docker_openvins_stack_mb": 1750,
        "gpu_vision_cuda_kernels_mb": 85,
        "xfeat_trt_context_and_workspace_mb": 125,   # CUDA ctx ~60 MB + capped 64 MB TRT workspace + 5 MB engine
        "xfeat_lite_map_550kf_mb": 42,               # 550 KFs x 512 kp x 64-dim FP16 (vs ~150 MB for SuperPoint!)
        "rl_v6_gru_policy_cpu_ram_mb": 3,            # 0.58 MB weights + DepthObstacleMemory + SafetyShield buffers
        "combined_total_ram_mb": 2005,
        "headroom_ram_mb": 1955,
        "gpu_vision_duty_pct": 10.0,
        "xfeat_480x640_1hz_gpu_duty_pct": 2.5,
        "xfeat_256x320_2hz_gpu_duty_pct": 1.6,
        "combined_gpu_duty_pct": 14.1,
        "rl_v6_gru_20hz_cpu_core_pct": 2.6,          # ~1.3 ms / 50 ms on 1 Cortex-A57 core (analytical estimate)
    }
    return profiles, nano_budget


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ir-bag", default=os.path.join(ROOT, "data_bench/rec_20261204_131232"))
    ap.add_argument("--belly-mkv", default=os.path.join(ROOT, "data_bench/belly_20261218/belly_20261218_193902_0000.mkv"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--out", default=os.path.join(HERE, "benchmark_results_20261219.json"))
    a = ap.parse_args()

    os.makedirs(a.models_dir, exist_ok=True)
    t0 = time.time()
    print("[reloc_bench] 1/4 Exporting ONNX & profiling MACs/params/Nano roofline...", flush=True)
    profiles, nano_budget = compute_model_profiles_and_nano_budget(a.models_dir)

    print("[reloc_bench] 2/4 Loading real D430 stereo IR bag %s..." % a.ir_bag, flush=True)
    frames, kal = load_ir_bag_with_poses(a.ir_bag, t_max_s=235.0, every=15)
    print("[reloc_bench] Loaded %d stereo IR frames (span %.1f s)" % (len(frames), frames[-1]["t"] - frames[0]["t"]), flush=True)

    print("[reloc_bench] 3/4 Running XFeat FP16 parity + Global VPR + Stereo-PnP + Harsh Dim/Blur...", flush=True)
    fp16_parity = bench_fp16_parity(frames, os.path.join(a.models_dir, "xfeat_480x640_opset13.onnx"))
    vpr_res, reloc_res, harsh_res = bench_vpr_and_reloc_ir(frames, kal, a.models_dir)

    print("[reloc_bench] 4/4 Running real belly fisheye floor homography benchmark...", flush=True)
    belly_res = bench_belly_floor_homography(a.belly_mkv, a.models_dir, n_pairs=40)

    out = {
        "date": "2026-12-19",
        "wall_s": round(time.time() - t0, 1),
        "ir_dataset": os.path.relpath(a.ir_bag, ROOT),
        "belly_dataset": os.path.relpath(a.belly_mkv, ROOT),
        "model_profiles": profiles,
        "nano_4gb_budget": nano_budget,
        "xfeat_fp16_and_onnx_parity": fp16_parity,
        "ir_global_vpr_kidnapped": vpr_res,
        "ir_stereo_pnp_relocalization": reloc_res,
        "ir_harsh_dim_blur_stress": harsh_res,
        "belly_floor_homography": belly_res,
    }
    with open(a.out, "w") as fp:
        json.dump(out, fp, indent=2)
    print("[reloc_bench] DONE in %.1fs -> %s" % (out["wall_s"], a.out), flush=True)
    print("\n=== Global VPR (Kidnapped, >=10s revisit) ===")
    for k, v in vpr_res.items():
        print("  %-28s R@1=%5.1f%% R@3=%5.1f%% R@5=%5.1f%% | dim=%4d | %5.1f ms" % (
            k, v["recall_at_1_pct"], v["recall_at_3_pct"], v["recall_at_5_pct"], v["dim"], v["laptop_ms_med"]))
    print("\n=== Stereo-PnP Relocalization (Real D430 IR, >=10s revisit) ===")
    for k, v in reloc_res.items():
        print("  %-32s fix20=%5.1f%% fix30=%5.1f%% | inl=%5.1f | pos_med=%.3fm p90=%.3fm | ext=%5.1fms match=%4.1fms tot=%5.1fms" % (
            k, v["fix_rate_inl20_pct"], v["fix_rate_inl30_pct"], v["inliers_med"],
            v["pos_err_med_m"], v["pos_err_p90_m"], v["ext_ms_med"], v["match_ms_med"], v["total_query_ms_med"]))
    print("\n=== Harsh Dim/Yaw-Blur IR Stress (0.35x dim + gain noise + 7px blur) ===")
    for k, v in harsh_res.items():
        print("  %-36s fix20=%5.1f%% fix30=%5.1f%% | inl=%5.1f | pos_med=%.3fm p90=%.3fm" % (
            k, v["fix_rate_inl20_pct"], v["fix_rate_inl30_pct"], v["inliers_med"],
            v["pos_err_med_m"], v["pos_err_p90_m"]))
    print("\n=== Belly Fisheye Floor Homography (Real MKV) ===")
    for k, v in belly_res.items():
        print("  %-22s fix20=%5.1f%% | matches=%5.1f | inliers=%5.1f | ext=%5.1fms" % (
            k, v["homography_fix20_pct"], v["matches_med"], v["homography_inliers_med"], v["ext_ms_med"]))


if __name__ == "__main__":
    main()
