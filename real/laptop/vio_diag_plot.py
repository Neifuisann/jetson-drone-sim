#!/usr/bin/env python3
"""Unified Cycle 1 VIO, Loop-Closure, and Stereo-Obstacle Diagnostic & Benchmark Tool.

Modes:
  --make-tm-bag   Generate offline ToneMapper v2 ROS 2 bag from a raw IR bag (without editing source bag)
  --ir            Render IR & ToneMapper diagnostics (ir_tm_<tag>.png)
  --tracks        Render OpenVINS-equivalent FAST+KLT track diagnostics (klt_tracks_<tag>.png)
  --traj          Render OpenVINS trajectory & step-jump diagnostics (traj_diag_<tag>.png)
  --lc            Render Loop-Closure diagnostics (lc_121922_*, lc_131232_*, lc_cross_*)
  --depth-bench   Run stereo depth obstacle & free-space benchmark + render depth_*.png plots
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(ROOT, "real/jetson"))
sys.path.insert(0, os.path.join(ROOT, "real/loopclose"))

from rs_ir_pub import BLACK, ToneMapper, parse_roi, roi_stats  # noqa: E402
from depth_obstacle import Obstacles, UNKNOWN as OBS_UNK, passive_stereo_depth  # noqa: E402
from obstacle_px4 import (  # noqa: E402
    CLEAR, NB, INC, UNKNOWN, ObstacleFilter, lidar_bins, merge, persist_depth, rebin_depth,
)


# --------------------------------------------------------------------------- Bag Readers
def _open_reader(bag_path, topics):
    import rosbag2_py
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    avail = {t.name: t for t in r.get_all_topics_and_types()}
    want = [t for t in topics if t in avail]
    if want:
        r.set_filter(rosbag2_py.StorageFilter(topics=want))
    types = {t: get_message(avail[t].type) for t in want}
    return r, types


def read_ir_imu_exp(bag_path, need_right=False, need_imu=True):
    """Read infra1, optional infra2, exposure, and optional fmu_imu without needing px4_msgs."""
    from rclpy.serialization import deserialize_message
    topics = ["/camera/infra1/image_rect_raw", "/camera/infra1/exposure"]
    if need_right:
        topics.append("/camera/infra2/image_rect_raw")
    if need_imu:
        topics.append("/fmu_imu")
    r, types = _open_reader(bag_path, topics)
    l_dict, r_dict, exp_list, imu_list = {}, {}, [], []
    while r.has_next():
        topic, data, _ = r.read_next()
        m = deserialize_message(data, types[topic])
        if topic == "/camera/infra1/image_rect_raw":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
            l_dict[ns] = img
        elif topic == "/camera/infra2/image_rect_raw":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
            r_dict[ns] = img
        elif topic == "/camera/infra1/exposure":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            exp_list.append((ns, float(m.vector.x), float(m.vector.y), float(m.vector.z)))
        elif topic == "/fmu_imu":
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            g, a = m.angular_velocity, m.linear_acceleration
            imu_list.append((t, g.x, g.y, g.z, a.x, a.y, a.z))
    stamps = sorted(l_dict)
    if need_right:
        stamps = [s for s in stamps if s in r_dict]
    exp_arr = np.array(exp_list, dtype=np.float64) if exp_list else np.zeros((0, 4))
    if len(exp_arr):
        exp_arr = exp_arr[np.argsort(exp_arr[:, 0])]
    imu_arr = np.array(imu_list, dtype=np.float64) if imu_list else np.zeros((0, 7))
    if len(imu_arr):
        imu_arr = imu_arr[np.argsort(imu_arr[:, 0])]
    frames = [(s, l_dict[s], r_dict[s] if need_right else None) for s in stamps]
    return frames, exp_arr, imu_arr


def match_exp(ns, exp_arr):
    if not len(exp_arr):
        return 12000.0, 64.0, 50.0, False
    idx = int(np.searchsorted(exp_arr[:, 0], float(ns)))
    if idx >= len(exp_arr):
        idx = len(exp_arr) - 1
    elif idx > 0 and abs(exp_arr[idx - 1, 0] - ns) <= abs(exp_arr[idx, 0] - ns):
        idx -= 1
    return float(exp_arr[idx, 1]), float(exp_arr[idx, 2]), float(exp_arr[idx, 3]), True


def apply_tm_sequence(frames, exp_arr, tm_kw=None):
    """Apply ToneMapper v2 sequentially to (ns, L, R) pairs; returns [(ns, L_tm, R_tm, p50, exp, gain, knee)]."""
    tm = ToneMapper(**(tm_kw or {}))
    roi = None
    out = []
    for ns, L, Rr in frames:
        if roi is None:
            roi = parse_roi("0.10,0.25,0.90,0.875", L.shape[1], L.shape[0])
        p50, _, _ = roi_stats(L, roi)
        exp_us, gain, _, have_md = match_exp(ns, exp_arr)
        lut = tm.lut(p50, exp_us, gain, have_md=have_md)
        g_norm = max(0.0, min(1.0, (gain - 16.0) / 232.0)) if have_md else 0.5
        knee_dn = 1.0 + 3.2 * g_norm
        L_tm = tm.process(L, lut)
        R_tm = tm.process(Rr, lut) if Rr is not None else None
        out.append((ns, L_tm, R_tm, p50, exp_us, gain, knee_dn))
    return out


def _tm_kw_from_args(a):
    return dict(c=a.tm_c, headroom=a.tm_headroom, clahe_clip=a.tm_clahe, glare_thr=a.tm_glare_thr)


# --------------------------------------------------------------------------- Mode 1: --make-tm-bag
def cmd_make_tm_bag(a):
    import rosbag2_py
    from rclpy.serialization import deserialize_message, serialize_message
    from sensor_msgs.msg import Image
    assert os.path.isdir(a.bag), "Bag not found: %s" % a.bag
    if os.path.exists(a.out_dir):
        shutil.rmtree(a.out_dir)
    tm_kw = _tm_kw_from_args(a)
    print("make-tm-bag: computing ToneMapper LUTs (%s) for %s ..." % (tm_kw, a.bag), flush=True)
    frames, exp_arr, _ = read_ir_imu_exp(a.bag, need_right=False, need_imu=False)
    tm = ToneMapper(**tm_kw)
    roi = None
    luts = {}
    for ns, L, _ in frames:
        if roi is None:
            roi = parse_roi("0.10,0.25,0.90,0.875", L.shape[1], L.shape[0])
        p50, _, _ = roi_stats(L, roi)
        exp_us, gain, _, have_md = match_exp(ns, exp_arr)
        luts[ns] = tm.lut(p50, exp_us, gain, have_md=have_md)

    keep_topics = ["/fmu_imu", "/camera/infra1/image_rect_raw",
                   "/camera/infra2/image_rect_raw", "/camera/infra1/exposure"]
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    avail = {t.name: t for t in r.get_all_topics_and_types()}
    want = [t for t in keep_topics if t in avail]
    r.set_filter(rosbag2_py.StorageFilter(topics=want))

    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=a.out_dir, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    for tname in want:
        w.create_topic(avail[tname])

    sorted_ns = np.array(sorted(luts.keys()), dtype=np.int64)
    n_l = n_r = n_other = 0
    while r.has_next():
        topic, data, t_bag = r.read_next()
        if topic in ("/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw"):
            m = deserialize_message(data, Image)
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            lut = luts.get(ns)
            if lut is None:
                idx = int(np.argmin(np.abs(sorted_ns - ns)))
                lut = luts[int(sorted_ns[idx])]
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
            out_img = tm.process(img, lut)
            m.data = out_img.tobytes()
            m.step = m.width
            w.write(topic, serialize_message(m), t_bag)
            if topic.endswith("infra1/image_rect_raw"):
                n_l += 1
            else:
                n_r += 1
        else:
            w.write(topic, data, t_bag)
            n_other += 1
    del w, r
    for yf in glob.glob(os.path.join(a.bag, "*.yaml")):
        if os.path.basename(yf) != "metadata.yaml":
            shutil.copy2(yf, a.out_dir)
    print("make-tm-bag: wrote %s (L=%d, R=%d, other=%d)" % (a.out_dir, n_l, n_r, n_other), flush=True)


# --------------------------------------------------------------------------- Mode 2: --ir
def cmd_ir(a):
    frames, exp_arr, imu_arr = read_ir_imu_exp(a.bag, need_right=False, need_imu=True)
    ts_rel = np.array([(s - frames[0][0]) * 1e-9 for s, _, _ in frames])
    tm_seq = apply_tm_sequence(frames, exp_arr, _tm_kw_from_args(a)) if a.apply_tm else None
    clahe10 = cv2.createCLAHE(10.0, (8, 8))
    fast = cv2.FastFeatureDetector_create(10, nonmaxSuppression=True)

    # Full-bag time series
    exp_s, gain_s, p50_s, f_none, f_cl10, f_tm = [], [], [], [], [], []
    roi = None
    for idx, (ns, L, _) in enumerate(frames):
        if roi is None:
            roi = parse_roi("0.10,0.25,0.90,0.875", L.shape[1], L.shape[0])
        p50, _, _ = roi_stats(L, roi)
        ex, gn, _, _ = match_exp(ns, exp_arr)
        exp_s.append(ex); gain_s.append(gn); p50_s.append(p50)
        Ld = cv2.pyrDown(L)
        f_none.append(len(fast.detect(Ld)))
        f_cl10.append(len(fast.detect(clahe10.apply(Ld))))
        if tm_seq is not None:
            f_tm.append(len(fast.detect(cv2.pyrDown(tm_seq[idx][1]))))

    # Select snapshots at requested times
    req_t = a.times if a.times else [55.0, 92.0, 105.0]
    sel_idx = [int(np.argmin(np.abs(ts_rel - tq))) for tq in req_t]

    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, len(sel_idx) * 2, height_ratios=[1.2, 0.9, 1.0])
    x0, y0, x1, y1 = roi

    def _overlay_sat(gray):
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        rgb[gray >= 250] = [255, 40, 40]
        rgb[gray <= 30] = [40, 100, 255]
        return rgb

    for col, idx in enumerate(sel_idx):
        ns, L, _ = frames[idx]
        t_cur = ts_rel[idx]
        ex, gn, _ = exp_s[idx], gain_s[idx], p50_s[idx]
        if a.apply_tm:
            imgA, imgB = L, tm_seq[idx][1]
            lblA, lblB = "Raw", a.tm_label or "TMv2"
        else:
            imgA, imgB = L, clahe10.apply(L)
            lblA, lblB = "TMv1", "TMv1+CLAHE10"
        for sub, (im, lbl) in enumerate([(imgA, lblA), (imgB, lblB)]):
            ax = fig.add_subplot(gs[0, 2 * col + sub])
            ax.imshow(_overlay_sat(im))
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.2, ls="--"))
            p50_im = float(np.median(im[y0:y1:4, x0:x1:4]))
            ax.set_title("%s t=%.1fs\nexp=%d us g=%d p50=%.0f" % (lbl, t_cur, ex, gn, p50_im), fontsize=9)
            ax.axis("off")

    # Row 2: histograms for selected frames + aggregate
    bins = np.arange(257)
    ax_h1 = fig.add_subplot(gs[1, :len(sel_idx)])
    ax_h2 = fig.add_subplot(gs[1, len(sel_idx):])
    colors = ["C0", "C1", "C2", "C3"]
    for c_i, idx in enumerate(sel_idx):
        L = frames[idx][1]
        hA, _ = np.histogram(L.ravel(), bins=bins, density=True)
        ax_h1.semilogy(bins[:-1], np.maximum(hA, 1e-6), color=colors[c_i % 4], label="t=%.1fs %s" % (ts_rel[idx], "Raw" if a.apply_tm else "TMv1"))
        imB = tm_seq[idx][1] if a.apply_tm else clahe10.apply(L)
        hB, _ = np.histogram(imB.ravel(), bins=bins, density=True)
        ax_h2.semilogy(bins[:-1], np.maximum(hB, 1e-6), color=colors[c_i % 4], label="t=%.1fs %s" % (ts_rel[idx], (a.tm_label or "TMv2") if a.apply_tm else "TMv1+CLAHE10"))

    # Aggregate window (85-115s if dur < 250s else full)
    agg_mask = (ts_rel >= 85.0) & (ts_rel <= 115.0) if ts_rel[-1] < 250.0 else np.ones(len(ts_rel), bool)
    agg_idx = np.where(agg_mask)[0][::3]
    h_aggA = np.zeros(256); h_aggB = np.zeros(256)
    for idx in agg_idx:
        L = frames[idx][1]
        h_aggA += np.histogram(L.ravel(), bins=bins)[0]
        imB = tm_seq[idx][1] if a.apply_tm else clahe10.apply(L)
        h_aggB += np.histogram(imB.ravel(), bins=bins)[0]
    h_aggA /= max(h_aggA.sum(), 1); h_aggB /= max(h_aggB.sum(), 1)
    ax_h1.semilogy(bins[:-1], np.maximum(h_aggA, 1e-6), "k--", lw=1.8, label="Window agg")
    ax_h2.semilogy(bins[:-1], np.maximum(h_aggB, 1e-6), "k--", lw=1.8, label="Window agg")
    knee_med = float(np.median([tm_seq[i][6] for i in agg_idx])) if tm_seq else 4.2
    for ax_h, ttl in [(ax_h1, "Input Intensity Histograms (log)"), (ax_h2, "Processed Intensity Histograms (log)")]:
        ax_h.axvline(BLACK, color="red", ls=":", lw=1.2, label="BLACK=%.1f" % BLACK)
        ax_h.axvline(BLACK + knee_med, color="orange", ls="-.", lw=1.2, label="BLACK+knee=%.1f" % (BLACK + knee_med))
        ax_h.set_xlim(0, 255); ax_h.set_ylim(1e-5, 0.15)
        ax_h.set_title(ttl, fontsize=10); ax_h.set_xlabel("Pixel DN"); ax_h.grid(alpha=0.3); ax_h.legend(fontsize=7, ncol=2)

    # Row 3: full-bag time series
    ax_ts = fig.add_subplot(gs[2, :len(sel_idx)])
    ax_ts2 = ax_ts.twinx()
    ax_ts.plot(ts_rel, np.array(exp_s) / 1000.0, "b-", lw=1.0, label="exp (ms)")
    ax_ts.plot(ts_rel, p50_s, "g-", lw=1.0, label="ROI p50 (DN)")
    ax_ts2.plot(ts_rel, gain_s, "r--", lw=0.9, alpha=0.8, label="gain")
    ax_ts.set_ylabel("exp (ms) / p50 (DN)"); ax_ts2.set_ylabel("gain", color="r")
    ax_ts.set_xlabel("time (s)"); ax_ts.set_title("Exposure, Gain & ROI p50", fontsize=10); ax_ts.grid(alpha=0.3)
    h1, l1 = ax_ts.get_legend_handles_labels(); h2, l2 = ax_ts2.get_legend_handles_labels()
    ax_ts.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    ax_fc = fig.add_subplot(gs[2, len(sel_idx):])
    ax_fc.plot(ts_rel, f_none, label="NONE (med %d)" % int(np.median(f_none)), lw=1.0, alpha=0.9)
    ax_fc.plot(ts_rel, f_cl10, label="CLAHE10 (med %d)" % int(np.median(f_cl10)), lw=1.0, alpha=0.8)
    if f_tm:
        ax_fc.plot(ts_rel, f_tm, label="%s+NONE (med %d)" % (a.tm_label or "TMv2", int(np.median(f_tm))), lw=1.2, color="green")
    if ts_rel[-1] < 250.0:
        for ax_x in (ax_ts, ax_fc):
            ax_x.axvspan(85.0, 115.0, color="gold", alpha=0.2, label="shiny 85-115s")
    elif len(imu_arr):
        t_imu = imu_arr[:, 0] - frames[0][0] * 1e-9
        gz = np.abs(imu_arr[:, 3])
        hi_idx = np.where(gz > 0.25)[0]
        for k in hi_idx[::20]:
            ax_fc.axvline(t_imu[k], color="orange", alpha=0.08)
        if len(hi_idx):
            ax_fc.axvspan(t_imu[hi_idx[0]], t_imu[hi_idx[0]], color="orange", alpha=0.65,
                          label="|gyro_z| > 0.25 rad/s")
    ax_fc.set_title("FAST(10) @ 320x240 Corner Counts", fontsize=10)
    ax_fc.set_xlabel("time (s)"); ax_fc.set_ylabel("corners"); ax_fc.grid(alpha=0.3); ax_fc.legend(fontsize=8)

    fig.suptitle("IR & ToneMapper Diagnostics: %s" % os.path.basename(a.bag.rstrip("/")), fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    plt.close(fig)
    print("ir: saved %s (NONE med=%d, CLAHE10 med=%d%s)" % (
        a.out, int(np.median(f_none)), int(np.median(f_cl10)),
        ", TMv2 med=%d" % int(np.median(f_tm)) if f_tm else ""), flush=True)


# --------------------------------------------------------------------------- Mode 3: --tracks
def _ov_fast_grid(img_half, existing_pts, num_pts, grid_x, grid_y, fast_thresh, min_dist):
    h, w = img_half.shape
    fast = cv2.FastFeatureDetector_create(fast_thresh, nonmaxSuppression=True)
    kps = fast.detect(img_half)
    # Build occupancy mask for min_dist suppression
    occ = np.zeros((h, w), dtype=np.uint8)
    for pt in existing_pts:
        cv2.circle(occ, (int(round(pt[0])), int(round(pt[1]))), min_dist, 255, -1)
    cw, ch = w / float(grid_x), h / float(grid_y)
    # Count existing per cell
    cell_cnt = np.zeros((grid_y, grid_x), dtype=int)
    for pt in existing_pts:
        gx = min(grid_x - 1, max(0, int(pt[0] / cw)))
        gy = min(grid_y - 1, max(0, int(pt[1] / ch)))
        cell_cnt[gy, gx] += 1
    cap = max(1, int(math.ceil(num_pts / float(grid_x * grid_y))))
    bins = [[[] for _ in range(grid_x)] for _ in range(grid_y)]
    for kp in kps:
        x, y = kp.pt
        gx = min(grid_x - 1, max(0, int(x / cw)))
        gy = min(grid_y - 1, max(0, int(y / ch)))
        bins[gy][gx].append((kp.response, x, y))
    new_pts = []
    for gy in range(grid_y):
        for gx in range(grid_x):
            if cell_cnt[gy, gx] >= cap:
                continue
            cand = sorted(bins[gy][gx], reverse=True)
            for _, x, y in cand:
                if cell_cnt[gy, gx] >= cap or len(existing_pts) + len(new_pts) >= num_pts:
                    break
                ix, iy = int(round(x)), int(round(y))
                if occ[iy, ix] == 0:
                    new_pts.append([x, y])
                    cv2.circle(occ, (ix, iy), min_dist, 255, -1)
                    cell_cnt[gy, gx] += 1
    return np.array(new_pts, dtype=np.float32) if new_pts else np.zeros((0, 2), dtype=np.float32)


def _run_klt_sim(imgs, grid_x=5, grid_y=4, num_pts=180, fast_thresh=10, min_dist=10, snap_indices=None):
    snap_set = set(snap_indices or [])
    snaps = {}
    tracks = {}  # tid -> list of (x, y)
    next_id = 0
    prev = None
    stats = []
    for i, im in enumerate(imgs):
        cur = cv2.pyrDown(im)
        h, w = cur.shape
        survived_pts, survived_ids, rejected_pts = [], [], []
        if prev is not None and tracks:
            ids = list(tracks.keys())
            p0 = np.array([tracks[k][-1] for k in ids], dtype=np.float32).reshape(-1, 1, 2)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(15, 15), maxLevel=5)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, winSize=(15, 15), maxLevel=5)
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
            p1f = p1.reshape(-1, 2)
            ok &= (p1f[:, 0] >= 0) & (p1f[:, 0] < w) & (p1f[:, 1] >= 0) & (p1f[:, 1] < h)
            idx_ok = np.where(ok)[0]
            if len(idx_ok) >= 8:
                _, inl = cv2.findFundamentalMat(p0.reshape(-1, 2)[idx_ok], p1f[idx_ok], cv2.FM_RANSAC, 2.0, 0.999)
                inl_m = (inl.ravel() == 1) if inl is not None else np.ones(len(idx_ok), bool)
            else:
                inl_m = np.ones(len(idx_ok), bool)
            new_tracks = {}
            for k_idx, keep in zip(idx_ok, inl_m):
                tid = ids[k_idx]
                pt = tuple(p1f[k_idx])
                if keep:
                    tr = tracks[tid][-4:] + [pt]
                    new_tracks[tid] = tr
                    survived_pts.append(pt)
                    survived_ids.append(tid)
                else:
                    rejected_pts.append(pt)
            n_prev = len(ids)
            surv_pct = 100.0 * len(survived_pts) / max(n_prev, 1)
            tracks = new_tracks
        else:
            n_prev = 0
            surv_pct = 100.0

        ex_arr = np.array(survived_pts, dtype=np.float32) if survived_pts else np.zeros((0, 2), dtype=np.float32)
        spawns = _ov_fast_grid(cur, ex_arr, num_pts, grid_x, grid_y, fast_thresh, min_dist)
        for pt in spawns:
            tracks[next_id] = [(float(pt[0]), float(pt[1]))]
            next_id += 1
        all_pts = [tr[-1] for tr in tracks.values()]
        top_cnt = sum(1 for _, y in all_pts if y < h / 3.0)
        bot_cnt = len(all_pts) - top_cnt
        stats.append((len(all_pts), top_cnt, bot_cnt, surv_pct, len(rejected_pts)))
        if i in snap_set:
            snaps[i] = dict(img=cur.copy(), trails=[list(tracks[tid]) for tid in survived_ids],
                            spawns=spawns.copy(), rejected=np.array(rejected_pts, dtype=np.float32) if rejected_pts else np.zeros((0, 2)),
                            n_tot=len(all_pts), n_surv=len(survived_pts), n_rej=len(rejected_pts))
        prev = cur
    return np.array(stats), snaps


def cmd_tracks(a):
    frames, exp_arr, imu_arr = read_ir_imu_exp(a.bag, need_right=False, need_imu=True)
    ts_rel = np.array([(s - frames[0][0]) * 1e-9 for s, _, _ in frames])
    req_t = a.times if a.times else [55.0, 92.0, 105.0]
    sel_idx = [int(np.argmin(np.abs(ts_rel - tq))) for tq in req_t]
    clahe10 = cv2.createCLAHE(10.0, (8, 8))

    if a.apply_tm:
        tm_seq = apply_tm_sequence(frames, exp_arr, _tm_kw_from_args(a))
        imgsA = [clahe10.apply(f[1]) for f in frames]
        imgsB = [x[1] for x in tm_seq]
        lblA, lblB = "Raw+CLAHE10", a.tm_label or "TMv2+NONE"
    else:
        imgsA = [f[1] for f in frames]
        imgsB = [clahe10.apply(f[1]) for f in frames]
        lblA, lblB = "TMv1+NONE", "TMv1+CLAHE10"

    gx, gy = a.grid
    stA, snA = _run_klt_sim(imgsA, gx, gy, a.num_pts, a.fast_thresh, a.min_px_dist, sel_idx)
    stB, snB = _run_klt_sim(imgsB, gx, gy, a.num_pts, a.fast_thresh, a.min_px_dist, sel_idx)

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, len(sel_idx) * 2, height_ratios=[1.1, 1.0])

    for col, idx in enumerate(sel_idx):
        for sub, (sn, lbl) in enumerate([(snA[idx], lblA), (snB[idx], lblB)]):
            ax = fig.add_subplot(gs[0, 2 * col + sub])
            im = sn["img"]
            h, w = im.shape
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            for ix in range(1, gx):
                ax.axvline(ix * w / gx, color="cyan", lw=0.4, alpha=0.5)
            for iy in range(1, gy):
                ax.axhline(iy * h / gy, color="cyan", lw=0.4, alpha=0.5)
            for tr in sn["trails"]:
                xs = [p[0] for p in tr]; ys = [p[1] for p in tr]
                ax.plot(xs, ys, color="lime", lw=1.0)
                ax.plot(xs[-1], ys[-1], ".", color="lime", ms=3)
            if len(sn["spawns"]):
                ax.plot(sn["spawns"][:, 0], sn["spawns"][:, 1], "+", color="red", ms=4, mew=1.0)
            if len(sn["rejected"]):
                ax.plot(sn["rejected"][:, 0], sn["rejected"][:, 1], "x", color="yellow", ms=4, mew=1.0)
            ax.set_title("%s t=%.1fs\ntot=%d surv=%d rej=%d" % (lbl, ts_rel[idx], sn["n_tot"], sn["n_surv"], sn["n_rej"]), fontsize=8.5)
            ax.axis("off")

    ax_c = fig.add_subplot(gs[1, :len(sel_idx)])
    ax_c.plot(ts_rel, stA[:, 0], label="%s total (med %d)" % (lblA, int(np.median(stA[:, 0]))), lw=1.0, alpha=0.8)
    ax_c.plot(ts_rel, stB[:, 0], label="%s total (med %d)" % (lblB, int(np.median(stB[:, 0]))), lw=1.1, color="green")
    ax_c.plot(ts_rel, stB[:, 1], "--", label="%s top1/3 (med %d)" % (lblB, int(np.median(stB[:, 1]))), lw=0.9, color="orange")
    ax_c.plot(ts_rel, stB[:, 2], ":", label="%s bot2/3 (med %d)" % (lblB, int(np.median(stB[:, 2]))), lw=0.9, color="purple")
    ax_c.set_title("Tracked Corners (Total & Top-1/3 vs Bottom-2/3)", fontsize=10)
    ax_c.set_xlabel("time (s)"); ax_c.set_ylabel("corners"); ax_c.grid(alpha=0.3); ax_c.legend(fontsize=8)

    ax_s = fig.add_subplot(gs[1, len(sel_idx):])
    ax_s.plot(ts_rel, stA[:, 3], label="%s surv%% (med %.1f%%)" % (lblA, np.median(stA[:, 3])), lw=1.0, alpha=0.8)
    ax_s.plot(ts_rel, stB[:, 3], label="%s surv%% (med %.1f%%)" % (lblB, np.median(stB[:, 3])), lw=1.1, color="green")
    ax_s.set_ylim(0, 105); ax_s.set_ylabel("KLT survival (%)"); ax_s.set_xlabel("time (s)")
    if len(imu_arr):
        ax_g = ax_s.twinx()
        t_imu = imu_arr[:, 0] - frames[0][0] * 1e-9
        ax_g.plot(t_imu[::5], np.abs(imu_arr[::5, 3]), color="red", alpha=0.35, lw=0.8, label="|gyro_z| rad/s")
        ax_g.set_ylabel("|gyro_z| (rad/s)", color="red")
    ax_s.set_title("2-Step KLT Survival & |gyro_z|", fontsize=10); ax_s.grid(alpha=0.3); ax_s.legend(fontsize=8, loc="lower left")

    fig.suptitle("KLT Front-End Diagnostics: %s" % os.path.basename(a.bag.rstrip("/")), fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    plt.close(fig)
    print("tracks: saved %s | %s med=%d surv=%.1f%% | %s med=%d surv=%.1f%%" % (
        a.out, lblA, int(np.median(stA[:, 0])), np.median(stA[:, 3]),
        lblB, int(np.median(stB[:, 0])), np.median(stB[:, 3])), flush=True)


# --------------------------------------------------------------------------- Mode 4: --traj
def _load_poseimu_from_bag(bag_path):
    from rclpy.serialization import deserialize_message
    r, types = _open_reader(bag_path, ["/ov_msckf/poseimu"])
    if "/ov_msckf/poseimu" not in types:
        return None
    rows = []
    while r.has_next():
        topic, data, _ = r.read_next()
        m = deserialize_message(data, types[topic])
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        rows.append((t, q.x, q.y, q.z, q.w, p.x, p.y, p.z))
    if not rows:
        return None
    arr = np.array(rows, dtype=np.float64)
    return arr[np.argsort(arr[:, 0])]


def _traj_metrics(e, jump_thresh=0.20):
    from scipy.spatial.transform import Rotation
    t = e[:, 0] - e[0, 0]
    P = e[:, 5:8] - e[0, 5:8]
    yaw = Rotation.from_quat(e[:, 1:5]).as_euler("zyx", degrees=True)[:, 0]
    dyaw = (yaw[-1] - yaw[0] + 180.0) % 360.0 - 180.0
    path = float(np.linalg.norm(np.diff(P[::5], axis=0), axis=1).sum())
    drift_3d = float(np.linalg.norm(P[-1]))
    drift_xy = float(np.linalg.norm(P[-1, :2]))
    dz = float(P[-1, 2])
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    dt = np.maximum(np.diff(t), 1e-4)
    if e.shape[1] >= 11:
        vel = np.linalg.norm(e[:, 8:11], axis=1)
    else:
        vel = np.r_[0.0, steps / dt]
    z_span = float(P[:, 2].max() - P[:, 2].min())
    return dict(n=len(e), dur=float(t[-1]), drift_3d=drift_3d, drift_xy=drift_xy, dz=dz, dyaw=float(dyaw),
                path=path, drift_pct=100.0 * drift_3d / max(path, 1e-6),
                max_step=float(steps.max()) if len(steps) else 0.0,
                jumps_gt=int((steps > jump_thresh).sum()), z_span=z_span,
                t=t, P=P, steps=steps, vel=vel, jump_idx=np.where(steps > jump_thresh)[0] + 1)


def cmd_traj(a):
    runs = []
    labels = a.labels if a.labels and len(a.labels) == len(a.runs) else [os.path.basename(r.rstrip("/")) for r in a.runs]
    for rdir, lbl in zip(a.runs, labels):
        est_p = rdir if rdir.endswith(".txt") else os.path.join(rdir, "est.txt")
        e = np.loadtxt(est_p, comments="#", ndmin=2)
        if len(e) < 10:
            print("%s: <10 poses" % lbl)
            continue
        m = _traj_metrics(e, a.jump_thresh)
        runs.append((lbl, m))
        print("TRAJ %-22s n=%5d dur=%.1fs drift=%.2fm (xy=%.2f z=%+.2f) dyaw=%+.1fdeg path=%.1fm (%.1f%%) max_step=%.3fm jumps_gt_%.2f=%d z_span=%.2fm" % (
            lbl, m["n"], m["dur"], m["drift_3d"], m["drift_xy"], m["dz"], m["dyaw"], m["path"],
            m["drift_pct"], m["max_step"], a.jump_thresh, m["jumps_gt"], m["z_span"]), flush=True)
    if a.bag_pose:
        bp = _load_poseimu_from_bag(a.bag_pose)
        if bp is not None:
            m = _traj_metrics(bp, a.jump_thresh)
            runs.append(("live_/ov_msckf", m))
            print("TRAJ %-22s n=%5d dur=%.1fs drift=%.2fm max_step=%.3fm jumps_gt_%.2f=%d z_span=%.2fm" % (
                "live_/ov_msckf", m["n"], m["dur"], m["drift_3d"], m["max_step"], a.jump_thresh, m["jumps_gt"], m["z_span"]), flush=True)

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    summary_lines = []
    for idx, (lbl, m) in enumerate(runs):
        c = "C%d" % (idx % 10)
        is_live = lbl.startswith("live_")
        ls = "--" if is_live else "-"
        alpha = 0.6 if is_live else 0.9
        P, t = m["P"], m["t"]
        axs[0, 0].plot(P[:, 0], P[:, 1], ls, color=c, lw=1.3, alpha=alpha, label=lbl)
        if idx == 0:
            axs[0, 0].plot(P[0, 0], P[0, 1], "ko", ms=6, label="start")
        axs[0, 0].plot(P[-1, 0], P[-1, 1], "x", color=c, ms=7, mew=2)
        if m["dur"] < 250.0 and not is_live:
            sh = (t >= 70.0) & (t <= 105.0)
            if sh.any():
                axs[0, 0].plot(P[sh, 0], P[sh, 1], color="gold", lw=2.5, alpha=0.5)
        if len(m["jump_idx"]) and len(m["jump_idx"]) <= 50:
            ji = m["jump_idx"]
            axs[0, 0].plot(P[ji, 0], P[ji, 1], "^", color="red", ms=5)
        axs[0, 1].plot(t, P[:, 2], ls, color=c, lw=1.2, alpha=alpha, label="%s (z_span=%.2fm)" % (lbl, m["z_span"]))
        axs[1, 0].plot(t[1:], m["steps"], ls, color=c, lw=1.0, alpha=alpha, label="%s (max=%.3fm, >%.2f:%d)" % (
            lbl, m["max_step"], a.jump_thresh, m["jumps_gt"]))
        axs[1, 1].plot(t, m["vel"], ls, color=c, lw=1.0, alpha=alpha, label=lbl)
        summary_lines.append("%s: drift=%.2fm (%.1f%%) max_step=%.3fm jumps=%d z_span=%.2fm" % (
            lbl, m["drift_3d"], m["drift_pct"], m["max_step"], m["jumps_gt"], m["z_span"]))

    axs[0, 0].set_title("Top-Down XY Trajectory"); axs[0, 0].set_xlabel("X (m)"); axs[0, 0].set_ylabel("Y (m)")
    axs[0, 0].axis("equal"); axs[0, 0].grid(alpha=0.3); axs[0, 0].legend(fontsize=7)
    axs[0, 1].set_title("Height Z(t)"); axs[0, 1].set_xlabel("time (s)"); axs[0, 1].set_ylabel("Z (m)")
    axs[0, 1].grid(alpha=0.3); axs[0, 1].legend(fontsize=7)
    axs[1, 0].axhline(a.jump_thresh, color="red", ls="--", lw=1.2, label="thresh %.2fm" % a.jump_thresh)
    axs[1, 0].axhline(0.25, color="gray", ls=":", lw=1.0, label="0.25m ref")
    axs[1, 0].set_title("Step-Jump ||p[k]-p[k-1]|| (m)"); axs[1, 0].set_xlabel("time (s)"); axs[1, 0].set_ylabel("step (m)")
    axs[1, 0].set_ylim(0, min(1.5, max(0.35, max([m["max_step"] for _, m in runs] + [0.3]) * 1.1)))
    axs[1, 0].grid(alpha=0.3); axs[1, 0].legend(fontsize=7)
    axs[1, 1].set_title("Speed ||v|| (m/s)"); axs[1, 1].set_xlabel("time (s)"); axs[1, 1].set_ylabel("m/s")
    axs[1, 1].set_ylim(0, 4.5); axs[1, 1].grid(alpha=0.3); axs[1, 1].legend(fontsize=7, loc="lower right")
    axs[1, 1].text(0.02, 0.98, "\n".join(summary_lines), transform=axs[1, 1].transAxes, va="top",
                   fontsize=7.5, family="monospace", bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    plt.close(fig)
    print("traj: saved %s" % a.out, flush=True)


# --------------------------------------------------------------------------- Mode 5: --lc
def _read_frames_matches(run_dir):
    fr = np.array([r for r in (l.split() for l in open(os.path.join(run_dir, "frames.txt")) if l.strip() and not l.lstrip().startswith("#")) if len(r) == 9], float)
    mt = [l.split() for l in open(os.path.join(run_dir, "matches.txt")) if l.strip() and not l.lstrip().startswith("#")]
    modes, best_kfs, inls = [], [], []
    for row in mt:
        modes.append(row[1].split(":")[0])
        best_kfs.append(int(row[-4]))
        inls.append(int(row[-3]))
    return fr, np.array(modes), np.array(best_kfs), np.array(inls)


def cmd_lc(a):
    os.makedirs(a.out_dir, exist_ok=True)
    if a.lc_mode in ("121922", "all"):
        assert a.ov_est and a.close_dir and a.fuse_dir
        e_ov = np.loadtxt(a.ov_est, comments="#", usecols=range(8), ndmin=2)
        e_cl = np.loadtxt(os.path.join(a.close_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)
        e_fu = np.loadtxt(os.path.join(a.fuse_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)
        kfs = np.loadtxt(os.path.join(a.close_dir, "map/kfs.txt"), comments="#", ndmin=2)
        kf_files = sorted(glob.glob(os.path.join(a.close_dir, "map/kf_*.npz")))
        kf_p = np.array([np.load(f)["T_w_c"][:3, 3] for f in kf_files])
        t0 = e_ov[0, 0]

        # Plot 1: lc_121922_map_and_loops.png
        fig = plt.figure(figsize=(14, 7), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0])
        ax_xy = fig.add_subplot(gs[0, 0])
        ax_z = fig.add_subplot(gs[0, 1])

        ax_xy.plot(e_ov[:, 5], e_ov[:, 6], "r--", lw=1.2, alpha=0.7, label="OpenVINS open-loop")
        ax_xy.plot(e_cl[:, 5], e_cl[:, 6], "b-", lw=1.4, label="lc.py close")
        ax_xy.plot(e_fu[:, 5], e_fu[:, 6], "g-", lw=1.3, alpha=0.85, label="fuse.py causal")
        if a.twin_fuse_dir and os.path.exists(os.path.join(a.twin_fuse_dir, "est.txt")):
            e_tw = np.loadtxt(os.path.join(a.twin_fuse_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)
            ax_xy.plot(e_tw[:, 5], e_tw[:, 6], "m:", lw=1.3, label="fuse.py twin (cv2+nn)")
            ax_z.plot(e_tw[:, 0] - t0, e_tw[:, 7], "m:", lw=1.1, label="twin fuse")
        sc = ax_xy.scatter(kf_p[:, 0], kf_p[:, 1], c=kfs[:, 1], cmap="viridis", s=10, zorder=4, label="closed kfs (n3d)")
        plt.colorbar(sc, ax=ax_xy, label="n3d points/kf", fraction=0.04)

        if a.self_query_dir and os.path.exists(os.path.join(a.self_query_dir, "frames.txt")):
            fr, modes, best_kfs, inls = _read_frames_matches(a.self_query_dir)
            kt = kfs[:, 0] * 1e-9
            max_dt = max(0.25, 0.55 * float(np.median(np.diff(kt)))) if len(kt) > 1 else 0.25
            for r, bk, inl in zip(fr, best_kfs, inls):
                if int(r[1]) == 2 and bk >= 0:
                    j = int(np.argmin(np.abs(kt - r[0])))
                    if abs(kt[j] - r[0]) < max_dt:
                        ax_xy.plot([kf_p[bk, 0], kf_p[j, 0]], [kf_p[bk, 1], kf_p[j, 1]], color="orange", lw=0.5, alpha=0.4)

        ax_xy.plot(e_cl[0, 5], e_cl[0, 6], "ko", ms=7, label="start")
        ax_xy.plot(e_cl[-1, 5], e_cl[-1, 6], "kx", ms=8, mew=2, label="close end")
        ax_xy.set_title("121922 Loop Closure Top-Down XY"); ax_xy.set_xlabel("X (m)"); ax_xy.set_ylabel("Y (m)")
        ax_xy.axis("equal"); ax_xy.grid(alpha=0.3); ax_xy.legend(fontsize=8)

        # Inset zoom around start/end mark
        ax_in = ax_xy.inset_axes([0.03, 0.03, 0.30, 0.30])
        ax_in.plot(e_ov[:, 5], e_ov[:, 6], "r--", lw=1.0)
        ax_in.plot(e_cl[:, 5], e_cl[:, 6], "b-", lw=1.2)
        ax_in.plot(e_fu[:, 5], e_fu[:, 6], "g-", lw=1.1)
        ax_in.plot(e_cl[0, 5], e_cl[0, 6], "ko", ms=5)
        ax_in.plot(e_cl[-1, 5], e_cl[-1, 6], "bx", ms=6, mew=1.5)
        ax_in.plot(e_fu[-1, 5], e_fu[-1, 6], "gx", ms=6, mew=1.5)
        cx, cy = e_cl[0, 5], e_cl[0, 6]
        ax_in.set_xlim(cx - 1.5, cx + 1.5); ax_in.set_ylim(cy - 1.5, cy + 1.5)
        ax_in.set_title("Start/End Mark Zoom", fontsize=7); ax_in.tick_params(labelsize=6); ax_in.grid(alpha=0.3)

        ax_z.plot(e_ov[:, 0] - t0, e_ov[:, 7], "r--", lw=1.1, label="OpenVINS")
        ax_z.plot(e_cl[:, 0] - t0, e_cl[:, 7], "b-", lw=1.2, label="lc.py close")
        ax_z.plot(e_fu[:, 0] - t0, e_fu[:, 7], "g-", lw=1.2, label="fuse.py causal")
        ax_z.axvspan(85.0, 115.0, color="gold", alpha=0.2, label="shiny 85-115s")
        ax_z.set_title("Height Z(t)"); ax_z.set_xlabel("time (s)"); ax_z.set_ylabel("Z (m)")
        ax_z.grid(alpha=0.3); ax_z.legend(fontsize=8)

        out1 = os.path.join(a.out_dir, "lc_121922_map_and_loops.png")
        fig.savefig(out1, dpi=120); plt.close(fig)
        print("lc: saved %s" % out1, flush=True)

        # Plot 2: lc_121922_timeline.png
        qdir = a.query_dir or a.self_query_dir
        if qdir and os.path.exists(os.path.join(qdir, "frames.txt")):
            fr, modes, _, inls = _read_frames_matches(qdir)
            tq = fr[:, 0] - t0
            mask_q = tq >= 0.0
            n_pre = int((~mask_q).sum())
            fr_p, modes_p, inls_p, tq_p = fr[mask_q], modes[mask_q], inls[mask_q], tq[mask_q]
            fig2, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
            col_m = ["green" if (st == 2 and md == "P") else ("blue" if st == 2 else "red") for st, md in zip(fr_p[:, 1], modes_p)]
            axs[0].bar(tq_p, inls_p, width=0.6, color=col_m, alpha=0.8)
            axs[0].axhline(30, color="k", ls="--", lw=1.0, label="min_inliers=30")
            ttl0 = "Query Inliers (green=P, blue=G, red=fail" + ("; %d pre-init omitted)" % n_pre if n_pre else ")")
            axs[0].set_ylabel("PnP inliers"); axs[0].set_title(ttl0)
            axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)

            # Pairwise 0.5-3s check against OV
            ok = fr_p[:, 1] == 2
            tf, Pf = fr_p[ok, 0], fr_p[ok, 2:5]
            Q = np.stack([np.interp(tf, e_ov[:, 0], e_ov[:, 5 + i]) for i in range(3)], 1)
            if len(tf) >= 2:
                mp, mq = Pf.mean(0), Q.mean(0)
                U, _, Vt = np.linalg.svd((Pf - mp).T @ (Q - mq))
                Rm = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
                pt_t, pt_e = [], []
                for i in range(len(tf) - 1):
                    if 0.5 <= tf[i + 1] - tf[i] <= 3.0:
                        pt_t.append(tf[i + 1] - t0)
                        pt_e.append(np.linalg.norm((Pf[i + 1] - Pf[i]) - Rm @ (Q[i + 1] - Q[i])))
                axs[1].plot(pt_t, pt_e, "o-", ms=3, lw=1.0, label="pair err (m)")
            axs[1].axhline(0.5, color="red", ls="--", lw=1.0, label="0.5 m")
            axs[1].set_ylabel("pair err (m)"); axs[1].set_title("Consecutive Fix Pair Consistency vs OpenVINS")
            axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)

            axs[2].plot(e_ov[:, 0] - t0, e_ov[:, 7], "r--", lw=1.0, label="OpenVINS Z")
            axs[2].plot(e_fu[:, 0] - t0, e_fu[:, 7], "g-", lw=1.2, label="fuse.py Z")
            axs[2].set_ylabel("Z (m)"); axs[2].set_xlabel("time (s)"); axs[2].set_title("Height Z(t)")
            axs[2].grid(alpha=0.3); axs[2].legend(fontsize=8)
            for ax_x in axs:
                ax_x.axvspan(85.0, 115.0, color="gold", alpha=0.2)
            out2 = os.path.join(a.out_dir, "lc_121922_timeline.png")
            fig2.savefig(out2, dpi=120); plt.close(fig2)
            print("lc: saved %s" % out2, flush=True)

    if a.lc_mode in ("131232", "all") and a.clahe_maps:
        fig, axs = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        for mdir in a.clahe_maps:
            mj = json.load(open(os.path.join(mdir, "map.json")))
            kfs = np.loadtxt(os.path.join(mdir, "kfs.txt"), comments="#", ndmin=2)
            t_k = (kfs[:, 0] - kfs[0, 0]) * 1e-9
            lbl = "clahe=%.1f (med nkp=%d, n3d=%d)" % (mj.get("clahe", -1), np.median(kfs[:, 2]), np.median(kfs[:, 1]))
            axs[0, 0].plot(t_k, kfs[:, 1], lw=1.0, label=lbl)
            axs[0, 1].plot(t_k, kfs[:, 2], lw=1.0, label=lbl)
        axs[0, 0].set_title("131232 Map 3D Points / Keyframe vs CLAHE"); axs[0, 0].set_ylabel("n3d"); axs[0, 0].grid(alpha=0.3); axs[0, 0].legend(fontsize=8)
        axs[0, 1].set_title("131232 Map Keypoints / Keyframe vs CLAHE"); axs[0, 1].set_ylabel("nkp"); axs[0, 1].grid(alpha=0.3); axs[0, 1].legend(fontsize=8)

        traj_items = []
        if a.ov_est:
            traj_items.append(("clean OpenVINS", np.loadtxt(a.ov_est, comments="#", usecols=range(8), ndmin=2)))
        if a.bag_pose:
            bp = _load_poseimu_from_bag(a.bag_pose)
            if bp is not None:
                traj_items.append(("live /ov_msckf", bp))
        if a.close_dir and os.path.exists(os.path.join(a.close_dir, "est.txt")):
            traj_items.append(("lc.py close", np.loadtxt(os.path.join(a.close_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)))
        if a.fuse_dir and os.path.exists(os.path.join(a.fuse_dir, "est.txt")):
            traj_items.append(("fuse jump=1.0", np.loadtxt(os.path.join(a.fuse_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)))
        if a.fuse_jump0_dir and os.path.exists(os.path.join(a.fuse_jump0_dir, "est.txt")):
            traj_items.append(("fuse jump=0", np.loadtxt(os.path.join(a.fuse_jump0_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)))

        for lbl, e in traj_items:
            t = e[:, 0] - e[0, 0]
            st = np.linalg.norm(np.diff(e[:, 5:8], axis=0), axis=1)
            axs[1, 0].plot(t[1:], st, lw=1.0, label="%s (max=%.3fm, >0.20:%d)" % (lbl, st.max(), (st > 0.20).sum()),
                           alpha=0.5 if lbl.startswith("live") else 0.9)
            axs[1, 1].plot(t, e[:, 7] - e[0, 7], lw=1.0, label=lbl, alpha=0.5 if lbl.startswith("live") else 0.9)
        axs[1, 0].axhline(0.20, color="red", ls="--", lw=1.2, label="0.20 m limit")
        axs[1, 0].set_ylim(0, 0.5); axs[1, 0].set_title("131232 Step Size ||p[k]-p[k-1]||"); axs[1, 0].set_xlabel("time (s)"); axs[1, 0].set_ylabel("m")
        axs[1, 0].grid(alpha=0.3); axs[1, 0].legend(fontsize=7.5)
        axs[1, 1].set_title("131232 Height Z(t)"); axs[1, 1].set_xlabel("time (s)"); axs[1, 1].set_ylabel("Z (m)")
        axs[1, 1].grid(alpha=0.3); axs[1, 1].legend(fontsize=7.5)

        out3 = os.path.join(a.out_dir, "lc_131232_clahe_and_jumps.png")
        fig.savefig(out3, dpi=120); plt.close(fig)
        print("lc: saved %s" % out3, flush=True)

    if a.lc_mode in ("cross", "all") and a.map_dir and a.query_dir:
        fig = plt.figure(figsize=(14, 9), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        ax_xy = fig.add_subplot(gs[0, 0])
        ax_tl = fig.add_subplot(gs[0, 1])
        ax_img = fig.add_subplot(gs[1, :])

        kf_files = sorted(glob.glob(os.path.join(a.map_dir, "kf_*.npz")))
        kf_p = np.array([np.load(f)["T_w_c"][:3, 3] for f in kf_files])
        ax_xy.plot(kf_p[:, 0], kf_p[:, 1], "k-", lw=1.5, alpha=0.6, label="111348 closed map")
        fr, modes, best_kfs, inls = _read_frames_matches(a.query_dir)
        ok = fr[:, 1] == 2
        ax_xy.scatter(fr[ok, 2], fr[ok, 3], c=inls[ok], cmap="plasma", s=22, zorder=5, label="121922 fixes (color=inliers)")
        if a.fuse_dir and os.path.exists(os.path.join(a.fuse_dir, "est.txt")):
            ef = np.loadtxt(os.path.join(a.fuse_dir, "est.txt"), comments="#", usecols=range(8), ndmin=2)
            ax_xy.plot(ef[:, 5], ef[:, 6], "g-", lw=1.2, alpha=0.85, label="fused 121922")
        ax_xy.set_title("Cross-Session Coverage: 121922 -> C_111348/map"); ax_xy.set_xlabel("X (m)"); ax_xy.set_ylabel("Y (m)")
        ax_xy.axis("equal"); ax_xy.grid(alpha=0.3); ax_xy.legend(fontsize=8)

        t0 = fr[0, 0]
        ax_tl.bar(fr[:, 0] - t0, inls, width=0.6, color=["green" if s == 2 else "lightgray" for s in fr[:, 1]])
        ax_tl.axhline(30, color="red", ls="--", lw=1.0, label="min_inliers=30")
        ax_tl.set_title("Cross-Session Fixes Over Time (%d/%d fixed)" % (ok.sum(), len(fr)))
        ax_tl.set_xlabel("time (s)"); ax_tl.set_ylabel("PnP inliers"); ax_tl.grid(alpha=0.3); ax_tl.legend(fontsize=8)

        # Montage of top matched query frame vs map keyframe
        if ok.any() and a.map_rec and a.query_rec:
            best_q_idx = int(np.argmax(np.where(ok, inls, -1)))
            q_ns = int(round(fr[best_q_idx, 0] * 1e9))
            kf_idx = best_kfs[best_q_idx]
            kf_ns = int(np.load(kf_files[kf_idx])["ns"])
            import lc as lc_mod
            q_frames = lc_mod.read_frames(a.query_rec, 1, 0, False)
            m_frames = lc_mod.read_frames(a.map_rec, 1, 0, False)
            q_img = min(q_frames, key=lambda x: abs(x[0] - q_ns))[1]
            m_img = min(m_frames, key=lambda x: abs(x[0] - kf_ns))[1]
            clahe = cv2.createCLAHE(10.0, (8, 8))
            q_cl, m_cl = clahe.apply(q_img), clahe.apply(m_img)
            orb = cv2.ORB_create(500)
            kp1, d1 = orb.detectAndCompute(m_cl, None)
            kp2, d2 = orb.detectAndCompute(q_cl, None)
            vis = np.hstack([cv2.cvtColor(m_cl, cv2.COLOR_GRAY2RGB), cv2.cvtColor(q_cl, cv2.COLOR_GRAY2RGB)])
            if d1 is not None and d2 is not None and len(d1) and len(d2):
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                ms = sorted(bf.match(d1, d2), key=lambda x: x.distance)[:40]
                vis = cv2.drawMatches(m_cl, kp1, q_cl, kp2, ms, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            ax_img.imshow(vis)
            ax_img.set_title("Top Cross-Session Match: 111348 kf_%05d (left) vs 121922 t=%.1fs (right) | LG PnP inliers=%d" % (
                kf_idx, fr[best_q_idx, 0] - t0, inls[best_q_idx]), fontsize=10)
        ax_img.axis("off")
        out4 = os.path.join(a.out_dir, "lc_cross_111348_121922.png")
        fig.savefig(out4, dpi=120); plt.close(fig)
        print("lc: saved %s" % out4, flush=True)


# --------------------------------------------------------------------------- Mode 6: --depth-bench
def _load_depth_bench_bag(bag_path, step_every=5, t_min=None, t_max=None):
    """Read synchronized IR pairs, /scan, vehicle_attitude, vehicle_local_position_v1, live obstacle_distance, exposure."""
    from rclpy.serialization import deserialize_message
    topics = ["/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw", "/camera/infra1/exposure",
              "/scan", "/fmu/out/vehicle_attitude", "/fmu/out/vehicle_local_position_v1", "/fmu/in/obstacle_distance"]
    r, types = _open_reader(bag_path, topics)
    l_dict, r_dict, exp_list, scan_list, att_list, lpos_list, od_list = {}, {}, [], [], [], [], []
    while r.has_next():
        topic, data, t_bag = r.read_next()
        m = deserialize_message(data, types[topic])
        if topic == "/camera/infra1/image_rect_raw":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            l_dict[ns] = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
        elif topic == "/camera/infra2/image_rect_raw":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            r_dict[ns] = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
        elif topic == "/camera/infra1/exposure":
            ns = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
            exp_list.append((ns, float(m.vector.x), float(m.vector.y), float(m.vector.z)))
        elif topic == "/scan":
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            scan_list.append((t, float(m.angle_min), float(m.angle_increment), np.array(m.ranges, np.float32)))
        elif topic == "/fmu/out/vehicle_attitude":
            t = t_bag * 1e-9
            w, x, y, z = m.q
            roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            att_list.append((t, roll, pitch, yaw))
        elif topic == "/fmu/out/vehicle_local_position_v1":
            t = t_bag * 1e-9
            hagl = float(m.dist_bottom) if m.dist_bottom_valid and math.isfinite(m.dist_bottom) else 1.0
            lpos_list.append((t, hagl, bool(m.dist_bottom_valid)))
        elif topic == "/fmu/in/obstacle_distance":
            t = t_bag * 1e-9
            od_list.append((t, np.array(m.distances, np.uint16)))
    stamps = sorted(s for s in l_dict if s in r_dict)
    t0_ns = stamps[0]
    sel = []
    for s in stamps[::step_every]:
        tr = (s - t0_ns) * 1e-9
        if t_min is not None and tr < t_min:
            continue
        if t_max is not None and tr > t_max:
            continue
        sel.append(s)
    exp_arr = np.array(sorted(exp_list), np.float64) if exp_list else np.zeros((0, 4))
    att_arr = np.array(sorted(att_list), np.float64) if att_list else np.zeros((0, 4))
    lpos_arr = np.array(sorted(lpos_list), np.float64) if lpos_list else np.zeros((0, 3))
    scan_list.sort(key=lambda x: x[0])
    od_list.sort(key=lambda x: x[0])
    scan_t = np.array([x[0] for x in scan_list]) if scan_list else np.zeros(0)
    od_t = np.array([x[0] for x in od_list]) if od_list else np.zeros(0)

    def _nearest(arr_t, t):
        if not len(arr_t):
            return None
        i = int(np.searchsorted(arr_t, t))
        if i >= len(arr_t):
            i = len(arr_t) - 1
        elif i > 0 and abs(arr_t[i - 1] - t) <= abs(arr_t[i] - t):
            i -= 1
        return i

    samples = []
    for s in sel:
        t = s * 1e-9
        ia = _nearest(att_arr[:, 0] if len(att_arr) else np.zeros(0), t)
        roll, pitch, yaw = (att_arr[ia, 1], att_arr[ia, 2], att_arr[ia, 3]) if ia is not None else (0.0, 0.0, 0.0)
        il = _nearest(lpos_arr[:, 0] if len(lpos_arr) else np.zeros(0), t)
        hagl = float(lpos_arr[il, 1]) if il is not None else 1.0
        isc = _nearest(scan_t, t)
        lid_bins = None
        if isc is not None and abs(scan_t[isc] - t) < 0.25:
            _, a0, da, rng = scan_list[isc]
            lid_bins = lidar_bins(rng, a0, da, roll, -pitch, hagl, yaw_off=0.0, mount_z=0.17, kth=3)
        iod = _nearest(od_t, t)
        live_od = od_list[iod][1] if (iod is not None and abs(od_t[iod] - t) < 0.25) else None
        ex, gn, _, have_md = match_exp(s, exp_arr)
        samples.append(dict(ns=s, t_rel=(s - t0_ns) * 1e-9, L=l_dict[s], R=r_dict[s],
                            roll=roll, pitch=pitch, yaw=yaw, hagl=hagl,
                            lidar=lid_bins, live_od=live_od, exp_us=ex, gain=gn, have_md=have_md))
    return samples


def _kalibr_rect_maps(kalibr_yaml):
    k = yaml.safe_load(open(kalibr_yaml).read().replace("%YAML:1.0", ""))
    c0, c1 = k["cam0"], k["cam1"]
    K0 = np.array([[c0["intrinsics"][0], 0, c0["intrinsics"][2]],
                   [0, c0["intrinsics"][1], c0["intrinsics"][3]], [0, 0, 1.0]])
    D0 = np.array(c0["distortion_coeffs"], float)
    K1 = np.array([[c1["intrinsics"][0], 0, c1["intrinsics"][2]],
                   [0, c1["intrinsics"][1], c1["intrinsics"][3]], [0, 0, 1.0]])
    D1 = np.array(c1["distortion_coeffs"], float)
    T10 = np.array(c1["T_cam_imu"], float) @ np.linalg.inv(np.array(c0["T_cam_imu"], float))
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K0, D0, K1, D1, (640, 480), T10[:3, :3], T10[:3, 3], alpha=0)
    map1x, map1y = cv2.initUndistortRectifyMap(K0, D0, R1, P1, (640, 480), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K1, D1, R2, P2, (640, 480), cv2.CV_32FC1)
    fx_k = float(P1[0, 0])
    cx_k = float(P1[0, 2])
    cy_k = float(P1[1, 2])
    b_k = float(abs(P2[0, 3]) / fx_k)
    # Pitch offset of R1 relative to cam0 optical axis
    pitch_delta_deg = math.degrees(math.asin(max(-1.0, min(1.0, R1[2, 1]))))
    return dict(m1x=map1x, m1y=map1y, m2x=map2x, m2y=map2y, fx=fx_k, cx=cx_k, cy=cy_k, b=b_k,
                pitch_deg=8.6 + pitch_delta_deg)


def _compute_stereo_depth(L, R, mode="lr", block=7, uniq=15, sp=200, grad_thr=12, half=False,
                          fx=385.0, baseline=0.0499, right_mode="pure_flip", pre="none", spec_thr=0):
    """Compute depth_u16 (mm) and valid fill fraction. Pure-OpenCV or ximgproc."""
    if right_mode == "pure_flip":
        return passive_stereo_depth(L, R, fx=fx, baseline=baseline, half=half, block=block, uniq=uniq,
                                    sp=sp, grad_thr=grad_thr, spec_thr=spec_thr, pre=pre, mode=mode)
    if half:
        L = cv2.pyrDown(L); R = cv2.pyrDown(R)
        fx_eff = fx * 0.5
        ndisp = 32
    else:
        fx_eff = fx
        ndisp = 64
    spec_mask = None
    if spec_thr and spec_thr > 0:
        spec_mask = cv2.dilate((L >= spec_thr).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    L_grad = L
    if pre == "zm15":
        Lm = cv2.boxFilter(L, cv2.CV_32F, (15, 15))
        Rm = cv2.boxFilter(R, cv2.CV_32F, (15, 15))
        L = np.clip(128.0 + 2.0 * (L.astype(np.float32) - Lm), 0, 255).astype(np.uint8)
        R = np.clip(128.0 + 2.0 * (R.astype(np.float32) - Rm), 0, 255).astype(np.uint8)
    sgbm_mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY if mode == "3way_lr" else cv2.STEREO_SGBM_MODE_SGBM
    bmL = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=block,
                                P1=8 * block * block, P2=32 * block * block,
                                uniquenessRatio=uniq, speckleWindowSize=sp, speckleRange=2,
                                disp12MaxDiff=1, mode=sgbm_mode)
    disp = bmL.compute(L, R).astype(np.float32) / 16.0
    if right_mode == "ximgproc" and hasattr(cv2, "ximgproc"):
        bmR = cv2.ximgproc.createRightMatcher(bmL)
        dispR = bmR.compute(R, L).astype(np.float32) / 16.0
    else:
        bmR = cv2.StereoSGBM_create(minDisparity=-ndisp, numDisparities=ndisp, blockSize=block,
                                    P1=8 * block * block, P2=32 * block * block,
                                    uniquenessRatio=uniq, speckleWindowSize=sp, speckleRange=2,
                                    disp12MaxDiff=1, mode=sgbm_mode)
        dispR = bmR.compute(R, L).astype(np.float32) / 16.0
    h, w = disp.shape
    xs = np.arange(w)[None, :]
    xr = np.rint(xs - disp).astype(np.int32)
    inb = (disp > 0.5) & (xr >= 0) & (xr < w)
    lr_ok = np.zeros_like(inb)
    ys, x0 = np.where(inb)
    lr_ok[ys, x0] = np.abs(disp[ys, x0] + dispR[ys, xr[ys, x0]]) <= 1.0
    if grad_thr > 0:
        gx = np.abs(cv2.Sobel(L_grad, cv2.CV_32F, 1, 0, ksize=3))
        gm = cv2.boxFilter(gx, -1, (block, block)) >= grad_thr
        valid = lr_ok & gm
    else:
        valid = lr_ok
    if spec_mask is not None:
        valid &= ~spec_mask

    depth_u16 = np.zeros(disp.shape, dtype=np.uint16)
    z_m = np.zeros_like(disp)
    z_m[valid] = (fx_eff * baseline) / disp[valid]
    keep = valid & (z_m >= 0.20) & (z_m <= 25.0)
    depth_u16[keep] = np.clip(np.rint(z_m[keep] * 1000.0), 1, 65534).astype(np.uint16)
    return depth_u16, float(keep.mean())


def _prefix_distances(ob, depth_u16, roll, pitch, hagl):
    """Exact pre-fix Obstacles.distances behavior for baseline comparison."""
    z = depth_u16[::ob.step, ::ob.step].astype(np.float32) * ob.scale
    valid = z > 0
    fwd, right, down = z, ob.xn * z, ob.yn * z
    if ob.mp:
        cq, sq = math.cos(ob.mp), math.sin(ob.mp)
        fwd, down = cq * fwd - sq * down, sq * fwd + cq * down
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    r1 = cr * right - sr * down
    d1 = sr * right + cr * down
    f_l = cp * fwd + sp * d1
    d_l = -sp * fwd + cp * d1
    rng = np.hypot(f_l, r1)
    az = np.degrees(np.arctan2(r1, f_l))
    band = valid & (d_l > -ob.above) & (d_l < hagl + ob.cam_dz - ob.floor_margin) & (rng > ob.rmin)
    b = np.floor((az - ob.off) / ob.inc + 0.5).astype(np.int32)
    band &= (b >= 0) & (b < ob.n)
    b, rng = b[band], rng[band]
    n_valid = np.bincount(b, minlength=ob.n)
    near = rng < ob.rmax
    bn, rn = b[near], rng[near]
    out = np.full(72, OBS_UNK, np.uint16)
    out[:ob.n][n_valid >= ob.min_pts] = int(ob.rmax * 100) + 1
    if bn.size:
        order = np.lexsort((rn, bn))
        bs, rs = bn[order], rn[order]
        cnt = np.bincount(bs, minlength=ob.n)
        start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        ok = cnt >= min(ob.kth, ob.min_pts)
        idx = start[ok] + np.minimum(ob.kth - 1, cnt[ok] - 1)
        out[:ob.n][ok] = np.clip(rs[idx] * 100, 0, ob.rmax * 100).astype(np.uint16)
    return out


def _prefix_rebin(d2, off_deg, inc_deg, n, rmax_cm):
    out = np.full(NB, UNKNOWN, np.int64)
    for k in range(n):
        v = int(d2[k])
        if v == UNKNOWN:
            continue
        if v > rmax_cm:
            v = CLEAR
        b = int(math.floor(((off_deg + k * inc_deg) % 360.0) / INC + 0.5)) % NB
        out[b] = min(out[b], v)
    return out


def _eval_depth_cfg(samples, cfg, krect=None, tm_kw=None):
    """Run one stereo+obstacle pipeline sequentially over samples and compute all metrics."""
    fov_bins = np.array([b % NB for b in range(-7, 8)])  # -35..+35 deg (15 x 5-deg bins)
    half = cfg.get("half", False)
    use_kal = cfg.get("kalibr", False)
    use_tm = cfg.get("tm", False)
    use_prefix = cfg.get("pre_fix", False)
    use_filt = cfg.get("filt", True)
    if use_kal and krect is not None:
        fx, cx, cy, b_m, mpitch = krect["fx"], krect["cx"], krect["cy"], krect["b"], krect["pitch_deg"]
    else:
        fx, cx, cy, b_m, mpitch = 385.0, 320.0, 240.0, 0.0499, 8.6
    w, h = (320, 240) if half else (640, 480)
    fx_o = fx * 0.5 if half else fx
    cx_o = cx * 0.5 if half else cx
    cy_o = cy * 0.5 if half else cy
    ob = Obstacles(fx=fx_o, fy=fx_o, cx=cx_o, cy=cy_o, w=w, h=h, step=max(1, w // 160),
                   rmin=0.35, rmax=6.0, above=0.5, floor_margin=cfg.get("fm", 0.25), kth=10, min_pts=12,
                   mount_pitch_deg=mpitch, cam_dz=0.06)
    tm = ToneMapper(**(tm_kw or {})) if use_tm else None
    roi = parse_roi("0.10,0.25,0.90,0.875", 640, 480) if use_tm else None
    filt = ObstacleFilter(max_cm=800, alpha=0.45, hold_s=0.6, release_cms=250.0) if use_filt else None
    prev_depth = None
    prev_yaw = None

    fills, ms_list = [], []
    n_unk = n_clr = n_obs = 0
    tp_l = fp_l = fn_l = fclr_l = 0
    err_l = []
    tp_o = fp_o = fn_o = fclr_o = 0
    err_o = []
    ts_series, min_fwd_series, spike_cnt, dip_cnt, tot_valid_od = [], [], 0, 0, 0

    for sm in samples:
        L, R = sm["L"], sm["R"]
        if tm is not None:
            p50, _, _ = roi_stats(L, roi)
            lut = tm.lut(p50, sm["exp_us"], sm["gain"], have_md=sm["have_md"])
            L = tm.process(L, lut); R = tm.process(R, lut)
        if use_kal and krect is not None:
            L = cv2.remap(L, krect["m1x"], krect["m1y"], cv2.INTER_LINEAR)
            R = cv2.remap(R, krect["m2x"], krect["m2y"], cv2.INTER_LINEAR)
        t0 = time.perf_counter()
        du, fill = _compute_stereo_depth(
            L, R, mode=cfg["mode"], block=cfg["block"], uniq=cfg["uniq"], sp=cfg.get("sp", 200),
            grad_thr=cfg.get("grad", 0), half=half, fx=fx, baseline=b_m,
            right_mode=cfg.get("right_mode", "pure_flip"), pre=cfg.get("pre", "none"),
            spec_thr=cfg.get("spec_thr", 0))
        if use_prefix:
            d2 = _prefix_distances(ob, du, sm["roll"], sm["pitch"], sm["hagl"])
            rb = _prefix_rebin(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
            dep = persist_depth(rb, prev_depth, 0.0)
        else:
            d2 = ob.distances(du, sm["roll"], sm["pitch"], sm["hagl"])
            rb = rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
            dyaw = 0.0
            if prev_yaw is not None:
                dy = sm["yaw"] - prev_yaw
                dyaw = math.degrees(math.atan2(math.sin(dy), math.cos(dy)))
            dep = persist_depth(rb, prev_depth, dyaw)
        prev_depth = rb
        prev_yaw = sm["yaw"]
        if filt is not None:
            dep_out = filt.update(np.where(dep == CLEAR, 801, dep), sm["yaw"], sm["t_rel"])
            # Map 801 back to CLEAR for FOV stats
            dep_eval = np.where(dep_out == 801, CLEAR, dep_out)
        else:
            dep_eval = dep
        dt_ms = (time.perf_counter() - t0) * 1e3
        fills.append(fill); ms_list.append(dt_ms)

        sub = dep_eval[fov_bins]
        n_unk += int((sub == UNKNOWN).sum())
        n_clr += int((sub == CLEAR).sum())
        n_obs += int((sub < CLEAR).sum())

        obs_bins = sub < 600
        min_fwd = float(sub[obs_bins].min()) if obs_bins.any() else 801.0
        ts_series.append(sm["t_rel"]); min_fwd_series.append(min_fwd)

        if sm["lidar"] is not None:
            lid = sm["lidar"][fov_bins]
            l_occ = lid < 600
            l_clr = (lid >= 600) & (lid != UNKNOWN)
            s_occ = sub < 600
            s_clr = sub == CLEAR
            tp_l += int((s_occ & l_occ).sum())
            fp_l += int((s_occ & l_clr).sum())
            fn_l += int((~s_occ & l_occ).sum())
            fclr_l += int((s_clr & (lid < 500)).sum())
            both = s_occ & l_occ
            if both.any():
                err_l.extend(((sub[both].astype(float) - lid[both].astype(float)) * 0.01).tolist())

        if sm["live_od"] is not None:
            lod = sm["live_od"][fov_bins]
            o_occ = lod < 600
            o_clr = (lod >= 600) & (lod != UNKNOWN)
            s_occ = sub < 600
            s_clr = sub == CLEAR
            tp_o += int((s_occ & o_occ).sum())
            fp_o += int((s_occ & o_clr).sum())
            fn_o += int((~s_occ & o_occ).sum())
            fclr_o += int((s_clr & (lod < 500)).sum())
            both = s_occ & o_occ
            if both.any():
                err_o.extend(((sub[both].astype(float) - lod[both].astype(float)) * 0.01).tolist())
            tot_valid_od += 1
            lod_min = float(lod[lod < 600].min()) if (lod < 600).any() else 801.0
            if min_fwd < 100.0 and lod_min > 150.0:
                spike_cnt += 1
            if (lod_min - min_fwd >= 50.0) and (min_fwd < 160.0):
                dip_cnt += 1

    tot = max(n_unk + n_clr + n_obs, 1)
    prec_l = 100.0 * tp_l / max(tp_l + fp_l, 1)
    rec_l = 100.0 * tp_l / max(tp_l + fn_l, 1)
    prec_o = 100.0 * tp_o / max(tp_o + fp_o, 1) if (tp_o + fp_o) else float("nan")
    rec_o = 100.0 * tp_o / max(tp_o + fn_o, 1) if (tp_o + fn_o) else float("nan")
    el = np.array(err_l) if err_l else np.zeros(0)
    eo = np.array(err_o) if err_o else np.zeros(0)
    return dict(
        name=cfg["name"], fill_pct=100.0 * float(np.mean(fills)),
        unk_pct=100.0 * n_unk / tot, clr_pct=100.0 * n_clr / tot, obs_pct=100.0 * n_obs / tot,
        tp_l=tp_l, fp_l=fp_l, fn_l=fn_l, fclr_l=fclr_l, prec_l=prec_l, rec_l=rec_l,
        med_err_l=float(np.median(np.abs(el))) if len(el) else float("nan"),
        bias_l=float(np.median(el)) if len(el) else float("nan"),
        tp_o=tp_o, fp_o=fp_o, fn_o=fn_o, fclr_o=fclr_o, prec_o=prec_o, rec_o=rec_o,
        med_err_o=float(np.median(np.abs(eo))) if len(eo) else float("nan"),
        bias_o=float(np.median(eo)) if len(eo) else float("nan"),
        ms=float(np.median(ms_list)),
        spike_pct=100.0 * spike_cnt / max(tot_valid_od, 1),
        dip_pct=100.0 * dip_cnt / max(tot_valid_od, 1),
        ts=np.array(ts_series), min_fwd=np.array(min_fwd_series),
    )


def _render_depth_snapshot(sm, cfg_base, cfg_best, out_png, title, use_tm=False, tm_kw=None):
    k_ob = Obstacles(fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480, step=4,
                     rmin=0.35, rmax=6.0, above=0.5, floor_margin=cfg_base.get("fm", 0.25), kth=10, min_pts=12,
                     mount_pitch_deg=8.6, cam_dz=0.06)
    best_half = cfg_best.get("half", False)
    if best_half:
        k_ob_best = Obstacles(fx=192.5, fy=192.5, cx=160.0, cy=120.0, w=320, h=240, step=2,
                              rmin=0.35, rmax=6.0, above=0.5, floor_margin=cfg_best.get("fm", 0.25), kth=10, min_pts=12,
                              mount_pitch_deg=8.6, cam_dz=0.06)
    else:
        k_ob_best = k_ob
    L_raw, R_raw = sm["L"], sm["R"]
    if use_tm:
        tm = ToneMapper(**(tm_kw or {}))
        roi = parse_roi("0.10,0.25,0.90,0.875", 640, 480)
        p50, _, _ = roi_stats(L_raw, roi)
        lut = tm.lut(p50, sm["exp_us"], sm["gain"], have_md=sm["have_md"])
        L_alt = tm.process(L_raw, lut); R_alt = tm.process(R_raw, lut)
        alt_lbl = "ToneMapper v2 IR" if cfg_best.get("tm", False) else "ToneMapper v2 IR (visual ref only)"
    else:
        L_alt, R_alt = R_raw, R_raw
        alt_lbl = "Right IR (t=%.1fs)" % sm["t_rel"]

    L_best, R_best = (L_alt, R_alt) if (use_tm and cfg_best.get("tm", False)) else (L_raw, R_raw)
    src_tag = "TMv2" if (use_tm and cfg_best.get("tm", False)) else "Raw"
    du_base, f_base = _compute_stereo_depth(L_raw, R_raw, mode="sgbm_3way", block=5, uniq=10, grad_thr=0)
    du_best, f_best = _compute_stereo_depth(
        L_best, R_best, mode=cfg_best.get("mode", "lr"), block=cfg_best.get("block", 7),
        uniq=cfg_best.get("uniq", 15), sp=cfg_best.get("sp", 200),
        grad_thr=cfg_best.get("grad", 12), half=best_half, right_mode="pure_flip",
        pre=cfg_best.get("pre", "none"), spec_thr=cfg_best.get("spec_thr", 0))
    rb_base = _prefix_rebin(_prefix_distances(k_ob, du_base, sm["roll"], sm["pitch"], sm["hagl"]), k_ob.off, k_ob.inc, k_ob.n, 600)
    rb_best = rebin_depth(k_ob_best.distances(du_best, sm["roll"], sm["pitch"], sm["hagl"]), k_ob_best.off, k_ob_best.inc, k_ob_best.n, 600)

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    ax1 = fig.add_subplot(gs[0, 0]); ax1.imshow(L_raw, cmap="gray", vmin=0, vmax=255)
    ax1.set_title("Left IR (t=%.1fs, hagl=%.2fm)" % (sm["t_rel"], sm["hagl"])); ax1.axis("off")

    ax2 = fig.add_subplot(gs[1, 0]); ax2.imshow(L_alt, cmap="gray", vmin=0, vmax=255)
    ax2.set_title(alt_lbl); ax2.axis("off")

    best_name = cfg_best.get("name", "LR+grad>=%d" % cfg_best.get("grad", 12))
    cmap = plt.cm.turbo_r.copy(); cmap.set_bad("black")
    for ax_d, du, ttl in [(fig.add_subplot(gs[0, 1]), du_base, "Baseline SGBM_3WAY (fill %.1f%%)" % (100 * f_base)),
                          (fig.add_subplot(gs[1, 1]), du_best, "%s %s (fill %.1f%%)" % (src_tag, best_name, 100 * f_best))]:
        dm = np.ma.masked_where((du == 0) | (du > 6000), du * 0.001)
        im = ax_d.imshow(dm, cmap=cmap, vmin=0.35, vmax=6.0)
        ax_d.set_title(ttl); ax_d.axis("off")
        plt.colorbar(im, ax=ax_d, fraction=0.04, label="depth (m)")

    ax_p = fig.add_subplot(gs[:, 2], projection="polar")
    ax_p.set_theta_zero_location("N"); ax_p.set_theta_direction(-1)
    angles = np.radians(np.arange(NB) * INC)
    angles_deg = ((np.arange(NB) * INC + 180.0) % 360.0) - 180.0
    fov_m = (angles_deg >= -55.0) & (angles_deg <= 55.0)
    def _plot_polar(bins, color, label, marker="o", ls="-", show_empty=True):
        occ = (bins < 600) & fov_m
        clr = (bins == CLEAR) & fov_m
        if occ.any():
            ax_p.plot(angles[occ], bins[occ] * 0.01, marker=marker, ls=ls, color=color, ms=4, lw=1.2, label=label)
        elif clr.any() or show_empty:
            ax_p.plot([], [], marker=marker, ls=ls, color=color, ms=4, lw=1.2,
                      label="%s (%s)" % (label, "CLEAR only" if clr.any() else "all UNK"))
        if clr.any():
            ax_p.scatter(angles[clr], np.full(clr.sum(), 6.15), s=18, facecolors="none", edgecolors=color, marker="^")

    _plot_polar(rb_base, "red", "Baseline SGBM_3WAY", marker="x", ls=":")
    _plot_polar(rb_best, "blue", "%s+fixes" % best_name, marker="o", ls="-")
    if sm["lidar"] is not None:
        _plot_polar(sm["lidar"], "green", "/scan lidar", marker="s", ls="--", show_empty=False)
    if sm["live_od"] is not None:
        _plot_polar(sm["live_od"], "black", "live_od (/fmu/in)", marker=".", ls="-", show_empty=False)
    ax_p.set_rmax(6.5); ax_p.set_thetamin(-55); ax_p.set_thetamax(55)
    ax_p.set_title("72-Bin Polar Obstacle Map (m)\n(triangles = CLEAR)"); ax_p.legend(fontsize=8, loc="lower left")

    fig.suptitle(title, fontsize=12)
    fig.savefig(out_png, dpi=120); plt.close(fig)
    print("depth-bench: saved %s" % out_png, flush=True)


def cmd_depth_bench(a):
    os.makedirs(a.out_dir, exist_ok=True)
    krect = _kalibr_rect_maps(os.path.join(ROOT, "real/openvins_bench/imucam_kalibr_drone_20261202.yaml"))
    tm_kw = _tm_kw_from_args(a)

    print("depth-bench: loading bags (3-5 Hz sequential) ...", flush=True)
    s_121922 = _load_depth_bench_bag(os.path.join(ROOT, "data_bench/rec_20261202_121922"), step_every=5)   # 3 Hz, 534 frames
    s_121922_sh = [s for s in _load_depth_bench_bag(os.path.join(ROOT, "data_bench/rec_20261202_121922"), step_every=2, t_min=82.0, t_max=118.0)]
    s_111348 = _load_depth_bench_bag(os.path.join(ROOT, "data_bench/rec_20261202_111348"), step_every=5)   # 3 Hz, 533 frames
    s_131232 = _load_depth_bench_bag(os.path.join(ROOT, "data_bench/rec_20261204_131232"), step_every=5, t_min=30.0, t_max=460.0) # 3 Hz, ~1290 frames

    # Check pure-OpenCV right-matcher parity vs ximgproc on 10 sample frames
    if hasattr(cv2, "ximgproc"):
        diffs_flip, diffs_min = [], []
        for s in s_121922[::50][:10]:
            d_x, _ = _compute_stereo_depth(s["L"], s["R"], mode="lr", grad_thr=12, right_mode="ximgproc")
            d_f, _ = _compute_stereo_depth(s["L"], s["R"], mode="lr", grad_thr=12, right_mode="pure_flip")
            d_m, _ = _compute_stereo_depth(s["L"], s["R"], mode="lr", grad_thr=12, right_mode="pure_min")
            mf = (d_x > 0) & (d_f > 0)
            mm = (d_x > 0) & (d_m > 0)
            if mf.any():
                diffs_flip.append(float(np.median(np.abs(d_x[mf].astype(float) - d_f[mf].astype(float))) * 0.001))
            if mm.any():
                diffs_min.append(float(np.median(np.abs(d_x[mm].astype(float) - d_m[mm].astype(float))) * 0.001))
        print("RIGHT_MATCHER_PARITY (10 frames vs ximgproc): pure_flip med |dd|=%.4f m | pure_min(-64) med |dd|=%.4f m" % (
            np.mean(diffs_flip) if diffs_flip else -1, np.mean(diffs_min) if diffs_min else -1), flush=True)

    cfgs = [
        dict(name="Base_3WAY_b5_u10_PostFix", mode="sgbm_3way", block=5, uniq=10, grad=0, pre_fix=False, filt=True, fm=0.25),
        dict(name="Full_LR_g18_RawRect", mode="lr", block=7, uniq=15, sp=200, grad=18, pre_fix=False, filt=True, fm=0.25),
        dict(name="Half_LR_g12", mode="lr", block=7, uniq=15, sp=200, grad=12, half=True, pre_fix=False, filt=True, fm=0.25),
        dict(name="Half_LR_g8_sp245", mode="lr", block=7, uniq=15, sp=200, grad=8, spec_thr=245, half=True, pre_fix=False, filt=True, fm=0.25),
        dict(name="Half_3WAY_LR_g8_sp245", mode="3way_lr", block=7, uniq=15, sp=200, grad=8, spec_thr=245, half=True, pre_fix=False, filt=True, fm=0.25),
        dict(name="Half_3WAY_ZM15_g8_sp245_fm015", mode="3way_lr", block=7, uniq=15, sp=200, grad=8, spec_thr=245, pre="zm15", half=True, pre_fix=False, filt=True, fm=0.15),
        dict(name="Half_3WAY_ZM15_g8_sp245", mode="3way_lr", block=7, uniq=15, sp=200, grad=8, spec_thr=245, pre="zm15", half=True, pre_fix=False, filt=True, fm=0.25),
        dict(name="Half_3WAY_ZM15_g10_sp245", mode="3way_lr", block=7, uniq=15, sp=200, grad=10, spec_thr=245, pre="zm15", half=True, pre_fix=False, filt=True, fm=0.25),
    ]

    datasets = [
        ("121922_full", s_121922, cfgs),
        ("121922_shiny", s_121922_sh, cfgs),
        ("111348_full", s_111348, cfgs),
        ("131232_air", s_131232, cfgs),
    ]
    all_results = {}
    ts_131232 = {}
    for dname, samps, dcfgs in datasets:
        print("\n=== %s (%d frames) ===" % (dname, len(samps)), flush=True)
        print("%-30s %6s %17s %14s %11s %14s %11s %9s %6s" % (
            "Config", "Fill%", "UNK/CLR/OBS%", "Scan P/R/FC%", "Scan |e|/b", "Live P/R/FC%", "Live |e|/b", "Spk/Dip%", "ms/fr"))
        rows = []
        for c in dcfgs:
            res = _eval_depth_cfg(samps, c, krect=krect, tm_kw=tm_kw)
            if dname == "131232_air":
                ts_131232[c["name"]] = res
            res_clean = {k: v for k, v in res.items() if k not in ("ts", "min_fwd")}
            rows.append(res_clean)
            fclr_l_pct = 100.0 * res["fclr_l"] / max(res["tp_l"] + res["fn_l"], 1)
            fclr_o_pct = 100.0 * res["fclr_o"] / max(res["tp_o"] + res["fn_o"], 1) if (res["tp_o"] + res["fn_o"]) else float("nan")
            print("%-30s %5.1f%% %5.1f/%5.1f/%5.1f %4.0f/%4.0f/%4.1f%% %5.2f/%+5.2f %4.0f/%4.0f/%4.1f%% %5.2f/%+5.2f %4.1f/%4.1f %5.1f" % (
                res["name"], res["fill_pct"], res["unk_pct"], res["clr_pct"], res["obs_pct"],
                res["prec_l"], res["rec_l"], fclr_l_pct, res["med_err_l"], res["bias_l"],
                res["prec_o"], res["rec_o"], fclr_o_pct, res["med_err_o"], res["bias_o"],
                res["spike_pct"], res["dip_pct"], res["ms"]), flush=True)
        all_results[dname] = rows

    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        json.dump(all_results, open(a.json_out, "w"), indent=1)

    # Render the 4 Cycle 3 depth PNGs comparing Baseline SGBM_3WAY vs Half_3WAY_ZM15_g8_sp245 (fm=0.25, cfgs[6])
    cfg_best = cfgs[6]
    sm_121922 = min(s_121922_sh, key=lambda x: abs(x["t_rel"] - 100.0))
    _render_depth_snapshot(sm_121922, cfgs[0], cfg_best, os.path.join(a.out_dir, "depth_121922_shiny.png"),
                           "121922 Shiny Floor Depth & Obstacles (t~100s)", use_tm=True, tm_kw=tm_kw)

    sm_131232 = min(s_131232, key=lambda x: abs(x["t_rel"] - 200.0))
    _render_depth_snapshot(sm_131232, cfgs[0], cfg_best, os.path.join(a.out_dir, "depth_131232_hover.png"),
                           "131232 Airborne Hover Depth vs /scan & live_od (t~200s)", use_tm=False, tm_kw=tm_kw)

    sm_111348 = min(s_111348, key=lambda x: abs(x["t_rel"] - 60.0))
    _render_depth_snapshot(sm_111348, cfgs[0], cfg_best, os.path.join(a.out_dir, "depth_111348_loop.png"),
                           "111348 Loop Depth & Obstacles vs /scan (t~60s)", use_tm=False, tm_kw=tm_kw)

    # depth_timeseries_131232.png
    fig, axs = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    fov_bins = np.array([b % NB for b in range(-7, 8)])
    lod_ts = [s["t_rel"] for s in s_131232 if s["live_od"] is not None]
    lod_min = [float(s["live_od"][fov_bins][s["live_od"][fov_bins] < 600].min()) if (s["live_od"][fov_bins] < 600).any() else 801.0
               for s in s_131232 if s["live_od"] is not None]
    axs[0].plot(lod_ts, lod_min, "k-", lw=1.4, label="live_od (/fmu/in)")
    for k in ("Base_3WAY_b5_u10_PostFix", "Full_LR_g18_RawRect", "Half_3WAY_ZM15_g8_sp245_fm015", "Half_3WAY_ZM15_g8_sp245"):
        r = ts_131232[k]
        axs[0].plot(r["ts"], r["min_fwd"], lw=1.0, alpha=0.85,
                    label="%s (spike=%.1f%%, dip=%.1f%%)" % (k, r["spike_pct"], r["dip_pct"]))
    axs[0].set_ylim(0, 820); axs[0].set_ylabel("min fwd (cm)")
    axs[0].set_title("131232 Min Forward Obstacle Distance (30-460s)"); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)

    names = [r["name"] for r in all_results["131232_air"]]
    x = np.arange(len(names))
    axs[1].bar(x - 0.25, [r["unk_pct"] for r in all_results["131232_air"]], width=0.25, label="UNKNOWN%", color="gray")
    axs[1].bar(x, [r["clr_pct"] for r in all_results["131232_air"]], width=0.25, label="CLEAR%", color="skyblue")
    axs[1].bar(x + 0.25, [r["obs_pct"] for r in all_results["131232_air"]], width=0.25, label="OBS%", color="tomato")
    axs[1].set_xticks(x); axs[1].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axs[1].set_ylabel("% FOV bins"); axs[1].set_title("131232 FOV Classification Fractions"); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)

    axs[2].bar(x - 0.15, [r["ms"] for r in all_results["131232_air"]], width=0.3, label="runtime (ms/fr)", color="teal")
    ax_e = axs[2].twinx()
    ax_e.plot(x + 0.15, [r["med_err_o"] for r in all_results["131232_air"]], "ro", ms=7, label="med |err| vs live_od (m)")
    axs[2].set_xticks(x); axs[2].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axs[2].set_ylabel("ms / frame"); ax_e.set_ylabel("med |err| (m)", color="r")
    axs[2].set_title("131232 Runtime vs Accuracy Trade-off"); axs[2].grid(alpha=0.3)
    h1, l1 = axs[2].get_legend_handles_labels(); h2, l2 = ax_e.get_legend_handles_labels()
    axs[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    ts_png = os.path.join(a.out_dir, "depth_timeseries_131232.png")
    fig.savefig(ts_png, dpi=120); plt.close(fig)
    print("depth-bench: saved %s" % ts_png, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make-tm-bag", action="store_true")
    g.add_argument("--ir", action="store_true")
    g.add_argument("--tracks", action="store_true")
    g.add_argument("--traj", action="store_true")
    g.add_argument("--lc", action="store_true")
    g.add_argument("--depth-bench", action="store_true")

    p.add_argument("--bag")
    p.add_argument("--out", default="diag_plots/cycle_1/out.png")
    p.add_argument("--out-dir", default="diag_plots/cycle_1")
    p.add_argument("--times", nargs="+", type=float)
    p.add_argument("--apply-tm", action="store_true")
    p.add_argument("--tm-c", type=float, default=8.0)
    p.add_argument("--tm-headroom", type=float, default=16.0)
    p.add_argument("--tm-clahe", type=float, default=1.2)
    p.add_argument("--tm-glare-thr", type=float, default=230.0)
    p.add_argument("--tm-label", default="")
    p.add_argument("--grid", nargs=2, type=int, default=[5, 4])
    p.add_argument("--num-pts", type=int, default=200)
    p.add_argument("--fast-thresh", type=int, default=10)
    p.add_argument("--min-px-dist", type=int, default=10)

    p.add_argument("--runs", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--bag-pose")
    p.add_argument("--jump-thresh", type=float, default=0.20)

    p.add_argument("--lc-mode", choices=("121922", "131232", "cross", "all"), default="all")
    p.add_argument("--ov-est")
    p.add_argument("--close-dir")
    p.add_argument("--fuse-dir")
    p.add_argument("--fuse-jump0-dir")
    p.add_argument("--twin-fuse-dir")
    p.add_argument("--self-query-dir")
    p.add_argument("--query-dir")
    p.add_argument("--map-dir")
    p.add_argument("--map-rec")
    p.add_argument("--query-rec")
    p.add_argument("--clahe-maps", nargs="+")
    p.add_argument("--json-out")

    a = p.parse_args()
    if a.make_tm_bag:
        cmd_make_tm_bag(a)
    elif a.ir:
        cmd_ir(a)
    elif a.tracks:
        cmd_tracks(a)
    elif a.traj:
        cmd_traj(a)
    elif a.lc:
        cmd_lc(a)
    elif a.depth_bench:
        cmd_depth_bench(a)


if __name__ == "__main__":
    main()
