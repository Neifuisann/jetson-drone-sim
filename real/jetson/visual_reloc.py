#!/usr/bin/env python3
"""Dual-camera XFeat Visual Relocalization Engine for Jetson Nano + Laptop (Python 3.6.9).

Zero PyTorch, zero SciPy, and zero pymavlink runtime dependencies (NumPy + OpenCV only, with optional
TensorRT 8.2.1 `tensorrt` + `pycuda` backend when running on Jetson Nano with a built FP16 `.engine`).

Components:
  1. XFeatOnnxRunner: loads `xfeat_480x640_opset13.onnx` or `xfeat_256x320_opset13.onnx` via
     `cv2.dnn.readNetFromONNX` (or optional TRT 8.2.1 `.engine`), performing exact NumPy
     InstanceNorm2d preprocessing, 5x5 NMS top-K keypoint extraction, and zero-extra-MACs
     `GeM-192` global place descriptor pooling.
  2. XFeatLiteMap & ForwardIRRelocalizer: loads compact FP16 `.npz` visual maps (or builds
     in-memory keyframes from stereo IR or IR+depth), runs `GeM-192` top-K VPR + mutual-NN
     cosine >= 0.75 + `cv2.solvePnPRansac` -> verified metric (x, y, yaw, cov, n_inliers, vpr_sim).
  3. BellyBreadcrumbRelocalizer: tile-alias-proof downward fisheye floor breadcrumb relocalizer
     using `belly_calib.json` equidistant rays + known roll/pitch + ToF HAGL. Records outbound
     256x320 keyframes every ~0.8 m (capped <= 120 KFs = < 10 MB RAM) and verifies return matches
     with 3 strict anti-tile-alias gates:
       (i)   EKF spatial prior radius <= 1.5 m (expanded <= 2.5 m when prior_std_m > 0.6 m),
       (ii)  Metric equidistant-ray 3-DoF SE(2) RANSAC (<= 0.08 m inlier threshold, >= 25 inliers,
             spatial spread >= 0.12 m minor-axis std & >= 6 occupied 0.15 m cells, legs masked),
       (iii) 3-frame Sequential PCM / EKF-motion consensus (>= 3 agreeing matches within <= 0.20 m
             XY and <= 5.0 deg yaw spanning >= 0.4 s or >= 0.25 m EKF motion).

Usage (offline smoke / latency check):
  python3 real/jetson/visual_reloc.py --onnx rl/neural_perception/models/xfeat_256x320_opset13.onnx
"""
import argparse
import collections
import json
import math
import os
import time

import cv2
import numpy as np


def _wrap_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def _rot_err_deg(R1, R2):
    R_rel = R1.T.dot(R2)
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    return math.degrees(math.acos(tr))


def _se2_compose(a, b):
    """Compose SE(2) poses a = (ax, ay, ayaw) and b = (bx, by, byaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        _wrap_pi(a[2] + b[2]),
    )


def _se2_inv(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return (-(c * p[0] + s * p[1]), s * p[0] - c * p[1], _wrap_pi(-p[2]))


def _se2_between(p_ekf, p_world):
    """Return T_map_ekf such that _se2_compose(T_map_ekf, p_ekf) == p_world."""
    return _se2_compose(p_world, _se2_inv(p_ekf))


def _circular_median(angles):
    vals = [float(a) for a in angles if math.isfinite(float(a))]
    if not vals:
        return 0.0
    cs = sum(math.cos(a) for a in vals)
    sn = sum(math.sin(a) for a in vals)
    ref = math.atan2(sn, cs) if math.hypot(cs, sn) > 1e-9 else vals[0]
    diffs = sorted(_wrap_pi(a - ref) for a in vals)
    m = len(diffs)
    med = diffs[m >> 1] if (m & 1) else 0.5 * (diffs[(m >> 1) - 1] + diffs[m >> 1])
    return _wrap_pi(ref + med)


# ---------------------------------------------------------------------------
# Exact XFeat NumPy Pre/Post-Processing, GeM-192 Pooling & Mutual-NN Matching
# ---------------------------------------------------------------------------

def xfeat_preproc(img):
    """Grayscale/BGR uint8 (H, W[, C]) -> (1, 1, H, W) float32 matching XFeatModel.norm exactly."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        gray = arr.mean(axis=2)
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError("Expected 2D or 3D image, got shape %s" % (arr.shape,))
    if gray.size == 0:
        raise ValueError("Empty image")
    if float(gray.max()) > 1.5:
        gray = gray * np.float32(1.0 / 255.0)
    mu = float(gray.mean())
    var = float(np.mean((gray - mu) ** 2))
    inv_std = np.float32(1.0 / math.sqrt(var + 1e-5))
    normed = (gray - np.float32(mu)) * inv_std
    return np.ascontiguousarray(normed[None, None, :, :], dtype=np.float32)


def _bilinear_sample_chw(fmap, xs, ys, H_img, W_img):
    """Exact NumPy mirror of XFeat InterpolateSparse2d (align_corners=False, normgrid W-1/H-1)."""
    c, fh, fw = fmap.shape
    if xs.size == 0:
        return np.zeros((0, c), dtype=np.float32)
    gx = xs.astype(np.float32) * (float(fw) / float(max(W_img - 1, 1))) - np.float32(0.5)
    gy = ys.astype(np.float32) * (float(fh) / float(max(H_img - 1, 1))) - np.float32(0.5)
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = (gx - x0).astype(np.float32)[:, None]
    fy = (gy - y0).astype(np.float32)[:, None]
    x1 = x0 + 1
    y1 = y0 + 1

    f_hwc = np.ascontiguousarray(fmap.astype(np.float32).transpose(1, 2, 0))
    f_flat = f_hwc.reshape(fh * fw, c)

    x0c = np.clip(x0, 0, fw - 1)
    x1c = np.clip(x1, 0, fw - 1)
    y0c = np.clip(y0, 0, fh - 1)
    y1c = np.clip(y1, 0, fh - 1)

    m00 = ((x0 >= 0) & (x0 < fw) & (y0 >= 0) & (y0 < fh)).astype(np.float32)[:, None]
    m10 = ((x1 >= 0) & (x1 < fw) & (y0 >= 0) & (y0 < fh)).astype(np.float32)[:, None]
    m01 = ((x0 >= 0) & (x0 < fw) & (y1 >= 0) & (y1 < fh)).astype(np.float32)[:, None]
    m11 = ((x1 >= 0) & (x1 < fw) & (y1 >= 0) & (y1 < fh)).astype(np.float32)[:, None]

    out = (f_flat[y0c * fw + x0c] * (m00 * (1.0 - fx) * (1.0 - fy))
           + f_flat[y0c * fw + x1c] * (m10 * fx * (1.0 - fy))
           + f_flat[y1c * fw + x0c] * (m01 * (1.0 - fx) * fy)
           + f_flat[y1c * fw + x1c] * (m11 * fx * fy))
    return out.astype(np.float32)


def xfeat_post(feats, kpts_logits, heatmap, max_kp=1024, nms_k=5, border=4, thresh=0.05):
    """Pure-NumPy + OpenCV XFeat post-processing (matches rl/neural_perception/xfeat_trt.py exactly)."""
    c_desc, dh, dw = feats.shape
    H_img, W_img = dh * 8, dw * 8
    if max_kp is not None and max_kp <= 0:
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, c_desc), dtype=np.float32))

    kl = np.ascontiguousarray(kpts_logits, dtype=np.float32)
    m = kl.max(axis=0, keepdims=True)
    e = np.exp(kl - m)
    prob = e[:64] * (np.float32(1.0) / e.sum(axis=0, keepdims=True))
    kmap = prob.transpose(1, 2, 0).reshape(dh, dw, 8, 8).transpose(0, 2, 1, 3).reshape(H_img, W_img)
    kmap = np.ascontiguousarray(kmap, dtype=np.float32)

    nms_k = max(1, int(nms_k))
    if nms_k % 2 == 0:
        nms_k += 1
    kernel = np.ones((nms_k, nms_k), np.uint8)
    k_work = np.where(kmap > np.float32(thresh), kmap, np.float32(0.0))
    dil = cv2.dilate(k_work, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
    mask = (k_work > np.float32(0.0)) & (k_work == dil)
    if border > 0:
        b = int(border)
        mask[:b, :] = False
        mask[:, :b] = False
        mask[-b:, :] = False
        mask[:, -b:] = False

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, c_desc), dtype=np.float32))

    hmap_3d = heatmap[None, :, :] if heatmap.ndim == 2 else heatmap
    rel = _bilinear_sample_chw(hmap_3d, xs, ys, H_img, W_img)[:, 0]
    sc = kmap[ys, xs] * rel

    n_det = sc.size
    if max_kp is not None and n_det > max_kp:
        top = np.argpartition(-sc, max_kp)[:max_kp]
        ord_i = top[np.argsort(-sc[top], kind="mergesort")]
    else:
        ord_i = np.argsort(-sc, kind="mergesort")
    xs, ys, sc = xs[ord_i], ys[ord_i], sc[ord_i]
    kp = np.stack([xs, ys], axis=1).astype(np.float32)

    f32 = np.ascontiguousarray(feats, dtype=np.float32)
    fnrm = np.linalg.norm(f32, axis=0, keepdims=True)
    f32 = f32 / np.maximum(fnrm, np.float32(1e-12))
    desc = _bilinear_sample_chw(f32, xs, ys, H_img, W_img)
    dnrm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(dnrm, np.float32(1e-12))
    return kp, sc.astype(np.float32), desc.astype(np.float32)


def xfeat_global_gem(feats, b5=None, p=3.0):
    """Zero-extra-CNN-cost Multi-Scale Generalized Mean (GeM-192) global place descriptor."""
    parts = []
    pf = float(p)
    inv_p = 1.0 / pf
    if b5 is not None:
        b = np.maximum(np.asarray(b5, dtype=np.float32), np.float32(1e-6))
        g5 = np.power(np.mean(np.power(b, pf), axis=(1, 2)), inv_p)
        n5 = float(np.linalg.norm(g5))
        if n5 > 1e-12:
            g5 = g5 / np.float32(n5)
        parts.append(g5)
    f = np.asarray(feats, dtype=np.float32)
    fn = np.linalg.norm(f, axis=0, keepdims=True)
    f_u = f / np.maximum(fn, np.float32(1e-12))
    g_f = np.mean(f_u, axis=(1, 2))
    nf = float(np.linalg.norm(g_f))
    if nf > 1e-12:
        g_f = g_f / np.float32(nf)
    parts.append(g_f)
    vec = np.concatenate(parts, axis=0).astype(np.float32)
    vn = float(np.linalg.norm(vec))
    if vn > 1e-12:
        vec = vec / np.float32(vn)
    return vec


def _validate_image(img, min_h=32, min_w=32):
    """Fail-closed image validator: requires non-None 2D/3D array with H >= 32, W >= 32 and finite values."""
    if img is None:
        return False
    try:
        arr = np.asarray(img)
    except Exception:  # noqa: BLE001
        return False
    if arr.ndim not in (2, 3) or arr.size == 0:
        return False
    if int(arr.shape[0]) < int(min_h) or int(arr.shape[1]) < int(min_w):
        return False
    if arr.ndim == 3 and int(arr.shape[2]) not in (1, 3, 4):
        return False
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        return False
    return True


def mnn_match(desc0, desc1, min_cos=0.75, ratio_margin=0.0, ratio_thr=None,
              bidirectional_ratio=False, return_sim=False):
    """Mutual Nearest Neighbor matcher for unit-norm descriptors with optional Lowe 2nd-NN distinctiveness test.

    Args:
      desc0, desc1: (N0, D), (N1, D) unit-norm float32/float16 descriptors
      min_cos: minimum cosine similarity for a valid match
      ratio_margin: minimum cosine gap (cos1 - cos2 >= ratio_margin) to 2nd nearest neighbor
                    (Lowe's distinctiveness test; rejects repetitive descriptors when > 0)
      ratio_thr: optional Lowe L2-distance ratio ceiling d1 / d2 <= ratio_thr (e.g. 0.95)
      bidirectional_ratio: if True, also enforce distinctiveness in the reverse (desc1 -> desc0) direction
      return_sim: if True, returns (i0, i1, cs, S) where S is the (N0, N1) float32 cosine matrix.
    """
    n0 = int(desc0.shape[0]) if desc0 is not None else 0
    n1 = int(desc1.shape[0]) if desc1 is not None else 0
    if n0 == 0 or n1 == 0:
        empty = (np.zeros((0,), dtype=np.int32),
                 np.zeros((0,), dtype=np.int32),
                 np.zeros((0,), dtype=np.float32))
        if return_sim:
            return empty[0], empty[1], empty[2], np.zeros((n0, n1), dtype=np.float32)
        return empty
    d0 = np.ascontiguousarray(desc0, dtype=np.float32)
    d1 = np.ascontiguousarray(desc1, dtype=np.float32)
    S = d0.dot(d1.T)
    best1 = np.argmax(S, axis=1)
    idx0 = np.arange(n0, dtype=np.int32)
    val1 = S[idx0, best1]
    best0 = np.argmax(S, axis=0)
    keep = (best0[best1] == idx0) & (val1 >= np.float32(min_cos)) & np.isfinite(val1)
    rm = float(ratio_margin)
    use_rthr = (ratio_thr is not None and math.isfinite(float(ratio_thr)) and 0.0 < float(ratio_thr) < 1.0)
    if (rm > 0.0 or use_rthr) and np.any(keep):
        # Forward 2nd-NN distinctiveness: cos1 - cos2 >= ratio_margin (and optional d1/d2 <= ratio_thr)
        if n1 >= 2:
            S[idx0, best1] = np.float32(-2.0)
            val2_fwd = S.max(axis=1)
            S[idx0, best1] = val1
            if rm > 0.0:
                keep = keep & ((val1 - val2_fwd) >= np.float32(rm))
            if use_rthr:
                r2 = np.float32(float(ratio_thr) ** 2)
                d1_sq = np.maximum(np.float32(0.0), np.float32(2.0) * (np.float32(1.0) - val1))
                d2_sq = np.maximum(np.float32(1e-12), np.float32(2.0) * (np.float32(1.0) - val2_fwd))
                keep = keep & (d1_sq <= r2 * d2_sq)
        if bidirectional_ratio and n0 >= 2 and np.any(keep):
            idx1 = np.arange(n1, dtype=np.int32)
            val0_best = S[best0, idx1]
            S[best0, idx1] = np.float32(-2.0)
            val2_rev = S.max(axis=0)
            S[best0, idx1] = val0_best
            if rm > 0.0:
                keep = keep & ((val1 - val2_rev[best1]) >= np.float32(rm))
            if use_rthr:
                r2 = np.float32(float(ratio_thr) ** 2)
                d1_sq = np.maximum(np.float32(0.0), np.float32(2.0) * (np.float32(1.0) - val1))
                d2_sq = np.maximum(np.float32(1e-12), np.float32(2.0) * (np.float32(1.0) - val2_rev[best1]))
                keep = keep & (d1_sq <= r2 * d2_sq)
    i0 = idx0[keep].astype(np.int32)
    i1 = best1[keep].astype(np.int32)
    cs = val1[keep].astype(np.float32)
    if return_sim:
        return i0, i1, cs, S
    return i0, i1, cs


# ---------------------------------------------------------------------------
# Component 1: XFeatOnnxRunner (cv2.dnn CPU + Optional TensorRT 8.2.1 GPU)
# ---------------------------------------------------------------------------

def _infer_hw_from_path(path, default_h=480, default_w=640):
    bn = os.path.basename(str(path or "")).lower()
    if "256x320" in bn:
        return 256, 320
    if "480x640" in bn:
        return 480, 640
    return int(default_h), int(default_w)


class _TrtEngineRunner(object):
    """Optional TensorRT 8.2.1 + PyCUDA FP16 engine runner for Jetson Nano (loaded lazily)."""

    def __init__(self, engine_path):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
        self._trt = trt
        self._cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as fh:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine: %s" % engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings = []
        self.host_in = None
        self.dev_in = None
        self.outputs = []  # list of (name, host_arr, dev_buf, shape)
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(dev_mem))
            if self.engine.binding_is_input(i):
                self.host_in = host_mem
                self.dev_in = dev_mem
                self.in_shape = shape
            else:
                self.outputs.append((name, host_mem, dev_mem, shape))

    def forward(self, x_nchw):
        cuda = self._cuda
        np.copyto(self.host_in, np.ascontiguousarray(x_nchw, dtype=self.host_in.dtype).ravel())
        cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        outs = []
        for _nm, h_mem, d_mem, shape in self.outputs:
            cuda.memcpy_dtoh_async(h_mem, d_mem, self.stream)
        self.stream.synchronize()
        for _nm, h_mem, _d_mem, shape in self.outputs:
            outs.append(h_mem.reshape(shape).astype(np.float32, copy=True))
        return outs


class XFeatOnnxRunner(object):
    """Jetson Nano & laptop XFeat runner (`cv2.dnn` ONNX + optional TensorRT 8.2.1 `.engine`)."""

    def __init__(self, model_path, h=None, w=None, backend="auto", threads=None):
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError("XFeat model file not found: %r" % (model_path,))
        self.model_path = str(model_path)
        ih, iw = _infer_hw_from_path(model_path)
        self.h = int(ih if h is None else h)
        self.w = int(iw if w is None else w)
        if self.h % 32 != 0 or self.w % 32 != 0:
            raise ValueError("XFeat H, W must be multiples of 32 (got %dx%d)" % (self.h, self.w))
        self.backend = str(backend)
        self._trt = None
        self.net = None
        self.out_names = []

        is_engine = self.model_path.lower().endswith((".engine", ".trt", ".plan"))
        if self.backend == "trt" or (self.backend == "auto" and is_engine):
            try:
                self._trt = _TrtEngineRunner(self.model_path)
                self.backend = "trt"
                if len(self._trt.in_shape) == 4:
                    self.h = int(self._trt.in_shape[2])
                    self.w = int(self._trt.in_shape[3])
            except Exception as exc:
                if self.backend == "trt" or is_engine:
                    raise RuntimeError("TensorRT backend requested but unavailable: %s" % exc)
                self._trt = None

        if self._trt is None:
            self.backend = "cv2"
            self.net = cv2.dnn.readNetFromONNX(self.model_path)
            if threads is not None and int(threads) > 0:
                cv2.setNumThreads(int(threads))
            self.out_names = list(self.net.getUnconnectedOutLayersNames())

    def raw(self, img):
        """Image (H, W[, C]) -> (feats [64,h,w], kpts [65,h,w], heatmap [1,h,w], b5 [128,h/4,w/4] or None)."""
        if img.shape[0] != self.h or img.shape[1] != self.w:
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        x = xfeat_preproc(img)
        if self._trt is not None:
            outs = self._trt.forward(x)
        else:
            self.net.setInput(x)
            outs = self.net.forward(self.out_names)
        feats = kpts = hmap = b5 = None
        for arr in outs:
            ch = int(arr.shape[1])
            if ch == 64:
                feats = arr[0]
            elif ch == 65:
                kpts = arr[0]
            elif ch == 1:
                hmap = arr[0]
            elif ch == 128:
                b5 = arr[0]
        if feats is None or kpts is None or hmap is None:
            raise RuntimeError("Unexpected XFeat ONNX outputs: shapes=%s" % ([a.shape for a in outs],))
        return feats, kpts, hmap, b5

    def extract(self, img, max_kp=1024, thresh=0.05, border=4, nms_k=5):
        """Extract (kp [N,2] in original image px, scores [N], desc [N,64], gem [192 or 64])."""
        oh, ow = int(img.shape[0]), int(img.shape[1])
        feats, kpts, hmap, b5 = self.raw(img)
        kp, sc, desc = xfeat_post(feats, kpts, hmap, max_kp=max_kp, nms_k=nms_k, border=border, thresh=thresh)
        if kp.shape[0] > 0 and (oh != self.h or ow != self.w):
            kp[:, 0] *= float(ow) / float(self.w)
            kp[:, 1] *= float(oh) / float(self.h)
        gdesc = xfeat_global_gem(feats, b5=b5)
        return kp, sc, desc, gdesc


# ---------------------------------------------------------------------------
# Component 2: XFeatLiteMap & ForwardIRRelocalizer (GeM-192 + Stereo/Depth PnP)
# ---------------------------------------------------------------------------

class XFeatLiteMap(object):
    """Compact FP16-descriptor + GeM-192 visual map (~42 MB per 550 KFs @ 512 kp)."""

    def __init__(self, K0, D0):
        self.K0 = np.asarray(K0, dtype=np.float64).reshape(3, 3)
        self.D0 = np.asarray(D0, dtype=np.float64).ravel()
        self.poses = []       # list of (4, 4) T_w_c0 float64
        self.descs_f16 = []   # list of (N_i, 64) float16 unit descriptors
        self.xyzs = []        # list of (N_i, 3) float32 3D world points
        self.gems = []        # list of (192,) float32 L2-normalized global descriptors
        self.stamps = []      # list of float timestamps (s)
        self._gem_mat = None

    def add_keyframe(self, T_w_c0, desc, xyz, gem_vec, stamp=0.0):
        self.poses.append(np.asarray(T_w_c0, dtype=np.float64).reshape(4, 4))
        self.descs_f16.append(np.asarray(desc, dtype=np.float16))
        self.xyzs.append(np.asarray(xyz, dtype=np.float32))
        self.gems.append(np.asarray(gem_vec, dtype=np.float32).ravel())
        self.stamps.append(float(stamp))
        self._gem_mat = None

    def __len__(self):
        return len(self.poses)

    def _ensure_gem_mat(self):
        if self._gem_mat is None and self.gems:
            self._gem_mat = np.stack(self.gems, axis=0).astype(np.float32)
        return self._gem_mat

    def memory_bytes(self):
        tot = 0
        for p, d, x, g in zip(self.poses, self.descs_f16, self.xyzs, self.gems):
            tot += p.nbytes + d.nbytes + x.nbytes + g.nbytes
        return int(tot)

    def save_npz(self, path):
        n = len(self.poses)
        counts = np.array([d.shape[0] for d in self.descs_f16], dtype=np.int32)
        offsets = np.zeros(n + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        all_desc = (np.concatenate(self.descs_f16, axis=0)
                    if n > 0 and int(counts.sum()) > 0 else np.zeros((0, 64), np.float16))
        all_xyz = (np.concatenate(self.xyzs, axis=0)
                   if n > 0 and int(counts.sum()) > 0 else np.zeros((0, 3), np.float32))
        poses_arr = np.stack(self.poses, axis=0) if n > 0 else np.zeros((0, 4, 4), np.float64)
        gems_arr = self._ensure_gem_mat() if n > 0 else np.zeros((0, 192), np.float32)
        np.savez(
            path,
            K0=self.K0, D0=self.D0,
            poses=poses_arr, stamps=np.asarray(self.stamps, dtype=np.float64),
            gems=gems_arr, offsets=offsets, desc_f16=all_desc, xyz_f32=all_xyz,
        )

    @classmethod
    def load_npz(cls, path):
        with np.load(path) as d:
            m = cls(d["K0"], d["D0"])
            poses = d["poses"]
            stamps = d["stamps"]
            gems = d["gems"]
            offsets = d["offsets"]
            all_desc = d["desc_f16"]
            all_xyz = d["xyz_f32"]
            for i in range(len(poses)):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                m.poses.append(poses[i].astype(np.float64))
                m.stamps.append(float(stamps[i]))
                m.gems.append(gems[i].astype(np.float32))
                m.descs_f16.append(all_desc[s0:s1])
                m.xyzs.append(all_xyz[s0:s1])
            m._gem_mat = gems.astype(np.float32) if len(gems) else None
        return m


def triangulate_stereo_points(kp_l, desc_l, kp_r, desc_r, K0, D0, K1, D1, T_c1_c0, T_w_c0,
                              min_cos=0.78, max_epipolar_px=2.5, max_reproj_px=1.8,
                              d_min=0.35, d_max=15.0):
    """Pure OpenCV + NumPy stereo triangulation -> (kp_l_kept, desc_kept, xyz_world)."""
    i0, i1, _ = mnn_match(desc_l, desc_r, min_cos=min_cos)
    if i0.size < 8:
        return (np.zeros((0, 2), np.float32),
                np.zeros((0, desc_l.shape[1]), np.float32),
                np.zeros((0, 3), np.float64))
    pts0 = kp_l[i0].astype(np.float64)
    pts1 = kp_r[i1].astype(np.float64)
    u0 = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K0, D0).reshape(-1, 2)
    u1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K1, D1).reshape(-1, 2)
    P0 = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P1 = np.asarray(T_c1_c0, dtype=np.float64)[:3, :]
    Xh = cv2.triangulatePoints(P0, P1, u0.T, u1.T)
    w = Xh[3]
    ok_w = np.abs(w) > 1e-8
    Xc0 = np.zeros((len(w), 3), dtype=np.float64)
    Xc0[ok_w] = (Xh[:3, ok_w] / w[ok_w]).T

    Xc1 = (P1[:3, :3].dot(Xc0.T) + P1[:3, 3:4]).T
    in_depth = ok_w & (Xc0[:, 2] > d_min) & (Xc0[:, 2] < d_max) & (Xc1[:, 2] > d_min) & (Xc1[:, 2] < d_max)
    pr0, _ = cv2.projectPoints(Xc0, np.zeros(3), np.zeros(3), K0, D0)
    pr1, _ = cv2.projectPoints(Xc0, cv2.Rodrigues(P1[:3, :3])[0], P1[:3, 3], K1, D1)
    e0 = np.linalg.norm(pr0.reshape(-1, 2) - pts0, axis=1)
    e1 = np.linalg.norm(pr1.reshape(-1, 2) - pts1, axis=1)
    dy = np.abs(pts0[:, 1] - pts1[:, 1])
    keep = in_depth & (e0 < max_reproj_px) & (e1 < max_reproj_px) & (dy < max_epipolar_px + 4.0)
    if not np.any(keep):
        return (np.zeros((0, 2), np.float32),
                np.zeros((0, desc_l.shape[1]), np.float32),
                np.zeros((0, 3), np.float64))
    Xc0_k = Xc0[keep]
    Tw = np.asarray(T_w_c0, dtype=np.float64).reshape(4, 4)
    Xw = (Tw[:3, :3].dot(Xc0_k.T) + Tw[:3, 3:4]).T
    return kp_l[i0[keep]], desc_l[i0[keep]], Xw


class ForwardIRRelocalizer(object):
    """Forward D430 IR visual relocalizer: GeM-192 VPR + mutual-NN >= 0.75 + PnP RANSAC."""

    def __init__(
        self,
        runner,
        lite_map=None,
        map_npz=None,
        K0=None,
        D0=None,
        T_b_c0=None,
        max_kp=1024,
        thresh=0.05,
        min_cos=0.75,
        ratio_margin=0.0,
        min_inliers=25,
        reproj_px=3.0,
        top_k_cands=3,
        prior_r_m=2.0,
        prior_yaw_deg=60.0,
        max_tilt_deg=35.0,
        sigma_xy_base=0.12,
        sigma_yaw_deg_base=2.0,
    ):
        self.runner = runner
        if lite_map is not None:
            self.map = lite_map
        elif map_npz is not None:
            self.map = XFeatLiteMap.load_npz(map_npz)
        elif K0 is not None:
            self.map = XFeatLiteMap(K0, np.zeros(4) if D0 is None else D0)
        else:
            self.map = XFeatLiteMap(np.eye(3), np.zeros(4))
        self.T_b_c0 = (np.asarray(T_b_c0, dtype=np.float64).reshape(4, 4)
                       if T_b_c0 is not None else None)
        self._T_c0_b = np.linalg.inv(self.T_b_c0) if self.T_b_c0 is not None else None
        self.max_kp = int(max_kp)
        self.thresh = float(thresh)
        self.min_cos = float(min_cos)
        self.ratio_margin = max(0.0, float(ratio_margin))
        self.min_inliers = int(min_inliers)
        self.reproj_px = float(reproj_px)
        self.top_k_cands = max(1, int(top_k_cands))
        self.prior_r_m = float(prior_r_m)
        self.prior_yaw_deg = float(prior_yaw_deg)
        self.max_tilt_deg = float(max_tilt_deg)
        self.sigma_xy_base = float(sigma_xy_base)
        self.sigma_yaw_base = math.radians(float(sigma_yaw_deg_base))
        self._clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))

    def _valid_T44(self, T):
        if T is None:
            return None
        try:
            arr = np.asarray(T, dtype=np.float64).reshape(4, 4)
        except (TypeError, ValueError):
            return None
        if not np.all(np.isfinite(arr)):
            return None
        return arr

    def add_keyframe_stereo(self, img_l, img_r, T_w_c0, K1, D1, T_c1_c0, stamp=0.0, apply_clahe=False):
        """Extract XFeat on stereo IR pair, triangulate 3D points, and append to lite_map."""
        Tw = self._valid_T44(T_w_c0)
        if (Tw is None or not _validate_image(img_l) or not _validate_image(img_r)
                or not math.isfinite(float(stamp))):
            return 0
        im_l = self._clahe.apply(img_l) if apply_clahe else img_l
        im_r = self._clahe.apply(img_r) if apply_clahe else img_r
        kl, _, dl, gl = self.runner.extract(im_l, max_kp=self.max_kp, thresh=self.thresh)
        kr, _, dr, _ = self.runner.extract(im_r, max_kp=self.max_kp, thresh=self.thresh)
        _, d3, xyz = triangulate_stereo_points(
            kl, dl, kr, dr, self.map.K0, self.map.D0, K1, D1, T_c1_c0, Tw, min_cos=max(0.75, self.min_cos),
        )
        self.map.add_keyframe(Tw, d3, xyz, gl, stamp=stamp)
        return int(xyz.shape[0])

    def add_keyframe_depth(self, img_l, depth_m, T_w_c0, stamp=0.0, d_min=0.35, d_max=12.0, apply_clahe=False):
        """Extract XFeat on left IR + metric depth image (H, W) float32/uint16(mm) -> add keyframe."""
        Tw = self._valid_T44(T_w_c0)
        if Tw is None or not _validate_image(img_l) or depth_m is None or not math.isfinite(float(stamp)):
            return 0
        dep = np.asarray(depth_m)
        if dep.ndim < 2 or dep.shape[0] < 32 or dep.shape[1] < 32:
            return 0
        im_l = self._clahe.apply(img_l) if apply_clahe else img_l
        kl, _, dl, gl = self.runner.extract(im_l, max_kp=self.max_kp, thresh=self.thresh)
        if kl.shape[0] == 0:
            self.map.add_keyframe(Tw, np.zeros((0, 64), np.float32), np.zeros((0, 3), np.float32), gl, stamp=stamp)
            return 0
        scale_d = 0.001 if dep.dtype == np.uint16 else 1.0
        dh, dw = dep.shape[:2]
        ih, iw = im_l.shape[:2]
        ux = np.clip(np.rint(kl[:, 0] * (float(dw) / float(max(iw, 1)))).astype(np.int32), 0, dw - 1)
        uy = np.clip(np.rint(kl[:, 1] * (float(dh) / float(max(ih, 1)))).astype(np.int32), 0, dh - 1)
        z = dep[uy, ux].astype(np.float64) * scale_d
        ok = np.isfinite(z) & (z > d_min) & (z < d_max)
        if not np.any(ok):
            self.map.add_keyframe(Tw, np.zeros((0, 64), np.float32), np.zeros((0, 3), np.float32), gl, stamp=stamp)
            return 0
        u_ok = cv2.undistortPoints(kl[ok].astype(np.float64).reshape(-1, 1, 2), self.map.K0, self.map.D0).reshape(-1, 2)
        z_ok = z[ok]
        Xc = np.column_stack([u_ok[:, 0] * z_ok, u_ok[:, 1] * z_ok, z_ok])
        Xw = (Tw[:3, :3].dot(Xc.T) + Tw[:3, 3:4]).T
        self.map.add_keyframe(Tw, dl[ok], Xw, gl, stamp=stamp)
        return int(Xw.shape[0])

    def _select_candidates(self, gdesc, prior_T_w_c0=None, exclude_t=None, exclude_s=0.0):
        n = len(self.map)
        if n == 0:
            return [], 0.0, "empty"
        G = self.map._ensure_gem_mat()
        sims = G.dot(gdesc).astype(np.float64)
        if exclude_t is not None and exclude_s > 0.0:
            st = np.asarray(self.map.stamps, dtype=np.float64)
            sims = np.where(np.abs(st - float(exclude_t)) < float(exclude_s), -2.0, sims)

        if prior_T_w_c0 is not None:
            T_pr = self._valid_T44(prior_T_w_c0)
            if T_pr is None:
                return [], 0.0, "invalid_prior"
            cands = []
            for i in range(n):
                if sims[i] <= -1.5:
                    continue
                dp = float(np.linalg.norm(self.map.poses[i][:3, 3] - T_pr[:3, 3]))
                if dp > self.prior_r_m:
                    continue
                dr = _rot_err_deg(self.map.poses[i][:3, :3], T_pr[:3, :3])
                if dr <= self.prior_yaw_deg:
                    cands.append((dp + 0.015 * dr - 0.5 * float(sims[i]), i))
            if cands:
                cands.sort()
                chosen = [c[1] for c in cands[:self.top_k_cands]]
                best_sim = float(max(sims[i] for i in chosen))
                return chosen, best_sim, "prior"
            return [], 0.0, "prior_empty"

        order = np.argsort(-sims)
        chosen = [int(i) for i in order[:self.top_k_cands] if sims[i] > -1.5]
        best_sim = float(sims[chosen[0]]) if chosen else 0.0
        return chosen, best_sim, "global_gem"

    def _pose_to_xy_yaw(self, T_w_c0):
        if self._T_c0_b is not None:
            T_w_b = T_w_c0.dot(self._T_c0_b)
            x = float(T_w_b[0, 3])
            y = float(T_w_b[1, 3])
            yaw = math.atan2(float(T_w_b[1, 0]), float(T_w_b[0, 0]))
            return x, y, _wrap_pi(yaw)
        x = float(T_w_c0[0, 3])
        y = float(T_w_c0[1, 3])
        # Camera +Z forward optical axis projected onto horizontal world XY plane
        yaw = math.atan2(float(T_w_c0[1, 2]), float(T_w_c0[0, 2]))
        return x, y, _wrap_pi(yaw)

    def _check_physical_tilt(self, T_w_c0, cands):
        """Verify physical roll/pitch tilt <= max_tilt_deg (yaw-invariant, frame-convention-invariant)."""
        if self._T_c0_b is not None:
            T_w_b = T_w_c0.dot(self._T_c0_b)
            # Body Z axis dot world Z axis: |r22| >= cos(max_tilt), consistent vertical sign with map
            r22 = float(T_w_b[2, 2])
            if not math.isfinite(r22):
                return False
            if cands:
                ref_sign = 1.0 if float(np.mean([self.map.poses[ci].dot(self._T_c0_b)[2, 2] for ci in cands])) >= 0.0 else -1.0
                if r22 * ref_sign < math.cos(math.radians(self.max_tilt_deg)):
                    return False
            else:
                if abs(r22) < math.cos(math.radians(self.max_tilt_deg)):
                    return False
            return True
        # Without T_b_c0, compare world-Z expressed in camera frame (row 2 of R_w_c0) against map keyframes'
        # mean camera-frame gravity axis (invariant to arbitrary yaw around world Z and ENU/NED/body conventions)
        g_q = T_w_c0[2, :3]
        if not np.all(np.isfinite(g_q)):
            return False
        ref_poses = [self.map.poses[ci] for ci in cands] if cands else self.map.poses
        if not ref_poses:
            return True
        g_ref = np.mean([p[2, :3] for p in ref_poses], axis=0)
        gn = float(np.linalg.norm(g_ref))
        if gn < 1e-6:
            return True
        g_ref = g_ref / gn
        cos_t = max(-1.0, min(1.0, float(np.dot(g_q, g_ref))))
        return math.degrees(math.acos(cos_t)) <= self.max_tilt_deg

    def query(self, img_gray, prior_T_w_c0=None, exclude_t=None, exclude_s=0.0, apply_clahe=False):
        """Relocalize a forward IR frame -> verified metric (x, y, yaw, cov, n_inliers, vpr_sim)."""
        t0 = time.perf_counter()
        fail = {
            "ok": False, "mode": "invalid", "reason": "",
            "x": float("nan"), "y": float("nan"), "yaw": float("nan"),
            "T_w_c0": None, "cov": None, "std_xy": float("nan"), "std_yaw": float("nan"),
            "n_inliers": 0, "n_matches": 0, "n_kp": 0,
            "vpr_sim": 0.0, "cands": [],
            "ext_ms": 0.0, "total_ms": 0.0,
            "source": "xfeat_ir",
        }
        if not _validate_image(img_gray):
            fail["reason"] = "invalid_image"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail
        T_pr = None
        if prior_T_w_c0 is not None:
            T_pr = self._valid_T44(prior_T_w_c0)
            if T_pr is None:
                fail["reason"] = "invalid_prior"
                fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
                return fail
        if exclude_t is not None and not math.isfinite(float(exclude_t)):
            fail["reason"] = "invalid_time"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        im = self._clahe.apply(img_gray) if apply_clahe else img_gray
        kp, _, desc, gdesc = self.runner.extract(im, max_kp=self.max_kp, thresh=self.thresh)
        ext_ms = (time.perf_counter() - t0) * 1e3

        cands, vpr_sim, mode = self._select_candidates(
            gdesc, prior_T_w_c0=T_pr, exclude_t=exclude_t, exclude_s=exclude_s,
        )
        fail["mode"] = mode
        fail["n_kp"] = int(kp.shape[0])
        fail["vpr_sim"] = round(float(vpr_sim), 4)
        fail["cands"] = cands
        fail["ext_ms"] = round(ext_ms, 2)
        if not cands or desc.shape[0] < 6:
            fail["reason"] = "no_cands"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        # Deduplicate 2D query keypoints across top_k_cands (keep ONLY highest-cosine match per query kp)
        best_per_q = {}
        for ci in cands:
            dm = self.map.descs_f16[ci].astype(np.float32)
            xm = self.map.xyzs[ci]
            if dm.shape[0] < 6:
                continue
            i0, i1, cs = mnn_match(desc, dm, min_cos=self.min_cos, ratio_margin=self.ratio_margin)
            for k in range(int(i0.size)):
                qi = int(i0[k])
                cval = float(cs[k])
                prev = best_per_q.get(qi)
                if prev is None or cval > prev[0]:
                    best_per_q[qi] = (cval, kp[qi], xm[int(i1[k])])
        n_m = len(best_per_q)
        if n_m < 6:
            fail["n_matches"] = n_m
            fail["reason"] = "few_matches"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        p2 = np.asarray([v[1] for v in best_per_q.values()], dtype=np.float64)
        p3 = np.asarray([v[2] for v in best_per_q.values()], dtype=np.float64)

        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            p3, p2, self.map.K0, self.map.D0,
            iterationsCount=300, reprojectionError=self.reproj_px, confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        n_inl_raw = int(len(inl)) if (ok and inl is not None) else 0
        if not ok or n_inl_raw < self.min_inliers:
            fail["n_inliers"] = n_inl_raw
            fail["n_matches"] = n_m
            fail["reason"] = "pnp_inliers"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        # Verify positive cheirality (Zc > 0) for inliers BEFORE and AFTER LM refinement
        idx_in = inl.ravel()
        R_c_w0, _ = cv2.Rodrigues(rvec)
        Xc0 = (R_c_w0.dot(p3[idx_in].T) + tvec.reshape(3, 1)).T
        pos_mask = np.isfinite(Xc0[:, 2]) & (Xc0[:, 2] > 0.05)
        idx_pos = idx_in[pos_mask]
        if int(idx_pos.size) < self.min_inliers:
            fail["n_inliers"] = int(idx_pos.size)
            fail["n_matches"] = n_m
            fail["reason"] = "cheirality"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        # Refine pose on positive-cheirality inliers via iterative LM PnP
        try:
            ok_r, rvec_r, tvec_r = cv2.solvePnP(
                p3[idx_pos], p2[idx_pos], self.map.K0, self.map.D0,
                rvec=rvec.copy(), tvec=tvec.copy(), useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok_r and np.all(np.isfinite(rvec_r)) and np.all(np.isfinite(tvec_r)):
                rvec, tvec = rvec_r, tvec_r
        except cv2.error:
            pass

        R_c_w, _ = cv2.Rodrigues(rvec)
        Xc_fin = (R_c_w.dot(p3[idx_pos].T) + tvec.reshape(3, 1)).T
        if not np.all(np.isfinite(Xc_fin[:, 2]) & (Xc_fin[:, 2] > 0.0)):
            fail["n_inliers"] = 0
            fail["n_matches"] = n_m
            fail["reason"] = "cheirality"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail
        n_inl = int(idx_pos.size)

        T_w_c0 = np.eye(4, dtype=np.float64)
        T_w_c0[:3, :3] = R_c_w.T
        T_w_c0[:3, 3] = -R_c_w.T.dot(tvec.ravel())
        if not np.all(np.isfinite(T_w_c0)):
            fail["reason"] = "non_finite_pose"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail

        # Verify physical roll/pitch (<= 35 deg) & prior distance/rotation bounds when prior_T_w_c0 is supplied
        if not self._check_physical_tilt(T_w_c0, cands):
            fail["n_inliers"] = n_inl
            fail["n_matches"] = n_m
            fail["reason"] = "tilt_exceeded"
            fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return fail
        if T_pr is not None:
            dp_pr = float(np.linalg.norm(T_w_c0[:3, 3] - T_pr[:3, 3]))
            dr_pr = _rot_err_deg(T_w_c0[:3, :3], T_pr[:3, :3])
            if dp_pr > self.prior_r_m or dr_pr > self.prior_yaw_deg:
                fail["n_inliers"] = n_inl
                fail["n_matches"] = n_m
                fail["reason"] = "prior_mismatch"
                fail["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
                return fail

        x, y, yaw = self._pose_to_xy_yaw(T_w_c0)
        sc = math.sqrt(100.0 / float(max(n_inl, 10)))
        std_xy = max(0.06, min(0.50, self.sigma_xy_base * sc))
        std_yaw = max(math.radians(0.8), min(math.radians(8.0), self.sigma_yaw_base * sc))
        cov = np.diag([std_xy * std_xy, std_xy * std_xy, std_yaw * std_yaw])
        return {
            "ok": True,
            "mode": mode,
            "reason": "ok",
            "x": x,
            "y": y,
            "yaw": yaw,
            "T_w_c0": T_w_c0,
            "cov": cov,
            "std_xy": std_xy,
            "std_yaw": std_yaw,
            "n_inliers": n_inl,
            "n_matches": n_m,
            "n_kp": int(kp.shape[0]),
            "vpr_sim": round(float(vpr_sim), 4),
            "cands": cands,
            "ext_ms": round(ext_ms, 2),
            "total_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "source": "xfeat_ir",
        }


# ---------------------------------------------------------------------------
# Component 3: BellyBreadcrumbRelocalizer (Tile-Alias-Proof Floor Relocalizer)
# ---------------------------------------------------------------------------

def belly_leg_mask(w, h):
    """Mask out Tarot T810 landing gear & antenna wire (identical geometry to belly_flow.py)."""
    m = np.full((int(h), int(w)), 255, dtype=np.uint8)
    sx = float(w) / 640.0
    sy = float(h) / 360.0
    for (x0, y0, x1, y1) in ((95, 185, 225, 360), (470, 205, 640, 360), (0, 0, 640, 4)):
        cv2.rectangle(m, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), 0, -1)
    return m


def pixels_to_floor_metric(pts, w, h, hagl, roll=0.0, pitch=0.0,
                           k_lens=1.3297131164201892, Q=None, use_body_frame=True,
                           max_th_deg=68.0):
    """Project belly fisheye pixels (N, 2) onto flat metric floor (m) via equidistant rays + tilt + HAGL.

    Matches `belly_calib.json` and `belly_flow.py`:
      - 150 deg nominal equidistant model scaled by calibrated lens gain `k_lens`
      - Optional camera->body FRD rotation `Q.T` (when use_body_frame=True)
      - Gravity leveling via R_y(pitch) @ R_x(roll) (FRD body -> horizontal level-body frame)
      - Plane intersection at vertical distance z = hagl (m)
    Fails closed (returns all-False mask) on any non-finite hagl, roll, pitch, dimensions, or lens gain.
    Returns (floor_xy (N, 2) float32, valid_mask (N,) bool).
    """
    pts_a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    n = pts_a.shape[0]
    try:
        wf, hf = float(w), float(h)
        hagl_f = float(hagl)
        roll_f = float(roll)
        pitch_f = float(pitch)
        kl_f = float(k_lens)
    except (TypeError, ValueError):
        return np.zeros((n, 2), dtype=np.float32), np.zeros((n,), dtype=bool)
    if (n == 0 or not (math.isfinite(wf) and math.isfinite(hf) and wf >= 1.0 and hf >= 1.0
                       and math.isfinite(hagl_f) and hagl_f > 0.05
                       and math.isfinite(roll_f) and math.isfinite(pitch_f)
                       and math.isfinite(kl_f) and kl_f > 1e-6)):
        return np.zeros((n, 2), dtype=np.float32), np.zeros((n,), dtype=bool)

    f150 = (wf * 0.5) / math.radians(75.0)
    dx = pts_a[:, 0] - (wf * 0.5 - 0.5)
    dy = pts_a[:, 1] - (hf * 0.5 - 0.5)
    r = np.hypot(dx, dy)
    th150 = r / f150
    max_th = math.radians(float(max_th_deg))
    ok = np.isfinite(r) & (th150 < max_th)

    # True equidistant ray angle using calibrated lens gain k_lens (consistent with belly_calib.json)
    tan_th = np.tan(np.minimum(th150, max_th)) / kl_f
    safe_r = np.where(r > 1e-12, r, 1.0)
    ux = np.where(r > 1e-12, dx / safe_r, 0.0) * tan_th
    uy = np.where(r > 1e-12, dy / safe_r, 0.0) * tan_th

    # Camera XY -> level-body XY (rotate by Q.T if in body FRD frame)
    if use_body_frame and Q is not None:
        Qm = np.asarray(Q, dtype=np.float64).reshape(2, 2)
        bx = Qm[0, 0] * ux + Qm[1, 0] * uy
        by = Qm[0, 1] * ux + Qm[1, 1] * uy
    else:
        bx, by = ux, uy

    # Unnormalized ray in body frame is [bx, by, 1.0]; level by R_y(pitch) @ R_x(roll)
    if abs(roll_f) > 1e-5 or abs(pitch_f) > 1e-5:
        cr, sr = math.cos(roll_f), math.sin(roll_f)
        cp, sp = math.cos(pitch_f), math.sin(pitch_f)
        # First R_x(roll) on [bx, by, 1]
        x1 = bx
        y1 = cr * by - sr * 1.0
        z1 = sr * by + cr * 1.0
        # Then R_y(pitch) on [x1, y1, z1]
        lx = cp * x1 + sp * z1
        ly = y1
        lz = -sp * x1 + cp * z1
        ok = ok & (lz > 0.25)
        inv_z = np.where(lz > 0.25, hagl_f / np.where(lz > 0.25, lz, 1.0), 0.0)
        fx = lx * inv_z
        fy = ly * inv_z
    else:
        fx = bx * hagl_f
        fy = by * hagl_f

    out = np.column_stack([fx, fy]).astype(np.float32)
    ok = ok & np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
    return out, ok


def _eval_competing_se2_peak(A_alt, B_alt, q_idx_alt, tx1, ty1, dth1, inl1,
                             inlier_thresh_m=0.08, max_shift_m=2.5,
                             sep_m=0.30, sep_deg=15.0, min_inl2=18, ratio2=0.50,
                             seed=31337):
    """Search for a distinct competing SE(2) pose T2 (>= sep_m or >= sep_deg away from T1) in (A_alt, B_alt).

    Combines 1-point periodic lattice shift seeds (dth1 + k*pi/2, catches repeating floor tile grids with
    near-100% recall) and 2-point rigid-length SE(2) hypotheses. Counts UNIQUE query keypoints in `q_idx_alt`
    so 1 live keypoint matching multiple KF tiles never double-counts.
    Returns (is_ambiguous: bool, best_inl2: int).
    """
    n_alt = int(A_alt.shape[0])
    thr2_inl = max(int(min_inl2), int(math.ceil(float(ratio2) * float(inl1))))
    if n_alt < thr2_inl:
        return False, 0
    if q_idx_alt is not None and int(np.unique(q_idx_alt).size) < thr2_inl:
        return False, 0

    thr2 = float(inlier_thresh_m) ** 2
    sep_rad = math.radians(float(sep_deg))
    rng = np.random.RandomState(int(seed))

    c_list, s_list, tx_list, ty_list, dth_list = [], [], [], [], []

    # (a) 1-point lattice shift seeds at dth1 + {0, +90, 180, -90} deg (catches periodic tile grids in 1 pair)
    n_s1 = min(n_alt, 48)
    s1_idx = rng.choice(n_alt, size=n_s1, replace=False) if n_alt > n_s1 else np.arange(n_alt)
    As = A_alt[s1_idx]
    Bs = B_alt[s1_idx]
    for rot_off in (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi):
        th = _wrap_pi(float(dth1) + rot_off)
        ct, st = math.cos(th), math.sin(th)
        tx_s = Bs[:, 0] - (ct * As[:, 0] - st * As[:, 1])
        ty_s = Bs[:, 1] - (st * As[:, 0] + ct * As[:, 1])
        c_list.append(np.full(n_s1, ct, dtype=np.float64))
        s_list.append(np.full(n_s1, st, dtype=np.float64))
        tx_list.append(tx_s)
        ty_list.append(ty_s)
        dth_list.append(np.full(n_s1, th, dtype=np.float64))

    # (b) 2-point arbitrary-angle rigid-length-preserving SE(2) seeds
    n_draw = min(400, max(120, n_alt * 2))
    i0 = rng.randint(0, n_alt, size=n_draw)
    i1 = rng.randint(0, n_alt, size=n_draw)
    keep_p = i0 != i1
    if q_idx_alt is not None:
        keep_p = keep_p & (q_idx_alt[i0] != q_idx_alt[i1])
    i0, i1 = i0[keep_p], i1[keep_p]
    if i0.size > 0:
        da = A_alt[i1] - A_alt[i0]
        db = B_alt[i1] - B_alt[i0]
        la = np.hypot(da[:, 0], da[:, 1])
        lb = np.hypot(db[:, 0], db[:, 1])
        thr_len = max(0.06, float(inlier_thresh_m) * 1.25)
        vp = np.nonzero((la >= 0.15) & (lb >= 0.15) & (np.abs(la - lb) <= thr_len))[0]
        if vp.size > 96:
            vp = vp[:96]
        if vp.size > 0:
            da_v, db_v = da[vp], db[vp]
            dot_v = da_v[:, 0] * db_v[:, 0] + da_v[:, 1] * db_v[:, 1]
            crs_v = da_v[:, 0] * db_v[:, 1] - da_v[:, 1] * db_v[:, 0]
            dth_v = np.arctan2(crs_v, dot_v)
            cv_2, sv_2 = np.cos(dth_v), np.sin(dth_v)
            ma_x = 0.5 * (A_alt[i0[vp], 0] + A_alt[i1[vp], 0])
            ma_y = 0.5 * (A_alt[i0[vp], 1] + A_alt[i1[vp], 1])
            mb_x = 0.5 * (B_alt[i0[vp], 0] + B_alt[i1[vp], 0])
            mb_y = 0.5 * (B_alt[i0[vp], 1] + B_alt[i1[vp], 1])
            c_list.append(cv_2)
            s_list.append(sv_2)
            tx_list.append(mb_x - (cv_2 * ma_x - sv_2 * ma_y))
            ty_list.append(mb_y - (sv_2 * ma_x + cv_2 * ma_y))
            dth_list.append(dth_v)

    if not c_list:
        return False, 0

    c_all = np.concatenate(c_list)
    s_all = np.concatenate(s_list)
    tx_all = np.concatenate(tx_list)
    ty_all = np.concatenate(ty_list)
    dth_all = np.concatenate(dth_list)

    # Keep ONLY distinct competing hypotheses (>= sep_m translation OR >= sep_deg rotation from T1)
    # within physical floor overlap shift bound max_shift_m
    dxy_t1 = np.hypot(tx_all - float(tx1), ty_all - float(ty1))
    da_t1 = np.abs(np.arctan2(np.sin(dth_all - float(dth1)), np.cos(dth_all - float(dth1))))
    distinct = ((dxy_t1 >= float(sep_m)) | (da_t1 >= sep_rad)) & (
        (tx_all * tx_all + ty_all * ty_all) <= (float(max_shift_m) * float(max_shift_m))
    )
    if not np.any(distinct):
        return False, 0
    c_all = c_all[distinct]
    s_all = s_all[distinct]
    tx_all = tx_all[distinct]
    ty_all = ty_all[distinct]

    Ax = A_alt[:, 0][None, :]
    Ay = A_alt[:, 1][None, :]
    Bx = B_alt[:, 0][None, :]
    By = B_alt[:, 1][None, :]
    best_inl2 = 0
    n_hyp = int(c_all.shape[0])
    for s0 in range(0, n_hyp, 32):
        s1 = min(n_hyp, s0 + 32)
        cb = c_all[s0:s1, None]
        sb = s_all[s0:s1, None]
        txb = tx_all[s0:s1, None]
        tyb = ty_all[s0:s1, None]
        ex = (cb * Ax - sb * Ay + txb) - Bx
        ey = (sb * Ax + cb * Ay + tyb) - By
        masks = (ex * ex + ey * ey) <= thr2
        cnts = masks.sum(axis=1)
        if int(cnts.max()) < thr2_inl:
            best_inl2 = max(best_inl2, int(cnts.max()))
            continue
        if q_idx_alt is None:
            best_inl2 = max(best_inl2, int(cnts.max()))
            if best_inl2 >= thr2_inl:
                return True, best_inl2
        else:
            # Verify exact unique live-keypoint count for any candidate passing raw pair threshold
            for j in np.nonzero(cnts >= thr2_inl)[0]:
                u_cnt = int(np.unique(q_idx_alt[masks[j]]).size)
                if u_cnt > best_inl2:
                    best_inl2 = u_cnt
                if best_inl2 >= thr2_inl:
                    return True, best_inl2
    return (best_inl2 >= thr2_inl), int(best_inl2)


def _check_lattice_ambiguity(S, floor_live, floor_kf, tx1, ty1, dth1, inl1,
                             inlier_thresh_m=0.08, min_cos_alt=0.76, max_shift_m=2.5,
                             sep_m=0.30, sep_deg=15.0, min_inl2=18, ratio2=0.50,
                             top_k_alt=8, seed=31337):
    """Detect periodic floor-tile lattice ambiguity via apples-to-apples top-K competing SE(2) peak search.

    On periodic tile floors, 1-to-1 MNN can match every pixel to its 0-shift twin while hiding
    identically textured neighboring tiles in the 2nd..8th nearest neighbors. Evaluates BOTH T1
    (inl1_pool) and competing distinct poses T2 (>= sep_m or >= sep_deg away) on the EXACT SAME
    top-K cosine >= min_cos_alt candidate pool, rejecting iff inl2 >= max(min_inl2, ratio2 * inl1_pool).
    """
    n0, n1 = int(S.shape[0]), int(S.shape[1])
    if n0 < int(min_inl2) or n1 < int(min_inl2):
        return False, 0
    k_use = min(int(top_k_alt), n1)
    if k_use < n1:
        top_idx = np.argpartition(-S, k_use - 1, axis=1)[:, :k_use]
    else:
        top_idx = np.broadcast_to(np.arange(n1, dtype=np.int32)[None, :], (n0, n1))
    row_idx = np.repeat(np.arange(n0, dtype=np.int32), k_use)
    col_idx = top_idx.ravel().astype(np.int32)
    vals = S[row_idx, col_idx]
    good_c = np.isfinite(vals) & (vals >= np.float32(min_cos_alt))
    if not np.any(good_c):
        return False, 0
    qi = row_idx[good_c]
    kj = col_idx[good_c]

    # Measure T1's unique-keypoint support in this exact same pool (apples-to-apples denominator!)
    c1, s1 = math.cos(float(dth1)), math.sin(float(dth1))
    A_p = np.asarray(floor_live[qi], dtype=np.float64)
    B_p = np.asarray(floor_kf[kj], dtype=np.float64)
    ex1 = (c1 * A_p[:, 0] - s1 * A_p[:, 1] + float(tx1)) - B_p[:, 0]
    ey1 = (s1 * A_p[:, 0] + c1 * A_p[:, 1] + float(ty1)) - B_p[:, 1]
    d1_sq = ex1 * ex1 + ey1 * ey1
    on_t1 = d1_sq <= (float(inlier_thresh_m) ** 2)
    inl1_pool = max(int(inl1), int(np.unique(qi[on_t1]).size))

    excl_r2 = max(0.12, 1.5 * float(inlier_thresh_m)) ** 2
    alt = d1_sq > excl_r2
    thr2_inl = max(int(min_inl2), int(math.ceil(float(ratio2) * float(inl1_pool))))
    if int(alt.sum()) < thr2_inl:
        return False, 0
    return _eval_competing_se2_peak(
        A_p[alt], B_p[alt], qi[alt], tx1, ty1, dth1, inl1_pool,
        inlier_thresh_m=inlier_thresh_m, max_shift_m=max_shift_m,
        sep_m=sep_m, sep_deg=sep_deg, min_inl2=min_inl2, ratio2=ratio2, seed=seed,
    )


def se2_ransac_floor(p_live, p_kf, inlier_thresh_m=0.08, min_inliers=25, max_iters=280,
                     min_spread_m=0.12, min_cells=6, cell_m=0.15, max_shift_m=2.5,
                     check_second_peak=True, second_peak_sep_m=0.30, second_peak_sep_deg=15.0,
                     second_peak_min_inl=18, second_peak_ratio=0.50, seed=12345):
    """Exact 3-DoF metric SE(2) RANSAC on floor coordinates (ZERO scale freedom) + spatial spread
    + 2nd-peak / lattice-ambiguity rejection.

    Solves p_kf ~= R(dth) @ p_live + [tx, ty] where (tx, ty, dth) is the live camera pose in the
    keyframe's level-body floor frame. Rejects:
      - clustered tile-corner aliases via minor-axis spatial spread (>= min_spread_m) & occupied cells (>= min_cells)
      - periodic floor tile ambiguity when a distinct competing SE(2) pose T2 (>= 0.30 m or >= 15 deg from T1)
        achieves inl2 >= max(18, 0.50 * inl1) -> reason="lattice_ambiguous".
    """
    A = np.asarray(p_live, dtype=np.float64).reshape(-1, 2)
    B = np.asarray(p_kf, dtype=np.float64).reshape(-1, 2)
    m = int(A.shape[0])
    fail = {"ok": False, "reason": "inliers", "n_inliers": 0, "n_inliers_2nd": 0,
            "tx": 0.0, "ty": 0.0, "dth": 0.0,
            "med_err_m": float("inf"), "spread_m": 0.0, "cells": 0, "inlier_mask": None}
    if m < max(4, int(min_inliers)) or B.shape[0] != m:
        return fail
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        fail["reason"] = "non_finite"
        return fail

    thr2 = float(inlier_thresh_m) ** 2
    thr_len = max(0.06, float(inlier_thresh_m) * 1.25)
    rng = np.random.RandomState(int(seed))

    # Draw candidate 2-point minimal pairs in one vectorized batch
    n_draw = min(int(max_iters) * 3, max(400, m * (m - 1) // 2))
    idx0 = rng.randint(0, m, size=n_draw)
    idx1 = rng.randint(0, m, size=n_draw)
    diff_idx = idx0 != idx1
    idx0, idx1 = idx0[diff_idx], idx1[diff_idx]
    if idx0.size == 0:
        return fail

    da = A[idx1] - A[idx0]
    db = B[idx1] - B[idx0]
    la = np.hypot(da[:, 0], da[:, 1])
    lb = np.hypot(db[:, 0], db[:, 1])
    # Exact metric rigid length preservation pre-filter (rejects >90% outlier pairs in microseconds!)
    valid_pairs = (la >= 0.15) & (lb >= 0.15) & (np.abs(la - lb) <= thr_len)
    vp = np.nonzero(valid_pairs)[0]
    if vp.size == 0:
        return fail
    if vp.size > max_iters:
        vp = vp[:max_iters]

    # Vectorized batched evaluation (32 hypotheses at a time) -> ~6x faster than scalar Python loop
    i0_v = idx0[vp]
    i1_v = idx1[vp]
    da_v = da[vp]
    db_v = db[vp]
    dot_v = da_v[:, 0] * db_v[:, 0] + da_v[:, 1] * db_v[:, 1]
    crs_v = da_v[:, 0] * db_v[:, 1] - da_v[:, 1] * db_v[:, 0]
    dth_v = np.arctan2(crs_v, dot_v)
    c_v = np.cos(dth_v)
    s_v = np.sin(dth_v)
    ma_x = 0.5 * (A[i0_v, 0] + A[i1_v, 0])
    ma_y = 0.5 * (A[i0_v, 1] + A[i1_v, 1])
    mb_x = 0.5 * (B[i0_v, 0] + B[i1_v, 0])
    mb_y = 0.5 * (B[i0_v, 1] + B[i1_v, 1])
    tx_v = mb_x - (c_v * ma_x - s_v * ma_y)
    ty_v = mb_y - (s_v * ma_x + c_v * ma_y)
    ok_shift = (tx_v * tx_v + ty_v * ty_v) <= (max_shift_m * max_shift_m)
    if not np.any(ok_shift):
        return fail
    c_v = c_v[ok_shift]
    s_v = s_v[ok_shift]
    tx_v = tx_v[ok_shift]
    ty_v = ty_v[ok_shift]

    best_cnt = 0
    best_mask = None
    Ax = A[:, 0][None, :]
    Ay = A[:, 1][None, :]
    Bx = B[:, 0][None, :]
    By = B[:, 1][None, :]
    n_hyp = int(c_v.shape[0])
    early_stop = max(int(min_inliers) * 3, int(0.80 * m))

    for s0 in range(0, n_hyp, 32):
        s1 = min(n_hyp, s0 + 32)
        cb = c_v[s0:s1, None]
        sb = s_v[s0:s1, None]
        txb = tx_v[s0:s1, None]
        tyb = ty_v[s0:s1, None]
        ex = (cb * Ax - sb * Ay + txb) - Bx
        ey = (sb * Ax + cb * Ay + tyb) - By
        masks = (ex * ex + ey * ey) <= thr2
        cnts = masks.sum(axis=1)
        j_best = int(np.argmax(cnts))
        cnt = int(cnts[j_best])
        if cnt > best_cnt:
            best_cnt = cnt
            best_mask = masks[j_best]
            if best_cnt >= early_stop:
                break

    if best_mask is None or best_cnt < int(min_inliers):
        fail["n_inliers"] = best_cnt
        return fail

    # Exact closed-form 2D Kabsch / Procrustes refit on all RANSAC inliers
    Ai = A[best_mask]
    Bi = B[best_mask]
    ma = Ai.mean(axis=0)
    mb = Bi.mean(axis=0)
    Ac = Ai - ma
    Bc = Bi - mb
    cs_sum = float(np.sum(Ac[:, 0] * Bc[:, 0] + Ac[:, 1] * Bc[:, 1]))
    sn_sum = float(np.sum(Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0]))
    dth = math.atan2(sn_sum, cs_sum)
    c, s = math.cos(dth), math.sin(dth)
    tx = float(mb[0] - (c * ma[0] - s * ma[1]))
    ty = float(mb[1] - (s * ma[0] + c * ma[1]))

    # Re-evaluate inliers after refit
    ex = (c * A[:, 0] - s * A[:, 1] + tx) - B[:, 0]
    ey = (s * A[:, 0] + c * A[:, 1] + ty) - B[:, 1]
    err2 = ex * ex + ey * ey
    inl = err2 <= thr2
    n_inl = int(inl.sum())
    if n_inl < int(min_inliers) or math.hypot(tx, ty) > max_shift_m:
        fail["n_inliers"] = n_inl
        return fail

    # Anti-tile-alias geometric spatial spread check on inlier floor coordinates
    Pi = A[inl]
    Pc = Pi - Pi.mean(axis=0)
    cov2 = (Pc.T.dot(Pc)) / float(max(n_inl, 1))
    tr2 = float(cov2[0, 0] + cov2[1, 1])
    det2 = float(cov2[0, 0] * cov2[1, 1] - cov2[0, 1] * cov2[1, 0])
    disc = math.sqrt(max(0.0, tr2 * tr2 - 4.0 * det2))
    lam_min = max(0.0, 0.5 * (tr2 - disc))
    spread_m = math.sqrt(lam_min)
    gx = np.floor(Pi[:, 0] / float(cell_m)).astype(np.int32)
    gy = np.floor(Pi[:, 1] / float(cell_m)).astype(np.int32)
    n_cells = len(set(zip(gx.tolist(), gy.tolist())))
    med_err = float(np.median(np.sqrt(err2[inl])))

    ok_geom = (spread_m >= float(min_spread_m)) and (n_cells >= int(min_cells))
    if not ok_geom:
        return {
            "ok": False, "reason": "spread",
            "n_inliers": n_inl, "n_inliers_2nd": 0,
            "tx": tx, "ty": ty, "dth": _wrap_pi(dth),
            "med_err_m": med_err, "spread_m": spread_m, "cells": int(n_cells),
            "inlier_mask": inl,
        }

    # 2nd-Peak / Lattice-Ambiguity Rejection on non-inliers of T1
    inl2 = 0
    if check_second_peak:
        rem = ~inl
        is_amb, inl2 = _eval_competing_se2_peak(
            A[rem], B[rem], None, tx, ty, dth, n_inl,
            inlier_thresh_m=inlier_thresh_m, max_shift_m=max_shift_m,
            sep_m=second_peak_sep_m, sep_deg=second_peak_sep_deg,
            min_inl2=second_peak_min_inl, ratio2=second_peak_ratio,
            seed=int(seed) + 7919,
        )
        if is_amb:
            return {
                "ok": False, "reason": "lattice_ambiguous",
                "n_inliers": n_inl, "n_inliers_2nd": int(inl2),
                "tx": tx, "ty": ty, "dth": _wrap_pi(dth),
                "med_err_m": med_err, "spread_m": spread_m, "cells": int(n_cells),
                "inlier_mask": inl,
            }

    return {
        "ok": True,
        "reason": "ok",
        "n_inliers": n_inl,
        "n_inliers_2nd": int(inl2),
        "tx": tx,
        "ty": ty,
        "dth": _wrap_pi(dth),
        "med_err_m": med_err,
        "spread_m": spread_m,
        "cells": int(n_cells),
        "inlier_mask": inl,
    }


class BellyBreadcrumbRelocalizer(object):
    """Tile-alias-proof downward fisheye floor breadcrumb relocalizer (XFeat 256x320).

    Records outbound floor keyframes every ~0.8 m (capped <= 120 KFs, < 10 MB RAM, pinning the first
    `pin_home=8` home/takeoff breadcrumbs and spatially thinning dense interior KFs) and verifies
    return matches via:
      (i)   EKF spatial prior radius <= 1.5 m (or <= 2.5 m when prior_std_m > 0.6 m),
      (ii)  Lowe 2nd-NN distinctiveness ratio test (cos1 - cos2 >= 0.012, configurable) + Metric equidistant-ray
            3-DoF SE(2) RANSAC (<= 0.08 m, >= 25 inliers, spatial spread) + 2nd-Peak / Lattice-Ambiguity
            rejection (rejects periodic tile grids with competing pose inl2 >= max(18, 0.50 * inl1)),
      (iii) 3-frame Sequential PCM / EKF-motion consensus (<= 0.20 m XY, <= 5.0 deg yaw,
            spanning >= 0.4 s or >= 0.25 m EKF motion).
    """

    def __init__(
        self,
        runner,
        calib_path=None,
        use_body_frame=True,
        kf_dist_m=0.80,
        kf_yaw_deg=35.0,
        max_kfs=120,
        pin_home=8,
        max_kp=512,
        thresh=0.05,
        min_cos=0.76,
        ratio_margin=0.012,
        check_lattice=True,
        prior_radius_m=1.5,
        prior_radius_wide_m=2.5,
        inlier_thresh_m=0.08,
        min_inliers=25,
        min_spread_m=0.12,
        min_cells=6,
        top_k=3,
        pcm_min_n=3,
        pcm_pos_tol_m=0.20,
        pcm_yaw_tol_deg=5.0,
        pcm_window_s=8.0,
        pcm_min_span_s=0.40,
        pcm_min_motion_m=0.25,
        max_tilt_deg=35.0,
        mask_legs=True,
    ):
        self.runner = runner
        self.use_body_frame = bool(use_body_frame)
        self.k_lens = 1.3297131164201892
        self.Q = np.array([[0.0033653, -0.9999943],     # belly_calib.json of 2026-12-24
                           [0.9999943, 0.0033653]], dtype=np.float64)
        if calib_path is None:
            default_cal = os.path.join(os.path.dirname(os.path.abspath(__file__)), "belly_calib.json")
            if os.path.isfile(default_cal):
                calib_path = default_cal
        if calib_path and os.path.isfile(calib_path):
            with open(calib_path, "r") as fh:
                cal = json.load(fh)
            self.k_lens = float(cal.get("k", self.k_lens))
            if "Q" in cal:
                self.Q = np.asarray(cal["Q"], dtype=np.float64).reshape(2, 2)

        self.kf_dist_m = max(0.10, float(kf_dist_m))
        self.kf_yaw_rad = math.radians(max(5.0, float(kf_yaw_deg)))
        self.max_kfs = max(4, int(max_kfs))
        self.pin_home = max(0, min(int(pin_home), self.max_kfs - 2))
        self.max_kp = int(max_kp)
        self.thresh = float(thresh)
        self.min_cos = float(min_cos)
        self.ratio_margin = max(0.0, float(ratio_margin))
        self.check_lattice = bool(check_lattice)
        self.prior_radius_m = float(prior_radius_m)
        self.prior_radius_wide_m = max(self.prior_radius_m, float(prior_radius_wide_m))
        self.inlier_thresh_m = float(inlier_thresh_m)
        self.min_inliers = int(min_inliers)
        self.min_spread_m = float(min_spread_m)
        self.min_cells = int(min_cells)
        self.top_k = max(1, int(top_k))
        self.pcm_min_n = max(2, int(pcm_min_n))
        self.pcm_pos_tol_m = float(pcm_pos_tol_m)
        self.pcm_yaw_tol_rad = math.radians(float(pcm_yaw_tol_deg))
        self.pcm_window_s = float(pcm_window_s)
        self.pcm_min_span_s = float(pcm_min_span_s)
        self.pcm_min_motion_m = float(pcm_min_motion_m)
        self.max_tilt_rad = math.radians(max(5.0, float(max_tilt_deg)))
        self.mask_legs = bool(mask_legs)
        self._mask_cache = {}
        self.reset()

    def reset(self):
        self.kfs = []          # capped list of dicts (<= max_kfs)
        self._gem_mat = None
        self._next_kf_id = 0
        self._pcm_buf = collections.deque(maxlen=16)

    def clear_pcm(self):
        self._pcm_buf.clear()

    def __len__(self):
        return len(self.kfs)

    def memory_bytes(self):
        tot = 0
        for kf in self.kfs:
            tot += kf["desc_f16"].nbytes + kf["floor_xy"].nbytes + kf["gem"].nbytes + 64
        return int(tot)

    def _get_mask(self, w, h):
        key = (int(w), int(h))
        m = self._mask_cache.get(key)
        if m is None:
            m = belly_leg_mask(w, h)
            self._mask_cache[key] = m
        return m

    def _extract_floor_features(self, img, hagl, roll=0.0, pitch=0.0):
        """Extract XFeat keypoints, mask landing gear, and project onto metric floor plane."""
        oh, ow = int(img.shape[0]), int(img.shape[1])
        kp, _sc, desc, gem = self.runner.extract(img, max_kp=self.max_kp, thresh=self.thresh)
        if kp.shape[0] == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), gem
        if self.mask_legs:
            ml = self._get_mask(ow, oh)
            xi = np.clip(np.rint(kp[:, 0]).astype(np.int32), 0, ow - 1)
            yi = np.clip(np.rint(kp[:, 1]).astype(np.int32), 0, oh - 1)
            keep_m = ml[yi, xi] > 0
            kp = kp[keep_m]
            desc = desc[keep_m]
        if kp.shape[0] == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), gem
        floor_xy, ok = pixels_to_floor_metric(
            kp, ow, oh, hagl, roll=roll, pitch=pitch,
            k_lens=self.k_lens, Q=self.Q, use_body_frame=self.use_body_frame,
        )
        return floor_xy[ok], desc[ok], gem

    def should_record(self, pose_xy_yaw):
        if not self.kfs:
            return True
        px, py, pyaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
        last = self.kfs[-1]["pose"]
        dm = math.hypot(px - last[0], py - last[1])
        da = abs(_wrap_pi(pyaw - last[2]))
        return (dm >= self.kf_dist_m) or (da >= self.kf_yaw_rad)

    def _thin_keyframes(self):
        """Spatial-density thinning: pin first `pin_home` home breadcrumbs & evict interior KF closest to neighbor."""
        while len(self.kfs) > self.max_kfs:
            n = len(self.kfs)
            pin_n = min(self.pin_home, max(0, n - 2))
            if pin_n >= n - 1:
                self.kfs.pop(0)
                continue
            coords = np.array([[kf["pose"][0], kf["pose"][1]] for kf in self.kfs], dtype=np.float64)
            diff = coords[:, None, :] - coords[None, :, :]
            dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
            np.fill_diagonal(dmat, np.inf)
            nn_dist = dmat.min(axis=1)
            # Evict the interior unpinned keyframe [pin_n .. n-2] closest to its nearest neighbor
            # (protects home/takeoff breadcrumbs [0 .. pin_n-1] and the newest breadcrumb [n-1])
            evict_idx = pin_n + int(np.argmin(nn_dist[pin_n:n - 1]))
            self.kfs.pop(evict_idx)

    def record_keyframe(self, t, img, pose_xy_yaw, hagl, roll=0.0, pitch=0.0, force=False):
        """Record an outbound belly floor breadcrumb keyframe (capped <= max_kfs via spatial thinning)."""
        if not _validate_image(img) or pose_xy_yaw is None:
            return False, -1
        try:
            t_f = float(t)
            px, py, pyaw_raw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
            hagl_f = float(hagl)
            roll_f = float(roll)
            pitch_f = float(pitch)
        except (TypeError, ValueError, IndexError):
            return False, -1
        if not (math.isfinite(t_f) and math.isfinite(px) and math.isfinite(py)
                and math.isfinite(pyaw_raw) and abs(px) <= 1e4 and abs(py) <= 1e4
                and math.isfinite(hagl_f) and 0.30 <= hagl_f <= 15.0
                and math.isfinite(roll_f) and math.isfinite(pitch_f)
                and math.hypot(roll_f, pitch_f) <= self.max_tilt_rad):
            return False, -1
        pyaw = _wrap_pi(pyaw_raw)
        if not force and not self.should_record((px, py, pyaw)):
            return False, -1
        floor_xy, desc, gem = self._extract_floor_features(img, hagl_f, roll=roll_f, pitch=pitch_f)
        if floor_xy.shape[0] < self.min_inliers:
            return False, -1
        kf_id = self._next_kf_id
        self._next_kf_id += 1
        kf = {
            "id": kf_id,
            "t": t_f,
            "pose": (px, py, pyaw),
            "hagl": hagl_f,
            "floor_xy": floor_xy.astype(np.float32),
            "desc_f16": desc.astype(np.float16),
            "gem": gem.astype(np.float32),
        }
        self.kfs.append(kf)
        if len(self.kfs) > self.max_kfs:
            self._thin_keyframes()
        self._gem_mat = None
        return True, kf_id

    def _ensure_gem_mat(self):
        if self._gem_mat is None and self.kfs:
            self._gem_mat = np.stack([k["gem"] for k in self.kfs], axis=0).astype(np.float32)
        return self._gem_mat

    def _eval_pcm_consensus(self, t_now, ekf_pose_now):
        """Gate (iii): require >= pcm_min_n mutually consistent matches over >= 0.4 s or >= 0.25 m."""
        while self._pcm_buf and (t_now - self._pcm_buf[0]["t"]) > self.pcm_window_s:
            self._pcm_buf.popleft()
        items = [it for it in self._pcm_buf if 0.0 <= (t_now - it["t"]) <= self.pcm_window_s]
        m = len(items)
        if m < self.pcm_min_n:
            return None
        # Evaluate each candidate transform T_map_ekf at the CURRENT EKF pose so origin lever arms never distort tol
        preds = [_se2_compose(it["T_me"], ekf_pose_now) for it in items]
        adj = [[False] * m for _ in range(m)]
        for i in range(m):
            adj[i][i] = True
            for j in range(i + 1, m):
                dxy = math.hypot(preds[j][0] - preds[i][0], preds[j][1] - preds[i][1])
                da = abs(_wrap_pi(preds[j][2] - preds[i][2]))
                if dxy <= self.pcm_pos_tol_m and da <= self.pcm_yaw_tol_rad:
                    adj[i][j] = adj[j][i] = True
        best = []
        for i in range(m):
            nbrs = [j for j in range(m) if j != i and adj[i][j]]
            nbrs.sort(key=lambda j: -sum(1 for k in range(m) if adj[j][k]))
            cl = [i]
            for j in nbrs:
                if all(adj[j][u] for u in cl):
                    cl.append(j)
            if len(cl) > len(best):
                best = cl
        if len(best) < self.pcm_min_n:
            return None
        cl_items = [items[j] for j in best]
        # Require non-trivial temporal or spatial span across the consistent clique
        ts = [it["t"] for it in cl_items]
        span_t = max(ts) - min(ts)
        xs_e = [it["ekf"][0] for it in cl_items]
        ys_e = [it["ekf"][1] for it in cl_items]
        span_m = max(
            math.hypot(xs_e[i] - xs_e[j], ys_e[i] - ys_e[j])
            for i in range(len(cl_items)) for j in range(i + 1, len(cl_items))
        )
        if span_t < self.pcm_min_span_s and span_m < self.pcm_min_motion_m:
            return None
        # Also require the newest frame itself to belong to the winning consistent clique
        if (m - 1) not in best:
            return None
        cl_preds = [preds[j] for j in best]
        x_med = float(np.median([p[0] for p in cl_preds]))
        y_med = float(np.median([p[1] for p in cl_preds]))
        yaw_med = _circular_median([p[2] for p in cl_preds])
        return {
            "x": x_med,
            "y": y_med,
            "yaw": yaw_med,
            "pcm_count": len(best),
            "span_t": span_t,
            "span_m": span_m,
        }

    def query(self, t, img, ekf_pose=None, hagl=1.2, roll=0.0, pitch=0.0,
              prior_std_m=0.35, min_revisit_s=0.0, single_frame_mode=False):
        """Query live belly frame against recorded outbound breadcrumbs with anti-tile-alias gates.

        Args:
          t: timestamp (s)
          img: grayscale or BGR belly image
          ekf_pose: (x, y, yaw) EKF prior pose in breadcrumb frame, or None for kidnapped search
          hagl: ToF rangefinder height above floor (m)
          roll, pitch: attitude (rad) for gravity leveling
          prior_std_m: EKF prior XY uncertainty (m); > 0.6 m expands search radius 1.5 -> 2.5 m
          min_revisit_s: exclude keyframes closer in time than this (for offline self-revisit tests)
          single_frame_mode: if True, bypass Gate (iii) 3-frame PCM (for baseline ablation comparison)
        """
        t0 = time.perf_counter()
        empty = {
            "ok": False, "raw_match_ok": False, "pcm_locked": False, "reason": "",
            "x": float("nan"), "y": float("nan"), "yaw": float("nan"),
            "raw_x": float("nan"), "raw_y": float("nan"), "raw_yaw": float("nan"),
            "std_xy": float("nan"), "std_yaw": float("nan"),
            "n_inliers": 0, "n_inliers_2nd": 0, "pcm_count": 0, "kf_id": -1, "vpr_sim": 0.0,
            "spread_m": 0.0, "cells": 0, "ext_ms": 0.0, "total_ms": 0.0,
            "source": "xfeat_belly",
        }
        if not self.kfs or not _validate_image(img):
            empty["reason"] = "empty_or_invalid_image"
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty
        try:
            t_f = float(t)
            hagl_f = float(hagl)
            roll_f = float(roll)
            pitch_f = float(pitch)
            pstd_f = float(prior_std_m)
            min_rev_f = float(min_revisit_s)
        except (TypeError, ValueError):
            empty["reason"] = "invalid_inputs"
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty
        if not (math.isfinite(t_f) and math.isfinite(hagl_f) and 0.30 <= hagl_f <= 15.0
                and math.isfinite(roll_f) and math.isfinite(pitch_f)
                and math.hypot(roll_f, pitch_f) <= self.max_tilt_rad
                and math.isfinite(pstd_f) and pstd_f >= 0.0
                and math.isfinite(min_rev_f) and min_rev_f >= 0.0):
            empty["reason"] = "invalid_inputs"
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty

        use_prior = (ekf_pose is not None)
        ekf_p = None
        if use_prior:
            try:
                ex, ey, eyaw_raw = float(ekf_pose[0]), float(ekf_pose[1]), float(ekf_pose[2])
            except (TypeError, ValueError, IndexError):
                empty["reason"] = "invalid_prior"
                empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
                return empty
            if not (math.isfinite(ex) and math.isfinite(ey) and math.isfinite(eyaw_raw)
                    and abs(ex) <= 1e4 and abs(ey) <= 1e4):
                empty["reason"] = "invalid_prior"
                empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
                return empty
            ekf_p = (ex, ey, _wrap_pi(eyaw_raw))

        floor_xy, desc, gem = self._extract_floor_features(img, hagl_f, roll=roll_f, pitch=pitch_f)
        ext_ms = (time.perf_counter() - t0) * 1e3
        empty["ext_ms"] = round(ext_ms, 2)
        if floor_xy.shape[0] < self.min_inliers:
            empty["reason"] = "few_kp"
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty

        G = self._ensure_gem_mat()
        sims = G.dot(gem).astype(np.float64)

        # Gate (i): EKF spatial prior radius <= 1.5 m (expanded <= 2.5 m when prior_std_m > 0.6 m)
        r_prior = self.prior_radius_wide_m if pstd_f > 0.60 else self.prior_radius_m
        yaw_prior_max = math.radians(40.0 if pstd_f > 0.60 else 25.0)
        cand_idx = []
        if use_prior:
            scored = []
            for i, kf in enumerate(self.kfs):
                if min_rev_f > 0.0 and abs(t_f - kf["t"]) < min_rev_f:
                    continue
                dp = math.hypot(kf["pose"][0] - ekf_p[0], kf["pose"][1] - ekf_p[1])
                if dp <= r_prior:
                    scored.append((float(sims[i]) - 0.08 * dp, i))
            scored.sort(reverse=True)
            cand_idx = [c[1] for c in scored[:self.top_k]]
        else:
            order = np.argsort(-sims)
            for i in order:
                if min_rev_f > 0.0 and abs(t_f - self.kfs[int(i)]["t"]) < min_rev_f:
                    continue
                cand_idx.append(int(i))
                if len(cand_idx) >= self.top_k:
                    break

        if not cand_idx:
            empty["reason"] = "no_cands"
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty

        # Gate (ii): Lowe 2nd-NN distinctiveness + Metric 3-DoF SE(2) RANSAC + 2nd-Peak Lattice Rejection
        max_shift = max(1.6, min(3.0, 2.2 * hagl_f))
        best = None
        saw_lattice_amb = False
        best_inl2_seen = 0
        for ci in cand_idx:
            kf = self.kfs[ci]
            dm = kf["desc_f16"].astype(np.float32)
            i0, i1, _cs, S_mat = mnn_match(
                desc, dm, min_cos=self.min_cos, ratio_margin=self.ratio_margin, return_sim=True,
            )
            if i0.size < self.min_inliers:
                continue
            r_se2 = se2_ransac_floor(
                floor_xy[i0], kf["floor_xy"][i1],
                inlier_thresh_m=self.inlier_thresh_m,
                min_inliers=self.min_inliers,
                min_spread_m=self.min_spread_m,
                min_cells=self.min_cells,
                max_shift_m=max_shift,
                check_second_peak=self.check_lattice,
                seed=10007 + ci,
            )
            if not r_se2["ok"]:
                if r_se2.get("reason") == "lattice_ambiguous":
                    saw_lattice_amb = True
                    best_inl2_seen = max(best_inl2_seen, int(r_se2.get("n_inliers_2nd", 0)))
                continue
            if self.check_lattice:
                is_amb, inl2_m = _check_lattice_ambiguity(
                    S_mat, floor_xy, kf["floor_xy"],
                    r_se2["tx"], r_se2["ty"], r_se2["dth"], r_se2["n_inliers"],
                    inlier_thresh_m=self.inlier_thresh_m,
                    min_cos_alt=self.min_cos,
                    max_shift_m=max_shift,
                    top_k_alt=8,
                    seed=20011 + ci,
                )
                if is_amb:
                    saw_lattice_amb = True
                    best_inl2_seen = max(best_inl2_seen, int(inl2_m))
                    continue
            # Compose implied world pose: world_live = kf_pose (+) rel_live_in_kf
            w_pose = _se2_compose(kf["pose"], (r_se2["tx"], r_se2["ty"], r_se2["dth"]))
            if use_prior:
                # Reject match contradicting EKF spatial or heading prior (kills 90/180 deg tile aliases)
                if math.hypot(w_pose[0] - ekf_p[0], w_pose[1] - ekf_p[1]) > (r_prior + 0.50):
                    continue
                if abs(_wrap_pi(w_pose[2] - ekf_p[2])) > yaw_prior_max:
                    continue
            score = float(r_se2["n_inliers"]) * (0.5 + max(0.0, float(sims[ci]))) / (1.0 + 4.0 * r_se2["med_err_m"])
            if best is None or score > best[0]:
                best = (score, ci, kf["id"], float(sims[ci]), r_se2, w_pose)

        if best is None:
            empty["reason"] = "lattice_ambiguous" if saw_lattice_amb else "no_match"
            empty["n_inliers_2nd"] = int(best_inl2_seen)
            empty["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return empty

        _, _ci, kf_id, best_sim, r_se2, w_pose = best
        n_inl = int(r_se2["n_inliers"])
        sc = math.sqrt(60.0 / float(max(n_inl, 15)))
        std_xy = max(0.08, min(0.40, 0.12 * sc))
        std_yaw = max(math.radians(1.5), min(math.radians(8.0), math.radians(2.5) * sc))

        out = {
            "ok": False,
            "raw_match_ok": True,
            "pcm_locked": False,
            "reason": "pcm_wait",
            "x": w_pose[0],
            "y": w_pose[1],
            "yaw": w_pose[2],
            "raw_x": w_pose[0],
            "raw_y": w_pose[1],
            "raw_yaw": w_pose[2],
            "std_xy": std_xy,
            "std_yaw": std_yaw,
            "n_inliers": n_inl,
            "n_inliers_2nd": int(r_se2.get("n_inliers_2nd", 0)),
            "pcm_count": 1,
            "kf_id": int(kf_id),
            "vpr_sim": round(best_sim, 4),
            "spread_m": round(float(r_se2["spread_m"]), 3),
            "cells": int(r_se2["cells"]),
            "ext_ms": round(ext_ms, 2),
            "total_ms": 0.0,
            "source": "xfeat_belly",
        }

        if single_frame_mode or ekf_p is None:
            out["ok"] = True
            out["reason"] = "ok"
            out["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            return out

        # Gate (iii): 3-Frame Sequential PCM / EKF-Motion Consensus
        T_me = _se2_between(ekf_p, w_pose)
        self._pcm_buf.append({
            "t": t_f, "ekf": ekf_p, "T_me": T_me, "world": w_pose, "n_inliers": n_inl, "kf_id": kf_id,
        })
        pcm = self._eval_pcm_consensus(t_f, ekf_p)
        if pcm is not None:
            out["ok"] = True
            out["pcm_locked"] = True
            out["reason"] = "ok"
            out["x"] = pcm["x"]
            out["y"] = pcm["y"]
            out["yaw"] = pcm["yaw"]
            out["pcm_count"] = int(pcm["pcm_count"])
        out["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="XFeat dual-camera visual relocalizer smoke & timing check.")
    ap.add_argument("--onnx", required=True, help="Path to xfeat_*_opset13.onnx or .engine")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args(argv)
    runner = XFeatOnnxRunner(a.onnx)
    rng = np.random.RandomState(0)
    img = rng.randint(0, 255, size=(runner.h, runner.w), dtype=np.uint8)
    # Warmup
    runner.extract(img, max_kp=512)
    lats = []
    for _ in range(max(1, int(a.iters))):
        t0 = time.perf_counter()
        kp, _sc, desc, gem = runner.extract(img, max_kp=512)
        lats.append((time.perf_counter() - t0) * 1e3)
    print("XFeatOnnxRunner(%s, %dx%d, backend=%s): kp=%d desc=%s gem=%s med=%.2f ms" % (
        os.path.basename(a.onnx), runner.h, runner.w, runner.backend,
        int(kp.shape[0]), desc.shape, gem.shape, float(np.median(lats))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
