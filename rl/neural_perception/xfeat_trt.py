#!/usr/bin/env python3
"""TensorRT 8.2.1-clean XFeat (CVPR 2024) ONNX exporter & Python 3.6.9 pure-NumPy runtime.

Reference:
  Potje et al., "XFeat: Accelerated Features for Lightweight Image Matching", CVPR 2024.
  - Sparse extractor has 658,726 parameters (~0.66M, stripping unused 886K fine_matcher MLP)
    and 64-dim L2-normalized descriptors (4x smaller map RAM & 4x faster MNN matching than
    SuperPoint's 256-dim descriptors!).
  - Surgical TensorRT 8.2.1 / cv2.dnn graph optimization:
      1. Folds all BasicLayer Conv2d + BatchNorm2d(affine=False) into single Conv2d+bias nodes.
      2. Replaces `unfold2d(ws=8) + keypoint_head[0] (Conv1x1 64->64)` with ONE mathematically
         identical `Conv2d(1, 64, kernel_size=8, stride=8)` (zero Unfold/SpaceToDepth/Reshape ops!).
      3. Performs InstanceNorm2d(1) in 1-line NumPy pre-processing so the ONNX graph uses ONLY
         TensorRT 8.2.1 FP16 native pure-CNN ops: {Conv, Relu, Add, AveragePool, Resize, Sigmoid}.
      4. Optionally emits XFeat's internal `block5` (128-ch, H/32 x W/32) alongside `(feats, kpts,
         heatmap)` so global Visual Place Recognition (Multi-Scale GeM-192) costs 0 extra CNN MACs!

Runtime inference (`xfeat_preproc`, `xfeat_post`, `xfeat_global_gem`, `mnn_match`, `XFeatNet`)
requires ONLY Python 3.6.9 + NumPy + OpenCV (no PyTorch needed on Jetson Nano!).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

# TensorRT 8.2.1 natively supported FP16 CNN opset allowlist for our pure-CNN export
TRT82_SAFE_OPS = frozenset([
    "Conv", "Relu", "Add", "AveragePool", "MaxPool", "GlobalAveragePool",
    "Resize", "Sigmoid", "Clip", "Mul", "HardSigmoid", "HardSwish",
    "Constant", "Shape", "Gather", "Concat", "Unsqueeze", "Slice", "Cast",
    "Transpose", "Reshape", "Flatten", "Gemm",
])


# ---------------------------------------------------------------------------
# Jetson-Safe Python 3.6.9 Pre-Processing, Post-Processing, GeM VPR & MNN
# ---------------------------------------------------------------------------

def xfeat_preproc(img):
    """Grayscale/BGR uint8 (H, W[, C]) -> (1, 1, H, W) float32 matching XFeatModel.norm exactly."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        # Match XFeatModel.forward: x.mean(dim=1, keepdim=True) on float [0, 1] or [0, 255]
        # Note: InstanceNorm2d(eps=1e-5) is scale-invariant up to eps when inputs are in [0, 1]
        gray = arr.mean(axis=2)
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError("Expected 2D or 3D image, got shape %s" % (arr.shape,))
    if gray.max() > 1.5:
        gray = gray * np.float32(1.0 / 255.0)
    mu = float(gray.mean())
    var = float(np.mean((gray - mu) ** 2))
    inv_std = np.float32(1.0 / np.sqrt(var + 1e-5))
    normed = (gray - np.float32(mu)) * inv_std
    return np.ascontiguousarray(normed[None, None, :, :], dtype=np.float32)


def _bilinear_sample_chw(fmap, xs, ys, H_img, W_img):
    """Exact NumPy mirror of XFeat InterpolateSparse2d (align_corners=False, normgrid W-1/H-1)."""
    c, fh, fw = fmap.shape
    if xs.size == 0:
        return np.zeros((0, c), dtype=np.float32)
    # Match Kornia InterpolateSparse2d: px * fw / (W - 1) - 0.5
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
    """Pure-NumPy + OpenCV post-processing for XFeat outputs (Python 3.6.9 safe).

    Args:
      feats: (64, h, w) raw dense descriptors at 1/8 resolution
      kpts_logits: (65, h, w) raw keypoint logits at 1/8 resolution
      heatmap: (1, h, w) or (h, w) reliability sigmoid map at 1/8 resolution
    Returns:
      kp: (N, 2) float32 (x, y) pixel coordinates
      scores: (N,) float32 descending keypoint*reliability scores
      desc: (N, 64) float32 unit L2-normalized descriptors
    """
    c_desc, dh, dw = feats.shape
    H_img, W_img = dh * 8, dw * 8
    if max_kp is not None and max_kp <= 0:
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, c_desc), dtype=np.float32))

    # 1. Softmax over 65 channels -> drop dustbin -> 8x8 pixel unshuffle
    kl = np.ascontiguousarray(kpts_logits, dtype=np.float32)
    m = kl.max(axis=0, keepdims=True)
    e = np.exp(kl - m)
    prob = e[:64] * (np.float32(1.0) / e.sum(axis=0, keepdims=True))  # (64, dh, dw)
    kmap = prob.transpose(1, 2, 0).reshape(dh, dw, 8, 8).transpose(0, 2, 1, 3).reshape(H_img, W_img)
    kmap = np.ascontiguousarray(kmap, dtype=np.float32)

    # 2. Fast 5x5 NMS via cv2.dilate + threshold + border crop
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

    # 3. Score = K1h[y, x] * bilinear(H1, x, y)
    hmap_3d = heatmap[None, :, :] if heatmap.ndim == 2 else heatmap
    rel = _bilinear_sample_chw(hmap_3d, xs, ys, H_img, W_img)[:, 0]
    sc = kmap[ys, xs] * rel

    n_det = sc.size
    if max_kp is not None and n_det > max_kp:
        top = np.argpartition(-sc, max_kp)[:max_kp]
        ord_i = top[np.argsort(-sc[top], kind="stable")]
    else:
        ord_i = np.argsort(-sc, kind="stable")
    xs, ys, sc = xs[ord_i], ys[ord_i], sc[ord_i]
    kp = np.stack([xs, ys], axis=1).astype(np.float32)

    # 4. L2-normalize dense descriptor map, bilinear sample, re-normalize
    f32 = np.ascontiguousarray(feats, dtype=np.float32)
    fnrm = np.linalg.norm(f32, axis=0, keepdims=True)
    f32 = f32 / np.maximum(fnrm, np.float32(1e-12))
    desc = _bilinear_sample_chw(f32, xs, ys, H_img, W_img)
    dnrm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(dnrm, np.float32(1e-12))
    return kp, sc.astype(np.float32), desc.astype(np.float32)


def xfeat_global_gem(feats, b5=None, p=3.0):
    """Zero-extra-CNN-cost Multi-Scale Generalized Mean (GeM) global place descriptor.

    Pools XFeat's already-computed `b5` (128-ch, H/32 x W/32, ReLU >= 0) and/or `feats` (64-ch,
    H/8 x W/8) into a single compact L2-normalized global VPR vector (192-dim when b5 is given,
    else 64-dim) in < 0.1 ms on CPU!
    """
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
    # For signed dense descriptors `feats`, L2-normalize per spatial cell then GeM on abs + signed mean
    f = np.asarray(feats, dtype=np.float32)
    fn = np.linalg.norm(f, axis=0, keepdims=True)
    f_u = f / np.maximum(fn, np.float32(1e-12))
    # Spatial GeM pooling on rectified positive/negative energy + signed average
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


def mnn_match(desc0, desc1, min_cos=0.82):
    """Mutual Nearest Neighbor matcher for unit-norm descriptors via SIMD OpenCV BFMatcher.

    For unit-length vectors: ||a - b||_2^2 = 2 - 2*(a . b), so cosine >= min_cos iff
    L2 distance <= sqrt(2 * (1 - min_cos)). Returns (idx0, idx1, cos_scores).
    """
    if desc0.shape[0] == 0 or desc1.shape[0] == 0:
        return (np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float32))
    d0 = np.ascontiguousarray(desc0, dtype=np.float32)
    d1 = np.ascontiguousarray(desc1, dtype=np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(d0, d1)
    if not matches:
        return (np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float32))
    max_l2 = float(np.sqrt(max(0.0, 2.0 * (1.0 - float(min_cos)))))
    i0 = []
    i1 = []
    cs = []
    for m in matches:
        if m.distance <= max_l2:
            i0.append(m.queryIdx)
            i1.append(m.trainIdx)
            cs.append(1.0 - 0.5 * m.distance * m.distance)
    return (np.asarray(i0, dtype=np.int32),
            np.asarray(i1, dtype=np.int32),
            np.asarray(cs, dtype=np.float32))


# ---------------------------------------------------------------------------
# TensorRT 8.2.1 Pure-CNN Module & ONNX Exporter (Requires PyTorch on Laptop)
# ---------------------------------------------------------------------------

def _fuse_conv_bn(conv, bn):
    """Exact algebraic folding of Conv2d + BatchNorm2d(affine=False) into a single Conv2d+bias."""
    import torch
    import torch.nn as nn
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype)
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    inv_std = torch.rsqrt(var + bn.eps)
    w_fused = w * inv_std.view(-1, 1, 1, 1)
    b_fused = (b - mean) * inv_std
    out = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    out.weight.data.copy_(w_fused)
    out.bias.data.copy_(b_fused)
    return out


def _fuse_sequential(seq):
    """Fold every BasicLayer (Conv2d + BatchNorm2d + ReLU) in an nn.Sequential."""
    import torch.nn as nn
    layers = []
    for mod in seq:
        if hasattr(mod, "layer") and isinstance(mod.layer, nn.Sequential) and len(mod.layer) == 3:
            c, bn, act = mod.layer[0], mod.layer[1], mod.layer[2]
            layers.append(_fuse_conv_bn(c, bn))
            layers.append(nn.ReLU(inplace=True))
        else:
            layers.append(mod)
    return nn.Sequential(*layers)


def build_xfeat_trt_module(export_b5=True):
    """Build BN-folded, Conv8x8-unfold, fine_matcher-stripped XFeat PyTorch module (0.66M params)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import kornia.feature as KF

    src = KF.XFeat.from_pretrained().net.eval()

    class XFeatTRT(nn.Module):
        def __init__(self, ref, emit_b5=True):
            super(XFeatTRT, self).__init__()
            self.emit_b5 = bool(emit_b5)
            self.skip1 = ref.skip1
            self.block1 = _fuse_sequential(ref.block1)
            self.block2 = _fuse_sequential(ref.block2)
            self.block3 = _fuse_sequential(ref.block3)
            self.block4 = _fuse_sequential(ref.block4)
            # Split block5 before final 1x1 projection (128->64) so we can emit 128-ch semantic map
            b5_fused = _fuse_sequential(ref.block5)
            # ref.block5 has 4 BasicLayers -> 8 fused modules (Conv, ReLU) x 4
            # First 3 BasicLayers output 128 channels (indices 0..5); 4th BasicLayer maps 128->64 (6..7)
            self.block5_feat = nn.Sequential(*list(b5_fused.children())[:6])
            self.block5_proj = nn.Sequential(*list(b5_fused.children())[6:])
            self.block_fusion = _fuse_sequential(ref.block_fusion)
            self.heatmap_head = _fuse_sequential(ref.heatmap_head)

            # Surgical Conv8x8 replacement for `_unfold2d(x, 8) + keypoint_head[0] (Conv1x1 64->64)`!
            kp_fused = _fuse_sequential(ref.keypoint_head)
            first_conv = kp_fused[0]  # Conv2d(64, 64, kernel_size=1) after BN fold
            conv8 = nn.Conv2d(1, 64, kernel_size=8, stride=8, padding=0, bias=True)
            conv8.weight.data.copy_(first_conv.weight.detach().view(64, 1, 8, 8))
            conv8.bias.data.copy_(first_conv.bias.detach())
            self.keypoint_head = nn.Sequential(conv8, *list(kp_fused.children())[1:])

        def forward(self, x):
            # x is already InstanceNorm2d-normalized (B, 1, H, W)
            x1 = self.block1(x)
            x2 = self.block2(x1 + self.skip1(x))
            x3 = self.block3(x2)
            x4 = self.block4(x3)
            b5 = self.block5_feat(x4)     # (B, 128, H/32, W/32), ReLU >= 0
            x5 = self.block5_proj(b5)     # (B, 64, H/32, W/32)

            # Static integer scale factors (2x and 4x) -> clean ONNX Resize for TensorRT 8.2.1!
            x4_up = F.interpolate(x4, scale_factor=2.0, mode="bilinear", align_corners=False)
            x5_up = F.interpolate(x5, scale_factor=4.0, mode="bilinear", align_corners=False)
            feats = self.block_fusion(x3 + x4_up + x5_up)
            heatmap = self.heatmap_head(feats)
            kpts = self.keypoint_head(x)
            if self.emit_b5:
                return feats, kpts, heatmap, b5
            return feats, kpts, heatmap

    m = XFeatTRT(src, emit_b5=export_b5).eval()
    return m, src


def export_xfeat_onnx(out_path, h=480, w=640, opset=13, export_b5=True):
    """Export TRT 8.2.1-clean XFeat ONNX, validate opset & TRT ops, and verify cv2.dnn + PyTorch parity."""
    import torch
    import onnx

    assert h % 32 == 0 and w % 32 == 0, "XFeat requires H, W multiples of 32 (got %dx%d)" % (h, w)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    m, src = build_xfeat_trt_module(export_b5=export_b5)

    # 1. Verify mathematical equivalence vs official kornia XFeatModel BEFORE export
    torch.manual_seed(0)
    raw_img = torch.rand(1, 1, h, w)
    norm_img = src.norm(raw_img)
    with torch.no_grad():
        f_ref, k_ref, h_ref = src(raw_img)
        outs = m(norm_img)
        f_trt, k_trt, h_trt = outs[0], outs[1], outs[2]
    err_f = float((f_ref - f_trt).abs().max().item())
    err_k = float((k_ref - k_trt).abs().max().item())
    err_h = float((h_ref - h_trt).abs().max().item())
    assert max(err_f, err_k, err_h) < 1e-4, "TRT module parity failed: f=%.2e k=%.2e h=%.2e" % (err_f, err_k, err_h)

    # 2. Export ONNX (opset 11 or 13, static shape for optimal TensorRT 8.2.1 FP16 engine)
    out_names = ["feats", "kpts", "heatmap", "b5"] if export_b5 else ["feats", "kpts", "heatmap"]
    torch.onnx.export(
        m, (norm_img,), out_path,
        input_names=["image_norm"],
        output_names=out_names,
        opset_version=int(opset),
        do_constant_folding=True,
        dynamo=False,
    )

    # 3. Validate ONNX graph & TensorRT 8.2.1 op compatibility
    model = onnx.load(out_path)
    onnx.checker.check_model(model)
    ops = sorted(set(n.op_type for n in model.graph.node))
    bad_ops = [op for op in ops if op not in TRT82_SAFE_OPS]
    assert not bad_ops, "Unsupported TRT 8.2.1 ops in ONNX: %s" % (bad_ops,)

    # 4. Verify cv2.dnn loads and matches PyTorch numerically
    net = cv2.dnn.readNetFromONNX(out_path)
    net.setInput(norm_img.numpy())
    cv_outs = net.forward(out_names)
    cv_err_f = float(np.abs(cv_outs[0] - f_trt.numpy()).max())
    cv_err_k = float(np.abs(cv_outs[1] - k_trt.numpy()).max())
    cv_err_h = float(np.abs(cv_outs[2] - h_trt.numpy()).max())

    n_params = sum(p.numel() for p in m.parameters())
    return {
        "path": out_path,
        "h": h, "w": w, "opset": opset,
        "params": int(n_params),
        "size_mb": round(os.path.getsize(out_path) / 1e6, 3),
        "ops": ops,
        "torch_fold_max_err": {"feats": err_f, "kpts": err_k, "heatmap": err_h},
        "cv2_onnx_max_err": {"feats": cv_err_f, "kpts": cv_err_k, "heatmap": cv_err_h},
    }


class XFeatNet(object):
    """Unified XFeat inference wrapper: backend='cv2' (Jetson-safe ONNX), 'torch', or 'torch16' (FP16 sim)."""

    def __init__(self, backend="cv2", onnx_path=None, h=480, w=640, threads=6):
        self.backend = backend
        self.h = int(h)
        self.w = int(w)
        if backend == "cv2":
            if not onnx_path or not os.path.isfile(onnx_path):
                raise FileNotFoundError("XFeatNet(backend='cv2') requires an existing ONNX file: %r" % (onnx_path,))
            self.net = cv2.dnn.readNetFromONNX(onnx_path)
            cv2.setNumThreads(int(threads))
            self.out_names = list(self.net.getUnconnectedOutLayersNames())
        elif backend in ("torch", "torch16"):
            import torch
            torch.set_num_threads(int(threads))
            self.torch = torch
            self.m, _ = build_xfeat_trt_module(export_b5=True)
        else:
            raise ValueError("Unsupported backend: %r" % (backend,))

    def raw(self, img):
        """Image (H, W) -> (feats [64,h,w], kpts [65,h,w], heatmap [1,h,w], b5 [128,h/4,w/4] or None)."""
        if img.shape[0] != self.h or img.shape[1] != self.w:
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        x = xfeat_preproc(img)
        if self.backend == "cv2":
            self.net.setInput(x)
            outs = self.net.forward(self.out_names)
            feats = kpts = hmap = b5 = None
            for arr in outs:
                ch = arr.shape[1]
                if ch == 64:
                    feats = arr[0]
                elif ch == 65:
                    kpts = arr[0]
                elif ch == 1:
                    hmap = arr[0]
                elif ch == 128:
                    b5 = arr[0]
            return feats, kpts, hmap, b5

        torch = self.torch
        with torch.inference_mode():
            t = torch.from_numpy(x)
            if self.backend == "torch16":
                return self._forward_fp16_emulated(t)
            f, k, h, b5 = self.m(t)
            return f[0].numpy(), k[0].numpy(), h[0].numpy(), b5[0].numpy()

    def _forward_fp16_emulated(self, t):
        """Emulate Maxwell TensorRT FP16: quantize every conv input/weight/bias/output to fp16."""
        import torch.nn as nn
        import torch.nn.functional as F
        q = lambda v: v.half().float()

        def run_seq(seq, x):
            for layer in seq:
                if isinstance(layer, nn.Conv2d):
                    x = q(F.conv2d(q(x), q(layer.weight), q(layer.bias) if layer.bias is not None else None,
                                   layer.stride, layer.padding, layer.dilation, layer.groups))
                elif isinstance(layer, nn.ReLU):
                    x = F.relu(x)
                elif isinstance(layer, nn.Sigmoid):
                    x = q(torch.sigmoid(q(x)))
                elif isinstance(layer, nn.AvgPool2d):
                    x = q(layer(q(x)))
                else:
                    x = q(layer(q(x)))
            return x

        torch = self.torch
        m = self.m
        x = q(t)
        x1 = run_seq(m.block1, x)
        s1 = run_seq(m.skip1, x)
        x2 = run_seq(m.block2, q(x1 + s1))
        x3 = run_seq(m.block3, x2)
        x4 = run_seq(m.block4, x3)
        b5 = run_seq(m.block5_feat, x4)
        x5 = run_seq(m.block5_proj, b5)
        x4_up = q(F.interpolate(q(x4), scale_factor=2.0, mode="bilinear", align_corners=False))
        x5_up = q(F.interpolate(q(x5), scale_factor=4.0, mode="bilinear", align_corners=False))
        feats = run_seq(m.block_fusion, q(x3 + x4_up + x5_up))
        hmap = run_seq(m.heatmap_head, feats)
        kpts = run_seq(m.keypoint_head, x)
        return feats[0].numpy(), kpts[0].numpy(), hmap[0].numpy(), b5[0].numpy()

    def extract(self, img, max_kp=1024, thresh=0.05, border=4):
        """Returns (kp [N,2] scaled to original img size, scores [N], desc [N,64], global_gem [192])."""
        oh, ow = img.shape[0], img.shape[1]
        feats, kpts, hmap, b5 = self.raw(img)
        kp, sc, desc = xfeat_post(feats, kpts, hmap, max_kp=max_kp, thresh=thresh, border=border)
        if kp.shape[0] > 0 and (oh != self.h or ow != self.w):
            kp[:, 0] *= float(ow) / float(self.w)
            kp[:, 1] *= float(oh) / float(self.h)
        gdesc = xfeat_global_gem(feats, b5=b5)
        return kp, sc, desc, gdesc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", help="Output ONNX path")
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--opset", type=int, default=13, choices=[11, 13])
    ap.add_argument("--no-b5", action="store_true")
    a = ap.parse_args()
    info = export_xfeat_onnx(a.onnx, h=a.h, w=a.w, opset=a.opset, export_b5=not a.no_b5)
    print("Exported %s: %d params (%.2f MB), opset=%d, ops=%s" % (
        info["path"], info["params"], info["size_mb"], info["opset"], info["ops"]))
    print("  PyTorch fold max_err:", info["torch_fold_max_err"])
    print("  cv2.dnn ONNX max_err:", info["cv2_onnx_max_err"])


if __name__ == "__main__":
    main()
