#!/usr/bin/env python3
"""Lightweight Global Visual Place Recognition (VPR) & Jetson Nano Maxwell Roofline Profiler.

Benchmarks Nano-feasible global VPR models for kidnapped-robot visual relocalization (fixing
`docs/reloc-twin.md`'s lack of onboard global search when VIO blacks out past 6 m!):
  1. XFeat-Unified GeM-192 (0 extra CNN params/MACs; pools XFeat block5 + block_fusion maps)
  2. XFeat-VLAD-512 (0 extra CNN params/MACs; 8-cluster VLAD on XFeat's 64-dim local descriptors;
     cf. NetVLAD CVPR 2016 / AnyLoc IEEE RA-L 2023)
  3. MobileNetV3-Small + GeM/ConvAP (Howard et al. ICCV 2019; Ali-bey et al. ICIP 2022)
  4. ShuffleNetV2-x0.5 + GeM (Ma et al. ECCV 2018; MixVPR-style lightweight trunk)
  5. Classical SuperPoint (reference from `real/loopclose/sp_onnx.py`, 1.30M params, 26/6.5 GMACs)

Also provides an EXACT PyTorch Conv2d/Linear MACs & peak-activation profiler + an honest
analytical Jetson Nano Maxwell `sm_53` TensorRT 8.2.1 FP16 latency estimator (128 CUDA cores
@ 921.6 MHz, 472 GFLOP/s FP16 peak, 25.6 GB/s LPDDR4 bandwidth, calibrated against `docs/reloc-twin.md`
SuperPoint estimates and published JetPack 4.6.1 TensorRT benchmarks).
"""
import math
import os
import sys

import cv2
import numpy as np

# Jetson Nano 4 GB (Tegra X1 / Maxwell GM20B, sm_53, JetPack 4.6.1 / TensorRT 8.2.1)
NANO_FP16_PEAK_GFLOPS = 472.0     # 128 CUDA cores * 921.6 MHz * 4 FP16 ops/cycle (2x FP32 FMA)
NANO_MEM_BW_GBS = 25.6            # 64-bit LPDDR4 @ 1600 MHz
# Empirical Maxwell TensorRT 8.2.1 utilization (no Tensor Cores; bandwidth + im2col/Winograd overhead):
#   - Standard 3x3 dense CNNs (SuperPoint, XFeat): ~22-28% of FP16 peak (105-130 GFLOP/s effective)
#   - Depthwise-separable CNNs (MobileNetV3, ShuffleNetV2): memory-bandwidth bound (~10-15% of FP16 peak)
NANO_EFF_DENSE_CNN = 0.24
NANO_EFF_DW_CNN = 0.13


def estimate_nano_trt_fp16(macs, params, peak_act_bytes, is_depthwise=False, n_layers=20):
    """Honest analytical roofline latency & RAM estimate on Jetson Nano Maxwell sm_53 TensorRT 8.2.1 FP16.

    Clearly distinguished as an ANALYTICAL ESTIMATE (not measured on physical Jetson Nano hardware).
    """
    flops = 2.0 * float(macs)
    eff = NANO_EFF_DW_CNN if is_depthwise else NANO_EFF_DENSE_CNN
    eff_gflops = NANO_FP16_PEAK_GFLOPS * eff
    # Compute-bound time (ms)
    t_comp_ms = (flops / (eff_gflops * 1e9)) * 1e3
    # Memory-bandwidth floor (ms): reading FP16 weights + reading/writing activations (~3x peak_act_bytes total traffic)
    bytes_traffic = float(params) * 2.0 + float(peak_act_bytes) * 3.5
    t_mem_ms = (bytes_traffic / (NANO_MEM_BW_GBS * 1e9)) * 1e3
    # Fixed TensorRT 8.2.1 kernel launch + host-device copy overhead on Tegra X1
    t_ovh_ms = 0.8 + 0.035 * float(n_layers)
    t_est_ms = max(t_comp_ms, t_mem_ms) + t_ovh_ms

    # Memory footprint (MB): FP16 engine weights + TRT execution context/activations + capped workspace
    engine_mb = (float(params) * 2.0) / 1e6 + 2.5
    act_mb = (float(peak_act_bytes) * 2.0) / 1e6
    return {
        "gmacs": round(float(macs) / 1e9, 4),
        "gflops": round(flops / 1e9, 4),
        "params": int(params),
        "fp16_weights_mb": round(float(params) * 2.0 / 1e6, 3),
        "peak_act_fp16_mb": round(float(peak_act_bytes) / 1e6, 3),
        "trt_engine_est_mb": round(engine_mb + act_mb, 2),
        "nano_fp16_est_ms": round(t_est_ms, 2),
        "nano_compute_ms": round(t_comp_ms, 2),
        "nano_mem_ms": round(t_mem_ms, 2),
        "note": "analytical sm_53 roofline estimate (NOT measured on Nano hardware)",
    }


def profile_torch_module(mod, sample_input):
    """Exact forward-hook MACs, parameter count, layer count, and peak FP16 activation bytes."""
    import torch
    import torch.nn as nn

    mod = mod.eval()
    macs = [0]
    n_layers = [0]
    peak_act = [0]

    def hook(m, inp, out):
        n_layers[0] += 1
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for o in outs:
            if torch.is_tensor(o):
                peak_act[0] = max(peak_act[0], int(o.numel()) * 2)  # FP16 bytes
        if isinstance(m, nn.Conv2d):
            o = outs[0]
            _, cout, oh, ow = o.shape
            kh, kw = m.kernel_size
            cin_per_g = m.in_channels // m.groups
            macs[0] += int(oh) * int(ow) * int(cout) * int(cin_per_g) * int(kh) * int(kw)
        elif isinstance(m, nn.Linear):
            macs[0] += int(m.in_features) * int(m.out_features)

    handles = [m.register_forward_hook(hook) for m in mod.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        mod(sample_input)
    for h in handles:
        h.remove()
    params = sum(p.numel() for p in mod.parameters())
    return macs[0], params, peak_act[0], n_layers[0]


# ---------------------------------------------------------------------------
# Lightweight VPR Backbones (MobileNetV3-Small & ShuffleNetV2-x0.5 + GeM)
# ---------------------------------------------------------------------------

def build_mobilenetv3_vpr():
    """MobileNetV3-Small truncated conv trunk (576-ch) for GeM / ConvAP global VPR."""
    import torch.nn as nn
    import torchvision.models as tv

    base = tv.mobilenet_v3_small(weights=tv.MobileNet_V3_Small_Weights.DEFAULT).eval()

    class MobileNetV3SmallVPR(nn.Module):
        def __init__(self, features):
            super(MobileNetV3SmallVPR, self).__init__()
            self.features = features

        def forward(self, x):
            # Returns (B, 576, H/32, W/32) feature map for GeM pooling in NumPy (pure TRT-safe ONNX)
            return self.features(x)

    return MobileNetV3SmallVPR(base.features).eval()


def build_shufflenetv2_vpr():
    """ShuffleNetV2-x0.5 conv trunk (1024-ch) for GeM global VPR."""
    import torch.nn as nn
    import torchvision.models as tv

    base = tv.shufflenet_v2_x0_5(weights=tv.ShuffleNet_V2_X0_5_Weights.DEFAULT).eval()

    class ShuffleNetV2VPR(nn.Module):
        def __init__(self, ref):
            super(ShuffleNetV2VPR, self).__init__()
            self.conv1 = ref.conv1
            self.maxpool = ref.maxpool
            self.stage2 = ref.stage2
            self.stage3 = ref.stage3
            self.stage4 = ref.stage4
            self.conv5 = ref.conv5

        def forward(self, x):
            x = self.maxpool(self.conv1(x))
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            return self.conv5(x)  # (B, 1024, H/32, W/32)

    return ShuffleNetV2VPR(base).eval()


def gem_pool_np(fmap_chw, p=3.0):
    """Generalized Mean (GeM) pooling + L2 norm on (C, H, W) feature map (Python 3.6.9 safe)."""
    f = np.maximum(np.asarray(fmap_chw, dtype=np.float32), np.float32(1e-6))
    g = np.power(np.mean(np.power(f, float(p)), axis=(1, 2)), 1.0 / float(p))
    n = float(np.linalg.norm(g))
    if n > 1e-12:
        g = g / np.float32(n)
    return g.astype(np.float32)


def imagenet_preproc_gray(img, h=224, w=320):
    """Grayscale/BGR uint8 -> ImageNet-normalized (1, 3, h, w) float32 tensor."""
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != h or rgb.shape[1] != w:
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)


def export_vpr_onnx(kind, out_path, h=224, w=320, opset=13):
    """Export MobileNetV3-Small or ShuffleNetV2-x0.5 VPR feature trunk to ONNX & verify."""
    import torch
    import onnx

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if kind == "mobilenetv3_small":
        m = build_mobilenetv3_vpr()
    elif kind == "shufflenetv2_x05":
        m = build_shufflenetv2_vpr()
    else:
        raise ValueError("Unknown VPR kind: %r" % (kind,))

    x = torch.randn(1, 3, h, w)
    macs, params, peak_act, n_layers = profile_torch_module(m, x)
    torch.onnx.export(
        m, (x,), out_path,
        input_names=["image"], output_names=["fmap"],
        opset_version=int(opset), do_constant_folding=True, dynamo=False,
    )
    om = onnx.load(out_path)
    onnx.checker.check_model(om)
    ops = sorted(set(n.op_type for n in om.graph.node))
    # Verify cv2.dnn compatibility
    cv2_ok = True
    try:
        net = cv2.dnn.readNetFromONNX(out_path)
        net.setInput(x.numpy())
        _ = net.forward()
    except Exception:
        cv2_ok = False
    prof = estimate_nano_trt_fp16(macs, params, peak_act, is_depthwise=True, n_layers=n_layers)
    prof.update({"kind": kind, "path": out_path, "h": h, "w": w, "opset": opset,
                 "size_mb": round(os.path.getsize(out_path) / 1e6, 3), "ops": ops, "cv2_dnn_ok": cv2_ok})
    return prof


class XFeatVLAD(object):
    """8-cluster VLAD global descriptor on XFeat's 64-dim local descriptors (512-dim, 0 extra CNN cost).

    Inspired by NetVLAD (Arandjelovic et al., CVPR 2016) & AnyLoc (Keetha et al., IEEE RA-L 2023).
    Fits lightweight k-means vocabulary on map descriptors (NumPy/OpenCV, Python 3.6.9 safe).
    """

    def __init__(self, n_clusters=8, desc_dim=64):
        self.k = int(n_clusters)
        self.d = int(desc_dim)
        self.centers = None

    def fit(self, all_descs, seed=0):
        arr = np.ascontiguousarray(all_descs, dtype=np.float32)
        if arr.shape[0] > 40000:
            rng = np.random.RandomState(seed)
            idx = rng.choice(arr.shape[0], 40000, replace=False)
            arr = np.ascontiguousarray(arr[idx], dtype=np.float32)
        cv2.setRNGSeed(int(seed))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
        _, _, centers = cv2.kmeans(arr, self.k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        # Unit-normalize cluster centers
        cn = np.linalg.norm(centers, axis=1, keepdims=True)
        self.centers = (centers / np.maximum(cn, np.float32(1e-12))).astype(np.float32)
        return self

    def encode(self, descs):
        """(N, 64) local descriptors -> (K*64,) signed-sqrt power-normalized L2 global VLAD vector."""
        if self.centers is None:
            raise RuntimeError("XFeatVLAD must be fit() before encode()")
        vlad = np.zeros((self.k, self.d), dtype=np.float32)
        if descs.shape[0] > 0:
            d = np.asarray(descs, dtype=np.float32)
            # Cosine similarity assignment (unit descriptors)
            sim = d.dot(self.centers.T)
            assign = np.argmax(sim, axis=1)
            for c_i in range(self.k):
                mask = (assign == c_i)
                if np.any(mask):
                    vlad[c_i] = np.sum(d[mask] - self.centers[c_i], axis=0)
            # Intra-normalization per cluster (Arandjelovic & Zisserman 2013)
            cn = np.linalg.norm(vlad, axis=1, keepdims=True)
            vlad = vlad / np.maximum(cn, np.float32(1e-12))
        v = vlad.reshape(-1)
        # Signed power normalization (alpha=0.5) + global L2 norm
        v = np.sign(v) * np.sqrt(np.abs(v) + np.float32(1e-12))
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            v = v / np.float32(n)
        return v.astype(np.float32)


def tiny_image_desc(img, size=(16, 12)):
    """Classical non-learned baseline: downsampled mean-zero L2-normalized grayscale patch (192-dim)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sm = cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    sm -= float(sm.mean())
    n = float(np.linalg.norm(sm))
    return (sm / np.float32(n)) if n > 1e-12 else sm
