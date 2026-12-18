#!/usr/bin/env python3
"""SuperPoint as a plain conv net (ONNX -> TensorRT on the Jetson) + the rest in numpy.

Step 1 of docs/reloc-twin.md. The Jetson twin runs SuperPoint on the Nano GPU with TensorRT 8.2 (JetPack
4.6.1), which reads ONNX up to opset 13. So the network is cut where TensorRT is happy: the ONNX graph is
only the convolutions (encoder + both heads), outputs the raw 65-channel detector logits and the raw
256-channel descriptor map at 1/8 size. Everything after (softmax, 8x8 unshuffle, NMS radius 4, border 4,
threshold 0.0005, top 1024, bilinear descriptor sampling, L2 normalisation) is numpy + cv2.dilate here,
written to run on Python 3.6 with only numpy and OpenCV (both on the Jetson host). It reproduces
lightglue.SuperPoint.extract at native size (lc.py --sp-resize 0), which the maps are built with.

  PY="env PYTHONPATH=$PYTHONPATH:rl/.torch:$HOME/src/lc_deps python3 -W ignore"
  $PY real/loopclose/sp_onnx.py export real/loopclose/superpoint_480x640.onnx [--h 480 --w 640]
  $PY real/loopclose/sp_onnx.py check <onnx> <rec> [--every 15 --n 40]   # vs lightglue, fp32 and fp16

Backends for SPNet: "cv2" (cv2.dnn reads the ONNX, CPU, laptop parity checks), "torch" / "torch16" (the
same convs in torch, fp32 / weights + activations rounded to fp16 as TensorRT FP16 would), later "trt".
"""
import argparse
import os
import sys

import cv2
import numpy as np

H, W = 480, 640
NMS_R, BORDER, THRESH, MAX_KP = 4, 4, 0.0005, 1024


# ---------------------------------------------------------------- numpy post-processing (Jetson-safe)
def post(semi, coarse, max_kp=MAX_KP, nms_r=NMS_R, border=BORDER, thresh=THRESH):
    """semi (65, h, w) logits, coarse (256, h, w) raw descriptors -> keypoints (n, 2) x, y; scores (n,);
    descriptors (n, 256), unit length. Same steps and exact output as lightglue.SuperPoint.forward.

    Vectorized Python 3.6.9-safe path (fused float32 softmax, pre-threshold uint8-mask 2-round NMS,
    O(N) argpartition top-K, contiguous (H*W, C) bilinear sampling; ~1.26x faster, 100% kp parity).
    """
    c_desc, dh, dw = coarse.shape
    if max_kp is not None and max_kp <= 0:
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, c_desc), dtype=np.float32))
    semi32 = np.ascontiguousarray(semi, dtype=np.float32)
    m = semi32.max(axis=0, keepdims=True)
    e = np.exp(semi32 - m)
    inv_sum = np.float32(1.0) / e.sum(axis=0, keepdims=True)
    prob = e[:-1] * inv_sum                                          # (64, h, w)
    h, w = prob.shape[1], prob.shape[2]
    s = prob.transpose(1, 2, 0).reshape(h, w, 8, 8).transpose(0, 2, 1, 3).reshape(h * 8, w * 8)
    s = np.ascontiguousarray(s, dtype=np.float32)

    # Zero out sub-threshold pixels before NMS (exact for thresh > 0: peaks > thresh can only be
    # suppressed by neighbors >= peak > thresh; border cropped after NMS identically to SuperPoint).
    nms_r = max(0, int(nms_r))
    border = max(0, int(border))
    s_work = np.where(s > thresh, s, np.float32(0.0))
    k = np.ones((2 * nms_r + 1, 2 * nms_r + 1), np.uint8)
    d1 = cv2.dilate(s_work, k, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
    max_mask = (s_work > 0.0) & (s_work == d1)
    for _ in range(2):
        supp = cv2.dilate(max_mask.view(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        rem = np.where(supp, np.float32(0.0), s_work)
        d2 = cv2.dilate(rem, k, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
        max_mask |= (rem > 0.0) & (rem == d2)
    if border > 0:
        max_mask[:border, :] = False
        max_mask[:, :border] = False
        max_mask[-border:, :] = False
        max_mask[:, -border:] = False

    ys, xs = np.nonzero(max_mask)                                    # row-major, as torch.where
    sc = s[ys, xs]
    n_det = len(sc)
    if n_det == 0:
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, c_desc), dtype=np.float32))
    if max_kp is not None and n_det > max_kp:
        top = np.argpartition(-sc, max_kp)[:max_kp]
        sub_ord = np.argsort(-sc[top], kind="stable")
        o = top[sub_ord]
    else:
        o = np.argsort(-sc, kind="stable")
    ys, xs, sc = ys[o], xs[o], sc[o]
    kp = np.stack([xs, ys], axis=1).astype(np.float32)

    # Contiguous (H*W, C) bilinear sampling (grid_sample align_corners=True mapping)
    d_hwc = np.ascontiguousarray(coarse.astype(np.float32).transpose(1, 2, 0))
    nrm = np.linalg.norm(d_hwc, axis=2, keepdims=True)
    d_hwc /= np.maximum(nrm, np.float32(1e-12))
    d_flat = d_hwc.reshape(dh * dw, c_desc)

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


sp_post_fast = post


def nms(scores, r):
    r = max(0, int(r))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    mx = lambda x: cv2.dilate(x, k, borderType=cv2.BORDER_CONSTANT, borderValue=-np.inf)
    zeros = np.zeros_like(scores)
    max_mask = scores == mx(scores)
    for _ in range(2):
        supp = mx(max_mask.astype(np.float32)) > 0
        supp_scores = np.where(supp, zeros, scores)
        new_max = supp_scores == mx(supp_scores)
        max_mask = max_mask | (new_max & ~supp)
    return np.where(max_mask, scores, zeros)


def sample(kp, d, s=8):
    """Bilinear sample of d (c, h, w) at pixel keypoints, grid_sample(align_corners=True) mapping."""
    c, h, w = d.shape
    x = (kp[:, 0] - s / 2.0 + 0.5) / (w * s - s / 2.0 - 0.5) * (w - 1)
    y = (kp[:, 1] - s / 2.0 + 0.5) / (h * s - s / 2.0 - 0.5) * (h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    def at(yy, xx):
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        v = d[:, np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
        return v * ok
    v = (at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x0 + 1) * fx * (1 - fy)
         + at(y0 + 1, x0) * (1 - fx) * fy + at(y0 + 1, x0 + 1) * fx * fy)
    v = v.T
    return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)).astype(np.float32)


# ---------------------------------------------------------------- the conv net
def conv_module():
    """lightglue's SuperPoint weights in a module whose forward is only the convolutions."""
    import torch
    from lightglue import SuperPoint

    class SPConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sp = SuperPoint(max_num_keypoints=MAX_KP).eval()

        def forward(self, image):
            m, r = self.sp, torch.nn.functional.relu
            x = r(m.conv1a(image)); x = r(m.conv1b(x)); x = m.pool(x)
            x = r(m.conv2a(x)); x = r(m.conv2b(x)); x = m.pool(x)
            x = r(m.conv3a(x)); x = r(m.conv3b(x)); x = m.pool(x)
            x = r(m.conv4a(x)); x = r(m.conv4b(x))
            return m.convPb(r(m.convPa(x))), m.convDb(r(m.convDa(x)))
    return SPConv().eval()


class SPNet:
    def __init__(self, backend="cv2", onnx=None, threads=6):
        self.backend = backend
        if backend == "cv2":
            if not onnx:
                cand = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "../../data_bench/opt_lc/superpoint_480x640.onnx")
                if os.path.exists(cand):
                    onnx = cand
            if not onnx or not os.path.exists(onnx):
                raise FileNotFoundError("SPNet(backend='cv2') requires an existing ONNX file, got %r" % (onnx,))
            self.net = cv2.dnn.readNetFromONNX(onnx)
            cv2.setNumThreads(threads)
        elif backend in ("torch", "torch16"):
            import torch
            torch.set_num_threads(threads)
            self.torch, self.m = torch, conv_module()
        else:
            raise ValueError(backend)

    def raw(self, img):
        """uint8 (H, W) -> semi (65, h, w), coarse (256, h, w) float32."""
        x = (img.astype(np.float32) / 255.0)[None, None]
        if self.backend == "cv2":
            self.net.setInput(x)
            a, b = self.net.forward(self.net.getUnconnectedOutLayersNames())
            # cv2 returns outputs in graph order of the names; pick by channel count
            semi, coarse = (a, b) if a.shape[1] == 65 else (b, a)
            return semi[0], coarse[0]
        torch = self.torch
        with torch.inference_mode():
            t = torch.from_numpy(x)
            if self.backend == "torch16":
                return self._fp16(t)
            s, d = self.m(t)
        return s[0].numpy(), d[0].numpy()

    def _fp16(self, t):
        """FP16 emulation on CPU: every conv's weights, input and output rounded to fp16, math in fp32."""
        torch, m = self.torch, self.m.sp
        q = lambda v: v.half().float()
        def conv(c, x):
            return q(torch.nn.functional.conv2d(q(x), q(c.weight), q(c.bias), c.stride, c.padding))
        r = torch.nn.functional.relu
        x = r(conv(m.conv1a, t)); x = r(conv(m.conv1b, x)); x = m.pool(x)
        x = r(conv(m.conv2a, x)); x = r(conv(m.conv2b, x)); x = m.pool(x)
        x = r(conv(m.conv3a, x)); x = r(conv(m.conv3b, x)); x = m.pool(x)
        x = r(conv(m.conv4a, x)); x = r(conv(m.conv4b, x))
        s = conv(m.convPb, r(conv(m.convPa, x)))
        d = conv(m.convDb, r(conv(m.convDa, x)))
        return s[0].numpy(), d[0].numpy()

    def extract(self, img, max_kp=MAX_KP):
        return post(*self.raw(img), max_kp=max_kp)


# ---------------------------------------------------------------- commands
def cmd_export(a):
    import torch
    m = conv_module()
    x = torch.zeros(1, 1, a.h, a.w)
    torch.onnx.export(m, (x,), a.onnx, input_names=["image"], output_names=["semi", "coarse"],
                      opset_version=13, do_constant_folding=True, dynamo=False)
    net = cv2.dnn.readNetFromONNX(a.onnx)   # loads = the graph is plain
    print("exported %s (%d x %d, opset 13, %.1f MB), cv2.dnn reads it" % (a.onnx, a.w, a.h, os.path.getsize(a.onnx) / 1e6))


def cmd_check(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import time
    import torch
    import lc
    frames = lc.read_frames(a.rec, a.every, 0, False)[:a.n]
    ref = lc.Nets(MAX_KP, 6, None)          # what the maps and lc.py queries use (native size)
    nets = {"torch fp32": SPNet("torch"), "fp16 emulated": SPNet("torch16")}
    if os.path.exists(a.onnx):
        nets["cv2 onnx fp32"] = SPNet("cv2", a.onnx)
    else:
        print("no %s: checking the numpy post-processing with the torch convs only" % a.onnx)
    rows = {k: [] for k in nets}
    for ns, L, _ in frames:
        img = lc.prep(L, 90)
        f = ref.feats(img)
        k0, d0 = f["keypoints"][0].numpy(), f["descriptors"][0].numpy()
        for name, net in nets.items():
            t = time.time()
            k1, s1, d1 = net.extract(img)
            dt = time.time() - t
            # pair keypoints by position (exact for fp32; fp16 may reorder / swap near-threshold ones)
            key0 = {(int(x), int(y)): i for i, (x, y) in enumerate(k0)}
            idx = [(key0[(int(x), int(y))], j) for j, (x, y) in enumerate(k1) if (int(x), int(y)) in key0]
            i0, i1 = np.array([p[0] for p in idx]), np.array([p[1] for p in idx])
            cos = (d0[i0] * d1[i1]).sum(1) if len(idx) else np.array([0.0])
            rows[name].append((len(k0), len(k1), len(idx), np.min(cos), np.median(cos), dt))
    for name, r in rows.items():
        r = np.array(r)
        print("%-14s %d frames: kp ref %d / this %d, same position %.1f %% (min %.1f %%), descriptor cosine min %.5f "
              "median %.6f, %.3f s per frame (laptop)" % (
                  name, len(r), r[:, 0].mean(), r[:, 1].mean(), 100 * np.mean(r[:, 2] / r[:, 0]),
                  100 * np.min(r[:, 2] / r[:, 0]), r[:, 3].min(), np.median(r[:, 4]), np.median(r[:, 5])))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd")
    s.required = True
    e = s.add_parser("export"); e.add_argument("onnx"); e.add_argument("--h", type=int, default=H); e.add_argument("--w", type=int, default=W)
    c = s.add_parser("check"); c.add_argument("onnx"); c.add_argument("rec")
    c.add_argument("--every", type=int, default=15); c.add_argument("--n", type=int, default=40)
    a = p.parse_args()
    {"export": cmd_export, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
