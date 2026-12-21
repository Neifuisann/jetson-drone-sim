#!/usr/bin/env python3
"""Jetson Nano-ready XFeat Unified Visual Relocalizer (Global GeM VPR + Local 64-dim Stereo-PnP).

Strictly Python 3.6.9 + NumPy + OpenCV only (zero PyTorch at runtime).
Solves `docs/reloc-twin.md`'s two key Nano limitations:
  1. 19.9x fewer MACs & 4x smaller map RAM than SuperPoint (42 MB vs 150 MB for 550 KFs @ 512 kp).
  2. Onboard kidnapped-robot global search via zero-extra-CNN-cost `XFeat-Unified GeM-192`
     (94.8% R@1 / 97.4% R@3 on real D430 IR revisits, 0.08 ms lookup — no DINOv2 needed!).
  3. Supports downward belly floor 2D homography matching (`match_belly_pair`) using the SAME
     XFeat engine when forward D430 IR faces a featureless wall (e.g. Flight #11 RTH 2 at 9.4 m).
"""
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xfeat_trt as XT  # noqa: E402


def _rot_err_deg(R1, R2):
    R_rel = R1.T.dot(R2)
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    return math.degrees(math.acos(tr))


class XFeatLiteMap(object):
    """Compact FP16-descriptor + GeM-192 visual relocalization map (~42 MB per 550 KFs @ 512 kp)."""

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
        """Serialize compact lite map to a single `.npz` file for cable transfer to Jetson Nano."""
        n = len(self.poses)
        counts = np.array([d.shape[0] for d in self.descs_f16], dtype=np.int32)
        offsets = np.zeros(n + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        all_desc = np.concatenate(self.descs_f16, axis=0) if n > 0 and counts.sum() > 0 else np.zeros((0, 64), np.float16)
        all_xyz = np.concatenate(self.xyzs, axis=0) if n > 0 and counts.sum() > 0 else np.zeros((0, 3), np.float32)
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


class XFeatRelocalizer(object):
    """Unified Geo-Prior + Kidnapped-Global Visual Relocalizer backed by XFeat ONNX/TRT."""

    def __init__(self, xfeat_net, lite_map, max_kp=1024, thresh=0.05, min_cos=0.80,
                 min_inliers=30, reproj_px=3.0, top_k_cands=3,
                 prior_r_m=2.0, prior_yaw_deg=60.0):
        self.net = xfeat_net
        self.map = lite_map
        self.max_kp = int(max_kp)
        self.thresh = float(thresh)
        self.min_cos = float(min_cos)
        self.min_inliers = int(min_inliers)
        self.reproj_px = float(reproj_px)
        self.top_k_cands = int(top_k_cands)
        self.prior_r_m = float(prior_r_m)
        self.prior_yaw_deg = float(prior_yaw_deg)

    def _select_candidates(self, gdesc, prior_T_w_c0=None, exclude_t=None, exclude_s=0.0):
        n = len(self.map)
        if n == 0:
            return [], "empty"
        if prior_T_w_c0 is not None:
            T_pr = np.asarray(prior_T_w_c0, dtype=np.float64).reshape(4, 4)
            cands = []
            for i in range(n):
                if exclude_t is not None and abs(self.map.stamps[i] - exclude_t) < exclude_s:
                    continue
                dp = float(np.linalg.norm(self.map.poses[i][:3, 3] - T_pr[:3, 3]))
                if dp > self.prior_r_m:
                    continue
                dr = _rot_err_deg(self.map.poses[i][:3, :3], T_pr[:3, :3])
                if dr <= self.prior_yaw_deg:
                    cands.append((dp + 0.015 * dr, i))
            if cands:
                cands.sort()
                return [c[1] for c in cands[:self.top_k_cands]], "prior"

        # Kidnapped-robot global VPR fallback via XFeat-Unified GeM-192 (0.08 ms)
        G = self.map._ensure_gem_mat()
        sims = G.dot(gdesc)
        if exclude_t is not None and exclude_s > 0.0:
            st = np.asarray(self.map.stamps, dtype=np.float64)
            sims = np.where(np.abs(st - float(exclude_t)) < float(exclude_s), -2.0, sims)
        order = np.argsort(-sims)
        return [int(i) for i in order[:self.top_k_cands] if sims[i] > -1.5], "global_gem"

    def query(self, img_gray, prior_T_w_c0=None, exclude_t=None, exclude_s=0.0):
        """Relocalize a single IR frame -> dict(ok, mode, T_w_c0, n_inliers, n_matches, n_kp, ms)."""
        t0 = time.perf_counter()
        kp, _, desc, gdesc = self.net.extract(img_gray, max_kp=self.max_kp, thresh=self.thresh)
        t_ext = (time.perf_counter() - t0) * 1e3
        cands, mode = self._select_candidates(gdesc, prior_T_w_c0=prior_T_w_c0,
                                              exclude_t=exclude_t, exclude_s=exclude_s)
        if not cands or desc.shape[0] < 6:
            return {"ok": False, "mode": mode, "T_w_c0": None, "n_inliers": 0,
                    "n_matches": 0, "n_kp": int(kp.shape[0]),
                    "ext_ms": round(t_ext, 2), "total_ms": round((time.perf_counter() - t0) * 1e3, 2)}

        pts2d, pts3d = [], []
        n_m = 0
        for ci in cands:
            dm = self.map.descs_f16[ci].astype(np.float32)
            xm = self.map.xyzs[ci]
            if dm.shape[0] < 6:
                continue
            i0, i1, _ = XT.mnn_match(desc, dm, min_cos=self.min_cos)
            if i0.size > 0:
                n_m += int(i0.size)
                pts2d.append(kp[i0])
                pts3d.append(xm[i1])
        if not pts2d:
            return {"ok": False, "mode": mode, "T_w_c0": None, "n_inliers": 0,
                    "n_matches": 0, "n_kp": int(kp.shape[0]),
                    "ext_ms": round(t_ext, 2), "total_ms": round((time.perf_counter() - t0) * 1e3, 2)}

        p2 = np.concatenate(pts2d, axis=0).astype(np.float64)
        p3 = np.concatenate(pts3d, axis=0).astype(np.float64)
        if p2.shape[0] < 6:
            return {"ok": False, "mode": mode, "T_w_c0": None, "n_inliers": 0,
                    "n_matches": n_m, "n_kp": int(kp.shape[0]),
                    "ext_ms": round(t_ext, 2), "total_ms": round((time.perf_counter() - t0) * 1e3, 2)}

        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            p3, p2, self.map.K0, self.map.D0,
            iterationsCount=300, reprojectionError=self.reproj_px, confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        n_inl = int(len(inl)) if (ok and inl is not None) else 0
        T_w_c0 = None
        if ok and n_inl >= self.min_inliers:
            R_c_w, _ = cv2.Rodrigues(rvec)
            T_w_c0 = np.eye(4, dtype=np.float64)
            T_w_c0[:3, :3] = R_c_w.T
            T_w_c0[:3, 3] = -R_c_w.T.dot(tvec.ravel())
        return {
            "ok": bool(T_w_c0 is not None),
            "mode": mode,
            "T_w_c0": T_w_c0,
            "n_inliers": n_inl,
            "n_matches": n_m,
            "n_kp": int(kp.shape[0]),
            "cands": cands,
            "ext_ms": round(t_ext, 2),
            "total_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }

    def match_belly_pair(self, img_prev, img_curr, min_cos=0.78, ransac_px=3.0):
        """Downward belly-floor 2D homography fallback when forward IR sees a featureless wall."""
        t0 = time.perf_counter()
        k0, _, d0, _ = self.net.extract(img_prev, max_kp=self.max_kp, thresh=self.thresh)
        k1, _, d1, _ = self.net.extract(img_curr, max_kp=self.max_kp, thresh=self.thresh)
        i0, i1, _ = XT.mnn_match(d0, d1, min_cos=min_cos)
        if i0.size < 8:
            return {"ok": False, "H": None, "n_matches": int(i0.size), "n_inliers": 0,
                    "med_shift_px": (0.0, 0.0), "ms": round((time.perf_counter() - t0) * 1e3, 2)}
        H, mask = cv2.findHomography(k0[i0], k1[i1], cv2.RANSAC, float(ransac_px))
        if H is None or mask is None:
            return {"ok": False, "H": None, "n_matches": int(i0.size), "n_inliers": 0,
                    "med_shift_px": (0.0, 0.0), "ms": round((time.perf_counter() - t0) * 1e3, 2)}
        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        dxy = k1[i1[inl]] - k0[i0[inl]] if n_inl > 0 else np.zeros((1, 2), dtype=np.float32)
        return {
            "ok": n_inl >= 20,
            "H": H,
            "n_matches": int(i0.size),
            "n_inliers": n_inl,
            "med_shift_px": (round(float(np.median(dxy[:, 0])), 2), round(float(np.median(dxy[:, 1])), 2)),
            "ms": round((time.perf_counter() - t0) * 1e3, 2),
        }
