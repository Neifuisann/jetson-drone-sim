#!/usr/bin/env python3
"""Score an OpenVINS run against the AprilGrid: the target gives the camera's true pose in every frame
that sees it, so a calibration recording doubles as ground truth for VIO.

  python3 real/kalibr/ov_vs_target.py <corners_cam0.csv> <camchain.yaml> <cfg dir> <ov_estimate.txt> [...]

corners_cam0.csv: from export_corners.py in the kalibr image (t_ns,idx,u,v,X,Y,Z per corner).
camchain.yaml:    Kalibr camchain whose cam0 intrinsics/distortion solve the target pose (PnP).
cfg dir:          the OpenVINS config of the run (its kalibr_imucam_chain.yaml gives T_cam0_imu and
                  the timeshift); ov_estimate.txt: save_total_state output (t q_GtoI(JPL) p_IinG ...).
Several cfg/estimate pairs may follow. Prints, per run: ATE (rms camera position error after the
best rigid alignment), the scale a similarity alignment wants (1 = right scale) and the rms
rotation error after alignment.
"""
import re
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def yaml_block(text, cam, key):
    blk = text.split(cam + ":")[1]
    m = re.search(key + r":\s*\[([^\]]*)\]", blk)
    return np.array([float(v) for v in m.group(1).split(",")])


def T_cam_imu(text, cam="cam0"):
    blk = text.split(cam + ":")[1].split("T_cam_imu:")[1]
    rows = re.findall(r"-\s*\[([^\]]*)\]", blk)[:4]
    return np.array([[float(v) for v in r.split(",")] for r in rows])


def gt_poses(csv, K, D):
    a = np.loadtxt(csv, delimiter=",", dtype=np.float64)
    out = []
    for t in np.unique(a[:, 0]):
        s = a[a[:, 0] == t]
        if len(s) < 12:
            continue
        ok, rv, tv = cv2.solvePnP(np.ascontiguousarray(s[:, 4:7]), np.ascontiguousarray(s[:, 2:4]), K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(np.ascontiguousarray(s[:, 4:7]), rv, tv, K, D)
        err = np.sqrt(np.mean(np.sum((proj[:, 0] - s[:, 2:4]) ** 2, axis=1)))
        if err > 1.5:
            continue
        R = cv2.Rodrigues(rv)[0]
        T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = (-R.T @ tv).ravel()   # T_target_cam
        out.append((t * 1e-9, T))
    return out


def umeyama(src, dst, scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, Dm = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(Dm.T @ S / len(src))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    c = (sig * np.diag(E)).sum() / (S ** 2).sum() * len(src) if scale else 1.0
    return R, mu_d - c * R @ mu_s, c


def main():
    corners, camchain = sys.argv[1], sys.argv[2]
    cc = open(camchain).read()
    k = yaml_block(cc, "cam0", "intrinsics"); d = yaml_block(cc, "cam0", "distortion_coeffs")
    K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]])
    gt = gt_poses(corners, K, d)
    print("ground truth: %d target poses over %.1f s" % (len(gt), gt[-1][0] - gt[0][0]))
    args = sys.argv[3:]
    for cfg, est in zip(args[::2], args[1::2]):
        ch = open(cfg + "/kalibr_imucam_chain.yaml").read()
        T_ci = T_cam_imu(ch); td = float(re.search(r"timeshift_cam_imu:\s*([-\d.e]+)", ch).group(1))
        T_ic = np.linalg.inv(T_ci)
        e = np.loadtxt(est, comments="#")
        te = e[:, 0]
        rot = Rotation.from_quat(e[:, 1:5])          # JPL q_GtoI as xyzw == Hamilton R_ItoG
        slerp = Slerp(te, rot)
        P_gt, P_vio, R_gt, R_vio = [], [], [], []
        for t, Tg in gt:
            ti = t + td
            if ti < te[0] or ti > te[-1]:
                continue
            T_gi = np.eye(4); T_gi[:3, :3] = slerp([ti]).as_matrix()[0]
            T_gi[:3, 3] = [np.interp(ti, te, e[:, 5 + j]) for j in range(3)]
            T_gc = T_gi @ T_ic
            P_gt.append(Tg[:3, 3]); R_gt.append(Tg[:3, :3]); P_vio.append(T_gc[:3, 3]); R_vio.append(T_gc[:3, :3])
        P_gt, P_vio = np.array(P_gt), np.array(P_vio)
        if len(P_gt) < 10:
            print("%-40s too few matched poses (%d)" % (cfg, len(P_gt))); continue
        R, t, _ = umeyama(P_vio, P_gt, False)
        ate = np.sqrt(np.mean(np.sum((P_vio @ R.T + t - P_gt) ** 2, axis=1)))
        _, _, c = umeyama(P_vio, P_gt, True)
        rel = Rotation.from_matrix([Rg.T @ R @ Rv for Rg, Rv in zip(R_gt, R_vio)])
        mean = rel.mean()
        rr = np.degrees(np.linalg.norm((mean.inv() * rel).as_rotvec(), axis=1))
        span = np.ptp(P_gt, axis=0)
        print("%-40s n %3d  ATE %.3f m  scale %.3f  rot rms %.2f deg  (target-frame span %.2f x %.2f x %.2f m)"
              % (cfg.rstrip("/").split("/")[-1] + " " + est.split("/")[-1], len(P_gt), ate, c,
                 np.sqrt(np.mean(rr ** 2)), *span))


if __name__ == "__main__":
    main()
