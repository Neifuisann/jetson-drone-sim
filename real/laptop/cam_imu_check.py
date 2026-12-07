#!/usr/bin/env python3
"""Does the camera agree with the IMU? Offline check of a bench recording (vio_bench.sh --record).

  source /opt/ros/jazzy/setup.bash
  python3 real/laptop/cam_imu_check.py data_bench/rec_<time> [--plot out.png]

For every pair of consecutive left-IR frames: KLT-track corners, fit an essential matrix, take
the camera's own rotation between the frames; integrate the IMU gyro over the same interval and
rotate it into the camera frame with the recording's kalibr_imucam_chain.yaml (T_cam_imu).
If gyro signs, the mounting rotation and the timestamps are right, the two rotation-rate signals
match axis by axis with slope ~1 and a small time offset. Also prints how many features survive
frame to frame (tracking health) and a gravity check of the IMU alone.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_bag(path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    want = {"/fmu_imu", "/camera/infra1/image_rect_raw"}
    r.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types() if t.name in want}
    imu, left = [], []
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic == "/fmu_imu":
            m = deserialize_message(data, types[topic])
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            g, a = m.angular_velocity, m.linear_acceleration
            imu.append((t, g.x, g.y, g.z, a.x, a.y, a.z))
        elif topic == "/camera/infra1/image_rect_raw":
            m = deserialize_message(data, types[topic])
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            left.append((t, np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width).copy()))
    return np.array(imu), left


def load_calib(bag):
    # plain parse of the cam0 block (rs_ir_pub.py --write-calib layout); OpenCV's FileStorage
    # does not take Kalibr's list-of-lists matrices
    lines = open(os.path.join(bag, "kalibr_imucam_chain.yaml")).read().split("cam1:")[0].splitlines()
    rows, intr = [], None
    for ln in lines:
        s = ln.strip()
        if s.startswith("- ["):
            rows.append([float(v) for v in s[3:].rstrip("]").split(",")])
        elif s.startswith("intrinsics:"):
            intr = [float(v) for v in s.split("[")[1].rstrip("]").split(",")]
    T = np.array(rows[:4])
    fx, fy, cx, cy = intr
    return T[:3, :3], np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def rotvec(R):
    v, _ = cv2.Rodrigues(R)
    return v.ravel()


def gyro_rotation(imu, t0, t1):
    """Integrated body rotation (as a rotation vector, IMU frame) between t0 and t1."""
    R = np.eye(3)
    sel = (imu[:, 0] > t0) & (imu[:, 0] <= t1)
    ts = np.concatenate([[t0], imu[sel, 0], [t1]])
    w = np.vstack([np.interp(ts, imu[:, 0], imu[:, i]) for i in (1, 2, 3)]).T
    for k in range(len(ts) - 1):
        dR, _ = cv2.Rodrigues(0.5 * (w[k] + w[k + 1]) * (ts[k + 1] - ts[k]))
        R = R @ dR
    return rotvec(R)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--plot", help="write a PNG of the rotation rates")
    ap.add_argument("--solve-rotation", action="store_true",
                    help="also solve the camera-IMU rotation (Kabsch on the rotation rates) with the time shift: "
                         "a targetless stand-in for Kalibr's rotation + timeshift_cam_imu (no translation)")
    ap.add_argument("--essential", dest="rotation_only", action="store_false",
                    help="camera rotation from an essential matrix (handles near scenes) instead of the "
                         "default pure-rotation fit")
    ap.add_argument("--min-rate", type=float, default=0.05, help="rad/s; slower frame pairs are not used")
    a = ap.parse_args()

    imu, left = read_bag(a.bag)
    R_ci, K = load_calib(a.bag)
    print("IMU %d msgs (%.0f Hz), left IR %d frames (%.1f Hz), %.1f s" % (
        len(imu), len(imu) / (imu[-1, 0] - imu[0, 0]), len(left), len(left) / (left[-1][0] - left[0][0]),
        imu[-1, 0] - imu[0, 0]))
    print("T_cam_imu rotation:\n", np.round(R_ci, 3))

    # --- IMU alone: gyro-propagated gravity vs measured accel (sign/scale of the gyro)
    g0 = imu[:20, 4:7].mean(0)
    # gyro bias from the still start (the first 1 s), else a few mrad/s integrate to 10-20 deg
    # over a minute and look like a sign error (Omnibus F4 bench FC: ~4 mrad/s, 2026-11-18)
    still = imu[:, 0] < imu[0, 0] + 1.0
    bias = imu[still, 1:4].mean(0)
    print("gyro bias over the first 1 s (bench must be still): %+.4f %+.4f %+.4f rad/s, removed" % tuple(bias))
    imu = imu.copy()
    imu[:, 1:4] -= bias
    R = np.eye(3)
    errs, t_err = [], []
    for k in range(1, len(imu)):
        dt = imu[k, 0] - imu[k - 1, 0]
        dR, _ = cv2.Rodrigues(0.5 * (imu[k, 1:4] + imu[k - 1, 1:4]) * dt)
        R = R @ dR
        if k % 20 == 0:
            pred = R.T @ g0  # gravity reaction as seen in the current body frame
            meas = imu[max(0, k - 10):k + 10, 4:7].mean(0)
            c = np.dot(pred, meas) / np.linalg.norm(pred) / np.linalg.norm(meas)
            errs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            t_err.append(imu[k, 0])
    errs = np.array(errs)
    tilt = np.degrees(np.arccos(np.clip(imu[:, 6] / np.linalg.norm(imu[:, 4:7], axis=1), -1, 1)))
    print("\nIMU self-check: tilt from level reached %.0f deg; gyro-predicted vs measured gravity "
          "differs median %.1f deg, max %.1f deg (small = gyro signs/scale OK; with flipped signs it "
          "grows to ~2x the tilt)" % (tilt.max(), np.median(errs), errs.max()))

    # --- camera rotation between consecutive frames
    clahe = cv2.createCLAHE(2.0, (8, 8))
    rows = []
    n_tracked = []
    prev_t, prev = left[0][0], clahe.apply(left[0][1])
    for t, img in left[1:]:
        cur = clahe.apply(img)
        p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 10)
        if p0 is None or len(p0) < 20:
            n_tracked.append(0)
            prev_t, prev = t, cur
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
        good = st.ravel() == 1
        n_tracked.append(int(good.sum()))
        if good.sum() >= 30 and a.rotation_only:
            # pure-rotation fit on bearing vectors (b_cur = Rc b_prev), robust IRLS: the hall is
            # metres deep and the bench moves centimetres between frames, so parallax is small,
            # and this is far less noisy than an essential matrix at 15 Hz
            Kinv = np.linalg.inv(K)
            def bear(p):
                b = np.hstack([p.reshape(-1, 2), np.ones((len(p), 1))]) @ Kinv.T
                return b / np.linalg.norm(b, axis=1, keepdims=True)
            b0, b1 = bear(p0[good]), bear(p1[good])
            wts = np.ones(len(b0))
            for _ in range(5):
                U, _, Vt = np.linalg.svd((b0 * wts[:, None]).T @ b1)
                D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
                Rc = Vt.T @ D @ U.T
                res = np.linalg.norm(b1 - b0 @ Rc.T, axis=1) * K[0, 0]  # pixels
                wts = np.where(res < 1.0, 1.0, 1.0 / np.maximum(res, 1e-9))  # Huber, 1 px
            n_in = int((res < 2.0).sum())
            if n_in >= 25:
                w_cam = rotvec(Rc.T) / (t - prev_t)
                rows.append((0.5 * (t + prev_t), prev_t, t, *w_cam, n_in))
        elif good.sum() >= 30:
            E, inl = cv2.findEssentialMat(p0[good], p1[good], K, cv2.RANSAC, 0.999, 1.0)
            if E is not None and E.shape == (3, 3):
                n_in, Rc, _, _ = cv2.recoverPose(E, p0[good], p1[good], K, mask=inl)
                if n_in >= 25:
                    # recoverPose: x_cur = Rc x_prev  ->  camera body rotation = Rc^T (in cam frame)
                    w_cam = rotvec(Rc.T) / (t - prev_t)
                    rows.append((0.5 * (t + prev_t), prev_t, t, *w_cam, n_in))
        prev_t, prev = t, cur
    rows = np.array(rows)
    n_tracked = np.array(n_tracked)
    print("\nTracking: KLT keeps median %d corners frame to frame (10th pct %d); %d of %d frame pairs "
          "gave a usable rotation" % (np.median(n_tracked), np.percentile(n_tracked, 10), len(rows), len(left) - 1))

    def imu_in_cam(offset):
        out = []
        for tm, t0, t1 in rows[:, :3]:
            out.append(R_ci @ gyro_rotation(imu, t0 + offset, t1 + offset) / (t1 - t0))
        return np.array(out)

    cam = rows[:, 3:6]
    moving = np.linalg.norm(cam, axis=1) > a.min_rate

    def kabsch(G, C):
        """Rotation R minimising |C - R G| (rows are vectors)."""
        U, _, Vt = np.linalg.svd(G.T @ C)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        return Vt.T @ D @ U.T

    def gyro_rates(offset):  # IMU-frame rotation rate over each frame interval, shifted by offset
        return np.array([gyro_rotation(imu, t0 + offset, t1 + offset) / (t1 - t0) for _, t0, t1 in rows[:, :3]])

    def fit(offset, solve_rot):
        G = gyro_rates(offset)
        R = kabsch(G[moving], cam[moving]) if solve_rot else R_ci
        g = G @ R.T
        return np.mean(np.linalg.norm(g[moving] - cam[moving], axis=1) ** 2), R, g

    def best_offset(solve_rot):
        coarse = np.arange(-0.15, 0.1501, 0.005)
        e = [fit(o, solve_rot)[0] for o in coarse]
        o0 = coarse[int(np.argmin(e))]
        fine = np.arange(o0 - 0.006, o0 + 0.00601, 0.0005)
        e = np.array([fit(o, solve_rot)[0] for o in fine])
        k = int(np.argmin(e))
        if 0 < k < len(fine) - 1:  # parabola through the minimum and its neighbours
            d = e[k - 1] - 2 * e[k] + e[k + 1]
            o = fine[k] + (0.5 * 0.0005 * (e[k - 1] - e[k + 1]) / d if d > 0 else 0)
        else:
            o = fine[k]
        return (o,) + fit(o, solve_rot)

    print("\nCamera vs gyro (rotation rates in the camera frame, %d moving frame pairs):" % moving.sum())
    off, err, R_used, g = best_offset(False)
    print("  with the recording's T_cam_imu rotation: IMU time shift %+.1f ms, rms mismatch %.3f rad/s" % (
        off * 1e3, err ** 0.5))
    if a.solve_rotation:
        off, err, R_used, g = best_offset(True)
        dang = np.degrees(np.linalg.norm(rotvec(R_used @ R_ci.T)))
        print("  rotation solved too:             IMU time shift %+.1f ms, rms mismatch %.3f rad/s" % (
            off * 1e3, err ** 0.5))
        print("  solved T_cam_imu rotation (camera from /fmu_imu FLU), %.1f deg from the recording's:" % dang)
        for r in R_used:
            print("    - [%s]" % ", ".join("%+.4f" % v for v in r))
        # half-width of the residual bowl: how well the shift is pinned
        e0 = err
        for d in np.arange(0.0005, 0.03, 0.0005):
            if min(fit(off - d, True)[0], fit(off + d, True)[0]) > 1.1 * e0:
                print("  shift pinned to about +-%.1f ms (residual +10 %%)" % (d * 1e3))
                break
    if a.solve_rotation:
        full = moving.copy()
        halves = []
        for h in (0, 1):
            moving[:] = full
            idx = np.flatnonzero(full)
            moving[idx[:len(idx) // 2] if h else idx[len(idx) // 2:]] = False
            halves.append(best_offset(True)[0])
        moving[:] = full
        print("  each half of the recording alone: %+.1f / %+.1f ms" % (halves[0] * 1e3, halves[1] * 1e3))
    print("  => timeshift_cam_imu / calib_cam_timeoffset (t_imu = t_cam + shift): %+.4f s" % off)
    for i, ax in enumerate("xyz"):
        c = cam[moving, i]
        gi = g[moving, i]
        slope = np.dot(c, gi) / max(np.dot(gi, gi), 1e-9)
        r = np.corrcoef(c, gi)[0, 1] if moving.sum() > 3 else float("nan")
        print("  cam %s (%s): correlation %+.2f, camera = %.2f x gyro" % (
            ax, ["right", "down", "forward"][i], r, slope))
    print("  camera rate magnitude median %.3f rad/s" % np.median(np.linalg.norm(cam[moving], axis=1)))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        t0 = rows[0, 0]
        for i, name in enumerate(["x (right)", "y (down)", "z (forward)"]):
            axs[i].plot(rows[:, 0] - t0, g[:, i], label="gyro, rotated into camera frame, shifted %+.0f ms" % (off * 1e3))
            axs[i].plot(rows[:, 0] - t0, cam[:, i], ".", ms=3, label="camera (%s)" % ("rotation-only fit" if a.rotation_only else "essential matrix"))
            axs[i].set_ylabel("rate %s\nrad/s" % name)
            axs[i].grid(alpha=0.3)
        axs[0].legend(loc="upper right", fontsize=8)
        tl = np.array([t for t, _ in left[1:]]) - t0
        axs[3].plot(tl, n_tracked, lw=1)
        axs[3].set_ylabel("corners kept\nframe to frame")
        axs[3].set_xlabel("time (s)")
        axs[3].grid(alpha=0.3)
        fig.suptitle(os.path.basename(a.bag.rstrip("/")))
        fig.tight_layout()
        fig.savefig(a.plot, dpi=90)
        print("plot:", a.plot)


if __name__ == "__main__":
    sys.exit(main())
