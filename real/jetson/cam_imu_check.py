#!/usr/bin/env python3
"""Does the camera agree with the IMU? Offline check of a bench recording (vio_bench.sh --record).

  source /opt/ros/jazzy/setup.bash
  python3 real/jetson/cam_imu_check.py data_bench/rec_<time> [--plot out.png]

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
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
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
    a = ap.parse_args()

    imu, left = read_bag(a.bag)
    R_ci, K = load_calib(a.bag)
    print("IMU %d msgs (%.0f Hz), left IR %d frames (%.1f Hz), %.1f s" % (
        len(imu), len(imu) / (imu[-1, 0] - imu[0, 0]), len(left), len(left) / (left[-1][0] - left[0][0]),
        imu[-1, 0] - imu[0, 0]))
    print("T_cam_imu rotation:\n", np.round(R_ci, 3))

    # --- IMU alone: gyro-propagated gravity vs measured accel (sign/scale of the gyro)
    g0 = imu[:20, 4:7].mean(0)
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
        if good.sum() >= 30:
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
    moving = np.linalg.norm(cam, axis=1) > 0.05
    best = None
    for off in np.arange(-0.15, 0.1501, 0.005):
        g = imu_in_cam(off)
        err = np.median(np.linalg.norm(g[moving] - cam[moving], axis=1)) if moving.any() else 0
        if best is None or err < best[1]:
            best = (off, err, g)
    off, err, g = best
    print("\nCamera vs gyro (rotation rates in the camera frame, %d moving frame pairs):" % moving.sum())
    print("  best time shift of the IMU: %+.0f ms (IMU stamps %s the camera's)" % (
        off * 1e3, "behind" if off > 0 else "ahead of"))
    for i, ax in enumerate("xyz"):
        c = cam[moving, i]
        gi = g[moving, i]
        slope = np.dot(c, gi) / max(np.dot(gi, gi), 1e-9)
        r = np.corrcoef(c, gi)[0, 1] if moving.sum() > 3 else float("nan")
        print("  cam %s (%s): correlation %+.2f, camera = %.2f x gyro" % (
            ax, ["right", "down", "forward"][i], r, slope))
    print("  median mismatch %.3f rad/s (camera rate magnitude median %.3f rad/s)" % (
        err, np.median(np.linalg.norm(cam[moving], axis=1)) if moving.any() else 0))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        t0 = rows[0, 0]
        for i, name in enumerate(["x (right)", "y (down)", "z (forward)"]):
            axs[i].plot(rows[:, 0] - t0, g[:, i], label="gyro, rotated into camera frame, shifted %+.0f ms" % (off * 1e3))
            axs[i].plot(rows[:, 0] - t0, cam[:, i], ".", ms=3, label="camera (essential matrix)")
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
