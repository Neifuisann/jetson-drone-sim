#!/usr/bin/env python3
"""Belly-camera optical flow on the Jetson host: track the floor in the belly camera and send each frame's floor
motion to pos_supervisor.py, which turns it into a body-frame velocity for PX4 EKF2 (docs/vio-px4.md, "Belly camera
velocity").

  python3 belly_flow.py [--port 5612] [--size 640x360] [--udp 127.0.0.1:14670]
                        [--log-dir ~/drone_ws/data/belly_flow] [--stats /run/lock/belly_flow.json]

Started by belly_cam.sh (BELLY_FLOW=1), which feeds it grey 640x360 frames at 15 fps over GDP/TCP on 127.0.0.1:5612: the camera can be opened
by one process only, and the MJPEG is already decoded in hardware there for the video link.
Runs on the host Python 3.6 (OpenCV 4.1.1 with GStreamer), not in Docker; the supervisor runs in Docker with host
networking, so UDP on 127.0.0.1 reaches it.

What it sends, one JSON packet per frame: t (Jetson wall clock when the frame arrived), dt (since the previous
frame), dx, dy, dyaw (rigid floor motion previous -> this frame in "unit height" floor units of a 150 deg equidistant
lens model, NaN when lost), nin (RANSAC inliers). No gyro, height or scale here: pos_supervisor.py has the FC's gyro
and rangefinder and applies belly_calib.json (lens gain from the gyro, camera->body rotation, lever).
Why each default is what it is (all measured offline on log142, 2026-12-12, real/laptop/belly_track.py):
  640x360    the resolution belly_calib.json was fitted at; 6.5 ms/frame on the Nano (1 core at 1.48 GHz),
             320x180 is 2.3 ms but has 12 % fewer inliers on the same floor.
  keyframe   tracked against a keyframe, renewed after 0.5 s, 15 deg or < 40 inliers: fewer random-walk steps
             than frame-to-frame, short enough that KLT keeps 97-100 % of frames at 1.1-1.4 m height.
  mask       legs and the antenna wire in the lower corners move with the drone and are cut out.
  nice 5     OpenVINS and the supervisor come first.
  cv-threads 1 (default since 2026-12-16): avoids OpenCV multi-thread spin-wait oversubscription on the
             4-core Jetson Nano (~4.4x lower total CPU time on real flight video, exact same tracking).
"""
import argparse
import collections
import json
import math
import os
import socket
import sys
import time

import cv2
import numpy as np

W, H = 640, 360


def mask_img(w, h):
    m = np.full((h, w), 255, np.uint8)
    sx, sy = w / 640.0, h / 360.0
    for (x0, y0, x1, y1) in ((95, 185, 225, 360), (470, 205, 640, 360), (0, 0, 640, 4)):
        cv2.rectangle(m, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), 0, -1)
    return m


def rays_xy(pts, w, h):
    """image points -> floor coords per unit height, 150 deg equidistant model (the frame belly_calib.json uses)."""
    f = (w / 2.0) / math.radians(75)
    max_th = math.radians(70)
    dx = pts[:, 0] - (w / 2.0 - 0.5)
    dy = pts[:, 1] - (h / 2.0 - 0.5)
    r = np.hypot(dx, dy)
    th = r / f
    ok = th < max_th
    t = np.tan(np.minimum(th, max_th))
    # Algebraically identical to [t*cos(atan2(dy,dx)), t*sin(atan2(dy,dx))] without 3 extra trig passes
    scale = np.where(r > 1e-12, t / np.where(r > 1e-12, r, 1.0), 0.0)
    return np.stack([dx * scale, dy * scale], 1), ok


class Tracker(object):
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.mask = mask_img(w, h)
        self.key_img = self.key_pts = None
        self.key_rays = self.key_ok = None
        self.key_t = 0.0
        self.prev_cur = np.eye(3)
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)  # (cos, sin, tx, ty) for closed-form SE(2) inverse
        self._f = (w / 2.0) / math.radians(75)
        self._cx = w / 2.0 - 0.5
        self._cy = h / 2.0 - 0.5
        self._max_th = math.radians(70)

    def _rays_f32(self, pts):
        dx = pts[:, 0] - self._cx
        dy = pts[:, 1] - self._cy
        r = np.hypot(dx, dy)
        th = r / self._f
        ok = th < self._max_th
        t = np.tan(np.minimum(th, self._max_th))
        scale = np.where(r > 1e-12, t / np.where(r > 1e-12, r, 1.0), 0.0)
        return np.stack([dx * scale, dy * scale], 1).astype(np.float32), ok

    def _new_key(self, g, t):
        self.key_img, self.key_t = g, t
        self.prev_cur = np.eye(3)
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)
        self.key_pts = cv2.goodFeaturesToTrack(g, 250, 0.01, 8, mask=self.mask, blockSize=5)
        if self.key_pts is not None and len(self.key_pts) > 0:
            self.key_rays, self.key_ok = self._rays_f32(self.key_pts.reshape(-1, 2))
        else:
            self.key_rays = self.key_ok = None

    def step(self, g, t):
        """returns (dx, dy, dyaw, nin) previous frame -> this frame, NaNs when lost or on the first frame."""
        if self.key_img is None:
            self._new_key(g, t)
            return float("nan"), float("nan"), float("nan"), 0
        cur_pose, nin = None, 0
        if self.key_pts is not None and len(self.key_pts) >= 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.key_img, g, self.key_pts, None, winSize=(21, 21), maxLevel=4)
            st = st.ravel() == 1
            if int(st.sum()) >= 12:
                b, okb = self._rays_f32(nxt[st].reshape(-1, 2))
                a = self.key_rays[st]
                k = self.key_ok[st] & okb
                if int(k.sum()) >= 12:
                    M, inl = cv2.estimateAffinePartial2D(b[k], a[k],
                                                         method=cv2.RANSAC, ransacReprojThreshold=0.01,
                                                         maxIters=500, confidence=0.99)
                    if M is not None:
                        nin = int(inl.sum())
                        s = math.hypot(M[0, 0], M[1, 0])
                        if nin >= 12 and 0.9 < s < 1.1:
                            cur_pose = (float(M[0, 0]) / s, float(M[1, 0]) / s, float(M[0, 2]), float(M[1, 2]))
        if cur_pose is None:
            self._new_key(g, t)
            return float("nan"), float("nan"), float("nan"), nin
        c0, s0, x0, y0 = self._prev_pose
        c1, s1, x1, y1 = cur_pose
        dx_ = x1 - x0
        dy_ = y1 - y0
        step_x = c0 * dx_ + s0 * dy_
        step_y = -s0 * dx_ + c0 * dy_
        step_yaw = math.atan2(c0 * s1 - s0 * c1, c0 * c1 + s0 * s1)
        self._prev_pose = cur_pose
        if (t - self.key_t > 0.5) or (t < self.key_t) or abs(math.atan2(s1, c1)) > math.radians(15) or nin < 40:
            self._new_key(g, t)
        return float(step_x), float(step_y), float(step_yaw), nin


def open_log(d, keep=10):
    try:
        os.makedirs(d)
    except OSError:
        pass
    old = sorted(f for f in os.listdir(d) if f.startswith("belly_flow_") and f.endswith(".csv"))
    for f in old[:max(0, len(old) - keep + 1)]:
        try:
            os.remove(os.path.join(d, f))
        except OSError:
            pass
    p = os.path.join(d, time.strftime("belly_flow_%Y%m%d_%H%M%S.csv"))
    fo = open(p, "w")
    fo.write("t,dt,dx,dy,dyaw,nin,proc_ms\n")
    return fo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5612, help="belly_cam.sh's tcpserversink (GDP)")
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--udp", default="127.0.0.1:14670")
    ap.add_argument("--log-dir", default=os.path.expanduser("~/drone_ws/data/belly_flow"))
    ap.add_argument("--stats", default="/run/lock/belly_flow.json")
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (bench tests)")
    ap.add_argument("--cv-threads", type=int, default=1,
                    help="OpenCV worker threads (default 1: avoids 4-core spin-wait on Jetson Nano; 0 = OpenCV default)")
    a = ap.parse_args()
    if a.cv_threads > 0:
        cv2.setNumThreads(a.cv_threads)
    try:
        os.nice(5)
    except OSError:
        pass
    w, h = [int(v) for v in a.size.split("x")]
    host, port = a.udp.rsplit(":", 1)
    dst = (host, int(port))
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pipe = ("tcpclientsrc host=127.0.0.1 port=%d ! gdpdepay ! video/x-raw,format=GRAY8,width=%d,height=%d "
            "! appsink drop=true max-buffers=2 sync=false" % (a.port, w, h))
    while True:
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            break
        print("belly_flow: no stream on 127.0.0.1:%d yet (belly_cam.sh with BELLY_FLOW=1)" % a.port, flush=True)
        time.sleep(3)
    if not cap.isOpened():
        print("belly_flow: cannot open %s" % pipe, flush=True)
        sys.exit(1)
    print("belly_flow: 127.0.0.1:%d -> udp %s:%d" % (a.port, dst[0], dst[1]), flush=True)
    tr = Tracker(w, h)
    log = open_log(a.log_dir)
    prev_m = None
    n = 0
    win = collections.deque(maxlen=300)  # (t_m, tracked, nin, proc_ms)
    last_stats_m = 0.0
    try:
        os.makedirs(os.path.dirname(a.stats))
    except OSError:
        pass
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            print("belly_flow: stream ended", flush=True)
            sys.exit(2)
        t = time.time()
        p0 = time.monotonic()
        g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if g.shape[1] != w or g.shape[0] != h:
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
        dx, dy, dyaw, nin = tr.step(g, p0)
        proc = (time.monotonic() - p0) * 1e3
        dt = max(0.0, p0 - prev_m) if prev_m is not None else 0.0
        prev_m = p0
        pkt = {"t": t, "dt": dt, "dx": dx, "dy": dy, "dyaw": dyaw, "nin": nin, "seq": n}
        try:
            sk.sendto(json.dumps(pkt).encode(), dst)
        except OSError:
            pass
        log.write("%.4f,%.4f,%.6f,%.6f,%.6f,%d,%.1f\n" % (t, dt, dx, dy, dyaw, nin, proc))
        win.append((p0, math.isfinite(dx), nin, proc))
        n += 1
        if p0 - last_stats_m >= 1.0:
            last_stats_m = p0
            log.flush()
            rec = [x for x in win if p0 - x[0] < 5.0]
            pr = sorted(x[3] for x in rec)
            st = {"t": t, "fps": (len(rec) - 1) / max(1e-3, rec[-1][0] - rec[0][0]) if len(rec) > 1 else 0.0,
                  "tracked": sum(1 for x in rec if x[1]) / float(max(1, len(rec))),
                  "nin_med": float(np.median([x[2] for x in rec])) if rec else 0.0,
                  "proc_ms_p50": pr[len(pr) // 2] if pr else 0.0,
                  "proc_ms_p95": pr[int(len(pr) * 0.95)] if pr else 0.0, "frames": n}
            try:
                with open(a.stats + ".tmp", "w") as fo:
                    json.dump(st, fo)
                os.rename(a.stats + ".tmp", a.stats)
            except OSError:
                pass
        if a.frames and n >= a.frames:
            break


if __name__ == "__main__":
    main()
