"""Belly-camera velocity for pos_supervisor.py: belly_flow.py's per-frame floor motion + FC gyro + rangefinder
-> body-frame (FRD) velocity for /fmu/in/vehicle_visual_odometry (docs/vio-px4.md, "Belly camera velocity").

Python 3.6 + numpy only. Every number below was measured offline on log142 (2026-12-12,
real/laptop/belly_flow_eval.py -> belly_calib.json):
  k, Ag, Q   lens gain over the 150 deg model (1.33 = ~113 deg FOV), how roll/pitch rates move the image (removed
             with the FC gyro), and the camera -> body rotation. Fitted from gyro-driven image motion, not from
             the FC's velocity.
  lever_wz   the camera's nadir is ~0.22 m from the rotation centre: a yaw turn reads as wz x lever and is removed
             (in turns the error fell from 0.084 to 0.045 m/s median).
  lat_s 0.06 frame arrival on the Jetson is later than exposure (USB + decode + shm). The measurement is moved to
             "now" with the EKF's own velocity change over that delay, so the exact value matters little.
  avg_s 0.25 frames averaged per output: 10 Hz output, 3-4 frames each at belly_cam.sh's 15 fps (was 0.2 s,
             which held only 2-3 frames and falsely tripped good < 0.6 on 101 ticks in log145 and high-nin
             moving frames in log0/log13 when one frame hit dt > 0.15 s). Since 2026-12-18 (log30 yaw-turn
             audit), frames inside avg_s are recency-weighted (3.5x newest -> 1.0x oldest, cutting window
             lag from 140 ms to 80 ms) and gyro-derotated across ft -> newest -> now when |wz| >= 0.05 rad/s
             so yaw turns do not smear body-frame velocity. Valid frame dt ceiling raised to 0.22 s
             (log145 p99 = 0.198 s, recovering 273 valid frames). Acquisition requires nin_med >= 25
             (blocking cold-start onto featureless white floors, log27: 0 false sends), while a recent
             strong lock (<= 3.0 s) bridges smooth-tile dips down to soft_min_nin = 20 with good >= 0.65
             at 1.45x std inflation ("ok soft", never refreshes strong lock; log31 2026-12-18 with the
             160-corner FB+NCC+MAD belly_flow.py: 20 <= nin < 25 moving median error 0.105 m/s vs 0.118 m/s
             for 25-34, recovering 214/220 dim-hallway tracking-weak ticks).
  frame time each packet says how long after the previous one it arrived. The pictures themselves come every 2 camera periods
             (belly_cam.sh: 15 of 30 fps), and mostly only the arrival jitters: 9-29 % of the flown frames came a period early
             or late although the floor had moved for 2. Dividing by the arrival time read such a frame 1.9x or 0.65x, and the
             mean of the pairs about 4 % high. So up to 2.9 periods count as one step of 2 (true for 99 % of them); above that a
             picture may really have been left out (18 % at 3-3.5 periods, about half at 3.5-4.5), and the frame gets the whole
             number of steps that fits the last clear frame (<= 0.4 s old) best, or its arrival time if there is none. When
             the usual interval (median of 31) is not within 15 % of 2 periods (another camera rate, an overloaded Jetson), the
             rounded arrival time is used as before.
  async log  CSV writes run on a background daemon thread so SD card dirty-page writeback never stalls
             pos_supervisor.py's 10 Hz EV tick (docs/gotchas.md).
  std 0.12 m/s + 10 % of speed (1.25x when 25 <= nin_med < 35, 1.45x when soft 20 <= nin_med < 25):
             offline error median 0.042, p95 0.13 m/s.
  gate       never send a velocity further than min(0.4 m/s, 2.5 x its own sigma) from the EKF's. PX4 gates at
             EKF2_EVV_GATE 3 sigma of (our variance + its own), so what we send always passes; PX4 resets its
             velocity to the vision value after 1 s of rejected fusion (ev_vel_control.cpp: the log67 crash path,
             0.24 m/s step), and that can then not happen. Once withheld for disagreeing, it stays withheld for
             1 s and resumes only under 0.7 x the gate, so it does not flicker on and off.
  h 0.12-3.0 m  was 0.3 m until 2026-12-12: log145 then had no velocity source at touchdown (PB04 flow rejected
             at 0.20 m) and the EKF slid 1.38 m on the floor at 0.5 m/s. The tracker holds 25-160 inliers at
             0.23-0.31 m and reads 0.00 +- 0.03 m/s sitting on the floor. Above 3 m untested.
  ground     set by pos_supervisor.py while landing low (Land below 0.5 m) or on the ground after a flight. The
             gate then opens to --belly-ground-gate 1.0 m/s: down there the camera is right and the EKF is the
             one that drifts (log145). PX4 may reset its velocity to ours after 1 s of rejection; on the floor
             that reset to ~0 is wanted.
  tilt < 25 deg  floor model assumes a level camera; the error is height x tilt rate, removed by Ag only for small tilts.
  yaw blink      during controlled yaw turns (0.20 <= |wz| <= 1.20 rad/s, tilt <= 15 deg), peripheral KLT features exit
                 the FOV faster and nin_med transiently dips to 18-24 with good >= 0.75 (log27 +353 deg spin: 49/191
                 = 25.7 % blinks, 40/49 with nin 18-24 and good=1.00 right across MTF-01's +2.61 m/s spike). While a
                 recent nin >= min_nin lock exists (<= 1.5 s), accept 18 <= nin_med < 25 with 1.6x std inflation
                 ("ok yaw", EKF-gated); on brief frames-stale or good >= 0.50 dips (<= 0.35 s, speed <= 0.60 m/s),
                 gyro-de-rotate the last measured velocity by integrated wz with inflated std ("ok yaw hold",
                 clamped and EKF-gated, never chaining). Safe on straight/white-floor NaN (|wz| < 0.20 or good < 0.50).
Turned off when the flag file (default /data/.belly_vel = ~/drone_ws/data/.belly_vel on the host) holds 0.
  --online-cal   opt-in (default OFF until flight-tested) causal 2-state chi-squared-gated RLS calibrator
                 (`BellyOnlineCalibrator`: [s_cos, s_sin], s in [0.80, 1.20], |dtheta| <= 15 deg, updated
                 only when ||v_ekf|| >= 0.25 m/s, h >= 0.50 m, tilt <= 15 deg). Cuts moving belly RMS by
                 ~10-12% causally across real Dec 19 flights F9/F10/F11 (compensating ~-5..-6 deg mount yaw
                 & ~3% lens scale drift without changing belly_calib.json).
"""
import argparse
import collections
import json
import math
import os
import threading
import time

import numpy as np


class _AsyncTextWriter(object):
    """Non-blocking background CSV writer so SD card writeback never stalls pos_supervisor's EV tick."""

    def __init__(self, path, header):
        self._f = open(path, "w")
        try:
            if header:
                self._f.write(header)
                self._f.flush()
        except OSError:
            try:
                self._f.close()
            except OSError:
                pass
            raise
        self._q = collections.deque(maxlen=4000)
        self._ev = threading.Event()
        self._closed = False
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def write(self, line):
        if not self._closed:
            self._q.append(line)
            self._ev.set()

    def _run(self):
        try:
            while not self._closed or self._q:
                if not self._q and not self._closed:
                    self._ev.wait(0.5)
                    self._ev.clear()
                batch = []
                while self._q and len(batch) < 256:
                    try:
                        batch.append(self._q.popleft())
                    except IndexError:
                        break
                if batch:
                    try:
                        self._f.write("".join(batch))
                        self._f.flush()
                    except (OSError, ValueError):
                        pass
        finally:
            try:
                self._f.close()
            except OSError:
                pass

    def close(self):
        self._closed = True
        self._ev.set()
        self._thr.join(timeout=2.0)


def r_from_q(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])


def _median_int(vals):
    """Exact int(np.median(vals)) on small lists without numpy array allocation."""
    n = len(vals)
    if n == 0:
        return 0
    if n == 1:
        return int(vals[0])
    if n == 2:
        return int(0.5 * (vals[0] + vals[1]))
    vals.sort()
    m = n >> 1
    return int(vals[m]) if (n & 1) else int(0.5 * (vals[m - 1] + vals[m]))


class BellyOnlineCalibrator(object):
    """2-state chi-squared-gated causal RLS calibrator for belly velocity scale + mount yaw.

    Models v_ekf_body ~= [[s_cos, -s_sin], [s_sin, s_cos]] @ v_belly_body with:
      - s = hypot(s_cos, s_sin) clamped to [0.80, 1.20]
      - dtheta = atan2(s_sin, s_cos) clamped to [-15 deg, +15 deg]
      - Active ONLY when ||v_ekf|| >= 0.25 m/s, h >= 0.50 m, tilt <= 15 deg
      - Chi-squared outlier rejection (d2 > 9.21 = chi2 2-DoF 99%) + Student-t (nu=4) soft weight
      - Joseph-form 2x2 symmetric PD covariance with slow forgetting (lam=0.996) on valid updates only.
    Python 3.6.9 + NumPy only.
    """

    def __init__(
        self,
        s_min=0.80,
        s_max=1.20,
        theta_max_deg=15.0,
        min_speed=0.25,
        min_h=0.50,
        max_tilt_deg=15.0,
        p0=0.10,
        r_std=0.09,
        chi2_gate=9.21,
        forgetting=0.996,
        nu=4.0,
    ):
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.theta_max = math.radians(float(theta_max_deg))
        self.min_speed = float(min_speed)
        self.min_h = float(min_h)
        self.max_tilt = math.radians(float(max_tilt_deg))
        self.p0 = max(1e-4, float(p0))
        self.r_std = max(1e-3, float(r_std))
        self.chi2_gate = max(1.0, float(chi2_gate))
        self.forgetting = max(0.90, min(1.0, float(forgetting)))
        self.nu = max(1.0, float(nu))
        self.reset()

    def reset(self):
        self.s_cos = 1.0
        self.s_sin = 0.0
        self.P = np.array([[self.p0, 0.0], [0.0, self.p0]], dtype=np.float64)
        self.n_updates = 0
        self.n_rejected = 0

    @property
    def scale(self):
        return math.hypot(self.s_cos, self.s_sin)

    @property
    def theta_rad(self):
        return math.atan2(self.s_sin, self.s_cos)

    @property
    def theta_deg(self):
        return math.degrees(self.theta_rad)

    def apply(self, vf, vr):
        """Causally calibrate body-FRD velocity (vf, vr) using current [s_cos, s_sin]."""
        vf_f, vr_f = float(vf), float(vr)
        if not (math.isfinite(vf_f) and math.isfinite(vr_f)):
            return vf_f, vr_f
        return (self.s_cos * vf_f - self.s_sin * vr_f,
                self.s_sin * vf_f + self.s_cos * vr_f)

    def _clamp(self):
        if not (math.isfinite(self.s_cos) and math.isfinite(self.s_sin)):
            self.s_cos, self.s_sin = 1.0, 0.0
            return
        s = math.hypot(self.s_cos, self.s_sin)
        th = math.atan2(self.s_sin, self.s_cos)
        s = max(self.s_min, min(self.s_max, s))
        th = max(-self.theta_max, min(self.theta_max, th))
        self.s_cos = s * math.cos(th)
        self.s_sin = s * math.sin(th)

    MAX_ABS_VEL = 15.0   # m/s physical sanity ceiling before any squaring
    MAX_H = 50.0         # m physical height ceiling
    MAX_REF_SPEED = 4.0  # m/s max EKF reference speed for online calibration
    MIN_BELLY_SPEED = 0.15
    MAX_BELLY_SPEED = 4.5
    RATIO_MIN = 0.65     # min ||v_ekf|| / ||v_belly||
    RATIO_MAX = 1.50     # max ||v_ekf|| / ||v_belly||
    MAX_STEP = 0.04      # max single-tick |delta s_cos|, |delta s_sin| (cold-start spike guard)

    def update(self, vf, vr, ef, er, h=1.0, tilt_rad=0.0):
        """Chi-squared-gated causal RLS update from raw belly (vf, vr) vs EKF (ef, er). Returns True if updated."""
        try:
            vf_f, vr_f = float(vf), float(vr)
            ef_f, er_f = float(ef), float(er)
            h_f, tilt_f = float(h), abs(float(tilt_rad))
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(vf_f) and math.isfinite(vr_f) and math.isfinite(ef_f)
                and math.isfinite(er_f) and math.isfinite(h_f) and math.isfinite(tilt_f)):
            return False
        # Strict physical bounds BEFORE any squaring or matrix math (prevents OverflowError / state poison)
        if (abs(vf_f) > self.MAX_ABS_VEL or abs(vr_f) > self.MAX_ABS_VEL
                or abs(ef_f) > self.MAX_ABS_VEL or abs(er_f) > self.MAX_ABS_VEL
                or not (0.0 < h_f <= self.MAX_H) or tilt_f > math.pi):
            self.n_rejected += 1
            return False
        spd_ekf = math.hypot(ef_f, er_f)
        spd_b = math.hypot(vf_f, vr_f)
        if (spd_ekf < self.min_speed or spd_ekf > self.MAX_REF_SPEED
                or spd_b < self.MIN_BELLY_SPEED or spd_b > self.MAX_BELLY_SPEED
                or h_f < self.min_h or tilt_f > self.max_tilt):
            return False
        ratio = spd_ekf / spd_b
        if ratio < self.RATIO_MIN or ratio > self.RATIO_MAX:
            self.n_rejected += 1
            return False

        # H = [[vf, -vr], [vr, vf]], z = [ef, er]
        H = np.array([[vf_f, -vr_f], [vr_f, vf_f]], dtype=np.float64)
        pred_f = self.s_cos * vf_f - self.s_sin * vr_f
        pred_r = self.s_sin * vf_f + self.s_cos * vr_f
        y = np.array([ef_f - pred_f, er_f - pred_r], dtype=np.float64)

        P_pred = self.P / self.forgetting
        # Cap covariance growth so long periods never blow up P
        tr_p = float(P_pred[0, 0] + P_pred[1, 1])
        if tr_p > 0.50:
            P_pred = P_pred * (0.50 / tr_p)

        r2 = (self.r_std + 0.04 * spd_ekf) ** 2
        R = np.array([[r2, 0.0], [0.0, r2]], dtype=np.float64)
        S = H.dot(P_pred).dot(H.T) + R
        det = float(S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0])
        if not math.isfinite(det) or det <= 1e-12:
            self.n_rejected += 1
            return False
        inv_d = 1.0 / det
        S_inv = np.array([[S[1, 1] * inv_d, -S[0, 1] * inv_d],
                          [-S[1, 0] * inv_d, S[0, 0] * inv_d]], dtype=np.float64)
        d2 = float(y.dot(S_inv).dot(y))
        if not math.isfinite(d2) or d2 < 0.0 or d2 > self.chi2_gate:
            self.n_rejected += 1
            return False

        # Student-t (nu=4, dim=2) soft downweighting of sub-gate noisy samples
        w = min(1.0, (self.nu + 2.0) / (self.nu + d2))
        R_eff = R / max(w, 1e-4)
        S_eff = H.dot(P_pred).dot(H.T) + R_eff
        det_e = float(S_eff[0, 0] * S_eff[1, 1] - S_eff[0, 1] * S_eff[1, 0])
        if not math.isfinite(det_e) or det_e <= 1e-12:
            self.n_rejected += 1
            return False
        inv_de = 1.0 / det_e
        S_eff_inv = np.array([[S_eff[1, 1] * inv_de, -S_eff[0, 1] * inv_de],
                              [-S_eff[1, 0] * inv_de, S_eff[0, 0] * inv_de]], dtype=np.float64)
        K = P_pred.dot(H.T).dot(S_eff_inv)
        step = K.dot(y)
        if not np.all(np.isfinite(step)):
            self.n_rejected += 1
            return False
        # Cold-start single-spike defense: cap single-tick |delta s_cos|, |delta s_sin| <= 0.04
        max_st = max(abs(float(step[0])), abs(float(step[1])))
        if max_st > self.MAX_STEP:
            alpha = self.MAX_STEP / max_st
            K = K * alpha
            step = step * alpha
        self.s_cos += float(step[0])
        self.s_sin += float(step[1])
        self._clamp()

        I_KH = np.eye(2, dtype=np.float64) - K.dot(H)
        P_new = I_KH.dot(P_pred).dot(I_KH.T) + K.dot(R_eff).dot(K.T)
        P_new = 0.5 * (P_new + P_new.T)
        # Ensure strict 2x2 PD
        if not np.all(np.isfinite(P_new)) or P_new[0, 0] < 1e-7 or P_new[1, 1] < 1e-7:
            P_new = np.array([[self.p0, 0.0], [0.0, self.p0]], dtype=np.float64)
        self.P = P_new
        self.n_updates += 1
        return True

    def snapshot(self):
        return {
            "s_cos": round(self.s_cos, 5),
            "s_sin": round(self.s_sin, 5),
            "scale": round(self.scale, 4),
            "theta_deg": round(self.theta_deg, 2),
            "n_updates": int(self.n_updates),
            "n_rejected": int(self.n_rejected),
        }


class BellyVel(object):
    def __init__(self, calib_path, flag_path=None, enabled=True, lat_s=0.06, avg_s=0.25, gate=0.4,
                 h_min=0.12, h_max=3.0, tilt_max_deg=25.0, std0=0.12, cam_above_rng=0.0, log_path=None, fps=30, flow_fps=15,
                 ground_gate=1.0, dt_max=0.22, min_nin=25, min_good=0.50,
                 soft_min_nin=20, soft_min_good=0.65, soft_hold_s=3.0,
                 yaw_min_nin=16, yaw_min_good=0.75, yaw_wz_min=0.20, yaw_wz_max=1.20,
                 yaw_tilt_max_deg=15.0, yaw_nin_hold_s=1.5, yaw_hold_s=0.35,
                 yaw_hold_max_speed=0.60, yaw_hold_min_good=0.50,
                 online_cal=False):
        with open(calib_path) as f:
            c = json.load(f)
        self.k = float(c["k"])
        self.Ag = np.array(c["Ag"], float)
        self.Q = np.array(c["Q"], float)
        self.lever = np.array(c["lever_wz"], float)
        self.flag_path = flag_path
        self.default_on = bool(enabled)
        self.enabled = bool(enabled)
        self.lat_s, self.avg_s, self.gate = lat_s, avg_s, gate
        self.ground_gate = ground_gate
        self.dt_max = float(dt_max)
        self.min_nin = int(min_nin)
        self.min_good = float(min_good)
        self.soft_min_nin = int(soft_min_nin)
        self.soft_min_good = float(soft_min_good)
        self.soft_hold_s = float(soft_hold_s)
        self.yaw_min_nin = int(yaw_min_nin)
        self.yaw_min_good = float(yaw_min_good)
        self.yaw_wz_min = float(yaw_wz_min)
        self.yaw_wz_max = float(yaw_wz_max)
        self.yaw_tilt_max = math.radians(float(yaw_tilt_max_deg))
        self.yaw_nin_hold_s = float(yaw_nin_hold_s)
        self.yaw_hold_s = float(yaw_hold_s)
        self.yaw_hold_max_speed = float(yaw_hold_max_speed)
        self.yaw_hold_min_good = float(yaw_hold_min_good)
        self.online_cal = bool(online_cal)
        self.calibrator = BellyOnlineCalibrator()
        self.ground = False   # pos_supervisor.py: landing low / on the floor (see the usage block)
        self.h_min, self.h_max = h_min, h_max
        self.tilt_max = math.radians(tilt_max_deg)
        self.std0 = std0
        self.cam_above_rng = cam_above_rng
        self.fps = fps
        self.flow_fps = float(flow_fps)             # belly_cam.sh FLOW_FPS
        self.dts = collections.deque(maxlen=31)     # arrival intervals, for the usual one
        self._clear = None                          # (t_capture, v) of the last frame whose time step was clear
        self.gyro = collections.deque(maxlen=600)   # (n, gx, gy, gz) body FRD rad/s
        self.ekf = collections.deque(maxlen=300)    # (n, v_body3, hagl, hagl_valid)
        self.frames = collections.deque(maxlen=90)  # (t_capture, vf, vr, nin, good)
        self.R = None
        self.att_t = -1e9
        self.tilt = 0.0
        self.last_flag_check = -1e9
        self.last_rx = -1e9
        self.n_rx = 0
        self.n_used = 0
        self.n_out = 0
        self.why = "no frames"
        self.disagree_t = -1e9
        self.n_disagree = 0
        self._last_ok = None          # (t, vf, vr, sd, frame_ref) of last live measured ok output
        self._last_strong_ok_t = -1e9 # time of last nin_med >= min_nin ok output (caps yaw soft-nin)
        self._last_strong_frame = None
        self.last = None
        self.log = None
        self.flog = None
        if log_path:
            fpath = log_path[:-4] + "_frames.csv" if log_path.endswith(".csv") else (log_path + "_frames.csv")
            try:
                self.flog = _AsyncTextWriter(fpath, "t_capture,vf,vr,gx,gy,gz,h,nin,dt,dt_raw\n")
            except OSError:
                self.flog = None
            try:
                self.log = _AsyncTextWriter(log_path, "t,vf,vr,ekf_f,ekf_r,h,nin_med,good,sent,why\n")
            except OSError:
                self.log = None

    def close(self):
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.flog is not None:
            self.flog.close()
            self.flog = None

    # ---- inputs -------------------------------------------------------------------------------------------
    def on_att(self, n, q_wxyz):
        try:
            qw, qx, qy, qz = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
        except (TypeError, ValueError, IndexError):
            return
        if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
            return
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 < 1e-12:
            return
        inv_n = 1.0 / math.sqrt(n2)
        self.R = r_from_q(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n)
        r22 = float(self.R[2, 2])
        if not math.isfinite(r22):
            self.R = None
            return
        self.tilt = math.acos(max(-1.0, min(1.0, r22)))
        if math.isfinite(float(n)):
            self.att_t = float(n)

    def on_gyro(self, n, gx, gy, gz):
        if math.isfinite(n) and math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz):
            if self.gyro and n < self.gyro[-1][0] - 0.5:
                self.gyro.clear()
            self.gyro.append((float(n), float(gx), float(gy), float(gz)))

    def on_lpos(self, n, vx, vy, vz, hagl, hagl_valid):
        if self.R is None or not (math.isfinite(n) and math.isfinite(vx) and math.isfinite(vy)):
            return
        vb = self.R.T.dot(np.array([vx, vy, vz if math.isfinite(vz) else 0.0]))
        if not np.all(np.isfinite(vb)):
            return
        h_val = float(hagl)
        h_ok = bool(hagl_valid) and math.isfinite(h_val)
        if self.ekf and n < self.ekf[-1][0] - 0.5:
            self.ekf.clear()
        self.ekf.append((float(n), vb, h_val, h_ok))

    def _gyro_mean(self, t0, t1):
        sx = sy = sz = 0.0
        c = 0
        lo = t0 - 0.005
        hi = t1 + 0.005
        for (n, gx, gy, gz) in reversed(self.gyro):
            if n < lo:
                break
            if n <= hi:
                sx += gx
                sy += gy
                sz += gz
                c += 1
        if c == 0:
            return None
        inv = 1.0 / c
        return np.array((sx * inv, sy * inv, sz * inv))

    def _gyro_dpsi(self, t0, t1):
        """Integrate body-Z yaw rate gz over [t0, t1] (rad). Returns None if gyro is absent."""
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
            return None
        pts = []
        for (n, _gx, _gy, gz) in reversed(self.gyro):
            if n < t0 - 0.05:
                break
            if n <= t1 + 0.05:
                pts.append((n, gz))
        if not pts:
            return None
        pts.reverse()
        if len(pts) == 1:
            dt = t1 - t0
            return pts[0][1] * dt if abs(pts[0][0] - 0.5 * (t0 + t1)) <= 0.5 * dt + 0.05 else None
        dpsi = 0.0
        # Flat-extend leading edge if first sample starts slightly after t0
        if pts[0][0] > t0:
            lead = pts[0][0] - t0
            if lead > 0.05:
                return None
            dpsi += pts[0][1] * lead
        for i in range(len(pts) - 1):
            a_t, a_gz = pts[i]
            b_t, b_gz = pts[i + 1]
            lo = max(t0, a_t)
            hi = min(t1, b_t)
            if hi > lo:
                dpsi += 0.5 * (a_gz + b_gz) * (hi - lo)
        # Flat-extend trailing edge if last sample ends slightly before t1
        if pts[-1][0] < t1:
            tail = t1 - pts[-1][0]
            if tail > 0.05:
                return None
            dpsi += pts[-1][1] * tail
        return float(dpsi) if math.isfinite(dpsi) else None

    def _yaw_turn_active(self, now):
        if self.tilt > self.yaw_tilt_max or self.tilt > self.tilt_max:
            return False, 0.0
        sz = 0.0
        c = 0
        lo = now - 0.155
        hi = now + 0.005
        for (n, _gx, _gy, gz) in reversed(self.gyro):
            if n < lo:
                break
            if n <= hi:
                sz += gz
                c += 1
        if c == 0:
            lo = now - 0.305
            for (n, _gx, _gy, gz) in reversed(self.gyro):
                if n < lo:
                    break
                if n <= hi:
                    sz += gz
                    c += 1
        if c == 0:
            return False, 0.0
        wz = sz / c
        if not math.isfinite(wz):
            return False, 0.0
        return (self.yaw_wz_min <= abs(wz) <= self.yaw_wz_max), wz

    def _has_recent_strong_lock(self, now, max_age=None):
        lim = self.yaw_nin_hold_s if max_age is None else float(max_age)
        if self._last_strong_frame is None or not (0.0 <= now - self._last_strong_ok_t <= lim):
            return False
        ref = self._last_strong_frame
        for f in reversed(self.frames):
            if f is ref:
                return True
        return False

    def _has_recent_ok_lock(self, now):
        if self._last_ok is None or not self.frames:
            return False
        t_ok, _vf, _vr, _sd, ref = self._last_ok
        if not (0.0 < now - t_ok <= self.yaw_hold_s):
            return False
        # Also bound holdover strictly by age since the underlying camera packet arrived
        # (ref[0] + lat_s), so re-reading an aging window without new frames never stretches holdover.
        if now - (ref[0] + self.lat_s) > self.yaw_hold_s + 1e-6:
            return False
        for f in reversed(self.frames):
            if f is ref:
                return True
        return False

    def _ekf_at(self, t, max_age=0.5):
        best = None
        for e in reversed(self.ekf):
            if best is None or abs(e[0] - t) < abs(best[0] - t):
                best = e
            if e[0] < t - 0.1:
                break
        if best is not None and abs(best[0] - t) > max_age:
            return None
        return best

    def _frame_dts(self, t, dt_raw):
        """-> (possible times between the two pictures, clear step?) from the time between their arrivals ("frame time" above)."""
        self.dts.append(dt_raw)
        usual = sorted(self.dts)[len(self.dts) // 2] * self.flow_fps
        if len(self.dts) < 15 or abs(usual - 1.0) > 0.15:
            return [max(1, int(round(dt_raw * self.fps))) / float(self.fps)], False     # whole periods of the 30 fps camera
        n = dt_raw * self.flow_fps
        if n < 1.45:
            return [1.0 / self.flow_fps], True
        if self._clear is None or not 0.0 < t - self._clear[0] <= 0.4:
            return [dt_raw], False
        k = int(n - 0.45)
        return [k / self.flow_fps, (k + 1) / self.flow_fps], False

    def _frame_vel(self, d, w, h, dt):
        """Body velocity (forward, right) from the picture motion d over dt."""
        return self.Q.T.dot(d - self.Ag.dot(w[:2] * dt)) / self.k * h / dt - w[2] * self.lever

    def on_frame(self, p):
        """p: belly_flow.py packet (dict)."""
        if not isinstance(p, dict):
            return
        try:
            t_raw = float(p["t"])
            dt_raw = float(p.get("dt", 0.0))
            dx = float(p["dx"])
            dy = float(p["dy"])
            nin_raw = p.get("nin", 0)
            nin = int(nin_raw) if nin_raw is not None else 0
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(t_raw):
            return
        self.n_rx += 1
        self.last_rx = time.time()
        t = t_raw - self.lat_s
        if self.frames and t < self.frames[-1][0] - 0.5:
            self.frames.clear()
            self._last_ok = None
            self._last_strong_ok_t = -1e9
            self._last_strong_frame = None
        # Reject non-finite or out-of-range dt BEFORE quantizing to camera periods so tiny positive dt
        # (< 0.01 s) cannot snap up to 1/fps and dt=inf cannot raise OverflowError.
        if not (math.isfinite(dt_raw) and 0.01 < dt_raw < self.dt_max):
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        dts, clear = self._frame_dts(t, dt_raw)
        dts = [dt for dt in dts if 0.01 < dt < self.dt_max]
        if not (math.isfinite(dx) and math.isfinite(dy)) or not dts:
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        w = self._gyro_mean(t - dts[0], t)
        e = self._ekf_at(t)
        if w is None or e is None or not e[3]:
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        h = e[2] + self.cam_above_rng
        if not (math.isfinite(h) and self.h_min <= h <= self.h_max):
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        v = [self._frame_vel(np.array([dx, dy]), w, h, dt) for dt in dts]
        i = 0 if len(v) == 1 else min(range(len(v)), key=lambda j: math.hypot(v[j][0] - self._clear[1][0], v[j][1] - self._clear[1][1]))
        v = v[i]
        if not (math.isfinite(float(v[0])) and math.isfinite(float(v[1]))):
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        self.frames.append((t, float(v[0]), float(v[1]), nin, True))
        if clear and nin >= self.soft_min_nin:
            self._clear = (t, v)
        if self.flog is not None:
            # per frame, before averaging and delay compensation: for measuring the delay against the gyro
            self.flog.write("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%.4f,%.4f\n" % (t, v[0], v[1], w[0], w[1], w[2], h, nin, dts[i], dt_raw))

    # ---- output -------------------------------------------------------------------------------------------
    def _check_flag(self, now):
        if self.flag_path is None or now - self.last_flag_check < 1.0:
            return
        self.last_flag_check = now
        try:
            with open(self.flag_path) as f:
                s = f.read().strip()
            self.enabled = s not in ("0", "off", "false")
        except (IOError, OSError):
            self.enabled = self.default_on

    def velocity(self, now, cal_ok=True):
        """-> (vel3, var3) body FRD at time `now`, or None (self.why says why)."""
        if self.flag_path is not None:
            self._check_flag(time.monotonic())
        out = None
        vf = vr = ef = er = h = float("nan")
        nin_med, good = 0, 0.0
        if not math.isfinite(now):
            self.why = "bad time"
            return None
        if self.disagree_t > now:
            # Backward wall-clock jump: clear stale future holdoff timestamp
            self.disagree_t = -1e9
        if self._last_ok is not None and now < self._last_ok[0]:
            self._last_ok = None
        if now < self._last_strong_ok_t:
            self._last_strong_ok_t = -1e9
            self._last_strong_frame = None
        if not self.frames:
            self.why = "no frames"
        else:
            newest = self.frames[-1][0]
            sel_n = g_n = 0
            g_last = None
            g_valid = []
            g_nins = []
            sel_nins = []
            if math.isfinite(newest):
                cut = newest - self.avg_s
                hi_f = newest + 1e-6
                for f in reversed(self.frames):
                    ft = f[0]
                    if ft <= cut:
                        break
                    if ft <= hi_f:
                        sel_n += 1
                        sel_nins.append(f[3])
                        if f[4]:
                            if g_last is None:
                                g_last = f
                            g_n += 1
                            g_valid.append((ft, f[1], f[2]))
                            g_nins.append(f[3])
            good = (g_n / float(sel_n)) if sel_n else 0.0
            # Compute median inliers over valid tracked frames (so a single keyframe reset with nin=0
            # does not drag nin_med down when the other frames have 90-218 inliers).
            nin_med = _median_int(g_nins) if g_n else _median_int(sel_nins)
            e_now = self.ekf[-1] if self.ekf else None
            yaw_active, wz_now = self._yaw_turn_active(now)
            rng_ok = (self.R is not None and e_now is not None and e_now[3] and abs(now - e_now[0]) <= 0.5)
            h_ok = (rng_ok and math.isfinite(e_now[2])
                    and self.h_min <= e_now[2] + self.cam_above_rng <= self.h_max)
            soft_yaw = (
                yaw_active
                and g_n >= 2
                and good >= self.yaw_min_good
                and self.yaw_min_nin <= nin_med < self.min_nin
                and self._has_recent_strong_lock(now, max_age=self.yaw_nin_hold_s)
            )
            soft_nin = (
                not yaw_active
                and self.soft_hold_s > 0.0
                and g_n >= 2
                and good >= self.soft_min_good
                and self.soft_min_nin <= nin_med < self.min_nin
                and self._has_recent_strong_lock(now, max_age=self.soft_hold_s)
            )
            if not sel_n or not math.isfinite(newest) or now - newest > 0.25 + self.lat_s or newest - now > 0.5:
                self.why = "frames stale"
            elif not rng_ok:
                self.why = "no rangefinder"
            elif not h_ok:
                self.why = "height %.2f m" % e_now[2]
            elif self.tilt > self.tilt_max:
                self.why = "tilt"
            elif (g_n < 2 or good < self.min_good or nin_med < self.min_nin) and not (soft_nin or soft_yaw):
                self.why = "tracking weak"
            else:
                ef = float(e_now[1][0])
                er = float(e_now[1][1])
                vz = float(e_now[1][2])
                derot = abs(wz_now) >= 0.05
                inv_avg = 1.0 / max(self.avg_s, 1e-3)
                sum_w = sum_vf = sum_vr = 0.0
                for ft, f_vf, f_vr in g_valid:
                    dt_f = max(0.0, newest - ft)
                    w = 1.0 + 2.5 * max(0.0, 1.0 - dt_f * inv_avg)
                    e_f = self._ekf_at(ft)
                    if e_f is not None:
                        df = f_vf - float(e_f[1][0])
                        dr = f_vr - float(e_f[1][1])
                        if derot and now > ft + 1e-3:
                            dpsi_f = self._gyro_dpsi(ft, now)
                            if dpsi_f is not None and abs(dpsi_f) <= math.radians(60.0):
                                cf, sf = math.cos(dpsi_f), math.sin(dpsi_f)
                                df, dr = cf * df + sf * dr, -sf * df + cf * dr
                        sum_vf += w * (ef + df)
                        sum_vr += w * (er + dr)
                    else:
                        if derot and now > ft + 1e-3:
                            dpsi_f = self._gyro_dpsi(ft, now)
                            if dpsi_f is not None and abs(dpsi_f) <= math.radians(60.0):
                                cf, sf = math.cos(dpsi_f), math.sin(dpsi_f)
                                f_vf, f_vr = cf * f_vf + sf * f_vr, -sf * f_vf + cf * f_vr
                        sum_vf += w * f_vf
                        sum_vr += w * f_vr
                    sum_w += w
                inv_w = 1.0 / max(sum_w, 1e-9)
                vf_raw = sum_vf * inv_w
                vr_raw = sum_vr * inv_w
                vf, vr = self.calibrator.apply(vf_raw, vr_raw) if self.online_cal else (vf_raw, vr_raw)
                h = e_now[2]
                if not (math.isfinite(vf) and math.isfinite(vr) and math.isfinite(ef) and
                        math.isfinite(er) and math.isfinite(vz)):
                    self.why = "non-finite"
                else:
                    sd = self.std0 + 0.1 * math.hypot(vf, vr)
                    if soft_yaw:
                        sd *= 1.6   # yaw-turn continuity band (16 <= nin < 20): lighter weight, still outvotes MTF-01
                    elif soft_nin:
                        sd *= 1.45  # smooth-tile hysteresis band (20 <= nin < 25 after strong lock; log31 moving med 0.105 m/s)
                    elif nin_med < 35:
                        sd *= 1.25  # measured log145 median error 0.112 m/s (nin 25-40) vs 0.066 m/s (nin 41+)
                    gate = self.ground_gate if self.ground else min(self.gate, 2.5 * sd)
                    diff = math.hypot(vf - ef, vr - er)
                    held = now - self.disagree_t < 1.0
                    if diff > gate or (held and diff > 0.7 * gate):
                        if diff > gate:
                            self.disagree_t = now
                        self.n_disagree += 1
                    if not self.enabled:
                        self.why = "off (flag file)"   # still computed and logged, so a hand test can check it
                    elif diff > gate or (held and diff > 0.7 * gate):
                        self.why = "disagrees with EKF"
                    else:
                        out = ([vf, vr, vz], [sd * sd, sd * sd, 100.0])
                        self.why = "ok ground" if self.ground else ("ok yaw" if soft_yaw else ("ok soft" if soft_nin else "ok"))
                        self.n_out += 1
                        if self._last_ok is None or g_last is not self._last_ok[4]:
                            self._last_ok = (now, vf, vr, sd, g_last)
                        if not soft_yaw and not soft_nin and g_last is not self._last_strong_frame:
                            self._last_strong_ok_t = now
                            self._last_strong_frame = g_last
                        if (self.online_cal and cal_ok and not self.ground and not soft_yaw and not soft_nin
                                and nin_med >= self.min_nin):
                            # Strictly causal: update calibrator ONLY after applying prior calibration to output
                            self.calibrator.update(vf_raw, vr_raw, ef, er, h=h, tilt_rad=self.tilt)
            # Bounded gyro-de-rotated yaw-turn blink holdover (never fires on white-floor all-NaN,
            # straight flight, rangefinder/height/tilt faults, disagree holdoff, or future timestamps).
            if (out is None and self.yaw_hold_s > 0.0 and yaw_active and rng_ok and h_ok
                    and self.tilt <= self.tilt_max and math.isfinite(newest) and newest <= now + 0.5
                    and (now - self.disagree_t >= 1.0)
                    and (self.why == "frames stale"
                         or (self.why == "tracking weak" and g_n >= 1 and good >= self.yaw_hold_min_good))
                    and self._has_recent_ok_lock(now)):
                t_ok, vf_ok, vr_ok, sd_ok, _ft = self._last_ok
                dt_h = now - t_ok
                if math.hypot(vf_ok, vr_ok) <= self.yaw_hold_max_speed:
                    dpsi = self._gyro_dpsi(t_ok, now)
                    if dpsi is not None and abs(dpsi) <= math.radians(60.0):
                        cd, sd_y = math.cos(dpsi), math.sin(dpsi)
                        vf_h = cd * vf_ok + sd_y * vr_ok
                        vr_h = -sd_y * vf_ok + cd * vr_ok
                        spd_h = math.hypot(vf_h, vr_h)
                        if spd_h > self.yaw_hold_max_speed and spd_h > 1e-9:
                            sc = self.yaw_hold_max_speed / spd_h
                            vf_h *= sc
                            vr_h *= sc
                        ef_h, er_h, vz_h = float(e_now[1][0]), float(e_now[1][1]), float(e_now[1][2])
                        if (math.isfinite(vf_h) and math.isfinite(vr_h) and math.isfinite(ef_h)
                                and math.isfinite(er_h) and math.isfinite(vz_h)):
                            sd_h = math.hypot(sd_ok, 0.22 + 0.45 * dt_h)
                            gate_h = self.ground_gate if self.ground else min(self.gate, 2.5 * sd_h)
                            if math.hypot(vf_h - ef_h, vr_h - er_h) <= gate_h:
                                vf, vr, ef, er, h = vf_h, vr_h, ef_h, er_h, e_now[2]
                                if not self.enabled:
                                    self.why = "off (flag file)"
                                else:
                                    out = ([vf, vr, vz_h], [sd_h * sd_h, sd_h * sd_h, 100.0])
                                    self.why = "ok yaw hold"
                                    self.n_out += 1
        self.last = {"t": round(now, 3), "why": self.why,
                     "v": [round(vf, 3) if math.isfinite(vf) else None,
                           round(vr, 3) if math.isfinite(vr) else None],
                     "ekf": [round(ef, 3) if math.isfinite(ef) else None,
                             round(er, 3) if math.isfinite(er) else None],
                     "nin": nin_med, "good": round(good, 2),
                     "rx": self.n_rx, "sent": self.n_out, "disagree": self.n_disagree, "on": self.enabled,
                     "ground": self.ground,
                     "online_cal": self.online_cal,
                     "cal_s": round(self.calibrator.scale, 4),
                     "cal_deg": round(self.calibrator.theta_deg, 2)}
        if self.log is not None:
            self.log.write("%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%.2f,%d,%s\n" % (
                now, vf, vr, ef, er, h, nin_med, good, out is not None, self.why))
        return out


def eval_belly_csv(csv_path, online_cal=False, min_speed=0.25, min_h=0.50):
    """Causally evaluate raw vs online-calibrated belly velocity RMS on a recorded belly_vel_*.csv.

    On each valid moving tick (why starts with 'ok', h >= min_h, ||v_ekf|| >= min_speed),
    applies the calibrator's CURRENT [s_cos, s_sin] BEFORE updating it (strictly causal).
    """
    cal = BellyOnlineCalibrator(min_speed=min_speed, min_h=min_h)
    raw_sq = []
    cal_sq = []
    with open(csv_path, "r") as fh:
        fh.readline()
        for line in fh:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 10:
                continue
            why = parts[9]
            if not why.startswith("ok"):
                continue
            try:
                vf = float(parts[1])
                vr = float(parts[2])
                ef = float(parts[3])
                er = float(parts[4])
                h = float(parts[5])
            except ValueError:
                continue
            if not (math.isfinite(vf) and math.isfinite(vr) and math.isfinite(ef)
                    and math.isfinite(er) and math.isfinite(h)):
                continue
            if h < min_h or math.hypot(ef, er) < min_speed:
                continue
            raw_sq.append((vf - ef) ** 2 + (vr - er) ** 2)
            if online_cal:
                vfc, vrc = cal.apply(vf, vr)
                cal_sq.append((vfc - ef) ** 2 + (vrc - er) ** 2)
                cal.update(vf, vr, ef, er, h=h, tilt_rad=0.0)
            else:
                cal_sq.append((vf - ef) ** 2 + (vr - er) ** 2)
    n = len(raw_sq)
    raw_rms = math.sqrt(sum(raw_sq) / float(n)) if n else float("nan")
    cal_rms = math.sqrt(sum(cal_sq) / float(n)) if n else float("nan")
    red_pct = (100.0 * (1.0 - cal_rms / raw_rms)) if (n and raw_rms > 1e-9) else 0.0
    return {
        "csv": csv_path,
        "n_moving": n,
        "raw_rms": raw_rms,
        "cal_rms": cal_rms,
        "reduction_pct": red_pct,
        "scale": cal.scale,
        "theta_deg": cal.theta_deg,
        "n_updates": cal.n_updates,
        "n_rejected": cal.n_rejected,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Causal evaluation of BellyOnlineCalibrator on belly_vel_*.csv logs.")
    ap.add_argument("csvs", nargs="+", help="One or more belly_vel_*.csv files")
    ap.add_argument("--online-cal", action="store_true",
                    help="Enable opt-in causal BellyOnlineCalibrator (default OFF)")
    ap.add_argument("--min-speed", type=float, default=0.25)
    ap.add_argument("--min-h", type=float, default=0.50)
    a = ap.parse_args(argv)
    for p in a.csvs:
        r = eval_belly_csv(p, online_cal=a.online_cal, min_speed=a.min_speed, min_h=a.min_h)
        print("%s | n=%d raw_rms=%.4f cal_rms=%.4f m/s (red=%+.2f%%) s=%.4f th=%+.2f deg upd=%d rej=%d" % (
            os.path.basename(p), r["n_moving"], r["raw_rms"], r["cal_rms"],
            r["reduction_pct"], r["scale"], r["theta_deg"], r["n_updates"], r["n_rejected"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
