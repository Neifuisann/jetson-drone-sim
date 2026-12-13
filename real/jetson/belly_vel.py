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
  avg_s 0.2  frames averaged per output: 8 Hz output, 3 frames each at belly_cam.sh's 15 fps.
  std 0.12 m/s + 10 % of speed: offline error median 0.042, p95 0.13 m/s against the EKF.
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
Turned off when the flag file (default /data/.belly_vel = ~/drone_ws/data/.belly_vel on the host) holds 0.
"""
import collections
import json
import math
import os
import time

import numpy as np


def r_from_q(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])


class BellyVel(object):
    def __init__(self, calib_path, flag_path=None, enabled=True, lat_s=0.06, avg_s=0.2, gate=0.4,
                 h_min=0.12, h_max=3.0, tilt_max_deg=25.0, std0=0.12, cam_above_rng=0.0, log_path=None, fps=30,
                 ground_gate=1.0):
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
        self.ground = False   # pos_supervisor.py: landing low / on the floor (see the usage block)
        self.h_min, self.h_max = h_min, h_max
        self.tilt_max = math.radians(tilt_max_deg)
        self.std0 = std0
        self.cam_above_rng = cam_above_rng
        self.fps = fps
        self.gyro = collections.deque(maxlen=600)   # (n, gx, gy, gz) body FRD rad/s
        self.ekf = collections.deque(maxlen=300)    # (n, v_body3, hagl, hagl_valid)
        self.frames = collections.deque(maxlen=90)  # (t_capture, vf, vr, nin, good)
        self.R = None
        self.tilt = 0.0
        self.last_flag_check = -1e9
        self.last_rx = -1e9
        self.n_rx = 0
        self.n_used = 0
        self.n_out = 0
        self.why = "no frames"
        self.disagree_t = -1e9
        self.n_disagree = 0
        self.last = None
        self.log = None
        self.flog = None
        if log_path:
            try:
                self.flog = open(log_path.replace(".csv", "_frames.csv"), "w")
                self.flog.write("t_capture,vf,vr,gx,gy,gz,h,nin\n")
            except OSError:
                self.flog = None
            try:
                self.log = open(log_path, "w")
                self.log.write("t,vf,vr,ekf_f,ekf_r,h,nin_med,good,sent,why\n")
            except OSError:
                self.log = None

    # ---- inputs -------------------------------------------------------------------------------------------
    def on_att(self, n, q_wxyz):
        self.R = r_from_q(*q_wxyz)
        self.tilt = math.acos(max(-1.0, min(1.0, self.R[2, 2])))

    def on_gyro(self, n, gx, gy, gz):
        if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz):
            self.gyro.append((n, gx, gy, gz))

    def on_lpos(self, n, vx, vy, vz, hagl, hagl_valid):
        if self.R is None or not (math.isfinite(vx) and math.isfinite(vy)):
            return
        vb = self.R.T.dot(np.array([vx, vy, vz if math.isfinite(vz) else 0.0]))
        self.ekf.append((n, vb, float(hagl), bool(hagl_valid)))

    def _gyro_mean(self, t0, t1):
        s = np.zeros(3)
        c = 0
        for (n, gx, gy, gz) in reversed(self.gyro):
            if n < t0 - 0.005:
                break
            if n <= t1 + 0.005:
                s += (gx, gy, gz)
                c += 1
        return (s / c) if c else None

    def _ekf_at(self, t):
        best = None
        for e in reversed(self.ekf):
            if best is None or abs(e[0] - t) < abs(best[0] - t):
                best = e
            if e[0] < t - 0.1:
                break
        return best

    def on_frame(self, p):
        """p: belly_flow.py packet (dict)."""
        self.n_rx += 1
        self.last_rx = time.time()
        t = float(p["t"]) - self.lat_s
        dt = float(p.get("dt", 0.0))
        dx, dy, nin = float(p["dx"]), float(p["dy"]), int(p.get("nin", 0))
        # the camera runs at a fixed 30 fps: the motion spans whole frame periods, arrival jitter is not motion
        dt = max(1, int(round(dt * self.fps))) / float(self.fps) if dt > 0 else 0.0
        if not (math.isfinite(dx) and math.isfinite(dy)) or not (0.01 < dt < 0.15):
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        w = self._gyro_mean(t - dt, t)
        e = self._ekf_at(t)
        if w is None or e is None or not e[3]:
            self.frames.append((t, 0.0, 0.0, nin, False))
            return
        h = e[2] + self.cam_above_rng
        trans = np.array([dx, dy]) - self.Ag.dot(w[:2] * dt)
        vcam = self.Q.T.dot(trans) / self.k * h / dt
        v = vcam - w[2] * self.lever
        self.frames.append((t, float(v[0]), float(v[1]), nin, True))
        if self.flog is not None:
            # per frame, before averaging and delay compensation: for measuring the delay against the gyro
            self.flog.write("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%d\n" % (t, v[0], v[1], w[0], w[1], w[2], h, nin))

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

    def velocity(self, now):
        """-> (vel3, var3) body FRD at time `now`, or None (self.why says why)."""
        self._check_flag(time.time())
        out = None
        vf = vr = ef = er = h = float("nan")
        nin_med, good = 0, 0.0
        if not self.frames:
            self.why = "no frames"
        else:
            newest = self.frames[-1][0]
            sel = [f for f in self.frames if f[0] > newest - self.avg_s]
            g = [f for f in sel if f[4]]
            good = len(g) / float(len(sel))
            nin_med = int(np.median([f[3] for f in sel]))
            e_now = self.ekf[-1] if self.ekf else None
            if now - newest > 0.25 + self.lat_s:
                self.why = "frames stale"
            elif e_now is None or not e_now[3]:
                self.why = "no rangefinder"
            elif not (self.h_min <= e_now[2] + self.cam_above_rng <= self.h_max):
                self.why = "height %.2f m" % e_now[2]
            elif self.tilt > self.tilt_max:
                self.why = "tilt"
            elif good < 0.6 or nin_med < 25:
                self.why = "tracking weak"
            else:
                t_mid = float(np.mean([f[0] for f in g]))
                vm = np.array([np.mean([f[1] for f in g]), np.mean([f[2] for f in g])])
                e_mid = self._ekf_at(t_mid)
                dv = (e_now[1][:2] - e_mid[1][:2]) if e_mid is not None else np.zeros(2)
                v = vm + dv
                vf, vr = float(v[0]), float(v[1])
                ef, er = float(e_now[1][0]), float(e_now[1][1])
                h = e_now[2]
                sd = self.std0 + 0.1 * math.hypot(vf, vr)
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
                    out = ([vf, vr, float(e_now[1][2])], [sd * sd, sd * sd, 100.0])
                    self.why = "ok ground" if self.ground else "ok"
                    self.n_out += 1
        self.last = {"t": round(now, 3), "why": self.why, "v": [round(vf, 3), round(vr, 3)],
                     "ekf": [round(ef, 3), round(er, 3)], "nin": nin_med, "good": round(good, 2),
                     "rx": self.n_rx, "sent": self.n_out, "disagree": self.n_disagree, "on": self.enabled,
                     "ground": self.ground}
        if self.log is not None:
            self.log.write("%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%.2f,%d,%s\n" % (
                now, vf, vr, ef, er, h, nin_med, good, out is not None, self.why))
            self._calls = getattr(self, "_calls", 0) + 1
            if self._calls % 16 == 0:
                self.log.flush()
                if self.flog is not None:
                    self.flog.flush()
        return out
