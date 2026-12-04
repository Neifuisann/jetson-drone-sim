#!/usr/bin/env python3
"""Slow absolute position supervisor -> PX4 EKF2 (/fmu/in/vehicle_visual_odometry over uXRCE-DDS),
for the Kakute H7 drone on PX4 v1.17 (docs/vio-px4.md).

One Jetson node is the sole publisher of /fmu/in/vehicle_visual_odometry. PX4 EKF2 stays fast and
smooth on IMU + PB04 optical flow + rangefinder height; this node only nudges horizontal position
(and optionally yaw) slowly from a 2D lidar map (primary) or OpenVINS VIO (backup).

  python3 pos_supervisor.py [--lidar-map hall_map.npz] [--rate 8.0] [--v-nudge 0.05]
                            [--pos-std-hover 0.20] [--pos-std-lidar 0.35] [--pos-std-vio 0.45]
                            [--init-topic /ov_msckf/init_state] [--state-file /data/.vio_px4.json]
                            [--log /data/vio_px4] [--sim]

Why each default is what it is:
  position + yaw only (no velocity, no height)
                     log67_flight.ulg (2026-12-02) showed EV velocity fusion + VIO quality re-entry
                     caused EKF2 velocity resets and 0.27 motor-command steps in 20 ms (6.6-13.7 deg
                     tilt kicks). Velocity stays NaN (with VELOCITY_FRAME_BODY_FRD so PX4's
                     ev_control.cpp does not early-return before controlEvPosFusion). Rangefinder owns
                     z: EKF2_EV_CTRL omits VPOS, and position[2] echoes EKF z with variance 100 m^2
                     because PX4 EKF2.cpp:2282 requires ev_odom_pos.isAllFinite() to fuse x/y.
  source priority: lidar (rank-3) > VIO > none
                     In a hover the 2D lidar scan plane is nearly level and scan-to-map ICP runs in
                     ~22 ms on the Nano without VIO's lag, scale error, or runaway drift. Lidar ICP
                     uses the EKF pose as its prior (not VIO), so lidar keeps working even if OpenVINS
                     restarts or diverges. Rank < 3 (featureless corridor / open space) or missing map
                     falls back to VIO; if neither is healthy, publish nothing and let EKF2 fly on flow.
  --rate 8.0 Hz      Slow (5-10 Hz) while staying safely below PX4 v1.17's EV_MAX_INTERVAL = 200 ms
                     (common.h:71: starting_conditions_passing rejects dt >= 200 ms, and fusion stops
                     after 2 * EV_MAX_INTERVAL = 400 ms). 8 Hz (125 ms) leaves 75 ms jitter margin on
                     the Nano. Between 6 Hz lidar scans, fixes are dead-reckoned forward <= 0.35 s
                     using EKF velocity so timestamp_sample advances strictly monotonically.
  --v-nudge 0.05 m/s Maximum rate at which the published position may pull away from the EKF
                     (5 cm/s = 6.25 mm per 8 Hz tick). A 0.40 m drift after an outage eases back over
                     ~8-10 s instead of stepping the EKF or motor commands. --yaw-nudge 3.0 deg/s.
  --max-lead 0.25 m  Maximum distance between published position and EKF position (and --max-yaw-lead
                     10 deg). At pos_std >= 0.20 m and EKF2_EVP_GATE 3.0, innovation test ratio stays
                     < 0.2, so EKF2 never hits no_aid_timeout_max (1 s) and never forces a position
                     reset (ev_pos_control.cpp:269).
  reset_counter = 0  NEVER incremented. PX4 ev_control.cpp:52 treats any increment as a hard position
                     and yaw reset. Instead, VIO jumps, restarts, quality drops, and lidar <-> VIO
                     switches are absorbed internally by re-anchoring to the current EKF pose (or
                     into the unpaid offset corr_xy for lidar relocks), producing zero step.
  --pos-std-hover 0.20 m / --pos-std-lidar 0.35 m / --pos-std-vio 0.45 m
                     Large variance makes fusion gentle by construction (EKF2_EV_NOISE_MD 0 uses
                     max(msg_var, EKF2_EVP_NOISE^2); keep EKF2_EVP_NOISE 0.15 so these pass through).
                     Hover-hold tightens lidar to 0.20 m only when sticks are centred, speed < 0.10 m/s,
                     tilt < 5.0 deg, rank-3 fix, >= 50 matched points, inliers >= 0.60, held >= 0.5 s.
                     Moving or tilted immediately falls back to 0.35 m (lidar) or 0.45 m (VIO).
  --vio-jump 0.25 m, --vio-ekf-err 0.35 m, --speed-max 2.5 m/s
                     log79/log80 (2026-12-03) had OpenVINS run away at ~1 m/s and step up to 3.76 m
                     while hovering. Any single-frame VIO jump > 0.25 m (or > (ekf_speed + 1.5)*dt),
                     speed > 2.5 m/s, or 1 s VIO-vs-EKF displacement discrepancy > max(0.35 m, 45% of
                     EKF motion) triggers immediate re-anchoring and rejects the bad frames.
  --q-recover 65, --q-hold 0.5 s
                     Same quality hysteresis as vio_px4.py (prevents flickering across EKF2_EV_QMIN 50).
                     When VIO recovers after a drop < 50, it re-anchors to the current EKF pose so drift
                     accumulated while unhealthy is never injected.
  --stale-s 0.5 s    Never publish stale lidar or VIO data. Timestamps use PX4's timesync (UXRCE_DDS_SYNCT
                     1 on the drone, verified within 2 s of ROS clock; measured from vehicle_attitude
                     in --sim where SYNCT 0).

Inputs: /fmu/out/vehicle_attitude, /fmu/out/vehicle_local_position(_v1), /fmu/out/manual_control_setpoint,
/scan (with --lidar-map), /ov_msckf/poseimu, /ov_msckf/points_msckf|slam.
Output: /fmu/in/vehicle_visual_odometry (px4_msgs VehicleOdometry), optional /ov_msckf/init_state.
Python 3.6-safe (numpy + stdlib in PositionSupervisor; rclpy/px4_msgs imported only in main()).
"""
import argparse
import collections
import json
import math
import os
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loopclose"))

from vio_mavlink import mat_from_quat, matmul, matvec, ov_to_frd, rot_z, wrap_pi, yaw_of  # noqa: E402

NAN = float("nan")


def cloud_count(b):
    """width x height of a serialized (CDR) sensor_msgs/PointCloud2 without decoding points."""
    e = "<" if b[1] == 1 else ">"
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = 16 + n
    o += (-(o - 4)) % 4
    h, w = struct.unpack_from(e + "II", b, o)
    return h * w


def rpy_from_q_wxyz(w, x, y, z):
    """Hamilton quaternion (w, x, y, z) -> (roll, pitch, yaw) rad (ZYX intrinsic)."""
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def tilt_deg_from_q_wxyz(w, x, y, z):
    """Total tilt angle from vertical in degrees."""
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_t))


def quat_from_rpy_wxyz(roll, pitch, yaw):
    """(roll, pitch, yaw) rad -> Hamilton quaternion (w, x, y, z)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    if w < 0.0:
        return (-w, -x, -y, -z)
    return (w, x, y, z)


def rot2_xy(angle, x, y):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


class PositionSupervisor(object):
    """Pure-Python/numpy slow absolute position supervisor (no ROS dependency).

    Feed EKF state (on_ekf_att, on_ekf_lpos, on_rc), VIO (on_features, on_vio_pose), and lidar
    scan-to-map fixes (on_lidar_fix), then call step(now) at rate_hz to get either None
    (publish nothing) or a VehicleOdometry payload dict.
    """

    LOG_HEADER = (
        "t,stamp,source,hover,ekf_x,ekf_y,ekf_yaw,ref_x,ref_y,ref_yaw,"
        "pub_x,pub_y,pub_yaw,pos_std,yaw_std,corr_m,innov_m,lidar_rank,lidar_inl,vio_q,vio_why,reanchors\n"
    )

    def __init__(
        self,
        rate_hz=8.0,
        v_nudge=0.05,
        yaw_nudge_deg=3.0,
        max_lead=0.25,
        max_yaw_lead_deg=10.0,
        pos_std_hover=0.20,
        pos_std_lidar=0.35,
        pos_std_vio=0.45,
        yaw_std_hover=0.10,
        yaw_std_lidar=0.20,
        yaw_std_vio=0.25,
        hover_speed=0.10,
        hover_tilt_deg=5.0,
        hover_min_pts=50,
        hover_min_inl=0.60,
        hover_settle_s=0.5,
        stick_dz=0.08,
        lidar_min_pts=35,
        lidar_min_inl=0.50,
        lidar_max_step=0.35,
        lidar_rej_lost=5,
        stale_s=0.5,
        vio_feat_min=3,
        vio_feat_good=15,
        vio_sigma_rate=0.05,
        vio_settle_s=1.5,
        vio_speed_max=2.5,
        vio_acc_max=30.0,
        vio_gap_s=0.5,
        vio_jump_m=0.25,
        vio_ekf_err_m=0.35,
        vio_q_recover=65,
        vio_q_hold=0.5,
        allow_vio=True,
        allow_lidar=True,
        log=None,
    ):
        self.rate_hz = float(rate_hz)
        self.v_nudge = float(v_nudge)
        self.yaw_nudge = math.radians(yaw_nudge_deg)
        self.max_lead = float(max_lead)
        self.max_yaw_lead = math.radians(max_yaw_lead_deg)

        self.pos_std_hover = float(pos_std_hover)
        self.pos_std_lidar = float(pos_std_lidar)
        self.pos_std_vio = float(pos_std_vio)
        self.yaw_std_hover = float(yaw_std_hover)
        self.yaw_std_lidar = float(yaw_std_lidar)
        self.yaw_std_vio = float(yaw_std_vio)

        self.hover_speed = float(hover_speed)
        self.hover_tilt_deg = float(hover_tilt_deg)
        self.hover_min_pts = int(hover_min_pts)
        self.hover_min_inl = float(hover_min_inl)
        self.hover_settle_s = float(hover_settle_s)
        self.stick_dz = float(stick_dz)

        self.lidar_min_pts = int(lidar_min_pts)
        self.lidar_min_inl = float(lidar_min_inl)
        self.lidar_max_step = float(lidar_max_step)
        self.lidar_rej_lost = int(lidar_rej_lost)
        self.stale_s = float(stale_s)

        self.vio_feat_min = int(vio_feat_min)
        self.vio_feat_good = int(vio_feat_good)
        self.vio_sigma_rate = float(vio_sigma_rate)
        self.vio_settle_s = float(vio_settle_s)
        self.vio_speed_max = float(vio_speed_max)
        self.vio_acc_max = float(vio_acc_max)
        self.vio_gap_s = float(vio_gap_s)
        self.vio_jump_m = float(vio_jump_m)
        self.vio_ekf_err_m = float(vio_ekf_err_m)
        self.vio_q_recover = int(vio_q_recover)
        self.vio_q_hold = float(vio_q_hold)
        self.allow_vio = bool(allow_vio)
        self.allow_lidar = bool(allow_lidar)
        self.log = log

        # EKF state
        self.ekf_att_t = None
        self.ekf_roll = 0.0
        self.ekf_pitch = 0.0
        self.ekf_yaw = None
        self.ekf_tilt_deg = 0.0
        self.ekf_yaw_rate = 0.0
        self.ekf_lpos_t = None
        self.ekf_pos = None      # [x, y, z] NED
        self.ekf_vel = None      # [vx, vy, vz] NED
        self.ekf_hagl = 0.0
        self.ekf_hagl_valid = False
        self.ekf_xy_valid = False
        # (t, x, y, z, vx, vy, vz, roll, pitch, yaw, hagl)
        self.ekf_buf = collections.deque(maxlen=400)
        self.ekf_rst_prev = None
        self.ekf_rst_counts = {"xy": 0, "vxy": 0, "hdg": 0}

        # RC sticks
        self.rc_t = None
        self.sticks_centred = True

        # Lidar map -> EKF NED rigid 2D transform: (tx, ty, dyaw)
        # Map pose (mx, my, myaw) in NWU/FLU converts to NED-handed (mx, -my, -myaw), then:
        #   p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty]
        #   yaw_ned = wrap(-myaw + dyaw)
        self.map_to_ekf = None
        self.lidar_cand_init = None  # previous candidate fix waiting for 2-fix confirmation
        self.lidar_cand_relock = None
        self.lidar_lost = True
        self.lidar_rej = 0
        self.lidar_fix = None        # dict with t, x, y, yaw, rank, inl, n, ekf_vx, ekf_vy, ekf_yaw
        self.lidar_last_good_err = None  # (t, dx, dy, dyaw) for outlier check
        self.lidar_stats = {"ok": 0, "rej": 0, "low_rank": 0, "relocks": 0}

        # VIO state
        self.feats = {}              # "msckf"/"slam" -> (t, count)
        self.vio_sessions = 0
        self.vio_last_stamp = None
        self.vio_prev_pL = None
        self.vio_prev_vel = None
        self.vio_t_session = None
        self.vio_R_al = None         # 3x3 rot_z aligning FRD VIO -> EKF NED
        self.vio_off = None          # [ox, oy, oz] NED
        self.vio_sig_hist = []       # [(stamp, sigma)]
        self.vio_xwin = collections.deque(maxlen=60)  # [(stamp, vx, vy, ex, ey)]
        self.vio_q_low = True
        self.vio_t_q_ok = None
        self.vio_reanchor_pending = False  # wait 1 clean follow-up frame after a jump
        self.vio_need_reanchor = False
        self.vio_state = None        # dict with stamp, t_rx, x, y, yaw, q, why, usable
        self.vio_last_pub_stamp = -1e18

        # Supervisor publishing state
        self.active_source = "none"
        self.corr_xy = [0.0, 0.0]    # p_ref - p_pub (unpaid offset in NED)
        self.corr_yaw = 0.0          # wrap(yaw_ref - yaw_pub)
        self.last_pub_t = None
        self.last_pub_stamp = -1e18
        self.last_pub_xy = None
        self.last_pub_yaw = None
        self.last_ekf_xy = None
        self.last_ekf_yaw = None
        self.hover_hold = False
        self.hover_since = None
        self.reanchors = 0
        self.pub_count = 0
        self.last_out = None

    # ---- EKF & RC inputs ----

    def on_ekf_att(self, t, q_wxyz):
        roll, pitch, yaw = rpy_from_q_wxyz(*q_wxyz)
        if self.ekf_att_t is not None and self.ekf_yaw is not None:
            dt = t - self.ekf_att_t
            if 0.002 < dt < 0.5:
                yr = wrap_pi(yaw - self.ekf_yaw) / dt
                self.ekf_yaw_rate = 0.3 * yr + 0.7 * self.ekf_yaw_rate
        self.ekf_att_t = t
        self.ekf_roll = roll
        self.ekf_pitch = pitch
        self.ekf_yaw = yaw
        self.ekf_tilt_deg = tilt_deg_from_q_wxyz(*q_wxyz)

    def on_ekf_lpos(self, t, x, y, z, vx, vy, vz, hagl=NAN, hagl_valid=False, xy_valid=True,
                    xy_rst=0, vxy_rst=0, hdg_rst=0):
        self.ekf_xy_valid = bool(xy_valid and math.isfinite(x) and math.isfinite(y))
        if hagl_valid and math.isfinite(hagl):
            self.ekf_hagl = float(hagl)
            self.ekf_hagl_valid = True
        elif math.isfinite(z):
            self.ekf_hagl = max(0.0, -float(z))
            self.ekf_hagl_valid = False
        if not self.ekf_xy_valid:
            return
        if self.ekf_rst_prev is not None:
            if xy_rst != self.ekf_rst_prev[0]:
                self.ekf_rst_counts["xy"] += (xy_rst - self.ekf_rst_prev[0]) & 0xFF
            if vxy_rst != self.ekf_rst_prev[1]:
                self.ekf_rst_counts["vxy"] += (vxy_rst - self.ekf_rst_prev[1]) & 0xFF
            if hdg_rst != self.ekf_rst_prev[2]:
                self.ekf_rst_counts["hdg"] += (hdg_rst - self.ekf_rst_prev[2]) & 0xFF
        self.ekf_rst_prev = (xy_rst, vxy_rst, hdg_rst)
        self.ekf_lpos_t = t
        self.ekf_pos = [float(x), float(y), float(z) if math.isfinite(z) else 0.0]
        self.ekf_vel = [float(vx) if math.isfinite(vx) else 0.0,
                        float(vy) if math.isfinite(vy) else 0.0,
                        float(vz) if math.isfinite(vz) else 0.0]
        yaw = self.ekf_yaw if self.ekf_yaw is not None else 0.0
        self.ekf_buf.append((t, self.ekf_pos[0], self.ekf_pos[1], self.ekf_pos[2],
                             self.ekf_vel[0], self.ekf_vel[1], self.ekf_vel[2],
                             self.ekf_roll, self.ekf_pitch, yaw, self.ekf_hagl))

    def on_rc(self, t, roll, pitch, yaw, throttle=0.0):
        self.rc_t = t
        self.sticks_centred = (math.hypot(roll, pitch) < self.stick_dz and abs(yaw) < self.stick_dz)

    def ekf_at(self, t):
        """Interpolate EKF state (x, y, z, vx, vy, vz, roll, pitch, yaw, hagl) at timestamp t."""
        bl = self.ekf_buf
        if not bl:
            return None
        if len(bl) == 1:
            if abs(t - bl[0][0]) > 0.35:
                return None
            return bl[0][1:]
        if t <= bl[0][0]:
            if bl[0][0] - t > 0.25:
                return None
            return bl[0][1:]
        if t >= bl[-1][0]:
            dt = t - bl[-1][0]
            if dt > 0.35:
                return None
            b = bl[-1]
            return (b[1] + b[4] * dt, b[2] + b[5] * dt, b[3] + b[6] * dt,
                    b[4], b[5], b[6], b[7], b[8], b[9], b[10])
        # binary search
        lo, hi = 0, len(bl) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if bl[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        b0, b1 = bl[lo], bl[hi]
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        out = [b0[k] + f * (b1[k] - b0[k]) for k in range(1, 11)]
        for k in (6, 7, 8):  # roll, pitch, yaw
            d = wrap_pi(b1[k + 1] - b0[k + 1])
            out[k] = wrap_pi(b0[k + 1] + f * d)
        return tuple(out)

    def map_prior_from_ekf(self, t, default_init=(0.0, 0.0, 0.0)):
        """Return (prior_map_xyyaw, need_search, ekf_state) for scan matching at t."""
        ek = self.ekf_at(t)
        if ek is None:
            return None, True, None
        if self.map_to_ekf is None:
            return np.array(default_init, float), True, ek
        tx, ty, dyaw = self.map_to_ekf
        # Inverse of p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty], yaw_ned = -myaw + dyaw
        rx, ry = rot2_xy(-dyaw, ek[0] - tx, ek[1] - ty)
        mx, my = rx, -ry
        myaw = wrap_pi(-(ek[8] - dyaw))
        need_search = bool(self.lidar_lost)
        return np.array([mx, my, myaw], float), need_search, ek

    # ---- Lidar scan-to-map input ----

    def _map_pose_to_ned(self, pose_map):
        tx, ty, dyaw = self.map_to_ekf
        nx, ny = rot2_xy(dyaw, float(pose_map[0]), -float(pose_map[1]))
        return nx + tx, ny + ty, wrap_pi(-float(pose_map[2]) + dyaw)

    def on_lidar_fix(self, t_scan, pose_map, rank, inl, n_pts, now=None):
        """Process a scan-to-map ICP result. Returns status string."""
        if not self.allow_lidar:
            return "disabled"
        ek = self.ekf_at(t_scan)
        if ek is None:
            return "no_ekf"
        if pose_map is None or rank < 3 or inl < self.lidar_min_inl or n_pts < self.lidar_min_pts:
            if pose_map is not None and rank < 3:
                self.lidar_stats["low_rank"] += 1
            else:
                self.lidar_stats["rej"] += 1
            self.lidar_rej += 1
            if self.lidar_rej >= self.lidar_rej_lost:
                self.lidar_lost = True
                self.lidar_cand_relock = None
            return "low_rank" if (pose_map is not None and rank < 3) else "bad_fix"

        mx, my, myaw = float(pose_map[0]), float(pose_map[1]), float(pose_map[2])
        ex, ey, eyaw = ek[0], ek[1], ek[8]

        # First lock: require 2 consecutive consistent rank-3 fixes before anchoring map -> EKF
        if self.map_to_ekf is None:
            dyaw = wrap_pi(eyaw - (-myaw))
            rx, ry = rot2_xy(dyaw, mx, -my)
            cand = (ex - rx, ey - ry, dyaw, t_scan)
            if self.lidar_cand_init is not None and 0.0 < t_scan - self.lidar_cand_init[3] < 1.5:
                dxy = math.hypot(cand[0] - self.lidar_cand_init[0], cand[1] - self.lidar_cand_init[1])
                da = abs(wrap_pi(cand[2] - self.lidar_cand_init[2]))
                if dxy < 0.20 and da < math.radians(6.0):
                    self.map_to_ekf = (cand[0], cand[1], cand[2])
                    self.lidar_lost = False
                    self.lidar_rej = 0
                    self.lidar_cand_init = None
                    lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
                    self.lidar_fix = {
                        "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                        "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                        "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                    }
                    self.lidar_last_good_err = (t_scan, lx - ex, ly - ey, wrap_pi(lyaw - eyaw))
                    self.lidar_stats["ok"] += 1
                    return "init"
            self.lidar_cand_init = cand
            return "init_wait"

        lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
        err_x, err_y, err_yaw = lx - ex, ly - ey, wrap_pi(lyaw - eyaw)

        # Relocking after a loss or long gap: require 2 consecutive consistent rank-3 fixes
        if self.lidar_lost or (self.lidar_last_good_err is not None and t_scan - self.lidar_last_good_err[0] > 2.0):
            if math.hypot(err_x, err_y) > 4.0:
                self.lidar_stats["rej"] += 1
                return "relock_far"
            if self.lidar_cand_relock is not None and 0.0 < t_scan - self.lidar_cand_relock[0] < 1.5:
                dxy = math.hypot(err_x - self.lidar_cand_relock[1], err_y - self.lidar_cand_relock[2])
                da = abs(wrap_pi(err_yaw - self.lidar_cand_relock[3]))
                if dxy < 0.20 and da < math.radians(6.0):
                    self.lidar_lost = False
                    self.lidar_rej = 0
                    self.lidar_cand_relock = None
                    self.lidar_fix = {
                        "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                        "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                        "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                    }
                    self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
                    self.lidar_stats["ok"] += 1
                    self.lidar_stats["relocks"] += 1
                    return "relock"
            self.lidar_cand_relock = (t_scan, err_x, err_y, err_yaw)
            return "relock_wait"

        # Normal tracking outlier gate: reject sudden single-scan error jump
        if self.lidar_last_good_err is not None:
            dt = max(t_scan - self.lidar_last_good_err[0], 0.05)
            d_err = math.hypot(err_x - self.lidar_last_good_err[1], err_y - self.lidar_last_good_err[2])
            d_yaw = abs(wrap_pi(err_yaw - self.lidar_last_good_err[3]))
            if d_err > max(self.lidar_max_step, 0.5 * dt) or d_yaw > math.radians(15.0):
                self.lidar_rej += 1
                self.lidar_stats["rej"] += 1
                if self.lidar_rej >= self.lidar_rej_lost:
                    self.lidar_lost = True
                    self.lidar_cand_relock = None
                return "outlier"

        self.lidar_rej = 0
        self.lidar_fix = {
            "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
            "rank": int(rank), "inl": float(inl), "n": int(n_pts),
            "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
        }
        self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
        self.lidar_stats["ok"] += 1
        return "ok"

    # ---- VIO input ----

    def on_features(self, kind, count, now):
        self.feats[kind] = (now, int(count))

    def _align_vio(self, p_L, R_BL, stamp, now, target_xy=None, target_yaw=None):
        ek = self.ekf_at(stamp)
        if ek is None:
            if self.ekf_pos is None or self.ekf_yaw is None:
                return False
            ex, ey, ez, eyaw = self.ekf_pos[0], self.ekf_pos[1], self.ekf_pos[2], self.ekf_yaw
        else:
            ex, ey, ez, eyaw = ek[0], ek[1], ek[2], ek[8]
        if target_xy is not None:
            ex, ey = target_xy[0], target_xy[1]
        if target_yaw is not None:
            eyaw = target_yaw
        self.vio_R_al = rot_z(wrap_pi(eyaw - yaw_of(R_BL)))
        rp = matvec(self.vio_R_al, p_L)
        self.vio_off = [ex - rp[0], ey - rp[1], ez - rp[2]]
        self.vio_xwin.clear()
        return True

    def _vio_quality(self, speed_xy, acc_xy, cov, stamp, now, ext_quality):
        if speed_xy > self.vio_speed_max:
            return -1, "speed %.1f" % speed_xy
        if acc_xy > self.vio_acc_max:
            return -1, "acc %.0f" % acc_xy
        if ext_quality is not None:
            q, why = int(ext_quality), ""
            if q < 50:
                why = "ext_q %d" % q
        else:
            q, why = 100, ""
            if self.feats:
                fresh = [c for (t, c) in self.feats.values() if now - t < 0.5]
                n = sum(fresh)
                if n <= self.vio_feat_min:
                    q = 1
                elif n < self.vio_feat_good:
                    q = int(100.0 * (n - self.vio_feat_min) / max(self.vio_feat_good - self.vio_feat_min, 1))
                if q < 50:
                    why = "feat %d" % n
            if cov is not None and len(cov) == 36:
                sig = math.sqrt(max(cov[0], cov[7], cov[14], 0.0))
                if self.vio_sigma_rate > 0.0:
                    self.vio_sig_hist.append((stamp, sig))
                    while len(self.vio_sig_hist) > 2 and stamp - self.vio_sig_hist[0][0] > 2.0:
                        self.vio_sig_hist.pop(0)
                    dt_s = stamp - self.vio_sig_hist[0][0]
                    if dt_s > 0.5:
                        rate = (sig - self.vio_sig_hist[0][1]) / dt_s
                        if rate > self.vio_sigma_rate and q > 30:
                            q, why = 30, "dsig %.2f" % rate
                elif sig > 0.30 and q > 30:
                    q, why = 30, "sig %.2f" % sig
            if self.vio_t_session is not None and stamp - self.vio_t_session < self.vio_settle_s and q > 40:
                q, why = 40, "settle"

        # Hysteresis across 50
        if self.vio_q_hold > 0.0:
            if not self.vio_q_low:
                if q < 50:
                    self.vio_q_low = True
                    self.vio_t_q_ok = None
                    self.vio_need_reanchor = True
            else:
                if q >= self.vio_q_recover:
                    if self.vio_t_q_ok is None:
                        self.vio_t_q_ok = stamp
                    if stamp - self.vio_t_q_ok >= self.vio_q_hold:
                        self.vio_q_low = False
                        self.vio_t_q_ok = None
                    else:
                        q = min(q, 49)
                        if not why:
                            why = "hyst"
                else:
                    self.vio_t_q_ok = None
                    q = min(q, 49)
                    if not why:
                        why = "hyst"
        return q, why

    def on_vio_pose(self, stamp, p, q_xyzw, cov, now, prealigned_ned=False, ext_quality=None):
        """Process an OpenVINS pose (or prealigned NED VIO pose in offline ULog replay)."""
        if not self.allow_vio:
            return
        if prealigned_ned:
            p_L = [float(p[0]), float(p[1]), float(p[2])]
            R_BL = mat_from_quat(*q_xyzw)
        else:
            p_L, R_BL = ov_to_frd(p, q_xyzw)

        ek = self.ekf_at(stamp)
        ekf_spd = math.hypot(ek[3], ek[4]) if ek is not None else 0.0

        gap = (self.vio_last_stamp is None or stamp <= self.vio_last_stamp
               or stamp - self.vio_last_stamp > self.vio_gap_s)
        dt = (stamp - self.vio_last_stamp) if (not gap and self.vio_last_stamp is not None) else 0.0

        if gap:
            self.vio_sessions += 1
            self.vio_R_al = None
            self.vio_off = None
            self.vio_prev_pL = None
            self.vio_prev_vel = None
            self.vio_sig_hist = []
            self.vio_xwin.clear()
            self.vio_t_session = stamp
            self.vio_q_low = True
            self.vio_t_q_ok = None
            self.vio_reanchor_pending = False
            self.vio_need_reanchor = False

        # Compute raw step & speed before re-anchoring
        speed_xy = 0.0
        acc_xy = 0.0
        jump = False
        jump_why = ""
        if not gap and self.vio_prev_pL is not None and dt > 1e-4:
            dx = p_L[0] - self.vio_prev_pL[0]
            dy = p_L[1] - self.vio_prev_pL[1]
            dxy = math.hypot(dx, dy)
            speed_xy = dxy / dt
            if self.vio_R_al is not None:
                v_ned = matvec(self.vio_R_al, [dx / dt, dy / dt, 0.0])
                if self.vio_prev_vel is not None:
                    acc_xy = math.hypot(v_ned[0] - self.vio_prev_vel[0], v_ned[1] - self.vio_prev_vel[1]) / dt
                self.vio_prev_vel = v_ned
                # Compare step against EKF motion over same dt
                ek_prev = self.ekf_at(self.vio_last_stamp)
                if ek is not None and ek_prev is not None:
                    d_ned = matvec(self.vio_R_al, [dx, dy, 0.0])
                    step_err = math.hypot(d_ned[0] - (ek[0] - ek_prev[0]), d_ned[1] - (ek[1] - ek_prev[1]))
                    if step_err > max(self.vio_jump_m, 1.5 * dt):
                        jump = True
                        jump_why = "step %.2f" % step_err
            if dxy > max(self.vio_jump_m, (ekf_spd + 1.5) * dt):
                jump = True
                jump_why = jump_why or ("jump %.2f" % dxy)

        self.vio_last_stamp = stamp
        self.vio_prev_pL = list(p_L)

        # Defer alignment if features are dead on a fresh session (unless external quality)
        if self.vio_R_al is None:
            if ext_quality is None and self.feats:
                fresh = [c for (t, c) in self.feats.values() if now - t < 0.5]
                if sum(fresh) < self.vio_feat_min:
                    self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                                      "q": 1, "why": "defer", "usable": False}
                    return
            if not self._align_vio(p_L, R_BL, stamp, now):
                return
            self.vio_reanchor_pending = False

        if jump:
            # Re-anchor immediately to current EKF pose; require 1 clean follow-up frame
            self._align_vio(p_L, R_BL, stamp, now)
            self.vio_prev_vel = None
            self.vio_reanchor_pending = True
            self.reanchors += 1
            self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                              "q": 0, "why": jump_why, "usable": False}
            return

        q, why = self._vio_quality(speed_xy, acc_xy, cov, stamp, now, ext_quality)
        if q < 0:
            self._align_vio(p_L, R_BL, stamp, now)
            self.vio_prev_vel = None
            self.vio_reanchor_pending = True
            self.vio_q_low = True
            self.vio_t_q_ok = None
            self.reanchors += 1
            self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                              "q": 0, "why": why, "usable": False}
            return

        # Re-anchor when recovering from low quality so bad-stretch drift is never injected
        if q >= 50 and self.vio_need_reanchor:
            self._align_vio(p_L, R_BL, stamp, now)
            self.vio_need_reanchor = False
            self.reanchors += 1

        R = matmul(self.vio_R_al, R_BL)
        rp = matvec(self.vio_R_al, p_L)
        px, py = rp[0] + self.vio_off[0], rp[1] + self.vio_off[1]
        pyaw = yaw_of(R)

        # Sliding-window VIO vs EKF consistency check (catches smooth runaway drift like log79/log80)
        if ek is not None and q >= 50:
            self.vio_xwin.append((stamp, px, py, ek[0], ek[1]))
            while len(self.vio_xwin) > 2 and stamp - self.vio_xwin[0][0] > 1.0:
                self.vio_xwin.popleft()
            if len(self.vio_xwin) >= 2 and stamp - self.vio_xwin[0][0] >= 0.4:
                w0 = self.vio_xwin[0]
                dvx, dvy = px - w0[1], py - w0[2]
                dex, dey = ek[0] - w0[3], ek[1] - w0[4]
                err_vec = math.hypot(dvx - dex, dvy - dey)
                ekf_mag = math.hypot(dex, dey)
                if err_vec > max(self.vio_ekf_err_m, 0.45 * max(ekf_mag, 0.2)):
                    self._align_vio(p_L, R_BL, stamp, now)
                    self.vio_prev_vel = None
                    self.vio_reanchor_pending = True
                    self.vio_q_low = True
                    self.vio_t_q_ok = None
                    self.reanchors += 1
                    self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                                      "q": 0, "why": "drift %.2f" % err_vec, "usable": False}
                    return

        usable = (q >= 50)
        if usable and self.vio_reanchor_pending:
            # First clean frame after a jump confirms smoothness; accept now at anchored pose
            self.vio_reanchor_pending = False

        self.vio_state = {
            "stamp": stamp, "t_rx": now, "x": px, "y": py, "yaw": pyaw,
            "q": q, "why": why, "usable": usable,
            "p_L": list(p_L), "R_BL": R_BL,
        }

    # ---- Periodic supervisor step ----

    def step(self, now):
        """Run one publish tick at time `now` (s). Returns dict to publish or None."""
        if (not self.ekf_xy_valid or self.ekf_pos is None or self.ekf_lpos_t is None
                or self.ekf_yaw is None or self.ekf_att_t is None):
            self.active_source = "none"
            self.hover_hold = False
            self.hover_since = None
            return None
        if now - self.ekf_lpos_t > self.stale_s or now - self.ekf_att_t > self.stale_s:
            self.active_source = "none"
            self.hover_hold = False
            self.hover_since = None
            return None

        # 1. Pick highest-priority fresh source: lidar (rank-3) > VIO > none
        cand_source = "none"
        ref_xy = None
        ref_yaw = None
        t_sample = None
        p_ekf_xy = None
        ekf_yaw_ref = None

        lf = self.lidar_fix
        lidar_fresh = (
            self.allow_lidar
            and not self.lidar_lost
            and lf is not None
            and lf["rank"] == 3
            and lf["inl"] >= self.lidar_min_inl
            and lf["n"] >= self.lidar_min_pts
            and 0.0 <= now - lf["t"] <= self.stale_s
        )
        if lidar_fresh:
            dt_prop = max(0.0, min(now - lf["t"], 0.35))
            ref_xy = [lf["x"] + lf["ekf_vx"] * dt_prop, lf["y"] + lf["ekf_vy"] * dt_prop]
            ref_yaw = wrap_pi(lf["yaw"] + wrap_pi(self.ekf_yaw - lf["ekf_yaw"]))
            t_sample = now
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            ekf_yaw_ref = self.ekf_yaw
            cand_source = "lidar"
        else:
            vs = self.vio_state
            vio_fresh = (
                self.allow_vio
                and vs is not None
                and vs["usable"]
                and math.isfinite(vs["x"])
                and 0.0 <= now - vs["stamp"] <= self.stale_s
                and vs["stamp"] > self.vio_last_pub_stamp
            )
            if vio_fresh:
                ek_s = self.ekf_at(vs["stamp"])
                if ek_s is not None:
                    p_ekf_xy = [ek_s[0], ek_s[1]]
                    ekf_yaw_ref = ek_s[8]
                else:
                    p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
                    ekf_yaw_ref = self.ekf_yaw
                ref_xy = [vs["x"], vs["y"]]
                ref_yaw = vs["yaw"]
                t_sample = vs["stamp"]
                cand_source = "vio"

        if cand_source == "none":
            self.active_source = "none"
            self.hover_hold = False
            self.hover_since = None
            return None

        # Ensure strictly increasing timestamp_sample (PX4 drops samples < _min_obs_interval_us apart)
        if t_sample <= self.last_pub_stamp + 0.04:
            if cand_source == "lidar":
                t_sample = max(now, self.last_pub_stamp + 0.05)
            else:
                return None

        # 2. Source transitions / outage recovery -> re-anchor with zero step
        gap = (self.last_pub_t is None) or (now - self.last_pub_t > 0.35)
        if cand_source != self.active_source or gap:
            # Continuity anchor: match EKF after a gap, or last published pose on live handoff
            if not gap and self.last_pub_xy is not None:
                # Propagate last_pub_xy by EKF motion since last tick so handoff is seamless
                dx_e = p_ekf_xy[0] - self.last_ekf_xy[0]
                dy_e = p_ekf_xy[1] - self.last_ekf_xy[1]
                anchor_xy = [self.last_pub_xy[0] + dx_e, self.last_pub_xy[1] + dy_e]
                anchor_yaw = wrap_pi(self.last_pub_yaw + wrap_pi(ekf_yaw_ref - self.last_ekf_yaw))
            else:
                anchor_xy = list(p_ekf_xy)
                anchor_yaw = ekf_yaw_ref

            if cand_source == "vio":
                # Re-anchor VIO transform to anchor_xy/anchor_yaw so corr stays 0
                vs = self.vio_state
                if "p_L" in vs and "R_BL" in vs:
                    self._align_vio(vs["p_L"], vs["R_BL"], vs["stamp"], now,
                                    target_xy=anchor_xy, target_yaw=anchor_yaw)
                    ref_xy = list(anchor_xy)
                    ref_yaw = anchor_yaw
                self.corr_xy = [ref_xy[0] - anchor_xy[0], ref_xy[1] - anchor_xy[1]]
                self.corr_yaw = wrap_pi(ref_yaw - anchor_yaw)
            else:
                # Keep absolute lidar map anchor; absorb initial EKF drift into corr_xy and slew it out
                self.corr_xy = [ref_xy[0] - anchor_xy[0], ref_xy[1] - anchor_xy[1]]
                self.corr_yaw = wrap_pi(ref_yaw - anchor_yaw)

            self.active_source = cand_source
            self.reanchors += 1
            dt = 0.0
        else:
            dt = max(1e-3, min(now - self.last_pub_t, 0.5))
            # Slew unpaid offset corr_xy -> 0 at <= v_nudge
            c_norm = math.hypot(self.corr_xy[0], self.corr_xy[1])
            if c_norm > 1e-6:
                s = min(c_norm, self.v_nudge * dt)
                self.corr_xy[0] -= self.corr_xy[0] / c_norm * s
                self.corr_xy[1] -= self.corr_xy[1] / c_norm * s
            if abs(self.corr_yaw) > 1e-6:
                ys = min(abs(self.corr_yaw), self.yaw_nudge * dt)
                self.corr_yaw -= math.copysign(ys, self.corr_yaw)

        pub_xy = [ref_xy[0] - self.corr_xy[0], ref_xy[1] - self.corr_xy[1]]
        pub_yaw = wrap_pi(ref_yaw - self.corr_yaw)

        # 3. Safety rate-limit on innovation relative to EKF (prevents any sub-threshold glitch step)
        if not gap and dt > 0.0 and self.last_pub_xy is not None and self.last_ekf_xy is not None:
            e_x = pub_xy[0] - p_ekf_xy[0]
            e_y = pub_xy[1] - p_ekf_xy[1]
            ep_x = self.last_pub_xy[0] - self.last_ekf_xy[0]
            ep_y = self.last_pub_xy[1] - self.last_ekf_xy[1]
            de_x, de_y = e_x - ep_x, e_y - ep_y
            de_norm = math.hypot(de_x, de_y)
            max_step = self.v_nudge * dt
            if de_norm > max_step:
                # Allow innovation to shrink when EKF converges toward a steady pub_xy
                e_norm = math.hypot(e_x, e_y)
                ep_norm = math.hypot(ep_x, ep_y)
                pub_step = math.hypot(pub_xy[0] - self.last_pub_xy[0], pub_xy[1] - self.last_pub_xy[1])
                ekf_converged = (e_norm <= ep_norm and (e_x * ep_x + e_y * ep_y) >= 0.0 and pub_step <= max_step + 1e-6)
                if not ekf_converged:
                    scale = max_step / de_norm
                    e_x = ep_x + de_x * scale
                    e_y = ep_y + de_y * scale
                    pub_xy = [p_ekf_xy[0] + e_x, p_ekf_xy[1] + e_y]
                    self.corr_xy = [ref_xy[0] - pub_xy[0], ref_xy[1] - pub_xy[1]]

            ey_now = wrap_pi(pub_yaw - ekf_yaw_ref)
            ey_prev = wrap_pi(self.last_pub_yaw - self.last_ekf_yaw)
            dey = wrap_pi(ey_now - ey_prev)
            max_ystep = self.yaw_nudge * dt
            if abs(dey) > max_ystep:
                if not (abs(ey_now) <= abs(ey_prev) and ey_now * ey_prev >= 0.0):
                    ey_now = wrap_pi(ey_prev + math.copysign(max_ystep, dey))
                    pub_yaw = wrap_pi(ekf_yaw_ref + ey_now)
                    self.corr_yaw = wrap_pi(ref_yaw - pub_yaw)

        # 4. Cap maximum lead ahead of EKF so EKF2 innovation gate never rejects/resets
        e_x = pub_xy[0] - p_ekf_xy[0]
        e_y = pub_xy[1] - p_ekf_xy[1]
        e_norm = math.hypot(e_x, e_y)
        if e_norm > self.max_lead:
            scale = self.max_lead / e_norm
            pub_xy = [p_ekf_xy[0] + e_x * scale, p_ekf_xy[1] + e_y * scale]
            self.corr_xy = [ref_xy[0] - pub_xy[0], ref_xy[1] - pub_xy[1]]
            e_norm = self.max_lead

        ey_now = wrap_pi(pub_yaw - ekf_yaw_ref)
        if abs(ey_now) > self.max_yaw_lead:
            pub_yaw = wrap_pi(ekf_yaw_ref + math.copysign(self.max_yaw_lead, ey_now))
            self.corr_yaw = wrap_pi(ref_yaw - pub_yaw)

        # 5. Hover-hold mode: smaller variance on good rank-3 lidar while still & level
        speed_xy = math.hypot(self.ekf_vel[0], self.ekf_vel[1])
        rc_ok = (self.rc_t is None or now - self.rc_t > 1.0) or self.sticks_centred
        spd_thr = self.hover_speed * (1.5 if self.hover_hold else 1.0)
        hover_cond = (
            self.active_source == "lidar"
            and rc_ok
            and speed_xy < spd_thr
            and self.ekf_tilt_deg < self.hover_tilt_deg
            and abs(self.ekf_yaw_rate) < math.radians(10.0)
            and lf is not None
            and lf["rank"] == 3
            and lf["n"] >= self.hover_min_pts
            and lf["inl"] >= self.hover_min_inl
        )
        if hover_cond:
            if self.hover_since is None:
                self.hover_since = now
            if now - self.hover_since >= self.hover_settle_s:
                self.hover_hold = True
        else:
            self.hover_since = None
            self.hover_hold = False

        if self.hover_hold:
            pos_std, yaw_std = self.pos_std_hover, self.yaw_std_hover
        elif self.active_source == "lidar":
            pos_std, yaw_std = self.pos_std_lidar, self.yaw_std_lidar
        else:
            pos_std, yaw_std = self.pos_std_vio, self.yaw_std_vio

        # 6. Save state and build payload (reset_counter ALWAYS 0; height = EKF z, var 100)
        self.last_pub_t = now
        self.last_pub_stamp = t_sample
        self.last_pub_xy = list(pub_xy)
        self.last_pub_yaw = pub_yaw
        self.last_ekf_xy = list(p_ekf_xy)
        self.last_ekf_yaw = ekf_yaw_ref
        if self.active_source == "vio":
            self.vio_last_pub_stamp = self.vio_state["stamp"]
        self.pub_count += 1

        corr_m = math.hypot(self.corr_xy[0], self.corr_xy[1])
        q_wxyz = quat_from_rpy_wxyz(self.ekf_roll, self.ekf_pitch, pub_yaw)
        out = {
            "t": now,
            "stamp": t_sample,
            "source": self.active_source,
            "hover_hold": self.hover_hold,
            "pos": [pub_xy[0], pub_xy[1], self.ekf_pos[2]],
            "pos_var": [pos_std * pos_std, pos_std * pos_std, 100.0],
            "q": q_wxyz,
            "ori_var": [0.25, 0.25, yaw_std * yaw_std],
            "vel": [NAN, NAN, NAN],
            "vel_var": [NAN, NAN, NAN],
            "reset_counter": 0,
            "quality": 100,
            "pos_std": pos_std,
            "yaw_std": yaw_std,
            "corr_m": corr_m,
            "innov_m": e_norm,
            "ref_xy": list(ref_xy),
            "ref_yaw": ref_yaw,
            "ekf_xy": list(p_ekf_xy),
            "pub_yaw": pub_yaw,
            "reanchors": self.reanchors,
        }
        self.last_out = out
        if self.log is not None:
            vq = self.vio_state["q"] if self.vio_state is not None else -1
            vw = self.vio_state["why"] if self.vio_state is not None else ""
            lr = lf["rank"] if lf is not None else -1
            li = lf["inl"] if lf is not None else 0.0
            self.log.write(
                "%.3f,%.3f,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%d,%.2f,%d,%s,%d\n"
                % (
                    now, t_sample, self.active_source, int(self.hover_hold),
                    p_ekf_xy[0], p_ekf_xy[1], ekf_yaw_ref,
                    ref_xy[0], ref_xy[1], ref_yaw,
                    pub_xy[0], pub_xy[1], pub_yaw,
                    pos_std, yaw_std, corr_m, e_norm,
                    lr, li, vq, vw, self.reanchors,
                )
            )
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar-map", default="", help="scan_loc.py GridMap .npz (omit for VIO-only)")
    ap.add_argument("--map-init", type=float, nargs=3, default=None,
                    help="initial map pose x y yaw_deg (default: poses[0] in map or 0 0 0)")
    ap.add_argument("--lidar-mount", type=float, nargs=3, default=[0.0, 0.0, 0.23],
                    help="lidar position in body FLU frame, m")
    ap.add_argument("--lidar-yaw", type=float, default=0.0, help="deg, lidar 0 mark from nose, CCW")
    ap.add_argument("--lidar-min-height", type=float, default=0.35, help="m: ignore scans below this HAGL")
    ap.add_argument("--lidar-min-pts", type=int, default=35)
    ap.add_argument("--lidar-min-inl", type=float, default=0.50)
    ap.add_argument("--search-xy", type=float, default=0.6)
    ap.add_argument("--search-yaw", type=float, default=6.0)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-vio", action="store_true")

    ap.add_argument("--rate", type=float, default=8.0, help="Hz, VehicleOdometry publish rate (5-10 Hz)")
    ap.add_argument("--v-nudge", type=float, default=0.05, help="m/s, max slow correction slew rate")
    ap.add_argument("--yaw-nudge", type=float, default=3.0, help="deg/s, max yaw correction slew rate")
    ap.add_argument("--max-lead", type=float, default=0.25, help="m, max innovation lead ahead of EKF")
    ap.add_argument("--max-yaw-lead", type=float, default=10.0, help="deg, max yaw lead ahead of EKF")

    ap.add_argument("--pos-std-hover", type=float, default=0.20, help="m, position std in hover-hold lidar")
    ap.add_argument("--pos-std-lidar", type=float, default=0.35, help="m, position std for moving/tilted lidar")
    ap.add_argument("--pos-std-vio", type=float, default=0.45, help="m, position std for VIO backup")
    ap.add_argument("--yaw-std-hover", type=float, default=0.10, help="rad, yaw std in hover-hold lidar")
    ap.add_argument("--yaw-std-lidar", type=float, default=0.20, help="rad, yaw std for moving/tilted lidar")
    ap.add_argument("--yaw-std-vio", type=float, default=0.25, help="rad, yaw std for VIO backup")

    ap.add_argument("--hover-speed", type=float, default=0.10, help="m/s, max EKF speed for hover-hold")
    ap.add_argument("--hover-tilt", type=float, default=5.0, help="deg, max tilt for hover-hold")
    ap.add_argument("--hover-min-pts", type=int, default=50, help="min matched lidar pts for hover-hold")
    ap.add_argument("--hover-min-inl", type=float, default=0.60, help="min lidar inlier fraction for hover-hold")
    ap.add_argument("--stale-s", type=float, default=0.5, help="s, never publish older data")

    ap.add_argument("--pose-topic", default="/ov_msckf/poseimu")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--points-prefix", default="/ov_msckf/points_")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--feat-min", type=int, default=3)
    ap.add_argument("--feat-good", type=int, default=15)
    ap.add_argument("--speed-max", type=float, default=2.5)
    ap.add_argument("--vio-jump", type=float, default=0.25)
    ap.add_argument("--vio-ekf-err", type=float, default=0.35)
    ap.add_argument("--q-recover", type=int, default=65)
    ap.add_argument("--q-hold", type=float, default=0.5)

    ap.add_argument("--init-topic", default="",
                    help="publish FC state on demand for OpenVINS mid-air restart (e.g. /ov_msckf/init_state)")
    ap.add_argument("--state-file", default="", help="JSON state file (compatible with vio_px4 / flight_console)")
    ap.add_argument("--log", default="", help="directory for CSV log")
    ap.add_argument("--sim", action="store_true", help="SITL: use /clock and measure PX4 time offset")
    a = ap.parse_args()

    import rclpy
    from rclpy.clock import Clock, ClockType
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan, PointCloud2
    from px4_msgs.msg import ManualControlSetpoint, VehicleAttitude, VehicleLocalPosition, VehicleOdometry
    import px4_msgs.msg as px4m
    from px4_cdr import AttitudeParser, LocalPositionParser, ManualControlParser

    gmap = None
    map_init = (0.0, 0.0, 0.0)
    if a.lidar_map and not a.no_lidar:
        from scan_loc import GridMap, icp, level_scan, search
        gmap = GridMap.load(a.lidar_map)
        if a.map_init is not None:
            map_init = (a.map_init[0], a.map_init[1], math.radians(a.map_init[2]))
        elif "poses" in gmap.extra and len(gmap.extra["poses"]) > 0:
            p0 = gmap.extra["poses"][0]
            map_init = (float(p0[1]), float(p0[2]), float(p0[3]))
        print("pos_supervisor: map %s (%dx%d, %d occ, init %.2f %.2f %.1f deg)" % (
            a.lidar_map, gmap.nx, gmap.ny, int(gmap.occ.sum()),
            map_init[0], map_init[1], math.degrees(map_init[2])), flush=True)

    log_f = None
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        lpath = os.path.join(a.log, "pos_supervisor_%s.csv" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
        log_f = open(lpath, "w", buffering=1)
        log_f.write(PositionSupervisor.LOG_HEADER)
        print("pos_supervisor: logging %s" % lpath, flush=True)

    sup = PositionSupervisor(
        rate_hz=a.rate,
        v_nudge=a.v_nudge,
        yaw_nudge_deg=a.yaw_nudge,
        max_lead=a.max_lead,
        max_yaw_lead_deg=a.max_yaw_lead,
        pos_std_hover=a.pos_std_hover,
        pos_std_lidar=a.pos_std_lidar,
        pos_std_vio=a.pos_std_vio,
        yaw_std_hover=a.yaw_std_hover,
        yaw_std_lidar=a.yaw_std_lidar,
        yaw_std_vio=a.yaw_std_vio,
        hover_speed=a.hover_speed,
        hover_tilt_deg=a.hover_tilt,
        hover_min_pts=a.hover_min_pts,
        hover_min_inl=a.hover_min_inl,
        lidar_min_pts=a.lidar_min_pts,
        lidar_min_inl=a.lidar_min_inl,
        stale_s=a.stale_s,
        vio_feat_min=a.feat_min,
        vio_feat_good=a.feat_good,
        vio_speed_max=a.speed_max,
        vio_jump_m=a.vio_jump,
        vio_ekf_err_m=a.vio_ekf_err,
        vio_q_recover=a.q_recover,
        vio_q_hold=a.q_hold,
        allow_vio=not a.no_vio,
        allow_lidar=(gmap is not None),
        log=log_f,
    )

    rclpy.init()
    node = rclpy.create_node("pos_supervisor", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", qos)
    pub_init = node.create_publisher(Odometry, a.init_topic, 10) if a.init_topic else None
    att_parser = AttitudeParser(VehicleAttitude)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    rc_parser = ManualControlParser(ManualControlSetpoint)

    lock = threading.Lock()
    newest_scan = {"data": None}
    scan_wake = threading.Event()
    st = {
        "off_us": 0.0 if not a.sim else None,
        "off_n": 0,
        "off_max": -1e18,
        "ts_ok": False,
        "att": None,
        "last_att_w": -1e9,
        "last_rc_w": -1e9,
        "last_vio_rx": -1e9,
        "last_init": -1e9,
        "pub_n": 0,
        "s_pub": 0,
        "s_lag": [],
        "s_t": time.time(),
        "lag": [],
        "icp_ms": [],
    }
    fcs = {}

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_att(raw):
        # vehicle_attitude runs ~99 Hz on PX4: raw CDR + 30 Hz decimation avoids Python CPU & lock churn
        w_now = time.monotonic()
        if not (a.sim and st["off_n"] < 100) and w_now - st["last_att_w"] < 0.033:
            return
        st["last_att_w"] = w_now
        ts, tss, qw, qx, qy, qz = att_parser.unpack(raw)
        n = now_s()
        if n <= 0.0:
            return
        if a.sim:
            if st["off_n"] < 100:
                st["off_max"] = max(st["off_max"], ts - n * 1e6)
                st["off_n"] += 1
                if st["off_n"] >= 20:
                    st["off_us"] = st["off_max"]
                    st["ts_ok"] = True
        else:
            # Real drone (UXRCE_DDS_SYNCT 1): verify timesync has converged within 2 s of ROS clock
            st["ts_ok"] = abs(ts - n * 1e6) < 2e6
        q_wxyz = (qw, qx, qy, qz)
        st["att"] = (tss, q_wxyz)
        with lock:
            sup.on_ekf_att(n, q_wxyz)

    def on_lpos(raw):
        (_ts, tss, xy_valid, z_valid, v_xy_valid, _v_z_valid,
         x, y, z, xy_rst, vx, vy, vz, vxy_rst, hdg_rst,
         dist_bottom_valid, dist_bottom) = lpos_parser.unpack(raw)
        fcs["rng"] = {"_t": time.time(), "dist_bottom": round(float(dist_bottom), 3),
                      "dist_bottom_valid": dist_bottom_valid, "z_valid": z_valid,
                      "xy_valid": xy_valid, "v_xy_valid": v_xy_valid}
        n = now_s()
        if n <= 0.0:
            return
        with lock:
            sup.on_ekf_lpos(
                n, x, y, z, vx, vy, vz,
                hagl=dist_bottom, hagl_valid=dist_bottom_valid, xy_valid=xy_valid,
                xy_rst=xy_rst, vxy_rst=vxy_rst, hdg_rst=hdg_rst,
            )
        # On-demand OpenVINS mid-air init_state publisher
        if (pub_init is not None and st["att"] is not None and st["ts_ok"] and st["off_us"] is not None
                and xy_valid and v_xy_valid and n - st["last_vio_rx"] > 0.3 and n - st["last_init"] >= 0.05):
            qw, qx, qy, qz = st["att"][1]
            o = Odometry()
            t = (tss - st["off_us"]) * 1e-6
            o.header.stamp.sec = int(t)
            o.header.stamp.nanosec = int((t - int(t)) * 1e9)
            o.header.frame_id = "global"
            o.child_frame_id = "imu"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = float(x), float(-y), float(-z)
            o.pose.pose.orientation.x, o.pose.pose.orientation.y = float(qx), float(-qy)
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(-qz), float(qw)
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = float(vx), float(-vy), float(-vz)
            pub_init.publish(o)
            st["last_init"] = n

    def on_rc(raw):
        w_now = time.monotonic()
        if w_now - st["last_rc_w"] < 0.1:
            return
        st["last_rc_w"] = w_now
        _ts, valid, src, roll, pitch, yaw, throttle, a1, a2, a3, a4, a5, a6 = rc_parser.unpack(raw)
        fcs["rc"] = {"_t": time.time(), "valid": valid, "data_source": src,
                     "throttle": round(float(throttle), 3),
                     "aux1": round(float(a1), 3), "aux2": round(float(a2), 3),
                     "aux3": round(float(a3), 3), "aux4": round(float(a4), 3),
                     "aux5": round(float(a5), 3), "aux6": round(float(a6), 3)}
        if not valid:
            return
        n = now_s()
        with lock:
            sup.on_rc(n, roll, pitch, yaw, throttle)

    def on_vio(m):
        n = now_s()
        st["last_vio_rx"] = n
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p, o = m.pose.pose.position, m.pose.pose.orientation
        with lock:
            sup.on_vio_pose(stamp, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w), list(m.pose.covariance), n)

    def on_scan(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with lock:
            newest_scan["data"] = (t, np.array(m.ranges, float), float(m.angle_min), float(m.angle_increment))
        scan_wake.set()

    def lidar_worker():
        yaw_off = math.radians(a.lidar_yaw)
        while rclpy.ok():
            if not scan_wake.wait(0.5):
                continue
            scan_wake.clear()
            with lock:
                sc, newest_scan["data"] = newest_scan["data"], None
            if sc is None:
                continue
            t_scan, ranges, angle_min, angle_inc = sc
            with lock:
                prior, need_search, ek = sup.map_prior_from_ekf(t_scan, default_init=map_init)
            if ek is None or prior is None:
                continue
            hagl = ek[9]
            if hagl < a.lidar_min_height:
                continue
            c0 = time.time()
            # FRD roll/pitch -> FLU levelling: roll same sign, pitch negated
            L, _ = level_scan(ranges, angle_min + yaw_off, angle_inc, ek[6], -ek[7], a.lidar_mount, height=hagl)
            if len(L) < 30:
                with lock:
                    sup.on_lidar_fix(t_scan, None, 0, 0.0, len(L), now=now_s())
                continue
            if need_search:
                prior, _ = search(gmap, L, prior, xy=a.search_xy, yaw_deg=a.search_yaw)
            fix = icp(gmap, L, prior)
            dt_ms = (time.time() - c0) * 1e3
            with lock:
                if fix is not None:
                    sup.on_lidar_fix(t_scan, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=now_s())
                else:
                    sup.on_lidar_fix(t_scan, None, 0, 0.0, 0, now=now_s())
                st["icp_ms"].append(dt_ms)

    def tick():
        if not st["ts_ok"] or st["off_us"] is None:
            return
        n = now_s()
        if n <= 0.0:
            return
        with lock:
            out = sup.step(n)
        if out is None:
            return
        msg = VehicleOdometry()
        msg.timestamp = int(n * 1e6 + st["off_us"])
        msg.timestamp_sample = int(out["stamp"] * 1e6 + st["off_us"])
        msg.pose_frame = VehicleOdometry.POSE_FRAME_NED
        msg.position = [float(v) for v in out["pos"]]
        msg.q = [float(v) for v in out["q"]]
        # VELOCITY_FRAME_BODY_FRD required so PX4 ev_control.cpp does not early-return; values stay NaN
        msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_BODY_FRD
        msg.velocity = [NAN, NAN, NAN]
        msg.angular_velocity = [NAN, NAN, NAN]
        msg.position_variance = [float(v) for v in out["pos_var"]]
        msg.orientation_variance = [float(v) for v in out["ori_var"]]
        msg.velocity_variance = [NAN, NAN, NAN]
        msg.reset_counter = 0
        msg.quality = int(out["quality"])
        pub.publish(msg)
        lag = max(0.0, n - out["stamp"])
        st["pub_n"] += 1
        st["s_pub"] += 1
        st["lag"].append(lag)
        st["s_lag"].append(lag)

    def sub_first(msg_type, names, cb, q, raw=False):
        """Subscribe to candidate topic names (e.g. unversioned + _v1) and prune unused ones on first msg."""
        if len(names) == 1:
            node.create_subscription(msg_type, names[0], cb, q, raw=raw)
            return
        subs = {}
        def _wrap(m, chosen):
            if len(subs) > 1:
                for k in list(subs):
                    if k != chosen:
                        node.destroy_subscription(subs.pop(k))
            cb(m)
        for nm in names:
            subs[nm] = node.create_subscription(msg_type, nm, lambda m, _n=nm: _wrap(m, _n), q, raw=raw)

    # Subscriptions
    node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
    sub_first(VehicleLocalPosition, ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"),
              on_lpos, qos, raw=True)
    node.create_subscription(ManualControlSetpoint, "/fmu/out/manual_control_setpoint", on_rc, qos, raw=True)

    # Extra FC status topics for flight_console / preflight compatibility
    def keep(key, fields=None, true_bools=False):
        def cb(m):
            d = {"_t": time.time()}
            if true_bools:
                d["set"] = [f for f, ty in m.get_fields_and_field_types().items()
                            if ty == "boolean" and getattr(m, f)]
            for f in fields or ():
                v = getattr(m, f)
                d[f] = round(float(v), 3) if isinstance(v, float) else v
            fcs[key] = d
        return cb

    for key, typ, names, fields, tb in (
            ("status", "VehicleStatus", ("vehicle_status", "vehicle_status_v1"),
             ("arming_state", "nav_state", "pre_flight_checks_pass", "failsafe", "usb_connected"), False),
            ("battery", "BatteryStatus", ("battery_status", "battery_status_v1"),
             ("connected", "voltage_v", "current_a", "remaining", "cell_count", "warning"), False),
            ("ekf", "EstimatorStatusFlags", ("estimator_status_flags",),
             ("cs_tilt_align", "cs_yaw_align", "cs_ev_pos", "cs_ev_yaw", "cs_ev_vel", "cs_ev_hgt", "cs_baro_hgt",
              "cs_rng_hgt", "cs_opt_flow", "cs_baro_fault", "cs_rng_fault", "cs_rng_stuck", "cs_vehicle_at_rest",
              "cs_inertial_dead_reckoning", "fs_bad_acc_vertical", "fs_bad_acc_clipping"), False),
            ("land", "VehicleLandDetected", ("vehicle_land_detected",), ("landed", "ground_contact"), False),
            ("failsafe", "FailsafeFlags", ("failsafe_flags",), (), True)):
        t_cls = getattr(px4m, typ, None)
        if t_cls is None:
            continue
        sub_first(t_cls, tuple("/fmu/out/" + nm for nm in names), keep(key, fields, tb), qos)

    if not a.no_vio:
        node.create_subscription(PoseWithCovarianceStamped, a.pose_topic, on_vio, 2)
        if not a.no_features:
            sup.feats = {"msckf": (-1e9, 0), "slam": (-1e9, 0)}
            for kind in ("msckf", "slam"):
                def _on_feat(b, k=kind):
                    n = now_s()
                    with lock:
                        sup.on_features(k, cloud_count(b), n)
                node.create_subscription(PointCloud2, a.points_prefix + kind, _on_feat, 2, raw=True)

    if gmap is not None:
        node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)
        threading.Thread(target=lidar_worker, daemon=True).start()

    def report():
        with lock:
            lag = sorted(st["lag"])
            icp_ms = sorted(st["icp_ms"])
            pub_n = st["pub_n"]
            st["pub_n"], st["lag"], st["icp_ms"] = 0, [], []
            src = sup.active_source
            hh = sup.hover_hold
            lo = sup.last_out
            ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
            vs = dict(sup.vio_state) if sup.vio_state is not None else None
            lf = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
            reanc = sup.reanchors
            rst = dict(sup.ekf_rst_counts)
        parts = ["sent %d in 5 s" % pub_n]
        if lag:
            parts.append("lag med %.0f ms" % (lag[len(lag) // 2] * 1e3))
        if not st["ts_ok"]:
            parts.append("waiting PX4 timesync")
        parts.append("src=%s%s" % (src, "(hover)" if hh else ""))
        if lo is not None:
            parts.append("std=%.2f corr=%.2f innov=%.2f" % (lo["pos_std"], lo["corr_m"], lo["innov_m"]))
        if lf is not None:
            parts.append("lidar r%d inl=%.2f n=%d" % (lf["rank"], lf["inl"], lf["n"]))
        if icp_ms:
            parts.append("icp %.0f ms" % icp_ms[len(icp_ms) // 2])
        if vs is not None:
            parts.append("vio q=%d %s" % (vs["q"], vs["why"]))
        if ep is not None:
            parts.append("EKF %+.2f %+.2f" % (ep[0], ep[1]))
        parts.append("reanc=%d ekf_rst=%d/%d/%d" % (reanc, rst["xy"], rst["vxy"], rst["hdg"]))
        print("pos_supervisor: " + " | ".join(parts), flush=True)

    def write_state():
        now_w = time.time()
        dt = max(now_w - st["s_t"], 1e-3)
        with lock:
            lag = sorted(st["s_lag"])
            spub = st["s_pub"]
            st["s_pub"], st["s_lag"], st["s_t"] = 0, [], now_w
            lo = dict(sup.last_out) if sup.last_out is not None else None
            vs = dict(sup.vio_state) if sup.vio_state is not None else None
            lf = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
            ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
            ev = list(sup.ekf_vel) if sup.ekf_vel is not None else None
            ep_t = sup.ekf_lpos_t
            src = sup.active_source
            hh = sup.hover_hold
            reanc = sup.reanchors
            sess = sup.vio_sessions
        o = {
            "t": now_w,
            "rate_hz": round(spub / dt, 1),
            "lag_ms": round(lag[len(lag) // 2] * 1e3) if lag else None,
            "session": sess,
            "waiting_fc": not st["ts_ok"],
            "source": src,
            "hover_hold": hh,
            "reanchors": reanc,
        }
        if lo is not None:
            o.update({
                "q": 100,
                "why": src,
                "pos_std": round(lo["pos_std"], 3),
                "corr_m": round(lo["corr_m"], 3),
                "innov_m": round(lo["innov_m"], 3),
                "vio_pos": [round(v, 3) for v in lo["pos"]],
                "vio_yaw": round(lo["pub_yaw"], 3),
            })
        elif vs is not None:
            o.update({"q": vs["q"], "why": vs["why"]})
        if lf is not None:
            o.update({"lidar_rank": lf["rank"], "lidar_inl": round(lf["inl"], 2), "lidar_n": lf["n"]})
        if ep is not None and ep_t is not None:
            o.update({
                "ekf_age": round(now_s() - ep_t, 2),
                "ekf_pos": [round(v, 3) for v in ep],
                "ekf_vel": [round(v, 3) for v in ev],
            })
        if st["att"] is not None:
            r, p, y = rpy_from_q_wxyz(*st["att"][1])
            o["att_deg"] = [round(math.degrees(r), 1), round(math.degrees(p), 1), round(math.degrees(y), 1)]
        o["fc"] = {k: dict((f, v) for f, v in d.items() if f != "_t") for k, d in fcs.items()}
        for k, d in fcs.items():
            o["fc"][k]["age"] = round(now_w - d["_t"], 1)
        try:
            tmp = a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(o, f)
            os.replace(tmp, a.state_file)
        except OSError:
            pass

    node.create_timer(1.0 / a.rate, tick)
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        node.create_timer(0.5, write_state, clock=Clock(clock_type=ClockType.STEADY_TIME))

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if log_f is not None:
            log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
