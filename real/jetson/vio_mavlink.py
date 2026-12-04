#!/usr/bin/env python3
"""OpenVINS pose -> ArduPilot ExtNav (MAVLink ODOMETRY), with a health score, for the drone.

What it does (2026-11-20, ArduCopter 4.8 on the MicoAir743v2 + MTF-01P flow):
  /ov_msckf/poseimu (15 Hz, one per camera update) -> frame change OpenVINS world (z up, x = the
  heading when VIO started, FLU body) -> ArduPilot LOCAL_FRD / BODY_FRD -> aligned to the FC's own
  EKF (yaw from ATTITUDE, position from LOCAL_POSITION_NED) at the start of every VIO session ->
  ODOMETRY to the router (fc_mavlink_imu.py --udp), which writes it to the FC's USB port.

  The FC fuses it with the flow (EK3_SRC1_POSXY/VELXY 6 + EK3_SRC_OPTIONS FuseAllVelocities,
  real/params/ap_vio_flow.param): VIO pins the position (no flow drift), flow keeps the velocity
  low-latency and carries the EKF alone whenever VIO is not fused. No source switching is needed.

Why the defaults:
  poseimu, not odomimu  odomimu comes at the IMU rate (~190 Hz); rclpy costs ~1.6 ms per message on
                     the Nano, so it would eat a core (2026-11-17). poseimu carries no velocity:
                     it is the 3-point (2nd order, lag-free for smooth motion) derivative of the
                     last three poses, ~4 cm/s noise at 1 mm pose noise.
  one ODOMETRY per pose (15 Hz)  EKF3 drops ExtNav samples < 50 ms apart; 15 Hz keeps them all.
  time_usec = pose stamp  the IMU's clock moved onto the Jetson's (fc_mavlink_imu.py). ArduPilot
                     jitter-corrects it, so only the smallest delay is lost: set VISO_DELAY_MS to
                     the "lag min" this prints (pose stamp -> sent) + ~2 ms USB.
  alignment here, VISO_TYPE 1  every OpenVINS restart starts a new world frame at the origin with
                     a new heading. Each new session is rotated/shifted onto the EKF's current yaw
                     and position, so the EKF sees no jump (its position was carried by flow in the
                     gap). reset_counter still counts sessions (ArduPilot logs it).
  quality (ODOMETRY.quality, 1..100; the FC fuses only >= VISO_QUAL_MIN = 50):
                     features in the last update (MSCKF + SLAM, /ov_msckf/points_*): 100 at
                     --feat-good 15 or more, 0 at --feat-min 3. points_msckf holds only the
                     features of the last MSCKF update (~0-2 in steady flight), so the count is
                     really the SLAM features, capped at max_slam 25 in our configs: the old
                     35 / 5 capped quality at 66 and put it under VISO_QUAL_MIN 50 for about half
                     of a good flight (ArduPilot + Gazebo sim, 2026-11-20, docs/sim-ap.md).
                     Position sigma > 0.3 m caps it
                     at 30 (--sigma-rate R: instead, sigma growing faster than R m/s over 2 s;
                     the absolute rule shut VIO out after ~15-20 m outdoors, sim 2026-11-22); first 1.5 s of a session caps it at 40; VIO and flow that disagree
                     on how far the drone moved in the last 2 s, |net VIO displacement| vs
                     |integrated flow velocity|, by > max(0.3 m, 30 %) cap it at 30 for 2 s
                     (only while the flow sensor reports quality >= 100/255 at 0.15..6 m).
                     Magnitudes, so a wrong FLOW_ORIENT_YAW or VIO heading can't trip it. It
                     replaced a 1 s speed check (> 0.4 m/s): in the sim VIO froze in a hover
                     (features dying) while the drone crept 0.15 m/s, the speed check never
                     fired and the EKF followed the frozen VIO 0.6 m off (2026-11-21).
                     Speed > 5 m/s or a jump > 30 m/s2 -> -1 (diverged; vio_view.py restarts
                     OpenVINS).
                     Not sent at all while the FC's yaw is unknown or the session has < 3 poses.
  --realign-after S  after S s of quality < 50, or a jump, start a new session aligned to the EKF
                     (else VIO that drifted while ignored comes back with its old offset and the
                     EKF resets its position to it: 3.4 m in the sim, 2026-11-22). Default off.

  ./vio_mavlink.py                      in the drone-ros:vio container, next to OpenVINS
  ./vio_mavlink.py --log /data/vio_fc   also a CSV per run (pose, quality, FC position, flow)

Python 3.6, standard library only for the maths (Bridge is imported by the SITL test,
real/laptop/sitl_vio_test.py, which feeds it simulated poses).
"""
import argparse
import math
import os
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_mavlink_imu import ID_BY_NAME, MAV_CMD_SET_MESSAGE_INTERVAL, Parser, frame_v2  # noqa: E402

MAV_FRAME_LOCAL_FRD, MAV_FRAME_BODY_FRD, MAV_ESTIMATOR_TYPE_VIO = 20, 12, 3
CRC_ODOMETRY, CRC_COMMAND_LONG, CRC_HEARTBEAT = 91, 152, 50
COMPID_VIO = 197  # MAV_COMP_ID_VISUAL_INERTIAL_ODOMETRY
NAN = float("nan")


# --- small 3x3 / quaternion helpers (row-major lists) ---
def mat_from_quat(x, y, z, w):
    """Hamilton quaternion -> rotation matrix."""
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def quat_from_mat(R):
    """Rotation matrix -> (w, x, y, z)."""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s)
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        q = ((R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s)
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        q = ((R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s)
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        q = ((R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s)
    if q[0] < 0:
        q = tuple(-c for c in q)
    return q


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(A, v):
    return [A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2] for i in range(3)]


def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def yaw_of(R):
    return math.atan2(R[1][0], R[0][0])


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


FLIP = (1.0, -1.0, -1.0)  # FLU <-> FRD, and OpenVINS world (z up) -> local FRD (z down)


def ov_to_frd(p, q_xyzw):
    """OpenVINS pose (p_IinG, Hamilton xyzw of R_ItoG; I = /fmu_imu FLU) -> (p_L, R_BtoL) in FRD."""
    R = mat_from_quat(*q_xyzw)
    R_frd = [[FLIP[i] * FLIP[j] * R[i][j] for j in range(3)] for i in range(3)]
    return [FLIP[i] * p[i] for i in range(3)], R_frd


def deriv3(ts, ps):
    """d/dt at the last sample of the parabola through 3 (t, p) samples (non-uniform spacing)."""
    t0, t1, t2 = ts
    a = (t2 - t1) / ((t0 - t1) * (t0 - t2))
    b = (t2 - t0) / ((t1 - t0) * (t1 - t2))
    c = (2 * t2 - t0 - t1) / ((t2 - t0) * (t2 - t1))
    return [a * ps[0][i] + b * ps[1][i] + c * ps[2][i] for i in range(3)]


def ut_index(r, c):
    """Index of (r, c), r <= c, in a MAVLink 21-element upper-triangular 6x6 covariance."""
    return r * 6 - r * (r - 1) // 2 + (c - r)


class Bridge:
    """Pose in, ODOMETRY frames out. No ROS, no sockets: feed it, collect bytes from out()."""

    def __init__(self, feat_min=3, feat_good=15, sigma_bad=0.3, settle_s=1.5, speed_max=5.0,
                 acc_max=30.0, gap_s=0.5, flow_check=True, sysid=1, log=None, sigma_rate=0.0,
                 realign_after=0.0):
        # sigma_rate > 0: judge OpenVINS's position sigma by how fast it grows (m/s over 2 s), not by
        #   its size. VIO's global position is unobservable, so the absolute sigma only grows: past
        #   ~15-20 m flown outdoors it stayed above sigma_bad and the FC ignored VIO for the rest of
        #   the flight (sim, competition course, 2026-11-22). 0 = the absolute rule.
        # realign_after > 0: once VIO has been unusable (quality < 50) for this long, or jumped, the
        #   next pose starts a new session aligned to the EKF. Without it, VIO that drifted while
        #   ignored was accepted again with its old offset, and the EKF reset its position to it
        #   (a 3.4 m jump in the sim). 0 = off.
        self.sigma_rate, self.realign_after = sigma_rate, realign_after
        self.sig_hist = []
        self.t_good = None
        self.force_realign = False
        self.feat_min, self.feat_good = feat_min, feat_good
        self.sigma_bad, self.settle_s = sigma_bad, settle_s
        self.speed_max, self.acc_max, self.gap_s = speed_max, acc_max, gap_s
        self.flow_check = flow_check
        self.sysid = sysid
        self.seq = 0
        self.outq = []
        self.log = log
        # FC state (from the router)
        self.fc_target = None
        self.fc_yaw = None      # rad, NED
        self.fc_pos = None      # (t_rx, [x, y, z], [vx, vy, vz]) LOCAL_POSITION_NED
        self.flow = None        # (t_rx, vx_body, vy_body, quality, hagl)
        self.ekf_flags = 0
        self.t_fc = {}          # msg name -> last receive time
        # VIO session state
        self.reset_counter = 0
        self.sessions = 0
        self.hist = []          # [(stamp, p_L)] of this session, last 3
        self.R_al = None        # alignment rotation (about z) and offset of this session
        self.off = None
        self.t_session = None
        self.last_stamp = None
        self.last_vel = None
        self.feats = {}         # "msckf"/"slam" -> (t_rx, count)
        self.xwin = []          # [(stamp, vio_pos_xy, flow_disp_xy)] for the VIO/flow cross-check
        self.flow_disp = [0.0, 0.0]  # integrated flow velocity, EKF-yaw frame, m
        self.flow_t = None
        self.flow_bad_until = -1.0
        self.flow_why = ""
        self.stats = {"poses": 0, "sent": 0, "fused": 0, "lag_min": 1e9, "lag_sum": 0.0, "q_sum": 0}
        self.last = {}

    # --- inputs ---
    def on_fc(self, name, sysid, compid, m, now):
        self.t_fc[name] = now
        if name == "HEARTBEAT" and compid == 1 and m["type"] not in (6, 18):
            self.fc_target = (sysid, compid)
            self.sysid = sysid
        elif name == "ATTITUDE":
            self.fc_yaw = m["yaw"]
        elif name == "LOCAL_POSITION_NED":
            self.fc_pos = (now, [m["x"], m["y"], m["z"]], [m["vx"], m["vy"], m["vz"]])
        elif name == "OPTICAL_FLOW":
            # ArduPilot's own OPTICAL_FLOW: flow_comp_m_x/y = body-rate-compensated flow, rad/s
            # (not metres, see GCS_MAVLINK::send_opticalflow), ground_distance = EKF height above
            # ground. Body velocity = (flow_y, -flow_x) * h: sign checked against the SITL truth
            # (real/laptop/sitl_vio_test.py, gain +1.0 on both axes, 2026-11-20).
            h = m["ground_distance"]
            self.flow = (now, m["flow_comp_m_y"] * h, -m["flow_comp_m_x"] * h, m["quality"], h)
            # integrate it (yaw-rotated) for the displacement cross-check; restart on gaps / bad flow
            good = m["quality"] >= 100 and 0.15 < h < 6.0 and self.fc_yaw is not None
            if good and self.flow_t is not None and 0 < now - self.flow_t < 0.3:
                dt = now - self.flow_t
                c, s_ = math.cos(self.fc_yaw), math.sin(self.fc_yaw)
                fx, fy = self.flow[1], self.flow[2]
                self.flow_disp[0] += (c * fx - s_ * fy) * dt
                self.flow_disp[1] += (s_ * fx + c * fy) * dt
            elif not good:
                self.xwin = []
            self.flow_t = now if good else None
        elif name == "EKF_STATUS_REPORT":
            self.ekf_flags = m["flags"]

    def on_features(self, kind, count, now):
        self.feats[kind] = (now, count)

    def on_pose(self, stamp, p, q_xyzw, cov, now):
        """stamp: s (Jetson clock); p, q_xyzw: OpenVINS p_IinG and R_ItoG; cov: 36 (pos, then ori)."""
        self.stats["poses"] += 1
        p_L, R_BL = ov_to_frd(p, q_xyzw)
        new = self.last_stamp is None or stamp <= self.last_stamp or stamp - self.last_stamp > self.gap_s
        if not new and self.hist:
            dt = stamp - self.hist[-1][0]
            jump = math.sqrt(sum((p_L[i] - self.hist[-1][1][i]) ** 2 for i in range(3)))
            new = jump > max(0.5, self.speed_max * 2 * dt)  # OpenVINS restarted at its origin
        self.last_stamp = stamp
        if not new and self.force_realign and self.R_al is not None:
            new = True  # diverged (quality -1) last pose: start over now, however young the session
            print("vio_mavlink: VIO diverged, re-aligning", flush=True)
        elif (not new and self.realign_after > 0 and self.t_good is not None and self.R_al is not None
                and now - max(self.t_good, self.t_session + self.settle_s) > self.realign_after):
            # (the settling time of a new session does not count, or it re-aligns forever)
            new = True  # unusable for a while: start over aligned to where the EKF is now
            print("vio_mavlink: VIO unusable %.1f s, re-aligning" % (now - self.t_good), flush=True)
        if new:
            self.hist, self.R_al, self.off, self.last_vel = [], None, None, None
            self.xwin = []
            self.sig_hist = []
            self.t_good = None
            self.force_realign = False
            self.t_session = now
            self.sessions += 1
            self.reset_counter = (self.reset_counter + 1) & 0xFF
        if self.R_al is None and not self.align(p_L, R_BL, stamp, now):
            return
        self.hist = (self.hist + [(stamp, p_L)])[-3:]
        if len(self.hist) < 3:
            return
        R = matmul(self.R_al, R_BL)
        pos = [a + b for a, b in zip(matvec(self.R_al, p_L), self.off)]
        vel = matvec(self.R_al, deriv3([h[0] for h in self.hist], [h[1] for h in self.hist]))
        q, why = self.quality(vel, cov, stamp, now)
        if q >= 50 or self.t_good is None:
            self.t_good = now
        # a divergence re-aligns at the next pose. Waiting for the timer instead (session < 1.5 s
        # old) let one sample reach quality 58, EKF3 switched to ExtNav and took VIO's bad
        # velocity (1.9 m/s), and the drone flew 5 m off over the box (sim, 2026-11-22)
        self.force_realign = q < 0 and self.realign_after > 0
        self.send_odometry(stamp, pos, R, vel, cov, q)
        lag = now - stamp
        st = self.stats
        st["sent"] += 1
        st["fused"] += q >= 50
        st["lag_min"] = min(st["lag_min"], lag)
        st["lag_sum"] += lag
        st["q_sum"] += max(q, 0)
        self.last = {"pos": pos, "vel": vel, "yaw": yaw_of(R), "q": q, "why": why, "lag": lag}
        if self.log:
            self.write_log(now, stamp, pos, vel, yaw_of(R), q, why)

    # --- logic ---
    def align(self, p_L, R_BL, stamp, now):
        """Rotate/shift this session onto the EKF's yaw and position. False = FC yaw unknown yet."""
        if self.fc_yaw is None:
            return False
        self.R_al = rot_z(wrap_pi(self.fc_yaw - yaw_of(R_BL)))
        rp = matvec(self.R_al, p_L)
        if self.fc_pos is not None and now - self.fc_pos[0] < 0.5:
            # the EKF position at the pose's time: back off by its velocity over the pose's age
            age = now - stamp
            ekf = [self.fc_pos[1][i] - self.fc_pos[2][i] * age for i in range(3)]
            self.off = [ekf[0] - rp[0], ekf[1] - rp[1], ekf[2] - rp[2]]
            src = "EKF position"
        elif self.last.get("pos") is not None:
            self.off = [self.last["pos"][i] - rp[i] for i in range(3)]
            src = "last VIO position"
        else:
            self.off = [-rp[0], -rp[1], -rp[2]]
            src = "origin (FC has no local position)"
        print("vio_mavlink: session %d (reset_counter %d) aligned: yaw %+.1f deg, position from %s" % (
            self.sessions, self.reset_counter, math.degrees(self.fc_yaw), src), flush=True)
        return True

    def quality(self, vel, cov, stamp, now):
        """(quality -1..100, reason of the cap)."""
        speed = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
        if speed > self.speed_max:
            return -1, "speed %.1f m/s" % speed
        if self.last_vel is not None and len(self.hist) == 3:
            dt = self.hist[2][0] - self.hist[1][0]
            acc = math.sqrt(sum((vel[i] - self.last_vel[i]) ** 2 for i in range(3))) / max(dt, 1e-3)
            self.last_vel = vel
            if acc > self.acc_max:
                return -1, "jump %.0f m/s2" % acc
        self.last_vel = vel
        q, why = 100, ""
        fresh = [c for (t, c) in self.feats.values() if now - t < 0.5]
        if fresh or self.feats:
            # no feature count for 0.5 s after there was one = 0 features, not "unknown": on the drone
            # facing a dark wall (12 image corners) quality read 100 with no count (2026-12-02)
            n = sum(fresh)
            qf = int(100 * min(1.0, max(0.0, (n - self.feat_min) / float(self.feat_good - self.feat_min))))
            if qf < q:
                q, why = qf, "features %d" % n
        sigma = math.sqrt(max(cov[0], 0) + max(cov[7], 0))
        if self.sigma_rate > 0:
            self.sig_hist = [s for s in self.sig_hist if stamp - s[0] <= 2.0] + [(stamp, sigma)]
            s0 = self.sig_hist[0]
            rate = (sigma - s0[1]) / max(stamp - s0[0], 0.5)
            if rate > self.sigma_rate and q > 30:
                q, why = 30, "sigma growing %.2f m/s" % rate
        elif sigma > self.sigma_bad and q > 30:
            q, why = 30, "sigma %.2f m" % sigma
        if now - self.t_session < self.settle_s and q > 40:
            q, why = 40, "settling"
        if self.flow_check and self.flow is not None and self.flow_t is not None and now - self.flow_t < 0.3:
            pos = self.hist[-1][1]
            self.xwin = [w for w in self.xwin if stamp - w[0] <= 2.0] + [(stamp, (pos[0], pos[1]), tuple(self.flow_disp))]
            w0, w1 = self.xwin[0], self.xwin[-1]
            if w1[0] - w0[0] >= 1.5:
                dv = math.hypot(w1[1][0] - w0[1][0], w1[1][1] - w0[1][1])
                df = math.hypot(w1[2][0] - w0[2][0], w1[2][1] - w0[2][1])
                if abs(dv - df) > max(0.3, 0.3 * max(dv, df)):
                    self.flow_bad_until = now + 2.0
                    self.flow_why = "VIO moved %.2f m vs flow %.2f m in 2 s" % (dv, df)
        elif self.flow_check:
            self.xwin = []
        if now < self.flow_bad_until and q > 30:
            q, why = 30, self.flow_why
        return max(q, 1), why

    # --- outputs ---
    def _frame(self, msgid, crc, payload, compid=COMPID_VIO):
        self.outq.append(frame_v2(msgid, crc, payload, self.seq, self.sysid, compid))
        self.seq += 1

    def send_odometry(self, stamp, pos, R, vel_L, cov, quality):
        w, x, y, z = quat_from_mat(R)
        vb = matvec(transpose(R), vel_L)  # ODOMETRY velocity is in the child (body) frame
        pc = [NAN] * 21
        vc = [NAN] * 21
        for i in range(6):
            pc[ut_index(i, i)] = max(cov[i * 7], 0.0)
        payload = struct.pack("<Qfff4fffffff21f21fBBBBb", int(stamp * 1e6), pos[0], pos[1], pos[2],
                              w, x, y, z, vb[0], vb[1], vb[2], NAN, NAN, NAN, *(pc + vc),
                              MAV_FRAME_LOCAL_FRD, MAV_FRAME_BODY_FRD, self.reset_counter,
                              MAV_ESTIMATOR_TYPE_VIO, quality)
        self._frame(331, CRC_ODOMETRY, payload)

    def heartbeat(self):
        # MAV_TYPE_ONBOARD_CONTROLLER 18, MAV_AUTOPILOT_INVALID 8, MAV_STATE_ACTIVE 4
        self._frame(0, CRC_HEARTBEAT, struct.pack("<IBBBBB", 0, 18, 8, 0, 4, 3))

    def request(self, rates):
        """Ask the FC for the messages this needs (lost on an FC reboot: call every few s)."""
        if self.fc_target is None:
            return
        for name, hz in rates.items():
            payload = struct.pack("<fffffffHBBB", float(ID_BY_NAME[name]), 1e6 / hz, 0, 0, 0, 0, 0,
                                  MAV_CMD_SET_MESSAGE_INTERVAL, self.fc_target[0], self.fc_target[1], 0)
            self._frame(76, CRC_COMMAND_LONG, payload)

    def out(self):
        q, self.outq = self.outq, []
        return q

    def write_log(self, now, stamp, pos, vel, yaw, q, why):
        fp = self.fc_pos[1] + self.fc_pos[2] if self.fc_pos else [NAN] * 6
        fl = self.flow[1:5] if self.flow else (NAN,) * 4
        self.log.write(("%.3f,%.3f,%d,%d,%d" + ",%.3f" * 3 + ",%.3f" * 3 + ",%.2f" + ",%.3f" * 6 +
                        ",%.2f" + ",%.3f,%.3f,%d,%.2f,%d,%s\n") % (
            now, stamp, self.sessions, self.reset_counter, q, *pos, *vel, math.degrees(yaw), *fp,
            math.degrees(self.fc_yaw) if self.fc_yaw is not None else NAN, fl[0], fl[1], fl[2], fl[3],
            self.ekf_flags, why.replace(",", ";")))

    LOG_HEADER = ("t,stamp,session,reset_counter,quality,x,y,z,vx,vy,vz,yaw_deg,fc_x,fc_y,fc_z,"
                  "fc_vx,fc_vy,fc_vz,fc_yaw_deg,flow_vx_body,flow_vy_body,flow_quality,hagl,ekf_flags,why\n")


def ros_main(a, br, sock, dest):
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import PointCloud2

    rclpy.init()
    node = rclpy.create_node("vio_mavlink")

    def on_pose(m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        br.on_pose(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z),
                   (o.x, o.y, o.z, o.w), list(m.pose.covariance), time.time())

    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 20)
    if not a.no_features:
        for kind in ("msckf", "slam"):
            node.create_subscription(PointCloud2, "/ov_msckf/points_" + kind,
                                     lambda m, k=kind: br.on_features(k, m.width * m.height, time.time()), 5)
    parser = Parser()
    rates = {"ATTITUDE": 20, "LOCAL_POSITION_NED": 20, "OPTICAL_FLOW": 20, "EKF_STATUS_REPORT": 2}
    t_hb = t_req = t_print = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.time()
            while True:
                try:
                    data, _ = sock.recvfrom(65535)
                except (BlockingIOError, InterruptedError):
                    break
                for name, sysid, compid, m, _raw in parser.feed(data):
                    if name is not None:
                        br.on_fc(name, sysid, compid, m, now)
            if now - t_hb >= 1.0:
                br.heartbeat()  # also keeps us registered as a router peer
                t_hb = now
            if now - t_req >= 5.0:
                br.request(rates)
                t_req = now
            for f in br.out():
                sock.sendto(f, dest)
            if now - t_print >= 5.0:
                st = br.stats
                n = max(st["sent"], 1)
                if br.fc_target is None:
                    msg = "waiting for the FC heartbeat via the router %s:%d" % dest
                else:
                    msg = "poses %d, sent %d (%.0f %% fused, mean quality %.0f), lag min %.0f / mean %.0f ms" % (
                        st["poses"], st["sent"], 100.0 * st["fused"] / n, st["q_sum"] / float(n),
                        st["lag_min"] * 1e3 if st["sent"] else 0, st["lag_sum"] / n * 1e3)
                    if br.last:
                        msg += " | q %d %s | pos %+.2f %+.2f | session %d" % (
                            br.last["q"], br.last["why"], br.last["pos"][0], br.last["pos"][1], br.sessions)
                    if br.fc_pos:
                        msg += " | EKF %+.2f %+.2f" % tuple(br.fc_pos[1][:2])
                print("vio_mavlink: " + msg, flush=True)
                br.stats = {"poses": 0, "sent": 0, "fused": 0, "lag_min": 1e9, "lag_sum": 0.0, "q_sum": 0}
                t_print = now
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="127.0.0.1:14600", help="fc_mavlink_imu.py --udp address")
    ap.add_argument("--feat-min", type=int, default=3)
    ap.add_argument("--feat-good", type=int, default=15)
    ap.add_argument("--sigma-rate", type=float, default=0.0,
                    help="m/s: rate the VIO position sigma by its growth over 2 s (0 = absolute 0.3 m rule)")
    ap.add_argument("--realign-after", type=float, default=0.0,
                    help="s: re-align VIO to the EKF after it was unusable this long or jumped (0 = off)")
    ap.add_argument("--no-features", action="store_true", help="don't subscribe to /ov_msckf/points_*")
    ap.add_argument("--no-flow-check", action="store_true")
    ap.add_argument("--log", help="directory for a CSV per run")
    a = ap.parse_args()
    host, port = a.router.rsplit(":", 1)
    dest = (host, int(port))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.setblocking(False)
    log = None
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        path = os.path.join(a.log, "vio_fc_%s.csv" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
        log = open(path, "w", buffering=1)
        log.write(Bridge.LOG_HEADER)
        print("vio_mavlink: logging %s" % path, flush=True)
    br = Bridge(a.feat_min, a.feat_good, flow_check=not a.no_flow_check, log=log,
                sigma_rate=a.sigma_rate, realign_after=a.realign_after)
    ros_main(a, br, sock, dest)


if __name__ == "__main__":
    sys.exit(main())
