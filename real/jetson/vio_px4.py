#!/usr/bin/env python3
"""OpenVINS pose -> PX4 EKF2 external vision (/fmu/in/vehicle_visual_odometry over uXRCE-DDS), for the
Kakute H7 drone on PX4 v1.17 (docs/vio-px4.md). The ArduPilot version is vio_mavlink.py; this one reuses
its Bridge (quality score, per-session alignment, divergence and re-align rules) and only swaps the I/O.

  python3 vio_px4.py [--frame ned] [--realign-after 0] [--pos-std 0.15] [--vel-std 0.25] [--speed-max 2.5] [--sim]
  python3 vio_px4.py --truth           SITL only: send the simulator's ground truth instead (a "mocap"
                                       drone that flies exactly where it is told; for data flights)

Why the defaults:
  same Bridge as vio_mavlink.py  every lesson from the ArduPilot sim (quality from the SLAM feature count,
                     sigma-growth cap, divergence -> -1, re-align after an outage) applies unchanged; the
                     VIO/flow cross-check is off because PX4's DDS client sends no flow (no topic for it in
                     dds_topics.yaml; adding one is a firmware change).
  --frame ned, velocity BODY_FRD  each OpenVINS session is rotated and shifted onto the EKF's yaw and
                     position before it is sent (Bridge.align), so the pose already is in the EKF's NED
                     frame. Sent as NED, EKF2 fuses EV yaw (EKF2_EV_CTRL bit 3) as a plain measurement.
                     As FRD (--frame frd), EKF2 v1.17 resets its yaw to EV and clears yaw_align every time
                     EV yaw fusion (re)starts, so each quality dip below EKF2_EV_QMIN (fast turns: SLAM
                     features 0-5) became two yaw resets (EV -> compass realign -> EV), up to 1.8 rad, and
                     the drone flew 1.9 m off a 3 m square (SITL 2026-12-01). With EV yaw off, FRD lets
                     EKF2 low-pass the VIO-vs-compass heading (_ev_q_error_filt) instead.
  reset_counter      +1 per OpenVINS session. EKF2 then resets its position to the EV position (no GPS):
                     with the alignment above that is the position it already had. When OpenVINS jumps
                     or resets during a 0-feature blind spot (fast turn / textureless wall), Px4Bridge
                     defers aligning the new session until tracked features >= --feat-min (--no-defer-align
                     to disable) so the offset is never locked on junk 0-feature poses.
  --realign-after 0  no new session while OpenVINS keeps running: EKF2 already ignores samples under
                     EKF2_EV_QMIN, and on PX4 a re-aligned session takes whatever heading the EKF drifted to
                     while VIO was out. With EV yaw fused that error then stays for good: 18 re-aligns in
                     one 3 m square at the vio_mavlink.py default of 1 s, EKF heading 67 deg off (SITL
                     2026-12-01). A restarted OpenVINS (new origin, time gap) still starts a new session.
  quality + hysteresis (--q-recover 65, --q-hold 0.5)
                     Bridge quality (-1..100; -1 = diverged -> 0). Set EKF2_EV_QMIN 50: below it EKF2 stops
                     fusing EV and the flow carries alone, exactly as VISO_QUAL_MIN 50 on ArduPilot.
                     With EV yaw fused, every flicker back >= 50 restarts ev_yaw -> yaw_alignment_changed ->
                     hard EKF2 velocity reset (log67_flight.ulg: 10 re-entries caused roll/pitch kicks up
                     to 8-14 deg during turns). Holding quality < 50 until >= --q-recover for --q-hold s
                     cuts log67 re-entries from 10 to 2.
  --pos-std 0.15     position std sent in the message (EKF2_EV_NOISE_MD 0 takes max(this, EKF2_EVP_NOISE)).
                     Not OpenVINS's own sigma: that is the uncertainty since take-off and only grows, so
                     sending it would make EKF2 trust VIO less the longer it flies (the same trap that left
                     VIO fused 0-20 % of a long flight on ArduPilot, sim 2026-11-22). VIO drifts 1-3 % of
                     the path, flow 3-4 %: VIO position is the better anchor for the whole flight. The growth
                     of the sigma still caps the quality (--sigma-rate).
  --speed-max 2.5    VIO faster than this (m/s) is quality -1, never fused (the Bridge default, 5 m/s, is for
                     outdoor ArduPilot flights). A drone flown indoors in Position mode stays under ~1.5 m/s,
                     while a diverging OpenVINS runs at 3-5 m/s with a quality that says nothing: replayed
                     through this script, rec_20261202_121922 (drone walked across the hall, VIO lost at
                     ~90 s on open shiny floor) had 71 % of the poses in 88-112 s at quality >= 50 with a
                     median 3.3 m/s; with 2.5 m/s, 26 %; the good stretches stayed at 94 % fused
                     (2026-12-02). vio_bench.sh --px4 also has vio_view.py restart OpenVINS after 0.5 s above
                     the same speed (it then starts from the FC's state, --init-topic).
  --vel-std 0.25 + 2-step secant velocity
                     Bridge.on_pose uses the 3-point derivative for speed/jump divergence checks, while
                     send_odometry sends the smoother 2-step secant over 2 frames (cuts log67 peak in-place
                     turn velocity spikes from 1.49 to 0.59 m/s) with std 0.25 m/s (was 0.1) so EKF2 does
                     not pull tightly to finite-difference pose velocity over the optical flow.
  --init-topic       publishes /ov_msckf/init_state at 20 Hz only while OpenVINS poses have been silent
                     > 0.3 s (startup or mid-air restart), avoiding 50-100 Hz serialization overhead in
                     normal flight.
  --state-file F     every 0.2 s (5 Hz) a small JSON (VIO quality + reason, aligned VIO position, EKF
                     position / velocity / attitude, FC telemetry, lag, send rate, session) for bench_ctl.py
                     /flight and the laptop's flight_console.py. vio_bench.sh --px4 passes
                     /dev/shm/drone_vio/.vio_px4.json.
  timestamp_sample   pose stamp moved onto PX4's clock. Real drone (UXRCE_DDS_SYNCT 1): the DDS client
                     already converts between the Jetson's clock and PX4's, offset 0. SITL (SYNCT 0, --sim):
                     PX4 runs on its own time; the offset to ROS /clock is measured from the newest
                     vehicle_attitude stamps (median of PX4 stamp - ROS time over the first 100 messages).
                     A stale /clock tick can make the maximum hundreds of ms too large.
  PX4 side (real/params/kakuteh7_px4_vio.params): EKF2_EV_CTRL 5 (horizontal position + velocity; height
                     stays on the rangefinder, yaw on the compass), EKF2_EV_QMIN 50, EKF2_EV_DELAY = the
                     "lag" this prints + the DDS link.

Inputs: /ov_msckf/poseimu (or --pose-topic: lidar_loc.py's drift-corrected copy), /ov_msckf/points_msckf|slam (feature count), /fmu/out/vehicle_attitude,
/fmu/out/vehicle_local_position(_v1). Output: /fmu/in/vehicle_visual_odometry (px4_msgs VehicleOdometry v0).
Runs next to OpenVINS (drone-ros:vio container, needs px4_msgs) or on the laptop in SITL.
Python 3.6-safe.
"""
import argparse
import collections
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vio_mavlink import Bridge, matvec  # noqa: E402

NAN = float("nan")


def sim_offset_us(samples, stamp_us, ros_s):
    """Calibrate on 100 attitude messages, tolerating delayed ROS clock ticks."""
    if ros_s > 0 and len(samples) < 100:
        samples.append(stamp_us - ros_s * 1e6)
    return statistics.median(samples) if len(samples) >= 20 else None


def cloud_count(b):
    """width x height of a serialized (CDR) sensor_msgs/PointCloud2, without decoding the points:
    encapsulation (4) + stamp (8) + frame_id (uint32 length incl. NUL, bytes, pad to 4) + height + width."""
    import struct
    if not b or len(b) < 16:
        return 0
    e = "<" if (b[1] & 1) else ">"
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = 16 + n
    o += (-(o - 4)) % 4  # CDR alignment is relative to the end of the encapsulation header
    if o < 16 or o + 8 > len(b):
        return 0
    h, w = struct.unpack_from(e + "II", b, o)
    return int(h) * int(w)


def _ros_stamp(t):
    """Convert float seconds -> ROS 2 (int32 sec, uint32 nanosec in [0, 999999999])."""
    if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0.0:
        return 0, 0
    sec = int(math.floor(t))
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1000000000:
        sec += nsec // 1000000000
        nsec = nsec % 1000000000
    elif nsec < 0:
        nsec = 0
    if sec > 2147483647:
        sec = 2147483647
    return sec, nsec


def _sanitize_json(obj):
    """Recursively replace non-finite floats with None so json.dump(..., allow_nan=False) never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def quat_wxyz(R):
    """Rotation matrix (list of rows) -> unit Hamilton quaternion (w, x, y, z); identity fallback if degenerate."""
    try:
        r00, r01, r02 = float(R[0][0]), float(R[0][1]), float(R[0][2])
        r10, r11, r12 = float(R[1][0]), float(R[1][1]), float(R[1][2])
        r20, r21, r22 = float(R[2][0]), float(R[2][1]), float(R[2][2])
    except (TypeError, ValueError, IndexError):
        return 1.0, 0.0, 0.0, 0.0
    if not all(math.isfinite(v) for v in (r00, r01, r02, r10, r11, r12, r20, r21, r22)):
        return 1.0, 0.0, 0.0, 0.0
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(max(tr + 1.0, 0.0)) * 2.0
        if s <= 1e-12:
            return 1.0, 0.0, 0.0, 0.0
        q = (0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s)
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(max(1.0 + r00 - r11 - r22, 0.0)) * 2.0
        if s <= 1e-12:
            return 1.0, 0.0, 0.0, 0.0
        q = ((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s)
    elif r11 > r22:
        s = math.sqrt(max(1.0 + r11 - r00 - r22, 0.0)) * 2.0
        if s <= 1e-12:
            return 1.0, 0.0, 0.0, 0.0
        q = ((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s)
    else:
        s = math.sqrt(max(1.0 + r22 - r00 - r11, 0.0)) * 2.0
        if s <= 1e-12:
            return 1.0, 0.0, 0.0, 0.0
        q = ((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s)
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if not math.isfinite(n) or n <= 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    return q[0] / n, q[1] / n, q[2] / n, q[3] / n


def yaw_from_q(w, x, y, z):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Px4Bridge(Bridge):
    """Bridge whose output is a list of dicts for VehicleOdometry instead of MAVLink frames."""

    def __init__(self, pos_std=0.15, vel_std=0.25, q_recover=65, q_hold=0.5, vel_deriv3=False,
                 defer_align=True, realign_cooldown_s=1.0, **kw):
        kw.setdefault("flow_check", False)
        Bridge.__init__(self, **kw)
        self.pos_std, self.vel_std = pos_std, vel_std
        self.q_recover, self.q_hold = q_recover, q_hold
        self.vel_deriv3 = vel_deriv3
        self.defer_align = defer_align
        self.realign_cooldown_s = max(0.0, float(realign_cooldown_s))
        self._q_low = False
        self._t_q_ok = None
        self._hyst_sess = 0
        self.odo = []

    def on_pose(self, stamp, p, q_xyzw, cov, now):
        """Validate pose/quaternion/covariance finiteness and rate-limit divergence realign storms."""
        try:
            st_f = float(stamp)
            now_f = float(now)
            p_f = (float(p[0]), float(p[1]), float(p[2]))
            q_f = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
        except (TypeError, ValueError, IndexError):
            self.stats["poses"] += 1
            self._q_low = True
            self._t_q_ok = None
            return
        q_norm = math.sqrt(q_f[0] * q_f[0] + q_f[1] * q_f[1] + q_f[2] * q_f[2] + q_f[3] * q_f[3])
        if not (math.isfinite(st_f) and math.isfinite(now_f)
                and all(math.isfinite(v) for v in p_f)
                and all(math.isfinite(v) for v in q_f)
                and math.isfinite(q_norm) and q_norm > 1e-6):
            self.stats["poses"] += 1
            self._q_low = True
            self._t_q_ok = None
            return
        q_unit = (q_f[0] / q_norm, q_f[1] / q_norm, q_f[2] / q_norm, q_f[3] / q_norm)

        # Sanitize covariance to 36 finite floats so NaN/Inf never leaks into sigma or ori_var
        if cov is not None and len(cov) == 36:
            cov_clean = []
            for idx, v in enumerate(cov):
                vf = float(v)
                if math.isfinite(vf):
                    cov_clean.append(vf)
                else:
                    cov_clean.append(1e-4 if (idx % 7 == 0) else 0.0)
        else:
            cov_clean = [1e-4 if (i % 7 == 0) else 0.0 for i in range(36)]

        # Drop sub-0.1ms duplicate timestamps that would blow up deriv3() / 2-step secant velocity
        if self.last_stamp is not None and 0.0 < (st_f - self.last_stamp) < 1e-4:
            self.stats["poses"] += 1
            return

        # Guard backward wall-clock jumps on session timers
        if self.t_session is not None and now_f < self.t_session:
            self.t_session = now_f
        if self.t_good is not None and now_f < self.t_good:
            self.t_good = now_f

        # Prevent 5-15 Hz session-realign storms during sustained divergence (repeated large jumps
        # or force_realign firing within realign_cooldown_s of the last session start)
        in_cooldown = (self.t_session is not None and self.realign_cooldown_s > 0.0
                       and 0.0 <= (now_f - self.t_session) < self.realign_cooldown_s)
        if in_cooldown:
            if self.force_realign:
                self.force_realign = False
            if (self.last_stamp is not None and st_f > self.last_stamp
                    and (st_f - self.last_stamp) <= self.gap_s and self.hist):
                p_L = (p_f[0], -p_f[1], -p_f[2])
                dt = st_f - self.hist[-1][0]
                jump = math.sqrt(sum((p_L[i] - self.hist[-1][1][i]) ** 2 for i in range(3)))
                if jump > max(0.5, self.speed_max * 2.0 * dt):
                    self.stats["poses"] += 1
                    self.last_stamp = st_f
                    self._q_low = True
                    self._t_q_ok = None
                    return

        Bridge.on_pose(self, st_f, p_f, q_unit, cov_clean, now_f)

    def align(self, p_L, R_BL, stamp, now):
        if self.fc_yaw is None or not math.isfinite(self.fc_yaw):
            return False
        if self.defer_align and self.feats:
            fresh = [c for (t, c) in self.feats.values() if 0.0 <= (now - t) < 0.5]
            if sum(fresh) < self.feat_min:
                return False
        # Do not let a future fc_pos timestamp (after a backward clock jump) look fresh to Bridge.align
        saved_fc_pos = None
        if self.fc_pos is not None:
            t_fp, fp_p, fp_v = self.fc_pos
            if (now < t_fp or not all(math.isfinite(v) for v in fp_p)
                    or not all(math.isfinite(v) for v in fp_v)):
                saved_fc_pos = self.fc_pos
                self.fc_pos = None
        try:
            return Bridge.align(self, p_L, R_BL, stamp, now)
        finally:
            if saved_fc_pos is not None:
                self.fc_pos = saved_fc_pos

    def quality(self, vel, cov, stamp, now):
        if self.sessions != self._hyst_sess:
            self._hyst_sess = self.sessions
            self._q_low = False
            self._t_q_ok = None
        if not all(math.isfinite(v) for v in vel):
            self._q_low = True
            self._t_q_ok = None
            return -1, "non-finite vel"
        q, why = Bridge.quality(self, vel, cov, stamp, now)
        if q < 0:
            self._q_low = True
            self._t_q_ok = None
            return q, why
        if self.q_hold > 0:
            if not self._q_low:
                if q < 50:
                    self._q_low = True
                    self._t_q_ok = None
            else:
                if q >= self.q_recover:
                    if self._t_q_ok is None or stamp < self._t_q_ok:
                        self._t_q_ok = stamp
                    if stamp - self._t_q_ok >= self.q_hold:
                        self._q_low = False
                        self._t_q_ok = None
                    else:
                        q = min(q, 49)
                        if not why:
                            why = "hyst"
                else:
                    self._t_q_ok = None
                    q = min(q, 49)
                    if not why:
                        why = "hyst"
        return q, why

    def send_odometry(self, stamp, pos, R, vel_L, cov, quality):
        if not self.vel_deriv3 and len(self.hist) == 3 and self.R_al is not None and (self.hist[2][0] - self.hist[0][0]) >= 1e-4:
            dt2 = self.hist[2][0] - self.hist[0][0]
            vel_L = matvec(self.R_al, [(self.hist[2][1][i] - self.hist[0][1][i]) / dt2 for i in range(3)])
        # R: body FRD -> aligned local FRD; vel_L in the local frame -> body
        vb = [sum(R[j][i] * vel_L[j] for j in range(3)) for i in range(3)]
        ori = [max(float(cov[(3 + i) * 7]), 1e-6)
               if (len(cov) == 36 and math.isfinite(cov[(3 + i) * 7])) else 1e-4
               for i in range(3)]
        pos_l = [float(v) for v in pos]
        q_out = quat_wxyz(R)
        pos_var = [self.pos_std ** 2] * 3
        vel_var = [self.vel_std ** 2] * 3
        if not (math.isfinite(stamp)
                and all(math.isfinite(v) for v in pos_l)
                and all(math.isfinite(v) for v in q_out)
                and all(math.isfinite(v) for v in vb)
                and all(math.isfinite(v) for v in ori)):
            return
        self.odo.append({"stamp": stamp, "pos": pos_l, "q": q_out, "vel_body": vb,
                         "pos_var": pos_var, "ori_var": ori,
                         "vel_var": vel_var, "reset_counter": self.reset_counter,
                         "quality": max(0, min(100, int(quality)))})

    def write_log(self, now, stamp, pos, vel, yaw, q, why):
        # Bridge.write_log formats the flow quality with %d; PX4 sends no flow here (NaN)
        if self.flow is None:
            self.flow = (now, NAN, NAN, -1, NAN)
        Bridge.write_log(self, now, stamp, pos, vel, yaw, q, why)
        if self.flow[3] == -1:
            self.flow = None

    def heartbeat(self):
        pass

    def request(self, rates):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-min", type=int, default=3)
    ap.add_argument("--speed-max", type=float, default=2.5,
                    help="m/s: faster VIO poses get quality -1 (not fused); see the header")
    ap.add_argument("--feat-good", type=int, default=15)
    ap.add_argument("--sigma-rate", type=float, default=0.05,
                    help="m/s: cap quality at 30 while OpenVINS's position sigma grows faster than this over 2 s "
                         "(0 = the absolute 0.3 m rule, which shuts VIO out on long flights)")
    ap.add_argument("--frame", choices=("ned", "frd"), default="ned", help="pose_frame sent to EKF2")
    ap.add_argument("--realign-after", type=float, default=0.0,
                    help="s: re-align VIO to the EKF after it was unusable this long or jumped (0 = off)")
    ap.add_argument("--pos-std", type=float, default=0.15)
    ap.add_argument("--vel-std", type=float, default=0.25)
    ap.add_argument("--q-recover", type=int, default=65,
                    help="quality >= this for --q-hold s before re-entering fusion after quality < 50")
    ap.add_argument("--q-hold", type=float, default=0.5,
                    help="s: hysteresis hold time above --q-recover (0 disables hysteresis)")
    ap.add_argument("--vel-deriv3", action="store_true",
                    help="send 3-point finite-difference velocity instead of 2-step secant (baseline test)")
    ap.add_argument("--no-defer-align", action="store_true",
                    help="align new sessions immediately even with < --feat-min tracked features")
    ap.add_argument("--no-features", action="store_true", help="don't subscribe to /ov_msckf/points_*")
    ap.add_argument("--points-prefix", default="/ov_msckf/points_",
                    help="topic prefix before msckf/slam point clouds")
    ap.add_argument("--pose-topic", default="/ov_msckf/poseimu",
                    help="PoseWithCovarianceStamped in OpenVINS's convention (/lidar_loc/poseimu = lidar-corrected)")
    ap.add_argument("--sim", action="store_true", help="SITL: use /clock and measure the PX4 time offset")
    ap.add_argument("--state-file", default="", help="write a small JSON state for the laptop console")
    ap.add_argument("--truth", action="store_true", help="SITL: send /sim/ground_truth/odom (implies --sim)")
    ap.add_argument("--rate", type=float, default=15.0, help="--truth: messages per second")
    ap.add_argument("--init-topic", default="",
                    help="publish the FC's state as an OpenVINS start state (needs sim/patches/openvins-init-state.patch, "
                         "OpenVINS -p topic_init_state:=<this>), e.g. /ov_msckf/init_state")
    ap.add_argument("--log", help="directory for a CSV per run")
    a = ap.parse_args()
    a.sim = a.sim or a.truth

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from px4_msgs.msg import ManualControlSetpoint, VehicleAttitude, VehicleLocalPosition, VehicleOdometry
    from px4_cdr import AttitudeParser, LocalPositionParser, ManualControlParser

    rclpy.init()
    node = rclpy.create_node("vio_px4", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", qos)
    pub_init = node.create_publisher(Odometry, a.init_topic, 10) if a.init_topic else None

    att_parser = AttitudeParser(VehicleAttitude)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    rc_parser = ManualControlParser(ManualControlSetpoint)

    log = None
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        path = os.path.join(a.log, "vio_px4_%s.csv" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
        log = open(path, "w", buffering=1)
        log.write(Bridge.LOG_HEADER)
        print("vio_px4: logging %s" % path, flush=True)
    br = Px4Bridge(pos_std=a.pos_std, vel_std=a.vel_std, q_recover=a.q_recover, q_hold=a.q_hold,
                   vel_deriv3=a.vel_deriv3, defer_align=not a.no_defer_align,
                   feat_min=a.feat_min, feat_good=a.feat_good, log=log,
                   sigma_rate=a.sigma_rate, realign_after=a.realign_after, speed_max=a.speed_max)
    st = {"off_us": 0 if not a.sim else None, "offsets": [], "t_print": 0.0, "pub": 0,
          "lag": [], "truth_t": None, "att": None, "last_pose": None, "last_init": None,
          "last_att_w": None, "last_rc_w": None,
          "s_hist": collections.deque(maxlen=400), "s_t0": time.monotonic()}
    fcs = {}  # FC status topics (see keep() below), newest message of each

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def age_clock():
        return now_s() if a.sim else time.monotonic()

    def on_att(raw):
        # vehicle_attitude runs ~99 Hz (unthrottled on PX4); raw CDR + 25 Hz decimation cuts CPU drastically
        w_now = time.monotonic()
        if (not (a.sim and len(st["offsets"]) < 100)
                and st["last_att_w"] is not None and 0.0 <= (w_now - st["last_att_w"]) < 0.04):
            return
        st["last_att_w"] = w_now
        ts, tss, qw, qx, qy, qz = att_parser.unpack(raw)
        if not all(math.isfinite(v) for v in (ts, tss, qw, qx, qy, qz)):
            return
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if not math.isfinite(qn) or qn <= 1e-6:
            return
        qw, qx, qy, qz = qw / qn, qx / qn, qy / qn, qz / qn
        n = now_s()
        if a.sim and len(st["offsets"]) < 100 and math.isfinite(n) and n > 0:
            st["off_us"] = sim_offset_us(st["offsets"], ts, n)
        yaw = yaw_from_q(qw, qx, qy, qz)
        if math.isfinite(yaw):
            br.on_fc("ATTITUDE", 1, 1, {"yaw": yaw}, n)
            st["att"] = (tss, (qw, qx, qy, qz))

    def on_lpos(raw):
        (_ts, tss, xy_valid, z_valid, v_xy_valid, _v_z_valid,
         x, y, z, _xy_rst, vx, vy, vz, _vxy_rst, _hdg_rst,
         dist_bottom_valid, dist_bottom) = lpos_parser.unpack(raw)
        db = round(float(dist_bottom), 3) if math.isfinite(dist_bottom) else None
        fcs["rng"] = {"_t": time.monotonic(), "dist_bottom": db,
                      "dist_bottom_valid": dist_bottom_valid, "z_valid": z_valid,
                      "xy_valid": xy_valid, "v_xy_valid": v_xy_valid}
        if not (xy_valid and all(math.isfinite(v) for v in (x, y, z, vx, vy, vz))):
            return
        now = now_s()
        br.on_fc("LOCAL_POSITION_NED", 1, 1, {"x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz}, now)
        t_age = age_clock()
        if st["last_pose"] is not None and t_age < st["last_pose"]:
            st["last_pose"] = None
        if st["last_init"] is not None and t_age < st["last_init"]:
            st["last_init"] = None
        pose_silent = (st["last_pose"] is None or (t_age - st["last_pose"]) > 0.3)
        init_ready = (st["last_init"] is None or (t_age - st["last_init"]) >= 0.05)
        if (pub_init is not None and st["att"] is not None and st["off_us"] is not None and v_xy_valid
                and pose_silent and init_ready):
            # FC state as an OpenVINS start state: global frame north-west-up, body FLU (the FC IMU as
            # px4_imu_to_ros.py / fc_mavlink_imu.py publish it). NED/FRD -> NWU/FLU = conjugation by a
            # 180 deg turn about x: q (w, x, y, z) -> (w, x, -y, -z), vectors (x, -y, -z).
            qw, qx, qy, qz = st["att"][1]
            o = Odometry()
            sec_i, nsec_i = _ros_stamp((tss - st["off_us"]) * 1e-6)
            o.header.stamp.sec = sec_i
            o.header.stamp.nanosec = nsec_i
            o.header.frame_id = "global"
            o.child_frame_id = "imu"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = x, -y, -z
            o.pose.pose.orientation.x, o.pose.pose.orientation.y = float(qx), float(-qy)
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(-qz), float(qw)
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = vx, -vy, -vz
            pub_init.publish(o)
            st["last_init"] = t_age

    def on_rc(raw):
        w_now = time.monotonic()
        if st["last_rc_w"] is not None and 0.0 <= (w_now - st["last_rc_w"]) < 0.18:
            return
        st["last_rc_w"] = w_now
        _ts, valid, src, roll, pitch, yaw, th, a1, a2, a3, a4, a5, a6 = rc_parser.unpack(raw)
        fcs["rc"] = {"_t": w_now, "valid": valid, "data_source": src,
                     "roll": round(float(roll), 3) if math.isfinite(roll) else None,
                     "pitch": round(float(pitch), 3) if math.isfinite(pitch) else None,
                     "yaw": round(float(yaw), 3) if math.isfinite(yaw) else None,
                     "throttle": round(float(th), 3) if math.isfinite(th) else None,
                     "aux1": round(float(a1), 3) if math.isfinite(a1) else None,
                     "aux2": round(float(a2), 3) if math.isfinite(a2) else None,
                     "aux3": round(float(a3), 3) if math.isfinite(a3) else None,
                     "aux4": round(float(a4), 3) if math.isfinite(a4) else None,
                     "aux5": round(float(a5), 3) if math.isfinite(a5) else None,
                     "aux6": round(float(a6), 3) if math.isfinite(a6) else None}

    def flush():
        if st["off_us"] is None:
            br.odo = []
            return
        for o in br.odo:
            t_now = now_s()
            ts_f = t_now * 1e6 + st["off_us"]
            tss_f = o["stamp"] * 1e6 + st["off_us"]
            if not (math.isfinite(ts_f) and math.isfinite(tss_f)):
                continue
            msg = VehicleOdometry()
            msg.timestamp = max(0, int(ts_f))
            msg.timestamp_sample = max(0, int(tss_f))
            msg.pose_frame = VehicleOdometry.POSE_FRAME_NED if a.frame == "ned" else VehicleOdometry.POSE_FRAME_FRD
            msg.position = [float(v) for v in o["pos"]]
            msg.q = [float(v) for v in o["q"]]
            msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_BODY_FRD
            msg.velocity = [float(v) for v in o["vel_body"]]
            msg.angular_velocity = [NAN, NAN, NAN]
            msg.position_variance = [float(v) for v in o["pos_var"]]
            msg.orientation_variance = [float(v) for v in o["ori_var"]]
            msg.velocity_variance = [float(v) for v in o["vel_var"]]
            msg.reset_counter = o["reset_counter"]
            msg.quality = o["quality"]
            pub.publish(msg)
            lag = t_now - o["stamp"]
            st["pub"] += 1
            if math.isfinite(lag):
                st["lag"].append(lag)
                st["s_hist"].append((time.monotonic(), lag))
        br.odo = []

    def on_pose(m):
        n = now_s()
        st["last_pose"] = age_clock()
        p, o = m.pose.pose.position, m.pose.pose.orientation
        br.on_pose(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z),
                   (o.x, o.y, o.z, o.w), list(m.pose.covariance), n)
        flush()

    def on_truth(m):
        # ground truth (world ENU, body FLU) as if it were OpenVINS output (gravity-aligned, z up)
        n = now_s()
        st["last_pose"] = age_clock()
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        rate = max(float(a.rate), 0.1)
        if st["truth_t"] is not None and 0.0 <= (t - st["truth_t"]) < 1.0 / rate:
            return
        st["truth_t"] = t
        p, o = m.pose.pose.position, m.pose.pose.orientation
        cov = [0.0] * 36
        for i in range(6):
            cov[i * 7] = 1e-4
        br.on_pose(t, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w), cov, n)
        flush()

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

    node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
    sub_first(VehicleLocalPosition, ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"),
              on_lpos, qos, raw=True)
    node.create_subscription(ManualControlSetpoint, "/fmu/out/manual_control_setpoint", on_rc, qos, raw=True)

    # FC status for the laptop console's field checks (real/laptop/preflight.py): on the drone the FC's only
    # link is this DDS one (TEL1), so arming, mode, pre-arm, battery, RC, EKF flags and failsafe flags come
    # from here. Each entry keeps the receive time; the state file carries their ages.
    import px4_msgs.msg as px4m

    def keep(key, fields=None, true_bools=False):
        def cb(m):
            d = {"_t": time.monotonic()}
            if true_bools:  # failsafe_flags: only the names that are set
                d["set"] = [f for f, ty in m.get_fields_and_field_types().items()
                            if ty == "boolean" and getattr(m, f)]
            for f in fields or ():
                v = getattr(m, f)
                d[f] = (round(float(v), 3) if math.isfinite(v) else None) if isinstance(v, float) else v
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
        t = getattr(px4m, typ, None)
        if t is None:
            continue
        # versioned topic name from the image px4_msgs (px4_msgs_update.sh; v1.18 VehicleStatus = _v4)
        ver = int(getattr(t, "MESSAGE_VERSION", 0) or 0)
        if ver > 0:
            names = tuple(names) + tuple("%s_v%d" % (n, ver) for n in names[:1] if "%s_v%d" % (n, ver) not in names)
        sub_first(t, tuple("/fmu/out/" + n for n in names), keep(key, fields, tb), qos)
    if a.truth:
        node.create_subscription(Odometry, "/sim/ground_truth/odom", on_truth, 50)
        br.feats = {}
    else:
        # depth 2, not 20: when this node falls behind (Python, ~200 callbacks/s on the Nano) a deep queue
        # delivered poses up to ~1 s old (lag 600-1000 ms, 2026-12-03); EKF2 drops > EKF2_DELAY_MAX anyway
        node.create_subscription(PoseWithCovarianceStamped, a.pose_topic, on_pose, 2)
        if not a.no_features:
            # until the first count arrives, assume 0 features (quality 1), not "unknown" (= 100)
            br.feats = {"msckf": (-1e9, 0), "slam": (-1e9, 0)}
            for kind in ("msckf", "slam"):
                # raw: only the point count is used, and rclpy decoding the whole cloud (2 x 9.5 Hz) cost
                # most of this node's CPU on Python 3.6
                node.create_subscription(PointCloud2, a.points_prefix + kind,
                                         lambda b, k=kind: br.on_features(k, cloud_count(b), now_s()), 2, raw=True)

    def report():
        lag = sorted(st["lag"])
        msg = "sent %d in 5 s" % st["pub"]
        if lag:
            msg += ", lag min %.0f / median %.0f ms" % (lag[0] * 1e3, lag[len(lag) // 2] * 1e3)
        if st["off_us"] is None:
            msg += " | waiting for PX4 vehicle_attitude (time offset)"
        elif a.sim:
            msg += " | PX4 - ROS time %.3f s" % (st["off_us"] / 1e6)
        if br.last:
            msg += " | q %d %s | pos %+.2f %+.2f | session %d" % (
                br.last["q"], br.last["why"], br.last["pos"][0], br.last["pos"][1], br.sessions)
        if br.fc_pos:
            msg += " | EKF %+.2f %+.2f" % tuple(br.fc_pos[1][:2])
        print("vio_px4: " + msg, flush=True)
        st["pub"], st["lag"] = 0, []

    def write_state():
        now = time.time()
        now_m = time.monotonic()
        while st["s_hist"] and (now_m - st["s_hist"][0][0] > 2.0 or now_m < st["s_hist"][0][0]):
            st["s_hist"].popleft()
        win = min(2.0, max(now_m - st["s_t0"], 0.2))
        lag = sorted(x[1] for x in st["s_hist"] if math.isfinite(x[1]))
        o = {"t": now, "rate_hz": round(len(st["s_hist"]) / win, 1),
             "lag_ms": round(lag[len(lag) // 2] * 1e3) if lag else None,
             "session": br.sessions, "waiting_fc": st["off_us"] is None}
        if br.last:
            o.update({"q": br.last["q"], "why": br.last["why"],
                      "vio_pos": [round(v, 3) if math.isfinite(v) else None for v in br.last["pos"]],
                      "vio_yaw": round(br.last["yaw"], 3) if math.isfinite(br.last["yaw"]) else None})
        if br.fc_pos:
            ekf_age = now_s() - br.fc_pos[0]
            o.update({"ekf_age": round(ekf_age, 2) if math.isfinite(ekf_age) else None,
                      "ekf_pos": [round(v, 3) if math.isfinite(v) else None for v in br.fc_pos[1]],
                      "ekf_vel": [round(v, 3) if math.isfinite(v) else None for v in br.fc_pos[2]]})
        if st["att"] is not None:
            w, x, y, z = st["att"][1]
            o["att_deg"] = [round(math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), 1),
                            round(math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))), 1),
                            round(math.degrees(yaw_from_q(w, x, y, z)), 1)]
        o["fc"] = {k: dict((f, v) for f, v in d.items() if f != "_t") for k, d in fcs.items()}
        for k, d in fcs.items():
            o["fc"][k]["age"] = round(max(0.0, now_m - d["_t"]), 2)
        o_clean = _sanitize_json(o)
        try:
            d_sf = os.path.dirname(a.state_file)
            if d_sf:
                os.makedirs(d_sf, exist_ok=True)
            tmp = a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(o_clean, f, allow_nan=False)
            os.replace(tmp, a.state_file)
        except OSError:
            pass

    from rclpy.clock import Clock, ClockType
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        node.create_timer(0.2, write_state, clock=Clock(clock_type=ClockType.STEADY_TIME))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if log is not None:
            try:
                log.close()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
