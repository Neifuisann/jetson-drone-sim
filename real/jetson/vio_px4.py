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
    e = "<" if b[1] == 1 else ">"
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = 16 + n
    o += (-(o - 4)) % 4  # CDR alignment is relative to the end of the encapsulation header
    h, w = struct.unpack_from(e + "II", b, o)
    return h * w


def quat_wxyz(R):
    """Rotation matrix (list of rows) -> Hamilton quaternion w, x, y, z."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return 0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s
    if R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        return (R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s
    if R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        return (R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s
    s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
    return (R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s


def yaw_from_q(w, x, y, z):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Px4Bridge(Bridge):
    """Bridge whose output is a list of dicts for VehicleOdometry instead of MAVLink frames."""

    def __init__(self, pos_std=0.15, vel_std=0.25, q_recover=65, q_hold=0.5, vel_deriv3=False,
                 defer_align=True, **kw):
        kw.setdefault("flow_check", False)
        Bridge.__init__(self, **kw)
        self.pos_std, self.vel_std = pos_std, vel_std
        self.q_recover, self.q_hold = q_recover, q_hold
        self.vel_deriv3 = vel_deriv3
        self.defer_align = defer_align
        self._q_low = False
        self._t_q_ok = None
        self._hyst_sess = 0
        self.odo = []

    def align(self, p_L, R_BL, stamp, now):
        if self.defer_align and self.feats:
            fresh = [c for (t, c) in self.feats.values() if now - t < 0.5]
            if sum(fresh) < self.feat_min:
                return False
        return Bridge.align(self, p_L, R_BL, stamp, now)

    def quality(self, vel, cov, stamp, now):
        if self.sessions != self._hyst_sess:
            self._hyst_sess = self.sessions
            self._q_low = False
            self._t_q_ok = None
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
                    if self._t_q_ok is None:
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
        if not self.vel_deriv3 and len(self.hist) == 3 and self.R_al is not None and self.hist[2][0] > self.hist[0][0]:
            dt2 = self.hist[2][0] - self.hist[0][0]
            vel_L = matvec(self.R_al, [(self.hist[2][1][i] - self.hist[0][1][i]) / dt2 for i in range(3)])
        # R: body FRD -> aligned local FRD; vel_L in the local frame -> body
        vb = [sum(R[j][i] * vel_L[j] for j in range(3)) for i in range(3)]
        ori = [max(cov[(3 + i) * 7], 1e-6) if len(cov) == 36 else 1e-4 for i in range(3)]
        self.odo.append({"stamp": stamp, "pos": list(pos), "q": quat_wxyz(R), "vel_body": vb,
                         "pos_var": [self.pos_std ** 2] * 3, "ori_var": ori,
                         "vel_var": [self.vel_std ** 2] * 3, "reset_counter": self.reset_counter,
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
          "lag": [], "truth_t": -1.0, "att": None, "last_pose": -1e9, "last_init": -1e9,
          "last_att_w": -1e9, "last_rc_w": -1e9,
          "s_hist": collections.deque(maxlen=400), "s_t0": time.time()}
    fcs = {}  # FC status topics (see keep() below), newest message of each

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_att(raw):
        # vehicle_attitude runs ~99 Hz (unthrottled on PX4); raw CDR + 25 Hz decimation cuts CPU drastically
        w_now = time.monotonic()
        if not (a.sim and len(st["offsets"]) < 100) and w_now - st["last_att_w"] < 0.04:
            return
        st["last_att_w"] = w_now
        ts, tss, qw, qx, qy, qz = att_parser.unpack(raw)
        n = now_s()
        if a.sim and len(st["offsets"]) < 100:
            st["off_us"] = sim_offset_us(st["offsets"], ts, n)
        br.on_fc("ATTITUDE", 1, 1, {"yaw": yaw_from_q(qw, qx, qy, qz)}, n)
        st["att"] = (tss, (qw, qx, qy, qz))

    def on_lpos(raw):
        (_ts, tss, xy_valid, z_valid, v_xy_valid, _v_z_valid,
         x, y, z, _xy_rst, vx, vy, vz, _vxy_rst, _hdg_rst,
         dist_bottom_valid, dist_bottom) = lpos_parser.unpack(raw)
        fcs["rng"] = {"_t": time.time(), "dist_bottom": round(float(dist_bottom), 3),
                      "dist_bottom_valid": dist_bottom_valid, "z_valid": z_valid,
                      "xy_valid": xy_valid, "v_xy_valid": v_xy_valid}
        if not (xy_valid and math.isfinite(x)):
            return
        now = now_s()
        br.on_fc("LOCAL_POSITION_NED", 1, 1, {"x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz}, now)
        if (pub_init is not None and st["att"] is not None and st["off_us"] is not None and v_xy_valid
                and now - st["last_pose"] > 0.3 and now - st["last_init"] >= 0.05):
            # FC state as an OpenVINS start state: global frame north-west-up, body FLU (the FC IMU as
            # px4_imu_to_ros.py / fc_mavlink_imu.py publish it). NED/FRD -> NWU/FLU = conjugation by a
            # 180 deg turn about x: q (w, x, y, z) -> (w, x, -y, -z), vectors (x, -y, -z).
            qw, qx, qy, qz = st["att"][1]
            o = Odometry()
            t = (tss - st["off_us"]) * 1e-6
            o.header.stamp.sec = int(t)
            o.header.stamp.nanosec = int((t - int(t)) * 1e9)
            o.header.frame_id = "global"
            o.child_frame_id = "imu"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = x, -y, -z
            o.pose.pose.orientation.x, o.pose.pose.orientation.y = float(qx), float(-qy)
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(-qz), float(qw)
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = vx, -vy, -vz
            pub_init.publish(o)
            st["last_init"] = now

    def on_rc(raw):
        w_now = time.monotonic()
        if w_now - st["last_rc_w"] < 0.18:
            return
        st["last_rc_w"] = w_now
        _ts, valid, src, roll, pitch, yaw, th, a1, a2, a3, a4, a5, a6 = rc_parser.unpack(raw)
        fcs["rc"] = {"_t": time.time(), "valid": valid, "data_source": src,
                     "roll": round(float(roll), 3), "pitch": round(float(pitch), 3),
                     "yaw": round(float(yaw), 3), "throttle": round(float(th), 3),
                     "aux1": round(float(a1), 3), "aux2": round(float(a2), 3), "aux3": round(float(a3), 3),
                     "aux4": round(float(a4), 3), "aux5": round(float(a5), 3), "aux6": round(float(a6), 3)}

    def flush():
        if st["off_us"] is None:
            br.odo = []
            return
        for o in br.odo:
            msg = VehicleOdometry()
            t_now = now_s()
            msg.timestamp = int(t_now * 1e6 + st["off_us"])
            msg.timestamp_sample = int(o["stamp"] * 1e6 + st["off_us"])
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
            st["lag"].append(lag)
            st["s_hist"].append((time.time(), lag))
        br.odo = []

    def on_pose(m):
        n = now_s()
        st["last_pose"] = n
        p, o = m.pose.pose.position, m.pose.pose.orientation
        br.on_pose(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z),
                   (o.x, o.y, o.z, o.w), list(m.pose.covariance), n)
        flush()

    def on_truth(m):
        # ground truth (world ENU, body FLU) as if it were OpenVINS output (gravity-aligned, z up)
        n = now_s()
        st["last_pose"] = n
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - st["truth_t"] < 1.0 / a.rate:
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
            d = {"_t": time.time()}
            if true_bools:  # failsafe_flags: only the names that are set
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
        while st["s_hist"] and now - st["s_hist"][0][0] > 2.0:
            st["s_hist"].popleft()
        win = min(2.0, max(now - st["s_t0"], 0.2))
        lag = sorted(x[1] for x in st["s_hist"])
        o = {"t": now, "rate_hz": round(len(st["s_hist"]) / win, 1),
             "lag_ms": round(lag[len(lag) // 2] * 1e3) if lag else None,
             "session": br.sessions, "waiting_fc": st["off_us"] is None}
        if br.last:
            o.update({"q": br.last["q"], "why": br.last["why"], "vio_pos": [round(v, 3) for v in br.last["pos"]],
                      "vio_yaw": round(br.last["yaw"], 3)})
        if br.fc_pos:
            o.update({"ekf_age": round(now_s() - br.fc_pos[0], 2),
                      "ekf_pos": [round(v, 3) for v in br.fc_pos[1]], "ekf_vel": [round(v, 3) for v in br.fc_pos[2]]})
        if st["att"] is not None:
            w, x, y, z = st["att"][1]
            o["att_deg"] = [round(math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), 1),
                            round(math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))), 1),
                            round(math.degrees(yaw_from_q(w, x, y, z)), 1)]
        o["fc"] = {k: dict((f, v) for f, v in d.items() if f != "_t") for k, d in fcs.items()}
        for k, d in fcs.items():
            o["fc"][k]["age"] = round(now - d["_t"], 2)
        try:
            d_sf = os.path.dirname(a.state_file)
            if d_sf:
                os.makedirs(d_sf, exist_ok=True)
            tmp = a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(o, f)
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


if __name__ == "__main__":
    sys.exit(main())
