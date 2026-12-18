#!/usr/bin/env python3
"""Simulated belly-camera optical flow UDP publisher for PX4 SITL realism tests (Modes 1, 5, 6).

Subscribes to /sim/ground_truth/odom (and optionally /fmu/out/vehicle_local_position[_v*] for exact
rangefinder HAGL), inverts real/jetson/belly_calib.json to synthesize per-frame floor motion
(dx, dy, dyaw, nin), delays packets by --latency-ms (default 60 ms), and sends UDP JSON packets to
127.0.0.1:14670 in the exact wire format consumed by real/jetson/belly_vel.py.

Usage:
  source scripts/env.sh
  python3 scripts/sim_belly_flow.py --sim-time --port 14670 --rate 15 --latency-ms 60 \
      --white-floor-box "1.8,8.8,-3.2,3.2" --dropout "40-46"

Why each default is what it is:
  --port 14670         matches pos_supervisor.py --belly-port default and belly_flow.py --udp.
  --calib              defaults to real/jetson/belly_calib.json; inverting (k, Ag, Q, lever_wz)
                       means BellyVel.velocity() recovers the true body-FRD horizontal velocity.
  --rate 15 Hz         matches belly_cam.sh's 15 fps decimation (dt = 2/30 s, exact multiple of
                       BellyVel's fps=30 quantization grid).
  --latency-ms 60      matches BellyVel's default lat_s=0.06 s (USB + decode + shm arrival lag).
                       Packets carry arrival timestamp t = t_capture + latency_s in the same clock
                       domain as pos_supervisor.py (sim /clock when --sim-time, else wall time).
  --noise-px 0.5       Gaussian floor-tracking noise in pixels (converted via belly_calib.json's
                       f150=244.46 px -> ~0.035 m/s velocity std after 4-frame avg, matching
                       real log142/log145 median error 0.042 m/s). Set 0 for deterministic noiseless tests.
  --dropout "A-B,..."  time windows (s after take-off, truth z > z0 + 0.5 m) where tracking drops.
  --white-floor-box "x0,x1,y0,y1[;...]"
                       Gazebo world ENU (x, y) rectangle(s) representing smooth/glossy white floor
                       where KLT loses texture and sends dx=nan, dy=nan, nin=0 (or weak --weak-nin)
                       so BellyVel.velocity() cleanly gates to None (NaN).
  --rate-jitter-ms J   uniform +-J ms frame-interval jitter (default 0, models Nano/USB capture jitter).
  --yaw-blink-prob P   probability of NaN tracking blinks during fast yaw turns |wz| > --yaw-rate-thresh
                       (default 0.0; 0.26 models log27's 26 % yaw-turn blinks via 3-frame burst Markov chain).
  --yaw-spike-prob P   probability of transient velocity outlier spikes (--yaw-spike-mps, default 1.6 m/s)
                       during |wz| > --yaw-rate-thresh yaw turns (models log27 MTF-01/flow spikes).
  --rng-z-offset 0.12  fallback HAGL = max(0.05, z_enu - 0.12) matching x500_full's downward
                       lidar_sensor_link mount (-0.12 m in base_link) when FC dist_bottom is absent.
"""
import argparse
import collections
import json
import math
import os
import socket
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CALIB = os.path.join(REPO_ROOT, "real", "jetson", "belly_calib.json")


def parse_windows(spec):
    """Parse 'A-B,C-D' into list of (a, b) float tuples."""
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split("-", 1)
        lo, hi = float(a), float(b)
        out.append((min(lo, hi), max(lo, hi)))
    return out


def parse_boxes(specs):
    """Parse one or more 'x0,x1,y0,y1[;x2,x3,y2,y3]' strings into [(xmin, xmax, ymin, ymax), ...]."""
    out = []
    if not specs:
        return out
    if isinstance(specs, str):
        specs = [specs]
    for raw in specs:
        if not raw:
            continue
        for item in raw.split(";"):
            item = item.strip()
            if not item:
                continue
            toks = [float(v.strip()) for v in item.split(",")]
            if len(toks) != 4:
                raise ValueError("white-floor-box expects 4 floats x0,x1,y0,y1, got %r" % item)
            x0, x1, y0, y1 = toks
            out.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
    return out


def rot_from_quat_xyzw(qx, qy, qz, qw):
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix R (body -> world)."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=float)


def rotvec_from_rot(R):
    """Log map SO(3) -> 3-vector rotation axis * angle (rad)."""
    tr = max(-1.0, min(1.0, 0.5 * (float(R[0, 0] + R[1, 1] + R[2, 2]) - 1.0)))
    ang = math.acos(tr)
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    if ang < 1e-6:
        return 0.5 * skew
    s = math.sin(ang)
    if abs(s) < 1e-6:
        # Near pi: fall back to diagonal axis extraction
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0.0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0.0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0.0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        return axis * (ang / n) if n > 1e-12 else np.zeros(3, dtype=float)
    return (ang / (2.0 * s)) * skew


def exp_so3(w):
    """Rodrigues exponential map so(3) -> SO(3)."""
    ang = float(np.linalg.norm(w))
    if ang < 1e-8:
        K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=float)
        return np.eye(3, dtype=float) + K
    ax = w / ang
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=float)
    return np.eye(3, dtype=float) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


class BellyFlowSim(object):
    """Pure-Python/NumPy belly-camera flow synthesizer matching real/jetson/belly_vel.py.

    Testable standalone without ROS 2. Call `on_truth(...)` (or `synthesize_packet(...)`) to generate
    calibrated packets and `pop_due(t_now)` to drain the latency queue for UDP transmission.
    """

    def __init__(self, calib_path=DEFAULT_CALIB, rate_hz=15.0, latency_ms=60.0, noise_px=0.5,
                 seed=1, dropout_windows=None, white_floor_boxes=None, weak_nin=0, good_nin=110,
                 cam_fps=30, cam_above_rng=0.0, rng_z_offset=0.12,
                 rate_jitter_ms=0.0, yaw_blink_prob=0.0, yaw_rate_thresh=0.25,
                 yaw_blink_burst=3, yaw_spike_prob=0.0, yaw_spike_mps=1.6):
        with open(calib_path, "r") as f:
            c = json.load(f)
        self.k = float(c["k"])
        self.Ag = np.array(c["Ag"], dtype=float)
        self.Q = np.array(c["Q"], dtype=float)
        self.Q_inv_T = np.linalg.inv(self.Q.T)
        self.lever = np.array(c["lever_wz"], dtype=float)
        self.f150 = float(c.get("f150", 244.46199258915124))

        self.rate_hz = max(1.0, float(rate_hz))
        self.period_s = 1.0 / self.rate_hz
        self.latency_s = max(0.0, float(latency_ms) * 1e-3)
        self.rate_jitter_s = max(0.0, float(rate_jitter_ms) * 1e-3)
        self.yaw_blink_prob = max(0.0, min(1.0, float(yaw_blink_prob)))
        self.yaw_rate_thresh = max(0.0, float(yaw_rate_thresh))
        self.yaw_blink_burst = max(1, int(yaw_blink_burst))
        self.yaw_spike_prob = max(0.0, min(1.0, float(yaw_spike_prob)))
        self.yaw_spike_mps = max(0.0, float(yaw_spike_mps))
        self.noise_px = max(0.0, float(noise_px))
        self.rng = np.random.default_rng(int(seed) * 104729 + 17)
        self.dropout_windows = list(dropout_windows or [])
        self.white_floor_boxes = list(white_floor_boxes or [])
        self.weak_nin = int(max(0, weak_nin))
        self.good_nin = int(max(25, good_nin))
        self.cam_fps = int(max(1, cam_fps))
        self.cam_above_rng = float(cam_above_rng)
        self.rng_z_offset = float(rng_z_offset)

        self.z0 = None
        self.t_air = None
        self.fc_hagl = None  # (t, dist_bottom) from FC VehicleLocalPosition if available
        self._last_frame = None  # (t, pos_enu, R_enu_flu)
        self._next_emit_t = None
        self._yaw_blink_rem = 0
        self._queue = collections.deque()  # (t_due, pkt_dict)
        self.seq = 0
        self.n_dropped = 0
        self.n_yaw_blinks = 0
        self.n_yaw_spikes = 0
        self.n_emitted = 0

    def set_fc_hagl(self, t, dist_bottom, valid=True):
        if valid and math.isfinite(dist_bottom) and dist_bottom > 0.02:
            self.fc_hagl = (float(t), float(dist_bottom))

    def rel_t(self, t):
        if self.t_air is None:
            return -1.0
        return float(t) - self.t_air

    def in_dropout(self, t, pos_enu=None):
        """Return (dropped: bool, reason: str)."""
        rt = self.rel_t(t)
        if rt >= 0.0:
            for a, b in self.dropout_windows:
                if a <= rt <= b:
                    return True, "dropout_window"
        if pos_enu is not None:
            px, py = float(pos_enu[0]), float(pos_enu[1])
            for x0, x1, y0, y1 in self.white_floor_boxes:
                if x0 <= px <= x1 and y0 <= py <= y1:
                    return True, "white_floor"
        return False, ""

    def _quant_dt(self, dt):
        return max(1, int(round(dt * self.cam_fps))) / float(self.cam_fps)

    def _next_period(self):
        if self.rate_jitter_s <= 0.0:
            return self.period_s
        return max(0.015, self.period_s + float(self.rng.uniform(-self.rate_jitter_s, self.rate_jitter_s)))

    def _should_yaw_blink(self, wz):
        """Burst Markov blink during |wz| > yaw_rate_thresh with exact stationary prob p for any L >= 1."""
        p = self.yaw_blink_prob
        if p <= 0.0 or not math.isfinite(wz) or abs(wz) <= self.yaw_rate_thresh:
            self._yaw_blink_rem = 0
            return False
        if p >= 1.0:
            return True
        if self._yaw_blink_rem > 0:
            self._yaw_blink_rem -= 1
            return True
        L = self.yaw_blink_burst
        q = p / (p + float(L) * (1.0 - p))
        if float(self.rng.random()) < q:
            self._yaw_blink_rem = L - 1
            return True
        return False

    def synthesize_packet(self, t_cap, dt, v_frd, w_frd, hagl, pos_enu=None):
        """Build one belly_flow.py wire-format dict from body-FRD velocity, gyro, and HAGL."""
        dropped, _why = self.in_dropout(t_cap, pos_enu=pos_enu)
        gx, gy, gz = float(w_frd[0]), float(w_frd[1]), float(w_frd[2])
        yaw_blink = (not dropped) and self._should_yaw_blink(gz)
        if yaw_blink:
            dropped = True
            self.n_yaw_blinks += 1
        dt_raw = float(dt) if dt > 0.0 else self.period_s
        dt_q = self._quant_dt(dt_raw)
        dt_wire = dt_raw if (self.rate_jitter_s > 0.0 and 0.01 < dt_raw < 0.22) else dt_q
        t_arr = float(t_cap) + self.latency_s

        if dropped or not (math.isfinite(hagl) and hagl > 0.04):
            self.n_dropped += 1
            if self.weak_nin > 0 and not yaw_blink and not (not math.isfinite(hagl) or hagl <= 0.04):
                # Weak-tracking mode (< min_nin=25): noisy tiny displacement with low inliers
                dx = float(self.rng.normal(0.0, 0.05))
                dy = float(self.rng.normal(0.0, 0.05))
                dyaw = 0.0
                nin = self.weak_nin
            else:
                dx = float("nan")
                dy = float("nan")
                dyaw = float("nan")
                nin = 0
        else:
            h_eff = float(hagl) + self.cam_above_rng
            vf, vr = float(v_frd[0]), float(v_frd[1])
            if (self.yaw_spike_prob > 0.0 and self.yaw_spike_mps > 0.0
                    and math.isfinite(gz) and abs(gz) > self.yaw_rate_thresh
                    and float(self.rng.random()) < self.yaw_spike_prob):
                mag = self.yaw_spike_mps * float(self.rng.uniform(0.75, 1.25))
                az = float(self.rng.uniform(-math.pi, math.pi))
                vf += mag * math.cos(az)
                vr += mag * math.sin(az)
                self.n_yaw_spikes += 1
            # Exact inverse of real/jetson/belly_vel.py lines 211-213:
            #   trans = [dx, dy] - Ag @ (w[:2] * dt)
            #   vcam  = Q.T @ trans / k * h / dt
            #   v     = vcam - w[2] * lever
            vcam = np.array([vf, vr], dtype=float) + gz * self.lever
            trans = self.Q_inv_T.dot(vcam * (self.k * dt_q / h_eff))
            dxy = trans + self.Ag.dot(np.array([gx, gy], dtype=float) * dt_q)
            if self.noise_px > 0.0:
                sigma_u = self.noise_px / self.f150
                dxy = dxy + self.rng.normal(0.0, sigma_u, 2)
            dx, dy = float(dxy[0]), float(dxy[1])
            dyaw = float(gz * dt_q)
            if self.noise_px > 0.0:
                nin = int(max(35, self.good_nin + int(self.rng.integers(-12, 13))))
            else:
                nin = self.good_nin

        pkt = {
            "t": t_arr,
            "dt": dt_wire,
            "dx": dx,
            "dy": dy,
            "dyaw": dyaw,
            "nin": int(nin),
            "seq": int(self.seq),
        }
        self.seq += 1
        self.n_emitted += 1
        return pkt

    def on_truth(self, t, pos_enu, quat_xyzw, hagl=None):
        """Ingest one /sim/ground_truth/odom sample (ENU pos, FLU->ENU quat xyzw).

        Returns the newly queued packet (if a frame period elapsed), or None.
        Call `pop_due(t)` afterwards to retrieve all packets whose latency has elapsed.
        """
        t = float(t)
        p = np.asarray(pos_enu, dtype=float)
        R = rot_from_quat_xyzw(*quat_xyzw)

        if self.z0 is None:
            self.z0 = float(p[2])
        elif self.t_air is None and float(p[2]) > self.z0 + 0.5:
            self.t_air = t

        if self._last_frame is None:
            self._last_frame = (t, p.copy(), R)
            self._next_emit_t = t + self._next_period()
            return None

        t_prev, p_prev, R_prev = self._last_frame
        dt = t - t_prev
        if dt < 0.0:
            # Clock reset (e.g. sim restart): re-seed reference cleanly
            self._last_frame = (t, p.copy(), R)
            self._next_emit_t = t + self._next_period()
            self._queue.clear()
            return None
        if t + 1e-4 < self._next_emit_t or dt < 1e-4:
            return None
        if t - self._next_emit_t > 2.0 * self.period_s:
            self._next_emit_t = t + self._next_period()
        else:
            self._next_emit_t += self._next_period()

        dR = R_prev.T @ R
        dtheta_flu = rotvec_from_rot(dR)
        R_mid = R_prev @ exp_so3(0.5 * dtheta_flu)
        v_enu = (p - p_prev) / dt
        v_flu = R_mid.T @ v_enu
        # FLU (+x fwd, +y left, +z up) -> FRD (+x fwd, +y right, +z down)
        v_frd = np.array([v_flu[0], -v_flu[1], -v_flu[2]], dtype=float)
        w_frd = np.array([dtheta_flu[0], -dtheta_flu[1], -dtheta_flu[2]], dtype=float) / dt

        if hagl is not None and math.isfinite(hagl):
            h_use = float(hagl)
        elif self.fc_hagl is not None and abs(t - self.fc_hagl[0]) < 0.5:
            h_use = self.fc_hagl[1]
        else:
            h_use = max(0.05, float(p[2]) - self.rng_z_offset)

        pkt = self.synthesize_packet(t, dt, v_frd, w_frd, h_use, pos_enu=p)
        self._last_frame = (t, p.copy(), R)
        self._queue.append((pkt["t"], pkt))
        return pkt

    def pop_due(self, t_now):
        """Return list of all queued packets whose delivery time <= t_now."""
        t_now = float(t_now)
        ready = []
        while self._queue and self._queue[0][0] <= t_now + 1e-6:
            ready.append(self._queue.popleft()[1])
        return ready


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="UDP destination host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=14670, help="UDP destination port (default 14670)")
    ap.add_argument("--calib", default=DEFAULT_CALIB, help="path to belly_calib.json")
    ap.add_argument("--rate", type=float, default=15.0, help="output frame rate Hz (default 15)")
    ap.add_argument("--rate-jitter-ms", type=float, default=0.0,
                    help="uniform +-ms frame-interval jitter (default 0)")
    ap.add_argument("--latency-ms", type=float, default=60.0, help="simulated pipeline latency ms (default 60)")
    ap.add_argument("--noise-px", type=float, default=0.5, help="Gaussian tracking noise in pixels (default 0.5)")
    ap.add_argument("--seed", type=int, default=1, help="RNG seed (default 1)")
    ap.add_argument("--dropout", default="", help='comma list "A-B,C-D" s after take-off to drop tracking')
    ap.add_argument("--white-floor-box", action="append", default=[],
                    help='Gazebo ENU box "x0,x1,y0,y1[;...]" where tracking drops (repeatable)')
    ap.add_argument("--weak-nin", type=int, default=0,
                    help="inliers sent during dropout/white-floor (0 = NaN dx/dy, 1..19 = weak tracking)")
    ap.add_argument("--good-nin", type=int, default=110, help="nominal RANSAC inliers on textured floor")
    ap.add_argument("--yaw-blink-prob", type=float, default=0.0,
                    help="probability of NaN blink during |wz| > --yaw-rate-thresh yaw turns (e.g. 0.26)")
    ap.add_argument("--yaw-rate-thresh", type=float, default=0.25,
                    help="rad/s yaw rate threshold enabling --yaw-blink-prob / --yaw-spike-prob (default 0.25)")
    ap.add_argument("--yaw-blink-burst", type=int, default=3,
                    help="consecutive NaN frames per yaw blink burst (default 3, triggers BellyVel avg_s=0.25)")
    ap.add_argument("--yaw-spike-prob", type=float, default=0.0,
                    help="probability of transient vel outlier spike during |wz| > --yaw-rate-thresh turns")
    ap.add_argument("--yaw-spike-mps", type=float, default=1.6,
                    help="m/s nominal magnitude of yaw-turn velocity spikes (default 1.6)")
    ap.add_argument("--rng-z-offset", type=float, default=0.12,
                    help="m subtracted from ENU z when FC dist_bottom is unavailable (default 0.12)")
    ap.add_argument("--sim-time", action="store_true", help="use ROS /clock (sim time) for timestamps and timers")
    return ap


def main():
    a = build_arg_parser().parse_args()

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.parameter import Parameter

    try:
        from px4_msgs.msg import VehicleLocalPosition
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    except ImportError:
        VehicleLocalPosition = None

    sim = BellyFlowSim(
        calib_path=a.calib,
        rate_hz=a.rate,
        latency_ms=a.latency_ms,
        noise_px=a.noise_px,
        seed=a.seed,
        dropout_windows=parse_windows(a.dropout),
        white_floor_boxes=parse_boxes(a.white_floor_box),
        weak_nin=a.weak_nin,
        good_nin=a.good_nin,
        rng_z_offset=a.rng_z_offset,
        rate_jitter_ms=a.rate_jitter_ms,
        yaw_blink_prob=a.yaw_blink_prob,
        yaw_rate_thresh=a.yaw_rate_thresh,
        yaw_blink_burst=a.yaw_blink_burst,
        yaw_spike_prob=a.yaw_spike_prob,
        yaw_spike_mps=a.yaw_spike_mps,
    )

    dst = (a.host, int(a.port))
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    rclpy.init()
    node = rclpy.create_node("sim_belly_flow", parameter_overrides=[Parameter("use_sim_time", value=bool(a.sim_time))])
    logged = {"air": False, "drop_state": False}

    def now_s():
        if a.sim_time:
            return node.get_clock().now().nanoseconds * 1e-9
        return time.time()

    def send_due(t_now):
        for pkt in sim.pop_due(t_now):
            try:
                sk.sendto(json.dumps(pkt).encode(), dst)
            except OSError:
                pass

    def on_truth(m):
        if a.sim_time:
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if t <= 0.0:
                t = now_s()
        else:
            t = time.time()
        if t <= 0.0:
            return
        p = m.pose.pose.position
        o = m.pose.pose.orientation
        pos = (float(p.x), float(p.y), float(p.z))
        quat = (float(o.x), float(o.y), float(o.z), float(o.w))
        was_air = sim.t_air is not None
        pkt = sim.on_truth(t, pos, quat)
        if not was_air and sim.t_air is not None and not logged["air"]:
            logged["air"] = True
            print("sim_belly_flow: airborne at t=%.2f s" % sim.t_air, flush=True)
        if pkt is not None:
            is_drop = not (math.isfinite(pkt["dx"]) and math.isfinite(pkt["dy"])) or pkt["nin"] < 25
            if is_drop != logged["drop_state"]:
                logged["drop_state"] = is_drop
                print("sim_belly_flow: %s at t=%.2f s (pos=%.2f,%.2f)" % (
                    "dropout/white-floor" if is_drop else "tracking resumed", t, pos[0], pos[1]), flush=True)
        send_due(now_s() if a.sim_time else time.time())

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_truth, 50)

    if VehicleLocalPosition is not None:
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        def on_lpos(m):
            t = now_s()
            if t > 0.0:
                sim.set_fc_hagl(t, float(m.dist_bottom), bool(m.dist_bottom_valid))

        lpos_topics = ["/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"]
        ver = int(getattr(VehicleLocalPosition, "MESSAGE_VERSION", 0) or 0)
        if ver > 0:
            vname = "/fmu/out/vehicle_local_position_v%d" % ver
            if vname not in lpos_topics:
                lpos_topics.append(vname)
        for nm in lpos_topics:
            node.create_subscription(VehicleLocalPosition, nm, on_lpos, qos)

    # Flush timer ensures queued packets leave on time even if odom pauses briefly
    node.create_timer(0.01, lambda: send_due(now_s()))
    print("sim_belly_flow: /sim/ground_truth/odom -> udp %s:%d (rate=%.1f Hz, jitter=%.0f ms, lat=%.0f ms, "
          "noise=%.2f px, yaw_blink=%.2f, yaw_spike=%.2f, boxes=%s, dropout=%s)" % (
              dst[0], dst[1], sim.rate_hz, sim.rate_jitter_s * 1e3, sim.latency_s * 1e3, sim.noise_px,
              sim.yaw_blink_prob, sim.yaw_spike_prob, sim.white_floor_boxes, sim.dropout_windows), flush=True)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        sk.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
